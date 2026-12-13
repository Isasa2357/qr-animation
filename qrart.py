"""Frame-local binary QR rendering. qrcode 8.2 supplies layout and RS tables."""
from functools import lru_cache
import numpy as np
from PIL import Image, ImageOps
import qrcode
from qrcode import base, util
import zxingcpp

def readable(img, url):
    b = zxingcpp.read_barcode(np.asarray(img), formats=zxingcpp.BarcodeFormat.QRCode)
    return b is not None and b.bytes == url.encode()

def positions(qr):
    # Record the library's actual traversal using bit planes of one-based indices.
    count = len(qr.data_cache) * 8
    idx = np.arange(1, count+1)
    original = qr.data_cache
    def plane(data):
        qr.data_cache = data
        qr.makeImpl(False, 0)
        return np.asarray(qr.modules)
    blank = plane([0] * (count // 8))
    ids = np.zeros(blank.shape, np.int32)
    for i in range(count.bit_length()):
        bits = np.packbits(((idx >> i) & 1).astype('uint8')).tolist()
        ids |= (blank ^ plane(bits)).astype(np.int32) << i
    qr.data_cache = original
    loc = np.flatnonzero(ids)
    assert len(loc) == count
    return loc[np.argsort(ids.ravel()[loc])].reshape(-1,8)

def deinterleave(blocks):
    parts = [[] for b in blocks]
    n = 0
    for length in (lambda b:b.data_count, lambda b:b.total_count-b.data_count):
        for k in range(max(map(length, blocks))):
            for b, part in zip(blocks,parts):
                if k < length(b):
                    part.append(n)
                    n += 1
    return parts

@lru_cache(None)
def generators(k, e):
    # One RS codeword per data bit. Extend the polynomial remainder with
    # a zero byte to move the nonzero symbol one position to the left.
    poly = base.Polynomial([1], 0)
    for j in range(e):
        poly = poly * base.Polynomial([1,base.gexp(j)],0)
    rows = [0]*(8*k)
    for bit in range(8):
        rem = [1 << (7-bit)] + [0]*(e-1)
        for byte in reversed(range(k)):
            coef = rem[0]
            rem = rem[1:] + [0]
            if coef:
                for j,p in enumerate(poly.num[1:]):
                    if p:
                        rem[j] ^= base.gexp(base.glog(p)+base.glog(coef))
            data = bytearray(k)
            data[byte] = 1 << (7-bit)
            rows[8*byte+bit] = int.from_bytes(data+bytes(rem),'big')
    return rows

@lru_cache(maxsize=128)
def packed_rows(k, parity, frozen):
    """Pack all legal padding changes and their parity into 64-bit rows."""
    raw = b''.join(v.to_bytes(k+parity, 'big') for v in generators(k, parity)[8*frozen:])
    bits = np.unpackbits(np.frombuffer(raw, np.uint8)).reshape(-1, 8*(k+parity))
    bits = np.pad(bits, ((0, 0), (0, -bits.shape[1] % 64)))
    return np.packbits(bits, axis=1, bitorder='little').view(np.uint64)


def basis(block, frozen, priority):
    # Gaussian elimination over GF(2). Pick controllable cells across
    # the whole block, including parity symbols. Never change the URL.
    k, n = block.data_count, block.total_count
    rows = generators(k,n-k)[8*frozen:]
    cells = []
    for col in np.argsort(priority,kind='stable'):
        if len(cells) == len(rows):
            break
        flag = 1 << (8*n-1-int(col))
        i = len(cells)
        j = next((j for j in range(i,len(rows)) if rows[j]&flag),None)
        if j is None:
            continue
        v = rows[j]
        rows[j] = rows[i]
        rows = [x^v if x&flag else x for x in rows]
        rows[i] = v
        cells.append(int(col))
    assert len(cells)==len(rows)
    # Cache groups of eight XORs so each frame only does table lookups.
    tables = []
    for i in range(0,len(rows),8):
        tab = [0]
        for v in reversed(rows[i:i+8]):
            tab += [x^v for x in tab]
        tables.append(tab)
    return np.asarray(cells,dtype=int), tables

def bayer(size):
    a = np.zeros((1,1))
    while len(a)<size:
        a = np.block([[4*a,4*a+2],[4*a+3,4*a+1]])
    return (a+.5)/a.size

class Renderer:
    def __init__(self,url,version=20,size=1080,level='M',mode='art',ecc_rate=None,*,spatial=False,candidates=1,joint=False,readability=False,local=False):
        self.local=local
        readability=readability or local
        self.readability=readability
        joint=joint or readability
        if joint:
            if mode!='art' or candidates!=1:
                raise ValueError('Joint optimization requires art mode and one starting candidate')
            spatial=True
            if ecc_rate is None:
                ecc_rate=.5
        self.joint=joint
        self.joint_blocks=[]
        if ecc_rate is None:
            ecc_rate = 0.0 if mode == 'art' else 0.5
        if not 0 <= ecc_rate <= 1:
            raise ValueError('ECC rate must be in 0..1')
        self.ecc_rate = ecc_rate
        self.url, self.size, self.mode = url,size,mode
        self.n = n = 17+4*version
        self.pitch = size//(n+8)
        if self.pitch<1 or size%2:
            raise ValueError('Need an even output size >= 17 + 4*version + 8')
        self.start = (size-n*self.pitch)//2
        ec = getattr(qrcode.constants,'ERROR_CORRECT_'+level)
        qr = qrcode.QRCode(version=version,error_correction=ec,border=0)
        qr.add_data(util.QRData(url.encode(),mode=util.MODE_8BIT_BYTE))
        qr.make(fit=False)
        self.base = np.asarray(qr.modules).ravel()
        pos = positions(qr)
        blocks = base.rs_blocks(version,ec)
        fixed = len(url.encode())+(3 if version>=10 else 2)
        rng = np.random.default_rng(708)
        y,x = np.indices((n,n))
        # Spread the uncontrolled bits across the symbol, not in a solid band.
        order = rng.random((n,n)) + .34*((x+y)%2)
        if not isinstance(candidates,int) or candidates<1:
            raise ValueError('candidates must be a positive integer')
        if candidates>1 and (not spatial or mode!='art'):
            raise ValueError('Multiple candidates need spatial art mode')
        self.spatial = spatial
        self.systems = []
        self.spread = order.ravel()
        # Fixed seeds keep the search deterministic across frames and workers.
        alt = np.random.default_rng(103)
        self.spreads = [self.spread]+[
            (alt.random((n,n))+.34*((x+y)%2)).ravel() for _ in range(candidates-1)]
        self.dither = bayer(16)[(y+3)%16,(x+6)%16].ravel()
        self.groups = []
        self.capacity = 0
        self.budget = 0
        # QR blocks can have two lengths. Rank all blocks of one length together.
        batches = {}
        for b,part in zip(blocks,deinterleave(blocks)):
            loc = pos[part]
            correctable = (b.total_count - b.data_count) // 2
            limit = int(correctable * ecc_rate)
            self.capacity += correctable
            self.budget += limit
            batches.setdefault((b.total_count, limit), []).append(loc)
            lock = min(fixed,b.data_count)
            fixed -= lock
            if joint and lock == b.data_count:
                # A completely frozen block can still consume its own ECC budget.
                self.joint_blocks.append((loc.ravel(),np.empty((0,1),np.uint64),limit))
            if mode=='art' and lock < b.data_count and spatial:
                rows = packed_rows(b.data_count, b.total_count-b.data_count, lock)
                self.systems.append((loc.ravel(), rows))
                if joint:
                    self.joint_blocks.append((loc.ravel(),rows,limit))
            elif mode=='art' and lock < b.data_count:
                ids,tabs = basis(b, lock, order.ravel()[loc.ravel()])
                self.groups.append((loc.ravel(),loc.ravel()[ids],tabs))
        self.ecc_groups = [(np.stack(locs),limit) for (_,limit),locs in batches.items()]
        if local:
            from local_score import layout
            self.local_layout=layout(self)
        plans = self.systems if spatial else self.groups
        self.control = sum(len(g[1]) for g in plans)/pos.size if mode=='art' else 1.

    def _fit(self,image):
        gray = ImageOps.contain(image.convert('L'),(self.n,self.n),Image.Resampling.LANCZOS)
        canvas = Image.new('L',(self.n,self.n),128)
        x, y = (self.n-gray.width)//2, (self.n-gray.height)//2
        canvas.paste(gray,(x,y))
        return canvas, np.s_[y:y+gray.height,x:x+gray.width]

    def target(self,image):
        canvas, _ = self._fit(image)
        return 1.-np.asarray(canvas,dtype=np.float32).ravel()/255.

    def symbol(self,image):
        return self._symbol(image)[0]

    def reference(self,dark,region=None):
        """Valid RS symbol before any intentional errors. Region excludes letterboxing."""
        if self.spatial:
            gray = np.rint(dark.reshape(self.n,self.n)*255).astype(np.int16)
            if self.joint and (self.budget or self.readability):
                return self._joint_blocks(gray, region)[0]
            return self._spatial_reference(gray, region)[0]
        out = self.base.copy()
        if self.mode=='art':
            # Compensate average gray from the unconstrained parity bits.
            delta = (dark > .5+self.control*(self.dither-.5)) ^ out
            for loc,chosen,tables in self.groups:
                mask = 0
                for table,byte in zip(tables,np.packbits(delta[chosen])):
                    mask ^= table[byte]
                buf = mask.to_bytes(len(loc)//8,'big')
                out[loc] ^= np.unpackbits(np.frombuffer(buf,np.uint8)).astype(bool)
        return out

    def _spatial_plan(self, gray, region, spread=None, *, local=False):
        from spatial import importance, match
        active = np.zeros(gray.shape, bool)
        active[region if region is not None else ...] = True
        edges = importance(gray, active)
        want = gray.ravel() >= 128
        confidence = np.abs(2*gray.ravel()-255)/255.
        # Prioritize both sides of contours. Spread remaining controllable cells
        # throughout the picture, leaving gray letterbox bars as free variables.
        if spread is None:
            spread = self.spread
        priority = 4*edges.ravel() + 2*active.ravel() + .5*confidence - spread
        # Mirrored ordered dithering for midtones. Never dither a protected edge.
        flip = (2*self.control*self.dither < self.control-confidence) & (edges.ravel()==0)
        if local:
            from local_score import target
            goal=target(self,want,active,edges)
            return match(self.base,self.systems,goal ^ flip,priority),want,active,edges,priority,goal
        out = match(self.base, self.systems, want ^ flip, priority)
        return out, want, active, edges, priority

    def _spatial_reference(self, gray, region, spread=None):
        return self._spatial_plan(gray,region,spread)[:4]

    def _joint_blocks(self,gray,region):
        if self.local:
            from local_score import optimize
            return optimize(self,gray,region)
        if self.readability:
            from mask_score import optimize
            return optimize(self,gray,region)
        from joint import optimize
        ref,want,active,edges,priority=self._spatial_plan(gray,region)
        return optimize(ref,self.joint_blocks,want,active,edges,priority)

    def _symbol(self, image):
        if self.spatial:
            from spatial import gains
            canvas, region = self._fit(image)
            gray = 255 - np.asarray(canvas, dtype=np.int16)
            if self.joint and (self.budget or self.readability):
                _,out,changed = self._joint_blocks(gray, region)
                return out.reshape(self.n,self.n), changed
            if len(self.spreads)>1:
                _,out,changed = self._best_blocks(gray, region)
                return out.reshape(self.n,self.n), changed
            out, want, active, edges = self._spatial_reference(gray, region)
            gain = gains(gray, active, edges, out) if self.budget else None
        else:
            dark = self.target(image)
            out = self.reference(dark)
            want = dark>.5
            gain = (want^out)*np.abs(2*dark-1) if self.budget else None
        changed = self._correct(out, want, gain)
        return out.reshape(self.n,self.n), changed

    def _correct(self, out, want, gain):
        # Charge one error per changed byte, including parity bytes. For art
        # the reference is the valid RS code just constructed, not self.base.
        changed = 0
        if self.budget:
            for loc,limit in self.ecc_groups:
                scores = gain[loc].sum(axis=2)
                order = np.argsort(-scores,axis=1,kind='stable')[:,:limit]
                rows = np.arange(len(loc))[:,None]
                selected = loc[rows,order][scores[rows,order] > 0]
                changed += len(selected)
                out[selected] = want[selected]
        return changed

    def _best_blocks(self, gray, region):
        """Take complete RS blocks, keeping each pre-ECC word with its correction."""
        from spatial import gains
        refs, frames = [], []
        for spread in self.spreads:
            ref,want,active,edges = self._spatial_reference(gray,region,spread)
            out=ref.copy()
            if self.budget:
                self._correct(out,want,gains(gray,active,edges,ref))
            refs.append(ref)
            frames.append(out)
        refs,frames=np.stack(refs),np.stack(frames)
        # Minimize mismatches in the visible picture, breaking ties on contours.
        # A candidate never loses to another with more visible errors.
        errors=(frames!=want)&active.ravel()
        cost=errors*(self.n**2+1+(edges.ravel()>0).astype(np.int64))
        selected_ref=self.base.copy()
        selected=self.base.copy()
        changed=0
        for loc,limit in self.ecc_groups:
            choice=cost[:,loc].sum(axis=(2,3)).argmin(axis=0)
            keys=choice[:,None,None],loc
            selected_ref[loc]=refs[keys]
            selected[loc]=frames[keys]
            count=(selected[loc]!=selected_ref[loc]).any(axis=2).sum(axis=1)
            if (count>limit).any():
                raise RuntimeError('RS word limit exceeded')
            changed+=int(count.sum())
        return selected_ref,selected,changed

    def raster(self,symbol,small=False):
        pitch = 5 if small else self.pitch
        side = (self.n+8)*5 if small else self.size
        start = (side-self.n*pitch)//2
        a = np.full((side,side),255,np.uint8)
        roi = a[start:start+self.n*pitch,start:start+self.n*pitch]
        roi.reshape(self.n,pitch,self.n,pitch)[:] = np.where(symbol,0,255)[:,None,:,None]
        return a

    def frame(self,image):
        frame, fallback, _ = self.render(image)
        return frame, fallback

    def render(self, image):
        code, changed = self._symbol(image)
        frame = self.raster(code)
        if readable(frame, self.url):
            return frame, False, changed
        return self.raster(self.base.reshape(self.n, self.n)), True, 0
