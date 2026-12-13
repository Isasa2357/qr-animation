"""QR masks, block layout, and spatially weighted binary QArt."""
from common import URL, np, cv2
from qrart import positions, deinterleave, generators
import qrcode
from qrcode import base, util
from numba import njit


def resize(f, side):
    # Preserve the entire 4:3 silhouette. Neutral gray fills the two bars.
    h = round(side*3/4)
    y = (side-h)//2
    out = np.full((side,side),128,np.uint8)
    out[y:y+h] = cv2.resize(f,(side,h),interpolation=cv2.INTER_AREA)
    return out


def importance(gray, n):
    # Difference of local averages substitutes for learned saliency.
    edge = cv2.dilate(cv2.Canny(gray,65,145),np.ones((3,3),np.uint8))
    luminance = gray.astype(np.float32)/255.
    fine = cv2.blur(luminance,(5,5))
    coarse = cv2.blur(luminance,(41,41))
    saliency = np.minimum(abs(fine-coarse)*3,1)
    mag = (saliency + edge/255. + abs(2*luminance-1))/3
    return cv2.resize(mag.astype(np.float32),(n,n),interpolation=cv2.INTER_AREA)


class Grid:
    def __init__(self, version, level):
        ec = getattr(qrcode.constants,'ERROR_CORRECT_'+level)
        qr = qrcode.QRCode(version=version,error_correction=ec,border=0)
        qr.add_data(util.QRData(URL.encode(),mode=util.MODE_8BIT_BYTE))
        qr.make(fit=False)
        self.qr = np.asarray(qr.modules)
        self.n = len(self.qr)
        self.cells = positions(qr)
        self.function = np.ones_like(self.qr)
        self.function.ravel()[self.cells.ravel()] = False
        blocks = base.rs_blocks(version,ec)
        self.groups = list(zip(blocks,deinterleave(blocks)))
        self.systems = []
        self.frozen = len(URL.encode())+(3 if version>=10 else 2)

    def make_systems(self):
        fixed = self.frozen
        for b, indices in self.groups:
            k,total = b.data_count,b.total_count
            count = min(k,fixed)
            fixed -= count
            if count==k:
                continue
            # Each basis vector covers one free padding bit plus its RS parity.
            rows=generators(k,total-k)[8*count:]
            raw = b''.join(r.to_bytes(total,'big') for r in rows)
            bits = np.unpackbits(np.frombuffer(raw,np.uint8)).reshape(len(rows),-1)
            packed = np.packbits(np.pad(bits,((0,0),(0,(-8*total)%64))),axis=1,bitorder='little')
            self.systems.append((self.cells[indices].ravel(),packed.view(np.uint64)))

    def match(self, dark, weights):
        if not self.systems:
            self.make_systems()
        target = dark.ravel()
        result = self.qr.ravel().copy()
        for loc,rows in self.systems:
            order = np.argsort(-weights.ravel()[loc],kind='stable')
            diff = solve(rows,order,result[loc]^target[loc])
            result[loc] ^= np.unpackbits(diff.view(np.uint8),bitorder='little',count=len(loc)).astype(bool)
        return result.reshape(self.qr.shape)


@njit(cache=True,nogil=True)
def solve(rows, order, wanted):
    # Keep earlier high-weight matches invariant while eliminating lower ranks.
    a = rows.copy()
    m, width = a.shape
    delta = np.zeros(width,np.uint64)
    for col in order:
        j = col//64
        mask = np.uint64(1)<<np.uint64(col%64)
        pivot=0
        while pivot<m and not (a[pivot,j] & mask):
            pivot += 1
        if pivot==m:
            continue
        if bool(delta[j]&mask) != wanted[col]:
            for x in range(width):
                delta[x] ^= a[pivot,x]
        for i in range(pivot+1,m):
            if a[i,j]&mask:
                for x in range(width):
                    a[i,x] ^= a[pivot,x]
        m-=1
        for x in range(width):
            a[pivot,x] = a[m,x]
        if not m:
            break
    return delta


def tiles(img,n):
    p=len(img)//n
    return img.reshape(n,p,n,p).transpose(0,2,1,3)


def combine(mat):
    n,_,p,_=mat.shape
    return mat.transpose(0,2,1,3).reshape(n*p,n*p)


def center_mask(side, size):
    axis = abs(2*np.arange(side)+1-side)<size
    return axis[:,None] & axis[None,:]
