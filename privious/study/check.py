"""Independent checks of the solver and adapters. Uses the uv environment in README."""
from common import av, ORIGINAL, OUT, N, cv2, np
from qrgrid import Grid
from adaptive import colored, hlg, vaqrc
from chu import chu
from qrcode import util
from common import URL
import qrcode
from validate import NAMES,decode
import csv


def check_qart():
    rng=np.random.default_rng(1974)
    for version, level in [(5,'L'),(20,'M')]:
        g=Grid(version,level)
        ref=qrcode.QRCode(version=version,error_correction=getattr(qrcode.constants,'ERROR_CORRECT_'+level),border=0)
        ref.add_data(util.QRData(URL.encode(),mode=util.MODE_8BIT_BYTE))
        ref.make(fit=False)
        original=np.array(ref.data_cache,np.uint8)
        for _ in range(3):
            dark=rng.random(g.qr.shape)>.5
            w=rng.random(g.qr.shape)
            code=g.match(dark,w)
            diff=code^g.qr
            assert not diff[g.function].any()
            words=np.packbits(diff.ravel()[g.cells],axis=1).ravel()^original
            msg=util.BitBuffer()
            prefix=[]
            for block,ids in g.groups:
                for ix in ids[:block.data_count]:
                    prefix.append(int(original[ix]))
                    msg.put(int(words[ix]),8)
            assert msg.buffer[:g.frozen]==prefix[:g.frozen]
            np.testing.assert_array_equal(words,util.create_bytes(msg,[b for b,_ in g.groups]))
            assert np.mean((dark==code)[w>.8])>.68


def check_samples():
    with av.open(str(ORIGINAL)) as s:
        fs=[]
        for sec in [0,9,14,38,70,114,190]:
            s.seek(sec*av.time_base)
            fs.append(next(f for f in s.decode(video=0) if f.time>=sec).to_ndarray(format='gray'))
    for tone in [False,True]:
        grid=Grid(5,'L')
        for img in chu(iter(fs),tone):
            changed=(img[1::3,1::3]<128)^grid.qr
            assert not changed[grid.function].any()
            assert changed.ravel()[grid.cells].any(axis=1).sum()<=6
    for fn in (vaqrc,hlg,colored):
        edge=970 if fn==vaqrc else 888
        for img in fn(iter(fs)):
            scaled=cv2.resize(img,(edge,edge),interpolation=cv2.INTER_NEAREST_EXACT)
            assert decode(np.pad(scaled,(1080-edge)//2,constant_values=255))==1


def check_outputs():
    for name in [*NAMES,'study']:
        with av.open(str(OUT/f'BadApple_{name}.mp4')) as s:
            v=s.streams.video[0]
            size=1920 if name=='study' else 1080
            assert v.frames==N and v.average_rate==30 and v.cctx.width==v.cctx.height==size
            s.seek(218*av.time_base)
            last=list(s.decode(video=0))[-1]
            assert last.pts*last.time_base*30==N-1
    for name in NAMES:
        with (OUT/(name+'.csv')).open() as file:
            assert sum(1 for _ in csv.DictReader(file))==N


if __name__=='__main__':
    check_qart()
    check_samples()
    check_outputs()
    print('OK: QArt parity, fixed cells, ECC budgets, QR samples, CSV lengths, and all final timestamps')
