"""Synthetic comparison. pyzbar and the ZBar runtime are optional."""
from main import SAMPLES, demo
from qrart import Renderer, readable
from PIL import Image
from reader_metrics import read
import numpy as np
try:
    from pyzbar.pyzbar import decode,ZBarSymbol
except ImportError:
    decode=None

def main():
    for v in [10,20,30,40]:
        sizes=(1080,480,360,240)
        ok = dict.fromkeys(sizes,0)
        cv_ok = dict.fromkeys(sizes,0)
        zbar=0
        count=0
        for url,aspect in zip(SAMPLES,[(4,3),(16,9),(9,16)]):
            renderer=Renderer(url,v)
            for i in range(0,60,3):
                raw=renderer.raster(renderer.symbol(demo(i,aspect)))
                if decode:
                    matches=decode(raw,symbols=[ZBarSymbol.QRCODE])
                    zbar+=int(any(m.data==url.encode() for m in matches))
                for size in sizes:
                    reduced=Image.fromarray(raw).resize((size,size),Image.Resampling.BILINEAR)
                    ok[size]+=int(readable(reduced,url))
                    cv_ok[size]+=read(np.asarray(reduced),url)[1]
                count+=1
        print('V',v,'frames',count,'ZXing',ok,'OpenCV',cv_ok,'ZBar 1080',zbar if decode else 'N/A',flush=True)
if __name__=='__main__':
    main()
