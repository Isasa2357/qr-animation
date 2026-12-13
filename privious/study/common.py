"""Shared I/O for the second Bad Apple comparison. No QR substitution on failures."""
from pathlib import Path
import os
import sys
from time import perf_counter
import av
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from main import SAMPLES

URL = SAMPLES[0]
ORIGINAL = ROOT/'original'/'BadApple.mp4'
OUT = HERE/'output'
OUT.mkdir(exist_ok=True)
N = 6572
cv2.setNumThreads(1)


def frames():
    with av.open(str(ORIGINAL)) as src:
        s = src.streams.video[0]
        if (s.average_rate,s.frames,s.cctx.width,s.cctx.height) != (30,N,480,360):
            raise ValueError('Expected the supplied 30 fps BadApple.mp4')
        for f in src.decode(s):
            yield f.to_ndarray(format='gray')


def save(name, images, edge, overwrite=False):
    path = OUT / f'BadApple_{name}.mp4'
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp.mp4')
    t = perf_counter()
    p = (1080-edge)//2
    try:
        with av.open(str(tmp),'w',options={'movflags':'+faststart'}) as out:
            s = out.add_stream('libx264',rate=30)
            s.cctx.width = s.cctx.height = 1080
            s.cctx.pix_fmt = 'yuv420p'
            s.cctx.color_range = 1
            s.cctx.options = dict(preset='veryfast', profile='high', qp='10', threads='4')
            for i, data in zip(range(N), images, strict=True):
                buf = np.full((1620,1080),128,np.uint8)
                buf[:1080] = 255
                buf[p:p+edge,p:p+edge] = cv2.resize(data,(edge,edge),interpolation=cv2.INTER_NEAREST_EXACT)
                f = av.VideoFrame.from_numpy_buffer(buf,format='yuv420p')
                f.pts, f.color_range = i, 1
                for packet in s.encode(f):
                    out.mux(packet)
                if (i+1)%2000==0:
                    print(name,i+1,round(perf_counter()-t,1),flush=True)
            for packet in s.encode():
                out.mux(packet)
        tmp.replace(path)
        print('Done',name,N,round(perf_counter()-t,1),flush=True)
    finally:
        tmp.unlink(missing_ok=True)
