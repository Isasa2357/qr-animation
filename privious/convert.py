"""Bad Apple reference conversions. Run from the project using uv, see README."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import av
import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE/'amazing-qr'), str(HERE/'halftone-qrcode')]
from main import SAMPLES
from qrart import Renderer
from amzqr import amzqr
from amzqr.mylibs.theqrmodule import get_qrcode
import hqr
from nico import DirectPadding

SOURCE = ROOT/'original'/'BadApple.mp4'
URL = SAMPLES[0]
OUTPUT = HERE/'output'
SIDE = 1080
# Name, QR version, module pitch, refresh stride in a 30 fps file.
METHODS = {
    'current': (20, 10, 1),
    'current0': (20, 10, 1),
    'nico': (20, 10, 1),
    'zheng20': (20, 10, 1),
    'zheng5': (13, 14, 6),
    'zheng10': (13, 14, 3),
    'amazing': (20, 10, 1),
    'halftone': (5, 24, 1),
}
cv2.setNumThreads(1)


def square(frame):
    gray = frame.to_ndarray(format='gray')
    return cv2.copyMakeBorder(gray, 60, 60, 0, 0, cv2.BORDER_CONSTANT, value=128)


class Amazing:
    def __init__(self):
        # Cache the QR matrix and the exact geometric mask of amzqr.combine.
        with tempfile.TemporaryDirectory() as d:
            version, filename = get_qrcode(20, 'M', URL, d)
            with Image.open(filename) as qr:
                self.base = qr.crop((12, 12, 303, 303))
        assert version == 20 and self.base.size == (291, 291)
        self.mask = amzqr._build_combine_mask(291, 291, version)

    def __call__(self, frame):
        background = Image.fromarray(square(frame)).convert('RGBA').resize((291, 291)).convert('1')
        result = self.base.copy()
        result.paste(background, (0, 0), self.mask)
        return np.asarray(result.convert('L'))


class Halftone:
    def __init__(self):
        self.base = np.array(hqr.HalftoneQrCode.make_qrcode(URL).get_image().convert('L'))
        self.mask = cv2.imread(str(HERE/'halftone-qrcode'/'mask.png'))[:,:,0] == 255
        assert self.base.shape == self.mask.shape == (111, 111)
        # Upstream best_score reads the top row three times. Enumerate its
        # 8**3 possible inputs once per tone, preserving its last-wins tie rule.
        self.table = np.empty((9, 512, 3, 3), np.uint8)
        tile = np.zeros((3, 3), np.uint8)
        for tone, patterns in enumerate(hqr.PATTERNS):
            for i in range(512):
                tile[0] = [(i//64)*32+31, (i//8%8)*32+31, (i%8)*32+31]
                idx = hqr.HalftoneQrCode.best_score(tile, 1, 1, tone)
                self.table[tone, i] = np.array(patterns[idx], np.uint8) * 255

    def __call__(self, frame):
        bg = square(frame)
        small = cv2.resize(bg, (37, 37))
        large = cv2.resize(bg, (111, 111))
        centers = self.base[1::3, 1::3]
        tone = np.clip((small // 25.5844).astype(int) - (centers != 0), 0, 8)
        # Legacy uint8 wrap for zero follows hqr.py on NumPy 1.26.
        digit = ((large[::3].astype(np.int32) - 1) // 32) % 8
        index = digit[:,::3]*64 + digit[:,1::3]*8 + digit[:,2::3]
        pixels = self.table[tone, index].transpose(0,2,1,3).reshape(111,111)
        pixels[1::3, 1::3] = centers
        pixels[self.mask] = self.base[self.mask]
        return pixels


@contextmanager
def generator(name, version):
    if name.startswith('zheng'):
        n = 17 + 4 * version
        w = n - 4
        h = (w * 3 // 4) | 1
        mode = 'solid' if name == 'zheng10' else 'pattern'
        with subprocess.Popen([str(HERE/'zheng.exe'), str(version), mode, URL],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            def render(frame):
                rgb = frame.reformat(width=w, height=h, format='rgb24', interpolation='BILINEAR')
                child.stdin.write(rgb.to_ndarray()[:,:,0].tobytes())
                child.stdin.flush()
                raw = child.stdout.read(n*n)
                if len(raw) != n*n:
                    raise RuntimeError('Incomplete QR matrix from zheng.exe')
                return np.frombuffer(raw, np.uint8).reshape(n,n)
            yield render
            child.stdin.close()
            if child.wait() != 0:
                raise RuntimeError('zheng.exe failed')
    elif name == 'nico':
        yield DirectPadding(URL)
    elif name in ('current', 'current0'):
        engine = Renderer(URL, ecc_rate=0.5 if name == 'current' else 0)
        yield lambda frame: engine.render(frame.to_image())[0]
    else:
        yield Amazing() if name == 'amazing' else Halftone()


def path(name):
    return OUTPUT / f'BadApple_{name}.mp4'


def convert(name, overwrite=False):
    dest = path(name)
    if dest.exists() and not overwrite:
        print('Keeping', dest, flush=True)
        return
    version, pitch, step = METHODS[name]
    edge = (version * 4 + 17) * pitch
    pad = (SIDE-edge)//2
    temp = dest.with_suffix(f'.{os.getpid()}.tmp.mp4')
    start = perf_counter()
    try:
        with generator(name, version) as render, av.open(str(SOURCE)) as src, \
                av.open(str(temp), 'w', options={'movflags':'+faststart'}) as out:
            video = src.streams.video[0]
            assert (video.cctx.width, video.cctx.height, video.average_rate) == (480, 360, 30)
            stream = out.add_stream('libx264', rate=30)
            stream.cctx.width = stream.cctx.height = SIDE
            stream.cctx.pix_fmt = 'yuv420p'
            stream.cctx.color_range = 1
            stream.cctx.options = {'preset':'veryfast', 'profile':'high', 'qp':'10', 'threads':'4'}
            count = 0
            for i, frame in enumerate(src.decode(video)):
                if i % step == 0:
                    data = render(frame)
                    yuv = np.full((SIDE*3//2, SIDE), 128, np.uint8)
                    if name in ('current', 'current0'):
                        yuv[:SIDE] = data
                    else:
                        yuv[:SIDE] = 255
                        yuv[pad:pad+edge, pad:pad+edge] = cv2.resize(
                            data, (edge,edge), interpolation=cv2.INTER_NEAREST_EXACT)
                encoded = av.VideoFrame.from_numpy_buffer(yuv, format='yuv420p')
                encoded.pts = i
                encoded.color_range = 1
                for packet in stream.encode(encoded):
                    out.mux(packet)
                count += 1
                if count % 1500 == 0:
                    print(name, count, round(perf_counter()-start,1), flush=True)
            for packet in stream.encode():
                out.mux(packet)
            if count != video.frames or not count:
                raise ValueError(f'Frame count mismatch for {name}: {count}')
        temp.replace(dest)
        print('Done', name, count, round(perf_counter()-start,1), flush=True)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='*')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    names = list(dict.fromkeys(args.names or METHODS))
    if set(names) - METHODS.keys():
        parser.error('Choose from ' + ', '.join(METHODS))
    OUTPUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda name: convert(name, args.overwrite), names))
