"""Binary QR video. No external ffmpeg executable is needed."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import islice
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys
from urllib.parse import urlsplit, parse_qs
import av
import numpy as np
from PIL import Image, ImageDraw
from qrart import Renderer, readable

SAMPLES = [
    'https://youtu.be/FtutLA63Cp8?si=nZYJ7F6glsYWrU0k',
    'https://youtu.be/SX_ViT4Ra7k?si=LsS1meEbW_rBHZRP',
    'https://youtube.com/shorts/uIoSjzq-mCs?si=A-7jusXlnZmY6Frz'
]
ROOT = Path(__file__).resolve().parent
ORIGINALS = {
    'FtutLA63Cp8': 'BadApple.mp4',
    'SX_ViT4Ra7k': 'Lemon.mp4',
    'uIoSjzq-mCs': 'RunAway.mp4',
}

def fetch(url):
    """Prefer local originals, then cached videos, then yt-dlp."""
    u = urlsplit(url)
    video_id = parse_qs(u.query).get('v',[u.path.rstrip('/').split('/')[-1]])[0]
    if video_id in ORIGINALS:
        original = ROOT/'original'/ORIGINALS[video_id]
        if original.is_file():
            return original
    cache = ROOT/'input'
    cache.mkdir(exist_ok=True)
    for ext in ('mp4','mkv','webm','mov'):
        found = cache/(video_id+'.'+ext)
        if found.is_file():
            return found
    cmd = [sys.executable,'-m','yt_dlp','--ignore-config','--no-playlist',
           '--no-progress','--no-simulate','--print','after_move:filepath',
           '-f','bv[width<=1280][height<=1280]/b[width<=1280][height<=1280]/bv/b',
           '-o','%(id)s.%(ext)s','--',url]
    print('yt-dlp',url,flush=True)
    path = subprocess.check_output(cmd,cwd=cache,text=True).strip().splitlines()[-1]
    return cache/path

def demo(i, aspect=(4,3)):
    # Original grayscale test scene. No frame depends on a previous frame.
    w,h = (int(640*v/max(aspect)) for v in aspect)
    a = i * 2*np.pi/60
    img = Image.fromarray(np.tile(np.linspace(160,255,h,dtype=np.uint8)[:,None],(1,w)))
    d = ImageDraw.Draw(img)
    def pt(x,y): return (round(x*w),round(y*h))
    def polygon(points,color=0): d.polygon([pt(x,y) for x,y in points],fill=color)
    x = .30+.06*np.sin(a)
    r = .12*min(w,h)
    cx,cy=pt(.76,.23)
    d.ellipse((cx-r,cy-r,cx+r,cy+r),fill=252)
    polygon([(0,.63),(.23,.48),(.35,.6),(.64,.35),(.9,.59),(1,.48),(1,.75),(0,.75)],108)
    polygon([(0,.75),(1,.75),(1,1),(0,1)],40)
    polygon([(x-.22,.67),(x+.2,.67),(x+.14,.77),(x-.15,.77)])
    polygon([(x,.11),(x,.64),(x-.2,.64)])
    polygon([(x+.03,.23),(x+.03,.64),(x+.18,.64)])
    for k in range(4):
        y = .80+.05*k
        l = .41+.045*np.sin(a+2*k)
        polygon([(l,y),(l+.28,y),(l+.22,y+.015),(l+.02,y+.015)],190)
    return img

def ordered_map(fn, items, workers):
    """Keep only a few frames in flight and write results in input order."""
    if workers == 1:
        yield from map(fn, items)
        return
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in items:
            pending.append(pool.submit(fn, item))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()

def run(args,url,source,name):
    start = perf_counter()
    level = args.level or ('M' if args.mode=='art' else 'H')
    engine = Renderer(url, args.version, args.size, level, args.mode, args.ecc_rate,
                      spatial=args.spatial, candidates=args.candidates,joint=args.joint,readability=args.readability,local=args.local)
    target = ROOT/'output'
    target.mkdir(exist_ok=True)
    stem = f'{name}_v{args.version}{level}_{args.mode}_{args.size}'
    if args.spatial:
        stem += '_spatial'
    if args.joint:
        stem += '_joint'
    if args.local:
        stem += '_local'
    elif args.readability:
        stem += '_readability'
    if args.candidates > 1:
        stem += f'_c{args.candidates}'
    if args.ecc_rate is not None:
        stem += f'_ecc{args.ecc_rate*100:.12g}'
    if args.seconds:
        stem += f'_{args.seconds:g}s'
    if not args.lossless:
        stem += '_play'
    final = target/(stem+'.mp4')
    if final.exists() and not args.overwrite:
        raise FileExistsError(f'{final} already exists. Use --overwrite to replace.')
    temp = target/(stem+f'.{os.getpid()}.tmp.mp4')
    src = av.open(str(source)) if source else None
    try:
        if src:
            v=src.streams.video[0]
            v.cctx.thread_type='AUTO'
            v.cctx.thread_count=min(4,args.workers)
            fps=v.average_rate or v.guessed_rate or Fraction(30,1)
            frames=src.decode(v)
        else:
            fps=Fraction(30,1)
            frames=(demo(i) for i in range(60))
        print(f'{name}: {fps} fps -> {engine.n} cells x {engine.pitch}px, {args.size}px, {level}',flush=True)
        if args.seconds:
            frames = islice(frames, max(1, round(args.seconds * fps)))
        print(f'ECC requested {engine.ecc_rate:.2%}, limit {engine.budget}/{engine.capacity} words/frame')
        print(f'workers={args.workers}, encoder threads={args.threads}', flush=True)
        count = fallback = changed = 0

        def prepare(item):
            image = item.to_image() if src else item
            pixels, used, words = engine.render(image)
            if args.lossless:
                frame = av.VideoFrame.from_numpy_buffer(pixels, format='gray')
            else:
                # Leave headroom outside 16..235 so small compression errors
                # clip back to binary levels when decoded to grayscale.
                yuv = np.empty((args.size * 3 // 2, args.size), dtype=np.uint8)
                yuv[:args.size] = pixels
                yuv[args.size:] = 128
                frame = av.VideoFrame.from_numpy_buffer(yuv, format='yuv420p')
                frame.color_range = 1
            return frame, used, words

        with av.open(str(temp),'w',options={'movflags':'+faststart'}) as out:
            stream=out.add_stream('libx264',rate=fps)
            stream.cctx.width=stream.cctx.height=args.size
            stream.cctx.pix_fmt='yuv420p'
            options = {'preset':'veryfast', 'threads':str(args.threads)}
            if args.lossless:
                options['qp'] = '0'
            else:
                options.update(profile='high', qp='10')
                stream.cctx.color_range = 1  # MPEG limited range
            stream.cctx.options = options
            for frame, used, words in ordered_map(prepare, frames, args.workers):
                fallback += int(used)
                changed += words
                if count==0:
                    frame.to_image().convert('1').save(target/(stem+'_first.png'))
                frame.pts=count
                frame.time_base=1/fps
                for packet in stream.encode(frame):
                    out.mux(packet)
                count+=1
                if count%100==0:
                    print(f'\r{count} frames  fallback={fallback}',end='',flush=True)
            for packet in stream.encode(None):
                out.mux(packet)
        if not count:
            raise RuntimeError('Empty source')
        encoded = perf_counter()
        print(f'\n{count} frames  fallback={fallback}, mean ECC {changed/count:.2f}/{engine.capacity} '
              f'({changed/(count*engine.capacity):.2%}), generated in {encoded-start:.2f}s',flush=True)
        if not args.skip_verify:
            def verify(item):
                index, frame = item
                arr=frame.to_ndarray(format='gray')
                if not np.all((arr==0)|(arr==255)):
                    raise RuntimeError(f'Non-binary frame {index}')
                if not readable(arr, url):
                    raise RuntimeError(f'URL verification failed on frame {index}')

            with av.open(str(temp)) as saved:
                decoder = saved.streams.video[0].cctx
                decoder.thread_type = 'AUTO'
                decoder.thread_count = min(8,args.workers)
                results = ordered_map(verify, enumerate(saved.decode(video=0)), args.workers)
                checked = sum(1 for _ in results)
            if checked != count:
                raise RuntimeError(f'Frame count mismatch: {checked} vs {count}')
            print(f'Binary and ZXing-C++ OK: {checked}/{count} in {perf_counter()-encoded:.2f}s')
        temp.replace(final)
        print(f'Total: {perf_counter()-start:.2f}s')
        print(final)
    finally:
        if src:
            src.close()
        temp.unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--sample',choices=['1','2','3','all'])
    g.add_argument('--url',help='YouTube URL, or QR payload with --input')
    g.add_argument('--demo',action='store_true')
    p.add_argument('--input',type=Path,help='local file for --url or one --sample')
    p.add_argument('--version',type=int,default=20)
    p.add_argument('--size',type=int,default=1080)
    p.add_argument('--level',choices=list('LMQH'))
    p.add_argument('--mode',choices=['art','ecc'],default='art')
    p.add_argument('--spatial', action='store_true',
                   help='prioritize both sides of contours, fine features and local tones')
    shaping=p.add_mutually_exclusive_group()
    shaping.add_argument('--local',action='store_true',help='use multiscale local balance and long-run penalties (implies --joint)')
    shaping.add_argument('--readability',action='store_true',
                   help='score final QR mask penalties and image error (implies --joint)')
    p.add_argument('--joint',action='store_true',
                   help='jointly search spatial padding and ECC word choices (art, default ECC 0.5)')
    p.add_argument('--candidates',type=int,default=1,
                   help='choose complete RS blocks from this many spatial art candidates')
    p.add_argument('--ecc-rate', type=float,
                   help='fixed fraction of each block correction capacity (0..1, default art 0, ecc 0.5)')
    cpus = os.cpu_count()
    if not cpus:
        cpus = int(16)
    p.add_argument('--workers',type=int,default=cpus,
                   help='parallel frame generation or verification workers')
    p.add_argument('--threads',type=int,default=cpus,
                   help='H.264 encoder threads')
    p.add_argument('--seconds',type=float,default=0,help='0 means all')
    p.add_argument('--lossless',action='store_true',
                   help='use original QP 0 output (limited player support) instead of _play.mp4')
    p.add_argument('--skip-verify',action='store_true')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    if a.readability or a.local:
        a.joint=True
    if a.joint:
        if a.mode!='art' or a.candidates!=1:
            p.error('--joint requires --mode art and --candidates 1')
        a.spatial=True
        if a.ecc_rate is None:
            a.ecc_rate=.5
    if a.candidates<1 or (a.candidates>1 and (a.mode!='art' or not a.spatial)):
        p.error('--candidates requires a positive count and --spatial --mode art for multiple candidates')
    if a.ecc_rate is not None and not 0 <= a.ecc_rate <= 1:
        p.error('--ecc-rate must be in 0..1')
    if a.workers < 1 or a.threads < 1:
        p.error('--workers and --threads must be positive')
    if not 1<=a.version<=40 or a.seconds<0:
        p.error('version must be 1..40 and seconds >=0')
    if a.input and (a.demo or a.sample=='all'):
        p.error('--input needs one --sample number or --url')
    if a.demo:
        run(a,SAMPLES[0],None,'demo')
        return
    urls=SAMPLES if a.sample=='all' else [a.url or SAMPLES[int(a.sample)-1]]
    failed=0
    for url in urls:
        try:
            source=a.input or fetch(url)
            run(a,url,source,source.stem)
        except Exception as e:
            failed+=1
            print(f'ERROR {url}: {e}',file=sys.stderr)
    if failed:
        sys.exit(1)

if __name__=='__main__':
    main()
