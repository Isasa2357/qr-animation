"""Convert the selected local evaluation sources to lossless black/white pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import time

import av
import numpy as np
from numba import njit

BASE = Path(__file__).resolve().parent / 'original' / 'binary'
# Source stems or YouTube IDs, short names, threshold on limited-range 8-bit Y.
SOURCES = [
    ('MMlmgSKbfRk','Dance',126),
    ('yMsy8ArCzZ4','Countdown',98),
    ('BadApple','BadApple',126),
]


def get_source(key):
    matches = [p for p in BASE.iterdir() if p.is_file()
               and (p.stem==key or p.stem.endswith('['+key+']'))]
    if len(matches)!=1:
        raise ValueError(f'Expected one source for {key}, found {len(matches)}')
    return matches[0]


def encode(src, threshold, files):
    filters = ("[0:v:0]split=2[a][b];"
               f"[a]lutyuv=y='if(lt(val,{threshold}),0,255)':u=128:v=128,setparams=range=full[x];"
               f"[b]lutyuv=y='if(lt(val,{threshold}),255,0)':u=128:v=128,setparams=range=full[y]")
    cmd = ['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-n','-xerror',
           '-threads','6','-i',str(src),'-filter_complex_threads','4','-filter_complex',filters]
    audio = ['-c:a','copy'] if src.suffix=='.mp4' else ['-c:a','aac','-b:a','160k']
    for label, target in zip(('[x]','[y]'),files):
        cmd += ['-map',label,'-map','0:a:0','-fps_mode','passthrough','-enc_time_base','demux',
                '-c:v','libx264','-preset','ultrafast','-threads','6','-qp','0','-pix_fmt','yuv420p',
                '-color_range','pc',*audio,'-movflags','+faststart',str(target)]
    subprocess.run(cmd,check=True)


@njit(cache=True,nogil=True)
def verify_planes(a, b, width, neutral):
    # Only visible pixels count. The decoder can pad the end of a scanline.
    errors = 0
    for y in range(a.shape[0]):
        for x in range(width):
            u,v = int(a[y,x]),int(b[y,x])
            if neutral:
                errors += (u != 128 or v != 128)
            else:
                errors += ((u != 0 and u != 255) or u+v != 255)
    return errors


def array(plane):
    return np.frombuffer(plane,np.uint8).reshape(plane.height,plane.line_size)


def verify(src, files):
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','packet=pts:stream=time_base,width,height,color_range,pix_fmt',
        '-of','json',str(src)]))
    info=probe['streams'][0]
    if info['color_range']!='tv' or info['pix_fmt']!='yuv420p':
        raise RuntimeError('Source needs 8-bit limited-range YUV 4:2:0')
    tb=Fraction(info['time_base'])
    pts=sorted(int(p['pts']) for p in probe['packets'])
    with av.open(str(files[0])) as a, av.open(str(files[1])) as b:
        for handle in (a,b):
            if not handle.streams.audio or not handle.streams.audio[0].duration:
                raise RuntimeError('Missing audio')
            decoder=handle.streams.video[0].cctx
            decoder.thread_count=4
            decoder.thread_type='AUTO'
        for i,(ts,f,g) in enumerate(zip(pts,a.decode(video=0),b.decode(video=0),strict=True)):
            for frame in (f,g):
                if (frame.width,frame.height)!=(info['width'],info['height']) or frame.color_range!=2:
                    raise RuntimeError(f'Size/range mismatch at {i}')
                if frame.time_base*frame.pts != ts*tb:
                    raise RuntimeError(f'Timestamp mismatch at {i}: {frame.time_base*frame.pts} vs {ts*tb}')
                if frame.format.name not in ('yuvj420p','yuv420p'):
                    raise RuntimeError(frame.format.name)
            for k,(u,v) in enumerate(zip(f.planes,g.planes,strict=True)):
                if verify_planes(array(u),array(v),u.width,k!=0):
                    raise RuntimeError(f'Nonbinary or noncomplementary frame {i}, plane {k}')
            if i%3000==2999:
                print(src.stem[-13:],i+1,'checked',flush=True)
    return info['width'],info['height'],len(pts)


def process(entry, check_only):
    key,name,cut=entry
    src=get_source(key)
    files=[BASE/'normal'/(name+'.mp4'),BASE/'inverted'/(name+'_inverted.mp4')]
    start=time.monotonic()
    if check_only:
        stats=verify(src,files)
    else:
        for path in files:
            path.parent.mkdir(exist_ok=True)
            if path.exists():
                raise FileExistsError(path)
        tmp=[p.with_suffix(f'.{os.getpid()}.tmp.mp4') for p in files]
        print(name,'encoding',flush=True)
        try:
            encode(src,cut,tmp)
            print(name,'encoded',round(time.monotonic()-start,1),flush=True)
            stats=verify(src,tmp)
            for temp,final in zip(tmp,files):
                temp.rename(final)
        finally:
            for temp in tmp:
                temp.unlink(missing_ok=True)
    print(name,stats,'verified',round(time.monotonic()-start,1),flush=True)
    return [name,src.name,*stats,cut,*(p.relative_to(BASE).as_posix() for p in files)]


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('names',nargs='*')
    args=parser.parse_args()
    jobs=[e for e in SOURCES if not args.names or e[1] in args.names]
    if set(args.names)-{e[1] for e in jobs}:
        parser.error('Unknown input name')
    with ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(lambda e:process(e,args.verify_only),jobs))
    if len(rows)==len(SOURCES):
        with (BASE/'binary_pairs.csv').open('w',newline='',encoding='utf-8-sig') as report:
            writer=csv.writer(report)
            writer.writerow(['name','original','width','height','frames','threshold_y','normal','inverted'])
            writer.writerows(rows)
