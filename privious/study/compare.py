"""Synchronize the nine views at their original 30 fps."""
from subprocess import run
import os
from pathlib import Path
import argparse

here=Path(__file__).resolve().parent
out=here/'output'
tiles=[
    ('original','Bad Apple!!','SOURCE'),
    ('chu','Halftone  /  Approx.','V5 L'),
    ('chu_tone','Halftone  /  Tone added','V5 L'),
    ('horse6','Zheng 2026  /  Outline','V6 L'),
    ('horse20_reset','Zheng 2026  /  Reset','V20 M'),
    ('horse20','Zheng 2026  /  History','V20 M'),
    ('vaqrc','V-AQRC  /  Approx.','V20 M'),
    ('colored','Colored-QRNet  /  Approx.','V5 L'),
    ('hlg','AnimateQR  /  HLG only','V5 L'),
]
font=(Path(os.environ['WINDIR'])/'Fonts'/'arialbd.ttf').as_posix().replace(':',r'\:')
parser=argparse.ArgumentParser()
parser.add_argument('--overwrite',action='store_true')
args=parser.parse_args()
opts=['ffmpeg','-hide_banner','-loglevel','error','-y' if args.overwrite else '-n']
filters=[]
for i,(name,title,detail) in enumerate(tiles):
    src=out/f'BadApple_{name}.mp4'
    if name=='original':
        src=here.parents[1]/'original'/'BadApple.mp4'
    opts+=['-threads','2','-i',str(src)]
    scale='scale=576:576:flags=area' if i else 'scale=576:432:flags=lanczos,pad=576:576:0:72:color=black'
    txt=f"drawtext=fontfile='{font}':expansion=none"
    color='0x83e2d3' if name.startswith('horse') or i==0 else '0xffce8a'
    filters.append(f'[{i}:v]{scale},setsar=1,format=yuv420p,pad=640:640:32:54:color=0x111923,'
        f"{txt}:text='{title}':fontsize=24:fontcolor=white:x=32:y=15,"
        f"{txt}:text='{detail}':fontsize=19:fontcolor={color}:x=w-text_w-32:y=19[v{i}]")
filters.append(''.join(f'[v{i}]' for i in range(9))+'xstack=inputs=9:grid=3x3:shortest=1[grid]')
opts+=['-filter_complex_threads','8','-filter_complex',';'.join(filters),'-map','[grid]','-an']
run(opts+['-ss','9.3','-frames:v','1',str(out/'grid.png')],check=True)
run(['ffmpeg','-loglevel','error',opts[4],'-i',str(out/'grid.png'),'-vf','scale=1050:-2',
     '-frames:v','1',str(out/'preview.png')],check=True)
run(opts+['-c:v','libx264','-threads','12','-preset','veryfast','-crf','14',
     '-pix_fmt','yuv420p','-movflags','+faststart',str(out/'BadApple_study.mp4')],check=True)
