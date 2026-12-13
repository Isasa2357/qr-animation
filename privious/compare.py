"""Assemble a synchronized contact sheet and a full-length comparison."""
import os
from pathlib import Path
from subprocess import run

HERE = Path(__file__).resolve().parent
out = HERE/'output'
tiles = [
    ('source', 'Bad Apple!!', 'ORIGINAL'),
    ('current0', 'Current    /    ECC 0%', 'V20 M'),
    ('current', 'Current    /    ECC 50%', 'V20 M'),
    ('zheng5', 'Zheng    /    Pattern', 'V13 L   5 fps'),
    ('zheng10', 'Zheng    /    Solid', 'V13 L   10 fps'),
    ('zheng20', 'Zheng    /    Pattern', 'V20 M   30 fps'),
    ('nico', 'Nico    /    Approximation', 'V20 M'),
    ('amazing', 'Amazing-QR', 'V20 M'),
    ('halftone', 'Halftone QR', 'V5 L'),
]
font = (Path(os.environ['WINDIR'])/'Fonts'/'arialbd.ttf').as_posix().replace(':',r'\:')
args = ['ffmpeg','-hide_banner','-loglevel','error','-n']
filters = []
for i,(key, label, details) in enumerate(tiles):
    source = HERE.parent/'original'/'BadApple.mp4' if not i else out/f'BadApple_{key}.mp4'
    if not source.is_file():
        raise FileNotFoundError(source)
    args.extend(['-threads','2','-i', str(source)])
    scale = 'scale=576:432:flags=lanczos,pad=576:576:0:72:color=black' if not i else 'scale=576:576:flags=area'
    params = f"drawtext=fontfile='{font}':expansion=none"
    filters.append(
        f'[{i}:v]{scale},setsar=1,format=yuv420p,pad=640:640:32:54:color=0x111923,'
        f"{params}:text='{label}':fontsize=24:fontcolor=white:x=32:y=15,"
        f"{params}:text='{details}':fontsize=19:fontcolor=0x83e2d3:x=w-text_w-32:y=19[v{i}]")
filters.append(''.join(f'[v{i}]' for i in range(9))+'xstack=inputs=9:grid=3x3:shortest=1[grid]')
movie = out/'BadApple_comparison.mp4'
run(args+['-filter_complex_threads','8','-filter_complex',';'.join(filters),
          '-map','[grid]','-an','-c:v','libx264','-threads','12','-preset','veryfast',
          '-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],check=True)
run(['ffmpeg','-loglevel','error','-n','-ss','9.3','-i',str(movie),'-frames:v','1',
     str(out/'BadApple_comparison.png')],check=True)
run(['ffmpeg','-loglevel','error','-n','-i',str(out/'BadApple_comparison.png'),
     '-vf','scale=960:-2','-frames:v','1',str(out/'view.png')],check=True)
