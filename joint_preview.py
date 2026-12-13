"""Render aligned clips of the three methods. Input is the --joint or --readability evaluation cache."""
from pathlib import Path
import sys
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from evaluate import FILMS, PAYLOAD, Renderer, ordered_map, ROOT

def reel(directory,readability=False,local=False):
    engine1=Renderer(PAYLOAD,spatial=True,ecc_rate=.5)
    engine4=Renderer(PAYLOAD,spatial=True,ecc_rate=.5,candidates=4)
    if readability:
        engine4=Renderer(PAYLOAD,joint=True)
    if local:
        engine1=Renderer(PAYLOAD,joint=True)
        engine4=Renderer(PAYLOAD,readability=True)
    path=directory/'comparison.mp4'
    tmp=directory/'comparison.tmp.mp4'
    width,height=1152,1320
    font=ImageFont.truetype('C:/Windows/Fonts/meiryob.ttc',26)
    small=ImageFont.truetype('C:/Windows/Fonts/meiryo.ttc',20)
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
         '-r','30','-i','pipe:0','-an','-c:v','libx264','-threads','5','-preset','veryfast',
         '-pix_fmt','yuv420p','-crf','13','-movflags','+faststart',str(tmp)]
    def compare(g):
        source=Image.fromarray(g)
        return [engine.render(source)[0][60:1025:10,60:1025:10]<128 for engine in (engine1,engine4)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for count,name in enumerate(FILMS,1):
            with np.load(directory/'cache'/(name+'.npz')) as z:
                fps=float(z['fps'])
                start={'Dance':36,'BadApple':26,'Countdown':16}.get(name,.65)
                ids=np.rint((start+np.arange(90)/30)*fps).astype(int)
                gray=z['gray'][ids]
                code=np.unpackbits(z['bits'][ids],axis=1,count=97*97).reshape(-1,97,97).astype(bool)
            _,h,w=gray.shape
            canvas=Image.new('RGB',(width,height),'#112635')
            d=ImageDraw.Draw(canvas)
            d.text((32,15),f'{count:02}  /  14     {name}',font=font,fill='#e8f2fa')
            d.text((1120,18),'V20 M     ·     ECC 50%     ·     30 fps',font=small,fill='#9edbd8',anchor='ra')
            labels=(['目標画像','同時最適化','読み取り重視','局所最適化'] if local else
                    ['目標画像','空間最適化  1候補','同時最適化','読み取り重視'] if readability else
                    ['目標画像','従来  1候補','従来  4候補','同時最適化'])
            for k,label in enumerate(labels):
                x=26+564*(k%2)
                y=72+616*(k//2)
                d.text((x,y),label,font=font,fill='#5aefd7' if k==3 else '#ffffff')
                if k==0:
                    d.text((x+534,y+5),f'{w} × {h}',font=small,fill='#c2cfd4',anchor='ra')
                d.rectangle((x,y+48,x+535,y+583),'#8ca0ae' if k==0 else '#ffffff')
            for i,(one,four) in enumerate(ordered_map(compare,gray,6)):
                target=np.full((97,97),147,np.uint8)
                target[(97-h)//2:(97-h)//2+h,(97-w)//2:(97-w)//2+w]=np.where(gray[i]<128,0,255)
                for j,raw in enumerate([target,one,four,code[i]]):
                    a=Image.fromarray(raw if not j else ~raw)
                    canvas.paste(a.resize((485,485),Image.Resampling.NEAREST),(51+564*(j%2),145+616*(j//2)))
                d.rectangle((28,1306,28+round(1096*(i+1)/90),1310),'#5aefd7')
                if i==18 and count==1: canvas.save(directory/'comparison.png')
                proc.stdin.write(canvas.tobytes())
            print(name,flush=True)
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('ffmpeg failed')
    tmp.replace(path)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("directory",nargs="?",type=Path)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--local',action='store_true')
    modes.add_argument('--readability',action='store_true')
    args=p.parse_args()
    reel(args.directory or ROOT/'output'/('local_evaluation' if args.local else 'readability_evaluation' if args.readability else 'joint_evaluation'),args.readability,args.local)

