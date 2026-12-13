"""uv run --locked python reader_check.py [output/readability_evaluation --readability]"""
import cv2
import csv
import numpy as np
from evaluate import Renderer, PAYLOAD, ROOT, ordered_map, readable, Image
from pathlib import Path
from sys import argv

directories=[v for v in argv[1:] if v!='--readability']
folder=Path(directories[0]) if directories else ROOT/'output'/('readability_evaluation' if '--readability' in argv else 'joint_evaluation')
dst=folder/'reader_check'
dst.mkdir(exist_ok=True)
cv2.setNumThreads(1)
e=Renderer(PAYLOAD,joint=True,ecc_rate=.5,readability='--readability' in argv)
base=e.raster(e.base.reshape(e.n,e.n))
names=['Countdown','Dance','Hourglass']
sizes=[540,1080]
rows=[]
tests=[]

def read(item):
    n,i,t,kind,size,im=item
    test=cv2.resize(im,(size,size),interpolation=cv2.INTER_AREA)
    from reader_metrics import read as detect
    points,ok,error=detect(test,PAYLOAD)
    return dict(name=n,frame=i,seconds=round(t,4),kind=kind,side=size,
                points=points,opencv_ok=ok,opencv_error=error,
                zxing_ok=int(readable(test,PAYLOAD)))

for size in sizes:
    rows.append(read(('standard',0,0,'standard',size,base)))
    Image.fromarray(cv2.resize(base,(size,size),interpolation=cv2.INTER_AREA)).save(dst/f'standard_{size}.png')
print('standard',rows,flush=True)
for name in names:
    with np.load(folder/'cache'/(name+'.npz')) as z:
        b=z['bits']
        ids=np.floor((np.arange(60)+.5)*len(b)/60).astype(int)
        fps=float(z['fps'])
        small=z['gray'][ids]
        displayed=np.unpackbits(b[ids],axis=1,count=97**2).reshape(-1,97,97)
        print(name,'exact repeat count',np.sum(np.all(b[1:]==b[:-1],axis=1)),'of',len(b)-1)
    def generate(j):
        canvas,region=e._fit(Image.fromarray(small[j]))
        ref,screen,spent=e._joint_blocks(255-np.asarray(canvas,dtype=np.int16),region)
        assert np.array_equal(screen.reshape(97,97),displayed[j])
        return [e.raster(v.reshape(97,97)) for v in (ref,screen)]
    ims=list(ordered_map(generate,range(len(ids)),5))
    items=((name,int(idx),idx/fps,kind,size,im)
           for idx,pair in zip(ids,ims)
           for kind,im in zip(['reference','display'],pair) for size in sizes)
    answers=list(ordered_map(read,items,5))
    rows.extend(answers)
    for size in sizes:
        for k in ['reference','display']:
            a=[r for r in answers if r['side']==size and r['kind']==k]
            print(name,size,k,*[sum(r[m] for r in a) for m in ('points','opencv_ok','zxing_ok')],flush=True)
    at540=[a for a in answers if a['side']==540 and a['kind']=='display']
    # Single static examples to present on the same display, with and without ECC edits.
    for ok in [0,1]:
        matches=[j for j,r in enumerate(at540) if r['opencv_ok']==ok]
        if not matches: continue
        j=matches[len(matches)//2]
        key=f'{name}_{ids[j]}'
        tests.append((name,at540[j]['seconds'],key,ok))
        for kind,im in zip(['reference','display'],ims[j]):
            for size in sizes:
                Image.fromarray(cv2.resize(im,(size,size),interpolation=cv2.INTER_AREA)).save(dst/f'{key}_{kind}_{size}.png')
with (dst/'readers.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
print(tests)

import json
page="""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QRanimation | 静止画での読み取り比較</title>
<style>body{font:16px/1.55 "Yu Gothic UI",sans-serif;color:#15303e;background:#eaf0f3;text-align:center;margin:0 auto;max-width:1160px}h1{font-size:21px;margin:12px 0 2px}button,select{cursor:pointer;font:inherit;border-radius:5px;border:1px solid #aaafb4;color:#143348;background:white;padding:5px 10px;margin:4px}button.on{color:white;background:#006c65}img{display:block;margin:8px auto;max-width:96vw;max-height:66vh;height:auto;width:auto}p{margin:6px 10px}small{display:block;color:#435968;padding:6px}a{color:#006c65}</style>
<h1>静止画の読み取り比較</h1><p>表示サイズと撮影距離を固定して、同じフレームを切り替えてください。</p>
<select id="shot"></select><select id="side"><option>540</option><option>1080</option></select> px
<div id="modes"><button>通常のQR</button><button>パディング変更のみ</button><button>完成版</button></div>
<img id="qr" alt="検証用のQRコード"><small id="size"></small>
<p>3条件とも同じBad Apple!! のURLです。パディング変更のみの画像は、完成版と同じパディングを使い、意図的なコードワードの書き換えを除いています。</p>
<small>OpenCVでの成否が異なる例を選んでいます。iPhoneでの成否は未測定です。<a href="readers.csv">全測定結果のCSV</a></small>
<script>
const data=__TESTS__,shot=document.getElementById('shot'),side=document.getElementById('side'),qr=document.getElementById('qr');
data.forEach(([n,t,k])=>shot.add(new Option(n+'  '+t.toFixed(2)+' 秒',k)));
const buttons=[...document.querySelectorAll('button')]; let mode=0;
function show(){buttons.forEach((b,j)=>b.classList.toggle('on',j===mode));
qr.src=(mode===0?'standard':shot.value+(mode===1?'_reference':'_display'))+'_'+side.value+'.png'}
function dimensions(){document.getElementById('size').textContent='表示幅 '+qr.clientWidth+' CSS px　／　画像幅 '+qr.naturalWidth+' px'}
qr.onload=dimensions;window.onresize=dimensions;
buttons.forEach((b,i)=>b.onclick=()=>{mode=i;show()});shot.onchange=side.onchange=show;show();
</script></html>"""
(dst/'index.html').write_text(page.replace('__TESTS__',json.dumps(tests)),encoding='utf8')

