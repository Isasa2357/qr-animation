"""Same-time reader diagnostics, including two synthetic exposure mixtures."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from evaluate import ROOT, PAYLOAD, Renderer, N, ordered_map, write_csv, readable
from reader_metrics import read


def background(i):
    # Conservative pure-background spans from silhouettes.frame. Exclude the wipe.
    u=(i%180)/180
    if .39<u<.80:
        return 'wipe'
    return 'black' if ((u>=.80) != (i>=180)) else 'white'


def paired_blocks(folder,engine):
    """Same poses in both polarities, omitting mixed backgrounds."""
    rows=[]
    with np.load(folder/'cache/Blocks_variants.npz') as v, np.load(folder/'cache/Blocks.npz') as z:
        ids=v['ids']
        picks=[j for j,i in enumerate(ids) if background(i)!='wipe']
        for method in ('joint','readability','local'):
            normal=z['bits'][ids] if method=='local' else v[method+'50']
            inverted=v[method+'_inverse50']
            for color in ('black','white'):
                def pair(j):
                    inv=background(ids[j])!=color
                    bits=(inverted if inv else normal)[j]
                    mat=np.unpackbits(bits,count=N*N).reshape(N,N)
                    im=engine.raster(mat)
                    a=read(cv2.resize(im,(540,540),interpolation=cv2.INTER_AREA),PAYLOAD)
                    b=read(im,PAYLOAD)
                    return dict(frame=ids[j],method=method,color=color,inverted=inv,
                                cv540=a[1],cv1080=b[1],exceptions=a[2]+b[2])
                rows.extend(ordered_map(pair,picks,5))
    write_csv(folder/'reader_check/blocks_paired.csv',rows)


def check(folder):
    e=Renderer(PAYLOAD)
    cv2.setNumThreads(1)
    dest=folder/'reader_check'
    dest.mkdir(exist_ok=True)
    rows=[]
    methods={'joint':folder.parent/'joint_evaluation','readability':folder.parent/'readability_evaluation','local':folder}
    for name in ('Hourglass','Jelly','Countdown','Dance','Blocks'):
        original=None
        for method,path in methods.items():
            with np.load(path/'cache'/(name+'.npz')) as z:
                fps=float(z['fps'])
                bits=z['bits']
                ids=np.floor((np.arange(60)+.5)*len(bits)/60).astype(int)
                if name=='Blocks':
                    ids=np.arange(1,len(bits))
                gray=z['gray'][np.stack((ids-1,ids))]
                if original is None:
                    original=gray
                    rate=fps
                if not np.array_equal(gray,original) or fps!=rate:
                    raise ValueError('Source frames or frame rates differ')
                pairs=np.unpackbits(bits[np.stack((ids-1,ids),axis=1)],axis=2,count=N*N).reshape(-1,2,N,N)
            def test(j):
                prev,cur=pairs[j]
                full=e.raster(cur)
                a,b=[cv2.resize(im,(540,540),interpolation=cv2.INTER_AREA) for im in (e.raster(prev),full)]
                mix75=cv2.addWeighted(b,.75,a,.25,0)
                mix60=cv2.addWeighted(b,.6,a,.4,0)
                mix50=cv2.addWeighted(b,.5,a,.5,0)
                result=dict(name=name,method=method,frame=ids[j],seconds=round(ids[j]/fps,4),
                            flip_pct=round(100*np.mean(prev!=cur),4))
                result['background']=''
                if name=='Blocks':
                    i=int(ids[j])
                    result['background']=background(i) if background(i)==background(i-1) else 'wipe'
                for key,im in [('full',full),('static',b),('mix75',mix75),('mix60',mix60),('mix50',mix50)]:
                    detect,ok,error=read(im,PAYLOAD)
                    result[key+'_points']=detect
                    result[key+'_cv']=ok
                    result[key+'_exception']=error
                    result[key+'_zx']=int(readable(im,PAYLOAD))
                sample=(j%60==29) if name=='Blocks' else (j%10==5)
                if sample:
                    Image.fromarray(full).convert('1').save(dest/f'{name}_{j}_{method}.png')
                result['image']=f'{name}_{j}_{method}.png' if sample else ''
                return result
            result=list(ordered_map(test,range(len(ids)),5))
            rows.extend(result)
            print(name,method,*[sum(r[key+'_cv'] for r in result) for key in ('full','static','mix60','mix50')],flush=True)
    write_csv(dest/'motion.csv',rows)
    paired_blocks(folder,e)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path,nargs='?',default=ROOT/'output'/'local_evaluation')
    check(p.parse_args().folder)
