"""Measure iPhone movie frames from the binary_evaluation_ecc0 playback experiment."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import time
import csv
import av
import cv2
import numpy as np
from main import ROOT, SAMPLES, ordered_map
from reader_metrics import read
from qrart import readable

BASE=ROOT/'output'/'binary_evaluation_ecc0'
SRC=BASE/'iphone'
OUT=BASE/'iphone_analysis'
CACHE=OUT/'cache'
URL=SAMPLES[0]
cv2.setNumThreads(1)


def frames(path):
    with av.open(str(path)) as c:
        s=c.streams.video[0]
        s.cctx.thread_count=3
        s.cctx.thread_type='AUTO'
        first=None
        for f in c.decode(s):
            if first is None:
                first=f.pts
            assert f.format.name=='yuv420p10le' and f.color_range==1
            plane=f.planes[0]
            raw=np.frombuffer(plane,np.uint16).reshape(plane.height,-1)[:,:plane.width]
            # Map 10-bit video range to grayscale without taking abs() below black.
            gray=LUT[raw]
            yield float((f.pts-first)*f.time_base),np.ascontiguousarray(np.rot90(gray,f.rotation//90))

LUT=np.clip(np.rint((np.arange(1024)-64)*255/876),0,255).astype(np.uint8)


def check_raw(pair):
    t,img=pair
    zx=readable(img,URL)
    det,cv,err=read(img,URL)
    return t,zx,det,cv,err


def raw(path):
    dest=CACHE/(path.stem+'_raw.npy')
    if dest.exists() and not os.environ.get('IPHONE_REFRESH'):return
    start=time.time()
    with av.open(str(path)) as c:
        n=c.streams.video[0].frames
    result=np.array(list(ordered_map(check_raw,frames(path),2)))
    assert len(result)==n
    np.save(dest,result)
    print(path.stem,n,result[:,1:].sum(axis=0),round(time.time()-start,1),flush=True)


def batch(fn,jobs=6):
    CACHE.mkdir(parents=True,exist_ok=True)
    paths=sorted(SRC.glob('*.MOV'),key=lambda p:-p.stat().st_size)
    with ProcessPoolExecutor(jobs) as pool:
        tasks=[pool.submit(fn,p) for p in paths]
        for item in as_completed(tasks):
            item.result()


from qrart import Renderer
from functools import lru_cache
N=97

@lru_cache(None)
def template(k,d):
    y,x=np.indices((k,k))
    r=np.maximum(abs(x-k//2),abs(y-k//2))
    black=(r==k//2-1)|(r<=k//2-3) if k==9 else (r==2)|(r==0)
    u=cv2.resize((~black).astype(np.uint8)*255,(d,d),interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(u,(3,3),.6)

def locate(a,box,dims,k=9):
    x,y,w,h=box
    crop=a[y:y+h,x:x+w]
    best=(-1.,0,0,0)
    for d in dims:
        if d>min(w,h):continue
        val=cv2.matchTemplate(crop,template(k,d),cv2.TM_CCOEFF_NORMED)
        _,score,_,(cx,cy)=cv2.minMaxLoc(val)
        if score>best[0]:
            best=score,x+cx+(d-1)/2,y+cy+(d-1)/2,d
    return best

def find(im):
    h,w=im.shape
    a=cv2.resize(im,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    x,y=w//4,h//4
    s=min(x,y)
    l=int(s*.9);r=int(s*.10)
    pts=[]
    for i,j in ((-1,-1),(1,-1),(-1,1)):
        box=(x-l if i<0 else x+r,y-l if j<0 else y+r,l-r,l-r)
        pts.append(locate(a,box,range(22,44,2)))
    return np.array(pts)

def trans(H,xy):
    return cv2.perspectiveTransform(np.array(xy,np.float32).reshape(1,-1,2),H)[0]

align=[(x+.5,y+.5) for x in [6,34,62,90] for y in [6,34,62,90] if (x,y) not in [(6,6),(6,90),(90,6)]]
anchors=[(3.5,3.5),(93.5,3.5),(3.5,93.5)]

xy=np.float32(anchors+align)
grid=np.indices((N,N),dtype=np.float32)[::-1].reshape(2,-1).T+.5

def track(img,last):
    if last is None:
        f=find(img)
        if min(f[:,0])<.61:return None,None
        A=cv2.getAffineTransform(xy[:3],np.float32(2*f[:,1:3]+.5))
        last=np.vstack((A,[0.,0.,1.]))
    pred=trans(last,xy)
    pitch=np.linalg.norm(pred[0]-pred[1])/90
    h,w=img.shape
    pts=[];cor=[]
    for j,(x,y) in enumerate(pred):
        k=9 if j<3 else 5
        d=round(pitch*k)
        p=d//2+(24 if j<3 else 19)
        xx,yy=round(x)-p,round(y)-p
        if not (0<=xx<w-2*p and 0<=yy<h-2*p):continue
        val,u,v,_=locate(img,(xx,yy,2*p+1,2*p+1),[d],k)
        if val>.70:
            pts.append((u,v))
            cor.append(j)
    if len(pts)<10:return None,None
    H,ok=cv2.findHomography(xy[cor],np.float32(pts),cv2.RANSAC,2.2)
    if H is None or ok.sum()<10:return None,None
    mapxy=trans(H,grid).reshape(N,N,2)
    avg=cv2.blur(img,(3,3))
    cells=cv2.remap(avg,mapxy,None,cv2.INTER_LINEAR)
    return H,cells

def geom(path):
    dest=CACHE/(path.stem+'_geom.npz')
    if dest.exists() and not os.environ.get('IPHONE_REFRESH'):return
    last=None;Sy=[];mats=[]
    for t,img in frames(path):
        H,cells=track(img,last)
        if H is None and last is not None:
            H,cells=track(img,None)
        if H is None:
            cells=np.zeros((N,N),np.uint8)
        Sy.append(cells)
        mats.append(H if H is not None else np.full((3,3),np.nan))
        last=H
    np.savez(dest,H=mats,cells=Sy)
    print(path.stem,len(Sy),'found',np.isfinite(np.array(mats)[:,0,0]).sum(),flush=True)

from binary_set import FILMS
import itertools

clips={'Arcade':[564,565,566], 'BadApple':[568,569], 'Blocks':[570,571], 'Bloom':[572,573],
       'Cat':[574,575], 'Countdown':[576,577], 'Dance':[578,579], 'Hourglass':[580,581]}
def film(p):
    return next(k for k,v in clips.items() if int(p.stem[-3:]) in v)

def fit(path):
    dest=CACHE/(path.stem+'_match.npz')
    if dest.exists() and not os.environ.get('IPHONE_REFRESH'):return
    name=film(path)
    with np.load(CACHE/(path.stem+'_geom.npz')) as z:
        cells=z['cells'].reshape(-1,N*N)
        H=z['H']
    n=len(cells)
    ref=np.load(BASE/'cache'/(name+'.npy'))
    e=Renderer(URL,spatial=True,ecc_rate=0)
    words=[l for l,_ in e.ecc_groups]
    mask=np.ones(N*N,bool)
    for loc in words:mask[loc]=False
    black=np.median(cells[:,mask & e.base],axis=1).astype(np.float32)
    white=np.median(cells[:,mask & ~e.base],axis=1).astype(np.float32)
    threshold=(black+white)*.5
    code=cells<threshold[:,None]
    fixed_err=np.mean((code[:,mask]!=e.base[mask]),axis=1)
    pitch=np.array([np.linalg.norm(trans(h,anchors)[1]-trans(h,anchors)[0])/90 if np.isfinite(h).all() else 0 for h in H])
    good=(white-black>40)&(fixed_err<.04)&(pitch>4)
    nearest=np.full(n,-1,dtype=np.int32)
    dist=np.full(n,np.nan)
    # All source frames, including repeated poses. An index is not a unique timestamp.
    if good.any():
        d,ind=cv2.batchDistance(np.packbits(code[good],axis=1),ref,cv2.CV_32S,normType=cv2.NORM_HAMMING,K=1)
        dist[good]=d[:,0]/(N*N)
        nearest[good]=ind[:,0]
    ok=good & (dist<.23)
    words_bad=np.full(n,-1,dtype=np.int16)
    middle=np.full(n,np.nan)
    mid_hit=middle.copy()
    trans_rate=middle.copy()
    normalized=middle.copy()
    for lo in range(0,n,80):
        ix=np.flatnonzero(ok[lo:lo+80])+lo
        if not len(ix):continue
        ids=nearest[ix]
        target=np.unpackbits(ref[ids],count=N*N,axis=1).astype(bool)
        diff=target^code[ix]
        err=np.concatenate([diff[:,loc].any(axis=3).sum(axis=2) for loc in words],axis=1)
        words_bad[ix]=err.max(axis=1)
        signal=(white[ix,None]-cells[ix])/(white[ix,None]-black[ix,None])
        mid=(signal>.25)&(signal<.75)
        middle[ix]=mid.mean(axis=1)
        moving=np.zeros_like(mid)
        for offset in [-1,1]:
            adj=np.unpackbits(ref[np.clip(ids+offset,0,len(ref)-1)],axis=1,count=N*N)
            moving|=target!=adj
        mid_hit[ix]=(mid&moving).sum(axis=1)/np.maximum(mid.sum(axis=1),1)
        trans_rate[ix]=moving.mean(axis=1)
        normalized[ix]=np.mean(abs(target.astype(np.float32)-signal),axis=1)
    np.savez(dest,good=good,ok=ok,nearest=nearest,dist=dist,words=words_bad,middle=middle,mid_hit=mid_hit,motion=trans_rate,pitch=pitch,fixed=fixed_err,black=black,white=white,mae=normalized)
    print(path.stem,name,len(cells),int(ok.sum()),np.round(np.percentile(dist[ok]*100,[10,50,90]),2),round(100*np.mean(words_bad[ok]<=13),1),flush=True)

def regions():
    summary=[]
    e=Renderer(URL,spatial=True,ecc_rate=0)
    locs=[loc for loc,_ in e.ecc_groups]
    for path in sorted(SRC.glob('*.MOV')):
        key=path.stem
        name=film(path)
        with np.load(ROOT/'output/binary_evaluation/cache'/(name+'.npz')) as z:
            h,w=z['gray'].shape[1:]
        y,x=(97-h)//2,(97-w)//2
        area=np.zeros((97,97),bool)
        area[y:y+h,x:x+w]=True
        area=area.ravel()
        z=np.load(CACHE/(key+'_match.npz'))
        ok=np.flatnonzero(z['ok'])
        ids=z['nearest']
        b=z['black'];wh=z['white']
        g=np.load(CACHE/(key+'_geom.npz'))['cells'].reshape(-1,N*N)
        refs=np.load(BASE/'cache'/(name+'.npy'))
        within=np.zeros(2,int)
        total=np.zeros((3,2),np.int64)
        for k in range(0,len(ok),128):
            ix=ok[k:k+128]
            v=(wh[ix,None]-g[ix])/(wh[ix,None]-b[ix,None])
            code=np.unpackbits(refs[ids[ix]],count=N*N,axis=1)
            diff=(v>.5)!=code
            if w!=h:
                for j,errors in enumerate([diff&area,diff&~area]):
                    within[j]+=np.count_nonzero(np.concatenate([errors[:,l].any(3).sum(2) for l in locs],1).max(1)<=13)
            middle=(v>.25)&(v<.75)
            moving=np.zeros(diff.shape,bool)
            for d in [-1,1]:
                moving|=np.unpackbits(refs[(ids[ix]+d).clip(0,len(refs)-1)],count=N*N,axis=1)!=code
            for j,m in enumerate((diff,middle,moving)):
                total[j]+=[(m&area).sum(),(m&~area).sum()]
            if key=='IMG_0580' and 332 in ix:
                ex=diff[ix==332]
                print('Hourglass example errors (outside,all,at change)',(ex&~area).sum(),ex.sum(),(moving[ix==332]&ex).sum())
        row=dict(clip=key,name=name,inside_cells=int(area.sum()),outside_cells=int((~area).sum()))
        for j,label in enumerate(('diff','middle','change')):
            r=total[j]
            row[label+'_out_share']=round(100*r[1]/max(r.sum(),1),2)
            row[label+'_in_rate']=round(100*r[0]/(area.sum()*len(ok)),2)
            row[label+'_out_rate']=round(100*r[1]/((~area).sum()*len(ok)),2) if (~area).sum() else None
        row['ideal_outside_within_pct']=round(100*within[0]/len(ok),2) if w!=h else None
        row['ideal_inside_within_pct']=round(100*within[1]/len(ok),2) if w!=h else None
        summary.append(row)
        if w!=h:print(key,name,row['outside_cells'],row['diff_out_share'],row['diff_in_rate'],row['diff_out_rate'],row['middle_out_share'])
    write_csv(OUT/'regions.csv',summary)

from evaluate import write_csv
from local_check import background
import json
from PIL import Image
def rate(a):
    return round(100*float(np.mean(a)),3) if len(a) else None

def run():
    summary=[];rows=[];examples=[];blocks=[];series={}
    for path in sorted(SRC.glob('*.MOV')):
        key=path.stem
        name=film(path)
        a=np.load(CACHE/(key+'_raw.npy'))
        t,zx,det,cv,ex=a.T
        with np.load(CACHE/(key+'_match.npz')) as r:
            stats=dict(r)
        with np.load(CACHE/(key+'_geom.npz')) as r:
            cells=r['cells'].reshape(-1,N*N)
        with av.open(str(path)) as f:
            stream=f.streams.video[0]
            fps=float(stream.average_rate)
            assert stream.frames==len(a)==len(cells)==len(stats['ok'])
        valid=stats['ok'];ids=stats['nearest']
        middle=stats['middle']
        words=stats['words']
        dec=words<=13
        ref=np.load(BASE/'cache'/(name+'.npy'))
        middle_count=int(np.nansum(middle[valid])*N*N+.5)
        hits=np.nansum(stats['mid_hit'][valid]*middle[valid])*N*N
        sub=dict(name=name,clip=key,fps=round(fps,3),seconds=round(float(t[-1]+1/fps),3),
            n=len(a),valid=int(valid.sum()),zx=rate(zx[valid]),cv=rate(cv[valid]),position=rate(det[valid]),
            zx_all=rate(zx),cv_all=rate(cv),exceptions=int(ex.sum()),
            width=round(float(np.median(stats['pitch'][valid])*97),1),
            mid=rate(middle[valid]),near_change=round(100*hits/middle_count,2),
            change=rate(stats['motion'][valid]),hamming=rate(stats['dist'][valid]),
            within=rate(dec[valid]),max_words_med=float(np.median(words[valid])),
            zx_count=int(zx[valid].sum()),cv_count=int(cv[valid].sum()))
        summary.append(sub)
        print(name,key,len(a),int(valid.sum()),sub['zx'],sub['cv'],sub['mid'],sub['near_change'],sub['change'],sub['within'])
        if name=='Blocks':
            bg=np.array([background(i) for i in ids])
            for v in ['white','black','wipe']:
                use=valid&(bg==v)
                blocks.append(dict(clip=key,background=v,n=int(use.sum()),zx=rate(zx[use]),cv=rate(cv[use]),mid=rate(middle[use])))
        for j in range(len(a)):
            row=dict(clip=key,name=name,frame=j,seconds=round(float(t[j]),5),zx=int(zx[j]),det=int(det[j]),cv=int(cv[j]),cv_exception=int(ex[j]),matched=int(valid[j]))
            row.update({k:round(float(stats[k][j]),6) if valid[j] else '' for k in ['nearest','pitch','dist','words','middle','mid_hit','motion','fixed']})
            rows.append(row)
        series[key]=[[round(float(t[j]),3),int(zx[j]),int(cv[j]),int(det[j]),round(100*float(middle[j]),2) if valid[j] else None] for j in range(len(a))]
        if name=='Hourglass':
            j=332 if fps<45 else 658
            assert ids[j]==330
            full=ref[ids[j]]
            g=cells[j]
            v=(stats['white'][j]-g)/(stats['white'][j]-stats['black'][j])
            top=np.unpackbits(full,count=N*N)
            delta=(v>.5)!=top
            if fps<45:
                Image.fromarray((255-255*top).reshape(N,N)).resize((582,582),Image.Resampling.NEAREST).save(OUT/'source.png')
            # Perspective-corrected central point measurements, normalized to the markers.
            Image.fromarray(np.clip(255-255*v,0,255).astype(np.uint8).reshape(N,N)).resize((582,582),Image.Resampling.NEAREST).save(OUT/(key+'.png'))
            examples.append(dict(clip=key,second=round(float(t[j]),3),frame=j,nearest=int(ids[j]),mismatches=int(delta.sum()),words=int(words[j]),mid=round(100*float(middle[j]),2),zx=int(zx[j]),cv=int(cv[j])))
    write_csv(OUT/'summary.csv',summary)
    write_csv(OUT/'frames.csv',rows)
    write_csv(OUT/'blocks.csv',blocks)
    print(examples)
    print('total',sum(r['n'] for r in summary),sum(r['valid'] for r in summary))
    data=json.dumps(dict(summary=summary,series=series,examples=examples,blocks=blocks),separators=(',',':'))
    (CACHE/'report.json').write_text(data,encoding='utf8')
    with (OUT/'regions.csv').open(encoding='utf-8-sig') as f:
        payload=json.loads(data)
        payload['regions']=list(csv.DictReader(f))
        data=json.dumps(payload,separators=(',',':'))
    page=ROOT/'iphone_report.html'
    if page.is_file():
        (OUT/'index.html').write_text(page.read_text(encoding='utf-8-sig').replace('/*DATA*/',data),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',action='store_true',help='recompute even if intermediate results are present')
    args=parser.parse_args()
    if args.refresh:os.environ['IPHONE_REFRESH']='1'
    batch(raw,7)
    batch(geom,5)
    batch(fit,4)
    regions()
    run()

