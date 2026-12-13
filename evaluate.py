"""Repeatable full-length and matched-window QRanimation benchmark."""
from pathlib import Path
import argparse, csv, time, hashlib, os
from concurrent.futures import ProcessPoolExecutor
import av
import numpy as np
from PIL import Image, ImageOps
from main import ROOT, SAMPLES, ordered_map
from qrart import Renderer, readable

BINARY=ROOT/'original'/'binary'
LOCAL=os.environ.get('QR_PRIMARY')=='local'
READABILITY=LOCAL or os.environ.get('QR_PRIMARY')=='readability'
JOINT=READABILITY or os.environ.get('QR_PRIMARY')=='joint'
PRIMARY='local50' if LOCAL else 'readability50' if READABILITY else 'joint50' if JOINT else 'spatial50'
OUT=ROOT/'output'/os.environ.get('QR_EVALUATION_OUTPUT',('local' if LOCAL else 'readability' if READABILITY else 'joint' if JOINT else 'binary')+'_evaluation')
CACHE=OUT/'cache'
PAYLOAD=SAMPLES[0]
N=97
from binary_set import FILMS, SQUARE, WIDE, TALL, GENERATED, DOWNLOADED, source

def category(name):
    if name in SQUARE: return 'square'
    if name in WIDE: return 'wide'
    if name in TALL: return 'tall'
    return 'download'

def video_frames(name,inv=False):
    with av.open(str(source(name,inv))) as c:
        v=c.streams.video[0]
        v.cctx.thread_count=3
        v.cctx.thread_type='AUTO'
        yield from c.decode(v)

def image_of(f):
    if f.format.name in ('yuvj420p','yuv420p') and f.color_range==2:
        # The verified binary files have neutral chroma and full-range luma.
        p=f.planes[0]
        a=np.frombuffer(p,np.uint8).reshape(p.height,-1)[:,:p.width]
        return Image.fromarray(a)
    return f.to_image().convert('L')

def primary(name):
    start=time.time()
    path=CACHE/(name+'.npz')
    if path.exists(): return
    e=Renderer(PAYLOAD,spatial=True,ecc_rate=.5,joint=JOINT,readability=READABILITY,local=LOCAL)
    with av.open(str(source(name))) as c:
        v=c.streams.video[0]
        fps=float(v.average_rate)
        expected=v.frames
    def prepare(f):
        im=image_of(f)
        # Cropping back to the active region is exact: no second resize needed.
        small=ImageOps.contain(im,(N,N),Image.Resampling.LANCZOS)
        qr,fb,words=e.render(small)
        return np.asarray(small),np.packbits(qr[60:1025:10,60:1025:10]<128),fb,words
    rows=[]
    stream=video_frames(name)
    first=next(stream)
    example=prepare(first)
    reference=e.render(first.to_image())
    assert np.array_equal(example[1],np.packbits(reference[0][60:1025:10,60:1025:10]<128))
    assert np.array_equal(e._fit(first.to_image())[0],e._fit(Image.fromarray(example[0]))[0])
    rows.append(example)
    for result in ordered_map(prepare,stream,5):
        rows.append(result)
        if len(rows)%2000==0: print(name,len(rows),'/',expected,round(time.time()-start,1),flush=True)
    assert len(rows)==expected
    gray,bits,fb,words=map(np.array,zip(*rows))
    tmp=path.with_suffix('.temp.npz')
    np.savez(tmp,gray=gray,bits=bits,fb=fb,words=words,fps=fps)
    tmp.replace(path)
    print(name,len(gray),'fallback',sum(fb),'seconds',round(time.time()-start,1),flush=True)

def batch(fn,names,workers):
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(fn,names))


def load_clip(name):
    with np.load(CACHE/(name+'.npz')) as z:
        return (z['gray'],np.unpackbits(z['bits'],axis=1,count=N*N).reshape(-1,N,N).astype(bool),
                z['fb'],z['words'],float(z['fps']))

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def movie(name):
    start=time.time()
    e=Renderer(PAYLOAD,spatial=True,ecc_rate=.5)
    path=OUT/(name+'.mp4')
    gray,code,fb,words,fps=load_clip(name)
    del gray
    with av.open(str(source(name))) as c:
        rate=c.streams.video[0].average_rate
    if not path.exists():
        temp=path.with_suffix('.tmp.mp4')
        with av.open(str(temp),'w',options={'movflags':'+faststart'}) as out:
            st=out.add_stream('libx264',rate=rate)
            st.cctx.width=st.cctx.height=1080
            st.cctx.pix_fmt='yuv420p'
            st.cctx.color_range=1
            st.cctx.options={'preset':'veryfast','threads':'5','qp':'10','profile':'high'}
            for i,mat in enumerate(code):
                yuv=np.full((1620,1080),128,np.uint8)
                yuv[:1080]=e.raster(mat)
                f=av.VideoFrame.from_numpy_buffer(yuv,format='yuv420p')
                f.color_range=1
                f.pts=i
                f.time_base=1/rate
                for packet in st.encode(f): out.mux(packet)
            for packet in st.encode(): out.mux(packet)
        temp.replace(path)
    print(name,'video',round(time.time()-start,1),flush=True)
    status=CACHE/(name+'_decode.npy')
    if status.exists(): return
    def check(item):
        i,frame=item
        a=frame.to_ndarray(format='gray')
        if not np.array_equal(a,e.raster(code[i])):
            raise ValueError(f'{name} {i} saved pixel mismatch')
        return np.asarray(Image.fromarray(a).resize((360,360),Image.Resampling.BOX))
    with av.open(str(path)) as c:
        c.streams.video[0].cctx.thread_count=3
        def pairs():
            last=None
            for img in ordered_map(check,enumerate(c.decode(video=0)),2):
                yield last,img
                last=img
        result=np.array(list(ordered_map(stress,pairs(),4)),np.int8)
    if len(result)!=len(code): raise RuntimeError(name+' frame count')
    np.save(status,result)
    print(name,'passed',result.sum(axis=0),'of',len(result),'time',round(time.time()-start,1),flush=True)

def stress(pair):
    prev,cur=pair
    ok=readable(cur,PAYLOAD)
    if prev is None: return (ok,0,0)
    a=cur.astype(np.uint16)
    return (ok,readable(((a*3+prev+2)//4).astype(np.uint8),PAYLOAD),
            readable(((a+prev+1)//2).astype(np.uint8),PAYLOAD))


def windows(n):
    # Equal number of frames per title, retaining consecutive pairs.
    starts = np.rint((np.arange(6)+.5)*n/6 - 15).astype(int)
    return np.concatenate([np.arange(a,a+30) for a in starts])

def experiment(name):
    gray,base,fb,words,fps=load_clip(name)
    ids=windows(len(gray))
    work=CACHE/(name+'_variants.npz')
    if work.exists():
        with np.load(work) as z:
            if (not LOCAL or 'local_inverse50' in z) and (not READABILITY or 'readability_inverse50' in z) and 'joint_inverse50' in z and 'ids' in z and np.array_equal(ids,z["ids"]): return
    a=gray[ids]
    if JOINT:
        cases={'spatial50':(True,.5,a)}
    else:
        cases={'plain50':(False,.5,a),'spatial0':(True,0,a),'joint50':(True,.5,a)}
    wanted=set(ids)
    inv=np.stack([np.asarray(ImageOps.contain(image_of(f),(N,N),Image.Resampling.LANCZOS))
                  for i,f in enumerate(video_frames(name,True)) if i in wanted])
    cases['inverse50']=(True,.5,inv)
    cases['blocks50']=(True,.5,a)
    cases['blocks_inverse50']=(True,.5,inv)
    cases['joint_inverse50']=(True,.5,inv)
    if READABILITY:
        cases['joint50']=(True,.5,a)
        cases['readability_inverse50']=(True,.5,inv)
    if LOCAL:
        cases={'joint50':(True,.5,a),'joint_inverse50':(True,.5,inv),
               'readability50':(True,.5,a),'readability_inverse50':(True,.5,inv),
               'local_inverse50':(True,.5,inv)}
    record={'ids':ids,'inv':inv}
    for key,(spatial,rate,target) in cases.items():
        engine=Renderer(PAYLOAD,spatial=spatial,ecc_rate=rate,candidates=4 if key.startswith('blocks') else 1,
                        joint=key.startswith('joint'),readability=key.startswith('readability'),local=key.startswith('local'))
        def process(frame):
            raw,fallback,used=engine.render(Image.fromarray(frame))
            return raw[60:1025:10,60:1025:10]<128,fallback,used
        q,falls,counts=map(np.asarray,zip(*ordered_map(process,target,4)))
        record[key]=np.packbits(q.reshape(len(q),-1),axis=1)
        record[key+'_words']=counts
        record[key+'_fb']=falls
    np.savez(work,**record)
    print(name,'matched windows done',flush=True)

def pct(a,b):
    return round(100*int(a)/int(b),3) if b else None

def metrics(name,key,gray,code,fb,words,breaks,decode=None):
    e=Renderer(PAYLOAD,spatial=True,ecc_rate=.5)
    num,h,w=gray.shape
    y,x=(N-h)//2,(N-w)//2
    mask=np.zeros(N*N,bool)
    for loc,_ in e.ecc_groups: mask[loc]=True
    mask=mask.reshape(N,N)[y:y+h,x:x+w]
    v=code[:,y:y+h,x:x+w]
    # Keep only the active image for spatial scores. Count all QR cells for playback.
    m=np.zeros(20,np.int64)
    samples=[]
    for l in range(0,num,128):
        r=min(l+128,num)
        a=gray[l:r]<128
        edge=np.zeros_like(a)
        for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
            p=(slice(None),slice(dy,h),slice(max(0,dx),w+min(0,dx)))
            q=(slice(None),slice(None,h-dy),slice(max(0,-dx),w-max(dx,0)))
            diff=a[p]!=a[q]
            edge[p]|=diff
            edge[q]|=diff
        matched=a==v[l:r]
        correct=matched&mask
        m[:12]+=[correct.sum(),mask.sum()*len(a),(correct&edge).sum(),(mask&edge).sum(),
            (correct&~edge).sum(),(mask&~edge).sum(),(correct&a).sum(),(mask&a).sum(),
            (correct&~a).sum(),(mask&~a).sum(),matched.sum(),matched.size]
        lo=max(1,l)
        changes=v[lo:r]!=v[lo-1:r-1]
        motion=(gray[lo:r]<128)!=(gray[lo-1:r-1]<128)
        use=(~breaks[lo:r])[:,None,None]
        whole=(code[lo:r]!=code[lo-1:r-1])&use
        m[12:]+=[whole.sum(),use.sum()*N*N,(motion&use).sum(),use.sum()*w*h,
                  (changes&~motion&use&mask).sum(),(~motion&use&mask).sum(),
                  (changes&motion&use&mask).sum(),(motion&use&mask).sum()]
        samples.extend((100*correct.sum((1,2))/mask.sum()).tolist())
    row=dict(name=name,category=category(name),method=key,n=num,width=w,height=h,
        coverage=pct(w*h,N*N),fallback=int(fb.sum()),ecc_used=round(words.mean()*100/e.capacity,3),
        active_match=pct(m[10],m[11]),data_match=pct(m[0],m[1]),data_match_p05=round(np.percentile(samples,5),3),
        edge_share=pct(m[3],m[1]),edge_match=pct(m[2],m[3]),inside_match=pct(m[4],m[5]),
        black_match=pct(m[6],m[7]),white_match=pct(m[8],m[9]),
        black_iou=pct(m[6],m[7]+m[9]-m[8]),white_iou=pct(m[8],m[9]+m[7]-m[6]),
        target_flip=pct(m[14],m[15]),qr_flip=pct(m[12],m[13]),still_flip=pct(m[16],m[17]),
        motion_flip=pct(m[18],m[19]))
    if decode is not None:
        a,b,c=decode.sum(axis=0)
        row.update(ok360=int(a),pct360=pct(a,num),pairs=num-1,ok75=int(b),pct75=pct(b,num-1),
                   ok50=int(c),pct50=pct(c,num-1))
    return row

def analyze(name):
    gray,code,fb,words,fps=load_clip(name)
    decode=np.load(CACHE/(name+'_decode.npy'))
    full=metrics(name,PRIMARY,gray,code,fb,words,np.zeros(len(code),bool),decode)
    d,f=np.load(CACHE/(name+'_mixed.npy')).sum(axis=0)
    full.update(ok65=int(d),pct65=pct(d,len(gray)-1),ok60=int(f),pct60=pct(f,len(gray)-1))
    full['fps']=round(fps,3)
    ids=windows(len(gray))
    breaks=np.arange(len(ids))%30==0
    scores=[metrics(name,PRIMARY,gray[ids],code[ids],fb[ids],words[ids],breaks)]
    with np.load(CACHE/(name+'_variants.npz')) as z:
        for key in ('spatial50','plain50','spatial0','inverse50','blocks50','blocks_inverse50','joint50','joint_inverse50','readability50','readability_inverse50','local50','local_inverse50'):
            if key not in z: continue
            ref=z['inv'] if key.endswith('inverse50') else gray[ids]
            mats=np.unpackbits(z[key],axis=1,count=N*N).reshape(-1,N,N).astype(bool)
            scores.append(metrics(name,key,ref,mats,z[key+'_fb'],z[key+'_words'],breaks))
    return full,scores


def trial(name):
    from PIL import ImageFilter
    gray,code,fb,words,fps=load_clip(name)
    ids=windows(len(code))
    e=Renderer(PAYLOAD,spatial=True,ecc_rate=.5)
    def task(pair):
        i,b=pair
        im=Image.fromarray(e.raster(b))
        return np.asarray(im.resize((360,360),Image.Resampling.BOX))
    def checks(i):
        a=imgs[i]
        blur=np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(1.0)))
        small=np.asarray(Image.fromarray(a).resize((240,240),Image.Resampling.BILINEAR))
        r=[readable(a,PAYLOAD),readable(small,PAYLOAD),readable(blur,PAYLOAD)]
        if i%30==0: return r+[0,0,0]
        old=imgs[i-1].astype(np.uint16)
        cur=a.astype(np.uint16)
        for k in (35,40,50):
            mix=((cur*(100-k)+old*k+50)//100).astype(np.uint8)
            r.append(readable(mix,PAYLOAD))
        return r
    from reader_metrics import measure
    scores=[]
    with np.load(CACHE/(name+'_variants.npz')) as z:
        for key in ('spatial50','spatial0','plain50','inverse50','blocks50','blocks_inverse50','joint50','joint_inverse50','readability50','readability_inverse50','local50','local_inverse50'):
            if key!=PRIMARY and key not in z: continue
            mat=code[ids] if key==PRIMARY else np.unpackbits(z[key],axis=1,count=N*N).reshape(-1,N,N)
            imgs=list(ordered_map(task,enumerate(mat),3))
            a,b,c,d,f,g=np.sum(list(ordered_map(checks,range(len(mat)),4)),axis=0)
            scores.append(dict(name=name,method=key,n=len(mat),ok360=a,ok240=b,ok_blur=c,
                               pairs=174,ok65=d,ok60=f,ok50=g,**measure(e,mat,PAYLOAD)))
    print(name,'stress complete',flush=True)
    return scores

def mixed(name):
    e=Renderer(PAYLOAD,spatial=True,ecc_rate=.5)
    gray,code,fb,words,fps=load_clip(name)
    # Exact separable 3x3 BOX reduction for the binary 1080 image.
    idx=(np.arange(1080)-55)//10
    idx[(idx<0)|(idx>=N)]=N
    idx=idx.reshape(-1,3)
    def reduced(b):
        img=np.full((N+1,N+1),255,np.uint16)
        img[:N,:N]=np.where(b,0,255)
        u=(img[:,idx[:,0]]+img[:,idx[:,1]]+img[:,idx[:,2]])//3
        return (u[idx[:,0]]+u[idx[:,1]]+u[idx[:,2]]+1)//3
    assert np.array_equal(reduced(code[0]),Image.fromarray(e.raster(code[0])).resize((360,360),Image.Resampling.BOX))
    def pairs():
        prev=reduced(code[0])
        for b in code[1:]:
            cur=reduced(b)
            yield prev,cur
            prev=cur
    def test(pair):
        old,cur=pair
        return [readable(((cur*(100-k)+old*k+50)//100).astype(np.uint8),PAYLOAD) for k in (35,40)]
    result=np.array(list(ordered_map(test,pairs(),5)),np.int8)
    np.save(CACHE/(name+'_mixed.npy'),result)
    print(name,result.sum(axis=0),flush=True)


def full_video(name):
    primary(name)
    movie(name)
    mixed(name)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',nargs='?',default='all',choices=['all','primary','movie','experiment','summary','trial','mixed','update'])
    p.add_argument('--jobs',type=int,default=4)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--local',action='store_true',help='compare local shaping against joint and readability')
    modes.add_argument('--readability',action='store_true',help='compare mask scoring against joint and spatial modes')
    modes.add_argument('--joint',action='store_true',help='use joint optimization for the full-length videos')
    args=p.parse_args()
    if args.joint or args.readability or args.local:
        JOINT=True
        LOCAL=args.local
        READABILITY=args.readability or LOCAL
        mode='local' if LOCAL else 'readability' if READABILITY else 'joint'
        PRIMARY=mode+'50'
        os.environ['QR_PRIMARY']=mode
        OUT=ROOT/'output'/os.environ.get('QR_EVALUATION_OUTPUT',mode+'_evaluation')
        CACHE=OUT/'cache' 
    # Avoid using a previous run when the renderer or inputs have changed.
    state=OUT/'cache'/'signature.txt'
    fingerprint=hashlib.sha256()
    fingerprint.update(PRIMARY.encode())
    for script in ('local_score.py','mask_score.py','reader_metrics.py','joint.py','main.py','qrart.py','spatial.py','evaluate.py','binary_set.py','uv.lock'):
        fingerprint.update((ROOT/script).read_bytes())
    for path in (source(n,inv) for n in FILMS for inv in (False,True)):
        fingerprint.update(repr((path.name,path.stat().st_size,path.stat().st_mtime_ns)).encode())
    if state.exists() and state.read_text()!=fingerprint.hexdigest():
        OUT=OUT.with_name(('local_evaluation_' if LOCAL else 'readability_evaluation_' if READABILITY else 'joint_evaluation_' if JOINT else 'binary_evaluation_')+fingerprint.hexdigest()[:10])
        os.environ['QR_EVALUATION_OUTPUT']=OUT.name
        CACHE=OUT/'cache'
        state=CACHE/'signature.txt'
    CACHE.mkdir(exist_ok=True,parents=True)
    state.write_text(fingerprint.hexdigest())
    print('Output',OUT)
    if args.stage=='all':
        batch(full_video,sorted(FILMS,key=lambda n:-source(n).stat().st_size),args.jobs)
    for stage,fn in [('primary',primary),('movie',movie),('mixed',mixed),('experiment',experiment)]:
        if args.stage==stage or (args.stage=='all' and stage=='experiment') or (args.stage=='update' and stage in ('mixed','experiment')):
            batch(fn,sorted(FILMS,key=lambda n:-source(n).stat().st_size),args.jobs)
    if args.stage in ('all','update','trial'):
        with ProcessPoolExecutor(args.jobs) as pool:
            write_csv(OUT/'stress.csv',[row for group in pool.map(trial,FILMS) for row in group])
    if args.stage in ('all','update','summary'):
        with ProcessPoolExecutor(args.jobs) as pool:
            results=list(pool.map(analyze,FILMS))
        write_csv(OUT/'full.csv',[a for a,b in results])
        write_csv(OUT/'matched.csv',[s for a,b in results for s in b])
        import subprocess,sys
        subprocess.run([sys.executable,str(ROOT/'evaluation_report.py')],check=True)

