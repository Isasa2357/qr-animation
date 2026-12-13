"""Build local HTML from evaluation CSVs and the stored QR matrices."""
import base64, io, json
from evaluate import *

def rows(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def diagnostics():
    """Pair the separate whole-clip, uniformly spaced observations by frame ID."""
    import csv
    paths=[OUT.parent/'joint_evaluation'/'reader_check'/'readers.csv', OUT/'reader_check'/'readers.csv']
    if not READABILITY or not all(p.is_file() for p in paths):
        return []
    def load(path):
        with path.open(encoding='utf-8-sig') as f:
            return {(r['name'],int(r['frame']),int(r['side'])):r for r in csv.DictReader(f) if r['kind']=='display'}
    before,after=map(load,paths)
    if not before or before.keys()!=after.keys():
        return []
    result=[]
    for name in dict.fromkeys(k[0] for k in after):
        for side in (540,1080):
            keys=[k for k in after if k[0]==name and k[2]==side]
            if keys:
                result.append([name,side,len(keys),*[sum(int(data[k]['opencv_ok']) for k in keys)
                                                      for data in (before,after)]])
    return result


def thumbnail(a):
    s=io.BytesIO()
    Image.fromarray(a).save(s,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(s.getvalue()).decode()

def previews(name):
    gray,q,_,_,fps=load_clip(name)
    n,h,w=gray.shape
    y,x=(97-h)//2,(97-w)//2
    shots=[]
    with np.load(CACHE/(name+'_variants.npz')) as v:
        for j in range(15,180,30):
            i=int(v['ids'][j])
            target=np.full((97,97),186,np.uint8)
            target[y:y+h,x:x+w]=np.where(gray[i]<128,0,255)
            def symbol(key):
                if key==PRIMARY:
                    return q[i]
                return np.unpackbits(v[key][j],count=N*N).reshape(N,N).astype(bool)
            shots.append([round(i/fps,3),thumbnail(target),*[
                thumbnail(~symbol(k)) for k in (('joint50','readability50','local50') if LOCAL else ('spatial50','joint50','readability50') if READABILITY else ('spatial50','blocks50','joint50'))]])
    return shots

if __name__=='__main__':
    package=dict(primary=PRIMARY,full=rows('full'),matched=rows('matched'),stress=rows('stress'),
                 examples={name:previews(name) for name in FILMS})
    package['control']=rows('control') if (OUT/'control.csv').exists() else []
    package['uniform']=diagnostics()
    package['paired']=READABILITY and all((OUT.parent/'joint_evaluation'/(name+'.mp4')).is_file() for name in FILMS)
    package['polarity']=rows('reader_check/blocks_paired') if LOCAL and (OUT/'reader_check/blocks_paired.csv').is_file() else []
    package['motion']=rows('reader_check/motion') if LOCAL and (OUT/'reader_check/motion.csv').is_file() else []
    if LOCAL:
        package['paired']=package['paired'] and all((OUT.parent/'readability_evaluation'/(name+'.mp4')).is_file() for name in FILMS)
    package['diagnostics']=(OUT/'reader_check'/'index.html').exists()
    package['reel']=(OUT/'comparison.mp4').is_file()
    page=(ROOT/'evaluation_template.html').read_text(encoding='utf-8-sig')
    (OUT/'index.html').write_text(page.replace('/*DATA*/',json.dumps(package)),encoding='utf-8')

