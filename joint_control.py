"""Isolate re-solving the padding from the change in ECC scoring on the matched clips."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import evaluate as ev
from qrart import Renderer, readable
from joint import EDGE_EXTRA


def control(frame, engine):
    canvas,region=engine._fit(Image.fromarray(frame))
    gray=255-np.asarray(canvas,np.int16)
    out,want,active,edges=engine._spatial_reference(gray,region)
    cost=(active.ravel() & (out!=want))*(1+EDGE_EXTRA*(edges.ravel()>0))
    spent=engine._correct(out,want,cost)
    code=out.reshape(97,97)
    img=Image.fromarray(engine.raster(code))
    if not readable(img,ev.PAYLOAD):
        raise RuntimeError('Control failed to decode')
    return code,spent,np.asarray(img.resize((360,360),Image.Resampling.BOX))


def ablate(name):
    engine=Renderer(ev.PAYLOAD,spatial=True,ecc_rate=.5)
    with np.load(ev.CACHE/(name+'.npz')) as z:
        ids=ev.windows(len(z['bits']))
        frames=z['gray'][ids]
        actual=np.unpackbits(z['bits'][ids],axis=1,count=97**2).reshape(-1,97,97).astype(bool)
    rows=list(ev.ordered_map(lambda a:control(a,engine),frames,4))
    code,spent,small=map(np.stack,zip(*rows))
    cuts=np.arange(len(code))%30==0
    stats=ev.metrics(name,'fixed50',frames,code,np.zeros(len(code)),spent,cuts)
    stats['changed_frames']=int((code!=actual).any((1,2)).sum())
    def decode(i):
        cur=small[i].astype(np.uint16)
        old=small[i-1].astype(np.uint16)
        return readable(((3*cur+2*old+2)//5).astype(np.uint8),ev.PAYLOAD)
    stats['pairs']=np.count_nonzero(~cuts)
    stats['ok60']=sum(ev.ordered_map(decode,np.flatnonzero(~cuts),3))
    print(name,stats['changed_frames'],stats['data_match'],flush=True)
    return stats


def worker_init(directory):
    ev.CACHE=directory/'cache'


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else ev.ROOT/'output'/'joint_evaluation'
    with ProcessPoolExecutor(3,initializer=worker_init,initargs=(dest,)) as pool:
        ev.write_csv(dest/'control.csv',list(pool.map(ablate,ev.FILMS)))

