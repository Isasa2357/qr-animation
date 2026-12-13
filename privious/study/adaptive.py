"""Independent adaptations for video input. See README for assumptions."""
from common import frames, save, cv2, np
from qrgrid import Grid, resize, tiles, combine, center_mask, importance
from itertools import islice
import argparse


def vaqrc(stream):
    # Only a high-level description was available. Our choice of objective:
    # account for darkness, edges and compatibility with the previous frame.
    grid=Grid(20,'M')
    n=grid.n
    q=(~grid.qr).astype(np.float32)
    strengths=np.array([.48,.68,.86,1.],np.float32)[:,None,None]
    areas=np.array([.16,.16,.36,.36],np.float32)[:,None,None]
    masks=np.stack([center_mask(10,d) for d in (4,4,6,6)])
    previous=None
    for frame in stream:
        img=resize(frame,n*10)
        patches=tiles(img,n)
        mean=cv2.resize(img,(n,n),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
        center=patches[:,:,3:7,3:7].mean(axis=(2,3),dtype=np.float32)/255.
        edge=abs(mean-cv2.blur(mean,(3,3)))
        contrast=abs(q-center)
        # A stronger core gives a larger sampling margin against blur.
        predicted=contrast*(1-strengths)+np.maximum(0,.36-areas)*abs(q-mean)
        cost=areas*contrast*strengths*(1+4*edge)+8*np.maximum(predicted-.21,0)**2
        if previous is not None:
            old_mean,old_choice=previous
            hold=np.exp(-8*abs(mean-old_mean))
            cost+=.12*hold*(np.arange(4)[:,None,None]!=old_choice)
        choice=cost.argmin(axis=0)
        previous=mean,choice
        result=patches.copy()
        # Group by choice to avoid per-module Python loops.
        for k,mask in enumerate(masks):
            active=(choice==k)&~grid.function
            core=result[active]
            val=core[:,mask]
            core[:,mask]=np.rint(val+(q[active,None]*255-val)*strengths[k,0,0]).astype(np.uint8)
            result[active]=core
        result[grid.function]=q[grid.function,None,None]*255
        yield combine(result)


def colored(stream):
    # First stage uses equal-weight saliency, edge and contrast and a local
    # Gaussian vote. Second stage substitutes constrained luminance projection.
    grid=Grid(5,'L')
    n=grid.n
    p=12
    g=cv2.getGaussianKernel(p,2.2,cv2.CV_32F)
    gaussian=g@g.T
    mask=center_mask(p,6)
    for frame in stream:
        img=resize(frame,n*p)
        pri=importance(img,n)
        patches=tiles(img,n)
        mean=patches.mean(axis=(2,3),dtype=np.float32)
        threshold=cv2.blur(mean,(5,5))
        vote=(patches>threshold[:,:,None,None]).astype(np.float32)
        vote=np.sum(vote*gaussian,axis=(2,3))
        # Constant windows give no local contrast. Use their absolute tone.
        flat=(cv2.dilate(mean,None)-cv2.erode(mean,None))<2
        dark=np.where(flat,mean<128,vote<.5)
        dark=grid.match(dark,pri)
        limit=np.clip(threshold,92,163)
        lo=(limit-68).astype(np.uint8)
        hi=(limit+68).astype(np.uint8)
        out=patches.copy()
        c=patches[:,:,mask]
        out[:,:,mask]=np.where(dark[:,:,None],np.minimum(c,lo[:,:,None]),np.maximum(c,hi[:,:,None]))
        out[grid.function]=(~dark[grid.function,None,None])*255
        yield combine(out)


def hlg(stream):
    # AnimateQR Eqs 1, 7-10 on source frames, with direct luminance updates
    # instead of a learned diffusion model. The original image remains the prior.
    grid=Grid(5,'L')
    n=grid.n
    p=12
    masks=np.stack([center_mask(p,d) for d in (12,6,4)])
    # Three concentric scales. The innermost is rounded to even width for centering.
    levels=np.array([[0,0,0],[0,0,1],[0,1,0],[1,0,0],
                     [0,1,1],[1,0,1],[1,1,0],[1,1,1]],np.float32)
    guide=np.clip(np.tensordot(levels,masks.astype(np.float32),axes=1)*.46,0,1)
    while True:
        clip=[resize(f,n*p) for f in islice(stream,16)]
        if not clip:
            return
        keys=sorted(set([0,min(7,len(clip)-1),len(clip)-1]))
        qr={}
        for i in keys:
            v=cv2.resize(clip[i],(n,n),interpolation=cv2.INTER_AREA)
            qr[i]=grid.match(v<128,abs(v.astype(np.float32)-127.5))
        for i,img in enumerate(clip):
            idx=min(keys,key=lambda k:abs(k-i))
            target=(~qr[idx]).astype(np.float32)
            pixels=tiles(img,n).astype(np.float32)/255.
            out=pixels.copy()
            state=np.ones((n,n),np.int8)
            for step in range(6):
                # Apply the active scales. Use a soft central readout as a decoder.
                out+=(target[:,:,None,None]-out)*guide[state]
                sampled=out[:,:,3:9,3:9].mean(axis=(2,3))
                error=abs(sampled-target)>.30
                state=np.clip(state+np.where(error,1,-1),0,7).astype(np.int8)
            if i in keys:
                # Pixel-space substitute for keyframe latent refinement.
                c=out[:,:,3:9,3:9]
                val=np.where(target>.5,.82,.18)
                for _ in range(3):
                    residual=val-c.mean(axis=(2,3))
                    delta=np.where(target>.5,np.maximum(0,residual),np.minimum(0,residual))
                    np.clip(c+delta[:,:,None,None],0,1,out=c)
            out[grid.function]=target[grid.function,None,None]
            yield combine(np.rint(out*255).astype(np.uint8))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=['vaqrc','colored','hlg'])
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args()
    save(args.name,globals()[args.name](frames()),970 if args.name=='vaqrc' else 888,args.overwrite)
