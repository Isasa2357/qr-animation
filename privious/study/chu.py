"""Adaptation of Chu et al. (2013). 3x3 labels, ECC priority, local MRF sweeps."""
import argparse
from PIL import Image
from common import np,cv2,frames,save
from qrgrid import Grid,resize,combine,tiles,importance
from numba import njit


def codebook(tone=False):
    labels=np.arange(512)
    patterns=((labels[:,None]>>np.arange(9))&1).astype(np.float32)
    # Patch SSIM. Unit range and a uniform 3x3 window.
    mean=patterns.mean(axis=1)
    centered=patterns-mean[:,None]
    cov=centered@centered.T/9
    var=np.diag(cov)
    l=(2*mean[:,None]*mean+.01**2)/(mean[:,None]**2+mean**2+.01**2)
    s=(2*cov+.03**2)/(var[:,None]+var+.03**2)
    d=np.clip((1-l*s)/2,0,1)
    if tone:
        # Experimental extension for flat black/white silhouettes: on a constant
        # patch, SSIM alone barely distinguishes one dot from a solid block.
        d=.25*d+.75*abs(mean[:,None]-mean)
    # Replace the paper's measured reliability table with a deterministic
    # sampling model of subcell blur, threshold error, and center jitter.
    rng=np.random.default_rng(2013)
    y,x=np.mgrid[-1:2,-1:2].reshape(2,9)
    dx,dy=rng.normal(0,.28,(2,4096,1))
    sigma=rng.uniform(.25,.66,(4096,1))
    kernels=np.exp(-((x-dx)**2+(y-dy)**2)/(2*sigma**2))
    kernels/=kernels.sum(axis=1)[:,None]
    observed=patterns@kernels.astype(np.float32).T > rng.uniform(.36,.64,4096)
    rel=(observed==patterns[:,4,None]).mean(axis=1).astype(np.float32)
    # Order the eight best compatible patterns for quantized importance.
    # Include the solid code color and the center-corrected original patch.
    lut=np.empty((2,16,512,10),np.int32)
    for center in (0,1):
        valid=labels[patterns[:,4]==center]
        for w in range(16):
            score=d[:,valid]+1.35*np.exp(-w/15)*(1-rel[valid])
            lut[center,w,:,:8]=valid[np.argsort(score,axis=1,kind='stable')[:,:8]]
            lut[center,w,:,8]=511*center
            lut[center,w,:,9]=(labels & ~16)|(16*center)
    return patterns.astype(np.uint8).reshape(-1,3,3)*255,d,rel,lut


@njit(cache=True,nogil=True)
def refine(src, white, fixed, free, weight, dist, rel, lut):
    n=len(src)
    labels=np.where(white,511,0)
    for i in range(n):
        for j in range(n):
            if not fixed[i,j]:
                labels[i,j]=lut[int(white[i,j]),int(weight[i,j]*15),src[i,j],0]
    # Checkerboard coordinate descent instead of multi-label graph cuts.
    for sweep in range(3):
        for color in range(2):
            for i in range(n):
                for j in range((color+i)%2,n,2):
                    if fixed[i,j]:
                        continue
                    original=src[i,j]
                    best=1e6
                    w=weight[i,j]
                    for c in range(2):
                        if not free[i,j] and c!=int(white[i,j]):
                            continue
                        for candidate in lut[c,int(w*15),original]:
                            reliability=rel[candidate] if c==int(white[i,j]) else 0.
                            cost=dist[original,candidate]+1.35*np.exp(-w)*(1-reliability)
                            for di,dj in ((0,1),(0,-1),(1,0),(-1,0)):
                                y,x=i+di,j+dj
                                if 0<=x<n and 0<=y<n and not fixed[y,x]:
                                    cost+=.2*np.exp(-dist[original,src[y,x]])*dist[candidate,labels[y,x]]
                            if cost<best:
                                labels[i,j]=candidate
                                best=cost
    return labels


def chu(stream,tone=False):
    grid=Grid(5,'L')
    n=grid.n
    patterns,d,rel,lut=codebook(tone)
    white=~grid.qr
    for frame in stream:
        gray=resize(frame,3*n)
        # Floyd-Steinberg for the input halftone.
        binary=np.array(Image.fromarray(gray).convert('1'),np.uint8)
        patches=tiles(binary,n).reshape(n,n,9)
        src=(patches@(1<<np.arange(9))).astype(np.int32)
        weight=np.clip(importance(gray,n)*1.5,0,1)
        # One pass of RS priority scheduling. Release at most half the
        # correctable words, avoiding words that already match at the center.
        priority=weight.ravel()[grid.cells].mean(axis=1)
        mismatch=((binary[1::3,1::3]!=white).ravel()[grid.cells]).any(axis=1)
        free=np.zeros_like(white)
        for block,words in grid.groups:
            budget=(block.total_count-block.data_count)//4
            active=np.array(words)[mismatch[words]]
            order=active[np.argsort(-priority[active],kind='stable')[:budget]]
            free.ravel()[grid.cells[order]]=True
        labels=refine(src,white,grid.function,free,weight,d,rel,lut)
        yield combine(patterns[labels])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--tone',action='store_true')
    args=p.parse_args()
    save('chu_tone' if args.tone else 'chu',chu(frames(),args.tone),888,args.overwrite)
