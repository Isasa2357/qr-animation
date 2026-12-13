"""Shape the padding target locally, then repair residual long runs within RS limits."""
import numpy as np
from numba import njit
from mask_score import delta, refine
from joint import optimize as joint_search


@njit(cache=True, nogil=True)
def lengths(code):
    """Lengths of the two same-color runs through each cell."""
    n=len(code)
    result=np.empty((2,n,n),np.int32)
    for axis in range(2):
        for i in range(n):
            line=code[i,:] if axis==0 else code[:,i]
            lo=0
            for j in range(1,n+1):
                if j==n or line[j]!=line[lo]:
                    for t in range(lo,j):
                        if axis==0:
                            result[0,i,t]=j-lo
                        else:
                            result[1,t,i]=j-lo
                    lo=j
    return result


@njit(cache=True, nogil=True)
def shape(code, eligible):
    """Evaluate both polarities in clipped windows and break long stripes."""
    n=len(code)
    spans=lengths(code)
    prefix=np.zeros((n+1,n+1),np.int32)
    pick=np.zeros_like(code)
    for y in range(n):
        row=0
        for x in range(n):
            row+=int(code[y,x])
            prefix[y+1,x+1]=prefix[y,x+1]+row
    for y in range(n):
        for x in range(n):
            if not eligible[y,x]:
                continue
            # A stable permutation per tile limits clustering. Vary the phase
            # and slope across tiles to avoid a single repeating diagonal.
            tile=((x//5)*12347+(y//5)*25717+(x//5)*(y//5)*29)%65521
            if (x+(2+tile%2)*y+tile//31)%5:
                continue
            pressure=0.
            for radius,weight in ((2,0.45),(4,0.35),(7,0.20)):
                top=max(y-radius,0)
                bot=min(y+radius+1,n)
                left=max(x-radius,0)
                right=min(x+radius+1,n)
                black=prefix[bot,right]-prefix[top,right]-prefix[bot,left]+prefix[top,left]
                p=black/((bot-top)*(right-left))
                if not code[y,x]:
                    p=1.-p
                pressure+=weight*max(0.,(p-.78)/.22)
            longest=max(spans[0,y,x],spans[1,y,x])
            pressure+=min(0.4,max(0,longest-10)**2/500.)
            threshold=((x*12347+y*25717+x*y*29)%65521)/65521.
            pick[y,x]=pressure>threshold
    return pick


@njit(cache=True)
def _extra(k):
    return max(0,k-12)**2


@njit(cache=True)
def _line_delta(row,k):
    # Quadratic surcharge for runs longer than 12, including joins on reversal.
    left=right=0
    for i in range(k-1,-1,-1):
        if row[i]!=row[k-1]:
            break
        left+=1
    for i in range(k+1,len(row)):
        if row[i]!=row[k+1]:
            break
        right+=1
    same_l=left>0 and row[k-1]==row[k]
    same_r=right>0 and row[k+1]==row[k]
    a=left if same_l else 0
    b=right if same_r else 0
    return (_extra(a)+_extra(b)-_extra(a+b+1)
            +_extra(left-a+right-b+1)-_extra(left-a)-_extra(right-b))


@njit(cache=True,nogil=True)
def repair(code,ref,words,blocks,limits,edges,active,want):
    """Spend available words on isolated breaks only when the total loss drops."""
    n=len(code)
    used=np.zeros(len(limits),np.int32)
    diff=np.zeros(len(words),np.int32)
    for w in range(len(words)):
        for loc in words[w]:
            if ref[loc]!=code[loc//n,loc%n]:
                diff[w]+=1
        used[blocks[w]]+=int(diff[w]>0)
    count=int(code.sum())
    # Two passes also catch long runs created by joins in the first pass.
    for _ in range(2):
        spans=lengths(code)
        for w in range(len(words)):
            block=blocks[w]
            if diff[w]==0 and used[block]>=limits[block]:
                continue
            best=0
            winner=-1
            for idx in words[w]:
                y,x=idx//n,idx%n
                longest=max(spans[0,y,x],spans[1,y,x])
                if longest<=16:
                    continue
                if edges[y,x]>0:
                    # A notch on a long straight boundary is allowed only if
                    # an intact parallel strip remains. Keep thin strokes intact.
                    if longest<36 or x<1 or y<1 or x>=n-1 or y>=n-1:
                        continue
                    vertical=spans[1,y,x]>=spans[0,y,x]
                    backed=False
                    for side in (-1,1):
                        solid=True
                        for k in (-1,0,1):
                            j=y+(k if vertical else side)
                            i=x+(side if vertical else k)
                            if code[j,i]!=code[y,x] or want[j*n+i]!=want[idx] or not active[j,i]:
                                solid=False
                        backed|=solid
                    if not backed:
                        continue
                a,b,d,g=delta(code,y,x,count)
                cost=a+b+d+g+_line_delta(code[y,:],x)+_line_delta(code[:,x],y)
                if active[y,x]:
                    loss=180 if edges[y,x]>0 else 24
                    cost+=loss if code[y,x]==want[idx] else -loss
                # Prefer words already damaged. Avoid consuming reserve for a minor gain.
                if not diff[w]:
                    cost+=32
                if cost<best:
                    best=cost
                    winner=idx
            if winner>=0:
                y,x=winner//n,winner%n
                was=diff[w]>0
                diff[w]+=1 if ref[winner]==code[y,x] else -1
                used[block]+=int(diff[w]>0)-int(was)
                code[y,x]=not code[y,x]
                count+=2*int(code[y,x])-1
    if np.any(used>limits):
        raise RuntimeError("Local QR word limit exceeded")
    return int(used.sum())


def layout(engine):
    words=[]; blocks=[]; limits=[]
    for i,(loc,_,limit) in enumerate(engine.joint_blocks):
        words.append(loc.reshape(-1,8))
        blocks.extend([i]*(len(loc)//8))
        limits.append(limit)
    words=np.concatenate(words)
    free=np.zeros(engine.n**2,bool)
    free[words]=True
    return words,np.asarray(blocks),np.asarray(limits),free


def target(engine,want,active,edges):
    n=engine.n
    free=engine.local_layout[3]
    # Function patterns and margins contribute context but cannot be picked.
    ideal=np.where(free & active.ravel(),want,engine.base).reshape(n,n)
    eligible=free.reshape(n,n) & active & (edges==0)
    return want ^ shape(ideal,eligible).ravel()


def optimize(engine,gray,region):
    seed,want,active,edges,priority,goal=engine._spatial_plan(gray,region,local=True)
    ref,out,_=joint_search(seed,engine.joint_blocks,goal,active,edges,priority)
    words,blocks,limits,_=engine.local_layout
    mutable=words[(ref[words]!=out[words]).any(axis=1)].ravel()
    code=out.reshape(engine.n,engine.n)
    refine(code,mutable,goal,active,edges)
    used=repair(code,ref,words,blocks,limits,edges,active,want)
    return ref,out,used
