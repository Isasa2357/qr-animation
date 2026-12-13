"""QR mask penalties and edge-aware shaping of an art symbol (no decoder feedback)."""
import numpy as np
from numba import njit


@njit(cache=True)
def _balance(count, area):
    return 10*int(abs(float(count)/area*100.-50.)/5.)


@njit(cache=True, nogil=True)
def penalties(code):
    """N1..N4 as used in python-qrcode 8.2, on the final, masked symbol."""
    n = len(code)
    n1 = n2 = n3 = count = 0
    for y in range(n):
        for x in range(n):
            c = code[y,x]
            count += int(c)
            if x and y and c == code[y-1,x] == code[y,x-1] == code[y-1,x-1]:
                n2 += 3
    for axis in range(2):
        for i in range(n):
            run = bits = 0
            last = False
            for j in range(n):
                c = code[i,j] if axis==0 else code[j,i]
                run = run+1 if c==last else 1
                last = c
                if run >= 5:
                    n1 += 3 if run==5 else 1
                bits = ((bits << 1) | int(c)) & 2047
                if j>=10 and (bits==0b10111010000 or bits==0b00001011101):
                    n3 += 40
    return n1,n2,n3,_balance(count,n*n)


@njit(cache=True)
def _run(length):
    return length-2 if length>=5 else 0


@njit(cache=True)
def _finder(window):
    return int(window==0b10111010000 or window==0b00001011101)


@njit(cache=True)
def delta(code,y,x,count):
    """Exact penalty changes for one tentative bit flip, including overlapping windows."""
    n = len(code)
    c = code[y,x]
    a = b = d = 0
    for i in range(max(y-1,0),min(y+1,n-1)):
        for j in range(max(x-1,0),min(x+1,n-1)):
            same = int(code[i,j]==c)+int(code[i+1,j]==c)+int(code[i,j+1]==c)+int(code[i+1,j+1]==c)
            b += 3*(int(same==1)-int(same==4))
    for axis in range(2):
        row = code[y,:] if axis==0 else code[:,x]
        k = x if axis==0 else y
        left = k-1
        right = k+1
        while left>=0 and row[left]==row[k-1]:
            left -= 1
        while right<n and row[right]==row[k+1]:
            right += 1
        l = k-1-left
        r = right-k-1
        before = after = 1
        if l and row[k-1]==c:
            before += l
            a += _run(l)
        else:
            after += l
            a -= _run(l)
        if r and row[k+1]==c:
            before += r
            a += _run(r)
        else:
            after += r
            a -= _run(r)
        a += _run(after)-_run(before)
        bits = 0
        start = max(0,k-10)
        for i in range(start,min(n,k+11)):
            bits = ((bits<<1) | int(row[i])) & 2047
            if i-start>=10:
                d += 40*(_finder(bits^(1<<(i-k)))-_finder(bits))
    return a,b,d,_balance(count+1-2*int(c),n*n)-_balance(count,n*n)


def texture(want, active, edges, fixed, initial):
    """Break up extensive flat fields. A staggered 5-cell spacing avoids a solid grid."""
    n=len(active)
    y,x=np.indices((n,n))
    imbalance=abs(initial.mean()-.5)
    # Bias the pilot pattern only in large uniform interiors of the dominant polarity.
    strength=np.clip((imbalance-.10)/.13,0.,1.)
    pick=((x+3*y)%5==0) & active & (edges==0) & ~fixed
    pick &= want.reshape(n,n)==(initial.mean()>=.5)
    # Spatially stable, frame-independent thresholds.
    pick &= ((x*12347+y*25717+x*y*29)%65521)<strength*65521
    return pick.ravel()


@njit(cache=True, nogil=True)
def refine(code, mutable, want, active, edges):
    """Coordinate descent restricted to words already charged to ECC."""
    count=int(code.sum())
    for iteration in range(2):
        improved=False
        for idx in mutable:
            y=idx//len(code)
            x=idx%len(code)
            c=code[y,x]
            if edges[y,x]>0:
                continue
            a,b,d,g=delta(code,y,x,count)
            # Preserve visual features. A solid run plus a solid patch can pay
            # for a dot, but a short run alone cannot. Margin bits are free.
            loss=0
            if active[y,x]:
                loss=16 if c==want[idx] else -16
            if a+b+d+g+loss<0:
                code[y,x]=not c
                count+=1-2*int(c)
                improved=True
        if not improved:
            break


def objective(code,want,active,edges):
    n1,n2,n3,n4=penalties(code)
    diff=(code.ravel()!=want)&active.ravel()
    error=int(diff.sum())+3*int((diff & (edges.ravel()>0)).sum())
    return n1+n2+n3+100*n4+10*error

def optimize(engine, gray, region):
    from joint import optimize as search
    from spatial import match
    ref,want,active,edges,priority=engine._spatial_plan(gray,region)
    n=engine.n
    def candidate(seed,goal):
        ref,out,changed=search(seed,engine.joint_blocks,goal,active,edges,priority)
        mutable=[]
        for loc,_ in engine.ecc_groups:
            mutable.append(loc[(ref[loc]!=out[loc]).any(axis=2)].ravel())
        matrix=out.reshape(n,n)
        refine(matrix,np.concatenate(mutable),want,active,edges)
        used=0
        for loc,limit in engine.ecc_groups:
            counts=(ref[loc]!=out[loc]).any(axis=2).sum(axis=1)
            if (counts>limit).any():
                raise RuntimeError('Word limit exceeded')
            used+=int(counts.sum())
        return objective(matrix,want,active,edges),ref,out,used

    best=candidate(ref,want)
    fixed=np.ones(n*n,bool)
    for loc,_ in engine.ecc_groups:
        fixed[loc]=False
    pick=texture(want,active,edges,fixed.reshape(n,n),best[2])
    if pick.any():
        # The adjusted target is also used during ECC selection. Otherwise the
        # correction pass would undo the very breaks chosen during padding.
        new=want^pick
        seed=match(engine.base,engine.systems,new,priority)
        alt=candidate(seed,new)
        if alt[0]<best[0]:
            best=alt
    return best[1:]

