"""Original binary loop sources. Run uv run --locked python motion_samples.py."""
from math import sin, cos, tau, pi, floor
from pathlib import Path
import subprocess
import sys
import av
import numpy as np
from PIL import Image, ImageDraw, ImageChops
from koi import smooth, SIZE, FPS, SECONDS

OUT = Path(__file__).resolve().parent / 'original' / 'binary' / 'normal'
N = SECONDS * FPS
S = SIZE / 1000

class Paper:
    def __init__(self, bg=255):
        self.im = Image.new('L',(SIZE,SIZE),bg)
        self.d = ImageDraw.Draw(self.im)

    def poly(self, pts, c=0):
        self.d.polygon(np.rint(np.asarray(pts)*S).astype(int).ravel().tolist(),c)

    def oval(self,x,y,w,h,c=0):
        self.d.ellipse(tuple(round(i*S) for i in (x-w,y-h,x+w,y+h)),c)

    def shape(self,pts,c=0):
        self.poly(smooth(pts,True),c)


def alpine(p,t):
    # Three repeating depth planes in a high-contrast landscape.
    sx = 696 + 103*cos(t*tau)
    sy = 154 + 16*sin(t*tau)
    p.oval(sx,sy,106,106)
    for x,y,w in [(170,96,230),(840,174,282),(996,205,148),(399,185,130),(30,128,90)]:
        for j in (0,1):
            xx=x-1280*t+j*1280
            p.shape([(xx-w*.5,y),(xx+w*.10,y-9),(xx+w*.5,y),(xx,y+6)],0)
            # The cloud cuts through the disc.
            wide=w
            if abs(xx-sx)<wide/2+108 and abs(y-sy)<105:
                l=max(xx-wide/2,sx-(106**2-(y-sy)**2)**.5)
                r=min(xx+wide/2,sx+(106**2-(y-sy)**2)**.5)
                if r>l: p.poly([(l,y-5),(r,y-5),(r,y+5),(l,y+5)],255)

    # Faceted ridges and sharp-edged snow fields.
    for j in range(3):
        for cx,h,w in [(80,156,238),(407,108,208),(620,235,306),(979,161,247),(1190,110,189)]:
            x=cx-1420*t+1420*j
            if not -w<x<1000+w: continue
            def ridge(points,c):
                p.poly([(x+u*w,414-v*h) for u,v in points],c)
            ridge([(-1,0),(-.61,.36),(-.53,.38),(-.19,.83),(-.13,.83),(0,1),
                   (.34,.68),(.45,.65),(1,0)],0)
            ridge([(-.84,.10),(-.2,.73),(-.12,.73),(-.01,.93),(-.12,.56),
                   (.10,.70),(.29,.57),(.04,.60),(-.30,.18),(-.16,.47)],255)
            ridge([(.08,.89),(.34,.62),(.46,.58),(.76,.23),(.36,.52)],255)
    p.poly([(0,383),(1000,383),(1000,455),(0,455)],0)
    for i in range(19):
        x=i*60
        y=389+15*sin(x*.011+tau*t*2)
        p.oval(x,y,56,18,255)
    p.poly([(0,391+15*sin(t*tau*2))]+[(x,389+15*sin(x*.011+tau*t*2)) for x in range(0,1051,15)]+[(1050,500),(0,500)],255)
    for i in range(23):
        x=(i*68-1564*t+160)%1564-160
        y=366+24*cos(i*1.47)
        h=48+47*(.5+.5*sin(i*3.96))
        for k in range(3):
            f=.14+.055*k
            p.poly([(x-f*h,y-.49*h+.25*k*h),(x,y-h+.21*k*h),(x+f*h,y-.49*h+.25*k*h)])
        p.poly([(x-4,y-15),(x+4,y-15),(x+4,y+20),(x-4,y+20)])
    # Distant birds
    for i in range(3):
        x=(147+1280*t+57*i)%1280-100
        y=92+24*i+13*sin(t*tau+i)
        b=19*cos(tau*8*t+i)
        p.shape([(x-30,y-b),(x,y),(x+30,y-b-6),(x+8,y+9),(x,y+15),(x-8,y+8)])


def rabbit(p,t):
    # One stride covers 820 units. Body follows a flight arc between landings.
    stride = 8*t
    u = (stride+.5)%1-.5
    k = floor(stride+.5)
    lift = (1+cos(tau*u))*.5
    height = [108,92,133,204,114,98,190,116][k%8]
    y = 691-height*lift
    x = 476+54*sin(t*tau-.6)+16*sin(tau*t*2)
    lean=.20*sin(tau*u)+.025
    elong= .86 + .18*lift
    c,b=cos(lean),sin(lean)
    def local(points):
        return np.array(points) @ np.array([[c*elong,b*elong],[-b,c]])+[x,y]
    def pos(a,b):
        return local([(a,b)])[0]
    def curve(points,fill=0):
        p.shape(local(points),fill)
    def dot(a,b,w,h,fill=0):
        h0,h1=pos(a,b)
        p.oval(h0,h1,w,h,fill)

    # Limb positions run from fully extended flight through contact, swing and recovery.
    # Keyframes interpolate in world coordinates so feet can stay planted.
    ground=828
    def cycle(poses,phase):
        z=(phase%1)*len(poses)
        i=int(z)
        a,b,c,d=[np.asarray(poses[(i+j)%len(poses)]) for j in (-1,0,1,2)]
        q=z-i
        return b+.5*q*(c-a+q*(2*a-5*b+4*c-d+q*(3*(b-c)+d-a)))
    fore=[[(207,71),(307,76),(364,68)],[(189,92),(281,119),(337,120)],
          [(146,94),(195,160),(245,161)],[(79,91),(109,137),(158,137)],
          [(45,88),(6,124),(55,124)],[(27,69),(40,94),(67,125)],
          [(67,53),(122,87),(115,124)],[(141,63),(226,70),(271,101)]]
    hind=[[(-148,62),(-288,82),(-394,91)],[(-131,80),(-258,119),(-349,145)],
          [(-67,91),(-175,153),(-220,196)],[(12,85),(-50,114),(48,137)],
          [(29,67),(9,128),(116,124)],[(13,80),(-84,117),(20,137)],
          [(-48,63),(-185,134),(-85,161)],[(-130,77),(-273,128),(-318,162)]]
    def leg(front,far):
        root=pos(89 if front else -104,8)
        phase=u+(.083 if far else -.02)
        pts=cycle(fore if front else hind,phase)
        pts+=np.array([x-22*far,y-16*far])
        if height>150: pts[:,1]-=(height-150)*.28*lift
        pts[:,1]=np.minimum(ground-12,pts[:,1])
        pts=np.vstack((root,pts))
        # Tapered sections allow a bend at knee, hock and paw.
        widths=[35,21,12,10] if front else [61,42,16,12]
        for a,b,wa,wb in zip(pts[:-1],pts[1:],widths,widths[1:]):
            v=b-a
            n=np.array([-v[1],v[0]])/max(np.linalg.norm(v),1)
            p.poly([a+n*wa,b+n*wb,b-n*wb,a-n*wa])
            p.oval(*b,wb,wb)

    leg(False,1)
    leg(True,1)
    # Tail and back
    curve([(-141,22),(-192,7),(-229,-34),(-207,-32),(-217,-48),(-173,-42),(-141,-21)])
    hump=29*(1-lift)
    curve([(-170,22),(-165,-40),(-119,-75-hump),(-29,-67-hump),(61,-53),
           (130,-76),(156,-33),(151,19),(106,66),(59,73),(8,56),(-50,60),(-109,73)])
    # Paired swept ears with independent flexion.
    for far in [1,0]:
        ang=.24+.43*(1-lift)+.13*sin(u*tau+.7)+.25*far
        direction=np.array([-cos(ang),-sin(ang)])
        normal=np.array([-sin(ang),cos(ang)])
        def ear(pts,color):
            curve([[157, -80]+direction*a+normal*b for a,b in pts], color)
        ear([(0,16),(68,27),(148,22),(215-14*far,-8),(168,-30),(102,-28),(17,-11)],0)
        ear([(31,7),(94,9),(181-16*far,-8),(126,-13),(81,-6)],255)
    curve([(110,-41),(133,-101),(171,-129),(217,-126),(252,-98),
           (280,-63),(262,-42),(235,-34),(183,-27),(139,-5)])
    dot(215,-88,14,15,255)
    dot(218,-89,7,8)
    dot(215,-93,2,3,255)
    curve([(253,-65),(276,-68),(268,-57)],255)
    curve([(159,-36),(192,-26),(227,-33),(176,-17),(127,19)],255)
    leg(True,0)
    leg(False,0)
    curve([(-141,18),(-123,-22),(-72,-27),(-106,-13)],255)
    curve([(-51,-17),(-18,11),(-32,51),(-32,16)],255)
    dot(-195,-18,12,9,255)
    # Cast shadow narrows on the higher jumps.
    p.oval(x,831,171-65*lift,10+5*(1-lift))


def meadow(p,t):
    p.poly([(0,849),(1000,849),(1000,1000),(0,1000)])
    for i in range(20):
        x=(i*82-6560*t+92)%1640-92
        w=27+18*sin(3.2*i)
        for j in range(3):
            q=x+25*j
            p.poly([(q,868),(q-w,814+9*j),(q+17,838+2*j),(q+25,868)])
    for i in range(12):
        x=(i*137-8200*t+170)%1640-170
        y=885+36*(i%3)
        w=110+54*sin(i*1.8)
        p.shape([(x-w/2,y+6),(x+w/2,y-8),(x+w*.13,y+8)],255)


def hare(i):
    # A travelling diagonal shadow changes the valley from day to night.
    t=(i%(N//2))/(N//2)
    p=Paper()
    alpine(p,t)
    meadow(p,t)
    # A white keyline separates airborne ears from the mountain silhouette.
    layer=Paper()
    rabbit(layer,t)
    ink=ImageChops.invert(layer.im)
    for a in np.arange(12)*tau/12:
        p.im.paste(255,(round(12*cos(a)),round(12*sin(a)),SIZE+round(12*cos(a)),SIZE+round(12*sin(a))),ink)
    p.im.paste(0,(0,0,SIZE,SIZE),ink)
    front=2350-3490*t
    cut=Paper(0)
    cut.poly([(front-240,0),(front+240,1000),(2700,1000),(2700,0)],255)
    result=ImageChops.difference(p.im,cut.im)
    return result if i<N//2 else ImageChops.invert(result)


def arcade(i):
    """Pinhole projection of a vaulted gallery. Positive world Y is up."""
    t=tau*i/N
    p=Paper(0)
    # The track advances by 6 bays. Offset, elevation, roll and speed
    # return to their initial values and derivatives after one full lap.
    spacing=4.2
    travel=6*i/N+.22*sin(2*t)+.05*sin(3*t)
    x0=.79*sin(2*t+.1)
    y0=1.83+.73*cos(2*t+.6)
    roll=.15*sin(2*t-.55)+.035*sin(5*t)
    focal=606+60*cos(t)
    center=np.array([500+156*cos(t+.25),502+116*sin(2*t)])
    transform=focal*np.array([[cos(roll),sin(roll)],[sin(roll),-cos(roll)]])
    def project(x,y,z):
        return ((x-x0)/z,(y-y0)/z)
    def face(points,color):
        p.poly(np.asarray(points)@transform+center,color)
    def plane(x0a,y0a,x1a,y1a,z,c):
        face([project(x,y,z) for x,y in [(x0a,y0a),(x1a,y0a),(x1a,y1a),(x0a,y1a)]],c)
    def deck(x1,x2,y,z1,z2,c):
        face([project(x,y,z) for x,z in ((x1,z1),(x1,z2),(x2,z2),(x2,z1))],c)
    def wall(x,y1,y2,z1,z2,c):
        face([project(x,y,z) for y,z in ((y1,z1),(y1,z2),(y2,z2),(y2,z1))],c)

    # Checkerboard, black inlaid borders, and a recessed skylight.
    near=.32
    deck(-3,3,0,near,1000,255)
    deck(-1.47,1.47,5.6,near,1000,255)
    for sign in (-1,1):
        deck(sign*1.72,sign*1.88,0,near,1000,0)
        deck(sign*1.68,sign*1.86,5.6,near,1000,255)
        wall(sign*2.65,.14,.22,near,1000,255)
    tile=spacing/6
    for j in range(49):
        z=(j-(travel*6)%1)*tile
        if z+tile<=near: continue
        for k in range(-2,2):
            if (k+j+floor(travel*6))%2:
                deck(k*tile,(k+1)*tile,0,max(z,near),z+tile,0)
    theta=np.linspace(0,pi,70)
    unit=np.stack((np.cos(theta),np.sin(theta)),axis=1)
    def arch(z,inner,outer,colour):
        offset=np.array([-x0,2.46-y0])
        face((np.vstack((unit*inner,unit[::-1]*outer))+offset)/z,colour)
    # Daylight at the vanishing end softens the busiest part of the arcade.
    plane(-2.67,0,2.67,5.6,23,255)
    for j in range(6,-2,-1):
        z=spacing*(j-travel%1)
        end=z+spacing
        if end<near or z>23: continue
        # Wall windows are pierced by three vertical mullions.
        for side in (-1,1):
            for a,b in [(.97,1.43),(1.61,2.65),(2.83,3.29)]:
                if z+b>near:
                    wall(side*2.65,.92,4.46,max(near,z+a),z+b,255)
            if z+3.38>near:
                wall(side*2.65,.60,.74,max(near,z+.88),z+3.38,255)
        if z+.56>near:
            deck(-1.52,1.52,5.6,max(near,z+.12),z+.56,0)
        if z+.62<near: continue
        # Deep black reveals continue behind the stone facades.
        rear=z+.62
        for side in (-1,1):
            plane(side*1.73,0,side*2.68,2.6,rear,0)
            wall(side*1.73,0,2.46,max(z,near),rear,0)
            wall(side*1.68,0,.25,max(z,near),rear,0)
            wall(side*1.64,2.22,2.46,max(z,near),rear,0)
            wall(side*1.72,.29,.37,max(z,near),rear,255)
        arch(rear,1.73,3.35,0)
        if z<near: continue
        # A layered archivolt with radiating voussoirs.
        arch(z,1.73,3.34,0)
        arch(z,1.78,2.36,255)
        arch(z,1.90,1.98,0)
        arch(z,2.46,2.56,255)
        for a in np.arange(1,12)*pi/12:
            face([project(r*cos(a+da),2.46+r*sin(a+da),z)
                  for r,da in [(1.95,-.014),(2.38,-.024),(2.38,.024),(1.95,.014)]],0)
        for side in (-1,1):
            def block(x1,x2,bot,top,c):
                plane(side*x1,bot,side*x2,top,z,c)
            block(1.73,2.69,0,2.46,0)
            block(1.79,2.33,.10,2.45,255)
            block(1.93,2.01,.38,2.16,0)
            block(2.21,2.38,.34,2.2,0)
            for bot,top,x1,x2 in [(0,.15,1.63,2.50),(.20,.30,1.7,2.46),
                                     (2.12,2.29,1.68,2.44),(2.35,2.48,1.59,2.56)]:
                block(x1-.035,x2+.04,bot-.04,top+.045,0)
                block(x1,x2,bot,top,255)
            # Lozenges set into the pillars.
            for radius,c in [(.22,0),(.125,255)]:
                face([project(side*2.05+dx,1.23+dy,z) for dx,dy in
                      [(0,radius*1.7),(radius,0),(0,-radius*1.7),(-radius,0)]],c)
        for w,c in [(.34,0),(.25,255),(.14,0)]:
            face([project(dx,4.59+dy,z) for dx,dy in
                  [(0,w*1.56),(w,0),(0,-w*1.56),(-w,0)]],c)
    return p.im


def export(name,render):
    from hashlib import sha256
    target=OUT/(name+'.mp4')
    temp=target.with_suffix('.tmp.mp4')
    if target.exists() or temp.exists():
        raise FileExistsError(name)
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','yuv420p',
         '-s',f'{SIZE}x{SIZE}','-r',str(FPS),'-color_range','pc','-i','pipe:0',
         '-an','-c:v','libx264','-qp','0','-preset','fast','-color_range','pc',
         '-movflags','+faststart',str(temp)]
    chroma=bytes([128])*(SIZE*SIZE//2)
    hashes=[]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(N):
            a=render(i)
            buf=a.tobytes()
            hashes.append(sha256(buf).digest())
            proc.stdin.write(buf)
            proc.stdin.write(chroma)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
    counts=np.zeros((SIZE,SIZE),np.uint16)
    changes=[]
    with av.open(str(temp)) as container:
        for i,f in enumerate(container.decode(video=0)):
            if (f.width,f.height)!=(SIZE,SIZE) or f.pts*f.time_base*FPS!=i or f.color_range!=2:
                raise ValueError('Wrong frame geometry or timing')
            for k,plane in enumerate(f.planes):
                a=np.frombuffer(plane,np.uint8).reshape(plane.height,-1)[:,:plane.width]
                if k:
                    if np.any(a!=128): raise ValueError('Chroma')
                else:
                    if np.any((a!=255)&(a!=0)) or sha256(a.tobytes()).digest()!=hashes[i]:
                        raise ValueError(f'Pixel mismatch at {i}')
                    pixels=a==255
                    counts+=pixels
                    if i: changes.append(np.mean(pixels!=last))
                    else: first=pixels
                    last=pixels
    changes.append(np.mean(first!=last))
    fixed=np.count_nonzero((counts==0)|(counts==N))
    print(name,i+1,'white range',counts.min(),counts.max(),'fixed',fixed,
          'mean/max/wrap flips',np.mean(changes),max(changes),changes[-1],flush=True)
    if fixed or i+1!=N:
        raise ValueError('Fixed region or wrong length')
    temp.rename(target)


if __name__ == '__main__':
    options={'Hare':hare, 'Arcade':arcade}
    for name in (sys.argv[1:] or options):
        export(name,options[name])
