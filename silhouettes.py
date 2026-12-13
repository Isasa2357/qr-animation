"""Original 12-second silhouettes. uv run --locked python silhouettes.py"""
from concurrent.futures import ProcessPoolExecutor
from math import sin,cos,pi,tau,sqrt
from pathlib import Path
from itertools import product
import csv
import sys
import os
import subprocess
import av
import numpy as np
from PIL import Image,ImageDraw,ImageChops,ImageOps
from koi import smooth
from binary_set import BASE, SQUARE, WIDE, TALL, GENERATED

N=360
FPS=30
W=255
B=0

def rot(a):
    return np.array([[cos(a),sin(a)],[-sin(a),cos(a)]])

class Art:
    def __init__(self,wh,scale=1):
        w,h=wh
        self.scale=scale
        self.im=Image.new('L',(round(w*scale),round(h*scale)),W)
        self.d=ImageDraw.Draw(self.im)
        self.pose()
    def pose(self,x=0,y=0,a=0,z=1):
        self.offset=np.array([x,y])
        self.M=rot(a)*z
        self.z=self.scale*z
    def xy(self,points):
        return np.rint((np.asarray(points)@self.M+self.offset)*self.scale).astype(int)
    def poly(self,p,c=B):
        self.d.polygon(self.xy(p).ravel().tolist(),c)
    def blob(self,p,c=B):
        self.poly(smooth(p,True),c)
    def dot(self,x,y,r,c=B,h=None):
        px,py=self.xy([x,y])
        rx=round(r*self.z)
        ry=rx if h is None else round(h*self.z)
        self.d.ellipse((px-rx,py-ry,px+rx,py+ry),c)
    def box(self,x,y,u,v,c=B):
        self.poly([(x,y),(u,y),(u,v),(x,v)],c)
    def line(self,p,w,c=B,curve=False):
        points=self.xy(smooth(p) if curve else p)
        self.d.line(points.ravel().tolist(),fill=c,width=max(1,round(self.z*w)),joint='curve')
        for x,y in (p[0],p[-1]): self.dot(x,y,w/2,c)
    def shine(self,x,y,r,c=B):
        self.blob([(x,y-r),(x+.25*r,y-.27*r),(x+.82*r,y),(x+.25*r,y+.27*r),
                   (x,y+r),(x-.25*r,y+.27*r),(x-.82*r,y),(x-.25*r,y-.27*r)],c)

def cat(p,t):
    # Follow an offscreen light, with short blinks and independently swivelling ears.
    gaze=sin(2*t+.3)*.75+sin(3*t)*.25
    blink=1-.955*max(0,cos(3*t+1.8))**42
    for x,y,r in [(126,117,66),(831,123,57),(892,728,64),(103,791,47)]:
        p.shine(x,y,r*(1+.24*sin(4*t+x)))
    p.pose(500,938)
    p.blob([(-270,84),(-205,-138),(-128,-250),(130,-250),(216,-104),(273,88)])
    p.line([(-166,-148),(0,-114),(166,-148)],30,W,True)
    p.dot(17*gaze,-38,60,W)
    p.dot(17*gaze,-20,18)
    p.box(17*gaze-8,-18,17*gaze+8,37)
    p.pose(500+48*gaze,515+23*sin(2*t),.115*sin(2*t-.3))
    for s in (-1,1):
        u=30*sin(4*t+s)
        p.blob([(s*101,-199),(s*(300+u),-375),(s*334,-145),(s*314,6)])
        p.poly([(s*178,-212),(s*(282+u),-300),(s*298,-121)],W)
    p.blob([(-350,8),(-287,-173),(-143,-244),(0,-252),(144,-244),(292,-171),
            (350,8),(302,148),(143,231),(0,249),(-143,231),(-302,148)])
    for s in (-1,1):
        x=s*151
        p.blob([(x-102,-19),(x-54,-21-52*blink),(x+26,-21-67*blink),
                (x+101,-21),(x+37,-21+74*blink),(x-41,-21+63*blink)],W)
        if blink>.23:
            p.dot(x+gaze*42,-21,31*blink,B,68*blink)
            p.dot(x+gaze*42-8,-21-23*blink,10*blink,W)
        p.line([(s*8,108),(s*56,143),(s*97,119)],15,W,True)
        for j in range(3):
            y=56+j*45
            p.line([(s*217,y),(s*428,y+(j-1)*60)],13,W)
            p.line([(s*348,y+(j-1)*38),(s*440,y+(j-1)*66)],12)
    p.blob([(-41,67),(0,61),(41,67),(0,107)],W)
    p.line([(0,87),(0,111)],15,W)
    for x in [-85,0,85]:
        p.blob([(x-18,-260),(x,-144-abs(x)*.38),(x+24,-260)],W)

def blocks(p,t):
    # Orthographic projection, depth-sorted visible faces of eight rigid cubes.
    a=t+.32
    b=.55+.44*sin(2*t)
    view=np.array([[cos(a),0,sin(a)],[0,1,0],[-sin(a),0,cos(a)]])@np.array(
        [[1,0,0],[0,cos(b),sin(b)],[0,-sin(b),cos(b)]])
    p.pose(500,467+28*cos(4*t),.13*sin(t))
    sep=114+58*(.5-.5*cos(3*t))
    faces=[]
    for corner in product((-1,1),repeat=3):
        center=np.array(corner)*sep
        basis=np.eye(3)
        for j in range(3):
            v=basis[j]
            u,w=basis[(j+1)%3],basis[(j+2)%3]
            normal=v*np.sign((v@view)[2])
            coords=np.array([center+normal*106+106*(s*u+r*w) for s,r in [(-1,-1),(-1,1),(1,1),(1,-1)]])@view
            faces.append((float((center@view)[2]),coords[:,:2],j))
    for _,q,j in sorted(faces,key=lambda e:e[0]):
        mid=q.mean(0)
        p.poly(mid+(q-mid)*1.04,B)
        p.poly(mid+(q-mid)*.95,W)
        if j!=1: p.poly(mid+(q-mid)*.81,B)
        if j==0: p.poly([mid+(q[i]-mid)*.72 for i in (0,1,2)],W)
        if j==1: p.poly(mid+(q-mid)*.40,B)
    p.pose()
    p.dot(500,934,222-66*cos(3*t),B,22+6*cos(4*t))
    for x,y in [(100,172),(842,790),(872,87),(88,767)]:
        p.shine(x,y,38+10*sin(t*3+x))

def bloom(p,t):
    p.pose(500,500)
    p.dot(0,0,463)
    p.dot(0,0,431,W)
    for layer in range(2):
        for k in range(8):
            a=k*pi/4+(.25*t if layer==0 else -.25*t)+.12*cos(t*2+layer)
            r=302+78*cos(3*t+layer*pi)+layer*24
            p.pose(500,500,a)
            points=[(0,0),(136,-69),(r*.80,-79),(r,0),(r*.80,79),(136,69)]
            if not layer:
                p.blob(points)
            else:
                p.blob(points,W)
                p.blob(np.array(points)*[.92,.74])
                p.blob([(104,0),(r*.65,-17),(r*.84,0),(r*.65,17)],W)
    p.pose(500,500)
    p.dot(0,0,142+33*sin(3*t),W)
    p.dot(0,0,116+33*sin(3*t))
    p.shine(0,0,83+21*sin(3*t),W)
    for s,r in product((-1,1),repeat=2):
        p.pose(500,500,s*pi/2+r*pi/4)
        p.blob([(481,0),(571,-69),(700,0),(571,69)])
        p.dot(587,0,27,W)


def cloud(p,x,y,z,c=B):
    p.pose(x,y,0,z)
    p.dot(-74,0,51,c)
    p.dot(0,-28,79,c)
    p.dot(79,3,48,c)
    p.box(-76,-7,78,51,c)
    p.pose()

def keyline(p,bg,r=14):
    mask=ImageOps.invert(p.im)
    w,h=mask.size
    for theta in np.arange(10)*tau/10:
        dx,dy=round(r*cos(theta)),round(r*sin(theta))
        bg.paste(W,(dx,dy,w+dx,h+dy),mask)
    bg.paste(B,(0,0,w,h),mask)
    p.im=bg
    p.d=ImageDraw.Draw(bg)

def sail(p,t):
    x=1095+190*cos(t)
    p.dot(x,237+58*sin(t),155)
    bg=p.im.copy()
    p.box(0,0,1600,900,W)
    for j in range(3):
        x=(j*640-1920*t/tau+180)%1920-160
        cloud(p,x,134+60*cos(j*4),.8)
    keyline(p,bg,16)
    for j in range(3):
        x=135+j*144+42*sin(t)
        y=366+56*sin(t+j)
        a=40*sin(t*5+j*.6)
        p.line([(x-61,y-a),(x,y),(x+61,y-a-12)],19)
    bg=p.im.copy()
    p.box(0,0,1600,900,W)
    p.pose(744+160*sin(t),570+36*cos(2*t),.108*sin(3*t))
    p.poly([(-376,-37),(386,-37),(268,99),(-267,99)])
    p.box(-41,-462,-16,8)
    p.blob([(-68,-384),(-340,-89),(-215,-105),(-74,-93)])
    p.blob([(14,-405),(194,-286),(322,-94),(171,-121),(12,-92),(53,-244)])
    p.blob([(89,-279),(191,-205),(235,-151),(97,-170)],W)
    p.poly([(-53,-457),(-202,-463+40*sin(t*5)),(-53,-391)])
    for a in (-173,-62,51,162): p.dot(a,23,24,W)
    p.pose()
    keyline(p,bg,16)
    xs=np.arange(-30,1640,6)
    for j in range(3):
        ys=656+106*j+38*np.sin(xs/85-3*t+j)+13*np.sin(xs/43-6*t)
        for gap,c in [(-19,W),(0,B)]:
            p.poly(np.vstack((np.c_[xs,ys+gap],[[1670,910],[-30,910]])),c)

def rail(p,t):
    for j in range(7):
        x=(j*330-2310*t/tau+340)%2310-340
        h=180+118*(1+cos(j*5))
        p.poly([(x-323,601),(x,597-h),(x+325,601)])
        p.poly([(x-124,601-.6*h),(x,636-h),(x+92,601-.64*h),(x+14,606-.73*h),(x-21,605-.67*h)],W)
    p.box(0,588,1600,644)
    p.box(0,639,1600,900,W)
    bg=p.im.copy()
    p.box(0,0,1600,900,W)
    # Steam billows away from the stack.
    cx=723+119*sin(t)
    for j in range(7):
        u=(t*5/tau+j)%7
        r=(51+12*u)*min(1,u*2.5)
        x=cx+323-u*200
        y=285-138*min(1,u*.86)-18*sin(2*u)
        cloud(p,x,y,r/100)
    p.pose(cx,553+5*cos(12*t))
    p.box(-810,-164,577,154,W)
    p.box(-775,-134,487,100)
    p.box(-452,-261,-112,41)
    p.box(-488,-305,-65,-242)
    p.box(-400,-201,-285,-78,W)
    p.box(-245,-201,-158,-78,W)
    p.box(-60,-158,414,23)
    p.dot(427,-60,98)
    p.box(283,-244,368,-122)
    p.box(242,-269,399,-218)
    p.dot(75,-175,57)
    p.box(-40,-111,420,-83,W)
    p.box(155,-154,181,5,W)
    p.poly([(434,15),(606,142),(402,142)])
    p.box(-1000,143,1000,175)
    for x in (-301,-60,181,398):
        r=104 if x!=398 else 75
        p.dot(x,60,r+16,W)
        p.dot(x,60,r)
        p.dot(x,60,r*.63,W)
        for j in range(3):
            a=t*6+j*pi/3
            p.line([(x-r*.7*cos(a),60-r*.7*sin(a)),(x+r*.7*cos(a),60+r*.7*sin(a))],19)
    a=t*6
    p.line([(-301+54*cos(a),60+54*sin(a)),(181+54*cos(a),60+54*sin(a))],49,W)
    p.line([(-301+54*cos(a),60+54*sin(a)),(181+54*cos(a),60+54*sin(a))],24)
    p.pose()
    # Leave the white window cutouts and wheel hubs clear of the mountain layer.
    h=553+5*cos(12*t)
    ImageDraw.Draw(bg).rectangle(tuple(round(v*p.scale) for v in
        (cx-450,h-244,cx-115,h+70)),W)
    keyline(p,bg,19)
    p.box(0,775,1600,900)
    for j in range(6):
        x=(j*330-3960*t/tau+180)%1980-180
        p.poly([(x,790),(x+175,790),(x+84,910),(x-91,910)],W)

def rocket(p,t):
    for j in range(7):
        x=[86,202,627,786,90,745,286][j]
        y=(j*305+2135*t/tau)%2135-180
        if j in (1,3):
            p.dot(x,y,80)
            p.line([(x-99,y+54),(x+113,y-59)],25,W)
            p.line([(x-111,y+75),(x+120,y-49)],19)
        else: p.shine(x,y,45+18*cos(t*3+j))
    bg=p.im.copy()
    p.box(0,0,900,1600,W)
    p.pose(450+115*sin(t),703+57*cos(2*t),.13*cos(t))
    L=463+72*cos(t*6)+28*sin(8*t)
    p.blob([(-99,271),(-131,418),(-61,564),(0,L+282),(67,571),(125,424),(102,271)])
    p.blob([(-44,335),(-58,432),(0,L*.61+199),(60,429),(45,335)],W)
    for s in (-1,1):
        p.blob([(s*109,9),(s*256,157),(s*280,365),(s*173,282),(s*72,201)])
    body=[(0,-442),(111,-305),(172,-90),(155,130),(96,249),(-96,249),(-155,130),(-172,-90),(-111,-305)]
    p.blob(np.array(body)*1.08,W)
    p.blob(body)
    p.blob([(-133,-176),(0,-155),(133,-176),(143,52),(98,177),(-98,177),(-143,52)],W)
    p.dot(0,-29,109)
    p.dot(0,-29,72,W)
    p.dot(0,-29,49)
    p.dot(-20,-53,15,W)
    p.box(-126,258,126,302)
    for j in range(5):
        y=-92+(t*3/tau+j/5)%1*1900
        if j%2==0: p.line([(-335,y-620),(-335,y-487)],26)
        else: p.line([(323,y-720),(323,y-512)],21)

    keyline(p,bg,19)

def jelly(p,t):
    for j in range(8):
        y=(j*236-t*1888/tau)%1888-144
        x=450+(-1)**j*(346+39*cos(t*2+j))
        r=28+23*(1+sin(j*2))
        p.dot(x,y,r)
        p.dot(x-5,y-6,r*.54,W)
    pulse=cos(3*t)
    p.pose(450+75*sin(t),593+118*cos(t)+51*sin(3*t),.15*sin(t+.3))
    for j in range(-2,3):
        u=np.linspace(0,1,65)
        y=u*(779-73*abs(j)+46*sin(3*t-j)) + 34
        x=j*(112+27*pulse)+ (41+u*46)*np.sin(6.5*u-4*t+.34*j)
        w=(33+10*np.cos(9*u+2*t+j))*(1-u**4)
        p.poly(np.vstack((np.c_[x+w,y],np.c_[x-w,y][::-1])))
    bell=np.array([(-352,53),(-323,-149),(-197,-307),(0,-365),(197,-307),
                   (323,-149),(352,53),(264,119),(173,73),(86,137),(0,88),(-83,137),(-172,73),(-261,119)])
    p.blob(bell*[1+.12*pulse,1-.14*pulse])
    p.blob([(-269,-73),(-226,-198+23*pulse),(-92,-268+33*pulse),(-166,-206+36*pulse)],W)
    for s in [-1,1]:
        p.dot(123*s,-42,31,W)
        p.dot(123*s,-41,15)
    p.line([(-40,10),(0,37),(40,10)],16,W,True)

def sand(p,t):
    u=t/tau
    turn=min(1,max(0,(u-.76)/.24))
    angle=pi*turn**2*(3-2*turn)
    # Rotate the nearly empty top bulb through 180 degrees for the next cycle.
    p.pose(450,800,angle,1-.44*sin(angle)**2)
    for s in (-1,1):
        p.box(-380,s*588,380,s*674)
        p.box(-331,s*538,331,s*567)
        p.box(s*311,-559,s*359,559)
        for z in [-481,481]: p.dot(s*335,z,44)
    for s in (-1,1):
        bulb=[(-261,-503),(261,-503),(251,-358),(147,-169),(32,0),(-32,0),(-147,-169),(-251,-358)]
        p.blob(np.array(bulb)*[1,s])
        p.blob(np.array(bulb)*[.85,s*.92],W)
    f=min(1,u/.755)
    h=430*sqrt(1-f)
    if h>0:
        a=np.linspace(0,h,55)
        w=17+np.minimum(.57*a,197)
        p.poly(np.vstack((np.c_[w,-a],np.c_[-w,-a][::-1])))
    if f<1:
        p.line([(0,-44),(0,112)],20)
        for j in range(5):
            v=(u*11+j*.2)%1
            p.dot(0,116+328*v,13)
    if f>0:
        a=np.linspace(430*(1-sqrt(f)),430,55)
        w=17+np.minimum(.57*a,197)
        p.poly(np.vstack((np.c_[w,a],np.c_[-w,a][::-1])))
    p.box(-15,-36,15,36,W if f>=1 else B)
    p.pose()
    for s in (-1,1):
        p.shine(450+s*283,800+555*s*cos(t),49+14*sin(3*t))


SCENES=dict(Cat=cat,Blocks=blocks,Bloom=bloom,Sail=sail,Rail=rail,
            Rocket=rocket,Jelly=jelly,Hourglass=sand)

def frame(name,index):
    dims=(1000,1000) if name in SQUARE else (1600,900) if name in WIDE else (900,1600)
    scale=1.164 if name in SQUARE else .96
    p=Art(dims,scale)
    j=list(SCENES).index(name)
    u=(index%(N//2))/(N//2)
    # Every pixel sees both exposures. Vary the pace in the second pass.
    phase=u+.066*sin(index*tau/N)*sin(pi*u)**2
    SCENES[name](p,tau*phase)
    w,h=p.im.size
    v=(u-.39)/.41
    if 0<v<1:
        mask=Image.new('L',(w,h),0)
        d=ImageDraw.Draw(mask)
        if name in ('Bloom','Cat'):
            r=v*np.hypot(w,h)*.57
            d.ellipse((w/2-r,h/2-r,w/2+r,h/2+r),W)
        elif name in ('Jelly','Sail','Rocket'):
            x=np.arange(0,w+10,6)
            y=h*(1.08-v*1.16+.046*np.sin(x*9/w+tau*v))
            d.polygon([(0,h),*zip(x.tolist(),y.tolist()),(w,h)],W)
        else:
            x=w*(v*1.65-.33)
            d.polygon([(0,0),(x+w*.28,0),(x-w*.28,h),(0,h)],W)
        p.im=ImageChops.difference(p.im,mask)
    elif v>=1:
        p.im=ImageOps.invert(p.im)
    if index>=N//2:
        p.im=ImageOps.invert(p.im)
    return p.im


def plane(p):
    return np.frombuffer(p,np.uint8).reshape(p.height,p.line_size)[:,:p.width]

def check(name,paths):
    with av.open(str(paths[0])) as a, av.open(str(paths[1])) as b:
        for v in (a,b):
            v.streams.video[0].cctx.thread_count=2
        w,h=a.streams.video[0].width,a.streams.video[0].height
        counts=np.zeros((h,w),np.uint16)
        n=0
        for i,(f,g) in enumerate(zip(a.decode(video=0),b.decode(video=0),strict=True)):
            for v in (f,g):
                if v.pts*v.time_base*FPS!=i or v.color_range!=2 or (v.width,v.height)!=(w,h):
                    raise ValueError((name,i,'format'))
                if not all(np.all(plane(p)==128) for p in v.planes[1:]):
                    raise ValueError((name,i,'colour'))
            x,y=plane(f.planes[0]),plane(g.planes[0])
            if np.any((x!=0)&(x!=255)) or not np.array_equal(~x,y):
                raise ValueError((name,i,'pixels'))
            counts+=x==255
            n+=1
        fixed=np.count_nonzero((counts==0)|(counts==n))
        if n!=N or fixed:
            raise ValueError((name,'frames',n,'fixed',fixed))
    print(name,w,h,n,'verified, fixed',fixed,flush=True)
    return [name,w,h,n,FPS,int(counts.min()),int(counts.max()),fixed]

def export(name):
    from binary_set import source
    paths=[source(name),source(name,True)]
    temps=[p.with_suffix(f'.{os.getpid()}.tmp.mp4') for p in paths]
    for p in paths: p.parent.mkdir(parents=True,exist_ok=True)
    output=['-codec:v','libx264','-threads','3','-preset','veryfast','-qp','0',
            '-pix_fmt','yuv420p','-color_range','pc','-movflags','+faststart','-an']
    cmd=['ffmpeg','-v','error','-n','-threads','2','-filter_threads','1']
    try:
        if not paths[0].exists():
            if name not in SCENES:
                raise FileNotFoundError(paths[0])
            w,h=frame(name,0).size
            cmd+=['-f','rawvideo','-pix_fmt','yuv420p','-s',f'{w}x{h}','-r',str(FPS),
                  '-color_range','pc','-i','pipe:0',*output,str(temps[0])]
            chroma=bytes([128])*(w*h//2)
            with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
                for i in range(N):
                    proc.stdin.write(frame(name,i).tobytes())
                    proc.stdin.write(chroma)
                proc.stdin.close()
                if proc.wait(): raise RuntimeError(name)
        normal=paths[0] if paths[0].exists() else temps[0]
        if not paths[1].exists():
            subprocess.run(cmd[:8]+['-i',str(normal),'-vf',
                'scale=in_range=full:out_range=full,format=yuv420p,lutyuv=y=255-val:u=128:v=128',
                *output,str(temps[1])],check=True)
        row=check(name,[normal,paths[1] if paths[1].exists() else temps[1]])
        for temp,dest in zip(temps,paths):
            if temp.exists(): temp.rename(dest)
        return row+[str(p.relative_to(BASE)) for p in paths]
    finally:
        for t in temps: t.unlink(missing_ok=True)

if __name__=='__main__':
    names=sys.argv[1:] or GENERATED
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(export,names))
    if not sys.argv[1:]:
        with (BASE/'generated_pairs.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f)
            w.writerow(['name','width','height','frames','fps','min_white_frames','max_white_frames',
                        'fixed_pixels','normal','inverted'])
            w.writerows(results)

