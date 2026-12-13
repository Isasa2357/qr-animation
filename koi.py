"""Render an original, two-tone koi loop for QR video tests (uv run python koi.py)."""
from pathlib import Path
from math import pi, sin, cos, tau
import subprocess
import av
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / 'original' / 'binary' / 'normal' / 'Koi.mp4'
SIZE = 97 * 12
FPS, SECONDS = 30, 12
HALF = FPS * SECONDS // 2


def smooth(points, closed=False, steps=10):
    """Interpolate hand-drawn outlines with a Catmull-Rom spline."""
    a = np.asarray(points, float)
    ends = [a[-1:]] if closed else [a[:1]]
    end = a[:2] if closed else a[-1:]
    a = np.concatenate([*ends, a, end])
    p, q, r, s = (a[k:len(a)-3+k, None] for k in range(4))
    t = np.arange(steps)[None, :, None] / steps
    result = q + t * .5 * (r-p + t * (2*p-5*q+4*r-s + t * (3*(q-r)+s-p)))
    return np.vstack((result.reshape(-1, 2), r[-1]))


class Scene:
    def __init__(self, angle):
        self.image = Image.new('L', (SIZE, SIZE), 0)
        self.d = ImageDraw.Draw(self.image)
        self.scale = SIZE / 1000
        self.angle = angle

    def axes(self, angle):
        c, s = cos(angle), sin(angle)
        self.rot = np.array([[c,s],[-s,c]]) * self.scale

    def xy(self, pts):
        return np.rint(np.asarray(pts) @ self.rot + (SIZE-1)*.5).astype(int)

    def draw(self, pts, color, width=0):
        path = self.xy(pts).ravel().tolist()
        if width:
            self.d.line(path, fill=color, width=round(width*self.scale), joint='curve')
        else:
            self.d.polygon(path, fill=color)

    def disc(self, pt, radius, color):
        x, y = self.xy(pt)
        r = round(radius*self.scale)
        self.d.ellipse((x-r,y-r,x+r,y+r), color)

    def current(self):
        a = self.angle
        self.axes(a)
        y = np.arange(-800,801,3)
        def edge(y):
            return (119*np.sin(y/153 + .24*sin(3*a)) + 43*sin(a+.45)
                    + 19*np.sin(y/79 - .6*cos(a)))
        self.draw(np.vstack((np.c_[edge(y),y], [[850,850],[850,-850]])), 255)
        for side in (0,1):
            phase = a + side*pi
            self.axes(phase)
            ink = side*255
            # Short paired current lines run along the central channel.
            for start, length, offset, thick in [
                (-560,490,47,10),(-510,325,75,6),(-95,276,30,7),
                (310,500,45,11),(400,410,76,6)]:
                t = np.linspace(0,1,160)
                u = start + length*t + 38*sin(phase*2)
                x = (-1)**side*edge((-1)**side*u) + offset
                w = thick*np.sin(pi*t)**.76
                self.draw(np.vstack((np.c_[x+w,u], np.c_[x-w,u][::-1])), ink)
            # Long, tapering circular wakes surround the school.
            for radius, lo, hi, thick in [(423,-1.48,1.05,12),(450,-1.24,.93,5),
                                          (489,-1.24,.52,18),(525,-.35,1.22,9),
                                          (580,-1.07,1.16,24),(632,-.17,1.29,7)]:
                t = np.linspace(0,1,165)
                theta = lo+(hi-lo)*t + .115*sin(phase*2+radius)
                uv = np.c_[np.cos(theta),np.sin(theta)]
                r = radius+13*np.sin(theta*4-phase*2)+7*np.sin(theta*6+phase*4)
                w = thick*np.sin(pi*t)**.8
                self.draw(np.vstack((uv*(r+w)[:,None],(uv*(r-w)[:,None])[::-1])), ink)
            for z, (x,y,r) in enumerate([(126,-75,17),(94,-44,7),(83,-103,5),
                                        (150,370,11),(118,392,5),(390,-85,8),
                                        (365,-119,4),(302,295,14),(277,309,5)]):
                pt = (x+12*sin(phase*3+z), y+19*sin(phase*2+z/4))
                self.disc(pt,r,ink)
                if r>=10:
                    self.disc(pt,r-5,255-ink)

    def koi(self, side):
        a = self.angle + side*pi
        self.axes(a)
        ink, light = 255*side, 255*(1-side)
        # Distance along the spine, and outward distance normal to it.
        # The travelling wave grows from the shoulders to the caudal fin.
        def bend(st):
            s, v = np.asarray(st, float).T
            p = 10*a - .009*s
            amp = 4+39*(s/710)**2
            radius = 280 + 19*sin(2*a+.65) + amp*np.sin(p)
            slope = 78*s/710**2*np.sin(p) - .009*amp*np.cos(p)
            theta = .9+.08*sin(4*a) - s/280
            u = np.array([np.cos(theta),np.sin(theta)]).T
            tangent = np.array([-np.sin(theta),np.cos(theta)]).T
            norm = (u*(radius/280)[:,None]+tangent*slope[:,None])
            norm /= np.linalg.norm(norm, axis=1, keepdims=True)
            return u*radius[:,None]+v[:,None]*norm

        def part(coords, sign=1, fill=ink, stroke=0, margin=0):
            p = bend(smooth(coords,not stroke)*[1,sign])
            if margin:
                self.draw(p,light,margin*2)
            self.draw(p,fill,stroke)

        def spot(x,y,r,color):
            self.disc(bend([[x,y]])[0],r,color)

        for sign in (1,-1):
            flap = sin(8*a+sign*.65)
            # Pectoral fins, pelvic fins and split flowing tail.
            part([(116,50),(148,107),(210+13*flap,147-13*flap),
                  (246+11*flap,147-15*flap),(234,124),(208,86),(201,54)], sign, margin=9)
            part([(137,77),(171,109),(215,134),(182,107)],sign,light)
            part([(155,70),(185,96),(213,113),(188,91)],sign,light)
            part([(301,32),(340,76),(391,92),(369,55),(356,29)],sign,margin=7)
            part([(337,53),(358,73),(376,82),(357,68)],sign,light)
            tip = 665 + sign*23 + 10*flap
            part([(449,-4),(504,26),(563,71),(tip-38,92+11*flap),
                  (tip,86+12*flap),(tip-21,70),(tip-59,30),(538,2),(480,-10)],sign,margin=9)
            part([(510,17),(566,53),(tip-23,82+10*flap),(tip-66,53+7*flap)],sign,light)
            part([(540,16),(576,34),(tip-54,49+5*flap),(568,25)],sign,light)
            part([(26,39),(5,54),(-6,76),(8,96),(28,104+7*flap)],sign,ink,6,4)

        outline = [(0,0),(8,29),(35,52),(88,72),(158,83),(226,80),
                   (306,62),(397,32),(464,18),(510,14)]
        part(outline+[(x,-y) for x,y in outline[:0:-1]],margin=8)
        for sign in (1,-1):
            spot(52,sign*47,15,light)
            spot(52,sign*47,8,ink)
            spot(49,sign*49,3,light)
            part([(83,66),(113,46),(127,15),(123,42),(108,59)],sign,light)
            # Negative-space markings on the flanks.
            part([(154,67),(169,42),(198,33),(215,22),(244,38),
                  (258,55),(228,56),(192,70)],sign,light)
            part([(307,50),(329,21),(361,13),(376,28),(340,41)],sign,light)
            for x, y, r in [(274,24,10),(291,14,6),(391,11,5)]:
                spot(x,sign*y,r,light)
        spot(70,0,29,light)
        part([(148,0),(170,-13),(194,-6),(234,-10),(254,0),(201,7),(171,13)],fill=light)

    def render(self):
        self.current()
        self.koi(0)
        self.koi(1)
        return self.image


def frame(index):
    # After a half turn the fish trade places, and the wave changes signs.
    # Use exact complements to prevent rounding differences on curve edges.
    t = (index % HALF) * pi/HALF
    result = Scene(t + .045*sin(4*t)).render()
    return result if index < HALF else result.point(lambda x: 255-x)


def verify(path):
    counts = np.zeros((SIZE, SIZE), np.uint16)
    changes = []
    previous = None
    first_half = []
    with av.open(str(path)) as video:
        for i, f in enumerate(video.decode(video=0)):
            if (f.width, f.height) != (SIZE, SIZE) or f.pts * f.time_base * FPS != i:
                raise ValueError(f'Unexpected dimensions or timestamp in frame {i}')
            if f.color_range != 2 or f.format.name not in ('yuvj420p', 'yuv420p'):
                raise ValueError('Expected full-range YUV420')
            for k, plane in enumerate(f.planes):
                a = np.frombuffer(plane, np.uint8).reshape(plane.height, -1)[:, :plane.width]
                if k == 0:
                    if np.any((a != 0) & (a != 255)):
                        raise ValueError(f'Intermediate grey in frame {i}')
                    pixels = a == 255
                elif np.any(a != 128):
                    raise ValueError(f'Non-neutral chroma in frame {i}')
            counts += pixels
            packed = np.packbits(pixels)
            if i < HALF:
                first_half.append(packed)
            elif not np.array_equal(packed, ~first_half[i-HALF]):
                raise ValueError(f'Half-turn mismatch in frame {i}')
            if previous is None:
                first = pixels
            else:
                changes.append(np.mean(previous != pixels))
            previous = pixels
    if i+1 != 2*HALF or np.any(counts != HALF):
        raise ValueError('Unequal black and white times')
    changes.append(np.mean(previous != first))
    print(f'{i+1} frames. All {counts.size} pixels white for {HALF} frames.')
    print('Changed pixel fractions (min, mean, max, wrap):',
          np.round([min(changes), np.mean(changes), max(changes), changes[-1]],5))


def export():
    TARGET.parent.mkdir(exist_ok=True, parents=True)
    if TARGET.exists():
        raise FileExistsError(TARGET)
    temp = TARGET.with_suffix('.tmp.mp4')
    cmd = ['ffmpeg', '-hide_banner', '-v', 'error', '-n', '-f', 'rawvideo',
           '-pix_fmt', 'yuv420p', '-s', f'{SIZE}x{SIZE}', '-r', str(FPS),
           '-color_range', 'pc', '-i', 'pipe:0', '-an', '-c:v', 'libx264',
           '-qp', '0', '-preset', 'fast', '-color_range', 'pc', '-movflags', '+faststart', str(temp)]
    chroma = bytes([128]) * (SIZE*SIZE//2)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(HALF*2):
            proc.stdin.write(frame(i).tobytes())
            proc.stdin.write(chroma)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoder failed')
    verify(temp)
    temp.rename(TARGET)
    print(TARGET)


if __name__ == '__main__':
    export()
