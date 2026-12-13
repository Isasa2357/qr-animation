from concurrent.futures import ThreadPoolExecutor
from subprocess import Popen, PIPE
from common import HERE, URL, N, frames, save, np
import argparse


def render(version, history):
    n = 4*version + 17
    h = (n*3//4) | 1
    x = ((np.arange(n)+.5)*480/n).astype(int)
    y = ((np.arange(h)+.5)*360/h).astype(int)
    cmd = ['node', str(HERE/'horse.mjs'),str(version),'0' if version==6 else '1', history, URL]
    with Popen(cmd, stdin=PIPE,stdout=PIPE) as child:
        def feed():
            with child.stdin as stream:
                for f in frames():
                    stream.write(f[np.ix_(y,x)].tobytes())
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(feed)
            try:
                for i in range(N):
                    raw = child.stdout.read(n*n)
                    if len(raw) != n*n:
                        raise RuntimeError(f'Incomplete output at {i}')
                    yield np.frombuffer(raw,np.uint8).reshape(n,n)
                future.result()
                if child.wait()!=0:
                    raise RuntimeError('PixelArt failed')
            finally:
                if child.poll() is None:
                    child.kill()


def run(name, overwrite):
    version = 6 if name=='horse6' else 20
    history = 'off' if name=='horse20_reset' else 'on'
    save(name,render(version,history),902 if version==6 else 970,overwrite)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda name: run(name,a.overwrite),['horse6','horse20','horse20_reset']))
