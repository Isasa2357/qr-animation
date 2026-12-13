"""Decode saved videos only. Persist results per file for incremental verification."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from itertools import groupby
from common import OUT, URL, N, cv2, av, np
import zxingcpp

NAMES = ('horse6','horse20','horse20_reset','vaqrc','hlg','chu','chu_tone','colored')


def decode(pixels):
    result = zxingcpp.read_barcode(pixels,formats=zxingcpp.BarcodeFormat.QRCode)
    if result is None:
        return 0
    return 1 if result.bytes == URL.encode() else -1


def measure(name):
    previous = None
    values = []
    changed = []
    with av.open(str(OUT/f'BadApple_{name}.mp4')) as src:
        s = src.streams.video[0]
        s.cctx.thread_count = 3
        assert (s.average_rate,s.cctx.width,s.cctx.height)==(30,1080,1080)
        for i, f in enumerate(src.decode(s)):
            if f.pts*f.time_base*30 != i:
                raise ValueError('Timestamp mismatch')
            pixels = f.to_ndarray(format='gray')
            full = decode(pixels)
            small = decode(cv2.resize(pixels,(360,360),interpolation=cv2.INTER_AREA))
            mixed = None
            if previous is not None:
                mixed = decode(cv2.addWeighted(previous,.5,pixels,.5,0))
                if name.startswith('horse'):
                    pitch,n = (22,41) if name=='horse6' else (10,97)
                    p = (1080-pitch*n)//2 + pitch//2
                    grid = np.s_[p:p+pitch*n:pitch,p:p+pitch*n:pitch]
                    changed.append(np.count_nonzero((pixels[grid]<128)!=(previous[grid]<128))/(n*n))
            values.append((i,full,small,mixed))
            previous=pixels
    assert len(values)==N
    row=dict(method=name,frames=N)
    for k,label in enumerate(('full','small','mixed'),1):
        results=[v[k] for v in values if v[k] is not None]
        row[label]=results.count(1)
        row[label+'_pct']=round(100*row[label]/len(results),2)
        row[label+'_wrong']=results.count(-1)
        row[label+'_max_gap']=max((sum(1 for _ in g) for ok,g in groupby(x==1 for x in results) if not ok),default=0)
    row['center_change_pct']=round(float(np.mean(changed))*100,3) if changed else ''
    with (OUT/(name+'.csv')).open('w',newline='') as fh:
        w=csv.writer(fh)
        w.writerow(('frame','1080','360','blend_previous'))
        w.writerows(values)
    (OUT/(name+'.json')).write_text(json.dumps(row,indent=2))
    print(name,row['full'],row['small'],row['mixed'],row['center_change_pct'],flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='*')
    args=parser.parse_args()
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(measure,args.names or NAMES))
    if all((OUT/(n+'.json')).exists() for n in NAMES):
        rows=[json.loads((OUT/(n+'.json')).read_text()) for n in NAMES]
        with (OUT/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
