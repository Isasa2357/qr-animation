"""Measure URL recovery from each saved comparison MP4, without fallbacks."""
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby

import av
import cv2
import zxingcpp

from convert import METHODS, OUTPUT, SOURCE, URL, path


def status(gray):
    code = zxingcpp.read_barcode(gray, formats=zxingcpp.BarcodeFormat.QRCode)
    if code is None:
        return 'miss'
    return 'ok' if code.bytes == URL.encode() else 'wrong'


def measure(name):
    with av.open(str(SOURCE)) as src:
        expected = src.streams.video[0].frames
    with av.open(str(path(name))) as video, (OUTPUT / (name+'.csv')).open('w', newline='') as report:
        v = video.streams.video[0]
        v.cctx.thread_count = 2
        assert (v.cctx.width, v.cctx.height, v.average_rate) == (1080,1080,30)
        writer = csv.writer(report)
        writer.writerow(['frame','source_frame','1080','360','binary'])
        results = []
        step = METHODS[name][2]
        for i, frame in enumerate(video.decode(video=0)):
            if frame.pts * frame.time_base * 30 != i:
                raise ValueError(f'{name} bad timestamp at {i}')
            gray = frame.to_ndarray(format='gray')
            binary = cv2.countNonZero(cv2.inRange(gray,1,254)) == 0
            full = status(gray)
            small = status(cv2.resize(gray, (360,360), interpolation=cv2.INTER_AREA))
            results.append((full,small,binary))
            writer.writerow([i,i-i%step,full,small,int(binary)])
    if len(results) != expected:
        raise ValueError(f'{name} frame count {len(results)} != {expected}')
    summary = dict(method=name, frames=expected, binary=sum(x[2] for x in results))
    for k, side in enumerate([1080,360]):
        labels = [row[k] for row in results]
        summary[f'ok_{side}'] = labels.count('ok')
        summary[f'percent_{side}'] = round(100*labels.count('ok')/expected, 2)
        summary[f'wrong_{side}'] = labels.count('wrong')
        summary[f'longest_failure_frames_{side}'] = max(
            (sum(1 for _ in g) for ok,g in groupby(x=='ok' for x in labels) if not ok), default=0)
    print(summary, flush=True)
    return summary


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(measure, METHODS))
    with (OUTPUT/'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
