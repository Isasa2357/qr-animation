"""Synthetic test for an exposure straddling two display frames. No camera model."""
import csv
from concurrent.futures import ThreadPoolExecutor

import av
import cv2
import numpy as np

from convert import METHODS, OUTPUT, path
from verify import status


def measure(name):
    pairs = changed = ok = changed_ok = wrong = 0
    previous = None
    with av.open(str(path(name))) as video:
        video.streams.video[0].cctx.thread_count = 2
        for frame in video.decode(video=0):
            pixels = frame.to_ndarray(format='gray')
            if previous is not None:
                different = not np.array_equal(previous, pixels)
                result = status(cv2.addWeighted(pixels, .5, previous, .5, 0))
                pairs += 1
                changed += different
                ok += result == 'ok'
                changed_ok += different and result == 'ok'
                wrong += result == 'wrong'
            previous = pixels
    assert pairs == 6571
    row = dict(method=name, pairs=pairs, ok=ok, percent=round(100*ok/pairs,2),
               changed=changed, changed_ok=changed_ok,
               changed_percent=round(100*changed_ok/changed,2) if changed else '', wrong=wrong)
    print(row, flush=True)
    return row


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(measure, METHODS))
    with (OUTPUT/'blend.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
