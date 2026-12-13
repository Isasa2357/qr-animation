"""Independent detector measurements on finished QR frames."""
import cv2
import numpy as np
from mask_score import penalties
from main import ordered_map


def read(image, payload):
    try:
        text, points, _ = cv2.QRCodeDetector().detectAndDecode(image)
    except (cv2.error, UnicodeDecodeError):
        return 0, 0, 1
    return int(points is not None), int(text == payload), 0


def structure(frames):
    """Average number of long runs and share of highly biased windows per frame."""
    from local_score import lengths
    lines=[]
    dense=[]
    for code in frames:
        spans=lengths(code)
        lines.append(((spans>=40)/spans).sum(axis=(1,2)))
        prefix=cv2.integral(code.astype(np.uint8))
        row=[]
        for k in (5,9,15):
            black=prefix[k:,k:]-prefix[:-k,k:]-prefix[k:,:-k]+prefix[:-k,:-k]
            row.append((np.minimum(black,k*k-black)*10<=k*k).mean()*100)
        dense.append(row)
    h,v=np.mean(lines,axis=0)
    return dict(horizontal40=round(h,3),vertical40=round(v,3),
                **{f'bias{k}':round(x,3) for k,x in zip((5,9,15),np.mean(dense,axis=0))})


def measure(engine, frames, payload):
    # Ten evenly spaced observations in each 30-frame window, both resolutions.
    cv2.setNumThreads(1)
    def check(code):
        full = engine.raster(code)
        half = cv2.resize(full, (540,540), interpolation=cv2.INTER_AREA)
        return read(half,payload) + read(full,payload)
    sample = frames[1::3]
    a,b,c,d,e,f = np.sum(list(ordered_map(check, sample, 3)),axis=0)
    frames=frames.astype(bool,copy=False)
    scores = np.array([penalties(frame) for frame in frames])
    return dict(**structure(frames),cv_n=len(sample), points540=a, cv540=b, errors540=c,
                points1080=d, cv1080=e, errors1080=f, opencv=cv2.__version__,
                penalty=round(scores.sum(axis=1).mean(),2),
                **{f'n{i+1}': round(v,2) for i,v in enumerate(scores.mean(axis=0))})
