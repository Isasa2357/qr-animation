"""Frame-local, polarity-independent priorities for padding and RS word selection."""
import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def importance(gray, active):
    """Score both sides of an 8-connected contour, especially isolated features."""
    n = len(gray)
    weights = np.zeros((n, n), np.float32)
    for y in range(n):
        for x in range(n):
            if not active[y, x]:
                continue
            value = int(gray[y, x])
            opposite = 0
            contrast = 0
            for j in range(max(0, y-1), min(n, y+2)):
                for i in range(max(0, x-1), min(n, x+2)):
                    if not active[j, i]:
                        continue
                    other = int(gray[j, i])
                    if (other >= 128) != (value >= 128):
                        # Avoid turning weak fluctuations around mid-gray into outlines.
                        diff = abs(other - value)
                        if diff >= 32:
                            opposite += 1
                            contrast = max(contrast, diff)
            if opposite:
                weights[y, x] = min(1., contrast / 96.) * (1. + max(0, opposite-3) * .4)
    return weights


@njit(cache=True, nogil=True)
def solve(rows, order, wanted):
    """Weighted GF(2) elimination. Each pivot preserves all higher-priority matches."""
    a = rows.copy()
    m, width = a.shape
    delta = np.zeros(width, np.uint64)
    for col in order:
        j = col // 64
        mask = np.uint64(1) << np.uint64(col % 64)
        pivot = 0
        while pivot < m and not (a[pivot, j] & mask):
            pivot += 1
        if pivot == m:
            continue
        if bool(delta[j] & mask) != wanted[col]:
            for x in range(width):
                delta[x] ^= a[pivot, x]
        for i in range(pivot+1, m):
            if a[i, j] & mask:
                for x in range(width):
                    a[i, x] ^= a[pivot, x]
        m -= 1
        for x in range(width):
            a[pivot, x] = a[m, x]
        if not m:
            break
    return delta


def match(base, systems, target, priority):
    out = base.copy()
    delta = base ^ target
    for loc, rows in systems:
        order = np.argsort(-priority[loc], kind='stable')
        change = solve(rows, order, delta[loc])
        out[loc] ^= np.unpackbits(change.view(np.uint8), bitorder='little',
                                  count=len(loc)).astype(bool)
    return out


@njit(cache=True, nogil=True)
def gains(gray, active, edges, code):
    """Spend ECC on contour errors, then on underrepresented local tones."""
    n = len(gray)
    result = np.zeros(n*n, np.float32)
    for y in range(n):
        for x in range(n):
            idx = y*n + x
            dark = gray[y, x] >= 128
            if not active[y, x] or code[idx] == dark:
                continue
            # Count only the same side of a boundary in the 5x5 neighborhood.
            total = matches = 0
            for j in range(max(0,y-2), min(n,y+3)):
                for i in range(max(0,x-2), min(n,x+3)):
                    if active[j, i] and (gray[j, i] >= 128) == dark:
                        total += 1
                        matches += code[j*n+i] == dark
            confidence = abs(2 * int(gray[y, x]) - 255) / 255.
            deficit = max(0., .8 - matches/total)
            result[idx] = 12*edges[y, x] + confidence*(1 + 5*deficit)
    return result
