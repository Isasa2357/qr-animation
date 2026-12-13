"""Search legal RS perturbations using the residual *after* the best ECC edits."""
import numpy as np
from numba import njit

EDGE_EXTRA = 3
POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


@njit(cache=True, nogil=True)
def pivot_moves(rows, order):
    """One legal row per independent constraint, with all other pivots fixed."""
    a = rows.copy()
    m, width = a.shape
    k = 0
    for col in order:
        j = col // 64
        mask = np.uint64(1) << np.uint64(col % 64)
        pivot = k
        while pivot < m and not (a[pivot, j] & mask):
            pivot += 1
        if pivot == m:
            continue
        for x in range(width):
            a[pivot,x], a[k,x] = a[k,x], a[pivot,x]
        for i in range(m):
            if i != k and (a[i,j] & mask):
                for x in range(width):
                    a[i,x] ^= a[k,x]
        k += 1
        if k == m:
            break
    return a[:k]


@njit(cache=True, nogil=True)
def residual(error, move, active, edges, limit, hist):
    # A whole word costs one correction, regardless of how many bits differ.
    # A small histogram gives the exact best set for this additive loss.
    hist[:] = 0
    total = 0
    for k in range(len(error)):
        wrong = (error[k] ^ move[k]) & active[k]
        cost = int(POPCOUNT[wrong]) + EDGE_EXTRA * int(POPCOUNT[wrong & edges[k]])
        total += cost
        hist[cost] += 1
    for c in range(len(hist)-1, 0, -1):
        taken = min(limit, hist[c])
        total -= c*taken
        limit -= taken
        if not limit:
            break
    return total


@njit(cache=True, nogil=True)
def improve(rows, order, error, active, edges, limit):
    """Local descent, each trial re-optimizes the ECC set without freezing it."""
    hist = np.empty(8*(1+EDGE_EXTRA)+1, np.int32)
    zero = np.zeros_like(error)
    best = residual(error, zero, active, edges, limit, hist)
    if best == 0 or not len(rows):
        return error
    moves = pivot_moves(rows, order).view(np.uint8)
    current = error.copy()
    # Strict improvements and a bounded number of passes keep runtime predictable.
    for _ in range(3):
        winner = -1
        for i in range(len(moves)):
            score = residual(current, moves[i], active, edges, limit, hist)
            if score < best:
                best = score
                winner = i
        if winner < 0:
            break
        for j in range(len(current)):
            current[j] ^= moves[winner,j]
        if not best:
            break
    return current


def optimize(reference, blocks, want, active, edges, priority):
    """Return a parity-valid reference, the actual displayed code, and words spent."""
    ref = reference.copy()
    out = reference.copy()
    changed = 0
    active = active.ravel()
    edges = edges.ravel() > 0
    for loc, rows, limit in blocks:
        if not limit:
            continue
        # Bit packing matches the little-endian generator rows in qrart.packed_rows.
        wrong = np.packbits(ref[loc] ^ want[loc], bitorder='little')
        visible = np.packbits(active[loc], bitorder='little')
        contour = np.packbits(edges[loc], bitorder='little')
        order = np.argsort(-priority[loc], kind='stable')
        err = improve(rows, order, wrong, visible, contour, limit)
        ref[loc] = want[loc] ^ np.unpackbits(err, bitorder='little').astype(bool)
        cost = POPCOUNT[err & visible] + EDGE_EXTRA * POPCOUNT[err & visible & contour]
        top = np.argsort(-cost.astype(np.int16),kind='stable')[:limit]
        selected = top[cost[top] > 0]
        shown = err.copy()
        shown[selected] = 0
        out[loc] = want[loc] ^ np.unpackbits(shown, bitorder='little').astype(bool)
        changed += len(selected)
    return ref, out, changed

