"""Exact changes of one path's local row at fixed chromosome frequencies."""

from math import exp, log

import numpy as np
from numba import literally, njit

from .path_novelty import _flank_terms, _ordered_terms, _pairs
from .path_sum import _LOG_TINY, _sum_log


@njit
def _rescale(source, peak, target):
    for i in range(len(source)):
        for j in range(source.shape[1]):
            target[i, j] = exp(source[i, j] - peak)


@njit
def _edits(left, right, transfer, labels, work, gain, linear):
    """All local replacements of one named path at fixed flanks."""
    linear = literally(linear)
    outside, starts, ends, flank, terms = work
    _pairs(left, right, transfer, labels, outside, starts, ends, None, linear)
    baseline = log(starts.sum()) if linear else _sum_log(starts)
    m, width = len(labels), labels[-1] + 1
    for i in range(m-1):
        terms[-1] = outside[i]
        for j in range(m):
            flank[j, 0], flank[j, 1], flank[j, 2], flank[j, 3] = _flank_terms(left, right, i, j, linear)
        for v in range(width-1):
            if v == labels[i]:
                continue
            mass = outside[i]
            for j in range(m):
                partner = v if i == j else labels[j]
                a, b, c, d = _ordered_terms(flank[j], transfer, width, v, partner, linear)
                if linear:
                    mass += (a + b) + (c + d)
                else:
                    t = 4*j
                    terms[t], terms[t+1], terms[t+2], terms[t+3] = a, b, c, d
            gain[i, v] += (log(mass) if linear else _sum_log(terms)) - baseline
    return baseline


@njit(cache=True, nogil=True)
def _changes(lo, hi, pair, offsets, paths, rows, left, right, gain, values, shifts, cuts):
    """Contract each directed pair once for every possible replacement.

    Every term contains one left, right and transfer factor. The three
    common centres therefore cancel in each ratio. The double unknown
    is unchanged in all edits. One of its channels is a lower bound on
    every centred sum, including the outside mass of each named path.
    """
    m = paths.shape[1] + 1
    labels = np.empty(m, np.int64)
    work = np.empty(m), np.empty(m), np.empty(m), np.empty((m, 4)), np.empty(4*m + 1)
    head, tail = np.empty((m, m)), np.empty((m, m))
    for b in range(lo, hi):
        count = rows[b]
        labels[:-1] = paths[b]
        labels[-1] = count
        gain[b, :, :count] = 0.
        if count == 1:
            continue
        transfer = np.empty(((count+1)**2, 2))
        for n in range(len(pair)):
            a, z = left[n, b], right[n, b]
            x, y = a.max(), z.max()
            outside = (a[-1, -1]-x) + (z[-1, -1]-y)
            # A centered entry retains the unknown pair at or above
            # tiny**(1/8). Both flanks cover the remaining 3/8 of the
            # same original bound. A local slice can borrow global cells.
            if shifts.size and np.isfinite(shifts[n, b]) and outside > .375*_LOG_TINY:
                terms = values[n, cuts[b]:cuts[b+1]]
            else:
                observed = pair[n, offsets[b]:offsets[b + 1]]
                e = observed.max()
                if outside + (max(observed[-1, 0], observed[-1, 1])-e) <= .5*_LOG_TINY:
                    _edits(a, z, observed, labels, work, gain[b], False)
                    continue
                _rescale(observed, e, transfer)
                terms = transfer
            _rescale(a, x, head)
            _rescale(z, y, tail)
            _edits(head, tail, terms, labels, work, gain[b], True)


def changes(grid, panel, *, messages=None):
    """Log-likelihood gains [bin, named path, named local row] in nats.

    Each entry replaces a single alias in the supplied panel. The last
    local row (unexplained) remains a partner only. Invalid padding is
    −inf and an unchanged alias has gain zero. If supplied, messages must
    be the same panel's grid.messages(panel, flanks=True). Recompute after
    changing any alias or frequency. Simultaneous gains cannot be added.

    B bins, K paths and at most R local rows cost O(N B (R² + K² R)).
    The caller's bounded map partitions independent bins, retaining one
    shared O(B K R) result and O(K² + R²) private scratch per worker
    beyond the grid and messages.
    """
    if messages is None:
        messages = grid.messages(panel, flanks=True)
    if messages.left is None or messages.right is None:
        raise ValueError("single-bin changes need messages with flanks=True")
    paths = np.ascontiguousarray(panel.paths, np.int64)
    bins, k = paths.shape
    gain = np.full((bins, k, grid.rows.max()), -np.inf)

    from .path_sum import _tables

    tables = _tables(grid.transfer, grid.offsets, grid.basis, True)

    def run(b):
        _changes(b, b + 1, grid.transfer, grid.offsets, paths, grid.rows, messages.left, messages.right, gain, *tables)

    for _ in grid.map_work(run, range(bins)):
        pass
    return gain
