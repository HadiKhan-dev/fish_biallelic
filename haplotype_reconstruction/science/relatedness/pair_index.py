"""Enumerate unordered sample pairs for family fitting."""

import math

import numpy as np

from ...core.kernels import kernel


@kernel(overloads="i64*3", cache=True, nogil=True)
def pair_indices(n, lo, hi):
    """Unordered sample pairs [lo, hi) in row-major upper-triangle order, without triu temporaries."""
    count = hi - lo
    if count <= 0:
        return np.empty((0, 2), dtype=np.int64)
    out = np.empty((count, 2), dtype=np.int64)
    if lo > 0 and n > 1:
        b = 2 * n - 1
        disc = float(b) * float(b) - 8.0 * float(lo)
        f = int(0.5 * (float(b) - math.sqrt(disc if disc > 0.0 else 0.0)))
        if f < 0:
            f = 0
        elif f > n - 1:
            f = n - 1
        offset = (f // 2) * (b - f) if (f & 1) == 0 else f * ((b - f) // 2)
        while f > 0 and offset > lo:
            f -= 1
            offset -= n - f - 1
        while f < n - 1 and offset + n - f - 1 <= lo:
            offset += n - f - 1
            f += 1
    else:
        f, offset = 0, 0
    g = f + 1 + lo - offset
    for t in range(count):
        out[t, 0], out[t, 1] = f, g
        g += 1
        if g == n:
            f += 1
            g = f + 1
    return out
