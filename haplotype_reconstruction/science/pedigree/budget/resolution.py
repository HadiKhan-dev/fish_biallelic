"""Count consecutive identical observed columns once within a trajectory component."""

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS


@kernel(overloads=OVERLOADS["resolution.boundaries"], cache=True, nogil=True)
def boundaries(z, raw, sizes):
    n, b, _ = raw.shape
    positions = np.zeros(b, np.bool_)
    lens = np.zeros(len(sizes), np.int64)
    if n == 0 or b == 0:
        return positions, lens
    width = max(1, int(raw.max()) + 1)
    old = np.full(width, -1, np.int64)
    new = np.empty_like(old)
    first = 0
    for part, length in enumerate(sizes):
        for t in range(first, first + length):
            change = t == first
            new.fill(-1)
            for i in range(n):
                a, p = raw[i, t]
                if not change:
                    g, j = raw[i, t - 1]
                    if min(g, j) != min(a, p) or max(g, j) != max(a, p):
                        change = True
                for s in range(2):
                    label = raw[i, t, s]
                    if label >= 0:
                        new[label] = z[i, t, s]
            if not change:
                for a in range(width):
                    if new[a] < 0:
                        continue
                    for j in range(a):
                        if new[j] >= 0 and (old[a] == old[j]) != (new[a] == new[j]):
                            change = True
                            break
                    if change:
                        break
            if change:
                positions[t] = True
                lens[part] += 1
            old, new = new, old
        first += length
    return positions, lens


def reduced(z, raw, sizes):
    sizes = np.asarray(sizes, dtype=np.int64)
    sizes = np.ascontiguousarray(sizes[sizes > 0], dtype=np.int64)
    if z.shape[0] == 0 or z.shape[1] == 0 or len(sizes) == 0:
        return np.ascontiguousarray(z[:, :0]), np.ascontiguousarray(raw[:, :0]), np.empty(0, dtype=np.int64)
    keep, lens = boundaries(z, raw, sizes)
    return np.ascontiguousarray(z[:, keep]), np.ascontiguousarray(raw[:, keep]), lens
