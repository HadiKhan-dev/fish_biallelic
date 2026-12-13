"""Predictive measurements for the leading pair. No sample positions or true pedigree."""

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .strength import components


@kernel(overloads=OVERLOADS["pair_features.pairview"], cache=True, nogil=True)
def pairview(x, p, d, h, b, f, r):
    a = components(x, p, f, r)
    z = np.zeros((len(p), 39))
    z[:, :16] = a
    for c in range(len(p)):
        v = x[c]
        i, j = p[c]
        if i < 0:
            continue
        for t, k in enumerate((14, 28, 32, 75)):
            z[c, 16 + t] = v[k]
        z[c, 20] = h
        z[c, 21] = max(d[c, i, 1] / d[c, i, 0], d[c, j, 1] / d[c, j, 0])
        z[c, 22] = max(d[c, i, 2] / d[c, i, 0], d[c, j, 2] / d[c, j, 0])
        z[c, 23] = max(d[c, i, 3] / d[c, i, 0], d[c, j, 3] / d[c, j, 0])
        z[c, 24] = min(d[c, i, 4] / d[c, i, 0], d[c, j, 4] / d[c, j, 0])
        z[c, 25] = min(d[c, i, 5], d[c, j, 5])
        z[c, 26] = max(d[c, i, 5], d[c, j, 5])
        z[c, 27] = min(d[c, i, 6], d[c, j, 6])
        z[c, 28] = max(d[c, i, 6], d[c, j, 6])
        z[c, 29] = min(d[i, c, 6], d[j, c, 6])
        z[c, 30] = max(d[i, c, 6], d[j, c, 6])
        z[c, 31] = min(d[c, i, 0], d[c, j, 0]) / b
        z[c, 32] = (d[i, c, 5] + d[j, c, 5] + 2.0) / (d[c, i, 5] + d[c, j, 5] + 2.0)
        z[c, 33] = min(f[i], f[j])
        z[c, 34] = f[c]
        z[c, 35] = 1.0
        for t in range(len(p)):
            if t == i or t == j or t == c or not d[c, t, 0]:
                continue
            z[c, 35] = min(z[c, 35], (d[c, t, 1] + 0.5) / (d[c, t, 0] + 1.0))
        z[c, 36] = min(d[c, i, 6] - d[i, c, 6], d[c, j, 6] - d[j, c, 6])
        z[c, 37] = min(a[c, 5], a[c, 6])
        z[c, 38] = v[50] * np.sqrt(max(0.0, v[25]))
    return z
