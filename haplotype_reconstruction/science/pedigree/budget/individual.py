"""Additional evidence for a named link with uncertainty about its complement."""

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .complement import spread
from .lineage import paths
from .transmission import metrics


@kernel(overloads=OVERLOADS["individual.descriptors"], cache=True, nogil=True)
def descriptors(x, p, d, h, b, f, R, r, ends, co, s, e):
    n = len(p)
    pair, single, depth, off, solo = paths(x, p, d, h, b)
    w = np.zeros((n, 81))
    avail = np.zeros(n, np.bool_)
    avg = np.mean((1.0 - pair) * single)
    maxf = np.max(f)
    for c in range(n):
        a = int(x[c, 78])
        if a < 0 or e[c, 0] >= 0 or e[a, 0] == c or e[a, 1] == c or not x[c, 93] > x[c, 96]:
            continue
        if d[c, a, 0] == 0 or co[c, 1] <= 0:
            continue
        avail[c] = True
        v = w[c]
        v[:28] = metrics(x, d, r, ends, c, a)
        for k, j in enumerate(
            (
                0,
                1,
                2,
                12,
                14,
                25,
                28,
                30,
                32,
                42,
                45,
                50,
                68,
                69,
                70,
                74,
                75,
                80,
                81,
                82,
                83,
                84,
                85,
                86,
                87,
                88,
                89,
                92,
                93,
                96,
                97,
                98,
            )
        ):
            v[k + 28] = x[c, j]
        v[60] = h
        v[61] = f[c]
        v[62] = f[a]
        v[63] = R
        v[64] = maxf
        v[65] = pair[a]
        v[66] = single[a]
        v[67] = pair[c]
        v[68] = single[c]
        v[69] = depth[a]
        v[70] = depth[c]
        v[71] = off[a]
        v[72] = solo[a]
        v[73] = avg
        v[74] = co[c, 0]
        v[75] = co[c, 1]
        v[76] = s[c, 0]
        v[77] = s[c, 1]
        v[78] = s[c, 2]
        v[79] = int(a == p[c, 0] or a == p[c, 1])
        v[80] = spread(r, ends, c, a) / b
    return w, avail
