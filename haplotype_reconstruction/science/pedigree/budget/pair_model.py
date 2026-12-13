"""Prediction from the two trained class tables and the pair table."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .pair_features import pairview
from .strength import components, ranks


@kernel(overloads=OVERLOADS["pair_model.pair_evidence"], cache=True, nogil=True)
def pair_evidence(x, p, d, h, b, f, r, base, trees):
    a = components(x, p, f, r)
    proposal = ranks(a)
    v = pairview(x, p, d, h, b, f, r)
    z = v.astype(np.float32)
    out = np.zeros((len(p), 5))
    for i in range(len(p)):
        if p[i, 0] < 0:
            continue
        value = base
        for j in range(len(trees)):
            nodes = trees[j]
            t = 0
            while nodes[t, 0] >= 0.0:
                if z[i, int(nodes[t, 0])] <= nodes[t, 1]:
                    t = int(nodes[t, 2])
                else:
                    t = int(nodes[t, 3])
            value += nodes[t, 1]
        out[i, 0] = proposal[i]
        out[i, 1] = math.exp(min(700.0, value))
        out[i, 2] = v[i, 14]
        out[i, 3] = v[i, 15]
        out[i, 4] = a[i, 12]
    return out
