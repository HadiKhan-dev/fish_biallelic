"""Portable numerical predictors learnt on simulations. Finite numeric covariates only."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS


@kernel(overloads=OVERLOADS["secondary_model.odds"], cache=True, nogil=True)
def odds(x, active, base, trees):
    u = x.astype(np.float32)
    s = np.zeros((len(x), 2))
    for i in range(len(x)):
        for k in range(2):
            if not active[i, k]:
                continue
            v = base[k]
            for j in range(trees.shape[1]):
                nodes = trees[k, j]
                t = 0
                while nodes[t, 0] >= 0.0:
                    if u[i, int(nodes[t, 0])] <= nodes[t, 1]:
                        t = int(nodes[t, 2])
                    else:
                        t = int(nodes[t, 3])
                v += nodes[t, 1]
            s[i, k] = math.exp(min(700.0, v))
    return s
