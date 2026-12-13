"""Evaluate already fitted monotone risk curves and check for directed cycles."""

import math

import numpy as np

from ....core.kernels import kernel
from ...shared.parameters import RELEASE_ERROR as RELEASE_ERROR
from ..kernels.budget import OVERLOADS


@kernel(overloads=OVERLOADS["risk.estimate"], cache=True, nogil=True)
def estimate(scores, knots):
    out = np.ones(len(scores))
    for i, z in enumerate(scores):
        if math.isfinite(z) and z > 0.0:
            t = math.log2(z)
            l = np.searchsorted(knots[:, 0], t)
            if l <= 0:
                out[i] = knots[0, 1]
            elif l >= len(knots):
                out[i] = knots[-1, 1]
            else:
                a = (t - knots[l - 1, 0]) / (knots[l, 0] - knots[l - 1, 0])
                out[i] = math.exp(a * math.log(knots[l, 1]) + (1 - a) * math.log(knots[l - 1, 1]))
    return out


@kernel(overloads=OVERLOADS["risk.loops"], cache=True, nogil=True)
def loops(edges):
    # Simultaneous exclusion. In a pass no row depends on traversal order.
    n = len(edges)
    todo = np.empty(n, np.int32)
    seen = np.zeros(n, np.int32)
    blocked = np.zeros(n, np.bool_)
    for r in range(n):
        if edges[r, 0] < 0 and edges[r, 1] < 0:
            continue
        todo[0] = r
        seen[r] = r + 1
        h = 1
        while h and not blocked[r]:
            h -= 1
            c = todo[h]
            for k in range(2):
                p = edges[c, k]
                if p < 0:
                    continue
                if p == r:
                    blocked[r] = True
                if seen[p] != r + 1:
                    seen[p] = r + 1
                    todo[h] = p
                    h += 1
    return blocked
