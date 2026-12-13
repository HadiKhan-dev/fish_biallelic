"""Evaluate evidence against all visible parents, after exact pair decisions."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS


@kernel(overloads=OVERLOADS["absence.evidence0"], cache=True, nogil=True)
def evidence0(x, d, b, h, e):
    n = len(x)
    v = np.zeros((n, 9))
    for c in range(n):
        if e[c, 0] >= 0:
            continue
        least = 1.0
        order = 0
        max_changes = 0
        for j in range(n):
            max_changes = max(max_changes, d[j, c, 5])
            if j == c or e[j, 0] == c or e[j, 1] == c:
                continue
            coverage = d[c, j, 0] / b
            diff = (d[c, j, 1] - d[c, j, 7]) / b
            least = min(least, diff * (-math.expm1(-h * coverage / 2.0)))
            order += 1
        if order == 0:
            continue
        v[c, 0] = least
        v[c, 1] = x[c, 25]
        v[c, 2] = x[c, 32]
        v[c, 3] = max_changes
        v[c, 4] = h
        v[c, 5] = b
        v[c, 6] = x[c, 30]
        v[c, 7] = x[c, 75]
        v[c, 8] = x[c, 28]
    return v


@kernel(overloads=OVERLOADS["absence.rank0"], cache=True, nogil=True)
def rank0(v):
    least, mass, err, changes, h, b, residual, typical, het = v
    if least <= 0 or b <= 0:
        return 0.0
    return least * math.sqrt(b) * math.sqrt(mass) * math.exp(-90 * err - 15 * changes / b)
