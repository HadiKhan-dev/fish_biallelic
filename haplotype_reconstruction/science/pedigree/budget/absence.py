"""Evaluate evidence against all visible parents, after exact pair decisions."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    D_DONOR_CHANGES,
    D_INCOMPATIBLE,
    D_KNOWN,
    D_LONGEST_TRACT,
    X_PANEL_ERROR,
    X_PANEL_HET,
    X_PANEL_MASS,
    X_PANEL_MEAN_NOVELTY,
    X_PANEL_UNEXPLAINED,
)


@kernel(overloads=OVERLOADS["absence.evidence0"], cache=True, nogil=True)
def evidence0(x, d, b, h, e):
    n = len(x)
    v = np.zeros((n, 9))
    denom_b = max(1, b)
    for c in range(n):
        if e[c, 0] >= 0:
            continue
        least = 1.0
        order = 0
        max_changes = 0
        for j in range(n):
            max_changes = max(max_changes, d[j, c, D_DONOR_CHANGES])
            if j == c or e[j, 0] == c or e[j, 1] == c:
                continue
            coverage = d[c, j, D_KNOWN] / denom_b
            diff = (d[c, j, D_INCOMPATIBLE] - d[c, j, D_LONGEST_TRACT]) / denom_b
            least = min(least, diff * (-math.expm1(-h * coverage / 2.0)))
            order += 1
        if order == 0:
            continue
        v[c, 0] = least
        v[c, 1] = x[c, X_PANEL_MASS]
        v[c, 2] = x[c, X_PANEL_ERROR]
        v[c, 3] = max_changes
        v[c, 4] = h
        v[c, 5] = b
        v[c, 6] = x[c, X_PANEL_UNEXPLAINED]
        v[c, 7] = x[c, X_PANEL_MEAN_NOVELTY]
        v[c, 8] = x[c, X_PANEL_HET]
    return v


@kernel(overloads=OVERLOADS["absence.rank0"], cache=True, nogil=True)
def rank0(v):
    least, mass, err, changes, h, b, residual, typical, het = v
    if not (least > 0.0 and b > 0.0 and mass > 0.0):
        return 0.0
    return least * math.sqrt(b) * math.sqrt(mass) * math.exp(-90 * err - 15 * changes / b)
