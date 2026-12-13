"""Partial sampling as evidence when both donors' own parents need not be sampled."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS


@kernel(overloads=OVERLOADS["lineage.paths"], cache=True, nogil=True)
def paths(x, p, d, h, b):
    # Treat a convincing dyad as evidence for a preceding generation,
    # including the many samples where no trio can be reconstructed.
    n = len(x)
    pair = np.zeros(n)
    single = np.zeros(n)
    offspring = np.zeros(n)
    solitary = np.zeros(n)
    for i in range(n):
        u = x[i]
        if p[i, 0] >= 0:
            pair[i] = math.exp(-30 * u[0]) * (-math.expm1(-40 * u[1])) * (-math.expm1(-60 * u[2]))
        if u[78] >= 0:
            edge = math.exp(-55.0 * u[80]) * (-math.expm1(-8.0 * u[82]))
            orientation = 1.0 / (1.0 + math.exp(min(700.0, 1.25 - u[87] - u[98])))
            single[i] = edge * orientation * (-math.expm1(-6.0 * max(0.0, u[93] - u[96])))
    for i in range(n):
        a = int(x[i, 78])
        if a >= 0:
            solitary[a] += single[i] * (1.0 - pair[i])
        if p[i, 0] >= 0:
            offspring[p[i, 0]] += pair[i]
            offspring[p[i, 1]] += pair[i]
    w = pair + single * (1.0 - pair)
    depth = w.copy()
    for _level in range(3):
        old = depth.copy()
        for i in range(n):
            a = int(x[i, 78])
            depth[i] = w[i]
            if p[i, 0] >= 0:
                depth[i] += 0.5 * pair[i] * (old[p[i, 0]] + old[p[i, 1]])
            if a >= 0:
                depth[i] += (1.0 - pair[i]) * single[i] * old[a]
    return pair, single, depth, offspring, solitary


@kernel(overloads=OVERLOADS["lineage.context"], cache=True, nogil=True)
def context(x, p, d, h, b, flat, amb, features):
    pair, single, depth, offspring, solitary = paths(x, p, d, h, b)
    fraction = np.mean((1.0 - pair) * single)
    partial = -math.expm1(-((fraction / 0.21) ** 2))
    attenuation = math.exp(-1.6 * np.sum(flat))
    s = np.zeros(len(x))
    for c in range(len(x)):
        i, j = p[c]
        if i < 0:
            continue
        distance = abs(depth[i] - depth[j])
        opportunity = 1.0 / (1.0 + (4.8 / max(1.0e-10, x[c, 50])) ** 4)
        discount = attenuation * math.exp(-2.0 * amb[c, 6] - 35.0 * x[c, 0]) / (1.0 + (distance / 0.45) ** 2)
        s[c] = (
            5.0
            * math.sqrt(features[c, 1] / 500.0)
            * partial
            * opportunity
            * discount
            * (1.0 - 1.5 * math.expm1(-2.0 * min(depth[i], depth[j])))
        )
    return s
