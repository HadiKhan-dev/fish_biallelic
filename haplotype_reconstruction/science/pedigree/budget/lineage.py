"""Partial sampling as evidence when both donors' own parents need not be sampled."""

import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    D_INCOMPATIBLE,
    D_KNOWN,
    ER_COVERAGE,
    ER_PRIVATE,
    FLAT_REFERENCE_SAMPLES,
    X_OPPORTUNITY,
    X_PAIR_ERROR,
    X_PAIR_GAP,
    X_PAIR_REVERSE,
    X_SINGLE_CHANGE_DIFF,
    X_SINGLE_COVERAGE,
    X_SINGLE_DONOR,
    X_SINGLE_ERROR,
    X_SINGLE_EXCHANGE_DIFF,
    X_SINGLE_RUNNER,
    X_SINGLE_SCORE,
)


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
            pair[i] = (
                math.exp(-30 * u[X_PAIR_ERROR])
                * (-math.expm1(-40 * u[X_PAIR_GAP]))
                * (-math.expm1(-60 * u[X_PAIR_REVERSE]))
            )
        if u[X_SINGLE_DONOR] >= 0:
            edge = math.exp(-55.0 * u[X_SINGLE_ERROR]) * (-math.expm1(-8.0 * u[X_SINGLE_COVERAGE]))
            orientation = 1.0 / (
                1.0 + math.exp(min(700.0, 1.25 - u[X_SINGLE_CHANGE_DIFF] - u[X_SINGLE_EXCHANGE_DIFF]))
            )
            single[i] = edge * orientation * (-math.expm1(-6.0 * max(0.0, u[X_SINGLE_SCORE] - u[X_SINGLE_RUNNER])))
    for i in range(n):
        a = int(x[i, X_SINGLE_DONOR])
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
            a = int(x[i, X_SINGLE_DONOR])
            depth[i] = w[i]
            if p[i, 0] >= 0:
                depth[i] += 0.5 * pair[i] * (old[p[i, 0]] + old[p[i, 1]])
            if a >= 0:
                depth[i] += (1.0 - pair[i]) * single[i] * old[a]
    return pair, single, depth, offspring, solitary


@kernel(overloads=OVERLOADS["lineage.exposure_from_tables"], cache=True, nogil=True, parallel=True)
def exposure_from_tables(x, p, d, b, path_stats, err_rates, sigs):
    """Exact streaming equivalent of competition.exposure from precomputed shared tables."""
    w, s, depth, _, _ = path_stats
    n = len(x)
    gap = 0.0
    wsum = 0.0
    for i in range(n):
        wsum += w[i]
        a, c = p[i]
        if a >= 0:
            gap += w[i] * abs(depth[a] - depth[c])
    gap /= 0.001 + wsum
    row_sums = np.zeros(n)
    if b > 0:
        for i in prange(n):
            pi0 = p[i, 0]
            pi1 = p[i, 1]
            xi = int(x[i, X_SINGLE_DONOR])
            wi = w[i]
            si = s[i]
            acc = 0.0
            for j in range(n):
                v = d[i, j, D_KNOWN]
                if v == 0:
                    continue
                mij = math.exp(-35.0 * d[i, j, D_INCOMPATIBLE] / v) * v / b
                if pi0 >= 0:
                    if j == pi0:
                        mij *= 1.0 - wi
                        if i == j:
                            mij *= 1.0 - wi
                    if j == pi1:
                        mij *= 1.0 - wi
                        if i == j:
                            mij *= 1.0 - wi
                if xi >= 0 and j == xi:
                    mij *= 1.0 - si
                    if i == j:
                        mij *= 1.0 - si
                if i != j:
                    pj0 = p[j, 0]
                    if pj0 >= 0:
                        if i == pj0:
                            mij *= 1.0 - w[j]
                        if i == p[j, 1]:
                            mij *= 1.0 - w[j]
                    if int(x[j, X_SINGLE_DONOR]) == i:
                        mij *= 1.0 - s[j]
                acc += mij
            row_sums[i] = acc
    residual = 0.0
    for i in range(n):
        residual += row_sums[i]
    residual /= max(1, n * (n - 1))
    obs = 0
    rare_sum = 0.0
    sharing_sum = 0.0
    for i in range(n):
        if err_rates[i, ER_COVERAGE] > 0.0:
            obs += 1
            rare_sum += err_rates[i, ER_PRIVATE]
            sharing_sum += sigs[i, 3]
    if obs > 0:
        rare = rare_sum / obs
        sharing = sharing_sum / obs
    else:
        rare = np.sum(err_rates[:, ER_PRIVATE]) / max(1, n)
        sharing = np.sum(sigs[:, 3]) / max(1, n)
    return rare, gap * residual, sharing, depth


@kernel(overloads=OVERLOADS["lineage.context"], cache=True, nogil=True)
def context(x, p, d, h, b, flat, amb, features, path_stats=None):
    if path_stats is None:
        pair, single, depth, offspring, solitary = paths(x, p, d, h, b)
    else:
        pair, single, depth, offspring, solitary = path_stats
    fraction = np.mean((1.0 - pair) * single) if len(x) > 0 else 0.0
    partial = -math.expm1(-((fraction / 0.21) ** 2))
    flat_eff = FLAT_REFERENCE_SAMPLES * np.mean(flat) if len(flat) > 0 else 0.0
    attenuation = math.exp(-1.6 * flat_eff)
    s = np.zeros(len(x))
    for c in range(len(x)):
        i, j = p[c]
        if i < 0:
            continue
        distance = abs(depth[i] - depth[j])
        opportunity = 1.0 / (1.0 + (4.8 / max(1.0e-10, x[c, X_OPPORTUNITY])) ** 4)
        discount = attenuation * math.exp(-2.0 * amb[c, 6] - 35.0 * x[c, X_PAIR_ERROR]) / (1.0 + (distance / 0.45) ** 2)
        s[c] = (
            5.0
            * math.sqrt(features[c, 1] / 500.0)
            * partial
            * opportunity
            * discount
            * (1.0 - 1.5 * math.expm1(-2.0 * min(depth[i], depth[j])))
        )
    return s
