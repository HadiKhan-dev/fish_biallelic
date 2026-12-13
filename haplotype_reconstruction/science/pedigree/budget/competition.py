"""Allowance for cryptic competing relationships across a sampled family."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .cluster import signatures
from .directional import error_rates
from .lineage import paths
from .parameters import (
    CO_RESIDUAL,
    D_INCOMPATIBLE,
    D_KNOWN,
    ER_COVERAGE,
    ER_PRIVATE,
    GENERATION_SCALE as GENERATION_SCALE,
    KIND_PAIR,
    KIND_PARTIAL,
    KIND_SINGLE,
    KIND_UNRESOLVED,
    KIND_ZERO,
    X_OPPORTUNITY,
    X_PAIR_REPEAT,
    X_SINGLE_DONOR,
)

# Development scales on the number of singleton labels per diploid position,
# the joint mass of unexplained dyads and ancestry gaps, and the probability
# of seeing an identical unordered genotype in a peer. These are ranking
# scales, not hard thresholds for membership of a design.
PRIVATE_SCALE = 0.005
SHARING_SCALE = 0.14
# Allowance for depth disagreement decays as evidence for transmitted
# switches accumulates. Complement conflicts disfavor a second donor.
DEPTH_SCALE = 0.05
OPPORTUNITY_SCALE = 7.0
PAIR_LOAD = 2.5
MARGINAL_LOAD = 0.5
EXCLUSION_WEIGHT = 30.0
COMPLEMENT_WEIGHT = 12.0


@kernel(overloads=OVERLOADS["competition.exposure"], cache=True, nogil=True)
def exposure(x, p, d, h, b, raw, ends):
    w, s, depth, _, _ = paths(x, p, d, h, b)
    # For each possible transmission discount the fraction already
    # accounted for by visible pairs or oriented dyads, in both directions.
    n = len(x)
    denom_b = max(1, b)
    mass = np.exp(-35.0 * d[:, :, D_INCOMPATIBLE] / np.maximum(d[:, :, D_KNOWN], 1)) * d[:, :, D_KNOWN] / denom_b
    gap = 0.0
    for i in range(n):
        a, c = p[i]
        if a >= 0:
            gap += w[i] * abs(depth[a] - depth[c])
            for j in (a, c):
                mass[i, j] *= 1.0 - w[i]
                mass[j, i] *= 1.0 - w[i]
        a = int(x[i, X_SINGLE_DONOR])
        if a >= 0:
            mass[i, a] *= 1.0 - s[i]
            mass[a, i] *= 1.0 - s[i]
    gap /= 0.001 + w.sum()
    residual = mass.sum() / max(1, n * (n - 1))
    er = error_rates(raw, ends)
    sigs = signatures(raw, ends)
    obs = 0
    rare_sum = 0.0
    sharing_sum = 0.0
    for i in range(n):
        if er[i, ER_COVERAGE] > 0.0:
            obs += 1
            rare_sum += er[i, ER_PRIVATE]
            sharing_sum += sigs[i, 3]
    if obs > 0:
        rare = rare_sum / obs
        sharing = sharing_sum / obs
    else:
        rare = np.sum(er[:, ER_PRIVATE]) / max(1, n)
        sharing = np.sum(sigs[:, 3]) / max(1, n)
    return rare, gap * residual, sharing, depth


@kernel(overloads=OVERLOADS["competition.withhold"], cache=True, nogil=True)
def withhold(x, p, co, kind, edges, risk, budget, exposures):
    private, unexplained, sharing, depth = exposures
    atypical = (private / PRIVATE_SCALE) ** 4
    hidden = atypical / (1.0 + atypical)
    related = (unexplained / GENERATION_SCALE) ** 4
    same = (sharing / SHARING_SCALE) ** 6
    blocked = np.zeros(len(x), np.bool_)
    for i in range(len(x)):
        # Multiple independently supported offspring of the *same couple*
        # protect that pair. A marginal has no analogous joint corroboration.
        a, b = p[i]
        if a >= 0:
            uneven = -math.expm1(-(((depth[a] - depth[b]) / DEPTH_SCALE) ** 2))
            limited = 1.0 / (1.0 + (x[i, X_OPPORTUNITY] / OPPORTUNITY_SCALE) ** 4)
            load = (related + PAIR_LOAD * hidden * uneven * limited) * math.exp(-x[i, X_PAIR_REPEAT])
            risk[i, KIND_PAIR] = min(1.0, risk[i, KIND_PAIR] * math.exp(min(40.0, load)))
        # Even if no other candidate can supply the complement, a name
        # requires reliable direct evidence. This term only inflates risk.
        conflict = co[i, CO_RESIDUAL]
        load = (same + related) * math.exp(-COMPLEMENT_WEIGHT * conflict)
        load += MARGINAL_LOAD * hidden * math.exp(-EXCLUSION_WEIGHT * conflict)
        risk[i, KIND_PARTIAL] = min(1.0, risk[i, KIND_PARTIAL] * math.exp(min(40.0, load)))
        if (kind[i] == KIND_PAIR or kind[i] == KIND_PARTIAL) and risk[i, kind[i]] > budget:
            blocked[i] = True
    # Withdrawing a named edge also removes the reverse-direction exclusion
    # it supplied. A singleton depended on pair directions, an absence could
    # depend on any released child. No alternative can enter in these passes.
    for i in range(len(x)):
        if blocked[i] and kind[i] == KIND_PAIR:
            for j in edges[i]:
                if j >= 0 and kind[j] == KIND_SINGLE:
                    blocked[j] = True
    for i in range(len(x)):
        if blocked[i]:
            for j in edges[i]:
                if j >= 0 and kind[j] == KIND_ZERO:
                    blocked[j] = True
    for i in range(len(x)):
        if blocked[i]:
            kind[i] = KIND_UNRESOLVED
            edges[i, 0] = -1
            edges[i, 1] = -1
