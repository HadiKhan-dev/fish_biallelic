"""Allowance for cryptic competing relationships across a sampled family."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .cluster import signatures
from .directional import error_rates
from .lineage import paths

# Development scales on the number of singleton labels per diploid position,
# the joint mass of unexplained dyads and ancestry gaps, and the probability
# of seeing an identical unordered genotype in a peer. These are ranking
# scales, not hard thresholds for membership of a design.
PRIVATE_SCALE = 0.005
GENERATION_SCALE = 0.30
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
    mass = np.exp(-35.0 * d[:, :, 1] / np.maximum(d[:, :, 0], 1)) * d[:, :, 0] / b
    gap = 0.0
    for i in range(n):
        a, c = p[i]
        if a >= 0:
            gap += w[i] * abs(depth[a] - depth[c])
            for j in (a, c):
                mass[i, j] *= 1.0 - w[i]
                mass[j, i] *= 1.0 - w[i]
        a = int(x[i, 78])
        if a >= 0:
            mass[i, a] *= 1.0 - s[i]
            mass[a, i] *= 1.0 - s[i]
    gap /= 0.001 + w.sum()
    residual = mass.sum() / n
    rare = np.mean(error_rates(raw, ends)[:, 1])
    sharing = np.mean(signatures(raw, ends)[:, 3])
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
            limited = 1.0 / (1.0 + (x[i, 50] / OPPORTUNITY_SCALE) ** 4)
            load = (related + PAIR_LOAD * hidden * uneven * limited) * math.exp(-x[i, 36])
            risk[i, 0] = min(1.0, risk[i, 0] * math.exp(min(40.0, load)))
        # Even if no other candidate can supply the complement, a name
        # requires reliable direct evidence. This term only inflates risk.
        conflict = co[i, 0]
        load = (same + related) * math.exp(-COMPLEMENT_WEIGHT * conflict)
        load += MARGINAL_LOAD * hidden * math.exp(-EXCLUSION_WEIGHT * conflict)
        risk[i, 3] = min(1.0, risk[i, 3] * math.exp(min(40.0, load)))
        if kind[i] in (0, 3) and risk[i, kind[i]] > budget:
            blocked[i] = True
    # Withdrawing a named edge also removes the reverse-direction exclusion
    # it supplied. A singleton depended on pair directions, an absence could
    # depend on any released child. No alternative can enter in these passes.
    for i in range(len(x)):
        if blocked[i] and kind[i] == 0:
            for j in edges[i]:
                if j >= 0 and kind[j] == 2:
                    blocked[j] = True
    for i in range(len(x)):
        if blocked[i]:
            for j in edges[i]:
                if j >= 0 and kind[j] == 1:
                    blocked[j] = True
    for i in range(len(x)):
        if blocked[i]:
            kind[i] = -1
            edges[i, 0] = -1
            edges[i, 1] = -1
