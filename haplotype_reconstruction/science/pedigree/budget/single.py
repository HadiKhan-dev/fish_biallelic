"""Estimate support for exactly one sampled parent with evidence against every other candidate."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import OVERLAP_WEIGHT


@kernel(overloads=OVERLOADS["single.evidence"], cache=True, nogil=True)
def evidence(a, h, base, trees):
    if a[1] <= 0:
        return 0.0, 0.0
    shared, chrom, lost, handoff, c, r, overlap, par = a[2:10]
    local = math.exp(-3.0 * (lost + handoff) / (1.0 + c + r)) / (1.0 + OVERLAP_WEIGHT * overlap)
    inh = -math.expm1(-(0.25 + math.sqrt(shared * chrom)) / 3.0)
    indep = math.sqrt(math.expm1(-c / 4.0) * math.expm1(-r / 4.0))
    richness = math.sqrt(-math.expm1(-((par / (2.0 + 2.0 * max(1, h))) ** 2)))
    repeat = math.sqrt(a[1]) * local * inh * indep * richness
    if repeat <= 0:
        return 0.0, 0.0
    value = base
    for nodes in trees:
        t = 0
        while nodes[t, 0] >= 0.0:
            if np.float32(a[int(nodes[t, 0])]) <= nodes[t, 1]:
                t = int(nodes[t, 2])
            else:
                t = int(nodes[t, 3])
        value += nodes[t, 1]
    return repeat, value - math.log(1000.0)


@kernel(overloads=OVERLOADS["single.combine"], cache=True, nogil=True)
def combine(repeat, log_odds, remaining, bins, h, a):
    # Withhold if any rival is excluded only on one raw component.
    # Strength rises continuously with the residual count thereafter.
    replicated = -math.expm1(-remaining / (1.0 + 0.005 * bins))
    # Saturating evidence from donor changes per contig, shared observation
    # count, and mean peer support. All three are ranking features only.
    change = -math.expm1(-((a[9] / (2.0 * max(1, h))) ** 2))
    coverage = -math.expm1(-(((a[14] * bins) / 200.0) ** 2))
    support = -math.expm1(-((a[19] / 0.2) ** 2))
    return math.sqrt(repeat * replicated * change * coverage * support) * math.exp(0.1 * log_odds - 25.0 * a[21])
