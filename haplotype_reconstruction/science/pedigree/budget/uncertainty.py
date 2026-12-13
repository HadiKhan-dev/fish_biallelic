"""Extra allowance for correlated error when excluding a second sampled parent."""

import math

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS

# Exploratory ranking scales fixed before qualification, dimensionless.
PEER_ERROR_SCALE = 0.003
SINGLETON_SUPPORT_SCALE = 0.22
PANEL_MASS_SCALE = 2.0
NAME_CONFLICT_WEIGHT = 300.0
NOISE_WEIGHT = 2.0


@kernel(overloads=OVERLOADS["uncertainty.account_for_noise"], cache=True, nogil=True)
def account_for_noise(x, scores, kind, edges, risks, budget):
    """Remove weak complete singleton claims after the entire original graph has settled.

    The sum includes other plausible singles, even when withheld. It is a proxy for
    the opportunity to observe single parents, not an inferred family assignment.
    Never add a call or change an M0 or M2 in this final step.
    """
    for i in range(len(x)):
        if kind[i] != 2:
            continue
        support = 0.0
        for j in range(len(x)):
            if j != i:
                support += min(1.0, (scores[j, 2] / SINGLETON_SUPPORT_SCALE) ** 3)
        peer = x[i, 32] / PEER_ERROR_SCALE
        exposure = support / PANEL_MASS_SCALE
        extra = NOISE_WEIGHT * peer**2 / (1.0 + exposure**2) + NAME_CONFLICT_WEIGHT * x[i, 80]
        # The cap prevents exponent overflow. Even the smallest fitted positive
        # estimate is above one after this amplification.
        risks[i, 2] = min(1.0, risks[i, 2] * math.exp(min(40.0, extra)))
        if risks[i, 2] > budget:
            edges[i, 0] = -1
            kind[i] = -1
