"""Extra allowance for correlated error when excluding a second sampled parent."""

import math

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    KIND_SINGLE,
    KIND_UNRESOLVED,
    KIND_ZERO,
    PANEL_MASS_SCALE as PANEL_MASS_SCALE,
    X_PANEL_ERROR,
    X_SINGLE_ERROR,
)

# Exploratory ranking scales fixed before qualification, dimensionless.
PEER_ERROR_SCALE = 0.003
SINGLETON_SUPPORT_SCALE = 0.22
NAME_CONFLICT_WEIGHT = 300.0
NOISE_WEIGHT = 2.0


@kernel(overloads=OVERLOADS["uncertainty.account_for_noise"], cache=True, nogil=True)
def account_for_noise(x, scores, kind, edges, risks, budget):
    """Remove weak complete singleton claims after post-graph assembly has settled.

    The normalized mean includes other plausible singles, even when withheld. It is a proxy
    for the opportunity to observe single parents, not an inferred family assignment.
    Withdrawing a singleton also removes any dependent M0 claim on its named parent whose
    reverse-direction exclusion relied on that edge. Never add a call or modify an M2 claim.
    """
    n = len(x)
    denom = max(1, n - 1)
    for i in range(n):
        if kind[i] != KIND_SINGLE:
            continue
        support = 0.0
        for j in range(n):
            if j != i:
                support += min(1.0, (scores[j, 2] / SINGLETON_SUPPORT_SCALE) ** 3)
        support /= denom
        peer = x[i, X_PANEL_ERROR] / PEER_ERROR_SCALE
        exposure = support / PANEL_MASS_SCALE
        extra = NOISE_WEIGHT * peer**2 / (1.0 + exposure**2) + NAME_CONFLICT_WEIGHT * x[i, X_SINGLE_ERROR]
        # The cap prevents exponent overflow. Even the smallest fitted positive
        # estimate is above one after this amplification.
        risks[i, KIND_SINGLE] = min(1.0, risks[i, KIND_SINGLE] * math.exp(min(40.0, extra)))
        if risks[i, KIND_SINGLE] > budget:
            p0 = edges[i, 0]
            edges[i, 0] = -1
            kind[i] = KIND_UNRESOLVED
            if p0 >= 0 and kind[p0] == KIND_ZERO:
                kind[p0] = KIND_UNRESOLVED
