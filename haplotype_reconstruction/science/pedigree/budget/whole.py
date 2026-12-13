"""A direct pair that is independently plausible in a densely sampled generational graph."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .lineage import paths


@kernel(overloads=OVERLOADS["whole.score"], cache=True, nogil=True)
def score(x, p, d, h, b, f, amb, features):
    w, single, depth, _, _ = paths(x, p, d, h, b)
    incomplete = np.mean((1.0 - w) * single)
    no_source = math.exp(-2.4 * np.sum(f))
    common = 1.0 / (1.0 + (incomplete / 0.125) ** 4)
    out = np.zeros(len(p))
    for c in range(len(p)):
        i, j = p[c]
        if i < 0:
            continue
        # Compare the scales on the original pair rank.
        g, learned, flat, reuse, _ = features[c]
        exposure = (reuse / 0.45) ** 4
        base = max(g * (1.0 + exposure * (1.0 + 10.0 * flat)), math.sqrt(learned / 500.0)) / (
            1.0 + 11.0 * exposure * flat
        )
        equivalent = -math.expm1(-1.5 * base)
        gap = min(x[c, 1], x[c, 2])
        confidence = -math.expm1(-65.0 * gap)
        support = min(1.0, (x[c, 25] / 0.65) ** 2)
        availability = 1.0 / (1.0 + (3.8 / max(0.01, x[c, 50])) ** 5)
        lower = min(depth[i], depth[j])
        mismatch = (depth[i] - depth[j]) ** 2
        loss = (
            4.0 * amb[c, 1] ** 2 * math.exp(-4.0 * lower)
            + (0.25 + 3.0 / (1.0 + 6.0 * lower)) * mismatch
            + 80.0 * x[c, 32]
            + 34.0 * x[c, 0]
            + 2.0 * x[c, 0] / (0.02 + gap)
            + 2.0 * amb[c, 6]
        )
        # A conflicting inference for the generations from single as
        # well as double links is independent reason to be cautious.
        equal = 1.0 / (1.0 + ((depth[i] - depth[j]) / 0.5) ** 2)
        out[c] = (
            24.0
            * common
            * no_source
            * math.exp(-loss)
            * confidence
            * support
            * availability
            * math.sqrt(equal * equivalent)
        )
    return out
