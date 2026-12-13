"""A direct pair that is independently plausible in a densely sampled generational graph."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .lineage import paths
from .parameters import (
    FLAT_REFERENCE_SAMPLES,
    FLAT_REUSE_WEIGHT,
    REUSE_SCALE,
    X_OPPORTUNITY,
    X_PAIR_ERROR,
    X_PAIR_GAP,
    X_PAIR_REVERSE,
    X_PANEL_ERROR,
    X_PANEL_MASS,
)


@kernel(overloads=OVERLOADS["whole.score"], cache=True, nogil=True)
def score(x, p, d, h, b, f, amb, features):
    w, single, depth, _, _ = paths(x, p, d, h, b)
    incomplete = np.mean((1.0 - w) * single) if len(w) > 0 else 0.0
    flat_eff = FLAT_REFERENCE_SAMPLES * np.mean(f) if len(f) > 0 else 0.0
    no_source = math.exp(-2.4 * flat_eff)
    common = 1.0 / (1.0 + (incomplete / 0.125) ** 4)
    out = np.zeros(len(p))
    for c in range(len(p)):
        i, j = p[c]
        if i < 0:
            continue
        # Compare the scales on the original pair rank.
        g, learned, flat, reuse, _ = features[c]
        exposure = (reuse / REUSE_SCALE) ** 4
        base = max(g * (1.0 + exposure * (1.0 + FLAT_REUSE_WEIGHT * flat)), math.sqrt(learned / 500.0)) / (
            1.0 + FLAT_REUSE_WEIGHT * exposure * flat
        )
        equivalent = -math.expm1(-1.5 * base)
        gap = min(x[c, X_PAIR_GAP], x[c, X_PAIR_REVERSE])
        confidence = -math.expm1(-65.0 * gap)
        support = min(1.0, (x[c, X_PANEL_MASS] / 0.65) ** 2)
        availability = 1.0 / (1.0 + (3.8 / max(0.01, x[c, X_OPPORTUNITY])) ** 5)
        lower = min(depth[i], depth[j])
        mismatch = (depth[i] - depth[j]) ** 2
        loss = (
            4.0 * amb[c, 1] ** 2 * math.exp(-4.0 * lower)
            + (0.25 + 3.0 / (1.0 + 6.0 * lower)) * mismatch
            + 80.0 * x[c, X_PANEL_ERROR]
            + 34.0 * x[c, X_PAIR_ERROR]
            + 2.0 * x[c, X_PAIR_ERROR] / (0.02 + gap)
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
