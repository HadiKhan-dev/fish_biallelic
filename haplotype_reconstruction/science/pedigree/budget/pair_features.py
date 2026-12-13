"""Predictive measurements for the leading pair. No sample positions or true pedigree."""

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    CORROB_SCALE,
    D_DONOR_CHANGES,
    D_DONOR_HOMO,
    D_EXPOSED,
    D_FORCED_EXCHANGES,
    D_IDENTICAL,
    D_INCOMPATIBLE,
    D_KNOWN,
    H_SCALE,
    X_OPPORTUNITY,
    X_PAIR_COVERAGE,
    X_PANEL_ERROR,
    X_PANEL_HET,
    X_PANEL_MASS,
    X_PANEL_MEAN_NOVELTY,
)
from .strength import components

NAMES: tuple[str, ...] = (
    "opportunity",
    "panel_mass",
    "panel_unexplained",
    "pair_error",
    "pair_longest_tract",
    "pair_gap",
    "pair_reverse",
    "pair_novelty",
    "pair_exchange_diff",
    "coparent_conflict",
    "coparent_vote",
    "pair_family_votes",
    "pair_repeat",
    "pair_min_novelty",
    "parent_flat_max",
    "parent_reuse_max",
    "pair_coverage",
    "panel_het",
    "panel_error",
    "panel_mean_novelty",
    "n_contigs_scaled",
    "parent_incompat_max",
    "parent_identical_max",
    "parent_homo_max",
    "parent_exposed_min",
    "parent_changes_min",
    "parent_changes_max",
    "parent_exchanges_min",
    "parent_exchanges_max",
    "reverse_exchanges_min",
    "reverse_exchanges_max",
    "parent_coverage_min",
    "change_ratio",
    "parent_flat_min",
    "child_flat",
    "rival_min_error",
    "exchange_diff_min",
    "gap_reverse_min",
    "opportunity_mass_sqrt",
)
assert len(NAMES) == 39 and len(set(NAMES)) == 39


@kernel(overloads=OVERLOADS["pair_features.pairview"], cache=True, nogil=True)
def pairview(x, p, d, h, b, f, r):
    a = components(x, p, f, r)
    z = np.zeros((len(p), 39))
    z[:, :16] = a
    for c in range(len(p)):
        v = x[c]
        i, j = p[c]
        if i < 0:
            continue
        c11 = max(0.0, z[c, 11])
        z[c, 11] = c11 / (c11 + CORROB_SCALE)
        c12 = max(0.0, z[c, 12])
        z[c, 12] = c12 / (c12 + CORROB_SCALE)
        for t, k in enumerate((X_PAIR_COVERAGE, X_PANEL_HET, X_PANEL_ERROR, X_PANEL_MEAN_NOVELTY)):
            z[c, 16 + t] = v[k]
        z[c, 20] = h / (h + H_SCALE)
        z[c, 21] = max(
            d[c, i, D_INCOMPATIBLE] / max(1, d[c, i, D_KNOWN]),
            d[c, j, D_INCOMPATIBLE] / max(1, d[c, j, D_KNOWN]),
        )
        z[c, 22] = max(
            d[c, i, D_IDENTICAL] / max(1, d[c, i, D_KNOWN]),
            d[c, j, D_IDENTICAL] / max(1, d[c, j, D_KNOWN]),
        )
        z[c, 23] = max(
            d[c, i, D_DONOR_HOMO] / max(1, d[c, i, D_KNOWN]),
            d[c, j, D_DONOR_HOMO] / max(1, d[c, j, D_KNOWN]),
        )
        z[c, 24] = min(
            d[c, i, D_EXPOSED] / max(1, d[c, i, D_KNOWN]),
            d[c, j, D_EXPOSED] / max(1, d[c, j, D_KNOWN]),
        )
        z[c, 25] = min(d[c, i, D_DONOR_CHANGES], d[c, j, D_DONOR_CHANGES])
        z[c, 26] = max(d[c, i, D_DONOR_CHANGES], d[c, j, D_DONOR_CHANGES])
        z[c, 27] = min(d[c, i, D_FORCED_EXCHANGES], d[c, j, D_FORCED_EXCHANGES])
        z[c, 28] = max(d[c, i, D_FORCED_EXCHANGES], d[c, j, D_FORCED_EXCHANGES])
        z[c, 29] = min(d[i, c, D_FORCED_EXCHANGES], d[j, c, D_FORCED_EXCHANGES])
        z[c, 30] = max(d[i, c, D_FORCED_EXCHANGES], d[j, c, D_FORCED_EXCHANGES])
        z[c, 31] = min(d[c, i, D_KNOWN], d[c, j, D_KNOWN]) / max(1, b)
        z[c, 32] = (d[i, c, D_DONOR_CHANGES] + d[j, c, D_DONOR_CHANGES] + 2.0) / (
            d[c, i, D_DONOR_CHANGES] + d[c, j, D_DONOR_CHANGES] + 2.0
        )
        z[c, 33] = min(f[i], f[j])
        z[c, 34] = f[c]
        z[c, 35] = 1.0
        for t in range(len(p)):
            if t == i or t == j or t == c or not d[c, t, D_KNOWN]:
                continue
            z[c, 35] = min(z[c, 35], (d[c, t, D_INCOMPATIBLE] + 0.5) / (d[c, t, D_KNOWN] + 1.0))
        z[c, 36] = min(
            d[c, i, D_FORCED_EXCHANGES] - d[i, c, D_FORCED_EXCHANGES],
            d[c, j, D_FORCED_EXCHANGES] - d[j, c, D_FORCED_EXCHANGES],
        )
        z[c, 37] = min(a[c, 5], a[c, 6])
        z[c, 38] = v[X_OPPORTUNITY] * np.sqrt(max(0.0, v[X_PANEL_MASS]))
    return z
