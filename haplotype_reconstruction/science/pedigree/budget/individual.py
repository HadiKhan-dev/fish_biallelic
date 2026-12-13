"""Additional evidence for a named link with uncertainty about its complement."""

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .complement import spread
from .lineage import paths
from .parameters import (
    CO_CALLABLE,
    CO_RESIDUAL,
    CORROB_SCALE,
    D_KNOWN,
    H_SCALE,
    X_COPARENT_CONFLICT,
    X_COPARENT_VOTE,
    X_OPPORTUNITY,
    X_PAIR_COVERAGE,
    X_PAIR_ERROR,
    X_PAIR_EXCHANGE_DIFF,
    X_PAIR_FAMILY_VOTES,
    X_PAIR_GAP,
    X_PAIR_LONGEST_TRACT,
    X_PAIR_MIN_NOVELTY,
    X_PAIR_NOVELTY,
    X_PAIR_REVERSE,
    X_PANEL_ERROR,
    X_PANEL_HET,
    X_PANEL_MASS,
    X_PANEL_MEAN_NOVELTY,
    X_PANEL_UNEXPLAINED,
    X_SINGLE_CHANGE_DIFF,
    X_SINGLE_CHANGE_RATIO,
    X_SINGLE_CHANGES,
    X_SINGLE_COVERAGE,
    X_SINGLE_DONOR,
    X_SINGLE_ERROR,
    X_SINGLE_EXCHANGE_DIFF,
    X_SINGLE_EXCHANGES,
    X_SINGLE_EXPOSED,
    X_SINGLE_FAMILY_VOTES,
    X_SINGLE_IDENTICAL,
    X_SINGLE_IN_BEST_PAIR,
    X_SINGLE_REV_EXCHANGES,
    X_SINGLE_REVERSE_SCORE,
    X_SINGLE_RUNNER,
    X_SINGLE_SCORE,
    X_SINGLE_TRACT,
)
from .transmission import EXTRA, metrics

NAMES: tuple[str, ...] = tuple(EXTRA) + (
    "pair_error",
    "pair_gap",
    "pair_reverse",
    "pair_longest_tract",
    "pair_coverage",
    "panel_mass",
    "panel_het",
    "panel_unexplained",
    "panel_error",
    "pair_novelty",
    "pair_exchange_diff",
    "opportunity",
    "coparent_conflict",
    "coparent_vote",
    "pair_family_votes",
    "pair_min_novelty",
    "panel_mean_novelty",
    "single_error",
    "single_tract",
    "single_coverage",
    "single_identical",
    "single_exposed",
    "single_exchanges",
    "single_rev_exchanges",
    "single_change_diff",
    "single_changes",
    "single_change_ratio",
    "single_family_votes",
    "single_score",
    "single_runner",
    "single_reverse_score",
    "single_exchange_diff",
    "n_contigs_scaled",
    "child_flat",
    "donor_flat",
    "donor_reuse",
    "panel_max_flat",
    "donor_pair_mass",
    "donor_single_mass",
    "child_pair_mass",
    "child_single_mass",
    "donor_depth",
    "child_depth",
    "donor_offspring_scaled",
    "donor_solitary_scaled",
    "panel_partial_mean",
    "complement_residual",
    "complement_callable",
    "pair_rank_score",
    "zero_rank_score",
    "single_rank_score",
    "donor_in_best_pair",
    "complement_spread",
)
assert len(NAMES) == 81 and len(set(NAMES)) == 81


@kernel(overloads=OVERLOADS["individual.descriptors"], cache=True, nogil=True)
def descriptors(x, p, d, h, b, f, R, r, ends, co, s, e):
    n = len(p)
    pair, single, depth, off, solo = paths(x, p, d, h, b)
    w = np.zeros((n, 81))
    avail = np.zeros(n, np.bool_)
    avg = np.mean((1.0 - pair) * single) if n > 0 else 0.0
    maxf = np.max(f) if len(f) > 0 else 0.0
    denom_b = max(1, b)
    for c in range(n):
        a = int(x[c, X_SINGLE_DONOR])
        if (
            a < 0
            or e[c, 0] >= 0
            or e[a, 0] == c
            or e[a, 1] == c
            or not x[c, X_SINGLE_SCORE] > x[c, X_SINGLE_RUNNER]
        ):
            continue
        if d[c, a, D_KNOWN] == 0 or co[c, CO_CALLABLE] <= 0:
            continue
        avail[c] = True
        v = w[c]
        v[:28] = metrics(x, d, r, ends, c, a)
        for k, j in enumerate(
            (
                X_PAIR_ERROR,
                X_PAIR_GAP,
                X_PAIR_REVERSE,
                X_PAIR_LONGEST_TRACT,
                X_PAIR_COVERAGE,
                X_PANEL_MASS,
                X_PANEL_HET,
                X_PANEL_UNEXPLAINED,
                X_PANEL_ERROR,
                X_PAIR_NOVELTY,
                X_PAIR_EXCHANGE_DIFF,
                X_OPPORTUNITY,
                X_COPARENT_CONFLICT,
                X_COPARENT_VOTE,
                X_PAIR_FAMILY_VOTES,
                X_PAIR_MIN_NOVELTY,
                X_PANEL_MEAN_NOVELTY,
                X_SINGLE_ERROR,
                X_SINGLE_TRACT,
                X_SINGLE_COVERAGE,
                X_SINGLE_IDENTICAL,
                X_SINGLE_EXPOSED,
                X_SINGLE_EXCHANGES,
                X_SINGLE_REV_EXCHANGES,
                X_SINGLE_CHANGE_DIFF,
                X_SINGLE_CHANGES,
                X_SINGLE_CHANGE_RATIO,
                X_SINGLE_FAMILY_VOTES,
                X_SINGLE_SCORE,
                X_SINGLE_RUNNER,
                X_SINGLE_REVERSE_SCORE,
                X_SINGLE_EXCHANGE_DIFF,
            )
        ):
            v[k + 28] = x[c, j]
        c42 = max(0.0, v[42])
        v[42] = c42 / (c42 + CORROB_SCALE)
        c55 = max(0.0, v[55])
        v[55] = c55 / (c55 + CORROB_SCALE)
        v[60] = h / (h + H_SCALE)
        v[61] = f[c]
        v[62] = f[a]
        v[63] = R[a]
        v[64] = maxf
        v[65] = pair[a]
        v[66] = single[a]
        v[67] = pair[c]
        v[68] = single[c]
        v[69] = depth[a]
        v[70] = depth[c]
        c71 = max(0.0, off[a])
        v[71] = c71 / (c71 + CORROB_SCALE)
        c72 = max(0.0, solo[a])
        v[72] = c72 / (c72 + CORROB_SCALE)
        v[73] = avg
        v[74] = co[c, CO_RESIDUAL]
        v[75] = co[c, CO_CALLABLE]
        v[76] = s[c, 0]
        v[77] = s[c, 1]
        v[78] = s[c, 2]
        v[79] = 1.0 if (a == p[c, 0] or a == p[c, 1] or x[c, X_SINGLE_IN_BEST_PAIR] > 0.0) else 0.0
        v[80] = spread(r, ends, c, a, e) / denom_b
    return w, avail
