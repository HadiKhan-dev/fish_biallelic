"""Development evidence for complete zero and single claims, given surviving exact pairs."""

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .absence import evidence0
from .parameters import (
    CO_CALLABLE,
    CO_RESIDUAL,
    CORROB_SCALE,
    D_DONOR_CHANGES,
    D_DONOR_HOMO,
    D_FORCED_EXCHANGES,
    D_IDENTICAL,
    D_INCOMPATIBLE,
    D_KNOWN,
    D_LONGEST_TRACT,
    FLAT_REUSE_WEIGHT,
    H_SCALE,
    REUSE_SCALE,
    X_OPPORTUNITY,
    X_PAIR_COVERAGE,
    X_PAIR_ERROR,
    X_PAIR_EXCHANGE_DIFF,
    X_PAIR_GAP,
    X_PAIR_LONGEST_TRACT,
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
    X_SINGLE_REV_EXCHANGES,
    X_SINGLE_REVERSE_SCORE,
    X_SINGLE_RUNNER,
    X_SINGLE_SCORE,
    X_SINGLE_TRACT,
)
from .single_rank import rank

COLUMNS: tuple[str, ...] = tuple(
    (
        "least mass peer_error change_relative origin coverage unrelated_peer hetero repeated "
        "pair_error pair_gap reversal pair_overlap longest strength direction joint_min joint_overlap "
        "single_error single_run single_coverage single_shared single_exposed single_switch reverse_switch "
        "delta single_change single_ratio family_votes single_weight runner reverse_score orientation "
        "flat_source panel_reuse direct_G "
        "d1_error d1_spread d1_longest d1_coverage d1_same d1_donor_change d1_orientation d1_forcing d1_homo "
        "d2_error d2_spread d2_longest d2_coverage d2_same d2_donor_change d2_orientation d2_forcing d2_homo "
        "d3_error d3_spread d3_longest d3_coverage d3_same d3_donor_change d3_orientation d3_forcing d3_homo "
        "noise breadth opposite other_count change_origin"
    ).split()
)
assert len(COLUMNS) == 68 and len(set(COLUMNS)) == 68


@kernel(overloads=OVERLOADS["secondary.nonpair"], cache=True, nogil=True)
def nonpair(x, p, d, h, b, flat, reuse, co, e, block, s):
    n = len(p)
    v = np.zeros((n, 68))
    z = evidence0(x, d, b, h, e)
    allowed = np.zeros((n, 2), np.bool_)
    near = np.empty(4)
    index = np.empty(4, np.int32)
    denom_h = max(1, h)
    denom_b = max(1, b)
    for c in range(n):
        if block[c] or e[c, 0] >= 0:
            continue
        near[:] = 2.0
        index[:] = -1
        checked = 0
        median_noise = 0.0
        mean_error = 0.0
        overlap = 1.0
        close = 0.0
        viable = True
        for j in range(n):
            if j == c or c == e[j, 0] or c == e[j, 1]:
                continue
            use = d[c, j, D_KNOWN]
            if use == 0:
                viable = False
                break
            checked += 1
            median_noise += d[c, j, D_DONOR_CHANGES] / denom_h
            overlap = min(overlap, use / denom_b)
            mean_error += d[c, j, D_INCOMPATIBLE] / use
            rate = (d[c, j, D_INCOMPATIBLE] + 0.5) / (use + 1.0)
            close += np.exp(-40 * rate)
            for k in range(4):
                # Equal smoothed rates can correspond to different raw
                # fractions. Order such values by observed bin count. The
                # identity-bearing fields of tied neighbors stay suppressed.
                if rate < near[k] or (rate == near[k] and index[k] >= 0 and use > d[c, index[k], D_KNOWN]):
                    for u in range(3, k, -1):
                        near[u] = near[u - 1]
                        index[u] = index[u - 1]
                    near[k] = rate
                    index[k] = j
                    break
        if not viable or checked < 3:
            continue
        allowed[c, 0] = True
        a = int(x[c, X_SINGLE_DONOR])
        u = x[c]
        allowed[c, 1] = a >= 0 and u[X_SINGLE_SCORE] > u[X_SINGLE_RUNNER] and e[a, 0] != c and e[a, 1] != c
        y = v[c]
        y[0] = z[c, 0]
        y[1] = u[X_PANEL_MASS]
        y[2] = u[X_PANEL_ERROR]
        y[3] = z[c, 3] / (1.0 + u[X_PANEL_MEAN_NOVELTY])
        y[4] = h / (h + H_SCALE)
        y[5] = u[X_OPPORTUNITY]
        y[6] = u[X_PANEL_UNEXPLAINED]
        y[7] = u[X_PANEL_HET]
        y[8] = np.sqrt(max(0.0, z[c, 1])) * z[c, 0] * np.exp(-90 * z[c, 2])
        y[9] = u[X_PAIR_ERROR]
        y[10] = u[X_PAIR_GAP]
        y[11] = u[X_PAIR_REVERSE]
        y[12] = u[X_PAIR_COVERAGE]
        y[13] = u[X_PAIR_LONGEST_TRACT]
        y[14] = s[c]
        y[15] = u[X_PAIR_NOVELTY] + u[X_PAIR_EXCHANGE_DIFF]
        y[16] = co[c, CO_RESIDUAL]
        y[17] = co[c, CO_CALLABLE]
        for it, f in enumerate(
            (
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
            y[18 + it] = u[f]
        fv = max(0.0, y[28])
        y[28] = fv / (fv + CORROB_SCALE)
        y[33] = flat[a] if a >= 0 else 0.0
        reuse_a = reuse[a] if a >= 0 else 0.0
        y[34] = reuse[a] if allowed[c, 1] else reuse[c]
        y[35] = rank(u, h, y[16], y[17], y[22], y[27]) / (
            1.0 + (reuse_a / REUSE_SCALE) ** 4 * (1.0 + FLAT_REUSE_WEIGHT * y[33])
        )
        if not allowed[c, 1]:
            y[16:34] = 0.0
            y[35] = 0.0
        for k in range(3):
            j = index[k]
            q = d[c, j]
            g = d[j, c]
            r = 36 + 9 * k
            y[r] = q[D_INCOMPATIBLE] / q[D_KNOWN]
            y[r + 1] = (q[D_INCOMPATIBLE] - q[D_LONGEST_TRACT]) / denom_b
            y[r + 2] = q[D_LONGEST_TRACT] / q[D_KNOWN]
            y[r + 3] = q[D_KNOWN] / denom_b
            y[r + 4] = q[D_IDENTICAL] / q[D_KNOWN]
            y[r + 5] = q[D_DONOR_CHANGES] / denom_h
            y[r + 6] = (q[D_FORCED_EXCHANGES] - g[D_FORCED_EXCHANGES]) / denom_h
            y[r + 7] = q[D_FORCED_EXCHANGES] / denom_h
            y[r + 8] = q[D_DONOR_HOMO] / q[D_KNOWN]
            # Avoid row-order information if the comparator has tied rivals.
            if (k > 0 and near[k] == near[k - 1]) or (k < 3 and near[k] == near[k + 1]):
                y[r + 1 : r + 9] = 0.0
        y[63] = median_noise / checked
        y[64] = overlap
        y[65] = mean_error / checked
        y[66] = close / checked
        y[67] = z[c, 3] / denom_h
    return v, allowed
