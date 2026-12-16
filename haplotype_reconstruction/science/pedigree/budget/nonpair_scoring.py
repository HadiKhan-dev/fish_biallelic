"""Zero-parent and single-parent evidence, secondary class-table odds, and transmission predictors."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .pair_scoring import rank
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
    OVERLAP_WEIGHT,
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
from .preprocessing import _gbdt_eval

COLUMNS: tuple[str, ...] = tuple(
    (
        "least mass peer_error change_relative origin coverage unrelated_peer hetero repeated "
        "pair_error pair_gap reversal pair_overlap longest strength direction joint_min joint_overlap "
        "single_error single_run single_coverage single_shared single_exposed single_switch reverse_switch "
        "delta single_change single_ratio family_votes single_weight runner reverse_score orientation "
        "flat_source panel_reuse direct_G "
        "d1_error d1_spread d1_longest d1_coverage d1_same d1_donor_change d1_orientation d1_forcing d1_homo "
        "d2_error d2_spread d2_longest d2_coverage d2_same d2_donor_change d2_orientation d2_forcing d2_homo "
        "d3_error d3_spread d3_longest d3_same d3_donor_change d3_orientation d3_homo "
        "noise breadth opposite other_count change_origin"
    ).split()
)
assert len(COLUMNS) == 66 and len(set(COLUMNS)) == 66

PREDICTOR_NAMES: tuple[str, ...] = (
    "single_score",
    "inherited",
    "inherited_chrom",
    "simultaneous",
    "bothforced",
    "parent_only",
    "residual",
    "overlap_sibling",
    "donor_change",
    "child_change",
    "forced_chrom",
    "residual_chrom",
    "raw_error",
    "support",
    "free",
    "inherited_reverse",
    "single_change_ratio",
    "n_contigs_scaled",
    "panel_mass",
    "panel_unexplained",
    "panel_error",
    "complement_residual",
    "single_exchanges",
    "opportunity",
)
assert len(PREDICTOR_NAMES) == 24 and len(set(PREDICTOR_NAMES)) == 24


@kernel(overloads=OVERLOADS["nonpair_scoring.evidence0"], cache=True, nogil=True)
def evidence0(x, d, b, h, e):
    """Evaluate evidence against all visible parents, after exact pair decisions."""
    n = len(x)
    v = np.zeros((n, 5))
    denom_b = max(1, b)
    for c in range(n):
        if e[c, 0] >= 0:
            continue
        least = 1.0
        order = 0
        max_changes = 0
        for j in range(n):
            max_changes = max(max_changes, d[j, c, D_DONOR_CHANGES])
            if j == c or e[j, 0] == c or e[j, 1] == c:
                continue
            coverage = d[c, j, D_KNOWN] / denom_b
            diff = (d[c, j, D_INCOMPATIBLE] - d[c, j, D_LONGEST_TRACT]) / denom_b
            least = min(least, diff * (-math.expm1(-h * coverage / 2.0)))
            order += 1
        if order == 0:
            continue
        v[c, 0] = least
        v[c, 1] = x[c, X_PANEL_MASS]
        v[c, 2] = x[c, X_PANEL_ERROR]
        v[c, 3] = max_changes
        v[c, 4] = b
    return v


@kernel(overloads=OVERLOADS["nonpair_scoring.rank0"], cache=True, nogil=True)
def rank0(v):
    least, mass, err, changes, b = v
    if not (least > 0.0 and b > 0.0 and mass > 0.0):
        return 0.0
    return least * math.sqrt(b) * math.sqrt(mass) * math.exp(-90 * err - 15 * changes / b)


@kernel(overloads=OVERLOADS["nonpair_scoring._nonpair_core"], cache=True, nogil=True)
def _nonpair_core(x, p, d, h, b, flat, reuse, co, e, block, s, z):
    n = len(p)
    v = np.zeros((n, 66))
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
            tied = (k > 0 and near[k] == near[k - 1]) or (k < 3 and near[k] == near[k + 1])
            if k < 2:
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
                if tied:
                    y[r + 1 : r + 9] = 0.0
            else:
                # d3_coverage and d3_forcing are zero-split across both h_models heads (A26-13).
                y[54] = q[D_INCOMPATIBLE] / q[D_KNOWN]
                y[55] = (q[D_INCOMPATIBLE] - q[D_LONGEST_TRACT]) / denom_b
                y[56] = q[D_LONGEST_TRACT] / q[D_KNOWN]
                y[57] = q[D_IDENTICAL] / q[D_KNOWN]
                y[58] = q[D_DONOR_CHANGES] / denom_h
                y[59] = (q[D_FORCED_EXCHANGES] - g[D_FORCED_EXCHANGES]) / denom_h
                y[60] = q[D_DONOR_HOMO] / q[D_KNOWN]
                if tied:
                    y[55:61] = 0.0
        y[61] = median_noise / checked
        y[62] = overlap
        y[63] = mean_error / checked
        y[64] = close / checked
        y[65] = z[c, 3] / denom_h
    return v, allowed


@kernel(overloads=OVERLOADS["nonpair_scoring.nonpair"], cache=True, nogil=True)
def nonpair(x, p, d, h, b, flat, reuse, co, e, block, s):
    """Development evidence for complete zero and single claims, given surviving exact pairs."""
    return _nonpair_core(x, p, d, h, b, flat, reuse, co, e, block, s, evidence0(x, d, b, h, e))


@kernel(overloads=OVERLOADS["nonpair_scoring.odds"], cache=True, nogil=True)
def odds(x, active, base, trees):
    """Portable numerical predictors learnt on simulations. Finite numeric covariates only."""
    s = np.zeros((len(x), 2))
    for i in range(len(x)):
        for k in range(2):
            if not active[i, k]:
                continue
            s[i, k] = math.exp(min(700.0, _gbdt_eval(x[i], base[k], trees[k])))
    return s


@kernel(overloads=OVERLOADS["nonpair_scoring.evidence"], cache=True, nogil=True)
def evidence(a, h, base, trees):
    """Estimate support for exactly one sampled parent with evidence against every other candidate."""
    if a[0] <= 0:
        return 0.0, 0.0
    shared, chrom, lost, handoff, c, r, overlap, par = a[1:9]
    local = math.exp(-3.0 * (lost + handoff) / (1.0 + c + r)) / (1.0 + OVERLAP_WEIGHT * overlap)
    inh = -math.expm1(-(0.25 + math.sqrt(shared * chrom)) / 3.0)
    indep = math.sqrt(math.expm1(-c / 4.0) * math.expm1(-r / 4.0))
    richness = math.sqrt(-math.expm1(-((par / (2.0 + 2.0 * max(1, h))) ** 2)))
    repeat = math.sqrt(a[0]) * local * inh * indep * richness
    if repeat <= 0:
        return 0.0, 0.0
    return repeat, _gbdt_eval(a, base, trees) - math.log(1000.0)


@kernel(overloads=OVERLOADS["nonpair_scoring.combine"], cache=True, nogil=True)
def combine(repeat, log_odds, remaining, bins, h, a):
    # Withhold if any rival is excluded only on one raw component.
    # Strength rises continuously with the residual count thereafter.
    replicated = -math.expm1(-remaining / (1.0 + 0.005 * bins))
    # Saturating evidence from donor changes per contig, shared observation
    # count, and mean peer support. All three are ranking features only.
    change = -math.expm1(-((a[8] / (2.0 * max(1, h))) ** 2))
    coverage = -math.expm1(-(((a[13] * bins) / 200.0) ** 2))
    support = -math.expm1(-((a[18] / 0.2) ** 2))
    return math.sqrt(repeat * replicated * change * coverage * support) * math.exp(0.1 * log_odds - 25.0 * a[20])


@kernel(overloads=OVERLOADS["nonpair_scoring.predictors"], cache=True, nogil=True)
def predictors(x, s, tr, co, h, aux):
    # zero_score and single_aux_odds are zero-split in transmit.npz (A26-13); aux kept for signature stability.
    out = np.zeros((len(x), 24))
    for i in range(len(x)):
        t = tr[i]
        out[i, 0] = s[i, 2]
        for j, k in enumerate((6, 19, 13, 16, 14, 15, 23, 10, 11, 17, 21, 1, 0, 7, 8)):
            out[i, 1 + j] = t[k]
        out[i, 16] = x[i, X_SINGLE_CHANGE_RATIO]
        out[i, 17] = h / (h + H_SCALE)
        out[i, 18] = x[i, X_PANEL_MASS]
        out[i, 19] = x[i, X_PANEL_UNEXPLAINED]
        out[i, 20] = x[i, X_PANEL_ERROR]
        out[i, 21] = co[i, CO_RESIDUAL]
        out[i, 22] = x[i, X_SINGLE_EXCHANGES]
        out[i, 23] = x[i, X_OPPORTUNITY]
    return out
