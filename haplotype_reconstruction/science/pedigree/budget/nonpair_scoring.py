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
from .preprocessing import _gbdt_eval, _gbdt_eval_scaled, _gbdt_inv_scales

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
def evidence0(x, d, b, h, e, p_edge=None):
    """Evaluate evidence against all visible parents, using soft child-exclusion weights when supplied (D09-03)."""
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
            if j == c:
                continue
            if p_edge is not None:
                p_jc = p_edge[j, c]
            else:
                p_jc = 1.0 if (e[j, 0] == c or e[j, 1] == c) else 0.0
            if p_jc >= 1.0 - 1.0e-12:
                continue
            coverage = d[c, j, D_KNOWN] / denom_b
            diff = (d[c, j, D_INCOMPATIBLE] - d[c, j, D_LONGEST_TRACT]) / denom_b
            raw_term = diff * (-math.expm1(-h * coverage / 2.0))
            eff_term = (1.0 - p_jc) * raw_term + p_jc * 1.0
            least = min(least, eff_term)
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
def _nonpair_core(x, p, d, h, b, flat, reuse, co, e, block, s, z, p_edge=None):
    n = len(p)
    v = np.zeros((n, 66))
    allowed = np.zeros((n, 2), np.bool_)
    near = np.empty(3)
    denom_h = max(1, h)
    denom_b = max(1, b)
    for c in range(n):
        if block[c] or e[c, 0] >= 0:
            continue
        near[:] = 2.0
        checked = 0
        median_noise = 0.0
        mean_error = 0.0
        overlap = 1.0
        close = 0.0
        w_sum = 0.0
        for j in range(n):
            if j == c:
                continue
            if p_edge is not None:
                p_jc = p_edge[j, c]
            else:
                p_jc = 1.0 if (c == e[j, 0] or c == e[j, 1]) else 0.0
            if p_jc >= 1.0 - 1.0e-12:
                continue
            w_rival = 1.0 - p_jc
            use = d[c, j, D_KNOWN]
            cov_j = use / denom_b
            eff_cov = w_rival * cov_j + p_jc * 1.0
            overlap = min(overlap, eff_cov)
            checked += 1
            wj = w_rival * (-math.expm1(-50.0 * cov_j))
            w_sum += wj
            median_noise += wj * (d[c, j, D_DONOR_CHANGES] / denom_h)
            mean_error += wj * (d[c, j, D_INCOMPATIBLE] / max(1, use))
            raw_rate = (d[c, j, D_INCOMPATIBLE] + 0.5) / (use + 1.0)
            rate = w_rival * raw_rate + p_jc * 2.0
            close += wj * np.exp(-40 * raw_rate)
            for k in range(3):
                if rate < near[k]:
                    for u in range(2, k, -1):
                        near[u] = near[u - 1]
                    near[k] = rate
                    break
        if overlap <= 0.0 or checked < 1:
            continue
        # Pad remaining comparator ranks smoothly for small cohorts (checked in {1, 2}, D09-13).
        if checked == 1:
            near[1] = near[0]
            near[2] = near[0]
        elif checked == 2:
            near[2] = near[1]
        allowed[c, 0] = True
        a = int(x[c, X_SINGLE_DONOR])
        u = x[c]
        if a >= 0:
            p_ac = p_edge[a, c] if p_edge is not None else (1.0 if (e[a, 0] == c or e[a, 1] == c) else 0.0)
        else:
            p_ac = 1.0
        allowed[c, 1] = a >= 0 and u[X_SINGLE_SCORE] > u[X_SINGLE_RUNNER] and p_ac < 1.0 - 1.0e-12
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
        w_ac = (1.0 - p_ac) if allowed[c, 1] else 0.0
        sm_w = w_ac * (-math.expm1(-200.0 * max(0.0, u[X_SINGLE_SCORE] - u[X_SINGLE_RUNNER]))) if allowed[c, 1] else 0.0
        y[35] = (
            w_ac
            * rank(u, h, y[16], y[17], y[22], y[27])
            / (1.0 + (reuse_a / REUSE_SCALE) ** 4 * (1.0 + FLAT_REUSE_WEIGHT * y[33]))
            if allowed[c, 1]
            else 0.0
        )
        # Smooth margin attenuation across single-donor ties (D09-10) instead of abrupt 19-feature cliff.
        for col in range(16, 34):
            y[col] *= sm_w
        y[34] = sm_w * reuse_a + (1.0 - sm_w) * reuse[c]
        # Symmetric smooth kernel-weighted neighbor quantiles around near[0..2] (D09-12 + D09-03):
        # matches exact rank-k peer when well-separated, averages tied peers symmetrically,
        # and blends low-mass ranks (e.g. near-confirmed children when < 3 non-child comparators
        # exist) smoothly toward rank k - 1 so crossing p_jc = 1 - 1e-12 has zero jump.
        prev0 = prev1 = prev2 = prev3 = prev4 = prev5 = prev6 = prev7 = prev8 = 0.0
        for k in range(3):
            rk = near[k]
            wk_sum = 0.0
            f0 = f1 = f2 = f3 = f4 = f5 = f6 = f7 = f8 = 0.0
            for j in range(n):
                if j == c:
                    continue
                if p_edge is not None:
                    p_jc = p_edge[j, c]
                else:
                    p_jc = 1.0 if (c == e[j, 0] or c == e[j, 1]) else 0.0
                if p_jc >= 1.0 - 1.0e-12:
                    continue
                w_rival = 1.0 - p_jc
                q = d[c, j]
                uj = q[D_KNOWN]
                raw_rj = (q[D_INCOMPATIBLE] + 0.5) / (uj + 1.0)
                rj = w_rival * raw_rj + p_jc * 2.0
                diff_r = abs(rj - rk)
                if diff_r > 0.1:
                    continue
                wk = w_rival * math.exp(-500.0 * diff_r)
                wk_sum += wk
                muj = max(1, uj)
                g = d[j, c]
                f0 += wk * (q[D_INCOMPATIBLE] / muj)
                f1 += wk * ((q[D_INCOMPATIBLE] - q[D_LONGEST_TRACT]) / denom_b)
                f2 += wk * (q[D_LONGEST_TRACT] / muj)
                f3 += wk * (uj / denom_b)
                f4 += wk * (q[D_IDENTICAL] / muj)
                f5 += wk * (q[D_DONOR_CHANGES] / denom_h)
                f6 += wk * ((q[D_FORCED_EXCHANGES] - g[D_FORCED_EXCHANGES]) / denom_h)
                f7 += wk * (q[D_FORCED_EXCHANGES] / denom_h)
                f8 += wk * (q[D_DONOR_HOMO] / muj)
            if wk_sum > 0.0:
                inv_wk = 1.0 / wk_sum
                c0 = f0 * inv_wk
                c1 = f1 * inv_wk
                c2 = f2 * inv_wk
                c3 = f3 * inv_wk
                c4 = f4 * inv_wk
                c5 = f5 * inv_wk
                c6 = f6 * inv_wk
                c7 = f7 * inv_wk
                c8 = f8 * inv_wk
                if k > 0 and wk_sum < 1.0:
                    alpha_k = wk_sum * wk_sum * (3.0 - 2.0 * wk_sum)
                    om_k = 1.0 - alpha_k
                    c0 = alpha_k * c0 + om_k * prev0
                    c1 = alpha_k * c1 + om_k * prev1
                    c2 = alpha_k * c2 + om_k * prev2
                    c3 = alpha_k * c3 + om_k * prev3
                    c4 = alpha_k * c4 + om_k * prev4
                    c5 = alpha_k * c5 + om_k * prev5
                    c6 = alpha_k * c6 + om_k * prev6
                    c7 = alpha_k * c7 + om_k * prev7
                    c8 = alpha_k * c8 + om_k * prev8
            elif k > 0:
                c0, c1, c2, c3, c4, c5, c6, c7, c8 = prev0, prev1, prev2, prev3, prev4, prev5, prev6, prev7, prev8
            else:
                c0 = c1 = c2 = c3 = c4 = c5 = c6 = c7 = c8 = 0.0
            prev0, prev1, prev2, prev3, prev4, prev5, prev6, prev7, prev8 = c0, c1, c2, c3, c4, c5, c6, c7, c8
            if k < 2:
                r = 36 + 9 * k
                y[r] = c0
                y[r + 1] = c1
                y[r + 2] = c2
                y[r + 3] = c3
                y[r + 4] = c4
                y[r + 5] = c5
                y[r + 6] = c6
                y[r + 7] = c7
                y[r + 8] = c8
            else:
                # d3_coverage and d3_forcing are zero-split across both h_models heads (A26-13).
                y[54] = c0
                y[55] = c1
                y[56] = c2
                y[57] = c4
                y[58] = c5
                y[59] = c6
                y[60] = c8
        w_denom = max(1.0e-12, w_sum)
        y[61] = median_noise / w_denom
        y[62] = overlap
        y[63] = mean_error / w_denom
        y[64] = close / w_denom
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
    for k in range(2):
        inv_tau = _gbdt_inv_scales(trees[k])
        for i in range(len(x)):
            if not active[i, k]:
                continue
            s[i, k] = math.exp(min(700.0, _gbdt_eval_scaled(x[i], base[k], trees[k], inv_tau)))
    return s


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _evidence_scaled(a, h, base, trees, inv_tau):
    """Estimate support for exactly one sampled parent with precomputed GBDT soft-split scales."""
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
    return repeat, _gbdt_eval_scaled(a, base, trees, inv_tau) - math.log(1000.0)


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
