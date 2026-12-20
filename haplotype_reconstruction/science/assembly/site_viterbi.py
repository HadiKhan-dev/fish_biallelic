"""Shared site-level 1+2-switch unordered-pair Viterbi core (A20-10 Family A).

Serves both ``count_rule.founder_gate`` (``_pi_plus_viterbi_kernel``) and ``exchange``
(``_paint_viterbi``) with identical Li-Stephens single-homologue transition arithmetic,
7-code robust log emissions, adaptive ``O(sqrt(L))`` checkpointed traceback, and
optimal-path-only tie tracking (A20-02, packed as ``-(source + 1)`` in ``int16``
backpointers, valid up to ``K = 255`` since ``255 * 256 // 2 = 32640 <= 32766``).

Kept as a lightweight leaf importing only modules already inside ``JOIN_CODE_ROOTS``
so ``founder_gate`` incurs no transitive import-closure growth.
"""

from __future__ import annotations

import math

import numpy as np

from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.science.shared.emissions import (
    centred_likelihoods,
    predictive_likelihood,
    robust_log_likelihood,
)

from .parameters import EXCHANGE_PAINT_TIE_TOL as _TIE_TOL
from .refinement.objective import pair_code7

CHECKPOINT_MIN_STEP = 256

__all__ = [
    "CHECKPOINT_MIN_STEP",
    "collect_active_sites",
    "collect_active_sites_rho",
    "decode_sample_active",
    "forward_backward_sample_active",
    "init_viterbi_scores",
    "precompute_adj_step_cost",
    "site_emissions",
    "step_switch_cost",
    "step_switch_cost_pre",
    "viterbi_step_back",
    "viterbi_step_score",
]


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def site_emissions(p0, p1, p2, part, out):
    """Robust log terms of pair codes 0..2 (and 3..6 when ``part`` is True) at one site."""
    out[0] = robust_log_likelihood(p0)
    out[1] = robust_log_likelihood(p1)
    out[2] = robust_log_likelihood(p2)
    if part:
        out[3] = robust_log_likelihood(predictive_likelihood(p0, p1, p2, 3))
        out[4] = robust_log_likelihood(predictive_likelihood(p0, p1, p2, 4))
        out[5] = robust_log_likelihood(predictive_likelihood(p0, p1, p2, 5))
        out[6] = robust_log_likelihood(predictive_likelihood(p0, p1, p2, 6))


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def step_switch_cost_pre(mass, floor, one_minus_inv_k, log_k):
    """Single-homologue switch cost from hazard ``mass`` with precomputed ``1 - 1/K`` and ``log(K)``.

    Clamps ``rho = 1 - exp(-mass)`` below at ``floor`` (``0.0`` gives ``+inf`` when ``rho <= 0``).
    """
    rho = -math.expm1(-mass)
    if rho < floor:
        rho = floor
    if rho <= 0.0:
        return np.inf
    if rho >= 1.0:
        return 0.0
    return math.log1p(-rho * one_minus_inv_k) - math.log(rho) + log_k


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def step_switch_cost(mass, floor, k_eff):
    """Single-homologue switch cost from hazard ``mass`` and effective founder count ``k_eff``."""
    return step_switch_cost_pre(mass, floor, 1.0 - 1.0 / k_eff, math.log(float(k_eff)))


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def precompute_adj_step_cost(sites, hazards, floor, one_minus_inv_k, log_k):
    """float64[sites]: switch cost between adjacent sites ``f - 1`` and ``f`` (``[0] = +inf``)."""
    adj = np.empty(sites, np.float64)
    if sites > 0:
        adj[0] = np.inf
        for f in range(1, sites):
            adj[f] = step_switch_cost_pre(hazards[f], floor, one_minus_inv_k, log_k)
    return adj


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def collect_active_sites(
    evidence,
    s,
    columns,
    use_columns,
    kept,
    hazards,
    adj_step_cost,
    floor,
    one_minus_inv_k,
    log_k,
    active,
    step_cost,
):
    """Collect informative kept sites of sample ``s`` and their entering switch costs; return count."""
    sites = kept.shape[0]
    count = np.int64(0)
    mass = 0.0
    for f in range(sites):
        if count > 0:
            mass += hazards[f]
        if not kept[f]:
            continue
        col = columns[f] if use_columns else f
        ok, _, _, _ = centred_likelihoods(evidence[s, col, 0], evidence[s, col, 1], evidence[s, col, 2])
        if not ok:
            continue
        active[count] = f
        if count == 0:
            step_cost[0] = np.inf
        elif f == active[count - 1] + 1:
            step_cost[count] = adj_step_cost[f]
        else:
            step_cost[count] = step_switch_cost_pre(mass, floor, one_minus_inv_k, log_k)
        mass = 0.0
        count += 1
    return count


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _load_site_em(evidence, s, columns, use_columns, partial, use_partial, f, e):
    col = columns[f] if use_columns else f
    part = partial[f] if use_partial else True
    site_emissions(
        np.float64(evidence[s, col, 0]),
        np.float64(evidence[s, col, 1]),
        np.float64(evidence[s, col, 2]),
        part,
        e,
    )


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def init_viterbi_scores(haps, hf, f, e, score):
    """Initialise unordered-pair scores from emissions ``e`` at site ``f``."""
    founders = hf.shape[0]
    all_called = True
    for a in range(founders):
        ha = haps[a, f]
        hf[a] = ha
        if ha < 0:
            all_called = False
    z = 0
    for a in range(founders):
        ha = hf[a]
        for b in range(a, founders):
            code = ha + hf[b] if all_called else pair_code7(ha, hf[b])
            score[z] = e[code]
            z += 1


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def viterbi_step_score(score, new, best_of, haps, hf, f, e, c):
    """Score-only unordered-pair 1+2-switch Viterbi transition + emission step (no backpointers)."""
    founders = best_of.shape[0]
    pairs = score.shape[0]
    for a in range(founders):
        best_of[a] = -np.inf
    overall = -np.inf
    z = 0
    for a in range(founders):
        for b in range(a, founders):
            val = score[z]
            if val > best_of[a]:
                best_of[a] = val
            if val > best_of[b]:
                best_of[b] = val
            if val > overall:
                overall = val
            z += 1
    all_called = True
    for a in range(founders):
        ha = haps[a, f]
        hf[a] = ha
        if ha < 0:
            all_called = False
    two_v = overall - 2.0 * c
    z = 0
    for a in range(founders):
        ha = hf[a]
        one_a = best_of[a] - c
        for b in range(a, founders):
            best = score[z]
            if one_a > best:
                best = one_a
            one_b = best_of[b] - c
            if one_b > best:
                best = one_b
            if two_v > best:
                best = two_v
            code = ha + hf[b] if all_called else pair_code7(ha, hf[b])
            new[z] = best + e[code]
            z += 1
    for z in range(pairs):
        score[z] = new[z]


@kernel(
    overloads="f64[1]*7, i64[1], b[1], i16[2]:?, i16[1], i64, f64[1], f64, b*2, i16[2], i64",
    cache=True,
    nogil=True,
)
def viterbi_step_back(
    score,
    new,
    best_of,
    second_of,
    tol_of,
    one_of,
    tol_one_of,
    arg_of,
    tie_of,
    haps,
    hf,
    f,
    e,
    c,
    check_ties,
    min_one_tie,
    seg_back,
    back_row,
):
    """Unordered-pair Viterbi step recording ``int16`` backpointers (``-(source + 1)`` when tied).

    When ``min_one_tie`` is True (``exchange``), 1-switch ties between ``a`` and ``b`` are tested at
    ``tol_one = tol * (1 + |max(one_a, one_b)|)`` and pick ``min(arg_of[a], arg_of[b])``. When False
    (``founder_gate``), ties are tested at ``tol * (1 + |top_v|)`` and prefer ``arg_of[a]``.
    """
    founders = best_of.shape[0]
    pairs = score.shape[0]
    track_second = check_ties and not min_one_tie
    for a in range(founders):
        best_of[a] = -np.inf
        if track_second:
            second_of[a] = -np.inf
        arg_of[a] = -1
        tie_of[a] = False
    overall = -np.inf
    overall_second = -np.inf
    overall_arg = -1
    overall_tie = False
    z = 0
    for a in range(founders):
        for b in range(a, founders):
            val = score[z]
            if val > best_of[a]:
                if track_second:
                    second_of[a] = best_of[a]
                best_of[a] = val
            elif track_second and val > second_of[a]:
                second_of[a] = val
            if b != a:
                if val > best_of[b]:
                    if track_second:
                        second_of[b] = best_of[b]
                    best_of[b] = val
                elif track_second and val > second_of[b]:
                    second_of[b] = val
            if val > overall:
                if track_second:
                    overall_second = overall
                overall = val
            elif track_second and val > overall_second:
                overall_second = val
            z += 1
    for a in range(founders):
        ba = best_of[a]
        tol_of[a] = _TIE_TOL * (1.0 + abs(ba)) if np.isfinite(ba) else 0.0
        oa = ba - c
        one_of[a] = oa
        if min_one_tie:
            tol_one_of[a] = _TIE_TOL * (1.0 + abs(oa)) if np.isfinite(oa) else 0.0
    tol_ov = _TIE_TOL * (1.0 + abs(overall)) if np.isfinite(overall) else 0.0
    z = 0
    for a in range(founders):
        ba = best_of[a]
        ta = tol_of[a]
        for b in range(a, founders):
            val = score[z]
            if val >= ba - ta:
                if arg_of[a] < 0:
                    arg_of[a] = z
                elif check_ties and min_one_tie:
                    tie_of[a] = True
            if b != a and val >= best_of[b] - tol_of[b]:
                if arg_of[b] < 0:
                    arg_of[b] = z
                elif check_ties and min_one_tie:
                    tie_of[b] = True
            if val >= overall - tol_ov:
                if overall_arg < 0:
                    overall_arg = z
                elif check_ties and min_one_tie:
                    overall_tie = True
            z += 1
    all_called = True
    for a in range(founders):
        ha = haps[a, f]
        hf[a] = ha
        if ha < 0:
            all_called = False
    two_v = overall - 2.0 * c
    z = 0
    for a in range(founders):
        ha = hf[a]
        one_a = one_of[a]
        tol_one_a = tol_one_of[a] if min_one_tie else 0.0
        arg_a = arg_of[a]
        tie_a = tie_of[a]
        for b in range(a, founders):
            stay_v = score[z]
            one_b = one_of[b]
            top_v = stay_v
            if one_a > top_v:
                top_v = one_a
            if one_b > top_v:
                top_v = one_b
            if two_v > top_v:
                top_v = two_v
            tol_top = _TIE_TOL * (1.0 + abs(top_v)) if np.isfinite(top_v) else 0.0
            stay_ok = stay_v >= top_v - tol_top
            ok1 = one_a >= top_v - tol_top
            ok2 = (b != a) and (one_b >= top_v - tol_top)
            two_ok = two_v >= top_v - tol_top
            is_tied = False
            if stay_ok:
                source = z
                if check_ties and (ok1 or ok2 or two_ok):
                    is_tied = True
            elif ok1 or ok2:
                if min_one_tie:
                    if b == a:
                        source = arg_a
                        one_tied = tie_a
                    else:
                        if one_a >= one_b:
                            one_max = one_a
                            tol_one = tol_one_a
                        else:
                            one_max = one_b
                            tol_one = tol_one_of[b]
                        if np.isfinite(one_max) and abs(one_a - one_b) <= tol_one:
                            source = arg_a if arg_a <= arg_of[b] else arg_of[b]
                            one_tied = True
                        elif one_a >= one_b:
                            source = arg_a
                            one_tied = tie_a
                        else:
                            source = arg_of[b]
                            one_tied = tie_of[b]
                    if check_ties and (two_ok or one_tied):
                        is_tied = True
                elif ok1 and (b == a or one_a >= one_b - tol_top):
                    source = arg_a
                    if check_ties and ((second_of[a] - c >= top_v - tol_top) or ok2 or two_ok):
                        is_tied = True
                else:
                    source = arg_of[b]
                    if check_ties and ((second_of[b] - c >= top_v - tol_top) or two_ok):
                        is_tied = True
            else:
                source = overall_arg
                if check_ties and (overall_tie if min_one_tie else (overall_second - 2.0 * c >= top_v - tol_top)):
                    is_tied = True
            code = ha + hf[b] if all_called else pair_code7(ha, hf[b])
            new[z] = top_v + e[code]
            seg_back[back_row, z] = -(source + 1) if is_tied else source
            z += 1
    for z in range(pairs):
        score[z] = new[z]


@kernel(
    overloads="i16[2]:ro, f32[3]:ro, i64, i64[1], b, b[1], b, i32[1], f64[1], i64*2, b*3, f64[2], i16[2], i16[1]",
    cache=True,
    nogil=True,
)
def decode_sample_active(
    haps,
    evidence,
    s,
    columns,
    use_columns,
    partial,
    use_partial,
    active,
    step_cost,
    count,
    step,
    reverse,
    check_ties,
    min_one_tie,
    ckpt,
    seg_back,
    out_path,
):
    """Run one-direction checkpointed Viterbi over ``active[:count]``; write ``out_path[:count]``
    in forward active order and return ``(end_max, had_tie)`` (``had_tie`` is strictly along the
    traced optimal path when ``check_ties`` is True, else False)."""
    founders = haps.shape[0]
    pairs = founders * (founders + 1) // 2
    direct = count <= step
    n_ckpt = 1 if direct else (count - 1) // step + 1

    score = np.empty(pairs, np.float64)
    new = np.empty(pairs, np.float64)
    best_of = np.empty(founders, np.float64)
    second_of = np.empty(founders, np.float64)
    tol_of = np.empty(founders, np.float64)
    one_of = np.empty(founders, np.float64)
    tol_one_of = np.empty(founders, np.float64)
    arg_of = np.empty(founders, np.int64)
    tie_of = np.zeros(founders, np.bool_)
    hf = np.empty(founders, np.int16)
    e = np.empty(7, np.float64)

    idx0 = (count - 1) if reverse else 0
    f0 = np.int64(active[idx0])
    _load_site_em(evidence, s, columns, use_columns, partial, use_partial, f0, e)
    init_viterbi_scores(haps, hf, f0, e, score)
    if direct:
        for z in range(pairs):
            seg_back[0, z] = z
    else:
        for z in range(pairs):
            ckpt[0, z] = score[z]

    for pos in range(1, count):
        idx = (count - 1 - pos) if reverse else pos
        f = np.int64(active[idx])
        c = step_cost[idx + 1] if reverse else step_cost[idx]
        _load_site_em(evidence, s, columns, use_columns, partial, use_partial, f, e)
        if direct:
            viterbi_step_back(
                score, new, best_of, second_of, tol_of, one_of, tol_one_of, arg_of, tie_of,
                haps, hf, f, e, c, np.bool_(check_ties), np.bool_(min_one_tie), seg_back, np.int64(pos),
            )
        else:
            viterbi_step_score(score, new, best_of, haps, hf, f, e, c)
            if pos % step == 0:
                c_idx = pos // step
                for z in range(pairs):
                    ckpt[c_idx, z] = score[z]

    end_max = -np.inf
    for z in range(pairs):
        if score[z] > end_max:
            end_max = score[z]
    tol_end = _TIE_TOL * (1.0 + abs(end_max)) if np.isfinite(end_max) else 0.0
    state = -1
    had_tie = False
    for z in range(pairs):
        if score[z] >= end_max - tol_end:
            if state < 0:
                state = z
            elif check_ties:
                had_tie = True
    if state < 0:
        state = 0

    cur = state
    if direct:
        for pos in range(count - 1, -1, -1):
            idx = (count - 1 - pos) if reverse else pos
            out_path[idx] = cur
            raw = int(seg_back[pos, cur])
            if raw < 0:
                had_tie = True
                cur = -(raw + 1)
            else:
                cur = raw
    else:
        for c_idx in range(n_ckpt - 1, -1, -1):
            seg_start = c_idx * step
            seg_end = seg_start + step
            if seg_end >= count:
                seg_end = count - 1
            if seg_end > seg_start:
                for z in range(pairs):
                    score[z] = ckpt[c_idx, z]
                for pos in range(seg_start + 1, seg_end + 1):
                    idx = (count - 1 - pos) if reverse else pos
                    f = np.int64(active[idx])
                    c = step_cost[idx + 1] if reverse else step_cost[idx]
                    _load_site_em(evidence, s, columns, use_columns, partial, use_partial, f, e)
                    viterbi_step_back(
                        score, new, best_of, second_of, tol_of, one_of, tol_one_of, arg_of, tie_of,
                        haps, hf, f, e, c, np.bool_(check_ties), np.bool_(min_one_tie), seg_back, np.int64(pos - seg_start),
                    )
                for pos in range(seg_end, seg_start, -1):
                    idx = (count - 1 - pos) if reverse else pos
                    out_path[idx] = cur
                    raw = int(seg_back[pos - seg_start, cur])
                    if raw < 0:
                        had_tie = True
                        cur = -(raw + 1)
                    else:
                        cur = raw
        out_path[idx0] = cur
    return end_max, had_tie


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def collect_active_sites_rho(evidence, s, columns, use_columns, kept, hazards, active, step_rho):
    """Collect informative kept sites of sample ``s`` and their entering redraw probabilities ``1 - exp(-mass)``."""
    sites = kept.shape[0]
    count = np.int64(0)
    mass = 0.0
    for f in range(sites):
        if count > 0:
            mass += hazards[f]
        if not kept[f]:
            continue
        col = columns[f] if use_columns else f
        ok, _, _, _ = centred_likelihoods(evidence[s, col, 0], evidence[s, col, 1], evidence[s, col, 2])
        if not ok:
            continue
        active[count] = f
        if count == 0:
            step_rho[0] = 0.0
        else:
            rho = -math.expm1(-mass) if mass > 0.0 else 0.0
            if rho > 1.0:
                rho = 1.0
            step_rho[count] = rho
        mass = 0.0
        count += 1
    return count


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _exp_site_em(e, em_lin):
    """Exponentiate max-shifted 7-code log emissions into ``em_lin[:7]`` in ``(0, 1]``."""
    e_max = e[0]
    for code in range(1, 7):
        if e[code] > e_max:
            e_max = e[code]
    for code in range(7):
        em_lin[code] = math.exp(e[code] - e_max)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fb_init_alpha(haps, hf, f, em_lin, alpha):
    """Normalised ordered-pair forward distribution at the first active site ``f``."""
    founders = hf.shape[0]
    all_called = True
    for a in range(founders):
        ha = haps[a, f]
        hf[a] = ha
        if ha < 0:
            all_called = False
    tot = 0.0
    z = 0
    for a in range(founders):
        ha = hf[a]
        for b in range(a, founders):
            code = ha + hf[b] if all_called else pair_code7(ha, hf[b])
            v = em_lin[code]
            alpha[z] = v
            tot += v if a == b else 2.0 * v
            z += 1
    if tot > 1e-300:
        inv = 1.0 / tot
        for idx in range(z):
            alpha[idx] *= inv
    else:
        inv_k2 = 1.0 / float(founders * founders)
        for idx in range(z):
            alpha[idx] = inv_k2


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fb_fwd_step(alpha, new, row, haps, hf, f, em_lin, rho):
    """Exact O(K^2) symmetric Li-Stephens ordered-pair forward transition + emission at site ``f``."""
    founders = row.shape[0]
    for a in range(founders):
        row[a] = 0.0
    z = 0
    for a in range(founders):
        for b in range(a, founders):
            v = alpha[z]
            row[a] += v
            if b != a:
                row[b] += v
            z += 1
    tot_a = 0.0
    for a in range(founders):
        tot_a += row[a]
    stay = 1.0 - rho
    jump = rho / float(founders)
    stay2 = stay * stay
    sj = stay * jump
    jj_tot = (jump * jump) * tot_a
    all_called = True
    for a in range(founders):
        ha = haps[a, f]
        hf[a] = ha
        if ha < 0:
            all_called = False
    tot = 0.0
    z = 0
    for a in range(founders):
        ha = hf[a]
        ra = row[a]
        for b in range(a, founders):
            code = ha + hf[b] if all_called else pair_code7(ha, hf[b])
            pred = stay2 * alpha[z] + sj * (ra + row[b]) + jj_tot
            v = pred * em_lin[code]
            new[z] = v
            tot += v if a == b else 2.0 * v
            z += 1
    if tot > 1e-300:
        inv = 1.0 / tot
        for idx in range(z):
            alpha[idx] = new[idx] * inv
    else:
        inv_k2 = 1.0 / float(founders * founders)
        for idx in range(z):
            alpha[idx] = inv_k2


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fb_bwd_step(beta, new, row, haps, hf, f, em_lin, rho):
    """Exact O(K^2) symmetric Li-Stephens ordered-pair emission at site ``f`` + backward transition."""
    founders = row.shape[0]
    all_called = True
    for a in range(founders):
        ha = haps[a, f]
        hf[a] = ha
        if ha < 0:
            all_called = False
    for a in range(founders):
        row[a] = 0.0
    z = 0
    for a in range(founders):
        ha = hf[a]
        for b in range(a, founders):
            code = ha + hf[b] if all_called else pair_code7(ha, hf[b])
            v = beta[z] * em_lin[code]
            new[z] = v
            row[a] += v
            if b != a:
                row[b] += v
            z += 1
    tot_b = 0.0
    for a in range(founders):
        tot_b += row[a]
    stay = 1.0 - rho
    jump = rho / float(founders)
    stay2 = stay * stay
    sj = stay * jump
    jj_tot = (jump * jump) * tot_b
    tot = 0.0
    z = 0
    for a in range(founders):
        ra = row[a]
        for b in range(a, founders):
            v = stay2 * new[z] + sj * (ra + row[b]) + jj_tot
            beta[z] = v
            tot += v if a == b else 2.0 * v
            z += 1
    if tot > 1e-300:
        inv = 1.0 / tot
        for idx in range(z):
            beta[idx] *= inv
    else:
        inv_k2 = 1.0 / float(founders * founders)
        for idx in range(z):
            beta[idx] = inv_k2


@kernel(
    overloads="i16[2]:ro, f32[3]:ro, i64, i64[1], b, b[1], b, i32[1], f64[1], i64*2, f64[2], f64[2], i16[1], f32[1], i16[1], f32[1]",
    cache=True,
    nogil=True,
)
def forward_backward_sample_active(
    haps,
    evidence,
    s,
    columns,
    use_columns,
    partial,
    use_partial,
    active,
    step_rho,
    count,
    step,
    ckpt,
    seg_alpha,
    out_top1,
    out_p1,
    out_top2,
    out_p2,
):
    """Exact checkpointed O(K^2 L) forward-backward marginal pair posteriors over ``active[:count]`` (D05-18).

    Uses ``O(sqrt(L) * K^2)`` memory via ``ckpt`` and ``seg_alpha``, strictly chromosome-mirror reversible,
    writing the top-2 unordered pair states ``(out_top1, out_p1)`` and ``(out_top2, out_p2)`` at every
    active site in forward order.
    """
    founders = haps.shape[0]
    pairs = founders * (founders + 1) // 2
    direct = count <= step
    n_ckpt = 1 if direct else (count - 1) // step + 1

    alpha = np.empty(pairs, np.float64)
    beta = np.empty(pairs, np.float64)
    new = np.empty(pairs, np.float64)
    row = np.empty(founders, np.float64)
    hf = np.empty(founders, np.int16)
    e = np.empty(7, np.float64)
    em_lin = np.empty(7, np.float64)

    f0 = np.int64(active[0])
    _load_site_em(evidence, s, columns, use_columns, partial, use_partial, f0, e)
    _exp_site_em(e, em_lin)
    _fb_init_alpha(haps, hf, f0, em_lin, alpha)
    if direct:
        for z in range(pairs):
            seg_alpha[0, z] = alpha[z]
    else:
        for z in range(pairs):
            ckpt[0, z] = alpha[z]

    for pos in range(1, count):
        f = np.int64(active[pos])
        _load_site_em(evidence, s, columns, use_columns, partial, use_partial, f, e)
        _exp_site_em(e, em_lin)
        _fb_fwd_step(alpha, new, row, haps, hf, f, em_lin, step_rho[pos])
        if direct:
            for z in range(pairs):
                seg_alpha[pos, z] = alpha[z]
        elif pos % step == 0:
            c_idx = pos // step
            for z in range(pairs):
                ckpt[c_idx, z] = alpha[z]

    inv_k2 = 1.0 / float(founders * founders)
    for z in range(pairs):
        beta[z] = inv_k2

    for c_idx in range(n_ckpt - 1, -1, -1):
        seg_start = 0 if direct else c_idx * step
        seg_end = (count - 1) if direct else (seg_start + step - 1)
        if seg_end >= count:
            seg_end = count - 1
        if not direct:
            for z in range(pairs):
                v = ckpt[c_idx, z]
                alpha[z] = v
                seg_alpha[0, z] = v
            for pos in range(seg_start + 1, seg_end + 1):
                f = np.int64(active[pos])
                _load_site_em(evidence, s, columns, use_columns, partial, use_partial, f, e)
                _exp_site_em(e, em_lin)
                _fb_fwd_step(alpha, new, row, haps, hf, f, em_lin, step_rho[pos])
                r_off = pos - seg_start
                for z in range(pairs):
                    seg_alpha[r_off, z] = alpha[z]
        for pos in range(seg_end, seg_start - 1, -1):
            r_off = pos - seg_start
            tot_p = 0.0
            best1 = -1.0
            best2 = -1.0
            best3 = -1.0
            arg1 = np.int16(0)
            arg2 = np.int16(-1)
            z = 0
            for a in range(founders):
                for b in range(a, founders):
                    pv = (1.0 if a == b else 2.0) * seg_alpha[r_off, z] * beta[z]
                    tot_p += pv
                    if pv > best1:
                        best3 = best2
                        best2 = best1
                        arg2 = arg1
                        best1 = pv
                        arg1 = np.int16(z)
                    elif pv > best2:
                        best3 = best2
                        best2 = pv
                        arg2 = np.int16(z)
                    elif pv > best3:
                        best3 = pv
                    z += 1
            if tot_p > 1e-300:
                inv_p = 1.0 / tot_p
                q1 = best1 * inv_p
                q2 = best2 * inv_p if arg2 >= 0 and best2 > 0.0 else 0.0
                q3 = best3 * inv_p if best3 > 0.0 else 0.0
                # Smooth tie-safe taper against the 3rd-best state (D05-18):
                # exact ties at the top-2 cutoff (|q_i - q3| <= 1e-11, absorbing forward/backward float64 ULP drift)
                # drop cleanly to 0 with exact mirror/swap/permutation symmetry, while real gaps >= 1e-5 keep
                # exact forward-backward marginals with C^1 continuity across [1e-11, 1e-5].
                w1 = 1.0
                w2 = 1.0
                if best3 >= 0.0:
                    g13 = q1 - q3
                    if g13 <= 1e-11:
                        w1 = 0.0
                    elif g13 < 1e-5:
                        u1 = (g13 - 1e-11) / (1e-5 - 1e-11)
                        w1 = u1 * u1 * (3.0 - 2.0 * u1)
                    g23 = q2 - q3
                    if g23 <= 1e-11:
                        w2 = 0.0
                    elif g23 < 1e-5:
                        u2 = (g23 - 1e-11) / (1e-5 - 1e-11)
                        w2 = u2 * u2 * (3.0 - 2.0 * u2)
                if w1 > 0.0:
                    out_top1[pos] = arg1
                    out_p1[pos] = np.float32(w1 * q1)
                else:
                    out_top1[pos] = np.int16(-1)
                    out_p1[pos] = np.float32(0.0)
                if arg2 >= 0 and q2 > 0.0 and w2 > 0.0:
                    out_top2[pos] = arg2
                    out_p2[pos] = np.float32(w2 * q2)
                else:
                    out_top2[pos] = np.int16(-1)
                    out_p2[pos] = np.float32(0.0)
            else:
                out_top1[pos] = np.int16(-1)
                out_p1[pos] = np.float32(0.0)
                out_top2[pos] = np.int16(-1)
                out_p2[pos] = np.float32(0.0)
            if pos > 0:
                f = np.int64(active[pos])
                _load_site_em(evidence, s, columns, use_columns, partial, use_partial, f, e)
                _exp_site_em(e, em_lin)
                _fb_bwd_step(beta, new, row, haps, hf, f, em_lin, step_rho[pos])
