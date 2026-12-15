"""Score each bin's reads conditional on the component prefix under a fixed pair."""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from ...core.kernels import bounded_team, kernel, sigs
from ..painting.api import apply_bin, configuration_weights
from ..shared.observation import misread_ordered
from .parameters import IMPOSSIBLE_LOG_WEIGHT

_NEG_E_THRESHOLD = -1e29
_NEG_E_F32 = np.float32(-1e30)
_ALLELE_FACTOR_ROWS = 17


@kernel(overloads="f32[4]|f64[4], f32[5], f64[3], f64[2], i64[1]*4", cache=True, parallel=True, nogil=True)
def _predict_pairs(emissions, matrices, log_scale, initial, perm, active, first, second):
    pairs, bins, classes = len(first), emissions.shape[-1], initial.shape[1]
    is_f32 = emissions.itemsize == 4
    # Each sample and pair owns its law. The bins for that law are sequential.
    for item in prange(len(active) * pairs):
        sample, pair = active[item // pairs], np.int64(item % pairs)
        x, y = first[pair], second[pair]
        incoming = initial[sample].copy()
        moved = np.empty(classes)
        work = np.empty((4, classes))
        for b in range(bins):
            # Swapping the homologues permutes both the incoming law and the action.
            # Their conjugate action has the same mass, so score the canonical order once.
            apply_bin(matrices, sample, pair, b, False, perm, incoming, moved, work, False)
            mass = moved.sum()
            score = IMPOSSIBLE_LOG_WEIGHT
            if mass > 0.0:
                # The chain scale contains the D5P correction, including the matrix's gauge.
                base_e = float(emissions[sample, x, y, b])
                if is_f32 and base_e <= _NEG_E_THRESHOLD and not math.isinf(base_e):
                    base_e = IMPOSSIBLE_LOG_WEIGHT
                candidate = base_e + (log_scale[sample, pair, b] + math.log(mass))
                score = IMPOSSIBLE_LOG_WEIGHT if candidate <= IMPOSSIBLE_LOG_WEIGHT else candidate
                incoming[:] = moved / mass
            # As in D5P, keep the incoming law if the action has no mass to normalize.
            if is_f32:
                out_val = _NEG_E_F32 if (score <= _NEG_E_THRESHOLD and not math.isinf(score)) else np.float32(score)
                emissions[sample, x, y, b] = out_val
                emissions[sample, y, x, b] = out_val
            else:
                emissions[sample, x, y, b] = score
                emissions[sample, y, x, b] = score


def project_read_state(emissions, matrices, log_scale, initial, perm, bypass):
    """Add painting's fixed-pair forward predictive increments to phase emissions in place."""
    if initial.shape[1] <= 1 or not emissions.shape[-1]:
        return
    active = np.flatnonzero(~bypass)
    if len(active):
        first, second = np.triu_indices(emissions.shape[1])
        with bounded_team(len(active) * len(first)):
            _predict_pairs(emissions, matrices, log_scale, initial, perm, active, first, second)


def apply_read_matrices(emissions, read, bypass):
    """Consume the confidence-strength bin action and its log scale through the chain contract."""
    project_read_state(emissions, *read.chain_inputs(), bypass)


@kernel(
    overloads=sigs(
        "f32[4]|f64[4], i64[1]*4, i64[2], f64[2], f64[1], f64[4], f64[3], f64[4], f64[3]*2,"
        " f64[2], b[2], f64[3], f64[2], f64*2, f64[2], f64[1], b[1], f64[2], f64[1]*2, b, b[1]"
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _coherent_project_fast(
    emissions, starts, stops, first, second, codes, alt_T, fill_arr,
    transition_own, law_own, kappa_own, r_ref, r_alt, loss_site, seen, gl, cohort,
    epsilon, allele_misread, survival, foreign_depth, bypass, weight, pi_d, miss,
    foreign_het_shift, fallback,
):
    """Site-major matrix-free coherent foreign read-state projection into phase emissions (A29-P03).

    When ``epsilon > 0``, at least one bin of sample ``s`` has ``weight[s, b] != 1.0`` (matching
    ``_compile_coherent_bins``'s ``any_temper1`` D5P gate, ADV-FINAL F1), and every seen site has
    ``cohort[s, t] > 0``, the tempered bin-matrix factor in D5P's ``scales[s, p, b] + log(mass)`` cancels
    algebraically to ``weight[s, b] * ll_untemp`` across every bin (including ``w == 1.0`` bins) because
    ``law_w1 == incoming`` at every bin and every reachable site ratio is strictly positive. Samples not
    satisfying those preconditions are flagged in ``fallback[s]`` without mutating ``emissions[s]`` for
    exact 1 x W vector replay.
    """
    samples = emissions.shape[0]
    pairs = len(first)
    n_bins = len(starts)
    if samples == 0 or pairs == 0 or n_bins == 0:
        return
    C = law_own.shape[2]
    minor = (C - 3) // 2
    D = len(pi_d)
    named = D - 1
    L = seen.shape[1]
    entry_t = max(0, int(starts[0]) - 1)
    is_f32 = emissions.itemsize == 4
    use_codes = codes.size > 0
    n_rows = _ALLELE_FACTOR_ROWS if use_codes else pairs

    shift_h2 = np.arange(C, dtype=np.int64)
    shift_h1 = np.arange(C, dtype=np.int64)
    if C >= 3:
        for j in range(minor):
            shift_h2[1 + j] = 1 + j + 1
            shift_h1[minor + 2 + j] = minor + 2 + j + 1
        shift_h2[1 + minor] = 0
        shift_h1[2 * minor + 2] = 0

    om_e = 1.0 - epsilon
    om_2m = 1.0 - 2.0 * allele_misread
    rep_pair = np.empty(pairs, dtype=np.bool_)
    for p in range(pairs):
        rep_pair[p] = (first[p] == second[p]) and (first[p] < named)

    for s in prange(samples):
        if bypass[s]:
            fallback[s] = False
            continue
        # Pre-check exact cancellation preconditions before touching emissions[s].
        need_fb = epsilon <= 0.0
        if not need_fb:
            any_temper = False
            for b in range(n_bins):
                if weight[s, b] != 1.0:
                    any_temper = True
                    break
            if not any_temper:
                need_fb = True
        if not need_fb:
            for t in range(L):
                if seen[s, t] and cohort[s, t] <= 0.0:
                    need_fb = True
                    break
        if need_fb:
            fallback[s] = True
            continue
        fallback[s] = False

        m = foreign_depth[s]
        p0 = math.exp(-m)
        p1 = -math.expm1(-m)
        has_for = m > 0.0

        a_own = np.empty((pairs, C), dtype=np.float64)
        q_own = np.empty((pairs, C), dtype=np.float64)
        a_for = np.empty((pairs, D), dtype=np.float64)
        for p in range(pairs):
            for c in range(C):
                a_own[p, c] = p0 * law_own[entry_t, s, c]
                q_own[p, c] = law_own[entry_t, s, c]
            for d in range(D):
                a_for[p, d] = p1 * pi_d[d]

        T_loc = np.empty((C, C), dtype=np.float64)
        law_loc = np.empty(C, dtype=np.float64)
        k1_0 = np.empty(C, dtype=np.float64)
        k1_1 = np.empty(C, dtype=np.float64)
        k2_0 = np.empty(C, dtype=np.float64)
        k2_1 = np.empty(C, dtype=np.float64)
        own_tr = np.empty(C, dtype=np.float64)
        new_own = np.empty(C, dtype=np.float64)
        new_q = np.empty(C, dtype=np.float64)

        rc_tab = np.empty((n_rows, C), dtype=np.float64)
        cbg_tab = np.empty(n_rows, dtype=np.float64)
        hr_hom_tab = np.empty(n_rows, dtype=np.float64)
        ha_hom_tab = np.empty(n_rows, dtype=np.float64)
        hr_c_tab = np.empty((n_rows, C), dtype=np.float64)
        ha_c_tab = np.empty((n_rows, C), dtype=np.float64)
        het_nz_tab = np.empty(n_rows, dtype=np.bool_)
        rref_tab = np.empty(n_rows, dtype=np.float64)
        ralt_tab = np.empty(n_rows, dtype=np.float64)
        valid_tab = np.empty(n_rows, dtype=np.bool_)
        used_tab = np.empty(n_rows, dtype=np.bool_)
        ptab = np.empty(pairs, dtype=np.int64)
        ll_bin = np.empty(pairs, dtype=np.float64)
        ml_ll = np.empty(n_rows, dtype=np.float64)
        ml_own = np.empty((n_rows, C), dtype=np.float64)
        ml_q = np.empty((n_rows, C), dtype=np.float64)
        ml_for = np.empty((n_rows, D), dtype=np.float64)

        for b in range(n_bins):
            b0 = int(starts[b])
            b1 = int(stops[b])
            for p in range(pairs):
                ll_bin[p] = 0.0
            for t in range(b0, b1):
                phi = survival[s, t]
                qv = math.exp(-m * (1.0 - phi))
                p01v = -math.expm1(-m * (1.0 - phi))
                lv = p0 * (p01v / p1) if has_for else 1.0 - phi
                if has_for:
                    ps = -math.expm1(-m * phi) / p1
                    pf = (1.0 - lv) - ps
                    if pf < 0.0:
                        pf = 0.0
                else:
                    ps = 0.0
                    pf = 1.0 - lv

                for i in range(C):
                    law_loc[i] = law_own[t, s, i]
                    for j in range(C):
                        T_loc[i, j] = transition_own[t, s, i, j]

                memoryless = phi == 0.0
                if memoryless:
                    for i in range(C):
                        for j in range(C):
                            if T_loc[i, j] != law_loc[j]:
                                memoryless = False
                                break
                        if not memoryless:
                            break

                if not seen[s, t]:
                    if memoryless:
                        for p in range(pairs):
                            for c in range(C):
                                a_own[p, c] = p0 * law_loc[c]
                                q_own[p, c] = law_loc[c]
                            for d in range(D):
                                a_for[p, d] = p1 * pi_d[d]
                    else:
                        for p in range(pairs):
                            sum_own = 0.0
                            for i in range(C):
                                sum_own += a_own[p, i]
                            sum_for = 0.0
                            for d in range(D):
                                sum_for += a_for[p, d]
                            for j in range(C):
                                acc = 0.0
                                for i in range(C):
                                    acc += a_own[p, i] * T_loc[i, j]
                                own_tr[j] = acc
                                new_own[j] = qv * acc + lv * sum_for * law_loc[j]
                            if has_for and foreign_het_shift:
                                stay_f = (1.0 - lv) * sum_for
                                tot_f = p01v * sum_own + stay_f
                                if tot_f > 0.0:
                                    inv_tf = 1.0 / tot_f
                                    for j in range(C):
                                        acc_q = 0.0
                                        for i in range(C):
                                            acc_q += q_own[p, i] * T_loc[i, j]
                                        new_q[j] = (p01v * own_tr[j] + stay_f * acc_q) * inv_tf
                                else:
                                    for j in range(C):
                                        new_q[j] = law_loc[j]
                                for j in range(C):
                                    q_own[p, j] = new_q[j]
                            for j in range(C):
                                a_own[p, j] = new_own[j]
                            fresh_mass = p01v * sum_own + pf * sum_for
                            for d in range(D):
                                a_for[p, d] = ps * a_for[p, d] + fresh_mass * pi_d[d]
                    continue

                g0 = gl[s, t, 0]
                g1 = gl[s, t, 1]
                g2 = gl[s, t, 2]
                bg = cohort[s, t]
                e_bg = epsilon * bg
                het_w = 0.0
                survivor = np.int64(0)
                if has_for and foreign_het_shift:
                    ms = miss[t]
                    if ms != 0.0 and g1 > 0.0:
                        if ms > 0.0:
                            survivor = np.int64(0)
                            het_w = min(1.0, ms * g0 / g1)
                        else:
                            survivor = np.int64(3)
                            het_w = min(1.0, (-ms) * g2 / g1)
                    ls = loss_site[s, t]
                    om_ls = 1.0 - ls
                    for c in range(C):
                        s1 = shift_h1[c]
                        s2 = shift_h2[c]
                        if het_w != 0.0:
                            ks_c = het_w * kappa_own[s, t, survivor, c]
                            ks_s1 = het_w * kappa_own[s, t, survivor, s1]
                            ks_s2 = het_w * kappa_own[s, t, survivor, s2]
                            k1c = max(0.0, kappa_own[s, t, 1, c] - ks_c)
                            k2c = max(0.0, kappa_own[s, t, 2, c] - ks_c)
                            k1_0[c] = ls * k1c + om_ls * max(0.0, kappa_own[s, t, 1, s1] - ks_s1)
                            k1_1[c] = ls * k1c + om_ls * max(0.0, kappa_own[s, t, 1, s2] - ks_s2)
                            k2_0[c] = ls * k2c + om_ls * max(0.0, kappa_own[s, t, 2, s2] - ks_s2)
                            k2_1[c] = ls * k2c + om_ls * max(0.0, kappa_own[s, t, 2, s1] - ks_s1)
                        else:
                            k1_0[c] = ls * kappa_own[s, t, 1, c] + om_ls * kappa_own[s, t, 1, s1]
                            k1_1[c] = ls * kappa_own[s, t, 1, c] + om_ls * kappa_own[s, t, 1, s2]
                            k2_0[c] = ls * kappa_own[s, t, 2, c] + om_ls * kappa_own[s, t, 2, s2]
                            k2_1[c] = ls * kappa_own[s, t, 2, c] + om_ls * kappa_own[s, t, 2, s1]

                if use_codes:
                    for r in range(n_rows):
                        used_tab[r] = False
                    for p in range(pairs):
                        c0_a = codes[t, first[p]]
                        r = (
                            (_ALLELE_FACTOR_ROWS - 1)
                            if (rep_pair[p] and c0_a == 2)
                            else (4 * c0_a + codes[t, second[p]])
                        )
                        ptab[p] = r
                        used_tab[r] = True
                else:
                    for p in range(pairs):
                        ptab[p] = p
                        used_tab[p] = True

                fill_t = fill_arr[t]
                bg_alt_t = alt_T[t, named]
                for r in range(n_rows):
                    if not used_tab[r]:
                        continue
                    if use_codes:
                        if r == _ALLELE_FACTOR_ROWS - 1:
                            pa = qa = fill_t
                            same = True
                        else:
                            cx = r // 4
                            cy = r % 4
                            pa = float(cx) if cx < 2 else (fill_t if cx == 2 else bg_alt_t)
                            qa = float(cy) if cy < 2 else (fill_t if cy == 2 else bg_alt_t)
                            same = False
                    else:
                        pa = alt_T[t, first[r]]
                        qa = alt_T[t, second[r]]
                        same = rep_pair[r]
                    w00, w01, w10, w11 = configuration_weights(pa, qa, same)
                    w00, w01, w10, w11 = misread_ordered(w00, w01, w10, w11, allele_misread)
                    mixed = om_e * (w00 * g0 + (w01 + w10) * g1 + w11 * g2) + e_bg
                    if mixed <= 0.0:
                        valid_tab[r] = False
                        continue
                    valid_tab[r] = True
                    inv_mix = 1.0 / mixed
                    cbg_tab[r] = e_bg * inv_mix
                    w00g0 = w00 * g0
                    w11g2 = w11 * g2
                    for c in range(C):
                        num = (
                            w00g0 * kappa_own[s, t, 0, c]
                            + (w01 * kappa_own[s, t, 1, c] + w10 * kappa_own[s, t, 2, c]) * g1
                            + w11g2 * kappa_own[s, t, 3, c]
                        )
                        rc_tab[r, c] = (om_e * num + e_bg) * inv_mix
                    if has_for:
                        if foreign_het_shift:
                            hom_r = om_e * (w00g0 * r_ref[s, t, 0] + w11g2 * r_ref[s, t, 3]) * inv_mix
                            hom_a = om_e * (w00g0 * r_alt[s, t, 0] + w11g2 * r_alt[s, t, 3]) * inv_mix
                            if het_w != 0.0:
                                het_miss_w = het_w * om_e * (w01 + w10) * g1 * inv_mix
                                hom_r += het_miss_w * r_ref[s, t, survivor]
                                hom_a += het_miss_w * r_alt[s, t, survivor]
                            hr_hom_tab[r] = hom_r
                            ha_hom_tab[r] = hom_a
                            has_het = (w01 != 0.0 or w10 != 0.0) and (g1 != 0.0)
                            het_nz_tab[r] = has_het
                            if has_het:
                                g1_s = om_e * g1 * inv_mix
                                for c in range(C):
                                    hr_c_tab[r, c] = (w01 * k1_0[c] + w10 * k2_0[c]) * g1_s
                                    ha_c_tab[r, c] = (w01 * k1_1[c] + w10 * k2_1[c]) * g1_s
                        else:
                            num_ref = (
                                w00g0 * r_ref[s, t, 0]
                                + (w01 * r_ref[s, t, 1] + w10 * r_ref[s, t, 2]) * g1
                                + w11g2 * r_ref[s, t, 3]
                            )
                            num_alt = (
                                w00g0 * r_alt[s, t, 0]
                                + (w01 * r_alt[s, t, 1] + w10 * r_alt[s, t, 2]) * g1
                                + w11g2 * r_alt[s, t, 3]
                            )
                            rref_tab[r] = (om_e * num_ref + e_bg) * inv_mix
                            ralt_tab[r] = (om_e * num_alt + e_bg) * inv_mix

                if memoryless:
                    for r in range(n_rows):
                        if not used_tab[r]:
                            continue
                        if not valid_tab[r]:
                            ml_ll[r] = 0.0
                            for c in range(C):
                                ml_own[r, c] = p0 * law_loc[c]
                                ml_q[r, c] = law_loc[c]
                            for d in range(D):
                                ml_for[r, d] = p1 * pi_d[d]
                            continue
                        tot = 0.0
                        for c in range(C):
                            v = p0 * law_loc[c] * rc_tab[r, c]
                            ml_own[r, c] = v
                            tot += v
                        if has_for and foreign_het_shift:
                            hom_r = hr_hom_tab[r]
                            hom_a = ha_hom_tab[r]
                            cbg = cbg_tab[r]
                            if het_nz_tab[r]:
                                hr_b = 0.0
                                ha_b = 0.0
                                for c in range(C):
                                    hr_b += law_loc[c] * hr_c_tab[r, c]
                                    ha_b += law_loc[c] * ha_c_tab[r, c]
                                c0_f = hom_r + (1.0 - allele_misread) * hr_b + allele_misread * ha_b + cbg
                                c1_f = (hom_a - hom_r) + om_2m * (ha_b - hr_b)
                                ad_bar = 0.0
                                for d in range(D):
                                    ad = alt_T[t, d]
                                    pid = pi_d[d]
                                    ad_bar += pid * ad
                                    v = p1 * pid * (c0_f + c1_f * ad)
                                    ml_for[r, d] = v
                                    tot += v
                                ad_obs_bar = allele_misread + om_2m * ad_bar
                                hom_bar = (1.0 - ad_bar) * hom_r + ad_bar * hom_a
                                q_tot = 0.0
                                for c in range(C):
                                    qv2 = law_loc[c] * (
                                        hom_bar
                                        + (1.0 - ad_obs_bar) * hr_c_tab[r, c]
                                        + ad_obs_bar * ha_c_tab[r, c]
                                        + cbg
                                    )
                                    ml_q[r, c] = qv2
                                    q_tot += qv2
                                if q_tot > 0.0:
                                    inv_q = 1.0 / q_tot
                                    for c in range(C):
                                        ml_q[r, c] *= inv_q
                                else:
                                    for c in range(C):
                                        ml_q[r, c] = law_loc[c]
                            else:
                                c0_f = hom_r + cbg
                                c1_f = hom_a - hom_r
                                for d in range(D):
                                    v = p1 * pi_d[d] * (c0_f + c1_f * alt_T[t, d])
                                    ml_for[r, d] = v
                                    tot += v
                                for c in range(C):
                                    ml_q[r, c] = law_loc[c]
                        elif has_for:
                            R_ref = rref_tab[r]
                            R_alt = ralt_tab[r]
                            for d in range(D):
                                ad = alt_T[t, d]
                                v = p1 * pi_d[d] * (ad * R_alt + (1.0 - ad) * R_ref)
                                ml_for[r, d] = v
                                tot += v
                            for c in range(C):
                                ml_q[r, c] = law_loc[c]
                        else:
                            for d in range(D):
                                ml_for[r, d] = 0.0
                            for c in range(C):
                                ml_q[r, c] = law_loc[c]
                        if tot > 0.0:
                            ml_ll[r] = math.log(tot)
                            inv_t = 1.0 / tot
                            for c in range(C):
                                ml_own[r, c] *= inv_t
                            for d in range(D):
                                ml_for[r, d] *= inv_t
                        else:
                            ml_ll[r] = 0.0
                    need_store = (t + 1 >= b1) or (survival[s, t + 1] > 0.0)
                    if not need_store:
                        for i in range(C):
                            for j in range(C):
                                if transition_own[t + 1, s, i, j] != law_own[t + 1, s, j]:
                                    need_store = True
                                    break
                            if need_store:
                                break
                    if need_store:
                        for p in range(pairs):
                            r = ptab[p]
                            ll_bin[p] += ml_ll[r]
                            for c in range(C):
                                a_own[p, c] = ml_own[r, c]
                                q_own[p, c] = ml_q[r, c]
                            for d in range(D):
                                a_for[p, d] = ml_for[r, d]
                    else:
                        for p in range(pairs):
                            ll_bin[p] += ml_ll[ptab[p]]
                    continue

                for p in range(pairs):
                    sum_own = 0.0
                    for i in range(C):
                        sum_own += a_own[p, i]
                    sum_for = 0.0
                    for d in range(D):
                        sum_for += a_for[p, d]
                    for j in range(C):
                        acc = 0.0
                        for i in range(C):
                            acc += a_own[p, i] * T_loc[i, j]
                        own_tr[j] = acc
                        new_own[j] = qv * acc + lv * sum_for * law_loc[j]
                    if has_for and foreign_het_shift:
                        stay_f = (1.0 - lv) * sum_for
                        tot_f = p01v * sum_own + stay_f
                        if tot_f > 0.0:
                            inv_tf = 1.0 / tot_f
                            for j in range(C):
                                acc_q = 0.0
                                for i in range(C):
                                    acc_q += q_own[p, i] * T_loc[i, j]
                                new_q[j] = (p01v * own_tr[j] + stay_f * acc_q) * inv_tf
                        else:
                            for j in range(C):
                                new_q[j] = law_loc[j]
                        for j in range(C):
                            q_own[p, j] = new_q[j]
                    fresh_mass = p01v * sum_own + pf * sum_for
                    prior_for_tot = 0.0
                    for d in range(D):
                        val = ps * a_for[p, d] + fresh_mass * pi_d[d]
                        a_for[p, d] = val
                        prior_for_tot += val
                    r = ptab[p]
                    if not valid_tab[r]:
                        for j in range(C):
                            a_own[p, j] = new_own[j]
                        continue
                    tot = 0.0
                    for c in range(C):
                        v = new_own[c] * rc_tab[r, c]
                        a_own[p, c] = v
                        tot += v
                    if has_for and foreign_het_shift and prior_for_tot > 0.0:
                        hom_r = hr_hom_tab[r]
                        hom_a = ha_hom_tab[r]
                        cbg = cbg_tab[r]
                        if het_nz_tab[r]:
                            hr_b = 0.0
                            ha_b = 0.0
                            for c in range(C):
                                hr_b += q_own[p, c] * hr_c_tab[r, c]
                                ha_b += q_own[p, c] * ha_c_tab[r, c]
                            c0_f = hom_r + (1.0 - allele_misread) * hr_b + allele_misread * ha_b + cbg
                            c1_f = (hom_a - hom_r) + om_2m * (ha_b - hr_b)
                            ad_bar = 0.0
                            inv_pft = 1.0 / prior_for_tot
                            for d in range(D):
                                ad = alt_T[t, d]
                                af = a_for[p, d]
                                ad_bar += (af * inv_pft) * ad
                                val = af * (c0_f + c1_f * ad)
                                a_for[p, d] = val
                                tot += val
                            ad_obs_bar = allele_misread + om_2m * ad_bar
                            hom_bar = (1.0 - ad_bar) * hom_r + ad_bar * hom_a
                            q_tot = 0.0
                            for c in range(C):
                                qv2 = q_own[p, c] * (
                                    hom_bar
                                    + (1.0 - ad_obs_bar) * hr_c_tab[r, c]
                                    + ad_obs_bar * ha_c_tab[r, c]
                                    + cbg
                                )
                                q_own[p, c] = qv2
                                q_tot += qv2
                            if q_tot > 0.0:
                                inv_q = 1.0 / q_tot
                                for c in range(C):
                                    q_own[p, c] *= inv_q
                            else:
                                for c in range(C):
                                    q_own[p, c] = law_loc[c]
                        else:
                            # Homozygous pair (w01 == w10 == 0 or g1 == 0): het terms vanish and the uniform
                            # scalar factor (hom_bar + cbg > 0) cancels upon normalizing q_own.
                            c0_f = hom_r + cbg
                            c1_f = hom_a - hom_r
                            for d in range(D):
                                val = a_for[p, d] * (c0_f + c1_f * alt_T[t, d])
                                a_for[p, d] = val
                                tot += val
                    elif has_for:
                        R_ref = rref_tab[r]
                        R_alt = ralt_tab[r]
                        for d in range(D):
                            ad = alt_T[t, d]
                            val = a_for[p, d] * (ad * R_alt + (1.0 - ad) * R_ref)
                            a_for[p, d] = val
                            tot += val
                    if tot > 0.0:
                        ll_bin[p] += math.log(tot)
                        inv_t = 1.0 / tot
                        for c in range(C):
                            a_own[p, c] *= inv_t
                        for d in range(D):
                            a_for[p, d] *= inv_t

            w_val = weight[s, b]
            for p in range(pairs):
                x = first[p]
                y = second[p]
                base_e = float(emissions[s, x, y, b])
                if is_f32 and base_e <= _NEG_E_THRESHOLD and not math.isinf(base_e):
                    base_e = IMPOSSIBLE_LOG_WEIGHT
                cand = base_e + w_val * ll_bin[p]
                score = IMPOSSIBLE_LOG_WEIGHT if cand <= IMPOSSIBLE_LOG_WEIGHT else cand
                if is_f32:
                    out_val = _NEG_E_F32 if (score <= _NEG_E_THRESHOLD and not math.isinf(score)) else np.float32(score)
                    emissions[s, x, y, b] = out_val
                    emissions[s, y, x, b] = out_val
                else:
                    emissions[s, x, y, b] = score
                    emissions[s, y, x, b] = score


@kernel(
    overloads=sigs(
        "f32[4]|f64[4], i64[1]*5, f64[2], f64[4], f64[3], f64[4]*2, f64[3]*2,"
        " f64[2], b[2], f64[3], f64[2], f64*2, f64[2], f64[1], f64[2]*2, f64[1]*2, b"
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _coherent_project_exact_vec(
    emissions, active, starts, stops, first, second, alt_T, transition_own, law_own, chain_trans,
    kappa_own, r_ref, r_alt, loss_site, seen, gl, cohort, epsilon, allele_misread,
    survival, foreign_depth, initial, weight, pi_d, miss, foreign_het_shift,
):
    """Exact 1 x W vector-forward coherent foreign projection for fallback samples (w == 1 or zero-ratio edge)."""
    n_act = len(active)
    pairs = len(first)
    n_bins = len(starts)
    if n_act == 0 or pairs == 0 or n_bins == 0:
        return
    W = initial.shape[1]
    C = W - 1
    minor = (C - 3) // 2
    D = len(pi_d)
    named = D - 1
    entry_t = max(0, int(starts[0]) - 1)
    is_f32 = emissions.itemsize == 4

    shift_h2 = np.arange(C, dtype=np.int64)
    shift_h1 = np.arange(C, dtype=np.int64)
    if C >= 3:
        for j in range(minor):
            shift_h2[1 + j] = 1 + j + 1
            shift_h1[minor + 2 + j] = minor + 2 + j + 1
        shift_h2[1 + minor] = 0
        shift_h1[2 * minor + 2] = 0

    max_blen = 1
    for b_idx in range(n_bins):
        bl = int(stops[b_idx] - starts[b_idx])
        if bl > max_blen:
            max_blen = bl

    om_e = 1.0 - epsilon
    om_2m = 1.0 - 2.0 * allele_misread

    for task in prange(n_act * pairs):
        loc_i = np.int64(task // pairs)
        s = active[loc_i]
        p = np.int64(task % pairs)

        x = first[p]
        y = second[p]
        same = (x == y) and (x < named)
        m = foreign_depth[loc_i]
        p0 = math.exp(-m)
        p1 = -math.expm1(-m)
        has_for = m > 0.0

        a_own = np.empty(C, dtype=np.float64)
        new_own = np.empty(C, dtype=np.float64)
        own_tr = np.empty(C, dtype=np.float64)
        q_own = np.empty(C, dtype=np.float64)
        new_q_own = np.empty(C, dtype=np.float64)
        het_ref_c = np.empty(C, dtype=np.float64)
        het_alt_c = np.empty(C, dtype=np.float64)
        a_for = np.empty(D, dtype=np.float64)
        bin_R = np.empty((max_blen, W), dtype=np.float64)
        inc_v = np.empty(W, dtype=np.float64)
        law_v = np.empty(W, dtype=np.float64)
        cur_v = np.empty(W, dtype=np.float64)
        nxt_v = np.empty(W, dtype=np.float64)

        for c in range(C):
            a_own[c] = p0 * law_own[entry_t, loc_i, c]
            q_own[c] = law_own[entry_t, loc_i, c]
        for d in range(D):
            a_for[d] = p1 * pi_d[d]
        for c in range(W):
            inc_v[c] = initial[loc_i, c]
            law_v[c] = initial[loc_i, c]
        any_temper = False
        for b_i in range(n_bins):
            if weight[loc_i, b_i] != 1.0:
                any_temper = True
                break
        diverged = False

        for b in range(n_bins):
            b0 = int(starts[b])
            b1 = int(stops[b])
            blen = b1 - b0
            ll_untemp = 0.0

            for offset in range(blen):
                t = b0 + offset
                phi = survival[loc_i, t]
                qv = math.exp(-m * (1.0 - phi))
                p01v = -math.expm1(-m * (1.0 - phi))
                lv = p0 * (p01v / p1) if has_for else 1.0 - phi
                if has_for:
                    ps = -math.expm1(-m * phi) / p1
                    pf = (1.0 - lv) - ps
                    if pf < 0.0:
                        pf = 0.0
                else:
                    ps = 0.0
                    pf = 1.0 - lv

                sum_own = 0.0
                for i in range(C):
                    sum_own += a_own[i]
                sum_for = 0.0
                for d in range(D):
                    sum_for += a_for[d]

                for j in range(C):
                    acc = 0.0
                    for i in range(C):
                        acc += a_own[i] * transition_own[t, loc_i, i, j]
                    own_tr[j] = acc
                    new_own[j] = qv * acc + lv * sum_for * law_own[t, loc_i, j]

                if has_for and foreign_het_shift:
                    stay_f = (1.0 - lv) * sum_for
                    tot_f = p01v * sum_own + stay_f
                    if tot_f > 0.0:
                        inv_tf = 1.0 / tot_f
                        for j in range(C):
                            acc_q = 0.0
                            for i in range(C):
                                acc_q += q_own[i] * transition_own[t, loc_i, i, j]
                            new_q_own[j] = (p01v * own_tr[j] + stay_f * acc_q) * inv_tf
                    else:
                        for j in range(C):
                            new_q_own[j] = law_own[t, loc_i, j]
                    for j in range(C):
                        q_own[j] = new_q_own[j]
                for j in range(C):
                    a_own[j] = new_own[j]

                fresh_mass = p01v * sum_own + pf * sum_for
                prior_for_tot = 0.0
                for d in range(D):
                    val = ps * a_for[d] + fresh_mass * pi_d[d]
                    a_for[d] = val
                    prior_for_tot += val

                if not seen[loc_i, t]:
                    for c in range(W):
                        bin_R[offset, c] = 1.0
                    continue

                g0 = gl[loc_i, t, 0]
                g1 = gl[loc_i, t, 1]
                g2 = gl[loc_i, t, 2]
                bg = cohort[loc_i, t]
                w00, w01, w10, w11 = configuration_weights(alt_T[t, x], alt_T[t, y], bool(same))
                w00, w01, w10, w11 = misread_ordered(w00, w01, w10, w11, allele_misread)
                mixed = om_e * (w00 * g0 + (w01 + w10) * g1 + w11 * g2) + epsilon * bg
                if mixed <= 0.0:
                    for c in range(C):
                        bin_R[offset, c] = 1.0
                    bin_R[offset, C] = 1.0 if has_for else 0.0
                    continue

                inv_mix = 1.0 / mixed
                e_bg = epsilon * bg
                for c in range(C):
                    num = (
                        w00 * g0 * kappa_own[loc_i, t, 0, c]
                        + (w01 * kappa_own[loc_i, t, 1, c] + w10 * kappa_own[loc_i, t, 2, c]) * g1
                        + w11 * g2 * kappa_own[loc_i, t, 3, c]
                    )
                    rc = (om_e * num + e_bg) * inv_mix
                    bin_R[offset, c] = rc
                    a_own[c] *= rc

                if not has_for:
                    bin_R[offset, C] = 0.0
                elif foreign_het_shift and prior_for_tot > 0.0:
                    c_bg = e_bg * inv_mix
                    hom_ref = om_e * (w00 * g0 * r_ref[loc_i, t, 0] + w11 * g2 * r_ref[loc_i, t, 3]) * inv_mix
                    hom_alt = om_e * (w00 * g0 * r_alt[loc_i, t, 0] + w11 * g2 * r_alt[loc_i, t, 3]) * inv_mix
                    ms = miss[t]
                    het_w = 0.0
                    survivor = np.int64(0)
                    if ms != 0.0 and g1 > 0.0:
                        if ms > 0.0:
                            survivor = np.int64(0)
                            het_w = min(1.0, ms * g0 / g1)
                        else:
                            survivor = np.int64(3)
                            het_w = min(1.0, (-ms) * g2 / g1)
                        het_miss_w = het_w * om_e * (w01 + w10) * g1 * inv_mix
                        hom_ref += het_miss_w * r_ref[loc_i, t, survivor]
                        hom_alt += het_miss_w * r_alt[loc_i, t, survivor]
                    ls = loss_site[loc_i, t]
                    om_ls = 1.0 - ls
                    g1_s = om_e * g1 * inv_mix
                    het_ref_bar = 0.0
                    het_alt_bar = 0.0
                    for c in range(C):
                        s1 = shift_h1[c]
                        s2 = shift_h2[c]
                        if het_w != 0.0:
                            ks_c = het_w * kappa_own[loc_i, t, survivor, c]
                            ks_s1 = het_w * kappa_own[loc_i, t, survivor, s1]
                            ks_s2 = het_w * kappa_own[loc_i, t, survivor, s2]
                            k1c = max(0.0, kappa_own[loc_i, t, 1, c] - ks_c)
                            k2c = max(0.0, kappa_own[loc_i, t, 2, c] - ks_c)
                            k1_0 = ls * k1c + om_ls * max(0.0, kappa_own[loc_i, t, 1, s1] - ks_s1)
                            k1_1 = ls * k1c + om_ls * max(0.0, kappa_own[loc_i, t, 1, s2] - ks_s2)
                            k2_0 = ls * k2c + om_ls * max(0.0, kappa_own[loc_i, t, 2, s2] - ks_s2)
                            k2_1 = ls * k2c + om_ls * max(0.0, kappa_own[loc_i, t, 2, s1] - ks_s1)
                        else:
                            k1_0 = ls * kappa_own[loc_i, t, 1, c] + om_ls * kappa_own[loc_i, t, 1, s1]
                            k1_1 = ls * kappa_own[loc_i, t, 1, c] + om_ls * kappa_own[loc_i, t, 1, s2]
                            k2_0 = ls * kappa_own[loc_i, t, 2, c] + om_ls * kappa_own[loc_i, t, 2, s2]
                            k2_1 = ls * kappa_own[loc_i, t, 2, c] + om_ls * kappa_own[loc_i, t, 2, s1]
                        hr = (w01 * k1_0 + w10 * k2_0) * g1_s
                        ha = (w01 * k1_1 + w10 * k2_1) * g1_s
                        het_ref_c[c] = hr
                        het_alt_c[c] = ha
                        het_ref_bar += q_own[c] * hr
                        het_alt_bar += q_own[c] * ha
                    c0_f = hom_ref + (1.0 - allele_misread) * het_ref_bar + allele_misread * het_alt_bar + c_bg
                    c1_f = (hom_alt - hom_ref) + om_2m * (het_alt_bar - het_ref_bar)
                    ad_bar = 0.0
                    inv_pft = 1.0 / prior_for_tot
                    post_for_tot = 0.0
                    for d in range(D):
                        ad = alt_T[t, d]
                        af = a_for[d]
                        ad_bar += (af * inv_pft) * ad
                        val = af * (c0_f + c1_f * ad)
                        a_for[d] = val
                        post_for_tot += val
                    bin_R[offset, C] = post_for_tot * inv_pft
                    ad_obs_bar = allele_misread + om_2m * ad_bar
                    hom_bar = (1.0 - ad_bar) * hom_ref + ad_bar * hom_alt
                    q_tot = 0.0
                    for c in range(C):
                        qv2 = q_own[c] * (
                            hom_bar + (1.0 - ad_obs_bar) * het_ref_c[c] + ad_obs_bar * het_alt_c[c] + c_bg
                        )
                        q_own[c] = qv2
                        q_tot += qv2
                    if q_tot > 0.0:
                        inv_q = 1.0 / q_tot
                        for c in range(C):
                            q_own[c] *= inv_q
                    else:
                        for c in range(C):
                            q_own[c] = law_own[t, loc_i, c]
                else:
                    num_ref = (
                        w00 * g0 * r_ref[loc_i, t, 0]
                        + (w01 * r_ref[loc_i, t, 1] + w10 * r_ref[loc_i, t, 2]) * g1
                        + w11 * g2 * r_ref[loc_i, t, 3]
                    )
                    num_alt = (
                        w00 * g0 * r_alt[loc_i, t, 0]
                        + (w01 * r_alt[loc_i, t, 1] + w10 * r_alt[loc_i, t, 2]) * g1
                        + w11 * g2 * r_alt[loc_i, t, 3]
                    )
                    R_ref = (om_e * num_ref + e_bg) * inv_mix
                    R_alt = (om_e * num_alt + e_bg) * inv_mix
                    if prior_for_tot > 0.0:
                        post_for_tot = 0.0
                        for d in range(D):
                            ad = alt_T[t, d]
                            val = a_for[d] * (ad * R_alt + (1.0 - ad) * R_ref)
                            a_for[d] = val
                            post_for_tot += val
                        bin_R[offset, C] = post_for_tot / prior_for_tot
                    else:
                        abg = alt_T[t, named]
                        bin_R[offset, C] = abg * R_alt + (1.0 - abg) * R_ref

                tot = 0.0
                for c in range(C):
                    tot += a_own[c]
                for d in range(D):
                    tot += a_for[d]
                if tot > 0.0:
                    ll_untemp += math.log(tot)
                    inv_t = 1.0 / tot
                    for c in range(C):
                        a_own[c] *= inv_t
                    for d in range(D):
                        a_for[d] *= inv_t
                else:
                    for c in range(C):
                        a_own[c] = p0 * law_own[t, loc_i, c]
                    for d in range(D):
                        a_for[d] = p1 * pi_d[d]

            # Exact 1 x W forward vector pass (gauge cancels in scales + log(mass)).
            w_val = weight[loc_i, b]
            for c in range(W):
                cur_v[c] = inc_v[c]
            lg_inc = 0.0
            for offset in range(blen):
                t = b0 + offset
                top = 0.0
                for j in range(W):
                    acc = 0.0
                    for i in range(W):
                        acc += cur_v[i] * chain_trans[t, loc_i, i, j]
                    rv = bin_R[offset, j]
                    wj = rv if w_val == 1.0 else (rv ** w_val if rv > 0.0 else 0.0)
                    v = acc * wj
                    nxt_v[j] = v
                    if v > top:
                        top = v
                if top == 0.0:
                    for j in range(W):
                        cur_v[j] = 0.0
                    lg_inc = -np.inf
                    break
                if top < 1e-100 or top > 1e100 or offset + 1 == blen:
                    lg_inc += math.log(top)
                    inv_top = 1.0 / top
                    for j in range(W):
                        nxt_v[j] *= inv_top
                for j in range(W):
                    cur_v[j] = nxt_v[j]

            mass_inc = 0.0
            for c in range(W):
                mass_inc += cur_v[c]
            score = IMPOSSIBLE_LOG_WEIGHT
            if mass_inc > 0.0:
                log_inc = lg_inc + math.log(mass_inc)
                inv_m = 1.0 / mass_inc
                for c in range(W):
                    inc_v[c] = cur_v[c] * inv_m
                if not any_temper:
                    inc_val = log_inc
                elif not diverged:
                    inc_val = w_val * ll_untemp
                    for c in range(W):
                        law_v[c] = inc_v[c]
                else:
                    for c in range(W):
                        cur_v[c] = law_v[c]
                    lg_law = 0.0
                    for offset in range(blen):
                        t = b0 + offset
                        top = 0.0
                        for j in range(W):
                            acc = 0.0
                            for i in range(W):
                                acc += cur_v[i] * chain_trans[t, loc_i, i, j]
                            rv = bin_R[offset, j]
                            wj = rv if w_val == 1.0 else (rv ** w_val if rv > 0.0 else 0.0)
                            v = acc * wj
                            nxt_v[j] = v
                            if v > top:
                                top = v
                        if top == 0.0:
                            for j in range(W):
                                cur_v[j] = 0.0
                            lg_law = -np.inf
                            break
                        if top < 1e-100 or top > 1e100 or offset + 1 == blen:
                            lg_law += math.log(top)
                            inv_top = 1.0 / top
                            for j in range(W):
                                nxt_v[j] *= inv_top
                        for j in range(W):
                            cur_v[j] = nxt_v[j]
                    mass_law = 0.0
                    for c in range(W):
                        mass_law += cur_v[c]
                    if mass_law > 0.0:
                        inc_val = w_val * ll_untemp + (log_inc - (lg_law + math.log(mass_law)))
                        inv_ml = 1.0 / mass_law
                        for c in range(W):
                            law_v[c] = cur_v[c] * inv_ml
                    else:
                        inc_val = log_inc

                base_e = float(emissions[s, x, y, b])
                if is_f32 and base_e <= _NEG_E_THRESHOLD and not math.isinf(base_e):
                    base_e = IMPOSSIBLE_LOG_WEIGHT
                cand = base_e + inc_val
                score = IMPOSSIBLE_LOG_WEIGHT if cand <= IMPOSSIBLE_LOG_WEIGHT else cand

            if is_f32:
                out_val = _NEG_E_F32 if (score <= _NEG_E_THRESHOLD and not math.isinf(score)) else np.float32(score)
                emissions[s, x, y, b] = out_val
                emissions[s, y, x, b] = out_val
            else:
                emissions[s, x, y, b] = score
                emissions[s, y, x, b] = score


@kernel(
    overloads=sigs(
        "f32[4]|f64[4], i64[1]*5, i64[2], i64, f64[4]*2, f64[3]*2, f64[2]*2, b"
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _project_tape_direct(
    emissions, active, starts, stops, first, second, codes, named,
    transition, factors, law_entry, law_exit, initial, weight, any_tempered,
):
    """Exact 1 x W matrix-free projection for non-foreign site_tape (O(W^2) vs O(W^3), zero 5D matrices).

    When ``any_tempered`` is True, applies the exact mirror-symmetric forward+backward D5P scale average
    matching ``read_operator.carry_correction`` (A22-B4).
    """
    n_act = len(active)
    pairs = len(first)
    n_bins = len(starts)
    if n_act == 0 or pairs == 0 or n_bins == 0:
        return
    W = initial.shape[1]
    is_f32 = emissions.itemsize == 4
    use_codes = codes.size > 0

    for task in prange(n_act * pairs):
        s = active[task // pairs]
        p = np.int64(task % pairs)
        x = first[p]
        y = second[p]
        rep = (x == y) and (x < named)

        law = np.empty(W, dtype=np.float64)
        cur_u = np.empty(W, dtype=np.float64)
        nxt_u = np.empty(W, dtype=np.float64)
        cur_w = np.empty(W, dtype=np.float64)
        nxt_w = np.empty(W, dtype=np.float64)
        for c in range(W):
            law[c] = initial[s, c]

        if not any_tempered:
            for b in range(n_bins):
                b0 = int(starts[b])
                b1 = int(stops[b])
                for c in range(W):
                    cur_u[c] = law[c]
                lg_u = 0.0
                for t in range(b0, b1):
                    table = p
                    if use_codes:
                        code = codes[t, x]
                        table = (_ALLELE_FACTOR_ROWS - 1) if (rep and code == 2) else (4 * code + codes[t, y])
                    top = 0.0
                    for j in range(W):
                        acc = 0.0
                        for i in range(W):
                            acc += cur_u[i] * transition[t, s, i, j]
                        v = acc * factors[s, t, table, j]
                        nxt_u[j] = v
                        if v > top:
                            top = v
                    if top == 0.0:
                        for j in range(W):
                            cur_u[j] = 0.0
                        lg_u = -np.inf
                        break
                    if top < 1e-100 or top > 1e100 or t + 1 == b1:
                        lg_u += math.log(top)
                        inv_top = 1.0 / top
                        for j in range(W):
                            nxt_u[j] *= inv_top
                    for j in range(W):
                        cur_u[j] = nxt_u[j]
                mass_u = 0.0
                for c in range(W):
                    mass_u += cur_u[c]
                score = IMPOSSIBLE_LOG_WEIGHT
                if mass_u > 0.0:
                    inc_val = lg_u + math.log(mass_u)
                    inv_mu = 1.0 / mass_u
                    for c in range(W):
                        law[c] = cur_u[c] * inv_mu
                    base_e = float(emissions[s, x, y, b])
                    if is_f32 and base_e <= _NEG_E_THRESHOLD and not math.isinf(base_e):
                        base_e = IMPOSSIBLE_LOG_WEIGHT
                    cand = base_e + inc_val
                    score = IMPOSSIBLE_LOG_WEIGHT if cand <= IMPOSSIBLE_LOG_WEIGHT else cand
                if is_f32:
                    out_val = _NEG_E_F32 if (score <= _NEG_E_THRESHOLD and not math.isinf(score)) else np.float32(score)
                    emissions[s, x, y, b] = out_val
                    emissions[s, y, x, b] = out_val
                else:
                    emissions[s, x, y, b] = score
                    emissions[s, y, x, b] = score
            continue

        # Tempered path: forward pass collects log_w_fwd[b] and fwd_corr[b] = w * log_u_fwd - log_w_fwd,
        # backward pass collects bwd_corr[b] = w * log_u_bwd - log_w_bwd; gauge cancels in
        # inc_val[b] = log_w_fwd[b] + 0.5 * (fwd_corr[b] + bwd_corr[b]).
        fwd_logw = np.empty(n_bins, dtype=np.float64)
        fwd_corr = np.empty(n_bins, dtype=np.float64)
        fwd_ok = np.empty(n_bins, dtype=np.bool_)

        for b in range(n_bins):
            b0 = int(starts[b])
            b1 = int(stops[b])
            w_val = weight[s, b]
            for c in range(W):
                cur_u[c] = law[c]
            lg_u = 0.0
            for t in range(b0, b1):
                table = p
                if use_codes:
                    code = codes[t, x]
                    table = (_ALLELE_FACTOR_ROWS - 1) if (rep and code == 2) else (4 * code + codes[t, y])
                top = 0.0
                for j in range(W):
                    acc = 0.0
                    for i in range(W):
                        acc += cur_u[i] * transition[t, s, i, j]
                    v = acc * factors[s, t, table, j]
                    nxt_u[j] = v
                    if v > top:
                        top = v
                if top == 0.0:
                    for j in range(W):
                        cur_u[j] = 0.0
                    lg_u = -np.inf
                    break
                if top < 1e-100 or top > 1e100 or t + 1 == b1:
                    lg_u += math.log(top)
                    inv_top = 1.0 / top
                    for j in range(W):
                        nxt_u[j] *= inv_top
                for j in range(W):
                    cur_u[j] = nxt_u[j]
            mass_u = 0.0
            for c in range(W):
                mass_u += cur_u[c]

            if w_val == 1.0:
                if mass_u > 0.0:
                    lw = lg_u + math.log(mass_u)
                    fwd_logw[b] = lw
                    fwd_corr[b] = 0.0
                    fwd_ok[b] = True
                    inv_mu = 1.0 / mass_u
                    for c in range(W):
                        law[c] = cur_u[c] * inv_mu
                else:
                    fwd_logw[b] = 0.0
                    fwd_corr[b] = 0.0
                    fwd_ok[b] = False
            else:
                for c in range(W):
                    cur_w[c] = law[c]
                lg_w = 0.0
                for t in range(b0, b1):
                    table = p
                    if use_codes:
                        code = codes[t, x]
                        table = (_ALLELE_FACTOR_ROWS - 1) if (rep and code == 2) else (4 * code + codes[t, y])
                    top = 0.0
                    for j in range(W):
                        acc = 0.0
                        for i in range(W):
                            acc += cur_w[i] * transition[t, s, i, j]
                        fv = factors[s, t, table, j]
                        v = acc * (fv ** w_val if fv > 0.0 else 0.0)
                        nxt_w[j] = v
                        if v > top:
                            top = v
                    if top == 0.0:
                        for j in range(W):
                            cur_w[j] = 0.0
                        lg_w = -np.inf
                        break
                    if top < 1e-100 or top > 1e100 or t + 1 == b1:
                        lg_w += math.log(top)
                        inv_top = 1.0 / top
                        for j in range(W):
                            nxt_w[j] *= inv_top
                    for j in range(W):
                        cur_w[j] = nxt_w[j]
                mass_w = 0.0
                for c in range(W):
                    mass_w += cur_w[c]
                if mass_w > 0.0:
                    lw = lg_w + math.log(mass_w)
                    fwd_logw[b] = lw
                    fwd_corr[b] = (w_val * (lg_u + math.log(mass_u)) - lw) if mass_u > 0.0 else 0.0
                    fwd_ok[b] = True
                    inv_mw = 1.0 / mass_w
                    for c in range(W):
                        law[c] = cur_w[c] * inv_mw
                else:
                    fwd_logw[b] = 0.0
                    fwd_corr[b] = 0.0
                    fwd_ok[b] = False

        # Mirror-symmetric backward D5P pass matching carry_correction (A22-B4).
        u_vec = np.ones(W, dtype=np.float64)
        u_norm = np.empty(W, dtype=np.float64)
        weighted = np.empty(W, dtype=np.float64)
        for rev_i in range(n_bins):
            b = n_bins - 1 - rev_i
            b0 = int(starts[b])
            b1 = int(stops[b])
            w_val = weight[s, b]
            norm_u = 0.0
            for c in range(W):
                norm_u += law_exit[s, b, c] * u_vec[c]
            if norm_u > 0.0:
                inv_n = 1.0 / norm_u
                for c in range(W):
                    u_norm[c] = u_vec[c] * inv_n
            else:
                for c in range(W):
                    u_norm[c] = u_vec[c]

            # Backward untempered U_b @ u_norm
            for c in range(W):
                cur_u[c] = u_norm[c]
            lg_ub = 0.0
            for off in range(b1 - b0):
                t = b1 - 1 - off
                table = p
                if use_codes:
                    code = codes[t, x]
                    table = (_ALLELE_FACTOR_ROWS - 1) if (rep and code == 2) else (4 * code + codes[t, y])
                for j in range(W):
                    weighted[j] = factors[s, t, table, j] * cur_u[j]
                top = 0.0
                for i in range(W):
                    acc = 0.0
                    for j in range(W):
                        acc += transition[t, s, i, j] * weighted[j]
                    nxt_u[i] = acc
                    if acc > top:
                        top = acc
                if top == 0.0:
                    for i in range(W):
                        cur_u[i] = 0.0
                    lg_ub = -np.inf
                    break
                if top < 1e-100 or top > 1e100 or off + 1 == b1 - b0:
                    lg_ub += math.log(top)
                    inv_top = 1.0 / top
                    for i in range(W):
                        nxt_u[i] *= inv_top
                for i in range(W):
                    cur_u[i] = nxt_u[i]
            untemp_b = 0.0
            for c in range(W):
                untemp_b += law_entry[s, b, c] * cur_u[c]

            if w_val == 1.0:
                temp_b = untemp_b
                lg_wb = lg_ub
                for c in range(W):
                    cur_w[c] = cur_u[c]
                bwd_corr = 0.0
            else:
                for c in range(W):
                    cur_w[c] = u_norm[c]
                lg_wb = 0.0
                for off in range(b1 - b0):
                    t = b1 - 1 - off
                    table = p
                    if use_codes:
                        code = codes[t, x]
                        table = (_ALLELE_FACTOR_ROWS - 1) if (rep and code == 2) else (4 * code + codes[t, y])
                    for j in range(W):
                        fv = factors[s, t, table, j]
                        weighted[j] = (fv ** w_val if fv > 0.0 else 0.0) * cur_w[j]
                    top = 0.0
                    for i in range(W):
                        acc = 0.0
                        for j in range(W):
                            acc += transition[t, s, i, j] * weighted[j]
                        nxt_w[i] = acc
                        if acc > top:
                            top = acc
                    if top == 0.0:
                        for i in range(W):
                            cur_w[i] = 0.0
                        lg_wb = -np.inf
                        break
                    if top < 1e-100 or top > 1e100 or off + 1 == b1 - b0:
                        lg_wb += math.log(top)
                        inv_top = 1.0 / top
                        for i in range(W):
                            nxt_w[i] *= inv_top
                    for i in range(W):
                        cur_w[i] = nxt_w[i]
                temp_b = 0.0
                for c in range(W):
                    temp_b += law_entry[s, b, c] * cur_w[c]
                if temp_b > 0.0 and untemp_b > 0.0:
                    bwd_corr = w_val * (lg_ub + math.log(untemp_b)) - (lg_wb + math.log(temp_b))
                else:
                    bwd_corr = 0.0
            if temp_b > 0.0:
                inv_tb = 1.0 / temp_b
                for c in range(W):
                    u_vec[c] = cur_w[c] * inv_tb

            score = IMPOSSIBLE_LOG_WEIGHT
            if fwd_ok[b]:
                inc_val = fwd_logw[b] + 0.5 * (fwd_corr[b] + bwd_corr)
                base_e = float(emissions[s, x, y, b])
                if is_f32 and base_e <= _NEG_E_THRESHOLD and not math.isinf(base_e):
                    base_e = IMPOSSIBLE_LOG_WEIGHT
                cand = base_e + inc_val
                score = IMPOSSIBLE_LOG_WEIGHT if cand <= IMPOSSIBLE_LOG_WEIGHT else cand
            if is_f32:
                out_val = _NEG_E_F32 if (score <= _NEG_E_THRESHOLD and not math.isinf(score)) else np.float32(score)
                emissions[s, x, y, b] = out_val
                emissions[s, y, x, b] = out_val
            else:
                emissions[s, x, y, b] = score
                emissions[s, y, x, b] = score


def project_coherent_read_state(
    emissions, starts, stops, first, second, codes, alt_T, fill_arr,
    transition_own, law_own, kappa_own, r_ref, r_alt, loss_site, seen, gl, cohort,
    epsilon, allele_misread, survival, foreign_depth, bypass, weight, pi_d,
    *, foreign_het_shift: bool = True, miss=None,
) -> np.ndarray:
    """Project coherent foreign read-state increments into ``emissions`` without 5D bin matrices.

    Returns ``bool[len(emissions)]`` flagging any samples whose preconditions required the exact
    1 x W vector fallback (so the caller only constructs ``foreign_chain`` for those samples).
    """
    n_samples = len(emissions)
    fallback = np.zeros(n_samples, dtype=np.bool_)
    if law_own.shape[2] <= 1 or not emissions.shape[-1] or n_samples == 0 or len(first) == 0:
        return fallback
    miss_arr = (
        np.zeros(seen.shape[1], dtype=np.float64)
        if miss is None
        else np.require(miss, dtype=np.float64, requirements=("C", "W"))
    )
    with bounded_team(n_samples):
        _coherent_project_fast(
            emissions, starts, stops, first, second, codes, alt_T, fill_arr,
            transition_own, law_own, kappa_own, r_ref, r_alt, loss_site, seen, gl, cohort,
            float(epsilon), float(allele_misread), survival, foreign_depth, bypass, weight, pi_d,
            miss_arr, bool(foreign_het_shift), fallback,
        )
    return fallback


def project_coherent_read_state_fallback(
    emissions, active, starts, stops, first, second, alt_T, transition_own, law_own, chain_trans,
    kappa_own, r_ref, r_alt, loss_site, seen, gl, cohort, epsilon, allele_misread,
    survival, foreign_depth, initial, weight, pi_d, *, foreign_het_shift: bool = True, miss=None,
) -> None:
    """Project exact 1 x W coherent foreign increments for the subset ``active`` flagged by fallback."""
    if len(active) == 0 or not emissions.shape[-1] or len(first) == 0:
        return
    miss_arr = (
        np.zeros(seen.shape[1], dtype=np.float64)
        if miss is None
        else np.require(miss, dtype=np.float64, requirements=("C", "W"))
    )
    with bounded_team(len(active) * len(first)):
        _coherent_project_exact_vec(
            emissions, active, starts, stops, first, second, alt_T, transition_own, law_own, chain_trans,
            kappa_own, r_ref, r_alt, loss_site, seen, gl, cohort, float(epsilon), float(allele_misread),
            survival, foreign_depth, initial, weight, pi_d, miss_arr, bool(foreign_het_shift),
        )


def project_tape_read_state(emissions, tape, initial, weight, bypass) -> None:
    """Project non-foreign ``site_tape`` increments into ``emissions`` without 5D bin matrices."""
    if initial.shape[1] <= 1 or not emissions.shape[-1] or len(emissions) == 0:
        return
    active = np.flatnonzero(~np.asarray(bypass, dtype=np.bool_))
    if not len(active):
        return
    starts, stops, first, second, codes, alt, transition, law, tape_bypass, factors = tape
    initial_c = np.require(initial, dtype=np.float64, requirements=("C", "W"))
    samples, width = initial_c.shape
    n_bins = len(starts)
    law_entry = np.empty((samples, n_bins, width), dtype=np.float64)
    law_exit = np.empty((samples, n_bins, width), dtype=np.float64)
    if law.shape[0] == 0:
        law_entry[:] = initial_c[:, None, :]
        law_exit[:] = initial_c[:, None, :]
    else:
        entry_idx = np.maximum(0, starts - 1)
        exit_idx = np.where(stops > starts, stops - 1, entry_idx)
        law_entry[:, 0, :] = initial_c
        if n_bins > 1:
            law_entry[:, 1:, :] = np.swapaxes(law[entry_idx[1:]], 0, 1)
        law_exit[:, :, :] = np.swapaxes(law[exit_idx], 0, 1)
        if bool(np.any(tape_bypass)):
            law_entry[tape_bypass] = initial_c[tape_bypass, None, :]
            law_exit[tape_bypass] = initial_c[tape_bypass, None, :]
    law_entry = np.ascontiguousarray(law_entry, dtype=np.float64)
    law_exit = np.ascontiguousarray(law_exit, dtype=np.float64)
    any_tempered = bool(np.any(weight != 1.0))
    with bounded_team(len(active) * len(first)):
        _project_tape_direct(
            emissions,
            np.require(active, dtype=np.int64, requirements=("C", "W")),
            starts, stops, first, second, codes, np.int64(len(alt) - 1),
            transition, factors, law_entry, law_exit,
            initial_c,
            np.require(weight, dtype=np.float64, requirements=("C", "W")),
            any_tempered,
        )
