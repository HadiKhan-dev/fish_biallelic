"""Capped empirical-Bayes per-copy uncertainty conditional on fitted carriers and panel.

The release gives each homologue a flip probability d_x relative to its selected panel allele. It removes the
sample's direct own likelihood term while holding the fitted carriers, panel and empirical prior fixed. This is
not a cross-fitted refit and does not integrate over carrier or panel selection: the sample's reads can still
influence those fitted quantities. The selected allele also determines which disagreement probability is capped.

- Carriers: the samples whose solved MAP label pair contains x and whose partner has a known allele (or is x),
  excluding founder-QC-excluded samples. Unobserved samples have flat likelihoods and add nothing.
- Each carrier adds l(g1) - l(g0), with l(g) = log((1 - eps) (K_d L)(g) + eps B) and raw cohort B = q . L,
  conditioning on the selected partner allele. For (x, x), the evidence compares genotypes 2 and 0 once. E(x, j)
  sums those terms.
- The released sample's direct term is removed from its own MAP labels; other labels contain no direct term from
  it. This subtraction does not remove its indirect influence on the same-data carrier/panel selection.
- The empirical prior is the chromosome's allele-1 share among called refit row-by-site cells, clipped to
  ``prior_bounds`` (default [0.01, 0.99]). It uses no truth or sample metadata and is not a prior estimated
  independently of the fitted panel.
- p = sigmoid(logit pi + E - own). Disagreement is p for a selected REF allele and 1 - p for selected ALT;
  d_x is that disagreement capped at 1/2 and set to zero below FLIP_NEGLIGIBLE. The cap depends on the selected allele.
- The site model flips the two copies independently per homologue, including (x, x). It is not exact integration
  over one shared latent allele.

Validation of min(p, 1-p) on mapped single-row labels does not establish calibration of the released capped
disagreement with the selected allele. Pooled and unmapped labels are unvalidated. Correlated carrier identity errors
remain a failure mode; well-carried classes were 3-9 times overconfident on four validation designs. Downstream
genotype-score calibration does not establish calibration of these allele uncertainties.

Evidence costs O(N m) per component and solve (chunked temporaries); a sample's own terms cost O(m).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numba import prange

from ...core.kernels import bounded_team, kernel, overload_table, ro_view
from ..shared.cohort import gather_laws
from ..shared.observation import background_likelihoods, misread_matrix, misread_ordered, misread_unordered
from ..shared.parameters import YIELD_DIFF_TOLERANCE, YIELD_LOG_FLOOR
from ..shared.yield_loss import (
    _BB_LGAMMA_INV_MIN,
    _PROB_FLOOR,
    PhaseYieldContext,
    _rising_log_sum,
    library_allele_balance,
    sample_read_scalars,
)
from .parameters import EVIDENCE_CHUNK, FLIP_CEILING, FLIP_NEGLIGIBLE, LOGIT_LIMIT, PRIOR_BOUNDS

_YIELD_TILE = 256
_BB_DEPTH_LUT_MAX = 128

_OVERLOADS = overload_table(
    {
        "_bb_log_pq_fast": "i64, i64, f64*5",
        "_ordered_yield_cell_deltas": (
            "i64*2, b, i8*2, f64*11, f64[1]:ro, f64*6, f64[1], f64*2"
        ),
        "_allele_evidence_yield_tiled": (
            "f64[2], i64[2]:ro, i64[2]:ro, i64[1]:ro, i8[2]:ro, f32[3]:ro|f64[3]:ro, i32[3]:ro, f64[3]:ro, "
            "f64[1]:ro*2, i64[1]:ro, i64, f64[2]:ro, f64[1]:ro*5, f64, f64[1]:ro, f64*2"
        ),
        "_own_terms_yield_fast": (
            "f64[1], f64[1], i64[1]:ro, i64[1]:ro, i8[2]:ro, f32[2]:ro|f64[2]:ro, i32[2]:ro, f64[2]:ro, "
            "i32[1]:ro, f64[2]:ro, f64*7, f64[1]:ro, f64*2"
        ),
    }
)


@kernel(overloads=_OVERLOADS["_bb_log_pq_fast"], cache=True, inline="always", nogil=True)
def _bb_log_pq_fast(alt, ref, p, q, inv, conc, bb_depth):
    """Exact Beta-Binomial / Binomial log probability matching ``betabinom_log_pq`` with 1-log small-depth fast path."""
    if p < _PROB_FLOOR:
        p = _PROB_FLOOR
        q = 1.0 - _PROB_FLOOR
    elif q < _PROB_FLOOR:
        q = _PROB_FLOOR
        p = 1.0 - _PROB_FLOOR
    dp = alt + ref
    if dp <= 0:
        return 0.0
    if not (inv > 0.0):
        return (0.0 if alt == 0 else alt * math.log(p)) + (0.0 if ref == 0 else ref * math.log(q))
    if inv < _BB_LGAMMA_INV_MIN:
        return (_rising_log_sum(alt, p, inv) + _rising_log_sum(ref, q, inv)) - _rising_log_sum(dp, 1.0, inv)
    if dp == 1:
        return math.log(p) if alt == 1 else math.log(q)
    a = p * conc
    b = q * conc
    if alt <= 24 and ref <= 24:
        pa = 1.0
        if alt > 0:
            pa = a
            for j in range(1, alt):
                pa *= a + j
        pb = 1.0
        if ref > 0:
            pb = b
            for j in range(1, ref):
                pb *= b + j
        if dp <= 12 and pa > 1e-100 and pb > 1e-100 and pa < 1e100 and pb < 1e100:
            return math.log(pa * pb) + bb_depth
        return (0.0 if alt == 0 else math.log(pa)) + (0.0 if ref == 0 else math.log(pb)) + bb_depth
    if alt == 0:
        ta = 0.0
    elif alt <= 24:
        prod = a
        for j in range(1, alt):
            prod *= a + j
        ta = math.log(prod)
    else:
        ta = math.lgamma(alt + a) - math.lgamma(a)
    if ref == 0:
        tb = 0.0
    elif ref <= 24:
        prod = b
        for j in range(1, ref):
            prod *= b + j
        tb = math.log(prod)
    else:
        tb = math.lgamma(ref + b) - math.lgamma(b)
    return ta + tb + bb_depth


@kernel(overloads=_OVERLOADS["_ordered_yield_cell_deltas"], cache=True, inline="always", nogil=True)
def _ordered_yield_cell_deltas(
    ref, alt, same, a0, a1,
    e_n, one_me, log_e, log_1me, b_alt, b_ref, p_eq, q_eq, inv, conc, lgamma_conc, bb_lut,
    rx, ry, q0, q2, eps, allele_misread,
    cache, prev_rx, prev_ry,
):
    """Exact ordered-yield carrier log-ratios ``(e0_ord, e1_ord, rx, ry)`` using 1-2 logs and a pair scalar cache."""
    dp = ref + alt
    if dp <= 0:
        return 0.0, 0.0, prev_rx, prev_ry
    use_lgamma = inv >= _BB_LGAMMA_INV_MIN
    if use_lgamma:
        bb_depth = bb_lut[dp] if dp < _BB_DEPTH_LUT_MAX else (lgamma_conc - math.lgamma(dp + conc))
    else:
        bb_depth = 0.0
    l00 = alt * log_e + ref * log_1me
    l11 = ref * log_e + alt * log_1me
    if rx != prev_rx or ry != prev_ry:
        r_max = rx if rx >= ry else ry
        if r_max > 0.0:
            sx = rx / r_max
            sy = ry / r_max
            ax10 = sx * b_alt
            ry10 = sy * b_ref
            den10 = ax10 + ry10
            if den10 > 0.0:
                w10 = ax10 / den10
                v10 = ry10 / den10
            else:
                w10 = b_alt
                v10 = b_ref
            ay01 = sy * b_alt
            rx01 = sx * b_ref
            den01 = ay01 + rx01
            if den01 > 0.0:
                w01 = ay01 / den01
                v01 = rx01 / den01
            else:
                w01 = b_alt
                v01 = b_ref
        else:
            sx = 1.0
            sy = 1.0
            w10 = b_alt
            v10 = b_ref
            w01 = b_alt
            v01 = b_ref
        p10 = w10 * one_me + v10 * e_n
        q10 = v10 * one_me + w10 * e_n
        p01 = w01 * one_me + v01 * e_n
        q01 = v01 * one_me + w01 * e_n
        if inv > 0.0:
            if sx == sy:
                inv_eff = inv
                conc_eff = conc
            else:
                s_sum = sx + sy
                inv_eff = ((4.0 * sx * sy) / (s_sum * s_sum)) * inv
                conc_eff = (1.0 / inv_eff) if inv_eff >= _BB_LGAMMA_INV_MIN else 0.0
        else:
            inv_eff = 0.0
            conc_eff = 0.0
        cache[0] = p10
        cache[1] = q10
        cache[2] = p01
        cache[3] = q01
        cache[4] = inv_eff
        cache[5] = conc_eff
        cache[6] = math.lgamma(conc_eff) if conc_eff > 0.0 else 0.0
        cache[7] = 1.0 if sx == sy else 0.0
        prev_rx = rx
        prev_ry = ry
    p10, q10, p01, q01 = cache[0], cache[1], cache[2], cache[3]
    inv_eff, conc_eff, lg_ce = cache[4], cache[5], cache[6]
    eq_s = cache[7] != 0.0

    if inv_eff >= _BB_LGAMMA_INV_MIN:
        if eq_s:
            bb_eff = bb_depth
        elif dp <= 24:
            prod = conc_eff
            for j in range(1, dp):
                prod *= conc_eff + j
            bb_eff = -math.log(prod)
        else:
            bb_eff = lg_ce - math.lgamma(dp + conc_eff)
    else:
        bb_eff = 0.0

    l10 = _bb_log_pq_fast(alt, ref, p10, q10, inv_eff, conc_eff, bb_eff)
    if eq_s:
        l01 = l10
        l_eq = l10
    else:
        l01 = _bb_log_pq_fast(alt, ref, p01, q01, inv_eff, conc_eff, bb_eff)
        l_eq = _bb_log_pq_fast(alt, ref, p_eq, q_eq, inv, conc, bb_depth)

    top = l00 if l00 >= l11 else l11
    if l10 > top:
        top = l10
    if l01 > top:
        top = l01
    if l_eq > top:
        top = l_eq
    g00 = math.exp(l00 - top)
    g11 = math.exp(l11 - top)
    g10 = math.exp(l10 - top)
    g01 = math.exp(l01 - top)
    g_eq = math.exp(l_eq - top)
    het_scale = 0.5 * (g01 + g10)
    if g_eq > het_scale:
        het_scale = g_eq
    norm = (g00 + g11) + het_scale
    if norm <= 0.0:
        g00 = g01 = g10 = g11 = g_eq = 1.0 / 3.0
    else:
        inv_norm = 1.0 / norm
        g00 *= inv_norm
        g11 *= inv_norm
        g10 *= inv_norm
        g01 *= inv_norm
        g_eq *= inv_norm

    q1 = 1.0 - (q0 + q2)
    if q1 < 0.0:
        q1 = 0.0
    bg = (q0 * g00 + q2 * g11) + q1 * g_eq
    c00, c01, c10, c11 = misread_ordered(g00, g01, g10, g11, allele_misread)
    keep = 1.0 - eps
    ebg = eps * bg
    p00 = keep * c00 + ebg
    p01_m = keep * c01 + ebg
    p10_m = keep * c10 + ebg
    p11 = keep * c11 + ebg
    if p00 < YIELD_LOG_FLOOR:
        p00 = YIELD_LOG_FLOOR
    if p01_m < YIELD_LOG_FLOOR:
        p01_m = YIELD_LOG_FLOOR
    if p10_m < YIELD_LOG_FLOOR:
        p10_m = YIELD_LOG_FLOOR
    if p11 < YIELD_LOG_FLOOR:
        p11 = YIELD_LOG_FLOOR
    if same:
        e0_ord = math.log(p11 / p00)
        return e0_ord, 0.0, prev_rx, prev_ry
    e0_ord = math.log(p11 / p01_m) if a1 >= 1 else math.log(p10_m / p00)
    e1_ord = math.log(p11 / p10_m) if a0 >= 1 else math.log(p01_m / p00)
    return e0_ord, e1_ord, prev_rx, prev_ry


@kernel(overloads=_OVERLOADS["_allele_evidence_yield_tiled"], cache=True, parallel=True, nogil=True)
def _allele_evidence_yield_tiled(
    evidence,
    X0,
    X1,
    site_bin,
    alleles,
    site_gl,
    counts_active,
    cohort_active,
    founder_weights,
    corrected,
    active_cols,
    slot_offset,
    state_rho,
    err,
    log_e,
    log_1me,
    b_alt,
    b_ref,
    inverse,
    bb_lut,
    eps,
    allele_misread,
):
    """Cache-tiled, sample-outer unit-stride ordered-yield carrier evidence matching ``patch_allele_evidence_yield``."""
    n_samples = X0.shape[0]
    n_states = alleles.shape[0]
    n_active = active_cols.shape[0]
    if n_active == 0 or n_samples == 0:
        return
    keep = 1.0 - eps
    use_lgamma = inverse >= _BB_LGAMMA_INV_MIN
    conc = 1.0 / inverse if use_lgamma else 0.0
    lgamma_conc = math.lgamma(conc) if use_lgamma else 0.0
    n_tiles = (n_active + _YIELD_TILE - 1) // _YIELD_TILE

    for tile in prange(n_tiles):
        t0 = tile * _YIELD_TILE
        t1 = min(n_active, t0 + _YIELD_TILE)
        tw = t1 - t0
        tile_ev = np.zeros((n_states, tw), dtype=np.float64)
        tile_cols = np.empty(tw, dtype=np.int64)
        tile_bins = np.empty(tw, dtype=np.int64)
        tile_al = np.empty((n_states, tw), dtype=np.int8)
        tile_rho = np.empty((n_states, tw), dtype=np.float64)
        for k in range(tw):
            s = active_cols[t0 + k]
            tile_cols[k] = s
            tile_bins[k] = site_bin[s]
            sl_k = slot_offset + t0 + k
            for x in range(n_states):
                tile_al[x, k] = alleles[x, s]
                tile_rho[x, k] = state_rho[x, sl_k]

        cache = np.empty(8, dtype=np.float64)
        for n in range(n_samples):
            fw = founder_weights[n]
            if fw <= 0.0:
                continue
            corr_n = corrected[n]
            clean_n = 1.0 - corr_n
            can_ord = corr_n < 1.0
            e_n = err[n]
            one_me = 1.0 - e_n
            le_n = log_e[n]
            l1e_n = log_1me[n]
            ba_n = b_alt[n]
            br_n = b_ref[n]
            p_eq = ba_n * one_me + br_n * e_n
            q_eq = br_n * one_me + ba_n * e_n
            prev_rx = -1.0
            prev_ry = -1.0

            for k in range(tw):
                b = tile_bins[k]
                l0 = X0[n, b]
                l1 = X1[n, b]
                if l0 < 0 or l0 >= n_states or l1 < 0 or l1 >= n_states:
                    continue
                a0 = tile_al[l0, k]
                a1 = tile_al[l1, k]
                same = l0 == l1
                v0 = (a0 >= 0) and (same or (a1 >= 0))
                v1 = (a1 >= 0) and (a0 >= 0) and (not same)
                if not v0 and not v1:
                    continue
                idx = t0 + k
                q0 = cohort_active[n, idx, 0]
                q2 = cohort_active[n, idx, 1]
                rx = tile_rho[l0, k]
                ry = tile_rho[l1, k]
                diff = rx - ry if rx >= ry else ry - rx
                ord_w = 0.0
                if can_ord and diff > YIELD_DIFF_TOLERANCE:
                    if diff >= 10.0 * YIELD_DIFF_TOLERANCE:
                        ord_w = clean_n
                    else:
                        u_w = (diff - YIELD_DIFF_TOLERANCE) / (9.0 * YIELD_DIFF_TOLERANCE)
                        ord_w = u_w * u_w * (3.0 - 2.0 * u_w) * clean_n

                if ord_w > 0.0:
                    ref = np.int64(counts_active[n, slot_offset + idx, 0])
                    alt = np.int64(counts_active[n, slot_offset + idx, 1])
                    if ref + alt <= 0:
                        if ord_w >= 1.0:
                            continue
                        e0_ord = 0.0
                        e1_ord = 0.0
                    else:
                        e0_ord, e1_ord, prev_rx, prev_ry = _ordered_yield_cell_deltas(
                            ref, alt, same, a0, a1,
                            e_n, one_me, le_n, l1e_n, ba_n, br_n, p_eq, q_eq, inverse, conc, lgamma_conc, bb_lut,
                            rx, ry, q0, q2, eps, allele_misread,
                            cache, prev_rx, prev_ry,
                        )
                else:
                    e0_ord = 0.0
                    e1_ord = 0.0

                if ord_w < 1.0:
                    s = tile_cols[k]
                    g0 = float(site_gl[n, s, 0])
                    g1 = float(site_gl[n, s, 1])
                    g2 = float(site_gl[n, s, 2])
                    q1 = 1.0 - (q0 + q2)
                    if q1 < 0.0:
                        q1 = 0.0
                    bg = (q0 * g0 + q2 * g2) + q1 * g1
                    t0_g, t1_g, t2_g = misread_unordered(g0, g1, g2, allele_misread)
                    p0 = keep * t0_g + eps * bg
                    p1 = keep * t1_g + eps * bg
                    p2 = keep * t2_g + eps * bg
                    if not (p0 > YIELD_LOG_FLOOR):
                        p0 = YIELD_LOG_FLOOR
                    if not (p1 > YIELD_LOG_FLOOR):
                        p1 = YIELD_LOG_FLOOR
                    if not (p2 > YIELD_LOG_FLOOR):
                        p2 = YIELD_LOG_FLOOR
                    if same:
                        e0_un = math.log(p2 / p0)
                        e1_un = 0.0
                    else:
                        e0_un = math.log(p2 / p1) if a1 >= 1 else math.log(p1 / p0)
                        e1_un = math.log(p2 / p1) if a0 >= 1 else math.log(p1 / p0)
                    if ord_w > 0.0:
                        om_w = 1.0 - ord_w
                        e0 = om_w * e0_un + ord_w * e0_ord
                        e1 = om_w * e1_un + ord_w * e1_ord
                    else:
                        e0 = e0_un
                        e1 = e1_un
                else:
                    e0 = e0_ord
                    e1 = e1_ord

                if v0:
                    tile_ev[l0, k] += fw * e0
                if v1:
                    tile_ev[l1, k] += fw * e1

        for k in range(tw):
            s = tile_cols[k]
            for x in range(n_states):
                evidence[x, s] = tile_ev[x, k]


@kernel(overloads=_OVERLOADS["_own_terms_yield_fast"], cache=True, nogil=True)
def _own_terms_yield_fast(
    e0,
    e1,
    labels0,
    labels1,
    alleles,
    gl,
    counts_active,
    cohort,
    site_slot,
    state_rho,
    err_n,
    log_e_n,
    log_1me_n,
    b_alt_n,
    b_ref_n,
    inverse,
    clean_weight,
    bb_lut,
    eps,
    allele_misread,
):
    """Single-pass own-term carrier log-ratios combining unordered GL and FR10 ordered yield."""
    n_states = alleles.shape[0]
    width = labels0.shape[0]
    keep = 1.0 - eps
    one_me = 1.0 - err_n
    p_eq = b_alt_n * one_me + b_ref_n * err_n
    q_eq = b_ref_n * one_me + b_alt_n * err_n
    use_lgamma = inverse >= _BB_LGAMMA_INV_MIN
    conc = 1.0 / inverse if use_lgamma else 0.0
    lgamma_conc = math.lgamma(conc) if use_lgamma else 0.0
    has_slots = site_slot.shape[0] > 0 and clean_weight > 0.0
    cache = np.empty(8, dtype=np.float64)
    prev_rx = -1.0
    prev_ry = -1.0

    for i in range(width):
        l0 = labels0[i]
        l1 = labels1[i]
        if l0 < 0 or l0 >= n_states or l1 < 0 or l1 >= n_states:
            e0[i] = 0.0
            e1[i] = 0.0
            continue
        a0 = alleles[l0, i]
        a1 = alleles[l1, i]
        same = l0 == l1
        if a0 < 0 or (not same and a1 < 0):
            e0[i] = 0.0
            e1[i] = 0.0
            continue
        q0 = cohort[i, 0]
        q2 = cohort[i, 2]
        ord_w = 0.0
        slot = np.int32(-1)
        rx = 1.0
        ry = 1.0
        if has_slots:
            slot = site_slot[i]
            if slot >= 0:
                rx = state_rho[l0, slot]
                ry = state_rho[l1, slot]
                diff = rx - ry if rx >= ry else ry - rx
                if diff > YIELD_DIFF_TOLERANCE:
                    if diff >= 10.0 * YIELD_DIFF_TOLERANCE:
                        ord_w = clean_weight
                    else:
                        u_w = (diff - YIELD_DIFF_TOLERANCE) / (9.0 * YIELD_DIFF_TOLERANCE)
                        ord_w = u_w * u_w * (3.0 - 2.0 * u_w) * clean_weight
        if ord_w > 0.0:
            ref = np.int64(counts_active[slot, 0])
            alt = np.int64(counts_active[slot, 1])
            if ref + alt <= 0:
                e0_ord = 0.0
                e1_ord = 0.0
            else:
                e0_ord, e1_ord, prev_rx, prev_ry = _ordered_yield_cell_deltas(
                    ref, alt, same, a0, a1,
                    err_n, one_me, log_e_n, log_1me_n, b_alt_n, b_ref_n, p_eq, q_eq, inverse, conc, lgamma_conc, bb_lut,
                    rx, ry, q0, q2, eps, allele_misread,
                    cache, prev_rx, prev_ry,
                )
        else:
            e0_ord = 0.0
            e1_ord = 0.0

        if ord_w < 1.0:
            g0 = float(gl[i, 0])
            g1 = float(gl[i, 1])
            g2 = float(gl[i, 2])
            if not (math.isfinite(g0) and math.isfinite(g1) and math.isfinite(g2)) or not (
                g0 > 0.0 or g1 > 0.0 or g2 > 0.0
            ):
                g0 = g1 = g2 = 1.0
            q1 = 1.0 - (q0 + q2)
            if q1 < 0.0:
                q1 = 0.0
            bg = (q0 * g0 + q2 * g2) + q1 * g1
            t0_g, t1_g, t2_g = misread_unordered(g0, g1, g2, allele_misread)
            p0 = keep * t0_g + eps * bg
            p1 = keep * t1_g + eps * bg
            p2 = keep * t2_g + eps * bg
            if p0 < YIELD_LOG_FLOOR:
                p0 = YIELD_LOG_FLOOR
            if p1 < YIELD_LOG_FLOOR:
                p1 = YIELD_LOG_FLOOR
            if p2 < YIELD_LOG_FLOOR:
                p2 = YIELD_LOG_FLOOR
            if same:
                e0_un = math.log(p2 / p0)
                e1_un = 0.0
            else:
                e0_un = math.log(p2 / p1) if a1 >= 1 else math.log(p1 / p0)
                e1_un = math.log(p2 / p1) if a0 >= 1 else math.log(p1 / p0)
            if ord_w > 0.0:
                om_w = 1.0 - ord_w
                e0[i] = om_w * e0_un + ord_w * e0_ord
                e1[i] = om_w * e1_un + ord_w * e1_ord
            else:
                e0[i] = e0_un
                e1[i] = e1_un
        else:
            e0[i] = e0_ord
            e1[i] = e1_ord


def _bb_depth_lut(inverse: float) -> np.ndarray:
    lut = np.zeros(_BB_DEPTH_LUT_MAX, dtype=np.float64)
    if inverse >= _BB_LGAMMA_INV_MIN:
        conc = 1.0 / inverse
        lgc = math.lgamma(conc)
        for dp in range(1, _BB_DEPTH_LUT_MAX):
            lut[dp] = lgc - math.lgamma(dp + conc)
    return ro_view(lut)


def allele_prior(ones: int, called: int, prior_bounds: tuple[float, float] = PRIOR_BOUNDS) -> float:
    """Empirical allele logit from exact contig-wide counts; mutate nothing (FP14)."""
    if (
        not isinstance(prior_bounds, Sequence)
        or isinstance(prior_bounds, (str, bytes))
        or len(prior_bounds) != 2
        or any(
            isinstance(bound, (bool, np.bool_))
            or not isinstance(bound, (int, float, np.integer, np.floating))
            for bound in prior_bounds
        )
    ):
        raise ValueError(f"prior_bounds must be two finite probabilities 0 < low < high < 1, got {prior_bounds!r}")
    lo, hi = float(prior_bounds[0]), float(prior_bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi < 1.0):
        raise ValueError(f"prior_bounds must be two finite probabilities 0 < low < high < 1, got {prior_bounds!r}")
    share = ones / called if called else 0.5
    share = min(max(share, lo), hi)
    return float(np.log(share / (1.0 - share)))


def _robust_log(gl, cohort, eps, allele_misread=0.0):
    """log of the mixed likelihoods (1 - eps) K_d L + eps B, B = q . L (science.shared.observation); gl [..., L, 3],
    cohort [L, 3]."""
    gl = np.asarray(gl, dtype=np.float64)
    flat = ~(np.all(np.isfinite(gl), axis=-1) & (gl.max(axis=-1) > 0.0))
    if flat.any():
        gl = np.where(flat[..., None], 1.0, gl)
    background = background_likelihoods(gl, cohort)
    if allele_misread != 0.0:
        gl = gl @ misread_matrix(allele_misread).T
    return np.log(np.maximum((1.0 - eps) * gl + eps * background[..., None], YIELD_LOG_FLOOR))


def _terms(lab0, lab1, alleles_0, alleles_1, lg):
    """Carrier terms of label pairs (lab0, lab1) with alleles (alleles_0, alleles_1) and robust log likelihoods lg
    [..., 3]: (e0, valid0, e1, valid1), the evidence for allele 1 of each homologue's label (a (x, x) pair counts
    once, on homologue 0)."""
    same = lab0 == lab1
    # The genotype columns of an allele a in {-1, 0, 1} clipped to {0, 1}: lg[..., a] and lg[..., a + 1], selected
    # directly (the same values as an index gather).
    # The step from a's column to the next is lg[..., 2] - lg[..., 1] when a is ALT, else lg[..., 1] - lg[..., 0]
    # (the same subtraction of the same operands as gathering both columns first).
    zero, one, two = lg[..., 0], lg[..., 1], lg[..., 2]
    upper, lower = two - one, one - zero
    e0 = np.where(same, two - zero, np.where(alleles_1 >= 1, upper, lower))
    valid0 = (alleles_0 >= 0) & (same | (alleles_1 >= 0))
    e1 = np.where(alleles_0 >= 1, upper, lower)
    valid1 = (alleles_1 >= 0) & (alleles_0 >= 0) & ~same
    return e0, valid0, e1, valid1


def allele_evidence(
    X: np.ndarray,
    site_bin: np.ndarray,
    alleles: np.ndarray,
    site_gl: np.ndarray,
    excluded: np.ndarray,
    eps: float,
    cohort,
    *,
    map_work=None,
    allele_misread: float = 0.0,
    yield_ctx: PhaseYieldContext | None = None,
    founder_weights: np.ndarray | None = None,
) -> np.ndarray:
    """float64 [S, m]: E(x, j), the summed carrier evidence for allele 1 of every state at the component's released
    sites. X int64 [N, 2, B] (the solve's MAP labels), site_bin int64 [m], alleles int8 [S, m], site_gl float32
    [N, m, 3], excluded bool [N] (kept out of the founder evidence), eps the run's outlier rate and cohort compact
    [N, m, 2] laws, or a source that projects them on demand.

    Each EVIDENCE_CHUNK of sites sums carrier terms in kernels.evidence_terms, in homologue-then-sample order.
    The kernel releases the GIL; ``map_work(function, items)`` (ordered, optional) runs disjoint fixed chunks
    concurrently. When ``yield_ctx`` is supplied, yield-active columns are recomputed in place under the sparse
    ordered read-yield channel (FR10), leaving inactive columns bit-identical."""
    from .kernels import evidence_terms

    S, m = alleles.shape
    out = np.zeros((S, m))
    keep = ~np.asarray(excluded, dtype=bool)
    rows = np.flatnonzero(keep)
    if not len(rows) or not m:
        return out
    has_yield = yield_ctx is not None and yield_ctx.table.n_active > 0
    skip_standard_all = has_yield and yield_ctx.table.n_active == m
    site_slot = yield_ctx.table.site_slot if has_yield else None

    if not skip_standard_all:
        X0, X1 = np.ascontiguousarray(X[rows, 0]), np.ascontiguousarray(X[rows, 1])

        def chunk(lo: int) -> None:
            hi = min(m, lo + EVIDENCE_CHUNK)
            if site_slot is None:
                cols = np.arange(lo, hi)
                gl_sub = site_gl[rows, lo:hi]
                al_sub = np.ascontiguousarray(alleles[:, lo:hi])
                bins = site_bin[lo:hi]
                full_span = True
            else:
                inactive_loc = np.flatnonzero(site_slot[lo:hi] < 0)
                if not len(inactive_loc):
                    return
                if len(inactive_loc) == hi - lo:
                    cols = np.arange(lo, hi)
                    gl_sub = site_gl[rows, lo:hi]
                    al_sub = np.ascontiguousarray(alleles[:, lo:hi])
                    bins = site_bin[lo:hi]
                    full_span = True
                else:
                    cols = lo + inactive_loc
                    gl_sub = site_gl[rows][:, cols]
                    al_sub = np.ascontiguousarray(alleles[:, cols])
                    bins = site_bin[cols]
                    full_span = False
            lg = _robust_log(gl_sub, gather_laws(cohort, cols, rows), eps, allele_misread)
            if founder_weights is not None:
                # Each carrier supplies its clean fraction of the robust log ratio.
                lg *= founder_weights[rows, None, None]
            part = np.zeros((S, len(cols)))
            evidence_terms(
                np.ascontiguousarray(X0[:, bins]),
                np.ascontiguousarray(X1[:, bins]),
                al_sub,
                np.ascontiguousarray(lg),
                part,
            )
            if full_span:
                out[:, lo:hi] = part
            else:
                out[:, cols] = part

        starts = list(range(0, m, EVIDENCE_CHUNK))
        if map_work is None or len(starts) == 1:
            for lo in starts:
                chunk(lo)
        else:
            map_work(chunk, starts)

    if has_yield:
        assert yield_ctx is not None
        active_cols = yield_ctx.table.active_cols
        n_active = len(active_cols)
        err_f, log_e, log_1me, b_alt, b_ref = sample_read_scalars(yield_ctx.error, yield_ctx.het)
        inv_val = float(yield_ctx.inverse)
        bb_lut = _bb_depth_lut(inv_val)
        fw_arr = ro_view(
            np.ascontiguousarray(np.where(excluded, 0.0, 1.0 if founder_weights is None else founder_weights), dtype=np.float64)
        )
        gl_dtype = np.float32 if np.asarray(site_gl).dtype == np.float32 else np.float64
        X0_ro = ro_view(np.ascontiguousarray(X[:, 0, :], dtype=np.int64))
        X1_ro = ro_view(np.ascontiguousarray(X[:, 1, :], dtype=np.int64))
        sb_ro = ro_view(np.ascontiguousarray(site_bin, dtype=np.int64))
        al_ro = ro_view(np.ascontiguousarray(alleles, dtype=np.int8))
        gl_ro = ro_view(np.ascontiguousarray(site_gl, dtype=gl_dtype))
        cnt_ro = ro_view(np.ascontiguousarray(yield_ctx.counts_active, dtype=np.int32))
        corr_ro = ro_view(np.ascontiguousarray(yield_ctx.corrected, dtype=np.float64))
        rho_ro = ro_view(np.ascontiguousarray(yield_ctx.table.state_rho, dtype=np.float64))
        for a0 in range(0, n_active, EVIDENCE_CHUNK):
            a1 = min(n_active, a0 + EVIDENCE_CHUNK)
            sub_cols = active_cols[a0:a1]
            if isinstance(cohort, np.ndarray):
                if cohort.shape[1] == n_active and n_active != m:
                    coh_sub = np.ascontiguousarray(cohort[:, a0:a1], dtype=np.float64)
                else:
                    coh_sub = np.ascontiguousarray(cohort[:, sub_cols], dtype=np.float64)
            else:
                coh_sub = np.ascontiguousarray(gather_laws(cohort, sub_cols), dtype=np.float64)
            if coh_sub.shape[2] == 3:
                coh_sub = np.ascontiguousarray(coh_sub[..., (0, 2)], dtype=np.float64)
            n_tiles = (len(sub_cols) + _YIELD_TILE - 1) // _YIELD_TILE
            with bounded_team(n_tiles):
                _allele_evidence_yield_tiled(
                    out,
                    X0_ro,
                    X1_ro,
                    sb_ro,
                    al_ro,
                    gl_ro,
                    cnt_ro,
                    ro_view(coh_sub),
                    fw_arr,
                    corr_ro,
                    ro_view(np.ascontiguousarray(sub_cols, dtype=np.int64)),
                    np.int64(a0),
                    rho_ro,
                    err_f,
                    log_e,
                    log_1me,
                    b_alt,
                    b_ref,
                    inv_val,
                    bb_lut,
                    float(eps),
                    float(allele_misread),
                )
    return out


def flip_probabilities(evidence: np.ndarray, alleles: np.ndarray, logit_prior: float) -> np.ndarray:
    """float64 [S, m]: capped empirical-Bayes per-copy disagreement with the selected allele [S, m] (-1: 0).
    Evidence [S, m] may have the sample's direct term removed; carrier/panel selection stays conditioned upon."""
    ev = np.where(np.isfinite(evidence), evidence, 0.0)
    p_one = 1.0 / (1.0 + np.exp(-np.clip(logit_prior + ev, -LOGIT_LIMIT, LOGIT_LIMIT)))
    flips = np.where(alleles == 1, 1.0 - p_one, p_one)
    flips = np.minimum(flips, FLIP_CEILING)
    flips[(flips < FLIP_NEGLIGIBLE) | (alleles < 0)] = 0.0
    value = np.ascontiguousarray(flips)
    return value


def own_terms(
    labels: np.ndarray,
    alleles: np.ndarray,
    gl: np.ndarray,
    eps: float,
    excluded: bool,
    evidence: np.ndarray,
    logit_prior: float,
    cohort: np.ndarray,
    allele_misread: float = 0.0,
    *,
    yield_ctx: PhaseYieldContext | None = None,
    sample: int = -1,
    site_slot: np.ndarray | None = None,
    founder_weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """One sample's own pair at the released sites: (own_state int64 [2, m] (-1: none), own_flip float64 [2, m]),
    the labels of its MAP pair (labels int64 [2, m]) whose evidence holds its reads, and their flip probabilities with
    its direct term removed, conditional on the fitted carriers and panel. A founder-excluded sample has none. ``gl``
    [m, 3] is its site likelihood,
    ``eps`` the run's outlier rate, ``evidence`` [S, m] the solve's E, ``cohort`` [m, 3] the sites' cohort genotype
    frequencies. When ``yield_ctx`` and window ``site_slot`` are supplied for a non-corrected sample, yield-active
    sites compute the sample's ordered-yield own terms so subtraction cancels ``patch_allele_evidence_yield`` exactly."""
    m = labels.shape[1]
    state = np.full((2, m), -1, dtype=np.int64)
    flip = np.zeros((2, m))
    if excluded or not m:
        return state, flip
    cols = np.arange(m)
    a0 = alleles[labels[0], cols]
    a1 = alleles[labels[1], cols]
    same = labels[0] == labels[1]
    v0 = (a0 >= 0) & (same | (a1 >= 0))
    v1 = (a1 >= 0) & (a0 >= 0) & ~same
    if (
        yield_ctx is not None
        and sample >= 0
        and site_slot is not None
        and yield_ctx.corrected[sample] < 1.0
    ):
        slot_a = np.asarray(site_slot, dtype=np.int32)
        if bool(np.any(slot_a >= 0)):
            err_c = min(max(float(yield_ctx.error[sample]), _PROB_FLOOR), 1.0 - _PROB_FLOOR)
            log_e_n = math.log(err_c)
            log_1me_n = math.log1p(-err_c)
            b_alt_n, b_ref_n = library_allele_balance(err_c, float(yield_ctx.het[sample]))
            inv_val = float(yield_ctx.inverse)
            e0 = np.zeros(m, dtype=np.float64)
            e1 = np.zeros(m, dtype=np.float64)
            gl_dtype = np.float32 if np.asarray(gl).dtype == np.float32 else np.float64
            _own_terms_yield_fast(
                e0,
                e1,
                ro_view(np.ascontiguousarray(labels[0], dtype=np.int64)),
                ro_view(np.ascontiguousarray(labels[1], dtype=np.int64)),
                ro_view(np.ascontiguousarray(alleles, dtype=np.int8)),
                ro_view(np.ascontiguousarray(gl, dtype=gl_dtype)),
                ro_view(np.ascontiguousarray(yield_ctx.counts_active[sample], dtype=np.int32)),
                ro_view(np.ascontiguousarray(cohort, dtype=np.float64)),
                ro_view(np.ascontiguousarray(slot_a, dtype=np.int32)),
                ro_view(np.ascontiguousarray(yield_ctx.table.state_rho, dtype=np.float64)),
                err_c,
                log_e_n,
                log_1me_n,
                float(b_alt_n),
                float(b_ref_n),
                inv_val,
                1.0 - float(yield_ctx.corrected[sample]),
                _bb_depth_lut(inv_val),
                float(eps),
                float(allele_misread),
            )
        else:
            e0, v0, e1, v1 = _terms(labels[0], labels[1], a0, a1, _robust_log(gl, cohort[..., ::2], eps, allele_misread))
    else:
        e0, v0, e1, v1 = _terms(labels[0], labels[1], a0, a1, _robust_log(gl, cohort[..., ::2], eps, allele_misread))
    for t, (lab, a, e, valid) in enumerate(((labels[0], a0, e0, v0), (labels[1], a1, e1, v1))):
        if not valid.any():
            continue
        state[t, valid] = lab[valid]
        rest = evidence[lab[valid], cols[valid]] - founder_weight * e[valid]
        flip[t, valid] = flip_probabilities(rest[None, :], a[valid][None, :].astype(np.int8), logit_prior)[0]
    return state, flip


__all__ = ["allele_prior", "allele_evidence", "flip_probabilities", "own_terms"]
