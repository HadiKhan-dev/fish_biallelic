"""Sparse site-level emission and gauge-coupled forward-backward kernels for switch-zone refinement.

Breaks up the 36-argument site-zone FB entry points into cohesive Numba-compatible ``NamedTuple`` bundles
(``GaugeGrid``, ``ParentZone``, ``SiteEvidence``, ``GaugeParams``, ``YieldData``, ``GaugeWorkspace``) and
reuses ``science.phase.transitions`` for all 2D factored meiosis/copying steps. Every reduction preserves
exact 0/1 allele-swap symmetry, float64 precision, and automatic linear-to-log fallback parity.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np

from ...core.kernels import kernel, overload_table
from ..shared.observation import misread_ordered, misread_unordered
from ..shared.parameters import YIELD_DIFF_TOLERANCE
from ..shared.yield_loss import _BB_LGAMMA_INV_MIN, betabinom_log_pq, ordered_yield_het_logs
from .parameters import IMPOSSIBLE_LOG_WEIGHT
from .transitions import (
    failure_edge_params,
    guarded_add,
    is_identity_gauge,
    log_rate_slots,
    mix_gauge_log_pair,
    namedtuple_type,
    step_lin_rates_bwd_2d,
    step_lin_rates_fwd_2d,
    step_log_rates_bwd_2d,
    step_log_rates_fwd_2d,
)

NEG = IMPOSSIBLE_LOG_WEIGHT
_NEG_GUARD = -1e290
# Whenever every 2-slot transition entry exceeds _LINEAR_TAU_FLOOR (1e-80), any state that underflows below
# 1e-324 (~exp(-745)) is strictly dominated by a 1-step transition from the peak state by >550 nats (>1e238x).
# Otherwise the kernel transparently dispatches to the exact O(W * n0 * n1) log-space fallback.
_LINEAR_TAU_FLOOR = 1e-80
_LINEAR_Z_FLOOR = 1e-250
_CHECKPOINT_STRIDE = 512


class ParentZone(NamedTuple):
    """Per-site parent homologue marginals ``[W, S]`` (empty when the slot is unlinked)."""

    p0_h0: Any
    p0_h1: Any
    p1_h0: Any
    p1_h1: Any


class SiteEvidence(NamedTuple):
    """Per-site zone alleles, panel flip rates, LOSO own-state masks, GLs, cohort dosages, and tempering."""

    alleles: Any
    flips: Any
    own_state: Any
    own_flip: Any
    gl: Any
    cohort: Any
    temper: Any


class GaugeGrid(NamedTuple):
    """Zone slot kinds, log boundary messages ``[n0, n1, G]``, and optional descendant/gauge factors."""

    kind0: Any
    kind1: Any
    init_log_g: Any
    end_log_g: Any
    child_em_site: Any
    sb_local: Any
    tg_site: Any


class GaugeParams(NamedTuple):
    """Per-edge transition vectors, failure chain parameters, destination log-law, and emission rates."""

    r_site: Any
    rho_site: Any
    d_site: Any
    failure_rate: Any
    failure_length: Any
    ldest: Any
    eps_em: Any
    allele_misread: Any


class YieldData(NamedTuple):
    """Read-only sparse FR10 yield-loss arrays and library error/balance scalars for one sample/zone."""

    slot: Any
    rho: Any
    counts: Any
    err: Any
    log_e: Any
    log_1me: Any
    b_alt: Any
    b_ref: Any
    inv: Any
    clean_weight: float = 1.0


class EmScratch(NamedTuple):
    """Reusable per-zone scratch buffers for ``site_em_tile`` and ``_site_em_ratios``."""

    rat: Any
    row0: Any
    row1: Any
    flip_loc: Any


class GaugeWorkspace(NamedTuple):
    """Reusable per-zone scratch buffers for factored linear and log forward-backward steps."""

    tmp_2d: Any
    ap_tmp: Any
    col_a: Any
    col_b: Any
    c_step: Any


_PARENT_T = namedtuple_type(ParentZone, "f64[2]*4")
_EV_T = namedtuple_type(SiteEvidence, "i8[2], f64[2], i64[2], f64[2], f32[2], f64[2], f64[1]")
_GRID_T = namedtuple_type(GaugeGrid, "i64*2, f64[3]*2, f64[4], i64[1], f64[3]")
_PARAMS_T = namedtuple_type(GaugeParams, "f64[1]*3, f64*2, f64[1], f64*2")
_YIELD_T = namedtuple_type(YieldData, "i32[1]:ro, f64[2]:ro, i32[2]:ro, f64*7")
_EM_SCR_T = namedtuple_type(EmScratch, "f64[2], f64[1]*3")
_WS_T = namedtuple_type(GaugeWorkspace, "f64[2], f64[3], f64[1]*3")

_OVERLOADS = overload_table(
    {
        "_is_flat_gl": "f64*3",
        "_gl_info_weight": "f64*3",
        "_site_pair_ratio": "i8, i8, f64*14",
        "_alloc_em_scratch": "i64",
        "_alloc_gauge_workspace": "i64*3",
        "_site_em_ratios": "EM_SCR, i64, EV, f64*3, YLD",
        "_fill_free_lookup": "f64[2]*2, i8[2], f64[1], i64*4, f64*6, b",
        "_fill_parent_ratios": "f64[2]*2, f64[1]*2, i64*4, PAR, f64",
        "_site_em_tile_core": "f64[2], EM_SCR, i64*3, PAR, EV, f64*3, YLD, b",
        "site_em_tile_log": "f64[2], EM_SCR, i64*3, PAR, EV, f64*3, YLD",
        "_min_slot_rate": "i64*2, f64*5",
        "_check_linear_safe": "f64[1]*3, i64*2, f64*2, f64[1]*2",
        "_zero_slice_2d": "f64[3], i64",
        "_log_entry": "f64*2, b",
        "_log_apply_em_gauge": "f64[3]*2, f64[2], b*2, f64[4], i64",
        "_log_step_gauge": "f64[3]*2, WS, GRID, PARAMS, i64, b*2",
        "_lin_step_gauge": "f64[3], f64[1], f64[3], f64[1], WS, GRID, PARAMS, f64[1], i64, b*2",
        "_lin_apply_em_gauge": "f64[3], f64[1], f64[3], f64[1], f64[2], f64, b*3, f64[4], i64",
        "_norm_log_boundary_gauge": "f64[3], f64[2], b*2, f64[4], i64, f64[3], f64[1]",
        "_combine_log_post_gauge": "f64[4], f64[1], i64, f64[3], f64[1], b, f64[3], f64[1], b, b, f64[4], i64",
        "_normalize_boundary_3d": "f64[3], f64[1], b",
        "_site_zone_fb_gauge_log_core": "GRID, PAR, EV, PARAMS, YLD, b, b",
        "site_zone_fb_gauge_log": "GRID, PAR, EV, PARAMS, YLD, b",
        "_site_zone_fb_gauge_core": "GRID, PAR, EV, PARAMS, YLD, b, b",
        "site_zone_fb_gauge": "GRID, PAR, EV, PARAMS, YLD, b",
        "site_zone_fb_gauge_with_next": "GRID, PAR, EV, PARAMS, YLD, b",
        "_site_zone_fb_fwd_chunk_log": "GRID, PAR, EV, PARAMS, YLD",
        "site_zone_fb_fwd_chunk": "GRID, PAR, EV, PARAMS, YLD",
        "_site_zone_fb_bwd_chunk_log": "GRID, PAR, EV, PARAMS, YLD",
        "site_zone_fb_bwd_chunk": "GRID, PAR, EV, PARAMS, YLD",
    },
    PAR=_PARENT_T,
    EV=_EV_T,
    GRID=_GRID_T,
    PARAMS=_PARAMS_T,
    YLD=_YIELD_T,
    EM_SCR=_EM_SCR_T,
    WS=_WS_T,
)


@kernel(overloads=_OVERLOADS["_is_flat_gl"], cache=True, inline="always", nogil=True)
def _is_flat_gl(g0, g1, g2):
    """Symmetric relative-spread test for flat/unobserved float32 genotype likelihoods (robust to float32 rounding)."""
    hi = g0 if g0 >= g1 else g1
    if g2 > hi:
        hi = g2
    lo = g0 if g0 <= g1 else g1
    if g2 < lo:
        lo = g2
    return hi <= 0.0 or (hi - lo) <= 1e-6 * hi


@kernel(overloads=_OVERLOADS["_gl_info_weight"], cache=True, inline="always", nogil=True)
def _gl_info_weight(g0, g1, g2):
    """C^1 smooth site-information weight in [0, 1] replacing binary _is_flat_gl in read_sharing_temper (D10-16).

    Returns 0.0 for flat/unobserved GLs (relative spread <= 1e-6), 1.0 for informative GLs (relative spread >= 1e-3),
    and a cubic smoothstep in between; strictly 0/1 REF/ALT swap invariant.
    """
    hi = g0 if g0 >= g1 else g1
    if g2 > hi:
        hi = g2
    if not (hi > 0.0):
        return 0.0
    lo = g0 if g0 <= g1 else g1
    if g2 < lo:
        lo = g2
    spread = (hi - lo) / hi
    if spread <= 1e-6:
        return 0.0
    if spread >= 1e-3:
        return 1.0
    u = (spread - 1e-6) / (1e-3 - 1e-6)
    return u * u * (3.0 - 2.0 * u)


@kernel(overloads=_OVERLOADS["_alloc_em_scratch"], cache=True, inline="always", nogil=True)
def _alloc_em_scratch(S):
    """Allocate reusable per-zone scratch arrays for site-emission ratio evaluation."""
    return EmScratch(
        np.empty((S, S), dtype=np.float64),
        np.empty(S, dtype=np.float64),
        np.empty(S, dtype=np.float64),
        np.empty(S, dtype=np.float64),
    )


@kernel(overloads=_OVERLOADS["_alloc_gauge_workspace"], cache=True, inline="always", nogil=True)
def _alloc_gauge_workspace(G, n0, n1):
    """Allocate reusable per-zone scratch arrays for factored linear and log gauge transitions."""
    return GaugeWorkspace(
        np.empty((n0, n1), dtype=np.float64),
        np.zeros((G, n0, n1), dtype=np.float64),
        np.empty(n1, dtype=np.float64),
        np.empty(n1, dtype=np.float64),
        np.full(G, NEG, dtype=np.float64),
    )


@kernel(overloads=_OVERLOADS["_site_pair_ratio"], cache=True, inline="always", nogil=True)
def _site_pair_ratio(
    ax, ay, dx, dy, g0s, g1s, g2s, t0s, t1s, t2s, pi0, pi1, bg_s, a_keep, e_dep, allele_misread
):
    """Centred linear site likelihood ratio ``L(ax, ay) / bg_s`` on normalized GLs; strictly 0/1-swap symmetric."""
    if ax < 0 or ay < 0:
        return 1.0
    f0x = (1.0 - dx) if ax == 0 else dx
    f1x = dx if ax == 0 else (1.0 - dx)
    f0y = (1.0 - dy) if ay == 0 else dy
    f1y = dy if ay == 0 else (1.0 - dy)
    h00 = a_keep * f0x + e_dep * pi0
    h01 = a_keep * f1x + e_dep * pi1
    h10 = a_keep * f0y + e_dep * pi0
    h11 = a_keep * f1y + e_dep * pi1
    if allele_misread == 0.0:
        val = (h00 * h10 * g0s + h01 * h11 * g2s) + (h00 * h11 + h01 * h10) * g1s
    else:
        aa = a_keep * a_keep
        l00 = aa * f0x * f0y
        l01 = aa * f0x * f1y
        l10 = aa * f1x * f0y
        l11 = aa * f1x * f1y
        term0 = l00 * t0s + (h00 * h10 - l00) * g0s
        term2 = l11 * t2s + (h01 * h11 - l11) * g2s
        l_het = l01 + l10
        term1 = l_het * t1s + ((h00 * h11 + h01 * h10) - l_het) * g1s
        val = (term0 + term2) + term1
    return val / bg_s if val > 0.0 else 0.0


@kernel(overloads=_OVERLOADS["_site_em_ratios"], cache=True, nogil=True)
def _site_em_ratios(em_scr, i, ev, a_keep, e_dep, allele_misread, yld):
    """Fill ``em_scr.rat[S, S]`` with centred linear site likelihood ratios and return ``(flat, use_yield, r00, r01, r11)``."""
    rat_scratch, flip_loc = em_scr.rat, em_scr.flip_loc
    alleles_z, flips_z, own_state_z, own_flip_z, gl_z, cohort_z = (
        ev.alleles, ev.flips, ev.own_state, ev.own_flip, ev.gl, ev.cohort
    )
    y_slot_z, y_rho, y_counts = yld.slot, yld.rho, yld.counts
    slot = y_slot_z[i] if len(y_slot_z) > 0 else np.int32(-1)
    ref = np.int64(0)
    alt = np.int64(0)
    dp = np.int64(0)
    use_yield = False
    if slot >= 0:
        ref = np.int64(y_counts[slot, 0])
        alt = np.int64(y_counts[slot, 1])
        dp = ref + alt
        if dp > 0:
            use_yield = True

    g0 = float(gl_z[i, 0])
    g1 = float(gl_z[i, 1])
    g2 = float(gl_z[i, 2])
    if not use_yield and _is_flat_gl(g0, g1, g2):
        return True, False, 1.0, 1.0, 1.0

    S = alleles_z.shape[0]
    n_uniq = 0
    rho_spread = 0.0
    if use_yield:
        uniq_rho = np.empty(S, dtype=np.float64)
        rho_id = np.empty(S, dtype=np.int32)
        r_min = y_rho[0, slot]
        r_max = r_min
        for x in range(S):
            rx = y_rho[x, slot]
            if rx < r_min:
                r_min = rx
            if rx > r_max:
                r_max = rx
            found = -1
            for u in range(n_uniq):
                if uniq_rho[u] == rx:
                    found = u
                    break
            if found < 0:
                found = n_uniq
                uniq_rho[n_uniq] = rx
                n_uniq += 1
            rho_id[x] = found
        rho_spread = r_max - r_min
        if n_uniq <= 1 or rho_spread <= YIELD_DIFF_TOLERANCE:
            use_yield = False
            if _is_flat_gl(g0, g1, g2):
                return True, False, 1.0, 1.0, 1.0

    q0, q1, q2 = cohort_z[i, 0], cohort_z[i, 1], cohort_z[i, 2]
    pi0 = q0 + 0.5 * q1
    pi1 = q2 + 0.5 * q1

    g_max = g0 if g0 >= g1 else g1
    if g2 > g_max:
        g_max = g2
    if g_max > 0.0:
        inv_gm = 1.0 / g_max
        g0s, g1s, g2s = g0 * inv_gm, g1 * inv_gm, g2 * inv_gm
    else:
        g0s = g1s = g2s = 1.0
    bg_s = (q0 * g0s + q2 * g2s) + q1 * g1s
    if bg_s <= 1e-300:
        bg_s = 1e-300
    t0s, t1s, t2s = misread_unordered(g0s, g1s, g2s, allele_misread)
    inv_bg_s = 1.0 / bg_s

    al_loc = np.empty(S, dtype=np.int8)
    any_flip = False
    for s in range(S):
        al_loc[s] = alleles_z[s, i]
        fs = flips_z[s, i]
        flip_loc[s] = fs
        if fs != 0.0:
            any_flip = True
    for k in range(2):
        os_k = own_state_z[k, i]
        if os_k >= 0:
            fk = own_flip_z[k, i]
            flip_loc[os_k] = fk
            if fk != 0.0:
                any_flip = True

    r_00 = r_01 = r_11 = 1.0
    if not use_yield:
        # Precompute the 3 zero-flip allele-pair ratios once per site (covers >95% of founder pairs).
        r_00 = _site_pair_ratio(
            np.int8(0), np.int8(0), 0.0, 0.0, g0s, g1s, g2s, t0s, t1s, t2s, pi0, pi1, bg_s, a_keep, e_dep, allele_misread
        )
        r_01 = _site_pair_ratio(
            np.int8(0), np.int8(1), 0.0, 0.0, g0s, g1s, g2s, t0s, t1s, t2s, pi0, pi1, bg_s, a_keep, e_dep, allele_misread
        )
        r_11 = _site_pair_ratio(
            np.int8(1), np.int8(1), 0.0, 0.0, g0s, g1s, g2s, t0s, t1s, t2s, pi0, pi1, bg_s, a_keep, e_dep, allele_misread
        )
        if not any_flip:
            for x in range(S):
                ax = al_loc[x]
                if ax < 0:
                    for y in range(x, S):
                        rat_scratch[x, y] = 1.0
                        rat_scratch[y, x] = 1.0
                elif ax == 0:
                    rat_scratch[x, x] = r_00
                    for y in range(x + 1, S):
                        ay = al_loc[y]
                        r_xy = r_00 if ay == 0 else (r_01 if ay == 1 else 1.0)
                        rat_scratch[x, y] = r_xy
                        rat_scratch[y, x] = r_xy
                else:
                    rat_scratch[x, x] = r_11
                    for y in range(x + 1, S):
                        ay = al_loc[y]
                        r_xy = r_01 if ay == 0 else (r_11 if ay == 1 else 1.0)
                        rat_scratch[x, y] = r_xy
                        rat_scratch[y, x] = r_xy
        else:
            f0_loc = np.empty(S, dtype=np.float64)
            f1_loc = np.empty(S, dtype=np.float64)
            h0_loc = np.empty(S, dtype=np.float64)
            h1_loc = np.empty(S, dtype=np.float64)
            e_pi0 = e_dep * pi0
            e_pi1 = e_dep * pi1
            for s in range(S):
                ax = al_loc[s]
                if ax >= 0:
                    dx = flip_loc[s]
                    f0 = (1.0 - dx) if ax == 0 else dx
                    f1 = dx if ax == 0 else (1.0 - dx)
                    f0_loc[s] = f0
                    f1_loc[s] = f1
                    h0_loc[s] = a_keep * f0 + e_pi0
                    h1_loc[s] = a_keep * f1 + e_pi1
                else:
                    f0_loc[s] = 0.0
                    f1_loc[s] = 0.0
                    h0_loc[s] = 0.0
                    h1_loc[s] = 0.0
            aa = a_keep * a_keep
            has_misread = allele_misread != 0.0
            for x in range(S):
                ax = al_loc[x]
                if ax < 0:
                    for y in range(x, S):
                        rat_scratch[x, y] = 1.0
                        rat_scratch[y, x] = 1.0
                    continue
                dx = flip_loc[x]
                h00 = h0_loc[x]
                h01 = h1_loc[x]
                if not has_misread:
                    c0 = h00 * g0s
                    c1 = h01 * g2s
                    c0_1 = h00 * g1s
                    c1_1 = h01 * g1s
                    for y in range(x, S):
                        ay = al_loc[y]
                        if ay < 0:
                            r_xy = 1.0
                        elif dx == 0.0 and flip_loc[y] == 0.0:
                            r_xy = r_00 if (ax == 0 and ay == 0) else (r_11 if (ax == 1 and ay == 1) else r_01)
                        else:
                            h10 = h0_loc[y]
                            h11 = h1_loc[y]
                            val = (c0 * h10 + c1 * h11) + (c0_1 * h11 + c1_1 * h10)
                            r_xy = val * inv_bg_s if val > 0.0 else 0.0
                        rat_scratch[x, y] = r_xy
                        rat_scratch[y, x] = r_xy
                else:
                    aa_f0x = aa * f0_loc[x]
                    aa_f1x = aa * f1_loc[x]
                    for y in range(x, S):
                        ay = al_loc[y]
                        if ay < 0:
                            r_xy = 1.0
                        elif dx == 0.0 and flip_loc[y] == 0.0:
                            r_xy = r_00 if (ax == 0 and ay == 0) else (r_11 if (ax == 1 and ay == 1) else r_01)
                        else:
                            f0y = f0_loc[y]
                            f1y = f1_loc[y]
                            h10 = h0_loc[y]
                            h11 = h1_loc[y]
                            l00 = aa_f0x * f0y
                            l01 = aa_f0x * f1y
                            l10 = aa_f1x * f0y
                            l11 = aa_f1x * f1y
                            term0 = l00 * t0s + (h00 * h10 - l00) * g0s
                            term2 = l11 * t2s + (h01 * h11 - l11) * g2s
                            l_het = l01 + l10
                            term1 = l_het * t1s + ((h00 * h11 + h01 * h10) - l_het) * g1s
                            val = (term0 + term2) + term1
                            r_xy = val * inv_bg_s if val > 0.0 else 0.0
                        rat_scratch[x, y] = r_xy
                        rat_scratch[y, x] = r_xy
    else:
        # C^1 smoothstep log-linear transition between normalized VCF GLs (rho_spread <= YIELD_DIFF_TOLERANCE)
        # and exact ordered Beta-Binomial yield likelihoods (rho_spread >= 10 * YIELD_DIFF_TOLERANCE), matching
        # science.shared.yield_loss (D10-15) and preserving exact hemizygous continuity at rx = 0, ry > 0.
        if rho_spread >= 10.0 * YIELD_DIFF_TOLERANCE:
            w_y = 1.0
        else:
            u_y = (rho_spread - YIELD_DIFF_TOLERANCE) / (9.0 * YIELD_DIFF_TOLERANCE)
            w_y = u_y * u_y * (3.0 - 2.0 * u_y)
        w_y *= yld.clean_weight
        y_err, y_b_alt, y_b_ref, y_inv = yld.err, yld.b_alt, yld.b_ref, yld.inv
        use_lgamma = y_inv >= _BB_LGAMMA_INV_MIN
        conc = 1.0 / y_inv if use_lgamma else 0.0
        bb_depth = (math.lgamma(conc) - math.lgamma(dp + conc)) if use_lgamma else 0.0
        one_me = 1.0 - y_err
        l00 = alt * yld.log_e + ref * yld.log_1me
        l11 = ref * yld.log_e + alt * yld.log_1me
        l_eq = betabinom_log_pq(
            alt, ref, y_b_alt * one_me + y_b_ref * y_err, y_b_ref * one_me + y_b_alt * y_err, y_inv, conc, bb_depth
        )
        l_top = l00 if l00 >= l11 else l11
        if l_eq > l_top:
            l_top = l_eq
        l01_tab = np.empty((n_uniq, n_uniq), dtype=np.float64)
        l10_tab = np.empty((n_uniq, n_uniq), dtype=np.float64)
        for ux in range(n_uniq):
            rx = uniq_rho[ux]
            l01_tab[ux, ux] = l_eq
            l10_tab[ux, ux] = l_eq
            for uy in range(ux + 1, n_uniq):
                ry = uniq_rho[uy]
                l10_v, l01_v = ordered_yield_het_logs(
                    alt, ref, y_err, one_me, y_b_alt, y_b_ref, y_inv, conc, bb_depth, rx, ry
                )
                l01_tab[ux, uy] = l01_v
                l10_tab[ux, uy] = l10_v
                l01_tab[uy, ux] = l10_v
                l10_tab[uy, ux] = l01_v
                if l01_v > l_top:
                    l_top = l01_v
                if l10_v > l_top:
                    l_top = l10_v
        g01_tab = np.empty((n_uniq, n_uniq), dtype=np.float64)
        g10_tab = np.empty((n_uniq, n_uniq), dtype=np.float64)
        if w_y >= 1.0:
            g00_c = math.exp(l00 - l_top)
            g11_c = math.exp(l11 - l_top)
            g_eq_c = math.exp(l_eq - l_top)
            for ux in range(n_uniq):
                for uy in range(n_uniq):
                    g01_tab[ux, uy] = math.exp(l01_tab[ux, uy] - l_top)
                    g10_tab[ux, uy] = math.exp(l10_tab[ux, uy] - l_top)
        else:
            lg0 = math.log(g0s if g0s > 1e-300 else 1e-300)
            lg1 = math.log(g1s if g1s > 1e-300 else 1e-300)
            lg2 = math.log(g2s if g2s > 1e-300 else 1e-300)
            one_mw = 1.0 - w_y
            m00 = one_mw * lg0 + w_y * (l00 - l_top)
            m11 = one_mw * lg2 + w_y * (l11 - l_top)
            m_eq = one_mw * lg1 + w_y * (l_eq - l_top)
            m_top = m00 if m00 >= m11 else m11
            if m_eq > m_top:
                m_top = m_eq
            for ux in range(n_uniq):
                for uy in range(n_uniq):
                    v01 = one_mw * lg1 + w_y * (l01_tab[ux, uy] - l_top)
                    v10 = one_mw * lg1 + w_y * (l10_tab[ux, uy] - l_top)
                    l01_tab[ux, uy] = v01
                    l10_tab[ux, uy] = v10
                    if v01 > m_top:
                        m_top = v01
                    if v10 > m_top:
                        m_top = v10
            g00_c = math.exp(m00 - m_top)
            g11_c = math.exp(m11 - m_top)
            g_eq_c = math.exp(m_eq - m_top)
            for ux in range(n_uniq):
                for uy in range(n_uniq):
                    g01_tab[ux, uy] = math.exp(l01_tab[ux, uy] - m_top)
                    g10_tab[ux, uy] = math.exp(l10_tab[ux, uy] - m_top)
        bg_c = (q0 * g00_c + q2 * g11_c) + q1 * g_eq_c
        if bg_c <= 1e-250:
            bg_c = 1e-250
        inv_bg_c = 1.0 / bg_c
        aa = a_keep * a_keep
        for x in range(S):
            ax = alleles_z[x, i]
            dx = flip_loc[x]
            ux = rho_id[x]
            if ax >= 0:
                f0x = (1.0 - dx) if ax == 0 else dx
                f1x = dx if ax == 0 else (1.0 - dx)
                h00 = a_keep * f0x + e_dep * pi0
                h01 = a_keep * f1x + e_dep * pi1
            else:
                f0x = f1x = h00 = h01 = 0.0
            for y in range(S):
                ay = alleles_z[y, i]
                if ax < 0 or ay < 0:
                    rat_scratch[x, y] = 1.0
                    continue
                dy = flip_loc[y]
                uy = rho_id[y]
                gy01 = g01_tab[ux, uy]
                gy10 = g10_tab[ux, uy]
                f0y = (1.0 - dy) if ay == 0 else dy
                f1y = dy if ay == 0 else (1.0 - dy)
                h10 = a_keep * f0y + e_dep * pi0
                h11 = a_keep * f1y + e_dep * pi1
                if allele_misread == 0.0:
                    val_xy = (h00 * h10 * g00_c + h01 * h11 * g11_c) + (h00 * h11 * gy01 + h01 * h10 * gy10)
                else:
                    c00, c01, c10, c11 = misread_ordered(g00_c, gy01, gy10, g11_c, allele_misread)
                    l00_p = aa * f0x * f0y
                    l01_p = aa * f0x * f1y
                    l10_p = aa * f1x * f0y
                    l11_p = aa * f1x * f1y
                    w00 = l00_p * c00 + (h00 * h10 - l00_p) * g00_c
                    w01 = l01_p * c01 + (h00 * h11 - l01_p) * gy01
                    w10 = l10_p * c10 + (h01 * h10 - l10_p) * gy10
                    w11 = l11_p * c11 + (h01 * h11 - l11_p) * g11_c
                    val_xy = (w00 + w11) + (w01 + w10)
                rat_scratch[x, y] = val_xy * inv_bg_c if val_xy > 0.0 else 0.0
    return False, use_yield, r_00, r_01, r_11


@kernel(overloads=_OVERLOADS["_fill_free_lookup"], cache=True, inline="always", nogil=True)
def _fill_free_lookup(out, rat, alleles_z, flip_loc, i, S, off0, off1, v_unk, v_00, v_01, v_11, inv_t, inv_rmax, linear):
    """Fill the symmetric ``[S, S]`` free block using the 4 cached zero-flip values (skips ``log``/``pow`` on >95% cells)."""
    for x in range(S):
        ax = alleles_z[x, i]
        dx = flip_loc[x]
        if ax < 0:
            out[off0 + x, off1 + x] = v_unk
        elif dx == 0.0:
            out[off0 + x, off1 + x] = v_00 if ax == 0 else v_11
        else:
            r = rat[x, x]
            if r < 1e-300:
                r = 1e-300
            out[off0 + x, off1 + x] = math.pow(r * inv_rmax, inv_t) if linear else math.log(r) * inv_t
        for y in range(x + 1, S):
            ay = alleles_z[y, i]
            dy = flip_loc[y]
            if ax < 0 or ay < 0:
                val = v_unk
            elif dx == 0.0 and dy == 0.0:
                val = v_00 if (ax == 0 and ay == 0) else (v_11 if (ax == 1 and ay == 1) else v_01)
            else:
                r = rat[x, y]
                if r < 1e-300:
                    r = 1e-300
                val = math.pow(r * inv_rmax, inv_t) if linear else math.log(r) * inv_t
            out[off0 + x, off1 + y] = val
            out[off0 + y, off1 + x] = val


@kernel(overloads=_OVERLOADS["_fill_parent_ratios"], cache=True, inline="always", nogil=True)
def _fill_parent_ratios(out, rat, row0, row1, i, kind0, kind1, S, parents, r_max):
    """Contract ``rat[S, S]`` with soft parent homologue marginals into the floored border of ``out``; return updated ``r_max``."""
    p0_h0, p0_h1, p1_h0, p1_h1 = parents.p0_h0, parents.p0_h1, parents.p1_h0, parents.p1_h1
    off0 = 2 if kind0 == 1 else 0
    off1 = 2 if kind1 == 1 else 0
    if kind0 == 1:
        for y in range(S):
            row0[y] = 0.0
            row1[y] = 0.0
        for x in range(S):
            w0 = p0_h0[i, x]
            w1 = p0_h1[i, x]
            if w0 != 0.0 or w1 != 0.0:
                for y in range(S):
                    rxy = rat[x, y]
                    row0[y] += w0 * rxy
                    row1[y] += w1 * rxy
        for y in range(S):
            v0 = row0[y] if row0[y] > 1e-300 else 1e-300
            v1 = row1[y] if row1[y] > 1e-300 else 1e-300
            out[0, off1 + y] = v0
            out[1, off1 + y] = v1
            if v0 > r_max:
                r_max = v0
            if v1 > r_max:
                r_max = v1
    if kind1 == 1:
        for x in range(S):
            c0 = 0.0
            c1 = 0.0
            for y in range(S):
                rxy = rat[x, y]
                c0 += rxy * p1_h0[i, y]
                c1 += rxy * p1_h1[i, y]
            v0 = c0 if c0 > 1e-300 else 1e-300
            v1 = c1 if c1 > 1e-300 else 1e-300
            out[off0 + x, 0] = v0
            out[off0 + x, 1] = v1
            if v0 > r_max:
                r_max = v0
            if v1 > r_max:
                r_max = v1
    if kind0 == 1 and kind1 == 1:
        m00 = m01 = m10 = m11 = 0.0
        for y in range(S):
            r0y = row0[y]
            r1y = row1[y]
            q0y = p1_h0[i, y]
            q1y = p1_h1[i, y]
            m00 += r0y * q0y
            m01 += r0y * q1y
            m10 += r1y * q0y
            m11 += r1y * q1y
        for idx0 in range(2):
            for idx1 in range(2):
                mv = m00 if (idx0 == 0 and idx1 == 0) else (m01 if idx0 == 0 else (m10 if idx1 == 0 else m11))
                if mv < 1e-300:
                    mv = 1e-300
                out[idx0, idx1] = mv
                if mv > r_max:
                    r_max = mv
    return r_max


@kernel(overloads=_OVERLOADS["_site_em_tile_core"], cache=True, nogil=True)
def _site_em_tile_core(out, em_scr, i, kind0, kind1, parents, ev, a_keep, e_dep, allele_misread, yld, linear):
    """Fill ``out[n0, n1]`` with tempered log emissions (``linear=False``) or peak-normalized linear weights (``linear=True``).

    Returns ``(flat, em_max)`` where ``em_max`` is ``0.0`` in log mode and ``log(R_max) * inv_t`` in linear mode.
    """
    flat, use_yield, r_00, r_01, r_11 = _site_em_ratios(em_scr, i, ev, a_keep, e_dep, allele_misread, yld)
    if flat:
        return True, 0.0

    S = ev.alleles.shape[0]
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    inv_t = 1.0 / max(1.0, ev.temper[i])
    off0 = 2 if kind0 == 1 else 0
    off1 = 2 if kind1 == 1 else 0
    rat = em_scr.rat

    if not linear:
        if not use_yield:
            l_00 = math.log(r_00 if r_00 > 1e-300 else 1e-300) * inv_t
            l_01 = math.log(r_01 if r_01 > 1e-300 else 1e-300) * inv_t
            l_11 = math.log(r_11 if r_11 > 1e-300 else 1e-300) * inv_t
            _fill_free_lookup(out, rat, ev.alleles, em_scr.flip_loc, i, S, off0, off1, 0.0, l_00, l_01, l_11, inv_t, 1.0, False)
        else:
            for x in range(S):
                s0 = off0 + x
                for y in range(S):
                    r = rat[x, y]
                    out[s0, off1 + y] = math.log(r if r > 1e-300 else 1e-300) * inv_t
        if kind0 == 1 or kind1 == 1:
            _fill_parent_ratios(out, rat, em_scr.row0, em_scr.row1, i, kind0, kind1, S, parents, 1e-300)
            if kind0 == 1:
                for s1 in range(n1):
                    out[0, s1] = math.log(out[0, s1]) * inv_t
                    out[1, s1] = math.log(out[1, s1]) * inv_t
            if kind1 == 1:
                for s0 in range(off0, n0):
                    out[s0, 0] = math.log(out[s0, 0]) * inv_t
                    out[s0, 1] = math.log(out[s0, 1]) * inv_t
        return False, 0.0

    r_max = 1e-300
    for x in range(S):
        for y in range(S):
            r = rat[x, y]
            if r > r_max:
                r_max = r
    if kind0 == 1 or kind1 == 1:
        r_max = _fill_parent_ratios(out, rat, em_scr.row0, em_scr.row1, i, kind0, kind1, S, parents, r_max)
    if not math.isfinite(r_max) or r_max <= 0.0:
        return False, NEG
    inv_rmax = 1.0 / r_max
    if inv_t == 1.0:
        for x in range(S):
            s0 = off0 + x
            for y in range(S):
                r = rat[x, y]
                out[s0, off1 + y] = (r if r > 1e-300 else 1e-300) * inv_rmax
        if kind0 == 1:
            for s1 in range(n1):
                out[0, s1] *= inv_rmax
                out[1, s1] *= inv_rmax
        if kind1 == 1:
            for s0 in range(off0, n0):
                out[s0, 0] *= inv_rmax
                out[s0, 1] *= inv_rmax
    elif not use_yield:
        w_unk = math.pow(inv_rmax, inv_t)
        w_00 = math.pow((r_00 if r_00 > 1e-300 else 1e-300) * inv_rmax, inv_t)
        w_01 = math.pow((r_01 if r_01 > 1e-300 else 1e-300) * inv_rmax, inv_t)
        w_11 = math.pow((r_11 if r_11 > 1e-300 else 1e-300) * inv_rmax, inv_t)
        _fill_free_lookup(out, rat, ev.alleles, em_scr.flip_loc, i, S, off0, off1, w_unk, w_00, w_01, w_11, inv_t, inv_rmax, True)
        if kind0 == 1:
            for s1 in range(n1):
                out[0, s1] = math.pow(out[0, s1] * inv_rmax, inv_t)
                out[1, s1] = math.pow(out[1, s1] * inv_rmax, inv_t)
        if kind1 == 1:
            for s0 in range(off0, n0):
                out[s0, 0] = math.pow(out[s0, 0] * inv_rmax, inv_t)
                out[s0, 1] = math.pow(out[s0, 1] * inv_rmax, inv_t)
    else:
        for x in range(S):
            s0 = off0 + x
            for y in range(S):
                r = rat[x, y]
                out[s0, off1 + y] = math.pow((r if r > 1e-300 else 1e-300) * inv_rmax, inv_t)
        if kind0 == 1:
            for s1 in range(n1):
                out[0, s1] = math.pow(out[0, s1] * inv_rmax, inv_t)
                out[1, s1] = math.pow(out[1, s1] * inv_rmax, inv_t)
        if kind1 == 1:
            for s0 in range(off0, n0):
                out[s0, 0] = math.pow(out[s0, 0] * inv_rmax, inv_t)
                out[s0, 1] = math.pow(out[s0, 1] * inv_rmax, inv_t)
    return False, math.log(r_max) * inv_t


@kernel(overloads=_OVERLOADS["site_em_tile_log"], cache=True, nogil=True)
def site_em_tile_log(out, em_scr, i, kind0, kind1, parents, ev, a_keep, e_dep, allele_misread, yld):
    """Standalone log-emission tile entry point returning True iff site ``i`` is completely flat."""
    flat, _ = _site_em_tile_core(out, em_scr, i, kind0, kind1, parents, ev, a_keep, e_dep, allele_misread, yld, np.bool_(False))
    return flat


@kernel(overloads=_OVERLOADS["_min_slot_rate"], cache=True, inline="always", nogil=True)
def _min_slot_rate(kind, S, r_e, rho_e, a_e, b_e, min_pi):
    """Minimum single-slot linear transition probability on one site edge."""
    free_min = min(1.0 - rho_e + rho_e * min_pi, rho_e * min_pi)
    if kind == 0:
        return free_min if S > 1 else 1.0
    return min((1.0 - a_e) * min(1.0 - r_e, r_e), a_e * min_pi, 0.5 * b_e, (1.0 - b_e) * free_min)


@kernel(overloads=_OVERLOADS["_check_linear_safe"], cache=True, nogil=True)
def _check_linear_safe(r_site, rho_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, pi):
    """Fill destination probabilities ``pi`` and verify every edge stays safely above ``_LINEAR_TAU_FLOOR``."""
    S = len(ldest)
    min_pi = 1.0
    for l in range(S):
        if ldest[l] > _NEG_GUARD:
            p = math.exp(ldest[l])
            pi[l] = p
            if p < min_pi:
                min_pi = p
        else:
            pi[l] = 0.0
            return False
    if not math.isfinite(min_pi) or min_pi <= 0.0:
        return False
    linked = kind0 == 1 or kind1 == 1
    for e in range(len(r_site)):
        r_e = r_site[e]
        rho_e = rho_site[e]
        if not (0.0 < rho_e <= 1.0):
            return False
        if linked and not (0.0 < r_e <= 1.0):
            return False
        a_e = b_e = 0.0
        if linked:
            a_e, b_e = failure_edge_params(d_site[e], failure_rate, failure_length)
        t0_min = _min_slot_rate(kind0, S, r_e, rho_e, a_e, b_e, min_pi)
        t1_min = _min_slot_rate(kind1, S, r_e, rho_e, a_e, b_e, min_pi)
        if not math.isfinite(t0_min * t1_min) or t0_min * t1_min < _LINEAR_TAU_FLOOR:
            return False
    return True


@kernel(overloads=_OVERLOADS["_zero_slice_2d"], cache=True, inline="always", nogil=True)
def _zero_slice_2d(arr, g):
    """Zero ``arr[g, :, :]``."""
    n0, n1 = arr.shape[1], arr.shape[2]
    for s0 in range(n0):
        for s1 in range(n1):
            arr[g, s0, s1] = 0.0


@kernel(overloads=_OVERLOADS["_log_entry"], cache=True, inline="always", nogil=True)
def _log_entry(v, scale, is_log):
    """Convert one log or scaled-linear entry to log space, returning ``NEG`` when impossible."""
    if is_log:
        return v if v > _NEG_GUARD else NEG
    return scale + math.log(v) if v > 0.0 else NEG


@kernel(overloads=_OVERLOADS["_log_apply_em_gauge"], cache=True, nogil=True)
def _log_apply_em_gauge(src, dst, em_mat, flat, has_child, child_em_site, lb):
    """Add site log emission and optional descendant log emission to ``src[G, n0, n1] -> dst``."""
    G, n0, n1 = src.shape
    for g in range(G):
        for s0 in range(n0):
            for s1 in range(n1):
                v = src[g, s0, s1]
                if v > _NEG_GUARD:
                    if not flat:
                        v += em_mat[s0, s1]
                    if has_child:
                        ce = child_em_site[lb, s0, s1, g]
                        v = v + ce if ce > _NEG_GUARD else NEG
                    dst[g, s0, s1] = v
                else:
                    dst[g, s0, s1] = NEG


@kernel(overloads=_OVERLOADS["_log_step_gauge"], cache=True, nogil=True)
def _log_step_gauge(src, dst, ws, grid, params, e, has_tg, backward):
    """One exact zero-allocation log-space forward or backward slot + gauge transition step."""
    tmp_2d, ap_tmp = ws.tmp_2d, ws.ap_tmp
    ldest = params.ldest
    G, n0, n1 = src.shape
    S = len(ldest)
    slot0, slot1 = log_rate_slots(
        grid.kind0, grid.kind1, params.r_site[e], params.rho_site[e], params.d_site[e],
        params.failure_rate, params.failure_length, ldest, _NEG_GUARD,
    )
    need_mix = False
    t00 = t01 = t10 = t11 = 0.0
    if has_tg:
        tg_site = grid.tg_site
        t00, t01 = tg_site[e, 0, 0], tg_site[e, 0, 1]
        t10, t11 = tg_site[e, 1, 0], tg_site[e, 1, 1]
        need_mix = not is_identity_gauge(t00, t01, t10, t11, _NEG_GUARD)
    target = ap_tmp if need_mix else dst
    for h in range(G):
        if not backward:
            step_log_rates_fwd_2d(src[h], tmp_2d, target[h], S, slot0, slot1, _NEG_GUARD)
        else:
            step_log_rates_bwd_2d(src[h], tmp_2d, target[h], S, slot0, slot1, _NEG_GUARD)
    if need_mix:
        for s0 in range(n0):
            for s1 in range(n1):
                a0 = ap_tmp[0, s0, s1]
                a1 = ap_tmp[1, s0, s1]
                if not backward:
                    o0, o1 = mix_gauge_log_pair(a0, a1, t00, t10, t01, t11, _NEG_GUARD)
                else:
                    o0, o1 = mix_gauge_log_pair(a0, a1, t00, t01, t10, t11, _NEG_GUARD)
                dst[0, s0, s1] = o0
                dst[1, s0, s1] = o1


@kernel(overloads=_OVERLOADS["_lin_step_gauge"], cache=True, nogil=True)
def _lin_step_gauge(src, c_src, dst, c_dst, ws, grid, params, pi, e, has_tg, backward):
    """One linear-space forward or backward slot + gauge transition step; returns False if log fallback is needed."""
    tmp_2d, ap_tmp, col_a, col_b, c_step = ws.tmp_2d, ws.ap_tmp, ws.col_a, ws.col_b, ws.c_step
    G, n0, n1 = src.shape
    kind0, kind1 = grid.kind0, grid.kind1
    r_e, rho_e = params.r_site[e], params.rho_site[e]
    a_e = b_e = 0.0
    if kind0 == 1 or kind1 == 1:
        a_e, b_e = failure_edge_params(params.d_site[e], params.failure_rate, params.failure_length)
    need_mix = False
    t00 = t01 = t10 = t11 = 0.0
    if has_tg:
        tg_site = grid.tg_site
        t00, t01 = tg_site[e, 0, 0], tg_site[e, 0, 1]
        t10, t11 = tg_site[e, 1, 0], tg_site[e, 1, 1]
        need_mix = not is_identity_gauge(t00, t01, t10, t11, _NEG_GUARD)
    target = ap_tmp if need_mix else dst
    for h in range(G):
        if c_src[h] > _NEG_GUARD:
            if not backward:
                step_lin_rates_fwd_2d(src[h], tmp_2d, target[h], col_a, col_b, kind0, kind1, r_e, rho_e, a_e, b_e, pi)
            else:
                step_lin_rates_bwd_2d(src[h], tmp_2d, target[h], col_a, col_b, kind0, kind1, r_e, rho_e, a_e, b_e, pi)
            sa = 0.0
            for s0 in range(n0):
                for s1 in range(n1):
                    sa += target[h, s0, s1]
            if not math.isfinite(sa) or sa <= _LINEAR_Z_FLOOR:
                return False
            inv_sa = 1.0 / sa
            for s0 in range(n0):
                for s1 in range(n1):
                    target[h, s0, s1] *= inv_sa
            c_step[h] = c_src[h] + math.log(sa)
        else:
            c_step[h] = NEG
            if not need_mix:
                _zero_slice_2d(dst, h)

    if need_mix:
        for g in range(2):
            if not backward:
                tg0 = t00 if g == 0 else t01
                tg1 = t10 if g == 0 else t11
            else:
                tg0 = t00 if g == 0 else t10
                tg1 = t01 if g == 0 else t11
            l0 = guarded_add(c_step[0], tg0, _NEG_GUARD)
            l1 = guarded_add(c_step[1], tg1, _NEG_GUARD)
            lm = l0 if l0 >= l1 else l1
            if lm <= _NEG_GUARD:
                c_dst[g] = NEG
                _zero_slice_2d(dst, g)
            else:
                w0 = math.exp(l0 - lm) if (l0 > _NEG_GUARD and (l0 - lm) > -745.0) else 0.0
                w1 = math.exp(l1 - lm) if (l1 > _NEG_GUARD and (l1 - lm) > -745.0) else 0.0
                wsum = w0 + w1
                if not math.isfinite(wsum) or wsum <= _LINEAR_Z_FLOOR:
                    return False
                inv_w = 1.0 / wsum
                w0 *= inv_w
                w1 *= inv_w
                c_dst[g] = lm + math.log(wsum)
                for s0 in range(n0):
                    for s1 in range(n1):
                        val = 0.0
                        if w0 > 0.0:
                            val += w0 * ap_tmp[0, s0, s1]
                        if w1 > 0.0:
                            val += w1 * ap_tmp[1, s0, s1]
                        dst[g, s0, s1] = val
        return True

    for g in range(G):
        c_dst[g] = c_step[g]
    return True


@kernel(overloads=_OVERLOADS["_lin_apply_em_gauge"], cache=True, nogil=True)
def _lin_apply_em_gauge(
    src, c_src, dst, c_dst, em_mat, em_max, flat_i, is_linear_em, has_child, child_em_site, lbi,
):
    """Multiply normalized linear message ``src[G, n0, n1]`` by site emission (linear or log + child); False on fallback."""
    G, n0, n1 = src.shape
    if flat_i and not has_child:
        any_alive = False
        for g in range(G):
            c_dst[g] = c_src[g]
            if c_src[g] > _NEG_GUARD:
                any_alive = True
                for s0 in range(n0):
                    for s1 in range(n1):
                        dst[g, s0, s1] = src[g, s0, s1]
            else:
                _zero_slice_2d(dst, g)
        return any_alive

    fast_lin = is_linear_em and not has_child
    if fast_lin and (not math.isfinite(em_max) or em_max <= _NEG_GUARD):
        return False
    any_alive = False
    for g in range(G):
        if c_src[g] <= _NEG_GUARD:
            c_dst[g] = NEG
            _zero_slice_2d(dst, g)
            continue
        if fast_lin:
            mg = em_max
            zg = 0.0
            for s0 in range(n0):
                for s1 in range(n1):
                    w = src[g, s0, s1] * em_mat[s0, s1]
                    dst[g, s0, s1] = w
                    zg += w
        else:
            mg = NEG
            for s0 in range(n0):
                for s1 in range(n1):
                    ev = 0.0 if flat_i else em_mat[s0, s1]
                    if has_child:
                        ce = child_em_site[lbi, s0, s1, g]
                        if ce <= _NEG_GUARD:
                            continue
                        ev += ce
                    if ev > mg:
                        mg = ev
            if not math.isfinite(mg) or mg <= _NEG_GUARD:
                c_dst[g] = NEG
                _zero_slice_2d(dst, g)
                continue
            zg = 0.0
            for s0 in range(n0):
                for s1 in range(n1):
                    ev = 0.0 if flat_i else em_mat[s0, s1]
                    if has_child:
                        ce = child_em_site[lbi, s0, s1, g]
                        if ce <= _NEG_GUARD:
                            dst[g, s0, s1] = 0.0
                            continue
                        ev += ce
                    w = src[g, s0, s1] * math.exp(ev - mg)
                    dst[g, s0, s1] = w
                    zg += w
        if not math.isfinite(zg) or (zg > 0.0 and zg <= _LINEAR_Z_FLOOR):
            return False
        if zg == 0.0:
            c_dst[g] = NEG
            continue
        inv_z = 1.0 / zg
        for s0 in range(n0):
            for s1 in range(n1):
                dst[g, s0, s1] *= inv_z
        c_dst[g] = c_src[g] + mg + math.log(zg)
        any_alive = True
    return any_alive


@kernel(overloads=_OVERLOADS["_norm_log_boundary_gauge"], cache=True, nogil=True)
def _norm_log_boundary_gauge(bnd_g, em_mat, flat, has_child, child_em_site, lb, dst, c_dst):
    """Exponentiate and normalize a log-space boundary ``bnd_g + em_mat (+ child_em)`` into ``dst, c_dst``."""
    G, n0, n1 = bnd_g.shape
    any_alive = False
    for g in range(G):
        m0 = NEG
        for s0 in range(n0):
            for s1 in range(n1):
                iv = bnd_g[g, s0, s1]
                if iv > _NEG_GUARD:
                    v = iv if flat else iv + em_mat[s0, s1]
                    if has_child:
                        ce = child_em_site[lb, s0, s1, g]
                        if ce <= _NEG_GUARD:
                            continue
                        v += ce
                    if v > m0:
                        m0 = v
        if not math.isfinite(m0) or m0 <= _NEG_GUARD:
            c_dst[g] = NEG
            _zero_slice_2d(dst, g)
            continue
        z0 = 0.0
        for s0 in range(n0):
            for s1 in range(n1):
                iv = bnd_g[g, s0, s1]
                if iv > _NEG_GUARD:
                    v = iv if flat else iv + em_mat[s0, s1]
                    if has_child:
                        ce = child_em_site[lb, s0, s1, g]
                        if ce <= _NEG_GUARD:
                            dst[g, s0, s1] = 0.0
                            continue
                        v += ce
                    w = math.exp(v - m0)
                    dst[g, s0, s1] = w
                    z0 += w
                else:
                    dst[g, s0, s1] = 0.0
        if not math.isfinite(z0) or z0 <= _LINEAR_Z_FLOOR:
            return False
        inv_z = 1.0 / z0
        for s0 in range(n0):
            for s1 in range(n1):
                dst[g, s0, s1] *= inv_z
        c_dst[g] = m0 + math.log(z0)
        any_alive = True
    return any_alive


@kernel(overloads=_OVERLOADS["_combine_log_post_gauge"], cache=True, nogil=True)
def _combine_log_post_gauge(
    post_loso_g, log_z_loso, gi, a_mat, a_scale, a_is_log, b_mat, b_scale, b_is_log, has_child, child_em_site, lbi,
):
    """Exact log-space combination of log or scaled-linear messages at site ``gi`` into ``post_loso_g[gi]`` and ``log_z_loso[gi]``."""
    G, n0, n1 = a_mat.shape
    out_g = post_loso_g.shape[3]
    top = NEG
    for g in range(G):
        if (not a_is_log and a_scale[g] <= _NEG_GUARD) or (not b_is_log and b_scale[g] <= _NEG_GUARD):
            continue
        sa = 0.0 if a_is_log else a_scale[g]
        sb = 0.0 if b_is_log else b_scale[g]
        for s0 in range(n0):
            for s1 in range(n1):
                la = _log_entry(a_mat[g, s0, s1], sa, a_is_log)
                if la <= _NEG_GUARD:
                    continue
                lb = _log_entry(b_mat[g, s0, s1], sb, b_is_log)
                if lb <= _NEG_GUARD:
                    continue
                vl = la + lb
                if has_child:
                    ce = child_em_site[lbi, s0, s1, g]
                    if ce <= _NEG_GUARD:
                        continue
                    vl += ce
                if vl > top:
                    top = vl
    if top <= _NEG_GUARD:
        return
    z_acc = 0.0
    for g in range(G):
        if (not a_is_log and a_scale[g] <= _NEG_GUARD) or (not b_is_log and b_scale[g] <= _NEG_GUARD):
            continue
        sa = 0.0 if a_is_log else a_scale[g]
        sb = 0.0 if b_is_log else b_scale[g]
        og = 0 if out_g == 1 else g
        for s0 in range(n0):
            for s1 in range(n1):
                la = _log_entry(a_mat[g, s0, s1], sa, a_is_log)
                if la <= _NEG_GUARD:
                    continue
                lb = _log_entry(b_mat[g, s0, s1], sb, b_is_log)
                if lb <= _NEG_GUARD:
                    continue
                vl = la + lb
                if has_child:
                    ce = child_em_site[lbi, s0, s1, g]
                    if ce <= _NEG_GUARD:
                        continue
                    vl += ce
                wl = math.exp(vl - top)
                post_loso_g[gi, s0, s1, og] += wl
                z_acc += wl
    if z_acc > 0.0:
        log_z_loso[gi] = top + math.log(z_acc)
        inv_z = 1.0 / z_acc
        for og in range(out_g):
            for s0 in range(n0):
                for s1 in range(n1):
                    post_loso_g[gi, s0, s1, og] *= inv_z


@kernel(overloads=_OVERLOADS["_normalize_boundary_3d"], cache=True, nogil=True, inline="always")
def _normalize_boundary_3d(mat, scale, is_log):
    """Convert ``[G, n0, n1]`` (log or scaled linear) boundary message to max-shifted log ``[n0, n1, G]``."""
    G, n0, n1 = mat.shape
    out = np.full((n0, n1, G), NEG, dtype=np.float64)
    top = NEG
    for g in range(G):
        if not is_log and scale[g] <= _NEG_GUARD:
            continue
        sg = 0.0 if is_log else scale[g]
        for s0 in range(n0):
            for s1 in range(n1):
                v = _log_entry(mat[g, s0, s1], sg, is_log)
                if v > top:
                    top = v
    if top <= _NEG_GUARD:
        return out
    for g in range(G):
        if not is_log and scale[g] <= _NEG_GUARD:
            continue
        sg = 0.0 if is_log else scale[g]
        for s0 in range(n0):
            for s1 in range(n1):
                v = _log_entry(mat[g, s0, s1], sg, is_log)
                if v > _NEG_GUARD:
                    d = v - top
                    if d > _NEG_GUARD:
                        out[s0, s1, g] = d
    return out


@kernel(overloads=_OVERLOADS["_site_zone_fb_gauge_log_core"], cache=True, nogil=True)
def _site_zone_fb_gauge_log_core(grid, parents, evidence, params, yield_data, collapse_gauge, want_next):
    """Exact pure-log-space ``O(W * n0 * n1 * G)`` LOSO FB safeguard (zero forward replay when ``out_g == G``)."""
    W = evidence.gl.shape[0]
    S = evidence.alleles.shape[0]
    kind0, kind1 = grid.kind0, grid.kind1
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    G = grid.init_log_g.shape[2]
    out_g = 1 if collapse_gauge else G
    post_loso_g = np.zeros((W, n0, n1, out_g), dtype=np.float64)
    log_z_loso = np.full(W, NEG, dtype=np.float64)
    next_alpha = np.empty((0, 0, 0), dtype=np.float64)
    if W == 0 or n0 == 0 or n1 == 0 or G == 0:
        if want_next:
            next_alpha = grid.init_log_g.copy()
        return post_loso_g, log_z_loso, next_alpha

    child_em_site, sb_local, init_log_g, end_log_g = (
        grid.child_em_site, grid.sb_local, grid.init_log_g, grid.end_log_g
    )
    has_child = bool(child_em_site.shape[0] > 0)
    has_tg = bool(G == 2 and grid.tg_site.shape[0] > 0)
    e_dep = 1.0 - math.sqrt(1.0 - params.eps_em) if params.eps_em > 0.0 else 0.0
    a_keep = 1.0 - e_dep
    misread = params.allele_misread

    em_tile = np.zeros((n0, n1), dtype=np.float64)
    em_scr = _alloc_em_scratch(S)
    ws = _alloc_gauge_workspace(G, n0, n1)
    alpha_cur = np.full((G, n0, n1), NEG, dtype=np.float64)
    ap_buf = np.full((G, n0, n1), NEG, dtype=np.float64)
    zero_scale = np.zeros(G, dtype=np.float64)
    beta_cur = np.empty((G, n0, n1), dtype=np.float64)
    b_em = np.full((G, n0, n1), NEG, dtype=np.float64)
    for g in range(G):
        for s0 in range(n0):
            for s1 in range(n1):
                beta_cur[g, s0, s1] = end_log_g[s0, s1, g]

    direct_ap = out_g == G
    if direct_ap:
        # Store alpha_pred[1..W-1] directly inside post_loso_g (zero extra RAM, zero Pass-2 forward replay).
        cache_em = W <= _CHECKPOINT_STRIDE
        em_cache = np.zeros((W if cache_em else 1, n0, n1), dtype=np.float64)
        flat_cache = np.zeros(W if cache_em else 1, dtype=np.bool_)
        init_g_t = np.empty((G, n0, n1), dtype=np.float64)
        for g in range(G):
            for s0 in range(n0):
                for s1 in range(n1):
                    init_g_t[g, s0, s1] = init_log_g[s0, s1, g]
        em0 = em_cache[0] if cache_em else em_tile
        flat0, _ = _site_em_tile_core(
            em0, em_scr, np.int64(0), kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
        )
        if cache_em:
            flat_cache[0] = flat0
        lb0 = sb_local[0] if has_child else np.int64(0)
        _log_apply_em_gauge(init_g_t, alpha_cur, em0, flat0, has_child, child_em_site, lb0)
        for i in range(1, W):
            _log_step_gauge(alpha_cur, ap_buf, ws, grid, params, i - 1, has_tg, np.bool_(False))
            for s0 in range(n0):
                for s1 in range(n1):
                    for g in range(G):
                        post_loso_g[i, s0, s1, g] = ap_buf[g, s0, s1]
            if i + 1 < W or cache_em or want_next:
                em_dst = em_cache[i] if cache_em else em_tile
                fl_i, _ = _site_em_tile_core(
                    em_dst, em_scr, i, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
                )
                if cache_em:
                    flat_cache[i] = fl_i
                if i + 1 < W or want_next:
                    lbi = sb_local[i] if has_child else np.int64(0)
                    _log_apply_em_gauge(ap_buf, alpha_cur, em_dst, fl_i, has_child, child_em_site, lbi)
        if want_next:
            _log_step_gauge(alpha_cur, ap_buf, ws, grid, params, W - 1, has_tg, np.bool_(False))
            next_alpha = _normalize_boundary_3d(ap_buf, zero_scale, np.bool_(True))

        for gi in range(W - 1, -1, -1):
            lbg = sb_local[gi] if has_child else np.int64(0)
            if gi == 0:
                _combine_log_post_gauge(
                    post_loso_g, log_z_loso, np.int64(0),
                    init_g_t, zero_scale, np.bool_(True), beta_cur, zero_scale, np.bool_(True), has_child, child_em_site, lbg,
                )
                continue
            for s0 in range(n0):
                for s1 in range(n1):
                    for g in range(G):
                        ap_buf[g, s0, s1] = post_loso_g[gi, s0, s1, g]
                        post_loso_g[gi, s0, s1, g] = 0.0
            _combine_log_post_gauge(
                post_loso_g, log_z_loso, gi,
                ap_buf, zero_scale, np.bool_(True), beta_cur, zero_scale, np.bool_(True), has_child, child_em_site, lbg,
            )
            if cache_em:
                _log_apply_em_gauge(beta_cur, b_em, em_cache[gi], bool(flat_cache[gi]), has_child, child_em_site, lbg)
            else:
                fl_g, _ = _site_em_tile_core(
                    em_tile, em_scr, gi, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
                )
                _log_apply_em_gauge(beta_cur, b_em, em_tile, fl_g, has_child, child_em_site, lbg)
            _log_step_gauge(b_em, beta_cur, ws, grid, params, gi - 1, has_tg, np.bool_(True))
        return post_loso_g, log_z_loso, next_alpha

    stride = _CHECKPOINT_STRIDE
    n_chk = (W + stride - 1) // stride
    c_buf = min(stride, W)
    chk_ap = np.full((n_chk, G, n0, n1), NEG, dtype=np.float64)
    for g in range(G):
        for s0 in range(n0):
            for s1 in range(n1):
                chk_ap[0, g, s0, s1] = init_log_g[s0, s1, g]
    flat0, _ = _site_em_tile_core(
        em_tile, em_scr, np.int64(0), kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
    )
    lb0 = sb_local[0] if has_child else np.int64(0)
    _log_apply_em_gauge(chk_ap[0], alpha_cur, em_tile, flat0, has_child, child_em_site, lb0)

    for i in range(1, W):
        _log_step_gauge(alpha_cur, ap_buf, ws, grid, params, i - 1, has_tg, np.bool_(False))
        if i % stride == 0:
            chk_ap[i // stride] = ap_buf
        if i + 1 < W or want_next:
            flat_i, _ = _site_em_tile_core(
                em_tile, em_scr, i, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
            )
            lbi = sb_local[i] if has_child else np.int64(0)
            _log_apply_em_gauge(ap_buf, alpha_cur, em_tile, flat_i, has_child, child_em_site, lbi)
    if want_next:
        _log_step_gauge(alpha_cur, ap_buf, ws, grid, params, W - 1, has_tg, np.bool_(False))
        next_alpha = _normalize_boundary_3d(ap_buf, zero_scale, np.bool_(True))

    chunk_ap = np.full((c_buf, G, n0, n1), NEG, dtype=np.float64)
    chunk_em = np.zeros((c_buf, n0, n1), dtype=np.float64)
    chunk_flat = np.zeros(c_buf, dtype=np.bool_)

    for c in range(n_chk - 1, -1, -1):
        c_lo = c * stride
        c_len = min(W, c_lo + stride) - c_lo
        for k in range(c_len):
            gi = c_lo + k
            fl_k, _ = _site_em_tile_core(
                chunk_em[k], em_scr, gi, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
            )
            chunk_flat[k] = fl_k
            if k == 0:
                chunk_ap[0] = chk_ap[c]
            else:
                _log_step_gauge(alpha_cur, chunk_ap[k], ws, grid, params, gi - 1, has_tg, np.bool_(False))
            if k + 1 < c_len:
                lbg = sb_local[gi] if has_child else np.int64(0)
                _log_apply_em_gauge(chunk_ap[k], alpha_cur, chunk_em[k], fl_k, has_child, child_em_site, lbg)

        for k in range(c_len - 1, -1, -1):
            gi = c_lo + k
            lbg = sb_local[gi] if has_child else np.int64(0)
            _combine_log_post_gauge(
                post_loso_g, log_z_loso, gi,
                chunk_ap[k], zero_scale, np.bool_(True), beta_cur, zero_scale, np.bool_(True), has_child, child_em_site, lbg,
            )
            if gi > 0:
                _log_apply_em_gauge(beta_cur, b_em, chunk_em[k], bool(chunk_flat[k]), has_child, child_em_site, lbg)
                _log_step_gauge(b_em, beta_cur, ws, grid, params, gi - 1, has_tg, np.bool_(True))

    return post_loso_g, log_z_loso, next_alpha


@kernel(overloads=_OVERLOADS["site_zone_fb_gauge_log"], cache=True, nogil=True)
def site_zone_fb_gauge_log(grid, parents, evidence, params, yield_data, collapse_gauge):
    """Exact log-space checkpointed on-the-fly ``O(W * n0 * n1 * G)`` LOSO FB with descendant emissions and gauge coupling."""
    post_loso_g, log_z_loso, _ = _site_zone_fb_gauge_log_core(
        grid, parents, evidence, params, yield_data, collapse_gauge, np.bool_(False)
    )
    return post_loso_g, log_z_loso


@kernel(overloads=_OVERLOADS["_site_zone_fb_gauge_core"], cache=True, nogil=True)
def _site_zone_fb_gauge_core(grid, parents, evidence, params, yield_data, collapse_gauge, want_next):
    """Exact cap-free ``O(W * n0 * n1 * G)`` LOSO FB with per-gauge scaling, zero-replay ``out_g == G``, and log safeguard."""
    W = evidence.gl.shape[0]
    S = evidence.alleles.shape[0]
    kind0, kind1 = grid.kind0, grid.kind1
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    G = grid.init_log_g.shape[2]
    out_g = 1 if collapse_gauge else G
    post_loso_g = np.zeros((W, n0, n1, out_g), dtype=np.float64)
    log_z_loso = np.full(W, NEG, dtype=np.float64)
    next_alpha = np.empty((0, 0, 0), dtype=np.float64)
    if W == 0 or n0 == 0 or n1 == 0 or G == 0:
        if want_next:
            next_alpha = grid.init_log_g.copy()
        return post_loso_g, log_z_loso, next_alpha

    child_em_site, sb_local, init_log_g, end_log_g = (
        grid.child_em_site, grid.sb_local, grid.init_log_g, grid.end_log_g
    )
    has_child = bool(child_em_site.shape[0] > 0)
    has_tg = bool(G == 2 and grid.tg_site.shape[0] > 0)
    init_g_t = np.empty((G, n0, n1), dtype=np.float64)
    end_g_t = np.empty((G, n0, n1), dtype=np.float64)
    for g in range(G):
        for s0 in range(n0):
            for s1 in range(n1):
                init_g_t[g, s0, s1] = init_log_g[s0, s1, g]
                end_g_t[g, s0, s1] = end_log_g[s0, s1, g]
    zero_scale = np.zeros(G, dtype=np.float64)

    if W == 1:
        lb0 = sb_local[0] if has_child else np.int64(0)
        _combine_log_post_gauge(
            post_loso_g, log_z_loso, np.int64(0),
            init_g_t, zero_scale, np.bool_(True), end_g_t, zero_scale, np.bool_(True), has_child, child_em_site, lb0,
        )
        if want_next:
            next_alpha = site_zone_fb_fwd_chunk(grid, parents, evidence, params, yield_data)
        return post_loso_g, log_z_loso, next_alpha

    pi = np.zeros(S, dtype=np.float64)
    fallback = not _check_linear_safe(
        params.r_site, params.rho_site, params.d_site, kind0, kind1, params.failure_rate, params.failure_length, params.ldest, pi
    )
    direct_ap = out_g == G
    if not fallback:
        e_dep = 1.0 - math.sqrt(1.0 - params.eps_em) if params.eps_em > 0.0 else 0.0
        a_keep = 1.0 - e_dep
        misread = params.allele_misread
        alpha_cur = np.zeros((G, n0, n1), dtype=np.float64)
        ap_buf = np.zeros((G, n0, n1), dtype=np.float64)
        c_alpha = np.full(G, NEG, dtype=np.float64)
        c_pred = np.full(G, NEG, dtype=np.float64)
        em_tile = np.zeros((n0, n1), dtype=np.float64)
        em_scr = _alloc_em_scratch(S)
        ws = _alloc_gauge_workspace(G, n0, n1)

        if direct_ap:
            # Store alpha_pred[1..W-1] directly inside post_loso_g (zero extra RAM, zero Pass-2 forward replay).
            cache_em = W <= _CHECKPOINT_STRIDE
            ap_scale = np.full((W, G), NEG, dtype=np.float64)
            em_cache = np.zeros((W if cache_em else 1, n0, n1), dtype=np.float64)
            m_cache = np.zeros(W if cache_em else 1, dtype=np.float64)
            flat_cache = np.zeros(W if cache_em else 1, dtype=np.bool_)

            em0_ref = em_cache[0] if cache_em else em_tile
            flat0, _ = _site_em_tile_core(
                em0_ref, em_scr, np.int64(0), kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
            )
            if cache_em:
                flat_cache[0] = flat0
            lb0 = sb_local[0] if has_child else np.int64(0)
            if not _norm_log_boundary_gauge(init_g_t, em0_ref, flat0, has_child, child_em_site, lb0, alpha_cur, c_alpha):
                fallback = True

            if not fallback:
                for i in range(1, W):
                    if not _lin_step_gauge(alpha_cur, c_alpha, ap_buf, c_pred, ws, grid, params, pi, i - 1, has_tg, np.bool_(False)):
                        fallback = True
                        break
                    for s0 in range(n0):
                        for s1 in range(n1):
                            for g in range(G):
                                post_loso_g[i, s0, s1, g] = ap_buf[g, s0, s1]
                    for g in range(G):
                        ap_scale[i, g] = c_pred[g]
                    if i == W - 1 and not cache_em and not want_next:
                        continue
                    em_dst = em_cache[i] if cache_em else em_tile
                    use_lin_i = (not has_child) and (i < W - 1)
                    flat_i, m_i = _site_em_tile_core(
                        em_dst, em_scr, i, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(use_lin_i)
                    )
                    if cache_em:
                        flat_cache[i] = flat_i
                        m_cache[i] = m_i
                    if i + 1 < W or want_next:
                        lbi = sb_local[i] if has_child else np.int64(0)
                        if not _lin_apply_em_gauge(
                            ap_buf, c_pred, alpha_cur, c_alpha, em_dst, m_i, flat_i, use_lin_i, has_child, child_em_site, lbi
                        ):
                            fallback = True
                            break
                if not fallback and want_next:
                    if not _lin_step_gauge(alpha_cur, c_alpha, ap_buf, c_pred, ws, grid, params, pi, W - 1, has_tg, np.bool_(False)):
                        fallback = True
                    else:
                        next_alpha = _normalize_boundary_3d(ap_buf, c_pred, np.bool_(False))

            if not fallback:
                beta_cur = np.zeros((G, n0, n1), dtype=np.float64)
                b_em = np.zeros((G, n0, n1), dtype=np.float64)
                c_beta = np.full(G, NEG, dtype=np.float64)
                d_b = np.full(G, NEG, dtype=np.float64)
                mc_g = np.full(G, NEG, dtype=np.float64)
                lg_g = np.full(G, NEG, dtype=np.float64)

                for gi in range(W - 1, -1, -1):
                    lbg = sb_local[gi] if has_child else np.int64(0)
                    if gi == W - 1:
                        for s0 in range(n0):
                            for s1 in range(n1):
                                for g in range(G):
                                    ap_buf[g, s0, s1] = post_loso_g[gi, s0, s1, g]
                                    post_loso_g[gi, s0, s1, g] = 0.0
                        _combine_log_post_gauge(
                            post_loso_g, log_z_loso, gi,
                            ap_buf, ap_scale[gi], np.bool_(False), end_g_t, zero_scale, np.bool_(True), has_child, child_em_site, lbg,
                        )
                        if cache_em:
                            em_last = em_cache[gi]
                            fl_last = bool(flat_cache[gi])
                        else:
                            em_last = em_tile
                            fl_last, _ = _site_em_tile_core(
                                em_tile, em_scr, gi, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
                            )
                        if not _norm_log_boundary_gauge(
                            end_g_t, em_last, fl_last, has_child, child_em_site, lbg, b_em, d_b
                        ):
                            fallback = True
                            break
                    elif gi == 0:
                        _combine_log_post_gauge(
                            post_loso_g, log_z_loso, np.int64(0),
                            init_g_t, zero_scale, np.bool_(True), beta_cur, c_beta, np.bool_(False), has_child, child_em_site, lbg,
                        )
                        continue
                    else:
                        if not has_child and G == 1:
                            z_acc = 0.0
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    wl = post_loso_g[gi, s0, s1, 0] * beta_cur[0, s0, s1]
                                    post_loso_g[gi, s0, s1, 0] = wl
                                    z_acc += wl
                            if not math.isfinite(z_acc) or z_acc <= _LINEAR_Z_FLOOR:
                                fallback = True
                                break
                            log_z_loso[gi] = ap_scale[gi, 0] + c_beta[0] + math.log(z_acc)
                            inv_z = 1.0 / z_acc
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    post_loso_g[gi, s0, s1, 0] *= inv_z
                        else:
                            lm = NEG
                            for g in range(G):
                                if ap_scale[gi, g] > _NEG_GUARD and c_beta[g] > _NEG_GUARD:
                                    if has_child:
                                        m_c = NEG
                                        for s0 in range(n0):
                                            for s1 in range(n1):
                                                ce = child_em_site[lbg, s0, s1, g]
                                                if ce > m_c:
                                                    m_c = ce
                                        mc_g[g] = m_c
                                        lg_g[g] = ap_scale[gi, g] + c_beta[g] + m_c if m_c > _NEG_GUARD else NEG
                                    else:
                                        mc_g[g] = 0.0
                                        lg_g[g] = ap_scale[gi, g] + c_beta[g]
                                    if lg_g[g] > lm:
                                        lm = lg_g[g]
                                else:
                                    mc_g[g] = NEG
                                    lg_g[g] = NEG
                            if lm <= _NEG_GUARD:
                                fallback = True
                                break
                            z_acc = 0.0
                            for g in range(G):
                                if lg_g[g] > _NEG_GUARD and (lg_g[g] - lm) > -745.0:
                                    wg = math.exp(lg_g[g] - lm)
                                    m_c = mc_g[g]
                                    for s0 in range(n0):
                                        for s1 in range(n1):
                                            if has_child:
                                                ce = child_em_site[lbg, s0, s1, g]
                                                if ce <= _NEG_GUARD:
                                                    post_loso_g[gi, s0, s1, g] = 0.0
                                                    continue
                                                wl = wg * post_loso_g[gi, s0, s1, g] * beta_cur[g, s0, s1] * math.exp(ce - m_c)
                                            else:
                                                wl = wg * post_loso_g[gi, s0, s1, g] * beta_cur[g, s0, s1]
                                            post_loso_g[gi, s0, s1, g] = wl
                                            z_acc += wl
                                else:
                                    for s0 in range(n0):
                                        for s1 in range(n1):
                                            post_loso_g[gi, s0, s1, g] = 0.0
                            if not math.isfinite(z_acc) or z_acc <= _LINEAR_Z_FLOOR:
                                fallback = True
                                break
                            log_z_loso[gi] = lm + math.log(z_acc)
                            inv_z = 1.0 / z_acc
                            for g in range(G):
                                for s0 in range(n0):
                                    for s1 in range(n1):
                                        post_loso_g[gi, s0, s1, g] *= inv_z
                        if cache_em:
                            em_g = em_cache[gi]
                            m_g = m_cache[gi]
                            fl_g = bool(flat_cache[gi])
                        else:
                            em_g = em_tile
                            fl_g, m_g = _site_em_tile_core(
                                em_tile, em_scr, gi, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(not has_child)
                            )
                        if not _lin_apply_em_gauge(
                            beta_cur, c_beta, b_em, d_b,
                            em_g, m_g, fl_g, not has_child, has_child, child_em_site, lbg,
                        ):
                            fallback = True
                            break
                    if not _lin_step_gauge(b_em, d_b, beta_cur, c_beta, ws, grid, params, pi, gi - 1, has_tg, np.bool_(True)):
                        fallback = True
                        break
        else:
            stride = _CHECKPOINT_STRIDE
            n_chk = (W + stride - 1) // stride
            c_buf = min(stride, W)

            chk_ap = np.empty((n_chk if n_chk > 1 else 1, G, n0, n1), dtype=np.float64)
            chk_scale = np.full((n_chk if n_chk > 1 else 1, G), NEG, dtype=np.float64)
            chunk_ap = np.empty((c_buf, G, n0, n1), dtype=np.float64)
            chunk_scale = np.full((c_buf, G), NEG, dtype=np.float64)
            chunk_em = np.zeros((c_buf, n0, n1), dtype=np.float64)
            chunk_m = np.zeros(c_buf, dtype=np.float64)
            chunk_flat = np.zeros(c_buf, dtype=np.bool_)

            em0_ref = chunk_em[0] if n_chk == 1 else em_tile
            flat0, _ = _site_em_tile_core(
                em0_ref, em_scr, np.int64(0), kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
            )
            if n_chk == 1:
                chunk_flat[0] = flat0
            lb0 = sb_local[0] if has_child else np.int64(0)
            if not _norm_log_boundary_gauge(init_g_t, em0_ref, flat0, has_child, child_em_site, lb0, alpha_cur, c_alpha):
                fallback = True

            if not fallback:
                alpha0_saved = alpha_cur.copy() if n_chk > 1 else alpha_cur
                c_alpha0_saved = c_alpha.copy()

                for i in range(1, W):
                    if not _lin_step_gauge(alpha_cur, c_alpha, ap_buf, c_pred, ws, grid, params, pi, i - 1, has_tg, np.bool_(False)):
                        fallback = True
                        break
                    if n_chk == 1:
                        chunk_ap[i] = ap_buf
                        for g in range(G):
                            chunk_scale[i, g] = c_pred[g]
                    elif i % stride == 0:
                        ci = i // stride
                        chk_ap[ci] = ap_buf
                        for g in range(G):
                            chk_scale[ci, g] = c_pred[g]
                    if i == W - 1 and n_chk > 1 and not want_next:
                        continue
                    em_dst = chunk_em[i] if n_chk == 1 else em_tile
                    use_lin_i = (not has_child) and (i < W - 1)
                    flat_i, m_i = _site_em_tile_core(
                        em_dst, em_scr, i, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(use_lin_i)
                    )
                    if n_chk == 1:
                        chunk_flat[i] = flat_i
                        chunk_m[i] = m_i
                    if i + 1 < W or want_next:
                        lbi = sb_local[i] if has_child else np.int64(0)
                        if not _lin_apply_em_gauge(
                            ap_buf, c_pred, alpha_cur, c_alpha, em_dst, m_i, flat_i, use_lin_i, has_child, child_em_site, lbi
                        ):
                            fallback = True
                            break
                if not fallback and want_next:
                    if not _lin_step_gauge(alpha_cur, c_alpha, ap_buf, c_pred, ws, grid, params, pi, W - 1, has_tg, np.bool_(False)):
                        fallback = True
                    else:
                        next_alpha = _normalize_boundary_3d(ap_buf, c_pred, np.bool_(False))

            if not fallback:
                beta_cur = np.zeros((G, n0, n1), dtype=np.float64)
                b_em = np.zeros((G, n0, n1), dtype=np.float64)
                c_beta = np.full(G, NEG, dtype=np.float64)
                d_b = np.full(G, NEG, dtype=np.float64)
                mc_g = np.full(G, NEG, dtype=np.float64)
                lg_g = np.full(G, NEG, dtype=np.float64)

                for c in range(n_chk - 1, -1, -1):
                    c_lo = c * stride
                    c_len = min(W, c_lo + stride) - c_lo

                    if n_chk > 1:
                        if c_lo == 0:
                            chunk_flat[0] = flat0
                            for g in range(G):
                                c_alpha[g] = c_alpha0_saved[g]
                                for s0 in range(n0):
                                    for s1 in range(n1):
                                        alpha_cur[g, s0, s1] = alpha0_saved[g, s0, s1]
                        else:
                            chunk_ap[0] = chk_ap[c]
                            for g in range(G):
                                chunk_scale[0, g] = chk_scale[c, g]
                            use_lin_0 = (not has_child) and (c_lo < W - 1)
                            fl0, m0_c = _site_em_tile_core(
                                chunk_em[0], em_scr, c_lo, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(use_lin_0)
                            )
                            chunk_flat[0] = fl0
                            chunk_m[0] = m0_c
                            if c_len > 1:
                                lb_c = sb_local[c_lo] if has_child else np.int64(0)
                                if not _lin_apply_em_gauge(
                                    chunk_ap[0], chunk_scale[0], alpha_cur, c_alpha,
                                    chunk_em[0], m0_c, fl0, use_lin_0, has_child, child_em_site, lb_c,
                                ):
                                    fallback = True
                                    break

                        for k in range(1, c_len):
                            gi = c_lo + k
                            if not _lin_step_gauge(alpha_cur, c_alpha, ap_buf, c_pred, ws, grid, params, pi, gi - 1, has_tg, np.bool_(False)):
                                fallback = True
                                break
                            chunk_ap[k] = ap_buf
                            for g in range(G):
                                chunk_scale[k, g] = c_pred[g]
                            use_lin_k = (not has_child) and (gi < W - 1)
                            fl_k, m_k = _site_em_tile_core(
                                chunk_em[k], em_scr, gi, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(use_lin_k)
                            )
                            chunk_flat[k] = fl_k
                            chunk_m[k] = m_k
                            if k + 1 < c_len:
                                lbg = sb_local[gi] if has_child else np.int64(0)
                                if not _lin_apply_em_gauge(
                                    ap_buf, c_pred, alpha_cur, c_alpha,
                                    chunk_em[k], m_k, fl_k, use_lin_k, has_child, child_em_site, lbg,
                                ):
                                    fallback = True
                                    break
                        if fallback:
                            break

                    for k in range(c_len - 1, -1, -1):
                        gi = c_lo + k
                        lbg = sb_local[gi] if has_child else np.int64(0)
                        if gi == W - 1:
                            _combine_log_post_gauge(
                                post_loso_g, log_z_loso, gi,
                                chunk_ap[k], chunk_scale[k], np.bool_(False), end_g_t, zero_scale, np.bool_(True), has_child, child_em_site, lbg,
                            )
                            if not _norm_log_boundary_gauge(
                                end_g_t, chunk_em[k], bool(chunk_flat[k]), has_child, child_em_site, lbg, b_em, d_b
                            ):
                                fallback = True
                                break
                        elif gi == 0:
                            _combine_log_post_gauge(
                                post_loso_g, log_z_loso, np.int64(0),
                                init_g_t, zero_scale, np.bool_(True), beta_cur, c_beta, np.bool_(False), has_child, child_em_site, lbg,
                            )
                            continue
                        else:
                            lm = NEG
                            for g in range(G):
                                if chunk_scale[k, g] > _NEG_GUARD and c_beta[g] > _NEG_GUARD:
                                    if has_child:
                                        m_c = NEG
                                        for s0 in range(n0):
                                            for s1 in range(n1):
                                                ce = child_em_site[lbg, s0, s1, g]
                                                if ce > m_c:
                                                    m_c = ce
                                        mc_g[g] = m_c
                                        lg_g[g] = chunk_scale[k, g] + c_beta[g] + m_c if m_c > _NEG_GUARD else NEG
                                    else:
                                        mc_g[g] = 0.0
                                        lg_g[g] = chunk_scale[k, g] + c_beta[g]
                                    if lg_g[g] > lm:
                                        lm = lg_g[g]
                                else:
                                    mc_g[g] = NEG
                                    lg_g[g] = NEG
                            if lm <= _NEG_GUARD:
                                fallback = True
                                break
                            z_acc = 0.0
                            for g in range(G):
                                og = 0 if out_g == 1 else g
                                if lg_g[g] > _NEG_GUARD and (lg_g[g] - lm) > -745.0:
                                    wg = math.exp(lg_g[g] - lm)
                                    m_c = mc_g[g]
                                    for s0 in range(n0):
                                        for s1 in range(n1):
                                            if has_child:
                                                ce = child_em_site[lbg, s0, s1, g]
                                                if ce <= _NEG_GUARD:
                                                    continue
                                                wl = wg * chunk_ap[k, g, s0, s1] * beta_cur[g, s0, s1] * math.exp(ce - m_c)
                                            else:
                                                wl = wg * chunk_ap[k, g, s0, s1] * beta_cur[g, s0, s1]
                                            post_loso_g[gi, s0, s1, og] += wl
                                            z_acc += wl
                            if not math.isfinite(z_acc) or z_acc <= _LINEAR_Z_FLOOR:
                                fallback = True
                                break
                            log_z_loso[gi] = lm + math.log(z_acc)
                            inv_z = 1.0 / z_acc
                            for og in range(out_g):
                                for s0 in range(n0):
                                    for s1 in range(n1):
                                        post_loso_g[gi, s0, s1, og] *= inv_z
                            if not _lin_apply_em_gauge(
                                beta_cur, c_beta, b_em, d_b,
                                chunk_em[k], chunk_m[k], bool(chunk_flat[k]), not has_child, has_child, child_em_site, lbg,
                            ):
                                fallback = True
                                break
                        if not _lin_step_gauge(b_em, d_b, beta_cur, c_beta, ws, grid, params, pi, gi - 1, has_tg, np.bool_(True)):
                            fallback = True
                            break
                    if fallback:
                        break

    if fallback:
        return _site_zone_fb_gauge_log_core(grid, parents, evidence, params, yield_data, out_g == 1, want_next)
    return post_loso_g, log_z_loso, next_alpha


@kernel(overloads=_OVERLOADS["site_zone_fb_gauge"], cache=True, nogil=True)
def site_zone_fb_gauge(grid, parents, evidence, params, yield_data, collapse_gauge):
    """Exact cap-free ``O(W * n0 * n1 * G)`` LOSO FB with per-gauge scaling and automatic log-space safeguard."""
    post_loso_g, log_z_loso, _ = _site_zone_fb_gauge_core(
        grid, parents, evidence, params, yield_data, collapse_gauge, np.bool_(False)
    )
    return post_loso_g, log_z_loso


@kernel(overloads=_OVERLOADS["site_zone_fb_gauge_with_next"], cache=True, nogil=True)
def site_zone_fb_gauge_with_next(grid, parents, evidence, params, yield_data, collapse_gauge):
    """Same as ``site_zone_fb_gauge`` while also returning the outgoing ``alpha_pred[W]`` boundary for chunk streaming."""
    return _site_zone_fb_gauge_core(grid, parents, evidence, params, yield_data, collapse_gauge, np.bool_(True))


@kernel(overloads=_OVERLOADS["_site_zone_fb_fwd_chunk_log"], cache=True, nogil=True)
def _site_zone_fb_fwd_chunk_log(grid, parents, evidence, params, yield_data):
    """Exact log-space forward pass over ``W`` sites and ``W`` outgoing edges, returning ``alpha_pred[W]``."""
    W = evidence.gl.shape[0]
    S = evidence.alleles.shape[0]
    kind0, kind1 = grid.kind0, grid.kind1
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    G = grid.init_log_g.shape[2]
    if W == 0 or n0 == 0 or n1 == 0 or G == 0:
        return grid.init_log_g.copy()
    child_em_site, sb_local, init_log_g = grid.child_em_site, grid.sb_local, grid.init_log_g
    has_child = bool(child_em_site.shape[0] > 0)
    has_tg = bool(G == 2 and grid.tg_site.shape[0] > 0)
    e_dep = 1.0 - math.sqrt(1.0 - params.eps_em) if params.eps_em > 0.0 else 0.0
    a_keep = 1.0 - e_dep
    misread = params.allele_misread
    em_tile = np.zeros((n0, n1), dtype=np.float64)
    em_scr = _alloc_em_scratch(S)
    ws = _alloc_gauge_workspace(G, n0, n1)
    init_g_t = np.empty((G, n0, n1), dtype=np.float64)
    for g in range(G):
        for s0 in range(n0):
            for s1 in range(n1):
                init_g_t[g, s0, s1] = init_log_g[s0, s1, g]
    alpha_cur = np.full((G, n0, n1), NEG, dtype=np.float64)
    ap_buf = np.full((G, n0, n1), NEG, dtype=np.float64)
    flat0, _ = _site_em_tile_core(
        em_tile, em_scr, np.int64(0), kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
    )
    lb0 = sb_local[0] if has_child else np.int64(0)
    _log_apply_em_gauge(init_g_t, alpha_cur, em_tile, flat0, has_child, child_em_site, lb0)
    for i in range(W):
        _log_step_gauge(alpha_cur, ap_buf, ws, grid, params, i, has_tg, np.bool_(False))
        if i + 1 < W:
            fl_n, _ = _site_em_tile_core(
                em_tile, em_scr, i + 1, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
            )
            lbn = sb_local[i + 1] if has_child else np.int64(0)
            _log_apply_em_gauge(ap_buf, alpha_cur, em_tile, fl_n, has_child, child_em_site, lbn)
    zero_scale = np.zeros(G, dtype=np.float64)
    return _normalize_boundary_3d(ap_buf, zero_scale, np.bool_(True))


@kernel(overloads=_OVERLOADS["site_zone_fb_fwd_chunk"], cache=True, nogil=True)
def site_zone_fb_fwd_chunk(grid, parents, evidence, params, yield_data):
    """Exact ``O(1)``-RAM forward boundary propagation over one chunk (``W`` sites, ``W`` outgoing edges)."""
    W = evidence.gl.shape[0]
    S = evidence.alleles.shape[0]
    kind0, kind1 = grid.kind0, grid.kind1
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    G = grid.init_log_g.shape[2]
    if W == 0 or n0 == 0 or n1 == 0 or G == 0:
        return grid.init_log_g.copy()
    pi = np.zeros(S, dtype=np.float64)
    fallback = not _check_linear_safe(
        params.r_site, params.rho_site, params.d_site, kind0, kind1, params.failure_rate, params.failure_length, params.ldest, pi
    )
    if not fallback:
        child_em_site, sb_local, init_log_g = grid.child_em_site, grid.sb_local, grid.init_log_g
        has_child = bool(child_em_site.shape[0] > 0)
        has_tg = bool(G == 2 and grid.tg_site.shape[0] > 0)
        e_dep = 1.0 - math.sqrt(1.0 - params.eps_em) if params.eps_em > 0.0 else 0.0
        a_keep = 1.0 - e_dep
        misread = params.allele_misread
        init_g_t = np.empty((G, n0, n1), dtype=np.float64)
        for g in range(G):
            for s0 in range(n0):
                for s1 in range(n1):
                    init_g_t[g, s0, s1] = init_log_g[s0, s1, g]
        em_tile = np.zeros((n0, n1), dtype=np.float64)
        em_scr = _alloc_em_scratch(S)
        ws = _alloc_gauge_workspace(G, n0, n1)
        alpha_cur = np.zeros((G, n0, n1), dtype=np.float64)
        ap_buf = np.zeros((G, n0, n1), dtype=np.float64)
        c_alpha = np.full(G, NEG, dtype=np.float64)
        c_pred = np.full(G, NEG, dtype=np.float64)
        flat0, _ = _site_em_tile_core(
            em_tile, em_scr, np.int64(0), kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
        )
        lb0 = sb_local[0] if has_child else np.int64(0)
        if not _norm_log_boundary_gauge(init_g_t, em_tile, flat0, has_child, child_em_site, lb0, alpha_cur, c_alpha):
            fallback = True
        else:
            use_lin = not has_child
            for i in range(W):
                if not _lin_step_gauge(alpha_cur, c_alpha, ap_buf, c_pred, ws, grid, params, pi, i, has_tg, np.bool_(False)):
                    fallback = True
                    break
                if i + 1 < W:
                    fl_n, m_n = _site_em_tile_core(
                        em_tile, em_scr, i + 1, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(use_lin)
                    )
                    lbn = sb_local[i + 1] if has_child else np.int64(0)
                    if not _lin_apply_em_gauge(
                        ap_buf, c_pred, alpha_cur, c_alpha, em_tile, m_n, fl_n, use_lin, has_child, child_em_site, lbn
                    ):
                        fallback = True
                        break
        if not fallback:
            return _normalize_boundary_3d(ap_buf, c_pred, np.bool_(False))
    return _site_zone_fb_fwd_chunk_log(grid, parents, evidence, params, yield_data)


@kernel(overloads=_OVERLOADS["_site_zone_fb_bwd_chunk_log"], cache=True, nogil=True)
def _site_zone_fb_bwd_chunk_log(grid, parents, evidence, params, yield_data):
    """Exact log-space backward pass over ``W`` sites and ``W`` incoming edges, returning ``beta[-1]``."""
    W = evidence.gl.shape[0]
    S = evidence.alleles.shape[0]
    kind0, kind1 = grid.kind0, grid.kind1
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    G = grid.end_log_g.shape[2]
    if W == 0 or n0 == 0 or n1 == 0 or G == 0:
        return grid.end_log_g.copy()
    child_em_site, sb_local, end_log_g = grid.child_em_site, grid.sb_local, grid.end_log_g
    has_child = bool(child_em_site.shape[0] > 0)
    has_tg = bool(G == 2 and grid.tg_site.shape[0] > 0)
    e_dep = 1.0 - math.sqrt(1.0 - params.eps_em) if params.eps_em > 0.0 else 0.0
    a_keep = 1.0 - e_dep
    misread = params.allele_misread
    em_tile = np.zeros((n0, n1), dtype=np.float64)
    em_scr = _alloc_em_scratch(S)
    ws = _alloc_gauge_workspace(G, n0, n1)
    beta_cur = np.empty((G, n0, n1), dtype=np.float64)
    for g in range(G):
        for s0 in range(n0):
            for s1 in range(n1):
                beta_cur[g, s0, s1] = end_log_g[s0, s1, g]
    b_em = np.full((G, n0, n1), NEG, dtype=np.float64)
    for i in range(W - 1, -1, -1):
        fl_i, _ = _site_em_tile_core(
            em_tile, em_scr, i, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
        )
        lbi = sb_local[i] if has_child else np.int64(0)
        _log_apply_em_gauge(beta_cur, b_em, em_tile, fl_i, has_child, child_em_site, lbi)
        _log_step_gauge(b_em, beta_cur, ws, grid, params, i, has_tg, np.bool_(True))
    zero_scale = np.zeros(G, dtype=np.float64)
    return _normalize_boundary_3d(beta_cur, zero_scale, np.bool_(True))


@kernel(overloads=_OVERLOADS["site_zone_fb_bwd_chunk"], cache=True, nogil=True)
def site_zone_fb_bwd_chunk(grid, parents, evidence, params, yield_data):
    """Exact ``O(1)``-RAM backward boundary propagation over one chunk (``W`` sites, ``W`` incoming edges)."""
    W = evidence.gl.shape[0]
    S = evidence.alleles.shape[0]
    kind0, kind1 = grid.kind0, grid.kind1
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    G = grid.end_log_g.shape[2]
    if W == 0 or n0 == 0 or n1 == 0 or G == 0:
        return grid.end_log_g.copy()
    pi = np.zeros(S, dtype=np.float64)
    fallback = not _check_linear_safe(
        params.r_site, params.rho_site, params.d_site, kind0, kind1, params.failure_rate, params.failure_length, params.ldest, pi
    )
    if not fallback:
        child_em_site, sb_local, end_log_g = grid.child_em_site, grid.sb_local, grid.end_log_g
        has_child = bool(child_em_site.shape[0] > 0)
        has_tg = bool(G == 2 and grid.tg_site.shape[0] > 0)
        e_dep = 1.0 - math.sqrt(1.0 - params.eps_em) if params.eps_em > 0.0 else 0.0
        a_keep = 1.0 - e_dep
        misread = params.allele_misread
        end_g_t = np.empty((G, n0, n1), dtype=np.float64)
        for g in range(G):
            for s0 in range(n0):
                for s1 in range(n1):
                    end_g_t[g, s0, s1] = end_log_g[s0, s1, g]
        em_tile = np.zeros((n0, n1), dtype=np.float64)
        em_scr = _alloc_em_scratch(S)
        ws = _alloc_gauge_workspace(G, n0, n1)
        beta_cur = np.zeros((G, n0, n1), dtype=np.float64)
        b_em = np.zeros((G, n0, n1), dtype=np.float64)
        c_beta = np.full(G, NEG, dtype=np.float64)
        d_b = np.full(G, NEG, dtype=np.float64)
        fl_last, _ = _site_em_tile_core(
            em_tile, em_scr, W - 1, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(False)
        )
        lb_last = sb_local[W - 1] if has_child else np.int64(0)
        if not _norm_log_boundary_gauge(end_g_t, em_tile, fl_last, has_child, child_em_site, lb_last, b_em, d_b):
            fallback = True
        else:
            use_lin = not has_child
            for i in range(W - 1, -1, -1):
                if not _lin_step_gauge(b_em, d_b, beta_cur, c_beta, ws, grid, params, pi, i, has_tg, np.bool_(True)):
                    fallback = True
                    break
                if i > 0:
                    fl_p, m_p = _site_em_tile_core(
                        em_tile, em_scr, i - 1, kind0, kind1, parents, evidence, a_keep, e_dep, misread, yield_data, np.bool_(use_lin)
                    )
                    lbp = sb_local[i - 1] if has_child else np.int64(0)
                    if not _lin_apply_em_gauge(
                        beta_cur, c_beta, b_em, d_b, em_tile, m_p, fl_p, use_lin, has_child, child_em_site, lbp
                    ):
                        fallback = True
                        break
        if not fallback:
            return _normalize_boundary_3d(beta_cur, c_beta, np.bool_(False))
    return _site_zone_fb_bwd_chunk_log(grid, parents, evidence, params, yield_data)


__all__ = [
    "EmScratch",
    "GaugeGrid",
    "GaugeParams",
    "GaugeWorkspace",
    "NEG",
    "ParentZone",
    "SiteEvidence",
    "YieldData",
    "site_em_tile_log",
    "site_zone_fb_gauge",
    "site_zone_fb_gauge_log",
    "site_zone_fb_gauge_with_next",
]
