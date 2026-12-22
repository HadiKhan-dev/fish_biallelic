"""Ordered-pair bin cavity HMM shared by assembly gap refit and selection context refit.

Owns the bin-level log-emission grid (called founder alleles 0/1, panel-mean uncalled alleles code 2,
and cohort-law background copies code 3), the redraw forward-backward cavity pass, incremental
dirty-block emission updates, and streaming cavity-weighted emission-gain reductions.
All arithmetic is strictly 0/1 (REF/ALT) swap symmetric and O(N * B * (K + 1)^2) in time and memory.
Must not assemble, schedule workers, read storage or inspect process state.
Method: docs/methods/selection.md#ls27 and docs/methods/assembly.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import get_num_threads, prange

from ....core.kernels import kernel, ro_view
from ....core.numerics import log_add
from ...shared.copying_model import (
    redraw_backward_2d_inplace as _redraw_backward_inplace,
    redraw_backward_cell as _redraw_backward_cell,
    redraw_coefficients as _redraw_coeffs,
    redraw_forward_2d_inplace as _redraw_forward_inplace,
)
from ...shared.symmetry import ceil_snap as _ceil_snap  # noqa: F401
from ...shared.symmetry import split_center_anchored
from ..parameters import GAP_REFIT_CAVITY_MAX_BIN_MORGANS
from .parameters import TINY_LIKELIHOOD

__all__ = [
    "CavitySubbins",
    "build_cavity_subbins",
    "endpoint_midpoint_intervals",
    "_emission_grid",
    "_emission_grid_with_code2",
    "_emission_grid_with_code2_pair",
    "_emission_grid_blocks",
    "_copy_blocks",
    "_redraw_forward",
    "_redraw_backward",
    "_carrier_weights_lanes",
    "_carrier_weights",
    "_cavity_block_stats",
    "_cavity_block_rescue_lanes",
    "_cavity_block_rescue",
    "block_recombination_probability",
    "expected_background_copies",
]

# Numerical floor for zero-span blocks and exact Haldane recombination ceiling (1/2) for the
# within-block recombination mixture log Bayes factor inside _cavity_block_stats.
_MIN_BLOCK_RECOMB = 1e-6
_MAX_BLOCK_RECOMB = 0.5
_SNAP_TOL = 1e-11
# Smallest positive normal float64 (sys.float_info.min); guards linear-space normalization before
# switching that sample to the exact log-space fallback.
_MIN_NORMAL = 2.2250738585072014e-308
# Minimum per-homologue redraw floor r * min_pos_pi required for the linear forward-backward pass;
# when every edge meets this floor, every reachable state satisfies predicted >= 1e-100 and
# beta >= 1e-100 / s^2 so no competitive state can silently underflow to 0.0 before total <= _MIN_NORMAL.
_MIN_EDGE_FLOOR = 1e-50


def endpoint_midpoint_intervals(site_morgans: np.ndarray, starts: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """float64[max(0, B - 1)]: Morgan gaps between adjacent bin endpoint midpoints ``0.5 * (M[start] + M[stop - 1])``.

    Evaluated as ``0.5 * ((M[start_{b+1}] - M[start_b]) + (M[stop_{b+1} - 1] - M[stop_b - 1]))`` so it is
    strictly chromosome-mirror symmetric, immune to skewed SNP density within bins, and cancellation-free
    under large coordinate offsets.
    """
    starts_a = np.asarray(starts, dtype=np.int64)
    stops_a = np.asarray(stops, dtype=np.int64)
    if len(starts_a) != len(stops_a):
        raise ValueError("starts and stops must have matching lengths")
    count = int(len(starts_a))
    if count == 0:
        return np.empty(0, dtype=np.float64)
    m = np.asarray(site_morgans, dtype=np.float64)
    if np.any(stops_a <= starts_a) or np.any(starts_a < 0) or np.any(stops_a > len(m)):
        raise ValueError("bin bounds must satisfy 0 <= start < stop <= len(site_morgans)")
    if count == 1:
        return np.empty(0, dtype=np.float64)
    left_diff = m[starts_a[1:]] - m[starts_a[:-1]]
    right_diff = m[stops_a[1:] - 1] - m[stops_a[:-1] - 1]
    return np.ascontiguousarray(np.maximum(0.5 * (left_diff + right_diff), 0.0), dtype=np.float64)


@dataclass(frozen=True)
class CavitySubbins:
    """Symmetric centre-anchored cavity sub-bin layout for a component's prepared or local blocks."""

    starts: np.ndarray
    stops: np.ndarray
    sub_to_block: np.ndarray
    block_sub_starts: np.ndarray
    block_sub_stops: np.ndarray
    intervals_morgans: np.ndarray
    spans_morgans: np.ndarray
    block_intervals_morgans: np.ndarray


def build_cavity_subbins(
    starts: np.ndarray,
    stops: np.ndarray,
    site_morgans: np.ndarray,
    *,
    max_bin_morgans: float = GAP_REFIT_CAVITY_MAX_BIN_MORGANS,
) -> CavitySubbins:
    """Build mirror-symmetric center-anchored cavity sub-bins capped at ``max_bin_morgans`` (default 0.005 M; D05-21).

    Blocks with ``span_b <= max_bin_morgans`` remain a single sub-bin (exact 1-bin no-op on dense WGS).
    Wider blocks use :func:`split_center_anchored` with the central sub-bin spanning half the target
    width on each side of the midpoint. Only occupied cells are retained. A site crossing a grid
    boundary changes bins and both end cells can appear at the same time.
    """
    starts_a = np.ascontiguousarray(starts, dtype=np.int64)
    stops_a = np.ascontiguousarray(stops, dtype=np.int64)
    if len(starts_a) != len(stops_a):
        raise ValueError("starts and stops must have matching lengths")
    m = np.asarray(site_morgans, dtype=np.float64)
    n_blk = int(len(starts_a))
    l_cav = float(max_bin_morgans)
    if n_blk == 0:
        ei = np.empty(0, dtype=np.int64)
        ef = np.empty(0, dtype=np.float64)
        return CavitySubbins(ei, ei, ei, ei, ei, ef, ef, ef)
    if np.any(stops_a <= starts_a) or np.any(starts_a < 0) or np.any(stops_a > len(m)):
        raise ValueError("block bounds must satisfy 0 <= start < stop <= len(site_morgans)")

    sub_starts_list: list[int] = []
    sub_stops_list: list[int] = []
    sub_to_block_list: list[int] = []
    blk_sub_starts = np.empty(n_blk, dtype=np.int64)
    blk_sub_stops = np.empty(n_blk, dtype=np.int64)
    m_scale = max(1.0, float(m[-1] - m[0]), abs(float(m[0])), abs(float(m[-1]))) if len(m) else 1.0

    for b in range(n_blk):
        lo, hi = int(starts_a[b]), int(stops_a[b])
        blk_sub_starts[b] = len(sub_starts_list)
        m_b = m[lo:hi]
        m0, m1 = float(m_b[0]), float(m_b[-1])
        span_b = max(0.0, m1 - m0)
        if hi - lo == 1 or l_cav <= 0.0 or span_b <= 0.0:
            sub_starts_list.append(lo)
            sub_stops_list.append(hi)
            sub_to_block_list.append(b)
        else:
            d_left = m_b - m0
            d_right = m1 - m_b
            coord_scale = max(m_scale, span_b)
            for sb_lo, sb_hi in split_center_anchored(lo, hi, d_left, d_right, span_b, l_cav, coord_scale):
                sub_starts_list.append(sb_lo)
                sub_stops_list.append(sb_hi)
                sub_to_block_list.append(b)
        blk_sub_stops[b] = len(sub_starts_list)

    sub_starts = np.asarray(sub_starts_list, dtype=np.int64)
    sub_stops = np.asarray(sub_stops_list, dtype=np.int64)
    return CavitySubbins(
        starts=sub_starts,
        stops=sub_stops,
        sub_to_block=np.asarray(sub_to_block_list, dtype=np.int64),
        block_sub_starts=blk_sub_starts,
        block_sub_stops=blk_sub_stops,
        intervals_morgans=endpoint_midpoint_intervals(m, sub_starts, sub_stops),
        spans_morgans=np.ascontiguousarray(np.maximum(m[sub_stops - 1] - m[sub_starts], 0.0), dtype=np.float64),
        block_intervals_morgans=endpoint_midpoint_intervals(m, starts_a, stops_a),
    )


# Per site, a copy state's allele probability is 0 or 1 (called founder), site's panel-call frequency
# (uncalled founder, code 2), or cohort ALT frequency (background copy, code 3). Unordered code pairs
# map to terms 0..9; self-homozygotes (same founder on both copies) map to terms 10..12.
_EMISSION_TERMS = 13
_TERM_LOW = (0, 0, 0, 0, 1, 1, 1, 2, 2, 3)
_TERM_HIGH = (0, 1, 2, 3, 1, 2, 3, 2, 3, 3)
_CODE_PAIR_TERM = (0, 1, 2, 3, 1, 4, 5, 6, 2, 5, 7, 8, 3, 6, 8, 9)
_CODE2_PAIR_TERM = 7
_SELF_TERM = 10
_SELF_UNCALLED_TERM = 12
_BACKGROUND_PAIR_TERM = 9


@kernel(overloads="i64, f64, f64", cache=True, inline="always", nogil=True)
def _code_probability(code, uncalled, unexplained):
    return unexplained if code == 3 else (uncalled if code == 2 else float(code))


@kernel(overloads="f64[1], f64*4, f64[1]", cache=True, inline="always", nogil=True)
def _fill_site_terms(e, q0, q2, uncalled, tiny, out):
    """Fill the 13 log-emission terms for one observed informative cell (strictly REF/ALT symmetric)."""
    total = (e[0] + e[2]) + e[1]
    q1 = max(0.0, 1.0 - (q0 + q2))
    unexplained = q2 + 0.5 * q1
    for term in range(_EMISSION_TERMS):
        if term == _BACKGROUND_PAIR_TERM:
            p0, p1, p2 = q0, q1, q2
        elif term < _SELF_TERM:
            qi = _code_probability(_TERM_LOW[term], uncalled, unexplained)
            qj = _code_probability(_TERM_HIGH[term], uncalled, unexplained)
            p0 = (1.0 - qi) * (1.0 - qj)
            p2 = qi * qj
            p1 = 1.0 - (p0 + p2)
        else:
            qi = _code_probability(term - _SELF_TERM, uncalled, unexplained)
            p0, p1, p2 = 1.0 - qi, 0.0, qi
        likelihood = ((e[0] * p0 + e[2] * p2) + e[1] * p1) / total if total > 0.0 else 1.0 / 3.0
        out[term] = np.log(tiny if likelihood < tiny else likelihood)


@kernel(overloads="i8[2]:ro, i64, i64", cache=True, inline="always", nogil=True)
def _panel_site_freq(h, site, k):
    """Return Laplace-smoothed panel ALT frequency and informative flag (called > 0) for one site."""
    called = 0
    alt = 0
    for i in range(k):
        if h[i, site] >= 0:
            called += 1
            alt += h[i, site]
    return (1.0 + alt) / (2.0 + called), called > 0


@kernel(overloads="i8[2]:?", cache=True, nogil=True)
def _prepare_panel_codes(h):
    """Precompute per-site panel ALT frequency ``background``, ``informative`` flag, and int8 ``code`` (0/1/2)."""
    k, length = h.shape
    background = np.empty(length, dtype=np.float64)
    informative = np.empty(length, dtype=np.bool_)
    code = np.empty((k, length), dtype=np.int8)
    for site in range(length):
        called = 0
        alt = 0
        for i in range(k):
            if h[i, site] >= 0:
                called += 1
                alt += h[i, site]
                code[i, site] = h[i, site]
            else:
                code[i, site] = 2
        background[site] = (1.0 + alt) / (2.0 + called)
        informative[site] = called > 0
    return background, informative, code


_EMISSION_SITE_TILE = 1024


@kernel(overloads="f64[2], i8[2], i8[1], i64, i64, f64[4], i64, i64", cache=True, inline="always", nogil=True)
def _accum_bin_pair_emissions(terms, active_code, pair_term, n_active, k, emission, sample, b):
    """Add active site terms into ``emission[sample, b]`` for all founder/background state pairs."""
    for i in range(k):
        value = 0.0
        for m_idx in range(n_active):
            value += terms[m_idx, _SELF_TERM + active_code[i, m_idx]]
        emission[sample, b, i, i] += value
        for j in range(i + 1, k):
            value = 0.0
            for m_idx in range(n_active):
                value += terms[m_idx, pair_term[4 * active_code[i, m_idx] + active_code[j, m_idx]]]
            emission[sample, b, i, j] += value
            emission[sample, b, j, i] += value
        value = 0.0
        for m_idx in range(n_active):
            value += terms[m_idx, pair_term[4 * active_code[i, m_idx] + 3]]
        emission[sample, b, i, k] += value
        emission[sample, b, k, i] += value
    value = 0.0
    for m_idx in range(n_active):
        value += terms[m_idx, _BACKGROUND_PAIR_TERM]
    emission[sample, b, k, k] += value


@kernel(
    overloads=(
        "i64*4, f64[3], b[2], f64[3], i64[1], i64[1], b, f64[1], b[1], i8[2], i8[1], i8, f64, f64[4], f64[3], f64[2]*2",
        "i64*4, f64[3], b[2], f64[3], i64[1]:ro, i64[1]:ro, b, f64[1], b[1], i8[2], i8[1], i8, f64, f64[4], f64[3], f64[2]*2",
    ),
    cache=True, nogil=True,
)
def _emission_grid_sample(
    sample, bins, k, tile, gl, observed, cohort, starts, stops, want_code2,
    background, informative, code, pair_term, bg_unc_term, tiny, emission, em_unc, em_self_c2, em_c2_c2,
):
    """Fill one sample's tiled bin log emissions (outlined from ``_emission_grid_core`` ``prange``)."""
    terms = np.empty((tile, _EMISSION_TERMS))
    active_sites = np.empty(tile, dtype=np.int64)
    active_code = np.empty((k, tile), dtype=np.int8)
    for b in range(bins):
        start, stop = starts[b], stops[b]
        self_val = 0.0
        c2_pair_val = 0.0
        n_active = 0
        for site in range(start, stop):
            if not observed[sample, site] or not informative[site]:
                continue
            _fill_site_terms(gl[sample, site], cohort[sample, site, 0], cohort[sample, site, 1], background[site], tiny, terms[n_active])
            if want_code2:
                self_val += terms[n_active, _SELF_UNCALLED_TERM]
                c2_pair_val += terms[n_active, _CODE2_PAIR_TERM]
            active_sites[n_active] = site
            n_active += 1
            if n_active == tile:
                for i in range(k):
                    for m_idx in range(n_active):
                        active_code[i, m_idx] = code[i, active_sites[m_idx]]
                if want_code2:
                    for j in range(k):
                        uval = 0.0
                        for m_idx in range(n_active):
                            uval += terms[m_idx, pair_term[8 + active_code[j, m_idx]]]
                        em_unc[sample, b, j] += uval
                    uval = 0.0
                    for m_idx in range(n_active):
                        uval += terms[m_idx, bg_unc_term]
                    em_unc[sample, b, k] += uval
                _accum_bin_pair_emissions(terms, active_code, pair_term, n_active, k, emission, sample, b)
                n_active = 0
        if n_active > 0:
            for i in range(k):
                for m_idx in range(n_active):
                    active_code[i, m_idx] = code[i, active_sites[m_idx]]
            if want_code2:
                for j in range(k):
                    uval = 0.0
                    for m_idx in range(n_active):
                        uval += terms[m_idx, pair_term[8 + active_code[j, m_idx]]]
                    em_unc[sample, b, j] += uval
                uval = 0.0
                for m_idx in range(n_active):
                    uval += terms[m_idx, bg_unc_term]
                em_unc[sample, b, k] += uval
            _accum_bin_pair_emissions(terms, active_code, pair_term, n_active, k, emission, sample, b)
        if want_code2:
            em_self_c2[sample, b] = self_val
            em_c2_c2[sample, b] = c2_pair_val


@kernel(
    overloads=(
        "i8[2]:?, f64[3], b[2], f64[3], i64[1], i64[1], b",
        "i8[2]:?, f64[3], b[2], f64[3], i64[1]:ro, i64[1]:ro, b",
    ),
    cache=True, parallel=True, nogil=True,
)
def _emission_grid_core(h, gl, observed, cohort, starts, stops, want_code2):
    """Shared single-pass emission grid builder returning ``(emission, background, em_unc, em_self_c2, em_c2_c2)``."""
    n = gl.shape[0]
    k = len(h)
    s = k + 1
    bins = len(starts)
    emission = np.zeros((n, bins, s, s))
    em_unc = np.zeros((n, bins, s)) if want_code2 else np.empty((0, 0, 0), dtype=np.float64)
    em_self_c2 = np.zeros((n, bins)) if want_code2 else np.empty((0, 0), dtype=np.float64)
    em_c2_c2 = np.zeros((n, bins)) if want_code2 else np.empty((0, 0), dtype=np.float64)
    background, informative, code = _prepare_panel_codes(h)
    width = 0
    for b in range(bins):
        width = max(width, stops[b] - starts[b])
    tile = min(width, _EMISSION_SITE_TILE)
    pair_term = np.array(_CODE_PAIR_TERM, dtype=np.int8)
    bg_unc_term = pair_term[11]
    tiny = TINY_LIKELIHOOD
    for sample in prange(n):
        _emission_grid_sample(
            np.int64(sample), np.int64(bins), np.int64(k), np.int64(tile),
            gl, observed, cohort, starts, stops, np.bool_(want_code2),
            background, informative, code, pair_term, bg_unc_term, tiny, emission, em_unc, em_self_c2, em_c2_c2,
        )
    return emission, background, em_unc, em_self_c2, em_c2_c2


@kernel(
    overloads=(
        "i8[2]:?, f64[3], b[2], f64[3], i64[1], i64[1]",
        "i8[2]:?, f64[3], b[2], f64[3], i64[1]:ro, i64[1]:ro",
    ),
    cache=True, nogil=True,
)
def _emission_grid(h, gl, observed, cohort, starts, stops):
    """Per sample and bin, summed log emission of every copy-state pair plus panel-call background ALT frequency."""
    emission, background, _, _, _ = _emission_grid_core(h, gl, observed, cohort, starts, stops, np.bool_(False))
    return emission, background


@kernel(
    overloads=(
        "i8[2]:?, f64[3], b[2], f64[3], i64[1], i64[1]",
        "i8[2]:?, f64[3], b[2], f64[3], i64[1]:ro, i64[1]:ro",
    ),
    cache=True, nogil=True,
)
def _emission_grid_with_code2(h, gl, observed, cohort, starts, stops):
    """Single-pass baseline emission grid plus exact code=2 unary and self-homozygous emissions."""
    emission, _, em_unc, em_self_c2, _ = _emission_grid_core(h, gl, observed, cohort, starts, stops, np.bool_(True))
    return emission, em_unc, em_self_c2


def _emission_grid_with_code2_pair(h, gl, observed, cohort, starts, stops):
    """Single-pass baseline emission grid plus code=2 unary, self, and independent-pair ``em_c2_c2`` (A15-03)."""
    emission, _, em_unc, em_self_c2, em_c2_c2 = _emission_grid_core(
        ro_view(h), gl, observed, cohort, ro_view(starts), ro_view(stops), np.bool_(True)
    )
    return emission, em_unc, em_self_c2, em_c2_c2


@kernel(
    overloads="i64*5, f64[3], b[2], f64[3], i64[1]*3, f64[1], b[1], i8[2], i8[1], f64, f64[4]",
    cache=True, nogil=True,
)
def _emission_grid_blocks_sample(
    sample, m, k, s, tile, gl, observed, cohort, blocks, block_starts, offsets,
    background, informative, code, pair_term, tiny, emission,
):
    """Overwrite one sample's ``emission[sample, b]`` across ``blocks`` (outlined from ``_emission_grid_blocks``)."""
    terms = np.empty((tile, _EMISSION_TERMS))
    active_pos = np.empty(tile, dtype=np.int64)
    active_code = np.empty((k, tile), dtype=np.int8)
    for idx in range(m):
        b = blocks[idx]
        start = block_starts[idx]
        base_off = offsets[idx]
        span = offsets[idx + 1] - base_off
        for i in range(s):
            for j in range(s):
                emission[sample, b, i, j] = 0.0
        n_active = 0
        for off in range(span):
            pos = base_off + off
            site = start + off
            if not observed[sample, site] or not informative[pos]:
                continue
            _fill_site_terms(gl[sample, site], cohort[sample, site, 0], cohort[sample, site, 1], background[pos], tiny, terms[n_active])
            active_pos[n_active] = pos
            n_active += 1
            if n_active == tile:
                for i in range(k):
                    for m_idx in range(n_active):
                        active_code[i, m_idx] = code[i, active_pos[m_idx]]
                _accum_bin_pair_emissions(terms, active_code, pair_term, n_active, k, emission, sample, b)
                n_active = 0
        if n_active > 0:
            for i in range(k):
                for m_idx in range(n_active):
                    active_code[i, m_idx] = code[i, active_pos[m_idx]]
            _accum_bin_pair_emissions(terms, active_code, pair_term, n_active, k, emission, sample, b)


@kernel(
    overloads=(
        "i8[2]:?, f64[3], b[2], f64[3], i64[1]*3, f64[4]",
        "i8[2]:?, f64[3], b[2], f64[3], i64[1]:ro, i64[1]:ro, i64[1], f64[4]",
    ),
    cache=True, parallel=True, nogil=True,
)
def _emission_grid_blocks(h, gl, observed, cohort, starts, stops, blocks, emission):
    """Overwrite ``emission[:, b]`` for each bin ``b`` in ``blocks`` using masked alleles ``h``."""
    n = gl.shape[0]
    k = len(h)
    s = k + 1
    m = len(blocks)
    if m == 0:
        return
    offsets = np.empty(m + 1, dtype=np.int64)
    block_starts = np.empty(m, dtype=np.int64)
    offsets[0] = 0
    total_sites = 0
    width = 0
    for idx in range(m):
        b = blocks[idx]
        start_b = starts[b]
        block_starts[idx] = start_b
        span = stops[b] - start_b
        if span < 0:
            span = 0
        if span > width:
            width = span
        total_sites += span
        offsets[idx + 1] = total_sites
    background = np.empty(total_sites, dtype=np.float64)
    informative = np.empty(total_sites, dtype=np.bool_)
    code = np.empty((k, total_sites), dtype=np.int8)
    for idx in range(m):
        start = block_starts[idx]
        base_off = offsets[idx]
        span = offsets[idx + 1] - base_off
        for off in range(span):
            pos = base_off + off
            site = start + off
            called = 0
            alt = 0
            for i in range(k):
                if h[i, site] >= 0:
                    called += 1
                    alt += h[i, site]
                    code[i, pos] = h[i, site]
                else:
                    code[i, pos] = 2
            background[pos] = (1.0 + alt) / (2.0 + called)
            informative[pos] = called > 0
    tile = min(width, _EMISSION_SITE_TILE)
    pair_term = np.array(_CODE_PAIR_TERM, dtype=np.int8)
    tiny = TINY_LIKELIHOOD
    for sample in prange(n):
        _emission_grid_blocks_sample(
            np.int64(sample), np.int64(m), np.int64(k), np.int64(s), np.int64(tile),
            gl, observed, cohort, blocks, block_starts, offsets,
            background, informative, code, pair_term, tiny, emission,
        )


@kernel(overloads="f64[4], f64[4], i64[1]", cache=True, parallel=True, nogil=True)
def _copy_blocks(src, dst, blocks):
    """Copy ``src[:, b]`` into ``dst[:, b]`` for ``b`` in ``blocks`` without allocating a temporary."""
    n, _, s, _ = src.shape
    m = len(blocks)
    for sample in prange(n):
        for idx in range(m):
            b = blocks[idx]
            for i in range(s):
                for j in range(s):
                    dst[sample, b, i, j] = src[sample, b, i, j]


@kernel(overloads="f64[2], f64[1], f64", cache=True, nogil=True)
def _redraw_forward(x, pi, r):
    s = len(pi)
    out = np.empty_like(x)
    _redraw_forward_inplace(x, pi, r, np.empty(s), np.empty(s), np.bool_(False), out)
    return out


@kernel(overloads="f64[2], f64[1], f64", cache=True, nogil=True)
def _redraw_backward(x, pi, r):
    s = len(pi)
    out = np.empty_like(x)
    _redraw_backward_inplace(x, pi, r, np.empty(s), np.empty(s), np.bool_(False), out)
    return out


@kernel(overloads="f64[2]", cache=True, nogil=True)
def _lse_2d(a):
    """Exact 2D logsumexp returning -inf when every entry is -inf."""
    rows, cols = a.shape
    m = -np.inf
    for i in range(rows):
        for j in range(cols):
            if a[i, j] > m:
                m = a[i, j]
    if m == -np.inf:
        return -np.inf
    total = 0.0
    for i in range(rows):
        for j in range(cols):
            total += math.exp(a[i, j] - m)
    return m + math.log(total)


@kernel(overloads="f64[1]", cache=True, inline="always", nogil=True)
def _lse_1d(v):
    """Exact 1D logsumexp returning -inf when every entry is -inf."""
    m = -np.inf
    for i in range(len(v)):
        if v[i] > m:
            m = v[i]
    if m == -np.inf:
        return -np.inf
    acc = 0.0
    for i in range(len(v)):
        acc += math.exp(v[i] - m)
    return m + math.log(acc)


@kernel(overloads="f64", cache=True, inline="always", nogil=True)
def _redraw_log_coeffs(u):
    """Log-space diploid redraw weights ``(2 log(1-r), log(r(1-r)), 2 log r, active)`` for ``u = rate * dm``."""
    if u <= 0.0:
        return 0.0, 0.0, 0.0, False
    r = -math.expm1(-u)
    if r <= 0.0:
        return 0.0, 0.0, 0.0, False
    log_r = math.log(r)
    return -2.0 * u, log_r - u, 2.0 * log_r, True


@kernel(overloads="f64*4", cache=True, inline="always", nogil=True)
def _lse4(a, b, c, d):
    """Exact 4-way logsumexp with branchless cutoff for negligible terms (< max - 38, < 0.3 ULP in float64)."""
    m = a if a >= b else b
    m2 = c if c >= d else d
    if m2 > m:
        m = m2
    if m == -np.inf:
        return -np.inf
    acc = 0.0
    da = a - m
    if da > -38.0:
        acc += 1.0 if da == 0.0 else math.exp(da)
    db = b - m
    if db > -38.0:
        acc += 1.0 if db == 0.0 else math.exp(db)
    dc = c - m
    if dc > -38.0:
        acc += 1.0 if dc == 0.0 else math.exp(dc)
    dd = d - m
    if dd > -38.0:
        acc += 1.0 if dd == 0.0 else math.exp(dd)
    return m if acc == 1.0 else m + math.log(acc)


@kernel(overloads="f64[2], f64[1], f64, f64[1], f64[1], f64[1], b, f64[2]", cache=True, nogil=True)
def _redraw_forward_log_inplace(log_x, log_pi, u, log_row, log_col, buf, sym, out):
    """Zero-alloc exact log-space forward redraw transition exploiting symmetry and 4-way LSE."""
    s = len(log_pi)
    two_log_stay, log_r_stay, two_log_r, active = _redraw_log_coeffs(u)
    if not active:
        _copy_2d(log_x, out)
        return
    for i in range(s):
        log_row[i] = _lse_1d(log_x[i])
    if sym:
        for i in range(s):
            log_col[i] = log_row[i]
    else:
        for j in range(s):
            for i in range(s):
                buf[i] = log_x[i, j]
            log_col[j] = _lse_1d(buf)
    log_tot = _lse_1d(log_row)
    two_log_r_tot = two_log_r + log_tot
    for i in range(s):
        log_row[i] += log_r_stay
        log_col[i] += log_r_stay
    if sym:
        for i in range(s):
            ri = log_row[i]
            lpi = log_pi[i]
            rt_i = two_log_r_tot + lpi
            for j in range(i, s):
                lpj = log_pi[j]
                val = _lse4(
                    two_log_stay + log_x[i, j],
                    rt_i + lpj,
                    ri + lpj,
                    log_col[j] + lpi,
                )
                out[i, j] = val
                out[j, i] = val
    else:
        for i in range(s):
            ri = log_row[i]
            lpi = log_pi[i]
            rt_i = two_log_r_tot + lpi
            for j in range(s):
                lpj = log_pi[j]
                out[i, j] = _lse4(
                    two_log_stay + log_x[i, j],
                    rt_i + lpj,
                    ri + lpj,
                    log_col[j] + lpi,
                )


@kernel(overloads="f64[2], f64[1], f64, f64[1], f64[1], f64[1], b, f64[2]", cache=True, nogil=True)
def _redraw_backward_log_inplace(log_y, log_pi, u, log_row, log_col, buf, sym, out):
    """Zero-alloc exact log-space backward redraw transition exploiting symmetry and 4-way LSE."""
    s = len(log_pi)
    two_log_stay, log_r_stay, two_log_r, active = _redraw_log_coeffs(u)
    if not active:
        _copy_2d(log_y, out)
        return
    for i in range(s):
        for k in range(s):
            buf[k] = log_y[i, k] + log_pi[k]
        log_row[i] = _lse_1d(buf)
    if sym:
        for i in range(s):
            log_col[i] = log_row[i]
    else:
        for j in range(s):
            for k in range(s):
                buf[k] = log_y[k, j] + log_pi[k]
            log_col[j] = _lse_1d(buf)
    for i in range(s):
        buf[i] = log_pi[i] + log_row[i]
    log_tot = _lse_1d(buf)
    two_log_r_tot = two_log_r + log_tot
    for i in range(s):
        log_row[i] += log_r_stay
        log_col[i] += log_r_stay
    if sym:
        for i in range(s):
            ri = log_row[i]
            for j in range(i, s):
                val = _lse4(
                    two_log_stay + log_y[i, j],
                    two_log_r_tot,
                    ri,
                    log_col[j],
                )
                out[i, j] = val
                out[j, i] = val
    else:
        for i in range(s):
            ri = log_row[i]
            for j in range(s):
                out[i, j] = _lse4(
                    two_log_stay + log_y[i, j],
                    two_log_r_tot,
                    ri,
                    log_col[j],
                )


@kernel(overloads="f64[2], f64[1], f64", cache=True, nogil=True)
def _redraw_forward_log(log_x, log_pi, u):
    """Exact log-space forward redraw transition for scaled genetic distance ``u = rate * dm``."""
    s = len(log_pi)
    out = np.empty_like(log_x)
    _redraw_forward_log_inplace(log_x, log_pi, u, np.empty(s), np.empty(s), np.empty(s), np.bool_(False), out)
    return out


@kernel(overloads="f64[2], f64[1], f64", cache=True, nogil=True)
def _redraw_backward_log(log_y, log_pi, u):
    """Exact log-space backward redraw transition for scaled genetic distance ``u = rate * dm``."""
    s = len(log_pi)
    out = np.empty_like(log_y)
    _redraw_backward_log_inplace(log_y, log_pi, u, np.empty(s), np.empty(s), np.empty(s), np.bool_(False), out)
    return out


@kernel(overloads="i64, f64, f64[1]:ro, i64, f64", cache=True, nogil=True)
def _prepare_hmm_params(s, background_mass, intervals_morgans, bins, rate):
    """Build stationary prior ``pi``, ``log_pi``, ``pi_outer``, hoisted redraw array ``r_arr``, and ``has_tiny_edge``."""
    if s == 1:
        pi = np.ones(1, dtype=np.float64)
    else:
        pi = np.full(s, (1.0 - background_mass) / (s - 1), dtype=np.float64)
        pi[-1] = background_mass
    pi_outer = np.outer(pi, pi)
    log_pi = np.empty(s, dtype=np.float64)
    min_pos_pi = 1.0
    has_pos_pi = np.bool_(False)
    all_pos_pi = np.bool_(True)
    for i in range(s):
        if pi[i] > 0.0:
            log_pi[i] = math.log(pi[i])
            if not has_pos_pi or pi[i] < min_pos_pi:
                min_pos_pi = pi[i]
                has_pos_pi = np.bool_(True)
        else:
            log_pi[i] = -np.inf
            all_pos_pi = np.bool_(False)
    if not has_pos_pi:
        min_pos_pi = 0.0
    r_arr = np.empty(bins, dtype=np.float64)
    if bins > 0:
        r_arr[0] = 0.0
    has_tiny_edge = np.bool_((not has_pos_pi) or (min_pos_pi < _MIN_EDGE_FLOOR))
    for b in range(1, bins):
        u = rate * intervals_morgans[b - 1]
        rv = -math.expm1(-u) if u > 0.0 else 0.0
        r_arr[b] = rv
        if not has_tiny_edge and not (u > 0.0 and rv * min_pos_pi >= _MIN_EDGE_FLOOR):
            has_tiny_edge = np.bool_(True)
    return pi, log_pi, pi_outer, r_arr, np.bool_(has_tiny_edge), np.bool_(all_pos_pi)


@kernel(overloads="f64[4], i64", cache=True, inline="always", nogil=True)
def _is_sample_sym(log_em, sample):
    _, bins, s, _ = log_em.shape
    for b in range(bins):
        for i in range(s):
            for j in range(i + 1, s):
                if log_em[sample, b, i, j] != log_em[sample, b, j, i]:
                    return False
    return True


@kernel(overloads="f64[2], f64[2]", cache=True, inline="always", nogil=True)
def _copy_2d(src, dst):
    s = len(src)
    for i in range(s):
        for j in range(s):
            dst[i, j] = src[i, j]


@kernel(overloads="f64[2]", cache=True, inline="always", nogil=True)
def _normalize_inplace(mat):
    """Normalize a non-negative 2D matrix in-place; returns False on underflow or non-finite total."""
    s = len(mat)
    tot = 0.0
    for i in range(s):
        for j in range(s):
            tot += mat[i, j]
    if not (tot > _MIN_NORMAL and math.isfinite(tot)):
        return False
    inv = 1.0 / tot
    for i in range(s):
        for j in range(s):
            mat[i, j] *= inv
    return True


@kernel(overloads="f64[4], i64, i64, f64[1], b, b, f64[2]", cache=True, nogil=True)
def _extract_linear_e(log_em, sample, b, pi, sym, all_pos_pi, e_out):
    """Exponentiate max-shifted reachable log emissions into ``e_out`` (halves exp calls when ``sym`` is True)."""
    s = len(pi)
    m_e = -np.inf
    if sym and all_pos_pi:
        for i in range(s):
            for j in range(i, s):
                v = log_em[sample, b, i, j]
                if not (v <= m_e):
                    if math.isnan(v) or v == np.inf:
                        return False
                    m_e = v
        if not math.isfinite(m_e):
            return False
        for i in range(s):
            for j in range(i, s):
                ev = math.exp(log_em[sample, b, i, j] - m_e)
                e_out[i, j] = ev
                e_out[j, i] = ev
        return True
    for i in range(s):
        if pi[i] > 0.0:
            j_start = i if sym else 0
            for j in range(j_start, s):
                if pi[j] > 0.0:
                    v = log_em[sample, b, i, j]
                    if not (v <= m_e):
                        if math.isnan(v) or v == np.inf:
                            return False
                        m_e = v
    if not math.isfinite(m_e):
        return False
    for i in range(s):
        pi_i = pi[i] > 0.0
        j_start = i if sym else 0
        for j in range(j_start, s):
            ev = math.exp(log_em[sample, b, i, j] - m_e) if (pi_i and pi[j] > 0.0) else 0.0
            e_out[i, j] = ev
            if sym:
                e_out[j, i] = ev
    return True


@kernel(overloads="f64[4], i64, i64, f64[1], f64[2]", cache=True, nogil=True)
def _extract_log_e(log_em, sample, b, pi, log_e_out):
    """Max-shift reachable log emissions into ``log_e_out``, masking zero-prior states to -inf."""
    s = len(pi)
    m_e = -np.inf
    for i in range(s):
        if pi[i] > 0.0:
            for j in range(s):
                if pi[j] > 0.0:
                    v = log_em[sample, b, i, j]
                    if v > m_e:
                        m_e = v
    is_fin = math.isfinite(m_e)
    for i in range(s):
        pi_i = pi[i] > 0.0
        for j in range(s):
            if pi_i and pi[j] > 0.0:
                log_e_out[i, j] = (log_em[sample, b, i, j] - m_e) if is_fin else 0.0
            else:
                log_e_out[i, j] = -np.inf


@kernel(overloads="f64[2], f64[2], b", cache=True, nogil=True)
def _lin_fwd_update(x, e_b, sym):
    """Multiply ``x`` by ``e_b`` and normalize in-place; returns False on underflow."""
    s = len(x)
    tot = 0.0
    if sym:
        for i in range(s):
            for j in range(i, s):
                xv = x[i, j] * e_b[i, j]
                x[i, j] = xv
                x[j, i] = xv
                tot += xv if i == j else 2.0 * xv
        if not (tot > _MIN_NORMAL and math.isfinite(tot)):
            return False
        inv = 1.0 / tot
        for i in range(s):
            for j in range(i, s):
                xv = x[i, j] * inv
                x[i, j] = xv
                x[j, i] = xv
        return True
    for i in range(s):
        for j in range(s):
            xv = x[i, j] * e_b[i, j]
            x[i, j] = xv
            tot += xv
    if not (tot > _MIN_NORMAL and math.isfinite(tot)):
        return False
    inv = 1.0 / tot
    for i in range(s):
        for j in range(s):
            x[i, j] *= inv
    return True


@kernel(
    overloads="f64[2], f64[2], f64[1], f64, f64[1], f64[1], b, f64[2], f64[2]",
    cache=True, nogil=True,
)
def _lin_bwd_step(beta, e_b, pi, r, row, col, sym, x_tmp, beta_next):
    """Apply emission ``e_b`` and backward redraw transition into ``beta``; False on underflow."""
    s = len(pi)
    stay2, rs, rr = _redraw_coeffs(r)
    if sym:
        tot_pi = 0.0
        for i in range(s):
            acc = 0.0
            for j in range(s):
                bev = beta[i, j] * e_b[i, j]
                x_tmp[i, j] = bev
                acc += bev * pi[j]
            row[i] = acc
            tot_pi += pi[i] * acc
        rr_tot = rr * tot_pi
        tot_b = 0.0
        for i in range(s):
            ri = row[i]
            for j in range(i, s):
                bv = _redraw_backward_cell(x_tmp[i, j], ri, row[j], stay2, rs, rr_tot)
                beta_next[i, j] = bv
                tot_b += bv if i == j else 2.0 * bv
        if not (tot_b > _MIN_NORMAL and math.isfinite(tot_b)):
            return False
        inv = 1.0 / tot_b
        for i in range(s):
            for j in range(i, s):
                bv = beta_next[i, j] * inv
                beta[i, j] = bv
                beta[j, i] = bv
        return True
    for i in range(s):
        for j in range(s):
            x_tmp[i, j] = beta[i, j] * e_b[i, j]
    _redraw_backward_inplace(x_tmp, pi, r, row, col, sym, beta_next)
    if not _normalize_inplace(beta_next):
        return False
    _copy_2d(beta_next, beta)
    return True


@kernel(overloads="f64[2], f64[2], f64[1]", cache=True, nogil=True)
def _log_fwd_update(x, log_e, log_pi):
    """Add ``log_e`` to log-space ``x`` and log-normalize (resetting to ``log_pi`` outer sum if -inf)."""
    s = len(log_pi)
    for i in range(s):
        for j in range(s):
            x[i, j] += log_e[i, j]
    lse_x = _lse_2d(x)
    is_fin = math.isfinite(lse_x)
    for i in range(s):
        for j in range(s):
            x[i, j] = (x[i, j] - lse_x) if is_fin else (log_pi[i] + log_pi[j])


@kernel(overloads="f64[2]", cache=True, inline="always", nogil=True)
def _symmetrize_inplace(mat):
    """Replace ``mat`` in place with ``0.5 * (mat + mat.T)``."""
    s = len(mat)
    for i in range(s):
        for j in range(i + 1, s):
            avg = 0.5 * (mat[i, j] + mat[j, i])
            mat[i, j] = avg
            mat[j, i] = avg


@kernel(overloads="f64[2], f64[2]", cache=True, nogil=True)
def _normalise_log_bwd(src, dst):
    """Shift log-backward matrix ``src`` by its 2D logsumexp into ``dst`` (0.0 when non-finite)."""
    s = len(src)
    lse = _lse_2d(src)
    is_fin = math.isfinite(lse)
    for i in range(s):
        for j in range(s):
            dst[i, j] = (src[i, j] - lse) if is_fin else 0.0


@kernel(overloads="f64[2], f64[2], b", cache=True, nogil=True)
def _normalise_log_density_inplace(mat, pi_outer, symmetrize):
    """Exponentiate and normalize a 2D log-density in place (falling back to ``pi_outer`` if non-finite)."""
    s = len(mat)
    lse = _lse_2d(mat)
    is_fin = math.isfinite(lse)
    for i in range(s):
        for j in range(s):
            mat[i, j] = math.exp(mat[i, j] - lse) if is_fin else pi_outer[i, j]
    if symmetrize:
        _symmetrize_inplace(mat)


@kernel(overloads="f64[2], f64[2], f64[1], f64, f64[2]", cache=True, nogil=True)
def _log_bwd_step(beta, log_e, log_pi, u, tmp):
    """Apply ``log_e`` and exact log-space backward redraw into ``beta``."""
    s = len(log_pi)
    for i in range(s):
        for j in range(s):
            tmp[i, j] = beta[i, j] + log_e[i, j]
    _normalise_log_bwd(_redraw_backward_log(tmp, log_pi, u), beta)


@kernel(overloads="f64[2], f64, f64, i64", cache=True, inline="always", nogil=True)
def _bg_count_from_post(post, best, count_band, s):
    """Smallest background copy count (0, 1, 2) among state pairs within ``count_band`` of ``best``."""
    floor = best - count_band * best
    count = 2
    for i in range(s):
        bi_bg = 1 if i == s - 1 else 0
        for j in range(s):
            if post[i, j] >= floor:
                val = bi_bg + (1 if j == s - 1 else 0)
                if val < count:
                    count = val
    return count


def expected_background_copies(weights: np.ndarray) -> np.ndarray:
    """Continuous posterior expected background copy count ``E[bg | data] in [0, 2]`` (D05-29).

    Replaces the discrete ``count_band`` tie-step MAP slot count for smooth downstream consumers while
    leaving the ``int8`` ``slots`` contract unchanged. For any normalized ``(..., S, S)`` state-pair
    probability tensor whose last index ``S - 1`` is background, returns ``row_sum[-1] + col_sum[-1]``
    clipped to ``[0.0, 2.0]``, strictly invariant to founder-row permutations, 0/1 swaps, and mirroring.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim < 2 or w.shape[-1] != w.shape[-2]:
        raise ValueError(f"weights must have shape (..., S, S), got {w.shape}")
    if w.shape[-1] == 0:
        return np.zeros(w.shape[:-2], dtype=np.float64)
    bg = w[..., -1, :].sum(axis=-1) + w[..., :, -1].sum(axis=-1)
    return np.ascontiguousarray(np.clip(bg, 0.0, 2.0), dtype=np.float64)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _background_mean(post, s, normalizer):
    """Both marginal background masses, including the bin's own emission."""
    mass = 0.0
    for i in range(s):
        mass += post[i, s - 1] + post[s - 1, i]
    return min(2.0, max(0.0, mass / normalizer))


@kernel(
    overloads="i64*5, f64[4], f64[1]:ro, f64*2, f64[1]*2, f64[2], f64[1], b*2, i8[2], b[1], b, f64[2]",
    cache=True, nogil=True,
)
def _carrier_weights_lane(
    lane, active, n, bins, s, weights, intervals_morgans, rate, count_band,
    pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi, slots, is_log_out, write_is_log, expected,
):
    """Run one sample lane of ``_carrier_weights_kernel`` (outlined from ``prange``)."""
    predicted = np.empty((bins, s, s), dtype=np.float64)
    e_all = np.empty((bins, s, s), dtype=np.float64)
    x = np.empty((s, s), dtype=np.float64)
    x_next = np.empty((s, s), dtype=np.float64)
    beta = np.empty((s, s), dtype=np.float64)
    beta_next = np.empty((s, s), dtype=np.float64)
    row = np.empty(s, dtype=np.float64)
    col = np.empty(s, dtype=np.float64)
    log_w = np.empty((s, s), dtype=np.float64)
    log_post = np.empty((s, s), dtype=np.float64)
    buf = np.empty(s, dtype=np.float64)
    # Per-tiny-edge linear eligibility: even when one edge has r * min_pos_pi < _MIN_EDGE_FLOOR (e.g. 1e-60 M),
    # linear arithmetic remains exact whenever min_pos_pi >= _MIN_EDGE_FLOOR, every edge has r > 0, and every
    # reachable state after each tiny edge stays >= 1e-140 (guaranteeing predicted * beta >= 1e-280 >> _MIN_NORMAL).
    can_try_linear = not has_tiny_edge
    min_pos_pi = 1.0
    if has_tiny_edge:
        has_p = False
        for i in range(s):
            if pi[i] > 0.0:
                if not has_p or pi[i] < min_pos_pi:
                    min_pos_pi = pi[i]
                    has_p = True
        if has_p and min_pos_pi >= _MIN_EDGE_FLOOR:
            all_r_pos = True
            for b in range(1, bins):
                if not (r_arr[b] > 0.0 and intervals_morgans[b - 1] > 0.0):
                    all_r_pos = False
                    break
            can_try_linear = all_r_pos
    for sample in range(lane, n, active):
        sym = _is_sample_sym(weights, sample)
        ok = can_try_linear
        if ok:
            _copy_2d(pi_outer, x)
            for b in range(bins):
                if b:
                    _redraw_forward_inplace(x, pi, r_arr[b], row, col, sym, x_next)
                    x, x_next = x_next, x
                    if has_tiny_edge and r_arr[b] * min_pos_pi < _MIN_EDGE_FLOOR:
                        for i in range(s):
                            if pi[i] > 0.0:
                                j0 = i if sym else 0
                                for j in range(j0, s):
                                    if pi[j] > 0.0 and not (x[i, j] >= 1e-140):
                                        ok = False
                                        break
                            if not ok:
                                break
                        if not ok:
                            break
                if sym and all_pos_pi:
                    m_e = -np.inf
                    for i in range(s):
                        for j in range(i, s):
                            v = weights[sample, b, i, j]
                            if not (v <= m_e):
                                if math.isnan(v) or v == np.inf:
                                    ok = False
                                    break
                                m_e = v
                        if not ok:
                            break
                    if not ok or not math.isfinite(m_e):
                        ok = False
                        break
                    tot = 0.0
                    for i in range(s):
                        for j in range(i, s):
                            px = x[i, j]
                            predicted[b, i, j] = px
                            predicted[b, j, i] = px
                            ev = math.exp(weights[sample, b, i, j] - m_e)
                            e_all[b, i, j] = ev
                            e_all[b, j, i] = ev
                            xv = px * ev
                            x[i, j] = xv
                            x[j, i] = xv
                            tot += xv if i == j else 2.0 * xv
                    if not (tot > _MIN_NORMAL and math.isfinite(tot)):
                        ok = False
                        break
                    inv_tot = 1.0 / tot
                    for i in range(s):
                        for j in range(i, s):
                            xv = x[i, j] * inv_tot
                            x[i, j] = xv
                            x[j, i] = xv
                else:
                    _copy_2d(x, predicted[b])
                    if not _extract_linear_e(weights, sample, b, pi, sym, all_pos_pi, e_all[b]) or not _lin_fwd_update(x, e_all[b], sym):
                        ok = False
                        break
        if ok:
            beta[:, :] = 1.0
            for b in range(bins - 1, -1, -1):
                tot_w = 0.0
                tot_p = 0.0
                best = -1.0
                if sym:
                    for i in range(s):
                        for j in range(i, s):
                            wv = predicted[b, i, j] * beta[i, j]
                            predicted[b, i, j] = wv
                            tot_w += wv if i == j else 2.0 * wv
                            pv = wv * e_all[b, i, j]
                            x_next[i, j] = pv
                            x_next[j, i] = pv
                            tot_p += pv if i == j else 2.0 * pv
                            if pv > best:
                                best = pv
                    if not (tot_w > _MIN_NORMAL and math.isfinite(tot_w) and tot_p > _MIN_NORMAL and math.isfinite(tot_p)):
                        ok = False
                        break
                    inv_w = 1.0 / tot_w
                    for i in range(s):
                        for j in range(i, s):
                            wv = predicted[b, i, j] * inv_w
                            predicted[b, i, j] = wv
                            predicted[b, j, i] = wv
                else:
                    for i in range(s):
                        for j in range(s):
                            wv = predicted[b, i, j] * beta[i, j]
                            predicted[b, i, j] = wv
                            pv = wv * e_all[b, i, j]
                            x_next[i, j] = pv
                            tot_p += pv
                            if pv > best:
                                best = pv
                    if not (_normalize_inplace(predicted[b]) and tot_p > _MIN_NORMAL and math.isfinite(tot_p)):
                        ok = False
                        break
                slots[sample, b] = _bg_count_from_post(x_next, best, count_band, s)
                if expected.size:
                    expected[sample, b] = _background_mean(x_next, s, tot_p)
                if b:
                    if not _lin_bwd_step(beta, e_all[b], pi, r_arr[b], row, col, sym, x, beta_next):
                        ok = False
                        break
                    if has_tiny_edge and r_arr[b] * min_pos_pi < _MIN_EDGE_FLOOR:
                        for i in range(s):
                            if pi[i] > 0.0:
                                j0 = i if sym else 0
                                for j in range(j0, s):
                                    if pi[j] > 0.0 and not (beta[i, j] >= 1e-140):
                                        ok = False
                                        break
                            if not ok:
                                break
                        if not ok:
                            break
        if write_is_log:
            is_log_out[sample] = not ok
        if ok:
            weights[sample] = predicted
        else:
            for i in range(s):
                for j in range(s):
                    x[i, j] = log_pi[i] + log_pi[j]
            for b in range(bins):
                if b:
                    _redraw_forward_log_inplace(x, log_pi, rate * intervals_morgans[b - 1], row, col, buf, sym, x_next)
                    x, x_next = x_next, x
                _copy_2d(x, predicted[b])
                _extract_log_e(weights, sample, b, pi, e_all[b])
                _log_fwd_update(x, e_all[b], log_pi)
            beta[:, :] = 0.0
            for b in range(bins - 1, -1, -1):
                le_b = e_all[b]
                for i in range(s):
                    for j in range(s):
                        lw = predicted[b, i, j] + beta[i, j]
                        log_w[i, j] = lw
                        log_post[i, j] = lw + le_b[i, j]
                lse_w = _lse_2d(log_w)
                w_fin = math.isfinite(lse_w)
                for i in range(s):
                    for j in range(s):
                        weights[sample, b, i, j] = math.exp(log_w[i, j] - lse_w) if w_fin else pi_outer[i, j]
                lse_post = _lse_2d(log_post)
                if math.isfinite(lse_post):
                    best = -1.0
                    for i in range(s):
                        for j in range(s):
                            v = math.exp(log_post[i, j] - lse_post)
                            x_next[i, j] = v
                            if v > best:
                                best = v
                    slots[sample, b] = _bg_count_from_post(x_next, best, count_band, s)
                    if expected.size:
                        expected[sample, b] = _background_mean(x_next, s, 1.0)
                else:
                    slots[sample, b] = 0
                    if expected.size:
                        expected[sample, b] = 2.0 * pi[s - 1]
                if b:
                    for i in range(s):
                        for j in range(s):
                            log_post[i, j] = beta[i, j] + le_b[i, j]
                    _redraw_backward_log_inplace(log_post, log_pi, rate * intervals_morgans[b - 1], row, col, buf, sym, beta_next)
                    _normalise_log_bwd(beta_next, beta)


@kernel(
    overloads="f64[4], f64[1]:ro, f64*3, i64, b[1], b, f64[2]",
    cache=True, parallel=True, nogil=True,
)
def _carrier_weights_kernel(weights, intervals_morgans, rate, background_mass, count_band, lanes, is_log_out, write_is_log, expected):
    """Overwrite ``weights`` (log emissions on entry) with normalised cavity weights; return MAP background slots."""
    n, bins, s, _ = weights.shape
    if s <= 0:
        return np.zeros((n, bins), dtype=np.int8)
    slots = np.empty((n, bins), dtype=np.int8)
    pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi = _prepare_hmm_params(s, background_mass, intervals_morgans, bins, rate)
    active = min(n, max(1, lanes))
    for lane in prange(active):
        _carrier_weights_lane(
            np.int64(lane), np.int64(active), np.int64(n), np.int64(bins), np.int64(s),
            weights, intervals_morgans, rate, count_band,
            pi, log_pi, pi_outer, r_arr, np.bool_(has_tiny_edge), np.bool_(all_pos_pi),
            slots, is_log_out, np.bool_(write_is_log), expected,
        )
    return slots


def _carrier_weights_lanes_py(weights, intervals_morgans, rate, background_mass, count_band, lanes, is_log_out=None, expected_out=None):
    """Pure-Python entry point mirroring ``_carrier_weights_lanes`` for callers invoking ``.py_func``."""
    n, bins, s, _ = weights.shape
    if s <= 0:
        return np.zeros((n, bins), dtype=np.int8)
    slots = np.empty((n, bins), dtype=np.int8)
    iv_ro = ro_view(intervals_morgans)
    expected = np.empty((0, 0)) if expected_out is None else expected_out
    write_is_log = is_log_out is not None
    log_buf = is_log_out if write_is_log else np.empty(0, dtype=np.bool_)
    pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi = _prepare_hmm_params.py_func(
        s, float(background_mass), iv_ro, bins, float(rate)
    )
    active = min(n, max(1, int(lanes)))
    for lane in range(active):
        _carrier_weights_lane.py_func(
            lane, active, n, bins, s, weights, iv_ro, float(rate), float(count_band),
            pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi, slots, log_buf, write_is_log, expected,
        )
    return slots


# Samples whose zero-distance runs are collapsed at once (bytes of their collapsed log emissions; execution grain
# only: the slab is never smaller than one sample per lane).
_ZERO_RUN_SLAB_BYTES = 32 << 20


def _zero_run_plan(intervals_morgans, rate, background_mass, s, bins):
    """``(run starts int64[B'], intervals float64[B' - 1])`` of the chain whose bins joined by zero-distance edges
    are merged into runs, or None when there is no such edge or the merged chain is not one the linear recurrences
    cover (a prior or a positive edge below ``_MIN_EDGE_FLOOR``, a negative or non-finite distance)."""
    if bins < 2 or s < 1:
        return None
    morgans = np.asarray(intervals_morgans, dtype=np.float64)[: bins - 1]
    u = float(rate) * morgans
    zero = u == 0.0
    if not bool(zero.any()):
        return None
    if s == 1:
        min_pos_pi = 1.0
    else:
        positive = [p for p in ((1.0 - float(background_mass)) / (s - 1), float(background_mass)) if p > 0.0]
        if not positive:
            return None
        min_pos_pi = min(positive)
    if min_pos_pi < _MIN_EDGE_FLOOR:
        return None
    rest = u[~zero]
    if rest.size and not bool(np.all((rest > 0.0) & (-np.expm1(-rest) * min_pos_pi >= _MIN_EDGE_FLOOR))):
        return None
    starts = np.concatenate((np.zeros(1, dtype=np.int64), np.flatnonzero(~zero).astype(np.int64) + 1))
    return starts, np.ascontiguousarray(morgans[~zero])


@kernel(overloads="f64[4], i64[1]:ro, f64[4], i64", cache=True, parallel=True, nogil=True)
def _collapse_zero_runs(log_em, run_starts, out, lanes):
    """out[sample, r] = sum of the log emissions of run r's bins (bins [run_starts[r], run_starts[r + 1]))."""
    n, bins, s, _ = log_em.shape
    runs = run_starts.shape[0]
    active = min(n, max(1, lanes))
    for lane in prange(active):
        for sample in range(lane, n, active):
            for r in range(runs):
                lo = run_starts[r]
                hi = run_starts[r + 1] if r + 1 < runs else bins
                for i in range(s):
                    for j in range(s):
                        out[sample, r, i, j] = log_em[sample, lo, i, j]
                for b in range(lo + 1, hi):
                    for i in range(s):
                        for j in range(s):
                            out[sample, r, i, j] += log_em[sample, b, i, j]


@kernel(
    overloads="f64[4], f64[4], i64[1]:ro, i8[2], b[1], f64, i8[2], i64",
    cache=True, parallel=True, nogil=True,
)
def _expand_zero_runs(weights, run_cavity, run_starts, run_slots, is_log, background_mass, slots, lanes):
    """Overwrite ``weights`` (log emissions) with each bin's cavity weights from its run's (``run_cavity``, the
    cavity of the merged chain, which leaves out the whole run): a bin's cavity adds the log emissions of the run's
    other bins, in the log domain, and is normalised. Every bin of a run has the run's posterior, hence its slot.
    Samples flagged in ``is_log`` are left untouched for the caller."""
    n, bins, s, _ = weights.shape
    runs = run_starts.shape[0]
    active = min(n, max(1, lanes))
    for lane in prange(active):
        finite_sum = np.empty((s, s), dtype=np.float64)
        excluded = np.empty((s, s), dtype=np.int64)
        base = np.empty((s, s), dtype=np.float64)
        tmp = np.empty((s, s), dtype=np.float64)
        for sample in range(lane, n, active):
            if is_log[sample]:
                continue
            for r in range(runs):
                lo = run_starts[r]
                hi = run_starts[r + 1] if r + 1 < runs else bins
                if hi - lo == 1:
                    for i in range(s):
                        for j in range(s):
                            weights[sample, lo, i, j] = run_cavity[sample, r, i, j]
                    slots[sample, lo] = run_slots[sample, r]
                    continue
                for i in range(s):
                    for j in range(s):
                        cv = run_cavity[sample, r, i, j]
                        base[i, j] = math.log(cv) if cv > 0.0 else -np.inf
                        finite_sum[i, j] = 0.0
                        excluded[i, j] = 0
                for b in range(lo, hi):
                    for i in range(s):
                        for j in range(s):
                            v = weights[sample, b, i, j]
                            if v == -np.inf:
                                excluded[i, j] += 1
                            else:
                                finite_sum[i, j] += v
                for b in range(lo, hi):
                    top = -np.inf
                    for i in range(s):
                        for j in range(s):
                            x = -np.inf
                            if base[i, j] != -np.inf:
                                v = weights[sample, b, i, j]
                                if v == -np.inf:
                                    if excluded[i, j] == 1:
                                        x = base[i, j] + finite_sum[i, j]
                                elif excluded[i, j] == 0:
                                    x = base[i, j] + (finite_sum[i, j] - v)
                            tmp[i, j] = x
                            if x > top:
                                top = x
                    if math.isfinite(top):
                        tot = 0.0
                        for i in range(s):
                            for j in range(s):
                                ev = math.exp(tmp[i, j] - top)
                                tmp[i, j] = ev
                                tot += ev
                        inv = 1.0 / tot
                        for i in range(s):
                            for j in range(s):
                                weights[sample, b, i, j] = tmp[i, j] * inv
                    else:
                        # The log-space route's value for a bin without finite cavity mass (not reached after a
                        # linear pass over the merged chain, which needs positive mass in every run).
                        for i in range(s):
                            pi_i = background_mass if i == s - 1 else (1.0 - background_mass) / max(1, s - 1)
                            for j in range(s):
                                pi_j = background_mass if j == s - 1 else (1.0 - background_mass) / max(1, s - 1)
                                weights[sample, b, i, j] = 1.0 if s == 1 else pi_i * pi_j
                    slots[sample, b] = run_slots[sample, r]


def _carrier_weights_lanes(weights, intervals_morgans, rate, background_mass, count_band, lanes, is_log_out=None, expected_out=None):
    """Overwrite ``weights`` (log emissions on entry) with normalised cavity weights; return MAP background slots.

    Bins joined by zero-distance edges share one hidden state. Such runs are merged (their log emissions summed), the
    merged chain goes through the same kernel, and each bin's cavity is rebuilt from its run's in the log domain
    (``_expand_zero_runs``): the weights are those of the log-space recurrences over the unmerged chain, which a
    zero-distance edge otherwise forces on every sample, at the cost of the linear ones. A sample that needs the
    log-space route on the merged chain is redone on the unmerged chain, as is every chain ``_zero_run_plan``
    declines."""
    expected = np.empty((0, 0)) if expected_out is None else expected_out
    write_is_log = is_log_out is not None
    log_buf = is_log_out if write_is_log else np.empty(0, dtype=np.bool_)
    n, bins, s, _ = weights.shape
    iv_ro = ro_view(intervals_morgans)
    plan = _zero_run_plan(intervals_morgans, rate, background_mass, s, bins) if n > 0 else None
    if plan is None:
        return _carrier_weights_kernel(
            weights, iv_ro, float(rate), float(background_mass), float(count_band), int(lanes), log_buf, write_is_log, expected,
        )
    run_starts, run_intervals = plan
    run_starts = ro_view(run_starts)
    run_intervals = ro_view(run_intervals)
    runs = len(run_starts)
    lanes = max(1, int(lanes))
    slab = max(lanes, _ZERO_RUN_SLAB_BYTES // max(1, 8 * runs * s * s))
    slots = np.empty((n, bins), dtype=np.int8)
    unused = np.empty(0, dtype=np.bool_)
    for s0 in range(0, n, slab):
        s1 = min(n, s0 + slab)
        block = weights[s0:s1]
        merged = np.empty((s1 - s0, runs, s, s), dtype=np.float64)
        _collapse_zero_runs(block, run_starts, merged, lanes)
        flags = np.zeros(s1 - s0, dtype=np.bool_)
        run_mean = np.empty((s1 - s0, runs)) if expected.size else expected
        run_slots = _carrier_weights_kernel(
            merged, run_intervals, float(rate), float(background_mass), float(count_band), lanes, flags, True, run_mean,
        )
        _expand_zero_runs(block, merged, run_starts, run_slots, flags, float(background_mass), slots[s0:s1], lanes)
        if expected.size:
            # The latent state and posterior are common across a zero-distance run.
            for r, lo in enumerate(run_starts):
                hi = int(run_starts[r + 1]) if r + 1 < runs else bins
                expected[s0:s1, lo:hi] = run_mean[:, r:r + 1]
        del merged, run_mean
        redo = np.flatnonzero(flags)
        if len(redo):
            # A failed sample needs its full unmerged grid. Reuse the slab budget even for very few runs.
            retry_size = max(lanes, _ZERO_RUN_SLAB_BYTES // max(1, 8 * bins * s * s))
            for lo in range(0, len(redo), retry_size):
                rows = redo[lo : lo + retry_size]
                again = np.ascontiguousarray(block[rows])
                retry_mean = np.empty((len(rows), bins)) if expected.size else expected
                slots[s0 + rows] = _carrier_weights_kernel(
                    again, iv_ro, float(rate), float(background_mass), float(count_band), lanes, unused, False, retry_mean,
                )
                if expected.size:
                    expected[s0 + rows] = retry_mean
                block[rows] = again
                del again
        if write_is_log:
            is_log_out[s0:s1] = flags
    return slots


_carrier_weights_lanes.kernel_declaration = _carrier_weights_kernel.kernel_declaration  # type: ignore[attr-defined]
_carrier_weights_lanes.overloads = _carrier_weights_kernel.overloads  # type: ignore[attr-defined]
_carrier_weights_lanes.signatures = _carrier_weights_kernel.overloads.keys()  # type: ignore[attr-defined]
_carrier_weights_lanes.py_func = _carrier_weights_lanes_py  # type: ignore[attr-defined]


def _carrier_weights(weights, intervals_morgans, rate, background_mass, count_band, is_log_out=None, expected_out=None):
    lanes = min(int(weights.shape[0]), max(1, int(get_num_threads())))
    return _carrier_weights_lanes(weights, intervals_morgans, rate, background_mass, count_band, lanes, is_log_out, expected_out)


@kernel(
    overloads="i64*11, f64[4], f64[1]:ro, f64, b[1], f64[3]*2, i64[1], f64[3], f64[4], i64, f64[1]*2, f64[2], f64[1], b*2",
    cache=True, nogil=True,
)
def _cavity_span_lane(
    lane, active, n, span, s, lo, hi, n_sub, keep_span, keep_s, m_sel,
    log_em, intervals_morgans, rate, is_log, fwd_in, bwd_in, sel_offs, out_state, out_cav, mode,
    pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi,
):
    """Run one sample lane of ``_cavity_span_kernel`` (outlined from ``prange``)."""
    predicted = np.empty((keep_span, keep_s, keep_s), dtype=np.float64)
    e_all = np.empty((keep_span, keep_s, keep_s), dtype=np.float64)
    x = np.empty((s, s), dtype=np.float64)
    x_next = np.empty((s, s), dtype=np.float64)
    x_end = np.empty((s, s), dtype=np.float64)
    beta = np.empty((s, s), dtype=np.float64)
    beta_next = np.empty((s, s), dtype=np.float64)
    e_b = np.empty((s, s), dtype=np.float64)
    row = np.empty(s, dtype=np.float64)
    col = np.empty(s, dtype=np.float64)
    log_e = np.empty((s, s), dtype=np.float64)
    log_w = np.empty((s, s), dtype=np.float64)
    log_post = np.empty((s, s), dtype=np.float64)
    for sample in range(lane, n, active):
        use_log = bool(is_log[sample]) or has_tiny_edge
        ok = not use_log
        if ok:
            sym = _is_sample_sym(log_em, sample)
            if sym and (mode == 0 or mode == 2) and lo > 0:
                for i in range(s):
                    for j in range(i + 1, s):
                        if fwd_in[sample, i, j] != fwd_in[sample, j, i]:
                            sym = False
                            break
                    if not sym:
                        break
            if sym and (mode == 1 or mode == 2) and hi < n_sub:
                for i in range(s):
                    for j in range(i + 1, s):
                        if bwd_in[sample, i, j] != bwd_in[sample, j, i]:
                            sym = False
                            break
                    if not sym:
                        break
            if mode == 0 or mode == 2:
                if lo == 0:
                    _copy_2d(pi_outer, x)
                else:
                    _copy_2d(fwd_in[sample], x)
                for off in range(span):
                    b = lo + off
                    if b > 0:
                        _redraw_forward_inplace(x, pi, r_arr[b], row, col, sym, x_next)
                        x, x_next = x_next, x
                    if mode == 2:
                        _copy_2d(x, predicted[off])
                        if (
                            not _extract_linear_e(log_em, sample, off, pi, sym, all_pos_pi, e_all[off])
                            or not _lin_fwd_update(x, e_all[off], sym)
                        ):
                            ok = False
                            break
                    else:
                        if (
                            not _extract_linear_e(log_em, sample, off, pi, sym, all_pos_pi, e_b)
                            or not _lin_fwd_update(x, e_b, sym)
                        ):
                            ok = False
                            break
                if ok and (mode == 0 or len(out_state)):
                    _copy_2d(x, x_end)
            if ok and (mode == 1 or mode == 2):
                if hi == n_sub:
                    beta[:, :] = 1.0
                else:
                    _copy_2d(bwd_in[sample], beta)
                sel_ptr = m_sel - 1
                for off in range(span - 1, -1, -1):
                    b = lo + off
                    if mode == 2 and sel_ptr >= 0 and off == sel_offs[sel_ptr]:
                        for i in range(s):
                            for j in range(s):
                                out_cav[sample, sel_ptr, i, j] = predicted[off, i, j] * beta[i, j]
                        if not _normalize_inplace(out_cav[sample, sel_ptr]):
                            ok = False
                            break
                        sel_ptr -= 1
                        if sel_ptr < 0:
                            break
                    if (mode == 1 and b > 0) or (mode == 2 and off > 0):
                        if mode == 2:
                            if not _lin_bwd_step(beta, e_all[off], pi, r_arr[b], row, col, sym, x, beta_next):
                                ok = False
                                break
                        else:
                            if (
                                not _extract_linear_e(log_em, sample, off, pi, sym, all_pos_pi, e_b)
                                or not _lin_bwd_step(beta, e_b, pi, r_arr[b], row, col, sym, x, beta_next)
                            ):
                                ok = False
                                break
            if ok:
                if mode == 0 or (mode == 2 and len(out_state)):
                    _copy_2d(x_end, out_state[sample])
                elif mode == 1:
                    _copy_2d(beta, out_state[sample])
        if not ok:
            from_linear = not use_log
            if mode == 0 or mode == 2:
                if lo == 0:
                    for i in range(s):
                        for j in range(s):
                            x[i, j] = log_pi[i] + log_pi[j]
                elif from_linear:
                    for i in range(s):
                        for j in range(s):
                            v_in = fwd_in[sample, i, j]
                            x[i, j] = math.log(v_in) if v_in > 0.0 else -np.inf
                else:
                    _copy_2d(fwd_in[sample], x)
                for off in range(span):
                    b = lo + off
                    if b > 0:
                        x = _redraw_forward_log(x, log_pi, rate * intervals_morgans[b - 1])
                    if mode == 2:
                        _copy_2d(x, predicted[off])
                    _extract_log_e(log_em, sample, off, pi, log_e)
                    _log_fwd_update(x, log_e, log_pi)
                if mode == 0 or len(out_state):
                    _copy_2d(x, x_end)
            if mode == 1 or mode == 2:
                if hi == n_sub:
                    beta[:, :] = 0.0
                elif from_linear:
                    for i in range(s):
                        for j in range(s):
                            v_in = bwd_in[sample, i, j]
                            beta[i, j] = math.log(v_in) if v_in > 0.0 else -np.inf
                else:
                    _copy_2d(bwd_in[sample], beta)
                sel_ptr = m_sel - 1
                for off in range(span - 1, -1, -1):
                    b = lo + off
                    if mode == 2 and sel_ptr >= 0 and off == sel_offs[sel_ptr]:
                        for i in range(s):
                            for j in range(s):
                                log_w[i, j] = predicted[off, i, j] + beta[i, j]
                        lse_w = _lse_2d(log_w)
                        w_fin = math.isfinite(lse_w)
                        for i in range(s):
                            for j in range(s):
                                out_cav[sample, sel_ptr, i, j] = math.exp(log_w[i, j] - lse_w) if w_fin else pi_outer[i, j]
                        sel_ptr -= 1
                        if sel_ptr < 0:
                            break
                    if (mode == 1 and b > 0) or (mode == 2 and off > 0):
                        _extract_log_e(log_em, sample, off, pi, log_e)
                        _log_bwd_step(beta, log_e, log_pi, rate * intervals_morgans[b - 1], log_post)
            if mode == 0 or (mode == 2 and len(out_state)):
                if from_linear:
                    lse_x = _lse_2d(x_end)
                    x_fin = math.isfinite(lse_x)
                    for i in range(s):
                        for j in range(s):
                            out_state[sample, i, j] = math.exp(x_end[i, j] - lse_x) if x_fin else pi_outer[i, j]
                else:
                    _copy_2d(x_end, out_state[sample])
            elif mode == 1:
                if from_linear:
                    max_b = -np.inf
                    for i in range(s):
                        for j in range(s):
                            if beta[i, j] > max_b:
                                max_b = beta[i, j]
                    b_fin = math.isfinite(max_b)
                    for i in range(s):
                        for j in range(s):
                            out_state[sample, i, j] = math.exp(beta[i, j] - max_b) if b_fin else 1.0
                else:
                    _copy_2d(beta, out_state[sample])


@kernel(
    overloads="f64[4], f64[1]:ro, i64*3, f64, b[1], f64[3]*2, i64[1], f64[3], f64[4], i64*2, f64[1]*2, f64[2], f64[1], b*2",
    cache=True, parallel=True, nogil=True,
)
def _cavity_span_kernel(
    log_em, intervals_morgans, lo, hi, n_sub, rate,
    is_log, fwd_in, bwd_in, sel_offs, out_state, out_cav, mode, lanes,
    pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi,
):
    """Exact linear/log diploid redraw continuation over sub-bins ``[lo, hi)`` (``log_em`` has shape ``[N, hi-lo, S, S]``)."""
    n, span, s, _ = log_em.shape
    if n <= 0 or s <= 0:
        return
    active = min(n, max(1, lanes))
    keep_span = span if (mode == 2 and span > 0) else 1
    keep_s = s if (mode == 2 and span > 0) else 1
    m_sel = len(sel_offs)
    for lane in prange(active):
        _cavity_span_lane(
            np.int64(lane), np.int64(active), np.int64(n), np.int64(span), np.int64(s),
            np.int64(lo), np.int64(hi), np.int64(n_sub), np.int64(keep_span), np.int64(keep_s), np.int64(m_sel),
            log_em, intervals_morgans, rate, is_log, fwd_in, bwd_in, sel_offs, out_state, out_cav, np.int64(mode),
            pi, log_pi, pi_outer, r_arr, np.bool_(has_tiny_edge), np.bool_(all_pos_pi),
        )


def _cavity_span_lanes(
    log_em, intervals_morgans, lo, hi, n_sub, rate, background_mass,
    is_log, fwd_in, bwd_in, sel_offs, out_state, out_cav, mode, lanes,
    params=None,
):
    """Exact linear/log diploid redraw continuation over sub-bins ``[lo, hi)`` (``log_em`` has shape ``[N, hi-lo, S, S]``).

    ``mode == 0`` propagates ``fwd_in`` (filtered state after ``lo - 1``; ignored if ``lo == 0``) forward to ``out_state``.
    ``mode == 1`` propagates ``bwd_in`` (beta after stepping back from ``hi``; ignored if ``hi == n_sub``) backward to ``out_state``.
    ``mode == 2`` computes normalised cavity weights at sorted offsets ``sel_offs`` into ``out_cav``
    and optionally writes the forward continuation (when ``out_state`` is supplied).
    """
    iv = ro_view(intervals_morgans)
    if params is None:
        params = _prepare_hmm_params(log_em.shape[2], float(background_mass), iv, int(n_sub), float(rate))
    return _cavity_span_kernel(
        log_em, iv, int(lo), int(hi), int(n_sub), float(rate),
        is_log, fwd_in, bwd_in, sel_offs, out_state, out_cav, int(mode), int(lanes), *params,
    )


_cavity_span_lanes.kernel_declaration = _cavity_span_kernel.kernel_declaration  # type: ignore[attr-defined]
_cavity_span_lanes.overloads = _cavity_span_kernel.overloads  # type: ignore[attr-defined]
_cavity_span_lanes.signatures = _cavity_span_kernel.overloads.keys()  # type: ignore[attr-defined]


def block_recombination_probability(
    intervals_morgans: np.ndarray,
    rate: float,
    bins: int,
    *,
    spans_morgans: np.ndarray | None = None,
) -> np.ndarray:
    """float64[bins]: per-bin within-block recombination probability from the HMM genetic map."""
    count = int(bins)
    if spans_morgans is not None:
        span_arr = np.asarray(spans_morgans, dtype=np.float64)
        if len(span_arr) < count:
            raise ValueError(f"spans_morgans length {len(span_arr)} is smaller than bins {count}")
        span = np.maximum(span_arr[:count], 0.0)
    else:
        span = np.zeros(count, dtype=np.float64)
        if count >= 2 and len(intervals_morgans) >= count - 1:
            iv = np.maximum(np.asarray(intervals_morgans[: count - 1], dtype=np.float64), 0.0)
            span[0], span[-1] = iv[0], iv[-1]
            if count > 2:
                span[1:-1] = 0.5 * (iv[:-1] + iv[1:])
    rho = -np.expm1(-(max(0.0, float(rate)) * span))
    return np.ascontiguousarray(np.clip(rho, _MIN_BLOCK_RECOMB, _MAX_BLOCK_RECOMB), dtype=np.float64)


@kernel(overloads="f64*3", cache=True, inline="always", nogil=True)
def _mix_log_bf(delta, log_stay, log_switch):
    """Exact log((1 - rho) * exp(delta) + rho) without overflow/underflow; 0 at delta == 0."""
    return log_add(delta + log_stay, log_switch)


@kernel(
    overloads="f64[2], f64[4], f64[3], f64[2], b[2]:ro, f64[2]:ro, b, i64*5, f64, f64",
    cache=True, nogil=True,
)
def _founder_bin_delta(
    c_mat, em_full, em_unc, em_self_c2, unmasked_sub, em_c2_c2, apply_partner_mask, sample, u, r, k, s, ls, lsw
):
    """Accumulate (mass, delta_own, delta_mix) for one (sample, sub-bin u, founder r) under cavity ``c_mat``."""
    mass = 0.0
    delta = 0.0
    mix = 0.0
    w_rr = c_mat[r, r]
    if w_rr > 0.0:
        d_rr = em_full[sample, u, r, r] - em_self_c2[sample, u]
        mass += w_rr
        delta += w_rr * d_rr
        mix += w_rr * _mix_log_bf(d_rr, ls, lsw)
    for j in range(s):
        if j == r:
            continue
        w_rj = c_mat[r, j] + c_mat[j, r]
        if w_rj > 0.0:
            if apply_partner_mask and j < k and unmasked_sub[j, u]:
                d_rj = em_unc[sample, u, r] - em_c2_c2[sample, u]
            else:
                d_rj = em_full[sample, u, r, j] - em_unc[sample, u, j]
            mass += w_rj
            delta += w_rj * d_rj
            mix += w_rj * _mix_log_bf(d_rj, ls, lsw)
    return mass, delta, mix


@kernel(
    overloads="i64*4, f64[4]*2, f64[3], f64[2], f64[1], b[2]:ro, f64[2]:ro, b, f64[2]*3",
    cache=True, nogil=True,
)
def _cavity_block_stats_bin(
    b, n, k, s, cavity, em_full, em_unc, em_self_c2, block_recomb, unmasked_sub, em_c2_c2, apply_partner_mask,
    car_mass, delta_own, delta_mix,
):
    """Stream per-founder stats for one bin ``b`` (outlined from ``_cavity_block_stats_kernel`` ``prange``)."""
    rho = block_recomb[b]
    ls = np.log1p(-rho)
    lsw = np.log(rho)
    for r in range(k):
        mass = 0.0
        delta = 0.0
        mix = 0.0
        for sample in range(n):
            m_u, do_u, dm_u = _founder_bin_delta(
                cavity[sample, b], em_full, em_unc, em_self_c2, unmasked_sub, em_c2_c2,
                apply_partner_mask, sample, b, r, k, s, ls, lsw,
            )
            mass += m_u
            delta += do_u
            mix += dm_u
        car_mass[r, b] = mass
        delta_own[r, b] = delta
        delta_mix[r, b] = mix


@kernel(
    overloads="f64[4]*2, f64[3], f64[2], f64[1], b[2]:ro, f64[2]:ro, b",
    cache=True, parallel=True, nogil=True,
)
def _cavity_block_stats_kernel(
    cavity, em_full, em_unc, em_self_c2, block_recomb, unmasked_sub, em_c2_c2, apply_partner_mask
):
    """Stream per-(founder, bin) expected carrier mass, raw delta_own, and recombinant-aware delta_mix (A15-03)."""
    n, bins, s, _ = cavity.shape
    k = s - 1
    car_mass = np.zeros((k, bins))
    delta_own = np.zeros((k, bins))
    delta_mix = np.zeros((k, bins))
    for b in prange(bins):
        _cavity_block_stats_bin(
            np.int64(b), n, k, s, cavity, em_full, em_unc, em_self_c2, block_recomb,
            unmasked_sub, em_c2_c2, apply_partner_mask, car_mass, delta_own, delta_mix,
        )
    return car_mass, delta_own, delta_mix


def _cavity_block_stats(cavity, em_full, em_unc, em_self_c2, block_recomb, unmasked_sub=None, em_c2_c2=None):
    """Stream per-(founder, bin) expected carrier mass, raw delta_own, and recombinant-aware delta_mix (A15-03)."""
    apply_pm = unmasked_sub is not None and em_c2_c2 is not None
    pm_arr = ro_view(unmasked_sub) if apply_pm else ro_view(np.empty((0, 0), dtype=np.bool_))
    c2_arr = ro_view(em_c2_c2) if apply_pm else ro_view(np.empty((0, 0), dtype=np.float64))
    return _cavity_block_stats_kernel(
        cavity, em_full, em_unc, em_self_c2, block_recomb, pm_arr, c2_arr, apply_pm
    )


_cavity_block_stats.kernel_declaration = _cavity_block_stats_kernel.kernel_declaration  # type: ignore[attr-defined]
_cavity_block_stats.overloads = _cavity_block_stats_kernel.overloads  # type: ignore[attr-defined]
_cavity_block_stats.signatures = _cavity_block_stats_kernel.overloads.keys()  # type: ignore[attr-defined]


@kernel(overloads="b, f64[2]*4", cache=True, nogil=True)
def _prepare_pair_density(ok_linear, fwd, bwd, pi_outer, out_c):
    """Combine forward/backward messages into a normalized, symmetrized density in ``out_c``."""
    s = len(pi_outer)
    if ok_linear:
        for i in range(s):
            for j in range(s):
                out_c[i, j] = fwd[i, j] * bwd[i, j]
        if not _normalize_inplace(out_c):
            return False
        _symmetrize_inplace(out_c)
        return True
    for i in range(s):
        for j in range(s):
            out_c[i, j] = fwd[i, j] + bwd[i, j]
    _normalise_log_density_inplace(out_c, pi_outer, np.bool_(True))
    return True


@kernel(overloads="b, f64[2]*3, f64[1], f64[2]*2", cache=True, nogil=True)
def _prepare_lr_density(ok_linear, pred_s0, beta_s1, pi_outer, log_pi, l_mat, r_mat):
    """Populate normalized, symmetrized strictly-left ``l_mat`` and strictly-right ``r_mat`` densities."""
    s = len(pi_outer)
    if ok_linear:
        for i in range(s):
            for j in range(s):
                l_mat[i, j] = pred_s0[i, j]
                r_mat[i, j] = beta_s1[i, j] * pi_outer[i, j]
        if not (_normalize_inplace(l_mat) and _normalize_inplace(r_mat)):
            return False
        _symmetrize_inplace(l_mat)
        _symmetrize_inplace(r_mat)
        return True
    for i in range(s):
        for j in range(s):
            l_mat[i, j] = pred_s0[i, j]
            r_mat[i, j] = beta_s1[i, j] + (log_pi[i] + log_pi[j])
    _normalise_log_density_inplace(l_mat, pi_outer, np.bool_(True))
    _normalise_log_density_inplace(r_mat, pi_outer, np.bool_(True))
    return True


@kernel(
    overloads="b, f64[2], f64[2], f64[1], f64[1], f64[2], f64*3, f64[2], f64[2], f64[1], f64[1], f64[2]",
    cache=True, nogil=True,
)
def _combine_span_cavity(ok_linear, pred_s0, beta_s1, pi, log_pi, pi_outer, rate, d_left, d_right, fwd_u, bwd_u, row_tmp, col_tmp, out_c):
    """Exact whole-block cavity at internal offset ``(d_left, d_right)`` via Li-Stephens semigroup (A15-02)."""
    if ok_linear:
        if d_left > 0.0:
            _redraw_forward_inplace(pred_s0, pi, -math.expm1(-(rate * d_left)), row_tmp, col_tmp, np.bool_(False), fwd_u)
        else:
            _copy_2d(pred_s0, fwd_u)
        if d_right > 0.0:
            _redraw_backward_inplace(beta_s1, pi, -math.expm1(-(rate * d_right)), row_tmp, col_tmp, np.bool_(False), bwd_u)
        else:
            _copy_2d(beta_s1, bwd_u)
        return _prepare_pair_density(np.bool_(True), fwd_u, bwd_u, pi_outer, out_c)
    lf = _redraw_forward_log(pred_s0, log_pi, rate * d_left)
    lb = _redraw_backward_log(beta_s1, log_pi, rate * d_right)
    return _prepare_pair_density(np.bool_(False), lf, lb, pi_outer, out_c)


@kernel(overloads="f64[2], i64[1], i64*3, f64, f64[3], i64, i64", cache=True, nogil=True)
def _accum_excess_mass(mat, cls_members, m0, m1, s, weight, buf, off, a_idx):
    """Accumulate O(|C| * S) weighted symmetrized excess carrier mass for twin class ``[m0, m1)`` on ``mat``."""
    d1, d2, d_arg = -1.0, -1.0, -1
    for idx_m in range(m0, m1):
        t = cls_members[idx_m]
        v = mat[t, t]
        if v > d1:
            d2, d1, d_arg = d1, v, t
        elif v > d2:
            d2 = v
    for j in range(s):
        c1, c2, c_arg = -1.0, -1.0, -1
        for idx_m in range(m0, m1):
            t = cls_members[idx_m]
            v = mat[t, j]
            if v > c1:
                c2, c1, c_arg = c1, v, t
            elif v > c2:
                c2 = v
        for idx_m in range(m0, m1):
            r = cls_members[idx_m]
            other = c2 if r == c_arg else c1
            if j == r:
                od = d2 if r == d_arg else d1
                if od > other:
                    other = od
                if mat[r, r] > other:
                    buf[off, r, a_idx] += weight * (mat[r, r] - other)
            elif mat[r, j] > other:
                buf[off, r, a_idx] += weight * 2.0 * (mat[r, j] - other)


@kernel(overloads="f64[2], f64[4], f64[3], f64[2], f64[2]:ro, b[2]:ro, b, i64*5, f64, f64", cache=True, inline="always", nogil=True)
def _partner_bin_delta(
    c_mat, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub, apply_partner_mask, sample, u, r, k, s, ls, lsw
):
    """Dispatch ``_founder_bin_delta`` with optional runtime A15-03 unmasked-partner code=2 masking."""
    return _founder_bin_delta(
        c_mat, em_full, em_unc, em_self_c2, partner_unmasked_sub, em_c2_c2, apply_partner_mask, sample, u, r, k, s, ls, lsw
    )


@kernel(
    overloads=(
        "i64*7, b, f64[2], f64[2], f64[1], f64[2], f64[1], f64[1]:ro, f64, i64[1]*3, f64[4], f64[3], f64[2], "
        "b[2]:ro, f64[2]:ro, b, f64[1], f64[1], f64[2]*6, f64[1], f64[1], f64[3]*5"
    ),
    cache=True, nogil=True,
)
def _accum_block_rescue(
    sample, off, a_idx, s0, s1, k, s, ok_linear, pred_s0, beta_s1, pi, pi_outer, log_pi,
    intervals_morgans, rate, cls_offsets, mem_offsets, cls_members, em_full, em_unc, em_self_c2,
    unmasked_sub, em_c2_c2, apply_partner_mask, log_stay, log_switch, l_mat, r_mat, c_mat, fwd_u, bwd_u, c_u,
    row_tmp, col_tmp, l_buf, r_buf, c_buf, do_buf, dm_buf,
):
    """Evaluate strictly-left L, strictly-right R, and midpoint whole-block cavity C excess masses plus
    whole-block delta_own / delta_mix for one sample and active block ``b = [s0, s1)`` (A15-02, A15-03)."""
    if not _prepare_lr_density(ok_linear, pred_s0, beta_s1, pi_outer, log_pi, l_mat, r_mat):
        return False
    span_int = 0.0
    for v in range(s0, s1 - 1):
        if intervals_morgans[v] > 0.0:
            span_int += intervals_morgans[v]
    d_mid = 0.5 * span_int
    if not _combine_span_cavity(ok_linear, pred_s0, beta_s1, pi, log_pi, pi_outer, rate, d_mid, d_mid, fwd_u, bwd_u, row_tmp, col_tmp, c_mat):
        return False
    for r in range(k):
        l_buf[off, r, a_idx] = 0.0
        r_buf[off, r, a_idx] = 0.0
        c_buf[off, r, a_idx] = 0.0
        do_buf[off, r, a_idx] = 0.0
        dm_buf[off, r, a_idx] = 0.0
    c_start, c_stop = cls_offsets[a_idx], cls_offsets[a_idx + 1]
    for cls_i in range(c_start, c_stop):
        m0, m1 = mem_offsets[cls_i], mem_offsets[cls_i + 1]
        _accum_excess_mass(l_mat, cls_members, m0, m1, s, 1.0, l_buf, off, a_idx)
        _accum_excess_mass(r_mat, cls_members, m0, m1, s, 1.0, r_buf, off, a_idx)
        _accum_excess_mass(c_mat, cls_members, m0, m1, s, 1.0, c_buf, off, a_idx)
    multi_span = (s1 - s0 > 1) and (span_int > 0.0)
    span = s1 - s0
    suffix = np.empty(span if multi_span else 0, dtype=np.float64)
    if multi_span:
        acc = 0.0
        suffix[span - 1] = 0.0
        for off_u in range(span - 2, -1, -1):
            iv_v = intervals_morgans[s0 + off_u]
            if iv_v > 0.0:
                acc += iv_v
            suffix[off_u] = acc
    d_left = 0.0
    for u in range(s0, s1):
        if multi_span:
            d_right = suffix[u - s0]
            if not _combine_span_cavity(ok_linear, pred_s0, beta_s1, pi, log_pi, pi_outer, rate, d_left, d_right, fwd_u, bwd_u, row_tmp, col_tmp, c_u):
                return False
            if u < s1 - 1 and intervals_morgans[u] > 0.0:
                d_left += intervals_morgans[u]
            c_use = c_u
        else:
            c_use = c_mat
        ls_u, lsw_u = log_stay[u], log_switch[u]
        for cls_i in range(c_start, c_stop):
            for idx_m in range(mem_offsets[cls_i], mem_offsets[cls_i + 1]):
                r = cls_members[idx_m]
                _, do_u, dm_u = _founder_bin_delta(
                    c_use, em_full, em_unc, em_self_c2, unmasked_sub, em_c2_c2, apply_partner_mask,
                    sample, u, r, k, s, ls_u, lsw_u,
                )
                do_buf[off, r, a_idx] += do_u
                dm_buf[off, r, a_idx] += dm_u
    return True


@kernel(overloads="b[1], i64[1]*2, i64[2], i64*2, b", cache=True, nogil=True)
def _build_active_block_classes(active_blocks, blk_sub_starts, blk_sub_stops, class_id, n_sub, k, eval_all_rows):
    """Build CSR twin-class tables and sub-bin boundary maps for active rescue blocks."""
    n_blk = len(blk_sub_starts)
    active_idx = np.empty(n_blk, dtype=np.int64)
    start_sub_to_active = np.full(n_sub, -1, dtype=np.int64)
    end_sub_to_active = np.full(n_sub, -1, dtype=np.int64)
    cls_offsets = np.empty(n_blk + 1, dtype=np.int64)
    mem_offsets = np.empty(n_blk * max(1, k // 2) + 1, dtype=np.int64)
    cls_members = np.empty(n_blk * max(1, k), dtype=np.int64)
    seen_row = np.empty(k, dtype=np.bool_)
    tmp_members = np.empty(k, dtype=np.int64)
    n_active = n_classes = n_members = 0
    max_span = 1
    cls_offsets[0] = mem_offsets[0] = 0
    for b in range(n_blk):
        if not active_blocks[b]:
            continue
        s0, s1 = blk_sub_starts[b], blk_sub_stops[b]
        if s0 < 0 or s1 <= s0 or s1 > n_sub:
            continue
        include = eval_all_rows
        if not eval_all_rows:
            seen_row[:] = False
            blk_classes_start = n_classes
            for r in range(k):
                if seen_row[r] or class_id[r, b] < 0:
                    continue
                cid = class_id[r, b]
                seen_row[r] = True
                cnt = 1
                tmp_members[0] = r
                for t in range(r + 1, k):
                    if (not seen_row[t]) and class_id[t, b] == cid:
                        seen_row[t] = True
                        tmp_members[cnt] = t
                        cnt += 1
                if cnt >= 2:
                    for idx_m in range(cnt):
                        cls_members[n_members] = tmp_members[idx_m]
                        n_members += 1
                    n_classes += 1
                    mem_offsets[n_classes] = n_members
            include = n_classes > blk_classes_start
        if include:
            active_idx[n_active] = b
            start_sub_to_active[s0] = n_active
            end_sub_to_active[s1 - 1] = n_active
            if s1 - s0 > max_span:
                max_span = s1 - s0
            n_active += 1
            cls_offsets[n_active] = n_classes
    return active_idx, start_sub_to_active, end_sub_to_active, cls_offsets, mem_offsets, cls_members, n_active, max_span


# Maximum reduction payload per simultaneous rescue chunk, with a floor of one sample.
_RESCUE_REDUCTION_BYTES = 8 << 20


@kernel(overloads="i64*6", cache=True, nogil=True)
def _rescue_chunk_plan(n, n_sub, s, lanes, per_lane_pred, per_sample_buf):
    """Choose ``(lane_cap, chunk)`` bounding scratch to ``active * n_sub * S^2 * 8`` and reduction buffers to 8 MiB."""
    active = min(n, max(1, lanes))
    if active == 1:
        return 1, 1
    scratch_budget = 8 * active * n_sub * s * s
    per_lane_total = per_lane_pred + per_sample_buf
    lane_cap = max(1, min(active, scratch_budget // per_lane_total if per_lane_total > 0 else active))
    buf_cap = min(_RESCUE_REDUCTION_BYTES, scratch_budget - lane_cap * per_lane_pred)
    target_chunk = n if per_sample_buf <= 0 else (1 if buf_cap <= 0 else max(1, min(64, buf_cap // per_sample_buf)))
    chunk = lane_cap if (target_chunk < lane_cap and lane_cap * per_sample_buf <= _RESCUE_REDUCTION_BYTES) else target_chunk
    chunk = min(n, chunk)
    return min(lane_cap, chunk), chunk


@kernel(
    overloads="f64[4], i64, f64[1], f64[2], f64[1], b, b, i64[1], f64[3], f64[2]*3, f64[1]*2",
    cache=True, nogil=True,
)
def _forward_active_linear(log_em, sample, pi, pi_outer, r_arr, sym, all_pos_pi, start_sub_to_active, predicted, x, x_next, e_b, row, col):
    """Linear-space forward sweep storing predicted densities at ``start_sub_to_active`` boundaries."""
    n_sub = log_em.shape[1]
    _copy_2d(pi_outer, x)
    for u in range(n_sub):
        if u:
            _redraw_forward_inplace(x, pi, r_arr[u], row, col, sym, x_next)
            x, x_next = x_next, x
        a_start = start_sub_to_active[u]
        if a_start >= 0:
            _copy_2d(x, predicted[a_start])
        if not _extract_linear_e(log_em, sample, u, pi, sym, all_pos_pi, e_b) or not _lin_fwd_update(x, e_b, sym):
            return False
    return True


@kernel(
    overloads="f64[4], i64, f64[1], f64[1], f64[1]:ro, f64, i64[1], f64[3], f64[2]*2",
    cache=True, nogil=True,
)
def _forward_active_log(log_em, sample, pi, log_pi, intervals_morgans, rate, start_sub_to_active, predicted, x, log_e):
    """Exact log-space forward sweep storing log-predicted densities at ``start_sub_to_active`` boundaries."""
    n_sub, s = log_em.shape[1], len(pi)
    for i in range(s):
        for j in range(s):
            x[i, j] = log_pi[i] + log_pi[j]
    for u in range(n_sub):
        if u:
            x = _redraw_forward_log(x, log_pi, rate * intervals_morgans[u - 1])
        a_start = start_sub_to_active[u]
        if a_start >= 0:
            _copy_2d(x, predicted[a_start])
        _extract_log_e(log_em, sample, u, pi, log_e)
        _log_fwd_update(x, log_e, log_pi)


@kernel(
    overloads="b, b, i64*2, f64[2]*2, f64[1]*2, f64[1]:ro, f64, f64[1]*3, f64[3]*2",
    cache=True, nogil=True,
)
def _propagate_span_cavity(is_lin, sym, s0, span, pred_s0, beta_s1, pi, r_arr, intervals_morgans, rate, log_pi, row, col, fwd_sub, bwd_sub):
    """Propagate zero-emission forward/backward messages across ``span`` internal sub-bins starting at ``s0``."""
    _copy_2d(pred_s0, fwd_sub[0])
    _copy_2d(beta_s1, bwd_sub[span - 1])
    if is_lin:
        for m_i in range(1, span):
            _redraw_forward_inplace(fwd_sub[m_i - 1], pi, r_arr[s0 + m_i], row, col, sym, fwd_sub[m_i])
        for m_i in range(span - 2, -1, -1):
            _redraw_backward_inplace(bwd_sub[m_i + 1], pi, r_arr[s0 + m_i + 1], row, col, sym, bwd_sub[m_i])
            if not _normalize_inplace(bwd_sub[m_i]):
                return False
        return True
    for m_i in range(1, span):
        _copy_2d(_redraw_forward_log(fwd_sub[m_i - 1], log_pi, rate * intervals_morgans[s0 + m_i - 1]), fwd_sub[m_i])
    for m_i in range(span - 2, -1, -1):
        _normalise_log_bwd(_redraw_backward_log(bwd_sub[m_i + 1], log_pi, rate * intervals_morgans[s0 + m_i]), bwd_sub[m_i])
    return True


@kernel(
    overloads="f64[2], f64[4], f64[3], f64[2], f64[2]:ro, b[2]:ro, b, i64*2, f64*3, b, i64[1]*3, i64*4, f64[3]*4",
    cache=True, nogil=True,
)
def _wb_accum_c_stats(
    c_mat, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub, apply_partner_mask,
    sample, u_sub, ls, lsw, wf, eval_all_rows, cls_offsets, mem_offsets, cls_members,
    a_hit, s, k, off, c_buf, cm_buf, do_buf, dm_buf,
):
    """Accumulate whole-block cavity carrier mass, weighted C excess, do_wb, and dm_wb for one sub-bin."""
    if eval_all_rows:
        for r in range(k):
            cm_u, do_u, dm_u = _partner_bin_delta(
                c_mat, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub, apply_partner_mask, sample, u_sub, r, k, s, ls, lsw
            )
            cm_buf[off, r, a_hit] += wf * cm_u
            do_buf[off, r, a_hit] += do_u
            dm_buf[off, r, a_hit] += dm_u
        return
    for cls_i in range(cls_offsets[a_hit], cls_offsets[a_hit + 1]):
        m0, m1 = mem_offsets[cls_i], mem_offsets[cls_i + 1]
        _accum_excess_mass(c_mat, cls_members, m0, m1, s, wf, c_buf, off, a_hit)
        for idx_m in range(m0, m1):
            r = cls_members[idx_m]
            _, do_u, dm_u = _partner_bin_delta(
                c_mat, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub, apply_partner_mask, sample, u_sub, r, k, s, ls, lsw
            )
            do_buf[off, r, a_hit] += do_u
            dm_buf[off, r, a_hit] += dm_u


@kernel(
    overloads="f64[2], i8[2]:ro, f64[3], b[2], f64[3], f64[1], b[1], b[2]:ro, b, i8[1], f64, i64*8, i64[2], b[1], f64[1], i64, f64[2]",
    cache=True, nogil=True,
)
def _wb_accum_site_flip(
    c_mat, h, gl, obs, law, background, informative, partner_unmasked_sub, apply_partner_mask,
    pair_term, tiny, sample, u_sub, sf0, sf1, blk_f0, a_hit, s, k, cell_site_off, row_w_active, terms, off, flip_buf,
):
    """Fused per-site allele-flip opposition accumulation for one sample and sub-bin."""
    any_w = False
    for r in range(k):
        if cell_site_off[r, a_hit] >= 0:
            w_row = c_mat[r, r]
            for j in range(s):
                if j != r:
                    w_row += 2.0 * c_mat[r, j]
            row_w_active[r] = w_row > 1e-12
            if w_row > 1e-12:
                any_w = True
        else:
            row_w_active[r] = False
    if not any_w:
        return
    for site in range(sf0, sf1):
        if not obs[sample, site] or not informative[site]:
            continue
        _fill_site_terms(gl[sample, site], law[sample, site, 0], law[sample, site, 1], background[site], tiny, terms)
        site_rel = site - blk_f0
        for r in range(k):
            if not row_w_active[r]:
                continue
            ra = h[r, site]
            if ra < 0:
                continue
            fa = 1 - ra
            acc = 0.0
            w_rr = c_mat[r, r]
            if w_rr > 0.0:
                acc += w_rr * (terms[pair_term[4 * fa + fa]] - terms[pair_term[4 * ra + ra]])
            for j in range(s):
                if j == r:
                    continue
                w_rj = 2.0 * c_mat[r, j]
                if w_rj <= 0.0:
                    continue
                if j == k:
                    jc = 3
                elif (apply_partner_mask and partner_unmasked_sub[j, u_sub]) or h[j, site] < 0:
                    jc = 2
                else:
                    jc = int(h[j, site])
                acc += w_rj * (terms[pair_term[4 * fa + jc]] - terms[pair_term[4 * ra + jc]])
            flip_buf[off, cell_site_off[r, a_hit] + site_rel] += acc


@kernel(
    overloads=(
        "i64*10, b*5, f64*2, f64[4]*2, f64[3], f64[2], f64[2]:ro, b[2]:ro, f64[1], f64[1]:ro, "
        "i64[1]*2, i64[1]*6, i64[2], b[1], f64[1], b[1], i8[1], i8[2]:ro, f64[3], b[2], f64[3], "
        "i64[1]*2, f64[1]*2, f64[2], f64[1]*3, f64[4], f64[3]*6, f64[2]"
    ),
    cache=True, nogil=True,
)
def _wb_rescue_engine_lane(
    lane, base, count, lane_count, n_sub, k, s, n_active, n_flip_sites_total, span_alloc,
    apply_partner_mask, eval_all_rows, midpoint_c, has_tiny_edge, all_pos_pi,
    rate, tiny,
    log_em, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub,
    sub_weights, intervals_morgans, blk_sub_starts, blk_sub_stops,
    active_idx, start_sub_to_active, end_sub_to_active, cls_offsets, mem_offsets, cls_members,
    cell_site_off, blk_has_flip, background, informative, pair_term,
    h, gl, obs, law, sub_starts, sub_stops,
    pi, log_pi, pi_outer, r_arr, log_stay, log_switch,
    predicted_all, l_buf, r_buf, c_buf, cm_buf, do_buf, dm_buf, flip_buf,
):
    """Run one sample lane of ``_wb_rescue_engine_kernel`` (outlined from ``prange`` to bypass Parfor overhead)."""
    predicted = predicted_all[lane]
    fwd_sub = np.empty((span_alloc, s, s), dtype=np.float64)
    bwd_sub = np.empty((span_alloc, s, s), dtype=np.float64)
    x = np.empty((s, s), dtype=np.float64)
    x_next = np.empty((s, s), dtype=np.float64)
    beta = np.empty((s, s), dtype=np.float64)
    beta_next = np.empty((s, s), dtype=np.float64)
    e_b = np.empty((s, s), dtype=np.float64)
    l_mat = np.empty((s, s), dtype=np.float64)
    r_mat = np.empty((s, s), dtype=np.float64)
    c_mat = np.empty((s, s), dtype=np.float64)
    log_e = np.empty((s, s), dtype=np.float64)
    log_post = np.empty((s, s), dtype=np.float64)
    row = np.empty(s, dtype=np.float64)
    col = np.empty(s, dtype=np.float64)
    terms = np.empty(_EMISSION_TERMS, dtype=np.float64)
    row_w_active = np.empty(k, dtype=np.bool_)
    for off in range(lane, count, lane_count):
        sample = base + off
        ok = not has_tiny_edge
        sym = _is_sample_sym(log_em, sample) if ok else False
        if ok:
            ok = _forward_active_linear(
                log_em, sample, pi, pi_outer, r_arr, sym, all_pos_pi, start_sub_to_active, predicted, x, x_next, e_b, row, col
            )
        for pass_mode in range(2):
            if (pass_mode == 0 and not ok) or (pass_mode == 1 and ok):
                continue
            is_lin = pass_mode == 0
            for a_i in range(n_active):
                for r in range(k):
                    l_buf[off, r, a_i] = 0.0
                    r_buf[off, r, a_i] = 0.0
                    c_buf[off, r, a_i] = 0.0
                    do_buf[off, r, a_i] = 0.0
                    dm_buf[off, r, a_i] = 0.0
                    if not midpoint_c:
                        cm_buf[off, r, a_i] = 0.0
            if n_flip_sites_total > 0:
                for idx_f in range(n_flip_sites_total):
                    flip_buf[off, idx_f] = 0.0
            if is_lin:
                beta[:, :] = 1.0
            else:
                _forward_active_log(log_em, sample, pi, log_pi, intervals_morgans, rate, start_sub_to_active, predicted, x, log_e)
                beta[:, :] = 0.0
            for u in range(n_sub - 1, -1, -1):
                a_hit = end_sub_to_active[u]
                if a_hit >= 0:
                    b_hit = active_idx[a_hit]
                    s0, s1 = blk_sub_starts[b_hit], blk_sub_stops[b_hit]
                    if midpoint_c:
                        step_ok = _accum_block_rescue(
                            sample, off, a_hit, s0, s1, k, s, is_lin, predicted[a_hit], beta, pi, pi_outer,
                            log_pi, intervals_morgans, rate, cls_offsets, mem_offsets, cls_members, em_full,
                            em_unc, em_self_c2, partner_unmasked_sub, em_c2_c2, apply_partner_mask,
                            log_stay, log_switch, l_mat, r_mat, c_mat, fwd_sub[0], bwd_sub[0], log_e,
                            row, col, l_buf, r_buf, c_buf, do_buf, dm_buf,
                        )
                        if is_lin and not step_ok:
                            ok = False
                            break
                    else:
                        span = s1 - s0
                        if not _propagate_span_cavity(
                            is_lin, sym, s0, span, predicted[a_hit], beta, pi, r_arr, intervals_morgans, rate, log_pi, row, col, fwd_sub, bwd_sub
                        ):
                            ok = False
                            break
                        if not eval_all_rows:
                            if not _prepare_lr_density(is_lin, fwd_sub[0], bwd_sub[span - 1], pi_outer, log_pi, l_mat, r_mat):
                                ok = False
                                break
                            for cls_i in range(cls_offsets[a_hit], cls_offsets[a_hit + 1]):
                                m0, m1 = mem_offsets[cls_i], mem_offsets[cls_i + 1]
                                _accum_excess_mass(l_mat, cls_members, m0, m1, s, 1.0, l_buf, off, a_hit)
                                _accum_excess_mass(r_mat, cls_members, m0, m1, s, 1.0, r_buf, off, a_hit)
                        w_tot = 0.0
                        for m_i in range(span):
                            w_tot += sub_weights[s0 + m_i]
                        if w_tot <= 0.0:
                            w_tot = 1.0
                        blk_f0 = sub_starts[s0] if blk_has_flip[a_hit] else 0
                        for m_i in range(span):
                            u_sub = s0 + m_i
                            if not _prepare_pair_density(is_lin, fwd_sub[m_i], bwd_sub[m_i], pi_outer, c_mat):
                                ok = False
                                break
                            _wb_accum_c_stats(
                                c_mat, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub,
                                apply_partner_mask, sample, u_sub, log_stay[u_sub], log_switch[u_sub],
                                sub_weights[u_sub] / w_tot, eval_all_rows, cls_offsets, mem_offsets,
                                cls_members, a_hit, s, k, off, c_buf, cm_buf, do_buf, dm_buf,
                            )
                            if blk_has_flip[a_hit]:
                                _wb_accum_site_flip(
                                    c_mat, h, gl, obs, law, background, informative, partner_unmasked_sub,
                                    apply_partner_mask, pair_term, tiny, sample, u_sub, sub_starts[u_sub],
                                    sub_stops[u_sub], blk_f0, a_hit, s, k, cell_site_off, row_w_active,
                                    terms, off, flip_buf,
                                )
                        if is_lin and not ok:
                            break
                if u:
                    if is_lin:
                        if (
                            not _extract_linear_e(log_em, sample, u, pi, sym, all_pos_pi, e_b)
                            or not _lin_bwd_step(beta, e_b, pi, r_arr[u], row, col, sym, x, beta_next)
                        ):
                            ok = False
                            break
                    else:
                        _extract_log_e(log_em, sample, u, pi, log_e)
                        _log_bwd_step(beta, log_e, log_pi, rate * intervals_morgans[u - 1], log_post)


@kernel(
    overloads=(
        "f64[4], f64[4], f64[3], f64[2], f64[2]:ro, b[2]:ro, b, f64[1]*2, f64[1]:ro, f64*2, i64[1]*2, "
        "b[1], i64[2], b, b, i8[2]:ro, f64[3], b[2], f64[3], i64[1]*2, b[2], f64, i64, f64[1], b"
    ),
    cache=True, parallel=True, nogil=True,
)
def _wb_rescue_engine_kernel(
    log_em, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub, apply_partner_mask,
    sub_recomb, sub_weights, intervals_morgans, rate, background_mass, blk_sub_starts, blk_sub_stops,
    active_blocks, class_id, eval_all_rows, midpoint_c, h, gl, obs, law, sub_starts, sub_stops,
    eval_flip_mask, site_flip_floor, lanes, ext_flip_acc, use_ext_flip,
):
    """Unified streaming whole-block cavity rescue and relapse engine (single canonical overload)."""
    n, n_sub, s, _ = log_em.shape
    k = s - 1 if s > 1 else 0
    n_blk = len(blk_sub_starts)
    out_l = np.zeros((k, n_blk), dtype=np.float64)
    out_r = np.zeros((k, n_blk), dtype=np.float64)
    out_c = np.zeros((k, n_blk), dtype=np.float64)
    out_cm = np.zeros((k, n_blk), dtype=np.float64)
    out_do = np.zeros((k, n_blk), dtype=np.float64)
    out_dm = np.zeros((k, n_blk), dtype=np.float64)
    out_pos_flip = np.zeros((k, n_blk), dtype=np.float64)
    if k < 1 or ((not eval_all_rows) and k < 2) or n == 0 or n_sub == 0 or n_blk < 2:
        return out_l, out_r, out_c, out_cm, out_do, out_dm, out_pos_flip

    active_idx, start_sub_to_active, end_sub_to_active, cls_offsets, mem_offsets, cls_members, n_active, max_span = (
        _build_active_block_classes(active_blocks, blk_sub_starts, blk_sub_stops, class_id, n_sub, k, eval_all_rows)
    )
    if n_active == 0:
        return out_l, out_r, out_c, out_cm, out_do, out_dm, out_pos_flip

    cell_site_off = np.full((k, n_active), -1, dtype=np.int64)
    blk_has_flip = np.zeros(n_active, dtype=np.bool_)
    n_flip_sites_total = np.int64(0)
    if not midpoint_c:
        for a_idx in range(n_active):
            b = active_idx[a_idx]
            blk_len = sub_stops[blk_sub_stops[b] - 1] - sub_starts[blk_sub_starts[b]]
            if blk_len <= 0:
                continue
            for r in range(k):
                if eval_flip_mask[r, b]:
                    blk_has_flip[a_idx] = True
                    cell_site_off[r, a_idx] = n_flip_sites_total
                    n_flip_sites_total = np.int64(n_flip_sites_total + blk_len)

    if n_flip_sites_total > 0:
        length = h.shape[1]
        background = np.zeros(length, dtype=np.float64)
        informative = np.zeros(length, dtype=np.bool_)
        for a_idx in range(n_active):
            if not blk_has_flip[a_idx]:
                continue
            b = active_idx[a_idx]
            for site in range(sub_starts[blk_sub_starts[b]], sub_stops[blk_sub_stops[b] - 1]):
                bg_s, inf_s = _panel_site_freq(h, site, k)
                background[site] = bg_s
                informative[site] = inf_s
        site_flip_acc = np.zeros(1 if use_ext_flip else n_flip_sites_total, dtype=np.float64)
    else:
        background = np.zeros(1, dtype=np.float64)
        informative = np.zeros(1, dtype=np.bool_)
        site_flip_acc = np.zeros(1, dtype=np.float64)

    pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi = _prepare_hmm_params(s, background_mass, intervals_morgans, n_sub, rate)
    log_stay = np.empty(n_sub, dtype=np.float64)
    log_switch = np.empty(n_sub, dtype=np.float64)
    for u in range(n_sub):
        log_stay[u] = math.log1p(-sub_recomb[u])
        log_switch[u] = math.log(sub_recomb[u])
    pair_term = np.array(_CODE_PAIR_TERM, dtype=np.int8)
    tiny = TINY_LIKELIHOOD

    span_alloc = 1 if midpoint_c else max_span
    per_lane_pred = 8 * (n_active if midpoint_c else (n_active + 2 * max_span)) * s * s
    per_sample_buf = (5 if midpoint_c else 6) * 8 * k * n_active + 8 * n_flip_sites_total
    lane_cap, chunk = _rescue_chunk_plan(n, n_sub, s, lanes, per_lane_pred, per_sample_buf)

    predicted_all = np.empty((lane_cap, n_active, s, s), dtype=np.float64)
    l_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    r_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    c_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    cm_buf = np.empty((1, 1, 1) if midpoint_c else (chunk, k, n_active), dtype=np.float64)
    do_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    dm_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    flip_buf = np.empty((chunk, n_flip_sites_total), dtype=np.float64) if n_flip_sites_total > 0 else np.empty((1, 1), dtype=np.float64)

    for base in range(0, n, chunk):
        count = min(n, base + chunk) - base
        lane_count = min(count, lane_cap)
        for lane in prange(lane_count):
            _wb_rescue_engine_lane(
                np.int64(lane), np.int64(base), np.int64(count), np.int64(lane_count),
                np.int64(n_sub), np.int64(k), np.int64(s), np.int64(n_active),
                np.int64(n_flip_sites_total), np.int64(span_alloc),
                np.bool_(apply_partner_mask), np.bool_(eval_all_rows), np.bool_(midpoint_c),
                np.bool_(has_tiny_edge), np.bool_(all_pos_pi),
                rate, tiny,
                log_em, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub,
                sub_weights, intervals_morgans, blk_sub_starts, blk_sub_stops,
                active_idx, start_sub_to_active, end_sub_to_active, cls_offsets, mem_offsets, cls_members,
                cell_site_off, blk_has_flip, background, informative, pair_term,
                h, gl, obs, law, sub_starts, sub_stops,
                pi, log_pi, pi_outer, r_arr, log_stay, log_switch,
                predicted_all, l_buf, r_buf, c_buf, cm_buf, do_buf, dm_buf, flip_buf,
            )
        for off in range(count):
            for a_idx in range(n_active):
                b = active_idx[a_idx]
                for r in range(k):
                    out_l[r, b] += l_buf[off, r, a_idx]
                    out_r[r, b] += r_buf[off, r, a_idx]
                    out_c[r, b] += c_buf[off, r, a_idx]
                    if not midpoint_c:
                        out_cm[r, b] += cm_buf[off, r, a_idx]
                    out_do[r, b] += do_buf[off, r, a_idx]
                    out_dm[r, b] += dm_buf[off, r, a_idx]
            if n_flip_sites_total > 0:
                if use_ext_flip:
                    for idx_f in range(n_flip_sites_total):
                        ext_flip_acc[idx_f] += flip_buf[off, idx_f]
                else:
                    for idx_f in range(n_flip_sites_total):
                        site_flip_acc[idx_f] += flip_buf[off, idx_f]

    if n_flip_sites_total > 0 and not use_ext_flip:
        # C^1 smooth Huber hinge around site_flip_floor (D05-11): zero below (floor - hw), quadratic
        # transition across [floor - hw, floor + hw], exact linear (v - floor) above (floor + hw).
        hw = 0.25 if site_flip_floor >= 1.0 else (0.25 * site_flip_floor if site_flip_floor > 0.0 else 0.0)
        lo_f = site_flip_floor - hw
        hi_f = site_flip_floor + hw
        inv_4hw = (0.25 / hw) if hw > 0.0 else 0.0
        for a_idx in range(n_active):
            if not blk_has_flip[a_idx]:
                continue
            b = active_idx[a_idx]
            blk_len = sub_stops[blk_sub_stops[b] - 1] - sub_starts[blk_sub_starts[b]]
            for r in range(k):
                off0 = cell_site_off[r, a_idx]
                if off0 < 0:
                    continue
                p_exc = 0.0
                for off_s in range(blk_len):
                    v = site_flip_acc[off0 + off_s]
                    if hw > 0.0:
                        if v >= hi_f:
                            p_exc += v - site_flip_floor
                        elif v > lo_f:
                            d = v - lo_f
                            p_exc += d * d * inv_4hw
                    elif v > site_flip_floor:
                        p_exc += v - site_flip_floor
                out_pos_flip[r, b] = p_exc
    return out_l, out_r, out_c, out_cm, out_do, out_dm, out_pos_flip


def _wb_rescue_engine_lanes(
    log_em, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub, apply_partner_mask,
    sub_recomb, sub_weights, intervals_morgans, rate, background_mass, blk_sub_starts, blk_sub_stops,
    active_blocks, class_id, eval_all_rows, midpoint_c, h, gl, obs, law, sub_starts, sub_stops,
    eval_flip_mask, site_flip_floor, lanes, ext_flip_acc=None,
):
    """Unified streaming whole-block cavity rescue and relapse engine (zero third 4D tensor).

    Runs per-thread sample lanes with shared upper-triangle linear/log diploid redraw sweeps and reduces
    chunk buffers in strictly ascending sample order. ``midpoint_c=True`` computes excess ``C`` at the
    block midpoint (legacy ``_cavity_block_rescue_lanes`` contract); ``midpoint_c=False`` computes
    ``sub_weights``-weighted per-sub-bin ``C``, optional all-row relapse ``cm_wb``, and optional fused
    site-flip opposition ``pos_flip_excess`` (v4.45 M-B06).
    """
    use_ext_flip = ext_flip_acc is not None
    ext_arr = ext_flip_acc if use_ext_flip else np.empty(0, dtype=np.float64)
    return _wb_rescue_engine_kernel(
        log_em, em_full, em_unc, em_self_c2, ro_view(em_c2_c2), ro_view(partner_unmasked_sub),
        bool(apply_partner_mask), sub_recomb, sub_weights, ro_view(intervals_morgans),
        float(rate), float(background_mass), blk_sub_starts, blk_sub_stops,
        active_blocks, class_id, bool(eval_all_rows), bool(midpoint_c),
        ro_view(h), gl, obs, law, sub_starts, sub_stops,
        eval_flip_mask, float(site_flip_floor), int(lanes), ext_arr, use_ext_flip,
    )


_wb_rescue_engine_lanes.kernel_declaration = _wb_rescue_engine_kernel.kernel_declaration  # type: ignore[attr-defined]
_wb_rescue_engine_lanes.overloads = _wb_rescue_engine_kernel.overloads  # type: ignore[attr-defined]
_wb_rescue_engine_lanes.signatures = _wb_rescue_engine_kernel.overloads.keys()  # type: ignore[attr-defined]


def _cavity_block_rescue_lanes(
    log_em, em_full, em_unc, em_self_c2, sub_recomb, intervals_morgans, rate, background_mass,
    blk_sub_starts, blk_sub_stops, active_blocks, class_id, lanes, unmasked_sub=None, em_c2_c2=None,
):
    """Streaming forward-backward pass over B_sub sub-bins computing per-(founder, block) strictly-left,
    strictly-right, and midpoint whole-block cavity excess masses plus whole-block delta_own / delta_mix."""
    ef1 = np.empty(0, dtype=np.float64)
    eh = np.empty((0, 0), dtype=np.int8)
    ef3 = np.empty((0, 0, 0), dtype=np.float64)
    eb2 = np.empty((0, 0), dtype=np.bool_)
    ei1 = np.empty(0, dtype=np.int64)
    apply_pm = unmasked_sub is not None and em_c2_c2 is not None
    c2_arr = em_c2_c2 if apply_pm else np.empty((0, 0), dtype=np.float64)
    pm_arr = unmasked_sub if apply_pm else eb2
    out_l, out_r, out_c, _, out_do, out_dm, _ = _wb_rescue_engine_lanes(
        log_em, em_full, em_unc, em_self_c2, c2_arr, pm_arr, apply_pm, sub_recomb, ef1,
        intervals_morgans, rate, background_mass, blk_sub_starts, blk_sub_stops, active_blocks,
        class_id, False, True, eh, ef3, eb2, ef3, ei1, ei1, eb2, 0.0, lanes,
    )
    return out_l, out_r, out_c, out_do, out_dm


_cavity_block_rescue_lanes.kernel_declaration = _wb_rescue_engine_kernel.kernel_declaration  # type: ignore[attr-defined]
_cavity_block_rescue_lanes.overloads = _wb_rescue_engine_kernel.overloads  # type: ignore[attr-defined]
_cavity_block_rescue_lanes.signatures = _wb_rescue_engine_kernel.overloads.keys()  # type: ignore[attr-defined]


def _cavity_block_rescue(
    log_em: np.ndarray,
    em_full: np.ndarray,
    em_unc: np.ndarray,
    em_self_c2: np.ndarray,
    sub_recomb: np.ndarray,
    intervals_morgans: np.ndarray,
    rate: float,
    background_mass: float,
    blk_sub_starts: np.ndarray,
    blk_sub_stops: np.ndarray,
    active_blocks: np.ndarray,
    class_id: np.ndarray,
    unmasked_sub: np.ndarray | None = None,
    em_c2_c2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-(founder, block) strictly-left, strictly-right, and whole-block cavity excess masses
    plus whole-block ``delta_own`` and ``delta_mix``."""
    lanes = min(int(log_em.shape[0]), max(1, int(get_num_threads())))
    return _cavity_block_rescue_lanes(
        log_em, em_full, em_unc, em_self_c2, sub_recomb, intervals_morgans, rate, background_mass,
        blk_sub_starts, blk_sub_stops, active_blocks, class_id, lanes, unmasked_sub, em_c2_c2,
    )


@kernel(
    overloads="i64*3, f64[4], f64[1]:ro, f64*2, f64[1]*2, f64[2], f64[1], b*3, f64, f64[4]*3, i8[2], b[1], f64[2], f64[2]*6, f64[1]*3",
    cache=True, nogil=True,
)
def _inc_cavity_sample_full(
    sample, bins, s, log_em, intervals_morgans, rate, count_band,
    pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi, can_try_linear, min_pos_pi,
    fwd_pred, bwd_msg, cav_out, slots_out, is_log_out, expected_out,
    x, x_next, beta, beta_next, log_w, log_post, row, col, buf,
):
    """Exact full-chain forward/backward pass for one sample storing ``fwd_pred``, ``bwd_msg``, ``cav_out``."""
    sym = _is_sample_sym(log_em, sample)
    ok = can_try_linear
    if ok:
        e_all = np.empty((bins, s, s), dtype=np.float64)
        _copy_2d(pi_outer, x)
        for b in range(bins):
            if b:
                _redraw_forward_inplace(x, pi, r_arr[b], row, col, sym, x_next)
                x, x_next = x_next, x
                if has_tiny_edge and r_arr[b] * min_pos_pi < _MIN_EDGE_FLOOR:
                    for i in range(s):
                        if pi[i] > 0.0:
                            j0 = i if sym else 0
                            for j in range(j0, s):
                                if pi[j] > 0.0 and not (x[i, j] >= 1e-140):
                                    ok = False
                                    break
                        if not ok:
                            break
                    if not ok:
                        break
            _copy_2d(x, fwd_pred[sample, b])
            if not _extract_linear_e(log_em, sample, b, pi, sym, all_pos_pi, e_all[b]) or not _lin_fwd_update(x, e_all[b], sym):
                ok = False
                break
        if ok:
            inv_ss = 1.0 / (s * s)
            for i in range(s):
                for j in range(s):
                    beta[i, j] = inv_ss
            for b in range(bins - 1, -1, -1):
                _copy_2d(beta, bwd_msg[sample, b])
                tot_w = 0.0
                tot_p = 0.0
                best = -1.0
                if sym:
                    for i in range(s):
                        for j in range(i, s):
                            wv = fwd_pred[sample, b, i, j] * beta[i, j]
                            cav_out[sample, b, i, j] = wv
                            tot_w += wv if i == j else 2.0 * wv
                            pv = wv * e_all[b, i, j]
                            x_next[i, j] = pv
                            x_next[j, i] = pv
                            tot_p += pv if i == j else 2.0 * pv
                            if pv > best:
                                best = pv
                    if not (tot_w > _MIN_NORMAL and math.isfinite(tot_w) and tot_p > _MIN_NORMAL and math.isfinite(tot_p)):
                        ok = False
                        break
                    inv_w = 1.0 / tot_w
                    for i in range(s):
                        for j in range(i, s):
                            wv = cav_out[sample, b, i, j] * inv_w
                            cav_out[sample, b, i, j] = wv
                            cav_out[sample, b, j, i] = wv
                else:
                    for i in range(s):
                        for j in range(s):
                            wv = fwd_pred[sample, b, i, j] * beta[i, j]
                            cav_out[sample, b, i, j] = wv
                            pv = wv * e_all[b, i, j]
                            x_next[i, j] = pv
                            tot_p += pv
                            if pv > best:
                                best = pv
                    if not (_normalize_inplace(cav_out[sample, b]) and tot_p > _MIN_NORMAL and math.isfinite(tot_p)):
                        ok = False
                        break
                slots_out[sample, b] = _bg_count_from_post(x_next, best, count_band, s)
                if expected_out.size:
                    expected_out[sample, b] = _background_mean(x_next, s, tot_p)
                if b:
                    if not _lin_bwd_step(beta, e_all[b], pi, r_arr[b], row, col, sym, x, beta_next):
                        ok = False
                        break
                    if has_tiny_edge and r_arr[b] * min_pos_pi < _MIN_EDGE_FLOOR:
                        for i in range(s):
                            if pi[i] > 0.0:
                                j0 = i if sym else 0
                                for j in range(j0, s):
                                    if pi[j] > 0.0 and not (beta[i, j] >= 1e-140):
                                        ok = False
                                        break
                            if not ok:
                                break
                        if not ok:
                            break
    is_log_out[sample] = not ok
    if not ok:
        log_e_all = np.empty((bins, s, s), dtype=np.float64)
        for i in range(s):
            for j in range(s):
                x[i, j] = log_pi[i] + log_pi[j]
        for b in range(bins):
            if b:
                _redraw_forward_log_inplace(x, log_pi, rate * intervals_morgans[b - 1], row, col, buf, sym, x_next)
                x, x_next = x_next, x
            _copy_2d(x, fwd_pred[sample, b])
            _extract_log_e(log_em, sample, b, pi, log_e_all[b])
            _log_fwd_update(x, log_e_all[b], log_pi)
        b_init = -2.0 * math.log(float(s)) if s > 0 else 0.0
        for i in range(s):
            for j in range(s):
                beta[i, j] = b_init
        for b in range(bins - 1, -1, -1):
            _copy_2d(beta, bwd_msg[sample, b])
            le_b = log_e_all[b]
            for i in range(s):
                for j in range(s):
                    lw = fwd_pred[sample, b, i, j] + beta[i, j]
                    log_w[i, j] = lw
                    log_post[i, j] = lw + le_b[i, j]
            lse_w = _lse_2d(log_w)
            w_fin = math.isfinite(lse_w)
            for i in range(s):
                for j in range(s):
                    cav_out[sample, b, i, j] = math.exp(log_w[i, j] - lse_w) if w_fin else pi_outer[i, j]
            lse_post = _lse_2d(log_post)
            if math.isfinite(lse_post):
                best = -1.0
                for i in range(s):
                    for j in range(s):
                        v = math.exp(log_post[i, j] - lse_post)
                        x_next[i, j] = v
                        if v > best:
                            best = v
                slots_out[sample, b] = _bg_count_from_post(x_next, best, count_band, s)
                if expected_out.size:
                    expected_out[sample, b] = _background_mean(x_next, s, 1.0)
            else:
                slots_out[sample, b] = 0
                if expected_out.size:
                    expected_out[sample, b] = 2.0 * pi[s - 1]
            if b:
                for i in range(s):
                    for j in range(s):
                        log_post[i, j] = beta[i, j] + le_b[i, j]
                _redraw_backward_log_inplace(log_post, log_pi, rate * intervals_morgans[b - 1], row, col, buf, sym, beta_next)
                _normalise_log_bwd(beta_next, beta)


@kernel(
    overloads="f64[4], f64[1]:ro, f64*3, i64, f64[4]*3, i8[2], b[1], f64[2]",
    cache=True, parallel=True, nogil=True,
)
def _inc_cavity_init_kernel(
    log_em, intervals_morgans, rate, background_mass, count_band, lanes,
    fwd_pred, bwd_msg, cav_out, slots_out, is_log_out, expected_out,
):
    """Initialize cached ``fwd_pred`` / ``bwd_msg`` / ``cav_out`` for incremental coalescing cavity updates."""
    n, bins, s, _ = log_em.shape
    if s <= 0 or bins <= 0:
        return
    pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi = _prepare_hmm_params(s, background_mass, intervals_morgans, bins, rate)
    can_try_linear = not has_tiny_edge
    min_pos_pi = 1.0
    if has_tiny_edge:
        has_p = False
        for i in range(s):
            if pi[i] > 0.0:
                if not has_p or pi[i] < min_pos_pi:
                    min_pos_pi = pi[i]
                    has_p = True
        if has_p and min_pos_pi >= _MIN_EDGE_FLOOR:
            all_r_pos = True
            for b in range(1, bins):
                if not (r_arr[b] > 0.0 and intervals_morgans[b - 1] > 0.0):
                    all_r_pos = False
                    break
            can_try_linear = all_r_pos
    active = min(n, max(1, lanes))
    for lane in prange(active):
        x = np.empty((s, s), dtype=np.float64)
        x_next = np.empty((s, s), dtype=np.float64)
        beta = np.empty((s, s), dtype=np.float64)
        beta_next = np.empty((s, s), dtype=np.float64)
        log_w = np.empty((s, s), dtype=np.float64)
        log_post = np.empty((s, s), dtype=np.float64)
        row = np.empty(s, dtype=np.float64)
        col = np.empty(s, dtype=np.float64)
        buf = np.empty(s, dtype=np.float64)
        for sample in range(lane, n, active):
            _inc_cavity_sample_full(
                np.int64(sample), np.int64(bins), np.int64(s), log_em, intervals_morgans, rate, count_band,
                pi, log_pi, pi_outer, r_arr, np.bool_(has_tiny_edge), np.bool_(all_pos_pi),
                np.bool_(can_try_linear), min_pos_pi,
                fwd_pred, bwd_msg, cav_out, slots_out, is_log_out, expected_out,
                x, x_next, beta, beta_next, log_w, log_post, row, col, buf,
            )


@kernel(
    overloads="f64[4], f64[1]:ro, f64*3, i64*3, f64[4]*3, i8[2], b[1], f64[2], i64[1]*2",
    cache=True, parallel=True, nogil=True,
)
def _inc_cavity_update_kernel(
    log_em, intervals_morgans, rate, background_mass, count_band, c_lo, c_hi, lanes,
    fwd_pred, bwd_msg, cav_out, slots_out, is_log_out, expected_out, dirty_lo, dirty_hi,
):
    """Exact coalescing incremental cavity update when emissions changed only inside ``[c_lo, c_hi]``."""
    n, bins, s, _ = log_em.shape
    if s <= 0 or bins <= 0:
        return
    pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi = _prepare_hmm_params(s, background_mass, intervals_morgans, bins, rate)
    min_pos_pi = 1.0
    if has_tiny_edge:
        has_p = False
        for i in range(s):
            if pi[i] > 0.0:
                if not has_p or pi[i] < min_pos_pi:
                    min_pos_pi = pi[i]
                    has_p = True
    active = min(n, max(1, lanes))
    for lane in prange(active):
        x = np.empty((s, s), dtype=np.float64)
        x_next = np.empty((s, s), dtype=np.float64)
        beta = np.empty((s, s), dtype=np.float64)
        beta_next = np.empty((s, s), dtype=np.float64)
        e_b = np.empty((s, s), dtype=np.float64)
        log_w = np.empty((s, s), dtype=np.float64)
        log_post = np.empty((s, s), dtype=np.float64)
        row = np.empty(s, dtype=np.float64)
        col = np.empty(s, dtype=np.float64)
        buf = np.empty(s, dtype=np.float64)
        for sample in range(lane, n, active):
            sym = _is_sample_sym(log_em, sample)
            fwd_end = c_hi
            bwd_start = c_lo
            need_full = False
            if not is_log_out[sample]:
                # Forward coalescing pass from c_lo rightward.
                _copy_2d(fwd_pred[sample, c_lo], x)
                for b in range(c_lo, bins):
                    if not _extract_linear_e(log_em, sample, b, pi, sym, all_pos_pi, e_b) or not _lin_fwd_update(x, e_b, sym):
                        need_full = True
                        break
                    if b + 1 < bins:
                        _redraw_forward_inplace(x, pi, r_arr[b + 1], row, col, sym, x_next)
                        x, x_next = x_next, x
                        if has_tiny_edge and r_arr[b + 1] * min_pos_pi < _MIN_EDGE_FLOOR:
                            for i in range(s):
                                if pi[i] > 0.0:
                                    j0 = i if sym else 0
                                    for j in range(j0, s):
                                        if pi[j] > 0.0 and not (x[i, j] >= 1e-140):
                                            need_full = True
                                            break
                                if need_full:
                                    break
                            if need_full:
                                break
                        if b + 1 > c_hi:
                            same = True
                            for i in range(s):
                                j0 = i if sym else 0
                                for j in range(j0, s):
                                    nv = x[i, j]
                                    ov = fwd_pred[sample, b + 1, i, j]
                                    mx = nv if nv > ov else ov
                                    if not (abs(nv - ov) <= 1e-12 * (mx + 1e-300)):
                                        same = False
                                        break
                                if not same:
                                    break
                            if same:
                                break
                        _copy_2d(x, fwd_pred[sample, b + 1])
                        fwd_end = b + 1
                # Backward coalescing pass from c_hi leftward.
                if not need_full:
                    _copy_2d(bwd_msg[sample, c_hi], beta)
                    for b in range(c_hi, 0, -1):
                        if not _extract_linear_e(log_em, sample, b, pi, sym, all_pos_pi, e_b):
                            need_full = True
                            break
                        if not _lin_bwd_step(beta, e_b, pi, r_arr[b], row, col, sym, x, beta_next):
                            need_full = True
                            break
                        if has_tiny_edge and r_arr[b] * min_pos_pi < _MIN_EDGE_FLOOR:
                            for i in range(s):
                                if pi[i] > 0.0:
                                    j0 = i if sym else 0
                                    for j in range(j0, s):
                                        if pi[j] > 0.0 and not (beta[i, j] >= 1e-140):
                                            need_full = True
                                            break
                                if need_full:
                                    break
                            if need_full:
                                break
                        if b - 1 < c_lo:
                            same = True
                            for i in range(s):
                                j0 = i if sym else 0
                                for j in range(j0, s):
                                    nv = beta[i, j]
                                    ov = bwd_msg[sample, b - 1, i, j]
                                    mx = nv if nv > ov else ov
                                    if not (abs(nv - ov) <= 1e-12 * (mx + 1e-300)):
                                        same = False
                                        break
                                if not same:
                                    break
                            if same:
                                break
                        _copy_2d(beta, bwd_msg[sample, b - 1])
                        bwd_start = b - 1
                # Refresh cav_out / slots_out only on [bwd_start, fwd_end].
                if not need_full:
                    for b in range(bwd_start, fwd_end + 1):
                        if not _extract_linear_e(log_em, sample, b, pi, sym, all_pos_pi, e_b):
                            need_full = True
                            break
                        tot_w = 0.0
                        tot_p = 0.0
                        best = -1.0
                        if sym:
                            for i in range(s):
                                for j in range(i, s):
                                    wv = fwd_pred[sample, b, i, j] * bwd_msg[sample, b, i, j]
                                    cav_out[sample, b, i, j] = wv
                                    tot_w += wv if i == j else 2.0 * wv
                                    pv = wv * e_b[i, j]
                                    x_next[i, j] = pv
                                    x_next[j, i] = pv
                                    tot_p += pv if i == j else 2.0 * pv
                                    if pv > best:
                                        best = pv
                            if not (tot_w > _MIN_NORMAL and math.isfinite(tot_w) and tot_p > _MIN_NORMAL and math.isfinite(tot_p)):
                                need_full = True
                                break
                            inv_w = 1.0 / tot_w
                            for i in range(s):
                                for j in range(i, s):
                                    wv = cav_out[sample, b, i, j] * inv_w
                                    cav_out[sample, b, i, j] = wv
                                    cav_out[sample, b, j, i] = wv
                        else:
                            for i in range(s):
                                for j in range(s):
                                    wv = fwd_pred[sample, b, i, j] * bwd_msg[sample, b, i, j]
                                    cav_out[sample, b, i, j] = wv
                                    pv = wv * e_b[i, j]
                                    x_next[i, j] = pv
                                    tot_p += pv
                                    if pv > best:
                                        best = pv
                            if not (_normalize_inplace(cav_out[sample, b]) and tot_p > _MIN_NORMAL and math.isfinite(tot_p)):
                                need_full = True
                                break
                        slots_out[sample, b] = _bg_count_from_post(x_next, best, count_band, s)
                        if expected_out.size:
                            expected_out[sample, b] = _background_mean(x_next, s, tot_p)
                if need_full:
                    _inc_cavity_sample_full(
                        np.int64(sample), np.int64(bins), np.int64(s), log_em, intervals_morgans, rate, count_band,
                        pi, log_pi, pi_outer, r_arr, np.bool_(has_tiny_edge), np.bool_(all_pos_pi),
                        np.bool_(False), min_pos_pi,
                        fwd_pred, bwd_msg, cav_out, slots_out, is_log_out, expected_out,
                        x, x_next, beta, beta_next, log_w, log_post, row, col, buf,
                    )
                    bwd_start = 0
                    fwd_end = bins - 1
            else:
                # Exact coalescing update in log-space (handles 0 cM coldspots and extreme inputs cleanly).
                _copy_2d(fwd_pred[sample, c_lo], x)
                for b in range(c_lo, bins):
                    _extract_log_e(log_em, sample, b, pi, e_b)
                    _log_fwd_update(x, e_b, log_pi)
                    if b + 1 < bins:
                        _redraw_forward_log_inplace(x, log_pi, rate * intervals_morgans[b], row, col, buf, sym, x_next)
                        x, x_next = x_next, x
                        if b + 1 > c_hi:
                            same = True
                            for i in range(s):
                                j0 = i if sym else 0
                                for j in range(j0, s):
                                    nv = x[i, j]
                                    ov = fwd_pred[sample, b + 1, i, j]
                                    if nv == -np.inf and ov == -np.inf:
                                        continue
                                    if not (math.isfinite(nv) and math.isfinite(ov) and abs(nv - ov) <= 1e-12 * (1.0 + abs(ov))):
                                        same = False
                                        break
                                if not same:
                                    break
                            if same:
                                break
                        _copy_2d(x, fwd_pred[sample, b + 1])
                        fwd_end = b + 1
                _copy_2d(bwd_msg[sample, c_hi], beta)
                for b in range(c_hi, 0, -1):
                    _extract_log_e(log_em, sample, b, pi, e_b)
                    for i in range(s):
                        for j in range(s):
                            log_post[i, j] = beta[i, j] + e_b[i, j]
                    _redraw_backward_log_inplace(log_post, log_pi, rate * intervals_morgans[b - 1], row, col, buf, sym, beta_next)
                    _normalise_log_bwd(beta_next, beta)
                    if b - 1 < c_lo:
                        same = True
                        for i in range(s):
                            j0 = i if sym else 0
                            for j in range(j0, s):
                                nv = beta[i, j]
                                ov = bwd_msg[sample, b - 1, i, j]
                                if nv == -np.inf and ov == -np.inf:
                                    continue
                                if not (math.isfinite(nv) and math.isfinite(ov) and abs(nv - ov) <= 1e-12 * (1.0 + abs(ov))):
                                    same = False
                                    break
                            if not same:
                                break
                        if same:
                            break
                    _copy_2d(beta, bwd_msg[sample, b - 1])
                    bwd_start = b - 1
                for b in range(bwd_start, fwd_end + 1):
                    _extract_log_e(log_em, sample, b, pi, e_b)
                    for i in range(s):
                        for j in range(s):
                            lw = fwd_pred[sample, b, i, j] + bwd_msg[sample, b, i, j]
                            log_w[i, j] = lw
                            log_post[i, j] = lw + e_b[i, j]
                    lse_w = _lse_2d(log_w)
                    w_fin = math.isfinite(lse_w)
                    for i in range(s):
                        for j in range(s):
                            cav_out[sample, b, i, j] = math.exp(log_w[i, j] - lse_w) if w_fin else pi_outer[i, j]
                    lse_post = _lse_2d(log_post)
                    if math.isfinite(lse_post):
                        best = -1.0
                        for i in range(s):
                            for j in range(s):
                                v = math.exp(log_post[i, j] - lse_post)
                                x_next[i, j] = v
                                if v > best:
                                    best = v
                        slots_out[sample, b] = _bg_count_from_post(x_next, best, count_band, s)
                        if expected_out.size:
                            expected_out[sample, b] = _background_mean(x_next, s, 1.0)
                    else:
                        slots_out[sample, b] = 0
                        if expected_out.size:
                            expected_out[sample, b] = 2.0 * pi[s - 1]
            dirty_lo[sample] = bwd_start
            dirty_hi[sample] = fwd_end


@kernel(
    overloads="f64[4]*2, f64[3], f64[2], f64[1], i64[1], b[2]:ro, f64[2]:ro, b, f64[2]*3",
    cache=True, parallel=True, nogil=True,
)
def _cavity_block_stats_bins_kernel(
    cavity, em_full, em_unc, em_self_c2, block_recomb, dirty_bins, unmasked_sub, em_c2_c2, apply_partner_mask,
    car_mass, delta_own, delta_mix,
):
    """Update per-founder stats in-place ONLY for sub-bins listed in ``dirty_bins``."""
    n, _, s, _ = cavity.shape
    k = s - 1
    m = len(dirty_bins)
    for idx in prange(m):
        b = dirty_bins[idx]
        _cavity_block_stats_bin(
            np.int64(b), n, k, s, cavity, em_full, em_unc, em_self_c2, block_recomb,
            unmasked_sub, em_c2_c2, apply_partner_mask, car_mass, delta_own, delta_mix,
        )


def _cavity_block_stats_bins(
    cavity, em_full, em_unc, em_self_c2, block_recomb, dirty_bins, car_mass, delta_own, delta_mix,
    unmasked_sub=None, em_c2_c2=None,
):
    apply_pm = unmasked_sub is not None and em_c2_c2 is not None
    pm_arr = ro_view(unmasked_sub) if apply_pm else ro_view(np.empty((0, 0), dtype=np.bool_))
    c2_arr = ro_view(em_c2_c2) if apply_pm else ro_view(np.empty((0, 0), dtype=np.float64))
    _cavity_block_stats_bins_kernel(
        cavity, em_full, em_unc, em_self_c2, block_recomb, np.ascontiguousarray(dirty_bins, dtype=np.int64),
        pm_arr, c2_arr, apply_pm, car_mass, delta_own, delta_mix,
    )


@kernel(
    overloads=(
        "f64[4]*4, b[1], f64[3], f64[2], f64[2]:ro, b[2]:ro, b, f64[1]*2, f64[1]:ro, f64*2, "
        "i64[1]*2, b[1], i8[2]:ro, f64[3], b[2], f64[3], i64[1]*2, b[2], f64, i64"
    ),
    cache=True, parallel=True, nogil=True,
)
def _wb_relapse_from_cached_kernel(
    fwd_pred, bwd_msg, cav_cur, em_full, is_log, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub,
    apply_partner_mask, sub_recomb, sub_weights, intervals_morgans, rate, background_mass,
    blk_sub_starts, blk_sub_stops, active_blocks, h, gl, obs, law, sub_starts, sub_stops,
    eval_flip_mask, site_flip_floor, lanes,
):
    """Exact whole-block relapse evaluation reading cached ``fwd_pred`` / ``bwd_msg`` / ``cav_cur`` (zero full HMM)."""
    n, n_sub, s, _ = cav_cur.shape
    k = s - 1
    n_blk = len(blk_sub_starts)
    out_cm = np.zeros((k, n_blk), dtype=np.float64)
    out_do = np.zeros((k, n_blk), dtype=np.float64)
    out_dm = np.zeros((k, n_blk), dtype=np.float64)
    out_pos_flip = np.zeros((k, n_blk), dtype=np.float64)
    n_active = 0
    for b in range(n_blk):
        if active_blocks[b]:
            n_active += 1
    if n_active == 0 or n == 0 or s <= 1 or n_blk < 2:
        return out_cm, out_do, out_dm, out_pos_flip
    active_idx = np.empty(n_active, dtype=np.int64)
    a_ptr = 0
    max_span = 1
    for b in range(n_blk):
        if active_blocks[b]:
            active_idx[a_ptr] = b
            span_b = blk_sub_stops[b] - blk_sub_starts[b]
            if span_b > max_span:
                max_span = span_b
            a_ptr += 1

    cell_site_off = np.full((k, n_active), -1, dtype=np.int64)
    blk_has_flip = np.zeros(n_active, dtype=np.bool_)
    n_flip_sites_total = 0
    for a_i in range(n_active):
        b = active_idx[a_i]
        s0, s1 = blk_sub_starts[b], blk_sub_stops[b]
        blk_len = sub_stops[s1 - 1] - sub_starts[s0]
        for r in range(k):
            if eval_flip_mask[r, b]:
                cell_site_off[r, a_i] = n_flip_sites_total
                n_flip_sites_total += blk_len
                blk_has_flip[a_i] = True

    background, informative, _ = _prepare_panel_codes(h) if n_flip_sites_total > 0 else (
        np.empty(0, dtype=np.float64), np.empty(0, dtype=np.bool_), np.empty((0, 0), dtype=np.int8)
    )
    pair_term = np.empty(16, dtype=np.int8)
    for idx_t in range(16):
        pair_term[idx_t] = _CODE_PAIR_TERM[idx_t]
    pi, log_pi, pi_outer, r_arr, _, _ = _prepare_hmm_params(s, background_mass, intervals_morgans, n_sub, rate)
    log_stay = np.empty(n_sub, dtype=np.float64)
    log_switch = np.empty(n_sub, dtype=np.float64)
    for u in range(n_sub):
        rho = sub_recomb[u]
        log_stay[u] = math.log1p(-rho)
        log_switch[u] = math.log(rho)

    # Parallelize over samples; only touch active_idx blocks (zero chromosome sweep!).
    active_lanes = min(n, max(1, lanes))
    cm_lane = np.zeros((active_lanes, k, n_active), dtype=np.float64)
    do_lane = np.zeros((active_lanes, k, n_active), dtype=np.float64)
    dm_lane = np.zeros((active_lanes, k, n_active), dtype=np.float64)
    flip_lane = np.zeros((active_lanes, max(1, n_flip_sites_total)), dtype=np.float64)
    dummy_i1 = np.empty(0, dtype=np.int64)
    dummy_c = np.empty((0, 0, 0), dtype=np.float64)
    for lane in prange(active_lanes):
        lane_i = np.int64(lane)
        fwd_sub = np.empty((max_span, s, s), dtype=np.float64)
        bwd_sub = np.empty((max_span, s, s), dtype=np.float64)
        c_mat = np.empty((s, s), dtype=np.float64)
        row = np.empty(s, dtype=np.float64)
        col = np.empty(s, dtype=np.float64)
        terms = np.empty(_EMISSION_TERMS, dtype=np.float64)
        row_w_active = np.empty(k, dtype=np.bool_)
        for sample in range(lane_i, n, active_lanes):
            is_lin = not is_log[sample]
            for a_i in range(n_active):
                b = active_idx[a_i]
                s0, s1 = blk_sub_starts[b], blk_sub_stops[b]
                span = s1 - s0
                blk_f0 = sub_starts[s0] if blk_has_flip[a_i] else 0
                if span == 1:
                    # Identity sub-bin: cav_cur[sample, s0] IS the exact whole-block cavity!
                    w_tot = sub_weights[s0] if sub_weights[s0] > 0.0 else 1.0
                    _wb_accum_c_stats(
                        cav_cur[sample, s0], em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub,
                        apply_partner_mask, sample, s0, log_stay[s0], log_switch[s0],
                        sub_weights[s0] / w_tot, np.bool_(True), dummy_i1, dummy_i1, dummy_i1,
                        a_i, s, k, lane_i, dummy_c, cm_lane, do_lane, dm_lane,
                    )
                    if blk_has_flip[a_i]:
                        _wb_accum_site_flip(
                            cav_cur[sample, s0], h, gl, obs, law, background, informative,
                            partner_unmasked_sub, apply_partner_mask, pair_term, TINY_LIKELIHOOD,
                            sample, s0, sub_starts[s0], sub_stops[s0], blk_f0, a_i, s, k,
                            cell_site_off, row_w_active, terms, lane_i, flip_lane,
                        )
                    continue
                sym = True
                for i in range(s):
                    for j in range(i + 1, s):
                        if fwd_pred[sample, s0, i, j] != fwd_pred[sample, s0, j, i] or bwd_msg[sample, s1 - 1, i, j] != bwd_msg[sample, s1 - 1, j, i]:
                            sym = False
                            break
                    if not sym:
                        break
                ok_sp = _propagate_span_cavity(
                    is_lin, sym, s0, span, fwd_pred[sample, s0], bwd_msg[sample, s1 - 1],
                    pi, r_arr, intervals_morgans, rate, log_pi, row, col, fwd_sub, bwd_sub,
                )
                if not ok_sp:
                    for i in range(s):
                        for j in range(s):
                            fv = fwd_pred[sample, s0, i, j]
                            bv = bwd_msg[sample, s1 - 1, i, j]
                            fwd_sub[0, i, j] = math.log(fv) if fv > 0.0 else -np.inf
                            bwd_sub[span - 1, i, j] = math.log(bv) if bv > 0.0 else -np.inf
                    _propagate_span_cavity(
                        np.bool_(False), sym, s0, span, fwd_sub[0].copy(), bwd_sub[span - 1].copy(),
                        pi, r_arr, intervals_morgans, rate, log_pi, row, col, fwd_sub, bwd_sub,
                    )
                w_tot = 0.0
                for m_i in range(span):
                    w_tot += sub_weights[s0 + m_i]
                if w_tot <= 0.0:
                    w_tot = 1.0
                for m_i in range(span):
                    u_sub = s0 + m_i
                    if not _prepare_pair_density(ok_sp and is_lin, fwd_sub[m_i], bwd_sub[m_i], pi_outer, c_mat):
                        for i in range(s):
                            for j in range(s):
                                fv = fwd_sub[m_i, i, j]
                                bv = bwd_sub[m_i, i, j]
                                c_mat[i, j] = (math.log(fv) if fv > 0.0 else -np.inf) + (math.log(bv) if bv > 0.0 else -np.inf)
                        _normalise_log_density_inplace(c_mat, pi_outer, np.bool_(True))
                    _wb_accum_c_stats(
                        c_mat, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub,
                        apply_partner_mask, sample, u_sub, log_stay[u_sub], log_switch[u_sub],
                        sub_weights[u_sub] / w_tot, np.bool_(True), dummy_i1, dummy_i1, dummy_i1,
                        a_i, s, k, lane_i, dummy_c, cm_lane, do_lane, dm_lane,
                    )
                    if blk_has_flip[a_i]:
                        _wb_accum_site_flip(
                            c_mat, h, gl, obs, law, background, informative, partner_unmasked_sub,
                            apply_partner_mask, pair_term, TINY_LIKELIHOOD, sample, u_sub,
                            sub_starts[u_sub], sub_stops[u_sub], blk_f0, a_i, s, k,
                            cell_site_off, row_w_active, terms, lane_i, flip_lane,
                        )

    for a_i in range(n_active):
        b = active_idx[a_i]
        for r in range(k):
            cm_s = 0.0
            do_s = 0.0
            dm_s = 0.0
            for lane in range(active_lanes):
                cm_s += cm_lane[lane, r, a_i]
                do_s += do_lane[lane, r, a_i]
                dm_s += dm_lane[lane, r, a_i]
            out_cm[r, b] = cm_s
            out_do[r, b] = do_s
            out_dm[r, b] = dm_s

    if n_flip_sites_total > 0:
        hw = 0.25 if site_flip_floor >= 1.0 else (0.25 * site_flip_floor if site_flip_floor > 0.0 else 0.0)
        lo_f = site_flip_floor - hw
        hi_f = site_flip_floor + hw
        inv_4hw = (0.25 / hw) if hw > 0.0 else 0.0
        for a_i in range(n_active):
            if not blk_has_flip[a_i]:
                continue
            b = active_idx[a_i]
            blk_len = sub_stops[blk_sub_stops[b] - 1] - sub_starts[blk_sub_starts[b]]
            for r in range(k):
                off0 = cell_site_off[r, a_i]
                if off0 < 0:
                    continue
                p_exc = 0.0
                for off_s in range(blk_len):
                    v = 0.0
                    for lane in range(active_lanes):
                        v += flip_lane[lane, off0 + off_s]
                    if hw > 0.0:
                        if v >= hi_f:
                            p_exc += v - site_flip_floor
                        elif v > lo_f:
                            d = v - lo_f
                            p_exc += d * d * inv_4hw
                    elif v > site_flip_floor:
                        p_exc += v - site_flip_floor
                out_pos_flip[r, b] = p_exc
    return out_cm, out_do, out_dm, out_pos_flip


def _wb_relapse_from_cached_lanes(
    fwd_pred, bwd_msg, cav_cur, em_full, is_log, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub,
    sub_recomb, sub_weights, intervals_morgans, rate, background_mass,
    blk_sub_starts, blk_sub_stops, active_blocks, h, gl, obs, law, sub_starts, sub_stops,
    eval_flip_mask, site_flip_floor, lanes,
):
    """Exact whole-block relapse evaluation directly from cached ``fwd_pred`` / ``bwd_msg`` / ``cav_cur``."""
    return _wb_relapse_from_cached_kernel(
        fwd_pred, bwd_msg, cav_cur, em_full, is_log, em_unc, em_self_c2,
        ro_view(em_c2_c2), ro_view(partner_unmasked_sub), True,
        sub_recomb, sub_weights, ro_view(intervals_morgans), float(rate), float(background_mass),
        blk_sub_starts, blk_sub_stops, active_blocks, ro_view(h), gl, obs, law,
        sub_starts, sub_stops, eval_flip_mask, float(site_flip_floor), int(lanes),
    )


_wb_relapse_from_cached_lanes.kernel_declaration = _wb_relapse_from_cached_kernel.kernel_declaration  # type: ignore[attr-defined]
_wb_relapse_from_cached_lanes.overloads = _wb_relapse_from_cached_kernel.overloads  # type: ignore[attr-defined]
_wb_relapse_from_cached_lanes.signatures = _wb_relapse_from_cached_kernel.overloads.keys()  # type: ignore[attr-defined]
