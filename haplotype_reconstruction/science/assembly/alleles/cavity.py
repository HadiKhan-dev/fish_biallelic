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

from ....core.kernels import kernel
from ....core.numerics import log_add
from ...shared.symmetry import ceil_snap as _ceil_snap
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
    "cavity_workspace_bytes",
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

# Compact Numba array type aliases for kernel overload declarations.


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
    """Symmetric equal-Morgan cavity sub-bin layout for a component's prepared or local blocks."""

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
    """Build mirror-symmetric equal-Morgan cavity sub-bins capped at ``max_bin_morgans`` (default 0.005 M)."""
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

    for b in range(n_blk):
        lo, hi = int(starts_a[b]), int(stops_a[b])
        blk_sub_starts[b] = len(sub_starts_list)
        m_b = m[lo:hi]
        m0, m1 = float(m_b[0]), float(m_b[-1])
        span_b = max(0.0, m1 - m0)
        s_b = 1 if (hi - lo == 1 or l_cav <= 0.0 or span_b <= 0.0) else max(1, _ceil_snap(span_b / l_cav))
        if s_b == 1:
            sub_starts_list.append(lo)
            sub_stops_list.append(hi)
            sub_to_block_list.append(b)
        else:
            d_left = m_b - m0
            d_right = m1 - m_b
            eps = _SNAP_TOL * span_b
            half = s_b // 2
            is_even = (s_b % 2) == 0
            x_left = (s_b * d_left) / span_b
            n_left = np.rint(x_left)
            idx_left = np.clip(
                np.where(np.abs(x_left - n_left) <= _SNAP_TOL * np.maximum(1.0, np.abs(x_left)), n_left, np.floor(x_left)).astype(np.int64),
                0,
                (half - 1) if is_even else half,
            )
            x_right = (s_b * d_right) / span_b
            n_right = np.rint(x_right)
            idx_right = np.clip(
                (s_b if is_even else (s_b - 1))
                - np.where(np.abs(x_right - n_right) <= _SNAP_TOL * np.maximum(1.0, np.abs(x_right)), n_right, np.floor(x_right)).astype(np.int64),
                (half + 1) if is_even else half,
                s_b if is_even else (s_b - 1),
            )
            bin_id = np.where(d_left < d_right - eps, idx_left, np.where(d_right < d_left - eps, idx_right, half))
            prev = 0
            for cut in np.flatnonzero(bin_id[1:] != bin_id[:-1]) + 1:
                c = int(cut)
                sub_starts_list.append(lo + prev)
                sub_stops_list.append(lo + c)
                sub_to_block_list.append(b)
                prev = c
            sub_starts_list.append(lo + prev)
            sub_stops_list.append(hi)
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


@kernel(overloads="f64[1]:?, f64*4, f64[1]", cache=True, inline="always", nogil=True)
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


@kernel(overloads="i8[2]:?", cache=True, inline="always", nogil=True)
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


@kernel(overloads="f64[2], i8[2], i8[1], i64, i64, f64[4], i64, i64", cache=True, inline="always", nogil=True)
def _accum_bin_pair_emissions(terms, active_code, pair_term, n_active, k, emission, sample, b):
    """Sum active site terms into ``emission[sample, b]`` for all founder/background state pairs."""
    for i in range(k):
        value = 0.0
        for m_idx in range(n_active):
            value += terms[m_idx, _SELF_TERM + active_code[i, m_idx]]
        emission[sample, b, i, i] = value
        for j in range(i + 1, k):
            value = 0.0
            for m_idx in range(n_active):
                value += terms[m_idx, pair_term[4 * active_code[i, m_idx] + active_code[j, m_idx]]]
            emission[sample, b, i, j] = value
            emission[sample, b, j, i] = value
        value = 0.0
        for m_idx in range(n_active):
            value += terms[m_idx, pair_term[4 * active_code[i, m_idx] + 3]]
        emission[sample, b, i, k] = value
        emission[sample, b, k, i] = value
    value = 0.0
    for m_idx in range(n_active):
        value += terms[m_idx, _BACKGROUND_PAIR_TERM]
    emission[sample, b, k, k] = value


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
    pair_term = np.array(_CODE_PAIR_TERM, dtype=np.int8)
    bg_unc_term = pair_term[11]
    tiny = TINY_LIKELIHOOD
    for sample in prange(n):
        terms = np.empty((width, _EMISSION_TERMS))
        active_sites = np.empty(width, dtype=np.int64)
        active_code = np.empty((k, width), dtype=np.int8)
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
            if n_active == 0:
                continue
            for i in range(k):
                for m_idx in range(n_active):
                    active_code[i, m_idx] = code[i, active_sites[m_idx]]
            if want_code2:
                em_self_c2[sample, b] = self_val
                em_c2_c2[sample, b] = c2_pair_val
                for j in range(k):
                    uval = 0.0
                    for m_idx in range(n_active):
                        uval += terms[m_idx, pair_term[8 + active_code[j, m_idx]]]
                    em_unc[sample, b, j] = uval
                uval = 0.0
                for m_idx in range(n_active):
                    uval += terms[m_idx, bg_unc_term]
                em_unc[sample, b, k] = uval
            _accum_bin_pair_emissions(terms, active_code, pair_term, n_active, k, emission, sample, b)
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


@kernel(
    overloads=(
        "i8[2]:?, f64[3], b[2], f64[3], i64[1], i64[1]",
        "i8[2]:?, f64[3], b[2], f64[3], i64[1]:ro, i64[1]:ro",
    ),
    cache=True, nogil=True,
)
def _emission_grid_with_code2_pair(h, gl, observed, cohort, starts, stops):
    """Single-pass baseline emission grid plus code=2 unary, self, and independent-pair ``em_c2_c2`` (A15-03)."""
    emission, _, em_unc, em_self_c2, em_c2_c2 = _emission_grid_core(h, gl, observed, cohort, starts, stops, np.bool_(True))
    return emission, em_unc, em_self_c2, em_c2_c2


@kernel(
    overloads=(
        "i8[2], f64[3], b[2], f64[3], i64[1]*3, f64[4]",
        "i8[2], f64[3], b[2], f64[3], i64[1]:ro, i64[1]:ro, i64[1], f64[4]",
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
    width = 0
    for idx in range(m):
        b = blocks[idx]
        width = max(width, stops[b] - starts[b])
    background = np.empty((m, width))
    informative = np.empty((m, width), dtype=np.bool_)
    code = np.empty((m, k, width), dtype=np.int8)
    for idx in range(m):
        b = blocks[idx]
        start, stop = starts[b], stops[b]
        for site in range(start, stop):
            off = site - start
            called = 0
            alt = 0
            for i in range(k):
                if h[i, site] >= 0:
                    called += 1
                    alt += h[i, site]
                    code[idx, i, off] = h[i, site]
                else:
                    code[idx, i, off] = 2
            background[idx, off] = (1.0 + alt) / (2.0 + called)
            informative[idx, off] = called > 0
    pair_term = np.array(_CODE_PAIR_TERM, dtype=np.int8)
    tiny = TINY_LIKELIHOOD
    for sample in prange(n):
        terms = np.empty((width, _EMISSION_TERMS))
        active_offs = np.empty(width, dtype=np.int64)
        active_code = np.empty((k, width), dtype=np.int8)
        for idx in range(m):
            b = blocks[idx]
            start, stop = starts[b], stops[b]
            n_active = 0
            for off in range(stop - start):
                site = start + off
                if not observed[sample, site] or not informative[idx, off]:
                    continue
                _fill_site_terms(gl[sample, site], cohort[sample, site, 0], cohort[sample, site, 1], background[idx, off], tiny, terms[n_active])
                active_offs[n_active] = off
                n_active += 1
            if n_active == 0:
                for i in range(s):
                    for j in range(s):
                        emission[sample, b, i, j] = 0.0
                continue
            for i in range(k):
                for m_idx in range(n_active):
                    active_code[i, m_idx] = code[idx, i, active_offs[m_idx]]
            _accum_bin_pair_emissions(terms, active_code, pair_term, n_active, k, emission, sample, b)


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
    row = x.sum(axis=1)
    col = x.sum(axis=0)
    total = x.sum()
    stay2 = (1.0 - r) * (1.0 - r)
    rs = r * (1.0 - r)
    rr = r * r
    for i in range(s):
        for j in range(s):
            out[i, j] = stay2 * x[i, j] + rs * (row[i] * pi[j] + pi[i] * col[j]) + rr * pi[i] * pi[j] * total
    return out


@kernel(overloads="f64[2], f64[1], f64", cache=True, nogil=True)
def _redraw_backward(x, pi, r):
    s = len(pi)
    out = np.empty_like(x)
    row = x @ pi
    col = pi @ x
    total = pi @ row
    stay2 = (1.0 - r) * (1.0 - r)
    rs = r * (1.0 - r)
    rr = r * r
    for i in range(s):
        for j in range(s):
            out[i, j] = stay2 * x[i, j] + rs * (row[i] + col[j]) + rr * total
    return out


@kernel(overloads="f64[2], f64[1], f64, f64[1], f64[1], b, f64[2]", cache=True, inline="always", nogil=True)
def _redraw_forward_inplace(x, pi, r, row, col, sym, out):
    """Zero-allocation forward redraw transition (upper-triangle fast path when ``sym`` is True)."""
    s = len(pi)
    stay2 = (1.0 - r) * (1.0 - r)
    rs = r * (1.0 - r)
    rr = r * r
    tot_x = 0.0
    if sym:
        for i in range(s):
            acc = 0.0
            for j in range(s):
                acc += x[i, j]
            row[i] = acc
            tot_x += acc
        rr_tot = rr * tot_x
        for i in range(s):
            ri = row[i]
            pii = pi[i]
            for j in range(i, s):
                v = stay2 * x[i, j] + rs * (ri * pi[j] + pii * row[j]) + rr_tot * (pii * pi[j])
                out[i, j] = v
                out[j, i] = v
        return
    for j in range(s):
        col[j] = 0.0
    for i in range(s):
        acc = 0.0
        for j in range(s):
            v = x[i, j]
            acc += v
            col[j] += v
        row[i] = acc
        tot_x += acc
    rr_tot = rr * tot_x
    for i in range(s):
        ri = row[i]
        pii = pi[i]
        for j in range(s):
            out[i, j] = stay2 * x[i, j] + rs * (ri * pi[j] + pii * col[j]) + rr_tot * (pii * pi[j])


@kernel(overloads="f64[2], f64[1], f64, f64[1], f64[1], b, f64[2]", cache=True, inline="always", nogil=True)
def _redraw_backward_inplace(x, pi, r, row, col, sym, out):
    """Zero-allocation backward redraw transition (upper-triangle fast path when ``sym`` is True)."""
    s = len(pi)
    stay2 = (1.0 - r) * (1.0 - r)
    rs = r * (1.0 - r)
    rr = r * r
    tot_pi = 0.0
    if sym:
        for i in range(s):
            acc = 0.0
            for j in range(s):
                acc += x[i, j] * pi[j]
            row[i] = acc
            tot_pi += pi[i] * acc
        rr_tot = rr * tot_pi
        for i in range(s):
            ri = row[i]
            for j in range(i, s):
                v = stay2 * x[i, j] + rs * (ri + row[j]) + rr_tot
                out[i, j] = v
                out[j, i] = v
        return
    for j in range(s):
        col[j] = 0.0
    for i in range(s):
        pii = pi[i]
        acc = 0.0
        for j in range(s):
            v = x[i, j]
            acc += v * pi[j]
            col[j] += pii * v
        row[i] = acc
        tot_pi += pii * acc
    rr_tot = rr * tot_pi
    for i in range(s):
        ri = row[i]
        for j in range(s):
            out[i, j] = stay2 * x[i, j] + rs * (ri + col[j]) + rr_tot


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


@kernel(overloads="f64[2], f64[1], f64", cache=True, nogil=True)
def _redraw_forward_log(log_x, log_pi, u):
    """Exact log-space forward redraw transition for scaled genetic distance ``u = rate * dm``."""
    s = len(log_pi)
    if u <= 0.0:
        return log_x.copy()
    r = -math.expm1(-u)
    if r <= 0.0:
        return log_x.copy()
    two_log_stay, log_r_stay, two_log_r = -2.0 * u, math.log(r) - u, 2.0 * math.log(r)
    log_row = np.empty(s, dtype=np.float64)
    log_col = np.empty(s, dtype=np.float64)
    buf = np.empty(s, dtype=np.float64)
    for i in range(s):
        log_row[i] = _lse_1d(log_x[i])
    for j in range(s):
        for i in range(s):
            buf[i] = log_x[i, j]
        log_col[j] = _lse_1d(buf)
    log_tot = _lse_1d(log_row)
    out = np.empty_like(log_x)
    for i in range(s):
        for j in range(s):
            out[i, j] = log_add(
                log_add(two_log_stay + log_x[i, j], (two_log_r + log_tot) + (log_pi[i] + log_pi[j])),
                log_add((log_r_stay + log_row[i]) + log_pi[j], (log_r_stay + log_col[j]) + log_pi[i]),
            )
    return out


@kernel(overloads="f64[2], f64[1], f64", cache=True, nogil=True)
def _redraw_backward_log(log_y, log_pi, u):
    """Exact log-space backward redraw transition for scaled genetic distance ``u = rate * dm``."""
    s = len(log_pi)
    if u <= 0.0:
        return log_y.copy()
    r = -math.expm1(-u)
    if r <= 0.0:
        return log_y.copy()
    two_log_stay, log_r_stay, two_log_r = -2.0 * u, math.log(r) - u, 2.0 * math.log(r)
    log_row = np.empty(s, dtype=np.float64)
    log_col = np.empty(s, dtype=np.float64)
    buf = np.empty(s, dtype=np.float64)
    for i in range(s):
        for k in range(s):
            buf[k] = log_y[i, k] + log_pi[k]
        log_row[i] = _lse_1d(buf)
    for j in range(s):
        for k in range(s):
            buf[k] = log_y[k, j] + log_pi[k]
        log_col[j] = _lse_1d(buf)
    for i in range(s):
        buf[i] = log_pi[i] + log_row[i]
    log_tot = _lse_1d(buf)
    out = np.empty_like(log_y)
    for i in range(s):
        for j in range(s):
            out[i, j] = log_add(
                log_add(two_log_stay + log_y[i, j], two_log_r + log_tot),
                log_add(log_r_stay + log_row[i], log_r_stay + log_col[j]),
            )
    return out


@kernel(overloads="i64, f64, f64[1]:?, i64, f64", cache=True, inline="always", nogil=True)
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
    has_pos_pi = False
    all_pos_pi = True
    for i in range(s):
        if pi[i] > 0.0:
            log_pi[i] = math.log(pi[i])
            if not has_pos_pi or pi[i] < min_pos_pi:
                min_pos_pi = pi[i]
                has_pos_pi = True
        else:
            log_pi[i] = -np.inf
            all_pos_pi = False
    if not has_pos_pi:
        min_pos_pi = 0.0
    r_arr = np.empty(bins, dtype=np.float64)
    if bins > 0:
        r_arr[0] = 0.0
    has_tiny_edge = (not has_pos_pi) or (min_pos_pi < _MIN_EDGE_FLOOR)
    for b in range(1, bins):
        u = rate * intervals_morgans[b - 1]
        rv = -math.expm1(-u)
        r_arr[b] = rv
        if not has_tiny_edge and not (u > 0.0 and rv * min_pos_pi >= _MIN_EDGE_FLOOR):
            has_tiny_edge = True
    return pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi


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


@kernel(overloads="f64[4], i64, i64, f64[1], b, b, f64[2]", cache=True, inline="always", nogil=True)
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
    if sym:
        for i in range(s):
            if pi[i] > 0.0:
                for j in range(i, s):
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
            for j in range(i, s):
                ev = math.exp(log_em[sample, b, i, j] - m_e) if (pi_i and pi[j] > 0.0) else 0.0
                e_out[i, j] = ev
                e_out[j, i] = ev
        return True
    for i in range(s):
        if pi[i] > 0.0:
            for j in range(s):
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
        for j in range(s):
            e_out[i, j] = math.exp(log_em[sample, b, i, j] - m_e) if (pi_i and pi[j] > 0.0) else 0.0
    return True


@kernel(overloads="f64[4], i64, i64, f64[1], f64[2]", cache=True, inline="always", nogil=True)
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


@kernel(overloads="f64[2], f64[2], b", cache=True, inline="always", nogil=True)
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
    cache=True, inline="always", nogil=True,
)
def _lin_bwd_step(beta, e_b, pi, r, row, col, sym, x_tmp, beta_next):
    """Apply emission ``e_b`` and backward redraw transition into ``beta``; False on underflow."""
    s = len(pi)
    stay2 = (1.0 - r) * (1.0 - r)
    rs = r * (1.0 - r)
    rr = r * r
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
                bv = stay2 * x_tmp[i, j] + rs * (ri + row[j]) + rr_tot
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


@kernel(overloads="f64[2], f64[2], f64[1]", cache=True, inline="always", nogil=True)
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


@kernel(overloads="f64[2], f64[2], f64[1], f64, f64[2]", cache=True, inline="always", nogil=True)
def _log_bwd_step(beta, log_e, log_pi, u, tmp):
    """Apply ``log_e`` and exact log-space backward redraw into ``beta``."""
    s = len(log_pi)
    for i in range(s):
        for j in range(s):
            tmp[i, j] = beta[i, j] + log_e[i, j]
    nxt = _redraw_backward_log(tmp, log_pi, u)
    lse_b = _lse_2d(nxt)
    is_fin = math.isfinite(lse_b)
    for i in range(s):
        for j in range(s):
            beta[i, j] = (nxt[i, j] - lse_b) if is_fin else 0.0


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


@kernel(overloads="f64[4], f64[1]:?, f64*3, i64", cache=True, parallel=True, nogil=True)
def _carrier_weights_lanes(weights, intervals_morgans, rate, background_mass, count_band, lanes):
    """Overwrite ``weights`` (log emissions on entry) with normalised cavity weights; return MAP background slots."""
    n, bins, s, _ = weights.shape
    if s <= 0:
        return np.zeros((n, bins), dtype=np.int8)
    slots = np.empty((n, bins), dtype=np.int8)
    pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi = _prepare_hmm_params(s, background_mass, intervals_morgans, bins, rate)
    active = min(n, max(1, lanes))
    for lane in prange(active):
        predicted = np.empty((bins, s, s), dtype=np.float64)
        e_all = np.empty((bins, s, s), dtype=np.float64)
        x = np.empty((s, s), dtype=np.float64)
        x_next = np.empty((s, s), dtype=np.float64)
        beta = np.empty((s, s), dtype=np.float64)
        beta_next = np.empty((s, s), dtype=np.float64)
        row = np.empty(s, dtype=np.float64)
        col = np.empty(s, dtype=np.float64)
        log_e = np.empty((s, s), dtype=np.float64)
        log_w = np.empty((s, s), dtype=np.float64)
        log_post = np.empty((s, s), dtype=np.float64)
        for sample in range(lane, n, active):
            ok = not has_tiny_edge
            sym = _is_sample_sym(weights, sample) if ok else False
            if ok:
                _copy_2d(pi_outer, x)
                for b in range(bins):
                    if b:
                        _redraw_forward_inplace(x, pi, r_arr[b], row, col, sym, x_next)
                        x, x_next = x_next, x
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
                    if b and not _lin_bwd_step(beta, e_all[b], pi, r_arr[b], row, col, sym, x, beta_next):
                        ok = False
                        break
            if ok:
                weights[sample] = predicted
            else:
                for i in range(s):
                    for j in range(s):
                        x[i, j] = log_pi[i] + log_pi[j]
                for b in range(bins):
                    if b:
                        x = _redraw_forward_log(x, log_pi, rate * intervals_morgans[b - 1])
                    _copy_2d(x, predicted[b])
                    _extract_log_e(weights, sample, b, pi, log_e)
                    _log_fwd_update(x, log_e, log_pi)
                beta[:, :] = 0.0
                for b in range(bins - 1, -1, -1):
                    _extract_log_e(weights, sample, b, pi, log_e)
                    for i in range(s):
                        for j in range(s):
                            lw = predicted[b, i, j] + beta[i, j]
                            log_w[i, j] = lw
                            log_post[i, j] = lw + log_e[i, j]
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
                    else:
                        slots[sample, b] = 0
                    if b:
                        _log_bwd_step(beta, log_e, log_pi, rate * intervals_morgans[b - 1], log_post)
    return slots


def _carrier_weights(weights, intervals_morgans, rate, background_mass, count_band):
    lanes = min(int(weights.shape[0]), max(1, int(get_num_threads())))
    return _carrier_weights_lanes(weights, intervals_morgans, rate, background_mass, count_band, lanes)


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
    a = delta + log_stay
    m = a if a >= log_switch else log_switch
    diff = a - log_switch
    return m + np.log1p(np.exp(-diff if diff >= 0.0 else diff))


@kernel(
    overloads=(
        "f64[2], f64[4], f64[3], f64[2], none, none, i64*5, f64, f64",
        "f64[2], f64[4], f64[3], f64[2], b[2]:?, f64[2]:?, i64*5, f64, f64",
    ),
    cache=True, inline="always", nogil=True,
)
def _founder_bin_delta(c_mat, em_full, em_unc, em_self_c2, unmasked_sub, em_c2_c2, sample, u, r, k, s, ls, lsw):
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
            if unmasked_sub is not None and em_c2_c2 is not None and j < k and unmasked_sub[j, u]:
                d_rj = em_unc[sample, u, r] - em_c2_c2[sample, u]
            else:
                d_rj = em_full[sample, u, r, j] - em_unc[sample, u, j]
            mass += w_rj
            delta += w_rj * d_rj
            mix += w_rj * _mix_log_bf(d_rj, ls, lsw)
    return mass, delta, mix


@kernel(
    overloads=(
        "f64[4], f64[4], f64[3], f64[2], f64[1], omit(None), omit(None)",
        "f64[4], f64[4], f64[3], f64[2], f64[1], none, none",
        "f64[4], f64[4], f64[3], f64[2], f64[1], b[2]:?, f64[2]:?",
    ),
    cache=True, parallel=True, nogil=True,
)
def _cavity_block_stats(cavity, em_full, em_unc, em_self_c2, block_recomb, unmasked_sub=None, em_c2_c2=None):
    """Stream per-(founder, bin) expected carrier mass, raw delta_own, and recombinant-aware delta_mix (A15-03)."""
    n, bins, s, _ = cavity.shape
    k = s - 1
    car_mass = np.zeros((k, bins))
    delta_own = np.zeros((k, bins))
    delta_mix = np.zeros((k, bins))
    for b in prange(bins):
        rho = block_recomb[b]
        ls = np.log1p(-rho)
        lsw = np.log(rho)
        for r in range(k):
            mass = 0.0
            delta = 0.0
            mix = 0.0
            for sample in range(n):
                m_u, do_u, dm_u = _founder_bin_delta(
                    cavity[sample, b], em_full, em_unc, em_self_c2, unmasked_sub, em_c2_c2, sample, b, r, k, s, ls, lsw
                )
                mass += m_u
                delta += do_u
                mix += dm_u
            car_mass[r, b] = mass
            delta_own[r, b] = delta
            delta_mix[r, b] = mix
    return car_mass, delta_own, delta_mix


@kernel(
    overloads="b, f64[2], f64[2], f64[1], f64[1], f64[2], f64*3, f64[2], f64[2], f64[1], f64[1], f64[2]",
    cache=True, inline="always", nogil=True,
)
def _combine_span_cavity(ok_linear, pred_s0, beta_s1, pi, log_pi, pi_outer, rate, d_left, d_right, fwd_u, bwd_u, row_tmp, col_tmp, out_c):
    """Exact whole-block cavity at internal offset ``(d_left, d_right)`` via Li-Stephens semigroup (A15-02)."""
    s = len(pi)
    if ok_linear:
        use_sym = ok_linear and False
        if d_left > 0.0:
            _redraw_forward_inplace(pred_s0, pi, -math.expm1(-(rate * d_left)), row_tmp, col_tmp, use_sym, fwd_u)
        else:
            _copy_2d(pred_s0, fwd_u)
        if d_right > 0.0:
            _redraw_backward_inplace(beta_s1, pi, -math.expm1(-(rate * d_right)), row_tmp, col_tmp, use_sym, bwd_u)
        else:
            _copy_2d(beta_s1, bwd_u)
        for i in range(s):
            for j in range(s):
                out_c[i, j] = fwd_u[i, j] * bwd_u[i, j]
        if not _normalize_inplace(out_c):
            return False
    else:
        lf = _redraw_forward_log(pred_s0, log_pi, rate * d_left)
        lb = _redraw_backward_log(beta_s1, log_pi, rate * d_right)
        for i in range(s):
            for j in range(s):
                out_c[i, j] = lf[i, j] + lb[i, j]
        lse_c = _lse_2d(out_c)
        c_fin = math.isfinite(lse_c)
        for i in range(s):
            for j in range(s):
                out_c[i, j] = math.exp(out_c[i, j] - lse_c) if c_fin else pi_outer[i, j]
    for i in range(s):
        for j in range(i + 1, s):
            avg = 0.5 * (out_c[i, j] + out_c[j, i])
            out_c[i, j] = avg
            out_c[j, i] = avg
    return True


@kernel(overloads="f64[2], i64[1], i64*3, f64[3], i64, i64", cache=True, inline="always", nogil=True)
def _accum_excess_mass(mat, cls_members, m0, m1, s, buf, off, a_idx):
    """Accumulate O(|C| * S) symmetrized excess carrier mass for one twin class ``[m0, m1)`` on density ``mat``."""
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
                    buf[off, r, a_idx] += mat[r, r] - other
            elif mat[r, j] > other:
                buf[off, r, a_idx] += 2.0 * (mat[r, j] - other)


@kernel(
    overloads=(
        (
            "i64*7, b, f64[2], f64[2], f64[1], f64[2], f64[1], f64[1]:?, f64, i64[1]*3, f64[4], f64[3], f64[2], "
            "none, none, f64[1], f64[1], f64[2]*6, f64[1], f64[1], f64[3]*5"
        ),
        (
            "i64*7, b, f64[2], f64[2], f64[1], f64[2], f64[1], f64[1]:?, f64, i64[1]*3, f64[4], f64[3], f64[2], "
            "b[2]:?, f64[2]:?, f64[1], f64[1], f64[2]*6, f64[1], f64[1], f64[3]*5"
        ),
    ),
    cache=True, nogil=True,
)
def _accum_block_rescue(
    sample, off, a_idx, s0, s1, k, s, ok_linear, pred_s0, beta_s1, pi, pi_outer, log_pi,
    intervals_morgans, rate, cls_offsets, mem_offsets, cls_members, em_full, em_unc, em_self_c2,
    unmasked_sub, em_c2_c2, log_stay, log_switch, l_mat, r_mat, c_mat, fwd_u, bwd_u, c_u, row_tmp, col_tmp,
    l_buf, r_buf, c_buf, do_buf, dm_buf,
):
    """Evaluate strictly-left L, strictly-right R, and strictly-outside whole-block cavity C excess masses plus
    whole-block delta_own / delta_mix for one sample and active block ``b = [s0, s1)`` (A15-02, A15-03)."""
    if ok_linear:
        for i in range(s):
            for j in range(s):
                l_mat[i, j] = pred_s0[i, j]
                r_mat[i, j] = beta_s1[i, j] * pi_outer[i, j]
        if not (_normalize_inplace(l_mat) and _normalize_inplace(r_mat)):
            return False
    else:
        for i in range(s):
            for j in range(s):
                l_mat[i, j] = pred_s0[i, j]
                r_mat[i, j] = beta_s1[i, j] + (log_pi[i] + log_pi[j])
        lse_l, lse_r = _lse_2d(l_mat), _lse_2d(r_mat)
        l_fin, r_fin = math.isfinite(lse_l), math.isfinite(lse_r)
        for i in range(s):
            for j in range(s):
                l_mat[i, j] = math.exp(l_mat[i, j] - lse_l) if l_fin else pi_outer[i, j]
                r_mat[i, j] = math.exp(r_mat[i, j] - lse_r) if r_fin else pi_outer[i, j]
    for i in range(s):
        for j in range(i + 1, s):
            al = 0.5 * (l_mat[i, j] + l_mat[j, i])
            ar = 0.5 * (r_mat[i, j] + r_mat[j, i])
            l_mat[i, j] = l_mat[j, i] = al
            r_mat[i, j] = r_mat[j, i] = ar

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
        _accum_excess_mass(l_mat, cls_members, m0, m1, s, l_buf, off, a_idx)
        _accum_excess_mass(r_mat, cls_members, m0, m1, s, r_buf, off, a_idx)
        _accum_excess_mass(c_mat, cls_members, m0, m1, s, c_buf, off, a_idx)

    multi_span = (s1 - s0 > 1) and (span_int > 0.0)
    for u in range(s0, s1):
        if multi_span:
            d_left = 0.0
            for v in range(s0, u):
                if intervals_morgans[v] > 0.0:
                    d_left += intervals_morgans[v]
            d_right = 0.0
            for v in range(u, s1 - 1):
                if intervals_morgans[v] > 0.0:
                    d_right += intervals_morgans[v]
            if not _combine_span_cavity(ok_linear, pred_s0, beta_s1, pi, log_pi, pi_outer, rate, d_left, d_right, fwd_u, bwd_u, row_tmp, col_tmp, c_u):
                return False
            c_use = c_u
        else:
            c_use = c_mat
        ls_u, lsw_u = log_stay[u], log_switch[u]
        for cls_i in range(c_start, c_stop):
            for idx_m in range(mem_offsets[cls_i], mem_offsets[cls_i + 1]):
                r = cls_members[idx_m]
                _, do_u, dm_u = _founder_bin_delta(
                    c_use, em_full, em_unc, em_self_c2, unmasked_sub, em_c2_c2, sample, u, r, k, s, ls_u, lsw_u
                )
                do_buf[off, r, a_idx] += do_u
                dm_buf[off, r, a_idx] += dm_u
    return True


@kernel(
    overloads=(
        (
            "f64[4], f64[4], f64[3], f64[2], f64[1], f64[1]:?, f64, f64, i64[1], i64[1], b[1], i64[2], i64, "
            "omit(None), omit(None)"
        ),
        "f64[4], f64[4], f64[3], f64[2], f64[1], f64[1]:?, f64, f64, i64[1], i64[1], b[1], i64[2], i64, none, none",
        (
            "f64[4], f64[4], f64[3], f64[2], f64[1], f64[1]:?, f64, f64, i64[1], i64[1], b[1], i64[2], i64, "
            "b[2]:?, f64[2]:?"
        ),
    ),
    cache=True, parallel=True, nogil=True,
)
def _cavity_block_rescue_lanes(
    log_em, em_full, em_unc, em_self_c2, sub_recomb, intervals_morgans, rate, background_mass,
    blk_sub_starts, blk_sub_stops, active_blocks, class_id, lanes, unmasked_sub=None, em_c2_c2=None,
):
    """Streaming forward-backward pass over B_sub sub-bins computing per-(founder, block) strictly-left,
    strictly-right, and whole-block cavity excess masses plus whole-block delta_own / delta_mix."""
    n, n_sub, s, _ = log_em.shape
    k = s - 1 if s > 1 else 0
    n_blk = len(blk_sub_starts)
    out_l = np.zeros((k, n_blk), dtype=np.float64)
    out_r = np.zeros((k, n_blk), dtype=np.float64)
    out_c = np.zeros((k, n_blk), dtype=np.float64)
    out_do = np.zeros((k, n_blk), dtype=np.float64)
    out_dm = np.zeros((k, n_blk), dtype=np.float64)
    if k < 2 or n == 0 or n_sub == 0 or n_blk < 2:
        return out_l, out_r, out_c, out_do, out_dm

    active_idx = np.empty(n_blk, dtype=np.int64)
    start_sub_to_active = np.full(n_sub, -1, dtype=np.int64)
    end_sub_to_active = np.full(n_sub, -1, dtype=np.int64)
    cls_offsets = np.empty(n_blk + 1, dtype=np.int64)
    mem_offsets = np.empty(n_blk * (k // 2) + 1, dtype=np.int64)
    cls_members = np.empty(n_blk * k, dtype=np.int64)
    seen_row = np.empty(k, dtype=np.bool_)
    tmp_members = np.empty(k, dtype=np.int64)
    n_active = n_classes = n_members = 0
    cls_offsets[0] = mem_offsets[0] = 0
    for b in range(n_blk):
        if not active_blocks[b]:
            continue
        s0, s1 = blk_sub_starts[b], blk_sub_stops[b]
        if s0 < 0 or s1 <= s0 or s1 > n_sub:
            continue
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
        if n_classes > blk_classes_start:
            active_idx[n_active] = b
            start_sub_to_active[s0] = n_active
            end_sub_to_active[s1 - 1] = n_active
            n_active += 1
            cls_offsets[n_active] = n_classes
    if n_active == 0:
        return out_l, out_r, out_c, out_do, out_dm

    pi, log_pi, pi_outer, r_arr, has_tiny_edge, all_pos_pi = _prepare_hmm_params(s, background_mass, intervals_morgans, n_sub, rate)
    log_stay = np.empty(n_sub, dtype=np.float64)
    log_switch = np.empty(n_sub, dtype=np.float64)
    for u in range(n_sub):
        log_stay[u] = math.log1p(-sub_recomb[u])
        log_switch[u] = math.log(sub_recomb[u])

    active = min(n, max(1, lanes))
    per_lane_pred = 8 * n_active * s * s
    per_sample_buf = 5 * 8 * k * n_active
    if active == 1:
        lane_cap = chunk = 1
    else:
        scratch_budget = 8 * active * n_sub * s * s
        per_lane_total = per_lane_pred + per_sample_buf
        lane_cap = max(1, min(active, scratch_budget // per_lane_total if per_lane_total > 0 else active))
        buf_cap = min(8 << 20, scratch_budget - lane_cap * per_lane_pred)
        target_chunk = n if per_sample_buf <= 0 else (1 if buf_cap <= 0 else min(64, buf_cap // per_sample_buf))
        chunk = min(n, max(lane_cap, target_chunk))

    predicted_all = np.empty((lane_cap, n_active, s, s), dtype=np.float64)
    l_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    r_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    c_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    do_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    dm_buf = np.empty((chunk, k, n_active), dtype=np.float64)

    for base in range(0, n, chunk):
        count = min(n, base + chunk) - base
        lane_count = min(count, lane_cap)
        for lane in prange(lane_count):
            predicted = predicted_all[lane]
            x = np.empty((s, s), dtype=np.float64)
            x_next = np.empty((s, s), dtype=np.float64)
            beta = np.empty((s, s), dtype=np.float64)
            beta_next = np.empty((s, s), dtype=np.float64)
            row = np.empty(s, dtype=np.float64)
            col = np.empty(s, dtype=np.float64)
            e_b = np.empty((s, s), dtype=np.float64)
            l_mat = np.empty((s, s), dtype=np.float64)
            r_mat = np.empty((s, s), dtype=np.float64)
            c_mat = np.empty((s, s), dtype=np.float64)
            fwd_u = np.empty((s, s), dtype=np.float64)
            bwd_u = np.empty((s, s), dtype=np.float64)
            c_u = np.empty((s, s), dtype=np.float64)
            log_e = np.empty((s, s), dtype=np.float64)
            log_post = np.empty((s, s), dtype=np.float64)
            for off in range(lane, count, lane_count):
                sample = base + off
                ok = not has_tiny_edge
                sym = _is_sample_sym(log_em, sample) if ok else False
                if ok:
                    _copy_2d(pi_outer, x)
                    for u in range(n_sub):
                        if u:
                            _redraw_forward_inplace(x, pi, r_arr[u], row, col, sym, x_next)
                            x, x_next = x_next, x
                        a_start = start_sub_to_active[u]
                        if a_start >= 0:
                            _copy_2d(x, predicted[a_start])
                        if not _extract_linear_e(log_em, sample, u, pi, sym, all_pos_pi, e_b) or not _lin_fwd_update(x, e_b, sym):
                            ok = False
                            break
                if ok:
                    beta[:, :] = 1.0
                    for u in range(n_sub - 1, -1, -1):
                        a_hit = end_sub_to_active[u]
                        if a_hit >= 0:
                            b_hit = active_idx[a_hit]
                            if not _accum_block_rescue(
                                sample, off, a_hit, blk_sub_starts[b_hit], blk_sub_stops[b_hit], k, s, ok,
                                predicted[a_hit], beta, pi, pi_outer, log_pi, intervals_morgans, rate,
                                cls_offsets, mem_offsets, cls_members, em_full, em_unc, em_self_c2,
                                unmasked_sub, em_c2_c2, log_stay, log_switch,
                                l_mat, r_mat, c_mat, fwd_u, bwd_u, c_u, row, col, l_buf, r_buf, c_buf, do_buf, dm_buf,
                            ):
                                ok = False
                                break
                        if u and (
                            not _extract_linear_e(log_em, sample, u, pi, sym, all_pos_pi, e_b)
                            or not _lin_bwd_step(beta, e_b, pi, r_arr[u], row, col, sym, x, beta_next)
                        ):
                            ok = False
                            break
                if not ok:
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
                    beta[:, :] = 0.0
                    for u in range(n_sub - 1, -1, -1):
                        a_hit = end_sub_to_active[u]
                        if a_hit >= 0:
                            b_hit = active_idx[a_hit]
                            _accum_block_rescue(
                                sample, off, a_hit, blk_sub_starts[b_hit], blk_sub_stops[b_hit], k, s, ok,
                                predicted[a_hit], beta, pi, pi_outer, log_pi, intervals_morgans, rate,
                                cls_offsets, mem_offsets, cls_members, em_full, em_unc, em_self_c2,
                                unmasked_sub, em_c2_c2, log_stay, log_switch,
                                l_mat, r_mat, c_mat, fwd_u, bwd_u, c_u, row, col, l_buf, r_buf, c_buf, do_buf, dm_buf,
                            )
                        if u:
                            _extract_log_e(log_em, sample, u, pi, log_e)
                            _log_bwd_step(beta, log_e, log_pi, rate * intervals_morgans[u - 1], log_post)
        for off in range(count):
            for a_idx in range(n_active):
                b = active_idx[a_idx]
                for r in range(k):
                    out_l[r, b] += l_buf[off, r, a_idx]
                    out_r[r, b] += r_buf[off, r, a_idx]
                    out_c[r, b] += c_buf[off, r, a_idx]
                    out_do[r, b] += do_buf[off, r, a_idx]
                    out_dm[r, b] += dm_buf[off, r, a_idx]
    return out_l, out_r, out_c, out_do, out_dm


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
    if unmasked_sub is None or em_c2_c2 is None:
        return _cavity_block_rescue_lanes(
            log_em, em_full, em_unc, em_self_c2, sub_recomb, intervals_morgans, float(rate),
            float(background_mass), blk_sub_starts, blk_sub_stops, active_blocks, class_id, lanes,
        )
    return _cavity_block_rescue_lanes(
        log_em, em_full, em_unc, em_self_c2, sub_recomb, intervals_morgans, float(rate),
        float(background_mass), blk_sub_starts, blk_sub_stops, active_blocks, class_id, lanes,
        unmasked_sub, em_c2_c2,
    )


def cavity_workspace_bytes(samples: int, sites: int, blocks: int, founders: int, threads: int = 1) -> int:
    """Peak additional bytes of the cavity-zipper HMM: GL, float64[N, L, 2] cohort law and mask slices,
    em_full and cav (two N x B_sub x S x S arrays, zero third 4D tensor), em_unc, thread forward buffers
    and refit outputs."""
    s = int(founders) + 1
    active = min(int(samples), max(1, int(threads)))
    slices = int(samples) * int(sites) * (3 * 8 + 2 * 8 + 1)
    grids = 2 * 8 * int(samples) * int(blocks) * s * s
    code2 = 8 * int(samples) * int(blocks) * (s + 1)
    scratch = 8 * int(blocks) * s * s * active
    outputs = 3 * 8 * int(founders) * int(sites)
    return slices + grids + code2 + scratch + outputs
