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
from numba import get_num_threads, prange, types

from ....core.kernels import kernel
from ...shared.symmetry import ceil_snap as _ceil_snap
from ..parameters import GAP_REFIT_CAVITY_MAX_BIN_MORGANS
from .parameters import TINY_LIKELIHOOD

__all__ = [
    "CavitySubbins",
    "build_cavity_subbins",
    "endpoint_midpoint_intervals",
    "_emission_grid",
    "_emission_grid_with_code2",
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
# Smallest positive normal float64 (sys.float_info.min); guards linear-space normalization in
# _carrier_weights_lanes before switching that sample to the exact log-space fallback.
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
    """Symmetric equal-Morgan cavity sub-bin layout for a component's prepared or local blocks.

    Any block ``b`` whose own Morgan span ``M[stops[b] - 1] - M[starts[b]]`` exceeds ``max_bin_morgans``
    is partitioned symmetrically into equal-Morgan intervals (with an explicit mirror-symmetric midpoint
    slot for exact-midpoint sites when ``s_b`` is even, omitting empty intervals). Blocks with
    ``span_b <= max_bin_morgans`` keep ``s_b == 1`` identically (100% no-op on dense WGS).
    """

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
    """Build mirror-symmetric equal-Morgan cavity sub-bins capped at ``max_bin_morgans`` (default 0.005 M).

    Parameters
    ----------
    starts, stops:
        int64[B] inclusive/exclusive site index bounds of the component's blocks (each non-empty).
    site_morgans:
        float64[L] non-decreasing cumulative genetic coordinates (Morgans) for every component site.
    max_bin_morgans:
        Maximum own Morgan span per cavity sub-bin (default 0.005 M = 0.50 cM). Non-positive disables splitting.
    """
    starts_a = np.ascontiguousarray(starts, dtype=np.int64)
    stops_a = np.ascontiguousarray(stops, dtype=np.int64)
    if len(starts_a) != len(stops_a):
        raise ValueError("starts and stops must have matching lengths")
    m = np.asarray(site_morgans, dtype=np.float64)
    n_blk = int(len(starts_a))
    l_cav = float(max_bin_morgans)

    if n_blk == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return CavitySubbins(empty_i, empty_i, empty_i, empty_i, empty_i, empty_f, empty_f, empty_f)

    if np.any(stops_a <= starts_a) or np.any(starts_a < 0) or np.any(stops_a > len(m)):
        raise ValueError("block bounds must satisfy 0 <= start < stop <= len(site_morgans)")

    sub_starts_list: list[int] = []
    sub_stops_list: list[int] = []
    sub_to_block_list: list[int] = []
    blk_sub_starts = np.empty(n_blk, dtype=np.int64)
    blk_sub_stops = np.empty(n_blk, dtype=np.int64)

    for b in range(n_blk):
        lo, hi = int(starts_a[b]), int(stops_a[b])
        length_b = hi - lo
        blk_sub_starts[b] = len(sub_starts_list)
        m_b = m[lo:hi]
        m0 = float(m_b[0])
        m1 = float(m_b[-1])
        span_b = max(0.0, m1 - m0)
        if length_b == 1 or l_cav <= 0.0 or span_b <= 0.0:
            s_b = 1
        else:
            s_b = max(1, _ceil_snap(span_b / l_cav))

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
            left_cap = (half - 1) if is_even else half
            right_lo = (half + 1) if is_even else half
            right_top = s_b if is_even else (s_b - 1)

            x_left = (s_b * d_left) / span_b
            n_left = np.rint(x_left)
            idx_left = np.where(
                np.abs(x_left - n_left) <= _SNAP_TOL * np.maximum(1.0, np.abs(x_left)),
                n_left,
                np.floor(x_left),
            ).astype(np.int64)
            idx_left = np.clip(idx_left, 0, left_cap)

            x_right = (s_b * d_right) / span_b
            n_right = np.rint(x_right)
            idx_right = np.where(
                np.abs(x_right - n_right) <= _SNAP_TOL * np.maximum(1.0, np.abs(x_right)),
                n_right,
                np.floor(x_right),
            ).astype(np.int64)
            idx_right = np.clip(right_top - idx_right, right_lo, right_top)

            bin_id = np.where(
                d_left < d_right - eps,
                idx_left,
                np.where(d_right < d_left - eps, idx_right, half),
            )
            cuts = np.flatnonzero(bin_id[1:] != bin_id[:-1]) + 1
            prev = 0
            for cut in cuts:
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
    sub_to_block = np.asarray(sub_to_block_list, dtype=np.int64)
    sub_intervals = endpoint_midpoint_intervals(m, sub_starts, sub_stops)
    sub_spans = np.ascontiguousarray(np.maximum(m[sub_stops - 1] - m[sub_starts], 0.0), dtype=np.float64)
    blk_intervals = endpoint_midpoint_intervals(m, starts_a, stops_a)
    return CavitySubbins(
        starts=sub_starts,
        stops=sub_stops,
        sub_to_block=sub_to_block,
        block_sub_starts=blk_sub_starts,
        block_sub_stops=blk_sub_stops,
        intervals_morgans=sub_intervals,
        spans_morgans=sub_spans,
        block_intervals_morgans=blk_intervals,
    )

# Per site, a copy state's allele probability is 0 or 1 (a called founder), the site's panel-call frequency (an
# uncalled founder) or the cell's cohort ALT frequency (the background state, a copy no founder explains: the
# unexplained copy's law, science.shared.misfit): codes 0, 1, 2, 3. The emission term of a state pair depends only
# on its unordered code pair, terms 0-9 for (0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (2, 2), (2, 3),
# (3, 3), or, for a founder paired with itself (both copies one founder), on its code: terms 10, 11, 12. Two
# background copies, term 9, draw the cohort genotype itself.
_EMISSION_TERMS = 13
_TERM_LOW = (0, 0, 0, 0, 1, 1, 1, 2, 2, 3)
_TERM_HIGH = (0, 1, 2, 3, 1, 2, 3, 2, 3, 3)
_CODE_PAIR_TERM = (0, 1, 2, 3, 1, 4, 5, 6, 2, 5, 7, 8, 3, 6, 8, 9)
_SELF_TERM = 10
_SELF_UNCALLED_TERM = 12
_BACKGROUND_PAIR_TERM = 9


@kernel(overloads=((types.int64, types.float64, types.float64),), cache=True, inline="always", nogil=True)
def _code_probability(code, uncalled, unexplained):
    return unexplained if code == 3 else (uncalled if code == 2 else float(code))


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
            types.float64,
            types.float64,
            types.float64,
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 1, "C", readonly=True),
            types.float64,
            types.float64,
            types.float64,
            types.float64,
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    inline="always",
    nogil=True,
)
def _fill_site_terms(e, q0, q2, uncalled, tiny, out):
    """Fill the 13 log-emission terms for one observed informative cell (strictly REF/ALT symmetric)."""
    total = (e[0] + e[2]) + e[1]
    q1 = 1.0 - (q0 + q2)
    if q1 < 0.0:
        q1 = 0.0
    unexplained = q2 + 0.5 * q1
    for term in range(_EMISSION_TERMS):
        if term == _BACKGROUND_PAIR_TERM:
            p0 = q0
            p1 = q1
            p2 = q2
        elif term < _SELF_TERM:
            qi = _code_probability(_TERM_LOW[term], uncalled, unexplained)
            qj = _code_probability(_TERM_HIGH[term], uncalled, unexplained)
            p0 = (1.0 - qi) * (1.0 - qj)
            p2 = qi * qj
            p1 = 1.0 - (p0 + p2)
        else:
            qi = _code_probability(term - _SELF_TERM, uncalled, unexplained)
            p0 = 1.0 - qi
            p1 = 0.0
            p2 = qi
        likelihood = ((e[0] * p0 + e[2] * p2) + e[1] * p1) / total if total > 0.0 else 1.0 / 3.0
        if likelihood < tiny:
            likelihood = tiny
        out[term] = np.log(likelihood)


@kernel(
    overloads=tuple(
        (
            types.Array(types.int8, 2, "C", readonly=h_frozen),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=bounds_frozen),
            types.Array(types.int64, 1, "C", readonly=bounds_frozen),
        )
        for h_frozen in (False, True)
        for bounds_frozen in (False, True)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _emission_grid(h, gl, observed, cohort, starts, stops):
    """Per sample and bin, the summed log emission of every copy-state pair (sites added in
    ascending order); the per-site ALT frequency of an uncalled founder allele, (1 + called ALT) / (2 + called).
    ``gl`` are the component's mixed likelihoods (the run's outlier rate against the cohort law,
    science.shared.observation), so a copy-state pair's site term is log[(1 - eps) P + eps B] up to the cell's own
    constant (the row's sum). ``cohort`` float64[N, L, 2]: the cells' cohort homozygote shares (q0, q2), the law of
    the background state: one background copy is ALT with q2 + q1 / 2, two draw the genotype (q0, q1, q2)."""
    n, length, _ = gl.shape
    k = len(h)
    s = k + 1
    emission = np.zeros((n, len(starts), s, s))
    background = np.empty(length)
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
    width = 0
    for b in range(len(starts)):
        width = max(width, stops[b] - starts[b])
    pair_term = np.array(_CODE_PAIR_TERM, dtype=np.int8)
    tiny = TINY_LIKELIHOOD
    for sample in prange(n):
        terms = np.empty((width, _EMISSION_TERMS))
        active_sites = np.empty(width, dtype=np.int64)
        active_code = np.empty((k, width), dtype=np.int8)
        for b in range(len(starts)):
            start, stop = starts[b], stops[b]
            n_active = 0
            for site in range(start, stop):
                if not observed[sample, site] or not informative[site]:
                    continue
                _fill_site_terms(
                    gl[sample, site],
                    cohort[sample, site, 0],
                    cohort[sample, site, 1],
                    background[site],
                    tiny,
                    terms[n_active],
                )
                active_sites[n_active] = site
                n_active += 1
            if n_active == 0:
                continue
            for i in range(k):
                for m_idx in range(n_active):
                    active_code[i, m_idx] = code[i, active_sites[m_idx]]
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
    return emission, background


@kernel(
    overloads=tuple(
        (
            types.Array(types.int8, 2, "C", readonly=h_frozen),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=bounds_frozen),
            types.Array(types.int64, 1, "C", readonly=bounds_frozen),
        )
        for h_frozen in (False, True)
        for bounds_frozen in (False, True)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _emission_grid_with_code2(h, gl, observed, cohort, starts, stops):
    """Single-pass baseline emission grid plus exact code=2 (panel-mean uncalled) emissions.

    Returns:
      - em_full    float64[N, B, K+1, K+1]: exact summed log emissions of h + background (state K)
      - em_unc     float64[N, B, K+1]:      exact code=2 emission paired with state j in 0..K
      - em_self_c2 float64[N, B]:           exact code=2 self-homozygous emission (term 12)

    Using code=2 (panel mean) avoids any background-magnet bias when evaluating Delta_own of a
    founder row against masking it to uncalled (-1). O(N * L + N * B * (K+1)^2), one 4D allocation.
    """
    n, length, _ = gl.shape
    k = len(h)
    s = k + 1
    bins = len(starts)
    emission = np.zeros((n, bins, s, s))
    em_unc = np.zeros((n, bins, s))
    em_self_c2 = np.zeros((n, bins))
    background = np.empty(length)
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
    width = 0
    for b in range(bins):
        width = max(width, stops[b] - starts[b])
    pair_term = np.array(_CODE_PAIR_TERM, dtype=np.int8)
    tiny = TINY_LIKELIHOOD
    for sample in prange(n):
        terms = np.empty((width, _EMISSION_TERMS))
        active_sites = np.empty(width, dtype=np.int64)
        active_code = np.empty((k, width), dtype=np.int8)
        for b in range(bins):
            start, stop = starts[b], stops[b]
            self_val = 0.0
            n_active = 0
            for site in range(start, stop):
                if not observed[sample, site] or not informative[site]:
                    continue
                _fill_site_terms(
                    gl[sample, site],
                    cohort[sample, site, 0],
                    cohort[sample, site, 1],
                    background[site],
                    tiny,
                    terms[n_active],
                )
                self_val += terms[n_active, _SELF_UNCALLED_TERM]
                active_sites[n_active] = site
                n_active += 1
            if n_active == 0:
                continue
            em_self_c2[sample, b] = self_val
            for i in range(k):
                for m_idx in range(n_active):
                    active_code[i, m_idx] = code[i, active_sites[m_idx]]
            for j in range(k):
                uval = 0.0
                for m_idx in range(n_active):
                    uval += terms[m_idx, pair_term[8 + active_code[j, m_idx]]]
                em_unc[sample, b, j] = uval
            uval = 0.0
            bg_unc_term = pair_term[11]
            for m_idx in range(n_active):
                uval += terms[m_idx, bg_unc_term]
            em_unc[sample, b, k] = uval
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
    return emission, em_unc, em_self_c2


@kernel(
    overloads=tuple(
        (
            types.Array(types.int8, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=frozen),
            types.Array(types.int64, 1, "C", readonly=frozen),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
        )
        for frozen in (False, True)
    ),
    cache=True,
    parallel=True,
    nogil=True,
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
            length_b = stop - start
            n_active = 0
            for off in range(length_b):
                site = start + off
                if not observed[sample, site] or not informative[idx, off]:
                    continue
                _fill_site_terms(
                    gl[sample, site],
                    cohort[sample, site, 0],
                    cohort[sample, site, 1],
                    background[idx, off],
                    tiny,
                    terms[n_active],
                )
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
        (
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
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


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _redraw_forward(x, pi, r):
    s = len(pi)
    out = np.empty_like(x)
    row = x.sum(axis=1)
    col = x.sum(axis=0)
    total = x.sum()
    for i in range(s):
        for j in range(s):
            out[i, j] = (
                (1 - r) ** 2 * x[i, j] + r * (1 - r) * (row[i] * pi[j] + pi[i] * col[j]) + r * r * pi[i] * pi[j] * total
            )
    return out


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _redraw_backward(x, pi, r):
    s = len(pi)
    out = np.empty_like(x)
    row = x @ pi
    col = pi @ x
    total = pi @ row
    for i in range(s):
        for j in range(s):
            out[i, j] = (1 - r) ** 2 * x[i, j] + r * (1 - r) * (row[i] + col[j]) + r * r * total
    return out


@kernel(
    overloads=((types.float64, types.float64, types.float64, types.float64),),
    cache=True,
    inline="always",
    nogil=True,
)
def _lse4_sym(t0, t1, t2, t3):
    """Exact 4-term logsumexp, commutative in (t1, t2) for bit-exact (i, j) symmetry."""
    m = t0
    if t1 > m:
        m = t1
    if t2 > m:
        m = t2
    if t3 > m:
        m = t3
    if m == -np.inf:
        return -np.inf
    return m + math.log((math.exp(t0 - m) + math.exp(t3 - m)) + (math.exp(t1 - m) + math.exp(t2 - m)))


@kernel(
    overloads=((types.Array(types.float64, 2, "C", readonly=False),),),
    cache=True,
    nogil=True,
)
def _lse_2d(a):
    """Exact 2D logsumexp returning -inf when every entry is -inf."""
    rows, cols = a.shape
    m = -np.inf
    for i in range(rows):
        for j in range(cols):
            v = a[i, j]
            if v > m:
                m = v
    if m == -np.inf:
        return -np.inf
    total = 0.0
    for i in range(rows):
        for j in range(cols):
            total += math.exp(a[i, j] - m)
    return m + math.log(total)


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _redraw_forward_log(log_x, log_pi, u):
    """Exact log-space forward redraw transition for scaled genetic distance ``u = rate * dm``."""
    s = len(log_pi)
    if u <= 0.0:
        return log_x.copy()
    r = -math.expm1(-u)
    if r <= 0.0:
        return log_x.copy()
    log_stay = -u
    log_r = math.log(r)
    two_log_stay = 2.0 * log_stay
    log_r_stay = log_r + log_stay
    two_log_r = 2.0 * log_r

    log_row = np.empty(s, dtype=np.float64)
    log_col = np.empty(s, dtype=np.float64)
    for i in range(s):
        m = -np.inf
        for j in range(s):
            v = log_x[i, j]
            if v > m:
                m = v
        if m == -np.inf:
            log_row[i] = -np.inf
        else:
            acc = 0.0
            for j in range(s):
                acc += math.exp(log_x[i, j] - m)
            log_row[i] = m + math.log(acc)
    for j in range(s):
        m = -np.inf
        for i in range(s):
            v = log_x[i, j]
            if v > m:
                m = v
        if m == -np.inf:
            log_col[j] = -np.inf
        else:
            acc = 0.0
            for i in range(s):
                acc += math.exp(log_x[i, j] - m)
            log_col[j] = m + math.log(acc)
    m_tot = -np.inf
    for i in range(s):
        if log_row[i] > m_tot:
            m_tot = log_row[i]
    if m_tot == -np.inf:
        log_tot = -np.inf
    else:
        acc = 0.0
        for i in range(s):
            acc += math.exp(log_row[i] - m_tot)
        log_tot = m_tot + math.log(acc)

    out = np.empty_like(log_x)
    for i in range(s):
        for j in range(s):
            t0 = two_log_stay + log_x[i, j]
            t1 = (log_r_stay + log_row[i]) + log_pi[j]
            t2 = (log_r_stay + log_col[j]) + log_pi[i]
            t3 = (two_log_r + log_tot) + (log_pi[i] + log_pi[j])
            out[i, j] = _lse4_sym(t0, t1, t2, t3)
    return out


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _redraw_backward_log(log_y, log_pi, u):
    """Exact log-space backward redraw transition for scaled genetic distance ``u = rate * dm``."""
    s = len(log_pi)
    if u <= 0.0:
        return log_y.copy()
    r = -math.expm1(-u)
    if r <= 0.0:
        return log_y.copy()
    log_stay = -u
    log_r = math.log(r)
    two_log_stay = 2.0 * log_stay
    log_r_stay = log_r + log_stay
    two_log_r = 2.0 * log_r

    log_row = np.empty(s, dtype=np.float64)
    log_col = np.empty(s, dtype=np.float64)
    for i in range(s):
        m = -np.inf
        for k in range(s):
            v = log_y[i, k] + log_pi[k]
            if v > m:
                m = v
        if m == -np.inf:
            log_row[i] = -np.inf
        else:
            acc = 0.0
            for k in range(s):
                acc += math.exp((log_y[i, k] + log_pi[k]) - m)
            log_row[i] = m + math.log(acc)
    for j in range(s):
        m = -np.inf
        for k in range(s):
            v = log_y[k, j] + log_pi[k]
            if v > m:
                m = v
        if m == -np.inf:
            log_col[j] = -np.inf
        else:
            acc = 0.0
            for k in range(s):
                acc += math.exp((log_y[k, j] + log_pi[k]) - m)
            log_col[j] = m + math.log(acc)
    m_tot = -np.inf
    for i in range(s):
        v = log_pi[i] + log_row[i]
        if v > m_tot:
            m_tot = v
    if m_tot == -np.inf:
        log_tot = -np.inf
    else:
        acc = 0.0
        for i in range(s):
            acc += math.exp((log_pi[i] + log_row[i]) - m_tot)
        log_tot = m_tot + math.log(acc)

    out = np.empty_like(log_y)
    for i in range(s):
        for j in range(s):
            t0 = two_log_stay + log_y[i, j]
            t1 = log_r_stay + log_row[i]
            t2 = log_r_stay + log_col[j]
            t3 = two_log_r + log_tot
            out[i, j] = _lse4_sym(t0, t1, t2, t3)
    return out


@kernel(
    overloads=tuple(
        (
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=frozen),
            types.float64,
            types.float64,
            types.float64,
            types.int64,
        )
        for frozen in (False, True)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _carrier_weights_lanes(weights, intervals_morgans, rate, background_mass, count_band, lanes):
    """Per sample and bin, the normalised cavity weights (bin emission excluded) of the ordered
    state pairs (forward-backward over bins, each step normalised), written over ``weights``,
    which holds the summed log emissions on entry (a sample's raw log emissions remain untouched
    during the linear pass so any forward or backward underflow falls back cleanly to exact
    log-space without extra workspace memory). Returns per sample and bin the MAP number of
    background copies (0, 1, 2): the smallest count among state pairs whose posterior weight is
    within ``count_band`` times the largest weight (the conservative side)."""
    n, bins, s, _ = weights.shape
    if s <= 0:
        return np.zeros((n, bins), dtype=np.int8)
    slots = np.empty((n, bins), dtype=np.int8)
    if s == 1:
        pi = np.ones(1, dtype=np.float64)
    else:
        pi = np.full(s, (1.0 - background_mass) / (s - 1))
        pi[-1] = background_mass
    min_pos_pi = 1.0
    has_pos_pi = False
    for i in range(s):
        if pi[i] > 0.0:
            if not has_pos_pi or pi[i] < min_pos_pi:
                min_pos_pi = pi[i]
                has_pos_pi = True
    if not has_pos_pi:
        min_pos_pi = 0.0
    has_tiny_edge = (not has_pos_pi) or (min_pos_pi < _MIN_EDGE_FLOOR)
    if not has_tiny_edge:
        for b in range(1, bins):
            u = rate * intervals_morgans[b - 1]
            if not (u > 0.0 and -math.expm1(-u) * min_pos_pi >= _MIN_EDGE_FLOOR):
                has_tiny_edge = True
                break
    active = min(n, max(1, lanes))
    for lane in prange(active):
        predicted = np.empty((bins, s, s))
        e_b = np.empty((s, s))
        for sample in range(lane, n, active):
            ok = not has_tiny_edge
            if ok:
                x = np.outer(pi, pi)
                for b in range(bins):
                    if b:
                        x = _redraw_forward(x, pi, -np.expm1(-(rate * intervals_morgans[b - 1])))
                    predicted[b] = x
                    m_e = -np.inf
                    for i in range(s):
                        if pi[i] > 0.0:
                            for j in range(s):
                                if pi[j] > 0.0:
                                    v = weights[sample, b, i, j]
                                    if math.isnan(v) or v == np.inf:
                                        ok = False
                                        break
                                    if v > m_e:
                                        m_e = v
                        if not ok:
                            break
                    if not ok or not math.isfinite(m_e):
                        ok = False
                        break
                    for i in range(s):
                        for j in range(s):
                            if pi[i] > 0.0 and pi[j] > 0.0:
                                v = weights[sample, b, i, j]
                                e_b[i, j] = 0.0 if v == -np.inf else math.exp(v - m_e)
                            else:
                                e_b[i, j] = 0.0
                    x = x * e_b
                    total = x.sum()
                    if not (total > _MIN_NORMAL and math.isfinite(total)):
                        ok = False
                        break
                    x = x / total
            if ok:
                beta = np.ones((s, s))
                for b in range(bins - 1, -1, -1):
                    m_e = -np.inf
                    for i in range(s):
                        if pi[i] > 0.0:
                            for j in range(s):
                                if pi[j] > 0.0:
                                    v = weights[sample, b, i, j]
                                    if math.isnan(v) or v == np.inf:
                                        ok = False
                                        break
                                    if v > m_e:
                                        m_e = v
                        if not ok:
                            break
                    if not ok or not math.isfinite(m_e):
                        ok = False
                        break
                    for i in range(s):
                        for j in range(s):
                            if pi[i] > 0.0 and pi[j] > 0.0:
                                v = weights[sample, b, i, j]
                                e_b[i, j] = 0.0 if v == -np.inf else math.exp(v - m_e)
                            else:
                                e_b[i, j] = 0.0
                    w = predicted[b] * beta
                    total = w.sum()
                    if not (total > _MIN_NORMAL and math.isfinite(total)):
                        ok = False
                        break
                    w = w / total
                    predicted[b] = w
                    post = w * e_b
                    total = post.sum()
                    if not (total > _MIN_NORMAL and math.isfinite(total)):
                        ok = False
                        break
                    post = post / total
                    best = post[0, 0]
                    for i in range(s):
                        for j in range(s):
                            if post[i, j] > best:
                                best = post[i, j]
                    floor = best - count_band * best
                    count = 2
                    for i in range(s):
                        for j in range(s):
                            if post[i, j] >= floor:
                                value = (1 if i == s - 1 else 0) + (1 if j == s - 1 else 0)
                                if value < count:
                                    count = value
                    slots[sample, b] = count
                    if b:
                        beta = _redraw_backward(beta * e_b, pi, -np.expm1(-(rate * intervals_morgans[b - 1])))
                        total = beta.sum()
                        if not (total > _MIN_NORMAL and math.isfinite(total)):
                            ok = False
                            break
                        beta = beta / total
            if ok:
                weights[sample] = predicted
            else:
                log_pi = np.empty(s, dtype=np.float64)
                for i in range(s):
                    log_pi[i] = math.log(pi[i]) if pi[i] > 0.0 else -np.inf
                log_x = np.empty((s, s), dtype=np.float64)
                for i in range(s):
                    for j in range(s):
                        log_x[i, j] = log_pi[i] + log_pi[j]
                log_e = np.empty((s, s), dtype=np.float64)
                for b in range(bins):
                    if b:
                        log_x = _redraw_forward_log(log_x, log_pi, rate * intervals_morgans[b - 1])
                    predicted[b] = log_x
                    m_e = -np.inf
                    for i in range(s):
                        if pi[i] > 0.0:
                            for j in range(s):
                                if pi[j] > 0.0:
                                    v = weights[sample, b, i, j]
                                    if v > m_e:
                                        m_e = v
                    if math.isfinite(m_e):
                        for i in range(s):
                            for j in range(s):
                                if pi[i] > 0.0 and pi[j] > 0.0:
                                    log_e[i, j] = weights[sample, b, i, j] - m_e
                                else:
                                    log_e[i, j] = -np.inf
                    else:
                        for i in range(s):
                            for j in range(s):
                                log_e[i, j] = 0.0 if (pi[i] > 0.0 and pi[j] > 0.0) else -np.inf
                    for i in range(s):
                        for j in range(s):
                            log_x[i, j] = log_x[i, j] + log_e[i, j]
                    lse_x = _lse_2d(log_x)
                    if math.isfinite(lse_x):
                        for i in range(s):
                            for j in range(s):
                                log_x[i, j] -= lse_x
                    else:
                        for i in range(s):
                            for j in range(s):
                                log_x[i, j] = log_pi[i] + log_pi[j]
                log_beta = np.zeros((s, s), dtype=np.float64)
                log_w = np.empty((s, s), dtype=np.float64)
                log_post = np.empty((s, s), dtype=np.float64)
                for b in range(bins - 1, -1, -1):
                    m_e = -np.inf
                    for i in range(s):
                        if pi[i] > 0.0:
                            for j in range(s):
                                if pi[j] > 0.0:
                                    v = weights[sample, b, i, j]
                                    if v > m_e:
                                        m_e = v
                    if math.isfinite(m_e):
                        for i in range(s):
                            for j in range(s):
                                if pi[i] > 0.0 and pi[j] > 0.0:
                                    log_e[i, j] = weights[sample, b, i, j] - m_e
                                else:
                                    log_e[i, j] = -np.inf
                    else:
                        for i in range(s):
                            for j in range(s):
                                log_e[i, j] = 0.0 if (pi[i] > 0.0 and pi[j] > 0.0) else -np.inf
                    for i in range(s):
                        for j in range(s):
                            log_w[i, j] = predicted[b, i, j] + log_beta[i, j]
                    lse_w = _lse_2d(log_w)
                    if math.isfinite(lse_w):
                        for i in range(s):
                            for j in range(s):
                                weights[sample, b, i, j] = math.exp(log_w[i, j] - lse_w)
                    else:
                        for i in range(s):
                            for j in range(s):
                                weights[sample, b, i, j] = pi[i] * pi[j]
                    for i in range(s):
                        for j in range(s):
                            log_post[i, j] = log_w[i, j] + log_e[i, j]
                    lse_post = _lse_2d(log_post)
                    if math.isfinite(lse_post):
                        best = -1.0
                        for i in range(s):
                            for j in range(s):
                                v = math.exp(log_post[i, j] - lse_post)
                                e_b[i, j] = v
                                if v > best:
                                    best = v
                        floor = best - count_band * best
                        count = 2
                        for i in range(s):
                            for j in range(s):
                                if e_b[i, j] >= floor:
                                    value = (1 if i == s - 1 else 0) + (1 if j == s - 1 else 0)
                                    if value < count:
                                        count = value
                        slots[sample, b] = count
                    else:
                        slots[sample, b] = 0
                    if b:
                        for i in range(s):
                            for j in range(s):
                                log_post[i, j] = log_beta[i, j] + log_e[i, j]
                        log_beta = _redraw_backward_log(log_post, log_pi, rate * intervals_morgans[b - 1])
                        lse_b = _lse_2d(log_beta)
                        if math.isfinite(lse_b):
                            for i in range(s):
                                for j in range(s):
                                    log_beta[i, j] -= lse_b
                        else:
                            for i in range(s):
                                for j in range(s):
                                    log_beta[i, j] = 0.0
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
    """float64[bins]: per-bin within-block recombination probability from the HMM genetic map.

    When ``spans_morgans`` (float64[bins], each bin's own Morgan span ``M[stop - 1] - M[start]``) is
    provided, maps each bin's own span directly through ``1 - exp(-rate * span_b)`` so flanking genetic
    gaps never distort ``rho_b``. Otherwise falls back to the mean of flanking center-to-center intervals
    (or sole adjacent interval at chromosome ends) for callers without site-level Morgan coordinates.
    Bounded between ``_MIN_BLOCK_RECOMB`` (log-floor at zero span) and ``_MAX_BLOCK_RECOMB`` (Haldane 1/2).
    """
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
            span[0] = iv[0]
            span[-1] = iv[-1]
            if count > 2:
                span[1:-1] = 0.5 * (iv[:-1] + iv[1:])
    r = max(0.0, float(rate))
    rho = -np.expm1(-(r * span))
    return np.ascontiguousarray(np.clip(rho, _MIN_BLOCK_RECOMB, _MAX_BLOCK_RECOMB), dtype=np.float64)


@kernel(
    overloads=((types.float64, types.float64, types.float64),),
    cache=True,
    inline="always",
    nogil=True,
)
def _mix_log_bf(delta, log_stay, log_switch):
    """Exact log((1 - rho) * exp(delta) + rho) without overflow/underflow; 0 at delta == 0."""
    a = delta + log_stay
    m = a if a >= log_switch else log_switch
    diff = a - log_switch
    if diff < 0.0:
        diff = -diff
    return m + np.log1p(np.exp(-diff))


@kernel(
    overloads=(
        (
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _cavity_block_stats(cavity, em_full, em_unc, em_self_c2, block_recomb):
    """Stream per-(founder, bin) expected carrier mass, raw delta_own, and recombinant-aware delta_mix.

    For each founder r in 0..K-1 and bin b in 0..B-1 with within-block recombination probability rho_b:
      - car_mass[r, b]  = sum_n [ cav[n, b, r, r] + sum_{j != r} (cav[n, b, r, j] + cav[n, b, j, r]) ]
      - delta_own[r, b] = sum_n [ cav[n, b, r, r] * d_rr + sum_{j != r} (cav[n, b, r, j] + cav[n, b, j, r]) * d_rj ]
      - delta_mix[r, b] = sum_n [ cav[n, b, r, r] * g(d_rr; rho_b)
                                + sum_{j != r} (cav[n, b, r, j] + cav[n, b, j, r]) * g(d_rj; rho_b) ]
    where g(d; rho) = log((1 - rho) * exp(d) + rho) bounds a within-block recombinant carrier's negative
    contribution at log(rho_b) so wide blocks with intact matching carriers never falsely unmask.
    Samples accumulate in ascending order per bin, so results are thread-count invariant.
    """
    n, bins, s, _ = cavity.shape
    k = s - 1
    car_mass = np.zeros((k, bins))
    delta_own = np.zeros((k, bins))
    delta_mix = np.zeros((k, bins))
    for b in prange(bins):
        rho = block_recomb[b]
        log_stay = np.log1p(-rho)
        log_switch = np.log(rho)
        for r in range(k):
            mass = 0.0
            delta = 0.0
            mix = 0.0
            for sample in range(n):
                w_rr = cavity[sample, b, r, r]
                if w_rr > 0.0:
                    d_rr = em_full[sample, b, r, r] - em_self_c2[sample, b]
                    mass += w_rr
                    delta += w_rr * d_rr
                    mix += w_rr * _mix_log_bf(d_rr, log_stay, log_switch)
                for j in range(s):
                    if j == r:
                        continue
                    w_rj = cavity[sample, b, r, j] + cavity[sample, b, j, r]
                    if w_rj > 0.0:
                        d_rj = em_full[sample, b, r, j] - em_unc[sample, b, j]
                        mass += w_rj
                        delta += w_rj * d_rj
                        mix += w_rj * _mix_log_bf(d_rj, log_stay, log_switch)
            car_mass[r, b] = mass
            delta_own[r, b] = delta
            delta_mix[r, b] = mix
    return car_mass, delta_own, delta_mix


@kernel(
    overloads=(
        (
            types.int64,
            types.int64,
            types.int64,
            types.int64,
            types.int64,
            types.int64,
            types.int64,
            types.boolean,
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _accum_block_rescue(
    sample,
    off,
    a_idx,
    s0,
    s1,
    k,
    s,
    ok_linear,
    pred_s0,
    beta_s1,
    pi_outer,
    log_pi,
    cls_offsets,
    mem_offsets,
    cls_members,
    em_full,
    em_unc,
    em_self_c2,
    log_stay,
    log_switch,
    l_mat,
    r_mat,
    c_mat,
    l_buf,
    r_buf,
    c_buf,
    do_buf,
    dm_buf,
):
    """Evaluate strictly-left L, strictly-right R, and strictly-outside whole-block cavity C
    symmetrized excess carrier masses plus whole-block delta_own and delta_mix for one sample
    and active block b = [s0, s1) in exact O(K * S) = O((K + 1)^2) via per-class top-1/top-2
    column and diagonal scans. Returns False if linear normalization underflows so the caller
    can retry the sample in exact log-space."""
    if ok_linear:
        tot_l = 0.0
        tot_r = 0.0
        tot_c = 0.0
        for i in range(s):
            for j in range(s):
                lv = pred_s0[i, j]
                rv = beta_s1[i, j] * pi_outer[i, j]
                cv = pred_s0[i, j] * beta_s1[i, j]
                l_mat[i, j] = lv
                r_mat[i, j] = rv
                c_mat[i, j] = cv
                tot_l += lv
                tot_r += rv
                tot_c += cv
        if not (
            tot_l > _MIN_NORMAL
            and math.isfinite(tot_l)
            and tot_r > _MIN_NORMAL
            and math.isfinite(tot_r)
            and tot_c > _MIN_NORMAL
            and math.isfinite(tot_c)
        ):
            return False
        inv_l = 1.0 / tot_l
        inv_r = 1.0 / tot_r
        inv_c = 1.0 / tot_c
        for i in range(s):
            for j in range(s):
                l_mat[i, j] *= inv_l
                r_mat[i, j] *= inv_r
                c_mat[i, j] *= inv_c
    else:
        for i in range(s):
            for j in range(s):
                l_mat[i, j] = pred_s0[i, j]
                r_mat[i, j] = beta_s1[i, j] + (log_pi[i] + log_pi[j])
                c_mat[i, j] = pred_s0[i, j] + beta_s1[i, j]
        lse_l = _lse_2d(l_mat)
        lse_r = _lse_2d(r_mat)
        lse_c = _lse_2d(c_mat)
        for i in range(s):
            for j in range(s):
                l_mat[i, j] = math.exp(l_mat[i, j] - lse_l) if math.isfinite(lse_l) else pi_outer[i, j]
                r_mat[i, j] = math.exp(r_mat[i, j] - lse_r) if math.isfinite(lse_r) else pi_outer[i, j]
                c_mat[i, j] = math.exp(c_mat[i, j] - lse_c) if math.isfinite(lse_c) else pi_outer[i, j]

    # Symmetrize into per-ordered-pair density m(i, j) = 0.5 * (M[i, j] + M[j, i]) in place.
    for i in range(s):
        for j in range(i + 1, s):
            ml = 0.5 * (l_mat[i, j] + l_mat[j, i])
            l_mat[i, j] = ml
            l_mat[j, i] = ml
            mr = 0.5 * (r_mat[i, j] + r_mat[j, i])
            r_mat[i, j] = mr
            r_mat[j, i] = mr
            mc = 0.5 * (c_mat[i, j] + c_mat[j, i])
            c_mat[i, j] = mc
            c_mat[j, i] = mc

    for r in range(k):
        l_buf[off, r, a_idx] = 0.0
        r_buf[off, r, a_idx] = 0.0
        c_buf[off, r, a_idx] = 0.0
        do_buf[off, r, a_idx] = 0.0
        dm_buf[off, r, a_idx] = 0.0

    c_start = cls_offsets[a_idx]
    c_stop = cls_offsets[a_idx + 1]
    for cls_i in range(c_start, c_stop):
        m0 = mem_offsets[cls_i]
        m1 = mem_offsets[cls_i + 1]

        # Top-1 / top-2 diagonal scan over class members (exact, tie-safe, permutation-invariant).
        dl1 = -1.0
        dl2 = -1.0
        dl_arg = -1
        dr1 = -1.0
        dr2 = -1.0
        dr_arg = -1
        dc1 = -1.0
        dc2 = -1.0
        dc_arg = -1
        for idx_m in range(m0, m1):
            t = cls_members[idx_m]
            vl = l_mat[t, t]
            if vl > dl1:
                dl2 = dl1
                dl1 = vl
                dl_arg = t
            elif vl > dl2:
                dl2 = vl
            vr = r_mat[t, t]
            if vr > dr1:
                dr2 = dr1
                dr1 = vr
                dr_arg = t
            elif vr > dr2:
                dr2 = vr
            vc = c_mat[t, t]
            if vc > dc1:
                dc2 = dc1
                dc1 = vc
                dc_arg = t
            elif vc > dc2:
                dc2 = vc

        # Per-partner column j top-1 / top-2 scan: O(|C| * S) per class -> O(K * S) total across classes.
        for j in range(s):
            cl1 = -1.0
            cl2 = -1.0
            cl_arg = -1
            cr1 = -1.0
            cr2 = -1.0
            cr_arg = -1
            cc1 = -1.0
            cc2 = -1.0
            cc_arg = -1
            for idx_m in range(m0, m1):
                t = cls_members[idx_m]
                vl = l_mat[t, j]
                if vl > cl1:
                    cl2 = cl1
                    cl1 = vl
                    cl_arg = t
                elif vl > cl2:
                    cl2 = vl
                vr = r_mat[t, j]
                if vr > cr1:
                    cr2 = cr1
                    cr1 = vr
                    cr_arg = t
                elif vr > cr2:
                    cr2 = vr
                vc = c_mat[t, j]
                if vc > cc1:
                    cc2 = cc1
                    cc1 = vc
                    cc_arg = t
                elif vc > cc2:
                    cc2 = vc

            for idx_m in range(m0, m1):
                r = cls_members[idx_m]
                other_l = cl2 if r == cl_arg else cl1
                other_r = cr2 if r == cr_arg else cr1
                other_c = cc2 if r == cc_arg else cc1
                if j == r:
                    # Diagonal term (multiplicity 1): exact identity
                    # max_{t != r} max(m(t, t), m(t, r)) == max(max_{t != r} m(t, t), max_{t != r} m(t, r)).
                    od_l = dl2 if r == dl_arg else dl1
                    if od_l > other_l:
                        other_l = od_l
                    od_r = dr2 if r == dr_arg else dr1
                    if od_r > other_r:
                        other_r = od_r
                    od_c = dc2 if r == dc_arg else dc1
                    if od_c > other_c:
                        other_c = od_c
                    wl = l_mat[r, r]
                    if wl > other_l:
                        l_buf[off, r, a_idx] += wl - other_l
                    wr = r_mat[r, r]
                    if wr > other_r:
                        r_buf[off, r, a_idx] += wr - other_r
                    wc = c_mat[r, r]
                    if wc > other_c:
                        c_buf[off, r, a_idx] += wc - other_c
                else:
                    # Off-diagonal terms j != r (multiplicity 2): when j == t in C_b(r)\{r}, m(t, t) = M[t, t]
                    # gives exact zero false credit on any exchangeable homozygote (t, t) while giving full
                    # credit to diploid (r, t).
                    wl = l_mat[r, j]
                    if wl > other_l:
                        l_buf[off, r, a_idx] += 2.0 * (wl - other_l)
                    wr = r_mat[r, j]
                    if wr > other_r:
                        r_buf[off, r, a_idx] += 2.0 * (wr - other_r)
                    wc = c_mat[r, j]
                    if wc > other_c:
                        c_buf[off, r, a_idx] += 2.0 * (wc - other_c)

        # Whole-block cavity delta_own and delta_mix strictly from outside-block C across u in [s0, s1).
        # On subdivided wide blocks (s1 - s0 > 1), summing per-sub-bin _mix_log_bf under whole-block c_mat
        # is intentionally conservative against within-block recombinant leakage (validated on h_sparse_lowdepth).
        for idx_m in range(m0, m1):
            r = cls_members[idx_m]
            do_b = 0.0
            dm_b = 0.0
            w_rr = c_mat[r, r]
            if w_rr > 0.0:
                for u in range(s0, s1):
                    d_rr = em_full[sample, u, r, r] - em_self_c2[sample, u]
                    do_b += w_rr * d_rr
                    dm_b += w_rr * _mix_log_bf(d_rr, log_stay[u], log_switch[u])
            for j in range(s):
                if j == r:
                    continue
                w_rj = 2.0 * c_mat[r, j]
                if w_rj > 0.0:
                    for u in range(s0, s1):
                        d_rj = em_full[sample, u, r, j] - em_unc[sample, u, j]
                        do_b += w_rj * d_rj
                        dm_b += w_rj * _mix_log_bf(d_rj, log_stay[u], log_switch[u])
            do_buf[off, r, a_idx] = do_b
            dm_buf[off, r, a_idx] = dm_b
    return True


@kernel(
    overloads=tuple(
        (
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=frozen),
            types.float64,
            types.float64,
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.int64, 2, "C", readonly=False),
            types.int64,
        )
        for frozen in (False, True)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _cavity_block_rescue_lanes(
    log_em,
    em_full,
    em_unc,
    em_self_c2,
    sub_recomb,
    intervals_morgans,
    rate,
    background_mass,
    blk_sub_starts,
    blk_sub_stops,
    active_blocks,
    class_id,
    lanes,
):
    """Streaming forward-backward pass over B_sub sub-bins reading ``log_em`` (reusing ``cav`` or
    ``em_full`` without allocating a third 4D tensor) to compute per-(founder, block) strictly-left,
    strictly-right, and strictly-outside whole-block cavity symmetrized excess carrier masses and
    whole-block ``delta_own`` / ``delta_mix`` on ``active_blocks`` in exact O(N * B_sub * (K + 1)^2).

    Stores forward ``predicted`` only at active block starts (``(lane_cap, n_active, S, S)``), keeps
    combined forward + reduction buffers bounded inside ``cavity_workspace_bytes``, matches
    ``_carrier_weights_lanes`` linear + exact log-space fallback, and reduces samples in strictly
    ascending sample order for exact lane-count invariance.
    """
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

    n_active = 0
    n_classes = 0
    n_members = 0
    cls_offsets[0] = 0
    mem_offsets[0] = 0
    for b in range(n_blk):
        if not active_blocks[b]:
            continue
        s0 = blk_sub_starts[b]
        s1 = blk_sub_stops[b]
        if s0 < 0 or s1 <= s0 or s1 > n_sub:
            continue
        for r in range(k):
            seen_row[r] = False
        blk_classes_start = n_classes
        for r in range(k):
            if seen_row[r]:
                continue
            cid = class_id[r, b]
            if cid < 0:
                continue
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

    pi = np.full(s, (1.0 - background_mass) / (s - 1), dtype=np.float64)
    pi[-1] = background_mass
    pi_outer = np.outer(pi, pi)
    log_pi = np.empty(s, dtype=np.float64)
    min_pos_pi = 1.0
    has_pos_pi = False
    for i in range(s):
        if pi[i] > 0.0:
            log_pi[i] = math.log(pi[i])
            if not has_pos_pi or pi[i] < min_pos_pi:
                min_pos_pi = pi[i]
                has_pos_pi = True
        else:
            log_pi[i] = -np.inf
    if not has_pos_pi:
        min_pos_pi = 0.0
    has_tiny_edge = (not has_pos_pi) or (min_pos_pi < _MIN_EDGE_FLOOR)
    if not has_tiny_edge:
        for u in range(1, n_sub):
            du = rate * intervals_morgans[u - 1]
            if not (du > 0.0 and -math.expm1(-du) * min_pos_pi >= _MIN_EDGE_FLOOR):
                has_tiny_edge = True
                break

    log_stay = np.empty(n_sub, dtype=np.float64)
    log_switch = np.empty(n_sub, dtype=np.float64)
    for u in range(n_sub):
        rho = sub_recomb[u]
        log_stay[u] = math.log1p(-rho)
        log_switch[u] = math.log(rho)

    active = min(n, max(1, lanes))
    per_lane_pred = 8 * n_active * s * s
    per_sample_buf = 5 * 8 * k * n_active
    # Keep predicted_all + l_buf..dm_buf within cavity_workspace_bytes's scratch budget
    # (8 * active * n_sub * s^2) even at worst-case n_active == n_sub and high lane counts.
    # The lane_cap = chunk = 1 floor exceeds scratch_budget only at active == 1 and
    # (active == 2, k == 2), where the small excess is absorbed by the outputs term in
    # cavity_workspace_bytes for >= 5 sites per sub-bin.
    if active == 1:
        lane_cap = 1
        chunk = 1
    else:
        scratch_budget = 8 * active * n_sub * s * s
        per_lane_total = per_lane_pred + per_sample_buf
        lane_cap = scratch_budget // per_lane_total if per_lane_total > 0 else active
        if lane_cap < 1:
            lane_cap = 1
        elif lane_cap > active:
            lane_cap = active
        rem_budget = scratch_budget - lane_cap * per_lane_pred
        buf_cap = 8 << 20
        if rem_budget < buf_cap:
            buf_cap = rem_budget
        if per_sample_buf <= 0:
            target_chunk = n
        elif buf_cap <= 0:
            target_chunk = 1
        else:
            target_chunk = buf_cap // per_sample_buf
        if target_chunk > 64:
            target_chunk = 64
        chunk = lane_cap if target_chunk < lane_cap else target_chunk
        if chunk > n:
            chunk = n

    predicted_all = np.empty((lane_cap, n_active, s, s), dtype=np.float64)
    l_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    r_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    c_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    do_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    dm_buf = np.empty((chunk, k, n_active), dtype=np.float64)

    for base in range(0, n, chunk):
        stop = base + chunk
        if stop > n:
            stop = n
        count = stop - base
        lane_count = count if count < lane_cap else lane_cap
        for lane in prange(lane_count):
            predicted = predicted_all[lane]
            e_b = np.empty((s, s), dtype=np.float64)
            l_mat = np.empty((s, s), dtype=np.float64)
            r_mat = np.empty((s, s), dtype=np.float64)
            c_mat = np.empty((s, s), dtype=np.float64)
            log_e = np.empty((s, s), dtype=np.float64)
            log_post = np.empty((s, s), dtype=np.float64)
            for off in range(lane, count, lane_count):
                sample = base + off
                ok = not has_tiny_edge
                if ok:
                    x = pi_outer.copy()
                    for u in range(n_sub):
                        if u:
                            x = _redraw_forward(x, pi, -math.expm1(-(rate * intervals_morgans[u - 1])))
                        a_start = start_sub_to_active[u]
                        if a_start >= 0:
                            predicted[a_start] = x
                        m_e = -np.inf
                        for i in range(s):
                            if pi[i] > 0.0:
                                for j in range(s):
                                    if pi[j] > 0.0:
                                        v = log_em[sample, u, i, j]
                                        if math.isnan(v) or v == np.inf:
                                            ok = False
                                            break
                                        if v > m_e:
                                            m_e = v
                            if not ok:
                                break
                        if not ok or not math.isfinite(m_e):
                            ok = False
                            break
                        for i in range(s):
                            for j in range(s):
                                if pi[i] > 0.0 and pi[j] > 0.0:
                                    v = log_em[sample, u, i, j]
                                    e_b[i, j] = 0.0 if v == -np.inf else math.exp(v - m_e)
                                else:
                                    e_b[i, j] = 0.0
                        x = x * e_b
                        tot = x.sum()
                        if not (tot > _MIN_NORMAL and math.isfinite(tot)):
                            ok = False
                            break
                        x = x / tot
                if ok:
                    beta = np.ones((s, s), dtype=np.float64)
                    for u in range(n_sub - 1, -1, -1):
                        a_hit = end_sub_to_active[u]
                        if a_hit >= 0:
                            b_hit = active_idx[a_hit]
                            s0 = blk_sub_starts[b_hit]
                            s1 = blk_sub_stops[b_hit]
                            if not _accum_block_rescue(
                                sample,
                                off,
                                a_hit,
                                s0,
                                s1,
                                k,
                                s,
                                ok,
                                predicted[a_hit],
                                beta,
                                pi_outer,
                                log_pi,
                                cls_offsets,
                                mem_offsets,
                                cls_members,
                                em_full,
                                em_unc,
                                em_self_c2,
                                log_stay,
                                log_switch,
                                l_mat,
                                r_mat,
                                c_mat,
                                l_buf,
                                r_buf,
                                c_buf,
                                do_buf,
                                dm_buf,
                            ):
                                ok = False
                                break
                        if u:
                            m_e = -np.inf
                            for i in range(s):
                                if pi[i] > 0.0:
                                    for j in range(s):
                                        if pi[j] > 0.0:
                                            v = log_em[sample, u, i, j]
                                            if math.isnan(v) or v == np.inf:
                                                ok = False
                                                break
                                            if v > m_e:
                                                m_e = v
                                if not ok:
                                    break
                            if not ok or not math.isfinite(m_e):
                                ok = False
                                break
                            for i in range(s):
                                for j in range(s):
                                    if pi[i] > 0.0 and pi[j] > 0.0:
                                        v = log_em[sample, u, i, j]
                                        e_b[i, j] = 0.0 if v == -np.inf else math.exp(v - m_e)
                                    else:
                                        e_b[i, j] = 0.0
                            beta = _redraw_backward(beta * e_b, pi, -math.expm1(-(rate * intervals_morgans[u - 1])))
                            tot = beta.sum()
                            if not (tot > _MIN_NORMAL and math.isfinite(tot)):
                                ok = False
                                break
                            beta = beta / tot
                if not ok:
                    log_x = np.empty((s, s), dtype=np.float64)
                    for i in range(s):
                        for j in range(s):
                            log_x[i, j] = log_pi[i] + log_pi[j]
                    for u in range(n_sub):
                        if u:
                            log_x = _redraw_forward_log(log_x, log_pi, rate * intervals_morgans[u - 1])
                        a_start = start_sub_to_active[u]
                        if a_start >= 0:
                            predicted[a_start] = log_x
                        m_e = -np.inf
                        for i in range(s):
                            if pi[i] > 0.0:
                                for j in range(s):
                                    if pi[j] > 0.0:
                                        v = log_em[sample, u, i, j]
                                        if v > m_e:
                                            m_e = v
                        if math.isfinite(m_e):
                            for i in range(s):
                                for j in range(s):
                                    if pi[i] > 0.0 and pi[j] > 0.0:
                                        log_e[i, j] = log_em[sample, u, i, j] - m_e
                                    else:
                                        log_e[i, j] = -np.inf
                        else:
                            for i in range(s):
                                for j in range(s):
                                    log_e[i, j] = 0.0 if (pi[i] > 0.0 and pi[j] > 0.0) else -np.inf
                        for i in range(s):
                            for j in range(s):
                                log_x[i, j] = log_x[i, j] + log_e[i, j]
                        lse_x = _lse_2d(log_x)
                        if math.isfinite(lse_x):
                            for i in range(s):
                                for j in range(s):
                                    log_x[i, j] -= lse_x
                        else:
                            for i in range(s):
                                for j in range(s):
                                    log_x[i, j] = log_pi[i] + log_pi[j]
                    log_beta = np.zeros((s, s), dtype=np.float64)
                    for u in range(n_sub - 1, -1, -1):
                        a_hit = end_sub_to_active[u]
                        if a_hit >= 0:
                            b_hit = active_idx[a_hit]
                            s0 = blk_sub_starts[b_hit]
                            s1 = blk_sub_stops[b_hit]
                            _accum_block_rescue(
                                sample,
                                off,
                                a_hit,
                                s0,
                                s1,
                                k,
                                s,
                                ok,
                                predicted[a_hit],
                                log_beta,
                                pi_outer,
                                log_pi,
                                cls_offsets,
                                mem_offsets,
                                cls_members,
                                em_full,
                                em_unc,
                                em_self_c2,
                                log_stay,
                                log_switch,
                                l_mat,
                                r_mat,
                                c_mat,
                                l_buf,
                                r_buf,
                                c_buf,
                                do_buf,
                                dm_buf,
                            )
                        if u:
                            m_e = -np.inf
                            for i in range(s):
                                if pi[i] > 0.0:
                                    for j in range(s):
                                        if pi[j] > 0.0:
                                            v = log_em[sample, u, i, j]
                                            if v > m_e:
                                                m_e = v
                            if math.isfinite(m_e):
                                for i in range(s):
                                    for j in range(s):
                                        if pi[i] > 0.0 and pi[j] > 0.0:
                                            log_e[i, j] = log_em[sample, u, i, j] - m_e
                                        else:
                                            log_e[i, j] = -np.inf
                            else:
                                for i in range(s):
                                    for j in range(s):
                                        log_e[i, j] = 0.0 if (pi[i] > 0.0 and pi[j] > 0.0) else -np.inf
                            for i in range(s):
                                for j in range(s):
                                    log_post[i, j] = log_beta[i, j] + log_e[i, j]
                            log_beta = _redraw_backward_log(log_post, log_pi, rate * intervals_morgans[u - 1])
                            lse_b = _lse_2d(log_beta)
                            if math.isfinite(lse_b):
                                for i in range(s):
                                    for j in range(s):
                                        log_beta[i, j] -= lse_b
                            else:
                                for i in range(s):
                                    for j in range(s):
                                        log_beta[i, j] = 0.0
        # Strictly ascending sample reduction across the chunk for exact lane-count invariance.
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-(founder, block) strictly-left, strictly-right, and whole-block cavity
    symmetrized excess carrier masses plus whole-block ``delta_own`` and ``delta_mix``."""
    lanes = min(int(log_em.shape[0]), max(1, int(get_num_threads())))
    return _cavity_block_rescue_lanes(
        log_em,
        em_full,
        em_unc,
        em_self_c2,
        sub_recomb,
        intervals_morgans,
        float(rate),
        float(background_mass),
        blk_sub_starts,
        blk_sub_stops,
        active_blocks,
        class_id,
        lanes,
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
