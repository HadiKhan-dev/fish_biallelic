"""A step: every sample's switch-aware max-marginal Viterbi diploid states for a fixed panel H.

States: row pairs (i, j), i <= j, row-major; a row with an unknown copy (r, U), r ascending; both
copies unknown (U, U). A state's bin emission is its summed binned log emission over Option 4B
Morgan HMM bins (Delta M <= 0.025 cM). Under the symmetric entry/drop convention (matching
``science.shared.calibration`` and ``science.observation.pilot``), ``add_pen = max(unknown_entry, 0)``
and ``drop_pen = max(-unknown_entry, 0)``: at bin 0 a state pays ``u * add_pen + (2 - u) * drop_pen``
(where ``u in {0, 1, 2}`` is its unknown-copy count), and across edge e = (b - 1, b) switching 1
homologue pays ``penalties[e]`` and switching 2 homologues simultaneously pays ``2 * penalties[e]``,
plus ``add_pen * max(0, du) + drop_pen * max(0, -du)``. Every transition cost is ``>= d * penalties[e] >= 0``
with exact detailed balance and chromosome-reversal invariance for either sign of ``unknown_entry``.

The exact O(B * K^2) forward-backward max-marginal Viterbi DP computes the optimal path score V*
and every bin's max-marginal M[b, st] = alpha[b, st] + beta[b, st] (exact for either sign of
``unknown_entry``). When ``min_e c1[e] > 0``, the exact non-switching certificate
``(sum_b max_st e[b, st] - min_e c1[e]) < V_const - tie`` proves that no switching path can enter
the tie band. Skipping the forward-backward pass for an assignment also requires
that a switch cannot improve a category score within the unknown-mass taper.

At each bin b, ``band_meet`` selects the fewest-unknown-copies category inside the tie band
[V* - tie, V*] and records both its meet pair and (when tied) the full tied state set,
run-length-encoded across consecutive bins into a compact :class:`BinAssignments`. Samples without
any observed site receive (U, U) with cost 0.0 and unknown_float 0.0.
"""

from __future__ import annotations

import math
from collections import namedtuple
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numba import prange, types

from ....core.kernels import kernel, overload_table, sigs
from ...shared.viterbi12 import (
    category_bounds,
    decode_state,
    encode_state,
    meet_pairs,
    viterbi_12_fb_inplace as _viterbi_12_fb_inplace,
)
from ..panel import BinAssignments

if TYPE_CHECKING:
    from .workspace import FixedKWorkspace

# Above this loss in nats a category has exactly zero soft unknown-copy weight.
_UNKNOWN_TAPER_END = 12.0

_EMPTY_SLOTS = np.zeros((1, 1), dtype=np.int32)
_EMPTY_TABLE = np.zeros((1, 1), dtype=np.float64)


@lru_cache(maxsize=64)
def pair_indices(k: int) -> tuple[np.ndarray, np.ndarray]:
    """Read-only row-major (i, j), i <= j, index arrays of the row-pair states of K rows."""
    first, second = np.triu_indices(int(k))
    first = np.ascontiguousarray(first, dtype=np.int64)
    second = np.ascontiguousarray(second, dtype=np.int64)
    first.setflags(write=False)
    second.setflags(write=False)
    return first, second


@kernel(
    overloads=(
        "i64[2]:?, i64[1]*4",
        "i64[2]:?, i64[1], i64[1], i64[1]:ro, i64[1]:ro",
        "i64[2]:?, i64[1]:ro, i64[1]:ro, i64[1], i64[1]",
        "i64[2]:?, i64[1]:ro*4",
    ),
    cache=True, nogil=True,
)
def chunk_patterns(haplotypes, first, second, chunk_starts, chunk_stops):
    """Within-chunk uint8 allele patterns (width <= 8) of every row and every row pair's AND."""
    k = haplotypes.shape[0]
    n_chunks = len(chunk_starts)
    n_pairs = len(first)
    row_patterns = np.zeros((k, n_chunks), dtype=np.uint8)
    pair_patterns = np.empty((n_pairs, n_chunks), dtype=np.uint8)
    for row in range(k):
        for c in range(n_chunks):
            s0 = chunk_starts[c]
            width = chunk_stops[c] - s0
            pat = 0
            for t in range(width):
                if haplotypes[row, s0 + t] == 1:
                    pat |= 1 << t
            row_patterns[row, c] = np.uint8(pat)
    for p in range(n_pairs):
        i = first[p]
        j = second[p]
        for c in range(n_chunks):
            pair_patterns[p, c] = row_patterns[i, c] & row_patterns[j, c]
    return row_patterns, pair_patterns


@kernel(
    overloads=(
        "f64[1]:?, f64, i64[1], i64[1], i64, i64",
        "f64[1]:?, f64, i64[1]:ro, i64[1]:ro, i64, i64",
    ),
    cache=True, nogil=True, inline="always",
)
def band_meet(state_cost, threshold, first, second, n_pairs, k):
    """(a0, a1, category, tied) inside the tie band [cheapest, threshold] for the fewest-unknown category."""
    for category in range(3):
        lo, hi = category_bounds(category, n_pairs, k)
        tied = 0
        m0 = k
        m1 = k
        for st in range(lo, hi):
            if state_cost[st] <= threshold:
                c, d = decode_state(st, first, second, n_pairs, k)
                if tied == 0:
                    m0 = c
                    m1 = d
                else:
                    m0, m1 = meet_pairs(m0, m1, c, d, k)
                tied += 1
        if tied > 0:
            return m0, m1, category, tied
    return k, k, 2, 1


@kernel(
    overloads=(
        "i64, i64, f64[3]:ro, f64[3]:ro, f64[2]:ro*3, f64[2]*3, i32[2], i32[2],"
        " i64[1]:ro*4, i64[2], i64[1]:ro, i64[1]:ro, i64, f64[1], i64[1], f64[2]"
    ),
    cache=True, nogil=True,
)
def _fill_emissions_sample(
    s,
    em_mode,
    log_probs,
    unknown_cost_by_sample,
    c0b,
    kw_cb,
    ww_b,
    d_tab,
    w_tab,
    k_tab,
    row_slots_t,
    pair_slots_t,
    bin_starts,
    bin_stops,
    bin_cstart,
    bin_cstop,
    haplotypes,
    first,
    second,
    k,
    f_d1,
    h_col,
    em,
):
    """Fill cache-contiguous em[n_bins, n_states] for sample s across all Option 4B modes:
    0: all_unit & one_chunk_per_bin (1 site per bin, direct log_probs lookup, 0 table reads)
    1: all_unit & multi-site bins (direct per-site log_probs sum, 0 table reads)
    2: one_chunk_per_bin (direct chunk-table read via (n_chunks, state) slots, no inner chunk loop)
    3: multi-chunk bins (sum over bin's chunks via (n_chunks, state) slots)
    """
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    st_uu = n_pairs + k
    if em_mode == 0:
        for b in range(n_bins):
            lp0 = log_probs[s, b, 0]
            lp1 = log_probs[s, b, 1]
            lp2 = log_probs[s, b, 2]
            u0 = -unknown_cost_by_sample[s, 0, b]
            u1 = -unknown_cost_by_sample[s, 1, b]
            em_b = em[b]
            for row in range(k):
                h_col[row] = haplotypes[row, b]
            for p in range(n_pairs):
                g = h_col[first[p]] + h_col[second[p]]
                em_b[p] = lp0 if g == 0 else (lp1 if g == 1 else lp2)
            for row in range(k):
                em_b[n_pairs + row] = u0 if h_col[row] == 0 else u1
            em_b[st_uu] = ww_b[s, b]
    elif em_mode == 1:
        for b in range(n_bins):
            s0 = bin_starts[b]
            s1 = bin_stops[b]
            em_b = em[b]
            for st in range(st_uu):
                em_b[st] = 0.0
            for l in range(s0, s1):
                lp0 = log_probs[s, l, 0]
                lp1 = log_probs[s, l, 1]
                lp2 = log_probs[s, l, 2]
                u0 = -unknown_cost_by_sample[s, 0, l]
                u1 = -unknown_cost_by_sample[s, 1, l]
                for row in range(k):
                    h_col[row] = haplotypes[row, l]
                for p in range(n_pairs):
                    g = h_col[first[p]] + h_col[second[p]]
                    em_b[p] += lp0 if g == 0 else (lp1 if g == 1 else lp2)
                for row in range(k):
                    em_b[n_pairs + row] += u0 if h_col[row] == 0 else u1
            em_b[st_uu] = ww_b[s, b]
    elif em_mode == 2:
        for b in range(n_bins):
            c0 = c0b[s, b]
            kw_c = kw_cb[s, b]
            em_b = em[b]
            r_sl = row_slots_t[b]
            p_sl = pair_slots_t[b]
            for row in range(k):
                sl = r_sl[row]
                f_d1[row] = d_tab[sl, s]
                em_b[n_pairs + row] = kw_c + k_tab[sl, s]
            for p in range(n_pairs):
                em_b[p] = (c0 + w_tab[p_sl[p], s]) + (f_d1[first[p]] + f_d1[second[p]])
            em_b[st_uu] = ww_b[s, b]
    else:
        for b in range(n_bins):
            c0 = c0b[s, b]
            kw_c = kw_cb[s, b]
            em_b = em[b]
            cs = bin_cstart[b]
            ce = bin_cstop[b]
            for row in range(k):
                d_acc = 0.0
                k_acc = 0.0
                for c in range(cs, ce):
                    sl = row_slots_t[c, row]
                    d_acc += d_tab[sl, s]
                    k_acc += k_tab[sl, s]
                f_d1[row] = d_acc
                em_b[n_pairs + row] = kw_c + k_acc
            for p in range(n_pairs):
                w_acc = 0.0
                for c in range(cs, ce):
                    w_acc += w_tab[pair_slots_t[c, p], s]
                em_b[p] = (c0 + w_acc) + (f_d1[first[p]] + f_d1[second[p]])
            em_b[st_uu] = ww_b[s, b]


_ASSIGN_TILE = 32
# The tiled pass keeps its per-bin state emissions (bins x states x _ASSIGN_TILE doubles per worker) for the samples
# that fail the non-switching certificate while they fit this many bytes; larger blocks rebuild them per sample.
# Execution grain only: both routes give the same emissions up to the order of three additions.
_ASSIGN_KEEP_BYTES = 4 << 20

_BlockData = namedtuple(
    "_BlockData",
    [
        "em_mode", "log_probs", "unknown_cost_by_sample", "c0b", "kw_cb", "ww_b",
        "d_tab", "w_tab", "k_tab", "bin_starts", "bin_stops", "bin_cstart", "bin_cstop",
        "first", "second", "penalties", "min_pen", "unknown_entry", "k", "tie",
        "uninformative", "obs_bin_counts",
    ],
)
_PanelData = namedtuple("_PanelData", ["row_slots_t", "pair_slots_t", "haplotypes"])
_UniqueSlots = namedtuple("_UniqueSlots", ["u_offsets", "u_slots", "local_id"])
_TileScratch = namedtuple("_TileScratch", ["u_buf", "t_f_d1", "t_em_b", "t_const_tot", "t_m_all", "t_em_keep"])
_SampleScratch = namedtuple(
    "_SampleScratch",
    [
        "f_d1", "h_col", "em", "const_tot", "state_cost", "bin_cost", "alpha", "beta",
        "best_wk", "best_ku", "g_buf", "g_wk", "g_ku", "cur_ties", "prev_ties",
    ],
)
_SegScratch = namedtuple("_SegScratch", ["bstart", "bstop", "a", "b", "cat", "n_ties"])
_SummaryOut = namedtuple("_SummaryOut", ["assignments", "per_sample_cost", "unknown_slots", "unknown_float", "summary_mask"])
_RleOut = namedtuple(
    "_RleOut",
    ["seg_offsets", "seg_bstart", "seg_bstop", "seg_a", "seg_b", "seg_cat", "tie_offsets", "tie_states", "cap_segs", "cap_ties"],
)


def _nt(cls, spec: str):
    return types.NamedTuple(sigs(spec)[0], cls)


_OVERLOADS = overload_table(
    {
        "_write_uninformative": "i64*3, SUMMARY",
        "_write_certified_summary": "i64*3, f64*2, f64[1], i64[1]:ro*2, SUMMARY",
        "_assign_sample_rle": "i64, BLOCK, PANEL, SCRATCH, SEG_TMP, SUMMARY",
        "_assign_range_core": "i64*2, BLOCK, PANEL, UNIQUE, TILE_WS, SCRATCH, SEG_TMP, SUMMARY, RLE_OUT",
    },
    BLOCK=_nt(
        _BlockData,
        "i64, f64[3]:ro*2, f64[2]:ro*3, f64[2]*3, i64[1]:ro*6, f64[1]:ro, f64*2, i64, f64, b[1]:ro, i32[2]:ro",
    ),
    PANEL=_nt(_PanelData, "i32[2]*2, i64[2]"),
    UNIQUE=_nt(_UniqueSlots, "i32[1]*2, i16[2]"),
    TILE_WS=_nt(_TileScratch, "f64[2]*4, f64[1], f64[3]"),
    SCRATCH=_nt(_SampleScratch, "f64[1], i64[1], f64[2], f64[1]*3, f64[2]*2, f64[1]*5, i32[1]*2"),
    SEG_TMP=_nt(_SegScratch, "i32[1]*2, i16[1]*2, i8[1], i32[1]"),
    SUMMARY=_nt(_SummaryOut, "i64[2], f64[1], i64[1], f64[1], u8[2]"),
    RLE_OUT=_nt(_RleOut, "i32[1]*3, i16[1]*2, i8[1], i64[1], i32[1], i64*2"),
)


@kernel(overloads="f64[1]:ro", cache=True, inline="always", nogil=True)
def _min_penalty(penalties):
    min_pen = np.inf
    for e in range(len(penalties)):
        if penalties[e] < min_pen:
            min_pen = penalties[e]
    return min_pen


@kernel(overloads="i64, f64*4", cache=True, inline="always", nogil=True)
def _is_const_certified(n_bins, min_pen, v_const, m_all, tie):
    """Exact non-switching certificate under the symmetric add_pen / drop_pen convention."""
    if n_bins == 1:
        return True
    if min_pen <= 0.0:
        return False
    # Bin-0 penalty is >= 0 for every state and every switching edge costs >= d * min_pen >= min_pen,
    # so every switching path scores <= m_all - min_pen for either sign of unknown_entry.
    switch_upper = m_all - min_pen
    scale = max(1.0, abs(v_const), abs(m_all), abs(switch_upper))
    return switch_upper < (v_const - (tie + 1e-11 * scale))


@kernel(overloads="i64, f64*5, f64[1], i64*2", cache=True, inline="always", nogil=True)
def _certifies_assignment(n_bins, min_pen, v_const, m_all, tie, entry, costs, n_pairs, k):
    """Certify the hard optimum and every category contributing to unknown mass.

    A path visiting a bin with u unknown copies pays at least the entry
    price for u, even if it starts in a different category. The initial
    price plus all increases to that bin is at least the price there,
    for either sign of the log odds. Subtract that price and the minimum
    switch cost from the unconstrained emission bound. A switch must
    either lose to the best constant in that category or fall outside
    the entire taper. The separate death screen only needs the optimum.
    """
    if not _is_const_certified(n_bins, min_pen, v_const, m_all, tie):
        return False
    if n_bins == 1:
        return True
    switch_bound = m_all - min_pen
    slack = 1e-11 * max(1.0, abs(v_const), abs(m_all), abs(switch_bound))
    floor = v_const - _UNKNOWN_TAPER_END
    if switch_bound < floor - slack:
        return True
    for u in range(3):
        entry_price = entry * u if entry >= 0.0 else -entry * (2 - u)
        upper = switch_bound - entry_price
        if upper < floor - slack:
            continue
        lo, hi = category_bounds(u, n_pairs, k)
        best = -np.inf
        for st in range(lo, hi):
            best = max(best, -costs[st])
        if upper >= best - slack:
            return False
    return True


@kernel(overloads=_OVERLOADS["_write_uninformative"], cache=True, inline="always", nogil=True)
def _write_uninformative(s, k, st_uu, summary):
    summary.assignments[s, 0] = k
    summary.assignments[s, 1] = k
    summary.unknown_slots[s] = 2
    summary.unknown_float[s] = 0.0
    summary.per_sample_cost[s] = 0.0
    summary.summary_mask[s, st_uu] = 1


@kernel(overloads="f64[1], i64*2", cache=True, inline="always", nogil=True)
def _soft_unknown_copies(costs, n_pairs, k):
    """Smooth expected unknown copy count in [0, 2] from per-category minima (c0, c1, c2) (D04-36).

    Uses category-level minima so there is zero O(K^2) multiplicity leakage at large K. Follows
    exact Bayesian Boltzmann weights ``exp(-d)`` on ``d in [0, 6]`` nats, tapering C^1 smoothly to
    exact 0.0 across ``[6, 12]`` nats so clean high-depth samples keep exact 0.0 unknown mass while
    uncertain/tied boundaries vary smoothly across category transitions.
    """
    c0 = np.inf
    for st in range(n_pairs):
        v = costs[st]
        if v < c0:
            c0 = v
    c1 = np.inf
    for st in range(n_pairs, n_pairs + k):
        v = costs[st]
        if v < c1:
            c1 = v
    c2 = costs[n_pairs + k]
    c_min = c0
    if c1 < c_min:
        c_min = c1
    if c2 < c_min:
        c_min = c2
    if not math.isfinite(c_min):
        return 2.0
    w0 = 0.0
    if math.isfinite(c0):
        d0 = c0 - c_min
        if d0 < _UNKNOWN_TAPER_END:
            t0 = 1.0
            if d0 > 6.0:
                u0 = (d0 - 6.0) / 6.0
                t0 = 1.0 - u0 * u0 * (3.0 - 2.0 * u0)
            w0 = math.exp(-d0) * t0
    w1 = 0.0
    if math.isfinite(c1):
        d1 = c1 - c_min
        if d1 < _UNKNOWN_TAPER_END:
            t1 = 1.0
            if d1 > 6.0:
                u1 = (d1 - 6.0) / 6.0
                t1 = 1.0 - u1 * u1 * (3.0 - 2.0 * u1)
            w1 = math.exp(-d1) * t1
    w2 = 0.0
    if math.isfinite(c2):
        d2 = c2 - c_min
        if d2 < _UNKNOWN_TAPER_END:
            t2 = 1.0
            if d2 > 6.0:
                u2 = (d2 - 6.0) / 6.0
                t2 = 1.0 - u2 * u2 * (3.0 - 2.0 * u2)
            w2 = math.exp(-d2) * t2
    denom = w0 + w1 + w2
    if denom <= 0.0:
        return 2.0
    return (w1 + 2.0 * w2) / denom


@kernel(overloads="f64[1], i64[1]:ro*2, i64*2, f64", cache=True, nogil=True)
def soft_band_responsibilities(state_cost, first, second, n_pairs, k, soft_band):
    """Smooth C^1-tapered Boltzmann state responsibilities across all 3 categories (D04-36).

    Returns ``(weights float64[S], expected_unknown float64, founder_copies float64[K])`` where
    ``weights`` sums to 1.0, equals exact uniform weights on exact ties, decays smoothly to 0 at
    ``delta >= soft_band``, and is strictly invariant to founder permutation and 0/1 swap.
    """
    n_states = n_pairs + k + 1
    weights = np.zeros(n_states, dtype=np.float64)
    founder_copies = np.zeros(k, dtype=np.float64)
    c_min = np.inf
    for st in range(n_states):
        v = state_cost[st]
        if v < c_min:
            c_min = v
    if not math.isfinite(c_min):
        weights[n_pairs + k] = 1.0
        return weights, 2.0, founder_copies
    band = soft_band if soft_band > 1e-12 else 1e-12
    half_band = 0.5 * band
    total = 0.0
    for st in range(n_states):
        d = state_cost[st] - c_min
        if d < band:
            taper = 1.0
            if d > half_band:
                u = (d - half_band) / half_band
                taper = 1.0 - u * u * (3.0 - 2.0 * u)
            w = math.exp(-d) * taper
            weights[st] = w
            total += w
    if total <= 0.0:
        weights[n_pairs + k] = 1.0
        return weights, 2.0, founder_copies
    inv_tot = 1.0 / total
    exp_unk = 0.0
    for st in range(n_pairs):
        w = weights[st] * inv_tot
        weights[st] = w
        if w > 0.0:
            founder_copies[first[st]] += w
            founder_copies[second[st]] += w
    for r in range(k):
        st = n_pairs + r
        w = weights[st] * inv_tot
        weights[st] = w
        if w > 0.0:
            founder_copies[r] += w
            exp_unk += w
    w_uu = weights[n_pairs + k] * inv_tot
    weights[n_pairs + k] = w_uu
    exp_unk += 2.0 * w_uu
    return weights, exp_unk, founder_copies


@kernel(overloads=_OVERLOADS["_write_certified_summary"], cache=True, inline="always", nogil=True)
def _write_certified_summary(s, n_pairs, k, thr, v_const, state_cost, first, second, summary):
    a0, a1, cat, tied = band_meet(state_cost, thr, first, second, n_pairs, k)
    summary.assignments[s, 0] = a0
    summary.assignments[s, 1] = a1
    summary.unknown_slots[s] = cat
    summary.unknown_float[s] = _soft_unknown_copies(state_cost, n_pairs, k)
    summary.per_sample_cost[s] = -v_const
    lo, hi = category_bounds(cat, n_pairs, k)
    for st in range(lo, hi):
        if state_cost[st] <= thr:
            summary.summary_mask[s, st] = 1
    return a0, a1, cat, tied, lo, hi


@kernel(overloads="f64[1]*2, i64, f64", cache=True, inline="always", nogil=True)
def _rep_bin_threshold(a_rep, b_rep_row, n_states, thr):
    min_rep = np.inf
    for st in range(n_states):
        c_st = -(a_rep[st] + b_rep_row[st])
        if c_st < min_rep:
            min_rep = c_st
    return thr if thr >= min_rep else min_rep


@kernel(overloads="i64*4", cache=True, nogil=True)
def _alloc_worker_scratch(n_states, b_alloc, k_alloc, max_u):
    """Allocate one worker's reusable tiled, Viterbi-FB, and per-sample segment scratch bundles."""
    tile_ws = _TileScratch(
        np.empty((max_u, _ASSIGN_TILE), dtype=np.float64),
        np.empty((k_alloc, _ASSIGN_TILE), dtype=np.float64),
        np.empty((n_states, _ASSIGN_TILE), dtype=np.float64),
        np.empty((n_states, _ASSIGN_TILE), dtype=np.float64),
        np.empty(_ASSIGN_TILE, dtype=np.float64),
        np.empty(
            (b_alloc if 8 * b_alloc * n_states * _ASSIGN_TILE <= _ASSIGN_KEEP_BYTES else 0, n_states, _ASSIGN_TILE),
            dtype=np.float64,
        ),
    )
    scratch = _SampleScratch(
        np.empty(k_alloc, dtype=np.float64),
        np.empty(k_alloc, dtype=np.int64),
        np.empty((b_alloc, n_states), dtype=np.float64),
        np.empty(n_states, dtype=np.float64),
        np.empty(n_states, dtype=np.float64),
        np.empty(n_states, dtype=np.float64),
        np.empty((b_alloc, n_states), dtype=np.float64),
        np.empty((b_alloc, n_states), dtype=np.float64),
        np.empty(k_alloc, dtype=np.float64),
        np.empty(k_alloc, dtype=np.float64),
        np.empty(n_states, dtype=np.float64),
        np.empty(k_alloc, dtype=np.float64),
        np.empty(k_alloc, dtype=np.float64),
        np.empty(n_states, dtype=np.int32),
        np.empty(n_states, dtype=np.int32),
    )
    seg_tmp = _SegScratch(
        np.empty(b_alloc, dtype=np.int32),
        np.empty(b_alloc, dtype=np.int32),
        np.empty(b_alloc, dtype=np.int16),
        np.empty(b_alloc, dtype=np.int16),
        np.empty(b_alloc, dtype=np.int8),
        np.empty(b_alloc, dtype=np.int32),
    )
    return tile_ws, scratch, seg_tmp


@kernel(overloads="i32[1], i64*2", cache=True, inline="always", nogil=True)
def _alloc_rle_out(seg_offsets, cap_segs, cap_ties):
    return _RleOut(
        seg_offsets,
        np.empty(cap_segs, dtype=np.int32),
        np.empty(cap_segs, dtype=np.int32),
        np.empty(cap_segs, dtype=np.int16),
        np.empty(cap_segs, dtype=np.int16),
        np.empty(cap_segs, dtype=np.int8),
        np.zeros(cap_segs + 1, dtype=np.int64),
        np.empty(cap_ties, dtype=np.int32),
        np.int64(cap_segs),
        np.int64(cap_ties),
    )


@kernel(overloads=_OVERLOADS["_assign_sample_rle"], cache=True, nogil=True)
def _assign_sample_switching(s, block, panel, scratch, seg_tmp, summary):
    """The switch-aware part of one sample's A step, on the emissions already in ``scratch.em``: max-marginal
    Viterbi, tie band and compact RLE segments. ``_assign_sample_rle`` reaches it after its own emission fill and
    failed certificate; the tiled pass of ``_assign_range_core`` reaches it with the emissions it kept.

    Returns ``(n_segs, 0, 1, has_multi_seg_ties, thr)``.
    """
    k = block.k
    first = block.first
    second = block.second
    n_bins = block.c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    out_bstart, out_bstop, out_a, out_b, out_cat, out_n_ties = seg_tmp
    em = scratch.em
    tie = block.tie

    alpha = scratch.alpha
    beta = scratch.beta
    bin_cost = scratch.bin_cost
    cur_ties = scratch.cur_ties
    prev_ties = scratch.prev_ties
    obs_bin_counts = block.obs_bin_counts

    v_star = _viterbi_12_fb_inplace(
        em, first, second, block.penalties, block.unknown_entry, k,
        alpha, beta, scratch.best_wk, scratch.best_ku, scratch.g_buf, scratch.g_wk, scratch.g_ku,
    )
    summary.per_sample_cost[s] = -v_star
    thr = -v_star + tie

    n_segs = 0
    prev_n_ties = 0
    any_tied = False
    obs_tot = 0
    obs_unk = 0.0
    hard_unk = 0

    for b in range(n_bins):
        a_b = alpha[b]
        b_b = beta[b]
        min_bc = np.inf
        for st in range(n_states):
            c_st = -(a_b[st] + b_b[st])
            bin_cost[st] = c_st
            if c_st < min_bc:
                min_bc = c_st
        bin_thr = thr if thr >= min_bc else min_bc
        a0, a1, cat, tied = band_meet(bin_cost, bin_thr, first, second, n_pairs, k)
        nb_obs = obs_bin_counts[s, b]
        obs_tot += nb_obs
        hard_unk += nb_obs * cat
        obs_unk += float(nb_obs) * _soft_unknown_copies(bin_cost, n_pairs, k)

        if tied > 1:
            lo, hi = category_bounds(cat, n_pairs, k)
            ti = 0
            for st in range(lo, hi):
                if bin_cost[st] <= bin_thr:
                    cur_ties[ti] = st
                    ti += 1

        can_merge = False
        if n_segs > 0:
            prev = n_segs - 1
            if out_a[prev] == a0 and out_b[prev] == a1 and out_cat[prev] == cat and prev_n_ties == tied:
                if tied == 1:
                    can_merge = True
                else:
                    same = True
                    for ti in range(tied):
                        if cur_ties[ti] != prev_ties[ti]:
                            same = False
                            break
                    if same:
                        can_merge = True

        if can_merge:
            out_bstop[n_segs - 1] = b + 1
        else:
            out_bstart[n_segs] = b
            out_bstop[n_segs] = b + 1
            out_a[n_segs] = np.int16(a0)
            out_b[n_segs] = np.int16(a1)
            out_cat[n_segs] = np.int8(cat)
            out_n_ties[n_segs] = tied
            if tied > 1:
                for ti in range(tied):
                    prev_ties[ti] = cur_ties[ti]
                any_tied = True
            prev_n_ties = tied
            n_segs += 1

    # Dominant segment for summary assignment and summary_mask using mirror-symmetric 4-level key:
    # (1) larger observed site count, (2) larger bin span, (3) smaller distance to center,
    # (4) smaller canonical state (cat, a, b).
    best_seg = 0
    best_obs = -1
    best_span = -1
    best_cdist = 0
    best_cat = 0
    best_sa = 0
    best_sb = 0
    for idx in range(n_segs):
        bs = int(out_bstart[idx])
        be = int(out_bstop[idx])
        cnt_obs = 0
        for bb in range(bs, be):
            cnt_obs += int(obs_bin_counts[s, bb])
        seg_span = be - bs
        cdist = (bs + be) - n_bins
        if cdist < 0:
            cdist = -cdist
        s_cat = int(out_cat[idx])
        s_a = int(out_a[idx])
        s_b = int(out_b[idx])
        better = False
        if idx == 0:
            better = True
        elif cnt_obs != best_obs:
            better = cnt_obs > best_obs
        elif seg_span != best_span:
            better = seg_span > best_span
        elif cdist != best_cdist:
            better = cdist < best_cdist
        elif s_cat != best_cat:
            better = s_cat < best_cat
        elif s_a != best_sa:
            better = s_a < best_sa
        elif s_b != best_sb:
            better = s_b < best_sb
        if better:
            best_seg = idx
            best_obs = cnt_obs
            best_span = seg_span
            best_cdist = cdist
            best_cat = s_cat
            best_sa = s_a
            best_sb = s_b

    best_a0 = int(out_a[best_seg])
    best_a1 = int(out_b[best_seg])
    summary.assignments[s, 0] = best_a0
    summary.assignments[s, 1] = best_a1
    u_f = obs_unk / float(obs_tot) if obs_tot > 0 else 0.0
    summary.unknown_float[s] = u_f
    # Reported slots count the selected categories, independently of the
    # fractional mass used for the contig prior and the certificate path.
    summary.unknown_slots[s] = int(math.floor(hard_unk / float(obs_tot) + 0.5)) if obs_tot else 0

    if out_n_ties[best_seg] == 1:
        summary.summary_mask[s, encode_state(best_a0, best_a1, n_pairs, k)] = 1
    else:
        b_rep = out_bstart[best_seg]
        a_rep = alpha[b_rep]
        b_rep_row = beta[b_rep]
        rep_thr = _rep_bin_threshold(a_rep, b_rep_row, n_states, thr)
        lo, hi = category_bounds(int(out_cat[best_seg]), n_pairs, k)
        for st in range(lo, hi):
            if -(a_rep[st] + b_rep_row[st]) <= rep_thr:
                summary.summary_mask[s, st] = 1

    return n_segs, 0, 1, (n_segs > 1) and any_tied, thr


@kernel(overloads=_OVERLOADS["_assign_sample_rle"], cache=True, nogil=True)
def _assign_sample_rle(s, block, panel, scratch, seg_tmp, summary):
    """Evaluate one sample's switch-aware max-marginal Viterbi and compact RLE segments.

    Returns ``(n_segs, cert_hit, active_inc, has_multi_seg_ties, thr)``.
    """
    k = block.k
    first = block.first
    second = block.second
    n_bins = block.c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    st_uu = n_pairs + k
    out_bstart, out_bstop, out_a, out_b, out_cat, out_n_ties = seg_tmp

    if block.uninformative[s] or n_bins == 0:
        _write_uninformative(s, k, st_uu, summary)
        if n_bins > 0:
            out_bstart[0] = 0
            out_bstop[0] = n_bins
            out_a[0] = np.int16(k)
            out_b[0] = np.int16(k)
            out_cat[0] = np.int8(2)
            out_n_ties[0] = 1
            return 1, 0, 0, False, 0.0
        return 0, 0, 0, False, 0.0

    em = scratch.em
    _fill_emissions_sample(
        s, block.em_mode, block.log_probs, block.unknown_cost_by_sample,
        block.c0b, block.kw_cb, block.ww_b, block.d_tab, block.w_tab, block.k_tab,
        panel.row_slots_t, panel.pair_slots_t,
        block.bin_starts, block.bin_stops, block.bin_cstart, block.bin_cstop,
        panel.haplotypes, first, second, k, scratch.f_d1, scratch.h_col, em,
    )

    # Constant-path scores and per-bin emission maxima in one L1-contiguous (b, st) sweep.
    const_tot = scratch.const_tot
    for st in range(n_states):
        const_tot[st] = 0.0
    m_all = 0.0
    for b in range(n_bins):
        em_b = em[b]
        mb = em_b[0]
        const_tot[0] += mb
        for st in range(1, n_states):
            v = em_b[st]
            const_tot[st] += v
            if v > mb:
                mb = v
        m_all += mb

    add_pen = block.unknown_entry if block.unknown_entry >= 0.0 else 0.0
    drop_pen = -block.unknown_entry if block.unknown_entry < 0.0 else 0.0
    v_const = -np.inf
    for st in range(n_states):
        tot = const_tot[st]
        if st < n_pairs:
            tot -= 2.0 * drop_pen
        elif st < st_uu:
            tot -= add_pen + drop_pen
        else:
            tot -= 2.0 * add_pen
        const_tot[st] = tot
        if tot > v_const:
            v_const = tot

    tie = block.tie
    state_cost = scratch.state_cost
    for st in range(n_states):
        state_cost[st] = -const_tot[st]
    if _certifies_assignment(n_bins, block.min_pen, v_const, m_all, tie, block.unknown_entry, state_cost, n_pairs, k):
        thr = -v_const + tie
        a0, a1, cat, tied, _, _ = _write_certified_summary(
            s, n_pairs, k, thr, v_const, state_cost, first, second, summary
        )
        out_bstart[0] = 0
        out_bstop[0] = n_bins
        out_a[0] = np.int16(a0)
        out_b[0] = np.int16(a1)
        out_cat[0] = np.int8(cat)
        out_n_ties[0] = tied
        return 1, 1, 1, False, thr

    return _assign_sample_switching(s, block, panel, scratch, seg_tmp, summary)


@kernel(overloads="i32[2], i32[1], i32[1], i16[2], i32[1], i32[1], i64", cache=True, nogil=True)
def _fill_chunk_unique_slots(pair_slots_t, u_offsets, u_slots, local_id, slot_to_local, stamp, base_stamp):
    """Compress non-zero pair_slots_t[c, :] per chunk into unique slot list + pair->local map (-1 for sl==0)."""
    n_chunks, n_pairs = pair_slots_t.shape
    u_offsets[0] = 0
    pos = 0
    max_u = 1
    cur_stamp = base_stamp
    for c in range(n_chunks):
        cur_stamp += 1
        cnt = 0
        for p in range(n_pairs):
            sl = pair_slots_t[c, p]
            if sl == 0:
                local_id[c, p] = np.int16(-1)
            else:
                if stamp[sl] != cur_stamp:
                    stamp[sl] = cur_stamp
                    slot_to_local[sl] = cnt
                    u_slots[pos + cnt] = sl
                    cnt += 1
                local_id[c, p] = np.int16(slot_to_local[sl])
        if cnt > max_u:
            max_u = cnt
        pos += cnt
        u_offsets[c + 1] = pos
    return max_u, cur_stamp


@kernel(overloads=_OVERLOADS["_assign_range_core"], cache=True, nogil=True)
def _assign_range_core(s_lo, s_hi, block, panel, unique, tile_ws, scratch, seg_tmp, summary, rle_out):
    """Evaluate samples [s_lo, s_hi) of one panel via tiled unique-slot streaming + exact fallback."""
    em_mode = block.em_mode
    c0b = block.c0b
    kw_cb = block.kw_cb
    ww_b = block.ww_b
    d_tab = block.d_tab
    w_tab = block.w_tab
    k_tab = block.k_tab
    bin_cstart = block.bin_cstart
    bin_cstop = block.bin_cstop
    first = block.first
    second = block.second
    k = block.k
    tie = block.tie
    uninformative = block.uninformative
    row_slots_t = panel.row_slots_t
    u_offsets, u_slots, local_id = unique
    u_buf, t_f_d1, t_em_b, t_const_tot, t_m_all, t_em_keep = tile_ws
    sem = scratch.em
    sstate_cost = scratch.state_cost
    salpha = scratch.alpha
    sbeta = scratch.beta
    out_bstart, out_bstop, out_a, out_b, out_cat, out_n_ties = seg_tmp
    summary_mask = summary.summary_mask
    (
        seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, seg_cat,
        tie_offsets, tie_states, cap_segs, cap_ties,
    ) = rle_out

    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    st_uu = n_pairs + k
    add_pen = block.unknown_entry if block.unknown_entry >= 0.0 else 0.0
    drop_pen = -block.unknown_entry if block.unknown_entry < 0.0 else 0.0
    use_tiled = (em_mode >= 2) and (n_bins > 0) and (k > 0)
    keep_em = use_tiled and t_em_keep.shape[0] >= n_bins

    if len(tie_offsets) > 0:
        tie_offsets[0] = 0
    seg_cnt = 0
    tie_len = 0
    cert_hits = 0
    active_cnt = 0
    overflowed = False
    t_mb = np.empty(_ASSIGN_TILE, dtype=np.float64)

    for s0 in range(s_lo, s_hi, _ASSIGN_TILE):
        s_len = _ASSIGN_TILE if s0 + _ASSIGN_TILE <= s_hi else s_hi - s0
        if use_tiled:
            for st in range(n_states):
                for u in range(s_len):
                    t_const_tot[st, u] = 0.0
            for u in range(s_len):
                t_m_all[u] = 0.0
            for b in range(n_bins):
                em_t = t_em_keep[b] if keep_em else t_em_b
                cs = bin_cstart[b]
                ce = bin_cstop[b]
                for row in range(k):
                    st_ku = n_pairs + row
                    for u in range(s_len):
                        t_f_d1[row, u] = 0.0
                        em_t[st_ku, u] = kw_cb[s0 + u, b]
                    for c in range(cs, ce):
                        sl = row_slots_t[c, row]
                        if sl != 0:
                            d_row = d_tab[sl]
                            k_row = k_tab[sl]
                            for u in range(s_len):
                                s = s0 + u
                                t_f_d1[row, u] += d_row[s]
                                em_t[st_ku, u] += k_row[s]
                for p in range(n_pairs):
                    fi = first[p]
                    fj = second[p]
                    for u in range(s_len):
                        em_t[p, u] = c0b[s0 + u, b] + (t_f_d1[fi, u] + t_f_d1[fj, u])
                for c in range(cs, ce):
                    uo0 = u_offsets[c]
                    uo1 = u_offsets[c + 1]
                    for idx in range(uo1 - uo0):
                        w_row = w_tab[u_slots[uo0 + idx]]
                        for u in range(s_len):
                            u_buf[idx, u] = w_row[s0 + u]
                    lid = local_id[c]
                    for p in range(n_pairs):
                        li = lid[p]
                        if li >= 0:
                            for u in range(s_len):
                                em_t[p, u] += u_buf[li, u]
                for u in range(s_len):
                    em_t[st_uu, u] = ww_b[s0 + u, b]
                for u in range(s_len):
                    mb = em_t[0, u]
                    t_const_tot[0, u] += mb
                    t_mb[u] = mb
                for st in range(1, n_states):
                    for u in range(s_len):
                        v = em_t[st, u]
                        t_const_tot[st, u] += v
                        if v > t_mb[u]:
                            t_mb[u] = v
                for u in range(s_len):
                    t_m_all[u] += t_mb[u]

        for u in range(s_len):
            s = s0 + u
            seg_offsets[s - s_lo] = seg_cnt
            if use_tiled:
                if uninformative[s]:
                    _write_uninformative(s, k, st_uu, summary)
                    if seg_cnt < cap_segs:
                        seg_bstart[seg_cnt] = 0
                        seg_bstop[seg_cnt] = n_bins
                        seg_a[seg_cnt] = np.int16(k)
                        seg_b[seg_cnt] = np.int16(k)
                        seg_cat[seg_cnt] = np.int8(2)
                        tie_offsets[seg_cnt + 1] = tie_len
                    else:
                        overflowed = True
                    seg_cnt += 1
                    continue

                v_const = -np.inf
                for st in range(n_states):
                    tot = t_const_tot[st, u]
                    if st < n_pairs:
                        tot -= 2.0 * drop_pen
                    elif st < st_uu:
                        tot -= add_pen + drop_pen
                    else:
                        tot -= 2.0 * add_pen
                    sstate_cost[st] = -tot
                    if tot > v_const:
                        v_const = tot

                if _certifies_assignment(
                    n_bins, block.min_pen, v_const, t_m_all[u], tie, block.unknown_entry, sstate_cost, n_pairs, k,
                ):
                    cert_hits += 1
                    active_cnt += 1
                    thr = -v_const + tie
                    a0, a1, cat, tied, lo, hi = _write_certified_summary(
                        s, n_pairs, k, thr, v_const, sstate_cost, first, second, summary
                    )
                    if seg_cnt < cap_segs:
                        seg_bstart[seg_cnt] = 0
                        seg_bstop[seg_cnt] = n_bins
                        seg_a[seg_cnt] = np.int16(a0)
                        seg_b[seg_cnt] = np.int16(a1)
                        seg_cat[seg_cnt] = np.int8(cat)
                    else:
                        overflowed = True
                    if tied > 1:
                        if tie_len + tied <= cap_ties:
                            for st in range(lo, hi):
                                if sstate_cost[st] <= thr:
                                    tie_states[tie_len] = st
                                    tie_len += 1
                        else:
                            overflowed = True
                            tie_len += tied
                    if seg_cnt < cap_segs:
                        tie_offsets[seg_cnt + 1] = tie_len
                    seg_cnt += 1
                    continue

            if keep_em:
                # Not certified: its emissions are column u of the tile's kept bins; go straight to the switching part.
                for b in range(n_bins):
                    em_t = t_em_keep[b]
                    sem_b = sem[b]
                    for st in range(n_states):
                        sem_b[st] = em_t[st, u]
                n_segs, ch, act, _multi_tied, thr = _assign_sample_switching(
                    np.int64(s), block, panel, scratch, seg_tmp, summary
                )
            else:
                n_segs, ch, act, _multi_tied, thr = _assign_sample_rle(
                    np.int64(s), block, panel, scratch, seg_tmp, summary
                )
            cert_hits += ch
            active_cnt += act
            for idx in range(n_segs):
                if seg_cnt < cap_segs:
                    seg_bstart[seg_cnt] = out_bstart[idx]
                    seg_bstop[seg_cnt] = out_bstop[idx]
                    seg_a[seg_cnt] = out_a[idx]
                    seg_b[seg_cnt] = out_b[idx]
                    seg_cat[seg_cnt] = out_cat[idx]
                else:
                    overflowed = True
                nt = out_n_ties[idx]
                if nt > 1:
                    if tie_len + nt <= cap_ties:
                        if n_segs == 1:
                            for st in range(n_states):
                                if summary_mask[s, st] != 0:
                                    tie_states[tie_len] = st
                                    tie_len += 1
                        else:
                            b_rep = out_bstart[idx]
                            a_rep = salpha[b_rep]
                            b_rep_row = sbeta[b_rep]
                            rep_thr = _rep_bin_threshold(a_rep, b_rep_row, n_states, thr)
                            lo, hi = category_bounds(int(out_cat[idx]), n_pairs, k)
                            for st in range(lo, hi):
                                if -(a_rep[st] + b_rep_row[st]) <= rep_thr:
                                    tie_states[tie_len] = st
                                    tie_len += 1
                    else:
                        overflowed = True
                        tie_len += nt
                if seg_cnt < cap_segs:
                    tie_offsets[seg_cnt + 1] = tie_len
                seg_cnt += 1

    seg_offsets[s_hi - s_lo] = seg_cnt
    return seg_cnt, tie_len, cert_hits, active_cnt, overflowed


@kernel(
    overloads=(
        "i64, f64[3]:ro, f64[3]:ro, f64[2]:ro*3, f64[2]*3, i32[2], i32[2],"
        " i64[1]:ro*4, i64[2], i64[1]:ro, i64[1]:ro, f64[1]:ro, f64, i64, f64, b[1]:ro, i32[2]:ro"
    ),
    cache=True, nogil=True,
)
def assign_serial(
    em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
    d_tab, w_tab, k_tab, row_slots, pair_slots,
    bin_starts, bin_stops, bin_cstart, bin_cstop, haplotypes, first, second,
    penalties, unknown_entry, k, tie, uninformative, obs_bin_counts,
):
    """One-thread Option 4B + H4 A-step with bin-streaming unique-slot tiling and dynamic RLE sizing."""
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    min_pen = _min_penalty(penalties)
    use_tiled = (em_mode >= 2) and (n_bins > 0) and (k > 0)
    if use_tiled:
        n_chunks = pair_slots.shape[0]
        max_sl = 0
        for c in range(n_chunks):
            for p in range(n_pairs):
                sl = pair_slots[c, p]
                if sl > max_sl:
                    max_sl = sl
        slot_to_local = np.empty(max_sl + 1, dtype=np.int32)
        stamp = np.zeros(max_sl + 1, dtype=np.int32)
        u_offsets = np.zeros(n_chunks + 1, dtype=np.int32)
        u_slots = np.empty(max(1, n_chunks * n_pairs), dtype=np.int32)
        local_id = np.empty((n_chunks, n_pairs), dtype=np.int16)
        max_u, _ = _fill_chunk_unique_slots(pair_slots, u_offsets, u_slots, local_id, slot_to_local, stamp, np.int64(0))
    else:
        u_offsets = np.zeros(1, dtype=np.int32)
        u_slots = np.zeros(1, dtype=np.int32)
        local_id = np.zeros((1, 1), dtype=np.int16)
        max_u = np.int64(1)

    block = _BlockData(
        em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
        d_tab, w_tab, k_tab, bin_starts, bin_stops, bin_cstart, bin_cstop,
        first, second, penalties, min_pen, unknown_entry, k, tie, uninformative, obs_bin_counts,
    )
    panel = _PanelData(row_slots, pair_slots, haplotypes)
    unique = _UniqueSlots(u_offsets, u_slots, local_id)
    summary = _SummaryOut(
        np.empty((n, 2), dtype=np.int64),
        np.zeros(n, dtype=np.float64),
        np.empty(n, dtype=np.int64),
        np.zeros(n, dtype=np.float64),
        np.zeros((n, n_states), dtype=np.uint8),
    )
    tile_ws, scratch, seg_tmp = _alloc_worker_scratch(n_states, max(1, n_bins), max(1, k), np.int64(max_u))
    seg_offsets = np.zeros(n + 1, dtype=np.int32)
    rle_out = _alloc_rle_out(seg_offsets, max(64, n * 2), max(64, n * 4))

    seg_cnt, tie_len, cert_hits, active_cnt, overflowed = _assign_range_core(
        np.int64(0), np.int64(n), block, panel, unique, tile_ws, scratch, seg_tmp, summary, rle_out
    )

    if overflowed:
        summary.summary_mask[:, :] = 0
        rle_out = _alloc_rle_out(seg_offsets, np.int64(seg_cnt), np.int64(tie_len))
        seg_cnt, tie_len, cert_hits, active_cnt, _ = _assign_range_core(
            np.int64(0), np.int64(n), block, panel, unique, tile_ws, scratch, seg_tmp, summary, rle_out
        )
        return (
            summary.assignments, summary.per_sample_cost, summary.unknown_slots,
            summary.summary_mask, summary.unknown_float,
            seg_offsets, rle_out.seg_bstart, rle_out.seg_bstop,
            rle_out.seg_a, rle_out.seg_b, rle_out.seg_cat, rle_out.tie_offsets, rle_out.tie_states,
            cert_hits, active_cnt,
        )

    return (
        summary.assignments, summary.per_sample_cost, summary.unknown_slots,
        summary.summary_mask, summary.unknown_float,
        seg_offsets, rle_out.seg_bstart[:seg_cnt].copy(), rle_out.seg_bstop[:seg_cnt].copy(),
        rle_out.seg_a[:seg_cnt].copy(), rle_out.seg_b[:seg_cnt].copy(), rle_out.seg_cat[:seg_cnt].copy(),
        rle_out.tie_offsets[: seg_cnt + 1].copy(), rle_out.tie_states[:tie_len].copy(), cert_hits, active_cnt,
    )


@kernel(overloads="i64*3, i32[3], i32[2], i32[2], i16[3], i64, i64[1]", cache=True, nogil=True)
def _fill_batch_unique_slots_worker(
    worker, n_slot_workers, b_count, all_pair_slots, p_u_offsets, p_u_slots, p_local_id, max_sl, p_max_u
):
    """Per-worker unique-slot compression across a strided subset of panels."""
    slot_to_local = np.empty(max_sl + 1, dtype=np.int32)
    stamp = np.zeros(max_sl + 1, dtype=np.int32)
    cur_stamp = np.int64(0)
    for p in range(worker, b_count, n_slot_workers):
        mu, cur_stamp = _fill_chunk_unique_slots(
            all_pair_slots[p], p_u_offsets[p], p_u_slots[p], p_local_id[p], slot_to_local, stamp, cur_stamp
        )
        p_max_u[p] = mu


@kernel(
    overloads=(
        "i64, f64[3]:ro, f64[3]:ro, f64[2]:ro*3, f64[2]*3, i32[3], i32[3],"
        " i64[1]:ro*4, i64[3], i64[1]:ro, i64[1]:ro, f64[1]:ro, f64, i64, f64, b[1]:ro, i32[2]:ro, i64"
    ),
    cache=True, parallel=True, nogil=True,
)
def assign_batch_parallel(
    em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
    d_tab, w_tab, k_tab, all_row_slots, all_pair_slots,
    bin_starts, bin_stops, bin_cstart, bin_cstop, batch, first, second,
    penalties, unknown_entry, k, tie, uninformative, obs_bin_counts, workers,
):
    """Unified parallel Option 4B + H4 A-step over P >= 1 panels (sample-parallel, panel-parallel, or hybrid)."""
    b_count = batch.shape[0]
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1

    assignments = np.empty((b_count, n, 2), dtype=np.int64)
    per_sample_cost = np.zeros((b_count, n), dtype=np.float64)
    unknown_slots = np.empty((b_count, n), dtype=np.int64)
    unknown_float = np.zeros((b_count, n), dtype=np.float64)
    summary_mask = np.zeros((b_count, n, n_states), dtype=np.uint8)
    all_seg_offsets = np.zeros((b_count, n + 1), dtype=np.int32)
    panel_seg_ptr = np.zeros(b_count + 1, dtype=np.int64)
    panel_tie_ptr = np.zeros(b_count + 1, dtype=np.int64)

    if b_count == 0 or n == 0:
        return (
            assignments, per_sample_cost, unknown_slots, summary_mask, unknown_float,
            panel_seg_ptr, panel_tie_ptr, all_seg_offsets,
            np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int16), np.empty(0, dtype=np.int16), np.empty(0, dtype=np.int8),
            np.zeros(b_count, dtype=np.int64), np.empty(0, dtype=np.int32), 0, 0,
        )

    min_pen = _min_penalty(penalties)
    block = _BlockData(
        em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
        d_tab, w_tab, k_tab, bin_starts, bin_stops, bin_cstart, bin_cstop,
        first, second, penalties, min_pen, unknown_entry, k, tie, uninformative, obs_bin_counts,
    )

    w_count = workers if workers > 1 else 1
    use_tiled = (em_mode >= 2) and (n_bins > 0) and (k > 0)
    if use_tiled:
        n_chunks = all_pair_slots.shape[1]
        p_max_sl = np.zeros(b_count, dtype=np.int64)
        if w_count > 1 and b_count > 1:
            for p in prange(b_count):
                ms = 0
                for c in range(n_chunks):
                    for j in range(n_pairs):
                        sl = all_pair_slots[p, c, j]
                        if sl > ms:
                            ms = sl
                p_max_sl[p] = ms
            max_sl = 0
            for p in range(b_count):
                if p_max_sl[p] > max_sl:
                    max_sl = p_max_sl[p]
        else:
            max_sl = 0
            for p in range(b_count):
                for c in range(n_chunks):
                    for j in range(n_pairs):
                        sl = all_pair_slots[p, c, j]
                        if sl > max_sl:
                            max_sl = sl
        p_u_offsets = np.zeros((b_count, n_chunks + 1), dtype=np.int32)
        p_u_slots = np.empty((b_count, max(1, n_chunks * n_pairs)), dtype=np.int32)
        p_local_id = np.empty((b_count, n_chunks, n_pairs), dtype=np.int16)
        p_max_u = np.ones(b_count, dtype=np.int64)
        n_slot_workers = w_count if w_count < b_count else b_count
        if n_slot_workers > 1:
            for sw in prange(n_slot_workers):
                _fill_batch_unique_slots_worker(
                    np.int64(sw), np.int64(n_slot_workers), np.int64(b_count),
                    all_pair_slots, p_u_offsets, p_u_slots, p_local_id, np.int64(max_sl), p_max_u,
                )
        else:
            _fill_batch_unique_slots_worker(
                np.int64(0), np.int64(1), np.int64(b_count),
                all_pair_slots, p_u_offsets, p_u_slots, p_local_id, np.int64(max_sl), p_max_u,
            )
        max_u = np.int64(1)
        for p in range(b_count):
            if p_max_u[p] > max_u:
                max_u = p_max_u[p]
    else:
        p_u_offsets = np.zeros((b_count, 1), dtype=np.int32)
        p_u_slots = np.zeros((b_count, 1), dtype=np.int32)
        p_local_id = np.zeros((b_count, 1, 1), dtype=np.int16)
        max_u = np.int64(1)

    n_tiles = (n + _ASSIGN_TILE - 1) // _ASSIGN_TILE
    n_slices = 1
    if b_count < w_count and n_tiles > 1:
        n_slices = min(n_tiles, (w_count + b_count - 1) // b_count)
    n_tasks = b_count * n_slices
    n_workers = w_count if w_count < n_tasks else n_tasks

    max_task_n = min(n, ((n_tiles + n_slices - 1) // n_slices) * _ASSIGN_TILE)
    cap_segs = max(8, max_task_n * 2)
    cap_ties = max(16, max_task_n * 4)

    t_seg_off = np.zeros((n_tasks, max_task_n + 1), dtype=np.int32)
    t_bstart = np.empty((n_tasks, cap_segs), dtype=np.int32)
    t_bstop = np.empty((n_tasks, cap_segs), dtype=np.int32)
    t_a = np.empty((n_tasks, cap_segs), dtype=np.int16)
    t_b = np.empty((n_tasks, cap_segs), dtype=np.int16)
    t_cat = np.empty((n_tasks, cap_segs), dtype=np.int8)
    t_tie_off = np.zeros((n_tasks, cap_segs + 1), dtype=np.int64)
    t_tie_st = np.empty((n_tasks, cap_ties), dtype=np.int32)
    t_n_segs = np.zeros(n_tasks, dtype=np.int32)
    t_n_ties = np.zeros(n_tasks, dtype=np.int64)
    t_overflow = np.zeros(n_tasks, dtype=np.bool_)
    t_hits = np.zeros(n_tasks, dtype=np.int64)
    t_act = np.zeros(n_tasks, dtype=np.int64)

    b_alloc, k_alloc = max(1, n_bins), max(1, k)
    for w in prange(n_workers):
        tile_ws, scratch, seg_tmp = _alloc_worker_scratch(n_states, b_alloc, k_alloc, np.int64(max_u))
        for t in range(w, n_tasks, n_workers):
            p = t // n_slices
            sl = t % n_slices
            s_lo = ((sl * n_tiles) // n_slices) * _ASSIGN_TILE
            s_hi = min(n, (((sl + 1) * n_tiles) // n_slices) * _ASSIGN_TILE)
            panel = _PanelData(all_row_slots[p], all_pair_slots[p], batch[p])
            unique = _UniqueSlots(p_u_offsets[p], p_u_slots[p], p_local_id[p])
            summary = _SummaryOut(assignments[p], per_sample_cost[p], unknown_slots[p], unknown_float[p], summary_mask[p])
            rle_out = _RleOut(
                t_seg_off[t], t_bstart[t], t_bstop[t], t_a[t], t_b[t], t_cat[t],
                t_tie_off[t], t_tie_st[t], np.int64(cap_segs), np.int64(cap_ties),
            )
            ns, nt, hits, act, ov = _assign_range_core(
                np.int64(s_lo), np.int64(s_hi), block, panel, unique, tile_ws, scratch, seg_tmp, summary, rle_out
            )
            t_n_segs[t], t_n_ties[t], t_overflow[t], t_hits[t], t_act[t] = ns, nt, ov, hits, act

    task_local_seg = np.zeros(n_tasks, dtype=np.int32)
    task_local_tie = np.zeros(n_tasks, dtype=np.int64)
    cert_hits = 0
    active_cnt = 0
    for p in range(b_count):
        p_segs = 0
        p_ties = 0
        for sl in range(n_slices):
            t = p * n_slices + sl
            task_local_seg[t] = p_segs
            task_local_tie[t] = p_ties
            p_segs += int(t_n_segs[t])
            p_ties += int(t_n_ties[t])
            cert_hits += int(t_hits[t])
            active_cnt += int(t_act[t])
        panel_seg_ptr[p + 1] = panel_seg_ptr[p] + p_segs
        panel_tie_ptr[p + 1] = panel_tie_ptr[p] + p_ties
        all_seg_offsets[p, n] = p_segs

    total_segs = int(panel_seg_ptr[b_count])
    total_ties = int(panel_tie_ptr[b_count])
    all_seg_bstart = np.empty(total_segs, dtype=np.int32)
    all_seg_bstop = np.empty(total_segs, dtype=np.int32)
    all_seg_a = np.empty(total_segs, dtype=np.int16)
    all_seg_b = np.empty(total_segs, dtype=np.int16)
    all_seg_cat = np.empty(total_segs, dtype=np.int8)
    all_tie_offsets = np.zeros(total_segs + b_count, dtype=np.int64)
    all_tie_states = np.empty(total_ties, dtype=np.int32)

    for w in prange(n_workers):
        for t in range(w, n_tasks, n_workers):
            p = t // n_slices
            sl = t % n_slices
            s_lo = ((sl * n_tiles) // n_slices) * _ASSIGN_TILE
            s_hi = min(n, (((sl + 1) * n_tiles) // n_slices) * _ASSIGN_TILE)
            ns, nt = int(t_n_segs[t]), int(t_n_ties[t])
            l_seg, l_tie = int(task_local_seg[t]), int(task_local_tie[t])
            dst_seg = int(panel_seg_ptr[p]) + l_seg
            dst_tie = int(panel_tie_ptr[p]) + l_tie
            dst_to = int(panel_seg_ptr[p]) + p + l_seg
            if not t_overflow[t]:
                for s in range(s_lo, s_hi):
                    all_seg_offsets[p, s] = l_seg + t_seg_off[t, s - s_lo]
                for i in range(ns):
                    all_seg_bstart[dst_seg + i] = t_bstart[t, i]
                    all_seg_bstop[dst_seg + i] = t_bstop[t, i]
                    all_seg_a[dst_seg + i] = t_a[t, i]
                    all_seg_b[dst_seg + i] = t_b[t, i]
                    all_seg_cat[dst_seg + i] = t_cat[t, i]
                    all_tie_offsets[dst_to + i + 1] = l_tie + t_tie_off[t, i + 1]
                for j in range(nt):
                    all_tie_states[dst_tie + j] = t_tie_st[t, j]
            else:
                for s in range(s_lo, s_hi):
                    for st in range(n_states):
                        summary_mask[p, s, st] = 0
                tmp_seg_off = np.empty((s_hi - s_lo) + 1, dtype=np.int32)
                tmp_tie_off = np.zeros(ns + 1, dtype=np.int64)
                tile_ws, scratch, seg_tmp = _alloc_worker_scratch(n_states, b_alloc, k_alloc, np.int64(max_u))
                panel = _PanelData(all_row_slots[p], all_pair_slots[p], batch[p])
                unique = _UniqueSlots(p_u_offsets[p], p_u_slots[p], p_local_id[p])
                summary = _SummaryOut(assignments[p], per_sample_cost[p], unknown_slots[p], unknown_float[p], summary_mask[p])
                rle_out = _RleOut(
                    tmp_seg_off, all_seg_bstart[dst_seg : dst_seg + ns], all_seg_bstop[dst_seg : dst_seg + ns],
                    all_seg_a[dst_seg : dst_seg + ns], all_seg_b[dst_seg : dst_seg + ns],
                    all_seg_cat[dst_seg : dst_seg + ns], tmp_tie_off, all_tie_states[dst_tie : dst_tie + nt],
                    np.int64(ns), np.int64(nt),
                )
                _assign_range_core(
                    np.int64(s_lo), np.int64(s_hi), block, panel, unique, tile_ws, scratch, seg_tmp, summary, rle_out
                )
                for s in range(s_lo, s_hi):
                    all_seg_offsets[p, s] = l_seg + tmp_seg_off[s - s_lo]
                for i in range(ns):
                    all_tie_offsets[dst_to + i + 1] = l_tie + tmp_tie_off[i + 1]

    return (
        assignments, per_sample_cost, unknown_slots, summary_mask, unknown_float,
        panel_seg_ptr, panel_tie_ptr, all_seg_offsets, all_seg_bstart, all_seg_bstop,
        all_seg_a, all_seg_b, all_seg_cat, all_tie_offsets, all_tie_states, cert_hits, active_cnt,
    )


def _emission_mode(workspace: FixedKWorkspace) -> int:
    if workspace.all_unit:
        return 0 if workspace.one_chunk_per_bin else 1
    return 2 if workspace.one_chunk_per_bin else 3


def _build_bin_assignments(
    workspace: FixedKWorkspace,
    k: int,
    seg_offsets: np.ndarray,
    seg_bstart: np.ndarray,
    seg_bstop: np.ndarray,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    seg_cat: np.ndarray,
    tie_offsets: np.ndarray,
    tie_states: np.ndarray,
    unknown_float: np.ndarray,
) -> BinAssignments:
    for arr in (seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, seg_cat, tie_offsets, tie_states, unknown_float):
        arr.setflags(write=False)
    return BinAssignments(
        k=int(k),
        n_samples=workspace.samples,
        n_bins=workspace.n_bins,
        bin_starts=workspace.bin_starts,
        bin_stops=workspace.bin_stops,
        seg_offsets=seg_offsets,
        seg_bstart=seg_bstart,
        seg_bstop=seg_bstop,
        seg_a=seg_a,
        seg_b=seg_b,
        seg_cat=seg_cat,
        tie_offsets=tie_offsets,
        tie_states=tie_states,
        unknown_float=unknown_float,
    )


def assign_from_slots(
    workspace: FixedKWorkspace,
    haplotypes: np.ndarray,
    row_slots: np.ndarray,
    pair_slots: np.ndarray,
    *,
    parallel: bool | None = None,
    slots_transposed: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, BinAssignments]:
    """Run the Option 4B + H4 A-step from already-populated chunk slots."""
    h = np.ascontiguousarray(haplotypes, dtype=np.int64)
    if not h.flags.writeable:
        h = h.copy()
    if workspace.all_unit:
        row_slots_t = _EMPTY_SLOTS
        pair_slots_t = _EMPTY_SLOTS
    elif slots_transposed:
        row_slots_t = np.ascontiguousarray(row_slots, dtype=np.int32)
        pair_slots_t = np.ascontiguousarray(pair_slots, dtype=np.int32)
    else:
        row_slots_t = np.ascontiguousarray(row_slots.T, dtype=np.int32)
        pair_slots_t = np.ascontiguousarray(pair_slots.T, dtype=np.int32)
    if not row_slots_t.flags.writeable:
        row_slots_t = row_slots_t.copy()
    if not pair_slots_t.flags.writeable:
        pair_slots_t = pair_slots_t.copy()
    k = h.shape[0]
    first, second = pair_indices(k)
    penalties = workspace.edge_penalties(k)
    em_mode = _emission_mode(workspace)
    tables = workspace.patterns
    d_tab = _EMPTY_TABLE if workspace.all_unit else tables.diff1_table
    w_tab = _EMPTY_TABLE if workspace.all_unit else tables.w_table
    k_tab = _EMPTY_TABLE if workspace.all_unit else tables.kw_diff_table
    threads = workspace.threads
    use_parallel = (threads > 1) if parallel is None else bool(parallel)

    if not use_parallel:
        (
            assignments,
            cost,
            unknown_slots,
            mask,
            unknown_float,
            seg_offsets,
            seg_bstart,
            seg_bstop,
            seg_a,
            seg_b,
            seg_cat,
            tie_offsets,
            tie_states,
            cert_hits,
            active_cnt,
        ) = assign_serial(
            em_mode,
            workspace.log_probs,
            workspace.unknown_cost_by_sample,
            workspace.c0b,
            workspace.kw_cb,
            workspace.ww_bin_emissions,
            d_tab,
            w_tab,
            k_tab,
            row_slots_t,
            pair_slots_t,
            workspace.bin_starts,
            workspace.bin_stops,
            workspace.bin_chunk_starts,
            workspace.bin_chunk_stops,
            h,
            first,
            second,
            penalties,
            workspace.unknown_entry(k),
            k,
            workspace.a_policy.quantum(),
            workspace.uninformative,
            workspace.obs_bin_counts,
        )
    else:
        workers = max(1, int(threads))
        (
            all_assignments,
            all_cost,
            all_unknown_slots,
            all_mask,
            all_unknown_float,
            _panel_seg_ptr,
            _panel_tie_ptr,
            all_seg_offsets,
            seg_bstart,
            seg_bstop,
            seg_a,
            seg_b,
            seg_cat,
            tie_offsets,
            tie_states,
            cert_hits,
            active_cnt,
        ) = assign_batch_parallel(
            em_mode,
            workspace.log_probs,
            workspace.unknown_cost_by_sample,
            workspace.c0b,
            workspace.kw_cb,
            workspace.ww_bin_emissions,
            d_tab,
            w_tab,
            k_tab,
            row_slots_t[None, :, :],
            pair_slots_t[None, :, :],
            workspace.bin_starts,
            workspace.bin_stops,
            workspace.bin_chunk_starts,
            workspace.bin_chunk_stops,
            h[None, :, :],
            first,
            second,
            penalties,
            workspace.unknown_entry(k),
            k,
            workspace.a_policy.quantum(),
            workspace.uninformative,
            workspace.obs_bin_counts,
            workers,
        )
        assignments = all_assignments[0]
        cost = all_cost[0]
        unknown_slots = all_unknown_slots[0]
        mask = all_mask[0]
        unknown_float = all_unknown_float[0]
        seg_offsets = all_seg_offsets[0]

    workspace.fit_schedule_counts["cert_hits"] += int(cert_hits)
    workspace.fit_schedule_counts["cert_total"] += int(active_cnt)
    bin_rle = _build_bin_assignments(
        workspace,
        k,
        seg_offsets,
        seg_bstart,
        seg_bstop,
        seg_a,
        seg_b,
        seg_cat,
        tie_offsets,
        tie_states,
        unknown_float,
    )
    return assignments, cost, unknown_slots, mask, bin_rle


def assign(
    workspace: FixedKWorkspace,
    haplotypes: np.ndarray,
    *,
    with_ties: bool = False,
    with_bins: bool = False,
):
    """The switch-aware A step of a panel.

    Returns ``(assignments, cost, unknown_slots)``; appends ``summary_mask`` when ``with_ties``
    and ``BinAssignments`` when ``with_bins``. Samples without any observed site are set to
    (U, U) with cost 0.0 and ``unknown_float = 0.0``.
    """
    h = np.ascontiguousarray(haplotypes, dtype=np.int64)
    if not h.flags.writeable:
        h = h.copy()
    k = h.shape[0]
    first, second = pair_indices(k)
    if workspace.all_unit:
        row_slots = _EMPTY_SLOTS
        pair_slots = _EMPTY_SLOTS
    else:
        row_patterns, pair_patterns = chunk_patterns(
            h, first, second, workspace.chunk_starts, workspace.chunk_stops
        )
        tables = workspace.patterns
        row_slots = tables.slots(row_patterns)
        pair_slots = tables.slots(pair_patterns)
    assignments, cost, unknown_slots, mask, bin_rle = assign_from_slots(workspace, h, row_slots, pair_slots)
    out: list[object] = [assignments, cost, unknown_slots]
    if with_ties:
        out.append(mask)
    if with_bins:
        out.append(bin_rle)
    return tuple(out)


@kernel(
    overloads=(
        "i64*3, b, i64, f64[3]:ro, f64[3]:ro, f64[2]:ro*3, f64[2]*3, i32[2]*2, i32[1]*2, i16[2], i64,"
        " i64[1]:ro*4, i64[2], i64[1]:ro*2, f64*2, i64, f64, b[1]:ro, f64[2]"
    ),
    cache=True,
    nogil=True,
)
def _death_drop_costs_worker(
    worker, n_workers, n_tiles, use_tiled,
    em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
    d_tab, w_tab, k_tab, row_slots, pair_slots,
    u_offsets, u_slots, local_id, max_u,
    bin_starts, bin_stops, bin_cstart, bin_cstop, haplotypes, first, second,
    min_pen, unknown_entry_prev, k, tie, uninformative, tile_totals,
):
    """Per-worker tiled evaluation of single-row deletion pre-screen NLLs across contiguous tiles."""
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    st_uu = n_pairs + k
    add_prev = unknown_entry_prev if unknown_entry_prev >= 0.0 else 0.0
    drop_prev = -unknown_entry_prev if unknown_entry_prev < 0.0 else 0.0
    inv_bins = 1.0 / float(n_bins)
    add_b = add_prev * inv_bins
    drop_b = drop_prev * inv_bins

    const_raw = np.empty(n_states, dtype=np.float64)
    bin_sum = np.empty(k, dtype=np.float64)
    const_best = np.empty(k, dtype=np.float64)
    certified = np.empty(k, dtype=np.bool_)

    if use_tiled:
        u_buf = np.empty((max_u, _ASSIGN_TILE), dtype=np.float64)
        t_f_d1 = np.empty((k, _ASSIGN_TILE), dtype=np.float64)
        t_em_keep = np.empty((n_bins if n_bins > 1 else 1, n_states, _ASSIGN_TILE), dtype=np.float64)
        t_const_tot = np.empty((n_states, _ASSIGN_TILE), dtype=np.float64)
        t_m_all = np.empty(_ASSIGN_TILE, dtype=np.float64)
        t_mb = np.empty(_ASSIGN_TILE, dtype=np.float64)
        em = np.empty((1, 1), dtype=np.float64)
        f_d1 = np.empty(1, dtype=np.float64)
        h_col = np.empty(1, dtype=np.int64)
    else:
        u_buf = np.empty((1, 1), dtype=np.float64)
        t_f_d1 = np.empty((1, 1), dtype=np.float64)
        t_em_keep = np.empty((1, 1, 1), dtype=np.float64)
        t_const_tot = np.empty((1, 1), dtype=np.float64)
        t_m_all = np.empty(1, dtype=np.float64)
        t_mb = np.empty(1, dtype=np.float64)
        em = np.empty((n_bins, n_states), dtype=np.float64)
        f_d1 = np.empty(k, dtype=np.float64)
        h_col = np.empty(k, dtype=np.int64)

    t_lo = (worker * n_tiles) // n_workers
    t_hi = ((worker + 1) * n_tiles) // n_workers
    for tile in range(t_lo, t_hi):
        s0 = tile * _ASSIGN_TILE
        s_len = _ASSIGN_TILE if s0 + _ASSIGN_TILE <= n else n - s0
        if use_tiled:
            any_inf = False
            for u in range(s_len):
                if not uninformative[s0 + u]:
                    any_inf = True
                    break
            if not any_inf:
                continue
            for st in range(n_states):
                for u in range(s_len):
                    t_const_tot[st, u] = 0.0
            for u in range(s_len):
                t_m_all[u] = 0.0
            for b in range(n_bins):
                em_t = t_em_keep[b] if n_bins > 1 else t_em_keep[0]
                cs = bin_cstart[b]
                ce = bin_cstop[b]
                for row in range(k):
                    st_ku = n_pairs + row
                    for u in range(s_len):
                        t_f_d1[row, u] = 0.0
                        em_t[st_ku, u] = kw_cb[s0 + u, b]
                    for c in range(cs, ce):
                        sl = row_slots[c, row]
                        if sl != 0:
                            d_row = d_tab[sl]
                            k_row = k_tab[sl]
                            for u in range(s_len):
                                s = s0 + u
                                t_f_d1[row, u] += d_row[s]
                                em_t[st_ku, u] += k_row[s]
                for p in range(n_pairs):
                    fi = first[p]
                    fj = second[p]
                    for u in range(s_len):
                        em_t[p, u] = c0b[s0 + u, b] + (t_f_d1[fi, u] + t_f_d1[fj, u])
                for c in range(cs, ce):
                    uo0 = u_offsets[c]
                    uo1 = u_offsets[c + 1]
                    for idx in range(uo1 - uo0):
                        w_row = w_tab[u_slots[uo0 + idx]]
                        for u in range(s_len):
                            u_buf[idx, u] = w_row[s0 + u]
                    lid = local_id[c]
                    for p in range(n_pairs):
                        li = lid[p]
                        if li >= 0:
                            for u in range(s_len):
                                em_t[p, u] += u_buf[li, u]
                for u in range(s_len):
                    em_t[st_uu, u] = ww_b[s0 + u, b]
                for u in range(s_len):
                    mb = em_t[0, u]
                    t_const_tot[0, u] += mb
                    t_mb[u] = mb
                for st in range(1, n_states):
                    for u in range(s_len):
                        v = em_t[st, u]
                        t_const_tot[st, u] += v
                        if v > t_mb[u]:
                            t_mb[u] = v
                for u in range(s_len):
                    t_m_all[u] += t_mb[u]
        for u in range(s_len):
            s = s0 + u
            if uninformative[s]:
                continue
            if use_tiled:
                for st in range(n_states):
                    const_raw[st] = t_const_tot[st, u]
                m_all = t_m_all[u]
            else:
                _fill_emissions_sample(
                    s, em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
                    d_tab, w_tab, k_tab, row_slots, pair_slots,
                    bin_starts, bin_stops, bin_cstart, bin_cstop, haplotypes, first, second, k, f_d1, h_col, em,
                )
                for st in range(n_states):
                    const_raw[st] = 0.0
                m_all = 0.0
                for b in range(n_bins):
                    em_b = em[b]
                    mb = em_b[0]
                    const_raw[0] += mb
                    for st in range(1, n_states):
                        v = em_b[st]
                        const_raw[st] += v
                        if v > mb:
                            mb = v
                    m_all += mb
            kk1 = -np.inf
            ka = 0
            kb = 0
            for p in range(n_pairs):
                v = const_raw[p]
                if v > kk1:
                    kk1 = v
                    ka = int(first[p])
                    kb = int(second[p])
            kk_no_a = -np.inf
            kk_no_b = -np.inf
            for p in range(n_pairs):
                a = int(first[p])
                b_idx = int(second[p])
                v = const_raw[p]
                if a != ka and b_idx != ka and v > kk_no_a:
                    kk_no_a = v
                if kb != ka and a != kb and b_idx != kb and v > kk_no_b:
                    kk_no_b = v
            if kb == ka:
                kk_no_b = kk_no_a
            ku1 = -np.inf
            ku2 = -np.inf
            ku_idx1 = 0
            for r in range(k):
                v = const_raw[n_pairs + r]
                if v > ku1:
                    ku2 = ku1
                    ku1 = v
                    ku_idx1 = r
                elif v > ku2:
                    ku2 = v
            # A deleted row can be the sole reason the parent admits a constant path. The
            # unrestricted emission maxima remain an upper bound for every subset. Test that
            # bound against each surviving constant optimum, with the K-1 transition costs.
            need_bins = False
            uu_prev = const_raw[st_uu] - 2.0 * add_prev
            for r in range(k):
                best = (kk_no_a if r == ka else (kk_no_b if r == kb else kk1)) - 2.0 * drop_prev
                cand_ku = (ku2 if r == ku_idx1 else ku1) - (add_prev + drop_prev)
                if cand_ku > best:
                    best = cand_ku
                if uu_prev > best:
                    best = uu_prev
                const_best[r] = best
                certified[r] = _is_const_certified(n_bins, min_pen, best, m_all, tie)
                if not certified[r]:
                    need_bins = True
            if need_bins:
                for r in range(k):
                    bin_sum[r] = 0.0
                for b in range(n_bins):
                    b_kk1 = -np.inf
                    b_ka = 0
                    b_kb = 0
                    for p in range(n_pairs):
                        v = t_em_keep[b, p, u] if use_tiled else em[b, p]
                        if v > b_kk1:
                            b_kk1 = v
                            b_ka = int(first[p])
                            b_kb = int(second[p])
                    b_no_a = -np.inf
                    b_no_b = -np.inf
                    for p in range(n_pairs):
                        a = int(first[p])
                        b_idx = int(second[p])
                        v = t_em_keep[b, p, u] if use_tiled else em[b, p]
                        if a != b_ka and b_idx != b_ka and v > b_no_a:
                            b_no_a = v
                        if b_kb != b_ka and a != b_kb and b_idx != b_kb and v > b_no_b:
                            b_no_b = v
                    if b_kb == b_ka:
                        b_no_b = b_no_a
                    b_ku1 = -np.inf
                    b_ku2 = -np.inf
                    b_ku_i = 0
                    for r in range(k):
                        v = t_em_keep[b, n_pairs + r, u] if use_tiled else em[b, n_pairs + r]
                        if v > b_ku1:
                            b_ku2 = b_ku1
                            b_ku1 = v
                            b_ku_i = r
                        elif v > b_ku2:
                            b_ku2 = v
                    b_uu = (t_em_keep[b, st_uu, u] if use_tiled else em[b, st_uu]) - 2.0 * add_b
                    for r in range(k):
                        best = (b_no_a if r == b_ka else (b_no_b if r == b_kb else b_kk1)) - 2.0 * drop_b
                        cand_ku = (b_ku2 if r == b_ku_i else b_ku1) - (add_b + drop_b)
                        if cand_ku > best:
                            best = cand_ku
                        if b_uu > best:
                            best = b_uu
                        bin_sum[r] += best
            for r in range(k):
                best = const_best[r]
                if certified[r]:
                    tile_totals[tile, r] -= best
                else:
                    # Continuous across the certification boundary (D04-11): whenever certified[r] holds,
                    # bin_sum[r] <= m_all < best + min_pen - tie so (bin_sum[r] - min_pen) - best < 0.
                    excess = (bin_sum[r] - min_pen) - best
                    if excess > 0.0 and math.isfinite(best) and math.isfinite(min_pen):
                        tile_totals[tile, r] -= best + 0.5 * excess
                    else:
                        tile_totals[tile, r] -= best


@kernel(
    overloads=(
        "i64, f64[3]:ro, f64[3]:ro, f64[2]:ro*3, f64[2]*3, i32[2], i32[2],"
        " i64[1]:ro*4, i64[2], i64[1]:ro, i64[1]:ro, f64*2, i64, f64, b[1]:ro, i64"
    ),
    parallel=True,
    cache=True,
    nogil=True,
)
def _death_drop_costs_kernel(
    em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
    d_tab, w_tab, k_tab, row_slots, pair_slots,
    bin_starts, bin_stops, bin_cstart, bin_cstop, haplotypes, first, second,
    min_pen, unknown_entry_prev, k, tie, uninformative, workers,
):
    """O(N B_hmm K^2) simultaneous pre-screen NLLs for all K single-row deletions.

    Exact (K-1)-row constant-path NLL for non-switching certified samples, and the symmetric
    midpoint of the constant-path and per-bin zero-switch-penalty (K-1)-row bounds for switching
    samples. Parallelized across 32-sample tiles with deterministic tile-order reduction so outputs
    are invariant to thread count, row permutation, 0/1 swap, and chromosome mirror.
    """
    totals = np.zeros(k, dtype=np.float64)
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    if n == 0 or n_bins == 0 or k < 2:
        return totals
    n_pairs = len(first)
    use_tiled = (em_mode >= 2) and (n_bins > 0) and (k > 0)
    if use_tiled:
        n_chunks = pair_slots.shape[0]
        max_sl = 0
        for c in range(n_chunks):
            for p in range(n_pairs):
                sl = pair_slots[c, p]
                if sl > max_sl:
                    max_sl = sl
        slot_to_local = np.empty(max_sl + 1, dtype=np.int32)
        stamp = np.zeros(max_sl + 1, dtype=np.int32)
        u_offsets = np.zeros(n_chunks + 1, dtype=np.int32)
        u_slots = np.empty(max(1, n_chunks * n_pairs), dtype=np.int32)
        local_id = np.empty((n_chunks, n_pairs), dtype=np.int16)
        max_u, _ = _fill_chunk_unique_slots(
            pair_slots, u_offsets, u_slots, local_id, slot_to_local, stamp, np.int64(0)
        )
    else:
        u_offsets = np.zeros(1, dtype=np.int32)
        u_slots = np.zeros(1, dtype=np.int32)
        local_id = np.zeros((1, 1), dtype=np.int16)
        max_u = np.int64(1)

    n_tiles = (n + _ASSIGN_TILE - 1) // _ASSIGN_TILE
    w_count = workers if workers > 1 else 1
    n_workers = w_count if w_count < n_tiles else n_tiles
    tile_totals = np.zeros((n_tiles, k), dtype=np.float64)
    if n_workers > 1:
        for w in prange(n_workers):
            _death_drop_costs_worker(
                np.int64(w), np.int64(n_workers), np.int64(n_tiles), np.bool_(use_tiled),
                em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
                d_tab, w_tab, k_tab, row_slots, pair_slots,
                u_offsets, u_slots, local_id, np.int64(max_u),
                bin_starts, bin_stops, bin_cstart, bin_cstop, haplotypes, first, second,
                min_pen, unknown_entry_prev, k, tie, uninformative, tile_totals,
            )
    else:
        _death_drop_costs_worker(
            np.int64(0), np.int64(1), np.int64(n_tiles), np.bool_(use_tiled),
            em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
            d_tab, w_tab, k_tab, row_slots, pair_slots,
            u_offsets, u_slots, local_id, np.int64(max_u),
            bin_starts, bin_stops, bin_cstart, bin_cstop, haplotypes, first, second,
            min_pen, unknown_entry_prev, k, tie, uninformative, tile_totals,
        )
    for tile in range(n_tiles):
        for r in range(k):
            totals[r] += tile_totals[tile, r]
    return totals


def death_drop_costs(workspace: FixedKWorkspace, haplotypes: np.ndarray) -> np.ndarray:
    """Simultaneous O(N B_hmm K^2) pre-screen NLLs for deleting each row ``r in 0..K-1``."""
    h = np.ascontiguousarray(haplotypes, dtype=np.int64)
    if not h.flags.writeable:
        h = h.copy()
    k = int(h.shape[0])
    if k < 2:
        return np.zeros(k, dtype=np.float64)
    first, second = pair_indices(k)
    if workspace.all_unit:
        row_slots_t = _EMPTY_SLOTS
        pair_slots_t = _EMPTY_SLOTS
    else:
        row_patterns, pair_patterns = chunk_patterns(
            h, first, second, workspace.chunk_starts, workspace.chunk_stops
        )
        tables = workspace.patterns
        row_slots_t = np.ascontiguousarray(tables.slots(row_patterns).T, dtype=np.int32)
        pair_slots_t = np.ascontiguousarray(tables.slots(pair_patterns).T, dtype=np.int32)
    tables = workspace.patterns
    d_tab = _EMPTY_TABLE if workspace.all_unit else tables.diff1_table
    w_tab = _EMPTY_TABLE if workspace.all_unit else tables.w_table
    k_tab = _EMPTY_TABLE if workspace.all_unit else tables.kw_diff_table
    penalties = workspace.edge_penalties(k - 1)
    min_pen = float(np.min(penalties)) if len(penalties) > 0 else float("inf")
    workers = max(1, int(workspace.threads))
    return _death_drop_costs_kernel(
        _emission_mode(workspace),
        workspace.log_probs,
        workspace.unknown_cost_by_sample,
        workspace.c0b,
        workspace.kw_cb,
        workspace.ww_bin_emissions,
        d_tab,
        w_tab,
        k_tab,
        row_slots_t,
        pair_slots_t,
        workspace.bin_starts,
        workspace.bin_stops,
        workspace.bin_chunk_starts,
        workspace.bin_chunk_stops,
        h,
        first,
        second,
        min_pen,
        float(workspace.unknown_entry(k - 1)),
        k,
        float(workspace.a_policy.quantum()),
        workspace.uninformative,
        workers,
    )


def tie_mask(workspace: FixedKWorkspace, haplotypes: np.ndarray) -> np.ndarray:
    """uint8[N, states] summary winning-category membership of a panel."""
    return assign(workspace, haplotypes, with_ties=True)[3]


__all__ = [
    "assign",
    "assign_from_slots",
    "assign_batch_parallel",
    "death_drop_costs",
    "tie_mask",
    "pair_indices",
    "chunk_patterns",
    "band_meet",
    "soft_band_responsibilities",
    "meet_pairs",
    "assign_serial",
]
