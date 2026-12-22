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
    viterbi_12_fwd_excluding as _viterbi_12_fwd_excluding,
    viterbi_12_witness,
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
    [
        "seg_offsets", "seg_bstart", "seg_bstop", "seg_a", "seg_b", "seg_cat",
        "tie_offsets", "tie_states", "cap_segs", "cap_ties", "allow_grow",
    ],
)


_CoreTileData = namedtuple(
    "_CoreTileData",
    [
        "c_v", "c_is_cert", "c_valid", "c_mask_tied", "c_m_bin", "c_max_alpha", "c_max_ebeta",
        "c_asg", "c_cost", "c_unk_slots", "c_unk_float", "c_mask",
        "c_seg_off", "c_bstart", "c_bstop", "c_a", "c_b", "c_cat", "c_tie_off", "c_tie_st",
        "c_cap_segs", "c_cap_ties",
    ],
)
_PanelMaps = namedtuple(
    "_PanelMaps",
    ["row_inverse", "pair_inverse", "panel_group", "panel_d_pairs", "panel_d_row", "panel_c_row_map", "panel_c_st_map"],
)


def _nt(cls, spec: str):
    return types.NamedTuple(sigs(spec)[0], cls)


_OVERLOADS = overload_table(
    {
        "_write_uninformative": "i64*3, SUMMARY",
        "_write_certified_summary": "i64*3, f64*2, f64[1], i64[1]:ro*2, SUMMARY",
        "_assign_sample_rle": "i64, BLOCK, PANEL, SCRATCH, SEG_TMP, SUMMARY",
        "_assign_range_core": "i64*2, BLOCK, PANEL, UNIQUE, TILE_WS, SCRATCH, SEG_TMP, SUMMARY, RLE_OUT",
        "_eval_core_group_tile": (
            "i64*3, BLOCK, PANEL, i64[1], i64[1], f64[3]*2, SCRATCH, SEG_TMP, CORE_TILE"
        ),
        "_eval_panel_tile_shared": (
            "i64*3, BLOCK, PANEL, MAPS, f64[3]*2, CORE_TILE, SCRATCH, SEG_TMP, SUMMARY, RLE_OUT, i64*2, b, i64*3"
        ),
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
    RLE_OUT=_nt(_RleOut, "i32[1]*3, i16[1]*2, i8[1], i64[1], i32[1], i64*2, b"),
    CORE_TILE=_nt(
        _CoreTileData,
        "f64[2], b[2]*3, f64[3]*3, i64[3], f64[2], i64[2], f64[2], u8[3], i32[2]*3, i16[2]*2, i8[2], i64[2], i32[2], i64*2",
    ),
    MAPS=_nt(_PanelMaps, "i64[2]*2, i64[1], i64[2], i64[1], i16[2], i32[2]"),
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


@kernel(overloads="f64*3", cache=True, inline="always", nogil=True)
def _soft_unknown_from_cats(c0, c1, c2):
    """Smooth expected unknown copy count in [0, 2] from precomputed category minima (c0, c1, c2) (D04-36)."""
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


@kernel(overloads="f64[1], i64*2", cache=True, inline="always", nogil=True)
def _soft_unknown_copies(costs, n_pairs, k):
    """Smooth expected unknown copy count in [0, 2] from per-category minima (c0, c1, c2) (D04-36)."""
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
    return _soft_unknown_from_cats(c0, c1, c2)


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


@kernel(overloads="i64*2", cache=True, inline="always", nogil=True)
def _adaptive_tile_width(b_alloc, n_states):
    """Tile width in [4, _ASSIGN_TILE] keeping t_em_keep inside _ASSIGN_KEEP_BYTES whenever >= 4 samples fit."""
    denom = 8 * b_alloc * n_states
    if denom <= 0:
        return _ASSIGN_TILE
    max_w = _ASSIGN_KEEP_BYTES // denom
    if max_w >= _ASSIGN_TILE:
        return _ASSIGN_TILE
    if max_w >= 4:
        return (max_w // 4) * 4
    return _ASSIGN_TILE


@kernel(overloads="i64*4", cache=True, nogil=True)
def _alloc_worker_scratch(n_states, b_alloc, k_alloc, max_u):
    """Allocate one worker's reusable tiled, Viterbi-FB, and per-sample segment scratch bundles."""
    tile_w = _adaptive_tile_width(b_alloc, n_states)
    keep_bins = b_alloc if 8 * b_alloc * n_states * tile_w <= _ASSIGN_KEEP_BYTES else 0
    tile_ws = _TileScratch(
        np.empty((max_u, _ASSIGN_TILE), dtype=np.float64),
        np.empty((k_alloc, _ASSIGN_TILE), dtype=np.float64),
        np.empty((n_states, _ASSIGN_TILE), dtype=np.float64),
        np.empty((n_states, _ASSIGN_TILE), dtype=np.float64),
        np.empty(_ASSIGN_TILE, dtype=np.float64),
        np.empty((keep_bins, n_states, tile_w), dtype=np.float64),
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
        np.bool_(True),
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

    st_uu = n_pairs + k
    for b in range(n_bins):
        a_b = alpha[b]
        b_b = beta[b]
        c0 = np.inf
        c0_2 = np.inf
        st0 = 0
        for st in range(n_pairs):
            c_st = -(a_b[st] + b_b[st])
            if c_st < c0:
                c0_2 = c0
                c0 = c_st
                st0 = st
            elif c_st < c0_2:
                c0_2 = c_st
        c1 = np.inf
        c1_2 = np.inf
        st1 = n_pairs
        for st in range(n_pairs, st_uu):
            c_st = -(a_b[st] + b_b[st])
            if c_st < c1:
                c1_2 = c1
                c1 = c_st
                st1 = st
            elif c_st < c1_2:
                c1_2 = c_st
        c2 = -(a_b[st_uu] + b_b[st_uu])
        min_bc = c0
        if c1 < min_bc:
            min_bc = c1
        if c2 < min_bc:
            min_bc = c2
        bin_thr = thr if thr >= min_bc else min_bc
        if c0 <= bin_thr:
            cat = 0
            if c0_2 > bin_thr:
                tied = 1
                a0 = int(first[st0])
                a1 = int(second[st0])
            else:
                tied = 0
                a0 = k
                a1 = k
                for st in range(n_pairs):
                    if -(a_b[st] + b_b[st]) <= bin_thr:
                        cur_ties[tied] = st
                        c = int(first[st])
                        d = int(second[st])
                        if tied == 0:
                            a0 = c
                            a1 = d
                        else:
                            a0, a1 = meet_pairs(a0, a1, c, d, k)
                        tied += 1
        elif c1 <= bin_thr:
            cat = 1
            if c1_2 > bin_thr:
                tied = 1
                a0 = st1 - n_pairs
                a1 = k
            else:
                tied = 0
                a0 = k
                a1 = k
                for st in range(n_pairs, st_uu):
                    if -(a_b[st] + b_b[st]) <= bin_thr:
                        cur_ties[tied] = st
                        c = st - n_pairs
                        if tied == 0:
                            a0 = c
                            a1 = k
                        else:
                            a0, a1 = meet_pairs(a0, a1, c, k, k)
                        tied += 1
        else:
            cat = 2
            a0 = k
            a1 = k
            tied = 1
        nb_obs = obs_bin_counts[s, b]
        obs_tot += nb_obs
        hard_unk += nb_obs * cat
        obs_unk += float(nb_obs) * _soft_unknown_from_cats(c0, c1, c2)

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
    """Evaluate samples [s_lo, s_hi) of one panel via adaptive-tile unique-slot streaming + exact fallback."""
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
        tie_offsets, tie_states, cap_segs, cap_ties, allow_grow,
    ) = rle_out

    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    st_uu = n_pairs + k
    add_pen = block.unknown_entry if block.unknown_entry >= 0.0 else 0.0
    drop_pen = -block.unknown_entry if block.unknown_entry < 0.0 else 0.0
    use_tiled = (em_mode >= 2) and (n_bins > 0) and (k > 0)
    keep_em = use_tiled and t_em_keep.shape[0] >= n_bins
    tile_w = t_em_keep.shape[2] if keep_em else _ASSIGN_TILE

    if len(tie_offsets) > 0:
        tie_offsets[0] = 0
    seg_cnt = np.int64(0)
    tie_len = np.int64(0)
    cert_hits = np.int64(0)
    active_cnt = np.int64(0)
    overflowed = False
    first_ov_s = np.int64(s_hi)
    ov_seg_cnt = np.int64(0)
    ov_tie_len = np.int64(0)
    t_mb = np.empty(_ASSIGN_TILE, dtype=np.float64)

    for s0 in range(s_lo, s_hi, tile_w):
        s_len = tile_w if s0 + tile_w <= s_hi else s_hi - s0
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
            seg_offsets[s - s_lo] = np.int32(seg_cnt)
            if use_tiled:
                if uninformative[s]:
                    _write_uninformative(s, k, st_uu, summary)
                    if allow_grow and seg_cnt + 1 > cap_segs:
                        new_cap = max(cap_segs * 2, seg_cnt + 1)
                        nb0 = np.empty(new_cap, dtype=np.int32)
                        nb1 = np.empty(new_cap, dtype=np.int32)
                        na = np.empty(new_cap, dtype=np.int16)
                        nb = np.empty(new_cap, dtype=np.int16)
                        nc = np.empty(new_cap, dtype=np.int8)
                        nto = np.zeros(new_cap + 1, dtype=np.int64)
                        for ii in range(seg_cnt):
                            nb0[ii] = seg_bstart[ii]
                            nb1[ii] = seg_bstop[ii]
                            na[ii] = seg_a[ii]
                            nb[ii] = seg_b[ii]
                            nc[ii] = seg_cat[ii]
                        for ii in range(seg_cnt + 1):
                            nto[ii] = tie_offsets[ii]
                        seg_bstart, seg_bstop, seg_a, seg_b, seg_cat, tie_offsets = nb0, nb1, na, nb, nc, nto
                        cap_segs = new_cap
                    if (not overflowed) and seg_cnt < cap_segs:
                        seg_bstart[seg_cnt] = 0
                        seg_bstop[seg_cnt] = n_bins
                        seg_a[seg_cnt] = np.int16(k)
                        seg_b[seg_cnt] = np.int16(k)
                        seg_cat[seg_cnt] = np.int8(2)
                        tie_offsets[seg_cnt + 1] = tie_len
                    elif not overflowed:
                        overflowed = True
                        first_ov_s = np.int64(s)
                        ov_seg_cnt = seg_cnt
                        ov_tie_len = tie_len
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
                    need_ties = tied if tied > 1 else 0
                    if allow_grow:
                        if seg_cnt + 1 > cap_segs:
                            new_cap = max(cap_segs * 2, seg_cnt + 1)
                            nb0 = np.empty(new_cap, dtype=np.int32)
                            nb1 = np.empty(new_cap, dtype=np.int32)
                            na = np.empty(new_cap, dtype=np.int16)
                            nb = np.empty(new_cap, dtype=np.int16)
                            nc = np.empty(new_cap, dtype=np.int8)
                            nto = np.zeros(new_cap + 1, dtype=np.int64)
                            for ii in range(seg_cnt):
                                nb0[ii] = seg_bstart[ii]
                                nb1[ii] = seg_bstop[ii]
                                na[ii] = seg_a[ii]
                                nb[ii] = seg_b[ii]
                                nc[ii] = seg_cat[ii]
                            for ii in range(seg_cnt + 1):
                                nto[ii] = tie_offsets[ii]
                            seg_bstart, seg_bstop, seg_a, seg_b, seg_cat, tie_offsets = nb0, nb1, na, nb, nc, nto
                            cap_segs = new_cap
                        if tie_len + need_ties > cap_ties:
                            new_tcap = max(cap_ties * 2, tie_len + need_ties)
                            nts = np.empty(new_tcap, dtype=np.int32)
                            for ii in range(tie_len):
                                nts[ii] = tie_states[ii]
                            tie_states = nts
                            cap_ties = new_tcap
                    if (not overflowed) and seg_cnt + 1 <= cap_segs and tie_len + need_ties <= cap_ties:
                        seg_bstart[seg_cnt] = 0
                        seg_bstop[seg_cnt] = n_bins
                        seg_a[seg_cnt] = np.int16(a0)
                        seg_b[seg_cnt] = np.int16(a1)
                        seg_cat[seg_cnt] = np.int8(cat)
                        if tied > 1:
                            for st in range(lo, hi):
                                if sstate_cost[st] <= thr:
                                    tie_states[tie_len] = st
                                    tie_len += 1
                        tie_offsets[seg_cnt + 1] = tie_len
                        seg_cnt += 1
                    else:
                        if not overflowed:
                            overflowed = True
                            first_ov_s = np.int64(s)
                            ov_seg_cnt = seg_cnt
                            ov_tie_len = tie_len
                        seg_cnt += 1
                        tie_len += need_ties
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
            elif use_tiled:
                # Tiled pass already checked uninformative and failed _certifies_assignment: skip redundant cert check.
                _fill_emissions_sample(
                    np.int64(s), em_mode, block.log_probs, block.unknown_cost_by_sample,
                    c0b, kw_cb, ww_b, d_tab, w_tab, k_tab,
                    row_slots_t, panel.pair_slots_t,
                    block.bin_starts, block.bin_stops, bin_cstart, bin_cstop,
                    panel.haplotypes, first, second, k, scratch.f_d1, scratch.h_col, sem,
                )
                n_segs, ch, act, _multi_tied, thr = _assign_sample_switching(
                    np.int64(s), block, panel, scratch, seg_tmp, summary
                )
            else:
                n_segs, ch, act, _multi_tied, thr = _assign_sample_rle(
                    np.int64(s), block, panel, scratch, seg_tmp, summary
                )
            cert_hits += ch
            active_cnt += act
            need_ties = np.int64(0)
            for idx in range(n_segs):
                nt = out_n_ties[idx]
                if nt > 1:
                    need_ties += nt
            if allow_grow:
                if seg_cnt + n_segs > cap_segs:
                    new_cap = max(cap_segs * 2, seg_cnt + n_segs)
                    nb0 = np.empty(new_cap, dtype=np.int32)
                    nb1 = np.empty(new_cap, dtype=np.int32)
                    na = np.empty(new_cap, dtype=np.int16)
                    nb = np.empty(new_cap, dtype=np.int16)
                    nc = np.empty(new_cap, dtype=np.int8)
                    nto = np.zeros(new_cap + 1, dtype=np.int64)
                    for ii in range(seg_cnt):
                        nb0[ii] = seg_bstart[ii]
                        nb1[ii] = seg_bstop[ii]
                        na[ii] = seg_a[ii]
                        nb[ii] = seg_b[ii]
                        nc[ii] = seg_cat[ii]
                    for ii in range(seg_cnt + 1):
                        nto[ii] = tie_offsets[ii]
                    seg_bstart, seg_bstop, seg_a, seg_b, seg_cat, tie_offsets = nb0, nb1, na, nb, nc, nto
                    cap_segs = new_cap
                if tie_len + need_ties > cap_ties:
                    new_tcap = max(cap_ties * 2, tie_len + need_ties)
                    nts = np.empty(new_tcap, dtype=np.int32)
                    for ii in range(tie_len):
                        nts[ii] = tie_states[ii]
                    tie_states = nts
                    cap_ties = new_tcap
            if (not overflowed) and seg_cnt + n_segs <= cap_segs and tie_len + need_ties <= cap_ties:
                for idx in range(n_segs):
                    seg_bstart[seg_cnt] = out_bstart[idx]
                    seg_bstop[seg_cnt] = out_bstop[idx]
                    seg_a[seg_cnt] = out_a[idx]
                    seg_b[seg_cnt] = out_b[idx]
                    seg_cat[seg_cnt] = out_cat[idx]
                    nt = out_n_ties[idx]
                    if nt > 1:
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
                    tie_offsets[seg_cnt + 1] = tie_len
                    seg_cnt += 1
            else:
                if not overflowed:
                    overflowed = True
                    first_ov_s = np.int64(s)
                    ov_seg_cnt = seg_cnt
                    ov_tie_len = tie_len
                seg_cnt += n_segs
                tie_len += need_ties

    seg_offsets[s_hi - s_lo] = np.int32(seg_cnt)
    return (
        seg_cnt, tie_len, cert_hits, active_cnt, overflowed, first_ov_s, ov_seg_cnt, ov_tie_len,
        seg_bstart, seg_bstop, seg_a, seg_b, seg_cat, tie_offsets, tie_states,
    )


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
    """One-thread Option 4B + H4 A-step with adaptive-tile unique-slot streaming and growable RLE buffers."""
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
    rle_out = _alloc_rle_out(seg_offsets, max(64, n * 4), max(64, n * 8))

    (
        seg_cnt, tie_len, cert_hits, active_cnt, _ov, _fov, _os, _ot,
        seg_bstart, seg_bstop, seg_a, seg_b, seg_cat, tie_offsets, tie_states,
    ) = _assign_range_core(
        np.int64(0), np.int64(n), block, panel, unique, tile_ws, scratch, seg_tmp, summary, rle_out
    )

    return (
        summary.assignments, summary.per_sample_cost, summary.unknown_slots,
        summary.summary_mask, summary.unknown_float,
        seg_offsets, seg_bstart[:seg_cnt].copy(), seg_bstop[:seg_cnt].copy(),
        seg_a[:seg_cnt].copy(), seg_b[:seg_cnt].copy(), seg_cat[:seg_cnt].copy(),
        tie_offsets[: seg_cnt + 1].copy(), tie_states[:tie_len].copy(), cert_hits, active_cnt,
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
    # Size initial per-task RLE capacities generously within a bounded 16 MiB total scratch ceiling so switching
    # and high-tie K=30 workloads never overflow; if a massive batch still overflows, only the tail from first_ov_s retries.
    seg_budget_per_s = (8 << 20) // max(1, n_tasks * max_task_n * 21)
    segs_per_s = min(max(1, n_bins), max(4, min(8, seg_budget_per_s)))
    tie_budget_per_s = (8 << 20) // max(1, n_tasks * max_task_n * 4)
    ties_per_s = max(4, min(max(16, 2 * k), tie_budget_per_s))
    cap_segs = max(64, max_task_n * segs_per_s)
    cap_ties = max(64, max_task_n * ties_per_s)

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
    t_first_ov_s = np.zeros(n_tasks, dtype=np.int64)
    t_ov_seg = np.zeros(n_tasks, dtype=np.int64)
    t_ov_tie = np.zeros(n_tasks, dtype=np.int64)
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
                t_tie_off[t], t_tie_st[t], np.int64(cap_segs), np.int64(cap_ties), np.bool_(False),
            )
            ns, nt, hits, act, ov, fov, oseg, otie, _b0, _b1, _sa, _sb, _sc, _to, _ts = _assign_range_core(
                np.int64(s_lo), np.int64(s_hi), block, panel, unique, tile_ws, scratch, seg_tmp, summary, rle_out
            )
            t_n_segs[t], t_n_ties[t], t_overflow[t], t_hits[t], t_act[t] = ns, nt, ov, hits, act
            t_first_ov_s[t], t_ov_seg[t], t_ov_tie[t] = fov, oseg, otie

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
                # Copy the non-overflowed prefix [s_lo, first_ov_s) intact and recompute only [first_ov_s, s_hi).
                fov = int(t_first_ov_s[t])
                oseg = int(t_ov_seg[t])
                otie = int(t_ov_tie[t])
                for s in range(s_lo, fov):
                    all_seg_offsets[p, s] = l_seg + t_seg_off[t, s - s_lo]
                for i in range(oseg):
                    all_seg_bstart[dst_seg + i] = t_bstart[t, i]
                    all_seg_bstop[dst_seg + i] = t_bstop[t, i]
                    all_seg_a[dst_seg + i] = t_a[t, i]
                    all_seg_b[dst_seg + i] = t_b[t, i]
                    all_seg_cat[dst_seg + i] = t_cat[t, i]
                    all_tie_offsets[dst_to + i + 1] = l_tie + t_tie_off[t, i + 1]
                for j in range(otie):
                    all_tie_states[dst_tie + j] = t_tie_st[t, j]
                rem_segs = ns - oseg
                rem_ties = nt - otie
                for s in range(fov, s_hi):
                    for st in range(n_states):
                        summary_mask[p, s, st] = 0
                tmp_seg_off = np.empty((s_hi - fov) + 1, dtype=np.int32)
                tmp_tie_off = np.zeros(rem_segs + 1, dtype=np.int64)
                tile_ws, scratch, seg_tmp = _alloc_worker_scratch(n_states, b_alloc, k_alloc, np.int64(max_u))
                panel = _PanelData(all_row_slots[p], all_pair_slots[p], batch[p])
                unique = _UniqueSlots(p_u_offsets[p], p_u_slots[p], p_local_id[p])
                summary = _SummaryOut(assignments[p], per_sample_cost[p], unknown_slots[p], unknown_float[p], summary_mask[p])
                rle_out = _RleOut(
                    tmp_seg_off, all_seg_bstart[dst_seg + oseg : dst_seg + ns], all_seg_bstop[dst_seg + oseg : dst_seg + ns],
                    all_seg_a[dst_seg + oseg : dst_seg + ns], all_seg_b[dst_seg + oseg : dst_seg + ns],
                    all_seg_cat[dst_seg + oseg : dst_seg + ns], tmp_tie_off, all_tie_states[dst_tie + otie : dst_tie + nt],
                    np.int64(rem_segs), np.int64(rem_ties), np.bool_(False),
                )
                _assign_range_core(
                    np.int64(fov), np.int64(s_hi), block, panel, unique, tile_ws, scratch, seg_tmp, summary, rle_out
                )
                for s in range(fov, s_hi):
                    all_seg_offsets[p, s] = l_seg + oseg + tmp_seg_off[s - fov]
                for i in range(rem_segs):
                    all_tie_offsets[dst_to + oseg + i + 1] = l_tie + otie + tmp_tie_off[i + 1]

    return (
        assignments, per_sample_cost, unknown_slots, summary_mask, unknown_float,
        panel_seg_ptr, panel_tie_ptr, all_seg_offsets, all_seg_bstart, all_seg_bstop,
        all_seg_a, all_seg_b, all_seg_cat, all_tie_offsets, all_tie_states, cert_hits, active_cnt,
    )


@kernel(
    overloads="i64*2, f64[2]:ro*2, f64[2]*3, i32[2]*2, i64[1]*2, i64[1]:ro*2, f64[3]*3, i64",
    cache=True, parallel=True, nogil=True,
)
def _fill_shared_tile_emissions(
    s0, s_len, c0b, kw_cb, d_tab, w_tab, k_tab,
    distinct_row_slots_t, distinct_pair_slots_t, pair_i, pair_j,
    bin_cstart, bin_cstop, d_f_d1, d_row_em, d_pair_em, workers,
):
    """Fill distinct-row and distinct-pair bin emissions once for sample tile [s0, s0 + s_len)."""
    n_bins = c0b.shape[1]
    n_rows = distinct_row_slots_t.shape[1]
    n_pairs = distinct_pair_slots_t.shape[1]
    if workers > 1 and n_bins >= workers:
        for b in prange(n_bins):
            cs = bin_cstart[b]
            ce = bin_cstop[b]
            for dr in range(n_rows):
                for u in range(s_len):
                    d_f_d1[b, dr, u] = 0.0
                    d_row_em[b, dr, u] = kw_cb[s0 + u, b]
                for c in range(cs, ce):
                    sl = distinct_row_slots_t[c, dr]
                    if sl != 0:
                        d_row = d_tab[sl]
                        k_row = k_tab[sl]
                        for u in range(s_len):
                            s = s0 + u
                            d_f_d1[b, dr, u] += d_row[s]
                            d_row_em[b, dr, u] += k_row[s]
            for dp in range(n_pairs):
                ri = pair_i[dp]
                rj = pair_j[dp]
                for u in range(s_len):
                    d_pair_em[b, dp, u] = c0b[s0 + u, b] + (d_f_d1[b, ri, u] + d_f_d1[b, rj, u])
                for c in range(cs, ce):
                    sl = distinct_pair_slots_t[c, dp]
                    if sl != 0:
                        w_row = w_tab[sl]
                        for u in range(s_len):
                            d_pair_em[b, dp, u] += w_row[s0 + u]
    else:
        for b in range(n_bins):
            cs = bin_cstart[b]
            ce = bin_cstop[b]
            for dr in range(n_rows):
                for u in range(s_len):
                    d_f_d1[b, dr, u] = 0.0
                    d_row_em[b, dr, u] = kw_cb[s0 + u, b]
                for c in range(cs, ce):
                    sl = distinct_row_slots_t[c, dr]
                    if sl != 0:
                        d_row = d_tab[sl]
                        k_row = k_tab[sl]
                        for u in range(s_len):
                            s = s0 + u
                            d_f_d1[b, dr, u] += d_row[s]
                            d_row_em[b, dr, u] += k_row[s]
            if workers > 1 and n_pairs >= 64:
                for dp in prange(n_pairs):
                    ri = pair_i[dp]
                    rj = pair_j[dp]
                    for u in range(s_len):
                        d_pair_em[b, dp, u] = c0b[s0 + u, b] + (d_f_d1[b, ri, u] + d_f_d1[b, rj, u])
                    for c in range(cs, ce):
                        sl = distinct_pair_slots_t[c, dp]
                        if sl != 0:
                            w_row = w_tab[sl]
                            for u in range(s_len):
                                d_pair_em[b, dp, u] += w_row[s0 + u]
            else:
                for dp in range(n_pairs):
                    ri = pair_i[dp]
                    rj = pair_j[dp]
                    for u in range(s_len):
                        d_pair_em[b, dp, u] = c0b[s0 + u, b] + (d_f_d1[b, ri, u] + d_f_d1[b, rj, u])
                    for c in range(cs, ce):
                        sl = distinct_pair_slots_t[c, dp]
                        if sl != 0:
                            w_row = w_tab[sl]
                            for u in range(s_len):
                                d_pair_em[b, dp, u] += w_row[s0 + u]


@kernel(overloads=_OVERLOADS["_assign_sample_rle"], cache=True, nogil=True)
def _eval_one_sample_from_em(s, block, panel, scratch, seg_tmp, summary):
    """Evaluate one active sample from prefilled scratch.em[n_bins, n_states].

    Returns ``(n_segs, cert_hit, active_inc, is_cert, thr)``.
    """
    k = block.k
    first = block.first
    second = block.second
    n_bins = block.c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    st_uu = n_pairs + k
    em = scratch.em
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
        out_bstart, out_bstop, out_a, out_b, out_cat, out_n_ties = seg_tmp
        out_bstart[0] = 0
        out_bstop[0] = n_bins
        out_a[0] = np.int16(a0)
        out_b[0] = np.int16(a1)
        out_cat[0] = np.int8(cat)
        out_n_ties[0] = tied
        return 1, 1, 1, True, thr
    n_segs, ch, act, _mt, thr = _assign_sample_switching(s, block, panel, scratch, seg_tmp, summary)
    return n_segs, ch, act, False, thr


@kernel(overloads=_OVERLOADS["_eval_core_group_tile"], cache=True, nogil=True)
def _eval_core_group_tile(
    g, s0, s_len, c_block, dummy_panel, core_rows, core_pairs, d_row_em, d_pair_em, c_scratch, c_seg_tmp, core_tile
):
    """Solve core C_g (k_c = k - 1 rows at full-K penalties) on sample tile [s0, s0 + s_len)."""
    k_c = c_block.k
    n_bins = c_block.c0b.shape[1]
    n_c_pairs = len(c_block.first)
    n_c_states = n_c_pairs + k_c + 1
    st_uu = n_c_pairs + k_c
    ww_b = c_block.ww_b
    uninformative = c_block.uninformative
    sem = c_scratch.em
    salpha = c_scratch.alpha
    sbeta = c_scratch.beta
    out_bstart, out_bstop, out_a, out_b, out_cat, out_n_ties = c_seg_tmp
    c_summary = _SummaryOut(
        core_tile.c_asg[g], core_tile.c_cost[g], core_tile.c_unk_slots[g], core_tile.c_unk_float[g], core_tile.c_mask[g]
    )
    seg_off = core_tile.c_seg_off[g]
    bstart = core_tile.c_bstart[g]
    bstop = core_tile.c_bstop[g]
    sa = core_tile.c_a[g]
    sb = core_tile.c_b[g]
    scat = core_tile.c_cat[g]
    tie_off = core_tile.c_tie_off[g]
    tie_st = core_tile.c_tie_st[g]
    cap_segs = core_tile.c_cap_segs
    cap_ties = core_tile.c_cap_ties

    seg_cnt = np.int64(0)
    tie_len = np.int64(0)
    tie_off[0] = 0
    for u in range(s_len):
        s = s0 + u
        seg_off[u] = np.int32(seg_cnt)
        core_tile.c_valid[g, u] = False
        core_tile.c_is_cert[g, u] = False
        core_tile.c_mask_tied[g, u] = False
        if uninformative[s]:
            continue
        for st in range(n_c_states):
            core_tile.c_mask[g, u, st] = 0
        for b in range(n_bins):
            sem_b = sem[b]
            mb = -np.inf
            for cp in range(n_c_pairs):
                v = d_pair_em[b, core_pairs[cp], u]
                sem_b[cp] = v
                if v > mb:
                    mb = v
            for r in range(k_c):
                v = d_row_em[b, core_rows[r], u]
                sem_b[n_c_pairs + r] = v
                if v > mb:
                    mb = v
            v = ww_b[s, b]
            sem_b[st_uu] = v
            if v > mb:
                mb = v
            core_tile.c_m_bin[g, b, u] = mb

        n_segs, _ch, _act, is_cert, thr = _eval_one_sample_from_em(
            np.int64(u), c_block, dummy_panel, c_scratch, c_seg_tmp, c_summary
        )
        need_ties = np.int64(0)
        for idx in range(n_segs):
            nt = out_n_ties[idx]
            if nt > 1:
                need_ties += nt
        if seg_cnt + n_segs > cap_segs or tie_len + need_ties > cap_ties:
            continue

        core_tile.c_v[g, u] = -core_tile.c_cost[g, u]
        core_tile.c_is_cert[g, u] = is_cert
        n_m = 0
        for st in range(n_c_states):
            if core_tile.c_mask[g, u, st] != 0:
                n_m += 1
        core_tile.c_mask_tied[g, u] = n_m > 1
        if not is_cert:
            for b in range(n_bins):
                a_b = salpha[b]
                b_b = sbeta[b]
                e_b = sem[b]
                ma = -np.inf
                meb = -np.inf
                for st in range(n_c_states):
                    va = a_b[st]
                    if va > ma:
                        ma = va
                    veb = e_b[st] + b_b[st]
                    if veb > meb:
                        meb = veb
                core_tile.c_max_alpha[g, b, u] = ma
                core_tile.c_max_ebeta[g, b, u] = meb

        for idx in range(n_segs):
            bstart[seg_cnt] = out_bstart[idx]
            bstop[seg_cnt] = out_bstop[idx]
            sa[seg_cnt] = out_a[idx]
            sb[seg_cnt] = out_b[idx]
            scat[seg_cnt] = out_cat[idx]
            nt = out_n_ties[idx]
            if nt > 1:
                if is_cert or n_segs == 1:
                    for st in range(n_c_states):
                        if core_tile.c_mask[g, u, st] != 0:
                            tie_st[tie_len] = st
                            tie_len += 1
                else:
                    b_rep = out_bstart[idx]
                    a_rep = salpha[b_rep]
                    b_rep_row = sbeta[b_rep]
                    rep_thr = _rep_bin_threshold(a_rep, b_rep_row, n_c_states, thr)
                    lo, hi = category_bounds(int(out_cat[idx]), n_c_pairs, k_c)
                    for st in range(lo, hi):
                        if -(a_rep[st] + b_rep_row[st]) <= rep_thr:
                            tie_st[tie_len] = st
                            tie_len += 1
            tie_off[seg_cnt + 1] = tie_len
            seg_cnt += 1
        core_tile.c_valid[g, u] = True
    seg_off[s_len] = np.int32(seg_cnt)


@kernel(overloads=_OVERLOADS["_eval_panel_tile_shared"], cache=True, nogil=True)
def _eval_panel_tile_shared(
    p, s0, s_len, block, dummy_panel, maps, d_row_em, d_pair_em, core_tile,
    scratch, seg_tmp, summary, rle_out, seg_cnt, tie_len, overflowed, first_ov_s, ov_seg_cnt, ov_tie_len,
):
    """Evaluate panel p on sample tile [s0, s0 + s_len) using shared distinct-pair emissions & exact UB_D core pruning."""
    k = block.k
    first = block.first
    n_bins = block.c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    st_uu = n_pairs + k
    ww_b = block.ww_b
    uninformative = block.uninformative
    penalties = block.penalties
    min_pen = block.min_pen
    tie = block.tie
    margin = tie if tie > _UNKNOWN_TAPER_END else _UNKNOWN_TAPER_END
    add_pen = block.unknown_entry if block.unknown_entry >= 0.0 else 0.0
    drop_pen = -block.unknown_entry if block.unknown_entry < 0.0 else 0.0

    row_inv = maps.row_inverse[p]
    pair_inv = maps.pair_inverse[p]
    g = maps.panel_group[p]
    has_core = g >= 0
    d_pairs = maps.panel_d_pairs[p]
    d_row = maps.panel_d_row[p]
    d_dr = row_inv[d_row] if (has_core and d_row >= 0) else np.int64(0)
    c_row_map = maps.panel_c_row_map[p]
    c_st_map = maps.panel_c_st_map[p]
    n_c_states = core_tile.c_mask.shape[2]

    sem = scratch.em
    salpha = scratch.alpha
    sbeta = scratch.beta
    out_bstart, out_bstop, out_a, out_b, out_cat, out_n_ties = seg_tmp
    summary_mask = summary.summary_mask
    (
        seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, seg_cat,
        tie_offsets, tie_states, cap_segs, cap_ties, _allow_grow,
    ) = rle_out

    t_m_d = np.empty((n_bins if has_core else 1, s_len if has_core else 1), dtype=np.float64)
    t_d_const = np.zeros((k + 1 if has_core else 1, s_len if has_core else 1), dtype=np.float64)
    if has_core:
        d_pids = np.empty(k, dtype=np.int64)
        for j in range(k):
            d_pids[j] = pair_inv[d_pairs[j]]
        for b in range(n_bins):
            r_row = d_row_em[b, d_dr]
            md_row = t_m_d[b]
            dc_k = t_d_const[k]
            for u in range(s_len):
                v = r_row[u]
                md_row[u] = v
                dc_k[u] += v
            for j in range(k):
                p_row = d_pair_em[b, d_pids[j]]
                dc_j = t_d_const[j]
                for u in range(s_len):
                    v = p_row[u]
                    dc_j[u] += v
                    if v > md_row[u]:
                        md_row[u] = v
    cert_hits = np.int64(0)
    active_cnt = np.int64(0)

    for u in range(s_len):
        s = s0 + u
        seg_offsets[s] = np.int32(seg_cnt)
        if uninformative[s]:
            _write_uninformative(s, k, st_uu, summary)
            if (not overflowed) and seg_cnt < cap_segs:
                seg_bstart[seg_cnt] = 0
                seg_bstop[seg_cnt] = n_bins
                seg_a[seg_cnt] = np.int16(k)
                seg_b[seg_cnt] = np.int16(k)
                seg_cat[seg_cnt] = np.int8(2)
                tie_offsets[seg_cnt + 1] = tie_len
            elif not overflowed:
                overflowed = True
                first_ov_s = np.int64(s)
                ov_seg_cnt = seg_cnt
                ov_tie_len = tie_len
            seg_cnt += 1
            continue

        pruned = False
        if has_core and core_tile.c_valid[g, u]:
            v_c = core_tile.c_v[g, u]
            if math.isfinite(v_c):
                d_const_max = t_d_const[k, u] - (add_pen + drop_pen)
                two_drop = 2.0 * drop_pen
                for j in range(k):
                    v = t_d_const[j, u] - two_drop
                    if v > d_const_max:
                        d_const_max = v
                slack0 = 1e-11 * max(1.0, abs(v_c), abs(d_const_max))
                if d_const_max < v_c - (margin + slack0):
                    if n_bins == 1:
                        pruned = True
                    elif core_tile.c_is_cert[g, u]:
                        if min_pen > 0.0:
                            m_all_new = 0.0
                            min_gap = np.inf
                            for b in range(n_bins):
                                mc = core_tile.c_m_bin[g, b, u]
                                md = t_m_d[b, u]
                                ma = mc if mc > md else md
                                m_all_new += ma
                                gap = ma - md
                                if gap < min_gap:
                                    min_gap = gap
                            ub = (m_all_new - min_gap) - min_pen
                            slack1 = 1e-11 * max(1.0, abs(v_c), abs(ub), abs(m_all_new))
                            if ub < v_c - (margin + slack1):
                                pruned = True
                    else:
                        in_d = t_m_d[0, u]
                        in_c = -np.inf
                        ub = in_d - penalties[0] + core_tile.c_max_ebeta[g, 1, u]
                        for b in range(1, n_bins):
                            pen = penalties[b - 1]
                            ma_prev = core_tile.c_max_alpha[g, b - 1, u]
                            prev_c = ma_prev if ma_prev > in_c else in_c
                            enter = prev_c - pen
                            next_d = (in_d if in_d > enter else enter) + t_m_d[b, u]
                            leave = in_d - pen
                            next_c = (in_c if in_c > leave else leave) + core_tile.c_m_bin[g, b, u]
                            in_d = next_d
                            in_c = next_c
                            cand = in_d if b == n_bins - 1 else (in_d - penalties[b] + core_tile.c_max_ebeta[g, b + 1, u])
                            if cand > ub:
                                ub = cand
                        slack1 = 1e-11 * max(1.0, abs(v_c), abs(ub))
                        if ub < v_c - (margin + slack1):
                            pruned = True

        if pruned:
            a_p = int(c_row_map[core_tile.c_asg[g, u, 0]])
            b_p = int(c_row_map[core_tile.c_asg[g, u, 1]])
            if a_p > b_p:
                a_p, b_p = b_p, a_p
            summary.assignments[s, 0] = a_p
            summary.assignments[s, 1] = b_p
            summary.per_sample_cost[s] = core_tile.c_cost[g, u]
            summary.unknown_slots[s] = core_tile.c_unk_slots[g, u]
            summary.unknown_float[s] = core_tile.c_unk_float[g, u]
            if core_tile.c_mask_tied[g, u]:
                for cst in range(n_c_states):
                    if core_tile.c_mask[g, u, cst] != 0:
                        summary_mask[s, c_st_map[cst]] = 1
            else:
                summary_mask[s, encode_state(a_p, b_p, n_pairs, k)] = 1
            cs0 = int(core_tile.c_seg_off[g, u])
            cs1 = int(core_tile.c_seg_off[g, u + 1])
            n_segs = cs1 - cs0
            ct0 = int(core_tile.c_tie_off[g, cs0])
            ct1 = int(core_tile.c_tie_off[g, cs1])
            need_ties = ct1 - ct0
            if core_tile.c_is_cert[g, u]:
                cert_hits += 1
            active_cnt += 1
            if (not overflowed) and seg_cnt + n_segs <= cap_segs and tie_len + need_ties <= cap_ties:
                for idx in range(cs0, cs1):
                    seg_bstart[seg_cnt] = core_tile.c_bstart[g, idx]
                    seg_bstop[seg_cnt] = core_tile.c_bstop[g, idx]
                    ra = int(c_row_map[core_tile.c_a[g, idx]])
                    rb = int(c_row_map[core_tile.c_b[g, idx]])
                    if ra > rb:
                        ra, rb = rb, ra
                    seg_a[seg_cnt] = np.int16(ra)
                    seg_b[seg_cnt] = np.int16(rb)
                    seg_cat[seg_cnt] = core_tile.c_cat[g, idx]
                    t0_i = int(core_tile.c_tie_off[g, idx])
                    t1_i = int(core_tile.c_tie_off[g, idx + 1])
                    for ti in range(t0_i, t1_i):
                        tie_states[tie_len] = c_st_map[core_tile.c_tie_st[g, ti]]
                        tie_len += 1
                    tie_offsets[seg_cnt + 1] = tie_len
                    seg_cnt += 1
            else:
                if not overflowed:
                    overflowed = True
                    first_ov_s = np.int64(s)
                    ov_seg_cnt = seg_cnt
                    ov_tie_len = tie_len
                seg_cnt += n_segs
                tie_len += need_ties
            continue

        for b in range(n_bins):
            sem_b = sem[b]
            for st in range(n_pairs):
                sem_b[st] = d_pair_em[b, pair_inv[st], u]
            for r in range(k):
                sem_b[n_pairs + r] = d_row_em[b, row_inv[r], u]
            sem_b[st_uu] = ww_b[s, b]
        n_segs, ch, act, is_cert, thr = _eval_one_sample_from_em(
            np.int64(s), block, dummy_panel, scratch, seg_tmp, summary
        )
        cert_hits += ch
        active_cnt += act
        need_ties = np.int64(0)
        for idx in range(n_segs):
            nt = out_n_ties[idx]
            if nt > 1:
                need_ties += nt
        if (not overflowed) and seg_cnt + n_segs <= cap_segs and tie_len + need_ties <= cap_ties:
            for idx in range(n_segs):
                seg_bstart[seg_cnt] = out_bstart[idx]
                seg_bstop[seg_cnt] = out_bstop[idx]
                seg_a[seg_cnt] = out_a[idx]
                seg_b[seg_cnt] = out_b[idx]
                seg_cat[seg_cnt] = out_cat[idx]
                nt = out_n_ties[idx]
                if nt > 1:
                    if is_cert or n_segs == 1:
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
                tie_offsets[seg_cnt + 1] = tie_len
                seg_cnt += 1
        else:
            if not overflowed:
                overflowed = True
                first_ov_s = np.int64(s)
                ov_seg_cnt = seg_cnt
                ov_tie_len = tie_len
            seg_cnt += n_segs
            tie_len += need_ties

    return seg_cnt, tie_len, cert_hits, active_cnt, overflowed, first_ov_s, ov_seg_cnt, ov_tie_len


@kernel(
    overloads=(
        "i64, f64[3]:ro*2, f64[2]:ro*3, f64[2]*3, i32[2]*2, i64[1]*2, i64[2]*2,"
        " i64[1]:ro*4, i64[1]:ro*2, i64[1]:ro*2, f64[1]:ro, f64, i64, f64, b[1]:ro, i32[2]:ro,"
        " i64[2]*2, i64[1], i64[2], i64[1], i16[2], i32[2], i64*2"
    ),
    cache=True, parallel=True, nogil=True,
)
def assign_batch_shared_parallel(
    em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
    d_tab, w_tab, k_tab, distinct_row_slots_t, distinct_pair_slots_t, pair_i, pair_j,
    row_inverse, pair_inverse,
    bin_starts, bin_stops, bin_cstart, bin_cstop, first, second, c_first, c_second,
    penalties, unknown_entry, k, tie, uninformative, obs_bin_counts,
    group_core_rows, group_core_pairs, panel_group, panel_d_pairs, panel_d_row,
    panel_c_row_map, panel_c_st_map, tile_w, workers,
):
    """Batched Option 4B + H4 A-step sharing distinct-row/pair emissions and exact UB_D core solutions."""
    b_count = row_inverse.shape[0]
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    k_c = k - 1
    n_c_pairs = len(c_first)
    n_c_states = n_c_pairs + k_c + 1
    n_groups = group_core_rows.shape[0]
    n_d_rows = distinct_row_slots_t.shape[1]
    n_d_pairs = distinct_pair_slots_t.shape[1]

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
    dummy_slots = np.zeros((1, 1), dtype=np.int32)
    dummy_h = np.zeros((1, 1), dtype=np.int64)
    dummy_panel = _PanelData(dummy_slots, dummy_slots, dummy_h)
    maps = _PanelMaps(
        row_inverse, pair_inverse, panel_group, panel_d_pairs, panel_d_row, panel_c_row_map, panel_c_st_map
    )

    w_count = workers if workers > 1 else 1
    n_workers = w_count if w_count < b_count else b_count
    tw = tile_w if tile_w >= 1 else 1
    if tw > n:
        tw = n

    seg_budget_per_s = (8 << 20) // max(1, b_count * n * 21)
    segs_per_s = min(max(1, n_bins), max(4, min(8, seg_budget_per_s)))
    tie_budget_per_s = (8 << 20) // max(1, b_count * n * 4)
    ties_per_s = max(4, min(max(16, 2 * k), tie_budget_per_s))
    cap_segs = max(64, n * segs_per_s)
    cap_ties = max(64, n * ties_per_s)

    p_bstart = np.empty((b_count, cap_segs), dtype=np.int32)
    p_bstop = np.empty((b_count, cap_segs), dtype=np.int32)
    p_a = np.empty((b_count, cap_segs), dtype=np.int16)
    p_b = np.empty((b_count, cap_segs), dtype=np.int16)
    p_cat = np.empty((b_count, cap_segs), dtype=np.int8)
    p_tie_off = np.zeros((b_count, cap_segs + 1), dtype=np.int64)
    p_tie_st = np.empty((b_count, cap_ties), dtype=np.int32)
    p_seg_cnt = np.zeros(b_count, dtype=np.int64)
    p_tie_len = np.zeros(b_count, dtype=np.int64)
    p_overflow = np.zeros(b_count, dtype=np.bool_)
    p_first_ov_s = np.full(b_count, n, dtype=np.int64)
    p_ov_seg = np.zeros(b_count, dtype=np.int64)
    p_ov_tie = np.zeros(b_count, dtype=np.int64)
    p_hits = np.zeros(b_count, dtype=np.int64)
    p_act = np.zeros(b_count, dtype=np.int64)

    d_f_d1 = np.empty((n_bins, max(1, n_d_rows), tw), dtype=np.float64)
    d_row_em = np.empty((n_bins, max(1, n_d_rows), tw), dtype=np.float64)
    d_pair_em = np.empty((n_bins, max(1, n_d_pairs), tw), dtype=np.float64)

    g_alloc = max(1, n_groups)
    c_cap_segs = max(16, tw * n_bins)
    c_cap_ties = max(256, tw * max(16, 4 * k))
    core_tile = _CoreTileData(
        np.zeros((g_alloc, tw), dtype=np.float64),
        np.zeros((g_alloc, tw), dtype=np.bool_),
        np.zeros((g_alloc, tw), dtype=np.bool_),
        np.zeros((g_alloc, tw), dtype=np.bool_),
        np.zeros((g_alloc, n_bins, tw), dtype=np.float64),
        np.zeros((g_alloc, n_bins, tw), dtype=np.float64),
        np.zeros((g_alloc, n_bins, tw), dtype=np.float64),
        np.empty((g_alloc, tw, 2), dtype=np.int64),
        np.zeros((g_alloc, tw), dtype=np.float64),
        np.empty((g_alloc, tw), dtype=np.int64),
        np.zeros((g_alloc, tw), dtype=np.float64),
        np.zeros((g_alloc, tw, n_c_states), dtype=np.uint8),
        np.zeros((g_alloc, tw + 1), dtype=np.int32),
        np.empty((g_alloc, c_cap_segs), dtype=np.int32),
        np.empty((g_alloc, c_cap_segs), dtype=np.int32),
        np.empty((g_alloc, c_cap_segs), dtype=np.int16),
        np.empty((g_alloc, c_cap_segs), dtype=np.int16),
        np.empty((g_alloc, c_cap_segs), dtype=np.int8),
        np.zeros((g_alloc, c_cap_segs + 1), dtype=np.int64),
        np.empty((g_alloc, c_cap_ties), dtype=np.int32),
        np.int64(c_cap_segs),
        np.int64(c_cap_ties),
    )

    b_alloc = max(1, n_bins)
    k_alloc = max(1, k)
    kc_alloc = max(1, k_c)
    # Preallocate reusable worker scratch outside the sample-tile loop.
    w_f_d1 = np.empty((n_workers, k_alloc), dtype=np.float64)
    w_h_col = np.empty((n_workers, k_alloc), dtype=np.int64)
    w_em = np.empty((n_workers, b_alloc, n_states), dtype=np.float64)
    w_const = np.empty((n_workers, n_states), dtype=np.float64)
    w_scost = np.empty((n_workers, n_states), dtype=np.float64)
    w_bcost = np.empty((n_workers, n_states), dtype=np.float64)
    w_alpha = np.empty((n_workers, b_alloc, n_states), dtype=np.float64)
    w_beta = np.empty((n_workers, b_alloc, n_states), dtype=np.float64)
    w_bwk = np.empty((n_workers, k_alloc), dtype=np.float64)
    w_bku = np.empty((n_workers, k_alloc), dtype=np.float64)
    w_gbuf = np.empty((n_workers, n_states), dtype=np.float64)
    w_gwk = np.empty((n_workers, k_alloc), dtype=np.float64)
    w_gku = np.empty((n_workers, k_alloc), dtype=np.float64)
    w_cties = np.empty((n_workers, n_states), dtype=np.int32)
    w_pties = np.empty((n_workers, n_states), dtype=np.int32)
    w_sb0 = np.empty((n_workers, b_alloc), dtype=np.int32)
    w_sb1 = np.empty((n_workers, b_alloc), dtype=np.int32)
    w_sa = np.empty((n_workers, b_alloc), dtype=np.int16)
    w_sb = np.empty((n_workers, b_alloc), dtype=np.int16)
    w_sc = np.empty((n_workers, b_alloc), dtype=np.int8)
    w_snt = np.empty((n_workers, b_alloc), dtype=np.int32)

    g_workers = w_count if w_count < n_groups else n_groups
    if g_workers < 1:
        g_workers = 1
    cg_f_d1 = np.empty((g_workers, kc_alloc), dtype=np.float64)
    cg_h_col = np.empty((g_workers, kc_alloc), dtype=np.int64)
    cg_em = np.empty((g_workers, b_alloc, n_c_states), dtype=np.float64)
    cg_const = np.empty((g_workers, n_c_states), dtype=np.float64)
    cg_scost = np.empty((g_workers, n_c_states), dtype=np.float64)
    cg_bcost = np.empty((g_workers, n_c_states), dtype=np.float64)
    cg_alpha = np.empty((g_workers, b_alloc, n_c_states), dtype=np.float64)
    cg_beta = np.empty((g_workers, b_alloc, n_c_states), dtype=np.float64)
    cg_bwk = np.empty((g_workers, kc_alloc), dtype=np.float64)
    cg_bku = np.empty((g_workers, kc_alloc), dtype=np.float64)
    cg_gbuf = np.empty((g_workers, n_c_states), dtype=np.float64)
    cg_gwk = np.empty((g_workers, kc_alloc), dtype=np.float64)
    cg_gku = np.empty((g_workers, kc_alloc), dtype=np.float64)
    cg_cties = np.empty((g_workers, n_c_states), dtype=np.int32)
    cg_pties = np.empty((g_workers, n_c_states), dtype=np.int32)
    cg_sb0 = np.empty((g_workers, b_alloc), dtype=np.int32)
    cg_sb1 = np.empty((g_workers, b_alloc), dtype=np.int32)
    cg_sa = np.empty((g_workers, b_alloc), dtype=np.int16)
    cg_sb = np.empty((g_workers, b_alloc), dtype=np.int16)
    cg_sc = np.empty((g_workers, b_alloc), dtype=np.int8)
    cg_snt = np.empty((g_workers, b_alloc), dtype=np.int32)

    for s0 in range(0, n, tw):
        s_len = tw if s0 + tw <= n else n - s0
        _fill_shared_tile_emissions(
            np.int64(s0), np.int64(s_len), c0b, kw_cb, d_tab, w_tab, k_tab,
            distinct_row_slots_t, distinct_pair_slots_t, pair_i, pair_j,
            bin_cstart, bin_cstop, d_f_d1, d_row_em, d_pair_em, np.int64(w_count),
        )
        if n_groups > 0:
            c_block = _BlockData(
                em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
                d_tab, w_tab, k_tab, bin_starts, bin_stops, bin_cstart, bin_cstop,
                c_first, c_second, penalties, min_pen, unknown_entry, k_c, tie,
                uninformative, obs_bin_counts[s0 : s0 + s_len],
            )
            if g_workers > 1:
                for gw in prange(g_workers):
                    c_sc = _SampleScratch(
                        cg_f_d1[gw], cg_h_col[gw], cg_em[gw], cg_const[gw], cg_scost[gw], cg_bcost[gw],
                        cg_alpha[gw], cg_beta[gw], cg_bwk[gw], cg_bku[gw], cg_gbuf[gw], cg_gwk[gw], cg_gku[gw],
                        cg_cties[gw], cg_pties[gw],
                    )
                    c_st = _SegScratch(cg_sb0[gw], cg_sb1[gw], cg_sa[gw], cg_sb[gw], cg_sc[gw], cg_snt[gw])
                    for g in range(gw, n_groups, g_workers):
                        _eval_core_group_tile(
                            np.int64(g), np.int64(s0), np.int64(s_len), c_block, dummy_panel,
                            group_core_rows[g], group_core_pairs[g], d_row_em, d_pair_em, c_sc, c_st, core_tile,
                        )
            else:
                c_sc = _SampleScratch(
                    cg_f_d1[0], cg_h_col[0], cg_em[0], cg_const[0], cg_scost[0], cg_bcost[0],
                    cg_alpha[0], cg_beta[0], cg_bwk[0], cg_bku[0], cg_gbuf[0], cg_gwk[0], cg_gku[0],
                    cg_cties[0], cg_pties[0],
                )
                c_st = _SegScratch(cg_sb0[0], cg_sb1[0], cg_sa[0], cg_sb[0], cg_sc[0], cg_snt[0])
                for g in range(n_groups):
                    _eval_core_group_tile(
                        np.int64(g), np.int64(s0), np.int64(s_len), c_block, dummy_panel,
                        group_core_rows[g], group_core_pairs[g], d_row_em, d_pair_em, c_sc, c_st, core_tile,
                    )

        if n_workers > 1:
            for w in prange(n_workers):
                sc = _SampleScratch(
                    w_f_d1[w], w_h_col[w], w_em[w], w_const[w], w_scost[w], w_bcost[w],
                    w_alpha[w], w_beta[w], w_bwk[w], w_bku[w], w_gbuf[w], w_gwk[w], w_gku[w],
                    w_cties[w], w_pties[w],
                )
                st_tmp = _SegScratch(w_sb0[w], w_sb1[w], w_sa[w], w_sb[w], w_sc[w], w_snt[w])
                for p in range(w, b_count, n_workers):
                    summary = _SummaryOut(
                        assignments[p], per_sample_cost[p], unknown_slots[p], unknown_float[p], summary_mask[p]
                    )
                    rle_out = _RleOut(
                        all_seg_offsets[p], p_bstart[p], p_bstop[p], p_a[p], p_b[p], p_cat[p],
                        p_tie_off[p], p_tie_st[p], np.int64(cap_segs), np.int64(cap_ties), np.bool_(False),
                    )
                    scnt, tlen, hits, act, ov, fov, oseg, otie = _eval_panel_tile_shared(
                        np.int64(p), np.int64(s0), np.int64(s_len), block, dummy_panel, maps,
                        d_row_em, d_pair_em, core_tile, sc, st_tmp, summary, rle_out,
                        p_seg_cnt[p], p_tie_len[p], p_overflow[p], p_first_ov_s[p], p_ov_seg[p], p_ov_tie[p],
                    )
                    p_seg_cnt[p] = scnt
                    p_tie_len[p] = tlen
                    p_hits[p] += hits
                    p_act[p] += act
                    p_overflow[p] = ov
                    p_first_ov_s[p] = fov
                    p_ov_seg[p] = oseg
                    p_ov_tie[p] = otie
        else:
            sc = _SampleScratch(
                w_f_d1[0], w_h_col[0], w_em[0], w_const[0], w_scost[0], w_bcost[0],
                w_alpha[0], w_beta[0], w_bwk[0], w_bku[0], w_gbuf[0], w_gwk[0], w_gku[0],
                w_cties[0], w_pties[0],
            )
            st_tmp = _SegScratch(w_sb0[0], w_sb1[0], w_sa[0], w_sb[0], w_sc[0], w_snt[0])
            for p in range(b_count):
                summary = _SummaryOut(
                    assignments[p], per_sample_cost[p], unknown_slots[p], unknown_float[p], summary_mask[p]
                )
                rle_out = _RleOut(
                    all_seg_offsets[p], p_bstart[p], p_bstop[p], p_a[p], p_b[p], p_cat[p],
                    p_tie_off[p], p_tie_st[p], np.int64(cap_segs), np.int64(cap_ties), np.bool_(False),
                )
                scnt, tlen, hits, act, ov, fov, oseg, otie = _eval_panel_tile_shared(
                    np.int64(p), np.int64(s0), np.int64(s_len), block, dummy_panel, maps,
                    d_row_em, d_pair_em, core_tile, sc, st_tmp, summary, rle_out,
                    p_seg_cnt[p], p_tie_len[p], p_overflow[p], p_first_ov_s[p], p_ov_seg[p], p_ov_tie[p],
                )
                p_seg_cnt[p] = scnt
                p_tie_len[p] = tlen
                p_hits[p] += hits
                p_act[p] += act
                p_overflow[p] = ov
                p_first_ov_s[p] = fov
                p_ov_seg[p] = oseg
                p_ov_tie[p] = otie

    any_overflow = False
    est_ov_segs = 0
    est_ov_ties = 0
    for p in range(b_count):
        if p_overflow[p]:
            any_overflow = True
            rs = int(p_seg_cnt[p]) - int(p_ov_seg[p])
            rt = int(p_tie_len[p]) - int(p_ov_tie[p])
            if rs > 0:
                est_ov_segs += rs
            if rt > 0:
                est_ov_ties += rt

    ov_tail_seg_start = np.zeros(b_count, dtype=np.int64)
    ov_tail_tie_start = np.zeros(b_count, dtype=np.int64)
    if any_overflow:
        ov_seg_cap = np.int64(max(64, est_ov_segs + 64))
        ov_tie_cap = np.int64(max(64, est_ov_ties + 64))
        ov_bstart = np.empty(ov_seg_cap, dtype=np.int32)
        ov_bstop = np.empty(ov_seg_cap, dtype=np.int32)
        ov_a = np.empty(ov_seg_cap, dtype=np.int16)
        ov_b = np.empty(ov_seg_cap, dtype=np.int16)
        ov_cat = np.empty(ov_seg_cap, dtype=np.int8)
        ov_tie_off = np.empty(ov_seg_cap, dtype=np.int64)
        ov_tie_st = np.empty(ov_tie_cap, dtype=np.int32)
        ov_seg_pos = np.int64(0)
        ov_tie_pos = np.int64(0)
        sc = _SampleScratch(
            w_f_d1[0], w_h_col[0], w_em[0], w_const[0], w_scost[0], w_bcost[0],
            w_alpha[0], w_beta[0], w_bwk[0], w_bku[0], w_gbuf[0], w_gwk[0], w_gku[0],
            w_cties[0], w_pties[0],
        )
        st_tmp = _SegScratch(w_sb0[0], w_sb1[0], w_sa[0], w_sb[0], w_sc[0], w_snt[0])
        f_d1 = w_f_d1[0]
        sem = w_em[0]
        salpha = w_alpha[0]
        sbeta = w_beta[0]
        st_uu = n_pairs + k
        for p in range(b_count):
            if not p_overflow[p]:
                continue
            ov_tail_seg_start[p] = ov_seg_pos
            ov_tail_tie_start[p] = ov_tie_pos
            fov = int(p_first_ov_s[p])
            seg_cur = np.int64(p_ov_seg[p])
            tie_cur = np.int64(p_ov_tie[p])
            row_inv = row_inverse[p]
            pair_inv = pair_inverse[p]
            summary = _SummaryOut(
                assignments[p], per_sample_cost[p], unknown_slots[p], unknown_float[p], summary_mask[p]
            )
            for s in range(fov, n):
                for st in range(n_states):
                    summary_mask[p, s, st] = 0
                all_seg_offsets[p, s] = np.int32(seg_cur)
                if uninformative[s]:
                    assignments[p, s, 0] = k
                    assignments[p, s, 1] = k
                    unknown_slots[p, s] = 2
                    unknown_float[p, s] = 0.0
                    per_sample_cost[p, s] = 0.0
                    summary_mask[p, s, st_uu] = 1
                    if ov_seg_pos + 1 > ov_seg_cap:
                        new_cap = max(ov_seg_cap * 2, ov_seg_pos + 1)
                        nb0 = np.empty(new_cap, dtype=np.int32)
                        nb1 = np.empty(new_cap, dtype=np.int32)
                        na = np.empty(new_cap, dtype=np.int16)
                        nb = np.empty(new_cap, dtype=np.int16)
                        nc = np.empty(new_cap, dtype=np.int8)
                        nto = np.empty(new_cap, dtype=np.int64)
                        for ii in range(ov_seg_pos):
                            nb0[ii] = ov_bstart[ii]
                            nb1[ii] = ov_bstop[ii]
                            na[ii] = ov_a[ii]
                            nb[ii] = ov_b[ii]
                            nc[ii] = ov_cat[ii]
                            nto[ii] = ov_tie_off[ii]
                        ov_bstart, ov_bstop, ov_a, ov_b, ov_cat, ov_tie_off = nb0, nb1, na, nb, nc, nto
                        ov_seg_cap = new_cap
                    ov_bstart[ov_seg_pos] = 0
                    ov_bstop[ov_seg_pos] = n_bins
                    ov_a[ov_seg_pos] = np.int16(k)
                    ov_b[ov_seg_pos] = np.int16(k)
                    ov_cat[ov_seg_pos] = np.int8(2)
                    ov_tie_off[ov_seg_pos] = tie_cur
                    ov_seg_pos += 1
                    seg_cur += 1
                    continue
                for b in range(n_bins):
                    c0 = c0b[s, b]
                    kw_c = kw_cb[s, b]
                    sem_b = sem[b]
                    cs = bin_cstart[b]
                    ce = bin_cstop[b]
                    for r in range(k):
                        dr = row_inv[r]
                        da = 0.0
                        em_r = kw_c
                        for c in range(cs, ce):
                            sl = distinct_row_slots_t[c, dr]
                            if sl != 0:
                                da += d_tab[sl, s]
                                em_r += k_tab[sl, s]
                        f_d1[r] = da
                        sem_b[n_pairs + r] = em_r
                    for st in range(n_pairs):
                        dp = pair_inv[st]
                        em_st = c0 + (f_d1[first[st]] + f_d1[second[st]])
                        for c in range(cs, ce):
                            sl = distinct_pair_slots_t[c, dp]
                            if sl != 0:
                                em_st += w_tab[sl, s]
                        sem_b[st] = em_st
                    sem_b[st_uu] = ww_b[s, b]
                n_segs_s, _ch, _act, is_cert, thr = _eval_one_sample_from_em(
                    np.int64(s), block, dummy_panel, sc, st_tmp, summary
                )
                if ov_seg_pos + n_segs_s > ov_seg_cap:
                    new_cap = max(ov_seg_cap * 2, ov_seg_pos + n_segs_s)
                    nb0 = np.empty(new_cap, dtype=np.int32)
                    nb1 = np.empty(new_cap, dtype=np.int32)
                    na = np.empty(new_cap, dtype=np.int16)
                    nb = np.empty(new_cap, dtype=np.int16)
                    nc = np.empty(new_cap, dtype=np.int8)
                    nto = np.empty(new_cap, dtype=np.int64)
                    for ii in range(ov_seg_pos):
                        nb0[ii] = ov_bstart[ii]
                        nb1[ii] = ov_bstop[ii]
                        na[ii] = ov_a[ii]
                        nb[ii] = ov_b[ii]
                        nc[ii] = ov_cat[ii]
                        nto[ii] = ov_tie_off[ii]
                    ov_bstart, ov_bstop, ov_a, ov_b, ov_cat, ov_tie_off = nb0, nb1, na, nb, nc, nto
                    ov_seg_cap = new_cap
                for idx in range(n_segs_s):
                    ov_bstart[ov_seg_pos] = st_tmp.bstart[idx]
                    ov_bstop[ov_seg_pos] = st_tmp.bstop[idx]
                    ov_a[ov_seg_pos] = st_tmp.a[idx]
                    ov_b[ov_seg_pos] = st_tmp.b[idx]
                    ov_cat[ov_seg_pos] = st_tmp.cat[idx]
                    nt_s = st_tmp.n_ties[idx]
                    if nt_s > 1:
                        if ov_tie_pos + n_states > ov_tie_cap:
                            new_tcap = max(ov_tie_cap * 2, ov_tie_pos + n_states)
                            nts = np.empty(new_tcap, dtype=np.int32)
                            for ii in range(ov_tie_pos):
                                nts[ii] = ov_tie_st[ii]
                            ov_tie_st = nts
                            ov_tie_cap = new_tcap
                        if is_cert or n_segs_s == 1:
                            for st in range(n_states):
                                if summary_mask[p, s, st] != 0:
                                    ov_tie_st[ov_tie_pos] = st
                                    ov_tie_pos += 1
                                    tie_cur += 1
                        else:
                            b_rep = st_tmp.bstart[idx]
                            a_rep = salpha[b_rep]
                            b_rep_row = sbeta[b_rep]
                            rep_thr = _rep_bin_threshold(a_rep, b_rep_row, n_states, thr)
                            lo, hi = category_bounds(int(st_tmp.cat[idx]), n_pairs, k)
                            for st in range(lo, hi):
                                if -(a_rep[st] + b_rep_row[st]) <= rep_thr:
                                    ov_tie_st[ov_tie_pos] = st
                                    ov_tie_pos += 1
                                    tie_cur += 1
                    ov_tie_off[ov_seg_pos] = tie_cur
                    ov_seg_pos += 1
                    seg_cur += 1
            p_seg_cnt[p] = seg_cur
            p_tie_len[p] = tie_cur
    else:
        ov_bstart = np.empty(0, dtype=np.int32)
        ov_bstop = np.empty(0, dtype=np.int32)
        ov_a = np.empty(0, dtype=np.int16)
        ov_b = np.empty(0, dtype=np.int16)
        ov_cat = np.empty(0, dtype=np.int8)
        ov_tie_off = np.empty(0, dtype=np.int64)
        ov_tie_st = np.empty(0, dtype=np.int32)

    cert_hits = 0
    active_cnt = 0
    for p in range(b_count):
        ns = int(p_seg_cnt[p])
        nt = int(p_tie_len[p])
        panel_seg_ptr[p + 1] = panel_seg_ptr[p] + ns
        panel_tie_ptr[p + 1] = panel_tie_ptr[p] + nt
        all_seg_offsets[p, n] = np.int32(ns)
        cert_hits += int(p_hits[p])
        active_cnt += int(p_act[p])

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
        for p in range(w, b_count, n_workers):
            ns = int(p_seg_cnt[p])
            nt = int(p_tie_len[p])
            dst_seg = int(panel_seg_ptr[p])
            dst_tie = int(panel_tie_ptr[p])
            dst_to = dst_seg + p
            if not p_overflow[p]:
                for i in range(ns):
                    all_seg_bstart[dst_seg + i] = p_bstart[p, i]
                    all_seg_bstop[dst_seg + i] = p_bstop[p, i]
                    all_seg_a[dst_seg + i] = p_a[p, i]
                    all_seg_b[dst_seg + i] = p_b[p, i]
                    all_seg_cat[dst_seg + i] = p_cat[p, i]
                    all_tie_offsets[dst_to + i + 1] = p_tie_off[p, i + 1]
                for j in range(nt):
                    all_tie_states[dst_tie + j] = p_tie_st[p, j]
            else:
                oseg = int(p_ov_seg[p])
                otie = int(p_ov_tie[p])
                for i in range(oseg):
                    all_seg_bstart[dst_seg + i] = p_bstart[p, i]
                    all_seg_bstop[dst_seg + i] = p_bstop[p, i]
                    all_seg_a[dst_seg + i] = p_a[p, i]
                    all_seg_b[dst_seg + i] = p_b[p, i]
                    all_seg_cat[dst_seg + i] = p_cat[p, i]
                    all_tie_offsets[dst_to + i + 1] = p_tie_off[p, i + 1]
                for j in range(otie):
                    all_tie_states[dst_tie + j] = p_tie_st[p, j]
                src_seg = int(ov_tail_seg_start[p])
                src_tie = int(ov_tail_tie_start[p])
                tail_segs = ns - oseg
                tail_ties = nt - otie
                for i in range(tail_segs):
                    all_seg_bstart[dst_seg + oseg + i] = ov_bstart[src_seg + i]
                    all_seg_bstop[dst_seg + oseg + i] = ov_bstop[src_seg + i]
                    all_seg_a[dst_seg + oseg + i] = ov_a[src_seg + i]
                    all_seg_b[dst_seg + oseg + i] = ov_b[src_seg + i]
                    all_seg_cat[dst_seg + oseg + i] = ov_cat[src_seg + i]
                    all_tie_offsets[dst_to + oseg + i + 1] = ov_tie_off[src_seg + i]
                for j in range(tail_ties):
                    all_tie_states[dst_tie + otie + j] = ov_tie_st[src_tie + j]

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
    overloads="f64[2], f64[2], f64[1]:ro, f64, i64, f64[2], f64[1]*3, i64[1]*3",
    cache=True,
    nogil=True,
)
def _viterbi_12_bwd_and_bounds(
    emissions, alpha, penalties, entry, k, beta, g, best_wk, best_ku, arg_wk, fwd_first, bwd_last
):
    """Exact backward DP table plus per-founder divergence bounds ``[fwd_first[r], bwd_last[r]]`` (F199).

    For any founder ``r``:
    - ``alpha_excl_r[b, st] == alpha[b, st]`` for all ``b <= fwd_first[r]`` and all states ``st`` avoiding ``r``;
    - ``beta_excl_r[b, st] == beta[b, st]`` for all ``b >= bwd_last[r] + 1`` and all states ``st`` avoiding ``r``.
    """
    n_bins, n_states = emissions.shape
    n_pairs = (k * (k + 1)) >> 1
    st_uu = n_pairs + k
    add_pen = entry if entry >= 0.0 else 0.0
    drop_pen = -entry if entry < 0.0 else 0.0

    for r in range(k):
        fwd_first[r] = n_bins - 1
        bwd_last[r] = -1

    # 1. Forward divergence bounds from already-computed alpha[0..n_bins-2].
    for b in range(n_bins - 1):
        a_b = alpha[b]
        for i in range(k):
            best_wk[i] = -np.inf
            arg_wk[i] = -1
        best0 = -np.inf
        i0 = -1
        j0 = -1
        p = 0
        for i in range(k):
            row_max = best_wk[i]
            row_arg = arg_wk[i]
            for j in range(i, k):
                v = a_b[p]
                if v > best0:
                    best0 = v
                    i0 = i
                    j0 = j
                if v > row_max:
                    row_max = v
                    row_arg = j
                if v > best_wk[j]:
                    best_wk[j] = v
                    arg_wk[j] = i
                p += 1
            best_wk[i] = row_max
            arg_wk[i] = row_arg
        best1 = -np.inf
        i1 = -1
        for r in range(k):
            v = a_b[n_pairs + r]
            if v > best1:
                best1 = v
                i1 = r
        if i0 >= 0 and fwd_first[i0] > b:
            fwd_first[i0] = b
        if j0 >= 0 and fwd_first[j0] > b:
            fwd_first[j0] = b
        if i1 >= 0 and fwd_first[i1] > b:
            fwd_first[i1] = b
        for i in range(k):
            aj = arg_wk[i]
            if aj >= 0 and aj != i and fwd_first[aj] > b:
                fwd_first[aj] = b

    # 2. Backward DP pass (exact transpose: add_b = drop_pen, drop_b = add_pen) + bwd_last bounds.
    last = n_bins - 1
    b_last_row = beta[last]
    for st in range(n_states):
        b_last_row[st] = 0.0
    add_b = drop_pen
    drop_b = add_pen
    for b in range(last - 1, -1, -1):
        b_next = beta[b + 1]
        em_next = emissions[b + 1]
        b_cur = beta[b]
        for st in range(n_states):
            g[st] = b_next[st] + em_next[st]
        c1 = penalties[b]
        c2 = 2.0 * c1
        c1_ku = c1 + add_b
        c2_ku = c2 + add_b
        c2_2u = c2 + 2.0 * add_b
        c1_uk = c1 + drop_b
        c2_uk = c2 + drop_b
        c2_2k = c2 + 2.0 * drop_b

        for i in range(k):
            best_wk[i] = -np.inf
            arg_wk[i] = -1
        best0 = -np.inf
        i0 = -1
        j0 = -1
        p = 0
        for i in range(k):
            row_max = best_wk[i]
            row_arg = arg_wk[i]
            for j in range(i, k):
                v = g[p]
                if v > best0:
                    best0 = v
                    i0 = i
                    j0 = j
                if v > row_max:
                    row_max = v
                    row_arg = j
                if v > best_wk[j]:
                    best_wk[j] = v
                    arg_wk[j] = i
                p += 1
            best_wk[i] = row_max
            arg_wk[i] = row_arg
        best1 = -np.inf
        i1 = -1
        for r in range(k):
            v = g[n_pairs + r]
            if v > best1:
                best1 = v
                i1 = r
            w_r = best_wk[r] - c1
            u_r = v - c1_uk
            best_ku[r] = w_r if w_r > u_r else u_r
        if i0 >= 0 and bwd_last[i0] < b:
            bwd_last[i0] = b
        if j0 >= 0 and bwd_last[j0] < b:
            bwd_last[j0] = b
        if i1 >= 0 and bwd_last[i1] < b:
            bwd_last[i1] = b
        for i in range(k):
            aj = arg_wk[i]
            if aj >= 0 and aj != i and bwd_last[aj] < b:
                bwd_last[aj] = b

        best2 = g[st_uu]
        d2_to_pair = best0 - c2
        v_tmp = best1 - c2_uk
        if v_tmp > d2_to_pair:
            d2_to_pair = v_tmp
        v_tmp = best2 - c2_2k
        if v_tmp > d2_to_pair:
            d2_to_pair = v_tmp
        p = 0
        for i in range(k):
            bi = best_ku[i]
            floor_i = bi if bi > d2_to_pair else d2_to_pair
            for j in range(i, k):
                m = g[p]
                if floor_i > m:
                    m = floor_i
                bj = best_ku[j]
                if bj > m:
                    m = bj
                b_cur[p] = m
                p += 1

        tail_to_ku = best1 - c1
        v_tmp = best2 - c1_uk
        if v_tmp > tail_to_ku:
            tail_to_ku = v_tmp
        v_tmp = best0 - c2_ku
        if v_tmp > tail_to_ku:
            tail_to_ku = v_tmp
        for r in range(k):
            st = n_pairs + r
            m = g[st]
            v1 = best_wk[r] - c1_ku
            if v1 > m:
                m = v1
            if tail_to_ku > m:
                m = tail_to_ku
            b_cur[st] = m

        m = g[st_uu]
        v1 = best1 - c1_ku
        if v1 > m:
            m = v1
        v2 = best0 - c2_2u
        if v2 > m:
            m = v2
        b_cur[st_uu] = m


@kernel(
    overloads="f64[2], f64[2], f64[2], f64[1]:ro, f64, i64, i64, i64, i64, f64[1]*4",
    cache=True,
    nogil=True,
)
def _viterbi_12_excl_range(
    emissions, alpha, beta, penalties, entry, k, drop_r, b0, b1, cur, nxt, best_wk, best_ku
):
    """Exact Viterbi score excluding founder ``drop_r``, advancing only across ``[b0, b1]`` (F199)."""
    n_pairs = (k * (k + 1)) >> 1
    st_uu = n_pairs + k
    if b0 >= b1:
        a_m = alpha[b0]
        b_m = beta[b0]
        best = a_m[st_uu] + b_m[st_uu]
        p = 0
        for i in range(k):
            if i == drop_r:
                p += k - i
                continue
            for j in range(i, k):
                if j != drop_r:
                    v = a_m[p] + b_m[p]
                    if v > best:
                        best = v
                p += 1
        for r in range(k):
            if r != drop_r:
                v = a_m[n_pairs + r] + b_m[n_pairs + r]
                if v > best:
                    best = v
        return best

    add_pen = entry if entry >= 0.0 else 0.0
    drop_pen = -entry if entry < 0.0 else 0.0
    a_0 = alpha[b0]
    for st in range(st_uu + 1):
        cur[st] = a_0[st]
    use_cur = True
    for b in range(b0 + 1, b1 + 1):
        src = cur if use_cur else nxt
        dst = nxt if use_cur else cur
        em = emissions[b]
        c1 = penalties[b - 1]
        c2 = 2.0 * c1
        c1_ku = c1 + add_pen
        c2_ku = c2 + add_pen
        c2_2u = c2 + 2.0 * add_pen
        c1_uk = c1 + drop_pen
        c2_uk = c2 + drop_pen
        c2_2k = c2 + 2.0 * drop_pen

        for r in range(k):
            best_wk[r] = -np.inf
        best0 = -np.inf
        p = 0
        for i in range(k):
            if i == drop_r:
                p += k - i
                continue
            row_max = best_wk[i]
            for j in range(i, k):
                if j != drop_r:
                    v = src[p]
                    if v > best0:
                        best0 = v
                    if v > row_max:
                        row_max = v
                    if v > best_wk[j]:
                        best_wk[j] = v
                p += 1
            best_wk[i] = row_max

        best1 = -np.inf
        for r in range(k):
            if r == drop_r:
                best_ku[r] = -np.inf
                continue
            v = src[n_pairs + r]
            if v > best1:
                best1 = v
            w_r = best_wk[r] - c1
            u_r = v - c1_uk
            best_ku[r] = w_r if w_r > u_r else u_r
        best2 = src[st_uu]

        d2_to_pair = best0 - c2
        v_tmp = best1 - c2_uk
        if v_tmp > d2_to_pair:
            d2_to_pair = v_tmp
        v_tmp = best2 - c2_2k
        if v_tmp > d2_to_pair:
            d2_to_pair = v_tmp
        p = 0
        for i in range(k):
            if i == drop_r:
                p += k - i
                continue
            bi = best_ku[i]
            floor_i = bi if bi > d2_to_pair else d2_to_pair
            for j in range(i, k):
                if j != drop_r:
                    m = src[p]
                    if floor_i > m:
                        m = floor_i
                    bj = best_ku[j]
                    if bj > m:
                        m = bj
                    dst[p] = em[p] + m
                p += 1

        tail_to_ku = best1 - c1
        v_tmp = best2 - c1_uk
        if v_tmp > tail_to_ku:
            tail_to_ku = v_tmp
        v_tmp = best0 - c2_ku
        if v_tmp > tail_to_ku:
            tail_to_ku = v_tmp
        for r in range(k):
            if r == drop_r:
                continue
            st = n_pairs + r
            m = src[st]
            v1 = best_wk[r] - c1_ku
            if v1 > m:
                m = v1
            if tail_to_ku > m:
                m = tail_to_ku
            dst[st] = em[st] + m

        m = src[st_uu]
        v1 = best1 - c1_ku
        if v1 > m:
            m = v1
        v2 = best0 - c2_2u
        if v2 > m:
            m = v2
        dst[st_uu] = em[st_uu] + m
        use_cur = not use_cur

    final_v = cur if use_cur else nxt
    b_m = beta[b1]
    best = final_v[st_uu] + b_m[st_uu]
    p = 0
    for i in range(k):
        if i == drop_r:
            p += k - i
            continue
        for j in range(i, k):
            if j != drop_r:
                v = final_v[p] + b_m[p]
                if v > best:
                    best = v
            p += 1
    for r in range(k):
        if r != drop_r:
            v = final_v[n_pairs + r] + b_m[n_pairs + r]
            if v > best:
                best = v
    return best


@kernel(
    overloads=(
        "i64*3, b, i64, f64[3]:ro, f64[3]:ro, f64[2]:ro*3, f64[2]*3, i32[2]*2, i32[1]*2, i16[2], i64,"
        " i64[1]:ro*4, i64[2], i64[1]:ro*2, f64[1]:ro, f64*2, i64, f64, b[1]:ro, f64[2]"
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
    penalties, min_pen, unknown_entry_prev, k, tie, uninformative, tile_totals,
):
    """Per-worker tiled evaluation of exact single-row deletion switching-Viterbi NLLs (D04-15)."""
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    st_uu = n_pairs + k
    add_prev = unknown_entry_prev if unknown_entry_prev >= 0.0 else 0.0
    drop_prev = -unknown_entry_prev if unknown_entry_prev < 0.0 else 0.0

    const_raw = np.empty(n_states, dtype=np.float64)
    const_best = np.empty(k, dtype=np.float64)
    certified = np.empty(k, dtype=np.bool_)
    used = np.empty(k, dtype=np.bool_)

    b_sw = n_bins if n_bins > 1 else 1
    s_sw = n_states if n_bins > 1 else 1
    k_sw = k if n_bins > 1 else 1
    em_s = np.empty((b_sw if use_tiled else 1, s_sw if use_tiled else 1), dtype=np.float64)
    alpha = np.empty((b_sw, s_sw), dtype=np.float64)
    beta = np.empty((1, 1), dtype=np.float64)
    g_bwd = np.empty(s_sw, dtype=np.float64)
    best_wk = np.empty(k_sw, dtype=np.float64)
    best_ku = np.empty(k_sw, dtype=np.float64)
    arg_wk = np.empty(k_sw, dtype=np.int64)
    fwd_first = np.empty(k_sw, dtype=np.int64)
    bwd_last = np.empty(k_sw, dtype=np.int64)
    cur_v = np.empty(s_sw, dtype=np.float64)
    nxt_v = np.empty(s_sw, dtype=np.float64)

    tile_w = _adaptive_tile_width(max(1, n_bins), n_states) if use_tiled else _ASSIGN_TILE
    if use_tiled:
        u_buf = np.empty((max_u, tile_w), dtype=np.float64)
        t_f_d1 = np.empty((k, tile_w), dtype=np.float64)
        t_em_keep = np.empty((n_bins if n_bins > 1 else 1, n_states, tile_w), dtype=np.float64)
        t_const_tot = np.empty((n_states, tile_w), dtype=np.float64)
        t_m_all = np.empty(tile_w, dtype=np.float64)
        t_mb = np.empty(tile_w, dtype=np.float64)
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
        s0 = tile * tile_w
        s_len = tile_w if s0 + tile_w <= n else n - s0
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
                if use_tiled:
                    for b in range(n_bins):
                        for st in range(n_states):
                            em_s[b, st] = t_em_keep[b, st, u]
                    em_cur = em_s
                else:
                    em_cur = em
                v_all = viterbi_12_witness(
                    em_cur, first, second, penalties, unknown_entry_prev, k,
                    alpha, best_wk, best_ku, used,
                )
                n_excl = 0
                for r in range(k):
                    if not certified[r] and used[r]:
                        n_excl += 1
                if n_excl >= 3 and n_bins > 2:
                    if beta.shape[0] < n_bins:
                        beta = np.empty((n_bins, n_states), dtype=np.float64)
                    _viterbi_12_bwd_and_bounds(
                        em_cur, alpha, penalties, unknown_entry_prev, k,
                        beta, g_bwd, best_wk, best_ku, arg_wk, fwd_first, bwd_last,
                    )
                    for r in range(k):
                        if certified[r]:
                            tile_totals[tile, r] -= const_best[r]
                        elif not used[r]:
                            tile_totals[tile, r] -= v_all
                        else:
                            v_r = _viterbi_12_excl_range(
                                em_cur, alpha, beta, penalties, unknown_entry_prev, k, r,
                                fwd_first[r], bwd_last[r] + 1, cur_v, nxt_v, best_wk, best_ku,
                            )
                            tile_totals[tile, r] -= v_r
                else:
                    for r in range(k):
                        if certified[r]:
                            tile_totals[tile, r] -= const_best[r]
                        elif not used[r]:
                            tile_totals[tile, r] -= v_all
                        else:
                            v_r = _viterbi_12_fwd_excluding(
                                em_cur, first, second, penalties, unknown_entry_prev, k, r,
                                cur_v, nxt_v, best_wk, best_ku,
                            )
                            tile_totals[tile, r] -= v_r
            else:
                for r in range(k):
                    tile_totals[tile, r] -= const_best[r]


@kernel(
    overloads=(
        "i64, f64[3]:ro, f64[3]:ro, f64[2]:ro*3, f64[2]*3, i32[2], i32[2],"
        " i64[1]:ro*4, i64[2], i64[1]:ro, i64[1]:ro, f64[1]:ro, f64*2, i64, f64, b[1]:ro, i64"
    ),
    parallel=True,
    cache=True,
    nogil=True,
)
def _death_drop_costs_kernel(
    em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
    d_tab, w_tab, k_tab, row_slots, pair_slots,
    bin_starts, bin_stops, bin_cstart, bin_cstop, haplotypes, first, second,
    penalties, min_pen, unknown_entry_prev, k, tie, uninformative, workers,
):
    """All single-row deletions, with exact switching and the K-1 charges.

    A constant-path certificate or the surviving unrestricted path proves
    most costs without another search. Only distinct rows used by a single
    maximizing path can require another forward pass, at most min(K,2B)
    per sample for B bins. Worst-case time O(N B K² (1 + min(K,2B)))
    after emission construction. Scratch O(B K²) per fixed-width tile.
    """
    totals = np.zeros(k, dtype=np.float64)
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    if n == 0 or n_bins == 0 or k < 2:
        return totals
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    # The deletion pass retains all bin emissions for the witness replay using adaptive tile width inside _ASSIGN_KEEP_BYTES.
    tile_w = _adaptive_tile_width(max(1, n_bins), n_states)
    use_tiled = em_mode >= 2 and 8 * n_bins * n_states * tile_w <= _ASSIGN_KEEP_BYTES
    if not use_tiled:
        tile_w = _ASSIGN_TILE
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

    n_tiles = (n + tile_w - 1) // tile_w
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
                penalties, min_pen, unknown_entry_prev, k, tie, uninformative, tile_totals,
            )
    else:
        _death_drop_costs_worker(
            np.int64(0), np.int64(1), np.int64(n_tiles), np.bool_(use_tiled),
            em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
            d_tab, w_tab, k_tab, row_slots, pair_slots,
            u_offsets, u_slots, local_id, np.int64(max_u),
            bin_starts, bin_stops, bin_cstart, bin_cstop, haplotypes, first, second,
            penalties, min_pen, unknown_entry_prev, k, tie, uninformative, tile_totals,
        )
    for tile in range(n_tiles):
        for r in range(k):
            totals[r] += tile_totals[tile, r]
    return totals


def death_drop_costs(workspace: FixedKWorkspace, haplotypes: np.ndarray) -> np.ndarray:
    """Switching costs on informative samples for all single-founder deletions (D04-15)."""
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
    if penalties.flags.writeable:
        penalties = np.ascontiguousarray(penalties, dtype=np.float64)
        penalties.setflags(write=False)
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
        penalties,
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
    "assign_batch_shared_parallel",
    "death_drop_costs",
    "tie_mask",
    "pair_indices",
    "chunk_patterns",
    "band_meet",
    "soft_band_responsibilities",
    "meet_pairs",
    "assign_serial",
]
