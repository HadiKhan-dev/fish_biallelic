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
the tie band, avoiding the forward-backward pass with identical results.

At each bin b, ``band_meet`` selects the fewest-unknown-copies category inside the tie band
[V* - tie, V*] and records both its meet pair and (when tied) the full tied state set,
run-length-encoded across consecutive bins into a compact :class:`BinAssignments`. Samples without
any observed site receive (U, U) with cost 0.0 and unknown_float 0.0.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING

import numba
import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..panel import BinAssignments

if TYPE_CHECKING:
    from .workspace import FixedKWorkspace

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


@kernel(overloads="i64*5", cache=True, nogil=True, inline="always")
def meet_pairs(m0, m1, c, d, k):
    """Multiset intersection of the sorted founder pairs (m0, m1) and (c, d) (k = unknown copy)."""
    y0 = c
    y1 = d
    out0 = k
    out1 = k
    shared = 0
    if m0 < k:
        if y0 == m0:
            y0 = -1
            out0 = m0
            shared = 1
        elif y1 == m0:
            y1 = -1
            out0 = m0
            shared = 1
    if m1 < k:
        matched = False
        if y0 == m1:
            y0 = -1
            matched = True
        elif y1 == m1:
            y1 = -1
            matched = True
        if matched:
            if shared == 0:
                out0 = m1
            else:
                out1 = m1
    if out1 < out0:
        out0, out1 = out1, out0
    return out0, out1


@kernel(
    overloads=(
        "f64[1]:?, f64, i64[1], i64[1], i64, i64",
        "f64[1]:?, f64, i64[1]:ro, i64[1]:ro, i64, i64",
    ),
    cache=True, nogil=True, inline="always",
)
def band_meet(state_cost, threshold, first, second, n_pairs, k):
    """(a0, a1, category, tied) inside the tie band [cheapest, threshold] for the fewest-unknown category."""
    n_states = n_pairs + k + 1
    for category in range(3):
        lo = 0 if category == 0 else (n_pairs if category == 1 else n_pairs + k)
        hi = n_pairs if category == 0 else (n_pairs + k if category == 1 else n_states)
        tied = 0
        m0 = k
        m1 = k
        for st in range(lo, hi):
            if state_cost[st] <= threshold:
                if st < n_pairs:
                    c = first[st]
                    d = second[st]
                elif st < n_pairs + k:
                    c = st - n_pairs
                    d = k
                else:
                    c = k
                    d = k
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
        "f64[2], i64[1], i64[1], f64[1]:?, f64, i64, f64[2], f64[2], f64[1]*5",
        "f64[2], i64[1]:ro, i64[1]:ro, f64[1]:?, f64, i64, f64[2], f64[2], f64[1]*5",
    ),
    cache=True, nogil=True,
)
def _viterbi_12_fb_inplace(
    emissions, first, second, penalties, unknown_entry, k, alpha, beta, best_wk, best_ku, g, g_wk, g_ku
):
    """Exact O(B * K^2) 1+2-homologue forward-backward max-marginal Viterbi on (n_bins, n_states) layout.

    Uses symmetric ``add_pen = max(unknown_entry, 0.0)`` and ``drop_pen = max(-unknown_entry, 0.0)``
    matching ``science.shared.calibration._cal_viterbi_12_fb`` for exact detailed balance and
    chromosome-mirror invariance across either sign of ``unknown_entry`` (A37-07).
    """
    n_bins, n_states = emissions.shape
    n_pairs = len(first)
    add_pen = unknown_entry if unknown_entry >= 0.0 else 0.0
    drop_pen = -unknown_entry if unknown_entry < 0.0 else 0.0

    # Bin 0 (unit-stride over states)
    em0 = emissions[0]
    a0 = alpha[0]
    for p in range(n_pairs):
        a0[p] = em0[p] - 2.0 * drop_pen
    for r in range(k):
        a0[n_pairs + r] = em0[n_pairs + r] - add_pen - drop_pen
    a0[n_pairs + k] = em0[n_pairs + k] - 2.0 * add_pen

    # Forward pass
    for b in range(1, n_bins):
        c1 = penalties[b - 1]
        c2 = 2.0 * c1
        c1_ku = c1 + add_pen
        c2_ku = c2 + add_pen
        c2_2u = c2 + 2.0 * add_pen
        c1_uk = c1 + drop_pen
        c2_uk = c2 + drop_pen
        c2_2k = c2 + 2.0 * drop_pen
        a_prev = alpha[b - 1]
        a_cur = alpha[b]
        em_b = emissions[b]
        for r in range(k):
            best_wk[r] = -np.inf
        best0 = -np.inf
        for p in range(n_pairs):
            v = a_prev[p]
            if v > best0:
                best0 = v
            i = first[p]
            j = second[p]
            if v > best_wk[i]:
                best_wk[i] = v
            if v > best_wk[j]:
                best_wk[j] = v
        best1 = -np.inf
        for r in range(k):
            v = a_prev[n_pairs + r]
            best_ku[r] = v
            if v > best1:
                best1 = v
        best2 = a_prev[n_pairs + k]

        d2_to_pair = best0 - c2
        v_tmp = best1 - c2_uk
        if v_tmp > d2_to_pair:
            d2_to_pair = v_tmp
        v_tmp = best2 - c2_2k
        if v_tmp > d2_to_pair:
            d2_to_pair = v_tmp
        for p in range(n_pairs):
            i = first[p]
            j = second[p]
            m = a_prev[p]
            w_ij = best_wk[i] if best_wk[i] > best_wk[j] else best_wk[j]
            v1 = w_ij - c1
            if v1 > m:
                m = v1
            ku_ij = best_ku[i] if best_ku[i] > best_ku[j] else best_ku[j]
            v2 = ku_ij - c1_uk
            if v2 > m:
                m = v2
            if d2_to_pair > m:
                m = d2_to_pair
            a_cur[p] = em_b[p] + m

        tail_to_ku = best1 - c1
        v_tmp = best2 - c1_uk
        if v_tmp > tail_to_ku:
            tail_to_ku = v_tmp
        v_tmp = best0 - c2_ku
        if v_tmp > tail_to_ku:
            tail_to_ku = v_tmp
        for r in range(k):
            st = n_pairs + r
            m = a_prev[st]
            v1 = best_wk[r] - c1_ku
            if v1 > m:
                m = v1
            if tail_to_ku > m:
                m = tail_to_ku
            a_cur[st] = em_b[st] + m

        m = a_prev[n_pairs + k]
        v1 = best1 - c1_ku
        if v1 > m:
            m = v1
        v2 = best0 - c2_2u
        if v2 > m:
            m = v2
        a_cur[n_pairs + k] = em_b[n_pairs + k] + m

    v_star = -np.inf
    last = n_bins - 1
    a_last = alpha[last]
    b_last = beta[last]
    for st in range(n_states):
        b_last[st] = 0.0
        if a_last[st] > v_star:
            v_star = a_last[st]

    # Backward pass
    for b in range(n_bins - 2, -1, -1):
        c1 = penalties[b]
        c2 = 2.0 * c1
        c1_ku = c1 + add_pen
        c2_ku = c2 + add_pen
        c2_2u = c2 + 2.0 * add_pen
        c1_uk = c1 + drop_pen
        c2_uk = c2 + drop_pen
        c2_2k = c2 + 2.0 * drop_pen
        b_next = beta[b + 1]
        em_next = emissions[b + 1]
        b_cur = beta[b]
        for st in range(n_states):
            g[st] = b_next[st] + em_next[st]
        for r in range(k):
            g_wk[r] = -np.inf
        g0 = -np.inf
        for p in range(n_pairs):
            v = g[p]
            if v > g0:
                g0 = v
            i = first[p]
            j = second[p]
            if v > g_wk[i]:
                g_wk[i] = v
            if v > g_wk[j]:
                g_wk[j] = v
        g1 = -np.inf
        for r in range(k):
            v = g[n_pairs + r]
            g_ku[r] = v
            if v > g1:
                g1 = v
        g2 = g[n_pairs + k]

        # Source p = {i, j}
        d2_pair = g0 - c2
        v_tmp = g1 - c2_ku
        if v_tmp > d2_pair:
            d2_pair = v_tmp
        v_tmp = g2 - c2_2u
        if v_tmp > d2_pair:
            d2_pair = v_tmp
        for p in range(n_pairs):
            i = first[p]
            j = second[p]
            m = g[p]
            w_ij = g_wk[i] if g_wk[i] > g_wk[j] else g_wk[j]
            v1 = w_ij - c1
            if v1 > m:
                m = v1
            ku_ij = g_ku[i] if g_ku[i] > g_ku[j] else g_ku[j]
            v2 = ku_ij - c1_ku
            if v2 > m:
                m = v2
            if d2_pair > m:
                m = d2_pair
            b_cur[p] = m

        # Source (r, U)
        tail_ku = g1 - c1
        v_tmp = g2 - c1_ku
        if v_tmp > tail_ku:
            tail_ku = v_tmp
        v_tmp = g0 - c2_uk
        if v_tmp > tail_ku:
            tail_ku = v_tmp
        for r in range(k):
            st = n_pairs + r
            m = g[st]
            v1 = g_wk[r] - c1_uk
            if v1 > m:
                m = v1
            if tail_ku > m:
                m = tail_ku
            b_cur[st] = m

        # Source (U, U)
        m = g[n_pairs + k]
        v1 = g1 - c1_uk
        if v1 > m:
            m = v1
        v2 = g0 - c2_2k
        if v2 > m:
            m = v2
        b_cur[n_pairs + k] = m

    return v_star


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


@kernel(
    overloads=(
        "i64, i64, f64[3]:ro, f64[3]:ro, f64[2]:ro*3, f64[2]*3, i32[2], i32[2],"
        " i64[1]:ro*4, i64[2], i64[1]:ro, i64[1]:ro, f64[1]:ro, f64, f64, i64, f64,"
        " b[1]:ro, i32[2]:ro, f64[1], i64[1], f64[2], f64[1]*3, f64[2], f64[2],"
        " f64[1]*5, i32[1], i32[1], i64[2], f64[1], i64[1], f64[1], u8[2],"
        " i32[1], i32[1], i16[1], i16[1], i8[1], i32[1]"
    ),
    cache=True, nogil=True,
)
def _assign_sample_rle(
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
    penalties,
    min_pen,
    unknown_entry,
    k,
    tie,
    uninformative,
    obs_bin_counts,
    f_d1,
    h_col,
    em,
    const_tot,
    state_cost,
    bin_cost,
    alpha,
    beta,
    best_wk,
    best_ku,
    g_buf,
    g_wk,
    g_ku,
    cur_ties,
    prev_ties,
    assignments,
    per_sample_cost,
    unknown_slots,
    unknown_float,
    summary_mask,
    out_bstart,
    out_bstop,
    out_a,
    out_b,
    out_cat,
    out_n_ties,
):
    """Evaluate one sample's switch-aware max-marginal Viterbi and compact RLE segments.

    Returns ``(n_segs, cert_hit, active_inc, has_multi_seg_ties, thr)``.
    """
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1

    if uninformative[s] or n_bins == 0:
        assignments[s, 0] = k
        assignments[s, 1] = k
        unknown_slots[s] = 2
        unknown_float[s] = 0.0
        per_sample_cost[s] = 0.0
        summary_mask[s, n_states - 1] = 1
        if n_bins > 0:
            out_bstart[0] = 0
            out_bstop[0] = n_bins
            out_a[0] = np.int16(k)
            out_b[0] = np.int16(k)
            out_cat[0] = np.int8(2)
            out_n_ties[0] = 1
            return 1, 0, 0, False, 0.0
        return 0, 0, 0, False, 0.0

    _fill_emissions_sample(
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
    )

    # Constant-path scores and per-bin emission maxima in one L1-contiguous (b, st) sweep.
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

    add_pen = unknown_entry if unknown_entry >= 0.0 else 0.0
    drop_pen = -unknown_entry if unknown_entry < 0.0 else 0.0
    v_const = -np.inf
    for st in range(n_states):
        tot = const_tot[st]
        if st < n_pairs:
            tot -= 2.0 * drop_pen
        elif st < n_pairs + k:
            tot -= add_pen + drop_pen
        else:
            tot -= 2.0 * add_pen
        const_tot[st] = tot
        if tot > v_const:
            v_const = tot

    certified = False
    if n_bins == 1:
        certified = True
    elif min_pen > 0.0:
        # Exact upper bound on ANY switching path under the symmetric add_pen / drop_pen convention:
        # bin-0 penalty is >= 0 for every state and every switching edge costs >= d * min_pen >= min_pen,
        # so every switching path scores <= m_all - min_pen for either sign of unknown_entry.
        switch_upper = m_all - min_pen
        scale = abs(v_const)
        if abs(m_all) > scale:
            scale = abs(m_all)
        if abs(switch_upper) > scale:
            scale = abs(switch_upper)
        if 1.0 > scale:
            scale = 1.0
        cert_tol = tie + 1e-11 * scale
        if switch_upper < (v_const - cert_tol):
            certified = True

    if certified:
        for st in range(n_states):
            state_cost[st] = -const_tot[st]
        thr = -v_const + tie
        a0, a1, cat, tied = band_meet(state_cost, thr, first, second, n_pairs, k)
        assignments[s, 0] = a0
        assignments[s, 1] = a1
        unknown_slots[s] = cat
        unknown_float[s] = float(cat)
        per_sample_cost[s] = -v_const
        lo = 0 if cat == 0 else (n_pairs if cat == 1 else n_pairs + k)
        hi = n_pairs if cat == 0 else (n_pairs + k if cat == 1 else n_states)
        for st in range(lo, hi):
            if state_cost[st] <= thr:
                summary_mask[s, st] = 1
        out_bstart[0] = 0
        out_bstop[0] = n_bins
        out_a[0] = np.int16(a0)
        out_b[0] = np.int16(a1)
        out_cat[0] = np.int8(cat)
        out_n_ties[0] = tied
        return 1, 1, 1, False, thr

    # Exact O(B * K^2) 1+2-homologue forward-backward max-marginal Viterbi.
    v_star = _viterbi_12_fb_inplace(
        em, first, second, penalties, unknown_entry, k, alpha, beta, best_wk, best_ku, g_buf, g_wk, g_ku
    )
    per_sample_cost[s] = -v_star
    thr = -v_star + tie

    n_segs = 0
    prev_n_ties = 0
    any_tied = False
    obs_tot = 0
    obs_unk = 0.0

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
        obs_unk += float(nb_obs) * float(cat)

        if tied > 1:
            lo = 0 if cat == 0 else (n_pairs if cat == 1 else n_pairs + k)
            hi = n_pairs if cat == 0 else (n_pairs + k if cat == 1 else n_states)
            ti = 0
            for st in range(lo, hi):
                if bin_cost[st] <= bin_thr:
                    cur_ties[ti] = st
                    ti += 1

        can_merge = False
        if n_segs > 0:
            prev = n_segs - 1
            if (
                out_a[prev] == a0
                and out_b[prev] == a1
                and out_cat[prev] == cat
                and prev_n_ties == tied
            ):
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
    assignments[s, 0] = best_a0
    assignments[s, 1] = best_a1
    u_f = obs_unk / float(obs_tot) if obs_tot > 0 else 0.0
    unknown_float[s] = u_f
    unknown_slots[s] = int(math.floor(u_f + 0.5))

    if out_n_ties[best_seg] == 1:
        if best_a0 < k and best_a1 < k:
            st_idx = best_a0 * k - (best_a0 * (best_a0 - 1)) // 2 + (best_a1 - best_a0)
            summary_mask[s, st_idx] = 1
        elif best_a0 < k:
            summary_mask[s, n_pairs + best_a0] = 1
        else:
            summary_mask[s, n_pairs + k] = 1
    else:
        b_rep = out_bstart[best_seg]
        a_rep = alpha[b_rep]
        b_rep_row = beta[b_rep]
        min_rep = np.inf
        for st in range(n_states):
            c_st = -(a_rep[st] + b_rep_row[st])
            if c_st < min_rep:
                min_rep = c_st
        rep_thr = thr if thr >= min_rep else min_rep
        cat_rep = int(out_cat[best_seg])
        lo = 0 if cat_rep == 0 else (n_pairs if cat_rep == 1 else n_pairs + k)
        hi = n_pairs if cat_rep == 0 else (n_pairs + k if cat_rep == 1 else n_states)
        for st in range(lo, hi):
            if -(a_rep[st] + b_rep_row[st]) <= rep_thr:
                summary_mask[s, st] = 1

    has_multi_seg_ties = (n_segs > 1) and any_tied
    return n_segs, 0, 1, has_multi_seg_ties, thr


_ASSIGN_TILE = 32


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


@kernel(
    overloads=(
        "i64*3, f64[3]:ro, f64[3]:ro, f64[2]:ro*3, f64[2]*3, i32[2], i32[2],"
        " i32[1], i32[1], i16[2], i64[1]:ro*4, i64[2], i64[1]:ro, i64[1]:ro,"
        " f64[1]:ro, f64, f64, i64, f64, b[1]:ro, i32[2]:ro, f64[2]*4, f64[1], f64[1],"
        " i64[1], f64[2], f64[1]*3, f64[2], f64[2], f64[1]*5, i32[1]*4, i16[1], i16[1],"
        " i8[1], i32[1], i64[2], f64[1], i64[1], f64[1], u8[2], i32[1]*3,"
        " i16[1], i16[1], i8[1], i32[1], i32[1], i64, i64"
    ),
    cache=True, nogil=True,
)
def _assign_range_core(
    s_lo, s_hi, em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
    d_tab, w_tab, k_tab, row_slots_t, pair_slots_t, u_offsets, u_slots, local_id,
    bin_starts, bin_stops, bin_cstart, bin_cstop, haplotypes, first, second, penalties,
    min_pen, unknown_entry, k, tie, uninformative, obs_bin_counts,
    u_buf, t_f_d1, t_em_b, t_const_tot, t_m_all,
    sf_d1, sh_col, sem, sconst_tot, sstate_cost, sbin_cost, salpha, sbeta,
    sbest_wk, sbest_ku, sg_buf, sg_wk, sg_ku, scur_ties, sprev_ties,
    out_bstart, out_bstop, out_a, out_b, out_cat, out_n_ties,
    assignments, per_sample_cost, unknown_slots, unknown_float, summary_mask,
    seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, seg_cat, tie_offsets, tie_states, cap_segs, cap_ties,
):
    """Evaluate samples [s_lo, s_hi) of one panel via tiled unique-slot streaming + exact fallback."""
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    st_uu = n_pairs + k
    add_pen = unknown_entry if unknown_entry >= 0.0 else 0.0
    drop_pen = -unknown_entry if unknown_entry < 0.0 else 0.0
    can_cert = (n_bins == 1) or (min_pen > 0.0)
    use_tiled = (em_mode >= 2) and (n_bins > 0) and (k > 0)

    if len(tie_offsets) > 0:
        tie_offsets[0] = 0
    seg_cnt = 0
    tie_len = 0
    cert_hits = 0
    active_cnt = 0
    overflowed = False

    for s0 in range(s_lo, s_hi, _ASSIGN_TILE):
        s_len = _ASSIGN_TILE if s0 + _ASSIGN_TILE <= s_hi else s_hi - s0
        if use_tiled:
            for st in range(n_states):
                for u in range(s_len):
                    t_const_tot[st, u] = 0.0
            for u in range(s_len):
                t_m_all[u] = 0.0
            for b in range(n_bins):
                cs = bin_cstart[b]
                ce = bin_cstop[b]
                for row in range(k):
                    st_ku = n_pairs + row
                    for u in range(s_len):
                        t_f_d1[row, u] = 0.0
                        t_em_b[st_ku, u] = kw_cb[s0 + u, b]
                    for c in range(cs, ce):
                        sl = row_slots_t[c, row]
                        if sl != 0:
                            d_row = d_tab[sl]
                            k_row = k_tab[sl]
                            for u in range(s_len):
                                s = s0 + u
                                t_f_d1[row, u] += d_row[s]
                                t_em_b[st_ku, u] += k_row[s]
                for p in range(n_pairs):
                    fi = first[p]
                    fj = second[p]
                    for u in range(s_len):
                        t_em_b[p, u] = c0b[s0 + u, b] + (t_f_d1[fi, u] + t_f_d1[fj, u])
                for c in range(cs, ce):
                    uo0 = u_offsets[c]
                    uo1 = u_offsets[c + 1]
                    n_u = uo1 - uo0
                    for idx in range(n_u):
                        w_row = w_tab[u_slots[uo0 + idx]]
                        for u in range(s_len):
                            u_buf[idx, u] = w_row[s0 + u]
                    lid = local_id[c]
                    for p in range(n_pairs):
                        li = lid[p]
                        if li >= 0:
                            for u in range(s_len):
                                t_em_b[p, u] += u_buf[li, u]
                for u in range(s_len):
                    t_em_b[st_uu, u] = ww_b[s0 + u, b]
                for u in range(s_len):
                    mb = t_em_b[0, u]
                    t_const_tot[0, u] += mb
                    for st in range(1, n_states):
                        v = t_em_b[st, u]
                        t_const_tot[st, u] += v
                        if v > mb:
                            mb = v
                    t_m_all[u] += mb

        for u in range(s_len):
            s = s0 + u
            seg_offsets[s - s_lo] = seg_cnt
            if use_tiled:
                if uninformative[s]:
                    assignments[s, 0] = k
                    assignments[s, 1] = k
                    unknown_slots[s] = 2
                    unknown_float[s] = 0.0
                    per_sample_cost[s] = 0.0
                    summary_mask[s, st_uu] = 1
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

                certified = False
                if n_bins == 1:
                    certified = True
                elif can_cert:
                    switch_upper = t_m_all[u] - min_pen
                    scale = max(1.0, abs(v_const), abs(t_m_all[u]), abs(switch_upper))
                    if switch_upper < (v_const - (tie + 1e-11 * scale)):
                        certified = True

                if certified:
                    cert_hits += 1
                    active_cnt += 1
                    thr = -v_const + tie
                    a0, a1, cat, tied = band_meet(sstate_cost, thr, first, second, n_pairs, k)
                    assignments[s, 0] = a0
                    assignments[s, 1] = a1
                    unknown_slots[s] = cat
                    unknown_float[s] = float(cat)
                    per_sample_cost[s] = -v_const
                    lo = 0 if cat == 0 else (n_pairs if cat == 1 else st_uu)
                    hi = n_pairs if cat == 0 else (st_uu if cat == 1 else n_states)
                    for st in range(lo, hi):
                        if sstate_cost[st] <= thr:
                            summary_mask[s, st] = 1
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

            n_segs, ch, act, _multi_tied, thr = _assign_sample_rle(
                np.int64(s), em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
                d_tab, w_tab, k_tab, row_slots_t, pair_slots_t, bin_starts, bin_stops, bin_cstart, bin_cstop,
                haplotypes, first, second, penalties, min_pen, unknown_entry, k, tie, uninformative, obs_bin_counts,
                sf_d1, sh_col, sem, sconst_tot, sstate_cost, sbin_cost, salpha, sbeta,
                sbest_wk, sbest_ku, sg_buf, sg_wk, sg_ku, scur_ties, sprev_ties,
                assignments, per_sample_cost, unknown_slots, unknown_float, summary_mask,
                out_bstart, out_bstop, out_a, out_b, out_cat, out_n_ties,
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
                            min_rep = np.inf
                            for st in range(n_states):
                                c_st = -(a_rep[st] + b_rep_row[st])
                                if c_st < min_rep:
                                    min_rep = c_st
                            rep_thr = thr if thr >= min_rep else min_rep
                            cat_rep = int(out_cat[idx])
                            lo = 0 if cat_rep == 0 else (n_pairs if cat_rep == 1 else st_uu)
                            hi = n_pairs if cat_rep == 0 else (st_uu if cat_rep == 1 else n_states)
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
    min_pen = np.inf
    for e in range(len(penalties)):
        if penalties[e] < min_pen:
            min_pen = penalties[e]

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
        max_u = 1

    cap_segs = max(64, n * 2)
    cap_ties = max(64, n * 4)
    seg_offsets = np.zeros(n + 1, dtype=np.int32)
    seg_bstart = np.empty(cap_segs, dtype=np.int32)
    seg_bstop = np.empty(cap_segs, dtype=np.int32)
    seg_a = np.empty(cap_segs, dtype=np.int16)
    seg_b = np.empty(cap_segs, dtype=np.int16)
    seg_cat = np.empty(cap_segs, dtype=np.int8)
    tie_offsets = np.zeros(cap_segs + 1, dtype=np.int32)
    tie_states = np.empty(cap_ties, dtype=np.int32)

    assignments = np.empty((n, 2), dtype=np.int64)
    per_sample_cost = np.zeros(n, dtype=np.float64)
    unknown_slots = np.empty(n, dtype=np.int64)
    unknown_float = np.zeros(n, dtype=np.float64)
    summary_mask = np.zeros((n, n_states), dtype=np.uint8)

    b_alloc, k_alloc = max(1, n_bins), max(1, k)
    u_buf = np.empty((max_u, _ASSIGN_TILE), dtype=np.float64)
    t_f_d1 = np.empty((k_alloc, _ASSIGN_TILE), dtype=np.float64)
    t_em_b = np.empty((n_states, _ASSIGN_TILE), dtype=np.float64)
    t_const_tot = np.empty((n_states, _ASSIGN_TILE), dtype=np.float64)
    t_m_all = np.empty(_ASSIGN_TILE, dtype=np.float64)
    f_d1 = np.empty(k_alloc, dtype=np.float64)
    h_col = np.empty(k_alloc, dtype=np.int64)
    em = np.empty((b_alloc, n_states), dtype=np.float64)
    const_tot = np.empty(n_states, dtype=np.float64)
    state_cost = np.empty(n_states, dtype=np.float64)
    bin_cost = np.empty(n_states, dtype=np.float64)
    alpha = np.empty((b_alloc, n_states), dtype=np.float64)
    beta = np.empty((b_alloc, n_states), dtype=np.float64)
    best_wk = np.empty(k_alloc, dtype=np.float64)
    best_ku = np.empty(k_alloc, dtype=np.float64)
    g_buf = np.empty(n_states, dtype=np.float64)
    g_wk = np.empty(k_alloc, dtype=np.float64)
    g_ku = np.empty(k_alloc, dtype=np.float64)
    cur_ties = np.empty(n_states, dtype=np.int32)
    prev_ties = np.empty(n_states, dtype=np.int32)
    out_bstart = np.empty(b_alloc, dtype=np.int32)
    out_bstop = np.empty(b_alloc, dtype=np.int32)
    out_a = np.empty(b_alloc, dtype=np.int16)
    out_b = np.empty(b_alloc, dtype=np.int16)
    out_cat = np.empty(b_alloc, dtype=np.int8)
    out_n_ties = np.empty(b_alloc, dtype=np.int32)

    seg_cnt, tie_len, cert_hits, active_cnt, overflowed = _assign_range_core(
        np.int64(0), np.int64(n), em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
        d_tab, w_tab, k_tab, row_slots, pair_slots, u_offsets, u_slots, local_id,
        bin_starts, bin_stops, bin_cstart, bin_cstop, haplotypes, first, second, penalties,
        min_pen, unknown_entry, k, tie, uninformative, obs_bin_counts,
        u_buf, t_f_d1, t_em_b, t_const_tot, t_m_all,
        f_d1, h_col, em, const_tot, state_cost, bin_cost, alpha, beta,
        best_wk, best_ku, g_buf, g_wk, g_ku, cur_ties, prev_ties,
        out_bstart, out_bstop, out_a, out_b, out_cat, out_n_ties,
        assignments, per_sample_cost, unknown_slots, unknown_float, summary_mask,
        seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, seg_cat, tie_offsets, tie_states,
        np.int64(cap_segs), np.int64(cap_ties),
    )

    if overflowed:
        seg_bstart = np.empty(seg_cnt, dtype=np.int32)
        seg_bstop = np.empty(seg_cnt, dtype=np.int32)
        seg_a = np.empty(seg_cnt, dtype=np.int16)
        seg_b = np.empty(seg_cnt, dtype=np.int16)
        seg_cat = np.empty(seg_cnt, dtype=np.int8)
        tie_offsets = np.zeros(seg_cnt + 1, dtype=np.int32)
        tie_states = np.empty(tie_len, dtype=np.int32)
        summary_mask[:, :] = 0
        seg_cnt, tie_len, cert_hits, active_cnt, _ = _assign_range_core(
            np.int64(0), np.int64(n), em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
            d_tab, w_tab, k_tab, row_slots, pair_slots, u_offsets, u_slots, local_id,
            bin_starts, bin_stops, bin_cstart, bin_cstop, haplotypes, first, second, penalties,
            min_pen, unknown_entry, k, tie, uninformative, obs_bin_counts,
            u_buf, t_f_d1, t_em_b, t_const_tot, t_m_all,
            f_d1, h_col, em, const_tot, state_cost, bin_cost, alpha, beta,
            best_wk, best_ku, g_buf, g_wk, g_ku, cur_ties, prev_ties,
            out_bstart, out_bstop, out_a, out_b, out_cat, out_n_ties,
            assignments, per_sample_cost, unknown_slots, unknown_float, summary_mask,
            seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, seg_cat, tie_offsets, tie_states,
            np.int64(seg_cnt), np.int64(tie_len),
        )
        return (
            assignments, per_sample_cost, unknown_slots, summary_mask, unknown_float,
            seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, seg_cat, tie_offsets, tie_states,
            cert_hits, active_cnt,
        )

    return (
        assignments, per_sample_cost, unknown_slots, summary_mask, unknown_float,
        seg_offsets, seg_bstart[:seg_cnt].copy(), seg_bstop[:seg_cnt].copy(),
        seg_a[:seg_cnt].copy(), seg_b[:seg_cnt].copy(), seg_cat[:seg_cnt].copy(),
        tie_offsets[: seg_cnt + 1].copy(), tie_states[:tie_len].copy(), cert_hits, active_cnt,
    )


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
            np.zeros(b_count, dtype=np.int32), np.empty(0, dtype=np.int32), 0, 0,
        )

    min_pen = np.inf
    for e in range(len(penalties)):
        if penalties[e] < min_pen:
            min_pen = penalties[e]

    use_tiled = (em_mode >= 2) and (n_bins > 0) and (k > 0)
    if use_tiled:
        n_chunks = all_pair_slots.shape[1]
        max_sl = 0
        for p in range(b_count):
            for c in range(n_chunks):
                for j in range(n_pairs):
                    sl = all_pair_slots[p, c, j]
                    if sl > max_sl:
                        max_sl = sl
        slot_to_local = np.empty(max_sl + 1, dtype=np.int32)
        stamp = np.zeros(max_sl + 1, dtype=np.int32)
        p_u_offsets = np.zeros((b_count, n_chunks + 1), dtype=np.int32)
        p_u_slots = np.empty((b_count, max(1, n_chunks * n_pairs)), dtype=np.int32)
        p_local_id = np.empty((b_count, n_chunks, n_pairs), dtype=np.int16)
        max_u = 1
        cur_stamp = np.int64(0)
        for p in range(b_count):
            mu, cur_stamp = _fill_chunk_unique_slots(
                all_pair_slots[p], p_u_offsets[p], p_u_slots[p], p_local_id[p], slot_to_local, stamp, cur_stamp
            )
            if mu > max_u:
                max_u = mu
    else:
        p_u_offsets = np.zeros((b_count, 1), dtype=np.int32)
        p_u_slots = np.zeros((b_count, 1), dtype=np.int32)
        p_local_id = np.zeros((b_count, 1, 1), dtype=np.int16)
        max_u = 1

    w_count = workers if workers > 1 else 1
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
    t_tie_off = np.zeros((n_tasks, cap_segs + 1), dtype=np.int32)
    t_tie_st = np.empty((n_tasks, cap_ties), dtype=np.int32)
    t_n_segs = np.zeros(n_tasks, dtype=np.int32)
    t_n_ties = np.zeros(n_tasks, dtype=np.int32)
    t_overflow = np.zeros(n_tasks, dtype=np.bool_)
    t_hits = np.zeros(n_tasks, dtype=np.int64)
    t_act = np.zeros(n_tasks, dtype=np.int64)

    b_alloc, k_alloc = max(1, n_bins), max(1, k)
    w_u_buf = np.empty((n_workers, max_u, _ASSIGN_TILE), dtype=np.float64)
    w_t_f_d1 = np.empty((n_workers, k_alloc, _ASSIGN_TILE), dtype=np.float64)
    w_t_em_b = np.empty((n_workers, n_states, _ASSIGN_TILE), dtype=np.float64)
    w_t_const_tot = np.empty((n_workers, n_states, _ASSIGN_TILE), dtype=np.float64)
    w_t_m_all = np.empty((n_workers, _ASSIGN_TILE), dtype=np.float64)
    w_f_d1 = np.empty((n_workers, k_alloc), dtype=np.float64)
    w_h_col = np.empty((n_workers, k_alloc), dtype=np.int64)
    w_em = np.empty((n_workers, b_alloc, n_states), dtype=np.float64)
    w_const_tot = np.empty((n_workers, n_states), dtype=np.float64)
    w_state_cost = np.empty((n_workers, n_states), dtype=np.float64)
    w_bin_cost = np.empty((n_workers, n_states), dtype=np.float64)
    w_alpha = np.empty((n_workers, b_alloc, n_states), dtype=np.float64)
    w_beta = np.empty((n_workers, b_alloc, n_states), dtype=np.float64)
    w_best_wk = np.empty((n_workers, k_alloc), dtype=np.float64)
    w_best_ku = np.empty((n_workers, k_alloc), dtype=np.float64)
    w_g_buf = np.empty((n_workers, n_states), dtype=np.float64)
    w_g_wk = np.empty((n_workers, k_alloc), dtype=np.float64)
    w_g_ku = np.empty((n_workers, k_alloc), dtype=np.float64)
    w_cur_ties = np.empty((n_workers, n_states), dtype=np.int32)
    w_prev_ties = np.empty((n_workers, n_states), dtype=np.int32)
    w_out_bstart = np.empty((n_workers, b_alloc), dtype=np.int32)
    w_out_bstop = np.empty((n_workers, b_alloc), dtype=np.int32)
    w_out_a = np.empty((n_workers, b_alloc), dtype=np.int16)
    w_out_b = np.empty((n_workers, b_alloc), dtype=np.int16)
    w_out_cat = np.empty((n_workers, b_alloc), dtype=np.int8)
    w_out_n_ties = np.empty((n_workers, b_alloc), dtype=np.int32)

    for w in prange(n_workers):
        for t in range(w, n_tasks, n_workers):
            p = t // n_slices
            sl = t % n_slices
            s_lo = ((sl * n_tiles) // n_slices) * _ASSIGN_TILE
            s_hi = min(n, (((sl + 1) * n_tiles) // n_slices) * _ASSIGN_TILE)
            ns, nt, hits, act, ov = _assign_range_core(
                np.int64(s_lo), np.int64(s_hi), em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
                d_tab, w_tab, k_tab, all_row_slots[p], all_pair_slots[p], p_u_offsets[p], p_u_slots[p], p_local_id[p],
                bin_starts, bin_stops, bin_cstart, bin_cstop, batch[p], first, second, penalties,
                min_pen, unknown_entry, k, tie, uninformative, obs_bin_counts,
                w_u_buf[w], w_t_f_d1[w], w_t_em_b[w], w_t_const_tot[w], w_t_m_all[w],
                w_f_d1[w], w_h_col[w], w_em[w], w_const_tot[w], w_state_cost[w], w_bin_cost[w], w_alpha[w], w_beta[w],
                w_best_wk[w], w_best_ku[w], w_g_buf[w], w_g_wk[w], w_g_ku[w], w_cur_ties[w], w_prev_ties[w],
                w_out_bstart[w], w_out_bstop[w], w_out_a[w], w_out_b[w], w_out_cat[w], w_out_n_ties[w],
                assignments[p], per_sample_cost[p], unknown_slots[p], unknown_float[p], summary_mask[p],
                t_seg_off[t], t_bstart[t], t_bstop[t], t_a[t], t_b[t], t_cat[t], t_tie_off[t], t_tie_st[t],
                np.int64(cap_segs), np.int64(cap_ties),
            )
            t_n_segs[t], t_n_ties[t], t_overflow[t], t_hits[t], t_act[t] = ns, nt, ov, hits, act

    task_local_seg = np.zeros(n_tasks, dtype=np.int32)
    task_local_tie = np.zeros(n_tasks, dtype=np.int32)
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
    all_tie_offsets = np.zeros(total_segs + b_count, dtype=np.int32)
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
                tmp_tie_off = np.zeros(ns + 1, dtype=np.int32)
                _assign_range_core(
                    np.int64(s_lo), np.int64(s_hi), em_mode, log_probs, unknown_cost_by_sample, c0b, kw_cb, ww_b,
                    d_tab, w_tab, k_tab, all_row_slots[p], all_pair_slots[p], p_u_offsets[p], p_u_slots[p],
                    p_local_id[p], bin_starts, bin_stops, bin_cstart, bin_cstop, batch[p], first, second, penalties,
                    min_pen, unknown_entry, k, tie, uninformative, obs_bin_counts,
                    w_u_buf[w], w_t_f_d1[w], w_t_em_b[w], w_t_const_tot[w], w_t_m_all[w],
                    w_f_d1[w], w_h_col[w], w_em[w], w_const_tot[w], w_state_cost[w], w_bin_cost[w],
                    w_alpha[w], w_beta[w], w_best_wk[w], w_best_ku[w], w_g_buf[w], w_g_wk[w], w_g_ku[w],
                    w_cur_ties[w], w_prev_ties[w], w_out_bstart[w], w_out_bstop[w], w_out_a[w], w_out_b[w],
                    w_out_cat[w], w_out_n_ties[w],
                    assignments[p], per_sample_cost[p], unknown_slots[p], unknown_float[p], summary_mask[p],
                    tmp_seg_off, all_seg_bstart[dst_seg : dst_seg + ns], all_seg_bstop[dst_seg : dst_seg + ns],
                    all_seg_a[dst_seg : dst_seg + ns], all_seg_b[dst_seg : dst_seg + ns],
                    all_seg_cat[dst_seg : dst_seg + ns], tmp_tie_off, all_tie_states[dst_tie : dst_tie + nt],
                    np.int64(ns), np.int64(nt),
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


def tie_mask(workspace: FixedKWorkspace, haplotypes: np.ndarray) -> np.ndarray:
    """uint8[N, states] summary winning-category membership of a panel."""
    return assign(workspace, haplotypes, with_ties=True)[3]


__all__ = [
    "assign",
    "assign_from_slots",
    "assign_batch_parallel",
    "tie_mask",
    "pair_indices",
    "chunk_patterns",
    "band_meet",
    "meet_pairs",
    "assign_serial",
]
