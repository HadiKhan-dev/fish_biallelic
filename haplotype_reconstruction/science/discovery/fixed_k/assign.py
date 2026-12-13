"""A step: every sample's switch-aware max-marginal Viterbi diploid states for a fixed panel H.

States: row pairs (i, j), i <= j, row-major; a row with an unknown copy (r, U), r ascending; both
copies unknown (U, U). A state's bin emission is its summed binned log emission over Option 4B
Morgan HMM bins (Delta M <= 0.025 cM). At bin 0 a state pays ``unknown_entry`` per unknown copy;
across edge e = (b - 1, b) switching 1 homologue pays ``penalties[e]`` and switching 2 homologues
simultaneously pays ``2 * penalties[e]``, plus ``unknown_entry`` for each unknown copy the new
state holds beyond its source's.

The exact O(B * K^2) forward-backward max-marginal Viterbi DP computes the optimal path score V*
and every bin's max-marginal M[b, st] = alpha[b, st] + beta[b, st] (exact for either sign of
``unknown_entry``). When ``min_e c1[e] > 0`` and ``min_e c1[e] + unknown_entry > 0``, the exact
non-switching certificate ``(sum_b max_st e[b, st] + max(0, -2 * unknown_entry) - min_e c1[e]) <
V_const - tie`` proves that no switching path can enter the tie band, avoiding the forward-backward
pass with identical results.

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
    overloads=tuple(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=h_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=pair_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=pair_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=meta_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=meta_ro),
        )
        for h_ro in (False, True)
        for pair_ro in (False, True)
        for meta_ro in (False, True)
    ),
    cache=True,
    nogil=True,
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
    overloads=((numba.int64, numba.int64, numba.int64, numba.int64, numba.int64),),
    cache=True,
    nogil=True,
    inline="always",
)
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
    overloads=tuple(
        (
            numba.types.Array(numba.float64, 1, "C", readonly=c_ro),
            numba.float64,
            numba.types.Array(numba.int64, 1, "C", readonly=p_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=p_ro),
            numba.int64,
            numba.int64,
        )
        for c_ro in (False, True)
        for p_ro in (False, True)
    ),
    cache=True,
    nogil=True,
    inline="always",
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
    overloads=tuple(
        (
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=p_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=p_ro),
            numba.types.Array(numba.float64, 1, "C", readonly=pen_ro),
            numba.float64,
            numba.int64,
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
        )
        for p_ro in (False, True)
        for pen_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def _viterbi_12_fb_inplace(
    emissions, first, second, penalties, unknown_entry, k, alpha, beta, best_wk, best_ku, g, g_wk, g_ku
):
    """Exact O(B * K^2) 1+2-homologue forward-backward max-marginal Viterbi on (n_bins, n_states) layout."""
    n_bins, n_states = emissions.shape
    n_pairs = len(first)

    # Bin 0 (unit-stride over states)
    em0 = emissions[0]
    a0 = alpha[0]
    for p in range(n_pairs):
        a0[p] = em0[p]
    for r in range(k):
        a0[n_pairs + r] = em0[n_pairs + r] - unknown_entry
    a0[n_pairs + k] = em0[n_pairs + k] - 2.0 * unknown_entry

    # Forward pass
    for b in range(1, n_bins):
        c1 = penalties[b - 1]
        c2 = 2.0 * c1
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
        all_best = best0
        if best1 > all_best:
            all_best = best1
        if best2 > all_best:
            all_best = best2

        all_best_c2 = all_best - c2
        for p in range(n_pairs):
            i = first[p]
            j = second[p]
            s1 = best_wk[i]
            if best_wk[j] > s1:
                s1 = best_wk[j]
            if best_ku[i] > s1:
                s1 = best_ku[i]
            if best_ku[j] > s1:
                s1 = best_ku[j]
            m = a_prev[p]
            v1 = s1 - c1
            if v1 > m:
                m = v1
            if all_best_c2 > m:
                m = all_best_c2
            a_cur[p] = em_b[p] + m

        b12 = best1 if best1 > best2 else best2
        b12_c1 = b12 - c1
        c1_ku = c1 + unknown_entry
        if c1_ku < 0.0:
            c1_ku = 0.0
        c2_ku = c2 + unknown_entry
        if c2_ku < 0.0:
            c2_ku = 0.0
        c2_2u = c2 + 2.0 * unknown_entry
        if c2_2u < 0.0:
            c2_2u = 0.0
        best0_c2_u = best0 - c2_ku
        for r in range(k):
            st = n_pairs + r
            m = a_prev[st]
            v1 = best_wk[r] - c1_ku
            if v1 > m:
                m = v1
            if b12_c1 > m:
                m = b12_c1
            if best0_c2_u > m:
                m = best0_c2_u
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

        c1_ku = c1 + unknown_entry
        if c1_ku < 0.0:
            c1_ku = 0.0
        c2_ku = c2 + unknown_entry
        if c2_ku < 0.0:
            c2_ku = 0.0
        c2_2u = c2 + 2.0 * unknown_entry
        if c2_2u < 0.0:
            c2_2u = 0.0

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
        v_tmp = g0 - c2
        if v_tmp > tail_ku:
            tail_ku = v_tmp
        for r in range(k):
            st = n_pairs + r
            m = g[st]
            v1 = g_wk[r] - c1
            if v1 > m:
                m = v1
            if tail_ku > m:
                m = tail_ku
            b_cur[st] = m

        # Source (U, U)
        m = g[n_pairs + k]
        v1 = g1 - c1
        if v1 > m:
            m = v1
        v2 = g0 - c2
        if v2 > m:
            m = v2
        b_cur[n_pairs + k] = m

    return v_star


@kernel(
    overloads=tuple(
        (
            numba.types.Array(numba.float64, 2, "C", readonly=e_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=p_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=p_ro),
            numba.types.Array(numba.float64, 1, "C", readonly=pen_ro),
            numba.float64,
            numba.int64,
        )
        for e_ro in (False, True)
        for p_ro in (False, True)
        for pen_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def viterbi_12_forward_backward(emissions, first, second, penalties, unknown_entry, k):
    """Exact O(B * K^2) 1+2-homologue forward-backward max-marginal Viterbi.

    Accepts and returns ``(n_states, n_bins)`` arrays; internally computes on cache-contiguous
    ``(n_bins, n_states)`` DP state layout.
    """
    n_states, n_bins = emissions.shape
    em_work = np.empty((n_bins, n_states), dtype=np.float64)
    for st in range(n_states):
        for b in range(n_bins):
            em_work[b, st] = emissions[st, b]
    alpha_t = np.empty((n_bins, n_states), dtype=np.float64)
    beta_t = np.empty((n_bins, n_states), dtype=np.float64)
    best_wk = np.empty(k, dtype=np.float64)
    best_ku = np.empty(k, dtype=np.float64)
    g = np.empty(n_states, dtype=np.float64)
    g_wk = np.empty(k, dtype=np.float64)
    g_ku = np.empty(k, dtype=np.float64)
    v_star = _viterbi_12_fb_inplace(
        em_work, first, second, penalties, unknown_entry, k, alpha_t, beta_t, best_wk, best_ku, g, g_wk, g_ku
    )
    alpha = np.empty((n_states, n_bins), dtype=np.float64)
    beta = np.empty((n_states, n_bins), dtype=np.float64)
    marginals = np.empty((n_states, n_bins), dtype=np.float64)
    for b in range(n_bins):
        for st in range(n_states):
            a_val = alpha_t[b, st]
            b_val = beta_t[b, st]
            alpha[st, b] = a_val
            beta[st, b] = b_val
            marginals[st, b] = a_val + b_val
    return alpha, beta, marginals, v_star


@kernel(
    overloads=tuple(
        (
            numba.int64,
            numba.int64,
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.int32, 2, "C", readonly=sl_ro),
            numba.types.Array(numba.int32, 2, "C", readonly=sl_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 2, "C", readonly=h_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.int64,
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
        )
        for tab_ro, sl_ro in ((False, False),)
        for h_ro in (False,)
    ),
    cache=True,
    nogil=True,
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
    overloads=tuple(
        (
            numba.int64,
            numba.int64,
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.int32, 2, "C", readonly=sl_ro),
            numba.types.Array(numba.int32, 2, "C", readonly=sl_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 2, "C", readonly=h_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.float64, 1, "C", readonly=True),
            numba.float64,
            numba.float64,
            numba.int64,
            numba.float64,
            numba.types.Array(numba.boolean, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.int32, 1, "C", readonly=False),
            numba.types.Array(numba.int32, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.uint8, 2, "C", readonly=False),
            numba.types.Array(numba.int32, 1, "C", readonly=False),
            numba.types.Array(numba.int32, 1, "C", readonly=False),
            numba.types.Array(numba.int16, 1, "C", readonly=False),
            numba.types.Array(numba.int16, 1, "C", readonly=False),
            numba.types.Array(numba.int8, 1, "C", readonly=False),
            numba.types.Array(numba.int32, 1, "C", readonly=False),
        )
        for tab_ro, sl_ro in ((False, False),)
        for h_ro in (False,)
    ),
    cache=True,
    nogil=True,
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

    v_const = -np.inf
    for st in range(n_states):
        tot = const_tot[st]
        if st >= n_pairs:
            if st < n_pairs + k:
                tot -= unknown_entry
            else:
                tot -= 2.0 * unknown_entry
            const_tot[st] = tot
        if tot > v_const:
            v_const = tot

    certified = False
    if n_bins == 1:
        certified = True
    elif min_pen > 0.0 and (min_pen + unknown_entry) > 0.0:
        # Exact upper bound on ANY switching path:
        # - unknown_entry >= 0: initial cost >= 0 and every switching edge costs >= min_pen -> m_all - min_pen.
        # - unknown_entry < 0 and min_pen + unknown_entry > 0: every edge costs >= 0; starting at (U, U) gains
        #   -2*unknown_entry and pays >= min_pen on its first departure; starting at (r, U) gains -unknown_entry and
        #   pays >= min_pen + unknown_entry on a switch; starting at (i, j) pays >= min_pen + unknown_entry.
        #   In all cases, initial + edge transitions <= -2*unknown_entry - min_pen.
        u_bonus = -2.0 * unknown_entry if unknown_entry < 0.0 else 0.0
        switch_upper = m_all + u_bonus - min_pen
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
        for st in range(n_states):
            bin_cost[st] = -(a_b[st] + b_b[st])
        a0, a1, cat, tied = band_meet(bin_cost, thr, first, second, n_pairs, k)
        nb_obs = obs_bin_counts[s, b]
        obs_tot += nb_obs
        obs_unk += float(nb_obs) * float(cat)

        if tied > 1:
            lo = 0 if cat == 0 else (n_pairs if cat == 1 else n_pairs + k)
            hi = n_pairs if cat == 0 else (n_pairs + k if cat == 1 else n_states)
            ti = 0
            for st in range(lo, hi):
                if bin_cost[st] <= thr:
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
        cat_rep = int(out_cat[best_seg])
        lo = 0 if cat_rep == 0 else (n_pairs if cat_rep == 1 else n_pairs + k)
        hi = n_pairs if cat_rep == 0 else (n_pairs + k if cat_rep == 1 else n_states)
        for st in range(lo, hi):
            if -(a_rep[st] + b_rep_row[st]) <= thr:
                summary_mask[s, st] = 1

    has_multi_seg_ties = (n_segs > 1) and any_tied
    return n_segs, 0, 1, has_multi_seg_ties, thr


@kernel(
    overloads=tuple(
        (
            numba.int64,
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.int32, 2, "C", readonly=sl_ro),
            numba.types.Array(numba.int32, 2, "C", readonly=sl_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 2, "C", readonly=h_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.float64, 1, "C", readonly=True),
            numba.float64,
            numba.int64,
            numba.float64,
            numba.types.Array(numba.boolean, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 2, "C", readonly=True),
        )
        for tab_ro, sl_ro in ((False, False),)
        for h_ro in (False,)
    ),
    cache=True,
    nogil=True,
)
def assign_serial(
    em_mode,
    log_probs,
    unknown_cost_by_sample,
    c0b,
    kw_cb,
    ww_b,
    d_tab,
    w_tab,
    k_tab,
    row_slots,
    pair_slots,
    bin_starts,
    bin_stops,
    bin_cstart,
    bin_cstop,
    haplotypes,
    first,
    second,
    penalties,
    unknown_entry,
    k,
    tie,
    uninformative,
    obs_bin_counts,
):
    """One-thread Option 4B + H4 A-step reusing one scratch slab across all samples."""
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1

    min_pen = np.inf
    for e in range(len(penalties)):
        if penalties[e] < min_pen:
            min_pen = penalties[e]

    max_segs = max(1, n * max(1, n_bins))
    seg_offsets = np.zeros(n + 1, dtype=np.int32)
    seg_bstart = np.empty(max_segs, dtype=np.int32)
    seg_bstop = np.empty(max_segs, dtype=np.int32)
    seg_a = np.empty(max_segs, dtype=np.int16)
    seg_b = np.empty(max_segs, dtype=np.int16)
    seg_cat = np.empty(max_segs, dtype=np.int8)
    tie_offsets = np.zeros(max_segs + 1, dtype=np.int32)
    tie_cap = max(64, n * 4)
    tie_states = np.empty(tie_cap, dtype=np.int32)
    tie_len = 0

    assignments = np.empty((n, 2), dtype=np.int64)
    per_sample_cost = np.zeros(n, dtype=np.float64)
    unknown_slots = np.empty(n, dtype=np.int64)
    unknown_float = np.zeros(n, dtype=np.float64)
    summary_mask = np.zeros((n, n_states), dtype=np.uint8)

    b_alloc = max(1, n_bins)
    k_alloc = max(1, k)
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

    seg_cnt = 0
    cert_hits = 0
    active_cnt = 0

    for s in range(n):
        seg_offsets[s] = seg_cnt
        n_segs, ch, act, multi_tied, thr = _assign_sample_rle(
            np.int64(s),
            em_mode,
            log_probs,
            unknown_cost_by_sample,
            c0b,
            kw_cb,
            ww_b,
            d_tab,
            w_tab,
            k_tab,
            row_slots,
            pair_slots,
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
        )
        cert_hits += ch
        active_cnt += act
        for idx in range(n_segs):
            seg_bstart[seg_cnt] = out_bstart[idx]
            seg_bstop[seg_cnt] = out_bstop[idx]
            seg_a[seg_cnt] = out_a[idx]
            seg_b[seg_cnt] = out_b[idx]
            seg_cat[seg_cnt] = out_cat[idx]
            nt = out_n_ties[idx]
            if nt > 1:
                if tie_len + nt > tie_cap:
                    new_cap = tie_cap * 2
                    while new_cap < tie_len + nt:
                        new_cap *= 2
                    grown = np.empty(new_cap, dtype=np.int32)
                    grown[:tie_len] = tie_states[:tie_len]
                    tie_states = grown
                    tie_cap = new_cap
                if n_segs == 1:
                    for st in range(n_states):
                        if summary_mask[s, st] != 0:
                            tie_states[tie_len] = st
                            tie_len += 1
                else:
                    b_rep = out_bstart[idx]
                    a_rep = alpha[b_rep]
                    b_rep_row = beta[b_rep]
                    cat_rep = int(out_cat[idx])
                    lo = 0 if cat_rep == 0 else (n_pairs if cat_rep == 1 else n_pairs + k)
                    hi = n_pairs if cat_rep == 0 else (n_pairs + k if cat_rep == 1 else n_states)
                    for st in range(lo, hi):
                        if -(a_rep[st] + b_rep_row[st]) <= thr:
                            tie_states[tie_len] = st
                            tie_len += 1
            tie_offsets[seg_cnt + 1] = tie_len
            seg_cnt += 1

    seg_offsets[n] = seg_cnt
    return (
        assignments,
        per_sample_cost,
        unknown_slots,
        summary_mask,
        unknown_float,
        seg_offsets,
        seg_bstart[:seg_cnt].copy(),
        seg_bstop[:seg_cnt].copy(),
        seg_a[:seg_cnt].copy(),
        seg_b[:seg_cnt].copy(),
        seg_cat[:seg_cnt].copy(),
        tie_offsets[: seg_cnt + 1].copy(),
        tie_states[:tie_len].copy(),
        cert_hits,
        active_cnt,
    )


@kernel(
    overloads=tuple(
        (
            numba.int64,
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.int32, 2, "C", readonly=sl_ro),
            numba.types.Array(numba.int32, 2, "C", readonly=sl_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 2, "C", readonly=h_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.float64, 1, "C", readonly=True),
            numba.float64,
            numba.int64,
            numba.float64,
            numba.types.Array(numba.boolean, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 2, "C", readonly=True),
            numba.int64,
        )
        for tab_ro, sl_ro in ((False, False),)
        for h_ro in (False,)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _assign_parallel_pass(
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
    unknown_entry,
    k,
    tie,
    uninformative,
    obs_bin_counts,
    workers,
):
    """Sample-parallel pass with preallocated per-worker scratch slabs (zero allocations inside prange)."""
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    b_alloc = max(1, n_bins)
    k_alloc = max(1, k)

    min_pen = np.inf
    for e in range(len(penalties)):
        if penalties[e] < min_pen:
            min_pen = penalties[e]

    assignments = np.empty((n, 2), dtype=np.int64)
    per_sample_cost = np.zeros(n, dtype=np.float64)
    unknown_slots = np.empty(n, dtype=np.int64)
    unknown_float = np.zeros(n, dtype=np.float64)
    summary_mask = np.zeros((n, n_states), dtype=np.uint8)

    p_bstart = np.empty((n, b_alloc), dtype=np.int32)
    p_bstop = np.empty((n, b_alloc), dtype=np.int32)
    p_a = np.empty((n, b_alloc), dtype=np.int16)
    p_b = np.empty((n, b_alloc), dtype=np.int16)
    p_cat = np.empty((n, b_alloc), dtype=np.int8)
    p_n_ties = np.empty((n, b_alloc), dtype=np.int32)
    p_n_segs = np.empty(n, dtype=np.int32)
    p_multi_tied = np.zeros(n, dtype=np.bool_)
    p_thr = np.zeros(n, dtype=np.float64)
    cert_hits = 0
    active_cnt = 0

    if n > 0:
        n_workers = workers if workers > 1 else 1
        if n_workers > n:
            n_workers = n
        block_size = 8 if n >= 8 * n_workers else max(1, n // n_workers)
        n_blocks = (n + block_size - 1) // block_size
        if n_workers > n_blocks:
            n_workers = n_blocks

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

        for w in prange(n_workers):
            f_d1 = w_f_d1[w]
            h_col = w_h_col[w]
            em = w_em[w]
            const_tot = w_const_tot[w]
            state_cost = w_state_cost[w]
            bin_cost = w_bin_cost[w]
            alpha = w_alpha[w]
            beta = w_beta[w]
            best_wk = w_best_wk[w]
            best_ku = w_best_ku[w]
            g_buf = w_g_buf[w]
            g_wk = w_g_wk[w]
            g_ku = w_g_ku[w]
            cur_ties = w_cur_ties[w]
            prev_ties = w_prev_ties[w]
            local_hits = 0
            local_act = 0
            for blk in range(w, n_blocks, n_workers):
                s_lo = blk * block_size
                s_hi = s_lo + block_size
                if s_hi > n:
                    s_hi = n
                for s in range(s_lo, s_hi):
                    n_segs, ch, act, multi_tied, thr = _assign_sample_rle(
                        np.int64(s),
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
                        p_bstart[s],
                        p_bstop[s],
                        p_a[s],
                        p_b[s],
                        p_cat[s],
                        p_n_ties[s],
                    )
                    p_n_segs[s] = n_segs
                    p_multi_tied[s] = multi_tied
                    p_thr[s] = thr
                    local_hits += ch
                    local_act += act
            cert_hits += local_hits
            active_cnt += local_act

    return (
        assignments,
        per_sample_cost,
        unknown_slots,
        summary_mask,
        unknown_float,
        p_bstart,
        p_bstop,
        p_a,
        p_b,
        p_cat,
        p_n_ties,
        p_n_segs,
        p_multi_tied,
        p_thr,
        cert_hits,
        active_cnt,
    )


@kernel(
    overloads=tuple(
        (
            numba.int64,
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.int32, 2, "C", readonly=sl_ro),
            numba.types.Array(numba.int32, 2, "C", readonly=sl_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 2, "C", readonly=h_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.float64, 1, "C", readonly=True),
            numba.float64,
            numba.int64,
            numba.types.Array(numba.uint8, 2, "C", readonly=False),
            numba.types.Array(numba.int32, 2, "C", readonly=False),
            numba.types.Array(numba.int32, 2, "C", readonly=False),
            numba.types.Array(numba.int16, 2, "C", readonly=False),
            numba.types.Array(numba.int16, 2, "C", readonly=False),
            numba.types.Array(numba.int8, 2, "C", readonly=False),
            numba.types.Array(numba.int32, 2, "C", readonly=False),
            numba.types.Array(numba.int32, 1, "C", readonly=False),
            numba.types.Array(numba.boolean, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.int64,
        )
        for tab_ro, sl_ro in ((False, False),)
        for h_ro in (False,)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _compact_parallel_rle(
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
    unknown_entry,
    k,
    summary_mask,
    p_bstart,
    p_bstop,
    p_a,
    p_b,
    p_cat,
    p_n_ties,
    p_n_segs,
    p_multi_tied,
    p_thr,
    workers,
):
    """Parallel compaction of per-sample RLE outputs into flat CSR arrays; parallel refill for multi-segment ties."""
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1

    seg_offsets = np.zeros(n + 1, dtype=np.int32)
    tie_base = np.zeros(n + 1, dtype=np.int32)
    multi_idx = np.empty(n, dtype=np.int64)
    n_multi = 0
    for s in range(n):
        ns = p_n_segs[s]
        seg_offsets[s + 1] = seg_offsets[s] + ns
        sties = 0
        for idx in range(ns):
            nt = p_n_ties[s, idx]
            if nt > 1:
                sties += nt
        tie_base[s + 1] = tie_base[s] + sties
        if p_multi_tied[s]:
            multi_idx[n_multi] = s
            n_multi += 1

    total_segs = int(seg_offsets[n])
    total_ties = int(tie_base[n])
    seg_bstart = np.empty(total_segs, dtype=np.int32)
    seg_bstop = np.empty(total_segs, dtype=np.int32)
    seg_a = np.empty(total_segs, dtype=np.int16)
    seg_b = np.empty(total_segs, dtype=np.int16)
    seg_cat = np.empty(total_segs, dtype=np.int8)
    tie_offsets = np.zeros(total_segs + 1, dtype=np.int32)
    tie_states = np.empty(total_ties, dtype=np.int32)

    if n > 0:
        n_copy_workers = workers if workers > 1 else 1
        if n_copy_workers > n:
            n_copy_workers = n
        for w in prange(n_copy_workers):
            s_lo = (w * n) // n_copy_workers
            s_hi = ((w + 1) * n) // n_copy_workers
            for s in range(s_lo, s_hi):
                if p_multi_tied[s]:
                    continue
                ns = p_n_segs[s]
                seg_pos = int(seg_offsets[s])
                tie_pos = int(tie_base[s])
                for idx in range(ns):
                    seg_bstart[seg_pos] = p_bstart[s, idx]
                    seg_bstop[seg_pos] = p_bstop[s, idx]
                    seg_a[seg_pos] = p_a[s, idx]
                    seg_b[seg_pos] = p_b[s, idx]
                    seg_cat[seg_pos] = p_cat[s, idx]
                    if p_n_ties[s, idx] > 1:
                        for st in range(n_states):
                            if summary_mask[s, st] != 0:
                                tie_states[tie_pos] = st
                                tie_pos += 1
                    tie_offsets[seg_pos + 1] = tie_pos
                    seg_pos += 1

    if n_multi > 0:
        b_alloc = max(1, n_bins)
        k_alloc = max(1, k)
        refill_workers = workers if workers > 1 else 1
        if refill_workers > n_multi:
            refill_workers = n_multi
        w_f_d1 = np.empty((refill_workers, k_alloc), dtype=np.float64)
        w_h_col = np.empty((refill_workers, k_alloc), dtype=np.int64)
        w_em = np.empty((refill_workers, b_alloc, n_states), dtype=np.float64)
        w_alpha = np.empty((refill_workers, b_alloc, n_states), dtype=np.float64)
        w_beta = np.empty((refill_workers, b_alloc, n_states), dtype=np.float64)
        w_best_wk = np.empty((refill_workers, k_alloc), dtype=np.float64)
        w_best_ku = np.empty((refill_workers, k_alloc), dtype=np.float64)
        w_g_buf = np.empty((refill_workers, n_states), dtype=np.float64)
        w_g_wk = np.empty((refill_workers, k_alloc), dtype=np.float64)
        w_g_ku = np.empty((refill_workers, k_alloc), dtype=np.float64)

        for rw in prange(refill_workers):
            f_d1 = w_f_d1[rw]
            h_col = w_h_col[rw]
            em = w_em[rw]
            alpha = w_alpha[rw]
            beta = w_beta[rw]
            best_wk = w_best_wk[rw]
            best_ku = w_best_ku[rw]
            g_buf = w_g_buf[rw]
            g_wk = w_g_wk[rw]
            g_ku = w_g_ku[rw]
            for mi in range(rw, n_multi, refill_workers):
                s = multi_idx[mi]
                ns = p_n_segs[s]
                seg_pos = int(seg_offsets[s])
                tie_pos = int(tie_base[s])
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
                _viterbi_12_fb_inplace(
                    em, first, second, penalties, unknown_entry, k, alpha, beta, best_wk, best_ku, g_buf, g_wk, g_ku
                )
                thr = p_thr[s]
                for idx in range(ns):
                    seg_bstart[seg_pos] = p_bstart[s, idx]
                    seg_bstop[seg_pos] = p_bstop[s, idx]
                    seg_a[seg_pos] = p_a[s, idx]
                    seg_b[seg_pos] = p_b[s, idx]
                    seg_cat[seg_pos] = p_cat[s, idx]
                    if p_n_ties[s, idx] > 1:
                        b_rep = p_bstart[s, idx]
                        a_rep = alpha[b_rep]
                        b_rep_row = beta[b_rep]
                        cat_rep = int(p_cat[s, idx])
                        lo = 0 if cat_rep == 0 else (n_pairs if cat_rep == 1 else n_pairs + k)
                        hi = n_pairs if cat_rep == 0 else (n_pairs + k if cat_rep == 1 else n_states)
                        for st in range(lo, hi):
                            if -(a_rep[st] + b_rep_row[st]) <= thr:
                                tie_states[tie_pos] = st
                                tie_pos += 1
                    tie_offsets[seg_pos + 1] = tie_pos
                    seg_pos += 1

    return seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, seg_cat, tie_offsets, tie_states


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
            assignments,
            cost,
            unknown_slots,
            mask,
            unknown_float,
            p_bstart,
            p_bstop,
            p_a,
            p_b,
            p_cat,
            p_n_ties,
            p_n_segs,
            p_multi_tied,
            p_thr,
            cert_hits,
            active_cnt,
        ) = _assign_parallel_pass(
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
            workers,
        )
        (
            seg_offsets,
            seg_bstart,
            seg_bstop,
            seg_a,
            seg_b,
            seg_cat,
            tie_offsets,
            tie_states,
        ) = _compact_parallel_rle(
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
            mask,
            p_bstart,
            p_bstop,
            p_a,
            p_b,
            p_cat,
            p_n_ties,
            p_n_segs,
            p_multi_tied,
            p_thr,
            workers,
        )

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
    "tie_mask",
    "pair_indices",
    "chunk_patterns",
    "band_meet",
    "meet_pairs",
    "viterbi_12_forward_backward",
    "assign_serial",
]
