"""A step: every sample's switch-aware max-marginal Viterbi diploid states for a fixed panel H.

States: row pairs (i, j), i <= j, row-major; a row with an unknown copy (r, U), r ascending; both
copies unknown (U, U). A state's bin emission is its summed binned log emission over Option 4B
Morgan HMM bins (Delta M <= 0.025 cM). At bin 0 a state pays ``unknown_entry`` per unknown copy;
across edge e = (b - 1, b) switching 1 homologue pays ``penalties[e]`` and switching 2 homologues
simultaneously pays ``2 * penalties[e]``, plus ``unknown_entry`` for each unknown copy the new
state holds beyond its source's.

The exact O(B * K^2) forward-backward max-marginal Viterbi DP computes the optimal path score V*
and every bin's max-marginal M[st, b] = alpha[st, b] + beta[st, b] (exact for either sign of
``unknown_entry``). When ``unknown_entry >= 0`` and ``(sum_b max_st e[st, b] - min_e c1[e]) <
V_const - tie``, the non-switching certificate proves that no switching path can enter the tie
band, avoiding the forward-backward pass with bit-identical results.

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
    overloads=tuple(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=h_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=p_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=p_ro),
            numba.int64,
            numba.int64,
        )
        for h_ro in (False, True)
        for p_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def haplotype_patterns(haplotypes, first, second, snps_per_bin, n_bins):
    """Legacy fixed-width allele patterns (bit t = site t of the bin), retained for compatibility."""
    k, length = haplotypes.shape
    row_patterns = np.zeros((k, n_bins), dtype=np.int64)
    pair_patterns = np.empty((first.shape[0], n_bins), dtype=np.int64)
    for row in range(k):
        for b in range(n_bins):
            pattern = 0
            for t in range(snps_per_bin):
                site = b * snps_per_bin + t
                if site < length and haplotypes[row, site] == 1:
                    pattern |= 1 << t
            row_patterns[row, b] = pattern
    for p in range(first.shape[0]):
        for b in range(n_bins):
            pair_patterns[p, b] = row_patterns[first[p], b] & row_patterns[second[p], b]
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
    """Exact O(B * K^2) 1+2-homologue forward-backward max-marginal Viterbi writing alpha & beta in place."""
    n_states, n_bins = emissions.shape
    n_pairs = len(first)

    # Bin 0
    for p in range(n_pairs):
        alpha[p, 0] = emissions[p, 0]
    for r in range(k):
        alpha[n_pairs + r, 0] = emissions[n_pairs + r, 0] - unknown_entry
    alpha[n_pairs + k, 0] = emissions[n_pairs + k, 0] - 2.0 * unknown_entry

    # Forward pass
    for b in range(1, n_bins):
        c1 = penalties[b - 1]
        c2 = 2.0 * c1
        for r in range(k):
            best_wk[r] = -np.inf
        best0 = -np.inf
        for p in range(n_pairs):
            v = alpha[p, b - 1]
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
            v = alpha[n_pairs + r, b - 1]
            best_ku[r] = v
            if v > best1:
                best1 = v
        best2 = alpha[n_pairs + k, b - 1]
        all_best = best0
        if best1 > all_best:
            all_best = best1
        if best2 > all_best:
            all_best = best2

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
            m = alpha[p, b - 1]
            v1 = s1 - c1
            if v1 > m:
                m = v1
            v2 = all_best - c2
            if v2 > m:
                m = v2
            alpha[p, b] = emissions[p, b] + m

        b12 = best1 if best1 > best2 else best2
        for r in range(k):
            m = alpha[n_pairs + r, b - 1]
            v1 = best_wk[r] - c1 - unknown_entry
            if v1 > m:
                m = v1
            v2 = b12 - c1
            if v2 > m:
                m = v2
            v3 = best0 - c2 - unknown_entry
            if v3 > m:
                m = v3
            alpha[n_pairs + r, b] = emissions[n_pairs + r, b] + m

        m = alpha[n_pairs + k, b - 1]
        v1 = best1 - c1 - unknown_entry
        if v1 > m:
            m = v1
        v2 = best0 - c2 - 2.0 * unknown_entry
        if v2 > m:
            m = v2
        alpha[n_pairs + k, b] = emissions[n_pairs + k, b] + m

    v_star = -np.inf
    last = n_bins - 1
    for st in range(n_states):
        beta[st, last] = 0.0
        if alpha[st, last] > v_star:
            v_star = alpha[st, last]

    # Backward pass
    for b in range(n_bins - 2, -1, -1):
        c1 = penalties[b]
        c2 = 2.0 * c1
        for st in range(n_states):
            g[st] = beta[st, b + 1] + emissions[st, b + 1]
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
        v_tmp = g1 - c2 - unknown_entry
        if v_tmp > d2_pair:
            d2_pair = v_tmp
        v_tmp = g2 - c2 - 2.0 * unknown_entry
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
            v2 = ku_ij - c1 - unknown_entry
            if v2 > m:
                m = v2
            if d2_pair > m:
                m = d2_pair
            beta[p, b] = m

        # Source (r, U)
        tail_ku = g1 - c1
        v_tmp = g2 - c1 - unknown_entry
        if v_tmp > tail_ku:
            tail_ku = v_tmp
        v_tmp = g0 - c2
        if v_tmp > tail_ku:
            tail_ku = v_tmp
        for r in range(k):
            m = g[n_pairs + r]
            v1 = g_wk[r] - c1
            if v1 > m:
                m = v1
            if tail_ku > m:
                m = tail_ku
            beta[n_pairs + r, b] = m

        # Source (U, U)
        m = g[n_pairs + k]
        v1 = g1 - c1
        if v1 > m:
            m = v1
        v2 = g0 - c2
        if v2 > m:
            m = v2
        beta[n_pairs + k, b] = m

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

    Returns ``(alpha, beta, marginals, v_star)`` where ``marginals = alpha + beta`` satisfies
    ``max_st marginals[st, b] == v_star`` at every bin ``b`` and matches brute-force O(B * S^2)
    multiset-edit-distance DP for any sign of ``unknown_entry`` and any ``penalties >= 0``.
    """
    n_states, n_bins = emissions.shape
    em_work = np.ascontiguousarray(emissions)
    alpha = np.empty((n_states, n_bins), dtype=np.float64)
    beta = np.empty((n_states, n_bins), dtype=np.float64)
    best_wk = np.empty(k, dtype=np.float64)
    best_ku = np.empty(k, dtype=np.float64)
    g = np.empty(n_states, dtype=np.float64)
    g_wk = np.empty(k, dtype=np.float64)
    g_ku = np.empty(k, dtype=np.float64)
    v_star = _viterbi_12_fb_inplace(
        em_work, first, second, penalties, unknown_entry, k, alpha, beta, best_wk, best_ku, g, g_wk, g_ku
    )
    marginals = alpha + beta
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
            numba.types.Array(numba.float64, 2, "C", readonly=False),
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
    row_slots,
    pair_slots,
    bin_starts,
    bin_stops,
    bin_cstart,
    bin_cstop,
    haplotypes,
    first,
    second,
    k,
    f_d1,
    em,
):
    """Fill em[n_states, n_bins] for sample s across all Option 4B modes:
    0: all_unit & one_chunk_per_bin (1 site per bin, direct log_probs lookup, 0 table reads)
    1: all_unit & multi-site bins (direct per-site log_probs sum, 0 table reads)
    2: one_chunk_per_bin (direct chunk-table read, no inner chunk loop)
    3: multi-chunk bins (sum over bin's chunks)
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
            for p in range(n_pairs):
                g = haplotypes[first[p], b] + haplotypes[second[p], b]
                em[p, b] = lp0 if g == 0 else (lp1 if g == 1 else lp2)
            for row in range(k):
                em[n_pairs + row, b] = u0 if haplotypes[row, b] == 0 else u1
            em[st_uu, b] = ww_b[s, b]
    elif em_mode == 1:
        for b in range(n_bins):
            s0 = bin_starts[b]
            s1 = bin_stops[b]
            for p in range(n_pairs):
                i = first[p]
                j = second[p]
                acc = 0.0
                for l in range(s0, s1):
                    acc += log_probs[s, l, haplotypes[i, l] + haplotypes[j, l]]
                em[p, b] = acc
            for row in range(k):
                acc = 0.0
                for l in range(s0, s1):
                    acc -= unknown_cost_by_sample[s, haplotypes[row, l], l]
                em[n_pairs + row, b] = acc
            em[st_uu, b] = ww_b[s, b]
    elif em_mode == 2:
        for row in range(k):
            for b in range(n_bins):
                f_d1[row, b] = d_tab[row_slots[row, b], s]
        for p in range(n_pairs):
            i = first[p]
            j = second[p]
            for b in range(n_bins):
                em[p, b] = (c0b[s, b] + w_tab[pair_slots[p, b], s]) + (f_d1[i, b] + f_d1[j, b])
        for row in range(k):
            st = n_pairs + row
            for b in range(n_bins):
                em[st, b] = kw_cb[s, b] + k_tab[row_slots[row, b], s]
        for b in range(n_bins):
            em[st_uu, b] = ww_b[s, b]
    else:
        for row in range(k):
            for b in range(n_bins):
                acc = 0.0
                for c in range(bin_cstart[b], bin_cstop[b]):
                    acc += d_tab[row_slots[row, c], s]
                f_d1[row, b] = acc
        for p in range(n_pairs):
            i = first[p]
            j = second[p]
            for b in range(n_bins):
                w_acc = 0.0
                for c in range(bin_cstart[b], bin_cstop[b]):
                    w_acc += w_tab[pair_slots[p, c], s]
                em[p, b] = (c0b[s, b] + w_acc) + (f_d1[i, b] + f_d1[j, b])
        for row in range(k):
            st = n_pairs + row
            for b in range(n_bins):
                k_acc = 0.0
                for c in range(bin_cstart[b], bin_cstop[b]):
                    k_acc += k_tab[row_slots[row, c], s]
                em[st, b] = kw_cb[s, b] + k_acc
        for b in range(n_bins):
            em[st_uu, b] = ww_b[s, b]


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
            numba.types.Array(numba.float64, 2, "C", readonly=False),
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
        row_slots,
        pair_slots,
        bin_starts,
        bin_stops,
        bin_cstart,
        bin_cstop,
        haplotypes,
        first,
        second,
        k,
        f_d1,
        em,
    )

    # Constant-path scores and proven zero-forward-zero-backward non-switching certificate.
    v_const = -np.inf
    for st in range(n_states):
        tot = 0.0
        for b in range(n_bins):
            tot += em[st, b]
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
    elif unknown_entry >= 0.0 and min_pen > 0.0:
        m_all = 0.0
        for b in range(n_bins):
            mb = em[0, b]
            for st in range(1, n_states):
                if em[st, b] > mb:
                    mb = em[st, b]
            m_all += mb
        scale = abs(v_const)
        if abs(m_all) > scale:
            scale = abs(m_all)
        if 1.0 > scale:
            scale = 1.0
        cert_tol = tie + 1e-11 * scale
        if (m_all - min_pen) < (v_const - cert_tol):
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
        for st in range(n_states):
            bin_cost[st] = -(alpha[st, b] + beta[st, b])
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

    # Dominant segment by observed site count for summary assignment and summary_mask.
    best_seg_obs = -1
    best_seg = 0
    for idx in range(n_segs):
        cnt_obs = 0
        for bb in range(out_bstart[idx], out_bstop[idx]):
            cnt_obs += obs_bin_counts[s, bb]
        if cnt_obs > best_seg_obs:
            best_seg_obs = cnt_obs
            best_seg = idx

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
        cat_rep = int(out_cat[best_seg])
        lo = 0 if cat_rep == 0 else (n_pairs if cat_rep == 1 else n_pairs + k)
        hi = n_pairs if cat_rep == 0 else (n_pairs + k if cat_rep == 1 else n_states)
        for st in range(lo, hi):
            if -(alpha[st, b_rep] + beta[st, b_rep]) <= thr:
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
    f_d1 = np.empty((k_alloc, b_alloc), dtype=np.float64)
    em = np.empty((n_states, b_alloc), dtype=np.float64)
    const_tot = np.empty(n_states, dtype=np.float64)
    state_cost = np.empty(n_states, dtype=np.float64)
    bin_cost = np.empty(n_states, dtype=np.float64)
    alpha = np.empty((n_states, b_alloc), dtype=np.float64)
    beta = np.empty((n_states, b_alloc), dtype=np.float64)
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
                    cat_rep = int(out_cat[idx])
                    lo = 0 if cat_rep == 0 else (n_pairs if cat_rep == 1 else n_pairs + k)
                    hi = n_pairs if cat_rep == 0 else (n_pairs + k if cat_rep == 1 else n_states)
                    for st in range(lo, hi):
                        if -(alpha[st, b_rep] + beta[st, b_rep]) <= thr:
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
    """Sample-parallel pass filling per-sample RLE scratch (bit-identical to assign_serial)."""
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

    for s in prange(n):
        f_d1 = np.empty((k_alloc, b_alloc), dtype=np.float64)
        em = np.empty((n_states, b_alloc), dtype=np.float64)
        const_tot = np.empty(n_states, dtype=np.float64)
        state_cost = np.empty(n_states, dtype=np.float64)
        bin_cost = np.empty(n_states, dtype=np.float64)
        alpha = np.empty((n_states, b_alloc), dtype=np.float64)
        beta = np.empty((n_states, b_alloc), dtype=np.float64)
        best_wk = np.empty(k_alloc, dtype=np.float64)
        best_ku = np.empty(k_alloc, dtype=np.float64)
        g_buf = np.empty(n_states, dtype=np.float64)
        g_wk = np.empty(k_alloc, dtype=np.float64)
        g_ku = np.empty(k_alloc, dtype=np.float64)
        cur_ties = np.empty(n_states, dtype=np.int32)
        prev_ties = np.empty(n_states, dtype=np.int32)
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
        cert_hits += ch
        active_cnt += act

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
        )
        for tab_ro, sl_ro in ((False, False),)
        for h_ro in (False,)
    ),
    cache=True,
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
):
    """Compact per-sample parallel RLE outputs into flat CSR arrays; refill rare multi-segment ties."""
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1

    total_segs = 0
    total_ties = 0
    for s in range(n):
        ns = p_n_segs[s]
        total_segs += ns
        for idx in range(ns):
            if p_n_ties[s, idx] > 1:
                total_ties += p_n_ties[s, idx]

    seg_offsets = np.zeros(n + 1, dtype=np.int32)
    seg_bstart = np.empty(total_segs, dtype=np.int32)
    seg_bstop = np.empty(total_segs, dtype=np.int32)
    seg_a = np.empty(total_segs, dtype=np.int16)
    seg_b = np.empty(total_segs, dtype=np.int16)
    seg_cat = np.empty(total_segs, dtype=np.int8)
    tie_offsets = np.zeros(total_segs + 1, dtype=np.int32)
    tie_states = np.empty(total_ties, dtype=np.int32)

    has_any_refill = False
    for s in range(n):
        if p_multi_tied[s]:
            has_any_refill = True
            break

    b_alloc = max(1, n_bins)
    k_alloc = max(1, k)
    if has_any_refill:
        f_d1 = np.empty((k_alloc, b_alloc), dtype=np.float64)
        em = np.empty((n_states, b_alloc), dtype=np.float64)
        alpha = np.empty((n_states, b_alloc), dtype=np.float64)
        beta = np.empty((n_states, b_alloc), dtype=np.float64)
        best_wk = np.empty(k_alloc, dtype=np.float64)
        best_ku = np.empty(k_alloc, dtype=np.float64)
        g_buf = np.empty(n_states, dtype=np.float64)
        g_wk = np.empty(k_alloc, dtype=np.float64)
        g_ku = np.empty(k_alloc, dtype=np.float64)
    else:
        f_d1 = np.empty((1, 1), dtype=np.float64)
        em = np.empty((1, 1), dtype=np.float64)
        alpha = np.empty((1, 1), dtype=np.float64)
        beta = np.empty((1, 1), dtype=np.float64)
        best_wk = np.empty(1, dtype=np.float64)
        best_ku = np.empty(1, dtype=np.float64)
        g_buf = np.empty(1, dtype=np.float64)
        g_wk = np.empty(1, dtype=np.float64)
        g_ku = np.empty(1, dtype=np.float64)

    seg_pos = 0
    tie_pos = 0
    for s in range(n):
        seg_offsets[s] = seg_pos
        ns = p_n_segs[s]
        if p_multi_tied[s]:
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
                row_slots,
                pair_slots,
                bin_starts,
                bin_stops,
                bin_cstart,
                bin_cstop,
                haplotypes,
                first,
                second,
                k,
                f_d1,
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
                    cat_rep = int(p_cat[s, idx])
                    lo = 0 if cat_rep == 0 else (n_pairs if cat_rep == 1 else n_pairs + k)
                    hi = n_pairs if cat_rep == 0 else (n_pairs + k if cat_rep == 1 else n_states)
                    for st in range(lo, hi):
                        if -(alpha[st, b_rep] + beta[st, b_rep]) <= thr:
                            tie_states[tie_pos] = st
                            tie_pos += 1
                tie_offsets[seg_pos + 1] = tie_pos
                seg_pos += 1
        else:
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
    seg_offsets[n] = seg_pos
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, BinAssignments]:
    """Run the Option 4B + H4 A-step from already-populated chunk slots."""
    h = np.ascontiguousarray(haplotypes, dtype=np.int64)
    if not h.flags.writeable:
        h = h.copy()
    row_slots = np.ascontiguousarray(row_slots, dtype=np.int32)
    if not row_slots.flags.writeable:
        row_slots = row_slots.copy()
    pair_slots = np.ascontiguousarray(pair_slots, dtype=np.int32)
    if not pair_slots.flags.writeable:
        pair_slots = pair_slots.copy()
    k = h.shape[0]
    first, second = pair_indices(k)
    penalties = workspace.edge_penalties(k)
    em_mode = _emission_mode(workspace)
    tables = workspace.patterns
    d_tab = _EMPTY_TABLE if workspace.all_unit else tables.diff1_table
    w_tab = _EMPTY_TABLE if workspace.all_unit else tables.w_table
    k_tab = _EMPTY_TABLE if workspace.all_unit else tables.kw_diff_table
    use_parallel = (workspace.threads > 1) if parallel is None else bool(parallel)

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
            row_slots,
            pair_slots,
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
            row_slots,
            pair_slots,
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
            row_slots,
            pair_slots,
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
    "haplotype_patterns",
    "band_meet",
    "meet_pairs",
    "viterbi_12_forward_backward",
    "assign_serial",
]
