"""Exact F gains of one-founder content moves and of founder-pair suffix exchanges.

Owns exact exchange/content gain recurrences with sample-order reduction.
Must not choose K, read storage or configure runtime.
Method: docs/methods/founder_refinement.md#gains (RS08-RS09).


A content move replaces founder k's rows on blocks [p1, p2); its exact per-sample gain is
max_q [f(p1) (x) T_new[p1, p2) (x) g(p2)] + new normalisers - max_q [f(p1) + g(p1)] - old
normalisers, from the current messages at its two ends (messages.py). A suffix exchange of
founders a < b at a junction relabels the suffix states (the per-homologue transition is
founder-symmetric), so its gain needs the messages at the junction only.

Under the per-homologue transition every state's switch term reads the founder maxima R[x],
which include the moved founder's states. The candidate kernels therefore run the all-state
recursion (O(Q + K) per site).
"""

from __future__ import annotations

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel

from .messages import segments
from .objective import (
    centred,
    forward_sites,
    forward_sites_lex,
    founder_maxima,
    lex_founder_maxima,
    normalise,
    pair_code7,
    pair_dosages,
    unordered_pairs,
)
from .overloads import overloads_for
from .window import capacity, cover, locate, samples_of, site_cost, site_logs


@kernel(overloads=overloads_for(__name__, "pair_index"), cache=True, nogil=True)
def pair_index(founders):
    """index[a, b] = index[b, a] = the state of the unordered pair {a, b}."""
    first, second = unordered_pairs(founders)
    index = np.empty((founders, founders), np.int64)
    for q in range(len(first)):
        index[first[q], second[q]] = q
        index[second[q], first[q]] = q
    return index


@kernel(overloads=overloads_for(__name__, "exchange_pairs"), cache=True, nogil=True)
def exchange_pairs(founders):
    """The founder pairs a < b of the suffix exchanges, in exchange_gains' order."""
    pairs = founders * (founders - 1) // 2
    pa = np.empty(pairs, np.int64)
    pb = np.empty(pairs, np.int64)
    p = 0
    for a in range(founders):
        for b in range(a + 1, founders):
            pa[p] = a
            pb[p] = b
            p += 1
    return pa, pb


@kernel(overloads=overloads_for(__name__, "transposition"), cache=True, nogil=True)
def transposition(founders, a, b):
    """perm[q] = the state of q after swapping founders a and b (applied to one accepted
    exchange; computed on demand instead of a K(K-1)/2 x Q table)."""
    first, second = unordered_pairs(founders)
    index = pair_index(founders)
    perm = np.empty(len(first), np.int64)
    for q in range(len(first)):
        i, j = first[q], second[q]
        i2 = b if i == a else (a if i == b else i)
        j2 = b if j == a else (a if j == b else j)
        perm[q] = index[i2, j2]
    return perm


# A parallel region wakes and joins every thread of its team: tens of microseconds of CPU each, up to ~165 us on nodes
# whose idle cores sleep deeply, whatever the thread computes. One junction's exchange work is about 2-6 ns per sample
# and K**3 (measured 3-6 ns at K = 8-12, 1.9 ns at K = 28 on Sapphire Rapids), so a junction's exchanges open a
# parallel region on the pass's team whenever that work reaches EXCHANGE_PARALLEL_WORK (about 0.2-0.6 ms in one
# thread); smaller junctions run in the pass's own thread (a junction of 116 samples at K = 8 takes 0.2 ms). The region
# costs the team's wake-up on top of the work, but its wall time is the work divided by the team plus one wake-up:
# measured at 52 samples and K = 28, 2.18 ms in one thread against 1.12, 0.57, 0.31, 0.19 and 0.15 ms on 2, 4, 8, 16 and
# 52 threads (K = 16: 0.50 ms against 0.07-0.11 ms on 8-52 threads). A wide team is the live share of a search whose
# peers have finished or never started (start and polish fits, lone replays, the tail of a count round), so the wake-up
# spends CPUs nothing else uses while the pass's sequential junction walk gets shorter. The pass's caller decides
# (parallel_exchanges): a kernel that reads or sets its team cannot be cached (Numba binds the threading layer's
# functions as ctypes pointers), and neither can any kernel that calls it. The gains are summed in sample order either
# way, so the choice is a schedule only.
EXCHANGE_PARALLEL_WORK = 100_000


def parallel_exchanges(samples: int, founders: int, team: int) -> bool:
    """Whether a pass on ``team`` threads runs each junction's exchanges (``samples`` samples, K = ``founders``) as one
    parallel region: on two or more threads, when the junction's work (samples x K^3) reaches EXCHANGE_PARALLEL_WORK."""
    return team > 1 and samples * founders**3 >= EXCHANGE_PARALLEL_WORK


@kernel(overloads=overloads_for(__name__, "_exchange_sample"), cache=True, nogil=True)
def _exchange_sample(f, g, s, first, second, index, founders, per):
    """Sample s's row of exchange_gains (per[s, p] for every founder pair p in exchange_pairs' order).

    Unpacks f[s] and g[s] into symmetric L1-resident (K, K) matrices for contiguous vectorised inner
    scans, and uses the overall argmax state (top_i, top_j) fast path so ~90% of pairs skip scanning
    the descending order array completely (bit-identical to the reference scan)."""
    states = f.shape[1]
    F = np.empty((founders, founders))
    G = np.empty((founders, founders))
    terms = np.empty(states)
    base = -np.inf
    top_q = 0
    for q in range(states):
        i = first[q]
        j = second[q]
        fv = f[s, q]
        gv = g[s, q]
        F[i, j] = fv
        F[j, i] = fv
        G[i, j] = gv
        G[j, i] = gv
        tv = fv + gv
        terms[q] = tv
        if tv > base:
            base = tv
            top_q = q
    top_i = first[top_q]
    top_j = second[top_q]
    have_order = False
    order = np.empty(0, np.int64)
    p = 0
    for a in range(founders):
        for b in range(a + 1, founders):
            if (top_i != a and top_i != b and top_j != a and top_j != b) or (top_i == a and top_j == b):
                best = base
            else:
                if not have_order:
                    order = np.argsort(-terms)
                    have_order = True
                best = -np.inf
                for position in range(states):
                    q = order[position]
                    i = first[q]
                    j = second[q]
                    if (i != a and i != b and j != a and j != b) or (i == a and j == b):
                        best = terms[q]
                        break
            v_aa = F[a, a] + G[b, b]
            if v_aa > best:
                best = v_aa
            v_bb = F[b, b] + G[a, a]
            if v_bb > best:
                best = v_bb
            for c in range(founders):
                if c != a and c != b:
                    v1 = F[a, c] + G[b, c]
                    if v1 > best:
                        best = v1
                    v2 = F[b, c] + G[a, c]
                    if v2 > best:
                        best = v2
            per[s, p] = best - base
            p += 1


@kernel(overloads=overloads_for(__name__, "_exchange_samples"), cache=True, parallel=True, nogil=True)
def _exchange_samples(f, g, first, second, index, founders, per):
    """Every sample's row of exchange_gains in one parallel region on the caller's team."""
    for s in prange(f.shape[0]):
        _exchange_sample(f, g, s, first, second, index, founders, per)


@kernel(overloads=overloads_for(__name__, "exchange_gains"), cache=True, nogil=True)
def exchange_gains(f, g, parallel):
    """Exact dF of every founder-pair suffix exchange at one junction (O(S K^3)), in
    exchange_pairs' order. f: carried forward, g: current stored backward messages (S x Q).
    parallel: one parallel region over the samples on the caller's team (parallel_exchanges), else
    the caller's thread; the gains are the same either way.

    The exchange of founders a < b relabels the suffix states; sample s's junction value is
    max_q f[q] + g[perm(q)]. A state touching neither a nor b, and the state (a, b) itself, is
    fixed by the transposition, so the maximum over those states is the first of them in the
    per-sample descending order of t[q] = f[q] + g[q] (at most 2K - 1 entries are skipped); only
    the 2K - 2 states touching exactly one of a, b are evaluated swapped: (a, a) <-> (b, b) and
    (a, c) <-> (b, c). The maximum is over exactly the sums f[q] + g[perm(q)] of the all-state
    scan, so the gains equal the O(S K^4) scan's; per-sample differences are summed in sample
    order."""
    samples, states = f.shape
    founders = 1
    while founders * (founders + 1) // 2 < states:
        founders += 1
    npairs = founders * (founders - 1) // 2
    first, second = unordered_pairs(founders)
    index = pair_index(founders)
    per = np.zeros((samples, npairs))
    if parallel:
        _exchange_samples(f, g, first, second, index, founders, per)
    else:
        for s in range(samples):
            _exchange_sample(f, g, s, first, second, index, founders, per)
    out = np.zeros(npairs)
    for p in range(npairs):
        for s in range(samples):
            out[p] += per[s, p]
    return out


@kernel(overloads=overloads_for(__name__, "item_dosages"), cache=True, parallel=True, nogil=True)
def item_dosages(haps, leaves, offsets, k, rows, row_start, b0, b1, first, second):
    """Site-major pair dosages of one candidate on blocks [b0, b1): founder k's rows replaced by
    rows[row_start + b - b0] on block b, the other founders' current alleles (haps)."""
    states = len(first)
    lo = offsets[b0]
    hi = offsets[b1]
    allele = np.empty(hi - lo, np.int16)
    for b in range(b0, b1):
        r = rows[row_start + b - b0]
        leaf = leaves[b]
        base = offsets[b]
        for j in range(base, offsets[b + 1]):
            allele[j - lo] = leaf[r, j - base]
    out = np.empty((hi - lo, states), np.int8)
    for j in prange(lo, hi):
        for q in range(states):
            a = first[q]
            e = second[q]
            out[j - lo, q] = pair_code7(
                allele[j - lo] if a == k else haps[a, j], allele[j - lo] if e == k else haps[e, j]
            )
    return out


@kernel(overloads=overloads_for(__name__, "dense_blocks"), cache=True, inline="always", nogil=True)
def dense_blocks(dos, lo, win, offsets, row, R, e, b0, b1, s, scale):
    """The all-state recursion of sample s over blocks [b0, b1) on a candidate's dosage table, in
    place on row; returns scale plus the blocks' normalisers, added in block order."""
    for b in range(b0, b1):
        forward_sites(row, dos, lo, win, s, offsets[b], offsets[b + 1], R, e)
        scale += normalise(row)
    return scale


@kernel(overloads=overloads_for(__name__, "dense_blocks_lex"), cache=True, inline="always", nogil=True)
def dense_blocks_lex(dos, lo, win, offsets, row, cnt, R, Rc, e, b0, b1, s, scale):
    """dense_blocks() with the lexicographic switch costs."""
    for b in range(b0, b1):
        forward_sites_lex(row, cnt, dos, lo, win, s, offsets[b], offsets[b + 1], R, Rc, e)
        scale += normalise(row)
    return scale


@kernel(overloads=overloads_for(__name__, "max_close"), cache=True, inline="always", nogil=True)
def max_close(row, g):
    """max over the states of row + g."""
    best = -np.inf
    for q in range(len(row)):
        best = max(best, row[q] + g[q])
    return best


@kernel(overloads=overloads_for(__name__, "lex_close"), cache=True, inline="always", nogil=True)
def lex_close(row, cnt, g, gcnt):
    """The lexicographic maximum of (row + g, cnt + gcnt) over the states."""
    best = -np.inf
    best_cnt = 0.0
    for q in range(len(row)):
        v = row[q] + g[q]
        n = cnt[q] + gcnt[q]
        if v > best or (v == best and n < best_cnt):
            best = v
            best_cnt = n
    return best, best_cnt


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fused_step_focal(row, c, R, Rn, ec, base_dos, base_i, cand_patch, patch_i, focal, scanned):
    """objective.fused_step() reading untouched pairs from shared base_dos and the K focal pairs from cand_patch."""
    K = len(R)
    if not scanned:
        founder_maxima(row, R)
    G = R[0]
    for x in range(1, K):
        G = max(G, R[x])
    both = G - 2.0 * c
    for x in range(K):
        Rn[x] = -np.inf
    q = 0
    for a in range(K):
        ra = R[a]
        m = Rn[a]
        span = K - a
        if a < focal:
            mid = focal - a
            for t in range(mid):
                v = max(max(row[q + t], max(ra, R[a + t]) - c), both) + ec[base_dos[base_i, q + t]]
                row[q + t] = v
                m = max(m, v)
                Rn[a + t] = max(Rn[a + t], v)
            v = max(max(row[q + mid], max(ra, R[focal]) - c), both) + ec[cand_patch[patch_i, a]]
            row[q + mid] = v
            m = max(m, v)
            Rn[focal] = max(Rn[focal], v)
            for t in range(mid + 1, span):
                v = max(max(row[q + t], max(ra, R[a + t]) - c), both) + ec[base_dos[base_i, q + t]]
                row[q + t] = v
                m = max(m, v)
                Rn[a + t] = max(Rn[a + t], v)
        elif a == focal:
            for t in range(span):
                v = max(max(row[q + t], max(ra, R[a + t]) - c), both) + ec[cand_patch[patch_i, a + t]]
                row[q + t] = v
                m = max(m, v)
                Rn[a + t] = max(Rn[a + t], v)
        else:
            for t in range(span):
                v = max(max(row[q + t], max(ra, R[a + t]) - c), both) + ec[base_dos[base_i, q + t]]
                row[q + t] = v
                m = max(m, v)
                Rn[a + t] = max(Rn[a + t], v)
        Rn[a] = m
        q += span


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _emit_scan_focal(row, Rn, ec, base_dos, base_i, cand_patch, patch_i, focal):
    """objective.emit_scan() reading untouched pairs from shared base_dos and the K focal pairs from cand_patch."""
    K = len(Rn)
    for x in range(K):
        Rn[x] = -np.inf
    q = 0
    for a in range(K):
        m = Rn[a]
        span = K - a
        if a < focal:
            mid = focal - a
            for t in range(mid):
                v = row[q + t] + ec[base_dos[base_i, q + t]]
                row[q + t] = v
                m = max(m, v)
                Rn[a + t] = max(Rn[a + t], v)
            v = row[q + mid] + ec[cand_patch[patch_i, a]]
            row[q + mid] = v
            m = max(m, v)
            Rn[focal] = max(Rn[focal], v)
            for t in range(mid + 1, span):
                v = row[q + t] + ec[base_dos[base_i, q + t]]
                row[q + t] = v
                m = max(m, v)
                Rn[a + t] = max(Rn[a + t], v)
        elif a == focal:
            for t in range(span):
                v = row[q + t] + ec[cand_patch[patch_i, a + t]]
                row[q + t] = v
                m = max(m, v)
                Rn[a + t] = max(Rn[a + t], v)
        else:
            for t in range(span):
                v = row[q + t] + ec[base_dos[base_i, q + t]]
                row[q + t] = v
                m = max(m, v)
                Rn[a + t] = max(Rn[a + t], v)
        Rn[a] = m
        q += span


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _dense_blocks_focal(base_dos, base_lo, cand_patch, patch_base, focal, win, offsets, row, R, e, b0, b1, s, scale):
    """dense_blocks() reading untouched pairs from shared base_dos and the K touched pairs from cand_patch."""
    K = len(R)
    Rn = np.empty(K)
    ec = np.empty(7)
    patch_lo = offsets[b0] - patch_base
    for b in range(b0, b1):
        scanned = False
        for j in range(offsets[b], offsets[b + 1]):
            f, k, r = locate(win, s, j)
            if not site_logs(win, s, f, k, r, e):
                continue
            centred(e, ec)
            c = site_cost(win, s, f, k, r)
            if c < np.inf:
                _fused_step_focal(row, c, R, Rn, ec, base_dos, j - base_lo, cand_patch, j - patch_lo, focal, scanned)
            else:
                _emit_scan_focal(row, Rn, ec, base_dos, j - base_lo, cand_patch, j - patch_lo, focal)
            for x in range(K):
                R[x] = Rn[x]
            scanned = True
        scale += normalise(row)
    return scale


@kernel(overloads=(), cache=True, nogil=True)
def _lex_step_cell(row, cst, pos, ra, rac, rb, rbc, c, both, both_c, emit, m, mc, Rn, Rcn, b_idx):
    """Single-state lexicographic fused transition + emission + founder-maxima update (inlined)."""
    useb = rb > ra or (rb == ra and rbc < rac)
    w = (rb if useb else ra) - c
    wc = (rbc if useb else rac) + c
    v = row[pos]
    k = cst[pos]
    take = w > v or (w == v and wc < k)
    v = w if take else v
    k = wc if take else k
    take = both > v or (both == v and both_c < k)
    v = both if take else v
    k = both_c if take else k
    v += emit
    row[pos] = v
    cst[pos] = k
    take = v > m or (v == m and k < mc)
    m = v if take else m
    mc = k if take else mc
    r = Rn[b_idx]
    rc = Rcn[b_idx]
    take = v > r or (v == r and k < rc)
    Rn[b_idx] = v if take else r
    Rcn[b_idx] = k if take else rc
    return m, mc


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _lex_emit_cell(row, cst, pos, emit, m, mc, Rn, Rcn, b_idx):
    """Single-state lexicographic emission + founder-maxima update (inlined)."""
    v = row[pos] + emit
    k = cst[pos]
    row[pos] = v
    take = v > m or (v == m and k < mc)
    m = v if take else m
    mc = k if take else mc
    r = Rn[b_idx]
    rc = Rcn[b_idx]
    take = v > r or (v == r and k < rc)
    Rn[b_idx] = v if take else r
    Rcn[b_idx] = k if take else rc
    return m, mc


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _lex_fused_step_focal(row, cst, c, R, Rc, Rn, Rcn, ec, base_dos, base_i, cand_patch, patch_i, focal):
    """objective.lex_fused_step() reading untouched pairs from base_dos and K focal pairs from cand_patch."""
    K = len(R)
    G = R[0]
    Gc = Rc[0]
    for x in range(1, K):
        take = R[x] > G or (R[x] == G and Rc[x] < Gc)
        G = R[x] if take else G
        Gc = Rc[x] if take else Gc
    both = G - 2.0 * c
    both_c = Gc + 2.0 * c
    for x in range(K):
        Rn[x] = -np.inf
        Rcn[x] = 0.0
    q = 0
    for a in range(K):
        ra = R[a]
        rac = Rc[a]
        m = Rn[a]
        mc = Rcn[a]
        span = K - a
        if a < focal:
            mid = focal - a
            for t in range(mid):
                b = a + t
                m, mc = _lex_step_cell(
                    row, cst, q + t, ra, rac, R[b], Rc[b], c, both, both_c, ec[base_dos[base_i, q + t]], m, mc, Rn, Rcn, b
                )
            m, mc = _lex_step_cell(
                row,
                cst,
                q + mid,
                ra,
                rac,
                R[focal],
                Rc[focal],
                c,
                both,
                both_c,
                ec[cand_patch[patch_i, a]],
                m,
                mc,
                Rn,
                Rcn,
                focal,
            )
            for t in range(mid + 1, span):
                b = a + t
                m, mc = _lex_step_cell(
                    row, cst, q + t, ra, rac, R[b], Rc[b], c, both, both_c, ec[base_dos[base_i, q + t]], m, mc, Rn, Rcn, b
                )
        elif a == focal:
            for t in range(span):
                b = a + t
                m, mc = _lex_step_cell(
                    row, cst, q + t, ra, rac, R[b], Rc[b], c, both, both_c, ec[cand_patch[patch_i, b]], m, mc, Rn, Rcn, b
                )
        else:
            for t in range(span):
                b = a + t
                m, mc = _lex_step_cell(
                    row, cst, q + t, ra, rac, R[b], Rc[b], c, both, both_c, ec[base_dos[base_i, q + t]], m, mc, Rn, Rcn, b
                )
        Rn[a] = m
        Rcn[a] = mc
        q += span


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _lex_emit_scan_focal(row, cst, Rn, Rcn, ec, base_dos, base_i, cand_patch, patch_i, focal):
    """objective.lex_emit_scan() reading untouched pairs from base_dos and K focal pairs from cand_patch."""
    K = len(Rn)
    for x in range(K):
        Rn[x] = -np.inf
        Rcn[x] = 0.0
    q = 0
    for a in range(K):
        m = Rn[a]
        mc = Rcn[a]
        span = K - a
        if a < focal:
            mid = focal - a
            for t in range(mid):
                m, mc = _lex_emit_cell(row, cst, q + t, ec[base_dos[base_i, q + t]], m, mc, Rn, Rcn, a + t)
            m, mc = _lex_emit_cell(row, cst, q + mid, ec[cand_patch[patch_i, a]], m, mc, Rn, Rcn, focal)
            for t in range(mid + 1, span):
                m, mc = _lex_emit_cell(row, cst, q + t, ec[base_dos[base_i, q + t]], m, mc, Rn, Rcn, a + t)
        elif a == focal:
            for t in range(span):
                m, mc = _lex_emit_cell(row, cst, q + t, ec[cand_patch[patch_i, a + t]], m, mc, Rn, Rcn, a + t)
        else:
            for t in range(span):
                m, mc = _lex_emit_cell(row, cst, q + t, ec[base_dos[base_i, q + t]], m, mc, Rn, Rcn, a + t)
        Rn[a] = m
        Rcn[a] = mc
        q += span


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _dense_blocks_lex_focal(
    base_dos, base_lo, cand_patch, patch_base, focal, win, offsets, row, cnt, R, Rc, e, b0, b1, s, scale
):
    """dense_blocks_lex() reading untouched pairs from shared base_dos and the K touched pairs from cand_patch."""
    K = len(R)
    Rn = np.empty(K)
    Rcn = np.empty(K)
    ec = np.empty(7)
    patch_lo = offsets[b0] - patch_base
    for b in range(b0, b1):
        scanned = False
        for j in range(offsets[b], offsets[b + 1]):
            f, k, r = locate(win, s, j)
            if not site_logs(win, s, f, k, r, e):
                continue
            centred(e, ec)
            c = site_cost(win, s, f, k, r)
            if c < np.inf:
                if not scanned:
                    lex_founder_maxima(row, cnt, R, Rc)
                _lex_fused_step_focal(
                    row, cnt, c, R, Rc, Rn, Rcn, ec, base_dos, j - base_lo, cand_patch, j - patch_lo, focal
                )
            else:
                _lex_emit_scan_focal(row, cnt, Rn, Rcn, ec, base_dos, j - base_lo, cand_patch, j - patch_lo, focal)
            for x in range(K):
                R[x] = Rn[x]
                Rc[x] = Rcn[x]
            scanned = True
        scale += normalise(row)
    return scale


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _active_block_runs(first_block, end_block, blocks):
    """Disjoint contiguous runs [run_lo[r], run_hi[r]) of blocks touched by at least one candidate."""
    count = len(first_block)
    used = np.zeros(blocks, np.bool_)
    for i in range(count):
        for b in range(first_block[i], end_block[i]):
            used[b] = True
    run_lo = np.empty(blocks, np.int64)
    run_hi = np.empty(blocks, np.int64)
    n_runs = 0
    b = 0
    while b < blocks:
        if not used[b]:
            b += 1
            continue
        run_lo[n_runs] = b
        while b < blocks and used[b]:
            b += 1
        run_hi[n_runs] = b
        n_runs += 1
    return run_lo[:n_runs], run_hi[:n_runs]


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _candidate_gains_impl(
    haps,
    leaves,
    win,
    offsets,
    f_pool,
    f_idx,
    gs_pool,
    gs_idx,
    ge_pool,
    ge_idx,
    focal,
    first_block,
    end_block,
    rows,
    row_offsets,
    scale_sum,
):
    """Shared O(K) patch + single-barrier core for candidate_gains and candidate_gains_indexed."""
    founders = len(haps)
    first, second = unordered_pairs(founders)
    states = len(first)
    samples = samples_of(win)
    count = len(focal)
    gains = np.zeros((count, samples))
    if count == 0:
        return gains
    blocks = len(offsets) - 1
    run_lo, run_hi = _active_block_runs(first_block, end_block, blocks)
    win_cap = capacity(win)
    # Check whether every candidate sits entirely inside a single segment (fast path: zero carry array).
    seg_lo_list = np.empty(blocks + 1, np.int64)
    seg_hi_list = np.empty(blocks + 1, np.int64)
    n_segs = 0
    for r_idx in range(len(run_lo)):
        r0, r1 = run_lo[r_idx], run_hi[r_idx]
        bounds = segments(offsets[r0 : r1 + 1], states, win_cap)
        for u in range(len(bounds) - 1):
            seg_lo_list[n_segs] = r0 + bounds[u]
            seg_hi_list[n_segs] = r0 + bounds[u + 1]
            n_segs += 1
    all_single = True
    for i in range(count):
        s_start = first_block[i]
        s_end = end_block[i]
        found_single = False
        for seg_i in range(n_segs):
            if seg_lo_list[seg_i] <= s_start and s_end <= seg_hi_list[seg_i]:
                found_single = True
                break
        if not found_single:
            all_single = False
            break
    row_all = np.empty((0, 0, 0)) if all_single else np.empty((count, samples, states))
    scale_all = np.empty((0, 0)) if all_single else np.empty((count, samples))
    act_idx = np.empty(count, np.int64)
    act_b0 = np.empty(count, np.int64)
    act_b1 = np.empty(count, np.int64)
    patch_off = np.empty(count + 1, np.int64)
    for seg_i in range(n_segs):
        seg_b0 = seg_lo_list[seg_i]
        seg_b1 = seg_hi_list[seg_i]
        n_act = 0
        total_patch_sites = 0
        for i in range(count):
            cb0 = first_block[i] if first_block[i] > seg_b0 else seg_b0
            cb1 = end_block[i] if end_block[i] < seg_b1 else seg_b1
            if cb0 < cb1:
                act_idx[n_act] = i
                act_b0[n_act] = cb0
                act_b1[n_act] = cb1
                patch_off[n_act] = total_patch_sites
                total_patch_sites += offsets[cb1] - offsets[cb0]
                n_act += 1
        if n_act == 0:
            continue
        patch_off[n_act] = total_patch_sites
        seg_lo = offsets[seg_b0]
        seg_hi = offsets[seg_b1]
        cover(win, seg_lo, seg_hi, 0, samples, False)
        base_dos = pair_dosages(haps, first, second, seg_lo, seg_hi)
        allele = np.empty(total_patch_sites, np.int16)
        site_idx = np.empty(total_patch_sites, np.int64)
        site_focal = np.empty(total_patch_sites, np.int64)
        pos = 0
        for a_idx in range(n_act):
            i = act_idx[a_idx]
            cb0 = act_b0[a_idx]
            cb1 = act_b1[a_idx]
            k = focal[i]
            r_base = row_offsets[i] + (cb0 - first_block[i])
            for b in range(cb0, cb1):
                leaf = leaves[b]
                r = rows[r_base + (b - cb0)]
                b_lo = offsets[b]
                b_len = offsets[b + 1] - b_lo
                for t in range(b_len):
                    allele[pos + t] = leaf[r, t]
                    site_idx[pos + t] = b_lo + t
                    site_focal[pos + t] = k
                pos += b_len
        cand_patch = np.empty((total_patch_sites, founders), np.int8)
        for p_idx in prange(total_patch_sites):
            j = site_idx[p_idx]
            al = allele[p_idx]
            k = site_focal[p_idx]
            for f in range(founders):
                cand_patch[p_idx, f] = pair_code7(al, al if f == k else haps[f, j])
        for task in prange(n_act * samples):
            a_idx = task // samples
            s = task % samples
            i = act_idx[a_idx]
            cb0 = act_b0[a_idx]
            cb1 = act_b1[a_idx]
            k = focal[i]
            fi = f_idx[i]
            R = np.empty(founders)
            e = np.empty(7)
            if all_single:
                row = f_pool[fi, s].copy()
                scale = _dense_blocks_focal(
                    base_dos, seg_lo, cand_patch, patch_off[a_idx], k, win, offsets, row, R, e, cb0, cb1, s, 0.0
                )
                old = max_close(f_pool[fi, s], gs_pool[gs_idx[i], s])
                gains[i, s] = max_close(row, ge_pool[ge_idx[i], s]) + scale - old - scale_sum[i, s]
            else:
                row = row_all[i, s]
                if cb0 == first_block[i]:
                    row[:] = f_pool[fi, s]
                    scale = 0.0
                else:
                    scale = scale_all[i, s]
                scale = _dense_blocks_focal(
                    base_dos, seg_lo, cand_patch, patch_off[a_idx], k, win, offsets, row, R, e, cb0, cb1, s, scale
                )
                scale_all[i, s] = scale
                if cb1 == end_block[i]:
                    old = max_close(f_pool[fi, s], gs_pool[gs_idx[i], s])
                    gains[i, s] = max_close(row, ge_pool[ge_idx[i], s]) + scale - old - scale_sum[i, s]
    return gains


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _candidate_gains_lex_impl(
    haps,
    leaves,
    win,
    offsets,
    f_pool,
    fc_pool,
    f_idx,
    gs_pool,
    gcs_pool,
    gs_idx,
    ge_pool,
    gce_pool,
    ge_idx,
    focal,
    first_block,
    end_block,
    rows,
    row_offsets,
    scale_sum,
):
    """Shared O(K) patch + single-barrier core for candidate_gains_lex and candidate_gains_lex_indexed."""
    founders = len(haps)
    first, second = unordered_pairs(founders)
    states = len(first)
    samples = samples_of(win)
    count = len(focal)
    gains = np.zeros((count, samples))
    switches = np.zeros((count, samples))
    if count == 0:
        return gains, switches
    blocks = len(offsets) - 1
    run_lo, run_hi = _active_block_runs(first_block, end_block, blocks)
    win_cap = capacity(win)
    seg_lo_list = np.empty(blocks + 1, np.int64)
    seg_hi_list = np.empty(blocks + 1, np.int64)
    n_segs = 0
    for r_idx in range(len(run_lo)):
        r0, r1 = run_lo[r_idx], run_hi[r_idx]
        bounds = segments(offsets[r0 : r1 + 1], states, win_cap)
        for u in range(len(bounds) - 1):
            seg_lo_list[n_segs] = r0 + bounds[u]
            seg_hi_list[n_segs] = r0 + bounds[u + 1]
            n_segs += 1
    all_single = True
    for i in range(count):
        s_start = first_block[i]
        s_end = end_block[i]
        found_single = False
        for seg_i in range(n_segs):
            if seg_lo_list[seg_i] <= s_start and s_end <= seg_hi_list[seg_i]:
                found_single = True
                break
        if not found_single:
            all_single = False
            break
    row_all = np.empty((0, 0, 0)) if all_single else np.empty((count, samples, states))
    cnt_all = np.empty((0, 0, 0)) if all_single else np.empty((count, samples, states))
    scale_all = np.empty((0, 0)) if all_single else np.empty((count, samples))
    act_idx = np.empty(count, np.int64)
    act_b0 = np.empty(count, np.int64)
    act_b1 = np.empty(count, np.int64)
    patch_off = np.empty(count + 1, np.int64)
    for seg_i in range(n_segs):
        seg_b0 = seg_lo_list[seg_i]
        seg_b1 = seg_hi_list[seg_i]
        n_act = 0
        total_patch_sites = 0
        for i in range(count):
            cb0 = first_block[i] if first_block[i] > seg_b0 else seg_b0
            cb1 = end_block[i] if end_block[i] < seg_b1 else seg_b1
            if cb0 < cb1:
                act_idx[n_act] = i
                act_b0[n_act] = cb0
                act_b1[n_act] = cb1
                patch_off[n_act] = total_patch_sites
                total_patch_sites += offsets[cb1] - offsets[cb0]
                n_act += 1
        if n_act == 0:
            continue
        patch_off[n_act] = total_patch_sites
        seg_lo = offsets[seg_b0]
        seg_hi = offsets[seg_b1]
        cover(win, seg_lo, seg_hi, 0, samples, False)
        base_dos = pair_dosages(haps, first, second, seg_lo, seg_hi)
        allele = np.empty(total_patch_sites, np.int16)
        site_idx = np.empty(total_patch_sites, np.int64)
        site_focal = np.empty(total_patch_sites, np.int64)
        pos = 0
        for a_idx in range(n_act):
            i = act_idx[a_idx]
            cb0 = act_b0[a_idx]
            cb1 = act_b1[a_idx]
            k = focal[i]
            r_base = row_offsets[i] + (cb0 - first_block[i])
            for b in range(cb0, cb1):
                leaf = leaves[b]
                r = rows[r_base + (b - cb0)]
                b_lo = offsets[b]
                b_len = offsets[b + 1] - b_lo
                for t in range(b_len):
                    allele[pos + t] = leaf[r, t]
                    site_idx[pos + t] = b_lo + t
                    site_focal[pos + t] = k
                pos += b_len
        cand_patch = np.empty((total_patch_sites, founders), np.int8)
        for p_idx in prange(total_patch_sites):
            j = site_idx[p_idx]
            al = allele[p_idx]
            k = site_focal[p_idx]
            for f in range(founders):
                cand_patch[p_idx, f] = pair_code7(al, al if f == k else haps[f, j])
        for task in prange(n_act * samples):
            a_idx = task // samples
            s = task % samples
            i = act_idx[a_idx]
            cb0 = act_b0[a_idx]
            cb1 = act_b1[a_idx]
            k = focal[i]
            fi = f_idx[i]
            R = np.empty(founders)
            Rc = np.empty(founders)
            e = np.empty(7)
            if all_single:
                row = f_pool[fi, s].copy()
                cnt = fc_pool[fi, s].copy()
                scale = _dense_blocks_lex_focal(
                    base_dos,
                    seg_lo,
                    cand_patch,
                    patch_off[a_idx],
                    k,
                    win,
                    offsets,
                    row,
                    cnt,
                    R,
                    Rc,
                    e,
                    cb0,
                    cb1,
                    s,
                    0.0,
                )
                gsi = gs_idx[i]
                gei = ge_idx[i]
                old, old_cnt = lex_close(f_pool[fi, s], fc_pool[fi, s], gs_pool[gsi, s], gcs_pool[gsi, s])
                best, best_cnt = lex_close(row, cnt, ge_pool[gei, s], gce_pool[gei, s])
                gains[i, s] = best + scale - old - scale_sum[i, s]
                switches[i, s] = best_cnt - old_cnt
            else:
                row = row_all[i, s]
                cnt = cnt_all[i, s]
                if cb0 == first_block[i]:
                    row[:] = f_pool[fi, s]
                    cnt[:] = fc_pool[fi, s]
                    scale = 0.0
                else:
                    scale = scale_all[i, s]
                scale = _dense_blocks_lex_focal(
                    base_dos,
                    seg_lo,
                    cand_patch,
                    patch_off[a_idx],
                    k,
                    win,
                    offsets,
                    row,
                    cnt,
                    R,
                    Rc,
                    e,
                    cb0,
                    cb1,
                    s,
                    scale,
                )
                scale_all[i, s] = scale
                if cb1 == end_block[i]:
                    gsi = gs_idx[i]
                    gei = ge_idx[i]
                    old, old_cnt = lex_close(f_pool[fi, s], fc_pool[fi, s], gs_pool[gsi, s], gcs_pool[gsi, s])
                    best, best_cnt = lex_close(row, cnt, ge_pool[gei, s], gce_pool[gei, s])
                    gains[i, s] = best + scale - old - scale_sum[i, s]
                    switches[i, s] = best_cnt - old_cnt
    return gains, switches


@kernel(overloads=overloads_for(__name__, "candidate_gains"), cache=True, parallel=True, nogil=True)
def candidate_gains(
    haps, leaves, win, offsets, f_start, g_start, focal, first_block, end_block, rows, row_offsets, g_end, scale_sum
):
    """Exact per-sample F gains (count x S) of one-founder content moves.

    Shares one base pair-dosage table per covered segment across all candidates, builds only the O(K)
    focal patch columns per candidate, and evaluates all (candidate, sample) pairs in one parallel region."""
    ident = np.arange(len(focal), dtype=np.int64)
    return _candidate_gains_impl(
        haps,
        leaves,
        win,
        offsets,
        f_start,
        ident,
        g_start,
        ident,
        g_end,
        ident,
        focal,
        first_block,
        end_block,
        rows,
        row_offsets,
        scale_sum,
    )


@kernel(overloads=overloads_for(__name__, "candidate_gains_lex"), cache=True, parallel=True, nogil=True)
def candidate_gains_lex(
    haps,
    leaves,
    win,
    offsets,
    f_start,
    fcnt_start,
    g_start,
    gcnt_start,
    focal,
    first_block,
    end_block,
    rows,
    row_offsets,
    g_end,
    gcnt_end,
    scale_sum,
):
    """candidate_gains() plus the per-sample change of the lexicographic maximum path's switch
    cost. Returns (gains, switch-cost changes), count x S."""
    ident = np.arange(len(focal), dtype=np.int64)
    return _candidate_gains_lex_impl(
        haps,
        leaves,
        win,
        offsets,
        f_start,
        fcnt_start,
        ident,
        g_start,
        gcnt_start,
        ident,
        g_end,
        gcnt_end,
        ident,
        focal,
        first_block,
        end_block,
        rows,
        row_offsets,
        scale_sum,
    )


@kernel(
    overloads=(
        "i16[2], list(i16[2]), "
        "(f32[3], b[1]*2, f64[1], f64[3]*2, i64[1], f32[2], i64[1], b)"
        "|(f32[3]:ro, b[1]*2, f64[1], f64[3]*2, i64[1], f32[2], i64[1], b)"
        "|(f32[3]:ro, b[1]:ro*2, f64[1]:ro, f64[3]*2, i64[1], f32[2], i64[1], b), "
        "i64[1], f64[3], i64[1], f64[3], i64[1]*7, f64[2]"
    ),
    cache=True, parallel=True, nogil=True,
)
def candidate_gains_indexed(
    haps,
    leaves,
    win,
    offsets,
    f_pool,
    f_idx,
    g_pool,
    gs_idx,
    ge_idx,
    focal,
    first_block,
    end_block,
    rows,
    row_offsets,
    scale_sum,
):
    """candidate_gains() reading deduplicated boundary pools via index arrays (zero (count, S, Q) copy)."""
    return _candidate_gains_impl(
        haps,
        leaves,
        win,
        offsets,
        f_pool,
        f_idx,
        g_pool,
        gs_idx,
        g_pool,
        ge_idx,
        focal,
        first_block,
        end_block,
        rows,
        row_offsets,
        scale_sum,
    )


@kernel(
    overloads=(
        "i16[2], list(i16[2]), "
        "(f32[3], b[1]*2, f64[1], f64[3]*2, i64[1], f32[2], i64[1], b)"
        "|(f32[3]:ro, b[1]*2, f64[1], f64[3]*2, i64[1], f32[2], i64[1], b)"
        "|(f32[3]:ro, b[1]:ro*2, f64[1]:ro, f64[3]*2, i64[1], f32[2], i64[1], b), "
        "i64[1], f64[3]*2, i64[1], f64[3]*2, i64[1]*7, f64[2]"
    ),
    cache=True, parallel=True, nogil=True,
)
def candidate_gains_lex_indexed(
    haps,
    leaves,
    win,
    offsets,
    f_pool,
    fc_pool,
    f_idx,
    g_pool,
    gc_pool,
    gs_idx,
    ge_idx,
    focal,
    first_block,
    end_block,
    rows,
    row_offsets,
    scale_sum,
):
    """candidate_gains_lex() reading deduplicated boundary pools via index arrays (zero (count, S, Q) copy)."""
    return _candidate_gains_lex_impl(
        haps,
        leaves,
        win,
        offsets,
        f_pool,
        fc_pool,
        f_idx,
        g_pool,
        gc_pool,
        gs_idx,
        g_pool,
        gc_pool,
        ge_idx,
        focal,
        first_block,
        end_block,
        rows,
        row_offsets,
        scale_sum,
    )


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def candidate_gains_indexed_dirty(
    haps,
    leaves,
    win,
    offsets,
    f_pool,
    f_idx,
    g_pool,
    gs_idx,
    ge_idx,
    focal,
    first_block,
    end_block,
    rows,
    row_offsets,
    scale_sum,
    dirty_mask,
    gains,
):
    """Evaluate ONLY (candidate, sample) pairs where dirty_mask[i, s] is True into pre-populated gains.

    Allows partial stale-hit reuse in acceptance.py: samples whose flank/scale digest matched keep
    their cached exact gain while only dirty samples run the focal recursion (bit-identical)."""
    founders = len(haps)
    first, second = unordered_pairs(founders)
    states = len(first)
    samples = samples_of(win)
    count = len(focal)
    if count == 0:
        return
    blocks = len(offsets) - 1
    # Only candidates with at least one dirty sample contribute to active block runs.
    any_dirty = np.zeros(count, np.bool_)
    n_any = 0
    for i in range(count):
        for s in range(samples):
            if dirty_mask[i, s]:
                any_dirty[i] = True
                n_any += 1
                break
    if n_any == 0:
        return
    used = np.zeros(blocks, np.bool_)
    for i in range(count):
        if any_dirty[i]:
            for b in range(first_block[i], end_block[i]):
                used[b] = True
    run_lo = np.empty(blocks, np.int64)
    run_hi = np.empty(blocks, np.int64)
    n_runs = 0
    b = 0
    while b < blocks:
        if not used[b]:
            b += 1
            continue
        run_lo[n_runs] = b
        while b < blocks and used[b]:
            b += 1
        run_hi[n_runs] = b
        n_runs += 1
    win_cap = capacity(win)
    seg_lo_list = np.empty(blocks + 1, np.int64)
    seg_hi_list = np.empty(blocks + 1, np.int64)
    n_segs = 0
    for r_idx in range(n_runs):
        r0, r1 = run_lo[r_idx], run_hi[r_idx]
        bounds = segments(offsets[r0 : r1 + 1], states, win_cap)
        for u in range(len(bounds) - 1):
            seg_lo_list[n_segs] = r0 + bounds[u]
            seg_hi_list[n_segs] = r0 + bounds[u + 1]
            n_segs += 1
    all_single = True
    for i in range(count):
        if not any_dirty[i]:
            continue
        s_start = first_block[i]
        s_end = end_block[i]
        found_single = False
        for seg_i in range(n_segs):
            if seg_lo_list[seg_i] <= s_start and s_end <= seg_hi_list[seg_i]:
                found_single = True
                break
        if not found_single:
            all_single = False
            break
    row_all = np.empty((0, 0, 0)) if all_single else np.empty((count, samples, states))
    scale_all = np.empty((0, 0)) if all_single else np.empty((count, samples))
    act_idx = np.empty(count, np.int64)
    act_b0 = np.empty(count, np.int64)
    act_b1 = np.empty(count, np.int64)
    patch_off = np.empty(count + 1, np.int64)
    for seg_i in range(n_segs):
        seg_b0 = seg_lo_list[seg_i]
        seg_b1 = seg_hi_list[seg_i]
        n_act = 0
        total_patch_sites = 0
        for i in range(count):
            if not any_dirty[i]:
                continue
            cb0 = first_block[i] if first_block[i] > seg_b0 else seg_b0
            cb1 = end_block[i] if end_block[i] < seg_b1 else seg_b1
            if cb0 < cb1:
                act_idx[n_act] = i
                act_b0[n_act] = cb0
                act_b1[n_act] = cb1
                patch_off[n_act] = total_patch_sites
                total_patch_sites += offsets[cb1] - offsets[cb0]
                n_act += 1
        if n_act == 0:
            continue
        patch_off[n_act] = total_patch_sites
        n_tasks = 0
        for a_idx in range(n_act):
            i = act_idx[a_idx]
            for s in range(samples):
                if dirty_mask[i, s]:
                    n_tasks += 1
        if n_tasks == 0:
            continue
        task_a = np.empty(n_tasks, np.int64)
        task_s = np.empty(n_tasks, np.int64)
        t_pos = 0
        for a_idx in range(n_act):
            i = act_idx[a_idx]
            for s in range(samples):
                if dirty_mask[i, s]:
                    task_a[t_pos] = a_idx
                    task_s[t_pos] = s
                    t_pos += 1
        seg_lo = offsets[seg_b0]
        seg_hi = offsets[seg_b1]
        cover(win, seg_lo, seg_hi, 0, samples, False)
        base_dos = pair_dosages(haps, first, second, seg_lo, seg_hi)
        allele = np.empty(total_patch_sites, np.int16)
        site_idx = np.empty(total_patch_sites, np.int64)
        site_focal = np.empty(total_patch_sites, np.int64)
        pos = 0
        for a_idx in range(n_act):
            i = act_idx[a_idx]
            cb0 = act_b0[a_idx]
            cb1 = act_b1[a_idx]
            k = focal[i]
            r_base = row_offsets[i] + (cb0 - first_block[i])
            for b in range(cb0, cb1):
                leaf = leaves[b]
                r = rows[r_base + (b - cb0)]
                b_lo = offsets[b]
                b_len = offsets[b + 1] - b_lo
                for t in range(b_len):
                    allele[pos + t] = leaf[r, t]
                    site_idx[pos + t] = b_lo + t
                    site_focal[pos + t] = k
                pos += b_len
        cand_patch = np.empty((total_patch_sites, founders), np.int8)
        for p_idx in prange(total_patch_sites):
            j = site_idx[p_idx]
            al = allele[p_idx]
            k = site_focal[p_idx]
            for f in range(founders):
                cand_patch[p_idx, f] = pair_code7(al, al if f == k else haps[f, j])
        for t_i in prange(n_tasks):
            a_idx = task_a[t_i]
            s = task_s[t_i]
            i = act_idx[a_idx]
            cb0 = act_b0[a_idx]
            cb1 = act_b1[a_idx]
            k = focal[i]
            fi = f_idx[i]
            R = np.empty(founders)
            e = np.empty(7)
            if all_single:
                row = f_pool[fi, s].copy()
                scale = _dense_blocks_focal(
                    base_dos, seg_lo, cand_patch, patch_off[a_idx], k, win, offsets, row, R, e, cb0, cb1, s, 0.0
                )
                old = max_close(f_pool[fi, s], g_pool[gs_idx[i], s])
                gains[i, s] = max_close(row, g_pool[ge_idx[i], s]) + scale - old - scale_sum[i, s]
            else:
                row = row_all[i, s]
                if cb0 == first_block[i]:
                    row[:] = f_pool[fi, s]
                    scale = 0.0
                else:
                    scale = scale_all[i, s]
                scale = _dense_blocks_focal(
                    base_dos, seg_lo, cand_patch, patch_off[a_idx], k, win, offsets, row, R, e, cb0, cb1, s, scale
                )
                scale_all[i, s] = scale
                if cb1 == end_block[i]:
                    old = max_close(f_pool[fi, s], g_pool[gs_idx[i], s])
                    gains[i, s] = max_close(row, g_pool[ge_idx[i], s]) + scale - old - scale_sum[i, s]


__all__ = [
    "pair_index",
    "exchange_pairs",
    "transposition",
    "exchange_gains",
    "item_dosages",
    "dense_blocks",
    "dense_blocks_lex",
    "max_close",
    "lex_close",
    "candidate_gains",
    "candidate_gains_lex",
    "candidate_gains_indexed",
    "candidate_gains_indexed_dirty",
    "candidate_gains_lex_indexed",
]
