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

from haplotype_reconstruction.core.kernels import kernel, ro_view

from ..prepared import ASSEMBLY_CODES
from ..pairs import founder_maxima
from .messages import DOSAGE_BYTES, segments
from .objective import (
    centred,
    forward_sites,
    forward_sites_lex,
    lex_better,
    lex_founder_maxima,
    normalise,
    pair_code7,
    pair_dosages,
    unordered_pairs,
)
from .overloads import overloads_for
from .parameters import GAIN_CARRY_BYTES, GAIN_PATCH_BYTES
from .window import _ro_win, capacity, cover, held, held_site, locate, samples_of, site_cost, site_logs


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
                    order = np.argsort(-terms, kind="mergesort")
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
        _exchange_sample(f, g, np.int64(s), first, second, index, founders, per)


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
    founders = np.int64(1)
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
    """The lexicographic maximum of (row + g, cnt + gcnt) over the states (ULP-immune Lagrangian)."""
    best = -np.inf
    best_cnt = 0.0
    for q in range(len(row)):
        v = row[q] + g[q]
        n = cnt[q] + gcnt[q]
        if lex_better(v, n, best, best_cnt):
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


@kernel(overloads=(), cache=True, nogil=True)
def _focal_sites_reference(base_dos, base_lo, cand_patch, patch_lo, focal, win, row, R, e, j0, j1, s):
    """One block's sites [j0, j1) of _dense_blocks_focal() through the per-site accessors: the route of a block
    the window does not hold, and the reference of the direct route."""
    K = len(R)
    Rn = np.empty(K)
    ec = np.empty(ASSEMBLY_CODES)
    scanned = False
    for j in range(j0, j1):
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


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _dense_blocks_focal(base_dos, base_lo, cand_patch, patch_base, focal, win, offsets, row, R, e, b0, b1, s, scale):
    """dense_blocks() reading untouched pairs from shared base_dos and the K touched pairs from cand_patch.
    A block the window holds (window.held) is read column by column; the values and their order are
    _focal_sites_reference()'s."""
    K = len(R)
    Rn = np.empty(K)
    ec = np.empty(ASSEMBLY_CODES)
    costs = win[7]
    patch_lo = offsets[b0] - patch_base
    for b in range(b0, b1):
        j0 = offsets[b]
        j1 = offsets[b + 1]
        k, step, r = held(win, s, j0, j1)
        if step == 0:
            _focal_sites_reference(base_dos, base_lo, cand_patch, patch_lo, focal, win, row, R, e, j0, j1, s)
        else:
            scanned = False
            for j in range(j0, j1):
                if held_site(win, r, k, ec):
                    c = costs[r, k]
                    if c < np.inf:
                        _fused_step_focal(
                            row, c, R, Rn, ec, base_dos, j - base_lo, cand_patch, j - patch_lo, focal, scanned
                        )
                    else:
                        _emit_scan_focal(row, Rn, ec, base_dos, j - base_lo, cand_patch, j - patch_lo, focal)
                    for x in range(K):
                        R[x] = Rn[x]
                    scanned = True
                k += step
        scale += normalise(row)
    return scale


@kernel(overloads=(), cache=True, nogil=True)
def _lex_step_cell(row, cst, pos, ra, rac, rb, rbc, c, both, both_c, emit, m, mc, Rn, Rcn, b_idx):
    """Single-state lexicographic fused transition + emission + founder-maxima update (inlined)."""
    useb = lex_better(rb, rbc, ra, rac)
    w = (rb if useb else ra) - c
    wc = (rbc if useb else rac) + c
    v = row[pos]
    k = cst[pos]
    take = lex_better(w, wc, v, k)
    v = w if take else v
    k = wc if take else k
    take = lex_better(both, both_c, v, k)
    v = both if take else v
    k = both_c if take else k
    v += emit
    row[pos] = v
    cst[pos] = k
    take = lex_better(v, k, m, mc)
    m = v if take else m
    mc = k if take else mc
    r = Rn[b_idx]
    rc = Rcn[b_idx]
    take = lex_better(v, k, r, rc)
    Rn[b_idx] = v if take else r
    Rcn[b_idx] = k if take else rc
    return m, mc


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _lex_emit_cell(row, cst, pos, emit, m, mc, Rn, Rcn, b_idx):
    """Single-state lexicographic emission + founder-maxima update (inlined)."""
    v = row[pos] + emit
    k = cst[pos]
    row[pos] = v
    take = lex_better(v, k, m, mc)
    m = v if take else m
    mc = k if take else mc
    r = Rn[b_idx]
    rc = Rcn[b_idx]
    take = lex_better(v, k, r, rc)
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
        take = lex_better(R[x], Rc[x], G, Gc)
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


@kernel(overloads=(), cache=True, nogil=True)
def _focal_sites_lex_reference(base_dos, base_lo, cand_patch, patch_lo, focal, win, row, cnt, R, Rc, e, j0, j1, s):
    """One block's sites [j0, j1) of _dense_blocks_lex_focal() through the per-site accessors: the route of a
    block the window does not hold, and the reference of the direct route."""
    K = len(R)
    Rn = np.empty(K)
    Rcn = np.empty(K)
    ec = np.empty(ASSEMBLY_CODES)
    scanned = False
    for j in range(j0, j1):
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


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _dense_blocks_lex_focal(
    base_dos, base_lo, cand_patch, patch_base, focal, win, offsets, row, cnt, R, Rc, e, b0, b1, s, scale
):
    """dense_blocks_lex() reading untouched pairs from shared base_dos and the K touched pairs from cand_patch.
    A block the window holds (window.held) is read column by column; the values and their order are
    _focal_sites_lex_reference()'s."""
    K = len(R)
    Rn = np.empty(K)
    Rcn = np.empty(K)
    ec = np.empty(ASSEMBLY_CODES)
    costs = win[7]
    patch_lo = offsets[b0] - patch_base
    for b in range(b0, b1):
        j0 = offsets[b]
        j1 = offsets[b + 1]
        k, step, r = held(win, s, j0, j1)
        if step == 0:
            _focal_sites_lex_reference(
                base_dos, base_lo, cand_patch, patch_lo, focal, win, row, cnt, R, Rc, e, j0, j1, s
            )
        else:
            scanned = False
            for j in range(j0, j1):
                if held_site(win, r, k, ec):
                    c = costs[r, k]
                    if c < np.inf:
                        if not scanned:
                            lex_founder_maxima(row, cnt, R, Rc)
                        _lex_fused_step_focal(
                            row, cnt, c, R, Rc, Rn, Rcn, ec, base_dos, j - base_lo, cand_patch, j - patch_lo, focal
                        )
                    else:
                        _lex_emit_scan_focal(
                            row, cnt, Rn, Rcn, ec, base_dos, j - base_lo, cand_patch, j - patch_lo, focal
                        )
                    for x in range(K):
                        R[x] = Rn[x]
                        Rc[x] = Rcn[x]
                    scanned = True
                k += step
        scale += normalise(row)
    return scale


@kernel(overloads=(), cache=True, nogil=True)
def _plan_segments(first_block, end_block, any_dirty, use_dirty, blocks, states, offsets, win_cap):
    """Partition blocks touched by active candidates into segments; return ``(seg_lo, seg_hi, cand_seg_lo, cand_seg_hi)``.

    For each active non-empty candidate ``i``, ``[cand_seg_lo[i], cand_seg_hi[i])`` is the exact contiguous
    segment span covering ``[first_block[i], end_block[i])`` (length 1 iff single-segment); inactive or empty
    candidates receive ``(0, 0)``. Merges active intervals instead of scanning ``0..blocks-1`` so planning is
    ``O(C + n_act log n_act + n_used + C log n_segs)`` (``O(C + n_used + C log n_segs)`` when sorted).
    """
    count = len(first_block)
    cand_seg_lo = np.zeros(count, np.int64)
    cand_seg_hi = np.zeros(count, np.int64)
    act_lo = np.empty(count, np.int64)
    act_hi = np.empty(count, np.int64)
    n_act = 0
    prev_lo = np.int64(0)
    is_sorted = True
    for i in range(count):
        if use_dirty and not any_dirty[i]:
            continue
        s_start = first_block[i]
        s_end = end_block[i]
        if s_start >= s_end:
            continue
        if n_act > 0 and s_start < prev_lo:
            is_sorted = False
        prev_lo = np.int64(s_start)
        act_lo[n_act] = s_start
        act_hi[n_act] = s_end
        n_act += 1
    if n_act == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64), cand_seg_lo, cand_seg_hi
    if not is_sorted:
        order = np.argsort(act_lo[:n_act], kind="mergesort")
        s_lo_arr = np.empty(n_act, np.int64)
        s_hi_arr = np.empty(n_act, np.int64)
        for p in range(n_act):
            idx = order[p]
            s_lo_arr[p] = act_lo[idx]
            s_hi_arr[p] = act_hi[idx]
        act_lo = s_lo_arr
        act_hi = s_hi_arr
    r0 = act_lo[0]
    r1 = act_hi[0]
    n_runs = 0
    total_used = np.int64(0)
    for p in range(1, n_act):
        lo_p = act_lo[p]
        hi_p = act_hi[p]
        if lo_p <= r1:
            if hi_p > r1:
                r1 = hi_p
        else:
            act_lo[n_runs] = r0
            act_hi[n_runs] = r1
            total_used += r1 - r0
            n_runs += 1
            r0 = lo_p
            r1 = hi_p
    act_lo[n_runs] = r0
    act_hi[n_runs] = r1
    total_used += r1 - r0
    n_runs += 1
    seg_lo = np.empty(total_used, np.int64)
    seg_hi = np.empty(total_used, np.int64)
    n_segs = 0
    for r in range(n_runs):
        r0 = act_lo[r]
        r1 = act_hi[r]
        bounds = segments(offsets[r0 : r1 + 1], states, win_cap)
        for u in range(len(bounds) - 1):
            seg_lo[n_segs] = r0 + bounds[u]
            seg_hi[n_segs] = r0 + bounds[u + 1]
            n_segs += 1
    seg_lo = seg_lo[:n_segs]
    seg_hi = seg_hi[:n_segs]
    for i in range(count):
        if use_dirty and not any_dirty[i]:
            continue
        s_start = first_block[i]
        s_end = end_block[i]
        if s_start >= s_end:
            continue
        # Largest seg index with seg_lo[idx] <= s_start; smallest >= lo with seg_hi[idx] >= s_end.
        lo = np.searchsorted(seg_lo, s_start, side="right") - 1
        elo = np.searchsorted(seg_hi[lo:], s_end, side="left") + lo
        cand_seg_lo[i] = lo
        cand_seg_hi[i] = elo + 1
    return seg_lo, seg_hi, cand_seg_lo, cand_seg_hi


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _build_cand_patch(
    haps, leaves, offsets, focal, first_block, rows, row_offsets, act_idx, act_b0, act_b1, n_act, total_patch_sites
):
    """Build ``int8 (total_patch_sites, K)`` focal-pair dosage overrides for all active segment candidates."""
    founders = len(haps)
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
    return cand_patch


def _gain_carry_limits(founders: int, samples: int, n_cross: int, use_lex: bool, carry_bytes: int = GAIN_CARRY_BYTES):
    """Return ``(alloc_cross, sample_step, carry_nbytes)`` bounding ``row_all``/``cnt_all``/``scale_all``.

    Fits as many simultaneously live crossing candidates as possible into ``carry_bytes`` first (up to
    ``n_cross``) and then chooses the largest sample chunk ``sample_step`` within the remaining budget so
    streaming ``cover()`` sweeps each segment once per sample chunk instead of repeating across waves.
    """
    states = int(founders) * (int(founders) + 1) // 2
    if n_cross <= 0 or samples <= 0 or states <= 0:
        return 0, max(0, int(samples)), 0
    bytes_per_sample = ((2 if use_lex else 1) * states + 1) * 8
    cross_cap = max(1, int(carry_bytes) // bytes_per_sample)
    alloc_cross = min(int(n_cross), cross_cap)
    s_step = min(int(samples), max(1, int(carry_bytes) // (alloc_cross * bytes_per_sample)))
    return alloc_cross, s_step, alloc_cross * s_step * bytes_per_sample


@kernel(overloads=(), cache=True, nogil=True)
def _eval_gain_task(
    t_i,
    p0,
    s_lo,
    s_span,
    founders,
    use_lex,
    use_dirty,
    task_a,
    task_s,
    act_idx,
    act_b0,
    act_b1,
    patch_off,
    focal,
    first_block,
    end_block,
    f_idx,
    gs_idx,
    ge_idx,
    cross_slot,
    base_dos,
    base_dos_lo,
    cand_patch,
    win,
    offsets,
    f_pool,
    fc_pool,
    gs_pool,
    gcs_pool,
    ge_pool,
    gce_pool,
    row_all,
    cnt_all,
    scale_all,
    scale_sum,
    gains,
    switches,
):
    """Evaluate one flattened ``(candidate, sample)`` task inside ``_eval_gain_segment``."""
    if use_dirty:
        a_idx = task_a[t_i]
        s = task_s[t_i]
    else:
        a_idx = t_i // s_span
        s = s_lo + (t_i % s_span)
    g_a = p0 + a_idx
    i = act_idx[g_a]
    cb0 = act_b0[g_a]
    cb1 = act_b1[g_a]
    patch_base = patch_off[a_idx]
    k = focal[i]
    fi = f_idx[i]
    sl = cross_slot[i]
    R = np.empty(founders)
    Rc = np.empty(founders if use_lex else 0)
    e = np.empty(ASSEMBLY_CODES)
    if sl < 0:
        row = f_pool[fi, s].copy()
        cnt = fc_pool[fi, s].copy() if use_lex else np.empty(0)
        scale = 0.0
    else:
        s_rel = s - s_lo
        row = row_all[sl, s_rel]
        cnt = cnt_all[sl, s_rel] if use_lex else np.empty(0)
        if cb0 == first_block[i]:
            row[:] = f_pool[fi, s]
            if use_lex:
                cnt[:] = fc_pool[fi, s]
            scale = 0.0
        else:
            scale = scale_all[sl, s_rel]
    if use_lex:
        scale = _dense_blocks_lex_focal(
            base_dos, base_dos_lo, cand_patch, patch_base, k, win, offsets, row, cnt, R, Rc, e, cb0, cb1, s, scale
        )
    else:
        scale = _dense_blocks_focal(
            base_dos, base_dos_lo, cand_patch, patch_base, k, win, offsets, row, R, e, cb0, cb1, s, scale
        )
    if sl >= 0:
        scale_all[sl, s - s_lo] = scale
    if sl < 0 or cb1 == end_block[i]:
        gsi = gs_idx[i]
        gei = ge_idx[i]
        if use_lex:
            old, old_cnt = lex_close(f_pool[fi, s], fc_pool[fi, s], gs_pool[gsi, s], gcs_pool[gsi, s])
            best, best_cnt = lex_close(row, cnt, ge_pool[gei, s], gce_pool[gei, s])
            gains[i, s] = best + scale - old - scale_sum[i, s]
            switches[i, s] = best_cnt - old_cnt
        else:
            old = max_close(f_pool[fi, s], gs_pool[gsi, s])
            gains[i, s] = max_close(row, ge_pool[gei, s]) + scale - old - scale_sum[i, s]


@kernel(overloads=overloads_for(__name__, "_eval_gain_segment"), cache=True, parallel=True, nogil=True)
def _eval_gain_segment(
    haps,
    leaves,
    win,
    offsets,
    base_dos,
    base_dos_lo,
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
    use_lex,
    use_dirty,
    dirty_mask,
    act_idx,
    act_b0,
    act_b1,
    patch_off,
    n_act,
    s_lo,
    s_hi,
    patch_site_cap,
    cross_slot,
    row_all,
    cnt_all,
    scale_all,
    gains,
    switches,
):
    """Evaluate active candidates on one segment slice using a hoisted ``base_dos`` slab starting at ``base_dos_lo``."""
    founders = np.int64(len(haps))
    min_b = act_b0[0]
    max_b = act_b1[0]
    for a_idx in range(1, n_act):
        if act_b0[a_idx] < min_b:
            min_b = act_b0[a_idx]
        if act_b1[a_idx] > max_b:
            max_b = act_b1[a_idx]
    seg_lo = offsets[min_b]
    seg_hi = offsets[max_b]
    cover(win, seg_lo, seg_hi, s_lo, s_hi, np.bool_(False))
    s_span = s_hi - s_lo
    p0 = 0
    while p0 < n_act:
        p1 = p0
        sub_sites = np.int64(0)
        while p1 < n_act:
            c_sites = offsets[act_b1[p1]] - offsets[act_b0[p1]]
            if p1 > p0 and sub_sites + c_sites > patch_site_cap:
                break
            patch_off[p1 - p0] = sub_sites
            sub_sites += c_sites
            p1 += 1
        n_sub = p1 - p0
        patch_off[n_sub] = sub_sites
        if use_dirty:
            n_tasks = 0
            for a_idx in range(n_sub):
                i = act_idx[p0 + a_idx]
                for s in range(s_lo, s_hi):
                    if dirty_mask[i, s]:
                        n_tasks += 1
            if n_tasks == 0:
                p0 = p1
                continue
            task_a = np.empty(n_tasks, np.int64)
            task_s = np.empty(n_tasks, np.int64)
            t_pos = 0
            for a_idx in range(n_sub):
                i = act_idx[p0 + a_idx]
                for s in range(s_lo, s_hi):
                    if dirty_mask[i, s]:
                        task_a[t_pos] = a_idx
                        task_s[t_pos] = s
                        t_pos += 1
        else:
            n_tasks = n_sub * s_span
            task_a = np.empty(0, np.int64)
            task_s = np.empty(0, np.int64)
        cand_patch = _build_cand_patch(
            haps, leaves, offsets, focal, first_block, rows, row_offsets,
            act_idx[p0:p1], act_b0[p0:p1], act_b1[p0:p1], n_sub, sub_sites,
        )
        p0_i = np.int64(p0)
        for t_i in prange(n_tasks):
            _eval_gain_task(
                np.int64(t_i),
                p0_i,
                s_lo,
                s_span,
                founders,
                use_lex,
                use_dirty,
                task_a,
                task_s,
                act_idx,
                act_b0,
                act_b1,
                patch_off,
                focal,
                first_block,
                end_block,
                f_idx,
                gs_idx,
                ge_idx,
                cross_slot,
                base_dos,
                base_dos_lo,
                cand_patch,
                win,
                offsets,
                f_pool,
                fc_pool,
                gs_pool,
                gcs_pool,
                ge_pool,
                gce_pool,
                row_all,
                cnt_all,
                scale_all,
                scale_sum,
                gains,
                switches,
            )
        p0 = p1


@kernel(overloads=(), cache=True, nogil=True)
def _candidate_gains_core(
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
    use_lex,
    use_dirty,
    dirty_mask,
    gains,
    switches,
    carry_bytes,
    patch_bytes,
):
    """Shared O(K) patch + bounded-RAM core for plain, lex, indexed, and dirty-masked candidate gains.

    Single-segment candidates never allocate carry buffers; cross-segment candidates allocate ``row_all``
    (plus ``cnt_all`` and ``scale_all``) only for active crossing waves bounded by ``carry_bytes`` (with
    sample chunking when even one candidate exceeds ``carry_bytes``), and ``_build_cand_patch`` is
    sub-batched to ``patch_bytes``. Output is bit-identical to evaluating every candidate unchunked.
    """
    founders = len(haps)
    first, second = unordered_pairs(founders)
    states = len(first)
    samples = samples_of(win)
    count = len(focal)
    if count == 0 or samples == 0:
        return
    blocks = len(offsets) - 1
    any_dirty = np.zeros(count if use_dirty else 0, np.bool_)
    if use_dirty:
        n_any = 0
        for i in range(count):
            for s in range(samples):
                if dirty_mask[i, s]:
                    any_dirty[i] = True
                    n_any += 1
                    break
        if n_any == 0:
            return
    patch_site_cap = max(1, patch_bytes // (founders + 18))
    win_cap = capacity(win)
    seg_cap = win_cap if win_cap < patch_site_cap else patch_site_cap
    seg_lo_list, seg_hi_list, cand_seg_lo, cand_seg_hi = _plan_segments(
        first_block, end_block, any_dirty, use_dirty, blocks, states, offsets, seg_cap
    )
    n_segs = len(seg_lo_list)
    if n_segs == 0:
        return
    seg_s_cnt = np.zeros(n_segs, np.int64)
    n_single = 0
    n_cross = 0
    for i in range(count):
        span = cand_seg_hi[i] - cand_seg_lo[i]
        if span == 1:
            seg_s_cnt[cand_seg_lo[i]] += 1
            n_single += 1
        elif span >= 2:
            n_cross += 1
    if n_single == 0 and n_cross == 0:
        return
    seg_s_off = np.zeros(n_segs + 1, np.int64)
    for seg_i in range(n_segs):
        seg_s_off[seg_i + 1] = seg_s_off[seg_i] + seg_s_cnt[seg_i]
        seg_s_cnt[seg_i] = seg_s_off[seg_i]
    seg_s_ids = np.empty(n_single, np.int64)
    cross_idx = np.empty(n_cross, np.int64)
    cross_lo = np.empty(n_cross, np.int64)
    c_pos = 0
    for i in range(count):
        span = cand_seg_hi[i] - cand_seg_lo[i]
        if span == 1:
            si = cand_seg_lo[i]
            seg_s_ids[seg_s_cnt[si]] = i
            seg_s_cnt[si] += 1
        elif span >= 2:
            cross_idx[c_pos] = i
            cross_lo[c_pos] = cand_seg_lo[i]
            c_pos += 1
    if n_cross > 1:
        c_ord = np.argsort(cross_lo, kind="mergesort")
        cross_sorted = np.empty(n_cross, np.int64)
        for pos in range(n_cross):
            cross_sorted[pos] = cross_idx[c_ord[pos]]
        cross_idx = cross_sorted
    cross_slot = np.full(count, -1, np.int64)
    act_idx = np.empty(count, np.int64)
    act_b0 = np.empty(count, np.int64)
    act_b1 = np.empty(count, np.int64)
    patch_off = np.empty(count + 1, np.int64)
    if n_cross == 0:
        row_all = np.empty((0, 0, 0))
        cnt_all = np.empty((0, 0, 0))
        scale_all = np.empty((0, 0))
        for seg_i in range(n_segs):
            k0 = seg_s_off[seg_i]
            k1 = seg_s_off[seg_i + 1]
            n_act = k1 - k0
            if n_act == 0:
                continue
            for a_idx in range(n_act):
                i = seg_s_ids[k0 + a_idx]
                act_idx[a_idx] = i
                act_b0[a_idx] = first_block[i]
                act_b1[a_idx] = end_block[i]
            dos_lo = np.int64(offsets[seg_lo_list[seg_i]])
            dos_hi = np.int64(offsets[seg_hi_list[seg_i]])
            base_dos = pair_dosages(haps, first, second, dos_lo, dos_hi)
            _eval_gain_segment(
                haps, leaves, win, offsets, base_dos, dos_lo, f_pool, fc_pool, f_idx, gs_pool, gcs_pool, gs_idx,
                ge_pool, gce_pool, ge_idx, focal, first_block, end_block, rows, row_offsets, scale_sum,
                use_lex, use_dirty, dirty_mask, act_idx, act_b0, act_b1, patch_off, n_act,
                np.int64(0), np.int64(samples), patch_site_cap, cross_slot, row_all, cnt_all, scale_all,
                gains, switches,
            )
        return
    # Compute per-segment active crossing counts and inter-segment edge counts so crossing segments partition
    # into disjoint components and carry slots fit all live crossing candidates whenever carry_bytes permits.
    live_diff = np.zeros(n_segs + 1, np.int64)
    edge_diff = np.zeros(n_segs + 1, np.int64)
    for pos in range(n_cross):
        i = cross_idx[pos]
        lo_s = cand_seg_lo[i]
        hi_s = cand_seg_hi[i]
        live_diff[lo_s] += 1
        live_diff[hi_s] -= 1
        edge_diff[lo_s] += 1
        edge_diff[hi_s - 1] -= 1
    live = np.empty(n_segs, np.int64)
    edge_live = np.empty(n_segs, np.int64)
    cur_live = np.int64(0)
    cur_edge = np.int64(0)
    max_live_cross = np.int64(0)
    for seg_i in range(n_segs):
        cur_live += live_diff[seg_i]
        cur_edge += edge_diff[seg_i]
        live[seg_i] = cur_live
        edge_live[seg_i] = cur_edge
        if cur_live > max_live_cross:
            max_live_cross = cur_live
    bytes_per_sample = ((2 if use_lex else 1) * states + 1) * 8
    cross_cap = max(1, carry_bytes // bytes_per_sample)
    alloc_cross = max_live_cross if max_live_cross < cross_cap else cross_cap
    s_step = max(1, carry_bytes // (alloc_cross * bytes_per_sample))
    if s_step > samples:
        s_step = samples
    row_all = np.empty((alloc_cross, s_step, states))
    cnt_all = np.empty((alloc_cross, s_step, states)) if use_lex else np.empty((0, 0, 0))
    scale_all = np.empty((alloc_cross, s_step))
    seg_c_cnt = np.zeros(n_segs, np.int64)
    seg_c_off = np.zeros(n_segs + 1, np.int64)
    rem_buf = np.empty(n_cross, np.int64)
    next_rem_buf = np.empty(n_cross, np.int64)
    wave_buf = np.empty(n_cross, np.int64)
    free_stack = np.empty(alloc_cross, np.int64)
    end_head = np.full(n_segs + 1, -1, np.int64)
    end_next = np.full(count, -1, np.int64)
    empty_dos = np.empty((0, 0), np.int8)
    cp0 = np.int64(0)
    seg_cur = np.int64(0)
    while seg_cur < n_segs:
        if live[seg_cur] == 0:
            k0 = seg_s_off[seg_cur]
            k1 = seg_s_off[seg_cur + 1]
            n_act = k1 - k0
            if n_act > 0:
                for a_idx in range(n_act):
                    i = seg_s_ids[k0 + a_idx]
                    act_idx[a_idx] = i
                    act_b0[a_idx] = first_block[i]
                    act_b1[a_idx] = end_block[i]
                dos_lo = np.int64(offsets[seg_lo_list[seg_cur]])
                dos_hi = np.int64(offsets[seg_hi_list[seg_cur]])
                base_dos = pair_dosages(haps, first, second, dos_lo, dos_hi)
                _eval_gain_segment(
                    haps, leaves, win, offsets, base_dos, dos_lo, f_pool, fc_pool, f_idx, gs_pool, gcs_pool, gs_idx,
                    ge_pool, gce_pool, ge_idx, focal, first_block, end_block, rows, row_offsets, scale_sum,
                    use_lex, use_dirty, dirty_mask, act_idx, act_b0, act_b1, patch_off, n_act,
                    np.int64(0), np.int64(samples), patch_site_cap, cross_slot, row_all, cnt_all, scale_all,
                    gains, switches,
                )
            seg_cur += 1
            continue
        c_lo = seg_cur
        c_hi = seg_cur + 1
        while c_hi < n_segs and edge_live[c_hi - 1] > 0:
            c_hi += 1
        cp1 = cp0
        while cp1 < n_cross and cand_seg_lo[cross_idx[cp1]] < c_hi:
            cp1 += 1
        n_rem = cp1 - cp0
        for u in range(n_rem):
            rem_buf[u] = cross_idx[cp0 + u]
        comp_segs = c_hi - c_lo
        # Cache each segment's pair_dosages across sample chunks and overlapping waves of [c_lo, c_hi),
        # capped at DOSAGE_BYTES so long crossing components stay bounded in RAM.
        comp_dos = [empty_dos for _ in range(comp_segs)]
        comp_dos_ready = np.zeros(comp_segs, np.bool_)
        comp_dos_bytes = np.int64(0)
        dosage_cap = np.int64(DOSAGE_BYTES)
        comp_singles_pending = True
        evicted_up_to = c_lo
        while n_rem > 0:
            min_seg = cand_seg_lo[rem_buf[0]]
            max_seg = min_seg
            free_top = alloc_cross
            for sl in range(alloc_cross):
                free_stack[sl] = alloc_cross - 1 - sl
            r_pos = np.int64(0)
            n_wave = np.int64(0)
            n_next = np.int64(0)
            total_pairs = np.int64(0)
            for seg_i in range(min_seg, c_hi):
                rel = seg_i - c_lo
                h_i = end_head[rel]
                end_head[rel] = -1
                while h_i >= 0:
                    free_stack[free_top] = cross_slot[h_i]
                    free_top += 1
                    h_i = end_next[h_i]
                while r_pos < n_rem and cand_seg_lo[rem_buf[r_pos]] == seg_i:
                    i = rem_buf[r_pos]
                    r_pos += 1
                    if free_top > 0:
                        free_top -= 1
                        cross_slot[i] = free_stack[free_top]
                        wave_buf[n_wave] = i
                        n_wave += 1
                        hi_s = cand_seg_hi[i]
                        if hi_s > max_seg:
                            max_seg = hi_s
                        total_pairs += hi_s - seg_i
                        for s_idx in range(seg_i, hi_s):
                            seg_c_cnt[s_idx] += 1
                        eh_idx = hi_s - c_lo
                        end_next[i] = end_head[eh_idx]
                        end_head[eh_idx] = i
                    else:
                        next_rem_buf[n_next] = i
                        n_next += 1
            end_head[comp_segs] = -1
            span_segs = max_seg - min_seg
            seg_c_off[0] = 0
            for u in range(span_segs):
                seg_i = min_seg + u
                seg_c_off[u + 1] = seg_c_off[u] + seg_c_cnt[seg_i]
                seg_c_cnt[seg_i] = seg_c_off[u]
            seg_c_ids = np.empty(total_pairs, np.int64)
            for w in range(n_wave):
                i = wave_buf[w]
                for seg_i in range(cand_seg_lo[i], cand_seg_hi[i]):
                    seg_c_ids[seg_c_cnt[seg_i]] = i
                    seg_c_cnt[seg_i] += 1
            for seg_i in range(min_seg, max_seg):
                seg_c_cnt[seg_i] = 0
            include_singles = comp_singles_pending
            comp_singles_pending = False
            iter_lo = c_lo if include_singles else min_seg
            iter_hi = c_hi if include_singles else max_seg
            next_min_seg = cand_seg_lo[next_rem_buf[0]] if n_next > 0 else c_hi
            s_lo = np.int64(0)
            while s_lo < samples:
                s_hi = s_lo + s_step if s_lo + s_step < samples else np.int64(samples)
                is_last_chunk = s_hi == samples
                for seg_i in range(iter_lo, iter_hi):
                    seg_b0 = seg_lo_list[seg_i]
                    seg_b1 = seg_hi_list[seg_i]
                    n_act = np.int64(0)
                    if include_singles:
                        k0 = seg_s_off[seg_i]
                        k1 = seg_s_off[seg_i + 1]
                        for pos in range(k0, k1):
                            i = seg_s_ids[pos]
                            act_idx[n_act] = i
                            act_b0[n_act] = first_block[i]
                            act_b1[n_act] = end_block[i]
                            n_act += 1
                    if min_seg <= seg_i < max_seg:
                        u = seg_i - min_seg
                        for pos in range(seg_c_off[u], seg_c_off[u + 1]):
                            i = seg_c_ids[pos]
                            act_idx[n_act] = i
                            act_b0[n_act] = first_block[i] if first_block[i] > seg_b0 else seg_b0
                            act_b1[n_act] = end_block[i] if end_block[i] < seg_b1 else seg_b1
                            n_act += 1
                    if n_act == 0:
                        continue
                    d_idx = seg_i - c_lo
                    dos_lo = np.int64(offsets[seg_b0])
                    if comp_dos_ready[d_idx]:
                        seg_dos = comp_dos[d_idx]
                    else:
                        seg_dos = pair_dosages(haps, first, second, dos_lo, np.int64(offsets[seg_b1]))
                        if (
                            (not is_last_chunk or seg_i >= next_min_seg)
                            and comp_dos_bytes + seg_dos.nbytes <= dosage_cap
                        ):
                            comp_dos[d_idx] = seg_dos
                            comp_dos_ready[d_idx] = True
                            comp_dos_bytes += seg_dos.nbytes
                    _eval_gain_segment(
                        haps, leaves, win, offsets, seg_dos, dos_lo, f_pool, fc_pool, f_idx,
                        gs_pool, gcs_pool, gs_idx, ge_pool, gce_pool, ge_idx, focal, first_block, end_block,
                        rows, row_offsets, scale_sum, use_lex, use_dirty, dirty_mask, act_idx, act_b0, act_b1,
                        patch_off, n_act, s_lo, s_hi, patch_site_cap, cross_slot, row_all, cnt_all, scale_all,
                        gains, switches,
                    )
                    if is_last_chunk and seg_i < next_min_seg and comp_dos_ready[d_idx]:
                        comp_dos_bytes -= comp_dos[d_idx].nbytes
                        comp_dos[d_idx] = empty_dos
                        comp_dos_ready[d_idx] = False
                s_lo = s_hi
            while evicted_up_to < next_min_seg:
                e_idx = evicted_up_to - c_lo
                if comp_dos_ready[e_idx]:
                    comp_dos_bytes -= comp_dos[e_idx].nbytes
                    comp_dos[e_idx] = empty_dos
                    comp_dos_ready[e_idx] = False
                evicted_up_to += 1
            rem_buf, next_rem_buf = next_rem_buf, rem_buf
            n_rem = n_next
        cp0 = cp1
        seg_cur = c_hi


@kernel(overloads=overloads_for(__name__, "candidate_gains"), cache=True, nogil=True)
def candidate_gains(
    haps, leaves, win, offsets, f_start, g_start, focal, first_block, end_block, rows, row_offsets, g_end, scale_sum
):
    """Exact per-sample F gains (count x S) of one-founder content moves."""
    ident = np.arange(len(focal), dtype=np.int64)
    gains = np.zeros((len(focal), samples_of(win)))
    empty3 = np.empty((0, 0, 0))
    _candidate_gains_core(
        haps, leaves, win, offsets, f_start, empty3, ident, g_start, empty3, ident, g_end, empty3, ident,
        focal, first_block, end_block, rows, row_offsets, scale_sum, np.bool_(False), np.bool_(False),
        np.empty((0, 0), np.bool_), gains, np.empty((0, 0)), np.int64(GAIN_CARRY_BYTES), np.int64(GAIN_PATCH_BYTES),
    )
    return gains


_candidate_gains_kernel = candidate_gains


def candidate_gains(
    haps, leaves, win, offsets, f_start, g_start, focal, first_block, end_block, rows, row_offsets, g_end, scale_sum
):
    """Python boundary normalising ``win`` and ``offsets`` to zero-copy read-only views."""
    return _candidate_gains_kernel(
        haps, leaves, _ro_win(win), ro_view(offsets), f_start, g_start, focal, first_block, end_block,
        rows, row_offsets, g_end, scale_sum,
    )


candidate_gains.__doc__ = _candidate_gains_kernel.__doc__
candidate_gains.kernel_declaration = _candidate_gains_kernel.kernel_declaration  # type: ignore[attr-defined]
candidate_gains.overloads = _candidate_gains_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "candidate_gains_lex"), cache=True, nogil=True)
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
    samples = samples_of(win)
    gains = np.zeros((len(focal), samples))
    switches = np.zeros((len(focal), samples))
    _candidate_gains_core(
        haps, leaves, win, offsets, f_start, fcnt_start, ident, g_start, gcnt_start, ident, g_end, gcnt_end, ident,
        focal, first_block, end_block, rows, row_offsets, scale_sum, np.bool_(True), np.bool_(False),
        np.empty((0, 0), np.bool_), gains, switches, np.int64(GAIN_CARRY_BYTES), np.int64(GAIN_PATCH_BYTES),
    )
    return gains, switches


_candidate_gains_lex_kernel = candidate_gains_lex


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
    """Python boundary normalising ``win`` and ``offsets`` to zero-copy read-only views."""
    return _candidate_gains_lex_kernel(
        haps, leaves, _ro_win(win), ro_view(offsets), f_start, fcnt_start, g_start, gcnt_start,
        focal, first_block, end_block, rows, row_offsets, g_end, gcnt_end, scale_sum,
    )


candidate_gains_lex.__doc__ = _candidate_gains_lex_kernel.__doc__
candidate_gains_lex.kernel_declaration = _candidate_gains_lex_kernel.kernel_declaration  # type: ignore[attr-defined]
candidate_gains_lex.overloads = _candidate_gains_lex_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "candidate_gains_indexed"), cache=True, nogil=True)
def candidate_gains_indexed(
    haps, leaves, win, offsets, f_pool, f_idx, g_pool, gs_idx, ge_idx,
    focal, first_block, end_block, rows, row_offsets, scale_sum,
):
    """candidate_gains() reading deduplicated boundary pools via index arrays (zero (count, S, Q) copy)."""
    gains = np.zeros((len(focal), samples_of(win)))
    empty3 = np.empty((0, 0, 0))
    _candidate_gains_core(
        haps, leaves, win, offsets, f_pool, empty3, f_idx, g_pool, empty3, gs_idx, g_pool, empty3, ge_idx,
        focal, first_block, end_block, rows, row_offsets, scale_sum, np.bool_(False), np.bool_(False),
        np.empty((0, 0), np.bool_), gains, np.empty((0, 0)), np.int64(GAIN_CARRY_BYTES), np.int64(GAIN_PATCH_BYTES),
    )
    return gains


@kernel(overloads=overloads_for(__name__, "candidate_gains_lex_indexed"), cache=True, nogil=True)
def candidate_gains_lex_indexed(
    haps, leaves, win, offsets, f_pool, fc_pool, f_idx, g_pool, gc_pool, gs_idx, ge_idx,
    focal, first_block, end_block, rows, row_offsets, scale_sum,
):
    """candidate_gains_lex() reading deduplicated boundary pools via index arrays (zero (count, S, Q) copy)."""
    samples = samples_of(win)
    gains = np.zeros((len(focal), samples))
    switches = np.zeros((len(focal), samples))
    _candidate_gains_core(
        haps, leaves, win, offsets, f_pool, fc_pool, f_idx, g_pool, gc_pool, gs_idx, g_pool, gc_pool, ge_idx,
        focal, first_block, end_block, rows, row_offsets, scale_sum, np.bool_(True), np.bool_(False),
        np.empty((0, 0), np.bool_), gains, switches, np.int64(GAIN_CARRY_BYTES), np.int64(GAIN_PATCH_BYTES),
    )
    return gains, switches


@kernel(overloads=(), cache=True, nogil=True)
def candidate_gains_indexed_dirty(
    haps, leaves, win, offsets, f_pool, f_idx, g_pool, gs_idx, ge_idx,
    focal, first_block, end_block, rows, row_offsets, scale_sum, dirty_mask, gains,
):
    """Evaluate ONLY (candidate, sample) pairs where dirty_mask[i, s] is True into pre-populated gains.

    Allows partial stale-hit reuse in acceptance.py: samples whose flank/scale digest matched keep
    their cached exact gain while only dirty samples run the focal recursion (bit-identical)."""
    empty3 = np.empty((0, 0, 0))
    _candidate_gains_core(
        haps, leaves, win, offsets, f_pool, empty3, f_idx, g_pool, empty3, gs_idx, g_pool, empty3, ge_idx,
        focal, first_block, end_block, rows, row_offsets, scale_sum, np.bool_(False), np.bool_(True),
        dirty_mask, gains, np.empty((0, 0)), np.int64(GAIN_CARRY_BYTES), np.int64(GAIN_PATCH_BYTES),
    )


__all__ = [
    "pair_index",
    "exchange_pairs",
    "transposition",
    "exchange_gains",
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
