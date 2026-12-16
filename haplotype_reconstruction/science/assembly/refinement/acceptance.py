"""One exact Gauss-Seidel acceptance pass of a fixed-K search (compiled; fit.SweepEngine drives full fits).

Owns Gauss-Seidel move order and guard verdicts; never logs or opens storage.
The long junction kernel stays whole so exchange, full ranking, stale rescoring, message invalidation
and advancement retain one explicit state transition order.
Method: docs/methods/founder_refinement.md#acceptance (RS08–RS10).

The pass walks the junctions p = 0 .. B - 1 of the panel X in one orientation (workspace.Orientation:
forward or reversed site order). At every junction every founder-pair suffix exchange is scored
exactly from the carried forward and the current stored backward messages and the best is applied
while its gain exceeds TOL (at most EXCHANGE_ROUNDS times); then the content candidates anchored
there (one founder's rows on [p1, p2): the blocks where a window proposal differs from the current
panel) are scored exactly from the current messages at p1 and p2 (gains.py), best first, each
applied while its gain exceeds TOL (after CONTENT_FULL_ROUNDS acceptances the rest one at a time in
the last full ranking's order); coarse candidates also pass the shared-junction guard (guard.py);
then the forward message advances one block.

Ties: "best" is the best tie class of the exact gains (anchored single
linkage with the refinement quantum q_R = tie_rules.quantum("refine_F", F), core.ties rules: a
class chains consecutive gaps <= q; a class wider than 4q keeps value order), and inside a class
the content-smallest move: an exchange by its resulting pair of founder paths (each pair sorted,
compared lexicographically in the pass's block order), a content move by the moved founder's
resulting path, then its slot, then proposal order. The acceptance threshold TOL is a continuous threshold; only
moves above it are ranked.

Invariants: (i) the current panel equals sigma(start panel) on every block at or after `frontier`
(the furthest right end of a block changed by an accepted content move), sigma the composition of
the accepted suffix exchanges: the stored backward messages (and their per-block normalisers) read
through gperm are exact there, and an exact backward chain from the frontier is recomputed from the
current alleles before it is needed (only where an edit changed it: after a content move left of
the frontier the chain right of the move's end stays exact, after a suffix exchange its states are
relabelled); (ii) the carried forward message f is exact at every junction because blocks behind
it never change again in this pass; a lookahead of current forward messages is kept only up to the
first block a later edit touched.

The pass runs as successive nogil calls of JUNCTION_BATCH junctions; before every call its Numba
team is re-read from the budget, so cores freed by finished fits reach the running ones. The
lookahead and backward-chain caches carry over from call to call. Decisions, order and results
never depend on the thread count or the batching.
"""

from __future__ import annotations

from collections import namedtuple

import numpy as np
from numba import prange

from haplotype_reconstruction.core.errors import InputError, InvariantError
from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.core.ties import WIDE_CLASS_QUANTA, policy

from ..orders import _move_cmp
from .checkpoints import read as read_checkpoint
from .gains import (
    candidate_gains_indexed,
    candidate_gains_indexed_dirty,
    candidate_gains_lex_indexed,
    exchange_gains,
    exchange_pairs,
    parallel_exchanges,
    transposition,
)
from .guard import (
    _canonical_sites_impl,
    _path_switch_events_impl,
    _shared_savings_impl,
    removed_events_raw,
)
from .messages import advance, advance_lex, backward_chain, backward_chain_lex, forward_boundaries, forward_boundaries_lex
from .objective import backward_sites, backward_sites_lex, forward_sites_lex, normalise, pair_dosages, unordered_pairs
from .overloads import overloads_for
from .parameters import (
    ACCEPTANCE_GAIN_FLOOR,
    AFFECTED_GAIN_TOLERANCE,
    CONTENT_FULL_ROUNDS,
    EXCHANGE_ROUNDS,
    GAIN_CACHE_MIN_SLOTS,
    GAIN_CACHE_TEMPLATE_SLOTS,
    GUARD_TOLERANCE,
    junction_proposal_limit,
)
from .window import (
    BASE,
    COST_ORIENT,
    FIRST,
    LAST,
    LENGTH,
    RESIDENT,
    SITES,
    capacity,
    cover,
    samples_of,
    stretch,
    stretch_back,
)
from .workspace import sample_threads

# A move is accepted while its exact F gain exceeds TOL (log units), the refine_F noise floor.
# The 2^-9 quantum covers measured motion under 1e-6 relative GL noise (p99 9e-5 nats over ~4,300 contrasts).
TOL = ACCEPTANCE_GAIN_FLOOR
# A coarse move "lowers E" when gain + switch-cost change < -GUARD_TOLERANCE (E = F + the
# switch cost of the samples' lexicographic maximum paths). This guards dE, rather than a score tie:
# raising it would let moves with small negative dE bypass the guard. Its contrast under 1e-6 GL noise is unmeasured.
# Forward messages of the current panel computed ahead of the pass position at a time: at least this many blocks,
# further when a candidate starts further ahead. An acceptance truncates the lookahead at its edit and discards
# what lay beyond it, so a short floor limits wasted work. The extent never changes a value.
AHEAD_BLOCKS = 4
# Junctions per nogil call (the Numba team is re-read between calls).
JUNCTION_BATCH = 16
# On reaching a junction the pass covers the blocks it reads first (the lookahead and a fine
# window ahead of it), so a streaming window slides with the pass instead of jumping between its reads.
JUNCTION_REACH = 16 + 8  # Streaming window reach, in blocks.
# A tie class wider than this many quanta keeps value order (core.ties.WIDE_CLASS_QUANTA).
WIDE_QUANTA = WIDE_CLASS_QUANTA
# K-independent bounds on rescoring at one junction, so a pass stays
# O(K^3). Content candidates: the first CONTENT_FULL_ROUNDS acceptances rescore every remaining item
# (best first); after that the remaining items of the last full ranking are rescored one at a time in
# that ranking's order and each accepted while its own exact gain exceeds TOL (and the guard passes),
# so a junction costs at most (CONTENT_FULL_ROUNDS + 1) x its candidates evaluations. Suffix
# exchanges: at most EXCHANGE_ROUNDS accepted per junction and pass. A pass with no acceptance is
# unaffected (every item is scored once), so the fit's fixed point is the same kind; the binding
# counters (round_cap, exchange_cap) record every junction where a cap changed the search order.

MOVE_FINE, MOVE_COARSE = 1, 2
# Pass counters (the fit history's per-sweep record). false_positive: candidates evaluated but never accepted
# (once each); content_rounds: full rankings at junctions with candidates; round_cap: junctions where an item of
# the last full ranking was rescored alone (a junction that reaches the cap with no positive untried item exits
# without it); stale_evaluated: those single rescorings (their decisions compare one item, so content_tie does
# not count ties there); exchange_cap: junctions left with a positive exchange after EXCHANGE_ROUNDS; lex_items:
# coarse items above TOL in guarded rounds, whether or not the ranking reaches their lexicographic rescore
# (see _score_items); this count decides the search's next sweep mode;
# lex_abort: plain passes stopped for a guarded rerun.
ACC_KEYS = (
    "fine",
    "coarse",
    "exchange",
    "fine_gain",
    "coarse_gain",
    "exchange_gain",
    "evaluated",
    "false_positive",
    "guard_rejected",
    "guard_shared_tests",
    "guard_relaxed",
    "guard_shared_switches",
    "guard_traced_blocks",
    "chain_blocks",
    "ahead_blocks",
    "changed_blocks",
    "exchange_tie",
    "content_tie",
    "tie_wide",
    "content_rounds",
    "round_cap",
    "stale_evaluated",
    "exchange_cap",
    "lex_items",
    "lex_abort",
)
INTEGER_KEYS = frozenset(ACC_KEYS) - {"fine_gain", "coarse_gain", "exchange_gain", "guard_shared_switches"}
(
    _A_FINE,
    _A_COARSE,
    _A_EXCHANGE,
    _A_FINE_GAIN,
    _A_COARSE_GAIN,
    _A_EXCHANGE_GAIN,
    _A_EVALUATED,
    _A_FALSE_POSITIVE,
    _A_GUARD_REJECTED,
    _A_GUARD_TESTS,
    _A_GUARD_RELAXED,
    _A_GUARD_SWITCHES,
    _A_TRACED,
    _A_CHAIN,
    _A_AHEAD,
    _A_CHANGED,
    _A_EXCHANGE_TIE,
    _A_CONTENT_TIE,
    _A_TIE_WIDE,
    _A_ROUNDS,
    _A_ROUND_CAP,
    _A_STALE,
    _A_EXCHANGE_CAP,
    _A_LEX_ITEMS,
    _A_LEX_ABORT,
) = range(len(ACC_KEYS))

# Exact current backward messages on boundaries [start, end] (with counts under the guard) and the
# normalisers of blocks [start, end); valid only when ok.
Chain = namedtuple("Chain", ["ok", "start", "end", "values", "counts", "scales"])
# Exact current forward messages on boundaries [start, valid]; counts are populated only under the guard.
Ahead = namedtuple("Ahead", ["ok", "start", "valid", "values", "counts"])


# ------------------------------------------------------------------ lazy suffix permutation helpers (L-11)
@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _permute_2d(src, perm):
    """Return C-contiguous ``out[s, q] = src[s, perm[q]]``."""
    samples, states = src.shape
    out = np.empty((samples, states))
    for s in prange(samples):
        for q in range(states):
            out[s, q] = src[s, perm[q]]
    return out


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _permute_3d(src, perm):
    """Return C-contiguous ``out[t, s, q] = src[t, s, perm[q]]``."""
    n, samples, states = src.shape
    out = np.empty((n, samples, states))
    for task in prange(n * samples):
        t = task // samples
        s = task % samples
        for q in range(states):
            out[t, s, q] = src[t, s, perm[q]]
    return out


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _permute_3d_indexed(src, idx, perm):
    """Return C-contiguous ``out[t, s, q] = src[idx[t], s, perm[q]]``."""
    n = len(idx)
    samples, states = src.shape[1], src.shape[2]
    out = np.empty((n, samples, states))
    for task in prange(n * samples):
        t = task // samples
        s = task % samples
        si = idx[t]
        for q in range(states):
            out[t, s, q] = src[si, s, perm[q]]
    return out


@kernel(overloads=(), cache=True, nogil=True)
def _state_perms_from_founders(suf_perm, first, second, founders):
    """Build ``(state_perm, state_perm_inv, suf_active)`` where ``state_perm[q_log] = q_phys``."""
    states = len(first)
    suf_active = False
    for k in range(founders):
        if suf_perm[k] != k:
            suf_active = True
            break
    state_perm = np.arange(states, dtype=np.int64)
    state_perm_inv = np.arange(states, dtype=np.int64)
    if not suf_active:
        return state_perm, state_perm_inv, False
    for q in range(states):
        a = suf_perm[first[q]]
        b = suf_perm[second[q]]
        if a > b:
            a, b = b, a
        qp = a * (2 * founders - a + 1) // 2 + (b - a)
        state_perm[q] = qp
        state_perm_inv[qp] = q
    return state_perm, state_perm_inv, True


@kernel(overloads=(), cache=True, nogil=True)
def _apply_block_perm(X, haps, offsets, p, suf_perm, tmp_x, tmp_h):
    """Materialize logical row ``k <- physical suf_perm[k]`` on block ``p`` in place."""
    founders = X.shape[0]
    for k in range(founders):
        tmp_x[k] = X[suf_perm[k], p]
    for k in range(founders):
        X[k, p] = tmp_x[k]
    lo = offsets[p]
    hi = offsets[p + 1]
    tile = tmp_h.shape[1]
    for s0 in range(lo, hi, tile):
        s1 = s0 + tile if s0 + tile < hi else hi
        w = s1 - s0
        for k in range(founders):
            pk = suf_perm[k]
            for t in range(w):
                tmp_h[k, t] = haps[pk, s0 + t]
        for k in range(founders):
            for t in range(w):
                haps[k, s0 + t] = tmp_h[k, t]


@kernel(overloads=(), cache=True, nogil=True)
def _flush_suffix_perm(X, haps, offsets, p0, blocks, suf_perm, tmp_x, tmp_h):
    """Materialize ``suf_perm`` on blocks ``[p0, blocks)`` and reset it to identity."""
    for p in range(p0, blocks):
        _apply_block_perm(X, haps, offsets, p, suf_perm, tmp_x, tmp_h)
    for k in range(len(suf_perm)):
        suf_perm[k] = k


# ------------------------------------------------------------------ message caches
@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _row_eq_boundary(row_u, cnt_u, old_u, old_cnt_u, ob, s, use_lex, suf_active, state_perm):
    """Bitwise equality of physical ``(row, cnt)`` with logical ``(old_vals[ob, s], old_cnts[ob, s])``."""
    states = len(row_u)
    if suf_active:
        for q in range(states):
            if row_u[state_perm[q]] != old_u[ob, s, q]:
                return False
        if use_lex:
            for q in range(states):
                if cnt_u[state_perm[q]] != old_cnt_u[ob, s, q]:
                    return False
    else:
        for q in range(states):
            if row_u[q] != old_u[ob, s, q]:
                return False
        if use_lex:
            for q in range(states):
                if cnt_u[q] != old_cnt_u[ob, s, q]:
                    return False
    return True


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _backward_chain_early_stop(
    haps,
    win,
    offsets,
    end,
    end_cnt,
    gperm_arg,
    a,
    c,
    use_lex,
    suf_active,
    state_perm,
    state_perm_inv,
    old_ok,
    old_start,
    old_end,
    old_vals,
    old_cnts,
    old_scales,
    chain_clean,
):
    """Exact logical-order backward chain on ``[a, c]`` reading physical ``haps`` (under ``suf_active``),
    reusing clean blocks of ``old_vals`` whenever a sample's boundary matches bitwise (L-13)."""
    founders = len(haps)
    first, second = unordered_pairs(founders)
    states = len(first)
    samples = samples_of(win)
    nb = c - a
    out = np.empty((nb + 1, samples, states))
    out_cnt = np.empty((nb + 1, samples, states)) if use_lex else np.empty((0, 0, 0))
    scale = np.zeros((max(nb, 0), samples))
    cur_row = np.empty((samples, states))
    cur_cnt = np.empty((samples, states)) if use_lex else np.empty((0, 0))
    synced = np.zeros(samples, np.bool_)
    for s in prange(samples):
        for q in range(states):
            cur_row[s, q] = end[s, gperm_arg[q]]
        if suf_active:
            for q in range(states):
                out[nb, s, q] = cur_row[s, state_perm[q]]
        else:
            for q in range(states):
                out[nb, s, q] = cur_row[s, q]
        if use_lex:
            for q in range(states):
                cur_cnt[s, q] = end_cnt[s, gperm_arg[q]]
            if suf_active:
                for q in range(states):
                    out_cnt[nb, s, q] = cur_cnt[s, state_perm[q]]
            else:
                for q in range(states):
                    out_cnt[nb, s, q] = cur_cnt[s, q]
    if nb <= 0:
        return out, out_cnt, scale, np.int64(0)
    old_u = old_vals.view(np.uint64)
    old_cnt_u = old_cnts.view(np.uint64)
    cur_u = cur_row.view(np.uint64)
    cur_cnt_u = cur_cnt.view(np.uint64)
    cap = capacity(win)
    computed = np.int64(0)
    b1 = c
    while b1 > a:
        is_clean = old_ok and old_start <= b1 - 1 and b1 <= old_end and chain_clean[b1 - 1]
        if is_clean:
            clean_lo = b1 - 1
            while clean_lo > a and clean_lo - 1 >= old_start and chain_clean[clean_lo - 1]:
                clean_lo -= 1
            ob1 = b1 - old_start
            n_unsynced = 0
            for s in prange(samples):
                if not synced[s]:
                    if _row_eq_boundary(
                        cur_u[s], cur_cnt_u[s] if use_lex else cur_u[s], old_u, old_cnt_u, ob1, s, use_lex, suf_active, state_perm
                    ):
                        synced[s] = True
                    else:
                        n_unsynced += 1
            if n_unsynced == 0:
                nb_cp = b1 - clean_lo
                for task in prange(nb_cp * samples):
                    t = task // samples
                    s = task % samples
                    bx = clean_lo + t
                    ox = bx - old_start
                    dx = bx - a
                    for q in range(states):
                        out[dx, s, q] = old_vals[ox, s, q]
                    if use_lex:
                        for q in range(states):
                            out_cnt[dx, s, q] = old_cnts[ox, s, q]
                    scale[dx, s] = old_scales[ox, s]
                b1 = clean_lo
                continue
            target_lo = clean_lo if b1 - clean_lo <= 16 else b1 - 16
            b0 = stretch_back(offsets, target_lo, b1, cap)
        else:
            target_lo = a
            if old_ok:
                scan = b1 - 1
                while scan > a and not (old_start <= scan - 1 and scan <= old_end and chain_clean[scan - 1]):
                    scan -= 1
                target_lo = scan
            b0 = stretch_back(offsets, target_lo, b1, cap)
        lo = offsets[b0]
        cover(win, lo, offsets[b1], 0, samples, True)
        dos = pair_dosages(haps, first, second, lo, offsets[b1])
        computed += b1 - b0
        for s in prange(samples):
            if is_clean and synced[s]:
                for b in range(b1 - 1, b0 - 1, -1):
                    ox = b - old_start
                    dx = b - a
                    for q in range(states):
                        out[dx, s, q] = old_vals[ox, s, q]
                    if use_lex:
                        for q in range(states):
                            out_cnt[dx, s, q] = old_cnts[ox, s, q]
                    scale[dx, s] = old_scales[ox, s]
                continue
            R = np.empty(founders)
            Rc = np.empty(founders if use_lex else 0)
            e = np.empty(7)
            row = np.empty(states)
            cnt = np.empty(states if use_lex else 0)
            if synced[s]:
                synced[s] = False
                d1 = b1 - a
                if suf_active:
                    for q in range(states):
                        row[q] = out[d1, s, state_perm_inv[q]]
                    if use_lex:
                        for q in range(states):
                            cnt[q] = out_cnt[d1, s, state_perm_inv[q]]
                else:
                    for q in range(states):
                        row[q] = out[d1, s, q]
                    if use_lex:
                        for q in range(states):
                            cnt[q] = out_cnt[d1, s, q]
            else:
                for q in range(states):
                    row[q] = cur_row[s, q]
                if use_lex:
                    for q in range(states):
                        cnt[q] = cur_cnt[s, q]
            row_u = row.view(np.uint64)
            cnt_u = cnt.view(np.uint64)
            now_synced = False
            for b in range(b1 - 1, b0 - 1, -1):
                if use_lex:
                    backward_sites_lex(row, cnt, dos, lo, win, s, offsets[b], offsets[b + 1], R, Rc, e)
                else:
                    backward_sites(row, dos, lo, win, s, offsets[b], offsets[b + 1], R, e)
                dx = b - a
                scale[dx, s] = normalise(row)
                if suf_active:
                    for q in range(states):
                        out[dx, s, q] = row[state_perm[q]]
                    if use_lex:
                        for q in range(states):
                            out_cnt[dx, s, q] = cnt[state_perm[q]]
                else:
                    for q in range(states):
                        out[dx, s, q] = row[q]
                    if use_lex:
                        for q in range(states):
                            out_cnt[dx, s, q] = cnt[q]
                if is_clean and _row_eq_boundary(
                    row_u, cnt_u, old_u, old_cnt_u, b - old_start, s, use_lex, suf_active, state_perm
                ):
                    now_synced = True
                    synced[s] = True
                    for bx in range(b - 1, b0 - 1, -1):
                        ox = bx - old_start
                        dbx = bx - a
                        for q in range(states):
                            out[dbx, s, q] = old_vals[ox, s, q]
                        if use_lex:
                            for q in range(states):
                                out_cnt[dbx, s, q] = old_cnts[ox, s, q]
                        scale[dbx, s] = old_scales[ox, s]
                    break
            if not now_synced:
                for q in range(states):
                    cur_row[s, q] = row[q]
                if use_lex:
                    for q in range(states):
                        cur_cnt[s, q] = cnt[q]
        b1 = b0
    return out, out_cnt, scale, computed


@kernel(overloads=(), cache=True, nogil=True)
def _ensure_chain_impl(
    chain,
    old_chain,
    chain_clean,
    frontier,
    p,
    haps,
    win,
    offsets,
    stored,
    stored_cnt,
    gperm,
    guarded,
    acc,
    suf_active,
    state_perm,
    state_perm_inv,
):
    """Internal _ensure_chain supporting lazy suffix ``suf_perm`` and clean-block early stop."""
    if chain.ok and chain.end == frontier and p >= chain.start:
        return chain, old_chain
    empty_old = (
        Chain(False, np.int64(0), np.int64(0), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1)))
        if old_chain.ok
        else old_chain
    )
    if chain.ok and chain.end == frontier:
        if not old_chain.ok and not suf_active:
            ident = np.arange(chain.values.shape[2], dtype=np.int64)
            counts = chain.counts
            if guarded:
                head, head_cnt, head_scales = backward_chain_lex(
                    haps, win, offsets, chain.values[0], chain.counts[0], ident, p, chain.start
                )
                counts = np.concatenate((head_cnt[:-1], chain.counts))
            else:
                head, head_scales = backward_chain(haps, win, offsets, chain.values[0], ident, p, chain.start)
            acc[_A_CHAIN] += chain.start - p
            return (
                Chain(
                    True,
                    p,
                    chain.end,
                    np.concatenate((head[:-1], chain.values)),
                    counts,
                    np.concatenate((head_scales, chain.scales)),
                ),
                empty_old,
            )
        garg = state_perm_inv if suf_active else np.arange(chain.values.shape[2], dtype=np.int64)
        head, head_cnt, head_scales, done = _backward_chain_early_stop(
            haps,
            win,
            offsets,
            chain.values[0],
            chain.counts[0] if guarded else chain.values[0],
            garg,
            p,
            chain.start,
            guarded,
            suf_active,
            state_perm,
            state_perm_inv,
            old_chain.ok,
            old_chain.start,
            old_chain.end,
            old_chain.values,
            old_chain.counts,
            old_chain.scales,
            chain_clean,
        )
        counts = np.concatenate((head_cnt[:-1], chain.counts)) if guarded else chain.counts
        acc[_A_CHAIN] += done
        return (
            Chain(
                True,
                p,
                chain.end,
                np.concatenate((head[:-1], chain.values)),
                counts,
                np.concatenate((head_scales, chain.scales)),
            ),
            empty_old,
        )
    end, end_cnt = read_checkpoint(stored, frontier)
    if not old_chain.ok and not suf_active:
        counts = chain.counts
        if guarded:
            values, counts, scales = backward_chain_lex(haps, win, offsets, end, end_cnt, gperm, p, frontier)
        else:
            values, scales = backward_chain(haps, win, offsets, end, gperm, p, frontier)
        acc[_A_CHAIN] += frontier - p
        return Chain(True, p, frontier, values, counts, scales), empty_old
    garg = gperm[state_perm_inv] if suf_active else gperm
    values, v_cnt, scales, done = _backward_chain_early_stop(
        haps,
        win,
        offsets,
        end,
        end_cnt if guarded else end,
        garg,
        p,
        frontier,
        guarded,
        suf_active,
        state_perm,
        state_perm_inv,
        old_chain.ok,
        old_chain.start,
        old_chain.end,
        old_chain.values,
        old_chain.counts,
        old_chain.scales,
        chain_clean,
    )
    acc[_A_CHAIN] += done
    return Chain(True, p, frontier, values, v_cnt if guarded else chain.counts, scales), empty_old


@kernel(overloads=overloads_for(__name__, "_ensure_chain"), cache=True, nogil=True)
def _ensure_chain(chain, frontier, p, haps, win, offsets, stored, stored_cnt, gperm, guarded, acc):
    """The backward chain exact on boundaries [p, frontier]. A chain that still ends at the frontier
    but starts right of p is extended over blocks [p, start) from its exact value at start (the
    recursion from the frontier passes through that value), otherwise it is recomputed from the
    frontier."""
    empty_old = Chain(False, np.int64(0), np.int64(0), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1)))
    ident = np.arange(len(gperm), dtype=np.int64)
    out, _ = _ensure_chain_impl(
        chain,
        empty_old,
        np.zeros(1, np.bool_),
        frontier,
        p,
        haps,
        win,
        offsets,
        stored,
        stored_cnt,
        gperm,
        guarded,
        acc,
        np.bool_(False),
        ident,
        ident,
    )
    return out


@kernel(overloads=overloads_for(__name__, "_chain_from"), cache=True, nogil=True)
def _chain_from(chain, x, guarded):
    """The backward chain after an edit of blocks left of boundary x that leaves the frontier in
    place: its values and counts at boundaries >= x and the normalisers of blocks >= x depend only
    on blocks >= x and stay exact; boundaries left of x are dropped."""
    if not (chain.ok and chain.start <= x <= chain.end):
        return Chain(False, chain.start, chain.end, chain.values, chain.counts, chain.scales)
    k = x - chain.start
    return Chain(True, x, chain.end, chain.values[k:], chain.counts[k:] if guarded else chain.counts, chain.scales[k:])


@kernel(overloads=overloads_for(__name__, "_relabel_chain"), cache=True, parallel=True, nogil=True)
def _relabel_chain(chain, p, perm, guarded):
    """The backward chain after the suffix exchange perm at junction p: on every block from p on two
    founders' rows are swapped, so state q there holds the pair dosages of the former state perm[q];
    the backward recursion is the same up to that state order (its maxima and lexicographic maxima
    are order-free), so the exact messages and counts at boundaries >= p are the former ones
    relabelled and the block normalisers are unchanged. Boundaries left of p are dropped."""
    if not (chain.ok and chain.start <= p <= chain.end):
        return Chain(False, chain.start, chain.end, chain.values, chain.counts, chain.scales)
    k = p - chain.start
    boundaries, samples, states = chain.end - p + 1, chain.values.shape[1], chain.values.shape[2]
    relabelled = np.empty((boundaries, samples, states))
    relabelled_cnt = chain.counts
    if guarded:
        relabelled_cnt = np.empty((boundaries, samples, states))
    values = chain.values
    counts = chain.counts
    for task in prange(boundaries * samples):
        x, s = task // samples, task % samples
        for q in range(states):
            relabelled[x, s, q] = values[k + x, s, perm[q]]
        if guarded:
            for q in range(states):
                relabelled_cnt[x, s, q] = counts[k + x, s, perm[q]]
    return Chain(True, p, chain.end, relabelled, relabelled_cnt, chain.scales[k:])


@kernel(overloads=(), cache=True, nogil=True)
def _g_at_impl(
    chain,
    old_chain,
    chain_clean,
    x,
    p,
    frontier,
    haps,
    win,
    offsets,
    stored,
    stored_cnt,
    gperm,
    permuted,
    guarded,
    acc,
    suf_active,
    state_perm,
    state_perm_inv,
):
    """Internal _g_at returning ``(g, gc, chain, old_chain)``."""
    if x >= frontier:
        g, gc = read_checkpoint(stored, x)
        if permuted:
            g = _permute_2d(g, gperm)
            if guarded:
                gc = _permute_2d(gc, gperm)
        return g, gc, chain, old_chain
    chain, old_chain = _ensure_chain_impl(
        chain,
        old_chain,
        chain_clean,
        frontier,
        p,
        haps,
        win,
        offsets,
        stored,
        stored_cnt,
        gperm,
        guarded,
        acc,
        suf_active,
        state_perm,
        state_perm_inv,
    )
    g = chain.values[x - chain.start]
    gc = chain.counts[x - chain.start] if guarded else stored_cnt[0]
    return g, gc, chain, old_chain


@kernel(overloads=overloads_for(__name__, "_g_at"), cache=True, nogil=True)
def _g_at(chain, x, p, frontier, haps, win, offsets, stored, stored_cnt, gperm, permuted, guarded, acc):
    """Current backward message (and counts) at boundary x; returns (g, gc, chain)."""
    empty_old = Chain(False, np.int64(0), np.int64(0), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1)))
    ident = np.arange(len(gperm), dtype=np.int64)
    g, gc, chain, _ = _g_at_impl(
        chain,
        empty_old,
        np.zeros(1, np.bool_),
        x,
        p,
        frontier,
        haps,
        win,
        offsets,
        stored,
        stored_cnt,
        gperm,
        permuted,
        guarded,
        acc,
        np.bool_(False),
        ident,
        ident,
    )
    return g, gc, chain


@kernel(overloads=(), cache=True, nogil=True)
def _forward_to_impl(ahead, p, need, f, fcnt, haps, win, offsets, guarded, acc, suf_active, state_perm, state_perm_inv):
    """Internal _forward_to with geometric-growth rolling buffer (L-13) and lazy suffix permutation (L-11)."""
    blocks = len(offsets) - 1
    if ahead.ok and ahead.valid >= need and ahead.start <= p:
        return ahead
    keep = ahead.ok and ahead.start <= p <= ahead.valid
    if keep:
        a0 = ahead.valid
        start_v = ahead.values[a0 - ahead.start]
        start_c = ahead.counts[a0 - ahead.start] if guarded else fcnt
    else:
        a0 = p
        start_v = f
        start_c = fcnt
    stop = min(blocks, max(need, p + AHEAD_BLOCKS))
    sv_in = _permute_2d(start_v, state_perm_inv) if suf_active else start_v
    if guarded:
        sc_in = _permute_2d(start_c, state_perm_inv) if suf_active else start_c
        nv, nc = forward_boundaries_lex(haps, win, offsets, sv_in, sc_in, a0, stop)
        if suf_active:
            nv = _permute_3d(nv, state_perm)
            nc = _permute_3d(nc, state_perm)
    else:
        nv = forward_boundaries(haps, win, offsets, sv_in, a0, stop)
        if suf_active:
            nv = _permute_3d(nv, state_perm)
        nc = ahead.counts
    acc[_A_AHEAD] += stop - a0
    samples, states = nv.shape[1], nv.shape[2]
    if keep and stop - ahead.start + 1 <= ahead.values.shape[0]:
        # Append strictly past a0 >= p in place; cannot alias f (which sits at <= p).
        off = a0 - ahead.start
        n_new = stop - a0
        for t in range(1, n_new + 1):
            ahead.values[off + t] = nv[t]
        if guarded:
            for t in range(1, n_new + 1):
                ahead.counts[off + t] = nc[t]
        return Ahead(True, ahead.start, stop, ahead.values, ahead.counts)
    live = stop - p + 1
    extra = live // 2 if live // 2 > AHEAD_BLOCKS else AHEAD_BLOCKS
    new_cap = min(blocks - p + 1, live + extra)
    if new_cap < live:
        new_cap = live
    buf_v = np.empty((new_cap, samples, states))
    buf_c = np.empty((new_cap, samples, states)) if guarded else ahead.counts
    if keep:
        k0 = p - ahead.start
        n_keep = a0 - p
        for t in range(n_keep):
            buf_v[t] = ahead.values[k0 + t]
        for t in range(stop - a0 + 1):
            buf_v[n_keep + t] = nv[t]
        if guarded:
            for t in range(n_keep):
                buf_c[t] = ahead.counts[k0 + t]
            for t in range(stop - a0 + 1):
                buf_c[n_keep + t] = nc[t]
    else:
        for t in range(live):
            buf_v[t] = nv[t]
        if guarded:
            for t in range(live):
                buf_c[t] = nc[t]
    return Ahead(True, p, stop, buf_v, buf_c)


@kernel(overloads=overloads_for(__name__, "_forward_to"), cache=True, nogil=True)
def _forward_to(ahead, p, need, f, fcnt, haps, win, offsets, guarded, acc):
    """The lookahead: current forward messages valid on boundaries [p, need], extended from what is still
    valid (at least AHEAD_BLOCKS blocks ahead)."""
    ident = np.arange(f.shape[1], dtype=np.int64)
    return _forward_to_impl(ahead, p, need, f, fcnt, haps, win, offsets, guarded, acc, np.bool_(False), ident, ident)


@kernel(overloads=overloads_for(__name__, "_truncate_ahead"), cache=True, nogil=True)
def _truncate_ahead(ahead, x):
    """The lookahead after an edit at block x: valid no further than boundary x."""
    return Ahead(
        ahead.ok,
        ahead.start,
        min(ahead.valid, x),
        ahead.values,
        ahead.counts,
    )


# ---------------------------------------------- reuse state of a pass (standing-offer gain cache, exchange log)
# reuse = (keys uint64[C], check uint64[C], stamp int64[C], digests uint64[C, S], gains float64[C, S], stat int64[16],
# exchange_log int64[E + 1, 3]). The first six are the standing-offer gain cache of one search and pass orientation
# (one-slot placeholders when absent).
# An entry holds the exact per-sample gains of one content item, identified by two 64-bit keys of (founder, block
# range, item rows, the panel's rows on the range) and, per sample, a 64-bit digest of the messages the gain read
# (forward at the item's start, backward at both ends, the backward normalisers of its blocks). stat: 0 enabled,
# 1 verify, 2 stamp of the running pass (>= 1), 3 lookups, 4 item hits, 5 entries found with other messages,
# 6 their samples with equal digests, 7 their samples, 8 inserts, 9 evictions, 10 verify mismatches,
# 11 per-sample gains reused, 14 item-sites scored, 15 item-sites taken from the cache. stamp: 0 empty, -1 being
# filled by the running call, else the last pass that used it. Exactness: a hit needs the item's two 64-bit keys and
# every sample's 64-bit digest equal, so equal inputs up to a hash collision; the gains are then the bits a fresh
# evaluation gives (gains.candidate_gains is a pure function of these inputs). Gains of the two pass orientations
# differ in their last bits, so a table serves one orientation. exchange_log: row 0 holds the count, rows
# 1.. the pass's accepted suffix exchanges in order as (junction, founder a, founder b); a one-row log logs nothing.
G_ENABLED, G_VERIFY, G_STAMP, G_LOOKUPS, G_HITS, G_STALE, G_STALE_SAME, G_STALE_SAMPLES = 0, 1, 2, 3, 4, 5, 6, 7
G_INSERTS, G_EVICTIONS, G_BAD, G_REUSED = 8, 9, 10, 11
G_PROBES = 8


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _mix64(h, x):
    h = (h ^ x) * np.uint64(0x9E3779B97F4A7C15)
    h = h ^ (h >> np.uint64(29))
    h = h * np.uint64(0xBF58476D1CE4E5B9)
    h = h ^ (h >> np.uint64(32))
    return h


@kernel(overloads=(), cache=True, nogil=True)
def _item_key_perm(X, k, p1, p2, rows, r0, seed, suf_perm, suf_active):
    """64-bit key of logical item ``(k, [p1, p2), rows[r0:])`` on ``[p1, p2) >= mat``."""
    h = _mix64(seed, np.uint64(k))
    h = _mix64(h, np.uint64(p1))
    h = _mix64(h, np.uint64(p2))
    for t in range(p2 - p1):
        h = _mix64(h, np.uint64(rows[r0 + t]))
    for f in range(X.shape[0]):
        pf = suf_perm[f] if suf_active else f
        for x in range(p1, p2):
            h = _mix64(h, np.uint64(X[pf, x]))
    return h


@kernel(overloads=(), cache=True, nogil=True)
def _digest_1d_pair(a, b):
    """128-bit digest of two equal-length 1D float64 arrays."""
    au = a.view(np.uint64)
    bu = b.view(np.uint64)
    h1 = np.uint64(0x6A09E667F3BCC908)
    h2 = np.uint64(0xBB67AE8584CAA73B)
    for i in range(len(au)):
        av = au[i]
        bv = bu[i]
        h1 = _mix64(_mix64(h1, av), bv)
        h2 = _mix64(_mix64(h2, bv), av)
    return h1, h2


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _digest_2d_pair(a, b):
    """Deterministic 128-bit digest of two equal-shape 2D float64 arrays."""
    samples, states = a.shape
    au = a.view(np.uint64)
    bu = b.view(np.uint64)
    r1 = np.empty(samples, np.uint64)
    r2 = np.empty(samples, np.uint64)
    for s in prange(samples):
        h1 = np.uint64(0x243F6A8885A308D3) ^ np.uint64(s)
        h2 = np.uint64(0x13198A2E03707344) ^ np.uint64(s)
        for q in range(states):
            av = au[s, q]
            bv = bu[s, q]
            h1 = _mix64(_mix64(h1, av), bv)
            h2 = _mix64(_mix64(h2, bv), av)
        r1[s] = h1
        r2[s] = h2
    t1 = np.uint64(0xA4093822299F31D0)
    t2 = np.uint64(0x082EFA98EC4E6C89)
    for s in range(samples):
        t1 = _mix64(t1, r1[s])
        t2 = _mix64(t2, r2[s])
    return t1, t2


@kernel(overloads=overloads_for(__name__, "_item_key"), cache=True, nogil=True)
def _item_key(X, k, p1, p2, rows, r0, seed):
    """64-bit key of the content item (founder k's rows rows[r0:] on [p1, p2)) on the panel X."""
    h = _mix64(seed, np.uint64(k))
    h = _mix64(h, np.uint64(p1))
    h = _mix64(h, np.uint64(p2))
    for t in range(p2 - p1):
        h = _mix64(h, np.uint64(rows[r0 + t]))
    for f in range(X.shape[0]):
        for x in range(p1, p2):
            h = _mix64(h, np.uint64(X[f, x]))
    return h


@kernel(overloads=overloads_for(__name__, "_sample_digests"), cache=True, parallel=True, nogil=True)
def _sample_digests(fs, gs, ge, sums, out):
    """out[s]: 64-bit digest of the bits of sample s's messages at the item's ends and its backward normalisers."""
    samples, states = fs.shape
    fu = fs.view(np.uint64)
    gu = gs.view(np.uint64)
    eu = ge.view(np.uint64)
    su = sums.view(np.uint64)
    for s in prange(samples):
        h = np.uint64(0x243F6A8885A308D3)
        for q in range(states):
            h = _mix64(h, fu[s, q])
        for q in range(states):
            h = _mix64(h, gu[s, q])
        for q in range(states):
            h = _mix64(h, eu[s, q])
        out[s] = _mix64(h, su[s])


@kernel(overloads="f64[3], i64[1], f64[3], i64[1], i64[1], f64[2], u64[2]", cache=True, parallel=True, nogil=True)
def _sample_digests_indexed(f_pool, f_idx, g_pool, gs_idx, ge_idx, sums, out):
    """Batched parallel 64-bit message digests over all (item, sample) pairs via shared boundary views."""
    n_mem = len(f_idx)
    samples, states = f_pool.shape[1], f_pool.shape[2]
    fu = f_pool.view(np.uint64)
    gu = g_pool.view(np.uint64)
    su = sums.view(np.uint64)
    for task in prange(n_mem * samples):
        m = task // samples
        s = task % samples
        fi = f_idx[m]
        gsi = gs_idx[m]
        gei = ge_idx[m]
        h = np.uint64(0x243F6A8885A308D3)
        for q in range(states):
            h = _mix64(h, fu[fi, s, q])
        for q in range(states):
            h = _mix64(h, gu[gsi, s, q])
        for q in range(states):
            h = _mix64(h, gu[gei, s, q])
        out[m, s] = _mix64(h, su[m, s])


@kernel(overloads=overloads_for(__name__, "_gain_slot"), cache=True, nogil=True)
def _gain_slot(keys, check, stamp, k1, k2):
    """(slot, found) of the item (k1, k2): its entry, else the slot to fill: an empty one of its probe run, else the
    run's least recently used filled one; (-1, False) when the running call is filling all of them."""
    cap = len(keys)
    base = np.int64(k1 & np.uint64(cap - 1))
    victim = -1
    oldest = np.int64(0)
    for t in range(G_PROBES):
        j = (base + t) & (cap - 1)
        if stamp[j] != 0 and keys[j] == k1 and check[j] == k2:
            return j, True
        if stamp[j] == -1:
            continue
        if stamp[j] == 0:
            if victim < 0 or oldest != 0:
                victim = j
                oldest = 0
        elif victim < 0 or (oldest != 0 and stamp[j] < oldest):
            victim = j
            oldest = stamp[j]
    return victim, False


# ------------------------------------------------------------------ candidates
@kernel(overloads=overloads_for(__name__, "_set_rows"), cache=True, nogil=True)
def _set_rows(haps, leaves, offsets, founder, start, rows, lo, hi):
    """haps[founder] on blocks start + (0 .. hi - lo) from rows[lo:hi]."""
    for i in range(hi - lo):
        block = start + i
        leaf = leaves[block]
        r = rows[lo + i]
        for j in range(offsets[block], offsets[block + 1]):
            haps[founder, j] = leaf[r, j - offsets[block]]


@kernel(overloads=(), cache=True, nogil=True)
def _active_items_perm(
    q,
    X,
    lab,
    cand_start,
    cand_kind,
    cand_end,
    cand_k0,
    cand_row_start,
    cand_rows,
    accepted,
    it_cand,
    it_kind,
    it_k,
    it_p1,
    it_p2,
    it_rs,
    suf_perm,
    suf_active,
):
    """Internal _active_items reading physical row ``suf_perm[k]`` on blocks ``>= q`` when ``suf_active``."""
    n_items = 0
    for i in range(cand_start[q + 1] - cand_start[q]):
        if accepted[i]:
            continue
        cand = cand_start[q] + i
        k = lab[cand_k0[cand]]
        pk = suf_perm[k] if suf_active else k
        rs = cand_row_start[cand]
        lo = -1
        hi = -1
        for x in range(q, cand_end[cand]):
            if X[pk, x] != cand_rows[rs + x - q]:
                if lo < 0:
                    lo = x - q
                hi = x - q + 1
        if lo < 0:
            continue
        it_cand[n_items] = cand
        it_kind[n_items] = cand_kind[cand]
        it_k[n_items] = k
        it_p1[n_items] = q + lo
        it_p2[n_items] = q + hi
        it_rs[n_items] = rs + lo
        n_items += 1
    return n_items


@kernel(overloads=overloads_for(__name__, "_active_items"), cache=True, nogil=True)
def _active_items(
    q,
    X,
    lab,
    cand_start,
    cand_kind,
    cand_end,
    cand_k0,
    cand_row_start,
    cand_rows,
    accepted,
    it_cand,
    it_kind,
    it_k,
    it_p1,
    it_p2,
    it_rs,
):
    """Write the candidates anchored at junction q that differ from the current panel (skipping the
    junction's i-th candidate where accepted[i]) to the item arrays; returns how many. An item is
    the candidate restricted to the blocks [p1, p2) where it differs."""
    n_items = 0
    for i in range(cand_start[q + 1] - cand_start[q]):
        if accepted[i]:
            continue
        cand = cand_start[q] + i
        k = lab[cand_k0[cand]]
        rs = cand_row_start[cand]
        lo = -1
        hi = -1
        for x in range(q, cand_end[cand]):
            if X[k, x] != cand_rows[rs + x - q]:
                if lo < 0:
                    lo = x - q
                hi = x - q + 1
        if lo < 0:
            continue
        it_cand[n_items] = cand
        it_kind[n_items] = cand_kind[cand]
        it_k[n_items] = k
        it_p1[n_items] = q + lo
        it_p2[n_items] = q + hi
        it_rs[n_items] = rs + lo
        n_items += 1
    return n_items


@kernel(overloads=(), cache=True, nogil=True)
def _score_items_impl(
    n_items,
    it_kind,
    it_k,
    it_p1,
    it_p2,
    it_rs,
    cand_rows,
    p,
    frontier,
    haps,
    leaves,
    win,
    offsets,
    stored,
    stored_cnt,
    stored_scale,
    gperm,
    permuted,
    guarded,
    f,
    fcnt,
    chain,
    old_chain,
    chain_clean,
    ahead,
    acc,
    lex_item,
    X,
    reuse,
    suf_perm,
    suf_active,
    state_perm,
    state_perm_inv,
):
    """Internal _score_items supporting lazy suffix ``suf_perm`` and clean-block chain early stop."""
    samples, states = stored[0].shape[1], stored[0].shape[2]
    gain = np.zeros(n_items)
    switch = np.zeros(n_items)
    gains_s = np.zeros((n_items, samples))
    switches_s = np.zeros((n_items, samples))
    for group in range(2):
        members = np.empty(n_items, np.int64)
        n_mem = 0
        for i in range(n_items):
            if (group == 0 and lex_item < 0) or (group == 1 and i == lex_item):
                members[n_mem] = i
                n_mem += 1
        if n_mem == 0:
            continue
        lex = group == 1
        members = members[:n_mem]
        # The lookahead covers every member's first block, the only forward message the candidate kernels
        # read (f_start); accepted edits invalidate forward messages beyond their starts.
        last = it_p1[members[0]]
        for i in members:
            last = max(last, it_p1[i])
        ahead = _forward_to_impl(
            ahead, p, last, f, fcnt, haps, win, offsets, guarded, acc, suf_active, state_perm, state_perm_inv
        )
        a0 = ahead.start
        focal = np.empty(n_mem, np.int64)
        first_block = np.empty(n_mem, np.int64)
        end_block = np.empty(n_mem, np.int64)
        row_offsets = np.zeros(n_mem + 1, np.int64)
        for m in range(n_mem):
            i = members[m]
            focal[m] = it_k[i]
            first_block[m] = it_p1[i]
            end_block[m] = it_p2[i]
            row_offsets[m + 1] = row_offsets[m] + it_p2[i] - it_p1[i]
        flat = np.empty(row_offsets[n_mem], np.int64)
        for m in range(n_mem):
            i = members[m]
            for t in range(row_offsets[m + 1] - row_offsets[m]):
                flat[row_offsets[m] + t] = cand_rows[it_rs[i] + t]
        f_idx = np.empty(n_mem, np.int64)
        for m in range(n_mem):
            f_idx[m] = first_block[m] - a0
        # Deduplicate backward boundaries referenced by first_block and end_block:
        # at a junction, ~90 candidates share only ~2-12 unique boundaries, avoiding ~335 MiB
        # of duplicated (n_mem, S, Q) copies and redundant g[:, gperm] permutations.
        u_bounds = np.empty(2 * n_mem, np.int64)
        n_u = 0
        gs_idx = np.empty(n_mem, np.int64)
        ge_idx = np.empty(n_mem, np.int64)
        for m in range(n_mem):
            bx = first_block[m]
            pos = -1
            for t in range(n_u):
                if u_bounds[t] == bx:
                    pos = t
                    break
            if pos < 0:
                pos = n_u
                u_bounds[n_u] = bx
                n_u += 1
            gs_idx[m] = pos
        for m in range(n_mem):
            bx = end_block[m]
            pos = -1
            for t in range(n_u):
                if u_bounds[t] == bx:
                    pos = t
                    break
            if pos < 0:
                pos = n_u
                u_bounds[n_u] = bx
                n_u += 1
            ge_idx[m] = pos
        g_pool = np.empty((n_u, samples, states))
        gc_pool = np.zeros((n_u if lex else 1, samples if lex else 1, states if lex else 1))
        for t in range(n_u):
            g, gc, chain, old_chain = _g_at_impl(
                chain,
                old_chain,
                chain_clean,
                u_bounds[t],
                p,
                frontier,
                haps,
                win,
                offsets,
                stored,
                stored_cnt,
                gperm,
                permuted,
                guarded,
                acc,
                suf_active,
                state_perm,
                state_perm_inv,
            )
            g_pool[t] = g
            if lex:
                gc_pool[t] = gc
        # Backward normalisers of each candidate's blocks: deduplicated by (first_block, end_block),
        # added in exact block order.
        sums = np.zeros((n_mem, samples))
        for m in range(n_mem):
            lo_b, x = first_block[m], end_block[m]
            reused_sum = -1
            for prev_m in range(m):
                if first_block[prev_m] == lo_b and end_block[prev_m] == x:
                    reused_sum = prev_m
                    break
            if reused_sum >= 0:
                sums[m] = sums[reused_sum]
                continue
            if lo_b < min(x, frontier):
                chain, old_chain = _ensure_chain_impl(
                    chain,
                    old_chain,
                    chain_clean,
                    frontier,
                    p,
                    haps,
                    win,
                    offsets,
                    stored,
                    stored_cnt,
                    gperm,
                    guarded,
                    acc,
                    suf_active,
                    state_perm,
                    state_perm_inv,
                )
                hi_b = min(x, frontier)
                for r in range(lo_b - chain.start, hi_b - chain.start):
                    for s in range(samples):
                        sums[m, s] += chain.scales[r, s]
                lo_b = hi_b
            for r in range(lo_b, x):
                for s in range(samples):
                    sums[m, s] += stored_scale[r, s]
        if lex:
            if suf_active:
                focal_in = np.empty(n_mem, np.int64)
                u_f = np.empty(n_mem, np.int64)
                f_idx_in = np.empty(n_mem, np.int64)
                n_uf = 0
                for m in range(n_mem):
                    focal_in[m] = suf_perm[focal[m]]
                    fi = f_idx[m]
                    pos = -1
                    for t in range(n_uf):
                        if u_f[t] == fi:
                            pos = t
                            break
                    if pos < 0:
                        pos = n_uf
                        u_f[n_uf] = fi
                        n_uf += 1
                    f_idx_in[m] = pos
                f_pool_in = _permute_3d_indexed(ahead.values, u_f[:n_uf], state_perm_inv)
                fc_pool_in = _permute_3d_indexed(ahead.counts, u_f[:n_uf], state_perm_inv)
                g_pool_in = _permute_3d(g_pool, state_perm_inv)
                gc_pool_in = _permute_3d(gc_pool, state_perm_inv)
            else:
                focal_in = focal
                f_idx_in = f_idx
                f_pool_in = ahead.values
                fc_pool_in = ahead.counts
                g_pool_in = g_pool
                gc_pool_in = gc_pool
            member_gains, member_switches = candidate_gains_lex_indexed(
                haps,
                leaves,
                win,
                offsets,
                f_pool_in,
                fc_pool_in,
                f_idx_in,
                g_pool_in,
                gc_pool_in,
                gs_idx,
                ge_idx,
                focal_in,
                first_block,
                end_block,
                flat,
                row_offsets,
                sums,
            )
            for m in range(n_mem):
                i = members[m]
                total = 0.0
                changes = 0.0
                for s in range(samples):
                    total += member_gains[m, s]
                    changes += member_switches[m, s]
                gain[i] = total
                gains_s[i] = member_gains[m]
                switch[i] = changes
                switches_s[i] = member_switches[m]
        else:
            gkeys, gcheck, gstamp, gdig, ggain, gstat, _ = reuse
            for m in range(n_mem):
                gstat[14] += offsets[end_block[m]] - offsets[first_block[m]]
            use = gstat[G_ENABLED] != 0
            n_hit = 0
            if use:
                # Items whose inputs are those of a cached evaluation take its per-sample gains;
                # partially-stale items reuse every sample whose flank/scale digest still matches.
                verify = gstat[G_VERIFY] != 0
                stamp = gstat[G_STAMP]
                slot = np.full(n_mem, -1, np.int64)
                hit = np.zeros(n_mem, np.bool_)
                dirty = np.ones((n_mem, samples), np.bool_)
                dig = np.empty((n_mem, samples), np.uint64)
                cached = np.empty((n_mem, samples))
                _sample_digests_indexed(ahead.values, f_idx, g_pool, gs_idx, ge_idx, sums, dig)
                n_reused_samples = 0
                for m in range(n_mem):
                    i = members[m]
                    k1 = _item_key_perm(
                        X, it_k[i], it_p1[i], it_p2[i], cand_rows, it_rs[i], np.uint64(0x6A09E667F3BCC908), suf_perm, suf_active
                    )
                    k2 = _item_key_perm(
                        X, it_k[i], it_p1[i], it_p2[i], cand_rows, it_rs[i], np.uint64(0xBB67AE8584CAA73B), suf_perm, suf_active
                    )
                    j, found = _gain_slot(gkeys, gcheck, gstamp, k1, k2)
                    slot[m] = j
                    gstat[G_LOOKUPS] += 1
                    if found and gstamp[j] > 0:
                        same = 0
                        for s in range(samples):
                            if gdig[j, s] == dig[m, s]:
                                same += 1
                        if same == samples:
                            hit[m] = True
                            n_hit += 1
                            n_reused_samples += samples
                            gstat[G_HITS] += 1
                            gstat[15] += offsets[end_block[m]] - offsets[first_block[m]]
                            cached[m] = ggain[j]
                            for s in range(samples):
                                dirty[m, s] = False
                            gstamp[j] = stamp
                            continue
                        gstat[G_STALE] += 1
                        gstat[G_STALE_SAME] += same
                        gstat[G_STALE_SAMPLES] += samples
                        if same > 0:
                            for s in range(samples):
                                if gdig[j, s] == dig[m, s]:
                                    cached[m, s] = ggain[j, s]
                                    dirty[m, s] = False
                            n_reused_samples += same
                    elif not found and j >= 0:
                        gstat[G_INSERTS] += 1
                        if gstamp[j] != 0:
                            gstat[G_EVICTIONS] += 1
                        gkeys[j] = k1
                        gcheck[j] = k2
                    if j >= 0:
                        gstamp[j] = -1
                if n_reused_samples == 0 or verify or n_reused_samples < n_mem * samples:
                    if suf_active:
                        focal_in = np.empty(n_mem, np.int64)
                        u_f = np.empty(n_mem, np.int64)
                        f_idx_in = np.empty(n_mem, np.int64)
                        n_uf = 0
                        for m in range(n_mem):
                            focal_in[m] = suf_perm[focal[m]]
                            fi = f_idx[m]
                            pos = -1
                            for t in range(n_uf):
                                if u_f[t] == fi:
                                    pos = t
                                    break
                            if pos < 0:
                                pos = n_uf
                                u_f[n_uf] = fi
                                n_uf += 1
                            f_idx_in[m] = pos
                        f_pool_in = _permute_3d_indexed(ahead.values, u_f[:n_uf], state_perm_inv)
                        g_pool_in = _permute_3d(g_pool, state_perm_inv)
                    else:
                        focal_in = focal
                        f_idx_in = f_idx
                        f_pool_in = ahead.values
                        g_pool_in = g_pool
                    if n_reused_samples == 0 or verify:
                        member_gains = candidate_gains_indexed(
                            haps,
                            leaves,
                            win,
                            offsets,
                            f_pool_in,
                            f_idx_in,
                            g_pool_in,
                            gs_idx,
                            ge_idx,
                            focal_in,
                            first_block,
                            end_block,
                            flat,
                            row_offsets,
                            sums,
                        )
                        if verify:
                            for m in range(n_mem):
                                for s in range(samples):
                                    if not dirty[m, s] and member_gains[m, s] != cached[m, s]:
                                        gstat[G_BAD] += 1
                                        break
                    else:
                        member_gains = cached
                        candidate_gains_indexed_dirty(
                            haps,
                            leaves,
                            win,
                            offsets,
                            f_pool_in,
                            f_idx_in,
                            g_pool_in,
                            gs_idx,
                            ge_idx,
                            focal_in,
                            first_block,
                            end_block,
                            flat,
                            row_offsets,
                            sums,
                            dirty,
                            member_gains,
                        )
                        gstat[G_REUSED] += n_reused_samples
                else:
                    member_gains = cached
                    gstat[G_REUSED] += n_reused_samples
                for m in range(n_mem):
                    j = slot[m]
                    if j >= 0 and not hit[m]:
                        ggain[j] = member_gains[m]
                        gdig[j] = dig[m]
                        gstamp[j] = stamp
            else:
                if suf_active:
                    focal_in = np.empty(n_mem, np.int64)
                    u_f = np.empty(n_mem, np.int64)
                    f_idx_in = np.empty(n_mem, np.int64)
                    n_uf = 0
                    for m in range(n_mem):
                        focal_in[m] = suf_perm[focal[m]]
                        fi = f_idx[m]
                        pos = -1
                        for t in range(n_uf):
                            if u_f[t] == fi:
                                pos = t
                                break
                        if pos < 0:
                            pos = n_uf
                            u_f[n_uf] = fi
                            n_uf += 1
                        f_idx_in[m] = pos
                    f_pool_in = _permute_3d_indexed(ahead.values, u_f[:n_uf], state_perm_inv)
                    g_pool_in = _permute_3d(g_pool, state_perm_inv)
                else:
                    focal_in = focal
                    f_idx_in = f_idx
                    f_pool_in = ahead.values
                    g_pool_in = g_pool
                member_gains = candidate_gains_indexed(
                    haps,
                    leaves,
                    win,
                    offsets,
                    f_pool_in,
                    f_idx_in,
                    g_pool_in,
                    gs_idx,
                    ge_idx,
                    focal_in,
                    first_block,
                    end_block,
                    flat,
                    row_offsets,
                    sums,
                )
            for m in range(n_mem):
                i = members[m]
                total = 0.0
                for s in range(samples):
                    total += member_gains[m, s]
                gain[i] = total
                gains_s[i] = member_gains[m]
    if guarded and lex_item < 0:
        # Count coarse items above TOL in guarded rounds; lex_items selects the next sweep's message mode.
        for i in range(n_items):
            if it_kind[i] == MOVE_COARSE and gain[i] > TOL:
                acc[_A_LEX_ITEMS] += 1
    return gain, switch, gains_s, switches_s, chain, old_chain, ahead


@kernel(overloads=overloads_for(__name__, "_score_items"), cache=True, nogil=True)
def _score_items(
    n_items,
    it_kind,
    it_k,
    it_p1,
    it_p2,
    it_rs,
    cand_rows,
    p,
    frontier,
    haps,
    leaves,
    win,
    offsets,
    stored,
    stored_cnt,
    stored_scale,
    gperm,
    permuted,
    guarded,
    f,
    fcnt,
    chain,
    ahead,
    acc,
    lex_item,
    X,
    reuse,
):
    """Exact gains of the items at junction p: with lex_item < 0 every item with the plain kernel (switch
    changes zero); with lex_item = i >= 0 item i alone with the lexicographic kernel, for its switch-cost
    changes (its gains equal the plain ones: the lexicographic recursion's scores are the plain recursion's).
    Lazy lexicographic scoring: under the guard the ranking loop rescores lexicographically
    only the coarse items it reaches in decision order (up to the chosen one). The round makes no
    decision on an item it does not reach. Returns (total gains, total switch changes,
    per-sample gains, per-sample switch changes, chain, ahead); totals are summed in sample order."""
    empty_old = Chain(False, np.int64(0), np.int64(0), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1)))
    f_ident = np.arange(len(haps), dtype=np.int64)
    s_ident = np.arange(len(gperm), dtype=np.int64)
    gain, switch, gains_s, switches_s, chain, _, ahead = _score_items_impl(
        n_items,
        it_kind,
        it_k,
        it_p1,
        it_p2,
        it_rs,
        cand_rows,
        p,
        frontier,
        haps,
        leaves,
        win,
        offsets,
        stored,
        stored_cnt,
        stored_scale,
        gperm,
        permuted,
        guarded,
        f,
        fcnt,
        chain,
        empty_old,
        np.zeros(1, np.bool_),
        ahead,
        acc,
        lex_item,
        X,
        reuse,
        f_ident,
        np.bool_(False),
        s_ident,
        s_ident,
    )
    return gain, switch, gains_s, switches_s, chain, ahead


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _advance_lex_subset(haps, win, offsets, start, start_cnt, samples, a, c):
    """Advance carried lexicographic forward messages for ``samples`` only over blocks ``[a, c)`` (L-05)."""
    founders = len(haps)
    first, second = unordered_pairs(founders)
    n = len(samples)
    states = start.shape[1]
    out = np.empty((n, states))
    out_cnt = np.empty((n, states))
    for i in range(n):
        s = samples[i]
        for q in range(states):
            out[i, q] = start[s, q]
            out_cnt[i, q] = start_cnt[s, q]
    if n == 0 or c <= a:
        return out, out_cnt
    total_samples = samples_of(win)
    meta = win[8]
    reverse_win = win[9]
    sites_total = meta[SITES]
    orient = 1 if reverse_win else 0
    cap = capacity(win)
    b0 = a
    while b0 < c:
        b1 = stretch(offsets, b0, c, cap)
        lo = offsets[b0]
        hi = offsets[b1]
        if meta[RESIDENT] == 0 and hi > lo:
            f_lo, f_hi = (sites_total - hi, sites_total - lo) if reverse_win else (lo, hi)
            already = (
                meta[LENGTH] > 0
                and f_lo >= meta[BASE]
                and f_hi <= meta[BASE] + meta[LENGTH]
                and meta[FIRST] == 0
                and meta[LAST] >= total_samples
                and meta[COST_ORIENT] == orient
            )
            if not already and 2 * n >= total_samples:
                cover(win, lo, hi, 0, total_samples, False)
        dos = pair_dosages(haps, first, second, lo, hi)
        for i in prange(n):
            s = samples[i]
            R = np.empty(founders)
            Rc = np.empty(founders)
            e = np.empty(7)
            row = out[i]
            cnt = out_cnt[i]
            for b in range(b0, b1):
                forward_sites_lex(row, cnt, dos, lo, win, s, offsets[b], offsets[b + 1], R, Rc, e)
                normalise(row)
        b0 = b1
    return out, out_cnt


@kernel(overloads=(), cache=True, nogil=True)
def _uncredited_switches_impl(
    haps,
    leaves,
    win,
    offsets,
    p,
    k,
    p1,
    p2,
    cand_rows,
    rs,
    gains_s,
    switches_s,
    frontier,
    local,
    local_cnt,
    stored,
    stored_cnt,
    gperm,
    permuted,
    f,
    fcnt,
    first,
    second,
    chain,
    old_chain,
    chain_clean,
    ahead,
    acc,
    reverse,
    suf_perm,
    suf_active,
    state_perm,
    state_perm_inv,
):
    """Internal _uncredited_switches returning ``(C_shared, chain, old_chain, ahead, lo_blk, hi_blk, site_lo, site_hi)``."""
    samples = len(gains_s)
    blocks = len(offsets) - 1
    total_sites = offsets[blocks]
    states = len(first)
    rows = cand_rows[rs : rs + p2 - p1].copy()
    n_aff = 0
    affected = np.empty(samples, np.int64)
    for s in range(samples):
        if switches_s[s] != 0.0 or abs(gains_s[s]) > AFFECTED_GAIN_TOLERANCE:
            affected[n_aff] = s
            n_aff += 1
    affected = affected[:n_aff]
    if n_aff == 0:
        return 0.0, chain, old_chain, ahead, np.int64(-1), np.int64(-1), total_sites, np.int64(0)
    mat_block = p if suf_active else np.int64(blocks)
    mat_site = offsets[p] if suf_active else total_sites
    # removed events per settled sample (flattened, in settling order; amortized doubling buffer)
    rem_sample = np.empty(samples, np.int64)
    rem_offsets = np.zeros(samples + 1, np.int64)
    rem_cap = 64
    rem_events = np.empty((rem_cap, 3), np.int64)
    rem_costs = np.empty(rem_cap)
    rem_len = 0
    n_rem = 0
    lo_blk = np.int64(blocks)
    hi_blk = np.int64(0)
    width = 2
    while len(affected):
        lo, hi = max(0, p1 - width), min(blocks, p2 + width)
        if lo < lo_blk:
            lo_blk = lo
        if hi > hi_blk:
            hi_blk = hi
        na = len(affected)
        if lo < p:
            anchor = (lo // JUNCTION_BATCH) * JUNCTION_BATCH
            f_lo, c_lo = local[lo // JUNCTION_BATCH], local_cnt[lo // JUNCTION_BATCH]
            if anchor != lo:
                fa, ca = _advance_lex_subset(haps, win, offsets, f_lo, c_lo, affected, anchor, lo)
            else:
                fa = np.empty((na, states))
                ca = np.empty((na, states))
                for i in range(na):
                    fa[i] = f_lo[affected[i]]
                    ca[i] = c_lo[affected[i]]
        elif lo == p:
            fa = np.empty((na, states))
            ca = np.empty((na, states))
            for i in range(na):
                fa[i] = f[affected[i]]
                ca[i] = fcnt[affected[i]]
        else:
            ahead = _forward_to_impl(
                ahead, p, lo, f, fcnt, haps, win, offsets, True, acc, suf_active, state_perm, state_perm_inv
            )
            f_lo, c_lo = ahead.values[lo - ahead.start], ahead.counts[lo - ahead.start]
            fa = np.empty((na, states))
            ca = np.empty((na, states))
            for i in range(na):
                fa[i] = f_lo[affected[i]]
                ca[i] = c_lo[affected[i]]
        g_hi, gc_hi, chain, old_chain = _g_at_impl(
            chain,
            old_chain,
            chain_clean,
            hi,
            p,
            frontier,
            haps,
            win,
            offsets,
            stored,
            stored_cnt,
            gperm,
            permuted,
            True,
            acc,
            suf_active,
            state_perm,
            state_perm_inv,
        )
        ga = np.empty((na, states))
        gca = np.empty((na, states))
        for i in range(na):
            ga[i] = g_hi[affected[i]]
            gca[i] = gc_hi[affected[i]]
        old = _path_switch_events_impl(
            haps, leaves, win, offsets, fa, ca, ga, gca, lo, hi, affected, -1, 0, 0, rows, reverse, mat_block, suf_perm
        )
        new = _path_switch_events_impl(
            haps, leaves, win, offsets, fa, ca, ga, gca, lo, hi, affected, k, p1, p2, rows, reverse, mat_block, suf_perm
        )
        acc[_A_TRACED] += (hi - lo) * na
        everything = lo == 0 and hi == blocks
        keep = np.ones(na, np.bool_)
        for i in range(na):
            if everything or (old[0][i] == new[0][i] and old[1][i] == new[1][i]):
                keep[i] = False
                s_i = affected[i]
                old_c = _canonical_sites_impl(
                    old[4][i],
                    old[3][i],
                    s_i,
                    haps,
                    leaves,
                    win,
                    offsets,
                    first,
                    second,
                    -1,
                    0,
                    0,
                    rows,
                    offsets[lo],
                    mat_site,
                    suf_perm,
                )
                new_c = _canonical_sites_impl(
                    new[4][i],
                    new[3][i],
                    s_i,
                    haps,
                    leaves,
                    win,
                    offsets,
                    first,
                    second,
                    k,
                    p1,
                    p2,
                    rows,
                    offsets[lo],
                    mat_site,
                    suf_perm,
                )
                gone, gone_costs = removed_events_raw(old_c, old[4][i], len(old_c), new_c, len(new_c), old[5][i])
                ng = len(gone)
                if ng:
                    if rem_len + ng > rem_cap:
                        new_cap = rem_cap * 2
                        while new_cap < rem_len + ng:
                            new_cap *= 2
                        new_ev = np.empty((new_cap, 3), np.int64)
                        new_co = np.empty(new_cap)
                        for idx_r in range(rem_len):
                            new_ev[idx_r, 0] = rem_events[idx_r, 0]
                            new_ev[idx_r, 1] = rem_events[idx_r, 1]
                            new_ev[idx_r, 2] = rem_events[idx_r, 2]
                            new_co[idx_r] = rem_costs[idx_r]
                        rem_events = new_ev
                        rem_costs = new_co
                        rem_cap = new_cap
                    for idx_g in range(ng):
                        rem_events[rem_len + idx_g, 0] = gone[idx_g, 0]
                        rem_events[rem_len + idx_g, 1] = gone[idx_g, 1]
                        rem_events[rem_len + idx_g, 2] = gone[idx_g, 2]
                        rem_costs[rem_len + idx_g] = gone_costs[idx_g]
                    rem_len += ng
                    rem_sample[n_rem] = affected[i]
                    rem_offsets[n_rem + 1] = rem_len
                    n_rem += 1
        affected = affected[keep]
        width *= 2
    site_lo = offsets[lo_blk]
    site_hi = offsets[hi_blk]
    if n_rem == 0:
        return 0.0, chain, old_chain, ahead, lo_blk, hi_blk, site_lo, site_hi
    saved = np.zeros(samples)
    for s in range(samples):
        if switches_s[s] < 0.0:
            saved[s] = -switches_s[s]
    total, iv_lo, iv_hi = _shared_savings_impl(
        rem_sample[:n_rem],
        rem_offsets[: n_rem + 1],
        rem_events[:rem_len],
        rem_costs[:rem_len],
        saved,
        k,
        first,
        second,
        haps,
        win,
        total_sites,
        mat_site,
        suf_perm,
    )
    if iv_lo < site_lo:
        site_lo = iv_lo
    if iv_hi > site_hi:
        site_hi = iv_hi
    return total, chain, old_chain, ahead, lo_blk, hi_blk, site_lo, site_hi


@kernel(overloads=overloads_for(__name__, "_uncredited_switches"), cache=True, nogil=True)
def _uncredited_switches(
    haps,
    leaves,
    win,
    offsets,
    p,
    k,
    p1,
    p2,
    cand_rows,
    rs,
    gains_s,
    switches_s,
    frontier,
    local,
    local_cnt,
    stored,
    stored_cnt,
    gperm,
    permuted,
    f,
    fcnt,
    first,
    second,
    chain,
    ahead,
    acc,
    reverse,
):
    """C_shared of a coarse candidate (founder k's rows cand_rows[rs:] on [p1, p2)): the samples it
    affects are traced with and without it on a window around [p1, p2) that doubles until the two
    paths of a sample agree at both window ends (or the window is the whole component); their
    removed switch events (with their costs) go to guard.shared_savings. Returns (C_shared, chain,
    ahead)."""
    empty_old = Chain(False, np.int64(0), np.int64(0), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1)))
    f_ident = np.arange(len(haps), dtype=np.int64)
    s_ident = np.arange(len(gperm), dtype=np.int64)
    total, chain, _, ahead, _, _, _, _ = _uncredited_switches_impl(
        haps,
        leaves,
        win,
        offsets,
        p,
        k,
        p1,
        p2,
        cand_rows,
        rs,
        gains_s,
        switches_s,
        frontier,
        local,
        local_cnt,
        stored,
        stored_cnt,
        gperm,
        permuted,
        f,
        fcnt,
        first,
        second,
        chain,
        empty_old,
        np.zeros(1, np.bool_),
        ahead,
        acc,
        reverse,
        f_ident,
        np.bool_(False),
        s_ident,
        s_ident,
    )
    return total, chain, ahead


# ------------------------------------------------------------------ tie rules


@kernel(overloads=overloads_for(__name__, "_move_before"), cache=True, nogil=True)
def _move_before(u, v, gain, X, cand_rows, it_k, it_p1, it_p2, it_rs, it_cand, by_value, reverse):
    """Decision order of ranked content moves u, v (indices into the scored items): by exact gain (when by_value),
    then content (_move_cmp)."""
    if by_value and gain[u] != gain[v]:
        return gain[u] > gain[v]
    return (
        _move_cmp(
            X,
            cand_rows,
            it_k[u],
            it_p1[u],
            it_p2[u],
            it_rs[u],
            it_cand[u],
            it_k[v],
            it_p1[v],
            it_p2[v],
            it_rs[v],
            it_cand[v],
            reverse,
        )
        < 0
    )


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _ctz64(mask):
    """Index of the least-significant set bit of a nonzero ``uint64``."""
    m = mask
    c = np.int64(0)
    if (m & np.uint64(0xFFFFFFFF)) == 0:
        m >>= np.uint64(32)
        c += 32
    if (m & np.uint64(0xFFFF)) == 0:
        m >>= np.uint64(16)
        c += 16
    if (m & np.uint64(0xFF)) == 0:
        m >>= np.uint64(8)
        c += 8
    if (m & np.uint64(0xF)) == 0:
        m >>= np.uint64(4)
        c += 4
    if (m & np.uint64(0x3)) == 0:
        m >>= np.uint64(2)
        c += 2
    if (m & np.uint64(0x1)) == 0:
        c += 1
    return c


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _pair_idx(u, v, founders):
    """Upper-triangle index in ``[0, K(K-1)/2)`` for ``0 <= u < v < K``."""
    return u * (2 * founders - u - 1) // 2 + (v - u - 1)


@kernel(overloads=(), cache=True, nogil=True)
def _diff_tree_build(X):
    """Build packed 64-bit OR-segment tree recording ``X[u, x] != X[v, x]`` for all ``u < v`` (L-14)."""
    founders, blocks = X.shape
    n_pairs = founders * (founders - 1) // 2
    words = (blocks + 63) // 64
    tree_p = np.int64(1)
    while tree_p < words:
        tree_p <<= 1
    tree = np.zeros((n_pairs, 2 * tree_p), np.uint64)
    for u in range(founders):
        for v in range(u + 1, founders):
            pi = _pair_idx(u, v, founders)
            for w in range(words):
                x0 = w << 6
                x1 = x0 + 64 if x0 + 64 < blocks else blocks
                bits = np.uint64(0)
                for t in range(x1 - x0):
                    if X[u, x0 + t] != X[v, x0 + t]:
                        bits |= np.uint64(1) << np.uint64(t)
                tree[pi, tree_p + w] = bits
            for node in range(tree_p - 1, 0, -1):
                tree[pi, node] = tree[pi, node << 1] | tree[pi, (node << 1) | 1]
    return tree_p, tree


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _diff_tree_set(tree, tree_p, pi, x, diff):
    """Update bit ``x`` of pair ``pi`` in the OR-segment tree."""
    node = tree_p + (x >> 6)
    bmask = np.uint64(1) << np.uint64(x & 63)
    old = tree[pi, node]
    nv = (old | bmask) if diff else (old & ~bmask)
    if nv == old:
        return
    tree[pi, node] = nv
    while node > 1:
        node >>= 1
        pv = tree[pi, node << 1] | tree[pi, (node << 1) | 1]
        if tree[pi, node] == pv:
            break
        tree[pi, node] = pv


@kernel(overloads=(), cache=True, nogil=True)
def _diff_tree_update_row(tree, tree_p, X, row, x):
    """Refresh all pairs involving physical ``row`` at block ``x``."""
    founders = X.shape[0]
    rv = X[row, x]
    for other in range(row):
        _diff_tree_set(tree, tree_p, _pair_idx(other, row, founders), x, X[other, x] != rv)
    for other in range(row + 1, founders):
        _diff_tree_set(tree, tree_p, _pair_idx(row, other, founders), x, rv != X[other, x])


@kernel(overloads=(), cache=True, nogil=True)
def _diff_tree_update_col(tree, tree_p, X, x):
    """Refresh all ``K(K-1)/2`` pairs at block ``x`` after materializing a suffix permutation."""
    founders = X.shape[0]
    for u in range(founders):
        uv = X[u, x]
        for v in range(u + 1, founders):
            _diff_tree_set(tree, tree_p, _pair_idx(u, v, founders), x, uv != X[v, x])


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _first_diff(X, u, v, start_x, limit, tree_ready, tree_p, tree):
    """Smallest ``x`` in ``[start_x, limit)`` where ``X[u, x] != X[v, x]``, else ``limit``."""
    if u == v or start_x >= limit:
        return limit
    if not tree_ready:
        for x in range(start_x, limit):
            if X[u, x] != X[v, x]:
                return x
        return limit
    if u > v:
        u, v = v, u
    pi = _pair_idx(u, v, X.shape[0])
    w = start_x >> 6
    bit = start_x & 63
    node = tree_p + w
    mask = tree[pi, node] & (np.uint64(0xFFFFFFFFFFFFFFFF) << np.uint64(bit))
    if mask != 0:
        pos = (w << 6) + _ctz64(mask)
        return pos if pos < limit else limit
    while node > 1:
        if (node & 1) == 0:
            sib = node + 1
            if tree[pi, sib] != 0:
                cur = sib
                while cur < tree_p:
                    left = cur << 1
                    cur = left if tree[pi, left] != 0 else left + 1
                pos = ((cur - tree_p) << 6) + _ctz64(tree[pi, cur])
                return pos if pos < limit else limit
        node >>= 1
    return limit


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _virtual_cmp_impl(X, p, f1, f2, g1, g2, suf_perm, suf_active, tree_ready, tree_p, tree):
    """Lexicographic comparison of logical ``(X[f1, :p], X[f2, p:])`` vs ``(X[g1, :p], X[g2, p:])``."""
    if f1 != g1 and p > 0:
        d = _first_diff(X, f1, g1, np.int64(0), p, tree_ready, tree_p, tree)
        if d < p:
            return np.int64(-1) if X[f1, d] < X[g1, d] else np.int64(1)
    blocks = X.shape[1]
    if f2 != g2 and p < blocks:
        pf2 = suf_perm[f2] if suf_active else f2
        pg2 = suf_perm[g2] if suf_active else g2
        d = _first_diff(X, pf2, pg2, p, blocks, tree_ready, tree_p, tree)
        if d < blocks:
            return np.int64(-1) if X[pf2, d] < X[pg2, d] else np.int64(1)
    return np.int64(0)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _exchange_cmp_impl(X, p, a1, b1, a2, b2, reverse, suf_perm, suf_active, tree_ready, tree_p, tree):
    """Exact match to ``orders._exchange_cmp`` using lazy suffix ``suf_perm`` and ``O(log B)`` diff tree."""
    if _virtual_cmp_impl(X, p, a1, b1, b1, a1, suf_perm, suf_active, tree_ready, tree_p, tree) <= 0:
        l1a, l1b, h1a, h1b = a1, b1, b1, a1
    else:
        l1a, l1b, h1a, h1b = b1, a1, a1, b1
    if _virtual_cmp_impl(X, p, a2, b2, b2, a2, suf_perm, suf_active, tree_ready, tree_p, tree) <= 0:
        l2a, l2b, h2a, h2b = a2, b2, b2, a2
    else:
        l2a, l2b, h2a, h2b = b2, a2, a2, b2
    c = _virtual_cmp_impl(X, p, l1a, l1b, l2a, l2b, suf_perm, suf_active, tree_ready, tree_p, tree)
    if c == 0:
        c = _virtual_cmp_impl(X, p, h1a, h1b, h2a, h2b, suf_perm, suf_active, tree_ready, tree_p, tree)
    return -c if reverse else c


@kernel(overloads=(), cache=True, nogil=True)
def _exchange_winner_impl(gains, pa, pb, X, p, q, floor, reverse, suf_perm, suf_active, tree_ready, tree_p, tree):
    """Exact match to ``orders._exchange_winner`` using ``_exchange_cmp_impl`` (L-11/L-14)."""
    n = len(gains)
    eligible = np.empty(n, np.int64)
    m = 0
    for i in range(n):
        if gains[i] > floor:
            eligible[m] = i
            m += 1
    if m == 0:
        return np.int64(-1), np.int64(0), False
    values = np.empty(m)
    for t in range(m):
        values[t] = -gains[eligible[t]]
    order = eligible[np.argsort(values, kind="mergesort")]
    best = gains[order[0]]
    size = np.int64(1)
    previous = best
    while size < m:
        value = gains[order[size]]
        if not (previous - value <= q):
            break
        previous = value
        size += 1
    wide = (best - previous) > WIDE_QUANTA * q
    winner = order[0]
    for t in range(1, size):
        i = order[t]
        if wide and gains[i] != gains[winner]:
            if gains[i] > gains[winner]:
                winner = i
            continue
        if (
            _exchange_cmp_impl(
                X, p, pa[i], pb[i], pa[winner], pb[winner], reverse, suf_perm, suf_active, tree_ready, tree_p, tree
            )
            < 0
        ):
            winner = i
    return winner, size, wide


@kernel(overloads=(), cache=True, nogil=True)
def _move_cmp_impl(
    X,
    cand_rows,
    k1,
    a1,
    c1,
    r1,
    i1,
    k2,
    a2,
    c2,
    r2,
    i2,
    reverse,
    mat,
    suf_perm,
    suf_active,
    tree_ready,
    tree_p,
    tree,
):
    """Exact match to ``orders._move_cmp`` bounded to ``[min(a1, a2), max(c1, c2))`` when ``k1 == k2``
    and backed by ``_first_diff`` outside the edit union (L-11/L-14)."""
    blocks = X.shape[1]
    e0 = a1 if a1 < a2 else a2
    e1 = c1 if c1 > c2 else c2
    if e0 < 0:
        e0 = np.int64(0)
    elif e0 > blocks:
        e0 = blocks
    if e1 < e0:
        e1 = e0
    elif e1 > blocks:
        e1 = blocks
    pk1 = suf_perm[k1] if suf_active else k1
    pk2 = suf_perm[k2] if suf_active else k2
    c = np.int64(0)
    if k1 != k2:
        lim0 = e0 if e0 < mat else mat
        if lim0 > 0:
            d = _first_diff(X, k1, k2, np.int64(0), lim0, tree_ready, tree_p, tree)
            if d < lim0:
                c = np.int64(-1) if X[k1, d] < X[k2, d] else np.int64(1)
        if c == 0 and e0 > mat:
            d = _first_diff(X, pk1, pk2, mat, e0, tree_ready, tree_p, tree)
            if d < e0:
                c = np.int64(-1) if X[pk1, d] < X[pk2, d] else np.int64(1)
    if c == 0:
        for x in range(e0, e1):
            if a1 <= x < c1:
                u = cand_rows[r1 + x - a1]
            else:
                u = X[pk1 if x >= mat else k1, x]
            if a2 <= x < c2:
                v = cand_rows[r2 + x - a2]
            else:
                v = X[pk2 if x >= mat else k2, x]
            if u != v:
                c = np.int64(-1) if u < v else np.int64(1)
                break
    if c == 0 and k1 != k2:
        lim1 = blocks if blocks < mat else mat
        if e1 < lim1:
            d = _first_diff(X, k1, k2, e1, lim1, tree_ready, tree_p, tree)
            if d < lim1:
                c = np.int64(-1) if X[k1, d] < X[k2, d] else np.int64(1)
        if c == 0:
            st1 = e1 if e1 > mat else mat
            if st1 < blocks:
                d = _first_diff(X, pk1, pk2, st1, blocks, tree_ready, tree_p, tree)
                if d < blocks:
                    c = np.int64(-1) if X[pk1, d] < X[pk2, d] else np.int64(1)
    if c == 0 and k1 != k2:
        c = np.int64(-1) if k1 < k2 else np.int64(1)
    if c == 0 and i1 != i2:
        c = np.int64(-1) if i1 < i2 else np.int64(1)
    return -c if reverse else c


@kernel(overloads=(), cache=True, nogil=True)
def _mergesort_moves_range(
    order,
    start,
    end,
    tmp,
    X,
    cand_rows,
    it_k,
    it_p1,
    it_p2,
    it_rs,
    it_cand,
    reverse,
    mat,
    suf_perm,
    suf_active,
    tree_ready,
    tree_p,
    tree,
):
    """Stable iterative bottom-up mergesort of ``order[start:end]`` by ``_move_cmp_impl``."""
    n = end - start
    if n <= 1:
        return
    width = 1
    while width < n:
        lo = start
        while lo < end:
            mid = lo + width
            if mid > end:
                mid = end
            hi = mid + width
            if hi > end:
                hi = end
            i = lo
            j = mid
            t = lo
            while i < mid and j < hi:
                oj = order[j]
                oi = order[i]
                if (
                    _move_cmp_impl(
                        X,
                        cand_rows,
                        it_k[oj],
                        it_p1[oj],
                        it_p2[oj],
                        it_rs[oj],
                        it_cand[oj],
                        it_k[oi],
                        it_p1[oi],
                        it_p2[oi],
                        it_rs[oi],
                        it_cand[oi],
                        reverse,
                        mat,
                        suf_perm,
                        suf_active,
                        tree_ready,
                        tree_p,
                        tree,
                    )
                    < 0
                ):
                    tmp[t] = oj
                    j += 1
                else:
                    tmp[t] = oi
                    i += 1
                t += 1
            while i < mid:
                tmp[t] = order[i]
                i += 1
                t += 1
            while j < hi:
                tmp[t] = order[j]
                j += 1
                t += 1
            for r in range(lo, hi):
                order[r] = tmp[r]
            lo = hi
        width *= 2


@kernel(overloads=(), cache=True, nogil=True)
def _rank_moves_impl(
    order,
    n_ranked,
    gain,
    X,
    cand_rows,
    it_k,
    it_p1,
    it_p2,
    it_rs,
    it_cand,
    q,
    class_size,
    acc,
    reverse,
    mat,
    suf_perm,
    suf_active,
    tree_ready,
    tree_p,
    tree,
    allow_build_tree,
):
    """Internal ``O(n log n)`` _rank_moves returning ``(tree_ready, tree_p, tree)`` (L-11/L-14)."""
    if n_ranked <= 0:
        return tree_ready, tree_p, tree
    if n_ranked == 1:
        class_size[0] = 1
        return tree_ready, tree_p, tree
    vals = np.empty(n_ranked)
    for t in range(n_ranked):
        vals[t] = -gain[order[t]]
    perm = np.argsort(vals, kind="mergesort")
    tmp = np.empty(n_ranked, np.int64)
    for t in range(n_ranked):
        tmp[t] = order[perm[t]]
    for t in range(n_ranked):
        order[t] = tmp[t]
    founders, blocks = X.shape
    start = 0
    while start < n_ranked:
        end = start + 1
        while end < n_ranked and gain[order[end - 1]] - gain[order[end]] <= q:
            end += 1
        if end - start > 1:
            if not tree_ready and allow_build_tree and blocks > 64 and founders >= 2:
                k0 = it_k[order[start]]
                for r in range(start + 1, end):
                    if it_k[order[r]] != k0:
                        tree_p, tree = _diff_tree_build(X)
                        tree_ready = True
                        break
            if gain[order[start]] - gain[order[end - 1]] > WIDE_QUANTA * q:
                acc[_A_TIE_WIDE] += 1
                rs = start
                while rs < end:
                    re = rs + 1
                    gv = gain[order[rs]]
                    while re < end and gain[order[re]] == gv:
                        re += 1
                    if re - rs > 1:
                        _mergesort_moves_range(
                            order,
                            rs,
                            re,
                            tmp,
                            X,
                            cand_rows,
                            it_k,
                            it_p1,
                            it_p2,
                            it_rs,
                            it_cand,
                            reverse,
                            mat,
                            suf_perm,
                            suf_active,
                            tree_ready,
                            tree_p,
                            tree,
                        )
                    rs = re
            else:
                _mergesort_moves_range(
                    order,
                    start,
                    end,
                    tmp,
                    X,
                    cand_rows,
                    it_k,
                    it_p1,
                    it_p2,
                    it_rs,
                    it_cand,
                    reverse,
                    mat,
                    suf_perm,
                    suf_active,
                    tree_ready,
                    tree_p,
                    tree,
                )
        for r in range(start, end):
            class_size[r] = end - start
        start = end
    return tree_ready, tree_p, tree


@kernel(overloads=overloads_for(__name__, "_rank_moves"), cache=True, nogil=True)
def _rank_moves(order, n_ranked, gain, X, cand_rows, it_k, it_p1, it_p2, it_rs, it_cand, q, class_size, acc, reverse):
    """Sorts order[:n_ranked] (moves above TOL) into decision order: tie classes of the exact gains (descending,
    quantum q; a class wider than WIDE_QUANTA x q keeps value order), content order inside a class. class_size[r]
    receives the size of the class of position r."""
    f_ident = np.arange(X.shape[0], dtype=np.int64)
    _rank_moves_impl(
        order,
        n_ranked,
        gain,
        X,
        cand_rows,
        it_k,
        it_p1,
        it_p2,
        it_rs,
        it_cand,
        q,
        class_size,
        acc,
        reverse,
        np.int64(X.shape[1]),
        f_ident,
        np.bool_(False),
        np.bool_(False),
        np.int64(0),
        np.zeros((1, 1), np.uint64),
        n_ranked >= X.shape[0],
    )


# ------------------------------------------------------------------ the pass
@kernel(overloads=overloads_for(__name__, "_pass_chunk_impl"), cache=True, nogil=True)
def _pass_chunk_impl(
    haps,
    X,
    leaves,
    win,
    offsets,
    j0,
    j1,
    frontier0,
    f0,
    fcnt0,
    local,
    local_cnt,
    stored,
    stored_cnt,
    stored_scale,
    gperm0,
    lab,
    cand_start,
    cand_kind,
    cand_end,
    cand_k0,
    cand_row_start,
    cand_rows,
    pa,
    pb,
    guarded,
    exchanges_parallel,
    acc,
    ahead0,
    chain0,
    old_chain0,
    chain_clean,
    start_fwd,
    start_fcnt,
    pristine0,
    tie_q,
    reverse,
    optimistic,
    reuse,
    suf_perm,
    tree_ready0,
    tree_p0,
    diff_tree0,
):
    """Internal pass_chunk carrying lazy suffix permutation ``suf_perm`` (L-11), previous-chain
    cache ``old_chain0`` (L-13), and packed XOR diff-tree ``diff_tree0`` (L-14) across chunks."""
    founders, blocks = X.shape
    states = stored[0].shape[2]
    first, second = unordered_pairs(founders)
    total_sites = offsets[blocks]
    gperm = gperm0.copy()
    permuted = False
    for q in range(states):
        if gperm[q] != q:
            permuted = True
    state_perm, state_perm_inv, suf_active = _state_perms_from_founders(suf_perm, first, second, founders)
    tmp_x = np.empty(founders, np.int64)
    tmp_h = np.empty((founders, 64), np.int16)
    junction_gain = np.full(j1 - j0, -np.inf)
    junction_pair = np.zeros((j1 - j0, 2), np.int64)
    frontier = frontier0
    chain = chain0
    old_chain = old_chain0
    ahead = ahead0
    pristine = pristine0
    f = f0
    fcnt = fcnt0
    tree_ready = tree_ready0
    tree_p = np.int64(tree_p0)
    diff_tree = diff_tree0
    accepted_any = False
    for p in range(j0, j1):
        if old_chain.ok and (p >= old_chain.end or (chain.ok and chain.end == frontier and p >= chain.start)):
            old_chain = Chain(
                False, np.int64(0), np.int64(0), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1))
            )
        # L-06: clamp pre-warm reach to <= half the streaming window capacity (or the single block
        # when larger) so cover() advances in half-window steps instead of refilling every junction.
        p_lo = offsets[p]
        p_hi = offsets[min(blocks, p + JUNCTION_REACH)]
        win_cap = capacity(win)
        half_cap = offsets[p + 1] - p_lo
        if (win_cap >> 1) > half_cap:
            half_cap = win_cap >> 1
        if half_cap > win_cap:
            half_cap = win_cap
        if p_hi - p_lo > half_cap:
            p_hi = p_lo + half_cap
        cover(win, p_lo, p_hi, 0, stored[0].shape[1], False)
        if guarded and p % JUNCTION_BATCH == 0:
            local[p // JUNCTION_BATCH] = f
            local_cnt[p // JUNCTION_BATCH] = fcnt
        accepted_here = False
        if p >= 1:
            first_look = True
            n_exchanged = 0
            while True:
                g, _, chain, old_chain = _g_at_impl(
                    chain,
                    old_chain,
                    chain_clean,
                    p,
                    p,
                    frontier,
                    haps,
                    win,
                    offsets,
                    stored,
                    stored_cnt,
                    gperm,
                    permuted,
                    guarded,
                    acc,
                    suf_active,
                    state_perm,
                    state_perm_inv,
                )
                gains = exchange_gains(f, np.ascontiguousarray(g), exchanges_parallel)
                max_gain = -np.inf
                second_gain = -np.inf
                argmax_idx = 0
                for pi in range(len(gains)):
                    gv = gains[pi]
                    if gv > max_gain:
                        second_gain = max_gain
                        max_gain = gv
                        argmax_idx = pi
                    elif gv > second_gain:
                        second_gain = gv
                unique_top = max_gain > -np.inf and (second_gain == -np.inf or max_gain - second_gain > tie_q)
                if not unique_top and not tree_ready and blocks > 64 and founders >= 2:
                    tree_p, diff_tree = _diff_tree_build(X)
                    tree_ready = True
                if first_look:
                    # the junction's best gain (value) and its exchange by the tie rule (all pairs)
                    if unique_top:
                        top = argmax_idx
                    else:
                        top, top_size, top_wide = _exchange_winner_impl(
                            gains,
                            pa,
                            pb,
                            X,
                            p,
                            tie_q,
                            -np.inf,
                            reverse,
                            suf_perm,
                            suf_active,
                            tree_ready,
                            tree_p,
                            diff_tree,
                        )
                        if top < 0:
                            top = 0
                    junction_gain[p - j0] = max_gain
                    junction_pair[p - j0, 0] = pa[top]
                    junction_pair[p - j0, 1] = pb[top]
                    first_look = False
                if not (max_gain > TOL):
                    break
                if unique_top:
                    best, tied, wide = argmax_idx, 1, False
                else:
                    best, tied, wide = _exchange_winner_impl(
                        gains,
                        pa,
                        pb,
                        X,
                        p,
                        tie_q,
                        TOL,
                        reverse,
                        suf_perm,
                        suf_active,
                        tree_ready,
                        tree_p,
                        diff_tree,
                    )
                    if best < 0:
                        break
                if n_exchanged == EXCHANGE_ROUNDS:
                    # a positive exchange remains; the next pass looks again (O(K^3) per junction)
                    acc[_A_EXCHANGE_CAP] += 1
                    break
                n_exchanged += 1
                if tied > 1:
                    acc[_A_EXCHANGE_TIE] += 1
                if wide:
                    acc[_A_TIE_WIDE] += 1
                a, b = pa[best], pb[best]
                # L-11: defer suffix swap of X[:, p:] and haps[:, offsets[p]:] in suf_perm;
                # each block is materialized once right before p advances to p + 1.
                ts = suf_perm[a]
                suf_perm[a] = suf_perm[b]
                suf_perm[b] = ts
                perm = transposition(founders, a, b)
                gperm = gperm[perm]
                permuted = True
                state_perm = state_perm[perm]
                for q in range(states):
                    state_perm_inv[state_perm[q]] = q
                suf_active = False
                for m in range(founders):
                    if suf_perm[m] != m:
                        suf_active = True
                        break
                for m in range(founders):
                    if lab[m] == a:
                        lab[m] = b
                    elif lab[m] == b:
                        lab[m] = a
                chain = _relabel_chain(chain, p, perm, guarded)
                if old_chain.ok:
                    old_chain = Chain(
                        False, np.int64(0), np.int64(0), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1))
                    )
                ahead = _truncate_ahead(ahead, p)
                acc[_A_EXCHANGE] += 1
                acc[_A_EXCHANGE_GAIN] += gains[best]
                accepted_here = True
                log = reuse[6]
                logged = log[0, 0]
                if logged + 1 < log.shape[0]:
                    log[logged + 1, 0] = p
                    log[logged + 1, 1] = a
                    log[logged + 1, 2] = b
                    log[0, 0] = logged + 1
        c0, c1 = cand_start[p], cand_start[p + 1]
        if c1 > c0:
            n_here = c1 - c0
            accepted = np.zeros(n_here, np.bool_)
            evaluated = np.zeros(n_here, np.bool_)
            # rank of each candidate in the last full ranking (gain > TOL), -1 otherwise or once tried
            stale_rank = np.full(n_here, -1, np.int64)
            # L-05: per-junction memo of guard-rejected _uncredited_switches results; invalidated on
            # any overlapping edit and verified via 128-bit flank digests on disjoint edits.
            gm_cap = n_here if guarded else 1
            gm_valid = np.zeros(gm_cap, np.bool_)
            gm_dirty_f = np.zeros(gm_cap, np.bool_)
            gm_dirty_g = np.zeros(gm_cap, np.bool_)
            gm_k = np.empty(gm_cap, np.int64)
            gm_p1 = np.empty(gm_cap, np.int64)
            gm_p2 = np.empty(gm_cap, np.int64)
            gm_rs = np.empty(gm_cap, np.int64)
            gm_lo_blk = np.empty(gm_cap, np.int64)
            gm_hi_blk = np.empty(gm_cap, np.int64)
            gm_site_lo = np.empty(gm_cap, np.int64)
            gm_site_hi = np.empty(gm_cap, np.int64)
            gm_shared = np.empty(gm_cap)
            gm_f_d1 = np.empty(gm_cap, np.uint64)
            gm_f_d2 = np.empty(gm_cap, np.uint64)
            gm_g_d1 = np.empty(gm_cap, np.uint64)
            gm_g_d2 = np.empty(gm_cap, np.uint64)
            gm_gs_d1 = np.empty(gm_cap, np.uint64)
            gm_gs_d2 = np.empty(gm_cap, np.uint64)
            gm_count = 0
            rounds = 0
            while True:
                it_cand = np.empty(n_here, np.int64)
                it_kind = np.empty(n_here, np.int64)
                it_k = np.empty(n_here, np.int64)
                it_p1 = np.empty(n_here, np.int64)
                it_p2 = np.empty(n_here, np.int64)
                it_rs = np.empty(n_here, np.int64)
                n_act = _active_items_perm(
                    p,
                    X,
                    lab,
                    cand_start,
                    cand_kind,
                    cand_end,
                    cand_k0,
                    cand_row_start,
                    cand_rows,
                    accepted,
                    it_cand,
                    it_kind,
                    it_k,
                    it_p1,
                    it_p2,
                    it_rs,
                    suf_perm,
                    suf_active,
                )
                if n_act == 0:
                    break
                stale = rounds >= CONTENT_FULL_ROUNDS
                if stale:
                    # the untried item ranked first by the last full ranking, rescored alone
                    pick = -1
                    for i in range(n_act):
                        rk = stale_rank[it_cand[i] - c0]
                        if rk >= 0 and (pick < 0 or rk < stale_rank[it_cand[pick] - c0]):
                            pick = i
                    if pick < 0:
                        break
                    if rounds == CONTENT_FULL_ROUNDS:
                        acc[_A_ROUND_CAP] += 1
                    stale_rank[it_cand[pick] - c0] = -1
                    it_cand[0] = it_cand[pick]
                    it_kind[0] = it_kind[pick]
                    it_k[0] = it_k[pick]
                    it_p1[0] = it_p1[pick]
                    it_p2[0] = it_p2[pick]
                    it_rs[0] = it_rs[pick]
                    n_act = 1
                    acc[_A_STALE] += 1
                else:
                    acc[_A_ROUNDS] += 1
                rounds += 1
                act_gain, act_switch, act_gains_s, act_switches_s, chain, old_chain, ahead = _score_items_impl(
                    n_act,
                    it_kind,
                    it_k,
                    it_p1,
                    it_p2,
                    it_rs,
                    cand_rows,
                    p,
                    frontier,
                    haps,
                    leaves,
                    win,
                    offsets,
                    stored,
                    stored_cnt,
                    stored_scale,
                    gperm,
                    permuted,
                    guarded,
                    f,
                    fcnt,
                    chain,
                    old_chain,
                    chain_clean,
                    ahead,
                    acc,
                    np.int64(-1),
                    X,
                    reuse,
                    suf_perm,
                    suf_active,
                    state_perm,
                    state_perm_inv,
                )
                if optimistic:
                    for i in range(n_act):
                        if it_kind[i] == MOVE_COARSE and act_gain[i] > TOL:
                            if suf_active:
                                _flush_suffix_perm(X, haps, offsets, p, blocks, suf_perm, tmp_x, tmp_h)
                                tree_ready = False
                            acc[_A_LEX_ABORT] = 1.0
                            return (
                                junction_gain,
                                junction_pair,
                                gperm,
                                np.ascontiguousarray(f),
                                np.ascontiguousarray(fcnt),
                                frontier,
                                accepted_any,
                                ahead,
                                chain,
                                old_chain,
                                tree_ready,
                                tree_p,
                                diff_tree,
                            )
                # the best guard-passing candidate: tie classes of the gains, content order inside
                order = np.empty(n_act, np.int64)
                n_ranked = 0
                for i in range(n_act):
                    acc[_A_EVALUATED] += 1
                    evaluated[it_cand[i] - c0] = True
                    if act_gain[i] > TOL:
                        order[n_ranked] = i
                        n_ranked += 1
                class_size = np.ones(max(n_ranked, 1), np.int64)
                tree_ready, tree_p, diff_tree = _rank_moves_impl(
                    order,
                    n_ranked,
                    act_gain,
                    X,
                    cand_rows,
                    it_k,
                    it_p1,
                    it_p2,
                    it_rs,
                    it_cand,
                    tie_q,
                    class_size,
                    acc,
                    reverse,
                    p,
                    suf_perm,
                    suf_active,
                    tree_ready,
                    tree_p,
                    diff_tree,
                    np.bool_(True),
                )
                if not stale:
                    stale_rank[:] = -1
                    for r in range(n_ranked):
                        stale_rank[it_cand[order[r]] - c0] = r
                chosen = -1
                chosen_rank = -1
                for r in range(n_ranked):
                    i = order[r]
                    gain = act_gain[i]
                    if guarded and it_kind[i] == MOVE_COARSE:
                        # Lazy lexicographic rescoring of the coarse item the loop reaches (_score_items).
                        lex_gain, lex_switch, lex_gains_s, lex_switches_s, chain, old_chain, ahead = _score_items_impl(
                            n_act,
                            it_kind,
                            it_k,
                            it_p1,
                            it_p2,
                            it_rs,
                            cand_rows,
                            p,
                            frontier,
                            haps,
                            leaves,
                            win,
                            offsets,
                            stored,
                            stored_cnt,
                            stored_scale,
                            gperm,
                            permuted,
                            guarded,
                            f,
                            fcnt,
                            chain,
                            old_chain,
                            chain_clean,
                            ahead,
                            acc,
                            i,
                            X,
                            reuse,
                            suf_perm,
                            suf_active,
                            state_perm,
                            state_perm_inv,
                        )
                        if abs(lex_gain[i] - gain) > 1e-9 * max(1.0, abs(gain)):
                            if suf_active:
                                _flush_suffix_perm(X, haps, offsets, p, blocks, suf_perm, tmp_x, tmp_h)
                            raise InvariantError("founder refinement: lexicographic and plain gains differ")
                        act_switch[i] = lex_switch[i]
                        act_gains_s[i] = lex_gains_s[i]
                        act_switches_s[i] = lex_switches_s[i]
                    if guarded and it_kind[i] == MOVE_COARSE and (gain + act_switch[i] < -GUARD_TOLERANCE):
                        # the move lowers the genotype fit E = F + switch cost
                        acc[_A_GUARD_TESTS] += 1
                        ci_k = it_k[i]
                        ci_p1 = it_p1[i]
                        ci_p2 = it_p2[i]
                        ci_rs = it_rs[i]
                        ci_len = ci_p2 - ci_p1
                        hit_m = -1
                        for m in range(gm_count):
                            if not gm_valid[m] or gm_k[m] != ci_k or gm_p1[m] != ci_p1 or gm_p2[m] != ci_p2:
                                continue
                            same_rows = True
                            mrs = gm_rs[m]
                            for t in range(ci_len):
                                if cand_rows[mrs + t] != cand_rows[ci_rs + t]:
                                    same_rows = False
                                    break
                            if not same_rows:
                                continue
                            if gm_dirty_f[m] or gm_dirty_g[m]:
                                d1, d2 = _digest_1d_pair(act_gains_s[i], act_switches_s[i])
                                if d1 != gm_gs_d1[m] or d2 != gm_gs_d2[m]:
                                    gm_valid[m] = False
                                    continue
                                if gm_dirty_f[m]:
                                    lb = gm_lo_blk[m]
                                    if not (ahead.ok and ahead.start <= lb <= ahead.valid):
                                        gm_valid[m] = False
                                        continue
                                    fd1, fd2 = _digest_2d_pair(
                                        ahead.values[lb - ahead.start], ahead.counts[lb - ahead.start]
                                    )
                                    if fd1 != gm_f_d1[m] or fd2 != gm_f_d2[m]:
                                        gm_valid[m] = False
                                        continue
                                    gm_dirty_f[m] = False
                                if gm_dirty_g[m]:
                                    hb = gm_hi_blk[m]
                                    if hb < frontier:
                                        if not (chain.ok and chain.start <= hb <= chain.end):
                                            gm_valid[m] = False
                                            continue
                                        gd1, gd2 = _digest_2d_pair(
                                            chain.values[hb - chain.start], chain.counts[hb - chain.start]
                                        )
                                        if gd1 != gm_g_d1[m] or gd2 != gm_g_d2[m]:
                                            gm_valid[m] = False
                                            continue
                                    gm_dirty_g[m] = False
                            hit_m = m
                            break
                        if hit_m >= 0:
                            shared = gm_shared[hit_m]
                        else:
                            shared, chain, old_chain, ahead, lo_blk, hi_blk, site_lo, site_hi = _uncredited_switches_impl(
                                haps,
                                leaves,
                                win,
                                offsets,
                                p,
                                ci_k,
                                ci_p1,
                                ci_p2,
                                cand_rows,
                                ci_rs,
                                act_gains_s[i],
                                act_switches_s[i],
                                frontier,
                                local,
                                local_cnt,
                                stored,
                                stored_cnt,
                                gperm,
                                permuted,
                                f,
                                fcnt,
                                first,
                                second,
                                chain,
                                old_chain,
                                chain_clean,
                                ahead,
                                acc,
                                reverse,
                                suf_perm,
                                suf_active,
                                state_perm,
                                state_perm_inv,
                            )
                        if not gain - shared > TOL:
                            if hit_m < 0 and lo_blk >= 0:
                                ms = -1
                                for m in range(gm_count):
                                    if not gm_valid[m]:
                                        ms = m
                                        break
                                if ms < 0 and gm_count < gm_cap:
                                    ms = gm_count
                                    gm_count += 1
                                if ms >= 0:
                                    fd1 = np.uint64(0)
                                    fd2 = np.uint64(0)
                                    gd1 = np.uint64(0)
                                    gd2 = np.uint64(0)
                                    gs1 = np.uint64(0)
                                    gs2 = np.uint64(0)
                                    can_left = lo_blk > p and site_lo > offsets[p]
                                    if can_left:
                                        if ahead.ok and ahead.start <= lo_blk <= ahead.valid:
                                            fd1, fd2 = _digest_2d_pair(
                                                ahead.values[lo_blk - ahead.start], ahead.counts[lo_blk - ahead.start]
                                            )
                                        else:
                                            site_lo = offsets[p]
                                            can_left = False
                                    can_right = hi_blk < blocks and site_hi < total_sites
                                    if can_right:
                                        if hi_blk < frontier:
                                            if chain.ok and chain.start <= hi_blk <= chain.end:
                                                gd1, gd2 = _digest_2d_pair(
                                                    chain.values[hi_blk - chain.start],
                                                    chain.counts[hi_blk - chain.start],
                                                )
                                            else:
                                                site_hi = total_sites
                                                can_right = False
                                        else:
                                            g_chk, gc_chk = read_checkpoint(stored, hi_blk)
                                            if permuted:
                                                g_chk = _permute_2d(g_chk, gperm)
                                                gc_chk = _permute_2d(gc_chk, gperm)
                                            gd1, gd2 = _digest_2d_pair(g_chk, gc_chk)
                                    if can_left or can_right:
                                        gs1, gs2 = _digest_1d_pair(act_gains_s[i], act_switches_s[i])
                                    gm_valid[ms] = True
                                    gm_dirty_f[ms] = False
                                    gm_dirty_g[ms] = False
                                    gm_k[ms] = ci_k
                                    gm_p1[ms] = ci_p1
                                    gm_p2[ms] = ci_p2
                                    gm_rs[ms] = ci_rs
                                    gm_lo_blk[ms] = lo_blk
                                    gm_hi_blk[ms] = hi_blk
                                    gm_site_lo[ms] = site_lo
                                    gm_site_hi[ms] = site_hi
                                    gm_shared[ms] = shared
                                    gm_f_d1[ms] = fd1
                                    gm_f_d2[ms] = fd2
                                    gm_g_d1[ms] = gd1
                                    gm_g_d2[ms] = gd2
                                    gm_gs_d1[ms] = gs1
                                    gm_gs_d2[ms] = gs2
                            acc[_A_GUARD_SWITCHES] += shared
                            acc[_A_GUARD_REJECTED] += 1
                            continue
                        acc[_A_GUARD_RELAXED] += 1
                    chosen = i
                    chosen_rank = r
                    break
                if chosen < 0:
                    if stale:
                        continue
                    break
                if class_size[chosen_rank] > 1:
                    acc[_A_CONTENT_TIE] += 1
                i = chosen
                gain = act_gain[i]
                accepted[it_cand[i] - c0] = True
                k, p1, p2 = it_k[i], it_p1[i], it_p2[i]
                if not old_chain.ok and chain.ok:
                    old_chain = chain
                    for x in range(chain.start, chain.end):
                        chain_clean[x] = True
                pk = suf_perm[k] if suf_active else k
                for x in range(p1, p2):
                    nv = cand_rows[it_rs[i] + x - p1]
                    if X[pk, x] != nv:
                        X[pk, x] = nv
                        _set_rows(haps, leaves, offsets, pk, x, cand_rows, it_rs[i] + x - p1, it_rs[i] + x - p1 + 1)
                        chain_clean[x] = False
                        if tree_ready:
                            _diff_tree_update_row(diff_tree, tree_p, X, pk, x)
                if p2 <= frontier:
                    chain = _chain_from(chain, p2, guarded)
                else:
                    frontier = p2
                    chain = Chain(False, chain.start, chain.end, chain.values, chain.counts, chain.scales)
                ahead = _truncate_ahead(ahead, p1)
                if guarded and gm_count > 0:
                    e_lo = offsets[p1]
                    e_hi = offsets[p2]
                    for m in range(gm_count):
                        if not gm_valid[m]:
                            continue
                        if (e_lo < gm_site_hi[m] and e_hi > gm_site_lo[m]) or (p1 < gm_hi_blk[m] and p2 > gm_lo_blk[m]):
                            gm_valid[m] = False
                        elif (
                            p2 <= gm_lo_blk[m]
                            and e_hi <= gm_site_lo[m]
                            and gm_lo_blk[m] > p
                            and gm_site_lo[m] > offsets[p]
                        ):
                            gm_dirty_f[m] = True
                        elif (
                            p1 >= gm_hi_blk[m]
                            and e_lo >= gm_site_hi[m]
                            and gm_hi_blk[m] < blocks
                            and gm_site_hi[m] < total_sites
                        ):
                            gm_dirty_g[m] = True
                        else:
                            gm_valid[m] = False
                if it_kind[i] == MOVE_COARSE:
                    acc[_A_COARSE] += 1
                    acc[_A_COARSE_GAIN] += gain
                else:
                    acc[_A_FINE] += 1
                    acc[_A_FINE_GAIN] += gain
                acc[_A_CHANGED] += p2 - p1
                accepted_here = True
            for i in range(n_here):
                if evaluated[i] and not accepted[i]:
                    acc[_A_FALSE_POSITIVE] += 1
        # L-11: materialize block p once before advancing so [0, p + 1) stays physically aligned.
        if suf_active:
            _apply_block_perm(X, haps, offsets, p, suf_perm, tmp_x, tmp_h)
            if tree_ready:
                _diff_tree_update_col(diff_tree, tree_p, X, p)
        if accepted_here:
            pristine = False
        if p + 1 < blocks:
            if pristine:
                f = start_fwd[p + 1]
                if guarded:
                    fcnt = start_fcnt[p + 1]
            elif ahead.ok and ahead.start <= p + 1 <= ahead.valid:
                f = ahead.values[p + 1 - ahead.start]
                if guarded:
                    fcnt = ahead.counts[p + 1 - ahead.start]
            elif guarded:
                f, fcnt = advance_lex(haps, win, offsets, f, fcnt, p, p + 1)
            else:
                f = advance(haps, win, offsets, f, p, p + 1)
        if accepted_here:
            accepted_any = True
    return (
        junction_gain,
        junction_pair,
        gperm,
        np.ascontiguousarray(f),
        np.ascontiguousarray(fcnt),
        frontier,
        accepted_any,
        ahead,
        chain,
        old_chain,
        tree_ready,
        tree_p,
        diff_tree,
    )


@kernel(overloads=overloads_for(__name__, "pass_chunk"), cache=True, nogil=True)
def pass_chunk(
    haps,
    X,
    leaves,
    win,
    offsets,
    j0,
    j1,
    frontier0,
    f0,
    fcnt0,
    local,
    local_cnt,
    stored,
    stored_cnt,
    stored_scale,
    gperm0,
    lab,
    cand_start,
    cand_kind,
    cand_end,
    cand_k0,
    cand_row_start,
    cand_rows,
    pa,
    pb,
    guarded,
    exchanges_parallel,
    acc,
    ahead0,
    chain0,
    start_fwd,
    start_fcnt,
    pristine0,
    tie_q,
    reverse,
    optimistic,
    reuse,
):
    """Junctions [j0, j1) of one acceptance pass (module docstring); haps, X and lab are modified in
    place, acc (ACC_KEYS) accumulated; reuse: the pass's gain cache and exchange log (module notes at _mix64).

    State in: frontier0, the carried forward message f0 (counts fcnt0) at j0, gperm0 (current state
    -> stored state), lab (proposal founder label -> current row), the guard's sparse history `local` of
    carried messages at multiples of JUNCTION_BATCH through j0 (extended here), the caches ahead0 /
    chain0 of the previous call. pristine0: no move has been accepted before j0 in a pass whose
    start panel has the forward messages start_fwd / start_fcnt (one-element placeholders
    otherwise); while nothing is accepted the carried forward message is read from them (the same
    recursion on the same panel) instead of being advanced. The candidates anchored at junction q
    are cand_start[q] .. cand_start[q + 1] - 1 in proposal order (kind, end block, founder label,
    rows cand_rows[cand_row_start[i]:] over [q, end)). Arrays of switch counts are one-element
    placeholders without the guard. exchanges_parallel: each junction's exchange gains run as one parallel
    region on the caller's team (gains.parallel_exchanges). tie_q: the tie quantum of the gains (module
    docstring). reverse: the convention reversal (core.ties.reverse_conventions(); content orders inverted). optimistic
    (unguarded only): stop at the first coarse item whose gain exceeds TOL (the first
    point where a guarded pass reads switch costs) with acc[lex_abort] = 1; the caller discards the
    pass and runs it guarded.
    Returns (junction_gain, junction_pair of the best exchange at each junction (first look), gperm,
    the forward message and counts at j1, frontier, whether a move was accepted, ahead, chain)."""
    founders, blocks = X.shape
    suf_perm = np.arange(founders, dtype=np.int64)
    old_chain = Chain(False, np.int64(0), np.int64(0), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1)))
    chain_clean = np.zeros(max(blocks, 1), np.bool_)
    jg, jp, gperm, f, fcnt, frontier, accepted_any, ahead, chain, _, _, _, _ = _pass_chunk_impl(
        haps,
        X,
        leaves,
        win,
        offsets,
        j0,
        j1,
        frontier0,
        f0,
        fcnt0,
        local,
        local_cnt,
        stored,
        stored_cnt,
        stored_scale,
        gperm0,
        lab,
        cand_start,
        cand_kind,
        cand_end,
        cand_k0,
        cand_row_start,
        cand_rows,
        pa,
        pb,
        guarded,
        exchanges_parallel,
        acc,
        ahead0,
        chain0,
        old_chain,
        chain_clean,
        start_fwd,
        start_fcnt,
        pristine0,
        tie_q,
        reverse,
        optimistic,
        reuse,
        suf_perm,
        np.bool_(False),
        np.int64(0),
        np.zeros((1, 1), np.uint64),
    )
    for k in range(founders):
        if suf_perm[k] != k:
            _flush_suffix_perm(
                X, haps, offsets, j1, blocks, suf_perm, np.empty(founders, np.int64), np.empty((founders, 64), np.int16)
            )
            break
    return jg, jp, gperm, f, fcnt, frontier, accepted_any, ahead, chain


def candidate_arrays(props, blocks):
    """The proposals anchored at every junction as arrays: start offsets per junction, kind, end
    block, founder label, row offsets and flat rows. props: {junction: [(kind, end, label, rows)]}
    in proposal order."""
    start = np.zeros(blocks + 1, np.int64)
    kind, end, label, row_start, rows = [], [], [], [], []
    total = 0
    for q in range(blocks):
        start[q] = len(kind)
        for move, c, k0, r in props.get(q, ()):
            kind.append(move)
            end.append(c)
            label.append(k0)
            row_start.append(total)
            rows.append(np.asarray(r, np.int64))
            total += len(r)
    start[blocks] = len(kind)
    return (
        start,
        np.asarray(kind, np.int64),
        np.asarray(end, np.int64),
        np.asarray(label, np.int64),
        np.asarray(row_start, np.int64),
        np.concatenate(rows) if rows else np.zeros(0, np.int64),
    )


def accept_pass(
    orientation,
    X,
    stored,
    stored_cnt,
    stored_scale,
    props,
    window,
    guarded,
    budget,
    start_fwd=None,
    start_fcnt=None,
    scale=0.0,
    *,
    reverse,
    optimistic=False,
    exchanges=None,
    gain_table=None,
):
    """One exact acceptance pass on `orientation` (workspace.Orientation); X (K x B, that orientation's
    block order) is modified in place.

    stored, stored_cnt, stored_scale: the stored backward messages, switch costs (guard only) and
    normalisers of the pass's start panel in this orientation. window: the log evidence and switch
    costs of the panel's K in this orientation (stages.assembly.storage.Windows.view; the pass covers the stretch
    ahead of its junction as it moves). props: the content proposals
    {junction: [(MOVE_FINE | MOVE_COARSE, end block, founder, rows)]}. guarded: the shared-junction
    guard applies to coarse moves (a search with an L1 context). Every pass scores founder exchanges
    at each junction as well as the content proposals. start_fwd / start_fcnt: the
    forward messages (and counts) of X itself in this orientation, if known; until the first
    accepted move the carried forward message is read from them. budget: the live thread share
    (the explicit stage team), re-read before every JUNCTION_BATCH junctions. scale: |F| of the pass's
    start panel (the tie quantum's scale, tie_rules.quantum("refine_F", scale)). reverse (required): the content-order
    convention of the pass; the fixed-K search passes ``first == "rev"``.
    optimistic (unguarded passes only): the pass stops, with counters["lex_abort"] = 1 and X
    partly edited, at the first coarse item whose gain exceeds TOL; until then a guarded pass of the
    same inputs makes exactly the same decisions (its gains and orders equal the plain ones).
    exchanges: None, or a list that receives the pass's accepted suffix exchanges in order as (junction of
    this orientation, founder a, founder b). gain_table: None, or the search's gain cache of this orientation
    (gain_cache), which the pass reads and fills.
    Returns (counters {ACC_KEYS}, junction_gain (B + 1), junction_pair (B + 1, 2)).
    """
    tie_q = policy("assembly.refine.accept", reverse=reverse).quantum(scale)
    founders, blocks = X.shape
    max_props = junction_proposal_limit(founders)
    for junction, items in props.items():
        if len(items) > max_props:
            raise InputError(
                f"accept_pass junction {junction} has {len(items)} proposals, exceeding O(K) bound {max_props}"
                f" for K={founders}"
            )
    if stored.dense:
        # Use the pristine forward shortcut on the dense path.
        if start_fwd is not None:
            start_fwd = start_fwd.data
    else:
        start_fwd = start_fcnt = None
    stored.clear()
    with budget.scope(sample_threads(stored.shape[1], budget)):
        stored = stored.source(private_view=True)
        samples, states = stored[0].shape[1], stored[0].shape[2]
        haps = orientation.haps(X)
    cands = candidate_arrays(props, blocks)
    count2 = np.zeros((1, 1))
    count3 = np.zeros((1, 1, 1))
    if guarded:
        # Sparse carried-message checkpoints. A guard query reconstructs at most
        # JUNCTION_BATCH - 1 passed blocks; suffix edits cannot change that prefix.
        checkpoints = (blocks - 1) // JUNCTION_BATCH + 1
        local = np.empty((checkpoints, samples, states))
        local_cnt = np.empty((checkpoints, samples, states))
    else:
        local, local_cnt = np.zeros((1, 1, 1)), count3
    acc = np.zeros(len(ACC_KEYS))
    f = np.zeros((samples, states))
    fcnt = np.zeros((samples, states)) if guarded else count2
    gperm = np.arange(states, dtype=np.int64)
    lab = np.arange(founders, dtype=np.int64)
    suf_perm = np.arange(founders, dtype=np.int64)
    pa, pb = exchange_pairs(founders)
    ahead = Ahead(
        False,
        0,
        -1,
        np.zeros((1, 1, 1)),
        count3,
    )
    chain = Chain(False, 0, 0, np.zeros((1, 1, 1)), count3, np.zeros((1, 1)))
    old_chain = Chain(False, 0, 0, np.zeros((1, 1, 1)), count3, np.zeros((1, 1)))
    chain_clean = np.zeros(max(blocks, 1), np.bool_)
    tree_ready = False
    tree_p = np.int64(0)
    diff_tree = np.zeros((1, 1), np.uint64)
    pristine = start_fwd is not None
    if start_fwd is None:
        start_fwd = np.zeros((1, 1, 1))
    if start_fcnt is None:
        start_fcnt = count3
    junction_gain = np.full(blocks + 1, -np.inf)
    junction_pair = np.zeros((blocks + 1, 2), np.int64)
    # At most EXCHANGE_ROUNDS exchanges per junction and pass: the log cannot overflow.
    log = np.zeros((EXCHANGE_ROUNDS * blocks + 1 if exchanges is not None else 1, 3), np.int64)
    reuse = (*(disabled_gain_cache() if gain_table is None else gain_table), log)
    frontier, p = 0, 0
    while p < blocks:
        stop = min(blocks, p + JUNCTION_BATCH)
        team = sample_threads(samples, budget)
        with budget.scope(team):
            (jg, jp, gperm, f, fcnt, frontier, accepted, ahead, chain, old_chain, tree_ready, tree_p, diff_tree) = (
                _pass_chunk_impl(
                    haps,
                    X,
                    orientation.leaves,
                    window,
                    orientation.offsets,
                    p,
                    stop,
                    frontier,
                    f,
                    fcnt,
                    local,
                    local_cnt,
                    stored,
                    stored_cnt if guarded else count3,
                    stored_scale,
                    gperm,
                    lab,
                    *cands,
                    pa,
                    pb,
                    bool(guarded),
                    parallel_exchanges(samples, founders, team),
                    acc,
                    ahead,
                    chain,
                    old_chain,
                    chain_clean,
                    start_fwd,
                    start_fcnt,
                    pristine,
                    tie_q,
                    bool(reverse),
                    bool(optimistic and not guarded),
                    reuse,
                    suf_perm,
                    tree_ready,
                    tree_p,
                    diff_tree,
                )
            )
        pristine = pristine and not accepted
        junction_gain[p:stop] = jg
        junction_pair[p:stop] = jp
        p = stop
        if acc[_A_LEX_ABORT]:
            break
    if exchanges is not None:
        exchanges.extend((int(q), int(a), int(b)) for q, a, b in log[1 : 1 + log[0, 0]])
    record = {
        key: (int(round(value)) if key in INTEGER_KEYS else float(value))
        for key, value in zip(ACC_KEYS, acc.tolist(), strict=True)
    }
    return record, junction_gain, junction_pair


def gain_cache(slots, samples):
    """An empty standing-offer gain cache of `slots` entries (a power of two) for `samples` samples: one per
    search and pass orientation; gain_cache_bytes(slots, samples) bytes."""
    stat = np.zeros(16, np.int64)
    stat[G_ENABLED] = 1
    return (
        np.zeros(slots, np.uint64),
        np.zeros(slots, np.uint64),
        np.zeros(slots, np.int64),
        np.zeros((slots, samples), np.uint64),
        np.zeros((slots, samples)),
        stat,
    )


def gain_cache_bytes(slots, samples):
    """Bytes of gain_cache(slots, samples)."""
    return int(slots) * (24 + 16 * int(samples)) + 16 * 8


def gain_cache_slots(templates):
    """Slots of a search's gain table per pass orientation for `templates` window templates:
    GAIN_CACHE_TEMPLATE_SLOTS per template, a power of two of at least GAIN_CACHE_MIN_SLOTS."""
    wanted = max(GAIN_CACHE_MIN_SLOTS, GAIN_CACHE_TEMPLATE_SLOTS * int(templates))
    return 1 << int(wanted - 1).bit_length()


def disabled_gain_cache():
    """The one-slot placeholder of a pass without the gain cache (stat[G_ENABLED] = 0)."""
    return (
        np.zeros(1, np.uint64),
        np.zeros(1, np.uint64),
        np.zeros(1, np.int64),
        np.zeros((1, 1), np.uint64),
        np.zeros((1, 1)),
        np.zeros(16, np.int64),
    )


__all__ = [
    "pass_chunk",
    "candidate_arrays",
    "accept_pass",
    "gain_cache",
    "gain_cache_bytes",
    "gain_cache_slots",
    "disabled_gain_cache",
]
