"""The join objective: one Viterbi recursion over unordered pairs of panel paths.

For a panel of K founder paths (``rows[f, j]`` = the local row of block j that path f copies) and
the binned emissions e of :class:`.emissions.EmissionLayout`, sample s scores

    V_s(P) = max over state sequences z_1 .. z_T of sum_t e_s(z_t, t) - sum_{t >= 2} d(z_(t-1), z_t) penalties[t],

d the number of homologues (0, 1 or 2) that change path,

a state being an unordered pair {a, c} of panel paths (its emission at bin t of block j is the
layout's value for the local rows (rows[a, j], rows[c, j])). The recursion per bin is

    S_t{a, c} = max(S_(t-1){a, c}, max(R[a], R[c]) - penalties[t], G - 2 penalties[t]) + e({a, c}, t),
    R[x] = max_y S_(t-1){x, y}, G = max_x R[x],   V_s = max_z S_T(z):

founder refinement's transition (:func:`..pairs.transition`), O(K^2) per bin. :func:`forward` charges
one penalty for any change of the pair instead (G - penalties[t]); its values are at least V_s's and serve only the
bounds of :mod:`.certify`.

Unphased emissions and penalties common to both homologues make the ordered states (a, c) and (c, a) carry equal
scores at every bin, so the K(K + 1)/2 pairs a <= c (in the order (0, 0), (0, 1), .., (K-1, K-1))
carry the programme. Tie rules (they define the painting traceback): :func:`_trace`.

Kernels: :func:`forward` (one sample's forward maxima, optionally with the vertex covers of each
bin's maximiser set that certification reads), :func:`score_samples` (V_s of a subset of samples;
the join score of a panel is its sum over all samples) and :func:`paint` (the traceback). Each
sample is computed by one thread; panel totals sum the per-sample vector in sample order
(:func:`column_sums` for matrices), so no result depends on the thread count. Maxima use
:func:`max_range` (exact; eight independent chains let comparisons overlap); no kernel is compiled
with fast-math, preserving the stated reduction and comparison rules.

Owns: max-path likelihood, covers, traceback and minimum-switch recurrences.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj02.
Invariant: Likelihood and bound reductions use distinct orders; painting applies its explicit band policy.
Hot compiled loops remain whole to preserve the recurrence and its arithmetic update order.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.core.numerics import max_range

from ..pairs import founder_maxima, state_pairs
from .emissions import as_penalties, pair_index
from .kernels import overloads_for

# Keep every state of every painted sample. Chunk only along the independent sample axis.
_POSTERIOR_TILE_BYTES = 32 << 20



@kernel(overloads=overloads_for(__name__, "pair_lists"), cache=True, inline="always", nogil=True)
def pair_lists(allowed):
    """Unordered objective states without renumbering the allowed slots."""
    return state_pairs(len(allowed), allowed)


@kernel(overloads=overloads_for(__name__, "widest_block"), cache=True, nogil=True)
def widest_block(block_bins):
    """The largest bin count of a block (at least 1): the size of a per-block gather buffer."""
    widest = 1
    for block in range(len(block_bins)):
        widest = max(widest, block_bins[block])
    return widest


@kernel(overloads=overloads_for(__name__, "record_covers"), cache=True, nogil=True)
def record_covers(scores, best, first, second, singles, pairs, record_pairs):
    """Vertex covers of size <= 2 of this bin's maximiser set.

    singles[f]: f lies in every maximising state. pairs[f, j] (f < j): {f, j} hits every
    maximising state while neither is a single cover of this bin.
    """
    z0 = -1
    i0 = -1
    i1 = -1
    count = 0
    for z in range(len(scores)):
        if scores[z] == best:
            a = first[z]
            b = second[z]
            if z0 < 0:
                z0 = z
                i0 = a
                i1 = b if b != a else -1
            else:
                if i0 >= 0 and i0 != a and i0 != b:
                    i0 = -1
                if i1 >= 0 and i1 != a and i1 != b:
                    i1 = -1
            count += 1
    if i0 >= 0:
        singles[i0] = True
    if i1 >= 0:
        singles[i1] = True
    if not record_pairs or count < 2:
        return
    # A size-2 cover hits the first maximiser: x in it, and its partner lies
    # in every maximiser that avoids x.
    for side in range(2):
        x = first[z0] if side == 0 else second[z0]
        if side == 1 and x == first[z0]:
            break
        if x == i0 or x == i1:
            continue
        w0 = -1
        w1 = -1
        started = False
        for z in range(len(scores)):
            if scores[z] == best:
                a = first[z]
                b = second[z]
                if a == x or b == x:
                    continue
                if not started:
                    w0 = a
                    w1 = b if b != a else -1
                    started = True
                else:
                    if w0 >= 0 and w0 != a and w0 != b:
                        w0 = -1
                    if w1 >= 0 and w1 != a and w1 != b:
                        w1 = -1
        if not started:
            continue
        if w0 >= 0 and w0 != x and w0 != i0 and w0 != i1:
            pairs[min(x, w0), max(x, w0)] = True
        if w1 >= 0 and w1 != x and w1 != i0 and w1 != i1:
            pairs[min(x, w1), max(x, w1)] = True


@kernel(overloads=overloads_for(__name__, "_gather_states"), cache=True, inline="always", nogil=True)
def _gather_states(flat, base, haps, bins, rows, first, second, block, gathered):
    """gathered[t, z]: the emissions of states z (pairs first[z] <= second[z] of panel paths) at
    every bin t of one block, contiguous per bin (base: the block's first value of the sample)."""
    for z in range(len(first)):
        at = base + pair_index(rows[first[z], block], rows[second[z], block]) * bins
        for marker in range(bins):
            gathered[marker, z] = flat[at + marker]


@kernel(overloads=overloads_for(__name__, "_start"), cache=True, inline="always", nogil=True)
def _start(scores, n, gathered, marker):
    """S_0(z) = e(z, 0) for the n states; returns max_z S_0(z)."""
    for z in range(n):
        scores[z] = gathered[marker, z]
    return max_range(scores, 0, n, -np.inf)


@kernel(overloads=overloads_for(__name__, "_advance"), cache=True, inline="always", nogil=True)
def _advance(scores, n, gathered, marker, switch_base):
    """The bounds' step: S_t(z) = max(S_(t-1)(z), switch_base) + e(z, t) for the n states
    (switch_base = max_z' S_(t-1)(z') - penalty); returns max_z S_t(z)."""
    for z in range(n):
        stay = scores[z]
        scores[z] = (stay if stay > switch_base else switch_base) + gathered[marker, z]
    return max_range(scores, 0, n, -np.inf)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _advance_copies(scores, gathered, marker, cost, R, Rn):
    """The join score's step, founder refinement's per-copy transition (:func:`..pairs.transition`: one
    changed copy pays ``cost``, two pay 2 ``cost``) and the bin's emissions in one pass over the panel's states in pair
    order. R: the founder maxima of ``scores`` (founder_maxima); Rn receives those of the advanced scores."""
    k = len(R)
    both = max_range(R, 0, k, -np.inf) - 2.0 * cost
    for x in range(k):
        Rn[x] = -np.inf
    q = 0
    for a in range(k):
        ra, m = R[a], Rn[a]
        for d in range(k - a):
            value = max(max(scores[q + d], max(ra, R[a + d]) - cost), both) + gathered[marker, q + d]
            scores[q + d] = value
            m = max(m, value)
            Rn[a + d] = max(Rn[a + d], value)
        Rn[a] = m
        q += k - a


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _first_in_band(current, pairs, thresh, reverse):
    for y in range(pairs):
        z = pairs - 1 - y if reverse else y
        if current[z] >= thresh:
            return z
    return 0


@kernel(overloads=overloads_for(__name__, "_forward_rows"), cache=True, nogil=True)
def _forward_rows(flat, block_start, block_haps, block_bins, rows, first, second, penalties, sample, gathered, kept, maxima):
    """One sample's per-copy recursion with every bin's scores kept (float64[T, states]) and their founder maxima
    (float64[T, K]), from which :func:`_trace` reads the best path."""
    t = 0
    for block in range(len(block_start)):
        haps, bins = block_haps[block], block_bins[block]
        base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
        _gather_states(flat, base, haps, bins, rows, first, second, block, gathered)
        for marker in range(bins):
            if t == 0:
                _start(kept[0], len(first), gathered, marker)
                founder_maxima(kept[0], maxima[0])
            else:
                for z in range(len(first)):
                    kept[t, z] = kept[t - 1, z]
                _advance_copies(kept[t], gathered, marker, penalties[t], maxima[t - 1], maxima[t])
            t += 1


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _state(a, b, k):
    """Pair-order index of the unordered state {a, b}."""
    low, high = (a, b) if a <= b else (b, a)
    return low * k - low * (low - 1) // 2 + high - low


@kernel(overloads=overloads_for(__name__, "_holder"), cache=True, nogil=True)
def _holder(row, x, k, threshold, reverse):
    """The first (``reverse``: last) state in pair order that holds row x and scores at least ``threshold``."""
    for y in range(k):
        z = _state(x, k - 1 - y if reverse else y, k)
        if row[z] >= threshold:
            return z
    return _state(x, x, k)


@kernel(overloads=overloads_for(__name__, "_trace"), cache=True, nogil=True)
def _trace(kept, maxima, first, second, penalties, relative, reverse, states):
    """The best path's state per bin (states int64[T]) from _forward_rows' scores.

    Near-equal routes are decided by content. Within b = relative x max(1, |the bin's best score|) a state stays when
    staying is within b of its best route; else one copy changes when that route is within b of the best; else both. The
    copy kept in a one-copy change is either when their maxima agree within b, and the source is the first state in pair
    order (the last under ``reverse``) holding it within b of its maximum. relative 0: exact comparisons."""
    total, k = maxima.shape
    last = kept[total - 1]
    best = max_range(maxima[total - 1], 0, k, -np.inf)
    z = _first_in_band(last, len(first), best - relative * max(1.0, abs(best)), reverse)
    states[total - 1] = z
    for t in range(total - 1, 0, -1):
        row, R, cost = kept[t - 1], maxima[t - 1], penalties[t]
        best = max_range(R, 0, k, -np.inf)
        band = relative * max(1.0, abs(best))
        a, b, stay = first[z], second[z], row[z]
        held = max(R[a], R[b])
        top = max(max(stay, held - cost), best - 2.0 * cost)
        if stay < top - band:
            if held - cost >= top - band:
                use_a, use_b = R[a] >= held - band, R[b] >= held - band
                from_a = _holder(row, a, k, R[a] - band, reverse) if use_a else np.int64(-1)
                from_b = _holder(row, b, k, R[b] - band, reverse) if use_b else np.int64(-1)
                z = max(from_a, from_b) if reverse or not (use_a and use_b) else min(from_a, from_b)
            else:
                z = _first_in_band(row, len(first), best - band, reverse)
        states[t - 1] = z


@kernel(overloads=overloads_for(__name__, "forward"), cache=True, nogil=True)
def forward(
    flat,
    block_start,
    block_haps,
    block_bins,
    rows,
    first,
    second,
    penalties,
    sample,
    out,
    singles,
    pairs,
    record,
    record_pairs,
    gathered,
):
    """Forward maxima out[t] = max_z S_t(z) of one sample over the given unordered states.

    rows: int64[K, n] local rows of the panel paths; first, second: the states (pair_lists);
    penalties: float64[T] per-edge switch penalties (penalties[t] for edge (t - 1) -> t, entry 0 unused);
    gathered: a (widest block bins, states) buffer. With ``record``, the single covers (and with
    ``record_pairs`` the disjoint pair covers) of every bin's maximiser set are marked in singles
    and pairs (record_covers). A change of both homologues costs one charge here, so out[T - 1] is an upper bound
    on V_s (score_sample charges each homologue).
    """
    n = len(first)
    scores = np.empty(n)
    best = -np.inf
    t = 0
    for block in range(len(block_start)):
        haps, bins = block_haps[block], block_bins[block]
        _gather_states(
            flat,
            block_start[block] + sample * (haps * (haps + 1) // 2) * bins,
            haps,
            bins,
            rows,
            first,
            second,
            block,
            gathered,
        )
        for marker in range(bins):
            if t == 0:
                best = _start(scores, n, gathered, marker)
            else:
                # best: the previous bin's maximum (the scores have not changed since)
                best = _advance(scores, n, gathered, marker, best - penalties[t])
            out[t] = best
            if record:
                record_covers(scores, best, first, second, singles, pairs, record_pairs)
            t += 1


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def score_sample(flat, block_start, block_haps, block_bins, rows, first, second, penalties, sample, gathered):
    """V_s of the panel ``rows`` for one sample: the forward pass alone, O(K^2) per bin. gathered: float64[widest
    block, states] scratch."""
    k = rows.shape[0]
    scores = np.empty(len(first))
    R, Rn = np.empty(k), np.empty(k)
    t = 0
    for block in range(len(block_start)):
        haps, bins = block_haps[block], block_bins[block]
        base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
        _gather_states(flat, base, haps, bins, rows, first, second, block, gathered)
        for marker in range(bins):
            if t == 0:
                _start(scores, len(first), gathered, marker)
                founder_maxima(scores, R)
            else:
                _advance_copies(scores, gathered, marker, penalties[t], R, Rn)
                R, Rn = Rn, R
            t += 1
    return max_range(R, 0, k, -np.inf) if t > 0 else -np.inf


@kernel(overloads=overloads_for(__name__, "score_samples"), cache=True, parallel=True, nogil=True)
def score_samples(flat, block_start, block_haps, block_bins, rows, penalties, sample_ids):
    """V_s of the panel ``rows`` (int64[K, n]) for the samples ``sample_ids`` (float64, in that
    order; emissions: an EmissionLayout's arrays; penalties: float64[T] per-edge switch costs)."""
    first, second = pair_lists(np.ones(rows.shape[0], np.bool_))
    widest = widest_block(block_bins)
    result = np.empty(len(sample_ids), dtype=np.float64)
    for position in prange(len(sample_ids)):
        gathered = np.empty((widest, len(first)))
        result[position] = score_sample(
            flat, block_start, block_haps, block_bins, rows, first, second, penalties, sample_ids[position], gathered
        )
    return result


@kernel(overloads=overloads_for(__name__, "score_removals"), cache=True, parallel=True, nogil=True)
def score_removals(flat, block_start, block_haps, block_bins, rows, penalties, sample_ids, removed):
    """float64[n]: V_s of the panel without row ``removed[i]`` for sample ``sample_ids[i]``, -inf for a one-row panel.
    One task per pair, so the team stays busy however few samples use a row."""
    k, blocks = rows.shape
    first, second = pair_lists(np.ones(max(k - 1, 1), np.bool_))
    widest = widest_block(block_bins)
    result = np.full(len(sample_ids), -np.inf)
    if k < 2:
        return result
    for i in prange(len(sample_ids)):
        rest = np.empty((k - 1, blocks), np.int64)
        for x in range(k - 1):
            for b in range(blocks):
                rest[x, b] = rows[x if x < removed[i] else x + 1, b]
        gathered = np.empty((widest, len(first)))
        result[i] = score_sample(
            flat, block_start, block_haps, block_bins, rest, first, second, penalties, sample_ids[i], gathered
        )
    return result


@kernel(overloads=overloads_for(__name__, "scores_and_uses"), cache=True, parallel=True, nogil=True)
def scores_and_uses(flat, block_start, block_haps, block_bins, rows, penalties, samples):
    """(V_s of the panel float64[S], uses bool[S, K]): uses[s, f] is False only when one maximising sequence of sample
    s never copies row f, so V_s(P minus f) = V_s(P) exactly.

    Propagates founder-usage bitmasks forward alongside the exact per-copy Viterbi recursion in O(K^2)
    memory per thread (zero O(total_bins * K^2) traceback buffer), matching _trace(..., relative=0, reverse=False)."""
    k = rows.shape[0]
    first, second = pair_lists(np.ones(k, np.bool_))
    n_states = len(first)
    # An offset per state indexes the existing bin vector. Copying a whole block here
    # would allocate widest_block * states doubles on every worker.
    total = 0
    for block in range(len(block_bins)):
        total += block_bins[block]
    result = np.full(samples, -np.inf)
    uses = np.zeros((samples, k), dtype=np.bool_)
    if total == 0 or k == 0:
        return result, uses
    if k <= 64:
        for sample in prange(samples):
            offsets = np.empty(n_states, np.int64)
            scores = np.empty(n_states, np.float64)
            mask = np.empty(n_states, np.uint64)
            R = np.empty(k, np.float64)
            R_mask = np.empty(k, np.uint64)
            R_idx = np.empty(k, np.int64)
            Rn = np.empty(k, np.float64)
            Rn_mask = np.empty(k, np.uint64)
            Rn_idx = np.empty(k, np.int64)
            t = 0
            for block in range(len(block_start)):
                haps, bins = block_haps[block], block_bins[block]
                base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
                for z in range(n_states):
                    offsets[z] = base + pair_index(rows[first[z], block], rows[second[z], block]) * bins
                for marker in range(bins):
                    if t == 0:
                        for x in range(k):
                            R[x] = -np.inf
                            R_mask[x] = np.uint64(0)
                            R_idx[x] = -1
                        q = 0
                        for a in range(k):
                            bit_a = np.uint64(1) << np.uint64(a)
                            for d in range(k - a):
                                z = q + d
                                b = a + d
                                val = flat[offsets[z] + marker]
                                m = bit_a | (np.uint64(1) << np.uint64(b))
                                scores[z] = val
                                mask[z] = m
                                if R_idx[a] < 0 or val > R[a]:
                                    R[a] = val
                                    R_mask[a] = m
                                    R_idx[a] = z
                                if d > 0 and (R_idx[b] < 0 or val > R[b]):
                                    R[b] = val
                                    R_mask[b] = m
                                    R_idx[b] = z
                            q += k - a
                    else:
                        G = -np.inf
                        G_mask = np.uint64(0)
                        G_idx = n_states
                        for x in range(k):
                            rx = R[x]
                            if rx > G or (rx == G and R_idx[x] < G_idx):
                                G = rx
                                G_mask = R_mask[x]
                                G_idx = R_idx[x]
                        cost = penalties[t]
                        both = G - 2.0 * cost
                        for x in range(k):
                            Rn[x] = -np.inf
                            Rn_mask[x] = np.uint64(0)
                            Rn_idx[x] = -1
                        q = 0
                        for a in range(k):
                            ra = R[a]
                            rma = R_mask[a]
                            ria = R_idx[a]
                            bit_a = np.uint64(1) << np.uint64(a)
                            for d in range(k - a):
                                z = q + d
                                b = a + d
                                stay = scores[z]
                                rb = R[b]
                                held = ra if ra >= rb else rb
                                one = held - cost
                                top = stay
                                if one > top:
                                    top = one
                                if both > top:
                                    top = both
                                if stay >= top:
                                    pm = mask[z]
                                elif one >= top:
                                    if ra > rb:
                                        pm = rma
                                    elif rb > ra:
                                        pm = R_mask[b]
                                    else:
                                        pm = rma if ria <= R_idx[b] else R_mask[b]
                                else:
                                    pm = G_mask
                                val = top + flat[offsets[z] + marker]
                                m = pm | bit_a | (np.uint64(1) << np.uint64(b))
                                scores[z] = val
                                mask[z] = m
                                if Rn_idx[a] < 0 or val > Rn[a]:
                                    Rn[a] = val
                                    Rn_mask[a] = m
                                    Rn_idx[a] = z
                                if d > 0 and (Rn_idx[b] < 0 or val > Rn[b]):
                                    Rn[b] = val
                                    Rn_mask[b] = m
                                    Rn_idx[b] = z
                            q += k - a
                        R, Rn = Rn, R
                        R_mask, Rn_mask = Rn_mask, R_mask
                        R_idx, Rn_idx = Rn_idx, R_idx
                    t += 1
            best = -np.inf
            best_mask = np.uint64(0)
            best_idx = n_states
            for x in range(k):
                rx = R[x]
                if rx > best or (rx == best and R_idx[x] < best_idx):
                    best = rx
                    best_mask = R_mask[x]
                    best_idx = R_idx[x]
            result[sample] = best
            for x in range(k):
                if (best_mask >> np.uint64(x)) & np.uint64(1):
                    uses[sample, x] = True
        return result, uses

    n_words = (k + 63) // 64
    for sample in prange(samples):
        offsets = np.empty(n_states, np.int64)
        scores = np.empty(n_states, np.float64)
        mask = np.zeros((n_states, n_words), np.uint64)
        R = np.empty(k, np.float64)
        R_mask = np.zeros((k, n_words), np.uint64)
        R_idx = np.empty(k, np.int64)
        Rn = np.empty(k, np.float64)
        Rn_mask = np.zeros((k, n_words), np.uint64)
        Rn_idx = np.empty(k, np.int64)
        G_mask = np.zeros(n_words, np.uint64)
        t = 0
        for block in range(len(block_start)):
            haps, bins = block_haps[block], block_bins[block]
            base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
            for z in range(n_states):
                offsets[z] = base + pair_index(rows[first[z], block], rows[second[z], block]) * bins
            for marker in range(bins):
                if t == 0:
                    for x in range(k):
                        R[x] = -np.inf
                        R_idx[x] = -1
                        for w in range(n_words):
                            R_mask[x, w] = np.uint64(0)
                    q = 0
                    for a in range(k):
                        wa = a >> 6
                        ba = np.uint64(1) << np.uint64(a & 63)
                        for d in range(k - a):
                            z = q + d
                            b = a + d
                            wb = b >> 6
                            bb = np.uint64(1) << np.uint64(b & 63)
                            val = flat[offsets[z] + marker]
                            scores[z] = val
                            for w in range(n_words):
                                mask[z, w] = np.uint64(0)
                            mask[z, wa] |= ba
                            mask[z, wb] |= bb
                            if R_idx[a] < 0 or val > R[a]:
                                R[a] = val
                                R_idx[a] = z
                                for w in range(n_words):
                                    R_mask[a, w] = mask[z, w]
                            if d > 0 and (R_idx[b] < 0 or val > R[b]):
                                R[b] = val
                                R_idx[b] = z
                                for w in range(n_words):
                                    R_mask[b, w] = mask[z, w]
                        q += k - a
                else:
                    G = -np.inf
                    G_idx = n_states
                    for w in range(n_words):
                        G_mask[w] = np.uint64(0)
                    for x in range(k):
                        rx = R[x]
                        if rx > G or (rx == G and R_idx[x] < G_idx):
                            G = rx
                            G_idx = R_idx[x]
                            for w in range(n_words):
                                G_mask[w] = R_mask[x, w]
                    cost = penalties[t]
                    both = G - 2.0 * cost
                    for x in range(k):
                        Rn[x] = -np.inf
                        Rn_idx[x] = -1
                        for w in range(n_words):
                            Rn_mask[x, w] = np.uint64(0)
                    q = 0
                    for a in range(k):
                        ra = R[a]
                        ria = R_idx[a]
                        wa = a >> 6
                        ba = np.uint64(1) << np.uint64(a & 63)
                        for d in range(k - a):
                            z = q + d
                            b = a + d
                            wb = b >> 6
                            bb = np.uint64(1) << np.uint64(b & 63)
                            stay = scores[z]
                            rb = R[b]
                            held = ra if ra >= rb else rb
                            one = held - cost
                            top = stay
                            if one > top:
                                top = one
                            if both > top:
                                top = both
                            if stay < top:
                                if one >= top:
                                    if ra > rb or (ra == rb and ria <= R_idx[b]):
                                        for w in range(n_words):
                                            mask[z, w] = R_mask[a, w]
                                    else:
                                        for w in range(n_words):
                                            mask[z, w] = R_mask[b, w]
                                else:
                                    for w in range(n_words):
                                        mask[z, w] = G_mask[w]
                            mask[z, wa] |= ba
                            mask[z, wb] |= bb
                            val = top + flat[offsets[z] + marker]
                            scores[z] = val
                            if Rn_idx[a] < 0 or val > Rn[a]:
                                Rn[a] = val
                                Rn_idx[a] = z
                                for w in range(n_words):
                                    Rn_mask[a, w] = mask[z, w]
                            if d > 0 and (Rn_idx[b] < 0 or val > Rn[b]):
                                Rn[b] = val
                                Rn_idx[b] = z
                                for w in range(n_words):
                                    Rn_mask[b, w] = mask[z, w]
                        q += k - a
                    R, Rn = Rn, R
                    R_mask, Rn_mask = Rn_mask, R_mask
                    R_idx, Rn_idx = Rn_idx, R_idx
                t += 1
        best = -np.inf
        best_idx = n_states
        best_x = 0
        for x in range(k):
            rx = R[x]
            if rx > best or (rx == best and R_idx[x] < best_idx):
                best = rx
                best_idx = R_idx[x]
                best_x = x
        result[sample] = best
        for x in range(k):
            if (R_mask[best_x, x >> 6] >> np.uint64(x & 63)) & np.uint64(1):
                uses[sample, x] = True
    return result, uses


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _paint_setup(rows, block_bins):
    k = rows.shape[0]
    first, second = pair_lists(np.ones(k, np.bool_))
    code = np.empty(len(first), np.int32)
    for z in range(len(first)):
        code[z] = first[z] * k + second[z]
    total = 0
    for block in range(len(block_bins)):
        total += block_bins[block]
    return first, second, code, total, widest_block(block_bins)


@kernel(overloads=overloads_for(__name__, "paint"), cache=True, parallel=True, nogil=True)
def paint(flat, block_start, block_haps, block_bins, rows, penalties, start, stop, relative, reverse=False):
    """Viterbi paintings of samples start .. stop - 1: per bin the state a * K + c (a <= c) of the maximising sequence
    under :func:`score_samples`' recursion, near-equal routes decided by :func:`_trace`'s content rule at the band
    ``relative`` (the other convention under ``reverse``). int32[stop - start, total bins]."""
    first, second, code, total, widest = _paint_setup(rows, block_bins)
    k = rows.shape[0]
    sample_paths = np.zeros((stop - start, total), dtype=np.int32)
    if total == 0:
        return sample_paths
    for position in prange(stop - start):
        gathered = np.empty((widest, len(first)))
        kept, maxima, states = np.empty((total, len(first))), np.empty((total, k)), np.empty(total, np.int64)
        _forward_rows(
            flat, block_start, block_haps, block_bins, rows, first, second, penalties, np.int64(start + position),
            gathered, kept, maxima
        )
        _trace(kept, maxima, first, second, penalties, relative, np.bool_(reverse), states)
        for t in range(total):
            sample_paths[position, t] = code[states[t]]
    return sample_paths


@kernel(overloads=overloads_for(__name__, "paint_both"), cache=True, parallel=True, nogil=True)
def paint_both(flat, block_start, block_haps, block_bins, rows, penalties, start, stop, relative):
    """(paintings with reverse=False, with reverse=True, whether they differ anywhere) of samples start .. stop - 1:
    the two calls of :func:`paint`, read from one forward pass per sample."""
    first, second, code, total, widest = _paint_setup(rows, block_bins)
    k = rows.shape[0]
    n_samples = stop - start
    paths_fwd = np.zeros((n_samples, total), dtype=np.int32)
    paths_rev = np.zeros((n_samples, total), dtype=np.int32)
    if total == 0 or n_samples == 0:
        return paths_fwd, paths_rev, False
    sample_diff = np.zeros(n_samples, dtype=np.bool_)
    for position in prange(n_samples):
        gathered = np.empty((widest, len(first)))
        kept, maxima, states = np.empty((total, len(first))), np.empty((total, k)), np.empty(total, np.int64)
        _forward_rows(
            flat, block_start, block_haps, block_bins, rows, first, second, penalties, np.int64(start + position),
            gathered, kept, maxima
        )
        _trace(kept, maxima, first, second, penalties, relative, np.bool_(False), states)
        for t in range(total):
            paths_fwd[position, t] = code[states[t]]
        _trace(kept, maxima, first, second, penalties, relative, np.bool_(True), states)
        for t in range(total):
            paths_rev[position, t] = code[states[t]]
            if paths_rev[position, t] != paths_fwd[position, t]:
                sample_diff[position] = True
    differs = False
    for position in range(n_samples):
        if sample_diff[position]:
            differs = True
            break
    return paths_fwd, paths_rev, differs


@kernel(overloads=overloads_for(__name__, "column_sums"), cache=True, parallel=True, nogil=True)
def column_sums(values):
    """Sum each column of a (samples, columns) matrix in sample order (one thread per column)."""
    samples, count = values.shape
    result = np.empty(count)
    for column in prange(count):
        total = 0.0
        for sample in range(samples):
            total += values[sample, column]
        result[column] = total
    return result


def panel_scores(layout, rows, penalty, samples=None) -> np.ndarray:
    """Per-sample join scores V_s (float64) of the panel ``rows`` (int[K, n], local rows per
    block), for every sample of the layout or for the given sample indices."""
    sample_ids = (
        np.arange(layout.samples, dtype=np.int64) if samples is None else np.ascontiguousarray(samples, dtype=np.int64)
    )
    penalties = as_penalties(penalty, layout.total_bins)
    return score_samples(*layout.arrays(), np.ascontiguousarray(rows, dtype=np.int64), penalties, sample_ids)


def _paint_chunk_plan(layout, rows, penalty, tensor_budget_mb):
    from haplotype_reconstruction.core.ties import ASSEMBLY_QUANTA

    relative = float(ASSEMBLY_QUANTA["paint"][1])
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    penalties = as_penalties(penalty, layout.total_bins)
    k = rows.shape[0]
    samples, bins = layout.samples, layout.total_bins
    bytes_per_sample = max(1, 8 * bins * (k * (k + 1) // 2 + k))
    return rows, penalties, relative, samples, bins, max(1, int(tensor_budget_mb * 1024**2) // bytes_per_sample)


def _paint_chunks(samples, chunk, claim):
    """Sample ranges of ``chunk`` samples, or of one sample per thread where the team is larger.

    Only the samples being painted hold forward scores, one per thread. ``claim()`` re-reads the team before each."""
    start = 0
    while start < samples:
        stop = min(samples, start + max(chunk, int(claim() or 1)))
        yield start, stop
        start = stop


def painting(layout, rows, penalty, tensor_budget_mb, claim, reverse=False) -> np.ndarray:
    """The Viterbi paintings int32[S, total bins] of the panel ``rows`` at ``penalty``, in sample
    chunks whose kept forward scores (float64, bins x (states + rows) per sample) fit ``tensor_budget_mb``, or
    in chunks of one sample per thread (_paint_chunks). Traceback ties within the band of
    :func:`paint` (tie_rules ASSEMBLY_QUANTA["paint"] relative)."""
    rows, penalties, relative, samples, bins, chunk = _paint_chunk_plan(layout, rows, penalty, tensor_budget_mb)
    result = np.empty((samples, bins), dtype=np.int32)
    for start, stop in _paint_chunks(samples, chunk, claim):
        result[start:stop] = paint(*layout.arrays(), rows, penalties, start, stop, relative, bool(reverse))
    return result


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _posterior_sample_fb(
    flat, block_start, block_haps, block_bins, rows, first, second, penalties, sample, total, widest, out_sample
):
    """Exact O(T * K^2) Boltzmann forward-backward pair marginals for one sample (D06-36).

    Transitions match the join objective's per-copy penalty: staying costs 0 (factor 1), changing one
    homologue costs penalties[t] (factor w = exp(-p)), changing both costs 2 * penalties[t] (factor w^2),
    factorising cleanly as (1 - w)^2 alpha(a, b) + w (1 - w) (row[a] + row[b]) + w^2 tot.
    """
    k = rows.shape[0]
    n_states = len(first)
    inv_k2 = 1.0 / float(k * k)
    gathered = np.empty((widest, n_states), np.float64)
    alpha = np.empty((total, n_states), np.float64)
    row_buf = np.empty(k, np.float64)

    # Forward pass
    t = 0
    for block in range(len(block_start)):
        haps, bins = block_haps[block], block_bins[block]
        base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
        _gather_states(flat, base, haps, bins, rows, first, second, block, gathered)
        for marker in range(bins):
            emax = -np.inf
            for z in range(n_states):
                v = gathered[marker, z]
                if v > emax:
                    emax = v
            finite_em = np.isfinite(emax)
            if t == 0:
                tot = 0.0
                z = 0
                for a in range(k):
                    for b in range(a, k):
                        ev = math.exp(gathered[marker, z] - emax) if finite_em else 1.0
                        alpha[0, z] = ev
                        tot += ev if a == b else 2.0 * ev
                        z += 1
                if tot > 1e-300:
                    inv_t = 1.0 / tot
                    for z in range(n_states):
                        alpha[0, z] *= inv_t
                else:
                    for z in range(n_states):
                        alpha[0, z] = inv_k2
            else:
                for a in range(k):
                    row_buf[a] = 0.0
                z = 0
                for a in range(k):
                    for b in range(a, k):
                        v = alpha[t - 1, z]
                        row_buf[a] += v
                        if b != a:
                            row_buf[b] += v
                        z += 1
                tot_a = 0.0
                for a in range(k):
                    tot_a += row_buf[a]
                p_edge = penalties[t]
                w = 0.0 if p_edge >= 700.0 else (1.0 if p_edge <= 0.0 else math.exp(-p_edge))
                omw = 1.0 - w
                c0 = omw * omw
                c1 = w * omw
                c2 = w * w * tot_a
                tot = 0.0
                z = 0
                for a in range(k):
                    ra = row_buf[a]
                    for b in range(a, k):
                        pred = c0 * alpha[t - 1, z] + c1 * (ra + row_buf[b]) + c2
                        ev = math.exp(gathered[marker, z] - emax) if finite_em else 1.0
                        v = pred * ev
                        alpha[t, z] = v
                        tot += v if a == b else 2.0 * v
                        z += 1
                if tot > 1e-300:
                    inv_t = 1.0 / tot
                    for z in range(n_states):
                        alpha[t, z] *= inv_t
                else:
                    for z in range(n_states):
                        alpha[t, z] = inv_k2
            t += 1

    # Backward pass + marginal emission
    beta = np.full(n_states, inv_k2, np.float64)
    new_b = np.empty(n_states, np.float64)
    t = total - 1
    for block in range(len(block_start) - 1, -1, -1):
        haps, bins = block_haps[block], block_bins[block]
        base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
        _gather_states(flat, base, haps, bins, rows, first, second, block, gathered)
        for marker in range(bins - 1, -1, -1):
            tot_p = 0.0
            z = 0
            for a in range(k):
                for b in range(a, k):
                    pv = (1.0 if a == b else 2.0) * alpha[t, z] * beta[z]
                    new_b[z] = pv
                    tot_p += pv
                    z += 1
            if tot_p > 1e-300:
                inv_p = 1.0 / tot_p
                for z in range(n_states):
                    new_b[z] *= inv_p
            else:
                z = 0
                for a in range(k):
                    for b in range(a, k):
                        new_b[z] = inv_k2 if a == b else 2.0 * inv_k2
                        z += 1
            for z in range(n_states):
                out_sample[t, z] = np.float32(new_b[z])
            if t > 0:
                emax = -np.inf
                for z in range(n_states):
                    v = gathered[marker, z]
                    if v > emax:
                        emax = v
                finite_em = np.isfinite(emax)
                for a in range(k):
                    row_buf[a] = 0.0
                z = 0
                for a in range(k):
                    for b in range(a, k):
                        ev = math.exp(gathered[marker, z] - emax) if finite_em else 1.0
                        v = beta[z] * ev
                        new_b[z] = v
                        row_buf[a] += v
                        if b != a:
                            row_buf[b] += v
                        z += 1
                tot_b = 0.0
                for a in range(k):
                    tot_b += row_buf[a]
                p_edge = penalties[t]
                w = 0.0 if p_edge >= 700.0 else (1.0 if p_edge <= 0.0 else math.exp(-p_edge))
                omw = 1.0 - w
                c0 = omw * omw
                c1 = w * omw
                c2 = w * w * tot_b
                tot = 0.0
                z = 0
                for a in range(k):
                    ra = row_buf[a]
                    for b in range(a, k):
                        v = c0 * new_b[z] + c1 * (ra + row_buf[b]) + c2
                        beta[z] = v
                        tot += v if a == b else 2.0 * v
                        z += 1
                if tot > 1e-300:
                    inv_t = 1.0 / tot
                    for z in range(n_states):
                        beta[z] *= inv_t
                else:
                    for z in range(n_states):
                        beta[z] = inv_k2
            t -= 1


@kernel(overloads=overloads_for(__name__, "posterior_paint_dense"), cache=True, parallel=True, nogil=True)
def posterior_paint_dense(flat, block_start, block_haps, block_bins, rows, penalties, start, stop):
    """Dense float32[stop - start, total_bins, Q] Boltzmann forward-backward pair marginals (D06-36)."""
    first, second, _, total, widest = _paint_setup(rows, block_bins)
    n_samples = stop - start
    n_states = len(first)
    out = np.zeros((n_samples, total, n_states), dtype=np.float32)
    if total == 0 or n_samples == 0 or n_states == 0:
        return out
    for position in prange(n_samples):
        _posterior_sample_fb(
            flat,
            block_start,
            block_haps,
            block_bins,
            rows,
            first,
            second,
            penalties,
            np.int64(start + position),
            total,
            widest,
            out[position],
        )
    return out


def posterior_tiles(layout, rows, penalty, tensor_budget_mb, claim):
    """Yield a sample slice and all its pair marginals. Memory never selects the scoring rule."""
    rows, penalties, _, samples, bins, chunk = _paint_chunk_plan(layout, rows, penalty, tensor_budget_mb)
    states = len(rows) * (len(rows) + 1) // 2
    # Limit both the float32 result and the per-worker float64 messages
    # and emission scratch. One sample per active thread is the minimum.
    tile = min(max(1, chunk // 3), max(1, _POSTERIOR_TILE_BYTES // max(1, 4 * bins * states)))
    arrays = layout.arrays()
    for start, stop in _paint_chunks(samples, tile, claim):
        yield slice(start, stop), posterior_paint_dense(*arrays, rows, penalties, start, stop)


def posterior_painting(layout, rows, penalty, tensor_budget_mb, claim) -> np.ndarray:
    """Materialize the full posterior for direct callers. Join search reduces tiles as they arrive."""
    states = len(rows) * (len(rows) + 1) // 2
    result = np.empty((layout.samples, layout.total_bins, states), dtype=np.float32)
    for selected, post in posterior_tiles(layout, rows, penalty, tensor_budget_mb, claim):
        result[selected] = post
    return result


def painting_both(layout, rows, penalty, tensor_budget_mb, claim) -> tuple[np.ndarray, np.ndarray, bool]:
    """Smooth Boltzmann forward-backward posterior marginals for Tier-1 proposal scoring (D06-36).

    Replaces the discontinuous hard Viterbi traceback + 2^-30 tie band: posterior marginals are
    convention-reversal invariant, so both returned slots share one marginal tensor and ``differs`` is False.
    """
    post = posterior_painting(layout, rows, penalty, tensor_budget_mb, claim)
    return post, post, False


@kernel(overloads="f64[1], i64[1]*3, i64[2], f64[1], i64", cache=True, parallel=True, nogil=True)
def copy_forward_tables(flat, block_start, block_haps, block_bins, rows, penalties, samples):
    """Exact per-copy forward maxima ``copy_V[s, t]`` and per-founder maxima ``copy_R[s, t, x]``."""
    k = rows.shape[0]
    first, second = pair_lists(np.ones(k, np.bool_))
    n = len(first)
    widest = widest_block(block_bins)
    total = 0
    for block in range(len(block_bins)):
        total += block_bins[block]
    copy_v = np.full((samples, total), -np.inf, dtype=np.float64)
    copy_r = np.full((samples, total, k), -np.inf, dtype=np.float64)
    if total == 0 or k == 0 or samples == 0:
        return copy_v, copy_r
    for sample in prange(samples):
        scores = np.empty(n, np.float64)
        R = np.empty(k, np.float64)
        Rn = np.empty(k, np.float64)
        gathered = np.empty((widest, n), np.float64)
        t = 0
        for block in range(len(block_start)):
            haps, bins = block_haps[block], block_bins[block]
            base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
            _gather_states(flat, base, haps, bins, rows, first, second, block, gathered)
            for marker in range(bins):
                if t == 0:
                    _start(scores, n, gathered, marker)
                    founder_maxima(scores, R)
                else:
                    _advance_copies(scores, gathered, marker, penalties[t], R, Rn)
                    R, Rn = Rn, R
                copy_v[sample, t] = max_range(R, 0, k, -np.inf)
                for x in range(k):
                    copy_r[sample, t, x] = R[x]
                t += 1
    return copy_v, copy_r


@kernel(overloads="f64[1], i64[1]*3, i64[2], f64[1], i64", cache=True, parallel=True, nogil=True)
def copy_backward_tables(flat, block_start, block_haps, block_bins, rows, penalties, samples):
    """Exact per-copy backward maxima ``bwd_V[s, t]`` and per-founder maxima ``bwd_R[s, t, x]``."""
    k = rows.shape[0]
    first, second = pair_lists(np.ones(k, np.bool_))
    n = len(first)
    widest = widest_block(block_bins)
    total = 0
    for block in range(len(block_bins)):
        total += block_bins[block]
    bwd_v = np.full((samples, total), -np.inf, dtype=np.float64)
    bwd_r = np.full((samples, total, k), -np.inf, dtype=np.float64)
    if total == 0 or k == 0 or samples == 0:
        return bwd_v, bwd_r
    n_blocks = len(block_start)
    for sample in prange(samples):
        scores = np.empty(n, np.float64)
        R = np.empty(k, np.float64)
        Rn = np.empty(k, np.float64)
        gathered = np.empty((widest, n), np.float64)
        t = total - 1
        for rev_b in range(n_blocks):
            block = n_blocks - 1 - rev_b
            haps, bins = block_haps[block], block_bins[block]
            base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
            _gather_states(flat, base, haps, bins, rows, first, second, block, gathered)
            for rev_m in range(bins):
                marker = bins - 1 - rev_m
                if t == total - 1:
                    _start(scores, n, gathered, marker)
                    founder_maxima(scores, R)
                else:
                    _advance_copies(scores, gathered, marker, penalties[t + 1], R, Rn)
                    R, Rn = Rn, R
                bwd_v[sample, t] = max_range(R, 0, k, -np.inf)
                for x in range(k):
                    bwd_r[sample, t, x] = R[x]
                t -= 1
    return bwd_v, bwd_r


@kernel(overloads="f64[1], i64[1]*3, i64[2], f64[1], i64[1]", cache=True, parallel=True, nogil=True)
def scores_and_uses_samples(flat, block_start, block_haps, block_bins, rows, penalties, sample_ids):
    """Exact (V_s, uses) matching ``scores_and_uses`` restricted to ``sample_ids``."""
    k = rows.shape[0]
    first, second = pair_lists(np.ones(k, np.bool_))
    n_states = len(first)
    total = 0
    for block in range(len(block_bins)):
        total += block_bins[block]
    m = len(sample_ids)
    result = np.full(m, -np.inf)
    uses = np.zeros((m, k), dtype=np.bool_)
    if total == 0 or k == 0 or m == 0:
        return result, uses
    if k <= 64:
        for pos in prange(m):
            sample = sample_ids[pos]
            offsets = np.empty(n_states, np.int64)
            scores = np.empty(n_states, np.float64)
            mask = np.empty(n_states, np.uint64)
            R = np.empty(k, np.float64)
            R_mask = np.empty(k, np.uint64)
            R_idx = np.empty(k, np.int64)
            Rn = np.empty(k, np.float64)
            Rn_mask = np.empty(k, np.uint64)
            Rn_idx = np.empty(k, np.int64)
            t = 0
            for block in range(len(block_start)):
                haps, bins = block_haps[block], block_bins[block]
                base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
                for z in range(n_states):
                    offsets[z] = base + pair_index(rows[first[z], block], rows[second[z], block]) * bins
                for marker in range(bins):
                    if t == 0:
                        for x in range(k):
                            R[x] = -np.inf
                            R_mask[x] = np.uint64(0)
                            R_idx[x] = -1
                        q = 0
                        for a in range(k):
                            bit_a = np.uint64(1) << np.uint64(a)
                            for d in range(k - a):
                                z = q + d
                                b = a + d
                                val = flat[offsets[z] + marker]
                                m_val = bit_a | (np.uint64(1) << np.uint64(b))
                                scores[z] = val
                                mask[z] = m_val
                                if R_idx[a] < 0 or val > R[a]:
                                    R[a] = val
                                    R_mask[a] = m_val
                                    R_idx[a] = z
                                if d > 0 and (R_idx[b] < 0 or val > R[b]):
                                    R[b] = val
                                    R_mask[b] = m_val
                                    R_idx[b] = z
                            q += k - a
                    else:
                        G = -np.inf
                        G_mask = np.uint64(0)
                        G_idx = n_states
                        for x in range(k):
                            rx = R[x]
                            if rx > G or (rx == G and R_idx[x] < G_idx):
                                G = rx
                                G_mask = R_mask[x]
                                G_idx = R_idx[x]
                        cost = penalties[t]
                        both = G - 2.0 * cost
                        for x in range(k):
                            Rn[x] = -np.inf
                            Rn_mask[x] = np.uint64(0)
                            Rn_idx[x] = -1
                        q = 0
                        for a in range(k):
                            ra = R[a]
                            rma = R_mask[a]
                            ria = R_idx[a]
                            bit_a = np.uint64(1) << np.uint64(a)
                            for d in range(k - a):
                                z = q + d
                                b = a + d
                                stay = scores[z]
                                rb = R[b]
                                held = ra if ra >= rb else rb
                                one = held - cost
                                top = stay
                                if one > top:
                                    top = one
                                if both > top:
                                    top = both
                                if stay >= top:
                                    pm = mask[z]
                                elif one >= top:
                                    if ra > rb:
                                        pm = rma
                                    elif rb > ra:
                                        pm = R_mask[b]
                                    else:
                                        pm = rma if ria <= R_idx[b] else R_mask[b]
                                else:
                                    pm = G_mask
                                val = top + flat[offsets[z] + marker]
                                m_val = pm | bit_a | (np.uint64(1) << np.uint64(b))
                                scores[z] = val
                                mask[z] = m_val
                                if Rn_idx[a] < 0 or val > Rn[a]:
                                    Rn[a] = val
                                    Rn_mask[a] = m_val
                                    Rn_idx[a] = z
                                if d > 0 and (Rn_idx[b] < 0 or val > Rn[b]):
                                    Rn[b] = val
                                    Rn_mask[b] = m_val
                                    Rn_idx[b] = z
                            q += k - a
                        R, Rn = Rn, R
                        R_mask, Rn_mask = Rn_mask, R_mask
                        R_idx, Rn_idx = Rn_idx, R_idx
                    t += 1
            best = -np.inf
            best_mask = np.uint64(0)
            best_idx = n_states
            for x in range(k):
                rx = R[x]
                if rx > best or (rx == best and R_idx[x] < best_idx):
                    best = rx
                    best_mask = R_mask[x]
                    best_idx = R_idx[x]
            result[pos] = best
            for x in range(k):
                if (best_mask >> np.uint64(x)) & np.uint64(1):
                    uses[pos, x] = True
        return result, uses

    # K > 64 fallback: run scores_and_uses on full sample range and slice.
    full_s, full_u = scores_and_uses(flat, block_start, block_haps, block_bins, rows, penalties, int(np.max(sample_ids)) + 1)
    for pos in range(m):
        s_i = sample_ids[pos]
        result[pos] = full_s[s_i]
        for x in range(k):
            uses[pos, x] = full_u[s_i, x]
    return result, uses


@kernel(overloads=overloads_for(__name__, "minimum_switches"), cache=True, parallel=True, nogil=True)
def minimum_switches(flat, block_start, block_haps, block_bins, rows, penalties, samples):
    """Minimum number of copy changes among score-optimal paths, per sample (D06-11).

    Adds a scale-consistent infinitesimal Lagrangian tie-break ``eps = 2^-38 * max(1, |V_s|)``
    per copy change (well above float64 ULP noise, far below the join_ll quantum) so +/- 1 ULP
    rounding drift never flips the reported switch count while genuine score differences always win.
    """
    k = len(rows)
    first, second = pair_lists(np.ones(k, np.bool_))
    n = len(first)
    widest = widest_block(block_bins)
    total_bins = 0
    for block in range(len(block_bins)):
        total_bins += block_bins[block]
    result = np.zeros(samples, np.int64)
    if total_bins == 0 or n == 0:
        return result
    inf_cnt = np.iinfo(np.int64).max
    for sample in prange(samples):
        best_of = np.empty(k, np.float64)
        fewest_of = np.empty(k, np.int64)
        next_best_of = np.empty(k, np.float64)
        next_fewest_of = np.empty(k, np.int64)
        values = np.empty(n, np.float64)
        counts = np.empty(n, np.int64)
        gathered = np.empty((widest, n), np.float64)
        raw_best = score_sample(
            flat, block_start, block_haps, block_bins, rows, first, second, penalties, sample, gathered
        )
        if not np.isfinite(raw_best):
            result[sample] = 0
            continue
        scale = 1.0 if abs(raw_best) < 1.0 else abs(raw_best)
        # 2^-38 (~3.64e-12): ~16,000 float64 ULPs above rounding noise, far below join_ll quantum.
        eps = (2.0**-38) * scale
        best = -np.inf
        fewest = inf_cnt
        t = 0
        for block in range(len(block_start)):
            haps, bins = block_haps[block], block_bins[block]
            _gather_states(
                flat,
                block_start[block] + sample * (haps * (haps + 1) // 2) * bins,
                haps,
                bins,
                rows,
                first,
                second,
                block,
                gathered,
            )
            for marker in range(bins):
                if t == 0:
                    for x in range(k):
                        best_of[x] = -np.inf
                        fewest_of[x] = inf_cnt
                    best = -np.inf
                    fewest = inf_cnt
                    q = 0
                    for a in range(k):
                        ba = -np.inf
                        for d in range(k - a):
                            z = q + d
                            b = a + d
                            v = gathered[marker, z]
                            values[z] = v
                            counts[z] = 0
                            if v > ba:
                                ba = v
                            if d > 0 and v > best_of[b]:
                                best_of[b] = v
                                fewest_of[b] = 0
                        if ba > best_of[a]:
                            best_of[a] = ba
                            fewest_of[a] = 0
                        if best_of[a] > best:
                            best = best_of[a]
                            fewest = 0
                        q += k - a
                else:
                    charge = penalties[t] + eps
                    both_v = best - 2.0 * charge
                    both_c = fewest + 2
                    for x in range(k):
                        best_of[x] -= charge
                        fewest_of[x] += 1
                        next_best_of[x] = -np.inf
                        next_fewest_of[x] = inf_cnt
                    next_best = -np.inf
                    next_fewest = inf_cnt
                    q = 0
                    for a in range(k):
                        ba_in = best_of[a]
                        fa_in = fewest_of[a]
                        nba = next_best_of[a]
                        nfa = next_fewest_of[a]
                        for d in range(k - a):
                            z = q + d
                            b = a + d
                            val = values[z]
                            cnt = counts[z]
                            if ba_in >= val and (ba_in > val or fa_in < cnt):
                                val = ba_in
                                cnt = fa_in
                            if d > 0:
                                bb_in = best_of[b]
                                fb_in = fewest_of[b]
                                if bb_in >= val and (bb_in > val or fb_in < cnt):
                                    val = bb_in
                                    cnt = fb_in
                            if both_v >= val and (both_v > val or both_c < cnt):
                                val = both_v
                                cnt = both_c
                            val += gathered[marker, z]
                            values[z] = val
                            counts[z] = cnt
                            if val >= nba and (val > nba or cnt < nfa):
                                nba = val
                                nfa = cnt
                            if d > 0:
                                nbb = next_best_of[b]
                                if val >= nbb and (val > nbb or cnt < next_fewest_of[b]):
                                    next_best_of[b] = val
                                    next_fewest_of[b] = cnt
                        next_best_of[a] = nba
                        next_fewest_of[a] = nfa
                        if nba >= next_best and (nba > next_best or nfa < next_fewest):
                            next_best = nba
                            next_fewest = nfa
                        q += k - a
                    best_of, next_best_of = next_best_of, best_of
                    fewest_of, next_fewest_of = next_fewest_of, fewest_of
                    best = next_best
                    fewest = next_fewest
                t += 1
        tol = 0.5 * eps
        minimum = inf_cnt
        for state in range(n):
            if values[state] >= best - tol:
                c_st = counts[state]
                if c_st < minimum:
                    minimum = c_st
        result[sample] = minimum
    return result


__all__ = [
    "pair_lists",
    "widest_block",
    "record_covers",
    "forward",
    "score_sample",
    "score_samples",
    "score_removals",
    "scores_and_uses",
    "paint",
    "paint_both",
    "posterior_paint_dense",
    "posterior_tiles",
    "posterior_painting",
    "column_sums",
    "panel_scores",
    "painting",
    "painting_both",
    "minimum_switches",
]
