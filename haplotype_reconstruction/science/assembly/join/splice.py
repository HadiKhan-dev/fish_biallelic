"""Exact scores of all two-founder suffix exchanges from boundary messages.

The unchanged panel supplies a forward prefix F_b and a backward suffix G_b at every
block boundary b. G_b includes the switch into the suffix. Swapping founders a and c
only relabels suffix states, so the exchanged panel scores max_q F_b(q) + G_b(pi(q)),
where pi transposes a and c in the unordered state q.

Only 2K-2 states move under a transposition. :func:`pair_segments.interval_values`
finds the exact best fixed state avoiding {a, c} for all pairs in O(K^2) total time
(without sorting), combining with the unchanged (a, c) pair state, and the 2K-2 moved
terms take O(K) per active pair. All exchanges therefore cost O(S bins K^2 + S blocks K^3)
(or O(S bins K^2 + S blocks |wanted| K^2) when restricted to pairs touching ``wanted``
slots during seed refits). :func:`score_splice_totals` accumulates totals across samples
in exact sample order 0..S-1 inside a bounded buffer (O(B K^2) working RAM). Prefix and
suffix sums use different addition orders from a full forward scan; they represent the
same objective in float64.

Owns: the exact splice score table, totals, and selected-column kernels.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj19.
Invariant: The table preserves the original splice state order; the selected move is rescored by the caller.
Hot compiled loops remain whole to preserve the recurrence and its arithmetic update order.
"""

from __future__ import annotations

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel

from ..pairs import finish_transition, founder_maxima, splice_column
from .emissions import as_penalties
from .kernels import overloads_for
from .objective import _advance_copies, _gather_states, _start, max_range, pair_lists, widest_block
from .pair_segments import interval_values

# Cap on the temporary (chunk, B - 1, K(K - 1)/2) sample buffer in score_splice_totals so
# totals stay O(B K^2) RAM and accumulate in exact, thread-independent sample order 0..S-1.
_SPLICE_BUFFER_BYTES = 16 << 20


def pair_column(founders: int, first: int, second: int) -> int:
    """Splice table column of a strict first < second pair."""
    return splice_column(first, second, founders)


def _wanted_mask(founders: int, wanted) -> np.ndarray:
    """Normalise a ``None`` / ``bool[K]`` / index-iterable slot filter to contiguous writable ``bool[K]``."""
    if wanted is None:
        return np.ones(founders, dtype=np.bool_)
    arr = np.asarray(wanted)
    if arr.dtype == np.bool_:
        if arr.shape != (founders,):
            raise ValueError(f"wanted mask shape {arr.shape} does not match founders {founders}")
        if arr.flags.c_contiguous and arr.flags.writeable:
            return arr
        return np.array(arr, dtype=np.bool_, order="C", copy=True)
    mask = np.zeros(founders, dtype=np.bool_)
    for idx in wanted:
        if isinstance(idx, (bool, np.bool_)):
            raise TypeError("wanted indices must be integers, not booleans")
        mask[int(idx)] = True
    return mask


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _splice_pair_tables(founders):
    """Build unordered state pairs, symmetric index matrix, and strict int64 splice pairs (qa < qb)."""
    first, second = pair_lists(np.ones(founders, np.bool_))
    states = len(first)
    index = np.empty((founders, founders), np.int64)
    for state in range(states):
        index[first[state], second[state]] = state
        index[second[state], first[state]] = state
    n_pairs = np.int64(founders) * np.int64(founders - 1) // np.int64(2)
    qa = np.empty(n_pairs, np.int64)
    qb = np.empty(n_pairs, np.int64)
    col = np.int64(0)
    for a in range(founders):
        for b in range(a + 1, founders):
            qa[col] = a
            qb[col] = b
            col += 1
    return first, second, index, qa, qb


@kernel(overloads=overloads_for(__name__, "_junction_scores"), cache=True, nogil=True)
def _junction_scores(prefix, suffix, first, second, index, qa, qb, wanted, terms, fixed, output):
    """Score every active founder transposition at one sample's boundary in O(K^2 + |wanted| K^2)."""
    founders = len(index)
    if founders < 2:
        return
    states = len(first)
    for state in range(states):
        terms[state] = prefix[state] + suffix[state]
    interval_values(terms, first, second, qa, qb, fixed)
    column = np.int64(0)
    for a in range(founders):
        wa = wanted[a]
        for b in range(a + 1, founders):
            if wa or wanted[b]:
                best = max(fixed[column], terms[index[a, b]])
                best = max(best, prefix[index[a, a]] + suffix[index[b, b]])
                best = max(best, prefix[index[b, b]] + suffix[index[a, a]])
                for other in range(founders):
                    if other != a and other != b:
                        best = max(best, prefix[index[a, other]] + suffix[index[b, other]])
                        best = max(best, prefix[index[b, other]] + suffix[index[a, other]])
                output[column] = best
            else:
                output[column] = -np.inf
            column += 1


@kernel(
    overloads=(
        "f64[1], i64[1]*4, i64[2], f64[1], i64, i64, i64[1]*2, i64[2], i64[1]*2,"
        " b[1], f64[2], f64[1]*2, f64[2], f64[1]*2, f64, b, f64[2]"
    ),
    cache=True,
    nogil=True,
)
def _score_splices_sample(
    flat,
    block_start,
    block_haps,
    block_bins,
    block_offsets,
    rows,
    penalties,
    total_bins,
    sample,
    first,
    second,
    index,
    qa,
    qb,
    wanted,
    prefixes,
    current,
    suffix,
    gathered,
    terms,
    fixed,
    g_last,
    use_g_last,
    out,
):
    """Compute exact suffix-exchange scores ``out[B - 1, K(K - 1)/2]`` for one sample."""
    founders, blocks = rows.shape
    n_cuts = blocks - 1
    n_pairs = len(qa)
    if n_cuts <= 0 or n_pairs <= 0:
        return
    if total_bins == 0:
        for cut in range(n_cuts):
            for col in range(n_pairs):
                out[cut, col] = -np.inf
        return
    states = len(first)
    for state in range(states):
        current[state] = 0.0
    started = False
    maxima, following = np.empty(founders), np.empty(founders)
    for block in range(n_cuts):
        haps, bins = block_haps[block], block_bins[block]
        if bins > 0:
            base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
            _gather_states(flat, base, haps, bins, rows, first, second, block, gathered)
            t0 = block_offsets[block]
            for marker in range(bins):
                if started:
                    _advance_copies(current, gathered, marker, penalties[t0 + marker], maxima, following)
                    maxima, following = following, maxima
                else:
                    _start(current, states, gathered, marker)
                    founder_maxima(current, maxima)
                    started = True
        for state in range(states):
            prefixes[block, state] = current[state]
    # suffix: the programme from a bin's emissions to the end, maxima its founder maxima; closed: suffix with the edge
    # entering its first bin crossed, which the junctions read (0 while no bin has been passed).
    closed = np.zeros(states)
    started = False
    for block in range(blocks - 1, 0, -1):
        haps, bins = block_haps[block], block_bins[block]
        if bins > 0:
            base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
            _gather_states(flat, base, haps, bins, rows, first, second, block, gathered)
            t0 = block_offsets[block]
            for marker in range(bins - 1, -1, -1):
                if started:
                    _advance_copies(suffix, gathered, marker, penalties[t0 + marker + 1], maxima, following)
                    maxima, following = following, maxima
                else:
                    _start(suffix, states, gathered, marker)
                    founder_maxima(suffix, maxima)
                    started = True
            for state in range(states):
                closed[state] = suffix[state]
            if t0 > 0:
                finish_transition(closed, penalties[t0], maxima)
        cut = block - 1
        offset_b = block_offsets[block]
        if offset_b == 0:
            # All blocks 0..block-1 have zero bins: swapping on block..B-1 leaves the panel unchanged.
            fill_val = g_last if use_g_last else max_range(closed, 0, states, -np.inf)
            for col in range(n_pairs):
                out[cut, col] = fill_val if (wanted[qa[col]] or wanted[qb[col]]) else -np.inf
        elif offset_b == total_bins:
            # All blocks block..B-1 have zero bins: no emitted bins are swapped.
            fill_val = g_last if use_g_last else max_range(prefixes[cut], 0, states, -np.inf)
            for col in range(n_pairs):
                out[cut, col] = fill_val if (wanted[qa[col]] or wanted[qb[col]]) else -np.inf
        else:
            _junction_scores(prefixes[cut], closed, first, second, index, qa, qb, wanted, terms, fixed, out[cut])


@kernel(overloads=overloads_for(__name__, "score_splices"), cache=True, parallel=True, nogil=True)
def score_splices(flat, block_start, block_haps, block_bins, block_offsets, rows, penalties, samples):
    """Per-sample score of every suffix exchange: (S, B-1, K(K-1)/2).

    Boundary index b-1 exchanges rows on blocks b..B-1; pair columns follow
    pair_column. ``penalties`` is float64[T] per-edge switch penalties
    (``penalties[t]`` for edge ``(t - 1) -> t``); ``block_offsets`` is int64[B]
    global first bin of each block. Rows retain their slots, including duplicates
    during seed refits. The caller performs the ordinary admissibility checks
    before using a move.
    """
    founders, blocks = rows.shape
    n_cuts = blocks - 1 if blocks > 1 else 0
    n_pairs = founders * (founders - 1) // 2 if founders >= 2 else 0
    output = np.empty((samples, n_cuts, n_pairs), np.float64)
    if samples == 0 or n_cuts == 0 or n_pairs == 0:
        return output
    total_bins = np.int64(0)
    for b in range(blocks):
        total_bins += block_bins[b]
    if total_bins == 0:
        output[:, :, :] = -np.inf
        return output
    first, second, index, qa, qb = _splice_pair_tables(founders)
    states = len(first)
    wanted = np.ones(founders, np.bool_)
    widest = widest_block(block_bins)
    for sample in prange(samples):
        prefixes = np.empty((n_cuts, states), np.float64)
        current = np.empty(states, np.float64)
        suffix = np.empty(states, np.float64)
        gathered = np.empty((widest, states), np.float64)
        terms = np.empty(states, np.float64)
        fixed = np.empty(n_pairs, np.float64)
        _score_splices_sample(
            flat,
            block_start,
            block_haps,
            block_bins,
            block_offsets,
            rows,
            penalties,
            total_bins,
            np.int64(sample),
            first,
            second,
            index,
            qa,
            qb,
            wanted,
            prefixes,
            current,
            suffix,
            gathered,
            terms,
            fixed,
            0.0,
            np.bool_(False),
            output[sample],
        )
    return output


@kernel(overloads=overloads_for(__name__, "score_splice_totals"), cache=True, parallel=True, nogil=True)
def score_splice_totals(
    flat, block_start, block_haps, block_bins, block_offsets, rows, penalties, g_last, use_g_last, total_bins, samples, wanted
):
    """Exact sample-order sum of every active suffix exchange: (B-1, K(K-1)/2).

    Streams samples in chunks capped at ``_SPLICE_BUFFER_BYTES`` (at least 1 sample per chunk,
    so working RAM is O(B K^2)) and accumulates in exact sample order 0..S-1 (thread-invariant).
    """
    founders, blocks = rows.shape
    n_cuts = blocks - 1 if blocks > 1 else 0
    n_pairs = founders * (founders - 1) // 2 if founders >= 2 else 0
    totals = np.zeros((n_cuts, n_pairs), np.float64)
    if samples == 0 or n_cuts == 0 or n_pairs == 0:
        return totals
    if total_bins == 0:
        totals[:, :] = -np.inf
        return totals
    first, second, index, qa, qb = _splice_pair_tables(founders)
    states = len(first)
    widest = widest_block(block_bins)
    row_bytes = np.int64(8) * np.int64(n_cuts) * np.int64(n_pairs)
    chunk = _SPLICE_BUFFER_BYTES // row_bytes if row_bytes > 0 else samples
    if chunk < 1:
        chunk = 1
    if chunk > samples:
        chunk = samples
    buf = np.empty((chunk, n_cuts, n_pairs), np.float64)
    for s0 in range(0, samples, chunk):
        s1 = s0 + chunk
        if s1 > samples:
            s1 = samples
        n_s = s1 - s0
        for ls in prange(n_s):
            sample = np.int64(s0 + ls)
            prefixes = np.empty((n_cuts, states), np.float64)
            current = np.empty(states, np.float64)
            suffix = np.empty(states, np.float64)
            gathered = np.empty((widest, states), np.float64)
            terms = np.empty(states, np.float64)
            fixed = np.empty(n_pairs, np.float64)
            gl = g_last[sample] if use_g_last else 0.0
            _score_splices_sample(
                flat,
                block_start,
                block_haps,
                block_bins,
                block_offsets,
                rows,
                penalties,
                total_bins,
                sample,
                first,
                second,
                index,
                qa,
                qb,
                wanted,
                prefixes,
                current,
                suffix,
                gathered,
                terms,
                fixed,
                gl,
                np.bool_(use_g_last),
                buf[ls],
            )
        total_cols = np.int64(n_cuts) * np.int64(n_pairs)
        for flat_idx in prange(total_cols):
            cut = flat_idx // n_pairs
            col = flat_idx % n_pairs
            acc = totals[cut, col]
            for ls in range(n_s):
                acc += buf[ls, cut, col]
            totals[cut, col] = acc
    return totals


@kernel(overloads=overloads_for(__name__, "score_splice_selected"), cache=True, parallel=True, nogil=True)
def score_splice_selected(
    flat,
    block_start,
    block_haps,
    block_bins,
    block_offsets,
    rows,
    penalties,
    g_last,
    use_g_last,
    total_bins,
    samples,
    keep_cuts,
    keep_cols,
    wanted,
):
    """Per-sample exact scores for selected ``(cut, col)`` suffix exchanges: (S, len(keep_cuts))."""
    founders, blocks = rows.shape
    count = len(keep_cuts)
    out = np.empty((samples, count), np.float64)
    if samples == 0 or count == 0:
        return out
    n_cuts = blocks - 1 if blocks > 1 else 0
    n_pairs = founders * (founders - 1) // 2 if founders >= 2 else 0
    if total_bins == 0 or n_cuts == 0 or n_pairs == 0:
        out[:, :] = -np.inf
        return out
    first, second, index, qa, qb = _splice_pair_tables(founders)
    states = len(first)
    widest = widest_block(block_bins)
    for sample in prange(samples):
        s_idx = np.int64(sample)
        prefixes = np.empty((n_cuts, states), np.float64)
        current = np.empty(states, np.float64)
        suffix = np.empty(states, np.float64)
        gathered = np.empty((widest, states), np.float64)
        terms = np.empty(states, np.float64)
        fixed = np.empty(n_pairs, np.float64)
        sample_buf = np.empty((n_cuts, n_pairs), np.float64)
        gl = g_last[s_idx] if use_g_last else 0.0
        _score_splices_sample(
            flat,
            block_start,
            block_haps,
            block_bins,
            block_offsets,
            rows,
            penalties,
            total_bins,
            s_idx,
            first,
            second,
            index,
            qa,
            qb,
            wanted,
            prefixes,
            current,
            suffix,
            gathered,
            terms,
            fixed,
            gl,
            np.bool_(use_g_last),
            sample_buf,
        )
        for j in range(count):
            out[sample, j] = sample_buf[keep_cuts[j], keep_cols[j]]
    return out


@kernel(overloads=overloads_for(__name__, "fill_splice_sample"), cache=True, nogil=True)
def fill_splice_sample(
    sample,
    flat,
    block_start,
    block_haps,
    block_bins,
    block_offsets,
    rows,
    penalties,
    total_bins,
    g_last,
    first,
    second,
    index,
    qa,
    qb,
    wanted,
    splice_table,
    widest,
    result,
):
    """Fill requested ``splice_table[f, g, t] >= 0`` columns of ``result[sample]`` with exact splice scores."""
    founders, blocks = rows.shape
    n_cuts = blocks - 1 if blocks > 1 else 0
    n_pairs = len(qa)
    if founders < 2 or blocks <= 0:
        return
    if total_bins == 0:
        for f in range(founders):
            for g in range(f + 1, founders):
                for t in range(blocks):
                    dst = splice_table[f, g, t]
                    if dst >= 0:
                        result[sample, dst] = -np.inf
        return
    if n_cuts > 0:
        states = len(first)
        prefixes = np.empty((n_cuts, states), np.float64)
        current = np.empty(states, np.float64)
        suffix = np.empty(states, np.float64)
        gathered = np.empty((widest, states), np.float64)
        terms = np.empty(states, np.float64)
        fixed = np.empty(n_pairs, np.float64)
        sample_buf = np.empty((n_cuts, n_pairs), np.float64)
        _score_splices_sample(
            flat,
            block_start,
            block_haps,
            block_bins,
            block_offsets,
            rows,
            penalties,
            total_bins,
            sample,
            first,
            second,
            index,
            qa,
            qb,
            wanted,
            prefixes,
            current,
            suffix,
            gathered,
            terms,
            fixed,
            g_last,
            np.bool_(True),
            sample_buf,
        )
        col = np.int64(0)
        for f in range(founders):
            for g in range(f + 1, founders):
                dst0 = splice_table[f, g, 0]
                if dst0 >= 0:
                    result[sample, dst0] = g_last if (wanted[f] or wanted[g]) else -np.inf
                for t in range(1, blocks):
                    dst = splice_table[f, g, t]
                    if dst >= 0:
                        result[sample, dst] = sample_buf[t - 1, col]
                col += 1
    else:
        for f in range(founders):
            for g in range(f + 1, founders):
                dst0 = splice_table[f, g, 0]
                if dst0 >= 0:
                    result[sample, dst0] = g_last if (wanted[f] or wanted[g]) else -np.inf


def splice_scores(layout, rows, penalty):
    """All per-sample suffix-exchange scores ``(S, B - 1, K(K - 1)/2)`` for one panel."""
    penalties = as_penalties(penalty, layout.total_bins)
    offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    return score_splices(
        *layout.arrays(), offsets, np.ascontiguousarray(rows, np.int64), penalties, int(layout.samples)
    )


def splice_totals(layout, rows, penalty, *, g_last=None, wanted=None):
    """Exact sample-order sum ``(B - 1, K(K - 1)/2)`` of active suffix exchanges in O(B K^2) RAM."""
    rows_arr = np.ascontiguousarray(rows, dtype=np.int64)
    total_bins = int(layout.total_bins)
    penalties = as_penalties(penalty, total_bins)
    offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    use_gl = g_last is not None and total_bins > 0
    gl_arr = np.ascontiguousarray(g_last, dtype=np.float64) if use_gl else np.empty(0, dtype=np.float64)
    mask = _wanted_mask(rows_arr.shape[0], wanted)
    return score_splice_totals(
        *layout.arrays(), offsets, rows_arr, penalties, gl_arr, use_gl, total_bins, int(layout.samples), mask
    )


def splice_scores_selected(layout, rows, penalty, keep_cuts, keep_cols, *, g_last=None, wanted=None):
    """Per-sample exact scores ``(S, len(keep_cuts))`` for the requested ``(cut, col)`` pairs."""
    rows_arr = np.ascontiguousarray(rows, dtype=np.int64)
    total_bins = int(layout.total_bins)
    penalties = as_penalties(penalty, total_bins)
    offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    use_gl = g_last is not None and total_bins > 0
    gl_arr = np.ascontiguousarray(g_last, dtype=np.float64) if use_gl else np.empty(0, dtype=np.float64)
    cuts = np.ascontiguousarray(keep_cuts, dtype=np.int64)
    cols = np.ascontiguousarray(keep_cols, dtype=np.int64)
    mask = _wanted_mask(rows_arr.shape[0], wanted)
    return score_splice_selected(
        *layout.arrays(), offsets, rows_arr, penalties, gl_arr, use_gl, total_bins, int(layout.samples), cuts, cols, mask
    )


__all__ = [
    "fill_splice_sample",
    "pair_column",
    "score_splice_selected",
    "score_splice_totals",
    "score_splices",
    "splice_scores",
    "splice_scores_selected",
    "splice_totals",
]
