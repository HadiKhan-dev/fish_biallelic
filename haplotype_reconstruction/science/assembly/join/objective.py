"""The join objective: one Viterbi recursion over unordered pairs of panel paths.

For a panel of K founder paths (``rows[f, j]`` = the local row of block j that path f copies) and
the binned emissions e of :class:`.emissions.EmissionLayout`, sample s scores

    V_s(P) = max over state sequences z_1 .. z_T of sum_t e_s(z_t, t) - sum_{t >= 2: z_t != z_(t-1)} penalties[t],

a state being an unordered pair {a, c} of panel paths (its emission at bin t of block j is the
layout's value for the local rows (rows[a, j], rows[c, j])). The recursion per bin is

    S_t(z) = max(S_(t-1)(z), max_z' S_(t-1)(z') - penalties[t]) + e(z, t),   V_s = max_z S_T(z).

Unphased emissions and state-independent per-edge penalties make the ordered states (a, c) and (c, a) carry equal
scores at every bin, so the K(K + 1)/2 pairs a <= c (in the order (0, 0), (0, 1), .., (K-1, K-1))
carry the programme. Tie rules (they define the painting traceback): the switch source is the
first maximiser of S_(t-1) in pair order, and a state stays when stay >= switch.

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

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.core.numerics import max_range

from ..pairs import state_pairs
from .emissions import as_penalties, pair_index
from .kernels import overloads_for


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
    """The recursion's step: S_t(z) = max(S_(t-1)(z), switch_base) + e(z, t) for the n states
    (switch_base = max_z' S_(t-1)(z') - penalty); returns max_z S_t(z)."""
    for z in range(n):
        stay = scores[z]
        scores[z] = (stay if stay > switch_base else switch_base) + gathered[marker, z]
    return max_range(scores, 0, n, -np.inf)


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
    and pairs (record_covers). out[T - 1] = V_s.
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


@kernel(overloads=overloads_for(__name__, "score_samples"), cache=True, parallel=True, nogil=True)
def score_samples(flat, block_start, block_haps, block_bins, rows, penalties, sample_ids):
    """V_s of the panel ``rows`` (int64[K, n]) for the samples ``sample_ids`` (float64, in that
    order; emissions: an EmissionLayout's arrays; penalties: float64[T] per-edge switch costs)."""
    k = rows.shape[0]
    first, second = pair_lists(np.ones(k, np.bool_))
    n = len(first)
    widest = widest_block(block_bins)
    result = np.empty(len(sample_ids), dtype=np.float64)
    for position in prange(len(sample_ids)):
        sample = sample_ids[position]
        scores = np.empty(n)
        gathered = np.empty((widest, n))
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
                    best = _advance(scores, n, gathered, marker, best - penalties[t])
                t += 1
        result[position] = best
    return result


@kernel(overloads=overloads_for(__name__, "paint"), cache=True, parallel=True, nogil=True)
def paint(flat, block_start, block_haps, block_bins, rows, penalties, start, stop, relative, reverse=False):
    """Viterbi paintings of samples start .. stop - 1: per bin the state a * K + c (a <= c) of the
    maximising sequence (the traceback of :func:`forward`'s recursion; same values). Tie rules within
    the band b = relative x max(1, |the bin's best score|) (relative 0 uses exact comparisons): the switch source
    is the first state in pair order within b of the maximum, a state stays
    when stay >= switch - b, the last bin's state is the first within b of the maximum. The recursion's
    values stay exact maxima; a traceback choice inside the band costs the painted sequence at most b,
    and near-equal sequences (equal scores reached through different summation orders, which a tiny
    input perturbation reorders) are painted by the content rule (stay, then the lower pair, the panel
    being in canonical order; under the convention reversal ``reverse`` the last state in pair order
    instead of the first, "stay" being a stated prior). int32[stop - start, total bins]."""
    k = rows.shape[0]
    first, second = pair_lists(np.ones(k, np.bool_))
    pairs = len(first)
    if pairs > 32767:
        raise ValueError("paint backpointer table requires at most 32767 pair states (K <= 255)")
    code = np.empty(pairs, np.int32)
    for z in range(pairs):
        code[z] = first[z] * k + second[z]
    total = 0
    for block in range(len(block_bins)):
        total += block_bins[block]
    sample_paths = np.zeros((stop - start, total), dtype=np.int32)
    if total == 0:
        return sample_paths
    widest = widest_block(block_bins)
    for position in prange(stop - start):
        sample = start + position
        current = np.empty(pairs, dtype=np.float64)
        # Every entry [t, z] for t >= 1 is overwritten before traceback; row 0 is never read.
        # pairs = K(K + 1)/2 <= 465 at K = 30 (and <= 32767 up to K = 255), so int16 is exact.
        backptrs = np.empty((total, pairs), dtype=np.int16)
        gathered = np.empty((widest, pairs))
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
                    for z in range(pairs):
                        current[z] = gathered[marker, z]
                else:
                    best = max_range(current, 0, pairs, -np.inf)
                    band = relative * max(1.0, abs(best))
                    source = 0
                    for y in range(pairs):
                        z = pairs - 1 - y if reverse else y
                        if current[z] >= best - band:
                            source = z
                            break
                    switch_base = best - penalties[t]
                    stay_thresh = switch_base - band
                    for z in range(pairs):
                        stay = current[z]
                        if stay >= stay_thresh:
                            backptrs[t, z] = np.int16(z)
                        else:
                            backptrs[t, z] = np.int16(source)
                        current[z] = (stay if stay > switch_base else switch_base) + gathered[marker, z]
                t += 1
        best = max_range(current, 0, pairs, -np.inf)
        band = relative * max(1.0, abs(best))
        state = 0
        for y in range(pairs):
            z = pairs - 1 - y if reverse else y
            if current[z] >= best - band:
                state = z
                break
        sample_paths[position, total - 1] = code[state]
        for t in range(total - 1, 0, -1):
            state = np.int64(backptrs[t, state])
            sample_paths[position, t - 1] = code[state]
    return sample_paths


@kernel(overloads=overloads_for(__name__, "paint_both"), cache=True, parallel=True, nogil=True)
def paint_both(flat, block_start, block_haps, block_bins, rows, penalties, start, stop, relative):
    """Viterbi paintings of samples start .. stop - 1 under both reverse=False and reverse=True in one forward pass.

    Returns ``(paths_fwd, paths_rev, differs)``, bit-identical to calling ``paint(..., False)`` and
    ``paint(..., True)`` separately. Samples without traceback ties allocate only one backpointer table
    and run only one traceback pass.
    """
    k = rows.shape[0]
    first, second = pair_lists(np.ones(k, np.bool_))
    pairs = len(first)
    if pairs > 32767:
        raise ValueError("paint backpointer table requires at most 32767 pair states (K <= 255)")
    code = np.empty(pairs, np.int32)
    for z in range(pairs):
        code[z] = first[z] * k + second[z]
    total = 0
    for block in range(len(block_bins)):
        total += block_bins[block]
    n_samples = stop - start
    paths_fwd = np.zeros((n_samples, total), dtype=np.int32)
    paths_rev = np.zeros((n_samples, total), dtype=np.int32)
    if total == 0 or n_samples == 0:
        return paths_fwd, paths_rev, False
    sample_diff = np.zeros(n_samples, dtype=np.bool_)
    widest = widest_block(block_bins)
    for position in prange(n_samples):
        sample = start + position
        current = np.empty(pairs, dtype=np.float64)
        back_fwd = np.empty((total, pairs), dtype=np.int16)
        back_rev = np.empty((1, 1), dtype=np.int16)
        has_rev_back = False
        gathered = np.empty((widest, pairs))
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
                    for z in range(pairs):
                        current[z] = gathered[marker, z]
                else:
                    best = max_range(current, 0, pairs, -np.inf)
                    band = relative * max(1.0, abs(best))
                    thresh = best - band
                    src_f = 0
                    for y in range(pairs):
                        if current[y] >= thresh:
                            src_f = y
                            break
                    src_r = 0
                    for y in range(pairs - 1, -1, -1):
                        if current[y] >= thresh:
                            src_r = y
                            break
                    switch_base = best - penalties[t]
                    stay_thresh = switch_base - band
                    if src_f != src_r and not has_rev_back:
                        any_switch = False
                        for z in range(pairs):
                            if not (current[z] >= stay_thresh):
                                any_switch = True
                                break
                        if any_switch:
                            back_rev = np.empty((total, pairs), dtype=np.int16)
                            for pt in range(1, t):
                                for z in range(pairs):
                                    back_rev[pt, z] = back_fwd[pt, z]
                            has_rev_back = True
                    if has_rev_back:
                        for z in range(pairs):
                            stay = current[z]
                            if stay >= stay_thresh:
                                back_fwd[t, z] = np.int16(z)
                                back_rev[t, z] = np.int16(z)
                            else:
                                back_fwd[t, z] = np.int16(src_f)
                                back_rev[t, z] = np.int16(src_r)
                            current[z] = (stay if stay > switch_base else switch_base) + gathered[marker, z]
                    else:
                        for z in range(pairs):
                            stay = current[z]
                            if stay >= stay_thresh:
                                back_fwd[t, z] = np.int16(z)
                            else:
                                back_fwd[t, z] = np.int16(src_f)
                            current[z] = (stay if stay > switch_base else switch_base) + gathered[marker, z]
                t += 1
        best = max_range(current, 0, pairs, -np.inf)
        band = relative * max(1.0, abs(best))
        thresh = best - band
        st_f = 0
        for y in range(pairs):
            if current[y] >= thresh:
                st_f = y
                break
        st_r = 0
        for y in range(pairs - 1, -1, -1):
            if current[y] >= thresh:
                st_r = y
                break
        state = st_f
        paths_fwd[position, total - 1] = code[state]
        for t in range(total - 1, 0, -1):
            state = np.int64(back_fwd[t, state])
            paths_fwd[position, t - 1] = code[state]
        if not has_rev_back and st_r == st_f:
            for t in range(total):
                paths_rev[position, t] = paths_fwd[position, t]
        else:
            state = st_r
            paths_rev[position, total - 1] = code[state]
            diff = paths_rev[position, total - 1] != paths_fwd[position, total - 1]
            for t in range(total - 1, 0, -1):
                state = np.int64(back_rev[t, state]) if has_rev_back else np.int64(back_fwd[t, state])
                c_r = code[state]
                paths_rev[position, t - 1] = c_r
                if c_r != paths_fwd[position, t - 1]:
                    diff = True
            if diff:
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


def painting(layout, rows, penalty, tensor_budget_mb, claim, reverse=False) -> np.ndarray:
    """The Viterbi paintings int32[S, total bins] of the panel ``rows`` at ``penalty``, in sample
    chunks whose back pointers (int16, bins x states per sample) fit ``tensor_budget_mb``;
    ``claim()`` re-reads the thread budget before each chunk. Traceback ties within the band of
    :func:`paint` (tie_rules ASSEMBLY_QUANTA["paint"] relative)."""
    from haplotype_reconstruction.core.ties import ASSEMBLY_QUANTA

    relative = float(ASSEMBLY_QUANTA["paint"][1])
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    penalties = as_penalties(penalty, layout.total_bins)
    k = rows.shape[0]
    samples, bins = layout.samples, layout.total_bins
    bytes_per_sample = max(1, k * (k + 1) // 2 * bins * 2)
    chunk = max(1, min(samples, int(tensor_budget_mb * 1024**2) // bytes_per_sample))
    result = np.empty((samples, bins), dtype=np.int32)
    for start in range(0, samples, chunk):
        stop = min(samples, start + chunk)
        claim()
        result[start:stop] = paint(*layout.arrays(), rows, penalties, start, stop, relative, bool(reverse))
    return result


def painting_both(layout, rows, penalty, tensor_budget_mb, claim) -> tuple[np.ndarray, np.ndarray, bool]:
    """Both reverse=False and reverse=True Viterbi paintings of ``rows`` in one forward pass, plus ``differs``."""
    from haplotype_reconstruction.core.ties import ASSEMBLY_QUANTA

    relative = float(ASSEMBLY_QUANTA["paint"][1])
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    penalties = as_penalties(penalty, layout.total_bins)
    k = rows.shape[0]
    samples, bins = layout.samples, layout.total_bins
    bytes_per_sample = max(1, k * (k + 1) // 2 * bins * 2)
    chunk = max(1, min(samples, int(tensor_budget_mb * 1024**2) // bytes_per_sample))
    fwd = np.empty((samples, bins), dtype=np.int32)
    rev = np.empty((samples, bins), dtype=np.int32)
    differs = False
    for start in range(0, samples, chunk):
        stop = min(samples, start + chunk)
        claim()
        p_f, p_r, chunk_diff = paint_both(*layout.arrays(), rows, penalties, start, stop, relative)
        fwd[start:stop] = p_f
        rev[start:stop] = p_r
        differs |= bool(chunk_diff)
    return fwd, rev, differs


@kernel(overloads=overloads_for(__name__, "minimum_switches"), cache=True, parallel=True, nogil=True)
def minimum_switches(flat, block_start, block_haps, block_bins, rows, penalties, samples):
    """Exact minimum state changes among score-optimal paths, per sample.

    The primary recurrence is the ordinary join score, without a traceback band. Counts
    break exact score ties only; the stored representative prior never changes its LL.
    """
    first, second = pair_lists(np.ones(len(rows), np.bool_))
    n = len(first)
    widest = widest_block(block_bins)
    result = np.zeros(samples, np.int64)
    for sample in prange(samples):
        values = np.zeros(n)
        counts = np.zeros(n, np.int64)
        gathered = np.empty((widest, n))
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
                    for state in range(n):
                        values[state] = gathered[marker, state]
                else:
                    best = -np.inf
                    fewest = np.iinfo(np.int64).max
                    for state in range(n):
                        if values[state] > best:
                            best, fewest = values[state], counts[state]
                        elif values[state] == best:
                            fewest = min(fewest, counts[state])
                    switch = best - penalties[t]
                    for state in range(n):
                        stay = values[state]
                        if switch > stay or (switch == stay and fewest + 1 < counts[state]):
                            values[state] = switch
                            counts[state] = fewest + 1
                        values[state] += gathered[marker, state]
                t += 1
        best = np.max(values)
        minimum = np.iinfo(np.int64).max
        for state in range(n):
            if values[state] == best:
                minimum = min(minimum, counts[state])
        result[sample] = minimum
    return result


__all__ = [
    "pair_lists",
    "widest_block",
    "record_covers",
    "forward",
    "score_samples",
    "paint",
    "paint_both",
    "column_sums",
    "panel_scores",
    "painting",
    "painting_both",
    "minimum_switches",
]
