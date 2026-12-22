"""Tier-1 proposal generators of the join's panel search.

A tier-1 sweep ranks same-count edits of the current panel by cheap scores and scores only the
top ones of each kind exactly (search.PanelSearch). The generators here:

* conditional fields (fixed painting): per path f and block row r, the change of the painted
  emissions when f takes row r (both copies of a homozygous state replaced once), plus the pair
  correction of a suffix exchange; they rank replace, local, onesided, splice and cycle edits;
* candidate novelty: per pool path c, sum_s max(score_s(c) - V_s(P), 0) with score_s(c) the
  mate-HMM score (one strand on c, the other on a panel path or c), scored exactly only where a
  block-restart bound leaves it open; candidates sharing a prefix reuse its DP rows;
* static replacement gains: exact all-replacement gains in the no-switch objective (pair
  reassignment allowed), streamed over the sorted pool with shared prefix sums;
* boundary votes of an exploratory (lower-penalty) painting and greedy / cycle permutations.

Ranking ties follow the canonical edit descriptions (-gain, then the integer description), and
every kernel reduces per sample in a fixed order, so proposals do not depend on thread counts.

Owns: tier-1 proposal generators and proxy truncation.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj15.
Invariant: Candidate kinds have fixed order; proposal budgets keep or drop whole tie classes.
Hot compiled loops remain whole to preserve the recurrence and its arithmetic update order.
"""

from __future__ import annotations

import math

import numba
import numpy as np
from numba import prange

from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.kernels import kernel

from .. import orders as tie_rules
from ..parameters import NOVELTY_TOLERANCE, SWAP_PASSES
from .certify import _sorted_rows, leading_shared
from .emissions import as_penalties, pair_index
from .kernels import overloads_for
from .objective import max_range, pair_lists


def _bind_wrapper(wrapper, dispatcher):
    """Expose live Numba dispatcher attributes on a thin Python wrapper (D06-36)."""
    wrapper.kernel_declaration = dispatcher.kernel_declaration
    wrapper.overloads = dispatcher.overloads
    wrapper.signatures = dispatcher.overloads.keys()
    wrapper.py_func = dispatcher.py_func


@kernel(overloads=overloads_for(__name__, "prefix_scores"), cache=True, parallel=True, nogil=True)
def prefix_scores(
    flat, block_start, block_haps, block_bins, block_offsets, local, candidates, order, common_prefix, penalties, samples
):
    """Per-sample scores of the candidates in ``order`` (one strand on the candidate, the other
    on a panel path or the candidate), the DP rows of a shared prefix reused; emissions: an
    EmissionLayout's arrays; ``block_offsets``: int64[B] first bin of each block; ``penalties``:
    float64[T] per-edge switch penalties."""
    m, blocks = candidates.shape
    k = len(local)
    result = np.empty((samples, m))
    starts = np.zeros(blocks + 1, np.bool_)
    for b in range(blocks):
        starts[b + 1] = starts[b] or block_bins[b] > 0
    if not starts[blocks]:
        result[:, :] = -np.inf
        return result
    largest = 0
    for block in range(blocks):
        largest = max(largest, block_haps[block])
    # Local pair addresses are invariant across samples, candidates sharing a cell,
    # and bins. Cache their integer offsets before the recurrence's hot mate loop.
    mate_offsets = np.empty((blocks, largest, k + 1), np.int64)
    for block in range(blocks):
        for candidate in range(block_haps[block]):
            for mate in range(k + 1):
                partner = local[mate, block] if mate < k else candidate
                mate_offsets[block, candidate, mate] = pair_index(candidate, partner) * block_bins[block]
    for sample in prange(samples):
        # The row after block b remains valid while that prefix is shared.
        prefix_dp = np.zeros((blocks + 1, k + 1))
        for index in range(m):
            candidate = order[index]
            for b in range(common_prefix[index], blocks):
                haps, bins = block_haps[b], block_bins[b]
                c = candidates[candidate, b]
                row = block_start[b] + sample * (haps * (haps + 1) // 2) * bins
                dp = prefix_dp[b + 1]
                dp[:] = prefix_dp[b]
                started = starts[b]
                t0 = block_offsets[b]
                for site in range(bins):
                    switch_base = max_range(dp, 0, k + 1, -np.inf) - penalties[t0 + site] if started else 0.0
                    for mate in range(k + 1):
                        e = flat[row + mate_offsets[b, c, mate] + site]
                        dp[mate] = (max(dp[mate], switch_base) if started else 0.0) + e
                    started = True
            result[sample, candidate] = max_range(prefix_dp[blocks], 0, k + 1, -np.inf)
    return result


_default_prefix_scores = prefix_scores


def prepare_candidate_scores(layout, candidates):
    """The pool's sorted order and shared prefixes, reused throughout one search (layout: the
    search's EmissionLayout): (layout, order, common)."""
    if not len(candidates):
        empty = np.zeros(0, np.int64)
        return layout, empty, empty
    order, _, common = _sorted_rows(candidates)
    return layout, order, common


@kernel(overloads=overloads_for(__name__, "block_restart_scores"), cache=True, parallel=True, nogil=True)
def block_restart_scores(flat, block_start, block_haps, block_bins, block_offsets, local, penalties, samples):
    """W[s, b, r]: prefix_scores' recursion over block b alone for candidate row r, started
    afresh at the block's first bin (-inf for rows a block does not have).

    Any state sequence restricted to one block is a sequence of that block alone, and the
    switches at block starts are free here, so sum_b W[s, b, c_b] >= the candidate's score."""
    k = local.shape[0]
    blocks = len(block_start)
    widest = 1
    for b in range(blocks):
        widest = max(widest, block_haps[b])
    result = np.full((samples, blocks, widest), -np.inf)
    for task in prange(samples * blocks):
        sample = task // blocks
        b = task % blocks
        haps, bins = block_haps[b], block_bins[b]
        dp = np.empty(k + 1)
        t0 = block_offsets[b]
        for c in range(haps):
            if bins == 0:
                result[sample, b, c] = 0.0
                continue
            row = block_start[b] + sample * (haps * (haps + 1) // 2) * bins
            for site in range(bins):
                switch_base = max_range(dp, 0, k + 1, -np.inf) - penalties[t0 + site] if site else 0.0
                for mate in range(k + 1):
                    partner = local[mate, b] if mate < k else c
                    e = flat[row + pair_index(c, partner) * bins + site]
                    dp[mate] = (max(dp[mate], switch_base) if site else 0.0) + e
            result[sample, b, c] = max_range(dp, 0, k + 1, -np.inf)
    return result


@kernel(overloads=overloads_for(__name__, "_possibly_novel"), cache=True, parallel=True, nogil=True)
def _possibly_novel(restart, candidates, margin):
    """True where some sample's block-restart bound exceeds margin[s]."""
    samples, blocks, _ = restart.shape
    result = np.zeros(candidates.shape[0], np.bool_)
    for c in prange(candidates.shape[0]):
        for s in range(samples):
            total = 0.0
            for b in range(blocks):
                total += restart[s, b, candidates[c, b]]
            if total > margin[s]:
                result[c] = True
                break
    return result


@kernel(
    overloads="f64[1], i64[1]*4, i64[2]*2, f64[1], f64[3], f64[1]*2, i64",
    cache=True,
    parallel=True,
    nogil=True,
)
def _sparse_novelty_chunk(
    flat,
    block_start,
    block_haps,
    block_bins,
    block_offsets,
    local,
    paths,
    penalties,
    restart,
    panel_scores,
    margin,
    samples,
):
    """Per-sample novelty gains max(score_s(c) - panel_scores[s], 0) for sorted ``paths``,
    skipping any (sample, candidate) pair proven <= margin[s] by its block-restart bound."""
    m, blocks = paths.shape
    k = len(local)
    result = np.zeros((samples, m), np.float64)
    starts = np.zeros(blocks + 1, np.bool_)
    for b in range(blocks):
        starts[b + 1] = starts[b] or block_bins[b] > 0
    if not starts[blocks] or m == 0 or samples == 0:
        return result
    largest = 0
    for block in range(blocks):
        largest = max(largest, block_haps[block])
    mate_offsets = np.empty((blocks, largest, k + 1), np.int64)
    for block in range(blocks):
        for candidate in range(block_haps[block]):
            for mate in range(k + 1):
                partner = local[mate, block] if mate < k else candidate
                mate_offsets[block, candidate, mate] = pair_index(candidate, partner) * block_bins[block]
    for sample in prange(samples):
        prefix_dp = np.zeros((blocks + 1, k + 1), np.float64)
        has_prev = False
        prev_idx = -1
        m_s = margin[sample]
        p_s = panel_scores[sample]
        for idx in range(m):
            bnd = 0.0
            for b in range(blocks):
                bnd += restart[sample, b, paths[idx, b]]
            if bnd <= m_s:
                continue
            common = 0
            if has_prev:
                while common < blocks and paths[prev_idx, common] == paths[idx, common]:
                    common += 1
            for b in range(common, blocks):
                haps, bins = block_haps[b], block_bins[b]
                c = paths[idx, b]
                row = block_start[b] + sample * (haps * (haps + 1) // 2) * bins
                dp = prefix_dp[b + 1]
                dp[:] = prefix_dp[b]
                started = starts[b]
                t0 = block_offsets[b]
                for site in range(bins):
                    switch_base = max_range(dp, 0, k + 1, -np.inf) - penalties[t0 + site] if started else 0.0
                    for mate in range(k + 1):
                        e = flat[row + mate_offsets[b, c, mate] + site]
                        dp[mate] = (max(dp[mate], switch_base) if started else 0.0) + e
                    started = True
            diff = max_range(prefix_dp[blocks], 0, k + 1, -np.inf) - p_s
            if diff > 0.0:
                result[sample, idx] = diff
            prev_idx = idx
            has_prev = True
    return result


# Cap the transient (samples x chunk) score buffer in candidate_novelty to 64 MiB.
_NOVELTY_CHUNK_BYTES = 64 << 20
_NOVELTY_MAX_CHUNK = 4096


def candidate_novelty(local, candidates, penalty, panel_scores, eligible, *, workspace):
    """novelty[c] = sum_s max(score_s(c) - V_s(P), 0) for the eligible candidates, where
    score_s(c) is prefix_scores' value (one strand on c, the other on a panel path or c).

    A candidate is scored exactly unless its block-restart bound stays below V_s(P) in every
    sample by more than the float resolution (the bound and the score sum the same terms in
    another order); then score_s(c) < V_s(P) in every sample and its novelty is exactly 0 (any
    candidate with score_s(c) > V_s(P) in some sample, even by rounding, is scored). Exact scores
    skip individual (sample, candidate) pairs excluded by their per-sample block-restart bound and
    reuse DP prefixes shared by consecutive surviving candidates per sample within each
    memory-bounded chunk (<= 64 MiB), so every scored value equals the all-candidate computation.
    Returns (novelty, candidates scored exactly)."""
    layout, order, _ = workspace
    samples = layout.samples
    penalties = as_penalties(penalty, layout.total_bins)
    offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    restart = block_restart_scores(*layout.arrays(), offsets, local, penalties, samples)
    panel_arr = np.ascontiguousarray(panel_scores, dtype=np.float64)
    margin = np.ascontiguousarray(panel_arr - NOVELTY_TOLERANCE * (1.0 + np.abs(panel_arr)), dtype=np.float64)
    possible = _possibly_novel(restart, candidates, margin) & eligible
    novelty = np.zeros(len(candidates))
    chosen = order[possible[order]]
    if not len(chosen):
        return novelty, 0
    layout_arrays = layout.arrays()
    step = max(1, min(_NOVELTY_MAX_CHUNK, _NOVELTY_CHUNK_BYTES // (8 * max(1, samples))))
    use_sparse = prefix_scores is _default_prefix_scores
    panel_col = None if use_sparse else panel_arr[:, None]
    for start in range(0, len(chosen), step):
        chunk = chosen[start : start + step]
        paths = np.ascontiguousarray(candidates[chunk], dtype=np.int64)
        if use_sparse:
            gains = _sparse_novelty_chunk(
                *layout_arrays,
                offsets,
                local,
                paths,
                penalties,
                restart,
                panel_arr,
                margin,
                samples,
            )
            novelty[chunk] = gains.sum(axis=0)
        else:
            common = leading_shared(paths)
            scores = prefix_scores(
                *layout_arrays,
                offsets,
                local,
                paths,
                np.arange(len(chunk), dtype=np.int64),
                common,
                penalties,
                samples,
            )
            scores -= panel_col
            np.maximum(scores, 0.0, out=scores)
            novelty[chunk] = scores.sum(axis=0)
    return novelty, len(chosen)


def _cut_boundary_gaps(scores, order, ordered_classes, quota, quantum, motion_value):
    """Decision-relevant boundary gaps entering, inside and leaving the cut class at ``quota``.

    Matches :func:`haplotype_reconstruction.core.ties.relevant_boundaries` for ``descending=True,
    cut=quota`` under leader-anchored tie balls: leader-to-leader gaps entering and leaving
    ``cut_class``, plus leader-to-member distances inside ``cut_class``.
    """
    if motion_value is None or quota <= 0 or quota >= len(order):
        return ()
    cut_class = int(ordered_classes[quota - 1])
    first = int(np.searchsorted(ordered_classes, cut_class, side="left"))
    stop = int(np.searchsorted(ordered_classes, cut_class, side="right"))
    guard = ties.BOUNDARY_GUARD * float(motion_value)
    cut_scores = np.asarray(scores[order[first:stop]], dtype=np.float64)
    cut_leader = float(np.max(cut_scores))
    events = []
    if first > 0:
        prev_start = int(np.searchsorted(ordered_classes, cut_class - 1, side="left"))
        prev_leader = float(np.max(scores[order[prev_start:first]]))
        gap = prev_leader - cut_leader
        if math.isfinite(gap) and abs(gap - quantum) <= guard:
            events.append(gap)
    if stop < len(order):
        next_stop = int(np.searchsorted(ordered_classes, cut_class + 1, side="right"))
        next_leader = float(np.max(scores[order[stop:next_stop]]))
        gap = cut_leader - next_leader
        if math.isfinite(gap) and abs(gap - quantum) <= guard:
            events.append(gap)
    if len(cut_scores) >= 2:
        neg_leader = -cut_leader
        for value in (-cut_scores).tolist():
            if value != neg_leader:
                gap = float(value - neg_leader)
                if math.isfinite(gap) and abs(gap - quantum) <= guard:
                    events.append(gap)
    return tuple(events)


def truncate_tier1_order(scores, order, ordered_classes, quota: int, quantum: float) -> np.ndarray:
    """Smooth bounded Tier-1 proposal truncation preserving ``reverse=False``/``reverse=True`` set invariance (D06-13).

    For ``quota <= 0``, returns an empty slice. When the cut class fits within ``cap = 2 * quota``
    (``stop <= cap``), retains ``order[:stop]``. When ``stop > cap``, NEVER collapses to 0 or drops the
    entire cut class: retains ``order[:first]`` plus a palindromic symmetric slice of the cut class up
    to ``cap`` (even-count mirror-symmetric front/back halves, plus the unique centre when both the
    remaining budget and cut class size are odd), guaranteeing ``quota <= len <= 2 * quota`` and exact
    set invariance under convention reversal.
    """
    del scores, quantum
    if quota <= 0:
        return order[:0]
    if len(order) <= quota:
        return order
    cap = 2 * quota
    cut_class = int(ordered_classes[quota - 1])
    first = int(np.searchsorted(ordered_classes, cut_class, side="left"))
    stop = int(np.searchsorted(ordered_classes, cut_class, side="right"))
    if stop <= cap:
        return order[:stop]
    cut = order[first:stop]
    rem = cap - first
    half = rem // 2
    if rem % 2 == 1 and len(cut) % 2 == 1:
        mid = len(cut) // 2
        keep_cut = np.concatenate((cut[:half], cut[mid : mid + 1], cut[len(cut) - half :]))
    else:
        keep_cut = np.concatenate((cut[:half], cut[len(cut) - half :])) if half > 0 else cut[:0]
    if first == 0:
        return keep_cut
    return np.concatenate((order[:first], keep_cut))


class ScoredEdits:
    """Complete numeric proxy candidates; materialise descriptions only after the global cut.

    Identically indexed generators from the two paintings combine by maximum before any
    screening. This retains chained near ties and oversized leading classes without a Python
    tuple per replacement in a large pool.
    """

    def __init__(self, scores, edits, kind):
        self.scores = np.asarray(scores, dtype=np.float64)
        self.edits = np.asarray(edits, dtype=np.int64)
        self.kind = kind

    def __len__(self):
        return len(self.scores)

    def merge(self, other):
        # Both paintings use the same incumbent, eligible pool and block row layout.
        self.scores = np.maximum(self.scores, other.scores)

    def ranked(self, quota, counter=None, *, reverse: bool):
        if not len(self) or quota <= 0:
            return []
        scale = float(np.max(np.abs(self.scores)))
        policy = ties.policy("assembly.join_proposals", kind="join_proxy", reverse=reverse)
        quantum = policy.quantum(scale)
        order, classes, wide, _ = tie_rules.path_class_order(
            self.scores,
            self.edits,
            quantum,
            descending=True,
            motion_value=None,
            reverse=reverse,
        )
        ordered_classes = classes[order]
        inside = quota < len(order) and ordered_classes[quota - 1] == ordered_classes[quota]
        boundary = _cut_boundary_gaps(
            self.scores, order, ordered_classes, quota, quantum, ties.motion("join_proxy", scale)
        )
        ties.count_vector_classes(counter, "assembly.join_proposals", wide, boundary, inside)
        order = truncate_tier1_order(self.scores, order, ordered_classes, quota, quantum)
        return [(float(self.scores[i]), (self.kind, *map(int, self.edits[i]))) for i in order]


def replacement_candidates(gains, eligible):
    """All replacement proxies in compact arrays, before merging paintings and cutting."""
    founders, columns = np.indices((len(gains), len(eligible)))
    edits = np.column_stack((founders.ravel(), np.asarray(eligible)[columns.ravel()]))
    return ScoredEdits(gains[:, eligible].ravel(), edits, "replace")


def local_candidates(fields, local):
    """All one-block proxies; numeric storage follows the same layout in both paintings."""
    scores, edits = [], []
    for block, values in enumerate(fields):
        founder, hap = np.indices(values.shape)
        keep = hap != local[:, block, None]
        scores.append(values[keep])
        edits.append(np.column_stack((founder[keep], np.full(np.count_nonzero(keep), block), hap[keep])))
    return ScoredEdits(np.concatenate(scores), np.concatenate(edits), "local")


def boundary_proposals(gains, boundary, quota, kind, *, reverse: bool):
    """Boundary candidates. ``quota=None`` defers the cut until all boundaries are merged.

    A per-boundary cut cannot preserve the global quantum or a chained cut class.
    """
    first, second = np.indices(gains.shape)
    keep = first < second if kind == "splice" else first != second
    candidates = ScoredEdits(
        gains[keep], np.column_stack((first[keep], second[keep], np.full(np.count_nonzero(keep), boundary))), kind
    )
    if quota is not None:
        return candidates.ranked(quota, reverse=reverse)
    return [
        (float(score), (kind, *map(int, edit)))
        for score, edit in zip(candidates.scores, candidates.edits, strict=False)
    ]


@kernel(overloads=overloads_for(__name__, "conditional_fields"), cache=True, parallel=True, nogil=True)
def _conditional_fields_viterbi(emission, painted, local_paths, panel_size, local_k):
    """Per-path replacement deltas and pair correction for a suffix exchange (hard int32 painting)."""
    samples, _, bins = emission.shape
    unary = np.zeros((panel_size, local_k))
    pair = np.zeros((panel_size, panel_size))
    if samples == 0 or bins == 0 or panel_size == 0:
        return unary, pair + pair.T
    # Process samples in fixed-size memory-capped batches (independent of thread count),
    # scanning painted[sample] once per sample across contiguous state runs, then reducing
    # in ascending sample order so results are strictly thread-count invariant.
    bytes_per_sample = 8 * panel_size * (local_k + panel_size)
    batch_size = (4 * 1024 * 1024) // bytes_per_sample
    if batch_size < 1:
        batch_size = 1
    if batch_size > samples:
        batch_size = samples
    batch_unary = np.empty((batch_size, panel_size, local_k), np.float64)
    batch_pair = np.empty((batch_size, panel_size, panel_size), np.float64)
    for b0 in range(0, samples, batch_size):
        b_len = samples - b0 if samples - b0 < batch_size else batch_size
        for local_s in prange(b_len):
            sample = b0 + local_s
            for f in range(panel_size):
                for c in range(local_k):
                    batch_unary[local_s, f, c] = 0.0
                for g in range(panel_size):
                    batch_pair[local_s, f, g] = 0.0
            site = 0
            while site < bins:
                state = painted[sample, site]
                end = site + 1
                while end < bins and painted[sample, end] == state:
                    end += 1
                first = state // panel_size
                second = state % panel_size
                a = local_paths[first]
                b = local_paths[second]
                p_ab = pair_index(a, b)
                base_acc = 0.0
                for t in range(site, end):
                    base_acc += np.float64(emission[sample, p_ab, t])
                if first == second:
                    for candidate in range(local_k):
                        if candidate == a:
                            continue
                        p_cc = pair_index(candidate, candidate)
                        acc = 0.0
                        for t in range(site, end):
                            acc += np.float64(emission[sample, p_cc, t])
                        batch_unary[local_s, first, candidate] += acc - base_acc
                else:
                    for candidate in range(local_k):
                        if candidate != a:
                            p_cb = pair_index(candidate, b)
                            acc = 0.0
                            for t in range(site, end):
                                acc += np.float64(emission[sample, p_cb, t])
                            batch_unary[local_s, first, candidate] += acc - base_acc
                        if candidate != b:
                            p_ac = pair_index(a, candidate)
                            acc = 0.0
                            for t in range(site, end):
                                acc += np.float64(emission[sample, p_ac, t])
                            batch_unary[local_s, second, candidate] += acc - base_acc
                    p_aa = pair_index(a, a)
                    p_bb = pair_index(b, b)
                    aa_acc = 0.0
                    bb_acc = 0.0
                    for t in range(site, end):
                        aa_acc += np.float64(emission[sample, p_aa, t])
                        bb_acc += np.float64(emission[sample, p_bb, t])
                    batch_pair[local_s, first, second] += 2.0 * base_acc - aa_acc - bb_acc
                site = end
        for founder in prange(panel_size):
            for local_s in range(b_len):
                for candidate in range(local_k):
                    unary[founder, candidate] += batch_unary[local_s, founder, candidate]
                for other in range(panel_size):
                    pair[founder, other] += batch_pair[local_s, founder, other]
    return unary, pair + pair.T


@kernel(overloads=overloads_for(__name__, "_conditional_fields_posterior"), cache=True, parallel=True, nogil=True)
def _conditional_fields_posterior(emission, painted, local_paths, panel_size, local_k):
    """Per-path replacement deltas and pair correction under Boltzmann posterior marginals (D06-36).

    Reduce dense float32 pair marginals over samples in strictly ascending order so results are thread-count invariant.
    """
    samples, _, bins = emission.shape
    unary = np.zeros((panel_size, local_k))
    pair = np.zeros((panel_size, panel_size))
    if samples == 0 or bins == 0 or panel_size == 0:
        return unary, pair + pair.T
    first_arr, second_arr = pair_lists(np.ones(panel_size, np.bool_))
    n_states = len(first_arr)
    bytes_per_sample = 8 * panel_size * (local_k + panel_size)
    batch_size = (4 * 1024 * 1024) // bytes_per_sample
    if batch_size < 1:
        batch_size = 1
    if batch_size > samples:
        batch_size = samples
    batch_unary = np.empty((batch_size, panel_size, local_k), np.float64)
    batch_pair = np.empty((batch_size, panel_size, panel_size), np.float64)
    for b0 in range(0, samples, batch_size):
        b_len = samples - b0 if samples - b0 < batch_size else batch_size
        for local_s in prange(b_len):
            sample = b0 + local_s
            for f in range(panel_size):
                for c in range(local_k):
                    batch_unary[local_s, f, c] = 0.0
                for g in range(panel_size):
                    batch_pair[local_s, f, g] = 0.0
            for t in range(bins):
                for z in range(n_states):
                    w = np.float64(painted[sample, t, z])
                    if w <= 1e-7:
                        continue
                    first = first_arr[z]
                    second = second_arr[z]
                    a = local_paths[first]
                    b = local_paths[second]
                    base_e = np.float64(emission[sample, pair_index(a, b), t])
                    if first == second:
                        for candidate in range(local_k):
                            if candidate != a:
                                e_cc = np.float64(emission[sample, pair_index(candidate, candidate), t])
                                batch_unary[local_s, first, candidate] += w * (e_cc - base_e)
                    else:
                        for candidate in range(local_k):
                            if candidate != a:
                                e_cb = np.float64(emission[sample, pair_index(candidate, b), t])
                                batch_unary[local_s, first, candidate] += w * (e_cb - base_e)
                            if candidate != b:
                                e_ac = np.float64(emission[sample, pair_index(a, candidate), t])
                                batch_unary[local_s, second, candidate] += w * (e_ac - base_e)
                        e_aa = np.float64(emission[sample, pair_index(a, a), t])
                        e_bb = np.float64(emission[sample, pair_index(b, b), t])
                        batch_pair[local_s, first, second] += w * (2.0 * base_e - e_aa - e_bb)
        for founder in prange(panel_size):
            for local_s in range(b_len):
                for candidate in range(local_k):
                    unary[founder, candidate] += batch_unary[local_s, founder, candidate]
                for other in range(panel_size):
                    pair[founder, other] += batch_pair[local_s, founder, other]
    return unary, pair + pair.T


def conditional_fields(emission, painted, local_paths, panel_size, local_k):
    """Per-path replacement deltas and pair correction for a suffix exchange (hard int32 or posterior float32)."""
    if painted.ndim == 2:
        return _conditional_fields_viterbi(emission, painted, local_paths, panel_size, local_k)
    return _conditional_fields_posterior(
        emission, np.ascontiguousarray(painted, dtype=np.float32), local_paths, panel_size, local_k
    )


_bind_wrapper(conditional_fields, _conditional_fields_viterbi)


@kernel(overloads=overloads_for(__name__, "fixed_paint_delta"), cache=True, parallel=True, nogil=True)
def _fixed_paint_delta_viterbi(emission, painted, old_local, new_local, panel_size):
    """Change of the painted emissions when the panel's local rows change old -> new (hard int32 painting)."""
    n_samples = len(painted)
    n_sites = painted.shape[1]
    if n_samples == 0 or n_sites == 0:
        return 0.0
    per_sample = np.empty(n_samples, np.float64)
    for sample in prange(n_samples):
        acc = 0.0
        for site in range(n_sites):
            state = painted[sample, site]
            a, b = state // panel_size, state % panel_size
            p_old = pair_index(old_local[a], old_local[b])
            p_new = pair_index(new_local[a], new_local[b])
            if p_new != p_old:
                acc += np.float64(emission[sample, p_new, site]) - np.float64(emission[sample, p_old, site])
        per_sample[sample] = acc
    result = 0.0
    for sample in range(n_samples):
        result += per_sample[sample]
    return result


@kernel(overloads=overloads_for(__name__, "_fixed_paint_delta_posterior"), cache=True, parallel=True, nogil=True)
def _fixed_paint_delta_posterior(emission, painted, old_local, new_local, panel_size):
    """Expected emission change under Boltzmann posterior marginals when local rows change old -> new (D06-36)."""
    n_samples = painted.shape[0]
    n_sites = painted.shape[1]
    if n_samples == 0 or n_sites == 0 or panel_size == 0:
        return 0.0
    first_arr, second_arr = pair_lists(np.ones(panel_size, np.bool_))
    n_states = len(first_arr)
    per_sample = np.empty(n_samples, np.float64)
    for sample in prange(n_samples):
        acc = 0.0
        for site in range(n_sites):
            for z in range(n_states):
                w = np.float64(painted[sample, site, z])
                if w <= 1e-7:
                    continue
                a, b = first_arr[z], second_arr[z]
                p_old = pair_index(old_local[a], old_local[b])
                p_new = pair_index(new_local[a], new_local[b])
                if p_new != p_old:
                    acc += w * (np.float64(emission[sample, p_new, site]) - np.float64(emission[sample, p_old, site]))
        per_sample[sample] = acc
    result = 0.0
    for sample in range(n_samples):
        result += per_sample[sample]
    return result


def fixed_paint_delta(emission, painted, old_local, new_local, panel_size):
    """Change of the painted emissions when the panel's local rows change old -> new (hard int32 or posterior float32)."""
    if painted.ndim == 2:
        return _fixed_paint_delta_viterbi(emission, painted, old_local, new_local, panel_size)
    return _fixed_paint_delta_posterior(
        emission, np.ascontiguousarray(painted, dtype=np.float32), old_local, new_local, panel_size
    )


_bind_wrapper(fixed_paint_delta, _fixed_paint_delta_viterbi)


@kernel(overloads=overloads_for(__name__, "_exclusion_scores"), cache=True, nogil=True)
def _exclusion_scores(current):
    """All one-founder exclusions need at most three K^2 scans per sample."""
    samples, k, _ = current.shape
    best = np.empty(samples)
    excluded = np.empty((samples, k))
    for sample in range(samples):
        flat = np.argmax(current[sample])
        first, second = flat // k, flat % k
        best[sample] = current[sample, first, second]
        excluded[sample, :] = best[sample]
        for i in (first, second):
            maximum = -np.inf
            for a in range(k):
                for b in range(k):
                    if a != i and b != i:
                        maximum = max(maximum, current[sample, a, b])
            excluded[sample, i] = maximum
    return best, excluded


@kernel(overloads=overloads_for(__name__, "_stream_static_gains"), cache=True, parallel=True, nogil=True)
def _stream_static_gains(flat, start, haps, local, candidates, order, common, best, excluded, chunks):
    """Accumulate blocks before mate maxima; retain only a K-vector per task.

    Candidates are visited in sorted order (order, common = leading blocks shared with the
    previous one) in contiguous chunks, one task each: the block sums of a shared prefix are
    reused, accumulated in block order; per candidate the samples are summed in order.
    Each task sums into rows of its own (the same chain per cell, from zero) and copies them
    out at the end: rows of tasks interleaved in candidate order would share cache lines.
    Block b's totals use packed unordered pairs: flat[start[b] + sample * P_b + pair_index(a, c)].
    """
    samples, k = excluded.shape
    blocks = len(start)
    gains = np.zeros((len(candidates), k))
    count = len(order)
    for chunk in prange(chunks):
        lo = (count * chunk) // chunks
        hi = (count * (chunk + 1)) // chunks
        if lo >= hi:
            continue
        cross = np.empty((blocks + 1, k))
        diagonal = np.empty(blocks + 1)
        own = np.zeros((hi - lo, k))
        for sample in range(samples):
            for position in range(lo, hi):
                candidate = order[position]
                shared = 0 if position == lo else min(common[position], blocks)
                if shared == 0:
                    cross[0, :] = 0.0
                    diagonal[0] = 0.0
                for block in range(shared, blocks):
                    kb = haps[block]
                    base = start[block] + sample * (kb * (kb + 1) // 2)
                    c = candidates[candidate, block]
                    diagonal[block + 1] = diagonal[block] + np.float64(flat[base + pair_index(c, c)])
                    for partner in range(k):
                        cross[block + 1, partner] = cross[block, partner] + np.float64(
                            flat[base + pair_index(c, local[partner, block])]
                        )
                row = cross[blocks]
                winner = np.argmax(row)
                first = row[winner]
                second = -np.inf
                for partner in range(k):
                    if partner != winner:
                        second = max(second, row[partner])
                for removed in range(k):
                    retained = second if removed == winner else first
                    score = max(excluded[sample, removed], retained, diagonal[blocks])
                    own[position - lo, removed] += score - best[sample]
        for position in range(lo, hi):
            for removed in range(k):
                gains[order[position], removed] = own[position - lo, removed]
    return gains.T


def pack_static_totals(totals):
    """Flatten immutable per-block bin-summed totals once for reuse across sweeps: (flat, start, haps)."""
    haps = np.asarray([(math.isqrt(8 * total.shape[1] + 1) - 1) // 2 for total in totals], dtype=np.int64)
    start = np.zeros(len(totals), dtype=np.int64)
    start[1:] = np.cumsum([total.size for total in totals])[:-1]
    flat = np.concatenate([np.ascontiguousarray(total).ravel() for total in totals])
    return flat, start, haps


def static_replacement_gains(local, candidates, *, totals, workspace, flat_totals=None):
    """Exact all-replacement gains in the *no-switch* proposal objective.

    This allows pair reassignment, unlike fixed-painting deltas. Only two
    endpoints of the best old pair need an exclusion rescan. The best and
    second-best candidate partners handle all removed founders in O(K*M).
    No-switch scores screen proposals, not the final recombining model.
    The N*M*K candidate/mate tensor is streamed in native code, preserving
    float64 block accumulation and the sample-reduction order; candidates
    sharing a prefix (workspace: prepare_candidate_scores' sorted order) share
    its block sums; totals: the blocks' bin-summed emissions (S, K_b(K_b + 1)/2).
    """
    samples = totals[0].shape[0]
    k = len(local)
    current = np.zeros((samples, k, k))
    for b, total in enumerate(totals):
        a = local[:, b]
        high = np.maximum(a[:, None], a[None, :])
        low = np.minimum(a[:, None], a[None, :])
        current += total[:, high * (high + 1) // 2 + low]
    best, excluded = _exclusion_scores(current)
    _, order, common = workspace
    chunks = max(1, min(len(order), 4 * max(1, numba.get_num_threads())))
    # The kernel reads the block totals as one flat array: taking a block's array out of a
    # typed List in its inner loop would update that array's reference count, an atomic shared
    # by all threads, which made the kernel slower with more threads than with one.
    flat, start, haps = pack_static_totals(totals) if flat_totals is None else flat_totals
    return _stream_static_gains(flat, start, haps, local, candidates, order, common, best, excluded, chunks)


def _both_conventions(fn, matrix) -> list[np.ndarray]:
    """Distinct permutations produced by ``fn(matrix, highest=False)`` and ``highest=True``."""
    first = fn(matrix, highest=False)
    second = fn(matrix, highest=True)
    return [first] if np.array_equal(first, second) else [first, second]


def cycle_permutations(preference) -> list:
    """The distinct cycle permutations of the best-target graph under both tie conventions (equal preferences
    resolved to the lowest index, then to the highest): their union does not depend on the index order.
    Proposal generation only; each is scored exactly."""
    return _both_conventions(cycle_permutation, preference)


def greedy_permutations(weights) -> list:
    """greedy_permutation under both tie conventions (equal weights in flat index order, then reversed),
    distinct results (an order-invariant union; proposal generation only)."""
    return _both_conventions(greedy_permutation, weights)


def cycle_permutation(preference, highest=False):
    """Take cycles from a best-target graph; no cubic assignment solver. Equal preferences go to the lowest
    target index (the highest with ``highest``)."""
    size = len(preference)
    preference = np.asarray(preference)
    if highest:
        target = (preference.shape[1] - 1 - np.argmax(preference[:, ::-1], axis=1)).astype(np.int64)
    else:
        target = np.argmax(preference, axis=1).astype(np.int64)
    permutation = np.arange(size)
    finished = set()
    for first in range(size):
        if first in finished:
            continue
        path = []
        offset = {}
        current = first
        while current not in finished and current not in offset:
            offset[current] = len(path)
            path.append(current)
            current = int(target[current])
        if current in offset:
            cycle = path[offset[current] :]
            if len(cycle) > 1:
                for item in cycle:
                    permutation[item] = target[item]
        finished.update(path)
    return permutation


def greedy_permutation(weights, highest=False):
    """Quadratic-log greedy assignment plus a fixed quadratic swap search (equal weights in flat index order,
    reversed with ``highest``)."""
    k = len(weights)
    permutation = np.full(k, -1, dtype=np.int64)
    used = np.zeros(k, bool)
    flat_weights = np.asarray(weights).ravel()
    ranked = (
        np.argsort(-flat_weights, kind="stable")
        if not highest
        else len(flat_weights) - 1 - np.argsort(-flat_weights[::-1], kind="stable")
    )
    for flat in ranked:
        first, second = divmod(int(flat), k)
        if permutation[first] < 0 and not used[second]:
            permutation[first] = second
            used[second] = True
    return _improve_permutation(weights, permutation)


@kernel(overloads=overloads_for(__name__, "_improve_permutation"), cache=True, nogil=True)
def _improve_permutation(weights, permutation):
    for _ in range(SWAP_PASSES):
        changed = False
        for i in range(len(permutation)):
            for j in range(i + 1, len(permutation)):
                a, b = permutation[i], permutation[j]
                if weights[i, b] + weights[j, a] > weights[i, a] + weights[j, b]:
                    permutation[i], permutation[j] = b, a
                    changed = True
        if not changed:
            break
    return permutation


@kernel(overloads=overloads_for(__name__, "_boundary_vote_matrix_posterior"), cache=True, nogil=True)
def _boundary_vote_matrix_posterior(sample_paths, boundary_bin, k):
    """Expected strand vote matrix across ``boundary_bin`` under Boltzmann posterior marginals (B2 / D06-36).

    Uses exact min-stay + independent remainder coupling in O(S * K^3) time: staying mass
    ``min(p_pre(q), p_post(q))`` votes strictly on the diagonal (zero spurious cross-switches on tied
    staying samples), while disjoint-support remainders ``d1, d2`` align via the exact O(K^3) closed form
    ``(0.5 / rem) * (outer(m1, m2) + H1 @ H2 - h1[:, None] * H2 - H1 * h2[None, :] + diag(h1 * h2))``
    with symmetric ``rem = 0.5 * (sum(d1) + sum(d2))``, preserving exact mirror transpose symmetry.
    """
    votes = np.zeros((k, k), dtype=np.float64)
    samples = sample_paths.shape[0]
    bins = sample_paths.shape[1]
    if boundary_bin <= 0 or boundary_bin >= bins or samples == 0 or k == 0:
        return votes
    first_arr, second_arr = pair_lists(np.ones(k, np.bool_))
    n_states = len(first_arr)
    p_pre = np.empty(n_states, np.float64)
    p_post = np.empty(n_states, np.float64)
    m1 = np.empty(k, np.float64)
    m2 = np.empty(k, np.float64)
    h1 = np.empty(k, np.float64)
    h2 = np.empty(k, np.float64)
    H1 = np.zeros((k, k), np.float64)
    H2 = np.zeros((k, k), np.float64)

    for s in range(samples):
        for q in range(n_states):
            p_pre[q] = 0.0
            p_post[q] = 0.0
        for q in range(n_states):
            p_pre[q] = np.float64(sample_paths[s, boundary_bin - 1, q])
            p_post[q] = np.float64(sample_paths[s, boundary_bin, q])
        for x in range(k):
            m1[x] = 0.0
            m2[x] = 0.0
            h1[x] = 0.0
            h2[x] = 0.0
        rem1 = 0.0
        rem2 = 0.0
        for q in range(n_states):
            v1 = p_pre[q]
            v2 = p_post[q]
            st = v1 if v1 <= v2 else v2
            a = first_arr[q]
            b = second_arr[q]
            if st > 0.0:
                votes[a, a] += st
                votes[b, b] += st
            d1 = v1 - st
            d2 = v2 - st
            if d1 > 0.0:
                rem1 += d1
                m1[a] += d1
                m1[b] += d1
                if a != b:
                    h1[a] += d1
                    h1[b] += d1
            if d2 > 0.0:
                rem2 += d2
                m2[a] += d2
                m2[b] += d2
                if a != b:
                    h2[a] += d2
                    h2[b] += d2
            if a != b:
                H1[a, b] = d1
                H1[b, a] = d1
                H2[a, b] = d2
                H2[b, a] = d2
        if rem1 > 1e-12 and rem2 > 1e-12:
            half_inv_rem = 0.5 / (0.5 * (rem1 + rem2))
            for x in range(k):
                m1x = m1[x]
                h1x = h1[x]
                if m1x == 0.0 and h1x == 0.0:
                    continue
                for y in range(k):
                    val = m1x * m2[y] - h1x * H2[x, y] - H1[x, y] * h2[y]
                    if val != 0.0:
                        votes[x, y] += half_inv_rem * val
            for x in range(k):
                if h1[x] <= 0.0:
                    continue
                for c in range(k):
                    h1_xc = H1[x, c]
                    if h1_xc == 0.0 or h2[c] <= 0.0:
                        continue
                    scale_xc = half_inv_rem * h1_xc
                    for y in range(k):
                        h2_cy = H2[c, y]
                        if h2_cy != 0.0:
                            votes[x, y] += scale_xc * h2_cy
            for c in range(k):
                if h1[c] > 0.0 and h2[c] > 0.0:
                    votes[c, c] += half_inv_rem * h1[c] * h2[c]
    for x in range(k):
        for y in range(k):
            if votes[x, y] < 0.0:
                votes[x, y] = 0.0
    return votes


def boundary_vote_matrix(sample_paths, boundary_bin, k):
    """W[i, j]: strand units on path i at bin boundary_bin - 1 and on path j at bin boundary_bin
    (each sample contributes its two strands; unordered painted pairs aligned by maximum shared strands)."""
    if sample_paths.ndim == 3:
        return _boundary_vote_matrix_posterior(np.ascontiguousarray(sample_paths, dtype=np.float32), int(boundary_bin), int(k))
    votes = np.zeros((k, k), dtype=np.float64)
    if boundary_bin <= 0 or boundary_bin >= sample_paths.shape[1] or sample_paths.shape[0] == 0:
        return votes
    pre = sample_paths[:, boundary_bin - 1]
    post = sample_paths[:, boundary_bin]
    pre_a, pre_b = pre // k, pre % k
    post_a, post_b = post // k, post % k
    direct = (pre_a == post_a).astype(np.int8) + (pre_b == post_b).astype(np.int8)
    crossed = (pre_a == post_b).astype(np.int8) + (pre_b == post_a).astype(np.int8)
    m_dir = (direct > crossed) | (pre_a == pre_b) | (post_a == post_b)
    m_cro = (~m_dir) & (crossed > direct)
    m_amb = (~m_dir) & (~m_cro)
    if np.any(m_dir):
        np.add.at(votes, (pre_a[m_dir], post_a[m_dir]), 1.0)
        np.add.at(votes, (pre_b[m_dir], post_b[m_dir]), 1.0)
    if np.any(m_cro):
        np.add.at(votes, (pre_a[m_cro], post_b[m_cro]), 1.0)
        np.add.at(votes, (pre_b[m_cro], post_a[m_cro]), 1.0)
    if np.any(m_amb):
        np.add.at(votes, (pre_a[m_amb], post_a[m_amb]), 0.5)
        np.add.at(votes, (pre_b[m_amb], post_b[m_amb]), 0.5)
        np.add.at(votes, (pre_a[m_amb], post_b[m_amb]), 0.5)
        np.add.at(votes, (pre_b[m_amb], post_a[m_amb]), 0.5)
    return votes


__all__ = [
    "prefix_scores",
    "prepare_candidate_scores",
    "block_restart_scores",
    "candidate_novelty",
    "truncate_tier1_order",
    "ScoredEdits",
    "replacement_candidates",
    "local_candidates",
    "boundary_proposals",
    "conditional_fields",
    "fixed_paint_delta",
    "pack_static_totals",
    "static_replacement_gains",
    "cycle_permutations",
    "greedy_permutations",
    "cycle_permutation",
    "greedy_permutation",
    "boundary_vote_matrix",
]
