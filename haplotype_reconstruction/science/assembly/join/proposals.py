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
from .objective import max_range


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
    reuse DP prefixes shared by consecutive scored candidates in sorted order within each
    memory-bounded chunk (<= 64 MiB), so every scored value equals the all-candidate computation.
    Returns (novelty, candidates scored exactly)."""
    layout, order, _ = workspace
    samples = layout.samples
    penalties = as_penalties(penalty, layout.total_bins)
    offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    restart = block_restart_scores(*layout.arrays(), offsets, local, penalties, samples)
    margin = panel_scores - NOVELTY_TOLERANCE * (1.0 + np.abs(panel_scores))
    possible = _possibly_novel(restart, candidates, margin) & eligible
    novelty = np.zeros(len(candidates))
    chosen = order[possible[order]]
    if not len(chosen):
        return novelty, 0
    layout_arrays = layout.arrays()
    panel_col = np.asarray(panel_scores, dtype=np.float64)[:, None]
    step = max(1, min(_NOVELTY_MAX_CHUNK, _NOVELTY_CHUNK_BYTES // (8 * max(1, samples))))
    for start in range(0, len(chosen), step):
        chunk = chosen[start : start + step]
        paths = np.ascontiguousarray(candidates[chunk], dtype=np.int64)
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
    cut=quota``: the gaps entering and leaving ``cut_class`` plus the consecutive distinct-value gaps inside it
    (v4.45.0 I01 fix of ``relevant_boundaries``, which previously omitted the intra-class gaps) decide the truncation.
    """
    if motion_value is None or quota <= 0 or quota >= len(order):
        return ()
    cut_class = int(ordered_classes[quota - 1])
    first = int(np.searchsorted(ordered_classes, cut_class, side="left"))
    stop = int(np.searchsorted(ordered_classes, cut_class, side="right"))
    guard = ties.BOUNDARY_GUARD * float(motion_value)
    cut_scores = scores[order[first:stop]]
    events = []
    if first > 0:
        prev_start = int(np.searchsorted(ordered_classes, cut_class - 1, side="left"))
        gap = float(np.min(scores[order[prev_start:first]]) - np.max(cut_scores))
        if math.isfinite(gap) and abs(gap - quantum) <= guard:
            events.append(gap)
    if stop < len(order):
        next_stop = int(np.searchsorted(ordered_classes, cut_class + 1, side="right"))
        gap = float(np.min(cut_scores) - np.max(scores[order[stop:next_stop]]))
        if math.isfinite(gap) and abs(gap - quantum) <= guard:
            events.append(gap)
    if len(cut_scores) >= 2:
        # Ascending in the descending-negated space of relevant_boundaries: -max(cut) ... -min(cut).
        members = np.sort(-np.asarray(cut_scores, dtype=np.float64))
        for i in range(1, len(members)):
            if members[i] != members[i - 1]:
                gap = float(members[i] - members[i - 1])
                if math.isfinite(gap) and abs(gap - quantum) <= guard:
                    events.append(gap)
    return tuple(events)


def truncate_tier1_order(scores, order, ordered_classes, quota: int, quantum: float) -> np.ndarray:
    """Bounded Tier-1 proposal truncation that preserves 100% ``reverse=False``/``reverse=True`` invariance.

    For ``quota <= 0``, returns an empty slice. When ``stop <= 2 * quota`` or ``first > 0``, behaves
    identically to ``ties.truncate`` (keeps the whole cut class if within ``2 * quota``, else drops
    the cut class). When class 0 itself exceeds ``2 * quota``:
    - if class 0 is a wide single-linkage chain (finite span > WIDE_CLASS_QUANTA * quantum), members
      are already ordered by exact descending score, so cut at exact score boundaries within
      ``2 * quota`` (dropping the leading exact-value tie group if it alone exceeds ``2 * quota``);
    - if the overflowing flat top (or leading exact-value tie group) exceeds ``2 * quota`` — whether
      non-positive or strictly positive — drop it entirely (0 wasted Tier-1 Viterbi scores, 100%
      invariant under ``reverse=False`` and ``reverse=True``; Tier 2 certifies all moves if Tier 1
      stalls).
    """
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
    if first > 0:
        return order[:first]
    class_scores = scores[order[:stop]]
    span = float(np.max(class_scores)) - float(np.min(class_scores))
    if math.isfinite(span) and span > ties.WIDE_CLASS_QUANTA * quantum:
        cut_val = float(class_scores[quota - 1])
        neg = -class_scores
        v_first = int(np.searchsorted(neg, -cut_val, side="left"))
        v_stop = int(np.searchsorted(neg, -cut_val, side="right"))
        if v_stop <= cap:
            return order[:v_stop]
        if v_first > 0:
            return order[:v_first]
        return order[:0]
    return order[:0]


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
def conditional_fields(emission, painted, local_paths, panel_size, local_k):
    """Per-path replacement deltas and pair correction for a suffix exchange.

    Use the same emission values as the float64 full-score tensor. Homozygous
    painting states replace BOTH copies once, rather than treating them as
    two independent replacements. Uniform/masked input has zero deltas.
    """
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


@kernel(overloads=overloads_for(__name__, "fixed_paint_delta"), cache=True, parallel=True, nogil=True)
def fixed_paint_delta(emission, painted, old_local, new_local, panel_size):
    """Change of the painted emissions when the panel's local rows change old -> new."""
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


def boundary_vote_matrix(sample_paths, boundary_bin, k):
    """W[i, j]: strand units on path i at bin boundary_bin - 1 and on path j at bin boundary_bin
    (each sample contributes its two strands; unordered painted pairs aligned by maximum shared strands)."""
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
