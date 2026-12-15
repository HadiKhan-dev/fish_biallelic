"""Certification of the join's same-count moves: exclusion forwards and two-region bounds.

Nothing here accepts a panel. For the join objective (:mod:`.objective`; LL = sum over samples of
V_s) the kernels give, per sample,

* exclusion forwards: the forward maxima G^{-F}(t) of the panel without the paths in F
  (|F| <= 2). G^{-F} = G at every bin iff at every bin some maximising state avoids F (induction
  over the Potts recursion: surviving states see the same switch base). The forward records, per
  bin, the vertex covers of size <= 2 of its maximiser set, so G^{-F} is recomputed only where F
  covers the maximisers at some bin; this is exact, also under ties. The count step reads
  V_s(P minus f) for every row f from them;
* the two-region bound: an upper bound on the value of the panel with the paths F removed and new
  paths H (|H| <= 2) added. Runs through the unchanged states A (pairs of retained paths) are
  bounded by telescoped increments of G^{-F} (the A-only programme can take its best prefix and
  switch in, so entering A is free); runs through the new states N (pairs containing a new path)
  follow the exact Potts dynamics (entering N or switching inside N costs the penalty). The DP is
  max-plus linear in its state, so a structural move (local, onesided, splice) is bounded in two
  halves: the state before the part where the move departs from a reference path, plus the
  backward vector after it (structural_bounds: per founder, and per pair of founders, one forward
  and one backward pass serve every block and boundary). The halves are summed in another order
  than one forward pass, so values agree up to float rounding, which the exclusion's float margin
  covers (moves.best_improvement).

A move is excluded only when its bound proves that it cannot raise the join likelihood. Per-sample
values are computed by one thread each and summed in sample order, so every bound is independent
of the thread count. Costs per sample: forward O(m k^2); a bound O(m k); all structural moves
O(m k (k^2 + sum_b K_b)).

Owns: exclusion forwards, structural bounds and sparse scoring.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj17.
Invariant: Bound totals are sequential; survivor/open predicates exclude work without widening a search.
Hot compiled loops remain whole to preserve the recurrence and its arithmetic update order.
"""

from __future__ import annotations

import numba
import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import bounded_team, kernel

from ..parameters import SPARSE_ABSOLUTE, SPARSE_RELATIVE
from .emissions import as_penalties, pair_index
from .kernels import overloads_for
from .objective import column_sums, forward, max_range, pair_lists, score_samples, widest_block
from .pair_segments import choose_segments
from .pair_segments import regions as segment_regions

# Paths per birth_bounds call (per-sample values of one call are held at once).
_BIRTH_CHUNK = 4096
# Bytes of per-sample replacement bounds held at once by pool_bounds.
_REPLACE_CHUNK_BYTES = 1 << 26
# Explicit cap on concurrent per-thread prefix/suffix DP scratch across threads in replace_bounds.
_REPLACE_SCRATCH_BYTES = 1 << 26
# Tile width (bins) for block-level emission scratch (E_blk, E_sym, loc_em) in structural_bounds:
# caps per-thread emission buffers to ~0.7 MiB at K = 30 regardless of widest block bin count.
_EMISSION_TILE = 64
# Per-thread scratch caps for splice prefix tables in _structural_bounds_sample (streams in chunks if exceeded).
_STRUCTURAL_SP_BYTES = 2 << 20
_STRUCTURAL_SCOV_BYTES = 4 << 20


def _replace_sample_chunk(
    samples: int,
    n_store: int,
    blocks: int,
    max_nreg: int,
    k: int,
    widest: int,
    budget_bytes: int = _REPLACE_SCRATCH_BYTES,
) -> int:
    """Maximum concurrent samples in replace_bounds so total thread-local prefix/suffix scratch
    stays within ``budget_bytes`` (64 MiB default), even at K = 30 on wide nodes."""
    if samples <= 0:
        return 1
    regs = max(1, int(max_nreg))
    per_sample = 8 * (int(n_store) + int(blocks) + 2) * regs * (int(k) + 2) + 8 * max(1, int(widest)) * (int(k) + 1)
    return max(1, min(int(samples), int(budget_bytes) // max(1, per_sample)))


@kernel(overloads=overloads_for(__name__, "forward_covers"), cache=True, parallel=True, nogil=True)
def forward_covers(flat, block_start, block_haps, block_bins, rows, penalties, total_bins, samples):
    """G[s, t] and the per-sample single covers and disjoint pair covers."""
    k = rows.shape[0]
    forward_values = np.empty((samples, total_bins))
    singles = np.zeros((samples, k), np.bool_)
    pairs = np.zeros((samples, k, k), np.bool_)
    first, second = pair_lists(np.ones(k, np.bool_))
    widest = widest_block(block_bins)
    for sample in prange(samples):
        gathered = np.empty((widest, len(first)))
        forward(
            flat,
            block_start,
            block_haps,
            block_bins,
            rows,
            first,
            second,
            penalties,
            sample,
            forward_values[sample],
            singles[sample],
            pairs[sample],
            True,
            True,
            gathered,
        )
    return forward_values, singles, pairs


@kernel(overloads=overloads_for(__name__, "single_exclusions"), cache=True, parallel=True, nogil=True)
def single_exclusions(flat, block_start, block_haps, block_bins, rows, penalties, total_bins, index, slots):
    """G^{-f} for every (sample, f) with index >= 0, and the single covers of
    each such forward (second[s, f, j]: j covers a maximiser set of P \\ f)."""
    k = rows.shape[0]
    samples = index.shape[0]
    excluded = np.empty((slots, total_bins))
    second = np.zeros((samples, k, k), np.bool_)
    unused = np.zeros((1, 1), np.bool_)
    widest = widest_block(block_bins)
    for sample in prange(samples):
        allowed = np.ones(k, np.bool_)
        gathered = np.empty((widest, k * (k + 1) // 2))
        for founder in range(k):
            slot = index[sample, founder]
            if slot < 0:
                continue
            allowed[founder] = False
            first, other = pair_lists(allowed)
            forward(
                flat,
                block_start,
                block_haps,
                block_bins,
                rows,
                first,
                other,
                penalties,
                sample,
                excluded[slot],
                second[sample, founder],
                unused,
                True,
                False,
                gathered,
            )
            allowed[founder] = True
    return excluded, second


@kernel(overloads=overloads_for(__name__, "region_source"), cache=True, nogil=True)
def region_source(index, second, pairs, sample, a, b, k):
    """Where G^{-F} of one sample lives, F = {a, b} (a < b; -1 = absent).

    0: the full forward; 1: a stored single exclusion (slot); 2: recompute
    (P \\ {a, b} has a maximiser set covered by F); 3: P \\ F is empty.
    """
    removed = (1 if a >= 0 else 0) + (1 if b >= 0 else 0)
    if removed == k:
        return 3, -1
    if a < 0:
        return 0, -1
    if b < 0:
        slot = index[sample, a]
        return (1, slot) if slot >= 0 else (0, -1)
    slot_a = index[sample, a]
    slot_b = index[sample, b]
    if slot_a >= 0 and not second[sample, a, b]:
        return 1, slot_a
    if slot_b >= 0 and not second[sample, b, a]:
        return 1, slot_b
    if slot_a >= 0 or slot_b >= 0:
        return 2, -1
    return (2, -1) if pairs[sample, a, b] else (0, -1)


@kernel(overloads=overloads_for(__name__, "_gather_move"), cache=True, nogil=True)
def _gather_move(flat, base, haps, bins, r1, r2, pair, rows, block, removed_a, removed_b, gathered):
    """gathered[t, z]: the emissions of a move's new states at every bin t of one block, in
    _two_region's state order: (r1, x) [and (r2, x)] for every retained row x, then (r1, r1)
    [, (r1, r2), (r2, r2)] (EmissionLayout values, base: the block's first value of the sample).
    Returns the number of new states."""
    k = rows.shape[0]
    z = 0
    for x in range(k):
        if x == removed_a or x == removed_b:
            continue
        source = rows[x, block]
        at = base + pair_index(r1, source) * bins
        for marker in range(bins):
            gathered[marker, z] = flat[at + marker]
        z += 1
        if pair:
            at = base + pair_index(r2, source) * bins
            for marker in range(bins):
                gathered[marker, z] = flat[at + marker]
            z += 1
    at = base + pair_index(r1, r1) * bins
    for marker in range(bins):
        gathered[marker, z] = flat[at + marker]
    z += 1
    if pair:
        at = base + pair_index(r1, r2) * bins
        other = base + pair_index(r2, r2) * bins
        for marker in range(bins):
            gathered[marker, z] = flat[at + marker]
            gathered[marker, z + 1] = flat[other + marker]
        z += 2
    return z


@kernel(overloads=overloads_for(__name__, "_two_region"), cache=True, nogil=True)
def _two_region(
    flat,
    block_start,
    block_haps,
    block_bins,
    rows,
    penalties,
    sample,
    region,
    has_region,
    removed_a,
    removed_b,
    new_paths,
    new_first,
    new_second,
    values_buffer,
    gathered,
):
    pair = new_second >= 0
    a_value = -np.inf
    count = 0
    t = 0
    for block in range(len(block_start)):
        haps, bins = block_haps[block], block_bins[block]
        r1 = new_paths[new_first, block]
        r2 = new_paths[new_second, block] if pair else r1
        count = _gather_move(
            flat,
            block_start[block] + sample * (haps * (haps + 1) // 2) * bins,
            haps,
            bins,
            r1,
            r2,
            pair,
            rows,
            block,
            removed_a,
            removed_b,
            gathered,
        )
        for marker in range(bins):
            if t == 0:
                a_value = region[0] if has_region else -np.inf
                for z in range(count):
                    values_buffer[z] = gathered[marker, z]
            else:
                best = max_range(values_buffer, 0, count, a_value)
                if has_region:
                    a_value = best + (region[t] - region[t - 1])
                switch = best - penalties[t]
                for z in range(count):
                    value = values_buffer[z]
                    values_buffer[z] = (value if value > switch else switch) + gathered[marker, z]
            t += 1
    return max_range(values_buffer, 0, count, a_value) if t > 0 else -np.inf


@kernel(overloads=overloads_for(__name__, "move_bounds"), cache=True, parallel=True, nogil=True)
def move_bounds(
    flat,
    block_start,
    block_haps,
    block_bins,
    rows,
    penalties,
    total_bins,
    forward_values,
    index,
    excluded,
    second,
    pairs,
    new_rows,
    first_removed,
    second_removed,
    sample_ids,
):
    """Per-sample two-region bounds of one move, for the samples sample_ids.

    The move replaces the panel rows first_removed < second_removed (or -1) by the
    one or two local paths new_rows (rows of a 2-d array).
    """
    k = rows.shape[0]
    a = first_removed
    b = second_removed
    second_new = 1 if new_rows.shape[0] > 1 else -1
    result = np.empty(len(sample_ids))
    widest = widest_block(block_bins)
    for position in prange(len(sample_ids)):
        sample = sample_ids[position]
        values_buffer = np.empty(2 * k + 3)
        gathered = np.empty((widest, 2 * k + 3))
        source, slot = region_source(index, second, pairs, sample, a, b, k)
        if source == 1:
            region = excluded[slot]
        elif source == 2:
            region = np.empty(total_bins)
            allowed = np.ones(k, np.bool_)
            allowed[a] = False
            allowed[b] = False
            first, other = pair_lists(allowed)
            forward(
                flat,
                block_start,
                block_haps,
                block_bins,
                rows,
                first,
                other,
                penalties,
                sample,
                region,
                np.zeros(1, np.bool_),
                np.zeros((1, 1), np.bool_),
                False,
                False,
                np.empty((widest, len(first))),
            )
        else:
            region = forward_values[sample]
        result[position] = _two_region(
            flat,
            block_start,
            block_haps,
            block_bins,
            rows,
            penalties,
            sample,
            region,
            source != 3,
            a,
            b,
            new_rows,
            0,
            second_new,
            values_buffer,
            gathered,
        )
    return result


@kernel(overloads=overloads_for(__name__, "_meet"), cache=True, nogil=True)
def _meet(state, beta, count):
    """The move's bound from the state before a point and the backward vector after it."""
    best = -np.inf
    for z in range(count + 1):
        value = state[z] + beta[z]
        if value > best:
            best = value
    return best


@kernel(overloads=overloads_for(__name__, "_gather_panel_block"), cache=True, nogil=True)
def _gather_panel_block(flat, b0, block_bins_b, m0, m_len, rows, block, p_first, p_second, E_blk, E_sym):
    """Gather one bin tile [m0, m0 + m_len) of a sample's panel-pair emissions into E_blk and symmetric E_sym."""
    n_pairs = len(p_first)
    for z in range(n_pairs):
        u = p_first[z]
        v = p_second[z]
        at = b0 + pair_index(rows[u, block], rows[v, block]) * block_bins_b + m0
        for m in range(m_len):
            val = flat[at + m]
            E_blk[m, z] = val
            E_sym[m, u, v] = val
            E_sym[m, v, u] = val


@kernel(overloads=overloads_for(__name__, "_step_forward_regions"), cache=True, nogil=True)
def _step_forward_regions(
    E_blk,
    bins,
    t,
    penalties,
    G,
    p_first,
    p_second,
    touch,
    k,
    S_full,
    run_anchors,
    n_anchors,
    anchor_founders,
    anchor_off,
    anchor_queries,
    q_partner,
    n_free,
    free_queries,
    q_a,
    q_b,
    S_anchor,
    best_anchor,
    scores_q,
    best_q,
    diverged,
    pair_regions,
):
    """Advance S_full and anchor-grouped (plus lazy-diverging free) source-2 pair-excluded forwards over one tile."""
    n_pairs = len(p_first)
    total_bins = len(penalties)
    max_z = np.empty(n_pairs if (run_anchors and n_free > 0) else 1, np.int64)
    for m in range(bins):
        gt = t + m
        if gt == 0:
            for z in range(n_pairs):
                S_full[z] = E_blk[m, z]
        else:
            sw_full = G[gt - 1] - penalties[gt]
            for z in range(n_pairs):
                val = S_full[z]
                S_full[z] = (val if val > sw_full else sw_full) + E_blk[m, z]

        if not run_anchors:
            continue
        has_next = gt + 1 < total_bins
        next_pen = penalties[gt + 1] if has_next else 0.0
        for ai in range(n_anchors):
            a = anchor_founders[ai]
            if gt == 0:
                for z in range(n_pairs):
                    S_anchor[ai, z] = E_blk[m, z]
            else:
                sw_a = best_anchor[ai] - penalties[gt]
                for z in range(n_pairs):
                    val = S_anchor[ai, z]
                    S_anchor[ai, z] = (val if val > sw_a else sw_a) + E_blk[m, z]
            for x in range(k):
                S_anchor[ai, touch[a, x]] = -np.inf
            best_a = -np.inf
            c0 = -1
            c1 = -1
            for z in range(n_pairs):
                val = S_anchor[ai, z]
                if val > best_a:
                    best_a = val
                    c0 = p_first[z]
                    c1 = p_second[z]
                    if c1 == c0:
                        c1 = -1
                elif val == best_a:
                    uz = p_first[z]
                    vz = p_second[z]
                    if c0 >= 0 and c0 != uz and c0 != vz:
                        c0 = -1
                    if c1 >= 0 and c1 != uz and c1 != vz:
                        c1 = -1
            best_anchor[ai] = best_a

            for qi in range(anchor_off[ai], anchor_off[ai + 1]):
                q = anchor_queries[qi]
                b = q_partner[q]
                if not diverged[q]:
                    if b != c0 and b != c1:
                        pair_regions[q, gt] = best_a
                    else:
                        diverged[q] = True
                        for z in range(n_pairs):
                            scores_q[q, z] = S_anchor[ai, z]
                        for x in range(k):
                            scores_q[q, touch[b, x]] = -np.inf
                        bq = max_range(scores_q[q], 0, n_pairs, -np.inf)
                        best_q[q] = bq
                        pair_regions[q, gt] = bq
                else:
                    sw_q = best_q[q] - penalties[gt]
                    for z in range(n_pairs):
                        val = scores_q[q, z]
                        scores_q[q, z] = (val if val > sw_q else sw_q) + E_blk[m, z]
                    for x in range(k):
                        scores_q[q, touch[a, x]] = -np.inf
                        scores_q[q, touch[b, x]] = -np.inf
                    bq = max_range(scores_q[q], 0, n_pairs, -np.inf)
                    best_q[q] = bq
                    pair_regions[q, gt] = bq
                    if bq == best_a and has_next:
                        sw_next = best_a - next_pen
                        same = True
                        for z in range(n_pairs):
                            if p_first[z] != b and p_second[z] != b:
                                sq = scores_q[q, z]
                                sa = S_anchor[ai, z]
                                if sq != sa and (sq > sw_next or sa > sw_next):
                                    same = False
                                    break
                        if same:
                            diverged[q] = False
        if n_free > 0:
            best_full = -np.inf
            n_max = 0
            for z in range(n_pairs):
                val = S_full[z]
                if val > best_full:
                    best_full = val
                    max_z[0] = z
                    n_max = 1
                elif val == best_full:
                    max_z[n_max] = z
                    n_max += 1
            for fi in range(n_free):
                q = free_queries[fi]
                fa = q_a[q]
                fb = q_b[q]
                if not diverged[q]:
                    covered = True
                    for mi in range(n_max):
                        mz = max_z[mi]
                        uz = p_first[mz]
                        vz = p_second[mz]
                        if uz != fa and vz != fa and uz != fb and vz != fb:
                            covered = False
                            break
                    if not covered:
                        pair_regions[q, gt] = best_full
                    else:
                        diverged[q] = True
                        for z in range(n_pairs):
                            scores_q[q, z] = S_full[z]
                        for x in range(k):
                            scores_q[q, touch[fa, x]] = -np.inf
                            scores_q[q, touch[fb, x]] = -np.inf
                        bq = max_range(scores_q[q], 0, n_pairs, -np.inf)
                        best_q[q] = bq
                        pair_regions[q, gt] = bq
                else:
                    sw_q = best_q[q] - penalties[gt]
                    for z in range(n_pairs):
                        val = scores_q[q, z]
                        scores_q[q, z] = (val if val > sw_q else sw_q) + E_blk[m, z]
                    for x in range(k):
                        scores_q[q, touch[fa, x]] = -np.inf
                        scores_q[q, touch[fb, x]] = -np.inf
                    bq = max_range(scores_q[q], 0, n_pairs, -np.inf)
                    best_q[q] = bq
                    pair_regions[q, gt] = bq
                    if bq == best_full and has_next:
                        sw_next = best_full - next_pen
                        same = True
                        for z in range(n_pairs):
                            uz = p_first[z]
                            vz = p_second[z]
                            if uz != fa and vz != fa and uz != fb and vz != fb:
                                sq = scores_q[q, z]
                                sf = S_full[z]
                                if sq != sf and (sq > sw_next or sf > sw_next):
                                    same = False
                                    break
                        if same:
                            diverged[q] = False


@kernel(overloads=overloads_for(__name__, "_advance_cov_and_decoupled"), cache=True, nogil=True)
def _advance_cov_and_decoupled(E_blk, E_sym, bins, f, region, has_region, t0, penalties, state, need_S, S_f, n_pairs, k):
    """Advance covered single-path DP for founder f and optionally its decoupled S_f[n_pairs] state."""
    for m in range(bins):
        t = t0 + m
        if t == 0:
            state[0] = region[0] if has_region else -np.inf
            for x in range(k):
                state[1 + x] = E_sym[m, f, x]
            if need_S:
                for z in range(n_pairs):
                    S_f[z] = E_blk[m, z]
        else:
            best = max_range(state, 1, k + 1, state[0])
            if has_region:
                state[0] = best + (region[t] - region[t - 1])
            sw = best - penalties[t]
            for x in range(k):
                v = state[1 + x]
                state[1 + x] = (v if v > sw else sw) + E_sym[m, f, x]
            if need_S:
                for z in range(n_pairs):
                    v = S_f[z]
                    S_f[z] = (v if v > sw else sw) + E_blk[m, z]


@kernel(overloads=overloads_for(__name__, "_advance_block_sym_splice"), cache=True, nogil=True)
def _advance_block_sym_splice(E_sym, bins, f, g, region, has_region, t0, penalties, state, k):
    """Advance splice two-region DP for pair (f, g) over one bin tile using symmetric E_sym."""
    for m in range(bins):
        t = t0 + m
        if t == 0:
            state[0] = region[0] if has_region else -np.inf
            for x in range(k):
                state[1 + x] = E_sym[m, f, x]
                state[1 + k + x] = E_sym[m, g, x]
            state[1 + k + f] = -np.inf
        else:
            best = max_range(state, 1, 2 * k + 1, state[0])
            if has_region:
                state[0] = best + (region[t] - region[t - 1])
            sw = best - penalties[t]
            for x in range(k):
                v1 = state[1 + x]
                state[1 + x] = (v1 if v1 > sw else sw) + E_sym[m, f, x]
                v2 = state[1 + k + x]
                state[1 + k + x] = (v2 if v2 > sw else sw) + E_sym[m, g, x]
            state[1 + k + f] = -np.inf


@kernel(overloads=overloads_for(__name__, "_retreat_cov_and_decoupled"), cache=True, nogil=True)
def _retreat_cov_and_decoupled(
    E_blk, E_sym, bins, f, region, has_region, t0, penalties, beta, work,
    need_os, B_os, Gf_last, need_sp, B_sp, n_pairs, k,
):
    """Retreat covered backward vector for founder f and optionally decoupled B_os and B_sp."""
    for m in range(bins - 1, -1, -1):
        t = t0 + m
        if t == 0:
            break
        for x in range(k):
            work[x] = E_sym[m, f, x] + beta[1 + x]
        work[f] = E_sym[m, f, f] + beta[1 + f]
        carry = max_range(work, 0, k, -np.inf) - penalties[t]
        if has_region:
            val = (region[t] - region[t - 1]) + beta[0]
            if val > carry:
                carry = val
            beta[0] = carry
        for x in range(k):
            v = work[x]
            beta[1 + x] = v if v > carry else carry
        if need_os:
            carry_os = Gf_last - region[t - 1]
            for z in range(n_pairs):
                v = E_blk[m, z] + B_os[z]
                B_os[z] = v if v > carry_os else carry_os
        if need_sp:
            for z in range(n_pairs):
                v = E_blk[m, z] + B_sp[z]
                B_sp[z] = v if v > carry else carry


@kernel(overloads=overloads_for(__name__, "_retreat_block_sym_splice"), cache=True, nogil=True)
def _retreat_block_sym_splice(E_sym, bins, f, g, region, has_region, t0, penalties, beta, work, k):
    """Retreat splice backward vector (swapped rows g, f) over one bin tile."""
    for m in range(bins - 1, -1, -1):
        t = t0 + m
        if t == 0:
            break
        for x in range(k):
            work[x] = E_sym[m, g, x] + beta[1 + x]
            work[k + x] = E_sym[m, f, x] + beta[1 + k + x]
        work[f] = E_sym[m, g, g] + beta[1 + f]
        work[g] = E_sym[m, g, f] + beta[1 + g]
        work[k + g] = E_sym[m, f, f] + beta[1 + k + g]
        work[k + f] = -np.inf
        carry = max_range(work, 0, 2 * k, -np.inf) - penalties[t]
        if has_region:
            val = (region[t] - region[t - 1]) + beta[0]
            if val > carry:
                carry = val
            beta[0] = carry
        for x in range(k):
            v1 = work[x]
            beta[1 + x] = v1 if v1 > carry else carry
            v2 = work[k + x]
            beta[1 + k + x] = v2 if v2 > carry else carry
        beta[1 + k + f] = -np.inf


@kernel(overloads=overloads_for(__name__, "_eval_local_block"), cache=True, nogil=True)
def _eval_local_block(
    flat,
    b0,
    bins,
    block,
    t0,
    rows,
    penalties,
    G,
    index,
    excluded,
    sample,
    has_single,
    lo_b,
    hi_b,
    local_sorted,
    prefix,
    suffix,
    loc_em,
    loc_states,
    result,
    k,
):
    """Evaluate all row-sorted local moves in one block in _EMISSION_TILE bin tiles, using a
    single-gather shared-switch-entry DP for uncovered non-carry-over founders and falling back
    to exact per-founder DP only for covered, carry-over or uniquely-driving founders."""
    if lo_b >= hi_b:
        return
    if bins == 0:
        last_block = prefix.shape[1] - 1
        for p in range(lo_b, hi_b):
            col = local_sorted[p, 0]
            f = local_sorted[p, 1]
            if t0 == 0:
                result[sample, col] = max_range(prefix[f, last_block], 0, k + 1, -np.inf)
            else:
                result[sample, col] = _meet(prefix[f, block - 1], suffix[f, block], k)
        return

    can_share = np.zeros(k, np.bool_)
    if has_single:
        if t0 == 0:
            for f in range(k):
                if index[sample, f] < 0:
                    can_share[f] = True
        elif penalties[t0] >= 0.0:
            sw0 = G[t0 - 1] - penalties[t0]
            for f in range(k):
                if index[sample, f] < 0:
                    ok = True
                    for x in range(k):
                        if prefix[f, block - 1, 1 + x] > sw0:
                            ok = False
                            break
                    can_share[f] = ok

    shared = np.empty(k + 2, np.float64)
    drives = np.zeros(k, np.bool_)
    fallback_idx = np.empty(k, np.int64)
    fast_idx = np.empty(k, np.int64)
    rerun_idx = np.empty(k, np.int64)

    i = lo_b
    while i < hi_b:
        row = local_sorted[i, 3]
        end_r = i + 1
        while end_r < hi_b and local_sorted[end_r, 3] == row:
            end_r += 1
        chunk_lo = i
        while chunk_lo < end_r:
            chunk_hi = chunk_lo + k
            if chunk_hi > end_r:
                chunk_hi = end_r
            n_fast = 0
            n_fall = 0
            for p in range(chunk_lo, chunk_hi):
                f = local_sorted[p, 1]
                if can_share[f]:
                    fast_idx[n_fast] = p
                    n_fast += 1
                else:
                    fallback_idx[n_fall] = p
                    n_fall += 1
            use_shared = n_fast >= 2
            if not use_shared:
                for fi in range(n_fast):
                    fallback_idx[n_fall] = fast_idx[fi]
                    n_fall += 1
                n_fast = 0

            if use_shared:
                for x in range(k):
                    drives[x] = False
                if t0 > 0:
                    shared[0] = G[t0 - 1]
                    sw0 = G[t0 - 1] - penalties[t0]
                    for x in range(k + 1):
                        shared[1 + x] = sw0
            if t0 > 0 and n_fall > 0:
                for c in range(n_fall):
                    f = local_sorted[fallback_idx[c], 1]
                    for z in range(k + 1):
                        loc_states[c, z] = prefix[f, block - 1, z]

            for m0 in range(0, bins, _EMISSION_TILE):
                m_len = _EMISSION_TILE if bins - m0 > _EMISSION_TILE else bins - m0
                tile_t = t0 + m0
                for x in range(k):
                    at = b0 + pair_index(row, rows[x, block]) * bins + m0
                    for m in range(m_len):
                        loc_em[m, x] = flat[at + m]
                at = b0 + pair_index(row, row) * bins + m0
                for m in range(m_len):
                    loc_em[m, k] = flat[at + m]
                if use_shared:
                    for m in range(m_len):
                        gt = tile_t + m
                        if gt == 0:
                            shared[0] = G[0]
                            for x in range(k + 1):
                                shared[1 + x] = loc_em[m, x]
                        else:
                            best = shared[0]
                            unique_x = -1
                            tied_or_other = True
                            v_self = shared[1 + k]
                            if v_self > best:
                                best = v_self
                            for x in range(k):
                                vx = shared[1 + x]
                                if vx > best:
                                    best = vx
                                    unique_x = x
                                    tied_or_other = False
                                elif vx == best:
                                    tied_or_other = True
                            if unique_x >= 0 and not tied_or_other:
                                drives[unique_x] = True
                            shared[0] = best + (G[gt] - G[gt - 1])
                            sw = best - penalties[gt]
                            for x in range(k + 1):
                                v = shared[1 + x]
                                shared[1 + x] = (v if v > sw else sw) + loc_em[m, x]
                for c in range(n_fall):
                    f = local_sorted[fallback_idx[c], 1]
                    slot = index[sample, f]
                    region = excluded[slot] if slot >= 0 else G
                    for m in range(m_len):
                        gt = tile_t + m
                        if gt == 0:
                            loc_states[c, 0] = region[0] if has_single else -np.inf
                            for x in range(k):
                                loc_states[c, 1 + x] = loc_em[m, k] if x == f else loc_em[m, x]
                        else:
                            best = max_range(loc_states[c], 1, k + 1, loc_states[c, 0])
                            if has_single:
                                loc_states[c, 0] = best + (region[gt] - region[gt - 1])
                            sw = best - penalties[gt]
                            vf = loc_states[c, 1 + f]
                            for x in range(k):
                                v = loc_states[c, 1 + x]
                                loc_states[c, 1 + x] = (v if v > sw else sw) + loc_em[m, x]
                            loc_states[c, 1 + f] = (vf if vf > sw else sw) + loc_em[m, k]

            for c in range(n_fall):
                p = fallback_idx[c]
                result[sample, local_sorted[p, 0]] = _meet(loc_states[c], suffix[local_sorted[p, 1], block], k)

            n_rerun = 0
            for fi in range(n_fast):
                p = fast_idx[fi]
                f = local_sorted[p, 1]
                if drives[f]:
                    rerun_idx[n_rerun] = p
                    n_rerun += 1
                else:
                    col = local_sorted[p, 0]
                    best = shared[0] + suffix[f, block, 0]
                    val_self = shared[1 + k] + suffix[f, block, 1 + f]
                    if val_self > best:
                        best = val_self
                    for x in range(k):
                        if x == f:
                            continue
                        val = shared[1 + x] + suffix[f, block, 1 + x]
                        if val > best:
                            best = val
                    result[sample, col] = best

            if n_rerun > 0:
                if t0 > 0:
                    for c in range(n_rerun):
                        f = local_sorted[rerun_idx[c], 1]
                        for z in range(k + 1):
                            loc_states[c, z] = prefix[f, block - 1, z]
                for m0 in range(0, bins, _EMISSION_TILE):
                    m_len = _EMISSION_TILE if bins - m0 > _EMISSION_TILE else bins - m0
                    tile_t = t0 + m0
                    for x in range(k):
                        at = b0 + pair_index(row, rows[x, block]) * bins + m0
                        for m in range(m_len):
                            loc_em[m, x] = flat[at + m]
                    at = b0 + pair_index(row, row) * bins + m0
                    for m in range(m_len):
                        loc_em[m, k] = flat[at + m]
                    for c in range(n_rerun):
                        f = local_sorted[rerun_idx[c], 1]
                        for m in range(m_len):
                            gt = tile_t + m
                            if gt == 0:
                                loc_states[c, 0] = G[0]
                                for x in range(k):
                                    loc_states[c, 1 + x] = loc_em[m, k] if x == f else loc_em[m, x]
                            else:
                                best = max_range(loc_states[c], 1, k + 1, loc_states[c, 0])
                                loc_states[c, 0] = best + (G[gt] - G[gt - 1])
                                sw = best - penalties[gt]
                                vf = loc_states[c, 1 + f]
                                for x in range(k):
                                    v = loc_states[c, 1 + x]
                                    loc_states[c, 1 + x] = (v if v > sw else sw) + loc_em[m, x]
                                loc_states[c, 1 + f] = (vf if vf > sw else sw) + loc_em[m, k]
                for c in range(n_rerun):
                    p = rerun_idx[c]
                    result[sample, local_sorted[p, 0]] = _meet(loc_states[c], suffix[local_sorted[p, 1], block], k)
            chunk_lo = chunk_hi
        i = end_r


@kernel(overloads=overloads_for(__name__, "_structural_bounds_sample"), cache=True, nogil=True)
def _structural_bounds_sample(
    sample,
    flat,
    block_start,
    block_haps,
    block_bins,
    rows,
    penalties,
    total_bins,
    forward_values,
    index,
    excluded,
    second,
    pairs,
    offsets,
    active,
    onesided_any,
    onesided_table,
    splice_any,
    splice_table,
    p_first,
    p_second,
    touch,
    local_block_off,
    local_sorted,
    widest,
    result,
):
    """Compute all structural bounds for one sample using G-decoupling, f0-decoupling,
    anchor-grouped / compact-segment source-2 forwards, shared-switch local evaluation,
    and bounded-scratch streaming."""
    k, blocks = rows.shape
    if total_bins == 0 or blocks == 0:
        for col in range(result.shape[1]):
            result[sample, col] = -np.inf
        return
    n_pairs = len(p_first)
    has_single = k > 1
    G = forward_values[sample]
    G_last = G[total_bins - 1]
    base = np.empty(blocks, np.int64)
    for block in range(blocks):
        pairs_in_block = block_haps[block] * (block_haps[block] + 1) // 2
        base[block] = block_start[block] + sample * pairs_in_block * block_bins[block]

    cov_of_f = np.full(k, -1, np.int64)
    cov_founders = np.empty(k, np.int64)
    cov_need_os = np.zeros(k, np.bool_)
    cov_need_sp = np.zeros(k, np.bool_)
    n_cov = 0
    for f in range(k):
        covered_f = index[sample, f] >= 0 or not has_single
        need_here = active[f] and covered_f
        if covered_f:
            for g in range(k):
                if onesided_any[f, g]:
                    need_here = True
                    if has_single and g != f:
                        cov_need_os[f] = True
        if need_here:
            cov_of_f[f] = n_cov
            cov_founders[n_cov] = f
            n_cov += 1

    pair_slots = np.full((k, k), -1, np.int64)
    query_count = 0
    src0_splice_count = 0
    src1_splice_count = 0
    rem_splice_count = 0
    for f in range(k):
        for g in range(f + 1, k):
            if splice_any[f, g]:
                src, slot = region_source(index, second, pairs, sample, f, g, k)
                if src == 0:
                    src0_splice_count += 1
                elif src == 1:
                    anc = f if index[sample, f] == slot else g
                    if cov_of_f[anc] < 0:
                        cov_of_f[anc] = n_cov
                        cov_founders[n_cov] = anc
                        n_cov += 1
                    cov_need_sp[anc] = True
                    src1_splice_count += 1
                else:
                    rem_splice_count += 1
                    if src == 2:
                        pair_slots[f, g] = query_count
                        query_count += 1

    segments = choose_segments(k, total_bins, query_count)
    segment_values = np.empty((0, 0))
    if segments:
        qa = np.empty(query_count, np.int64)
        qb = np.empty(query_count, np.int64)
        for f in range(k):
            for g in range(f + 1, k):
                at = pair_slots[f, g]
                if at >= 0:
                    qa[at], qb[at] = f, g
        segment_values = segment_regions(flat, block_start, block_haps, block_bins, rows, penalties, sample, qa, qb)

    run_anchors = query_count > 0 and not segments
    q_alloc = query_count if run_anchors else 0
    pair_regions = np.empty((q_alloc, total_bins))
    anchor_of_f = np.full(k, -1, np.int64)
    anchor_founders = np.empty(k, np.int64)
    n_anchors = np.int64(0)
    q_anchor = np.full(q_alloc, -1, np.int64)
    q_partner = np.full(q_alloc, -1, np.int64)
    q_a = np.empty(q_alloc, np.int64)
    q_b = np.empty(q_alloc, np.int64)
    anchor_counts = np.zeros(k, np.int64)
    n_free = np.int64(0)
    if run_anchors:
        for f in range(k):
            for g in range(f + 1, k):
                q = pair_slots[f, g]
                if q < 0:
                    continue
                q_a[q] = f
                q_b[q] = g
                if index[sample, f] >= 0 and second[sample, f, g]:
                    anc, part = f, g
                elif index[sample, g] >= 0 and second[sample, g, f]:
                    anc, part = g, f
                else:
                    anc, part = -1, -1
                if anc >= 0:
                    ai = anchor_of_f[anc]
                    if ai < 0:
                        ai = n_anchors
                        anchor_of_f[anc] = ai
                        anchor_founders[ai] = anc
                        n_anchors += 1
                    q_anchor[q] = ai
                    q_partner[q] = part
                    anchor_counts[ai] += 1
                else:
                    n_free += 1
    anchor_off = np.zeros(n_anchors + 1, np.int64)
    for ai in range(n_anchors):
        anchor_off[ai + 1] = anchor_off[ai] + anchor_counts[ai]
    anchor_queries = np.empty(anchor_off[n_anchors], np.int64)
    free_queries = np.empty(n_free, np.int64)
    acur = anchor_off[:-1].copy()
    fcur = 0
    if run_anchors:
        for q in range(query_count):
            ai = q_anchor[q]
            if ai >= 0:
                anchor_queries[acur[ai]] = q
                acur[ai] += 1
            else:
                free_queries[fcur] = q
                fcur += 1

    s0_f = np.empty(src0_splice_count, np.int64)
    s0_g = np.empty(src0_splice_count, np.int64)
    s1_f = np.empty(src1_splice_count, np.int64)
    s1_g = np.empty(src1_splice_count, np.int64)
    s1_anc_ci = np.empty(src1_splice_count, np.int64)
    s1_other = np.empty(src1_splice_count, np.int64)
    rem_sp_f = np.empty(rem_splice_count, np.int64)
    rem_sp_g = np.empty(rem_splice_count, np.int64)
    rem_sp_src = np.empty(rem_splice_count, np.int64)
    si0 = 0
    si1 = 0
    ri = 0
    for f in range(k):
        for g in range(f + 1, k):
            if splice_any[f, g]:
                src, slot = region_source(index, second, pairs, sample, f, g, k)
                if src == 0:
                    s0_f[si0] = f
                    s0_g[si0] = g
                    si0 += 1
                elif src == 1:
                    anc = f if index[sample, f] == slot else g
                    oth = g if anc == f else f
                    s1_f[si1] = f
                    s1_g[si1] = g
                    s1_anc_ci[si1] = cov_of_f[anc]
                    s1_other[si1] = oth
                    si1 += 1
                else:
                    rem_sp_f[ri] = f
                    rem_sp_g[ri] = g
                    rem_sp_src[ri] = src
                    ri += 1

    tile_cap = widest if widest < _EMISSION_TILE else _EMISSION_TILE
    E_blk = np.empty((tile_cap, n_pairs))
    E_sym = np.empty((tile_cap, k, k))
    E_sym_bin0 = np.empty((k, k))
    S_block = np.empty((blocks, k, k))
    S_full = np.empty(n_pairs)
    prefix = np.empty((k, blocks, k + 1))
    suffix = np.empty((k, blocks, k + 1))

    cov_state = np.empty((n_cov, k + 1))
    n_cov_sp = 0
    cov_sp_id = np.full(n_cov, -1, np.int64)
    for ci in range(n_cov):
        if cov_need_sp[cov_founders[ci]]:
            cov_sp_id[ci] = n_cov_sp
            n_cov_sp += 1
    cov_sp_ci = np.empty(n_cov_sp, np.int64)
    for ci in range(n_cov):
        if cov_sp_id[ci] >= 0:
            cov_sp_ci[cov_sp_id[ci]] = ci

    b_slots = blocks - 1 if blocks > 1 else 1
    scov_row_bytes = b_slots * n_pairs * 8
    scov_cap = _STRUCTURAL_SCOV_BYTES // scov_row_bytes if scov_row_bytes > 0 else n_cov_sp
    if scov_cap < 1:
        scov_cap = 1
    scov_pass1 = n_cov_sp if n_cov_sp < scov_cap else scov_cap
    S_cov_cur = np.empty((scov_pass1, n_pairs))
    S_cov_block = np.empty((scov_pass1, b_slots, n_pairs))
    dummy_vec = np.empty(1)

    sp_row_bytes = b_slots * (2 * k + 1) * 8
    sp_cap = _STRUCTURAL_SP_BYTES // sp_row_bytes if sp_row_bytes > 0 else rem_splice_count
    if sp_cap < 1:
        sp_cap = 1
    sp_pass1 = rem_splice_count if rem_splice_count < sp_cap else sp_cap
    sp_prefix = np.empty((sp_pass1, b_slots, 2 * k + 1))
    sp_state = np.empty((sp_pass1, 2 * k + 1))

    S_anchor = np.empty((n_anchors, n_pairs))
    best_anchor = np.empty(n_anchors)
    scores_q = np.empty((q_alloc, n_pairs))
    best_q = np.empty(q_alloc)
    diverged = np.zeros(q_alloc, np.bool_)

    # Pass 1: forward sweep over blocks in _EMISSION_TILE tiles.
    for block in range(blocks):
        bins = block_bins[block]
        t0 = offsets[block]
        end_bin = t0 + bins - 1
        for m0 in range(0, bins, _EMISSION_TILE):
            m_len = _EMISSION_TILE if bins - m0 > _EMISSION_TILE else bins - m0
            tile_t = t0 + m0
            _gather_panel_block(flat, base[block], bins, m0, m_len, rows, block, p_first, p_second, E_blk, E_sym)
            if tile_t == 0 and m_len > 0:
                for u in range(k):
                    for v in range(k):
                        E_sym_bin0[u, v] = E_sym[0, u, v]
            _step_forward_regions(
                E_blk,
                m_len,
                tile_t,
                penalties,
                G,
                p_first,
                p_second,
                touch,
                k,
                S_full,
                run_anchors,
                n_anchors,
                anchor_founders,
                anchor_off,
                anchor_queries,
                q_partner,
                n_free,
                free_queries,
                q_a,
                q_b,
                S_anchor,
                best_anchor,
                scores_q,
                best_q,
                diverged,
                pair_regions,
            )
            for ci in range(n_cov):
                f = cov_founders[ci]
                slot = index[sample, f]
                region = excluded[slot] if slot >= 0 else G
                sp_id = cov_sp_id[ci]
                need_S = sp_id >= 0 and sp_id < scov_pass1 and block < blocks - 1
                _advance_cov_and_decoupled(
                    E_blk,
                    E_sym,
                    m_len,
                    f,
                    region,
                    has_single,
                    tile_t,
                    penalties,
                    cov_state[ci],
                    need_S,
                    S_cov_cur[sp_id] if need_S else dummy_vec,
                    n_pairs,
                    k,
                )
            if block < blocks - 1:
                for ri in range(sp_pass1):
                    f = rem_sp_f[ri]
                    g = rem_sp_g[ri]
                    src = rem_sp_src[ri]
                    has_pair = src != 3
                    if src == 2 and segments:
                        region = segment_values[:, pair_slots[f, g]]
                    elif src == 2:
                        region = pair_regions[pair_slots[f, g]]
                    else:
                        region = G
                    _advance_block_sym_splice(E_sym, m_len, f, g, region, has_pair, tile_t, penalties, sp_state[ri], k)
        if end_bin >= 0:
            for z in range(n_pairs):
                u, v = p_first[z], p_second[z]
                val = S_full[z]
                S_block[block, u, v] = val
                S_block[block, v, u] = val
            for ci in range(n_cov):
                f = cov_founders[ci]
                for z in range(k + 1):
                    prefix[f, block, z] = cov_state[ci, z]
                sp_id = cov_sp_id[ci]
                if sp_id >= 0 and sp_id < scov_pass1 and block < blocks - 1:
                    for z in range(n_pairs):
                        S_cov_block[sp_id, block, z] = S_cov_cur[sp_id, z]
            if block < blocks - 1:
                for ri in range(sp_pass1):
                    for z in range(2 * k + 1):
                        sp_prefix[ri, block, z] = sp_state[ri, z]
        else:
            for u in range(k):
                for v in range(k):
                    S_block[block, u, v] = -np.inf
            for ci in range(n_cov):
                f = cov_founders[ci]
                for z in range(k + 1):
                    prefix[f, block, z] = -np.inf

    if has_single:
        for f in range(k):
            if active[f] and index[sample, f] < 0:
                for block in range(blocks):
                    end_bin = offsets[block] + block_bins[block] - 1
                    if end_bin >= 0:
                        prefix[f, block, 0] = G[end_bin]
                        for x in range(k):
                            prefix[f, block, 1 + x] = S_block[block, f, x]
                    else:
                        for z in range(k + 1):
                            prefix[f, block, z] = -np.inf

    # Pass 2: backward sweep over blocks in reverse _EMISSION_TILE tiles (no B_block allocation).
    B_full = np.zeros(n_pairs)
    cov_beta = np.zeros((n_cov, k + 1))
    if not has_single:
        for ci in range(n_cov):
            cov_beta[ci, 0] = -np.inf
    for ci in range(n_cov):
        f = cov_founders[ci]
        for z in range(k + 1):
            suffix[f, blocks - 1, z] = cov_beta[ci, z]
    if has_single:
        for f in range(k):
            if active[f] and index[sample, f] < 0:
                suffix[f, blocks - 1, 0] = 0.0
                for x in range(k):
                    suffix[f, blocks - 1, 1 + x] = 0.0

    n_cov_os = 0
    cov_os_id = np.full(n_cov, -1, np.int64)
    for ci in range(n_cov):
        if cov_need_os[cov_founders[ci]]:
            cov_os_id[ci] = n_cov_os
            n_cov_os += 1
    B_os_cur = np.zeros((n_cov_os, n_pairs))
    B_sp_cur = np.zeros((scov_pass1, n_pairs))
    sp_beta = np.zeros((sp_pass1, 2 * k + 1))
    for ri in range(sp_pass1):
        if rem_sp_src[ri] == 3:
            sp_beta[ri, 0] = -np.inf
        sp_beta[ri, 1 + k + rem_sp_f[ri]] = -np.inf

    work = np.empty(2 * k + 2)
    loc_em = np.empty((tile_cap, k + 1))
    loc_states = np.empty((k, k + 1))

    for block in range(blocks - 1, -1, -1):
        bins = block_bins[block]
        t0 = offsets[block]
        _eval_local_block(
            flat,
            base[block],
            bins,
            block,
            t0,
            rows,
            penalties,
            G,
            index,
            excluded,
            sample,
            has_single,
            local_block_off[block],
            local_block_off[block + 1],
            local_sorted,
            prefix,
            suffix,
            loc_em,
            loc_states,
            result,
            k,
        )
        if block == 0:
            break
        m_end = bins
        while m_end > 0:
            m0 = m_end - _EMISSION_TILE
            if m0 < 0:
                m0 = 0
            m_len = m_end - m0
            tile_t = t0 + m0
            _gather_panel_block(flat, base[block], bins, m0, m_len, rows, block, p_first, p_second, E_blk, E_sym)
            for m in range(m_len - 1, -1, -1):
                gt = tile_t + m
                if gt == 0:
                    break
                carry = G_last - G[gt - 1]
                for z in range(n_pairs):
                    val = E_blk[m, z] + B_full[z]
                    B_full[z] = val if val > carry else carry
            for ci in range(n_cov):
                f = cov_founders[ci]
                slot = index[sample, f]
                region = excluded[slot] if slot >= 0 else G
                os_id = cov_os_id[ci]
                sp_id = cov_sp_id[ci]
                need_sp = sp_id >= 0 and sp_id < scov_pass1
                Gf_last = region[total_bins - 1] if os_id >= 0 else 0.0
                _retreat_cov_and_decoupled(
                    E_blk,
                    E_sym,
                    m_len,
                    f,
                    region,
                    has_single,
                    tile_t,
                    penalties,
                    cov_beta[ci],
                    work,
                    os_id >= 0,
                    B_os_cur[os_id] if os_id >= 0 else dummy_vec,
                    Gf_last,
                    need_sp,
                    B_sp_cur[sp_id] if need_sp else dummy_vec,
                    n_pairs,
                    k,
                )
            for ri in range(sp_pass1):
                f = rem_sp_f[ri]
                g = rem_sp_g[ri]
                src = rem_sp_src[ri]
                has_pair = src != 3
                if src == 2 and segments:
                    region = segment_values[:, pair_slots[f, g]]
                elif src == 2:
                    region = pair_regions[pair_slots[f, g]]
                else:
                    region = G
                _retreat_block_sym_splice(
                    E_sym, m_len, f, g, region, has_pair, tile_t, penalties, sp_beta[ri], work, k
                )
            m_end = m0

        end_prev = offsets[block] - 1
        if end_prev >= 0:
            if has_single:
                b0_val = G_last - G[end_prev]
                for f in range(k):
                    if active[f] and index[sample, f] < 0:
                        suffix[f, block - 1, 0] = b0_val
                        for x in range(k):
                            suffix[f, block - 1, 1 + x] = B_full[touch[f, x]]
            for ci in range(n_cov):
                f = cov_founders[ci]
                for z in range(k + 1):
                    suffix[f, block - 1, z] = cov_beta[ci, z]
        else:
            for f in range(k):
                for z in range(k + 1):
                    suffix[f, block - 1, z] = 0.0

        # Score G-decoupled (source == 0) onesided moves directly from B_full.
        if has_single:
            for f in range(k):
                if index[sample, f] >= 0:
                    continue
                for g in range(k):
                    if not onesided_any[f, g]:
                        continue
                    col = onesided_table[f, g, block]
                    if col >= 0:
                        if end_prev < 0:
                            result[sample, col] = G_last
                        else:
                            best = G_last
                            val = S_block[block - 1, f, f] + B_full[touch[g, g]]
                            if val > best:
                                best = val
                            for x in range(k):
                                if x == f:
                                    continue
                                val = S_block[block - 1, f, x] + B_full[touch[g, x]]
                                if val > best:
                                    best = val
                            result[sample, col] = best

        # Score G-decoupled (source == 0) splice moves directly from B_full.
        for si0 in range(src0_splice_count):
            f = s0_f[si0]
            g = s0_g[si0]
            col = splice_table[f, g, block]
            if col >= 0:
                if end_prev < 0:
                    result[sample, col] = G_last
                else:
                    best = G_last
                    v1 = S_block[block - 1, f, f] + B_full[touch[g, g]]
                    if v1 > best:
                        best = v1
                    v2 = S_block[block - 1, f, g] + B_full[touch[f, g]]
                    if v2 > best:
                        best = v2
                    v3 = S_block[block - 1, g, g] + B_full[touch[f, f]]
                    if v3 > best:
                        best = v3
                    for x in range(k):
                        if x == f or x == g:
                            continue
                        va = S_block[block - 1, f, x] + B_full[touch[g, x]]
                        if va > best:
                            best = va
                        vb = S_block[block - 1, g, x] + B_full[touch[f, x]]
                        if vb > best:
                            best = vb
                    result[sample, col] = best

        # Score covered onesided moves (f0-decoupled for g != f; identity via cov_beta for g == f).
        for ci in range(n_cov):
            f = cov_founders[ci]
            col_self = onesided_table[f, f, block]
            if col_self >= 0:
                if end_prev < 0:
                    result[sample, col_self] = max_range(prefix[f, blocks - 1], 0, k + 1, -np.inf)
                else:
                    result[sample, col_self] = _meet(prefix[f, block - 1], cov_beta[ci], k)
            os_id = cov_os_id[ci]
            if os_id >= 0:
                Gf = excluded[index[sample, f]]
                Gf_last = Gf[total_bins - 1]
                b0_f = (Gf_last - Gf[end_prev]) if end_prev >= 0 else 0.0
                for g in range(k):
                    if g == f:
                        continue
                    col = onesided_table[f, g, block]
                    if col >= 0:
                        if end_prev < 0:
                            result[sample, col] = Gf_last
                        else:
                            best = prefix[f, block - 1, 0] + b0_f
                            v = prefix[f, block - 1, 1 + f] + B_os_cur[os_id, touch[g, g]]
                            if v > best:
                                best = v
                            for x in range(k):
                                if x == f:
                                    continue
                                v = prefix[f, block - 1, 1 + x] + B_os_cur[os_id, touch[g, x]]
                                if v > best:
                                    best = v
                            result[sample, col] = best

        # Score source-1 f0-decoupled splices in Pass 1/2 chunk [0, scov_pass1).
        for si1 in range(src1_splice_count):
            ci = s1_anc_ci[si1]
            sp_id = cov_sp_id[ci]
            if sp_id >= scov_pass1:
                continue
            f = s1_f[si1]
            g = s1_g[si1]
            col = splice_table[f, g, block]
            if col >= 0:
                anc = cov_founders[ci]
                if end_prev < 0:
                    result[sample, col] = max_range(prefix[anc, blocks - 1], 0, k + 1, -np.inf)
                else:
                    oth = s1_other[si1]
                    best = prefix[anc, block - 1, 0] + cov_beta[ci, 0]
                    v = prefix[anc, block - 1, 1 + anc] + B_sp_cur[sp_id, touch[oth, oth]]
                    if v > best:
                        best = v
                    v = prefix[anc, block - 1, 1 + oth] + cov_beta[ci, 1 + oth]
                    if v > best:
                        best = v
                    v = S_cov_block[sp_id, block - 1, touch[oth, oth]] + cov_beta[ci, 1 + anc]
                    if v > best:
                        best = v
                    for x in range(k):
                        if x == anc or x == oth:
                            continue
                        va = prefix[anc, block - 1, 1 + x] + B_sp_cur[sp_id, touch[oth, x]]
                        if va > best:
                            best = va
                        vb = S_cov_block[sp_id, block - 1, touch[oth, x]] + cov_beta[ci, 1 + x]
                        if vb > best:
                            best = vb
                    result[sample, col] = best

        # Score source-2/3 splices in Pass 1/2 chunk [0, sp_pass1).
        for ri in range(sp_pass1):
            f = rem_sp_f[ri]
            g = rem_sp_g[ri]
            col = splice_table[f, g, block]
            if col >= 0:
                if end_prev < 0:
                    if rem_sp_src[ri] == 3:
                        result[sample, col] = G_last
                    else:
                        r0 = segment_values[0, pair_slots[f, g]] if segments else pair_regions[pair_slots[f, g], 0]
                        best = r0 + sp_beta[ri, 0]
                        v = E_sym_bin0[g, g] + sp_beta[ri, 1 + f]
                        if v > best:
                            best = v
                        v = E_sym_bin0[g, f] + sp_beta[ri, 1 + g]
                        if v > best:
                            best = v
                        v = E_sym_bin0[f, f] + sp_beta[ri, 1 + k + g]
                        if v > best:
                            best = v
                        for x in range(k):
                            if x == f or x == g:
                                continue
                            va = E_sym_bin0[g, x] + sp_beta[ri, 1 + x]
                            if va > best:
                                best = va
                            vb = E_sym_bin0[f, x] + sp_beta[ri, 1 + k + x]
                            if vb > best:
                                best = vb
                        result[sample, col] = best
                else:
                    result[sample, col] = _meet(sp_prefix[ri, block - 1], sp_beta[ri], 2 * k)

    # Overflow streaming for source-1 splice anchors if n_cov_sp > scov_cap (bounded <= _STRUCTURAL_SCOV_BYTES/thr).
    if blocks > 1 and n_cov_sp > scov_pass1:
        tmp_cov_state = np.empty((scov_pass1, k + 1))
        tmp_cov_beta = np.empty((scov_pass1, k + 1))
        sp_lo = scov_pass1
        while sp_lo < n_cov_sp:
            sp_hi = sp_lo + scov_pass1
            if sp_hi > n_cov_sp:
                sp_hi = n_cov_sp
            local_n = sp_hi - sp_lo
            for block in range(blocks - 1):
                bins = block_bins[block]
                t0 = offsets[block]
                end_bin = t0 + bins - 1
                for m0 in range(0, bins, _EMISSION_TILE):
                    m_len = _EMISSION_TILE if bins - m0 > _EMISSION_TILE else bins - m0
                    tile_t = t0 + m0
                    _gather_panel_block(flat, base[block], bins, m0, m_len, rows, block, p_first, p_second, E_blk, E_sym)
                    for li in range(local_n):
                        ci = cov_sp_ci[sp_lo + li]
                        f = cov_founders[ci]
                        region = excluded[index[sample, f]]
                        _advance_cov_and_decoupled(
                            E_blk,
                            E_sym,
                            m_len,
                            f,
                            region,
                            has_single,
                            tile_t,
                            penalties,
                            tmp_cov_state[li],
                            True,
                            S_cov_cur[li],
                            n_pairs,
                            k,
                        )
                if end_bin >= 0:
                    for li in range(local_n):
                        for z in range(n_pairs):
                            S_cov_block[li, block, z] = S_cov_cur[li, z]
            for li in range(local_n):
                for z in range(k + 1):
                    tmp_cov_beta[li, z] = 0.0
                for z in range(n_pairs):
                    B_sp_cur[li, z] = 0.0
            for block in range(blocks - 1, 0, -1):
                bins = block_bins[block]
                t0 = offsets[block]
                m_end = bins
                while m_end > 0:
                    m0 = m_end - _EMISSION_TILE
                    if m0 < 0:
                        m0 = 0
                    m_len = m_end - m0
                    tile_t = t0 + m0
                    _gather_panel_block(flat, base[block], bins, m0, m_len, rows, block, p_first, p_second, E_blk, E_sym)
                    for li in range(local_n):
                        ci = cov_sp_ci[sp_lo + li]
                        f = cov_founders[ci]
                        region = excluded[index[sample, f]]
                        _retreat_cov_and_decoupled(
                            E_blk,
                            E_sym,
                            m_len,
                            f,
                            region,
                            has_single,
                            tile_t,
                            penalties,
                            tmp_cov_beta[li],
                            work,
                            False,
                            dummy_vec,
                            0.0,
                            True,
                            B_sp_cur[li],
                            n_pairs,
                            k,
                        )
                    m_end = m0
                end_prev = offsets[block] - 1
                for si1 in range(src1_splice_count):
                    ci = s1_anc_ci[si1]
                    sp_id = cov_sp_id[ci]
                    if sp_id < sp_lo or sp_id >= sp_hi:
                        continue
                    f = s1_f[si1]
                    g = s1_g[si1]
                    col = splice_table[f, g, block]
                    if col >= 0:
                        anc = cov_founders[ci]
                        if end_prev < 0:
                            result[sample, col] = max_range(prefix[anc, blocks - 1], 0, k + 1, -np.inf)
                        else:
                            li = sp_id - sp_lo
                            oth = s1_other[si1]
                            best = prefix[anc, block - 1, 0] + tmp_cov_beta[li, 0]
                            v = prefix[anc, block - 1, 1 + anc] + B_sp_cur[li, touch[oth, oth]]
                            if v > best:
                                best = v
                            v = prefix[anc, block - 1, 1 + oth] + tmp_cov_beta[li, 1 + oth]
                            if v > best:
                                best = v
                            v = S_cov_block[li, block - 1, touch[oth, oth]] + tmp_cov_beta[li, 1 + anc]
                            if v > best:
                                best = v
                            for x in range(k):
                                if x == anc or x == oth:
                                    continue
                                va = prefix[anc, block - 1, 1 + x] + B_sp_cur[li, touch[oth, x]]
                                if va > best:
                                    best = va
                                vb = S_cov_block[li, block - 1, touch[oth, x]] + tmp_cov_beta[li, 1 + x]
                                if vb > best:
                                    best = vb
                            result[sample, col] = best
            sp_lo = sp_hi

    # Overflow streaming for source-2/3 splices if rem_splice_count > sp_cap (bounded <= _STRUCTURAL_SP_BYTES/thr).
    if blocks > 1 and rem_splice_count > sp_pass1:
        r_lo = sp_pass1
        while r_lo < rem_splice_count:
            r_hi = r_lo + sp_pass1
            if r_hi > rem_splice_count:
                r_hi = rem_splice_count
            r_n = r_hi - r_lo
            for block in range(blocks - 1):
                bins = block_bins[block]
                t0 = offsets[block]
                end_bin = t0 + bins - 1
                for m0 in range(0, bins, _EMISSION_TILE):
                    m_len = _EMISSION_TILE if bins - m0 > _EMISSION_TILE else bins - m0
                    tile_t = t0 + m0
                    _gather_panel_block(flat, base[block], bins, m0, m_len, rows, block, p_first, p_second, E_blk, E_sym)
                    for li in range(r_n):
                        ri = r_lo + li
                        f = rem_sp_f[ri]
                        g = rem_sp_g[ri]
                        src = rem_sp_src[ri]
                        has_pair = src != 3
                        if src == 2 and segments:
                            region = segment_values[:, pair_slots[f, g]]
                        elif src == 2:
                            region = pair_regions[pair_slots[f, g]]
                        else:
                            region = G
                        _advance_block_sym_splice(
                            E_sym, m_len, f, g, region, has_pair, tile_t, penalties, sp_state[li], k
                        )
                if end_bin >= 0:
                    for li in range(r_n):
                        for z in range(2 * k + 1):
                            sp_prefix[li, block, z] = sp_state[li, z]
            for li in range(r_n):
                ri = r_lo + li
                for z in range(2 * k + 1):
                    sp_beta[li, z] = 0.0
                if rem_sp_src[ri] == 3:
                    sp_beta[li, 0] = -np.inf
                sp_beta[li, 1 + k + rem_sp_f[ri]] = -np.inf
            for block in range(blocks - 1, 0, -1):
                bins = block_bins[block]
                t0 = offsets[block]
                m_end = bins
                while m_end > 0:
                    m0 = m_end - _EMISSION_TILE
                    if m0 < 0:
                        m0 = 0
                    m_len = m_end - m0
                    tile_t = t0 + m0
                    _gather_panel_block(flat, base[block], bins, m0, m_len, rows, block, p_first, p_second, E_blk, E_sym)
                    for li in range(r_n):
                        ri = r_lo + li
                        f = rem_sp_f[ri]
                        g = rem_sp_g[ri]
                        src = rem_sp_src[ri]
                        has_pair = src != 3
                        if src == 2 and segments:
                            region = segment_values[:, pair_slots[f, g]]
                        elif src == 2:
                            region = pair_regions[pair_slots[f, g]]
                        else:
                            region = G
                        _retreat_block_sym_splice(
                            E_sym, m_len, f, g, region, has_pair, tile_t, penalties, sp_beta[li], work, k
                        )
                    m_end = m0
                end_prev = offsets[block] - 1
                for li in range(r_n):
                    ri = r_lo + li
                    f = rem_sp_f[ri]
                    g = rem_sp_g[ri]
                    col = splice_table[f, g, block]
                    if col >= 0:
                        if end_prev < 0:
                            if rem_sp_src[ri] == 3:
                                result[sample, col] = G_last
                            else:
                                r0 = segment_values[0, pair_slots[f, g]] if segments else pair_regions[pair_slots[f, g], 0]
                                best = r0 + sp_beta[li, 0]
                                v = E_sym_bin0[g, g] + sp_beta[li, 1 + f]
                                if v > best:
                                    best = v
                                v = E_sym_bin0[g, f] + sp_beta[li, 1 + g]
                                if v > best:
                                    best = v
                                v = E_sym_bin0[f, f] + sp_beta[li, 1 + k + g]
                                if v > best:
                                    best = v
                                for x in range(k):
                                    if x == f or x == g:
                                        continue
                                    va = E_sym_bin0[g, x] + sp_beta[li, 1 + x]
                                    if va > best:
                                        best = va
                                    vb = E_sym_bin0[f, x] + sp_beta[li, 1 + k + x]
                                    if vb > best:
                                        best = vb
                                result[sample, col] = best
                        else:
                            result[sample, col] = _meet(sp_prefix[li, block - 1], sp_beta[li], 2 * k)
            r_lo = r_hi


@kernel(overloads=overloads_for(__name__, "structural_bounds"), cache=True, parallel=True, nogil=True)
def structural_bounds(
    flat,
    block_start,
    block_haps,
    block_bins,
    rows,
    penalties,
    total_bins,
    forward_values,
    index,
    excluded,
    second,
    pairs,
    offsets,
    active,
    local_moves,
    onesided_table,
    splice_table,
    columns,
):
    """Per-sample two-region bounds of the local, onesided and splice moves (samples x columns).

    Each value is move_bounds' recursion evaluated in two halves: the DP is max-plus linear in
    its state, so a move's bound is max_j (state before the part where the move differs from
    a reference)[j] + (backward vector after that part)[j], equal in exact arithmetic (float
    rounding differs by the summation order only). Every sample runs two tiled block sweeps
    (forward and backward) sharing one block emission gather per tile:

    * G-decoupled moves (source == 0, where G^{-F} = G) read their prefix and suffix vectors
      directly from the single panel-wide forward/backward pass (S_block and streaming B_full);
    * covered founders and source-1 splices reuse one f0-decoupled forward/backward pass per
      covered founder; remaining source-2/3 splices stream in bounded-scratch chunks;
    * source-2 pair exclusions use compact streamed segment_regions (choose_segments) or
      anchor-grouped / lazy-diverging exact re-converging forwards;
    * local moves are bucketed by block and sorted by candidate row so one tile gather and a
      shared-switch-entry DP serve uncovered non-carry-over founders together.

    local_moves rows: (column, founder, block, new local row); onesided_table[f, g, t] and
    splice_table[f, g, t] (f < g): column of that move or -1; active[f]: f has local or
    onesided moves here.
    """
    k, blocks = rows.shape
    samples = forward_values.shape[0]
    result = np.empty((samples, columns))
    onesided_any = np.zeros((k, k), np.bool_)
    splice_any = np.zeros((k, k), np.bool_)
    for f in range(k):
        for g in range(k):
            for t in range(blocks):
                if onesided_table[f, g, t] >= 0:
                    onesided_any[f, g] = True
                if splice_table[f, g, t] >= 0:
                    splice_any[f, g] = True

    n_pairs = k * (k + 1) // 2
    p_first = np.empty(n_pairs, np.int64)
    p_second = np.empty(n_pairs, np.int64)
    touch = np.empty((k, k), np.int64)
    idx_p = 0
    for u in range(k):
        for v in range(u, k):
            p_first[idx_p] = u
            p_second[idx_p] = v
            touch[u, v] = idx_p
            touch[v, u] = idx_p
            idx_p += 1

    n_local = local_moves.shape[0]
    local_block_count = np.zeros(blocks, np.int64)
    for i in range(n_local):
        local_block_count[local_moves[i, 2]] += 1
    local_block_off = np.zeros(blocks + 1, np.int64)
    for b in range(blocks):
        local_block_off[b + 1] = local_block_off[b] + local_block_count[b]
    local_sorted = np.empty((n_local, 4), np.int64)
    cursor = local_block_off[:-1].copy()
    for i in range(n_local):
        b = local_moves[i, 2]
        pos = cursor[b]
        cursor[b] = pos + 1
        local_sorted[pos, 0] = local_moves[i, 0]
        local_sorted[pos, 1] = local_moves[i, 1]
        local_sorted[pos, 2] = b
        local_sorted[pos, 3] = local_moves[i, 3]
    for b in range(blocks):
        lo_b, hi_b = local_block_off[b], local_block_off[b + 1]
        for i in range(lo_b + 1, hi_b):
            c0 = local_sorted[i, 0]
            c1 = local_sorted[i, 1]
            c2 = local_sorted[i, 2]
            c3 = local_sorted[i, 3]
            j = i - 1
            while j >= lo_b and local_sorted[j, 3] > c3:
                local_sorted[j + 1, 0] = local_sorted[j, 0]
                local_sorted[j + 1, 1] = local_sorted[j, 1]
                local_sorted[j + 1, 2] = local_sorted[j, 2]
                local_sorted[j + 1, 3] = local_sorted[j, 3]
                j -= 1
            local_sorted[j + 1, 0] = c0
            local_sorted[j + 1, 1] = c1
            local_sorted[j + 1, 2] = c2
            local_sorted[j + 1, 3] = c3

    widest = widest_block(block_bins)
    for sample in prange(samples):
        _structural_bounds_sample(
            np.int64(sample),
            flat,
            block_start,
            block_haps,
            block_bins,
            rows,
            penalties,
            total_bins,
            forward_values,
            index,
            excluded,
            second,
            pairs,
            offsets,
            active,
            onesided_any,
            onesided_table,
            splice_any,
            splice_table,
            p_first,
            p_second,
            touch,
            local_block_off,
            local_sorted,
            widest,
            result,
        )
    return result


@kernel(overloads=overloads_for(__name__, "_region_block"), cache=True, nogil=True)
def _region_block(gathered, bins, removed, has_region, region, t0, penalties, a_value, state):
    """Advance one single-path two-region DP over the bins of one block.

    The operations are _two_region's, in the same order. state[x]: the new state of the path
    with panel row x, state[k]: with itself (emissions from _gather_flat); a removed row's
    state does not exist and is held at -inf, so it never reaches a maximum.
    """
    width = gathered.shape[1]
    for marker in range(bins):
        t = t0 + marker
        if t == 0:
            a_value = region[0] if has_region else -np.inf
            for z in range(width):
                state[z] = gathered[marker, z]
        else:
            best = max_range(state, 0, width, a_value)
            if has_region:
                a_value = best + (region[t] - region[t - 1])
            switch = best - penalties[t]
            for z in range(width):
                value = state[z]
                state[z] = (value if value > switch else switch) + gathered[marker, z]
        if removed >= 0:
            state[removed] = -np.inf
    return a_value


@kernel(overloads=overloads_for(__name__, "_gather_flat"), cache=True, nogil=True)
def _gather_flat(flat, base, haps, bins, r1, rows, block, gathered):
    """gathered[t, x] = emission of (r1, panel row x) and gathered[t, k] = (r1, r1) for every bin t
    of one block (EmissionLayout values, base: the block's first value of the sample): the new
    states' emissions, contiguous per bin."""
    k = rows.shape[0]
    for x in range(k):
        at = base + pair_index(r1, rows[x, block]) * bins
        for marker in range(bins):
            gathered[marker, x] = flat[at + marker]
    at = base + pair_index(r1, r1) * bins
    for marker in range(bins):
        gathered[marker, k] = flat[at + marker]


@kernel(overloads=overloads_for(__name__, "birth_bounds"), cache=True, parallel=True, nogil=True)
def birth_bounds(
    flat, block_start, block_haps, block_bins, rows, penalties, forward_values, paths, common, offsets, start, stop, parts
):
    """Per-sample upper bounds on V_s(P + c) (the two-region bound of birth(c), F empty) for the
    sorted paths start..stop-1 (emissions: an EmissionLayout's arrays).

    common[i] counts the leading blocks path i shares with path i-1: the DP state after a
    shared prefix is reused (as in proposals.prefix_scores), so the work follows the
    distinct prefixes and the values equal the per-move recursion exactly. Each task is one
    sample and one contiguous part of the path range.
    """
    k, blocks = rows.shape
    samples = forward_values.shape[0]
    count = stop - start
    widest = widest_block(block_bins)
    result = np.empty((samples, count))
    for task in prange(samples * parts):
        sample = task // parts
        part = task % parts
        lo = start + (count * part) // parts
        hi = start + (count * (part + 1)) // parts
        if lo >= hi:
            continue
        prefix_a = np.empty(blocks + 1)
        prefix_v = np.empty((blocks + 1, k + 1))
        buffer = np.empty(k + 1)
        gathered = np.empty((widest, k + 1))
        region = forward_values[sample]
        for i in range(lo, hi):
            shared = 0 if i == lo else min(common[i], blocks - 1)
            for block in range(shared, blocks):
                haps, bins = block_haps[block], block_bins[block]
                _gather_flat(
                    flat,
                    block_start[block] + sample * (haps * (haps + 1) // 2) * bins,
                    haps,
                    bins,
                    paths[i, block],
                    rows,
                    block,
                    gathered,
                )
                if block == 0:
                    a_value = -np.inf
                    for z in range(k + 1):
                        buffer[z] = -np.inf
                else:
                    a_value = prefix_a[block]
                    for z in range(k + 1):
                        buffer[z] = prefix_v[block, z]
                a_value = _region_block(gathered, bins, -1, True, region, offsets[block], penalties, a_value, buffer)
                prefix_a[block + 1] = a_value
                for z in range(k + 1):
                    prefix_v[block + 1, z] = buffer[z]
            result[sample, i - start] = max_range(prefix_v[blocks], 0, k + 1, prefix_a[blocks])
    return result


@kernel(overloads=overloads_for(__name__, "_region_retreat"), cache=True, nogil=True)
def _region_retreat(gathered, bins, removed, has_region, region, t0, penalties, beta, work):
    """Carry the backward vector of _region_block's DP over one block, last bin first: on entry
    beta[0] (retained states) and beta[1:] (the new states, _region_block's layout) apply to the
    state after the block's last bin, on exit to the state before its first bin (the removed row's
    state does not exist)."""
    width = gathered.shape[1]
    for marker in range(bins - 1, -1, -1):
        t = t0 + marker
        if t == 0:
            break
        for z in range(width):
            work[z] = gathered[marker, z] + beta[1 + z]
        if removed >= 0:
            work[removed] = -np.inf
        carry = max_range(work, 0, width, -np.inf) - penalties[t]
        if has_region:
            value = (region[t] - region[t - 1]) + beta[0]
            if value > carry:
                carry = value
            beta[0] = carry
        for z in range(width):
            value = work[z]
            beta[1 + z] = value if value > carry else carry


@kernel(overloads=overloads_for(__name__, "replace_bounds"), cache=True, parallel=True, nogil=True)
def replace_bounds(
    flat,
    block_start,
    block_haps,
    block_bins,
    rows,
    penalties,
    index,
    excluded,
    offsets,
    split,
    prefixes,
    prefix_common,
    prefix_of,
    suffixes,
    suffix_common,
    suffix_of,
    width,
    wanted,
):
    """Per-sample two-region bounds of replace(f, c) for every row f with a single cover in the
    sample (index >= 0) and every path c of one group: out[s, i, j] for the j-th such row of
    sample s (rows in increasing order).

    The paths are given as their distinct prefixes (blocks < split; sorted; prefix_common = the
    leading blocks shared with the previous prefix) and distinct suffixes (blocks >= split; sorted
    from the last block; suffix_common = the trailing blocks shared with the previous suffix). The
    DP is max-plus linear in its state, so a path's bound is max_j F[j] + beta[j] for the forward
    state F after its prefix and the backward vector beta of its suffix: every distinct prefix and
    suffix is run once, reusing the state over shared leading (trailing) blocks. Equal to
    _two_region's recursion in exact arithmetic; float rounding differs by the summation order.
    Only the rows with wanted[f] are bounded: each row's DP is independent of the others, so
    their values are unchanged, and the other rows get -inf (their replacements are not searched).
    Emissions: an EmissionLayout's arrays.
    """
    k, blocks = rows.shape
    samples = index.shape[0]
    count = len(prefix_of)
    widest = widest_block(block_bins)
    out = np.empty((samples, count, width))
    if samples == 0 or count == 0:
        return out
    has_region = k > 1
    size = k + 2  # the retained-state bound, then k + 1 new states
    n_p = prefixes.shape[0]
    n_q = suffixes.shape[0]
    store_backward = n_q <= n_p
    n_store = n_q if store_backward else n_p
    wanted_count = 0
    for founder in range(k):
        if wanted[founder]:
            wanted_count += 1
    max_nreg = width if width < wanted_count else wanted_count
    if max_nreg < 1:
        max_nreg = 1
    per_sample_bytes = 8 * (n_store + blocks + 2) * max_nreg * size + 8 * widest * (k + 1)
    if per_sample_bytes < 1:
        per_sample_bytes = 1
    # Chunk samples so concurrent per-thread prefix/suffix buffers stay <= _REPLACE_SCRATCH_BYTES.
    sample_chunk = _REPLACE_SCRATCH_BYTES // per_sample_bytes
    if sample_chunk < 1:
        sample_chunk = 1
    if sample_chunk > samples:
        sample_chunk = samples

    # Build one CSR grouping path indices by the streamed half (prefix if store_backward else suffix).
    n_stream = n_p if store_backward else n_q
    stream_of = prefix_of if store_backward else suffix_of
    item_cnt = np.zeros(n_stream, np.int64)
    for i in range(count):
        item_cnt[stream_of[i]] += 1
    item_off = np.empty(n_stream + 1, np.int64)
    item_off[0] = 0
    for s_idx in range(n_stream):
        item_off[s_idx + 1] = item_off[s_idx] + item_cnt[s_idx]
    items = np.empty(count, np.int64)
    item_cur = item_off[:-1].copy()
    for i in range(count):
        s_idx = stream_of[i]
        pos = item_cur[s_idx]
        item_cur[s_idx] = pos + 1
        items[pos] = i

    total_bins = (offsets[blocks - 1] + block_bins[blocks - 1]) if blocks > 0 else 0
    prefix_bins = (offsets[split - 1] + block_bins[split - 1]) if split > 0 else 0

    for s0 in range(0, samples, sample_chunk):
        s1 = s0 + sample_chunk
        if s1 > samples:
            s1 = samples
        for local_s in prange(s1 - s0):
            sample = s0 + local_s
            regions = np.empty(k, np.int64)
            columns = np.empty(k, np.int64)
            nreg = 0
            column = 0
            for founder in range(k):
                if index[sample, founder] >= 0:
                    if wanted[founder]:
                        regions[nreg] = founder
                        columns[nreg] = column
                        nreg += 1
                    else:
                        for i in range(count):
                            out[sample, i, column] = -np.inf
                    column += 1
            if nreg == 0:
                continue
            if total_bins == 0:
                for rg in range(nreg):
                    col = columns[rg]
                    for i in range(count):
                        out[sample, i, col] = -np.inf
                continue
            gathered = np.empty((widest, k + 1))
            work = np.empty(k + 1)
            after = np.empty((blocks - split + 1, nreg, size))
            for rg in range(nreg):
                after[blocks - split, rg, 0] = 0.0 if has_region else -np.inf
                for z in range(k + 1):
                    after[blocks - split, rg, 1 + z] = 0.0
            stack = np.empty((split + 1, nreg, size))
            stored = np.empty((n_store, nreg, size))

            for phase in range(2):
                run_prefix = (phase == 1) if store_backward else (phase == 0)
                if run_prefix:
                    for p in range(n_p):
                        shared = 0 if p == 0 else prefix_common[p]
                        for block in range(shared, split):
                            haps, bins = block_haps[block], block_bins[block]
                            _gather_flat(
                                flat,
                                block_start[block] + sample * (haps * (haps + 1) // 2) * bins,
                                haps,
                                bins,
                                prefixes[p, block],
                                rows,
                                block,
                                gathered,
                            )
                            for rg in range(nreg):
                                region = excluded[index[sample, regions[rg]]]
                                if block == 0:
                                    a_value = -np.inf
                                    for z in range(k + 1):
                                        stack[1, rg, 1 + z] = -np.inf
                                else:
                                    a_value = stack[block, rg, 0]
                                    for z in range(k + 1):
                                        stack[block + 1, rg, 1 + z] = stack[block, rg, 1 + z]
                                a_value = _region_block(
                                    gathered,
                                    bins,
                                    regions[rg],
                                    has_region,
                                    region,
                                    offsets[block],
                                    penalties,
                                    a_value,
                                    stack[block + 1, rg, 1:],
                                )
                                stack[block + 1, rg, 0] = a_value
                        if prefix_bins == 0:
                            for rg in range(nreg):
                                stack[split, rg, 0] = 0.0
                                for z in range(k + 1):
                                    stack[split, rg, 1 + z] = -np.inf
                        if not store_backward:
                            for rg in range(nreg):
                                for z in range(size):
                                    stored[p, rg, z] = stack[split, rg, z]
                        else:
                            for pos in range(item_off[p], item_off[p + 1]):
                                i = items[pos]
                                q = suffix_of[i]
                                for rg in range(nreg):
                                    best = -np.inf
                                    for z in range(size):
                                        val = stack[split, rg, z] + stored[q, rg, z]
                                        if val > best:
                                            best = val
                                    out[sample, i, columns[rg]] = best
                else:
                    for q in range(n_q):
                        shared = 0 if q == 0 else suffix_common[q]
                        for block in range(blocks - 1 - shared, split - 1, -1):
                            haps, bins = block_haps[block], block_bins[block]
                            _gather_flat(
                                flat,
                                block_start[block] + sample * (haps * (haps + 1) // 2) * bins,
                                haps,
                                bins,
                                suffixes[q, block - split],
                                rows,
                                block,
                                gathered,
                            )
                            b_idx = block - split
                            t0 = offsets[block]
                            for rg in range(nreg):
                                region = excluded[index[sample, regions[rg]]]
                                for z in range(size):
                                    after[b_idx, rg, z] = after[b_idx + 1, rg, z]
                                _region_retreat(
                                    gathered, bins, regions[rg], has_region, region, t0, penalties, after[b_idx, rg], work
                                )
                                if t0 == 0 and bins > 0:
                                    removed_r = regions[rg]
                                    b0_best = (region[0] + after[b_idx, rg, 0]) if has_region else -np.inf
                                    for z in range(k + 1):
                                        if z == removed_r:
                                            continue
                                        v0 = gathered[0, z] + after[b_idx, rg, 1 + z]
                                        if v0 > b0_best:
                                            b0_best = v0
                                    after[b_idx, rg, 0] = b0_best
                                    for z in range(k + 1):
                                        after[b_idx, rg, 1 + z] = -np.inf
                        if store_backward:
                            for rg in range(nreg):
                                for z in range(size):
                                    stored[q, rg, z] = after[0, rg, z]
                        else:
                            for pos in range(item_off[q], item_off[q + 1]):
                                i = items[pos]
                                p = prefix_of[i]
                                for rg in range(nreg):
                                    best = -np.inf
                                    for z in range(size):
                                        val = stored[p, rg, z] + after[0, rg, z]
                                        if val > best:
                                            best = val
                                    out[sample, i, columns[rg]] = best
    return out


@kernel(overloads=overloads_for(__name__, "pool_sums"), cache=True, parallel=True, nogil=True)
def pool_sums(out, births, index):
    """Summed bounds [birth(c), replace(0, c) .. replace(k-1, c)] per path, summed over samples
    in sample order (one thread per path): replace(f, c) takes birth(c)'s value where f has no
    single cover (G^{-f} = G; valid since (P \\ f) + c is a subset of P + c)."""
    samples, count, _ = out.shape
    k = index.shape[1]
    result = np.empty((count, k + 1))
    for i in prange(count):
        totals = np.zeros(k + 1)
        for sample in range(samples):
            birth = births[sample, i]
            totals[0] += birth
            rg = 0
            for founder in range(k):
                if index[sample, founder] >= 0:
                    totals[1 + founder] += out[sample, i, rg]
                    rg += 1
                else:
                    totals[1 + founder] += birth
        for column in range(k + 1):
            result[i, column] = totals[column]
    return result


def leading_shared(rows):
    """For sorted distinct rows: the number of leading columns each shares with the previous."""
    shared = np.zeros(len(rows), dtype=np.int64)
    if len(rows) > 1 and rows.shape[1]:
        equal = rows[1:] == rows[:-1]
        shared[1:] = np.where(equal.all(axis=1), rows.shape[1], np.argmin(equal, axis=1))
    return shared


def _sorted_rows(rows):
    """Lexicographic order of integer rows (first column first), the sorted rows, and for each
    sorted row the number of leading columns it shares with the previous one (all if equal)."""
    order = np.lexsort(rows.T[::-1]) if rows.shape[1] else np.arange(len(rows))
    ordered = rows[order]
    return order, ordered, leading_shared(ordered)


def _unique_rows(rows):
    """np.unique(rows, axis=0, return_inverse=True) for integer rows by one lexicographic sort:
    the distinct rows in lexicographic order and each row's index among them (int64)."""
    order, ordered, shared = _sorted_rows(rows)
    first = shared < rows.shape[1]
    first[:1] = True
    inverse = np.empty(len(rows), dtype=np.int64)
    inverse[order] = np.cumsum(first) - 1
    return np.ascontiguousarray(ordered[first]), inverse


def _best_split(paths):
    """The block split t (1 <= t <= B) with the fewest distinct prefixes of lengths 1..t plus
    distinct suffixes of lengths 1..B - t: the block passes of replace_bounds.

    In lexicographic order the rows sharing a prefix of length d are consecutive, so the number
    of distinct prefixes of length d is 1 plus the number of sorted rows that share fewer than
    d leading columns with their predecessor (suffixes: the same on the reversed rows)."""
    blocks = paths.shape[1]
    shared = _sorted_rows(paths)[2][1:]
    prefixes = [1 + int(np.count_nonzero(shared < depth)) for depth in range(1, blocks + 1)]
    shared = _sorted_rows(paths[:, ::-1])[2][1:]
    suffixes = [1 + int(np.count_nonzero(shared < depth)) for depth in range(1, blocks)]
    costs = [sum(prefixes[:split]) + sum(suffixes[: blocks - split]) for split in range(1, blocks + 1)]
    return 1 + int(np.argmin(costs))


class PanelForwards:
    """Exclusion forwards of one panel; shared by every bound of one pass.

    layout: the search's EmissionLayout; rows: int64[K, n] the panel's local rows (row order
    matters). forward float64[S, T]: G; index int64[S, K]: slot of each (sample, row) whose
    single exclusion was recomputed (-1: G^{-f} = G); excluded float64[slots, T]: those
    G^{-f}; second, pairs: the covers that route two-row exclusions (region_source).
    births: per-sample birth bounds by local path (bytes key), shared between the count step
    and the pool bounds of this panel (and, by the search, between panels of one path set).
    """

    def __init__(self, layout, rows, penalty, total_bins):
        self.layout = layout
        self.rows = np.ascontiguousarray(rows, dtype=np.int64)
        self.total_bins = int(total_bins)
        self.penalty = as_penalties(penalty, self.total_bins)
        self.forward, singles, self.pairs = forward_covers(
            *layout.arrays(), self.rows, self.penalty, self.total_bins, layout.samples
        )
        index = np.full(singles.shape, -1, dtype=np.int64)
        flat = np.flatnonzero(singles.ravel())
        index.ravel()[flat] = np.arange(len(flat))
        self.index = index
        self.excluded, self.second = single_exclusions(
            *layout.arrays(), self.rows, self.penalty, self.total_bins, index, len(flat)
        )
        # Mean number of rows per sample whose exclusion was recomputed.
        self.recomputed_per_sample = len(flat) / max(1, singles.shape[0])
        self.births = {}

    def removal_scores(self):
        """Exact per-sample V_s(P minus f) for every row f (samples x k)."""
        last = self.forward.shape[1] - 1
        values = np.repeat(self.forward[:, last : last + 1], self.index.shape[1], axis=1)
        mask = self.index >= 0
        values[mask] = self.excluded[self.index[mask], last]
        return values

    def birth_values(self, paths, offsets):
        """Per-sample birth bounds (samples x paths) of local paths, by birth_bounds over the
        sorted distinct paths not yet known for this panel (self.births keeps them by path, for
        the count step and the pool bounds of this panel)."""
        paths = np.asarray(paths, dtype=np.int64)
        samples = self.forward.shape[0]
        keys = [row.tobytes() for row in paths]
        unique = list(dict.fromkeys(keys))
        missing = [key for key in unique if key not in self.births]
        if missing:
            todo = np.asarray([np.frombuffer(key, dtype=np.int64) for key in missing])
            count, blocks = todo.shape
            order = np.lexsort(todo[:, ::-1].T)
            ordered = np.ascontiguousarray(todo[order])
            common = leading_shared(ordered)
            threads = max(1, numba.get_num_threads())
            offsets = np.ascontiguousarray(offsets, dtype=np.int64)
            for start in range(0, count, _BIRTH_CHUNK):
                stop = min(count, start + _BIRTH_CHUNK)
                parts = max(1, min(stop - start, -(-2 * threads // samples)))
                values = birth_bounds(
                    *self.layout.arrays(),
                    self.rows,
                    self.penalty,
                    self.forward,
                    ordered,
                    common,
                    offsets,
                    start,
                    stop,
                    parts,
                )
                for column, position in enumerate(order[start:stop].tolist()):
                    self.births[missing[position]] = values[:, column].copy()
        if not keys:
            return np.empty((samples, 0))
        return np.stack([self.births[key] for key in keys], axis=1)

    def pool_bounds(self, paths, offsets, keep, replaced=None):
        """Summed bounds of [birth(c), replace(0, c) .. replace(k-1, c)] per pool path (rows of
        paths), as one (len(paths), k + 1) array, and the per-sample bounds of the replacements
        whose sum keep(sums) retains ({(path, column): vector}).

        Births come from birth_values (exact, shared with the count step); replacements from
        replace_bounds over groups of paths, split where the distinct prefixes and suffixes
        need the fewest block passes, with at most about 2**26 bytes of per-sample values.
        replaced: if given, only replacements of these rows are bounded; a row outside it sums
        to -inf wherever it has a single cover (lower_bounds then excludes its moves)."""
        k, blocks = self.rows.shape
        samples = self.forward.shape[0]
        paths = np.ascontiguousarray(paths, dtype=np.int64)
        result = np.empty((len(paths), k + 1))
        kept = {}
        if not len(paths):
            return result, kept
        births = self.birth_values(paths, offsets)
        offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        wanted = np.ones(k, dtype=np.bool_)
        if replaced is not None:
            wanted[:] = False
            wanted[list(replaced)] = True
        singles = self.index >= 0
        width = max(1, int(singles.sum(axis=1).max()))
        slot = np.where(singles, np.cumsum(singles, axis=1) - 1, -1)
        rows_of = np.arange(samples)
        wanted_count = max(1, int(np.count_nonzero(wanted)))
        max_nreg = max(1, min(width, wanted_count))
        widest = max(1, int(self.layout.bins.max())) if len(self.layout.bins) else 1
        step_out = _REPLACE_CHUNK_BYTES // (8 * samples * width)
        threads = max(1, numba.get_num_threads())
        target_concurrent = min(samples, threads)
        fixed_per_sample = 8 * (blocks + 2) * max_nreg * (k + 2) + 8 * widest * (k + 1)
        per_store_all = 8 * max_nreg * (k + 2) * target_concurrent
        avail_for_store = max(1, _REPLACE_SCRATCH_BYTES - fixed_per_sample * target_concurrent)
        step_scratch = avail_for_store // max(1, per_store_all)
        step = max(64, min(step_out, step_scratch))
        for start in range(0, len(paths), step):
            group = paths[start : start + step]
            split = _best_split(group)
            prefixes, prefix_of = _unique_rows(group[:, :split])
            prefix_common = leading_shared(prefixes)
            tails, suffix_of = _unique_rows(group[:, split:][:, ::-1])
            suffix_common = leading_shared(tails)
            suffixes = np.ascontiguousarray(tails[:, ::-1])
            sample_chunk = _replace_sample_chunk(
                samples, min(prefixes.shape[0], suffixes.shape[0]), blocks, max_nreg, k, widest
            )
            with bounded_team(sample_chunk):
                out = replace_bounds(
                    *self.layout.arrays(),
                    self.rows,
                    self.penalty,
                    self.index,
                    self.excluded,
                    offsets,
                    split,
                    np.ascontiguousarray(prefixes),
                    prefix_common,
                    prefix_of,
                    suffixes,
                    suffix_common,
                    suffix_of,
                    width,
                    wanted,
                )
            part = np.ascontiguousarray(births[:, start : start + len(group)])
            sums = pool_sums(out, part, self.index)
            result[start : start + len(group)] = sums
            for path, column in zip(*np.nonzero(keep(sums)), strict=False):
                if column:
                    founder = column - 1
                    vector = part[:, path].copy()
                    single = slot[:, founder] >= 0
                    vector[single] = out[rows_of[single], path, slot[single, founder]]
                    kept[(start + int(path), int(column))] = vector
        return result, kept

    def replacement_scores(self, founder, new_row, trial_rows, removal, sample_bounds=None):
        """Exact per-sample scores V_s(P') of the panel P' = P with row ``founder`` replaced by the
        local path ``new_row`` (``trial_rows``: P' as int64[K, n]; ``removal``: removal_scores()).

        P minus f is contained in P', so lower_s = V_s(P minus f) <= V_s(P') <= U_s (the move's
        two-region bound). V_s(P') is computed (score_samples of a sample subset) only where U_s
        exceeds lower_s; elsewhere the new path's states never exceed the running maximum of
        P minus f, so V_s(P') = lower_s exactly. sample_bounds (optional): the move's per-sample
        bounds from the bulk bounds of its neighbourhood, which equal U_s or exceed it, up to float
        rounding (a 1e-6 relative margin covers it); U_s is recomputed only where they leave the
        comparison open, so the scored samples are those of the full comparison. Returns
        (scores, samples scored). At a one-path panel P minus f is empty (lower_s = -inf), so
        every sample is scored.
        """
        lower = removal[:, founder]
        tolerance = np.full(len(lower), -np.inf)
        finite = np.isfinite(lower)
        tolerance[finite] = lower[finite] + SPARSE_RELATIVE * (1.0 + np.abs(lower[finite]))
        if sample_bounds is None:
            candidates = np.arange(len(lower), dtype=np.int64)
        else:
            margin = SPARSE_ABSOLUTE * (1.0 + np.abs(sample_bounds) + np.abs(lower))
            candidates = np.flatnonzero(sample_bounds + margin > tolerance).astype(np.int64)
        values = lower.copy()
        if not len(candidates):
            return values, 0
        with bounded_team(len(candidates)):
            upper = move_bounds(
                *self.layout.arrays(),
                self.rows,
                self.penalty,
                self.total_bins,
                self.forward,
                self.index,
                self.excluded,
                self.second,
                self.pairs,
                np.ascontiguousarray(np.reshape(new_row, (1, -1)), dtype=np.int64),
                int(founder),
                -1,
                candidates,
            )
        need = candidates[upper > tolerance[candidates]]
        if len(need):
            with bounded_team(len(need)):
                values[need] = score_samples(
                    *self.layout.arrays(), np.ascontiguousarray(trial_rows, dtype=np.int64), self.penalty, need
                )
        return values, len(need)


__all__ = [
    "PanelForwards",
    "birth_bounds",
    "column_sums",
    "forward_covers",
    "leading_shared",
    "move_bounds",
    "pool_sums",
    "region_source",
    "replace_bounds",
    "single_exclusions",
    "structural_bounds",
]
