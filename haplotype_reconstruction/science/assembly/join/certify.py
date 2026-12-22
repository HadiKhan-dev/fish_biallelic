"""Certification of the join's same-count moves: exclusion forwards and two-region bounds.

Nothing here accepts a panel. For the join objective (:mod:`.objective`; LL = sum over samples of
V_s) the kernels give, per sample,

* exclusion forwards: the forward maxima G^{-F}(t) of the panel without the paths in F
  (|F| <= 2). G^{-F} = G at every bin iff at every bin some maximising state avoids F (induction
  over the Potts recursion: surviving states see the same switch base). The forward records, per
  bin, the vertex covers of size <= 2 of its maximiser set, so G^{-F} is recomputed only where F
  covers the maximisers at some bin; this is exact, also under ties. They bound
  the join score from above: they price a change of both copies once, the score prices each copy;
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

import math
import threading
from typing import Any

import numba
import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import bounded_team, kernel

from ..parameters import SPARSE_ABSOLUTE, SPARSE_RELATIVE
from .emissions import as_penalties, pair_index
from .kernels import overloads_for
from .objective import (
    column_sums,
    copy_backward_tables,
    copy_forward_tables,
    forward,
    max_range,
    pair_lists,
    score_removals,
    score_sample,
    score_samples,
    scores_and_uses,
    widest_block,
)
from .splice import _splice_pair_tables, fill_splice_sample

# Tightened sample-skipping tolerance (D06-44) minimising the clipping seam against full scoring.
_SPARSE_SCORE_RELATIVE = min(SPARSE_RELATIVE, 1e-12)

# Paths per birth_bounds call (per-sample values of one call are held at once).
_BIRTH_CHUNK = 4096
# Bytes of per-sample replacement bounds held at once by pool_bounds.
_REPLACE_CHUNK_BYTES = 1 << 26
# Explicit cap on concurrent per-thread prefix/suffix DP scratch across threads in replace_bounds.
_REPLACE_SCRATCH_BYTES = 1 << 26
# Byte caps on per-panel cached birth bounds and per-sample kept bound vectors (beyond cap: recompute;
# both are pure acceleration caches and never alter exact scores or decisions).
_BIRTH_CACHE_BYTES = 1 << 26
_KEPT_BOUNDS_BYTES = 1 << 26
# Tile width (bins) for block-level emission scratch (E_blk, E_sym, loc_em) in structural_bounds:
# caps per-thread emission buffers to ~0.7 MiB at K = 30 regardless of widest block bin count.
_EMISSION_TILE = 64
# Byte cap on exact per-copy forward tables (copy_V, copy_R) retained on PanelForwards when Potts G > V.
_COPY_VR_MAX_BYTES = 32 << 20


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
    if slots == 0:
        return excluded, second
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


@kernel(
    overloads=(
        "i64, f64[1], i64[1]*3, i64[2], f64[1], i64, f64[2], i64[2], f64[2], b[3], b[3], i64[2], i64*5, i64[1], f64[1]"
    ),
    cache=True,
    nogil=True,
)
def _move_bounds_sample(
    position,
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
    a,
    b,
    second_new,
    k,
    widest,
    sample_ids,
    result,
):
    """Compute one sample's two-region move bound (outlined from move_bounds)."""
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
        _move_bounds_sample(
            np.int64(position),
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
            a,
            b,
            second_new,
            k,
            widest,
            sample_ids,
            result,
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


@kernel(overloads=overloads_for(__name__, "_advance_cov"), cache=True, nogil=True)
def _advance_cov(E_sym, bins, f, region, has_region, t0, penalties, state, k):
    """Advance covered single-path DP for founder f over one bin tile."""
    for m in range(bins):
        t = t0 + m
        if t == 0:
            state[0] = region[0] if has_region else -np.inf
            for x in range(k):
                state[1 + x] = E_sym[m, f, x]
        else:
            best = max_range(state, 1, k + 1, state[0])
            if has_region:
                state[0] = best + (region[t] - region[t - 1])
            sw = best - penalties[t]
            for x in range(k):
                v = state[1 + x]
                state[1 + x] = (v if v > sw else sw) + E_sym[m, f, x]


@kernel(overloads=overloads_for(__name__, "_retreat_cov_and_decoupled"), cache=True, nogil=True)
def _retreat_cov_and_decoupled(
    E_blk, E_sym, bins, f, region, has_region, t0, penalties, beta, work,
    need_os, B_os, Gf_last, n_pairs, k,
):
    """Retreat covered backward vector for founder f and optionally decoupled B_os."""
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


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _gather_local_tile(flat, b0, bins, m0, m_len, row, rows, block, k, loc_em):
    """Gather (m_len, k + 1) emissions for candidate ``row`` against panel rows and itself."""
    for x in range(k):
        at = b0 + pair_index(row, rows[x, block]) * bins + m0
        for m in range(m_len):
            loc_em[m, x] = flat[at + m]
    at = b0 + pair_index(row, row) * bins + m0
    for m in range(m_len):
        loc_em[m, k] = flat[at + m]


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _init_local_batch(idx, count, local_sorted, prefix, block, k, loc_states):
    """Copy prior-block prefix states into ``loc_states[:count]``."""
    for c in range(count):
        f = local_sorted[idx[c], 1]
        for z in range(k + 1):
            loc_states[c, z] = prefix[f, block - 1, z]


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _advance_local_batch(
    idx, count, local_sorted, loc_em, m_len, tile_t, penalties, G, index, excluded, sample, has_single, use_excluded, k, loc_states
):
    """Advance exact per-founder local-move two-region DP states over one gathered emission tile."""
    for c in range(count):
        f = local_sorted[idx[c], 1]
        slot = index[sample, f] if use_excluded else -1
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


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _meet_local_batch(idx, count, local_sorted, loc_states, suffix, block, sample, k, result):
    """Meet finished local-move states with their block suffixes and write ``result``."""
    for c in range(count):
        p = idx[c]
        result[sample, local_sorted[p, 0]] = _meet(loc_states[c], suffix[local_sorted[p, 1], block], k)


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
                _init_local_batch(fallback_idx, n_fall, local_sorted, prefix, block, k, loc_states)

            for m0 in range(0, bins, _EMISSION_TILE):
                m_len = _EMISSION_TILE if bins - m0 > _EMISSION_TILE else bins - m0
                tile_t = t0 + m0
                _gather_local_tile(flat, b0, bins, m0, m_len, row, rows, block, k, loc_em)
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
                _advance_local_batch(
                    fallback_idx, n_fall, local_sorted, loc_em, m_len, tile_t, penalties, G, index, excluded,
                    sample, has_single, True, k, loc_states,
                )

            _meet_local_batch(fallback_idx, n_fall, local_sorted, loc_states, suffix, block, sample, k, result)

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
                    _init_local_batch(rerun_idx, n_rerun, local_sorted, prefix, block, k, loc_states)
                for m0 in range(0, bins, _EMISSION_TILE):
                    m_len = _EMISSION_TILE if bins - m0 > _EMISSION_TILE else bins - m0
                    tile_t = t0 + m0
                    _gather_local_tile(flat, b0, bins, m0, m_len, row, rows, block, k, loc_em)
                    _advance_local_batch(
                        rerun_idx, n_rerun, local_sorted, loc_em, m_len, tile_t, penalties, G, index, excluded,
                        sample, True, False, k, loc_states,
                    )
                _meet_local_batch(rerun_idx, n_rerun, local_sorted, loc_states, suffix, block, sample, k, result)
            chunk_lo = chunk_hi
        i = end_r


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _store_or_meet(do_store, cur, idx, stored, item_off, items, other_of, columns, out, sample, nreg, size):
    """Either cache boundary vector ``cur`` at ``stored[idx]`` or meet it with all paired cached halves."""
    if do_store:
        for rg in range(nreg):
            for z in range(size):
                stored[idx, rg, z] = cur[rg, z]
    else:
        for pos in range(item_off[idx], item_off[idx + 1]):
            i = items[pos]
            other = other_of[i]
            for rg in range(nreg):
                best = -np.inf
                for z in range(size):
                    val = cur[rg, z] + stored[other, rg, z]
                    if val > best:
                        best = val
                out[sample, i, columns[rg]] = best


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
    offsets,
    active,
    onesided_any,
    onesided_table,
    p_first,
    p_second,
    touch,
    local_block_off,
    local_sorted,
    widest,
    result,
):
    """Compute local and onesided structural bounds for one sample using G-decoupling,
    f0-decoupling for covered founders, and shared-switch local evaluation."""
    k, blocks = rows.shape
    if total_bins == 0 or blocks == 0:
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

    tile_cap = widest if widest < _EMISSION_TILE else _EMISSION_TILE
    E_blk = np.empty((tile_cap, n_pairs))
    E_sym = np.empty((tile_cap, k, k))
    S_block = np.empty((blocks, k, k))
    S_full = np.empty(n_pairs)
    prefix = np.empty((k, blocks, k + 1))
    suffix = np.empty((k, blocks, k + 1))
    cov_state = np.empty((n_cov, k + 1))
    dummy_vec = np.empty(1)

    # Pass 1: forward sweep over blocks in _EMISSION_TILE tiles.
    for block in range(blocks):
        bins = block_bins[block]
        t0 = offsets[block]
        end_bin = t0 + bins - 1
        for m0 in range(0, bins, _EMISSION_TILE):
            m_len = _EMISSION_TILE if bins - m0 > _EMISSION_TILE else bins - m0
            tile_t = t0 + m0
            _gather_panel_block(flat, base[block], bins, m0, m_len, rows, block, p_first, p_second, E_blk, E_sym)
            for m in range(m_len):
                gt = tile_t + m
                if gt == 0:
                    for z in range(n_pairs):
                        S_full[z] = E_blk[m, z]
                else:
                    sw_full = G[gt - 1] - penalties[gt]
                    for z in range(n_pairs):
                        val = S_full[z]
                        S_full[z] = (val if val > sw_full else sw_full) + E_blk[m, z]
            for ci in range(n_cov):
                f = cov_founders[ci]
                slot = index[sample, f]
                region = excluded[slot] if slot >= 0 else G
                _advance_cov(E_sym, m_len, f, region, has_single, tile_t, penalties, cov_state[ci], k)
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

    work = np.empty(k + 1)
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
                    n_pairs,
                    k,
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


@kernel(overloads="i64[1], i64[3], i64[3], i64[2], i64, i64", cache=True, nogil=True)
def _structural_bounds_prep(block_haps, onesided_table, splice_table, local_moves, k, blocks):
    """Build onesided/splice activity flags and 2D counting-sorted local moves (outlined from structural_bounds)."""
    onesided_any = np.zeros((k, k), np.bool_)
    splice_wanted = np.zeros(k, np.bool_)
    has_onesided = False
    has_splice = False
    for f in range(k):
        for g in range(k):
            for t in range(blocks):
                if onesided_table[f, g, t] >= 0:
                    onesided_any[f, g] = True
                    has_onesided = True
                if splice_table[f, g, t] >= 0:
                    has_splice = True
                    splice_wanted[f] = True
                    splice_wanted[g] = True

    n_local = local_moves.shape[0]
    has_local_or_os = n_local > 0 or has_onesided
    local_block_off = np.zeros(blocks + 1, np.int64)
    local_sorted = np.empty((n_local, 4), np.int64)
    if n_local > 0:
        # Stable single-pass 2D counting sort over (block, row) in O(B + sum_b K_b + n_local) = O(B K^2),
        # preserving original order within identical (block, row) keys (replaces Theta(B K^4) insertion sort).
        hap_off = np.empty(blocks + 1, np.int64)
        hap_off[0] = 0
        for b in range(blocks):
            hap_off[b + 1] = hap_off[b] + block_haps[b]
        total_haps = hap_off[blocks]
        cursor = np.zeros(total_haps, np.int64)
        for i in range(n_local):
            cursor[hap_off[local_moves[i, 2]] + local_moves[i, 3]] += 1
        acc = 0
        for b in range(blocks):
            local_block_off[b] = acc
            for slot in range(hap_off[b], hap_off[b + 1]):
                cnt = cursor[slot]
                cursor[slot] = acc
                acc += cnt
        local_block_off[blocks] = acc
        for i in range(n_local):
            b = local_moves[i, 2]
            r = local_moves[i, 3]
            pos = cursor[hap_off[b] + r]
            cursor[hap_off[b] + r] = pos + 1
            local_sorted[pos, 0] = local_moves[i, 0]
            local_sorted[pos, 1] = local_moves[i, 1]
            local_sorted[pos, 2] = b
            local_sorted[pos, 3] = r
    return onesided_any, splice_wanted, has_local_or_os, has_splice, local_block_off, local_sorted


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
    """Per-sample bounds of the local, onesided and splice moves (samples x columns).

    Local and onesided columns equal move_bounds' two-region recursion evaluated in two halves
    (G-decoupled S_block/B_full for uncovered founders, f0-decoupled for covered founders,
    shared-switch-entry DP for uncovered local moves) in O(N m K^3). Requested splice columns
    are routed directly to exact prefix+suffix suffix-exchange scores via :mod:`.splice`
    (O(N m K^2 + N B K^3) time, O(B K^2) per-thread RAM; strictly tighter than two-region
    splice bounds). ``second`` and ``pairs`` are kept for signature compatibility.

    local_moves rows: (column, founder, block, new local row); onesided_table[f, g, t] and
    splice_table[f, g, t] (f < g): column of that move or -1; active[f]: f has local or
    onesided moves here.
    """
    k, blocks = rows.shape
    samples = forward_values.shape[0]
    result = np.empty((samples, columns))
    if samples == 0 or columns == 0:
        return result
    if total_bins == 0 or blocks == 0:
        for s in range(samples):
            for col in range(columns):
                result[s, col] = -np.inf
        return result
    onesided_any, splice_wanted, has_local_or_os, has_splice, local_block_off, local_sorted = _structural_bounds_prep(
        block_haps, onesided_table, splice_table, local_moves, k, blocks
    )
    p_first, p_second, touch, qa, qb = _splice_pair_tables(k)

    widest = widest_block(block_bins)
    for sample in prange(samples):
        s_idx = np.int64(sample)
        if has_local_or_os:
            _structural_bounds_sample(
                s_idx,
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
                offsets,
                active,
                onesided_any,
                onesided_table,
                p_first,
                p_second,
                touch,
                local_block_off,
                local_sorted,
                widest,
                result,
            )
        if has_splice:
            fill_splice_sample(
                s_idx,
                flat,
                block_start,
                block_haps,
                block_bins,
                offsets,
                rows,
                penalties,
                total_bins,
                score_sample(
                    flat, block_start, block_haps, block_bins, rows, p_first, p_second, penalties, s_idx,
                    np.empty((widest, len(p_first))),
                ),
                p_first,
                p_second,
                touch,
                qa,
                qb,
                splice_wanted,
                splice_table,
                widest,
                result,
            )
    return result


@kernel(overloads="f64[2], i64, i64, b, f64[1], i64, f64[1], f64, f64[1]", cache=True, nogil=True)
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
                a_value = _region_block(
                    gathered, bins, np.int64(-1), np.bool_(True), region, offsets[block], penalties, a_value, buffer
                )
                prefix_a[block + 1] = a_value
                for z in range(k + 1):
                    prefix_v[block + 1, z] = buffer[z]
            result[sample, i - start] = max_range(prefix_v[blocks], 0, k + 1, prefix_a[blocks])
    return result


@kernel(overloads=overloads_for(__name__, "screen_births"), cache=True, parallel=True, nogil=True)
def screen_births(flat, block_start, block_haps, block_bins, rows, penalties, paths, base, bounds, tolerance, limit):
    """(passes bool[n], samples scored int64[n]): whether sum_s max(V_s(P + paths[i]) - base[s], 0) exceeds ``limit``.

    bounds float64[S, n] are upper bounds on V_s(P + paths[i]) (birth_bounds). Samples are scored exactly from the
    loosest bound down; each score replaces that sample's bound, and a path is settled as soon as the scored gains
    exceed the limit or the scored gains plus the remaining bounds cannot. Bounds within ``tolerance[s]`` of base[s]
    count as no gain, as everywhere in the count step."""
    k, blocks = rows.shape
    count = len(paths)
    first, second = pair_lists(np.ones(k + 1, np.bool_))
    widest = widest_block(block_bins)
    passes = np.zeros(count, dtype=np.bool_)
    scored = np.zeros(count, dtype=np.int64)
    for i in prange(count):
        panel = np.empty((k + 1, blocks), np.int64)
        panel[:k] = rows
        panel[k] = paths[i]
        gathered = np.empty((widest, len(first)))
        excess = np.empty(len(base))
        left = 0.0
        for s in range(len(base)):
            over = bounds[s, i] - base[s]
            excess[s] = over if over > tolerance[s] else 0.0
            left += excess[s]
        gain = 0.0
        for s in np.argsort(-excess):
            if excess[s] == 0.0 or gain > limit or gain + left <= limit:
                break
            value = score_sample(
                flat, block_start, block_haps, block_bins, panel, first, second, penalties, s, gathered
            )
            gain += max(value - base[s], 0.0)
            left -= excess[s]
            scored[i] += 1
        passes[i] = gain > limit
    return passes, scored


@kernel(overloads=overloads_for(__name__, "screen_births_gains"), cache=True, parallel=True, nogil=True)
def screen_births_gains(
    flat, block_start, block_haps, block_bins, rows, penalties, paths, base, bounds, tolerance, soft_limit, limit
):
    """(gains float64[n], scored int64[n]): continuous exact trap-gain screen over ``[soft_limit, limit]`` (D06-15).

    Scores samples from the loosest bound down; stops early only when the exact gain already proves
    ``gain > limit`` (full trap activation) OR when ``gain + remaining_upper <= soft_limit`` (provably
    below the smooth trap-activation band). Inside ``(soft_limit, limit]`` scores until exact gain is
    resolved so trap activation is continuous across ``limit``.
    """
    k, blocks = rows.shape
    count = len(paths)
    first, second = pair_lists(np.ones(k + 1, np.bool_))
    widest = widest_block(block_bins)
    gains = np.zeros(count, dtype=np.float64)
    scored = np.zeros(count, dtype=np.int64)
    for i in prange(count):
        panel = np.empty((k + 1, blocks), np.int64)
        panel[:k] = rows
        panel[k] = paths[i]
        gathered = np.empty((widest, len(first)))
        excess = np.empty(len(base))
        left = 0.0
        for s in range(len(base)):
            over = bounds[s, i] - base[s]
            excess[s] = over if over > tolerance[s] else 0.0
            left += excess[s]
        gain = 0.0
        for s in np.argsort(-excess):
            if excess[s] == 0.0 or gain > limit or gain + left <= soft_limit:
                break
            value = score_sample(
                flat, block_start, block_haps, block_bins, panel, first, second, penalties, s, gathered
            )
            gain += max(value - base[s], 0.0)
            left -= excess[s]
            scored[i] += 1
        gains[i] = gain
    return gains, scored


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


@kernel(
    overloads=(
        "i64, f64[1], i64[1]*3, i64[2], f64[1], i64[2], f64[2], i64[1], i64, i64[2], i64[1]*2,"
        " i64[2], i64[1]*2, b[1], i64*4, b, i64*3, b, i64*3, i64[1]*2, f64[3]"
    ),
    cache=True,
    nogil=True,
)
def _replace_bounds_sample(
    sample,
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
    wanted,
    k,
    blocks,
    count,
    widest,
    has_region,
    size,
    n_p,
    n_q,
    store_backward,
    n_store,
    total_bins,
    prefix_bins,
    item_off,
    items,
    out,
):
    """Compute one sample's two-region replacement bounds (outlined from replace_bounds)."""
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
        return
    if total_bins == 0:
        for rg in range(nreg):
            col = columns[rg]
            for i in range(count):
                out[sample, i, col] = -np.inf
        return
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
                _store_or_meet(
                    not store_backward, stack[split], p, stored, item_off, items, suffix_of,
                    columns, out, sample, nreg, size,
                )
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
                _store_or_meet(
                    store_backward, after[0], q, stored, item_off, items, prefix_of,
                    columns, out, sample, nreg, size,
                )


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
            _replace_bounds_sample(
                np.int64(s0) + np.int64(local_s),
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
                wanted,
                k,
                blocks,
                count,
                widest,
                has_region,
                size,
                n_p,
                n_q,
                store_backward,
                n_store,
                total_bins,
                prefix_bins,
                item_off,
                items,
                out,
            )
    return out


@kernel(
    overloads="f64[1], i64[1]*3, i64[2], f64[1], f64[2], f64[3], i64[2], i64[1]*2, i64*3",
    cache=True,
    parallel=True,
    nogil=True,
)
def copy_birth_bounds(
    flat, block_start, block_haps, block_bins, rows, penalties, copy_v, copy_r, paths, common, offsets, start, stop, parts
):
    """Exact per-copy two-region birth upper bounds ``U_copy(s, P, q) >= V_s(P U {q})`` with prefix sharing.

    Uses the exact per-copy forward maxima ``copy_v[s, t]`` and founder maxima ``copy_r[s, t, x]`` of ``P``,
    eliminating Potts 2-copy switch slack (gives exact 0 slack on non-improving paths and exact twins)."""
    samples = copy_v.shape[0]
    k, blocks = rows.shape
    count = stop - start
    out = np.empty((samples, count), dtype=np.float64)
    if samples == 0 or count == 0:
        return out
    total_bins = copy_v.shape[1]
    if total_bins == 0:
        out[:, :] = -np.inf
        return out
    if parts < 1:
        parts = 1
    if parts > count:
        parts = count
    step = (count + parts - 1) // parts
    for task in prange(samples * parts):
        sample = task // parts
        part = task % parts
        lo = start + part * step
        hi = lo + step
        if hi > stop:
            hi = stop
        if lo >= hi:
            continue
        dp_a = np.empty(blocks + 1, dtype=np.float64)
        dp_pure = np.ones(blocks + 1, dtype=np.bool_)
        dp_n = np.empty((blocks + 1, k + 1), dtype=np.float64)
        n_vec = np.empty(k + 1, dtype=np.float64)
        offs = np.empty(k + 1, dtype=np.int64)
        for idx in range(lo, hi):
            b0 = 0 if idx == lo else common[idx]
            if b0 == 0:
                a = -np.inf
                pure_a = True
            else:
                a = dp_a[b0]
                pure_a = dp_pure[b0]
                for x in range(k + 1):
                    n_vec[x] = dp_n[b0, x]
            for b in range(b0, blocks):
                haps = block_haps[b]
                bins = block_bins[b]
                if bins > 0:
                    base = block_start[b] + sample * (haps * (haps + 1) // 2) * bins
                    qr = paths[idx, b]
                    for x in range(k):
                        offs[x] = base + pair_index(qr, rows[x, b]) * bins
                    offs[k] = base + pair_index(qr, qr) * bins
                    t0 = offsets[b]
                    for m in range(bins):
                        t = t0 + m
                        if t == 0:
                            a = copy_v[sample, 0]
                            pure_a = True
                            for x in range(k + 1):
                                n_vec[x] = flat[offs[x] + m]
                        else:
                            p = penalties[t]
                            best_n = max_range(n_vec, 0, k + 1, -np.inf)
                            vprev = copy_v[sample, t - 1]
                            vt = copy_v[sample, t]
                            a_prev = a
                            if math.isfinite(vprev) and math.isfinite(p):
                                a_entry = n_vec[k]
                                for x in range(k):
                                    rx = copy_r[sample, t - 1, x]
                                    gap = vprev - rx
                                    cand = vprev + (n_vec[x] - rx) if (math.isfinite(gap) and gap <= p) else n_vec[x] + p
                                    if cand > a_entry:
                                        a_entry = cand
                                if pure_a:
                                    if a_entry > vprev:
                                        pure_a = False
                                        a = a_entry + (vt - vprev)
                                    else:
                                        a = vt
                                else:
                                    a_base = a_entry if a_entry > a_prev else a_prev
                                    a = a_base + (vt - vprev)
                            else:
                                a_base = -np.inf if pure_a else a_prev
                                if math.isfinite(p):
                                    for x in range(k):
                                        cand = n_vec[x] - p
                                        if cand > a_base:
                                            a_base = cand
                                    cand_k = n_vec[k] - 2.0 * p
                                    if cand_k > a_base:
                                        a_base = cand_k
                                if a_base > -np.inf:
                                    pure_a = False
                                    if math.isfinite(vprev):
                                        a = a_base + (vt - vprev)
                                    else:
                                        e_max_p = -np.inf
                                        for x in range(k):
                                            rx_h = rows[x, b]
                                            for y in range(x, k):
                                                ev = flat[base + pair_index(rx_h, rows[y, b]) * bins + m]
                                                if ev > e_max_p:
                                                    e_max_p = ev
                                        a = a_base + e_max_p
                                else:
                                    a = vt
                            sw_n = best_n - p if math.isfinite(p) else -np.inf
                            if pure_a:
                                sw_2 = vprev - 2.0 * p if math.isfinite(p) else -np.inf
                                if sw_n > sw_2:
                                    sw_2 = sw_n
                                for x in range(k):
                                    ea = copy_r[sample, t - 1, x] - p if math.isfinite(p) else -np.inf
                                    sw_x = ea if ea > sw_2 else sw_2
                                    v = n_vec[x]
                                    n_vec[x] = (v if v > sw_x else sw_x) + flat[offs[x] + m]
                                v = n_vec[k]
                                n_vec[k] = (v if v > sw_2 else sw_2) + flat[offs[k] + m]
                            else:
                                sw_het = ((a_prev if a_prev > best_n else best_n) - p) if math.isfinite(p) else -np.inf
                                sw_hom = (a_prev - 2.0 * p) if math.isfinite(p) else -np.inf
                                if sw_n > sw_hom:
                                    sw_hom = sw_n
                                for x in range(k):
                                    v = n_vec[x]
                                    n_vec[x] = (v if v > sw_het else sw_het) + flat[offs[x] + m]
                                v = n_vec[k]
                                n_vec[k] = (v if v > sw_hom else sw_hom) + flat[offs[k] + m]
                dp_a[b + 1] = a
                dp_pure[b + 1] = pure_a
                for x in range(k + 1):
                    dp_n[b + 1, x] = n_vec[x]
            out[sample, idx - start] = max_range(n_vec, 0, k + 1, a)
    return out


@kernel(overloads="f64[2], f64[3]*2, i64[1]*6", cache=True, parallel=True, nogil=True)
def copy_onesided_bounds(copy_v, copy_r, bwd_r, offsets, block_bins, orig_map, move_f, move_g, move_b):
    """Exact O(1)-per-move per-copy upper bounds for ONESIDED(f, g, b): ``max(V_s(P), copy_R[t_cut, f] + bwd_R[t_cut+1, g])``."""
    samples = copy_v.shape[0]
    total_bins = copy_v.shape[1]
    n_moves = len(move_f)
    out = np.empty((samples, n_moves), dtype=np.float64)
    if samples == 0 or n_moves == 0:
        return out
    if total_bins == 0:
        out[:, :] = -np.inf
        return out
    last_t = total_bins - 1
    for sample in prange(samples):
        vp = copy_v[sample, last_t]
        for idx in range(n_moves):
            b = move_b[idx]
            t_cut = offsets[b] - 1
            if t_cut < 0 or t_cut + 1 >= total_bins:
                out[sample, idx] = vp
            else:
                cf = orig_map[move_f[idx]]
                cg = orig_map[move_g[idx]]
                cand = copy_r[sample, t_cut, cf] + bwd_r[sample, t_cut + 1, cg]
                out[sample, idx] = cand if cand > vp else vp
    return out


@kernel(
    overloads="f64[1], i64[1]*3, i64[2], f64[1], f64[2], f64[3], f64[2], f64[3], i64[1]*5, i64",
    cache=True,
    parallel=True,
    nogil=True,
)
def copy_local_bounds(
    flat, block_start, block_haps, block_bins, c_rows, penalties, copy_v, copy_r, bwd_v, bwd_r,
    offsets, orig_map, move_f, move_b, move_r, parts,
):
    """Exact 1-block per-copy upper bounds for LOCAL(f, b, r) moves (runs DP over block b's bins only)."""
    samples = copy_v.shape[0]
    total_bins = copy_v.shape[1]
    k = c_rows.shape[0]
    n_moves = len(move_f)
    out = np.empty((samples, n_moves), dtype=np.float64)
    if samples == 0 or n_moves == 0:
        return out
    if total_bins == 0:
        out[:, :] = -np.inf
        return out
    if parts < 1:
        parts = 1
    if parts > n_moves:
        parts = n_moves
    step = (n_moves + parts - 1) // parts
    last_t = total_bins - 1
    for task in prange(samples * parts):
        sample = task // parts
        part = task % parts
        lo = part * step
        hi = lo + step
        if hi > n_moves:
            hi = n_moves
        if lo >= hi:
            continue
        n_vec = np.empty(k + 1, dtype=np.float64)
        offs_q = np.empty(k + 1, dtype=np.int64)
        vp = copy_v[sample, last_t]
        for idx in range(lo, hi):
            b = move_b[idx]
            bins = block_bins[b]
            if bins <= 0:
                out[sample, idx] = vp
                continue
            cf = orig_map[move_f[idx]]
            qr = move_r[idx]
            haps = block_haps[b]
            base = block_start[b] + sample * (haps * (haps + 1) // 2) * bins
            for x in range(k):
                offs_q[x] = base + pair_index(qr, c_rows[x, b]) * bins
            offs_q[k] = base + pair_index(qr, qr) * bins
            t_lo = offsets[b]
            t_hi = t_lo + bins
            if t_lo == 0:
                a = copy_v[sample, 0]
                pure_a = True
            else:
                a = copy_v[sample, t_lo - 1]
                pure_a = True
                rf_prev = copy_r[sample, t_lo - 1, cf]
                for x in range(k):
                    rx = copy_r[sample, t_lo - 1, x]
                    n_vec[x] = rf_prev if rf_prev < rx else rx
                n_vec[k] = rf_prev
            best_exit = vp
            for m in range(bins):
                t = t_lo + m
                if t == 0:
                    a = copy_v[sample, 0]
                    pure_a = True
                    for x in range(k + 1):
                        n_vec[x] = flat[offs_q[x] + m]
                else:
                    p = penalties[t]
                    if m > 0:
                        bv_t = bwd_v[sample, t]
                        bv_2p = bv_t - 2.0 * p
                        for x in range(k):
                            ex_x = bwd_r[sample, t, x] - p
                            if bv_2p > ex_x:
                                ex_x = bv_2p
                            cand_e = n_vec[x] + ex_x
                            if cand_e > best_exit:
                                best_exit = cand_e
                        cand_ek = n_vec[k] + bv_2p
                        if cand_ek > best_exit:
                            best_exit = cand_ek
                    best_n = max_range(n_vec, 0, k + 1, -np.inf)
                    vprev = copy_v[sample, t - 1]
                    vt = copy_v[sample, t]
                    a_prev = a
                    if m == 0:
                        a = vt
                        pure_a = True
                    elif math.isfinite(vprev) and math.isfinite(p):
                        a_entry = n_vec[k]
                        for x in range(k):
                            rx = copy_r[sample, t - 1, x]
                            gap = vprev - rx
                            cand = vprev + (n_vec[x] - rx) if (math.isfinite(gap) and gap <= p) else n_vec[x] + p
                            if cand > a_entry:
                                a_entry = cand
                        if pure_a:
                            if a_entry > vprev:
                                pure_a = False
                                a = a_entry + (vt - vprev)
                            else:
                                a = vt
                        else:
                            a_base = a_entry if a_entry > a_prev else a_prev
                            a = a_base + (vt - vprev)
                    else:
                        a_base = -np.inf if pure_a else a_prev
                        if math.isfinite(p):
                            for x in range(k):
                                cand = n_vec[x] - p
                                if cand > a_base:
                                    a_base = cand
                            cand_k = n_vec[k] - 2.0 * p
                            if cand_k > a_base:
                                a_base = cand_k
                        if a_base > -np.inf:
                            pure_a = False
                            if math.isfinite(vprev):
                                a = a_base + (vt - vprev)
                            else:
                                e_max_p = -np.inf
                                for x in range(k):
                                    rx_h = c_rows[x, b]
                                    for y in range(x, k):
                                        ev = flat[base + pair_index(rx_h, c_rows[y, b]) * bins + m]
                                        if ev > e_max_p:
                                            e_max_p = ev
                                a = a_base + e_max_p
                        else:
                            a = vt
                    sw_n = best_n - p if math.isfinite(p) else -np.inf
                    if pure_a:
                        sw_2 = vprev - 2.0 * p if math.isfinite(p) else -np.inf
                        if sw_n > sw_2:
                            sw_2 = sw_n
                        for x in range(k):
                            ea = copy_r[sample, t - 1, x] - p if math.isfinite(p) else -np.inf
                            sw_x = ea if ea > sw_2 else sw_2
                            v = n_vec[x]
                            n_vec[x] = (v if v > sw_x else sw_x) + flat[offs_q[x] + m]
                        v = n_vec[k]
                        n_vec[k] = (v if v > sw_2 else sw_2) + flat[offs_q[k] + m]
                    else:
                        sw_het = ((a_prev if a_prev > best_n else best_n) - p) if math.isfinite(p) else -np.inf
                        sw_hom = (a_prev - 2.0 * p) if math.isfinite(p) else -np.inf
                        if sw_n > sw_hom:
                            sw_hom = sw_n
                        for x in range(k):
                            v = n_vec[x]
                            n_vec[x] = (v if v > sw_het else sw_het) + flat[offs_q[x] + m]
                        v = n_vec[k]
                        n_vec[k] = (v if v > sw_hom else sw_hom) + flat[offs_q[k] + m]
            ans = best_exit
            if t_hi == total_bins:
                end_m = max_range(n_vec, 0, k + 1, ans)
                if end_m > ans:
                    ans = end_m
            else:
                p_out = penalties[t_hi]
                bv_out = bwd_v[sample, t_hi]
                bv_2p = bv_out - 2.0 * p_out
                br_f = bwd_r[sample, t_hi, cf]
                for x in range(k):
                    br_x = bwd_r[sample, t_hi, x]
                    lo_r = br_f if br_f < br_x else br_x
                    hi_r = br_f if br_f > br_x else br_x
                    suf_x = hi_r - p_out
                    if lo_r > suf_x:
                        suf_x = lo_r
                    if bv_2p > suf_x:
                        suf_x = bv_2p
                    cand_s = n_vec[x] + suf_x
                    if cand_s > ans:
                        ans = cand_s
                suf_k = br_f if br_f > bv_2p else bv_2p
                cand_sk = n_vec[k] + suf_k
                if cand_sk > ans:
                    ans = cand_sk
            out[sample, idx] = ans
    return out


@kernel(
    overloads="f64[1], i64[1]*3, i64[2], f64[1], f64[2], f64[3], i64[1]*2",
    cache=True,
    parallel=True,
    nogil=True,
)
def copy_birth_bounds_samples(
    flat, block_start, block_haps, block_bins, rows, penalties, copy_v, copy_r, q_row, sample_ids
):
    """Exact per-copy two-region birth upper bound ``U_copy(s, P, q_row)`` for ``sample_ids``."""
    m = len(sample_ids)
    k, blocks = rows.shape
    out = np.full(m, -np.inf, dtype=np.float64)
    total_bins = copy_v.shape[1]
    if m == 0 or total_bins == 0:
        return out
    for pos in prange(m):
        sample = sample_ids[pos]
        n_vec = np.empty(k + 1, dtype=np.float64)
        offs = np.empty(k + 1, dtype=np.int64)
        a = -np.inf
        pure_a = True
        t = 0
        for b in range(blocks):
            haps = block_haps[b]
            bins = block_bins[b]
            if bins == 0:
                continue
            base = block_start[b] + sample * (haps * (haps + 1) // 2) * bins
            qr = q_row[b]
            for x in range(k):
                offs[x] = base + pair_index(qr, rows[x, b]) * bins
            offs[k] = base + pair_index(qr, qr) * bins
            for mk in range(bins):
                if t == 0:
                    a = copy_v[sample, 0]
                    pure_a = True
                    for x in range(k + 1):
                        n_vec[x] = flat[offs[x] + mk]
                else:
                    p = penalties[t]
                    best_n = max_range(n_vec, 0, k + 1, -np.inf)
                    vprev = copy_v[sample, t - 1]
                    vt = copy_v[sample, t]
                    a_prev = a
                    if math.isfinite(vprev) and math.isfinite(p):
                        a_entry = n_vec[k]
                        for x in range(k):
                            rx = copy_r[sample, t - 1, x]
                            gap = vprev - rx
                            cand = vprev + (n_vec[x] - rx) if (math.isfinite(gap) and gap <= p) else n_vec[x] + p
                            if cand > a_entry:
                                a_entry = cand
                        if pure_a:
                            if a_entry > vprev:
                                pure_a = False
                                a = a_entry + (vt - vprev)
                            else:
                                a = vt
                        else:
                            a_base = a_entry if a_entry > a_prev else a_prev
                            a = a_base + (vt - vprev)
                    else:
                        a_base = -np.inf if pure_a else a_prev
                        if math.isfinite(p):
                            for x in range(k):
                                cand = n_vec[x] - p
                                if cand > a_base:
                                    a_base = cand
                            cand_k = n_vec[k] - 2.0 * p
                            if cand_k > a_base:
                                a_base = cand_k
                        if a_base > -np.inf:
                            pure_a = False
                            if math.isfinite(vprev):
                                a = a_base + (vt - vprev)
                            else:
                                e_max_p = -np.inf
                                for x in range(k):
                                    rx_h = rows[x, b]
                                    for y in range(x, k):
                                        ev = flat[base + pair_index(rx_h, rows[y, b]) * bins + mk]
                                        if ev > e_max_p:
                                            e_max_p = ev
                                a = a_base + e_max_p
                        else:
                            a = vt
                    sw_n = best_n - p if math.isfinite(p) else -np.inf
                    if pure_a:
                        sw_2 = vprev - 2.0 * p if math.isfinite(p) else -np.inf
                        if sw_n > sw_2:
                            sw_2 = sw_n
                        for x in range(k):
                            ea = copy_r[sample, t - 1, x] - p if math.isfinite(p) else -np.inf
                            sw_x = ea if ea > sw_2 else sw_2
                            v = n_vec[x]
                            n_vec[x] = (v if v > sw_x else sw_x) + flat[offs[x] + mk]
                        v = n_vec[k]
                        n_vec[k] = (v if v > sw_2 else sw_2) + flat[offs[k] + mk]
                    else:
                        sw_het = ((a_prev if a_prev > best_n else best_n) - p) if math.isfinite(p) else -np.inf
                        sw_hom = (a_prev - 2.0 * p) if math.isfinite(p) else -np.inf
                        if sw_n > sw_hom:
                            sw_hom = sw_n
                        for x in range(k):
                            v = n_vec[x]
                            n_vec[x] = (v if v > sw_het else sw_het) + flat[offs[x] + mk]
                        v = n_vec[k]
                        n_vec[k] = (v if v > sw_hom else sw_hom) + flat[offs[k] + mk]
                t += 1
        out[pos] = max_range(n_vec, 0, k + 1, a)
    return out


@kernel(overloads=overloads_for(__name__, "pool_sums"), cache=True, parallel=True, nogil=True)
def pool_sums(out, births, index):
    """Summed bounds [birth(c), replace(0, c) .. replace(k-1, c)] per path, summed over samples
    in sample order (one thread per path): replace(f, c) takes min(out, birth(c)) where f has a
    single cover and birth(c) elsewhere (valid since (P \\ f) + c is a subset of P + c)."""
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
                    val = out[sample, i, rg]
                    totals[1 + founder] += birth if birth < val else val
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
    if blocks <= 1:
        return 1
    shared = _sorted_rows(paths)[2][1:]
    prefixes = 1 + np.cumsum(np.bincount(shared, minlength=blocks + 1)[:blocks])
    shared_rev = _sorted_rows(paths[:, ::-1])[2][1:]
    suffixes = 1 + np.cumsum(np.bincount(shared_rev, minlength=blocks)[: blocks - 1])
    pref_cum = np.cumsum(prefixes)
    suf_cum = np.empty(blocks, dtype=np.int64)
    suf_cum[0] = 0
    suf_cum[1:] = np.cumsum(suffixes)
    costs = pref_cum + suf_cum[::-1]
    return 1 + int(np.argmin(costs))


class PanelForwards:
    """Exclusion forwards of one panel; shared by every bound of one pass.

    layout: the search's EmissionLayout; rows: int64[K, n] the panel's local rows (row order
    matters). forward float64[S, T]: G; index int64[S, K]: slot of each (sample, row) whose
    single exclusion was recomputed (-1: G^{-f} = G); excluded float64[slots, T]: those
    G^{-f}; second, pairs: the covers that route two-row exclusions (region_source).
    births: per-sample birth bounds by local path (bytes key), shared between the count step
    and the pool bounds of this panel (and, by the search, between panels of one path set).

    Those arrays price a change of one or both copies once, so what is built from them bounds the join score, which
    prices every changed copy. The exact values are scores float64[S] = V_s(P), uses bool[S, K] (removing an unused
    row leaves V_s unchanged; objective.scores_and_uses) and removal_scores().
    """

    def __init__(self, layout, rows, penalty, total_bins, wanted=None, *, _precomputed=None):
        if _precomputed is not None:
            (
                self.layout,
                self.rows,
                self.total_bins,
                self.penalty,
                self.forward,
                self._singles,
                self.pairs,
                self.index,
                self.excluded,
                self.second,
                self.wanted,
                self.recomputed_per_sample,
                self.births,
                self._births_lock,
                self.scores,
                self.uses,
                self._removal_source,
                self._copy_vr,
            ) = _precomputed
            self._removal = None
            self._removal_lock = threading.Lock()
            return
        self.layout = layout
        self.rows = np.ascontiguousarray(rows, dtype=np.int64)
        self.total_bins = int(total_bins)
        self.penalty = as_penalties(penalty, self.total_bins)
        k = self.rows.shape[0]
        if wanted is None:
            mask = np.ones(k, dtype=np.bool_)
        else:
            mask = np.ascontiguousarray(wanted, dtype=np.bool_)
            if mask.shape != (k,):
                raise ValueError(f"wanted mask shape {mask.shape} does not match panel size {k}")
        self.forward, singles, self.pairs = forward_covers(
            *layout.arrays(), self.rows, self.penalty, self.total_bins, layout.samples
        )
        self._singles = singles
        self.wanted = mask
        index = np.full(singles.shape, -1, dtype=np.int64)
        need = singles if np.all(mask) else (singles & mask[None, :])
        flat = np.flatnonzero(need.ravel())
        index.ravel()[flat] = np.arange(len(flat), dtype=np.int64)
        self.index = index
        self.excluded, self.second = single_exclusions(
            *layout.arrays(), self.rows, self.penalty, self.total_bins, index, len(flat)
        )
        # Mean number of rows per sample whose exclusion was recomputed.
        self.recomputed_per_sample = len(flat) / max(1, singles.shape[0])
        self.births = {}
        self._births_lock = threading.Lock()
        self.scores, self.uses = scores_and_uses(*layout.arrays(), self.rows, self.penalty, layout.samples)
        has_potts_slack = (
            self.total_bins > 0
            and k > 0
            and layout.samples > 0
            and bool(np.all(np.isfinite(layout.arrays()[0])))
            and bool(np.all(np.isfinite(self.penalty)))
            and bool(np.any(self.forward[:, -1] > self.scores + 1e-9))
            and bool(np.all(self.penalty >= 0.0))
            and 16 * layout.samples * self.total_bins * (k + 1) <= _COPY_VR_MAX_BYTES
        )
        if has_potts_slack:
            copy_v, copy_r = copy_forward_tables(*layout.arrays(), self.rows, self.penalty, layout.samples)
            bwd_v, bwd_r = copy_backward_tables(*layout.arrays(), self.rows, self.penalty, layout.samples)
            self._copy_vr = (self.rows, copy_v, copy_r, bwd_v, bwd_r)
        else:
            self._copy_vr = None
        self._removal = None  # removal_scores(), filled by column when first read
        self._removal_lock = threading.Lock()
        self._removal_source = None  # (canonical forwards, slot -> its row, slot is its only copy) after project()

    def with_exclusions(self, wanted=None) -> PanelForwards:
        """Return a PanelForwards whose single exclusions cover ``wanted`` (None: all rows).

        Existing ``forward``, ``pairs``, ``births``, and already-computed ``excluded`` rows are
        reused without mutating ``self`` (safe under concurrent seed-refit readers).
        """
        k = self.rows.shape[0]
        req = np.ones(k, dtype=np.bool_) if wanted is None else np.ascontiguousarray(wanted, dtype=np.bool_)
        if req.shape != (k,):
            raise ValueError(f"wanted mask shape {req.shape} does not match panel size {k}")
        missing = req & ~self.wanted
        if not np.any(missing):
            return self
        extra_flat = np.flatnonzero((self._singles & missing[None, :]).ravel())
        if len(extra_flat):
            extra_index = np.full(self.index.shape, -1, dtype=np.int64)
            extra_index.ravel()[extra_flat] = np.arange(len(extra_flat), dtype=np.int64)
            extra_excluded, extra_second = single_exclusions(
                *self.layout.arrays(), self.rows, self.penalty, self.total_bins, extra_index, len(extra_flat)
            )
            base_slots = self.excluded.shape[0]
            new_index = self.index.copy()
            new_index.ravel()[extra_flat] = base_slots + np.arange(len(extra_flat), dtype=np.int64)
            new_excluded = (
                np.concatenate([self.excluded, extra_excluded], axis=0) if base_slots else extra_excluded
            )
            new_second = self.second.copy()
            new_second[:, missing, :] = extra_second[:, missing, :]
        else:
            new_index = self.index
            new_excluded = self.excluded
            new_second = self.second
        new_wanted = self.wanted | missing
        recomputed = new_excluded.shape[0] / max(1, self.index.shape[0])
        return PanelForwards(
            None,
            None,
            None,
            0,
            _precomputed=(
                self.layout,
                self.rows,
                self.total_bins,
                self.penalty,
                self.forward,
                self._singles,
                self.pairs,
                new_index,
                new_excluded,
                new_second,
                new_wanted,
                recomputed,
                self.births,
                self._births_lock,
                self.scores,
                self.uses,
                self._removal_source,
                self._copy_vr,
            ),
        )

    def project(self, target_rows, orig, mult, wanted=None) -> PanelForwards:
        """Project this canonical distinct-path PanelForwards onto ``target_rows`` sharing the same path set.

        ``orig[i]`` gives the canonical row index in ``self.rows`` of target slot ``i``, and ``mult[c]`` is
        its multiplicity in ``target_rows``. Because the Potts switch penalty is state-independent, ``G`` is
        identical and duplicated slots (``mult[c] >= 2``) can never be single covers (removing one leaves the
        other copy intact). Shares ``forward``, ``excluded``, and ``births`` zero-copy in O(N K^2).
        """
        rows = np.ascontiguousarray(target_rows, dtype=np.int64)
        samples = self.forward.shape[0]
        k = rows.shape[0]
        singles_t = np.zeros((samples, k), dtype=np.bool_)
        index_t = np.full((samples, k), -1, dtype=np.int64)
        second_t = np.zeros((samples, k, k), dtype=np.bool_)
        pairs_t = np.zeros((samples, k, k), dtype=np.bool_)
        wanted_t = np.ones(k, dtype=np.bool_)
        uses_t = np.zeros((samples, k), dtype=np.bool_)
        unique_t = np.zeros(k, dtype=np.bool_)
        if k > 0:
            orig_arr = np.asarray(orig, dtype=np.int64)
            unique_slot = np.asarray([mult[c] == 1 for c in orig], dtype=np.bool_)
            if np.any(unique_slot):
                u_pos = np.flatnonzero(unique_slot)
                u_src = orig_arr[u_pos]
                unique_t[u_pos] = True
                uses_t[:, u_pos] = self.uses[:, u_src]
                singles_t[:, u_pos] = self._singles[:, u_src]
                if wanted is None:
                    keep_u = np.ones(len(u_pos), dtype=np.bool_)
                else:
                    keep_u = np.asarray(wanted, dtype=np.bool_)[u_pos]
                k_pos = u_pos[keep_u]
                k_src = u_src[keep_u]
                if len(k_pos):
                    index_t[:, k_pos] = self.index[:, k_src]
                    second_t[:, k_pos[:, None], u_pos[None, :]] = self.second[:, k_src[:, None], u_src[None, :]]
                wanted_t[u_pos] = self.wanted[u_src] & keep_u
                lo_src = np.minimum(u_src[:, None], u_src[None, :])
                hi_src = np.maximum(u_src[:, None], u_src[None, :])
                tri = u_pos[:, None] < u_pos[None, :]
                pairs_t[:, u_pos[:, None], u_pos[None, :]] = self.pairs[:, lo_src, hi_src] & tri[None, :, :]
            for c, cnt in enumerate(mult):
                if cnt == 2:
                    i, j = (pos for pos, src in enumerate(orig) if src == c)
                    pairs_t[:, i, j] = self._singles[:, c]
        recomputed = int(np.count_nonzero(index_t >= 0)) / max(1, samples)
        return PanelForwards(
            None,
            None,
            None,
            0,
            _precomputed=(
                self.layout,
                rows,
                self.total_bins,
                self.penalty,
                self.forward,
                singles_t,
                pairs_t,
                index_t,
                self.excluded,
                second_t,
                wanted_t,
                recomputed,
                self.births,
                self._births_lock,
                self.scores,
                uses_t,
                (self, np.asarray(orig, dtype=np.int64), unique_t),
                self._copy_vr,
            ),
        )

    def removal_scores(self, founders=None):
        """Exact per-sample V_s(P minus f), samples x k, of the wanted rows among ``founders`` (None: all of them); NaN
        in columns no call has asked for. V_s(P) where the row is unused or has another copy in the panel, else the
        score of the remaining rows. The array is shared and filled on demand: callers must not write to it."""
        ask = np.zeros(self.uses.shape[1], dtype=np.bool_)
        ask[slice(None) if founders is None else np.asarray(founders, dtype=np.int64)] = True
        return self._removal_columns(ask & self.wanted)

    def _removal_columns(self, ask):
        """removal_scores() of the rows in the mask ``ask``, whether or not their exclusions are ``wanted``."""
        samples, k = self.uses.shape
        with self._removal_lock:
            if self._removal is None:
                self._removal = np.full((samples, k), np.nan)
                self._removal_known = np.zeros(k, dtype=np.bool_)
            at = np.flatnonzero(ask & ~self._removal_known)
            if len(at):
                values = np.repeat(self.scores[:, None], len(at), axis=1)
                if self._removal_source is not None:
                    source, orig, unique = self._removal_source
                    own = np.flatnonzero(unique[at])
                    if len(own):
                        columns = orig[at[own]]
                        of_source = np.zeros(source.uses.shape[1], dtype=np.bool_)
                        of_source[columns] = True
                        values[:, own] = source._removal_columns(of_source)[:, columns]
                else:
                    sample, column = np.nonzero(self.uses[:, at])
                    if len(sample):
                        with bounded_team(len(sample)):
                            values[sample, column] = score_removals(
                                *self.layout.arrays(), self.rows, self.penalty, sample.astype(np.int64), at[column]
                            )
                self._removal[:, at] = values
                self._removal_known[at] = True
            return self._removal

    def birth_values(self, paths, offsets, *, cache: bool = True, max_cache_bytes: int = _BIRTH_CACHE_BYTES):
        """Per-sample birth bounds (samples x paths) of local paths, by birth_bounds over the
        sorted distinct paths not yet known for this panel (self.births keeps them by path, for
        the count step and the pool bounds of this panel, bounded by ``max_cache_bytes``).
        Pass ``cache=False`` for transient shadow queries so they do not fill ``self.births``."""
        paths = np.ascontiguousarray(paths, dtype=np.int64)
        n_paths = len(paths)
        samples = self.forward.shape[0]
        if not n_paths or samples == 0:
            return np.empty((samples, n_paths), dtype=np.float64)
        out = np.empty((samples, n_paths), dtype=np.float64)
        lock = self._births_lock
        raw = paths.tobytes()
        stride = paths.shape[1] * paths.itemsize
        missing_rows: list[int] = []
        missing_keys: list[bytes] = []
        first_seen: dict[bytes, int] = {}
        dup_pairs: list[tuple[int, int]] = []
        hits: list[tuple[int, np.ndarray]] = []
        with lock:
            births = self.births
            for idx in range(n_paths):
                off = idx * stride
                key = raw[off : off + stride]
                prev_idx = first_seen.get(key)
                if prev_idx is not None:
                    dup_pairs.append((prev_idx, idx))
                    continue
                first_seen[key] = idx
                cached = births.get(key)
                if cached is not None:
                    hits.append((idx, cached))
                else:
                    missing_rows.append(idx)
                    missing_keys.append(key)
        for idx, cached in hits:
            out[:, idx] = cached
        del first_seen, raw, hits
        if missing_rows:
            missing_idx = np.asarray(missing_rows, dtype=np.int64)
            todo = paths[missing_idx]
            count = len(todo)
            order, ordered, common = _sorted_rows(todo)
            ordered = np.ascontiguousarray(ordered)
            threads = max(1, numba.get_num_threads())
            offsets = np.ascontiguousarray(offsets, dtype=np.int64)
            max_entries = max(0, int(max_cache_bytes) // (8 * samples)) if cache else 0
            chunk = max(1, min(_BIRTH_CHUNK, _REPLACE_CHUNK_BYTES // (8 * samples)))
            for start in range(0, count, chunk):
                stop = min(count, start + chunk)
                parts = max(1, min(stop - start, -(-2 * threads // samples)))
                if self._copy_vr is not None:
                    c_rows, copy_v, copy_r, _, _ = self._copy_vr
                    values = copy_birth_bounds(
                        *self.layout.arrays(),
                        c_rows,
                        self.penalty,
                        copy_v,
                        copy_r,
                        ordered,
                        common,
                        offsets,
                        start,
                        stop,
                        parts,
                    )
                else:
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
                chunk_order = order[start:stop]
                out[:, missing_idx[chunk_order]] = values
                if cache and max_entries > 0:
                    with lock:
                        births = self.births
                        room = max_entries - len(births)
                        if room > 0:
                            to_store = []
                            for column, position in enumerate(chunk_order.tolist()):
                                key = missing_keys[position]
                                if key not in births:
                                    to_store.append((key, column))
                                    if len(to_store) >= room:
                                        break
                            for key, column in to_store:
                                births[key] = values[:, column].copy()
        for src_idx, dst_idx in dup_pairs:
            out[:, dst_idx] = out[:, src_idx]
        return out

    def pool_bounds(
        self,
        paths,
        offsets,
        keep,
        replaced=None,
        *,
        max_kept_bytes: int = _KEPT_BOUNDS_BYTES,
        max_birth_bytes: int | None = None,
    ):
        """Summed bounds of [birth(c), replace(0, c) .. replace(k-1, c)] per pool path (rows of
        paths), as one (len(paths), k + 1) array, and the per-sample bounds of the replacements
        whose sum keep(sums) retains ({(path, column): vector}), capped at ``max_kept_bytes``
        (omitted entries fall back to full-sample filtering in :meth:`replacement_scores`).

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
        kept_limit = max(0, int(max_kept_bytes))
        kept_bytes = 0
        vec_bytes = 8 * max(1, samples)
        wanted = np.ones(k, dtype=np.bool_)
        if replaced is not None:
            wanted[:] = False
            wanted[list(replaced)] = True
        if samples == 0:
            result.fill(0.0)
            for path, column in zip(*np.nonzero(keep(result)), strict=False):
                if column and wanted[column - 1] and kept_bytes + vec_bytes <= kept_limit:
                    kept[(int(path), int(column))] = np.empty(0, dtype=np.float64)
                    kept_bytes += vec_bytes
            return result, kept
        offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        singles = self.index >= 0
        if not bool(np.any(singles[:, wanted])):
            # No wanted founder has any single exclusion (e.g., pass-0 duplicate-seed refits):
            # every wanted replacement bound equals birth_values(path) identically; skip replace_bounds.
            part = np.ascontiguousarray(
                self.birth_values(paths, offsets)
                if max_birth_bytes is None
                else self.birth_values(paths, offsets, max_cache_bytes=max_birth_bytes),
                dtype=np.float64,
            )
            b_sums = column_sums(part)
            result[:, :] = b_sums[:, None]
            if not np.all(wanted):
                result[:, 1:][:, ~wanted & np.any(singles, axis=0)] = -np.inf
            for path, column in zip(*np.nonzero(keep(result)), strict=False):
                if column and wanted[column - 1] and kept_bytes + vec_bytes <= kept_limit:
                    kept[(int(path), int(column))] = part[:, path].copy()
                    kept_bytes += vec_bytes
            return result, kept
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
            raw_births = (
                self.birth_values(group, offsets)
                if max_birth_bytes is None
                else self.birth_values(group, offsets, max_cache_bytes=max_birth_bytes)
            )
            part = np.ascontiguousarray(raw_births, dtype=np.float64)
            sums = pool_sums(out, part, self.index)
            result[start : start + len(group)] = sums
            for path, column in zip(*np.nonzero(keep(sums)), strict=False):
                if column and wanted[column - 1] and kept_bytes + vec_bytes <= kept_limit:
                    founder = column - 1
                    vector = part[:, path].copy()
                    single = slot[:, founder] >= 0
                    vector[single] = np.minimum(vector[single], out[rows_of[single], path, slot[single, founder]])
                    kept[(start + int(path), int(column))] = vector
                    kept_bytes += vec_bytes
        return result, kept

    def replacement_scores(self, founder, new_row, trial_rows, removal, sample_bounds=None):
        """Exact per-sample scores V_s(P') of the panel P' = P with row ``founder`` replaced by the
        local path ``new_row`` (``trial_rows``: P' as int64[K, n]; ``removal``: removal_scores()).

        P minus f is contained in P', so lower_s = V_s(P minus f) <= V_s(P') <= U_s (the move's
        two-region bound). V_s(P') is computed (score_samples of a sample subset) only where U_s
        exceeds lower_s; elsewhere the new path's states never exceed the running maximum of
        P minus f, so V_s(P') = lower_s within SPARSE_RELATIVE. sample_bounds (optional): the move's per-sample
        bounds from the bulk bounds of its neighbourhood, which equal U_s or exceed it, up to float
        rounding (a 1e-6 relative margin covers it); U_s is recomputed only where they leave the
        comparison open, so the scored samples are those of the full comparison. Returns
        (scores, samples scored). At a one-path panel P minus f is empty (lower_s = -inf), so
        every sample is scored.
        """
        lower = removal[:, founder]
        tolerance = np.full(len(lower), -np.inf)
        finite = np.isfinite(lower)
        tolerance[finite] = lower[finite] + _SPARSE_SCORE_RELATIVE * (1.0 + np.abs(lower[finite]))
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
        if len(need) and self._copy_vr is not None:
            c_rows, copy_v, copy_r, _, _ = self._copy_vr
            with bounded_team(len(need)):
                c_upper = copy_birth_bounds_samples(
                    *self.layout.arrays(),
                    c_rows,
                    self.penalty,
                    copy_v,
                    copy_r,
                    np.ascontiguousarray(new_row, dtype=np.int64),
                    need,
                )
            need = need[c_upper > tolerance[need]]
        if len(need):
            with bounded_team(len(need)):
                values[need] = score_samples(
                    *self.layout.arrays(), np.ascontiguousarray(trial_rows, dtype=np.int64), self.penalty, need
                )
        return values, len(need)

    def tighten_structural_bounds(self, moves, pool, local_new, offsets, totals, sample_bounds, keep):
        """Tighten surviving LOCAL/ONESIDED structural bounds using O(1) ONESIDED and 1-block LOCAL copy bounds."""
        if self._copy_vr is None or moves.kernel_moves <= pool:
            return
        c_rows, copy_v, copy_r, bwd_v, bwd_r = self._copy_vr
        samples = copy_v.shape[0]
        if samples == 0:
            return
        orig_map = (
            np.ascontiguousarray(self._removal_source[1], dtype=np.int64)
            if self._removal_source is not None
            else np.arange(self.rows.shape[0], dtype=np.int64)
        )
        offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        lo_slice = slice(pool, moves.kernel_moves)
        surv_mask = keep(totals[lo_slice])
        kinds = moves.kind[lo_slice]
        # Kind codes from moves.py: LOCAL == 1, ONESIDED == 2
        os_rel = np.flatnonzero(surv_mask & (kinds == 2))
        loc_rel = np.flatnonzero(surv_mask & (kinds == 1))
        chunk = max(64, _REPLACE_CHUNK_BYTES // (8 * max(1, samples)))
        if len(os_rel):
            os_abs = pool + os_rel
            f_arr = np.ascontiguousarray(moves.first_removed[os_abs], dtype=np.int64)
            g_arr = np.ascontiguousarray(moves.canonical[os_abs, 2], dtype=np.int64)
            b_arr = np.ascontiguousarray(moves.canonical[os_abs, 3], dtype=np.int64)
            for s0 in range(0, len(os_abs), chunk):
                s1 = min(len(os_abs), s0 + chunk)
                vals = copy_onesided_bounds(
                    copy_v,
                    copy_r,
                    bwd_r,
                    offsets,
                    self.layout.bins,
                    orig_map,
                    f_arr[s0:s1],
                    g_arr[s0:s1],
                    b_arr[s0:s1],
                )
                for i_loc, m_abs in enumerate(os_abs[s0:s1].tolist()):
                    cvec = vals[:, i_loc]
                    prev_vec = sample_bounds.get(m_abs)
                    if prev_vec is not None:
                        tight = np.minimum(prev_vec, cvec)
                        new_sum = float(tight.sum())
                        totals[m_abs] = new_sum
                        if keep(new_sum):
                            sample_bounds[m_abs] = tight
                        else:
                            sample_bounds.pop(m_abs, None)
                    else:
                        c_sum = float(cvec.sum())
                        if c_sum < totals[m_abs]:
                            totals[m_abs] = c_sum
        if len(loc_rel):
            loc_abs = pool + loc_rel
            f_arr = np.ascontiguousarray(moves.first_removed[loc_abs], dtype=np.int64)
            b_arr = np.ascontiguousarray(moves.canonical[loc_abs, 3], dtype=np.int64)
            r_arr = np.ascontiguousarray(local_new[moves.first_new[loc_abs], b_arr], dtype=np.int64)
            threads = max(1, numba.get_num_threads())
            for s0 in range(0, len(loc_abs), chunk):
                s1 = min(len(loc_abs), s0 + chunk)
                parts = max(1, min(s1 - s0, -(-2 * threads // samples)))
                vals = copy_local_bounds(
                    *self.layout.arrays(),
                    c_rows,
                    self.penalty,
                    copy_v,
                    copy_r,
                    bwd_v,
                    bwd_r,
                    offsets,
                    orig_map,
                    f_arr[s0:s1],
                    b_arr[s0:s1],
                    r_arr[s0:s1],
                    parts,
                )
                for i_loc, m_abs in enumerate(loc_abs[s0:s1].tolist()):
                    cvec = vals[:, i_loc]
                    prev_vec = sample_bounds.get(m_abs)
                    if prev_vec is not None:
                        tight = np.minimum(prev_vec, cvec)
                        new_sum = float(tight.sum())
                        totals[m_abs] = new_sum
                        if keep(new_sum):
                            sample_bounds[m_abs] = tight
                        else:
                            sample_bounds.pop(m_abs, None)
                    else:
                        c_sum = float(cvec.sum())
                        if c_sum < totals[m_abs]:
                            totals[m_abs] = c_sum


def forwards_entry_bytes(entry: Any) -> int:
    """Estimated retained array bytes of a cached ``PanelForwards`` entry (0 for array-less test stubs). A projected
    entry shares ``forward`` and ``excluded`` with the panel it was projected from and keeps that panel alive for its
    removal scores; the shared arrays are counted in each entry that holds them, so the sum never undercounts them."""
    total = 0
    names = ("forward", "excluded", "index", "_singles", "pairs", "second", "scores", "uses", "_removal", "_removal_known")
    for name in names:
        arr = getattr(entry, name, None)
        if isinstance(arr, np.ndarray):
            total += int(arr.nbytes)
    copy_vr = getattr(entry, "_copy_vr", None)
    if copy_vr is not None and getattr(entry, "_removal_source", None) is None:
        total += int(copy_vr[1].nbytes) + int(copy_vr[2].nbytes) + int(copy_vr[3].nbytes) + int(copy_vr[4].nbytes)
    return total


def forwards_budget_bytes(search: Any, default_kept: int = 3) -> int:
    """Byte budget for ``forwards_cache`` matching ``hierarchy/costs.py``'s ``FORWARDS_KEPT`` debit."""
    override = getattr(search, "forwards_cache_bytes", None)
    if override is not None:
        return max(0, int(override))
    layout = getattr(search, "layout", None)
    samples = int(getattr(search, "samples", getattr(layout, "samples", 0) if layout is not None else 0))
    total_bins = int(getattr(search, "total_bins", getattr(layout, "total_bins", 0) if layout is not None else 0))
    sizes = getattr(search, "block_sizes", getattr(layout, "founders", ()) if layout is not None else ())
    max_k = max((int(x) for x in sizes), default=1)
    kept = max(1, int(default_kept))
    return kept * (8 * samples * total_bins * (max_k + 2) + samples * (8 + max_k * (18 + 2 * max_k)))


def trim_forwards_cache(search: Any, *, max_entries: int | None = None, default_kept: int = 3) -> None:
    """Evict oldest ``forwards_cache`` entries to enforce both entry count and byte budget.

    Caller must hold ``search._cache_lock`` when concurrent readers/writers access ``forwards_cache``.
    Retains the single most-recent entry when ``limit >= 1`` even if one panel exceeds the nominal
    ``max_k`` budget after births.
    """
    cache = getattr(search, "forwards_cache", None)
    if not cache:
        return
    limit = (
        max(int(default_kept), int(getattr(search, "forwards_kept", default_kept)))
        if max_entries is None
        else max(0, int(max_entries))
    )
    while len(cache) > limit:
        cache.pop(next(iter(cache)))
    if len(cache) <= 1:
        return
    budget = forwards_budget_bytes(search, default_kept=default_kept)
    sizes = [forwards_entry_bytes(entry) for entry in cache.values()]
    total = sum(sizes)
    idx = 0
    while len(cache) > 1 and total > budget:
        cache.pop(next(iter(cache)))
        total -= sizes[idx]
        idx += 1


__all__ = [
    "PanelForwards",
    "birth_bounds",
    "screen_births",
    "screen_births_gains",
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
