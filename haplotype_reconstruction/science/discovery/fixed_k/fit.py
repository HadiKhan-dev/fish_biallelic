"""Fixed-K fits of many starts: one frontier engine over the deterministic coordinate map.

Biological consumers fit complete families of the two consistent usage-tie schedules.
The second schedule is run only if the first encounters a positive-usage tie. A(H) and
untied H transitions are shared; tied H transitions, full fits and fixed-point proofs
are schedule-specific. A scalar fit of an ordered panel H0 is the trajectory H0 -> H1 = H(A(H0)) -> ...
of the switch-aware Option 4B + H4 A step (assign.py) and RLE H step (update.py). It stops at a
fixed point (an H step that changes nothing: the fit's assignments are then A of the final panel),
when the trajectory enters a cycle (it then returns the cycle's lowest-NLL state, unconverged) or
after ``max_iterations`` steps (the assignments are then recomputed for the last panel). A fit
result is the tuple ``(H, A, per_sample_cost, unknown_slots, iterations, nll, tie_offsets,
tie_states, bin_assignments)``. Arrays are read-only.

The map is deterministic, so every state's transition A(H), H(A(H)) is memoised in the block's
workspace and all starts of a batch advance together as a frontier: equal states are evaluated
once, a frontier of several uncached states populates Option 4B chunk slots once and evaluates
panels in parallel, and a single uncached state runs the internally parallel A and H steps.
Results never depend on batch composition or threads.
"""

from __future__ import annotations

from bisect import bisect_left
import math
from collections.abc import Iterable, Sequence
from typing import Any, Literal, overload

import numpy as np
from numba import prange

from ....core.concurrency import ThreadSource
from ....core.errors import InvariantError
from ....core.kernels import kernel
from ....core.ties import BlockQuanta, fixed_policy, tie_classes
from ...shared.misfit import start_copy_mass
from ..panel import (
    BinAssignments,
    FitResult,
    FixedKSolution,
    canonical_solution,
    compact_ties,
    deduplicate,
    lexicographic_row_order,
    panel_key,
    symmetric_orbit_cap,
    unique_rows,
)
from ..parameters import (
    FIT_PANELS_COLLAPSE_BASE,
    FIT_PANELS_COLLAPSE_FACTOR,
    FIT_PANELS_MIN_COLLAPSE_DEPTH,
    FixedKModelParameters,
)
from .assign import (
    _EMPTY_TABLE,
    _build_bin_assignments,
    _emission_mode,
    assign,
    assign_batch_parallel,
    assign_batch_shared_parallel,
    assign_from_slots,
    chunk_patterns,
    pair_indices,
)
from .update import rle_fractional_step, rle_singleton_step, update_founders
from .workspace import FixedKWorkspace

# Transient frontier buffer ceiling (scaled with thread count so wide nodes hit panel-parallel frontier);
# larger batches split cleanly with identical results.
_FRONTIER_BUFFER_BYTES = 32 * 1024 * 1024
_FRONTIER_BUFFER_BYTES_PER_THREAD = 4 * 1024 * 1024


def _readonly(*arrays):
    for array in arrays:
        array.setflags(write=False)


def _assignment_record(assignments, cost, unknown_slots, mask, bin_assignments: BinAssignments | None = None):
    """Immutable A(H) record: (assignments, per-sample cost, unknown slots, total NLL, tie_offsets, tie_states, bin_assignments)."""
    _readonly(assignments, cost, unknown_slots)
    offsets, states = compact_ties(mask)
    return (assignments, cost, unknown_slots, math.fsum(cost.tolist()), offsets, states, bin_assignments)


def _fit_result(haplotypes, record, iterations):
    """A fit result tuple from an ordered panel (taken over: made read-only) and its assignment record."""
    haplotypes.setflags(write=False)
    return (
        haplotypes,
        record[0],
        record[1],
        record[2],
        int(iterations),
        record[3],
        record[4],
        record[5],
        record[6],
    )


def _same_rle_assignments(current_record, previous_state) -> bool:
    if previous_state is None:
        return False
    rle = current_record[6]
    prev_rle = previous_state[1]
    if rle is not None and prev_rle is not None:
        return bool(
            np.array_equal(rle.seg_offsets, prev_rle.seg_offsets)
            and np.array_equal(rle.seg_bstop, prev_rle.seg_bstop)
            and np.array_equal(rle.seg_a, prev_rle.seg_a)
            and np.array_equal(rle.seg_b, prev_rle.seg_b)
            and np.array_equal(rle.tie_offsets, prev_rle.tie_offsets)
            and np.array_equal(rle.tie_states, prev_rle.tie_states)
        )
    return bool(np.array_equal(current_record[0], previous_state[0]))


def _assignment_scalar(workspace, haplotypes, key):
    workspace.fit_schedule_counts["a_evaluations"] += 1
    record = _assignment_record(*assign(workspace, haplotypes, with_ties=True, with_bins=True))
    workspace.remember_assignment(key, record)
    return record


def _transition_scalar(workspace, haplotypes, key, schedule_reverse=False):
    record = workspace.cached_assignment(key)
    if record is None:
        record = _assignment_scalar(workspace, haplotypes, key)
    else:
        workspace.fit_schedule_counts["a_reuses_for_h"] += 1
    following = np.array(haplotypes, dtype=np.int64, order="C", copy=True)
    changes, tied, commuting = update_founders(
        workspace,
        following,
        record[0],
        None,
        bin_assignments=record[6],
        schedule_reverse=schedule_reverse,
        with_transition_certificate=True,
    )
    workspace.fit_schedule_counts["h_sweeps"] += 1
    workspace.fit_schedule_counts["tied_h_sweeps"] += int(tied)
    workspace.fit_schedule_counts["commuting_tied_h_sweeps"] += int(tied and commuting)
    workspace.fit_schedule_counts["stationary_tied_h_sweeps"] += int(tied and not commuting and changes == 0)
    return workspace.remember_transition(
        key, record, workspace.state_key(following), changes, schedule_reverse, tied, commuting
    )


# ---------------------------------------------------------------------------------------------
# Batched transitions of a frontier of distinct ordered panels (same K).
# ---------------------------------------------------------------------------------------------
def _distinct_byte_rows(rows):
    """(first index, inverse) of distinct rows of a 2-D uint8 matrix via one stable lexsort."""
    n, width = rows.shape
    if width == 0:
        return np.zeros(min(n, 1), dtype=np.intp), np.zeros(n, dtype=np.intp)
    order = np.lexsort(rows.T[::-1])
    ordered = rows[order]
    new = np.ones(n, dtype=bool)
    new[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
    inverse = np.empty(n, dtype=np.intp)
    inverse[order] = np.cumsum(new) - 1
    return order[new], inverse


@kernel(overloads="i64[2], i64[1]:ro, i64[1]:ro, i64", cache=True, nogil=True)
def _distinct_row_pairs(row_inverse, first, second, n_rows):
    """Group unordered row pairs in linear time and space in the number of occurrences.

    Bucket by the smaller row id. Inside a bucket the larger id directly indexes the label.
    Each insertion depends on the preceding head and first occurrences share one label,
    so do this once per frontier before the parallel assignments.
    """
    pairs = len(first)
    size = len(row_inverse) * pairs
    heads = np.full(n_rows, -1, dtype=np.int64)
    links = np.empty(size, dtype=np.int64)
    inverse = np.empty(size, dtype=np.int64)
    for b in range(len(row_inverse)):
        for p in range(pairs):
            i = row_inverse[b, first[p]]
            j = row_inverse[b, second[p]]
            lo, hi = min(i, j), max(i, j)
            slot = b * pairs + p
            links[slot] = heads[lo]
            heads[lo] = slot
            inverse[slot] = hi
    labels = np.full(n_rows, -1, dtype=np.int64)
    left = np.empty(size, dtype=np.int64)
    right = np.empty(size, dtype=np.int64)
    count = 0
    for lo in range(n_rows):
        bucket_start = count
        slot = heads[lo]
        while slot >= 0:
            hi = inverse[slot]
            if labels[hi] < bucket_start:
                labels[hi] = count
                left[count], right[count] = lo, hi
                count += 1
            inverse[slot] = labels[hi]
            slot = links[slot]
    return left[:count], right[:count], inverse


def _batch_distinct_slots(workspace: FixedKWorkspace, batch: np.ndarray, first: np.ndarray, second: np.ndarray):
    """Populate Option 4B chunk tables once for a batch of panels and return distinct-row/pair maps and slots."""
    b_count, k, length = batch.shape
    packed = np.packbits(batch, axis=2, bitorder="little")
    row_first, row_inverse = _distinct_byte_rows(packed.reshape(b_count * k, -1))
    row_inverse = np.ascontiguousarray(row_inverse.reshape(b_count, k), dtype=np.int64)
    distinct_rows = np.ascontiguousarray(batch.reshape(b_count * k, length)[row_first], dtype=np.int64)
    empty_idx = np.zeros(0, dtype=np.int64)
    row_pat_distinct, _ = chunk_patterns(
        distinct_rows, empty_idx, empty_idx, workspace.chunk_starts, workspace.chunk_stops
    )
    tables = workspace.patterns
    distinct_row_slots = np.ascontiguousarray(tables.slots(row_pat_distinct), dtype=np.int32)
    pair_i, pair_j, pair_inverse_flat = _distinct_row_pairs(row_inverse, first, second, len(row_first))
    distinct_pair_pat = np.ascontiguousarray(row_pat_distinct[pair_i] & row_pat_distinct[pair_j], dtype=np.uint8)
    distinct_pair_slots = np.ascontiguousarray(tables.slots(distinct_pair_pat), dtype=np.int32)
    pair_inverse = np.ascontiguousarray(pair_inverse_flat.reshape(b_count, len(first)), dtype=np.int64)
    return distinct_row_slots, distinct_pair_slots, pair_i, pair_j, row_inverse, pair_inverse


def _batch_chunk_slots(workspace: FixedKWorkspace, batch: np.ndarray, first: np.ndarray, second: np.ndarray):
    """Populate Option 4B chunk tables once for a batch of panels and return (b, n_chunks, state) slots."""
    b_count = batch.shape[0]
    if workspace.all_unit:
        empty = np.zeros((b_count, 1, 1), dtype=np.int32)
        return empty, empty
    distinct_row_slots, distinct_pair_slots, _pi, _pj, row_inverse, pair_inverse = _batch_distinct_slots(
        workspace, batch, first, second
    )
    all_row_slots = np.ascontiguousarray(distinct_row_slots[row_inverse].transpose(0, 2, 1), dtype=np.int32)
    all_pair_slots = np.ascontiguousarray(distinct_pair_slots[pair_inverse].transpose(0, 2, 1), dtype=np.int32)
    return all_row_slots, all_pair_slots


def _build_shared_core_groups(
    row_inverse: np.ndarray,
    pair_inverse: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    k: int,
    min_group_size: int = 2,
):
    """Partition panels sharing an exact ordered (k - 1)-row core into groups for UB_D pruning."""
    b_count = row_inverse.shape[0]
    k_c = k - 1
    n_pairs = len(first)
    n_c_pairs = (k_c * (k_c + 1)) // 2
    n_c_states = n_c_pairs + k_c + 1
    c_first, c_second = pair_indices(k_c)

    panel_group = np.full(b_count, -1, dtype=np.int64)
    panel_d_pairs = np.zeros((b_count, k), dtype=np.int64)
    panel_d_row = np.full(b_count, -1, dtype=np.int64)
    panel_c_row_map = np.zeros((b_count, k), dtype=np.int16)
    panel_c_st_map = np.zeros((b_count, n_c_states), dtype=np.int32)

    if b_count < min_group_size or k < 2:
        return (
            c_first,
            c_second,
            np.zeros((0, k_c), dtype=np.int64),
            np.zeros((0, n_c_pairs), dtype=np.int64),
            panel_group,
            panel_d_pairs,
            panel_d_row,
            panel_c_row_map,
            panel_c_st_map,
        )

    rows_list = row_inverse.tolist()
    core_members: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for p_idx, r_list in enumerate(rows_list):
        if len(set(r_list)) != k:
            continue
        r_tup = tuple(r_list)
        for drop in range(k):
            core = r_tup[:drop] + r_tup[drop + 1 :]
            core_members.setdefault(core, []).append((p_idx, drop))

    candidates = [(len(members), core, members) for core, members in core_members.items() if len(members) >= min_group_size]
    if not candidates:
        return (
            c_first,
            c_second,
            np.zeros((0, k_c), dtype=np.int64),
            np.zeros((0, n_c_pairs), dtype=np.int64),
            panel_group,
            panel_d_pairs,
            panel_d_row,
            panel_c_row_map,
            panel_c_st_map,
        )
    candidates.sort(key=lambda item: (-item[0], item[1]))

    # Precompute pair state indices (in 0..n_pairs-1) touching each row r in 0..k-1.
    row_pair_indices = [
        np.flatnonzero((first == r) | (second == r)).astype(np.int64) for r in range(k)
    ]
    c_first_l = c_first.tolist()
    c_second_l = c_second.tolist()
    pair_idx_lut = [[0] * k for _ in range(k)]
    for st in range(n_pairs):
        fi = int(first[st])
        fj = int(second[st])
        pair_idx_lut[fi][fj] = st
        pair_idx_lut[fj][fi] = st

    assigned = [False] * b_count
    g_core_rows: list[tuple[int, ...]] = []
    g_core_pairs: list[list[int]] = []

    for _cnt, core, members in candidates:
        rem = [(p_idx, drop) for p_idx, drop in members if not assigned[p_idx]]
        if len(rem) < min_group_size:
            continue
        g_id = len(g_core_rows)
        g_core_rows.append(core)
        # Extract distinct pair IDs of core from its first panel member.
        p0, drop0 = rem[0]
        pos0 = [r for r in range(k) if r != drop0]
        p0_pinv = pair_inverse[p0]
        g_core_pairs.append([int(p0_pinv[pair_idx_lut[pos0[ci]][pos0[cj]]]) for ci, cj in zip(c_first_l, c_second_l)])
        for p_idx, drop in rem:
            assigned[p_idx] = True
            panel_group[p_idx] = g_id
            panel_d_row[p_idx] = drop
            panel_d_pairs[p_idx] = row_pair_indices[drop]
            pos = [r for r in range(k) if r != drop]
            for ci in range(k_c):
                panel_c_row_map[p_idx, ci] = pos[ci]
            panel_c_row_map[p_idx, k_c] = k
            st_map = panel_c_st_map[p_idx]
            for cp in range(n_c_pairs):
                st_map[cp] = pair_idx_lut[pos[c_first_l[cp]]][pos[c_second_l[cp]]]
            for ci in range(k_c):
                st_map[n_c_pairs + ci] = n_pairs + pos[ci]
            st_map[n_c_pairs + k_c] = n_pairs + k

    if not g_core_rows:
        return (
            c_first,
            c_second,
            np.zeros((0, k_c), dtype=np.int64),
            np.zeros((0, n_c_pairs), dtype=np.int64),
            panel_group,
            panel_d_pairs,
            panel_d_row,
            panel_c_row_map,
            panel_c_st_map,
        )
    return (
        c_first,
        c_second,
        np.ascontiguousarray(g_core_rows, dtype=np.int64),
        np.ascontiguousarray(g_core_pairs, dtype=np.int64),
        panel_group,
        panel_d_pairs,
        panel_d_row,
        panel_c_row_map,
        panel_c_st_map,
    )


@kernel(
    overloads=(
        "i64[3], i64[1]:ro, i64[1]:ro, i32[2], i64[1], i32[1], i32[1], i16[1], i16[1], i64[1], i64[1], i64[1], "
        "i32[1], i64[1]:ro, i64[1]:ro, b[1]:ro, f64[3]:ro, f64[3]:ro, f64, b, f64"
    ),
    cache=True, parallel=True, nogil=True,
)
def _update_frontier_rle(
    batch,
    bin_starts,
    bin_stops,
    all_seg_offsets,
    panel_seg_off,
    all_bstart,
    all_bstop,
    all_a,
    all_b,
    panel_tie_off_ptr,
    all_tie_offsets,
    panel_tie_st_ptr,
    all_tie_states,
    first,
    second,
    uninformative,
    genotype_cost_by_sample,
    unknown_cost_by_sample,
    tie,
    reverse,
    cost_bound,
):
    """Panel-parallel RLE H sweep reusing the exact single-panel kernels."""
    b_count = batch.shape[0]
    following = batch.copy()
    changes = np.empty(b_count, dtype=np.int64)
    usage_ties = np.zeros(b_count, dtype=np.bool_)
    commuting = np.zeros(b_count, dtype=np.bool_)
    for panel in prange(b_count):
        s0 = panel_seg_off[panel]
        s1 = panel_seg_off[panel + 1]
        ts0 = panel_tie_st_ptr[panel]
        ts1 = panel_tie_st_ptr[panel + 1]
        if ts1 == ts0:
            ch, ut, cm = rle_singleton_step(
                following[panel],
                bin_starts,
                bin_stops,
                all_seg_offsets[panel],
                all_bstart[s0:s1],
                all_bstop[s0:s1],
                all_a[s0:s1],
                all_b[s0:s1],
                uninformative,
                genotype_cost_by_sample,
                unknown_cost_by_sample,
                tie,
                reverse,
            )
        else:
            to0 = panel_tie_off_ptr[panel]
            to1 = panel_tie_off_ptr[panel + 1]
            ch, ut, cm = rle_fractional_step(
                following[panel],
                bin_starts,
                bin_stops,
                all_seg_offsets[panel],
                all_bstart[s0:s1],
                all_bstop[s0:s1],
                all_a[s0:s1],
                all_b[s0:s1],
                all_tie_offsets[to0:to1],
                all_tie_states[ts0:ts1],
                first,
                second,
                uninformative,
                genotype_cost_by_sample,
                unknown_cost_by_sample,
                tie,
                reverse,
                cost_bound,
            )
        changes[panel] = ch
        usage_ties[panel] = ut
        commuting[panel] = cm
    return following, changes, usage_ties, commuting


def _assignment_batch(workspace: FixedKWorkspace, matrices, keys):
    """Cache exact A-only frontiers with shared chunk-table population."""
    b_count = len(matrices)
    k = matrices[0].shape[0]
    n_states = k * (k + 1) // 2 + k + 1
    threads = workspace.refresh_threads()
    per_panel_bytes = max(1, workspace.samples * (64 + n_states))
    frontier_budget = max(_FRONTIER_BUFFER_BYTES, _FRONTIER_BUFFER_BYTES_PER_THREAD * threads)
    max_panels = max(1, frontier_budget // per_panel_bytes)
    if b_count > 1 and b_count > max_panels:
        out: dict[tuple, tuple] = {}
        for start in range(0, b_count, max_panels):
            stop = min(b_count, start + max_panels)
            out.update(_assignment_batch(workspace, matrices[start:stop], keys[start:stop]))
        return out

    batch = np.ascontiguousarray(np.stack(matrices), dtype=np.int64)
    first, second = pair_indices(k)
    n_pairs = len(first)
    em_mode = _emission_mode(workspace)
    workers = max(1, int(threads))

    if (not workspace.all_unit) and b_count >= 2 and k >= 2 and workspace.n_bins > 0 and workspace.samples > 0:
        distinct_row_slots, distinct_pair_slots, pair_i, pair_j, row_inverse, pair_inverse = _batch_distinct_slots(
            workspace, batch, first, second
        )
        n_d_rows = distinct_row_slots.shape[0]
        n_d_pairs = distinct_pair_slots.shape[0]
        # Use shared distinct-pair emissions + exact UB_D core pruning whenever distinct pairs compress well
        # and the tile emission buffer fits within 16 MiB at tile_w >= 4.
        tile_denom = max(1, 8 * workspace.n_bins * (2 * n_d_rows + n_d_pairs))
        max_tw = (16 << 20) // tile_denom
        if n_d_pairs * 4 <= 3 * b_count * n_pairs and max_tw >= 4:
            tile_w = min(32, max(4, (max_tw // 4) * 4))
            (
                c_first,
                c_second,
                group_core_rows,
                group_core_pairs,
                panel_group,
                panel_d_pairs,
                panel_d_row,
                panel_c_row_map,
                panel_c_st_map,
            ) = _build_shared_core_groups(row_inverse, pair_inverse, first, second, k)
            distinct_row_slots_t = np.ascontiguousarray(distinct_row_slots.T, dtype=np.int32)
            distinct_pair_slots_t = np.ascontiguousarray(distinct_pair_slots.T, dtype=np.int32)
            workspace.fit_schedule_counts["a_evaluations"] += b_count
            tables = workspace.patterns
            penalties = workspace.edge_penalties(k)
            u_entry = workspace.unknown_entry(k)
            tie = workspace.a_policy.quantum()
            (
                assignments,
                cost,
                unknown_slots,
                mask,
                unknown_float,
                panel_seg_ptr,
                panel_tie_ptr,
                all_seg_offsets,
                all_seg_bstart,
                all_seg_bstop,
                all_seg_a,
                all_seg_b,
                all_seg_cat,
                all_tie_offsets,
                all_tie_states,
                cert_hits,
                active_cnt,
            ) = assign_batch_shared_parallel(
                em_mode,
                workspace.log_probs,
                workspace.unknown_cost_by_sample,
                workspace.c0b,
                workspace.kw_cb,
                workspace.ww_bin_emissions,
                tables.diff1_table,
                tables.w_table,
                tables.kw_diff_table,
                distinct_row_slots_t,
                distinct_pair_slots_t,
                pair_i,
                pair_j,
                row_inverse,
                pair_inverse,
                workspace.bin_starts,
                workspace.bin_stops,
                workspace.bin_chunk_starts,
                workspace.bin_chunk_stops,
                first,
                second,
                c_first,
                c_second,
                penalties,
                u_entry,
                k,
                tie,
                workspace.uninformative,
                workspace.obs_bin_counts,
                group_core_rows,
                group_core_pairs,
                panel_group,
                panel_d_pairs,
                panel_d_row,
                panel_c_row_map,
                panel_c_st_map,
                tile_w,
                workers,
            )
            workspace.fit_schedule_counts["cert_hits"] += int(cert_hits)
            workspace.fit_schedule_counts["cert_total"] += int(active_cnt)
            out = {}
            for index, key in enumerate(keys):
                s0 = int(panel_seg_ptr[index])
                s1 = int(panel_seg_ptr[index + 1])
                to0 = s0 + index
                to1 = s1 + index + 1
                t0 = int(panel_tie_ptr[index])
                t1 = int(panel_tie_ptr[index + 1])
                bin_rle = _build_bin_assignments(
                    workspace,
                    k,
                    all_seg_offsets[index].copy(),
                    all_seg_bstart[s0:s1].copy(),
                    all_seg_bstop[s0:s1].copy(),
                    all_seg_a[s0:s1].copy(),
                    all_seg_b[s0:s1].copy(),
                    all_seg_cat[s0:s1].copy(),
                    all_tie_offsets[to0:to1].copy(),
                    all_tie_states[t0:t1].copy(),
                    unknown_float[index].copy(),
                )
                record = _assignment_record(
                    assignments[index].copy(),
                    cost[index].copy(),
                    unknown_slots[index].copy(),
                    mask[index],
                    bin_rle,
                )
                workspace.remember_assignment(key, record)
                out[key] = record
            return out
        all_row_slots = np.ascontiguousarray(distinct_row_slots[row_inverse].transpose(0, 2, 1), dtype=np.int32)
        all_pair_slots = np.ascontiguousarray(distinct_pair_slots[pair_inverse].transpose(0, 2, 1), dtype=np.int32)
    else:
        all_row_slots, all_pair_slots = _batch_chunk_slots(workspace, batch, first, second)

    if threads == 1:
        out = {}
        for index, key in enumerate(keys):
            workspace.fit_schedule_counts["a_evaluations"] += 1
            res = assign_from_slots(
                workspace,
                batch[index],
                all_row_slots[index],
                all_pair_slots[index],
                parallel=False,
                slots_transposed=True,
            )
            record = _assignment_record(*res)
            workspace.remember_assignment(key, record)
            out[key] = record
        return out

    workspace.fit_schedule_counts["a_evaluations"] += b_count
    tables = workspace.patterns
    d_tab = _EMPTY_TABLE if workspace.all_unit else tables.diff1_table
    w_tab = _EMPTY_TABLE if workspace.all_unit else tables.w_table
    k_tab = _EMPTY_TABLE if workspace.all_unit else tables.kw_diff_table
    penalties = workspace.edge_penalties(k)
    u_entry = workspace.unknown_entry(k)
    tie = workspace.a_policy.quantum()

    (
        assignments,
        cost,
        unknown_slots,
        mask,
        unknown_float,
        panel_seg_ptr,
        panel_tie_ptr,
        all_seg_offsets,
        all_seg_bstart,
        all_seg_bstop,
        all_seg_a,
        all_seg_b,
        all_seg_cat,
        all_tie_offsets,
        all_tie_states,
        cert_hits,
        active_cnt,
    ) = assign_batch_parallel(
        em_mode,
        workspace.log_probs,
        workspace.unknown_cost_by_sample,
        workspace.c0b,
        workspace.kw_cb,
        workspace.ww_bin_emissions,
        d_tab,
        w_tab,
        k_tab,
        all_row_slots,
        all_pair_slots,
        workspace.bin_starts,
        workspace.bin_stops,
        workspace.bin_chunk_starts,
        workspace.bin_chunk_stops,
        batch,
        first,
        second,
        penalties,
        u_entry,
        k,
        tie,
        workspace.uninformative,
        workspace.obs_bin_counts,
        workers,
    )
    workspace.fit_schedule_counts["cert_hits"] += int(cert_hits)
    workspace.fit_schedule_counts["cert_total"] += int(active_cnt)

    out = {}
    for index, key in enumerate(keys):
        s0 = int(panel_seg_ptr[index])
        s1 = int(panel_seg_ptr[index + 1])
        to0 = s0 + index
        to1 = s1 + index + 1
        t0 = int(panel_tie_ptr[index])
        t1 = int(panel_tie_ptr[index + 1])
        bin_rle = _build_bin_assignments(
            workspace,
            k,
            all_seg_offsets[index].copy(),
            all_seg_bstart[s0:s1].copy(),
            all_seg_bstop[s0:s1].copy(),
            all_seg_a[s0:s1].copy(),
            all_seg_b[s0:s1].copy(),
            all_seg_cat[s0:s1].copy(),
            all_tie_offsets[to0:to1].copy(),
            all_tie_states[t0:t1].copy(),
            unknown_float[index].copy(),
        )
        record = _assignment_record(
            assignments[index].copy(),
            cost[index].copy(),
            unknown_slots[index].copy(),
            mask[index],
            bin_rle,
        )
        workspace.remember_assignment(key, record)
        out[key] = record
    return out


def _transition_batch(workspace: FixedKWorkspace, matrices, keys, schedule_reverse=False):
    """Share each exact A(H); run RLE H sweeps serially or panel-parallel."""
    b_count = len(matrices)
    k = matrices[0].shape[0]
    found: dict[tuple, tuple] = {}
    missing = []
    missing_keys: set[tuple] = set()
    reused = 0
    for matrix, key in zip(matrices, keys, strict=False):
        if key in found:
            reused += 1
            continue
        cached = workspace.cached_assignment(key)
        if cached is not None:
            found[key] = cached
            reused += 1
        elif key not in missing_keys:
            missing.append((matrix, key))
            missing_keys.add(key)
    workspace.fit_schedule_counts["a_reuses_for_h"] += reused
    if len(missing) == 1:
        found[missing[0][1]] = _assignment_scalar(workspace, missing[0][0], missing[0][1])
    elif missing:
        found.update(_assignment_batch(workspace, [item[0] for item in missing], [item[1] for item in missing]))

    records = [found[key] for key in keys]
    threads = workspace.refresh_threads()

    if threads == 1 or b_count < threads:
        transitions_out: dict[tuple, tuple] = {}
        for matrix, key, record in zip(matrices, keys, records, strict=False):
            following = np.array(matrix, dtype=np.int64, order="C", copy=True)
            changes, tied, commuting = update_founders(
                workspace,
                following,
                record[0],
                None,
                bin_assignments=record[6],
                schedule_reverse=schedule_reverse,
                with_transition_certificate=True,
            )
            workspace.fit_schedule_counts["h_sweeps"] += 1
            workspace.fit_schedule_counts["tied_h_sweeps"] += int(tied)
            workspace.fit_schedule_counts["commuting_tied_h_sweeps"] += int(tied and commuting)
            workspace.fit_schedule_counts["stationary_tied_h_sweeps"] += int(tied and not commuting and changes == 0)
            transitions_out[key] = workspace.remember_transition(
                key, record, workspace.state_key(following), int(changes), schedule_reverse, bool(tied), bool(commuting)
            )
        return transitions_out

    # Pack RLE segments across panels and run panel-parallel RLE H sweeps.
    batch = np.ascontiguousarray(np.stack(matrices), dtype=np.int64)
    rles = [rec[6] for rec in records]
    all_seg_offsets = np.ascontiguousarray(np.stack([r.seg_offsets for r in rles]), dtype=np.int32)
    seg_lens = [len(r.seg_a) for r in rles]
    panel_seg_off = np.zeros(b_count + 1, dtype=np.int64)
    np.cumsum(seg_lens, out=panel_seg_off[1:])
    all_bstart = np.concatenate([r.seg_bstart for r in rles]).astype(np.int32, copy=False) if panel_seg_off[-1] else np.zeros(0, dtype=np.int32)
    all_bstop = np.concatenate([r.seg_bstop for r in rles]).astype(np.int32, copy=False) if panel_seg_off[-1] else np.zeros(0, dtype=np.int32)
    all_a = np.concatenate([r.seg_a for r in rles]).astype(np.int16, copy=False) if panel_seg_off[-1] else np.zeros(0, dtype=np.int16)
    all_b = np.concatenate([r.seg_b for r in rles]).astype(np.int16, copy=False) if panel_seg_off[-1] else np.zeros(0, dtype=np.int16)

    tie_off_lens = [len(r.tie_offsets) for r in rles]
    panel_tie_off_ptr = np.zeros(b_count + 1, dtype=np.int64)
    np.cumsum(tie_off_lens, out=panel_tie_off_ptr[1:])
    all_tie_offsets = np.concatenate([r.tie_offsets for r in rles]).astype(np.int64, copy=False)

    tie_st_lens = [len(r.tie_states) for r in rles]
    panel_tie_st_ptr = np.zeros(b_count + 1, dtype=np.int64)
    np.cumsum(tie_st_lens, out=panel_tie_st_ptr[1:])
    all_tie_states = (
        np.concatenate([r.tie_states for r in rles]).astype(np.int32, copy=False)
        if panel_tie_st_ptr[-1]
        else np.zeros(0, dtype=np.int32)
    )
    first, second = pair_indices(k)

    following, changes, usage_ties, commuting = _update_frontier_rle(
        batch,
        workspace.bin_starts,
        workspace.bin_stops,
        all_seg_offsets,
        panel_seg_off,
        all_bstart,
        all_bstop,
        all_a,
        all_b,
        panel_tie_off_ptr,
        all_tie_offsets,
        panel_tie_st_ptr,
        all_tie_states,
        first,
        second,
        workspace.uninformative,
        workspace.genotype_cost_by_sample,
        workspace.unknown_cost_by_sample,
        workspace.h_policy.quantum(),
        bool(schedule_reverse),
        workspace.h_term_bound,
    )
    workspace.fit_schedule_counts["h_sweeps"] += len(keys)
    workspace.fit_schedule_counts["tied_h_sweeps"] += int(np.count_nonzero(usage_ties))
    workspace.fit_schedule_counts["commuting_tied_h_sweeps"] += int(np.count_nonzero(usage_ties & commuting))
    workspace.fit_schedule_counts["stationary_tied_h_sweeps"] += int(
        np.count_nonzero(usage_ties & ~commuting & (changes == 0))
    )
    transitions_out = {}
    for index, key in enumerate(keys):
        transitions_out[key] = workspace.remember_transition(
            key,
            records[index],
            workspace.state_key(following[index]),
            int(changes[index]),
            schedule_reverse,
            bool(usage_ties[index]),
            bool(commuting[index]),
        )
    return transitions_out


# ---------------------------------------------------------------------------------------------
# The frontier engine.
# ---------------------------------------------------------------------------------------------
def _best_cycle_state(workspace, cycle_keys):
    """(key, assignment record) of the lowest-NLL state of a cycle of the coordinate map.

    Collects every cycle state within ``workspace.cycle_policy.quantum()`` of the cycle minimum and
    breaks ties canonically by row-major allele bytes, respecting ``workspace.cycle_policy.reverse``.
    """
    entries = []
    for key in cycle_keys:
        record = workspace.cached_assignment(key)
        if record is None:
            record = _assignment_scalar(workspace, workspace.state_from_key(key), key)
        entries.append((key, record))
    min_nll = min(record[3] for _, record in entries)
    quantum = workspace.cycle_policy.quantum()
    tied = [(key, record) for key, record in entries if record[3] <= min_nll + quantum]
    if len(tied) == 1:
        return tied[0]
    # Break NLL ties canonically by sorted row bytes, sorting rows descending under reverse=True so that
    # sort_desc(1 - P) == 1 - sort_asc(P) guarantees both row-permutation invariance and exact 0/1 swap
    # equivariance (A12-08a).
    rev = bool(workspace.cycle_policy.reverse)

    def key_fn(item):
        rows = [np.asarray(row, dtype=np.int8).tobytes() for row in workspace.state_from_key(item[0])]
        rows.sort(reverse=rev)
        return b"".join(rows)

    if rev:
        return max(tied, key=key_fn)
    return min(tied, key=key_fn)


def _frontier_fits(workspace, starts, max_iterations, with_initial, schedule_reverse=False, start_keys=None):
    """Fit distinct same-K starts together; returns final fits (and initial assignment-only fits
    when ``with_initial``) in start order, remembering both in the workspace."""
    count = len(starts)
    limit = max(0, int(max_iterations))
    finals = [None] * count
    usage_ties = [False] * count
    initials = [None] * count
    fit_keys = [None] * count
    initial_keys = [None] * count
    state_keys = [None] * count
    initial_state_keys = [None] * count
    previous_assignments = [None] * count
    completed = [0] * count
    paths = [None] * count
    first_visits = [None] * count
    cached_finals = [None] * count
    active = []
    for index, start in enumerate(starts):
        s_key = workspace.state_key(start) if start_keys is None else start_keys[index]
        initial_state_keys[index] = s_key
        fit_keys[index] = workspace.fit_key_from_state(s_key, max_iterations, schedule_reverse)
        cached_finals[index] = workspace.cached_fit(fit_keys[index])
        if cached_finals[index] is not None:
            usage_ties[index] = workspace.fit_encountered_usage_tie(fit_keys[index])
        if with_initial:
            initial_keys[index] = workspace.fit_key_from_state(s_key, 0)
            initials[index] = workspace.cached_fit(initial_keys[index])
        if cached_finals[index] is not None and (not with_initial or initials[index] is not None):
            finals[index] = cached_finals[index]
            continue
        state_keys[index] = s_key
        paths[index] = [s_key]
        first_visits[index] = {s_key: 0}
        active.append(index)

    def finish(index, result, fixed_point, packed_final=None):
        finals[index] = result
        workspace.remember_fit(
            fit_keys[index],
            result,
            fixed_point=fixed_point,
            schedule_reverse=schedule_reverse,
            usage_tie=usage_ties[index],
            packed=packed_final,
        )
        if with_initial:
            workspace.remember_fit(
                initial_keys[index], initials[index], fixed_point=False, packed=initial_state_keys[index]
            )

    assignment_only = limit == 0
    while active:
        only_assignments = assignment_only or completed[active[0]] >= limit
        step_assign: dict[tuple, tuple] = {}
        step_trans: dict[tuple, tuple] = {}
        missing_assign: dict[tuple, None] = {}
        missing_trans: dict[tuple, None] = {}
        for index in active:
            key = state_keys[index]
            if only_assignments or cached_finals[index] is not None:
                if key not in step_assign and key not in missing_assign:
                    hit = workspace.cached_assignment(key)
                    if hit is not None:
                        step_assign[key] = hit
                    else:
                        missing_assign[key] = None
            elif key not in step_trans and key not in missing_trans:
                hit = workspace.cached_transition(key, schedule_reverse)
                if hit is not None:
                    step_trans[key] = hit
                else:
                    missing_trans[key] = None
        for key in missing_trans:
            missing_assign.pop(key, None)
        if missing_assign:
            matrices = [workspace.state_from_key(key) for key in missing_assign]
            if len(matrices) == 1:
                only_key = next(iter(missing_assign))
                step_assign[only_key] = _assignment_scalar(workspace, matrices[0], only_key)
            else:
                step_assign.update(_assignment_batch(workspace, matrices, tuple(missing_assign)))
        if missing_trans:
            matrices = [workspace.state_from_key(key) for key in missing_trans]
            if len(matrices) == 1:
                only_key = next(iter(missing_trans))
                step_trans[only_key] = _transition_scalar(workspace, matrices[0], only_key, schedule_reverse)
            else:
                step_trans.update(_transition_batch(workspace, matrices, tuple(missing_trans), schedule_reverse))
        next_active = []
        for index in active:
            key = state_keys[index]
            if only_assignments or cached_finals[index] is not None:
                rec = step_assign.get(key)
                if rec is None:
                    rec = step_trans[key][0]
                record, next_key, changes, tied = rec, None, 0, False
            else:
                record, next_key, changes, tied = step_trans[key]
            if with_initial and initials[index] is None:
                initials[index] = _fit_result(starts[index].copy(), record, 0)
            if cached_finals[index] is not None:
                finals[index] = cached_finals[index]
                if with_initial:
                    workspace.remember_fit(
                        initial_keys[index], initials[index], fixed_point=False, packed=initial_state_keys[index]
                    )
                continue
            if completed[index] >= limit:
                finish(index, _fit_result(workspace.state_from_key(key), record, limit), False, packed_final=key)
                continue
            if changes != 0:
                usage_ties[index] |= tied
            completed[index] += 1
            if changes == 0:
                reported = completed[index]
                if not _same_rle_assignments(record, previous_assignments[index]) and completed[index] < limit:
                    reported += 1
                finish(index, _fit_result(workspace.state_from_key(key), record, reported), True, packed_final=key)
                continue
            previous_assignments[index] = (record[0], record[6])
            cycle_start = first_visits[index].get(next_key)
            if cycle_start is not None:
                endpoint_key, endpoint = _best_cycle_state(workspace, paths[index][int(cycle_start) :])
                finish(
                    index,
                    _fit_result(workspace.state_from_key(endpoint_key), endpoint, limit),
                    False,
                    packed_final=endpoint_key,
                )
                continue
            state_keys[index] = next_key
            first_visits[index][next_key] = completed[index]
            paths[index].append(next_key)
            next_active.append(index)
        active = next_active
    if with_initial:
        return list(zip(initials, finals, strict=False)), usage_ties
    return finals, usage_ties


def _scheduled_starts(workspace, starts, max_iterations, with_initial, quanta, schedule_reverse, start_keys=None):
    _check_quanta(workspace, quanta)
    starts = [np.ascontiguousarray(start, dtype=np.int64) for start in starts]
    if not starts:
        return [], []
    unique, distinct, distinct_keys, replay = {}, [], [], []
    for idx, start in enumerate(starts):
        key = workspace.state_key(start) if start_keys is None else start_keys[idx]
        index = unique.get(key)
        if index is None:
            index = unique[key] = len(distinct)
            distinct.append(start)
            distinct_keys.append(key)
        replay.append(index)
    records, tied = _frontier_fits(
        workspace, distinct, max_iterations, with_initial, schedule_reverse, start_keys=distinct_keys
    )
    return [records[index] for index in replay], [tied[index] for index in replay]


@overload
def fit_starts(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_initial: Literal[False] = False,
    quanta: BlockQuanta | None = None,
    schedule_reverse: bool = False,
) -> list[FitResult]: ...


@overload
def fit_starts(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_initial: Literal[True],
    quanta: BlockQuanta | None = None,
    schedule_reverse: bool = False,
) -> list[tuple[FitResult, FitResult]]: ...


@overload
def fit_starts(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_initial: bool,
    quanta: BlockQuanta | None = None,
    schedule_reverse: bool = False,
) -> list[FitResult] | list[tuple[FitResult, FitResult]]: ...


def fit_starts(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_initial: bool = False,
    quanta: BlockQuanta | None = None,
    schedule_reverse: bool = False,
) -> list[FitResult] | list[tuple[FitResult, FitResult]]:
    """Explicit single-schedule fit primitive; max_iterations=0 computes exact A(H) without an H step."""
    reverse = bool(schedule_reverse)
    return _scheduled_starts(workspace, starts, max_iterations, with_initial, quanta, reverse)[0]


@overload
def fit_families(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_initial: Literal[False] = False,
    quanta: BlockQuanta | None = None,
) -> list[tuple[FitResult, ...]]: ...


@overload
def fit_families(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_initial: Literal[True],
    quanta: BlockQuanta | None = None,
) -> list[tuple[FitResult, tuple[FitResult, ...]]]: ...


@overload
def fit_families(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_initial: bool,
    quanta: BlockQuanta | None = None,
) -> list[tuple[FitResult, ...]] | list[tuple[FitResult, tuple[FitResult, ...]]]: ...


def fit_families(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_initial: bool = False,
    quanta: BlockQuanta | None = None,
) -> list[tuple[FitResult, ...]] | list[tuple[FitResult, tuple[FitResult, ...]]]:
    """Complete endpoints of both consistent usage-tie schedules, per canonical start."""
    starts = [np.ascontiguousarray(start, dtype=np.int64) for start in starts]
    if max_iterations > 0:
        starts = [np.ascontiguousarray(start[lexicographic_row_order(start)]) for start in starts]
    start_keys = [workspace.state_key(start) for start in starts]
    primary, tied = _scheduled_starts(
        workspace, starts, max_iterations, with_initial, quanta, False, start_keys=start_keys
    )
    branch = [index for index, value in enumerate(tied) if value]
    workspace.fit_schedule_counts["family_starts"] += len(starts)
    workspace.fit_schedule_counts["branched_starts"] += len(branch)
    alternate = {}
    if branch:
        records, _ = _scheduled_starts(
            workspace,
            [starts[index] for index in branch],
            max_iterations,
            False,
            quanta,
            True,
            start_keys=[start_keys[index] for index in branch],
        )
        alternate = dict(zip(branch, records, strict=False))
    result: list[Any] = []
    for index, record in enumerate(primary):
        initial, final = record if with_initial else (None, record)
        if index not in alternate and max_iterations > 0:
            final_key = workspace.state_key(final[0])
            if workspace.certifies_fixed_point_key(final_key, schedule_reverse=False):
                workspace.certify_fixed_point(final[0], schedule_reverse=True, packed=final_key)
        endpoints = [final]
        if index in alternate:
            endpoints.append(alternate[index])
        unique: dict[bytes, FitResult] = {}
        for endpoint in endpoints:
            unique.setdefault(panel_key(endpoint[0]), endpoint)
        family = tuple(unique[key] for key in sorted(unique))
        count = str(len(family))
        workspace.endpoint_family_counts[count] = workspace.endpoint_family_counts.get(count, 0) + 1
        result.append((initial, family) if with_initial else family)
    return result


@overload
def fit_panels(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_families: Literal[False] = False,
    quanta: BlockQuanta | None = None,
    omissions: list[dict[str, Any]] | None = None,
) -> tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...]]: ...


@overload
def fit_panels(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_families: Literal[True],
    quanta: BlockQuanta | None = None,
    omissions: list[dict[str, Any]] | None = None,
) -> tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...], tuple[tuple[bytes, ...], ...]]: ...


@overload
def fit_panels(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_families: bool,
    quanta: BlockQuanta | None = None,
    omissions: list[dict[str, Any]] | None = None,
) -> (
    tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...]]
    | tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...], tuple[tuple[bytes, ...], ...]]
): ...


def fit_panels(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    quanta: BlockQuanta | None = None,
    with_families: bool = False,
    omissions: list[dict[str, Any]] | None = None,
) -> (
    tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...]]
    | tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...], tuple[tuple[bytes, ...], ...]]
):
    """Synchronized and refitted solutions, retaining both schedule endpoints per start."""
    _check_quanta(workspace, quanta)
    quanta = workspace.quanta
    pending: list[tuple[np.ndarray, tuple]] = []
    roots, seen, certified_before = [], set(), {}
    node_k: dict[tuple, int] = {}
    for start in starts:
        rows = np.ascontiguousarray(unique_rows(np.asarray(start)), dtype=np.int64)
        key = workspace.state_key(rows)
        if key in seen:
            continue
        seen.add(key)
        roots.append(key)
        node_k[key] = int(rows.shape[0])
        pending.append((rows, key))
        certified_before[key] = workspace.certifies_fixed_point_key(key)
    max_k = max((int(rows.shape[0]) for rows, _ in pending), default=0)
    max_collapse_depth = max(int(FIT_PANELS_MIN_COLLAPSE_DEPTH), max_k.bit_length())
    collapse_budget = max(int(FIT_PANELS_COLLAPSE_BASE), int(FIT_PANELS_COLLAPSE_FACTOR) * len(roots))
    collapsed_used = 0
    depth = 0
    synchronized, refitted = [], []
    initial_keys: dict[tuple, bytes] = {}
    endpoints: dict[tuple, set[bytes]] = {}
    collapsed: dict[tuple, set[tuple]] = {}
    capture_initial = True
    while pending:
        grouped: dict[int, list[tuple[np.ndarray, tuple]]] = {}
        for item in pending:
            grouped.setdefault(len(item[0]), []).append(item)
        next_candidates: dict[tuple, tuple[np.ndarray, float]] = {}
        pending_edges: list[tuple[tuple, tuple]] = []
        for k in sorted(grouped):
            items = grouped[k]
            group = [item[0] for item in items]
            records: Sequence[tuple[FitResult | None, tuple[FitResult, ...]]]
            if capture_initial:
                records = fit_families(workspace, group, max_iterations, with_initial=True)
            else:
                records = [(None, family) for family in fit_families(workspace, group, max_iterations)]
            # Per-k-group canonical_solution memo: `records` keeps every `fit[1]` alive for the
            # whole loop and `workspace.fixed_point_keys` membership is constant within the loop.
            canon_cache: dict[tuple[int, int, bool], FixedKSolution] = {}
            for (_, source_key), (initial, family) in zip(items, records, strict=False):
                endpoints.setdefault(source_key, set())
                collapsed.setdefault(source_key, set())
                if initial is not None:
                    is_cert = bool(certified_before[source_key])
                    c_key = (id(initial[1]), int(initial[4]), is_cert)
                    solution = canon_cache.get(c_key)
                    if solution is None:
                        solution = canonical_solution(initial, workspace if is_cert else None, quanta)
                        canon_cache[c_key] = solution
                    synchronized.append(solution)
                    initial_keys[source_key] = solution.key
                for final in family:
                    c_key = (id(final[1]), int(final[4]), True)
                    solution = canon_cache.get(c_key)
                    if solution is None:
                        solution = canonical_solution(final, workspace, quanta)
                        canon_cache[c_key] = solution
                    rows = np.ascontiguousarray(unique_rows(solution.haplotypes), dtype=np.int64)
                    if len(rows) == solution.k:
                        refitted.append(solution)
                        endpoints[source_key].add(solution.key)
                        continue
                    key = workspace.state_key(rows)
                    if key in seen:
                        collapsed[source_key].add(key)
                    else:
                        pending_edges.append((source_key, key))
                        prev = next_candidates.get(key)
                        if prev is None or solution.nll < prev[1]:
                            next_candidates[key] = (rows, float(solution.nll))
        capture_initial = False
        remaining = collapse_budget - collapsed_used
        if not next_candidates:
            pending = []
            break
        if depth >= max_collapse_depth or remaining <= 0:
            if omissions is not None:
                cause = "fit_panels_collapse_depth" if depth >= max_collapse_depth else "fit_panels_collapse_budget"
                omissions.append(
                    dict(
                        kind="backstop",
                        cause=cause,
                        count=len(next_candidates),
                        scope=f"fit_panels recursive collapse depth={depth}",
                        count_kind="exact",
                    )
                )
            pending = []
            break
        candidates = [(rows, key, nll) for key, (rows, nll) in sorted(next_candidates.items())]
        if len(candidates) <= remaining:
            admitted = candidates
        else:
            cls_res = tie_classes(
                [item[2] for item in candidates],
                fixed_policy("discovery.panel.order", quanta.nll, reverse=workspace.reverse).quantum(),
                content=[panel_key(item[0]) for item in candidates],
                reverse=workspace.reverse,
            )
            ordered = [candidates[int(idx)] for idx in cls_res.order]
            cls_ids = [int(cls_res.classes[int(idx)]) for idx in cls_res.order]
            admitted = []
            pos = 0
            while pos < len(ordered) and len(admitted) < remaining:
                stop = pos + 1
                while stop < len(ordered) and cls_ids[stop] == cls_ids[pos]:
                    stop += 1
                block = ordered[pos:stop]
                if len(admitted) + len(block) <= remaining:
                    admitted.extend(block)
                else:
                    kept, dropped = symmetric_orbit_cap(
                        block,
                        lambda item: item[0],
                        remaining - len(admitted),
                        reverse=workspace.reverse,
                        allow_overflow_orbit=not admitted,
                    )
                    admitted.extend(kept)
                    if omissions is not None and dropped > 0:
                        omissions.append(
                            dict(
                                kind="tie_class_at_budget",
                                cause="fit_panels_collapse_tie_class_at_budget",
                                count=int(dropped),
                                scope=f"fit_panels recursive collapse depth={depth}",
                                count_kind="exact",
                            )
                        )
                    pos = stop
                    break
                pos = stop
            if omissions is not None and pos < len(ordered):
                omissions.append(
                    dict(
                        kind="ranked_truncation",
                        cause="fit_panels_collapse_ranked_truncation",
                        count=len(ordered) - pos,
                        scope=f"fit_panels recursive collapse depth={depth}",
                        count_kind="exact",
                    )
                )
        admitted_keys = set()
        pending = []
        for rows, key, _ in admitted:
            admitted_keys.add(key)
            node_k[key] = int(rows.shape[0])
            pending.append((rows, key))
        seen.update(admitted_keys)
        for source_key, key in pending_edges:
            if key in admitted_keys:
                collapsed[source_key].add(key)
        collapsed_used += len(pending)
        depth += 1
    synchronized_unique = deduplicate(synchronized, quanta=quanta, reverse=workspace.reverse)
    refitted_unique = deduplicate(refitted, quanta=quanta, reverse=workspace.reverse)
    if not with_families:
        return synchronized_unique, refitted_unique
    all_keys: set[bytes] = set(initial_keys.values())
    for ep_set in endpoints.values():
        all_keys.update(ep_set)
    sorted_keys = sorted(all_keys)
    key_rank = {key: i for i, key in enumerate(sorted_keys)}
    # Every collapse strictly decreases founder count k, so iterating in ascending node_k memoizes
    # reachable endpoint rank tuples bottom-up without re-sorting byte keys per root.
    all_nodes = sorted(set(roots) | set(endpoints) | set(collapsed), key=node_k.__getitem__)
    reach_ranks: dict[tuple, tuple[int, ...]] = {}
    for node in all_nodes:
        rank_set = {key_rank[ep] for ep in endpoints.get(node, ())}
        for child in collapsed.get(node, ()):
            rank_set.update(reach_ranks[child])
        reach_ranks[node] = tuple(sorted(rank_set))
    tuple_cache: dict[tuple[int, ...], tuple[bytes, ...]] = {}
    families = []
    for root in roots:
        ranks = reach_ranks.get(root, ())
        init_rank = key_rank[initial_keys[root]]
        ins = bisect_left(ranks, init_rank)
        if ins == len(ranks) or ranks[ins] != init_rank:
            ranks = ranks[:ins] + (init_rank,) + ranks[ins:]
        fam = tuple_cache.get(ranks)
        if fam is None:
            fam = tuple_cache[ranks] = tuple(sorted_keys[r] for r in ranks)
        families.append(fam)
    return synchronized_unique, refitted_unique, tuple(families)


def _check_quanta(workspace, quanta):
    if quanta is not None and quanta != workspace.quanta:
        raise InvariantError("a fixed-K fit uses its workspace's tie quanta; pass None or workspace.quanta")


def prepare_workspace(
    likelihoods: np.ndarray,
    observed: np.ndarray,
    model: FixedKModelParameters,
    quanta: BlockQuanta | None = None,
    *,
    bin_reset: float,
    intervals: np.ndarray | None = None,
    cohort: np.ndarray | None = None,
    reverse: bool = False,
    threads: ThreadSource = 1,
    unknown_copy_mass: float | None = None,
) -> FixedKWorkspace:
    """A block's Option 4B + H4 fixed-K workspace with uniform winning-category tie evidence."""
    if unknown_copy_mass is None:
        unknown_copy_mass = start_copy_mass(likelihoods.shape[0])
    return FixedKWorkspace(
        likelihoods,
        observed,
        model,
        quanta,
        bin_reset=bin_reset,
        intervals=intervals,
        cohort=cohort,
        reverse=reverse,
        threads=threads,
        unknown_copy_mass=unknown_copy_mass,
    )


__all__ = ["prepare_workspace", "fit_panels", "fit_families", "fit_starts"]
