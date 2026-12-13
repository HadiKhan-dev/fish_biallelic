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

import math
from collections.abc import Iterable, Sequence
from typing import Any, Literal, overload

import numba
import numpy as np
from numba import prange

from ....core.concurrency import ThreadSource
from ....core.errors import InvariantError
from ....core.kernels import kernel
from ....core.ties import BlockQuanta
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
    unique_rows,
)
from ..parameters import FixedKModelParameters
from .assign import (
    _EMPTY_SLOTS,
    _EMPTY_TABLE,
    _assign_sample_rle,
    _build_bin_assignments,
    _emission_mode,
    _fill_emissions_sample,
    _viterbi_12_fb_inplace,
    assign,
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


def _batch_chunk_slots(workspace: FixedKWorkspace, batch: np.ndarray, first: np.ndarray, second: np.ndarray):
    """Populate Option 4B chunk tables once for a batch of panels and return (b, n_chunks, state) slots."""
    b_count, k, length = batch.shape
    if workspace.all_unit:
        empty = np.zeros((b_count, 1, 1), dtype=np.int32)
        return empty, empty
    packed = np.packbits(batch, axis=2, bitorder="little")
    row_first, row_inverse = _distinct_byte_rows(packed.reshape(b_count * k, -1))
    row_inverse = row_inverse.reshape(b_count, k)
    distinct_rows = np.ascontiguousarray(batch.reshape(b_count * k, length)[row_first], dtype=np.int64)
    empty_idx = np.zeros(0, dtype=np.int64)
    row_pat_distinct, _ = chunk_patterns(
        distinct_rows, empty_idx, empty_idx, workspace.chunk_starts, workspace.chunk_stops
    )
    tables = workspace.patterns
    distinct_row_slots = tables.slots(row_pat_distinct)
    all_row_slots = np.ascontiguousarray(distinct_row_slots[row_inverse].transpose(0, 2, 1), dtype=np.int32)

    n_rows = len(row_first)
    pair_keys = row_inverse[:, first] * n_rows + row_inverse[:, second]
    unique_pairs, pair_inverse = np.unique(pair_keys, return_inverse=True)
    pair_i = unique_pairs // n_rows
    pair_j = unique_pairs % n_rows
    distinct_pair_pat = np.ascontiguousarray(row_pat_distinct[pair_i] & row_pat_distinct[pair_j], dtype=np.uint8)
    distinct_pair_slots = tables.slots(distinct_pair_pat)
    all_pair_slots = np.ascontiguousarray(
        distinct_pair_slots[pair_inverse].reshape(b_count, len(first), workspace.n_chunks).transpose(0, 2, 1),
        dtype=np.int32,
    )
    return all_row_slots, all_pair_slots


@kernel(
    overloads=tuple(
        (
            numba.int64,
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.int32, 3, "C", readonly=False),
            numba.types.Array(numba.int32, 3, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 3, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.float64, 1, "C", readonly=True),
            numba.float64,
            numba.int64,
            numba.float64,
            numba.types.Array(numba.boolean, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 2, "C", readonly=True),
            numba.int64,
        )
        for tab_ro in (False,)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _assign_frontier_parallel(
    em_mode,
    log_probs,
    unknown_cost_by_sample,
    c0b,
    kw_cb,
    ww_b,
    d_tab,
    w_tab,
    k_tab,
    all_row_slots,
    all_pair_slots,
    bin_starts,
    bin_stops,
    bin_cstart,
    bin_cstop,
    batch,
    first,
    second,
    penalties,
    unknown_entry,
    k,
    tie,
    uninformative,
    obs_bin_counts,
    workers,
):
    """Panel-parallel Option 4B + H4 A-step with preallocated per-worker scratch slabs."""
    b_count = batch.shape[0]
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    b_alloc = max(1, n_bins)
    k_alloc = max(1, k)

    min_pen = np.inf
    for e in range(len(penalties)):
        if penalties[e] < min_pen:
            min_pen = penalties[e]

    assignments = np.empty((b_count, n, 2), dtype=np.int64)
    per_sample_cost = np.zeros((b_count, n), dtype=np.float64)
    unknown_slots = np.empty((b_count, n), dtype=np.int64)
    unknown_float = np.zeros((b_count, n), dtype=np.float64)
    summary_mask = np.zeros((b_count, n, n_states), dtype=np.uint8)

    p_bstart = np.empty((b_count, n, b_alloc), dtype=np.int32)
    p_bstop = np.empty((b_count, n, b_alloc), dtype=np.int32)
    p_a = np.empty((b_count, n, b_alloc), dtype=np.int16)
    p_b = np.empty((b_count, n, b_alloc), dtype=np.int16)
    p_cat = np.empty((b_count, n, b_alloc), dtype=np.int8)
    p_n_ties = np.empty((b_count, n, b_alloc), dtype=np.int32)
    p_n_segs = np.empty((b_count, n), dtype=np.int32)
    p_multi_tied = np.zeros((b_count, n), dtype=np.bool_)
    p_thr = np.zeros((b_count, n), dtype=np.float64)
    cert_hits = 0
    active_cnt = 0

    if b_count > 0:
        n_workers = workers if workers > 1 else 1
        if n_workers > b_count:
            n_workers = b_count

        w_f_d1 = np.empty((n_workers, k_alloc), dtype=np.float64)
        w_h_col = np.empty((n_workers, k_alloc), dtype=np.int64)
        w_em = np.empty((n_workers, b_alloc, n_states), dtype=np.float64)
        w_const_tot = np.empty((n_workers, n_states), dtype=np.float64)
        w_state_cost = np.empty((n_workers, n_states), dtype=np.float64)
        w_bin_cost = np.empty((n_workers, n_states), dtype=np.float64)
        w_alpha = np.empty((n_workers, b_alloc, n_states), dtype=np.float64)
        w_beta = np.empty((n_workers, b_alloc, n_states), dtype=np.float64)
        w_best_wk = np.empty((n_workers, k_alloc), dtype=np.float64)
        w_best_ku = np.empty((n_workers, k_alloc), dtype=np.float64)
        w_g_buf = np.empty((n_workers, n_states), dtype=np.float64)
        w_g_wk = np.empty((n_workers, k_alloc), dtype=np.float64)
        w_g_ku = np.empty((n_workers, k_alloc), dtype=np.float64)
        w_cur_ties = np.empty((n_workers, n_states), dtype=np.int32)
        w_prev_ties = np.empty((n_workers, n_states), dtype=np.int32)

        for w in prange(n_workers):
            f_d1 = w_f_d1[w]
            h_col = w_h_col[w]
            em = w_em[w]
            const_tot = w_const_tot[w]
            state_cost = w_state_cost[w]
            bin_cost = w_bin_cost[w]
            alpha = w_alpha[w]
            beta = w_beta[w]
            best_wk = w_best_wk[w]
            best_ku = w_best_ku[w]
            g_buf = w_g_buf[w]
            g_wk = w_g_wk[w]
            g_ku = w_g_ku[w]
            cur_ties = w_cur_ties[w]
            prev_ties = w_prev_ties[w]
            worker_hits = 0
            worker_act = 0
            for panel in range(w, b_count, n_workers):
                for s in range(n):
                    n_segs, ch, act, multi_tied, thr = _assign_sample_rle(
                        s,
                        em_mode,
                        log_probs,
                        unknown_cost_by_sample,
                        c0b,
                        kw_cb,
                        ww_b,
                        d_tab,
                        w_tab,
                        k_tab,
                        all_row_slots[panel],
                        all_pair_slots[panel],
                        bin_starts,
                        bin_stops,
                        bin_cstart,
                        bin_cstop,
                        batch[panel],
                        first,
                        second,
                        penalties,
                        min_pen,
                        unknown_entry,
                        k,
                        tie,
                        uninformative,
                        obs_bin_counts,
                        f_d1,
                        h_col,
                        em,
                        const_tot,
                        state_cost,
                        bin_cost,
                        alpha,
                        beta,
                        best_wk,
                        best_ku,
                        g_buf,
                        g_wk,
                        g_ku,
                        cur_ties,
                        prev_ties,
                        assignments[panel],
                        per_sample_cost[panel],
                        unknown_slots[panel],
                        unknown_float[panel],
                        summary_mask[panel],
                        p_bstart[panel, s],
                        p_bstop[panel, s],
                        p_a[panel, s],
                        p_b[panel, s],
                        p_cat[panel, s],
                        p_n_ties[panel, s],
                    )
                    p_n_segs[panel, s] = n_segs
                    p_multi_tied[panel, s] = multi_tied
                    p_thr[panel, s] = thr
                    worker_hits += ch
                    worker_act += act
            cert_hits += worker_hits
            active_cnt += worker_act

    return (
        assignments,
        per_sample_cost,
        unknown_slots,
        summary_mask,
        unknown_float,
        p_bstart,
        p_bstop,
        p_a,
        p_b,
        p_cat,
        p_n_ties,
        p_n_segs,
        p_multi_tied,
        p_thr,
        cert_hits,
        active_cnt,
    )


@kernel(
    overloads=tuple(
        (
            numba.int64,
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.float64, 2, "C", readonly=tab_ro),
            numba.types.Array(numba.int32, 3, "C", readonly=False),
            numba.types.Array(numba.int32, 3, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 3, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.float64, 1, "C", readonly=True),
            numba.float64,
            numba.int64,
            numba.types.Array(numba.uint8, 3, "C", readonly=False),
            numba.types.Array(numba.int32, 3, "C", readonly=False),
            numba.types.Array(numba.int32, 3, "C", readonly=False),
            numba.types.Array(numba.int16, 3, "C", readonly=False),
            numba.types.Array(numba.int16, 3, "C", readonly=False),
            numba.types.Array(numba.int8, 3, "C", readonly=False),
            numba.types.Array(numba.int32, 3, "C", readonly=False),
            numba.types.Array(numba.int32, 2, "C", readonly=False),
            numba.types.Array(numba.boolean, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.int64,
        )
        for tab_ro in (False,)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _compact_frontier_rle(
    em_mode,
    log_probs,
    unknown_cost_by_sample,
    c0b,
    kw_cb,
    ww_b,
    d_tab,
    w_tab,
    k_tab,
    all_row_slots,
    all_pair_slots,
    bin_starts,
    bin_stops,
    bin_cstart,
    bin_cstop,
    batch,
    first,
    second,
    penalties,
    unknown_entry,
    k,
    summary_mask,
    p_bstart,
    p_bstop,
    p_a,
    p_b,
    p_cat,
    p_n_ties,
    p_n_segs,
    p_multi_tied,
    p_thr,
    workers,
):
    """Panel-parallel RLE compaction for an entire frontier batch in one parallel launch."""
    b_count = batch.shape[0]
    n = c0b.shape[0]
    n_bins = c0b.shape[1]
    n_pairs = len(first)
    n_states = n_pairs + k + 1

    panel_seg_ptr = np.zeros(b_count + 1, dtype=np.int64)
    panel_tie_ptr = np.zeros(b_count + 1, dtype=np.int64)
    all_seg_offsets = np.zeros((b_count, n + 1), dtype=np.int32)
    all_tie_base = np.zeros((b_count, n + 1), dtype=np.int32)
    panel_has_multi = np.zeros(b_count, dtype=np.bool_)
    multi_panels = np.empty(b_count, dtype=np.int64)
    n_multi_panels = 0

    for panel in range(b_count):
        seg_tot = 0
        tie_tot = 0
        has_m = False
        for s in range(n):
            ns = int(p_n_segs[panel, s])
            seg_tot += ns
            all_seg_offsets[panel, s + 1] = np.int32(seg_tot)
            for idx in range(ns):
                nt = int(p_n_ties[panel, s, idx])
                if nt > 1:
                    tie_tot += nt
            all_tie_base[panel, s + 1] = np.int32(tie_tot)
            if p_multi_tied[panel, s]:
                has_m = True
        panel_seg_ptr[panel + 1] = panel_seg_ptr[panel] + seg_tot
        panel_tie_ptr[panel + 1] = panel_tie_ptr[panel] + tie_tot
        if has_m:
            panel_has_multi[panel] = True
            multi_panels[n_multi_panels] = panel
            n_multi_panels += 1

    total_segs = int(panel_seg_ptr[b_count])
    total_ties = int(panel_tie_ptr[b_count])
    all_seg_bstart = np.empty(total_segs, dtype=np.int32)
    all_seg_bstop = np.empty(total_segs, dtype=np.int32)
    all_seg_a = np.empty(total_segs, dtype=np.int16)
    all_seg_b = np.empty(total_segs, dtype=np.int16)
    all_seg_cat = np.empty(total_segs, dtype=np.int8)
    all_tie_offsets = np.zeros(total_segs + b_count, dtype=np.int32)
    all_tie_states = np.empty(total_ties, dtype=np.int32)

    if b_count > 0:
        n_copy_workers = workers if workers > 1 else 1
        if n_copy_workers > b_count:
            n_copy_workers = b_count
        for w in prange(n_copy_workers):
            for panel in range(w, b_count, n_copy_workers):
                if panel_has_multi[panel]:
                    continue
                seg_base = int(panel_seg_ptr[panel])
                toff_base = seg_base + panel
                tie_base_p = int(panel_tie_ptr[panel])
                all_tie_offsets[toff_base] = 0
                for s in range(n):
                    ns = int(p_n_segs[panel, s])
                    seg_local = int(all_seg_offsets[panel, s])
                    tie_local = int(all_tie_base[panel, s])
                    for idx in range(ns):
                        g_seg = seg_base + seg_local
                        all_seg_bstart[g_seg] = p_bstart[panel, s, idx]
                        all_seg_bstop[g_seg] = p_bstop[panel, s, idx]
                        all_seg_a[g_seg] = p_a[panel, s, idx]
                        all_seg_b[g_seg] = p_b[panel, s, idx]
                        all_seg_cat[g_seg] = p_cat[panel, s, idx]
                        if p_n_ties[panel, s, idx] > 1:
                            for st in range(n_states):
                                if summary_mask[panel, s, st] != 0:
                                    all_tie_states[tie_base_p + tie_local] = st
                                    tie_local += 1
                        all_tie_offsets[toff_base + seg_local + 1] = np.int32(tie_local)
                        seg_local += 1

    if n_multi_panels > 0:
        b_alloc = max(1, n_bins)
        k_alloc = max(1, k)
        refill_workers = workers if workers > 1 else 1
        if refill_workers > n_multi_panels:
            refill_workers = n_multi_panels
        w_f_d1 = np.empty((refill_workers, k_alloc), dtype=np.float64)
        w_h_col = np.empty((refill_workers, k_alloc), dtype=np.int64)
        w_em = np.empty((refill_workers, b_alloc, n_states), dtype=np.float64)
        w_alpha = np.empty((refill_workers, b_alloc, n_states), dtype=np.float64)
        w_beta = np.empty((refill_workers, b_alloc, n_states), dtype=np.float64)
        w_best_wk = np.empty((refill_workers, k_alloc), dtype=np.float64)
        w_best_ku = np.empty((refill_workers, k_alloc), dtype=np.float64)
        w_g_buf = np.empty((refill_workers, n_states), dtype=np.float64)
        w_g_wk = np.empty((refill_workers, k_alloc), dtype=np.float64)
        w_g_ku = np.empty((refill_workers, k_alloc), dtype=np.float64)

        for rw in prange(refill_workers):
            f_d1 = w_f_d1[rw]
            h_col = w_h_col[rw]
            em = w_em[rw]
            alpha = w_alpha[rw]
            beta = w_beta[rw]
            best_wk = w_best_wk[rw]
            best_ku = w_best_ku[rw]
            g_buf = w_g_buf[rw]
            g_wk = w_g_wk[rw]
            g_ku = w_g_ku[rw]
            for mi in range(rw, n_multi_panels, refill_workers):
                panel = multi_panels[mi]
                seg_base = int(panel_seg_ptr[panel])
                toff_base = seg_base + panel
                tie_base_p = int(panel_tie_ptr[panel])
                all_tie_offsets[toff_base] = 0
                for s in range(n):
                    ns = int(p_n_segs[panel, s])
                    seg_local = int(all_seg_offsets[panel, s])
                    tie_local = int(all_tie_base[panel, s])
                    if p_multi_tied[panel, s]:
                        _fill_emissions_sample(
                            s,
                            em_mode,
                            log_probs,
                            unknown_cost_by_sample,
                            c0b,
                            kw_cb,
                            ww_b,
                            d_tab,
                            w_tab,
                            k_tab,
                            all_row_slots[panel],
                            all_pair_slots[panel],
                            bin_starts,
                            bin_stops,
                            bin_cstart,
                            bin_cstop,
                            batch[panel],
                            first,
                            second,
                            k,
                            f_d1,
                            h_col,
                            em,
                        )
                        _viterbi_12_fb_inplace(
                            em, first, second, penalties, unknown_entry, k, alpha, beta, best_wk, best_ku, g_buf, g_wk, g_ku
                        )
                        thr = p_thr[panel, s]
                        for idx in range(ns):
                            g_seg = seg_base + seg_local
                            all_seg_bstart[g_seg] = p_bstart[panel, s, idx]
                            all_seg_bstop[g_seg] = p_bstop[panel, s, idx]
                            all_seg_a[g_seg] = p_a[panel, s, idx]
                            all_seg_b[g_seg] = p_b[panel, s, idx]
                            all_seg_cat[g_seg] = p_cat[panel, s, idx]
                            if p_n_ties[panel, s, idx] > 1:
                                b_rep = p_bstart[panel, s, idx]
                                a_rep = alpha[b_rep]
                                b_rep_row = beta[b_rep]
                                cat_rep = int(p_cat[panel, s, idx])
                                lo = 0 if cat_rep == 0 else (n_pairs if cat_rep == 1 else n_pairs + k)
                                hi = n_pairs if cat_rep == 0 else (n_pairs + k if cat_rep == 1 else n_states)
                                for st in range(lo, hi):
                                    if -(a_rep[st] + b_rep_row[st]) <= thr:
                                        all_tie_states[tie_base_p + tie_local] = st
                                        tie_local += 1
                            all_tie_offsets[toff_base + seg_local + 1] = np.int32(tie_local)
                            seg_local += 1
                    else:
                        for idx in range(ns):
                            g_seg = seg_base + seg_local
                            all_seg_bstart[g_seg] = p_bstart[panel, s, idx]
                            all_seg_bstop[g_seg] = p_bstop[panel, s, idx]
                            all_seg_a[g_seg] = p_a[panel, s, idx]
                            all_seg_b[g_seg] = p_b[panel, s, idx]
                            all_seg_cat[g_seg] = p_cat[panel, s, idx]
                            if p_n_ties[panel, s, idx] > 1:
                                for st in range(n_states):
                                    if summary_mask[panel, s, st] != 0:
                                        all_tie_states[tie_base_p + tie_local] = st
                                        tie_local += 1
                            all_tie_offsets[toff_base + seg_local + 1] = np.int32(tie_local)
                            seg_local += 1

    return (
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
    )


@kernel(
    overloads=(
        (
            numba.types.Array(numba.int64, 3, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int32, 1, "C", readonly=False),
            numba.types.Array(numba.int32, 1, "C", readonly=False),
            numba.types.Array(numba.int16, 1, "C", readonly=False),
            numba.types.Array(numba.int16, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int32, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int32, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.boolean, 1, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.float64,
            numba.boolean,
            numba.float64,
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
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
    per_panel_bytes = max(1, workspace.samples * (max(1, workspace.n_bins) * 20 + n_states))
    frontier_budget = max(_FRONTIER_BUFFER_BYTES, _FRONTIER_BUFFER_BYTES_PER_THREAD * threads)
    max_panels = max(1, frontier_budget // per_panel_bytes)
    if b_count > 1 and b_count > max_panels:
        for start in range(0, b_count, max_panels):
            stop = min(b_count, start + max_panels)
            _assignment_batch(workspace, matrices[start:stop], keys[start:stop])
        return

    batch = np.ascontiguousarray(np.stack(matrices), dtype=np.int64)
    first, second = pair_indices(k)
    all_row_slots, all_pair_slots = _batch_chunk_slots(workspace, batch, first, second)

    if threads == 1 or b_count < min(threads, max(1, workspace.samples)):
        use_parallel = threads > 1
        for index, key in enumerate(keys):
            workspace.fit_schedule_counts["a_evaluations"] += 1
            res = assign_from_slots(
                workspace,
                batch[index],
                all_row_slots[index],
                all_pair_slots[index],
                parallel=use_parallel,
                slots_transposed=True,
            )
            workspace.remember_assignment(key, _assignment_record(*res))
        return

    workspace.fit_schedule_counts["a_evaluations"] += b_count
    em_mode = _emission_mode(workspace)
    tables = workspace.patterns
    d_tab = _EMPTY_TABLE if workspace.all_unit else tables.diff1_table
    w_tab = _EMPTY_TABLE if workspace.all_unit else tables.w_table
    k_tab = _EMPTY_TABLE if workspace.all_unit else tables.kw_diff_table
    penalties = workspace.edge_penalties(k)
    u_entry = workspace.unknown_entry(k)
    tie = workspace.a_policy.quantum()
    workers = max(1, int(threads))

    (
        assignments,
        cost,
        unknown_slots,
        mask,
        unknown_float,
        p_bstart,
        p_bstop,
        p_a,
        p_b,
        p_cat,
        p_n_ties,
        p_n_segs,
        p_multi_tied,
        p_thr,
        cert_hits,
        active_cnt,
    ) = _assign_frontier_parallel(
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

    (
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
    ) = _compact_frontier_rle(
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
        mask,
        p_bstart,
        p_bstop,
        p_a,
        p_b,
        p_cat,
        p_n_ties,
        p_n_segs,
        p_multi_tied,
        p_thr,
        workers,
    )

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


def _transition_batch(workspace: FixedKWorkspace, matrices, keys, schedule_reverse=False):
    """Share each exact A(H); run RLE H sweeps serially or panel-parallel."""
    b_count = len(matrices)
    k = matrices[0].shape[0]
    missing = [
        (matrix, key) for matrix, key in zip(matrices, keys, strict=False) if workspace.cached_assignment(key) is None
    ]
    workspace.fit_schedule_counts["a_reuses_for_h"] += b_count - len(missing)
    if len(missing) == 1:
        _assignment_scalar(workspace, missing[0][0], missing[0][1])
    elif missing:
        _assignment_batch(workspace, [item[0] for item in missing], [item[1] for item in missing])

    records = [workspace.cached_assignment(key) for key in keys]
    threads = workspace.refresh_threads()

    if threads == 1 or b_count < threads:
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
            workspace.remember_transition(
                key, record, workspace.state_key(following), int(changes), schedule_reverse, bool(tied), bool(commuting)
            )
        return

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
    all_tie_offsets = np.concatenate([r.tie_offsets for r in rles]).astype(np.int32, copy=False)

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
    for index, key in enumerate(keys):
        workspace.remember_transition(
            key,
            records[index],
            workspace.state_key(following[index]),
            int(changes[index]),
            schedule_reverse,
            bool(usage_ties[index]),
            bool(commuting[index]),
        )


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
    key_fn = lambda item: workspace.state_from_key(item[0]).astype(np.int8).tobytes()
    if workspace.cycle_policy.reverse:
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
        missing = {}
        for index in active:
            key = state_keys[index]
            cached = (
                workspace.cached_assignment(key)
                if only_assignments
                else workspace.cached_transition(key, schedule_reverse)
            )
            if cached is None:
                missing.setdefault(key, None)
        if missing:
            matrices = [workspace.state_from_key(key) for key in missing]
            if only_assignments:
                if len(matrices) == 1:
                    _assignment_scalar(workspace, matrices[0], next(iter(missing)))
                else:
                    _assignment_batch(workspace, matrices, tuple(missing))
            elif len(matrices) == 1:
                _transition_scalar(workspace, matrices[0], next(iter(missing)), schedule_reverse)
            else:
                _transition_batch(workspace, matrices, tuple(missing), schedule_reverse)
        next_active = []
        for index in active:
            key = state_keys[index]
            if only_assignments:
                record, next_key, changes, tied = workspace.cached_assignment(key), None, 0, False
            else:
                record, next_key, changes, tied = workspace.cached_transition(key, schedule_reverse)
            if with_initial and initials[index] is None:
                initials[index] = _fit_result(starts[index].copy(), record, 0)
            if cached_finals[index] is not None:
                finish(index, cached_finals[index], False)
                continue
            if completed[index] >= limit:
                finish(index, _fit_result(workspace.state_from_key(key), record, limit), False, packed_final=key)
                continue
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
) -> tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...]]: ...


@overload
def fit_panels(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_families: Literal[True],
    quanta: BlockQuanta | None = None,
) -> tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...], tuple[tuple[bytes, ...], ...]]: ...


@overload
def fit_panels(
    workspace: FixedKWorkspace,
    starts: Iterable[np.ndarray],
    max_iterations: int,
    *,
    with_families: bool,
    quanta: BlockQuanta | None = None,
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
) -> (
    tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...]]
    | tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...], tuple[tuple[bytes, ...], ...]]
):
    """Synchronized and refitted solutions, retaining both schedule endpoints per start."""
    _check_quanta(workspace, quanta)
    quanta = workspace.quanta
    pending: list[tuple[np.ndarray, tuple]] = []
    roots, seen, certified_before = [], set(), {}
    for start in starts:
        rows = np.ascontiguousarray(unique_rows(np.asarray(start)), dtype=np.int64)
        key = workspace.state_key(rows)
        if key in seen:
            continue
        seen.add(key)
        roots.append(key)
        pending.append((rows, key))
        certified_before[key] = workspace.certifies_fixed_point_key(key)
    synchronized, refitted = [], []
    initial_keys: dict[tuple, bytes] = {}
    endpoints: dict[tuple, set[bytes]] = {}
    collapsed: dict[tuple, set[tuple]] = {}
    capture_initial = True
    while pending:
        grouped: dict[int, list[tuple[np.ndarray, tuple]]] = {}
        for item in pending:
            grouped.setdefault(len(item[0]), []).append(item)
        pending = []
        for k in sorted(grouped):
            items = grouped[k]
            group = [item[0] for item in items]
            records: Sequence[tuple[FitResult | None, tuple[FitResult, ...]]]
            if capture_initial:
                records = fit_families(workspace, group, max_iterations, with_initial=True)
            else:
                records = [(None, family) for family in fit_families(workspace, group, max_iterations)]
            # Per-k-group canonical_solution memo: `records` keeps every `fit[1]` alive for the
            # whole loop and `workspace.fixed_point_keys` is constant within the loop.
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
                    collapsed[source_key].add(key)
                    if key not in seen:
                        seen.add(key)
                        pending.append((rows, key))
        capture_initial = False
    synchronized_unique = deduplicate(synchronized, quanta=quanta, reverse=workspace.reverse)
    refitted_unique = deduplicate(refitted, quanta=quanta, reverse=workspace.reverse)
    if not with_families:
        return synchronized_unique, refitted_unique
    families = []
    for root in roots:
        keys = {initial_keys[root]}
        queue, reached = [root], set()
        while queue:
            source = queue.pop()
            if source in reached:
                continue
            reached.add(source)
            keys.update(endpoints[source])
            queue.extend(collapsed[source])
        families.append(tuple(sorted(keys)))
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
