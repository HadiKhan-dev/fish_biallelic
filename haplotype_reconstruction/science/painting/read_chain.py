"""Copying-chain statistics and path search with the read class carried across bins.

Copying and fidelity contract the two track axes separately for each read class via ``painting.hmm_core`` (shared
with scalar ``painting.fidelity``). The read operator acts on the class axis of each destination track pair, restoring
its log gauge before comparisons or summation across pairs.
"""

from __future__ import annotations

import math
import os

import numpy as np
from numba import prange

from ...core.kernels import kernel, overload_table
from .hmm_core import (
    alloc_chain_outputs,
    apply_bin,
    build_edge_log_transitions,
    build_em_index,
    chain_fb_sample,
    check_read_sym_global,
    check_read_sym_sample,
    edge_log_t,
    emissions_symmetric,
    format_masses,
    max_stage_t0_fast,
    prepare_edge_probs,
    select_terminal_state,
    shift_finite_max,
    sqrt_checkpoint_stride,
    sum_stage,
    transposed_parts_fused,
    transposed_sum,
)

__all__ = [
    "CHECKPOINT_TARGET_BYTES",
    "CHECKPOINT_MAX_TARGET_BYTES",
    "forward_checkpoint_stride",
    "viterbi_checkpoint_stride",
    "working_set_bytes",
    "read_chain_kernel",
    "read_viterbi_kernel",
    "track_pair_maps",
]

# Per-thread floor and ceiling caps for forward/history tables before activating sqrt(B) segment checkpointing.
# A35-01: dynamically size between 32 MiB (tight RAM) and 256 MiB (ample RAM, avoiding full forward replay on
# 50-100 MiB components like bc8/famhsd/f3c2), while K=30 B=4000 (~714-893 MiB/thread) still checkpoints to ~23-56 MiB.
CHECKPOINT_TARGET_BYTES = 32 << 20
CHECKPOINT_MAX_TARGET_BYTES = 256 << 20
# Match fidelity.VITERBI_CHECKPOINT_TARGET_BYTES for width == 1 (scalar/bypassed) uint16 backpointers.
VITERBI_PARENT_TARGET_BYTES = 16 << 20


def _available_memory_bytes() -> int | None:
    """Best-effort live available RAM (respecting Linux cgroup v1/v2 limits if present); pure stdlib."""
    avail: int | None = None
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError, IndexError):
        pass
    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            with open(limit_path, encoding="ascii") as lf, open(usage_path, encoding="ascii") as uf:
                raw_lim = lf.read().strip()
                if raw_lim == "max":
                    continue
                lim = int(raw_lim)
                if lim <= 0 or lim >= (1 << 60):
                    continue
                cg_avail = max(0, lim - int(uf.read().strip()))
                avail = cg_avail if avail is None else min(avail, cg_avail)
                break
        except (OSError, ValueError):
            continue
    return avail


def _checkpoint_target_bytes() -> int:
    """Dynamic per-thread checkpoint cap in [CHECKPOINT_TARGET_BYTES, CHECKPOINT_MAX_TARGET_BYTES]."""
    avail = _available_memory_bytes()
    if avail is None:
        return CHECKPOINT_TARGET_BYTES
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    return max(CHECKPOINT_TARGET_BYTES, min(CHECKPOINT_MAX_TARGET_BYTES, int(avail // max(1, cpus * 8))))


def _resolve_target(target_bytes: int | None) -> int:
    return _checkpoint_target_bytes() if target_bytes is None else max(1, int(target_bytes))


def forward_checkpoint_stride(
    n_bins: int, n_pairs: int, n_classes: int, *, target_bytes: int | None = None
) -> int:
    """Checkpoint stride for _read_chain_kernel's forward table (1 = uncheckpointed)."""
    return sqrt_checkpoint_stride(n_bins, n_pairs * n_classes * 8, _resolve_target(target_bytes))


def viterbi_checkpoint_stride(
    n_bins: int, n_pairs: int, width: int, *, target_bytes: int | None = None
) -> int:
    """Checkpoint stride for _read_viterbi_kernel's (history, prefixes, uint16 parents) tables (1 = direct)."""
    n_hist = max(0, int(n_bins) - 1)
    target = _resolve_target(target_bytes)
    if width <= 1:
        parent_target = min(target, VITERBI_PARENT_TARGET_BYTES) if target_bytes is None else target
        return sqrt_checkpoint_stride(n_hist, n_pairs * 2, parent_target)
    return sqrt_checkpoint_stride(n_hist, n_pairs * ((width + 1) * 8 + 2), target)


def working_set_bytes(
    n_track: int, n_bins: int, width: int, *, search: bool = True, target_bytes: int | None = None
) -> int:
    """Actual per-thread working-set bytes of _read_chain_kernel (search=False) or one direction of
    _read_viterbi_kernel (search=True), accounting for checkpointed segments and uint16 backpointers."""
    n_pairs = n_track * n_track
    if not search:
        stride = forward_checkpoint_stride(n_bins, n_pairs, width, target_bytes=target_bytes)
        stored = n_bins if stride == 1 else ((n_bins + stride - 1) // stride + stride + 1)
        return int(stored * n_pairs * width * 8 + (7 * n_pairs * width + 2 * n_pairs) * 8)
    n_hist = max(0, n_bins - 1)
    stride = viterbi_checkpoint_stride(n_bins, n_pairs, width, target_bytes=target_bytes) if n_hist > 2 else 1
    use_ckpt = stride > 1
    n_ckpts = (n_hist + stride - 1) // stride if use_ckpt else 0
    seg_alloc = stride if use_ckpt else n_hist
    parents_bytes = seg_alloc * n_pairs * 2  # uint16 segment backpointers
    if width > 1 and n_hist > 0:
        stored = n_hist if not use_ckpt else (n_ckpts + stride)
        hist_bytes = stored * n_pairs * (width + 1) * 8 + n_ckpts * n_pairs
    elif use_ckpt:
        hist_bytes = n_ckpts * n_pairs * 8
    else:
        hist_bytes = 0
    return int(parents_bytes + hist_bytes + (2 * n_pairs * width + (3 * width + 9) * n_pairs) * 8)


_READ_TAIL = "i64[1], b[1], i64[1], f64[2], i64[1]:ro*3, i64[1], f64[1]"
_VITERBI_CFG_T = "(i64*8, b*2, f64)"
_VITERBI_DATA_T = "(f64[3], i64[1], f32[5], f64[3], i64[1], b[1], i64[1], i64[1]:ro, i64[1])"
_VITERBI_TR_T = "(f64[2]*2, f64[3], i64[2]*2, f64[1], u16[2])"
_VITERBI_STATE_T = "(f64[1]*2, f64[2]*2, b[1]*2)"
_VITERBI_WS_T = (
    "(f64[1], f64[3], f64[2], f64[1]*4, i64[1], f64[2], i64[2], f64[2]*2, f64[1], i64[2], f64[2]*2, b[1], i64[1], f64[1]*2)"
)
_OVERLOADS = overload_table(
    {
        "_read_chain_kernel": f"f64[3], f32[5], f64[3], {_READ_TAIL}, f64[3], f64[3], f64, b[1], b*5, i64",
        "_read_viterbi_task": (
            "i64, f64[3], f32[5], f64[3], i64[1], b[1], i64[1], f64[2], i64[1]:ro, f64[1], f64, i64*2, b[1], i64,"
            " i64[1]*2, f64[2]*2, f64[3], i64[3]*2, i32[4]"
        ),
        "_read_viterbi_kernel": f"f64[3], f32[5], f64[3], {_READ_TAIL}, f64[3], f64[3], f64, f64, i64, b[1], i64",
        "_sum_stage_classes": (
            "f64[1], i64, i64, f64[1], i64, i64[1]:ro*3, i64[1], f64[1], f64[1], f64[2], f64[1], f64[1], f64[2]"
        ),
        "_transposed_sum_classes": (
            "f64[1], i64, i64, f64[1], i64, i64[1]:ro*3, i64[1], f64[1], f64[1], f64[2], f64[1], f64[1], f64[2]"
        ),
        "_transposed_parts_fused": (
            "f64[1], i64, i64, f64[1], i64, i64, f64[1], i64, i64, b,"
            " i64[1]:ro*3, i64[1], f64[1], f64[1], f64[2], f64[1], f64[2], f64[3]"
        ),
        "_build_preferences": "i64[1], i64*3",
        "_fill_h_cache": "f32[5], i64*3, i64[1], f64[1], f64[3], f64[2], b, i64, b",
        "_store_hist_row": "f64[3], f64[2], i64, f64[2], f64[1], b[1], i64",
        "_viterbi_forward_step": (
            f"i64*2, b*2, {_VITERBI_CFG_T}, {_VITERBI_DATA_T}, {_VITERBI_TR_T}, {_VITERBI_STATE_T}, {_VITERBI_WS_T}"
        ),
        "_replay_viterbi_segment": (
            f"i64*3, {_VITERBI_CFG_T}, {_VITERBI_DATA_T}, {_VITERBI_TR_T},"
            f" (f64[2], f64[3], b[2], f64[3], f64[2]), {_VITERBI_STATE_T}, {_VITERBI_WS_T}"
        ),
    }
)


@kernel(overloads=_OVERLOADS["_sum_stage_classes"], cache=True, nogil=True)
def _sum_stage_classes(values, offset, stride, out, out_offset, labels, fids, error_of, capable, stay, move, efid,
                       estat, total, per_label):
    """Typed wrapper around ``hmm_core.sum_stage`` (retains declared overload for reference/warmup tests)."""
    sum_stage(values, offset, stride, out, out_offset, labels, fids, error_of, capable, stay, move, efid,
              estat, total, per_label, len(total))


@kernel(overloads=_OVERLOADS["_transposed_sum_classes"], cache=True, nogil=True)
def _transposed_sum_classes(values, offset, stride, out, out_offset, labels, fids, error_of, capable, stay, move,
                            efid, estat, weighted, per_label):
    """Typed wrapper around ``hmm_core.transposed_sum`` (retains declared overload for reference/warmup tests)."""
    classes = len(weighted)
    transposed_sum(values, offset, stride, out, out_offset, classes, labels, fids, error_of, capable, stay, move,
                   efid, estat, weighted, per_label, classes)


@kernel(overloads=_OVERLOADS["_transposed_parts_fused"], cache=True, nogil=True)
def _transposed_parts_fused(values, offset, stride, forward_edge, fwd_offset, fwd_stride,
                            new_bwd, bwd_offset, bwd_stride, write_bwd,
                            labels, fids, error_of, capable, stay, move, efid, estat, sums, scratch):
    """Typed wrapper around ``hmm_core.transposed_parts_fused`` (retains declared overload for warmup/unit tests)."""
    return transposed_parts_fused(
        values, offset, stride, forward_edge, fwd_offset, fwd_stride,
        new_bwd, bwd_offset, bwd_stride, write_bwd,
        labels, fids, error_of, capable, stay, move, efid, estat, sums, scratch, sums.shape[1],
    )


def read_chain_kernel(*args, need_stats=True, checkpoint_stride=None, slice_major=False):
    """Run read-class forward-backward; when all three mass flags are ``False``, ``slice_major=True`` returns unified
    mass shape ``(0, 0, S^2, B)`` and ``slice_major=False`` returns ``(0, 0, B)``."""
    emissions = args[0]
    pair_unordered = args[3]
    read_init = args[6]
    n_pairs = emissions.shape[1] if pair_unordered is None else len(pair_unordered)
    stride = (
        forward_checkpoint_stride(emissions.shape[2], n_pairs, read_init.shape[1])
        if checkpoint_stride is None
        else max(1, int(checkpoint_stride))
    )
    result = _read_chain_kernel(*args, bool(need_stats), np.int64(stride))
    return result[:10] + (format_masses(result[10], slice_major=bool(slice_major)),) + result[11:]


@kernel(overloads=_OVERLOADS["_read_chain_kernel"], cache=True, parallel=True, nogil=True)
def _read_chain_kernel(emissions, read, read_log, pair_unordered, pair_swap, perm, read_init, labels, fids, error_of,
                       capable, initial, transition, fidelity_edges, share, eligible, want_masses, emission_masses,
                       label_masses, bin_likelihood, need_stats, checkpoint_stride):
    """Read-class scaled forward-backward via ``hmm_core.chain_fb_sample`` (same 14 outputs as fidelity)."""
    n_samples, em_width, n_bins = emissions.shape
    n = len(labels)
    n_pairs = n * n
    n_labels = len(capable)
    n_classes = read_init.shape[1]
    outputs = alloc_chain_outputs(
        n_samples, n_labels, n_bins, want_masses, emission_masses, label_masses, bin_likelihood, need_stats,
    )
    if n_bins == 0 or n_samples == 0:
        return outputs
    em_compact, em_label, em_idx = build_em_index(em_width, n_pairs, labels, fids, n_labels)
    global_sym, diag_u = check_read_sym_global(perm, pair_unordered, pair_swap, n, n_classes, read.shape[1])
    estat, stays, moves, efids = prepare_edge_probs(transition, fidelity_edges, share)
    em_pack = (emissions, np.bool_(em_compact), em_label, em_idx)
    read_pack = (read, read_log, pair_unordered, pair_swap, perm, read_init)
    model_pack = (labels, fids, error_of, capable, initial, stays, moves, efids, estat)
    need_backward = need_stats or want_masses or label_masses or emission_masses
    stride = (
        np.int64(checkpoint_stride)
        if (need_backward and checkpoint_stride > 1 and checkpoint_stride < n_bins and n_bins > 2)
        else np.int64(1)
    )
    use_ckpt = np.bool_(need_backward and stride > 1)
    n_ckpts = np.int64((n_bins + stride - 1) // stride) if use_ckpt else np.int64(0)
    seg_alloc = np.int64(stride + 1 if use_ckpt else n_bins) if need_backward else np.int64(1)
    for sample in prange(n_samples):
        if not eligible[sample]:
            continue
        sym = np.bool_(
            global_sym
            and emissions_symmetric(emissions, sample, n, n_labels, n_bins, em_compact, 1e-12)
            and check_read_sym_sample(read, read_init, perm, diag_u, sample, n_bins, n_classes)
        )
        chain_fb_sample(
            np.int64(sample), em_pack, read_pack, model_pack, outputs,
            want_masses, emission_masses, label_masses, bin_likelihood, need_stats,
            stride, use_ckpt, n_ckpts, seg_alloc, sym, n_classes, True,
        )
    return outputs


# ---------------------------------------------------------------------------------- retained-history read-class Viterbi


def read_viterbi_kernel(*args, both=False, bypass=None, checkpoint_stride=None, original_order=False):
    """``bypass`` bool[N]: the rows supported on class zero alone (None: no row)."""
    if both:
        direction = 2
    elif original_order and bool(args[-1]):
        direction = 3
    else:
        direction = int(args[-1])
    if bypass is None:
        bypass = np.zeros(0, dtype=np.bool_)
    emissions = args[0]
    pair_unordered = args[3]
    read_init = args[6]
    n_pairs = emissions.shape[1] if pair_unordered is None else len(pair_unordered)
    if n_pairs > 65535:
        raise ValueError(f"read_viterbi_kernel uint16 backpointers support <= 65535 track pairs; got {n_pairs}")
    stride = (
        viterbi_checkpoint_stride(emissions.shape[2], n_pairs, read_init.shape[1])
        if checkpoint_stride is None
        else max(1, int(checkpoint_stride))
    )
    paths = _read_viterbi_kernel(
        *args[:-1], direction, np.require(bypass, dtype=np.bool_, requirements=("C", "W")), np.int64(stride),
    )
    return paths if both else paths[0]


@kernel(overloads="f64", cache=True, inline="always", nogil=True)
def _log_read_mass(mass):
    return math.log(mass) if mass > 0.0 else -1e300


@kernel(overloads="f64[1], f64[1]", cache=True, inline="always", nogil=True)
def _dot(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


@kernel(overloads="f64[1]", cache=True, inline="always", nogil=True)
def _normalize_history(row):
    total = 0.0
    for c in range(len(row)):
        total += row[c]
    for c in range(len(row)):
        row[c] = row[c] / total if total > 0.0 else 1.0 / len(row)
    return total


@kernel(overloads=_OVERLOADS["_build_preferences"], cache=True, inline="always", nogil=True)
def _build_preferences(other_of, n, directions, direction):
    preferences = np.empty((directions, n, n), dtype=np.int64)
    rank_tables = np.empty_like(preferences)
    for d in range(directions):
        reverse = bool(d if directions == 2 else (direction != 0))
        preference, ranks = preferences[d], rank_tables[d]
        for z in range(n):
            other = other_of[z]
            preference[z, 0] = z
            count = 1
            if other >= 0:
                preference[z, count] = other
                count += 1
            for rank in range(n):
                y = n - 1 - rank if reverse else rank
                if y != z and y != other:
                    preference[z, count] = y
                    count += 1
            for rank in range(n):
                ranks[z, preference[z, rank]] = rank
    return preferences, rank_tables


@kernel(overloads=_OVERLOADS["_fill_h_cache"], cache=True, inline="always", nogil=True)
def _fill_h_cache(read, sample, read_bin, n_unordered, perm, boundary, h_cache, work, reverse, width, sym_boundary):
    for u in range(n_unordered):
        apply_bin(read, sample, u, read_bin, False, perm, boundary, h_cache[u, 0], work, not reverse)
        if sym_boundary:
            for c in range(width):
                h_cache[u, 1, c] = h_cache[u, 0, perm[c]]
        else:
            apply_bin(read, sample, u, read_bin, True, perm, boundary, h_cache[u, 1], work, not reverse)


@kernel(overloads=_OVERLOADS["_store_hist_row"], cache=True, inline="always", nogil=True)
def _store_hist_row(seg_hist, seg_pref, slot, vector, previous, live, pairs):
    seg_hist[slot] = vector
    for p in range(pairs):
        seg_pref[slot, p] = previous[p] if live[p] else -np.inf


@kernel(overloads=_OVERLOADS["_viterbi_forward_step"], cache=True, inline="always", nogil=True)
def _viterbi_forward_step(step, par_slot, write_parent, compute_next_vec, cfg_t, data_t, tr_t, state_t, ws_t):
    bins, n, pairs, n_unordered, n_features, width, sample, d, reverse, original_order, tie = cfg_t
    emissions, em_idx, read, read_log, pair_unordered, pair_swap, perm, labels, other_of = data_t
    move_vec_all, stay_self_all, stay_flip_all, preference, ranks, entry, seg_parents = tr_t
    previous, current, vector, new_vector, live, new_live = state_t
    (
        boundary, h_cache, work, column, adjusted, best_values, second_values, best_sources,
        first, first_source, scalar_columns, scalar_col_second, scalar_runner,
        leaders, peaks, feature, active_class, candidates, scores, masses,
    ) = ws_t
    rev_flag = np.bool_(reverse)
    read_bin = bins - 1 - step if reverse else step
    last = step == bins - 1
    if reverse and last:
        for c in range(width):
            boundary[c] = entry[c]
    else:
        for c in range(width):
            boundary[c] = 1.0
    edge = bins - 1 - step if original_order else step - 1
    move_v, stay_s, stay_f = move_vec_all[edge], stay_self_all[edge], stay_flip_all[d, edge]

    for c in range(width):
        active_class[c] = False
    for p in range(pairs):
        feature[0, p] = previous[p]
        if width > 1:
            for c in range(width):
                mass = vector[p, c]
                if mass > 0.0:
                    active_class[c] = True
                    feature[c + 1, p] = previous[p] + math.log(mass)
                else:
                    feature[c + 1, p] = -np.inf

    for f in range(n_features):
        if f > 0 and not active_class[f - 1]:
            for p in range(pairs):
                peaks[f, p] = -np.inf
                leaders[f, p] = -1
            continue
        for y2 in range(n):
            for y1 in range(n):
                column[y1] = feature[f, y1 * n + y2]
            max_stage_t0_fast(
                column, labels, other_of, move_v, stay_s, stay_f, rev_flag,
                adjusted, best_values, best_sources, second_values,
            )
            for z1 in range(n):
                first[z1, y2] = best_values[z1]
                first_source[z1, y2] = best_sources[z1]
                if f == 0:
                    scalar_columns[z1, y2] = best_values[z1]
                    scalar_col_second[z1, y2] = second_values[z1]
        for z1 in range(n):
            max_stage_t0_fast(
                first[z1], labels, other_of, move_v, stay_s, stay_f, rev_flag,
                adjusted, best_values, best_sources, second_values,
            )
            for z2 in range(n):
                p = z1 * n + z2
                y2 = best_sources[z2]
                peaks[f, p] = best_values[z2]
                leaders[f, p] = first_source[z1, y2] * n + y2 if y2 >= 0 else -1
                if f == 0:
                    r_val = second_values[z2]
                    if y2 >= 0 and scalar_col_second[z1, y2] > -np.inf:
                        alt_r = scalar_col_second[z1, y2] + edge_log_t(
                            y2, z2, labels, move_v, stay_s, stay_f, reverse,
                        )
                        if alt_r > r_val:
                            r_val = alt_r
                    scalar_runner[p] = r_val

    _fill_h_cache(
        read, sample, read_bin, n_unordered, perm, boundary, h_cache, work, reverse, width,
        not (reverse and last),
    )
    last_u = last_sw = last_par = last_p = np.int64(-1)
    em_step_bin = read_bin if original_order else step
    for p in range(pairs):
        z1, z2 = p // n, p % n
        u = pair_unordered[p]
        sw = 1 if pair_swap[p] else 0
        hc = h_cache[u, sw]
        lead0 = leaders[0, p]
        scalar = lead0 if lead0 >= 0 else p
        floor = peaks[0, p] - tie
        if math.isfinite(floor) and scalar_runner[p] >= floor:
            found = False
            for j in range(n):
                y2 = preference[z2, j]
                t2 = edge_log_t(y2, z2, labels, move_v, stay_s, stay_f, reverse)
                if scalar_columns[z1, y2] + t2 >= floor:
                    for i in range(n):
                        y1 = preference[z1, i]
                        y = y1 * n + y2
                        t1 = edge_log_t(y1, z1, labels, move_v, stay_s, stay_f, reverse)
                        if (previous[y] + t1) + t2 >= floor:
                            scalar = y
                            found = True
                            break
                    if found:
                        break
        candidates[0], candidates[1] = p, scalar
        count = 2
        if lead0 >= 0 and lead0 != scalar and lead0 != p:
            candidates[count] = lead0
            count += 1
        if width > 1:
            for f in range(1, width + 1):
                y = leaders[f, p]
                if y >= 0:
                    candidates[count] = y
                    count += 1
        top = -np.inf
        for i in range(count):
            y = candidates[i]
            mass = _dot(vector[y], hc)
            masses[i] = mass
            t1 = edge_log_t(y // n, z1, labels, move_v, stay_s, stay_f, reverse)
            t2 = edge_log_t(y % n, z2, labels, move_v, stay_s, stay_f, reverse)
            sc = (previous[y] + t1) + t2 + _log_read_mass(mass)
            scores[i] = sc
            if sc > top:
                top = sc
        chosen, best_rank = 0, pairs
        top_floor = top - tie
        if math.isfinite(top_floor):
            for i in range(count):
                y = candidates[i]
                rank = ranks[z2, y % n] * n + ranks[z1, y // n]
                if scores[i] >= top_floor and rank < best_rank:
                    chosen, best_rank = i, rank
        parent = candidates[chosen]
        if write_parent:
            seg_parents[par_slot, p] = np.uint16(parent)
        current[p] = scores[chosen] + emissions[sample, em_idx[p], em_step_bin] + read_log[sample, u, read_bin]
        new_live[p] = live[parent] and masses[chosen] > 0.0
        if compute_next_vec:
            if u == last_u and sw == last_sw and parent == last_par:
                for c in range(width):
                    new_vector[p, c] = new_vector[last_p, c]
            else:
                apply_bin(read, sample, u, read_bin, pair_swap[p], perm, vector[parent], new_vector[p], work, reverse)
                _normalize_history(new_vector[p])
                last_u, last_sw, last_par, last_p = u, sw, parent, p


@kernel(overloads=_OVERLOADS["_replay_viterbi_segment"], cache=True, inline="always", nogil=True)
def _replay_viterbi_segment(ci, stride, n_hist, cfg_t, data_t, tr_t, ckpt_t, state_t, ws_t):
    bins, _, pairs, _, _, width, _, _, _, _, _ = cfg_t
    ckpt_prev, ckpt_vec, ckpt_live, seg_hist, seg_pref = ckpt_t
    previous, current, vector, new_vector, live, new_live = state_t
    seg_start = ci * stride
    seg_stop = min(n_hist, seg_start + stride)
    previous[:] = ckpt_prev[ci]
    if width > 1:
        vector[:] = ckpt_vec[ci]
        live[:] = ckpt_live[ci]
    else:
        for p in range(pairs):
            vector[p, 0] = 1.0
            live[p] = False
    for rk in range(seg_start, seg_stop):
        slot = rk - seg_start
        if width > 1:
            _store_hist_row(seg_hist, seg_pref, slot, vector, previous, live, pairs)
        r_step = rk + 1
        more = rk + 1 < seg_stop
        _viterbi_forward_step(
            r_step, slot, True, more and r_step < bins - 1,
            cfg_t, data_t, tr_t, (previous, current, vector, new_vector, live, new_live), ws_t,
        )
        if more:
            previous, current = current, previous
            vector, new_vector = new_vector, vector
            live, new_live = new_live, live
            shift_finite_max(previous)


@kernel(overloads=_OVERLOADS["_read_viterbi_task"], cache=True, nogil=True)
def _read_viterbi_task(
    task, emissions, read, read_log, pair_unordered, pair_swap, perm, read_init, labels, initial,
    tie, direction, directions, bypass, checkpoint_stride, em_idx, other_of,
    move_vec_all, stay_self_all, stay_flip_all, preferences, rank_tables, result,
):
    samples, _, bins = emissions.shape
    n = len(labels)
    pairs = n * n
    n_unordered = read_log.shape[1]
    d, sample = task // samples, task % samples
    reverse = bool(d if directions == 2 else (direction != 0))
    original_order = (direction == 2 and reverse) or (direction == 3)
    bypassed = bypass.size > 0 and bypass[sample]
    width = np.int64(1) if bypassed else np.int64(read_init.shape[1])
    preference, ranks = preferences[d], rank_tables[d]
    first_bin = bins - 1 if reverse else 0
    first_emission = first_bin if original_order else 0
    previous = np.empty(pairs)
    current = np.empty(pairs)
    vector = np.empty((pairs, width))
    new_vector = np.empty_like(vector)
    work = np.empty((4, width))
    boundary = np.ones(width)
    entry = read_init[sample, :width]
    if not reverse:
        boundary[:] = entry
    h_cache = np.empty((n_unordered, 2, width))
    has_first = np.zeros((n_unordered, 2), dtype=np.bool_)
    for p in range(pairs):
        u = pair_unordered[p]
        sw = 1 if pair_swap[p] else 0
        if not has_first[u, sw]:
            apply_bin(read, sample, u, first_bin, pair_swap[p], perm, boundary, h_cache[u, sw], work, reverse)
            has_first[u, sw] = True
        for c in range(width):
            vector[p, c] = h_cache[u, sw, c]
        mass = _normalize_history(vector[p])
        previous[p] = (
            emissions[sample, em_idx[p], first_emission] + read_log[sample, u, first_bin] + _log_read_mass(mass)
        )
        if not reverse:
            previous[p] += initial[p // n] + initial[p % n]
        if reverse and bins == 1:
            previous[p] += _log_read_mass(_dot(vector[p], entry))

    n_hist = bins - 1 if bins > 1 else np.int64(0)
    stride = checkpoint_stride if (checkpoint_stride > 1 and n_hist > 2) else np.int64(1)
    if stride >= n_hist:
        stride = np.int64(1)
    use_ckpt = stride > 1
    n_ckpts = (n_hist + stride - 1) // stride if use_ckpt else np.int64(0)
    seg_alloc = stride if use_ckpt else n_hist
    hist_alloc = seg_alloc if width > 1 else np.int64(0)
    hist_ckpts = n_ckpts if width > 1 else np.int64(0)
    seg_hist = np.empty((hist_alloc, pairs, width))
    seg_pref = np.empty((hist_alloc, pairs))
    ckpt_vec = np.empty((hist_ckpts, pairs, width))
    ckpt_prev = np.empty((n_ckpts, pairs))
    ckpt_live = np.empty((hist_ckpts, pairs), dtype=np.bool_)
    live = np.empty(pairs, dtype=np.bool_)
    new_live = np.empty_like(live)
    for p in range(pairs):
        live[p] = previous[p] > -1e299
    seg_parents = np.empty((seg_alloc, pairs), dtype=np.uint16)
    column = np.empty(n)
    adjusted = np.empty(n)
    best_values = np.empty(n)
    second_values = np.empty(n)
    best_sources = np.empty(n, dtype=np.int64)
    first = np.empty((n, n))
    first_source = np.empty((n, n), dtype=np.int64)
    scalar_columns = np.empty((n, n))
    scalar_col_second = np.empty((n, n))
    scalar_runner = np.empty(pairs)
    n_features = np.int64(width + 1) if width > 1 else np.int64(1)
    leaders = np.empty((width + 1, pairs), dtype=np.int64)
    peaks = np.empty((width + 1, pairs))
    feature = np.empty((width + 1, pairs))
    active_class = np.zeros(width, dtype=np.bool_)
    candidates = np.empty(width + 3, dtype=np.int64)
    scores = np.empty(width + 3)
    masses = np.empty(width + 3)
    h = np.empty(width)
    boundary[:] = 1.0
    step_cfg = (
        np.int64(bins), np.int64(n), np.int64(pairs), np.int64(n_unordered), n_features, width,
        np.int64(sample), np.int64(d), reverse, original_order, float(tie),
    )
    step_data = (emissions, em_idx, read, read_log, pair_unordered, pair_swap, perm, labels, other_of)
    step_tr = (move_vec_all, stay_self_all, stay_flip_all, preference, ranks, entry, seg_parents)
    step_ws = (
        boundary, h_cache, work, column, adjusted, best_values, second_values, best_sources,
        first, first_source, scalar_columns, scalar_col_second, scalar_runner,
        leaders, peaks, feature, active_class, candidates, scores, masses,
    )

    for step in range(1, bins):
        shift_finite_max(previous)
        k = step - 1
        if use_ckpt:
            if k % stride == 0:
                ci = k // stride
                ckpt_prev[ci] = previous
                if width > 1:
                    ckpt_vec[ci] = vector
                    ckpt_live[ci] = live
        elif width > 1:
            _store_hist_row(seg_hist, seg_pref, k, vector, previous, live, pairs)
        _viterbi_forward_step(
            np.int64(step), np.int64(0 if use_ckpt else k), not use_ckpt, step < bins - 1,
            step_cfg, step_data, step_tr, (previous, current, vector, new_vector, live, new_live), step_ws,
        )
        previous, current = current, previous
        vector, new_vector = new_vector, vector
        live, new_live = new_live, live

    state = select_terminal_state(previous, initial, n, tie, reverse, True)
    suffix = entry.copy() if reverse else np.ones(width)
    splice_scores = np.empty(pairs)
    loaded_seg = np.int64(-1)
    boundary[:] = 1.0
    for step in range(bins - 1, -1, -1):
        z1, z2 = state // n, state % n
        result[d, sample, 0, step] = z1
        result[d, sample, 1, step] = z2
        if step == 0:
            break
        k = step - 1
        if use_ckpt:
            ci = k // stride
            if ci != loaded_seg:
                _replay_viterbi_segment(
                    np.int64(ci), stride, n_hist,
                    step_cfg, step_data, step_tr,
                    (ckpt_prev, ckpt_vec, ckpt_live, seg_hist, seg_pref),
                    (previous, current, vector, new_vector, live, new_live),
                    step_ws,
                )
                loaded_seg = ci
            h_idx = k - ci * stride
        else:
            h_idx = k
        incumbent = np.int64(seg_parents[h_idx, state])
        if width > 1:
            u = pair_unordered[state]
            read_bin = bins - 1 - step if reverse else step
            apply_bin(read, sample, u, read_bin, pair_swap[state], perm, suffix, h, work, not reverse)
            largest = 0.0
            for c in range(width):
                if h[c] > largest:
                    largest = h[c]
            if largest > 0.0:
                inv_l = 1.0 / largest
                for c in range(width):
                    suffix[c] = h[c] * inv_l
            else:
                for c in range(width):
                    suffix[c] = 0.0
            edge = bins - 1 - step if original_order else step - 1
            move_v, stay_s, stay_f = move_vec_all[edge], stay_self_all[edge], stay_flip_all[d, edge]
            peak = -np.inf
            for y in range(pairs):
                mass = _dot(seg_hist[h_idx, y], suffix)
                score = -np.inf
                if mass > 0.0:
                    t1 = edge_log_t(y // n, z1, labels, move_v, stay_s, stay_f, reverse)
                    t2 = edge_log_t(y % n, z2, labels, move_v, stay_s, stay_f, reverse)
                    score = (seg_pref[h_idx, y] + t1) + t2 + math.log(mass)
                splice_scores[y] = score
                if score > peak:
                    peak = score
            if math.isfinite(peak) and splice_scores[incumbent] < peak - tie:
                for rank in range(pairs):
                    y = preference[z1, rank % n] * n + preference[z2, rank // n]
                    if splice_scores[y] >= peak - tie:
                        incumbent = y
                        break
        state = incumbent

@kernel(overloads=_OVERLOADS["_read_viterbi_kernel"], cache=True, parallel=True, nogil=True)
def _read_viterbi_kernel(emissions, read, read_log, pair_unordered, pair_swap, perm, read_init, labels, fids,
                         error_of, capable, initial, track, fidelity_edges, share, tie, direction, bypass,
                         checkpoint_stride):
    """Retained-history read-class Viterbi (kept distinct from scalar ``fidelity._viterbi_kernel`` because carrying
    per-pair class vectors uses ``width + 1`` candidate feature leaders and suffix-splice traceback)."""
    samples, em_width, bins = emissions.shape
    n = len(labels)
    pairs = n * n
    n_labels = len(capable)
    directions = 2 if direction == 2 else 1
    result = np.empty((directions, samples, 2, bins), dtype=np.int32)
    if bins == 0 or samples == 0:
        return result
    _, _, em_idx = build_em_index(em_width, pairs, labels, fids, n_labels)
    other_of, move_vec_all, stay_self_all, stay_flip_all = build_edge_log_transitions(
        labels, fids, error_of, capable, track, fidelity_edges, share, directions, direction,
    )
    preferences, rank_tables = _build_preferences(other_of, n, directions, direction)

    for task in prange(samples * directions):
        _read_viterbi_task(
            np.int64(task), emissions, read, read_log, pair_unordered, pair_swap, perm, read_init, labels, initial,
            tie, direction, np.int64(directions), bypass, checkpoint_stride, em_idx, other_of,
            move_vec_all, stay_self_all, stay_flip_all, preferences, rank_tables, result,
        )
    return result


def track_pair_maps(track_labels: np.ndarray, emission_label: np.ndarray, n_labels: int):
    """(pair_unordered [P], pair_swap [P]) for the track pairs (t1, t2) = (p // n, p % n): the unordered label pair of
    their EMISSION labels (an error track emits as BACKGROUND, fidelity.structured_emissions) in triu order, and
    whether the first emission label is the larger."""
    n = len(track_labels)
    first, second = np.triu_indices(n_labels)
    index = {(int(x), int(y)): k for k, (x, y) in enumerate(zip(first, second, strict=True))}
    unordered = np.empty(n * n, dtype=np.int64)
    swap = np.empty(n * n, dtype=np.bool_)
    for p in range(n * n):
        e1, e2 = int(emission_label[p // n]), int(emission_label[p % n])
        unordered[p] = index[(min(e1, e2), max(e1, e2))]
        swap[p] = e1 > e2
    return unordered, swap
