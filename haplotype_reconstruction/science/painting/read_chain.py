"""Copying-chain statistics and path search with the read class carried across bins.

Copying and fidelity contract the two track axes separately for each read class. The read operator acts on the
class axis of each destination track pair. Its gauge is restored before comparisons or summation across pairs.
"""

from __future__ import annotations

import math
import os

import numpy as np
from numba import prange

from ...core.kernels import kernel, overload_table
from .read_operator import apply_bin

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
                used = int(uf.read().strip())
                cg_avail = max(0, lim - used)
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
    per_thread = avail // max(1, cpus * 8)
    return max(CHECKPOINT_TARGET_BYTES, min(CHECKPOINT_MAX_TARGET_BYTES, int(per_thread)))


def forward_checkpoint_stride(
    n_bins: int, n_pairs: int, n_classes: int, *, target_bytes: int | None = None
) -> int:
    """Checkpoint stride for _read_chain_kernel's forward table (1 = uncheckpointed)."""
    cap = _checkpoint_target_bytes() if target_bytes is None else max(1, int(target_bytes))
    if n_bins <= 2 or n_bins * n_pairs * n_classes * 8 <= cap:
        return 1
    return max(2, math.isqrt(n_bins - 1) + 1)


def viterbi_checkpoint_stride(
    n_bins: int, n_pairs: int, width: int, *, target_bytes: int | None = None
) -> int:
    """Checkpoint stride for _read_viterbi_kernel's (history, prefixes) tables (1 = uncheckpointed)."""
    cap = _checkpoint_target_bytes() if target_bytes is None else max(1, int(target_bytes))
    n_hist = max(0, n_bins - 1)
    if width <= 1 or n_hist <= 2 or n_hist * n_pairs * (width + 1) * 8 <= cap:
        return 1
    return max(2, math.isqrt(n_hist - 1) + 1)


def working_set_bytes(
    n_track: int, n_bins: int, width: int, *, search: bool = True, target_bytes: int | None = None
) -> int:
    """Actual per-thread working-set bytes of _read_chain_kernel (search=False) or one direction of
    _read_viterbi_kernel (search=True), accounting for checkpointed segments and uint16 backpointers."""
    n_pairs = n_track * n_track
    if not search:
        stride = forward_checkpoint_stride(n_bins, n_pairs, width, target_bytes=target_bytes)
        stored = n_bins if stride == 1 else ((n_bins + stride - 1) // stride + stride + 1)
        fwd_bytes = stored * n_pairs * width * 8
        scratch = (7 * n_pairs * width + 2 * n_pairs) * 8
        return int(fwd_bytes + scratch)
    parents_bytes = n_bins * n_pairs * 2  # uint16 backpointers
    n_hist = max(0, n_bins - 1)
    if width > 1 and n_hist > 0:
        stride = viterbi_checkpoint_stride(n_bins, n_pairs, width, target_bytes=target_bytes)
        n_ckpts = (n_hist + stride - 1) // stride if stride > 1 else 0
        stored = n_hist if stride == 1 else (n_ckpts + stride)
        hist_bytes = stored * n_pairs * (width + 1) * 8 + n_ckpts * n_pairs
    else:
        hist_bytes = 0
    scratch = (2 * n_pairs * width + (3 * width + 9) * n_pairs) * 8
    return int(parents_bytes + hist_bytes + scratch)

# Exact argument types of the kernels' call sites (core.kernels audit). TrackStates arrays are read-only.
# Read decoding passes a writable contiguous copy of the per-edge track transition, including for stored models.
# stay[L], move[L] below: the probability that a track on label L stays on it and that a track on another label
# moves into L (painting.transitions.track_transition).

_READ_TAIL = "i64[1], b[1], i64[1], f64[2], i64[1]:ro*3, i64[1], f64[1]"
_OVERLOADS = overload_table(
    {
        "_apply_bin_noswap_fwd": "f32[5], i64*3, f64[1], f64[1]",
        "_apply_bin_noswap_bwd": "f32[5], i64*3, f64[1], f64[1]",
        "_read_forward_step": (
            "f64[1], i64, f64[2], f64[3], i64[1], f32[5], f64[3], i64, i64,"
            " i64[1], b[1], i64[1], i64[1]:ro*3, i64[1], f64[1], f64[1], f64[2],"
            " f64[1], f64[1], f64[2], f64[1], f64[1], f64[2], f64[1], f64[2], b"
        ),
        "_read_chain_kernel": f"f64[3], f32[5], f64[3], {_READ_TAIL}, f64[3], f64[3], f64, b[1], b*5, i64",
        "_log_transition": "i64, i64, i64[1]:ro, i64[1]:ro, i64[1], f64[1], f64[1], f64[2], f64[1], b",
        "_edge_log_t": "i64, i64, i64[1]:ro, f64[1]*3, b",
        "_max_stage_t0_fast": "f64[1], i64[1]:ro, i64[1], f64[1]*3, b, f64[1], f64[1], i64[1], f64[1]",
        "_read_viterbi_kernel": f"f64[3], f32[5], f64[3], {_READ_TAIL}, f64[3], f64[3], f64, f64, i64, b[1], i64",
        # Every class at once (flat row views with offsets and strides): _read_chain_kernel's copying contractions.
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
    }
)


@kernel(overloads=_OVERLOADS["_sum_stage_classes"], cache=True, nogil=True)
def _sum_stage_classes(values, offset, stride, out, out_offset, labels, fids, error_of, capable, stay, move, efid,
                       estat, total, per_label):
    """_sum_stage_x for every class at once. Row y of the input is values[offset + y * stride:][:C], row z of the
    output out[out_offset + z * C:][:C] (C = len(total) classes). Each class column gets _sum_stage_x's arithmetic in
    its order (identical values); the classes are the innermost, contiguous axis."""
    n = len(labels)
    classes = len(total)
    for c in range(classes):
        total[c] = 0.0
    per_label[:, :] = 0.0
    for y in range(n):
        base = offset + y * stride
        label = labels[y]
        for c in range(classes):
            value = values[base + c]
            total[c] += value
            per_label[label, c] += value
    for z in range(n):
        label = labels[z]
        fid = fids[z]
        row = offset + label * stride
        target = out_offset + z * classes
        if capable[label]:
            error_row = offset + error_of[label] * stride
            for c in range(classes):
                same = stay[label] * (values[row + c] * efid[0, fid] + values[error_row + c] * efid[1, fid])
                moved = move[label] * (total[c] - per_label[label, c]) * estat[fid]
                out[target + c] = same + moved
        elif fid == 0:
            for c in range(classes):
                out[target + c] = stay[label] * values[row + c] + move[label] * (total[c] - per_label[label, c])
        else:
            for c in range(classes):
                out[target + c] = 0.0


@kernel(overloads=_OVERLOADS["_transposed_sum_classes"], cache=True, nogil=True)
def _transposed_sum_classes(values, offset, stride, out, out_offset, labels, fids, error_of, capable, stay, move,
                            efid, estat, weighted, per_label):
    """_transposed_sum_x for every class at once (rows as _sum_stage_classes): the same arithmetic in the same order
    for each class."""
    n = len(labels)
    classes = len(weighted)
    for c in range(classes):
        weighted[c] = 0.0
    per_label[:, :] = 0.0
    for z in range(n):
        label, fid = labels[z], fids[z]
        base = offset + z * stride
        if capable[label]:
            factor = move[label] * estat[fid]
            for c in range(classes):
                value = factor * values[base + c]
                weighted[c] += value
                per_label[label, c] += value
        else:
            factor = move[label]
            for c in range(classes):
                value = factor * values[base + c]
                weighted[c] += value
                per_label[label, c] += value
    for y in range(n):
        label, fid = labels[y], fids[y]
        row = offset + label * stride
        target = out_offset + y * classes
        if capable[label]:
            error_row = offset + error_of[label] * stride
            keep_factor = stay[label] * efid[fid, fid]
            flip_factor = stay[label] * efid[fid, 1 - fid]
            for c in range(classes):
                moved = weighted[c] - per_label[label, c]
                faithful, error = values[row + c], values[error_row + c]
                keep = keep_factor * (faithful if fid == 0 else error)
                flip = flip_factor * (error if fid == 0 else faithful)
                out[target + c] = moved + keep + flip
        else:
            for c in range(classes):
                moved = weighted[c] - per_label[label, c]
                out[target + c] = moved + stay[label] * values[row + c]


@kernel(overloads=_OVERLOADS["_transposed_parts_fused"], cache=True, nogil=True)
def _transposed_parts_fused(values, offset, stride, forward_edge, fwd_offset, fwd_stride,
                            new_bwd, bwd_offset, bwd_stride, write_bwd,
                            labels, fids, error_of, capable, stay, move, efid, estat, sums, scratch):
    """Fused adjoint copying contraction + sufficient-statistic accumulation in contiguous class order.

    Eliminates per-thread 6 * n^2 * C scratch buffers and strided class-outer loops while computing the exact same
    per-edge sums up to floating-point associativity. When ``write_bwd`` is True, writes the total backward message
    into ``new_bwd`` at ``bwd_offset + y * bwd_stride``. Returns the expected changes, moves into error and
    faithful states, run starts and ends, kept faithful and kept error transitions, and tracks staying on BACKGROUND
    (the last label)."""
    n = len(labels)
    classes = sums.shape[1]
    sums[:, :] = 0.0
    scratch[:, :, :] = 0.0
    for z in range(n):
        label = labels[z]
        base = offset + z * stride
        if capable[label]:
            factor = move[label] * estat[fids[z]]
            part = 1 if fids[z] == 1 else 2
            for c in range(classes):
                value = factor * values[base + c]
                sums[part, c] += value
                scratch[part, label, c] += value
                sums[0, c] += value
                scratch[0, label, c] += value
        elif fids[z] == 0:
            factor = move[label]
            for c in range(classes):
                value = factor * values[base + c]
                sums[0, c] += value
                scratch[0, label, c] += value

    background = len(capable) - 1
    stays_background = 0.0
    changes = 0.0
    enter_error = 0.0
    enter_faithful = 0.0
    run_starts = 0.0
    run_ends = 0.0
    keep_faithful = 0.0
    keep_error = 0.0

    for y in range(n):
        label = labels[y]
        fid = fids[y]
        row = offset + label * stride
        fwd_base = fwd_offset + y * fwd_stride
        bwd_base = bwd_offset + y * bwd_stride
        if capable[label]:
            error_row = offset + error_of[label] * stride
            keep_factor = stay[label] * efid[fid, fid]
            flip_factor = stay[label] * efid[fid, 1 - fid]
            if fid == 0:
                for c in range(classes):
                    alpha = forward_edge[fwd_base + c]
                    mv = sums[0, c] - scratch[0, label, c]
                    me = sums[1, c] - scratch[1, label, c]
                    mf = sums[2, c] - scratch[2, label, c]
                    keep = keep_factor * values[row + c]
                    flip = flip_factor * values[error_row + c]
                    changes += alpha * mv
                    enter_error += alpha * me
                    enter_faithful += alpha * mf
                    run_starts += alpha * flip
                    keep_faithful += alpha * keep
                    if write_bwd:
                        new_bwd[bwd_base + c] = mv + keep + flip
            else:
                for c in range(classes):
                    alpha = forward_edge[fwd_base + c]
                    mv = sums[0, c] - scratch[0, label, c]
                    me = sums[1, c] - scratch[1, label, c]
                    mf = sums[2, c] - scratch[2, label, c]
                    keep = keep_factor * values[error_row + c]
                    flip = flip_factor * values[row + c]
                    changes += alpha * mv
                    enter_error += alpha * me
                    enter_faithful += alpha * mf
                    run_ends += alpha * flip
                    keep_error += alpha * keep
                    if write_bwd:
                        new_bwd[bwd_base + c] = mv + keep + flip
        else:
            for c in range(classes):
                alpha = forward_edge[fwd_base + c]
                mv = sums[0, c] - scratch[0, label, c]
                me = sums[1, c] - scratch[1, label, c]
                mf = sums[2, c] - scratch[2, label, c]
                kept_here = stay[label] * values[row + c]
                changes += alpha * mv
                enter_error += alpha * me
                enter_faithful += alpha * mf
                if label == background and fid == 0:
                    stays_background += alpha * kept_here
                if write_bwd:
                    new_bwd[bwd_base + c] = mv + kept_here
    return changes, enter_error, enter_faithful, run_starts, run_ends, keep_faithful, keep_error, stays_background


@kernel(overloads=_OVERLOADS["_apply_bin_noswap_fwd"], cache=True, inline="always", nogil=True)
def _apply_bin_noswap_fwd(matrix, s, p, b, v, out):
    """Forward read-matrix action without homologue swap: out[i] = sum_j matrix[s, p, b, j, i] * v[j]."""
    width = len(v)
    block = matrix[s, p, b]
    for i in range(width):
        out[i] = 0.0
    for j in range(width):
        vj = v[j]
        for i in range(width):
            out[i] += block[j, i] * vj


@kernel(overloads=_OVERLOADS["_apply_bin_noswap_bwd"], cache=True, inline="always", nogil=True)
def _apply_bin_noswap_bwd(matrix, s, p, b, v, out):
    """Backward (adjoint) read-matrix action without homologue swap: out[i] = sum_j matrix[s, p, b, i, j] * v[j]."""
    width = len(v)
    block = matrix[s, p, b]
    for i in range(width):
        value = 0.0
        for j in range(width):
            value += block[i, j] * v[j]
        out[i] = value


@kernel(overloads=_OVERLOADS["_read_forward_step"], cache=True, nogil=True)
def _read_forward_step(
    prev_flat, prev_offset, dst_row,
    emissions, em_idx, read, read_log, sample, bin_index,
    pair_unordered, pair_swap, perm,
    labels, fids, error_of, capable,
    stay, move, efid, estat,
    stage_flat, pre, pre_flat, logs, transfer_work, class_total, class_label,
    sym,
):
    """Single forward transition+emission step into ``dst_row`` [P, C], returning the bin log-normaliser.

    Preserves all B-063 row_sum > 0, has_top = isfinite(top), logs[p] <= top, and scale > 0 guards across both
    the primary forward sweep and checkpointed segment replays. When ``sym`` is True (exact diploid involution
    symmetry (z1, z2, c) <-> (z2, z1, perm[c])), evaluates apply_bin and exp only on the upper triangle z1 <= z2
    and mirrors z2 > z1 via ``perm``.
    """
    n = len(labels)
    n_pairs = len(pair_unordered)
    n_classes = len(class_total)
    for y2 in range(n):
        _sum_stage_classes(prev_flat, prev_offset + y2 * n_classes, n * n_classes, stage_flat,
                           y2 * n * n_classes, labels, fids, error_of, capable, stay, move, efid, estat,
                           class_total, class_label)
    for z1 in range(n):
        _sum_stage_classes(stage_flat, z1 * n_classes, n * n_classes, pre_flat, z1 * n * n_classes, labels,
                           fids, error_of, capable, stay, move, efid, estat, class_total, class_label)
    top = -np.inf
    if sym:
        for z1 in range(n):
            row_base = z1 * n
            for z2 in range(z1, n):
                p = row_base + z2
                u = pair_unordered[p]
                _apply_bin_noswap_fwd(read, sample, u, bin_index, pre[p], dst_row[p])
                lg = emissions[sample, em_idx[p], bin_index] + read_log[sample, u, bin_index]
                logs[p] = lg
                row_sum = 0.0
                for j in range(n_classes):
                    row_sum += dst_row[p, j]
                if row_sum > 0.0 and lg > top:
                    top = lg
        scale = 0.0
        has_top = math.isfinite(top)
        for z1 in range(n):
            row_base = z1 * n
            for z2 in range(z1, n):
                p = row_base + z2
                if has_top and logs[p] <= top:
                    weight = math.exp(logs[p] - top)
                    p_sum = 0.0
                    for j in range(n_classes):
                        val = dst_row[p, j] * weight
                        dst_row[p, j] = val
                        p_sum += val
                    if z2 > z1:
                        q = z2 * n + z1
                        for j in range(n_classes):
                            dst_row[q, perm[j]] = dst_row[p, j]
                        scale += 2.0 * p_sum
                    else:
                        scale += p_sum
                else:
                    for j in range(n_classes):
                        dst_row[p, j] = 0.0
                    if z2 > z1:
                        q = z2 * n + z1
                        for j in range(n_classes):
                            dst_row[q, j] = 0.0
    else:
        for p in range(n_pairs):
            u = pair_unordered[p]
            apply_bin(read, sample, u, bin_index, pair_swap[p], perm, pre[p], dst_row[p], transfer_work, False)
            lg = emissions[sample, em_idx[p], bin_index] + read_log[sample, u, bin_index]
            logs[p] = lg
            row_sum = 0.0
            for j in range(n_classes):
                row_sum += dst_row[p, j]
            if row_sum > 0.0 and lg > top:
                top = lg
        scale = 0.0
        has_top = math.isfinite(top)
        for p in range(n_pairs):
            if has_top and logs[p] <= top:
                weight = math.exp(logs[p] - top)
                for j in range(n_classes):
                    dst_row[p, j] *= weight
                    scale += dst_row[p, j]
            else:
                for j in range(n_classes):
                    dst_row[p, j] = 0.0
    if scale > 0.0:
        term = top + math.log(scale)
        inv_scale = 1.0 / scale
        for p in range(n_pairs):
            for j in range(n_classes):
                dst_row[p, j] *= inv_scale
    else:
        term = -np.inf
    return term


# Bins in one direction share a recurrent message across track pairs. A wider retained batch allows independent
# sample recurrences to fill the team without per-bin barriers or an additional traversal of the history.
def read_chain_kernel(*args, need_stats=True, checkpoint_stride=None, slice_major=False):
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
    masses = result[10]
    if not slice_major:
        n_slices = masses.shape[0]
        if n_slices == 0:
            masses = np.zeros((0, 0, emissions.shape[2]), dtype=np.float64)
        elif n_slices == 1:
            masses = masses[0]
        else:
            masses = np.ascontiguousarray(
                np.swapaxes(masses, 0, 1).reshape(masses.shape[1], n_slices * masses.shape[2], masses.shape[3])
            )
    return result[:10] + (masses,) + result[11:]


@kernel(overloads=_OVERLOADS["_read_chain_kernel"], cache=True, parallel=True, nogil=True)
def _read_chain_kernel(emissions, read, read_log, pair_unordered, pair_swap, perm, read_init, labels, fids, error_of,
                      capable, initial, transition, fidelity_edges, share, eligible, want_masses, emission_masses,
                      label_masses, bin_likelihood, need_stats, checkpoint_stride):
    """As fidelity._chain_kernel (same outputs), with the read classes carried. emissions [N, P or S^2, B] log scalar
    bin emissions of the track pairs (expanded or compact raw label emissions); read [N, U, B, C, C] and read_log
    [N, U, B] the read matrices and their log scales per unordered LABEL pair; pair_unordered [P] / pair_swap [P] the
    unordered label pair of each track pair and whether its labels are in descending order; perm [C] the homologue swap
    of the classes; read_init [N, C] the class law at the component's first selected site."""
    n_samples, em_width, n_bins = emissions.shape
    n = len(labels)
    n_pairs = n * n
    n_labels = len(capable)
    n_classes = read_init.shape[1]
    label_changes = np.zeros((n_samples, max(n_bins - 1, 0)))
    background_stays = np.zeros((n_samples, max(n_bins - 1, 0)))
    background_bins = np.zeros((n_samples if need_stats else 0, n_bins))
    background = n_labels - 1
    starts = np.zeros((n_samples, max(n_bins - 1, 0)))
    ends = np.zeros((n_samples, max(n_bins - 1, 0)))
    kept_faithful = np.zeros((n_samples, max(n_bins - 1, 0)))
    kept_error = np.zeros((n_samples, max(n_bins - 1, 0)))
    into_error = np.zeros(n_samples)
    into_faithful = np.zeros(n_samples)
    first_error = np.zeros(n_samples)
    first_faithful = np.zeros(n_samples)
    log_likelihood = np.zeros(n_samples)
    n_mass_slices = int(want_masses) + int(label_masses) + int(emission_masses)
    label_slice = int(want_masses)
    em_slice = int(want_masses) + int(label_masses)
    faithful_mass = np.zeros((n_mass_slices, n_samples, n_labels * n_labels, n_bins))
    bin_log_likelihood = np.zeros((n_samples if bin_likelihood else 0, n_bins))
    # M-B10: early guard before reading edges or indexing bin 0 on empty components.
    if n_bins == 0 or n_samples == 0:
        return (label_changes, starts, ends, kept_faithful, kept_error, into_error, into_faithful, first_error,
                first_faithful, log_likelihood, faithful_mass, bin_log_likelihood, background_stays, background_bins)
    em_compact = em_width != n_pairs
    em_idx = np.empty(n_pairs, dtype=np.int64)
    if em_compact:
        em_label = np.empty(n, dtype=np.int64)
        for z in range(n):
            em_label[z] = background if fids[z] == 1 else labels[z]
        for z1 in range(n):
            e1 = em_label[z1] * n_labels
            base = z1 * n
            for z2 in range(n):
                em_idx[base + z2] = e1 + em_label[z2]
    else:
        for p in range(n_pairs):
            em_idx[p] = p
    # Check global conditions for exact diploid involution symmetry (z1, z2, c) <-> (z2, z1, perm[c]):
    # (1) perm is an involution; (2) pair_unordered is symmetric and pair_swap[z1, z2] is False for z1 <= z2.
    global_sym = True
    for c in range(n_classes):
        pc = perm[c]
        if pc < 0 or pc >= n_classes or perm[pc] != c:
            global_sym = False
            break
    if global_sym:
        for z1 in range(n):
            if pair_swap[z1 * n + z1]:
                global_sym = False
                break
            for z2 in range(z1 + 1, n):
                p = z1 * n + z2
                q = z2 * n + z1
                if pair_unordered[p] != pair_unordered[q] or pair_swap[p]:
                    global_sym = False
                    break
            if not global_sym:
                break
    n_u = read.shape[1]
    is_diag_u = np.zeros(n_u, dtype=np.bool_)
    if global_sym:
        for z1 in range(n):
            is_diag_u[pair_unordered[z1 * n + z1]] = True
            for z2 in range(z1 + 1, n):
                if not pair_swap[z2 * n + z1]:
                    is_diag_u[pair_unordered[z1 * n + z2]] = True
    n_diag_u = 0
    for u in range(n_u):
        if is_diag_u[u]:
            n_diag_u += 1
    diag_u = np.empty(n_diag_u, dtype=np.int64)
    idx_u = 0
    for u in range(n_u):
        if is_diag_u[u]:
            diag_u[idx_u] = u
            idx_u += 1
    # All samples and both sweeps use the same copying coefficients for an edge.
    # the stationary fidelity law, and per edge its fidelity transition and every label's stay / move-into probability
    estat = np.empty(2)
    estat[0] = 1.0 - share
    estat[1] = share
    n_edges = transition.shape[0]
    efids = np.empty((n_edges, 2, 2))
    stays, moves = np.empty((n_edges, n_labels)), np.empty((n_edges, n_labels))
    for edge in range(n_edges):
        for label in range(n_labels):
            stays[edge, label] = transition[edge, 0, label]
            moves[edge, label] = transition[edge, 1, label]
        for i in range(2):
            for j in range(2):
                efids[edge, i, j] = fidelity_edges[edge, i, j]
    need_backward = need_stats or n_mass_slices > 0
    stride = checkpoint_stride if (need_backward and checkpoint_stride > 1 and n_bins > 2) else np.int64(1)
    use_ckpt = need_backward and stride > 1
    n_ckpts = (n_bins + stride - 1) // stride if use_ckpt else np.int64(0)
    seg_alloc = (stride + 1 if use_ckpt else n_bins) if need_backward else np.int64(1)
    need_rolling = use_ckpt or not need_backward
    for sample in prange(n_samples):
        if not eligible[sample]:
            continue
        # Per-sample exact symmetry verification (takes <0.1% on symmetric real data; exits in O(1) on asymmetric tests).
        sym = global_sym
        if sym:
            for c in range(n_classes):
                pc = perm[c]
                if pc > c:
                    a = read_init[sample, c]
                    b_val = read_init[sample, pc]
                    if a != b_val and not (abs(a - b_val) <= 1e-12 * max(1.0, abs(a), abs(b_val))):
                        sym = False
                        break
        if sym:
            if em_compact:
                for a in range(n_labels):
                    for b_l in range(a + 1, n_labels):
                        p_e = a * n_labels + b_l
                        q_e = b_l * n_labels + a
                        for b_idx in range(n_bins):
                            v1 = emissions[sample, p_e, b_idx]
                            v2 = emissions[sample, q_e, b_idx]
                            if v1 != v2 and not (abs(v1 - v2) <= 1e-12 * max(1.0, abs(v1), abs(v2))):
                                sym = False
                                break
                        if not sym:
                            break
                    if not sym:
                        break
            else:
                for z1 in range(n):
                    for z2 in range(z1 + 1, n):
                        p_e = z1 * n + z2
                        q_e = z2 * n + z1
                        for b_idx in range(n_bins):
                            v1 = emissions[sample, p_e, b_idx]
                            v2 = emissions[sample, q_e, b_idx]
                            if v1 != v2 and not (abs(v1 - v2) <= 1e-12 * max(1.0, abs(v1), abs(v2))):
                                sym = False
                                break
                        if not sym:
                            break
                    if not sym:
                        break
        if sym:
            for du_i in range(n_diag_u):
                u = diag_u[du_i]
                for b_idx in range(n_bins):
                    for ci in range(n_classes):
                        pi = perm[ci]
                        for cj in range(n_classes):
                            pj = perm[cj]
                            if ci < pi or (ci == pi and cj <= pj):
                                v1 = np.float64(read[sample, u, b_idx, ci, cj])
                                v2 = np.float64(read[sample, u, b_idx, pi, pj])
                                if abs(v1 - v2) > 1e-5 * max(1.0, abs(v1), abs(v2)):
                                    sym = False
                                    break
                        if not sym:
                            break
                    if not sym:
                        break
                if not sym:
                    break
        sym_flag = np.bool_(sym)
        ckpts = np.empty((n_ckpts, n_pairs, n_classes))
        seg_fwd = np.empty((seg_alloc, n_pairs, n_classes))
        seg_fwd_flat = seg_fwd.reshape(seg_fwd.size)
        prev_row = np.empty((n_pairs if need_rolling else 0, n_classes))
        curr_row = np.empty((n_pairs if need_rolling else 0, n_classes))
        prev_flat = prev_row.reshape(prev_row.size)
        curr_flat = curr_row.reshape(curr_row.size)
        pre = np.empty((n_pairs, n_classes))
        logs = np.empty(n_pairs)
        transfer_work = np.empty((4, n_classes))
        # The copying contractions treat every class at once on flat row views (_sum_stage_classes and the
        # transposed pair below): each class's arithmetic and its order are the per-class loops'.
        pre_flat = pre.reshape(pre.size)
        stage_flat = np.empty(n * n * n_classes)
        class_total = np.empty(n_classes)
        class_label = np.empty((n_labels, n_classes))
        class_sums = np.empty((3, n_classes))
        class_scratch = np.empty((3, n_labels, n_classes))
        class_out = np.empty(n * n_classes)
        # Typed, non-literal helper arguments: a literal constant (0, True, False) at a call site would compile an
        # undeclared Literal overload of the helper outside the declared warm-up (core.kernels declarations).
        no_offset = np.int64(0)
        write_back = np.bool_(True)
        skip_back = np.bool_(False)
        sample_i64 = np.int64(sample)
        # Bin 0 applies the initial class law. Restore each pair's log gauge before summing.
        top = -np.inf
        if sym:
            for z1 in range(n):
                row_base = z1 * n
                init_z1 = initial[z1]
                for z2 in range(z1, n):
                    p = row_base + z2
                    u = pair_unordered[p]
                    _apply_bin_noswap_fwd(read, sample_i64, u, no_offset, read_init[sample], seg_fwd[0, p])
                    lg = emissions[sample, em_idx[p], 0] + read_log[sample, u, 0] + init_z1 + initial[z2]
                    logs[p] = lg
                    row_sum = 0.0
                    for j in range(n_classes):
                        row_sum += seg_fwd[0, p, j]
                    if row_sum > 0.0 and lg > top:
                        top = lg
            scale = 0.0
            has_top = math.isfinite(top)
            for z1 in range(n):
                row_base = z1 * n
                for z2 in range(z1, n):
                    p = row_base + z2
                    if has_top and logs[p] <= top:
                        weight = math.exp(logs[p] - top)
                        p_sum = 0.0
                        for j in range(n_classes):
                            val = seg_fwd[0, p, j] * weight
                            seg_fwd[0, p, j] = val
                            p_sum += val
                        if z2 > z1:
                            q = z2 * n + z1
                            for j in range(n_classes):
                                seg_fwd[0, q, perm[j]] = seg_fwd[0, p, j]
                            scale += 2.0 * p_sum
                        else:
                            scale += p_sum
                    else:
                        for j in range(n_classes):
                            seg_fwd[0, p, j] = 0.0
                        if z2 > z1:
                            q = z2 * n + z1
                            for j in range(n_classes):
                                seg_fwd[0, q, j] = 0.0
        else:
            for p in range(n_pairs):
                u = pair_unordered[p]
                apply_bin(read, sample, u, 0, pair_swap[p], perm, read_init[sample], seg_fwd[0, p], transfer_work, False)
                lg = emissions[sample, em_idx[p], 0] + read_log[sample, u, 0] + initial[p // n] + initial[p % n]
                logs[p] = lg
                row_sum = 0.0
                for j in range(n_classes):
                    row_sum += seg_fwd[0, p, j]
                if row_sum > 0.0 and lg > top:
                    top = lg
            scale = 0.0
            has_top = math.isfinite(top)
            for p in range(n_pairs):
                if has_top and logs[p] <= top:
                    weight = math.exp(logs[p] - top)
                    for j in range(n_classes):
                        seg_fwd[0, p, j] *= weight
                        scale += seg_fwd[0, p, j]
                else:
                    for j in range(n_classes):
                        seg_fwd[0, p, j] = 0.0
        if scale > 0.0:
            term = top + math.log(scale)
            inv_scale = 1.0 / scale
            for p in range(n_pairs):
                for j in range(n_classes):
                    seg_fwd[0, p, j] *= inv_scale
        else:
            term = -np.inf
        log_likelihood[sample] += term
        if bin_likelihood:
            bin_log_likelihood[sample, 0] = term
        if not use_ckpt and need_backward:
            for bin_index in range(1, n_bins):
                prev_off = np.int64((bin_index - 1) * n_pairs * n_classes)
                term = _read_forward_step(
                    seg_fwd_flat, prev_off, seg_fwd[bin_index],
                    emissions, em_idx, read, read_log, sample_i64, np.int64(bin_index),
                    pair_unordered, pair_swap, perm,
                    labels, fids, error_of, capable,
                    stays[bin_index - 1], moves[bin_index - 1], efids[bin_index - 1], estat,
                    stage_flat, pre, pre_flat, logs, transfer_work, class_total, class_label,
                    sym_flag,
                )
                log_likelihood[sample] += term
                if bin_likelihood:
                    bin_log_likelihood[sample, bin_index] = term
        else:
            if use_ckpt:
                ckpts[0] = seg_fwd[0]
            prev_row[:] = seg_fwd[0]
            for bin_index in range(1, n_bins):
                term = _read_forward_step(
                    prev_flat, no_offset, curr_row,
                    emissions, em_idx, read, read_log, sample_i64, np.int64(bin_index),
                    pair_unordered, pair_swap, perm,
                    labels, fids, error_of, capable,
                    stays[bin_index - 1], moves[bin_index - 1], efids[bin_index - 1], estat,
                    stage_flat, pre, pre_flat, logs, transfer_work, class_total, class_label,
                    sym_flag,
                )
                log_likelihood[sample] += term
                if bin_likelihood:
                    bin_log_likelihood[sample, bin_index] = term
                prev_row, curr_row = curr_row, prev_row
                prev_flat, curr_flat = curr_flat, prev_flat
                if use_ckpt and (bin_index + 1) % stride == 0:
                    ck_idx = (bin_index + 1) // stride
                    if ck_idx < n_ckpts:
                        ckpts[ck_idx] = prev_row
        if not need_backward:
            continue
        backward = np.ones((n_pairs, n_classes))
        new_backward = np.empty((n_pairs, n_classes))
        new_bwd_flat = new_backward.reshape(new_backward.size)
        weight_c = np.empty((n_pairs, n_classes))
        weight_flat = weight_c.reshape(weight_c.size)
        mass_of = np.empty(n_pairs)
        n_segs = n_ckpts if use_ckpt else np.int64(1)
        for seg_idx in range(n_segs - 1, -1, -1):
            if use_ckpt:
                seg_start = seg_idx * stride
                seg_end = min(n_bins, seg_start + stride)
                seg_base = seg_start - 1 if seg_idx > 0 else np.int64(0)
                seg_fwd[0] = ckpts[seg_idx]
                replay_from = seg_start if seg_idx > 0 else np.int64(1)
                for b in range(replay_from, seg_end):
                    local_prev = np.int64((b - 1 - seg_base) * n_pairs * n_classes)
                    _read_forward_step(
                        seg_fwd_flat, local_prev, seg_fwd[b - seg_base],
                        emissions, em_idx, read, read_log, sample_i64, np.int64(b),
                        pair_unordered, pair_swap, perm,
                        labels, fids, error_of, capable,
                        stays[b - 1], moves[b - 1], efids[b - 1], estat,
                        stage_flat, pre, pre_flat, logs, transfer_work, class_total, class_label,
                        sym_flag,
                    )
            else:
                seg_start = np.int64(0)
                seg_end = np.int64(n_bins)
                seg_base = np.int64(0)
            for bin_index in range(seg_end - 1, seg_start - 1, -1):
                bin_local = bin_index - seg_base
                if (
                    (bin_index == 0 and need_stats)
                    or (bin_index == n_bins - 1 and need_stats)
                    or n_mass_slices > 0
                ):
                    total = 0.0
                    for p in range(n_pairs):
                        acc = 0.0
                        for c in range(n_classes):
                            acc += seg_fwd[bin_local, p, c] * backward[p, c]
                        mass_of[p] = acc
                        total += acc
                    if total > 0.0:
                        inv_total = 1.0 / total
                        if bin_index == n_bins - 1 and need_stats:
                            bg_last = 0.0
                            for p in range(n_pairs):
                                if labels[p // n] == background:
                                    bg_last += mass_of[p]
                                if labels[p % n] == background:
                                    bg_last += mass_of[p]
                            background_bins[sample, bin_index] = bg_last * inv_total
                        if bin_index == 0 and need_stats:
                            for p in range(n_pairs):
                                mass = mass_of[p] * inv_total
                                for track_state in (p // n, p % n):
                                    if capable[labels[track_state]]:
                                        if fids[track_state] == 1:
                                            first_error[sample] += mass
                                        else:
                                            first_faithful[sample] += mass
                        if n_mass_slices > 0:
                            for p in range(n_pairs):
                                mass = mass_of[p] * inv_total
                                first, second = p // n, p % n
                                pair = labels[first] * n_labels + labels[second]
                                if want_masses and fids[first] == 0 and fids[second] == 0:
                                    faithful_mass[0, sample, pair, bin_index] += mass
                                if label_masses:
                                    faithful_mass[label_slice, sample, pair, bin_index] += mass
                                if emission_masses:
                                    i = background if fids[first] else labels[first]
                                    j = background if fids[second] else labels[second]
                                    faithful_mass[em_slice, sample, i * n_labels + j, bin_index] += mass
                if bin_index == 0:
                    continue
                edge = bin_index - 1
                edge_local = edge - seg_base
                bin_i64 = np.int64(bin_index)
                stay, move = stays[edge], moves[edge]
                efid = efids[edge]
                top = -np.inf
                if sym:
                    for z1 in range(n):
                        row_base = z1 * n
                        for z2 in range(z1, n):
                            p = row_base + z2
                            fwd_sum = 0.0
                            for c in range(n_classes):
                                fwd_sum += seg_fwd[bin_local, p, c]
                            if fwd_sum <= 0.0:
                                logs[p] = -np.inf
                                continue
                            u = pair_unordered[p]
                            _apply_bin_noswap_bwd(read, sample_i64, u, bin_i64, backward[p], weight_c[p])
                            lg = emissions[sample, em_idx[p], bin_index] + read_log[sample, u, bin_index]
                            logs[p] = lg
                            w_sum = 0.0
                            for c in range(n_classes):
                                w_sum += weight_c[p, c]
                            if w_sum > 0.0 and lg > top:
                                top = lg
                    has_top = math.isfinite(top)
                    for z1 in range(n):
                        row_base = z1 * n
                        for z2 in range(z1, n):
                            p = row_base + z2
                            if has_top and math.isfinite(logs[p]) and logs[p] <= top:
                                e = math.exp(logs[p] - top)
                                for c in range(n_classes):
                                    weight_c[p, c] *= e
                                if z2 > z1:
                                    q = z2 * n + z1
                                    for c in range(n_classes):
                                        weight_c[q, perm[c]] = weight_c[p, c]
                            else:
                                for c in range(n_classes):
                                    weight_c[p, c] = 0.0
                                if z2 > z1:
                                    q = z2 * n + z1
                                    for c in range(n_classes):
                                        weight_c[q, c] = 0.0
                else:
                    for p in range(n_pairs):
                        fwd_sum = 0.0
                        for c in range(n_classes):
                            fwd_sum += seg_fwd[bin_local, p, c]
                        if fwd_sum <= 0.0:
                            logs[p] = -np.inf
                            continue
                        u = pair_unordered[p]
                        apply_bin(read, sample, u, bin_index, pair_swap[p], perm, backward[p], weight_c[p],
                                  transfer_work, True)
                        lg = emissions[sample, em_idx[p], bin_index] + read_log[sample, u, bin_index]
                        logs[p] = lg
                        w_sum = 0.0
                        for c in range(n_classes):
                            w_sum += weight_c[p, c]
                        if w_sum > 0.0 and lg > top:
                            top = lg
                    has_top = math.isfinite(top)
                    for p in range(n_pairs):
                        if has_top and math.isfinite(logs[p]) and logs[p] <= top:
                            e = math.exp(logs[p] - top)
                            for c in range(n_classes):
                                weight_c[p, c] *= e
                        else:
                            for c in range(n_classes):
                                weight_c[p, c] = 0.0
                for z1 in range(n):
                    # track 1's parts: contract track 2 first (stage row (z1, y2))
                    _transposed_sum_classes(weight_flat, z1 * n * n_classes, n_classes, stage_flat, z1 * n * n_classes,
                                            labels, fids, error_of, capable, stay, move, efid, estat, class_total,
                                            class_label)
                if need_stats:
                    edge_base = edge_local * n_pairs * n_classes
                    changes = 0.0
                    stays_background = 0.0
                    run_starts = 0.0
                    run_ends = 0.0
                    keep_faithful = 0.0
                    keep_error = 0.0
                    enter_error = 0.0
                    enter_faithful = 0.0
                    for y2 in range(n):
                        c1, ee1, ef1, rs1, re1, kf1, ke1, sb1 = _transposed_parts_fused(
                            stage_flat, y2 * n_classes, n * n_classes,
                            seg_fwd_flat, edge_base + y2 * n_classes, n * n_classes,
                            new_bwd_flat, y2 * n_classes, n * n_classes, write_back,
                            labels, fids, error_of, capable, stay, move, efid, estat, class_sums, class_scratch,
                        )
                        changes += c1
                        stays_background += sb1
                        enter_error += ee1
                        enter_faithful += ef1
                        run_starts += rs1
                        run_ends += re1
                        keep_faithful += kf1
                        keep_error += ke1
                    if not sym:
                        for z2 in range(n):
                            # track 2's parts: contract track 1 first (stage row (z2, y1))
                            _transposed_sum_classes(weight_flat, z2 * n_classes, n * n_classes, stage_flat,
                                                    z2 * n * n_classes, labels, fids, error_of, capable, stay, move,
                                                    efid, estat, class_total, class_label)
                        for y1 in range(n):
                            c2, ee2, ef2, rs2, re2, kf2, ke2, sb2 = _transposed_parts_fused(
                                stage_flat, y1 * n_classes, n * n_classes,
                                seg_fwd_flat, edge_base + y1 * n * n_classes, n_classes,
                                new_bwd_flat, no_offset, no_offset, skip_back,
                                labels, fids, error_of, capable, stay, move, efid, estat, class_sums, class_scratch,
                            )
                            changes += c2
                            stays_background += sb2
                            enter_error += ee2
                            enter_faithful += ef2
                            run_starts += rs2
                            run_ends += re2
                            keep_faithful += kf2
                            keep_error += ke2
                    norm = 0.0
                    bg_at_edge = 0.0
                    for p in range(n_pairs):
                        acc = 0.0
                        for c in range(n_classes):
                            acc += seg_fwd[edge_local, p, c] * new_backward[p, c]
                        norm += acc
                        if labels[p // n] == background:
                            bg_at_edge += acc
                        if labels[p % n] == background:
                            bg_at_edge += acc
                    if norm > 0.0:
                        stat_scale = (2.0 if sym else 1.0) / norm
                        label_changes[sample, edge] = changes * stat_scale
                        background_stays[sample, edge] = stays_background * stat_scale
                        background_bins[sample, edge] = bg_at_edge / norm
                        starts[sample, edge] = run_starts * stat_scale
                        ends[sample, edge] = run_ends * stat_scale
                        kept_faithful[sample, edge] = keep_faithful * stat_scale
                        kept_error[sample, edge] = keep_error * stat_scale
                        into_error[sample] += enter_error * stat_scale
                        into_faithful[sample] += enter_faithful * stat_scale
                else:
                    for y2 in range(n):
                        _transposed_sum_classes(stage_flat, y2 * n_classes, n * n_classes, class_out, no_offset,
                                                labels, fids, error_of, capable, stay, move, efid, estat, class_total,
                                                class_label)
                        for y1 in range(n):
                            for c in range(n_classes):
                                new_backward[y1 * n + y2, c] = class_out[y1 * n_classes + c]
                scale = 0.0
                for p in range(n_pairs):
                    for c in range(n_classes):
                        scale += new_backward[p, c]
                if scale > 0.0:
                    inv_scale = 1.0 / scale
                    for p in range(n_pairs):
                        for c in range(n_classes):
                            backward[p, c] = new_backward[p, c] * inv_scale
                else:
                    for p in range(n_pairs):
                        for c in range(n_classes):
                            backward[p, c] = 0.0
    return (label_changes, starts, ends, kept_faithful, kept_error, into_error, into_faithful, first_error,
            first_faithful, log_likelihood, faithful_mass, bin_log_likelihood, background_stays, background_bins)


@kernel(overloads=_OVERLOADS["_log_transition"], cache=True, inline="always", nogil=True)
def _log_transition(y, z, labels, fids, capable, log_stay, log_move, fidelity, stationary, transpose):
    """log T(y -> z) of one track (log T(z -> y) with ``transpose``), as fidelity._max_stage scores it; ``log_stay``[L]
    and ``log_move``[L] the logs of staying on label L and of moving into it."""
    if labels[y] == labels[z]:
        if capable[labels[z]]:
            return log_stay[labels[z]] + (fidelity[fids[z], fids[y]] if transpose else fidelity[fids[y], fids[z]])
        return log_stay[labels[z]] if (fids[z] == 0 and fids[y] == 0) else -np.inf
    if transpose:
        source = y  # the mirrored chain's source is the original destination
        if capable[labels[source]]:
            return log_move[labels[source]] + stationary[fids[source]]
        return log_move[labels[source]] if fids[source] == 0 else -np.inf
    if capable[labels[z]]:
        return log_move[labels[z]] + stationary[fids[z]]
    return log_move[labels[z]] if fids[z] == 0 else -np.inf


@kernel(overloads=_OVERLOADS["_edge_log_t"], cache=True, inline="always", nogil=True)
def _edge_log_t(y, z, labels, move_vec, stay_self, stay_flip, reverse):
    """O(1) log transition log T(y -> z) (or log T(z -> y) when reverse) from rank-1+diagonal vectors."""
    if y == z:
        return stay_self[z]
    if labels[y] == labels[z]:
        return stay_flip[z]
    return move_vec[y] if reverse else move_vec[z]


@kernel(overloads=_OVERLOADS["_max_stage_t0_fast"], cache=True, nogil=True)
def _max_stage_t0_fast(values, labels, other_of, move_vec, stay_self, stay_flip, reverse,
                       adjusted, out_value, out_index, out_second):
    """Exact O(n) tie=0 one-track Viterbi stage plus tight upper bound ``out_second`` on any non-winning predecessor.

    Matches fidelity._max_stage(..., tie=0.0) on all finite and -inf/NaN inputs while avoiding 3 extra scans and
    providing ``out_second`` for the O(1) runner-up tie guard in _read_viterbi_kernel.
    """
    n = len(values)
    for y in range(n):
        v = values[y]
        adjusted[y] = (v + move_vec[y]) if reverse else v
    best1 = -np.inf
    best1_idx = -1
    best1_label = -1
    best2_any = -np.inf
    for rank in range(n):
        y = n - 1 - rank if reverse else rank
        adj = adjusted[y]
        if adj > best1:
            best2_any = best1
            best1 = adj
            best1_idx = y
            best1_label = labels[y]
        elif adj > best2_any:
            best2_any = adj
    other1 = -np.inf
    other1_idx = -1
    other2 = -np.inf
    if best1_idx >= 0:
        for rank in range(n):
            y = n - 1 - rank if reverse else rank
            if labels[y] == best1_label:
                continue
            adj = adjusted[y]
            if adj > other1:
                other2 = other1
                other1 = adj
                other1_idx = y
            elif adj > other2:
                other2 = adj
    for z in range(n):
        top = -np.inf
        top_idx = z
        runner = -np.inf
        stay_val = values[z] + stay_self[z]
        if stay_val > top:
            top = stay_val
            top_idx = z
        other = other_of[z]
        if other >= 0:
            flip_val = values[other] + stay_flip[z]
            if flip_val > top:
                runner = top
                top = flip_val
                top_idx = other
            elif flip_val > runner:
                runner = flip_val
        if labels[z] != best1_label:
            src = best1_idx
            c1 = best1
            c2 = best2_any
        else:
            src = other1_idx
            c1 = other1
            c2 = other2
        if src >= 0 and c1 > -np.inf:
            add = 0.0 if reverse else move_vec[z]
            chg1 = c1 + add
            chg2 = (c2 + add) if c2 > -np.inf else -np.inf
            if chg1 > top:
                runner = top if top > chg2 else chg2
                top = chg1
                top_idx = src
            else:
                if chg1 > runner:
                    runner = chg1
        out_value[z] = top
        out_index[z] = top_idx
        out_second[z] = runner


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
    paths = _read_viterbi_kernel(*args[:-1], direction, np.ascontiguousarray(bypass, dtype=np.bool_), np.int64(stride))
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


@kernel(overloads=_OVERLOADS["_read_viterbi_kernel"], cache=True, parallel=True, nogil=True)
def _read_viterbi_kernel(emissions, read, read_log, pair_unordered, pair_swap, perm, read_init, labels, fids,
                         error_of, capable, initial, track, fidelity_edges, share, tie, direction, bypass,
                         checkpoint_stride):
    """Build rank-1+diagonal edge transition vectors, then search over sample and direction in one team."""
    samples, em_width, bins = emissions.shape
    n = len(labels)
    pairs = n * n
    n_labels = len(capable)
    n_unordered = read_log.shape[1]
    directions = 2 if direction == 2 else 1
    result = np.empty((directions, samples, 2, bins), dtype=np.int32)
    # M-B10: early guard before reading edges or indexing bin 0 on empty components.
    if bins == 0 or samples == 0:
        return result
    background = n_labels - 1
    em_compact = em_width != pairs
    em_idx = np.empty(pairs, dtype=np.int64)
    if em_compact:
        em_label = np.empty(n, dtype=np.int64)
        for z in range(n):
            em_label[z] = background if fids[z] == 1 else labels[z]
        for z1 in range(n):
            e1 = em_label[z1] * n_labels
            base = z1 * n
            for z2 in range(n):
                em_idx[base + z2] = e1 + em_label[z2]
    else:
        for p in range(pairs):
            em_idx[p] = p
    other_of = np.empty(n, dtype=np.int64)
    for z in range(n):
        other = error_of[labels[z]] if fids[z] == 0 else labels[z]
        other_of[z] = other if (other >= 0 and other != z) else -1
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

    # Compact rank-1+diagonal log transition vectors (saves ~238 MB vs dense [D, E, n, n] at K=30 B=4000).
    stationary = np.empty(2)
    stationary[0] = math.log1p(-share)
    stationary[1] = math.log(share)
    edges = track.shape[0]
    move_vec_all = np.empty((edges, n))
    stay_self_all = np.empty((edges, n))
    stay_flip_all = np.empty((directions, edges, n))
    for edge in prange(edges):
        log_stay_e = np.empty(n_labels)
        log_move_e = np.empty(n_labels)
        for label in range(n_labels):
            stay_p, move_p = track[edge, 0, label], track[edge, 1, label]
            log_stay_e[label] = math.log(stay_p) if stay_p > 0.0 else -np.inf
            log_move_e[label] = math.log(move_p) if move_p > 0.0 else -np.inf
        log_fid_e = np.empty((2, 2))
        for i in range(2):
            for j in range(2):
                value = fidelity_edges[edge, i, j]
                log_fid_e[i, j] = math.log(value) if value > 0.0 else -np.inf
        for z in range(n):
            lz = labels[z]
            fz = fids[z]
            if capable[lz]:
                move_vec_all[edge, z] = log_move_e[lz] + stationary[fz]
            else:
                move_vec_all[edge, z] = log_move_e[lz] if fz == 0 else -np.inf
            stay_self_all[edge, z] = _log_transition(
                z, z, labels, fids, capable, log_stay_e, log_move_e, log_fid_e, stationary, np.bool_(False)
            )
            o = other_of[z]
            for d in range(directions):
                rev_d = np.bool_(bool(d if directions == 2 else (direction != 0)))
                if o >= 0:
                    stay_flip_all[d, edge, z] = _log_transition(
                        o, z, labels, fids, capable, log_stay_e, log_move_e, log_fid_e, stationary, rev_d
                    )
                else:
                    stay_flip_all[d, edge, z] = -np.inf

    for task in prange(samples * directions):
        d, sample = task // samples, task % samples
        reverse = bool(d if directions == 2 else (direction != 0))
        rev_flag = np.bool_(reverse)
        original_order = (direction == 2 and reverse) or (direction == 3)
        # A bypassed row's action and entry law are supported only on the fixed class zero.
        # Decode it with the scalar tie policy even when the batch stores a wider class axis.
        bypassed = bypass.size > 0 and bypass[sample]
        width = 1 if bypassed else read_init.shape[1]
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

        # At width one the suffix cannot affect the predecessor. Larger states retain prefixes via optional
        # sqrt(B) checkpointing (replayed cheaply from uint16 parents without re-running DP).
        n_hist = bins - 1 if width > 1 and bins > 1 else 0
        stride = checkpoint_stride if (width > 1 and checkpoint_stride > 1 and n_hist > 2) else np.int64(1)
        use_ckpt = width > 1 and stride > 1
        n_ckpts = (n_hist + stride - 1) // stride if use_ckpt else np.int64(0)
        seg_alloc = stride if use_ckpt else n_hist
        seg_hist = np.empty((seg_alloc, pairs, width))
        seg_pref = np.empty((seg_alloc, pairs))
        ckpt_vec = np.empty((n_ckpts, pairs, width))
        ckpt_prev = np.empty((n_ckpts, pairs))
        ckpt_live = np.empty((n_ckpts, pairs), dtype=np.bool_)
        live = np.empty(pairs, dtype=np.bool_)
        new_live = np.empty_like(live)
        for p in range(pairs):
            live[p] = previous[p] > -1e299
        parents = np.empty((bins, pairs), dtype=np.uint16)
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
        # B-197: vector[p] is normalized to sum == 1.0 by _normalize_history, so log(sum(vector[p])) == 0
        # and feature[1] == feature[0] == previous[p]; keep width + 1 distinct features (previous + per-class).
        n_features = width + 1 if width > 1 else 1
        leaders = np.empty((width + 1, pairs), dtype=np.int64)
        peaks = np.empty((width + 1, pairs))
        feature = np.empty((width + 1, pairs))
        active_class = np.zeros(width, dtype=np.bool_)
        candidates = np.empty(width + 3, dtype=np.int64)
        scores = np.empty(width + 3)
        masses = np.empty(width + 3)
        h = np.empty(width)
        boundary[:] = 1.0

        for step in range(1, bins):
            # A22-B1: NaN-safe finite max guard prevents -inf - (-inf) = NaN poisoning.
            p_max = -np.inf
            for p in range(pairs):
                if previous[p] > p_max:
                    p_max = previous[p]
            if math.isfinite(p_max):
                for p in range(pairs):
                    previous[p] -= p_max
            if width > 1:
                k = step - 1
                if use_ckpt:
                    if k % stride == 0:
                        ci = k // stride
                        ckpt_vec[ci] = vector
                        ckpt_prev[ci] = previous
                        ckpt_live[ci] = live
                else:
                    seg_hist[k] = vector
                    for p in range(pairs):
                        seg_pref[k, p] = previous[p] if live[p] else -np.inf
            read_bin = bins - 1 - step if reverse else step
            last = step == bins - 1
            if reverse and last:
                boundary[:] = entry
            edge = bins - 1 - step if original_order else step - 1
            move_v = move_vec_all[edge]
            stay_s = stay_self_all[edge]
            stay_f = stay_flip_all[d, edge]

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

            # Two linear one-track maxima for each active distinct feature.
            for f in range(n_features):
                if f > 0 and not active_class[f - 1]:
                    for p in range(pairs):
                        peaks[f, p] = -np.inf
                        leaders[f, p] = -1
                    continue
                for y2 in range(n):
                    for y1 in range(n):
                        column[y1] = feature[f, y1 * n + y2]
                    _max_stage_t0_fast(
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
                    _max_stage_t0_fast(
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
                            if y2 >= 0:
                                sc2 = scalar_col_second[z1, y2]
                                if sc2 > -np.inf:
                                    alt_r = sc2 + _edge_log_t(y2, z2, labels, move_v, stay_s, stay_f, rev_flag)
                                    if alt_r > r_val:
                                        r_val = alt_r
                            scalar_runner[p] = r_val

            # Precompute the bin action on ``boundary`` once per unordered label pair u (U << n^2 track pairs).
            # When boundary is constant ones, swapping homologues simply permutes h by perm.
            sym_boundary = not (reverse and last)
            for u in range(n_unordered):
                apply_bin(read, sample, u, read_bin, False, perm, boundary, h_cache[u, 0], work, not reverse)
                if sym_boundary:
                    for c in range(width):
                        h_cache[u, 1, c] = h_cache[u, 0, perm[c]]
                else:
                    apply_bin(read, sample, u, read_bin, True, perm, boundary, h_cache[u, 1], work, not reverse)

            last_u = np.int64(-1)
            last_sw = np.int64(-1)
            last_par = np.int64(-1)
            last_p = np.int64(-1)
            em_step_bin = read_bin if original_order else step
            for p in range(pairs):
                z1, z2 = p // n, p % n
                u = pair_unordered[p]
                sw = 1 if pair_swap[p] else 0
                hc = h_cache[u, sw]
                lead0 = leaders[0, p]
                scalar = lead0 if lead0 >= 0 else p
                floor = peaks[0, p] - tie
                # A22-P5 + A22-B2: skip O(n^2) tie scan when unique winner leads runner-up by > tie;
                # when scanning, match _max_stage left-associativity and break outer loop only when found.
                if math.isfinite(floor) and scalar_runner[p] >= floor:
                    found = False
                    for j in range(n):
                        y2 = preference[z2, j]
                        t2 = _edge_log_t(y2, z2, labels, move_v, stay_s, stay_f, rev_flag)
                        if scalar_columns[z1, y2] + t2 >= floor:
                            for i in range(n):
                                y1 = preference[z1, i]
                                y = y1 * n + y2
                                t1 = _edge_log_t(y1, z1, labels, move_v, stay_s, stay_f, rev_flag)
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
                    t1 = _edge_log_t(y // n, z1, labels, move_v, stay_s, stay_f, rev_flag)
                    t2 = _edge_log_t(y % n, z2, labels, move_v, stay_s, stay_f, rev_flag)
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
                parents[step, p] = np.uint16(parent)
                current[p] = scores[chosen] + emissions[sample, em_idx[p], em_step_bin] + read_log[sample, u, read_bin]
                new_live[p] = live[parent] and masses[chosen] > 0.0
                if not last:
                    if u == last_u and sw == last_sw and parent == last_par:
                        for c in range(width):
                            new_vector[p, c] = new_vector[last_p, c]
                    else:
                        apply_bin(read, sample, u, read_bin, pair_swap[p], perm, vector[parent], new_vector[p], work,
                                  reverse)
                        _normalize_history(new_vector[p])
                        last_u = u
                        last_sw = sw
                        last_par = parent
                        last_p = p
            previous, current = current, previous
            vector, new_vector = new_vector, vector
            live, new_live = new_live, live

        if reverse:
            for p in range(pairs):
                previous[p] += initial[p // n] + initial[p % n]
        top = -np.inf
        for p in range(pairs):
            if previous[p] > top:
                top = previous[p]
        state = pairs - 1 if reverse else 0
        if math.isfinite(top):
            for rank in range(pairs):
                p = pairs - 1 - rank if reverse else rank
                if previous[p] >= top - tie:
                    state = p
                    break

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
            incumbent = np.int64(parents[step, state])
            if width > 1:
                k = step - 1
                if use_ckpt:
                    ci = k // stride
                    if ci != loaded_seg:
                        seg_start = ci * stride
                        seg_stop = min(n_hist, seg_start + stride)
                        previous[:] = ckpt_prev[ci]
                        vector[:] = ckpt_vec[ci]
                        live[:] = ckpt_live[ci]
                        seg_hist[0] = vector
                        for p in range(pairs):
                            seg_pref[0, p] = previous[p] if live[p] else -np.inf
                        for rk in range(seg_start + 1, seg_stop):
                            r_step = rk
                            r_bin = bins - 1 - r_step if reverse else r_step
                            r_edge = bins - 1 - r_step if original_order else r_step - 1
                            r_move = move_vec_all[r_edge]
                            r_stay_s = stay_self_all[r_edge]
                            r_stay_f = stay_flip_all[d, r_edge]
                            for u in range(n_unordered):
                                apply_bin(read, sample, u, r_bin, False, perm, boundary, h_cache[u, 0], work,
                                          not reverse)
                                for c in range(width):
                                    h_cache[u, 1, c] = h_cache[u, 0, perm[c]]
                            r_em_bin = r_bin if original_order else r_step
                            for p in range(pairs):
                                rz1, rz2 = p // n, p % n
                                u = pair_unordered[p]
                                sw = 1 if pair_swap[p] else 0
                                r_par = np.int64(parents[r_step, p])
                                r_mass = _dot(vector[r_par], h_cache[u, sw])
                                rt1 = _edge_log_t(r_par // n, rz1, labels, r_move, r_stay_s, r_stay_f, rev_flag)
                                rt2 = _edge_log_t(r_par % n, rz2, labels, r_move, r_stay_s, r_stay_f, rev_flag)
                                r_score = (previous[r_par] + rt1) + rt2 + _log_read_mass(r_mass)
                                current[p] = (
                                    r_score + emissions[sample, em_idx[p], r_em_bin] + read_log[sample, u, r_bin]
                                )
                                new_live[p] = live[r_par] and r_mass > 0.0
                                apply_bin(read, sample, u, r_bin, pair_swap[p], perm, vector[r_par], new_vector[p],
                                          work, reverse)
                                _normalize_history(new_vector[p])
                            previous, current = current, previous
                            vector, new_vector = new_vector, vector
                            live, new_live = new_live, live
                            r_max = -np.inf
                            for p in range(pairs):
                                if previous[p] > r_max:
                                    r_max = previous[p]
                            if math.isfinite(r_max):
                                for p in range(pairs):
                                    previous[p] -= r_max
                            seg_hist[rk - seg_start] = vector
                            for p in range(pairs):
                                seg_pref[rk - seg_start, p] = previous[p] if live[p] else -np.inf
                        loaded_seg = ci
                    h_idx = k - ci * stride
                else:
                    h_idx = k
                u = pair_unordered[state]
                read_bin = bins - 1 - step if reverse else step
                apply_bin(read, sample, u, read_bin, pair_swap[state], perm, suffix, h, work,
                          not reverse)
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
                move_v = move_vec_all[edge]
                stay_s = stay_self_all[edge]
                stay_f = stay_flip_all[d, edge]
                peak = -np.inf
                for y in range(pairs):
                    mass = _dot(seg_hist[h_idx, y], suffix)
                    score = -np.inf
                    if mass > 0.0:
                        t1 = _edge_log_t(y // n, z1, labels, move_v, stay_s, stay_f, rev_flag)
                        t2 = _edge_log_t(y % n, z2, labels, move_v, stay_s, stay_f, rev_flag)
                        score = (seg_pref[h_idx, y] + t1) + t2 + math.log(mass)
                    splice_scores[y] = score
                    if score > peak:
                        peak = score
                if math.isfinite(peak) and splice_scores[incumbent] < peak - tie:
                    rank = 0
                    while rank < pairs:
                        y = preference[z1, rank % n] * n + preference[z2, rank // n]
                        if splice_scores[y] >= peak - tie:
                            incumbent = y
                            break
                        rank += 1
            state = incumbent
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
