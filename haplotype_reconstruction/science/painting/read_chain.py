"""Copying-chain statistics and path search with the read class carried across bins.

Copying and fidelity contract the two track axes separately for each read class. The read operator acts on the
class axis of each destination track pair. Its gauge is restored before comparisons or summation across pairs.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange, types

from ...core.kernels import kernel
from .fidelity import _max_stage
from .read_operator import apply_bin

__all__ = [
    "CHECKPOINT_TARGET_BYTES",
    "forward_checkpoint_stride",
    "viterbi_checkpoint_stride",
    "working_set_bytes",
    "read_chain_kernel",
    "read_viterbi_kernel",
    "track_pair_maps",
]

# Per-thread target cap for forward/history tables before activating sqrt(B) segment checkpointing.
# Small/medium components (<= 32 MiB/thread) keep stride=1 with zero recomputation; K=30 B=4000 drops
# from 714-893 MiB/thread (~23-29 GiB across 32 threads) to ~23-56 MiB/thread (~0.7-1.8 GiB).
CHECKPOINT_TARGET_BYTES = 32 << 20


def forward_checkpoint_stride(n_bins: int, n_pairs: int, n_classes: int) -> int:
    """Checkpoint stride for _read_chain_kernel's forward table (1 = uncheckpointed)."""
    if n_bins <= 2 or n_bins * n_pairs * n_classes * 8 <= CHECKPOINT_TARGET_BYTES:
        return 1
    return max(2, math.isqrt(n_bins - 1) + 1)


def viterbi_checkpoint_stride(n_bins: int, n_pairs: int, width: int) -> int:
    """Checkpoint stride for _read_viterbi_kernel's (history, prefixes) tables (1 = uncheckpointed)."""
    n_hist = max(0, n_bins - 1)
    if width <= 1 or n_hist <= 2 or n_hist * n_pairs * (width + 1) * 8 <= CHECKPOINT_TARGET_BYTES:
        return 1
    return max(2, math.isqrt(n_hist - 1) + 1)


def working_set_bytes(n_track: int, n_bins: int, width: int, *, search: bool = True) -> int:
    """Actual per-thread working-set bytes of _read_chain_kernel (search=False) or one direction of
    _read_viterbi_kernel (search=True), accounting for checkpointed segments and uint16 backpointers."""
    n_pairs = n_track * n_track
    if not search:
        stride = forward_checkpoint_stride(n_bins, n_pairs, width)
        stored = n_bins if stride == 1 else ((n_bins + stride - 1) // stride + stride + 1)
        fwd_bytes = stored * n_pairs * width * 8
        scratch = (7 * n_pairs * width + 2 * n_pairs) * 8
        return int(fwd_bytes + scratch)
    parents_bytes = n_bins * n_pairs * 2  # uint16 backpointers
    n_hist = max(0, n_bins - 1)
    if width > 1 and n_hist > 0:
        stride = viterbi_checkpoint_stride(n_bins, n_pairs, width)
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

_I1 = types.Array(types.int64, 1, "C")
_I1R = types.Array(types.int64, 1, "C", readonly=True)
_B1 = types.Array(types.boolean, 1, "C")
_F1 = types.Array(types.float64, 1, "C")
_F2 = types.Array(types.float64, 2, "C")
_F3 = types.Array(types.float64, 3, "C")
_M5 = types.Array(types.float32, 5, "C")
_READ = (_F3, _I1, _B1, _I1, _F2, _I1R, _I1R, _I1R, _I1, _F1)    # emissions ... initial, without matrix and scale
_OVERLOADS = {
    "_read_forward_step": (
        (
            _F1, types.int64, _F2, _F3, _M5, _F3, types.int64, types.int64,
            _I1, _B1, _I1, _I1R, _I1R, _I1R, _I1, _F1, _F1, _F2, _F1,
            _F1, _F2, _F1, _F1, _F2, _F1, _F2,
        ),
    ),
    "_read_chain_kernel": (
        (_READ[0], _M5, _F3, *_READ[1:], _F3, _F3, types.float64, _B1, types.boolean, types.boolean, types.boolean, types.boolean, types.boolean, types.int64),
    ),
    "_log_transition": (
        (types.int64, types.int64, _I1R, _I1R, _I1, _F1, _F1, _F2, _F1, types.boolean),
    ),
    "_read_viterbi_kernel": (
        (_READ[0], _M5, _F3, *_READ[1:], _F3, _F3, types.float64, types.float64, types.int64, _B1, types.int64),
    ),
    "_sum_stage_x": ((_F1, _I1R, _I1R, _I1R, _I1, _F1, _F1, _F2, _F1, _F1, _F1),),
    "_transposed_sum_x": ((_F1, _I1R, _I1R, _I1R, _I1, _F1, _F1, _F2, _F1, _F1, _F1),),
    "_transposed_parts_x": ((_F1, _I1R, _I1R, _I1R, _I1, _F1, _F1, _F2, _F1, _F2, _F1, _F1, _F1,
                             _F1, _F1, _F1, _F1),),
    # Every class at once (flat row views with offsets and strides): _read_chain_kernel's copying contractions.
    "_sum_stage_classes": ((_F1, types.int64, types.int64, _F1, types.int64, _I1R, _I1R, _I1R, _I1, _F1,
                            _F1, _F2, _F1, _F1, _F2),),
    "_transposed_sum_classes": ((_F1, types.int64, types.int64, _F1, types.int64, _I1R, _I1R, _I1R, _I1,
                                 _F1, _F1, _F2, _F1, _F1, _F2),),
    "_transposed_parts_fused": ((_F1, types.int64, types.int64, _F1, types.int64, types.int64, _F1, types.int64,
                                 types.int64, types.boolean, _I1R, _I1R, _I1R, _I1, _F1, _F1,
                                 _F2, _F1, _F2, _F3),),
}


@kernel(overloads=_OVERLOADS["_sum_stage_x"], cache=True, inline="always", nogil=True)
def _sum_stage_x(values, labels, fids, error_of, capable, stay, move, efid, estat, per_label, out):
    """fidelity._sum_stage_probabilities' contraction with its per-label work array supplied (``stay``[L], ``move``[L]
    the probabilities of keeping label L and of resetting onto it; ``efid`` the panel-error chain's transition,
    ``estat`` its stationary law): the per-class reference of _sum_stage_classes."""
    n = len(values)
    total = 0.0
    per_label[:] = 0.0
    for y in range(n):
        total += values[y]
        per_label[labels[y]] += values[y]
    for z in range(n):
        label = labels[z]
        fid = fids[z]
        if capable[label]:
            faithful = values[label]
            error = values[error_of[label]]
            same = stay[label] * (faithful * efid[0, fid] + error * efid[1, fid])
            moved = move[label] * (total - per_label[label]) * estat[fid]
        else:
            same = stay[label] * values[label] if fid == 0 else 0.0
            moved = move[label] * (total - per_label[label]) if fid == 0 else 0.0
        out[z] = same + moved


@kernel(overloads=_OVERLOADS["_transposed_parts_x"], cache=True, inline="always", nogil=True)
def _transposed_parts_x(values, labels, fids, error_of, capable, stay, move, efid, estat, scratch, total, moved,
                        started, ended, kept, moved_error, moved_faithful):
    """fidelity._transposed_parts_probabilities' contraction with its three per-label work arrays supplied
    (``scratch`` [3, labels]; arguments as _sum_stage_x): the per-class reference of _transposed_parts_fused."""
    n = len(values)
    weighted = 0.0  # sum_z pi(z) values[z]
    weighted_error = 0.0  # the same over anchored labels' error states
    weighted_faithful = 0.0  # and over anchored labels' faithful states
    scratch[:, :] = 0.0
    for z in range(n):
        label = labels[z]
        if capable[label]:
            value = move[label] * estat[fids[z]] * values[z]
            if fids[z] == 1:
                weighted_error += value
                scratch[1, label] += value
            else:
                weighted_faithful += value
                scratch[2, label] += value
        else:
            value = move[label] * values[z] if fids[z] == 0 else 0.0
        weighted += value
        scratch[0, label] += value
    for y in range(n):
        label = labels[y]
        fid = fids[y]
        moved[y] = weighted - scratch[0, label]
        moved_error[y] = weighted_error - scratch[1, label]
        moved_faithful[y] = weighted_faithful - scratch[2, label]
        started[y] = 0.0
        ended[y] = 0.0
        kept[y] = 0.0
        if capable[label]:
            faithful = values[label]
            error = values[error_of[label]]
            keep = stay[label] * efid[fid, fid] * (faithful if fid == 0 else error)
            flip = stay[label] * efid[fid, 1 - fid] * (error if fid == 0 else faithful)
            if fid == 0:
                started[y] = flip
            else:
                ended[y] = flip
            kept[y] = keep
            total[y] = moved[y] + keep + flip
        else:
            total[y] = moved[y] + stay[label] * values[label]


@kernel(overloads=_OVERLOADS["_transposed_sum_x"], cache=True, inline="always", nogil=True)
def _transposed_sum_x(values, labels, fids, error_of, capable, stay, move, efid, estat, per_label, out):
    """Adjoint copying contraction when only the total message is consumed."""
    weighted = 0.0
    per_label[:] = 0.0
    for z in range(len(values)):
        label, fid = labels[z], fids[z]
        value = move[label] * (estat[fid] * values[z] if capable[label] else values[z])
        weighted += value
        per_label[label] += value
    for y in range(len(values)):
        label, fid = labels[y], fids[y]
        moved = weighted - per_label[label]
        if capable[label]:
            faithful, error = values[label], values[error_of[label]]
            keep = stay[label] * efid[fid, fid] * (faithful if fid == 0 else error)
            flip = stay[label] * efid[fid, 1 - fid] * (error if fid == 0 else faithful)
            out[y] = moved + keep + flip
        else:
            out[y] = moved + stay[label] * values[label]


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


@kernel(overloads=_OVERLOADS["_read_forward_step"], cache=True, inline="always", nogil=True)
def _read_forward_step(
    prev_flat, prev_offset, dst_row,
    emissions, read, read_log, sample, bin_index,
    pair_unordered, pair_swap, perm,
    labels, fids, error_of, capable,
    stay, move, efid, estat,
    stage_flat, pre, pre_flat, logs, transfer_work, class_total, class_label,
):
    """Single forward transition+emission step into ``dst_row`` [P, C], returning the bin log-normaliser.

    Preserves all B-063 row_sum > 0, has_top = isfinite(top), logs[p] <= top, and scale > 0 guards bit-for-bit
    across both the primary forward sweep and checkpointed segment replays.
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
    for p in range(n_pairs):
        u = pair_unordered[p]
        apply_bin(read, sample, u, bin_index, pair_swap[p], perm, pre[p], dst_row[p], transfer_work, False)
        lg = emissions[sample, p, bin_index] + read_log[sample, u, bin_index]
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
        for p in range(n_pairs):
            for j in range(n_classes):
                dst_row[p, j] /= scale
    else:
        term = -np.inf
    return term


# Bins in one direction share a recurrent message across track pairs. A wider retained batch allows independent
# sample recurrences to fill the team without per-bin barriers or an additional traversal of the history.
def read_chain_kernel(*args, need_stats=True, checkpoint_stride=None):
    emissions = args[0]
    read_init = args[6]
    stride = (
        forward_checkpoint_stride(emissions.shape[2], emissions.shape[1], read_init.shape[1])
        if checkpoint_stride is None
        else max(1, int(checkpoint_stride))
    )
    return _read_chain_kernel(*args, bool(need_stats), np.int64(stride))


@kernel(overloads=_OVERLOADS["_read_chain_kernel"], cache=True, parallel=True, nogil=True)
def _read_chain_kernel(emissions, read, read_log, pair_unordered, pair_swap, perm, read_init, labels, fids, error_of,
                      capable, initial, transition, fidelity_edges, share, eligible, want_masses, emission_masses,
                      label_masses, bin_likelihood, need_stats, checkpoint_stride):
    """As fidelity._chain_kernel (same outputs), with the read classes carried. emissions [N, P, B] log scalar bin
    emissions of the track pairs (fidelity.structured_emissions of the tempered emissions); read [N, U, B, C, C] and
    read_log [N, U, B] the read matrices and their log scales per unordered LABEL pair; pair_unordered [P] / pair_swap
    [P] the unordered label pair of each track pair and whether its labels are in descending order; perm [C] the
    homologue swap of the classes; read_init [N, C] the class law at the component's first selected site."""
    n_samples, n_pairs, n_bins = emissions.shape
    n = len(labels)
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
    faithful_mass = np.zeros(
        (n_samples if want_masses or emission_masses else 0, n_labels * n_labels * (int(want_masses) + int(label_masses) + int(emission_masses)), n_bins)
    )
    bin_log_likelihood = np.zeros((n_samples if bin_likelihood else 0, n_bins))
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
    need_backward = need_stats or want_masses or emission_masses
    stride = checkpoint_stride if (need_backward and checkpoint_stride > 1 and n_bins > 2) else np.int64(1)
    use_ckpt = need_backward and stride > 1
    n_ckpts = (n_bins + stride - 1) // stride if use_ckpt else np.int64(0)
    seg_alloc = (stride + 1 if use_ckpt else n_bins) if need_backward else np.int64(1)
    need_rolling = use_ckpt or not need_backward
    for sample in prange(n_samples):
        if not eligible[sample] or n_bins == 0:
            continue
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
        for p in range(n_pairs):
            u = pair_unordered[p]
            apply_bin(read, sample, u, 0, pair_swap[p], perm, read_init[sample], seg_fwd[0, p], transfer_work, False)
            lg = emissions[sample, p, 0] + read_log[sample, u, 0] + initial[p // n] + initial[p % n]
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
            for p in range(n_pairs):
                for j in range(n_classes):
                    seg_fwd[0, p, j] /= scale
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
                    emissions, read, read_log, sample_i64, np.int64(bin_index),
                    pair_unordered, pair_swap, perm,
                    labels, fids, error_of, capable,
                    stays[bin_index - 1], moves[bin_index - 1], efids[bin_index - 1], estat,
                    stage_flat, pre, pre_flat, logs, transfer_work, class_total, class_label,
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
                    emissions, read, read_log, sample_i64, np.int64(bin_index),
                    pair_unordered, pair_swap, perm,
                    labels, fids, error_of, capable,
                    stays[bin_index - 1], moves[bin_index - 1], efids[bin_index - 1], estat,
                    stage_flat, pre, pre_flat, logs, transfer_work, class_total, class_label,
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
                        emissions, read, read_log, sample_i64, np.int64(b),
                        pair_unordered, pair_swap, perm,
                        labels, fids, error_of, capable,
                        stays[b - 1], moves[b - 1], efids[b - 1], estat,
                        stage_flat, pre, pre_flat, logs, transfer_work, class_total, class_label,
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
                    or want_masses
                    or emission_masses
                ):
                    total = 0.0
                    for p in range(n_pairs):
                        acc = 0.0
                        for c in range(n_classes):
                            acc += seg_fwd[bin_local, p, c] * backward[p, c]
                        mass_of[p] = acc
                        total += acc
                    if total > 0.0:
                        if bin_index == n_bins - 1 and need_stats:
                            bg_last = 0.0
                            for p in range(n_pairs):
                                if labels[p // n] == background:
                                    bg_last += mass_of[p]
                                if labels[p % n] == background:
                                    bg_last += mass_of[p]
                            background_bins[sample, bin_index] = bg_last / total
                        if bin_index == 0 and need_stats:
                            for p in range(n_pairs):
                                mass = mass_of[p] / total
                                for track_state in (p // n, p % n):
                                    if capable[labels[track_state]]:
                                        if fids[track_state] == 1:
                                            first_error[sample] += mass
                                        else:
                                            first_faithful[sample] += mass
                        if want_masses or emission_masses:
                            for p in range(n_pairs):
                                mass = mass_of[p] / total
                                first, second = p // n, p % n
                                pair = labels[first] * n_labels + labels[second]
                                if want_masses and fids[first] == 0 and fids[second] == 0:
                                    faithful_mass[sample, pair, bin_index] += mass
                                if label_masses:
                                    faithful_mass[sample, n_labels * n_labels + pair, bin_index] += mass
                                if emission_masses:
                                    i = n_labels - 1 if fids[first] else labels[first]
                                    j = n_labels - 1 if fids[second] else labels[second]
                                    offset = n_labels * n_labels * (int(want_masses) + int(label_masses))
                                    faithful_mass[sample, offset + i * n_labels + j, bin_index] += mass
                if bin_index == 0:
                    continue
                edge = bin_index - 1
                edge_local = edge - seg_base
                stay, move = stays[edge], moves[edge]
                efid = efids[edge]
                top = -np.inf
                for p in range(n_pairs):
                    u = pair_unordered[p]
                    apply_bin(read, sample, u, bin_index, pair_swap[p], perm, backward[p], weight_c[p], transfer_work,
                              True)
                    lg = emissions[sample, p, bin_index] + read_log[sample, u, bin_index]
                    logs[p] = lg
                    w_sum = 0.0
                    for c in range(n_classes):
                        w_sum += weight_c[p, c]
                    if w_sum > 0.0 and lg > top:
                        top = lg
                has_top = math.isfinite(top)
                for p in range(n_pairs):
                    if has_top and logs[p] <= top:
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
                    for z2 in range(n):
                        # track 2's parts: contract track 1 first (stage row (z2, y1))
                        _transposed_sum_classes(weight_flat, z2 * n_classes, n * n_classes, stage_flat, z2 * n * n_classes,
                                                labels, fids, error_of, capable, stay, move, efid, estat, class_total,
                                                class_label)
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
                        label_changes[sample, edge] = changes / norm
                        background_stays[sample, edge] = stays_background / norm
                        background_bins[sample, edge] = bg_at_edge / norm
                        starts[sample, edge] = run_starts / norm
                        ends[sample, edge] = run_ends / norm
                        kept_faithful[sample, edge] = keep_faithful / norm
                        kept_error[sample, edge] = keep_error / norm
                        into_error[sample] += enter_error / norm
                        into_faithful[sample] += enter_faithful / norm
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
                    for p in range(n_pairs):
                        for c in range(n_classes):
                            backward[p, c] = new_backward[p, c] / scale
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


def read_viterbi_kernel(*args, both=False, bypass=None, checkpoint_stride=None):
    """``bypass`` bool[N]: the rows supported on class zero alone (None: no row)."""
    direction = 2 if both else int(args[-1])
    if bypass is None:
        bypass = np.zeros(0, dtype=np.bool_)
    emissions = args[0]
    read_init = args[6]
    if emissions.shape[1] > 65535:
        raise ValueError(f"read_viterbi_kernel uint16 backpointers support <= 65535 track pairs; got {emissions.shape[1]}")
    stride = (
        viterbi_checkpoint_stride(emissions.shape[2], emissions.shape[1], read_init.shape[1])
        if checkpoint_stride is None
        else max(1, int(checkpoint_stride))
    )
    paths = _read_viterbi_kernel(*args[:-1], direction, np.ascontiguousarray(bypass, dtype=np.bool_), np.int64(stride))
    return paths if both else paths[0]


@kernel(overloads=((types.float64,),), cache=True, inline="always", nogil=True)
def _log_read_mass(mass):
    return math.log(mass) if mass > 0.0 else -1e300


@kernel(overloads=((_F1, _F1),), cache=True, inline="always", nogil=True)
def _dot(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


@kernel(overloads=((_F1,),), cache=True, inline="always", nogil=True)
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
    """Build independent edge/pair transition rows, then search over sample and direction in one team."""
    samples, pairs, bins = emissions.shape
    n = len(labels)
    n_labels = len(capable)
    n_unordered = read_log.shape[1]
    directions = 2 if direction == 2 else 1
    result = np.empty((directions, samples, 2, bins), dtype=np.int32)
    preferences = np.empty((directions, n, n), dtype=np.int64)
    rank_tables = np.empty_like(preferences)
    for d in range(directions):
        reverse = bool(d if directions == 2 else direction)
        preference, ranks = preferences[d], rank_tables[d]
        for z in range(n):
            other = error_of[labels[z]] if fids[z] == 0 else labels[z]
            preference[z, 0] = z
            count = 1
            if other >= 0 and other != z:
                preference[z, count] = other
                count += 1
            for rank in range(n):
                y = n - 1 - rank if reverse else rank
                if y != z and y != other:
                    preference[z, count] = y
                    count += 1
            for rank in range(n):
                ranks[z, preference[z, rank]] = rank

    # The transition row is shared by every sample, the forward search, and the suffix splice.
    stationary = np.empty(2)
    stationary[0] = math.log1p(-share)
    stationary[1] = math.log(share)
    # ``track`` float64[E, 2, S]: per edge the stay and move-into probabilities of every label
    edges = track.shape[0]
    log_stays, log_moves = np.empty((edges, n_labels)), np.empty((edges, n_labels))
    for edge in prange(edges):
        for label in range(n_labels):
            stay_p, move_p = track[edge, 0, label], track[edge, 1, label]
            log_stays[edge, label] = math.log(stay_p) if stay_p > 0.0 else -np.inf
            log_moves[edge, label] = math.log(move_p) if move_p > 0.0 else -np.inf
    log_fidelity = np.empty((edges, 2, 2))
    for edge in range(edges):
        for i in range(2):
            for j in range(2):
                value = fidelity_edges[edge, i, j]
                log_fidelity[edge, i, j] = math.log(value) if value > 0.0 else -np.inf
    transitions = np.empty((directions, edges, n, n))
    for task in prange(directions * edges * n):
        d, edge, z = task // (edges * n), (task // n) % edges, task % n
        reverse = bool(d if directions == 2 else direction)
        for y in range(n):
            transitions[d, edge, z, y] = _log_transition(y, z, labels, fids, capable, log_stays[edge],
                                                         log_moves[edge], log_fidelity[edge], stationary, reverse)

    for task in prange(samples * directions):
        d, sample = task // samples, task % samples
        reverse = bool(d if directions == 2 else direction)
        original_order = directions == 2 and reverse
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
            previous[p] = emissions[sample, p, first_emission] + read_log[sample, u, first_bin] + _log_read_mass(mass)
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
        best_sources = np.empty(n, dtype=np.int64)
        first = np.empty((n, n))
        first_source = np.empty((n, n), dtype=np.int64)
        scalar_columns = np.empty((n, n))
        # B-197: vector[p] is normalized to sum == 1.0 by _normalize_history, so log(sum(vector[p])) == 0
        # and feature[1] == feature[0] == previous[p]; keep width + 1 distinct features (previous + per-class).
        n_features = width + 1 if width > 1 else 1
        leaders = np.empty((width + 1, pairs), dtype=np.int64)
        peaks = np.empty((width + 1, pairs))
        feature = np.empty((width + 1, pairs))
        candidates = np.empty(width + 3, dtype=np.int64)
        scores = np.empty(width + 3)
        h = np.empty(width)
        boundary[:] = 1.0

        for step in range(1, bins):
            previous -= np.max(previous)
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
            log_stay, log_move = log_stays[edge], log_moves[edge]
            fidelity = log_fidelity[edge]
            transition = transitions[d, edge]

            for p in range(pairs):
                feature[0, p] = previous[p]
                if width > 1:
                    for c in range(width):
                        mass = vector[p, c]
                        feature[c + 1, p] = previous[p] + (math.log(mass) if mass > 0.0 else -np.inf)

            # Two linear one-track maxima for each distinct feature. Keep the full source pair attaining each maximum.
            for f in range(n_features):
                for y2 in range(n):
                    for y1 in range(n):
                        column[y1] = feature[f, y1 * n + y2]
                    _max_stage(column, labels, fids, error_of, capable, log_stay, log_move, fidelity, stationary,
                               0.0, reverse, reverse, adjusted, best_values, best_sources)
                    for z1 in range(n):
                        first[z1, y2] = best_values[z1]
                        first_source[z1, y2] = best_sources[z1]
                        if f == 0:
                            scalar_columns[z1, y2] = best_values[z1]
                for z1 in range(n):
                    _max_stage(first[z1], labels, fids, error_of, capable, log_stay, log_move, fidelity, stationary,
                               0.0, reverse, reverse, adjusted, best_values, best_sources)
                    for z2 in range(n):
                        p = z1 * n + z2
                        y2 = best_sources[z2]
                        peaks[f, p] = best_values[z2]
                        leaders[f, p] = first_source[z1, y2] * n + y2 if y2 >= 0 else -1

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

            for p in range(pairs):
                z1, z2 = p // n, p % n
                u = pair_unordered[p]
                sw = 1 if pair_swap[p] else 0
                hc = h_cache[u, sw]
                scalar = p
                floor = peaks[0, p] - tie
                if math.isfinite(floor):
                    for j in range(n):
                        y2 = preference[z2, j]
                        if scalar_columns[z1, y2] + transition[z2, y2] >= floor:
                            for i in range(n):
                                y1 = preference[z1, i]
                                y = y1 * n + y2
                                if previous[y] + (transition[z1, y1] + transition[z2, y2]) >= floor:
                                    scalar = y
                                    break
                            break

                candidates[0], candidates[1] = p, scalar
                count = 2
                if width > 1:
                    for f in range(width + 1):
                        y = leaders[f, p]
                        if y >= 0:
                            candidates[count] = y
                            count += 1

                top = -np.inf
                for i in range(count):
                    y = candidates[i]
                    mass = _dot(vector[y], hc)
                    scores[i] = (previous[y] + transition[z1, y // n] + transition[z2, y % n]
                                 + _log_read_mass(mass))
                    top = max(top, scores[i])
                chosen, best_rank = 0, pairs
                for i in range(count):
                    y = candidates[i]
                    rank = ranks[z2, y % n] * n + ranks[z1, y // n]
                    if scores[i] >= top - tie and rank < best_rank:
                        chosen, best_rank = i, rank
                parent = candidates[chosen]
                parents[step, p] = np.uint16(parent)
                current[p] = scores[chosen] + emissions[sample, p, read_bin if original_order else step] + read_log[sample, u, read_bin]
                new_live[p] = live[parent] and _dot(vector[parent], hc) > 0.0
                if not last:
                    apply_bin(read, sample, u, read_bin, pair_swap[p], perm, vector[parent], new_vector[p], work,
                              reverse)
                    _normalize_history(new_vector[p])
            previous, current = current, previous
            vector, new_vector = new_vector, vector
            live, new_live = new_live, live

        if reverse:
            for p in range(pairs):
                previous[p] += initial[p // n] + initial[p % n]
        top = np.max(previous)
        state = 0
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
                            r_trans = transitions[d, r_edge]
                            for u in range(n_unordered):
                                apply_bin(read, sample, u, r_bin, False, perm, boundary, h_cache[u, 0], work,
                                          not reverse)
                                for c in range(width):
                                    h_cache[u, 1, c] = h_cache[u, 0, perm[c]]
                            for p in range(pairs):
                                rz1, rz2 = p // n, p % n
                                u = pair_unordered[p]
                                sw = 1 if pair_swap[p] else 0
                                r_par = np.int64(parents[r_step, p])
                                r_mass = _dot(vector[r_par], h_cache[u, sw])
                                r_score = (previous[r_par] + r_trans[rz1, r_par // n] + r_trans[rz2, r_par % n]
                                           + _log_read_mass(r_mass))
                                current[p] = (r_score + emissions[sample, p, r_bin if original_order else r_step]
                                              + read_log[sample, u, r_bin])
                                new_live[p] = live[r_par] and r_mass > 0.0
                                apply_bin(read, sample, u, r_bin, pair_swap[p], perm, vector[r_par], new_vector[p],
                                          work, reverse)
                                _normalize_history(new_vector[p])
                            previous, current = current, previous
                            vector, new_vector = new_vector, vector
                            live, new_live = new_live, live
                            previous -= np.max(previous)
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
                largest = np.max(h)
                if largest > 0.0:
                    suffix[:] = h / largest
                else:
                    suffix[:] = 0.0
                edge = bins - 1 - step if original_order else step - 1
                transition = transitions[d, edge]
                peak = -np.inf
                for y in range(pairs):
                    mass = _dot(seg_hist[h_idx, y], suffix)
                    score = -np.inf
                    if mass > 0.0:
                        score = (seg_pref[h_idx, y] + transition[z1, y // n] + transition[z2, y % n]
                                 + math.log(mass))
                    splice_scores[y] = score
                    peak = max(peak, score)
                if splice_scores[incumbent] < peak - tie:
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
