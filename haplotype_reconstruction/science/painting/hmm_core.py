"""Shared factored O(K^2) HMM primitives for scalar and read-class painting chains.

Both ``painting.fidelity`` (scalar GL route, R = 1) and ``painting.read_chain`` (carried read-class route, R >= 1)
run the same two-track ``(label, fidelity)`` copying chain over ``S' <= 2 S - 1`` track states:

- ``sum_stage``, ``transposed_sum``, and ``transposed_parts_fused`` perform the O(S' * C) per-track contractions in
  contiguous class order.
- ``chain_fb_sample`` (with ``_fb_forward_step`` and ``_fb_backward_step``) runs the unified per-sample scaled
  forward-backward sweep: rolling LL-only mode, full or sqrt(B)-checkpointed segment replay, diploid swap-involution
  symmetry ``(z1, z2, c) <-> (z2, z1, perm[c])``, posterior mass accumulation, edge sufficient statistics, and
  backward normalisation. Specialised at compile time on ``(lit(1), lit(False))`` (scalar, zero class-loop or
  read-operator overhead) and ``(i64, lit(True))`` (read-class).
- ``build_edge_log_transitions``, ``edge_log_t``, ``max_stage``, ``max_stage_t0_fast``, ``shift_finite_max``, and
  ``select_terminal_state`` share the compact rank-1+diagonal log-transition representation and O(S') one-track
  Viterbi stages between exact scalar Viterbi and retained-history read-class Viterbi.
- ``apply_bin`` applies one bin's read-class matrix (re-exported by ``painting.read_operator`` and ``painting.api``
  so ``fidelity.py`` stays decoupled from ``read_operator.py``).
"""

from __future__ import annotations

import math

import numpy as np

from ...core.kernels import kernel, overload_table

__all__ = ["apply_bin", "format_masses", "slice_chain_outputs", "sqrt_checkpoint_stride"]


def sqrt_checkpoint_stride(count: int, row_bytes: int, target_bytes: int) -> int:
    """Checkpoint stride over ``count`` rows of ``row_bytes`` bytes (1 = direct table, >1 = sqrt(count) stride)."""
    cap = max(1, int(target_bytes))
    if count <= 2 or count * row_bytes <= cap:
        return 1
    return max(2, math.isqrt(count - 1) + 1)


def format_masses(masses: np.ndarray, *, slice_major: bool) -> np.ndarray:
    """Convert slice-major 4D ``[K, N, S^2, B]`` masses to legacy 3D ``[N, K*S^2, B]`` unless ``slice_major=True``."""
    if slice_major:
        return masses
    n_slices, n_samples, width, n_bins = masses.shape
    if n_slices == 0:
        return np.zeros((n_samples, 0, n_bins), dtype=np.float64)
    if n_samples == 0:
        return np.zeros((0, n_slices * width, n_bins), dtype=np.float64)
    if n_slices == 1:
        return masses[0]
    return np.ascontiguousarray(masses.transpose(1, 0, 2, 3).reshape(n_samples, n_slices * width, n_bins))


def slice_chain_outputs(result: tuple, masses: np.ndarray, *, bin_likelihood: bool, stays: bool) -> tuple:
    """Select the optional ``bin_likelihood`` and ``stays`` entries from a 14-tuple chain-kernel result."""
    out = (*result[:10], masses, result[11]) if bin_likelihood else (*result[:10], masses)
    return out + (result[12], result[13]) if stays else out


# ------------------------------------------------------------------------------------------------- read-matrix action


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def apply_bin_noswap_fwd(matrix, s, p, b, v, out):
    """Forward read-matrix action without homologue swap: out[i] = sum_j matrix[s, p, b, j, i] * v[j]."""
    width = len(v)
    block = matrix[s, p, b]
    for i in range(width):
        out[i] = 0.0
    for j in range(width):
        vj = v[j]
        for i in range(width):
            out[i] += block[j, i] * vj


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def apply_bin_noswap_bwd(matrix, s, p, b, v, out):
    """Backward (adjoint) read-matrix action without homologue swap: out[i] = sum_j matrix[s, p, b, i, j] * v[j]."""
    width = len(v)
    block = matrix[s, p, b]
    for i in range(width):
        value = 0.0
        for j in range(width):
            value += block[i, j] * v[j]
        out[i] = value


@kernel(overloads="f32[5], i64*3, b, i64[1], f64[1]*2, f64[2], b", cache=True, inline="always", nogil=True)
def apply_bin(matrix, s, p, b, swap, perm, v, out, work, backward):
    """Apply one bin's read matrix (backward) or its transpose (forward) in track orientation."""
    width = len(v)
    oriented, target = v, out
    if swap:
        oriented, target = work[3, :width], work[2, :width]
        for j in range(width):
            oriented[j] = v[perm[j]]
    if backward:
        apply_bin_noswap_bwd(matrix, s, p, b, oriented, target)
    else:
        apply_bin_noswap_fwd(matrix, s, p, b, oriented, target)
    if swap:
        for i in range(width):
            out[i] = target[perm[i]]


# --------------------------------------------------------------------------------------------- setup & edge utilities


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def isqrt_stride(count, row_bytes, target_bytes):
    """In-kernel exact ``sqrt_checkpoint_stride`` (1 = direct, >1 = isqrt(count - 1) + 1)."""
    if count <= 2 or count * row_bytes <= target_bytes:
        return np.int64(1)
    root = np.int64(math.sqrt(float(count - 1)))
    while (root + 1) * (root + 1) <= count - 1:
        root += 1
    while root * root > count - 1:
        root -= 1
    return root + 1 if root + 1 >= 2 else np.int64(2)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def build_em_label(labels, fids, n_labels):
    """int64[S']: emission label of each track state (error tracks emit as BACKGROUND = n_labels - 1)."""
    n = len(labels)
    background = n_labels - 1
    em_label = np.empty(n, dtype=np.int64)
    for z in range(n):
        em_label[z] = background if fids[z] == 1 else labels[z]
    return em_label


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def build_em_index(em_width, n_pairs, labels, fids, n_labels):
    """(em_compact bool, em_label int64[S'], em_idx int64[S'*S']) mapping track pairs to raw or expanded rows."""
    n = len(labels)
    em_compact = em_width != n_pairs
    em_label = build_em_label(labels, fids, n_labels)
    em_idx = np.empty(n_pairs, dtype=np.int64)
    if em_compact:
        for z1 in range(n):
            e1, base = em_label[z1] * n_labels, z1 * n
            for z2 in range(n):
                em_idx[base + z2] = e1 + em_label[z2]
    else:
        for p in range(n_pairs):
            em_idx[p] = p
    return em_compact, em_label, em_idx


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def prepare_edge_probs(transition, fidelity_edges, share):
    """Copy stationary fidelity law and per-edge stay/move/fidelity tables into writable C-contiguous rows."""
    n_edges, n_labels = transition.shape[0], transition.shape[2]
    stationary = np.empty(2, dtype=np.float64)
    stationary[0], stationary[1] = 1.0 - share, share
    stays = np.empty((n_edges, n_labels), dtype=np.float64)
    moves = np.empty((n_edges, n_labels), dtype=np.float64)
    fidelities = np.empty((n_edges, 2, 2), dtype=np.float64)
    for edge in range(n_edges):
        for label in range(n_labels):
            stays[edge, label] = transition[edge, 0, label]
            moves[edge, label] = transition[edge, 1, label]
        for i in range(2):
            for j in range(2):
                fidelities[edge, i, j] = fidelity_edges[edge, i, j]
    return stationary, stays, moves, fidelities


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def alloc_chain_outputs(n_samples, n_labels, n_bins, want_masses, emission_masses, label_masses,
                        bin_likelihood, need_stats):
    """Allocate the 14 zero-initialised output arrays of scalar and read-class forward-backward kernels.

    When all three mass flags are ``False`` (``n_slices == 0``), the mass array has unified shape
    ``(0, 0, n_labels * n_labels, n_bins)``.
    """
    n_edges = max(n_bins - 1, 0)
    n_slices = int(want_masses) + int(label_masses) + int(emission_masses)
    return (
        np.zeros((n_samples, n_edges)),
        np.zeros((n_samples, n_edges)),
        np.zeros((n_samples, n_edges)),
        np.zeros((n_samples, n_edges)),
        np.zeros((n_samples, n_edges)),
        np.zeros(n_samples),
        np.zeros(n_samples),
        np.zeros(n_samples),
        np.zeros(n_samples),
        np.zeros(n_samples),
        np.zeros((n_slices, n_samples if n_slices > 0 else 0, n_labels * n_labels, n_bins)),
        np.zeros((n_samples if bin_likelihood else 0, n_bins)),
        np.zeros((n_samples, n_edges)),
        np.zeros((n_samples if need_stats else 0, n_bins)),
    )


# --------------------------------------------------------------------------------- symmetry & factored contractions


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def check_read_sym_global(perm, pair_unordered, pair_swap, n, n_classes, n_u):
    """Verify global diploid-involution conditions and return ``(global_sym, diag_u)``."""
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
                p, q = z1 * n + z2, z2 * n + z1
                if pair_unordered[p] != pair_unordered[q] or pair_swap[p]:
                    global_sym = False
                    break
            if not global_sym:
                break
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
    return global_sym, diag_u


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def emissions_symmetric(emissions, sample, n, n_labels, n_bins, em_compact, tol):
    """Whether ``emissions[sample]`` is symmetric under swapping the two tracks within relative ``tol`` (0 = exact)."""
    dim = n_labels if em_compact else n
    for a in range(dim):
        for b_l in range(a + 1, dim):
            p_e, q_e = a * dim + b_l, b_l * dim + a
            for b_idx in range(n_bins):
                v1, v2 = emissions[sample, p_e, b_idx], emissions[sample, q_e, b_idx]
                if v1 != v2 and (tol == 0.0 or not (abs(v1 - v2) <= tol * max(1.0, abs(v1), abs(v2)))):
                    return False
    return True


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def check_read_sym_sample(read, read_init, perm, diag_u, sample, n_bins, n_classes):
    """Verify per-sample homologue-swap symmetry of ``read_init`` and diagonal unordered read matrices."""
    for c in range(n_classes):
        pc = perm[c]
        if pc > c:
            a, b_val = read_init[sample, c], read_init[sample, pc]
            if a != b_val and not (abs(a - b_val) <= 1e-12 * max(1.0, abs(a), abs(b_val))):
                return False
    for du_i in range(len(diag_u)):
        u = diag_u[du_i]
        for b_idx in range(n_bins):
            for ci in range(n_classes):
                pi = perm[ci]
                for cj in range(n_classes):
                    pj = perm[cj]
                    if ci < pi or (ci == pi and cj <= pj):
                        v1 = np.float64(read[sample, u, b_idx, ci, cj])
                        v2 = np.float64(read[sample, u, b_idx, pi, pj])
                        if v1 != v2 and not (abs(v1 - v2) <= 1e-5 * max(1.0, abs(v1), abs(v2))):
                            return False
    return True


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def sum_stage(values, offset, stride, out, out_offset, labels, fids, error_of, capable, stay, move, efid,
              estat, total, per_label, classes):
    """out[z, c] = sum_y values[y, c] T(y -> z) for all ``classes`` in contiguous class order (O(S' * C))."""
    n = len(labels)
    total[:] = 0.0
    per_label[:, :] = 0.0
    for y in range(n):
        base, label = offset + y * stride, labels[y]
        for c in range(classes):
            value = values[base + c]
            total[c] += value
            per_label[label, c] += value
    for z in range(n):
        label, fid = labels[z], fids[z]
        row, target = offset + label * stride, out_offset + z * classes
        if capable[label]:
            error_row = offset + error_of[label] * stride
            s_l, m_l = stay[label], move[label] * estat[fid]
            f0, f1 = efid[0, fid], efid[1, fid]
            for c in range(classes):
                out[target + c] = (
                    s_l * (values[row + c] * f0 + values[error_row + c] * f1) + m_l * (total[c] - per_label[label, c])
                )
        elif fid == 0:
            s_l, m_l = stay[label], move[label]
            for c in range(classes):
                out[target + c] = s_l * values[row + c] + m_l * (total[c] - per_label[label, c])
        else:
            for c in range(classes):
                out[target + c] = 0.0


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def transposed_sum(values, offset, stride, out, out_offset, out_stride, labels, fids, error_of, capable, stay, move,
                   efid, estat, weighted, per_label, classes):
    """out[y, c] = sum_z T(y -> z) values[z, c] with output row stride ``out_stride`` (O(S' * C))."""
    n = len(labels)
    weighted[:] = 0.0
    per_label[:, :] = 0.0
    for z in range(n):
        label, fid = labels[z], fids[z]
        if capable[label] or fid == 0:
            base = offset + z * stride
            factor = move[label] * estat[fid] if capable[label] else move[label]
            for c in range(classes):
                value = factor * values[base + c]
                weighted[c] += value
                per_label[label, c] += value
    for y in range(n):
        label, fid = labels[y], fids[y]
        row, target = offset + label * stride, out_offset + y * out_stride
        if capable[label]:
            error_row = offset + error_of[label] * stride
            keep_row = row if fid == 0 else error_row
            flip_row = error_row if fid == 0 else row
            kf, ff = stay[label] * efid[fid, fid], stay[label] * efid[fid, 1 - fid]
            for c in range(classes):
                out[target + c] = (weighted[c] - per_label[label, c]) + kf * values[keep_row + c] + ff * values[flip_row + c]
        else:
            s_l = stay[label]
            for c in range(classes):
                out[target + c] = (weighted[c] - per_label[label, c]) + s_l * values[row + c]


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def transposed_parts_fused(values, offset, stride, forward_edge, fwd_offset, fwd_stride,
                           new_bwd, bwd_offset, bwd_stride, write_bwd,
                           labels, fids, error_of, capable, stay, move, efid, estat, sums, scratch, classes):
    """Fused adjoint contraction + 8-scalar sufficient-statistic accumulation in contiguous class order."""
    n = len(labels)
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
    changes = enter_error = enter_faithful = run_starts = run_ends = keep_faithful = keep_error = stays_bg = 0.0
    for y in range(n):
        label, fid = labels[y], fids[y]
        row = offset + label * stride
        fwd_base = fwd_offset + y * fwd_stride
        bwd_base = bwd_offset + y * bwd_stride
        if capable[label]:
            error_row = offset + error_of[label] * stride
            kf, ff = stay[label] * efid[fid, fid], stay[label] * efid[fid, 1 - fid]
            keep_row = row if fid == 0 else error_row
            flip_row = error_row if fid == 0 else row
            s_keep = s_flip = 0.0
            for c in range(classes):
                alpha = forward_edge[fwd_base + c]
                mv = sums[0, c] - scratch[0, label, c]
                keep = kf * values[keep_row + c]
                flip = ff * values[flip_row + c]
                changes += alpha * mv
                enter_error += alpha * (sums[1, c] - scratch[1, label, c])
                enter_faithful += alpha * (sums[2, c] - scratch[2, label, c])
                s_flip += alpha * flip
                s_keep += alpha * keep
                if write_bwd:
                    new_bwd[bwd_base + c] = mv + keep + flip
            if fid == 0:
                run_starts += s_flip
                keep_faithful += s_keep
            else:
                run_ends += s_flip
                keep_error += s_keep
        else:
            s_l = stay[label]
            is_bg = label == background and fid == 0
            for c in range(classes):
                alpha = forward_edge[fwd_base + c]
                mv = sums[0, c] - scratch[0, label, c]
                kept_here = s_l * values[row + c]
                changes += alpha * mv
                enter_error += alpha * (sums[1, c] - scratch[1, label, c])
                enter_faithful += alpha * (sums[2, c] - scratch[2, label, c])
                if is_bg:
                    stays_bg += alpha * kept_here
                if write_bwd:
                    new_bwd[bwd_base + c] = mv + kept_here
    return changes, enter_error, enter_faithful, run_starts, run_ends, keep_faithful, keep_error, stays_bg


# --------------------------------------------------------------------------- unified forward-backward emission & sweep


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _scalar_emit_scale(emissions, em_compact, em_label, em_bin, sample, bin_index, n, n_labels,
                       src, gate, use_gate, dst, sym, normalize):
    """Apply scalar emission to ``src[:, 0]`` with A21-05 reachable-state & log-domain underflow fallback."""
    if em_compact:
        for q in range(n_labels * n_labels):
            em_bin[q] = emissions[sample, q, bin_index]
    n_pairs = n * n
    top = -np.inf
    for z1 in range(n):
        e1, base = em_label[z1] * n_labels, z1 * n
        for z2 in range(z1 if sym else 0, n):
            p = base + z2
            if src[p, 0] > 0.0 and (not use_gate or gate[p, 0] > 0.0):
                em_val = em_bin[e1 + em_label[z2]] if em_compact else emissions[sample, p, bin_index]
                if em_val > top:
                    top = em_val
    scale = 0.0
    if math.isfinite(top):
        for z1 in range(n):
            e1, base = em_label[z1] * n_labels, z1 * n
            for z2 in range(z1 if sym else 0, n):
                p = base + z2
                w = src[p, 0]
                if w > 0.0 and (not use_gate or gate[p, 0] > 0.0):
                    em_val = em_bin[e1 + em_label[z2]] if em_compact else emissions[sample, p, bin_index]
                    v = w * math.exp(em_val - top)
                    dst[p, 0] = v
                    if sym and z2 > z1:
                        dst[z2 * n + z1, 0] = v
                        scale += 2.0 * v
                    else:
                        scale += v
                else:
                    dst[p, 0] = 0.0
                    if sym and z2 > z1:
                        dst[z2 * n + z1, 0] = 0.0
        if scale == 0.0:
            top_log = -np.inf
            for z1 in range(n):
                e1, base = em_label[z1] * n_labels, z1 * n
                for z2 in range(n):
                    p = base + z2
                    w = src[p, 0]
                    if w > 0.0 and (not use_gate or gate[p, 0] > 0.0):
                        em_val = em_bin[e1 + em_label[z2]] if em_compact else emissions[sample, p, bin_index]
                        lp = math.log(w) + em_val
                        if lp > top_log:
                            top_log = lp
            if math.isfinite(top_log):
                top = top_log
                for z1 in range(n):
                    e1, base = em_label[z1] * n_labels, z1 * n
                    for z2 in range(n):
                        p = base + z2
                        w = src[p, 0]
                        if w > 0.0 and (not use_gate or gate[p, 0] > 0.0):
                            em_val = em_bin[e1 + em_label[z2]] if em_compact else emissions[sample, p, bin_index]
                            v = math.exp(math.log(w) + em_val - top)
                            dst[p, 0] = v
                            scale += v
                        else:
                            dst[p, 0] = 0.0
    else:
        for p in range(n_pairs):
            dst[p, 0] = 0.0
    if not normalize:
        return 0.0
    if scale > 0.0:
        inv_scale = 1.0 / scale
        if math.isfinite(inv_scale):
            for p in range(n_pairs):
                dst[p, 0] *= inv_scale
        else:
            for p in range(n_pairs):
                dst[p, 0] /= scale
        return top + math.log(scale)
    return -np.inf


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _scale_read_rows(rows, logs, top, perm, n, n_classes, sym, require_finite_log, need_scale):
    """Multiply each live row by ``exp(logs[p] - top)`` (mirroring upper triangle when ``sym``) and return sum."""
    scale = 0.0
    has_top = math.isfinite(top)
    for z1 in range(n):
        row_base = z1 * n
        for z2 in range(z1 if sym else 0, n):
            p = row_base + z2
            lg = logs[p]
            if has_top and (not require_finite_log or math.isfinite(lg)) and lg <= top:
                weight = math.exp(lg - top)
                if need_scale:
                    p_sum = 0.0
                    for j in range(n_classes):
                        val = rows[p, j] * weight
                        rows[p, j] = val
                        p_sum += val
                    scale += (2.0 * p_sum) if (sym and z2 > z1) else p_sum
                else:
                    for j in range(n_classes):
                        rows[p, j] *= weight
                if sym and z2 > z1:
                    q = z2 * n + z1
                    for j in range(n_classes):
                        rows[q, perm[j]] = rows[p, j]
            else:
                for j in range(n_classes):
                    rows[p, j] = 0.0
                if sym and z2 > z1:
                    q = z2 * n + z1
                    for j in range(n_classes):
                        rows[q, j] = 0.0
    return scale


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _read_emit_fwd(emissions, em_idx, read, read_log, pair_unordered, pair_swap, perm,
                   initial, init_row, pre, dst_row, logs, transfer_work,
                   sample, bin_index, n, n_classes, sym, is_bin0):
    """Apply forward read operator + log-gauge scaling (bin 0 from ``init_row``, else from ``pre``)."""
    top = -np.inf
    for z1 in range(n):
        row_base = z1 * n
        init_z1 = initial[z1] if is_bin0 else 0.0
        for z2 in range(z1 if sym else 0, n):
            p = row_base + z2
            u = pair_unordered[p]
            src = init_row if is_bin0 else pre[p]
            if sym:
                apply_bin_noswap_fwd(read, sample, u, bin_index, src, dst_row[p])
            else:
                apply_bin(read, sample, u, bin_index, pair_swap[p], perm, src, dst_row[p], transfer_work, False)
            lg = emissions[sample, em_idx[p], bin_index] + read_log[sample, u, bin_index]
            if is_bin0:
                lg += init_z1 + initial[z2]
            logs[p] = lg
            row_sum = 0.0
            for j in range(n_classes):
                row_sum += dst_row[p, j]
            if row_sum > 0.0 and math.isfinite(lg) and lg > top:
                top = lg
    scale = _scale_read_rows(dst_row, logs, top, perm, n, n_classes, sym, False, True)
    # P8-10: log-domain underflow fallback (mirrors _scalar_emit_scale) when product scaling underflows
    # or approaches subnormal range.
    if scale < 1e-250:
        top_log = -np.inf
        for z1 in range(n):
            row_base = z1 * n
            for z2 in range(z1 if sym else 0, n):
                p = row_base + z2
                lg = logs[p]
                if not math.isfinite(lg):
                    continue
                u = pair_unordered[p]
                src = init_row if is_bin0 else pre[p]
                if sym:
                    apply_bin_noswap_fwd(read, sample, u, bin_index, src, dst_row[p])
                else:
                    apply_bin(read, sample, u, bin_index, pair_swap[p], perm, src, dst_row[p], transfer_work, False)
                for j in range(n_classes):
                    v = dst_row[p, j]
                    if v > 0.0:
                        lp = math.log(v) + lg
                        if lp > top_log:
                            top_log = lp
        if math.isfinite(top_log):
            top = top_log
            scale = 0.0
            for z1 in range(n):
                row_base = z1 * n
                for z2 in range(z1 if sym else 0, n):
                    p = row_base + z2
                    lg = logs[p]
                    if math.isfinite(lg):
                        p_sum = 0.0
                        for j in range(n_classes):
                            v = dst_row[p, j]
                            if v > 0.0:
                                val = math.exp(math.log(v) + lg - top)
                                dst_row[p, j] = val
                                p_sum += val
                            else:
                                dst_row[p, j] = 0.0
                        scale += (2.0 * p_sum) if (sym and z2 > z1) else p_sum
                        if sym and z2 > z1:
                            q = z2 * n + z1
                            for j in range(n_classes):
                                dst_row[q, perm[j]] = dst_row[p, j]
                    else:
                        for j in range(n_classes):
                            dst_row[p, j] = 0.0
                        if sym and z2 > z1:
                            q = z2 * n + z1
                            for j in range(n_classes):
                                dst_row[q, perm[j]] = 0.0
        else:
            scale = 0.0
            for p in range(n * n):
                for j in range(n_classes):
                    dst_row[p, j] = 0.0
    if scale > 0.0:
        inv_scale = 1.0 / scale
        if math.isfinite(inv_scale):
            for p in range(n * n):
                for j in range(n_classes):
                    dst_row[p, j] *= inv_scale
        else:
            for p in range(n * n):
                for j in range(n_classes):
                    dst_row[p, j] /= scale
        return top + math.log(scale)
    return -np.inf


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _read_emit_bwd(emissions, em_idx, read, read_log, pair_unordered, pair_swap, perm,
                   fwd_bin, backward, weight_c, logs, transfer_work, sample, bin_index, n, n_classes, sym):
    """Apply adjoint read operator + log-gauge scaling on reachable forward pairs."""
    top = -np.inf
    for z1 in range(n):
        row_base = z1 * n
        for z2 in range(z1 if sym else 0, n):
            p = row_base + z2
            fwd_sum = 0.0
            for c in range(n_classes):
                fwd_sum += fwd_bin[p, c]
            if fwd_sum <= 0.0:
                logs[p] = -np.inf
                continue
            u = pair_unordered[p]
            if sym:
                apply_bin_noswap_bwd(read, sample, u, bin_index, backward[p], weight_c[p])
            else:
                apply_bin(read, sample, u, bin_index, pair_swap[p], perm, backward[p], weight_c[p], transfer_work, True)
            lg = emissions[sample, em_idx[p], bin_index] + read_log[sample, u, bin_index]
            logs[p] = lg
            w_sum = 0.0
            for c in range(n_classes):
                w_sum += weight_c[p, c]
            if w_sum > 0.0 and lg > top:
                top = lg
    _scale_read_rows(weight_c, logs, top, perm, n, n_classes, sym, True, False)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _add_ll_term(log_likelihood, bin_log_likelihood, bin_likelihood, sample, bin_index, term):
    log_likelihood[sample] = -np.inf if term == -np.inf else log_likelihood[sample] + term
    if bin_likelihood:
        bin_log_likelihood[sample, bin_index] = term


_EM_T = "(f64[3], b, i64[1]*2)"
_RD_T = "(f32[5], f64[3], i64[1], b[1], i64[1], f64[2])"
_MOD_T = "(i64[1]:ro*3, i64[1], f64[1], f64[2]*2, f64[3], f64[1])"
_OUT_T = "(f64[2]*5, f64[1]*5, f64[4], f64[2]*3)"
_FWD_WS_T = "(f64[2], f64[1]*4, f64[2]*2, f64[1])"
_BWD_WS_T = "(f64[2]*3, f64[1]*4, f64[2]*2, f64[1]*2, f64[2], f64[3])"
_OVERLOADS = overload_table(
    {
        "_fb_forward_step": (
            f"i64, i64, f64[1], i64, f64[2], {_EM_T}, {_RD_T}, {_MOD_T}, {_FWD_WS_T}, b, lit(1), lit(False)",
            f"i64, i64, f64[1], i64, f64[2], {_EM_T}, {_RD_T}, {_MOD_T}, {_FWD_WS_T}, b, i64, lit(True)",
        ),
        "_fb_backward_step": (
            f"i64, i64, i64, i64, f64[1], f64[2], f64[2], {_EM_T}, {_RD_T}, {_MOD_T}, {_BWD_WS_T}, {_OUT_T}, b, b, lit(1), lit(False)",
            f"i64, i64, i64, i64, f64[1], f64[2], f64[2], {_EM_T}, {_RD_T}, {_MOD_T}, {_BWD_WS_T}, {_OUT_T}, b, b, i64, lit(True)",
        ),
        "chain_fb_sample": (
            f"i64, {_EM_T}, {_RD_T}, {_MOD_T}, {_OUT_T}, b*5, i64, b, i64, i64, b, lit(1), lit(False)",
            f"i64, {_EM_T}, {_RD_T}, {_MOD_T}, {_OUT_T}, b*5, i64, b, i64, i64, b, i64, lit(True)",
        ),
        "max_stage_t0_fast": "f64[1], i64[1]:ro, i64[1], f64[1]*3, b, f64[1], f64[1], i64[1], f64[1]",
    }
)


@kernel(overloads=_OVERLOADS["_fb_forward_step"], cache=True, nogil=True)
def _fb_forward_step(sample, bin_index, prev_flat, prev_offset, dst_row, em_pack, read_pack, model_pack, ws, sym,
                     n_classes, has_read):
    """Single forward transition + emission step shared by full, rolling, and checkpoint-replay sweeps."""
    emissions, em_compact, em_label, em_idx = em_pack
    read, read_log, pair_unordered, pair_swap, perm, read_init = read_pack
    labels, fids, error_of, capable, initial, stays, moves, efids, estat = model_pack
    pre, pre_flat, stage_flat, em_bin, logs, transfer_work, class_label, class_total = ws
    n = len(labels)
    n_labels = len(capable)
    row_stride = n * n_classes
    edge = bin_index - 1
    stay, move, efid = stays[edge], moves[edge], efids[edge]
    for y2 in range(n):
        sum_stage(prev_flat, prev_offset + y2 * n_classes, row_stride, stage_flat, y2 * row_stride,
                  labels, fids, error_of, capable, stay, move, efid, estat, class_total, class_label, n_classes)
    for z1 in range(n):
        sum_stage(stage_flat, z1 * n_classes, row_stride, pre_flat, z1 * row_stride,
                  labels, fids, error_of, capable, stay, move, efid, estat, class_total, class_label, n_classes)
    if has_read:
        if sym:
            return _read_emit_fwd(
                emissions, em_idx, read, read_log, pair_unordered, pair_swap, perm,
                initial, read_init[sample], pre, dst_row, logs, transfer_work,
                sample, bin_index, n, n_classes, True, False,
            )
        return _read_emit_fwd(
            emissions, em_idx, read, read_log, pair_unordered, pair_swap, perm,
            initial, read_init[sample], pre, dst_row, logs, transfer_work,
            sample, bin_index, n, n_classes, False, False,
        )
    return _scalar_emit_scale(
        emissions, em_compact, em_label, em_bin, sample, bin_index, n, n_labels,
        pre, pre, False, dst_row, sym, True,
    )


@kernel(overloads=_OVERLOADS["_fb_backward_step"], cache=True, nogil=True)
def _fb_backward_step(sample, bin_index, edge_base, n_pairs, seg_fwd_flat, fwd_bin, fwd_edge,
                      em_pack, read_pack, model_pack, ws, outputs, need_stats, sym, n_classes, has_read):
    """Single backward emission + adjoint contraction + optional edge-statistic recording + normalisation."""
    emissions, em_compact, em_label, em_idx = em_pack
    read, read_log, pair_unordered, pair_swap, perm, _ = read_pack
    labels, fids, error_of, capable, _, stays, moves, efids, estat = model_pack
    (backward, new_backward, weight_c, new_bwd_flat, weight_flat, stage_flat, em_bin,
     transfer_work, class_label, logs, class_total, class_sums, class_scratch) = ws
    (label_changes, starts, ends, kept_faithful, kept_error, into_error, into_faithful,
     _, _, _, _, _, background_stays, background_bins) = outputs
    n, n_labels = len(labels), len(capable)
    background = n_labels - 1
    edge = bin_index - 1
    stay, move, efid = stays[edge], moves[edge], efids[edge]
    row_stride = n * n_classes
    if has_read:
        if sym:
            _read_emit_bwd(
                emissions, em_idx, read, read_log, pair_unordered, pair_swap, perm,
                fwd_bin, backward, weight_c, logs, transfer_work, sample, bin_index, n, n_classes, True,
            )
        else:
            _read_emit_bwd(
                emissions, em_idx, read, read_log, pair_unordered, pair_swap, perm,
                fwd_bin, backward, weight_c, logs, transfer_work, sample, bin_index, n, n_classes, False,
            )
    else:
        _scalar_emit_scale(
            emissions, em_compact, em_label, em_bin, sample, bin_index, n, n_labels,
            backward, fwd_bin, True, weight_c, sym, False,
        )
    for z1 in range(n):
        transposed_sum(weight_flat, z1 * row_stride, n_classes, stage_flat, z1 * row_stride, n_classes,
                       labels, fids, error_of, capable, stay, move, efid, estat, class_total, class_label, n_classes)
    if need_stats:
        ch = ee = ef = rs = re = kf = ke = sb = 0.0
        for y2 in range(n):
            c1, e1, f1, s1, r1, k1, x1, b1 = transposed_parts_fused(
                stage_flat, y2 * n_classes, row_stride, seg_fwd_flat, edge_base + y2 * n_classes, row_stride,
                new_bwd_flat, y2 * n_classes, row_stride, True,
                labels, fids, error_of, capable, stay, move, efid, estat, class_sums, class_scratch, n_classes,
            )
            ch += c1
            ee += e1
            ef += f1
            rs += s1
            re += r1
            kf += k1
            ke += x1
            sb += b1
        if not sym:
            for z2 in range(n):
                transposed_sum(weight_flat, z2 * n_classes, row_stride, stage_flat, z2 * row_stride, n_classes,
                               labels, fids, error_of, capable, stay, move, efid, estat,
                               class_total, class_label, n_classes)
            for y1 in range(n):
                c2, e2, f2, s2, r2, k2, x2, b2 = transposed_parts_fused(
                    stage_flat, y1 * n_classes, row_stride, seg_fwd_flat, edge_base + y1 * row_stride, n_classes,
                    new_bwd_flat, np.int64(0), np.int64(0), False,
                    labels, fids, error_of, capable, stay, move, efid, estat, class_sums, class_scratch, n_classes,
                )
                ch += c2
                ee += e2
                ef += f2
                rs += s2
                re += r2
                kf += k2
                ke += x2
                sb += b2
        norm = bg_at_edge = 0.0
        for p in range(n_pairs):
            acc = 0.0
            for c in range(n_classes):
                acc += fwd_edge[p, c] * new_backward[p, c]
            norm += acc
            if labels[p // n] == background:
                bg_at_edge += acc
            if labels[p % n] == background:
                bg_at_edge += acc
        if norm > 0.0:
            sym_fac = 2.0 if sym else 1.0
            sc = sym_fac / norm
            if math.isfinite(sc):
                label_changes[sample, edge] = ch * sc
                background_stays[sample, edge] = sb * sc
                background_bins[sample, edge] = bg_at_edge / norm
                starts[sample, edge] = rs * sc
                ends[sample, edge] = re * sc
                kept_faithful[sample, edge] = kf * sc
                kept_error[sample, edge] = ke * sc
                into_error[sample] += ee * sc
                into_faithful[sample] += ef * sc
            else:
                label_changes[sample, edge] = (ch / norm) * sym_fac
                background_stays[sample, edge] = (sb / norm) * sym_fac
                background_bins[sample, edge] = bg_at_edge / norm
                starts[sample, edge] = (rs / norm) * sym_fac
                ends[sample, edge] = (re / norm) * sym_fac
                kept_faithful[sample, edge] = (kf / norm) * sym_fac
                kept_error[sample, edge] = (ke / norm) * sym_fac
                into_error[sample] += (ee / norm) * sym_fac
                into_faithful[sample] += (ef / norm) * sym_fac
    else:
        for y2 in range(n):
            transposed_sum(stage_flat, y2 * n_classes, row_stride, new_bwd_flat, y2 * n_classes, row_stride,
                           labels, fids, error_of, capable, stay, move, efid, estat,
                           class_total, class_label, n_classes)
    scale = 0.0
    for p in range(n_pairs):
        for c in range(n_classes):
            scale += new_backward[p, c]
    if scale > 0.0:
        inv_scale = 1.0 / scale
        if math.isfinite(inv_scale):
            for p in range(n_pairs):
                for c in range(n_classes):
                    backward[p, c] = new_backward[p, c] * inv_scale
        else:
            for p in range(n_pairs):
                for c in range(n_classes):
                    backward[p, c] = new_backward[p, c] / scale
    else:
        for p in range(n_pairs):
            for c in range(n_classes):
                backward[p, c] = 0.0


@kernel(overloads=_OVERLOADS["chain_fb_sample"], cache=True, nogil=True)
def chain_fb_sample(sample, em_pack, read_pack, model_pack, outputs,
                    want_masses, emission_masses, label_masses, bin_likelihood, need_stats,
                    stride, use_ckpt, n_ckpts, seg_alloc, sym, n_classes, has_read):
    """Run one sample's scaled forward-backward sweep (rolling LL-only, full, or sqrt(B)-checkpointed)."""
    emissions, em_compact, em_label, em_idx = em_pack
    read, read_log, pair_unordered, pair_swap, perm, read_init = read_pack
    labels, fids, _, capable, initial, _, _, _, _ = model_pack
    (_, _, _, _, _, _, _, first_error, first_faithful, log_likelihood,
     faithful_mass, bin_log_likelihood, _, background_bins) = outputs
    n_bins = emissions.shape[2]
    n, n_labels = len(labels), len(capable)
    n_pairs = n * n
    background = n_labels - 1
    n_mass_slices = int(want_masses) + int(label_masses) + int(emission_masses)
    label_slice, em_slice = int(want_masses), int(want_masses) + int(label_masses)
    need_backward = need_stats or n_mass_slices > 0
    need_rolling = use_ckpt or not need_backward
    row_elems = n_pairs * n_classes
    zero = np.int64(0)
    sym_b = np.bool_(sym)

    ckpts = np.empty((n_ckpts, n_pairs, n_classes))
    seg_fwd = np.empty((seg_alloc, n_pairs, n_classes))
    seg_fwd_flat = seg_fwd.reshape(seg_fwd.size)
    prev_row = np.empty((n_pairs if need_rolling else 0, n_classes))
    curr_row = np.empty((n_pairs if need_rolling else 0, n_classes))
    prev_flat, curr_flat = prev_row.reshape(prev_row.size), curr_row.reshape(curr_row.size)
    pre = np.empty((n_pairs, n_classes))
    pre_flat = pre.reshape(pre.size)
    stage_flat = np.empty(row_elems)
    em_bin = np.empty(n_labels * n_labels if (not has_read and em_compact) else 0)
    logs = np.empty(n_pairs if has_read else 0)
    transfer_work = np.empty((4, n_classes) if has_read else (0, 0))
    class_total = np.empty(n_classes)
    class_label = np.empty((n_labels, n_classes))
    fwd_ws = (pre, pre_flat, stage_flat, em_bin, logs, transfer_work, class_label, class_total)

    if has_read:
        term = _read_emit_fwd(
            emissions, em_idx, read, read_log, pair_unordered, pair_swap, perm,
            initial, read_init[sample], pre, seg_fwd[0], logs, transfer_work,
            sample, zero, n, n_classes, sym_b, True,
        )
    else:
        if em_compact:
            for q in range(n_labels * n_labels):
                em_bin[q] = emissions[sample, q, 0]
        top = -np.inf
        for z1 in range(n):
            e1, init1, base = em_label[z1] * n_labels, initial[z1], z1 * n
            for z2 in range(n):
                p = base + z2
                val = (em_bin[e1 + em_label[z2]] if em_compact else emissions[sample, p, 0]) + init1 + initial[z2]
                seg_fwd[0, p, 0] = val
                if val > top:
                    top = val
        scale = 0.0
        if math.isfinite(top):
            for p in range(n_pairs):
                v = math.exp(seg_fwd[0, p, 0] - top)
                seg_fwd[0, p, 0] = v
                scale += v
        else:
            for p in range(n_pairs):
                seg_fwd[0, p, 0] = 0.0
        if scale > 0.0:
            inv_s = 1.0 / scale
            if math.isfinite(inv_s):
                for p in range(n_pairs):
                    seg_fwd[0, p, 0] *= inv_s
            else:
                for p in range(n_pairs):
                    seg_fwd[0, p, 0] /= scale
            term = top + math.log(scale)
        else:
            term = -np.inf
    _add_ll_term(log_likelihood, bin_log_likelihood, bin_likelihood, sample, zero, term)

    if not use_ckpt and need_backward:
        for b in range(1, n_bins):
            term = _fb_forward_step(
                sample, np.int64(b), seg_fwd_flat, np.int64((b - 1) * row_elems), seg_fwd[b],
                em_pack, read_pack, model_pack, fwd_ws, sym_b, n_classes, has_read,
            )
            _add_ll_term(log_likelihood, bin_log_likelihood, bin_likelihood, sample, np.int64(b), term)
    else:
        if use_ckpt:
            ckpts[0] = seg_fwd[0]
        prev_row[:] = seg_fwd[0]
        for b in range(1, n_bins):
            term = _fb_forward_step(
                sample, np.int64(b), prev_flat, zero, curr_row,
                em_pack, read_pack, model_pack, fwd_ws, sym_b, n_classes, has_read,
            )
            _add_ll_term(log_likelihood, bin_log_likelihood, bin_likelihood, sample, np.int64(b), term)
            prev_row, curr_row = curr_row, prev_row
            prev_flat, curr_flat = curr_flat, prev_flat
            if use_ckpt and (b + 1) % stride == 0:
                ck_idx = (b + 1) // stride
                if ck_idx < n_ckpts:
                    ckpts[ck_idx] = prev_row

    if not need_backward:
        return
    backward = np.ones((n_pairs, n_classes))
    new_backward = np.empty((n_pairs, n_classes))
    weight_c = np.empty((n_pairs, n_classes))
    class_sums = np.empty((3, n_classes))
    class_scratch = np.empty((3, n_labels, n_classes))
    bwd_ws = (
        backward, new_backward, weight_c, new_backward.reshape(row_elems), weight_c.reshape(row_elems),
        stage_flat, em_bin, transfer_work, class_label, logs, class_total, class_sums, class_scratch,
    )
    mass_of = np.empty(n_pairs)
    n_pairs_i64 = np.int64(n_pairs)
    n_segs = n_ckpts if use_ckpt else np.int64(1)
    for seg_idx in range(n_segs - 1, -1, -1):
        if use_ckpt:
            seg_start = seg_idx * stride
            seg_end = min(n_bins, seg_start + stride)
            seg_base = seg_start - 1 if seg_idx > 0 else zero
            seg_fwd[0] = ckpts[seg_idx]
            for b in range(seg_start if seg_idx > 0 else np.int64(1), seg_end):
                _fb_forward_step(
                    sample, np.int64(b), seg_fwd_flat, np.int64((b - 1 - seg_base) * row_elems), seg_fwd[b - seg_base],
                    em_pack, read_pack, model_pack, fwd_ws, sym_b, n_classes, has_read,
                )
        else:
            seg_start, seg_end, seg_base = zero, np.int64(n_bins), zero
        for b in range(seg_end - 1, seg_start - 1, -1):
            b_loc = b - seg_base
            if (b == 0 and need_stats) or (b == n_bins - 1 and need_stats) or n_mass_slices > 0:
                total = 0.0
                for p in range(n_pairs):
                    acc = 0.0
                    for c in range(n_classes):
                        acc += seg_fwd[b_loc, p, c] * backward[p, c]
                    mass_of[p] = acc
                    total += acc
                if total > 0.0:
                    inv_t = 1.0 / total
                    use_inv = math.isfinite(inv_t)
                    if b == n_bins - 1 and need_stats:
                        bg_last = 0.0
                        for p in range(n_pairs):
                            if labels[p // n] == background:
                                bg_last += mass_of[p]
                            if labels[p % n] == background:
                                bg_last += mass_of[p]
                        background_bins[sample, b] = bg_last * inv_t if use_inv else bg_last / total
                    if b == 0 and need_stats:
                        for p in range(n_pairs):
                            m = mass_of[p] * inv_t if use_inv else mass_of[p] / total
                            for ts in (p // n, p % n):
                                if capable[labels[ts]]:
                                    if fids[ts] == 1:
                                        first_error[sample] += m
                                    else:
                                        first_faithful[sample] += m
                    if n_mass_slices > 0:
                        for p in range(n_pairs):
                            m = mass_of[p] * inv_t if use_inv else mass_of[p] / total
                            t0, t1 = p // n, p % n
                            pair = labels[t0] * n_labels + labels[t1]
                            if want_masses and fids[t0] == 0 and fids[t1] == 0:
                                faithful_mass[0, sample, pair, b] += m
                            if label_masses:
                                faithful_mass[label_slice, sample, pair, b] += m
                            if emission_masses:
                                ei = background if fids[t0] else labels[t0]
                                ej = background if fids[t1] else labels[t1]
                                faithful_mass[em_slice, sample, ei * n_labels + ej, b] += m
            if b > 0:
                edge_loc = b - 1 - seg_base
                _fb_backward_step(
                    sample, np.int64(b), np.int64(edge_loc * row_elems), n_pairs_i64,
                    seg_fwd_flat, seg_fwd[b_loc], seg_fwd[edge_loc],
                    em_pack, read_pack, model_pack, bwd_ws, outputs, need_stats, sym_b, n_classes, has_read,
                )


# --------------------------------------------------------------------------------------------- Viterbi primitives


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _log_stay_entry(fy, fz, lz, capable, log_stay, log_fid, transpose):
    if capable[lz]:
        return log_stay[lz] + (log_fid[fz, fy] if transpose else log_fid[fy, fz])
    return log_stay[lz] if (fz == 0 and fy == 0) else -np.inf


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def build_edge_log_transitions(labels, fids, error_of, capable, track, fidelity_edges, share, directions, direction):
    """Build compact rank-1+diagonal log-transition vectors ``(other_of, move_vec, stay_self, stay_flip)``."""
    n, n_labels = len(labels), len(capable)
    other_of = np.empty(n, dtype=np.int64)
    for z in range(n):
        other = error_of[labels[z]] if fids[z] == 0 else labels[z]
        other_of[z] = other if (other >= 0 and other != z) else -1
    stat0, stat1 = math.log1p(-share), math.log(share)
    edges = track.shape[0]
    move_vec = np.empty((edges, n), dtype=np.float64)
    stay_self = np.empty((edges, n), dtype=np.float64)
    stay_flip = np.empty((directions, edges, n), dtype=np.float64)
    log_stay = np.empty(n_labels, dtype=np.float64)
    log_move = np.empty(n_labels, dtype=np.float64)
    log_fid = np.empty((2, 2), dtype=np.float64)
    for edge in range(edges):
        for label in range(n_labels):
            sp, mp = track[edge, 0, label], track[edge, 1, label]
            log_stay[label] = math.log(sp) if sp > 0.0 else -np.inf
            log_move[label] = math.log(mp) if mp > 0.0 else -np.inf
        for i in range(2):
            for j in range(2):
                v = fidelity_edges[edge, i, j]
                log_fid[i, j] = math.log(v) if v > 0.0 else -np.inf
        for z in range(n):
            lz, fz = labels[z], fids[z]
            move_vec[edge, z] = (
                log_move[lz] + (stat1 if fz == 1 else stat0) if capable[lz] else (log_move[lz] if fz == 0 else -np.inf)
            )
            stay_self[edge, z] = _log_stay_entry(fz, fz, lz, capable, log_stay, log_fid, False)
            o = other_of[z]
            for d in range(directions):
                if o >= 0:
                    rev_d = bool(d if directions == 2 else (direction != 0))
                    stay_flip[d, edge, z] = _log_stay_entry(fids[o], fz, lz, capable, log_stay, log_fid, rev_d)
                else:
                    stay_flip[d, edge, z] = -np.inf
    return other_of, move_vec, stay_self, stay_flip


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def edge_log_t(y, z, labels, move_vec, stay_self, stay_flip, reverse):
    """O(1) log transition log T(y -> z) (or log T(z -> y) when ``reverse``) from rank-1+diagonal vectors."""
    if y == z:
        return stay_self[z]
    if labels[y] == labels[z]:
        return stay_flip[z]
    return move_vec[y] if reverse else move_vec[z]


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def shift_finite_max(values):
    """Subtract ``max(values)`` in place when finite (NaN- and all-``-inf``-safe)."""
    top = -np.inf
    for i in range(len(values)):
        if values[i] > top:
            top = values[i]
    if math.isfinite(top):
        for i in range(len(values)):
            values[i] -= top


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def select_terminal_state(previous, initial, n, tie, reverse, fallback_reverse):
    """Add ``initial`` if ``reverse`` and return the winning pair index under the ``tie`` / ``reverse`` rule."""
    pairs = n * n
    if reverse:
        for p in range(pairs):
            previous[p] += initial[p // n] + initial[p % n]
    top = -np.inf
    for p in range(pairs):
        if previous[p] > top:
            top = previous[p]
    state = (pairs - 1) if (fallback_reverse and reverse) else 0
    if math.isfinite(top):
        floor = top - tie
        for rank in range(pairs):
            candidate = pairs - 1 - rank if reverse else rank
            if previous[candidate] >= floor:
                return candidate
    return state


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _first_within(values, labels, threshold, excluded, reverse):
    n = len(values)
    for rank in range(n):
        y = n - 1 - rank if reverse else rank
        if labels[y] != excluded and values[y] >= threshold:
            return y
    return -1


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def max_stage(values, labels, other_of, move_vec, stay_self, stay_flip, tie, reverse, transpose,
              adjusted, out_value, out_index):
    """Exact O(S') one-track Viterbi stage with tie-breaking (stay -> same-label flip -> first label change)."""
    n = len(values)
    for y in range(n):
        adjusted[y] = (values[y] + move_vec[y]) if transpose else values[y]
    best, best_label = -np.inf, -1
    for y in range(n):
        if adjusted[y] > best:
            best, best_label = adjusted[y], labels[y]
    second = -np.inf
    for y in range(n):
        if labels[y] != best_label and adjusted[y] > second:
            second = adjusted[y]
    first = _first_within(adjusted, labels, best - tie, -1, reverse)
    first_other = _first_within(adjusted, labels, best - tie, labels[first], reverse) if first >= 0 else -1
    second_first = _first_within(adjusted, labels, second - tie, best_label, reverse) if second > -np.inf else -1
    for z in range(n):
        label = labels[z]
        stay_value = values[z] + stay_self[z]
        top, top_index = (-np.inf, -1) if not (stay_value > -np.inf) else (stay_value, z)
        other = other_of[z]
        if other >= 0:
            flip_value = values[other] + stay_flip[z]
            if flip_value > top:
                top, top_index = flip_value, other
        if label != best_label:
            change = best
            source = first if (first >= 0 and labels[first] != label) else first_other
        else:
            change, source = second, second_first
        if source >= 0 and change > -np.inf:
            value = change if transpose else change + move_vec[z]
            if value > top + tie:
                top, top_index = value, source
            elif value > top:
                top = value
        if stay_value >= top - tie and stay_value > -np.inf:
            top_index = z
        out_value[z] = top
        out_index[z] = z if top_index < 0 else top_index


@kernel(overloads=_OVERLOADS["max_stage_t0_fast"], cache=True, nogil=True)
def max_stage_t0_fast(values, labels, other_of, move_vec, stay_self, stay_flip, reverse,
                      adjusted, out_value, out_index, out_second):
    """Exact O(S') tie=0 one-track Viterbi stage plus tight runner-up upper bound ``out_second``."""
    n = len(values)
    for y in range(n):
        adjusted[y] = (values[y] + move_vec[y]) if reverse else values[y]
    best1 = best2_any = -np.inf
    best1_idx = best1_label = -1
    for rank in range(n):
        y = n - 1 - rank if reverse else rank
        adj = adjusted[y]
        if adj > best1:
            best2_any, best1, best1_idx, best1_label = best1, adj, y, labels[y]
        elif adj > best2_any:
            best2_any = adj
    other1 = other2 = -np.inf
    other1_idx = -1
    if best1_idx >= 0:
        for rank in range(n):
            y = n - 1 - rank if reverse else rank
            if labels[y] == best1_label:
                continue
            adj = adjusted[y]
            if adj > other1:
                other2, other1, other1_idx = other1, adj, y
            elif adj > other2:
                other2 = adj
    for z in range(n):
        runner = -np.inf
        stay_val = values[z] + stay_self[z]
        top, top_idx = (stay_val, z) if stay_val > -np.inf else (-np.inf, z)
        other = other_of[z]
        if other >= 0:
            flip_val = values[other] + stay_flip[z]
            if flip_val > top:
                runner, top, top_idx = top, flip_val, other
            elif flip_val > runner:
                runner = flip_val
        src, c1, c2 = (best1_idx, best1, best2_any) if labels[z] != best1_label else (other1_idx, other1, other2)
        if src >= 0 and c1 > -np.inf:
            add = 0.0 if reverse else move_vec[z]
            chg1 = c1 + add
            chg2 = (c2 + add) if c2 > -np.inf else -np.inf
            if chg1 > top:
                runner, top, top_idx = (top if top > chg2 else chg2), chg1, src
            elif chg1 > runner:
                runner = chg1
        out_value[z], out_index[z], out_second[z] = top, top_idx, runner
