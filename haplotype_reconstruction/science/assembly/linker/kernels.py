"""Cubic kernels of the linker's EM between two blocks (pair propagation, edge counts and M-step smoothing).

A sample's diploid state at a block boundary is an ordered founder pair; the two homologues move
independently through the same haploid transition matrix T (K_left x K_right), so a boundary message is
propagated as T^T A T and the posterior edge counts as T * (A T B^T + A^T T B) / Z, both O(N (K_l^2 K_r +
K_l K_r^2)) without the K^4 diploid matrix. Scaled probability paths with (single-threaded) matrix products
are used only when the complete exponent spread of the product is safe; zero transitions and extreme
likelihoods take the stable log-domain cubic path. Every reduction runs per sample and then per edge in a fixed
order, so Numba's thread count never changes a result.


Owns the linker kernels boundary (AJ07). Must not read files, clocks or
environment, allocate execution resources or publish diagnostics.
Method: docs/methods/assembly.md#linker.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel

from ..parameters import LINKER_EDGE_PRODUCT_FOUNDERS as _EDGE_PRODUCT_FOUNDERS


@kernel(overloads="f64[2]", cache=True, nogil=True)
def entrywise_log(probabilities: np.ndarray) -> np.ndarray:
    """float64 log of every entry of a matrix (the scalar libm log, identical to Python's math.log; NumPy's
    vectorised log can differ in the last bit)."""
    rows, columns = probabilities.shape
    result = np.empty((rows, columns))
    for i in range(rows):
        for j in range(columns):
            result[i, j] = math.log(probabilities[i, j])
    return result


@kernel(
    overloads=(
        "f64[2], f64[2]|f64[2]:F",
        "f64[2]:F, f64[2]",
    ),
    cache=True, nogil=True,
)
def log_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """log(exp(a) @ exp(b)) by a max-shifted sum per output cell (cells without a finite term stay -inf)."""
    out = np.full((a.shape[0], b.shape[1]), -np.inf)
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            peak = -np.inf
            for k in range(a.shape[1]):
                v = a[i, k] + b[k, j]
                if v > peak:
                    peak = v
            if not np.isfinite(peak):
                continue
            total = 0.0
            for k in range(a.shape[1]):
                dv = a[i, k] + b[k, j] - peak
                if dv > -38.0:
                    total += 1.0 if dv == 0.0 else math.exp(dv)
            out[i, j] = peak + math.log(total)
    return out


_SAFE_LINEAR_FLOOR = 1e-270


@kernel(overloads="f64[2], f64[2]", cache=True, parallel=True, nogil=True)
def _log_propagation(scores, log_transition):
    """log(T^T exp(scores[s]) T) per sample in two stable contractions (quadratic temporary state)."""
    n_samples = scores.shape[0]
    n_left, n_right = log_transition.shape
    result = np.empty((n_samples, n_right * n_right), dtype=np.float64)
    for sample in prange(n_samples):
        intermediate = np.empty((n_right, n_left), dtype=np.float64)
        for c in range(n_right):
            for b in range(n_left):
                largest = -np.inf
                for a in range(n_left):
                    value = scores[sample, a * n_left + b] + log_transition[a, c]
                    if value > largest:
                        largest = value
                if largest == -np.inf:
                    intermediate[c, b] = -np.inf
                else:
                    total = 0.0
                    for a in range(n_left):
                        dv = scores[sample, a * n_left + b] + log_transition[a, c] - largest
                        if dv > -38.0:
                            total += 1.0 if dv == 0.0 else math.exp(dv)
                    intermediate[c, b] = largest + math.log(total)
        for c in range(n_right):
            for d in range(n_right):
                largest = -np.inf
                for b in range(n_left):
                    v = intermediate[c, b] + log_transition[b, d]
                    if v > largest:
                        largest = v
                if largest == -np.inf:
                    result[sample, c * n_right + d] = -np.inf
                else:
                    total = 0.0
                    for b in range(n_left):
                        dv = intermediate[c, b] + log_transition[b, d] - largest
                        if dv > -38.0:
                            total += 1.0 if dv == 0.0 else math.exp(dv)
                    result[sample, c * n_right + d] = largest + math.log(total)
    return result


@kernel(overloads="f64[2], f64[2]", cache=True, parallel=True, nogil=True)
def _scaled_propagation(scores, log_transition):
    """Exact contraction log(T^T exp(scores[s]) T) using max-scaled BLAS with per-cell underflow repair.

    Because every entry of ``exp(a - top_a)`` and ``t = exp(log_transition - top_t)`` lies in ``[0, 1]``
    (with ``-inf`` transitions mapped to exact ``0.0``), total subnormal underflow loss into any output cell
    is bounded by ``K^2 * 2.225e-308 < 1e-304``; every cell with ``product[c, d] >= 1e-270`` is therefore exact
    to full float64 precision (relative error ``< 1e-34 << eps_mach``). Only cells below ``1e-270`` invoke
    the log-domain contraction (F062).
    """
    n_samples = scores.shape[0]
    left, right = log_transition.shape
    result = np.full((n_samples, right * right), -np.inf)
    top_t = np.max(log_transition)
    if not np.isfinite(top_t):
        return result
    t = np.empty((left, right), dtype=np.float64)
    for i in range(left):
        for j in range(right):
            lt = log_transition[i, j]
            t[i, j] = math.exp(lt - top_t) if np.isfinite(lt) else 0.0
    for sample in prange(n_samples):
        a = scores[sample].reshape((left, left))
        top_a = np.max(a)
        if not np.isfinite(top_a):
            continue
        aa = np.empty((left, left), dtype=np.float64)
        for i in range(left):
            for j in range(left):
                va = a[i, j]
                aa[i, j] = math.exp(va - top_a) if np.isfinite(va) else 0.0
        # BLAS stays single-threaded; samples own Numba parallelism.
        product = t.T @ (aa @ t)
        offset = top_a + 2.0 * top_t
        need_log = False
        for c in range(right):
            for d in range(right):
                pv = product[c, d]
                if pv >= _SAFE_LINEAR_FLOOR:
                    result[sample, c * right + d] = math.log(pv) + offset
                else:
                    need_log = True
        if need_log:
            mid_log = log_matmul(log_transition.T, a)
            for c in range(right):
                for d in range(right):
                    if product[c, d] < _SAFE_LINEAR_FLOOR:
                        peak = -np.inf
                        for b_idx in range(left):
                            v = mid_log[c, b_idx] + log_transition[b_idx, d]
                            if v > peak:
                                peak = v
                        if np.isfinite(peak):
                            tot = 0.0
                            for b_idx in range(left):
                                dv = mid_log[c, b_idx] + log_transition[b_idx, d] - peak
                                if dv > -38.0:
                                    tot += 1.0 if dv == 0.0 else math.exp(dv)
                            result[sample, c * right + d] = peak + math.log(tot)
                        else:
                            result[sample, c * right + d] = -np.inf
    return result


# Minimum founder count for max-scaled BLAS propagation (safe linear check + per-cell log repair).
_PROPAGATION_BLAS_MIN_FOUNDERS = 4


@kernel(overloads="f64[2], f64[2]", cache=True, nogil=True)
def propagate_pair_priors(scores: np.ndarray, log_transition: np.ndarray) -> np.ndarray:
    """float64[S, K_r^2] log priors of the ordered pair at the right block from the left block's scores.

    scores: float64[S, K_l^2] (C-contiguous); log_transition: float64[K_l, K_r] log haploid transitions.
    Exact dense O(S (K_l^2 K_r + K_l K_r^2)) propagation with quadratic workspace; neither same-copy nor
    diagonal pair states get a special transition.
    """
    if max(log_transition.shape) < _PROPAGATION_BLAS_MIN_FOUNDERS:
        return _log_propagation(scores, log_transition)
    return _scaled_propagation(scores, log_transition)


@kernel(overloads="f64[2]", cache=True, inline="always", nogil=True)
def _is_symmetric(matrix: np.ndarray) -> bool:
    """True when square matrix satisfies matrix[i, j] == matrix[j, i] for every off-diagonal pair."""
    n = matrix.shape[0]
    if n != matrix.shape[1]:
        return False
    for i in range(n):
        for j in range(i + 1, n):
            if not (matrix[i, j] == matrix[j, i]):
                return False
    return True


@kernel(overloads="f64[2]*3", cache=True, nogil=True)
def _log_sample_counts(a, b, log_t):
    """One sample's log edge counts by the stable cubic log path (zero transitions, impossible states).

    When both boundary score matrices ``a`` and ``b`` are symmetric (all BlockScans outputs),
    ``W2 = A^T T B == A T B^T = W1`` identically, halving the O(K^3) log-domain contractions.
    """
    sym_a = _is_symmetric(a)
    sym_b = _is_symmetric(b)
    at = log_matmul(a, log_t)
    w1 = log_matmul(at, b) if sym_b else log_matmul(at, b.T)
    if sym_a and sym_b:
        w2 = w1
    else:
        att = at if sym_a else log_matmul(a.T, log_t)
        w2 = log_matmul(att, b)
    peak = np.max(log_t + w1)
    out = np.full(log_t.shape, -np.inf)
    if not np.isfinite(peak):
        return out
    total = 0.0
    for i in range(log_t.shape[0]):
        for j in range(log_t.shape[1]):
            total += math.exp(log_t[i, j] + w1[i, j] - peak)
    log_z = peak + math.log(total)
    for i in range(log_t.shape[0]):
        for j in range(log_t.shape[1]):
            # Absent transitions have zero diploid mass.
            if np.isfinite(log_t[i, j]):
                out[i, j] = np.logaddexp(w1[i, j], w2[i, j]) - log_z
                out[i, j] += log_t[i, j]
    return out


@kernel(overloads="f64[2]*4, f64", cache=True, nogil=True)
def _probability_sample_counts(a, b, log_t, t, top_t):
    """One sample's log edge counts by max-scaled cubic contractions (deterministic reduction order).

    When both boundary score matrices ``a`` and ``b`` are symmetric (all BlockScans outputs),
    ``W2 = A^T T B == A T B^T = W1`` identically, halving the O(K^3) matmuls and skipping ``att``/``w2``.
    """
    left, right = log_t.shape
    sym_a = _is_symmetric(a)
    sym_b = _is_symmetric(b)
    both_sym = sym_a and sym_b
    aa = np.exp(a - np.max(a))
    bb = np.exp(b - np.max(b))
    if both_sym:
        if max(left, right) >= _EDGE_PRODUCT_FOUNDERS:
            at = aa @ t
            w1 = at @ bb
        else:
            at = np.zeros((left, right))
            for i in range(left):
                for k in range(left):
                    aik = aa[i, k]
                    for j in range(right):
                        at[i, j] += aik * t[k, j]
            w1 = np.zeros((left, right))
            for i in range(left):
                for j in range(right):
                    acc = 0.0
                    for k in range(right):
                        acc += at[i, k] * bb[j, k]
                    w1[i, j] = acc
        z = 0.0
        for i in range(left):
            for j in range(right):
                z += t[i, j] * w1[i, j]
        out = np.empty((left, right))
        log_z = math.log(z)
        for i in range(left):
            for j in range(right):
                out[i, j] = math.log(2.0 * w1[i, j]) - log_z
                # Z contains two factors exp(-top_t), W contains one.
                out[i, j] += log_t[i, j] - top_t
        return out
    if max(left, right) >= _EDGE_PRODUCT_FOUNDERS:
        at = aa @ t
        att = at if sym_a else aa.T @ t
        w1 = at @ bb if sym_b else at @ bb.T
        w2 = att @ bb
    else:
        at = np.zeros((left, right))
        if sym_a:
            for i in range(left):
                for k in range(left):
                    aik = aa[i, k]
                    for j in range(right):
                        at[i, j] += aik * t[k, j]
            att = at
        else:
            att = np.zeros((left, right))
            for i in range(left):
                for k in range(left):
                    for j in range(right):
                        at[i, j] += aa[i, k] * t[k, j]
                        att[i, j] += aa[k, i] * t[k, j]
        w1 = np.zeros((left, right))
        w2 = np.zeros((left, right))
        for i in range(left):
            for j in range(right):
                for k in range(right):
                    w1[i, j] += at[i, k] * bb[j, k]
                    w2[i, j] += att[i, k] * bb[k, j]
    z = 0.0
    for i in range(left):
        for j in range(right):
            z += t[i, j] * w1[i, j]
    out = np.empty((left, right))
    log_z = math.log(z)
    for i in range(left):
        for j in range(right):
            out[i, j] = math.log(w1[i, j] + w2[i, j]) - log_z
            # Z contains two factors exp(-top_t), W contains one.
            out[i, j] += log_t[i, j] - top_t
    return out


@kernel(overloads="f64[2]*4, f64, f64[2]", cache=True, nogil=True)
def _probability_sample_counts_safe(a, b, log_t, t, top_t, out):
    """Exact max-scaled cubic edge counts into ``out``; returns False only if ``z`` or a finite edge drops below ``1e-270``."""
    left, right = log_t.shape
    top_a = np.max(a)
    top_b = np.max(b)
    if not (np.isfinite(top_a) and np.isfinite(top_b)):
        for i in range(left):
            for j in range(right):
                out[i, j] = -np.inf
        return True
    sym_a = _is_symmetric(a)
    sym_b = _is_symmetric(b)
    both_sym = sym_a and sym_b
    aa = np.empty((left, left), dtype=np.float64)
    for i in range(left):
        for j in range(left):
            va = a[i, j]
            aa[i, j] = math.exp(va - top_a) if np.isfinite(va) else 0.0
    bb = np.empty((right, right), dtype=np.float64)
    for i in range(right):
        for j in range(right):
            vb = b[i, j]
            bb[i, j] = math.exp(vb - top_b) if np.isfinite(vb) else 0.0
    if both_sym:
        if max(left, right) >= _EDGE_PRODUCT_FOUNDERS:
            at = aa @ t
            w1 = at @ bb
        else:
            at = np.zeros((left, right))
            for i in range(left):
                for k in range(left):
                    aik = aa[i, k]
                    for j in range(right):
                        at[i, j] += aik * t[k, j]
            w1 = np.zeros((left, right))
            for i in range(left):
                for j in range(right):
                    acc = 0.0
                    for k in range(right):
                        acc += at[i, k] * bb[j, k]
                    w1[i, j] = acc
        z = 0.0
        for i in range(left):
            for j in range(right):
                z += t[i, j] * w1[i, j]
        if not (z >= _SAFE_LINEAR_FLOOR and math.isfinite(z)):
            return False
        log_z = math.log(z)
        for i in range(left):
            for j in range(right):
                lt = log_t[i, j]
                if np.isfinite(lt):
                    wv = 2.0 * w1[i, j]
                    if wv < _SAFE_LINEAR_FLOOR:
                        return False
                    out[i, j] = (math.log(wv) - log_z) + (lt - top_t)
                else:
                    out[i, j] = -np.inf
        return True
    if max(left, right) >= _EDGE_PRODUCT_FOUNDERS:
        at = aa @ t
        att = at if sym_a else aa.T @ t
        w1 = at @ bb if sym_b else at @ bb.T
        w2 = att @ bb
    else:
        at = np.zeros((left, right))
        if sym_a:
            for i in range(left):
                for k in range(left):
                    aik = aa[i, k]
                    for j in range(right):
                        at[i, j] += aik * t[k, j]
            att = at
        else:
            att = np.zeros((left, right))
            for i in range(left):
                for k in range(left):
                    for j in range(right):
                        at[i, j] += aa[i, k] * t[k, j]
                        att[i, j] += aa[k, i] * t[k, j]
        w1 = np.zeros((left, right))
        w2 = np.zeros((left, right))
        for i in range(left):
            for j in range(right):
                for k in range(right):
                    w1[i, j] += at[i, k] * bb[j, k]
                    w2[i, j] += att[i, k] * bb[k, j]
    z = 0.0
    for i in range(left):
        for j in range(right):
            z += t[i, j] * w1[i, j]
    if not (z >= _SAFE_LINEAR_FLOOR and math.isfinite(z)):
        return False
    log_z = math.log(z)
    for i in range(left):
        for j in range(right):
            lt = log_t[i, j]
            if np.isfinite(lt):
                wv = w1[i, j] + w2[i, j]
                if wv < _SAFE_LINEAR_FLOOR:
                    return False
                out[i, j] = (math.log(wv) - log_z) + (lt - top_t)
            else:
                out[i, j] = -np.inf
    return True


@kernel(overloads="f64[2]*3", cache=True, parallel=True, nogil=True)
def edge_log_counts(s: np.ndarray, r: np.ndarray, log_t: np.ndarray) -> np.ndarray:
    """float64[K_l, K_r] log posterior homologue edge counts of one boundary, summed over samples.

    s: float64[S, K_l^2] forward scores of the left block, r: float64[S, K_r^2] backward scores of the right
    block, log_t: float64[K_l, K_r] the log transitions both were computed with. For each sample, with A, B the
    boundary likelihood matrices, W1 = A T B^T, W2 = A^T T B, Z = sum(T * W1), the expected counts T * (W1 + W2)
    / Z count both homologues (two per informative sample), without assuming swap symmetry or square T.
    prange partitions samples, then output edges: no reduction crosses workers.
    """
    samples = s.shape[0]
    left, right = log_t.shape
    per_sample = np.full((samples, left, right), -np.inf)
    top_t = np.max(log_t)
    if not np.isfinite(top_t):
        return np.full((left, right), -np.inf)
    t = np.empty((left, right), dtype=np.float64)
    for i in range(left):
        for j in range(right):
            lt = log_t[i, j]
            t[i, j] = math.exp(lt - top_t) if np.isfinite(lt) else 0.0
    for sample in prange(samples):
        a = s[sample].reshape((left, left))
        b = r[sample].reshape((right, right))
        if not _probability_sample_counts_safe(a, b, log_t, t, top_t, per_sample[sample]):
            per_sample[sample] = _log_sample_counts(a, b, log_t)
    result = np.full((left, right), -np.inf)
    for edge in prange(left * right):
        i, j = edge // right, edge % right
        peak = -np.inf
        for sample in range(samples):
            v = per_sample[sample, i, j]
            if v > peak:
                peak = v
        if not np.isfinite(peak):
            continue
        total = 0.0
        for sample in range(samples):
            dv = per_sample[sample, i, j] - peak
            if dv > -38.0:
                total += 1.0 if dv == 0.0 else math.exp(dv)
        result[i, j] = peak + math.log(total)
    return result


@kernel(overloads="f64[2], f64*3", cache=True, nogil=True)
def regularised_rows(
    log_counts: np.ndarray, log_pseudo: float, min_log_probability: float, uniform_mix: float
) -> np.ndarray:
    """float64[K_l, K_r] transition probabilities from log edge counts (the M-step target, row by row).

    smoothed = logaddexp(count, log pseudocount); log p = max(smoothed - logsumexp(row), floor);
    p = exp(log p) / sum; final = (1 - mix) p + mix / K_r (robust uniform mixture).
    """
    n_c, n_n = log_counts.shape
    final_p = np.zeros((n_c, n_n), dtype=np.float64)
    if n_n == 0:
        return final_p
    uniform_val = 1.0 / n_n
    for u_i in range(n_c):
        smoothed_row = np.empty(n_n, dtype=np.float64)
        for v_i in range(n_n):
            d = log_counts[u_i, v_i]
            if d == -np.inf:
                smoothed_row[v_i] = log_pseudo
            else:
                m = d if d > log_pseudo else log_pseudo
                smoothed_row[v_i] = m + np.log(np.exp(d - m) + np.exp(log_pseudo - m))
        m = -np.inf
        for v_i in range(n_n):
            if smoothed_row[v_i] > m:
                m = smoothed_row[v_i]
        if m == -np.inf:
            row_total = -np.inf
        else:
            s = 0.0
            for v_i in range(n_n):
                s += np.exp(smoothed_row[v_i] - m)
            row_total = m + np.log(s)
        # Shift log_p by row_max_log_p before exp so extreme min_log_probability (e.g. -800) never underflows to 0/0 (A15-05).
        row_max_log_p = -np.inf
        temp_p = np.empty(n_n, dtype=np.float64)
        for v_i in range(n_n):
            if row_total == -np.inf:
                log_p = -np.inf
            else:
                log_p = smoothed_row[v_i] - row_total
            if log_p < min_log_probability:
                log_p = min_log_probability
            temp_p[v_i] = log_p
            if log_p > row_max_log_p:
                row_max_log_p = log_p
        if not np.isfinite(row_max_log_p):
            for v_i in range(n_n):
                final_p[u_i, v_i] = uniform_val
        else:
            renorm_sum = 0.0
            for v_i in range(n_n):
                p = np.exp(temp_p[v_i] - row_max_log_p)
                temp_p[v_i] = p
                renorm_sum += p
            if renorm_sum <= 0.0 or not np.isfinite(renorm_sum):
                for v_i in range(n_n):
                    final_p[u_i, v_i] = uniform_val
            else:
                for v_i in range(n_n):
                    norm_p = temp_p[v_i] / renorm_sum
                    final_p[u_i, v_i] = norm_p * (1.0 - uniform_mix) + uniform_val * uniform_mix
    return final_p


@kernel(overloads="f64[2], f64*3", cache=True, nogil=True)
def regularised_symmetric(
    log_counts: np.ndarray, log_pseudo: float, min_log_probability: float, uniform_mix: float
) -> np.ndarray:
    """float64[K_l, K_r] orientation-symmetric transition weights from log edge counts:
    entrywise geometric mean ``sqrt(P_fwd * P_bwd.T)`` of row-regularised forward and
    column-regularised backward transition matrices (exact transpose under chromosome reversal)."""
    rows, cols = log_counts.shape
    if rows == 0 or cols == 0:
        return np.zeros((rows, cols), dtype=np.float64)
    p_fwd = regularised_rows(log_counts, log_pseudo, min_log_probability, uniform_mix)
    log_counts_t = np.empty((cols, rows), dtype=np.float64)
    for i in range(rows):
        for j in range(cols):
            log_counts_t[j, i] = log_counts[i, j]
    p_bwd = regularised_rows(log_counts_t, log_pseudo, min_log_probability, uniform_mix)
    out = np.empty((rows, cols), dtype=np.float64)
    for i in range(rows):
        for j in range(cols):
            out[i, j] = math.sqrt(p_fwd[i, j] * p_bwd[j, i])
    return out


__all__ = [
    "entrywise_log",
    "log_matmul",
    "propagate_pair_priors",
    "edge_log_counts",
    "regularised_rows",
    "regularised_symmetric",
]
