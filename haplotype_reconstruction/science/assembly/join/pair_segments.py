"""Exact pair-excluded maxima and segment DP helpers for join assembly.

:func:`best_without` and :func:`interval_values` compute exact maxima of a state-weight
vector avoiding every requested founder pair ``(a, b)`` in O(K^2 + P) time via a
depth-2 vertex-cover branch, consumed by :mod:`.splice` to eliminate the O(K^2 log K)
sort at each block boundary. :func:`pair_segment_dp` is kept as an un-registered,
pure-Python/NumPy test-only reference oracle guarded to bounded bin counts (not exported
in ``__all__``, not declared in :mod:`.kernels`, and never called by production join).

Owns: exact pair-excluded vector maxima and the test-only reference segment DP oracle.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj19.
Invariant: :func:`interval_values` returns exact maxima independent of state ties or order.
Hot compiled loops remain whole to preserve the recurrence and its arithmetic update order.
"""

import numpy as np

from haplotype_reconstruction.core.kernels import kernel

from .kernels import overloads_for


@kernel(overloads=overloads_for(__name__, "best_without"), cache=True, inline="always", nogil=True)
def best_without(weights, first, second, a, b):
    best = -np.inf
    which = -1
    for z in range(len(weights)):
        x, y = first[z], second[z]
        if x == a or y == a or x == b or y == b:
            continue
        if weights[z] > best:
            best = weights[z]
            which = z
    return which, best


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _branch_without(weights, first, second, r):
    z, best = best_without(weights, first, second, r, -1)
    if z < 0:
        return best, -1, -1, -np.inf, -np.inf
    c0, c1 = first[z], second[z]
    _, d0 = best_without(weights, first, second, r, c0)
    d1 = d0 if c1 == c0 else best_without(weights, first, second, r, c1)[1]
    return best, c0, c1, d0, d1


@kernel(overloads=overloads_for(__name__, "interval_values"), cache=True, nogil=True)
def interval_values(weights, first, second, qa, qb, out):
    z0, v0 = best_without(weights, first, second, -1, -1)
    if z0 < 0:
        for d in range(len(qa)):
            out[d] = -np.inf
        return
    r0, r1 = first[z0], second[z0]
    s0, c00, c01, d00, d01 = _branch_without(weights, first, second, r0)
    if r1 != r0:
        s1, c10, c11, d10, d11 = _branch_without(weights, first, second, r1)
    else:
        s1, c10, c11, d10, d11 = s0, c00, c01, d00, d01
    for d in range(len(qa)):
        a, b = qa[d], qb[d]
        if a != r0 and b != r0 and a != r1 and b != r1:
            out[d] = v0
        elif a == r0 or b == r0:
            s = b if a == r0 else a
            out[d] = s0 if (s != c00 and s != c01) else (d00 if s == c00 else d01)
        else:
            s = b if a == r1 else a
            out[d] = s1 if (s != c10 and s != c11) else (d10 if s == c10 else d11)


# Explicit upper bound on bins for the un-registered test-only O(m^2 K^2) reference oracle below.
_PAIR_SEGMENT_DP_MAX_BINS = 4096


def pair_segment_dp(emission, first, second, qa, qb, penalties, prune=True, *, max_bins=_PAIR_SEGMENT_DP_MAX_BINS):
    """Test-only exact segment-DP reference oracle for pair-excluded forward maxima (O(m^2 K^2) worst case).

    Not registered in :mod:`.kernels`, not precompiled, and never called by production join; refuses
    ``m > max_bins`` to prevent accidental chromosome-scale invocation. ``penalties`` is float64[m]
    with entry 0 unused and ``penalties[t]`` the switch penalty across edge ``(t - 1) -> t``.
    """
    em = np.asarray(emission, dtype=np.float64)
    first_a = np.require(first, dtype=np.int64, requirements=("C", "W"))
    second_a = np.require(second, dtype=np.int64, requirements=("C", "W"))
    qa_a = np.require(qa, dtype=np.int64, requirements=("C", "W"))
    qb_a = np.require(qb, dtype=np.int64, requirements=("C", "W"))
    pen = np.asarray(penalties, dtype=np.float64)
    m, q_len = em.shape
    p_len = len(qa_a)
    limit = int(max_bins)
    if m > limit:
        raise ValueError(
            f"pair_segment_dp is a test-only O(m^2 K^2) reference oracle limited to m <= {limit} (got {m})"
        )
    values = np.empty((m, p_len), dtype=np.float64)
    if m == 0 or p_len == 0:
        return values, 0, 0, 0
    weights = np.empty((0, q_len), dtype=np.float64)
    alive = np.empty((0, p_len), dtype=np.bool_)
    slot_u = np.empty(0, dtype=np.int64)
    interval = np.empty(p_len, dtype=np.float64)
    intervals = 0
    max_active = 0
    pair_visits = 0
    for t in range(m):
        weights = (
            np.vstack([weights, np.zeros((1, q_len), dtype=np.float64)])
            if len(weights)
            else np.zeros((1, q_len), dtype=np.float64)
        )
        alive = (
            np.vstack([alive, np.ones((1, p_len), dtype=np.bool_)])
            if len(alive)
            else np.ones((1, p_len), dtype=np.bool_)
        )
        slot_u = np.append(slot_u, t)
        n_active = len(slot_u)
        weights += em[t]
        scores = np.full((n_active, p_len), -np.inf, dtype=np.float64)
        for s in range(n_active):
            mask = alive[s]
            if not np.any(mask):
                continue
            interval_values(weights[s], first_a, second_a, qa_a, qb_a, interval)
            u = int(slot_u[s])
            pair_visits += int(np.count_nonzero(mask))
            if u == 0:
                scores[s, mask] = interval[mask]
            else:
                scores[s, mask] = values[u - 1, mask] - pen[u] + interval[mask]
        values[t] = scores.max(axis=0)
        intervals += n_active
        if n_active > max_active:
            max_active = n_active
        if prune and t + 1 < m:
            alive &= scores > (values[t] - pen[t + 1])[None, :]
            keep = np.any(alive, axis=1)
            weights = np.require(weights[keep], dtype=np.float64, requirements=("C", "W"))
            alive = alive[keep]
            slot_u = slot_u[keep]
    return values, int(intervals), int(max_active), int(pair_visits)


__all__ = ["best_without", "interval_values"]
