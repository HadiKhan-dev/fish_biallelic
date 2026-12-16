"""Exact pair-excluded maxima and segment DP helpers for join assembly.

:func:`best_without` and :func:`interval_values` compute exact maxima of a state-weight
vector avoiding every requested founder pair ``(a, b)`` in O(K^2 + P) time via a
depth-2 vertex-cover branch, consumed by :mod:`.splice` to eliminate the O(K^2 log K)
sort at each block boundary. :func:`pair_segment_dp` is retained as a standalone exact
segment-DP reference kernel exercised by unit tests (not called by production join).

Owns: exact pair-excluded vector maxima and the reference segment DP kernel.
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


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _grow_segments(weights, scores, alive, slot_u, n_active, m):
    q_len = weights.shape[1]
    p_len = scores.shape[1]
    new_cap = n_active * 2
    if new_cap > m:
        new_cap = m
    nw = np.empty((new_cap, q_len))
    ns = np.empty((new_cap, p_len))
    na = np.zeros((new_cap, p_len), np.bool_)
    nu = np.empty(new_cap, np.int64)
    for s in range(n_active):
        for z in range(q_len):
            nw[s, z] = weights[s, z]
        for d in range(p_len):
            ns[s, d] = scores[s, d]
            na[s, d] = alive[s, d]
        nu[s] = slot_u[s]
    return nw, ns, na, nu, new_cap


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _segment_step(em_row, t, first, second, qa, qb, penalties, values, weights, scores, alive, slot_u, n_active, interval):
    q_len = weights.shape[1]
    p_len = scores.shape[1]
    slot = n_active
    n_active += 1
    slot_u[slot] = t
    for z in range(q_len):
        weights[slot, z] = 0.0
    for d in range(p_len):
        alive[slot, d] = True
        values[t, d] = -np.inf
    visits = 0
    for s in range(n_active):
        u = slot_u[s]
        for z in range(q_len):
            weights[s, z] += em_row[z]
        interval_values(weights[s], first, second, qa, qb, interval)
        pu = penalties[u]
        if u == 0:
            for d in range(p_len):
                if alive[s, d]:
                    visits += 1
                    v = interval[d]
                    scores[s, d] = v
                    if v > values[t, d]:
                        values[t, d] = v
        else:
            for d in range(p_len):
                if alive[s, d]:
                    visits += 1
                    v = values[u - 1, d] - pu + interval[d]
                    scores[s, d] = v
                    if v > values[t, d]:
                        values[t, d] = v
    return n_active, visits


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _prune_segments(t, next_penalty, values, scores, weights, alive, slot_u, n_active):
    q_len = weights.shape[1]
    p_len = scores.shape[1]
    write = 0
    for s in range(n_active):
        keep = False
        for d in range(p_len):
            if alive[s, d]:
                if scores[s, d] <= values[t, d] - next_penalty:
                    alive[s, d] = False
                else:
                    keep = True
        if keep:
            if write != s:
                slot_u[write] = slot_u[s]
                for z in range(q_len):
                    weights[write, z] = weights[s, z]
                for d in range(p_len):
                    alive[write, d] = alive[s, d]
            write += 1
    return write


@kernel(overloads=overloads_for(__name__, "pair_segment_dp"), cache=True, nogil=True)
def pair_segment_dp(emission, first, second, qa, qb, penalties, prune=True):
    """Exact segment DP for all pair-excluded forward maxima under per-edge ``penalties[t]``.

    ``penalties`` is float64[m] with entry 0 unused and ``penalties[t]`` the switch penalty
    across edge ``(t - 1) -> t``. Active segment start times are stored compactly and pruned
    in-place against the outgoing edge ``t -> t + 1`` (cost ``penalties[t + 1]``, skipped at
    ``t = m - 1``), keeping scratch O(max_active * K^2) and runtime O(m * avg_active * K^2).
    """
    m, Q = emission.shape
    P = len(qa)
    values = np.empty((m, P))
    if m == 0 or P == 0:
        return values, 0, 0, 0
    cap = 32 if m > 32 else m
    weights = np.empty((cap, Q))
    scores = np.empty((cap, P))
    alive = np.zeros((cap, P), np.bool_)
    slot_u = np.empty(cap, np.int64)
    n_active = 0
    interval = np.empty(P)
    intervals = 0
    max_active = 0
    pair_visits = 0
    for t in range(m):
        if n_active == cap:
            weights, scores, alive, slot_u, cap = _grow_segments(weights, scores, alive, slot_u, n_active, m)
        n_active, visits = _segment_step(
            emission[t], t, first, second, qa, qb, penalties, values, weights, scores, alive, slot_u, n_active, interval
        )
        intervals += n_active
        pair_visits += visits
        if n_active > max_active:
            max_active = n_active
        if prune and t + 1 < m:
            n_active = _prune_segments(t, penalties[t + 1], values, scores, weights, alive, slot_u, n_active)
    return values, intervals, max_active, pair_visits


__all__ = ["best_without", "interval_values", "pair_segment_dp"]
