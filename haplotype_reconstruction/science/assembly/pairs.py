"""The three distinct pair orders used by assembly (AJ03, AJ04, AJ19) and the copying transition on the state order.

Packed emission pairs include the diagonal, ordered by their larger row. Objective
states include the diagonal, ordered by their first row. Splice columns exclude
the diagonal. None of these indices may be substituted for another.

Owns: the three independent emission, objective-state and splice pair orders, and the per-homologue switch
transition that the join and founder refinement share.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj03.
Invariant: These orders are deliberately different and cannot be substituted for one another.
"""

import numpy as np

from haplotype_reconstruction.core.kernels import kernel

from .join.kernels import overloads_for


@kernel(overloads=overloads_for(__name__, "emission_pair_index"), cache=True, inline="always", nogil=True)
def emission_pair_index(first: int, second: int) -> int:
    """Packed triangular emission index, valid for nonnegative local row indices."""
    high = max(first, second)
    return high * (high + 1) // 2 + min(first, second)


@kernel(overloads=overloads_for(__name__, "state_pairs"), cache=True, nogil=True)
def state_pairs(founders: int, allowed=None):
    """Two int64[Q] arrays in nested first <= second order.

    Optional bool[K] allowed mask excludes a path without renumbering its slot.
    Counting and filling both visit the objective states in nested pair order.
    """
    if allowed is None:
        allowed = np.ones(founders, np.bool_)
    count = 0
    for a in range(founders):
        if allowed[a]:
            for b in range(a, founders):
                if allowed[b]:
                    count += 1
    first = np.empty(count, np.int64)
    second = np.empty(count, np.int64)
    index = 0
    for a in range(founders):
        if allowed[a]:
            for b in range(a, founders):
                if allowed[b]:
                    first[index] = a
                    second[index] = b
                    index += 1
    return first, second


@kernel(overloads=overloads_for(__name__, "splice_column"), cache=True, inline="always", nogil=True)
def splice_column(first: int, second: int, founders: int) -> int:
    """Strict first < second triangular column of the K(K-1)/2 splice table."""
    return first * (2 * founders - first - 1) // 2 + second - first - 1


@kernel(overloads=overloads_for(__name__, "founder_maxima"), cache=True, inline="always", nogil=True)
def founder_maxima(row, R):
    """R[x] = the maximum of row over the states containing founder x: transition()'s scan (row
    segments {a, b >= a} and their columns, in that order)."""
    K = len(R)
    for x in range(K):
        R[x] = -np.inf
    q = 0
    for a in range(K):
        m = R[a]
        for t in range(K - a):
            v = row[q + t]
            m = max(m, v)
            R[a + t] = max(R[a + t], v)
        R[a] = m
        q += K - a


@kernel(overloads=overloads_for(__name__, "finish_transition"), cache=True, inline="always", nogil=True)
def finish_transition(row, c, R):
    """transition() given R = the founder maxima of row (c finite)."""
    K = len(R)
    G = R[0]
    for x in range(1, K):
        G = max(G, R[x])
    both = G - 2.0 * c
    q = 0
    for a in range(K):
        ra = R[a]
        for t in range(K - a):
            row[q + t] = max(max(row[q + t], max(ra, R[a + t]) - c), both)
        q += K - a


@kernel(overloads=overloads_for(__name__, "transition"), cache=True, inline="always", nogil=True)
def transition(row, c, R):
    """One site's per-homologue transition on the states of :func:`state_pairs`, in place:
    row{a, b} = max(row{a, b}, max(R[a], R[b]) - c, G - 2c). c = +inf (no preceding informative
    site) leaves the row unchanged. R: float64 (K,) scratch (K = len(R)). O(Q + K).

    The founder maxima come from contiguous row segments (states {a, b >= a}) and their
    columns, with branch-free max selects (bitwise the plain scan's values, 1.6x-2.2x
    faster at K = 6-30)."""
    if not c < np.inf:
        return
    founder_maxima(row, R)
    finish_transition(row, c, R)


__all__ = [
    "emission_pair_index",
    "state_pairs",
    "splice_column",
    "founder_maxima",
    "finish_transition",
    "transition",
]
