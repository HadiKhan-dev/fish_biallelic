"""Graded evidence for two founder trajectories at a bin.

Each tuple contains offsets, component widths, conflict U and callable mass Q.
Pair (a, b) uses the bin's own raw trajectory axis. Shared threshold z in [0, 1)
gives conflict for z < U and agreement for z >= 1 - (Q - U). The intervening
mass is uninformative. For alternative explanations take minimum conflict and
maximum agreement. For jointly required events take the opposite extrema.
"""

import numpy as np

from ....core.kernels import kernel

Evidence = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def validate_evidence(raw: np.ndarray, evidence: Evidence) -> Evidence:
    """Check the bin offsets and each component-local index before unchecked kernel lookups."""
    offsets, widths, u, q = evidence
    bins = raw.shape[1]
    if (offsets.shape != (bins + 1,) or widths.shape != (bins,)
            or offsets.dtype != np.int64 or widths.dtype != np.int64
            or u.ndim != 1 or q.shape != u.shape or u.dtype != np.float64 or q.dtype != np.float64):
        raise ValueError("pedigree evidence requires bin offsets, widths and two flat float64 tables")
    if (offsets[0] != 0 or offsets[-1] != u.size or np.any(widths < 0)
            or not np.array_equal(np.diff(offsets), widths * widths)):
        raise ValueError("pedigree evidence offsets do not partition the founder pair tables")
    if raw.size and (raw.min() < -1 or np.any(raw.max(axis=(0, 2)) >= widths)):
        raise ValueError("raw trajectory outside its component's founder evidence table")
    return evidence


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def conflict(evidence, k, a, b):
    if a < 0 or b < 0:
        return 0.0
    offsets, widths, u, _ = evidence
    return u[offsets[k] + a * widths[k] + b]


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def match(evidence, k, a, b):
    if a < 0 or b < 0:
        return 0.0
    offsets, widths, u, q = evidence
    index = offsets[k] + a * widths[k] + b
    return q[index] - u[index]


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def complement(evidence, k, x, y, a, b, u, v):
    """(Informative, conflicting) mass for a second donor (u, v) given anchor (a, b)."""
    if min(x, y, a, b, u, v) < 0:
        return 0.0, 0.0
    xa = min(conflict(evidence, k, x, a), conflict(evidence, k, x, b))
    ya = min(conflict(evidence, k, y, a), conflict(evidence, k, y, b))
    xu = min(conflict(evidence, k, x, u), conflict(evidence, k, x, v))
    yu = min(conflict(evidence, k, y, u), conflict(evidence, k, y, v))
    # Both possible assignments must fail. Only count that failure where the anchor is supported.
    failure = min(max(xa, yu), max(ya, xu))
    left_a = max(match(evidence, k, x, a), match(evidence, k, x, b))
    right_a = max(match(evidence, k, y, a), match(evidence, k, y, b))
    left_d = max(match(evidence, k, x, u), match(evidence, k, x, v))
    right_d = max(match(evidence, k, y, u), match(evidence, k, y, v))
    affirmative = max(min(left_a, right_d), min(right_a, left_d))
    miss = max(0.0, failure - (1.0 - max(left_a, right_a)))
    return affirmative + miss, miss


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def complement_table(raw, evidence, child, anchor):
    """Resolve the anchor once per bin and possible transmitted complement.

    Either donor allele can complete an assignment. For a diploid donor take
    the larger affirmative and the smaller exclusion across its two entries.
    Thus the O(B*K) table serves all N rivals, including the spread calculation.
    """
    b = raw.shape[1]
    width = int(evidence[1].max()) if b else 0
    costs = np.empty((b, width, 2))
    for k in range(b):
        for z in range(evidence[1][k]):
            available, miss = complement(
                evidence, k, raw[child, k, 0], raw[child, k, 1],
                raw[anchor, k, 0], raw[anchor, k, 1], z, z,
            )
            costs[k, z, 0] = available - miss
            costs[k, z, 1] = miss
    return costs
