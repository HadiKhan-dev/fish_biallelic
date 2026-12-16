"""Chromosome-mirror-symmetric partitioning and striding primitives shared across science stages.

Pure mathematical helpers depending only on ``math`` and ``numpy`` so every stage in ``science/``
can import them without upward layer dependencies.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

_CEIL_SNAP_TOLERANCE = 1e-11
_MIDPOINT_TOLERANCE = 1e-11
_FLOOR_SNAP_TOLERANCE = 1e-11
_COORD_ULP_SCALE = 1e-13


def ceil_snap(ratio: float, tol: float = _CEIL_SNAP_TOLERANCE, *, abs_tol: float = 0.0) -> int:
    """``math.ceil(ratio)`` snapped down to a positive integer when within ``max(abs_tol, tol * max(1, nearest))`` above it."""
    if ratio <= 0.0:
        return 0
    nearest = round(ratio)
    if nearest > 0 and ratio > nearest and ratio - nearest <= max(abs_tol, tol * max(1.0, abs(nearest))):
        return int(nearest)
    return int(math.ceil(ratio))


def symmetric_stride(indices: NDArray[np.int64], target: int) -> NDArray[np.int64]:
    """Select ``target`` elements from ascending ``indices`` with chromosome-mirror symmetry.

    For ``target >= 2`` and ``len(indices) >= target``, retains both endpoints and pairs ``idx`` with
    ``(len(indices) - 1) - idx``, so every even ``target`` (and every ``target`` when ``len(indices)`` is
    odd) is exact under chromosome reversal. ``target == 1`` picks ``(len(indices) - 1) // 2``.
    """
    n = len(indices)
    if target <= 0 or n == 0:
        return indices[:0]
    if target >= n:
        return indices
    if target == 1:
        mid = (n - 1) // 2
        return indices[mid : mid + 1]
    out = np.empty(target, dtype=np.int64)
    half = target // 2
    denom = target - 1
    span = n - 1
    k = np.arange(half, dtype=np.int64)
    idx = (k * span + denom // 2) // denom
    out[:half] = idx
    out[target - half :] = (span - idx)[::-1]
    if target % 2 == 1:
        out[half] = span // 2
    return indices[out]


def split_symmetric_distances(
    s: int,
    e: int,
    d_left: np.ndarray,
    d_right: np.ndarray,
    span: float,
    n_int: int,
    coord_scale: float,
) -> list[tuple[int, int]]:
    """Partition ``[s, e)`` into ``n_int`` mirror-symmetric equal-coordinate buckets, omitting empties."""
    if n_int <= 1 or e - s <= 1 or span <= 0.0:
        return [(s, e)] if e > s else []
    diff = d_left - d_right
    mid_eps = max(_MIDPOINT_TOLERANCE * span, _COORD_ULP_SCALE * coord_scale)
    left = diff < -mid_eps
    right = diff > mid_eps
    mid = ~(left | right)
    if (n_int % 2) == 0 and np.any(mid):
        n_int += 1
    bin_width = span / float(n_int)
    floor_tol = max(_FLOOR_SNAP_TOLERANCE, _COORD_ULP_SCALE * (coord_scale / max(bin_width, 1e-300)))
    raw = np.empty(e - s, dtype=np.int64)
    even = (n_int % 2) == 0
    half_max = (n_int // 2 - 1) if even else (n_int // 2)
    right_top = n_int - 1
    if np.any(left):
        raw[left] = np.minimum(
            half_max,
            np.floor((d_left[left] / span) * n_int + floor_tol).astype(np.int64),
        )
    if np.any(mid):
        raw[mid] = n_int // 2
    if np.any(right):
        raw[right] = right_top - np.minimum(
            half_max,
            np.floor((d_right[right] / span) * n_int + floor_tol).astype(np.int64),
        )
    if bool(np.all(raw[1:] >= raw[:-1])):
        cuts = np.flatnonzero(raw[1:] != raw[:-1]) + 1
        starts = np.concatenate((np.array([0], dtype=np.int64), cuts))
        stops = np.concatenate((cuts, np.array([len(raw)], dtype=np.int64)))
        return [(s + a, s + b) for a, b in zip(starts.tolist(), stops.tolist(), strict=True)]
    _, first_idx, counts = np.unique(raw, return_index=True, return_counts=True)
    return [(s + int(f), s + int(f + c)) for f, c in zip(first_idx, counts, strict=True)]


def symmetric_site_cap_split(s: int, e: int, max_sites: int) -> list[tuple[int, int]]:
    """Split ``[s, e)`` into a palindromic sequence of bins each containing at most ``max_sites`` sites.

    When ``n = e - s`` is odd and ``ceil(n / max_sites)`` is even, uses ``k = ceil(n / max_sites) + 1``
    (odd) because an even-length palindrome always has even sum; every emitted bin has size in
    ``[1, max_sites]`` and reversing the site axis yields the exact mirror partition.
    """
    n = e - s
    if n <= 0:
        return []
    if max_sites <= 0 or n <= max_sites:
        return [(s, e)]
    k = int(math.ceil(n / max_sites))
    if (n % 2 == 1) and (k % 2 == 0):
        k += 1
    base, extra = divmod(n, k)
    sizes = [base] * k
    if extra > 0:
        if (k - extra) % 2 == 0:
            start = (k - extra) // 2
            for idx in range(start, start + extra):
                sizes[idx] += 1
        else:
            center = k // 2
            half = extra // 2
            for idx in range(center - half, center):
                sizes[idx] += 1
            for idx in range(center + 1, center + 1 + half):
                sizes[idx] += 1
    out: list[tuple[int, int]] = []
    cur = s
    for sz in sizes:
        out.append((cur, cur + sz))
        cur += sz
    return out


def symmetric_morgan_bins(
    morgans: NDArray[np.float64],
    max_bin_morgans: float,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Partition ascending genetic coordinates into chromosome-mirror-symmetric Morgan bins.

    Splits first at gaps exceeding ``max_bin_morgans`` (so wide deserts cannot over-split dense
    islands), then subdivides each remaining segment symmetrically into equal-coordinate buckets.
    """
    m = np.asarray(morgans, dtype=np.float64)
    n = len(m)
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy()
    limit = max(0.0, float(max_bin_morgans))
    scale = max(1.0, float(m[-1] - m[0]), abs(float(m[0])), abs(float(m[-1])))
    eps = _CEIL_SNAP_TOLERANCE * scale
    if limit <= 0.0:
        cuts = np.flatnonzero(np.diff(m) > eps) + 1
        starts = np.concatenate((np.array([0], dtype=np.int64), cuts))
        stops = np.concatenate((cuts, np.array([n], dtype=np.int64)))
        return starts, stops
    gap_cuts = np.flatnonzero(np.diff(m) > limit + eps) + 1
    seg_starts = np.concatenate((np.array([0], dtype=np.int64), gap_cuts))
    seg_stops = np.concatenate((gap_cuts, np.array([n], dtype=np.int64)))
    out_starts: list[int] = []
    out_stops: list[int] = []
    abs_tol = _COORD_ULP_SCALE * scale / limit
    for seg_s, seg_e in zip(seg_starts, seg_stops, strict=True):
        s = int(seg_s)
        e = int(seg_e)
        if e - s <= 1:
            out_starts.append(s)
            out_stops.append(e)
            continue
        span = float(m[e - 1] - m[s])
        if span <= limit + eps:
            out_starts.append(s)
            out_stops.append(e)
            continue
        n_int = max(1, ceil_snap(span / limit, abs_tol=abs_tol))
        d_left = m[s:e] - m[s]
        d_right = m[e - 1] - m[s:e]
        for b_s, b_e in split_symmetric_distances(s, e, d_left, d_right, span, n_int, scale):
            out_starts.append(b_s)
            out_stops.append(b_e)
    return np.asarray(out_starts, dtype=np.int64), np.asarray(out_stops, dtype=np.int64)


__all__ = [
    "ceil_snap",
    "split_symmetric_distances",
    "symmetric_morgan_bins",
    "symmetric_site_cap_split",
    "symmetric_stride",
]
