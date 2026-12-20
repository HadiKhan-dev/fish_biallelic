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
    """Partition ``[s, e)`` into ``n_int`` mirror-symmetric equal-coordinate buckets, omitting empties (D03-39).

    When ``n_int`` is even and one or more points sit on the exact midpoint (within ``mid_eps``), places only
    those exact-midpoint points in a central zero-width bucket rather than bumping ``n_int -> n_int + 1``,
    preserving exact chromosome-mirror symmetry without shifting any other bucket boundary.
    """
    if n_int <= 1 or e - s <= 1 or span <= 0.0:
        return [(s, e)] if e > s else []
    diff = d_left - d_right
    mid_eps = max(_MIDPOINT_TOLERANCE * span, _COORD_ULP_SCALE * coord_scale)
    left = diff < -mid_eps
    right = diff > mid_eps
    mid = ~(left | right)
    bin_width = span / float(n_int)
    floor_tol = max(_FLOOR_SNAP_TOLERANCE, _COORD_ULP_SCALE * (coord_scale / max(bin_width, 1e-300)))
    raw = np.empty(e - s, dtype=np.int64)
    even = (n_int % 2) == 0
    has_mid = bool(np.any(mid))
    if even:
        half = n_int // 2
        half_max = half - 1
        right_top = n_int if has_mid else (n_int - 1)
    else:
        half = n_int // 2
        half_max = half
        right_top = n_int - 1
    if np.any(left):
        raw[left] = np.minimum(
            half_max,
            np.floor((d_left[left] / span) * n_int + floor_tol).astype(np.int64),
        )
    if has_mid:
        raw[mid] = half
    if np.any(right):
        raw[right] = right_top - np.minimum(
            half_max,
            np.floor((d_right[right] / span) * n_int + floor_tol).astype(np.int64),
        )
    if not bool(np.all(raw[1:] >= raw[:-1])):
        raw = np.maximum.accumulate(raw)
    cuts = np.flatnonzero(raw[1:] != raw[:-1]) + 1
    starts = np.concatenate((np.array([0], dtype=np.int64), cuts))
    stops = np.concatenate((cuts, np.array([len(raw)], dtype=np.int64)))
    return [(s + a, s + b) for a, b in zip(starts.tolist(), stops.tolist(), strict=True)]


def split_center_anchored(
    s: int,
    e: int,
    d_left: np.ndarray,
    d_right: np.ndarray,
    span: float,
    width: float,
    coord_scale: float,
    *,
    balance_ends: bool = False,
) -> list[tuple[int, int]]:
    """Partition ``[s, e)`` onto a center-anchored fixed-width symmetric grid of spacing ``width`` (D03-38, D03-39).

    Places bucket ``0`` on ``[-0.5 * width, +0.5 * width]`` around the span midpoint and buckets ``±k``
    on ``±((k - 0.5) * width, (k + 0.5) * width]`` outward toward both ends, omitting empties. Every non-empty
    bucket has coordinate width ``<= width``, reversing the axis produces the exact mirror partition for all
    spans and point layouts (never needing a midpoint ``n_int += 1`` jump), and growing ``span`` past any
    multiple of ``width`` does not rescale interior bins. Changing the midpoint shifts the grid.
    """
    n = e - s
    if n <= 0:
        return []
    if n <= 1 or span <= 0.0 or width <= 0.0:
        return [(s, e)]
    if span <= width + max(_CEIL_SNAP_TOLERANCE * span, _COORD_ULP_SCALE * coord_scale):
        return [(s, e)]
    diff = d_left - d_right
    dist_mid = 0.5 * np.abs(diff)
    ratio = dist_mid / float(width)
    tol = max(_FLOOR_SNAP_TOLERANCE, _COORD_ULP_SCALE * (coord_scale / max(float(width), 1e-300)))
    # Guard against pathological span/width > 2^52 while preserving O(n) exactness for all normal coordinates.
    if float(np.max(ratio)) > 1e15:
        cuts = np.flatnonzero(np.diff(d_left) > tol * float(width)) + 1
        starts = np.concatenate((np.array([0], dtype=np.int64), cuts))
        stops = np.concatenate((cuts, np.array([n], dtype=np.int64)))
        return [(s + a, s + b) for a, b in zip(starts.tolist(), stops.tolist(), strict=True)]
    mag = np.maximum(np.floor(ratio + 0.5 - tol).astype(np.int64), 0)
    if balance_ends:
        # Move only the two outer cuts, inward. Transfer up to half
        # the neighbour's span. With three cells they share a neighbour.
        outer = math.floor(0.5 * span / width + 0.5 - tol)
        if outer > 0:
            edge = min(0.5 * width, span / 3.0)
            mag[np.minimum(d_left, d_right) < edge - tol * width] = outer
    raw = np.where(mag == 0, 0, np.where(diff < 0.0, -mag, mag)).astype(np.int64)
    if not bool(np.all(raw[1:] >= raw[:-1])):
        raw = np.maximum.accumulate(raw)
    cuts = np.flatnonzero(raw[1:] != raw[:-1]) + 1
    starts = np.concatenate((np.array([0], dtype=np.int64), cuts))
    stops = np.concatenate((cuts, np.array([n], dtype=np.int64)))
    return [(s + a, s + b) for a, b in zip(starts.tolist(), stops.tolist(), strict=True)]


def symmetric_site_cap_split(s: int, e: int, max_sites: int, *, min_sites: int | None = None) -> list[tuple[int, int]]:
    """Split ``[s, e)`` into a center-anchored palindromic sequence of bins of size <= ``max_sites`` (D03-39).

    A full central bin adjusts by one site to preserve parity. Outer bins
    borrow from their immediate neighbours toward a target minimum (half
    the cap by default). The cap and reflection have priority if a split
    cannot meet the target, e.g. 51 sites into three bins capped at 50.
    """
    if min_sites is None:
        min_sites = max_sites // 2
    n = e - s
    if n <= 0:
        return []
    if max_sites <= 0 or n <= max_sites:
        return [(s, e)]
    if max_sites == 1:
        return [(s + i, s + i + 1) for i in range(n)]
    center = max_sites if (n - max_sites) % 2 == 0 else (max_sites - 1)
    side = (n - center) // 2
    q, rem = divmod(side, max_sites)
    left_sizes = ([rem] if rem > 0 else []) + [max_sites] * q
    # Borrow from the nearest interior bin when an outer fragment would be
    # below the requested minimum. Only the adjacent cuts can move.
    if rem and rem < min_sites:
        if q:
            borrow = min(min_sites - rem, max(0, (max_sites - rem) // 2))
            left_sizes[1] -= borrow
        else:
            borrow = min(min_sites - rem, max(0, (center - rem) // 3))
            center -= 2 * borrow
        left_sizes[0] += borrow
    sizes = left_sizes + [center] + left_sizes[::-1]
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
    """Partition ascending genetic coordinates into center-anchored fixed-width Morgan bins (D03-39).

    Uses ``split_center_anchored`` of width ``max_bin_morgans`` so every non-empty bin spans at most
    ``max_bin_morgans``, wide gaps skip empty grid cells automatically without over-splitting dense islands
    or tripping a hard ``diff(m) > limit`` / ``ceil_snap`` / ``n_int += 1`` cliff, and chromosome reversal
    yields the exact mirror partition.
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
    span = float(m[-1] - m[0])
    d_left = m - m[0]
    d_right = m[-1] - m
    bins = split_center_anchored(0, n, d_left, d_right, span, limit, scale, balance_ends=True)
    out_starts = np.asarray([b_s for b_s, _ in bins], dtype=np.int64)
    out_stops = np.asarray([b_e for _, b_e in bins], dtype=np.int64)
    return out_starts, out_stops


__all__ = [
    "ceil_snap",
    "split_center_anchored",
    "split_symmetric_distances",
    "symmetric_morgan_bins",
    "symmetric_site_cap_split",
    "symmetric_stride",
]
