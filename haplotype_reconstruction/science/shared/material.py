"""Equal-material units of a working genetic map, shared by relatedness support and pedigree resampling.

A genome axis is the working-map coordinate (Morgans) of ordered points (painting bins or family sites), in
configured contig order, with no gap between consecutive pieces of the axis. ``unit_count`` sets the nominal unit
count (whole ``unit_morgans`` pieces plus one for a final piece of at least ``tail_morgans``), and
``partition_coordinates`` partitions the axis symmetrically across those equal-length buckets via
``split_symmetric_distances`` (omitting empty buckets), assigning each occupied unit its telescoping midpoint-cut
working length. Units may straddle contigs: chromosomes assort independently, so straddling only weakens the
dependence between units.

Method: docs/methods/pedigree.md#material-units; docs/methods/relatedness.md#rl16.
"""

from __future__ import annotations

import math

import numpy as np

from .symmetry import split_symmetric_distances

__all__ = ["haldane_coordinates", "unit_count", "partition_coordinates"]


def haldane_coordinates(switch: np.ndarray, clip: float) -> np.ndarray:
    """float64 [B]: cumulative Haldane working-map coordinate (Morgans) of each of B bins from the B - 1 meiotic
    switch probabilities between them (each clipped at ``clip`` < 0.5); the first bin sits at 0."""
    distance = -0.5 * np.log1p(-2.0 * np.minimum(np.asarray(switch, dtype=np.float64), clip))
    return np.concatenate(([0.0], np.cumsum(distance)))


_SNAP_TOLERANCE = 1e-11


def unit_count(total: float, unit: float, tail: float) -> int:
    """Number of nominal units of an axis of ``total`` Morgans: one below one unit, else the whole units plus one
    for a final piece of at least ``tail`` (a shorter final piece joins the unit before it)."""
    if total <= 0.0:
        return 1
    ratio = total / unit
    whole = int(math.floor(ratio + _SNAP_TOLERANCE * max(1.0, ratio)))
    if whole <= 0:
        return 1
    remainder = total - whole * unit
    if tail <= 0.0:
        return whole + int(remainder > _SNAP_TOLERANCE * max(1.0, abs(total)))
    snap = _SNAP_TOLERANCE * max(1.0, abs(total), abs(tail))
    return whole + int(remainder + snap >= tail)


def partition_coordinates(
    coordinates: np.ndarray, unit: float, tail: float
) -> tuple[np.ndarray, tuple[tuple[int, int, float, int], ...]]:
    """Partition nondecreasing axis coordinates ``coordinates`` [P] symmetrically across ``unit_count`` equal-length
    buckets (omitting empties), with exact telescoping midpoint-cut weights summing to ``coordinates[-1] - coordinates[0]``.

    Returns the dense unit index of every point (int64 [P]) and one (first, stop, morgans, nominal) per occupied
    unit: its half-open point range, its symmetric working length (bounded by midpoint cuts between adjacent occupied
    units and by the axis endpoints), and its occupied bucket index."""
    c = np.asarray(coordinates, dtype=np.float64)
    n = len(c)
    if n == 0:
        return np.empty(0, dtype=np.int64), ()
    c0, c1 = float(c[0]), float(c[-1])
    span = c1 - c0
    count = unit_count(span, unit, tail)
    coord_scale = max(1.0, span, abs(c0), abs(c1))
    buckets = split_symmetric_distances(0, n, c - c0, c1 - c, span, count, coord_scale)
    dense = np.empty(n, dtype=np.int64)
    parts: list[tuple[int, int, float, int]] = []
    for index, (first, stop) in enumerate(buckets):
        dense[first:stop] = index
        left_edge = c0 if first == 0 else 0.5 * (float(c[first - 1]) + float(c[first]))
        right_edge = c1 if stop == n else 0.5 * (float(c[stop - 1]) + float(c[stop]))
        parts.append((first, stop, float(right_edge - left_edge), index))
    return np.ascontiguousarray(dense, dtype=np.int64), tuple(parts)
