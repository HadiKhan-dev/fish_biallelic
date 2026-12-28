"""Geometry shared by marker selection, family support and map resampling."""

import numpy as np

# Snap differences in cumulative genetic maps well below map resolution.
_TOL = 1e-11


def center_cells(coordinates, pitch):
    """Signed equal-width cell IDs. Ties belong to the cell nearer the centre."""
    x = np.asarray(coordinates, dtype=float)
    if not len(x):
        return np.empty(0, dtype=np.int64)
    offset = ((x - x[0]) - (x[-1] - x)) * .5
    # Include the rounding scale of any absolute offset on a short segment.
    scale = max(abs(x[0]), abs(x[-1]), x[-1] - x[0])
    snap = max(_TOL, 1e-13 * scale / pitch)
    radius = np.floor(np.abs(offset) / pitch + .5 - snap).clip(min=0)
    return np.copysign(radius, offset).astype(np.int64)


def support_units(coordinates, *, pitch=1., tail=.5):
    """Occupied half-open ranges and weights in Morgans along a pooled map.

    Concatenate contigs without intervening gaps before partitioning. A
    marker plateau stays together. Only the end cells can be merged, using
    their original weights so that reflecting the axis reverses the answer.
    """
    x = np.asarray(coordinates, dtype=float)
    n = len(x)
    if not n:
        return np.empty((0, 2), dtype=np.int64), np.empty(0)
    span = x[-1] - x[0]
    if not span:
        return np.array([[0, n]], dtype=np.int64), np.ones(1)
    cells = center_cells(x, pitch)
    cuts = np.flatnonzero(np.diff(cells)) + 1
    # Measure every cut between adjacent observed sites, even across empty cells.
    edges = ((x[cuts-1] - x[0]) + (x[cuts] - x[0])) * .5
    tol = _TOL * max(1., span, tail)
    if len(cuts):
        first = int(edges[0] + tol < tail)
        stop = len(cuts) - int(span - edges[-1] + tol < tail)
        cuts, edges = cuts[first:stop], edges[first:stop]

    # Both short ends may have the same neighbour. If two units are due,
    # keep them only when the centre strictly separates two usable halves.
    if not len(cuts) and span + tol >= pitch + tail and span > pitch + tol:
        mid = x[0] + span * .5
        k = np.searchsorted(x, mid)
        snap = _TOL * max(1., span, abs(x[0]), abs(x[-1]))
        if 0 < k < n and x[k-1] < mid - snap and x[k] > mid + snap:
            edge = .5 * ((x[k-1] - x[0]) + (x[k] - x[0]))
            if min(edge, span - edge) + snap >= tail:
                cuts, edges = np.array([k]), np.array([edge])
    bounds = np.r_[0, cuts, n]
    return np.column_stack((bounds[:-1], bounds[1:])), np.diff(np.r_[0., edges, span])
