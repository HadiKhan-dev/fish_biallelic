"""Bounded bidirectional search for intact founder histories in a component batch.

Linker scores only propose histories. They are not additional observations in
the chromosome likelihood. Each live row takes one local label per component.
"""

from dataclasses import dataclass
from math import fsum
from operator import index

import numpy as np

from .path_search import _SCORE_TOLERANCE

# Histories per endpoint on the first pass, independent of the
# inferred founder count. One source for search and admission.
OPENING = 32


@dataclass(frozen=True)
class Cut:
    """One label's competition at an extension or revisit, in original coordinates."""

    direction: int
    revisit: bool
    column: int
    row: int
    quota: int
    total: int
    kept: int
    last: float
    next_score: float | None
    tied: bool


@dataclass(frozen=True)
class Archive:
    """Unique complete paths and their proposal scores, plus the actual search scope."""

    paths: np.ndarray
    scores: np.ndarray
    quota: int
    overrides: dict
    cuts: tuple[Cut, ...]
    forward: int  # unique complete words retained in the forward traversal
    reverse: int

    @property
    def tested(self):
        """Number of distinct substitutions at their respective endpoint competitions."""
        return sum(c.total for c in self.cuts)

    @property
    def truncated(self):
        return any(c.kept < c.total for c in self.cuts)

    @property
    def ties(self):
        """Only score classes split by a quota."""
        return tuple(c for c in self.cuts if c.tied)

    def pressure(self, indices):
        """Selected multiplicities at endpoints that discarded some histories."""
        selected = self.paths[np.asarray(indices, dtype=np.int64)]
        used = {(c.column, c.row) for c in self.cuts if c.kept < c.total}
        counts = {}
        for column in range(self.paths.shape[1]):
            for row, n in enumerate(np.bincount(selected[:, column])):
                if n and (column, row) in used:
                    counts[column, row] = int(n)
        return counts


def _mesh(widths, edges, horizon):
    """Each active endpoint shares half its unit of weight over incident edges."""
    if not len(widths) or min(widths) < 1:
        raise ValueError("expected positive component widths")
    if horizon is not None and not horizon >= 1.:
        raise ValueError("expected a gap horizon of at least one component")
    left = [[] for _ in widths]
    right = [[] for _ in widths]
    active = []
    for i, j in sorted(edges):
        if not 0 <= i < j < len(widths):
            raise ValueError("expected a pair of increasing component indices")
        value = np.asarray(edges[i, j], dtype=np.float64)
        if value.shape != (widths[i], widths[j]) or not np.isfinite(value).all():
            raise ValueError("expected one finite log transition per label pair")
        weight = 1. if horizon is None else max(0., 1.-(j-i-1)/horizon)**2
        if weight:
            right[i].append(weight)
            left[j].append(weight)
            active.append((i, j, weight, value))
    out = list(map(fsum, right))
    inc = list(map(fsum, left))
    return [(i, j, .5*(w/out[i] + w/inc[j])*value) for i, j, w, value in active]


def _score(paths, mesh):
    values = np.zeros(len(paths))
    for i, j, matrix in mesh:
        values += matrix[paths[:, i], paths[:, j]]
    return values


def score_paths(paths, widths, edges, *, horizon=None):
    """Rescore arbitrary proposals using exactly the original incoming/outgoing weights."""
    rows = np.atleast_2d(np.asarray(paths, dtype=np.int64))
    if rows.shape[1] != len(widths) or np.any(rows < 0) or np.any(rows >= widths):
        raise ValueError("path label outside the component dictionary")
    return _score(rows, _mesh(widths, edges, horizon))


def _select(values, quota):
    """Fill a label's quota. Use content order only inside the split score class.

    Rows are already lexicographic in traversal order. Gaps that exceed
    tolerance isolate the class containing the cutoff. Inside that run,
    anchor each class at its best score, avoiding transitive near-ties.
    """
    if len(values) <= quota:
        return slice(None), float(values.min()), None, False
    order = np.argpartition(-values, (quota-1, quota))
    last, another = map(float, values[order[quota-1:quota+1]])
    if last-another > _SCORE_TOLERANCE:
        return order[:quota], last, another, False

    # Only a close boundary needs the full sequence of anchored classes.
    order = np.argsort(-values, kind="stable")
    cost = -values[order]
    gaps = np.flatnonzero(np.diff(cost[:quota]) > _SCORE_TOLERANCE)
    start = int(gaps[-1])+1 if len(gaps) else 0
    while start < quota:
        end = int(np.searchsorted(cost, cost[start]+_SCORE_TOLERANCE, side="right"))
        if end > quota:
            order[start:end].sort()
            last = float(values[order[:quota]].min())
            another = float(values[order[quota:]].max())
            return order[:quota], last, another, True
        start = end
    return order[:quota], last, another, False


def _unique(rows):
    """Deduplicate in numeric order with integer keys, avoiding record comparisons."""
    ordered = rows[np.lexsort(rows[:, ::-1].T)]
    changed = np.any(ordered[1:] != ordered[:-1], axis=1)
    return ordered[np.r_[True, changed]]


def _walk(widths, mesh, limits, direction, cuts):
    """Extend prefixes, then replace each entire column given both flanks.

    Erasing the column before deduplication retains exactly one copy of
    each possible context. At the revisit every site-dependent term is
    re-evaluated on that context. Only complete paths enter the archive.
    """
    size = len(widths)
    live = np.zeros((1, size), dtype=np.int64)
    saved = []
    for step in range(2*size):
        revisit = step >= size
        at = 2*size-1-step if revisit else step
        if revisit:
            live[:, at] = 0
        # Lexicographic deduplication fixes a reproducible order for quota ties.
        live = _unique(live)
        fixed, incident = [], []
        for i, j, table in mesh:
            if not revisit and j > at:
                continue
            if i == at:
                incident.append((j, table))
            elif j == at:
                incident.append((i, table.T))
            else:
                fixed.append((i, j, table))
        base = _score(live, fixed)
        column = at if direction == 1 else size-1-at
        capacity = sum(min(q, len(live)) for q in limits[column])
        result = np.empty((capacity, size), dtype=np.int64)
        pos = 0
        for row, quota in enumerate(limits[column]):
            # One extension plane at a time. No K by (quota times K) path tensor.
            values = base.copy()
            for other, table in incident:
                values += table[row, live[:, other]]
            keep, last, another, tied = _select(values, quota)
            count = min(len(values), quota)
            result[pos:pos+count] = live[keep]
            result[pos:pos+count, at] = row
            cuts.append(Cut(direction, revisit, column, row, quota, len(values), count, last, another, tied))
            pos += count
        live = result
        if step >= size-1:
            saved.append(live[:, ::direction].copy())
    return _unique(np.vstack(saved))


def beam(widths, edges, quota=OPENING, *, overrides=None, horizon=None):
    """Search a bounded batch of components and return the deduplicated archive.

    edges[i,j] contains a log transition matrix with the lower component
    first. The optional horizon is in component steps. A repeated endpoint
    can be given more room with overrides[(column, row)]. No other width
    restriction is imposed. For a fixed batch and Q total slots in its
    widest column, work is O(K² + K Q log(1+Q)), space O(K² + Q). With total
    quota at most quadratic in the panel width this respects the K budget.
    """
    widths = tuple(map(index, widths))
    mesh = _mesh(widths, edges, horizon)
    quota = index(quota)
    if quota < 1:
        raise ValueError("expected a positive endpoint quota")
    limits = [[quota]*w for w in widths]
    overrides = {} if overrides is None else dict(overrides)
    for (i, r), value in overrides.items():
        if not 0 <= i < len(widths) or not 0 <= r < widths[i] or index(value) < 1:
            raise ValueError("expected a valid endpoint and positive quota")
        limits[i][r] = index(value)
    cuts = []
    first = _walk(widths, mesh, limits, 1, cuts)
    end = len(widths)-1
    mirror = sorted((end-j, end-i, table.T) for i, j, table in mesh)
    second = _walk(widths, mirror, limits, -1, cuts)
    paths = _unique(np.vstack((first, second)))
    scores = _score(paths, mesh)
    order = np.argsort(-scores, kind="stable")
    return Archive(paths[order], scores[order], quota, overrides, tuple(cuts), len(first), len(second))
