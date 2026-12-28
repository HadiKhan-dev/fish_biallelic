"""Generating coordinates for site placement and continuous crossovers."""

from operator import index

import numpy as np

from ._arrays import check_entries
from .genetic_map import GeneticMap


class Chromosome:
    """An inclusive, 1-based bp extent with its first base at zero Morgans.

    Construction stores the map knots within the extent plus its endpoints.
    Queries accept scalars or arrays of any shape and order. Searches cost
    O(log knots) per query with no grid proportional to the bp span.
    """

    def __init__(self, genetic_map: GeneticMap, contig: str, first: int, last: int):
        check_entries((first, last))
        try:
            self.first, self.last = index(first), index(last)
        except TypeError as exc:
            raise ValueError("expected integer chromosome endpoints in bp") from exc
        if not 1 <= self.first <= self.last < np.iinfo(np.int64).max:
            raise ValueError("expected positive ordered bp with last + 1 in int64")
        if not isinstance(contig, str) or not contig:
            raise ValueError("supply a nonempty contig name")
        self.contig = contig
        curve = genetic_map._curves.get(contig)
        interior = ()
        if curve is not None:
            start = np.searchsorted(curve.knots, self.first, side="right")
            stop = np.searchsorted(curve.knots, self.last)
            interior = curve.knots[start:stop]
        self._x = np.empty(len(interior) + 1 + (self.first != self.last), np.int64)
        self._x[0], self._x[-1] = self.first, self.last
        self._x[1:-1] = interior

        # Project each piece once, including clipped pieces and uncovered
        # tails. Neither an absolute cM origin nor a per-bp rounded slope
        # should affect the genetic length used in the generating law.
        steps = genetic_map.project(contig, self._x).intervals_morgans
        self._m = np.zeros(len(self._x))
        with np.errstate(over="ignore"):
            np.cumsum(steps, dtype=np.longdouble, out=self._m[1:])
        if not np.isfinite(self.length) or np.any((steps > 0) & (self._m[1:] == self._m[:-1])):
            raise ValueError("generating map span or knot spacing outside binary64 resolution")

    @property
    def length(self) -> float:
        """Genetic distance from first to last in Morgans."""
        return float(self._m[-1])

    def _interpolate(self, x, right):
        """Interpolate within a known segment, preserving exact endpoint ties."""
        left = right - 1
        lo, hi = self._x[left], self._x[right]
        start, end = self._m[left], self._m[right]
        with np.errstate(under="ignore"):
            fraction = (x - lo) / (hi - lo)
            coordinate = start + (end - start) * fraction
        return np.where(x == hi, end, np.minimum(coordinate, end))

    def morgans(self, bp):
        """Relative Morgans at integer markers or continuous cuts in the extent."""
        x = np.asarray(bp)
        if x.dtype.kind not in "iuf" or not np.all((self.first <= x) & (x <= self.last)):
            raise ValueError("physical positions must lie within the chromosome")
        if self.first == self.last:
            return np.zeros(x.shape)[()]
        # Subtract the integer origin before conversion, even near int64 max.
        x = x.astype(np.float64 if x.dtype.kind == "f" else np.int64, copy=False)
        right = np.maximum(1, np.searchsorted(self._x, x))
        return self._interpolate(x, right)[()]

    def _inverse(self, target):
        """Locate strictly positive, attainable targets on a rising piece."""
        right = np.searchsorted(self._m, target, side="left")
        start = self._m[right - 1]
        with np.errstate(under="ignore"):
            fraction = (target - start) / (self._m[right] - start)
            offset = fraction * (self._x[right] - self._x[right - 1])
        return right, offset

    def bp(self, morgans):
        """Continuous bp at a coordinate in [0, length], leftmost on a plateau."""
        target = np.asarray(morgans, dtype=np.float64)
        if not np.all((0 <= target) & (target <= self.length)):
            raise ValueError("genetic coordinates must lie within the chromosome")
        if self.last > 2**53:
            raise ValueError("continuous crossover positions require bp within binary64 integer resolution")
        result = np.full(target.shape, self.first, np.float64)
        positive = target > 0
        if np.any(positive):
            t = target[positive]
            right, offset = self._inverse(t)
            predicted = self._x[right - 1] + offset
            # A cut owns the marker at equality. Round into the correct
            # (previous base, first reached base] even at a plateau edge.
            reached = self._first(t, right, offset)
            result[positive] = np.clip(predicted, np.nextafter(reached - 1., np.inf), reached)
        return result[()]

    def _first(self, target, right, offset):
        """Check the two integer neighbours of the inverse in the forward map."""
        lo, hi = self._x[right - 1], self._x[right]
        # A span close to int64 max can round up to 2**63 as a float.
        step = np.ceil(offset).astype(np.uint64)
        guess = lo + np.clip(step, 1, (hi - lo).astype(np.uint64)).astype(np.int64)
        lo = np.where(self._interpolate(guess - 1, right) < target, guess - 1, lo)
        hi = np.where(self._interpolate(guess, right) >= target, guess, hi)
        # Only unresolved rows need bisection. The next midpoint depends
        # on the last comparison and at most 63 halvings suffice for int64.
        pending = np.flatnonzero(hi - lo > 1)
        while pending.size:
            mid = lo[pending] + (hi[pending] - lo[pending]) // 2
            before = self._interpolate(mid, right[pending]) < target[pending]
            lo[pending[before]] = mid[before]
            hi[pending[~before]] = mid[~before]
            pending = pending[hi[pending] - lo[pending] > 1]
        return hi

    def first_at(self, morgans):
        """First int64 bp reaching at least this coordinate, or last + 1."""
        target = np.asarray(morgans, dtype=np.float64)
        if np.isnan(target).any():
            raise ValueError("expected genetic coordinates")
        result = np.full(target.shape, self.first, np.int64)
        result[target > self.length] = self.last + 1
        inside = (target > 0) & (target <= self.length)
        if np.any(inside):
            t = target[inside]
            result[inside] = self._first(t, *self._inverse(t))
        return result[()]
