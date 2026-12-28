"""Ordered random families shared by every contig of a simulated replicate."""

from fractions import Fraction
from itertools import count, islice
from numbers import Integral, Real

import numpy as np

from .molecules import _profile
from .pedigree import _aliases


def _size(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 2:
        raise ValueError("cohort sizes and the first possible backcross cohort must be integers >= 2")
    return int(value)


def _fraction(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError("cohort fractions must be probabilities")
    if value not in (0, 1) and float(value) in (0, 1):
        raise ValueError("cohort fraction rounds to an endpoint in binary64")
    return float(value)


def fraction_count(size, fraction):
    """Floor a design fraction at the supplied decimal boundary."""
    return int(size * Fraction(str(fraction)))


class _Cohorts:
    """Validate dimensions before admission, without drawing any random numbers."""

    def __init__(self, *, sizes, depths, observed_fraction=1, backcross_fraction=0, backcross_start_cohort=3):
        if not isinstance(sizes, (list, tuple)) or not sizes:
            raise ValueError("supply a nonempty list of cohort sizes")
        if not isinstance(depths, (list, tuple)) or len(depths) != len(sizes):
            raise ValueError("supply one depth or null per cohort")
        self.sizes = tuple(map(_size, sizes))
        self.depths = depths
        self.start = _size(backcross_start_cohort)
        self.backcross = _fraction(backcross_fraction)
        self.children = sum(self.sizes)
        eligible = 0
        for n, depth in zip(self.sizes, depths, strict=True):
            if depth is not None:
                _profile(depth)  # Reject invalid libraries even if none of this cohort is sampled.
                eligible += n
        _fraction(observed_fraction)
        self.observed = fraction_count(eligible, observed_fraction)
        if self.observed < 3:
            raise ValueError("random cohorts must retain at least three observed individuals")

    def draw(self, founders, stream):
        """Give each child an ordered parent pair, then sample from all eligible children."""
        f = len(founders)
        parents = np.empty((self.children, 2), dtype=np.intp)
        eligible = np.empty(self.children, dtype=bool)
        depths = []
        previous, row = f, 0
        # A backcross needs the previous cohort's realized pairs. Draw each
        # cohort in bulk. Ordinary ordered pairs are uniform without replacement.
        for cohort, (n, depth) in enumerate(zip(self.sizes, self.depths, strict=True), 1):
            low, high = f + row - previous, f + row
            rng = stream(cohort, "parents")
            first, second = parents[row:row + n].T
            first[:] = rng.integers(low, high, size=n)
            second[:] = rng.integers(low, high - 1, size=n)
            second += second >= first  # Skip the first parent without rejection.
            if cohort >= self.start and self.backcross:
                back = rng.random(n) < self.backcross
                slots = rng.integers(2, size=np.count_nonzero(back))
                second[back] = parents[first[back] - f, slots]
            eligible[row:row + n] = depth is not None
            depths.extend([depth] * n)
            previous, row = n, row + n

        if self.observed < eligible.sum():
            selected = stream(0, "sample").choice(np.flatnonzero(eligible), self.observed, replace=False)
            eligible.fill(False)
            eligible[selected] = True
        # Number only visible samples so the alias range cannot reveal hidden
        # family size. The mask restores pedigree order without a sort.
        private = (f"child-{i}" for i in count())
        names = list(founders)
        names.extend(islice((name for name in private if name not in founders), self.children))
        aliases = _aliases(names, self.observed)
        offspring = [(names[f + i], names[a], names[b]) for i, (a, b) in enumerate(parents)]
        observed = [(names[f + i], alias, depths[i])
                    for i, alias in zip(np.flatnonzero(eligible), aliases, strict=True)]
        return offspring, observed


def _plan(founders, cohorts, offspring, observed):
    if offspring is not None or observed is not None:
        raise ValueError("supply cohorts or explicit offspring and observed rows, not both")
    if not isinstance(founders, dict) or len(founders) < 2:
        raise ValueError("random cohorts need at least two founders")
    if any(not isinstance(name, str) or not name for name in founders):
        raise ValueError("founder IDs must be nonempty strings")
    try:
        return _Cohorts(**cohorts)
    except TypeError as exc:
        raise ValueError("cohorts needs sizes, depths and supported controls") from exc
