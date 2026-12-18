"""Depth-conditioned read-class transitions for a single painting builder.

The two homologues have independent Poisson arrivals and Bernoulli survival.
Given the total depth n, let Q(i,j) denote the transition on one homologue
and P(n,m) the transition for the total.  Every nonbalanced class is a
single split. For source and destination splits i,j its transition
conditioned on the totals is Q(i,j) Q(n-i,m-j) / P(n,m).  The denominator
is independent of i, since the total of the survivors has a Bin(n,f) law
for every allocation of n. Conditional on either total, the split has the
fair binomial law. Thus the remaining row and column follow by conservation.

The offset pilot uses only P. Materialise class transitions once the requested
offset supports are known, retaining the entries for later batches. Each
writer has an exclusive depth slot or (slot, survival bin). No batch may
outlive the next use of its builder.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np
from numba import prange

from ...core.kernels import bounded_team, kernel

# Evaluate the original positive sum for tiny denominators or when forming a
# complement would lose at least ten decimal digits by cancellation.
_MIN_DEPTH_PROBABILITY = 1.e-260
_MIN_REMAINDER = 1.e-10


@kernel(overloads="i64[1], f64[1]*2, f64[4]*2, u8[4]", cache=True, parallel=True, nogil=True)
def _fill_depth(slots, survival, means, single, both, flags):
    bins = len(survival)
    width = single.shape[2]
    for task in prange(len(slots) * bins):
        index, b = task // bins, task % bins
        slot = slots[index]
        f = survival[b]
        arrival = means[slot] * (1. - f)
        flags[slot, b] = 0
        for j in range(2):
            table = single[slot, b] if j == 0 else both[slot, b]
            rate = arrival * (1 + j)
            table[0, 0] = math.exp(-rate)
            for m in range(1, width):
                table[0, m] = table[0, m - 1] * rate / m
            # Increasing n adds one independent opportunity to survive.
            for n in range(1, width):
                table[n, 0] = (1. - f) * table[n - 1, 0]
                for m in range(1, width):
                    table[n, m] = (1. - f) * table[n - 1, m] + f * table[n - 1, m - 1]


@kernel(overloads="i64[3], i64[1]*2, i64[2], i64[1], u8[4]", cache=True, parallel=True, nogil=True)
def _mark_offsets(depths, bins, sample_slot, support, slots, flags):
    """0 = absent, 1 = requested, 2 = materialised. Each sample uses exactly one slot."""
    samples, sites, width = depths.shape
    full = support.shape[0] == 0
    for index in prange(len(slots)):
        slot = slots[index]
        for sample in range(samples):
            if sample_slot[sample] != slot:
                continue
            for site in range(1, sites):
                b = bins[site]
                previous = width if full else support[sample, site - 1]
                current = width if full else support[sample, site]
                for left in range(previous):
                    n = depths[sample, site - 1, left]
                    for right in range(current):
                        m = depths[sample, site, right]
                        if flags[slot, b, n, m] == 0:
                            flags[slot, b, n, m] = 1


@kernel(overloads=(), cache=True, nogil=True)
def _positive_sum(table, classes, within, law, n, m, out):
    """The split sum of reads._class_tables_kernel for one unstable cell."""
    width = len(out)
    out[:, :] = 0.
    for i in range(n + 1):
        source = classes[n, i]
        for j in range(m + 1):
            out[source, classes[m, j]] += within[n, i] * (table[i, j] * table[n - i, m - j])
    for i in range(width):
        mass = 0.
        for j in range(width):
            mass += out[i, j]
        for j in range(width):
            out[i, j] = out[i, j] / mass if mass > 0. else law[m, j]


@kernel(overloads=(), cache=True, nogil=True)
def _class_transition(table, denominator, classes, within, law, split, n, m, out):
    if denominator < _MIN_DEPTH_PROBABILITY:
        _positive_sum(table, classes, within, law, n, m, out)
        return
    width = law.shape[1]
    for a in range(1, width):
        i = split[n, a]
        if i < 0:  # impossible source row
            for b in range(width):
                out[a, b] = law[m, b]
            continue
        total = 0.
        for b in range(1, width):
            j = split[m, b]
            value = table[i, j] * table[n - i, m - j] / denominator if j >= 0 else 0.
            out[a, b] = value
            total += value
        out[a, 0] = 1. - total if law[m, 0] > 0. else 0.
        if law[m, 0] > 0. and out[a, 0] < _MIN_REMAINDER:
            _positive_sum(table, classes, within, law, n, m, out)
            return
    if law[n, 0] == 0.:
        for b in range(width):
            out[0, b] = law[m, b]
        return
    # Sum_a law[n,a] T[a,b] = law[m,b]. The balanced source is class zero.
    total = 0.
    for b in range(1, width):
        incoming = 0.
        for a in range(1, width):
            incoming += law[n, a] * out[a, b]
        remaining = law[m, b] - incoming
        if law[m, b] > 0. and remaining < _MIN_REMAINDER * law[m, b]:
            _positive_sum(table, classes, within, law, n, m, out)
            return
        out[0, b] = remaining / law[n, 0]
        total += out[0, b]
    out[0, 0] = 1. - total if law[m, 0] > 0. else 0.
    if law[m, 0] > 0. and out[0, 0] < _MIN_REMAINDER:
        _positive_sum(table, classes, within, law, n, m, out)


@kernel(overloads="f64[4]*2, i64[2], f64[2]*2, i64[2], i64[1], u8[4], f64[6]",
        cache=True, parallel=True, nogil=True)
def _fill_classes(single, both, classes, within, law, split, slots, flags, output):
    bins, width = single.shape[1:3]
    for task in prange(len(slots) * bins):
        index, b = task // bins, task % bins
        slot = slots[index]
        for n in range(width):
            for m in range(width):
                if flags[slot, b, n, m] == 1:
                    _class_transition(
                        single[slot, b], both[slot, b, n, m], classes, within, law,
                        split, n, m, output[slot, b, n, m],
                    )
                    flags[slot, b, n, m] = 2


def slot_bytes(width: int, classes: int, bins: int) -> int:
    """One covering-depth slot, including two depth matrices, class matrices, flags and mean."""
    return 8 + width * width * bins * (8 * (2 + classes * classes) + 1)


class DepthSlots:
    """Mutable table storage owned by one builder. Its index is bounded by the number of slots."""

    def __init__(self, order, split_tables, capacity):
        self.order = order
        self.classes, count, self.within, self.law = split_tables
        width = len(self.law)
        self.split = np.full((width, count), -1, dtype=np.int64)
        total, first = np.tril_indices(width)
        # Only nonbalanced entries are read. Each has at most one split.
        self.split[total, self.classes[total, first]] = first
        shape = (capacity, len(order), width, width)
        self.single = np.empty(shape)
        self.both = np.empty(shape)
        self.transitions = np.empty(shape + (count, count))
        self.flags = np.empty(shape, dtype=np.uint8)
        self.means = np.empty(capacity)
        self.index: OrderedDict[int, int] = OrderedDict()
        self.nbytes = sum(a.nbytes for a in (
            self.order, self.classes, self.within, self.law, self.split,
            self.single, self.both, self.transitions, self.flags, self.means,
        ))

    def load(self, depths, means, step):
        """Map binned depths to live slots. Evict only slots not used in this batch."""
        active = set(depths)
        missing = []
        for key, mean in zip(depths, means, strict=True):
            if key in self.index:
                self.index.move_to_end(key)
                continue
            if len(self.index) == len(self.means):
                slot = self.index.pop(next(k for k in self.index if k not in active))
            else:
                slot = len(self.index)
            self.index[key] = slot
            self.means[slot] = mean
            missing.append(slot)
        if missing:
            survival = np.array([1. - min(step ** float(b), 1.) for b in self.order])
            with bounded_team(len(missing) * len(survival)):
                _fill_depth(
                    np.asarray(missing, dtype=np.int64), survival, self.means,
                    self.single, self.both, self.flags,
                )
        return np.asarray([self.index[key] for key in depths], dtype=np.int64)

    def fill(self, depths, bins, sample_slot, support):
        slots = np.unique(sample_slot)
        with bounded_team(len(slots)):
            _mark_offsets(depths, bins, sample_slot, support, slots, self.flags)
        with bounded_team(len(slots) * len(self.order)):
            _fill_classes(
                self.single, self.both, self.classes, self.within, self.law, self.split,
                slots, self.flags, self.transitions,
            )
