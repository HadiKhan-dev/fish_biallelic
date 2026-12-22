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
        one_mf = 1. - f
        arrival = means[slot] * one_mf
        flags[slot, b] = 0
        for j in range(2):
            table = single[slot, b] if j == 0 else both[slot, b]
            rate = arrival * (1 + j)
            if rate <= 600.0:
                table[0, 0] = math.exp(-rate)
                for m in range(1, width):
                    table[0, m] = table[0, m - 1] * rate / m
            else:
                # Log-space peak seed eliminates exp(-rate) underflow at extreme covering means (>= 300).
                m0 = int(rate)
                if m0 >= width:
                    m0 = width - 1
                lp = m0 * math.log(rate) - rate - math.lgamma(m0 + 1.0)
                table[0, m0] = 0.0 if lp < -745.0 else math.exp(lp)
                for m in range(m0 - 1, -1, -1):
                    table[0, m] = table[0, m + 1] * (m + 1) / rate
                for m in range(m0 + 1, width):
                    table[0, m] = table[0, m - 1] * rate / m
            # Increasing n adds one independent opportunity to survive.
            for n in range(1, width):
                table[n, 0] = one_mf * table[n - 1, 0]
                for m in range(1, width):
                    table[n, m] = one_mf * table[n - 1, m] + f * table[n - 1, m - 1]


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


@kernel(overloads="i64[3], i64[1]*4, f64[1]*2, i64[2], i64[1], i64, u8[4]", cache=True, parallel=True, nogil=True)
def _mark_offsets_sites(depths, sindex, sindex_hi, dbin, dbin_hi, sweight, dweight, support, sites_chunk, b_offset, flags):
    """Mark only the (slot, local_bin, n0, n1) transitions touched by ``sites_chunk`` for lazy bin-streamed slots."""
    samples, _, width = depths.shape
    n_slots, n_local_bins = flags.shape[0], flags.shape[1]
    full = support.shape[0] == 0
    n_chunk = sites_chunk.shape[0]
    for slot in prange(n_slots):
        for sample in range(samples):
            d0 = dbin[sample]
            d1 = dbin_hi[sample]
            wd = dweight[sample]
            use_d0 = d0 == slot
            use_d1 = wd > 0.0 and d1 == slot
            if not (use_d0 or use_d1):
                continue
            for idx in range(n_chunk):
                site = sites_chunk[idx]
                b0 = sindex[site] - b_offset
                b1 = sindex_hi[site] - b_offset
                ws = sweight[site]
                has_b0 = 0 <= b0 < n_local_bins
                has_b1 = ws > 0.0 and 0 <= b1 < n_local_bins
                if not (has_b0 or has_b1):
                    continue
                previous = width if full else support[sample, site - 1]
                current = width if full else support[sample, site]
                for left in range(previous):
                    n = depths[sample, site - 1, left]
                    for right in range(current):
                        m = depths[sample, site, right]
                        if has_b0 and flags[slot, b0, n, m] == 0:
                            flags[slot, b0, n, m] = 1
                        if has_b1 and flags[slot, b1, n, m] == 0:
                            flags[slot, b1, n, m] = 1


@kernel(overloads="f64[2], i64[2], f64[2]*2, i64*2, f64[2]", cache=True, nogil=True)
def _positive_sum(table, classes, within, law, n, m, out):
    """The split sum of reads._class_tables_kernel for one unstable cell, using exact i <-> n - i symmetry."""
    width = len(out)
    half = (width - 1) >> 1
    out[:, :] = 0.0
    n_half = n >> 1
    for i in range(n_half + 1):
        source = classes[n, i]
        ni = n - i
        w_i = within[n, i]
        if i == ni:
            for j in range(m + 1):
                out[source, classes[m, j]] += w_i * (table[i, j] * table[ni, m - j])
        elif source == 0:
            for j in range(m + 1):
                dst = classes[m, j]
                val = w_i * (table[i, j] * table[ni, m - j])
                out[0, dst] += val
                if dst == 0:
                    out[0, 0] += val
                elif dst <= half:
                    out[0, dst + half] += val
                else:
                    out[0, dst - half] += val
        else:
            dual_src = source + half if source <= half else source - half
            for j in range(m + 1):
                dst = classes[m, j]
                val = w_i * (table[i, j] * table[ni, m - j])
                out[source, dst] += val
                if dst == 0:
                    out[dual_src, 0] += val
                elif dst <= half:
                    out[dual_src, dst + half] += val
                else:
                    out[dual_src, dst - half] += val
    for i in range(width):
        mass = 0.0
        for j in range(width):
            mass += out[i, j]
        if mass > 0.0:
            inv_mass = 1.0 / mass
            for j in range(width):
                out[i, j] *= inv_mass
        else:
            for j in range(width):
                out[i, j] = law[m, j]


@kernel(overloads="f64[2], f64, i64[2], f64[2]*2, i64[2], i64*2, f64[2]", cache=True, nogil=True)
def _class_transition(table, denominator, classes, within, law, split, n, m, out):
    """Exact depth-conditioned class transition using homologue symmetry and O(n+m) targeted positive sums."""
    if denominator < _MIN_DEPTH_PROBABILITY:
        _positive_sum(table, classes, within, law, n, m, out)
        return
    width = law.shape[1]
    half = (width - 1) >> 1
    minor = half - 1
    inv_den = 1.0 / denominator
    # Contiguous range [j_lo, j_hi] of balanced splits at depth m (classes[m, j] == 0).
    if m > 2 * minor + 1:
        j_lo = minor + 1
        j_hi = m - minor - 1
    elif (m & 1) == 0:
        j_lo = m >> 1
        j_hi = j_lo
    else:
        j_lo = 1
        j_hi = 0
    if n > 2 * minor + 1:
        i_lo = minor + 1
        i_hi = n - minor - 1
    elif (n & 1) == 0:
        i_lo = n >> 1
        i_hi = i_lo
    else:
        i_lo = 1
        i_hi = 0

    # Homologue symmetry: rows a in [1..half] mirror identically into rows a + half with swapped destination halves.
    for a in range(1, half + 1):
        a_dual = a + half
        i = split[n, a]
        if i < 0:
            for b in range(width):
                out[a, b] = law[m, b]
                out[a_dual, b] = law[m, b]
            continue
        ni = n - i
        total = 0.0
        for b in range(1, half + 1):
            b_dual = b + half
            j = split[m, b]
            if j >= 0:
                v_same = table[i, j] * table[ni, m - j] * inv_den
                j_dual = m - j
                v_cross = table[i, j_dual] * table[ni, j] * inv_den
            else:
                v_same = 0.0
                v_cross = 0.0
            out[a, b] = v_same
            out[a, b_dual] = v_cross
            out[a_dual, b] = v_cross
            out[a_dual, b_dual] = v_same
            total += v_same + v_cross
        if law[m, 0] > 0.0:
            rem0 = 1.0 - total
            if rem0 < _MIN_REMAINDER:
                # Exact O(m) positive sum over balanced destination splits only (avoids O(n * m) fallback).
                acc0 = 0.0
                for j in range(j_lo, j_hi + 1):
                    acc0 += table[i, j] * table[ni, m - j]
                val0 = acc0 * inv_den
                row_mass = total + val0
                if row_mass > 0.0:
                    inv_r = 1.0 / row_mass
                    val0 *= inv_r
                    for b in range(1, width):
                        out[a, b] *= inv_r
                        out[a_dual, b] *= inv_r
                else:
                    for b in range(width):
                        out[a, b] = law[m, b]
                        out[a_dual, b] = law[m, b]
                    continue
                rem0 = val0
            out[a, 0] = rem0
            out[a_dual, 0] = rem0
        else:
            out[a, 0] = 0.0
            out[a_dual, 0] = 0.0

    if law[n, 0] == 0.0:
        for b in range(width):
            out[0, b] = law[m, b]
        return

    # Balanced source row (class 0): symmetric across destination halves (out[0, b] == out[0, b + half]).
    inv_law_n0 = 1.0 / law[n, 0]
    total = 0.0
    need_renorm = False
    for b in range(1, half + 1):
        b_dual = b + half
        if law[m, b] <= 0.0:
            out[0, b] = 0.0
            out[0, b_dual] = 0.0
            continue
        incoming = 0.0
        for a in range(1, half + 1):
            incoming += law[n, a] * (out[a, b] + out[a, b_dual])
        remaining = law[m, b] - incoming
        if remaining < _MIN_REMAINDER * law[m, b]:
            # Exact O(n) positive sum over balanced source splits only.
            j = split[m, b]
            acc_b = 0.0
            for i in range(i_lo, i_hi + 1):
                acc_b += within[n, i] * (table[i, j] * table[n - i, m - j])
            v0b = acc_b * inv_den
            need_renorm = True
        else:
            v0b = remaining * inv_law_n0
        out[0, b] = v0b
        out[0, b_dual] = v0b
        total += 2.0 * v0b

    if law[m, 0] > 0.0:
        rem00 = 1.0 - total
        if rem00 < _MIN_REMAINDER:
            # Exact symmetric positive sum over balanced (i, j) pairs only.
            acc00 = 0.0
            i_mid = n >> 1
            for i in range(i_lo, i_mid + 1):
                ni = n - i
                w_i = within[n, i] if i == ni else 2.0 * within[n, i]
                s_row = 0.0
                for j in range(j_lo, j_hi + 1):
                    s_row += table[i, j] * table[ni, m - j]
                acc00 += w_i * s_row
            rem00 = acc00 * inv_den
            need_renorm = True
        out[0, 0] = rem00
    else:
        out[0, 0] = 0.0

    if need_renorm:
        row_mass = out[0, 0] + total
        if row_mass > 0.0:
            inv_r = 1.0 / row_mass
            for b in range(width):
                out[0, b] *= inv_r
        else:
            for b in range(width):
                out[0, b] = law[m, b]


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
