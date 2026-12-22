"""H step: Gauss-Seidel founder-bit updates for fixed (whole-block or RLE per-bin) assignments.

Founders are updated in stable decreasing order of expected site-weighted copy usage (founders
without copies keep their alleles). Tied samples share each existing state cost uniformly over
their winning category. Homozygous states count once in evidence and twice in usage.
For founder k at site l the cost of allele 0 and 1 is summed over its carriers covering site l:
homozygous carriers (genotype 0 vs 2), carriers with a known partner j (genotype H[j, l] vs
H[j, l] + 1, reading partners already updated in this sweep) and carriers with an unknown copy
(the row-unknown costs: that copy's allele drawn from the cohort). No cost is capped. The allele
changes when the two sums differ by at least the block's ``h_step`` tie quantum (ties keep the
current allele).

Every path runs through the unified O(N L) SIMD-vectorized founder-indexed RLE sweep (1-thread
or site-tile-parallel, bit-identical across thread counts). Callers omitting ``bin_assignments``
(legacy whole-block fixtures) wrap ``assignments`` / ``tie_mask`` into a single-bin
:class:`BinAssignments`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..panel import BinAssignments
    from .workspace import FixedKWorkspace

import numpy as np
from numba import prange

from ....core.kernels import kernel, overload_table
from ....core.numerics import expansion_sum as _accurate_sum
from ..panel import whole_block_bin_assignments
from ..parameters import H_SUM_ERROR_CUTOFF, H_SUM_ERROR_FACTOR
from .assign import pair_indices


@kernel(overloads="f64[1]|i64[1], b", cache=True, nogil=True)
def usage_order(usage, reverse):
    """Positive-usage founders, decreasing usage; index ties follow the explicit algorithmic schedule."""
    k = usage.shape[0]
    order = np.arange(k, dtype=np.int64)
    if reverse:
        order = order[::-1].copy()
    for index in range(1, k):
        current = order[index]
        position = index
        while position > 0 and usage[current] > usage[order[position - 1]]:
            order[position] = order[position - 1]
            position -= 1
        order[position] = current
    positive = 0
    while positive < k and usage[order[positive]] > 0:
        positive += 1
    return order[:positive]


@kernel(overloads="f64[1], i64[1]*3", cache=True, nogil=True)
def _fractional_usage_commutes(usage, row_ptr, partner_ptr, partners):
    """No tied-usage founders share a heterozygote term, so their updates commute."""
    for founder in range(len(usage)):
        if usage[founder] <= 0:
            continue
        for entry in range(row_ptr[founder], row_ptr[founder + 1]):
            for at in range(partner_ptr[entry], partner_ptr[entry + 1]):
                if usage[founder] == usage[partners[at]]:
                    return False
    return True


@kernel(overloads="i64, f64", cache=True, inline="always", nogil=True)
def _fractional_sum_error(count, cost_bound):
    """Bound the ordinary difference's error relative to the expansion-sum difference."""
    eps = np.finfo(np.float64).eps
    if count * eps >= H_SUM_ERROR_CUTOFF:
        return np.inf
    return H_SUM_ERROR_FACTOR * eps * count * (count + 1) * cost_bound + np.finfo(np.float64).tiny


@kernel(overloads="f64, f64, i64, f64, f64", cache=True, inline="always", nogil=True)
def _fractional_guard(nll0, nll1, current, tie, error):
    """Certified allele, or -1 when the accurate-sum reference is required."""
    difference = nll0 - nll1
    if np.isfinite(error) and np.isfinite(difference):
        if abs(difference) + error < tie:
            return current
        if difference - error > tie:
            return 1
        if difference + error < -tie:
            return 0
    return -1


@kernel(overloads="f64, f64, i64, f64, f64[1]*3, f64", cache=True, inline="always", nogil=True)
def _fractional_allele(nll0, nll1, current, tie, terms0, terms1, partials, error):
    """Use ordinary sums only when their interval certifies the H-step decision."""
    value = _fractional_guard(nll0, nll1, current, tie, error)
    if value >= 0:
        return value
    nll0 = _accurate_sum(terms0, partials)
    nll1 = _accurate_sum(terms1, partials)
    if nll0 != nll1 and abs(nll0 - nll1) >= tie:
        return 0 if nll0 < nll1 else 1
    return current


@kernel(overloads="i64[1]|f64[1], b", cache=True, inline="always", nogil=True)
def _usage_schedule(usage, reverse):
    """Positive-usage update order and whether any adjacent pair shares exact usage."""
    order = usage_order(usage, reverse)
    usage_tied = False
    for pos in range(1, len(order)):
        if usage[order[pos]] == usage[order[pos - 1]]:
            usage_tied = True
            break
    return order, usage_tied


@kernel(overloads="i64*3", cache=True, inline="always", nogil=True)
def _tile_bounds(tile, tiles, length):
    t = np.int64(tile)
    return np.int64((t * length) // tiles), np.int64(((t + 1) * length) // tiles)


_S_RW = "i64[1]:ro*2, i32[1]*3, i16[1]*2"
_S_RO = "i64[1]:ro*2, i32[1]:ro*3, i16[1]:ro*2"
_T_RW = "i64[1], i32[1], i64[1]:ro*2"
_T_RO = "i64[1]:ro, i32[1]:ro, i64[1]:ro*2"
_OVERLOADS = overload_table(
    {
        "s_buckets": (f"i64, {_S_RW}, b[1]:ro", f"i64, {_S_RO}, b[1]:ro"),
        "s_prepare": (f"i64, {_S_RW}, b[1]:ro, b", f"i64, {_S_RO}, b[1]:ro, b"),
        "s_tile": ("i64[2], i64*2, i64[1], SB, f64[3]*2, f64", "i64[2], i64*2, i64[1], SB, f64[3]:ro*2, f64"),
        "s_step": (
            f"i64[2], {_S_RW}, b[1]:ro, f64[3]:ro*2, f64, b",
            f"i64[2], {_S_RO}, b[1]:ro, f64[3]:ro*2, f64, b",
        ),
        "s_step_par": f"i64[2], {_S_RO}, b[1]:ro, f64[3]:ro*2, f64, b, i64",
        "f_buckets": (
            f"i64, {_S_RW}, {_T_RW}, b[1]:ro",
            f"i64, {_S_RO}, {_T_RO}, b[1]:ro",
            f"i64, {_S_RO}, i32[1]:ro*2, i64[1]:ro*2, b[1]:ro",
        ),
        "f_prepare": (f"i64, {_S_RW}, {_T_RW}, b[1]:ro, b", f"i64, {_S_RO}, {_T_RO}, b[1]:ro, b"),
        "f_tile": ("i64[2], i64*2, i64[1], FB, f64[3]*2, f64*2", "i64[2], i64*2, i64[1], FB, f64[3]:ro*2, f64*2"),
        "f_step": (
            f"i64[2], {_S_RW}, {_T_RW}, b[1]:ro, f64[3]:ro*2, f64, b, f64",
            f"i64[2], {_S_RO}, {_T_RO}, b[1]:ro, f64[3]:ro*2, f64, b, f64",
        ),
        "f_step_par": f"i64[2], {_S_RO}, {_T_RO}, b[1]:ro, f64[3]:ro*2, f64, b, f64, i64",
    },
    SB="(i64[1]*4, i8[1], i64[1])",
    FB="(i64[1]*4, u8[1]*2, i64[1]*3)",
)


# ---------------------------------------------------------------------------------------------
# Option 4B / H4 bin-indexed O(N L) RLE Gauss-Seidel kernels (singleton & fractional)
# ---------------------------------------------------------------------------------------------
@kernel(overloads="i64[1]*4, i8[1], i64[1], i64*6", cache=True, inline="always", nogil=True)
def _push_singleton(cursor, f_sample, f_lo, f_hi, f_kind, f_partner, founder, s, lo, hi, kind, partner):
    pos = cursor[founder]
    f_sample[pos] = s
    f_lo[pos] = lo
    f_hi[pos] = hi
    f_kind[pos] = np.int8(kind)
    f_partner[pos] = partner
    cursor[founder] = pos + 1


@kernel(overloads=_OVERLOADS["s_buckets"], cache=True, nogil=True)
def _rle_singleton_buckets(k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, uninformative):
    """Build per-founder CSR segment buckets + exact int64 site-weighted usage + commuting flag."""
    n = len(uninformative)
    counts = np.zeros(k, dtype=np.int64)
    usage = np.zeros(k, dtype=np.int64)
    for s in range(n):
        if uninformative[s]:
            continue
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            a = int(seg_a[seg])
            b = int(seg_b[seg])
            w_sites = bin_stops[seg_bstop[seg] - 1] - bin_starts[seg_bstart[seg]]
            if a < k:
                usage[a] += w_sites
                counts[a] += 1
            if b < k:
                usage[b] += w_sites
                if b != a:
                    counts[b] += 1

    row_ptr = np.zeros(k + 1, dtype=np.int64)
    for f in range(k):
        row_ptr[f + 1] = row_ptr[f] + counts[f]
    total = row_ptr[k]
    f_sample = np.empty(total, dtype=np.int64)
    f_lo = np.empty(total, dtype=np.int64)
    f_hi = np.empty(total, dtype=np.int64)
    f_kind = np.empty(total, dtype=np.int8)  # 0=hom, 1=partner, 2=unknown
    f_partner = np.empty(total, dtype=np.int64)
    cursor = row_ptr[:k].copy()
    commuting = True

    for s in range(n):
        if uninformative[s]:
            continue
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            a = int(seg_a[seg])
            b = int(seg_b[seg])
            if a >= k:
                continue
            lo = bin_starts[seg_bstart[seg]]
            hi = bin_stops[seg_bstop[seg] - 1]
            if b == a:
                _push_singleton(cursor, f_sample, f_lo, f_hi, f_kind, f_partner, a, s, lo, hi, 0, a)
            elif b == k:
                _push_singleton(cursor, f_sample, f_lo, f_hi, f_kind, f_partner, a, s, lo, hi, 2, k)
            elif b < k:
                if usage[a] == usage[b]:
                    commuting = False
                _push_singleton(cursor, f_sample, f_lo, f_hi, f_kind, f_partner, a, s, lo, hi, 1, b)
                _push_singleton(cursor, f_sample, f_lo, f_hi, f_kind, f_partner, b, s, lo, hi, 1, a)

    return row_ptr, f_sample, f_lo, f_hi, f_kind, f_partner, usage, commuting


@kernel(overloads=_OVERLOADS["s_tile"], cache=True, nogil=True)
def _rle_singleton_sweep_tile(
    haplotypes, t_lo, t_hi, order, buckets, genotype_cost_by_sample, unknown_cost_by_sample, tie
):
    """SIMD-vectorized O(N * tile_len) RLE singleton sweep on sites [t_lo, t_hi)."""
    row_ptr, f_sample, f_lo, f_hi, f_kind, f_partner = buckets
    width = t_hi - t_lo
    nll0 = np.empty(width, dtype=np.float64)
    nll1 = np.empty(width, dtype=np.float64)
    cost_bits = genotype_cost_by_sample.view(np.int64)
    pick0 = np.empty(width, dtype=np.int64)
    pick1 = np.empty(width, dtype=np.int64)
    picked0 = pick0.view(np.float64)
    picked1 = pick1.view(np.float64)
    changes = 0

    for position in range(len(order)):
        founder = order[position]
        for idx in range(width):
            nll0[idx] = 0.0
            nll1[idx] = 0.0
        for entry in range(row_ptr[founder], row_ptr[founder + 1]):
            lo = f_lo[entry]
            hi = f_hi[entry]
            if hi <= t_lo or lo >= t_hi:
                continue
            if lo < t_lo:
                lo = t_lo
            if hi > t_hi:
                hi = t_hi
            seg_len = hi - lo
            base = lo - t_lo
            s = f_sample[entry]
            kind = f_kind[entry]
            dst0 = nll0[base : base + seg_len]
            dst1 = nll1[base : base + seg_len]
            if kind == 0:
                cost0 = genotype_cost_by_sample[s, 0, lo:hi]
                cost2 = genotype_cost_by_sample[s, 2, lo:hi]
                for i in range(seg_len):
                    dst0[i] += cost0[i]
                    dst1[i] += cost2[i]
            elif kind == 1:
                partner_alleles = haplotypes[f_partner[entry], lo:hi]
                bits0 = cost_bits[s, 0, lo:hi]
                bits1 = cost_bits[s, 1, lo:hi]
                bits2 = cost_bits[s, 2, lo:hi]
                for i in range(seg_len):
                    mask = -partner_alleles[i]
                    pick0[i] = (bits1[i] & mask) | (bits0[i] & ~mask)
                    pick1[i] = (bits2[i] & mask) | (bits1[i] & ~mask)
                for i in range(seg_len):
                    dst0[i] += picked0[i]
                    dst1[i] += picked1[i]
            else:
                unknown0 = unknown_cost_by_sample[s, 0, lo:hi]
                unknown1 = unknown_cost_by_sample[s, 1, lo:hi]
                for i in range(seg_len):
                    dst0[i] += unknown0[i]
                    dst1[i] += unknown1[i]
        alleles = haplotypes[founder, t_lo:t_hi]
        for o in range(width):
            current = alleles[o]
            difference = nll0[o] - nll1[o]
            if difference < 0.0:
                difference = -difference
            if difference == 0.0 or difference < tie:
                value = current
            elif nll0[o] < nll1[o]:
                value = 0
            else:
                value = 1
            alleles[o] = value
            if value != current:
                changes += 1
    return changes


@kernel(overloads=_OVERLOADS["s_prepare"], cache=True, nogil=True)
def _rle_singleton_prepare(
    k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, uninformative, reverse
):
    row_ptr, f_sample, f_lo, f_hi, f_kind, f_partner, usage, commuting = _rle_singleton_buckets(
        k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, uninformative
    )
    order, usage_tied = _usage_schedule(usage, reverse)
    return (row_ptr, f_sample, f_lo, f_hi, f_kind, f_partner), order, usage_tied, (not usage_tied) or commuting


@kernel(overloads="i64[1]*2, i8[1], i64[1], i64[1]", cache=True, nogil=True)
def _singleton_coupled_mask(row_ptr, f_lo, f_kind, f_partner, f_hi):
    """Per-founder mask of founders sharing a heterozygote segment with an equal-usage partner."""
    k = len(row_ptr) - 1
    usage = np.zeros(k, dtype=np.int64)
    for f in range(k):
        u = np.int64(0)
        for e in range(row_ptr[f], row_ptr[f + 1]):
            w = f_hi[e] - f_lo[e]
            u += (2 * w) if f_kind[e] == 0 else w
        usage[f] = u
    coupled = np.zeros(k, dtype=np.bool_)
    for f in range(k):
        uf = usage[f]
        if uf <= 0:
            continue
        for e in range(row_ptr[f], row_ptr[f + 1]):
            if f_kind[e] == 1 and usage[f_partner[e]] == uf:
                coupled[f] = True
                break
    return coupled


@kernel(overloads="f64[1], i64[1]*3", cache=True, nogil=True)
def _fractional_coupled_mask(usage, row_ptr, partner_ptr, partners):
    """Per-founder mask of founders sharing a fractional heterozygote term with an equal-usage partner."""
    k = len(usage)
    coupled = np.zeros(k, dtype=np.bool_)
    for f in range(k):
        uf = usage[f]
        if uf <= 0.0:
            continue
        for e in range(row_ptr[f], row_ptr[f + 1]):
            for at in range(partner_ptr[e], partner_ptr[e + 1]):
                if usage[partners[at]] == uf:
                    coupled[f] = True
                    break
            if coupled[f]:
                break
    return coupled


@kernel(overloads="i64[2], b[1]", cache=True, nogil=True)
def _snapshot_masked_rows(haplotypes, mask):
    """Copy rows where mask[f] is True for dynamic post-sweep commutation certification."""
    k, length = haplotypes.shape
    n_c = 0
    for f in range(k):
        if mask[f]:
            n_c += 1
    idx = np.empty(n_c, dtype=np.int64)
    snap = np.empty((n_c, length), dtype=np.int64)
    pos = 0
    for f in range(k):
        if mask[f]:
            idx[pos] = f
            for l in range(length):
                snap[pos, l] = haplotypes[f, l]
            pos += 1
    return idx, snap


@kernel(overloads="i64[2], i64[1], i64[2]", cache=True, nogil=True)
def _masked_rows_unchanged(haplotypes, idx, snap):
    """True iff every row in idx is bit-identical to its pre-sweep snapshot."""
    length = haplotypes.shape[1]
    for pos in range(len(idx)):
        f = idx[pos]
        for l in range(length):
            if haplotypes[f, l] != snap[pos, l]:
                return False
    return True


@kernel(overloads=_OVERLOADS["s_step"], cache=True, nogil=True)
def rle_singleton_step(
    haplotypes, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b,
    uninformative, genotype_cost_by_sample, unknown_cost_by_sample, tie, reverse,
):
    """One-thread RLE singleton H sweep returning (changes, usage_tied, commuting)."""
    k, length = haplotypes.shape
    buckets, order, usage_tied, commutes = _rle_singleton_prepare(
        k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, uninformative, reverse
    )
    if length == 0 or len(order) == 0:
        return 0, usage_tied, commutes
    c_idx = np.empty(0, dtype=np.int64)
    c_snap = np.empty((0, 0), dtype=np.int64)
    if not commutes:
        row_ptr, _fs, f_lo, f_hi, f_kind, f_partner = buckets
        coupled = _singleton_coupled_mask(row_ptr, f_lo, f_kind, f_partner, f_hi)
        c_idx, c_snap = _snapshot_masked_rows(haplotypes, coupled)
    changes = _rle_singleton_sweep_tile(
        haplotypes, np.int64(0), np.int64(length), order, buckets, genotype_cost_by_sample, unknown_cost_by_sample, tie
    )
    if (not commutes) and changes > 0 and _masked_rows_unchanged(haplotypes, c_idx, c_snap):
        commutes = True
    return changes, usage_tied, commutes


@kernel(overloads=_OVERLOADS["s_step_par"], cache=True, parallel=True, nogil=True)
def _rle_singleton_step_parallel(
    haplotypes, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b,
    uninformative, genotype_cost_by_sample, unknown_cost_by_sample, tie, reverse, n_tiles,
):
    """Site-tile-parallel RLE singleton H sweep (bit-identical to rle_singleton_step)."""
    k, length = haplotypes.shape
    buckets, order, usage_tied, commutes = _rle_singleton_prepare(
        k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, uninformative, reverse
    )
    if length == 0 or len(order) == 0:
        return 0, usage_tied, commutes
    c_idx = np.empty(0, dtype=np.int64)
    c_snap = np.empty((0, 0), dtype=np.int64)
    if not commutes:
        row_ptr, _fs, f_lo, f_hi, f_kind, f_partner = buckets
        coupled = _singleton_coupled_mask(row_ptr, f_lo, f_kind, f_partner, f_hi)
        c_idx, c_snap = _snapshot_masked_rows(haplotypes, coupled)
    tiles = min(length, max(1, n_tiles))
    changes = 0
    for tile in prange(tiles):
        t_lo, t_hi = _tile_bounds(np.int64(tile), np.int64(tiles), np.int64(length))
        if t_hi > t_lo:
            changes += _rle_singleton_sweep_tile(
                haplotypes, t_lo, t_hi, order, buckets, genotype_cost_by_sample, unknown_cost_by_sample, tie
            )
    if (not commutes) and changes > 0 and _masked_rows_unchanged(haplotypes, c_idx, c_snap):
        commutes = True
    return changes, usage_tied, commutes


@kernel(overloads="i64, i64, i64[1]*2, i64, u8[1]*2, i64[1]*2", cache=True, inline="always", nogil=True)
def _activate_founder(f, stamp, seen_f, active_f, n_active, seg_h, seg_u, seg_pstart, f_part):
    if seen_f[f] != stamp:
        seen_f[f] = stamp
        active_f[n_active] = f
        n_active += 1
        seg_h[f] = 0
        seg_u[f] = 0
        seg_pstart[f] = f_part[f]
    return n_active


@kernel(overloads="i64[1]*4, u8[1]*2, i64[1]*2, f64[1], i64*8, f64", cache=True, inline="always", nogil=True)
def _write_frac_entry(
    f_entry, samples, seg_lo, seg_hi, homozygous, unknown, denominator, partner_ptr, usage_terms,
    f, s, lo, hi, hom, unk, denom, p_start, u_term,
):
    e = f_entry[f]
    f_entry[f] = e + 1
    samples[e] = s
    seg_lo[e] = lo
    seg_hi[e] = hi
    homozygous[e] = np.uint8(hom)
    unknown[e] = np.uint8(unk)
    denominator[e] = denom
    partner_ptr[e] = p_start
    usage_terms[e] = u_term


@kernel(overloads=_OVERLOADS["f_buckets"], cache=True, nogil=True)
def _rle_fractional_buckets(
    k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b,
    tie_offsets, tie_states, first, second, uninformative,
):
    """Build per-founder sparse RLE entries (combining singleton and tied segments) and exact usage in O(N * segs * K^2)."""
    n = len(uninformative)
    n_pairs = len(first)
    seg_counts = np.zeros(k, dtype=np.int64)
    founder_partner_counts = np.zeros(k, dtype=np.int64)

    # Pass 1: count entries and partner slots per founder.
    seen_f = np.empty(k, dtype=np.int64)
    for f in range(k):
        seen_f[f] = -1
    stamp = 0
    for s in range(n):
        if uninformative[s]:
            continue
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            t0 = tie_offsets[seg]
            t1 = tie_offsets[seg + 1]
            if t1 == t0:
                a = int(seg_a[seg])
                b = int(seg_b[seg])
                if a < k:
                    seg_counts[a] += 1
                if b < k and b != a:
                    seg_counts[b] += 1
                    founder_partner_counts[a] += 1
                    founder_partner_counts[b] += 1
            else:
                stamp += 1
                for ti in range(t0, t1):
                    st = tie_states[ti]
                    if st < n_pairs:
                        a = first[st]
                        b = second[st]
                        if seen_f[a] != stamp:
                            seen_f[a] = stamp
                            seg_counts[a] += 1
                        if b != a:
                            if seen_f[b] != stamp:
                                seen_f[b] = stamp
                                seg_counts[b] += 1
                            founder_partner_counts[a] += 1
                            founder_partner_counts[b] += 1
                    elif st < n_pairs + k:
                        a = st - n_pairs
                        if seen_f[a] != stamp:
                            seen_f[a] = stamp
                            seg_counts[a] += 1

    row_ptr = np.zeros(k + 1, dtype=np.int64)
    f_part_ptr = np.zeros(k + 1, dtype=np.int64)
    for f in range(k):
        row_ptr[f + 1] = row_ptr[f] + seg_counts[f]
        f_part_ptr[f + 1] = f_part_ptr[f] + founder_partner_counts[f]
    total_entries = row_ptr[k]
    total_partners = f_part_ptr[k]

    samples = np.empty(total_entries, dtype=np.int64)
    seg_lo = np.empty(total_entries, dtype=np.int64)
    seg_hi = np.empty(total_entries, dtype=np.int64)
    homozygous = np.empty(total_entries, dtype=np.uint8)
    unknown = np.empty(total_entries, dtype=np.uint8)
    denominator = np.empty(total_entries, dtype=np.int64)
    partner_ptr = np.zeros(total_entries + 1, dtype=np.int64)
    partners = np.empty(total_partners, dtype=np.int64)
    usage = np.zeros(k, dtype=np.float64)
    usage_terms = np.empty(total_entries, dtype=np.float64)

    # Pass 2: single pass over (sample, segment) accumulating directly into the two active founders per state.
    f_entry = np.empty(k, dtype=np.int64)
    f_part = np.empty(k, dtype=np.int64)
    for f in range(k):
        f_entry[f] = row_ptr[f]
        f_part[f] = f_part_ptr[f]
        seen_f[f] = -1
    active_f = np.empty(k, dtype=np.int64)
    seg_h = np.empty(k, dtype=np.uint8)
    seg_u = np.empty(k, dtype=np.uint8)
    seg_pstart = np.empty(k, dtype=np.int64)
    stamp = 0

    for s in range(n):
        if uninformative[s]:
            continue
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            lo = bin_starts[seg_bstart[seg]]
            hi = bin_stops[seg_bstop[seg] - 1]
            w_sites = hi - lo
            t0 = tie_offsets[seg]
            t1 = tie_offsets[seg + 1]
            if t1 == t0:
                a = int(seg_a[seg])
                b = int(seg_b[seg])
                if a < k:
                    if b == a:
                        _write_frac_entry(
                            f_entry, samples, seg_lo, seg_hi, homozygous, unknown, denominator, partner_ptr,
                            usage_terms, a, s, lo, hi, 1, 0, 1, f_part[a], float(2 * w_sites),
                        )
                    elif b == k:
                        _write_frac_entry(
                            f_entry, samples, seg_lo, seg_hi, homozygous, unknown, denominator, partner_ptr,
                            usage_terms, a, s, lo, hi, 0, 1, 1, f_part[a], float(w_sites),
                        )
                    else:
                        pa = f_part[a]
                        partners[pa] = b
                        f_part[a] = pa + 1
                        _write_frac_entry(
                            f_entry, samples, seg_lo, seg_hi, homozygous, unknown, denominator, partner_ptr,
                            usage_terms, a, s, lo, hi, 0, 0, 1, pa, float(w_sites),
                        )
                        pb = f_part[b]
                        partners[pb] = a
                        f_part[b] = pb + 1
                        _write_frac_entry(
                            f_entry, samples, seg_lo, seg_hi, homozygous, unknown, denominator, partner_ptr,
                            usage_terms, b, s, lo, hi, 0, 0, 1, pb, float(w_sites),
                        )
            else:
                stamp += 1
                n_active = 0
                for ti in range(t0, t1):
                    st = tie_states[ti]
                    if st < n_pairs:
                        a = first[st]
                        b = second[st]
                        n_active = _activate_founder(
                            a, stamp, seen_f, active_f, n_active, seg_h, seg_u, seg_pstart, f_part
                        )
                        if a == b:
                            seg_h[a] = 1
                        else:
                            n_active = _activate_founder(
                                b, stamp, seen_f, active_f, n_active, seg_h, seg_u, seg_pstart, f_part
                            )
                            pa = f_part[a]
                            partners[pa] = b
                            f_part[a] = pa + 1
                            pb = f_part[b]
                            partners[pb] = a
                            f_part[b] = pb + 1
                    elif st < n_pairs + k:
                        a = st - n_pairs
                        n_active = _activate_founder(
                            a, stamp, seen_f, active_f, n_active, seg_h, seg_u, seg_pstart, f_part
                        )
                        seg_u[a] = 1
                denom = t1 - t0
                f_denom = float(denom)
                for idx in range(n_active):
                    f = active_f[idx]
                    h = int(seg_h[f])
                    u = int(seg_u[f])
                    p_start = seg_pstart[f]
                    _write_frac_entry(
                        f_entry, samples, seg_lo, seg_hi, homozygous, unknown, denominator, partner_ptr,
                        usage_terms, f, s, lo, hi, h, u, denom, p_start,
                        float((2 * h + u + (f_part[f] - p_start)) * w_sites) / f_denom,
                    )

    partner_ptr[total_entries] = total_partners
    for f in range(k):
        usage[f] = _accurate_sum(usage_terms[row_ptr[f] : row_ptr[f + 1]])
    commuting = _fractional_usage_commutes(usage, row_ptr, partner_ptr, partners)
    return (
        row_ptr,
        samples,
        seg_lo,
        seg_hi,
        homozygous,
        unknown,
        denominator,
        partner_ptr,
        partners,
        usage,
        commuting,
    )


def fractional_buckets(mask: np.ndarray, k: int):
    """Sparse founder/sample entries and integer state counts for a whole-block tie mask."""
    k = int(k)
    n = int(mask.shape[0])
    dummy_asg = np.full((n, 2), k, dtype=np.int64)
    rle = whole_block_bin_assignments(k, 1, dummy_asg, mask)
    first, second = pair_indices(k)
    uninf = np.zeros(n, dtype=np.bool_)
    uninf.setflags(write=False)
    row_ptr, samples, _lo, _hi, homozygous, unknown, denominator, partner_ptr, partners, usage, _comm = (
        _rle_fractional_buckets(
            k,
            rle.bin_starts,
            rle.bin_stops,
            rle.seg_offsets,
            rle.seg_bstart,
            rle.seg_bstop,
            rle.seg_a,
            rle.seg_b,
            rle.tie_offsets,
            rle.tie_states,
            first,
            second,
            uninf,
        )
    )
    return row_ptr, samples, homozygous, unknown, denominator, partner_ptr, partners, usage


@kernel(overloads=_OVERLOADS["f_tile"], cache=True, nogil=True)
def _rle_fractional_sweep_tile(haplotypes, t_lo, t_hi, order, buckets, genotype_cost, unknown_cost, tie, cost_bound):
    """SIMD-vectorized O(N * tile_len) fractional RLE sweep on [t_lo, t_hi) with certified accurate-sum fallback."""
    row_ptr, samples, seg_lo, seg_hi, homozygous, unknown, denominator, partner_ptr, partners = buckets
    n_samples = genotype_cost.shape[0]
    width = t_hi - t_lo
    terms0 = np.empty(n_samples, dtype=np.float64)
    terms1 = np.empty(n_samples, dtype=np.float64)
    partials = np.empty(n_samples, dtype=np.float64)
    counts1 = np.empty(width, dtype=np.int64)
    nll0 = np.empty(width, dtype=np.float64)
    nll1 = np.empty(width, dtype=np.float64)
    n_terms = np.empty(width, dtype=np.int64)
    is_bad = np.empty(width, dtype=np.uint8)
    enter_ptr = np.empty(width + 1, dtype=np.int64)
    leave_ptr = np.empty(width + 1, dtype=np.int64)
    enter_cur = np.empty(width, dtype=np.int64)
    leave_cur = np.empty(width, dtype=np.int64)
    active = np.empty(n_samples, dtype=np.int64)
    sample_pos = np.empty(n_samples, dtype=np.int64)
    changes = 0

    for position in range(len(order)):
        founder = order[position]
        start, stop = row_ptr[founder], row_ptr[founder + 1]
        for o in range(width):
            nll0[o] = 0.0
            nll1[o] = 0.0
            n_terms[o] = 0
        for entry in range(start, stop):
            lo = seg_lo[entry]
            hi = seg_hi[entry]
            if hi <= t_lo or lo >= t_hi:
                continue
            if lo < t_lo:
                lo = t_lo
            if hi > t_hi:
                hi = t_hi
            seg_len = hi - lo
            base = lo - t_lo
            sample = samples[entry]
            begin, end = partner_ptr[entry], partner_ptr[entry + 1]
            c1_dst = counts1[base : base + seg_len]
            for i in range(seg_len):
                c1_dst[i] = 0
            for at in range(begin, end):
                p_row = haplotypes[partners[at], lo:hi]
                for i in range(seg_len):
                    c1_dst[i] += p_row[i]
            h = float(homozygous[entry])
            u = float(unknown[entry])
            inv_denom = 1.0 / float(denominator[entry])
            n_part = end - begin
            g0 = genotype_cost[sample, 0, lo:hi]
            g1 = genotype_cost[sample, 1, lo:hi]
            g2 = genotype_cost[sample, 2, lo:hi]
            u0 = unknown_cost[sample, 0, lo:hi]
            u1 = unknown_cost[sample, 1, lo:hi]
            dst0 = nll0[base : base + seg_len]
            dst1 = nll1[base : base + seg_len]
            nt_dst = n_terms[base : base + seg_len]
            for i in range(seg_len):
                c1 = c1_dst[i]
                c0 = n_part - c1
                dst0[i] += ((h + c0) * g0[i] + c1 * g1[i] + u * u0[i]) * inv_denom
                dst1[i] += (c0 * g1[i] + (h + c1) * g2[i] + u * u1[i]) * inv_denom
                nt_dst[i] += 1

        n_bad = 0
        bad_lo = width
        bad_hi = 0
        for o in range(width):
            l = t_lo + o
            current = haplotypes[founder, l]
            error = _fractional_sum_error(n_terms[o], cost_bound)
            value = _fractional_guard(nll0[o], nll1[o], current, tie, error)
            if value < 0:
                is_bad[o] = 1
                if o < bad_lo:
                    bad_lo = o
                bad_hi = o + 1
                n_bad += 1
            else:
                is_bad[o] = 0
                haplotypes[founder, l] = value
                changes += value != current
        if n_bad == 0:
            continue

        # Sweep-line CSR over entries overlapping [b_lo, b_hi): O(E_f + width) instead of O(L_bad * E_f).
        b_lo = t_lo + bad_lo
        b_hi = t_lo + bad_hi
        span = bad_hi - bad_lo
        for i in range(span):
            enter_cur[i] = 0
            leave_cur[i] = 0
        for entry in range(start, stop):
            lo = seg_lo[entry]
            hi = seg_hi[entry]
            if hi <= b_lo or lo >= b_hi:
                continue
            elo = 0 if lo <= b_lo else lo - b_lo
            enter_cur[elo] += 1
            if hi < b_hi:
                leave_cur[hi - b_lo] += 1
        enter_ptr[0] = 0
        leave_ptr[0] = 0
        for i in range(span):
            enter_ptr[i + 1] = enter_ptr[i] + enter_cur[i]
            leave_ptr[i + 1] = leave_ptr[i] + leave_cur[i]
            enter_cur[i] = enter_ptr[i]
            leave_cur[i] = leave_ptr[i]
        enter_ids = np.empty(enter_ptr[span], dtype=np.int64)
        leave_ids = np.empty(leave_ptr[span], dtype=np.int64)
        for entry in range(start, stop):
            lo = seg_lo[entry]
            hi = seg_hi[entry]
            if hi <= b_lo or lo >= b_hi:
                continue
            elo = 0 if lo <= b_lo else lo - b_lo
            ep = enter_cur[elo]
            enter_ids[ep] = entry
            enter_cur[elo] = ep + 1
            if hi < b_hi:
                ehi = hi - b_lo
                lp = leave_cur[ehi]
                leave_ids[lp] = entry
                leave_cur[ehi] = lp + 1

        n_active = 0
        for o_rel in range(span):
            for p_idx in range(leave_ptr[o_rel], leave_ptr[o_rel + 1]):
                s = samples[leave_ids[p_idx]]
                slot = sample_pos[s]
                n_active -= 1
                if slot != n_active:
                    last_entry = active[n_active]
                    active[slot] = last_entry
                    sample_pos[samples[last_entry]] = slot
            for p_idx in range(enter_ptr[o_rel], enter_ptr[o_rel + 1]):
                entry = enter_ids[p_idx]
                sample_pos[samples[entry]] = n_active
                active[n_active] = entry
                n_active += 1
            o = bad_lo + o_rel
            if not is_bad[o]:
                continue
            l = t_lo + o
            current = haplotypes[founder, l]
            for cnt in range(n_active):
                entry = active[cnt]
                sample = samples[entry]
                begin, end = partner_ptr[entry], partner_ptr[entry + 1]
                c1 = 0
                for at in range(begin, end):
                    c1 += haplotypes[partners[at], l]
                c0 = (end - begin) - c1
                h_i = int(homozygous[entry])
                u_i = int(unknown[entry])
                denom = denominator[entry]
                terms0[cnt] = (
                    (h_i + c0) * genotype_cost[sample, 0, l]
                    + c1 * genotype_cost[sample, 1, l]
                    + u_i * unknown_cost[sample, 0, l]
                ) / denom
                terms1[cnt] = (
                    c0 * genotype_cost[sample, 1, l]
                    + (h_i + c1) * genotype_cost[sample, 2, l]
                    + u_i * unknown_cost[sample, 1, l]
                ) / denom
            value = _fractional_allele(
                nll0[o], nll1[o], current, tie, terms0[:n_active], terms1[:n_active], partials, np.inf
            )
            haplotypes[founder, l] = value
            changes += value != current
    return changes


@kernel(overloads=_OVERLOADS["f_prepare"], cache=True, nogil=True)
def _rle_fractional_prepare(
    k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b,
    tie_offsets, tie_states, first, second, uninformative, reverse,
):
    (
        row_ptr, samples, seg_lo, seg_hi, homozygous, unknown,
        denominator, partner_ptr, partners, usage, commuting,
    ) = _rle_fractional_buckets(
        k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b,
        tie_offsets, tie_states, first, second, uninformative,
    )
    order, usage_tied = _usage_schedule(usage, reverse)
    buckets = (row_ptr, samples, seg_lo, seg_hi, homozygous, unknown, denominator, partner_ptr, partners)
    return buckets, order, usage_tied, (not usage_tied) or commuting


@kernel(overloads=_OVERLOADS["f_step"], cache=True, nogil=True)
def rle_fractional_step(
    haplotypes, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b,
    tie_offsets, tie_states, first, second, uninformative, genotype_cost, unknown_cost, tie, reverse, cost_bound,
):
    """One-thread fractional RLE H sweep returning (changes, usage_tied, commuting)."""
    k, length = haplotypes.shape
    (
        row_ptr, samples, seg_lo, seg_hi, homozygous, unknown,
        denominator, partner_ptr, partners, usage, static_comm,
    ) = _rle_fractional_buckets(
        k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b,
        tie_offsets, tie_states, first, second, uninformative,
    )
    order, usage_tied = _usage_schedule(usage, reverse)
    commutes = (not usage_tied) or static_comm
    if length == 0 or len(order) == 0:
        return 0, usage_tied, commutes
    buckets = (row_ptr, samples, seg_lo, seg_hi, homozygous, unknown, denominator, partner_ptr, partners)
    c_idx = np.empty(0, dtype=np.int64)
    c_snap = np.empty((0, 0), dtype=np.int64)
    if not commutes:
        coupled = _fractional_coupled_mask(usage, row_ptr, partner_ptr, partners)
        c_idx, c_snap = _snapshot_masked_rows(haplotypes, coupled)
    changes = _rle_fractional_sweep_tile(
        haplotypes, np.int64(0), np.int64(length), order, buckets, genotype_cost, unknown_cost, tie, cost_bound
    )
    if (not commutes) and changes > 0 and _masked_rows_unchanged(haplotypes, c_idx, c_snap):
        commutes = True
    return changes, usage_tied, commutes


@kernel(overloads=_OVERLOADS["f_step_par"], cache=True, parallel=True, nogil=True)
def _rle_fractional_step_parallel(
    haplotypes, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b,
    tie_offsets, tie_states, first, second, uninformative, genotype_cost, unknown_cost,
    tie, reverse, cost_bound, n_tiles,
):
    """Site-tile-parallel fractional RLE H sweep (bit-identical to rle_fractional_step)."""
    k, length = haplotypes.shape
    (
        row_ptr, samples, seg_lo, seg_hi, homozygous, unknown,
        denominator, partner_ptr, partners, usage, static_comm,
    ) = _rle_fractional_buckets(
        k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b,
        tie_offsets, tie_states, first, second, uninformative,
    )
    order, usage_tied = _usage_schedule(usage, reverse)
    commutes = (not usage_tied) or static_comm
    if length == 0 or len(order) == 0:
        return 0, usage_tied, commutes
    buckets = (row_ptr, samples, seg_lo, seg_hi, homozygous, unknown, denominator, partner_ptr, partners)
    c_idx = np.empty(0, dtype=np.int64)
    c_snap = np.empty((0, 0), dtype=np.int64)
    if not commutes:
        coupled = _fractional_coupled_mask(usage, row_ptr, partner_ptr, partners)
        c_idx, c_snap = _snapshot_masked_rows(haplotypes, coupled)
    tiles = min(length, max(1, n_tiles))
    changes = 0
    for tile in prange(tiles):
        t_lo, t_hi = _tile_bounds(np.int64(tile), np.int64(tiles), np.int64(length))
        if t_hi > t_lo:
            changes += _rle_fractional_sweep_tile(
                haplotypes, t_lo, t_hi, order, buckets, genotype_cost, unknown_cost, tie, cost_bound
            )
    if (not commutes) and changes > 0 and _masked_rows_unchanged(haplotypes, c_idx, c_snap):
        commutes = True
    return changes, usage_tied, commutes


def update_founders(
    workspace: FixedKWorkspace,
    haplotypes: np.ndarray,
    assignments: np.ndarray,
    tie_mask: np.ndarray | None = None,
    *,
    bin_assignments: BinAssignments | None = None,
    schedule_reverse: bool = False,
    with_usage_tie: bool = False,
    with_transition_certificate: bool = False,
) -> int | tuple[int, bool] | tuple[int, bool, bool]:
    """One H sweep; an explicit schedule reverses only exact positive-usage ties.

    Runs through the unified O(N L) SIMD-vectorized bin-indexed RLE sweep (wrapping whole-block
    ``assignments`` / ``tie_mask`` as a 1-bin :class:`BinAssignments` when ``bin_assignments`` is
    omitted).
    """
    k = int(haplotypes.shape[0])
    length = int(haplotypes.shape[1])
    reverse = bool(schedule_reverse)

    if bin_assignments is not None:
        rle = bin_assignments
    else:
        if tie_mask is None:
            from .assign import tie_mask as membership

            inferred = membership(workspace, haplotypes)
            mask_arg = inferred if bool(np.any(np.count_nonzero(inferred, axis=1) > 1)) else None
        else:
            mask_arg = tie_mask
        rle = whole_block_bin_assignments(k, length, assignments, mask_arg)
    uninformative = workspace.uninformative

    has_ties = len(rle.tie_states) > 0
    threads = workspace.threads
    rle_args = (rle.bin_starts, rle.bin_stops, rle.seg_offsets, rle.seg_bstart, rle.seg_bstop, rle.seg_a, rle.seg_b)
    costs = (
        uninformative,
        workspace.genotype_cost_by_sample,
        workspace.unknown_cost_by_sample,
        workspace.h_policy.quantum(),
        reverse,
    )
    if not has_ties:
        if threads == 1:
            changes_i, tied_b, comm_b = rle_singleton_step(haplotypes, *rle_args, *costs)
        else:
            changes_i, tied_b, comm_b = _rle_singleton_step_parallel(haplotypes, *rle_args, *costs, threads * 4)
    else:
        first, second = pair_indices(k)
        tie_args = (rle.tie_offsets, rle.tie_states, first, second)
        if threads == 1:
            changes_i, tied_b, comm_b = rle_fractional_step(
                haplotypes, *rle_args, *tie_args, *costs, workspace.h_term_bound
            )
        else:
            changes_i, tied_b, comm_b = _rle_fractional_step_parallel(
                haplotypes, *rle_args, *tie_args, *costs, workspace.h_term_bound, threads * 4
            )
    changes, tied, commuting = int(changes_i), bool(tied_b), bool(comm_b)
    if with_transition_certificate:
        return changes, tied, commuting
    return (changes, tied) if with_usage_tie else changes


__all__ = [
    "update_founders",
    "usage_order",
    "fractional_buckets",
    "rle_singleton_step",
    "rle_fractional_step",
]
