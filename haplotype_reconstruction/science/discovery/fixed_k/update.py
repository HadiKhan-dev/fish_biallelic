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

When :class:`BinAssignments` is supplied (Option 4B / H4 switch-aware A-step), single-segment
untied panels hit the existing vectorized whole-block sweep; switching or tied panels run an
O(N L) founder-indexed RLE sweep (1-thread or site-tile-parallel, bit-identical across thread
counts).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..panel import BinAssignments
    from .workspace import FixedKWorkspace

import numba
import numpy as np
from numba import prange

from ....core.kernels import kernel
from ....core.numerics import expansion_sum as _accurate_sum
from ..parameters import H_SUM_ERROR_CUTOFF, H_SUM_ERROR_FACTOR
from .assign import pair_indices


@kernel(
    overloads=(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.int64,
        ),
        (
            numba.types.Array(numba.int64, 2, "C", readonly=True),
            numba.int64,
        ),
    ),
    cache=True,
    nogil=True,
)
def founder_buckets(assignments, k):
    """Every founder's carriers by bucket in ascending sample order, and usage (copies)."""
    n = assignments.shape[0]
    unknown = k
    homozygous = np.empty((k, n), dtype=np.int64)
    with_partner = np.empty((k, n), dtype=np.int64)
    with_unknown = np.empty((k, n), dtype=np.int64)
    partner = np.empty((k, n), dtype=np.int64)
    n_homozygous = np.zeros(k, dtype=np.int64)
    n_with_partner = np.zeros(k, dtype=np.int64)
    n_with_unknown = np.zeros(k, dtype=np.int64)
    usage = np.zeros(k, dtype=np.int64)
    for s in range(n):
        a0 = assignments[s, 0]
        a1 = assignments[s, 1]
        if a0 != unknown:
            usage[a0] += 1
        if a1 != unknown:
            usage[a1] += 1
        if a0 != unknown:
            if a0 == a1:
                homozygous[a0, n_homozygous[a0]] = s
                n_homozygous[a0] += 1
            elif a1 == unknown:
                with_unknown[a0, n_with_unknown[a0]] = s
                n_with_unknown[a0] += 1
            else:
                with_partner[a0, n_with_partner[a0]] = s
                partner[a0, n_with_partner[a0]] = a1
                n_with_partner[a0] += 1
        if a1 != unknown and a1 != a0:
            with_partner[a1, n_with_partner[a1]] = s
            partner[a1, n_with_partner[a1]] = a0
            n_with_partner[a1] += 1
    return (homozygous, with_partner, with_unknown, partner, n_homozygous, n_with_partner, n_with_unknown, usage)


@kernel(
    overloads=(
        (
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.bool,
        ),
        (
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.bool,
        ),
    ),
    cache=True,
    nogil=True,
)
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


@kernel(
    overloads=(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 3, "C", readonly=False),
            numba.types.Array(numba.float64, 3, "C", readonly=False),
            numba.float64,
        ),
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.float64,
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _sweep_site_parallel(
    haplotypes,
    order,
    homozygous,
    with_partner,
    with_unknown,
    partner,
    n_homozygous,
    n_with_partner,
    n_with_unknown,
    genotype_cost,
    unknown_cost,
    tie,
):
    """Ordered sweep, parallel over sites; costs laid out (L, N, c)."""
    length = haplotypes.shape[1]
    changes = 0
    for l in prange(length):
        for position in range(order.shape[0]):
            k = order[position]
            current = haplotypes[k, l]
            nll0 = 0.0
            nll1 = 0.0
            for index in range(n_homozygous[k]):
                s = homozygous[k, index]
                nll0 += genotype_cost[l, s, 0]
                nll1 += genotype_cost[l, s, 2]
            for index in range(n_with_partner[k]):
                s = with_partner[k, index]
                partner_allele = haplotypes[partner[k, index], l]
                nll0 += genotype_cost[l, s, partner_allele]
                nll1 += genotype_cost[l, s, partner_allele + 1]
            for index in range(n_with_unknown[k]):
                s = with_unknown[k, index]
                nll0 += unknown_cost[l, s, 0]
                nll1 += unknown_cost[l, s, 1]
            difference = nll0 - nll1
            if difference < 0.0:
                difference = -difference
            if difference < tie:
                value = current
            elif nll0 < nll1:
                value = 0
            else:
                value = 1
            haplotypes[k, l] = value
            if value != current:
                changes += 1
    return changes


@kernel(
    overloads=(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 3, "C", readonly=False),
            numba.types.Array(numba.float64, 3, "C", readonly=False),
            numba.float64,
        ),
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def sweep_one_thread(
    haplotypes,
    order,
    homozygous,
    with_partner,
    with_unknown,
    partner,
    n_homozygous,
    n_with_partner,
    n_with_unknown,
    genotype_cost_by_sample,
    unknown_cost_by_sample,
    tie,
):
    """Ordered sweep on one thread, founder-outer and site-inner over (N, c, L) tables."""
    length = haplotypes.shape[1]
    nll0 = np.empty(length, dtype=np.float64)
    nll1 = np.empty(length, dtype=np.float64)
    cost_bits = genotype_cost_by_sample.view(np.int64)
    pick0 = np.empty(length, dtype=np.int64)
    pick1 = np.empty(length, dtype=np.int64)
    picked0 = pick0.view(np.float64)
    picked1 = pick1.view(np.float64)
    changes = 0
    for position in range(order.shape[0]):
        k = order[position]
        for l in range(length):
            nll0[l] = 0.0
            nll1[l] = 0.0
        for index in range(n_homozygous[k]):
            s = homozygous[k, index]
            cost0 = genotype_cost_by_sample[s, 0]
            cost2 = genotype_cost_by_sample[s, 2]
            for l in range(length):
                nll0[l] += cost0[l]
                nll1[l] += cost2[l]
        for index in range(n_with_partner[k]):
            s = with_partner[k, index]
            partner_alleles = haplotypes[partner[k, index]]
            bits0 = cost_bits[s, 0]
            bits1 = cost_bits[s, 1]
            bits2 = cost_bits[s, 2]
            for l in range(length):
                mask = -partner_alleles[l]
                pick0[l] = (bits1[l] & mask) | (bits0[l] & ~mask)
                pick1[l] = (bits2[l] & mask) | (bits1[l] & ~mask)
            for l in range(length):
                nll0[l] += picked0[l]
                nll1[l] += picked1[l]
        for index in range(n_with_unknown[k]):
            s = with_unknown[k, index]
            unknown0 = unknown_cost_by_sample[s, 0]
            unknown1 = unknown_cost_by_sample[s, 1]
            for l in range(length):
                nll0[l] += unknown0[l]
                nll1[l] += unknown1[l]
        alleles = haplotypes[k]
        for l in range(length):
            current = alleles[l]
            difference = nll0[l] - nll1[l]
            if difference < 0.0:
                difference = -difference
            if difference < tie:
                value = current
            elif nll0[l] < nll1[l]:
                value = 0
            else:
                value = 1
            alleles[l] = value
            if value != current:
                changes += 1
    return changes


@kernel(
    overloads=(
        (
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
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


@kernel(
    overloads=(
        (
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _singleton_usage_commutes(usage, partner, n_with_partner):
    for founder in range(len(usage)):
        if usage[founder] <= 0:
            continue
        for entry in range(n_with_partner[founder]):
            if usage[founder] == usage[partner[founder, entry]]:
                return False
    return True


@kernel(
    overloads=(
        (
            numba.types.Array(numba.uint8, 2, "C", readonly=False),
            numba.int64,
        ),
    ),
    cache=True,
    nogil=True,
)
def fractional_buckets(mask, k):
    """Sparse founder/sample entries and integer state counts, with expected-copy usage."""
    n = mask.shape[0]
    n_pairs = k * (k + 1) // 2
    pair_a = np.empty(n_pairs, dtype=np.int64)
    pair_b = np.empty(n_pairs, dtype=np.int64)
    state = 0
    for a in range(k):
        for b in range(a, k):
            pair_a[state] = a
            pair_b[state] = b
            state += 1

    sizes = np.zeros(n, dtype=np.int64)
    seg_counts = np.zeros(k, dtype=np.int64)
    founder_partner_counts = np.zeros(k, dtype=np.int64)
    seen_f = np.empty(k, dtype=np.int64)
    for f in range(k):
        seen_f[f] = -1

    # Pass 1: count entries and partners per founder directly from active states.
    for s in range(n):
        sz = 0
        for st in range(n_pairs):
            if mask[s, st] != 0:
                sz += 1
                a = pair_a[st]
                b = pair_b[st]
                if seen_f[a] != s:
                    seen_f[a] = s
                    seg_counts[a] += 1
                if b != a:
                    if seen_f[b] != s:
                        seen_f[b] = s
                        seg_counts[b] += 1
                    founder_partner_counts[a] += 1
                    founder_partner_counts[b] += 1
        for f in range(k):
            if mask[s, n_pairs + f] != 0:
                sz += 1
                if seen_f[f] != s:
                    seen_f[f] = s
                    seg_counts[f] += 1
        if mask[s, n_pairs + k] != 0:
            sz += 1
        sizes[s] = sz

    row_ptr = np.zeros(k + 1, dtype=np.int64)
    f_part_ptr = np.zeros(k + 1, dtype=np.int64)
    for f in range(k):
        row_ptr[f + 1] = row_ptr[f] + seg_counts[f]
        f_part_ptr[f + 1] = f_part_ptr[f] + founder_partner_counts[f]
    total_entries = row_ptr[k]
    total_partners = f_part_ptr[k]

    samples = np.empty(total_entries, dtype=np.int64)
    homozygous = np.empty(total_entries, dtype=np.uint8)
    unknown = np.empty(total_entries, dtype=np.uint8)
    denominator = np.empty(total_entries, dtype=np.int64)
    partner_ptr = np.empty(total_entries + 1, dtype=np.int64)
    partners = np.empty(total_partners, dtype=np.int64)
    usage = np.zeros(k, dtype=np.float64)
    usage_terms = np.empty(total_entries, dtype=np.float64)

    # Pass 2: single sample-outer scatter directly into the active founders' buckets.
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

    for s in range(n):
        n_active = 0
        for st in range(n_pairs):
            if mask[s, st] != 0:
                a = pair_a[st]
                b = pair_b[st]
                if seen_f[a] != s:
                    seen_f[a] = s
                    active_f[n_active] = a
                    n_active += 1
                    seg_h[a] = 0
                    seg_u[a] = 0
                    seg_pstart[a] = f_part[a]
                if a == b:
                    seg_h[a] = 1
                else:
                    if seen_f[b] != s:
                        seen_f[b] = s
                        active_f[n_active] = b
                        n_active += 1
                        seg_h[b] = 0
                        seg_u[b] = 0
                        seg_pstart[b] = f_part[b]
                    pa = f_part[a]
                    partners[pa] = b
                    f_part[a] = pa + 1
                    pb = f_part[b]
                    partners[pb] = a
                    f_part[b] = pb + 1
        for f in range(k):
            if mask[s, n_pairs + f] != 0:
                if seen_f[f] != s:
                    seen_f[f] = s
                    active_f[n_active] = f
                    n_active += 1
                    seg_h[f] = 0
                    seg_u[f] = 0
                    seg_pstart[f] = f_part[f]
                seg_u[f] = 1
        denom = sizes[s]
        for idx in range(n_active):
            f = active_f[idx]
            e = f_entry[f]
            f_entry[f] = e + 1
            samples[e] = s
            homozygous[e] = seg_h[f]
            unknown[e] = seg_u[f]
            denominator[e] = denom
            p_start = seg_pstart[f]
            partner_ptr[e] = p_start
            usage_terms[e] = (2 * int(seg_h[f]) + int(seg_u[f]) + (f_part[f] - p_start)) / denom

    partner_ptr[total_entries] = total_partners
    for f in range(k):
        usage[f] = _accurate_sum(usage_terms[row_ptr[f] : row_ptr[f + 1]])
    return (
        row_ptr,
        samples,
        homozygous,
        unknown,
        denominator,
        partner_ptr,
        partners,
        usage,
    )


@kernel(
    overloads=((numba.int64, numba.float64),),
    cache=True,
    inline="always",
    nogil=True,
)
def _fractional_sum_error(count, cost_bound):
    """Bound the ordinary difference's error relative to the expansion-sum difference."""
    eps = np.finfo(np.float64).eps
    if count * eps >= H_SUM_ERROR_CUTOFF:
        return np.inf
    return H_SUM_ERROR_FACTOR * eps * count * (count + 1) * cost_bound + np.finfo(np.float64).tiny


@kernel(
    overloads=((numba.float64, numba.float64, numba.int64, numba.float64, numba.float64),),
    cache=True,
    inline="always",
    nogil=True,
)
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


@kernel(
    overloads=(
        (
            numba.float64,
            numba.float64,
            numba.int64,
            numba.float64,
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.float64,
        ),
    ),
    cache=True,
    inline="always",
    nogil=True,
)
def _fractional_allele(nll0, nll1, current, tie, terms0, terms1, partials, error):
    """Use ordinary sums only when their interval certifies the H-step decision."""
    value = _fractional_guard(nll0, nll1, current, tie, error)
    if value >= 0:
        return value
    nll0 = _accurate_sum(terms0, partials)
    nll1 = _accurate_sum(terms1, partials)
    if abs(nll0 - nll1) >= tie:
        return 0 if nll0 < nll1 else 1
    return current


@kernel(
    overloads=tuple(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            site_ty,
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.uint8, 1, "C", readonly=False),
            numba.types.Array(numba.uint8, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 3, "C", readonly=c_ro),
            numba.types.Array(numba.float64, 3, "C", readonly=c_ro),
            numba.float64,
            numba.float64,
        )
        for site_ty in (numba.int64, numba.uint64)
        for c_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def _fractional_site(
    haplotypes,
    site,
    order,
    row_ptr,
    samples,
    homozygous,
    unknown,
    denominator,
    partner_ptr,
    partners,
    genotype_cost,
    unknown_cost,
    tie,
    cost_bound=np.inf,
):
    terms0 = np.empty(genotype_cost.shape[0], dtype=np.float64)
    terms1 = np.empty(genotype_cost.shape[0], dtype=np.float64)
    partials = np.empty(genotype_cost.shape[0], dtype=np.float64)
    changes = 0
    for position in range(len(order)):
        founder = order[position]
        start, stop = row_ptr[founder], row_ptr[founder + 1]
        nll0, nll1 = 0.0, 0.0
        for entry in range(start, stop):
            s = samples[entry]
            count0 = 0
            count1 = 0
            for at in range(partner_ptr[entry], partner_ptr[entry + 1]):
                if haplotypes[partners[at], site] == 0:
                    count0 += 1
                else:
                    count1 += 1
            h, u = int(homozygous[entry]), int(unknown[entry])
            terms0[entry - start] = (
                (h + count0) * genotype_cost[s, 0, site]
                + count1 * genotype_cost[s, 1, site]
                + u * unknown_cost[s, 0, site]
            ) / denominator[entry]
            terms1[entry - start] = (
                count0 * genotype_cost[s, 1, site]
                + (h + count1) * genotype_cost[s, 2, site]
                + u * unknown_cost[s, 1, site]
            ) / denominator[entry]
            nll0 += terms0[entry - start]
            nll1 += terms1[entry - start]
        current = haplotypes[founder, site]
        error = _fractional_sum_error(stop - start, cost_bound)
        value = _fractional_allele(
            nll0, nll1, current, tie, terms0[: stop - start], terms1[: stop - start], partials, error
        )
        haplotypes[founder, site] = value
        changes += value != current
    return changes


@kernel(
    overloads=tuple(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.uint8, 1, "C", readonly=False),
            numba.types.Array(numba.uint8, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 3, "C", readonly=c_ro),
            numba.types.Array(numba.float64, 3, "C", readonly=c_ro),
            numba.float64,
            numba.float64,
        )
        for c_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def fractional_sweep_one_thread(
    haplotypes,
    order,
    row_ptr,
    samples,
    homozygous,
    unknown,
    denominator,
    partner_ptr,
    partners,
    genotype_cost,
    unknown_cost,
    tie,
    cost_bound=np.inf,
):
    n_samples, _, length = genotype_cost.shape
    terms0 = np.empty(n_samples, dtype=np.float64)
    terms1 = np.empty(n_samples, dtype=np.float64)
    partials = np.empty(n_samples, dtype=np.float64)
    counts1 = np.empty(length, dtype=np.int64)
    nll0 = np.empty(length, dtype=np.float64)
    nll1 = np.empty(length, dtype=np.float64)
    changes = 0
    for position in range(len(order)):
        founder = order[position]
        start, stop = row_ptr[founder], row_ptr[founder + 1]
        for site in range(length):
            nll0[site] = 0.0
            nll1[site] = 0.0
        for entry in range(start, stop):
            sample = samples[entry]
            for site in range(length):
                counts1[site] = 0
            begin, end = partner_ptr[entry], partner_ptr[entry + 1]
            for at in range(begin, end):
                partner = partners[at]
                for site in range(length):
                    counts1[site] += haplotypes[partner, site]
            h, u = int(homozygous[entry]), int(unknown[entry])
            for site in range(length):
                count1 = counts1[site]
                count0 = end - begin - count1
                term0 = (
                    (h + count0) * genotype_cost[sample, 0, site]
                    + count1 * genotype_cost[sample, 1, site]
                    + u * unknown_cost[sample, 0, site]
                ) / denominator[entry]
                term1 = (
                    count0 * genotype_cost[sample, 1, site]
                    + (h + count1) * genotype_cost[sample, 2, site]
                    + u * unknown_cost[sample, 1, site]
                ) / denominator[entry]
                nll0[site] += term0
                nll1[site] += term1
        error = _fractional_sum_error(stop - start, cost_bound)
        for site in range(length):
            current = haplotypes[founder, site]
            value = _fractional_guard(nll0[site], nll1[site], current, tie, error)
            if value < 0:
                for entry in range(start, stop):
                    sample = samples[entry]
                    count1 = 0
                    begin, end = partner_ptr[entry], partner_ptr[entry + 1]
                    for at in range(begin, end):
                        count1 += haplotypes[partners[at], site]
                    count0 = end - begin - count1
                    h, u = int(homozygous[entry]), int(unknown[entry])
                    terms0[entry - start] = (
                        (h + count0) * genotype_cost[sample, 0, site]
                        + count1 * genotype_cost[sample, 1, site]
                        + u * unknown_cost[sample, 0, site]
                    ) / denominator[entry]
                    terms1[entry - start] = (
                        count0 * genotype_cost[sample, 1, site]
                        + (h + count1) * genotype_cost[sample, 2, site]
                        + u * unknown_cost[sample, 1, site]
                    ) / denominator[entry]
                value = _fractional_allele(
                    nll0[site],
                    nll1[site],
                    current,
                    tie,
                    terms0[: stop - start],
                    terms1[: stop - start],
                    partials,
                    np.inf,
                )
            haplotypes[founder, site] = value
            changes += value != current
    return changes


@kernel(
    overloads=tuple(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.uint8, 1, "C", readonly=False),
            numba.types.Array(numba.uint8, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 3, "C", readonly=c_ro),
            numba.types.Array(numba.float64, 3, "C", readonly=c_ro),
            numba.float64,
            numba.float64,
        )
        for c_ro in (False, True)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _fractional_sweep_parallel(
    haplotypes,
    order,
    row_ptr,
    samples,
    homozygous,
    unknown,
    denominator,
    partner_ptr,
    partners,
    genotype_cost,
    unknown_cost,
    tie,
    cost_bound=np.inf,
):
    changes = 0
    for site in prange(haplotypes.shape[1]):
        changes += _fractional_site(
            haplotypes,
            site,
            order,
            row_ptr,
            samples,
            homozygous,
            unknown,
            denominator,
            partner_ptr,
            partners,
            genotype_cost,
            unknown_cost,
            tie,
            cost_bound,
        )
    return changes


# ---------------------------------------------------------------------------------------------
# Option 4B / H4 bin-indexed O(N L) RLE Gauss-Seidel kernels (singleton & fractional)
# ---------------------------------------------------------------------------------------------
@kernel(
    overloads=tuple(
        (
            numba.int64,
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int16, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int16, 1, "C", readonly=r_ro),
            numba.types.Array(numba.boolean, 1, "C", readonly=True),
        )
        for r_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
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
            lo = bin_starts[seg_bstart[seg]]
            hi = bin_stops[seg_bstop[seg] - 1]
            if a < k and b == a:
                pos = cursor[a]
                f_sample[pos] = s
                f_lo[pos] = lo
                f_hi[pos] = hi
                f_kind[pos] = 0
                f_partner[pos] = a
                cursor[a] = pos + 1
            elif a < k and b == k:
                pos = cursor[a]
                f_sample[pos] = s
                f_lo[pos] = lo
                f_hi[pos] = hi
                f_kind[pos] = 2
                f_partner[pos] = k
                cursor[a] = pos + 1
            elif a < k and b < k:
                if usage[a] == usage[b]:
                    commuting = False
                pos = cursor[a]
                f_sample[pos] = s
                f_lo[pos] = lo
                f_hi[pos] = hi
                f_kind[pos] = 1
                f_partner[pos] = b
                cursor[a] = pos + 1
                pos = cursor[b]
                f_sample[pos] = s
                f_lo[pos] = lo
                f_hi[pos] = hi
                f_kind[pos] = 1
                f_partner[pos] = a
                cursor[b] = pos + 1

    return row_ptr, f_sample, f_lo, f_hi, f_kind, f_partner, usage, commuting


@kernel(
    overloads=tuple(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.int64,
            numba.int64,
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int8, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 3, "C", readonly=c_ro),
            numba.types.Array(numba.float64, 3, "C", readonly=c_ro),
            numba.float64,
        )
        for c_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def _rle_singleton_sweep_tile(
    haplotypes,
    t_lo,
    t_hi,
    order,
    row_ptr,
    f_sample,
    f_lo,
    f_hi,
    f_kind,
    f_partner,
    genotype_cost_by_sample,
    unknown_cost_by_sample,
    tie,
):
    """Exact O(N * tile_len) RLE singleton sweep on sites [t_lo, t_hi)."""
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
            s = f_sample[entry]
            kind = f_kind[entry]
            if kind == 0:
                cost0 = genotype_cost_by_sample[s, 0]
                cost2 = genotype_cost_by_sample[s, 2]
                for l in range(lo, hi):
                    o = l - t_lo
                    nll0[o] += cost0[l]
                    nll1[o] += cost2[l]
            elif kind == 1:
                partner_alleles = haplotypes[f_partner[entry]]
                bits0 = cost_bits[s, 0]
                bits1 = cost_bits[s, 1]
                bits2 = cost_bits[s, 2]
                for l in range(lo, hi):
                    o = l - t_lo
                    mask = -partner_alleles[l]
                    pick0[o] = (bits1[l] & mask) | (bits0[l] & ~mask)
                    pick1[o] = (bits2[l] & mask) | (bits1[l] & ~mask)
                for l in range(lo, hi):
                    o = l - t_lo
                    nll0[o] += picked0[o]
                    nll1[o] += picked1[o]
            else:
                unknown0 = unknown_cost_by_sample[s, 0]
                unknown1 = unknown_cost_by_sample[s, 1]
                for l in range(lo, hi):
                    o = l - t_lo
                    nll0[o] += unknown0[l]
                    nll1[o] += unknown1[l]
        alleles = haplotypes[founder]
        for l in range(t_lo, t_hi):
            o = l - t_lo
            current = alleles[l]
            difference = nll0[o] - nll1[o]
            if difference < 0.0:
                difference = -difference
            if difference < tie:
                value = current
            elif nll0[o] < nll1[o]:
                value = 0
            else:
                value = 1
            alleles[l] = value
            if value != current:
                changes += 1
    return changes


@kernel(
    overloads=tuple(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int16, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int16, 1, "C", readonly=r_ro),
            numba.types.Array(numba.boolean, 1, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.float64,
            numba.boolean,
        )
        for r_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def rle_singleton_step(
    haplotypes,
    bin_starts,
    bin_stops,
    seg_offsets,
    seg_bstart,
    seg_bstop,
    seg_a,
    seg_b,
    uninformative,
    genotype_cost_by_sample,
    unknown_cost_by_sample,
    tie,
    reverse,
):
    """One-thread RLE singleton H sweep returning (changes, usage_tied, commuting)."""
    k, length = haplotypes.shape
    row_ptr, f_sample, f_lo, f_hi, f_kind, f_partner, usage, commuting = _rle_singleton_buckets(
        k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, uninformative
    )
    order = usage_order(usage, reverse)
    usage_tied = False
    for pos in range(1, len(order)):
        if usage[order[pos]] == usage[order[pos - 1]]:
            usage_tied = True
            break
    if length == 0 or len(order) == 0:
        return 0, usage_tied, (not usage_tied) or commuting
    changes = _rle_singleton_sweep_tile(
        haplotypes,
        np.int64(0),
        np.int64(length),
        order,
        row_ptr,
        f_sample,
        f_lo,
        f_hi,
        f_kind,
        f_partner,
        genotype_cost_by_sample,
        unknown_cost_by_sample,
        tie,
    )
    return changes, usage_tied, (not usage_tied) or commuting


@kernel(
    overloads=(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int16, 1, "C", readonly=True),
            numba.types.Array(numba.int16, 1, "C", readonly=True),
            numba.types.Array(numba.boolean, 1, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.float64,
            numba.boolean,
            numba.int64,
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _rle_singleton_step_parallel(
    haplotypes,
    bin_starts,
    bin_stops,
    seg_offsets,
    seg_bstart,
    seg_bstop,
    seg_a,
    seg_b,
    uninformative,
    genotype_cost_by_sample,
    unknown_cost_by_sample,
    tie,
    reverse,
    n_tiles,
):
    """Site-tile-parallel RLE singleton H sweep (bit-identical to rle_singleton_step)."""
    k, length = haplotypes.shape
    row_ptr, f_sample, f_lo, f_hi, f_kind, f_partner, usage, commuting = _rle_singleton_buckets(
        k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, uninformative
    )
    order = usage_order(usage, reverse)
    usage_tied = False
    for pos in range(1, len(order)):
        if usage[order[pos]] == usage[order[pos - 1]]:
            usage_tied = True
            break
    if length == 0 or len(order) == 0:
        return 0, usage_tied, (not usage_tied) or commuting
    tiles = min(length, max(1, n_tiles))
    changes = 0
    for tile in prange(tiles):
        t_lo = np.int64((np.int64(tile) * length) // tiles)
        t_hi = np.int64(((np.int64(tile) + 1) * length) // tiles)
        if t_hi > t_lo:
            changes += _rle_singleton_sweep_tile(
                haplotypes,
                t_lo,
                t_hi,
                order,
                row_ptr,
                f_sample,
                f_lo,
                f_hi,
                f_kind,
                f_partner,
                genotype_cost_by_sample,
                unknown_cost_by_sample,
                tie,
            )
    return changes, usage_tied, (not usage_tied) or commuting


@kernel(
    overloads=tuple(
        (
            numba.int64,
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int16, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int16, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.boolean, 1, "C", readonly=True),
        )
        for r_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def _rle_fractional_buckets(
    k,
    bin_starts,
    bin_stops,
    seg_offsets,
    seg_bstart,
    seg_bstop,
    seg_a,
    seg_b,
    tie_offsets,
    tie_states,
    first,
    second,
    uninformative,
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
                        e = f_entry[a]
                        f_entry[a] = e + 1
                        samples[e] = s
                        seg_lo[e] = lo
                        seg_hi[e] = hi
                        homozygous[e] = np.uint8(1)
                        unknown[e] = np.uint8(0)
                        denominator[e] = 1
                        partner_ptr[e] = f_part[a]
                        usage_terms[e] = float(2 * w_sites)
                    elif b == k:
                        e = f_entry[a]
                        f_entry[a] = e + 1
                        samples[e] = s
                        seg_lo[e] = lo
                        seg_hi[e] = hi
                        homozygous[e] = np.uint8(0)
                        unknown[e] = np.uint8(1)
                        denominator[e] = 1
                        partner_ptr[e] = f_part[a]
                        usage_terms[e] = float(w_sites)
                    else:
                        ea = f_entry[a]
                        f_entry[a] = ea + 1
                        pa = f_part[a]
                        partners[pa] = b
                        f_part[a] = pa + 1
                        samples[ea] = s
                        seg_lo[ea] = lo
                        seg_hi[ea] = hi
                        homozygous[ea] = np.uint8(0)
                        unknown[ea] = np.uint8(0)
                        denominator[ea] = 1
                        partner_ptr[ea] = pa
                        usage_terms[ea] = float(w_sites)

                        eb = f_entry[b]
                        f_entry[b] = eb + 1
                        pb = f_part[b]
                        partners[pb] = a
                        f_part[b] = pb + 1
                        samples[eb] = s
                        seg_lo[eb] = lo
                        seg_hi[eb] = hi
                        homozygous[eb] = np.uint8(0)
                        unknown[eb] = np.uint8(0)
                        denominator[eb] = 1
                        partner_ptr[eb] = pb
                        usage_terms[eb] = float(w_sites)
            else:
                stamp += 1
                n_active = 0
                for ti in range(t0, t1):
                    st = tie_states[ti]
                    if st < n_pairs:
                        a = first[st]
                        b = second[st]
                        if seen_f[a] != stamp:
                            seen_f[a] = stamp
                            active_f[n_active] = a
                            n_active += 1
                            seg_h[a] = 0
                            seg_u[a] = 0
                            seg_pstart[a] = f_part[a]
                        if a == b:
                            seg_h[a] = 1
                        else:
                            if seen_f[b] != stamp:
                                seen_f[b] = stamp
                                active_f[n_active] = b
                                n_active += 1
                                seg_h[b] = 0
                                seg_u[b] = 0
                                seg_pstart[b] = f_part[b]
                            pa = f_part[a]
                            partners[pa] = b
                            f_part[a] = pa + 1
                            pb = f_part[b]
                            partners[pb] = a
                            f_part[b] = pb + 1
                    elif st < n_pairs + k:
                        a = st - n_pairs
                        if seen_f[a] != stamp:
                            seen_f[a] = stamp
                            active_f[n_active] = a
                            n_active += 1
                            seg_h[a] = 0
                            seg_u[a] = 0
                            seg_pstart[a] = f_part[a]
                        seg_u[a] = 1
                denom = t1 - t0
                f_denom = float(denom)
                for idx in range(n_active):
                    f = active_f[idx]
                    e = f_entry[f]
                    f_entry[f] = e + 1
                    samples[e] = s
                    seg_lo[e] = lo
                    seg_hi[e] = hi
                    h = int(seg_h[f])
                    u = int(seg_u[f])
                    homozygous[e] = np.uint8(h)
                    unknown[e] = np.uint8(u)
                    denominator[e] = denom
                    p_start = seg_pstart[f]
                    partner_ptr[e] = p_start
                    usage_terms[e] = float((2 * h + u + (f_part[f] - p_start)) * w_sites) / f_denom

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


@kernel(
    overloads=tuple(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.int64,
            numba.int64,
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.uint8, 1, "C", readonly=False),
            numba.types.Array(numba.uint8, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 3, "C", readonly=c_ro),
            numba.types.Array(numba.float64, 3, "C", readonly=c_ro),
            numba.float64,
            numba.float64,
        )
        for c_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def _rle_fractional_sweep_tile(
    haplotypes,
    t_lo,
    t_hi,
    order,
    row_ptr,
    samples,
    seg_lo,
    seg_hi,
    homozygous,
    unknown,
    denominator,
    partner_ptr,
    partners,
    genotype_cost,
    unknown_cost,
    tie,
    cost_bound,
):
    """Exact O(N * tile_len) fractional RLE sweep on [t_lo, t_hi) with certified accurate-sum fallback."""
    n_samples = genotype_cost.shape[0]
    width = t_hi - t_lo
    terms0 = np.empty(n_samples, dtype=np.float64)
    terms1 = np.empty(n_samples, dtype=np.float64)
    partials = np.empty(n_samples, dtype=np.float64)
    counts1 = np.empty(width, dtype=np.int64)
    nll0 = np.empty(width, dtype=np.float64)
    nll1 = np.empty(width, dtype=np.float64)
    n_terms = np.empty(width, dtype=np.int64)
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
            sample = samples[entry]
            begin, end = partner_ptr[entry], partner_ptr[entry + 1]
            for l in range(lo, hi):
                counts1[l - t_lo] = 0
            for at in range(begin, end):
                partner = partners[at]
                for l in range(lo, hi):
                    counts1[l - t_lo] += haplotypes[partner, l]
            h = int(homozygous[entry])
            u = int(unknown[entry])
            denom = denominator[entry]
            n_part = end - begin
            for l in range(lo, hi):
                o = l - t_lo
                c1 = counts1[o]
                c0 = n_part - c1
                term0 = (
                    (h + c0) * genotype_cost[sample, 0, l]
                    + c1 * genotype_cost[sample, 1, l]
                    + u * unknown_cost[sample, 0, l]
                ) / denom
                term1 = (
                    c0 * genotype_cost[sample, 1, l]
                    + (h + c1) * genotype_cost[sample, 2, l]
                    + u * unknown_cost[sample, 1, l]
                ) / denom
                nll0[o] += term0
                nll1[o] += term1
                n_terms[o] += 1

        for l in range(t_lo, t_hi):
            o = l - t_lo
            current = haplotypes[founder, l]
            error = _fractional_sum_error(n_terms[o], cost_bound)
            value = _fractional_guard(nll0[o], nll1[o], current, tie, error)
            if value < 0:
                cnt = 0
                for entry in range(start, stop):
                    if seg_lo[entry] <= l < seg_hi[entry]:
                        sample = samples[entry]
                        begin, end = partner_ptr[entry], partner_ptr[entry + 1]
                        c1 = 0
                        for at in range(begin, end):
                            c1 += haplotypes[partners[at], l]
                        c0 = (end - begin) - c1
                        h = int(homozygous[entry])
                        u = int(unknown[entry])
                        denom = denominator[entry]
                        terms0[cnt] = (
                            (h + c0) * genotype_cost[sample, 0, l]
                            + c1 * genotype_cost[sample, 1, l]
                            + u * unknown_cost[sample, 0, l]
                        ) / denom
                        terms1[cnt] = (
                            c0 * genotype_cost[sample, 1, l]
                            + (h + c1) * genotype_cost[sample, 2, l]
                            + u * unknown_cost[sample, 1, l]
                        ) / denom
                        cnt += 1
                value = _fractional_allele(
                    nll0[o], nll1[o], current, tie, terms0[:cnt], terms1[:cnt], partials, np.inf
                )
            haplotypes[founder, l] = value
            changes += value != current
    return changes


@kernel(
    overloads=tuple(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int16, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int16, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int32, 1, "C", readonly=r_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.boolean, 1, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.float64,
            numba.boolean,
            numba.float64,
        )
        for r_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def rle_fractional_step(
    haplotypes,
    bin_starts,
    bin_stops,
    seg_offsets,
    seg_bstart,
    seg_bstop,
    seg_a,
    seg_b,
    tie_offsets,
    tie_states,
    first,
    second,
    uninformative,
    genotype_cost,
    unknown_cost,
    tie,
    reverse,
    cost_bound,
):
    """One-thread fractional RLE H sweep returning (changes, usage_tied, commuting)."""
    k, length = haplotypes.shape
    (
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
    ) = _rle_fractional_buckets(
        k,
        bin_starts,
        bin_stops,
        seg_offsets,
        seg_bstart,
        seg_bstop,
        seg_a,
        seg_b,
        tie_offsets,
        tie_states,
        first,
        second,
        uninformative,
    )
    order = usage_order(usage, reverse)
    usage_tied = False
    for pos in range(1, len(order)):
        if usage[order[pos]] == usage[order[pos - 1]]:
            usage_tied = True
            break
    if length == 0 or len(order) == 0:
        return 0, usage_tied, (not usage_tied) or commuting
    changes = _rle_fractional_sweep_tile(
        haplotypes,
        np.int64(0),
        np.int64(length),
        order,
        row_ptr,
        samples,
        seg_lo,
        seg_hi,
        homozygous,
        unknown,
        denominator,
        partner_ptr,
        partners,
        genotype_cost,
        unknown_cost,
        tie,
        cost_bound,
    )
    return changes, usage_tied, (not usage_tied) or commuting


@kernel(
    overloads=(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int16, 1, "C", readonly=True),
            numba.types.Array(numba.int16, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.boolean, 1, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.float64,
            numba.boolean,
            numba.float64,
            numba.int64,
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _rle_fractional_step_parallel(
    haplotypes,
    bin_starts,
    bin_stops,
    seg_offsets,
    seg_bstart,
    seg_bstop,
    seg_a,
    seg_b,
    tie_offsets,
    tie_states,
    first,
    second,
    uninformative,
    genotype_cost,
    unknown_cost,
    tie,
    reverse,
    cost_bound,
    n_tiles,
):
    """Site-tile-parallel fractional RLE H sweep (bit-identical to rle_fractional_step)."""
    k, length = haplotypes.shape
    (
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
    ) = _rle_fractional_buckets(
        k,
        bin_starts,
        bin_stops,
        seg_offsets,
        seg_bstart,
        seg_bstop,
        seg_a,
        seg_b,
        tie_offsets,
        tie_states,
        first,
        second,
        uninformative,
    )
    order = usage_order(usage, reverse)
    usage_tied = False
    for pos in range(1, len(order)):
        if usage[order[pos]] == usage[order[pos - 1]]:
            usage_tied = True
            break
    if length == 0 or len(order) == 0:
        return 0, usage_tied, (not usage_tied) or commuting
    tiles = min(length, max(1, n_tiles))
    changes = 0
    for tile in prange(tiles):
        t_lo = np.int64((np.int64(tile) * length) // tiles)
        t_hi = np.int64(((np.int64(tile) + 1) * length) // tiles)
        if t_hi > t_lo:
            changes += _rle_fractional_sweep_tile(
                haplotypes,
                t_lo,
                t_hi,
                order,
                row_ptr,
                samples,
                seg_lo,
                seg_hi,
                homozygous,
                unknown,
                denominator,
                partner_ptr,
                partners,
                genotype_cost,
                unknown_cost,
                tie,
                cost_bound,
            )
    return changes, usage_tied, (not usage_tied) or commuting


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

    When ``bin_assignments`` is supplied, uses the exact O(N L) bin-indexed RLE sweep (delegating
    untied non-switching panels to the fast whole-block vectorized path).
    """
    k = haplotypes.shape[0]
    reverse = bool(schedule_reverse)

    if bin_assignments is not None:
        rle = bin_assignments
        has_ties = len(rle.tie_states) > 0
        single_seg = len(rle.seg_a) == workspace.samples and rle.n_bins > 0
        if not has_ties and single_seg:
            (
                homozygous,
                with_partner,
                with_unknown,
                partner,
                n_homozygous,
                n_with_partner,
                n_with_unknown,
                usage,
            ) = founder_buckets(assignments, k)
            order = usage_order(usage, reverse)
            if workspace.threads == 1:
                changes = int(
                    sweep_one_thread(
                        haplotypes,
                        order,
                        homozygous,
                        with_partner,
                        with_unknown,
                        partner,
                        n_homozygous,
                        n_with_partner,
                        n_with_unknown,
                        workspace.genotype_cost_by_sample,
                        workspace.unknown_cost_by_sample,
                        workspace.h_policy.quantum(),
                    )
                )
            else:
                changes = int(
                    _sweep_site_parallel(
                        haplotypes,
                        order,
                        homozygous,
                        with_partner,
                        with_unknown,
                        partner,
                        n_homozygous,
                        n_with_partner,
                        n_with_unknown,
                        workspace.genotype_cost_by_site,
                        workspace.unknown_cost_by_site,
                        workspace.h_policy.quantum(),
                    )
                )
            tied = bool(np.any(usage[order[1:]] == usage[order[:-1]]))
            commuting = (not tied) or bool(_singleton_usage_commutes(usage, partner, n_with_partner))
        elif not has_ties:
            threads = workspace.threads
            if threads == 1:
                changes_i, tied_b, comm_b = rle_singleton_step(
                    haplotypes,
                    rle.bin_starts,
                    rle.bin_stops,
                    rle.seg_offsets,
                    rle.seg_bstart,
                    rle.seg_bstop,
                    rle.seg_a,
                    rle.seg_b,
                    workspace.uninformative,
                    workspace.genotype_cost_by_sample,
                    workspace.unknown_cost_by_sample,
                    workspace.h_policy.quantum(),
                    reverse,
                )
            else:
                changes_i, tied_b, comm_b = _rle_singleton_step_parallel(
                    haplotypes,
                    rle.bin_starts,
                    rle.bin_stops,
                    rle.seg_offsets,
                    rle.seg_bstart,
                    rle.seg_bstop,
                    rle.seg_a,
                    rle.seg_b,
                    workspace.uninformative,
                    workspace.genotype_cost_by_sample,
                    workspace.unknown_cost_by_sample,
                    workspace.h_policy.quantum(),
                    reverse,
                    threads * 4,
                )
            changes, tied, commuting = int(changes_i), bool(tied_b), bool(comm_b)
        else:
            first, second = pair_indices(k)
            threads = workspace.threads
            if threads == 1:
                changes_i, tied_b, comm_b = rle_fractional_step(
                    haplotypes,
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
                    workspace.uninformative,
                    workspace.genotype_cost_by_sample,
                    workspace.unknown_cost_by_sample,
                    workspace.h_policy.quantum(),
                    reverse,
                    workspace.h_term_bound,
                )
            else:
                changes_i, tied_b, comm_b = _rle_fractional_step_parallel(
                    haplotypes,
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
                    workspace.uninformative,
                    workspace.genotype_cost_by_sample,
                    workspace.unknown_cost_by_sample,
                    workspace.h_policy.quantum(),
                    reverse,
                    workspace.h_term_bound,
                    threads * 4,
                )
            changes, tied, commuting = int(changes_i), bool(tied_b), bool(comm_b)
        if with_transition_certificate:
            return changes, tied, commuting
        return (changes, tied) if with_usage_tie else changes

    # Whole-block legacy path (when bin_assignments is omitted in unit fixtures).
    if tie_mask is None:
        from .assign import tie_mask as membership

        tie_mask = membership(workspace, haplotypes)
    fractional = np.any(np.count_nonzero(tie_mask, axis=1) > 1)
    if fractional:
        buckets = fractional_buckets(tie_mask, k)
        usage = buckets[-1]
        order = usage_order(usage, reverse)
        sweep = fractional_sweep_one_thread if workspace.threads == 1 else _fractional_sweep_parallel
        changes = int(
            sweep(
                haplotypes,
                order,
                *buckets[:-1],
                workspace.genotype_cost_by_sample,
                workspace.unknown_cost_by_sample,
                workspace.h_policy.quantum(),
                workspace.h_term_bound,
            )
        )
    else:
        (homozygous, with_partner, with_unknown, partner, n_homozygous, n_with_partner, n_with_unknown, usage) = (
            founder_buckets(assignments, k)
        )
        order = usage_order(usage, reverse)
        if workspace.threads == 1:
            changes = int(
                sweep_one_thread(
                    haplotypes,
                    order,
                    homozygous,
                    with_partner,
                    with_unknown,
                    partner,
                    n_homozygous,
                    n_with_partner,
                    n_with_unknown,
                    workspace.genotype_cost_by_sample,
                    workspace.unknown_cost_by_sample,
                    workspace.h_policy.quantum(),
                )
            )
        else:
            changes = int(
                _sweep_site_parallel(
                    haplotypes,
                    order,
                    homozygous,
                    with_partner,
                    with_unknown,
                    partner,
                    n_homozygous,
                    n_with_partner,
                    n_with_unknown,
                    workspace.genotype_cost_by_site,
                    workspace.unknown_cost_by_site,
                    workspace.h_policy.quantum(),
                )
            )
    tied = bool(np.any(usage[order[1:]] == usage[order[:-1]]))
    if with_transition_certificate:
        commuting = not tied or (
            _fractional_usage_commutes(usage, buckets[0], buckets[5], buckets[6])
            if fractional
            else _singleton_usage_commutes(usage, partner, n_with_partner)
        )
        return changes, tied, bool(commuting)
    return (changes, tied) if with_usage_tie else changes


__all__ = [
    "update_founders",
    "founder_buckets",
    "usage_order",
    "fractional_buckets",
    "sweep_one_thread",
    "fractional_sweep_one_thread",
    "rle_singleton_step",
    "rle_fractional_step",
]
