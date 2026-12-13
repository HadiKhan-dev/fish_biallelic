"""Raw-discovery allele release and the stage product of one block.

The selected panel's hard rows are latent: they are what local selection fits from. Its
*released* alleles carry a fixed-assignment pseudo-probability and are called only where
that probability reaches ``ReleaseRuleParameters.min_call_probability`` with at least
``min_supporters`` informative carriers. The same rule releases the candidate bank's source
endpoints in local selection (selection/bank.py), whose calls form the path-search start.

Under Option 4B / H4, both allele release and unexplained-copy mass (D-proc) read per-bin
RLE assignments (:class:`BinAssignments`) when present, weighting each sample's unknown copies
by its observed site fraction across segments.
"""

from __future__ import annotations

import math

import numba
import numpy as np
from numba import prange
from scipy.optimize import linear_sum_assignment

from ...contracts.discovery import DiscoveredBlock, DiscoveryOmission, DiscoverySearchStatus
from ...contracts.panels import unknown_copy_mass
from ...core.kernels import kernel
from ...core.ties import BlockQuanta, fixed_policy
from ..shared.misfit import cohort_law
from .diagnostics import BlockDiagnostics
from .fixed_k.assign import pair_indices
from .panel import (
    BinAssignments,
    assignment_tie_mask,
    known_content_key,
    solution_tie_mask,
    state_layout,
    unknown_alleles,
)
from .panel import state_membership as _state_membership
from .parameters import DiscoveryParameters, ReleaseRuleParameters
from .search import BlockSearch, SearchSummary

# The symmetric cell band orders no states; name its fixed forward convention for policy audits.
_CELL_BAND_REVERSE = False
_LIKELIHOOD_FLOOR = 1e-300


def release_alleles(
    likelihoods: np.ndarray,
    haplotypes: np.ndarray,
    assignments: np.ndarray,
    observed: np.ndarray,
    cohort: np.ndarray | None,
    rule: ReleaseRuleParameters,
    quanta: BlockQuanta | None = None,
    tie_mask: np.ndarray | None = None,
    *,
    bin_assignments: BinAssignments | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed-assignment founder/site evidence of a hard panel and its released alleles.

    When ``bin_assignments`` is supplied, uses the exact bin-aware RLE segments (counting each
    sample at most once per (founder, site), applying the cell tie band before uniform tie
    weighting). Otherwise reads whole-block ``assignments`` and optional ``tie_mask``.
    Returns (alt_probability float64[K, L], supporters int64[K, L], calls int8[K, L]);
    log pseudo-odds NLL(0) - NLL(1) > 0 favour ALT.
    """
    return _release(
        likelihoods,
        haplotypes,
        assignments,
        observed,
        cohort,
        rule,
        quanta,
        tie_mask,
        bin_assignments=bin_assignments,
    )[:3]


def _ro_view(array: np.ndarray, dtype) -> np.ndarray:
    """Zero-copy C-contiguous read-only view so release kernels compile one overload for frozen/writable inputs."""
    out = np.ascontiguousarray(array, dtype=dtype)
    if out.flags.writeable:
        out = out.view()
        out.setflags(write=False)
    return out


def _release(
    likelihoods,
    haplotypes,
    assignments,
    observed,
    cohort,
    rule,
    quanta=None,
    tie_mask=None,
    *,
    bin_assignments: BinAssignments | None = None,
):
    """release_alleles plus (contributions evaluated, contributions strictly inside the cell band)."""
    cell = fixed_policy(
        "discovery.release.cell",
        (quanta if quanta is not None else BlockQuanta.floors()).cell,
        reverse=_CELL_BAND_REVERSE,
    ).quantum()
    k = haplotypes.shape[0]
    lik_ro = _ro_view(likelihoods, np.float64)
    hap_ro = _ro_view(haplotypes, np.int64)
    obs_ro = _ro_view(observed, np.bool_)
    if bin_assignments is not None and tie_mask is None:
        rle = bin_assignments
        first, second = pair_indices(k)
        carriers = _release_binned_carriers(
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
        )
        probability, supporters, calls, evaluated, banded = _release_binned_kernel(
            lik_ro,
            hap_ro,
            obs_ro,
            cohort_law(cohort, np.shape(likelihoods)[:2]),
            int(rule.min_supporters),
            float(rule.min_call_probability),
            float(cell),
            *carriers,
        )
        return probability, supporters, calls, int(evaluated.sum()), int(banded.sum())

    assignments = np.ascontiguousarray(assignments, dtype=np.int64)
    mask = assignment_tie_mask(assignments, k) if tie_mask is None else np.ascontiguousarray(tie_mask, dtype=np.uint8)
    kind, first, second = state_layout(k)
    offsets, members, first, second = _state_membership(assignments, k, mask, kind, first, second)
    carriers = _release_carriers(k, offsets, members, first, second)
    probability, supporters, calls, evaluated, banded = _release_kernel(
        lik_ro,
        hap_ro,
        obs_ro,
        cohort_law(cohort, np.shape(likelihoods)[:2]),
        int(rule.min_supporters),
        float(rule.min_call_probability),
        float(cell),
        *carriers,
    )
    return probability, supporters, calls, int(evaluated.sum()), int(banded.sum())


@kernel(
    overloads=(
        (
            numba.int64,
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _release_carriers(k, offsets, members, first, second):
    """Founder-indexed weighted state terms, with each sample's terms adjacent."""
    counts = np.zeros(k, dtype=np.int64)
    for member in members:
        a, b = first[member], second[member]
        if a < k:
            counts[a] += 1
        if b < k and b != a:
            counts[b] += 1
    founder_offsets = np.zeros(k + 1, dtype=np.int64)
    for founder in range(k):
        founder_offsets[founder + 1] = founder_offsets[founder] + counts[founder]
    size = founder_offsets[-1]
    samples = np.empty(size, dtype=np.int64)
    partners = np.empty(size, dtype=np.int64)
    weights = np.empty(size, dtype=np.float64)
    cursor = founder_offsets[:-1].copy()
    for sample in range(len(offsets) - 1):
        share = 1.0 / (offsets[sample + 1] - offsets[sample])
        for index in range(offsets[sample], offsets[sample + 1]):
            member = members[index]
            a, b = first[member], second[member]
            if a < k:
                position = cursor[a]
                samples[position], partners[position], weights[position] = sample, b, share
                cursor[a] += 1
            if b < k and b != a:
                position = cursor[b]
                samples[position], partners[position], weights[position] = sample, a, share
                cursor[b] += 1
    return founder_offsets, samples, partners, weights


@kernel(
    overloads=(
        (
            numba.int64,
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
        ),
    ),
    cache=True,
    nogil=True,
)
def _release_binned_carriers(
    k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, tie_offsets, tie_states, first, second
):
    """Founder-indexed weighted RLE segment terms, with each sample's terms adjacent in ascending sample order."""
    n = len(seg_offsets) - 1
    n_pairs = len(first)
    counts = np.zeros(k, dtype=np.int64)
    for s in range(n):
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            t0 = tie_offsets[seg]
            t1 = tie_offsets[seg + 1]
            if t1 == t0:
                a = int(seg_a[seg])
                b = int(seg_b[seg])
                if a < k:
                    counts[a] += 1
                if b < k and b != a:
                    counts[b] += 1
            else:
                for ti in range(t0, t1):
                    st = tie_states[ti]
                    if st < n_pairs:
                        a = first[st]
                        b = second[st]
                        counts[a] += 1
                        if b != a:
                            counts[b] += 1
                    elif st < n_pairs + k:
                        counts[st - n_pairs] += 1

    founder_offsets = np.zeros(k + 1, dtype=np.int64)
    for f in range(k):
        founder_offsets[f + 1] = founder_offsets[f] + counts[f]
    size = founder_offsets[k]
    samples = np.empty(size, dtype=np.int64)
    seg_lo = np.empty(size, dtype=np.int64)
    seg_hi = np.empty(size, dtype=np.int64)
    partners = np.empty(size, dtype=np.int64)
    weights = np.empty(size, dtype=np.float64)
    cursor = founder_offsets[:-1].copy()

    for s in range(n):
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            lo = bin_starts[seg_bstart[seg]]
            hi = bin_stops[seg_bstop[seg] - 1]
            t0 = tie_offsets[seg]
            t1 = tie_offsets[seg + 1]
            if t1 == t0:
                a = int(seg_a[seg])
                b = int(seg_b[seg])
                if a < k:
                    pos = cursor[a]
                    samples[pos] = s
                    seg_lo[pos] = lo
                    seg_hi[pos] = hi
                    partners[pos] = b
                    weights[pos] = 1.0
                    cursor[a] = pos + 1
                if b < k and b != a:
                    pos = cursor[b]
                    samples[pos] = s
                    seg_lo[pos] = lo
                    seg_hi[pos] = hi
                    partners[pos] = a
                    weights[pos] = 1.0
                    cursor[b] = pos + 1
            else:
                share = 1.0 / float(t1 - t0)
                for ti in range(t0, t1):
                    st = tie_states[ti]
                    if st < n_pairs:
                        a = first[st]
                        b = second[st]
                        pos = cursor[a]
                        samples[pos] = s
                        seg_lo[pos] = lo
                        seg_hi[pos] = hi
                        partners[pos] = b
                        weights[pos] = share
                        cursor[a] = pos + 1
                        if b != a:
                            pos = cursor[b]
                            samples[pos] = s
                            seg_lo[pos] = lo
                            seg_hi[pos] = hi
                            partners[pos] = a
                            weights[pos] = share
                            cursor[b] = pos + 1
                    elif st < n_pairs + k:
                        a = st - n_pairs
                        pos = cursor[a]
                        samples[pos] = s
                        seg_lo[pos] = lo
                        seg_hi[pos] = hi
                        partners[pos] = k
                        weights[pos] = share
                        cursor[a] = pos + 1
    return founder_offsets, samples, seg_lo, seg_hi, partners, weights


@kernel(
    overloads=(
        (
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.int64, 2, "C", readonly=True),
            numba.types.Array(numba.boolean, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=False),
            numba.int64,
            numba.float64,
            numba.float64,
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _release_kernel(
    likelihoods,
    haplotypes,
    observed,
    cohort,
    min_supporters,
    min_call_probability,
    cell_tie,
    offsets,
    samples,
    partners,
    weights,
):
    k, length = haplotypes.shape
    probability = np.full((k, length), 0.5, dtype=np.float64)
    supporters = np.zeros((k, length), dtype=np.int64)
    calls = np.full((k, length), -1, dtype=np.int8)
    evaluated = np.zeros(k, dtype=np.int64)
    banded = np.zeros(k, dtype=np.int64)
    for founder in prange(k):
        for site in range(length):
            support = 0
            evidence = 0.0
            last_supporter = -1
            for member in range(offsets[founder], offsets[founder + 1]):
                sample = samples[member]
                if not observed[sample, site]:
                    continue
                partner = partners[member]
                g0 = likelihoods[sample, site, 0]
                g1 = likelihoods[sample, site, 1]
                g2 = likelihoods[sample, site, 2]
                g0 = g0 if g0 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
                g1 = g1 if g1 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
                g2 = g2 if g2 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
                q0 = cohort[sample, site, 0]
                q2 = cohort[sample, site, 1]
                half_q1 = 0.5 * max(0.0, 1.0 - (q0 + q2))
                f_ref = q0 + half_q1
                f_alt = q2 + half_q1
                if partner == founder:
                    cost0 = -math.log(g0)
                    cost1 = -math.log(g2)
                elif partner < k:
                    partner_allele = haplotypes[partner, site]
                    cost0 = -math.log(g0 if partner_allele == 0 else g1)
                    cost1 = -math.log(g1 if partner_allele == 0 else g2)
                else:
                    v0 = f_ref * g0 + f_alt * g1
                    v1 = f_ref * g1 + f_alt * g2
                    cost0 = -math.log(v0 if v0 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR)
                    cost1 = -math.log(v1 if v1 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR)
                contribution = cost0 - cost1
                evaluated[founder] += 1
                if abs(contribution) > cell_tie:
                    evidence += weights[member] * contribution
                    if sample != last_supporter:
                        support += 1
                        last_supporter = sample
                elif contribution != 0.0:
                    banded[founder] += 1
            supporters[founder, site] = support
            if evidence >= 0.0:
                value = 1.0 / (1.0 + math.exp(-evidence))
            else:
                exponential = math.exp(evidence)
                value = exponential / (1.0 + exponential)
            probability[founder, site] = value
            if support >= min_supporters:
                if value >= min_call_probability:
                    calls[founder, site] = 1
                elif 1.0 - value >= min_call_probability:
                    calls[founder, site] = 0
    return probability, supporters, calls, evaluated, banded


@kernel(
    overloads=(
        (
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.int64, 2, "C", readonly=True),
            numba.types.Array(numba.boolean, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=False),
            numba.int64,
            numba.float64,
            numba.float64,
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _release_binned_kernel(
    likelihoods,
    haplotypes,
    observed,
    cohort,
    min_supporters,
    min_call_probability,
    cell_tie,
    offsets,
    samples,
    seg_lo,
    seg_hi,
    partners,
    weights,
):
    """Bin-aware RLE allele release parallel over founders (symmetric under 0/1 exchange)."""
    k, length = haplotypes.shape
    probability = np.full((k, length), 0.5, dtype=np.float64)
    supporters = np.zeros((k, length), dtype=np.int64)
    calls = np.full((k, length), -1, dtype=np.int8)
    evaluated = np.zeros(k, dtype=np.int64)
    banded = np.zeros(k, dtype=np.int64)
    for founder in prange(k):
        f_start = offsets[founder]
        f_stop = offsets[founder + 1]
        ev = np.zeros(length, dtype=np.float64)
        sup = np.zeros(length, dtype=np.int64)
        last_sup = np.full(length, -1, dtype=np.int64)
        f_eval = 0
        f_band = 0
        for member in range(f_start, f_stop):
            lo = seg_lo[member]
            hi = seg_hi[member]
            if lo < 0:
                lo = 0
            if hi > length:
                hi = length
            if lo >= hi:
                continue
            sample = samples[member]
            partner = partners[member]
            w = weights[member]
            if partner == founder:
                for site in range(lo, hi):
                    if not observed[sample, site]:
                        continue
                    g0 = likelihoods[sample, site, 0]
                    g2 = likelihoods[sample, site, 2]
                    g0 = g0 if g0 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
                    g2 = g2 if g2 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
                    contribution = math.log(g2) - math.log(g0)
                    f_eval += 1
                    if abs(contribution) > cell_tie:
                        ev[site] += w * contribution
                        if sample != last_sup[site]:
                            sup[site] += 1
                            last_sup[site] = sample
                    elif contribution != 0.0:
                        f_band += 1
            elif partner < k:
                for site in range(lo, hi):
                    if not observed[sample, site]:
                        continue
                    g0 = likelihoods[sample, site, 0]
                    g1 = likelihoods[sample, site, 1]
                    g2 = likelihoods[sample, site, 2]
                    g0 = g0 if g0 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
                    g1 = g1 if g1 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
                    g2 = g2 if g2 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
                    if haplotypes[partner, site] == 0:
                        cost0 = -math.log(g0)
                        cost1 = -math.log(g1)
                    else:
                        cost0 = -math.log(g1)
                        cost1 = -math.log(g2)
                    contribution = cost0 - cost1
                    f_eval += 1
                    if abs(contribution) > cell_tie:
                        ev[site] += w * contribution
                        if sample != last_sup[site]:
                            sup[site] += 1
                            last_sup[site] = sample
                    elif contribution != 0.0:
                        f_band += 1
            else:
                for site in range(lo, hi):
                    if not observed[sample, site]:
                        continue
                    g0 = likelihoods[sample, site, 0]
                    g1 = likelihoods[sample, site, 1]
                    g2 = likelihoods[sample, site, 2]
                    g0 = g0 if g0 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
                    g1 = g1 if g1 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
                    g2 = g2 if g2 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
                    q0 = cohort[sample, site, 0]
                    q2 = cohort[sample, site, 1]
                    half_q1 = 0.5 * max(0.0, 1.0 - (q0 + q2))
                    f_ref = q0 + half_q1
                    f_alt = q2 + half_q1
                    v0 = f_ref * g0 + f_alt * g1
                    v1 = f_ref * g1 + f_alt * g2
                    cost0 = -math.log(v0 if v0 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR)
                    cost1 = -math.log(v1 if v1 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR)
                    contribution = cost0 - cost1
                    f_eval += 1
                    if abs(contribution) > cell_tie:
                        ev[site] += w * contribution
                        if sample != last_sup[site]:
                            sup[site] += 1
                            last_sup[site] = sample
                    elif contribution != 0.0:
                        f_band += 1
        evaluated[founder] = f_eval
        banded[founder] = f_band
        for site in range(length):
            support = sup[site]
            evidence = ev[site]
            supporters[founder, site] = support
            if evidence >= 0.0:
                value = 1.0 / (1.0 + math.exp(-evidence))
            else:
                exponential = math.exp(evidence)
                value = exponential / (1.0 + exponential)
            probability[founder, site] = value
            if support >= min_supporters:
                if value >= min_call_probability:
                    calls[founder, site] = 1
                elif 1.0 - value >= min_call_probability:
                    calls[founder, site] = 0
    return probability, supporters, calls, evaluated, banded


def align_tied_rows(ref_rows: np.ndarray, other_rows: np.ndarray) -> list[tuple[int, ...]]:
    """Complete optimal Hamming-distance partner set ``J*(i)`` in ``other_rows`` for each row ``i`` of ``ref_rows``.

    Uses one minimum-weight bipartite matching (``linear_sum_assignment``) over exact integer Hamming mismatch
    counts plus exact ``O(K^3)`` integer Floyd-Warshall on the contracted residual graph when both panels share
    the same non-zero founder count ``K``, returning ALL partners ``j`` that belong to at least one globally
    optimal matching (invariant under founder permutation, 0/1 allele swap and chromosome mirror, independent
    of solver tie-breaking). Falls back to exact row equality matching when ``ref_rows.shape[0] != other_rows.shape[0]``
    or ``K == 0``.
    """
    ref = np.asarray(ref_rows)
    other = np.asarray(other_rows)
    k = int(ref.shape[0])
    if k == 0:
        return []
    if other.shape[0] != k or ref.shape[1] != other.shape[1]:
        if other.shape[0] == 0 or ref.shape[1] != other.shape[1]:
            return [() for _ in range(k)]
        return [tuple(int(j) for j in np.flatnonzero(np.all(other == row, axis=1))) for row in ref]
    if k == 1:
        return [(0,)]

    dist = np.empty((k, k), dtype=np.int64)
    for i in range(k):
        dist[i] = np.count_nonzero(other != ref[i], axis=1)
    row_ind, col_ind = linear_sum_assignment(dist)
    partner = np.empty(k, dtype=np.int64)
    partner[row_ind] = col_ind

    # Contracted residual graph on matched pairs (i, partner[i]): edge i -> i' replaces (i, partner[i]) with
    # (i, partner[i']) at incremental integer weight w[i, i']. Optimality of ``partner`` guarantees all directed
    # cycles have weight >= 0 (no negative cycles), so (i, partner[i']) belongs to some optimal matching iff
    # w[i, i'] + sp[i', i] == 0, where sp is all-pairs shortest path distance (exact in int64: |sp| <= K * L).
    w = dist[:, partner] - dist[np.arange(k), partner][:, None]
    sp = w.copy()
    for m in range(k):
        sp = np.minimum(sp, sp[:, m : m + 1] + sp[m : m + 1, :])
    tight = (w + sp.T) == 0
    return [tuple(int(j) for j in np.sort(partner[tight[i]])) for i in range(k)]


def _shared_alternative_calls(haplotypes, unknown, probability, support, calls, alternatives):
    """Conservative calls across connected components of optimal founder matchings over all tied winners.

    Builds the undirected graph on every tied panel's rows (panel 0 = representative solution, panels 1..M-1 =
    alternatives) with edges from every pairwise ``align_tied_rows(P_a, P_b)`` call, then intersects every row
    in each connected component. Every equal-K component has the exact same multiplicity in every panel, so the
    released row multiset is invariant to representative choice, panel order and row permutation, and equivariant
    under 0/1 allele swap and chromosome mirror.
    """
    rows0 = np.where(unknown, -1, haplotypes).astype(np.int8)
    k0 = int(rows0.shape[0])
    if k0 == 0 or not alternatives:
        return
    all_rows = [rows0]
    all_prob = [np.asarray(probability, dtype=np.float64).copy()]
    all_sup = [np.asarray(support).copy()]
    all_calls = [np.asarray(calls, dtype=np.int8).copy()]
    for panel, panel_unknown, panel_probability, panel_support, panel_calls in alternatives:
        all_rows.append(np.where(panel_unknown, -1, panel).astype(np.int8))
        all_prob.append(np.asarray(panel_probability, dtype=np.float64).copy())
        all_sup.append(np.asarray(panel_support).copy())
        all_calls.append(np.asarray(panel_calls, dtype=np.int8).copy())

    m = len(all_rows)
    offsets = [0]
    for r in all_rows:
        offsets.append(offsets[-1] + int(r.shape[0]))
    n_verts = offsets[-1]
    parent = list(range(n_verts))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry

    for a in range(m):
        off_a = offsets[a]
        for b in range(a + 1, m):
            off_b = offsets[b]
            matches = align_tied_rows(all_rows[a], all_rows[b])
            for i, js in enumerate(matches):
                u = off_a + i
                for j in js:
                    _union(u, off_b + j)

    components: dict[int, list[tuple[int, int]]] = {}
    for a in range(m):
        off_a = offsets[a]
        for i in range(int(all_rows[a].shape[0])):
            root = _find(off_a + i)
            components.setdefault(root, []).append((a, i))

    for members in components.values():
        panel0_founders = [i for a, i in members if a == 0]
        if not panel0_founders:
            continue
        if len({a for a, _ in members}) < m:
            for founder in panel0_founders:
                calls[founder] = -1
                probability[founder] = 0.5
                support[founder] = 0
            continue
        comp_rows = np.asarray([all_rows[a][i] for a, i in members], dtype=np.int8)
        comp_calls = np.asarray([all_calls[a][i] for a, i in members], dtype=np.int8)
        comp_prob = np.asarray([all_prob[a][i] for a, i in members], dtype=np.float64)
        comp_sup = np.asarray([all_sup[a][i] for a, i in members])
        agreed = (
            (comp_calls[0] >= 0)
            & np.all(comp_rows == comp_rows[0:1], axis=0)
            & np.all(comp_calls == comp_calls[0:1], axis=0)
        )
        alt = comp_calls[0] == 1
        out_prob = np.where(
            agreed,
            np.where(alt, np.min(comp_prob, axis=0), np.max(comp_prob, axis=0)),
            0.5,
        )
        out_sup = np.where(agreed, np.min(comp_sup, axis=0), 0)
        out_calls = np.where(agreed, comp_calls[0], -1).astype(np.int8)
        for founder in panel0_founders:
            calls[founder] = out_calls
            probability[founder] = out_prob
            support[founder] = out_sup


def _search_status(summary: SearchSummary) -> DiscoverySearchStatus:
    """Freeze the exact computational status, separating only declared diagnostics."""
    return DiscoverySearchStatus(
        k_values=summary.k_values,
        k_log_scores=summary.k_log_scores,
        natural_k_ceiling=summary.natural_k_ceiling,
        expansions=summary.expansions,
        data_starts=summary.data_starts,
        exact_scores=summary.exact_scores,
        exact_score_cache_hits=summary.exact_score_cache_hits,
        residual_calls=summary.residual_calls,
        residual_rows=summary.residual_rows,
        limits=summary.limits,
        heuristic_gauge_cuts=summary.heuristic_gauge_cuts,
        stop_reason=summary.stop_reason,
        certified=summary.certified,
        tie_quantum=summary.tie_quantum,
        ambiguous=summary.ambiguous,
        tied_alternatives=summary.tied_alternatives,
        score_margin=summary.score_margin,
        search_incomplete=summary.search_incomplete,
        omissions=tuple(DiscoveryOmission(**item) for item in summary.omissions),
        unresolved=summary.unresolved,
        archive_max_k=summary.archive_max_k,
        shadow_merged=summary.shadow_merged,
        shadow_merge_delta_nats=summary.shadow_merge_delta_nats,
    )


def materialise(
    block: int,
    site_start: int,
    positions: np.ndarray,
    kept: np.ndarray,
    likelihoods: np.ndarray,
    observed: np.ndarray,
    search: BlockSearch,
    config: DiscoveryParameters,
    diagnostics: BlockDiagnostics | None = None,
    cohort: np.ndarray | None = None,
    *,
    kept_only: bool = False,
) -> DiscoveredBlock:
    """The DiscoveredBlock of a searched block: the selected panel released by the raw rule.

    When ``kept_only=True``, ``likelihoods``, ``observed`` and ``cohort`` are already restricted
    to the block's ``kept`` sites (avoiding full-span desert buffers) and released outputs are
    scattered back onto the full ``len(positions)`` axis.
    """
    solution = search.selected
    if diagnostics is not None:
        diagnostics.capture_search(search.summary)
    length = len(positions)
    kept_mask = np.ascontiguousarray(kept, dtype=np.bool_)
    n_kept = int(np.count_nonzero(kept_mask))
    if kept_only:
        if observed.ndim != 2 or observed.shape[1] != n_kept:
            raise ValueError(f"kept_only observed must have {n_kept} sites; got shape {observed.shape}")
        if likelihoods.ndim != 3 or likelihoods.shape[:2] != observed.shape or likelihoods.shape[2] != 3:
            raise ValueError(
                f"kept_only likelihoods must have shape ({observed.shape[0]}, {n_kept}, 3); got {likelihoods.shape}"
            )
        if cohort is not None and (cohort.ndim != 3 or cohort.shape[:2] != observed.shape or cohort.shape[2] != 2):
            raise ValueError(
                f"kept_only cohort must have shape ({observed.shape[0]}, {n_kept}, 2); got {cohort.shape}"
            )
    if solution is None:
        return DiscoveredBlock(
            block=int(block),
            site_start=int(site_start),
            positions=np.ascontiguousarray(positions, dtype=np.int64),
            kept=kept_mask,
            latent=np.empty((0, n_kept), dtype=np.int8),
            calls=np.empty((0, length), dtype=np.int8),
            alt_probability=np.full((0, length), 0.5),
            support=np.zeros((0, length), dtype=np.int32),
            unknown_mass=1.0,
            unknown_copies=0.0,
            copies=0,
            nll=math.inf,
            search=_search_status(search.summary),
            latent_unknown=np.empty((0, n_kept), dtype=np.bool_),
        )
    k = solution.k
    if kept_only:
        observed_kept = np.ascontiguousarray(observed, dtype=np.bool_)
        likelihoods_kept = np.ascontiguousarray(likelihoods, dtype=np.float64)
        cohort_kept = None if cohort is None else np.ascontiguousarray(cohort, dtype=np.float64)
    else:
        observed_kept = np.ascontiguousarray(observed[:, kept_mask])
        likelihoods_kept = np.ascontiguousarray(likelihoods[:, kept_mask])
        cohort_kept = None if cohort is None else np.ascontiguousarray(cohort[:, kept_mask])
    sol_rle = solution.bin_assignments
    mask = None if sol_rle is not None else solution_tie_mask(solution)
    probability_kept, supporters_kept, calls_kept, evaluated, banded = _release(
        likelihoods_kept,
        solution.haplotypes,
        solution.assignments,
        observed_kept,
        cohort_kept,
        config.release,
        solution.quanta,
        mask,
        bin_assignments=sol_rle,
    )
    events = dict(search.summary.tie_events)
    events["discovery.release.cell_band"] = dict(decisions=evaluated, inside_tie=banded, wide=0, boundary=0)
    if diagnostics is not None:
        diagnostics.capture_search(search.summary, tie_events=events)
    summary = _search_status(search.summary)
    alt_probability = np.full((k, length), 0.5, dtype=np.float64)
    alt_probability[:, kept_mask] = probability_kept
    support = np.zeros((k, length), dtype=np.int32)
    support[:, kept_mask] = supporters_kept
    calls = np.full((k, length), -1, dtype=np.int8)
    calls[:, kept_mask] = calls_kept
    latent_unknown = unknown_alleles(
        solution.assignments, observed_kept, k, tie_mask=mask, bin_assignments=sol_rle
    )
    seen = {known_content_key(solution.haplotypes, latent_unknown)}
    tied, tied_nll, tied_unknown = [], [], []
    alternatives = []
    for panel in search.alternatives:
        panel_rle = panel.bin_assignments
        panel_mask = None if panel_rle is not None else solution_tie_mask(panel)
        unknown = unknown_alleles(
            panel.assignments, observed_kept, panel.k, tie_mask=panel_mask, bin_assignments=panel_rle
        )
        key = known_content_key(panel.haplotypes, unknown)
        if key in seen:
            continue
        seen.add(key)
        tied.append(np.ascontiguousarray(panel.haplotypes, dtype=np.int8))
        tied_nll.append(float(panel.nll))
        tied_unknown.append(np.ascontiguousarray(unknown, dtype=np.bool_))
        panel_probability, panel_support, panel_calls = release_alleles(
            likelihoods_kept,
            panel.haplotypes,
            panel.assignments,
            observed_kept,
            cohort_kept,
            config.release,
            panel.quanta,
            panel_mask,
            bin_assignments=panel_rle,
        )
        alternatives.append((panel.haplotypes, unknown, panel_probability, panel_support, panel_calls))
    if alternatives:
        _shared_alternative_calls(
            solution.haplotypes, latent_unknown, probability_kept, supporters_kept, calls_kept, alternatives
        )
        alt_probability[:, kept_mask] = probability_kept
        support[:, kept_mask] = supporters_kept
        calls[:, kept_mask] = calls_kept

    # D-proc: observed-site-weighted fractional unknown copies across active samples.
    has_depth = observed_kept.any(axis=1)
    copies = 2 * int(np.count_nonzero(has_depth))
    if sol_rle is not None:
        u_sum = math.fsum(np.asarray(sol_rle.unknown_float, dtype=np.float64)[has_depth].tolist())
        # Keep u_sum as first argument so an unexpected NaN propagates to DiscoveredBlock.__post_init__ rather than clamping to 0.
        u_copies = min(max(u_sum, 0.0), float(copies))
        u_mass = 1.0 if copies == 0 else u_copies / float(copies)
    else:
        u_copies = float(int(np.asarray(solution.unknown_slots)[has_depth].sum()))
        u_mass = unknown_copy_mass(solution.unknown_slots, has_depth)

    return DiscoveredBlock(
        block=int(block),
        site_start=int(site_start),
        positions=np.ascontiguousarray(positions, dtype=np.int64),
        kept=kept_mask,
        latent=np.ascontiguousarray(solution.haplotypes, dtype=np.int8),
        calls=calls,
        alt_probability=alt_probability,
        support=support,
        unknown_mass=u_mass,
        unknown_copies=u_copies,
        copies=copies,
        nll=float(solution.nll),
        search=summary,
        latent_unknown=np.ascontiguousarray(latent_unknown, dtype=np.bool_),
        tied_panels=tuple(tied),
        tied_panel_nll=np.asarray(tied_nll, dtype=np.float64),
        tied_unknown=tuple(tied_unknown),
    )


__all__ = ["DiscoveredBlock", "align_tied_rows", "release_alleles", "materialise"]
