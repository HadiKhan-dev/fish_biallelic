"""Graded pedigree support is coherent across transmission, panel and graph evidence."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.pedigree.budget import (
    cluster,
    directional,
    graph_release,
    parameters,
    preprocessing,
    scan,
    second_set,
    transmission,
)
from tests.support.pedigree import identical_evidence

pytestmark = pytest.mark.method_unit("pd18")

# Well above floating-point reduction noise, below a single marker's contribution.
_TOL = dict(rtol=1e-9, atol=1e-10)


def _evidence(raw):
    """Six biallelic diagnostic sites. IDs 0/1 and 2/3 are one SNP apart."""
    codes = np.array([0, 1, 31, 63])
    distance = np.array([[int(a ^ b).bit_count() for a in codes] for b in codes])
    b = raw.shape[1]
    width = np.full(b, 4, dtype=np.int64)
    offsets = np.arange(b + 1, dtype=np.int64) * 16
    u = np.tile(1 - np.exp2(-distance), (b, 1, 1)).ravel()
    return offsets, width, u, np.full_like(u, 63.0 / 64)


def _transmission(raw, ends, ev):
    n = len(raw)
    panel = np.zeros((n, parameters.X_WIDTH))
    dyads = np.zeros((n, n, parameters.D_DONOR_HET + 1))
    return transmission.metrics(panel, dyads, raw, ends, ev, 0, 1)


def test_ambiguous_homozygosity_cannot_switch_an_unchanged_transmission():
    # Mixing two independent orientation weights used to add >0.3 false
    # changes here even though the same two copies persist at all three bins.
    raw = np.array([[[0, 1], [1, 0], [0, 1]], [[0, 0]] * 3], dtype=np.int16)
    ends = np.array([3], dtype=np.int64)
    offsets, widths, u, q = identical_evidence(raw)
    ev = offsets, widths, 0.75 * u, q * (63.0 / 64)
    v = _transmission(raw, ends, ev)
    assert v[5] > 0.9
    assert_allclose(v[10:17], np.zeros(7), **_TOL)


def test_complements_include_tied_assignments_and_only_supported_disagreement():
    genotypes = np.array([[0, 3], [0, 0], [3, 3], [2, 2], [1, 1], [2, 1], [-1, 3]], dtype=np.int16)
    raw = np.repeat(genotypes[:, None], 6, axis=1)
    ends = np.array([2, 6], dtype=np.int64)
    ev = _evidence(raw)
    cov, miss, worst, off = second_set.profile(raw, ends, ev, 0, np.int32(1))
    # For the second allele 3, donors 2 and 1 have one and five disagreements.
    # A rejection counts only on thresholds where the named anchor has support.
    expected = np.array([0.0, 31.0 / 64, 61.0 / 64, 31.0 / 64, 0.0])
    assert_allclose(miss[2:], 6 * expected, **_TOL)
    assert_allclose(worst[2:], 4 * expected, **_TOL)
    assert_allclose(cov[2:], 6 * np.array([63, 62, 62, 62, 0]) / 64, **_TOL)
    assert_allclose(off[2:], 4 * np.array([0, 62, 62, 62, 0]) / 64, **_TOL)
    # Reversing components and either unphased order must not decide the donation.
    swapped = np.ascontiguousarray(raw[:, ::-1, ::-1])
    other = second_set._profile_par(swapped, np.array([4, 6]), ev, 0, np.int32(1))
    assert_allclose(other, (cov, miss, worst, off), **_TOL)


def test_abundance_private_copy_and_flatness_treat_related_alternatives_consistently():
    raw = np.array([[[0, 0], [0, 0]], [[1, 1], [1, 1]], [[3, 3], [3, 3]]], np.int16)
    ends = np.array([2], np.int64)
    ev = _evidence(raw)
    sig = cluster.signatures(raw, ev)
    er = directional.error_rates(raw, ends, ev)
    # The nearest external allele and genotype both conflict on half the unit interval.
    assert_allclose(sig[0, [1, 3, 6]], [0.5, 31.0 / 128, 0.5], **_TOL)
    assert_allclose(er[0, parameters.ER_PRIVATE], 1.0, **_TOL)
    assert sig[0, 3] > sig[2, 3]
    # The two peers differ by one and six markers. Average after requiring
    # repeat agreement. Cubing the mean would combine support across peers.
    assert_allclose(sig[0, 18], (31 / 64) ** 3 / 2, **_TOL)
    assert_allclose(sig[0, 19], (63 / 64) ** 3, **_TOL)
    assert er[0, parameters.ER_PRIVATE] < er[2, parameters.ER_PRIVATE]
    raw[1:, 0] = 0
    flat, _ = preprocessing.occupancy(raw, ends, ev)
    er = directional.error_rates(raw, ends, ev)
    assert flat[0] > flat[1] > flat[2]
    assert_allclose(er[:, parameters.ER_CHANGES], [0, 0.25, 63 / 128], **_TOL)
    separated = directional.error_rates(raw, np.array([1, 2]), ev)
    assert_allclose(separated[:, parameters.ER_CHANGES], np.zeros(3), **_TOL)


def test_unobserved_classes_supply_neither_support_nor_conflicts():
    raw = np.array([[[0, 0], [1, 2]], [[2, 3], [0, 1]], [[2, 2], [3, 3]]], np.int16)
    ends = np.array([2], np.int64)
    off, widths, u, q = _evidence(raw)
    ev = off, widths, np.zeros_like(u), np.zeros_like(q)
    flat, reuse = preprocessing.occupancy(raw, ends, ev)
    assert_allclose(flat, np.zeros(3), **_TOL)
    assert_allclose(reuse, np.zeros(3), **_TOL)
    assert_allclose(cluster.signatures(raw, ev), np.zeros((3, 20)), **_TOL)
    assert_allclose(directional.error_rates(raw, ends, ev), np.zeros((3, 5)), **_TOL)
    assert_allclose(_transmission(raw, ends, ev)[:22], np.zeros(22), **_TOL)
    assert_allclose(second_set.profile(raw, ends, ev, 0, np.int32(1)), np.zeros((4, 3)), **_TOL)


def test_radix_descendant_weights_match_path_relaxation_with_cycles_and_competing_paths():
    rng = np.random.default_rng(1802051000)
    n = 96
    edge = np.zeros((n, n))
    # At most two proposed pair members and one additional marginal parent per child.
    rows = np.arange(n)
    for _ in range(3):
        edge[rows, rng.integers(n, size=n)] = rng.random(n)
    np.fill_diagonal(edge, 0)
    edge[1, 0] = edge[0, 1] = 1
    edge[2, 0], edge[3, 0], edge[4, 2], edge[4, 3] = 0.8, 0.9, 0.9, 0.85
    parent, child = np.nonzero(edge.T)
    offsets = np.zeros(n + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(np.bincount(parent, minlength=n))
    got = second_set._descendants(0, offsets, child.astype(np.int32), edge[child, parent])
    ref = np.zeros(n)
    ref[0] = 1
    # Synchronous updates add one edge per iteration. A maximal simple path has < n edges.
    for _ in range(n - 1):
        ref = np.maximum(ref, (edge * ref).max(axis=1))
    assert_allclose(got, ref, **_TOL)


def test_directional_tract_matches_all_independent_bin_outcomes_at_each_pivot():
    # Diploid copies are identical within each sample. Every comparison at a
    # bin therefore has the specified common conflict and support masses.
    differences = np.array([1, 3, 0, 2, 4])
    called = np.array([4, 5, 0, 4, 4])
    b = len(called)
    raw = np.repeat(np.array([[0, 0], [1, 1]], dtype=np.int16)[:, None], b, axis=1)
    off, width, u, q = identical_evidence(raw)
    conflict = 1.0 - np.exp2(-differences)
    available = 1.0 - np.exp2(-called)
    ev = off, width, u * np.repeat(conflict, 4), q * np.repeat(available, 4)
    ends = np.array([b], dtype=np.int64)
    # Oracle enumerates all 3**5 assignments: conflict, affirmative, missing.
    # For each pivot count conflicts between the nearest affirmative flanks.
    states = np.indices((3,) * b).reshape(b, -1).T
    law = np.stack([conflict, available - conflict, 1.0 - available])
    weight = np.prod(law[states, np.arange(b)], axis=1)
    expected = np.zeros(b)
    for pivot in np.flatnonzero(available):
        for k in range(b):
            span = states[:, min(k, pivot):max(k, pivot) + 1]
            expected[pivot] += weight[(states[:, k] == 0) & ~np.any(span == 1, axis=1)].sum()
    dyads = np.zeros((2, 2, parameters.D_DONOR_HET + 1))
    dyads[0, 1, parameters.D_KNOWN] = available.sum()
    dyads[0, 1, parameters.D_INCOMPATIBLE] = conflict.sum()
    counts = directional.observations(raw)

    def scores(channel):
        rates = directional.error_rates(raw, ends, channel)
        return directional.observe(dyads, raw, ends, channel, rates, counts, rates.mean(axis=0), 0, 1)

    v = scores(ev)
    assert_allclose(v[[4, 22]] * b, [expected.max(), conflict.sum() - expected.max()], **_TOL)
    reverse = off, width, *(table.reshape(b, 4)[::-1].copy().ravel() for table in ev[2:])
    assert_allclose(scores(reverse), v, **_TOL)
    # Hard conflicts, two flanking tracts separated by one affirmative bin.
    hard = off, width, u * np.repeat([1, 1, 0, 1, 0], 4), q
    assert_allclose(scores(hard)[[4, 22]] * b, [2.0, 1.0], **_TOL)


def test_training_tract_and_absence_rivals_agree_in_both_directions():
    from haplotype_reconstruction.science.pedigree.budget import scan

    rng = np.random.default_rng(1802061000)
    n, b = 7, 32
    raw = rng.integers(0, 4, size=(n, b, 2), dtype=np.int16)
    raw[0, 5, 1] = -1
    ends = np.array([11, b], dtype=np.int64)
    ev = _evidence(raw)
    d = scan.scan(ev, raw, ends)[1]
    er = directional.error_rates(raw, ends, ev)
    stats = er.mean(axis=0)
    counts = directional.observations(raw)
    # Split on the two affected predictors, then compare the actual production
    # absence calculation to direct training predictions for every rival.
    trees = np.array([
        [[4, 0.0, 1.0, 2.0, 0.5], [-1, -1, 0, 0, 0], [-1, 2, 0, 0, 0]],
        [[22, 0.0, 1.0, 2.0, 0.6], [-1, 1, 0, 0, 0], [-1, -2, 0, 0, 0]],
    ], dtype=np.float64)
    edges = np.full((n, 2), -1, dtype=np.int32)
    uncertainty = 100 * stats[parameters.ER_PRIVATE] + 40 * stats[parameters.ER_VOLATILITY]
    uncertainty += 3 * np.exp(-stats[parameters.ER_CHANGES] * b / 8)
    expected = np.empty(n)
    for c in range(n):
        peers = np.flatnonzero(np.arange(n) != c)
        conflict = d[c, peers, parameters.D_INCOMPATIBLE].min() / b
        visible = d[c, peers, parameters.D_KNOWN].min() / b
        cred = -np.expm1(-conflict / 0.035) * er[c, parameters.ER_COVERAGE] * visible
        assert cred > 0
        scores = [
            directional.predict_one(directional.observe(d, raw, ends, ev, er, counts, stats, c, j), 0.0, trees)
            for j in peers
        ]
        expected[c] = -max(scores) - uncertainty + np.log(cred)
    assert expected.min() > -100
    got = directional._absence_core(d, raw, ends, ev, edges, 0.0, trees, er)
    assert_allclose(got, expected, **_TOL)

    # A withdrawn link can affect just one unresolved parent. Other people
    # still compete as rivals, including those outside the target mask.
    soft = np.zeros((n, n))
    soft[0, 1] = 0.25
    soft[4, 3] = 1.0
    targets = np.arange(n) % 2 == 1
    full = directional._absence_core(d, raw, ends, ev, edges, 0.0, trees, er, soft)
    subset = directional._absence_core(d, raw, ends, ev, edges, 0.0, trees, er, soft, targets)
    assert_allclose(subset, np.where(targets, full, -100.0), **_TOL)


def _enumerate_hit_orders(raw, ev):
    """Oracle for one short component, enumerating all resolution and phase choices."""
    from itertools import product

    width = int(ev[1][0])
    clash = ev[2].reshape(-1, width, width)
    same = 1.0 - ev[3].reshape(clash.shape) + clash
    levels = np.unique(np.r_[0.0, clash.ravel(), same.ravel(), 1.0])
    expected = np.zeros(6)
    for lower, upper in zip(levels[:-1], levels[1:], strict=True):
        z = (lower + upper) / 2
        choices = []
        for k in range(raw.shape[1]):
            x, y = raw[0, k]
            a, b = raw[1, k]
            if min(x, y, a, b) < 0:
                continue
            hit_x = min(same[k, x, a], same[k, x, b]) <= z
            hit_y = min(same[k, y, a], same[k, y, b]) <= z
            if (hit_x or hit_y) and same[k, x, y] <= z:
                choices.append(((k, x, y), (k, y, x)))
            elif clash[k, x, y] > z:
                if hit_x and z < min(clash[k, y, a], clash[k, y, b]):
                    choices.append(((k, x, y),))
                elif hit_y and z < min(clash[k, x, a], clash[k, x, b]):
                    choices.append(((k, y, x),))
        mass = (upper - lower) / np.prod([len(row) for row in choices])
        for path in product(*choices):
            values = np.zeros(6)
            for (p, a, b), (k, x, y) in zip(path[:-1], path[1:], strict=True):
                d = z < min(clash[p, a, x], clash[k, a, x])
                r = z < min(clash[p, b, y], clash[k, b, y])
                values[0] += d and r
                values[1] += d and z >= max(same[p, b, y], same[k, b, y])
                values[2] += r and z >= max(same[p, a, x], same[k, a, x])
                cross = min(max(same[p, a, y], same[k, a, y]), max(same[p, b, x], same[k, b, x]))
                values[3] += d and r and z >= cross
            values[4:] = values[1:3] > 0
            expected += mass * values
    return expected


def _check_hit_orders(raw, ev, expected):
    ends = np.array([raw.shape[1]], dtype=np.int64)
    v = _transmission(raw, ends, ev)
    assert_allclose(v[[13, 14, 15, 16, 17, 21]], expected, **_TOL)
    dyads = np.zeros((2, 2, parameters.D_DONOR_HET + 1))
    dyads[0, 1, parameters.D_KNOWN] = v[0] * raw.shape[1]
    rates = directional.error_rates(raw, ends, ev)
    counts = directional.observations(raw)
    row = directional.observe(dyads, raw, ends, ev, rates, counts, rates.mean(axis=0), 0, 1)
    assert_allclose(row[12:16] * max(1.0, dyads[0, 1, parameters.D_KNOWN]), expected[:4], **_TOL)


def test_sparse_middle_bin_preserves_previous_donation_at_other_resolutions():
    # One transmitted switch. The middle bin only forces the first copy
    # for resolutions on [1/4,1/2), with stronger support on either side.
    raw = np.array([[[0, 2], [0, 2], [1, 2]], [[0, 1]] * 3], dtype=np.int16)
    dense = [[0, 5, 5], [5, 0, 6], [5, 6, 0]]
    sparse = [[0, 1, 2], [1, 0, 1], [2, 1, 0]]
    conflict = 1.0 - np.exp2(-np.array([dense, sparse, dense], dtype=float))
    support = 1.0 - np.exp2(-np.repeat([10.0, 2.0, 10.0], 9))
    ev = np.arange(4, dtype=np.int64) * 9, np.full(3, 3, np.int64), conflict.ravel(), support
    expected = _enumerate_hit_orders(raw, ev)
    assert_allclose(expected[[1, 4]], 31 / 32 - 1 / 1024, **_TOL)
    for label in (0, 1, -1):
        raw[0, 1, 0] = label
        if label == 1:
            # Keep the residual copy different at both assayed sites so
            # the middle bin has no high-threshold homozygote evidence.
            conflict[1] = conflict[1][[1, 0, 2]][:, [1, 0, 2]]
        assert_allclose(_enumerate_hit_orders(raw, ev), expected, **_TOL)
        _check_hit_orders(raw, ev, expected)
        _check_hit_orders(np.ascontiguousarray(raw[:, ::-1, ::-1]), ev, expected)


def test_shared_resolution_hit_counts_and_component_flags_with_unordered_copies():
    raw = np.array([[[0, 3], [1, 2], [2, 1], [1, 0], [3, 0]],
                    [[0, 1], [1, 2], [1, 3], [0, 1], [3, 2]]], dtype=np.int16)
    ev = _evidence(raw)
    expected = _enumerate_hit_orders(raw, ev)
    _check_hit_orders(raw, ev, expected)
    raw[:, ::2] = raw[:, ::2, ::-1].copy()
    _check_hit_orders(np.ascontiguousarray(raw[:, ::-1]), ev, expected)


def test_ambiguous_homozygote_evidence_preserves_unaffected_forcing_intervals():
    raw = np.array([[[0, 2], [0, 2], [1, 2]], [[0, 1]] * 3], dtype=np.int16)
    dense = [[0, 5, 5], [5, 0, 6], [5, 6, 0]]
    sparse = [[0, 1, 1], [1, 0, 2], [1, 2, 0]]
    conflict = 1.0 - np.exp2(-np.array([dense, sparse, dense], dtype=float))
    support = 1.0 - np.exp2(-np.repeat([10.0, 2.0, 10.0], 9))
    ev = np.arange(4, dtype=np.int64) * 9, np.full(3, 3, np.int64), conflict.ravel(), support
    # The middle bin is affirmative for both orders above resolution 3/4.
    # Only [1/1024, 3/4) now supports the donated-only change.
    expected = _enumerate_hit_orders(raw, ev)
    assert_allclose(expected[[1, 4]], 0.75 - 1 / 1024, **_TOL)
    _check_hit_orders(raw, ev, expected)


def test_recurrence_conditions_on_opportunity_across_bins_and_missing_peers():
    raw = np.zeros((4, 3, 2), dtype=np.int16)
    raw[3, 1:] = -1  # second bin has three eligible peers
    raw[2, 2] = -1  # third bin has only two, so contributes no peer estimate
    ev = identical_evidence(raw)
    off, widths, u, q = ev
    q[off[0]:off[1]] = 0.5
    q[off[1]:off[2]] = 0.75
    m = cluster.signatures(raw, (off, widths, u, q))
    # A truly identical genotype contributes equally to both columns.
    assert_allclose(m[:, 18], m[:, 19], **_TOL)
    x = np.zeros((4, parameters.X_WIDTH))
    x[:, parameters.X_SINGLE_DONOR] = -1
    p = np.full((4, 2), -1, np.int32)
    dyads = np.zeros((4, 4, 9))
    rates = directional.error_rates(raw, np.array([3]), ev)
    args = x, p, dyads, 3, graph_release.paths(x, p), rates
    wt = 4 * 0.5**3 + 3 * 0.75**3
    expected = (graph_release.SHARING_SCALE + wt) / (1 + wt)
    assert_allclose(graph_release.exposure_from_tables(*args, m)[2], expected, **_TOL)
    assert_allclose(
        graph_release.exposure_from_tables(*args, np.zeros_like(m))[2], graph_release.SHARING_SCALE, **_TOL
    )


def test_generation_gap_support_uses_only_the_excess_independent_vote():
    proposals = np.full((6, 2), -1, dtype=np.int32)
    proposals[0] = (1, 2)
    votes = np.array([0.8, 0.75, 0.75, 0.0, 0.0, 0.0])
    for first, second, reverse, expected in (
        ((3, 4), (3, 5), 0.75, 0.0),
        ((2, 4), (3, 5), 0.75, 0.75),
        ((4, 2), (0, 3), 0.75, 0.75),
        ((2, 4), (1, 5), 0.75, 0.0),
        ((2, 4), (1, 5), 0.25, 0.5),
        ((2, 4), (1, 5), 0.95, 0.2),
        ((2, 4), (1, 5), 1.e-6, 0.75 - 1.e-6),
        ((2, 0), (3, 5), 0.75, 0.0),
        ((2, 0), (1, 5), 0.25, 0.0),
        ((2, 4), (0, 1), 0.25, 0.5),
        ((3, 4), (5, 1), 0.75, 0.75),
    ):
        proposals[1], proposals[2] = first, second
        votes[2] = reverse
        for parents in ((1, 2), (2, 1)):
            proposals[0] = parents
            observed = scan._linked_support(proposals, votes, 0, *parents)
            assert_allclose(observed, expected, **_TOL)


def test_generation_gap_support_fades_at_a_near_tie_in_either_direction():
    pair = np.array([[1, 2], [2, 3], [1, 4], [-1, -1], [-1, -1]], dtype=np.int32)
    dyad = np.zeros((5, 5, 9))
    dyad[:, :, parameters.D_KNOWN] = 10.0
    best = np.zeros(5)
    for focal, reverse in ((0.02, 0.04), (0.02, 0.0), (0.02, 1.e-6), (0.0, 0.02), (1.e-6, 0.02)):
        gap = np.array([focal, 0.04, reverse, 0.0, 0.0])
        x = scan.observed(pair, dyad, best, gap, np.zeros((5, 5)), np.zeros(5), np.ones(5), 10, 1)
        focal_weight = -np.expm1(-400 * focal)
        expected = focal_weight * abs(np.expm1(-40 * gap[1]) - np.expm1(-40 * gap[2]))
        assert_allclose(x[0, parameters.X_COPARENT_LINK], expected, **_TOL)
        assert_allclose(x[0, parameters.X_COPARENT_VOTE], focal_weight * -np.expm1(-40 * gap[1]), **_TOL)


def test_linked_support_reduces_the_gap_penalty_only_when_a_gap_exists():
    v = np.array([0.0, 1.0, 0.0, 0.0, 7.0, 0.01, 0.1, 1.0])
    discounts = [graph_release.discount(v, t) for t in (0.0, 0.25, 0.75, 1.0)]
    assert all(a < b for a, b in zip(discounts[:-1], discounts[1:], strict=True))
    v[1] = 0.0  # No discrepancy to discount.
    assert_allclose(graph_release.discount(v, 0.0), graph_release.discount(v, 1.0), **_TOL)
