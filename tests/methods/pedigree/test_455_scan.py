"""Graded donor evidence, masked trios, shortlist expansion and exact complement support."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.pedigree.budget import pair_scoring, parameters, scan

pytestmark = pytest.mark.method_unit("pd18")

# Smaller than one direct-channel unit and larger than summation-order drift.
RTOL, ATOL = 1e-9, 1e-10


def _evidence(calls):
    """Direct SNP support computed independently on [bins, classes, markers]."""
    bins, k, _ = calls.shape
    joint = (calls[:, :, None] >= 0) & (calls[:, None, :] >= 0)
    diff = joint & (calls[:, :, None] != calls[:, None, :])
    fail = 1.0 - np.exp2(-diff.sum(axis=-1))
    valid = 1.0 - np.exp2(-joint.sum(axis=-1))
    return np.arange(bins + 1, dtype=np.int64) * k * k, np.full(bins, k, np.int64), fail.ravel(), valid.ravel()


def test_grading_before_selection_and_on_the_complement():
    calls = np.zeros((8, 8, 10), np.int8)
    calls[:, 6, 0] = 1
    calls[:, 1, :5] = 1
    calls[:, 2] = 1
    calls[:, 3] = -1
    ev = _evidence(calls)
    raw = np.repeat(np.array([[7, 2], [2, 2], [6, 6], [1, 1]], np.int16)[:, None], 8, axis=1)
    ends = np.array([4, 8], np.int64)
    pair, dyad, best, second, *_ = scan.scan(ev, raw, ends)
    assert_array_equal(pair[0], [2, 1])
    assert_allclose(dyad[0, 2:4, parameters.D_INCOMPATIBLE], [4., 7.75], rtol=RTOL, atol=ATOL)
    assert best[0] < second[0]
    edges = np.full((4, 2), -1, np.int32)
    near = pair_scoring.spread(raw, ends, ev, 0, 1, edges)
    edges[2, 0] = 0
    far = pair_scoring.spread(raw, ends, ev, 0, 1, edges)
    assert 0 < near < far
    # A donor whose founder has no observed alleles cannot support or contradict a transmission.
    raw[2] = 3
    _, dyad, *_ = scan.scan(ev, raw, ends)
    assert_allclose(dyad[0, 2], 0.0, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("markers", [10, 20])
def test_soft_shortlist_matches_independent_exhaustive_search(markers):
    """Ten calls exercise the lossless compact representation, twenty the high precision one."""
    rng = np.random.default_rng(1801051020 + markers)
    n, bins, k = 14, 69, 9
    ends = np.array([23, 69], np.int64)
    calls = rng.integers(0, 2, (bins, k, markers), dtype=np.int8)
    calls[rng.random(calls.shape) < 0.15] = -1
    ev = _evidence(calls)
    raw = rng.integers(0, k, (n, bins, 2), dtype=np.int16)
    raw[rng.random(raw.shape) < 0.12] = -1
    raw[0, :7] = -1
    raw[1, :, 1] = -1
    exact = scan.scan(ev, raw, ends, n)
    capped = scan.scan(ev, raw, ends, 4)
    assert_array_equal(exact[0], capped[0])
    for col in (1, 2, 3, 5, 6):
        assert_allclose(exact[col], capped[col], rtol=RTOL, atol=ATOL)
    d = exact[1]
    assert np.all(d[:, :, parameters.D_DONOR_HOMO] + d[:, :, parameters.D_DONOR_HET] <= d[:, :, 0] + ATOL)
    x = [scan.observed(*stats[:7], bins, len(ends)) for stats in (exact, capped)]
    assert_allclose(x[0], x[1], rtol=RTOL, atol=ATOL)
    active = x[0][:, parameters.X_SINGLE_DONOR] >= 0
    idx = (np.flatnonzero(active), x[0][active, parameters.X_SINGLE_DONOR].astype(int))
    for col in (4, 7, 8):
        assert_allclose(exact[col][idx], capped[col][idx], rtol=RTOL, atol=ATOL)

    # Enumerate both orientations and all four transmissions, without intermediate dyad pooling.
    for child in (0, 1):
        remaining = np.delete(np.arange(n), child)
        i, j = np.tril_indices(n - 1, k=-1)
        p, q = remaining[i], remaining[j]
        exists = np.all(raw[p] >= 0, axis=-1) & np.all(raw[q] >= 0, axis=-1)
        exists &= np.any(raw[child] >= 0, axis=-1)
        error = np.ones_like(exists, float)
        fit = np.zeros_like(error)
        for left in (0, 1):
            for right in (0, 1):
                for switch in (0, 1):
                    fail = np.zeros_like(error)
                    support = np.ones_like(error)
                    for donor, slot, copy in ((p, left, switch), (q, right, 1 - switch)):
                        allele = raw[child, :, copy]
                        key = ev[0][:-1] + k * np.maximum(allele, 0) + np.maximum(raw[donor, :, slot], 0)
                        fail = np.maximum(fail, np.where(allele < 0, 0.0, ev[2][key]))
                        support = np.minimum(support, np.where(allele < 0, 1.0, ev[3][key] - ev[2][key]))
                    error = np.minimum(error, fail)
                    fit = np.maximum(fit, support)
        bad = np.sum(error * exists, axis=1)
        good = np.sum(fit * exists, axis=1)
        rates = np.where(bad + good > 0, (bad + .5) / (bad + good + 1.), 2.)
        assert_allclose([exact[2][child], exact[3][child]], np.sort(rates)[:2], rtol=RTOL, atol=ATOL)


def test_donor_transition_requires_two_distinguishing_flanks():
    raw = np.array([[[0, 1], [0, 1]], [[0, 0], [0, 2]], [[1, 1], [1, 1]]], np.int16)
    calls = np.zeros((2, 3, 10), np.int8)
    calls[:, 1] = 1
    calls[1, 2, :6] = 1
    for d, expected in ((0, 0.0), (1, 0.5), (6, 1 - 2**-6)):
        calls[0, 2, :d] = 1
        _, dyad, *_ = scan.scan(_evidence(calls), raw, np.array([2], np.int64))
        assert_allclose(dyad[0, 1, parameters.D_DONOR_CHANGES], expected, rtol=RTOL, atol=ATOL)


def test_exchange_intersects_both_hit_intervals_and_is_reversal_invariant():
    # Donor changes (0,1) to (3,1) with one discordant site between 0 and 3.
    # The first and last unique donor matches are supported up to 7/8 and 31/32.
    # The change is invisible above 1/2, so exchanged mass is 7/8 - 1/2.
    calls = np.zeros((3, 4, 10), np.int8)
    calls[:, 1] = 1
    calls[0, 2, -3:] = 1
    calls[2, 2, -5:] = 1
    calls[:, 3, 0] = 1
    calls[1] = -1
    raw = np.array([
        [[0, 2], [-1, 2], [1, 2]],
        [[0, 1], [0, 1], [3, 1]],
        [[2, 2], [0, 1], [1, 0]],
        [[1, 3], [0, 3], [0, 2]],
    ], dtype=np.int16)
    ends = np.array([3], np.int64)
    forward = scan.scan(_evidence(calls), raw, ends)
    assert_allclose(forward[1][0, 1, parameters.D_FORCED_EXCHANGES], .375, rtol=RTOL, atol=ATOL)
    swapped = raw.copy()
    swapped[::2, 0] = raw[::2, 0, ::-1]
    swapped[1::2, 2] = raw[1::2, 2, ::-1]
    reverse = scan.scan(_evidence(calls[::-1]), swapped[:, ::-1].copy(), ends)
    assert_array_equal(forward[0], reverse[0])
    for first, last in zip(forward[1:], reverse[1:], strict=True):
        assert_allclose(first, last, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("middle", [0, 1, -1])
def test_sparse_hit_retains_both_uncovered_flanks(middle):
    from haplotype_reconstruction.science.pedigree.junctions import local_evidence

    # The dense ends force opposite copies on [1/1024, 31/32). The middle
    # hit on [1/4, 1/2) cannot erase the previous copy at any other resolution.
    dense = np.array([[0] * 10, [1] * 5 + [0] * 5, [0] * 5 + [1] * 5], np.int8)
    sparse = np.array([[0, 0], [1, 0], [0, 1]], np.int8)
    calls = np.column_stack((dense, sparse, dense))
    u, q = local_evidence(calls, np.array([10, 2, 10], np.int64))
    ev = np.arange(4, dtype=np.int64) * 9, np.full(3, 3, np.int64), u.ravel(), q.ravel()
    raw = np.array([[[0, 2], [middle, 2], [1, 2]], [[0, 1], [0, 1], [0, 1]]], np.int16)
    _, d, *_ = scan.scan(ev, raw, np.array([3], np.int64))
    assert_allclose(d[0, 1, parameters.D_FORCED_EXCHANGES], 31 / 32 - 1 / 1024, rtol=RTOL, atol=ATOL)


def test_forced_exchange_matches_per_resolution_history():
    # Explicitly replay each threshold between adjacent breakpoints, keeping
    # one last forced copy per threshold. Include holes and a repeated component.
    rng = np.random.default_rng(1801051047)
    k, b = 6, 32
    calls = rng.integers(0, 2, (b, k, 8), np.int8)
    calls[rng.random(calls.shape) < .2] = -1
    ev = _evidence(calls)
    raw = rng.integers(0, k, (4, b, 2), np.int16)
    raw[0, ::8, 0] = -1
    raw[1, 3::11, 1] = -1
    ends = np.array([16, 32], np.int64)
    u = ev[2].reshape(b, k, k)
    match = ev[3].reshape(b, k, k) - u
    levels = np.unique(np.r_[0., 1., u.ravel(), 1. - match.ravel()])
    _, d, *_ = scan.scan(ev, raw, ends)
    for child, donor in ((0, 1), (1, 0), (2, 3), (3, 2)):
        total = 0.0
        for low, high in zip(levels[:-1], levels[1:], strict=True):
            z = (low + high) / 2.0
            for first, last in ((0, 16), (16, 32)):
                previous = last_t = label = -1
                for t in range(first, last):
                    copies, parents = raw[child, t], raw[donor, t]
                    if min(*copies, *parents) < 0:
                        continue
                    rejects = u[t][np.ix_(copies, parents)]
                    fits = match[t][np.ix_(copies, parents)]
                    if rejects.min() + fits.max() <= 0:
                        continue
                    if previous >= 0:
                        old = raw[donor, previous]
                        diff = np.minimum(u[previous], u[t])[np.ix_(old, parents)]
                        if min(np.diag(diff).max(), np.diag(diff[:, ::-1]).max()) > z:
                            label = -1
                    previous = t
                    if u[t, parents[0], parents[1]] <= z or np.sum(rejects > z) != 3:
                        continue
                    ok = np.argwhere(fits >= 1.0 - z)
                    if len(ok) == 1:
                        hit = parents[ok[0, 1]]
                        if label >= 0 and min(u[t, hit, label], u[last_t, hit, label]) > z:
                            total += high - low
                        label, last_t = hit, t
        assert_allclose(d[child, donor, parameters.D_FORCED_EXCHANGES], total, rtol=RTOL, atol=ATOL)


def test_graded_search_effort_is_invariant_under_permutation():
    rng = np.random.default_rng(1801051050)
    raw = rng.integers(0, 9, (23, 90, 2), np.int16)
    raw[rng.random(raw.shape) < .12] = -1
    calls = rng.integers(0, 2, (90, 9, 10), np.int8)
    ev = _evidence(calls)
    ends = np.array([20, 50, 90], np.int64)
    perm = rng.permutation(len(raw))
    reference = np.zeros((len(raw), 3), np.int64)
    permuted = np.zeros_like(reference)
    first = scan.scan(ev, raw, ends, 12, reference)
    other = scan.scan(ev, raw[perm], ends, 12, permuted)
    assert_array_equal(reference[perm], permuted)
    remapped = np.where(other[0] >= 0, perm[other[0]], -1)
    assert_array_equal(np.sort(first[0][perm], axis=1), np.sort(remapped, axis=1))
