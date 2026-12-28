"""Site decisions on complete and partial counts, without hidden inputs."""

import numpy as np
from scipy.stats import binom

from haploom.site_quality import (
    _background,
    _products,
    expected_carriers,
    fit_sites,
    inactive_screen,
    recount,
    sample_depth,
    site_statistics,
)


def _scan(ad):
    return site_statistics(ad, sample_depth(ad))


def test_native_depth_support_and_marker_limit():
    hi = np.iinfo(np.int32).max
    ad = np.array([[[9, -1], [0, 0], [hi, hi]], [[-1, 9], [-1, -1], [0, 0]]], np.int32)
    np.testing.assert_array_equal(sample_depth(ad), [[2*int(hi), 2], [0, 1]])
    stats = _scan(ad)
    assert np.isnan(stats[0, 0]) and np.isfinite(stats[1:, 0]).all()
    assert np.isnan(stats[:, 1]).all()  # no pair of exposed libraries
    # Even a large count on one side has unidentified total depth.
    no_counts = ad.copy()
    no_counts[:, 0, :] = -1
    # Substantially below the precision of a read or a posterior carrier.
    np.testing.assert_allclose(_scan(no_counts), stats, atol=1e-9, rtol=1e-9, equal_nan=True)
    empty = fit_sites(_scan(np.empty((4, 0, 2), np.int32)))
    assert not empty.applied and empty.reason and len(empty.kept) == 0
    absent = fit_sites(_scan(np.full((6, 1010, 2), -1, np.int32)))
    assert not absent.applied and absent.kept.all() and absent.background_reason


def test_moment_recovery_with_an_exact_binomial_enumeration():
    # An equal mixture of two homozygous samples or two heterozygotes,
    # over every count at depth six. No dosage assignment or fitted q.
    depth = 6
    a, b = np.indices((depth+1, depth+1)).reshape(2, -1)
    support = np.stack((a, b))
    m = np.stack(_products(np.full_like(support, depth, float), 2*support-depth))
    probability = sum(binom.pmf(a, depth, p)*binom.pmf(b, depth, p) for p in (.03, .41))/2
    e, balance = _background((m @ probability)[None, :])
    # Allow iterative moment convergence and accumulation drift far below
    # the noise of even a high-coverage contig.
    np.testing.assert_allclose([e, *balance], [.03, .41, .59], rtol=1e-8, atol=1e-9)
    assert _background(np.zeros((5, 9))) == (None, None)


def test_free_dosage_can_absorb_the_first_two_read_moments():
    # Equal mixtures of opposite homozygotes and universal heterozygosity
    # have identical single-read margins despite different carrier counts.
    # Include monomorphic and ordinary sites in the same empirical core.
    rng = np.random.default_rng(5202)
    n, sites = 100, 1500
    dosage = rng.binomial(2, rng.uniform(.1, .9, sites), (n, sites))
    dosage[:, ::4] = 1
    dosage[:, 1::4] = 0
    dosage[:n//2, 2::4] = 0
    dosage[n//2:, 2::4] = 2
    for depth in (1, 2):
        a = rng.binomial(depth, np.choose(dosage, [.01, .5, .99]))
        ad = np.stack([depth-a, a], axis=2).astype(np.int32)
        quality = fit_sites(_scan(ad))
        assert quality.applied and quality.passing.all()
        assert quality.error is None and quality.balance is None
        for rule in ("r3", "r4"):
            assert quality.fits[rule].observations == 0 and quality.fits[rule].reason
        # One deeper library does not establish a site-wide excess.
        a = rng.binomial(4, np.choose(dosage[0], [.01, .5, .99]))
        ad[0] = np.stack([4-a, a], axis=1)
        result = fit_sites(_scan(ad))
        assert result.passing.all() and result.background_reason


def test_weighted_responsibilities_and_report_only_r5():
    # At this depth the genotype likelihoods have disjoint numeric support.
    dosage = np.array([[0, 0, 0, 2], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 1, 1]])
    ad = np.stack((2-dosage, dosage), axis=2).astype(np.int32)*5000
    ad = np.tile(ad, (1, 250, 1))
    stats = _scan(ad)
    short = fit_sites(stats[:-1])
    off = fit_sites(stats, enabled=False)
    assert short.enabled and not short.applied and short.kept.all() and short.reason
    assert not off.enabled and not off.applied and off.kept.all() and off.reason
    assert inactive_screen(999).reason == short.reason and np.isnan(short.carriers).all()
    assert inactive_screen(1000, enabled=False).reason == off.reason and np.isnan(off.carriers).all()
    assert inactive_screen(1000) is None
    initial = fit_sites(stats)
    assert initial.applied and initial.passing.all()
    # Allow accumulation drift well under a fractional sample.
    np.testing.assert_allclose(initial.carriers[:4], [0, 1, 2, 2], atol=1e-9, rtol=1e-9)
    np.testing.assert_array_equal(initial.rule_bits[:4], [32, 32, 0, 0])
    other = fit_sites(stats, drop_uninformative=False)
    np.testing.assert_array_equal(initial.rule_bits, other.rule_bits)
    assert other.kept.all() and "r5" not in other.removed_only_by
    assert other.flagged["r5"] == initial.removed_only_by["r5"] == 500
    clean = np.array([1., 1., .75, 0.])
    counted = expected_carriers(ad, clean)
    np.testing.assert_allclose(counted[:4], [0., 0., .75, 1.75], atol=1e-9, rtol=1e-9)
    final = recount(initial, counted)
    assert not final.kept.any() and final.passing.all()
    assert final.fits is initial.fits and initial.kept.sum() == 500
    assert recount(other, counted).kept.all()


def test_clean_weight_enters_the_frequency_fit_before_counting():
    # Compare a small ambiguous marker to independent fixed-point equations.
    samples = np.array([[1, 0], [3, 0], [1, 2], [0, 5], [0, 0], [-1, 8]], np.int32)
    clean = np.array([.4, 1., .25, 0., 1., 1.])
    alt = np.array([.02, .5, .98])
    likelihood = (1-alt)**samples[:3, :1] * alt**samples[:3, 1:]
    q = np.full(3, 1/3)
    for _ in range(100):
        mass = likelihood*q
        count = (mass/mass.sum(axis=1, keepdims=True) * clean[:3, None]).sum(axis=0)
        q = (.5+count)/(1.5+count.sum())
    got = expected_carriers(samples[:, None, :], clean)
    # Two solver stopping criteria should agree within one billionth of a sample.
    np.testing.assert_allclose(got, count.sum()-count.max(), atol=1e-9, rtol=1e-9)


def test_separate_and_coincident_artifacts_across_tiles_and_recodings():
    rng = np.random.default_rng(175799)
    n, sites = 48, 1600
    dosage = rng.choice([0, 1, 2], size=(n, sites))
    rate = np.full(sites, 40.)
    rate[:12] = 5.
    rate[12:24] = 160.
    rate[60:72] = 160.
    depth = rng.poisson(rate, size=(n, sites))
    depth[1:, 24:36] = 0
    depth[0, 24:36] = 40*n
    error, balance = np.full(sites, .01), np.full(sites, .5)
    error[36:48] = error[60:72] = .07
    balance[48:60] = .27
    a = rng.binomial(depth, np.choose(dosage, (error, balance, 1-error)))
    ad = np.stack([depth-a, a], axis=2).astype(np.int32)
    base = fit_sites(_scan(ad))
    assert base.applied
    for segment, mask in ((slice(24), 2), (slice(24, 36), 4), (slice(36, 48), 8),
                          (slice(48, 60), 16), (slice(60, 72), 10)):
        assert ((base.rule_bits[segment] & mask) == mask).mean() > .9
    assert base.passing[72:].mean() > .99
    assert base.removed_only_by["r1"] < base.flagged["r1"]
    assert all(fit.cut is not None and fit.tail_quartiles for fit in base.fits.values())
    # Split through the coincident injections and flip a subset of sites.
    data = ad[rng.permutation(n)]
    data[:, ::3] = data[:, ::3, ::-1].copy()
    tiles = np.split(data, [66, 301], axis=1)
    sums = sum(map(sample_depth, tiles))
    result = fit_sites(np.vstack([site_statistics(x, sums) for x in tiles]))
    np.testing.assert_array_equal(base.rule_bits, result.rule_bits)
    np.testing.assert_array_equal(base.kept, result.kept)
    # Numerical solvers and sums change their floating-point order.
    np.testing.assert_allclose(base.carriers, result.carriers, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose([base.error, *base.balance], [result.error, *result.balance],
                               rtol=1e-8, atol=1e-8)


def test_support_boundary_is_independent_of_library_order():
    # Two strongly supported non-modal genotypes. The tiny responsibilities
    # on other states can place the sum on either side of two by rounding.
    a, b = np.meshgrid(np.arange(51, 63), np.arange(34, 46))
    ad = np.zeros((10, 1024, 2), np.int32)
    ad[:, :, 0] = 50
    ad[:8, :a.size, 0] = a.ravel()
    ad[8, :a.size, 0] = b.ravel() - 16
    ad[8, :a.size, 1] = 16
    ad[9, :a.size] = (19, 19)
    ad[5:, a.size:] = (25, 25)
    base = fit_sites(_scan(ad))
    rev = fit_sites(_scan(ad[::-1].copy()))
    np.testing.assert_array_equal(base.rule_bits, rev.rule_bits)
    assert base.kept[50] and rev.kept[50]
    for weight, keep in ((1., True), (.99999, False)):
        clean = np.ones(10)
        clean[-1] = weight
        first = recount(base, expected_carriers(ad, clean))
        second = recount(rev, expected_carriers(ad[::-1], clean[::-1]))
        np.testing.assert_array_equal(first.rule_bits, second.rule_bits)
        assert first.kept[50] == keep
    near = base.carriers.copy()
    near[:3] = 2 + np.array([-1e-6, 0., 1e-6])
    np.testing.assert_array_equal(recount(base, near).rule_bits[:3] & 32, [32, 0, 0])
