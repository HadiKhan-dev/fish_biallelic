"""Site decisions on complete and partial counts, without hidden inputs."""

import numpy as np
from scipy.stats import binom

from haploom.site_quality import (
    _background,
    _products,
    classification_error,
    expected_carriers,
    fit_sites,
    inactive_screen,
    recount,
    site_statistics,
    survey,
)


def _scan(*tiles):
    exposure, products = zip(*(survey(ad) for ad in tiles), strict=True)
    totals = sum(exposure)
    moments = np.vstack(products)
    rate = classification_error(moments)
    return np.column_stack((np.vstack([site_statistics(ad, totals, rate) for ad in tiles]), moments))


def test_native_depth_support_and_marker_limit():
    hi = np.iinfo(np.int32).max
    ad = np.array([[[9, -1], [0, 0], [hi, hi]], [[-1, 9], [-1, -1], [0, 0]]], np.int32)
    np.testing.assert_array_equal(survey(ad)[0], [[2*int(hi), 2], [0, 1]])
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


def test_disjoint_triples_with_one_heterozygous_carrier():
    # Sum all 7 x 7 outcomes for a private heterozygote and one
    # homozygote. Between-library products alone have zero information
    # on the heterozygote balance in this example.
    a, b = np.indices((7, 7)).reshape(2, -1)
    d = np.full((2, len(a)), 6.)
    moments = np.stack(_products(d, 2*np.stack((a, b))-d))
    p = binom.pmf(a, 6, .41)*binom.pmf(b, 6, .03)
    e, interval = _background((moments @ p)[None, :])
    # Allow for iterative convergence, well below sampling uncertainty.
    np.testing.assert_allclose([e, *interval], [.03, .41, .59], rtol=1.e-8, atol=1.e-9)
    # Five reads from a single sample cannot form the pair of triples.
    q = np.stack(_products(d[:1]-1, 2*a[None, :]-5.))
    np.testing.assert_allclose(q[3:], 0., rtol=1.e-9, atol=1.e-10)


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
        # A few deeper libraries can identify errors in some cells but
        # still leave the median site with zero observed wrong reads.
        a = rng.binomial(4, np.choose(dosage[:5], [.01, .5, .99]))
        ad[:5] = np.stack([4-a, a], axis=2)
        assert fit_sites(_scan(ad)).passing.mean() > .99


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
    counted = expected_carriers(ad, clean, classification_error(stats[:, 9:]))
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
    got = expected_carriers(samples[:, None, :], clean, .02)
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
    result = fit_sites(_scan(*tiles))
    np.testing.assert_array_equal(base.rule_bits, result.rule_bits)
    np.testing.assert_array_equal(base.kept, result.kept)
    # Numerical solvers and sums change their floating-point order.
    np.testing.assert_allclose(base.carriers, result.carriers, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose([base.error, *base.balance], [result.error, *result.balance],
                               rtol=1e-8, atol=1e-8)


def test_dispersion_and_error_cores_survive_many_biased_loci():
    # Shared site loss changes total exposure. Allele-dependent loss also
    # redistributes reads among libraries. Only the latter should inflate
    # the conditional dispersion tail. Genotypes never enter the screen.
    rng = np.random.default_rng(922154)
    n, m = 96, 3600
    rate = rng.lognormal(0., .2, (n, 1))*rng.lognormal(0., .07, m)*10
    dosage = rng.binomial(2, rng.uniform(.1, .9, m), (n, m))
    shifted = np.arange(m) % 3 == 0
    error = np.arange(m) % 23 == 0
    p = np.choose(dosage, (np.where(error, .1, .001), .5, .999))

    def measure(expected):
        depth = rng.poisson(expected)
        alt = rng.binomial(depth, p)
        ad = np.stack([depth-alt, alt], axis=2).astype(np.int32)
        # The planted mechanism only affects true REF homozygotes.
        # Include every site when counting the burden of actual misreads.
        return fit_sites(_scan(ad)).rule_bits, ((dosage == 0)*alt).sum(axis=0)

    common = rate.copy()
    common[:, shifted] *= rng.uniform(.25, .6, shifted.sum())
    neutral, _ = measure(common)
    biased, wrong = measure(rate*(1.-.46*dosage*shifted))
    # Broad margins separate the planted loss and sequencing faults from
    # incidental tail events. r1 intentionally responds to total shifts.
    assert np.mean((neutral[~error] & 12) != 0) < .01
    assert np.mean((biased[shifted & ~error] & 4) != 0) > .85
    assert np.mean((biased[~shifted & ~error] & 12) != 0) < .02
    # Some planted sites have no REF reads to corrupt. Evaluate the
    # fraction of errors removed across all sites, including weak ones.
    planted = ~shifted & error
    flagged = (biased & 8) != 0
    assert wrong[planted & flagged].sum() > .85*wrong[planted].sum()
    assert not flagged[planted & (wrong == 0)].any()
    # Swapping the reference cannot change the decision.
    rng = np.random.default_rng(779)
    depth = rng.poisson(rate)
    alt = rng.binomial(depth, p)
    ad = np.stack([depth-alt, alt], axis=2).astype(np.int32)
    calls = fit_sites(_scan(ad)).rule_bits
    np.testing.assert_array_equal(calls, fit_sites(_scan(ad[:, :, ::-1])).rule_bits)
    # The affected genotype is common at these sites.
    common_ref = (dosage == 0).sum(axis=0) >= n/4
    assert np.mean((calls[error & common_ref] & 8) != 0) > .85


def test_common_clean_variants_do_not_look_like_read_errors():
    # At a fixed 2% classification error, mixed reads from heterozygotes
    # leak into the wrong-read tail at common, clean sites in big cohorts.
    rng = np.random.default_rng(49878)
    n, m = 2000, 1400
    freq = np.where(np.arange(m) % 5, .05, .5)
    g = rng.binomial(2, freq, (n, m))
    dp = rng.poisson(6, g.shape)
    alt = rng.binomial(dp, np.choose(g, [.003, .5, .997]))
    ad = np.stack([dp-alt, alt], axis=2).astype(np.int32)
    stats = _scan(*np.split(ad, 7, axis=1))
    # Sampling error over 16 million reads is small on this scale.
    assert .0025 < classification_error(stats[:, 9:]) < .0035
    site = fit_sites(stats)
    assert "r3" in site.applied_rules
    assert ((site.rule_bits[freq > .4] & 8) != 0).mean() < .01


def test_total_depth_is_referenced_to_the_same_dense_population():
    rng = np.random.default_rng(51480)
    n, m = 40, 3500
    shifted = np.arange(m) % 20 < 9
    rate = rng.lognormal(0., .04, m)*22
    rate[shifted] *= rng.uniform(.15, .60, shifted.sum())
    dp = rng.poisson(rate, (n, m))
    alt = rng.binomial(dp, .5)
    site = fit_sites(_scan(np.stack((dp-alt, alt), axis=2)))
    rejected = (site.rule_bits & 2) != 0
    assert rejected[shifted].mean() > .95
    assert rejected[~shifted].mean() < .01


def test_displaced_majority_does_not_swamp_the_densest_depth_population():
    # At 70% displaced sites even an uncontaminated median inside the
    # bulk is unavailable. The diffuse population still has lower density.
    rng = np.random.default_rng(435010)
    m = 4000
    shifted = np.arange(m) % 10 < 7
    rate = 11*rng.lognormal(0., .085, m)*rng.lognormal(0., .2, (116, 1))
    rate[:, shifted] *= rng.uniform(.2, .65, shifted.sum())
    d = rng.poisson(rate)
    alt = rng.binomial(d, .5)
    site = fit_sites(_scan(np.stack([d-alt, alt], axis=2).astype(np.int32)))
    rejected = (site.rule_bits & 2) != 0
    assert rejected[shifted].mean() > .90
    assert rejected[~shifted].mean() < .03


def test_wrong_read_screen_survives_a_short_but_supported_axis():
    rng = np.random.default_rng(584809)
    n, m = 48, 1200
    dose = rng.binomial(2, rng.uniform(.08, .92, m), (n, m))
    d = rng.poisson(1000, dose.shape)
    affected = np.arange(m) % 16 == 0
    e = np.where(affected, .072, .01)
    alternate = rng.binomial(d, np.choose(dose, [e, .5, 1-e]))
    ad = np.stack((d-alternate, alternate), axis=2).astype(np.int32)
    q = fit_sites(_scan(ad))
    calls = (q.rule_bits & 8) != 0
    assert "r3" in q.applied_rules and calls[affected].mean() > .95
    assert calls[~affected].mean() < .02
    assert not fit_sites(_scan(ad[:, :999])).applied


def test_mixed_genotypes_with_heterozygote_dispersion():
    # In a large cohort a small, systematic leakage of heterozygous
    # cells into either homozygote is easily mistaken for excess errors.
    rng = np.random.default_rng(418855)
    n, m = 2500, 1400
    common = np.arange(m) % 5 == 0
    dose = rng.binomial(2, np.where(common, .5, .05), (n, m)).astype(np.int8)
    depth = rng.poisson(6, dose.shape)
    bad = np.arange(m) % 23 == 0
    error = np.where(bad, .072, .004)
    p = np.choose(dose, (error, .5, 1.-error))
    p[dose == 1] = rng.beta(9.5, 9.5, np.count_nonzero(dose == 1))
    alt = rng.binomial(depth, p)
    ad = np.stack((depth-alt, alt), axis=2).astype(np.int32)
    stats = _scan(*np.split(ad, 14, axis=1))
    rate = classification_error(stats[:, 9:])
    fit = fit_sites(stats, classifier_error=rate)
    flags = (fit.rule_bits & 8) != 0
    assert fit.fits["r3"].leakage_limit is not None
    assert np.mean(flags[common & ~bad]) < .02
    assert np.mean(flags[bad]) > .9
    assert np.mean(flags[~common & ~bad]) < .02


def test_no_variation_or_information_in_error_contrast():
    # Exact mean of the same wrong and right half-count prior in an
    # uninformative assay. A noisy denominator must not dictate r5.
    for contrast in (0., -2., 2.):
        m = np.zeros((4, 9))
        m[:, :3] = 100000, contrast, -100
        assert abs(classification_error(m)-.02) < .0001


def test_unestimated_dispersion_leaves_the_total_depth_rule():
    ad = np.zeros((1, 1200, 2), np.int32)
    ad[:, :, 0] = 5
    ad[:, :6, 0] = 100
    site = fit_sites(_scan(ad))
    assert "r2" not in site.applied_rules and site.fits["r2"].reason
    assert site.flagged["r1"] == 6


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
        rate = classification_error(survey(ad)[1])
        first = recount(base, expected_carriers(ad, clean, rate))
        second = recount(rev, expected_carriers(ad[::-1], clean[::-1], rate))
        np.testing.assert_array_equal(first.rule_bits, second.rule_bits)
        assert first.kept[50] == keep
    near = base.carriers.copy()
    near[:3] = 2 + np.array([-1e-6, 0., 1e-6])
    np.testing.assert_array_equal(recount(base, near).rule_bits[:3] & 32, [32, 0, 0])
