"""Conditional physical depth contrasts, independent sparse oracles and masks."""
from dataclasses import fields

import numpy as np
import pytest

from haploom.read_dependence import (
    finish_dependence,
    fit_read_dependence,
    neighbor_weights,
    read_margins,
    read_moments,
)


def close(got, expected):
    # Prefix sweeps and sample reductions change accumulation order. These
    # tolerances are far smaller than any sampling error in these fixtures.
    np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-9, equal_nan=True)


def test_direct_complete_pair_moments_with_two_physical_endpoints():
    rng = np.random.default_rng(810)
    bp = np.r_[1, 26, 51, 52, 78, 501, 5010, 5011, 5050, 10001, 10011, 25001, 25003, 25007]
    counts = rng.poisson(3., (5, len(bp), 2)).astype(np.int32)
    counts[0, :2] = (-1, 8)
    counts[1:3, 3] = (4, -1)
    counts[2:, 6] = (-1, -1)
    counts[3, 4] = 0
    keep = bp != 52
    means, depths, scales = read_margins(counts, keep)
    complete = (counts >= 0).all(axis=2) & keep
    x = counts.sum(axis=2)
    expected = np.where(complete, x, 0)
    close(means, expected.sum(1) / complete.sum(1))
    np.testing.assert_array_equal(depths, expected.sum(0))
    close(scales, (means[:, None] * complete).sum(0))
    rows = read_moments(bp, counts, keep, means, depths, scales)
    # No unstructured offset can be measured on such a short contig.
    assert np.isinf(rows.control_se).all()
    close(rows.offset, 0.)
    regions = ((bp - 1 + 1) * 24 - 1) // bp[-1]
    for i in range(len(counts)):
        idx = np.flatnonzero(complete[i])
        a, b = np.triu_indices(len(idx), 1)
        a, b = idx[a], idx[b]
        lag = rows.upper_bp.searchsorted(bp[b] - bp[a])
        other = np.arange(len(counts)) != i
        predicted = np.zeros(len(bp))
        predicted[keep] = means[i] * expected[other].sum(0)[keep] / (
            (means[other, None] * complete[other]).sum(0)[keep])
        contrast = (x[i, a] - x[i, b]) * ((x[i, a] - x[i, b]) - predicted[a] + predicted[b])
        n = len(rows.upper_bp)
        np.testing.assert_array_equal(rows.pairs[i], np.bincount(lag, minlength=n))
        for omitted in range(-1, 24):
            active = (regions[a] != omitted) & (regions[b] != omitted)
            mass = np.bincount(lag[active], (x[i, a] + x[i, b])[active], minlength=n)
            numerator = np.bincount(lag[active], contrast[active], minlength=n)
            bank = np.full_like(mass, 0. if omitted < 0 else np.nan)
            target = np.divide(mass - numerator, mass, out=bank, where=mass > 0)
            if omitted < 0:
                close(rows.exposure[i], mass)
                close(rows.raw[i], target)
            else:
                close(rows.deleted[i, omitted], target)


@pytest.mark.parametrize("length", [0, 1, 15])
def test_unresolved_and_zero_weight_on_missing_flat_or_empty(length):
    bp = np.arange(1, length + 1, dtype=np.int64)
    counts = np.zeros((4, length, 2), np.int32)
    counts[0] = -1
    counts[1, :, 0] = -1
    counts[1, :, 1] = 90
    counts[2] = 7
    fit = fit_read_dependence(bp, counts, np.ones(length, bool))
    assert (fit.status == "unresolved").all()
    assert np.isinf(fit.standard_error).all()
    close(fit.weights, 0.)
    close(neighbor_weights(bp, fit.upper_bp, fit.weights[2]), 1.)


def test_heavy_counts_markers_and_reversed_alleles_preserve_the_curve():
    bp = np.r_[np.arange(1, 20001, 10), 20021, 20025]
    counts = np.random.default_rng(881).poisson(1000, (6, len(bp), 2)).astype(np.int32)
    counts[1, ::13, 1] = -1
    counts[2, ::17] = -1
    keep = (bp % 17) != 0
    a = fit_read_dependence(bp, counts, keep)
    order = np.array([3, 1, 5, 0, 4, 2])
    flipped = counts[order]
    flipped[:, ::2] = flipped[:, ::2, ::-1].copy()
    slices = np.split(flipped, [2, 5])
    means, depth, scales = zip(*(read_margins(c, keep) for c in slices), strict=True)
    b = finish_dependence(read_moments(bp, c, keep, m, sum(depth), sum(scales))
                          for c, m in zip(slices, means, strict=True))
    for field in fields(a):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if field.name not in ("upper_bp", "pooled", "pooled_se"):
            x = x[order]
        if y.dtype.kind == "f":
            close(x, y)
        else:
            np.testing.assert_array_equal(x, y)
    huge = np.full((2, 3, 2), np.iinfo(np.int32).max, np.int32)
    mean, depths, _ = read_margins(huge, np.ones(3, bool))
    close(mean, 2 * np.iinfo(np.int32).max)
    np.testing.assert_array_equal(depths, 4 * np.iinfo(np.int32).max)


def test_both_directions_inclusive_lags_last_bin_and_beyond():
    # Near the int64 map limit all operations must use differences.
    bp = np.iinfo(np.int64).max - np.array([910, 501, 475, 450, 400, 350, 349, 340, 25, 0])
    upper = np.array([25, 50, 100, 350])
    weights = np.array([.75, 0., .01, .4])
    idx = upper.searchsorted(abs(bp[:, None] - bp))
    mass = np.r_[weights, 0.][idx]
    np.fill_diagonal(mass, 0.)
    close(neighbor_weights(bp, upper, weights), 1 / (1 + mass.sum(1)))


def test_mixed_individuals_recover_gap_lobe_and_long_endpoints():
    rng = np.random.default_rng(8917)
    d = rng.permutation(np.tile([175, 350, 60_000, 120_000], 400))
    start = 1 + np.arange(len(d)) * 280000
    bp = np.column_stack([start, start + d]).ravel()
    paired = np.where(d == 350, .5, 0.)
    long = 1 - d / 120000
    geometry = np.repeat(np.stack([paired, long]), 4, axis=0)
    shared = rng.poisson(geometry)
    x = rng.poisson(1 - geometry) + shared
    y = rng.poisson(1 - geometry) + shared
    ad = np.zeros((len(x), len(bp), 2), np.int32)
    ad[:, ::2, 0], ad[:, 1::2, 0] = x, y
    fit = fit_read_dependence(bp, ad, np.ones(len(bp), bool))
    gap, lobe, across, beyond = fit.upper_bp.searchsorted([175, 350, 60000, 120000])
    assert fit.weights[:4, gap].mean() < .12
    assert fit.weights[:4, lobe].mean() > .30
    assert fit.weights[:4, across].mean() < .12
    assert fit.weights[4:, gap].mean() > .85
    assert fit.weights[4:, across].mean() > .30
    assert fit.weights[4:, beyond].mean() < .12


def test_weakly_supported_first_octave_adds_qc_mass_only():
    # Exactly 24 evenly spaced regions. Perfect agreement at 25 bp.
    # At 40 bp a complementary pair in 7 regions and identical counts
    # in 17 give signed excess 10/24 and a one-sided t ratio about 2.
    rng = np.random.default_rng(4991)
    bp = (1 + 250 * np.arange(960)[:, None] + np.array([0, 25, 125, 165])).ravel()
    signs = rng.random((2, 24, 40)).argsort(axis=2) >= 20
    a, b = signs
    c = np.logical_xor(b, np.arange(24)[:, None] >= 17)
    counts = np.zeros((1, len(bp), 2), np.int32)
    counts[0, :, 0] = 2 * np.stack([a, a, b, c], axis=-1).ravel()
    fit = fit_read_dependence(bp, counts, np.ones(len(bp), bool))
    close(fit.raw[0, 1], 10 / 24)
    assert fit.range_bp[0] == 25
    assert fit.reach_bp[0] == 50
    assert 0 < fit.applied_tail[0, 1] < fit.omitted[0] < fit.omitted_upper[0]
    close(fit.neighbour_mass[0], .5 * (1. + fit.applied_tail[0, 1]))
    # Deleting one region leaves the 25 bp contrast constant. The 40 bp
    # mean is (10 - sign)/23, with 17 positive and seven negative signs.
    loss = .5 * (10 - np.repeat([1., -1.], [17, 7])) / 23
    close(fit.neighbour_mass_se[0], np.sqrt(23) * loss.std())

    # An omitted tail contributes neither mass nor regional variability.
    c = np.logical_xor(b, np.arange(24)[:, None] >= 12)
    counts[0, 3::4, 0] = 2 * c.ravel()
    control = fit_read_dependence(bp, counts, np.ones(len(bp), bool))
    assert control.range_bp[0] == control.reach_bp[0] == 25
    close(control.neighbour_mass[0], .5)
    close(control.neighbour_mass_se[0], 0.)


@pytest.mark.parametrize("intensity", ["compressed", "regional"])
def test_local_noise_and_subpoisson_depth_are_not_shared_reads(intensity):
    rng = np.random.default_rng(550)
    bp = 1 + 1000 * np.arange(6000)
    if intensity == "compressed":
        depth = rng.binomial(4, .5, size=(8, len(bp)))
    else:
        level = rng.choice([.5, 3.5], (8, 60)).repeat(100, axis=1)
        depth = rng.poisson(level)
    ad = np.stack([depth, np.zeros_like(depth)], axis=-1).astype(np.int32)
    fit = fit_read_dependence(bp, ad, np.ones(len(bp), bool))
    assert fit.weights.mean(axis=0).max() < .1
    lower, upper = fit.intensity_bounds()
    assert np.all(lower <= upper)
    if intensity == "compressed":
        # All lags share one fitted divisor per library. The positive
        # unstructured intensity offset is a separate quantity.
        assert np.all(fit.increment_scale[:, fit.upper_bp.searchsorted(1000)] < .65)
    else:
        assert np.mean(fit.local_covariance) > .7
        # Exposure variation is not uniquely identified as molecular sharing.
        assert upper[:, fit.upper_bp.searchsorted(1000)].mean() > .7


def test_ten_long_read_lengths_do_not_support_whole_contig_reach():
    # The same ten read lengths give 12,000 dense markers per row. A
    # normal cutoff with 24 short deletion regions gave all twelve rows a
    # 1,199,900 bp reach on this concrete draw. Preserve shorter evidence.
    rng = np.random.default_rng(419100)
    bp = 1 + 100 * np.arange(12000)
    starts = rng.poisson(2 / 1200, (12, 13200)).cumsum(1)
    depth = starts[:, 1200:] - starts[:, :-1200]
    alt = rng.binomial(depth, .5)
    ad = np.stack([depth - alt, alt], axis=2).astype(np.int32)
    fit = fit_read_dependence(bp, ad, np.ones(len(bp), bool))
    assert np.all(fit.reach_bp <= 2 * 120000)
    assert np.median(fit.reach_bp) >= 60000


@pytest.mark.parametrize(("size", "keep", "seed"), [(512, .98, 652401), (64, .985, 655901)])
def test_independent_fixed_depth_holes_do_not_acquire_pooled_reach(size, keep, seed):
    # At 512 rows the small common deficit survived every row's penalty,
    # then all 512 inherited about 1.2 Mb of false sharing in a single call.
    rng = np.random.default_rng(seed)
    bp = 1 + 4000 * np.arange(2048)
    x = 48 * rng.binomial(1, keep, (size, len(bp)))
    alt = rng.binomial(x, .5)
    fit = fit_read_dependence(bp, np.stack([x-alt, alt], axis=2).astype(np.int32),
                              np.ones(len(bp), bool))
    assert not fit.reach_bp.any()
    assert not fit.weights.any()
    k = fit.upper_bp.searchsorted(4000)
    assert abs(fit.excess[:, k].mean()) < .025


@pytest.mark.parametrize("shared", [False, True])
def test_compressed_innovations_preserve_the_common_fraction(shared):
    # Binomial(4, .5) has dispersion .5. If adjacent counts share two of
    # four Bernoulli trials, subtraction alone recovers .25 instead of .5.
    rng = np.random.default_rng(652405 if shared else 652402)
    bp = 1 + 4000 * np.arange(2048)
    if shared:
        u = rng.binomial(2, .5, (512, len(bp)+1))
        x = u[:, 1:] + u[:, :-1]
    else:
        x = rng.binomial(4, .5, (512, len(bp)))
    alt = rng.binomial(x, .5)
    fit = fit_read_dependence(bp, np.stack([x-alt, alt], axis=2).astype(np.int32),
                              np.ones(len(bp), bool))
    k = fit.upper_bp.searchsorted(4000)
    assert abs(fit.increment_scale[:, k].mean() - .5) < .01
    assert abs(fit.excess[:, k].mean() - (.5 if shared else 0.)) < .01
    assert np.all(fit.range_bp == (4000 if shared else 0))


def test_same_raw_excess_does_not_hide_different_technology():
    # Both groups have mean depth two and raw excess .5 at 4 kb. They
    # differ only in marginal dispersion and actual dependence.
    rng = np.random.default_rng(655701)
    bp = 1 + 4000 * np.arange(2048)
    u = rng.poisson(1., (64, len(bp)+1))
    x = u[:, 1:] + u[:, :-1]
    independent = rng.permutation(len(x))[:32]
    x[independent] = rng.binomial(4, .5, (32, len(bp)))
    alt = rng.binomial(x, .5)
    fit = fit_read_dependence(bp, np.stack([x-alt, alt], axis=2).astype(np.int32),
                              np.ones(len(bp), bool))
    k = fit.upper_bp.searchsorted(4000)
    common = np.ones(len(x), bool)
    common[independent] = False
    assert abs(fit.raw[independent, k].mean() - fit.raw[common, k].mean()) < .04
    assert not fit.weights[independent, k].any()
    assert abs(fit.weights[common, k].mean() - .5) < .04


@pytest.mark.parametrize(("size", "section", "seed"), [(64, 32, 862402), (512, 128, 862401)])
def test_compressed_and_regionally_varying_independent_counts(size, section, seed):
    # Opposite marginal dispersions do not cancel. All innovations here
    # are independent given the regional rate. The previous fit marked
    # every library despite a near-zero pooled normalized contrast.
    rng = np.random.default_rng(seed)
    bp = 1 + 4000 * np.arange(2048)
    mu = rng.choice([.5, 3.5], (size, len(bp)//section)).repeat(section, axis=1)
    depth = rng.poisson(mu)
    compact = rng.permutation(size)[:size//2]
    depth[compact] = rng.binomial(4, .5, (len(compact), len(bp)))
    alt = rng.binomial(depth, .5)
    ad = np.stack([depth-alt, alt], axis=2).astype(np.int32)
    fit = fit_read_dependence(bp, ad, np.ones(len(bp), bool))
    k = fit.upper_bp.searchsorted(4000)
    regional = np.ones(size, bool)
    regional[compact] = False
    assert abs(fit.increment_scale[compact, k].mean() - .5) < .03
    assert fit.increment_scale[regional, k].mean() > .95
    assert np.all(fit.range_bp == 0)
    assert not fit.weights.any()
    close(fit.excess[:, k], fit.pooled[k])


def test_common_compressed_pairs_remain_visible_beside_unshared_regions():
    rng = np.random.default_rng(864411)
    bp = 1 + 4000 * np.arange(2048)
    depth = rng.poisson(rng.choice([.5, 3.5], (64, 16)).repeat(128, axis=1))
    shared = rng.permutation(len(depth))[:32]
    starts = rng.binomial(2, .5, (len(shared), len(bp)+1))
    depth[shared] = starts[:, :-1] + starts[:, 1:]
    ad = np.stack([depth, np.zeros_like(depth)], axis=2).astype(np.int32)
    fit = fit_read_dependence(bp, ad, np.ones(len(bp), bool))
    k = fit.upper_bp.searchsorted(4000)
    rest = np.ones(len(ad), bool)
    rest[shared] = False
    assert abs(fit.weights[shared, k].mean() - .5) < .05
    assert fit.weights[rest, k].mean() < .05
    # No later projection of an unnormalized contrast may change the
    # estimate. The public reliability reconstructs it on the same scale.
    row = 1. - (1. - fit.raw[:, k] - fit.offset) / fit.increment_scale[:, k]
    close(fit.excess[:, k], fit.pooled[k] + fit.reliability[:, k] * (row - fit.pooled[k]))


def test_mixed_short_long_tail_bin_no_variance_collapse_and_mate_pair_preserved():
    """Only lags with individual support can contribute to either working weight."""
    rng = np.random.default_rng(202604)
    # 1. Mixed 50/50 cohort: 24 independent short-read + 24 100 kb long-read samples (3 Mb, 2 kb pitch).
    bp = 1 + 2000 * np.arange(1500, dtype=np.int64)
    n_sr, n_lr = 24, 24
    starts = rng.poisson(2.5 / 50.0, (n_lr, len(bp) + 50)).cumsum(1)
    d_lr = starts[:, 50:] - starts[:, :-50]
    d_sr = rng.poisson(2.5, (n_sr, len(bp)))
    depth = np.vstack([d_sr, d_lr])
    alt = rng.binomial(depth, 0.5)
    ad = np.stack([depth - alt, alt], axis=2).astype(np.int32)
    fit = fit_read_dependence(bp, ad, np.ones(len(bp), bool))
    # 100% long-read detection; no mass tail-bin leakage onto short-read libraries.
    assert np.all(fit.reach_bp[n_sr:] >= 30_000)
    assert np.median(fit.reach_bp[n_sr:]) >= 50_000
    assert int(np.sum(fit.reach_bp[:n_sr] > 5_000)) <= 2
    assert int(np.sum(fit.reach_bp[:n_sr] >= 60_000)) == 0
    # The pooled estimate alone cannot justify applying a working weight.
    own = np.where(fit.exposure > 0, 1.0 - (1.0 - fit.raw - fit.offset[:, None]) / fit.increment_scale, 0.0)
    assert np.all(own[fit.weights > 0] > 0)

    # 2. Asymmetric 90% long-read + 10% short-read cohort: non-positive own tail bins cannot leak reach.
    n_lr90, n_sr10 = 45, 5
    starts90 = rng.poisson(2.0 / 50.0, (n_lr90, len(bp) + 50)).cumsum(1)
    d_lr90 = starts90[:, 50:] - starts90[:, :-50]
    d_sr10 = rng.poisson(2.0, (n_sr10, len(bp)))
    depth90 = np.vstack([d_lr90, d_sr10])
    alt90 = rng.binomial(depth90, 0.5)
    ad90 = np.stack([depth90 - alt90, alt90], axis=2).astype(np.int32)
    fit90 = fit_read_dependence(bp, ad90, np.ones(len(bp), bool))
    assert np.all(fit90.reach_bp[:n_lr90] >= 30_000)
    assert np.median(fit90.reach_bp[:n_lr90]) >= 50_000
    own90 = np.where(fit90.exposure > 0, 1.0 - (1.0 - fit90.raw - fit90.offset[:, None]) / fit90.increment_scale, 0.0)
    assert np.all(own90[fit90.weights > 0] > 0)

    # 3. Genuine 500 bp mate-pair libraries (true 50% overlap at 450 bp) retain 100% sensitivity alongside short reads.
    d_pe = rng.permutation(np.tile([175, 450, 2000], 400))
    st = 1 + np.arange(len(d_pe), dtype=np.int64) * 50_000
    bp_pe = np.column_stack([st, st + d_pe]).ravel()
    geom_pe = np.where(d_pe == 450, 0.75, 0.0)
    n_half = 12
    geom = np.vstack([np.zeros((n_half, len(d_pe))), np.tile(geom_pe, (n_half, 1))])
    sh = rng.poisson(geom)
    x_pe = rng.poisson(1.5 - geom) + sh
    y_pe = rng.poisson(1.5 - geom) + sh
    ad_pe = np.zeros((2 * n_half, len(bp_pe), 2), np.int32)
    ad_pe[:, ::2, 0], ad_pe[:, 1::2, 0] = x_pe, y_pe
    fit_pe = fit_read_dependence(bp_pe, ad_pe, np.ones(len(bp_pe), bool))
    lobe = int(fit_pe.upper_bp.searchsorted(450))
    assert np.all(fit_pe.weights[n_half:, lobe] > 0.25)
    assert fit_pe.weights[:n_half, lobe].mean() < 0.05

    # 4. Edge cases: count == 1 (N=1), count == 2 (N=2 mate pairs), and count == 0 (identical clones) stay NaN-free.
    fit_1 = fit_read_dependence(bp_pe, ad_pe[n_half : n_half + 1], np.ones(len(bp_pe), bool))
    fit_2 = fit_read_dependence(bp_pe, ad_pe[n_half : n_half + 2], np.ones(len(bp_pe), bool))
    fit_dup = fit_read_dependence(bp_pe, np.repeat(ad_pe[n_half : n_half + 1], 2, axis=0), np.ones(len(bp_pe), bool))
    assert not np.any(np.isnan(fit_1.standard_error))
    assert not np.any(np.isnan(fit_2.standard_error))
    assert not np.any(np.isnan(fit_dup.standard_error))
    assert fit_1.weights[0, lobe] > 0.25 and np.all(fit_2.weights[:, lobe] > 0.25)
    assert np.isinf(fit_dup.standard_error).all()
