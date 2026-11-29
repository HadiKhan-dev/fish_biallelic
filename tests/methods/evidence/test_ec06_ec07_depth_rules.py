"""EC06 (r1, total depth) and EC07 (r2, per-sample depth heterogeneity).

r1 rejects depths strictly outside the contig's fitted clean total-depth window (equality retained); r2 sums depths over
r1-passing sites to obtain sample means, fits the clean core of positive log heterogeneity and rejects only its upper
tail; with no positive reference heterogeneity r2 retains every site and records why."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.evidence.quality.parameters import (
    SampleQualityParameters,
    SiteQualityParameters,
)
from haplotype_reconstruction.science.evidence.quality.site_quality import filter_sites
from tests.methods.evidence._builders import rule


def _r1_window(site):
    depth = site.parameters.depth
    return depth.low, depth.high


@pytest.mark.method_unit("ec06")
def test_r1_is_strictly_outside_the_recorded_window(planted):
    positions, counts, plants, site = planted
    total = counts.sum(axis=(0, 2))
    low, high = _r1_window(site)
    r1 = rule(site.rule_bits, "r1")
    np.testing.assert_array_equal(r1, (total < low) | (total > high))
    # Integer depths and half-integer window edges (integer bins aligned at k + 1/2): no depth sits on a boundary,
    # so equality retention holds; the depths nearest the edges inside the window are retained.
    assert (low * 2) % 2 == 1 and (high * 2) % 2 == 1
    nearest = [total[(total > low) & (total < high)].min(), total[(total > low) & (total < high)].max()]
    assert not r1[np.isin(total, nearest)].any()


@pytest.mark.method_unit("ec06")
def test_r1_flags_planted_depth_outliers_and_few_clean_sites(planted):
    positions, counts, plants, site = planted
    r1 = rule(site.rule_bits, "r1")
    assert r1[plants["deep"]].all() and r1[plants["shallow"]].all()
    clean = np.setdiff1d(np.arange(len(positions)), np.concatenate(list(plants.values())))
    assert r1[clean].mean() < 0.01
    # the mode sits at the cohort's clean total depth (30 libraries x 30 reads)
    assert abs(site.parameters.depth.mode - 900) < 45


@pytest.mark.method_unit("ec06")
@pytest.mark.parametrize("depth", [20, 40])
def test_r1_clean_depth_mode_follows_the_contig_mean(rng, depth):
    """Poisson counts populate adjacent histogram bins at either cohort depth."""
    from tests.methods.evidence._builders import simulate_counts

    positions, counts, _ = simulate_counts(rng, 24, 3000, depth=depth)
    off = SampleQualityParameters(enabled=False)
    fit, _, _ = filter_sites(positions, counts, SiteQualityParameters(), off, team=1)
    # Allow sampling variation and histogram smoothing around the clean Poisson modes.
    assert_allclose(fit.parameters.depth.mode, 24 * depth, rtol=0.08, atol=0)
    low, high = _r1_window(fit)
    assert low <= fit.parameters.depth.mode <= high


def _heterogeneity(counts, r1):
    """The documented r2 statistic: sample mean depths from r1-passing sites (sums before dividing), expected depth
    D_s m_i / sum(m), X = sum_i (n - E)^2 / max(E, 1e-9) / (S - 1)."""
    depth = counts.sum(axis=2).astype(float)
    mean = depth[:, ~r1].sum(axis=1) / (~r1).sum()
    expected = np.outer(mean, depth.sum(axis=0) / mean.sum())
    return ((depth - expected) ** 2 / np.maximum(expected, 1e-9)).sum(axis=0) / (counts.shape[0] - 1)


@pytest.mark.method_unit("ec07")
def test_r2_rejects_the_upper_tail_of_the_heterogeneity_core(rng):
    from tests.methods.evidence._builders import simulate_counts

    n, length = 30, 3000
    positions, counts, _ = simulate_counts(rng, n, length, depth=30)
    uneven = np.sort(rng.choice(length, 120, replace=False))
    shifted = counts[:, uneven] // 5
    counts[:, uneven] -= shifted
    counts[rng.integers(n, size=len(uneven)), uneven] += shifted.sum(axis=0)
    # Preserve each site's total depth so r1 cannot confound the planted dispersion.
    site, _, _ = filter_sites(
        positions, counts, SiteQualityParameters(), SampleQualityParameters(enabled=False), team=1,
    )
    r1, r2 = rule(site.rule_bits, "r1"), rule(site.rule_bits, "r2")
    x = _heterogeneity(counts, r1)
    high = site.parameters.heterogeneity.high
    assert 0 < high < np.inf
    margin = np.abs(x - high) / high
    assert margin.min() > 1e-9  # no site within rounding of the threshold
    np.testing.assert_array_equal(r2, x > high)
    assert r2[uneven].mean() > 0.9
    clean = np.setdiff1d(np.arange(len(positions)), uneven)
    assert r2[clean].mean() < 0.01
    # only the upper tail: the least heterogeneous sites are never rejected
    assert not r2[x < np.median(x)].any()


@pytest.mark.method_unit("ec07")
def test_r2_without_positive_reference_heterogeneity_retains_every_site(rng):
    """Identical depths in every library: every reference site has X = 0."""
    n, length = 12, 1200
    # Constant power-of-two depth gives exactly zero dispersion through the float64 projection.
    per_site = np.full(length, 8, dtype=np.int32)
    alt = rng.binomial(np.broadcast_to(per_site, (n, length)), 0.4)
    counts = np.ascontiguousarray(np.stack((per_site - alt, alt), axis=2), dtype=np.int32)
    positions = np.arange(1, length + 1, dtype=np.int64) * 500
    site, _, _ = filter_sites(positions, counts, SiteQualityParameters(), SampleQualityParameters(enabled=False),
                              team=1)
    assert not rule(site.rule_bits, "r2").any()
    assert site.parameters.heterogeneity.applied is False
    assert site.parameters.heterogeneity.reason == "no reference site with depth heterogeneity"
