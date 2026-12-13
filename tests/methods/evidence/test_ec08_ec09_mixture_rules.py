"""EC08 (r3, homozygote wrong-allele mixture: Poisson clean core vs negative-binomial artefact) and EC09 (r4,
heterozygote-balance two-beta-binomial mixture with labelling, gate and abstention)."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import special, stats
from scipy.optimize import brentq

from haplotype_reconstruction.science.evidence.quality.parameters import (
    SITE_CLEAN_RATE_BOUNDS,
    SampleQualityParameters,
    SiteQualityParameters,
)
from haplotype_reconstruction.science.evidence.quality.site_quality import (
    _GAMMALN,
    _balance_beta_kernel,
    _balance_gamma_ratio_remainder,
    _balance_mixture,
    _clean_rate,
    _negative_binomial_terms,
    _negative_binomial_values,
    filter_sites,
)
from tests.methods.evidence._builders import rule, simulate_counts


def _clean(planted):
    positions, _, plants, _ = planted
    return np.setdiff1d(np.arange(len(positions)), np.concatenate(list(plants.values())))


# ------------------------------------------------------------------------------------------------ r3


@pytest.mark.method_unit("ec08")
def test_r3_flags_planted_wrong_allele_sites(planted):
    _, _, plants, site = planted
    error = site.parameters.error
    assert error.applied and error.eps1 >= 3.0 * error.eps0  # the recorded separation gate
    r3 = rule(site.rule_bits, "r3")
    assert r3[plants["wrong"]].mean() > 0.9
    assert r3[_clean(planted)].mean() < 0.01
    # r3 is fitted on sites passing r1 and r2 only
    assert not (r3 & (rule(site.rule_bits, "r1") | rule(site.rule_bits, "r2"))).any()
    assert_allclose(error.eps0, 0.01, rtol=0.15)  # the simulated clean error rate


@pytest.mark.method_unit("ec08")
def test_r3_flags_nothing_without_an_artefact_class(rng):
    positions, counts, _ = simulate_counts(rng, 30, 1500, depth=20)
    site, _, _ = filter_sites(positions, counts, SiteQualityParameters(), SampleQualityParameters(enabled=False),
                              team=1)
    error = site.parameters.error
    assert (not error.applied) or rule(site.rule_bits, "r3").mean() < 0.005


@pytest.mark.method_unit("ec08")
def test_negative_binomial_values_are_the_log_pmf(rng):
    w = rng.integers(0, 40, size=50).astype(float)
    lam, kap = rng.uniform(0, 3, size=50), rng.uniform(1, 20, size=50)
    lw = special.gammaln(w + 1)
    rate, shape = 0.03, 2.5
    got = _negative_binomial_values(w, lam, kap, lw, rate, shape, float(special.gammaln(shape)), _GAMMALN)
    mu = lam + kap * rate
    # Tolerance above float ULP/FMA/SIMD drift, well below log-pmf decision scale.
    assert_allclose(got, stats.nbinom.logpmf(w, shape, shape / (shape + mu)), rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("ec08")
def test_negative_binomial_derivatives(rng):
    """Rows (value, d/dlog rate, d/dlog k, and second derivatives) summed over the fixed chunks."""
    n = 300
    w_counts = rng.integers(0, 30, size=n).astype(float)
    lam, kap = rng.uniform(0, 2, size=n), rng.uniform(1, 30, size=n)
    weights = rng.uniform(0, 1, size=n)
    weights[::7] = 0.0

    def total(log_rate, log_k):
        return _negative_binomial_terms(w_counts, lam, kap, weights, math.exp(log_rate), math.exp(log_k)).sum(axis=0)

    x, y = math.log(0.05), math.log(3.0)
    rows = total(x, y)
    mu = lam + kap * 0.05
    reference = np.sum(weights * (stats.nbinom.logpmf(w_counts, 3.0, 3.0 / (3.0 + mu)) + special.gammaln(w_counts + 1)))
    # Tolerance above float ULP/FMA/SIMD drift, well below objective scale.
    assert_allclose(rows[0], reference, rtol=1e-9, atol=1e-10)
    h = 1e-5
    gx = (total(x + h, y)[0] - total(x - h, y)[0]) / (2 * h)
    gy = (total(x, y + h)[0] - total(x, y - h)[0]) / (2 * h)
    assert_allclose(rows[1:3], [gx, gy], rtol=1e-6, atol=1e-6)
    hxx = (total(x + h, y)[1] - total(x - h, y)[1]) / (2 * h)
    hyy = (total(x, y + h)[2] - total(x, y - h)[2]) / (2 * h)
    hxy = (total(x, y + h)[1] - total(x, y - h)[1]) / (2 * h)
    assert_allclose(rows[3:6], [hxx, hyy, hxy], rtol=1e-5, atol=1e-5)


@pytest.mark.method_unit("ec08")
def test_clean_rate_closed_form_and_concave_root(rng):
    w_counts = rng.poisson(3.0, size=200).astype(float)
    kap, wc = rng.uniform(50, 300, size=200), rng.uniform(0, 1, size=200)
    zero = np.zeros(200)
    assert_allclose(_clean_rate(w_counts, zero, kap, wc, 0.1), (wc * w_counts).sum() / (wc * kap).sum(), rtol=1e-9)
    lam = rng.uniform(0.0, 2.0, size=200)

    def gradient(e):
        return float(np.sum(wc * (w_counts * kap / (lam + kap * e) - kap)))

    root = brentq(gradient, *SITE_CLEAN_RATE_BOUNDS, xtol=1e-16, rtol=1e-14)
    assert_allclose(_clean_rate(w_counts, lam, kap, wc, 0.2), root, rtol=1e-9)
    # a gradient negative at the lower bound returns the bound
    assert _clean_rate(np.zeros(200), lam + 1.0, kap, wc, 0.1) == SITE_CLEAN_RATE_BOUNDS[0]


# ------------------------------------------------------------------------------------------------ r4


@pytest.mark.method_unit("ec09")
def test_r4_flags_planted_balance_artefacts_and_labels_the_majority_clean(planted):
    _, _, plants, site = planted
    balance = site.parameters.balance
    assert balance.applied and balance.pi_clean >= 0.5
    assert_allclose(balance.h0, 0.5, atol=0.01)
    r4 = rule(site.rule_bits, "r4")
    clean = _clean(planted)
    # There are 25 times as many clean sites as planted skew sites. More flags in the
    # much smaller group is substantial enrichment without requiring a fixed recall.
    assert r4[plants["skew"]].sum() > r4[clean].sum()
    assert r4[clean].mean() < 0.01
    # r4 runs on sites passing r1 to r3
    assert not (r4 & (rule(site.rule_bits, "r1") | rule(site.rule_bits, "r2") | rule(site.rule_bits, "r3"))).any()
    # every recorded start is labelled with the majority component first
    assert all(start.parameters[0] >= 0.5 for start in balance.starts)


@pytest.mark.method_unit("ec09")
@pytest.mark.parametrize("t", [0.0, 1e-4, 0.01, 0.124, 0.126, 0.7])
@pytest.mark.parametrize("y", [0.0, 1.0, 7.0, 40.0])
def test_gamma_ratio_remainder(t, y):
    """J(t, y) = log Gamma(1/t + y) - log Gamma(1/t) + y log t with J(0, y) = 0 and dJ/dt(0, y) = y (y - 1) / 2."""
    value, derivative = _balance_gamma_ratio_remainder(t, y)
    if t == 0.0:
        assert value == 0.0 and derivative == 0.5 * y * (y - 1)
        return
    # sum of logs form: J = sum_{j<y} log(1 + j t), exact for integer y and free of cancellation
    j = np.arange(int(y))
    assert_allclose(value, np.sum(np.log1p(j * t)), rtol=1e-9, atol=1e-10)
    # Tolerance above float ULP/FMA/SIMD drift, well below derivative scale.
    assert_allclose(derivative, np.sum(j / (1 + j * t)), rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("ec09")
@pytest.mark.parametrize("m, t", [(0.5, 0.0), (0.45, 0.02), (0.3, 0.3), (0.62, 1e-6)])
def test_balance_component_is_a_beta_binomial_relative_to_binomial_half(m, t):
    for a, h in ((0, 1), (3, 10), (10, 10), (17, 40)):
        value, dm, dt = _balance_beta_kernel(float(a), float(h), m, t)
        # The binomial coefficients cancel. For integer counts the rising products avoid
        # subtracting two large log-beta values when t is small.
        log_numerator = np.log(m + t * np.arange(a)).sum() + np.log(1 - m + t * np.arange(h - a)).sum()
        log_denominator = np.log1p(t * np.arange(h)).sum()
        expected = log_numerator - log_denominator + h * np.log(2.0)
        assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
        step = 1e-6
        numeric_m = (_balance_beta_kernel(float(a), float(h), m + step, t)[0]
                     - _balance_beta_kernel(float(a), float(h), m - step, t)[0]) / (2 * step)
        assert_allclose(dm, numeric_m, rtol=1e-5, atol=1e-6)
        if t > 1e-3:
            numeric_t = (_balance_beta_kernel(float(a), float(h), m, t + step)[0]
                         - _balance_beta_kernel(float(a), float(h), m, t - step)[0]) / (2 * step)
            assert_allclose(dt, numeric_t, rtol=1e-5, atol=1e-6)


@pytest.mark.method_unit("ec09")
def test_r4_abstains_when_the_majority_mean_is_farther_from_one_half(rng):
    """A majority class at 0.3 and a minority class at 0.5, 100 reads per site: the labelling is unresolved."""
    h = np.full(1000, 100.0)
    a = np.r_[rng.binomial(100, 0.3, size=700), rng.binomial(100, 0.5, size=300)].astype(float)
    record, clean = _balance_mixture(a, h, 3.0)
    assert record["applied"] is False
    assert record["reason"].startswith("unresolved class labelling")
    assert record["pi_clean"] >= 0.5 and abs(record["h0"] - 0.3) < 0.02
    assert clean.shape == (1000,) and np.all((clean >= 0) & (clean <= 1))


@pytest.mark.method_unit("ec09")
def test_r4_gate_does_not_apply_without_a_separated_artefact(rng):
    h = rng.integers(10, 60, size=1500).astype(float)
    a = rng.binomial(h.astype(int), 0.5).astype(float)
    record, _ = _balance_mixture(a, h, 3.0)
    assert record["applied"] is False
    assert record["pi_clean"] >= 0.5
