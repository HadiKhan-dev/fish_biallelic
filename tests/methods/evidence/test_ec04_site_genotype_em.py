"""EC04: per-site genotype classification EM (free genotype frequencies, fixed read model, named floors and stopping
rule), last-E-step moments returned beside the final-updated frequencies, the explicit empty-evidence result, and the
clean-site leakage expectation E[W] = lam + kap e, exact to first order in the error rate e."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats

from haplotype_reconstruction.science.evidence.quality.parameters import (
    SITE_EM_FREQUENCY_FLOOR,
    SITE_EM_LOG_GAIN_TOLERANCE,
    SITE_SITE_EM_ITERATIONS,
)
from haplotype_reconstruction.science.evidence.quality.site_quality import (
    _depth_binomial,
    _genotype_expectations_counts,
    _leakage_terms_into,
    _site_genotype_fit_into,
)

pytestmark = pytest.mark.method_unit("ec04")


def _site_genotype_fit(a, n, eps, h, iters, f, ll):
    return _site_genotype_fit_into(a, n, eps, h, iters, f, ll, np.empty(len(n), np.float64))


def _leakage_terms(n, f, eps, h, binomial):
    dmax = int(np.max(n)) if len(n) else 0
    return _leakage_terms_into(n, f, eps, h, binomial, np.full(dmax + 1, -1.0), np.zeros(dmax + 1))

EPS, H = 0.01, 0.5


def _reference_fit(a, n, eps, h, iters):
    """The documented EM in plain NumPy: binomial read model p = (eps, h, 1 - eps), frequencies from 1/3, floor and
    renormalise after each M-step, stop after the fourth iteration once the log-likelihood gain is below tolerance."""
    p = np.array([eps, h, 1 - eps])
    log_like = a[:, None] * np.log(p) + (n - a)[:, None] * np.log1p(-p)
    covered = n > 0
    f = np.full(3, 1 / 3)
    old = -1e300
    moments = None
    for it in range(iters):
        joint = f * np.exp(log_like[covered] - log_like[covered].max(axis=1, keepdims=True))
        total = joint.sum(axis=1)
        value = float(np.sum(log_like[covered].max(axis=1) + np.log(total)))
        post = joint / total[:, None]
        aa, nn = a[covered], n[covered]
        moments = (
            float(np.sum(post[:, 0] * aa + post[:, 2] * (nn - aa))),
            float(np.sum((post[:, 0] + post[:, 2]) * nn)),
            float(np.sum(post[:, 1] * aa)),
            float(np.sum(post[:, 1] * nn)),
        )
        c = post.sum(axis=0)
        f = np.maximum(c / c.sum(), SITE_EM_FREQUENCY_FLOOR)
        f = f / f.sum()
        if it > 3 and value - old < SITE_EM_LOG_GAIN_TOLERANCE:
            break
        old = value
    return moments, f


def _site(rng, samples=25):
    genotypes = rng.choice(3, size=samples, p=rng.dirichlet(np.ones(3)))
    n = rng.poisson(rng.uniform(1, 15), size=samples).astype(float)
    a = rng.binomial(n.astype(int), np.choose(genotypes, (EPS, H, 1 - EPS))).astype(float)
    return a, n


@pytest.mark.parametrize("case", range(6))
def test_em_matches_reference(rng, case):
    a, n = _site(rng)
    f = np.zeros(3)
    ll = np.zeros((len(n), 3))
    moments = _site_genotype_fit(a, n, EPS, H, SITE_SITE_EM_ITERATIONS, f, ll)
    expected_moments, expected_f = _reference_fit(a, n, EPS, H, SITE_SITE_EM_ITERATIONS)
    # 60 iterations of sums over 25 cells: 1e-9 relative is far above reordering error, far below any fitted change
    assert_allclose(moments, expected_moments, rtol=1e-9, atol=1e-10)
    assert_allclose(f, expected_f, rtol=1e-9, atol=1e-10)
    assert f.min() >= SITE_EM_FREQUENCY_FLOOR / (1 + 3 * SITE_EM_FREQUENCY_FLOOR)
    assert_allclose(f.sum(), 1.0, rtol=0, atol=1e-10)


def test_moments_are_from_the_last_e_step_not_the_final_frequencies():
    """With one iteration the moments use f = 1/3 while the frequencies are the updated ones."""
    a = np.array([0.0, 0.0, 5.0, 10.0])
    n = np.array([10.0, 10.0, 10.0, 10.0])
    f = np.zeros(3)
    moments = _site_genotype_fit(a, n, EPS, H, 1, f, np.zeros((4, 3)))
    expected_moments, expected_f = _reference_fit(a, n, EPS, H, 1)
    assert_allclose(moments, expected_moments, rtol=1e-9)
    assert_allclose(f, expected_f, rtol=1e-9)
    assert not np.allclose(f, 1 / 3)


def test_uncovered_samples_do_not_enter_and_an_empty_site_has_the_explicit_result():
    counts = np.zeros((4, 3, 2), np.int32)
    counts[:, 0] = [[10, 0], [5, 5], [0, 10], [0, 0]]
    counts[:, 2] = [[3, 0], [0, 0], [0, 0], [0, 0]]
    counts.flags.writeable = False
    frequencies, wrong, homn, heta, hetn, covered, leak, slope = _genotype_expectations_counts(
        counts, np.arange(4), EPS, H, SITE_SITE_EM_ITERATIONS
    )
    assert list(covered) == [3, 0, 1]
    # site 1 has no covered sample: frequencies (1, 0, 0), zero moments and zero leakage (exact by construction)
    assert list(frequencies[1]) == [1.0, 0.0, 0.0]
    assert wrong[1] == homn[1] == heta[1] == hetn[1] == leak[1] == slope[1] == 0.0
    # site 0 equals the fit over its three covered samples
    expected, f = _reference_fit(np.array([0.0, 5.0, 10.0]), np.array([10.0, 10.0, 10.0]), EPS, H,
                                 SITE_SITE_EM_ITERATIONS)
    assert_allclose([wrong[0], homn[0], heta[0], hetn[0]], expected, rtol=1e-9, atol=1e-10)
    assert_allclose(frequencies[0], f, rtol=1e-9, atol=1e-10)


def _w(a, d, f, eps=EPS, h=H):
    """Classification weight of a cell's reads as homozygote wrong reads: p0 a + p2 (d - a)."""
    log = np.array([a * math.log(eps) + (d - a) * math.log1p(-eps),
                    a * math.log(h) + (d - a) * math.log1p(-h),
                    a * math.log1p(-eps) + (d - a) * math.log(eps)]) + np.log(f)
    post = np.exp(log - log.max())
    post /= post.sum()
    return post[0] * a + post[2] * (d - a)


def _reference_leakage(depths, f):
    lam = kap = 0.0
    for d in depths.astype(int):
        if d == 0:
            continue
        het = sum(stats.binom.pmf(a, d, H) * _w(a, d, f) for a in range(d + 1))
        lam += f[1] * het + f[0] * _w(0, d, f) + f[2] * _w(d, d, f)
        kap += d * (f[0] * (_w(1, d, f) - _w(0, d, f)) + f[2] * (_w(d - 1, d, f) - _w(d, d, f)))
    return lam, kap


def _expected_w(depths, f, error):
    """E[W] at a clean site with error rate ``error``: genotypes ~ f, reads ~ Bin(d, (error, H, 1 - error))."""
    total = 0.0
    for d in depths.astype(int):
        for g, p in enumerate((error, H, 1 - error)):
            total += f[g] * sum(stats.binom.pmf(a, d, p) * _w(a, d, f) for a in range(d + 1))
    return total


def test_leakage_terms_match_the_documented_sums_including_deep_cells():
    depths = np.array([1.0, 2.0, 0.0, 5.0, 17.0, 140.0])  # 140 is beyond the cached binomial table (direct)
    f = np.array([0.55, 0.3, 0.15])
    lam, kap = _leakage_terms(depths, f, EPS, H, _depth_binomial(H))
    expected = _reference_leakage(depths, f)
    assert_allclose((lam, kap), expected, rtol=1e-9)


def test_leakage_is_the_first_order_expansion_of_the_clean_expectation():
    depths = np.array([1.0, 3.0, 8.0, 12.0, 30.0])
    f = np.array([0.6, 0.25, 0.15])
    lam, kap = _leakage_terms(depths, f, EPS, H, _depth_binomial(H))
    # Tolerance above float ULP/FMA/SIMD drift, well below first-order residual scale.
    assert_allclose(_expected_w(depths, f, 0.0), lam, rtol=1e-9, atol=1e-10)
    residual = [_expected_w(depths, f, e) - (lam + kap * e) for e in (1e-3, 1e-4)]
    # second-order remainder: a tenfold smaller rate gives an about hundredfold smaller residual
    assert abs(residual[1]) < abs(residual[0]) / 50
    assert abs(residual[0]) < 0.1 * abs(kap) * 1e-3  # small against the first-order term at e = 1e-3
