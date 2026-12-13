"""EC16: the read-model emission family. Binomial homozygotes (error e), a beta-binomial heterozygote (mean
q = e + (1 - 2e) balance, inverse concentration c, binomial at c = 0), all from common prefix sums."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats
from scipy.special import expit, logsumexp

from haplotype_reconstruction.science.evidence.read_model.emission import (
    cell_probabilities,
    em_statistics,
    prefix,
    sample_objective,
)

pytestmark = pytest.mark.method_unit("ec16")

# Sums of at most a few hundred logs of order 1: 1e-9 relative is far above rounding and far below any likelihood
# difference that changes a fit.
RTOL = 1e-9


@pytest.mark.parametrize("mean, inverse", [(0.3, 0.0), (0.5, 0.05), (0.01, 1.5), (0.97, 0.2)])
def test_prefix_rows_are_the_documented_cumulative_sums(mean, inverse):
    depth = 40
    j = np.arange(depth, dtype=float)
    first, second, total = mean + j * inverse, 1.0 - mean + j * inverse, 1.0 + j * inverse
    rows = [np.log(first), np.log(second), np.log1p(j * inverse), 1 / first, 1 / second, j / first, j / second,
            j / total]
    expected = np.vstack([np.r_[0.0, np.cumsum(row)] for row in rows])
    assert_allclose(prefix(mean, inverse, depth), expected, rtol=RTOL, atol=1e-10)


def _reference_cell(alt, ref, error, het_mean, inverse):
    depth = alt + ref
    hom_ref = stats.binom.pmf(alt, depth, error)
    hom_alt = stats.binom.pmf(alt, depth, 1.0 - error)
    if inverse == 0.0:
        het = stats.binom.pmf(alt, depth, het_mean)
    else:
        het = stats.betabinom.pmf(alt, depth, het_mean / inverse, (1.0 - het_mean) / inverse)
    values = np.array([hom_ref, het, hom_alt])
    return values / values.sum()


@pytest.mark.parametrize("inverse", [0.0, 0.02, 0.4])
@pytest.mark.parametrize("error, het_mean", [(0.01, 0.5), (0.03, 0.42)])
def test_cell_probabilities_match_binomial_and_beta_binomial_laws(inverse, error, het_mean):
    deepest = 60
    hom = prefix(error, 0.0, deepest)
    het = prefix(het_mean, inverse, deepest)
    for depth in (1, 2, 7, 30, 60):
        for alt in sorted({0, 1, depth // 2, depth - 1, depth}):
            got = np.array(cell_probabilities(hom, het, alt, depth - alt, depth))
            assert_allclose(got, _reference_cell(alt, depth - alt, error, het_mean, inverse), rtol=1e-9, atol=1e-10)
            assert_allclose(got.sum(), 1.0, rtol=0, atol=1e-10)


def test_complementing_reads_swaps_the_homozygotes_and_reflects_the_heterozygote():
    """Exchanging REF and ALT reads with balance -> 1 - balance swaps genotypes 0 and 2."""
    error, inverse, deepest = 0.02, 0.1, 25
    q = error + (1 - 2 * error) * 0.4
    q_reflected = error + (1 - 2 * error) * 0.6
    hom = prefix(error, 0.0, deepest)
    het, het_reflected = prefix(q, inverse, deepest), prefix(q_reflected, inverse, deepest)
    for depth in (3, 11, 25):
        for alt in range(depth + 1):
            p = np.array(cell_probabilities(hom, het, alt, depth - alt, depth))
            r = np.array(cell_probabilities(hom, het_reflected, depth - alt, alt, depth))
            # Check both linear and log-space symmetry well above float ULP drift and well below meaningful GL scales
            # (log-space verifies strictly positive tail probabilities down to ~1e-43 without sub-1e-10 atol pins).
            assert_allclose(p, r[::-1], rtol=1e-9, atol=1e-10)
            assert_allclose(np.log(p), np.log(r[::-1]), rtol=1e-9, atol=1e-10)


def _reference_objective(local, het_inverse, counts, depth, alt, mean, variance):
    e, balance = expit(local[0]), expit(local[1])
    q = e + (1 - 2 * e) * balance
    log_mix = np.array([local[2], local[3], 0.0]) - logsumexp([local[2], local[3], 0.0])
    value = 0.0
    for count, d, a in zip(counts, depth, alt, strict=True):
        if count == 0:
            continue
        # omit the common binomial coefficient
        log_choose = math.lgamma(d + 1) - math.lgamma(a + 1) - math.lgamma(d - a + 1)
        l0 = stats.binom.logpmf(a, d, e) - log_choose
        l2 = stats.binom.logpmf(a, d, 1 - e) - log_choose
        if het_inverse == 0.0:
            l1 = stats.binom.logpmf(a, d, q) - log_choose
        else:
            l1 = stats.betabinom.logpmf(a, d, q / het_inverse, (1 - q) / het_inverse) - log_choose
        value += count * logsumexp(np.array([l0, l1, l2]) + log_mix)
    for j in range(2):
        if variance[j] > 0:
            value -= (local[j] - mean[j]) ** 2 / (2 * variance[j])
    return value


def _histogram(rng, cells=30, max_depth=20):
    depth = rng.integers(1, max_depth + 1, size=cells).astype(np.int64)
    alt = np.array([rng.integers(0, d + 1) for d in depth], dtype=np.int64)
    counts = rng.integers(0, 50, size=cells).astype(float)
    counts[rng.random(cells) < 0.2] = 0.0
    return counts, depth, alt


@pytest.mark.parametrize("het_inverse", [0.0, 0.05])
@pytest.mark.parametrize("with_prior", [False, True])
def test_sample_objective_value_and_gradient(rng, het_inverse, with_prior):
    counts, depth, alt = _histogram(rng)
    local = np.array([-4.0, 0.3, 0.2, -0.5])
    mean = np.array([-3.5, 0.0]) if with_prior else np.zeros(2)
    variance = np.array([0.5, 0.2]) if with_prior else np.zeros(2)
    value, gradient = sample_objective(local, het_inverse, counts, depth, alt, mean, variance)
    expected = _reference_objective(local, het_inverse, counts, depth, alt, mean, variance)
    # Tolerance above float ULP/FMA/SIMD drift, well below objective scale.
    assert_allclose(value, expected, rtol=RTOL, atol=1e-10)
    # gradient against central differences (step 1e-6 in each coordinate; log kappa = -log(c))
    step = 1e-6
    for j in range(4):
        up, down = local.copy(), local.copy()
        up[j] += step
        down[j] -= step
        numeric = (_reference_objective(up, het_inverse, counts, depth, alt, mean, variance)
                   - _reference_objective(down, het_inverse, counts, depth, alt, mean, variance)) / (2 * step)
        assert_allclose(gradient[j], numeric, rtol=1e-5, atol=1e-5)
    if het_inverse > 0:
        log_kappa = -math.log(het_inverse)
        numeric = (_reference_objective(local, math.exp(-(log_kappa + step)), counts, depth, alt, mean, variance)
                   - _reference_objective(local, math.exp(-(log_kappa - step)), counts, depth, alt, mean, variance)
                   ) / (2 * step)
        assert_allclose(gradient[4], numeric, rtol=1e-5, atol=1e-5)
    else:
        assert gradient[4] == 0.0  # no concentration at the binomial limit (a zero product)


def test_em_statistics_are_the_shared_binomial_e_step(rng):
    n_samples = 4
    counts, depth, alt = _histogram(rng, cells=25)
    hist = np.ascontiguousarray(np.vstack([np.roll(counts, s) for s in range(n_samples)]))
    mixture = np.ascontiguousarray(rng.dirichlet(np.ones(3), size=n_samples))
    error, heterozygote = 0.015, 0.47
    values, mass, moments = em_statistics(hist, depth, alt, error, heterozygote, mixture)
    probability = np.array([error, heterozygote, 1 - error])
    for s in range(n_samples):
        log_joint = (alt[:, None] * np.log(probability) + (depth - alt)[:, None] * np.log1p(-probability)
                     + np.log(mixture[s]))
        z = logsumexp(log_joint, axis=1)
        posterior = hist[s][:, None] * np.exp(log_joint - z[:, None])
        assert_allclose(values[s], np.sum(hist[s] * z), rtol=RTOL)
        assert_allclose(mass[s], posterior.sum(axis=0), rtol=RTOL)
        expected = [
            np.sum(posterior[:, 0] * alt + posterior[:, 2] * (depth - alt)),
            np.sum((posterior[:, 0] + posterior[:, 2]) * depth),
            np.sum(posterior[:, 1] * alt),
            np.sum(posterior[:, 1] * depth),
        ]
        assert_allclose(moments[s], expected, rtol=RTOL)
    # genotype mass is conserved: it sums to the histogram's total count per sample
    assert_allclose(mass.sum(axis=1), hist.sum(axis=1), rtol=1e-9)
