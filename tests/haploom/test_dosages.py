"""Independent constrained likelihood checks for cohort dosage probabilities."""

from itertools import permutations

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import softmax

from haploom.dosages import cohort


def _expected(log_gl, observed, weights):
    # Different parameterization and optimizer. The prior keeps all
    # logits finite even for a single allele or complete separation.
    likelihoods = softmax(log_gl[observed], axis=-1)
    exposure = weights[observed]
    total = exposure.sum() + 1.5

    def objective(ab):
        q = softmax([*ab, 0.])
        predicted = likelihoods @ q
        value = -exposure @ np.log(predicted) - .5 * np.log(q).sum()
        gradient = total * q - .5 - q * ((exposure / predicted) @ likelihoods)
        return value, gradient[:2]

    result = minimize(objective, np.zeros(2), method="BFGS", jac=True, options={"gtol": 1e-10})
    assert np.linalg.norm(result.jac) < 1e-6
    return softmax([*result.x, 0.])


def test_fractions_missing_flat_and_leave_out():
    rng = np.random.default_rng(8532)
    values = rng.normal(size=(12, 8, 3)) * 7
    values[::3] = values[0]
    values[1, :] = 0
    seen = rng.random((12, 8)) > .25
    seen[:, 0] = False
    seen[:, 1] = np.arange(12) == 3
    w = np.tile(np.array([1., .25, 0.]), 4)
    full, omitted = cohort(values, seen, w, leave_one_out=True)
    for j in range(8):
        for i in range(-1, 12):
            use = seen[:, j] & (np.arange(12) != i)
            expected = _expected(values[:, j], use, w)
            actual = full[j] if i < 0 else omitted[i, j]
            # Optimizer noise is far below a meaningful change in frequency.
            np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-8)
    perm = rng.permutation(len(w))
    ordered = values[perm]
    ordered[:, 1::2] = ordered[:, 1::2, ::-1]
    common, deleted = cohort(ordered, seen[perm], w[perm], leave_one_out=True)
    common[1::2] = common[1::2, ::-1]
    deleted[:, 1::2] = deleted[:, 1::2, ::-1]
    # Allow solver error well below a meaningful frequency change.
    np.testing.assert_allclose(common, full, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(deleted, omitted[perm], rtol=1e-8, atol=1e-9)


def test_certain_dosages_and_a_rare_ambiguous_sample():
    # After omitting the last sample, the fit has an analytic answer
    # at each orientation, including the rarest genotype.
    calls = np.full((101, 3), -np.inf)
    calls[:50, 1] = calls[50:100, 2] = 0.
    calls[100] = np.log([.98, .01, .01])
    order = list(permutations(range(3)))
    values = np.stack([calls[:, p] for p in order], axis=1)
    seen = np.ones(values.shape[:2], bool)
    full, deleted = cohort(values, seen, leave_one_out=True)
    exact = np.array([.5, 50.5, 50.5])[np.asarray(order)] / 101.5
    # More stringent than the resolution of any counted sample.
    np.testing.assert_allclose(deleted[-1], exact, rtol=1e-8, atol=1e-9)
    assert np.all(full > 0) and np.all(deleted > 0)
    single, absent = cohort(values[:-1], seen[:-1])
    assert absent is None
    np.testing.assert_allclose(single, exact, rtol=1e-8, atol=1e-9)


def test_deleted_frequencies_match_direct_refits_with_rare_high_leverage_rows():
    rng = np.random.default_rng(11713)
    n = 640
    p = rng.uniform(.005, .04, (n, 1))
    probabilities = np.stack([p, np.full_like(p, .5), 1-p], axis=-1)
    depths = rng.poisson([1, 5, 100], size=(n, 3))
    depths[:2] = 100
    alt = rng.binomial(depths, p)
    alt[0] = depths[0]
    alt[1] = depths[1]//2
    log_gl = alt[..., None]*np.log(probabilities) + (depths-alt)[..., None]*np.log1p(-probabilities)
    weights = rng.uniform(.01, 1., n)
    seen = depths > 0
    _, omitted = cohort(log_gl, seen, weights, leave_one_out=True)
    for i in (0, 1, 2, 46, n-1):
        mask = seen.copy()
        mask[i] = False
        direct, _ = cohort(log_gl, mask, weights)
        # Same penalized fit with the removed library physically masked.
        # Allow solver and reduction error far below one sample.
        np.testing.assert_allclose(omitted[i], direct, rtol=1.e-8, atol=1.e-9)


def test_bad_support_and_weights_are_reported():
    data = np.zeros((1, 1, 3))
    seen = np.ones((1, 1), bool)
    for weights in ([-.1], [np.nan], [1.1], [.9, .9]):
        with pytest.raises(ValueError, match="weight"):
            cohort(data, seen, weights)
    with pytest.raises(ValueError, match="support"):
        cohort(data - np.inf, seen)
