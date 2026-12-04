"""PD04: weighted genome likelihood, using an order-independent sum and omitting zero-weight units."""

import math
from dataclasses import replace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import M0
from haplotype_reconstruction.science.pedigree import selection
from haplotype_reconstruction.science.pedigree.orientation import fit as fit_orientation

pytestmark = pytest.mark.method_unit("pd04")


@pytest.fixture(scope="module")
def setup():
    parameters = builders.fast_parameters()
    rng = np.random.default_rng(404)
    scores = builders.pedigree_scores(parameters=parameters)
    # spread the unit values so the sums are not trivially equal
    scores = builders.with_unit_values(
        scores,
        zero=scores.zero + rng.normal(scale=0.3, size=scores.zero.shape),
        one=scores.one + rng.normal(scale=0.3, size=scores.one.shape),
        two=scores.two + rng.normal(scale=0.3, size=scores.two.shape),
    )
    return parameters, builders.fit_inputs(scores, parameters)


def _genetic(inputs, parameters, weights):
    trace = {}
    selection.fit(np.asarray(weights, dtype=np.float64), inputs, parameters, trace)
    return trace["genetic"]


@pytest.mark.parametrize("kind", ["ones", "bootstrap"])
def test_aggregate_matches_weighted_fsum(setup, kind):
    parameters, inputs = setup
    h = inputs.alternatives.log_likelihoods.shape[0]
    weights = np.ones(h) if kind == "ones" else np.random.default_rng(7).multinomial(h, np.ones(h) / h).astype(float)
    likelihoods = inputs.alternatives.log_likelihoods.T
    expected = [math.fsum(w * value for w, value in zip(weights, column, strict=True)) for column in likelihoods]
    # Tolerance allows changes in floating-point evaluation far below a meaningful score difference.
    np.testing.assert_allclose(_genetic(inputs, parameters, weights), expected, rtol=1e-9, atol=1e-10)


def test_sum_is_independent_of_unit_order(setup):
    """Correct rounding makes the aggregate independent of array layout: permuting the units (with their weights)
    gives bitwise the same sums (exact by construction of a correctly rounded sum)."""
    parameters, inputs = setup
    alt = inputs.alternatives
    h = alt.log_likelihoods.shape[0]
    weights = np.random.default_rng(11).multinomial(h, np.ones(h) / h).astype(float)
    order = np.random.default_rng(12).permutation(h)
    permuted = replace(inputs, alternatives=replace(alt, log_likelihoods=np.ascontiguousarray(alt.log_likelihoods[order])))
    trace_a, trace_b = {}, {}
    selection.fit_scores(weights, inputs, fit_orientation(inputs.junctions, weights), parameters, trace_a)
    selection.fit_scores(weights[order], permuted,
                         fit_orientation(inputs.junctions, weights), parameters, trace_b)
    np.testing.assert_allclose(trace_a["genetic"], trace_b["genetic"], rtol=1e-9, atol=1e-10)


def test_low_contributions_are_retained(setup):
    """An exact sum keeps a small term between two cancelling large ones (a naive float sum loses it)."""
    parameters, inputs = setup
    alt = inputs.alternatives
    row = int(np.flatnonzero(alt.states == M0)[0])
    values = np.zeros_like(alt.log_likelihoods)
    values[:, :] = alt.log_likelihoods
    values[:, row] = 0.0
    values[:3, row] = (1e17, -1.0, -1e17)
    assert (1e17 + -1.0) + -1e17 == 0.0  # what a naive left-to-right sum would give
    patched = replace(inputs, alternatives=replace(alt, log_likelihoods=values))
    genetic = _genetic(patched, parameters, np.ones(values.shape[0]))
    assert genetic[row] == -1.0  # exact: the correctly rounded sum of integers


def test_zero_weights_omit_nonfinite_values(setup):
    """A positive-weight unit with zero likelihood gives -inf, and an omitted unit contributes nothing."""
    parameters, inputs = setup
    alt = inputs.alternatives
    row = int(np.flatnonzero(alt.states != M0)[0])
    values = np.array(alt.log_likelihoods, copy=True)
    values[0, row] = -np.inf
    patched = replace(inputs, alternatives=replace(alt, log_likelihoods=values))
    h = values.shape[0]
    weights = np.ones(h)
    # An impossible configuration must not produce invalid arithmetic anywhere in the fit or its trace.
    with np.errstate(invalid="raise"):
        genetic = _genetic(patched, parameters, weights)
    assert np.isneginf(genetic[row])
    weights[0] = 0.0
    genetic_zero = _genetic(patched, parameters, weights)
    assert np.isfinite(genetic_zero[row])
    expected = math.fsum(values[1:, row])
    # The score uses the remaining units, with slack well below a meaningful score difference.
    np.testing.assert_allclose(genetic_zero[row], expected, rtol=1e-9, atol=1e-10)
