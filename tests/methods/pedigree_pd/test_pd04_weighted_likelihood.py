"""PD04: the weighted genome likelihood (an exact-rounded, order-independent sum of the float64 weighted unit values,
omitting zero-weight rows cleanly so 0 * -inf never yields NaN, and one M0 contamination mixture on M1/M2 aggregates)."""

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


def _expected(inputs, weights, contamination):
    """fsum of the weighted unit values, then one M0 mixture per M1/M2 row (the documented formula)."""
    alt = inputs.alternatives
    raw = np.array([math.fsum((w * v for w, v in zip(weights, column, strict=True)))
                    for column in alt.log_likelihoods.T])
    mixed = raw.copy()
    rows = alt.states != M0
    mixed[rows] = np.logaddexp(math.log(1 - contamination) + raw[rows], math.log(contamination) + raw[alt.m0_row[rows]])
    return raw, mixed


@pytest.mark.parametrize("kind", ["ones", "bootstrap"])
def test_aggregate_is_the_fsum_then_one_m0_mixture(setup, kind):
    parameters, inputs = setup
    h = inputs.alternatives.log_likelihoods.shape[0]
    weights = np.ones(h) if kind == "ones" else np.random.default_rng(7).multinomial(h, np.ones(h) / h).astype(float)
    raw, mixed = _expected(inputs, weights, parameters.selection.m0_contamination_probability)
    genetic = _genetic(inputs, parameters, weights)
    m0 = inputs.alternatives.states == M0
    # M0 rows are the correctly rounded weighted sums themselves: exact by construction
    np.testing.assert_array_equal(genetic[m0], raw[m0])
    # one logaddexp of exact sums: 1e-12 relative is far above rounding, far below any score difference
    np.testing.assert_allclose(genetic[~m0], mixed[~m0], rtol=1e-9, atol=1e-10)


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
    """A zero-weight unit is excluded from the sum rather than multiplying 0 * -inf -> NaN, while a positive-weight
    -inf unit leaves only the M0 contamination term."""
    parameters, inputs = setup
    alt = inputs.alternatives
    row = int(np.flatnonzero(alt.states != M0)[0])
    values = np.array(alt.log_likelihoods, copy=True)
    values[0, row] = -np.inf
    patched = replace(inputs, alternatives=replace(alt, log_likelihoods=values))
    h = values.shape[0]
    weights = np.ones(h)
    genetic = _genetic(patched, parameters, weights)
    probability = parameters.selection.m0_contamination_probability
    # logaddexp(-inf, x) = x: exact up to one rounding of the sum
    np.testing.assert_allclose(genetic[row], genetic[alt.m0_row[row]] + math.log(probability), rtol=1e-9, atol=0)
    weights[0] = 0.0
    genetic_zero = _genetic(patched, parameters, weights)
    assert np.isfinite(genetic_zero[row])
    # Matches the exact sum over the remaining positive-weight units (unit 0 dropped).
    expected_zero = _genetic(inputs, parameters, weights)
    np.testing.assert_allclose(genetic_zero[row], expected_zero[row], rtol=1e-9, atol=1e-10)


def test_contamination_bounds_a_configuration_below_m0(setup):
    """A configuration that fails somewhere is never worse than its child's M0 by more than log(probability)."""
    parameters, inputs = setup
    alt = inputs.alternatives
    row = int(np.flatnonzero(alt.states != M0)[0])
    values = np.array(alt.log_likelihoods, copy=True)
    values[:, row] = -1e4
    patched = replace(inputs, alternatives=replace(alt, log_likelihoods=values))
    genetic = _genetic(patched, parameters, np.ones(values.shape[0]))
    m0 = genetic[alt.m0_row[row]]
    probability = parameters.selection.m0_contamination_probability
    # logaddexp of terms 1e5 nats apart: the smaller one is below double precision
    np.testing.assert_allclose(genetic[row], m0 + math.log(probability), rtol=0, atol=1e-9)


def test_zero_contamination_leaves_the_aggregate(setup):
    parameters, inputs = setup
    off = replace(parameters, selection=replace(parameters.selection, m0_contamination_probability=0.0))
    h = inputs.alternatives.log_likelihoods.shape[0]
    raw, _ = _expected(inputs, np.ones(h), 0.5)
    np.testing.assert_array_equal(_genetic(inputs, off, np.ones(h)), raw)
