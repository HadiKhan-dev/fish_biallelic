"""PR05: label-level copying process (map distance, ancestry-change rate, stationary label law, boundaries)."""

import math

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import fidelity
from haplotype_reconstruction.science.painting.parameters import MINIMUM_SWITCH_PROBABILITY
from haplotype_reconstruction.science.painting.run import decoding_model
from haplotype_reconstruction.science.painting.states import build_bins, build_states
from haplotype_reconstruction.science.painting.transitions import (
    copying_transitions,
    edge_morgans,
    switch_probabilities,
)
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr05")


@pytest.mark.parametrize("n_states", [2, 4, 31])
def test_switch_probability_closed_form(n_states):
    morgans = np.array([1e-9, 1e-4, 0.01, 0.1, 1.0, 10.0])
    rate = 3.0
    reach = (n_states - 1) / n_states
    expected = -reach * np.expm1(-rate * morgans / reach)  # 1 - exp(-x) without cancellation at tiny x
    # 1e-12 relative: rounding of one exp and a product, far below any meaningful probability change.
    np.testing.assert_allclose(switch_probabilities(morgans, rate, n_states), expected, rtol=1e-9)


def test_short_and_long_interval_limits():
    n_states = 5
    reach = (n_states - 1) / n_states
    short = switch_probabilities(np.array([1e-7]), 2.0, n_states)
    # theta = rho d for short edges (first-order term; relative error ~ rho d S / (2 (S - 1)) = 1e-7 here).
    np.testing.assert_allclose(short, [2.0e-7], rtol=1e-6)
    long = switch_probabilities(np.array([50.0, 1e4]), 2.0, n_states)
    # Long gaps tend to the uniform law and never exceed (S - 1) / S.
    np.testing.assert_allclose(long, [reach, reach], rtol=1e-9)
    assert np.all(long <= reach)


def test_zero_length_interval_keeps_minimum_switch_probability():
    theta = switch_probabilities(np.array([0.0, 0.0]), 7.0, 4)
    # Exact: the declared floor itself.
    np.testing.assert_array_equal(theta, [MINIMUM_SWITCH_PROBABILITY] * 2)
    table = copying_transitions(np.array([0.0]), 4, 7.0)
    assert np.all(np.isfinite([table.log_same, table.log_one, table.log_two]))
    # A single-label alphabet cannot change label: the floor stands in.
    np.testing.assert_array_equal(switch_probabilities(np.array([0.3]), 2.0, 1), [MINIMUM_SWITCH_PROBABILITY])


@pytest.mark.parametrize("n_states", [2, 3, 9, 31])
def test_pair_table_is_normalised_product_of_two_tracks(n_states, rng):
    morgans = rng.uniform(0.0, 0.5, size=20)
    morgans[3] = 0.0
    table = copying_transitions(morgans, n_states, 4.0)
    same, one, two = table.probabilities()
    total = same + 2 * (n_states - 1) * one + (n_states - 1) ** 2 * two
    # Sum of three positive terms: 1e-13 is far above rounding, far below any meaningful probability.
    np.testing.assert_allclose(total, 1.0, rtol=0, atol=1e-10)
    theta = switch_probabilities(morgans, 4.0, n_states)
    np.testing.assert_allclose(same, (1 - theta) ** 2, rtol=1e-9)
    np.testing.assert_allclose(one, theta * (1 - theta) / (n_states - 1), rtol=1e-9)
    np.testing.assert_allclose(two, theta**2 / (n_states - 1) ** 2, rtol=1e-9)
    # The switch unit is the median cost of one change against staying.
    np.testing.assert_allclose(table.switch_unit(), np.median(table.log_same - table.log_one), rtol=1e-9)


def test_edge_distances_use_bin_centres_on_the_map():
    genetic_map = B.genetic_map(rate_cm_per_mb=4.0)
    centres = np.array([1_000.0, 251_000.0, 1_251_000.0])
    # Constant rate 4 cM/Mb = 4e-8 Morgans per bp.
    np.testing.assert_allclose(edge_morgans(centres, genetic_map), [0.01, 0.04], rtol=1e-9)


def test_fitting_and_decoding_use_the_same_expression(rng):
    inference = rng.integers(0, 2, size=(4, 60)).astype(np.int8)
    states = build_states(np.arange(60) * 5000 + 1, inference, np.ones(60, dtype=bool))
    bins = build_bins(states.positions, 10, 20)
    genetic_map = B.genetic_map()
    morgans = edge_morgans(bins.centers, genetic_map)
    model = fidelity.model_for(morgans, states.n_states, 2.5, 0.01, 0.3, 0.1)
    _, transitions, _, _, _ = decoding_model(states, bins, np.arange(60), genetic_map, model)
    # The estimator's model and the decoder's published table carry one theta per edge (exact: same arithmetic).
    np.testing.assert_array_equal(model.theta, switch_probabilities(morgans, 2.5, states.n_states))
    np.testing.assert_allclose(np.exp(transitions.log_same), (1 - model.theta) ** 2, rtol=1e-9)
    assert transitions.switch_rate == model.rate and transitions.n_states == states.n_states
    assert (transitions.error_entry, transitions.error_exit, transitions.site_correlation) == (0.01, 0.3, 0.1)


def test_rate_objective_is_the_documented_expected_log_likelihood():
    morgans = np.array([0.0, 0.02, 0.05, 0.1])
    changes = np.array([0.3, 0.5, 1.5, 2.5])
    tracks, n_labels, rate = 10.0, 4, 6.0
    expected = 0.0
    for n, d in zip(changes[1:], morgans[1:]):  # zero-length edges carry no information about rho
        theta = (n_labels - 1) / n_labels * (1 - math.exp(-rate * d * n_labels / (n_labels - 1)))
        expected += n * math.log(theta) + (tracks - n) * math.log1p(-theta)
    np.testing.assert_allclose(fidelity.rate_objective(rate, changes, tracks, morgans, n_labels), expected,
                               rtol=1e-9)
