"""PR05: label-level copying process (map distance, reset rate, destination law with BACKGROUND at the unexplained
copy's mass, stationary label law, boundaries)."""

import math

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import fidelity
from haplotype_reconstruction.science.painting.parameters import MINIMUM_SWITCH_PROBABILITY
from haplotype_reconstruction.science.painting.run import decoding_model
from haplotype_reconstruction.science.painting.states import build_bins, build_states
from haplotype_reconstruction.science.painting.transitions import (
    copying_transitions,
    destination_law,
    edge_morgans,
    reset_probabilities,
    track_transition,
)
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr05")


def test_reset_probability_closed_form_limits_and_floor():
    morgans = np.array([0.0, 1e-9, 1e-4, 0.01, 0.1, 1.0, 10.0, 1e4])
    rate = 3.0
    expected = -np.expm1(-rate * morgans)  # 1 - exp(-x) without cancellation at tiny x
    expected = np.clip(expected, MINIMUM_SWITCH_PROBABILITY, 1 - MINIMUM_SWITCH_PROBABILITY)
    # 1e-9 relative: rounding of one exp and a product, far below any meaningful probability change.
    np.testing.assert_allclose(reset_probabilities(morgans, rate), expected, rtol=1e-9)
    assert reset_probabilities(np.zeros(2), rate).tolist() == [MINIMUM_SWITCH_PROBABILITY] * 2  # the stored floor


@pytest.mark.parametrize("n_states", [1, 2, 4, 31])
def test_destination_law_is_background_at_the_unexplained_mass_and_equal_class_shares(n_states):
    law = destination_law(n_states, B.COPY_MASS)
    # Sums and ratios of a few floats: rtol=1e-9, atol=1e-10 is far above ULP drift and below any meaningful mass.
    np.testing.assert_allclose(law.sum(), 1.0, rtol=1e-9, atol=1e-10)
    if n_states == 1:
        assert law.tolist() == [1.0]  # BACKGROUND alone
        return
    assert law[-1] == B.COPY_MASS  # exact: the given mass stored
    np.testing.assert_allclose(law[:-1], (1 - B.COPY_MASS) / (n_states - 1), rtol=1e-9, atol=1e-10)
    # with the mass at 1 / S the law is uniform: the painting's chain before release 4.30
    np.testing.assert_allclose(destination_law(n_states, 1.0 / n_states), 1.0 / n_states, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("n_states", [2, 3, 9, 31])
def test_track_transition_rows_sum_to_one_and_keep_the_destination_law(n_states, rng):
    morgans = rng.uniform(0.0, 0.5, size=20)
    morgans[3] = 0.0
    table = copying_transitions(morgans, n_states, 4.0, mass=B.COPY_MASS)
    track = table.track()
    law = np.asarray(table.destination)
    for edge in range(len(morgans)):
        stay, move = track[edge, 0], track[edge, 1]
        dense = np.tile(move, (n_states, 1))
        np.fill_diagonal(dense, stay)
        # the reset form: stay 1 - rho (1 - pi_L), move into L rho pi_L (sums of a few terms: rtol=1e-9, atol=1e-10)
        rho = reset_probabilities(morgans[edge:edge + 1], 4.0)[0]
        np.testing.assert_allclose(stay, 1 - rho * (1 - law), rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(move, rho * law, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(dense.sum(axis=1), 1.0, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(law @ dense, law, rtol=1e-9, atol=1e-10)  # pi is the stationary law
    np.testing.assert_allclose(table.track(), track_transition(table.reset, table.destination), rtol=1e-9, atol=1e-10)
    # the switch unit is the median cost of one change between classes against staying on a class
    expected = np.median(np.log1p(-table.reset * (1 - law[0])) - np.log(table.reset * law[0]))
    np.testing.assert_allclose(table.switch_unit(), expected, rtol=1e-9)


def test_edge_distances_use_bin_centres_on_the_map():
    genetic_map = B.genetic_map(rate_cm_per_mb=4.0)
    centres = np.array([1_000.0, 251_000.0, 1_251_000.0])
    # Constant rate 4 cM/Mb = 4e-8 Morgans per bp.
    np.testing.assert_allclose(edge_morgans(centres, genetic_map), [0.01, 0.04], rtol=1e-9)


def test_fitting_and_decoding_use_the_same_expression(rng):
    inference = rng.integers(0, 2, size=(4, 60)).astype(np.int8)
    states = build_states(np.arange(60) * 5000 + 1, inference, np.ones(60, dtype=bool))
    bins = build_bins(states.positions, B.genetic_map(),
                      B.config(max_bin_sites=10, reference_window_max_sites=20, reference_window_min_sites=1))
    genetic_map = B.genetic_map()
    morgans = edge_morgans(bins.centers, genetic_map)
    model = fidelity.model_for(morgans, states.n_states, 2.5, 0.01, 1e-4, 0.1, edge_bp=np.diff(bins.centers),
                               mass=B.COPY_MASS)
    assert model.mass == B.COPY_MASS  # exact: the destination law stores the given mass
    _, transitions, _, _, _ = decoding_model(states, bins, np.arange(60), genetic_map, model)
    # The estimator's model and the decoder's published record carry one transition per edge (exact: same arithmetic).
    np.testing.assert_array_equal(model.transition, transitions.track())
    np.testing.assert_array_equal(transitions.reset, reset_probabilities(morgans, 2.5))
    assert transitions.switch_rate == model.rate and transitions.n_states == states.n_states
    assert (transitions.error_share, transitions.error_rate, transitions.site_correlation) == (0.01, 1e-4, 0.1)


def test_rate_objective_is_the_documented_expected_log_likelihood():
    morgans = np.array([0.0, 0.02, 0.05, 0.1])
    changes = np.array([0.3, 0.5, 1.5, 2.5])
    background_stays = np.array([0.1, 0.2, 0.4, 0.3])
    tracks, rate = 10.0, 6.0
    law = destination_law(4, B.COPY_MASS)
    expected = 0.0
    for m, sb, d in zip(changes[1:], background_stays[1:], morgans[1:]):  # zero-length edges carry no information
        rho = 1 - math.exp(-rate * d)
        sc = tracks - m - sb
        expected += m * math.log(rho) + sb * math.log1p(-rho * (1 - law[-1])) + sc * math.log1p(-rho * (1 - law[0]))
    np.testing.assert_allclose(fidelity.rate_objective(rate, changes, background_stays, tracks, morgans, law),
                               expected, rtol=1e-9)
