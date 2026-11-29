"""FP02: edge rates and initial terms (label switch, Haldane meiosis switch with protected resets, not-a-copy
entry/exit, stationary initial copy/not-copy terms)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from haplotype_reconstruction.contracts.phase import PhaseMap
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.science.phase.inputs import edge_rates
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.shared.recombination import haldane_fraction
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp02")

# Rates are closed-form transforms of float64 inputs; 1e-12 relative is far above rounding, far below any scale.
RTOL = 1e-9


def _painting(rng, centers, log_same, S=4):
    inputs, _ = fb.component(rng, K=S - 1, bins=len(centers))
    painted = inputs.painting
    bins = dataclasses.replace(painted.bins, centers=np.asarray(centers, dtype=np.float64))
    transitions = dataclasses.replace(painted.transitions, log_same=np.asarray(log_same, dtype=np.float64))
    return dataclasses.replace(painted, bins=bins, transitions=transitions)


def test_label_switch_is_one_minus_the_square_root_of_the_pair_stay_with_documented_clips(rng):
    S = 4
    log_same = np.array([2 * math.log(0.9), 2 * math.log(0.99), 0.0, -50.0, 2 * math.log(0.5)])
    centers = np.arange(len(log_same) + 1) * 1000.0
    painted = _painting(rng, centers, log_same, S)
    rates = edge_rates(painted, PhaseMap(np.full(len(log_same), 0.01), ()), PhaseParameters())
    expected = 1.0 - np.sqrt(np.exp(log_same))  # a track's switch from the pair stay probability
    expected = np.clip(expected, 1e-15, (S - 1) / S)  # LABEL_SWITCH_MINIMUM and the uniform-destination limit
    np.testing.assert_allclose(rates.theta_l, expected, rtol=RTOL, atol=0)
    assert rates.theta_l[2] == 1e-15  # an exact stay is floored, never a zero probability (stored constant)
    assert rates.theta_l[3] == (S - 1) / S  # capped at the uniform-destination limit (stored constant)


def test_meiosis_switch_uses_the_shared_haldane_fraction_between_bin_centres(rng):
    morgans = np.array([0.0, 1e-9, 1e-3, 0.05, 0.4, 5.0])
    centers = np.arange(len(morgans) + 1) * 1000.0
    painted = _painting(rng, centers, np.full(len(morgans), 2 * math.log(0.99)))
    rates = edge_rates(painted, PhaseMap(morgans, ()), PhaseParameters())
    haldane = -0.5 * np.expm1(-2.0 * morgans)  # independent statement of the Haldane map function (accurate form)
    np.testing.assert_allclose(rates.theta_m, np.clip(haldane, 1e-12, 0.5), rtol=1e-9, atol=0)
    assert rates.theta_m[0] == 1e-12  # MEIOSIS_SWITCH_MINIMUM floors a zero-length interval (stored constant)
    assert np.all(rates.theta_m <= 0.5)


@pytest.mark.parametrize(
    "interval, reset_edges",
    [
        ((2000, 2000), {1, 2}),  # a point on a centre: both edges touching that centre reset
        ((2500, 2600), {2}),  # strictly inside one edge
        ((3000, 4000), {2, 3, 4}),  # closed boundaries: an edge ending at start and one starting at end reset
        ((100, 900), {0}),  # inside the first edge
        ((6000, 7000), set()),  # beyond the last centre
    ],
)
def test_protected_intervals_force_half_switch_with_closed_boundary_test(rng, interval, reset_edges):
    centers = np.array([0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0])
    morgans = np.full(len(centers) - 1, 0.01)
    painted = _painting(rng, centers, np.full(len(morgans), 2 * math.log(0.99)))
    rates = edge_rates(painted, PhaseMap(morgans, (interval,)), PhaseParameters())
    start, end = interval
    # reference: edge e between centres c_e, c_{e+1} resets where [c_e, c_{e+1}] meets the closed [start, end]
    expected = {e for e in range(len(morgans)) if centers[e + 1] >= start and centers[e] <= end}
    assert expected == reset_edges
    assert {int(e) for e in np.flatnonzero(rates.theta_m == 0.5)} == expected
    others = np.setdiff1d(np.arange(len(morgans)), sorted(expected))
    np.testing.assert_allclose(rates.theta_m[others], 0.5 * (1 - math.exp(-0.02)), rtol=1e-9)


def test_not_copy_entry_and_exit_use_their_own_physical_distance_laws(rng):
    centers = np.array([0.0, 10.0, 1e4, 1.1e4, 5e5, 5.0e9])
    gaps = np.diff(centers)
    painted = _painting(rng, centers, np.full(len(gaps), 2 * math.log(0.99)))
    config = PhaseParameters(not_copy_rate_per_bp=2e-7, not_copy_mean_bp=3e4)
    rates = edge_rates(painted, PhaseMap(np.full(len(gaps), 0.01), ()), config)
    alpha = np.clip(1 - np.exp(-2e-7 * gaps), 1e-12, 0.5)  # entry: Poisson rate per bp, at most 1/2
    beta = np.clip(1 - np.exp(-gaps / 3e4), 1e-6, 1 - 1e-6)  # exit: mean run length 30 kb
    np.testing.assert_allclose(rates.alpha, alpha, rtol=RTOL)
    np.testing.assert_allclose(rates.beta, beta, rtol=RTOL)
    assert rates.alpha[-1] == 0.5 and rates.beta[-1] == 1 - 1e-6  # clipped extremes (stored constants)
    # the genetic map plays no part in entry and exit
    other = edge_rates(painted, PhaseMap(np.full(len(gaps), 0.3), ()), config)
    np.testing.assert_array_equal(other.alpha, rates.alpha)
    np.testing.assert_array_equal(other.beta, rates.beta)


@pytest.mark.parametrize("rate, mean", [(1e-8, 5e4), (3e-7, 2e3), (1e-4, 1e5)])
def test_linked_slots_start_with_the_stationary_copy_and_not_copy_terms(rng, rate, mean):
    S, B = 3, 4
    config = PhaseParameters(not_copy_rate_per_bp=rate, not_copy_mean_bp=mean)
    model = fb.label_model(fb.symmetric_emissions(rng, 3, S, B), [[-1, -1], [-1, -1], [0, 1]], fb.random_rates(rng, B), config)
    occupancy = rate * mean  # stationary odds of the entry/exit process
    bottom = occupancy / (1 + occupancy)
    np.testing.assert_allclose(model.init_copy, math.log((1 - bottom) / 2), rtol=RTOL)
    np.testing.assert_allclose(model.init_bottom, math.log(bottom / S), rtol=RTOL)
    # the initial mass over the S + 2 states of a linked slot is one
    total = 2 * math.exp(model.init_copy) + S * math.exp(model.init_bottom)
    np.testing.assert_allclose(total, 1.0, rtol=1e-9)


def test_shared_haldane_transform_closed_form_and_limits():
    m = np.array([0.0, 1e-12, 1e-6, 0.01, 0.5, 2.0, 50.0])
    expected = np.array([-0.5 * math.expm1(-2 * x) for x in m])
    np.testing.assert_allclose(haldane_fraction(m), expected, rtol=1e-9, atol=0)
    np.testing.assert_allclose(haldane_fraction(1e-12), 1e-12, rtol=1e-9)  # short intervals: r ~ M
    assert haldane_fraction(0.0) == 0.0  # exact by construction (expm1(0) = 0)
    np.testing.assert_allclose(haldane_fraction(50.0), 0.5, rtol=1e-9)


@pytest.mark.parametrize(
    "field, value",
    [
        ("not_copy_rate_per_bp", 0.0),
        ("not_copy_rate_per_bp", 1e-3),
        ("not_copy_mean_bp", 0.0),
        ("max_sweeps", 0),
        ("junction_pin_reference_bins", 0),
        ("gain_quantum", 0.0),
        ("tie_quantum", -1e-9),
    ],
)
def test_parameter_record_refuses_invalid_rates_and_quanta(field, value):
    with pytest.raises(SettingsError):
        PhaseParameters(**{field: value})
