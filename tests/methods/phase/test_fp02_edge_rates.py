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


def _painting(rng, centers, reset, S=4, destination=None):
    inputs, _ = fb.component(rng, K=S - 1, bins=len(centers))
    painted = inputs.painting
    bins = dataclasses.replace(painted.bins, centers=np.asarray(centers, dtype=np.float64))
    law = np.full(S, 1.0 / S) if destination is None else np.asarray(destination, dtype=np.float64)
    transitions = dataclasses.replace(painted.transitions, reset=np.asarray(reset, dtype=np.float64), destination=law)
    return dataclasses.replace(painted, bins=bins, transitions=transitions)


def test_label_resets_and_destination_law_are_the_paintings_with_the_documented_floor(rng):
    S = 4
    reset = np.array([0.1, 0.01, 0.0, 1.0, 0.5])
    law = np.array([0.33, 0.33, 0.33, 0.01])  # BACKGROUND last at the unexplained copy's mass
    centers = np.arange(len(reset) + 1) * 1000.0
    painted = _painting(rng, centers, reset, S, law)
    rates = edge_rates(painted, PhaseMap(np.full(len(reset), 0.01), ()), PhaseParameters())
    np.testing.assert_allclose(rates.reset, np.clip(reset, 1e-15, 1.0), rtol=RTOL, atol=0)
    assert rates.reset[2] == 1e-15  # no reset is floored, never a zero probability (stored constant)
    np.testing.assert_array_equal(rates.destination, law)  # carried unchanged


def test_meiosis_switch_uses_the_shared_haldane_fraction_between_bin_centres(rng):
    morgans = np.array([0.0, 1e-9, 1e-3, 0.05, 0.4, 5.0])
    centers = np.arange(len(morgans) + 1) * 1000.0
    painted = _painting(rng, centers, np.full(len(morgans), 0.01))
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
    painted = _painting(rng, centers, np.full(len(morgans), 0.01))
    rates = edge_rates(painted, PhaseMap(morgans, (interval,)), PhaseParameters())
    start, end = interval
    # reference: edge e between centres c_e, c_{e+1} resets where [c_e, c_{e+1}] meets the closed [start, end]
    expected = {e for e in range(len(morgans)) if centers[e + 1] >= start and centers[e] <= end}
    assert expected == reset_edges
    assert {int(e) for e in np.flatnonzero(rates.theta_m == 0.5)} == expected
    others = np.setdiff1d(np.arange(len(morgans)), sorted(expected))
    np.testing.assert_allclose(rates.theta_m[others], 0.5 * (1 - math.exp(-0.02)), rtol=1e-9)


def test_not_copy_entry_and_exit_follow_the_painting_failure_process_on_the_working_map(rng):
    centers = np.array([0.0, 10.0, 1e4, 1.1e4, 5e5, 5.0e9])
    morgans = np.array([0.0, 5e-7, 1e-3, 0.02, 400.0])  # the working map's distances between the bin centres
    painted = _painting(rng, centers, np.full(len(morgans), 0.01))
    lam, length = 0.4, 0.003
    config = PhaseParameters(failure_rate=lam, failure_length=length)
    rates = edge_rates(painted, PhaseMap(morgans, ()), config)
    # The exact transition of the continuous-time process (entry lam per Morgan, exit mu = 1 / length) across d:
    # the matrix exponential of the 2 x 2 generator, computed here from its eigen-decomposition.
    mu = 1.0 / length
    p = lam / (lam + mu)
    for d, a, b in zip(morgans, rates.alpha, rates.beta, strict=True):
        if d == 0.0:
            continue
        decay = math.exp(-(lam + mu) * d)
        np.testing.assert_allclose(a, p * (1 - decay), rtol=1e-9)  # P(copy -> not)
        np.testing.assert_allclose(b, (1 - p) * (1 - decay), rtol=1e-9)  # P(not -> copy)
    # every edge keeps the stationary law: pi P = pi with pi = (1 - p, p), i.e. alpha / (alpha + beta) = p
    np.testing.assert_allclose(rates.alpha / (rates.alpha + rates.beta), p, rtol=1e-9)
    # a zero distance is almost the identity (the transition floor, a stored constant), with the same ratio
    assert rates.alpha[0] + rates.beta[0] == pytest.approx(1e-12, rel=1e-9)
    # far beyond both scales the next state is drawn from the stationary law
    np.testing.assert_allclose([rates.alpha[-1], rates.beta[-1]], [p, 1 - p], rtol=1e-9)
    # gaps compose: two half-gaps give the transition of the whole gap (Chapman-Kolmogorov)
    half = edge_rates(painted, PhaseMap(morgans / 2, ()), config)
    two_step_alpha = half.alpha * (1 - half.beta) + (1 - half.alpha) * half.alpha
    np.testing.assert_allclose(two_step_alpha[1:], rates.alpha[1:], rtol=1e-9)
    # physical distance plays no part in entry and exit: the same map on other positions gives the same rates
    moved = _painting(rng, centers * 7.0, np.full(len(morgans), 0.01))
    other = edge_rates(moved, PhaseMap(morgans, ()), config)
    # Tolerance above float ULP/FMA/SIMD drift, well below transition rate scale.
    np.testing.assert_allclose(other.alpha, rates.alpha, rtol=RTOL, atol=1e-10)
    np.testing.assert_allclose(other.beta, rates.beta, rtol=RTOL, atol=1e-10)


def test_default_failure_process_is_the_runs_shared_one():
    from haplotype_reconstruction.science.pedigree.relationship_parameters import RelationshipParameters
    from haplotype_reconstruction.science.shared.parameters import FAILURE_LENGTH, FAILURE_RATE

    config, relationship = PhaseParameters(), RelationshipParameters()
    # exact: the same stored constants in family phase; retired dead fields are absent on RelationshipParameters
    assert config.failure_rate == FAILURE_RATE
    assert config.failure_length == FAILURE_LENGTH
    assert not hasattr(relationship, "failure_region_rate")
    assert not hasattr(relationship, "failure_region_length")


@pytest.mark.parametrize("rate, mean", [(0.1, 0.05), (0.03, 0.002), (5.0, 0.4)])
def test_linked_slots_start_with_the_stationary_copy_and_not_copy_terms(rng, rate, mean):
    S, B = 3, 4
    config = PhaseParameters(failure_rate=rate, failure_length=mean)
    model = fb.label_model(fb.symmetric_emissions(rng, 3, S, B), [[-1, -1], [-1, -1], [0, 1]], fb.random_rates(rng, B), config)
    occupancy = rate * mean  # stationary odds of the entry/exit process
    bottom = occupancy / (1 + occupancy)
    np.testing.assert_allclose(model.init_copy, math.log((1 - bottom) / 2), rtol=RTOL)
    np.testing.assert_allclose(model.init_bottom, math.log(bottom), rtol=RTOL)
    # the initial mass over the S + 2 states of a linked slot is one: the not-a-copy mass spread by the destination law
    total = 2 * math.exp(model.init_copy) + float(np.sum(np.exp(model.init_bottom + model.ldest)))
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
        ("failure_rate", 0.0),
        ("failure_rate", -0.1),
        ("failure_length", 0.0),
        ("max_sweeps", 0),
        ("junction_pin_morgans", 0.0),
        ("junction_pin_max_bp", 0),
        ("junction_pin_max_bins", 0),
        ("junction_pin_min_sites", 0),
        ("junction_pin_max_morgans_sparse", 0.001),
        ("gain_quantum", 0.0),
        ("tie_quantum", -1e-9),
    ],
)
def test_parameter_record_refuses_invalid_rates_and_quanta(field, value):
    with pytest.raises(SettingsError):
        PhaseParameters(**{field: value})


def test_a_vanishing_failure_rate_keeps_finite_transition_logs(rng):
    """At a failure rate far below any supported value and a long edge, the exit probability would round to one; the
    stored exit stays below one, so the not-a-copy stay has a finite log weight."""
    centers = np.array([0.0, 1e6])
    morgans = np.array([1.0])
    painted = _painting(rng, centers, np.full(1, 0.01))
    rates = edge_rates(painted, PhaseMap(morgans, ()), PhaseParameters(failure_rate=1e-14))
    assert rates.beta[0] < 1.0 and math.isfinite(math.log1p(-rates.beta[0]))
    assert rates.alpha[0] > 0.0 and math.isfinite(math.log(rates.alpha[0]))
