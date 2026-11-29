"""FP09: the two convention solves (default reverse=False and mirror reverse=True).

Both solves run independently with shared immutable emissions. Mirror reverses within-depth visits, nonincumbent tie
scans and ascent descendant order while keeping initial incumbents (X=0, V=0), gauge preferences, thresholds and
release descendant order. Agreement always releases the default solve's orientation."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.contracts.phase import PhaseRates, SampleRelease
from haplotype_reconstruction.science.phase.agreement import agreement
from haplotype_reconstruction.science.phase.component import component_emissions, phase_component
from haplotype_reconstruction.science.phase.inputs import edge_rates
from haplotype_reconstruction.science.phase.model import LabelModel
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp09")


def test_mirror_reverses_within_depth_and_ascent_descendants_while_keeping_initial_and_release_order():
    """Verify exact structural differences and shared invariants between reverse=False and reverse=True."""
    rng = np.random.default_rng(901)
    # Depth 0: 0, 1, 2; Depth 1: 3 (from 0, 1), 4 (from 1, 2); Depth 2: 5 (from 3, 4)
    par = np.array([[-1, -1], [-1, -1], [-1, -1], [0, 1], [1, 2], [3, 4]], dtype=np.int64)
    E = fb.symmetric_emissions(rng, 6, 3, 4)
    rates = fb.random_rates(rng, 4)
    params = PhaseParameters()

    default = LabelModel(E, par, rates.theta_l, rates.theta_m, rates.alpha, rates.beta, params, reverse=False)
    mirror = LabelModel(E, par, rates.theta_l, rates.theta_m, rates.alpha, rates.beta, params, reverse=True)

    # Within-depth visit order is reversed by mirror; depth hierarchy is preserved.
    assert default.order.tolist() == [0, 1, 2, 3, 4, 5]
    assert mirror.order.tolist() == [2, 1, 0, 4, 3, 5]

    # Ascent descendant order follows pedigree rank (reverses within depth 1 for parent 1).
    assert default.desc[1].tolist() == [3, 4, 5]
    assert mirror.desc[1].tolist() == [4, 3, 5]

    # Release descendant order is topological depth + ascending index in BOTH solves.
    for n in range(6):
        np.testing.assert_array_equal(default.release_desc[n], mirror.release_desc[n])
    assert default.release_desc[1].tolist() == [3, 4, 5]

    # Initial label/copy incumbents and thresholds are identical before solve.
    np.testing.assert_array_equal(default.X, 0)
    np.testing.assert_array_equal(mirror.X, 0)
    np.testing.assert_array_equal(default.V, mirror.V)
    assert default.pairing_odds == mirror.pairing_odds


def test_phase_component_runs_both_solves_independently_on_shared_emissions(rng):
    """phase_component solves default and mirror independently, matching separate LabelModel.solve() runs."""
    inputs, _ = fb.component(rng, K=3, bins=5, sites_per_bin=4)
    params = PhaseParameters()
    state = phase_component(inputs, params)

    E = component_emissions(inputs)
    rates = edge_rates(inputs.painting, inputs.genetic_map, params)
    for idx, rev in enumerate((False, True)):
        standalone = LabelModel(
            E, state.parents, rates.theta_l, rates.theta_m, rates.alpha, rates.beta, params, reverse=rev
        )
        standalone.solve()
        solve = state.result.solves[idx]
        np.testing.assert_array_equal(solve.X, standalone.X)
        np.testing.assert_array_equal(solve.V, standalone.V)
        assert solve.settled == standalone.settled
        # Tolerance: identical operations on the same emissions agree to machine precision.
        np.testing.assert_allclose(solve.history, standalone.history, rtol=1e-9, atol=1e-10)


def test_mirror_reverses_nonincumbent_tie_scan_while_preserving_incumbent():
    """With zero initial incumbent, ties between nonincumbent labels (1 vs 2) pick 1 in default and 2 in mirror,
    while an exact tie with the incumbent 0 stays at 0 in both conventions."""
    S, B = 3, 3
    rates = PhaseRates(np.full(B - 1, 0.05), np.full(B - 1, 0.01), np.full(B - 1, 1e-3), np.full(B - 1, 0.3))
    params = PhaseParameters()
    par = np.array([[-1, -1]], dtype=np.int64)

    # Case 1: labels 1 and 2 tied as best (better than incumbent 0).
    E_noninc = np.full((1, S, S, B), -10.0)
    E_noninc[0, 1, 1, :] = 0.0
    E_noninc[0, 2, 2, :] = 0.0
    m_def = fb.label_model(E_noninc, par, rates, params, reverse=False)
    m_mir = fb.label_model(E_noninc, par, rates, params, reverse=True)
    m_def.solve()
    m_mir.solve()
    np.testing.assert_array_equal(m_def.X[0], np.ones((2, B), dtype=np.int64))
    np.testing.assert_array_equal(m_mir.X[0], np.full((2, B), 2, dtype=np.int64))

    # Case 2: incumbent 0 tied with label 1 -> both solves keep incumbent 0.
    E_inc = np.full((1, S, S, B), -10.0)
    E_inc[0, 0, 0, :] = 0.0
    E_inc[0, 1, 1, :] = 0.0
    m_def2 = fb.label_model(E_inc, par, rates, params, reverse=False)
    m_mir2 = fb.label_model(E_inc, par, rates, params, reverse=True)
    m_def2.solve()
    m_mir2.solve()
    np.testing.assert_array_equal(m_def2.X[0], np.zeros((2, B), dtype=np.int64))
    np.testing.assert_array_equal(m_mir2.X[0], np.zeros((2, B), dtype=np.int64))


def test_agreement_always_releases_default_solve_orientation():
    """When default and mirror agree up to a global orientation flip within a phase set, the default solve's
    orientation is always released (never flipped to the mirror's orientation)."""
    site_bin = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    calls_default = np.array([[0, 1], [1, 0], [0, 1], [0, 0], [1, 0], [0, 1]], dtype=np.int8)
    calls_mirror = calls_default[:, ::-1].copy()  # global flip of all heterozygotes
    und = np.zeros(len(site_bin), dtype=bool)
    first = SampleRelease(calls_default, und, (), None, None)
    second = SampleRelease(calls_mirror, und, (), None, None)

    agreed = agreement(first, second, site_bin)
    np.testing.assert_array_equal(agreed.calls, calls_default)
    assert not agreed.undetermined.any()
    assert len(agreed.set_starts) == 0
