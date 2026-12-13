"""FP07: block coordinate ascent sweeps: the starting objective and then the objective after every sweep are
appended; a block is kept only for a local gain strictly above the gain quantum; no accepted block means settled,
reaching the cap with acceptances means unsettled."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp07")

PEDIGREE = [[-1, -1], [-1, -1], [0, 1], [2, -1], [-1, 3], [0, -1]]


def _model(seed, config=None, S=3, B=8, scale=2.0):
    rng = np.random.default_rng(seed)
    E = fb.symmetric_emissions(rng, len(PEDIGREE), S, B, scale=scale)
    rates = fb.random_rates(rng, B)
    model = fb.label_model(E, PEDIGREE, rates, config)
    X, V = fb.random_state(rng, PEDIGREE, S, B)
    model.X[:], model.V[:] = X, V
    return model, fb.Reference(E, PEDIGREE, rates, config)


@pytest.mark.parametrize("seed", [51, 52, 53, 54])
def test_history_starts_with_the_starting_objective_and_rises_until_a_sweep_accepts_nothing(seed):
    model, reference = _model(seed)
    start = reference.objective(model.X, model.V)
    model.sweeps()
    history = np.asarray(model.history)
    assert model.settled
    np.testing.assert_allclose(history[0], start, rtol=0, atol=1e-9)
    # every sweep before the last applied at least one block, each raising J by more than the quantum
    assert np.all(np.diff(history[:-1]) > model.config.gain_quantum)
    # the settling sweep restored every block: the same state, so the same objective (exact by construction)
    assert history[-1] == history[-2]
    np.testing.assert_allclose(history[-1], reference.objective(model.X, model.V), rtol=0, atol=1e-9)
    assert len(history) <= model.config.max_sweeps + 1


@pytest.mark.parametrize("seed", [55, 56])
@pytest.mark.parametrize("sample", range(len(PEDIGREE)))
def test_a_settled_state_admits_no_block_gain_above_the_quantum(seed, sample):
    """Enumerate one sample's block optimum at each settled state."""
    model, reference = _model(seed, S=2, B=2)
    model.sweeps()
    assert model.settled
    J = reference.objective(model.X, model.V)
    values, _ = fb.enumerate_block(reference, model.X, model.V, sample)
    assert values.max() - J <= model.config.gain_quantum + 1e-9


@pytest.mark.parametrize("seed", [57, 58])
def test_reaching_the_cap_with_acceptances_is_unsettled_and_keeps_a_valid_improved_state(seed):
    model, reference = _model(seed, PhaseParameters(max_sweeps=1))
    start = reference.objective(model.X, model.V)
    model.sweeps()
    assert len(model.history) == 2
    assert not model.settled  # the only sweep applied blocks
    assert model.history[1] > start + model.config.gain_quantum
    np.testing.assert_allclose(model.history[1], reference.objective(model.X, model.V), rtol=0, atol=1e-9)


@pytest.mark.parametrize("seed", [59, 60])
def test_a_quantum_above_every_gain_leaves_the_state_unchanged_and_settles_in_one_sweep(seed):
    model, _ = _model(seed, PhaseParameters(gain_quantum=1e6))
    X, V = model.X.copy(), model.V.copy()
    model.sweeps()
    assert model.settled and len(model.history) == 2 and model.history[0] == model.history[1]
    np.testing.assert_array_equal(model.X, X)
    np.testing.assert_array_equal(model.V, V)


@pytest.mark.parametrize("seed", [61, 62])
def test_repeated_sweep_calls_append_their_starting_objective_again(seed):
    """Each sweeps() call appends its starting objective; a second call from a settled state adds two equal
    entries (the start and the settling sweep)."""
    model, _ = _model(seed)
    model.sweeps()
    first = list(model.history)
    model.sweeps()
    assert model.history[: len(first)] == first
    assert model.history[len(first) :] == [first[-1], first[-1]]


def test_concurrent_waves_reach_the_sequential_state(rng):
    """Blocks run in conflict-free waves (an ordered map) reproduce the sequential Gauss-Seidel sweep exactly."""
    sequential, _ = _model(63)
    waved, _ = _model(63)
    sequential.solve()
    waved.solve(map_work=fb.reversed_map)
    np.testing.assert_array_equal(sequential.X, waved.X)
    np.testing.assert_array_equal(sequential.V, waved.V)
    # Objective trace agrees above float ULP/FMA/SIMD drift across wave schedules, well below gain_quantum.
    assert len(waved.history) == len(sequential.history) and sequential.settled == waved.settled
    np.testing.assert_allclose(waved.history, sequential.history, rtol=1e-9, atol=1e-10)
