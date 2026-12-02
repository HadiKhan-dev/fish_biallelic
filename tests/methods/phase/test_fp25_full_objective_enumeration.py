"""FP25 (accretion): independent enumeration of small block-path objectives, including blocks with children in both
conventions, compared with the selected path under the full objective; threshold checks of the strict block-gain
predicate. (The pairing-keep predicate is checked in test_fp08.) Also FP04: the block is exact."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp25", "fp04")

# Sample 0: both slots free, children (gauge); 1: free with a child; 2: both slots linked; 3: one linked slot and a child (4).
PEDIGREE = [[-1, -1], [-1, -1], [0, 1], [0, -1], [3, -1]]
S, B = 2, 3
# J of these tiny components is a sum of ~40 terms of a few nats; 1e-9 nats is far above rounding.
ATOL = 1e-9


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sample", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("seed", [11, 12])
def test_block_path_is_a_maximum_of_the_full_objective_over_every_block_path(seed, sample, reverse):
    rng = np.random.default_rng(seed)
    E = fb.symmetric_emissions(rng, len(PEDIGREE), S, B, scale=2.5)
    rates = fb.random_rates(rng, B, S)
    X, V = fb.random_state(rng, PEDIGREE, S, B, not_copy=0.2)
    model = fb.label_model(E, PEDIGREE, rates, reverse=reverse)
    model.X[:], model.V[:] = X, V
    reference = fb.Reference(E, PEDIGREE, rates)
    values, _ = fb.enumerate_block(reference, X, V, sample)
    kinds = model.kinds(sample)
    path0, path1, gpath, _ = model.block(sample, kinds)
    assert gpath[0] == 0  # the gauge starts at zero
    X1, V1 = fb.apply_block(PEDIGREE, X, V, sample, path0, path1, gpath)
    np.testing.assert_allclose(reference.objective(X1, V1), values.max(), rtol=0, atol=ATOL)
    # the production move reaches the same configuration as the documented move semantics
    model.apply(sample, path0, path1, gpath, kinds)
    np.testing.assert_array_equal(model.X, X1)
    np.testing.assert_array_equal(model.V, V1)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sample", [2, 4])
@pytest.mark.parametrize("seed", [13, 14, 15])
def test_block_score_of_a_childless_sample_is_its_own_terms(seed, sample, reverse):
    """Without children the block's retained score is the sample's own objective terms at the selected path
    (emissions, transitions and linked initial terms; a free start is a constant)."""
    rng = np.random.default_rng(seed)
    E = fb.symmetric_emissions(rng, len(PEDIGREE), S, B, scale=2.5)
    rates = fb.random_rates(rng, B, S)
    reference = fb.Reference(E, PEDIGREE, rates)
    X, V = fb.random_state(rng, PEDIGREE, S, B)
    model = fb.label_model(E, PEDIGREE, rates, reverse=reverse)
    model.X[:], model.V[:] = X, V
    path0, path1, gpath, score = model.block(sample)
    X1, V1 = fb.apply_block(PEDIGREE, X, V, sample, path0, path1, gpath)
    np.testing.assert_allclose(score, reference.sample_terms(sample, X1, V1), rtol=0, atol=ATOL)


def _first_block_gain(seed):
    """(model inputs, a sample, the full-objective gain of its block from a fixed random state)."""
    rng = np.random.default_rng(seed)
    E = fb.symmetric_emissions(rng, len(PEDIGREE), S, B, scale=2.5)
    rates = fb.random_rates(rng, B, S)
    X, V = fb.random_state(rng, PEDIGREE, S, B)
    reference = fb.Reference(E, PEDIGREE, rates)
    for sample in range(len(PEDIGREE)):
        model = fb.label_model(E, PEDIGREE, rates)
        model.X[:], model.V[:] = X, V
        path0, path1, gpath, _ = model.block(sample)
        X1, V1 = fb.apply_block(PEDIGREE, X, V, sample, path0, path1, gpath)
        gain = reference.objective(X1, V1) - reference.objective(X, V)
        if gain > 0.05:
            return E, rates, X, V, sample, gain
    raise AssertionError("fixture: no improving block")


@pytest.mark.parametrize("seed", [21, 22])
@pytest.mark.parametrize("offset, applied", [(-1e-6, True), (1e-6, False)])
def test_a_block_is_applied_only_when_its_local_gain_is_strictly_above_the_gain_quantum(seed, offset, applied):
    E, rates, X, V, sample, gain = _first_block_gain(seed)
    # quanta a micro-nat either side of the gain: far beyond rounding of the gain, so the decision is unambiguous
    config = PhaseParameters(gain_quantum=gain + offset)
    model = fb.label_model(E, PEDIGREE, rates, config)
    model.X[:], model.V[:] = X, V
    assert model._sweep_block(sample) is applied
    if not applied:  # a rejected block restores every saved row
        np.testing.assert_array_equal(model.X, X)
        np.testing.assert_array_equal(model.V, V)


@pytest.mark.parametrize("seed", [21, 22])
def test_a_gain_equal_to_the_quantum_is_not_applied(seed):
    """Equality is rejected: the quantum set to the model's own local gain of the block (the same deterministic
    computation, so the equality holds by construction) leaves the state unchanged."""
    E, rates, X, V, sample, _ = _first_block_gain(seed)
    probe = fb.label_model(E, PEDIGREE, rates)
    probe.X[:], probe.V[:] = X, V
    rows = probe.affected[sample]
    X0, V0 = probe.X[rows].copy(), probe.V[rows].copy()
    kinds = probe.kinds(sample)
    probe.apply(sample, *probe.block(sample, kinds)[:3], kinds)
    gain, _ = probe._gain(rows, X0, V0)
    model = fb.label_model(E, PEDIGREE, rates, dataclasses.replace(PhaseParameters(), gain_quantum=gain))
    model.X[:], model.V[:] = X, V
    assert model._sweep_block(sample) is False
    np.testing.assert_array_equal(model.X, X)
    np.testing.assert_array_equal(model.V, V)
