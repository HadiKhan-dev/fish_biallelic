"""FP03: the joint objective J is a sum of per-sample terms (emissions in bin order, then each homologue's transition
terms); a move's local gain is the accurately rounded sum of after-minus-before terms of exactly the changed rows, and
no changed row gives exact zero."""

from __future__ import annotations

import math

import numpy as np
import pytest

from haplotype_reconstruction.science.phase import kernels
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp03")

PEDIGREES = {
    "trio": [[-1, -1], [-1, -1], [0, 1]],
    "three_generations": [[-1, -1], [-1, -1], [0, 1], [2, -1], [-1, 3]],
    "half_sibs": [[-1, -1], [0, -1], [0, -1], [-1, 1]],
}

# J sums O(N B) float64 terms of order 1-10 nats; 1e-9 nats is far above rounding and far below any decision scale.
ATOL = 1e-9


def _setup(seed, pedigree, S=3, B=6, not_copy=0.15):
    rng = np.random.default_rng(seed)
    par = np.asarray(PEDIGREES[pedigree])
    E = fb.symmetric_emissions(rng, len(par), S, B)
    rates = fb.random_rates(rng, B, S)
    model = fb.label_model(E, par, rates)
    reference = fb.Reference(E, par, rates)
    X, V = fb.random_state(rng, par, S, B, not_copy=not_copy)
    model.X[:], model.V[:] = X, V
    return rng, par, model, reference, X, V


@pytest.mark.parametrize("pedigree", sorted(PEDIGREES))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_objective_matches_the_documented_sum_of_sample_terms(seed, pedigree):
    _, par, model, reference, X, V = _setup(seed, pedigree)
    np.testing.assert_allclose(model.objective(), reference.objective(X, V), rtol=0, atol=ATOL)
    rows = np.arange(len(par), dtype=np.int64)
    terms = model._terms(X, V, rows)
    expected = [reference.sample_terms(n, X, V) for n in rows]
    np.testing.assert_allclose(terms, expected, rtol=0, atol=ATOL)
    np.testing.assert_allclose(math.fsum(terms), model.objective(), rtol=0, atol=ATOL)


@pytest.mark.parametrize("pedigree", sorted(PEDIGREES))
@pytest.mark.parametrize("seed", [4, 5])
def test_sample_terms_read_only_their_own_labels_and_chains(seed, pedigree):
    """A linked homologue's transitions depend on its source states, not on the labels it copies: changing a parent's
    labels (and propagating them) leaves every descendant's non-emission terms unchanged."""
    rng, par, model, reference, X, V = _setup(seed, pedigree, not_copy=0.3)
    parent = 0  # sample 0 has no linked parent in every fixture pedigree, so its states are its labels
    assert np.all(par[parent] < 0) and np.any(par == parent)
    new_labels = rng.integers(0, model.S, size=(2, model.B))
    X2, V2 = fb.apply_block(par, X, V, parent, new_labels[0], new_labels[1], np.zeros(model.B, dtype=int))

    def non_emission_terms(n, X_, V_):
        emissions = math.fsum(reference.E[n, X_[n, 0, b], X_[n, 1, b], b] for b in range(model.B))
        return reference.sample_terms(n, X_, V_) - emissions

    for n in range(1, len(par)):
        np.testing.assert_allclose(non_emission_terms(n, X2, V2), non_emission_terms(n, X, V), rtol=0, atol=ATOL)
        np.testing.assert_allclose(
            model._terms(X2[[n]], V2[[n]], np.array([n])) - math.fsum(
                reference.E[n, X2[n, 0, b], X2[n, 1, b], b] for b in range(model.B)
            ),
            non_emission_terms(n, X, V),
            rtol=0,
            atol=ATOL,
        )


@pytest.mark.parametrize("pedigree", sorted(PEDIGREES))
@pytest.mark.parametrize("seed", [6, 7, 8])
def test_local_gain_equals_the_full_objective_change_of_a_block_move(seed, pedigree):
    rng, par, model, reference, X, V = _setup(seed, pedigree)
    for n in range(len(par)):
        model.X[:], model.V[:] = X, V
        rows = model.affected[n]
        X0, V0 = model.X[rows].copy(), model.V[rows].copy()
        kinds = model.kinds(n)
        # a random block path, applied with the documented move semantics
        n0 = model.S + 2 if kinds[0] else model.S
        n1 = model.S + 2 if kinds[1] else model.S
        path0 = rng.integers(0, n0, model.B)
        path1 = rng.integers(0, n1, model.B)
        gpath = np.r_[0, rng.integers(0, 2, model.B - 1)] if len(model.child_tracks[n]) else np.zeros(model.B, int)
        model.apply(n, path0.astype(np.int32), path1.astype(np.int32), gpath.astype(np.int32), kinds)
        X1, V1 = fb.apply_block(par, X, V, n, path0, path1, gpath)
        np.testing.assert_array_equal(model.X, X1)
        np.testing.assert_array_equal(model.V, V1)
        gain, changed = model._gain(rows, X0, V0)
        np.testing.assert_allclose(gain, reference.objective(X1, V1) - reference.objective(X, V), rtol=0, atol=ATOL)
        # exactly the changed rows are differenced, each sample's terms before summing
        moved = [i for i, m in enumerate(rows) if not (np.array_equal(X1[m], X[m]) and np.array_equal(V1[m], V[m]))]
        assert changed.tolist() == moved
        expected = math.fsum(reference.sample_terms(rows[i], X1, V1) - reference.sample_terms(rows[i], X, V) for i in moved)
        np.testing.assert_allclose(gain, expected, rtol=0, atol=ATOL)


@pytest.mark.parametrize("pedigree", sorted(PEDIGREES))
def test_no_changed_row_gives_exact_zero(rng, pedigree):
    par = np.asarray(PEDIGREES[pedigree])
    S, B = 3, 5
    model = fb.label_model(fb.symmetric_emissions(rng, len(par), S, B), par, fb.random_rates(rng, B))
    X, V = fb.random_state(rng, par, S, B)
    model.X[:], model.V[:] = X, V
    for n in range(len(par)):
        rows = model.affected[n]
        gain, changed = model._gain(rows, model.X[rows].copy(), model.V[rows].copy())
        assert gain == 0.0 and type(gain) is float and len(changed) == 0  # exact by construction: nothing summed


def test_objective_kernel_and_row_terms_agree_on_a_large_component(rng):
    """The same identity on a larger random component (N 12, S 6, B 40): the verification quantity and the sum of
    per-sample terms agree."""
    par = np.full((12, 2), -1)
    par[4:8, 0] = [0, 1, 2, 3]
    par[4:8, 1] = [1, 2, 3, 0]
    par[8:12, 0] = [4, 5, 6, 7]
    S, B = 6, 40
    E = fb.symmetric_emissions(rng, 12, S, B)
    rates = fb.random_rates(rng, B)
    model = fb.label_model(E, par, rates)
    X, V = fb.random_state(rng, par, S, B)
    model.X[:], model.V[:] = X, V
    reference = fb.Reference(E, par, rates)
    np.testing.assert_allclose(model.objective(), reference.objective(X, V), rtol=0, atol=1e-8)
    total = kernels.row_terms(
        model.E, X, V, model.par, np.arange(12, dtype=np.int64), model.lstay, model.lmove, model.mstay, model.mmove,
        model.ain, model.astay, model.bout, model.init_copy, model.init_bottom, model.ldest,
    ).sum()
    np.testing.assert_allclose(total, model.objective(), rtol=0, atol=1e-8)
