"""FP06: two-pass initialisation. Every sample first by free-label Viterbi on its own tempered emissions (both labels
free, no child terms, zero-initialised incumbents); then linked samples in ancestry order with their parent kinds and
no child terms, initially copying parental homologue zero; both passes applied without a gain check."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp06")

PEDIGREE = [[-1, -1], [-1, -1], [0, 1], [2, -1], [-1, -1]]


def _free_viterbi(E_n, rates, S):
    """Brute-force argmax of a free sample's own terms over all label-path pairs (vectorised): the destination law's
    initial term and, per edge, stay 1 - r (1 - pi_x) or move into x with r pi_x (uniform pi without a law)."""
    B = E_n.shape[-1]
    paths = np.asarray(list(itertools.product(range(S), repeat=B)))  # [P, B]
    pi = np.full(S, 1.0 / S) if rates.destination is None else np.asarray(rates.destination)
    r = np.asarray(rates.reset)[None, :]
    target = paths[:, 1:]
    lstay, lmove = np.log1p(-r * (1 - pi[target])), np.log(r * pi[target])
    trans = np.where(paths[:, 1:] == paths[:, :-1], lstay, lmove).sum(axis=1) + np.log(pi[paths[:, 0]])  # [P]
    emission = E_n[paths[:, None, :], paths[None, :, :], np.arange(B)].sum(axis=2)  # [P, P]
    total = emission + trans[:, None] + trans[None, :]
    i, j = np.unravel_index(np.argmax(total), total.shape)
    second = np.partition(total.ravel(), -2)[-2]
    return paths[i], paths[j], total[i, j] - second


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("seed", [41, 42, 43])
def test_unlinked_samples_start_at_their_own_free_label_viterbi_path(seed, reverse):
    rng = np.random.default_rng(seed)
    S, B = 3, 4
    E = fb.symmetric_emissions(rng, len(PEDIGREE), S, B, scale=3.0)
    rates = fb.random_rates(rng, B)
    model = fb.label_model(E, PEDIGREE, rates, reverse=reverse)
    model.initialise()
    for n in (0, 1, 4):  # samples 0 and 1 have children: their child terms are not used here
        path0, path1, margin = _free_viterbi(E[n], rates, S)
        # emissions are symmetric, so the homologue order of the optimum is a tie: compare the unordered paths
        if margin > 1e-6:
            got = {tuple(model.X[n, 0]), tuple(model.X[n, 1])}
            assert got == {tuple(path0), tuple(path1)}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("seed", [44, 45])
def test_linked_samples_then_maximise_their_own_terms_given_their_initialised_parents(seed, reverse):
    rng = np.random.default_rng(seed)
    S, B = 2, 3
    E = fb.symmetric_emissions(rng, len(PEDIGREE), S, B, scale=3.0)
    rates = fb.random_rates(rng, B)
    model = fb.label_model(E, PEDIGREE, rates, reverse=reverse)
    model.initialise()
    reference = fb.Reference(E, PEDIGREE, rates)
    for n in (2, 3):  # 3's parent (2) is itself linked: ancestors first, so 2 is final when 3 is solved
        X, V = model.X.copy(), model.V.copy()
        best = max(
            reference.sample_terms(n, *fb.apply_block(PEDIGREE, X, V, n, p0, p1, np.zeros(B, dtype=int)))
            for p0, p1, _ in fb.block_paths(np.where(np.asarray(PEDIGREE) == n, -1, PEDIGREE), n, S, B)
        )
        np.testing.assert_allclose(reference.sample_terms(n, X, V), best, rtol=0, atol=1e-9)


@pytest.mark.parametrize("reverse", [False, True])
def test_uninformative_samples_keep_the_zero_incumbents_label_zero_and_parental_homologue_zero(rng, reverse):
    """Flat emissions for samples 2-4: every path ties exactly. A free sample keeps label 0 and a linked slot keeps
    copying parental homologue 0, the zero-initialised incumbents, in both conventions."""
    S, B = 3, 5
    E = np.zeros((len(PEDIGREE), S, S, B))
    E[:2] = fb.symmetric_emissions(rng, 2, S, B, scale=3.0)
    model = fb.label_model(E, PEDIGREE, fb.random_rates(rng, B), reverse=reverse)
    model.initialise()
    assert np.all(model.X[4] == 0)
    assert np.all(model.V[2] == 0) and np.all(model.V[3, 0] == 0)
    assert np.all(model.X[3, 1] == 0)  # the free homologue of a linked sample also keeps label 0
    np.testing.assert_array_equal(model.X[2, 0], model.X[0, 0])  # copies of homologue zero carry its labels
    np.testing.assert_array_equal(model.X[2, 1], model.X[1, 0])
