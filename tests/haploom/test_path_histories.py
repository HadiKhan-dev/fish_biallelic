"""Independent sums over all owner histories of a short emitted sequence."""

from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp

from haploom.path_novelty import histories


@pytest.mark.parametrize("m,k", [(1, 1), (3, 2), (3, 3), (2, 4)])
def test_ordered_sign_groups_and_all_donor_histories(m, k):
    rng = np.random.default_rng(9163)
    n = 4
    rates = np.array([.0, .19, 1.])
    x = rng.normal(size=(n, m, 6))
    emitted = rng.choice([-33, 5, 8], (n, m))
    groups = rng.choice([-33, 5, 8], (n, k))
    p = rng.random((n, k))
    owners = np.stack((1.-p, p, rng.random((n, k))), axis=-1)
    evidence = x, np.zeros((n, m, 3)), emitted, np.ones((1, m))
    paths, adjust, diagonal = histories(evidence, owners, groups, rates, map)
    if m == k:
        unused, _, direct = histories(evidence, owners, groups, rates, map, trace=False)
        assert unused.shape == (0, m)
        # The forward law at the fixed anchor is independent of the traceback.
        np.testing.assert_allclose(direct, diagonal, rtol=1.e-9, atol=1.e-9)
    axis = np.arange(n)
    alternatives = np.array(list(product(range(k), repeat=n)))
    mass = np.prod((1.-rates)*(np.diff(alternatives, axis=1) == 0) + rates/k, axis=1)/k
    valid = mass > 0.
    for i in range(m):
        signed = groups == emitted[:, [i]]
        alt = np.where(signed, owners[..., 2], p)
        ref_term = np.where(signed, x[:, i, 3, None], x[:, i, 0, None])
        alt_term = np.where(signed, x[:, i, 4, None], x[:, i, 1, None])
        logp = np.log((1.-alt)*np.exp(ref_term) + alt*np.exp(alt_term))
        scores = np.log(mass[valid]) + logp[axis, alternatives[valid]].sum(axis=1)
        h = alternatives[valid][scores.argmax()]
        np.testing.assert_array_equal(paths[:, i], h)
        # Exhaustive probabilities and a sequential log sum round differently.
        np.testing.assert_allclose(adjust[i], logsumexp(scores)-logp[axis, h].sum(), rtol=1.e-9, atol=1.e-9)
        if m == k:
            np.testing.assert_allclose(diagonal[i], logsumexp(scores)-logp[:, i].sum(), rtol=1.e-9, atol=1.e-9)

    order = np.arange(k)[::-1]
    moved, other, _ = histories(evidence, owners[:, order], groups[:, order], rates, map)
    np.testing.assert_array_equal(order[moved], paths)
    np.testing.assert_allclose(other, adjust, rtol=1.e-9, atol=1.e-9)


def test_unidentified_aliases_and_conflicting_plateau_evidence():
    x = np.zeros((3, 1, 6))
    ev = x, np.zeros((3, 1, 3)), np.full((3, 1), 40), np.ones((1, 1))
    owners = np.tile(np.array([[1., 0., 0.], [0., 1., 1.]]), (3, 1, 1))
    labels = np.zeros((3, 2), np.int64)
    rates = np.array([0., .1])
    # Exactly tied donors have no name preference in the integral.
    for table in (owners, owners[:, ::-1]):
        _, adjustment, _ = histories(ev, table, labels, rates, map)
        np.testing.assert_allclose(adjustment, 0., rtol=1.e-9, atol=1.e-9)
    x[:, 0, :2] = [[0., -1100.], [-1200., 0.], [0., -1600.]]
    h, adjustment, _ = histories(ev, owners, labels, rates, map)
    np.testing.assert_array_equal(h[:, 0], [1, 1, 0])
    # The second-best legal trajectory loses a hundred nats.
    np.testing.assert_allclose(adjustment, np.log(.025), rtol=1.e-9, atol=1.e-9)
