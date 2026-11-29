"""ps17: posterior-expected exposure in painting bins.

Per bin, an edge is matched with the probability that the child's and the parent's unordered pairs (independent draws
from their pair masses) share an anchored founder, and exposed with that probability plus the probability that both
pairs are fully anchored and disjoint; a panel row is explained when one parent can supply each child founder (and
exposed likewise). Per-bin values are clipped to [0, 1] and summed over the bins, so exposure adds over pieces.
Evidence-free samples contribute zero; the diagonal is the self coverage. The reference enumerates pairs in the test.
"""

import itertools

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree import exposure

pytestmark = pytest.mark.method_unit("ps17")

# Sums of a few hundred products of probabilities: exact to ~1e-15; 1e-12 is far above rounding.
ATOL = 1e-10


def _masses(rng, n, bins, states):
    first, second = np.triu_indices(states)
    raw = rng.dirichlet(np.full(len(first), 0.5), size=(n, bins))
    return np.ascontiguousarray(raw), list(zip(first, second))


def _reference(masses, pairs, anchored, available, edges, trios):
    n, bins, _ = masses.shape
    matched = np.zeros((n, n))
    exposed = np.zeros((n, n))
    shared = lambda x, y: any(anchored[f] and f in y for f in set(x))  # noqa: E731
    full = lambda x: all(anchored[f] for f in x)  # noqa: E731
    for c in range(n):
        if available[c] and edges[c, c]:
            matched[c, c] = exposed[c, c] = sum(min(1.0, sum(masses[c, b, i] for i, x in enumerate(pairs)
                                                             if anchored[x[0]] or anchored[x[1]]))
                                                for b in range(bins))
    for c, q in itertools.combinations(range(n), 2):
        if not (edges[c, q] and available[c] and available[q]):
            continue
        m = e = 0.0
        for b in range(bins):
            bm = bf = 0.0
            for i, x in enumerate(pairs):
                for j, y in enumerate(pairs):
                    w = masses[c, b, i] * masses[q, b, j]
                    if shared(x, y):
                        bm += w
                    elif full(x) and full(y):
                        bf += w
            bm = min(1.0, max(0.0, bm))
            m += bm
            e += min(1.0, bm + bf)
        matched[c, q] = matched[q, c] = m
        exposed[c, q] = exposed[q, c] = e
    explained = np.zeros(len(trios))
    pair_exposed = np.zeros(len(trios))
    for r, (c, p1, p2) in enumerate(trios):
        if not (available[c] and available[p1] and available[p2]):
            continue
        for b in range(bins):
            be = bf = 0.0
            for i, x in enumerate(pairs):
                f, s = x
                for j, y in enumerate(pairs):
                    for k, z in enumerate(pairs):
                        w = masses[c, b, i] * masses[p1, b, j] * masses[p2, b, k]
                        ok = ((anchored[f] and f in y and anchored[s] and s in z)
                              or (anchored[s] and s in y and anchored[f] and f in z))
                        if ok:
                            be += w
                        elif full(x) and full(y) and full(z):
                            bf += w
            be = min(1.0, max(0.0, be))
            explained[r] += be
            pair_exposed[r] += min(1.0, be + bf)
    return matched, exposed, explained, pair_exposed


@pytest.mark.parametrize("seed,states", [(1, 3), (2, 4)])
def test_exposure_matches_enumeration(seed, states):
    rng = np.random.default_rng(seed)
    n, bins = 5, 3
    masses, pairs = _masses(rng, n, bins, states)
    anchored = np.ones(states, bool)
    anchored[-1] = False  # BACKGROUND
    if states > 3:
        anchored[1] = False  # an unanchored named trajectory is no identity evidence either
    available = np.array([True, True, True, False, True])
    edges = rng.uniform(size=(n, n)) < 0.7
    edges = edges | edges.T
    np.fill_diagonal(edges, [True, False, True, True, True])
    trios = np.array([[0, 1, 2], [2, 0, 4], [4, 1, 3], [1, 0, 2]], dtype=np.int64)
    got = exposure.expected_structure(masses, anchored, edges, trios, available)
    expected = _reference(masses, pairs, anchored, available, edges, trios)
    for value, reference in zip(got, expected):
        np.testing.assert_allclose(value, reference, rtol=0, atol=ATOL)


def test_exposure_is_symmetric_bounded_and_zero_without_evidence():
    rng = np.random.default_rng(3)
    n, bins, states = 6, 4, 4
    masses, _ = _masses(rng, n, bins, states)
    anchored = np.array([True, True, True, False])
    available = np.ones(n, bool)
    available[2] = False
    edges = np.ones((n, n), bool)
    trios = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
    matched, exposed, explained, pair_exposed = exposure.expected_structure(masses, anchored, edges, trios, available)
    np.testing.assert_array_equal(matched, matched.T)  # mirrored by construction
    np.testing.assert_array_equal(exposed, exposed.T)
    assert np.all(matched <= exposed + ATOL) and np.all(exposed <= bins + ATOL) and np.all(matched >= 0)
    assert not np.any(matched[2]) and not np.any(exposed[:, 2])  # evidence-free: exactly zero
    assert explained[0] == 0.0 and pair_exposed[0] == 0.0
    assert explained[1] <= pair_exposed[1] + ATOL


def test_exposure_adds_over_bin_ranges():
    """Values of a bin range are the sums of its pieces (the stacking sums pieces into units)."""
    rng = np.random.default_rng(4)
    n, bins, states = 4, 6, 3
    masses, _ = _masses(rng, n, bins, states)
    anchored = np.array([True, True, False])
    available = np.ones(n, bool)
    edges = np.ones((n, n), bool)
    trios = np.array([[0, 1, 2], [3, 0, 1]], dtype=np.int64)
    whole = exposure.expected_structure(masses, anchored, edges, trios, available)
    left = exposure.expected_structure(np.ascontiguousarray(masses[:, :2]), anchored, edges, trios, available)
    right = exposure.expected_structure(np.ascontiguousarray(masses[:, 2:]), anchored, edges, trios, available)
    for w, a, b in zip(whole, left, right):
        np.testing.assert_allclose(w, a + b, rtol=0, atol=ATOL)


def test_unanchored_states_are_never_identity_evidence():
    """Two samples that both carry only BACKGROUND (unanchored) are neither matched nor exposed."""
    n, bins, states = 2, 2, 3
    masses = np.zeros((n, bins, 6))
    masses[:, :, 5] = 1.0  # the (BACKGROUND, BACKGROUND) pair, last in upper-triangle order
    out = exposure.expected_structure(masses, np.array([True, True, False]), np.ones((2, 2), bool),
                                      np.empty((0, 3), np.int64), np.ones(n, bool))
    assert out[0][0, 1] == 0.0 and out[1][0, 1] == 0.0
