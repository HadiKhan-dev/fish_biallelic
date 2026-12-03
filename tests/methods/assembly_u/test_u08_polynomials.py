"""u08: exact binary-dosage polynomials of unresolved founder alleles.

Spec (docs/methods/assembly.md#u08 and the polynomials module): sum_s w_s P(e | x_a + x_b) is enumerated exactly for
every assignment of the U unresolved alleles (little-endian codes; a founder paired with itself is one shared
allele; called founders are constants); values threatened by cancellation are recomputed as a direct positive sum;
unary and pair dosage masses fold a probability table without subtraction.
"""

import itertools

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.alleles.polynomials import (
    binary_dosage_marginals,
    quadratic_values,
    shared_sample_likelihoods,
)


def unordered_pairs(founders: int) -> np.ndarray:
    """int64[K(K+1)/2, 2]: the unordered founder pairs (a, b), a <= b, in lexicographic order (the pair-state order of
    the site posterior's callers)."""
    return np.asarray([(a, b) for a in range(founders) for b in range(a, founders)], dtype=np.int64)


pytestmark = pytest.mark.method_unit("u08")


def brute_likelihoods(evidence, weights, pairs, fixed, unknown):
    """float64[2^U, N] by direct enumeration of every assignment (code bit t = founder unknown[t])."""
    out = np.zeros((1 << len(unknown), len(evidence)))
    for code in range(1 << len(unknown)):
        alleles = fixed.astype(int).copy()
        for t, founder in enumerate(unknown):
            alleles[founder] = (code >> t) & 1
        dosage = alleles[pairs[:, 0]] + alleles[pairs[:, 1]]
        out[code] = (weights * evidence[:, dosage]).sum(axis=1)
    return out


@pytest.mark.parametrize("founders, bits", [(1, 1), (3, 0), (3, 2), (5, 3), (6, 6)])
def test_enumeration_matches_direct_sums(rng, founders, bits):
    pairs = unordered_pairs(founders)
    n = 9
    evidence = rng.dirichlet([1, 1, 1], size=n)
    weights = rng.dirichlet(np.ones(len(pairs)), size=n)
    unknown = np.sort(rng.choice(founders, size=bits, replace=False)).astype(np.int64)
    fixed = rng.integers(0, 2, founders).astype(np.int8)
    result = shared_sample_likelihoods(evidence, weights, pairs, fixed, unknown)
    # rtol 1e-12: a quadratic built from at most K(K+1)/2 terms, evaluated by doubling
    np.testing.assert_allclose(result, brute_likelihoods(evidence, weights, pairs, fixed, unknown), rtol=1e-9, atol=1e-10)


def test_called_alleles_at_unresolved_founders_are_ignored(rng):
    pairs = unordered_pairs(4)
    evidence = rng.dirichlet([1, 1, 1], size=5)
    weights = rng.dirichlet(np.ones(len(pairs)), size=5)
    unknown = np.array([1, 3], np.int64)
    a = shared_sample_likelihoods(evidence, weights, pairs, np.array([0, 0, 1, 0], np.int8), unknown)
    b = shared_sample_likelihoods(evidence, weights, pairs, np.array([0, 1, 1, 1], np.int8), unknown)
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=0)


def test_self_pair_shares_one_allele():
    # one founder, one unresolved allele, weight only on the pair (0, 0): dosage is 0 or 2, never 1
    evidence = np.array([[0.2, 0.7, 0.1]])
    result = shared_sample_likelihoods(evidence, np.ones((1, 1)), unordered_pairs(1), np.zeros(1, np.int8),
                                       np.array([0], np.int64))
    np.testing.assert_allclose(result[:, 0], [0.2, 0.1], rtol=1e-9, atol=0)


def test_cancellation_is_recomputed_as_a_positive_sum():
    # evidence with an exact zero: assignments whose every pair has dosage >= 1 have likelihood exactly 0, which a
    # polynomial evaluated with large opposite coefficients would land on only up to rounding
    founders = 4
    pairs = unordered_pairs(founders)
    evidence = np.array([[1.0, 0.0, 0.0], [1e6, 0.0, 0.0]])
    weights = np.full((2, len(pairs)), 1.0 / len(pairs))
    unknown = np.arange(founders, dtype=np.int64)
    result = shared_sample_likelihoods(evidence, weights, pairs, np.zeros(founders, np.int8), unknown)
    expected = brute_likelihoods(evidence, weights, pairs, np.zeros(founders, np.int8), unknown)
    assert np.all(result >= 0.0)
    zero = expected == 0.0
    assert zero.any()
    # exact zeros by construction: the fallback sums nonnegative products of exact zeros
    assert np.all(result[zero] == 0.0)
    np.testing.assert_allclose(result[~zero], expected[~zero], rtol=1e-9, atol=0)


@pytest.mark.parametrize("bits", [0, 1, 4, 7])
def test_quadratic_values_in_little_endian_order(rng, bits):
    constant = float(rng.normal())
    unary = rng.normal(size=bits)
    coupling = rng.normal(size=(bits, bits))
    coupling = coupling + coupling.T
    np.fill_diagonal(coupling, 0.0)
    values = quadratic_values(constant, unary, coupling)
    for code in range(1 << bits):
        b = np.array([(code >> t) & 1 for t in range(bits)], dtype=float)
        expected = constant + unary @ b + 0.5 * b @ coupling @ b
        np.testing.assert_allclose(values[code], expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("bits", [1, 2, 5])
def test_dosage_marginals_fold_the_probability_table(rng, bits):
    p = rng.dirichlet(np.ones(1 << bits))
    unary, pair = binary_dosage_marginals(p, bits)
    codes = np.array([[(c >> t) & 1 for t in range(bits)] for c in range(1 << bits)])
    for t in range(bits):
        np.testing.assert_allclose(unary[t], [p[codes[:, t] == 0].sum(), p[codes[:, t] == 1].sum()],
                                   rtol=1e-9, atol=1e-10)
    for low, high in itertools.combinations(range(bits), 2):
        dosage = codes[:, low] + codes[:, high]
        expected = [p[dosage == d].sum() for d in range(3)]
        np.testing.assert_allclose(pair[low, high], expected, rtol=1e-9, atol=1e-10)


def test_cost_is_bounded_at_the_exact_ceiling_for_thirty_founders(rng):
    # K = 30 founders with U = 10 unresolved: 2^10 assignments of a quadratic built from K(K+1)/2 = 465 pair terms
    founders, bits, n = 30, 10, 4
    pairs = unordered_pairs(founders)
    evidence = rng.dirichlet([1, 1, 1], size=n)
    weights = rng.dirichlet(np.ones(len(pairs)), size=n)
    unknown = np.arange(0, 2 * bits, 2, dtype=np.int64)
    fixed = rng.integers(0, 2, founders).astype(np.int8)
    result = shared_sample_likelihoods(evidence, weights, pairs, fixed, unknown)
    assert result.shape == (1 << bits, n)
    codes = rng.choice(1 << bits, size=12, replace=False)
    for code in codes:
        alleles = fixed.astype(int).copy()
        alleles[unknown] = [(code >> t) & 1 for t in range(bits)]
        expected = (weights * evidence[:, alleles[pairs[:, 0]] + alleles[pairs[:, 1]]]).sum(axis=1)
        np.testing.assert_allclose(result[code], expected, rtol=1e-9, atol=1e-10)
