"""Independent one-region checks for sampled counts, identities and joint alternatives."""

from itertools import combinations, product
from math import comb

import numpy as np
import pytest

from haploom.parents import parent_support


def _check(actual, expected):
    # Allow rounding in the log reductions, far below the contrasts in these small examples.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


def _heterozygous(phased=False):
    # Gamete states in order 00, 11, 01, 10. A known 00|11 phase rules out 01|10.
    evidence = np.full((4, 4), -np.inf)
    evidence[0, 1] = evidence[1, 0] = 0
    if not phased:
        evidence[2, 3] = evidence[3, 2] = 0
    return evidence


def test_two_complementary_pairs_and_known_phase():
    # For a uniform missing gamete the likelihoods by count are 1/4, 1/4, 2/6.
    # Specifying phase halves all three, but changes which names have support.
    args = (np.eye(4), [0.25] * 4, [1, 1, 1], 0)
    unphased = parent_support(_heterozygous(), *args)
    _check(unphased.count_probability, [0.3, 0.3, 0.4])
    _check(unphased.single_probability, [0.075] * 4)
    _check(unphased.presence_probability, [0.275] * 4)
    # A product of the equal marginals would put 2/3 of the pair mass on impossible pairs.
    _check(unphased.pair_probability, [0, 0.2, 0, 0])

    phased = parent_support(_heterozygous(phased=True), *args)
    _check(phased.count_probability, [0.3, 0.3, 0.4])
    _check(phased.single_probability, [0.15, 0.15, 0, 0])
    _check(phased.presence_probability, [0.55, 0.55, 0, 0])
    _check(phased.pair_probability, [0, 0.4, 0, 0])


def test_prior_on_counts_does_not_multiply_by_the_number_of_identity_choices():
    args = (np.eye(4), [0.25] * 4, [8, 1, 1], 2)
    observed = parent_support(_heterozygous(), *args)
    _check(observed.count_probability, [24 / 31, 3 / 31, 4 / 31])
    _check(observed.pair_probability, [0, 0, 0, 2 / 31])

    missing = parent_support(np.zeros((4, 4)), *args)
    _check(missing.count_probability, [0.8, 0.1, 0.1])
    _check(missing.single_probability, [0.025] * 4)
    _check(missing.presence_probability, [0.075] * 4)
    _check(missing.pair_probability, [1 / 60, 1 / 60, 0, 1 / 60])


def test_indistinguishable_people_remain_distinct_candidates():
    # Adding a second 00 carrier gives three possible pairs, two with the 11 carrier.
    donors = np.eye(4)[[0, 1, 2, 3, 0]]
    result = parent_support(_heterozygous(), donors, [0.25] * 4, [0, 0, 1], 1)
    _check(result.presence_probability, [1 / 3, 2 / 3, 1 / 3, 1 / 3, 1 / 3])
    _check(result.pair_probability, [1 / 3, 0, 0, 0, 1 / 3])


@pytest.mark.parametrize("m", [128, 129, 257])
def test_unique_pair_among_tied_individual_donors(m):
    # All other candidates transmit 01. Only the first and last rows are complementary.
    donors = np.eye(4)[[0] + [2] * (m - 2) + [1]]
    result = parent_support(_heterozygous(), donors, [0.25] * 4, [0, 0, 1], m - 1)
    _check(result.pair_probability, [1] + [0] * (m - 1))
    _check(result.presence_probability, [1] + [0] * (m - 2) + [1])


def test_only_an_excluded_self_pair_has_large_likelihood():
    # The distinct pair remains possible even though its unscaled likelihood underflows.
    args = (np.eye(2), [0.5, 0.5], [0, 0, 1], 0)
    result = parent_support([[0, -1000], [-1000, -np.inf]], *args)
    _check(result.count_probability, [0, 0, 1])
    _check(result.pair_probability, [0, 1])
    _check(result.presence_probability, [1, 1])
    with pytest.raises(ValueError):
        parent_support([[0, -np.inf], [-np.inf, -np.inf]], *args)


def test_direct_enumeration_with_uncertain_gametes_and_relabelled_inputs():
    donors = np.array([[0.5, 0, 0.5], [0, 0.25, 0.75], [0.25, 0.5, 0.25], [1, 0, 0]])
    population = np.array([0.125, 0.25, 0.625])
    likelihood = np.array([[1, 7, 2], [7, 3, 8], [2, 8, 5]]) / 8
    prior = [2, 5, 3]
    # Enumerate each unordered set of sampled identities and both transmitted states.
    # Missing slots draw separately, even when the two draws have the same state.
    count, single, present, pairs = np.zeros(3), np.zeros(4), np.zeros(4), np.zeros((4, 4))
    for n in range(3):
        for people in combinations(range(4), n):
            left, right = [donors[i] for i in people] + [population] * (2 - n)
            mass = sum(left[a] * right[b] * likelihood[a, b] for a, b in product(range(3), repeat=2))
            mass *= prior[n] / comb(4, n)
            count[n] += mass
            for i in people:
                present[i] += mass
            if n == 1:
                single[people[0]] += mass
            if n == 2:
                i, j = people
                pairs[i, j] = pairs[j, i] = mass

    total = count.sum()
    for rows, states in [([0, 1, 2, 3], [0, 1, 2]), ([2, 0, 3, 1], [1, 2, 0])]:
        log_likelihood = np.log(likelihood[np.ix_(states, states)])
        for anchor, person in enumerate(rows):
            result = parent_support(log_likelihood, donors[rows][:, states], population[states], prior, anchor)
            _check(result.count_probability, count / total)
            _check(result.single_probability, single[rows] / total)
            _check(result.presence_probability, present[rows] / total)
            _check(result.pair_probability, pairs[person, rows] / total)


def test_unattainable_self_pairs_do_not_determine_the_log_scale():
    # Each donor can transmit just its own label. A population draw could
    # match it, but the count prior excludes both missing-parent cases.
    evidence = np.full((3, 3), -1e16)
    np.fill_diagonal(evidence, 0)
    result = parent_support(evidence, np.eye(3), [1, 1, 1], [0, 0, 1], 0)
    _check(result.presence_probability, [2 / 3] * 3)
    _check(result.pair_probability, [0, 1 / 3, 1 / 3])

    # States 0 and 1 can also be carried exclusively by the same donor.
    evidence[0, 1] = evidence[1, 0] = 0
    donors = [[1, 1, 0], [0, 0, 1], [0, 0, 1]]
    # Both carriers of 2 can transmit together, making (2,2) attainable.
    duplicate = parent_support(evidence, donors, [1, 1, 1], [0, 0, 1], 1)
    _check(duplicate.pair_probability, [0, 0, 1])
    evidence[2, 2] = -1e16
    tied = parent_support(evidence, donors, [1, 1, 1], [0, 0, 1], 1)
    _check(tied.pair_probability, [1 / 3, 0, 1 / 3])
