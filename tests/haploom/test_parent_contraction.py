"""Hand-derived one-region posteriors for rare and missing contributors."""

from math import log

import numpy as np
import pytest

from haploom.parents import parent_support


def _check(result, total, *, counts, singles, present, pairs):
    for actual, weights in (
        (result.count_probability, counts),
        (result.single_probability, singles),
        (result.presence_probability, present),
        (result.pair_probability, pairs),
    ):
        expected = np.asarray(weights) / total
        # Zeros denote impossible events by construction. Compare positive
        # probabilities on their own scale, allowing log-reduction rounding
        # well below the near-tie margin even for a pair rarer than 1e-180.
        assert np.all(actual >= 0)
        positive = expected > 0
        np.testing.assert_array_equal(actual > 0, positive)
        np.testing.assert_allclose(actual[positive] / expected[positive], 1, rtol=1e-9, atol=1e-10)


def test_excluding_the_dominant_carrier_keeps_both_rare_partners():
    # Both copies must be state 0. Subtracting B from the column total
    # loses A and C. Multiplying their probabilities directly loses AC.
    t = 2.0**-600
    donors = [[t, 1], [1, 0], [3 * t, 1], [0, 1]]
    evidence = [[0, -np.inf], [-np.inf, -np.inf]]
    result = parent_support(evidence, donors, [0, 1], [0, 0, 1], anchor=0)

    # Divide AB, AC and BC by the common factor t / ((1 + t)(1 + 3t)).
    ab, ac, bc = 1 + 3 * t, 3 * t, 3 + 3 * t
    total = ab + ac + bc
    _check(result, total, counts=[0, 0, total], singles=[0] * 4,
           present=[ab + ac, ab + bc, ac + bc, 0], pairs=[0, ab, ac, 0])


@pytest.mark.parametrize("tiny", [0.0, 2.0**-600])
def test_two_rare_transmissions_with_missing_parents(tiny):
    # Observe exactly one 0 and one 1. Every compatible draw has probability
    # below binary64 range after normalization, unless impossible altogether.
    h = 2.0**600
    donors = [[4 * tiny, 0, h], [0, 4 * tiny, h], [2 * tiny, 2 * tiny, h], [0, 0, h]]
    evidence = np.full((3, 3), -np.inf)
    evidence[0, 1] = evidence[1, 0] = 0
    args = evidence, donors, [tiny, 3 * tiny, h], [1, 4, 6], 0
    if not tiny:
        with pytest.raises(ValueError):
            parent_support(*args)
        return

    # Each identity set has equal prior. Cancel (tiny / (h + 4*tiny))².
    # Two missing draws give 1×3 + 3×1. AB, AC and BC give 16, 8 and 8.
    _check(parent_support(*args), 62, counts=[6, 24, 32], singles=[12, 4, 8, 0],
           present=[36, 28, 24, 0], pairs=[0, 16, 8, 0])


def test_duplicate_predictive_laws_on_read_only_reversed_state_axes():
    # A, B and the population have the same law on radically different
    # scales. The sum of A's raw weights overflows. B's are subnormal.
    donors = np.array([[1, 3], [1, 3], [3, 1], [2, 2]], dtype=float)
    donors[0] *= 2.0**1022
    donors[1] *= 2.0**-1074
    evidence = np.log([[2, 1], [1, 5]])
    args = evidence[::-1, ::-1], donors[:, ::-1], np.array([1., 3.])[::-1]
    for view in args:
        view.setflags(write=False)
    result = parent_support(*args, [3, 8, 6], anchor=0)

    # In units of 1/16, missing × missing gives 53, singles give
    # 53,53,31,42 and AB,AC,AD,BC,BD,CD give 53,31,42,31,42,30.
    # Prior weight per set is 3, 2 or 1 for counts 0, 1 or 2.
    _check(result, 746, counts=[159, 358, 229], singles=[106, 106, 62, 84],
           present=[232, 232, 154, 198], pairs=[0, 53, 31, 42])


@pytest.mark.parametrize("odds", [0, 1, 1 + 2.0**-20])
def test_extreme_prior_offset_by_the_likelihood_of_two_sampled_parents(odds):
    # The peak requires exactly one missing parent, forbidden by the prior.
    # With two missing parents likelihood is 1. With none it is 2^-1200,
    # cancelling the scale difference between the two prior weights.
    both = -1200 * log(2)
    evidence = [[-np.inf, both, 1e16], [both, -np.inf, -np.inf], [1e16, -np.inf, 0]]
    prior = [odds * 2.0**-600, 0, 2.0**600]
    result = parent_support(evidence, [[1, 0, 0], [0, 1, 0]], [0, 0, 1], prior, anchor=1)
    _check(result, odds + 1, counts=[odds, 0, 1], singles=[0, 0],
           present=[1, 1], pairs=[1, 0])
