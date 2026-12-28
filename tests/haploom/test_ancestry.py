"""Exact synthetic checks for diploid ancestry conditional on a supplied panel."""

from itertools import product
from math import log

import numpy as np
import pytest

from haploom.ancestry import paint


def _log(likelihood):
    with np.errstate(divide="ignore"):  # Zero likelihood excludes the genotype.
        return np.log(np.asarray(likelihood, dtype=np.float64))


def _check(observed, expected):
    # Allow roundoff in log sums and normalization, well below the contrasts here.
    np.testing.assert_allclose(observed, expected, rtol=1e-9, atol=1e-10, equal_nan=False)


def _probabilities(observed, expected):
    _check(observed, expected)
    # Every nonzero mass in these tiny examples is far above underflow.
    assert np.all(observed >= 0)
    np.testing.assert_array_equal(observed > 0, np.asarray(expected) > 0)


def _histories(prior, redraw):
    """Branch a single copy explicitly, including redraws onto the current row."""
    histories = [((row,), (), p) for row, p in enumerate(prior)]
    for q in redraw:  # Each prefix determines the retained row on the next interval.
        extended = []
        for rows, events, mass in histories:
            extended.append((rows + (rows[-1],), events + (False,), mass * (1 - q)))
            if q:
                for row, p in enumerate(prior):
                    extended.append((rows + (row,), events + (True,), mass * q * p))
        histories = extended
    return histories


def _enumerate(panel, likelihood, prior, redraw):
    """Sum the 48² ordered pairs of complete histories, keeping first-copy events."""
    n, length, _ = likelihood.shape
    sites = np.arange(length)
    total = np.zeros(n)
    genotype = np.zeros((n, length, 3))
    pair = np.zeros((n, length, len(panel), len(panel)))
    event = np.zeros((n, length - 1))
    for (a, hits, pa), (b, _, pb) in product(_histories(prior, redraw), repeat=2):
        dosage = panel[a, sites] + panel[b, sites]
        mass = pa * pb * likelihood[:, sites, dosage].prod(axis=1)
        total += mass
        genotype[:, sites, dosage] += mass[:, None]
        pair[:, sites, a, b] += mass[:, None]
        event += mass[:, None] * hits
    return _log(total), genotype / total[:, None, None], pair / total[:, None, None, None], event / total[:, None]


def test_unequal_row_masses_and_two_informative_flanks_match_full_histories():
    panel = np.array([[0, 0, 1, 1], [1, 0, 0, 0], [1, 1, 0, 1]])
    likelihood = np.array([
        [[3, 1, 7], [0, 3, 2], [0, 4, 1], [3, 4, 2]],
        [[4, 2, 1], [1, 1, 1], [1, 2, 4], [0, 3, 1]],
    ])
    # Choose dyadic probabilities directly. All unnormalized products and sums
    # with these small integer likelihoods are representable in binary64.
    evidence, genotype, pair, event = _enumerate(panel, likelihood, (1 / 8, 2 / 8, 5 / 8), (1 / 4, 0, 1 / 2))
    gaps = np.array([log(4 / 3), 0, log(2)]) / 2.5
    result = paint(panel, gaps, _log(likelihood), np.array([1.0, 2.0, 5.0]), 2.5, sites=(0, 1, 2, 3))
    _check(result.log_likelihood, evidence)
    _probabilities(result.genotype_probability, genotype)
    _probabilities(result.pair_probability, pair)
    _probabilities(result.redraw_probability, event)
    _check(result.genotype_probability.sum(axis=-1), 1)
    _check(result.pair_probability.sum(axis=(-2, -1)), 1)
    _check(result.pair_probability, result.pair_probability.swapaxes(-1, -2))
    # Exchangeability makes twice one copy's ALT probability the expected dosage.
    _check(result.genotype_probability @ [0, 1, 2], 2 * (result.pair_probability.sum(axis=-1) * panel.T).sum(axis=-1))


def test_redraw_posterior_distinguishes_change_retention_and_redrawing_the_same_row():
    panel = np.array([[0, 0], [1, 1]])
    forced = np.eye(3)[[[0, 2], [0, 0], [0, 1]]]
    result = paint(panel, np.array([log(1.25) / 2]), _log(forced), np.ones(2), 2.0, sites=(1,))
    # Start 00 with mass 1/4. Each copy changes with probability 1/10.
    # Given no change it redrew with probability (1/10)/(9/10) = 1/9.
    # Given a final heterozygote either copy was the changer with equal odds.
    _check(result.log_likelihood, _log([1 / 400, 81 / 400, 18 / 400]))
    _probabilities(result.redraw_probability, [[1], [1 / 9], [5 / 9]])
    _probabilities(result.genotype_probability, forced)
    _probabilities(result.pair_probability[:, 0], [
        [[0, 0], [0, 1]], [[1, 0], [0, 0]], [[0, 0.5], [0.5, 0]],
    ])


@pytest.mark.parametrize("distance, rate", [(0.0, 2.0), (0.25, 0.0)])
def test_opposite_homozygotes_on_constant_rows_require_positive_redraw_mass(distance, rate):
    panel = np.array([[0, 0], [1, 1]])
    with pytest.raises(ValueError):
        paint(panel, np.array([distance]), _log([[[1, 0, 0], [0, 0, 1]]]), np.ones(2), rate)


def test_shared_allele_preserves_alternative_rows_and_their_distinct_continuations():
    panel = np.array([[0, 0, 0], [0, 0, 1], [1, 0, 1]])
    logs = _log([[[1, 0, 0], [1, 1, 1], [1, 1, 1]], [[1, 0, 0], [1, 1, 1], [0, 1, 0]]])
    result = paint(panel, np.zeros(2), logs, np.array([1.0, 2.0, 5.0]), 2.0, sites=(1,))
    # The first marker excludes row 2. On this plateau the two remaining
    # rows have 1:2 odds until the final heterozygote requires one of each.
    _check(result.log_likelihood, _log([9 / 64, 4 / 64]))
    _probabilities(result.pair_probability[:, 0], [
        [[1 / 9, 2 / 9, 0], [2 / 9, 4 / 9, 0], [0, 0, 0]],
        [[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]],
    ])
    _probabilities(result.genotype_probability[:, 2], [[1 / 9, 4 / 9, 4 / 9], [0, 1, 0]])
    _probabilities(result.redraw_probability, np.zeros((2, 2)))


def test_a_single_row_can_redraw_despite_having_no_alternative():
    result = paint(np.array([[1, 0]]), np.array([log(2) / 3]), _log([[[5, 2, 3], [7, 2, 4]]]), np.ones(1), 3.0)
    _check(result.log_likelihood, [log(21)])
    _probabilities(result.redraw_probability, [[0.5]])
