"""Closed-form checks for rare redraws and long diploid chains."""

from math import exp, log

import numpy as np
import pytest

from haploom.continuity import compare_paths, path_log_likelihood


def _check(observed, expected):
    # Allow rounding over thousands of gaps while resolving the panel odds.
    np.testing.assert_allclose(observed, expected, rtol=1e-9, atol=1e-10, equal_nan=False)


@pytest.mark.parametrize("q", [0.0, 1e-200, 1.0])
def test_two_required_redraws_distinguish_tiny_from_impossible_support(q):
    left = np.array([[[0.0, -np.inf], [-np.inf, -np.inf]]])
    blocks = [left, left[:, ::-1, ::-1]]  # Both copies must go from row 0 to row 1.
    pair = [[0, 0], [1, 1]]
    panels = [pair, pair + [[1, 1]], [[0, 0]], [[0, 1], [1, 0]]]
    prior = [1, 2, 3, 0]
    observed = path_log_likelihood(blocks, pair, [q])
    if q == 0:
        assert np.isneginf(observed[0])
        with pytest.raises(ValueError):
            compare_paths(blocks, panels, [q], prior)
        return

    # One copy contributes q/4 or 2q/9. Squaring in probability space
    # would lose both hypotheses at tiny q. The last panel can stay put.
    first, second = 2 * log(q) + np.log([1 / 16, 4 / 81])
    _check(observed, [first])
    result = compare_paths(blocks, panels, [q], prior)
    _check(result.panel_log_likelihood[:2], [first, second])
    assert result.panel_log_likelihood[2] is None
    _check(result.panel_log_likelihood[3], 2 * log((1 - q / 2) / 2))
    _check(result.panel_probability, [81 / 209, 128 / 209, 0, 0])


def test_uninformative_tract_preserves_endpoint_odds_and_slot_multiplicity():
    gaps = 1024
    q = 1 / gaps
    left = np.full((2, 3, 3), -np.inf)
    left[:, 0, 0] = 0
    right = np.full_like(left, -np.inf)
    right[0, 0, 0] = right[1, 0, 1] = right[1, 1, 0] = 0
    blocks = [left] + [np.zeros((2, 1, 1))] * (gaps - 1) + [right]
    reset = np.full(gaps, q)
    paths = np.zeros((3, gaps + 1), dtype=int)
    paths[:, 0] = paths[:, -1] = np.arange(3)
    crossed = paths.copy()
    crossed[:, -1] = [1, 0, 2]

    # Conditional on at least one redraw the endpoint is uniform. Starting
    # on 00 costs 1/9. The right heterozygote admits two orders in either panel.
    keep = (1 - q) ** gaps
    other = (1 - keep) / 3
    same = keep + other
    het = 2 * same * other / 9
    _check(path_log_likelihood(blocks, paths, reset), np.log([same**2 / 9, het]))
    panels = [paths, crossed, np.repeat(paths, 2, axis=0)]
    result = compare_paths(blocks, panels, reset, [1, 4, 3])
    factors = np.array([same, other, same]) ** 2
    _check(result.panel_log_likelihood, np.log(factors * het / 9))
    weights = factors * [1, 4, 3]
    _check(result.panel_probability, weights / weights.sum())


def test_unreachable_heterozygote_cannot_shift_odds_on_a_plateau():
    # The first observation fixes both slots. Each panel has one history.
    # The common per-block peak at the heterozygote is never attainable.
    repeats = 2048
    first = np.array([[[0.0, -np.inf], [-np.inf, -np.inf]]])
    evidence = np.array([[[-128.0, 0.0], [0.0, -128.0 + 0.0005]]])
    straight = np.tile([[0], [1]], (1, repeats + 1))
    swapped = straight.copy()
    swapped[:, 1:] = [[1], [0]]
    result = compare_paths([first] + [evidence] * repeats, [straight, swapped], np.zeros(repeats), [1, 1])

    # Use the actual supplied difference so input rounding cancels.
    odds = exp(repeats * (evidence[0, 1, 1] - evidence[0, 0, 0]))
    _check(result.panel_probability, [1 / (1 + odds), odds / (1 + odds)])
