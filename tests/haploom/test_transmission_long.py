"""Closed-form endpoint and panel probabilities for long synthetic meioses."""

from math import log

import numpy as np
import pytest

from haploom import transmission

# Allow accumulated log and transition rounding, far below the contrasts in these fixtures.
TOL = {"rtol": 1e-9, "atol": 1e-10}


@pytest.mark.parametrize(("exponent", "recode"), [(0, False), (-900, False), (-900, True)])
def test_long_neutral_interior_preserves_joint_panel_odds(exponent, recode):
    # Independent Poisson gaps sum to log(2)/2 Morgans, so odd parity has probability 1/4.
    gaps = np.arange(4096, dtype=float) % 4
    gaps *= log(2) / (2 * gaps.sum())
    sites = gaps.size + 1
    panels = np.zeros((2, 2, sites), dtype=np.int8)
    panels[:, 1] = 1
    panels[1, :, -1] ^= 1
    prior = np.array([3, 2])
    evidence = np.ones((3, sites, 2))
    evidence[:2, 0] = (1, 0)
    evidence[:2, -1] = ((2, 1), (1, 3))
    evidence = np.ldexp(evidence, exponent)

    if recode:
        # Swap alleles at the right flank, exchange homologues and reverse both input orders.
        panels[:, :, -1] ^= 1
        evidence[:, -1] = evidence[:, -1, ::-1].copy()
        panels, prior, evidence = panels[::-1, ::-1], prior[::-1], evidence[::-1]

    result = transmission(panels, gaps, evidence, prior)
    order = slice(None, None, -1 if recode else 1)
    # In eighths, the two informative gametes contribute (7,6) or (5,10).
    # Their changed masses are (1,3) or (2,1). The neutral gamete contributes one.
    # Remove the common scale to check the remaining evidence to a few ulps at |log L| ~ 8e6.
    shift = 3 * sites * exponent * log(2)
    centered = np.asarray(result.panel_log_likelihood)[order] - shift
    np.testing.assert_allclose(centered, [log(42 / 64), log(50 / 64)], rtol=1e-9, atol=5e-9)
    np.testing.assert_allclose(result.panel_probability[order], [126 / 226, 100 / 226], **TOL)
    conditional = np.asarray(result.conditional_change)[order, order]
    np.testing.assert_allclose(conditional, [[1 / 7, 1 / 2, 1 / 4], [2 / 5, 1 / 10, 1 / 4]], **TOL)
    np.testing.assert_allclose(result.change_probability[order], [58 / 226, 73 / 226, 1 / 4], **TOL)


def test_reversed_plateau_tracts_restore_both_starting_copies():
    # Each row has n ones on the plateau. In panel 0 one copy falls behind by 2**-n before
    # recovering. In panel 1 the same factors alternate and neither copy is lost.
    n = 2048
    panels = np.zeros((2, 2, 2 * n + 1), dtype=np.int8)
    panels[0, 0, n:-1] = 1
    panels[1, 0, 1:-1:2] = 1
    panels[:, 1] = 1 - panels[:, 0]
    evidence = np.full((1, 2 * n + 1, 2), (1, 0.5))
    evidence[0, -1] = (1, 0)
    gaps = np.zeros(2 * n)
    gaps[-1] = log(2) / 2
    result = transmission(panels, gaps, evidence, np.ones(2))

    # A fair copy at the end of the plateau matches the forced last allele
    # half the time. The final gap still changes copy with probability 1/4.
    np.testing.assert_allclose(result.panel_log_likelihood, [-(n + 1) * log(2)] * 2, **TOL)
    np.testing.assert_allclose(result.panel_probability, [0.5, 0.5], **TOL)
    np.testing.assert_allclose(result.conditional_change, [[0.25], [0.25]], **TOL)
    np.testing.assert_allclose(result.change_probability, [0.25], **TOL)


def test_rare_forced_change_with_zero_prior_and_impossible_alternatives():
    n = 2048
    panels = np.zeros((3, 2, n + 3), dtype=np.int8)
    panels[:, 1] = 1
    panels[1, :, -2:] ^= 1
    panels[2, :, -1] ^= 1
    gaps = np.zeros(n + 2)
    gaps[0] = log(2) / 2
    evidence = np.ones((2, n + 3, 2))
    evidence[1, 0] = (1, 0)
    evidence[1, 1:-2, 1] = 0.5
    evidence[1, -2:] = (0, 1)
    result = transmission(panels, gaps, evidence, np.array([1, 0, 1]))

    # Only the first gap allows a change. The last two observations force
    # copy 1 (mass 1/2 * 1/4 * 2**-n), copy 0 (mass 3/8), or contradictory copies.
    assert result.panel_log_likelihood[2] is None
    assert result.conditional_change[2] == (None, None)
    np.testing.assert_allclose(result.panel_log_likelihood[:2], [-(n + 3) * log(2), log(3 / 8)], **TOL)
    np.testing.assert_allclose(result.panel_probability, [1, 0, 0], **TOL)
    np.testing.assert_allclose(result.conditional_change[:2], [[0.25, 1], [0.25, 0]], **TOL)
    np.testing.assert_allclose(result.change_probability, [0.25, 1], **TOL)


def test_same_surviving_path_preserves_a_small_panel_preference():
    n = 50_000
    panels = np.ones((2, 2, n + 1), dtype=np.int8)
    panels[0, 0] = 0
    panels[1, 0, -1] = 0
    evidence = np.full((1, n + 1, 2), (1, 2.0**-900))
    evidence[0, -1] = (0, 1)
    result = transmission(panels, np.zeros(n), evidence, np.array([1.00001, 1]))

    # Both panels must transmit the all-one row unchanged. The eliminated
    # competitor differs between panels but cannot affect their relative odds.
    assert result.panel_probability[0] > result.panel_probability[1]
    np.testing.assert_allclose(result.panel_probability, [100001 / 200001, 100000 / 200001], **TOL)
    np.testing.assert_allclose(result.panel_log_likelihood, [-(900 * n + 1) * log(2)] * 2, **TOL)
    np.testing.assert_allclose(result.conditional_change, [[0], [0]], **TOL)
    np.testing.assert_allclose(result.change_probability, [0], **TOL)


def test_unequal_tract_lengths_cancel_in_the_endpoint_odds():
    n = 20_000
    panels = np.zeros((1, 2, 3 * n + 1), dtype=np.int8)
    panels[0, 1] = 1
    gaps = np.zeros(3 * n)
    gaps[0] = log(1.25) / 2
    evidence = np.empty((1, 3 * n + 1, 2))
    evidence[0, 0] = (1, 0)
    evidence[0, 1:n + 1] = (1, 2.0**-900)
    evidence[0, n + 1:] = (2.0**-450, 1)
    result = transmission(panels, gaps, evidence, np.ones(1))

    # Switching pays n factors of 2**-900 and staying pays 2n of 2**-450.
    # The common penalty leaves the first gap's odds of 1 to 9 unchanged.
    np.testing.assert_allclose(result.panel_log_likelihood, [-(900 * n + 1) * log(2)], **TOL)
    np.testing.assert_allclose(result.panel_probability, [1], **TOL)
    np.testing.assert_allclose(result.conditional_change, [[0.1]], **TOL)
    np.testing.assert_allclose(result.change_probability, [0.1], **TOL)
