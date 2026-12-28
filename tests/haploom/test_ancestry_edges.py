"""Numerical and representation boundaries for conditional ancestry."""

import math

import numpy as np
import pytest

from haploom.ancestry import paint

# Far above log contraction roundoff, far below the controlled contrasts.
TOL = dict(rtol=1e-9, atol=1e-10)
NEG = -math.inf


def test_individually_invisible_pairs_must_contribute_to_a_representable_dosage():
    log = np.array([[[0., -746., -746.]]])
    expected = np.exp([0., -746 + math.log(58), -746 + math.log(841)])
    for rows, w in (([[0], [1]], [1, 29]), ([[0]] + [[1]] * 29, np.ones(30))):
        result = paint(rows, [], log, w, 1, sites=[0])
        p = result.genotype_probability[0, 0]
        assert np.all(p > 0)
        # The final subnormal bins have coarse spacing. Check support
        # separately and allow one output unit plus normal relative drift.
        np.testing.assert_allclose(p, expected, **TOL)
        np.testing.assert_allclose(p[1:] / expected[1:], 1, rtol=.1, atol=1e-10)


@pytest.mark.parametrize("gaps", [np.zeros(4), [0, 0, 2, 0]])
def test_large_common_offsets_do_not_swallow_a_real_log_contrast(gaps):
    a, b = 2.**108, 2.**53
    logs = [[-a]*3, [-b]*3, [-1, NEG, 0], [a]*3, [b]*3]
    for flank in (1, -1):
        out = paint([[0]*5, [1]*5], gaps[::flank], [logs[::flank]], [1, 1], 1)
        p = 1 / (1 + math.exp(1))
        np.testing.assert_allclose(out.log_likelihood, [math.log((1 + math.exp(-1))/4)], **TOL)
        np.testing.assert_allclose(out.genotype_probability[0, 2], [p, 0, 1-p], **TOL)


def test_balanced_tract_penalties_across_multiple_scales():
    a, b = 2.**108, 2.**53
    log = [[-a, NEG, 0], [0, NEG, -a], [-b, NEG, 0], [0, NEG, -b], [-1, NEG, 0]]
    out = paint([[0]*5, [1]*5], np.zeros(4), [log], [1, 1], 1)
    np.testing.assert_allclose(out.genotype_probability[0, :, 0], 1/(1+math.exp(1)), **TOL)
    np.testing.assert_array_equal(out.redraw_probability > 0, [[False]*4])


@pytest.mark.parametrize("rate", [1e-200, 2.0])
def test_double_redraw_preserves_support_if_product_is_below_float_range(rate):
    d = 1e-200
    qlog = math.log(rate) + math.log(d)  # q ≈ rd up to relative error below 1e−199.
    out = paint([[0, 0], [1, 1]], [d], [[[0, NEG, NEG], [NEG, NEG, 0]]], [1, 1], rate)
    np.testing.assert_allclose(out.log_likelihood, [2*qlog - math.log(16)], **TOL)
    np.testing.assert_allclose(out.redraw_probability, [[1]], **TOL)


def test_retention_when_redraw_probability_rounds_to_one():
    x = math.exp(-40)
    forced = [[[0, NEG, NEG], [0, NEG, NEG]]]
    out = paint([[0, 0], [1, 1]], [1], forced, [x, 1], 40)
    np.testing.assert_allclose(out.log_likelihood, [2 * math.log(2*x*x/(1+x)**2)], **TOL)
    np.testing.assert_allclose(out.redraw_probability, [[(1-x)/2]], **TOL)


def test_neutral_site_replay_preserves_endpoints_and_splits_events():
    q = [math.log(1.25), math.log(2)]
    forced = [[0, NEG, NEG], [0, 0, 0], [NEG, NEG, 0]]
    out = paint([[0]*3, [1]*3], q, [forced], [1, 1], 1, sites=[1])
    np.testing.assert_allclose(out.log_likelihood, [math.log(.0225)], **TOL)
    np.testing.assert_allclose(out.pair_probability[0, 0], np.array([[9, 3], [3, 1]]) / 16, **TOL)
    np.testing.assert_allclose(out.redraw_probability, [[1/3, 5/6]], **TOL)


def test_combined_redraw_channels_can_have_representable_mass():
    x = 372.8
    h = math.exp(-x)
    pair = [[0, NEG, NEG], [math.log(4)-x, NEG, 0]]
    result = paint([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 1]], [0, h, 0],
                   [pair + pair], [1, 1, 2*h], 1)
    # Either one particular copy or both could have redrawn. Each route
    # alone rounds to zero, but 2 exp(-2x) rounds to a positive binary64.
    assert result.redraw_probability[0, 1] > 0


def test_extreme_unreachable_genotype_leaves_the_same_chain_across_windows():
    length = 28
    rng = np.random.default_rng(2004)
    panel = rng.integers(2, size=(5, length), dtype=np.int8)
    special = [0, 2, 3, 5, 10, 14, 27]
    panel[:, special] = 0
    likelihood = rng.uniform(-4, 0, (3, length, 3))
    gaps = np.linspace(0.001, 0.1, length-1)
    query = np.arange(length)
    prior = [1, 2, 3, 4, 5]
    reference = paint(panel, gaps, likelihood, prior, 3, sites=query)
    likelihood[:, special, 2] = -1200
    mixed = paint(panel, gaps, likelihood, prior, 3, sites=query)
    for name, expected in vars(reference).items():
        value = getattr(mixed, name)
        np.testing.assert_allclose(value, expected, **TOL)
        if name != "log_likelihood":
            np.testing.assert_array_equal(value > 0, expected > 0)
