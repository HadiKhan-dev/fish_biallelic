"""Numerical and input boundaries of the conditional path comparison."""

import math
from fractions import Fraction

import numpy as np
import pytest

from haploom.continuity import compare_paths, path_log_likelihood


@pytest.mark.parametrize("reverse", [False, True])
def test_two_plateau_orders_have_identical_mass_when_only_one_state_can_survive(reverse):
    first = np.array([[[0.0, -np.inf], [-np.inf, -np.inf]]])
    block = np.array([[[-700.0, 0.0], [0.0, -0.1]]])
    # Slot 0 stays fixed. Both arrangements visit each supported homozygote
    # 512 times, in opposite order. The heterozygote peak is unreachable.
    order = np.repeat([0, 1], 512)
    panels = [np.array([np.r_[0, x], np.r_[1, 1 - x]]) for x in (order, order[::-1])]
    data = [first] + [block] * 1024
    if reverse:
        # The state with the highest weight is only excluded at the far end.
        data.reverse()
        panels = [p[:, ::-1] for p in panels]
    ans = compare_paths(data, panels, np.zeros(1024), [1, 1])
    # Test the odds directly. A relative test on the large log scores can hide drift.
    assert ans.panel_probability == pytest.approx((0.5, 0.5), rel=1e-9, abs=1e-10)


def test_common_low_part_of_large_joint_log_cannot_mask_prior_odds():
    data = np.array([[[-1e32]], [[-1e16]]])
    ans = compare_paths([data], [[[0]], [[0]]], [], [3, 1])
    # Identical likelihoods for both samples. Allow log and exp rounding.
    assert ans.panel_probability == pytest.approx((0.75, 0.25), rel=1e-9, abs=1e-10)


def test_large_integer_weights_retain_their_ratio():
    ans = compare_paths([[[[0]]]], [[[0]], [[0]]], [], [3 * 10**24, 10**24])
    # Integer and exponential spellings of these masses give the same
    # odds up to rounding on conversion and logarithms.
    assert ans.panel_probability == pytest.approx((0.75, 0.25), rel=1e-9, abs=1e-10)


def test_best_state_can_be_carried_in_the_rounding_residual():
    offset = np.full((1, 2, 2), 1e19)
    left = np.array([[[720.0, -np.inf], [-np.inf, 0.0]]])
    right = np.array([[[0.0, -np.inf], [-np.inf, 1.0]]])
    blocks = [offset, left, -offset, right]
    paths = np.repeat([[0], [1]], 4, axis=1)
    # Both huge common terms cancel. The surviving paths have log weights
    # 720 and 1 before the uniform prior. Allow rounding on the log scale.
    expected = np.logaddexp(720, 1) - math.log(4)
    actual = path_log_likelihood(blocks, paths, [0, 0, 0])
    np.testing.assert_allclose(actual, [expected], rtol=1e-9, atol=1e-10)


def test_unused_peak_cannot_hide_the_initial_slot_multiplicity():
    force = np.array([[[0.0, -np.inf], [-np.inf, -np.inf]]])
    tail = np.array([[[-1e16, -np.inf], [-np.inf, 0.0]]])
    panels = np.array([[[0, 0], [1, 1]], [[0, 0], [0, 0]]])
    # Every possible history has the same log evidence. In panel one,
    # one of four initial pairs survives. In panel two all four survive.
    for direction in (1, -1):
        ans = compare_paths([force, tail][::direction], panels[:, :, ::direction], [0], [1, 1])
        assert ans.panel_probability == pytest.approx((0.2, 0.8), rel=1e-9, abs=1e-10)


def test_repeated_uniform_redraw_cannot_identify_duplicate_slots():
    force = np.full((8, 2, 2), -np.inf)
    force[:, 0, 0] = 0.0
    paths = np.repeat([[0], [1]], 2049, axis=1)
    ans = compare_paths([force] * 2049, [paths, np.tile(paths, (2, 1))], np.ones(2048), [1, 1])
    # The forced observation always has probability 1/4. Allow reduction drift.
    assert ans.panel_probability == pytest.approx((0.5, 0.5), rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("field", ["blocks", "panels", "reset", "prior"])
def test_masked_inputs_cannot_choose_a_hidden_value(field):
    args = dict(blocks=np.zeros((2, 1, 1, 1)), panels=np.array([[[0, 0]]]),
                reset=np.array([0.0]), prior=np.array([1.0]))
    args[field] = np.ma.array(args[field], mask=True)
    with pytest.raises(ValueError):
        compare_paths(**args)


@pytest.mark.parametrize("field", ["blocks", "reset", "prior"])
def test_imaginary_parts_cannot_be_discarded(field):
    args = dict(blocks=np.zeros((2, 1, 1, 1)), panels=np.array([[[0, 0]]]),
                reset=np.array([0.5]), prior=np.array([1.0]))
    args[field] = args[field] + 1j
    with pytest.raises(ValueError):
        compare_paths(**args)


def test_probability_range_checked_before_binary64_conversion():
    if np.finfo(np.longdouble).minexp == np.finfo(float).minexp:
        pytest.skip("same floating-point exponent range")
    force = np.array([[[0.0, -np.inf], [-np.inf, -np.inf]]])
    paths = np.array([[0, 1], [1, 0]])
    with pytest.raises(ValueError):
        path_log_likelihood([force, force], paths, np.array(["1e-400"], dtype=np.longdouble))
    with pytest.raises(ValueError):
        path_log_likelihood([force, force], paths, [np.nextafter(np.longdouble(1), np.longdouble(2))])
    with pytest.raises(ValueError):
        path_log_likelihood([np.array([[["-1e400"]]], dtype=np.longdouble)], [[0]], [])
    with pytest.raises(ValueError):
        compare_paths([force], [[[0]], [[1]]], [], np.array(["1e-400", "1"], dtype=np.longdouble))


def test_smallest_binary64_reset_preserves_both_copy_changes():
    force = np.array([[[0.0, -np.inf], [-np.inf, -np.inf]]])
    paths = np.array([[0, 1], [1, 0]])
    q = math.ulp(0.0)
    # One forced ordered start pair and both copies must redraw to slot 1.
    log_mass = path_log_likelihood([force, force], paths, [q])
    # Even a tiny rounding tolerance distinguishes a finite log from minus infinity.
    assert log_mass[0] == pytest.approx(2 * math.log(q) - 4 * math.log(2), rel=1e-9, abs=1e-10)


def test_positive_object_reset_cannot_disappear_during_conversion():
    force = np.array([[[0.0, -np.inf], [-np.inf, -np.inf]]])
    with pytest.raises(ValueError):
        path_log_likelihood([force, force], [[0, 1], [1, 0]], [Fraction(1, 10**400)])


def test_neutral_redraws_preserve_the_prior_over_an_entire_sample_group():
    # Unit likelihood on every ordered pair. Repeated changes of scale
    # must not accumulate across either the 512 gaps or the samples.
    n, gaps = 1024, 512
    blocks = [np.zeros((n, 1, 1))] * (gaps + 1)
    paths = np.zeros((3, gaps + 1), dtype=np.int64)
    answer = compare_paths(blocks, [paths, np.tile(paths, (2, 1))], np.full(gaps, 0.75), [3, 1])
    # Allow ordinary log reductions while resolving systematic drift in the sum.
    assert answer.panel_log_likelihood == pytest.approx((0, 0), rel=1e-9, abs=1e-10)
    assert answer.panel_probability == pytest.approx((0.75, 0.25), rel=1e-9, abs=1e-10)


def test_parallel_grouped_updates_validate_late_evidence_and_restore_threads():
    from numba import get_num_threads

    n, width = 11, 19
    blocks = [np.zeros((n, 3, 3)) for _ in range(width)]
    paths = np.tile(np.arange(2)[:, None], (1, width))
    q = np.full(width - 1, 0.2)
    blocks[0][:] = blocks[-1][:] = -np.inf
    blocks[0][:, 0, 0] = blocks[-1][:, 0, 0] = 0.0
    before = get_num_threads()
    # Returning to the first of two slots by retention or a uniform draw.
    # Tolerance permits reduction drift along the unobserved middle.
    expected = 2 * math.log((1 + 0.8 ** (width - 1)) / 4)
    for size in {1, min(2, before)}:
        values = path_log_likelihood(blocks, paths, q, threads=size)
        np.testing.assert_allclose(values, expected, rtol=1e-9, atol=1e-10)
        assert get_num_threads() == before
        blocks[0][-1, 0, 0] = -np.inf
        blocks[-1][-1, 2, 2] = np.nan
        with pytest.raises(ValueError):
            path_log_likelihood(blocks, paths, q, threads=size)
        assert get_num_threads() == before
        blocks[0][-1, 0, 0] = 0.0
        blocks[-1][-1, 2, 2] = -np.inf
    assert q.flags.writeable and paths.flags.writeable and all(b.flags.writeable for b in blocks)
    with pytest.raises(ValueError, match="threads"):
        path_log_likelihood(blocks, paths, q, threads=0)


def test_tiny_marginal_mass_can_compete_with_the_smallest_redraw():
    # The two heterozygous starts each need just one redraw, the
    # homozygous one needs two. A global exponential underflows every
    # heterozygous start before the second observation becomes available.
    q = math.ulp(0.0)
    start = np.array([[[0.0, -746.0], [-746.0, -np.inf]]])
    end = np.array([[[-np.inf, -np.inf], [-np.inf, 0.0]]])
    a = math.log(q) - math.log(2)
    expected = np.logaddexp(2 * a, math.log(2) - 746 + a + math.log1p(-q / 2)) - math.log(4)
    # Allow arithmetic drift much smaller than the lost heterozygote effect.
    for blocks in ([start, end], [end, start]):
        observed = path_log_likelihood(blocks, [[0, 0], [1, 1]], [q])
        np.testing.assert_allclose(observed, [expected], rtol=1e-9, atol=1e-10)
