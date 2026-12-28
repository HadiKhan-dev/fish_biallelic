"""Independent joint-evidence witnesses for a shared uncertain diploid panel."""

from math import log

import numpy as np
import pytest

from haploom.continuity import compare_paths


def _close(expected):
    # Allow log-sum rounding, far below the smallest posterior contrast here.
    return pytest.approx(expected, rel=1e-9, abs=1e-10)


def test_one_shared_panel_reverses_the_average_of_separate_posteriors():
    with np.errstate(divide="ignore"):
        left = np.log([np.diag([1, 0]), np.diag([0, 1])]) - 900
        right = np.log([np.diag([9, 1]), np.diag([4, 1])])
    panels = [[[0, 0], [1, 1]], [[0, 1], [1, 0]], [[0, 0]]]
    result = compare_paths([left, right], panels, [0], [1, 2, 3])

    # Each forced starting homozygote contributes 1/4. With no reset the
    # right factors are (9,1) or (1,4). The third panel lacks row 1.
    # Separate posteriors on the first two panels would average to
    # (9/11 + 1/9)/2 < 1/2 for the first. Its shared-panel odds are 9:8.
    assert result.panel_log_likelihood[:2] == _close((log(9 / 16) - 1800, log(4 / 16) - 1800))
    assert result.panel_log_likelihood[2] is None
    assert result.panel_probability == _close((9 / 17, 8 / 17, 0))


def test_uniform_slot_duplication_leaves_prior_odds_unchanged():
    block = np.array([[[0, -np.inf], [-np.inf, -np.inf]]])
    pair = [[0, 0], [1, 1]]
    result = compare_paths([block, block], [pair, pair * 2, pair + [[0, 0]]], [0.5], [3, 1, 0])

    # For frequency p of path 00, both copies must start there and
    # each either retain the slot or redraw a 00. Evidence is [p(1+p)/2]².
    # Duplicating just 00 changes p to 2/3 even on a zero-prior panel.
    assert result.panel_log_likelihood == _close((log(9 / 64), log(9 / 64), log(25 / 81)))
    assert result.panel_probability == _close((3 / 4, 1 / 4, 0))


def test_rank_follows_the_mapping_after_relabelling_and_reordering():
    with np.errstate(divide="ignore"):
        block = np.log([np.diag([1, 0, 0]), np.diag([0, 1, 0])])
    panels = np.array([[[0, 0], [1, 1], [2, 2]], [[0, 1], [1, 0], [2, 2]], [[0, 2], [1, 1], [2, 0]]])
    prior = np.array([1, 2, 3])
    # Each homozygote with the correct image contributes (2/3)²/9
    # versus (1/6)²/9 for a mismatch. The mappings match 2, 0 and 1.
    expected = np.array([256, 2, 48]) / 306
    original = compare_paths([block, block], list(panels), [0.5], prior)
    assert original.panel_probability == _close(expected)

    labels = np.array([1, 2, 0])
    order = np.array([2, 0, 1])
    renamed = panels[order, ::-1].copy()
    renamed[:, :, 1] = np.argsort(labels)[renamed[:, :, 1]]
    right = block[::-1][:, labels][:, :, labels]
    changed = compare_paths([block[::-1], right], list(renamed), [0.5], prior[order])
    assert changed.panel_probability == _close(expected[order])
    assert order[np.argmax(changed.panel_probability)] == 0


@pytest.mark.parametrize("unused", [False, True])
def test_common_log_scale_cannot_change_support_or_break_a_duplication_tie(unused):
    # Large offsets can erase log(4) in binary64. Couple the neutral
    # observation to informative evidence so a forced tie would also fail.
    neutral = np.full((1, 1, 1), -1e16)
    if unused:
        # A perfectly supported row is absent from every positive-prior panel.
        neutral = np.array([[[-1e16, -np.inf], [-np.inf, 0.]]])
    tied = compare_paths([neutral], [[[0]], [[0], [0]]], [], [1, 1])
    assert tied.panel_probability == _close((0.5, 0.5))
    with np.errstate(divide="ignore"):
        informative = np.log([np.diag([3, 1])])
    answer = compare_paths([neutral, informative], [[[0, 0]], [[0, 1]]], [0], [1, 1])
    assert answer.panel_probability == _close((0.75, 0.25))
    if unused:
        panels = [[[0, 0]], [[0, 1]], [[1, 0]]]
        result = compare_paths([neutral, informative], panels, [0], [1, 1, 0])
        assert result.panel_probability == _close((0.75, 0.25, 0))


def test_impossible_panel_cannot_set_the_scale_of_possible_alternatives():
    left = np.array([[[-1e16, -np.inf], [-np.inf, 0.]]])
    with np.errstate(divide="ignore"):
        right = np.log([np.diag([3, 1, 0])])
    answer = compare_paths([left, right], [[[0, 0]], [[0, 1]], [[1, 2]]], [0], [1, 1, 1])
    assert answer.panel_probability == _close((0.75, 0.25, 0))
    assert answer.panel_log_likelihood[-1] is None
