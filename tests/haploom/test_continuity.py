"""Tiny diploid likelihoods conditional on specified continuations, without a search."""

from itertools import permutations, product
from math import log

import numpy as np
import pytest

from haploom.continuity import path_log_likelihood


def _log(values):
    with np.errstate(divide="ignore"):  # Zero likelihood has log mass -inf.
        return np.log(np.asarray(values, dtype=np.float64))


def _check(observed, expected):
    assert observed.dtype == np.float64 and observed.shape == np.shape(expected)
    # Allow log-sum roundoff while resolving the weak contrasts in the tiny examples.
    np.testing.assert_allclose(observed, expected, rtol=1e-9, atol=1e-10, equal_nan=False)


def _enumerate(blocks, paths, reset):
    """Directly sum all histories of BOTH ordered copies. Tiny probability-space oracle only."""
    k = len(paths)
    evidence = np.zeros(len(blocks[0]))
    for history in product(product(range(k), repeat=2), repeat=len(blocks)):
        weight = 1 / k**2
        for gap, q in enumerate(reset):
            for copy in (0, 1):
                same = history[gap][copy] == history[gap + 1][copy]
                weight *= (1 - q if same else 0) + q / k
        for t, (a, b) in enumerate(history):
            weight = weight * blocks[t][:, paths[a, t], paths[b, t]]
        evidence += weight
    return _log(evidence)


def test_uneven_blocks_preserve_joint_evidence_under_relabelling_and_reversal():
    blocks = (
        np.array([[[8, 1], [1, 2]], [[1, 1.001], [1.001, 1]]]),
        np.array([[[1, 2, 0], [2, 0, 4], [0, 4, 3]], [[1, 1, 1], [1, 1, 1], [1, 1, 1]]]),
        np.array([[[0, 1], [1, 0]], [[1.002, 1], [1, 1]]]),
    )
    paths = np.array([[0, 1, 1], [1, 0, 0], [0, 2, 0]])
    reset = (0.25, 0.5)
    expected = _enumerate(blocks, paths, reset)
    logs = tuple(map(_log, blocks))
    _check(path_log_likelihood(logs, paths, reset), expected)
    _check(path_log_likelihood(logs[::-1], paths[:, ::-1], reset[::-1]), expected)

    # Rename the middle rows and reorder entire paths without changing any link.
    order = np.array([2, 0, 1])
    middle = logs[1][:, order][:, :, order]
    renamed = paths[[2, 1, 0]]
    renamed[:, 1] = np.argsort(order)[renamed[:, 1]]
    _check(path_log_likelihood((logs[0], middle, logs[2]), renamed, reset), expected)
    _check(path_log_likelihood((logs[0] - 900, logs[1], logs[2]), paths, reset), expected - 900)


@pytest.mark.parametrize("q, matched, other", [(0, 2 / 9, 0), (0.5, 17 / 162, 5 / 162), (1, 4 / 81, 4 / 81)])
def test_two_unphased_diploids_can_identify_a_three_row_alignment(q, matched, other):
    # At q=0 only identity preserves both {0,1} and {1,2}. At q=1/2 each
    # retained image has probability 2/3 and each other image 1/6. Sum both
    # orders of the observed pair, including histories in which both copies move.
    block = _log([[[0, 1, 0], [1, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, 1], [0, 1, 0]]])
    for images in permutations(range(3)):
        paths = np.column_stack((np.arange(3), images))
        expected = (matched if images[2] == 2 else other, matched if images[0] == 0 else other)
        _check(path_log_likelihood((block, block), paths, (q,)), _log(expected))


def test_uniform_single_copy_support_conceals_a_diploid_matching():
    # Rows 00, 11, 01, 10. Heterozygous at both markers admits exactly
    # unordered pairs {0,1} and {2,3}. Each individual row is equally likely.
    block = _log([[[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]])
    for images in permutations(range(4)):
        paths = np.column_stack((np.arange(4), images))
        preserves_pairs = set(images[:2]) in ({0, 1}, {2, 3})
        # Eight continuations retain four of sixteen ordered states. The rest retain none.
        expected = [log(1 / 4) if preserves_pairs else -np.inf]
        _check(path_log_likelihood((block, block), paths, (0,)), expected)


def test_joint_continuations_can_differ_when_every_link_has_the_same_support():
    # Each diploid likelihood is the square of a one-copy dot product divided by 3².
    # The three dot products are 10,3,3 for rotations and 9,1,6 for reflections.
    # Every link occurs in one rotation and one reflection.
    rows = np.array([0, 1, 3])
    left = _log([np.outer(rows, rows)] * 3)
    right = _log([np.outer(r, r) for r in (rows, np.roll(rows, 1), np.roll(rows, 2))])
    for images in permutations(range(3)):
        paths = np.column_stack((np.arange(3), images))
        values = (10, 3, 3) if images[1] == (images[0] + 1) % 3 else (9, 1, 6)
        _check(np.sort(path_log_likelihood((left, right), paths, (0,))), 2 * _log(np.sort(values) / 3))


def test_repeated_and_unseen_paths_change_frequencies_without_demonstrating_new_sequence():
    block = _log([[[1, 0, 0], [0, 0, 0], [0, 0, 0]]])
    for labels, probability in [([0, 1], 1 / 4), ([0, 1, 0], 4 / 9), ([0, 1, 2], 1 / 9)]:
        paths = np.column_stack((labels, labels))
        _check(path_log_likelihood((block, block), paths, (0,)), [log(probability)])


def test_missing_middle_block_does_not_sever_the_two_flanks():
    flank = _log([[[1, 0], [0, 0]]])
    blocks = (flank, np.zeros((1, 2, 2)), flank)
    # Each gap switches slots with probability .1. Across both gaps the
    # original slot has probability .9² + .1², including two changes.
    for right, probability in [((0, 1), 0.1681), ((1, 0), 0.0081)]:
        paths = np.column_stack(((0, 1), (0, 0), right))
        _check(path_log_likelihood(blocks, paths, (0.2, 0.2)), [log(probability)])


def test_opposite_observation_scales_cancel_before_reporting():
    # A lone path has probability one. The first and last block scales
    # cancel exactly, even with an intervening term smaller than their ULP.
    blocks = [np.array([[[x]], [[y]]]) for x, y in ((1e16, 0), (log(3), -np.inf), (-1e16, 0))]
    _check(path_log_likelihood(blocks, [[0, 0, 0]], [0, 0]), [log(3), -np.inf])
