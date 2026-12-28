"""Controlled comparisons of evidence retained by different scoring rules."""

import math

import numpy as np
import pytest

from haploom.continuity import path_log_likelihood


def test_all_pairwise_likelihoods_can_tie_when_the_full_diploid_chain_does_not():
    # Both samples have the same left observation. The second sample's
    # heterozygous middle block makes its own endpoints uninformative for phase.
    zero = [[1, 0], [0, 0]]
    one = [[0, 0], [0, 1]]
    heterozygote = [[0, 1], [1, 0]]
    unknown = [[1, 1], [1, 1]]
    with np.errstate(divide="ignore"):
        left, middle, right = np.log([[zero, zero], [unknown, heterozygote], [zero, one]])
    aligned = np.array([[0, 0, 0], [1, 1, 1]])
    crossed = np.array([[0, 0, 1], [1, 1, 0]])
    # Well above rounding on a three-block chain and well below the whole-chain contrast.
    tol = dict(rtol=1e-9, atol=1e-10)
    blocks = (left, middle, right)
    for i, j, gap in ((0, 1, 0.2), (1, 2, 0.2), (0, 2, 0.36)):
        pair = (blocks[i], blocks[j])
        same = path_log_likelihood(pair, aligned[:, [i, j]], [gap])
        opposite = path_log_likelihood(pair, crossed[:, [i, j]], [gap])
        np.testing.assert_allclose(same.sum(), opposite.sum(), **tol)

    same = path_log_likelihood((left, middle, right), aligned, [0.2, 0.2])
    opposite = path_log_likelihood((left, middle, right), crossed, [0.2, 0.2])
    np.testing.assert_allclose(same, np.log([0.1681, 0.00405]), **tol)
    np.testing.assert_allclose(opposite, np.log([0.0081, 0.00405]), **tol)
    np.testing.assert_allclose(same.sum() - opposite.sum(), math.log(1681 / 81), **tol)


def test_summing_histories_can_reverse_a_best_path_ranking():
    with np.errstate(divide="ignore"):
        blocks = np.log([np.diag([1, 0.9, 0]), np.diag([1, 0, 0.9])])[:, None]
    # The identity has one path of weight 1. The other arrangement has two
    # paths of weight 0.9, both worse individually but better together.
    identity = path_log_likelihood(blocks, [[0, 0], [1, 1], [2, 2]], [0])
    other = path_log_likelihood(blocks, [[0, 2], [1, 0], [2, 1]], [0])
    # Rounding tolerance is negligible compared with the 80% evidence contrast.
    np.testing.assert_allclose([identity[0], other[0]], np.log([1 / 9, 1.8 / 9]), rtol=1e-9, atol=1e-10)


def test_invalid_gap_is_an_input_error_even_if_it_overflows_float_conversion():
    with pytest.raises(ValueError, match="reset"):
        path_log_likelihood([[[[0.0]]], [[[0.0]]]], [[0, 0]], [10**400])
