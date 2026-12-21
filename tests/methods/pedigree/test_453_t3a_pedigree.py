"""v4.53.0 Tier-3A continuity tests for science.pedigree (D09-07, D09-20)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.pedigree import junctions
from haplotype_reconstruction.science.pedigree.budget.preprocessing import _gbdt_eval

# Numeric drift much smaller than the smallest informative opportunity in these panels.
RTOL = 1e-9
ATOL = 1e-10


@pytest.mark.method_unit("pd18")
def test_d09_07_soft_split_float64_gbdt_continuity_and_far_field_exactness():
    """D09-07: float64 soft-split GBDT eliminates step discontinuities at split thresholds while matching
    hard leaves far from thresholds and avoiding float32 quantization."""
    # Single-tree ensemble splitting feature 0 at 0.5 -> left leaf -1.0, right leaf +2.0; second tree splits at 0.7.
    trees = np.array(
        [
            [[0.0, 0.45, 1.0, 2.0, 0.55], [-1.0, -1.0, -1.0, -1.0, 0.0], [-1.0, 2.0, -1.0, -1.0, 0.0]],
            [[0.0, 0.65, 1.0, 2.0, 0.75], [-1.0, 0.25, -1.0, -1.0, 0.0], [-1.0, 1.25, -1.0, -1.0, 0.0]],
        ],
        dtype=np.float64,
    )
    # Sweep tightly across threshold 0.5: must be strictly continuous (no 3.0 step jump!) and monotone.
    xs = np.linspace(0.499, 0.501, 41, dtype=np.float64)
    vals = [_gbdt_eval(np.array([x], dtype=np.float64), 0.0, trees) for x in xs]
    diffs = np.diff(vals)
    assert np.all(diffs >= -1e-12)
    assert float(np.max(diffs)) < 0.05  # smooth cubic transition instead of 3.0 cliff

    # Far from both thresholds, matches exact leaf sums.
    v_low = _gbdt_eval(np.array([0.0], dtype=np.float64), 0.5, trees)
    v_high = _gbdt_eval(np.array([1.5], dtype=np.float64), 0.5, trees)
    assert_allclose(v_low, 0.5 - 1.0 + 0.25, rtol=RTOL, atol=ATOL)
    assert_allclose(v_high, 0.5 + 2.0 + 1.25, rtol=RTOL, atol=ATOL)

    # Float64 precision preserved (distinct values that collide in float32 remain distinct inside the transition zone).
    a64 = np.array([0.5 + 1e-11], dtype=np.float64)
    b64 = np.array([0.5 - 1e-11], dtype=np.float64)
    assert np.float32(a64[0]) == np.float32(b64[0])
    assert _gbdt_eval(a64, 0.0, trees) > _gbdt_eval(b64, 0.0, trees)


@pytest.mark.method_unit("pd17")
def test_d09_20_shared_evidence_is_pairwise_ref_alt_and_permutation_symmetric():
    # Partial rows can each agree with a middle row while having no shared calls with each other.
    na = np.array([[0, -1], [0, 1], [-1, 1], [1, 0]], dtype=np.int8)
    u, q = junctions.local_evidence(na, np.array([2]))
    assert_allclose(q[0, 0], [0.5, 0.5, 0.0, 0.5], rtol=RTOL, atol=ATOL)
    assert_allclose(u[0, 0], [0.0, 0.0, 0.0, 0.5], rtol=RTOL, atol=ATOL)
    assert_allclose(u[0, 1], [0.0, 0.0, 0.0, 0.75], rtol=RTOL, atol=ATOL)
    perm = np.array([3, 1, 0, 2])
    swapped = np.where(na >= 0, 1 - na, -1).astype(np.int8)[perm]
    for got, expected in zip(junctions.local_evidence(swapped, np.array([2])), (u, q), strict=True):
        assert_allclose(got, expected[:, perm][:, :, perm], rtol=RTOL, atol=ATOL)
        assert_allclose(got, got.transpose(0, 2, 1), rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("pd18")
def test_appending_nearby_splits_cannot_change_a_trained_gate():
    trees = np.array([
        [[0, lo, 1, 2, hi], [-1, -1, -1, -1, 0], [-1, 2, -1, -1, 0]]
        for lo, hi in ((0.0001, 0.0002), (0.00016, 0.00019), (0.0, 1.0))
    ], dtype=np.float64)
    x = np.array([0.00015])
    first = _gbdt_eval(x, 0., trees[:1])
    assert_allclose(first, 0.5, atol=ATOL, rtol=RTOL)
    assert_allclose(_gbdt_eval(x, 0., trees) - _gbdt_eval(x, 0., trees[1:]), first, atol=ATOL, rtol=RTOL)
    assert_allclose(_gbdt_eval(np.zeros(1), 0., trees), -3., atol=ATOL, rtol=RTOL)


@pytest.mark.method_unit("pd17")
def test_private_difference_survives_missing_calls_and_differs_from_an_unrelated_path():
    alleles = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [-1, -1, -1, 1], [1, 1, 1, 1]], dtype=np.int8)
    u, q = junctions.local_evidence(alleles, np.array([4]))
    assert_allclose(u[0, 0], [0, 0.5, 0.5, 0.9375], rtol=RTOL, atol=ATOL)
    assert_allclose((q - u)[0, 0], [0.9375, 0.4375, 0, 0], rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("pd18")
def test_split_at_observed_atom_preserves_equality_and_interpolates_above():
    for atom in (0., 1.):
        radius = 1.0e-4
        trees = np.array([[[0., atom, 1., 2., atom + radius], [-1., -1., -1., -1., 0.], [-1., 3., -1., -1., 0.]]])
        values = [_gbdt_eval(np.array([atom + x * radius]), 0., trees) for x in (-1, 0, .5, 1)]
        assert_allclose(values, [-1., -1., 1., 3.], rtol=RTOL, atol=ATOL)
        for feature in (atom + 1.0 / 5000, np.nan):
            assert_allclose(_gbdt_eval(np.array([feature]), 0., trees), 3., rtol=RTOL, atol=ATOL)
