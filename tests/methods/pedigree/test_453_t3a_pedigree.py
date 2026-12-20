"""v4.53.0 Tier-3A continuity tests for science.pedigree (D09-07, D09-20)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.pedigree import junctions
from haplotype_reconstruction.science.pedigree.budget.preprocessing import _gbdt_eval, _gbdt_eval_scaled, _gbdt_inv_scales

RTOL = 1e-9
ATOL = 1e-10


@pytest.mark.method_unit("pd18")
def test_d09_07_soft_split_float64_gbdt_continuity_and_far_field_exactness():
    """D09-07: float64 soft-split GBDT eliminates step discontinuities at split thresholds while matching
    hard leaves far from thresholds and avoiding float32 quantization."""
    # Single-tree ensemble splitting feature 0 at 0.5 -> left leaf -1.0, right leaf +2.0; second tree splits at 0.7.
    trees = np.array(
        [
            [[0.0, 0.5, 1.0, 2.0], [-1.0, -1.0, -1.0, -1.0], [-1.0, 2.0, -1.0, -1.0]],
            [[0.0, 0.7, 1.0, 2.0], [-1.0, 0.25, -1.0, -1.0], [-1.0, 1.25, -1.0, -1.0]],
        ],
        dtype=np.float64,
    )
    inv_tau = _gbdt_inv_scales(trees)
    assert inv_tau[0, 0] > 0.0 and inv_tau[1, 0] > 0.0

    # Sweep tightly across threshold 0.5: must be strictly continuous (no 3.0 step jump!) and monotone.
    xs = np.linspace(0.499, 0.501, 41, dtype=np.float64)
    vals = [_gbdt_eval_scaled(np.array([x], dtype=np.float64), 0.0, trees, inv_tau) for x in xs]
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
def test_d09_20_wildcard_local_classes_symmetry_transitivity_and_conflict_separation():
    """D09-20: pedigree local_classes treats uncalled -1 as wildcard under conflict-set equivalence,
    never merging opposing alleles, while preserving founder-permutation and REF/ALT symmetry."""
    # Row 0: [0, 1, 0], Row 1: [0, 1, -1] (1 uncalled site -> compatible & identical conflict set -> pooled!),
    # Row 2: [1, 1, 0] (opposes rows 0 & 1 at site 0 -> distinct!).
    na = np.array([[0, 1, 0], [0, 1, -1], [1, 1, 0]], dtype=np.int8)
    bs = np.array([0], dtype=np.int64)
    be = np.array([3], dtype=np.int64)
    got = junctions.local_classes(na, bs, be)[0]
    assert got[0] == got[1] and got[2] != got[0]

    # Non-transitive bridge: A=[0,-1], B=[0,1], C=[-1,1]. A and C conflict? No, no jointly called site!
    # A conflicts with D=[1,0] while C conflicts with D=[1,0]; B conflicts with E=[1,1] while A does not ->
    # verify conflict-set equivalence is strictly transitive and never merges any opposing pair (0 vs 1).
    na2 = np.array([[0, -1], [0, 1], [-1, 1], [1, 0]], dtype=np.int8)
    g2 = junctions.local_classes(na2, np.array([0], np.int64), np.array([2], np.int64))[0]
    for u in range(len(na2)):
        for v in range(u + 1, len(na2)):
            if g2[u] == g2[v]:
                both = (na2[u] >= 0) & (na2[v] >= 0)
                assert not np.any(na2[u, both] != na2[v, both])

    # REF/ALT swap and founder-permutation invariance of the induced equivalence partition.
    na_swap = np.where(na2 >= 0, 1 - na2, -1).astype(np.int8)
    g2_swap = junctions.local_classes(na_swap, np.array([0], np.int64), np.array([2], np.int64))[0]
    assert_array_equal(g2_swap[:, None] == g2_swap[None, :], g2[:, None] == g2[None, :])
    perm = np.array([3, 1, 0, 2], dtype=np.int64)
    g2_perm = junctions.local_classes(na2[perm], np.array([0], np.int64), np.array([2], np.int64))[0]
    assert_array_equal(g2_perm[:, None] == g2_perm[None, :], (g2[perm])[:, None] == (g2[perm])[None, :])


@pytest.mark.method_unit("pd18")
def test_tiny_feature_threshold_cannot_smear_over_zero_or_close_neighbours():
    trees = np.array([[[0, threshold, 1, 2], [-1, -1, -1, -1], [-1, 2, -1, -1]]
                      for threshold in (0.0001, 0.0002, 1.0)], dtype=np.float64)
    inv = _gbdt_inv_scales(trees)
    # Each threshold is at least four transition half-widths from its nearest neighbour.
    assert np.min(inv[:2, 0] * 0.0001) >= 3.99
    assert_allclose(_gbdt_eval(np.zeros(1), 0., trees), -3., atol=1e-7, rtol=RTOL)
    assert_allclose(_gbdt_eval(np.zeros(1), 0., trees[:1]), -1., atol=1e-7, rtol=RTOL)


@pytest.mark.method_unit("pd17")
def test_different_masks_cannot_pool_from_one_agreeing_marker():
    alleles = np.array([[0, -1, -1, -1], [0, 1, 1, 0], [0, -1, -1, -1]], dtype=np.int8)
    mapped = junctions.local_classes(alleles, np.array([0]), np.array([4]))[0]
    assert mapped[0] == mapped[2] and mapped[0] != mapped[1]


@pytest.mark.method_unit("pd18")
def test_split_at_observed_atom_preserves_equality_and_interpolates_above():
    for atom in (0., 1.):
        trees = np.array([[[0., atom, 1., 2.], [-1., -1., -1., -1.], [-1., 3., -1., -1.]]])
        radius = 1.0 / _gbdt_inv_scales(trees)[0, 0]
        values = [_gbdt_eval(np.array([atom + x * radius]), 0., trees) for x in (-1, 0, .5, 1)]
        assert_allclose(values, [-1., -1., 1., 3.], rtol=RTOL, atol=ATOL)
        for feature in (atom + 1.0 / 5000, np.nan):
            assert_allclose(_gbdt_eval(np.array([feature]), 0., trees), 3., rtol=RTOL, atol=ATOL)
