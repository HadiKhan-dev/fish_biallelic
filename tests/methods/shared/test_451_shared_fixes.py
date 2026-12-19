"""v4.51.0 regression tests for science/shared fixes (BH01-01, BH01-03, BH01-04, BH01-05, BH01-06)."""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.shared import cohort, material, observation, reads, symmetry

# Floating-point tolerance well above ULP drift and well below scientific scale (AGENTS.md §2.6).
TOL = dict(rtol=1e-9, atol=1e-10)


def test_bh01_01_painting_cohort_gather_last_piece_wins_on_overlap():
    """BH01-01: overlapping PaintingCohort pieces always follow last-piece-wins even when an earlier piece
    covers all requested columns."""
    n_samples, n_sites = 4, 14
    evidence = np.broadcast_to(np.array([0.5, 0.3, 0.2], dtype=np.float64), (n_samples, n_sites, 3)).copy()
    own0 = np.broadcast_to(np.array([0.8, 0.1, 0.1], dtype=np.float64), (n_samples, 10, 3)).copy()
    own1 = np.broadcast_to(np.array([0.1, 0.1, 0.8], dtype=np.float64), (n_samples, 7, 3)).copy()
    piece0 = cohort.GenotypePredictions(
        sites=np.arange(0, 10, dtype=np.int64), own=own0, sums=own0.sum(axis=0, dtype=np.float64)
    )
    piece1 = cohort.GenotypePredictions(
        sites=np.arange(5, 12, dtype=np.int64), own=own1, sums=own1.sum(axis=0, dtype=np.float64)
    )
    pc = cohort.PaintingCohort(evidence=evidence, predictions=(piece0, piece1))
    assert not pc._disjoint

    # Overlap subset [5..9] is completely covered by piece0, yet piece1 must still win.
    sub_overlap = pc.gather(slice(None), np.arange(5, 10, dtype=np.int64))
    wider = pc.gather(slice(None), np.arange(5, 11, dtype=np.int64))
    expected_p1 = np.broadcast_to(np.array([0.1, 0.1, 0.8], dtype=np.float64), (n_samples, 5, 3))
    assert_allclose(sub_overlap, expected_p1, **TOL)
    assert_allclose(sub_overlap, wider[:, :5], **TOL)

    # Unsorted columns inside the overlap must also respect last-piece-wins and column order.
    unsorted_cols = np.array([9, 5, 7, 6, 8], dtype=np.int64)
    sub_unsorted = pc.gather(slice(None), unsorted_cols)
    assert_allclose(sub_unsorted, expected_p1, **TOL)


def test_bh01_03_reads_fit_offsets_empty_samples_adaptive():
    """BH01-03: _fit_offsets / adaptive_offset_operators handle n_samples == 0, n_sites > 0, adaptive == True."""
    rp = ReadStateParameters(offsets=6)
    law = reads.ReadSurvival(np.array([100.0, 500.0]), np.array([0.008, 0.002]), 0.05, "fitted", carry_bp=500.0)
    gaps = np.array([0.0, 5.0, 25.0, 100.0, 400.0], dtype=np.float64)
    n_sites = len(gaps)
    cov_empty = np.empty(0, dtype=np.float64)
    depth_empty = np.empty((0, n_sites), dtype=np.int64)

    t_eager = reads.build_tables(gaps, law, cov_empty, 10, 1, rp)
    assert t_eager._stream is None
    post, ops, cov_d = reads.adaptive_offset_operators(
        depth_empty, cov_empty, 0.05, t_eager, ReadStateParameters(offsets=2)
    )
    assert post.shape == (n_sites, 0, 2)
    assert ops.shape[:2] == (n_sites, 0)
    assert ops.shape[2] == ops.shape[3]
    assert cov_d.shape == (0, n_sites, 2)

    # Also verify non-adaptive and streamed empty-sample paths return matching shapes without error.
    post_f, ops_f, cov_f = reads.offset_operators_fast(depth_empty, cov_empty, 0.05, t_eager)
    assert post_f.shape == (n_sites, 0, t_eager.offsets)
    assert ops_f.shape == ops.shape
    assert cov_f.shape == (0, n_sites, t_eager.offsets)


def test_bh01_04_split_symmetric_distances_non_monotone_fallback():
    """BH01-04: non-monotone fallback returns sorted, contiguous, non-overlapping intervals covering [s, e)."""
    d_left = np.array([0.0, 3.0, 1.0, 3.0], dtype=np.float64)
    d_right = np.array([3.0, 0.0, 2.0, 0.0], dtype=np.float64)
    intervals = symmetry.split_symmetric_distances(10, 14, d_left, d_right, span=3.0, n_int=3, coord_scale=3.0)
    assert intervals[0][0] == 10
    assert intervals[-1][1] == 14
    for (a0, b0), (a1, _b1) in zip(intervals, intervals[1:], strict=False):
        assert a0 < b0
        assert b0 == a1
    assert sum(b - a for a, b in intervals) == 4

    # Monotone inputs keep exact mirror symmetry.
    coords = np.array([0.0, 0.2, 0.9, 1.1, 2.3, 3.0], dtype=np.float64)
    fwd = symmetry.split_symmetric_distances(0, len(coords), coords, 3.0 - coords, 3.0, 4, 3.0)
    rev_c = 3.0 - coords[::-1]
    bwd = symmetry.split_symmetric_distances(0, len(coords), rev_c, 3.0 - rev_c, 3.0, 4, 3.0)
    assert bwd == [(len(coords) - b, len(coords) - a) for a, b in reversed(fwd)]


def test_bh01_05_material_unit_count_zero_tail():
    """BH01-05: unit_count with tail == 0.0 does not add an extra unit on exact multiples."""
    assert material.unit_count(2.0, 1.0, 0.0) == 2
    assert material.unit_count(2.0 - 1e-13, 1.0, 0.0) == 2
    assert material.unit_count(2.0 + 1e-13, 1.0, 0.0) == 2
    assert material.unit_count(2.1, 1.0, 0.0) == 3
    assert material.unit_count(0.5, 1.0, 0.0) == 1
    assert material.unit_count(0.0, 1.0, 0.0) == 1
    # Positive tail behavior unchanged.
    assert material.unit_count(2.0, 1.0, 0.5) == 2
    assert material.unit_count(2.5, 1.0, 0.5) == 3
    assert material.unit_count(2.4, 1.0, 0.5) == 2


def test_bh01_06_apply_site_overrides_scalar_samples():
    """BH01-06: apply_site_overrides and _take_override_gl handle scalar samples for both 2-D and 3-D values."""
    n_samples, length = 4, 8
    rng = np.random.default_rng(45106)
    base = rng.uniform(0.1, 1.0, size=(n_samples, length, 3))
    override_sites = np.array([1, 4, 6], dtype=np.int64)
    override_gl = rng.uniform(0.1, 1.0, size=(n_samples, len(override_sites), 3))
    override_gl[1, 1, :] = np.nan  # NaN override preserves base cell

    for sample in (1, -1, np.int64(2)):
        s_idx = int(sample) % n_samples
        # Step-1 slice and fancy array columns, on both 2-D [m, 3] and 3-D [1, m, 3] values.
        for cols in (slice(0, 6), np.array([0, 1, 4, 7], dtype=np.int64)):
            col_arr = np.arange(*cols.indices(length)) if isinstance(cols, slice) else cols
            val_2d = base[s_idx, col_arr]
            val_3d = base[s_idx : s_idx + 1, col_arr]

            out_2d = observation.apply_site_overrides(
                val_2d, cols, length, override_sites, override_gl, samples=sample
            )
            out_3d = observation.apply_site_overrides(
                val_3d, cols, length, override_sites, override_gl, samples=sample
            )
            assert out_2d.shape == val_2d.shape
            assert out_3d.shape == val_3d.shape
            # Expected result from 1-element slice reference.
            ref = observation.apply_site_overrides(
                val_3d, cols, length, override_sites, override_gl, samples=slice(s_idx, s_idx + 1)
            )
            assert_array_equal(out_3d, ref)  # exact by construction: pure slice/copy without arithmetic
            assert_array_equal(out_2d, ref[0])  # exact by construction: pure slice/copy without arithmetic

    # _take_override_gl returns 3-D [1, k, 3] on scalar samples (preserving MissedLikelihoods.resident_columns contract).
    taken = observation._take_override_gl(override_gl, -1, np.array([0, 2], dtype=np.int64))
    assert taken.shape == (1, 2, 3)
    assert_array_equal(taken, override_gl[n_samples - 1 : n_samples, [0, 2]])  # exact by construction: direct gather copy
