"""v4.53.0 Tier-3A continuity and symmetry tests for Evidence & Shared primitives (G1).

Covers:
- D03-22: read_model/calibrate.py _fold_assignment fixed physical window width (no 50% flip across 6/10/14 Mb).
- D03-43: read_model/calibrate.py C1 smoothstep depth taper at maximum_fit_depth.
- D03-41: sample_quality.py fixed-count symmetric anchors & linear-hat region weights (no 16 <-> 17 jump).
- D03-38: shared/material.py center-anchored fixed-width partition_coordinates (no 1.5/2.5/3.5 M cliff).
- D03-39: shared/symmetry.py zero midpoint n_int += 1 jump, zero site-cap parity oscillation, fixed Morgan bins.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.evidence.quality import sample_quality as sq
from haplotype_reconstruction.science.evidence.read_model import calibrate
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from haplotype_reconstruction.science.shared import material, symmetry


@pytest.mark.parametrize("cross_bp", [4_000_000, 6_000_000, 10_000_000, 14_000_000])
def test_d03_22_fold_assignment_continuous_across_cycle_multiples(cross_bp):
    cfg = ReadModelParameters(fold_window_bp=1_000_000)
    pos_lo = np.arange(0, cross_bp - 500, 10_000, dtype=np.int64)
    pos_hi = np.concatenate([pos_lo, [cross_bp + 500]])
    t_lo, s_lo = calibrate._fold_assignment(pos_lo, cfg)
    t_hi, _ = calibrate._fold_assignment(pos_hi, cfg)
    # Fixed physical window width means crossing (4k+2)*window changes < 1% (central sliver only), never ~50%.
    assert float(np.mean(t_lo != t_hi[:-1])) < 0.01

    # Exact chromosome-mirror symmetry & translation invariance on both sides.
    for pos in (pos_lo, pos_hi):
        tf, sf = calibrate._fold_assignment(pos, cfg)
        ts, ss = calibrate._fold_assignment(pos + 12_345_678, cfg)
        assert_array_equal(tf, ts)
        assert_array_equal(sf, ss)
        mirror = int(pos[0] + pos[-1]) - pos[::-1]
        tm, sm = calibrate._fold_assignment(mirror, cfg)
        assert_array_equal(tm, tf[::-1])
        held = ~tf
        max_s = int(sf[held].max())
        assert_array_equal(sm[~tm], max_s - sf[held][::-1])


def test_d03_43_calibration_depth_smoothstep_taper():
    # Default max_depth=48: exact weight 1.0 on 1..36, strictly decreasing C1 smoothstep on 37..48, 0 at >=49.
    weights = [calibrate._depth_weight(d, 48) for d in range(0, 52)]
    assert weights[0] == 0.0
    assert all(w == 1.0 for w in weights[1:37])
    for d in range(36, 49):
        assert weights[d] > weights[d + 1]
    assert weights[48] < 0.03
    assert weights[49] == 0.0 and weights[50] == 0.0


def test_d03_41_sample_quality_fixed_region_count_and_mirror_symmetry():
    for n in (100, 101, 103, 1000, 1001):
        pos = np.arange(n, dtype=np.int64) * 500 + 100
        anchors = sq._region_anchors(pos, 16)
        assert len(anchors) == 16  # Never flips 16 <-> 17 on odd n!
        span = int(pos[0] + pos[-1]) + 777
        pos_m = span - pos[::-1]
        anchors_m = sq._region_anchors(pos_m, 16)
        assert_allclose(anchors_m, span - anchors[::-1], rtol=1e-9, atol=1e-9)
        r0f, w0f, r1f, w1f = sq._region_weights(anchors, pos)
        r0m, w0m, r1m, w1m = sq._region_weights(anchors_m, pos_m)
        mat_f = np.zeros((n, 16), dtype=np.float64)
        mat_f[np.arange(n), r0f] += w0f
        mat_f[np.arange(n), r1f] += w1f
        mat_m = np.zeros((n, 16), dtype=np.float64)
        mat_m[np.arange(n), r0m] += w0m
        mat_m[np.arange(n), r1m] += w1m
        assert_allclose(mat_f.sum(axis=1), 1.0, rtol=1e-9, atol=1e-10)
        assert_allclose(mat_m, mat_f[::-1, ::-1], rtol=1e-9, atol=1e-10)


def test_d03_38_material_partition_coordinates_continuous_across_tail_thresholds():
    for thresh in (1.0, 2.5, 3.0, 3.5, 5.0):
        c_lo = np.linspace(0.0, thresh - 1e-3, 1500)
        c_hi = np.linspace(0.0, thresh + 1e-3, 1502)
        _, parts_lo = material.partition_coordinates(c_lo, 1.0, 0.5)
        _, parts_hi = material.partition_coordinates(c_hi, 1.0, 0.5)
        assert min(part[2] for part in parts_hi) >= 0.5
        assert len(parts_lo) == len(parts_hi)
        assert max(abs(a[2] - b[2]) for a, b in zip(parts_lo, parts_hi, strict=True)) < 5e-3
        # Exact telescoping and mirror symmetry on c_hi.
        assert_allclose(sum(w for _, _, w, _ in parts_hi), float(c_hi[-1] - c_hi[0]), rtol=1e-9, atol=1e-10)
        _, rev_parts = material.partition_coordinates(c_hi[-1] - c_hi[::-1], 1.0, 0.5)
        assert_allclose(
            [w for _, _, w, _ in rev_parts], [w for _, _, w, _ in reversed(parts_hi)], rtol=1e-9, atol=1e-10
        )


def test_d03_39_symmetry_primitives_remove_midpoint_and_parity_cliffs():
    # 1) split_symmetric_distances keeps outer buckets intact when a site lands at exact midpoint.
    pts_a = np.array([0.0, 0.9, 1.1, 1.9, 2.1, 2.9, 3.1, 4.0])
    pts_b = np.array([0.0, 0.9, 1.1, 1.9, 2.0, 2.1, 2.9, 3.1, 4.0])
    ba = symmetry.split_symmetric_distances(0, len(pts_a), pts_a, 4.0 - pts_a, 4.0, 4, 4.0)
    bb = symmetry.split_symmetric_distances(0, len(pts_b), pts_b, 4.0 - pts_b, 4.0, 4, 4.0)
    assert ba == [(0, 2), (2, 4), (4, 6), (6, 8)]
    assert bb == [(0, 2), (2, 4), (4, 5), (5, 7), (7, 9)]

    # 2) symmetric_site_cap_split has zero 2<->3 parity oscillation across n=51..60 and is exact palindrome.
    counts = []
    for n in range(51, 61):
        bins = symmetry.symmetric_site_cap_split(0, n, 50)
        sizes = [b - a for a, b in bins]
        assert sum(sizes) == n and max(sizes) <= 50 and min(sizes) >= 17
        assert sizes == sizes[::-1]
        counts.append(len(bins))
    assert counts == [3] * 10

    # 3) symmetric_morgan_bins preserves max span <= limit, mirror symmetry, and stability across limit multiples.
    m_lo = np.linspace(0.0, 0.01999, 200)
    m_hi = np.linspace(0.0, 0.02001, 200)
    s_lo, e_lo = symmetry.symmetric_morgan_bins(m_lo, 0.01)
    s_hi, e_hi = symmetry.symmetric_morgan_bins(m_hi, 0.01)
    assert len(s_lo) == len(s_hi) == 3
    for s, e in zip(s_hi, e_hi, strict=True):
        assert float(m_hi[e - 1] - m_hi[s]) <= 0.01 + 1e-12
    sr, er = symmetry.symmetric_morgan_bins(m_hi[-1] - m_hi[::-1], 0.01)
    assert_array_equal(sr, len(m_hi) - e_hi[::-1])
    assert_array_equal(er, len(m_hi) - s_hi[::-1])


def test_short_outer_hmm_bins_borrow_from_the_centre():
    m = np.linspace(0.0, 0.0101, 102)
    starts, stops = symmetry.symmetric_morgan_bins(m, 0.01)
    assert_array_equal(stops - starts, [34, 34, 34])


def test_taper_uses_the_same_exposure_as_scores_and_keeps_raw_counts():
    positions = np.arange(17, dtype=np.int64) * 500
    config = ReadModelParameters(fold_window_bp=1000, maximum_fit_depth=48)
    counts = np.zeros((2, len(positions), 2), dtype=np.int32)
    counts[0, :, 0] = 48
    counts[1, :, 1] = 49
    mask, _ = calibrate._fold_assignment(positions, config)
    tr, te, d, a, folds, excluded = calibrate.histograms(counts, positions, config)
    assert folds == (mask.sum(), (~mask).sum())
    assert excluded == len(positions)
    _, exposure = calibrate.block_scores(counts, positions, config, d, a, [])
    # One admitted sample. At depth 48 the cubic weight has t = 1/13.
    weight = (3.0 - 2.0 / 13.0) / 169.0
    assert_allclose([tr.sum(), te.sum()], np.asarray(folds) * weight, rtol=1e-9, atol=1e-10)
    assert_allclose(exposure.sum(), te.sum(), rtol=1e-9, atol=1e-10)


def test_short_material_grid_does_not_collapse_nominal_two_unit_axis():
    for span in (1.499, 1.501, 1.999, 2.001, 3.999, 4.001, 5.999, 6.001):
        axis = np.linspace(0., span, 4000)
        _, parts = material.partition_coordinates(axis, 1., .5)
        weights = [entry[2] for entry in parts]
        assert len(parts) >= material.unit_count(span, 1., .5) - 1
        if 1.5 < span < 2.0:
            assert len(parts) == 2
        assert min(weights) >= .5 - 1e-10
        assert_allclose(sum(weights), span, rtol=1e-9, atol=1e-10)
        assert_allclose(weights, weights[::-1], rtol=1e-9, atol=1e-10)
