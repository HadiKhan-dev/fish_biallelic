"""Short-gap intensity and mass checks for the intermittent read-loss diagnostic."""

from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.shared.read_loss import _anchored_shape, _matched_intensity, check_zero_loss
from haplotype_reconstruction.science.shared.reads import ReadSurvival


def test_matched_intensity_conditions_on_whole_contig_depth_and_counts_reused_endpoints():
    depth = np.array([[1, 4, 2, 0, 7, 3, 4], [2, 1, 2, 2, 1, 2, 1], [5, 1, 4, 1, 0, 2, 3],
                      [3, 2, 0, 5, 0, 2, 1]], dtype=np.int32)
    positions = np.array([2, 3, 5, 1500, 2501, 2502, 4500])
    short = np.array([0, 1, 4])
    out = _matched_intensity(depth, np.arange(4), positions, short, 1000, map)
    # Enumerate the ordered pair endpoints, counting site 3 twice. A long-gap
    # block still contributes to the sample depth totals used in the contrast.
    endpoints = [0, 1, 1, 2, 4, 5]
    total_depths = [int(row.sum()) for row in depth]
    within = sum(int(depth[row, site]) * (int(depth[row, site]) - 1)
                 for row in range(len(depth)) for site in endpoints)
    between = 2 * sum(int(depth[a, site]) * int(depth[b, site])
                      for a, b in combinations(range(len(depth)), 2) for site in endpoints)
    factor = sum(value * value for value in total_depths) / (
        2 * sum(a * b for a, b in combinations(total_depths, 2))
    )
    exposure = sum(int(depth[:, site].sum()) for site in endpoints)
    assert out["endpoints"] == 6 and out["physical_blocks"] == 4 and out["supported_blocks"] == 2
    assert out["endpoint_exposure"] == exposure
    assert out["excess"] == pytest.approx((within - factor * between) / exposure, abs=1e-10)
    assert 0 < out["sample_se"] < 10 and 0 < out["block_se"] < 10


def test_no_depth_increment_selects_the_longest_covering_length():
    depth = np.repeat([[4], [8], [11]], 7, axis=1)
    gaps = np.array([1, 2, 5, 1, 3, 7])
    edges = np.array([0.5, 2.5, 4.5, 9.5])
    grid = np.array([3.0, 8.0, 18.0, 40.0])
    masses = _anchored_shape(depth, np.arange(3), gaps, edges, grid, 0.1, map)
    # Overlap increases with fragment length in all observed gap bins. The
    # highest candidate is the unique closest value to constant sampled depth.
    assert_allclose(masses, [0, 0, 0, 1], atol=1e-7)
    one_bin = _anchored_shape(depth, np.arange(3), np.ones(6), edges, grid, 0.1, map)
    assert one_bin is None


def test_zero_loss_is_retained_when_nearby_read_depths_have_no_loss_signal():
    params = ReadStateParameters(loss_cluster_bp=1000)
    cluster_starts = np.arange(5) * 2000
    positions = (cluster_starts[:, None] + [10, 11, 13, 14, 16, 17]).ravel()
    depth = np.repeat([[5], [9], [13]], len(positions), axis=1)
    law = ReadSurvival(np.array([10.0, 30.0]), np.array([0.0, 1.0 / 30]), 0.0, "fitted")
    kept, report = check_zero_loss(law, depth, np.arange(3), positions, np.array([0., 2., 4., 2000.]), params, 3)
    assert kept is law
    assert report["status"] == "zero_supported_or_unresolved"
    assert report["physical_blocks"] == 5 and report["quartets"] == 15
    # All within-block depth increments are zero by construction.
    assert report["paired_loss"] == report["quartet_loss"] == 0.0
