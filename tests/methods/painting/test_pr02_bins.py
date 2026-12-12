"""PR02: painting bins (reference windows split into fine bins, centres, half-open bp edges, window_index)."""

from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.painting.states import build_bins, build_reference_windows

pytestmark = pytest.mark.method_unit("pr02")


def _positions(rng, n_sites, step_high=5000):
    return np.cumsum(rng.integers(1, step_high, size=n_sites)).astype(np.int64) + 10_000


def _gmap(rate_cm_per_mb=5.0):
    return ChromosomeGeneticMap("c1", default_rate_cm_per_mb=rate_cm_per_mb)


CASES = [
    (1, 5.0, 5000),
    (12, 5.0, 5000),
    (60, 5.0, 5000),
    (100, 5.0, 5000),
    (257, 5.0, 5000),
    (400, 5.0, 2000),
    (1003, 5.0, 1500),
    (500, 25.0, 1500),
    (500, 0.5, 4000),
    (150, 0.0, 500),
]


@pytest.mark.parametrize("n_sites, rate, step_high", CASES)
def test_layout_covers_sites_and_obeys_fine_caps(n_sites, rate, step_high, rng):
    positions = _positions(rng, n_sites, step_high=step_high)
    gmap = _gmap(rate)
    parameters = PaintingParameters()
    bins = build_bins(positions, gmap, parameters)
    assert bins.n_bins >= 1
    assert bins.starts[0] == 0
    assert bins.stops[-1] == n_sites
    np.testing.assert_array_equal(bins.starts[1:], bins.stops[:-1])
    sizes = bins.stops - bins.starts
    assert np.all(sizes >= 1)
    assert np.all(sizes <= parameters.max_bin_sites)
    # Every multi-site bin stays within max(max_bin_morgans, fine_bin_merge_max_morgans) under default coalescing,
    # and strictly within max_bin_morgans when fine-bin coalescing is disabled (min_bin_sites=1).
    morgans = gmap.cumulative_morgans(positions)
    cap_m = max(parameters.max_bin_morgans, parameters.fine_bin_merge_max_morgans)
    for start, stop in zip(bins.starts, bins.stops, strict=True):
        if stop - start > 1:
            assert morgans[stop - 1] - morgans[start] <= cap_m * (1.0 + 1e-9)
    uncoalesced = build_bins(positions, gmap, replace(parameters, min_bin_sites=1))
    for start, stop in zip(uncoalesced.starts, uncoalesced.stops, strict=True):
        if stop - start > 1:
            assert morgans[stop - 1] - morgans[start] <= parameters.max_bin_morgans * (1.0 + 1e-9)
    # window_index is contiguous non-decreasing 0..W-1.
    assert bins.window_index.dtype == np.int64
    assert len(bins.window_index) == bins.n_bins
    assert bins.window_index[0] == 0
    assert np.all(np.diff(bins.window_index) >= 0)
    assert np.all(np.diff(bins.window_index) <= 1)


@pytest.mark.parametrize("n_sites, rate, step_high", CASES)
def test_fine_groups_are_exactly_the_reference_windows(n_sites, rate, step_high, rng):
    positions = _positions(rng, n_sites, step_high=step_high)
    gmap = _gmap(rate)
    parameters = PaintingParameters()
    fine_bins = build_bins(positions, gmap, parameters)
    windows = build_bins(positions, gmap, replace(parameters, reference_grid=True))
    windows_flag = build_bins(positions, gmap, parameters, reference_only=True)
    spans = build_reference_windows(positions, gmap, parameters)
    w_starts = np.array([a for a, _ in spans], dtype=np.int64)
    w_stops = np.array([b for _, b in spans], dtype=np.int64)
    np.testing.assert_array_equal(windows.starts, w_starts)
    np.testing.assert_array_equal(windows.stops, w_stops)
    np.testing.assert_array_equal(windows.starts, windows_flag.starts)
    np.testing.assert_array_equal(windows.stops, windows_flag.stops)
    np.testing.assert_array_equal(windows.window_index, np.arange(windows.n_bins, dtype=np.int64))
    assert fine_bins.n_windows == windows.n_bins
    for w in range(windows.n_bins):
        members = np.flatnonzero(fine_bins.window_index == w)
        assert len(members) >= 1
        assert fine_bins.starts[members[0]] == windows.starts[w]
        assert fine_bins.stops[members[-1]] == windows.stops[w]


@pytest.mark.parametrize("n_sites, rate, step_high", CASES)
def test_centres_and_half_open_edges(n_sites, rate, step_high, rng):
    positions = _positions(rng, n_sites, step_high=step_high)
    bins = build_bins(positions, _gmap(rate))
    expected_centres = np.asarray([positions[a:b].sum() / (b - a) for a, b in zip(bins.starts, bins.stops)])
    # Integer position sums are exact in float64; 1e-6 bp is far below a base pair and far above rounding.
    np.testing.assert_allclose(bins.centers, expected_centres, rtol=0, atol=1e-6)
    edges = bins.edges
    assert edges[0] == positions[0]
    assert edges[-1] == positions[-1] + 1
    inner = (positions[bins.stops[:-1] - 1] + positions[bins.starts[1:]] + 1) // 2
    np.testing.assert_array_equal(edges[1:-1], inner)
    # Half-open: every site of bin b lies in [edges[b], edges[b + 1]).
    site_bin = np.searchsorted(edges, positions, side="right") - 1
    np.testing.assert_array_equal(site_bin, np.repeat(np.arange(bins.n_bins), bins.stops - bins.starts))


def test_empty_component_has_no_bins():
    bins = build_bins(np.zeros(0, dtype=np.int64), _gmap())
    assert bins.n_bins == 0
    assert bins.n_windows == 0
    assert len(bins.edges) == 0
    assert len(bins.window_index) == 0


def test_binning_is_deterministic(rng):
    positions = _positions(rng, 333)
    gmap = _gmap()
    first, second = build_bins(positions, gmap), build_bins(positions.copy(), gmap)
    for name in ("starts", "stops", "centers", "edges", "window_index"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))


@pytest.mark.parametrize(
    "changes",
    [
        dict(max_bin_morgans=0.0),
        dict(max_bin_morgans=-0.001),
        dict(max_bin_sites=0),
        dict(max_bin_sites=-10),
        dict(min_bin_sites=0),
        dict(min_bin_sites=-3),
        dict(fine_bin_merge_max_morgans=-0.001),
        dict(fine_bin_merge_max_morgans=float("nan")),
        dict(reference_window_morgans=0.0),
        dict(reference_window_max_bp=0),
        dict(reference_window_min_bp=300_000, reference_window_max_bp=200_000),
        dict(reference_window_max_sites=0),
        dict(reference_window_min_sites=2000, reference_window_max_sites=1024),
        dict(reference_window_merge_max_morgans=0.001, reference_window_morgans=0.002),
        dict(calibration_fold_min_bp=200_000, calibration_fold_max_bp=100_000),
        dict(calibration_fold_min_sites=0),
        dict(calibration_fold_max_morgans=0.0),
        dict(label_continuity_direction_morgans=-0.001),
    ],
)
def test_invalid_bin_settings_are_refused(changes):
    with pytest.raises(SettingsError):
        PaintingParameters(**changes)


def test_documented_defaults():
    parameters = PaintingParameters()
    assert parameters.max_bin_morgans == 0.00025  # exact: declared default
    assert parameters.max_bin_sites == 64
    assert parameters.min_bin_sites == 5
    assert parameters.fine_bin_merge_max_morgans == 0.005  # exact: declared default
    assert parameters.reference_window_morgans == 0.002
    assert parameters.reference_window_max_bp == 200_000
    assert parameters.reference_window_min_bp == 25_000
    assert parameters.reference_window_max_sites == 1024
    assert parameters.reference_window_min_sites == 25
    assert parameters.reference_window_merge_max_morgans == 0.02
    assert parameters.reference_grid is False
    assert parameters.calibration_fold_max_bp == 100_000
    assert parameters.calibration_fold_min_bp == 10_000
    assert parameters.calibration_fold_min_sites == 15
    assert parameters.calibration_fold_max_morgans == 0.01
    assert parameters.label_continuity_direction_morgans == 0.0005


def test_sparse_fine_bin_coalescing_cuts_1snp_explosion_and_is_noop_on_dense_wgs():
    # Sparse 12 sites/cM chromosome (1,500 sites over 25 Mb at 5 cM/Mb = 125 cM, matching core).
    rng = np.random.default_rng(44110)
    pos_sparse = np.sort(rng.choice(np.arange(1_000, 25_000_000, 100, dtype=np.int64), size=1500, replace=False))
    gmap = _gmap(5.0)
    b_uncoal = build_bins(pos_sparse, gmap, PaintingParameters(min_bin_sites=1))
    b_coal = build_bins(pos_sparse, gmap, PaintingParameters())
    assert b_uncoal.n_bins > 1100
    assert 200 <= b_coal.n_bins <= 350
    assert b_coal.n_windows == b_uncoal.n_windows
    # Exact nesting inside parent reference windows.
    windows = build_bins(pos_sparse, gmap, PaintingParameters(), reference_only=True)
    for w in range(windows.n_bins):
        members = np.flatnonzero(b_coal.window_index == w)
        assert len(members) >= 1
        assert b_coal.starts[members[0]] == windows.starts[w]
        assert b_coal.stops[members[-1]] == windows.stops[w]

    # Dense WGS (>= 5 sites per 0.025 cM fine bin): exact 100% no-op.
    pos_wgs = np.arange(1, 2001, dtype=np.int64) * 200  # 0.001 cM/site -> 25 sites per 0.025 cM bin
    wgs_uncoal = build_bins(pos_wgs, gmap, PaintingParameters(min_bin_sites=1))
    wgs_coal = build_bins(pos_wgs, gmap, PaintingParameters())
    np.testing.assert_array_equal(wgs_coal.starts, wgs_uncoal.starts)
    np.testing.assert_array_equal(wgs_coal.stops, wgs_uncoal.stops)
    np.testing.assert_array_equal(wgs_coal.window_index, wgs_uncoal.window_index)
