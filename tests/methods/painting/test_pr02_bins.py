"""PR02: painting bins (reference windows split into fine bins, centres, half-open bp edges)."""

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.painting.states import build_bins

pytestmark = pytest.mark.method_unit("pr02")


def _near_equal(total, parts):
    """np.array_split sizes: the first total mod parts runs hold one extra site."""
    base, extra = divmod(total, parts)
    return [base + 1] * extra + [base] * (parts - extra)


def _reference_sizes(n_sites, fine, reference):
    windows = max(1, n_sites // reference)
    per_window = reference // fine if n_sites >= reference else max(1, n_sites // fine)
    sizes = []
    for window in _near_equal(n_sites, windows):
        sizes.extend(_near_equal(window, per_window))
    return np.asarray(sizes)


def _positions(rng, n_sites):
    return np.cumsum(rng.integers(1, 5000, size=n_sites)).astype(np.int64) + 10_000


CASES = [
    (1, 25, 100),
    (24, 25, 100),
    (60, 25, 100),
    (99, 25, 100),
    (100, 25, 100),
    (101, 25, 100),
    (257, 25, 100),
    (399, 25, 100),
    (1003, 25, 100),
    (77, 10, 30),
    (1000, 100, 100),
    (150, 7, 21),
]


@pytest.mark.parametrize("n_sites, fine, reference", CASES)
def test_layout_matches_documented_rule(n_sites, fine, reference, rng):
    positions = _positions(rng, n_sites)
    bins = build_bins(positions, fine, reference)
    sizes = _reference_sizes(n_sites, fine, reference)
    np.testing.assert_array_equal(bins.stops - bins.starts, sizes)
    np.testing.assert_array_equal(bins.starts[0], 0)
    np.testing.assert_array_equal(bins.stops[-1], n_sites)
    np.testing.assert_array_equal(bins.starts[1:], bins.stops[:-1])


@pytest.mark.parametrize("n_sites, fine, reference", [case for case in CASES if case[0] >= case[2]])
def test_fine_groups_are_exactly_the_reference_windows(n_sites, fine, reference, rng):
    positions = _positions(rng, n_sites)
    fine_bins = build_bins(positions, fine, reference)
    windows = build_bins(positions, reference, reference)
    group = reference // fine
    assert fine_bins.n_bins == group * windows.n_bins
    np.testing.assert_array_equal(fine_bins.starts[::group], windows.starts)
    np.testing.assert_array_equal(fine_bins.stops[group - 1 :: group], windows.stops)
    # The painting at snps_per_bin = reference_snps_per_bin has the windows as its bins.
    np.testing.assert_array_equal(windows.stops - windows.starts, _near_equal(n_sites, max(1, n_sites // reference)))


@pytest.mark.parametrize("n_sites, fine, reference", CASES)
def test_centres_and_half_open_edges(n_sites, fine, reference, rng):
    positions = _positions(rng, n_sites)
    bins = build_bins(positions, fine, reference)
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
    bins = build_bins(np.zeros(0, dtype=np.int64), 25, 100)
    assert bins.n_bins == 0
    assert len(bins.edges) == 0


def test_binning_is_deterministic(rng):
    positions = _positions(rng, 333)
    first, second = build_bins(positions, 25, 100), build_bins(positions.copy(), 25, 100)
    for name in ("starts", "stops", "centers", "edges"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))


@pytest.mark.parametrize(
    "changes",
    [
        dict(snps_per_bin=30, reference_snps_per_bin=100),  # the fine target must divide the reference target
        dict(snps_per_bin=1, reference_snps_per_bin=1),
        dict(snps_per_bin=0, reference_snps_per_bin=100),
        dict(snps_per_bin=-25, reference_snps_per_bin=100),
    ],
)
def test_invalid_bin_settings_are_refused(changes):
    with pytest.raises(SettingsError):
        PaintingParameters(**changes)


def test_documented_defaults():
    parameters = PaintingParameters()
    assert (parameters.snps_per_bin, parameters.reference_snps_per_bin) == (25, 100)
