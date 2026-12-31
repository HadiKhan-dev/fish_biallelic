"""Exact small integer-bp laws for ascertainment, profile and spurious sites."""

from itertools import permutations

import numpy as np
import pytest

from haploom.coordinates import Chromosome
from haploom.genetic_map import load_map
from haploom.sites import _kernels, _probabilities, _profile, _race, draw_sites


def _flat(first, last):
    return Chromosome(load_map(None, fallback_cm_per_mb=0), "c", first, last)


def _draw(axis, intervals, **options):
    return draw_sites(axis, intervals, options, np.random.default_rng(17), np.random.default_rng(19))


def test_carried_changes_within_two_plateaus_and_at_terminal_base(tmp_path):
    path = tmp_path / "map.tsv"
    path.write_text("chromosome position_bp map_cm\nc 7 11\nc 9 13\nc 15 13\nc 18 16\nc 20 16\n")
    axis = Chromosome(load_map(path, fallback_cm_per_mb=5), "c", 7, 20)
    x, end = axis.morgans([9, 20])
    tree = ([0, x / 3, 2 * x / 3, x, x, x, x, end, end],
            [7, -np.inf, -np.inf, -np.inf, 10.25, 12, 14.9, -np.inf, 20],
            [1, 0, 1, 0, 1, 0, 1, 0, 1])
    grid = np.arange(7, 21)
    expected = [7, 11, 15, 16, 17, 20]
    bp, null, dropped = _draw(axis, tree, positions=grid)
    np.testing.assert_array_equal(bp, expected)
    np.testing.assert_array_equal(dropped, np.setdiff1d(grid, expected))
    assert not null.any() and null.dtype == bool and bp.dtype == dropped.dtype == np.int64
    bp, _, _ = _draw(axis, tree, count=len(expected))
    np.testing.assert_array_equal(bp, expected)
    with pytest.raises(ValueError, match="capacity"):
        _draw(axis, tree, count=len(expected) + 1)


def test_overlay_applies_all_coincident_knots_before_scoring():
    a = np.array([12, 15, 21, 21, 41, 42])
    b = np.array([12, 12, 16, 21, 32, 42, 42])
    x = np.arange(len(a), dtype=float)
    y = np.array([0., -np.inf, 0., -np.inf, 0., -np.inf, 0.])
    starts, log = _kernels()[3](a, x, b, y)
    cuts = np.union1d(a, b)
    np.testing.assert_array_equal(starts, cuts)
    expected = x[np.searchsorted(a, cuts, side="right")-1] + y[np.searchsorted(b, cuts, side="right")-1]
    # Above addition-order noise and well below a meaningful score change.
    np.testing.assert_allclose(log, expected, rtol=1e-8, atol=1e-9)


def test_exact_weighted_race_subset_probabilities():
    # Enumerate every ordered result by successive weighted sampling and
    # compare *joint* unordered subset masses. This also tests draws with
    # two of three members selected from the same run.
    weights = np.array([1, 1, 1, 4, 4])
    expected = np.zeros(32)
    for order in permutations(range(5), 3):
        remaining, probability = weights.sum(), 1.0
        for i in order:
            probability *= weights[i] / remaining
            remaining -= weights[i]
        expected[sum(1 << i for i in order)] += probability

    locate = _kernels()[2]
    starts, widths = np.array([1, 4]), np.array([3, 2])
    log_rate = np.log([1.0, 4.0])
    rng = np.random.Generator(np.random.Philox(941))

    def trial():
        hits = _race(widths, log_rate, 3, rng)
        bp = locate(starts, widths, hits, rng)
        return np.bitwise_or.reduce(1 << (bp - 1))

    trials = 16_000
    hist = np.bincount(np.fromiter((trial() for _ in range(trials)), dtype=int), minlength=32)
    assert not hist[expected == 0].any()
    # At this trial count the largest individual SE is below .004.
    np.testing.assert_allclose(hist / trials, expected, atol=0.018, rtol=0)


@pytest.mark.parametrize("p", [0.25, 0.5, 0.997])
def test_density_uses_finite_clock_threshold_including_near_saturation(p):
    # The second run has twice the rate so its survival probability squares.
    widths = np.array([4, 2])
    expected = np.array([p, 1 - (1 - p) ** 2])
    target = widths @ expected
    for shift in (-730.0, 0.0, 700.0):
        actual = _probabilities(widths, np.log([1, 2]) + shift, target)
        # Allow numerical root finding and translation of log weights.
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-9)


def test_density_counts_include_zero_and_target_the_whole_extent():
    axis = _flat(101, 120)
    tree = ([0, 0], [101, 111], [0, 7])
    # Ten eligible bp across 20 total. A density of 250k/Mb gives an
    # expected five draws, hence a binomial probability of 1/2.
    rng, reference = np.random.default_rng(23), np.random.default_rng(23)
    expected = reference.binomial(10, 0.5)
    bp, _, _ = draw_sites(axis, tree, {"per_mb": 250_000}, np.random.default_rng(3), rng)
    assert len(bp) == expected and np.all((111 <= bp) & (bp <= 120))
    assert not _draw(axis, tree, per_mb=1e-6)[0].size
    with pytest.raises(ValueError, match="capacity"):
        _draw(axis, tree, per_mb=500_000)


def test_cascade_alignment_on_partial_cells_at_all_five_scales():
    axis = _flat(99_985, 100_012)
    sigmas = (0.9, 0.6, 0.7, 0.6, 0.45)
    starts, rates = _profile(axis, "cascade", sigmas, 0, 1, np.random.default_rng(42))
    rng = np.random.default_rng(42)
    grid = np.arange(axis.first, axis.last + 1)
    expected = np.zeros(len(grid))
    for scale, sigma in zip([10, 100, 1_000, 10_000, 100_000], sigmas, strict=True):
        cells = (grid - 1) // scale
        z = rng.standard_normal(cells[-1] - cells[0] + 1)
        expected += sigma * z[cells - cells[0]] - sigma**2 / 2
    log_rate = rates[np.searchsorted(starts, grid, side="right") - 1]
    # Relative log intensities remove the common mean-one normalization.
    np.testing.assert_allclose(log_rate - log_rate[0], expected - expected[0], atol=1e-10, rtol=1e-9)


def test_stationary_mask_joint_coverage_at_left_boundary():
    rng = np.random.default_rng(439)
    mask = _kernels()[0]
    # Poisson exclusion at both endpoints of [11, 14] subtracts the
    # shared intensity h exp(-3 / mean) from the two marginal intensities.
    fraction, mean = 0.4, 3.0
    h = -np.log1p(-fraction)
    neither = np.exp(-h * (2 - np.exp(-3 / mean)))
    one = 1 - fraction - neither
    expected = [neither, one, one, fraction - one]

    def trial():
        edges = mask(11, 15, fraction, mean, rng)
        return 0 if not edges.size else int(edges[0] == 11) + 2 * int(edges[-1] == 15)

    trials = 16_000
    hist = np.bincount(np.fromiter((trial() for _ in range(trials)), dtype=int), minlength=4)
    # Each indicator has SE <= .004. An independent mask at each bp
    # would change the probability of neither endpoint by more than .07.
    np.testing.assert_allclose(hist / trials, expected, atol=0.019, rtol=0)


def test_both_races_respect_every_mask_edge_and_replay():
    axis = _flat(7, 300)
    tree = ([0], [7], [3])
    edges = _kernels()[0](7, 301, 0.5, 4.0, np.random.default_rng(17))
    grid = np.arange(7, 301)
    for a, b in edges.reshape(-1, 2):
        grid = grid[(grid < a) | (grid >= b)]
    assert 10 < len(grid) < 280
    options = dict(profile="cascade", sigmas=[0] * 5, masked_fraction=0.5, masked_mean_bp=4,
                   count=len(grid), spurious_fraction=0.5)
    bp, null, _ = _draw(axis, tree, **options)
    np.testing.assert_array_equal(bp, grid)
    assert null.sum() == (len(grid) + 1) // 2
    np.testing.assert_array_equal(null, _draw(axis, tree, **options)[1])
    with pytest.raises(ValueError, match="capacity"):
        _draw(axis, tree, **(options | {"count": len(grid) + 1}))


def test_spurious_half_up_allocation_reserves_even_dropped_positions(tmp_path):
    axis = _flat(1, 5)
    tree = ([0, 0], [1, 2], [1, 0])
    path = tmp_path / "positions.txt"
    path.write_text("1 2\n3\n")
    bp, null, dropped = _draw(axis, tree, positions=path, spurious_fraction=0.6)
    # 0.6 / 0.4 is exactly one and a half. Only two unlisted bp remain.
    np.testing.assert_array_equal(bp, [1, 4, 5])
    np.testing.assert_array_equal(null, [False, True, True])
    np.testing.assert_array_equal(dropped, [2, 3])
    with pytest.raises(ValueError, match="capacity"):
        _draw(axis, tree, positions=path, spurious_fraction=0.75)
    path.write_text("1 3.5")
    with pytest.raises(ValueError, match="integer"):
        _draw(axis, tree, positions=path)


def test_one_point_no_segregation_can_be_entirely_spurious():
    axis, tree = _flat(41, 41), ([0], [41], [0])
    bp, null, dropped = _draw(axis, tree, count=1, spurious_fraction=0.5)
    assert bp.tolist() == [41] and null.tolist() == [True] and not dropped.size
    bp, _, dropped = _draw(axis, tree, positions=[41])
    assert not bp.size and dropped.tolist() == [41]


def test_sparse_race_over_large_bp_range_preserves_rare_runs_after_saturation():
    axis = _flat(1, 10**11)
    tree = ([0, 0], [1, 11], [1e300, 1e-300])
    bp, _, _ = _draw(axis, tree, count=256)
    assert len(bp) == 256 and np.all(np.diff(bp) > 0)
    np.testing.assert_array_equal(bp[:10], np.arange(1, 11))
    assert bp.max() <= axis.last


@pytest.mark.parametrize("options", [
    {}, {"count": 0}, {"count": True}, {"count": 1.5}, {"count": 3, "per_mb": 1},
    {"positions": [1], "profile": "cascade"}, {"positions": [1, 1]}, {"positions": [4, 3]},
    {"positions": [1.7]}, {"positions": [7]}, {"per_mb": np.inf}, {"count": 2, "masked_fraction": 1},
    {"count": 2, "sigmas": [0, 1, 2]}, {"count": 2, "spurious_fraction": 1},
    {"count": 2, "variant_against": "first"},
])
def test_invalid_site_designs(options):
    with pytest.raises(ValueError):
        _draw(_flat(1, 5), ([0], [1], [1]), **options)
