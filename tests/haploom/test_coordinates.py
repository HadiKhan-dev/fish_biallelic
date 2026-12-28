"""Independent generating map calculations and exact marker ownership."""

import numpy as np
import pytest

from haploom.coordinates import Chromosome
from haploom.genetic_map import load_map

# Well above interpolation drift, far below one bp on these short fixtures.
TOL = dict(rtol=1e-9, atol=1e-10)


def _map(tmp_path, fallback=3_125_000):
    # The cM origin hides all three different file coordinates in binary64.
    # Each bp contributes 1/32 M outside the file, 2/32 on the first slope,
    # zero over two adjacent pieces and 4/32 on the last slope.
    path = tmp_path / "cross.map"
    path.write_text("".join(f"x p {10**19 + cm} {bp}\n" for bp, cm in (
        (11, 0), (15, 25), (17, 25), (21, 25), (25, 75))))
    return load_map(path, fallback_cm_per_mb=fallback)


def test_sparse_and_dense_markers_use_the_full_extent_and_both_tails(tmp_path):
    source = _map(tmp_path)
    axis = Chromosome(source, "x", 9, 27)
    bp = np.array([[27, 9, 17, 11], [25, 15, 22, 26]])
    ticks = np.array([[28, 0, 10, 2], [26, 10, 14, 27]])
    np.testing.assert_allclose(axis.morgans(bp) * 32, ticks, **TOL)
    np.testing.assert_allclose(axis.length * 32, 28, **TOL)
    for markers in ([9, 27], [12, 14, 15, 18, 21, 23, 26]):
        gaps = source.project("x", markers).intervals_morgans
        np.testing.assert_allclose(np.diff(axis.morgans(markers)), gaps, **TOL)
    # Continuous positions need not be markers, or even integer bp.
    cuts = np.array([[26.75, 9.25, 12.5], [15, 21.25, 24.5]])
    values = np.array([[27.75, .25, 5], [10, 11, 24]]) / 32
    np.testing.assert_allclose(axis.bp(values), cuts, **TOL)
    np.testing.assert_allclose(axis.morgans(cuts), values, **TOL)


def test_clipped_extent_and_plateau_cut_ownership(tmp_path):
    axis = Chromosome(_map(tmp_path), "x", 13, 23)
    # The clipped map rises 1/8 M, stays at that value on [15, 21],
    # then rises 1/4 M. On a cut at 1/8 the marker at 15 has switched.
    np.testing.assert_allclose(axis.length, 3 / 8, **TOL)
    cuts = axis.bp([3 / 8, 1 / 8, 1 / 4, 1 / 8, 0])
    np.testing.assert_allclose(cuts, [23, 15, 22, 15, 13], **TOL)
    np.testing.assert_array_equal(axis.first_at([3 / 8, 1 / 8, 1 / 4, 1 / 8, 0]), [23, 15, 22, 15, 13])
    # The plateau is an exact binary fraction. Even the next representable
    # event above it must fall after its final base.
    above = np.nextafter(1 / 8, np.inf)
    assert axis.first_at(above) == 22
    assert axis.bp(above) > 21
    assert axis.first_at(1) == 24


def test_integer_lookup_matches_an_enumerated_forward_grid(tmp_path):
    path = tmp_path / "irregular.map"
    path.write_text("x a 0 7\nx b 0.8 82\nx c 0.8 90\nx d 3.4 209\n")
    axis = Chromosome(load_map(path, fallback_cm_per_mb=2.3), "x", 1, 221)
    grid = axis.morgans(np.arange(1, 222))
    # Search the exact stored forward grid on both sides of every tie.
    # No rounded output is pinned to a particular arithmetic evaluation.
    targets = np.stack((grid, np.nextafter(grid, np.inf), np.nextafter(grid, -np.inf)))[:, ::-1]
    expected = np.searchsorted(grid, targets) + 1
    actual = axis.first_at(targets)
    assert actual.dtype == np.int64
    np.testing.assert_array_equal(actual, expected)
    valid = (targets >= 0) & (targets <= axis.length)
    np.testing.assert_array_equal(np.ceil(axis.bp(targets[valid])).astype(np.int64), expected[valid])


def test_zero_fallback_plateau_at_each_end_and_one_point(tmp_path):
    source = _map(tmp_path, fallback=0)
    axis = Chromosome(source, "x", 2, 30)
    np.testing.assert_allclose(axis.bp([0, .0625, .75]), [2, 12, 25], **TOL)
    np.testing.assert_array_equal(axis.first_at([.75, -.1, 1]), [25, 2, 31])
    for name, start, end in (("y", 5, 31), ("x", 16, 20), ("x", 13, 13)):
        flat = Chromosome(source, name, start, end)
        np.testing.assert_allclose([flat.morgans(end), flat.length, flat.bp(0)], [0, 0, start], **TOL)
        np.testing.assert_array_equal(flat.first_at([-.1, 0, .1]), [start, start, end + 1])
        assert flat.morgans([]).size == flat.bp([]).size == flat.first_at([]).size == 0
        with pytest.raises(ValueError):
            flat.bp(.1)


def test_sparse_queries_across_a_large_span_and_near_int64_limit():
    source = load_map(None, fallback_cm_per_mb=1_562_500)  # 1/64 M per bp
    start = 2**63 - 66
    axis = Chromosome(source, "x", start, start + 64)
    bp = np.array([start + 64, start, start + 1], np.uint64)
    np.testing.assert_allclose(axis.morgans(bp), [1, 0, 1 / 64], **TOL)
    np.testing.assert_array_equal(axis.first_at([1, 0, 1 / 64, 2]), [start + 64, start, start + 1, start + 65])
    huge = Chromosome(source, "x", 1, 2**63 - 2)
    # Many neighbouring integer bases share the rounded terminal value.
    # The result has to straddle the requested threshold exactly.
    reached = huge.first_at(huge.length)
    assert huge.morgans(reached - 1) < huge.length <= huge.morgans(reached)


def test_subnormal_slope_keeps_the_whole_rise(tmp_path):
    path = tmp_path / "tiny.map"
    path.write_text("x a 0 10\nx b 3e-314 100000010\n")
    with np.errstate(all="raise"):
        source = load_map(path, fallback_cm_per_mb=3e-316)
        for name in ("x", "missing"):
            axis = Chromosome(source, name, 10, 100_000_010)
            # Rescale the independently known mass before applying tolerance.
            np.testing.assert_allclose(axis.morgans(axis.last) / 3e-316, 1, **TOL)
            np.testing.assert_allclose(axis.bp(axis.length), axis.last, **TOL)


@pytest.mark.parametrize("first,last", [(0, 1), (1, 0), (3, 2), (1, 2.5), (True, 2), (1, 2**63 - 1)])
def test_invalid_chromosome_extents(first, last):
    with pytest.raises(ValueError):
        Chromosome(load_map(None, fallback_cm_per_mb=2), "x", first, last)
