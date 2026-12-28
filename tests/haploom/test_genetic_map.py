"""Hand-integrated map distances and consequences for two independent consumers."""

from math import exp, log

import numpy as np
import pytest

from haploom.genetic_map import load_map
from haploom.simulation import simulate_cross
from haploom.transmission import transmission

SITES = np.array([200_000, 1_500_000, 2_000_000, 3_750_000, 6_000_000, 6_500_000, 8_400_000, 9_200_000])
KNOTS = ((1_000_000, 10), (2_000_000, 14), (4_000_000, 14), (6_000_000, 14), (8_000_000, 26))
GAPS = [.04, .02, 0, 0, .03, .10, .02]
TAILS = [800_000, 0, 0, 0, 0, 400_000, 800_000]
# Above roundoff and well below one bp at 2.5 cM/Mb. Check zero support separately.
TOL = dict(rtol=1e-9, atol=1e-10)


def _check(result, gaps, uncovered):
    assert result.intervals_morgans.dtype == np.float64
    assert result.fallback_bp.dtype == np.int64
    np.testing.assert_array_equal(result.fallback_bp, uncovered)
    np.testing.assert_array_equal(result.intervals_morgans > 0, np.asarray(gaps) > 0)
    np.testing.assert_allclose(result.intervals_morgans, gaps, **TOL)


def _combined(tmp_path, knots=KNOTS, rate=2.5):
    path = tmp_path / "map.tsv"
    path.write_text("\ufeff# cumulative\n\nCHROMOSOME position_bp map_cm\n"
                    + "".join(f"chr1\t{bp}\t{cm}\n" for bp, cm in knots))
    return load_map(path, fallback_cm_per_mb=rate)


def test_irregular_sites_both_tails_and_arbitrary_map_origin(tmp_path):
    # Slopes in cM/Mb are 2.5, 4, 0, 0, 6, 2.5. The first gap covers
    # .8 Mb of tail and .5 Mb at 4, the penultimate 1.5 at 6 and .4 of tail.
    sites = SITES.copy()
    normal = _combined(tmp_path)
    _check(normal.project("chr1", sites), GAPS, TAILS)
    _check(normal.project("chr1", sites[[0, -1]]), [.21], [2_000_000])
    _check(normal.project("chr1", [1]), [], [])
    np.testing.assert_array_equal(sites, SITES)
    # First marker now has a negative absolute coordinate.
    shifted = _combined(tmp_path, [(bp, cm - 10) for bp, cm in KNOTS])
    _check(shifted.project("chr1", sites), GAPS, TAILS)
    zero = _combined(tmp_path, rate=0)
    _check(zero.project("chr1", sites), [.02, .02, 0, 0, .03, .09, 0], TAILS)
    _check(zero.project("1", [1, 11]), [0], [10])


def test_missing_contig_is_distinct_from_flat_or_mapped(tmp_path):
    path = tmp_path / "cross.map"
    path.write_text("chr1 a 3 0\nchr2 a 1 0\nchr1 b 3 8000000\nchr2 b 17 8000000\n")
    with pytest.warns(UserWarning):
        maps = load_map(path, fallback_cm_per_mb=2.5)
    _check(maps.project("chr1", [1_000_000, 9_000_000]), [.025], [1_000_000])
    _check(maps.project("chr2", [1_000_000, 9_000_000]), [.165], [1_000_000])
    for source in (maps, load_map(None, fallback_cm_per_mb=2.5)):
        _check(source.project("1", SITES), [.0325, .0125, .04375, .05625, .0125, .0475, .02], np.diff(SITES))
        _check(source.project("1", [2**53, 2**53 + 1]), [2.5e-8], [1])


@pytest.mark.parametrize("header", [
    "position COMBINED_rate(cM/Mb) Genetic_Map(cM)",
    "position Rate(cM/Mb) Map(cM)",
    "physical_bp rate_cM/Mb cumulative_cM",
])
def test_assigned_shapeit_uses_cumulative_column(tmp_path, header):
    path = tmp_path / "one.txt"
    path.write_text(header + "\n" + "".join(f"{bp} 99 {cm}\n" for bp, cm in KNOTS))
    _check(load_map({"chr1": path}, fallback_cm_per_mb=2.5).project("chr1", SITES), GAPS, TAILS)
    with pytest.raises(ValueError):
        load_map(path, fallback_cm_per_mb=2.5)


def test_tiny_slope_and_true_plateau_have_different_support(tmp_path):
    # Each bp of the rise adds less than half an ulp at the absolute 1 M
    # origin. Subtracting rounded cumulative coordinates erases a real path.
    top = "100.000000059604644775390625"  # Exactly 100 + 2**-24 cM.
    maps = _combined(tmp_path, [(1_000_000, 100), (11_000_000, top), (12_000_000, top)])
    d = 2**-24 / 1e9
    panel = (((0, 0), (1, 1)),)
    forced = (((1, 0), (0, 1)),)
    for sites in ([1_000_000, 1_000_001], [10_999_999, 11_000_001]):
        gaps = maps.project("chr1", sites).intervals_morgans
        np.testing.assert_allclose(gaps / d, [1], **TOL)
        result = transmission(panel, gaps, forced, (1,))
        # One admissible start, odd Poisson mass d + O(d²).
        np.testing.assert_allclose(result.panel_log_likelihood, [log(d / 2)], **TOL)
        np.testing.assert_allclose(result.change_probability, [1], **TOL)
    plateau = maps.project("chr1", [11_000_000, 11_000_001])
    _check(plateau, [0], [0])
    with pytest.raises(ValueError):
        transmission(panel, plateau.intervals_morgans, forced, (1,))


def test_neutral_marker_insertion_preserves_endpoint_evidence(tmp_path):
    maps = _combined(tmp_path)
    p = (1 - exp(-.42)) / 2  # Odd Poisson count across the hand-integrated .21 M.
    mass = .09 * (1 - p) + .41 * p
    for sites in (SITES[[0, -1]], SITES):
        gaps = maps.project("chr1", sites).intervals_morgans
        n = len(sites)
        flanks = [(.9, .1)] + [(1, 1)] * (n - 2) + [(.1, .9)]
        result = transmission([([0] * n, [1] * n)], gaps, [flanks, [(1, 1)] * n], [1])
        np.testing.assert_allclose(result.panel_log_likelihood, [log(mass)], **TOL)
        np.testing.assert_allclose(result.change_probability, [.41 * p / mass, p], **TOL)


def test_inserted_sites_sample_the_same_meiosis(tmp_path):
    # Stretch the map 100-fold to exercise many actual arrivals and a long plateau.
    maps = _combined(tmp_path, [(bp, 100 * cm) for bp, cm in KNOTS], rate=250)

    def draw(sites):
        founder = np.tile([0, 1], (len(sites), 1))
        return simulate_cross(
            seed=31, replicate=17, contig="chr1", positions_bp=sites,
            intervals_morgans=maps.project("chr1", sites).intervals_morgans,
            founders={"P": founder, "Q": founder}, offspring=[("H", "P", "Q")],
            observed=[("H", "x", 1)], error_rate=0,
        )

    _, sparse = draw(SITES[[0, -1]])
    _, dense = draw(SITES)
    np.testing.assert_allclose(dense.intervals_morgans, [4, 2, 0, 0, 3, 10, 2], **TOL)
    np.testing.assert_array_equal(dense.start_copy, sparse.start_copy)
    np.testing.assert_array_equal(dense.origins[:, [0, -1]], sparse.origins)
    offsets = np.array([0, 4, 6, 6, 6, 9, 19, 21])
    for slot, events in enumerate(dense.crossovers_morgans[0]):
        assert len(events) > 0
        np.testing.assert_allclose(events, sparse.crossovers_morgans[0][slot], **TOL)
        hits = (events[:, None] <= offsets).sum(axis=0)
        copies = (dense.start_copy[0, slot] + hits) % 2
        np.testing.assert_array_equal(dense.origins[2, :, slot], 2 * slot + copies)
        np.testing.assert_array_equal(dense.alleles[2, :, slot], copies)


@pytest.mark.parametrize("rows", [
    "a m 0 1\na n 1__2 1000001",
    "", "a m 0 1", "a m 0 1\na n 1 1", "a m 0 2\na n 1 1", "a m 2 1\na n 1 2",
    "a m 0 -1\na n 1 2", "a m nan 1\na n 1 2", "a m 0 1.5\na n 1 2", "a 1 0\na 2 1",
    "b m 0 1\nb n 1 2", "position Rate(cM/Mb) Map(cM)\n1 -1 0\n2 3 1",
])
def test_supplied_bad_map_cannot_be_treated_as_missing(tmp_path, rows):
    path = tmp_path / "bad.map"
    path.write_text(rows)
    with pytest.raises(ValueError):
        load_map({"a": path}, fallback_cm_per_mb=1)


@pytest.mark.parametrize("rate", [-1, float("nan"), float("inf"), True, 10**309])
def test_invalid_rate(rate):
    with pytest.raises(ValueError):
        load_map(None, fallback_cm_per_mb=rate)


@pytest.mark.parametrize("sites", [
    [], [0, 1], [1, 1], [True, 2], [1.5, 2], np.array([2, 1], dtype=np.uint64),
    np.ma.array([1, 2], mask=[False, True]), np.array([1, 2**63], dtype=np.uint64),
])
def test_invalid_markers(sites):
    with pytest.raises(ValueError):
        load_map(None, fallback_cm_per_mb=1).project("chr1", sites)
