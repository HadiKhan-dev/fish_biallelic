"""EC27 (docs/methods/genetic_map.md): one working map per contig, piecewise-linear cumulative Morgans between strictly
increasing knots, continuous tails at the fallback rate, direct distance when map-free, files read without sorting or
repair, a semantic identity, and the expm1 Haldane fraction."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap, GeneticMapSet
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.shared.recombination import haldane_fraction
from haplotype_reconstruction.stages.inputs.genetic_map import load_genetic_maps

pytestmark = pytest.mark.method_unit("ec27")

# Map coordinates are sums and products of a few float64 values of order 1e-8..1: 1e-12 relative is far above
# rounding and far below any genetic distance that matters (1e-12 Morgans).
RTOL = 1e-9

KNOTS_BP = np.array([1_000.0, 11_000.0, 31_000.0, 41_000.0])
KNOTS_CM = np.array([0.5, 1.5, 1.5, 4.5])  # a zero-rate plateau between 11 kb and 31 kb


def _map(rate=5.0):
    return ChromosomeGeneticMap("chr1", KNOTS_BP, KNOTS_CM, default_rate_cm_per_mb=rate)


def test_knots_and_linear_interpolation():
    gmap = _map()
    assert_allclose(gmap.cumulative_morgans(KNOTS_BP), KNOTS_CM / 100.0, rtol=RTOL)
    # halfway between the first two knots: 1.0 cM; a quarter into the last interval: 1.5 + 0.75 cM
    assert_allclose(gmap.cumulative_morgans(np.array([6_000.0, 33_500.0])), [0.010, 0.0225], rtol=RTOL)
    assert_allclose(gmap.cumulative_morgans(20_000.0), 0.015, rtol=RTOL)  # on the plateau


def test_tails_extend_continuously_at_the_fallback_rate():
    rate = 7.0  # cM/Mb
    gmap = _map(rate)
    per_bp = rate / 1e8  # Morgans per bp
    left, right = np.array([0.0, 500.0]), np.array([41_000.0, 141_000.0])
    assert_allclose(gmap.cumulative_morgans(left), 0.005 - (1_000.0 - left) * per_bp, rtol=RTOL)
    assert_allclose(gmap.cumulative_morgans(right), 0.045 + (right - 41_000.0) * per_bp, rtol=RTOL)
    # continuity at both knots, from either side (1e-6 bp * 1e-6 Morgans/bp = 1e-12 Morgans)
    for knot in (KNOTS_BP[0], KNOTS_BP[-1]):
        inside = gmap.cumulative_morgans(knot)
        assert_allclose(gmap.cumulative_morgans(knot - 1e-6), inside, rtol=0, atol=1e-10)
        assert_allclose(gmap.cumulative_morgans(knot + 1e-6), inside, rtol=0, atol=1e-10)


def test_left_tail_can_be_negative_but_ordered_intervals_are_not():
    gmap = ChromosomeGeneticMap("c", [10_000.0, 20_000.0], [0.0, 1.0])
    assert gmap.cumulative_morgans(0.0) < 0.0
    assert gmap.interval_morgans(0.0, 10_000.0) > 0.0


def test_map_free_contig_uses_direct_interval_distance():
    gmap = ChromosomeGeneticMap("free", default_rate_cm_per_mb=3.0)
    assert not gmap.has_map
    assert_allclose(gmap.interval_morgans(1_000.0, 2_001_000.0), 2e6 * 3.0 / 1e8, rtol=RTOL)
    assert_allclose(gmap.cumulative_morgans(np.array([0.0, 1e6])), [0.0, 0.03], rtol=RTOL)
    assert_allclose(gmap.fallback_bp(10.0, 110.0), 100.0, rtol=RTOL)


def test_interval_is_difference_of_cumulative_and_refuses_reversed_intervals():
    gmap = _map()
    left = np.array([0.0, 5_000.0, 12_000.0, 40_000.0])
    right = np.array([2_000.0, 35_000.0, 30_000.0, 90_000.0])
    assert_allclose(
        gmap.interval_morgans(left, right),
        gmap.cumulative_morgans(right) - gmap.cumulative_morgans(left),
        rtol=RTOL,
    )
    with pytest.raises(ValueError):
        gmap.interval_morgans(2.0, 1.0)


def test_fallback_rate_changes_only_the_tails():
    """A map file's own distances are never rescaled: only map-free contigs and stretches beyond the knots move."""
    slow, fast = _map(1.0), _map(9.0)
    assert_allclose(slow.interval_morgans(1_000.0, 41_000.0), fast.interval_morgans(1_000.0, 41_000.0), rtol=RTOL)
    assert fast.interval_morgans(41_000.0, 141_000.0) > slow.interval_morgans(41_000.0, 141_000.0)
    # fallback_bp measures exactly the parts outside the knots
    assert_allclose(slow.fallback_bp(0.0, 141_000.0), 1_000.0 + 100_000.0, rtol=RTOL)
    # Tolerance above float ULP/FMA/SIMD drift, well below 1 bp scale.
    assert_allclose(slow.fallback_bp(2_000.0, 40_000.0), 0.0, rtol=RTOL, atol=1e-10)
    swapped = slow.with_fallback_rate(9.0)
    np.testing.assert_array_equal(swapped.positions_bp, slow.positions_bp)  # knots copied, exact by construction
    np.testing.assert_array_equal(swapped.map_cm, slow.map_cm)
    assert swapped.default_rate_cm_per_mb == 9.0


def test_map_set_uses_the_fallback_for_unlisted_contigs():
    maps = GeneticMapSet({"chr1": _map()}, default_rate_cm_per_mb=2.0)
    assert maps.for_contig("chr1").has_map
    other = maps.for_contig("chr2")
    assert not other.has_map and other.default_rate_cm_per_mb == 2.0
    retuned = maps.with_fallback_rate(4.0)
    assert retuned.for_contig("chr1").default_rate_cm_per_mb == 4.0
    assert_allclose(
        retuned.for_contig("chr1").interval_morgans(1_000.0, 41_000.0),
        maps.for_contig("chr1").interval_morgans(1_000.0, 41_000.0),
        rtol=RTOL,
    )


@pytest.mark.parametrize(
    "positions, cm, message",
    [
        ([1_000.0, 1_000.0], [0.0, 1.0], "strictly increasing"),
        ([2_000.0, 1_000.0], [0.0, 1.0], "strictly increasing"),
        ([1_000.0, 2_000.0], [1.0, 0.5], "nondecreasing"),
        ([1_000.0], [0.0], "at least two knots"),
        ([1_000.0, 2_000.0], [0.0, np.nan], "nondecreasing"),
        ([-5.0, 2_000.0], [0.0, 1.0], "nonnegative"),
    ],
)
def test_invalid_knots_are_refused_not_repaired(positions, cm, message):
    with pytest.raises(ValueError, match=message):
        ChromosomeGeneticMap("c", positions, cm)


def test_negative_fallback_rate_is_refused():
    with pytest.raises(ValueError):
        ChromosomeGeneticMap("c", default_rate_cm_per_mb=-1.0)


def test_inverse_round_trip_and_plateau_convention():
    gmap = _map()
    positions = np.array([0.0, 1_000.0, 4_321.0, 11_000.0, 35_000.0, 41_000.0, 90_000.0])
    off_plateau = positions[positions != 11_000.0]
    # 1e-9 bp absolute floor handles the 0.0 left-tail coordinate under float64 round-trip
    assert_allclose(gmap.inverse_morgans(gmap.cumulative_morgans(off_plateau)), off_plateau, rtol=1e-9, atol=1e-9)
    # every coordinate of the plateau (1.5 cM) inverts to its leftmost knot
    assert gmap.inverse_morgans(0.015) == 11_000.0  # a knot coordinate, returned exactly (np.where selects it)
    # coordinates strictly above the plateau start after its right edge
    assert gmap.inverse_morgans(0.015 + 1e-9) > 31_000.0


def test_inverse_with_zero_fallback_rate_refuses_unattainable_coordinates():
    gmap = _map(0.0)
    with pytest.raises(ValueError):
        gmap.inverse_morgans(0.5)
    free = ChromosomeGeneticMap("free", default_rate_cm_per_mb=0.0)
    with pytest.raises(ValueError):
        free.inverse_morgans(0.1)


def test_identity_is_semantic_not_the_file(tmp_path):
    combined = tmp_path / "combined.tsv"
    combined.write_text("chromosome\tposition_bp\tmap_cm\n" + "".join(
        f"chr1\t{int(p)}\t{c}\n" for p, c in zip(KNOTS_BP, KNOTS_CM, strict=True)))
    plink = tmp_path / "copy.map"
    plink.write_text("".join(f"chr1 snp{i} {c} {int(p)}\n" for i, (p, c) in enumerate(zip(KNOTS_BP, KNOTS_CM))))
    a = load_genetic_maps(combined).for_contig("chr1").identity()
    b = load_genetic_maps(plink).for_contig("chr1").identity()
    assert a == b == _map().identity()
    changed = ChromosomeGeneticMap("chr1", KNOTS_BP, KNOTS_CM + np.array([0, 0, 0, 0.1])).identity()
    assert changed != a


@pytest.mark.parametrize("cm", [0, 3.5])
def test_wholly_flat_map_warns_and_preserves_the_supplied_knots(tmp_path, cm):
    path = tmp_path / "flat.map"
    path.write_text(
        f"c1 a {cm} 100\nc1 b {cm} 200\nc1 c {cm} 300\n"
        "c2 a 0 100\nc2 b 0 200\nc2 c 1 300\n"
    )
    with pytest.warns(UserWarning, match="c1.*same cM") as notices:
        maps = load_genetic_maps(path, default_rate_cm_per_mb=5.0)
    assert len(notices) == 1
    # The map inside the knots and its 1 Mb tail have different rates.
    flat = maps.for_contig("c1")
    assert_allclose([flat.interval_morgans(100, 300), flat.interval_morgans(300, 1_000_300)],
                    [0.0, 0.05], atol=1e-10, rtol=1e-9)


def test_loader_formats(tmp_path):
    shapeit = tmp_path / "chr7.txt"
    shapeit.write_text("position COMBINED_rate(cM/Mb) Genetic_Map(cM)\n100 1.0 0.0\n200100 1.0 0.2\n")
    maps = load_genetic_maps({"chr7": shapeit}, default_rate_cm_per_mb=3.0)
    gmap = maps.for_contig("chr7")
    assert_allclose(gmap.positions_bp, [100.0, 200_100.0], rtol=0)  # by construction: parsed verbatim
    assert_allclose(gmap.map_cm, [0.0, 0.2], rtol=0)  # by construction: parsed verbatim
    assert gmap.default_rate_cm_per_mb == 3.0
    with pytest.raises(InputError, match="chromosome-to-path"):
        load_genetic_maps(shapeit)


@pytest.mark.parametrize(
    "body, message",
    [
        ("chromosome\tposition_bp\tmap_cm\nc\t200\t0.1\nc\t100\t0.2\n", "strictly increasing"),
        ("chromosome\tposition_bp\tmap_cm\nc\t100\t0.1\nc\t100\t0.2\n", "strictly increasing"),
        ("chromosome\tposition_bp\tmap_cm\nc\t100\t0.3\nc\t200\t0.2\n", "nondecreasing"),
        ("chromosome\tposition_bp\tmap_cm\nc\t100\tnan\nc\t200\t0.2\n", "finite"),
        ("c\t100\t0.3\n", "expected four-column"),
        ("c a 0 100\n", "at least two knots"),
        ("chromosome\tposition_bp\tmap_cm\n", "no records"),
    ],
)
def test_loader_refuses_unsorted_or_malformed_files(tmp_path, body, message):
    path = tmp_path / "bad.tsv"
    path.write_text(body)
    with pytest.raises(InputError, match=message):
        load_genetic_maps(path)


def test_haldane_fraction_closed_form_and_limits():
    distances = np.array([0.0, 1e-12, 1e-6, 0.01, 0.5, 1.0, 5.0, 50.0])
    expected = (1.0 - np.exp(-2.0 * distances)) / 2.0
    values = haldane_fraction(distances)
    assert_allclose(values[3:], expected[3:], rtol=1e-9)
    assert values[0] == 0.0  # expm1(0) = 0 exactly
    assert_allclose(values[-1], 0.5, rtol=1e-9)
    assert np.all(np.diff(values) > 0)
    # Short intervals: r = M - M^2 + 2 M^3 / 3 - ...; the expm1 form keeps full relative accuracy where 1 - exp(-2M)
    # would lose it to cancellation (at 1e-12 Morgans, 1 - exp(-2e-12) is wrong in the fourth digit).
    small = np.array([1e-12, 1e-9, 1e-6])
    assert_allclose(haldane_fraction(small), small - small**2 + 2.0 * small**3 / 3.0, rtol=1e-9)
    assert haldane_fraction(0.25) == pytest.approx(-0.5 * np.expm1(-0.5), rel=1e-9)
