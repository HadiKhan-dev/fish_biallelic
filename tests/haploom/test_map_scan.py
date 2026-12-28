"""Independent integrals for irregular map projections and streamed marker grids."""

from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest

from haploom.genetic_map import load_map
from haploom.variants import read_variants

# Relative cumulative ticks. The first 2 cM rise precedes a long plateau,
# then several changes too small to advance a binary64 cumulative coordinate.
TICKS_PER_CM = 10**18
KNOTS = (
    (11, 0), (18, 2 * TICKS_PER_CM), (29, 2 * TICKS_PER_CM),
    (1_000_029, 2 * TICKS_PER_CM), (1_000_036, 2 * TICKS_PER_CM + 3),
    (1_000_047, 2 * TICKS_PER_CM + 8), (1_000_051, 2 * TICKS_PER_CM + 8),
    (1_000_057, 2 * TICKS_PER_CM + 17), (1_000_063, 3 * TICKS_PER_CM),
    (1_000_072, 5 * TICKS_PER_CM), (1_000_085, 5 * TICKS_PER_CM),
    (1_000_096, 8 * TICKS_PER_CM), (1_000_111, 9 * TICKS_PER_CM),
)
SITES = (2, 7, 11, 13, 18, 1_000_029, 1_000_030, 1_000_033, 1_000_053, 1_000_057,
         1_000_060, 1_000_094, 1_000_111, 1_000_114, 1_000_127)


def _load(tmp_path, rate, shift=0):
    # Encode an extra 10**18 cM origin without rounding any tick.
    path = tmp_path / "curve.tsv"
    path.write_text("chromosome position_bp map_cm\n" + "".join(
        f"z {bp + shift} {10**36 + ticks}e-18\n" for bp, ticks in KNOTS
    ))
    return load_map(path, fallback_cm_per_mb=rate)


def _integral(left, right, rate):
    # Exhaustively intersect one gap with all 12 segments in exact arithmetic.
    # The complement measures both tails even when the fallback rate is zero.
    missing = right - left
    ticks = Fraction(0)
    for (a, u), (b, v) in pairwise(KNOTS):
        overlap = max(0, min(right, b) - max(left, a))
        missing -= overlap
        ticks += Fraction(overlap * (v - u), b - a)
    return float(ticks / (100 * TICKS_PER_CM) + Fraction(missing * rate, 10**8)), missing


def _check(gaps, fallback, sites, rate):
    lengths, missing = zip(*(_integral(a, b, rate) for a, b in pairwise(sites)), strict=True)
    expected = np.asarray(lengths)
    np.testing.assert_array_equal(fallback, missing)
    np.testing.assert_array_equal(np.sign(gaps), np.sign(expected))
    positive = expected > 0
    # Scale each gap separately so roundoff is harmless but even a tiny
    # rise after a plateau must retain its magnitude.
    np.testing.assert_allclose(gaps[positive] / expected[positive], 1, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("rate", [0, 3])
def test_mixed_crossings_and_regrouping_near_int64_limit(tmp_path, rate):
    shift = 2**63 - 1 - SITES[-1]
    curve = _load(tmp_path, rate, shift)
    markers = np.array(SITES) + shift
    markers.flags.writeable = False
    full = curve.project("z", markers)
    # Reuse the curve for a strided grid, then one gap spanning both tails.
    sparse = curve.project("z", markers[::2])
    span = curve.project("z", markers[[0, -1]])
    _check(full.intervals_morgans, full.fallback_bp, SITES, rate)
    _check(sparse.intervals_morgans, sparse.fallback_bp, SITES[::2], rate)
    _check(span.intervals_morgans, span.fallback_bp, (SITES[0], SITES[-1]), rate)


@pytest.mark.parametrize("width", [1, 4])
def test_tiny_multiknot_rise_across_variant_blocks(tmp_path, width):
    # The 1,000,033 to 1,000,053 bp gap crosses three knots and a block boundary.
    path = tmp_path / "observed.vcf"
    path.write_text(
        "##fileformat=VCFv4.3\n##contig=<ID=z>\n"
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele depths">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts\n"
        + "".join(f"z\t{bp}\t.\tA\tC\t.\tPASS\t.\tAD\t1,0\n" for bp in SITES)
    )
    blocks = list(read_variants(path, genetic_map=_load(tmp_path, 3), block_sites=width))
    assert blocks[8 // width].previous_bp == SITES[7]
    np.testing.assert_array_equal(np.concatenate([b.positions_bp for b in blocks]), SITES)
    gaps = np.concatenate([b.intervals_morgans for b in blocks])
    fallback = np.concatenate([b.fallback_bp for b in blocks])
    _check(gaps, fallback, SITES, 3)


def test_repeated_plateaus_on_dense_curve_and_short_late_window(tmp_path):
    # Each 21 bp period has six flat segments then a 1 cM rise over 3 bp.
    index = np.arange(7 * 1024 + 1)
    path = tmp_path / "periodic.tsv"
    np.savetxt(path, np.column_stack((3 * index, index // 7)), fmt="z %d %d",
               header="chromosome position_bp map_cm", comments="")
    curve = load_map(path, fallback_cm_per_mb=3)
    sites = np.arange(1, 3 * index[-1] + 1, 4)
    # Exact cumulative thirds of a cM. The stride changes phase every gap.
    thirds = 3 * (sites // 21) + np.maximum(sites % 21 - 18, 0)
    full = curve.project("z", sites)
    late = curve.project("z", sites[-8:])
    for result, ticks in ((full, thirds), (late, thirds[-8:])):
        expected = np.diff(ticks)
        np.testing.assert_array_equal(result.fallback_bp, np.zeros_like(expected))
        np.testing.assert_array_equal(np.sign(result.intervals_morgans), np.sign(expected))
        # Measured in thirds of a cM, comfortably above rounding drift and below one tick.
        np.testing.assert_allclose(result.intervals_morgans * 300, expected, rtol=1e-9, atol=1e-10)
