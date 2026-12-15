"""Small map-weighted genetic site races with analytic expectations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.simulation.sites import (
    Profile,
    SiteMode,
    draw_site_set,
    draw_sites,
    profile_values,
    realise_profile,
    relative_morgans,
    weight_chunks,
)


def test_count_mode_agrees_with_an_independent_weighted_race_across_chunks():
    extent = (1, 30)
    chrom_map = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=5.0)
    starts = relative_morgans(extent, chrom_map, np.array([1, 11, 21]))
    # Determinism & chunk-size invariance (plus zero-weight and excluded-position omission).
    first = None
    for chunk_size in (3, 7, 40):
        retained, dropped = draw_sites(
            extent,
            chrom_map,
            starts,
            [2, 0, 0.5],
            Profile(),
            SiteMode(count=6),
            np.random.default_rng(42),
            chunk_size=chunk_size,
            exclude_positions=[3],
        )
        assert len(retained) == 6
        assert dropped.size == 0
        assert 3 not in retained
        assert not np.any((retained >= 11) & (retained <= 20))
        if first is None:
            first = retained
        else:
            assert_array_equal(retained, first)
    # Distributional equivalence with an explicit independent per-bp exponential race (AGENTS.md §2.3, §2.6).
    weights = np.repeat([2.0, 0.0, 0.5], 10)
    positive = (weights > 0) & (np.arange(1, 31) != 3)
    positions = np.flatnonzero(positive) + 1
    rng_fast = np.random.default_rng(101)
    rng_ref = np.random.default_rng(202)
    hits_fast = np.zeros(31, dtype=np.int64)
    hits_ref = np.zeros(31, dtype=np.int64)
    trials = 4000
    for _ in range(trials):
        got, _ = draw_sites(
            extent, chrom_map, starts, [2, 0, 0.5], Profile(), SiteMode(count=6), rng_fast, exclude_positions=[3]
        )
        hits_fast[got] += 1
        clocks = rng_ref.exponential(size=len(positions)) / weights[positive]
        hits_ref[positions[np.argsort(clocks)[:6]]] += 1
    assert hits_fast[3] == 0 and hits_fast[11:21].sum() == 0
    # Marginal hit rate over 4000 trials has SE <= 0.008; 0.035 is > 4 SE while cleanly separating wrong weight laws.
    assert_allclose(hits_fast[positions] / trials, hits_ref[positions] / trials, atol=0.035, rtol=0)


def test_positions_mode_retains_flat_map_sites_and_reports_zero_tree_mass():
    extent = (1, 30)
    chrom_map = ChromosomeGeneticMap(
        "chr1",
        positions_bp=np.array([1, 6, 14, 30]),
        map_cm=np.array([0, 1, 1, 4], dtype=np.float64),
        default_rate_cm_per_mb=5,
    )
    starts = relative_morgans(extent, chrom_map, np.array([1, 17]))
    manual = np.array([2, 6, 10, 14, 17, 19, 30], dtype=np.int64)
    rng = np.random.default_rng(9)
    state = rng.bit_generator.state
    retained, rejected = draw_sites(extent, chrom_map, starts, [1.0, 0.0], Profile(), SiteMode(positions=manual), rng)
    assert_array_equal(retained, [2, 6, 10, 14])
    assert_array_equal(rejected, [17, 19, 30])
    assert rng.bit_generator.state == state


def test_per_mb_mode_uses_the_closed_form_constant_weight_clock_cdf():
    # Uniform weight and 20 eligible bp. A target of 5 gives each bp independent probability 1/4.
    extent = (1, 20)
    chrom_map = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=5.0)
    first = None
    for chunk_size in (3, 30):
        found, rejected = draw_sites(
            extent,
            chrom_map,
            [0.0],
            [4.0],
            Profile(),
            SiteMode(per_mb=250_000),
            np.random.default_rng(14),
            chunk_size=chunk_size,
        )
        assert rejected.size == 0
        if first is None:
            first = found
        else:
            assert_array_equal(found, first)
    rng = np.random.default_rng(77)
    hits = np.zeros(21, dtype=np.int64)
    totals = np.empty(4000, dtype=np.int64)
    for t in range(4000):
        found, _ = draw_sites(extent, chrom_map, [0.0], [4.0], Profile(), SiteMode(per_mb=250_000), rng)
        hits[found] += 1
        totals[t] = len(found)
    # Each bp is hit with p = 0.25 (SE = 0.0068); total count is Binomial(20, 0.25) with mean 5.0 and var 3.75.
    assert_allclose(hits[1:] / 4000, 0.25, atol=0.03, rtol=0)
    assert_allclose(totals.mean(), 5.0, atol=0.12, rtol=0)
    assert_allclose(totals.var(), 3.75, atol=0.35, rtol=0)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (SiteMode(count=11), "exceeds eligible-position capacity"),
        (SiteMode(per_mb=1_000_000), "strictly between zero and capacity"),
        (SiteMode(positions=np.array([1, 11])), "listed positions must be within"),
    ],
)
def test_infeasible_site_requests_fail_before_drawing(mode, expected):
    rng = np.random.default_rng(13)
    state = rng.bit_generator.state
    chrom_map = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=5.0)
    with pytest.raises(InputError, match=expected):
        draw_sites((1, 10), chrom_map, [0.0], [1.0], Profile(), mode, rng)
    assert rng.bit_generator.state == state


@pytest.mark.parametrize("fraction", [0.0, 0.25, 0.94])
def test_spurious_race_is_disjoint_from_genealogical_race_and_keeps_the_total(fraction):
    # Genealogical sites can only occupy 1..10; the separately marked profile-only sites draw over 1..40.
    chrom_map = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=5)
    extent = (1, 40)
    starts = relative_morgans(extent, chrom_map, [1, 11])
    found, marked, rejected = draw_site_set(
        extent,
        chrom_map,
        starts,
        [1.0, 0.0],
        Profile(),
        SiteMode(count=8),
        fraction,
        np.random.default_rng(41),
        chunk_size=5,
    )
    assert len(found) == 8 and np.all(np.diff(found) > 0)
    assert marked.sum() == {0.0: 0, 0.25: 2, 0.94: 8}[fraction]
    assert np.all(found[~marked] <= 10) and rejected.size == 0
    if fraction:
        assert np.any(found[marked] > 10)


def test_spurious_sites_extend_listed_positions_without_replacing_or_unrejecting_them():
    extent = (1, 20)
    chrom_map = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=5)
    starts = relative_morgans(extent, chrom_map, [1, 11])
    positions, marked, rejected = draw_site_set(
        extent,
        chrom_map,
        starts,
        [1.0, 0.0],
        Profile(),
        SiteMode(positions=np.array([1, 3, 8, 16])),
        0.4,
        np.random.default_rng(4),
        chunk_size=5,
    )
    assert_array_equal(positions[~marked], [1, 3, 8])
    assert_array_equal(rejected, [16])
    assert int(marked.sum()) == 2 and len(np.unique(positions)) == 5
    assert np.intersect1d(positions, rejected).size == 0


def test_cascade_profile_masks_exactly_the_half_open_union_with_immutable_weights():
    spec = Profile("cascade", np.zeros(5), masked_fraction=0.65, masked_mean_bp=5)
    realised = realise_profile((1, 83), spec, np.random.default_rng(6))
    positions = np.arange(1, 84)
    expected = np.ones(len(positions))
    for i, value in enumerate(positions):
        if any(start <= value < end for start, end in zip(realised.mask_starts, realised.mask_ends, strict=True)):
            expected[i] = 0.0
    assert 4 < expected.sum() < len(positions) - 4  # both mask states have several fixture markers
    # With zero cascade variance the weight is exactly one outside every mask, zero inside.
    assert_array_equal(profile_values(realised, positions), expected)
    assert not realised.mask_starts.flags.writeable
    chrom_map = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=5)
    chunks = list(weight_chunks((1, 83), chrom_map, [0], [7.0], realised, chunk_size=9))
    assert_array_equal(np.concatenate([x for x, _ in chunks]), positions)
    assert_allclose(np.concatenate([w for _, w in chunks]), 7 * expected, atol=1e-10, rtol=0)
    with pytest.raises(InputError, match="extent does not match"):
        list(weight_chunks((2, 83), chrom_map, [0], [7.0], realised))
