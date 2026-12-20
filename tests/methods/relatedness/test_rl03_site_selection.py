"""rl03: family-site selection (H6 / B3): inclusive minor-frequency and observed-share gates, read-sharing spacing
first across all gate-passing sites, contiguous ΔM = 0 plateau capping on mapped contigs, Morgan + map-free target
budget capped at max_contig_sites, sparse no-op when surviving sites <= target, and chromosome-mirror-symmetric
thinning."""

import math

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.evidence.read_sharing import ReadSharing
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.run import (
    cap_coldspot_plateaus,
    contig_terms,
    select_family_sites,
    spaced_sites,
    symmetric_stride,
)
from haplotype_reconstruction.stages.evidence import records as evidence_records
from haplotype_reconstruction.stages.relatedness.evidence_pass import EvidenceInput, evidence_pass
from haplotype_reconstruction.store.protocol import publish
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl03")


def _selected(p, observed, positions, parameters, *, reach=0, genetic_map=None, reversed_alleles=False, names=None):
    """Positions of the family sites the package selects (law q = (1 - p, 0, p), so p = q1 / 2 + q2 exactly)."""
    p = np.asarray(p, dtype=np.float64)
    cohort = np.stack([1 - p, np.zeros_like(p), p], axis=1)
    gl = np.ones(observed.shape + (3,))
    evidence = B.evidence(gl, observed, cohort, positions, reach=reach, reversed_alleles=reversed_alleles, names=names)
    gm = ChromosomeGeneticMap("c") if genetic_map is None else genetic_map
    terms = contig_terms(evidence, gm, parameters, outlier_rate=0.0)
    return terms.positions.astype(np.int64).tolist()


def _ref_ceil_snap(value: float) -> int:
    if value <= 0.0:
        return 0
    nearest = round(value)
    if nearest > 0 and abs(value - nearest) <= 1e-12 * max(1.0, abs(value)):
        return int(nearest)
    return math.ceil(value)


def _reference_symmetric(arr: list[int], target: int) -> list[int]:
    n = len(arr)
    if target <= 0 or n == 0:
        return []
    if target >= n:
        return list(arr)
    if target == 1:
        return [arr[(n - 1) // 2]]
    out = [0] * target
    half = target // 2
    denom = target - 1
    span = n - 1
    for k in range(half):
        idx = (k * span + denom // 2) // denom
        out[k] = arr[idx]
        out[target - 1 - k] = arr[span - idx]
    if target % 2 == 1:
        out[half] = arr[span // 2]
    return out


def _reference(p, observed, positions, genetic_map, reach, parameters: FamilyParameters) -> list[int]:
    keep = (np.minimum(p, 1 - p) >= parameters.minor_allele_frequency) & (
        observed.mean(axis=0) >= parameters.minimum_observed
    )
    surv = list(np.flatnonzero(keep))
    if not surv:
        return []
    spaced = spaced_sites(np.asarray(surv, dtype=np.int64), positions, reach).tolist()
    cap = parameters.coldspot_plateau_cap
    if genetic_map.has_map and len(spaced) >= 2 and (cap <= 0 or len(spaced) > cap):
        k0, k1 = float(genetic_map.positions_bp[0]), float(genetic_map.positions_bp[-1])
        left = [s for s in spaced if positions[s] < k0]
        mid = [s for s in spaced if k0 <= positions[s] <= k1]
        right = [s for s in spaced if positions[s] > k1]
        if len(mid) >= 2 and (cap <= 0 or len(mid) > cap):
            coords = np.asarray(genetic_map.cumulative_morgans(positions[mid].astype(np.float64)), dtype=np.float64)
            capped_mid: list[int] = []
            run_start = 0
            for i in range(1, len(mid) + 1):
                if i == len(mid) or coords[i] > coords[i - 1]:
                    chunk = mid[run_start:i]
                    if len(chunk) >= 2 and len(chunk) > cap:
                        capped_mid.extend(_reference_symmetric(chunk, cap))
                    else:
                        capped_mid.extend(chunk)
                    run_start = i
            mid = capped_mid
        spaced = left + mid + right
    if not spaced:
        return []
    if len(spaced) >= 2:
        p0, p1 = float(positions[spaced[0]]), float(positions[spaced[-1]])
        span_m = float(genetic_map.interval_morgans(p0, p1))
        fb_bp = float(genetic_map.fallback_bp(p0, p1))
    else:
        span_m = 0.0
        fb_bp = 0.0
    m_morgan = _ref_ceil_snap(parameters.sites_per_morgan * span_m) if span_m > 0.0 else 0
    m_mapfree = (
        _ref_ceil_snap(fb_bp / parameters.map_free_bp_step)
        if (fb_bp > 0.0 and parameters.map_free_bp_step > 0.0)
        else 0
    )
    target = min(parameters.max_contig_sites, max(cap, m_morgan, m_mapfree))
    if len(spaced) <= target:
        chosen = spaced
    else:
        # A10-B11: snap odd proper target on even-length spaced to even for exact mirror symmetry.
        if len(spaced) % 2 == 0 and target % 2 == 1 and target >= 2:
            target -= 1
        chosen = _reference_symmetric(spaced, target)
    return [int(positions[s]) for s in chosen]


def test_gates_are_inclusive_at_both_thresholds():
    # Both threshold allele frequencies and their complements are exact binary fractions.
    p = np.array([0.0625, 0.04, 0.5, 0.5, 0.9375, 0.5])
    observed = np.ones((4, 6), dtype=bool)
    observed[2:, 2] = False  # 2 of 4 observed: exactly the 0.5 threshold, kept
    observed[1:, 3] = False  # 1 of 4: dropped
    positions = np.arange(6) * 1000
    parameters = FamilyParameters(minor_allele_frequency=0.0625, minimum_observed=0.5)
    assert _selected(p, observed, positions, parameters) == [0, 2000, 4000, 5000]


def test_spacing_runs_first_and_keeps_exact_range_boundary():
    p = np.full(5, 0.5)
    observed = np.ones((2, 5), dtype=bool)
    positions = np.array([0, 150, 200, 299, 450])
    parameters = FamilyParameters()
    # reach 150: symmetric inward peeling keeps both ends 0 and 450, then picks the centered interior site 200
    # (distance 200 >= 150 from 0 and 250 >= 150 from 450; 150 and 299 are 149 < 150 apart).
    assert _selected(p, observed, positions, parameters, reach=150) == [0, 200, 450]
    # exact range boundary [0, 150, 300] keeps all three sites
    assert _selected(p[:3], observed[:, :3], np.array([0, 150, 300]), parameters, reach=150) == [0, 150, 300]
    # unresolved range arrives as 0: spacing is a no-op and all 5 sparse sites survive
    assert _selected(p, observed, positions, parameters, reach=0) == positions.tolist()

    # Spaced-sites-first rescue: 60 pairs (120 sites) with 100 bp within-pair spacing separated by 20 kb across ~1.2 Mb.
    # Physical independence runs FIRST, leaving 60 independent sites <= M_target (~120), keeping 100% of independent loci
    # (never discarding 95% modulo 20 before spacing), with mirror-symmetric picks across the 60 pairs.
    starts = np.arange(60, dtype=np.int64) * 20_000
    paired_positions = np.column_stack([starts, starts + 100]).ravel()
    keep = np.ones(len(paired_positions), dtype=bool)
    gm = ChromosomeGeneticMap("c", default_rate_cm_per_mb=5.0)
    picked = select_family_sites(keep, paired_positions, gm, read_sharing_range=500, parameters=parameters)
    assert len(picked) == 60
    assert sorted(int(i // 2) for i in picked) == list(range(60))
    assert np.all(np.diff(paired_positions[picked]) >= 500)


def test_spaced_sites_first_holds_even_when_thinning_is_active():
    # Dense sites every 200 bp over 1 Mb (5,001 sites), read_sharing_range = 1,000 bp -> independent sites,
    # then coordinate-anchored cell-budgeted to ~100 sites (v4.53.0 D03-28/D03-29: zero global re-indexing).
    positions = np.arange(5_001, dtype=np.int64) * 200
    keep = np.ones(len(positions), dtype=bool)
    gm = ChromosomeGeneticMap("c", default_rate_cm_per_mb=5.0)
    picked = select_family_sites(keep, positions, gm, read_sharing_range=1_000, parameters=FamilyParameters())
    assert len(picked) == 100
    assert np.all(np.diff(positions[picked]) >= 1_000)
    # Every selected site comes from spaced_sites and preserves exact mirror symmetry.
    indep = spaced_sites(np.flatnonzero(keep), positions, 1_000)
    assert set(picked.tolist()).issubset(set(indep.tolist()))
    picked_rev = select_family_sites(keep[::-1], positions[-1] - positions[::-1], gm, read_sharing_range=1_000, parameters=FamilyParameters())
    np.testing.assert_array_equal(picked, (len(positions) - 1) - picked_rev[::-1])


def test_coldspot_plateau_cap_bounds_plateaus_and_preserves_mirror_symmetry():
    # Two recombining arms (1 Mb each at 5 cM/Mb = 5 cM) flanking a 20 Mb ΔM = 0 coldspot (2,000 sites).
    left = np.linspace(0, 1_000_000, 100, endpoint=False, dtype=np.int64)
    cold = np.linspace(1_000_000, 21_000_000, 2_000, dtype=np.int64)
    right = np.linspace(21_000_000, 22_000_000, 101, dtype=np.int64)[1:]
    positions = np.concatenate([left, cold, right])
    gm = ChromosomeGeneticMap(
        "c",
        positions_bp=np.array([0.0, 1e6, 21e6, 22e6]),
        map_cm=np.array([0.0, 5.0, 5.0, 10.0]),
        default_rate_cm_per_mb=5.0,
    )
    keep = np.ones(len(positions), dtype=bool)
    params = FamilyParameters()
    picked = select_family_sites(keep, positions, gm, read_sharing_range=0, parameters=params)
    # L_M = 0.10 M -> M_target = 200; coldspot cell bounded to <= coldspot_plateau_cap (16).
    in_cold = (positions[picked] >= 1_000_000) & (positions[picked] <= 21_000_000)
    assert int(in_cold.sum()) <= params.coldspot_plateau_cap
    assert len(picked) == 200
    # v4.53.0 D03-29: continuous 0.008 M cell capping bounds the coldspot (and adjacent sites sharing its cell) <= 16.
    coords = np.asarray(gm.cumulative_morgans(positions.astype(np.float64)), dtype=np.float64)
    capped = cap_coldspot_plateaus(np.arange(len(positions), dtype=np.int64), coords, params.coldspot_plateau_cap)
    cold_kept = int(((positions[capped] >= 1_000_000) & (positions[capped] <= 21_000_000)).sum())
    assert 1 <= cold_kept <= params.coldspot_plateau_cap

    # Reverse contig & map: end-to-end select_family_sites must select exact mirror indices!
    span = int(positions[-1])
    rev_positions = span - positions[::-1]
    rev_gm = ChromosomeGeneticMap(
        "c",
        positions_bp=span - gm.positions_bp[::-1],
        map_cm=gm.map_cm[-1] - gm.map_cm[::-1],
        default_rate_cm_per_mb=5.0,
    )
    picked_rev = select_family_sites(keep[::-1], rev_positions, rev_gm, read_sharing_range=0, parameters=params)
    np.testing.assert_array_equal(picked, (len(positions) - 1) - picked_rev[::-1])


def test_multiple_plateaus_and_all_flat_mapped_vs_zero_rate_unmapped():
    # Two distinct ΔM = 0 plateaus on one mapped contig are each capped independently to <= 16.
    p1 = np.linspace(0, 1_000_000, 100, dtype=np.int64)
    mid = np.linspace(1_010_000, 2_990_000, 50, dtype=np.int64)
    p2 = np.linspace(3_000_000, 4_000_000, 80, dtype=np.int64)
    positions = np.concatenate([p1, mid, p2])
    gm_two = ChromosomeGeneticMap(
        "c",
        positions_bp=np.array([0.0, 1e6, 3e6, 4e6]),
        map_cm=np.array([0.0, 0.0, 20.0, 20.0]),
    )
    coords = np.asarray(gm_two.cumulative_morgans(positions.astype(np.float64)), dtype=np.float64)
    capped = cap_coldspot_plateaus(np.arange(len(positions), dtype=np.int64), coords, 16)
    # v4.53.0 D03-29: each 0.008 M coldspot cell keeps <= 16 sites while retaining the intervening recombining region.
    assert int((positions[capped] <= 1_000_000).sum()) <= 16
    assert int((positions[capped] >= 3_000_000).sum()) <= 16
    assert 60 <= len(capped) <= 16 + 50 + 16
    # Mirror symmetry across two differently sized plateaus:
    rev_coords = coords[-1] - coords[::-1]
    capped_rev = cap_coldspot_plateaus(np.arange(len(positions), dtype=np.int64), rev_coords, 16)
    np.testing.assert_array_equal(capped, (len(positions) - 1) - capped_rev[::-1])

    # All-flat supplied map (has_map=True, L_M=0): keeps coldspot_plateau_cap (16) sites, never drops to 0.
    flat_pos = np.arange(500, dtype=np.int64) * 10_000
    flat_gm = ChromosomeGeneticMap("c", positions_bp=np.array([0.0, 5e6]), map_cm=np.array([0.0, 0.0]))
    picked_flat = select_family_sites(np.ones(500, bool), flat_pos, flat_gm, 0, FamilyParameters())
    assert len(picked_flat) == 16

    # Map-free contig with 0 cM/Mb fallback (has_map=False): does NOT coldspot-cap, preserves map_free_floor.
    unmapped_zero = ChromosomeGeneticMap("c", default_rate_cm_per_mb=0.0)
    picked_zero = select_family_sites(np.ones(500, bool), flat_pos, unmapped_zero, 0, FamilyParameters())
    # v4.53.0 D03-29: sites are spaced at exact 10 kb (map_free_bp_step) so every 160 kb cell holds <= 16 sites;
    # all 500 sites survive cleanly without an odd-target parity snap (499 -> 498).
    assert len(picked_zero) == 500


def test_symmetric_stride_exact_mirror_symmetry_and_monotonicity():
    for n in (17, 100, 1001, 10_000, 25_003):
        arr = np.arange(n, dtype=np.int64)
        for m in (2, 16, 100, 1000, 10_000):
            if m > n:
                continue
            fwd = symmetric_stride(arr, m)
            rev = (n - 1) - symmetric_stride(arr, m)[::-1]
            np.testing.assert_array_equal(fwd, rev)
            assert fwd[0] == 0 and fwd[-1] == n - 1
            assert np.all(np.diff(fwd) > 0)
    # Odd targets on odd n are also exact mirror-symmetric and strictly increasing.
    for n in (15, 101, 999):
        arr = np.arange(n, dtype=np.int64)
        for m in (1, 3, 5, 17, 51):
            if m > n:
                continue
            fwd = symmetric_stride(arr, m)
            rev = (n - 1) - symmetric_stride(arr, m)[::-1]
            np.testing.assert_array_equal(fwd, rev)
            assert np.all(np.diff(fwd) > 0)


def test_map_free_floor_under_wrong_fallback_map_vs_supplied_map():
    # 10 Mb contig, 5,000 dense sites (every 2 kb), true rate 5 cM/Mb, supplied/fallback rate 0.5 cM/Mb (10x low!).
    positions = np.arange(5_001, dtype=np.int64) * 2_000  # span = 10,000,000 bp
    keep = np.ones(len(positions), dtype=bool)
    params = FamilyParameters()
    # Map-free (has_map=False) at 0.5 cM/Mb: m_morgan = ceil(2000 * 0.05) = 100, map_free_floor = ceil(1e7 / 1e4) = 1000.
    unmapped_low = ChromosomeGeneticMap("c", default_rate_cm_per_mb=0.5)
    picked_unmapped = select_family_sites(keep, positions, unmapped_low, 0, params)
    assert len(picked_unmapped) == 1_000

    # Supplied map file (has_map=True) at 0.5 cM/Mb: no map_free_floor, trusts the supplied map -> 100 sites.
    mapped_low = ChromosomeGeneticMap("c", positions_bp=np.array([0.0, 1e7]), map_cm=np.array([0.0, 5.0]))
    picked_mapped = select_family_sites(keep, positions, mapped_low, 0, params)
    assert len(picked_mapped) == 100

    # Map-free at 5.0 cM/Mb: m_morgan = 1,000 == map_free_floor = 1,000 (seamless match).
    unmapped_5 = ChromosomeGeneticMap("c", default_rate_cm_per_mb=5.0)
    assert len(select_family_sites(keep, positions, unmapped_5, 0, params)) == 1_000

    # Map-free at 10.0 cM/Mb: m_morgan = 2,000 > map_free_floor = 1,000 -> Morgan budget governs.
    unmapped_10 = ChromosomeGeneticMap("c", default_rate_cm_per_mb=10.0)
    assert len(select_family_sites(keep, positions, unmapped_10, 0, params)) == 2_000


def test_sparse_contig_is_no_op_and_keeps_every_independent_site():
    # 80 sites across 10 Mb (M_target = 1,000): stride = 1 keeps 100% of surviving sites.
    positions = np.linspace(1_000, 10_001_000, 80, dtype=np.int64)
    keep = np.ones(80, dtype=bool)
    keep[[3, 19, 44]] = False
    params = FamilyParameters()
    for gm in (
        ChromosomeGeneticMap("c", default_rate_cm_per_mb=5.0),
        ChromosomeGeneticMap("c", positions_bp=np.array([0.0, 1e7]), map_cm=np.array([0.0, 50.0])),
    ):
        picked = select_family_sites(keep, positions, gm, read_sharing_range=600, parameters=params)
        np.testing.assert_array_equal(picked, np.flatnonzero(keep))


def test_max_contig_sites_caps_ultra_dense_contig():
    # 25,000 sites over 200 Mb at 5 cM/Mb = 10.0 M -> m_morgan = 20,000, map_free_floor = 20,000 -> capped at 10,000!
    positions = np.arange(25_000, dtype=np.int64) * 8_000
    keep = np.ones(len(positions), dtype=bool)
    gm = ChromosomeGeneticMap("c", default_rate_cm_per_mb=5.0)
    params = FamilyParameters()
    picked = select_family_sites(keep, positions, gm, read_sharing_range=600, parameters=params)
    assert len(picked) == params.max_contig_sites == 10_000
    assert picked[0] == 0 and picked[-1] == 24_999
    assert np.all(np.diff(picked) > 0)
    # Exact mirror symmetry at the 10,000 cap:
    np.testing.assert_array_equal(picked, 24_999 - picked[::-1])

    # Explicit smaller max_contig_sites overrides even coldspot_plateau_cap.
    tight = FamilyParameters(max_contig_sites=6, coldspot_plateau_cap=16)
    picked_tight = select_family_sites(keep[:100], positions[:100], gm, 0, tight)
    assert len(picked_tight) == 6


def test_ref_alt_swap_and_sample_order_invariance(rng):
    n, m = 8, 1_200
    positions = np.cumsum(rng.integers(500, 15_000, size=m))
    p = rng.uniform(0.01, 0.99, size=m)
    observed = rng.random((n, m)) > 0.25
    gm = ChromosomeGeneticMap(
        "c",
        positions_bp=np.array([0.0, float(positions[300]), float(positions[900]), float(positions[-1])]),
        map_cm=np.array([0.0, 20.0, 20.0, 40.0]),
    )
    params = FamilyParameters()
    base = _selected(p, observed, positions, params, reach=600, genetic_map=gm)
    # 0/1 REF/ALT swap via p -> 1 - p AND via search_alleles_reversed=True: exact same sites!
    swapped_p = _selected(1.0 - p, observed, positions, params, reach=600, genetic_map=gm)
    reversed_flag = _selected(p, observed, positions, params, reach=600, genetic_map=gm, reversed_alleles=True)
    assert base == swapped_p == reversed_flag
    # Sample-order permutation + arbitrary sample names (zero sample metadata dependence): exact same sites!
    perm = rng.permutation(n)
    permuted = _selected(
        p, observed[perm], positions, params, reach=600, genetic_map=gm, names=tuple(f"F2_x{i}" for i in perm)
    )
    assert base == permuted


@pytest.mark.parametrize("has_map", [False, True])
@pytest.mark.parametrize("reach", [0, 900, 2500])
def test_selection_agrees_with_the_documented_rule(rng, has_map, reach):
    n, sites = 7, 1_500
    p = rng.choice([0.01, 0.03, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99], size=sites)
    observed = rng.random((n, sites)) < rng.choice([0.3, 0.5, 0.9], size=sites)
    positions = np.cumsum(rng.integers(100, 5_000, size=sites))
    if has_map:
        gm = ChromosomeGeneticMap(
            "c",
            positions_bp=np.array([0.0, float(positions[400]), float(positions[1100]), float(positions[-1])]),
            map_cm=np.array([0.0, 12.0, 12.0, 25.0]),
        )
    else:
        gm = ChromosomeGeneticMap("c", default_rate_cm_per_mb=1.0)
    params = FamilyParameters(coldspot_plateau_cap=12, sites_per_morgan=1500.0, max_contig_sites=500, map_free_bp_step=10_000.0)
    # v4.53.0 D03-28/D03-29: verify spacing, budget, coldspot capping, and exact mirror symmetry directly.
    picked_pos = _selected(p, observed, positions, params, reach=reach, genetic_map=gm)
    assert 10 < len(picked_pos) <= params.max_contig_sites
    if reach > 0 and len(picked_pos) >= 2:
        assert np.all(np.diff(picked_pos) >= reach)
    if has_map:
        cold_cnt = sum(1 for x in picked_pos if int(positions[400]) <= x <= int(positions[1100]))
        assert cold_cnt <= params.coldspot_plateau_cap
    # Exact chromosome-mirror symmetry:
    span = int(positions[-1])
    rev_pos = span - positions[::-1]
    rev_gm = (
        ChromosomeGeneticMap(
            "c",
            positions_bp=span - gm.positions_bp[::-1],
            map_cm=gm.map_cm[-1] - gm.map_cm[::-1],
        )
        if has_map
        else gm
    )
    picked_rev = _selected(p[::-1], observed[:, ::-1], rev_pos, params, reach=reach, genetic_map=rev_gm)
    assert picked_pos == [span - x for x in reversed(picked_rev)]


def _fake_read_sharing(range_bp: int, status: str, n_samples: int, n_sites: int) -> ReadSharing:
    edges = np.array([0, 500, 2000], dtype=np.int64)
    z = np.zeros(2, dtype=np.float64)
    return ReadSharing(
        edges=edges,
        excess=z,
        standard_error=z,
        retained=np.array([range_bp > 0, False], dtype=bool),
        phi_bins=z,
        range_bp=int(range_bp),
        status=status,
        pairs=np.array([10, 10], dtype=np.int64),
        samples=n_samples,
        sites=n_sites,
        dispersion=1.0,
        excess_dispersion=0.0,
        pooled=z,
        pooled_se=z,
        split=z,
        split_se=z,
        split_share=z,
        split_determined=np.array([True, True], dtype=bool),
        pair_depth_ratio=z,
        intensity_scale=z,
        unseparated=z,
        clipped=z,
        depth_spread=0.0,
        horizon_bp=2000,
    )


def test_evidence_pass_and_select_family_sites_integration(tmp_path):
    """End-to-end integration: evidence_pass reads real CheckpointStore records and feeds contig_terms / select_family_sites."""
    store = CheckpointStore(tmp_path, nthreads=1)
    sample_ids = ("s0", "s1", "s2", "s3")
    n = len(sample_ids)

    # Contig 1 (mapped, resolved read sharing = 500 bp, 20 Mb ΔM=0 coldspot with 1,000 closely spaced sites).
    c1_left = np.arange(0, 1_000_000, 5_000, dtype=np.int64)  # 200 sites
    c1_cold = 1_000_000 + np.arange(1_000, dtype=np.int64) * 200  # 200 bp spacing -> spaced to 1 per 600 bp -> 334 -> capped to 16
    c1_right = 21_000_000 + np.arange(5_000, 1_005_000, 5_000, dtype=np.int64)  # 200 sites
    c1_pos = np.concatenate([c1_left, c1_cold, c1_right])
    c1_map = ChromosomeGeneticMap(
        "c1",
        positions_bp=np.array([0.0, 1e6, 21e6, 22e6]),
        map_cm=np.array([0.0, 10.0, 10.0, 20.0]),
    )

    # Contig 2 (map-free at wrong 0.5 cM/Mb fallback, unresolved read sharing -> range_bp ignored -> map_free_floor = 500).
    c2_pos = np.arange(2_501, dtype=np.int64) * 2_000  # span = 5,000,000 bp -> floor = 500 (vs m_morgan = 50)
    c2_map = ChromosomeGeneticMap("c2", default_rate_cm_per_mb=0.5)

    for cname, pos, sharing in (
        ("c1", c1_pos, _fake_read_sharing(500, "resolved_within", n, len(c1_pos))),
        ("c2", c2_pos, _fake_read_sharing(1500, "unresolved", n, len(c2_pos))),
    ):
        m = len(pos)
        p = np.full(m, 0.4, dtype=np.float64)
        cohort = B.hw_law(p)
        loo = np.broadcast_to(cohort[None, :, ::2], (n, m, 2)).copy()
        gl = np.ones((n, m, 3), dtype=np.float64)
        obs = np.ones((n, m), dtype=bool)
        ident = f"ev-{cname}"
        f = store.contig(cname)
        publish(
            f,
            evidence_records.EVIDENCE,
            ident,
            dict(
                schema=evidence_records.SCHEMA,
                gl_encoding="dense",
                sample_ids=list(sample_ids),
                positions=pos,
                likelihoods=gl,
                observed=obs,
                cohort_frequencies=cohort,
                loo_frequencies=loo,
                search_alleles_reversed=False,
            ),
        )
        evidence_records.write_read_sharing(f, sharing, ident)

    inputs = (EvidenceInput("c1", "ev-c1", c1_map), EvidenceInput("c2", "ev-c2", c2_map))
    params = FamilyParameters()
    terms = evidence_pass(
        tmp_path,
        inputs,
        sample_ids,
        lambda item, ev: contig_terms(ev, item.genetic_map, params, outlier_rate=0.0),
        team=1,
    )
    t1, t2 = terms
    # c1: L_M = 0.20 M -> M_target = 400; surviving after 500 bp spacing & coldspot cap = 200 + 16 + 200 = 416 -> thinned to 400.
    assert len(t1.positions) == 400
    assert np.all(np.diff(t1.positions) >= 500)
    c1_in_cold = (t1.positions >= 1_000_000) & (t1.positions <= 21_000_000)
    assert int(c1_in_cold.sum()) <= params.coldspot_plateau_cap
    assert t1.read_sharing_status == "resolved_within"
    # working-map Morgan coordinates from the same map interpolation; rtol=1e-9/atol=1e-10 far above rounding
    np.testing.assert_allclose(t1.coordinates, c1_map.cumulative_morgans(t1.positions), rtol=1e-9, atol=1e-10)

    # c2: unresolved read sharing arrives as 0; map_free_floor = ceil(5,000,000 / 10,000) = 500 overrides m_morgan = 50.
    assert len(t2.positions) == 500
    assert t2.read_sharing_status == "unresolved"
    np.testing.assert_allclose(t2.coordinates, c2_map.cumulative_morgans(t2.positions), rtol=1e-9, atol=1e-10)


def test_ulp_snap_preserves_mirror_symmetry_for_nonzero_origin_and_integer_cm_maps():
    # Regression 1: non-zero-origin map-free reversal where naive (pos[-1]*5e-8 - pos[0]*5e-8)*2000 overshoots 1400 by 1 ULP.
    pos = np.linspace(50_000, 14_050_000, 5_001, dtype=np.int64)
    keep = np.ones(len(pos), dtype=bool)
    gm = ChromosomeGeneticMap("c", default_rate_cm_per_mb=5.0)
    params = FamilyParameters()
    fwd = select_family_sites(keep, pos, gm, 0, params)
    assert len(fwd) == 1_400
    for rev_pos in (pos[-1] - pos[::-1], (pos[-1] + pos[0]) - pos[::-1]):
        rev = select_family_sites(keep[::-1], rev_pos, gm, 0, params)
        assert len(rev) == 1_400
        np.testing.assert_array_equal(fwd, (len(pos) - 1) - rev[::-1])

    # Regression 2: integer-cM supplied map reversal where 0.30 M * 2000 could overshoot 600 by 1 ULP.
    k_bp = np.array([0.0, 1e6, 15e6, 20e6])
    k_cm = np.array([0.0, 3.0, 24.0, 30.0])
    pos_m = np.linspace(0, 20_000_000, 4_001, dtype=np.int64)
    keep_m = np.ones(len(pos_m), dtype=bool)
    gm_fwd = ChromosomeGeneticMap("c", positions_bp=k_bp, map_cm=k_cm)
    gm_rev = ChromosomeGeneticMap("c", positions_bp=20e6 - k_bp[::-1], map_cm=30.0 - k_cm[::-1])
    s_fwd = select_family_sites(keep_m, pos_m, gm_fwd, 0, params)
    s_rev = select_family_sites(keep_m[::-1], 20_000_000 - pos_m[::-1], gm_rev, 0, params)
    assert len(s_fwd) == 600 and len(s_rev) == 600
    np.testing.assert_array_equal(s_fwd, (len(pos_m) - 1) - s_rev[::-1])


def test_partial_knot_maps_use_fallback_bp_and_do_not_coldspot_cap_zero_rate_tails():
    # Case A: [0, 2 Mb] knots + 28 Mb unmapped fallback tail at wrong 0.5 cM/Mb fallback rate.
    # fallback_bp = 28 Mb -> m_mapfree = 2,800 (overrides m_morgan = 300).
    pos_a = np.linspace(0, 30_000_000, 6_001, dtype=np.int64)
    gm_a = ChromosomeGeneticMap(
        "c",
        positions_bp=np.array([0.0, 2e6]),
        map_cm=np.array([0.0, 1.0]),
        default_rate_cm_per_mb=0.5,
    )
    picked_a = select_family_sites(np.ones(len(pos_a), bool), pos_a, gm_a, 0, FamilyParameters())
    # v4.53.0 D03-29: unified target integrates [0, 2 Mb] (1 cM = 20) + [2, 30 Mb] (28 Mb / 10 kb = 2,800) = 2,820.
    assert len(picked_a) == 2_820
    # Mirror symmetry of partial-knot map:
    gm_a_rev = ChromosomeGeneticMap(
        "c",
        positions_bp=np.array([28e6, 30e6]),
        map_cm=np.array([0.0, 1.0]),
        default_rate_cm_per_mb=0.5,
    )
    picked_a_rev = select_family_sites(np.ones(len(pos_a), bool), 30_000_000 - pos_a[::-1], gm_a_rev, 0, FamilyParameters())
    np.testing.assert_array_equal(picked_a, (len(pos_a) - 1) - picked_a_rev[::-1])

    # Case B: [5 Mb, 10 Mb] knots with default_rate_cm_per_mb = 0.0 and sites spanning [0, 15 Mb].
    # Unmapped zero-rate fallback tails [0, 5 Mb) and (10 Mb, 15 Mb] must NOT be collapsed by cap_coldspot_plateaus,
    # while a genuine ΔM = 0 plateau inside [6 Mb, 9 Mb] IS capped to <= 16.
    left_tail = np.linspace(0, 4_990_000, 500, dtype=np.int64)
    knot_left = np.linspace(5_000_000, 5_990_000, 100, dtype=np.int64)
    knot_cold = np.linspace(6_000_000, 9_000_000, 300, dtype=np.int64)
    knot_right = np.linspace(9_010_000, 10_000_000, 100, dtype=np.int64)
    right_tail = np.linspace(10_010_000, 15_000_000, 500, dtype=np.int64)
    pos_b = np.concatenate([left_tail, knot_left, knot_cold, knot_right, right_tail])
    gm_b = ChromosomeGeneticMap(
        "c",
        positions_bp=np.array([5e6, 6e6, 9e6, 10e6]),
        map_cm=np.array([0.0, 5.0, 5.0, 10.0]),
        default_rate_cm_per_mb=0.0,
    )
    params = FamilyParameters()
    picked_b = select_family_sites(np.ones(len(pos_b), bool), pos_b, gm_b, 0, params)
    # v4.53.0 D03-29: unified effective target integrates tails (500 + 500) + mapped interior (100 + 0 + 100) = 1,200
    # smoothly without a max(m_morgan, m_mapfree) kink, while keeping coldspot <= 16 and preserving both tails.
    assert 950 <= len(picked_b) <= 1_250
    in_left_tail = pos_b[picked_b] < 5_000_000
    in_right_tail = pos_b[picked_b] > 10_000_000
    in_cold = (pos_b[picked_b] >= 6_000_000) & (pos_b[picked_b] <= 9_000_000)
    assert int(in_left_tail.sum()) > 300 and int(in_right_tail.sum()) > 300  # tails NOT coldspot-capped!
    assert int(in_cold.sum()) <= params.coldspot_plateau_cap  # interior map coldspot IS capped!


def test_boundary_cases_target_edges_plateaus_and_cap_zero():
    # E == M_target vs E == M_target + 1:
    gm = ChromosomeGeneticMap("c", default_rate_cm_per_mb=5.0)
    params = FamilyParameters()
    # span = 1,000,000 bp at 5 cM/Mb -> M_target = 100.
    pos_eq = np.linspace(0, 1_000_000, 100, dtype=np.int64)
    picked_eq = select_family_sites(np.ones(100, bool), pos_eq, gm, 0, params)
    np.testing.assert_array_equal(picked_eq, np.arange(100, dtype=np.int64))

    pos_plus1 = np.linspace(0, 1_000_000, 101, dtype=np.int64)
    picked_plus1 = select_family_sites(np.ones(101, bool), pos_plus1, gm, 0, params)
    assert len(picked_plus1) == 100
    np.testing.assert_array_equal(picked_plus1, symmetric_stride(np.arange(101, dtype=np.int64), 100))

    # M_target == 1 on even E: matches (E - 1) // 2 (consistent with all odd targets >= 3).
    arr_even = np.arange(10, dtype=np.int64)
    assert symmetric_stride(arr_even, 1).tolist() == [4]
    assert symmetric_stride(arr_even, 3)[1] == 4
    one_cap = FamilyParameters(max_contig_sites=1)
    assert select_family_sites(np.ones(10, bool), np.arange(10, dtype=np.int64) * 1000, gm, 0, one_cap).tolist() == [4]

    # 1-site and 2-site plateaus & cap_coldspot_plateaus(..., cap=0):
    sites = np.arange(6, dtype=np.int64)
    strict_coords = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    # Zero plateaus: cap=0 must NOT empty the contig!
    np.testing.assert_array_equal(cap_coldspot_plateaus(sites, strict_coords, 0), sites)
    # Single-site coordinates (n = 1): untouched even at cap = 0.
    np.testing.assert_array_equal(cap_coldspot_plateaus(sites[:1], strict_coords[:1], 0), sites[:1])
    # One genuine 2-site ΔM=0 plateau at indices (2, 3), surrounded by strictly increasing sites:
    two_plateau_coords = np.array([0.0, 0.1, 0.2, 0.2, 0.3, 0.4])
    np.testing.assert_array_equal(cap_coldspot_plateaus(sites, two_plateau_coords, 2), sites)
    assert cap_coldspot_plateaus(sites, two_plateau_coords, 1).tolist() == [0, 1, 2, 4, 5]
    assert cap_coldspot_plateaus(sites, two_plateau_coords, 0).tolist() == [0, 1, 4, 5]

