"""H14 unit tests: variable-window design effects, Morgan+site pads, junction pin walk, and extended guarded gaps."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.painting import TrackStatus
from haplotype_reconstruction.contracts.phase import (
    PhaseBins,
    PhasePainting,
    PhaseStates,
    PhaseTransitions,
)
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.phase.component import (
    _window_chunks,
    component_bin_design_effect,
    component_emissions,
)
from haplotype_reconstruction.science.phase.junctions import JunctionInputs, homologue_pinned, withheld_joins
from haplotype_reconstruction.science.phase.painting_inputs import guarded_gaps, tie_boundaries
from haplotype_reconstruction.science.phase.parameters import (
    INTERIOR_MARGIN_MAX_SITES,
    INTERIOR_MARGIN_MIN_SITES,
    INTERIOR_MARGIN_MORGANS,
    INTERIOR_SWITCH_DISTANCE,
    SWITCH_ZONE_PAD_BINS,
    SWITCH_ZONE_PAD_MAX_SITES,
    SWITCH_ZONE_PAD_MIN_SITES,
    SWITCH_ZONE_PAD_MORGANS,
    PhaseParameters,
)
from haplotype_reconstruction.science.phase.switch_refine import interior_bin_mask, padded_switch_zone
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp10", "fp11")


def test_ragged_window_index_emissions_and_design_effect_match_resident_and_windowed():
    """Variable-size reference windows (ragged window_index) give identical resident vs windowed emissions and exact
    Kish window design effects."""
    rng = np.random.default_rng(1401)
    # 9 fine bins across 4 ragged reference windows: sizes (3, 1, 4, 1)
    win_idx = np.array([0, 0, 0, 1, 2, 2, 2, 2, 3], dtype=np.int64)
    inputs, _ = fb.component(rng, K=3, bins=9, sites_per_bin=4, window_index=win_idx)
    E_res = component_emissions(inputs, recompute=True, windowed=False)
    E_win = component_emissions(inputs, recompute=True, windowed=True)
    # Tolerance well above float64 reduction order differences across chunked vs whole-component passes.
    np.testing.assert_allclose(E_win, E_res, rtol=1e-9, atol=1e-10)
    # Pair emissions are symmetric in (track 0, track 1) by construction.
    np.testing.assert_allclose(E_res, E_res.transpose(0, 2, 1, 3), rtol=1e-9, atol=1e-10)

    de = component_bin_design_effect(inputs)
    # Every fine bin inside the same reference window shares an identical design effect.
    for w in range(4):
        cols = np.flatnonzero(win_idx == w)
        for c in cols[1:]:
            np.testing.assert_allclose(de[:, c], de[:, cols[0]], rtol=1e-9, atol=1e-10)
    # Window 2 (4 bins = 16 sites) has strictly larger design effect than window 1 (1 bin = 4 sites) at r = 0.1.
    assert np.all(de[:, 4] > de[:, 3])

    # Validation: PhasePainting and _window_chunks reject wrong length, non-zero start, and non-monotonic window_index.
    for bad in (
        np.array([0, 0, 1], dtype=np.int64),           # wrong length
        np.array([1, 1, 1, 2, 3, 3, 3, 3, 4], dtype=np.int64),  # does not start at 0
        np.array([0, 1, 0, 1, 2, 2, 2, 2, 3], dtype=np.int64),  # non-monotonic
        np.array([0, 0, 0, 2, 2, 2, 2, 2, 3], dtype=np.int64),  # skipped window id
    ):
        with pytest.raises(InvariantError):
            dataclasses.replace(inputs.painting, window_index=bad)
    with pytest.raises(InvariantError):
        _window_chunks(np.array([0, 1], dtype=np.int64), inputs.painting.bins.starts, inputs.painting.bins.stops, 4096)
    with pytest.raises(InvariantError):
        _window_chunks(
            np.array([0, 1, 0, 1, 2, 2, 2, 2, 3], dtype=np.int64),
            inputs.painting.bins.starts, inputs.painting.bins.stops, 4096,
        )


def test_morgan_site_pads_rescue_sparse_maps_cap_coldspots_and_preserve_mirror_symmetry():
    """H14 interior_bin_mask and padded_switch_zone expand on sparse fine grids, cap cleanly on Delta M = 0
    coldspots, and are bit-exact mirror-symmetric under chromosome reversal."""
    # 1. Sparse fine grid: 1 site/bin, 0.0005 M (0.05 cM) per edge -> switch at center edge e = 60.
    B_sp = 120
    dm_sp = np.full(B_sp - 1, 0.0005, dtype=np.float64)
    counts_sp = np.ones(B_sp, dtype=np.int64)
    x = np.zeros((1, 2, B_sp), dtype=np.int64)
    x[0, 1, 60:] = 1
    interior_sp = interior_bin_mask(
        x, x, min_distance=INTERIOR_SWITCH_DISTANCE, bin_distance_morgans=dm_sp, bin_site_counts=counts_sp,
    )
    # Needs >= 50 sites per flank (50 bins each side -> [10, 110) excluded, leaving 20 interior bins).
    assert int((~interior_sp[0]).sum()) == 2 * INTERIOR_MARGIN_MIN_SITES
    assert bool(interior_sp[0, 9]) and not bool(interior_sp[0, 10])
    assert not bool(interior_sp[0, 109]) and bool(interior_sp[0, 110])

    zone_sp = padded_switch_zone(
        np.array([60], dtype=np.int64), B_sp, dm_sp, counts_sp,
        min_bins=SWITCH_ZONE_PAD_BINS, min_morgans=SWITCH_ZONE_PAD_MORGANS,
        min_sites=SWITCH_ZONE_PAD_MIN_SITES, max_sites=SWITCH_ZONE_PAD_MAX_SITES,
    )
    # Needs >= 25 sites per flank -> [35, 85) included (50 bins total).
    assert int(zone_sp.sum()) == 2 * SWITCH_ZONE_PAD_MIN_SITES
    assert not bool(zone_sp[34]) and bool(zone_sp[35]) and bool(zone_sp[84]) and not bool(zone_sp[85])

    # 2. Dense grid: 60 sites/bin, 0.003 M/edge -> stops right at min_bins (2 for interior, 1 for switch zone).
    B_dn = 20
    dm_dn = np.full(B_dn - 1, 0.003, dtype=np.float64)
    counts_dn = np.full(B_dn, 60, dtype=np.int64)
    x_dn = np.zeros((1, 2, B_dn), dtype=np.int64)
    x_dn[0, 1, 10:] = 1
    interior_dn = interior_bin_mask(
        x_dn, x_dn, min_distance=INTERIOR_SWITCH_DISTANCE, bin_distance_morgans=dm_dn, bin_site_counts=counts_dn,
    )
    assert int((~interior_dn[0]).sum()) == 2 * INTERIOR_SWITCH_DISTANCE
    zone_dn = padded_switch_zone(
        np.array([10], dtype=np.int64), B_dn, dm_dn, counts_dn,
        min_bins=SWITCH_ZONE_PAD_BINS, min_morgans=SWITCH_ZONE_PAD_MORGANS,
        min_sites=SWITCH_ZONE_PAD_MIN_SITES, max_sites=SWITCH_ZONE_PAD_MAX_SITES,
    )
    assert int(zone_dn.sum()) == 2 * SWITCH_ZONE_PAD_BINS

    # 3. Delta M = 0 coldspot: 128 sites/bin, dm = 0.0 -> capped strictly at max_sites (512 = 4 bins; 256 = 2 bins).
    B_cold = 30
    dm_cold = np.zeros(B_cold - 1, dtype=np.float64)
    counts_cold = np.full(B_cold, 128, dtype=np.int64)
    x_cold = np.zeros((1, 2, B_cold), dtype=np.int64)
    x_cold[0, 1, 15:] = 1
    interior_cold = interior_bin_mask(
        x_cold, x_cold, min_distance=INTERIOR_SWITCH_DISTANCE, bin_distance_morgans=dm_cold, bin_site_counts=counts_cold,
    )
    assert int((~interior_cold[0]).sum()) == 2 * (INTERIOR_MARGIN_MAX_SITES // 128)
    zone_cold = padded_switch_zone(
        np.array([15], dtype=np.int64), B_cold, dm_cold, counts_cold,
        min_bins=SWITCH_ZONE_PAD_BINS, min_morgans=SWITCH_ZONE_PAD_MORGANS,
        min_sites=SWITCH_ZONE_PAD_MIN_SITES, max_sites=SWITCH_ZONE_PAD_MAX_SITES,
    )
    assert int(zone_cold.sum()) == 2 * (SWITCH_ZONE_PAD_MAX_SITES // 128)

    # 4. Exact chromosome-mirror symmetry on asymmetric non-uniform maps & counts.
    rng = np.random.default_rng(1402)
    B_asym = 45
    dm_asym = rng.uniform(0.0, 0.0012, size=B_asym - 1)
    dm_asym[10:18] = 0.0  # embedded coldspot
    counts_asym = rng.integers(1, 90, size=B_asym, dtype=np.int64)
    x_def = np.zeros((2, 2, B_asym), dtype=np.int64)
    x_mir = np.zeros((2, 2, B_asym), dtype=np.int64)
    x_def[0, 1, 14:] = 1
    x_mir[0, 1, 31:] = 2
    x_def[1, 0, 22:] = 1
    x_mir[1, 0, 22:] = 1
    m_fwd = interior_bin_mask(
        x_def, x_mir, bin_distance_morgans=dm_asym, bin_site_counts=counts_asym,
    )
    m_rev = interior_bin_mask(
        x_def[:, :, ::-1], x_mir[:, :, ::-1], bin_distance_morgans=dm_asym[::-1], bin_site_counts=counts_asym[::-1],
    )
    np.testing.assert_array_equal(m_rev, m_fwd[:, ::-1])

    edges_fwd = np.array([7, 14, 33], dtype=np.int64)
    edges_rev = (B_asym - edges_fwd)[::-1]
    z_fwd = padded_switch_zone(edges_fwd, B_asym, dm_asym, counts_asym)
    z_rev = padded_switch_zone(edges_rev, B_asym, dm_asym[::-1], counts_asym[::-1])
    np.testing.assert_array_equal(z_rev, z_fwd[::-1])

    # 5. 1000 cM knot-backed ChromosomeGeneticMap.interval_morgans reversal symmetry on exact 0.10 cM bins (MAJOR-2):
    #    float64 cumulative-Morgan subtraction ULP drift (~2e-15 M/edge at 10 M) must cause 0 asymmetric edges.
    B_long = 10_000  # 10,000 bins x 0.10 cM = 1,000 cM (10 M)
    max_bp = 200_000_013.0
    centers_long = np.linspace(0.0, max_bp, B_long + 1, dtype=np.float64)
    centers_long = 0.5 * (centers_long[:-1] + centers_long[1:])
    gmap_long = ChromosomeGeneticMap(
        "chrLong",
        positions_bp=np.array([0.0, max_bp], dtype=np.float64),
        map_cm=np.array([0.0, 1000.0], dtype=np.float64),
        default_rate_cm_per_mb=5.0,
    )
    dm_long_fwd = np.asarray(gmap_long.interval_morgans(centers_long[:-1], centers_long[1:]), dtype=np.float64)
    centers_long_rev = max_bp - centers_long[::-1]
    dm_long_rev = np.asarray(gmap_long.interval_morgans(centers_long_rev[:-1], centers_long_rev[1:]), dtype=np.float64)
    counts_long = np.full(B_long, 30, dtype=np.int64)
    # Test switches spanning near start, middle, and far 900-995 cM end (where cumulative M ~ 10.0)
    test_edges = np.array([25, 2500, 5000, 7500, 9000, 9500, 9950], dtype=np.int64)
    test_edges_rev = (B_long - test_edges)[::-1]
    z_long_fwd = padded_switch_zone(test_edges, B_long, dm_long_fwd, counts_long)
    z_long_rev = padded_switch_zone(test_edges_rev, B_long, dm_long_rev, counts_long[::-1])
    assert int(np.sum(z_long_rev != z_long_fwd[::-1])) == 0

    x_long = np.zeros((1, 2, B_long), dtype=np.int64)
    for k, e in enumerate(test_edges):
        x_long[0, 1, e:] = (k + 1) % 2
    im_long_fwd = interior_bin_mask(x_long, x_long, bin_distance_morgans=dm_long_fwd, bin_site_counts=counts_long)
    im_long_rev = interior_bin_mask(
        x_long[:, :, ::-1], x_long[:, :, ::-1], bin_distance_morgans=dm_long_rev, bin_site_counts=counts_long[::-1],
    )
    assert int(np.sum(im_long_rev != im_long_fwd[:, ::-1])) == 0


def test_junction_pin_morgan_walk_tromau_audit_caps_and_mirror_symmetry():
    """H14 junction_pin uses 2.0 cM / 1000 sites (preventing TroMau chr6 1.0 cM shrinkage), caps coldspots at
    max_bp, caps sparse walks at max_morgans_sparse, and is bit-exact mirror-symmetric."""
    # 1. TroMau chr6-like 5 cM/Mb fine grid: 25 sites/bin, 0.0005 M (0.05 cM) = 10 kb per edge.
    #    Parent 0 carries (0, 2), child 1 carries (0, 1) copying parent 0 hom 0 across j = 60.
    #    Give parent 0 0.25 nats/bin -> 20 bins (1.0 cM, 500 sites) yields 5.0 < 6.91 nats (FAILS under 1.0 cM/250s),
    #    while 40 bins (2.0 cM, 1000 sites) yields 10.0 >= 6.91 nats (PASSES under default 2.0 cM/1000s!).
    N, S, B, j = 2, 4, 120, 60
    X = np.zeros((N, 2, B), dtype=np.int64)
    X[0, 0, :], X[0, 1, :] = 0, 2
    X[1, 0, :], X[1, 1, :] = 0, 1
    par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    V = np.full((N, 2, B), -1, dtype=np.int8)
    V[1, 0, :] = 0
    E = np.full((N, S, S, B), -0.25, dtype=np.float64)
    E[0, 0, 2, :] = E[0, 2, 0, :] = 0.0
    dm = np.full(B - 1, 0.0005, dtype=np.float64)
    centers = np.arange(B, dtype=np.float64) * 10_000.0
    sites = np.full(B, 25, dtype=np.int64)

    cfg_narrow = PhaseParameters(junction_pin_morgans=0.01, junction_pin_min_sites=250)
    cfg_default = PhaseParameters()
    assert cfg_default.junction_pin_morgans == 0.02 and cfg_default.junction_pin_min_sites == 1000
    assert homologue_pinned(JunctionInputs(X, V, E, par, cfg_narrow, dm, centers, sites), 0, 0, j, 0, 1) is False
    assert homologue_pinned(JunctionInputs(X, V, E, par, cfg_default, dm, centers, sites), 0, 0, j, 0, 1) is True

    # 2. Coldspot 2 Mb cap: dm = 0, 500 kb/bin, 500 sites/bin -> min_sites=1000 met at 2 bins (500 kb),
    #    within_morgan continues while dbp <= 2 Mb (steps 0..4 = 5 bins: 0, 0.5, 1.0, 1.5, 2.0 Mb), stops at step 5!
    dm_cold = np.zeros(B - 1, dtype=np.float64)
    centers_cold = np.arange(B, dtype=np.float64) * 500_000.0
    sites_cold = np.full(B, 500, dtype=np.int64)
    E_cold = np.full((N, S, S, B), -1.0, dtype=np.float64)
    E_cold[0, 0, 2, :] = E_cold[0, 2, 0, :] = 0.0
    # 5 bins * 1.0 nat = 5.0 nats -> passes threshold 4.9, fails threshold 5.1!
    assert homologue_pinned(
        JunctionInputs(X, V, E_cold, par, PhaseParameters(junction_pin_nats=4.9), dm_cold, centers_cold, sites_cold),
        0, 0, j, 0, 1,
    ) is True
    assert homologue_pinned(
        JunctionInputs(X, V, E_cold, par, PhaseParameters(junction_pin_nats=5.1), dm_cold, centers_cold, sites_cold),
        0, 0, j, 0, 1,
    ) is False

    # 3. Sparse Delta M = 0 coldspot cap (MINOR-5): 1 site per 100 kb with dm = 0 must stop at max_bp (2 Mb = 21 bins)
    #    rather than walking 1,000 sites = 100 Mb through an un-recombining coldspot!
    dm_sp_cold = np.zeros(B - 1, dtype=np.float64)
    centers_sp_cold = np.arange(B, dtype=np.float64) * 100_000.0
    sites_sp_cold = np.ones(B, dtype=np.int64)
    # 21 bins (steps 0..20 = 0..2.0 Mb) * 1.0 nat = 21.0 nats -> passes 20.9, fails 21.1!
    assert homologue_pinned(
        JunctionInputs(X, V, E_cold, par, PhaseParameters(junction_pin_nats=20.9), dm_sp_cold, centers_sp_cold, sites_sp_cold),
        0, 0, j, 0, 1,
    ) is True
    assert homologue_pinned(
        JunctionInputs(X, V, E_cold, par, PhaseParameters(junction_pin_nats=21.1), dm_sp_cold, centers_sp_cold, sites_sp_cold),
        0, 0, j, 0, 1,
    ) is False

    # 4. Sparse-map 25 cM cap: 0.05 M (5 cM) per edge, 1 site/bin -> stops at 6 bins (0..5 steps = 0.25 M).
    dm_sp = np.full(B - 1, 0.05, dtype=np.float64)
    centers_sp = np.arange(B, dtype=np.float64) * 100_000.0
    sites_sp = np.ones(B, dtype=np.int64)
    assert homologue_pinned(
        JunctionInputs(X, V, E_cold, par, PhaseParameters(junction_pin_nats=5.9), dm_sp, centers_sp, sites_sp),
        0, 0, j, 0, 1,
    ) is True
    assert homologue_pinned(
        JunctionInputs(X, V, E_cold, par, PhaseParameters(junction_pin_nats=6.1), dm_sp, centers_sp, sites_sp),
        0, 0, j, 0, 1,
    ) is False

    # 4. Exact chromosome-mirror symmetry on asymmetric non-uniform bins & emissions.
    rng = np.random.default_rng(1403)
    B_m = 40
    dm_m = rng.uniform(0.0, 0.003, size=B_m - 1)
    centers_m = np.cumsum(np.r_[1000.0, rng.uniform(5_000.0, 80_000.0, size=B_m - 1)])
    sites_m = rng.integers(5, 80, size=B_m, dtype=np.int64)
    X_m = np.zeros((N, 2, B_m), dtype=np.int64)
    X_m[0, 0, :], X_m[0, 1, :] = 0, 2
    X_m[1, 0, :], X_m[1, 1, :] = 0, 1
    V_m = np.full((N, 2, B_m), -1, dtype=np.int8)
    V_m[1, 0, :] = 0
    E_m = np.full((N, S, S, B_m), 0.0, dtype=np.float64)
    pen = rng.uniform(0.1, 0.8, size=B_m)
    for b in range(B_m):
        E_m[0, :, :, b] = -pen[b]
        E_m[0, 0, 2, b] = E_m[0, 2, 0, b] = 0.0
    centers_rev = centers_m[-1] - centers_m[::-1] + centers_m[0]
    for j_test in (12, 20, 27):
        for thresh in (3.0, 5.0, 7.0, 9.0):
            cfg_t = PhaseParameters(junction_pin_nats=thresh)
            fwd = homologue_pinned(JunctionInputs(X_m, V_m, E_m, par, cfg_t, dm_m, centers_m, sites_m), 0, 0, j_test, 0, 1)
            rev = homologue_pinned(
                JunctionInputs(X_m[:, :, ::-1], V_m[:, :, ::-1], E_m[:, :, :, ::-1], par, cfg_t, dm_m[::-1], centers_rev, sites_m[::-1]),
                0, 0, B_m - j_test, 0, 1,
            )
            assert fwd == rev


def _mk_gap_painting(member_ids, status, decoded, member_sets):
    """Minimal PhasePainting of 1 sample for testing extended guarded_gaps across arbitrary statuses."""
    member_ids = np.asarray(member_ids, dtype=np.int32)
    status = np.asarray(status, dtype=np.uint8)
    decoded = np.asarray(decoded, dtype=np.int8)
    B = member_ids.shape[1]
    edges = (np.arange(B + 1, dtype=np.int64) + 1) * 10
    positions = edges[:-1].copy()
    states = PhaseStates(
        positions, np.zeros((4, B), dtype=np.int8), tuple((r,) for r in range(4)), np.full(B, 0.5), 5,
    )
    painting = PhasePainting(
        states,
        PhaseBins(np.arange(B, dtype=np.int64), np.arange(1, B + 1, dtype=np.int64), positions.astype(np.float64), edges),
        PhaseTransitions(np.full(max(0, B - 1), 1e-15), np.full(5, 0.2), 0.0),
        np.tile(np.arange(5, dtype=np.int32), (B, 1)),
        np.array([True]),
        member_ids[None].copy(),
        member_ids[None].copy(),
        status[None],
        member_ids[None],
        tuple(member_sets),
        None,
        0.005,
        -50.0,
        np.arange(B, dtype=np.int64),
        sample_ids=("s0",),
        panel_inference=np.zeros((4, B), dtype=np.int8),
        paths=decoded[None],
    )
    return painting, positions


def test_extended_guarded_gaps_bridges_safe_local_eq_and_switch_intervals_and_refuses_unsafe_cases():
    """Extended guarded_gaps bridges safe LOCAL_ALLELE_EQUIVALENCE, SWITCH_INTERVAL, and mixed gaps when supported
    by both solves, while strictly refusing switches, homozygous flanks, solve disagreements, and decoded switches."""
    # member_sets: 0=(), 1=(0,), 2=(1,), 3=(2,), 4=(3,), 5=(0, 2), 6=(1, 3), 7=(0, 1)
    msets = ((), (0,), (1,), (2,), (3,), (0, 2), (1, 3), (0, 1))
    NAMED = int(TrackStatus.SINGLETON_NAMED)
    LOW = int(TrackStatus.LOW_POSTERIOR_ABSTENTION)
    LOC = int(TrackStatus.LOCAL_ALLELE_EQUIVALENCE)
    SW = int(TrackStatus.SWITCH_INTERVAL)
    POOL = int(TrackStatus.POOLED_EQUIVALENCE)
    BG = int(TrackStatus.BACKGROUND)
    UNANCH = int(TrackStatus.UNANCHORED_TRAJECTORY)
    INELIG = int(TrackStatus.INELIGIBLE_NO_EVIDENCE)

    # 1. Safe LOCAL_ALLELE_EQUIVALENCE on both tracks with overlapping ambiguous set ({A, B}, {A, B}):
    #    plain tie_boundaries emits [0, 1] (both boundaries are ties), guarded bridges it to []!
    mids_ov_loc = [[1, 7, 1], [2, 7, 2]]
    stat = [[NAMED, LOC, NAMED], [NAMED, LOC, NAMED]]
    dec = [[0, 0, 0], [1, 1, 1]]
    p_ov_loc, pos_ov_loc = _mk_gap_painting(mids_ov_loc, stat, dec, msets)
    solve_direct = np.asarray(dec, dtype=np.int64)[None]
    assert tie_boundaries((p_ov_loc,), pos_ov_loc, range(1))[0].tolist() == [0, 1]
    assert guarded_gaps(p_ov_loc, 0, (solve_direct, solve_direct)).tolist() == [False, True, False]
    assert tie_boundaries((p_ov_loc,), pos_ov_loc, range(1), solves=(solve_direct, solve_direct))[0].tolist() == []

    # 1b. Safe LOCAL_ALLELE_EQUIVALENCE with disjoint candidate sets ({A,C}, {B,D}): bridged, 0 ties!
    mids = [[1, 5, 1], [2, 6, 2]]
    p, pos = _mk_gap_painting(mids, stat, dec, msets)
    assert guarded_gaps(p, 0, (solve_direct, solve_direct)).tolist() == [False, True, False]
    assert tie_boundaries((p,), pos, range(1), solves=(solve_direct, solve_direct))[0].tolist() == []

    # 2. Safe one-track LOCAL_ALLELE_EQUIVALENCE: (A, B) | (A, {B,D}) | (A, B) -> bridged!
    stat_one = [[NAMED, NAMED, NAMED], [NAMED, LOC, NAMED]]
    p_one, pos_one = _mk_gap_painting([[1, 1, 1], [2, 6, 2]], stat_one, dec, msets)
    assert guarded_gaps(p_one, 0, (solve_direct, solve_direct)).tolist() == [False, True, False]
    assert tie_boundaries((p_one,), pos_one, range(1), solves=(solve_direct, solve_direct))[0].tolist() == []

    # 3. Safe mixed run [LOW, LOC, SW]: (A, B) | LOW | LOC | SW | (A, C) with anchor A -> bridged!
    mids_mix = [[1, 0, 5, 0, 1], [2, 0, 6, 0, 3]]
    stat_mix = [[NAMED, LOW, LOC, SW, NAMED], [NAMED, LOW, LOC, SW, NAMED]]
    dec_mix = [[0, 0, 0, 0, 0], [1, 1, 1, 2, 2]]
    p_mix, pos_mix = _mk_gap_painting(mids_mix, stat_mix, dec_mix, msets)
    s_mix = np.asarray(dec_mix, dtype=np.int64)[None]
    assert guarded_gaps(p_mix, 0, (s_mix, s_mix)).tolist() == [False, True, True, True, False]
    assert tie_boundaries((p_mix,), pos_mix, range(1), solves=(s_mix, s_mix))[0].tolist() == []

    # 4. ADVERSARIAL SAFETY: true switch inside LOCAL_EQ gap where solves swap (or disagree) -> REFUSED!
    solve_swap = np.asarray([[0, 0, 1], [1, 1, 0]], dtype=np.int64)[None]
    assert guarded_gaps(p, 0, (solve_swap, solve_swap)).tolist() == [False, False, False]
    assert guarded_gaps(p, 0, (solve_direct, solve_swap)).tolist() == [False, False, False]

    # 5. ADVERSARIAL SAFETY: disjoint flank switch (A, B) | LOC | (C, D) -> direct == swapped -> REFUSED!
    p_disj, pos_disj = _mk_gap_painting([[1, 5, 3], [2, 6, 4]], stat, [[0, 0, 2], [1, 1, 3]], msets)
    s_disj = np.asarray([[0, 0, 2], [1, 1, 3]], dtype=np.int64)[None]
    assert guarded_gaps(p_disj, 0, (s_disj, s_disj)).tolist() == [False, False, False]

    # 6. ADVERSARIAL SAFETY: homozygous flank (A, A) | LOC | (A, B) -> REFUSED!
    p_hom_flank, _ = _mk_gap_painting([[1, 5, 1], [1, 6, 2]], stat, [[0, 0, 0], [0, 1, 1]], msets)
    assert guarded_gaps(p_hom_flank, 0, (solve_direct, solve_direct)).tolist() == [False, False, False]

    # 7. ADVERSARIAL SAFETY: overlapping pooled flank ({A, B}, {A, C}) | LOC | (A, B) -> REFUSED!
    p_ov, _ = _mk_gap_painting([[7, 5, 1], [5, 6, 2]], [[POOL, LOC, NAMED], [POOL, LOC, NAMED]], dec, msets)
    assert guarded_gaps(p_ov, 0, (solve_direct, solve_direct)).tolist() == [False, False, False]

    # 8. ADVERSARIAL SAFETY: homozygous SINGLETON_NAMED (A, A) is NEVER treated as a gap bin!
    p_hom_mid, _ = _mk_gap_painting([[1, 1, 1], [2, 1, 2]], [[NAMED, NAMED, NAMED], [NAMED, NAMED, NAMED]], dec, msets)
    assert guarded_gaps(p_hom_mid, 0, (solve_direct, solve_direct)).tolist() == [False, False, False]

    # 9. ADVERSARIAL SAFETY: gap touching component edge -> REFUSED!
    p_edge, _ = _mk_gap_painting([[5, 1, 1], [6, 2, 2]], [[LOC, NAMED, NAMED], [LOC, NAMED, NAMED]], dec, msets)
    assert guarded_gaps(p_edge, 0, (solve_direct, solve_direct)).tolist() == [False, False, False]

    # 10. ADVERSARIAL SAFETY (MAJOR-1): bins with BACKGROUND, UNANCHORED_TRAJECTORY, or INELIGIBLE_NO_EVIDENCE
    #     paired with LOCAL_ALLELE_EQUIVALENCE / SWITCH_INTERVAL / LOW_POSTERIOR_ABSTENTION are NEVER bridged!
    for blk_status, other_status in ((BG, LOC), (UNANCH, SW), (INELIG, LOW)):
        p_blk, pos_blk = _mk_gap_painting(
            [[1, 0, 1], [2, 0, 2]],
            [[NAMED, blk_status, NAMED], [NAMED, other_status, NAMED]],
            dec,
            msets,
        )
        assert guarded_gaps(p_blk, 0, (solve_direct, solve_direct)).tolist() == [False, False, False]
        assert tie_boundaries((p_blk,), pos_blk, range(1), solves=(solve_direct, solve_direct))[0].tolist() == [0, 1]

    # 11. ADVERSARIAL SAFETY: decoded path itself switches (A, B) -> (C, D) -> (A, B), goes homozygous (A, A), or
    #     swaps (A, B) -> (B, A) -> (A, B) inside bridged LOC gap -> tie_boundaries STILL emits [0, 1]!
    for bad_dec in ([[0, 2, 0], [1, 3, 1]], [[0, 0, 0], [1, 0, 1]], [[0, 1, 0], [1, 0, 1]]):
        p_dec_bad, pos_dec_bad = _mk_gap_painting(mids, stat, bad_dec, msets)
        assert guarded_gaps(p_dec_bad, 0, (solve_direct, solve_direct)).tolist() == [False, True, False]
        assert tie_boundaries((p_dec_bad,), pos_dec_bad, range(1), solves=(solve_direct, solve_direct))[0].tolist() == [0, 1]

    # 12. Exact chromosome-mirror symmetry & track-swap equivariance!
    p_mix_rev, _ = _mk_gap_painting(
        np.asarray(mids_mix)[:, ::-1], np.asarray(stat_mix)[:, ::-1], np.asarray(dec_mix)[:, ::-1], msets,
    )
    s_mix_rev = s_mix[:, :, ::-1]
    assert guarded_gaps(p_mix_rev, 0, (s_mix_rev, s_mix_rev)).tolist() == guarded_gaps(p_mix, 0, (s_mix, s_mix)).tolist()[::-1]

    p_mix_swap, _ = _mk_gap_painting(
        np.asarray(mids_mix)[::-1], np.asarray(stat_mix)[::-1], np.asarray(dec_mix)[::-1], msets,
    )
    s_mix_swap = s_mix[:, ::-1, :]
    assert guarded_gaps(p_mix_swap, 0, (s_mix_swap, s_mix_swap)).tolist() == guarded_gaps(p_mix, 0, (s_mix, s_mix)).tolist()
