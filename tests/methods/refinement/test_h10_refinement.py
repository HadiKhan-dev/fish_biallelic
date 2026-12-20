"""H10: Morgan refinement surrogate sub-binning, Morgan-clamped windows, and Morgan-capped site exchange."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.science.assembly import exchange
from haplotype_reconstruction.science.assembly.exchange import (
    SITE_EXCHANGE_MAX_COARSE_MORGANS,
    SITE_EXCHANGE_MAX_COARSE_SITES,
    coded_alleles,
    shared_exchange_support,
    site_exchange_coarse_grid,
    site_exchange_pass,
    site_exchange_prices,
)
from haplotype_reconstruction.science.assembly.refinement.beam import WindowBeam, compose_bin_resets
from haplotype_reconstruction.science.assembly.refinement.component_workspace import (
    ComponentWorkspace,
    map_hazards,
    morgan_surrogate_bins,
    surrogate_block_bins,
)
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    COARSE_WINDOW_MAX,
    COARSE_WINDOW_MIN,
    COARSE_WINDOW_MORGANS,
    DEFAULT_RESET_RATE,
    DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK,
    DEFAULT_SURROGATE_ONE_BIN_MORGANS,
    FINE_WINDOW_MAX,
    FINE_WINDOW_MIN,
    FINE_WINDOW_MORGANS,
    LONG_CORRECTION_MAX,
    LONG_CORRECTION_MIN,
    LONG_WINDOW_MAX,
    LONG_WINDOW_MIN,
    LONG_WINDOW_MORGANS,
    MAP_PROBABILITY_FLOOR,
    RefinementParameters,
)
from haplotype_reconstruction.science.assembly.refinement.proposals import (
    RefinementWindows,
    refinement_windows,
    window_templates,
)
from haplotype_reconstruction.stages.assembly.storage import Windows
from tests.methods.refinement import _builders as B


def _dummy_panel(block: int, site_start: int, positions: np.ndarray, rows: int = 3) -> PreparedPanel:
    pos = np.asarray(positions, dtype=np.int64)
    length = len(pos)
    inf = np.zeros((rows, length), dtype=np.int8)
    for r in range(rows):
        inf[r, r % max(1, length) :: max(1, rows)] = 1
    return PreparedPanel(
        block=block,
        site_start=site_start,
        positions=pos,
        kept=np.ones(length, dtype=np.bool_),
        released=inf.copy(),
        inference=inf,
        alt_probability=np.where(inf == 1, 0.99, 0.01),
        support=np.full((rows, length), 10.0, dtype=np.float64),
    )


def _mirror_map(gm: ChromosomeGeneticMap, chrom_len: int) -> ChromosomeGeneticMap:
    if not gm.has_map:
        return gm
    pos = np.asarray(gm.positions_bp, dtype=np.float64)
    cm = np.asarray(gm.map_cm, dtype=np.float64)
    return ChromosomeGeneticMap(
        contig=gm.contig + "_rev",
        positions_bp=float(chrom_len) - pos[::-1],
        map_cm=float(cm[-1]) - cm[::-1],
        default_rate_cm_per_mb=gm.default_rate_cm_per_mb,
    )


def _mirror_panels(panels: tuple[PreparedPanel, ...], chrom_len: int) -> tuple[PreparedPanel, ...]:
    mirrored = []
    offset = 0
    for idx, panel in enumerate(reversed(panels)):
        pos = int(chrom_len) - np.asarray(panel.positions, dtype=np.int64)[::-1]
        mirrored.append(
            replace(
                panel,
                block=idx,
                site_start=offset,
                positions=pos,
                kept=panel.kept[::-1].copy(),
                released=panel.released[:, ::-1].copy(),
                inference=panel.inference[:, ::-1].copy(),
                alt_probability=panel.alt_probability[:, ::-1].copy(),
                support=panel.support[:, ::-1].copy(),
            )
        )
        offset += panel.sites
    return tuple(mirrored)


def test_dense_10x_block_stays_one_bin_and_uses_one_bin_fast_path():
    """Synthetic 10x dense blocks (1,700 sites in 0.25 cM) stay m_b = 1 (keeping _parent_one_bin active)
    and refinement repairs a planted chimeric switch cleanly."""
    rng = np.random.default_rng(44010)
    blocks, sites_per_block, founders, samples = 4, 1700, 4, 24
    total_sites = blocks * sites_per_block
    bp_per_block = 50_000  # 50 kb * 5 cM/Mb = 0.25 cM exactly
    gm = ChromosomeGeneticMap("dense10x", default_rate_cm_per_mb=5.0)
    truth = rng.integers(0, 2, size=(founders, total_sites), dtype=np.int8)
    panels = []
    for b in range(blocks):
        s, e = b * sites_per_block, (b + 1) * sites_per_block
        start_bp = b * (bp_per_block + 1000) + 100
        pos = np.round(np.linspace(start_bp, start_bp + bp_per_block, sites_per_block)).astype(np.int64)
        inf = truth[:, s:e].copy()
        panels.append(
            PreparedPanel(
                block=b,
                site_start=s,
                positions=pos,
                kept=np.ones(sites_per_block, dtype=np.bool_),
                released=inf.copy(),
                inference=inf,
                alt_probability=np.where(inf == 1, 0.999, 0.001),
                support=np.full(inf.shape, 20.0, dtype=np.float64),
            )
        )
    # Every block has 1,700 sites in exactly 0.25 cM (including exact boundary snap!).
    site_bins, bin_counts, _ = morgan_surrogate_bins(panels, gm)
    assert_array_equal(bin_counts, [1, 1, 1, 1])
    assert all(np.all(sb == 0) for sb in site_bins)

    # Simulate straight diploid carriers and inject a chimera between founders 0 and 1 at block 2.
    pairs = [(a, b) for a in range(founders) for b in range(a, founders)]
    dosage = np.empty((samples, total_sites), dtype=np.int64)
    for s_idx in range(samples):
        a, b = pairs[s_idx % len(pairs)]
        dosage[s_idx] = truth[a] + truth[b]
    evidence = B.centred_evidence(dosage, rng, error=0.01)

    def factory(ev, kept, partial, hazards):
        return Windows(ev, kept, partial, hazards, resident=True, capacity=total_sites)

    ws = ComponentWorkspace(panels, evidence, genetic_map=gm, windows_factory=factory, corrected=True)
    assert_array_equal(ws.bin_counts, [1, 1, 1, 1])
    assert [e.shape[2] for e in ws.emissions] == [1, 1, 1, 1]

    init_rows = np.tile(np.arange(founders, dtype=np.int64)[:, None], (1, blocks))
    init_rows[0, 2:] = 1
    init_rows[1, 2:] = 0
    eng = B.engine(ws, polish=False)
    fit = eng.converge(init_rows, "dense10x", B.team(1))
    assert fit.summary.converged
    # Every repaired founder row must be constant across all 4 blocks (chimera undone).
    assert all(len(set(row.tolist())) == 1 for row in fit.rows)


def test_wide_sparse_block_splits_symmetrically_and_coldspot_stays_one_bin():
    """Wide sparse blocks split symmetrically into up to 4 Morgan sub-bins (omitting empty bins),
    0 cM coldspots stay m_b = 1, and ULP drift at 0.25 cM snaps cleanly to m_b = 1."""
    assert (DEFAULT_SURROGATE_ONE_BIN_MORGANS, DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK) == (0.0025, 4)
    gm = ChromosomeGeneticMap("sparse", default_rate_cm_per_mb=5.0)

    # v4.53.0 D07-07: center-anchored fixed-width Morgan grid (odd_cap=3 for max_bins=4) yields
    # 3 symmetric sub-bins without ceil_snap / even-midpoint jumps while keeping n_bins <= max_bins.
    pos_1cm = np.round(np.linspace(1000, 201_000, 100)).astype(np.int64)
    sb, m_b, centers = surrogate_block_bins(pos_1cm, gm)
    assert m_b == 3
    assert len(centers) == 3
    # Exact mirror symmetry of sub-bin assignments and Morgan centres.
    chrom_len = 300_000
    pos_rev = chrom_len - pos_1cm[::-1]
    sb_rev, m_b_rev, centers_rev = surrogate_block_bins(pos_rev, gm)
    assert m_b_rev == m_b == 3
    assert_array_equal(sb_rev, (m_b - 1) - sb[::-1])
    # 1e-9 relative / 1e-10 absolute: linear map reflection agreement well above float64 rounding.
    assert_allclose(np.diff(centers_rev), np.diff(centers)[::-1], rtol=1e-9, atol=1e-10)

    # Intermediate spans and upper clamp: center-anchored grid stays 3 symmetric bins across 0.50-2.0 cM (no jump).
    for span_bp, expected_m in ((100_000, 3), (150_000, 3), (400_000, 3)):
        pos = np.round(np.linspace(0, span_bp, 40)).astype(np.int64)
        _, got_m, _ = surrogate_block_bins(pos, gm)
        assert got_m == expected_m

    # Sub-1e-12 ULP snap at the exact 0.25 cM boundary keeps m_b = 1.
    pos_edge = np.array([0, 50_000], dtype=np.int64)
    _, got_edge, _ = surrogate_block_bins(pos_edge, gm, one_bin_morgans=0.0025 * (1.0 - 1e-15))
    assert got_edge == 1

    # Sparse block with empty middle sub-bins omits them cleanly while preserving mirror symmetry.
    pos_gapped = np.array([0, 100, 199_900, 200_000], dtype=np.int64)  # 1.0 cM span, 2 sites at each end
    sb_gap, m_gap, c_gap = surrogate_block_bins(pos_gapped, gm)
    assert m_gap == 2
    assert_array_equal(sb_gap, [0, 0, 1, 1])
    assert len(c_gap) == 2

    # 0 cM coldspot stays m_b = 1 under both zero-rate map and flat piecewise-linear map.
    zero_map = ChromosomeGeneticMap("cold_zero", default_rate_cm_per_mb=0.0)
    flat_map = ChromosomeGeneticMap("cold_flat", positions_bp=[0.0, 1_000_000.0], map_cm=[1.0, 1.0])
    for cold_map in (zero_map, flat_map):
        sb_c, m_c, c_c = surrogate_block_bins(pos_1cm, cold_map)
        assert m_c == 1
        assert_array_equal(sb_c, np.zeros(len(pos_1cm), dtype=np.int64))
        assert len(c_c) == 1

    # Fallback when genetic_map is None stays m_b = 1 without raising.
    sb_none, m_none, c_none = surrogate_block_bins(pos_1cm, None)
    assert m_none == 1
    assert_array_equal(sb_none, np.zeros(len(pos_1cm), dtype=np.int64))
    assert len(c_none) == 1


def test_window_beam_hazards_match_variable_surrogate_bin_centers():
    """WindowBeam uses exact per-bin Morgan hazards from ComponentWorkspace.bin_centers_morgans
    when blocks have variable m_b (coldspot 1-bin, dense 1-bin, wide 3-bin and 4-bin)."""
    rng = np.random.default_rng(44011)
    # Piecewise-linear map: [0, 100kb] = 0 cM coldspot, [100kb, 600kb] = 5 cM/Mb.
    gm = ChromosomeGeneticMap(
        "mixed",
        positions_bp=[0.0, 100_000.0, 600_000.0],
        map_cm=[0.0, 0.0, 2.5],
        default_rate_cm_per_mb=5.0,
    )
    # Block 0: 0 cM coldspot (m_b=1); Block 1: 0.25 cM (m_b=1); Block 2: 0.75 cM (m_b=3); Block 3: 1.0 cM (m_b=4).
    specs = [
        np.linspace(10_000, 90_000, 12),
        np.linspace(100_000, 150_000, 12),
        np.linspace(160_000, 310_000, 12),
        np.linspace(320_000, 520_000, 12),
    ]
    panels = tuple(_dummy_panel(b, b * 12, np.round(p).astype(np.int64), rows=3) for b, p in enumerate(specs))
    dosage = rng.integers(0, 3, size=(6, 48), dtype=np.int64)
    evidence = B.centred_evidence(dosage, rng, error=0.02)

    def factory(ev, kept, partial, hazards):
        return Windows(ev, kept, partial, hazards, resident=True, capacity=48)

    ws = ComponentWorkspace(panels, evidence, genetic_map=gm, windows_factory=factory)
    # v4.53.0 D07-07: center-anchored odd_cap=3 keeps both 0.75 cM and 1.0 cM blocks at 3 symmetric bins (8 total).
    assert_array_equal(ws.bin_counts, [1, 1, 3, 3])
    beam = WindowBeam(ws, None, gm, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    assert_array_equal(beam.bin_counts, [1, 1, 3, 3])
    assert beam.logs.shape[1] == len(ws.bin_centers_morgans) == 8
    expected_hazards = np.zeros(8, dtype=np.float64)
    floor_h = -math.log1p(-MAP_PROBABILITY_FLOOR)
    expected_hazards[1:] = np.maximum(DEFAULT_RESET_RATE * np.diff(ws.bin_centers_morgans), floor_h)
    expected_rho = compose_bin_resets(np.ascontiguousarray(beam.logs[:, :, 0] != 0.0), expected_hazards)
    # Closed-form reset probabilities from identical hazards: 1e-9 rel / 1e-10 abs well above rounding.
    assert_allclose(beam.rho, expected_rho, rtol=1e-9, atol=1e-10)
    X = np.tile(np.arange(3, dtype=np.int64)[:, None], (1, 4))
    proposals, stats = beam.generate(X, B.team(1))
    assert stats["windows"] >= 1
    assert isinstance(proposals, list)


def test_morgan_clamped_windows_across_regimes_and_coldspots():
    """Verify Morgan-clamped fine [4, 12], coarse [2, 6], long [16, 64] windows, strides,
    and long correction max(4, min(16, fine)) across sparse, WGS, dense, and 0 cM coldspot contigs."""
    assert (FINE_WINDOW_MORGANS, FINE_WINDOW_MIN, FINE_WINDOW_MAX) == (0.015, 4, 12)
    assert (COARSE_WINDOW_MORGANS, COARSE_WINDOW_MIN, COARSE_WINDOW_MAX) == (0.08, 2, 6)
    assert (LONG_WINDOW_MORGANS, LONG_WINDOW_MIN, LONG_WINDOW_MAX) == (0.12, 16, 64)
    assert (LONG_CORRECTION_MIN, LONG_CORRECTION_MAX) == (4, 16)

    gm = ChromosomeGeneticMap("regimes", default_rate_cm_per_mb=5.0)

    def make_panels_and_groups(block_cm: float, blocks_per_l1: int = 8, n_l1: int = 4):
        n_blocks = blocks_per_l1 * n_l1
        span_bp = int(round(block_cm * 200_000))  # 1 cM = 200 kb at 5 cM/Mb
        panels = []
        for b in range(n_blocks):
            lo = b * max(1, span_bp)
            pos = np.array([lo, lo + span_bp], dtype=np.int64)
            panels.append(_dummy_panel(b, 2 * b, pos))
        groups = [(i * blocks_per_l1, (i + 1) * blocks_per_l1) for i in range(n_l1)]
        return tuple(panels), groups

    # 1. Sparse (1.0 cM blocks, 8.0 cM L1 spans) -> hits lower clamps fine=4, coarse=2, long=16.
    panels, groups = make_panels_and_groups(1.0, blocks_per_l1=8)
    rw = refinement_windows(panels, groups, gm)
    assert rw == RefinementWindows(
        fine_window=4, fine_stride=2, coarse_window=2, coarse_stride=1,
        long_window=16, long_stride=4, long_correction=4,
    )

    # 2. Standard H2 WGS (0.25 cM blocks, 2.0 cM L1 spans) -> fine=6, coarse=4, long=48, correction=6.
    panels, groups = make_panels_and_groups(0.25, blocks_per_l1=8)
    rw = refinement_windows(panels, groups, gm)
    assert rw == RefinementWindows(
        fine_window=6, fine_stride=3, coarse_window=4, coarse_stride=2,
        long_window=48, long_stride=12, long_correction=6,
    )

    # 3. Very short/dense blocks (0.05 cM blocks, 0.4 cM L1 spans) -> hits upper clamps fine=12, coarse=6, long=64.
    panels, groups = make_panels_and_groups(0.05, blocks_per_l1=8)
    rw = refinement_windows(panels, groups, gm)
    assert rw == RefinementWindows(
        fine_window=12, fine_stride=6, coarse_window=6, coarse_stride=3,
        long_window=64, long_stride=16, long_correction=12,
    )

    # 4. 0 cM coldspot contig -> falls back to upper clamps with zero division-by-zero!
    zero_map = ChromosomeGeneticMap("cold", default_rate_cm_per_mb=0.0)
    flat_map = ChromosomeGeneticMap("flat", positions_bp=[0.0, 1e8], map_cm=[0.0, 0.0])
    for cold in (zero_map, flat_map):
        rw = refinement_windows(panels, groups, cold)
        assert rw == RefinementWindows(
            fine_window=12, fine_stride=6, coarse_window=6, coarse_stride=3,
            long_window=64, long_stride=16, long_correction=12,
        )

    # Verify SweepEngine binds the Morgan-clamped templates consistently on both WindowSolver and WindowBeam.
    syn = B.make_component(44, founders=3, blocks=16, sites=6, samples=8)
    # 5 * 20 kb * 1 cM/Mb = 0.10 cM per block -> 1.5 / 0.10 = 15 clamped to fine=12; 12.0 / 0.10 = 120 clamped to 64.
    ws = B.workspace(syn)
    eng = B.engine(ws, polish=True)
    assert eng.refinement_windows.fine_window == 12
    assert eng.windows.templates == window_templates(16, None, windows=eng.refinement_windows)
    assert eng.beam.templates == eng.windows.templates


def test_morgan_clamped_windows_exact_chromosome_mirror_symmetry():
    """Morgan-clamped window dimensions are exactly invariant under chromosome reversal,
    including piecewise-linear maps and half-integer target/median ratios."""
    chrom_len = 2_000_000
    # Asymmetric piecewise-linear map with coldspot, hotspot, and standard arm.
    gm = ChromosomeGeneticMap(
        "asym",
        positions_bp=[0.0, 400_000.0, 800_000.0, 1_400_000.0, float(chrom_len)],
        map_cm=[0.0, 0.0, 4.0, 5.2, 10.0],
        default_rate_cm_per_mb=5.0,
    )
    gm_rev = _mirror_map(gm, chrom_len)

    # 12 uneven blocks across the chromosome, grouped into 4 uneven L1 spans.
    edges = np.array([0, 200_000, 400_000, 460_000, 520_000, 620_000, 760_000,
                      900_000, 1_100_000, 1_300_000, 1_550_000, 1_780_000, chrom_len], dtype=np.int64)
    panels = tuple(
        _dummy_panel(b, 5 * b, np.round(np.linspace(edges[b], edges[b + 1], 5)).astype(np.int64))
        for b in range(len(edges) - 1)
    )
    groups = [(0, 2), (2, 5), (5, 9), (9, 12)]
    panels_rev = _mirror_panels(panels, chrom_len)
    n_b = len(panels)
    groups_rev = [(n_b - b, n_b - a) for a, b in reversed(groups)]
    assert refinement_windows(panels, groups, gm) == refinement_windows(panels_rev, groups_rev, gm_rev)

    # Exact half-integer ratio test: m_block = 0.20 cM (0.002 M) -> 0.015 / 0.002 = 7.5!
    gm_half = ChromosomeGeneticMap("half", default_rate_cm_per_mb=5.0)
    panels_half = tuple(
        _dummy_panel(b, 2 * b, np.array([b * 40_000, b * 40_000 + 40_000], dtype=np.int64)) for b in range(10)
    )
    panels_half_rev = _mirror_panels(panels_half, 400_000)
    rw_fwd = refinement_windows(panels_half, None, gm_half)
    rw_rev = refinement_windows(panels_half_rev, None, gm_half)
    assert rw_fwd == rw_rev
    assert rw_fwd.fine_window == 8  # half-up snap at 7.5


def test_site_exchange_coarse_grid_invariances_coldspot_and_sparse():
    """Coarse site-exchange grid obeys coldspot <= 25 cap, sparse every-site resolution,
    exact chromosome-mirror symmetry across heterogeneous maps/masks, and leaves edit-code untouched."""
    assert (SITE_EXCHANGE_MAX_COARSE_MORGANS, SITE_EXCHANGE_MAX_COARSE_SITES) == (0.00025, 25)

    # 1. Coldspot cap <= 25 objective sites per gap across even/odd sizes.
    for m in (2, 3, 15, 25, 26, 27, 40, 41, 50, 51, 100, 101, 200):
        kept = np.ones(m, dtype=np.bool_)
        hazards = np.full(m, -math.log1p(-MAP_PROBABILITY_FLOOR), dtype=np.float64)
        hazards[0] = 0.0
        grid = site_exchange_coarse_grid(kept, hazards)
        assert len(grid) >= 1
        assert np.all((1 <= grid) & (grid <= m - 1))
        assert np.all(np.diff(grid) > 0)
        gaps = np.diff(np.r_[0, grid, m])
        assert int(gaps.max()) <= 25
        # Exact mirror symmetry: c in grid <==> (m - c) in grid_rev.
        assert_array_equal(grid, (m - grid)[::-1])

    # 2. Sparse every-site resolution: 0.1 cM per edge (> 0.025 cM cap) selects EVERY interior cut.
    for m in (6, 20, 21):
        kept = np.ones(m, dtype=np.bool_)
        hazards = np.full(m, DEFAULT_RESET_RATE * 0.001, dtype=np.float64)
        hazards[0] = 0.0
        grid = site_exchange_coarse_grid(kept, hazards)
        assert_array_equal(grid, np.arange(1, m, dtype=np.int64))

    # 3. Exact chromosome-mirror symmetry on mixed coldspot + standard + hotspot with non-kept gaps!
    rng = np.random.default_rng(44012)
    sites = 180
    kept = rng.random(sites) > 0.25
    kept[[0, -1]] = True
    # Asymmetric hazards: first 70 sites coldspot, middle 60 standard (~0.003 cM/site), last 50 sparse (~0.08 cM/site).
    edge_m = np.r_[np.zeros(70), np.full(60, 0.00003), np.full(49, 0.0008)]
    hazards = np.r_[0.0, np.maximum(DEFAULT_RESET_RATE * edge_m, -math.log1p(-MAP_PROBABILITY_FLOOR))]
    m = int(np.count_nonzero(kept))
    grid_fwd = site_exchange_coarse_grid(kept, hazards)

    # Reverse chromosome: kept reverses, physical edge hazards reverse into hazards_rev[1:].
    kept_rev = kept[::-1].copy()
    hazards_rev = np.r_[0.0, hazards[1:][::-1]]
    grid_rev = site_exchange_coarse_grid(kept_rev, hazards_rev)
    assert_array_equal(grid_rev, (m - grid_fwd)[::-1])

    # 4. Exact edit-count code length log(2*(L-1)*K*(K-2)) in shared_exchange_support is untouched.
    delta = np.array([5.0, 4.0, -1.0, 0.0], dtype=np.float64)
    backed, residual, desc = shared_exchange_support(delta, [0, 1], founders=6, sites=1234)
    # Closed-form sum and log: 1e-9 rel / 1e-10 abs well above float64 rounding.
    assert backed == pytest.approx(8.0, rel=1e-9, abs=1e-10)
    assert residual == pytest.approx(3.0, rel=1e-9, abs=1e-10)
    assert desc == pytest.approx(math.log(2 * 1233 * 6 * 4), rel=1e-9, abs=1e-10)


def test_site_exchange_bracket_refinement_recovers_off_grid_cut_and_swap_invariance():
    """In a 0 cM coldspot (coarse grid [25, 50, 75] for M=100), an off-grid planted switch at cut 37
    is recovered exactly via [prev_coarse, next_coarse] bracket refinement and is 0/1 REF/ALT swap invariant."""
    sites, cut = 100, 37
    rng = np.random.default_rng(44013)
    truth = rng.integers(0, 2, size=(4, sites), dtype=np.int8)
    truth[0, cut - 1 : cut + 1] = 0
    truth[1, cut - 1 : cut + 1] = 1
    diplotypes = np.tile([(0, 2), (1, 2), (0, 3), (1, 3), (2, 2), (3, 3)], (4, 1))
    labels = np.repeat(diplotypes[:, :, None], 1, axis=2)
    sim = B.make_component(44013, founders=4, blocks=1, sites=sites, samples=24, truth=truth, labels=labels)
    # Plant the switch at cut 37 inside the single block and put the component on a 0 cM coldspot.
    panel = sim.panels[0]
    called = panel.inference.copy()
    called[[0, 1], cut:] = called[[1, 0], cut:]
    panel = replace(panel, inference=called, released=called.copy(), alt_probability=called.astype(np.float64))
    kept = np.ones(sites, dtype=np.bool_)
    cold_map = ChromosomeGeneticMap("cold100", default_rate_cm_per_mb=0.0)
    hazards = map_hazards(panel.positions, cold_map, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)

    coarse = site_exchange_coarse_grid(kept, hazards)
    assert_array_equal(coarse, [25, 50, 75])
    assert cut not in set(coarse.tolist())  # strictly off the coarse grid!

    def run_pass(p_panel, ev):
        from haplotype_reconstruction.stages.assembly import exchange as stage

        offsets = np.array([0, p_panel.sites], dtype=np.int64)

        def build(prepared, latent):
            partial = kept & np.any(prepared[0].inference < 0, axis=0)
            windows = stage._windows(ev, kept, partial, hazards)
            return stage._ExchangeScorer(prepared, latent, offsets, len(ev), windows, lambda k, t: 0.0)

        team = B.team(1)
        with team.scope():
            return site_exchange_pass(
                sim.component.rows, (p_panel,), (None,), ev, kept, hazards, kept, build, team
            )

    rows_fwd, built_fwd, _, entries_fwd, report_fwd = run_pass(panel, sim.evidence)
    accepted_fwd, = report_fwd["accepted"]
    assert accepted_fwd["site"] == cut
    assert accepted_fwd["rows"] == [0, 1]
    assert_array_equal(built_fwd[0].inference[rows_fwd[:, 0]], truth)
    assert len(entries_fwd) == 2

    # Exact 0/1 REF/ALT swap invariance: flip alleles (0 <-> 1) and likelihoods (p0 <-> p2).
    flipped_inf = np.where(panel.inference >= 0, 1 - panel.inference, -1).astype(np.int8)
    flipped_panel = replace(
        panel, inference=flipped_inf, released=flipped_inf.copy(), alt_probability=1.0 - panel.alt_probability
    )
    flipped_ev = sim.evidence[:, :, ::-1].copy()
    haps_fwd = coded_alleles((panel,), sim.component.rows, (None,))
    haps_flip = coded_alleles((flipped_panel,), sim.component.rows, (None,))
    tot_fwd, top_fwd = site_exchange_prices(haps_fwd, sim.evidence, kept, hazards, cuts=coarse)
    tot_flip, top_flip = site_exchange_prices(haps_flip, flipped_ev, kept, hazards, cuts=coarse)
    # 0/1 swap evaluates identical predictive likelihoods; 1e-9 rel / 1e-10 abs well above rounding.
    assert_allclose(tot_flip, tot_fwd, rtol=1e-9, atol=1e-10)
    assert_allclose(top_flip, top_fwd, rtol=1e-9, atol=1e-10)

    rows_flip, built_flip, _, _, report_flip = run_pass(flipped_panel, flipped_ev)
    accepted_flip, = report_flip["accepted"]
    assert accepted_flip["site"] == accepted_fwd["site"] == cut
    assert accepted_flip["rows"] == accepted_fwd["rows"] == [0, 1]
    # Exact-scorer gain under 0/1 swap: 1e-9 rel / 1e-10 abs well above float64 summation rounding.
    assert_allclose(accepted_flip["gain"], accepted_fwd["gain"], rtol=1e-9, atol=1e-10)
    assert_array_equal(built_flip[0].inference[rows_flip[:, 0]], 1 - truth)


def test_surrogate_odd_length_and_midpoint_plateau_mirror_symmetry():
    """Midpoint-slot binning preserves exact mirror symmetry for odd L (3, 5, 7) with even/odd m_b
    and for midpoint coldspot plateaus, bounded by costs._max_block_subbins."""
    from haplotype_reconstruction.science.assembly.refinement.costs import _max_block_subbins

    gm = ChromosomeGeneticMap("odd_mid", default_rate_cm_per_mb=5.0)
    chrom_len = 500_000
    for span_bp, target_m in ((100_000, 2), (150_000, 3), (200_000, 4)):
        upper = _max_block_subbins(target_m)
        for length in (3, 5, 7):
            pos = np.round(np.linspace(10_000, 10_000 + span_bp, length)).astype(np.int64)
            pos_rev = chrom_len - pos[::-1]
            sb, n_bins, centers = surrogate_block_bins(pos, gm, max_bins_per_block=target_m)
            sb_rev, n_bins_rev, centers_rev = surrogate_block_bins(pos_rev, gm, max_bins_per_block=target_m)
            assert n_bins == n_bins_rev <= upper
            assert_array_equal(sb_rev, (n_bins - 1) - sb[::-1])
            # Reversed centre gaps match forward gaps up to float64 rounding.
            assert_allclose(np.diff(centers_rev), np.diff(centers)[::-1], rtol=1e-9, atol=1e-10)
            if target_m % 2 == 0 and length >= target_m + 1:
                # Odd L has a site at the exact midpoint, occupying the self-mirror center slot.
                assert sb[length // 2] == n_bins // 2

    # Midpoint coldspot plateau: piecewise-linear map flat on [80 kb, 120 kb] at 0.5 cM of a 1.0 cM block.
    plat_len = 200_000
    plat_map = ChromosomeGeneticMap(
        "plateau",
        positions_bp=[0.0, 80_000.0, 120_000.0, float(plat_len)],
        map_cm=[0.0, 0.5, 0.5, 1.0],
        default_rate_cm_per_mb=5.0,
    )
    plat_map_rev = _mirror_map(plat_map, plat_len)
    for pos in (
        np.array([0, 20_000, 90_000, 110_000, 180_000, plat_len], dtype=np.int64),
        np.array([0, 20_000, 85_000, 100_000, 115_000, 180_000, plat_len], dtype=np.int64),
    ):
        pos_rev = plat_len - pos[::-1]
        for max_b in (2, 3, 4):
            sb, n_bins, centers = surrogate_block_bins(pos, plat_map, max_bins_per_block=max_b)
            sb_rev, n_bins_rev, centers_rev = surrogate_block_bins(pos_rev, plat_map_rev, max_bins_per_block=max_b)
            assert n_bins == n_bins_rev <= _max_block_subbins(max_b)
            assert_array_equal(sb_rev, (n_bins - 1) - sb[::-1])
            assert_allclose(np.diff(centers_rev), np.diff(centers)[::-1], rtol=1e-9, atol=1e-10)


def test_high_morgan_piecewise_linear_map_mirror_symmetry():
    """Exact mirror symmetry holds on 500-1000 cM piecewise-linear maps where cumulative-Morgan
    ULP drift exceeds 1e-15 M, across surrogate_block_bins, refinement_windows, and site_exchange_coarse_grid."""
    chrom_len = 200_000_000  # 200 Mb
    # 900 cM (9.0 M) asymmetric piecewise-linear map with coldspot, standard arms, and hotspot.
    gm = ChromosomeGeneticMap(
        "long900cm",
        positions_bp=[0.0, 40_000_000.0, 100_000_000.0, 140_000_000.0, float(chrom_len)],
        map_cm=[0.0, 0.0, 300.0, 620.0, 900.0],
        default_rate_cm_per_mb=5.0,
    )
    gm_rev = _mirror_map(gm, chrom_len)

    # 1. surrogate_block_bins near the 800-900 cM end (rate = 280 cM / 60 Mb = 4.6667 cM/Mb)
    # and on the 5 cM/Mb central arm (exact 0.25, 0.50, 0.75, 1.0 cM multiples near 250-300 cM and 800-900 cM).
    for base_bp, rate_cm_mb in ((95_000_000, 5.0), (195_000_000, 280.0 / 60.0)):
        for span_cm in (0.25, 0.50, 0.75, 1.00):
            span_bp = int(round(span_cm * 1_000_000.0 / rate_cm_mb))
            for length in (5, 12):
                pos = np.round(np.linspace(base_bp, base_bp + span_bp, length)).astype(np.int64)
                pos_rev = chrom_len - pos[::-1]
                sb, n_bins, _ = surrogate_block_bins(pos, gm)
                sb_rev, n_bins_rev, _ = surrogate_block_bins(pos_rev, gm_rev)
                assert n_bins == n_bins_rev
                assert_array_equal(sb_rev, (n_bins - 1) - sb[::-1])

    # 2. refinement_windows on a 1000 cM piecewise-linear map with exact 7.5 half-integer ratio near 990-1000 cM.
    long_len = 200_000_000
    gm_1000 = ChromosomeGeneticMap(
        "long1000cm",
        positions_bp=[0.0, 100_000_000.0, float(long_len)],
        map_cm=[0.0, 500.0, 1000.0],
        default_rate_cm_per_mb=5.0,
    )
    gm_1000_rev = _mirror_map(gm_1000, long_len)
    # 10 blocks of 0.20 cM (40 kb at 5 cM/Mb -> ratio 0.015 / 0.002 = 7.5) right near 999 cM!
    base = 199_000_000
    panels = tuple(
        _dummy_panel(b, 4 * b, np.linspace(base + b * 40_000, base + (b + 1) * 40_000, 4, dtype=np.int64))
        for b in range(10)
    )
    groups = [(0, 5), (5, 10)]
    panels_rev = _mirror_panels(panels, long_len)
    groups_rev = [(10 - b, 10 - a) for a, b in reversed(groups)]
    rw_fwd = refinement_windows(panels, groups, gm_1000)
    rw_rev = refinement_windows(panels_rev, groups_rev, gm_1000_rev)
    assert rw_fwd == rw_rev
    assert rw_fwd.fine_window == 8

    # 3. site_exchange_coarse_grid on the 900 cM map spanning coldspot + exact 0.025 cM multiples + hotspot + gaps!
    rng = np.random.default_rng(44019)
    # Place 240 sites spanning [39.9 Mb, 199.9 Mb] with exact 0.0025 cM/site stretch near 895 cM!
    pos_cold = np.linspace(39_000_000, 39_900_000, 60, dtype=np.int64)
    pos_std = 99_000_000 + np.arange(100, dtype=np.int64) * 500  # 500 bp * 5 cM/Mb = 0.0025 cM/edge (10 edges = 0.025 cM)
    pos_hot = 198_000_000 + np.arange(80, dtype=np.int64) * 20_000  # ~0.093 cM/edge (> 0.025 cM)
    pos_all = np.concatenate([pos_cold, pos_std, pos_hot])
    kept = rng.random(len(pos_all)) > 0.2
    kept[[0, -1]] = True
    hazards = map_hazards(pos_all, gm, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)

    pos_all_rev = chrom_len - pos_all[::-1]
    kept_rev = kept[::-1].copy()
    hazards_rev = map_hazards(pos_all_rev, gm_rev, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    m = int(np.count_nonzero(kept))
    grid_fwd = site_exchange_coarse_grid(kept, hazards)
    grid_rev = site_exchange_coarse_grid(kept_rev, hazards_rev)
    assert_array_equal(grid_rev, (m - grid_fwd)[::-1])


def test_site_exchange_reset_rate_forwarding():
    """Non-default reset_rate forwards through site_exchange_prices, _priced_site_candidates, and site_exchange_pass."""
    sites = 60
    kept = np.ones(sites, dtype=np.bool_)
    # Hazard = 0.0002 per edge:
    # - at reset_rate = 2.0 -> 0.0001 M (0.01 cM/edge) -> ~2-3 sites per 0.025 cM step
    # - at reset_rate = 0.4 -> 0.0005 M (0.05 cM/edge > 0.025 cM) -> EVERY cut [1..59]!
    hazards = np.full(sites, 0.0002, dtype=np.float64)
    hazards[0] = 0.0
    grid_default = site_exchange_coarse_grid(kept, hazards, reset_rate=2.0)
    grid_slow = site_exchange_coarse_grid(kept, hazards, reset_rate=0.4)
    assert len(grid_default) < sites - 1
    assert_array_equal(grid_slow, np.arange(1, sites, dtype=np.int64))

    haps = np.zeros((2, sites), dtype=np.int16)
    evidence = np.ones((2, sites, 3), dtype=np.float32)
    tot_def, _ = site_exchange_prices(haps, evidence, kept, hazards, reset_rate=2.0)
    tot_slow, _ = site_exchange_prices(haps, evidence, kept, hazards, reset_rate=0.4)
    assert tot_def.shape == (len(grid_default), 1)
    assert tot_slow.shape == (len(grid_slow), 1)

    # _priced_site_candidates and site_exchange_pass accept and forward reset_rate cleanly.
    offered, sf, sc = exchange._priced_site_candidates(haps, evidence, kept, hazards, kept, kept, reset_rate=0.4)
    assert (offered, sf, sc) == ([], 0, 0)
    panel = _dummy_panel(0, 0, np.arange(sites, dtype=np.int64) * 1000, rows=2)
    rows_out, _, _, entries_out, _ = site_exchange_pass(
        np.array([[0], [1]], dtype=np.int64), (panel,), (None,), evidence, kept, hazards, kept,
        lambda p, l: None, B.team(1), reset_rate=0.4,
    )
    assert_array_equal(rows_out, [[0], [1]])
    assert entries_out == []


def test_h10_kernels_compile_only_declared_overloads():
    """binned_emissions, WindowBeam, and exchange kernels compile zero undeclared overloads
    across both writeable and frozen/read-only inputs."""
    from haplotype_reconstruction.science.assembly.refinement import beam as beam_mod
    from haplotype_reconstruction.science.assembly.refinement import component_workspace as cw_mod

    rng = np.random.default_rng(44020)
    gm = ChromosomeGeneticMap("ovl", default_rate_cm_per_mb=5.0)
    # Build two blocks (one 1-bin, one 4-bin) with a planted switch so WindowBeam enters rank_children/extend.
    truth = rng.integers(0, 2, size=(3, 20), dtype=np.int8)
    panels_list = []
    for b, pos in enumerate((np.linspace(0, 50_000, 10, dtype=np.int64), np.linspace(60_000, 260_000, 10, dtype=np.int64))):
        inf = truth[:, b * 10 : (b + 1) * 10].copy()
        panels_list.append(
            PreparedPanel(
                block=b,
                site_start=b * 10,
                positions=pos,
                kept=np.ones(10, dtype=np.bool_),
                released=inf.copy(),
                inference=inf,
                alt_probability=np.where(inf == 1, 0.99, 0.01),
                support=np.full(inf.shape, 10.0, dtype=np.float64),
            )
        )
    panels = tuple(panels_list)
    pairs = [(0, 2), (1, 2), (0, 0), (1, 1), (2, 2), (0, 2)]
    dosage = np.stack([truth[a] + truth[b] for a, b in pairs]).astype(np.int64)
    ev_writeable = B.centred_evidence(dosage, rng, error=0.01)
    ev_frozen = ev_writeable.copy()
    ev_frozen.flags.writeable = False

    def factory(ev, kept, partial, hazards):
        return Windows(ev, kept, partial, hazards, resident=True, capacity=20)

    ws = ComponentWorkspace(panels, ev_writeable, genetic_map=gm, windows_factory=factory)
    ws_ro = ComponentWorkspace(panels, ev_frozen, genetic_map=gm, windows_factory=factory)
    # Also force read-only site_bins arrays and invoke _binned_emissions directly (MAJOR-2 guard).
    for sb in ws_ro.site_bins:
        sb.flags.writeable = False
    ws_ro._binned_emissions()

    # Exercise WindowBeam kernels on a chimeric panel so box bounds do not skip the beam.
    beam = WindowBeam(ws, None, gm, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    X = np.array([[0, 1], [1, 0], [2, 2]], dtype=np.int64)
    beam.generate(X, B.team(1))
    # Invoke inner WindowBeam helpers directly so warm-cache hits on beam_template still populate their overloads.
    first_u, second_u = beam_mod.unordered_pairs(len(X))
    n_states_u = len(first_u)
    b0_lo, b0_hi = int(beam.bin_offsets[0]), int(beam.bin_offsets[1])
    logs_u = np.ascontiguousarray(beam.logs[:, b0_lo:b0_hi], dtype=np.float64)
    rho_u = np.ascontiguousarray(beam.rho[:, b0_lo:b0_hi], dtype=np.float64)
    cols_u = np.ascontiguousarray(np.repeat(X[:, :1], int(beam.bin_counts[0]), axis=1), dtype=np.int64)
    cands_u = np.ascontiguousarray(
        np.repeat(np.arange(panels[0].rows, dtype=np.int64)[:, None], int(beam.bin_counts[0]), axis=1), dtype=np.int64
    )
    tail_u = np.zeros((ws.samples, n_states_u), dtype=np.float64)
    active_u, bg_u, prefix_u, seg_u, endseg_u = beam_mod.unit_tables(logs_u, cols_u, first_u, second_u, 0, tail_u)
    beam_mod.rank_children(
        tail_u[None, :, :].copy(), logs_u, rho_u, n_states_u, cols_u, cands_u, first_u, second_u, 0, tail_u,
        active_u, bg_u, prefix_u, seg_u, endseg_u,
    )
    beam_mod.extend(tail_u, logs_u, rho_u, n_states_u, cols_u, np.ascontiguousarray(cands_u[0]), first_u, second_u, 0)
    beam_mod.box_unit(logs_u, rho_u, n_states_u, cols_u, cands_u, first_u, second_u, 0, tail_u)

    # Exercise exchange kernels with both writeable and frozen inputs through public entry points.
    kept = ws.kept.copy()
    hazards = ws.hazards.copy()
    haps = coded_alleles(panels, X, (None, None))
    states = exchange.paint(haps, cw_mod.frozen(ev_writeable, np.float32), cw_mod.frozen(kept, np.bool_), cw_mod.frozen(hazards, np.float64))
    exchange.locked_partners(cw_mod.frozen(states, np.int16), 3, 1)
    site_exchange_prices(haps, ev_writeable, kept, hazards)
    site_exchange_prices(haps, ev_frozen, cw_mod.frozen(kept, np.bool_), cw_mod.frozen(hazards, np.float64))
    # Invoke exchange._price_cut directly so warm-cache hits on _price_sample_batch still populate its overload.
    p_idx = exchange.pair_index(len(X))
    pa, pb = exchange.exchange_pairs(len(X))
    trials_u = np.arange(len(pa), dtype=np.int64)
    gains_u = np.zeros(len(pa), dtype=np.float64)
    exchange._price_cut(
        np.zeros(n_states_u, dtype=np.float64), np.zeros(n_states_u, dtype=np.float64),
        p_idx, pa, pb, trials_u, gains_u,
    )

    checked = (
        cw_mod.binned_emissions,
        beam_mod.compose_bin_resets,
        beam_mod.rank_table,
        beam_mod.potts_bin_messages,
        beam_mod.unit_tables,
        beam_mod.rank_children,
        beam_mod.extend,
        beam_mod.box_unit,
        exchange.paint,
        exchange._price_cut,
        exchange._price_sample_batch,
        exchange.locked_partners,
    )
    for dispatcher in checked:
        declared = set(dispatcher.kernel_declaration.overloads)
        compiled = set(dispatcher.overloads)
        assert compiled, f"{dispatcher.kernel_declaration.function} compiled no overloads during test"
        undeclared = compiled - declared
        assert not undeclared, f"{dispatcher.kernel_declaration.function} compiled undeclared overloads: {undeclared}"

