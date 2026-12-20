"""v4.52.0 Discontinuity Smoothing tests for recombination & configure (D10-31, D10-32, D10-35, D10-37, D10-38)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.pedigree import ParentEdges
from haplotype_reconstruction.contracts.phase import PhaseDiagnostics, PhasedSamples
from haplotype_reconstruction.interface.example import create_example
from haplotype_reconstruction.interface.settings.load import load_settings
from haplotype_reconstruction.science.recombination import follow as rfol
from haplotype_reconstruction.science.recombination import junctions as rj
from haplotype_reconstruction.science.recombination import map as rmap
from haplotype_reconstruction.science.recombination.parameters import JunctionParameters, RecombinationParameters
from haplotype_reconstruction.stages.configure import stage_configs

# Tolerance well above float64 rounding / golden-section convergence and far below any meaningful scale.
RTOL = 1e-9
ATOL = 1e-10


def _synthetic_phase(
    n_parents: int = 2,
    n_children: int = 4,
    n_bins: int = 40,
    bin_bp: int = 250_000,
    switch_bins: dict[int, list[int]] | None = None,
    zero_support_slice: tuple[int, int] | None = None,
) -> tuple[PhasedSamples, ParentEdges, ChromosomeGeneticMap]:
    """Build a minimal deterministic PhasedSamples + ParentEdges fixture with known crossovers."""
    names = tuple(f"p{i}" for i in range(n_parents)) + tuple(f"c{i}" for i in range(n_children))
    edges_p = np.array([i % n_parents for i in range(n_children)], dtype=np.int64)
    edges_c = np.array([n_parents + i for i in range(n_children)], dtype=np.int64)
    edges_s = np.zeros(n_children, dtype=np.int64)
    edges = ParentEdges(
        sample_ids=names,
        parents=edges_p,
        children=edges_c,
        slots=edges_s,
        observed_parent_minimum=np.array([0] * n_parents + [1] * n_children, dtype=np.int64),
        observed_parent_maximum=np.full(n_parents + n_children, 2, dtype=np.int64),
    )
    bin_edges = np.arange(n_bins + 1, dtype=np.int64) * bin_bp
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) * 0.5
    positions = bin_centers.astype(np.int64)
    comp_ids = np.zeros(n_bins, dtype=np.int32)
    n_edges = len(edges_p)
    source = np.zeros((n_edges, n_bins), dtype=np.int8)
    support = np.full((n_edges, n_bins), 0.999, dtype=np.float32)
    reset = np.zeros((n_edges, n_bins), dtype=np.bool_)
    reset[:, 0] = True
    if switch_bins:
        for e_idx, sws in switch_bins.items():
            cur = 0
            for b in range(n_bins):
                if b in sws:
                    cur ^= 1
                source[e_idx, b] = cur
    if zero_support_slice is not None:
        support[:, zero_support_slice[0] : zero_support_slice[1]] = 0.0
    phase = PhasedSamples(
        contig="chr1",
        sample_ids=names,
        positions=positions,
        component_ids=comp_ids,
        bin_edges=bin_edges,
        bin_edge_offsets=np.array([0, len(bin_edges)], dtype=np.int64),
        bin_centers=bin_centers,
        calls=np.zeros((len(names), n_bins, 2), dtype=np.int8),
        coverage=np.zeros((0, 2), dtype=np.int64),
        coverage_offsets=np.zeros(len(names) + 1, dtype=np.int64),
        edges_identity=edges.identity,
        frame_undetermined=np.zeros((len(names), n_bins), dtype=np.int8),
        phase_breaks=np.zeros(0, dtype=np.int64),
        phase_break_offsets=np.zeros(len(names) + 1, dtype=np.int64),
        chain_source=source,
        chain_support=support,
        chain_reset=reset,
        diagnostics=PhaseDiagnostics(
            history_steps=(0,),
            settled=(True,),
            objective=(0.0,),
            junction_candidates=(0,),
            withheld_joins=(0,),
            tie_breaks=(0,),
            called_alleles=0,
            phased_heterozygotes=0,
            unphased_heterozygotes=0,
            phase_sets=0,
            mirrored_solves=(True,),
            pairings=(0,),
        ),
    )
    gmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.0)
    return phase, edges, gmap


@pytest.mark.method_unit("rc04")
def test_d10_31_map_bins_anchored_stability_across_terminal_1bp_perturbation():
    """D10-31: 1 bp shift of terminal SNP across an integer multiple of bin_bp never moves interior edges."""
    bin_bp = 1_000_000
    pos_at = np.array([0, 2_500_000, 6_000_000, 10_000_000], dtype=np.int64)
    pos_plus = np.array([0, 2_500_000, 6_000_000, 10_000_001], dtype=np.int64)
    pos_lo_plus = np.array([1, 2_500_000, 6_000_000, 10_000_000], dtype=np.int64)
    comp = np.zeros(len(pos_at), dtype=np.int32)

    b_at = rmap.map_bins(pos_at, comp, bin_bp)
    b_plus = rmap.map_bins(pos_plus, comp, bin_bp)
    b_lo_plus = rmap.map_bins(pos_lo_plus, comp, bin_bp)

    expected_interior = np.arange(1, 10, dtype=np.float64) * bin_bp
    assert_allclose(b_at[1:-1], expected_interior, rtol=RTOL, atol=ATOL)
    # Extending hi by 1 bp adds only the terminal [10e6, 10e6 + 1] bin; interior 1..9 Mb edges stay exact.
    assert_allclose(b_plus[1:10], expected_interior, rtol=RTOL, atol=ATOL)
    assert_allclose(b_plus[-2:], [10_000_000.0, 10_000_001.0], rtol=RTOL, atol=ATOL)
    # Shifting lo by +1 bp preserves every interior edge 1..9 Mb identically.
    assert_allclose(b_lo_plus[1:-1], expected_interior, rtol=RTOL, atol=ATOL)
    assert_allclose(b_lo_plus[0], 1.0, rtol=RTOL, atol=ATOL)

    # Exact reversal symmetry whenever lo + hi is a multiple of bin_bp.
    pos_sym = np.array([250_000, 1_500_000, 2_200_000, 3_750_000], dtype=np.int64)
    comp_sym = np.array([0, 0, 1, 1], dtype=np.int32)
    f_bins = rmap.map_bins(pos_sym, comp_sym, bin_bp)
    r_pos = (pos_sym[0] + pos_sym[-1]) - pos_sym[::-1]
    r_bins = rmap.map_bins(r_pos, 1 - comp_sym[::-1], bin_bp)
    assert_allclose(r_bins, (pos_sym[0] + pos_sym[-1]) - f_bins[::-1], rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("rc04")
def test_d10_32_coldspot_density_floor_continuous_as_lam_approaches_zero():
    """D10-32: multi-bin coldspot allocation transitions smoothly as corner genetic distance lam -> 0+."""
    bins = rmap._ro(np.array([0.0, 1000.0, 2000.0, 3000.0, 4000.0], dtype=np.float64), np.float64)
    positions = rmap._ro(np.array([0.0, 4000.0], dtype=np.float64), np.float64)
    resets = rmap._ro(np.array([True, False], dtype=np.bool_), np.bool_)
    switch = rmap._ro(np.array([0.0, 1.0], dtype=np.float64), np.float64)
    knots = rmap._ro(np.array([0.0, 3000.0, 4000.0], dtype=np.float64), np.float64)

    # Sweep tiny genetic length lam in the last bin [3000, 4000] across the former lam == 0 cliff.
    lams = [0.0, 1e-16, 1e-13, 1e-12, 1e-11, 1e-10, 1e-8, 1e-5]
    bin0_shares = []
    agg0_shares = []
    co = rmap._ro(np.array([[0.0, 4000.0, 0.99, 0.99, 0.0]], dtype=np.float64), np.float64)
    ranks = rmap._ro(np.array([0], dtype=np.int64), np.int64)
    z0 = rmap._ro(np.array([0.0], dtype=np.float64), np.float64)
    for lam in lams:
        knot_g = rmap._ro(np.array([0.0, 0.0, lam], dtype=np.float64), np.float64)
        gen = rmap._ro(np.array([0.0, lam], dtype=np.float64), np.float64)
        counts, exposure = rmap._posterior_intervals(
            positions, resets, switch, bins, 1e-8, True, gen, knots, knot_g
        )
        assert_allclose(exposure, np.full(4, 1000.0), rtol=RTOL, atol=ATOL)
        # Total expected crossover mass is conserved across bins.
        total_exp = float(counts.sum())
        assert total_exp >= 1.0 - 1e-9
        bin0_shares.append(float(counts[0] / total_exp))

        # Same smoothness check in _aggregate_crossovers for called crossover intervals.
        map_bins_m = rmap._ro(np.interp(bins, knots, knot_g), np.float64)
        lam_r = rmap._ro(np.array([lam], dtype=np.float64), np.float64)
        agg = rmap._aggregate_crossovers(bins, co, ranks, map_bins_m, z0, lam_r)
        assert_allclose(float(agg.sum()), 1.0, rtol=RTOL, atol=ATOL)
        agg0_shares.append(float(agg[0]))

    # At lam == 0: exact uniform physical allocation (0.25 per bin).
    assert_allclose(bin0_shares[0], 0.25, rtol=RTOL, atol=ATOL)
    assert_allclose(agg0_shares[0], 0.25, rtol=RTOL, atol=ATOL)
    # At lam = 1e-16 (tiny corner map distance): smoothly within 1e-4 of 0.25 instead of snapping to 0.0!
    assert abs(bin0_shares[1] - 0.25) < 1e-4
    assert abs(agg0_shares[1] - 0.25) < 1e-4
    # Strictly monotone non-increasing as genetic length concentrates in the last bin, approaching 0 at lam=1e-5.
    for a, b in zip(bin0_shares[:-1], bin0_shares[1:], strict=True):
        assert b <= a + 1e-12
    for a, b in zip(agg0_shares[:-1], agg0_shares[1:], strict=True):
        assert b <= a + 1e-12
    assert bin0_shares[-1] < 1e-4
    assert agg0_shares[-1] < 1e-4

    # Verify _follow_and_posterior_all inside map_chromosome matches the same continuity on a coldspot crossover.
    phase, edges, _ = _synthetic_phase(
        n_parents=1, n_children=1, n_bins=6, bin_bp=1000, switch_bins={0: [5]}, zero_support_slice=(1, 5)
    )
    cfg = RecombinationParameters(bin_bp=1000)
    rec_zero = rfol.map_chromosome(
        phase, edges, cfg, ChromosomeGeneticMap("chr1", positions_bp=np.array([0, 6000]), map_cm=np.array([0.0, 0.0]))
    )
    rec_tiny = rfol.map_chromosome(
        phase,
        edges,
        cfg,
        ChromosomeGeneticMap("chr1", positions_bp=np.array([0, 4500, 6000]), map_cm=np.array([0.0, 0.0, 1e-14])),
    )
    assert_allclose(rec_tiny.map.expected_crossovers, rec_zero.map.expected_crossovers, rtol=1e-3, atol=1e-4)


@pytest.mark.method_unit("rc07")
def test_d10_35_continuous_golden_section_profile_mle_and_reversal_symmetry():
    """D10-35: continuous 1D golden-section profile MLE removes 0.001/0.005 grid cliffs & reversal tie jumps."""
    # (a) Off-grid optimum p* = 0.01234 (strictly between 0.012 and 0.013 grid points) via _continuous_mixture_max.
    counts_kn = np.array([[1234, 100_000]], dtype=np.int64)
    grid = rj.SWITCH_GRID
    m_rows = [(1234, 100_000 - 1234)]
    grid_vals = np.array([rj._eval_mixture_scalar(m_rows, 0.0, float(g)) for g in grid], dtype=np.float64)
    p_lo_bound = float(grid[0])
    p_opt_f, ll_opt_f = rj._continuous_mixture_max(counts_kn, p_lo_bound, 0.5, grid, grid_vals, reverse=False)
    p_opt_r, ll_opt_r = rj._continuous_mixture_max(counts_kn, p_lo_bound, 0.5, grid, grid_vals, reverse=True)
    assert_allclose(p_opt_f, 0.01234, rtol=1e-5, atol=1e-6)
    assert_allclose(p_opt_f, p_opt_r, rtol=RTOL, atol=ATOL)
    assert_allclose(ll_opt_f, ll_opt_r, rtol=RTOL, atol=ATOL)
    assert ll_opt_f > float(grid_vals.max())

    # (b) Boundary optima (all concordant -> p = p_min; 50/50 split -> p = 0.5) handled cleanly.
    c_zero = np.array([[0, 50]], dtype=np.int64)
    gv_zero = np.array([rj._eval_mixture_scalar([(0, 50)], 0.0, float(g)) for g in grid], dtype=np.float64)
    p_lo, _ = rj._continuous_mixture_max(c_zero, p_lo_bound, 0.5, grid, gv_zero)
    assert_allclose(p_lo, p_lo_bound, rtol=RTOL, atol=ATOL)
    c_half = np.array([[25, 50]], dtype=np.int64)
    gv_half = np.array([rj._eval_mixture_scalar([(25, 25)], 0.0, float(g)) for g in grid], dtype=np.float64)
    p_hi, _ = rj._continuous_mixture_max(c_half, p_lo_bound, 0.5, grid, gv_half)
    assert_allclose(p_hi, 0.5, rtol=1e-5, atol=1e-6)

    # (c) End-to-end detect_junctions: off-grid switch fraction is continuous (not snapped to 0.001 multiples)
    # and strictly invariant between reverse=False and reverse=True.
    n_p = 3
    n_e_per_p = 7  # 21 total edges; 5 switching -> raw fraction 5/21 ≈ 0.238095... (off 0.001 grid!)
    names = tuple(f"p{i}" for i in range(n_p)) + tuple(f"c{i}" for i in range(n_p * n_e_per_p))
    parents = np.repeat(np.arange(n_p, dtype=np.int64), n_e_per_p)
    children = n_p + np.arange(n_p * n_e_per_p, dtype=np.int64)
    co_rows = []
    co_off = [0]
    rep_rows = []
    sp_rows = []
    sp_off = [0]
    # 2 edges switch in p0, 2 in p1, 1 in p2 at the same locus [1000, 1200] (5/21 = 0.238095).
    switching = {0, 1, 7, 8, 14}
    for e in range(len(parents)):
        sp_rows.append([0.0, 5000.0, 0.0])
        sp_off.append(len(sp_rows))
        if e in switching:
            co_rows.append([1000.0, 1200.0, 0.99, 0.99, 0.0])
            rep_rows.append([990, 1210])
        co_off.append(len(co_rows))
    crossovers = np.asarray(co_rows, dtype=np.float64)
    crossover_offsets = np.asarray(co_off, dtype=np.int64)
    reported = np.asarray(rep_rows, dtype=np.int64)
    callable_spans = np.asarray(sp_rows, dtype=np.float64)
    callable_offsets = np.asarray(sp_off, dtype=np.int64)
    cfg = JunctionParameters(minimum_parents=2)
    gmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.0)
    loci_f = rj.detect_junctions(
        "chr1", names, parents, children, crossovers, crossover_offsets, reported, callable_spans, callable_offsets,
        cfg, gmap, reverse=False,
    )
    loci_r = rj.detect_junctions(
        "chr1", names, parents, children, crossovers, crossover_offsets, reported, callable_spans, callable_offsets,
        cfg, gmap, reverse=True,
    )
    assert len(loci_f) == 1 and len(loci_r) == 1
    assert_allclose(loci_f[0].flip_adjusted_switch_fraction, loci_r[0].flip_adjusted_switch_fraction, rtol=RTOL, atol=ATOL)
    assert_allclose(loci_f[0].mixing_log_lr, loci_r[0].mixing_log_lr, rtol=RTOL, atol=ATOL)
    # Off-grid fraction is NOT snapped to a 0.001 multiple.
    frac = loci_f[0].flip_adjusted_switch_fraction
    assert abs(frac * 1000.0 - round(frac * 1000.0)) > 0.01


@pytest.mark.method_unit("rc03")
def test_d10_37_canonical_recombination_shape_independent_of_budget(monkeypatch):
    """D10-37: Recombination.expected_crossovers / exposure always use canonical (n_edges, 1) independent of RAM cap."""
    phase, edges, gmap = _synthetic_phase(
        n_parents=2, n_children=4, n_bins=30, bin_bp=100_000, switch_bins={0: [12], 2: [20]}
    )
    cfg = RecombinationParameters(bin_bp=500_000)
    rec_big = rfol.map_chromosome(phase, edges, cfg, gmap)
    # Force chunked path by lowering the internal budget below a single edge's bin vector.
    monkeypatch.setattr(rfol, "_POSTERIOR_MATRIX_BUDGET_BYTES", 64)
    rec_chunked = rfol.map_chromosome(phase, edges, cfg, gmap)

    assert rec_big.expected_crossovers.shape == (4, 1)
    assert rec_big.exposure.shape == (4, 1)
    assert rec_chunked.expected_crossovers.shape == (4, 1)
    assert rec_chunked.exposure.shape == (4, 1)
    assert_allclose(rec_chunked.expected_crossovers, rec_big.expected_crossovers, rtol=RTOL, atol=ATOL)
    assert_allclose(rec_chunked.exposure, rec_big.exposure, rtol=RTOL, atol=ATOL)
    assert_allclose(rec_chunked.map.expected_crossovers, rec_big.map.expected_crossovers, rtol=RTOL, atol=ATOL)
    assert_allclose(rec_chunked.map.exposure_meiosis_bp, rec_big.map.exposure_meiosis_bp, rtol=RTOL, atol=ATOL)
    # Known-truth crossover recovery: 2 planted switches (edges 0 and 2), 0 on edges 1 and 3.
    assert_allclose(rec_big.expected_crossovers[:, 0], [1.0, 0.0, 1.0, 0.0], rtol=1e-2, atol=5e-2)
    assert int(len(rec_big.crossovers)) == 2


@pytest.mark.settings_section("painting")
def test_d10_38_foreign_read_share_continuous_below_former_floor(tmp_path):
    """D10-38: small positive painting.foreign_read_share passes through continuously without a 1e-4 floor snap."""
    cfg_path = create_example(tmp_path / "ex", contigs=1, sites=40, length_bp=80_000)
    shares = [0.0, 1e-7, 1e-5, 5e-5, 9.999e-5, 1e-4, 2e-4]
    got = [
        stage_configs(load_settings(cfg_path, overrides=[f"painting.foreign_read_share={s}"], cwd=tmp_path))
        .painting.foreign_read_share
        for s in shares
    ]
    # Exact pass-through of declared TOML floats (stored and read back).
    assert_allclose(got, shares, rtol=RTOL, atol=ATOL)
    assert got[4] > 0.0 and abs(got[5] - got[4]) < 2e-8
