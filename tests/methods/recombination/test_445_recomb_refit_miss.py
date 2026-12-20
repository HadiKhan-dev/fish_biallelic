"""Regression tests for v4.45.0 Wave 4 I16 (recombination, refit.py, and miss.py).

Covers:
- A30-01..15, A39-11, A39-17: ULP paired_locus fix, n=1 unidentifiability, parent_frame_flips threshold
  clamp, mirror-symmetric calls_left_bp/calls_right_bp, empty bin_edges & gap-site masked count,
  readonly Numba overloads, zero-width intervals, atomic bind & selective read_items, fused follow+posterior
  & fast decidable matrix equivalence.
- A24-03, A24-10: refit.py supporter-aware tie-conflict detection (flip & two-row, finite & non-finite)
  restoring reverse & row-permutation symmetry, plus threshold=0 fill-tie 0/1 swap equivariance.
- A24-04, A24-09/A37-05, A39-04, A39-14: miss.py Neumaier summation across 30 large runs, steepest-ascent
  founder-row permutation & 0/1 swap invariance in _count_profiles, error=0.0 homozygote preservation,
  and all--inf row safety.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.payload import from_payload
from haplotype_reconstruction.contracts.pedigree import ParentEdges
from haplotype_reconstruction.contracts.phase import PhaseDiagnostics, PhasedSamples
from haplotype_reconstruction.contracts.roles import freeze_record_arrays
from haplotype_reconstruction.core.kernels import declarations, install_signature_guard
from haplotype_reconstruction.science.recombination.follow import (
    chain_bins,
    follow_chain,
    map_chromosome,
    packed,
)
from haplotype_reconstruction.science.recombination.junctions import (
    DISCORDANCE_GRID,
    REVERSED_SEGMENT,
    SWITCH_GRID,
    _decidable_matrix,
    _pairing_log_lr,
    detect_junctions,
    mixture_terms,
    split_at_breakpoints,
)
from haplotype_reconstruction.science.recombination.map import (
    _ro,
    aggregate_map,
    posterior_intervals,
)
from haplotype_reconstruction.science.recombination.parameters import (
    JunctionParameters,
    RecombinationParameters,
)
from haplotype_reconstruction.science.refit.miss import (
    _count_profiles,
    _het_tables,
    _shares,
    class_weights,
    site_class_likelihoods,
)
from haplotype_reconstruction.science.refit.parameters import (
    MISS_BALANCE_GRID,
    MISS_CONVERSION_GRID,
    MISS_MISFIT_GRID,
    MISS_RATE_GRID,
)
from haplotype_reconstruction.science.refit.refit import refit_alleles
from haplotype_reconstruction.science.shared.parameters import RELEASE_LOG_ODDS
from haplotype_reconstruction.stages.phase import records as phase_records
from haplotype_reconstruction.stages.recombination import records as recomb_records
from haplotype_reconstruction.stages.recombination import tasks as recomb_tasks
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import CheckpointMismatch, publish, read_items

install_signature_guard()

RTOL, ATOL = 1e-9, 1e-10


def _make_phased(
    *,
    contig: str = "chr1",
    names: tuple[str, ...] = ("p0", "p1", "c0", "c1"),
    edges_identity: str = "ped-id",
    positions: np.ndarray,
    component_ids: np.ndarray | None = None,
    bin_edges: tuple[np.ndarray, ...],
    bin_centers: np.ndarray,
    chain_source: np.ndarray,
    chain_support: np.ndarray,
    chain_reset: np.ndarray,
) -> PhasedSamples:
    positions = np.asarray(positions, dtype=np.int64)
    n_sites = len(positions)
    n_samples = len(names)
    if component_ids is None:
        component_ids = np.zeros(n_sites, dtype=np.int32)
    edge_offsets = np.r_[0, np.cumsum([len(e) for e in bin_edges])].astype(np.int64)
    edge_values = np.concatenate(bin_edges).astype(np.int64) if bin_edges else np.zeros(0, dtype=np.int64)
    diag = PhaseDiagnostics(
        history_steps=(1,) if n_sites else (),
        settled=(True,) if n_sites else (),
        objective=((0.0,),) if n_sites else (),
        junction_candidates=(0,) if n_sites else (),
        withheld_joins=0,
        tie_breaks=0,
        called_alleles=0,
        phased_heterozygotes=0,
        unphased_heterozygotes=0,
        phase_sets=0,
        mirrored_solves=(None,) if n_sites else (),
        pairings=(None,) if n_sites else (),
    )
    return PhasedSamples(
        contig=contig,
        sample_ids=names,
        positions=positions,
        component_ids=np.asarray(component_ids, dtype=np.int32),
        bin_edges=edge_values,
        bin_edge_offsets=edge_offsets,
        bin_centers=np.asarray(bin_centers, dtype=np.float64),
        calls=np.zeros((n_samples, n_sites, 2), dtype=np.int8),
        coverage=np.zeros((0, 2), dtype=np.int64),
        coverage_offsets=np.zeros(n_samples + 1, dtype=np.int64),
        edges_identity=edges_identity,
        frame_undetermined=np.zeros((n_samples, n_sites), dtype=np.int8),
        phase_breaks=np.zeros(0, dtype=np.int64),
        phase_break_offsets=np.zeros(n_samples + 1, dtype=np.int64),
        chain_source=np.asarray(chain_source, dtype=np.int8),
        chain_support=np.asarray(chain_support, dtype=np.float32),
        chain_reset=np.asarray(chain_reset, dtype=bool),
        diagnostics=diag,
    )


# ---------------------------------------------------------------------------- Recombination (A30 / A39-11,17)


def test_a30_01_discordance_grid_eliminates_ulp_false_paired_locus():
    """Shared DISCORDANCE_GRID/SWITCH_GRID points match bit-for-bit; zero-LR nested loci never emit paired_locus."""
    assert_array_equal(DISCORDANCE_GRID, SWITCH_GRID[4:250:5])

    # Exact mathematical pairing_log_lr == 0: locus 0 switchers are a strict half-subset of locus 1,
    # so k_discordant == k_here == [2, 1, 0] and L(here) > L(there) => paired == independent.
    ns = [19, 17, 4]
    names = ("p0", "p1", "p2", *[f"c{i}" for i in range(sum(ns))])
    parents = np.repeat([0, 1, 2], ns).astype(np.int64)
    children = np.arange(3, 3 + sum(ns), dtype=np.int64)
    co_rows, rep_rows, co_off = [], [], [0]
    for e in range(len(parents)):
        p = int(parents[e])
        local = e - sum(ns[:p])
        if (p == 0 and local < 2) or (p == 1 and local < 1):
            co_rows.append([1200.0, 1800.0, 0.99, 0.99, 0.0])
            rep_rows.append([1000, 2000])
        if (p == 0 and local < 4) or (p == 1 and local < 2):
            co_rows.append([5200.0, 5800.0, 0.99, 0.99, 0.0])
            rep_rows.append([5000, 6000])
        co_off.append(len(co_rows))
    crossovers = np.asarray(co_rows, dtype=np.float64)
    reported = np.asarray(rep_rows, dtype=np.int64)
    co_offsets = np.asarray(co_off, dtype=np.int64)
    spans = np.tile([0.0, 10000.0, 0.0], (len(parents), 1))
    sp_off = np.arange(len(parents) + 1, dtype=np.int64)

    for rev in (False, True):
        loci = detect_junctions(
            "chr1",
            names,
            parents,
            children,
            crossovers,
            co_offsets,
            reported,
            spans,
            sp_off,
            JunctionParameters(minimum_parents=2),
            ChromosomeGeneticMap("chr1"),
            reverse=rev,
        )
        assert len(loci) == 2
        for loc in loci:
            assert loc.paired_locus == ""
            assert loc.pairing_log_lr == 0.0
            assert loc.paired_odd_meioses == 0


def test_a30_02_single_child_parents_n1_unidentifiable_no_ulp_noise():
    """n = 1 parents contribute exact -log(2) across SWITCH_GRID and yield NaN flip_adjusted & 0.0 mixing_log_lr."""
    mt_n1 = mixture_terms(np.array([[0, 1], [1, 1]], dtype=np.int64), SWITCH_GRID)
    assert_array_equal(mt_n1, np.full((len(SWITCH_GRID), 2), -math.log(2.0)))

    # A39-17: boundary grid points p=0.0 and p=1.0 never emit NaN.
    mt_bnd = mixture_terms(np.array([[0, 5], [5, 5], [2, 5], [1, 1]], dtype=np.int64), np.array([0.0, 0.5, 1.0]))
    assert not np.any(np.isnan(mt_bnd))
    assert_allclose(mt_bnd[0, [0, 1, 3]], -math.log(2.0), rtol=RTOL, atol=ATOL)
    assert math.isinf(mt_bnd[0, 2]) and mt_bnd[0, 2] < 0.0

    # P = 10 single-child parents: flip_adjusted_switch_fraction must be NaN and mixing_log_lr == 0.0
    # identically under reverse=False and reverse=True.
    n_parents = 10
    names = tuple(f"p{i}" for i in range(n_parents)) + tuple(f"c{i}" for i in range(n_parents))
    parents = np.arange(n_parents, dtype=np.int64)
    children = np.arange(n_parents, 2 * n_parents, dtype=np.int64)
    co = np.tile([1200.0, 1800.0, 0.99, 0.99, 0.0], (n_parents, 1))
    rep = np.tile([1000, 2000], (n_parents, 1)).astype(np.int64)
    off = np.arange(n_parents + 1, dtype=np.int64)
    spans = np.tile([0.0, 5000.0, 0.0], (n_parents, 1))
    for rev in (False, True):
        (loc,) = detect_junctions(
            "chr1",
            names,
            parents,
            children,
            co,
            off,
            rep,
            spans,
            off,
            JunctionParameters(minimum_parents=3),
            ChromosomeGeneticMap("chr1"),
            reverse=rev,
        )
        assert loc.decidable_meioses == n_parents
        assert loc.odd_meioses == n_parents
        assert_allclose(loc.switch_fraction, 1.0, rtol=RTOL, atol=ATOL)
        assert math.isnan(loc.flip_adjusted_switch_fraction)
        assert loc.mixing_log_lr == 0.0
        assert loc.flagged is False
        assert loc.interpretation == "recombination_or_unresolved"


def test_a30_03_pure_parent_frame_flips_when_hotspot_ceiling_below_grid_floor():
    """All-or-none frame flips classify as parent_frame_flips even when hotspot_ceiling < SWITCH_GRID[0]."""
    names = ("p0", "p1", "p2", *[f"c{i}" for i in range(30)])
    parents = np.repeat([0, 1, 2], 10).astype(np.int64)
    children = np.arange(3, 33, dtype=np.int64)
    co = np.tile([1200.0, 1800.0, 0.99, 0.99, 0.0], (30, 1))
    rep = np.tile([1000, 2000], (30, 1)).astype(np.int64)
    off = np.arange(31, dtype=np.int64)
    spans = np.tile([0.0, 10000.0, 0.0], (30, 1))
    (loc,) = detect_junctions(
        "chr1",
        names,
        parents,
        children,
        co,
        off,
        rep,
        spans,
        off,
        JunctionParameters(minimum_parents=3, hotspot_switch_probability=0.0),
        ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.0),
    )
    assert loc.hotspot_ceiling < float(SWITCH_GRID[0])
    assert loc.all_or_none_parents == 3
    assert loc.mixing_log_lr == 0.0
    assert loc.flagged is False
    assert loc.interpretation == "parent_frame_flips"


def test_a30_04_05_09_calls_bp_mirror_symmetry_and_split_at_breakpoints_guards():
    """Outward rounding preserves calls_left_bp/calls_right_bp mirror symmetry; split handles empty edges and gaps."""
    co_f = np.array([[100.5, 200.5, 0.99, 0.99, 0.0], [100.5, 200.5, 0.99, 0.99, 0.0]])
    rep_f = np.array([[100, 201], [100, 201]], dtype=np.int64)
    sp = np.array([[0.0, 1000.0, 0.0], [0.0, 1000.0, 0.0]])
    cfg = JunctionParameters(minimum_parents=2)
    gmap = ChromosomeGeneticMap("chr1")
    (loc_f,) = detect_junctions(
        "chr1",
        ("p0", "p1", "c0", "c1"),
        np.array([0, 1]),
        np.array([2, 3]),
        co_f,
        np.array([0, 1, 2]),
        rep_f,
        sp,
        np.array([0, 1, 2]),
        cfg,
        gmap,
    )
    mirror_c = 1001
    co_m = np.array([[mirror_c - 200.5, mirror_c - 100.5, 0.99, 0.99, 0.0]] * 2)
    rep_m = np.array([[mirror_c - 201, mirror_c - 100]] * 2, dtype=np.int64)
    (loc_m,) = detect_junctions(
        "chr1",
        ("p0", "p1", "c0", "c1"),
        np.array([0, 1]),
        np.array([2, 3]),
        co_m,
        np.array([0, 1, 2]),
        rep_m,
        sp,
        np.array([0, 1, 2]),
        cfg,
        gmap,
    )
    assert (loc_f.calls_left_bp, loc_f.calls_right_bp) == (100, 201)
    assert (mirror_c - loc_m.calls_right_bp, mirror_c - loc_m.calls_left_bp) == (100, 201)

    # Empty component bin_edges (A30-05)
    seg, orig, masked = split_at_breakpoints(
        np.array([50, 150], dtype=np.int64),
        np.array([0, 0], dtype=np.int32),
        (np.array([[100, 120]], dtype=np.int64), np.zeros((0, 2), dtype=np.int64), ("bp",)),
        (np.array([50, 100, 151], dtype=np.int64), np.zeros(0, dtype=np.int64)),
    )
    assert_array_equal(seg, [0, -1])
    assert_array_equal(orig, [0])
    assert masked == 1

    # Gap site (components == -1) inside breakpoint does not inflate masked_sites (A30-09)
    seg_g, orig_g, masked_g = split_at_breakpoints(
        np.array([10, 20, 50, 80, 90], dtype=np.int64),
        np.array([0, 0, -1, 1, 1], dtype=np.int32),
        (np.array([[45, 55]], dtype=np.int64), np.zeros((0, 2), dtype=np.int64), ("gap",)),
        (np.array([10, 21], dtype=np.int64), np.array([80, 91], dtype=np.int64)),
    )
    assert_array_equal(seg_g, [0, 0, -1, 1, 1])
    assert_array_equal(orig_g, [0, 1])
    assert masked_g == 0


def test_a30_06_07_readonly_overloads_and_zero_width_intervals():
    """Readonly frozen arrays hit declared overloads; zero-width intervals deposit mass without NaN/ZeroDivision."""
    ro_bins = np.array([100.0, 200.0, 300.0], dtype=np.float64)
    ro_pos = np.array([100.0, 200.0, 200.0], dtype=np.float64)
    ro_rst = np.array([True, False, False], dtype=bool)
    ro_sw = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for arr in (ro_bins, ro_pos, ro_rst, ro_sw):
        arr.flags.writeable = False

    counts, exposure = posterior_intervals(ro_pos, ro_rst, ro_sw, ro_bins, 1e-8)
    assert np.all(np.isfinite(counts)) and np.all(np.isfinite(exposure))
    # Interior boundary x=200 splits point mass 0.5 / 0.5 symmetrically across bins 0 and 1.
    assert_allclose(counts, [0.5, 0.5], rtol=1e-6, atol=1e-6)
    assert_allclose(exposure, [100.0, 0.0], rtol=RTOL, atol=ATOL)

    # Zero-width crossover in aggregate_map with frozen genetic map knots
    gmap = ChromosomeGeneticMap("chr1", np.array([100.0, 200.0, 300.0]), np.array([0.0, 1.0, 2.0]))
    ro_morg = gmap.cumulative_morgans(gmap.positions_bp)
    ro_morg.flags.writeable = False
    rm = aggregate_map(
        ro_bins,
        np.array([[150.0, 150.0, 0.95, 0.95, 0.0], [200.0, 200.0, 0.95, 0.95, 0.0]]),
        np.array([[100.0, 300.0, 0.0]]),
        np.array([[0.5, 0.5]]),
        np.array([[100.0, 100.0]]),
        gmap.positions_bp,
        ro_morg,
    )
    assert np.all(np.isfinite(rm.crossover_count))
    assert np.all(np.isfinite(rm.called_rate_cM_per_Mb))
    assert_allclose(rm.crossover_count, [1.5, 0.5], rtol=RTOL, atol=ATOL)


def test_a30_08_10_11_12_fused_equivalence_atomic_bind_and_selective_io(tmp_path):
    """Fused follow+posterior+decidable matches reference; atomic bind and selective phase read preserve science."""
    rng = np.random.default_rng(123)
    names = ("p0", "p1", "p2", *[f"c{i}" for i in range(9)])
    parents = np.repeat([0, 1, 2], 3).astype(np.int64)
    children = np.arange(3, 12, dtype=np.int64)
    slots = np.zeros(9, dtype=np.int64)
    edges = ParentEdges(names, parents, children, slots, np.zeros(12, dtype=np.int64), np.full(12, 2, dtype=np.int64))

    positions = np.arange(50, 2050, 50, dtype=np.int64)  # 40 sites
    comp_ids = np.r_[np.zeros(20, dtype=np.int32), np.ones(20, dtype=np.int32)]
    e0 = np.arange(50, 1051, 100, dtype=np.int64)  # 10 bins
    e1 = np.arange(1050, 2051, 100, dtype=np.int64)  # 10 bins
    centers = np.concatenate([e0[:-1] + 25.0, e1[:-1] + 25.0])
    source = rng.integers(0, 2, size=(9, 20), dtype=np.int8)
    source[rng.random((9, 20)) < 0.15] = -1
    support = np.where(source >= 0, rng.uniform(0.85, 0.99, size=(9, 20)), 0.0).astype(np.float32)
    reset = np.zeros((9, 20), dtype=bool)
    reset[:, 0] = True
    reset[:, 10] = True
    reset[2, 5] = True

    phase = _make_phased(
        names=names,
        edges_identity=edges.identity,
        positions=positions,
        component_ids=comp_ids,
        bin_edges=(e0, e1),
        bin_centers=centers,
        chain_source=source,
        chain_support=support,
        chain_reset=reset,
    )
    freeze_record_arrays(phase)
    gmap = ChromosomeGeneticMap("chr1", np.array([0.0, 700.0, 1300.0, 2100.0]), np.array([0.0, 1.0, 1.0, 3.0]))
    params = RecombinationParameters(
        bin_bp=400,
        order_breakpoints=(("chr1", 400, 460, "gap"), ("chr1", 1200, 1900, f"{REVERSED_SEGMENT}_1")),
    )
    prod = map_chromosome(phase, edges, params, gmap)

    # Compare fused follow+posterior against reference follow_chain + posterior_intervals + packed
    bps = (
        np.array([[400, 460]], dtype=np.int64),
        np.array([[1200, 1900]], dtype=np.int64),
        ("gap", f"{REVERSED_SEGMENT}_1"),
    )
    seg, orig, _ = split_at_breakpoints(positions, comp_ids, bps, (e0, e1))
    left, right, ctr, bin_seg, seg_rst = chain_bins(phase, seg)
    bins = prod.map.edges_bp
    knots = np.unique(np.r_[positions[0], gmap.positions_bp, positions[-1]])
    knot_g = gmap.cumulative_morgans(knots)
    ctr_g = np.interp(ctr, knots, knot_g)
    ev_ref, rep_ref, sp_ref = [], [], []
    mc_ref = np.zeros((9, 3), dtype=np.int64)
    exp_ref = np.zeros((9, len(bins) - 1))
    exu_ref = np.zeros_like(exp_ref)
    for e in range(9):
        co, rp, sp, cnt, (mk, mr, pa) = follow_chain(
            source[e], support[e], reset[e] | seg_rst, left, right, ctr, bin_seg
        )
        soft = posterior_intervals(ctr[mk], mr, pa, bins, gmap.fallback_rate_per_bp, ctr_g[mk], knots, knot_g)
        ev_ref.append(co)
        rep_ref.append(rp)
        sp_ref.append(sp)
        mc_ref[e] = cnt
        exp_ref[e], exu_ref[e] = soft[0], soft[1]
    co_off_r, co_rows_r = packed(ev_ref, 5)
    sp_off_r, sp_rows_r = packed(sp_ref, 3)
    if len(co_rows_r):
        co_rows_r[:, 4] = orig[co_rows_r[:, 4].astype(np.int64)]
    if len(sp_rows_r):
        sp_rows_r[:, 2] = orig[sp_rows_r[:, 2].astype(np.int64)]
    assert_array_equal(prod.crossover_offsets, co_off_r)
    assert_allclose(prod.crossovers, co_rows_r, rtol=RTOL, atol=ATOL)
    assert_array_equal(prod.callable_offsets, sp_off_r)
    assert_allclose(prod.callable_spans, sp_rows_r, rtol=RTOL, atol=ATOL)
    assert_array_equal(prod.marker_counts, mc_ref)
    # D10-37: Recombination.expected_crossovers / exposure always use canonical (n_edges, 1) totals independent of RAM budget.
    assert prod.expected_crossovers.shape == (9, 1)
    assert prod.exposure.shape == (9, 1)
    assert_allclose(prod.expected_crossovers, exp_ref.sum(axis=1, keepdims=True), rtol=RTOL, atol=ATOL)
    assert_allclose(prod.exposure, exu_ref.sum(axis=1, keepdims=True), rtol=RTOL, atol=ATOL)

    # _decidable_matrix fallback on overlapping/unsorted synthetic spans
    f_arr = np.array([20.0, 60.0], dtype=np.float64)
    l_arr = np.array([80.0, 90.0], dtype=np.float64)
    ov_spans = np.array([[0.0, 50.0, 0.0], [0.0, 100.0, 0.0]], dtype=np.float64)
    dec_ov = _decidable_matrix(
        _ro(f_arr, np.float64), _ro(l_arr, np.float64), _ro(ov_spans, np.float64), _ro(np.array([0, 2]), np.int64)
    )
    assert_array_equal(dec_ov, [[True], [True]])

    # Atomic bind + conflict guard + selective phase read_items equivalence
    ckpt = CheckpointFile(tmp_path / "chr1.ckpt", kind="contig", name="chr1")
    publish(ckpt, "phase", "phase-id-1", phase_records.PhasedSamplesAdapter().encode(phase))
    sel = read_items(ckpt, "phase", "phase-id-1", recomb_tasks._PHASE_RECOMBINATION_ITEMS)
    assert sel is not None
    assert "calls" not in sel.payload and "frame_undetermined" not in sel.payload
    pl = sel.payload
    phase_sel = PhasedSamples(
        contig=str(pl["contig"]),
        sample_ids=tuple(pl["sample_ids"]),
        positions=pl["positions"],
        component_ids=pl["component_ids"],
        bin_edges=pl["bin_edges"],
        bin_edge_offsets=pl["bin_edge_offsets"],
        bin_centers=pl["bin_centers"],
        calls=np.zeros((0, 0, 2), dtype=np.int8),
        coverage=np.zeros((0, 2), dtype=np.int64),
        coverage_offsets=np.zeros(0, dtype=np.int64),
        edges_identity=str(pl["edges_identity"]),
        frame_undetermined=np.zeros((0, 0), dtype=np.int8),
        phase_breaks=np.zeros(0, dtype=np.int64),
        phase_break_offsets=np.zeros(0, dtype=np.int64),
        chain_source=pl["chain_source"],
        chain_support=pl["chain_support"],
        chain_reset=pl["chain_reset"],
        diagnostics=from_payload(PhaseDiagnostics, pl["diagnostics"]),
    )
    prod_sel = map_chromosome(phase_sel, edges, params, gmap)
    assert prod_sel.summary == prod.summary
    assert_array_equal(prod_sel.crossovers, prod.crossovers)

    deriv1 = recomb_records.derivation("chr1", names, "phase-id-1", edges, params, gmap)
    deriv2 = recomb_records.derivation("chr1", names, "phase-id-1", edges, replace(params, bin_bp=800), gmap)
    recomb_records.bind(ckpt, deriv1)
    assert ckpt.has(recomb_records.BINDING_KEY) and ckpt.has(recomb_records.CONFIGURATION_KEY)
    with pytest.raises(CheckpointMismatch):
        recomb_records.bind(ckpt, deriv2)
    cfg_id = recomb_records.configuration_identity("chr1", names, deriv1.inputs)
    assert recomb_records.bound_parameters(ckpt, cfg_id) == params

    # Verify _pairing_log_lr positive_only=True preserves every positive score bit-for-bit
    loc_dicts = [
        dict(odd=np.array([1, 1, 0, 1, 0, 0, 1, 0, 0], dtype=np.int64), decidable=np.ones(9, dtype=bool)),
        dict(odd=np.array([1, 1, 0, 1, 0, 0, 1, 0, 0], dtype=np.int64), decidable=np.ones(9, dtype=bool)),
        dict(odd=np.array([0, 0, 1, 0, 1, 1, 0, 1, 0], dtype=np.int64), decidable=np.ones(9, dtype=bool)),
    ]
    s_full = _pairing_log_lr(loc_dicts, parents, positive_only=False)
    s_pos = _pairing_log_lr(loc_dicts, parents, positive_only=True)
    pos_mask = s_full > 0.0
    assert np.any(pos_mask)
    assert_array_equal(s_pos[pos_mask], s_full[pos_mask])
    assert np.all(s_pos[~pos_mask] <= 0.0)


# ---------------------------------------------------------------------------- refit.py (A24-03, A24-10)


@pytest.mark.parametrize("finite", [True, False])
def test_a24_03_refit_flip_and_two_row_supporter_conflict_symmetry(finite):
    """Supporter-drop tie conflicts withhold both rows symmetrically across reverse=False/True and row permutations."""
    e10, e5 = math.exp(-10.0), math.exp(-5.0)
    calls = np.array([[0], [0]], dtype=np.int8)
    first = np.array([[0], [1], [0]], dtype=np.int16)
    second = np.array([[0], [1], [1]], dtype=np.int16)
    low = e10 if finite else 0.0
    gl = np.array([[[low, low, 1.0]], [[low, low, 1.0]], [[e5, 1.0, e5]]], dtype=np.float64)
    gl /= gl.sum(axis=2, keepdims=True)
    obs = np.ones((3, 1), dtype=np.bool_)
    ev = np.array([0], dtype=np.int64)
    thr = np.array([np.inf, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    coh = np.array([0.5], dtype=np.float64)

    r_fwd = refit_alleles(
        calls,
        first,
        second,
        gl,
        obs,
        ev,
        thresholds=thr,
        cohort_alt=coh,
        coordinate_sweeps=3,
        min_supporters=2,
        release_log_odds=RELEASE_LOG_ODDS,
        reverse=False,
        signed=True,
    )[0]
    r_rev = refit_alleles(
        calls,
        first,
        second,
        gl,
        obs,
        ev,
        thresholds=thr,
        cohort_alt=coh,
        coordinate_sweeps=3,
        min_supporters=2,
        release_log_odds=RELEASE_LOG_ODDS,
        reverse=True,
        signed=True,
    )[0]
    r_perm = refit_alleles(
        calls,
        1 - first,
        1 - second,
        gl,
        obs,
        ev,
        thresholds=thr,
        cohort_alt=coh,
        coordinate_sweeps=3,
        min_supporters=2,
        release_log_odds=RELEASE_LOG_ODDS,
        reverse=False,
        signed=True,
    )[0]
    assert_array_equal(r_fwd[:, 0], [-1, -1])
    assert_array_equal(r_rev[:, 0], [-1, -1])
    assert_array_equal(r_perm[::-1, 0], [-1, -1])

    # Two-row phase: tied pair flips (0, 1) and (2, 3) sharing het supporters on (0, 2) and (1, 3)
    e40 = math.exp(-40.0) if finite else 0.0
    calls2 = np.zeros((4, 1), dtype=np.int8)
    f2 = np.array([[0], [2], [0], [1]], dtype=np.int16)
    s2 = np.array([[1], [3], [2], [3]], dtype=np.int16)
    gl2 = np.array([[[e40, e40, 1.0]], [[e40, e40, 1.0]], [[e5, 1.0, e5]], [[e5, 1.0, e5]]], dtype=np.float64)
    gl2 /= gl2.sum(axis=2, keepdims=True)
    obs2 = np.ones((4, 1), dtype=np.bool_)
    thr2 = np.array([np.inf, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0], dtype=np.float64)
    r2_fwd = refit_alleles(
        calls2,
        f2,
        s2,
        gl2,
        obs2,
        ev,
        thresholds=thr2,
        cohort_alt=coh,
        coordinate_sweeps=3,
        min_supporters=2,
        release_log_odds=RELEASE_LOG_ODDS,
        reverse=False,
        signed=True,
    )[0]
    r2_rev = refit_alleles(
        calls2,
        f2,
        s2,
        gl2,
        obs2,
        ev,
        thresholds=thr2,
        cohort_alt=coh,
        coordinate_sweeps=3,
        min_supporters=2,
        release_log_odds=RELEASE_LOG_ODDS,
        reverse=True,
        signed=True,
    )[0]
    perm = np.array([2, 3, 0, 1], dtype=np.int16)
    r2_perm = refit_alleles(
        calls2,
        perm[f2],
        perm[s2],
        gl2,
        obs2,
        ev,
        thresholds=thr2,
        cohort_alt=coh,
        coordinate_sweeps=3,
        min_supporters=2,
        release_log_odds=RELEASE_LOG_ODDS,
        reverse=False,
        signed=True,
    )[0]
    assert_array_equal(r2_fwd[:, 0], [-1, -1, -1, -1])
    assert_array_equal(r2_rev[:, 0], [-1, -1, -1, -1])
    assert_array_equal(r2_perm[perm, 0], [-1, -1, -1, -1])


def test_a24_10_refit_fill_exact_tie_at_zero_threshold_swap_equivariant():
    """At threshold == 0.0, an exact 50/50 posterior tie stays uncalled (-1) under original and swapped alleles."""
    calls = np.array([[-1]], dtype=np.int8)
    tracks = np.zeros((4, 1), dtype=np.int16)
    gl = np.array(
        [[[0.01, 0.01, 0.98]], [[0.01, 0.01, 0.98]], [[0.98, 0.01, 0.01]], [[0.98, 0.01, 0.01]]],
        dtype=np.float64,
    )
    obs = np.ones((4, 1), dtype=np.bool_)
    ev = np.array([0], dtype=np.int64)
    thr0 = np.array([np.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    coh = np.array([0.5], dtype=np.float64)

    r_orig = refit_alleles(
        calls,
        tracks,
        tracks,
        gl,
        obs,
        ev,
        thresholds=thr0,
        cohort_alt=coh,
        coordinate_sweeps=3,
        min_supporters=2,
        release_log_odds=float("-inf"),
    )[0]
    r_swap = refit_alleles(
        calls,
        tracks,
        tracks,
        gl[:, :, ::-1].copy(),
        obs,
        ev,
        thresholds=thr0,
        cohort_alt=coh,
        coordinate_sweeps=3,
        min_supporters=2,
        release_log_odds=float("-inf"),
    )[0]
    assert r_orig[0, 0] == -1 and r_swap[0, 0] == -1


# ----------------------------------------------------------------------- miss.py (A24-04, A24-09/A37-05, A39-04,14)


@pytest.mark.parametrize("n_sites", [4096, 7953])
def test_a24_04_miss_shares_neumaier_stability_across_30_large_runs(n_sites):
    """Neumaier compensated log-summation achieves 0/30 InvariantError crashes across S=4096 and S=7953."""
    for seed in range(30):
        rng = np.random.default_rng(1000 + seed)
        owners = rng.integers(0, 6, size=n_sites)
        table = np.full((n_sites, 6), -1000.0, dtype=np.float64)
        table[np.arange(n_sites), owners] = 0.0
        shares, log_l, steps, kkt, capped = _shares(table)
        assert not capped
        assert math.isfinite(log_l)
        assert kkt <= 1e-9
        assert_allclose(shares.sum(), 1.0, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("inverse", [0.0, 0.05])
def test_a24_09_a37_05_count_profiles_founder_row_permutation_and_swap_invariance(inverse):
    """Steepest-ascent _count_profiles eliminates row-permutation drift and preserves 0/1 swap equivariance."""
    lg, cg, mg, bg = (
        np.asarray(g, dtype=np.float64)
        for g in (MISS_RATE_GRID, MISS_CONVERSION_GRID, MISS_MISFIT_GRID, MISS_BALANCE_GRID)
    )

    def build_tables(het_vec, max_depth):
        if inverse == 0.0:
            return np.zeros((1, 1, 3, 1), dtype=np.float64)
        means = np.vstack(
            [het_vec[None, :]]
            + [(het_vec + (1.0 - het_vec) * c)[None, :] for c in cg]
            + [(het_vec * (1.0 - c))[None, :] for c in cg]
            + [np.full((1, len(het_vec)), b) for b in bg]
            + [np.full((1, len(het_vec)), 1.0 - b) for b in bg]
        )
        tab = np.empty((means.shape[0], means.shape[1], 3, max_depth + 1), dtype=np.float64)
        _het_tables(np.ascontiguousarray(means), inverse, tab)
        return tab

    def run_profiles(counts, laws, scored, weight, f_arr, s_arr, start_arr, err_vec, het_vec):
        n_sites = counts.shape[1]
        tab = build_tables(het_vec, int(counts.sum(axis=2).max(initial=0)))
        outs = [
            np.empty(n_sites),
            np.empty((n_sites, len(lg))),
            np.empty((n_sites, len(lg))),
            np.empty((n_sites, len(cg))),
            np.empty((n_sites, len(cg))),
            np.empty((n_sites, len(mg))),
            np.empty((n_sites, len(bg))),
            np.empty((n_sites, len(bg))),
        ]
        _count_profiles(
            counts,
            laws,
            scored,
            weight,
            f_arr,
            s_arr,
            start_arr,
            start_arr,
            np.zeros(n_sites, dtype=np.bool_),
            err_vec,
            het_vec,
            tab,
            inverse,
            0.001,
            0.0,
            0.0,
            lg,
            cg,
            mg,
            bg,
            32,
            *outs,
        )
        return outs

    # 1. A37-05 frustrated triangle: (0,1) het x2, (1,2) het x2, (0,2) hom-REF x1 starting at (0,0,0)
    counts_tri = np.array([[[10, 10]], [[10, 10]], [[10, 10]], [[10, 10]], [[16, 0]]], dtype=np.int32)
    laws_tri = np.full((5, 1, 2), 0.3, dtype=np.float64)
    scored_tri = np.ones((5, 1), dtype=np.bool_)
    weight_tri = np.ones((5, 1), dtype=np.float64)
    f_tri = np.array([[0], [0], [1], [1], [0]], dtype=np.int64)
    s_tri = np.array([[1], [1], [2], [2], [2]], dtype=np.int64)
    st_tri = np.zeros((3, 1), dtype=np.int8)
    err_tri = np.full(5, 0.005, dtype=np.float64)
    het_tri = np.full(5, 0.5, dtype=np.float64)

    base_tri = run_profiles(counts_tri, laws_tri, scored_tri, weight_tri, f_tri, s_tri, st_tri, err_tri, het_tri)
    # Global optimum (0, 1, 0) fits all 5 samples cleanly: misfit must not beat ordinary.
    assert float(base_tri[5].max()) <= float(base_tri[0][0]) + 1e-9
    for perm in ([1, 0, 2], [2, 1, 0], [2, 0, 1]):
        inv = np.argsort(perm).astype(np.int64)
        fp = np.ascontiguousarray(np.minimum(inv[f_tri], inv[s_tri]), dtype=np.int64)
        sp = np.ascontiguousarray(np.maximum(inv[f_tri], inv[s_tri]), dtype=np.int64)
        got = run_profiles(counts_tri, laws_tri, scored_tri, weight_tri, fp, sp, st_tri, err_tri, het_tri)
        for a, b in zip(base_tri, got, strict=True):
            assert_allclose(b, a, rtol=RTOL, atol=ATOL)

    # 0/1 REF/ALT swap equivariance on the frustrated triangle
    swapped_tri = run_profiles(
        np.ascontiguousarray(counts_tri[..., ::-1]),
        np.ascontiguousarray(laws_tri[..., ::-1]),
        scored_tri,
        weight_tri,
        f_tri,
        s_tri,
        np.ascontiguousarray(1 - st_tri, dtype=np.int8),
        err_tri,
        1.0 - het_tri,
    )
    for idx_a, idx_b in enumerate((0, 2, 1, 4, 3, 5, 7, 6)):
        assert_allclose(swapped_tri[idx_b], base_tri[idx_a], rtol=RTOL, atol=ATOL)

    # 2. A24-09 K=6, N=12 frustrated graph across 20 random founder-row permutations
    rng = np.random.default_rng(7)
    n_rows, n_samples = 6, 12
    f_k6 = rng.integers(0, n_rows, size=(n_samples, 1), dtype=np.int64)
    s_k6 = rng.integers(0, n_rows, size=(n_samples, 1), dtype=np.int64)
    c_k6 = rng.integers(0, 12, size=(n_samples, 1, 2), dtype=np.int32)
    c_k6[:, 0, 0] += 1
    l_k6 = np.full((n_samples, 1, 2), 0.25, dtype=np.float64)
    o_k6 = np.ones((n_samples, 1), dtype=np.bool_)
    w_k6 = np.ones((n_samples, 1), dtype=np.float64)
    st_k6 = np.zeros((n_rows, 1), dtype=np.int8)
    e_k6 = np.full(n_samples, 0.01, dtype=np.float64)
    h_k6 = np.full(n_samples, 0.5, dtype=np.float64)

    base_k6 = run_profiles(c_k6, l_k6, o_k6, w_k6, f_k6, s_k6, st_k6, e_k6, h_k6)
    for _ in range(20):
        perm = rng.permutation(n_rows)
        inv = np.argsort(perm).astype(np.int64)
        got_k6 = run_profiles(
            c_k6,
            l_k6,
            o_k6,
            w_k6,
            np.ascontiguousarray(inv[f_k6], dtype=np.int64),
            np.ascontiguousarray(inv[s_k6], dtype=np.int64),
            np.ascontiguousarray(st_k6[perm], dtype=np.int8),
            e_k6,
            h_k6,
        )
        for a, b in zip(base_k6, got_k6, strict=True):
            assert_allclose(b, a, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("inverse", [0.0, 0.05])
def test_a39_04_a39_14_site_class_likelihoods_zero_error_and_all_neg_inf(inverse):
    """error=0.0 preserves homozygote likelihoods (no 0*log(0)=NaN wipe); all--inf rows produce finite outputs."""
    conv = np.asarray(MISS_CONVERSION_GRID, dtype=np.float64)
    mis = np.asarray(MISS_MISFIT_GRID, dtype=np.float64)
    counts = np.array([[[10, 0], [0, 10], [5, 5]]], dtype=np.int32)
    laws = np.full((1, 3, 2), 0.25, dtype=np.float64)

    # Pure ordinary, conversion-active, and misfit-active weight vectors
    weights = np.zeros((3, 1 + 2 * len(conv) + len(mis)), dtype=np.float64)
    weights[0, 0] = 1.0
    weights[1, 0] = 0.8
    weights[1, 1] = 0.1
    weights[1, 1 + len(conv)] = 0.1
    weights[2, 0] = 0.8
    weights[2, 1 + 2 * len(conv)] = 0.2

    out_zero = site_class_likelihoods(counts, laws, weights, np.array([0.0]), np.array([0.5]), inverse, conv, mis)
    out_eps = site_class_likelihoods(counts, laws, weights, np.array([1e-6]), np.array([0.5]), inverse, conv, mis)
    assert np.all(np.isfinite(out_zero))
    assert out_zero[0, 0, 0] > 0.95  # hom-REF [10, 0] preserved, not wiped to 1/3
    assert out_zero[0, 1, 2] > 0.95  # hom-ALT [0, 10] preserved, not wiped to 1/3
    assert out_zero[0, 2, 1] > 0.95  # het [5, 5] preserved
    assert_allclose(out_zero, out_eps, rtol=1e-4, atol=1e-4)

    # Strict 0/1 swap equivariance at error=0.0
    weights_sw = weights.copy()
    weights_sw[:, 1 : 1 + len(conv)] = weights[:, 1 + len(conv) : 1 + 2 * len(conv)]
    weights_sw[:, 1 + len(conv) : 1 + 2 * len(conv)] = weights[:, 1 : 1 + len(conv)]
    out_swap = site_class_likelihoods(
        np.ascontiguousarray(counts[..., ::-1]),
        np.ascontiguousarray(laws[..., ::-1]),
        weights_sw,
        np.array([0.0]),
        np.array([0.5]),
        inverse,
        conv,
        mis,
    )
    assert_allclose(out_swap[..., ::-1], out_zero, rtol=RTOL, atol=ATOL)

    # _count_profiles at error=0.0 produces finite profiles with no NaNs
    lg = np.asarray(MISS_RATE_GRID, dtype=np.float64)
    bg = np.asarray(MISS_BALANCE_GRID, dtype=np.float64)
    tab = np.zeros((1, 1, 3, 1), dtype=np.float64)
    if inverse > 0.0:
        means = np.vstack(
            [np.array([[0.5]])]
            + [np.array([[0.5 + 0.5 * c]]) for c in conv]
            + [np.array([[0.5 * (1.0 - c)]]) for c in conv]
            + [np.array([[b]]) for b in bg]
            + [np.array([[1.0 - b]]) for b in bg]
        )
        tab = np.empty((means.shape[0], 1, 3, 11), dtype=np.float64)
        _het_tables(np.ascontiguousarray(means), inverse, tab)
    outs = [
        np.empty(3),
        np.empty((3, len(lg))),
        np.empty((3, len(lg))),
        np.empty((3, len(conv))),
        np.empty((3, len(conv))),
        np.empty((3, len(mis))),
        np.empty((3, len(bg))),
        np.empty((3, len(bg))),
    ]
    _count_profiles(
        counts,
        laws,
        np.ones((1, 3), dtype=np.bool_),
        np.ones((1, 3), dtype=np.float64),
        np.zeros((1, 3), dtype=np.int64),
        np.zeros((1, 3), dtype=np.int64),
        np.zeros((1, 3), dtype=np.int8),
        np.zeros((1, 3), dtype=np.int8),
        np.zeros(3, dtype=np.bool_),
        np.array([0.0]),
        np.array([0.5]),
        tab,
        inverse,
        0.001,
        0.0,
        0.0,
        lg,
        conv,
        mis,
        bg,
        8,
        *outs,
    )
    for arr in outs:
        assert np.all(np.isfinite(arr))

    # A39-14: all--inf site row in _shares & class_weights never emits NaN
    tbl_inf = np.array([[-np.inf, -np.inf], [0.0, -2.0], [-1.0, 0.0]], dtype=np.float64)
    sh, _, _, _, _ = _shares(tbl_inf)
    cw = class_weights(tbl_inf, sh)
    assert np.all(np.isfinite(sh)) and np.all(np.isfinite(cw))
    assert_allclose(cw.sum(axis=1), 1.0, rtol=RTOL, atol=ATOL)


def test_i16_kernel_overload_audit():
    """All @kernel dispatchers in science.recombination and refit.{refit,miss} compile only declared overloads."""
    watched = {
        "haplotype_reconstruction.science.recombination.map",
        "haplotype_reconstruction.science.recombination.follow",
        "haplotype_reconstruction.science.recombination.junctions",
        "haplotype_reconstruction.science.refit.refit",
        "haplotype_reconstruction.science.refit.miss",
    }
    for decl in declarations():
        if decl.module in watched:
            undeclared = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"
