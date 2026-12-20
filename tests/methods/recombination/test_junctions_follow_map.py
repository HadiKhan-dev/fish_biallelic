"""Unit coverage for science.recombination.{map,follow,junctions} and stages.recombination.tasks (B-122/226/227/231)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.pedigree import ParentEdges
from haplotype_reconstruction.contracts.phase import PhaseDiagnostics, PhasedSamples
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.kernels import declarations, install_signature_guard
from haplotype_reconstruction.science.recombination.follow import (
    chain_bins,
    follow_chain,
    map_chromosome,
    packed,
)
from haplotype_reconstruction.science.recombination.junctions import (
    REVERSED_SEGMENT,
    SWITCH_GRID,
    _hotspot_ceiling,
    contig_breakpoints,
    detect_junctions,
    in_reversed_segment,
    mixture_terms,
)
from haplotype_reconstruction.science.recombination.map import (
    aggregate_map,
    genetic_coordinates,
    map_bins,
    posterior_intervals,
)
from haplotype_reconstruction.science.recombination.parameters import (
    JunctionParameters,
    RecombinationParameters,
)
from haplotype_reconstruction.stages.recombination import records, tasks
from haplotype_reconstruction.store.container import CheckpointFile


def _make_phased(
    *,
    contig: str = "chr1",
    names: tuple[str, ...] = ("p0", "p1", "c0", "c1"),
    edges_identity: str = "ped-1",
    positions: np.ndarray | None = None,
    component_ids: np.ndarray | None = None,
    bin_edges: tuple[np.ndarray, ...] | None = None,
    bin_centers: np.ndarray | None = None,
    chain_source: np.ndarray | None = None,
    chain_support: np.ndarray | None = None,
    chain_reset: np.ndarray | None = None,
    with_chains: bool = True,
) -> PhasedSamples:
    if positions is None:
        positions = np.array([50, 150, 250, 350, 450, 550], dtype=np.int64)
    L = len(positions)
    N = len(names)
    if component_ids is None:
        component_ids = np.zeros(L, dtype=np.int32)
    if bin_edges is None:
        bin_edges = (np.array([0, 100, 200, 300, 400, 500, 600], dtype=np.int64),) if L else ()
    edge_offsets = np.r_[0, np.cumsum([len(e) for e in bin_edges])].astype(np.int64)
    edge_values = np.concatenate(bin_edges).astype(np.int64) if bin_edges else np.zeros(0, dtype=np.int64)
    n_bins = sum(max(0, len(e) - 1) for e in bin_edges)
    if bin_centers is None:
        bin_centers = np.array([50.0, 150.0, 250.0, 350.0, 450.0, 550.0][:n_bins], dtype=np.float64)
    if with_chains and chain_source is None:
        chain_source = np.array([[0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0]], dtype=np.int8)[:, :n_bins]
        chain_support = np.full((2, n_bins), 0.95, dtype=np.float32)
        chain_reset = np.zeros((2, n_bins), dtype=bool)
        if n_bins:
            chain_reset[:, 0] = True
    diag = PhaseDiagnostics(
        history_steps=(1,) if L else (),
        settled=(True,) if L else (),
        objective=((0.0,),) if L else (),
        junction_candidates=(0,) if L else (),
        withheld_joins=0,
        tie_breaks=0,
        called_alleles=2 * N * L,
        phased_heterozygotes=0,
        unphased_heterozygotes=0,
        phase_sets=N if L else 0,
        mirrored_solves=(None,) if L else (),
        pairings=(None,) if L else (),
    )
    return PhasedSamples(
        contig=contig,
        sample_ids=names,
        positions=positions,
        component_ids=component_ids,
        bin_edges=edge_values,
        bin_edge_offsets=edge_offsets,
        bin_centers=bin_centers,
        calls=np.zeros((N, L, 2), dtype=np.int8),
        coverage=np.zeros((0, 2), dtype=np.int64),
        coverage_offsets=np.zeros(N + 1, dtype=np.int64),
        edges_identity=edges_identity,
        frame_undetermined=np.zeros((N, L), dtype=np.int8),
        phase_breaks=np.zeros(0, dtype=np.int64),
        phase_break_offsets=np.zeros(N + 1, dtype=np.int64),
        chain_source=chain_source if with_chains else None,
        chain_support=chain_support if with_chains else None,
        chain_reset=chain_reset if with_chains else None,
        diagnostics=diag,
    )


def _make_edges(names: tuple[str, ...] = ("p0", "p1", "c0", "c1")) -> ParentEdges:
    return ParentEdges(
        sample_ids=names,
        parents=np.array([0, 1], dtype=np.int64),
        children=np.array([2, 3], dtype=np.int64),
        slots=np.array([0, 0], dtype=np.int64),
        observed_parent_minimum=np.array([0, 0, 1, 1], dtype=np.int64),
        observed_parent_maximum=np.array([2, 2, 2, 2], dtype=np.int64),
    )


# ---------------------------------------------------------------------------- B-227: symmetric map_bins
def test_b227_map_bins_reversal_symmetry_and_edge_cases():
    # Empty positions -> [0.0]
    assert_array_equal(map_bins(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int32), 100), [0.0])
    # Single site (hi <= lo) -> [lo]
    assert_array_equal(map_bins(np.array([42]), np.array([0], dtype=np.int32), 100), [42.0])
    # Span smaller than bin_bp -> single bin [lo, hi]
    assert_array_equal(map_bins(np.array([10, 60]), np.array([0, 0], dtype=np.int32), 100), [10.0, 60.0])

    # D10-31: coordinate-anchored fixed-width grid places interior edges at integer multiples of bin_bp
    # strictly inside (lo, hi), so terminal perturbations never shift interior bin edges.
    pos = np.array([100, 140, 210, 290, 350], dtype=np.int64)
    comp = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    b_fwd = map_bins(pos, comp, 100)
    assert_array_equal(b_fwd, [100.0, 200.0, 210.0, 290.0, 300.0, 350.0])
    # Single-component anchored grid has interior multiples [200, 300] and terminal remainder [300, 350].
    b_single = map_bins(pos, np.zeros_like(comp), 100)
    assert_array_equal(b_single, [100.0, 200.0, 300.0, 350.0])
    # Reversal symmetry holds exactly whenever lo + hi is a multiple of bin_bp (here lo=100, hi=400).
    pos_sym = np.array([100, 140, 210, 290, 400], dtype=np.int64)
    b_sym_fwd = map_bins(pos_sym, comp, 100)
    pos_sym_rev = (pos_sym[0] + pos_sym[-1]) - pos_sym[::-1]
    b_sym_rev = map_bins(pos_sym_rev, 1 - comp[::-1], 100)
    assert_allclose(b_sym_rev, (pos_sym[0] + pos_sym[-1]) - b_sym_fwd[::-1], rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- B-231: zero decidable meioses symmetry
def test_b231_detect_junctions_zero_decidable_meioses_is_nan_and_reverse_symmetric():
    # Two distinct parents have overlapping calls in [10, 50], but NO edge's callable span covers [10, 50]!
    names = ("p0", "p1", "c0", "c1")
    parents = np.array([0, 1], dtype=np.int64)
    children = np.array([2, 3], dtype=np.int64)
    crossovers = np.array([[10.0, 40.0, 0.9, 0.9, 0.0], [20.0, 50.0, 0.9, 0.9, 0.0]], dtype=np.float64)
    crossover_offsets = np.array([0, 1, 2], dtype=np.int64)
    reported = np.array([[8, 42], [18, 52]], dtype=np.int64)
    # Callable spans only cover each edge's own partial interval (not the full locus [10, 50]) -> decidable_total == 0!
    callable_spans = np.array([[10.0, 40.0, 0.0], [20.0, 50.0, 0.0]], dtype=np.float64)
    callable_offsets = np.array([0, 1, 2], dtype=np.int64)
    cfg = JunctionParameters(minimum_parents=2)
    gmap = ChromosomeGeneticMap("chr1")

    loci_fwd = detect_junctions(
        "chr1", names, parents, children, crossovers, crossover_offsets, reported, callable_spans, callable_offsets,
        cfg, gmap, reverse=False,
    )
    loci_rev = detect_junctions(
        "chr1", names, parents, children, crossovers, crossover_offsets, reported, callable_spans, callable_offsets,
        cfg, gmap, reverse=True,
    )
    assert len(loci_fwd) == 1 and len(loci_rev) == 1
    for loc in (loci_fwd[0], loci_rev[0]):
        assert loc.decidable_meioses == 0
        assert loc.odd_meioses == 0
        assert math.isnan(loc.switch_fraction)
        assert math.isnan(loc.flip_adjusted_switch_fraction)
        assert loc.mixing_log_lr == 0.0
        assert loc.junction_log_lr == 0.0
        assert loc.flagged is False
        assert loc.interpretation == "recombination_or_unresolved"


# ---------------------------------------------------------------------------- B-122 / B-226: junctions coverage
def test_junctions_mixing_frame_flips_pairing_and_reverse_ties():
    install_signature_guard()

    # 1. mixture_terms symmetry under k <-> n - k
    counts = np.array([[2, 10], [8, 10], [0, 5], [5, 5]], dtype=np.int64)
    mt = mixture_terms(counts, SWITCH_GRID)
    assert_allclose(mt[:, 0], mt[:, 1], rtol=1e-9, atol=1e-10)
    assert_allclose(mt[:, 2], mt[:, 3], rtol=1e-9, atol=1e-10)

    # 2. _hotspot_ceiling with and without supplied genetic map
    cfg_j = JunctionParameters(hotspot_switch_probability=0.05)
    gmap_flat = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.0)
    gmap_real = ChromosomeGeneticMap(
        "chr1",
        positions_bp=np.array([0.0, 1_000_000.0], dtype=np.float64),
        map_cm=np.array([0.0, 2.0], dtype=np.float64),
    )
    c_flat = _hotspot_ceiling(0, 1_000_000, cfg_j, gmap_flat)
    c_real = _hotspot_ceiling(0, 1_000_000, cfg_j, gmap_real)
    assert c_real > c_flat > 0.05

    # 3. Real junction vs parent_frame_flips vs paired inversion ends
    # 2 parents (0, 1), 8 children each (16 edges total).
    # Locus A (1000..2000) & Locus B (5000..6000): EXACT same 8 meioses (half per parent!) switch -> flagged & strongly paired!
    # Locus C (9000..10000): ALL 8 children of parent 0 switch, 0 of parent 1 -> all-or-none parent_frame_flips!
    names = ("p0", "p1", *[f"c{i}" for i in range(16)])
    parents = np.repeat([0, 1], 8).astype(np.int64)
    children = np.arange(2, 18, dtype=np.int64)
    co_rows, rep_rows, co_off = [], [], [0]
    for edge in range(16):
        local_idx = edge % 8
        if local_idx < 4:
            # Switches at BOTH Locus A and Locus B (inversion pair!)
            co_rows.append([1200.0, 1800.0, 0.99, 0.99, 0.0])
            rep_rows.append([1000, 2000])
            co_rows.append([5200.0, 5800.0, 0.99, 0.99, 0.0])
            rep_rows.append([5000, 6000])
        if parents[edge] == 0:
            # All 8 children of parent 0 switch at Locus C; 1 extra from parent 1? No, make parent 1 also all-or-none!
            co_rows.append([9200.0, 9800.0, 0.99, 0.99, 0.0])
            rep_rows.append([9000, 10000])
        else:
            # All 8 children of parent 1 ALSO switch at Locus C -> 2 parents, both all-or-none (k == n == 8)!
            co_rows.append([9200.0, 9800.0, 0.99, 0.99, 0.0])
            rep_rows.append([9000, 10000])
        co_off.append(len(co_rows))
    crossovers = np.asarray(co_rows, dtype=np.float64)
    reported = np.asarray(rep_rows, dtype=np.int64)
    co_offsets = np.asarray(co_off, dtype=np.int64)
    spans = np.tile([0.0, 12000.0, 0.0], (16, 1))
    span_offsets = np.arange(17, dtype=np.int64)

    # Supply two equidistant breakpoints around Locus A (gap=100 on left and right) to test reverse tie-breaking!
    bps = contig_breakpoints(
        [
            ("chr1", 800, 900, "gap_left"),
            ("chr1", 2100, 2200, "gap_right"),
            ("chr1", 5000, 6000, f"{REVERSED_SEGMENT}_inv"),
            ("chr2", 10, 20, "other_chr"),
        ],
        "chr1",
    )
    assert bps is not None
    assert bps[0].shape == (2, 2) and bps[1].shape == (1, 2)
    assert bps[2] == ("gap_left", "gap_right", f"{REVERSED_SEGMENT}_inv")
    assert not bps[0].flags.writeable and not bps[1].flags.writeable
    assert contig_breakpoints([("chr2", 10, 20, "other")], "chr1") is None
    assert_array_equal(in_reversed_segment(np.array([[5100.0, 5900.0], [1000.0, 2000.0]]), bps), [True, False])

    loci_f = detect_junctions(
        "chr1", names, parents, children, crossovers, co_offsets, reported, spans, span_offsets,
        JunctionParameters(minimum_parents=2, flag_log_likelihood_ratio=3.0), gmap_flat, bps, reverse=False,
    )
    loci_r = detect_junctions(
        "chr1", names, parents, children, crossovers, co_offsets, reported, spans, span_offsets,
        JunctionParameters(minimum_parents=2, flag_log_likelihood_ratio=3.0), gmap_flat, bps, reverse=True,
    )
    assert len(loci_f) == 3
    loc_a, loc_b, loc_c = loci_f
    assert loc_a.flagged and loc_a.interpretation == "junction"
    assert loc_b.flagged and loc_b.interpretation == "junction"
    assert loc_a.paired_locus == loc_b.locus and loc_b.paired_locus == loc_a.locus
    assert loc_a.paired_odd_meioses == 8
    # Three possible pairs even on a flat map with a single spatial reference pair.
    assert loc_a.pairing_tests == 3
    assert_allclose(loc_a.junction_log_lr, max(loc_a.mixing_log_lr, loc_a.pairing_log_lr - np.log(3)),
                    rtol=1e-9, atol=1e-10)
    assert loc_a.pairing_log_lr > 5.0
    # Locus C is all-or-none in both parents -> explained by parent frame flips, NOT flagged as junction!
    assert not loc_c.flagged
    assert loc_c.all_or_none_parents == 2
    assert loc_c.interpretation == "parent_frame_flips"
    # Equidistant breakpoints (gap=100) pick first under reverse=False and last under reverse=True!
    assert loc_a.nearest_supplied_breakpoint == "800-900"
    assert loci_r[0].nearest_supplied_breakpoint == "2100-2200"
    assert loc_a.breakpoint_distance_bp == 100.0

    # Kernel overload audit for science.recombination.{map,junctions}
    for decl in declarations():
        if decl.module in (
            "haplotype_reconstruction.science.recombination.map",
            "haplotype_reconstruction.science.recombination.junctions",
        ):
            undeclared = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"


# ---------------------------------------------------------------------------- B-122: map, follow & stages.recombination
def test_map_follow_and_chromosome_pipeline_coverage():
    # 1. genetic_coordinates with & without map (retains intermediate knots)
    pos = np.array([100, 500, 900], dtype=np.int64)
    gmap_none = ChromosomeGeneticMap("chr1")
    assert genetic_coordinates(pos, gmap_none) == (None, None, None)
    gmap_knots = ChromosomeGeneticMap(
        "chr1",
        positions_bp=np.array([0.0, 300.0, 700.0, 1000.0], dtype=np.float64),
        map_cm=np.array([0.0, 0.5, 2.5, 3.0], dtype=np.float64),
    )
    gen, knots, knot_gen = genetic_coordinates(pos, gmap_knots)
    assert_array_equal(knots, [0.0, 100.0, 300.0, 700.0, 900.0, 1000.0])
    assert_allclose(gen, np.interp(pos, knots, knot_gen), rtol=1e-9, atol=1e-10)

    # 2. posterior_intervals without genetic map (uniform fallback) + reset skip
    bins = np.array([0.0, 100.0, 200.0, 300.0], dtype=np.float64)
    cnts, exp = posterior_intervals(
        np.array([50.0, 150.0, 250.0]),
        np.array([True, False, True]),
        np.array([0.0, 1.0, 0.0]),
        bins,
        1e-6,
    )
    lam = 1e-6 * 100.0
    expected_odd = lam / math.tanh(lam)
    assert_allclose(cnts, [0.5 * expected_odd, 0.5 * expected_odd, 0.0], rtol=1e-9, atol=1e-10)
    assert_array_equal(exp, [50.0, 50.0, 0.0])

    # 3. aggregate_map with genetic knots (including zero-mass genetic interval fallback)
    m_knots = aggregate_map(
        np.array([0.0, 100.0, 200.0]),
        np.array([[10.0, 150.0, 0.9, 0.9, 0.0], [160.0, 190.0, 0.9, 0.9, 0.0]]),
        np.array([[10.0, 120.0, 0.0], [100.0, 190.0, 0.0]]),
        np.array([[0.6, 0.4]]),
        np.array([[90.0, 90.0]]),
        np.array([0.0, 100.0, 160.0, 200.0]),
        np.array([0.0, 0.1, 0.2, 0.2]),  # zero genetic mass on [160, 200] -> uniform bp fallback!
    )
    assert_allclose(m_knots.covered_bp, [90.0, 90.0], rtol=1e-9, atol=1e-10)
    assert_allclose(m_knots.crossover_count.sum(), 2.0, rtol=1e-9, atol=1e-10)

    # 4. packed, chain_bins, follow_chain edge cases
    off_e, val_e = packed([], 5)
    assert_array_equal(off_e, [0])
    assert val_e.shape == (0, 5)
    phase = _make_phased()
    edges = _make_edges()
    left, right, centres, seg, seg_rst = chain_bins(phase, np.array([0, 0, -1, 1, 1, 1], dtype=np.int32))
    assert_array_equal(seg, [0, 0, -1, 1, 1, 1])
    assert_array_equal(seg_rst, [True, False, True, True, False, False])
    ev_empty, rep_empty, sp_empty, cnt_empty, mk_empty = follow_chain(
        np.array([-1, -1, -1], dtype=np.int8),
        np.zeros(3), np.array([True, False, False]),
        np.array([0.0, 100.0, 200.0]), np.array([100.0, 200.0, 300.0]),
        np.array([50.0, 150.0, 250.0]), np.array([0, 0, 0], dtype=np.int64),
    )
    assert ev_empty.shape == (0, 5) and rep_empty.shape == (0, 2) and sp_empty.shape == (0, 3)
    assert cnt_empty == (0, 0, 0) and len(mk_empty[0]) == 0

    # 5. map_chromosome end-to-end: standard, with order breakpoints, empty chromosome, and error paths
    edges_id = edges.identity
    phase_ok = _make_phased(edges_identity=edges_id)
    params = RecombinationParameters(bin_bp=200)
    prod = map_chromosome(phase_ok, edges, params, gmap_none)
    assert prod.summary.contig == "chr1"
    assert prod.summary.meioses == 2
    assert prod.summary.crossovers == 1
    assert prod.order_breakpoints is None

    # With order breakpoints including a reversed_segment
    params_bp = RecombinationParameters(
        bin_bp=200,
        order_breakpoints=(("chr1", 120, 180, "gap"), ("chr1", 210, 590, f"{REVERSED_SEGMENT}_1")),
    )
    prod_bp = map_chromosome(phase_ok, edges, params_bp, gmap_knots)
    assert prod_bp.order_breakpoints is not None
    assert prod_bp.summary.order_breakpoints == 2
    assert prod_bp.summary.order_breakpoint_masked_sites > 0

    # Empty chromosome
    phase_empty = _make_phased(edges_identity=edges_id, positions=np.zeros(0, dtype=np.int64))
    prod_empty = map_chromosome(phase_empty, edges, params, gmap_none)
    assert prod_empty.summary.crossovers == 0
    assert prod_empty.summary.covered_bp == 0.0

    # Invariant errors on bad conditioning
    with pytest.raises(InvariantError, match="different pedigree"):
        map_chromosome(_make_phased(edges_identity="wrong"), edges, params, gmap_none)
    with pytest.raises(InvariantError, match="no meiosis chains"):
        map_chromosome(_make_phased(edges_identity=edges_id, with_chains=False), edges, params, gmap_none)


def test_stages_recombination_tasks_validate_execute_and_publish_resume(tmp_path):
    edges = _make_edges()
    phase = _make_phased(edges_identity=edges.identity)
    gmap = ChromosomeGeneticMap("chr1")
    params = RecombinationParameters(bin_bp=200)

    # validate_inputs checks
    tasks.validate_inputs(phase, edges, gmap)
    with pytest.raises(InvariantError, match="different pedigree"):
        tasks.validate_inputs(replace(phase, edges_identity="other"), edges, gmap)
    with pytest.raises(InvariantError, match="sample order or map contig"):
        tasks.validate_inputs(phase, edges, ChromosomeGeneticMap("chr2"))
    with pytest.raises(InvariantError, match="no meiosis chains"):
        tasks.validate_inputs(_make_phased(edges_identity=edges.identity, with_chains=False), edges, gmap)
    with pytest.raises(InvariantError, match="chain axes disagree"):
        tasks.validate_inputs(replace(phase, chain_source=np.zeros((1, 6), dtype=np.int8)), edges, gmap)

    # execute_recombination + publish_contig write, resume, and derivation mismatch guard
    direct = tasks.execute_recombination(phase, edges, params, gmap)
    expected = records.derivation("chr1", phase.sample_ids, "phase-id-1", edges, params, gmap)
    ckpt = CheckpointFile(tmp_path / "chr1.ckpt", kind="contig", name="chr1")
    published = tasks.publish_contig(ckpt, phase, edges, params, gmap, expected)
    assert published.summary == direct.summary

    # Resume hits saved checkpoint cleanly
    resumed = tasks.publish_contig(ckpt, phase, edges, params, gmap, expected)
    assert resumed.summary == direct.summary

    # Mismatched expected derivation is rejected before loading or writing
    wrong_expected = records.derivation("chr1", phase.sample_ids, "phase-id-1", edges, replace(params, bin_bp=500), gmap)
    with pytest.raises(InvariantError, match="differ from its supplied derivation"):
        tasks.publish_contig(ckpt, phase, edges, params, gmap, wrong_expected)
