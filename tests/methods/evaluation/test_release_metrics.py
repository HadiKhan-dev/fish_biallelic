"""Known-truth evaluation of continuity, phase, pedigree and called crossover intervals."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.pedigree import ParentEdges, PedigreeCalls
from haplotype_reconstruction.contracts.recombination import Recombination, RecombinationSummary
from haplotype_reconstruction.evaluation.evaluate import map_counts, pedigree_counts, phase_scores
from haplotype_reconstruction.evaluation.identity import identity_counts
from haplotype_reconstruction.evaluation.metrics import SAMPLE_COLUMNS, _sample_phase, n50, released_phase_counts
from haplotype_reconstruction.evaluation.parameters import IDENTITY_WINDOW_MARKERS
from haplotype_reconstruction.science.recombination.map import aggregate_map
from haplotype_reconstruction.simulation.pedigree import PedigreeTable
from haplotype_reconstruction.simulation.structure import DELETION, StructureTruth
from tests.methods.pedigree_pd._builders import published_budget


@pytest.mark.method_unit("ou35")
def test_identity_coverage_counts_consecutive_eligible_windows_and_flags_the_intervening_gap():
    width = IDENTITY_WINDOW_MARKERS
    positions = 100 * np.arange(1, 5 * width + 1)
    haplotypes = np.vstack((np.zeros(5 * width, dtype=np.int8), np.ones(5 * width, dtype=np.int8)))
    truth = dict(haplotypes=haplotypes, positions=positions)
    counts = np.broadcast_to(np.array([[1], [2]]), haplotypes.shape).copy()
    counts[0, width : 2 * width] = 0
    calls = haplotypes.copy()
    calls[0, width : 2 * width] = -1
    calls[1, 2 * width : 3 * width] = 0
    flags = {0: {0: np.array([positions[2 * width + width // 2]])}}
    stats = identity_counts([(positions, calls)], truth, counts, flags)
    assert stats["windows"] == 5
    assert stats["labelled_cells"] == 9
    assert stats["gap_correct_single"] == 1
    assert stats["direct_wrong_single"] == 1
    assert stats["direct_wrong_multi"] == 1
    assert stats["flagged_correct"] == 1 and stats["flagged_wrong"] == 0
    assert stats["coverage_pairs_single"] == stats["coverage_covered_single"] == 3
    assert stats["coverage_covered_unflagged_single"] == 2
    assert stats["coverage_pairs_multi"] == 4
    assert stats["coverage_covered_multi"] == stats["coverage_covered_unflagged_multi"] == 2


@pytest.mark.method_unit("ou36")
def test_phase_counts_distinguish_orientation_events_site_errors_and_truth_free_sets():
    positions = 100 * np.arange(1, 12)
    truth = np.tile(np.array([0, 1], dtype=np.int8), (1, 11, 1))
    truth[0, 9] = [0, 0]
    calls = truth.copy()
    calls[0, 3:6] = [1, 0]
    calls[0, 6] = [-1, -1]
    calls[0, 9] = [0, 1]
    undetermined = np.zeros((1, 11), dtype=bool)
    undetermined[0, [1, 8, 10]] = True
    counts, scored, released = released_phase_counts(
        calls, truth, np.zeros(11, dtype=int), undetermined, positions, (np.array([7]),), minimum_run=2,
    )
    # The first set has scored orientation runs of lengths 2, 3 and 1.
    # The second has only a wrongly called phased heterozygote.
    assert dict(zip(SAMPLE_COLUMNS, counts[0], strict=True)) == dict(
        called_genotypes=10, genotype_errors=1, correct_true_heterozygotes=9, phased_true_heterozygotes=6,
        phase_sets=1, set_aligned_errors=3, switch_errors=2, long_switches=1, released_phase_sets=2,
    )
    assert_array_equal(scored[0], [700])
    assert_array_equal(released[0], [700, 0])
    assert n50(scored[0]) == n50(released[0]) == 700


@pytest.mark.method_unit("ou37")
def test_pedigree_metrics_match_names_ignore_slot_order_and_keep_unresolved_distinct():
    names = ("a", "b", "x", "y", "z")
    truth = PedigreeTable(
        names, (1, 1, 2, 2, 1), ("f1", "f1", "a", "a", "f1"), ("f2", "f2", "b", "outside", "f2"),
    )
    order = ("z", "y", "b", "a", "x")
    calls = PedigreeCalls(
        np.array([-1, 1, 0, 0, 2], dtype=np.int8),
        np.array([[-1, -1], [2, -1], [-1, -1], [-1, -1], [2, 3]]),
        ("unresolved", "single", "zero", "zero", "two"),
    )
    edges = ParentEdges(
        order, np.array([2, 2, 3]), np.array([1, 4, 4]), np.array([0, 0, 1]),
        np.array([0, 1, 0, 0, 2]), np.array([2, 1, 0, 0, 2]),
    )
    assert pedigree_counts(order, calls, truth, names, edges=edges) == dict(
        issued_configurations=dict(zero_observed_parents=2, one_observed_parent=1, two_observed_parents=1),
        exact_by_state=dict(zero_observed_parents=2, one_observed_parent=0, two_observed_parents=1),
        undirected_pairs=0, correct_undirected_pairs=0,
        second_set_answers=0, correct_set_counts=0, correct_set_anchors=0, set_complement_trials=0,
        correct_set_answers=0, set_candidates=0,
        partial_answers=0, correct_partial_answers=0, unresolved=1,
        exact_configurations=3, correct_parent_states=4,
        expected_states=dict(zero_observed_parents=3, one_observed_parent=1, two_observed_parents=1),
        true_edges=3, correct_edges=2, extra_edges=1, missing_edges=1,
    )


@pytest.mark.method_unit("ou37")
def test_truth_counts_score_partial_edges_without_claiming_an_exact_count():
    product = published_budget()
    ids = product.sample_ids
    truth = PedigreeTable(ids, (1, 1, 2, 2, 2), ("out", "out", "a", "a", "a"), ("out", "out", "b", "out", "b"))
    scores = pedigree_counts(ids, product.calls, truth, ids, edges=product.edges)
    assert scores["exact_configurations"] == 3
    assert scores["correct_parent_states"] == 3
    assert scores["partial_answers"] == scores["correct_partial_answers"] == 1
    assert scores["unresolved"] == 1
    assert scores["correct_edges"] == 4 and scores["missing_edges"] == 1 and scores["extra_edges"] == 0
    assert scores["exact_by_state"] == dict.fromkeys(scores["expected_states"], 1)


@pytest.mark.method_unit("ou37")
@pytest.mark.parametrize(
    "pair, present, anchor, joint",
    [
        (("a", "b"), 1, 1, 1),
        (("b", "x"), 1, 1, 1),
        (("b", "y"), 1, 1, 0),
        (("x", "a"), 1, 0, 0),
        (("b", "out"), 0, 1, 0),
        (("out", "out"), 0, 0, 0),
    ],
)
def test_second_parent_set_never_gets_exact_or_unreleased_edge_credit(pair, present, anchor, joint):
    result = published_budget(second=(0, 2))
    ids = result.sample_ids
    truth = PedigreeTable(ids, (1, 1, 2, 2, 2), ("out", "out", "a", "a", pair[0]), ("out", "out", "b", "out", pair[1]))
    scores = pedigree_counts(
        ids, result.calls, truth, ids, edges=result.edges, second_parent_sets=result.second_parent_sets
    )
    assert scores["second_set_answers"] == 1 and scores["set_candidates"] == 2
    assert scores["correct_set_counts"] == present
    assert scores["correct_set_anchors"] == anchor
    assert scores["set_complement_trials"] == (present and anchor)
    assert scores["correct_set_answers"] == joint
    assert scores["correct_parent_states"] == 3 + present
    assert scores["exact_configurations"] == 3 and sum(scores["issued_configurations"].values()) == 3
    assert scores["partial_answers"] == 0 and scores["unresolved"] == 1
    assert scores["correct_edges"] == 3 + anchor and scores["extra_edges"] == 1 - anchor


@pytest.mark.method_unit("ou38")
def test_map_metrics_use_open_left_intervals_and_include_truth_edges_with_zero_events():
    names = ("c", "d", "e", "p", "q", "r")
    calls = np.array([[20, 40, 1, 1, 0], [60, 80, 1, 1, 0], [30, 70, 1, 1, 0], [20, 60, 1, 1, 0]], dtype=float)
    spans = np.tile([10.0, 100.0, 0.0], (3, 1))
    expected, exposure = np.array([[2.5], [1.0], [1.5]]), np.full((3, 1), 90.0)
    map_result = aggregate_map(np.array([10.0, 100.0]), calls, spans, expected, exposure, None, None)
    summary = RecombinationSummary(
        contig="c1", meioses=3, observable_meioses=3, crossovers=4, expected_crossovers=5.0,
        unresolved_bins=0, exposure_meiosis_bp=270.0, covered_bp=90.0,
        cumulative_observed_cM=float(map_result.cumulative_observed_cM[-1]), uncovered_bins=0,
        order_breakpoints=0, order_breakpoint_masked_sites=0, junction_loci=0, junction_loci_flagged=0,
        family_phase_converged=True,
    )
    product = Recombination(
        contig="c1", sample_ids=names, edge_parent=np.array([3, 4, 5]), edge_child=np.array([0, 1, 2]),
        edge_slot=np.zeros(3, dtype=np.int64), crossover_offsets=np.array([0, 2, 3, 4]),
        crossovers=calls, reported_intervals=np.array([[15, 45], [55, 85], [25, 75], [15, 65]]),
        in_reversed_segment=np.zeros(4, dtype=bool), callable_offsets=np.arange(4), callable_spans=spans,
        marker_counts=np.array([[4, 4, 0], [3, 3, 0], [3, 3, 0]]),
        expected_crossovers=expected, exposure=exposure, map=map_result, junctions=(), order_breakpoints=None,
        summary=summary,
    )
    metrics = map_counts(
        product, {("p", "c"): np.array([20.0, 80.0, 101.0]), ("q", "d"): np.empty(0)},
        tuple(reversed(names)), {("p", "c"): np.array([25.0])},
    )
    assert metrics["inferred_edges_absent_from_truth"] == 1
    assert metrics["true_crossovers_in_inferred_exposure"] == 2
    assert metrics["called_crossovers_on_correct_edges"] == 3
    assert metrics["called_intervals_containing_true_crossover"] == 1
    assert metrics["reported_intervals_containing_true_crossover"] == 2
    assert metrics["called_intervals_at_rearrangement_switch"] == 1
    # All inputs here are binary-exact lengths and counts, except for division to form the two hit rates.
    assert metrics["correct_edge_exposure_meiosis_bp"] == 180.0
    assert metrics["expected_crossovers_on_correct_edges"] == 3.5
    assert metrics["called_interval_median_width_bp"] == 20.0
    assert metrics["reported_interval_median_width_bp"] == 30.0
    assert_allclose(
        [metrics["called_interval_hit_rate"], metrics["reported_interval_hit_rate"]], [1 / 3, 2 / 3], rtol=1e-9,
    )


def _deletion_structure(n_samples: int, deletions):
    """Build a minimal StructureTruth holding half-open [start, end) deletions."""
    n_var = len(deletions)
    carries = np.zeros((n_samples, 2, n_var), dtype=bool)
    starts = np.empty(n_var, dtype=np.int64)
    ends = np.empty(n_var, dtype=np.int64)
    for idx, (start_bp, end_bp, mask) in enumerate(deletions):
        starts[idx], ends[idx] = start_bp, end_bp
        carries[:, :, idx] = mask
    return StructureTruth(
        kind=np.full(n_var, DELETION, dtype=np.int8),
        start=starts,
        end=ends,
        target=ends.copy(),
        founder_carries=np.zeros((2, n_var), dtype=bool),
        sample_carries=carries,
        switch_offsets=np.zeros(1, dtype=np.int64),
        switch_positions=np.empty(0, dtype=np.float64),
        paralog_offsets=np.zeros(n_var + 1, dtype=np.int64),
        paralog_sites=np.empty(0, dtype=np.int64),
    )


def _phase_product(sample_ids, positions, calls, component_ids=None, frame_undetermined=None, breaks_per_sample=None):
    product = dict(
        sample_ids=tuple(sample_ids),
        positions=np.asarray(positions, dtype=np.int64),
        calls=calls,
        component_ids=np.zeros(len(positions), dtype=np.int64) if component_ids is None else np.asarray(component_ids),
    )
    if frame_undetermined is not None:
        product["frame_undetermined"] = np.asarray(frame_undetermined, dtype=np.int8)
    if breaks_per_sample is not None:
        offsets = np.r_[0, np.cumsum([len(b) for b in breaks_per_sample])].astype(np.int64)
        flat = (
            np.concatenate([np.asarray(b, dtype=np.int64) for b in breaks_per_sample])
            if offsets[-1]
            else np.empty(0, dtype=np.int64)
        )
        product["phase_breaks"] = flat
        product["phase_break_offsets"] = offsets
    return product


@pytest.mark.method_unit("ou36")
def test_v3_sole_phased_het_deleted_preserves_truth_free_released_phase_set():
    """V3 repro (evaluation_probe): deleting the sole phased het in a set keeps released_phase_sets == 1."""
    positions = np.array([100, 200, 300], dtype=np.int64)
    truth_alleles = np.array([[[0, 0], [0, 1], [1, 1]]], dtype=np.int8)
    calls = truth_alleles.copy()
    structure = _deletion_structure(1, [(150, 250, np.array([[True, False]]))])
    truth = SimpleNamespace(positions=positions, alleles=truth_alleles, structure=structure)
    product = _phase_product(("s0",), positions, calls)

    cols, groups = phase_scores(product, truth, ("s0",), None, contig="chr1")
    assert cols["structurally_absent_cells"] == 1
    assert cols["called_alleles"] == 4
    assert cols["called_genotypes"] == 2
    assert cols["phased_true_heterozygotes"] == 0
    assert cols["phase_sets"] == 0
    assert cols["released_phase_sets"] == 1
    assert groups[0]["phase_set_spans_bp"] == []
    assert groups[0]["released_phase_set_spans_bp"] == [0]


@pytest.mark.method_unit("ou36")
def test_v3_terminal_deletion_shortens_scored_span_but_not_released_span():
    """V3 edge case: a deletion at the terminal phased het shrinks scored span while leaving released span intact."""
    positions = np.array([100, 200, 300], dtype=np.int64)
    truth_alleles = np.array([[[0, 1], [0, 1], [0, 1]]], dtype=np.int8)
    calls = truth_alleles.copy()
    structure = _deletion_structure(1, [(250, 350, np.array([[False, True]]))])
    truth = SimpleNamespace(positions=positions, alleles=truth_alleles, structure=structure)
    product = _phase_product(("s0",), positions, calls)

    cols, groups = phase_scores(product, truth, ("s0",), None, contig="chr1")
    assert cols["structurally_absent_cells"] == 1
    assert cols["called_genotypes"] == 2
    assert cols["called_alleles"] == 4
    assert cols["phased_true_heterozygotes"] == 2
    assert cols["phase_sets"] == 1
    assert cols["released_phase_sets"] == 1
    assert groups[0]["phase_set_spans_bp"] == [100]
    assert groups[0]["released_phase_set_spans_bp"] == [200]


@pytest.mark.method_unit("ou36")
def test_v3_homozygous_and_partial_call_deletion_adjusts_called_alleles_without_affecting_released_sets():
    """V3 edge case: homozygous and partial calls inside a deletion deduct their exact called alleles (2 and 1)."""
    positions = np.array([100, 200, 300, 400], dtype=np.int64)
    truth_alleles = np.array([[[0, 1], [0, 0], [1, 1], [0, 1]]], dtype=np.int8)
    # Site 1 is hom 0|0 inside deletion; site 2 is partial 1|. inside deletion; sites 0 & 3 are phased hets outside.
    calls = np.array([[[0, 1], [0, 0], [1, -1], [0, 1]]], dtype=np.int8)
    structure = _deletion_structure(1, [(150, 350, np.array([[True, True]]))])
    truth = SimpleNamespace(positions=positions, alleles=truth_alleles, structure=structure)
    product = _phase_product(("s0",), positions, calls)

    cols, groups = phase_scores(product, truth, ("s0",), None, contig="chr1")
    assert cols["structurally_absent_cells"] == 2
    assert cols["total_alleles"] == 8
    # Unmasked calls have 7 called alleles (2 + 2 + 1 + 2); sites 1 & 2 deduct 2 + 1 = 3 -> 4 called alleles.
    assert cols["called_alleles"] == 4
    assert cols["called_genotypes"] == 2
    assert cols["phase_sets"] == 1 and cols["released_phase_sets"] == 1
    assert groups[0]["phase_set_spans_bp"] == [300]
    assert groups[0]["released_phase_set_spans_bp"] == [300]


@pytest.mark.method_unit("ou36")
def test_v3_reversed_sample_order_and_readonly_calls_zero_mutation():
    """V3 edge case: reversed product vs truth sample order and read-only calls work with zero copy/mutation."""
    names = ("s0", "s1", "s2")
    positions = np.array([100, 200, 300], dtype=np.int64)
    truth_alleles = np.tile(np.array([0, 1], dtype=np.int8), (3, 3, 1))
    # Calls in reversed order (s2, s1, s0):
    # - s0 (row 2 of calls): only site 1 called as phased het (sole phased het, deleted in truth!)
    # - s1 (row 1 of calls): all 3 sites phased het, no deletion
    # - s2 (row 0 of calls): all 3 sites phased het, terminal site 2 deleted in truth
    calls = np.array(
        [
            [[0, 1], [0, 1], [0, 1]],      # s2
            [[0, 1], [0, 1], [0, 1]],      # s1
            [[-1, -1], [0, 1], [-1, -1]],  # s0
        ],
        dtype=np.int8,
    )
    calls_snapshot = calls.copy()
    calls.flags.writeable = False

    # Deletions in truth sample order (s0, s1, s2):
    del_s0 = np.array([[True, False], [False, False], [False, False]])
    del_s2 = np.array([[False, False], [False, False], [False, True]])
    structure = _deletion_structure(3, [(150, 250, del_s0), (250, 350, del_s2)])
    truth = SimpleNamespace(positions=positions, alleles=truth_alleles, structure=structure)
    product = _phase_product(("s2", "s1", "s0"), positions, calls)
    parent_counts = np.array([0, 1, 2], dtype=np.int64)

    cols, groups = phase_scores(product, truth, names, parent_counts, contig="chr1")
    assert not calls.flags.writeable
    assert_array_equal(calls, calls_snapshot)

    by_group = {row["parent_group"]: row for row in groups}
    # s0 (parents0): sole phased het deleted -> 0 scored sets, 1 released set (span 0), 0 called genotypes.
    assert by_group["parents0"]["phase_sets"] == 0
    assert by_group["parents0"]["released_phase_sets"] == 1
    assert by_group["parents0"]["released_phase_set_spans_bp"] == [0]
    assert by_group["parents0"]["called_genotypes"] == 0
    # s1 (parents1): untouched -> span 200 for both.
    assert by_group["parents1"]["phase_set_spans_bp"] == [200]
    assert by_group["parents1"]["released_phase_set_spans_bp"] == [200]
    # s2 (parents2): terminal site deleted -> scored span 100, released span 200.
    assert by_group["parents2"]["phase_set_spans_bp"] == [100]
    assert by_group["parents2"]["released_phase_set_spans_bp"] == [200]
    # Total called alleles: s2 (4) + s1 (6) + s0 (0) = 10.
    assert cols["called_alleles"] == 10
    assert cols["structurally_absent_cells"] == 2
    assert cols["phase_sets"] == 2 and cols["released_phase_sets"] == 3


@pytest.mark.method_unit("ou36")
def test_v3_site_qc_removed_sites_combined_with_deletion():
    """V3 edge case: Site QC site subsetting interacts cleanly with structural deletions and truth-free sets."""
    truth_pos = np.array([100, 200, 300, 400, 500, 600], dtype=np.int64)
    truth_alleles = np.tile(np.array([0, 1], dtype=np.int8), (1, 6, 1))
    # QC removed positions 200 (outside deletion) and 500 (inside deletion [350, 550)).
    kept_idx = np.array([0, 2, 3, 5], dtype=np.int64)
    final_pos = truth_pos[kept_idx]  # [100, 300, 400, 600]
    calls = truth_alleles[:, kept_idx].copy()
    # Deletion [350, 550) covers kept site 400 (and QC-removed site 500).
    # Phase break after kept index 1 (between 300 and 400), and site 600 is called hom 0|0 ->
    # so site 400 is the SOLE phased het in the second set!
    calls[0, 3] = [0, 0]
    structure = _deletion_structure(1, [(350, 550, np.array([[True, False]]))])
    truth = SimpleNamespace(positions=truth_pos, alleles=truth_alleles, structure=structure)
    product = _phase_product(("s0",), final_pos, calls, breaks_per_sample=[np.array([1], dtype=np.int64)])

    cols, groups = phase_scores(product, truth, ("s0",), None, contig="chr1")
    assert cols["site_qc_removed_sites"] == 2
    assert cols["structurally_absent_cells"] == 1  # only kept site 400, never QC-removed site 500
    assert cols["called_genotypes"] == 3  # sites 100, 300, 600 (400 excluded)
    assert cols["called_alleles"] == 6
    assert cols["phase_sets"] == 1
    assert cols["released_phase_sets"] == 2
    assert groups[0]["phase_set_spans_bp"] == [200]
    assert groups[0]["released_phase_set_spans_bp"] == [200, 0]


@pytest.mark.method_unit("ou36")
def test_v3_bit_identical_scored_metrics_and_called_alleles_vs_legacy_masked_calls():
    """V3 bit-identicality: every scored column, phase_set_spans_bp, and called_alleles matches legacy
    calls[mask] = -1 bit-for-bit, while released_phase_sets/spans match unmasked truth-free calls bit-for-bit."""
    rng = np.random.default_rng(44105)
    n_samples, n_sites = 6, 80
    names = tuple(f"s{i}" for i in range(n_samples))
    perm = rng.permutation(n_samples)
    product_names = tuple(names[i] for i in perm)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 1_000
    truth_alleles = rng.integers(0, 2, size=(n_samples, n_sites, 2), dtype=np.int8)

    # Generate realistic released calls in product sample order with genotype errors, switches, missing & partial calls.
    calls = truth_alleles[perm].copy()
    flip_mask = rng.random((n_samples, n_sites)) < 0.25
    calls[flip_mask] = calls[flip_mask][:, ::-1]
    err_mask = rng.random((n_samples, n_sites)) < 0.08
    calls[err_mask, 0] = 1 - calls[err_mask, 0]
    miss_both = rng.random((n_samples, n_sites)) < 0.06
    calls[miss_both] = -1
    miss_one = rng.random((n_samples, n_sites)) < 0.05
    calls[miss_one, 1] = -1

    component_ids = np.where(np.arange(n_sites) < 35, 0, np.where(np.arange(n_sites) < 40, -1, 1))
    frame_undetermined = np.where(rng.random((n_samples, n_sites)) < 0.1, 2, 0).astype(np.int8)
    breaks = [np.sort(rng.choice(np.arange(1, n_sites - 1), size=3, replace=False)) for _ in range(n_samples)]
    parent_counts = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)

    # Three overlapping polymorphic deletions across different samples and homologues.
    deletions = [
        (5_000, 18_000, rng.random((n_samples, 2)) < 0.45),
        (30_000, 52_000, rng.random((n_samples, 2)) < 0.35),
        (65_000, 81_000, rng.random((n_samples, 2)) < 0.50),
    ]
    structure = _deletion_structure(n_samples, deletions)
    absent = structure.absent(positions).any(axis=2)
    assert int(absent.sum()) > 0

    truth_with_del = SimpleNamespace(positions=positions, alleles=truth_alleles, structure=structure)
    truth_no_del = SimpleNamespace(positions=positions, alleles=truth_alleles, structure=None)

    product = _phase_product(product_names, positions, calls, component_ids, frame_undetermined, breaks)
    v3_cols, v3_groups = phase_scores(product, truth_with_del, names, parent_counts, contig="chr1")

    # Legacy reference: mutate a copy of calls by masking absent cells to -1, then score without structure.
    index = {name: row for row, name in enumerate(product_names)}
    order = np.asarray([index[name] for name in names], dtype=np.int64)
    legacy_mask = np.zeros(absent.shape, dtype=bool)
    legacy_mask[order] = absent
    legacy_calls = calls.copy()
    legacy_calls[legacy_mask] = -1
    legacy_product = _phase_product(product_names, positions, legacy_calls, component_ids, frame_undetermined, breaks)
    legacy_cols, legacy_groups = phase_scores(legacy_product, truth_no_del, names, parent_counts, contig="chr1")

    # Truth-free reference: score unmodified calls with no structure.
    unmasked_cols, unmasked_groups = phase_scores(product, truth_no_del, names, parent_counts, contig="chr1")

    scored_keys = (
        "total_alleles",
        "called_alleles",
        "called_fraction",
        "called_genotypes",
        "genotype_errors",
        "correct_true_heterozygotes",
        "phased_true_heterozygotes",
        "phase_sets",
        "set_aligned_errors",
        "switch_errors",
        "long_switches",
    )
    for key in scored_keys:
        # Exact integer equality (and identical numerator/denominator division for called_fraction).
        assert v3_cols[key] == legacy_cols[key], key
    assert v3_cols["structurally_absent_cells"] == int(absent.sum())
    assert v3_cols["released_phase_sets"] == unmasked_cols["released_phase_sets"]

    for v3_g, leg_g, unm_g in zip(v3_groups, legacy_groups, unmasked_groups, strict=True):
        assert v3_g["parent_group"] == leg_g["parent_group"] == unm_g["parent_group"]
        for key in SAMPLE_COLUMNS[:-1]:
            assert v3_g[key] == leg_g[key], (v3_g["parent_group"], key)
        assert v3_g["phase_set_spans_bp"] == leg_g["phase_set_spans_bp"]
        assert v3_g["released_phase_sets"] == unm_g["released_phase_sets"]
        assert v3_g["released_phase_set_spans_bp"] == unm_g["released_phase_set_spans_bp"]

    # Confirm _sample_phase keeps exactly 16 declared overloads and never compiles outside them.
    declared = set(_sample_phase.kernel_declaration.overloads)
    assert len(declared) == 16
    compiled = {tuple(sig) for sig in _sample_phase.signatures}
    assert compiled and compiled <= declared, compiled - declared

