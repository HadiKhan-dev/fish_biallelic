"""Known-truth evaluation of continuity, phase, pedigree and called crossover intervals."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.pedigree import PedigreeCalls
from haplotype_reconstruction.contracts.recombination import Recombination, RecombinationSummary
from haplotype_reconstruction.evaluation.evaluate import map_counts, pedigree_counts
from haplotype_reconstruction.evaluation.identity import identity_counts
from haplotype_reconstruction.evaluation.metrics import SAMPLE_COLUMNS, n50, released_phase_counts
from haplotype_reconstruction.evaluation.parameters import IDENTITY_WINDOW_MARKERS
from haplotype_reconstruction.science.recombination.map import aggregate_map
from haplotype_reconstruction.simulation.pedigree import PedigreeTable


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
    assert pedigree_counts(order, calls, truth, names) == dict(
        exact_configurations=3, correct_parent_states=4,
        expected_states=dict(zero_observed_parents=3, one_observed_parent=1, two_observed_parents=1),
        true_edges=3, correct_edges=2, extra_edges=1, missing_edges=1,
    )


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
