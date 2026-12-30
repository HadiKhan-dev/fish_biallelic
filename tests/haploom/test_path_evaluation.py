"""Founder identity on the original truth grid, with and without release cuts."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from haploom import evaluation as ev
from haploom import path_store
from haploom.chromosome import Component, release
from haploom.resources import NodeBudget, _workload


def test_fixed_match_crosses_bins_but_not_a_release_cut(tmp_path):
    # A reversal after the first window is perfect under separate local
    # matches. One fixed assignment cannot label both sides correctly.
    truth = np.repeat(np.array([[0], [1]], np.int8), 240, axis=1)
    copies = np.full(truth.shape, 2, np.int32)
    retained = np.delete(np.arange(240), [35, 70, 171, 201])
    indices = np.flatnonzero(retained % 2 == 0)
    grid = retained[indices]
    cut = int(np.searchsorted(grid, 100))
    calls = truth[:, grid]
    calls[:, cut:] = truth[::-1, grid[cut:]]
    # The first marker at the right centre belongs to the preceding
    # assertion. A flag at its left centre must be excluded.
    flags = ((0, int(np.searchsorted(retained, 150))), (1, int(np.searchsorted(retained, 50))))
    comp = Component(indices=indices, blocks=np.array([0, 0]), starts=np.array([0, cut]),
                     paths=np.array([[0, 1], [1, 0]]), frequency=np.array([.5, .5]),
                     calls=calls, alt_probability=calls.astype(float), withheld=np.zeros_like(calls, np.uint8),
                     breaks=(int(indices[cut]),), alternatives=(), history=(), verified=False, identity_flags=flags)
    checkpoint = tmp_path/"assembly"/"one"/"assembled"
    with path_store.writing(checkpoint, "field", threads=2) as writer:
        writer.append(comp)
        writer.finish(release((comp,)))
    product = path_store.read(checkpoint, "field", threads=2)
    table = ev._window_truth_table(truth, copies)
    table["sources"] = np.array([2, 2, 2])
    node = NodeBudget.application(2, "2GiB")
    with _workload(node, 2, node.capacity, 10) as owner, ThreadPoolExecutor(2) as team:
        def measure(stage):
            units = ev._path_units(product, stage, retained)
            with owner.setup(workspace=1 << 20):
                return ev._evaluate_stage(owner, team, 1 << 20, "one", stage, units, lambda unit: unit,
                                          {"positions_bp": np.arange(240) + 1}, truth, copies,
                                          list().append, list().append, window_truth=table)

        joined = measure("assembly")
        split = measure("assembly_released")
    assert joined["one_to_one_called_allele_errors"] == 2*cut
    assert joined["segment_label_switches"] == 2
    assert joined["window_direct_wrong_multi"] == 2
    assert joined["window_flagged_wrong"] == 1 and joined["window_flagged_correct"] == 0
    assert split["one_to_one_called_allele_errors"] == split["window_direct_wrong"] == 0
    assert split["segment_label_switches"] == 0
    assert split["split_charged_segment_cost"] == joined["segment_cost"] == 2*ev.SWITCH_COST
    for report in (joined, split):
        assert report["truth_alleles"] == 480
        assert report["uncovered_markers"] == 240 - len(indices)
        assert report["multi_missing"] == 2 * (240 - len(indices))
        assert report["window_covered_pairs"] == 2
        assert report["window_eligible_pairs"] == 4
        assert report["window_direct_correct"] == 2
    assert node.snapshot().cpus == 0


def test_sets_retain_the_shared_tract_and_require_one_consistent_row():
    # The middle two windows tie for both candidates. Unique labels
    # bridge the gap. The full set remains uninterrupted for source 0.
    truth = np.zeros((2, 400), np.int8)
    truth[1, :100] = truth[1, 300:] = 1
    copies = np.ones_like(truth)
    wt = ev._window_truth_table(truth, copies)
    row = truth[:1]
    counts, sizes, unique, clean, sets = ev._score_unit_windows(
        row, np.arange(400), truth, wt, flags={0: [270]})
    assert counts["window_gap_correct_single"] == 1
    assert counts["window_flagged_correct"] == 1
    assert unique == {(0, 3)} and not clean
    assert sets == {(0, 1), (0, 2), (0, 3), (1, 2)}
    assert sizes == {1: 2, 2: 2}
    # Sizes are integer-valued. Their midpoint is exactly representable.
    assert ev._median_from_hist(sizes) == 1.5
    truth[1, 100:300] = 1
    copies[:, 100:300] = 0
    switch = row.copy()
    switch[:, 100:300] = 1
    wt = ev._window_truth_table(truth, copies)
    counts, _, unique, _, sets = ev._score_unit_windows(switch, np.arange(400), truth, wt)
    assert counts["window_direct_wrong_absent"] == 1
    assert counts["window_direct_wrong_single"] == 1
    assert not unique and not sets


@pytest.mark.parametrize("middle", [0, 1, -1])
def test_unique_coverage_checks_shared_middle_labels(middle):
    # The endpoints uniquely identify founder 0. A shared label in the
    # middle can include {0,3}, exclude 0 via {1,2}, or be missing.
    truth = np.repeat(np.array([[0, 0, 0], [1, 1, 1], [1, 1, 1], [1, 0, 1]], np.int8), 100, axis=1)
    table = ev._window_truth_table(truth, np.ones_like(truth))
    row = truth[:1].copy()
    row[:, 100:200] = middle
    counts, _, covered, clean, _ = ev._score_unit_windows(row, np.arange(300), truth, table)
    expected = set() if middle == 1 else {(0, 2)}
    assert covered == clean == expected
    assert counts["window_set_direct_wrong"] == (2 if middle == 1 else 0)
    # A flag can disqualify otherwise consistent evidence from clean coverage.
    _, _, marked, clean, _ = ev._score_unit_windows(row, np.arange(300), truth, table, flags={0: [110]})
    assert marked == expected and not clean


def test_label_requirements_and_partial_tail():
    truth = np.zeros((2, 216), np.int8)
    truth[1, :2] = truth[1, 100:103] = truth[1, 200:] = 1
    wt = ev._window_truth_table(truth, np.ones_like(truth))
    # Two distinguishing markers suffice to label a window, three are
    # needed for eligibility. The 16-marker tail contributes one pair.
    assert wt["eligible_total"] == 2
    row = truth[0].copy()
    row[120:125] = 1
    row[-1] = 1
    windows, labels = ev._labels(row, np.arange(216), truth)
    np.testing.assert_array_equal(windows, [0, 1, 2])
    assert labels[0].all() and not labels[1].any()
    row[125] = 1
    row[-1] = -1
    windows, _ = ev._labels(row, np.arange(216), truth)
    np.testing.assert_array_equal(windows, [0])


def test_source_diversity_uses_founder_mosaics_even_without_sampled_copies():
    # Two founder paths, then a sampled descendant which must not change
    # source diversity. The short source 99 has no marker on its interval.
    data = dict(positions_bp=np.arange(1, 221), founder_count=1, source_offsets=np.array([0, 5, 7, 8]),
                source_start_bp=np.array([1., 50., 136., 180.1, 180.2, 1., 101., 1.]),
                source_copy=np.array([10, 11, 12, 99, 12, 10, 12, 20]))
    np.testing.assert_array_equal(ev._source_diversity(data), [2, 2, 1])
    truth = np.zeros((2, 220), np.int8)
    truth[1, :200] = 1
    table = ev._window_truth_table(truth, np.zeros_like(truth))
    np.testing.assert_array_equal(table["sequences"], [2, 2, 1])
    assert table["eligible_total"] == table["set_eligible_total"] == 0


@pytest.mark.parametrize("gap", [3, 4])
def test_abstention_charges_truth_pairs_only_through_three_windows(gap):
    truth = np.zeros((1, (gap+1)*100), np.int8)
    copies = np.zeros_like(truth)
    copies[:, :100] = copies[:, -100:] = 1
    wt = ev._window_truth_table(truth, copies)
    row = truth.copy()
    row[:, 100:-100] = -1
    counts, _, covered, _, sets = ev._score_unit_windows(row, np.arange(row.size), truth, wt)
    assert counts["window_gap_correct"] == 1
    assert len(covered) == len(sets) == wt["eligible_total"] == int(gap == 3)
