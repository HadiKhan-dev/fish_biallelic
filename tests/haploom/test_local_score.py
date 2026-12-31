"""Exact tiny oracles for post-fit local founder evaluation."""

from itertools import permutations

import numpy as np
import pytest

from haploom.local_score import COUNTS, MATCH_FIELDS, SWITCH_COST, score_block, stratum_totals


def _all(calls, truth, copies):
    # Explicitly construct every predicted-on-truth table. Used only up
    # to four rows, independent of the assignment and cycle algorithm.
    r, f = len(calls), len(truth)
    alternatives = []
    for assignment in permutations(range(max(r, f))):
        table = np.full(truth.shape, -1)
        for row, label in enumerate(assignment[:r]):
            if label < f:
                table[label] = calls[row]
        loss = table != truth
        wrong = loss & (table >= 0)
        ranking = (loss.sum(), -(table >= 0).sum(), -loss[copies > 0].sum(),
                   -loss[copies == 1].sum(), -wrong[copies > 0].sum(), -wrong[copies == 1].sum())
        alternatives.append((ranking, assignment, table))
    key, _, table = min(alternatives, key=lambda item: item[0])
    return table, [match for score, match, _ in alternatives if score[0] == key[0]]


def test_integer_assignment_and_complete_optimal_edge_sets():
    rng = np.random.default_rng(60551)
    for r, f in ((1, 2), (3, 2), (3, 3), (3, 4), (4, 1), (4, 3)):
        for _ in range(8):
            truth = rng.integers(0, 2, (f, 5))
            calls = rng.integers(-1, 2, (r, 5))
            copies = rng.integers(0, 5, truth.shape)
            expected, optima = _all(calls, truth, copies)
            summary, matches = score_block(calls, truth, copies)
            assert tuple(summary) == COUNTS
            assert all(type(x) is int for x in summary.values())
            assert len(matches) == max(r, f)
            assert all(tuple(m) == MATCH_FIELDS for m in matches)
            assert summary["truth_to_panel_errors_missing"] == (expected != truth).sum()
            assert summary["matched_called_alleles"] == (expected >= 0).sum()
            assert summary["called_allele_errors"] == sum(
                min(np.count_nonzero((x >= 0) & (x != truth_row)) for truth_row in truth) for x in calls)
            for key, mask in (("represented", copies > 0), ("single", copies == 1),
                              ("multi", copies >= 2), ("absent", copies == 0)):
                assert summary[key+"_truth_alleles"] == mask.sum()
                assert summary[key+"_correct"] == np.sum(mask & (expected == truth))
                assert summary[key+"_wrong"] == np.sum(mask & (expected != truth) & (expected >= 0))
                assert summary[key+"_missing"] == np.sum(mask & (expected == -1))
            for m in matches:
                i, j = m["predicted_row"], m["truth_founder"]
                labels = {a[i] for a in optima} if i is not None else set()
                inputs = {a.index(j) for a in optima} if j is not None else set()
                assert m["possible_founders"] == tuple(sorted(x for x in labels if x < f))
                assert m["possible_rows"] == tuple(sorted(x for x in inputs if x < r))
                assert m["may_be_unmatched"] == (any(x >= f for x in labels) or any(x >= r for x in inputs))
                if i is not None and j is not None:
                    assert j in labels and i in inputs


def test_duplicate_can_have_perfect_nearest_score_but_misidentify_a_founder():
    truth = np.array([[0, 0, 0], [0, 0, 1]])
    calls = truth[[0, 0]]
    counts, rows = score_block(calls, truth, np.ones_like(truth))
    assert counts["called_allele_errors"] == 0
    assert counts["one_to_one_called_allele_errors"] == 1
    assert counts["ambiguous_truth_founders"] == counts["ambiguous_founder_rows"] == 2
    assert all(row["nearest_founders"] == (0,) and row["possible_founders"] == (0, 1) for row in rows)


def test_withheld_cost_and_unmatched_predictions():
    truth = np.array([[0] * 8, [1] * 8])
    calls = np.array([[1]+[0]*7, [0]*3+[-1]*5, [1]*8])
    summary, rows = score_block(calls, truth, np.full_like(truth, 2))
    assert [r["truth_founder"] for r in rows] == [0, None, 1]
    assert summary["unmatched_called_alleles"] == 3
    assert summary["matched_called_alleles"] == 16
    assert summary["truth_to_panel_errors_missing"] == 1
    assert rows[1]["nearest_errors"] == 0 and rows[1]["errors"] is None
    assert rows[1]["possible_founders"] == ()


def test_distinct_transmitted_words_count_repeats_even_when_the_count_is_right():
    # Two names encode one local word and the last founder was never
    # transmitted here. One of three distinct words has no matching row.
    truth = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1],
                      [0, 0, 1, 1], [1, 1, 0, 0]])
    copies = np.ones_like(truth)
    copies[-1] = 0
    calls = truth[[0, 1, 2]]
    result, _ = score_block(calls, truth, copies)
    assert result["distinct_transmitted_sequences"] == 3
    assert result["row_count_deficit"] == result["excess_row_count"] == 0
    assert result["strong_sequence_matches"] == result["recovered_sequences"] == 2
    assert result["sequences_without_strong_match"] == result["rows_without_strong_match"] == 1
    assert result["repeated_sequence_rows"] == result["missed_sequences"] == 1
    assert result["empty_sequence_rows"] == result["tied_sequence_rows"] == 0
    copies[:] = 0
    unavailable, _ = score_block(calls, truth, copies)
    assert unavailable["rows_without_transmitted_target"] == 3
    assert unavailable["distinct_transmitted_sequences"] == unavailable["recovered_sequences"] == 0


def test_distinct_targets_separate_ties_empty_rows_and_insufficient_coverage():
    truth = np.zeros((3, 100), np.int8)
    truth[1, 50:] = 1
    truth[2] = 1
    calls = np.array([truth[0], truth[0], truth[1], truth[2], truth[0]])
    calls[0, 50:] = -1                      # Two equally near words.
    calls[1, :10] = -1                      # Exactly 90% coverage.
    calls[2, :11] = -1                      # Unique with 89% coverage.
    calls[3, 8] = 0                         # Exactly 1% wrong.
    calls[4] = -1
    result, _ = score_block(calls, truth, np.ones_like(truth))
    assert result["recovered_sequences"] == 3
    assert result["tied_sequence_rows"] == result["empty_sequence_rows"] == 1
    assert result["unassigned_sequence_rows"] == result["excess_row_count"] == 2
    assert result["strong_sequence_matches"] == 2
    assert result["sequences_without_strong_match"] == 1 and result["rows_without_strong_match"] == 3


def test_relabelling_allele_exchange_and_tied_strata():
    truth = np.array([[1, 0, 0, 0], [1, 1, 0, 1], [1, 1, 1, 0]])
    calls = np.array([[1, -1, 0, 1], [1, 1, -1, 0], [1, 1, -1, 0], [0, 0, 0, 1]])
    copies = np.array([[2, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 1]])
    expected, _ = score_block(calls, truth, copies)
    flip = np.array([True, False, True, True])
    coded = np.where(calls < 0, -1, calls ^ flip)
    for order in permutations(range(3)):
        index = list(order)
        observed, _ = score_block(coded[::-1], (truth ^ flip)[index], copies[index])
        assert expected == observed


def test_uncovered_and_withheld_are_missing_in_each_copy_stratum():
    counts = np.array([[2, 0, 1], [0, 0, 4], [1, 1, 0]])
    truth = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 0]])
    all_missing = stratum_totals(counts)
    assert all_missing["absent_missing"] == 4 and all_missing["single_missing"] == 3
    assert all_missing["multi_missing"] == 2 and all_missing["represented_missing"] == 5
    for r in (0, 2):
        empty, rows = score_block(np.full((r,3),-1), truth, counts)
        assert empty["unmatched_truth_founders"] == 3-r
        assert empty["missing_alleles"] == r*3
        assert all(empty[k] == v for k, v in all_missing.items())
        assert sum(row["missing"] for row in rows) == truth.size
        assert sum(row["predicted_row"] is None for row in rows) == 3-r
    zero, _ = score_block(np.empty((0, 0), int), truth[:, :0], counts[:, :0])
    assert zero["truth_alleles"] == zero["called_alleles"] == 0



def test_segment_cost_and_folded_boundary_charge():
    assert SWITCH_COST == 20
    truth = np.repeat([[0], [1]], 160, axis=1)
    calls = np.array([[0]*50 + [1]*60 + [0]*50])
    whole, rows = score_block(calls, truth, np.ones_like(truth))
    assert whole["called_allele_errors"] == whole["chimeric_segment_charges"] == 60
    assert rows[0]["segment_label_switches"] == 2
    assert whole["segment_allele_errors"] == 0 and whole["segment_cost"] == 40
    for cut in (12, 50, 75):
        parts = [score_block(calls[:, s], truth[:, s], np.ones_like(truth[:, s]))[0]
                 for s in (slice(None, cut), slice(cut, None))]
        assert sum(x["segment_cost"] for x in parts)+SWITCH_COST >= whole["segment_cost"]


def test_one_switch_vs_all_cuts_including_a_cost_tie_and_missing_span():
    # For this width a constant label always costs at most 29 errors.
    # Two or more switches cost at least 40. Enumerate every remaining path.
    for width in (19, 20, 21, 24):
        calls = np.array([[0]*27 + [-1]*5 + [1]*width])
        labels = np.repeat([[0], [1]], calls.size, axis=1)
        candidates = []
        for first in (0,1):
            for cut in range(1,calls.size+1):
                changes = int(cut < calls.size)
                track = np.where(np.arange(calls.size)<cut, first, 1-first)
                mismatches = int(np.sum((calls >= 0) & (calls != track)))
                candidates.append((mismatches + 20*changes, changes, mismatches))
        best = min(candidates)
        for truth in (labels,labels[::-1]):
            summary, _ = score_block(calls, truth, np.ones_like(truth))
            assert (summary["segment_cost"], summary["segment_label_switches"],
                    summary["segment_allele_errors"]) == best


def test_complete_ambiguity_at_thirty_rows_and_one_missing_label():
    truth = np.zeros((30, 60), np.int8)
    summary, rows = score_block(truth[:-1], truth, np.ones_like(truth))
    assert summary["ambiguous_truth_founders"] == 30
    assert summary["ambiguous_founder_rows"] == 29
    assert summary["truth_to_panel_errors_missing"] == 60
    assert all(len(row["possible_rows"]) == 29 and row["may_be_unmatched"] for row in rows)
    assert all(len(row["possible_founders"]) == 30 for row in rows[:-1])


def test_score_block_rejects_missing_truth_or_misaligned_markers():
    rows = np.ones((2, 4), dtype=np.int8)
    with pytest.raises(ValueError):
        score_block(rows, -rows, rows)
    with pytest.raises(ValueError):
        score_block(rows*2, rows, rows)
    with pytest.raises(ValueError):
        score_block(rows[:, :3], rows, rows)
    with pytest.raises(ValueError):
        score_block(rows, rows, -rows)
    with pytest.raises(ValueError):
        score_block(rows, rows, rows[:, :2])
