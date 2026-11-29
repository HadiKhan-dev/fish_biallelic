"""OU32: founder panel metrics — nearest-founder, one-to-one, truth-to-panel, represented/absent (docs/methods/evaluation.md#ou32).

Separation of nearest-founder errors from one-to-one assignment under error-plus-missing cost, handling of duplicate
predicted rows, unmatched predicted rows (K > F), unmatched truth founders (K < F), uncovered markers, content-ordered
row-permutation invariance under ties, agreement with an independent reference over fixed seeds, refusal paths, and
K-scaling up to K = 30.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.evaluation.founders import evaluate_founders

pytestmark = pytest.mark.method_unit("ou32")


def _reference_evaluate_founders(panels, positions, truth, represented):
    """Independent pure-NumPy reference for OU32 component and summary counts."""
    f_count, l_total = truth.shape
    covered = np.zeros(l_total, dtype=bool)
    comp_rows = []
    for sites, calls in panels:
        idx = np.searchsorted(positions, sites)
        covered[idx] = True
        k_count, l_comp = calls.shape
        t_sub = truth[:, idx]
        r_sub = represented[:, idx]
        missing = (calls < 0).sum(axis=1)
        called = l_comp - missing
        errors = np.zeros((k_count, f_count), dtype=np.int64)
        rep_called = np.zeros((k_count, f_count), dtype=np.int64)
        rep_errors = np.zeros((k_count, f_count), dtype=np.int64)
        rep_missing = np.zeros((k_count, f_count), dtype=np.int64)
        for r in range(k_count):
            c_mask = calls[r] >= 0
            for f in range(f_count):
                err = c_mask & (calls[r] != t_sub[f])
                errors[r, f] = int(err.sum())
                rep_called[r, f] = int((c_mask & r_sub[f]).sum())
                rep_errors[r, f] = int((err & r_sub[f]).sum())
                rep_missing[r, f] = int((~c_mask & r_sub[f]).sum())
        order = np.asarray(sorted(range(k_count), key=lambda row: calls[row].tobytes()), dtype=np.int64)
        pred_ord, actual = linear_sum_assignment((errors + missing[:, None])[order])
        pred = order[pred_ord]
        by_row = np.argsort(pred, kind="stable")
        pred, actual = pred[by_row], actual[by_row]
        nearest_err = int(errors.min(axis=1).sum()) if k_count else 0
        o2o_err = int(errors[pred, actual].sum())
        matched_called = int(called[pred].sum())
        rep_totals = r_sub.sum(axis=1)
        rep_c = int(rep_called[pred, actual].sum())
        rep_e = int(rep_errors[pred, actual].sum())
        rep_m = int(rep_missing[pred, actual].sum() + rep_totals.sum() - rep_totals[actual].sum())
        tot_m = int(missing[pred].sum() + (f_count - len(actual)) * l_comp)
        comp_rows.append(
            dict(
                called_alleles=int(called.sum()),
                missing_alleles=int(missing.sum()),
                called_allele_errors=nearest_err,
                one_to_one_called_allele_errors=o2o_err,
                matched_called_alleles=matched_called,
                unmatched_founder_rows=k_count - len(pred),
                unmatched_truth_founders=f_count - len(actual),
                unmatched_called_alleles=int(called.sum() - matched_called),
                truth_to_panel_errors_missing=o2o_err + tot_m,
                represented_matched_called_alleles=rep_c,
                represented_matched_called_errors=rep_e,
                absent_matched_called_alleles=matched_called - rep_c,
                absent_matched_called_errors=o2o_err - rep_e,
                represented_truth_to_panel_errors_missing=rep_e + rep_m,
                absent_truth_to_panel_errors_missing=(o2o_err - rep_e) + (tot_m - rep_m),
            )
        )
    summary = {key: sum(r[key] for r in comp_rows) for key in comp_rows[0]} if comp_rows else {}
    if comp_rows:
        uncovered = ~covered
        summary["truth_to_panel_errors_missing"] += f_count * int(uncovered.sum())
        summary["represented_truth_to_panel_errors_missing"] += int(represented[:, uncovered].sum())
        summary["absent_truth_to_panel_errors_missing"] += int((~represented[:, uncovered]).sum())
    return summary, comp_rows


def test_duplicate_predicted_rows_score_zero_nearest_but_fail_one_to_one():
    # F = 3 founders over L = 10 markers. Predicted panel duplicates founder 0 twice and misses founder 2.
    positions = np.arange(10, 110, 10, dtype=np.int64)
    truth = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # F0
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],  # F1
            [0, 0, 0, 1, 1, 1, 1, 1, 1, 1],  # F2 (Hamming dist 7 from F0, 8 from F1)
        ],
        dtype=np.int8,
    )
    panel = np.vstack([truth[0], truth[0], truth[1]])  # K = 3, duplicate F0, F2 absent
    represented = np.ones_like(truth, dtype=bool)

    summary, comps, matches = evaluate_founders([(positions, panel)], positions, truth, represented, contig="c1", stage="s")
    assert summary["called_allele_errors"] == 0  # every predicted row matches some truth founder perfectly
    assert summary["called_errors_per_million"] == 0.0
    # One-to-one must assign one copy of F0 to F2 -> 7 errors.
    assert summary["one_to_one_called_allele_errors"] == 7
    assert summary["matched_called_alleles"] == 30
    assert summary["truth_to_panel_errors_missing"] == 7
    np.testing.assert_allclose(
        summary["one_to_one_errors_per_million"], 1e6 * 7 / 30, rtol=1e-9, atol=0.0  # exact ratio
    )
    assert len(comps) == 1
    assert [m["predicted_row"] for m in matches] == [0, 1, 2]
    assert [m["founder_key"] for m in matches] == ["0", "1", "2"]


def test_one_to_one_uses_error_plus_missing_cost_not_errors_alone():
    # F = 2 founders over L = 10 markers; K = 3 predicted rows:
    # row 0: matches F0 with 1 error and 0 missing (cost = 1)
    # row 1: matches F0 with 0 errors and 5 missing (cost = 5)
    # row 2: matches F1 with 0 errors and 0 missing (cost = 0)
    # Error-plus-missing cost MUST match row 0 -> F0 and leave row 1 unmatched.
    positions = np.arange(10, 110, 10, dtype=np.int64)
    truth = np.array([[0] * 10, [1] * 10], dtype=np.int8)
    panel = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],     # row 0: 1 err, 0 miss -> cost 1
            [0, 0, 0, 0, 0, -1, -1, -1, -1, -1],  # row 1: 0 err, 5 miss -> cost 5
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],     # row 2: 0 err, 0 miss -> cost 0
        ],
        dtype=np.int8,
    )
    represented = np.ones_like(truth, dtype=bool)

    summary, _, matches = evaluate_founders([(positions, panel)], positions, truth, represented, contig="c1", stage="s")
    matched_pairs = [(m["predicted_row"], m["truth_founder"]) for m in matches]
    assert matched_pairs == [(0, 0), (2, 1)]
    assert summary["unmatched_founder_rows"] == 1
    assert summary["unmatched_truth_founders"] == 0
    assert summary["unmatched_called_alleles"] == 5
    assert summary["matched_called_alleles"] == 20
    assert summary["one_to_one_called_allele_errors"] == 1
    assert summary["truth_to_panel_errors_missing"] == 1


def test_unmatched_truth_founders_and_uncovered_markers_charge_missing_by_representation():
    # F = 3 founders, L = 10 markers, panel covers only first 6 markers with K = 2 rows (F0 exact, F1 exact).
    # Unmatched truth founder F2 has 6 markers in the component + 4 uncovered markers; F0 & F1 each have 4 uncovered.
    positions = np.arange(10, 110, 10, dtype=np.int64)
    truth = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        ],
        dtype=np.int8,
    )
    represented = np.zeros_like(truth, dtype=bool)
    represented[0, :8] = True   # 6 in component + 2 uncovered
    represented[1, :4] = True   # 4 in component + 0 uncovered
    represented[2, 2:9] = True  # 4 in component (unmatched) + 3 uncovered

    panel_pos = positions[:6]
    panel_calls = truth[:2, :6].copy()
    panel_calls[0, 0] = -1  # 1 represented missing allele on matched row 0
    panel_calls[1, 5] = -1  # 1 absent missing allele on matched row 1

    summary, comps, _ = evaluate_founders([(panel_pos, panel_calls)], positions, truth, represented, contig="c1", stage="s")
    assert summary["reconstructed_markers"] == 6
    assert summary["uncovered_markers"] == 4
    assert summary["unmatched_truth_founders"] == 1
    assert summary["unmatched_founder_rows"] == 0
    # Component missing = 2 (uncalled on matched rows) + 6 (unmatched F2) = 8; uncovered = 3 * 4 = 12 -> total 20.
    assert comps[0]["truth_to_panel_errors_missing"] == 8
    assert summary["truth_to_panel_errors_missing"] == 20
    # Represented missing = 1 (F0 site 0) + 4 (unmatched F2 in comp) + (2 + 0 + 3) uncovered = 10.
    assert summary["represented_truth_to_panel_errors_missing"] == 10
    # Absent missing = 1 (F1 site 5) + 2 (unmatched F2 in comp) + (2 + 4 + 1) uncovered = 10.
    assert summary["absent_truth_to_panel_errors_missing"] == 10
    # Conservation identities.
    assert summary["represented_truth_alleles"] + summary["absent_truth_alleles"] == summary["truth_alleles"]
    assert (
        summary["represented_truth_to_panel_errors_missing"] + summary["absent_truth_to_panel_errors_missing"]
        == summary["truth_to_panel_errors_missing"]
    )
    assert (
        summary["represented_matched_called_alleles"] + summary["absent_matched_called_alleles"]
        == summary["matched_called_alleles"]
    )
    assert (
        summary["represented_matched_called_errors"] + summary["absent_matched_called_errors"]
        == summary["one_to_one_called_allele_errors"]
    )


def test_row_permutation_invariance_under_exact_assignment_ties(rng):
    # Construct a panel with exact optimal assignment ties (symmetric distances + asymmetric representation).
    positions = np.arange(1, 21, dtype=np.int64) * 100
    truth = np.array(
        [
            [0] * 10 + [0] * 10,
            [1] * 10 + [1] * 10,
            [0] * 10 + [1] * 10,
            [1] * 10 + [0] * 10,
        ],
        dtype=np.int8,
    )
    # Two rows have equal cost to F0 and F2; another pair has equal cost to F1 and F3.
    base_panel = np.array(
        [
            [0] * 5 + [1] * 5 + [0] * 5 + [1] * 5,
            [0] * 5 + [1] * 5 + [1] * 5 + [0] * 5,
            [1] * 5 + [0] * 5 + [0] * 5 + [1] * 5,
            [1] * 5 + [0] * 5 + [1] * 5 + [0] * 5,
        ],
        dtype=np.int8,
    )
    represented = rng.random(truth.shape) < 0.6
    ref_summary, ref_comps, _ = evaluate_founders(
        [(positions, base_panel)], positions, truth, represented, contig="c1", stage="s"
    )
    for _ in range(8):
        perm = rng.permutation(len(base_panel))
        summary, comps, matches = evaluate_founders(
            [(positions, base_panel[perm])], positions, truth, represented, contig="c1", stage="s"
        )
        assert summary == ref_summary
        assert comps == ref_comps
        assert [m["predicted_row"] for m in matches] == sorted(m["predicted_row"] for m in matches)


def test_agreement_with_independent_reference_over_fixed_seeds(rng):
    for _ in range(5):
        f_count = int(rng.integers(2, 6))
        l_total = int(rng.integers(30, 50))
        positions = np.arange(1, l_total + 1, dtype=np.int64) * 50
        truth = rng.integers(0, 2, size=(f_count, l_total), dtype=np.int8)
        represented = rng.random((f_count, l_total)) < 0.7
        # Two disjoint components leaving some uncovered markers between and after them.
        c1_idx = np.arange(0, 12)
        c2_idx = np.arange(16, 28)
        panels = []
        for idx in (c1_idx, c2_idx):
            k_count = int(rng.integers(1, f_count + 3))
            calls = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(k_count, len(idx)), p=[0.2, 0.4, 0.4])
            panels.append((positions[idx], calls))

        summary, comps, _ = evaluate_founders(panels, positions, truth, represented, contig="c1", stage="s")
        ref_summary, ref_comps = _reference_evaluate_founders(panels, positions, truth, represented)
        for key, val in ref_summary.items():
            assert summary[key] == val, f"summary mismatch on {key}"
        for got_c, ref_c in zip(comps, ref_comps, strict=True):
            for key, val in ref_c.items():
                assert got_c[key] == val, f"component mismatch on {key}"


def test_empty_panels_and_all_missing_calls():
    positions = np.arange(10, 60, 10, dtype=np.int64)
    truth = np.array([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1]], dtype=np.int8)
    represented = np.array([[True, True, False, False, False], [True, False, True, False, False]])

    summary, comps, matches = evaluate_founders([], positions, truth, represented, contig="c1", stage="s")
    assert summary["components"] == 0
    assert summary["reconstructed_markers"] == 0
    assert summary["uncovered_markers"] == 5
    assert summary["min_founder_rows"] == 0 and summary["max_founder_rows"] == 0
    assert summary["truth_to_panel_errors_missing"] == 10
    assert summary["represented_truth_to_panel_errors_missing"] == 4
    assert summary["absent_truth_to_panel_errors_missing"] == 6
    assert summary["called_errors_per_million"] is None
    assert summary["one_to_one_errors_per_million"] is None
    assert comps == [] and matches == []

    # All-missing panel gives None for per-million rates.
    all_miss = np.full((2, 5), -1, dtype=np.int8)
    s2, _, _ = evaluate_founders([(positions, all_miss)], positions, truth, represented, contig="c1", stage="s")
    assert s2["called_alleles"] == 0 and s2["missing_alleles"] == 10
    assert s2["called_errors_per_million"] is None
    assert s2["one_to_one_errors_per_million"] is None


def test_refused_invalid_inputs():
    positions = np.array([10, 20, 30, 40], dtype=np.int64)
    truth = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int8)
    rep = np.ones_like(truth, dtype=bool)
    panel = (positions[:2], np.zeros((2, 2), dtype=np.int8))

    with pytest.raises(InputError):
        evaluate_founders([], positions, np.empty((0, 4), dtype=np.int8), np.empty((0, 4), dtype=bool), contig="c", stage="s")
    with pytest.raises(InputError):
        bad_truth = truth.copy()
        bad_truth[0, 0] = -1
        evaluate_founders([panel], positions, bad_truth, rep, contig="c", stage="s")
    with pytest.raises(InputError):
        evaluate_founders([panel], positions, truth, np.ones((1, 4), dtype=bool), contig="c", stage="s")
    with pytest.raises(InputError):
        evaluate_founders([(positions[:2], np.full((2, 2), 2, dtype=np.int8))], positions, truth, rep, contig="c", stage="s")
    with pytest.raises(InputError):
        evaluate_founders([(positions[:2], np.zeros((2, 3), dtype=np.int8))], positions, truth, rep, contig="c", stage="s")
    with pytest.raises(InputError):
        evaluate_founders([(np.array([10, 99], np.int64), np.zeros((2, 2), np.int8))], positions, truth, rep, contig="c", stage="s")
    with pytest.raises(InputError):
        # Overlapping components refused.
        evaluate_founders([panel, (positions[1:3], np.zeros((2, 2), np.int8))], positions, truth, rep, contig="c", stage="s")


@pytest.mark.parametrize("k_founders", [2, 8, 30])
def test_founder_evaluation_scales_cleanly_to_k30(k_founders, rng):
    l_sites = 60
    positions = np.arange(1, l_sites + 1, dtype=np.int64) * 100
    truth = rng.integers(0, 2, size=(k_founders, l_sites), dtype=np.int8)
    perm = rng.permutation(k_founders)
    represented = np.ones((k_founders, l_sites), dtype=bool)
    summary, _, matches = evaluate_founders(
        [(positions, truth[perm])], positions, truth, represented, contig="c1", stage="s"
    )
    assert summary["one_to_one_called_allele_errors"] == 0
    assert summary["unmatched_truth_founders"] == 0
    assert summary["unmatched_founder_rows"] == 0
    assert len(matches) == k_founders
