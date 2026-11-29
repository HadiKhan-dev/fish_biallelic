"""OU33: segment-wise founder score and split-charged cost (docs/methods/evaluation.md#ou33).

Minimum-cost truth-founder Viterbi path with mismatch + SEGMENT_SWITCH_COST charges, exact tie policies (keep current
label on equal stay/switch cost; pick first terminal minimum), uncalled-site neutrality, split-charged cost
monotonicity under arbitrary component cuts, and agreement with an independent Viterbi reference over fixed seeds.
"""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.evaluation.founders import evaluate_founders
from haplotype_reconstruction.evaluation.parameters import SEGMENT_SWITCH_COST

pytestmark = pytest.mark.method_unit("ou33")


def _reference_viterbi_row(calls_row, truth_sub, switch_cost=SEGMENT_SWITCH_COST):
    """Independent plain-Python/NumPy Viterbi reference implementing the documented OU33 recurrence and ties."""
    f_count, sites = truth_sub.shape
    cost = np.zeros(f_count, dtype=np.float64)
    back = np.empty((sites, f_count), dtype=np.int64)
    for s in range(sites):
        best = int(np.argmin(cost))  # first minimum
        following = np.empty(f_count, dtype=np.float64)
        for f in range(f_count):
            move = cost[best] + switch_cost
            if move < cost[f]:
                following[f] = move
                back[s, f] = best
            else:
                following[f] = cost[f]
                back[s, f] = f
            if calls_row[s] >= 0 and calls_row[s] != truth_sub[f, s]:
                following[f] += 1.0
        cost = following
    founder = int(np.argmin(cost))  # first terminal minimum
    errors = switches = 0
    for s in range(sites - 1, -1, -1):
        if calls_row[s] >= 0 and calls_row[s] != truth_sub[founder, s]:
            errors += 1
        prev = int(back[s, founder])
        if s > 0 and prev != founder:
            switches += 1
        founder = prev
    return errors, switches


def test_chimeric_row_switches_above_switch_cost_and_stays_below():
    switch_cost = int(SEGMENT_SWITCH_COST)
    assert switch_cost == 20
    # Two orthogonal founders (all 0 vs all 1).
    # Case 1: 30 markers of F0 then 25 (> 20) markers of F1 -> switch once, 0 segment errors.
    n1 = 55
    pos1 = np.arange(1, n1 + 1, dtype=np.int64) * 10
    truth1 = np.vstack([np.zeros(n1, np.int8), np.ones(n1, np.int8)])
    row1 = np.r_[np.zeros(30, np.int8), np.ones(25, np.int8)][None, :]
    s1, _, _ = evaluate_founders([(pos1, row1)], pos1, truth1, np.ones_like(truth1, bool), contig="c", stage="s")
    assert s1["called_allele_errors"] == 25
    assert s1["segment_label_switches"] == 1
    assert s1["segment_allele_errors"] == 0
    assert s1["chimeric_segment_charges"] == 25
    assert s1["split_charged_segment_cost"] == switch_cost

    # Case 2: 30 markers of F0 then 19 (< 20) markers of F1 -> stay on F0, 19 segment errors, 0 switches.
    n2 = 49
    pos2 = np.arange(1, n2 + 1, dtype=np.int64) * 10
    truth2 = np.vstack([np.zeros(n2, np.int8), np.ones(n2, np.int8)])
    row2 = np.r_[np.zeros(30, np.int8), np.ones(19, np.int8)][None, :]
    s2, _, _ = evaluate_founders([(pos2, row2)], pos2, truth2, np.ones_like(truth2, bool), contig="c", stage="s")
    assert s2["called_allele_errors"] == 19
    assert s2["segment_label_switches"] == 0
    assert s2["segment_allele_errors"] == 19
    assert s2["chimeric_segment_charges"] == 0
    assert s2["split_charged_segment_cost"] == 19


def test_exact_tie_policies_keep_current_label_and_choose_first_terminal_minimum():
    sc = int(SEGMENT_SWITCH_COST)
    # 1. Equal stay/switch transition cost inside DP:
    #    Prefix of length == sc matching F0, suffix of length sc + 5 matching F1.
    #    At site sc: cost[0] = 0, cost[1] = sc, so move = cost[0] + sc == cost[1].
    #    Staying on F1 ties switching from F0 -> MUST stay on F1 -> 0 switches, sc segment errors!
    #    With prefix of length sc + 1, move = sc < sc + 1 -> MUST switch from F0 -> 1 switch, 0 segment errors!
    for prefix_len, exp_switches, exp_errors in ((sc, 0, sc), (sc + 1, 1, 0)):
        n = prefix_len + sc + 5
        pos = np.arange(1, n + 1, dtype=np.int64) * 10
        truth = np.vstack([np.zeros(n, np.int8), np.ones(n, np.int8)])
        row = np.r_[np.zeros(prefix_len, np.int8), np.ones(sc + 5, np.int8)][None, :]
        summary, _, _ = evaluate_founders([(pos, row)], pos, truth, np.ones_like(truth, bool), contig="c", stage="s")
        assert summary["segment_label_switches"] == exp_switches
        assert summary["segment_allele_errors"] == exp_errors

    # 2. First terminal minimum tie:
    #    Prefix of sc + 10 matching founder A, suffix of exact length sc matching founder B.
    #    Terminal costs: cost[A] == sc (stayed on A), cost[B] == sc (switched A -> B).
    #    When A is founder 0 and B is founder 1: picks founder 0 -> 0 switches, sc errors.
    #    When A is founder 1 and B is founder 0: picks founder 0 -> 1 switch, 0 errors.
    n = 2 * sc + 10
    pos = np.arange(1, n + 1, dtype=np.int64) * 10
    row = np.r_[np.zeros(sc + 10, np.int8), np.ones(sc, np.int8)][None, :]
    truth_a0 = np.vstack([np.zeros(n, np.int8), np.ones(n, np.int8)])
    truth_a1 = np.vstack([np.ones(n, np.int8), np.zeros(n, np.int8)])
    s_a0, _, _ = evaluate_founders([(pos, row)], pos, truth_a0, np.ones_like(truth_a0, bool), contig="c", stage="s")
    s_a1, _, _ = evaluate_founders([(pos, row)], pos, truth_a1, np.ones_like(truth_a1, bool), contig="c", stage="s")
    assert (s_a0["segment_label_switches"], s_a0["segment_allele_errors"]) == (0, sc)
    assert (s_a1["segment_label_switches"], s_a1["segment_allele_errors"]) == (1, 0)


def test_uncalled_sites_incur_no_mismatch_or_switch():
    n = 70
    pos = np.arange(1, n + 1, dtype=np.int64) * 10
    truth = np.vstack([np.zeros(n, np.int8), np.ones(n, np.int8)])
    row = np.zeros((1, n), dtype=np.int8)
    row[0, 15:45] = -1  # 30 missing markers inside a pure F0 row
    summary, _, _ = evaluate_founders([(pos, row)], pos, truth, np.ones_like(truth, bool), contig="c", stage="s")
    assert summary["segment_allele_errors"] == 0
    assert summary["segment_label_switches"] == 0
    assert summary["split_charged_segment_cost"] == 0


def test_split_charged_cost_never_falls_under_component_cuts(rng):
    # Cutting a component can lower component-wise called_allele_errors, but split_charged_segment_cost NEVER falls:
    # uncut <= cut <= uncut + K * SEGMENT_SWITCH_COST (per cut), with equality when every row already switches at cut.
    sc = int(SEGMENT_SWITCH_COST)
    l_sites = 120
    pos = np.arange(1, l_sites + 1, dtype=np.int64) * 10
    # 3 orthogonal-ish founders
    truth = np.vstack([
        np.zeros(l_sites, np.int8),
        np.ones(l_sites, np.int8),
        (np.arange(l_sites) % 2).astype(np.int8),
    ])
    rep = np.ones_like(truth, dtype=bool)
    # Row 0: pure F0; Row 1: switches F0 -> F1 at site 60; Row 2: switches F1 -> F2 at site 60 with 5 noisy sites.
    calls = np.vstack([
        truth[0],
        np.r_[truth[0, :60], truth[1, 60:]],
        np.r_[truth[1, :60], truth[2, 60:]],
    ])
    calls[2, [5, 15, 70, 80, 90]] ^= 1

    uncut, _, _ = evaluate_founders([(pos, calls)], pos, truth, rep, contig="c", stage="s")
    for cut in (30, 60, 90):
        split_panels = [(pos[:cut], calls[:, :cut]), (pos[cut:], calls[:, cut:])]
        cut_summary, cut_comps, _ = evaluate_founders(split_panels, pos, truth, rep, contig="c", stage="s")
        # Component 0 charges no boundary split; component 1 charges K = 3 boundary splits.
        assert cut_comps[0]["split_charged_segment_cost"] == (
            cut_comps[0]["segment_allele_errors"] + sc * cut_comps[0]["segment_label_switches"]
        )
        assert cut_comps[1]["split_charged_segment_cost"] == (
            cut_comps[1]["segment_allele_errors"] + sc * (cut_comps[1]["segment_label_switches"] + len(calls))
        )
        assert cut_summary["split_charged_segment_cost"] >= uncut["split_charged_segment_cost"]
        assert cut_summary["split_charged_segment_cost"] <= uncut["split_charged_segment_cost"] + len(calls) * sc

    # When EVERY row switches founder right at the cut point (site 60), split_charged_segment_cost is unchanged!
    all_switch = np.vstack([
        np.r_[truth[0, :60], truth[1, 60:]],
        np.r_[truth[1, :60], truth[0, 60:]],
    ])
    s_uncut, _, _ = evaluate_founders([(pos, all_switch)], pos, truth, rep, contig="c", stage="s")
    s_cut, _, _ = evaluate_founders(
        [(pos[:60], all_switch[:, :60]), (pos[60:], all_switch[:, 60:])], pos, truth, rep, contig="c", stage="s"
    )
    assert s_cut["called_allele_errors"] == 0 < s_uncut["called_allele_errors"]  # component-wise errors drop
    assert s_cut["split_charged_segment_cost"] == s_uncut["split_charged_segment_cost"] == 2 * sc


def test_agreement_with_independent_viterbi_reference_over_fixed_seeds(rng):
    for f_count in (2, 5, 10):
        l_sites = 90
        positions = np.arange(1, l_sites + 1, dtype=np.int64) * 20
        truth = rng.integers(0, 2, size=(f_count, l_sites), dtype=np.int8)
        rep = np.ones_like(truth, dtype=bool)
        # Two components of 40 and 45 sites, rows with chimeric pieces + noise + missing calls.
        panels = []
        for lo, hi in ((0, 40), (45, 90)):
            k = int(rng.integers(2, f_count + 2))
            rows = np.empty((k, hi - lo), dtype=np.int8)
            for r in range(k):
                f_a, f_b = rng.integers(0, f_count, size=2)
                mid = (hi - lo) // 2
                rows[r, :mid] = truth[f_a, lo : lo + mid]
                rows[r, mid:] = truth[f_b, lo + mid : hi]
                flip = rng.random(hi - lo) < 0.08
                rows[r, flip] ^= 1
                rows[r, rng.random(hi - lo) < 0.1] = -1
            panels.append((positions[lo:hi], rows))

        summary, comps, _ = evaluate_founders(panels, positions, truth, rep, contig="c", stage="s")
        exp_total_err = exp_total_sw = exp_total_split = 0
        for comp_idx, ((sites, calls), got) in enumerate(zip(panels, comps, strict=True)):
            idx = np.searchsorted(positions, sites)
            t_sub = truth[:, idx]
            c_err = c_sw = 0
            for r in range(len(calls)):
                e, sw = _reference_viterbi_row(calls[r], t_sub)
                c_err += e
                c_sw += sw
            assert got["segment_allele_errors"] == c_err
            assert got["segment_label_switches"] == c_sw
            assert got["chimeric_segment_charges"] == got["called_allele_errors"] - c_err >= 0
            split_cost = c_err + int(SEGMENT_SWITCH_COST * (c_sw + (len(calls) if comp_idx else 0)))
            assert got["split_charged_segment_cost"] == split_cost
            exp_total_err += c_err
            exp_total_sw += c_sw
            exp_total_split += split_cost
        assert summary["segment_allele_errors"] == exp_total_err
        assert summary["segment_label_switches"] == exp_total_sw
        assert summary["split_charged_segment_cost"] == exp_total_split
