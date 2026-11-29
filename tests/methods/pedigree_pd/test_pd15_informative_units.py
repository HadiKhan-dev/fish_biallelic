"""PD15: informative units (per-unit abstaining winner on each child's own parent-count state evidence; any unique state
winner counts even when disagreeing with the genome-wide state; each unit counts one while working Morgans are reported;
no tie band on the release count threshold; unit winner ties live in the pedigree.informative_unit scope)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import M0, M1, M2, UNRESOLVED, ParentEligibility
from haplotype_reconstruction.core.ties import TieCounter
from haplotype_reconstruction.science.pedigree import alternatives as alternatives_module
from haplotype_reconstruction.science.pedigree import decision, release, resampling, run

pytestmark = pytest.mark.method_unit("pd15")


def _independent_state_evidence(likelihoods: np.ndarray, alt) -> np.ndarray:
    """Independent NumPy reference for per-unit state log evidence: logsumexp(scores_s) - log(full_counts[c, s])."""
    n = alt.n_samples
    out = np.full((n, 3), -np.inf)
    for c in range(n):
        c_rows = alt.child_rows[c]
        for s in range(3):
            group = c_rows[alt.states[c_rows] == s]
            vals = likelihoods[group]
            finite = vals[np.isfinite(vals)]
            if len(finite) and alt.full_counts[c, s] > 0:
                peak = float(np.max(finite))
                out[c, s] = peak + np.log(np.sum(np.exp(finite - peak))) - np.log(alt.full_counts[c, s])
    return out


def test_informative_units_match_reference_and_handle_ties_disagreement_and_nonfinite():
    n, h = 4, 5
    base = builders.pedigree_scores(parents={2: (0, 1)}, n=n, units=h, unit_morgans=3.0)
    zero = np.zeros((h, n))
    one = np.full((h, len(base.edges)), -20.0)
    two = np.full((h, len(base.panel.trios)), -20.0)

    # Helper to find edge/trio column indices.
    edge_col = {(int(c), int(p)): i for i, (c, p) in enumerate(base.edges.tolist())}
    trio_col = {(int(c), int(a), int(b)): i for i, (c, a, b) in enumerate(base.panel.trios.tolist())}

    # Unit 0: child 0 -> clear M0; child 1 -> clear M1; child 2 -> clear M2; child 3 -> exact tie M0 == M1 (0.0 vs 0.0).
    one[0, edge_col[(1, 0)]] = 10.0
    two[0, trio_col[(2, 0, 1)]] = 10.0
    for p in range(n):
        if p != 3:
            one[0, edge_col[(3, p)]] = 0.0  # log mean of 3 zeros = 0.0 == M0 score 0.0

    # Unit 1: child 2 wins M0 here (disagrees with genome-wide M2) -> still informative!
    # All other children have clear M0 here.

    # Unit 2: child 3 has all rows -inf -> not informative.
    zero[2, 3] = -np.inf
    for p in range(n):
        if p != 3:
            one[2, edge_col[(3, p)]] = -np.inf
    for (c, a, b), idx in trio_col.items():
        if c == 3:
            two[2, idx] = -np.inf

    # Unit 3: child 1 has all M1 parents tied among themselves at +5.0 (identity ties),
    # yet M1 state beats M0 and M2 -> still informative!
    for p in range(n):
        if p != 1:
            one[3, edge_col[(1, p)]] = 5.0

    # Unit 4: child 0 has M0 and M1 within winner tolerance (1e-15 apart) -> not informative (tie).
    for p in range(n):
        if p != 0:
            one[4, edge_col[(0, p)]] = 1e-15

    scores = builders.with_unit_values(base, zero=zero, one=one, two=two)
    alt = alternatives_module.build(scores, ParentEligibility.unrestricted(scores.sample_ids))

    # Check state log evidence agrees with independent reference on every unit.
    for u in range(h):
        ref = _independent_state_evidence(alt.log_likelihoods[u], alt)
        got = alternatives_module.state_log_evidence(alt.log_likelihoods[u], alt)
        # Floating-point reduction order difference in logsumexp is near machine epsilon.
        np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-10)

    counter = TieCounter()
    winners = decision.informative_units(alt, counter=counter)
    expected = np.array(
        [
            [True, True, True, False],   # u0: c3 exact tie
            [True, True, True, True],    # u1: c2 disagrees with genome-wide M2, still informative
            [True, True, True, False],   # u2: c3 all -inf
            [True, True, True, True],    # u3: c1 M1 identity tie, state unique
            [False, True, True, True],   # u4: c0 near-tie within tolerance
        ],
        dtype=bool,
    )
    np.testing.assert_array_equal(winners, expected)
    # Exactly two tie abstentions occurred (u0/c3 and u4/c0).
    entries = {e.kind: e for e in counter.record().entries}
    assert any(e.inside_tie == 2 for e in entries.values())


def test_unit_count_versus_working_morgans_and_separate_tie_scope():
    """Each informative unit counts 1 regardless of its working Morgans; informative_morgans sums their lengths;
    unit ties are recorded in pedigree.informative_unit.winner rather than pedigree.winner."""
    params = builders.fast_parameters()
    # 6 units with non-uniform working_morgans summing to 14.0 (standard regime -> minimum_informative_units = 3.0).
    working = np.array([1.5, 1.5, 1.5, 2.5, 3.5, 3.5], dtype=np.float64)
    base = builders.pedigree_scores(parents={2: (0, 1)}, n=4, units=6, unit_morgans=2.0, parameters=params)
    zero = base.zero.copy()
    one = base.one.copy()
    two = base.two.copy()
    edge_col = {(int(c), int(p)): i for i, (c, p) in enumerate(base.edges.tolist())}

    # Make child 0 tie (M0 == M1 == 0.0) on units 3, 4, 5 -> 3 informative units (0, 1, 2), working Morgans = 4.5.
    for u in (3, 4, 5):
        for p in range(1, 4):
            one[u, edge_col[(0, p)]] = 0.0

    # Make child 1 tie on units 0, 1, 2, 3 -> 2 informative units (4, 5), working Morgans = 7.0 (> 4.5, yet < 3 units!).
    for u in (0, 1, 2, 3):
        for p in (0, 2, 3):
            one[u, edge_col[(1, p)]] = 0.0

    scores = replace(
        builders.with_unit_values(base, zero=zero, one=one, two=two, working_morgans=working),
        material_morgans=float(working.sum()),
    )
    decided = builders.decide(scores, params)

    assert decided.informative[0] == 3 and decided.informative[1] == 2
    # Exact float equality: informative_units is an integer count of units stored as float64.
    assert decided.informative_units[0] == 3.0 and decided.informative_units[1] == 2.0
    # Sums of exact binary fractions (0.5 steps); small rtol for ordered_sum.
    np.testing.assert_allclose(decided.informative_morgans[:2], [4.5, 7.0], rtol=1e-9, atol=1e-10)

    # Child 0 has 3 informative units (>= 3) -> passes; child 1 has 2 (< 3) despite 7.0 Morgans -> unresolved.
    assert decided.tier_b.state[0] == M0
    assert decided.tier_b.state[1] == UNRESOLVED
    assert decided.tier_b.status[1] == "unresolved_below_tier_b_state_support"

    # Unit winner ties live under the dedicated informative_unit scope.
    scopes = {e.kind: e for e in decided.tie_events.entries}
    unit_scopes = [k for k in scopes if k.startswith("pedigree.informative_unit.winner")]
    assert unit_scopes
    assert sum(scopes[k].inside_tie for k in unit_scopes) == 7  # 3 for child 0 + 4 for child 1


def test_minimum_informative_units_threshold_has_no_tie_band():
    n = 3
    alt = builders.small_alternatives(n)
    params = builders.fast_parameters()  # minimum_informative_units = 3.0
    full = builders.release_selection(alt, {c: builders.row_of(alt, c) for c in range(n)})
    ev = builders.passing_evidence(full, alt, informative_units=np.array([3.0, 3.0 - 1e-12, 2.0]))
    calls = release.tier_calls(
        "tier_b", params.release.tier_b, full, ev, ParentEligibility.unrestricted(builders.names(n)), params
    )
    assert calls.state.tolist() == [M0, UNRESOLVED, UNRESOLVED]
    assert calls.status[0] == "tier_b_supported_zero_observed_parents"
    assert calls.status[1] == "unresolved_below_tier_b_state_support"
    assert calls.status[2] == "unresolved_below_tier_b_state_support"
