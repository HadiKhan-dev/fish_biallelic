"""PD21: pedigree candidate sets (cover empirical bootstrap configuration support mass in tie-class order completing the
cut class, falling back to finite full-data softmax only when bootstrap counts in the called state are all zero;
ordinary tie classes follow declared content convention, wide classes retain value order; factorise pairs to sides when
structure permits; name singleton sides through parent support and orientation; apply marginal-edge and count-release
overrides)."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import (
    M0,
    M1,
    M2,
    NO_PARENT,
    UNRESOLVED,
    ConfigurationCalls,
    CountRelease,
    PartialEdges,
)
from haplotype_reconstruction.core import ties as tie_rules
from haplotype_reconstruction.science.pedigree import release, slots, views

pytestmark = pytest.mark.method_unit("pd21")


def test_coverage_rows_completes_cut_tie_class_and_reverses_ordinary_convention():
    """When cumulative mass crosses coverage inside an ordinary probability tie class, the whole class is included,
    and its internal order flips under reverse=True."""
    rows = np.array([10, 20, 30, 40], dtype=np.int64)
    scores = np.full(50, -np.inf)
    # Softmax probabilities: row 10 = 0.5, rows 20 & 30 tied at ~0.25 each, row 40 = -inf (excluded).
    scores[10] = math.log(2.0)
    scores[20] = 0.0
    scores[30] = 0.0

    # Coverage 0.60 crosses inside the {20, 30} tie class -> BOTH 20 and 30 must be included.
    fwd = release.coverage_rows(rows, scores, coverage=0.60, reverse=False)
    rev = release.coverage_rows(rows, scores, coverage=0.60, reverse=True)
    assert fwd == (10, 20, 30)
    assert rev == (10, 30, 20)

    # All -inf returns empty tuple.
    assert release.coverage_rows(rows, np.full(50, -np.inf), coverage=0.95) == ()


def test_coverage_rows_wide_tie_class_retains_value_order():
    """A chain of adjacent probabilities separated by less than a quantum and spanning more than four forms a wide class
    whose elements retain descending value order even under reverse=True."""
    q = tie_rules.tie_quantum(0.0, "probability")
    # Seven probabilities have consecutive gaps of 0.8 q and a total span of 4.8 q.
    probs = 1 / 7 + np.arange(3, -4, -1) * (0.8 * q)
    probs = probs / probs.sum()
    # Assign rows in non-monotone index order so value order != row-index order.
    rows = np.array([4, 1, 6, 3, 0, 5, 2], dtype=np.int64)
    scores = np.full(10, -np.inf)
    scores[rows] = np.log(probs)

    fwd = release.coverage_rows(rows, scores, coverage=0.50, reverse=False)
    rev = release.coverage_rows(rows, scores, coverage=0.50, reverse=True)
    # Entire wide class is included, and value order is retained in both conventions!
    assert fwd == rev == tuple(rows)


def test_support_sides_factorisation_for_m0_m1_and_m2():
    n = 5
    alt = builders.small_alternatives(n)
    child = 4
    c_rows = alt.child_rows[child]

    # M0 / UNRESOLVED return empty tuples.
    assert release.support_sides(c_rows, M0, builders.row_of(alt, child), alt, np.zeros(len(alt.rows)), 0.95) == ((), (), ())
    assert release.support_sides(c_rows, UNRESOLVED, -1, alt, np.zeros(len(alt.rows)), 0.95) == ((), (), ())

    # M1: returns covering parents on Parent1 side in probability order.
    scores = np.full(len(alt.rows), -50.0)
    r_p2 = builders.row_of(alt, child, (2,))
    r_p0 = builders.row_of(alt, child, (0,))
    scores[r_p2] = math.log(0.7)
    scores[r_p0] = math.log(0.3)
    s1, s2, cfg = release.support_sides(c_rows, M1, r_p2, alt, scores, 0.95)
    assert s1 == (2, 0) and s2 == () and cfg == (r_p2, r_p0)

    # M2 single covering pair: each parent is its own singleton side.
    scores = np.full(len(alt.rows), -50.0)
    r_01 = builders.row_of(alt, child, (0, 1))
    scores[r_01] = 10.0
    s1, s2, cfg = release.support_sides(c_rows, M2, r_01, alt, scores, 0.95)
    assert s1 == (0,) and s2 == (1,) and cfg == (r_01,)

    # M2 multiple covering pairs sharing one common parent (1):
    # (0, 1) and (1, 2) share parent 1.
    scores = np.full(len(alt.rows), -50.0)
    r_12 = builders.row_of(alt, child, (1, 2))
    scores[r_01] = 0.0
    scores[r_12] = 0.0
    # When local row is (1, 2), rows[r_12, 1] == 1 == fixed -> Parent1=(1,), Parent2=(0, 2).
    s1, s2, cfg = release.support_sides(c_rows, M2, r_12, alt, scores, 0.95)
    assert s1 == (1,) and s2 == (0, 2) and set(cfg) == {r_01, r_12}
    # When local row is (0, 1), rows[r_01, 1] == 0 != fixed -> Parent1=(0, 2), Parent2=(1,).
    s1, s2, cfg = release.support_sides(c_rows, M2, r_01, alt, scores, 0.95)
    assert s1 == (0, 2) and s2 == (1,) and set(cfg) == {r_01, r_12}

    # M2 disjoint covering pairs (0, 1) and (2, 3): no single common parent -> cannot factorise to sides.
    scores = np.full(len(alt.rows), -50.0)
    r_23 = builders.row_of(alt, child, (2, 3))
    scores[r_01] = 0.0
    scores[r_23] = 0.0
    s1, s2, cfg = release.support_sides(c_rows, M2, r_01, alt, scores, 0.95)
    assert s1 == () and s2 == () and set(cfg) == {r_01, r_23}


def test_candidate_sets_singleton_naming_statuses_and_marginal_override():
    """Verify singleton side naming (parent_bootstrap, parent_loco, orientation), every candidate_sets status,
    and marginal-edge override without inventing a complete configuration."""
    n = 6
    alt = builders.small_alternatives(n)
    params = builders.fast_parameters()
    cutoff = release.orientation_cutoff(params)

    # Set up 6 children covering distinct candidate_set outcomes:
    # 0: exact M2 (1, 2) -> exact_configuration
    # 1: resolved M2 state (not exact), covering pairs (0, 2) & (0, 3) sharing parent 0 (singleton side passes
    #    bootstrap/loco/orientation) -> partial_parent_with_candidate_set
    # 2: resolved M2 state (not exact), covering pairs (0, 1) & (3, 4) (disjoint, no singleton) ->
    #    candidate_set_identity_unresolved
    # 3: resolved M0 state (not exact) -> parent_state_only
    # 4: unresolved_no_stable_parent -> preserved verbatim
    # 5: resolved M2 state (not exact), covering pairs (0, 1) & (2, 3) with marginal edge slot 0 = parent 0 ->
    #    marginal override replaces slot 0 parent & side and adopts partial status!
    r0 = builders.row_of(alt, 0, (1, 2))
    r1a, r1b = builders.row_of(alt, 1, (0, 2)), builders.row_of(alt, 1, (0, 3))
    r2a, r2b = builders.row_of(alt, 2, (0, 1)), builders.row_of(alt, 2, (3, 4))
    r3 = builders.row_of(alt, 3)
    r4 = builders.row_of(alt, 4, (0,))
    r5a, r5b = builders.row_of(alt, 5, (0, 1)), builders.row_of(alt, 5, (2, 3))

    dec_scores = np.full(len(alt.rows), -50.0)
    dec_scores[[r0, r1a, r1b, r2a, r2b, r3, r4, r5a, r5b]] = 0.0

    full = builders.release_selection(alt, {0: r0, 1: r1a, 2: r2a, 3: r3, 4: r4, 5: r5a})
    full = replace(full, decision_scores=dec_scores)

    calls = ConfigurationCalls(
        state=np.array([M2, M2, M2, M0, UNRESOLVED, M2], dtype=np.int8),
        row=np.array([r0, -1, -1, -1, -1, -1], dtype=np.int64),
        status=(
            "released_two_observed_parents",
            "parent_state_supported_identity_unresolved",
            "parent_state_supported_identity_unresolved",
            "parent_state_supported_identity_unresolved",
            "unresolved_no_stable_parent",
            "parent_state_supported_identity_unresolved",
        ),
    )
    # Marginal edges: child 0 exact, child 5 has marginal parent 0 in slot 0.
    p_parents = np.full((n, 2), NO_PARENT, dtype=np.int64)
    p_parents[0] = [1, 2]
    p_parents[5, 0] = 0
    p_supported = np.zeros((n, 2), dtype=bool)
    p_supported[0] = [True, True]
    p_supported[5, 0] = True
    p_exact = np.array([True, False, False, False, False, False], dtype=bool)
    p_status = list(calls.status)
    p_status[5] = "marginal_parent_support"
    partial = PartialEdges(
        p_parents, p_supported, p_exact,
        np.array([2, 2, 2, 0, 0, 2], dtype=np.int64),
        np.array([2, 2, 2, 0, 2, 2], dtype=np.int64),
        calls.state.copy(), tuple(p_status), ("unit_resampling",) * n,
    )

    counts = builders.support_counts(
        full, alt, fits=100, configuration={r1a: 50, r1b: 50, r2a: 50, r2b: 50, r5a: 50, r5b: 50}
    )
    resampled = builders.resampling_of(counts)
    log_odds = np.full((n, n), cutoff + 1.0)

    csets = release.candidate_sets(calls, partial, full, alt, resampled, log_odds, params)
    assert csets.status == (
        "exact_configuration",
        "partial_parent_with_candidate_set",
        "candidate_set_identity_unresolved",
        "parent_state_only",
        "unresolved_no_stable_parent",
        "marginal_parent_support",
    )
    # Child 1: singleton parent 0 named in slot 0, slot 1 has candidate set (2, 3).
    assert csets.parents[1].tolist() == [0, NO_PARENT]
    assert csets.side_candidates[1] == ((0,), (2, 3))
    # Child 2: disjoint pairs -> no parents named, configurations preserved.
    assert csets.parents[2].tolist() == [NO_PARENT, NO_PARENT]
    assert set(csets.configurations[2]) == {(0, 1), (3, 4)}
    # Child 5: marginal override names parent 0 in slot 0 and side 0 without inventing exact configuration.
    assert csets.parents[5].tolist() == [0, NO_PARENT]
    assert csets.side_candidates[5][0] == (0,)
    assert bool(csets.exact[5]) is False

    # If orientation fails for child 1's singleton parent 0, it is NOT named -> falls back to identity_unresolved.
    low_odds = log_odds.copy()
    low_odds[1, 0] = cutoff - 0.1
    csets_unoriented = release.candidate_sets(calls, partial, full, alt, resampled, low_odds, params)
    assert csets_unoriented.parents[1].tolist() == [NO_PARENT, NO_PARENT]
    assert csets_unoriented.status[1] == "candidate_set_identity_unresolved"


def test_candidate_sets_use_bootstrap_frequencies_over_overconfident_softmax_and_fall_back_on_zero_counts():
    """An overconfident full-data decision_scores spike that loses in bootstrap must not hide bootstrap-supported
    configurations; bootstrap ties keep exact tie-class inclusion and reverse convention; all-zero bootstrap counts in
    the called state fall back cleanly to decision_scores softmax."""
    n = 5
    alt = builders.small_alternatives(n)
    params = builders.fast_parameters()
    cutoff = release.orientation_cutoff(params)

    # Child 0: M2 state with an overconfident wrong full-data softmax spike (+25 nats on r_wrong=(1, 2)),
    # while bootstrap supports true configuration r_true=(1, 3) (70 fits) and r_wrong (30 fits).
    # Child 1: M2 state where r_true2=(0, 3) takes 96 bootstrap fits and r_spike=(0, 2) takes 4 despite +25 nats
    # full-data softmax spike -> 95% empirical coverage retains ONLY r_true2!
    # Child 2: M1 state with zero bootstrap counts across all M1 rows -> falls back to decision_scores softmax.
    r_wrong = builders.row_of(alt, 0, (1, 2))
    r_true = builders.row_of(alt, 0, (1, 3))
    r_spike = builders.row_of(alt, 1, (0, 2))
    r_true2 = builders.row_of(alt, 1, (0, 3))
    r_m1_a = builders.row_of(alt, 2, (0,))
    r_m1_b = builders.row_of(alt, 2, (1,))
    r3 = builders.row_of(alt, 3)
    r4 = builders.row_of(alt, 4)

    dec_scores = np.full(len(alt.rows), -50.0)
    dec_scores[r_wrong] = 25.0
    dec_scores[r_true] = 0.0
    dec_scores[r_spike] = 25.0
    dec_scores[r_true2] = 0.0
    dec_scores[r_m1_a] = math.log(0.6)
    dec_scores[r_m1_b] = math.log(0.4)
    dec_scores[[r3, r4]] = 0.0

    full = builders.release_selection(alt, {0: r_wrong, 1: r_spike, 2: r_m1_a, 3: r3, 4: r4})
    full = replace(full, decision_scores=dec_scores)
    calls = ConfigurationCalls(
        state=np.array([M2, M2, M1, M0, M0], dtype=np.int8),
        row=np.array([-1, -1, -1, r3, r4], dtype=np.int64),
        status=(
            "parent_state_supported_identity_unresolved",
            "parent_state_supported_identity_unresolved",
            "parent_state_supported_identity_unresolved",
            "released_zero_observed_parents",
            "released_zero_observed_parents",
        ),
    )
    partial = PartialEdges(
        np.full((n, 2), NO_PARENT, dtype=np.int64),
        np.zeros((n, 2), dtype=bool),
        np.array([False, False, False, True, True], dtype=bool),
        np.array([2, 2, 1, 0, 0], dtype=np.int64),
        np.array([2, 2, 1, 0, 0], dtype=np.int64),
        calls.state.copy(),
        calls.status,
        ("unit_resampling",) * n,
    )
    counts = builders.support_counts(
        full,
        alt,
        fits=100,
        configuration={r_wrong: 30, r_true: 70, r_spike: 4, r_true2: 96, r_m1_a: 0, r_m1_b: 0},
    )
    resampled = builders.resampling_of(counts)
    log_odds = np.full((n, n), cutoff + 1.0)

    csets = release.candidate_sets(calls, partial, full, alt, resampled, log_odds, params)
    # Child 0: bootstrap puts r_true=(1, 3) first and includes r_wrong=(1, 2); untempered softmax would have dropped r_true.
    assert csets.configurations[0] == ((1, 3), (1, 2))
    assert csets.side_candidates[0] == ((1,), (2, 3))
    # Child 1: 96% bootstrap support on (0, 3) alone clears 95% coverage despite +25 nat softmax spike on (0, 2).
    assert csets.configurations[1] == ((0, 3),)
    # Child 2: zero bootstrap counts in M1 -> falls back cleanly to finite decision_scores softmax.
    assert csets.configurations[2] == ((0,), (1,))

    # Direct coverage_rows check: equal bootstrap counts form an ordinary tie class that completes and reverses cleanly.
    rows = np.array([10, 20, 30, 40], dtype=np.int64)
    boot_counts = np.zeros(50, dtype=np.int64)
    boot_counts[10] = 50
    boot_counts[20] = 25
    boot_counts[30] = 25
    spike_scores = np.full(50, -50.0)
    spike_scores[40] = 100.0  # huge softmax spike on zero-bootstrap row 40 is ignored while counts > 0 exist
    assert release.coverage_rows(rows, spike_scores, coverage=0.60, reverse=False, counts=boot_counts) == (10, 20, 30)
    assert release.coverage_rows(rows, spike_scores, coverage=0.60, reverse=True, counts=boot_counts) == (10, 30, 20)
    # Zero counts across rows fall back to spike_scores (picking row 40).
    assert release.coverage_rows(rows, spike_scores, coverage=0.95, counts=np.zeros(50, dtype=np.int64)) == (40,)


def test_exact_calls_with_moderate_bootstrap_retain_parents_through_views_orient_and_guard():
    """B1 regression: exact M1/M2 calls with bootstrap in [0.70, 0.95) have multi-row 95% sets yet must still
    populate csets.parents from the released exact row so views.candidate_sets, _orient_candidate, and
    _guard_candidate stay consistent."""
    n = 5
    alt = builders.small_alternatives(n)
    params = builders.fast_parameters()
    cutoff = release.orientation_cutoff(params)

    # Child 0: exact M1 (1,) at 80% boot, runner-up (2,) at 20% -> multi-row M1 side ((1, 2), ()).
    # Child 1: exact M2 (0, 2) at 80% boot, runner-up (0, 3) at 20% -> shared side ((0,), (2, 3)).
    # Child 2: exact M2 (0, 1) at 80% boot, runner-up (3, 4) at 20% -> disjoint sides ((), ()).
    r0, r0_alt = builders.row_of(alt, 0, (1,)), builders.row_of(alt, 0, (2,))
    r1, r1_alt = builders.row_of(alt, 1, (0, 2)), builders.row_of(alt, 1, (0, 3))
    r2, r2_alt = builders.row_of(alt, 2, (0, 1)), builders.row_of(alt, 2, (3, 4))
    r3, r4 = builders.row_of(alt, 3), builders.row_of(alt, 4)

    full = builders.release_selection(alt, {0: r0, 1: r1, 2: r2, 3: r3, 4: r4})
    calls = ConfigurationCalls(
        state=np.array([M1, M2, M2, M0, M0], dtype=np.int8),
        row=np.array([r0, r1, r2, r3, r4], dtype=np.int64),
        status=(
            "released_one_observed_parent",
            "released_two_observed_parents",
            "released_two_observed_parents",
            "released_zero_observed_parents",
            "released_zero_observed_parents",
        ),
    )
    partial = PartialEdges(
        parents=np.array([[1, NO_PARENT], [0, 2], [0, 1], [NO_PARENT, NO_PARENT], [NO_PARENT, NO_PARENT]], dtype=np.int64),
        supported=np.array([[True, False], [True, True], [True, True], [False, False], [False, False]], dtype=bool),
        exact=np.ones(n, dtype=bool),
        count_minimum=np.array([1, 2, 2, 0, 0], dtype=np.int64),
        count_maximum=np.array([1, 2, 2, 0, 0], dtype=np.int64),
        state=calls.state.copy(),
        status=calls.status,
        release_evidence=("unit_resampling",) * n,
    )
    counts = builders.support_counts(
        full,
        alt,
        fits=100,
        configuration={r0: 80, r0_alt: 20, r1: 80, r1_alt: 20, r2: 80, r2_alt: 20},
    )
    csets = release.candidate_sets(calls, partial, full, alt, builders.resampling_of(counts),
                                   np.full((n, n), cutoff + 1.0), params)

    # All three exact calls keep their full 95% bootstrap uncertainty sets AND populate their released exact parents!
    assert csets.parents[0].tolist() == [1, NO_PARENT]
    assert csets.side_candidates[0] == ((1, 2), ())
    assert csets.configurations[0] == ((1,), (2,))
    assert csets.parents[1].tolist() == [0, 2]
    assert csets.side_candidates[1] == ((0,), (2, 3))
    assert csets.configurations[1] == ((0, 2), (0, 3))
    assert csets.parents[2].tolist() == [0, 1]
    assert csets.side_candidates[2] == ((), ())
    assert csets.configurations[2] == ((0, 1), (3, 4))

    # Build CandidateViews, orient with reversed ranks, and apply sibling guard withholding (1 -> 0) and (2 -> 1).
    dec_stub = SimpleNamespace(calls=calls, partial=partial, candidates=csets)
    cr_stub = CountRelease(
        calls, partial, np.zeros(n, dtype=bool), tuple(() for _ in range(n)), (),
        np.empty((0, 2), dtype=np.int64), np.empty(0), np.empty(0, dtype=np.int64),
    )
    cviews = views.candidate_sets(dec_stub, cr_stub)
    assert (cviews[0].parent1, cviews[0].parent2) == (1, NO_PARENT)
    assert (cviews[1].parent1, cviews[1].parent2) == (0, 2)
    assert (cviews[2].parent1, cviews[2].parent2) == (0, 1)

    orient = slots.ParentOrientation(ranks=np.arange(n, dtype=np.int64), reverse=True)
    oriented = tuple(views._orient_candidate(row, orient) for row in cviews)
    # Child 0 (single parent): stays in slot 0 with basis 'single'.
    assert (oriented[0].parent1, oriented[0].parent2, oriented[0].parent_slot_basis) == (1, NO_PARENT, "single")
    # Child 1 (two parents, reversed): swaps (0, 2) -> (2, 0) and swaps candidate sides ((0,), (2, 3)) -> ((2, 3), (0,)).
    assert (oriented[1].parent1, oriented[1].parent2, oriented[1].parent_slot_basis) == (2, 0, "unordered")
    assert (oriented[1].parent1_candidates, oriented[1].parent2_candidates) == ((2, 3), (0,))
    # Child 2 (two parents, reversed): swaps (0, 1) -> (1, 0).
    assert (oriented[2].parent1, oriented[2].parent2, oriented[2].parent_slot_basis) == (1, 0, "unordered")

    withheld = frozenset({(1, 0), (2, 1)})
    guarded = tuple(views._guard_candidate(row, withheld, frozenset({0, 1})) for row in oriented)
    # Child 0: sole parent 1 withheld -> cleared to (-1, -1), parents_before_guard=(1, -1), min=0.
    assert (guarded[0].parent1, guarded[0].parent2) == (NO_PARENT, NO_PARENT)
    assert guarded[0].parents_before_guard == (1, NO_PARENT)
    assert guarded[0].observed_parent_count_minimum == 0
    # Child 1: slot 0 parent 2 withheld, slot 1 parent 0 survives -> (-1, 0), parents_before_guard=(2, 0), min=1.
    assert (guarded[1].parent1, guarded[1].parent2) == (NO_PARENT, 0)
    assert guarded[1].parents_before_guard == (2, 0)
    assert (guarded[1].parent1_supported, guarded[1].parent2_supported) == (False, True)
    assert guarded[1].observed_parent_count_minimum == 1


def test_single_covering_bootstrap_pair_aligns_to_local_row_and_never_duplicates_parent():
    """M1 regression: when a single 95%-covering bootstrap M2 pair (1, 3) shares parent 1 with local_row (0, 1)
    where parent 1 sits in slot 1 and is marginally supported in slot 1, support_sides aligns (1, 3) -> ((3,), (1,))
    and marginal override never produces duplicate parents [1, 1] even when local_row is unavailable (-1)."""
    n = 5
    alt = builders.small_alternatives(n)
    params = builders.fast_parameters()
    cutoff = release.orientation_cutoff(params)

    r_local = builders.row_of(alt, 2, (0, 1))  # rows[r_local, 1:3] == [0, 1]
    r_boot = builders.row_of(alt, 2, (1, 3))   # rows[r_boot, 1:3]  == [1, 3]
    r0, r1, r3, r4 = builders.row_of(alt, 0), builders.row_of(alt, 1), builders.row_of(alt, 3), builders.row_of(alt, 4)

    full = builders.release_selection(alt, {0: r0, 1: r1, 2: r_local, 3: r3, 4: r4})
    counts = builders.support_counts(
        full,
        alt,
        fits=100,
        configuration={r_boot: 96, r_local: 4},
        parent={(2, 0): 4, (2, 1): 100, (2, 3): 96},
    )

    # Direct support_sides alignment: (1, 3) aligns to local_row (0, 1) putting shared parent 1 in slot 1.
    s1, s2, cfg = release.support_sides(
        alt.child_rows[2], M2, r_local, alt, full.decision_scores, 0.95, counts=counts.local_configuration
    )
    assert (s1, s2, cfg) == ((3,), (1,), (r_boot,))

    calls = ConfigurationCalls(
        state=np.array([M0, M0, M2, M0, M0], dtype=np.int8),
        row=np.array([r0, r1, -1, r3, r4], dtype=np.int64),
        status=(
            "released_zero_observed_parents",
            "released_zero_observed_parents",
            "parent_state_supported_identity_unresolved",
            "released_zero_observed_parents",
            "released_zero_observed_parents",
        ),
    )
    p_parents = np.full((n, 2), NO_PARENT, dtype=np.int64)
    p_parents[2] = [NO_PARENT, 1]
    p_supported = np.zeros((n, 2), dtype=bool)
    p_supported[2] = [False, True]
    partial = PartialEdges(
        parents=p_parents,
        supported=p_supported,
        exact=np.array([True, True, False, True, True], dtype=bool),
        count_minimum=np.array([0, 0, 1, 0, 0], dtype=np.int64),
        count_maximum=np.array([0, 0, 2, 0, 0], dtype=np.int64),
        state=calls.state.copy(),
        status=(
            "released_zero_observed_parents",
            "released_zero_observed_parents",
            "marginal_parent_support",
            "released_zero_observed_parents",
            "released_zero_observed_parents",
        ),
        release_evidence=("unit_resampling",) * n,
    )
    log_odds = np.full((n, n), cutoff + 1.0)
    csets = release.candidate_sets(calls, partial, full, alt, builders.resampling_of(counts), log_odds, params)
    # Aligned: parent 3 stays in slot 0, parent 1 in slot 1; never duplicated [1, 1] and parent 3 is never dropped.
    assert csets.parents[2].tolist() == [3, 1]
    assert csets.side_candidates[2] == ((3,), (1,))

    # Defensive deduplication: when local_row is -1, support_sides places 1 in slot 0 ((1,), (3,)), yet marginal
    # override placing 1 in slot 1 clears the duplicate from slot 0 instead of producing [1, 1] / ((1,), (1,)).
    full_no_local = replace(full, local_row=np.array([r0, r1, -1, r3, r4], dtype=np.int64))
    csets_def = release.candidate_sets(calls, partial, full_no_local, alt, builders.resampling_of(counts), log_odds, params)
    assert csets_def.parents[2].tolist() == [NO_PARENT, 1]
    assert csets_def.side_candidates[2] == ((), (1,))


def test_coverage_rows_exact_count_accumulation_avoids_float_drift():
    """m1 regression: [706, 172, 72, 50] sums to 950/1000 = 0.95 exactly across the first 3 rows; summing rounded
    per-row frequencies 706/1000 + 172/1000 + 72/1000 = 0.9499999999999998 < 0.95 must NOT pull in the 4th row."""
    rows = np.array([10, 20, 30, 40], dtype=np.int64)
    boot_counts = np.zeros(50, dtype=np.int64)
    boot_counts[10] = 706
    boot_counts[20] = 172
    boot_counts[30] = 72
    boot_counts[40] = 50
    # Verify this split exhibits float-sum drift when divided first.
    assert (706.0 / 1000.0 + 172.0 / 1000.0 + 72.0 / 1000.0) < 0.95
    scores = np.zeros(50, dtype=np.float64)
    assert release.coverage_rows(rows, scores, coverage=0.95, counts=boot_counts) == (10, 20, 30)


def test_count_release_override_on_candidate_views(family_decision):
    """views.candidate_sets overwrites count-released children, preserving M0 configuration ((),) and M1 ((p,),)."""
    decided = family_decision
    n = len(decided.scores.sample_ids)
    # Synthesize a CountRelease releasing sample 5 as M0 and sample 2 as M1 (parent 0).
    call_state = decided.calls.state.copy()
    call_state[5] = M0
    call_state[2] = M1
    call_status = list(decided.calls.status)
    call_status[5] = "fixed_genome_directed_exclusion"
    call_status[2] = "fixed_genome_directed_exclusion"
    part_parents = decided.partial.parents.copy()
    part_parents[5] = [NO_PARENT, NO_PARENT]
    part_parents[2] = [0, NO_PARENT]
    part_sup = decided.partial.supported.copy()
    part_sup[5] = [False, False]
    part_sup[2] = [True, False]
    part_min = decided.partial.count_minimum.copy()
    part_max = decided.partial.count_maximum.copy()
    part_min[5] = part_max[5] = 0
    part_min[2] = part_max[2] = 1

    released_flags = np.zeros(n, dtype=bool)
    released_flags[[2, 5]] = True
    kept = tuple((0,) if c == 2 else () for c in range(n))
    cr = CountRelease(
        replace(decided.calls, state=call_state, status=tuple(call_status)),
        replace(
            decided.partial,
            parents=part_parents,
            supported=part_sup,
            count_minimum=part_min,
            count_maximum=part_max,
        ),
        released_flags,
        kept,
        (),
        np.empty((0, 2), dtype=np.int64),
        np.empty(0),
        np.empty(0, dtype=np.int64),
    )
    cviews = views.candidate_sets(decided, cr)
    # Sample 5 (count-released M0): configuration_candidates is ((),), no parents.
    assert cviews[5].parent_state == M0 and cviews[5].parent1 == NO_PARENT and cviews[5].parent2 == NO_PARENT
    assert cviews[5].configuration_candidates == ((),) and cviews[5].exact_configuration_resolved is True
    assert cviews[5].observed_parent_count_minimum == 0 and cviews[5].observed_parent_count_maximum == 0
    # Sample 2 (count-released M1): parent1=0, configuration_candidates=((0,),).
    assert cviews[2].parent_state == M1 and cviews[2].parent1 == 0 and cviews[2].parent2 == NO_PARENT
    assert cviews[2].parent1_candidates == (0,) and cviews[2].parent2_candidates == ()
    assert cviews[2].configuration_candidates == ((0,),) and cviews[2].exact_configuration_resolved is True
