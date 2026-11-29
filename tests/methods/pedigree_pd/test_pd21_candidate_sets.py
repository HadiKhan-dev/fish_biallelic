"""PD21: Tier-B candidate sets (cover finite configuration probability mass in tie-class order completing the cut class;
ordinary tie classes follow declared content convention, wide classes retain value order; factorise pairs to sides
when structure permits; name singleton sides through parent support and orientation; apply marginal-edge and
count-release overrides)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import (
    M0,
    M1,
    M2,
    NO_PARENT,
    UNRESOLVED,
    CountRelease,
    PartialEdges,
    TierCalls,
)
from haplotype_reconstruction.core import ties as tie_rules
from haplotype_reconstruction.science.pedigree import release, views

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
    # 0: exact M2 (1, 2) -> tier_b_exact_configuration
    # 1: resolved M2 state (not exact), covering pairs (0, 2) & (0, 3) sharing parent 0 (singleton side passes
    #    bootstrap/loco/orientation) -> tier_b_partial_parent_with_candidate_set
    # 2: resolved M2 state (not exact), covering pairs (0, 1) & (3, 4) (disjoint, no singleton) ->
    #    tier_b_candidate_set_identity_unresolved
    # 3: resolved M0 state (not exact) -> tier_b_parent_state_only
    # 4: unresolved_tier_b_no_stable_parent -> preserved verbatim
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

    calls = TierCalls(
        state=np.array([M2, M2, M2, M0, UNRESOLVED, M2], dtype=np.int8),
        row=np.array([r0, -1, -1, -1, -1, -1], dtype=np.int64),
        status=(
            "tier_b_supported_two_observed_parents",
            "tier_b_parent_state_supported_identity_unresolved",
            "tier_b_parent_state_supported_identity_unresolved",
            "tier_b_parent_state_supported_identity_unresolved",
            "unresolved_tier_b_no_stable_parent",
            "tier_b_parent_state_supported_identity_unresolved",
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
    p_status[5] = "tier_b_marginal_parent_support"
    partial = PartialEdges(
        p_parents, p_supported, p_exact,
        np.array([2, 2, 2, 0, 0, 2], dtype=np.int64),
        np.array([2, 2, 2, 0, 2, 2], dtype=np.int64),
        calls.state.copy(), tuple(p_status), ("unit_resampling",) * n,
    )

    counts = builders.support_counts(full, alt, fits=100)
    resampled = builders.resampling_of(counts)
    log_odds = np.full((n, n), cutoff + 1.0)

    csets = release.candidate_sets(calls, partial, full, alt, resampled, log_odds, params)
    assert csets.status == (
        "tier_b_exact_configuration",
        "tier_b_partial_parent_with_candidate_set",
        "tier_b_candidate_set_identity_unresolved",
        "tier_b_parent_state_only",
        "unresolved_tier_b_no_stable_parent",
        "tier_b_marginal_parent_support",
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
    assert csets_unoriented.status[1] == "tier_b_candidate_set_identity_unresolved"


def test_count_release_override_on_candidate_views(family_decision):
    """views.candidate_sets overwrites count-released children, preserving M0 configuration ((),) and M1 ((p,),)."""
    decided = family_decision
    n = len(decided.scores.sample_ids)
    # Synthesize a CountRelease releasing sample 5 as M0 and sample 2 as M1 (parent 0).
    tb_state = decided.tier_b.state.copy()
    tb_state[5] = M0
    tb_state[2] = M1
    tb_status = list(decided.tier_b.status)
    tb_status[5] = "tier_b_fixed_genome_directed_exclusion"
    tb_status[2] = "tier_b_fixed_genome_directed_exclusion"
    pb_parents = decided.partial_b.parents.copy()
    pb_parents[5] = [NO_PARENT, NO_PARENT]
    pb_parents[2] = [0, NO_PARENT]
    pb_sup = decided.partial_b.supported.copy()
    pb_sup[5] = [False, False]
    pb_sup[2] = [True, False]
    pb_min = decided.partial_b.count_minimum.copy()
    pb_max = decided.partial_b.count_maximum.copy()
    pb_min[5] = pb_max[5] = 0
    pb_min[2] = pb_max[2] = 1

    released_flags = np.zeros(n, dtype=bool)
    released_flags[[2, 5]] = True
    kept = tuple((0,) if c == 2 else () for c in range(n))
    cr = CountRelease(
        replace(decided.tier_b, state=tb_state, status=tuple(tb_status)),
        replace(decided.partial_b, parents=pb_parents, supported=pb_sup, count_minimum=pb_min, count_maximum=pb_max),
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
