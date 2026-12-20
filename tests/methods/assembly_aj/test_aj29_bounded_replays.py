"""AJ29: bounded original-input replays and terminal resolution.

Replays force complete prefixes of serialized choices in FIFO order, check the expected (kind, source, panel set)
at every forced choice, stop on a mismatch or when the remaining family cannot fit the budget (never a convenient
subset), never force choices inside duplicate-seed refits, and record what was left unresolved. The planner is
exercised with a scripted decision tree standing in for the search (``run(plan)`` calls ``plan.choose`` at each
decision point, as PanelSearch.prefer_panels does).
"""

import pytest

from haplotype_reconstruction.science.assembly.join import alternatives
from haplotype_reconstruction.science.assembly.parameters import MAX_BRANCHES

pytestmark = pytest.mark.method_unit("aj29")

A, B, C, D, E = (((0, 0),), ((1, 1),), ((2, 2),), ((3, 3),), ((4, 4),))


def tree(plan, decisions=None):
    """d1 = {A, B} (default A); after A, d2 = {C, D} (default C); after B nothing. Returns the selections."""
    first = plan.choose("start", "s", [A, B], A)
    if first == A:
        return (first, plan.choose("tier1", "t1", [C, D], C))
    return (first,)


def run(script, max_branches=MAX_BRANCHES):
    forced = []

    def execute(plan):
        forced.append(tuple(choice.selected for choice in plan.forced))
        return script(plan)

    return alternatives.run_bounded_replays(execute, max_branches=max_branches), forced


def test_replays_explore_alternatives_in_fifo_prefix_order():
    result, forced = run(tree)
    assert forced == [(), (B,), (A, D)]  # primary, then the queued alternatives in discovery order
    assert [branch.outcome for branch in result.branches] == [(A, C), (B,), (A, D)]
    assert [branch.forced_choices for branch in result.branches] == [0, 1, 2]
    assert result.complete and result.attempted == 3 and not result.unresolved_families and not result.failures


def test_a_family_that_does_not_fit_the_budget_is_not_subset():
    result, forced = run(tree, max_branches=2)
    # D06-04: runs up to max_branches highest-priority continuations (no 4->1 collapse), and records any
    # remaining pending families as unresolved_replay_budget with complete=False.
    assert forced == [(), (B,)]
    assert not result.complete and result.attempted == 2
    families = result.unresolved_families
    assert {family["status"] for family in families} == {"unresolved_replay_budget"}
    assert sorted(family["reason"] for family in families) == ["tier1"]
    assert all(family["unresolved_search"] for family in families)


def test_one_execution_budget_runs_only_the_primary():
    result, forced = run(tree, max_branches=1)
    assert forced == [()] and not result.complete


@pytest.mark.parametrize("budget", [0, MAX_BRANCHES + 1])
def test_budget_outside_its_range_is_refused(budget):
    with pytest.raises(ValueError):
        alternatives.run_bounded_replays(tree, max_branches=budget)


def test_a_mismatching_replay_stops_and_records_the_unresolved_choice():
    calls = []

    def drifting(plan):
        calls.append(len(plan.forced))
        if not plan.forced:
            return tree(plan)
        # The replay meets a different decision family than its forced prefix expects.
        return (plan.choose("start", "s", [A, E], A),)

    result, _ = run(drifting)
    assert calls == [0, 1]
    assert not result.complete and len(result.failures) == 1 and "prefix differs" in result.failures[0]
    reasons = sorted(family["reason"] for family in result.unresolved_families)
    assert reasons == ["start", "tier1"]  # the failed choice and the never-run alternative both stay unresolved


def test_forced_prefix_must_be_reached():
    plan = alternatives.ReplayChoices(
        (alternatives.PanelChoice("start", "s", (A, B), B), alternatives.PanelChoice("tier1", "t1", (C, D), D))
    )
    assert plan.choose("start", "s", [B, A], A) == B  # the panel set is compared as a set; the forced pick wins
    with pytest.raises(alternatives.ReplayMismatch):
        plan.finish()


def test_seed_refit_choices_are_never_forced():
    def with_seed(plan):
        inner = plan.choose("assembly.join_seed", "c3/seed2/p0", [C, D], C)
        return (inner, plan.choose("start", "s", [A, B], A))

    result, forced = run(with_seed)
    assert forced == [(), (B,)]  # only the serialized start choice is replayed
    assert all(choice.source == "s" for branch in result.branches for choice in branch.choices)
    statuses = {family["status"] for family in result.excluded_families}
    assert statuses == {"unresolved_seed_continuation"}
    assert [family["source_decision"] for family in result.excluded_families] == ["c3/seed2/p0"]


def test_choices_record_the_whole_panel_family():
    plan = alternatives.ReplayChoices()
    assert plan.choose("start", "s", [B, A, B], B) == B  # default kept outside a forced prefix
    (choice,) = plan.observed
    assert choice.panels == (A, B) and choice.selected == B and choice.family == ("start", "s", (A, B))
