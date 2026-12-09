"""AJ24: count cycles, born-path freeze and count-state revisits.

pre_cycle_count: a deletion from ``larger`` of a path the same search added closes a cycle; the cycle began where
the count last stood without falling below larger - 1 afterwards; if that count is >= larger and first fell to
larger - 1 by a count decision (not a sequence-less cleanup), that count is returned, otherwise larger - 1.
Born tags follow same-count edits (a tagged path replaced in an edit tags every new path); a death or birth that
returns to a panel held after an earlier count change freezes births and counts one revisit.
"""

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.count_rule.criterion import pre_cycle_count
from haplotype_reconstruction.science.assembly.join.count_step import apply_same_count, note_count_state
from haplotype_reconstruction.science.assembly.orders import panel_key
from tests.methods.assembly_aj._builders import design, run_join, stage_events

pytestmark = pytest.mark.method_unit("aj24")


def reference_origin(history, larger, structural=frozenset()):
    """The cycle's starting count, from the documented rule (independent of the implementation's loop)."""
    start = len(history) - 1
    while start > 0 and min(history[start - 1 :]) >= larger - 1:
        start -= 1
    origin = history[start]
    if origin < larger:
        return larger - 1
    for step in range(start + 1, len(history)):
        if history[step] == larger - 1 and history[step - 1] >= larger:
            return larger - 1 if step in structural else origin
    # The count never fell to larger - 1 before the closing deletion: the documentation does not say which case
    # this is (see RESULT.md, DOC aj24); callers skip it.
    return None


@pytest.mark.parametrize(
    "history, structural, expected",
    [
        ([3, 4], (), 3),  # began by adding: larger - 1
        ([5, 4, 5], (), 5),  # began by a decided deletion 5 -> 4
        ([5, 4, 5], (1,), 4),  # the first fall removed a path without sequence: not a decision
        ([6, 5, 4, 5], (), 6),
        ([3, 4, 5, 4, 5], (), 4),
        ([2, 3, 4, 5], (), 4),
    ],
)
def test_pre_cycle_count_documented_cases(history, structural, expected):
    assert pre_cycle_count(history, history[-1], frozenset(structural)) == expected


@pytest.mark.parametrize("seed", range(10))
def test_pre_cycle_count_agrees_with_the_rule_on_random_histories(seed):
    rng = np.random.default_rng(seed)
    for _ in range(50):
        history = [int(rng.integers(3, 8))]
        for _ in range(int(rng.integers(1, 9))):
            history.append(max(1, history[-1] + int(rng.choice([-1, 1]))))
        structural = frozenset(int(i) for i in np.flatnonzero(rng.random(len(history)) < 0.3) if i > 0)
        larger = history[-1]
        expected = reference_origin(history, larger, structural)
        if expected is not None:
            assert pre_cycle_count(history, larger, structural) == expected


class Search:
    """The part of the search state the tag and revisit rules read (the documented SearchState fields)."""

    def __init__(self, selected, born=()):
        self.selected = sorted(selected)
        self.born = set(born)
        self.count_states = set()
        self.births_frozen = False
        self.count = dict(state_revisits=0)
        self.events = []

    def set_panel(self, panel, scores, likelihood):
        self.selected = sorted(panel)
        self.baseline_scores = scores
        self.likelihood = likelihood


def test_born_tags_survive_unchanged_paths_and_follow_replaced_ones():
    a, b, c, d, e = (0, 0), (1, 1), (2, 2), (3, 3), (4, 4)
    search = Search([a, b, c], born=[b])
    apply_same_count(search, [a, b, d], np.zeros(2))  # untagged c replaced: b keeps its tag, d is untagged
    assert search.born == {b}
    apply_same_count(search, [a, e, d], np.zeros(2))  # tagged b replaced: the new path inherits
    assert search.born == {e}
    # A multi-path edit replacing a tagged path tags every new path (slot correspondence is not identifiable).
    apply_same_count(search, [b, c, d], np.zeros(2))
    assert search.born == {b, c}
    assert search.selected == [b, c, d] and search.likelihood == 0.0


def test_revisiting_a_count_state_freezes_births_once():
    search = Search([(0, 0), (1, 1)])
    note_count_state(search, "death")
    assert not search.births_frozen and search.count["state_revisits"] == 0
    search.set_panel([(1, 1), (0, 0)], None, 0.0)  # the same panel in another slot order
    note_count_state(search, "death")
    assert search.births_frozen and search.count["state_revisits"] == 1
    assert search.events[-1]["stage"] == "count_revisit"
    note_count_state(search, "death")  # already frozen: not counted again
    assert search.count["state_revisits"] == 1
    assert panel_key(search.selected) in search.count_states


def count_history(summary):
    """Panel sizes at the start and after every accepted count change, and the cleanup (pure-mosaic) steps."""
    history, structural = [summary.count.start_size], set()
    for event in summary.events:
        if event.get("stage") == "count_death" and event["deleted"]:
            history.append(history[-1] - 1)
            if event["pure_mosaic"]:
                structural.add(len(history) - 1)
            event["_history"] = (list(history[:-1]), frozenset(structural))
        elif event.get("stage") == "count_birth" and event["accepted"] is not None:
            history.append(history[-1] + 1)
    return history


# Joins whose searches close count cycles (a born path deleted again). Under the path-code rule (aj30) a spurious
# birth that a later death undoes is rare: of 200 seeds of this merged six-founder design only these two close a
# cycle (neither undecided), and none of 30-100 seeds of each unmerged or smaller design scanned does. The founder
# gate (aj37) withholds seed 24's spurious birth, so the cycle bookkeeping is checked on the path-code rule alone
# (the gate removed), and the gate's effect on seed 24 separately.
CYCLING = [("bigmerge", 24), ("bigmerge", 49)]
DESIGNS = dict(bigmerge=dict(blocks=6, founders=6, samples=80, recomb=0.3, merge=True))


def without_founder_gate(monkeypatch):
    from haplotype_reconstruction.science.assembly.hierarchy import batch

    monkeypatch.setattr(batch, "founder_gate", lambda *args, **kwargs: None)


def test_founder_gate_withholds_the_spurious_birth_of_a_cycle():
    task, evidence, _ = design(24, **DESIGNS["bigmerge"])
    count = run_join(task, evidence).summary.count
    assert count.births == 0 and count.cycles == 0


@pytest.mark.parametrize("name, seed", CYCLING)
def test_cycle_records_follow_the_rule(name, seed, monkeypatch):
    without_founder_gate(monkeypatch)
    task, evidence, _ = design(seed, **DESIGNS[name])
    summary = run_join(task, evidence).summary
    count = summary.count
    assert count.seed_births == 0 and count.state_revisits == 0  # every count change is a pool birth or a death
    assert count.cycles >= 1  # the design closes a cycle
    history = count_history(summary)
    assert history[-1] == summary.final_panel_size
    deaths = stage_events(summary, "count_death")
    tagged = [event for event in deaths if event["deleted"] and event["tagged"]]
    assert len(tagged) == count.cycles
    assert count.births_frozen  # deleting a born path stops births
    first_cycle = summary.events.index(tagged[0])
    assert not [e for e in summary.events[first_cycle:] if e.get("stage") == "count_birth" and e["accepted"]]
    undecided = 0
    for event in tagged:
        if event["pure_mosaic"]:
            continue
        before, structural = event["_history"]
        larger = event["panel_size"]
        assert before[-1] == larger
        expected_origin = reference_origin(before, larger, structural)
        if expected_origin is not None:
            assert event["cycle_start_size"] == expected_origin
        expected = event["cycle_start_size"] >= larger and event["ambiguous"]
        assert event.get("cycle_undecided", False) == expected
        undecided += expected
    assert undecided == count.cycles_undecided
