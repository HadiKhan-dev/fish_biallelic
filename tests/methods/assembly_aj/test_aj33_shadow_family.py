"""AJ33: shared sequence-shadow family decision.

The complete Cartesian product of equally nearest shadow rows is evaluated (in canonical product order) only when
it fits shadow_combinations and the total test passes; otherwise only the conventional incumbent (first option of
every block, the last under reversal) is evaluated. Decisions reduce by the smallest (accept_larger, margin,
sequence LOSO margin): exact key ties take the first canonical member, the last under reversal; opposed verdicts
withhold; only a passing total with budget overflow is count_unverified.
"""

import itertools
from dataclasses import dataclass

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.count_rule.criterion import CountCost
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.count_rule.shadow_family import SHADOW_PRIOR, shadow_family_decision

pytestmark = pytest.mark.method_unit("aj33")

# Code terms of the decision (C = 1, t = 0.5 nats), the criterion's own record built directly.
COST = CountCost(3, 1.0, 0.5)
PASSING = (np.full(20, 2.0), np.zeros(20))  # larger, smaller: the total test passes (m = 40 - 20 t - C = 29)
FAILING = (np.zeros(20), np.zeros(20))  # no total gain: the total test fails


@dataclass(frozen=True)
class Sequence:
    margin: float
    loso_margin: float


@dataclass(frozen=True)
class Decision:
    accept_larger: bool
    margin: float
    sequence: Sequence
    label: object = None


class Evaluator:
    """Records which shadows were evaluated; returns decisions from a table keyed by the shadow path."""

    def __init__(self, table):
        self.table = table
        self.calls = []

    def __call__(self, paths, multiple):
        paths = [tuple(path) for path in paths]
        self.calls.append((paths, multiple))
        return [self.table(path) for path in paths]


def decide(choices, larger_smaller, table, *, budget=2048, reverse=False):
    evaluate = Evaluator(table)
    larger, smaller = larger_smaller
    options = []
    decision, details = shadow_family_decision(
        choices, larger, smaller, COST, CountRuleParameters(shadow_combinations=budget), evaluate,
        reverse=reverse, decision_options=options,
    )
    return decision, details, evaluate.calls, options


def accept(path):
    return Decision(True, 1.0, Sequence(1.0, 1.0), path)


CHOICES = ((3,), (0, 2), (1,), (4, 5, 6))


def test_published_prior_name():
    assert SHADOW_PRIOR == "smaller_k+nearest_shadow"


@pytest.mark.parametrize("reverse", [False, True])
def test_admitted_passing_family_is_evaluated_completely_in_canonical_order(reverse):
    decision, details, calls, options = decide(CHOICES, PASSING, accept, reverse=reverse)
    canonical = list(itertools.product(*CHOICES))
    assert calls == [(canonical, True)]  # one call, canonical Cartesian order whatever the convention
    assert details["combinations"] == 6 and details["evaluated"] == 6 and details["complete"]
    assert not details["count_unverified"] and not details["resolved_by_total"] and not details["unresolved"]
    assert details["incumbent_shadow"] == (canonical[-1] if reverse else canonical[0])
    assert len(options) == 6
    # Exact key ties: the first canonical member normally, the last under reversal.
    assert decision.label == (canonical[-1] if reverse else canonical[0])


@pytest.mark.parametrize("reverse", [False, True])
def test_failing_total_evaluates_only_the_conventional_incumbent(reverse):
    decision, details, calls, _ = decide(CHOICES, FAILING, accept, reverse=reverse)
    incumbent = (3, 2, 1, 6) if reverse else (3, 0, 1, 4)
    assert calls == [([incumbent], False)]
    assert details["resolved_by_total"] and details["evaluated"] == 1 and not details["complete"]
    assert not details["count_unverified"]  # a rejected total needs no family: nothing is left unverified


@pytest.mark.parametrize("budget", [5, 1])
def test_budget_overflow_with_a_passing_total_is_count_unverified(budget):
    decision, details, calls, _ = decide(CHOICES, PASSING, accept, budget=budget)
    # D06-06 + m3: budget overflow evaluates a reverse- and chromosome-mirror-symmetric bounded subset
    # up to `budget` (multiple=False) rather than collapsing from 2048 to 1, while still marking
    # count_unverified and incomplete. All 3 reversal orbits of 2x3 CHOICES have size 2, so the
    # largest symmetric subset fitting budget=5 has size 4.
    expected = 4 if budget == 5 else 1
    assert len(calls) == 1 and calls[0][1] is False and len(calls[0][0]) == expected
    assert details["count_unverified"] and not details["complete"] and details["evaluated"] == expected
    assert decision.accept_larger
    if budget == 1:
        assert calls == [([(3, 0, 1, 4)], False)]
        assert decision.label == (3, 0, 1, 4)
    else:
        _, _, calls_rev, _ = decide(
            tuple(tuple(reversed(opts)) for opts in CHOICES), PASSING, accept, budget=budget, reverse=True
        )
        assert set(calls[0][0]) == set(calls_rev[0][0])


def test_budget_is_inclusive():
    _, details, _, _ = decide(CHOICES, PASSING, accept, budget=6)
    assert details["complete"] and not details["count_unverified"]


@pytest.mark.parametrize("reverse", [False, True])
def test_opposed_verdicts_withhold_the_larger_panel(reverse):
    def table(path):
        if path[1] == 2:  # every member through row 2 at block 1 rejects
            return Decision(False, -0.5, Sequence(-0.5, -0.7), path)
        return Decision(True, 0.8, Sequence(0.8, 0.6), path)

    decision, details, _, _ = decide(CHOICES, PASSING, table, reverse=reverse)
    assert details["unresolved"] and details["verdicts"].count(False) == 3
    assert not decision.accept_larger  # the smaller count is already the reduced choice


@pytest.mark.parametrize("reverse", [False, True])
def test_strictly_smaller_keys_win_regardless_of_convention(reverse):
    # The smallest key sits in the middle of the canonical order (member 2), away from both conventions' ends.
    margins = {path: 0.1 * abs(i - 2) for i, path in enumerate(itertools.product(*CHOICES))}
    smallest = list(itertools.product(*CHOICES))[2]

    def table(path):
        return Decision(True, 1.0 + margins[path], Sequence(1.0 + margins[path], 2.0), path)

    decision, details, _, _ = decide(CHOICES, PASSING, table, reverse=reverse)
    assert decision.label == smallest and not details["unresolved"]


def test_loso_margin_breaks_equal_margins():
    canonical = list(itertools.product(*CHOICES))

    def table(path):
        return Decision(True, 1.0, Sequence(1.0, 0.5 if path == canonical[3] else 0.9), path)

    decision, _, _, _ = decide(CHOICES, PASSING, table, reverse=True)
    assert decision.label == canonical[3]


def test_single_member_family_is_complete_without_a_shared_family():
    choices = ((1,), (2,))
    decision, details, calls, _ = decide(choices, PASSING, accept)
    assert calls == [([(1, 2)], False)]  # one member: no shared bootstrap family is needed
    assert details["complete"] and details["combinations"] == 1
