"""LS11: round winner, same-panel representative, climb stop and round backstop (docs/methods/selection.md#ls11).

Spec: check the count-dependent round backstop (round_backstop_base + round_backstop_per_founder x ceil(log2(max(2, K)))); rank trial
objectives in tie classes with count, content and trial-order secondary rules; choose a stable same-panel proposal
representative (KIND_ORDER drop, merge, add); stop unless the winner improves the incumbent by more than the decision
tolerance.
"""

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.science.selection.objective import selection_objective
from haplotype_reconstruction.science.selection.parameters import KIND_ORDER, PathSearchParameters
from haplotype_reconstruction.science.selection.search import search_panel

pytestmark = pytest.mark.method_unit("ls11")


def _case(seed, k=3, n=30, length=16, depth=4.0):
    rng = np.random.default_rng(700 + seed)
    d = B.simulate_block(rng, n=n, length=length, k=k, depth=depth)
    d["prepared"] = B.prepared(d["gl"], d["observed"], B.intervals(rng, length))
    return d, rng


def test_round_backstop_is_count_dependent_and_reported():
    config = PathSearchParameters()
    assert [config.round_backstop(k) for k in (1, 3, 30)] == [10, 12, 18]  # documented 8 + 2*ceil(log2(max(2, K)))
    d, _rng = _case(0)
    zero = PathSearchParameters(round_backstop_base=0, round_backstop_per_founder=0)
    outcome = search_panel(d["founders"], d["founders"], d["prepared"], zero, reverse=False)
    assert outcome.round_backstop and outcome.trace == ()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_climb_stops_at_the_first_round_without_a_decisive_gain(seed):
    """From a start with a spurious extra row (K + 1), the climb takes rounds while the winner gains more than the
    decision tolerance and stops at the first round whose winner does not."""
    d, rng = _case(seed)
    extra = rng.integers(0, 2, size=d["founders"].shape[1])
    start = np.vstack([d["founders"], extra])
    config = PathSearchParameters()
    outcome = search_panel(start, start, d["prepared"], config, reverse=False)
    tolerance = config.decision_tolerance
    assert not outcome.round_backstop
    gains = [round_.gain for round_ in outcome.trace]
    assert all(g > tolerance for g in gains[:-1]) and gains[-1] <= tolerance
    assert outcome.trace[0].kind in KIND_ORDER and outcome.trace[0].old_k == 4
    np.testing.assert_array_equal(outcome.fit.panel, d["founders"])  # the spurious row is dropped or merged away
    np.testing.assert_allclose(outcome.selection_objective, selection_objective(outcome.fit, None), rtol=1e-9)
    assert outcome.free_rows == len(outcome.fit.panel)  # no context: every row is free


def test_same_panel_representative_priority():
    assert KIND_ORDER == {"drop": 0, "merge": 1, "add": 2}  # the documented representative priority
