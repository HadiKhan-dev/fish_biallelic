"""LS12: search start, start fit versus incumbent continuation (docs/methods/selection.md#ls12).

Spec: fit the start and compare it with the incumbent under the current context; keep the incumbent fit when the start
reaches an equal panel without improving by more than the decision tolerance; if the incumbent is decisively better,
continue from the incumbent (its own frequencies refitted, kept only for the required improvement).
"""

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.science.selection.parameters import PathSearchParameters
from haplotype_reconstruction.science.selection.search import search_panel

pytestmark = pytest.mark.method_unit("ls12")

CONFIG = PathSearchParameters()


@pytest.fixture(scope="module")
def case():
    rng = np.random.default_rng(800)
    d = B.simulate_block(rng, n=30, length=14, k=3, depth=4.0)
    d["prepared"] = B.prepared(d["gl"], d["observed"], B.intervals(rng, 14))
    d["incumbent"] = search_panel(d["founders"], d["founders"], d["prepared"], CONFIG, reverse=False)
    d["extra"] = rng.integers(0, 2, size=(1, 14))
    return d


def test_start_reaching_the_incumbent_panel_continues_from_the_incumbent(case):
    incumbent = case["incumbent"]
    np.testing.assert_array_equal(incumbent.fit.panel, case["founders"])
    assert incumbent.search_start == "start"
    # Another bank (so the whole-search reuse key differs), the same start: its fit reaches the incumbent's panel.
    bank = np.vstack([case["founders"], case["extra"]])
    outcome = search_panel(case["founders"], bank, case["prepared"], CONFIG, incumbent=incumbent, reverse=False)
    assert outcome.start_was_incumbent_panel
    assert outcome.search_start == "incumbent"
    np.testing.assert_array_equal(outcome.fit.panel, incumbent.fit.panel)


def test_decisively_better_incumbent_replaces_a_poor_start(case):
    incumbent = case["incumbent"]
    poor = case["founders"][:1].copy()  # one founder: its fit is far below the incumbent
    outcome = search_panel(poor, np.empty((0, 14), np.int64), case["prepared"], CONFIG, incumbent=incumbent, reverse=False)
    assert outcome.search_start == "incumbent" and not outcome.start_was_incumbent_panel
    np.testing.assert_array_equal(outcome.fit.panel, incumbent.fit.panel)
    assert outcome.selection_objective >= incumbent.selection_objective - CONFIG.decision_tolerance


def test_without_incumbent_the_search_starts_from_the_start(case):
    poor = case["founders"][:2].copy()
    outcome = search_panel(poor, case["founders"], case["prepared"], CONFIG, reverse=False)
    assert outcome.search_start == "start" and not outcome.start_was_incumbent_panel
