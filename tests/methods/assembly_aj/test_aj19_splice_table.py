"""AJ19: suffix-exchange (splice) table and the selected splice's forward rescore.

The table holds, per sample, boundary b (exchange on blocks b..B-1) and strict pair a < c, the exact join value of
the panel with the suffixes of paths a and c exchanged; rows keep their slots (duplicates included). The search
uses the table for admission, then rescores the selected splice by the ordinary forward of its sorted panel, so
the accepted baseline is the full score itself.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.assembly import orders
from haplotype_reconstruction.science.assembly.join import objective
from haplotype_reconstruction.science.assembly.join.splice import pair_column, splice_scores
from tests.methods.assembly_aj._builders import design, random_layout, search_for, viterbi

pytestmark = pytest.mark.method_unit("aj19")

PENALTY = 1.2
SLACK = 1e-9  # prefix/suffix sums are reassociated sums of O(1) terms: far above drift, far below move gaps


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("k, duplicate", [(2, False), (4, False), (5, True)])
def test_table_equals_the_exchanged_panels_value(seed, k, duplicate):
    rng = np.random.default_rng(seed)
    founders, bins = (4, 3, 5, 4), (2, 3, 1, 2)
    layout = random_layout(rng, 6, founders, bins)
    rows = np.stack([rng.integers(0, f, k) for f in founders], axis=1)
    if duplicate:
        rows[-1] = rows[0]
    table = splice_scores(layout, rows, PENALTY)
    assert table.shape == (6, len(founders) - 1, k * (k - 1) // 2)
    for boundary in range(1, len(founders)):
        for a in range(k):
            for c in range(a + 1, k):
                trial = rows.copy()
                trial[a, boundary:], trial[c, boundary:] = rows[c, boundary:], rows[a, boundary:]
                expected = viterbi(layout, trial, PENALTY)
                assert_allclose(table[:, boundary - 1, pair_column(k, a, c)], expected, rtol=0, atol=SLACK)


def test_pair_columns_enumerate_strict_pairs_in_order():
    k = 5
    columns = [pair_column(k, a, c) for a in range(k) for c in range(a + 1, k)]
    assert columns == list(range(k * (k - 1) // 2))


def test_selected_splice_is_rescored_by_the_full_forward():
    task, evidence, truth = design(3, decoys=0)
    search = search_for(task, evidence)
    # The truth with the suffixes of two founders exchanged from block 2 on: one splice restores it.
    panel = [list(path) for path in truth]
    panel[0][2:], panel[1][2:] = panel[1][2:], panel[0][2:]
    panel = orders.sort_panel(panel)
    scores = objective.panel_scores(search.layout, np.asarray(panel), search.penalty)
    best, record, _ = search.certify(panel, search.candidates, 0, True, search.capacity, panel_ll=float(scores.sum()))
    assert best is not None and record["accepted"].startswith("('splice'")
    trial = orders.sort_panel(best[3])
    assert trial == truth
    full = objective.panel_scores(search.layout, np.asarray(trial), search.penalty)
    # The accepted payload is the ordinary forward score of the sorted panel (not the table's reassociated value);
    # tolerance above float ULP/FMA/SIMD drift, well below any move difference.
    assert_allclose(best[4][0], float(full.sum()), rtol=1e-9, atol=1e-10)
    assert_allclose(best[4][1], full, rtol=1e-9, atol=1e-10)
    assert_allclose(best[0], -2.0 * float(full.sum()) + 2.0 * float(scores.sum()), rtol=1e-9, atol=1e-10)
