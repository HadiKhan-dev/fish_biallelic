"""AJ18: sparse exact replacement scores.

V_s(P') of a panel with row f replaced by path c is computed only for samples whose move bound exceeds
V_s(P minus f); every other sample keeps V_s(P minus f), which is then exact. Supplying the bulk per-sample bounds
of the move's own removed slot (duplicate paths included) must not change any value. Exactness is checked against
the independent NumPy Viterbi reference of the join objective.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.assembly.join.certify import PanelForwards
from haplotype_reconstruction.science.assembly.join.moves import REPLACE, Moves, lower_bounds, replaced_row
from tests.methods.assembly_aj._builders import random_layout, viterbi

pytestmark = pytest.mark.method_unit("aj18")

PENALTY = 1.0
SLACK = 1e-9  # float64 sums of O(1) terms in another order: far above drift, far below move differences


def setup(seed, rows_spec=None, samples=9, founders=(4, 4, 5), bins=(2, 3, 2)):
    rng = np.random.default_rng(seed)
    layout = random_layout(rng, samples, founders, bins)
    if rows_spec is None:
        rows = np.unique(np.stack([rng.integers(0, f, 4) for f in founders], axis=1), axis=0)
    else:
        rows = np.asarray(rows_spec, dtype=np.int64)
    pool = np.unique(np.stack([rng.integers(0, f, 8) for f in founders], axis=1), axis=0)
    pool = np.asarray([p for p in pool if not any((p == r).all() for r in rows)], dtype=np.int64)
    return layout, rows, pool


@pytest.mark.parametrize("seed", range(5))
def test_replacement_scores_are_exact_and_unscored_samples_keep_the_removal_value(seed):
    layout, rows, pool = setup(seed)
    forwards = PanelForwards(layout, rows, PENALTY, layout.total_bins)
    removal = forwards.removal_scores()
    for founder in range(len(rows)):
        for path in pool:
            trial = rows.copy()
            trial[founder] = path
            values, scored = forwards.replacement_scores(founder, path, trial, removal)
            assert_allclose(values, viterbi(layout, trial, PENALTY), rtol=0, atol=SLACK)
            # Samples left unscored hold V_s(P minus f) itself (copied, so equal by construction).
            assert np.count_nonzero(values != removal[:, founder]) <= scored <= layout.samples


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("duplicate", [False, True])
def test_bulk_bounds_of_the_matching_slot_change_nothing(seed, duplicate):
    layout, rows, pool = setup(100 + seed)
    if duplicate:
        rows = np.concatenate([rows, rows[:1]])  # P plus a copy of its first path (a duplicate-seed refit)
    ll = float(viterbi(layout, rows, PENALTY).sum())
    forwards = PanelForwards(layout, rows, PENALTY, layout.total_bins)
    removal = forwards.removal_scores()
    moves = Moves(rows, len(rows))
    moves.add_pool(pool, 0)
    moves.finish()
    to_local = lambda paths: np.asarray(paths, dtype=np.int64).reshape(-1, rows.shape[1])  # noqa: E731
    bounds, sample_bounds = lower_bounds(moves, forwards, ll, to_local, layout.offsets[:-1])
    used = 0
    for move in np.flatnonzero(moves.kind == REPLACE):
        _, founder, candidate = moves.description(move)
        slot = replaced_row(moves, move)
        assert slot == founder
        trial = rows.copy()
        trial[founder] = pool[candidate]
        vector = sample_bounds.get(int(move))
        plain, _ = forwards.replacement_scores(founder, pool[candidate], trial, removal)
        bounded, _ = forwards.replacement_scores(founder, pool[candidate], trial, removal, vector)
        assert_allclose(bounded, plain, rtol=0, atol=SLACK)
        assert_allclose(bounded, viterbi(layout, trial, PENALTY), rtol=0, atol=SLACK)
        used += vector is not None
    if duplicate:
        # Replacing either copy of the duplicated path yields the same panel content and the same exact values.
        k = len(rows) - 1
        for path in pool[:3]:
            first, last = rows.copy(), rows.copy()
            first[0], last[k] = path, path
            a, _ = forwards.replacement_scores(0, path, first, removal)
            b, _ = forwards.replacement_scores(k, path, last, removal)
            assert_allclose(a, b, rtol=0, atol=SLACK)


def test_one_path_panel_scores_every_sample():
    layout, _, pool = setup(9)
    rows = np.asarray([[0, 1, 2]])
    forwards = PanelForwards(layout, rows, PENALTY, layout.total_bins)
    removal = forwards.removal_scores()
    assert np.all(np.isneginf(removal))  # P minus f is empty
    trial = pool[:1].copy()
    values, scored = forwards.replacement_scores(0, pool[0], trial, removal)
    assert scored == layout.samples
    assert_allclose(values, viterbi(layout, trial, PENALTY), rtol=0, atol=SLACK)
