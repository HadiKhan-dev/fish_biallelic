"""AJ17: exclusion forwards and two-region bounds (incl. the pair-segment programme).

PanelForwards gives exact V_s(P minus f) for every row f (exact also under ties and duplicate rows), per-sample
birth bounds u_s >= V_s(P + c), and, through moves.lower_bounds, a lower bound on every same-count move's change of
the join score -2 LL (replacements, local, one-sided and splice moves). A bound certifies a skip only if it never
exceeds the truth, so every check here compares a bound with the exact objective of the moved panel computed by the
independent NumPy Viterbi reference. K runs to 6 so that pair exclusions take both the direct and the segment route.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.assembly.join.certify import PanelForwards
from haplotype_reconstruction.science.assembly.join.moves import BIRTH, Moves, lower_bounds
from tests.methods.assembly_aj._builders import random_layout, viterbi

pytestmark = pytest.mark.method_unit("aj17")

PENALTY = 1.5
# Bounds are float64 sums of a few dozen O(1) terms evaluated in another order than the reference: a 1e-9 absolute
# slack is far above reassociation drift and far below the O(0.1) differences between moves.
SLACK = 1e-9


def panel_and_pool(seed, k, founders=(4, 5, 3, 4), bins=(3, 2, 4, 2), samples=7, pool=6):
    rng = np.random.default_rng(seed)
    layout = random_layout(rng, samples, founders, bins)
    paths = set()
    while len(paths) < k + pool:
        paths.add(tuple(int(rng.integers(0, f)) for f in founders))
    paths = sorted(paths, key=lambda p: rng.random())
    rows = np.asarray(sorted(paths[:k]), dtype=np.int64)
    return layout, rows, np.asarray(paths[k:], dtype=np.int64)


def materialise(description, rows, pool):
    """The moved panel of a same-count move description (independent of the search's own helper)."""
    kind, *args = description
    new = rows.copy()
    if kind == "replace":
        founder, candidate = args
        new[founder] = pool[candidate]
    elif kind == "local":
        founder, block, row = args
        new[founder, block] = row
    elif kind == "onesided":
        first, second, boundary = args
        new[first, boundary:] = rows[second, boundary:]
    elif kind == "splice":
        first, second, boundary = args
        new[first, boundary:], new[second, boundary:] = rows[second, boundary:], rows[first, boundary:]
    return new


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("k", [2, 4, 6])
def test_removal_scores_are_exact(seed, k):
    layout, rows, _ = panel_and_pool(seed, k)
    forwards = PanelForwards(layout, rows, PENALTY, layout.total_bins)
    removal = forwards.removal_scores()
    for founder in range(k):
        expected = viterbi(layout, np.delete(rows, founder, axis=0), PENALTY)
        assert_allclose(removal[:, founder], expected, rtol=0, atol=SLACK)


def test_removal_of_a_duplicated_row_keeps_the_panel_value():
    layout, rows, _ = panel_and_pool(7, 3)
    duplicated = np.concatenate([rows, rows[1:2]])  # a seed and its copy, as in a duplicate-seed refit
    removal = PanelForwards(layout, duplicated, PENALTY, layout.total_bins).removal_scores()
    full = viterbi(layout, duplicated, PENALTY)
    assert_allclose(removal[:, 1], full, rtol=0, atol=SLACK)
    assert_allclose(removal[:, 3], full, rtol=0, atol=SLACK)
    assert_allclose(removal[:, 0], viterbi(layout, duplicated[1:], PENALTY), rtol=0, atol=SLACK)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("k", [1, 3, 6])
def test_birth_bounds_never_undershoot(seed, k):
    layout, rows, pool = panel_and_pool(10 + seed, k)
    forwards = PanelForwards(layout, rows, PENALTY, layout.total_bins)
    bounds = forwards.birth_values(pool, layout.offsets[:-1])
    for j, path in enumerate(pool):
        exact = viterbi(layout, np.concatenate([rows, path[None]]), PENALTY)
        assert np.all(bounds[:, j] >= exact - SLACK)
    # Births can only raise a sample's value: the bound is at least V_s(P).
    assert np.all(bounds >= viterbi(layout, rows, PENALTY)[:, None] - SLACK)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("k", [2, 4, 6])
def test_every_move_bound_is_a_lower_bound_on_its_exact_change(seed, k):
    layout, rows, pool = panel_and_pool(20 + seed, k)
    ll = float(viterbi(layout, rows, PENALTY).sum())
    forwards = PanelForwards(layout, rows, PENALTY, layout.total_bins)
    moves = Moves(rows, k + 1)  # capacity for births: they are bounded but never accepted here
    moves.add_pool(pool, 0)
    moves.add_structural(layout.founders.tolist())
    moves.finish()
    to_local = lambda paths: np.asarray(paths, dtype=np.int64).reshape(-1, rows.shape[1])  # noqa: E731
    bounds, sample_bounds = lower_bounds(moves, forwards, ll, to_local, layout.offsets[:-1])
    assert np.all(np.isinf(bounds[moves.kind == BIRTH]))  # count changes are the count step's, never a move
    checked = 0
    for move in np.flatnonzero(moves.kind != BIRTH):
        trial = materialise(moves.description(move), rows, pool)
        exact = viterbi(layout, trial, PENALTY)
        change = -2.0 * (exact.sum() - ll)
        assert bounds[move] <= change + 2 * SLACK, moves.description(move)
        if move in sample_bounds:
            assert np.all(sample_bounds[move] >= exact - SLACK)
        checked += 1
    assert checked == len(moves) - int(np.count_nonzero(moves.kind == BIRTH)) > 0
