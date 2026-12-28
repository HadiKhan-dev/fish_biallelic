"""Independent candidate enumeration and reversal tests for endpoint search."""
from itertools import combinations, product
from math import fsum

import numpy as np
import pytest

from haploom.path_beam import beam, score_paths
from haploom.path_search import _SCORE_TOLERANCE as TOL


def _direct(path, edges, horizon):
    # Explicitly average incoming and outgoing weighted rates at each endpoint.
    total = []
    for b in range(len(path)):
        for direction in (0, 1):
            incident = [(i, j) for i, j in edges if (i, j)[direction] == b]
            weights = [1. if horizon is None else max(0., (horizon+1.-j+i)/horizon)**2
                       for i, j in incident]
            normalizer = fsum(weights)
            if normalizer:
                terms = (w*edges[i, j][path[i], path[j]] for w, (i, j) in zip(weights, incident))
                total.append(.5*fsum(terms)/normalizer)
    return fsum(total)


def _edges(widths):
    rng = np.random.default_rng(73)
    return {(i, j): np.log(rng.uniform(.005, .999, (widths[i], widths[j])))
            for i, j in combinations(range(len(widths)), 2)}


def _same(values, expected):
    # Different summation orders can vary below the beam score tolerance.
    np.testing.assert_allclose(values, expected, rtol=1.e-9, atol=1.e-9)


@pytest.mark.parametrize("horizon", [None, 1., 1.375, 2., 3.625])
def test_all_paths_are_scored_once_on_the_same_scale(horizon):
    widths = (2, 3, 2, 2)
    edges = _edges(widths)
    del edges[1, 3]
    expected = {row: _direct(row, edges, horizon) for row in product(*map(range, widths))}
    got = beam(widths, edges, quota=24, horizon=horizon)
    assert not got.truncated and not got.ties
    assert got.paths.dtype == np.int64 and got.scores.dtype == np.float64
    assert len(got.paths) == len(expected) and set(map(tuple, got.paths)) == expected.keys()
    assert np.all(np.diff(got.scores) <= TOL)
    _same(got.scores, [expected[tuple(row)] for row in got.paths])
    _same(score_paths(got.paths, widths, edges, horizon=horizon), got.scores)


def test_reversal_changes_neither_admitted_paths_nor_priorities():
    widths = (5, 4, 3, 2, 5)
    edges = _edges(widths)
    overrides = {(0, 3): 3, (1, 2): 5}
    s = len(widths)-1
    mirror = {(s-j, s-i): matrix.T for (i, j), matrix in edges.items()}
    result = beam(widths, edges, 2, horizon=2.57, overrides=overrides)
    other = beam(widths[::-1], mirror, 2, horizon=2.57,
                 overrides={(s-i, r): n for (i, r), n in overrides.items()})
    assert result.truncated and result.forward == other.reverse and result.reverse == other.forward
    assert len(result.paths) == len(other.paths)
    values = {tuple(p[::-1]): x for p, x in zip(other.paths, other.scores)}
    _same(result.scores, [values[tuple(row)] for row in result.paths])
    assert result.tested == other.tested
    assert {c.direction for c in result.cuts} == {-1, 1}
    assert {c.revisit for c in result.cuts} == {True, False}
    assert all(c.kept <= c.quota == overrides.get((c.column, c.row), 2) for c in result.cuts)
    # Relabel each dictionary with no exact or numerical ties in its cutoff.
    reordered = {key: m[::-1, ::-1] for key, m in edges.items()}
    renamed = beam(widths, reordered, 2, horizon=2.57,
                   overrides={(i, widths[i]-1-r): n for (i, r), n in overrides.items()})
    np.testing.assert_array_equal(result.paths, np.asarray(widths)-1-renamed.paths)
    _same(result.scores, renamed.scores)


def test_reused_middle_needs_distinct_pasts_and_the_outer_link():
    widths = (2, 1, 1, 2)
    # Both pasts lead into the same inner word. The 1--1 history is
    # weak on either isolated flank, but the skip link rejects crossing.
    edges = {(0, 1): np.array([[0.], [-.2]]), (1, 2): np.zeros((1, 1)),
             (2, 3): np.array([[0., -.2]]), (0, 3): np.array([[0., -7.], [-7., -.1]])}
    missed = beam(widths, edges, 1)
    assert (1, 0, 0, 1) not in set(map(tuple, missed.paths))
    restored = beam(widths, edges, 1, overrides={(1, 0): 2, (2, 0): 2})
    rows = np.array([[0, 0, 0, 0], [1, 0, 0, 1], [0, 0, 0, 1], [1, 0, 0, 0]])
    assert set(map(tuple, rows[:2])).issubset(map(tuple, restored.paths))
    for horizon, target in ((1., 0.), (None, 6.95)):
        values = score_paths(rows, widths, edges, horizon=horizon)
        _same(sum(values[:2])-sum(values[2:]), target)


def test_anchored_cutoff_does_not_chain_ties_or_hide_omitted_rows():
    edges = {(0, 1): -TOL*np.array([[0.], [.6], [1.2]])}
    clipped = beam((3, 1), edges, quota=1)
    assert clipped.truncated and clipped.ties
    assert all(c.column == 1 and c.row == 0 for c in clipped.ties)
    # A single incoming role can occur twice, independently of the
    # number of directions or sweep passes that hit its quota.
    assert clipped.pressure([0, 1]) == {(1, 0): 2}
    exact = beam((3, 1), edges, quota=2)
    assert exact.truncated and not exact.ties
    assert not beam((3, 1), edges, quota=1, overrides={(1, 0): 3}).truncated


def test_constant_aliases_keep_every_endpoint_and_reverse_ties():
    widths = (3, 2, 4, 1)
    a, b = beam(widths, {}, 1), beam(widths[::-1], {}, 1)
    assert a.ties and a.truncated
    assert set(map(tuple, a.paths)) == set(map(tuple, b.paths[:, ::-1]))
    for j, width in enumerate(widths):
        assert set(a.paths[:, j]) == set(range(width))
    _same(a.scores, 0.)
    singleton = beam((30,), {})
    np.testing.assert_array_equal(singleton.paths[:, 0], np.arange(30))
