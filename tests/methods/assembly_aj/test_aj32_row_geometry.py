"""AJ32: row geometry (private cells, nearest rows, near identity, novelty).

Integer Hamming distances over sites called in both rows (-1 = no call); a cell is private when no other path uses
that row at that block; nearest rows are all equally nearest covered rows (the lowest normally, the highest under
reversal); near identity is inclusive; a novel path has a private cell and no other path within near_identity.
References below are plain Python over tiny random panels.
"""

import itertools

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.count_rule import geometry

pytestmark = pytest.mark.method_unit("aj32")


def random_calls(rng, blocks=3, founders=5, sites=8, missing=0.2):
    calls = []
    for _ in range(blocks):
        c = rng.integers(0, 2, size=(founders, sites)).astype(np.int8)
        c[rng.random(c.shape) < missing] = -1
        calls.append(c)
    return calls


def distance(a, c):
    both = (a >= 0) & (c >= 0)
    return int(((a != c) & both).sum()), int(both.sum())


@pytest.mark.parametrize("seed", range(6))
def test_private_mask_and_covered_rows_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, 3, size=(5, 4))
    private = geometry.private_mask(rows)
    for i, b in itertools.product(range(5), range(4)):
        assert private[i, b] == (sum(rows[j, b] == rows[i, b] for j in range(5)) == 1)
    assert geometry.covered_rows(rows) == [tuple(sorted(set(rows[:, b].tolist()))) for b in range(4)]
    assert geometry.private_mask(np.zeros((0, 3), int)).shape == (0, 3)


@pytest.mark.parametrize("seed", range(6))
def test_nearest_options_are_all_equally_nearest_called_site_rows(seed):
    rng = np.random.default_rng(10 + seed)
    calls = random_calls(rng)
    forward = geometry.RowGeometry(calls)
    backward = geometry.RowGeometry(calls, reverse=True)
    for block, row in itertools.product(range(3), range(5)):
        covered = tuple(sorted(rng.choice(5, size=3, replace=False).tolist()))
        d = {r: distance(calls[block][row], calls[block][r])[0] for r in covered}
        best = min(d.values())
        expected = tuple(r for r in covered if d[r] == best)
        assert forward.nearest_options(block, row, covered) == expected
        assert backward.nearest_options(block, row, covered) == expected  # the domain ignores the convention
        assert forward.nearest(block, row, covered) == expected[0]  # lowest row normally
        assert backward.nearest(block, row, covered) == expected[-1]  # highest under reversal


def test_uncalled_sites_never_separate_rows_and_cache_is_keyed_by_cover():
    calls = [np.array([[0, 1, -1, -1], [0, 1, 1, 1], [0, -1, 0, 0], [1, 0, 1, 1]], np.int8)]
    g = geometry.RowGeometry(calls)
    # Row 0 agrees with rows 1 and 2 on every site called in both; row 3 differs at both called sites.
    assert g.nearest_options(0, 0, (1, 2, 3)) == (1, 2)
    # A different cover is a different question (the cache key holds the whole cover).
    assert g.nearest_options(0, 0, (3,)) == (3,)
    assert g.nearest_options(0, 0, (2, 3)) == (2,)


@pytest.mark.parametrize("seed", range(4))
def test_span_mismatch_is_the_called_site_rate_and_near_identity_is_inclusive(seed):
    rng = np.random.default_rng(30 + seed)
    calls = random_calls(rng)
    g = geometry.RowGeometry(calls)
    p, q = tuple(rng.integers(0, 5, 3).tolist()), tuple(rng.integers(0, 5, 3).tolist())
    mismatch = called = 0
    for b in range(3):
        m, n = distance(calls[b][p[b]], calls[b][q[b]])
        mismatch, called = mismatch + m, called + n
    rate = mismatch / called if called else 0.0
    assert g.span_mismatch(p, q) == rate  # a ratio of the same two integers: equal by construction
    assert g.near_identical(p, [q], rate + 0.005)
    if rate > 0:
        assert not g.near_identical(p, [q], rate / 2)


def test_near_identity_includes_an_exact_binary_fraction():
    calls = [np.array([[0, 0, 0, 0], [0, 0, 0, 1]], np.int8)]
    geometry_by_row = geometry.RowGeometry(calls)
    assert geometry_by_row.near_identical((0,), [(1,)], 0.25)


def test_span_mismatch_without_shared_calls_is_zero():
    calls = [np.array([[0, -1], [-1, 1]], np.int8)]
    assert geometry.RowGeometry(calls).span_mismatch((0,), (1,)) == 0.0


def test_novel_paths_need_a_private_cell_and_distance_beyond_near_identity():
    calls = [
        np.array([[0] * 10, [1] * 10, [0] * 9 + [1]], np.int8),  # rows 0 and 2 differ at 1 of 10 sites
        np.array([[0] * 10, [1] * 10], np.int8),
    ]
    g = geometry.RowGeometry(calls)
    panel = [(0, 0), (1, 1), (0, 1)]  # path 2 = row 0 then row 1: a pure mosaic of paths 0 and 1
    assert geometry.novel_paths(panel, g, 0.01).tolist() == [True, True, False]
    # Path (2, 0) differs from (0, 0) at 1 of 20 called sites (rate 0.05): novel at 0.01, near-identical at 0.05.
    near = [(0, 0), (1, 1), (2, 0)]
    assert geometry.novel_paths(near, g, 0.01).tolist() == [True, True, True]
    assert geometry.novel_paths(near, g, 0.05).tolist() == [False, True, False]
    cover = geometry.covered_rows(np.asarray([(0, 0), (1, 1)]))
    assert not geometry.has_novelty((0, 1), [(0, 0), (1, 1)], cover, g, 0.01)  # every cell covered
    assert geometry.has_novelty((2, 0), [(0, 0), (1, 1)], cover, g, 0.01)
    assert not geometry.has_novelty((2, 0), [(0, 0), (1, 1)], cover, g, 0.05)


@pytest.mark.parametrize("seed", range(4))
def test_shadow_replaces_only_uncovered_cells_by_nearest_rows(seed):
    rng = np.random.default_rng(50 + seed)
    calls = random_calls(rng, blocks=4, founders=6, sites=6, missing=0.3)
    for reverse in (False, True):
        g = geometry.RowGeometry(calls, reverse=reverse)
        smaller = rng.integers(0, 6, size=(3, 4))
        cover = geometry.covered_rows(smaller)
        path = tuple(rng.integers(0, 6, 4).tolist())
        shadow, lost = geometry.shadow_path(path, cover, g)
        choices, lost_too = geometry.shadow_choices(path, cover, g)
        assert lost == lost_too == sum(path[b] not in cover[b] for b in range(4))
        for b in range(4):
            if path[b] in cover[b]:
                assert shadow[b] == path[b] and choices[b] == (path[b],)
            else:
                assert choices[b] == g.nearest_options(b, path[b], cover[b])
                assert shadow[b] == (choices[b][-1] if reverse else choices[b][0])
                assert set(choices[b]) <= set(cover[b])
