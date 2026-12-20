"""AJ32: row geometry (private cells, nearest rows, novelty).

Integer Hamming distances over sites called in both rows (-1 = no call); a cell is private when no other path uses
that row at that block; nearest rows are all equally nearest covered rows (the lowest normally, the highest under
reversal); a novel path has a private cell.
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
    mis = float(((a != c) & both).sum())
    ov = float(both.sum())
    # Laplace-regularized mismatch rate (D06-27): smooth in overlap and eliminates 0-overlap cliff.
    return (mis + geometry._LAPLACE_ALPHA) / (ov + 2.0 * geometry._LAPLACE_ALPHA), int(ov)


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
        expected = tuple(r for r in covered if d[r] <= best + 1e-12)
        assert forward.nearest_options(block, row, covered) == expected
        assert backward.nearest_options(block, row, covered) == expected  # the domain ignores the convention
        assert forward.nearest(block, row, covered) == expected[0]  # lowest row normally
        assert backward.nearest(block, row, covered) == expected[-1]  # highest under reversal


def test_uncalled_sites_never_separate_rows_and_cache_is_keyed_by_cover():
    calls = [np.array([[0, 1, -1, -1], [0, 1, 1, 1], [0, 1, 0, 0], [0, -1, 0, 0], [1, 0, 1, 1]], np.int8)]
    g = geometry.RowGeometry(calls)
    # Rows 1 and 2 both match row 0 on both called sites (0/2 -> Laplace 0.5/3); row 3 has only 1/1 overlap (0.5/2);
    # row 4 mismatches on both called sites (2.5/3). Uncalled sites on row 0 never separate rows 1 and 2.
    assert g.nearest_options(0, 0, (1, 2, 3, 4)) == (1, 2)
    # A different cover is a different question (the cache key holds the whole cover).
    assert g.nearest_options(0, 0, (4,)) == (4,)
    assert g.nearest_options(0, 0, (3, 4)) == (3,)


def test_novel_paths_need_a_private_cell_and_nothing_else():
    panel = [(0, 0), (1, 1), (0, 1)]  # path 2 = row 0 then row 1: a pure mosaic of paths 0 and 1
    assert geometry.novel_paths(panel).tolist() == [True, True, False]
    # Path (2, 0) owns one cell (row 2 at block 0), however close row 2 is to row 0: it is novel, and the count rule
    # decides it on the sequence its few differing sites carry.
    near = [(0, 0), (1, 1), (2, 0)]
    assert geometry.novel_paths(near).tolist() == [True, True, True]
    cover = geometry.covered_rows(np.asarray([(0, 0), (1, 1)]))
    assert not geometry.has_novelty((0, 1), cover)  # every cell covered
    assert geometry.has_novelty((2, 0), cover)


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
