"""Independent diploid sums for the mesh nomination, before full chromosome scoring."""

from itertools import product
from math import prod

import numpy as np
import pytest

from haploom.local import LargerPanel
from haploom.path_beam import beam
from haploom.path_roster import _charges, _greedy, _panel, roster


def _exact(tables, words):
    # Draw either an entire named word, or an independent local name at
    # every child for the one unnamed partner. Sum both ordered copies.
    size = len(words)+1
    joint = np.zeros((len(tables[0]), size, size))
    for i, j in product(range(size), repeat=2):
        def entry(b, t):
            x = words[i, b] if i < size-1 else slice(None)
            y = words[j, b] if j < size-1 else slice(None)
            return t[:, x, y].reshape(len(t), -1).mean(axis=1)
        joint[:, i, j] = prod(entry(b, t) for b, t in enumerate(tables))
    total = joint.sum(axis=(1, 2))
    counts = .5 + 2.*(joint[:, :-1].sum(axis=2)/total[:, None]).sum(axis=0)
    return np.log(total/size**2).sum(), counts/counts.sum()


def _close(a, b):
    # Different summation orders are immaterial below this log-score scale.
    np.testing.assert_allclose(a, b, rtol=1.e-9, atol=1.e-9)


def _evidence(words, widths, pairs):
    tables = []
    for b, k in enumerate(widths):
        a, c = words[pairs, b].T
        values = np.zeros((len(pairs), k, k))
        values[np.arange(len(a)), a, c] = values[np.arange(len(a)), c, a] = 1.
        tables.append(values)
    return tables


def test_all_greedy_steps_against_rebuilt_diploid_mixtures():
    rng = np.random.default_rng(6179)
    widths = [2, 3, 2]
    tables = []
    for k in widths:
        t = rng.random((16, k, k))
        t += t.swapaxes(1, 2)
        tables.append(t/t.max(axis=(1, 2), keepdims=True))
    pool = beam(widths, {}, 16)
    costs = _charges(widths, len(pool.paths), len(tables[0]))
    order, scores = [], []
    for _ in pool.paths:
        choices = [i for i in range(len(pool.paths)) if i not in order]
        candidates = [_exact(tables, pool.paths[order+[i]])[0] for i in choices]
        order.append(choices[int(np.argmax(candidates))])
        scores.append(max(candidates)-costs[len(order)-1])
    winner = int(np.argmax(scores))
    selected, score, *_ = _greedy(tables, pool, costs, len(pool.paths), map)
    np.testing.assert_array_equal(selected, order[:winner+1])
    _close(score, scores[winner])
    for k in (1, 3, len(pool.paths)):
        words = pool.paths[order[:k]]
        ll, weights = _panel(tables, words)
        expected, frequency = _exact(tables, words)
        _close(ll, expected)
        _close(weights, frequency)


@pytest.mark.parametrize("damage", [False, True])
def test_can_reuse_shared_rows_and_leave_false_local_names_unused(damage):
    widths = [5, 2, 3]
    words = np.array([[0, 0, 0], [1, 0, 1], [2, 1, 1], [3, 1, 2]])
    pairs = np.tile(list(product(range(len(words)), repeat=2)), (6, 1))
    tables = _evidence(words, widths, pairs)
    if damage:
        # Some one-sided contamination and one genuinely unsupported flank.
        tables[0][0, 4, 4] = 1.
        tables[2][1] = 1.
    pool = beam(widths, {}, 32)
    with pytest.raises(LargerPanel) as need:
        roster(tables, pool, room=3)
    assert need.value.args[0] == 4
    ix, weights, detail = roster(tables, pool)
    assert sorted(map(tuple, pool.paths[ix])) == list(map(tuple, words))
    assert detail["count"] == 4 and np.all(weights > 0.)
    _close(weights, _exact(tables, pool.paths[ix])[1])
    reverse = beam(widths[::-1], {}, 32)
    rx, rw, _ = roster(tables[::-1], reverse)
    restored = reverse.paths[rx, ::-1]
    reorder = [next(i for i, p in enumerate(restored) if np.array_equal(p,w)) for w in pool.paths[ix]]
    _close(weights, rw[reorder])
    # Apply independent local permutations, with duplicate middle rows.
    random = np.random.default_rng(90)
    order = [random.permutation(k) for k in widths]
    renamed = [t[:, u][:, :, u] for t, u in zip(tables, order, strict=True)]
    ri, _, _ = roster(renamed, pool)
    restored = np.stack([u[row] for u, row in zip(order, pool.paths[ri].T, strict=True)], axis=1)
    assert sorted(map(tuple, restored)) == list(map(tuple, words))


def test_heterozygotes_alone_can_bridge_an_uninformative_middle():
    words = np.array([[0, 0, 2], [1, 0, 0], [2, 0, 3], [3, 0, 1]])
    widths = [4, 1, 4]
    pairs = np.tile([(i,j) for i in range(4) for j in range(i)], (12, 1))
    tables = _evidence(words, widths, pairs)
    pool = beam(widths, {}, 16)
    ix, _, _ = roster(tables, pool)
    assert sorted(map(tuple, pool.paths[ix])) == list(map(tuple, words))


def test_tied_beam_cut_requests_more_paths_without_claiming_a_choice():
    widths = [3, 2, 3]
    pool = beam(widths, {}, 1)
    tables = [np.ones((4,k,k)) for k in widths]
    _, _, detail = roster(tables, pool)
    assert detail["ties"] and not detail["unique"]
    assert detail["saturated"] and detail["widen"] and detail["overrides"]


def test_thirty_distinct_chromosomes_through_one_shared_label():
    k = 30
    widths = [k, 1, k]
    words = np.array([(i, 0, k-1-i) for i in range(k)])
    pairs = np.tile([(i, (i+j)%k) for i in range(k) for j in (0, 1)], (2,1))
    tables = _evidence(words, widths, pairs)
    pool = beam(widths, {}, k)
    assert len(pool.paths) == k*k
    ix, weights, detail = roster(tables, pool)
    assert sorted(map(tuple, pool.paths[ix])) == list(map(tuple, words))
    _close(weights, np.full(k, 1./k))
    assert detail["examined"] <= sum(widths)
    assert detail["reason"] == "bound" and not detail["omitted"]
    assert not detail["widen"] and not detail["saturated"]


@pytest.mark.parametrize("room", [1, 4, 8, 30, 32, 64])
@pytest.mark.parametrize("bins", [1, 7, 137, 293, 2048])
def test_provisional_width_fits_the_granted_pair_planes_and_lane(room, bins):
    from haploom import path_hierarchy, path_sum

    limit = path_hierarchy._pricing_room(bins, room)
    scratch = path_sum.scratch_bytes(bins, room+1, swaps=True)

    def fits(k):
        return 2*(k+1)**2 <= 4*(room+1)**2 and path_sum.scratch_bytes(bins, k+1) <= scratch

    assert limit >= room and fits(limit) and not fits(limit+1)
    if bins == 293 and room == 32:
        # One real parent considered 39 words but only selected 30.
        assert limit >= 39


def test_full_search_must_still_reserve_the_winning_width():
    from haploom import path_hierarchy as hierarchy, path_search

    # All six complete words are observed as homozygotes. The
    # widened price fits, but the true winner needs a larger grant.
    words = np.asarray([(i, j) for i in range(3) for j in range(3) if i != j])
    truth = np.repeat(words, 12, axis=0)
    counts = np.full(40, 3)
    bins = len(counts)
    axis = np.arange(bins)*1.e-5
    terms = []
    for t, k in enumerate(counts):
        mismatch = (truth[:, t//20, None] != np.arange(k+1)).astype(float)
        terms.append(-2.*(mismatch[:, :, None]+mismatch[:, None, :]).reshape(len(truth), -1))
    pairs = np.column_stack(terms)
    transfer = np.repeat(pairs[..., None]-np.log(2.), 2, axis=2)
    grid = path_search.Grid(pairs, np.r_[0, np.cumsum((counts+1)**2)], counts,
                            -np.expm1(-2.*np.diff(axis)), np.array([[0, 20], [20, bins]]),
                            np.arange(bins), .005, transfer)
    children = list(hierarchy._leaves(grid))
    assert hierarchy._pricing_room(bins, 5) >= 6

    def nominate(room):
        return hierarchy._nominations(grid, grid, children, axis, 1, np.arange(len(truth)), room)[0]

    with pytest.raises(LargerPanel) as need:
        nominate(5)
    assert need.value.args[0] == 6
    expected = np.repeat(words, 20, axis=1)
    assert path_search._signature(nominate(6).paths) == path_search._signature(expected.T)
