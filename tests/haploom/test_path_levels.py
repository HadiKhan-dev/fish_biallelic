"""Support and symmetry of the ordered hierarchy on the actual Grid layout."""

from typing import NamedTuple

import numpy as np

from haploom import path_levels as levels
from haploom.path_search import Grid


class Child(NamedTuple):
    lo: int
    hi: int


def _grid(seen, reset=None):
    n, samples = seen.shape
    rows = np.full(n, 2)
    transfer = np.zeros((samples, n, 9, 2))
    transfer[:, :, 0, :] = seen.T[:, :, None]
    pair = transfer[:, :, :, 0].reshape(samples, -1).copy()
    if reset is None:
        reset = np.zeros(n-1)
    ix = np.arange(n)
    return Grid(pair, 9*np.arange(n+1), rows, reset, np.column_stack((ix, ix+1)),
                ix, .01, transfer.reshape(samples, -1, 2))


def _start(n):
    return [Child(i, i+1) for i in range(n)]


def _next(plan, children):
    return [Child(children[lo].lo, children[hi-1].hi) for lo, hi in plan]


def _check(plan, seen):
    last = 0
    for lo, hi in plan:
        assert lo == last and 1 <= hi-lo <= 10
        mask = seen[lo:hi]
        ok = np.flatnonzero(mask.sum(0) >= min(2, len(mask)))
        np.testing.assert_array_equal(plan.samples(lo, hi), ok)
        for i in range(lo+1, hi):
            x = np.count_nonzero(seen[lo:i].any(0) & seen[i:hi].any(0))
            assert x == plan.boundaries[i-1].joint and x > 0
        last = hi
    assert last == len(seen)


def test_rows_samples_and_reflection():
    rng = np.random.default_rng(151)
    for n in [2, 3, 4, 10, 11, 20, *range(21, 58)]:
        seen = rng.uniform(size=(n, 6)) < .33
        reset = (rng.uniform(size=n-1) < .03).astype(float)
        plan = levels.batches(_grid(seen, reset), _start(n), 1)
        flipped = levels.batches(_grid(seen[::-1], reset[::-1]), _start(n), 1)
        assert plan.ranges == tuple((n-hi, n-lo) for lo, hi in reversed(flipped.ranges))
        assert plan.unresolved == tuple(n-i for i in reversed(flipped.unresolved))
        _check(plan, seen)
        assert len(plan.boundaries) == n-1
        np.testing.assert_array_equal([e.adjacent for e in plan.boundaries],
                                      (seen[1:] & seen[:-1]).sum(axis=1))
        for p, q in zip(plan.boundaries, reversed(flipped.boundaries)):
            assert (p.joint, p.spanning, p.reset) == (q.joint, q.spanning, q.reset)


def test_sparse_bridges_return_at_parent_and_full_resets_never_join():
    x = np.zeros((20, 4), bool)
    x[[0, 6], 0] = x[[7, 12], 1] = x[[13, 19], 2] = x[[1, 17], 3] = True
    g = _grid(x)
    children = _start(20)
    plan = levels.batches(g, children, 1)
    assert plan.ranges == ((0, 7), (7, 13), (13, 20))
    assert not plan.done and not plan.unresolved
    _check(plan, x)
    updated = _next(plan, children)
    upper = levels.batches(g, updated, 2)
    assert upper.ranges == ((0, 3),)
    assert all(e.joint == e.spanning == 1 and e.adjacent == 0 for e in upper.boundaries)
    assert [e.cut for e in upper.boundaries] == [7, 13]
    np.testing.assert_array_equal(upper.samples(0, 3), [3])
    # A zero genetic interval permits a join. An independent redraw splits the span.
    g.reset[6] = 1.
    blocked = levels.batches(g, updated, 2)
    assert blocked.done and blocked.unresolved == (7, 13)
    assert all(e.reset for e in blocked.boundaries)


def test_unavailable_signal_and_an_unreachable_bridge_remain_visible():
    x = np.zeros((12, 2), bool)
    x[[0, -1], 0] = True
    p = levels.batches(_grid(x), _start(12), 1)
    assert p.done and p.unresolved == tuple(range(1, 12))
    assert all(e.spanning == 1 and not e.reset and not e.joint for e in p.boundaries)
    x[:] = False
    g = _grid(x)
    g.transfer[:, :, 0] += .5
    g.transfer[:, :, 1] = -np.inf
    g.transfer[:, 8::9] = .3  # only the unknown-to-unknown score changed
    assert not levels.informative(g).any()
    q = levels.batches(g, _start(12), 1)
    assert q.done and all(e.reset for e in q.boundaries)


def test_dense_depth_and_sparse_expansion_bound():
    for n in [1, 2, 3, 4, 11, 20, 2000]:
        x = np.ones((n, 2), bool)
        g, children = _grid(x), _start(n)
        usable = levels.informative(g)
        for level in range(1, n.bit_length()+3):
            p = levels.batches(g, children, level, information=usable)
            widths = [j-i for i, j in p]
            assert widths == widths[::-1] and max(widths) <= 10
            if level == 1 and n == 20:
                # The central slot participates in balance but does
                # not add to the count of exterior batches.
                assert widths == [7, 6, 7]
            if level == 1 and n == 11:
                assert widths == [4, 3, 4]
            if level == 1 and n <= 10:
                assert widths == [n]
            if p.done:
                break
            children = _next(p, children)
        assert children == [Child(0, n)] and not p.unresolved
    # Only the growing first child can see a repeated sample at each level.
    n = 140
    x = np.eye(12, dtype=bool)[np.arange(n) % 12]
    x[0] = True
    g, children = _grid(x), _start(n)
    for level in range(1, n.bit_length()+3):
        p = levels.batches(g, children, level, information=x)
        if p.done:
            break
        children = _next(p, children)
    assert p.done and p.limited and p.unresolved

def test_off_center_only_bridge_and_unresolvable_reflected_tie():
    # The only local bridge [2, 7) crosses the midpoint asymmetrically.
    # Contracting it makes a real long-range pair reachable next time.
    x = np.zeros((11, 2), bool)
    x[[0, 10], 0] = x[[2, 6], 1] = True
    g = _grid(x)
    start = _start(11)
    p = levels.batches(g, start, 1)
    assert (2, 7) in p.ranges and not p.done
    q = levels.batches(_grid(x[::-1]), start, 1)
    assert (4, 9) in q.ranges and not q.done
    later = levels.batches(g, _next(p, start), 2)
    assert later.ranges == ((0, 7),) and not later.unresolved

    x = np.zeros((15, 2), bool)
    x[[0, 9], 0] = x[[5, 14], 1] = True
    tied = levels.batches(_grid(x), _start(15), 1)
    assert tied.done and tied.limited and tied.unresolved == tuple(range(1, 15))


def test_cut_indices_follow_real_bins_and_noncontiguous_spans_are_separate():
    g = _grid(np.ones((6, 2), bool))
    disconnected = levels.batches(g, [Child(0, 2), Child(3, 6)], 2)
    assert disconnected.unresolved == (3,) and disconnected.done
    g.reset[2] = 1.
    f = Grid(g.pair, g.offsets, g.rows, g.reset, np.array([[0, 2], [2, 3], [3, 6]]),
             g.starts, g.mass, g.transfer)
    p = levels.batches(f, _start(3), 1)
    assert p.ranges == ((0, 2), (2, 3))
    assert p.unresolved == (3,) and p.boundaries[1].cut == 2


def test_noncontiguous_evidence_can_bridge_both_ends_but_skip_a_distinct_group():
    # Library 0 returns at bin 5. The uninformative bins cannot confer
    # identity on bins 2 and 3. The same exposure inside one discovery
    # block is still subject to the physical redraw boundaries.
    x = np.zeros((6, 3), bool)
    x[[0, 5], 0] = x[[2, 3], 1] = True
    g = _grid(x)
    combined = Grid(g.pair, g.offsets, g.rows, g.reset, np.array([[0, 3], [3, 6]]),
                    g.starts, g.mass, g.transfer)
    def separate(grid):
        return levels.incidence(grid, np.tile([0, 1], (len(grid.rows), 1)))

    block = levels.informative(combined)
    np.testing.assert_array_equal(block, [[True, True, False], [True, True, False]])
    assert separate(combined) == [(1, 2, 0, 2), (4, 5, 2, 0)]

    # A third library connects the two groups transitively. No single
    # library observes all four informative bins.
    x[[0, 2], 2] = True
    assert not separate(_grid(x))
    g.reset[2] = 1.
    assert separate(_grid(x, g.reset)) == [(4, 5, 3, 5)]
    assert not separate(_grid(x[:1]))
    assert not separate(_grid(np.zeros_like(x)))


def test_off_diagonal_evidence_depends_on_fitted_aliases():
    # The only crossing library distinguishes heterozygous pairs,
    # with no information about the order of the two alleles.
    g = _grid(np.array([[1, 0], [0, 1], [1, 0]], bool))
    g.transfer[0, [9+1, 9+3], :] = 1.
    names = np.tile([0, 1], (3, 1))
    assert levels.incidence(g, names) == [(1, 1, 0, 1), (2, 2, 1, 0)]
    # Distinct slots 0 and 2 now share a label in the middle. The
    # ordered off-diagonal pairs can emit both homo- and heterozygotes.
    aliases = np.column_stack((names, [1, 0, 1]))
    assert not levels.incidence(g, aliases)
    # The same two names in different read orders carry a contrast.
    g.transfer[0, 9+3] = [0., 1.]
    assert not levels.incidence(g, names)
