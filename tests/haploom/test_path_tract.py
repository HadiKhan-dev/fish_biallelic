"""A tract can be identifiable even when each isolated change loses."""

from dataclasses import replace
from itertools import combinations_with_replacement

import numpy as np
import pytest

from haploom.path_edit import changes
from haploom.path_search import Grid, Panel
from haploom.path_sum import score
from haploom.path_tract import brackets, moves


@pytest.mark.parametrize("reverse", [False, True])
def test_interrupted_sharing_requires_both_anchors(reverse):
    from types import SimpleNamespace
    from haploom.path_tract import interiors

    paths = np.array([[0, 1, 1, 0, 1, 1, 0],
                      [1, 1, 1, 1, 1, 1, 1],
                      [2, 2, 2, 2, 2, 2, 2]]).T
    if reverse:
        paths = paths[::-1, ::-1]
    grid = SimpleNamespace(reset=np.full(6, .01))
    moves = list(interiors(grid, paths, []))
    assert len(moves) == 2
    for trial, event in moves:
        assert event["start"] == 1 and event["stop"] == 6
        expected = paths.copy()
        expected[3, event["row"]] = paths[3, event["donor"]]
        np.testing.assert_array_equal(trial, expected)
        assert not list(interiors(grid, trial, []))
    grid.reset[2] = 1.
    assert not list(interiors(grid, paths, []))
    grid.reset[2] = .01
    for end in (0, -1):
        terminal = paths.copy()
        terminal[end, :] = 0
        assert not list(interiors(grid, terminal, []))


def test_interrupted_sharing_exposes_tied_donors():
    from types import SimpleNamespace
    from haploom.path_tract import interiors

    paths = np.array([[0, 1, 0, 1, 0],
                      [1, 1, 1, 1, 1],
                      [2, 1, 2, 1, 2]]).T
    history = []
    assert not list(interiors(SimpleNamespace(reset=np.zeros(4)), paths, history))
    assert len(history) == 3
    assert all(event["tied"] and event["omitted"] == 2 for event in history)


def _case(kind, reverse=False, clean=False):
    k, bins, a, z = (3, 8, 3, 5) if kind == "inversion" else (4, 18, 5, 13)
    truth = np.tile(np.arange(k), (bins, 1))
    wrong = truth.copy()
    samples = list(combinations_with_replacement(range(k), 2))*3
    p = np.full(k, 1./k)
    if kind == "inversion":
        wrong[a:z, :2] = [1, 0]
        # Independent flank observations disfavor either suffix swap.
        tags = [(0, 0), (1, 1)]*12
    elif kind == "rare":
        truth[a:z, 3] = 0
        truth[a+3, 3] = k  # A private correction amid the donor's rows.
        wrong[a:z, 3] = 1 + np.arange(z-a) % 2
        samples = list(combinations_with_replacement(range(3), 2))*12 + [(i, 3) for i in range(3)]
        p = np.array([.32, .32, .32, .04])
        tags = []
    else:
        wrong[a:z, 2:] = [0, 1]
        wrong[z:, 2:] = [3, 2]
        # Real one-way switches favor retaining the mistaken suffix
        # until the internal content of the two rows is corrected.
        tags = [(2, 2), (3, 3)]

    # Pair observation on local rows. A missing copy draws uniformly
    # from local names. Two missing copies integrate both independently.
    r = k+1
    terms = np.full((len(samples)+len(tags), bins, r+1, r+1), -23.)
    for n, (i, j) in enumerate(samples+tags):
        x, y = truth[:, i].copy(), truth[:, j].copy()
        if n >= len(samples) and kind == "bridge":
            x[z:] = y[z:] = 5-i
        terms[n, np.arange(bins), x, y] = terms[n, np.arange(bins), y, x] = 0.
    terms[len(samples):, a:z] = 0.
    known = terms[:, :, :r, :r]
    terms[:, :, :r, r] = terms[:, :, r, :r] = np.logaddexp.reduce(known, axis=3)-np.log(r)
    terms[:, :, r, r] = np.logaddexp.reduce(terms[:, :, r, :r], axis=2)-np.log(r)
    terms -= terms[:, :, r, r, None, None]

    reset = np.full(bins-1, .005)
    reset[a-1] = reset[z-1] = .022
    if kind == "inversion":
        reset[a:z-1] = 0.
    if reverse:
        terms, truth, wrong, reset = (terms[:, ::-1].copy(), truth[::-1].copy(),
                                     wrong[::-1].copy(), reset[::-1].copy())
        a, z = bins-z, bins-a
    grid = Grid(terms.reshape(len(terms), -1), np.arange(bins+1)*(r+1)**2, np.full(bins, r), reset,
                np.column_stack((np.arange(bins), np.arange(1, bins+1))), np.arange(bins), .005,
                np.repeat(terms.reshape(len(terms), -1)[..., None], 2, axis=2) - np.log(2.))
    paths = truth if clean else wrong
    values = score(*grid.args(paths, p))
    return grid, Panel(paths, p, values.sum(), values, True, 1), truth, a, z


@pytest.mark.parametrize("kind", ["inversion", "rare", "bridge"])
@pytest.mark.parametrize("reverse", [False, True])
def test_single_bracket_challenges_the_entire_tract_and_tail(kind, reverse):
    grid, panel, truth, a, z = _case(kind, reverse)
    stats = grid.messages(panel, flanks=True, swaps=True)
    (first, stop, pressure), = brackets(grid, panel, stats, [])
    assert (first, stop) == (a, z) and pressure > .1
    history = []
    (action, proposed, details), = moves(grid, panel, stats, history)
    assert action == "tract" and (details["start"], details["stop"]) == (a, z)
    assert sorted(map(tuple, proposed.T)) == sorted(map(tuple, truth.T))
    fresh = score(*grid.args(proposed, panel.frequency))
    assert (fresh-panel.log_likelihood).sum() > 30
    # Rejection leaves the ordinary sweep available exactly as before.
    np.testing.assert_allclose(score(*grid.args(panel.paths, panel.frequency)), panel.log_likelihood,
                               rtol=1e-9, atol=1e-10)  # Well below the nats-scale contrasts.
    if kind == "inversion":
        single = changes(grid, panel, messages=stats)
        for t, labels in enumerate(panel.paths):
            single[t, np.arange(len(labels)), labels] = -np.inf
        assert single.max() < -30
        assert stats.swaps[:, 0, 1].max() < -40
    if kind == "bridge":
        assert details["rows"] == (2, 3)
        assert details["exterior_gain"] > 10
        assert stats.swaps[:, 2, 3].max() < -5
        just_content = proposed.copy()
        just_content[z:] = panel.paths[z:]
        assert (fresh-score(*grid.args(just_content, panel.frequency))).sum() > 50


@pytest.mark.parametrize("kind", ["inversion", "rare", "bridge"])
def test_clean_anchors_and_one_way_changes_do_not_trigger_repairs(kind):
    grid, panel, _, _, _ = _case(kind, clean=True)
    assert not list(moves(grid, panel, grid.messages(panel, flanks=True), []))


@pytest.mark.parametrize("regions, accepted", [
    ([(2,4), (2,4)], [(2,4)]),
    ([(2,4), (8,10)], [(2,4), (8,10)]),
    ([(4,7), (5,8)], [(4,7), (5,8)]),
    ([(2,9), (3,10)], []),
    ([(2+6*i,4+6*i) for i in range(5)], []),
])
def test_tied_tract_offers_are_complete_or_skipped_together(regions, accepted):
    k, bins = 4, max(12, 6*len(regions))
    reset = np.full(bins-1, .005)
    if all(b-a == 2 for a,b in regions):
        reset[5::6] = 1.
    terms = np.full((len(regions), bins, k+1, k+1), -18.)
    for i,(a,b) in enumerate(regions):
        labels = np.zeros(bins, int)
        labels[a:b] = 1
        terms[i,np.arange(bins),labels,labels] = 0.
    panel = Panel(np.tile(np.arange(k), (bins, 1)), np.full(k, 1./k), 0., np.zeros(len(regions)), True, 1)
    for samples, reverse in ((False,False), (True,False), (False,True)):
        oriented = terms[::-1] if samples else terms
        pair = (oriented[:,::-1] if reverse else oriented).reshape(len(regions),-1).copy()
        grid = Grid(pair, np.arange(bins+1)*(k+1)**2, np.full(bins,k), reset,
                    np.column_stack((np.arange(bins),np.arange(1,bins+1))), np.arange(bins), 0.,
                    np.repeat(pair[...,None],2,axis=2) - np.log(2.))
        messages = grid.messages(panel, flanks=True)
        history = []
        trials = list(moves(grid, panel, messages, history))
        offers = [(t["start"], t["stop"]) for _,_,t in trials]
        if reverse:
            offers = sorted((bins-b, bins-a) for a,b in offers)
        assert offers == accepted
        assert sum(entry["omitted"] for entry in history) == int(not accepted)


def test_tied_partitions_keep_only_the_common_omission():
    from haploom.path_tract import _forced

    # Two short jumps and one long jump have equal pressure. Independent
    # nominations of the same final jump cannot create another partition.
    unit = np.arange(12)
    pressure = np.zeros((2, len(unit), 2))
    bounds = np.zeros((*pressure.shape, 3), np.int64)
    for n, a, b, gain in ((0, 1, 3, 1.), (0, 5, 7, 1.), (1, 1, 7, 2.),
                          (0, 9, 11, 1.), (1, 9, 11, 1.)):
        bounds[n,b-1,0] = b, a, a
        pressure[n,b-1,0] = gain
    assert _forced(unit, bounds, pressure) == [(9, 11)]
    pressure[1,6,0] = 1.5
    assert _forced(unit, bounds, pressure) == [(1, 3), (5, 7), (9, 11)]


def test_exterior_swap_centers_the_physical_gap():
    from types import SimpleNamespace
    from haploom.path_tract import _exterior_swaps

    p = np.array([.10, .55, .30, .05])
    prior = np.log(np.outer(p, p))
    x, y = np.random.default_rng(387).normal(size=(2, 5, 1, 4, 4))
    direct = SimpleNamespace(left=prior+x, right=y)
    reverse = SimpleNamespace(left=prior+y, right=x)
    # A read role is erased between the clamps. Multiplication
    # orders differ while both sides span the same physical interval.
    gains = _exterior_swaps(direct, 0, 1, p, .4, map)
    reflected = _exterior_swaps(reverse, 0, 1, p, .4, map)
    np.testing.assert_allclose(gains, reflected, rtol=1.e-9, atol=1.e-9)
    reset = _exterior_swaps(direct, 0, 1, p, 1., map)
    np.testing.assert_allclose(reset, 0., rtol=1.e-9, atol=1.e-9)


def test_a_full_reset_cannot_support_a_joint_return():
    grid, panel, _, a, _ = _case("inversion")
    edges = grid.reset.copy()
    edges[a] = 1.
    disconnected = replace(grid, reset=edges)
    for first, stop, _ in brackets(disconnected, panel, None, []):
        assert not (first <= a < stop-1)


@pytest.mark.parametrize("plateaus", [[], [3], [11], [3, 11]])
def test_peak_inside_an_inversion_does_not_omit_a_conflicting_edge(plateaus):
    k, bins = 6, 16
    terms = np.full((k, bins, k+1, k+1), -19.)
    rows = np.arange(k)
    terms[rows, :, rows, rows] = 0.
    edges = np.full(bins-1, -np.expm1(-.005))
    edges[plateaus] = 0.
    grid = Grid(terms.reshape(k, -1), np.arange(bins+1)*(k+1)**2, np.full(bins, k), edges,
                np.column_stack((np.arange(bins), np.arange(1, bins+1))), np.arange(bins), .01,
                np.repeat(terms.reshape(k, -1)[..., None], 2, axis=2) - np.log(2.))
    truth = np.tile(rows, (bins, 1))
    wrong = truth.copy()
    wrong[4:12, :2] = [1, 0]
    p = np.full(k, 1./k)
    value = score(*grid.args(wrong, p))
    panel = Panel(wrong, p, value.sum(), value, True, 1)
    stats = grid.messages(panel, flanks=True)
    # The two bins on a plateau have one smoothed posterior. Exactly
    # one of them disagrees with the corresponding outside prediction.
    assert [x[:2] for x in brackets(grid, panel, stats, [])] == [(4, 12)]
    (_, proposed, _), = moves(grid, panel, stats, [])
    np.testing.assert_array_equal(proposed, truth)
