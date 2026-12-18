"""4.50: the join charges its switch penalty per homologue that changes path, as founder refinement does (aj02, rs01).

Expected values come from plain dynamic programming over all pairs of unordered states, written here from the definition:
moving from {a, b} to {c, d} costs the edge's penalty times the fewest copies that must change."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.assembly.join import certify, objective, splice

pytestmark = pytest.mark.method_unit("aj02", "aj03", "aj17", "aj19", "aj22")

# Sums of at most a few dozen doubles of size 1-100: far above last-bit drift, far below any score a move turns on.
TOL = dict(rtol=1e-9, atol=1e-9)


def copies_changed(p, q):
    return min((p[0] != q[0]) + (p[1] != q[1]), (p[0] != q[1]) + (p[1] != q[0]))


def random_layout(rng, founders, *, whole=False):
    """Emissions, panel rows and edge penalties of a small random join (whole: integers, so exact ties are common).
    About a quarter of the blocks beyond the first have no bin."""
    blocks, samples = int(rng.integers(2, 5)), int(rng.integers(1, 5))
    haps, bins = rng.integers(1, 6, blocks).astype(np.int64), rng.integers(1, 5, blocks).astype(np.int64)
    bins[1:][rng.random(blocks - 1) < 0.25] = 0
    sizes = samples * haps * (haps + 1) // 2 * bins
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    flat = rng.integers(-3, 4, sizes.sum()).astype(float) if whole else rng.normal(0, 4, sizes.sum())
    total = int(bins.sum())
    layout = SimpleNamespace(arrays=lambda: (flat, start, haps, bins), samples=samples, total_bins=total, bins=bins,
                             founders=haps, offsets=np.concatenate([[0], np.cumsum(bins)]).astype(np.int64))
    rows = np.ascontiguousarray(np.column_stack([rng.integers(0, h, founders) for h in haps]), np.int64)
    penalty = rng.integers(0, 5, total).astype(float) if whole else rng.uniform(0, 6, total)
    return layout, rows, penalty


def emission(layout, rows, sample, t):
    flat, start, haps, bins = layout.arrays()
    b = int(np.searchsorted(layout.offsets, t, "right") - 1)

    def value(a, c):
        x, y = sorted((int(rows[a, b]), int(rows[c, b])))
        pair = y * (y + 1) // 2 + x
        return flat[start[b] + (sample * (haps[b] * (haps[b] + 1) // 2) + pair) * bins[b] + t - layout.offsets[b]]

    return value


def reference(layout, rows, penalty):
    """Per sample: (best score, fewest copy changes among the sequences reaching it)."""
    pairs = list(itertools.combinations_with_replacement(range(len(rows)), 2))
    found = []
    for sample in range(layout.samples):
        score = emission(layout, rows, sample, 0)
        best = {q: (score(*q), 0) for q in pairs}
        for t in range(1, layout.total_bins):
            score, new = emission(layout, rows, sample, t), {}
            for q in pairs:
                value, changes = max((best[p][0] - copies_changed(p, q) * penalty[t], best[p][1] - copies_changed(p, q))
                                     for p in pairs)
                new[q] = (value + score(*q), changes)
            best = new
        value, changes = max(best.values())
        found.append((value, -changes))
    return np.array([v for v, _ in found]), np.array([c for _, c in found])


def test_changing_both_copies_costs_twice_one():
    # Two blocks, one bin each; the sample reads {0, 1} in the first and {2, 3} in the second, gain 10 each.
    flat = np.zeros(20)
    flat[1 * 2 // 2 + 0] = 10.0  # pair (0, 1) of block 0
    flat[10 + 3 * 4 // 2 + 2] = 10.0  # pair (2, 3) of block 1
    layout = SimpleNamespace(arrays=lambda: (flat, np.array([0, 10]), np.array([4, 4]), np.array([1, 1])), samples=1)
    rows = np.tile(np.arange(4)[:, None], (1, 2)).astype(np.int64)
    for penalty, expected in ((3.0, 14.0), (6.0, 10.0)):  # 20 - 2 x 3; at 6 two changes no longer pay
        scores = objective.score_samples(*layout.arrays(), rows, np.array([0.0, penalty]), np.array([0]))
        assert_allclose(scores, [expected], **TOL)


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("founders", [1, 2, 4])
def test_scores_removals_and_switch_counts_match_the_definition(rng, founders, whole):
    for _ in range(4):
        layout, rows, penalty = random_layout(rng, founders, whole=whole)
        scores, changes = reference(layout, rows, penalty)
        forwards = certify.PanelForwards(layout, rows, penalty, layout.total_bins)
        assert_allclose(forwards.scores, scores, **TOL)
        everyone = np.arange(layout.samples)
        assert_allclose(objective.score_samples(*layout.arrays(), rows, penalty, everyone), scores, **TOL)
        # The bounds' one-penalty programme is never below the score it bounds.
        assert np.all(forwards.forward[:, -1] >= forwards.scores - 1e-9)
        if whole:  # ties are exact on integers; with random reals the count of the single best sequence is the same test
            assert np.array_equal(objective.minimum_switches(*layout.arrays(), rows, penalty, layout.samples), changes)
        removal = forwards.removal_scores()
        for f in range(founders):
            want = -np.inf if founders == 1 else reference(layout, np.delete(rows, f, axis=0), penalty)[0]
            assert_allclose(removal[:, f], want, **TOL)


def test_removals_of_a_panel_with_a_duplicated_row(rng):
    for _ in range(6):
        layout, rows, penalty = random_layout(rng, 3)
        if len(np.unique(rows, axis=0)) < 3:
            continue
        orig = [0, 1, 2, 1]
        source = certify.PanelForwards(layout, rows, penalty, layout.total_bins)
        removal = source.project(rows[orig], orig, [1, 2, 1]).removal_scores()
        for slot in range(4):
            want = reference(layout, np.delete(rows[orig], slot, axis=0), penalty)[0]
            assert_allclose(removal[:, slot], want, **TOL)


def test_tail_swaps_match_the_swapped_panel(rng):
    for _ in range(4):
        layout, rows, penalty = random_layout(rng, 4)
        table = splice.splice_scores(layout, rows, penalty)
        for cut in range(1, rows.shape[1]):
            for a, c in itertools.combinations(range(4), 2):
                swapped = rows.copy()
                swapped[a, cut:], swapped[c, cut:] = rows[c, cut:], rows[a, cut:]
                want = reference(layout, swapped, penalty)[0]
                assert_allclose(table[:, cut - 1, splice.pair_column(4, a, c)], want, **TOL)


@pytest.mark.parametrize("whole", [False, True])
def test_paintings_reach_the_score_under_both_conventions(rng, whole):
    for _ in range(6):
        layout, rows, penalty = random_layout(rng, 3, whole=whole)
        scores, _ = reference(layout, rows, penalty)
        low, high, differs = objective.paint_both(*layout.arrays(), rows, penalty, 0, layout.samples, 1e-9)
        assert differs == bool(np.any(low != high))
        for reverse, painted in ((False, low), (True, high)):
            assert np.array_equal(
                painted, objective.paint(*layout.arrays(), rows, penalty, 0, layout.samples, 1e-9, reverse)
            )
            for sample in range(layout.samples):
                states = [divmod(int(code), 3) for code in painted[sample]]
                value = sum(emission(layout, rows, sample, t)(*state) for t, state in enumerate(states))
                value -= sum(copies_changed(states[t - 1], states[t]) * penalty[t] for t in range(1, len(states)))
                assert_allclose(value, scores[sample], rtol=1e-7, atol=1e-6)  # the painter's tie band is 1e-9 per bin


def test_painting_ties_follow_the_documented_rule(rng):
    """Backwards from the best last state: stay, else change one copy, else both, each within the band of its best; the
    first state in pair order that qualifies, or the last under the reversed convention."""
    relative = 2.0**-30
    for _ in range(40):
        k = int(rng.integers(1, 6))
        layout, rows, penalty = random_layout(rng, k, whole=True)
        painted = objective.paint_both(*layout.arrays(), rows, penalty, 0, layout.samples, relative)[:2]
        pairs = list(itertools.combinations_with_replacement(range(k), 2))
        for sample in range(layout.samples):
            score = emission(layout, rows, sample, 0)
            kept = [{q: score(*q) for q in pairs}]
            for t in range(1, layout.total_bins):
                score, last = emission(layout, rows, sample, t), kept[-1]
                kept.append({q: max(last[p] - copies_changed(p, q) * penalty[t] for p in pairs) + score(*q)
                             for q in pairs})
            for order, got in ((pairs, painted[0]), (pairs[::-1], painted[1])):
                best = max(kept[-1].values())
                state = next(q for q in order if kept[-1][q] >= best - relative * max(1, abs(best)))
                path = [state]
                for t in range(layout.total_bins - 1, 0, -1):
                    here, cost = kept[t - 1], penalty[t]
                    best = max(here.values())
                    band = relative * max(1, abs(best))
                    holding = {x: max(here[q] for q in pairs if x in q) for x in state}
                    one = max(holding.values())
                    top = max(here[state], one - cost, best - 2 * cost)
                    if here[state] < top - band:
                        if one - cost >= top - band:
                            state = next(q for q in order if any(
                                x in q and holding[x] >= one - band and here[q] >= holding[x] - band for x in state))
                        else:
                            state = next(q for q in order if here[q] >= best - band)
                    path.append(state)
                assert [divmod(int(code), k) for code in got[sample]] == path[::-1]


def test_painting_does_not_depend_on_its_chunks(rng):
    layout, rows, penalty = random_layout(rng, 3, whole=True)
    layout.arrays = lambda arrays=layout.arrays(): arrays
    whole = objective.painting_both(layout, rows, penalty, 1, lambda: 1)
    teams = []
    for budget, team in ((1, 3), (1e-9, 1), (1e-9, 3)):
        ranges = list(objective._paint_chunks(10, objective._paint_chunk_plan(layout, rows, penalty, budget)[-1],
                                              lambda team=team: team))
        teams.append(max(stop - start for start, stop in ranges))
        assert [start for start, _ in ranges] == [0] + [stop for _, stop in ranges[:-1]] and ranges[-1][1] == 10
        low, high, differs = objective.painting_both(layout, rows, penalty, budget, lambda team=team: team)
        assert np.array_equal(low, whole[0]) and np.array_equal(high, whole[1]) and differs == whole[2]
    assert teams == [10, 1, 3]  # a budget below one sample still gives every thread a sample


def test_removals_of_a_projected_panel_do_not_depend_on_the_rows_its_source_wanted(rng):
    layout, rows, penalty = random_layout(rng, 3)
    while len(np.unique(rows, axis=0)) < 3:
        layout, rows, penalty = random_layout(rng, 3)
    order = [2, 0, 1]
    source = certify.PanelForwards(layout, rows, penalty, layout.total_bins, wanted=np.zeros(3, np.bool_))
    removal = source.project(rows[order], order, [1, 1, 1]).with_exclusions(None).removal_scores()
    whole = certify.PanelForwards(layout, rows, penalty, layout.total_bins).removal_scores()
    assert_allclose(removal, whole[:, order], **TOL)


def test_removals_are_filled_by_column_and_agree_with_all_at_once(rng):
    layout, rows, penalty = random_layout(rng, 5)
    everything = certify.PanelForwards(layout, rows, penalty, layout.total_bins).removal_scores()
    by_column = certify.PanelForwards(layout, rows, penalty, layout.total_bins)
    first = by_column.removal_scores([3])
    assert_allclose(first[:, 3], everything[:, 3], **TOL)
    assert np.all(np.isnan(first[:, [0, 1, 2, 4]]))  # never asked for: not computed
    assert_allclose(by_column.removal_scores(), everything, **TOL)


def test_birth_screen_decides_as_the_exact_gains_do(rng):
    """screen_births stops early, on bounds that price a change of both copies once, yet settles every path as its
    exact total gain does."""
    for _ in range(6):
        layout, rows, penalty = random_layout(rng, 3)
        paths = np.ascontiguousarray(np.column_stack([rng.integers(0, h, 8) for h in layout.founders]), np.int64)
        forwards = certify.PanelForwards(layout, rows, penalty, layout.total_bins)
        base = np.ascontiguousarray(forwards.scores)
        exact = np.column_stack([reference(layout, np.vstack([rows, path]), penalty)[0] for path in paths])
        bounds = np.ascontiguousarray(forwards.birth_values(paths, layout.offsets[:-1]))
        assert np.all(bounds >= exact - 1e-9)
        gains = np.maximum(exact - base[:, None], 0.0).sum(axis=0)
        levels = np.unique(np.round(gains, 6))
        for limit in (levels[:-1] + levels[1:]) / 2:  # midway between two distinct gains: no decision near a tie
            passes, scored = certify.screen_births(
                *layout.arrays(), rows, penalty, paths, base, bounds, np.full(len(base), 1e-9), float(limit)
            )
            assert np.array_equal(passes, gains > limit)
            assert np.all(scored <= layout.samples)
