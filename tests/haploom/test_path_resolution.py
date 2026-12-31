"""Shared local words, live end-to-end joins and owner comparisons."""

from scipy.special import logit
from dataclasses import replace

import numpy as np
import pytest

from haploom import path_data, path_directed, path_donor, path_resolution, path_sum, path_transmission
from haploom import path_search as search


def component(mass):
    # Two changes of alias membership within the first and last shared
    # stretches. The zero gap separates two different local dictionaries.
    rows = np.array([3, 3, 2, 4, 4, 4, 2, 3])
    paths = np.array(
        [[0, 0, 1, 2], [0, 0, 1, 2], [0, 1, 1, 0], [1, 1, 3, 2], [1, 1, 3, 2], [1, 1, 3, 2], [1, 0, 1, 0], [0, 1, 2, 2]]
    )
    gaps = np.array([0.01, 0.04, 0.0, 0.03, 0.02, 0.07, 0.01])
    offsets = np.r_[0, np.cumsum((rows + 1) ** 2)]
    spans = np.array([[0, 2], [2, 3], [3, 6], [6, 7], [7, 8]])
    rng = np.random.default_rng(324100)
    transfer = rng.normal(-0.4, 1.0, (19, offsets[-1], 2))
    scores = []
    for lo, hi, w in zip(offsets[:-1], offsets[1:], rows, strict=True):
        block = transfer[:, lo:hi].reshape(len(transfer), w + 1, w + 1, 2)
        scores.append(path_data.marginal_scores(block).reshape(len(transfer), -1))
    grid = search.Grid(np.hstack(scores), offsets, rows, gaps, spans, np.arange(len(rows)), mass, transfer)
    return grid, paths


@pytest.mark.parametrize("mass", [0.0, 0.025])
def test_ordered_tract_substitutions_equal_full_recomputation(mass):
    g, x = component(mass)
    p = search.fit(g, x)
    price = search._path_prior(g, x)

    def key(trial):
        return tuple(map(tuple, trial))

    seen = {}
    for cell in (g, replace(g, basis=path_sum.centered(g.transfer, g.offsets, map))):
        m = cell.messages(p, flanks=True, scales=True)
        full = cell.messages(p, flanks=True, swaps=True)
        assert m.swaps is None and m.scales is not None and full.swaps is not None
        # Scale bookkeeping may differ by round-off across equivalent reductions.
        np.testing.assert_allclose(m.scales, full.scales, atol=1.0e-8, rtol=1.0e-9)
        options, gains, info = path_donor.scan(cell, p, m)
        assert info["tested"] == info["eligible"] and info["visits"] <= info["budget"]
        direct = {}
        for (i, j, start, stop), recorded in zip(options, gains, strict=True):
            other = x.copy()
            other[start:stop, i] = x[start:stop, j]
            assert key(other) not in direct
            # The displaced local name remains represented.
            assert np.all((x[start:stop] == x[start:stop, i, None]).sum(axis=1) > 1)
            exact = search._fixed_gain(g, p, other, price)
            # Regrouping samples and conditioning on the exterior flanks
            # need only agree well below the scientific decision tolerance.
            np.testing.assert_allclose(recorded, exact, atol=1.0e-8, rtol=1.0e-9)
            direct[key(other)] = exact
        assert min(direct.values()) < 0.0 < max(direct.values())
        if seen:
            assert direct.keys() == seen.keys()
        seen = direct
        limited, _, cut = path_donor.scan(cell, p, m, budget=len(x))
        assert cut["omitted"] and cut["tested"] == len(limited)
        assert cut["visits"] <= len(x) and cut["eligible"] == len(options)
        assert cut["visits"] + cut["omitted_visits"] == info["visits"]


@pytest.mark.parametrize("mass", [0.0, 0.025])
def test_shared_donor_prefixes_end_branch_and_repeat(mass):
    grid, paths = component(mass)
    # The first trial ends at a branch. The second spells the same
    # single-bin edit after trimming. Two siblings continue differently.
    moves = [(0, 1, 0, 3), (0, 1, 2, 3), (0, 2, 2, 7), (0, 1, 0, 8),
             (0, 1, 0, 2), (0, 1, 2, 7), (2, 3, 4, 8)]
    base = search.fit(grid, paths)
    expected = []
    for i, j, a, b in moves:
        trial = paths.copy()
        trial[a:b, i] = paths[a:b, j]
        likelihood = path_sum.score(*grid.args(trial, base.frequency))
        expected.append((likelihood-base.log_likelihood).sum())
    for cell in (grid, replace(grid, basis=path_sum.centered(grid.transfer, grid.offsets, map))):
        msg = cell.messages(base, flanks=True, scales=True)
        for options, target in ((moves, expected), (moves[::-1], expected[::-1])):
            visits = sum(b-a for _, _, a, b in options)
            scores = path_donor._score(cell, base, msg, options, visits)
            # Common prefixes and fresh complete likelihoods use different reductions.
            np.testing.assert_allclose(scores, target, atol=1.e-8, rtol=1.e-9)


@pytest.mark.parametrize("mass", [0.0, 0.025])
def test_both_directional_choices_telescope_to_one_signed_score(mass):
    g, x = component(mass)
    f = np.full(x.shape[1], 1.0 / x.shape[1])
    p = search.Panel(x, f, 0.0, np.empty(0), False, 0)
    state = g.messages(p, flanks=True)
    p = replace(p, log_likelihood=state.log_likelihood)
    prob = g.args(x, f)[3]
    cost = search._path_prior(g, x)
    expected = []
    for view in (g, replace(g, basis=path_sum.centered(g.transfer, g.offsets, map))):
        changes = path_directed.scan(view, x, prob, state)
        assert len(changes) == 2
        for i, (trial, events) in enumerate(changes):
            direct = search._fixed_gain(g, p, trial, cost)
            # Different reductions of both read orders accumulate over bins.
            np.testing.assert_allclose(events[:, [0, 3]].sum(), direct, atol=1.0e-8, rtol=1.0e-9)
            if view is g:
                expected.append(trial)
            else:
                np.testing.assert_array_equal(trial, expected[i])


@pytest.mark.parametrize("mass", [0.0, 0.025])
def test_whole_panel_challenge_matches_fitted_flank_reuse(mass):
    grid, paths = component(mass)
    start = search.fit(grid, paths)
    history, reference = [], []
    actual = search._polish(grid, start, history, [], (path_directed.moves,))
    expected = search._polish(grid, start, reference, [], (path_directed.moves,), swaps=True)
    np.testing.assert_array_equal(actual.paths, expected.paths)
    decisions = ("operation", "accepted", "reverse", "tied", "distinct", "reason")
    assert [tuple(e.get(k) for k in decisions) for e in history] == [
        tuple(e.get(k) for k in decisions) for e in reference
    ]
    # Comparing recomputed scores to conditioned flanks includes the zero gap.
    np.testing.assert_allclose(actual.score, expected.score, atol=1.0e-8, rtol=1.0e-9)
    np.testing.assert_allclose(
        [e["fixed_gain"] for e in history if "fixed_gain" in e],
        [e["fixed_gain"] for e in reference if "fixed_gain" in e],
        atol=1.0e-8, rtol=1.0e-9,
    )


@pytest.mark.parametrize("mass", [0.0, 0.025])
def test_noninitial_child_borrows_the_correct_pair_range(mass):
    from haploom import path_hierarchy, path_mesh

    grid, paths = component(mass)
    grid = replace(grid, basis=path_sum.centered(grid.transfer, grid.offsets, map))
    block = path_hierarchy._section(grid, 1, 4, map, [])
    direct = replace(block, basis=None)
    a, b = grid.spans[1, 0], grid.spans[3, 1]
    assert block.basis[0] is grid.basis[0] and block.basis[1].flags.c_contiguous
    np.testing.assert_array_equal(block.basis[2], grid.offsets[a:b+1])
    panel = search.fit(direct, paths[a:b])
    left, right = [cell.messages(panel, flanks=True, swaps=True) for cell in (direct, block)]
    # Identical signed contractions grouped on local or absolute table offsets.
    for field in ("log_likelihood", "draws", "left", "right", "scales", "swaps"):
        np.testing.assert_allclose(getattr(left, field), getattr(right, field), atol=1.e-8, rtol=1.e-9)
    raw = path_donor.scan(direct, panel, left)
    reused = path_donor.scan(block, panel, right)
    assert raw[0] == reused[0]
    np.testing.assert_allclose(raw[1], reused[1], atol=1.e-8, rtol=1.e-9)
    child = path_hierarchy.Child(0, len(block.spans), panel.paths, panel.frequency)
    axis = np.arange(len(block.rows), dtype=float)
    np.testing.assert_allclose(path_mesh.proxy(block, child, axis), path_mesh.proxy(direct, child, axis),
                               atol=1.e-8, rtol=1.e-9)


@pytest.mark.parametrize("mass", [0.0, 0.025])
def test_paired_donor_uses_one_observation_and_both_path_priors(mass):
    grid, x = component(mass)
    # Moving row 2's private labels at [3,6) onto the redundant row 0
    # connects its formerly free runs [2,3) and [6,8). The final bin
    # contains four markers, so the three lengths in sites are 9, 1, 5.
    head = (0, 2, 3, 6)
    sites = 11
    axis = np.r_[grid.starts, sites]
    ranked, n = path_donor._openings(x, axis, [head], np.array([-1.]))
    assert n == len(ranked) == 1 and ranked[0][:3] == (0, 2, 8)
    np.testing.assert_allclose(ranked[0][3], -sites**2 / (9**2-1**2-5**2), atol=1.e-9)
    mirrored, _ = path_donor._openings(x[::-1], sites-axis[::-1], [(0, 2, 2, 5)], np.array([-1.]))
    assert mirrored[0][:3] == (0, 0, 6)
    np.testing.assert_allclose(mirrored[0][3], ranked[0][3], atol=1.e-9)

    panel = search.fit(grid, x)
    base = search._path_prior(grid, x)
    outer = [(2, h, 2, 8) for h in (0, 1, 3)]
    openings = [head]*len(outer)
    _, penalty = search._continuity(grid)
    for cell in (grid, replace(grid, basis=path_sum.centered(grid.transfer, grid.offsets, map))):
        msg = cell.messages(panel, flanks=True, scales=True)
        gains = path_donor._score(cell, panel, msg, outer, 18, openings)
        for edits in (openings, outer):
            gains += path_donor._prior(x, penalty, *np.asarray(edits).T)
        for (_, h, a, b), estimate in zip(outer, gains, strict=True):
            changed = x.copy()
            changed[3:6, 0] = x[3:6, 2]
            changed[a:b, 2] = x[a:b, h]
            assert all(set(u) == set(v) for u, v in zip(x, changed, strict=True))
            # Both edits use the incumbent's original rows, including a reciprocal change.
            exact = search._fixed_gain(cell, panel, changed, base)
            np.testing.assert_allclose(estimate, exact, rtol=1.e-9, atol=1.e-8)
        single = x.copy()
        single[3:6, 0] = x[3:6, 2]
        initial = np.array([search._fixed_gain(cell, panel, single, base)])
        offers, info = path_donor.relays(cell, panel, msg, [head], initial, sites, 18)
        assert info["visits"] == 18 and info["tested"] == 3
        np.testing.assert_allclose(info["best"], gains.max(), rtol=1.e-9, atol=1.e-8)
        for _, changed, report in offers:
            np.testing.assert_allclose(report["proposed_gain"], search._fixed_gain(cell, panel, changed, base),
                                       rtol=1.e-9, atol=1.e-8)
        rejected, info = path_donor.relays(cell, panel, msg, [head], initial, sites, 17)
        assert not rejected and info["omitted"] == 1 and info["visits"] == 0


def _three_founders(truth):
    from itertools import combinations_with_replacement
    from haploom import chromosome
    from haploom.local import LocalResult

    rows = np.repeat(np.eye(3, dtype=np.int8), 3, axis=1)
    panel = chromosome._Selected(rows, logit(rows.astype(float)), logit(np.ones_like(rows, float)),
                                 np.broadcast_to(np.arange(3)[:, None], rows.shape), np.zeros(9))
    blocks = [LocalResult(t, t+9, t+np.arange(9), None, panel) for t in range(0, 45, 9)]
    haplotypes = np.hstack([rows[words] for words in truth])
    a, b = np.array(list(combinations_with_replacement(range(3), 2))*4).T
    dose = haplotypes[a]+haplotypes[b]
    observed = np.ones_like(dose, bool)
    gl = np.where(dose[..., None] == np.arange(3), 0., -8.)
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape), observed,
                                  1+np.arange(len(gl[0])), depth=observed*14, outlier=.001)
    g = search.prepare(data, blocks, np.repeat(np.arange(5)*.002, 9), .005, map)
    gaps = np.diff(np.repeat(np.arange(5)*.002, 9))
    return g, blocks, data, gaps


@pytest.mark.parametrize("reverse", [False, True])
def test_an_earlier_panel_can_restore_a_lost_end_without_reusing_its_other_rows(reverse):
    # The last two labels of the first founder have been replaced
    # by shared ones. No current row has that true end. One rejected
    # arrangement preserved it but missed another founder altogether.
    truth = np.tile(np.arange(3), (5, 1))
    damaged = truth.copy()
    damaged[3:, 0] = [1, 2]
    earlier = truth[:, :2]
    if reverse:
        truth = truth[::-1, ::-1].copy()
        damaged = damaged[::-1, ::-1].copy()
        earlier = earlier[::-1, ::-1].copy()
    g, blocks, data, gaps = _three_founders(truth)
    fit = search.fit(g, damaged)
    target = search._signature(truth)
    proposed = list(path_transmission._replacements(damaged, (earlier, earlier[:, ::-1]), dict(omitted=0)))
    assert len(proposed) == 1 and search._signature(proposed[0][0]) == target
    history = []
    chosen = path_transmission.resolve(g, blocks, data, gaps, fit, history, [], earlier=(earlier,))
    assert search._signature(chosen.paths) == target
    assert any(e.get("move") == "retained path" and e["accepted"] for e in history)
    # The reverse edit must fail on observations favoring the intact panel.
    intact = search.fit(g, truth)
    kept = path_transmission.resolve(g, blocks, data, gaps, intact, [], [], earlier=(damaged,))
    assert search._signature(kept.paths) == target


def test_earlier_word_tie_does_not_choose_an_owner_by_column_order():
    paths = np.array([[0, 1], [0, 1]])
    tied = np.array([[0], [1]])
    for order in (paths, paths[:, ::-1]):
        record = dict(omitted=0)
        assert not list(path_transmission._replacements(order, (tied,), record))
        assert record["omitted"] == 2


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_arm_transfer_treats_two_end_changes_as_one_history(reverse):
    """A transferred middle and an exchanged tail restore two real founder rows."""
    start = np.array([[0, 0, 0, 0, 0], [1, 0, 1, 0, 1], [2, 2, 0, 2, 2]]).T
    truth = np.array([[0, 0, 1, 0, 1], [1, 0, 1, 0, 0], [2, 2, 0, 2, 2]]).T
    if reverse:
        start = start[::-1, ::-1].copy()
        truth = truth[::-1, ::-1].copy()
    g, blocks, data, gaps = _three_founders(truth)
    baseline = search.fit(g, start)
    events, rivals = [], []
    entry = dict(omitted=0)
    messages = g.messages(baseline, flanks=True, scales=True)
    nominations = list(path_donor.arms(g, baseline, messages, entry))
    assert 0 < len(nominations) <= 3 and entry["arm_visits"] <= entry["arm_budget"]
    for proposed, info in nominations:
        # The fixed-weight local contraction must agree with a full pass.
        exact = search._fixed_gain(g, baseline, proposed, search._path_prior(g, start))
        np.testing.assert_allclose(info["fixed_gain"], exact, atol=1.e-7, rtol=1.e-8)
    assert any(search._signature(x) == search._signature(truth) for x, _ in nominations)
    result = path_transmission.resolve(g, blocks, data, gaps, baseline, events, rivals)
    assert search._signature(result.paths) == search._signature(truth)
    accepted = [e for e in events if e.get("accepted")]
    assert len(accepted) == 1 and accepted[0]["gain"] > 1.
    assert any(search._signature(q.paths) == search._signature(start) for q in rivals)
    assert all(q.score < result.score for q in rivals)
    # The same comparison handles the clean panel. A previous unresolved
    # transmission cannot assign a new identity to either arm.
    assert path_transmission.resolve(g, blocks, data, gaps, result, [], rivals.copy()) is result
    withheld = replace(baseline, tied_origins=((0, 0., (0,)),))
    assert path_transmission.resolve(g, blocks, data, gaps, withheld, [], []) is withheld


@pytest.mark.parametrize("mass", [0., .025])
def test_directed_changes_against_all_four_copy_labels(mass):
    grid, paths = component(mass)
    rates = grid.reset.copy()
    rates[-1] = 1.
    grid = replace(grid, reset=rates)
    panel = search.fit(grid, paths)
    msg = grid.messages(panel, flanks=True)
    transfer, offsets, names, p, reset = grid.args(paths, panel.frequency)
    directed = path_transmission._flows(grid, panel, msg)

    def channel(t):
        row = names[t]
        return np.exp(transfer[:, offsets[t]+row[:, None]*(row[-1]+1)+row])

    for cut, r in enumerate(reset, start=1):
        a, b = channel(cut-1), channel(cut)
        x = np.exp(msg.left[:, cut-1])
        y = np.exp(msg.right[:, cut])
        prefix = x*a[..., 0]+(x*a[..., 1]).swapaxes(1, 2)
        suffix = y*b[..., 0]+y.swapaxes(1, 2)*b[..., 1]
        move = (1.-r)*np.eye(len(p))+r*p
        full = np.einsum("sih,ij,ht,sjt->sihjt", prefix, move, move, suffix)
        full /= full.sum((1, 2, 3, 4), keepdims=True)
        expected = full.sum((0, 2, 4))+full.sum((0, 1, 3))
        result = path_transmission._cross(transfer, offsets, names, p, msg.left, msg.right, cut, r)
        # Linear enumeration and log contraction use different reduction orders.
        np.testing.assert_allclose(result, expected, rtol=1.e-9, atol=1.e-8)
        np.testing.assert_allclose(directed[cut-1], expected[:-1, :-1], rtol=1.e-9, atol=1.e-8)


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_middle_returns_both_arms_through_a_third_owner(reverse):
    words = np.tile(np.arange(3), (8, 1))
    words[3:5, 1] = 0
    flows = np.zeros((7, 3, 3))
    flows[2:5, 0, 1] = [4., 5., 3.]
    flows[1, 1, 2] = 11.
    flows[5, 2, 0] = 10.
    expected = words.copy()
    expected[3:, 0] = words[3:, 1]
    expected[2:6, 1] = words[2:6, 2]
    expected[6:, 1] = words[6:, 0]
    if reverse:
        words, expected = words[::-1, ::-1], expected[::-1, ::-1]
        flows = flows[::-1, ::-1, ::-1].transpose(0, 2, 1)

    def choices(reset):
        proposals = set()
        for updates, _ in path_transmission.contacts(words, flows, reset, {"omitted": 0}):
            trial = words.copy()
            for row, sequence in updates.items():
                trial[:, row] = sequence
            proposals.add(search._signature(trial))
        return proposals

    rate = np.full(7, .01)
    assert search._signature(expected) in choices(rate)
    rate[3] = 1.
    assert search._signature(expected) not in choices(rate)


@pytest.mark.parametrize("reverse", [False, True])
def test_two_directed_arms_can_remain_shared_to_either_end(reverse):
    # 0 meets 1 on the right and 1 meets 2 on the left. There is
    # no third crossover forcing either copy to return to its donor.
    paths = np.tile(np.arange(3), (9, 1))
    flows = np.zeros((8, 3, 3))
    flows[6, 0, 1] = 11.
    flows[1, 1, 2] = 7.
    left = np.r_[paths[:7, 0], paths[7:, 1]]
    right = np.r_[paths[:2, 1], paths[2:, 2]]
    targets = [np.column_stack([left, right, paths[:, 2]]),
               np.column_stack([paths[:, 0], left, right])]
    if reverse:
        targets = [x[::-1] for x in targets]
        paths = paths[::-1, ::-1]
        flows = flows[::-1, ::-1, ::-1].transpose(0, 2, 1)

    rate = np.full(8, .01)
    expected = {search._signature(x) for x in targets}
    for independent in (False, True):
        if independent:
            rate[4] = 1.
        seen = set()
        for edits, info in path_transmission.contacts(paths, flows, rate, {"omitted": 0}):
            if info["move"] == "chain":
                trial = paths.copy()
                for row, word in edits.items():
                    trial[:, row] = word
                seen.add(search._signature(trial))
        assert seen == (set() if independent else expected)


def test_disagreement_cut_by_independent_redraw_preserves_each_local_opportunity():
    # One continuous disagreement at 2, 3 and 4 has a full reset in it.
    # The neighboring tracts are still candidates on their own side.
    x = np.column_stack((np.zeros(7, int), [1, 0, 1, 1, 1, 0, 1]))
    rates = np.array([.01, .02, 1., 0., .01, .02])
    choices, count, _ = path_donor._brackets(x, rates)
    assert count == len(choices) == 8
    assert set(map(tuple, choices[:, 2:4])) == {(0, 3), (3, 7)}
    assert np.all((choices[:, 3] <= 3) | (choices[:, 2] >= 3))
    intact, _, _ = path_donor._brackets(x, np.zeros_like(rates))
    assert (0, 7) in set(map(tuple, intact[:, 2:4]))


def test_whole_arm_screen_keeps_complete_contact_classes():
    # A repetitive shared tract exercises the clipped visit allowance.
    rng = np.random.default_rng(89406)
    x = rng.integers(0, 4, (191, 30))
    reset = np.full(len(x)-1, .01)
    choices, eligible, budget = path_donor._brackets(x, reset)
    assert eligible > len(choices) > 0
    assert (choices[:, 3]-choices[:, 2]).sum() <= budget
    reverse, total, _ = path_donor._brackets(x[::-1, ::-1], reset[::-1])
    assert total == eligible
    mirrored = {(29-i, 29-j, 191-b, 191-a, 191-d, 191-c) for i, j, a, b, c, d in choices}
    assert mirrored == set(map(tuple, reverse))


def test_donor_gain_order_preserves_equal_scores_before_tolerance_groups():
    # Exact ties, close scores within a tie class and several exponents.
    # Compare indices, including the input order of exact ties.
    rng = np.random.default_rng(440)
    gain = np.ldexp(rng.uniform(.5, 1., 817), rng.integers(-12, 12, 817))
    gain[1::7] = 1.
    gain[2::7] = 1. + .25*search._SCORE_TOLERANCE
    gain[3::7] = 1. - 3.*search._SCORE_TOLERANCE
    gain[::7] *= -1.
    for values in (gain, gain[:1], gain[1:2], gain[:0]):
        eligible = np.flatnonzero(values > search._SCORE_TOLERANCE)
        expected = sorted(eligible, key=lambda i: -values[i])
        assert path_donor._gain_order(values).tolist() == expected


def test_contested_donor_ties_cannot_select_the_first_intersecting_word():
    paths = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]])
    history = []
    options = [(0, 1, 1, 3), (0, 2, 1, 3)]
    assert not list(path_donor.moves(paths, options, np.array([2.0, 2.0 + 1.0e-9]), history))
    assert history[0]["omitted"] == 2
    assert set(history[0]["affected"]) == {(0, 1), (0, 3)}


def test_unchanged_observations_do_not_vote_twice_for_the_same_roster():
    # With neutral evidence only the transition of shared group membership
    # distinguishes these two arrangements. Both have three distinct paths.
    size = 3
    rows = np.full(size, 2)
    terms = np.full((4, 9 * size, 2), -np.log(2.0))
    grid = search.Grid(
        np.zeros(terms.shape[:2]),
        9 * np.arange(size + 1),
        rows,
        np.full(size - 1, 0.015),
        np.column_stack((np.arange(size), np.arange(1, size + 1))),
        np.arange(size),
        0.01,
        terms,
    )
    lasting = search.fit(grid, np.array([[0, 0, 1], [0, 0, 1], [0, 1, 1]]))
    transient = search.fit(grid, np.array([[0, 0, 1], [0, 1, 0], [0, 1, 1]]))
    for candidates in ((lasting, transient), (transient, lasting, transient)):
        history = []
        rivals = []
        selected = path_resolution._representative(grid, candidates, history, rivals)
        assert len(rivals) == 1
        np.testing.assert_array_equal(selected.paths, lasting.paths)
        assert np.ptp(history[0]["scores"]) > search._SCORE_TOLERANCE
        from haploom import path_profile
        for nominees, prior in (([selected], rivals), (candidates, [])):
            chosen = path_profile.compare(grid, (), None, (), nominees, [], prior)
            assert not list(chosen.co_winners(prior))
            price, = chosen.comparisons(prior).values()
            # One continuing pair contributes (1+a) rather than (1-a).
            a = .5*(1.-.015)**2
            np.testing.assert_allclose(chosen.score-price, np.log((1.+a)/(1.-a)), rtol=1e-9, atol=1e-10)
