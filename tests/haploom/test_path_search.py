"""Verify the complete search, including changes above the local row count."""
from itertools import combinations_with_replacement

import numpy as np
import pytest

from haploom import chromosome
from haploom.local import LocalResult


def test_carrier_trace_follows_repeated_names_through_uneven_children():
    from types import SimpleNamespace
    from haploom.path_search import seed

    # Three homozygous carriers have a different pair of identical names
    # at the two narrow dictionaries. Each block spans one or more bins.
    labels = np.array([[0, 1, 0], [2, 0, 1], [1, 1, 0], [1, 2, 0], [2, 1, 0]])
    bins = np.array([2, 1, 3, 2, 1])
    rows = np.repeat(1+labels.max(axis=1), bins)
    offsets = np.r_[0, np.cumsum((rows+1)**2)]
    stops = bins.cumsum()
    evidence = np.full((3, offsets[-1]), -12.)
    for first, width, names in zip(offsets[:-1], rows, np.repeat(labels, bins, axis=0)):
        evidence[np.arange(3), first + names*(width+2)] = 0.
    grid = SimpleNamespace(pair=evidence, offsets=offsets, rows=rows,
                           spans=np.column_stack((stops-bins, stops)))
    expected = np.repeat(labels[:, np.argsort(labels[-1])], bins, axis=0)
    paths = seed(grid)
    assert paths.flags.c_contiguous and paths.flags.writeable
    np.testing.assert_array_equal(paths, expected)


def staggered(*, carriers, seed=791, reverse=False, recode=False):
    # Each adjacent pair of founders shares a different local sequence.
    # No block has more than three distinct rows. All four whole paths
    # are distinct, including the one carried only in mixed pairs.
    rng = np.random.default_rng(seed)
    source = ((np.arange(8)[None, :] >> np.arange(3)[:,None]) & 1).astype(np.int8)
    rows = []
    for j in range(4):
        pair = (np.arange(4)-j)%4 < 2
        x = np.zeros(4, int)
        x[~pair] = [1,2]
        rows.append(rng.permutation(3)[x])
    h = np.hstack([source[x] for x in rows])
    k = 3 if carriers=="absent" else 4
    people = list(combinations_with_replacement(range(k if carriers!="mixed" else 3), 2))*3
    if carriers=="mixed":
        people.extend([(i,3) for i in range(3)]*2)
    a,b = np.asarray(people).T
    ad = rng.binomial(20, .002+.498*(h[a]+h[b]))
    bit = np.arange(32)%3 == 2 if recode else np.zeros(32, bool)
    haplotypes = h ^ bit
    ad[:,bit] = 20-ad[:,bit]
    allele = np.array([.002,.5,.998])
    log_gl = ad[...,None]*np.log(allele)+(20-ad)[...,None]*np.log1p(-allele)
    order = np.arange(31,-1,-1) if reverse else np.arange(32)
    sites = np.ones_like(ad, bool)
    blocks=[]
    for j in range(4):
        columns = np.arange(8*j,8*(j+1))
        calls = source[:,order[columns]%8] ^ bit[order[columns]]
        if reverse:
            calls = calls[::-1].copy()
        selected = chromosome._Selected(calls, calls.astype(float), np.ones_like(calls,float),
                                        np.broadcast_to(np.arange(3)[:,None],calls.shape), np.zeros(8))
        blocks.append(LocalResult(columns[0],columns[-1]+1,columns,None,selected))
    from haploom import path_data
    data = path_data.prepare_data(log_gl[:,order],np.broadcast_to([.25,.5,.25],log_gl.shape),
                                  sites,1+np.arange(len(order)),depth=20*sites,outlier=.001)
    result = chromosome._assemble(data,blocks,np.arange(4),np.repeat(np.arange(4)*.01,8),
                                  .005, map, 0)
    return haplotypes[:k,order],result


@pytest.mark.parametrize("carriers",["all","mixed","absent"])
def test_staggered_aliases_allow_extra_paths_but_not_duplicates(carriers):
    target, fitted = staggered(carriers=carriers)
    assert sorted(map(tuple, fitted.calls)) == sorted(map(tuple, target))
    assert len(fitted.frequency) == len(target)
    # Normalization of frequencies, allowing reduction and EM tolerance.
    np.testing.assert_allclose(fitted.frequency.sum(),1.,rtol=1e-9,atol=1e-10)


def test_staggered_identifiable_paths_survive_reversal_row_labels_and_allele_flip():
    target, fitted = staggered(carriers="mixed",reverse=True,recode=True)
    assert sorted(map(tuple, fitted.calls)) == sorted(map(tuple,target))


@pytest.mark.parametrize("k", [5, 6, 7])
def test_parent_selects_its_own_paths_across_uneven_local_dictionaries(k):
    """The same ten local alphabets can support different parent counts."""
    from haploom import path_data

    widths = (4, 5, 5, 6, 4, 5, 7, 8, 6, 6)
    rng = np.random.default_rng(240319)
    blocks, transmitted, labels = [], [], []
    for j, width in enumerate(widths):
        # Sixteen distinct bit patterns have balanced contrasts. Every
        # row has the same confidence, including the extraneous rows.
        pattern = (np.arange(16)[None, :] & np.arange(1, width+1)[:, None])
        bits = (np.bitwise_count(pattern) % 2).astype(np.int8)
        panel = bits ^ rng.integers(2, size=16, dtype=np.int8)
        label = rng.permutation(width)[(np.arange(k)-j) % k % width]
        transmitted.append(panel[label])
        labels.append(label)
        selected = chromosome._Selected(panel, panel.astype(float), np.ones_like(panel, float),
                                        np.broadcast_to(np.arange(width)[:, None], panel.shape), np.zeros(16))
        first = 16*j
        blocks.append(LocalResult(first, first+16, first+np.arange(16), None, selected))
    target = np.hstack(transmitted)
    left, right = np.array(list(combinations_with_replacement(range(k), 2))*3).T
    dosage = target[left]+target[right]
    gl = np.where(dosage[..., None] == np.arange(3), 0., -8.)
    observed = np.ones_like(dosage, bool)
    m = np.repeat(np.arange(len(widths))*.01, 16)
    data = path_data.prepare_data(gl, np.broadcast_to([.25,.5,.25], gl.shape), observed,
                                  1+np.arange(len(m)), depth=observed*16, outlier=.001)
    result = chromosome._assemble(data, blocks, tuple(range(len(blocks))), m, .005, map, 0)
    assert sorted(map(tuple, result.calls)) == sorted(map(tuple, target))
    level, = [v for v in result.history if v["operation"] == "assembly level"]
    assert (level["level"], level["inputs"], level["outputs"]) == (1, len(widths), 1)
    join, = level["batches"]
    assert join["passes"][0]["quota"] == 32
    assert join["edges"] == len(widths)*(len(widths)-1)//2
    assert join["count"] == k
    for b, donors in enumerate(labels):
        assert sorted(result.paths[:, b]) == sorted(donors)


@pytest.mark.parametrize("reverse", [False, True])
def test_repeated_splits_recover_two_incorrect_connections(reverse):
    """One accepted repair must leave the other connection open to challenge."""
    from haploom import path_data, path_search

    # Each half has four distinct rows. Two over-joined starts combine
    # the left and right of different founders. All six actual words
    # have full carriers, with one group more numerous than the other.
    target = np.array([[0, 0], [1, 1], [2, 0], [0, 2], [3, 1], [1, 3]])
    patterns = np.repeat(np.eye(4, dtype=np.int8), 3, axis=1)
    if reverse:
        target = target[:, ::-1]
        patterns = patterns[:, ::-1].copy()
    people = np.repeat(np.arange(len(target)), [12, 8, 7, 6, 5, 4])
    calls = np.hstack([patterns[col] for col in target.T])
    dosage = 2*calls[people]
    gl = np.where(dosage[:, :, None] == np.arange(3), 0., -7.)
    seen = np.ones_like(dosage, bool)
    data = path_data.prepare_data(gl, np.broadcast_to([.3,.4,.3], gl.shape), seen,
                                  1+np.arange(24), depth=12*seen, outlier=.001)
    blocks = []
    for start in (0, 12):
        panel = chromosome._Selected(patterns, patterns.astype(float), np.ones_like(patterns, float),
                                     np.broadcast_to(np.arange(4)[:, None], patterns.shape), np.zeros(12))
        blocks.append(LocalResult(start, start+12, np.arange(start, start+12), None, panel))
    m = np.repeat([0., .01], 12)
    grid = path_search.prepare(data, blocks, m, .005, map)
    initial = path_search.fit(grid, np.tile(np.arange(4), (2, 1)))
    events, rivals = [], []
    result = path_search._extend(grid, blocks, data, np.diff(m), initial, events, rivals, None)
    assert sorted(map(tuple, result.paths.T)) == sorted(map(tuple, target))
    assert [e["count"] for e in events if e.get("accepted") and e["operation"]=="split"] == [5, 6]
    assert any(np.array_equal(p.paths, initial.paths) for p in rivals)


def test_frequency_convergence_belongs_to_the_retained_solution():
    from haploom import path_data, path_search

    # One read identifies label 0 on its designated copy. The other
    # copy is unobserved. With p the frequency of label 0, its expected
    # count is 1+p, so the EM map is (1.5+p)/3 with fixed point .75.
    transfer = np.full((1, 1, 3, 3, 2), -np.inf)
    transfer[0, 0, 0, :, 0] = 0.
    transfer[0, 0, 2, :, 0] = -np.log(2.)
    grid = path_search.Grid(path_data.marginal_scores(transfer).reshape(1, 9),
                            np.array([0, 9]), np.array([2]), np.empty(0),
                            np.array([[0, 1]]), np.array([0]), 0., transfer.reshape(1, 9, 2))
    paths = np.array([[0, 1]])
    # At .75 the derivative of the variational bound is positive.
    # Starting just above, the first point wins even though the
    # subsequent iteration approaches .75. Below, the fixed point wins.
    early = path_search.fit(grid, paths, np.array([.751, .249]))
    later = path_search.fit(grid, paths, np.array([.749, .251]))
    assert early.updates == 1 and not early.converged
    assert later.converged and later.updates > 1
    assert early.sweeps > early.updates and early.terminal_converged
    assert later.sweeps == later.updates and later.terminal_converged

    # Add 63 uninformative samples. The residual contracts by at most
    # 4/129 of its magnitude per sweep, including the bounded secant.
    slow = np.zeros((64, 1, 3, 3, 2))
    slow[..., 1] = -np.inf
    slow[:1] = transfer
    other = path_search.Grid(path_data.marginal_scores(slow).reshape(64, 9),
                             grid.offsets, grid.rows, grid.reset, grid.spans, grid.starts,
                             grid.mass, slow.reshape(64, 9, 2))
    limited = path_search.fit(other, paths, early.frequency)
    assert limited.sweeps == path_search._FREQUENCY_UPDATES
    assert limited.terminal_converged is False and not limited.converged
    assert early.updates == limited.updates == 1
    np.testing.assert_allclose(limited.frequency, early.frequency, rtol=1e-9, atol=1e-10)
    # The fitted residual threshold allows O(1e-6) frequency error.
    np.testing.assert_allclose(early.frequency, [.751, .249], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(later.frequency, [.75, .25], rtol=1e-9, atol=2e-6)


def test_frequency_tie_retains_the_actual_converged_sweep():
    from haploom import path_data, path_search

    # Two unambiguous copies of each label. The literal log frequency
    # term cancels its subtraction in the integrated-draw bound for
    # every positive start, but only equal frequencies are stationary.
    transfer = np.full((2, 1, 3, 3, 2), -np.inf)
    transfer[0, 0, 0, 0, 0] = transfer[1, 0, 1, 1, 0] = 0.
    grid = path_search.Grid(path_data.marginal_scores(transfer).reshape(2, 9),
                            np.array([0, 9]), np.array([2]), np.empty(0),
                            np.array([[0, 1]]), np.array([0]), 0., transfer.reshape(2, 9, 2))
    for order in (np.arange(2), np.array([1, 0])):
        fit = path_search.fit(grid, order[None], np.array([.6, .4])[order])
        assert fit.converged and fit.terminal_converged
        assert fit.updates == fit.sweeps == 2
        np.testing.assert_allclose(fit.frequency, .5, rtol=1e-9, atol=1e-10)
        # The retained likelihood and reported convergence must refer
        # to the same evaluation, including after a change of slot order.
        np.testing.assert_allclose(fit.log_likelihood, 2*np.log(.5), rtol=1e-9, atol=1e-10)


def test_frequency_step_remains_inside_ascent_region():
    from haploom.path_search import _frequency_step

    # Includes growing and reversed secants and a rare, rapidly
    # shrinking label. The bound is in nats, with reduction tolerance.
    rng = np.random.default_rng(61)
    for k in (3, 12, 30):
        for _ in range(48):
            start, target, current, update = rng.dirichlet(np.full(k, .45), size=4)
            proposal = _frequency_step(current, update, (start, target))
            assert np.all(proposal > 0.)
            np.testing.assert_allclose(proposal.sum(), 1., rtol=1e-9, atol=1e-10)
            assert update @ np.log(proposal/current) >= -1.e-9


def test_origin_comparison_bounded_allocation():
    from haploom import path_search as search

    # Sum the separate relative odds explicitly, including the intact
    # possibility. The tolerance covers only log reduction order.
    differences = np.array([-1.3, 2.1, 3.2])
    relative = np.exp(-differences).sum()
    score = search._origin_score(87., 4., differences, np.zeros(3))
    np.testing.assert_allclose(score, 91.+np.log(relative/(1.+relative)), rtol=1e-9, atol=1e-9)
    prior = np.array([-.1, .3, .5])
    weighted = np.exp(prior-differences).sum()/(1.+relative)
    score = search._origin_score(87., 4., differences, prior)
    np.testing.assert_allclose(score, 91.+np.log(weighted), rtol=1e-9, atol=1e-9)
    for d in (-5000., 5000.):
        score = search._origin_score(87., 4., np.full(3,d), np.zeros(3))
        assert np.isfinite(score) and score <= 91. + 1.e-9


@pytest.mark.parametrize("reset", [0., .23, 1.])
@pytest.mark.parametrize("rows,width", [([1, 1, 0], 3), ([1, 1, 1], 4)])
def test_shared_label_prior_against_all_outgoing_assignments(reset, rows, width):
    from itertools import product
    from types import SimpleNamespace
    from haploom.path_search import _shared_labels

    def direction(x, y, size):
        ratio = 1.
        for label in set(x):
            dest = y[x == label]
            # Explicitly integrate the common target. Conditional on it
            # each peer independently keeps that target or redraws.
            same = sum(np.prod(reset/size+(1.-reset)*(dest == j))
                       for j in range(size))/size
            ratio *= .5 + .5*same*size**len(dest)
        return ratio

    grid = SimpleNamespace(spans=np.array([[0, 1], [1, 2]]), rows=np.array([2, width]),
                           reset=np.array([reset]))
    total = 0.
    for targets in product(range(width), repeat=len(rows)):
        paths = np.stack((rows, targets))
        expected = []
        for drop in range(-1, len(rows)):
            left, right = paths[:, np.arange(len(rows)) != drop]
            forward = direction(left, right, width)
            reverse = direction(right, left, 2)
            expected.append(np.log(.5*(forward+reverse)))
        total += direction(*paths, width)/width**len(rows)
        # Grouped logs and direct products use different reduction orders.
        np.testing.assert_allclose(_shared_labels(grid, paths), expected, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(total, 1., rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("reverse", [False, True])
def test_one_transmitted_set_supplying_different_founder_assignments(reverse):
    """Two intact donors and a repeated shared sequence from their ends."""
    from haploom import path_data, path_search as search
    rows = np.array([[0]*8,[1]*8], np.int8)
    sequences = np.array([[0,0],[1,1],[0,1]])
    if reverse:
        sequences = sequences[::-1, ::-1].copy()
    count = [3,10,10] if reverse else [10,10,3]
    observed = np.repeat(rows[sequences].reshape(3,-1), count, axis=0)
    gl = np.where(2*observed[...,None] == np.arange(3), 0., -7.)
    data = path_data.prepare_data(gl, np.broadcast_to([.25,.5,.25],gl.shape),
                                  np.ones_like(observed,bool), 1+np.arange(16),
                                  depth=np.full_like(observed,12), outlier=.001)
    blocks=[]
    for start in (0,8):
        selected = chromosome._Selected(rows,rows.astype(float),np.ones_like(rows,float),
                                        np.broadcast_to(np.arange(2)[:,None],rows.shape),np.zeros(8))
        blocks.append(LocalResult(start,start+8,start+np.arange(8),None,selected))
    m = np.repeat([0.,.001],8)
    grid = search.prepare(data,blocks,m,.005,map)
    transmitted = search.fit(grid,sequences.T.copy())
    costs = [search.fit(grid,np.delete(transmitted.paths,i,axis=1)).score for i in range(3)]
    correct = int(np.argmax(costs))
    assert correct == (0 if reverse else 2)
    owner = search.fit(grid,sequences[[1,0 if reverse else 2]].T.copy())
    history, rivals = [], [transmitted, search.fit(grid,sequences[::-1].T.copy())]
    winner = search._ownership(grid,blocks,data,np.diff(m),owner,history,rivals)
    event, = history
    assert event["operation"] == "origin" and event["changed"]
    assert len(winner.frequency) == 2
    assert sorted(map(tuple,winner.paths.T)) == [(0,0),(1,1)]
    # An identical template set in a different order cannot create
    # another role, bolster its support or manufacture a tie.
    assert len(event["tied_rows"]) == 1
    assert event["gain"] > 1.
    # Omitting either intact row leaves two coincident labels on one
    # side and two different labels on the other. Only the coincident
    # direction loses the coupled term of the orientation mixture.
    correction = np.full(3, np.log(1.-.25*(1.-grid.reset[0])**2))
    correction[correct] = 0.
    # The class probability already accounts for retaining all three.
    # Within the class only the inherited words have omission weights.
    from haploom.path_novelty import origin_contrasts
    contrast = origin_contrasts(data, blocks, grid, transmitted, np.diff(m))
    adjusted = correction-contrast
    expected = adjusted.max()-adjusted
    relative = np.asarray(event["conditional_support"])
    np.testing.assert_allclose(relative.max()-relative, expected, rtol=1.e-8, atol=1.e-7)
    assert int(adjusted.argmax()) == correct
    # The incoming roster itself competes on exactly the three common
    # transmissions. Its measured deficit replaces its nomination gap.
    assert event["assignment_gain"] > 1.
    incoming = search._signature(owner.paths)
    gaps = {search._signature(p.paths):winner.score-p.score for p in rivals if len(p.frequency)==2}
    assert len(gaps) == 2
    for i in range(3):
        if i != correct:
            key = search._signature(np.delete(transmitted.paths, i, axis=1))
            margin = event["assignment_gain"] if key == incoming else expected[i]
            np.testing.assert_allclose(gaps[key], margin, rtol=1.e-8, atol=1.e-7)


@pytest.mark.parametrize("reverse", [False, True])
def test_transmission_refinement_precedes_owner_projection(reverse):
    """A misplaced end in a split must compete while its third path is present."""
    from haploom import path_data, path_search as search
    rows = np.repeat(np.array([[0], [1]], np.int8), 8, axis=1)
    truth = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 1, 1]])
    start = truth.copy()
    start[0, -1] = 1
    if reverse:
        truth = truth[:, ::-1]
        start = start[:, ::-1].copy()
    # Each possible two-path projection of the starting transmission
    # loses the intact all-REF owner. Three samples share the mosaic.
    observed = np.repeat(rows[truth].reshape(3, -1), [10, 10, 3], axis=0)
    gl = np.where(2*observed[..., None] == np.arange(3), 0., -7.)
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape),
                                  np.ones_like(observed, bool), 1+np.arange(32),
                                  depth=np.full_like(observed, 12), outlier=.001)
    selected = chromosome._Selected(rows, rows.astype(float), np.ones_like(rows, float),
                                    np.broadcast_to(np.arange(2)[:, None], rows.shape), np.zeros(8))
    blocks = [LocalResult(i, i+8, i+np.arange(8), None, selected) for i in range(0, 32, 8)]
    m = np.repeat(np.arange(4)*.001, 8)
    grid = search.prepare(data, blocks, m, .005, map)
    owner = search.fit(grid, start[:2].T.copy())
    history, rivals = [], [search.fit(grid, start.T.copy())]
    winner = search._ownership(grid, blocks, data, np.diff(m), owner, history, rivals)
    event = history[-1]
    assert event["operation"] == "origin"
    improved = rivals[event["transmitted"]]
    assert search._signature(improved.paths) == search._signature(truth.T)
    assert search._signature(winner.paths) == search._signature(truth[:2].T)
    assert any(e["operation"] == "transmission" and e["accepted"] for e in history)
    # Refitting independently can change near-stationary frequencies.
    reference = search.fit(grid, truth.T.copy())
    np.testing.assert_allclose(improved.score, reference.score, rtol=1e-8, atol=1e-6)


@pytest.mark.parametrize("shift", [0, 2])
def test_revisited_width_keeps_the_supported_higher_scoring_panel(shift):
    """A dropped row and a weaker regrowth can occupy the same width."""
    from haploom import path_data, path_search

    # Each of four distinguishable chromosomes has intact carriers.
    # The accepted start incorrectly connects the final part of 3 to 1.
    rows = np.repeat(np.eye(4, dtype=np.int8), 3, axis=1)
    observations = np.repeat(np.tile(rows, (1, 2)), 5, axis=0)
    gl = np.where(2*observations[:, :, None] == np.arange(3), 0., -6.)
    bp = 1 + np.arange(24)
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape),
                                  np.ones_like(observations, bool), bp,
                                  depth=np.full_like(observations, 10), outlier=.001)
    blocks = []
    for start in (0, 12):
        release = chromosome._Selected(rows, rows.astype(float), np.ones_like(rows, float),
                                        np.broadcast_to(np.arange(4)[:, None], rows.shape), np.zeros(12))
        blocks.append(LocalResult(start, start+12, np.arange(start, start+12), None, release))
    m = np.repeat([0., .01], 12)
    grid = path_search.prepare(data, blocks, m, .005, map)
    source = np.tile(np.arange(4), (2, 1))
    earlier = path_search.fit(grid, np.roll(source, shift, axis=1))
    lower = path_search.fit(grid, source[:, :3])
    changed = source.copy()
    changed[1, 3] = 1
    regrown = path_search.fit(grid, changed)
    rivals, events = [lower, earlier], []
    winner = path_search._finalists(grid, blocks, data, np.diff(m), regrown, events, rivals)
    assert winner is earlier
    assert events[-1]["gain"] > 1. and events[-1]["count_margin"] > 1.
    assert any(r is regrown for r in rivals) and all(r is not winner for r in rivals)
    # No fresh comparison when the incumbent already leads.
    assert path_search._finalists(grid, blocks, data, np.diff(m), winner, events, rivals) is winner
    assert len(events) == 1


@pytest.mark.parametrize("lead, expected", [(4.e-12, 1), (1.e-5, 3)])
def test_nominations_resolve_only_material_differences(lead, expected):
    from haploom.path_search import _best_swaps

    # Several placements can be equally predictive without being the
    # same permutation. Reduction noise must not move the representative.
    paths = np.tile([0, 1], (4, 1))
    values = np.zeros((3, 2, 2))
    values[:, 0, 1] = [0., -1., lead]
    (_, cut, i, j), = _best_swaps(values, paths)
    assert (cut, i, j) == (expected, 0, 1)


def test_joint_rethreading_has_one_price_for_every_row_order():
    from types import SimpleNamespace
    from haploom import path_search as search

    grid = SimpleNamespace(spans=np.column_stack([np.arange(7), 1+np.arange(7)]),
                           reset=np.full(6, .03), rows=np.full(7, 4))
    owners = np.tile(np.arange(4), (7, 1))
    upper = np.column_stack((owners, owners[:, 0]))
    upper[2:, [1, 2]] = upper[2:, [2, 1]]
    upper[5:, [0, 3]] = upper[5:, [3, 0]]
    upper[2:5, [0, 3]] = upper[2:5, [3, 0]]
    # The same shared stretches are charged once, regardless of the
    # order of owners or the orientation of the chromosome.
    def score(paths):
        p = SimpleNamespace(paths=paths, score=search._path_prior(grid, paths))
        return search._roster_score(grid, p)

    for ordered in (upper[:, ::-1], upper[::-1], upper[::-1, ::-1]):
        # Opposite reductions of exactly the same structural log terms.
        np.testing.assert_allclose(score(ordered), score(upper), rtol=1.e-8, atol=1.e-9)


def test_indistinguishable_complements_share_the_first_mesh_nomination():
    from haploom import path_beam, path_roster, path_search

    # Two homozygotes differ by less than the log-score tolerance
    # across all observations. Neither ordering should gain a vote.
    x = np.zeros((9, 2, 2))
    x[:, 0, 1] = x[:, 1, 0] = -8.
    pool = path_beam.beam([2, 1], {}, 2)
    costs = path_roster._charges([2, 1], len(pool.paths), len(x))
    outputs = []
    for sign in (-1., 1.):
        x[:, 1, 1] = sign * path_search._SCORE_TOLERANCE / 20
        tables = [np.exp(x), np.ones((len(x), 1, 1))]
        ids, _, ties, *_ = path_roster._greedy(tables, pool, costs, 1, map)
        assert ties == 1
        outputs.append(pool.paths[ids])
    np.testing.assert_array_equal(outputs[0], outputs[1])


def test_repair_precedes_count_for_both_nominations():
    # A shared local row is used by different complete chromosomes.
    # The actual mesh delivers a wider panel than the direct start.
    truth, result = staggered(carriers="mixed")
    parent, = [e for e in result.history if e["operation"] == "parent search"]
    for events in (result.history, parent["edits"]):
        operations = [e["operation"] for e in events]
        initial = operations.index("initial")
        assert operations[initial+1] == "initial refinement"
        assert operations.index("count") > initial+1
    assert len(result.frequency) == len(truth)
