"""Joint changes that defeat every single transposition."""

from itertools import permutations

import numpy as np
import pytest

from haploom.path_cycle import cycles
from haploom.path_search import Grid, Panel
from haploom.path_sum import score


def _check(actual, expected):
    # Complete path re-evaluation and the short conditional contraction
    # have different reduction orders. The tolerances are far below
    # the rotation margins in these examples.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, equal_nan=False)


def _case(terms, reset, paths=None, frequency=None, mass=.02):
    n, m, _ = terms[0].shape
    k = m-1
    bins = len(terms)
    packed = np.hstack([x.reshape(n, -1) for x in terms])
    ids = np.arange(bins)
    grid = Grid(packed, np.arange(bins+1)*m*m, np.full(bins, k), np.asarray(reset),
                np.column_stack((ids, ids+1)), ids, mass,
                np.repeat(packed[..., None], 2, axis=2) - np.log(2.))
    if paths is None:
        paths = np.tile(np.arange(k), (bins, 1))
    if frequency is None:
        frequency = np.full(k, 1/k)
    value = score(*grid.args(paths, frequency))
    panel = Panel(paths, frequency, value.sum(), value, True, 1)
    messages = grid.messages(panel, flanks=True, swaps=True)
    return grid, panel, messages, cycles(grid, panel, messages=messages)


def _diagonal(profiles):
    n, k = np.shape(profiles)
    logs = np.full((n, k+1, k+1), -19.)
    row = np.arange(k)
    logs[:, row, row] = np.log(profiles)
    return logs


def _parity(k, strict):
    # A balanced orbit of rotations. The marginal cross association
    # cannot separate even and odd assignments. The joint sums can.
    h = np.full((3, k), 1e-7)
    for i in range(3):
        h[i, :3] = np.roll([.002, .8, 2.9], i)
    x = np.repeat(h, 3, axis=0)
    y = np.tile(h, (3, 1))
    x = np.repeat(x, 5, axis=0)
    y = np.repeat(y, 5, axis=0)
    if strict:
        weak = np.full((3, k), .41)
        weak[np.arange(3), np.arange(3)] = 1.
        x = np.vstack((x, weak, weak))
        y = np.vstack((y, np.roll(weak, -1, axis=0), np.roll(weak, -1, axis=0)))
    independent = np.repeat(np.eye(k)[3:] + 1e-6, 3, axis=0)
    return _diagonal(np.vstack((x, independent))), _diagonal(np.vstack((y, independent)))


@pytest.mark.parametrize("k", [3, 5, 30])
def test_joint_rotation_escapes_every_losing_swap(k):
    terms = _parity(k, True)
    grid, panel, messages, result = _case(terms, [.003])
    assert np.max(messages.swaps[0][np.triu_indices(k, 1)]) < -1.
    cut, order, gain = next(result.moves)
    assert cut == 1 and gain > .1
    np.testing.assert_array_equal(order, [1, 2, 0, *range(3, k)])
    fresh = score(*grid.args(np.vstack((panel.paths[0], order)), panel.frequency))
    _check(gain, (fresh-panel.log_likelihood).sum())
    # Proposals never change the nominal state or incoming messages.
    _check(next(cycles(grid, panel, messages=messages).moves)[2], gain)
    _check(score(*grid.args(panel.paths, panel.frequency)), panel.log_likelihood)


@pytest.mark.parametrize("k", [3, 5])
def test_both_rotations_tie_even_with_independent_additional_rows(k):
    terms = _parity(k, False)
    _, _, messages, scan = _case(terms, [.003])
    assert np.max(messages.swaps[0][np.triu_indices(k, 1)]) < -1.
    moves = list(scan.moves)
    assert {tuple(order) for _, order, _ in moves} == {
        (1, 2, 0, *range(3, k)), (2, 0, 1, *range(3, k)),
    }
    _check([gain for _, _, gain in moves], 0.)
    assert scan.omitted == 0 and scan.tied[0]["equal"] == 2
    assert scan.tied[0]["equal_rows"] == (0, 1, 2)


def test_joint_budget_cannot_split_a_tie_across_distinct_cuts():
    # Both rotations fit at each boundary. The six indistinguishable
    # complete proposals cannot fit together in the three-row budget.
    # A tiny contrast inside the 1e-7 nat band must not select three.
    t = np.arange(4*7*4*4).reshape(4, 7, 4, 4)
    terms = 1.e-11*np.sin(t)
    for order in (slice(None), slice(None, None, -1)):
        _, _, _, scan = _case(terms[:, order], [.03]*3)
        assert not scan.ranked and scan.omitted == 6
        assert scan.affected == tuple((i, cut) for i in range(3) for cut in range(1, 4))
        assert [event["equal"] for event in scan.tied] == [2, 2, 2]


def test_rotation_decision_uses_all_carriers_across_sample_slices():
    # Place the orientation witnesses near one end. An individual
    # slice can be indifferent, but the combined likelihood is strict.
    terms = [np.repeat(side, 200, axis=0) for side in _parity(3, True)]
    for order in (slice(None), slice(None, None, -1)):
        grid, panel, _, scan = _case([side[order] for side in terms], [.003])
        (cut, perm, gain), = scan.moves
        assert cut == 1 and tuple(perm) == (1, 2, 0)
        moved = panel.paths.copy()
        moved[cut:] = moved[cut:, perm]
        fresh = score(*grid.args(moved, panel.frequency))
        _check(gain, (fresh-panel.log_likelihood).sum())


def _ring(k):
    i = np.arange(k)
    x = np.eye(k)+1e-8
    y = .68*np.eye(k)+1e-8
    y[i, (i+1) % k] = 1.
    return _diagonal(x), _diagonal(y)


@pytest.mark.parametrize("k", [4, 6, 30])
def test_larger_rotation_unchanged_by_reflection_and_relabeling(k):
    x, y = _ring(k)
    paths = np.tile(np.roll(np.arange(k), 2), (2, 1))
    for terms, shift in (((x, y), 1), ((y, x), -1)):
        grid, panel, messages, scan = _case(terms, [.003], paths)
        assert messages.swaps[0][np.triu_indices(k, 1)].max() < -1
        (cut, order, gain), = scan.moves
        assert cut == 1
        np.testing.assert_array_equal(paths[1, order], (paths[0]+shift) % k)
        fresh = score(*grid.args(np.vstack((paths[0], paths[1, order])), panel.frequency))
        _check(gain, (fresh-panel.log_likelihood).sum())


def test_rejected_orders_share_one_refinement_allowance():
    from haploom import path_search as search

    # Flat observations make every order equivalent, so no acceptance
    # can terminate the comparison early. Each complete word is unique.
    k = 4
    observations = np.zeros((3,k+1,k+1))
    grid, raw, _, _ = _case((observations, observations), [.03])
    panel = search.fit(grid, raw.paths)
    messages = grid.messages(panel, flanks=True, swaps=True)
    seen = {search._signature(panel.paths)}
    rivals, history = [], []
    proposals = []
    for order in permutations(range(k)):
        paths = panel.paths.copy()
        paths[-1] = order
        proposals.append(("rotation", paths, {}))
    for part in (proposals[:5], proposals[:5], proposals[5:10]):
        assert search._challenge(grid,panel,part,history,rivals,seen,messages) is panel
    assert len(rivals) == 9
    # A complete class of two still fits in the two slots left.
    admitted = list(rivals)
    assert search._challenge(grid,panel,proposals[10:12],[],admitted,seen.copy(),messages) is panel
    assert len(admitted) == 2*k + 3
    # Fourteen equally supported proposals cannot spend two slots.
    assert search._challenge(grid,panel,proposals[10:],history,rivals,seen,messages) is None
    assert len(rivals) == 9
    assert history[-1]["operation"] == "stop" and history[-1]["omitted"] == 14
    assert search.omissions(history) == 15  # Unfinished search plus every untested proposal.


@pytest.mark.parametrize("tilt", [-1.e-11, 0., 1.e-11])
def test_fixed_gain_tie_requires_both_frequency_refits(tilt):
    """A common starting frequency makes two different assignments tie."""
    from haploom import path_search as search

    # Reciprocal likelihoods make all three initial rows equally likely
    # across a zero gap. Only exchanging 0 and 1 gives all six carriers
    # the same direction of support. Single-flank anchors forbid edits.
    v = np.tile([0., -1., -1.], (6, 1))
    v[-1, 2] = 1.
    v[:, 2] += tilt
    anchors = _diagonal(np.eye(3)+1.e-6)
    blank = np.zeros_like(anchors)
    left = np.concatenate((_diagonal(np.exp(v)), anchors, blank))
    right = np.concatenate((_diagonal(np.exp(-v)), blank, anchors))
    grid, raw, _, _ = _case((left, right), [0.])
    panel = search.fit(grid, raw.paths)
    messages = grid.messages(panel, flanks=True, swaps=True)
    moves = list(search._moves(grid, panel, messages, []))
    for order in (moves, moves[::-1]):
        history, rivals = [], []
        visited = {search._signature(panel.paths)}
        winner = search._challenge(grid, panel, order, history, rivals, visited, messages)
        first, second = history
        assert first["operation"] == second["operation"] == "suffix"
        _check(first["fixed_gain"], second["fixed_gain"])
        assert first["accepted"] != second["accepted"]
        assert abs(first["score"]-second["score"]) > .1
        np.testing.assert_array_equal(winner.paths[1], [1, 0, 2])
        _check(winner.score, max(first["score"], second["score"]))


def test_materially_better_tied_refits_preserve_both_winners():
    from haploom import path_search as search

    v = np.tile([0., -1., -1.], (6, 1))
    grid, raw, _, _ = _case((_diagonal(np.exp(v)), _diagonal(np.exp(-v))), [0.])
    panel = search.fit(grid, raw.paths)
    messages = grid.messages(panel, flanks=True, swaps=True)
    proposals = [e for e in search._moves(grid, panel, messages, []) if e[0] == "suffix"]
    history, rivals = [], []
    winner = search._challenge(grid, panel, proposals, history, rivals, {search._signature(raw.paths)}, messages)
    assert winner.score > panel.score + 1.
    # No particular order of these two equal representatives is required.
    found = {tuple(q.paths[1]) for q in [winner, *rivals] if abs(q.score-winner.score) < 1.e-7}
    assert found == {(1, 0, 2), (2, 1, 0)}


def test_complete_suffix_tie_overflows_the_nomination_budget():
    from haploom.path_search import fit, polish
    from haploom.path_identity import identity

    # Six equivalent suffixes exceed four slots. Row order or negligible
    # reduction differences cannot turn four of them into tested moves.
    t = np.arange(125).reshape(5, 5, 5)
    terms = 1.e-10*(np.sin(t)+np.sin(t.swapaxes(1, 2)))
    for order in ((0, 1, 2, 3), (3, 0, 1, 2)):
        grid, raw, _, _ = _case((terms, terms[::-1]), [.03], np.tile(order, (2, 1)))
        history, rivals = [], []
        winner = polish(grid, fit(grid, raw.paths), history, rivals)
        event, = (e for e in history if e["operation"] == "proposals")
        assert event["examined"] == 0 and event["omitted"] == 6
        assert set(event["affected"]) == {(i, 1) for i in range(4)}
        assert not rivals
        assert identity(grid, winner, rivals, grid.starts).breaks == (1,)


def test_exact_three_label_ranking_against_all_dense_orders():
    k = 4
    p = np.r_[np.full(k, .98/k), .02]
    rng = np.random.default_rng(7041)
    for reset in (0., .11, .93):
        raw = rng.normal(size=(2, 11, k+1, k+1))
        a, b = raw + raw.swapaxes(2, 3)
        _, _, _, scan = _case((a, b), [reset])
        t = (1-reset)*np.eye(k+1) + reset*p
        pair = t.T @ (np.exp(a)*np.outer(p, p)) @ t

        def direct(order, pair=pair, b=b):
            lookup = [*order, k]
            return np.log((pair*np.exp(b[:, lookup][:, :, lookup])).sum(axis=(1, 2))).sum()

        reference = direct(range(k))
        expected = max((direct(perm)-reference, perm) for perm in permutations(range(k))
                       if sum(i != j for i, j in enumerate(perm)) == 3)
        rotations = [(gain, tuple(perm)) for _, perm, gain in scan.moves if np.count_nonzero(perm != np.arange(k)) == 3]
        if expected[0] > 0:
            assert len(rotations) == 1 and rotations[0][1] == expected[1]
            _check(rotations[0][0], expected[0])
        else:
            assert not rotations


def test_log_range_nonuniform_transport_and_duplicate_shared_cuts():
    n = np.arange(3)
    x = np.full((3, 4, 4), -3000.)
    x[n, n, n] = 0.
    y = np.roll(x, -1, axis=0)
    paths = np.array([[0, 1, 2], [0, 0, 0], [0, 0, 0], [0, 1, 2]])
    neutral = np.zeros_like(x)
    grid, panel, _, scan = _case((x, neutral, neutral, y), [0., 0., 0.], paths)
    (cut, order, gain), = scan.moves
    moved = paths.copy()
    moved[cut:] = paths[cut:, order]
    fresh = score(*grid.args(moved, panel.frequency))
    _check(gain, (fresh-panel.log_likelihood).sum())
    assert gain > 8000
    # With unequal p the right-hand redraw law travels with the labels.
    p = np.array([.13, .25, .62])
    a, b = x, y
    _, _, _, unequal = _case((a, b), [.17], frequency=p, mass=0.)
    full = np.r_[p, 0.]
    t = .83*np.eye(4) + .17*full
    prior = np.exp(a)*np.outer(full, full)

    # In the old suffix coordinates the permutation applies to the
    # prefix before the transition, including its unequal weights.
    (_, order, value), = unequal.moves
    inv = np.argsort(np.r_[order, 3])
    alternative = t.T @ prior[:, inv][:, :, inv] @ t
    reference = np.log(((t.T@prior@t)*np.exp(b)).sum(axis=(1, 2))).sum()
    _check(value, np.log((alternative*np.exp(b)).sum(axis=(1, 2))).sum()-reference)


def test_completely_uninformative_tie_class_and_full_reset():
    blank = np.zeros((2, 6, 6))
    _, _, _, scan = _case((blank, blank), [.02])
    assert not list(scan.moves)
    assert scan.omitted == 20 and scan.tied[0]["omitted_best"] == 20
    assert scan.affected == tuple((i, 1) for i in range(5))
    _, _, _, erased = _case((blank, blank), [1.])
    assert not list(erased.moves) and not erased.omitted and not erased.tied


def test_joint_diagonal_association_can_be_hidden_from_single_copy_profiles():
    k = 4
    centred = np.eye(k) - 1/k
    # A zero-row-sum perturbation of a constant pair table. Every one-copy
    # marginal is uniform, including the right panel with the planted ring.
    h = centred[:, :, None]*centred[:, None, :]
    x = 1 + .45*k*h
    y = 1 + .45*k*(.78*h + np.roll(h, -1, axis=0))
    _check(x.sum(axis=2), k)
    _check(y.sum(axis=2), k)
    terms = [np.pad(np.log(a), ((0, 0), (0, 1), (0, 1))) for a in (x, y)]
    grid, panel, state, scan = _case(terms, [0.], mass=0.)
    assert state.swaps[0][np.triu_indices(k, 1)].max() < -.05
    (_, order, gain), = scan.moves
    np.testing.assert_array_equal(order, [1, 2, 3, 0])
    fresh = score(*grid.args(np.vstack((panel.paths[0], order)), panel.frequency))
    _check(gain, (fresh-panel.log_likelihood).sum())
    assert gain > .08


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("k", [3, 5])
def test_complete_search_against_every_joint_assignment(k, strict):
    """Test the choice and released identities independently of nomination."""
    from haploom.path_identity import identity
    from haploom.path_search import fit, polish

    grid, start, _, _ = _case(_parity(k, strict), [.003])
    original = start.paths.copy()
    initial = fit(grid, start.paths)
    history, rivals = [], []
    winner = polish(grid, initial, history, rivals)
    np.testing.assert_array_equal(initial.paths, original)
    # All six ways of connecting these three rows. The two independent
    # rows of the five-path case are anchored separately. Compare scores
    # from the same incumbent frequencies as the search. A cold fit visits
    # different points on the bound, but must identify the same winners.
    expected, cold = {}, {}
    for order in permutations(range(3)):
        paths = original.copy()
        paths[1,:3] = order
        expected[order] = fit(grid, paths, initial.frequency).score
        cold[order] = fit(grid, paths).score

    def optimal(values):
        best = max(values.values())
        return {order for order, value in values.items() if best-value < 1.e-7}

    _check(winner.score, max(expected.values()))
    tied = optimal(expected)
    assert tied == optimal(cold)
    assert tuple(winner.paths[1,:3]) in tied
    link = identity(grid, winner, rivals, grid.starts)
    if strict:
        assert tied == {(1, 2, 0)}
        np.testing.assert_array_equal(winner.paths[1], [1, 2, 0, *range(3,k)])
        assert not link.flags and not link.breaks
    else:
        assert len(tied) == 3
        retained = {tuple(p.paths[1,:3]) for p in [winner,*rivals]
                    if abs(p.score-winner.score) < 1.e-7}
        assert retained == tied
        assert link.flags == ((0,1), (1,1), (2,1))
        assert link.breaks == ((1,) if k == 3 else ())


def _ambiguous_flanks(size, copies, reverse, identifying=False, repeats=2):
    """Cyclic alternatives for one group and two independent anchored donors."""
    from haploom import chromosome, path_data
    from haploom.local import LocalResult

    k = size+2
    rows = np.repeat(np.eye(k, dtype=np.int8), 3 if size == 3 else 2, axis=1)
    width = rows.shape[1]
    observations = []
    # Missing cells leave each row compatible with the next half of
    # the cycle. Pair swaps lose, several three-way rotations can tie.
    for i in range(size):
        x = 2*rows[i]
        offsets = np.arange(1+size//2)
        right = np.where(rows[(i+offsets) % size].any(axis=0), -1, 0)
        left = np.where(rows[(i-offsets) % size].any(axis=0), -1, 0)
        observations.extend([np.r_[x, right], np.r_[left, x]] * 5)
    for a, b, count in ((size, size, 10), (size+1, size+1, 10),
                        (size, size+1, copies), (0, 0, int(identifying))):
        observations.extend([np.r_[2*rows[a], 2*rows[b]]] * count)
    a, b = np.split(np.asarray(observations), 2, axis=1)
    left, right = (b, a) if reverse else (a, b)
    calls = np.hstack([left]*repeats + [right]*repeats)
    seen = calls >= 0
    gl = np.where((calls[..., None] == np.arange(3)) | ~seen[..., None], 0., -7.)
    m = np.repeat(.001*np.arange(2*repeats), width)
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape), seen,
                                 1+np.arange(len(m)), depth=seen*12, outlier=.001, gaps=np.diff(m))
    selected = chromosome._Selected(rows, rows.astype(float), np.ones_like(rows, float),
                                    np.broadcast_to(np.arange(k)[:, None], rows.shape), np.zeros(width))
    blocks = [LocalResult(i, i+width, i+np.arange(width), None, selected) for i in range(0, len(m), width)]
    return data, blocks, m


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("copies", [0, 2])
@pytest.mark.parametrize("identifying", [False, True])
@pytest.mark.parametrize("repeats", [1, 2])
def test_tied_continuations_survive_an_unrelated_shared_transmission(copies, reverse, identifying, repeats):
    from haploom import chromosome

    data, blocks, m = _ambiguous_flanks(3, copies, reverse, identifying, repeats)
    result = chromosome._assemble(data, blocks, tuple(range(len(blocks))), m, .005, map, 0)
    assert len(result.paths) == 5
    assert not result.breaks
    assert all(np.any((result.paths == i).all(axis=1)) for i in (3, 4))
    expected = tuple((j, 15*repeats) for j, row in enumerate(result.paths) if row[0] < 3)
    assert result.identity_flags == (() if identifying else expected)
    if not identifying:
        _check(result.history[-1]["margin"], 0.)


@pytest.mark.parametrize("omit", [7, 9])
def test_untested_cut_survives_omission_and_word_reordering(omit):
    from haploom import path_identity, path_search

    data, blocks, m = _ambiguous_flanks(7, 2, False)
    grid = path_search.prepare(data, blocks, m, .005, map)
    emitted = np.column_stack((np.tile(np.arange(9), (4, 1)), [7, 7, 8, 8]))
    rivals = [path_search.fit(grid, emitted)]
    start = path_search.fit(grid, np.delete(emitted, omit, axis=1)[:, ::-1].copy())
    panel = path_search._ownership(grid, blocks, data, np.diff(m), start, [], rivals)
    link = path_identity.identity(grid, panel, rivals, np.arange(len(m)))
    affected = tuple((i, 36) for i, row in enumerate(panel.paths.T) if row[0] < 7)
    assert len(affected) == 7 and link.flags == affected
    assert not link.breaks
    assert any(t["kind"] == "untested" and t["gap"] is None for t in link.intervals)


def test_joint_overflow_reaches_the_same_cut_without_an_invented_score():
    from haploom.path_identity import identity
    from haploom.path_search import fit, omissions, polish

    # Five unlinked aliases have 20 equal three-cycles. These compete
    # at a single physical junction, regardless of their multiplicity.
    blank = np.zeros((2,6,6))
    grid, start, _, _ = _case((blank,blank), [.02])
    trace, rivals = [], []
    fitted = polish(grid, fit(grid, start.paths), trace, rivals)
    link = identity(grid, fitted, rivals, np.array([3,11]))
    issue, = [row for row in link.intervals if row["kind"] == "untested"]
    assert issue["cut"] == 11 and issue["rows"] == tuple(range(5))
    assert issue["gap"] is None and issue["alternative"] is None
    assert link.breaks == (11,)
    assert omissions(trace) >= 20


def test_rotation_with_carried_read_order_matches_both_orders_and_rejected_moves():
    # A role-sensitive two-channel transfer on each bin makes different
    # contributions to a move from its row and its column. Try all
    # rotations explicitly at the two internal cuts of a small panel.
    from dataclasses import replace

    rng = np.random.default_rng(279127)
    k, n = 3, 5
    terms = np.zeros((3, n, k+1, k+1))
    grid, panel, _, _ = _case(terms, [.012, .02])
    grid.transfer[:] = np.log(rng.uniform(.01, .99, grid.transfer.shape))
    grid.pair[:] = np.logaddexp.reduce(grid.transfer, axis=-1)
    # Put back the order-averaged marker scores used only for proposals.
    table = grid.pair.reshape(n, 3, k+1, k+1)
    table[:] = np.logaddexp(table, table.swapaxes(2, 3)) - np.log(2.)
    value = score(*grid.args(panel.paths, panel.frequency))
    panel = replace(panel, score=value.sum(), log_likelihood=value)
    messages = grid.messages(panel, flanks=True, swaps=True)
    result = cycles(grid, panel, messages=messages)
    expected = {}
    for cut in (1, 2):
        for order in ((1, 2, 0), (2, 0, 1)):
            moved = panel.paths.copy()
            moved[cut:] = moved[cut:, order]
            delta = score(*grid.args(moved, panel.frequency)) - value
            expected[cut, order] = delta.sum()
    assert min(expected.values()) < -.001 < .001 < max(expected.values())
    gains = {(cut, tuple(order)): gain for cut, order, gain in result.moves}
    best = max(expected, key=expected.get)
    assert best in gains
    for key, gain in gains.items():
        _check(gain, expected[key])
    _check(score(*grid.args(panel.paths, panel.frequency)), value)
