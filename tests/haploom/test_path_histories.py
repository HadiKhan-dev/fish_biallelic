"""Independent sums over all owner histories of a short emitted sequence."""

from scipy.special import logit
from tests.haploom.bit_fixtures import ProbabilityRows
from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp

from haploom.path_novelty import histories


@pytest.mark.parametrize("m,k", [(1, 1), (3, 2), (3, 3), (2, 4)])
def test_ordered_sign_groups_and_all_donor_histories(m, k):
    rng = np.random.default_rng(9163)
    n = 4
    rates = np.array([.0, .19, 1.])
    x = rng.normal(size=(n, m, 6))
    emitted = rng.choice([-33, 5, 8], (n, m))
    groups = rng.choice([-33, 5, 8], (n, k))
    p = rng.random((n, k))
    conditional = rng.random((n, k))
    owners = np.log(np.stack((1.-p, p, 1.-conditional, conditional), axis=-1))
    evidence = x, np.zeros((n, m, 3)), emitted, np.ones((1, m))
    paths, adjust, diagonal = histories(evidence, owners, groups, rates, map)
    if m == k:
        unused, _, direct = histories(evidence, owners, groups, rates, map, trace=False)
        assert unused.shape == (0, m)
        # The forward law at the fixed anchor is independent of the traceback.
        np.testing.assert_allclose(direct, diagonal, rtol=1.e-9, atol=1.e-9)
    axis = np.arange(n)
    alternatives = np.array(list(product(range(k), repeat=n)))
    mass = np.prod((1.-rates)*(np.diff(alternatives, axis=1) == 0) + rates/k, axis=1)/k
    valid = mass > 0.
    for i in range(m):
        signed = groups == emitted[:, [i]]
        alt = np.where(signed, conditional, p)
        ref_term = np.where(signed, x[:, i, 3, None], x[:, i, 0, None])
        alt_term = np.where(signed, x[:, i, 4, None], x[:, i, 1, None])
        logp = np.log((1.-alt)*np.exp(ref_term) + alt*np.exp(alt_term))
        scores = np.log(mass[valid]) + logp[axis, alternatives[valid]].sum(axis=1)
        h = alternatives[valid][scores.argmax()]
        np.testing.assert_array_equal(paths[:, i], h)
        # Exhaustive probabilities and a sequential log sum round differently.
        np.testing.assert_allclose(adjust[i], logsumexp(scores)-logp[axis, h].sum(), rtol=1.e-9, atol=1.e-9)
        if m == k:
            np.testing.assert_allclose(diagonal[i], logsumexp(scores)-logp[:, i].sum(), rtol=1.e-9, atol=1.e-9)

    order = np.arange(k)[::-1]
    moved, other, _ = histories(evidence, owners[:, order], groups[:, order], rates, map)
    np.testing.assert_array_equal(order[moved], paths)
    np.testing.assert_allclose(other, adjust, rtol=1.e-9, atol=1.e-9)


def test_unidentified_aliases_and_conflicting_plateau_evidence():
    x = np.zeros((3, 1, 6))
    ev = x, np.zeros((3, 1, 3)), np.full((3, 1), 40), np.ones((1, 1))
    owners = np.tile(np.array([[0., -np.inf, 0., -np.inf], [-np.inf, 0., -np.inf, 0.]]), (3, 1, 1))
    labels = np.zeros((3, 2), np.int64)
    rates = np.array([0., .1])
    # Exactly tied donors have no name preference in the integral.
    for table in (owners, owners[:, ::-1]):
        _, adjustment, _ = histories(ev, table, labels, rates, map)
        np.testing.assert_allclose(adjustment, 0., rtol=1.e-9, atol=1.e-9)
    x[:, 0, :2] = [[0., -1100.], [-1200., 0.], [0., -1600.]]
    h, adjustment, _ = histories(ev, owners, labels, rates, map)
    np.testing.assert_array_equal(h[:, 0], [1, 1, 0])
    # The second-best legal trajectory loses a hundred nats.
    np.testing.assert_allclose(adjustment, np.log(.025), rtol=1.e-9, atol=1.e-9)


def _partner_inputs(reverse=False, resolve=False, *, copies=3, marks=1):
    """Two donors have opposite phased bits but identical marginal predictions."""
    from types import SimpleNamespace

    from haploom.local import LocalResult

    # X, Y and Z compete with U replacing X. Only U+Z observes
    # the focal bit with a known external partner on both flanks.
    words = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 1], [0, 0, 3, 1]])
    left = np.eye(3, dtype=np.int8)
    mid = np.array([[1, 0, 0], [1, 1, 1], [0, 1, 1], [1, 0, 1]], np.int8)
    marks = 3 if resolve else marks
    mid = np.column_stack((np.repeat(mid[:, :1], marks, axis=1), mid[:, 1:]))
    if resolve:
        mid = np.column_stack((mid, mid[:, 0]))
    tables = [left, left[:, ::-1], mid, np.repeat(np.eye(2, dtype=np.int8), 2, axis=1)]
    hap = np.hstack([table[words[:, j]] for j, table in enumerate(tables)])
    pairs = [(1, 2)]*6 + [(1, 1), (2, 2)]*2 + [(0, 0)] + [(3, 2)]*copies
    dose = hap[pairs, :].sum(axis=1)
    dose[6:10, 6:-4] = -1
    if resolve:
        dose[:-1, -5] = -1
    strength = np.full(dose.shape, 6.)
    strength[:, 6+marks:8+marks] = .45
    strength[10, -4:] = 3.
    step = -1 if reverse else 1
    dose, strength = dose[:, ::step], strength[:, ::step]
    seen = dose >= 0
    gl = np.where((dose[..., None] == np.arange(3)) | ~seen[..., None], 0., -strength[..., None])
    gaps = np.zeros(dose.shape[1]-1)
    gaps[5] = .004
    gaps = gaps[::step].copy()
    blocks = []
    first = 0
    for j in range(4)[::step]:
        calls = tables[j][:, ::step].copy()
        p = .001+.998*calls
        keep = np.ones_like(p)
        labels = np.broadcast_to(np.arange(len(p))[:, None], calls.shape).copy()
        if j == 2:
            t = slice(-marks, None) if reverse else slice(0, marks)
            keep[1:3, t] = .5
            labels[1:3, t] = 1
            calls[1:3, t] = -1
        end = first+calls.shape[1]
        local = ProbabilityRows(calls=calls, alt_probability=p, calibrated_alt_probability=p,
                                row_orientation=keep, orientation_groups=labels,
                                failure_probability=np.zeros(end-first), has_depth=seen[:, first:end].any(axis=1))
        blocks.append(LocalResult(first, end, np.arange(first, end), None, local))
        first = end
    return words, gl, seen, gaps, blocks


def _partner_case(exchange, reverse, resolve):
    from types import SimpleNamespace

    from haploom import chromosome, path_data, path_profile, path_search, path_shadow, path_transmission

    words, gl, seen, gaps, blocks = _partner_inputs(reverse, resolve)
    step = -1 if reverse else 1
    bp = 1+np.arange(seen.shape[1])
    bg = np.broadcast_to([.25, .5, .25], gl.shape)
    data = path_data.prepare_data(gl, bg, seen, bp, depth=8*seen, gaps=gaps, outlier=.001)
    grid = path_search.prepare(data, blocks, np.r_[0., gaps.cumsum()], .005, map)
    order = [2, 1] if exchange else [1, 2]
    current, alternative = [path_search.fit(grid, words[[i, *order], ::step].T.copy()) for i in (0, 3)]
    args = grid, blocks, data, gaps
    _, union, _ = path_transmission._union(grid, current, alternative, None)
    contrast = (*args, union, current)
    check = path_shadow.compare(*contrast, path_profile._owners(*contrast))
    events, rivals = [], []
    owner = path_transmission.resolve(*args, current, events, rivals, earlier=(alternative.paths,))
    event = next(e for e in events if e.get("move") == "retained path")
    assert event["donor_profiles"][0]["renderings"] == (1 if resolve else 2)
    if not resolve:
        assert check.renderings == 2 and check.sequence_range[0] < -1. and check.sequence_range[1] > 1.
        assert check.ambiguous
        # The two full signed gains were -1.4133 and +5.0491 nats.
        # Mixing their equal conditional masses favors the original X.
        assert event["gain"] < -.5 and not event["accepted"]
    # Exercise the same resumed component decision and public release.
    ready = SimpleNamespace(components=(), resume=lambda room: ([], (owner, events, rivals)), append=lambda x: None)
    panels = SimpleNamespace(blocks=blocks, mass=.005)
    result = chromosome.assemble(gl, bg, seen, bp, gaps, panels, depth=8*seen, outlier=.001,
                                 feedback_rounds=0, progress=ready)
    component, = result.components
    rows = np.lexsort(component.paths[:, ::step].T[::-1])
    return (event["gain"], check.sequence, component.paths[rows, ::step],
            np.hstack([s.calls for s in result.segments])[rows, ::step], component.withheld[rows, ::step])


@pytest.mark.parametrize("resolve", [False, True])
def test_tied_donor_polarities_do_not_choose_an_owner_by_name(resolve):
    ref = _partner_case(False, False, resolve)
    for exchange, reverse in ((True, False), (False, True), (True, True)):
        other = _partner_case(exchange, reverse, resolve)
        # Well above differences in the order of signed evidence sums.
        np.testing.assert_allclose(other[:2], ref[:2], rtol=1.e-8, atol=1.e-7)
        for a, b in zip(ref[2:], other[2:], strict=True):
            np.testing.assert_array_equal(a, b)


def test_alias_mass_and_certified_excess_on_a_flat_map():
    from types import SimpleNamespace

    from haploom import chromosome, path_profile
    from haploom.local import LocalResult

    # Thirty different prefixes, but only two relevant suffix spellings.
    k = 30
    prefix = (np.arange(k)[:, None] >> np.arange(5)) & 1
    blocks = []
    for offset, calls in ((0, prefix), (5, np.array([[0], [1]]))):
        width = calls.shape[1]
        groups = np.broadcast_to(np.arange(len(calls))[:, None], calls.shape)
        row = chromosome._Selected(calls.astype(np.int8), logit(calls.astype(float)),
                                   logit(np.ones(calls.shape)), groups, np.zeros(width))
        blocks.append(LocalResult(offset, offset+width, offset+np.arange(width), None, row))
    grid = SimpleNamespace(starts=np.array([0, 5]), spans=np.array([[0, 1], [1, 2]]), map_work=map)
    roster = SimpleNamespace(paths=np.vstack((np.arange(k), np.arange(k) == k-1)), frequency=np.full(k, 1./k))
    evidence = np.zeros((6, 1, 6)), None, np.full((6, 1), -1), None
    args = grid, blocks, roster, evidence, np.zeros(5), np.repeat(roster.paths, [5, 1], axis=0)
    with pytest.raises(path_profile.Unpriced):
        list(path_profile._histories(*args))
    covered = np.arange(6)[:, None] < 5
    choices = {int(words[-1, 0]): np.exp(weight)
               for words, _, weight in path_profile._histories(*args, covered)}
    assert sorted(choices) == [0, 1]
    # Thirty equal terms coalesced in log space, then normalized.
    np.testing.assert_allclose([choices[0], choices[1]], [29/30, 1/30], rtol=1.e-9, atol=1.e-9)


@pytest.mark.parametrize("repeats,positive", [(5, True), (7, True), (7, False)])
def test_multiple_donor_ties_leave_the_next_owner_edit_available(repeats, positive):
    from haploom import chromosome, path_data, path_search as search, path_transmission
    from haploom.local import LocalResult

    # Each plateau gives the same two-way physical tie. A separate
    # founder has its own anchor markers and a disputed end. One sample
    # supports the old end. One or two support the replacement.
    words, raw, observed, _, source = _partner_inputs(copies=6, marks=3)
    blocks, extra, pieces, masks = [], [], [], []
    first, n = 0, len(raw)
    for t, block in enumerate(source*repeats):
        row = block.selected
        k, size = row.calls.shape
        last = t+1 == len(source)*repeats
        add = 2 if last else 1
        length = size+2*add
        p = np.pad(row.alt_probability, ((0, add), (0, 2*add)), constant_values=.001)
        p[k:, size:size+2] = .999
        if last:
            p[:k, -2:] = .5
            p[-1, -2:] = .999
        calls = np.where(p > .5, 1, 0).astype(np.int8)
        calls[:k, :size] = row.calls
        if last:
            calls[:k, -2:] = -1
        keep = np.ones_like(p)
        keep[:k, :size] = row.row_orientation
        groups = np.broadcast_to(np.arange(k+add)[:, None], p.shape).copy()
        groups[:k, :size] = row.orientation_groups
        selected = chromosome._Selected(calls, logit(p), logit(keep), groups, np.zeros(length))
        blocks.append(LocalResult(first, first+length, first+np.arange(length), None, selected))
        extra.append(k)
        first += length
        dose = np.full((n+2+int(positive), length), -1)
        dose[:n, size:size+2], dose[n:, size:size+2] = 0, 2
        if last:
            dose[n, -2:], dose[n+1:, -2:] = 0, 2
        gl = np.where((dose[..., None] == np.arange(3)) | (dose[..., None] < 0), 0., -6.)
        gl[:n, :size] = raw[:, block.indices]
        seen = dose >= 0
        seen[:n, :size] = observed[:, block.indices]
        pieces.append(gl)
        masks.append(seen)
    gl, seen = np.hstack(pieces), np.hstack(masks)
    gaps = np.zeros(first-1)
    gaps[[b.start-1 for b in blocks[2::2]]] = .1
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape), seen, 1+np.arange(first),
                                  depth=8*seen, gaps=gaps, outlier=.001)
    grid = search.prepare(data, blocks, np.r_[0., gaps.cumsum()], .005, map)
    paths = np.column_stack((np.tile(words[:3].T, (repeats, 1)), extra))
    ambiguous, repaired = paths.copy(), paths.copy()
    ambiguous[:, 0] = np.tile(words[3], repeats)
    repaired[-1, 3] += 1
    events, rivals = [], []
    panel = path_transmission.resolve(grid, blocks, data, gaps, search.fit(grid, paths), events, rivals,
                                      earlier=(ambiguous, repaired))
    np.testing.assert_array_equal(panel.paths, repaired if positive else paths)
    votes = [e for e in events if e["operation"] == "owner comparison" and e["move"] == "retained path"]
    assert [e["owner"] for e in votes] == [0, 3] and votes[1]["accepted"] == positive
    spent = sum(q["renderings"] for e in events for q in e.get("donor_profiles", ()))
    assert spent == events[0]["renderings_used"] <= events[0]["rendering_limit"]
    if repeats == 5:
        assert votes[0]["donor_profiles"][0]["renderings"] == 32
        assert not panel.unpriced and votes[0]["gain"] < -1.
    else:
        assert "gain" not in votes[0] and votes[0]["omitted"] == 1
        index, = panel.unpriced
        ambiguous[:, 3] = panel.paths[:, 3]
        np.testing.assert_array_equal(rivals[index].paths, ambiguous)
        checks = [e for e in events if e["operation"] == "owner verification"]
        if positive:
            check, = checks
            assert check["omitted"] == 1 and "gain" not in check
        else:
            # Equally represented ends tie, as does an exchange on
            # unrelated rows. The first cannot suppress the second.
            assert not checks
            ties = [e for e in events if abs(e.get("gain", 1.)) <= search._SCORE_TOLERANCE]
            assert {e["move"] for e in ties} == {"exchange", "retained path"}
            assert len(list(panel.co_winners(rivals))) == 2
