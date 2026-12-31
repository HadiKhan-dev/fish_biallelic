"""Identifiable continuations, duplicate tracts and correlated competitors."""

from scipy.special import logit
from itertools import combinations

import numpy as np
import pytest

from haploom.path_identity import _cover, _histories, identity
from haploom.path_search import Grid, Panel
from haploom.path_sum import score


def _check(actual, expected):
    # Sum orders vary between the conditional probe and a full fitted path.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, equal_nan=False)


def _grid(terms, reset):
    pair = np.log(np.hstack([x.reshape(len(x), -1) for x in terms]))
    rows = np.array([x.shape[-1]-1 for x in terms])
    bins = len(rows)
    return Grid(pair, np.r_[0, np.cumsum((rows+1)**2)], rows, np.asarray(reset),
                np.array([[0, bins]]), np.arange(bins), .06,
                np.repeat(pair[..., None], 2, axis=2) - np.log(2.))


def _panel(grid, paths, p=None):
    paths = np.asarray(paths)
    k = paths.shape[1]
    p = np.full(k, 1./k) if p is None else np.asarray(p)
    value = score(*grid.args(paths, p))
    return Panel(paths, p, value.sum(), value, True, 1)


def _records(result, kind):
    return [r for r in result.intervals if r["kind"] == kind]


def test_a_later_flank_resolves_duplicate_rows_but_frequency_alone_does_not():
    informative = np.array([[.98, .07, .3], [.07, .01, .15], [.3, .15, .3]])
    absent = np.ones_like(informative)
    left = np.stack((informative, absent))
    shared = np.ones((2, 2, 2))
    rows = np.array([[0, 1], [0, 0], [0, 0], [0, 1]])
    sites = np.array([13, 28, 52, 90])
    freq = [.9, .1]
    reset = [.04, 0., .03]
    connected = _grid([left, shared, shared, left], reset)
    resolved = identity(connected, _panel(connected, rows, freq), (), sites)
    assert not resolved.breaks and not resolved.flags
    held = _records(resolved, "weakest")
    assert len(held) == 1 and held[0]["gap"] > 1
    split = _grid([left, shared, shared, left[::-1]], reset)
    ambiguous = identity(split, _panel(split, rows, freq), (), sites)
    assert ambiguous.breaks == (52,)
    assert ambiguous.flags == ((0, 52), (1, 52))
    issue, = _records(ambiguous, "tie")
    assert (issue["first"], issue["last"], issue["rows"]) == (28, 90, (0, 1))
    _check(issue["gap"], 0)
    # A terminal shared tract on the right has no disputed continuation.
    rows[-1] = 0
    tail = identity(split, _panel(split, rows, freq), (), sites)
    assert not tail.breaks and not tail.flags


def test_one_uncertain_pair_does_not_detach_an_informative_third_path():
    data = np.full((2, 4, 4), .05)
    data[:, 2, 2] = .97
    grid = _grid([data, data], [.01])
    sites = np.array([3, 9])
    rows = np.tile(np.arange(3), (2, 1))
    result = identity(grid, _panel(grid, rows), (), sites)
    assert result.flags == ((0, 9), (1, 9))
    assert not result.breaks
    reordered = identity(grid, _panel(grid, rows[:, [2, 0, 1]]), (), sites)
    assert reordered.flags == ((1, 9), (2, 9))
    assert not reordered.breaks
    disconnected = _grid([data, data], [1.])
    reset = identity(disconnected, _panel(disconnected, rows), (), sites)
    assert reset.breaks == (9,) and reset.flags == ((0, 9), (1, 9), (2, 9))


def test_tied_three_cycle_is_invisible_to_single_transpositions():
    left = np.full((3, 4, 4), .03)
    n = np.arange(3)
    left[n, n, n] = .99
    right = left.copy()
    cycle = (n+1) % 3
    right[n, cycle, cycle] = .99
    grid = _grid([left, right], [.02])
    base = _panel(grid, [n, n])
    rival = _panel(grid, [n, cycle])
    renamed = _panel(grid, [cycle, cycle])
    _check(base.score, rival.score)
    sites = np.array([17, 90])
    simple = identity(grid, base, [renamed], sites)
    assert not simple.flags and not simple.breaks
    assert simple.margin is None
    assert len(_records(simple, "weakest")) == 3
    joint = identity(grid, base, [renamed, rival], sites)
    assert joint.breaks == (90,)
    conflict, = _records(joint, "history")
    assert conflict["alternative"] == 1 and conflict["rows"] == (0, 1, 2)
    _check(conflict["gap"], 0)
    _check(joint.margin, 0.)

    # The same alternative can have a raw score and then a controlled
    # comparison after projection. Only the latter can bind. Its archive
    # position is untouched by the earlier comparison or the relabelling.
    from dataclasses import replace

    stronger = replace(rival, score=base.score+8.)
    lower = replace(rival, score=base.score-3.)
    settled = replace(base, prices=((2, lower.score),))
    decision = identity(grid, settled, [stronger, renamed, lower], sites)
    assert not decision.flags and not decision.breaks
    _check(decision.margin, 3.)
    assert [e["alternative"] for e in _records(decision, "tested")] == [2]
    assert [e["alternative"] for e in _records(decision, "nomination")] == [0, 1]
    settled = replace(base, prices=((2, rival.score),))
    tied = identity(grid, settled, [stronger, renamed, rival], sites)
    assert tied.breaks == joint.breaks and tied.flags == joint.flags
    _check(tied.margin, 0.)
    assert _records(tied, "history")[0]["alternative"] == 2


def test_partner_change_count_and_content_do_not_assert_a_global_break():
    neutral = np.ones((2, 3, 3))
    grid = _grid([neutral, neutral], [.02])
    result = identity(grid, _panel(grid, [[0, 0, 1], [0, 1, 0]]), (), np.array([10, 25]))
    mark, = _records(result, "partner")
    assert mark["rows"] == (0,) and mark["before"] == (1,) and mark["after"] == (2,)
    assert not result.breaks
    single = _grid([neutral], [])
    other = identity(single, _panel(single, [[0, 1]]), [_panel(single, [[0, 0]]), _panel(single, [[0]])],
                     np.array([28, 29]))
    assert not other.flags and not other.breaks
    assert _records(other, "content")[0]["rows"] == (1,)
    assert _records(other, "count")[0]["count"] == 1


def test_covered_intervals_are_jointly_minimal_and_reversible():
    bounds = [(1, 3), (2, 4), (4, 7), (6, 7), (7, 8), (9, 10)]
    bins = 12
    selected, _ = _cover(bounds, bins)
    reflected, _ = _cover([(bins-b, bins-a) for a, b in bounds], bins)
    assert selected == [bins-x for x in reversed(reflected)]

    def covers(points):
        return all(any(a <= p <= b for p in points) for a, b in bounds)

    assert covers(selected)
    assert not any(covers(x) for x in combinations(range(1, bins), len(selected)-1))


def test_every_prefix_suffix_and_shared_window_has_one_joint_bijection():
    x = np.array([[0, 1, 2], [0, 0, 1], [0, 1, 0], [0, 0, 0], [1, 2, 0]])
    y = np.array([[1, 2, 0], [0, 0, 1], [0, 0, 1], [0, 0, 0], [1, 0, 2]])
    constraints = list(_histories(x, y))
    for start, stop in combinations(range(len(x)+1), 2):
        same = sorted(map(tuple, x[start:stop].T)) == sorted(map(tuple, y[start:stop].T))
        assert same == (not any(start < a <= b < stop for _, a, b, _ in constraints))


def test_later_flank_can_dispute_another_row_at_the_same_joint_cut():
    x = np.array([[0, 1, 2], [0, 1, 1], [0, 1, 2]])
    y = np.array([[0, 1, 2], [1, 0, 1], [2, 0, 1]])
    # Both panels have 00,11,12 on the last two bins. For the first two
    # bins row 2 still has 21 in both. Its full 212 is absent in the rival.
    assert list(_histories(x, y)) == [
        ("history", 1, 1, (0, 1)),
        ("history", 1, 2, (2,)),
    ]


def test_joint_competitor_preserves_a_whole_row_even_when_its_prefix_is_duplicated():
    x = np.array([[0, 0, 1], [0, 0, 1], [0, 1, 0]])
    y = np.array([[0, 0, 1], [0, 1, 0], [0, 1, 0]])
    # The prefix 00 occurs twice versus once. The complete row 000
    # remains shared, so its identity need not be broken at either edge.
    assert list(_histories(x, y)) == [
        ("history", 1, 1, (1, 2)),
        ("history", 2, 2, (1, 2)),
    ]


@pytest.mark.parametrize("duplicates", [False, True])
def test_content_tie_preserves_complete_words_but_not_a_missing_copy(duplicates):
    # Only 101 loses a copy. With two identical copies, either is
    # eligible. The intact 000 shares the middle label throughout.
    paths = np.array([[0, 1, 1], [0, 0, 0], [0, 1, 1]])[:, :3 if duplicates else 2]
    rival = paths.copy()
    rival[1, 1] = 1
    grid = _grid([np.ones((2, 3, 3))]*3, [.03, .03])
    sites = np.arange(3)

    def project(panel):
        return panel.paths.T.astype(np.int8), np.zeros(len(sites), bool)

    for nominal, other in ((paths, rival[:, ::-1]), (paths[:, ::-1], rival)):
        p, q = _panel(grid, nominal), _panel(grid, other)
        _check(p.score, q.score)
        decision = identity(grid, p, [q], sites, released=project(p), project=project)
        record, = _records(decision, "content")
        missing = nominal[0] == 1
        assert record["rows"] == tuple(np.flatnonzero(missing))
        np.testing.assert_array_equal(decision.conflict, missing[:, None] & (sites == 1))


def test_content_and_flank_disputes_retain_their_distinct_exposed_rows():
    x = np.array([[0, 1, 2, 3], [0, 0, 0, 0], [0, 1, 2, 3]])
    y = np.array([[0, 1, 2, 3], [0, 1, 0, 0], [0, 1, 3, 2]])
    # The intact 000 is present in both. The 101 row loses a label,
    # while 202 and 303 also disagree on the linkage of their flanks.
    expected = [("content", 1, 1, (1, 2, 3)), ("history", 1, 2, (2, 3))]
    assert list(_histories(x, y)) == expected
    assert list(_histories(x[::-1], y[::-1])) == expected
    # A tied transmission with one extra copy can restore this label.
    extra = np.column_stack((y, x[:, 1]))
    assert not any(kind == "content" for kind, *_ in _histories(x, extra))


def test_all_equally_supported_weak_cuts_survive_roundoff_and_reverse():
    # Three copies of the same pattern and a symmetric map place two
    # distinct cuts at the same positive likelihood cost. A map over
    # precise reported positions cannot distinguish them at this scale.
    pattern = np.array([[[.98, .07, .3], [.07, .01, .15], [.3, .15, .3]]])
    sites = np.array([4, 8, 12])
    paths = np.tile([0, 1], (3, 1))

    def links(gaps):
        grid = _grid([pattern]*3, gaps)
        result = identity(grid, _panel(grid, paths), (), sites)
        assert not result.flags and not result.breaks
        records = _records(result, "weakest")
        assert all(x["gap"] > .1 for x in records)
        return [(x["first"], x["last"]) for x in records]

    assert links([.02, .02]) == [(8, 8), (12, 12)]
    assert links([.02 + 1.e-10, .02]) == links([.02, .02 + 1.e-10]) == [(8, 8), (12, 12)]
    # A meaningful change to the same map distinguishes the weaker join.
    assert links([.02, .2]) == [(12, 12)]
    assert links([.2, .02]) == [(8, 8)]


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 0, 3, 1]])
def test_tied_origin_ignores_only_consistent_local_renaming(order):
    from types import SimpleNamespace
    from haploom import chromosome
    from haploom.path_identity import same_transmission

    calls = np.array([[1, 0, 1], [1, 0, 1], [0, 1, 0]], np.int8)
    groups = np.broadcast_to(np.arange(3)[:, None], calls.shape).copy()
    marks = chromosome._Selected(calls, logit(.1+.8*calls), logit(np.ones_like(calls, float)),
                                 groups, np.zeros(3), witness=np.ones_like(calls, bool))
    end = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.int8)
    blocks = [SimpleNamespace(selected=marks), SimpleNamespace(selected=SimpleNamespace(calls=end))]
    grid = SimpleNamespace(spans=np.array([[0, 2], [2, 3]]), rows=np.array([3, 3, 4]),
                           offsets=np.array([0, 16, 32, 57]), transfer=np.zeros((2, 57, 2)))
    x = np.array([[0, 0, 1, 2], [0, 1, 1, 2], [0, 1, 2, 3]])
    y = x.copy()
    y[:2] = np.array([1, 0, 2])[x[:2]]

    def equivalent(candidate):
        left, right = x[:, order], candidate[:, ::-1]
        answer = same_transmission(blocks, grid, left, right)
        assert answer == same_transmission(blocks, grid, right, left)
        return answer

    assert equivalent(y)
    split = y.copy()
    split[0, 0] = 0
    assert not equivalent(split)
    varying = y.copy()
    varying[1] = x[1]
    assert not equivalent(varying)
    marks.witness[0, 0] = False
    assert not equivalent(y)
    marks.witness[0, 0] = True
    marks.bit_log_odds[1, 0] -= .001
    assert not equivalent(y)
    marks.bit_log_odds[1, 0] += .001
    groups[0] = groups[2]
    assert equivalent(y)  # Fixed orientations have no shared sign uncertainty.
    marks.orientation_log_odds.fill(logit(.8))
    assert not equivalent(y)
    marks.orientation_log_odds.fill(np.inf)
    grid.transfer[0, 1, 0] = .001
    assert not equivalent(y)
    grid.transfer[0, 1, 0] = 1.e-13
    assert equivalent(y)


def _assemble_offers(dosage, offers, gap):
    from haploom import chromosome, local, local_release, local_search

    seen = dosage >= 0
    gl = np.where((dosage[..., None] == np.arange(3)) | ~seen[..., None], 0., -7.)
    bg = np.broadcast_to([.25, .5, .25], gl.shape)
    bp = 1+1000*np.arange(gl.shape[1])
    gaps = np.zeros(len(bp)-1)
    # Force only the incoming local proposals. Estimate their grades
    # and let assembly find every path and competitor on its own.
    blocks = []
    start = 0
    for words in offers:
        stop = start+words.shape[1]
        at = np.arange(start, stop)
        if start:
            gaps[start-1] = gap
        block = local._mixed(local.LocalBlock(gl[:, at], bg[:, at], seen[:, at], gaps[at[:-1]]), .001)
        search = local_search._Search(block, .005, len(words), None)
        search.evaluate(words, "local")
        raw = local_release.release(block, search.finish("given"), .005)
        blocks.append(local.LocalResult(start, stop, at, raw, raw))
        start = stop
    panels = local.ContigPanels(tuple(blocks), sum(b.selected.unknown_copies for b in blocks),
                                sum(b.selected.copies for b in blocks), .005, local_release.fit_calibration([]))
    result = chromosome.assemble(gl, bg, seen, bp, gaps, panels, depth=12*seen, outlier=.001, feedback_rounds=0)
    fitted, = result.components
    return fitted


@pytest.mark.parametrize("witness", [None, 0, 1])
@pytest.mark.parametrize("k", [3, 4])
def test_revised_alias_preserves_only_supported_connections(k, witness):
    from haploom import chromosome

    # Three possible donors. Each recipient identifies one flank and
    # excludes one donor on the other side. Two cyclic assignments
    # survive. Opposite carriers resolve disjoint parts of one missing
    # local sequence, all in a single bin. Founder four is an anchor.
    tags = np.repeat(np.eye(k, dtype=np.int8), 3, axis=1)
    half = np.eye(k, dtype=np.int8)[:, :3]
    center = np.column_stack((half, half, tags[:, 9:]))
    records = []
    for i in range(3):
        for side in (1, -1):
            other = np.where(tags[i]+tags[(i+side) % 3], -1, 0)
            active = 2*center[i]
            active[slice(3, 6) if side == 1 else slice(0, 3)] = -1
            row = np.r_[2*tags[i], active, other] if side == 1 else np.r_[other, active, 2*tags[i]]
            records.extend([row]*6)
    if k == 4:
        records.extend([2*np.r_[tags[3], center[3], tags[3]]]*10)
    dosage = np.array(records)
    if witness is not None:
        # Restore a single previously missing right marker in an
        # individual homozygous for the leftmost founder.
        dosage[0, -tags.shape[1]] = 2 if witness == 0 else 0
    shared = center[[0, *range(3, k)]].copy()
    shared[:, :6] = 0
    fitted = _assemble_offers(dosage, (tags, shared, tags), .001)
    width = tags.shape[1]
    middle = fitted.calls[:, width:width+6]
    assert len(middle) == k and np.count_nonzero(fitted.origin[:, width:width+6] & chromosome.SPLIT) == 18
    # Both halves have a supported connection to their own flank.
    for flank, half in ((fitted.calls[:, :width], middle[:, :3]), (fitted.calls[:, -width:], middle[:, 3:])):
        match = (flank[:, None] == tags).all(axis=2)
        np.testing.assert_array_equal(match.sum(axis=0), np.ones(k, int))
        np.testing.assert_array_equal(half, np.eye(k, dtype=np.int8)[match.argmax(axis=1), :3])
    affected = np.flatnonzero(middle[:, :3].sum(axis=1) == 1)
    if witness is None:
        assert fitted.identity_flags == tuple((i, width+3) for i in affected)
        assert fitted.breaks == ((width+3,) if k == 3 else ())
        _check(fitted.history[-1]["margin"], 0.)
    else:
        assert not fitted.identity_flags and not fitted.breaks
        np.testing.assert_array_equal(middle[:, 3:], np.roll(middle[:, :3], witness, axis=1))
    if k == 4:
        common, = np.flatnonzero(~middle.any(axis=1))
        np.testing.assert_array_equal(fitted.calls[common], np.r_[tags[3], center[3], tags[3]])


@pytest.mark.parametrize("witnesses", [1, 6])
def test_surviving_owner_preserves_an_agreed_gap_after_an_unrelated_split(witnesses):
    # Three cyclically ambiguous owners and two anchors. The fourth
    # owner's partner in the first gap depends on the continuation.
    # Independent fourth-owner observations cover the second gap.
    tags = np.repeat(np.eye(5, dtype=np.int8), 3, axis=1)
    bridge = np.repeat(np.eye(3, dtype=np.int8), 3, axis=1)
    second = np.array([[0]*4, [1]*4], np.int8)
    missing = np.full(4, -1)
    records = []
    for i in range(3):
        other = np.where(tags[i]+tags[(i+1) % 3], -1, 0)
        observed = second[0] if i == 0 else missing
        records.extend([np.r_[2*tags[i], missing, 2*bridge[0], observed, other]]*6)
        other = np.where(tags[i]+tags[(i-1) % 3], -1, 0)
        first = 2*(np.arange(4) == i)
        observed = missing.copy()
        if i < 2:
            observed[i::2] = 0
        records.extend([np.r_[other, first, 2*bridge[0], observed, 2*tags[i]]]*6)
    for j in range(6):
        observed = second[0] if j < witnesses else missing
        records.append(np.r_[2*tags[3], missing, 2*bridge[1], observed, 2*tags[3]])
    records.extend([2*np.r_[tags[4], second[1], bridge[2], second[1], tags[4]]]*10)
    for i in range(3):
        first = second[1] if i == 0 else missing
        records.extend([np.r_[tags[i]+tags[3], first, bridge[0]+bridge[1], missing, -np.ones(15, int)]]*6)
    result = _assemble_offers(np.asarray(records), (tags, second[:1], bridge, second, tags), 0.)
    role, = np.flatnonzero((result.calls[:, :15] == tags[3]).all(axis=1))
    _check(result.history[-1]["margin"], 0.)
    # The actual competing rosters disagree at the first two sites.
    # Do not copy that disagreement into the other restored tract.
    assert (result.withheld[role, 15:17] & 2).all()
    expected = second[0] if witnesses > 1 else missing
    np.testing.assert_array_equal(result.calls[role, 28:32], expected)


def test_released_split_counts_all_possible_omissions_once():
    # The transmission has two occurrences of the second split allele.
    # Omitting either of those always preserves every call. Omitting
    # the only reference copy can displace just the first founder.
    x, y = np.array([[1, 2, 4]]), np.array([[1, 2, 4, 2]])
    left, right = x.T % 3 - 1, y.T % 3 - 1
    for drops, expected in (((1, 3), [False]*3), ((0, 1), [True, False, False])):
        conflict = np.zeros_like(left, bool)
        release = conflict, np.arange(len(x)), left, right
        for kind, *_ in _histories(x, y, drops, release=release):
            assert kind == "content"
        np.testing.assert_array_equal(conflict[:, 0], expected)


@pytest.mark.parametrize("route", ["fit", "unpriced", "transmission"])
@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 0, 3, 1]])
def test_changed_membership_can_move_an_unchanged_label_between_anchored_owners(route, order):
    from dataclasses import replace
    from haploom import path_profile, path_search

    # The simultaneous exchanges of libraries (01)(23), their left
    # labels and the right labels (02) preserve the data and interchange
    # X and Y. Only membership of A and C changes. B switches owners.
    left, right = np.eye(4, dtype=np.int8), np.eye(3, dtype=np.int8)
    one = np.column_stack((np.where(left, 1., 1.e-10), np.ones(4)))
    two = np.array([[1., .5, .1, 1.], [.1, .5, 1., 1.], [.1, .1, 1., 1.], [1., .1, .1, 1.]])
    grid = _grid([t[:, :, None]*t[:, None, :] for t in (one, two)], [.002])
    grid = replace(grid, spans=np.array([[0, 1], [1, 2]]), starts=np.array([0, 4]), mass=.005)
    candidates = [path_search.fit(grid, np.array([[0, 1, 2, 3], row])[:, order])
                  for row in ([0, 1, 2, 0], [1, 2, 2, 0])]
    sites = np.arange(7)

    def project(panel):
        return np.hstack((left[panel.paths[0]], right[panel.paths[1]])), np.zeros(len(sites), bool)

    for pair in (candidates, candidates[::-1]):
        rivals = []
        winner = path_profile.compare(grid, (), None, (), pair, [], rivals)
        rival, = rivals
        _check(winner.score, rival.score)
        if route == "unpriced":
            winner = replace(winner, prices=(), unpriced=(0,))
        if route == "transmission":
            # The fifth emitted path must be omitted. It shares B but
            # cannot rescue the carrier of B under this projection.
            rivals[0] = _panel(grid, np.column_stack((rival.paths, [3, 1])))
            winner = replace(winner, tied_origins=((0, 0., (4,)),))
        decision = identity(grid, winner, rivals, sites, released=project(winner), project=project)
        expected = np.zeros((4, 7), bool)
        expected[0, [4, 5]] = expected[1, [5, 6]] = True
        labels = winner.paths[0]
        np.testing.assert_array_equal(decision.conflict, expected[labels])
        assert not decision.breaks
        assert {int(labels[i]) for i, _ in decision.flags} == {0, 1}
        if route != "unpriced":
            _check(decision.margin, 0.)


def test_weakest_is_a_conditional_contrast_even_for_one_weak_witness():
    from dataclasses import replace

    left = np.full((1, 3, 3), 1.e-12)
    left[0, 0, 0] = 1.
    right = left.copy()
    right[0, 1, 1] = 1./1.2
    grid = replace(_grid([left, right], [0.]), mass=0.)
    result = identity(grid, _panel(grid, [[0, 1], [0, 1]]), (), np.array([0, 1]))
    record, = _records(result, "weakest")
    # At equal starting frequencies the two joint terms differ by
    # 1.2-fold up to the small left leak. This is weak evidence.
    _check(record["gap"], np.log(1.2))
    assert record["rows"] == (0, 1) and record["first"] == record["last"] == 1
    assert not result.flags and result.margin is None
