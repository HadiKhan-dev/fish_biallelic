"""Whole-bin comparisons for graded and read-linked founder revisions."""

from scipy.special import logit
from types import SimpleNamespace

import numpy as np
import pytest

from haploom import chromosome, local, path_data, path_refit, path_revision, path_search


def _close(observed, expected):
    # Leave ample room for different orders of summation and rounding,
    # well below the scale of a scored allele change.
    np.testing.assert_allclose(observed, expected, rtol=1e-9, atol=1e-10)


def _data(s, share, *, missing=None):
    """One read per observation with error (1−|s|)/2 and observed sign."""
    seen = np.ones(s.shape, bool)
    if missing is not None:
        seen[missing] = False
    gl = np.log(.5*np.stack((1.+s, np.ones_like(s), 1.-s), axis=-1))
    bp = np.arange(s.shape[1])
    q = np.broadcast_to([.25, .5, .25], gl.shape)
    sharing = SimpleNamespace(upper_bp=np.array([len(bp)]), weights=np.full((len(s), 1), share),
                              reach_bp=np.full(len(s), len(bp)))
    return path_data.prepare_data(gl, q, seen, bp, depth=seen*1, sharing=sharing,
                                  outlier=0., heterozygote_skew=s)


def _block(sites, p, keep=1., failure=0.):
    # If the shared sign reverses, every conditional probability reverses.
    release = chromosome._Selected((p > .5).astype(np.int8), logit(p), logit(np.full(p.shape, keep)),
                                   np.zeros(p.shape, np.int64), np.full(len(sites), failure))
    return local.LocalResult(sites[0], sites[-1]+1, sites, None, release)


@pytest.mark.parametrize("case", ["confirmed", "changed", "opposite", "rejected", "singleton"])
def test_alias_claim_follows_the_scored_direction_and_its_own_carriers(case):
    # Flanking rows are distinct and the middle blocks share a local
    # placeholder. Refit with the actual dosage likelihoods on both
    # sides of the revision decision. For a lone heterozygote the
    # partner has two independent homozygous observations.
    dosage = np.zeros((4, 4), int)
    dosage[:2] = [2, 0 if case == "confirmed" else 2, 0, 2]
    visible = np.ones_like(dosage, bool)
    if case == "singleton":
        dosage[0] = [1, 1, 0, 1]
        visible[1, 1:3] = False
    penalty = np.array([12., 12., 5., 5.])
    gl = np.where(dosage[:, :, None] == np.arange(3), 0., -penalty[:, None, None])
    bg = np.broadcast_to([.25, .5, .25], gl.shape)
    data = path_data.prepare_data(gl, bg, visible, np.arange(4), depth=visible*5, outlier=0.)
    blocks = [_block(np.array([i]), np.array([[.998], [.002]]) if i in (0, 3) else np.array([[.002]]))
              for i in range(4)]
    grid = path_search.prepare(data, blocks, np.zeros(4), 0., map)
    panel = path_search.fit(grid, np.array([[0, 1], [0, 0], [0, 0], [0, 1]]))

    def propose(narrow):
        mask = visible.copy()
        mask[:, [0, 3]] = False
        rows = np.array([0, 0, 1, 1])
        if narrow:
            if case != "rejected":
                mask[:2] = False
            if case in ("opposite", "rejected"):
                rows = 1-rows
        q = np.zeros((4, 3, 3))
        q[np.arange(4), rows, rows] = 1.
        if case == "singleton":
            q[0, 0, 0], q[0, 0, 1] = 0., 1.
        free, split, disputed = path_refit._refresh(q, data.log_ratio, bg, mask,
                                                   np.zeros(2, int), np.arange(2), np.zeros(4))
        return path_refit.Refreshed(**vars(free), split=split, disputed=disputed)

    ordinary = propose(True)
    wide = None if case == "rejected" else propose(False)
    result, event, _ = path_revision.compare(data, blocks, grid, panel, ordinary, wide, ((1, 3),))
    issued, probability, _, _, _ = chromosome._projection(blocks, grid, panel.paths, result)
    if case == "rejected":
        assert event["winners"] == ["source"]
        assert ordinary.calls[1, 1] == 1
        assert result.disputed[1, 1] and issued[1, 1] < 0
        assert ordinary.alt_probability[1, 1] > .99
        _close(probability[1, 1], .5)
    elif case == "singleton":
        assert wide.witness[0, 1] and not wide.replicated[0, 1]
        assert result.disputed[0, 1] and issued[0, 1] < 0
    else:
        assert wide.replicated[0, 1:3].all()
        if case == "opposite":
            assert ordinary.calls[0, 1] == 0
            assert event["winners"] == ["tract"]
        expected = int(case != "confirmed")
        np.testing.assert_array_equal(issued[0, 1:3], [expected, 0])
        assert not result.disputed[0, 1:3].any()
        assert bool(result.split[0, 1]) == bool(expected)


@pytest.mark.parametrize("split_bins", [False, True])
@pytest.mark.parametrize("intact", [True, False])
def test_revision_prices_a_change_in_order_with_unchanged_dosage(split_bins, intact):
    # The second sample is the allele complement of the first. Uniform
    # frequencies are thus a fixed point. No ancestry switch on the plateau.
    # For one tag at either end the two possibilities have weights
    # 4/5 (one common molecule) and (1/5)² (two private molecules).
    rho = 20/21
    data = _data(np.array([[.8, .9], [-.8, -.9]]), .8)
    bit = int(intact)
    source = np.array([[0., 1.-bit], [1., bit]])
    sites = [np.array([0]), np.array([1])] if split_bins else [np.arange(2)]
    blocks = [_block(at, source[:, at]) for at in sites]
    grid = path_search.prepare(data, blocks, np.zeros(2), 0., map)
    panel = path_search.fit(grid, np.tile([0, 1], (len(sites), 1)))
    saved = grid.transfer.copy()

    proposed = np.array([[-1, bit], [-1, 1-bit]], np.int8)
    apply = proposed >= 0
    proposal = path_refit.Refreshed(proposed, np.where(apply, proposed, .5), 2.*apply, apply, apply,
                                    np.zeros(2, int), np.zeros(2), np.zeros_like(apply), np.zeros_like(apply))
    scratch = np.empty((2, len(sites), 3, 3, 2))
    edits = path_revision._edits(blocks, grid, panel, proposal, apply)
    view = path_revision._compose(data, blocks, grid, panel, edits, scratch)
    revised = path_search.fit(view, panel.paths)

    # At fixed 01 the two consecutive read factors give mean 1 ± .8*.9*rho.
    # At 00 and 11 the mean is 1 ± .8*.9. Each class has prior mass 1/2.
    d = (2*bit-1)*.8*.9
    before, after = 1.+.5*d*(1.+rho), 1.-.5*d*(1.+rho)
    _close(np.exp(panel.log_likelihood), before)
    _close(np.exp(revised.log_likelihood), after)
    if not split_bins:
        _close(np.exp(scratch[:, 0, 0, 1]).sum(axis=-1), 1.-d*rho)
    result, event, fitted = path_revision.compare(data, blocks, grid, panel, proposal, None, None)
    _close(event["gains"]["block"], 2.*np.log(after/before))
    # The winning score and person terms must describe the same fit.
    best = panel if intact else revised
    _close(fitted.score, best.score)
    _close(fitted.log_likelihood, best.log_likelihood)
    assert event["winners"] == (["source"] if intact else ["block"])
    np.testing.assert_array_equal(result.calls, np.full_like(proposed, -1) if intact else proposed)
    np.testing.assert_array_equal(grid.transfer, saved)  # No mutation of the borrowed array.


def test_discontiguous_edits_recompose_the_same_transfer_as_a_complete_fit():
    # Two edited bins, a shared unedited middle row, a marker omitted
    # from discovery, one missing observation and an unused local name.
    sites = np.array([0, 1, 3, 4, 5, 6])
    positions = np.array([0., 0., .001, .002, .002, .004, .004])
    s = np.array([[.6, .7, 0., .8, -.5, -.2, .4], [-.8, .4, 0., .6, -.4, .7, .6]])
    data = _data(s, .72, missing=([0, 1, 1], [2, 2, 4]))
    p = np.array([[.13, .95, .84, .06, .11, .89],
                  [.72, .80, .19, .75, .14, .72],
                  [.93, .10, .06, .88, .94, .09]])

    def build(graded):
        blocks = [_block(sites, graded, keep=.86, failure=.32)]
        return blocks, path_search.prepare(data, blocks, positions, .04, map)

    blocks, grid = build(p)
    paths = np.array([[2, 0], [2, 2], [0, 2]])
    panel = path_search.fit(grid, paths)
    scratch = np.empty((2, 3, 3, 3, 2))
    calls = np.full((2, 6), -1, np.int8)
    calls[0, 1], calls[1, 4] = 1, 0
    update = SimpleNamespace(calls=calls, split=np.zeros_like(calls, bool))
    edits = path_revision._edits(blocks, grid, panel, update, calls >= 0)
    view = path_revision._compose(data, blocks, grid, panel, edits, scratch)
    revised = path_search.fit(view, panel.paths)

    direct = p.copy()
    direct[2, [1, 4]] = 1. - direct[2, [1, 4]]
    _, expected = build(direct)
    exact = path_search.fit(expected, paths)
    lookup = np.column_stack((paths, [3, 3, 3]))
    transfer = expected.transfer.reshape(2, 3, 4, 4, 2)
    _close(scratch, transfer[:, np.arange(3)[:, None, None], lookup[:, :, None], lookup[:, None, :]])
    _close(revised.score, exact.score)
    _close(revised.log_likelihood, exact.log_likelihood)
    _close(revised.frequency, exact.frequency)


def test_equal_edits_share_a_fit_without_losing_distinct_witnesses(monkeypatch):
    data = _data(np.array([[.8, .9], [-.8, -.9]]), .8)
    blocks = [_block(np.arange(2), np.array([[0., 1.], [1., 0.]]))]
    blocks[0].selected.calls[0, 0] = -1
    grid = path_search.prepare(data, blocks, np.zeros(2), 0., map)
    panel = path_search.fit(grid, np.array([[0, 1]]))

    def propose(first, confidence):
        calls = np.array([[first, 0], [-1, 1]], np.int8)
        seen = calls >= 0
        p = np.where(seen, np.where(calls, confidence, 1.-confidence), .5)
        return path_refit.Refreshed(calls, p, 2.*seen, seen, seen, np.zeros(2, int), np.zeros(2),
                                    np.zeros_like(seen), np.zeros_like(seen))

    # The ordinary fill agrees with the conditional bit and changes
    # no likelihood. Both witnesses reverse the same second column.
    # The tract has less certain support and omits the first column.
    fits = []
    compose = path_revision._compose

    def count(*args):
        fits.append(1)
        return compose(*args)

    monkeypatch.setattr(path_revision, "_compose", count)
    ordinary = propose(0, .99)
    tract = propose(-1, .95)
    # The longer omission has no witness in the first column. Its
    # abstention must not overrule a supported fill from the ordinary
    # omission. The other row has no witness in either fit.
    tract.disputed[:, 0] = True
    ordinary.disputed[1, 0] = True
    result, event, fitted = path_revision.compare(data, blocks, grid, panel, ordinary, tract, ((0, 1),))
    _close(fitted.score-panel.score, event["gains"]["tract"])
    assert len(fits) == 1
    assert event["winners"] == ["block", "tract"]
    _close(event["gains"]["block fills"], 0.)
    _close(event["gains"]["tract"], event["gains"]["block"])
    np.testing.assert_array_equal(result.calls, ordinary.calls)
    _close(result.alt_probability[:, 1], tract.alt_probability[:, 1])
    assert result.witness[0, 0]
    np.testing.assert_array_equal(result.disputed[:, 0], [False, True])


@pytest.mark.parametrize("middle", [.96, -.96])
def test_replacements_compete_with_their_own_fills(middle):
    # The first and last bins favor ALT. The middle bin can either
    # reverse the gain of the first or corroborate it. A withheld
    # final site is never counted as an opposing observation.
    data = _data(np.array([[-.8, middle, -.6]]), .7)
    blocks = [_block(np.array([i]), np.array([[.08]])) for i in range(3)]
    blocks[-1].selected.calls[0, 0] = -1
    grid = path_search.prepare(data, blocks, np.zeros(3), 0., map)
    panel = path_search.fit(grid, np.zeros((3, 1), np.int64))
    calls = np.ones((1, 3), np.int8)
    witnessed = np.ones_like(calls, bool)
    proposal = path_refit.Refreshed(calls, np.full_like(calls, .98, float), 2.*witnessed,
                                   witnessed, witnessed, np.zeros(3, int), np.zeros(3), ~witnessed, ~witnessed)
    result, event, fitted = path_revision.compare(data, blocks, grid, panel, proposal, None, None)
    expected = [[1, -1, 1]] if middle > 0. else [[1, 1, 1]]
    np.testing.assert_array_equal(result.calls, expected)
    _close(fitted.score-panel.score, max(event["gains"].values()))
    np.testing.assert_array_equal(result.witness, result.calls >= 0)
    assert event["winners"] == (["block conditional"] if middle > 0. else ["block"])
    # With one founder each site uses the same physical allele twice.
    # Marginalizing that bit gives 1 +/- .84*s relative to the cohort.
    gains = np.log((1.-.84*np.array([-.8, middle, -.6]))/(1.+.84*np.array([-.8, middle, -.6])))
    _close(event["gains"]["block"], gains.sum())
    _close(event["gains"]["block fills"], gains[-1])
    if middle > 0.:
        _close(event["gains"]["block conditional"], gains[0]+gains[-1])


def test_guarding_all_flanks_withholds_shared_local_labels_only():
    data = _data(np.array([[.8, .8, .8], [-.8, -.8, -.8]]), .8)
    blocks = [_block(np.array([i]), np.array([[.02], [.98]]) if i != 1 else np.array([[.02]]))
              for i in range(3)]
    grid = path_search.prepare(data, blocks, np.zeros(3), 0., map)
    panel = path_search.fit(grid, np.array([[0, 1], [0, 0], [0, 1]]))
    # The reach covers every bin. A local call can describe one named
    # row, but it gives no evidence about splitting the middle label.
    result, _, _ = path_refit.challenge(data, blocks, grid, panel)
    calls, p, held, _, _ = chromosome._projection(blocks, grid, panel.paths, result)
    np.testing.assert_array_equal(calls, [[0, -1, 0], [1, -1, 1]])
    np.testing.assert_array_equal((held & 4) != 0, calls < 0)
    _close(p[:, 1], .5)


def _witnessed(calls):
    calls = np.array([calls], np.int8)
    visible = calls >= 0
    length = calls.shape[1]
    return path_refit.Refreshed(calls, np.where(visible, .98, .5), 2.*visible, visible, visible,
                                np.zeros(length, int), np.zeros(length), np.zeros_like(visible), np.zeros_like(visible))


@pytest.mark.parametrize("first", [-.8, .8])
def test_independent_fills_survive_a_rejected_fill(first):
    data = _data(np.array([[first, .96, -.5]]), .7)
    blocks = [_block(np.array([i]), np.array([[p]])) for i, p in enumerate((.08, .08, .92))]
    for block in blocks:
        block.selected.calls[:] = -1
    grid = path_search.prepare(data, blocks, np.zeros(3), 0., map)
    panel = path_search.fit(grid, np.zeros((3, 1), np.int64))
    result, event, best = path_revision.compare(data, blocks, grid, panel, _witnessed([1, 1, 1]), None, ())
    assert event["gains"]["block"] < -.5
    # Only the first two fills reverse a conditional direction. The
    # third costs nothing even if neither reversal survives.
    gain = np.log((1.-.84*first)/(1.+.84*first))
    _close(best.score-panel.score, max(0., gain))
    np.testing.assert_array_equal(result.calls, [[1 if first < 0 else -1, -1, 1]])


def test_ordinary_and_tract_replacements_compete_together():
    data = _data(np.array([[-.5, -.9, -.6]]), .7)
    blocks = [_block(np.array([i]), np.array([[.08]])) for i in range(3)]
    grid = path_search.prepare(data, blocks, np.zeros(3), 0., map)
    panel = path_search.fit(grid, np.zeros((3, 1), np.int64))
    narrow = _witnessed([1, -1, -1])
    wide = _witnessed([-1, 1, 1])
    result, event, best = path_revision.compare(data, blocks, grid, panel, narrow, wide, ((1, 3),))
    _close(best.score-panel.score, np.log((1.+.84*np.array([.5, .9, .6]))/(1.-.84*np.array([.5, .9, .6]))).sum())
    # The intact tract has only the two interior replacements. The
    # conditional comparison adds the supported exterior replacement.
    assert event["winners"] == ["tract conditional"]
    assert event["gains"]["tract conditional"] > event["gains"]["tract"] > 0.
    np.testing.assert_array_equal(result.calls, [[1, 1, 1]])


@pytest.mark.parametrize("workers", [1, 7])
def test_bin_responses_match_whole_recomputation_with_physical_aliases(workers):
    # Seven slots split a three-sample response, including the short tail.
    def ordered(fn, items):
        return map(fn, items)

    ordered.workers = workers
    s = np.array([[.5, -.8, .7, -.5], [-.8, .4, -.5, .35], [.2, -.3, .65, .4]])
    data = _data(s, .8, missing=([0, 2], [2, 1]))
    sites = np.arange(4)
    p = np.array([[.07, .72, .26, .91], [.93, .32, .2, .18]])
    blocks = [_block(sites[i:i+1], p[:, i:i+1], keep=.92, failure=.05) for i in sites]
    grid = path_search.prepare(data, blocks, np.array([0., .001, .001, .003]), .02, ordered)
    paths = np.array([[0, 1], [0, 0], [1, 0], [1, 0]])
    panel = path_search.fit(grid, paths)
    calls = np.array([[1, 0, -1, 1], [-1, 1, -1, -1]], np.int8)
    split = np.zeros_like(calls, bool)
    split[:, 1] = True
    update = SimpleNamespace(calls=calls, split=split)
    scratch = np.empty((3, 4, 3, 3, 2))
    messages = grid.messages(panel, flanks=True)
    selected = np.array([0, 1, 3])
    baseline = path_revision._responses(grid, panel, messages, selected)
    edits = path_revision._edits(blocks, grid, panel, update, calls >= 0)
    trial = path_revision._compose(data, blocks, grid, panel, edits, scratch)
    gains = path_revision._responses(trial, panel, messages, selected)-baseline
    for b, gain in zip(selected, gains, strict=True):
        use = (calls >= 0) & (sites == b)
        edits = path_revision._edits(blocks, grid, panel, update, use)
        view = path_revision._compose(data, blocks, grid, panel, edits, scratch)
        # A new sweep with exactly this one bin replaced keeps the same
        # frequency and both read orders, including at the map plateau.
        direct = view.messages(panel).log_likelihood-messages.log_likelihood
        _close(gain, direct)

@pytest.mark.parametrize("workers", [1, 7])
def test_signed_conditional_estimates_match_fully_forced_physical_names(workers):
    # One label has two aliases, then splits at the second marker.
    # Check the other, unsplit interventions on both sides of this
    # change. The incoming role crosses a bin edge inside a shared read.
    def ordered(fn, items):
        return map(fn, items)

    ordered.workers = workers
    signals = np.array([[.5, -.6, .85, -.55, -.7, .4, .6, -.8, .7, -.6],
                        [-.7, .56, .8, .53, -.4, .7, .3, .75, -.6, .3],
                        [.3, -.8, .41, -.7, .5, -.5, .8, -.35, .4, .8]])
    data = _data(signals, .82, missing=([0, 1], [3, 7]))
    p = np.array([[.07, .9, .26, .91, .15, .8, .6, .34, .9, .2],
                  [.93, .2, .12, .64, .74, .2, .17, .7, .12, .65]])
    positions = np.repeat([0., .002], 5)
    paths = np.array([[0, 1, 0], [1, 0, 1]])
    labels = np.zeros((3, 10), np.int8)
    labels[2, 1] = 1
    edits = labels, labels != 0

    def build(row=None, t=None, bit=None):
        block = _block(np.arange(10), p.copy(), keep=.81, failure=.1)
        if row is not None:
            block.selected.bit_log_odds[row, t] = logit(bit)
            block.selected.orientation_log_odds[row, t] = np.inf
            block.selected.orientation_groups[row, t] = 1
        blocks = [block]
        grid = path_search.prepare(data, blocks, positions, .025, ordered, (np.array([0, 5, 10]),))
        base = path_search.fit(grid, paths)
        return blocks, path_revision._compose(data, blocks, grid, base, edits)

    blocks, view = build()
    best = path_search.fit(view, paths)
    estimated = path_revision._profile(data, blocks, view, best, edits)
    for t in (0, 2, 4, 5, 8, 9):
        rows = paths[t//5]
        for row in (0, 1):
            score = [build(row, t, bit)[1].messages(best).log_likelihood for bit in (0., 1.)]
            expected = np.exp(-np.logaddexp(0., (score[0]-score[1]).sum()))
            _close(estimated[rows == row, t], expected)


def test_successive_inherited_revisions_reuse_changing_bins_and_restore_the_source():
    # Two private words alias in the first bin. The inheritance junction
    # is inside a signed bin, not at a discovery boundary. Keep two
    # unchanged, one reverted and one newly edited bin across calls.
    data = _data(np.array([[.6, -.7, .4, .8, -.5, -.2, .4, .2],
                           [-.8, .4, -.3, -.6, .6, .5, .2, -.6]]), .72)
    p = np.array([[.13, .95, .84, .06, .11, .89, .52, .01],
                  [.72, .80, .19, .75, .14, .72, .91, .09]])
    blocks = [_block(np.arange(8), p, keep=.86, failure=.32)]
    grid = path_search.prepare(data, blocks, np.repeat(np.arange(4)*.002, 2), .04, map)
    panel = path_search.fit(grid, np.tile([0, 1], (4, 1)))
    words = np.repeat(panel.paths, 2, axis=0)
    words[1, 1] = 0
    scratch = np.empty((2, 4, 3, 3, 2))
    previous = None
    for flipped in ((), (0, 3), (0, 6), (3,), ()):
        bits = np.zeros((2, 8), bool)
        bits[0, list(flipped)] = True
        edits = (3*bits.astype(np.int8), bits)
        actual = path_revision._compose(data, blocks, grid, panel, edits, scratch, previous, spelling=words)
        fresh = path_revision._compose(data, blocks, grid, panel, edits, np.empty_like(scratch), spelling=words)
        _close(actual.transfer, fresh.transfer)
        _close(path_search.fit(actual, panel.paths).log_likelihood, path_search.fit(fresh, panel.paths).log_likelihood)
        previous = edits[0]
