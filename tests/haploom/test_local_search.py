"""Independent checks on finite alternatives and the bounded dictionary search."""

import math
from itertools import combinations, product

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from haploom.dosages import cohort
from haploom.local import LocalBlock, _frontier, _pilot_selection, discover
from haploom.local_blocks import prepare_block
from haploom.local_release import release
from haploom.local_search import (
    LocalCandidate,
    PanelSearch,
    _CohortPrior,
    _Search,
    _intervals,
    _loss_odds,
    _score,
    _tie,
    _split_panels,
    component_odds,
    prior_odds,
    search_panel,
    sequence_prior,
)


@pytest.mark.parametrize("deleted", [False, True])
def test_suppression_in_a_common_row_does_not_hide_rarer_rows(deleted):
    from haploom.local import _release

    rng = np.random.default_rng([330517, 4, 5, 3])
    words = rng.integers(2, size=(7, 120), dtype=np.int8)
    ids = rng.permutation(np.repeat(np.arange(7), [62, 51, 3, 3, 3, 3, 3])).reshape(64, 2)
    pairs = words[ids]
    counts = rng.poisson(2.5, pairs.shape)
    if deleted:
        counts[ids == 0, 30:90] = 0
    # No identities, hidden sequence or depth mask enter the search.
    alt = rng.binomial(counts, .02 + .96*pairs).sum(1)
    depth = counts.sum(1)
    prob = np.array([.02, .5, .98])
    gl = alt[..., None]*np.log(prob) + (depth-alt)[..., None]*np.log1p(-prob)
    gl -= gl.max(axis=2, keepdims=True)
    seen = depth > 0
    bg = cohort(gl, seen, leave_one_out=True)[1]
    block = LocalBlock(gl, bg, seen, np.full(119, .0025/119), depth=depth)
    chosen = _release(block, np.zeros(120, bool), .002, None)
    winner = chosen.search.candidates[0]
    assert winner.distinguishable and len(winner.panel) == 7
    if deleted:
        # The first rejected proposal used to truncate growth at four.
        assert any(c.unsupported and len(c.panel) == 3 for c in chosen.search.candidates)


@pytest.mark.parametrize("lost", [True, False])
def test_loss_with_two_fixed_partners_preserves_the_five_rare_sequences(lost):
    from haploom.local import _release

    # The common word is inherited with either of two partners. Its
    # erased tract can mimic an extra word for each different partner.
    rng = np.random.default_rng([842933, 0, 2, 1])
    h = rng.integers(2, size=(8, 120), dtype=np.int8)
    tail = rng.permutation(np.repeat(np.arange(1, 8), [17, 16, 3, 3, 3, 3, 3])).reshape(-1, 2)
    ids = np.vstack([np.column_stack((np.zeros(40, int), np.repeat([1, 2], 20))), tail])
    counts = rng.poisson(2.5, size=(64, 2, 120))
    if lost:
        counts[ids == 0, 30:90] = 0
    alt = rng.binomial(counts, .01+.98*h[ids]).sum(1)
    depth = counts.sum(1)
    rate = np.array([.01, .5, .99])
    gl = alt[..., None]*np.log(rate) + (depth-alt)[..., None]*np.log1p(-rate)
    gl -= gl.max(axis=2, keepdims=True)
    bg = cohort(gl, depth > 0, leave_one_out=True)[1]
    block = LocalBlock(gl, bg, depth > 0, np.zeros(119), depth=depth)
    out = _release(block, np.zeros(120, bool), .002, None)
    assert len(out.calls) == 8
    # Match on known sequence only, with no forced matches on the
    # lost interval. Each rare word has just three transmitted copies.
    visible = np.ones_like(h, bool)
    if lost:
        visible[0, 30:90] = False
    correct = ((out.calls[:, None] == h) & visible).sum(axis=2)
    order = correct.argmax(axis=0)
    assert len(set(order)) == 8
    assert np.all(correct[order, np.arange(8)] >= .9 * visible.sum(axis=1))
    if lost:
        assert out.search.candidates[0].profiled_rows == 9
        assert (out.calls[order[0], 30:90] < 0).all()


@pytest.mark.parametrize("bridge", [False, True])
def test_phase_challenge_includes_the_fitted_loss_on_both_sides(bridge):
    from haploom.local import _release

    # A separate founder pair is observed on disjoint flanks. One
    # additional intact observation can fix the relative phase. Test
    # this in the presence of two observed forms for a damaged word.
    h = np.random.default_rng([193975, 0]).integers(2, size=(5, 120), dtype=np.int8)
    h[4, 40:80] = h[3, 40:80]
    ids = np.array([[0, 1]]*20 + [[0, 2]]*20 + [[1, 1], [2, 2]]*12 + [[3, 3], [4, 4]]*16)
    counts = np.full((*ids.shape, 120), 3, dtype=np.int32)
    counts[ids == 0, 40:80] = 0
    counts[-32:-16, :, 80:] = 0
    counts[-16:, :, :40] = 0
    if bridge:
        counts[-1, :, :40] = 3
    depth, alt = counts.sum(1), (h[ids]*counts).sum(1)
    p = np.array([.01, .5, .99])
    gl = alt[..., None]*np.log(p) + (depth-alt)[..., None]*np.log1p(-p)
    gl -= gl.max(axis=2, keepdims=True)
    bg = np.broadcast_to([.25, .5, .25], gl.shape)
    b = LocalBlock(gl, bg, depth > 0, np.zeros(119), depth=depth)
    start = h[[0, 0, 1, 2, 3, 4]].copy()
    start[:2, 40:80] = h[1:3, 40:80]
    result = _release(b, np.zeros(120, bool), .002, None, starts=(start,))
    phases = set()
    for c in result.search.candidates[:result.tied]:
        assert c.profiled_rows == 6 and len(c.panel) == 5
        # The input supplies a single phase. Check the identities of
        # the tied founders, since the damaged word has its own tie.
        a, = c.panel[(c.panel[:, :40] == h[3, :40]).all(axis=1)]
        phases.add(a[80:].tobytes())
    assert phases == set(map(bytes, h[3:4 if bridge else 5, 80:]))


@pytest.mark.parametrize("common, copies, reads, witnesses, resolves", [
    (False, 5, 0, 0, False), (True, 3, 0, 0, False), (False, 3, 1, 1, False),
    (False, 3, 8, 1, True), (True, 3, 8, 1, False), (True, 3, 8, 2, False),
    (True, 3, 1, 1, False), (True, 5, 2, 1, True),
])
def test_word_prevalence_or_weak_libraries_cannot_certify_phase(common, copies, reads, witnesses, resolves):
    from haploom.emissions import cell_log_likelihood
    from haploom.local import _release

    # A common partner can explain even two apparently confirming libraries.
    width = 10
    z = np.zeros(2*width, np.int8)
    known = (np.arange(len(z)) % width % 4 == 1).astype(np.int8)
    raw = []
    for start in (0, width):
        for bit, count in enumerate((copies, 3)):
            a = np.full((len(z), 2), -1)
            a[start:start+width] = (0, 10) if bit else (10, 0)
            raw.extend([a]*count)
    if common:
        raw.extend([np.stack((10*(1-known), 10*known), axis=1)]*18)
    if reads:
        bridge = np.full((len(z), 2), -1)
        bridge[[0, width]] = reads, 0
        if common and reads in (1, 2):
            # A confident carrier with a weak or a resolving right end.
            # Libraries fitting the third row cannot veto the latter.
            bridge[:width, 1] = 5*known[:width]
            bridge[:width, 0] = 10 - bridge[:width, 1]
        raw.extend([bridge]*witnesses)
    ad = np.asarray(raw, np.int32)
    seen = ad[:, :, 0] >= 0
    depth = np.where(seen, ad.sum(axis=2), -1)
    gl = cell_log_likelihood(ad)
    background = cohort(gl, seen, leave_one_out=True)[1]
    b = LocalBlock(gl, background, seen, np.full(len(z)-1, .00001), depth=depth)
    panel = np.array([z, 1-z, known][:2+common])
    fit = _release(b, None, .001, None, starts=(panel,))
    # Fully observed third-founder markers are unaffected. The other
    # two rows may be joined only under the informative comparison.
    assert len(fit.calls) == len(panel)
    if common:
        assert (fit.calls == known).all(axis=1).any()
    assert int(np.count_nonzero((fit.calls >= 0).all(axis=1))) == int(common) + 2*resolves


@pytest.mark.parametrize("interleaved", [False, True])
def test_opposite_bridges_cannot_choose_a_phase_in_either_discovery_pass(interleaved):
    from haploom.emissions import cell_log_likelihood

    # Two well-supported sets of four. Of the two bridging libraries
    # one favours the crossed phase and one favours the straight phase.
    # Their evidence cancels exactly before a phase has been selected.
    ad = np.full((18, 8, 2), -1, np.int32)
    for a in range(2):
        for bit in range(2):
            for j, d in enumerate((8, 9, 10, 11)):
                ad[8*a+4*bit+j, 4*a:4*a+4] = (0, d) if bit else (d, 0)
    ad[-2:, :4] = (10, 0)
    ad[-2:, 4] = [(2, 0), (0, 2)]
    if interleaved:
        ad = ad[:, np.arange(8).reshape(2, 4).T.ravel()].copy()
    seen = ad[:, :, 0] >= 0
    gl = cell_log_likelihood(ad)
    bg = cohort(gl, seen, leave_one_out=True)[1]
    result = discover(gl, bg, seen, np.zeros(7), np.ones(8, bool), np.ones(8),
                      outlier=.001, depth=np.where(seen, ad.sum(axis=2), -1),
                      bp=1+100*np.arange(8), swapped=np.zeros(8, bool))
    block, = result.blocks
    for fit in (block.initial, block.selected):
        assert fit.tied >= 2
        assert (fit.calls < 0).all()


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("depth, crossing", [(8, 2), (1, 12)])
@pytest.mark.parametrize("extra", [0, 1, 5])
def test_opposite_contacts_on_different_markers_challenge_the_whole_group(
        interleaved, depth, crossing, extra):
    from haploom.emissions import cell_log_likelihood
    from haploom.local import _release

    # A and B are each well supported. The two observations for A–B1
    # oppose the two for A–B2. Their sum still matters after one B
    # marker appears to agree with A. More reads in one library do
    # not constitute additional independent observations.
    ad = np.full((20+int(extra > 0), 8, 2), -1, np.int32)
    for side in range(2):
        for bit in range(2):
            for r in range(4):
                v = depth+r
                ad[8*side+4*bit+r, 4*side:4*side+4] = (0, v) if bit else (v, 0)
    ad[16:20, :4] = (10, 0)
    ad[16:18, 4] = (crossing, 0)
    ad[18:20, 5] = (0, crossing)
    if extra:
        ad[20, [0, 4]] = (extra, 0)
    idx = np.arange(8)
    if interleaved:
        idx = idx.reshape(2, 4).T.ravel()
    ad = ad[:, idx].copy()
    seen = ad[:, :, 0] >= 0
    gl = cell_log_likelihood(ad)
    block = LocalBlock(gl, cohort(gl, seen, leave_one_out=True)[1], seen, np.zeros(7),
                       depth=np.where(seen, ad.sum(axis=2), -1))
    h = np.repeat(np.arange(2, dtype=np.int8)[:, None], 8, axis=1)
    fit = _release(block, None, .001, .01, starts=(h,), initial=True)
    assert len(fit.calls) == 2
    # One extra read on each end gives under 1.4 nats. Five on
    # each end give over five nats, well beyond the release margin.
    linked = (fit.calls[:, idx < 4] >= 0).any(axis=1) & (fit.calls[:, idx >= 4] >= 0).any(axis=1)
    assert np.count_nonzero(linked) == (2 if extra == 5 else 0)


@pytest.mark.parametrize("interleaved, recode", tuple(product([False, True], repeat=2)))
@pytest.mark.parametrize("k, extra, skew, crossed", [
    (2, 0, False, None), (2, 1, False, None), (2, 5, False, False),
    (3, 0, False, None), (3, 1, False, None), (3, 5, False, False),
    (4, 0, False, None), (4, 1, False, True),
    (3, 0, True, True), (4, 0, True, None),
])
def test_heterozygote_needs_an_independent_partner(interleaved, recode, k, extra, skew, crossed):
    from haploom.emissions import cell_log_likelihood
    from haploom.local import _release

    # Each side is well identified independently. Neither disputed
    # connection in the two-row dictionary has priority before a fit.
    rows = []
    for side, bit, r in product(range(2), range(2), range(4)):
        a = np.full((8, 2), -1)
        a[4*side:4*side+4] = (0, 8+r) if bit else (8+r, 0)
        rows.append(a)
    h = np.array([[0]*8, [1]*8, [0, 1]*4, [0, 1]*2 + [1, 0]*2][:k], np.int8)
    if k == 4 and extra:
        h[3, 1] ^= 1
    for partner in h[2:]:
        rows.extend([np.stack([10*(1-partner), 10*partner], axis=1)] * (18 if k == 3 else 10))

    a = np.full((8, 2), -1)
    mate = h[2] if k > 2 else h[0]
    a[:4, 0], a[:4, 1] = 10-5*mate[:4], 5*mate[:4]
    if k == 2:
        # The balanced right-hand marker supports neither phase.
        a[4] = (2, 2)
    elif k == 3:
        # The identified partner carries REF. A heterozygote here
        # therefore opposes three weak, concordant observations.
        agree = a.copy()
        agree[4] = (2, 0)
        rows.extend([agree]*3)
        a[6] = (1, 3 if skew else 1)
    else:
        # Two partners agree on the left unless one marker distinguishes
        # them. The right markers cannot identify their own mate.
        a[[4, 6]] = (2, 3 if skew else 2)
    rows.append(a)
    if k < 4 and extra:
        support = np.full((8, 2), -1)
        support[[0, 4]] = (extra, 0)
        rows.append(support)
    idx = np.arange(8).reshape(2, 4).T.ravel() if interleaved else np.arange(8)
    rev = np.zeros(8, bool)
    rev[[0, 2, 5, 7]] = recode
    ad = np.stack(rows).astype(np.int32)[:, idx].copy()
    ad[:, rev] = ad[:, rev, ::-1]
    gl = cell_log_likelihood(ad)
    seen = ad[:, :, 0] >= 0
    block = LocalBlock(gl, cohort(gl, seen, leave_one_out=True)[1], seen, np.zeros(7),
                       depth=np.where(seen, ad.sum(axis=2), -1))
    start = h[:, idx] ^ rev
    fit = _release(block, rev, .001, .01, starts=(start,), initial=True)
    leader = fit.search.candidates[0].panel ^ rev
    assert len(leader) == k
    for bit in range(2):
        i, = np.flatnonzero((leader[:, idx < 4] == bit).all(1))
        if crossed is None:
            assert not ((fit.calls[i, idx < 4] >= 0).any() and (fit.calls[i, idx >= 4] >= 0).any())
        else:
            assert (fit.calls[i] >= 0).all()
            assert (leader[i, idx >= 4] == (bit ^ crossed)).all()


@pytest.mark.parametrize("width, bridges, reads", [(8, 4, 1), (16, 8, 2)])
@pytest.mark.parametrize("interleaved", [False, True])
def test_both_candidates_together_cannot_orient_a_phase(width, bridges, reads, interleaved):
    from haploom.emissions import cell_log_likelihood

    # A balanced observation at the sole B contact is unchanged
    # under a simultaneous reversal of all the B sites. No library
    # carries an independent partner that can orient that observation.
    length = 2*width
    ad = np.full((16+bridges, length, 2), -1, np.int32)
    for side, bit, r in product(range(2), range(2), range(4)):
        a = side*width
        ad[8*side+4*bit+r, a:a+width] = (0, 8+r) if bit else (8+r, 0)
    ad[16::2, :4] = (2, 0)
    ad[17::2, :4] = (0, 2)
    ad[16:, width] = (reads, reads)
    if interleaved:
        ad = ad[:, np.arange(length).reshape(2, width).T.ravel()].copy()
    seen = ad[:, :, 0] >= 0
    gl = cell_log_likelihood(ad)
    bg = cohort(gl, seen, leave_one_out=True)[1]
    result = discover(gl, bg, seen, np.zeros(length-1), np.ones(length, bool), np.ones(length),
                      outlier=.001, depth=np.where(seen, ad.sum(axis=2), -1),
                      bp=1+100*np.arange(length), swapped=np.zeros(length, bool))
    block, = result.blocks
    for fit in (block.initial, block.selected):
        assert len(fit.calls) == 2 and fit.tied >= 2
        assert (fit.calls < 0).all()


@pytest.mark.parametrize("interleaved, recode", tuple(product([False, True], repeat=2)))
@pytest.mark.parametrize("start", [0, 1, 2, 3])
@pytest.mark.parametrize("left, right, bridges, extra, crossed", [
    (10, 10, 1, 0, None), (40, 2, 1, 1, None), (40, 2, 1, 2, False),
    (40, 2, 8, 4, True), (40, 2, 8, 5, None), (40, 2, 8, 6, False),
])
def test_the_same_partner_must_explain_all_contacts(
        interleaved, recode, start, left, right, bridges, extra, crossed, monkeypatch):
    from haploom.emissions import cell_log_likelihood
    from haploom.local import _release

    # Two partners coincide on A and differ throughout B. On the
    # observed B sites either partner can supply the missing allele.
    # An ALT-heavy marker cannot choose the partner, then reuse that
    # choice as evidence at three balanced contacts.
    h = np.array([[0]*16, [1]*16, [0, 1]*8, [0, 1]*4 + [1, 0]*4], np.int8)
    ad = np.full((16+bridges+left+right, 16, 2), -1, np.int32)
    for side, bit, r in product(range(2), range(2), range(4)):
        a = 8*side
        ad[a+4*bit+r, a:a+8] = (0, 8+r) if bit else (8+r, 0)
    for j, a, n in ((2, 16, left), (3, 16+left, right)):
        ad[a:a+n] = np.stack((10*(1-h[j]), 10*h[j]), axis=1)
    ad[-bridges:, :8, 0] = 10-5*h[2, :8]
    ad[-bridges:, :8, 1] = 5*h[2, :8]
    ad[-bridges:, [8, 10, 12]] = (5, 5)
    ad[-bridges:, 14] = (0, 3)
    if extra:
        if bridges == 1:
            ad[-1, 9] = (extra, 0)
        else:
            ad[-extra:, 9] = (1, 0)
    idx = np.arange(16)
    if interleaved:
        idx = idx.reshape(2, 8).T.ravel()
    reverse = np.zeros(16, bool)
    reverse[::3] = recode
    ad = ad[:, idx].copy()
    ad[:, reverse] = ad[:, reverse, ::-1]
    other = h.copy()
    other[:2, 8:] ^= 1
    gl = cell_log_likelihood(ad)
    seen = ad[:, :, 0] >= 0
    b = LocalBlock(gl, cohort(gl, seen, leave_one_out=True)[1], seen, np.zeros(15),
                   depth=np.where(seen, ad.sum(axis=2), -1))
    starts = (h[:, idx] ^ reverse, other[:, idx] ^ reverse)
    if start < 2:
        starts = (starts[start],)
    if start == 3:
        # The two complete fits remain eligible even if neither
        # partition is nominated by the approximate screen.
        monkeypatch.setattr("haploom.local_search._phase_challenges", lambda *args: ())
    fit = _release(b, reverse, .001, .01, starts=starts, initial=True)
    panel = fit.search.candidates[0].panel ^ reverse
    assert len(panel) == 4
    for bit in range(2):
        i, = np.flatnonzero((panel[:, idx < 8] == bit).all(axis=1))
        # The rarer partner costs about 2.8 nats for one library.
        # For eight changing together, refitting gives about −3.35,
        # +0.48 or +4.31 nats with four, five or six REF contacts.
        linked = (fit.calls[i, idx < 8] >= 0).any() and (fit.calls[i, idx >= 8] >= 0).any()
        assert bool(linked) == (crossed is not None)
        if linked:
            assert (panel[i, idx >= 8] == (bit ^ crossed)).all()


@pytest.mark.parametrize("major, minor, cross", [(20, 2, True), (6, 3, None)])
@pytest.mark.parametrize("start", range(3))
@pytest.mark.parametrize("interleaved", [False, True])
def test_phase_refits_both_founder_counts_from_either_start(major, minor, cross, start, interleaved):
    from haploom.emissions import cell_log_likelihood
    from haploom.local import _release

    # Major on one flank, minor on the other. The single bridging
    # library has one right-hand read supporting the straight join.
    n = major + minor
    ad = np.full((2*n+1, 16, 2), -1, np.int32)
    ad[:major, :8] = 10, 0
    ad[major:n, :8] = 0, 10
    ad[n:n+minor, 8:] = 10, 0
    ad[n+minor:-1, 8:] = 0, 10
    ad[-1, :8] = 10, 0
    ad[-1, 8] = 1, 0
    idx = np.arange(16)
    flip = np.zeros(16, bool)
    if interleaved:
        idx = idx.reshape(2, 8).T.ravel()
        flip[::3] = True
    ad = ad[:, idx].copy()
    ad[:, flip] = ad[:, flip, ::-1]
    gl = cell_log_likelihood(ad)
    seen = ad[:, :, 0] >= 0
    x = LocalBlock(gl, cohort(gl, seen, leave_one_out=True)[1], seen, np.zeros(15),
                   depth=np.where(seen, ad.sum(2), -1))
    straight = np.repeat(np.arange(2, dtype=np.int8)[:, None], 16, axis=1) ^ flip
    choices = straight, straight ^ (idx >= 8)
    fit = _release(x, flip, .001, .01, starts=choices if start == 2 else (choices[start],), initial=True)
    # At 20 to 2 the complete fit supports the crossed phase by
    # 30.69 nats. At 6 to 3 the 1.35-nat margin cannot orient it.
    assert len(fit.calls) == 2
    for row in fit.calls:
        linked = (row[idx < 8] >= 0).any() and (row[idx >= 8] >= 0).any()
        assert bool(linked) == (cross is not None)
        if linked:
            assert any(np.array_equal(row, expected) for expected in choices[int(cross)])


def test_leave_two_out_sums_keeps_ties_and_extreme_survivors():
    from scipy.special import logsumexp
    from haploom.local_search import _phase_tables, _except_two

    # Remove either or both dominant names. Direct subtraction from
    # one would turn the tiny surviving likelihood into zero.
    table = np.array([[0., -1., -900., -1100.], [0., 0., 0., -np.inf],
                      [-np.inf, -np.inf, -np.inf, -np.inf]])[:, :, None]
    outside, _ = _phase_tables(np.zeros((len(table), 1, 7)), table, np.ones(len(table)))
    for n, weights in enumerate(table[:, :, 0]):
        for i, j in combinations(range(4), 2):
            actual = _except_two(outside, n, 0, weights[i], weights[j])
            # This is far below a decision margin on the log scale.
            np.testing.assert_allclose(actual, logsumexp(np.delete(weights, [i, j])), rtol=1.e-9, atol=1.e-9)


def test_one_direction_contacts_connect_before_unobserved_edges():
    from haploom.local_search import _contact_tree

    # Both observed groups have only one carrier direction.
    contacts = np.array([[10., 0.], [0., 10.], [10., 0.], [0., 10.]])
    for direction in (1., -1.):
        tree = _contact_tree(-np.expm1(-contacts), np.full(2, direction), np.arange(len(contacts)))
        assert {tuple(sorted(e)) for e in tree[:2]} == {(0, 2), (1, 3)}


@pytest.mark.parametrize("frequency", [[1/3]*3, [.55, .2, .25]])
@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("uninvolved", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_phase_screen_matches_explicit_pair_likelihoods(frequency, repeated, uninvolved, overlap):
    from scipy.special import logsumexp
    from haploom.local_search import _phase_support, _phase_weights, _phase_tables

    h = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 0, 1]], np.int8)
    b = _block(np.array([[0, 0, 0, 0], [1, 0, 1, 0], [1, 2, 1, 2], [1, 1, 1, 1]]))
    gl = np.require(b.copying[0][:, :, :7], requirements="C")
    share = .5*(frequency[0]+frequency[1])
    groups = np.array([0, 1, 2, 0, 2]) if repeated else np.arange(3)
    forms = h[groups].copy()
    if repeated:
        forms[-1] ^= 1
    if uninvolved:
        # An extra library excludes both focal names on a shared
        # marker. Its external copy counts must still enter the update.
        h = np.column_stack((h, np.array([0, 0, 1], np.int8)))
        forms = np.column_stack((forms, (groups == 2).astype(np.int8)))
        gl = np.pad(gl, ((0, 1), (0, 1), (0, 0)))
        gl[-1, -1] = [-100., -100., 0., -100., -np.log(2.), 0., -np.log(4.)]
    k = len(groups)
    split = np.array([.4, 1., .3, .6, .7]) if repeated else np.ones(3)
    start = np.array([share, share, frequency[2]])[groups] * split
    frequency = np.asarray(frequency)[groups] * split
    prior = np.r_[.96*start, .04]
    weights, _, correction = _phase_weights(gl, forms, groups, .04, frequency)
    children = np.array([[0, 2], [1, 3], [4, 5]])
    precision = np.array([.54, .9, 1., 0., .62])[:len(gl)] if overlap else np.ones(len(gl))
    outside, contact = _phase_tables(gl, weights, precision)
    contrast = np.maximum(abs(gl[..., 0]-gl[..., 1]), abs(gl[..., 2]-gl[..., 1]))
    # Weighted support changes total contact, never the per-read likelihood.
    np.testing.assert_allclose(contact, -np.expm1(-contrast.T)*precision, rtol=1e-8, atol=1e-8)
    tree, cuts = _phase_support(0, 1, np.arange(4), children, h, gl, forms, groups, weights,
                                outside, correction, frequency, precision)

    def direct(panel):
        # Order both draws explicitly, including either unknown slot.
        rows = np.vstack((panel, np.full(panel.shape[1], 2)))
        key = np.array([[0, 1, 3], [1, 2, 4], [3, 4, 6]])
        summands = []
        for i, j in product(range(k+1), repeat=2):
            cells = gl[:, np.arange(panel.shape[1]), key[rows[i], rows[j]]].sum(1)
            summands.append(cells + math.log(prior[i]*prior[j]))
        joint = np.asarray(summands).reshape(k+1, k+1, len(gl))
        norm = logsumexp(joint, axis=(0, 1))
        # Forms belonging to a disputed name share its update.
        # All other forms have separate expected copy counts.
        count = 2.*(np.exp(joint - norm).sum(axis=1)[:k] @ precision) + .5
        slot = np.array([0, 1, 2, 0, 3]) if repeated else np.arange(3)
        c = np.bincount(slot, weights=count)
        f = np.bincount(slot, weights=start)
        return norm @ precision + c @ np.log(c/c.sum()/f)

    initial = direct(forms)
    parts = [[0], [1], [2], [3], [0, 2], [1, 3], [0], [0, 1], [0, 1, 2]]
    for margin, sites in zip(np.r_[tree, cuts], parts, strict=True):
        other = forms.copy()
        other[np.ix_(groups < 2, sites)] ^= 1
        # Accuracy far inside the call threshold, including near ties.
        np.testing.assert_allclose(margin, initial-direct(other), rtol=1e-8, atol=1e-8)


def test_joint_work_allowance_covers_whole_tied_layers_only():
    # Complementary pairs give identical evidence on a fully
    # heterozygous block. Present the entire tied set in either order.
    block = _block(np.ones((12, 4), np.int8))
    panels = []
    for tail in product(range(2), repeat=3):
        a = np.asarray((0, *tail), np.int8)
        panels.append(np.stack([a, 1-a]))
    for order in (panels, panels[::-1]):
        search = _Search(block, .01, 2, None)
        for h in order:
            search._profile(h, "seed")
        ranked, unresolved = search._challenge()
        assert len(ranked) == 8
        assert search.omitted.get("unexamined phase leaders") == 8
        assert np.isposinf(unresolved)


@pytest.mark.parametrize("k, weak", [(2, [23, 47, 81]), (8, [51]), (20, [51])])
@pytest.mark.parametrize("alt_library", [1, 6])
def test_phase_evidence_and_unpriced_joins_protect_the_anchor(k, weak, alt_library):
    from haploom.local import _release
    from haploom.emissions import cell_log_likelihood

    # A single REF from 0+0 plus an ALT from 1+1 favours one
    # orientation. The same ALT from another 0+0 opposes it.
    # Observations on 0+1 do not distinguish the two orientations.
    h = np.random.default_rng(820463).integers(2, size=(k, 100), dtype=np.int8)
    h[:2] = np.arange(2)[:, None]
    h[:, weak] = (np.arange(k) % 2)[:, None]
    ids = np.array([[i, i] for i in range(k) for _ in range(6)]+[[0, 1]]*3)
    dose = h[ids].sum(axis=1)
    ad = np.stack((5*(2-dose), 5*dose), axis=2).astype(np.int32)
    ad[:, weak] = -1
    ad[0, weak] = (1, 0)
    ad[alt_library, weak] = (0, 1)
    ad[-3:, weak] = (1, 0)
    seen = ad[:, :, 0] >= 0
    gl = cell_log_likelihood(ad)
    b = LocalBlock(gl, cohort(gl, seen, leave_one_out=True)[1], seen, np.zeros(99),
                   depth=np.where(seen, ad.sum(axis=2), -1))
    fit = _release(b, None, .001, .01, starts=(h,), initial=True)
    rest = np.ones(100, bool)
    rest[weak] = False
    assert sorted(map(bytes, fit.calls[:, rest])) == sorted(map(bytes, h[:, rest]))
    omitted = dict(fit.search.omitted).get("untested phase exchanges", 0)
    if k == 2 and alt_library == 6:
        # Explicit ordered-pair marginalization gives 7.74 nats for
        # each exchange. With no further rival both margins are known.
        assert not omitted
        assert np.isfinite(fit.margin) and np.isfinite(fit.count_margin)
        ref, = np.flatnonzero((fit.calls[:, rest] == 0).all(1))
        assert (fit.calls[ref, weak] == 0).all()
        assert (fit.calls[1-ref, weak] == -1).all()
    else:
        # The two 0+0 witnesses nearly cancel. With more founders,
        # unresolved alternative pairs can also exhaust the allowance.
        assert omitted > 0
        assert np.isinf(fit.margin) and np.isinf(fit.count_margin)
        if alt_library == 1:
            assert (fit.calls[:, weak] < 0).all()


def test_only_a_real_cycle_can_supply_its_representative():
    from haploom.local_search import _erasures

    # The rare last node claims the first but cannot explain any
    # other node. Choosing it as a cycle pivot would preserve a duplicate.
    edges = np.zeros((4, 4), bool)
    edges[:3, :3] = ~np.eye(3, dtype=bool)
    edges[3, 0] = True
    assert _erasures(edges, np.array([.33, .33, .33, .01])) == (1, 2, 3)


@pytest.mark.parametrize("left_depth, bridge, resolves", [(1, 0, False), (10, 0, False), (10, 8, True)])
def test_low_individual_contrast_does_not_hide_a_phase_gap(left_depth, bridge, resolves):
    from haploom.emissions import cell_log_likelihood
    from haploom.local import _release

    # All libraries separately support two blocks. Unequal frequencies
    # provide some information, insufficient here without a real bridge.
    ad = np.full((32+bool(bridge), 4, 2), -1, np.int32)
    for side in range(2):
        rows = ad[16*side:16*side+16, 2*side:2*side+2]
        rows[:10] = left_depth, 0
        rows[10:] = 0, left_depth
    if bridge:
        ad[-1] = bridge, 0
    seen = ad[:, :, 0] >= 0
    gl = cell_log_likelihood(ad)
    b = LocalBlock(gl, cohort(gl, seen, leave_one_out=True)[1], seen, np.zeros(3),
                   depth=np.where(seen, ad.sum(axis=2), -1))
    start = np.repeat(np.array([[0], [1]], np.int8), 4, axis=1)
    fit = _release(b, None, .001, None, starts=(start,))
    assert len(fit.calls) == 2
    assert np.all((fit.calls >= 0).all(axis=1) == resolves)


def test_two_weakly_connected_groups_must_compete_as_whole_phases():
    from haploom.emissions import cell_log_likelihood
    from haploom.local import _release

    # Within each half two weak links anchor each row. Exchanging one
    # quarter loses those links. Exchanging a half preserves every one.
    x = np.arange(32) % 8
    h = np.array([x < 0, x >= 0, x % 4 == 1, x % 4 == 3], dtype=np.int8)
    cells = []
    for a in range(0, 32, 8):
        for bit in range(2):
            ad = np.full((32, 2), -1)
            ad[a:a+8] = (0, 10) if bit else (10, 0)
            cells.extend([ad]*10)
    for word in h[2:]:
        cells.extend([np.stack((10*(1-word), 10*word), axis=1)]*20)
    for a in (0, 16):
        for bit in range(2):
            ad = np.full((32, 2), -1)
            ad[[a, a+8]] = (0, 1) if bit else (1, 0)
            cells.extend([ad]*2)
    ad = np.asarray(cells, np.int32)
    gl = cell_log_likelihood(ad)
    seen = ad[:, :, 0] >= 0
    b = LocalBlock(gl, cohort(gl, seen, leave_one_out=True)[1], seen, np.zeros(31),
                   depth=np.where(seen, ad.sum(axis=2), -1))
    fit = _release(b, None, .001, None, starts=(h,))
    assert len(fit.calls) == 4
    assert np.count_nonzero((fit.calls >= 0).all(axis=1)) == 2
    for word in h[2:]:
        assert np.any((fit.calls == word).all(axis=1))


@pytest.mark.parametrize("bridge", [False, True])
def test_loss_modes_cannot_orient_flanks_stitched_through_other_parents(bridge):
    from haploom.local import _release

    # Two apparent forms of row zero. Its two partners each supply
    # their own sequence where the first copy is absent. Only the two
    # additional spanning observations can link the outer flanks.
    h = np.random.default_rng(304917).integers(2, size=(4, 120), dtype=np.int8)
    h[1, 40:80] = h[2, 40:80] = 0
    h[2, 40:60] = 1
    family = [[0, 1]]*20 + [[0, 2]]*20 + [[3, 3]]*20
    ids = np.array(family*2 + [[1, 1], [2, 2]]*12)
    counts = np.full((*ids.shape, 120), 10, dtype=np.int32)
    counts[ids == 0, 40:80] = 0
    counts[2 if bridge else 0:60, :, 80:] = 0
    counts[60:120, :, :80] = 0
    depth = counts.sum(axis=1)
    alt = (counts*h[ids]).sum(axis=1)
    p = np.array([.01, .5, .99])
    gl = alt[..., None]*np.log(p) + (depth-alt)[..., None]*np.log1p(-p)
    gl -= gl.max(axis=2, keepdims=True)
    block = LocalBlock(gl, np.broadcast_to([.25, .5, .25], gl.shape), depth > 0, np.zeros(119), depth=depth)
    modes = h[[0, 0, 1, 2, 3]].copy()
    modes[:2, 40:80] = h[1:3, 40:80]
    fit = _release(block, None, .002, None, starts=(modes,))
    winner = fit.search.candidates[0]
    assert len(fit.calls) == 4 and winner.profiled_rows == 5
    parent = fit.search.candidates[winner.mode_source]
    np.testing.assert_allclose(winner.frequency, np.bincount(winner.labels, parent.frequency),
                               rtol=1.e-9, atol=1.e-10)  # same masses, independent summation
    assert any(np.array_equal(x, parent.panel) for x in _frontier(fit.search))
    assert fit.exposure.unexplained < .01
    for word in h[1:3]:
        assert (fit.calls == word).all(axis=1).any()
    # A common base is correct in either phase. Only differing
    # markers identify the matching of the two ends.
    differs = h[0] != h[3]
    for row in (0, 3):
        i, = np.flatnonzero(np.all(winner.panel[:, :40] == h[row, :40], axis=1))
        left = fit.calls[i, :40][differs[:40]]
        right = fit.calls[i, 80:][differs[80:]]
        if bridge:
            np.testing.assert_array_equal(left, h[row, :40][differs[:40]])
            np.testing.assert_array_equal(right, h[row, 80:][differs[80:]])
        else:
            assert (left < 0).all() or (right < 0).all()
            shared = ~differs[80:]
            np.testing.assert_array_equal(fit.calls[i, 80:][shared], h[row, 80:][shared])


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("conflicting", [False, True])
def test_balanced_or_opposing_contacts_leave_the_phase_uncertain(interleaved, conflicting):
    from haploom.emissions import cell_log_likelihood
    from haploom.local import _release

    # The inserted balanced library is compatible with either phase.
    # In the second design two weak libraries favour opposite phases.
    size = 16 if conflicting else 4
    split = size-2
    copies = 10 if conflicting else 6
    cells = []
    for section in (slice(0, split), slice(split, size)):
        for bit, n in enumerate((10, copies)):
            a = np.full((size, 2), -1, np.int32)
            a[section] = (0, 10) if bit else (10, 0)
            cells.extend([a]*n)
    if conflicting:
        for right in ((0, 1), (1, 0)):
            a = np.empty((size, 2), np.int32)
            a[:split] = (10, 0)
            a[split:] = right
            cells.append(a)
    else:
        cells.append(np.full((size, 2), 5, np.int32))
    idx = np.arange(size)
    if interleaved:
        idx[[1, split]] = idx[[split, 1]]
    ad = np.array(cells)[:, idx].copy()
    gl = cell_log_likelihood(ad)
    seen = ad[:, :, 0] >= 0
    block = LocalBlock(gl, cohort(gl, seen, leave_one_out=True)[1], seen, np.zeros(size-1),
                       depth=np.where(seen, ad.sum(axis=2), -1))
    h = np.broadcast_to(np.arange(2, dtype=np.int8)[:, None], (2, size)).copy()
    # A single compulsory proposal must itself be challenged before it
    # can set the initial copy mass.
    fit = _release(block, None, .001, .01, starts=(h,), initial=True)
    assert len(fit.calls) == 2
    assert not np.any((fit.calls[:, idx < split]>=0).any(axis=1) &
                      (fit.calls[:, idx >= split]>=0).any(axis=1))


def test_suppression_uses_terminal_components_under_relabelling():
    from haploom.local_search import _erasures
    from itertools import permutations

    clique = np.zeros((4, 4), bool)
    clique[:3, :3] = ~np.eye(3, dtype=bool)
    clique[3, 2] = True
    feeder = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [0, 0, 0, 1], [0, 0, 1, 0]], bool)
    for graph, masses in [(clique, [.3, .3, .39, .01]), (clique, [.1, .1, .1, .7]),
                          (feeder, [.4, .4, .1, .1])]:
        for permutation in permutations(range(4)):
            order = np.array(permutation)
            gone = _erasures(graph[order][:, order], np.array(masses)[order])
            assert set(order[list(gone)]) == {0, 1, 3}


def test_every_discarded_form_has_a_direct_surviving_explanation():
    from haploom.local_search import _erasures

    for k in (3, 5, 20, 30):
        # Mutual contradictions require just one actual representative.
        # In a directed chain, transitivity alone cannot suppress a row.
        f = np.full(k, 1./k)
        all_pairs = ~np.eye(k, dtype=bool)
        assert len(_erasures(all_pairs, f)) == k-1
        chain = np.eye(k, dtype=bool, k=1)
        assert len(_erasures(chain, f)) == k//2
        rng = np.random.default_rng([981127, k])
        for graph in (all_pairs, chain, rng.random((k, k)) < .2):
            np.fill_diagonal(graph, False)
            removed = np.array(_erasures(graph, f), int)
            keep = np.ones(k, bool)
            keep[removed] = False
            assert keep.any()
            assert np.all(graph[removed][:, keep].any(axis=1))


def test_three_equally_common_loss_patterns_do_not_remove_unrelated_rows():
    from haploom.local import _release

    # Each of three partners contributes the entire apparent dosage
    # on the middle tract. Two unrelated founders are also present.
    rng = np.random.default_rng([28579, 0, 3])
    h = rng.integers(2, size=(6, 120), dtype=np.int8)
    ids = np.array([[0, i] for i in (1, 2, 3) for _ in range(20)]
                   + [[i, i] for i in (1, 2, 3) for _ in range(12)]
                   + [[4, 4], [5, 5]]*4)
    counts = np.full((*ids.shape, 120), 4)
    counts[ids == 0, 30:90] = 0
    depth = counts.sum(axis=1)
    alt = (counts*h[ids]).sum(axis=1)
    p = np.array([.01, .5, .99])
    gl = alt[..., None]*np.log(p) + (depth-alt)[..., None]*np.log1p(-p)
    gl -= gl.max(axis=2, keepdims=True)
    b = LocalBlock(gl, np.broadcast_to([.25, .5, .25], gl.shape), depth > 0, np.zeros(119), depth=depth)
    result = _release(b, np.zeros(120, bool), .002, None)
    assert len(result.calls) == 6
    assert result.search.unresolved_bound < result.search.candidates[0].objective-1.e-5
    for word in h[1:]:
        assert np.any((word == result.calls).all(axis=1))
    flank = np.r_[:30, 90:120]
    assert np.any((h[0, flank] == result.calls[:, flank]).all(axis=1))


def test_empty_feedback_frontier_keeps_the_pooled_start():
    gl = np.zeros((4, 5, 3))
    gl[:, :, 1:] = -8.
    b = LocalBlock(gl, np.broadcast_to([.25, .5, .25], gl.shape), np.ones((4, 5), bool), np.zeros(4))
    for starts in ((), (np.array([[0]*5, [1]*5], dtype=np.int8),)):
        result = search_panel(b, max_founders=1, mass=.01, feedback=True, starts=starts)
        assert result.candidates[0].distinguishable
        np.testing.assert_array_equal(result.candidates[0].panel, np.zeros((1, 5), np.int8))


def test_growth_stop_prices_the_observed_part_of_rare_rows():
    from haploom.observation_law import starting_copy_mass

    rng = np.random.default_rng(np.random.SeedSequence([12516, 0, 600, 50, 4]))
    common = rng.integers(0, 2, 600, dtype=np.int8)
    words = np.vstack((common, 1-common, rng.integers(0, 2, (5, 600), dtype=np.int8)))
    ids = np.repeat(np.arange(7), [20, 20, 4, 4, 4, 4, 4])
    seen = np.ones((len(ids), 600), bool)
    seen[40:, 50:] = False
    gl = np.where(2*words[ids, :, None] == np.arange(3), 0., -20.)
    gl[~seen] = 0.
    block = LocalBlock(gl, np.broadcast_to([.25, .5, .25], gl.shape), seen, np.zeros(599))
    fit = search_panel(block, max_founders=2*len(ids), mass=starting_copy_mass(len(ids)))
    # Counting the 550 unobserved bases as known used to stop growth at
    # four and retain only five after repair. The seven are separated at 50.
    panel = fit.candidates[0].panel
    assert len(panel) == len(words)
    assert set(map(bytes, panel[:, :50])) == set(map(bytes, words[:, :50]))
    assert fit.by_count[7] > fit.by_count[5] + 100.


def _check(observed, expected):
    # Log mass reductions differ in order. This exceeds accumulated roundoff
    # while resolving margins far smaller than any of the fitted contrasts.
    np.testing.assert_allclose(observed, expected, rtol=1.e-9, atol=1.e-9)


def _mass(panel, context):
    """Sum probabilities over all orderings of the distinct rows."""
    k, length = panel.shape
    prob = np.exp(context.log_mass(panel)) if context is not None else np.full(k, 2. ** -length)
    return math.log(math.factorial(k) * math.prod(prob))


class _BiasedRows:
    def log_mass(self, panel):
        return np.sum(np.log(np.where(panel, .2, .8)), axis=-1)

    def flip_log_mass(self, panel):
        return self.log_mass(panel)[:, None] + (1. - 2. * panel) * math.log(.25)


def test_unordered_row_law_and_all_single_allele_changes():
    rows = np.array([[0, 0, 1, 1], [0, 0, 1, 0], [1, 1, 0, 1], [0, 1, 0, 1]], np.uint8)
    for k in (1, 2, 4):
        for context in (None, _BiasedRows()):
            panel = rows[:k]
            truth = _mass(panel, context)
            _check(sequence_prior(panel, context), truth)
            _check(sequence_prior(panel[::-1], context), truth)
            odds = prior_odds(panel, context)
            for i, j in np.ndindex(panel.shape):
                changed = panel.copy()
                changed[i, j] ^= 1
                expected = (_mass(changed, context) - truth) * (1. - 2. * panel[i, j])
                _check(odds[i, j], expected)


def test_extra_row_pays_for_every_site_regardless_of_distance_to_a_peer():
    # The only difference is one vs many flips relative to the first row.
    # A fair cohort charges both sequences equally before reading the data.
    rng = np.random.default_rng(819331)
    original = rng.integers(0, 2, (9, 627), dtype=np.int8)
    close = original[0].copy()
    close[0] ^= 1
    far = 1-original[0]
    prior = _CohortPrior(_block(np.tile(2*original[:3], (2, 1))))
    for new in (close, far):
        cost = sequence_prior(original, prior) - sequence_prior(np.vstack((original, new)), prior)
        _check(cost, original.shape[1]*math.log(2.) - math.log(10.))


def test_rare_word_is_charged_once_even_when_offspring_are_unrepresentative():
    length = 379
    block = _block(np.zeros((12, length), dtype=int))
    p = np.full(length, .01)
    bg = np.stack(((1.-p)**2, 2.*p*(1.-p), p*p), axis=1)
    prior = _CohortPrior(LocalBlock(block.log_gl, bg, block.observed, block.gaps))
    rows = np.zeros((3, length), np.int8)
    rows[1, :length//2] = 1
    rows[2] = 1
    # Sum both complete products independently on the log scale. These
    # include a sequence whose cohort probability underflows to zero.
    cohort = np.where(rows, np.log(p), np.log1p(-p)).sum(axis=1)
    fair = -length*math.log(2.)
    _check(prior.log_mass(rows), np.logaddexp(cohort, fair) - math.log(2.))
    assert np.all(prior.log_mass(rows) >= np.maximum(cohort, fair) - math.log(2.) - 1.e-8)
    # The sequence price does not depend on the other inferred words.
    for i in (0, 2):
        pair = rows[[i, 1]]
        _check(sequence_prior(pair, prior) - sequence_prior(pair[:1], prior),
               math.log(2.) + prior.log_mass(rows)[1])


def test_component_flip_uses_only_the_independent_outside_template():
    # A different partition at each marker. A dictionary ranking
    # preference alone cannot establish the orientation of a group.
    panel = np.array([[0, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 1], [0, 0, 0, 1]])
    groups = np.array([[2, 0, 0, 1], [2, 1, 1, 1], [1, 2, 1, 1], [1, 3, 1, 1]])
    members = groups.T[:, None] == np.arange(4)[None, :, None]
    # Nested, empty and singleton proposals share the same template law.
    members = np.concatenate((members, members[:, :2].any(axis=1, keepdims=True)), axis=1)
    for context in (None, _BiasedRows()):
        contrast = component_odds(panel, members, context)
        assert contrast.shape == (4, 5)
        for site, proposal in np.ndindex(contrast.shape):
            changed = panel.copy()
            changed[members[site, proposal], site] ^= 1
            expected = 0. if context is None else (
                context.log_mass(panel).sum() - context.log_mass(changed).sum())
            _check(contrast[site, proposal], expected)


def _blind(dose, recode):
    width = dose.shape[1]
    flips = recode & (np.arange(width) % 3 == 0)
    block = _block(np.where(flips, 2 - dose, dose)[::(-1 if recode else 1)])
    fit = discover(block.log_gl, block.background, block.observed, block.gaps,
                   np.ones(width, bool), np.ones(width), outlier=.001,
                   depth=np.full_like(dose, 14), bp=1 + np.arange(width), swapped=flips)
    return fit.blocks[0].selected, flips


def test_loss_survives_a_closer_irrelevant_donor_and_respects_a_counterwitness():
    a = np.zeros(16, np.int8)
    b = 1-a
    for length, extra in ((4, False), (4, True), (10, False), (10, True)):
        r = a.copy()
        tract = slice(3, 3+length)
        r[tract] = 1
        z = r.copy()
        z[-1] ^= 1
        ordinary = [2*a, 2*b, a+b] + ([2*z] if extra else [])
        erased = (a+b).copy()
        erased[tract] = 2*b[tract]
        np.testing.assert_array_equal(erased, r+b)
        for witness in (False, True):
            observed = np.vstack((np.repeat(ordinary, 14, axis=0),
                                  np.tile(erased, (10, 1)), np.tile(a+r, (4*witness, 1))))
            fit, flips = _blind(observed, recode=extra)
            chosen = fit.search.candidates[0]
            i = np.flatnonzero(np.all((chosen.panel ^ flips) == r, axis=1)).item()
            assert np.all(chosen.loss_ambiguous[i, tract] == (not witness))
            expected = (r ^ flips)[tract] if witness else np.full(length, -1)
            np.testing.assert_array_equal(fit.calls[i, tract], expected)


def test_many_irrelevant_rows_cannot_dilute_one_viable_loss_explanation():
    a = np.zeros(24, np.int8)
    b = 1-a
    r = a.copy()
    r[2:6] = 1
    near = np.tile(r, (11, 1))
    near[np.arange(11), np.arange(11)+8] ^= 1
    panel = np.vstack((a, b, near, r))
    # Force exactly the offered panel to isolate the warning from the
    # separate problem of discovering eleven one-marker differences.
    calls = np.vstack((np.repeat(2*panel[:-1], 12, axis=0), np.tile(r+b, (10, 1))))
    search = _Search(_block(calls), .5/len(calls), len(panel), None)
    search.evaluate(panel, "supplied")
    winner = release(search.block, search.finish("fixture"), search.mass).search.candidates[0]
    index = np.all(winner.panel == r, axis=1)
    assert index.sum() == 1
    assert winner.loss_ambiguous[index, 2:6].all()
    assert not winner.loss_ambiguous[~index].any()


def test_disconnected_pairs_need_joint_addition_without_phase_invention():
    a = np.zeros(16, np.int8)
    b = a.copy()
    b[:8] = 1
    c = np.ones_like(a)
    c[:8:2] = 0
    for anchors in (0, 6):
        dose = np.repeat([a+b, 2*c, 2*a], [30, 15, anchors], axis=0)
        for recode in (False, True):
            result, flips = _blind(dose, recode)
            winner = result.search.candidates[0]
            rows = winner.panel ^ flips
            # Without AA anchors any complementary split of the first
            # eight AB sites is equivalent. C alone cannot resolve it.
            assert len(rows) == 3
            known = np.all(rows == c, axis=1)
            assert known.sum() == 1
            np.testing.assert_array_equal(rows[~known].sum(axis=0), a+b)
            np.testing.assert_array_equal(result.calls[known][0], c ^ flips)
            if anchors:
                assert set(map(tuple, rows)) == set(map(tuple, (a, b, c)))
                np.testing.assert_array_equal(result.calls, winner.panel)
            else:
                assert (result.calls[~known, :8] == -1).all()


def _block(dosage):
    gl = np.where(np.arange(3) == dosage[..., None], .998, .001)
    bg = np.broadcast_to([.25, .5, .25], gl.shape)
    return LocalBlock(np.log(gl), bg, np.ones(dosage.shape, bool), np.zeros(dosage.shape[1]-1))


def test_inspection_preserves_proposal_moments_and_leaves_loss_to_release(monkeypatch):
    from haploom.local_copy import copying

    panel = np.array([[0, 0, 1], [1, 1, 0]], np.int8)
    block = _block(np.array([[0, 0, 2], [1, 1, 1], [2, 2, 0]]*13))
    search = _Search(block, .02, 2, None)
    proposal = search.evaluate(panel, "supplied")
    moments = search.inspect(proposal)
    full = copying(block, proposal.panel, proposal.frequency, .02, details=True)
    for field in ("copies", "carrier", "log_odds", "sample_log_likelihood"):
        _check(getattr(moments, field), getattr(full, field))
    for field in ("draws", "known", "unexplained", "loss", "unknown_probability"):
        assert getattr(moments, field) is None
    # Search can inspect a reduced neighbour for repairs. Only release
    # needs another detailed fit of the original two-row finalist.
    inspect = search.inspect

    def extra_inspection(candidate):
        assert len(candidate.panel) < len(panel)
        return inspect(candidate)

    monkeypatch.setattr(search, "inspect", extra_inspection)
    result = search.finish("supplied")
    released = release(block, result, .02)
    assert result.candidates[0].loss_ambiguous is None
    assert released.search.candidates[0].loss_ambiguous is not None


def test_first_step_stays_with_its_model_and_matches_direct_fit():
    from haploom.local_copy import fit_frequency

    panel = np.array([[0, 0], [1, 1]], np.int8)
    for count in (3, 8):
        block = _block(np.array([[0, 0]]*3 + [[2, 2]]*count + [[1, 1]]*5))
        search = _Search(block, .005, 2, None)
        search.evaluate(panel, "seed")
        first = search.finish("fixture")
        second = search_panel(block, max_founders=2, mass=.11, starts=(panel,))
        for result, mass in ((first, .005), (second, .11)):
            winner = result.candidates[0]
            ref = fit_frequency(block, panel, mass)
            _check(winner.frequency, ref.frequency)
            _check(winner.log_likelihood, ref.log_likelihood)
            assert winner.converged == ref.converged


def _intact(candidate):
    return (candidate.log_likelihood + candidate.count_prior
            + candidate.sequence_prior + candidate.frequency_prior)


def test_impossible_loss_in_shared_middle_rules_out_the_longer_span_only():
    rows = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1]], np.int8)
    contrasts = np.array([[3., -np.inf, -4.], [-2., -np.inf, 5.], [7., -np.inf, -np.inf]])
    # The technical explanation and the narrower physical event
    # retain 3/4 of prior mass for (0,2). A contiguous difference
    # gets all its mass because its two physical supports coincide.
    expected = [[-np.inf, 3., -1. + math.log(.75)], [-2., -np.inf, 5.], [-np.inf, -np.inf, -np.inf]]
    empty = np.empty((0, 3))
    margins = np.empty(0), np.zeros(3), np.zeros(3)
    _check(_loss_odds(rows, contrasts, empty, empty, np.empty((3, 0, 3)), margins)[0], expected)


def _interval_oracle(ratios, units):
    rows, width = ratios.shape
    occupied = np.zeros_like(ratios)
    for row in range(rows):
        events = [(i, j, float(np.prod(ratios[row, i:j])))
                  for i in range(width) for j in range(i+1, width+1)]
        weight = units * len(events) + sum(x[2] for x in events)
        for i, j, value in events:
            occupied[row, i:j] += value/weight
    return occupied


def test_interval_score_allows_independent_damage_in_distinct_sources():
    cases = [np.ones((2, 1)), np.array([[0., 4., .125, 7.], [6., 3., 0., 9.], [.1, .25, 18., .2]])]
    for ratios in cases:
        with np.errstate(divide="ignore"):
            log = np.log(ratios)
        for units in (len(log), len(log)+10):
            _check(np.exp(_intervals(log, units, np.zeros_like(log))), _interval_oracle(ratios, units))
    support = _intervals(np.tile([800., 900.], (2, 1)), 2, np.zeros((2, 2)))
    _check(np.exp(support), 1.)
    # One source's overwhelming loss evidence cannot release another
    # source's disputed allele. The unchanged prior odds are 1/2.
    for other in (0., 50.):
        score = _intervals(np.array([[3.], [other]]), 2, np.zeros((2, 1)))
        _check(np.exp(score[0, 0]), math.exp(3.) / (2. + math.exp(3.)))


def test_conditional_and_joint_risk_agree_with_enumerated_intervals():
    tech = np.array([[.3, .5, 2., 4.], [.1, 5., .2, .4]])
    depth = np.array([[80., .2, 1., .1], [1., 2., 3., .1]])
    risk = _interval_oracle(tech, 3)
    for i, values in enumerate(tech):
        terms = [(a, b, np.prod(values[a:b])*(1+np.prod(depth[i, a:b]))/2)
                 for a in range(4) for b in range(a+1, 5)]
        norm = 3*len(terms) + sum(x for a, b, x in terms)
        for t in range(4):
            joint = sum(x for a, b, x in terms if a <= t < b)/norm
            risk[i, t] = max(risk[i, t], joint)
    _check(np.exp(_intervals(np.log(tech), 3, np.log(depth))), risk)


def _enumerate(block, panel, absent, fitted=None):
    # On a plateau all samples draw one pair. Enumerate its two labels and
    # every unknown allele. Optimize the single free frequency directly.
    k, length = panel.shape
    lookup = np.exp(block.log_gl)
    # The two-site cross has a fixed 1/4, 1/2, 1/4 background. Each
    # ordered row therefore has probability 1/4 independently of the AD.
    code = math.log(math.factorial(k)) - k*length*math.log(2.)
    evidence = np.empty((len(lookup), k+1, k+1))
    alternative = np.zeros((k, length, *evidence.shape))
    for i, j in product(range(k+1), repeat=2):
        for t in range(length):
            a = (0, 1) if i == k else (panel[i, t],)
            b = (0, 1) if j == k else (panel[j, t],)
            ordinary = np.mean([lookup[:, t, x+y] for x, y in product(a, b)], axis=0)
            if t == 0:
                evidence[:, i, j] = ordinary
            else:
                evidence[:, i, j] *= ordinary
            left = np.mean([lookup[:, t, 2*x] for x in a], axis=0)
            right = np.mean([lookup[:, t, 2*y] for y in b], axis=0)
            for h in range(k):
                if h == i == j:
                    changed = np.where(block.observed[:, t], 0., ordinary)
                else:
                    changed = right if i == h else left if j == h else ordinary
                alternative[h, t, :, i, j] = changed/ordinary

    def objective(x):
        f = np.ones(1) if k == 1 else np.array([x, 1-x])
        pi = np.r_[f*(1-absent), absent]
        ll = np.log(evidence @ pi @ pi).sum()
        return ll + .5 * np.log(k*f).sum() - math.log(k*(k+1)) + code

    # The intact pair fit fixes frequencies before the conditional
    # comparison. Enumerate the altered cell under each ordered pair.
    opt = 1. if k == 1 else minimize_scalar(lambda x: -objective(x), bounds=(0., 1.),
                                            method="bounded", options={"xatol": 1e-11}).x
    f = np.ones(1) if k == 1 else np.array([opt, 1.-opt])
    if fitted is not None:
        # The optimization concerns the intact model. Its log score
        # is stationary at the optimum but the conditional contrast
        # need not be. Test that contrast at the returned frequencies.
        intact = _intact(fitted)
        np.testing.assert_allclose(intact, objective(opt), rtol=1.e-9, atol=1.e-9)
        f = fitted.frequency
    pi = np.r_[(1.-absent)*f, absent]
    post = evidence*pi[:, None]*pi[None, :]
    post /= post.sum(axis=(1, 2), keepdims=True)
    contrast = (alternative*post).sum(axis=(-2, -1))
    events = np.prod(contrast, axis=-1)
    # No depths are supplied in this GL-only control. Average the two
    # directional probability products for each unordered pair.
    odds = max((sum(np.prod(events[row, panel[i] != panel[j]]) for row in (i, j)) / 2
                for i, j in combinations(range(k), 2)), default=0.)
    margin = -math.log(odds) if odds > 0. else math.inf
    if fitted is not None:
        _check(fitted.separation, margin)
        assert fitted.distinguishable == (margin >= -math.sqrt(np.finfo(float).eps))
    # Independently integrate the two states of each bit, holding
    # every other bit and the intact frequencies fixed. A repeated row
    # is toggled on both homologues at once. The prior here is uniform.
    credits = np.zeros(k)
    for row, site in np.ndindex(panel.shape):
        changed = panel.copy()
        changed[row, site] ^= 1
        weighted = np.zeros(len(lookup))
        for i, j in product(range(k+1), repeat=2):
            def cell(words):
                a = (0, 1) if i == k else (words[i, site],)
                b = (0, 1) if j == k else (words[j, site],)
                return np.mean([lookup[:, site, x+y] for x, y in product(a, b)], axis=0)
            weighted += post[:, i, j] * cell(changed)/cell(panel)
        credits[row] += math.log1p(math.exp(-abs(np.log(weighted).sum())))
    masses = credits - length*math.log(2.)
    score = min(math.lgamma(n+1) + sum(masses[i] for i in indices)
                for n in range(k+1) for indices in combinations(range(k), n))
    adjustment = score-code
    if fitted is not None:
        _check(fitted.sequence_adjustment, adjustment)
    return objective(opt) + adjustment if margin >= -math.sqrt(np.finfo(float).eps) else -math.inf


def test_blind_optimum_against_every_panel_on_two_sites():
    dosage = np.repeat([[0, 0], [1, 1], [2, 2]], [8, 5, 3], axis=0)
    block = _block(dosage)
    rows = np.array(list(product(range(2), repeat=2)))
    scores = [_enumerate(block, rows[list(indices)], .03)
              for k in (1, 2) for indices in combinations(range(len(rows)), k)]
    search = search_panel(block, max_founders=2, mass=.03)
    # The independent 1-d solver uses a coarser frequency tolerance.
    np.testing.assert_allclose(search.candidates[0].objective, max(scores), rtol=1.e-8, atol=1.e-7)
    np.testing.assert_array_equal(search.candidates[0].panel, [[0, 0], [1, 1]])
    assert search.candidates[0].converged
    assert search.tied == 1


def test_full_fit_of_contrary_starts_despite_disjoint_evidence():
    # 240 X-only samples, 24 Y-only and three witnesses to both.
    # An independent sum of 16 ordered states at the two loci, maximizing
    # over each frequency simplex, puts the gap within 4e-9 nats at the
    # crossing. The uniform-frequency lower bounds differ by >99 nats.
    rows = np.array([[.84, .08, .08], [.05, .90, .05], [.08, .08, .84]])
    gl = np.ones((267, 2, 3))
    gl[:240, 0] = np.repeat(rows, [170, 60, 10], axis=0)
    gl[-3:, 0] = gl[-3:, 1] = rows
    first = np.array([[0, 0], [0, 1], [1, 1]])
    second = np.array([[0, 0], [1, 0], [1, 1]])
    bg = np.broadcast_to([.25, .5, .25], gl.shape)
    for delta, leader in ((-.002, second), (0., None), (.002, first)):
        p = .3792957558165322 + delta
        gl[240:-3, 1] = [1.-p, .5, p]
        block = LocalBlock(np.log(gl), bg, gl.max(axis=2) < 1, np.zeros(1))
        result = search_panel(block, max_founders=3, mass=.005, starts=(first, second))
        # The bank now also proposes a third three-row alternative.
        # Compare the crossing between the two supplied panels only,
        # then check the winner against every fitted alternative.
        offered = [c for c in result.candidates if c.origin == "supplied"]
        assert all(c.converged for c in (*offered, result.candidates[0]))
        assert {c.panel.tobytes() for c in offered} == {
            a.astype(np.int8).tobytes() for a in (first, second)}
        assert any(len(c.panel) < 3 for c in result.candidates)
        # Check the crossing among the original contenders, independently
        # of the newly reachable two-row model. The 4e-9 optimizer error
        # is below the search's absolute score resolution.
        # The independent crossing is for the intact frequency fit.
        intact = [_intact(c) for c in offered]
        gap = abs(intact[0]-intact[1])
        if leader is None:
            assert abs(gap) < 1.5e-8
        else:
            assert gap > 1.5e-8
            np.testing.assert_array_equal(offered[int(np.argmax(intact))].panel, leader)
        # Verify the smaller winner by summing every pair of states,
        # independently optimizing its frequency and comparing all counts.
        pair = np.array([[0, 0], [1, 1]])
        score = _enumerate(block, pair, .005)
        assert all(score > c.objective + 1.e-6 for c in result.candidates[1:])
        assert result.tied == 1
        np.testing.assert_array_equal(result.candidates[0].panel, pair)
        np.testing.assert_allclose(result.candidates[0].objective, score, rtol=1.e-8, atol=1.e-7)
        # Either candidate could also have arisen internally. Even if
        # another panel wins, both offered alternatives must survive.
        found = search_panel(block, max_founders=3, mass=.005, starts=(second, first))
        scores = {c.panel.tobytes(): c.objective for c in found.candidates}
        for c in offered:
            _check(scores[c.panel.tobytes()], c.objective)


def test_equal_phase_explanations_retained_and_duplicate_collapsed():
    block = _block(np.ones((18, 4), dtype=int))
    a = np.array([[0, 0, 0, 0], [1, 1, 1, 1]])
    b = np.array([[0, 1, 0, 1], [1, 0, 1, 0]])
    result = search_panel(block, max_founders=2, mass=.01, starts=(a, b, a[[1, 0, 1]]))
    # Additional complementary phases can be discovered independently.
    # Every one must be a distinct, equally good explanation. Neither
    # the repeated input nor an internally repeated seed deserves a vote.
    top = result.candidates[:result.tied]
    panels = {tuple(map(tuple, c.panel)) for c in top}
    assert {tuple(map(tuple, a)), tuple(map(tuple, b))} <= panels
    assert len(panels) == result.tied
    for c in top:
        np.testing.assert_array_equal(c.panel.sum(axis=0), np.ones(4, int))
        _check(c.objective, result.by_count[2])
    assert any("tied" in cause for cause, _ in result.omitted)


def test_missing_stretch_across_partners_and_a_real_extra_row():
    from haploom.local import _release, starting_copy_mass

    # Four rows, each paired with several other rows. In one version
    # row 0 is absent at the five middle markers in every carrier.
    h = np.random.default_rng(933716).integers(0, 2, (4, 15), dtype=np.int8)
    left = np.repeat(np.arange(4), 4)
    right = np.tile(np.arange(4), 4)
    right[:4] = [1, 2, 3, 1]
    normal = h[left]+h[right]
    lost = normal.copy()
    cut = slice(5, 10)
    lost[left == 0, cut] = 2*h[right[left == 0], cut]
    lost[right == 0, cut] = 2*h[left[right == 0], cut]

    def fit(dose):
        gl = np.log(np.where(dose[..., None] == np.arange(3), 1., .02))
        bg = np.broadcast_to([.25, .5, .25], gl.shape)
        x = LocalBlock(gl, bg, np.ones_like(dose, bool), np.zeros(14))
        return _release(x, None, .002, starting_copy_mass(len(gl)))

    result = fit(lost)
    # The intact evidence instead fits part of each different partner
    # as another row. The separating contrast excludes this split
    # without losing its fitted parameters or hiding the rejection.
    best = max(result.search.candidates, key=_intact)
    assert len(best.panel) > 4
    assert not best.distinguishable and best.separation < -.01
    assert np.isneginf(best.objective)
    assert result.search.candidates[0].distinguishable
    target = h.copy()
    target[0, cut] = -1
    assert sorted(map(tuple, result.calls)) == sorted(map(tuple, target))
    assert sorted(map(tuple, fit(normal).calls)) == sorted(map(tuple, h))
    # An additional word that differs on precisely the same stretch
    # must still be discoverable from consistent, intact transmissions.
    extra = h[0].copy()
    extra[cut] ^= 1
    normal[:2] = h[right[:2]]+extra
    assert sorted(map(tuple, fit(normal).calls)) == sorted(map(tuple, np.vstack((h, extra))))


def test_disputed_carrier_loss_and_a_heterozygous_witness():
    first = np.zeros(16, dtype=int)
    second = np.ones(16, dtype=int)
    rare = first.copy()
    rare[6:10] = 1
    panel = np.stack((first, second, rare))
    pairs = np.array([[0, 0], [1, 1], [0, 1], [2, 1]])
    sample = np.repeat(panel[pairs].sum(axis=1), [10, 10, 8, 8], axis=0)
    for witness in (False, True):
        evidence = np.vstack((sample, rare+first)) if witness else sample
        block = _block(evidence)
        fit = search_panel(block, max_founders=3, mass=.01, starts=(panel,))
        best = release(block, fit, .01).search.candidates[0]
        assert len(best.panel) == 3
        index = np.flatnonzero(np.all(best.panel == rare, axis=1)).item()
        assert bool(np.all(best.loss_ambiguous[index, 6:10])) is (not witness)

    # Withhold one contrasting observation column from every sample.
    # It cannot produce a local loss warning of its own.
    unavailable = _block(sample)
    unavailable.observed[:, 8] = False
    fit = search_panel(unavailable, max_founders=3, mass=.01, starts=(panel,))
    assert not release(unavailable, fit, .01).search.candidates[0].loss_ambiguous[:, 8].any()


def test_private_allele_proposed_on_both_possible_homologues():
    # Carriers have one private ALT on an otherwise familiar 0+1 pair.
    # The local dosage data admit both phases. Which row it is attached
    # to should not be decided by naming the first subtraction partner.
    a = np.zeros(12, dtype=int)
    b = np.ones(12, dtype=int)
    b[5] = 0
    carrier = a + b
    carrier[5] = 1
    block = _block(np.repeat([2*a, 2*b, a+b, carrier], [9, 9, 10, 8], axis=0))
    fit = search_panel(block, max_founders=3, mass=.01)
    leading = [set(map(tuple, x.panel)) for x in fit.candidates[:fit.tied]]
    for original in (a, b):
        private = original.copy()
        private[5] = 1
        assert {tuple(a), tuple(b), tuple(private)} in leading


def test_blind_panel_from_shared_copies_without_a_homozygous_anchor():
    # All observed individuals inherited two different rows. The data
    # reveal four distinct pairs, without revealing their row labels.
    # Exclude the two all-heterozygous columns from comparisons because
    # complementing those columns preserves every observed dosage.
    panel = np.array(list(product(range(2), repeat=4))[1:-1], np.int8).T
    pairs = np.array([[0, 2], [0, 3], [1, 2], [1, 3]])
    dosage = np.repeat(panel[pairs].sum(axis=1), [11, 12, 13, 14], axis=0)
    informative = np.any(dosage != 1, axis=0)
    block, axis = prepare_block(_block(dosage))
    result = search_panel(block, max_founders=6, mass=.01)
    recovered = axis.alleles(result.candidates[0].panel)
    assert len(recovered) == 4
    assert set(map(tuple, recovered[:, informative])) == set(map(tuple, panel[:, informative]))
    possible = (recovered[:, None] + recovered).reshape(-1, panel.shape[1])
    assert set(map(tuple, dosage)) <= set(map(tuple, possible))


def test_repeated_mosaic_can_earn_an_effective_row_but_one_switch_does_not():
    rows = np.array([[0] * 32, [1] * 32], dtype=np.int8)
    changed = np.r_[rows[0, :16], rows[1, 16:]]
    ordinary = np.repeat(2*rows, 12, axis=0)
    for count, expected in ((1, rows), (14, np.vstack((rows, changed)))):
        carriers = changed + rows[np.arange(count) % 2]
        block = _block(np.vstack((ordinary, carriers)))
        block.gaps[15] = .001
        result = search_panel(block, max_founders=3, mass=.01, starts=(rows,))
        winner = result.candidates[0].panel
        assert set(map(tuple, winner)) == set(map(tuple, expected))


def test_reciprocal_dosage_exchange_keeps_the_compatible_edits():
    # The closest two rows disagree at the first six sites. On a
    # conflicting site the partner already has the desired allele.
    for overlap, reverse in product((0, 1, 2), (False, True)):
        a = np.zeros(36, np.int8)
        b, c = a.copy(), a.copy()
        b[:6] = 1
        c[:overlap] = c[12:30] = 1
        target = c.copy()
        target[:6] = 1
        if reverse:
            a, b, c, target = (1 - x[::-1] for x in (a, b, c, target))
        obs = np.repeat([2*a, 2*c, 2*target, a+target, a+c, c+target], 10, axis=0)
        gl = np.log(np.where(obs[..., None] == np.arange(3), .998, .001))
        block = LocalBlock(gl, np.broadcast_to([.25, .5, .25], gl.shape),
                           np.ones_like(obs, bool), np.zeros(35))
        search = _Search(block, .01, 12, None)
        search.evaluate(np.array([a, b, c]), "seed")
        search.exchanges()
        winner = search.finish("exchange").candidates[0]
        assert set(map(tuple, winner.panel)) == set(map(tuple, [a, c, target]))


def test_complementary_mosaics_can_exchange_tracts_and_merge():
    zero = np.zeros(16, np.int8)
    one = 1 - zero
    mosaic = np.r_[zero[:8], one[8:]]
    initial = np.stack((zero, mosaic, 1-mosaic))
    block = _block(np.repeat([zero, one, 2*one], 8, axis=0))
    block.gaps[7] = .03
    # Force the reciprocal-tracks incumbent without assuming that any
    # particular search trajectory must get trapped there.
    search = _Search(block, .01, 4, None)
    old = search.evaluate(initial, "supplied")
    search.exchanges()
    best = search.finish("fixture").candidates[0]
    assert best.objective > old.objective
    np.testing.assert_array_equal(best.panel, [zero, one])
    full = search_panel(block, max_founders=4, mass=.01, starts=(initial,))
    _check(full.candidates[0].objective, best.objective)


@pytest.mark.parametrize("position", [0, 5, 15])
@pytest.mark.parametrize("imbalance", [0, 1])
def test_one_private_site_can_require_splitting_an_existing_row(position, imbalance):
    first = np.zeros(16, np.int8)
    second = 1 - first
    second[position] = 0
    carrier = second.copy()
    carrier[position] = 1
    dosage = np.repeat([2*first, 2*second, first+second, carrier], [11, 11+imbalance, 8, 7], axis=0)
    block = _block(dosage)
    search = _Search(block, .01, 4, None)
    old = search.evaluate(np.stack((first, second)), "supplied")
    search.exchanges()
    result = search.finish("fixture")
    assert result.candidates[0].objective > old.objective
    assert len(result.candidates[0].panel) == 3
    assert result.tied == (1 if imbalance else 2)
    alternatives = {tuple(np.where(np.arange(len(x)) == position, 1, x)) for x in (first, second)}
    roots = {tuple(first), tuple(second)}
    found = set()
    for c in result.candidates:
        rows = set(map(tuple, c.panel))
        if len(rows) == 3 and roots <= rows and rows - roots <= alternatives:
            assert np.any((c.panel[:, None] + c.panel == carrier).all(axis=2))
            found.update(rows - roots)
    assert found == alternatives


def test_joint_allele_repair_and_missing_cells_in_original_axes():
    panel = np.array([[0, 1, 1, 0, 0, 0], [1, 0, 0, 1, 1, 0]])
    pairs = np.array([[0, 0], [1, 1], [0, 1]])
    dosage = np.repeat(panel[pairs].sum(axis=1), [9, 7, 6], axis=0)
    block = _block(dosage)
    block.observed[1::4, 3] = False
    damaged = panel.copy()
    damaged[1, [1, 4]] ^= 1
    orientations = (np.zeros(6, bool), np.array([False, True, True, False, False, True]))
    for reflected, flip in enumerate(orientations):
        order = slice(None, None, -1 if reflected else 1)
        gl = np.where(flip[None, :, None], block.log_gl[..., ::-1], block.log_gl)
        data = LocalBlock(gl[order, order], block.background, block.observed[order, order], block.gaps)
        projected, presentation = prepare_block(data)
        initial = (damaged ^ flip)[:, order][:, presentation.site_index] ^ presentation.flipped
        fit = search_panel(projected, max_founders=4, mass=.01, starts=(initial,))
        actual = presentation.alleles(fit.candidates[0].panel)[:, order] ^ flip
        assert set(map(tuple, actual)) == set(map(tuple, panel))
        assert fit.evaluations == len(fit.candidates)
        assert fit.stop


def test_cohort_prior_is_invariant_under_recoding_and_matches_uniform_when_balanced():
    rng = np.random.default_rng(7)
    n, length = 12, 10
    p_true = np.linspace(0.05, 0.92, length)
    # Recipient-excluded background varying slightly across samples.
    p_samp = np.clip(p_true[None, :] + rng.uniform(-0.02, 0.02, (n, length)), 0.01, 0.99)
    bg = np.stack(((1.0 - p_samp) ** 2, 2.0 * p_samp * (1.0 - p_samp), p_samp**2), axis=-1)
    obs = np.ones((n, length), bool)
    gl = np.zeros((n, length, 3))
    block = LocalBlock(gl, bg, obs, np.zeros(length - 1))
    prior = _CohortPrior(block)

    panel = rng.integers(0, 2, size=(3, length), dtype=np.int8)
    base = sequence_prior(panel, prior)
    odds = prior_odds(panel, prior)
    for i, j in np.ndindex(panel.shape):
        changed = panel.copy()
        changed[i, j] ^= 1
        _check(odds[i, j], (sequence_prior(changed, prior) - base) * (1.0 - 2.0 * panel[i, j]))

    # 4-way invariance: REF/ALT flip, sample perm, founder perm, chromosome mirror.
    flip = rng.integers(0, 2, size=length, dtype=bool)
    sperm = rng.permutation(n)
    rperm = rng.permutation(len(panel))
    bg_t = np.where(flip[None, :, None], bg[..., ::-1], bg)[sperm, ::-1]
    prior_t = _CohortPrior(LocalBlock(gl[sperm, ::-1], bg_t, obs[sperm, ::-1], np.zeros(length - 1)))
    panel_t = (panel ^ flip)[rperm, ::-1]
    _check(sequence_prior(panel_t, prior_t), base)
    odds_t = prior_odds(panel_t, prior_t)
    expected_odds_t = np.where(flip[::-1][None, :], -odds[rperm, ::-1], odds[rperm, ::-1])
    _check(odds_t, expected_odds_t)

    # Symmetric [.25, .5, .25] background reduces identically to uniform context=None.
    sym = _CohortPrior(_block(np.zeros((4, length), dtype=int)))
    _check(sequence_prior(panel, sym), sequence_prior(panel, None))
    _check(prior_odds(panel, sym), prior_odds(panel, None))


def test_phase_changes_compete_on_evidence_even_for_the_least_common_pair():
    from haploom.local import _mixed, starting_copy_mass

    # Equal-distance words. The final pair is less frequent than every
    # common pair. Single bridge crosses distinguish the two phases.
    for k in (24, 30):
        truth = np.array([[(x & i).bit_count() % 2 for x in range(32)] for i in range(k)], np.int8)
        common = np.arange(k-2)
        parents = np.vstack((np.repeat(common.reshape(-1, 2), 6, axis=0),
                             np.column_stack((common, common)), [[k-2, k-1]]*3, [[k-2, 0], [k-1, 2]]))
        dose = truth[parents].sum(axis=1)
        alt = np.array([.01, .5, .99])
        log_gl = 4 * (dose[..., None]*np.log(alt) + (2-dose[..., None])*np.log1p(-alt))
        seen = np.ones_like(dose, bool)
        _, bg = cohort(log_gl, seen, leave_one_out=True)
        block = _mixed(LocalBlock(log_gl, bg, seen, np.zeros(31)), .001)
        start = truth.copy()
        start[-2:, 28:] = truth[[-1, -2], 28:]
        search = _Search(block, starting_copy_mass(len(dose)), 2*len(dose), None)
        recovered = search.refine(search.evaluate(start, "supplied"))
        np.testing.assert_array_equal(recovered.panel, np.unique(truth, axis=0))


def test_repeated_nominated_row_has_one_shared_bit():
    from haploom.local_search import _birth_cells, _soft_birth_em

    # Heterozygous data, uniform REF and ALT mates and a neutral seed.
    # The two different labels have likelihood .505. A repeated new
    # label is homozygous so has likelihood .01 and weight 1/(2N).
    table = np.zeros((1, 1, 12))
    table[..., 8] = 1
    table[..., 9:12] = [.01, 1., .01]
    table[..., :3] = np.log(table[..., 9:12])
    _, gain = _soft_birth_em(_birth_cells(table), np.array([[0, 1]], np.int8), np.array([0]),
                             np.array([.5, .5]), np.array([-4.]), np.array([.5]), np.zeros(1))
    _check(gain, 4. + math.log(.505 + .5*.01))


def test_repeated_columns_retain_each_sites_emission_and_soft_birth():
    from haploom.local_search import _birth_cells, _soft_birth_em

    rng = np.random.default_rng(442)
    n, k, width = 23, 5, 97
    # Repeated columns have different coverage, genotype and seed.
    patterns = rng.integers(2, size=(11, k), dtype=np.int8)
    indices = rng.integers(len(patterns), size=width)
    table = np.zeros((n, width, 16))
    table[:, :, 8] = rng.random((n, width)) < .65
    table[2, :, 8] = 0.  # Keep an empty sample in its original position.
    table[:, :, :3] = -rng.exponential(size=(n, width, 3))
    table[::4, ::3, 0] = -np.inf
    table[:, :, 9:12] = np.exp(table[:, :, :3])
    args = rng.dirichlet(np.ones(k)), -rng.uniform(30., 110., n), rng.random(width), rng.normal(size=width)
    # The same kernel with one entry per marker gives each original
    # addition in site order. Roundoff is well below a single read.
    cells = _birth_cells(table)
    row, site = np.nonzero(table[..., 8])
    np.testing.assert_array_equal(cells[0], np.bincount(row, minlength=n).cumsum())
    np.testing.assert_array_equal(cells[1], site)
    a, h, b = np.maximum(np.log(np.finfo(float).tiny), table[row, site, :3]).T
    reference = np.column_stack((table[row, site, 9:12], h-a, b-h, b-a))
    np.testing.assert_allclose(cells[2], reference, rtol=1.e-9, atol=1.e-10)
    direct = _soft_birth_em(cells, patterns[indices], np.arange(width), *args)
    grouped = _soft_birth_em(cells, patterns, indices, *args)
    np.testing.assert_array_equal(direct[0], grouped[0])
    np.testing.assert_allclose(direct[1], grouped[1], rtol=1e-9, atol=1e-8)


def test_binary_row_order_and_residuals_computed_only_in_growth(monkeypatch):
    from haploom import local_search as ls

    rng = np.random.default_rng(640)
    for width in (1, 19, 800):
        panel = rng.integers(2, size=(30, width), dtype=np.int16)
        panel[::2] = panel[1::2]
        # Non-contiguous input and duplicate rows retain binary lexical order.
        np.testing.assert_array_equal(ls._canonical(panel[::-1, ::-1], width),
                                      np.unique(panel[:, ::-1], axis=0))
    panel = np.array([[0,0,0],[0,1,1],[1,0,1],[1,1,0]], np.int8)
    dose = np.vstack((np.repeat(2*panel, 6, axis=0), [1,1,1]))
    search = _Search(_block(dose), .01, 6, None)
    leader = search.evaluate(panel, "supplied")
    search.births(leader)
    calls = []
    original = ls._proposals

    def record(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(ls, "_proposals", record)
    search.neighbors()
    assert not calls and search.omitted["tied residual partners"] == 2
    search.births(search.evaluate(panel[:-1], "death"))
    assert len(calls) == 1


@pytest.mark.parametrize("mass", [0., 1.e-60, .01, .3, 1.])
def test_removal_ceiling_covers_every_fixed_and_refitted_frequency(mass):
    from dataclasses import replace
    from haploom.local_copy import copying
    from haploom.local_search import _removal_ceiling

    rng = np.random.default_rng(3281)
    panel = rng.integers(2, size=(5, 40), dtype=np.int8)
    sample = rng.integers(len(panel), size=(17, 2))
    block = _block(panel[sample].sum(axis=1))
    gl = block.log_gl.copy()
    gl[0] = 0.
    gl[1:3] *= 20.
    gaps = np.zeros(39)
    gaps[::8] = .00015
    skew = rng.uniform(-.6, .6, (17, 40))
    skew[0] = 0.
    block = replace(block, log_gl=gl, gaps=gaps, heterozygote_skew=skew,
                    persistence=rng.uniform(.1, .9, (17, 40)))
    assert not block.copying[6][0]
    bound = _removal_ceiling(block, panel, mass)
    assert math.isfinite(bound)
    for f in ([.01, .3, .3, .09, .3], [.2]*5, [.996, .001, .001, .001, .001]):
        fit = copying(block, panel, f, mass)
        assert fit.log_likelihood - math.log(30) <= bound
    c = _score(block, panel, mass, _CohortPrior(block), "direct")
    assert c.intact <= bound
    # A caller supplying unnormalized weights must still be rejected.
    with pytest.raises(ValueError, match="probabilities"):
        copying(block, panel, np.ones(5), mass, summaries=True)


def test_removal_bound_preserves_the_whole_retained_frontier(monkeypatch):
    from haploom import local_search as engine

    h = np.random.default_rng(24518).integers(2, size=(5, 38), dtype=np.int8)
    block = _block(2*np.repeat(h, [21, 18, 14, 8, 2], axis=0))
    calls = []
    score = engine._score

    def count(*args, **kwargs):
        if args[4] == "death":
            calls.append(1)
        return score(*args, **kwargs)

    def run():
        return search_panel(block, max_founders=7, mass=.01, starts=(h,))

    monkeypatch.setattr(engine, "_score", count)
    screened = run()
    work = len(calls)
    calls.clear()
    monkeypatch.setattr(engine, "_removal_ceiling", lambda *args: math.inf)
    monkeypatch.setattr(engine, "_score", lambda *args, **kwargs: count(*args))
    direct = run()
    assert work < len(calls)
    assert (screened.tied, screened.omitted, screened.stop) == (direct.tied, direct.omitted, direct.stop)
    _check(screened.by_count, direct.by_count)
    for a, b in zip(screened.candidates, direct.candidates, strict=True):
        np.testing.assert_array_equal(a.panel, b.panel)
        _check(a.frequency, b.frequency)
        _check(a.intact, b.intact)
        assert (a.unsupported, a.origin) == (b.unsupported, b.origin)


def test_tied_removals_keep_the_uncertainty_of_both_supported_panels():
    a = np.zeros(12, np.int8)
    b = 1 - a
    b[5] = 0
    x, y = a.copy(), b.copy()
    x[5] = y[5] = 1
    heterozygote = a + b
    heterozygote[5] = 1
    block = _block(np.repeat([2*a, 2*b, a+b, heterozygote], [9, 9, 10, 8], axis=0))
    fit = search_panel(block, max_founders=4, mass=.01, starts=(np.stack((a, b, x, y)),))
    leaders = {frozenset(map(tuple, c.panel)) for c in fit.candidates[:fit.tied]}
    assert leaders == {frozenset(map(tuple, (a, b, r))) for r in (x, y)}
    out = release(block, fit, .01)
    novel = [tuple(row) not in {tuple(a), tuple(b)} for row in fit.candidates[0].panel]
    assert (np.delete(out.calls[novel], 5, axis=1) == -1).all()


def test_margin_includes_the_next_best_removal_when_both_beat_the_parent():
    # A weak observation distinguishes two placements of one private bit.
    a = np.zeros(12, np.int8)
    b = 1 - a
    b[5] = 0
    x, y = a.copy(), b.copy()
    x[5] = y[5] = 1
    ab = a + b
    ab[5] = 1
    block = _block(np.repeat([2*a, 2*b, a+b, ab, 2*a], [9, 9, 10, 6, 1], axis=0))
    block.log_gl[-1, 5] = [-1., 0., -6.]
    fit = search_panel(block, max_founders=4, mass=.01, starts=(np.stack((a, b, x, y)),))
    out = release(block, fit, .01)
    leaders = {frozenset(map(tuple, c.panel)) for c in fit.candidates[:2]}
    assert leaders == {frozenset(map(tuple, (a, b, r))) for r in (x, y)}
    assert fit.tied == 1 and .4 < out.margin < .5
    other = max(c.objective for c in fit.candidates if len(c.panel) != 3)
    _check(out.count_margin, fit.candidates[0].objective - other)
    assert out.count_margin > out.margin


def test_profiled_replacement_allows_the_displaced_row_to_remain():
    # Only one earlier low-scoring proposal contains the missing word.
    # It must re-enter at the winner's fitted frequencies, with both
    # possible founder counts evaluated by the ordinary path likelihood.
    a = np.zeros(12, np.int8)
    c = np.tile(np.array([0, 1], np.int8), 6)
    # Use a close competitor so a+b outranks the universal one-word
    # proposal even when b is absent. This exercises BOTH K=2 and K=3.
    b = c.copy()
    b[:2] ^= 1
    for retain in (False, True):
        dose = 2*np.repeat(np.stack((a, b, c)), [30, 4*retain, 8], axis=0)
        block = _block(dose)
        search = _Search(block, .005, 4, None)
        search.evaluate(np.stack((a, b)), "seed")
        search.evaluate(c[None], "seed")
        fit = search.finish("fixture")
        # The same addition can also arise as a split. An identical
        # panel must be scored just once regardless of nomination order.
        for rows in ((a, c), (a, b, c)):
            target = np.unique(np.stack(rows), axis=0)
            match, = [x for x in fit.candidates if np.array_equal(x.panel, target)]
            assert math.isfinite(match.intact) and match.converged
            if len(target) == 3:
                if retain:
                    # Independent carriers oppose both deletion directions.
                    assert match.separation > 50.
                else:
                    # The unobserved row is neutral in one direction, the
                    # other is untenable. Its average gives only log(2)
                    # support. The full sequence cost must still beat it.
                    assert abs(match.separation - math.log(2.)) < .01
                    # The raw full-word gap exceeds five nats.
                    # Marginalizing the uncertain row narrows that gap
                    # without making it competitive with both witnesses.
                    best = fit.candidates[0]
                    assert _intact(best) - _intact(match) > 5.
                    assert best.objective - match.objective > _tie(best.objective)
        assert fit.candidates[0].distinguishable
        assert any(np.array_equal(row, b) for row in fit.candidates[0].panel) == retain
        np.testing.assert_array_equal(fit.candidates[0].panel, np.unique(dose//2, axis=0))
        for k in (2, 3):
            _check(fit.by_count[k], max(v.objective for v in fit.candidates if len(v.panel) == k))
        # Local selection receives all discoveries as nominations. A row
        # absent from training may still complete the leading dictionary.
        offered = search_panel(block, max_founders=4, mass=.005, starts=(np.stack([a, b]), c[None]))
        np.testing.assert_array_equal(offered.candidates[0].panel, np.unique(dose//2, axis=0))


def test_constant_pair_screen_matches_direct_likelihood_across_both_batch_axes():
    from haploom.local_copy import copying
    from haploom.local_search import _replacements

    rng = np.random.default_rng(617)
    words = np.array(list(product(range(2), repeat=5)), np.int8)
    panel = words[[1, 7, 13]]
    block = _block(rng.integers(0, 3, (13, 5)))
    pool = {row.tobytes() for row in words}
    for mass in (0., .11):
        search = _Search(block, mass, 5, None)
        first = search.evaluate(panel, "seed")
        prior = _BiasedRows()
        scores = []
        for i in range(len(panel)):
            for row in words:
                if np.all(np.any(row != panel, axis=1)):
                    candidate = panel.copy()
                    candidate[i] = row
                    value = copying(block, candidate, first.frequency, mass).log_likelihood
                    scores.append((value + sequence_prior(candidate, prior), i, row.tobytes()))
        scores.sort(reverse=True)
        assert scores[0][0] - scores[1][0] > .0001
        (i, row), = _replacements(search.split_evidence[0], first, mass, pool, prior, search.omit)
        assert (i, row.tobytes()) == scores[0][1:]


def test_tied_replacement_nominations_and_their_additions_reach_the_fit():
    a = np.zeros(8, np.int8)
    b = 1-a
    x = np.tile([0, 1], 4).astype(np.int8)
    y = 1-x
    # Complementary competitors have the same likelihood and price.
    block = _block(np.repeat([2*a, 2*b, 2*x, 2*y], [18, 18, 3, 3], axis=0))
    starts = np.stack([a, b]), x[None], y[None]
    # Challenge the two-row incumbent directly. Full growth can already
    # have reached K=3 before this replacement screen is entered.
    search = _Search(block, .01, 3, None)
    search.offer(starts)
    fit = search.finish("fixture")
    panels = {frozenset(map(tuple, c.panel)) for c in fit.candidates}
    for offered in (x, y):
        assert frozenset(map(tuple, (a, b, offered))) in panels
        assert any(frozenset(map(tuple, (row, offered))) in panels for row in (a, b))

    # On the ordinary path the two supported completions must both
    # survive, regardless of whether growth or replacement found them.
    for offered in (starts, starts[::-1]):
        fit = search_panel(block, max_founders=3, mass=.01, starts=offered)
        winners = {frozenset(map(tuple, c.panel)) for c in fit.candidates[:fit.tied]}
        assert winners == {frozenset(map(tuple, (a, b, row))) for row in (x, y)}
        best = fit.candidates[0].panel
        disputed = (best == x).all(1) | (best == y).all(1)
        assert np.all(release(block, fit, .01).calls[disputed] == -1)


def test_partner_omissions_count_only_untried_top_ties():
    # Tied inferior partners cannot seed a birth. Four equal leaders can.
    for panel, repeats, expected in (([[0, 0], [0, 1], [1, 0]], [2, 6, 6], 0),
                                     ([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], 6, 2)):
        h = np.array(panel, np.int8)
        dosage = np.repeat(2*h, repeats, axis=0)
        if len(h) == 4:
            dosage = np.vstack((dosage, [1, 1, 1]))
        search = _Search(_block(dosage), .01, 6, None)
        search.births(search.evaluate(h, "supplied"))
        assert search.omitted.get("tied residual partners", 0) == expected


def test_pair_flow_and_swaps_follow_the_same_differing_sites():
    from haploom.local_search import _pair_flow, _swap_gains

    rng = np.random.default_rng(1529)
    n, width, k = 14, 13, 5
    panel = rng.integers(2, size=(k, width), dtype=np.int8)
    panel[:, 2:5] = 0
    panel[1] = panel[0]
    copies = rng.dirichlet(np.full(k+1, .5), (n, width))*2
    prob = copies[..., :-1]/2
    carrier = prob*(2-prob)
    odds = rng.normal(size=(n, width, k))
    table = rng.normal(size=(n, width, 3))
    pairs = np.column_stack(np.triu_indices(k, 1))
    swap, cut = _swap_gains(panel, copies, carrier, odds, table, pairs)
    flow = _pair_flow(copies)
    delta = np.diff(copies, axis=1)
    # The reference sums the orientations separately, including the
    # terminal cut with zero gain. Allow roundoff in the reductions.
    tol = dict(rtol=1.e-8, atol=1.e-9)
    for j, (u, v) in enumerate(pairs):
        a, b = delta[..., u], delta[..., v]
        both = np.maximum(-a, 0)*np.maximum(b, 0) + np.maximum(a, 0)*np.maximum(-b, 0)
        np.testing.assert_allclose(flow[:, u, v], both.sum(0), **tol)
        sign = panel[u]-panel[v]
        weight = 1-np.minimum(carrier[..., u], carrier[..., v])
        change = sign * weight * (odds[..., v]-odds[..., u])
        np.testing.assert_allclose(swap[j], change.sum(0), **tol)
        rest = [i for i in range(k) if i != u and i != v]
        m = copies[..., rest].sum(-1)
        alt = (copies[..., rest]*panel[rest].T).sum(-1)
        p = (alt+.5*np.maximum(0., 1-m))/np.maximum(1., m)
        x, y = np.diff(table, axis=2).transpose(2, 0, 1)
        support = copies[..., [u, v, k]].sum(-1)
        evidence = weight * support * sign * ((1-p)*x+p*y)
        baseline = np.abs(evidence.sum(1))
        for t in range(width):
            contrast = evidence[:, :t+1].sum(1)-evidence[:, t+1:].sum(1)
            value = (np.abs(contrast)-baseline).sum() if sign[t] else 0.
            np.testing.assert_allclose(cut[j, t], value, **tol)


def test_within_block_phase_rewire_unswaps_trapped_pair_with_four_way_invariance():
    rng = np.random.default_rng(19)
    length = 48
    a = np.zeros(length, np.int8)
    b = (np.arange(length) % 2).astype(np.int8)
    c = ((np.arange(length) // 2) % 2).astype(np.int8)
    truth = np.stack((a, b, c))
    # Build a trapped panel where rows 0 and 1 have an internal phase switch at cut=24.
    cut = 24
    trapped = truth.copy()
    trapped[0, cut:], trapped[1, cut:] = truth[1, cut:].copy(), truth[0, cut:].copy()

    # Dominated by (A,B) heterozygotes plus (A,C), (B,C), (A,A), (B,B) anchors.
    pairs = np.array([[0, 1], [0, 2], [1, 2], [0, 0], [1, 1], [2, 2]])
    dosage = np.repeat(truth[pairs].sum(axis=1), [36, 12, 12, 6, 6, 8], axis=0)
    for gap in (0.0, 0.0005):
        gaps = np.full(length - 1, gap)
        base_blk = _block(dosage)
        base_blk = LocalBlock(base_blk.log_gl, base_blk.background, base_blk.observed, gaps)

        # Verify refine() escapes the trapped switch cleanly under all 4 transformations.
        flip = rng.integers(0, 2, size=length, dtype=bool)
        sperm = rng.permutation(len(dosage))
        rperm = rng.permutation(len(trapped))
        for reflected in (False, True):
            sl = slice(None, None, -1 if reflected else 1)
            f_use = flip if reflected else np.zeros(length, bool)
            sp = sperm if reflected else np.arange(len(dosage))
            rp = rperm if reflected else np.arange(len(trapped))
            gl = np.where(f_use[None, :, None], base_blk.log_gl[..., ::-1], base_blk.log_gl)[sp, sl]
            bg = np.where(f_use[None, :, None], base_blk.background[..., ::-1], base_blk.background)[sp, sl]
            blk = LocalBlock(gl, bg, base_blk.observed[sp, sl], gaps[sl])
            proj, axis = prepare_block(blk)
            init = (trapped[rp] ^ f_use)[:, sl][:, axis.site_index] ^ axis.flipped
            search = _Search(proj, 0.005, 6, None)
            start = search.evaluate(init, "trapped")
            refined = search.refine(start)
            assert refined.objective > start.objective + 10.0
            actual = axis.alleles(refined.panel)[:, sl] ^ f_use
            assert set(map(tuple, actual)) == set(map(tuple, truth))


def test_split_and_soft_births_recover_coalescent_and_low_depth_founders():
    rng = np.random.default_rng(42)
    length = 64
    f0 = rng.integers(0, 2, size=length, dtype=np.int8)
    f1 = rng.integers(0, 2, size=length, dtype=np.int8)
    f2 = f0.copy()
    f2[[5, 14, 29, 44, 58]] ^= 1  # Coalescent sibling differing at only 5/64 sites.
    f3 = rng.integers(0, 2, size=length, dtype=np.int8)
    truth = np.stack((f0, f1, f2, f3))

    # Heterozygote-heavy cohort with noisy 2x-like sequencing GLs and ~15% missing cells.
    n = 160
    pair_idx = rng.integers(0, 4, size=(n, 2))
    true_g = truth[pair_idx[:, 0]] + truth[pair_idx[:, 1]]
    depth = rng.poisson(2.5, size=(n, length))
    obs = depth > 0
    eps = 0.01
    p_alt = np.where(true_g == 0, eps, np.where(true_g == 2, 1.0 - eps, 0.5))
    alt_reads = rng.binomial(depth, p_alt)
    ref_reads = depth - alt_reads
    probs = np.array([eps, 0.5, 1.0 - eps])
    log_gl = (
        alt_reads[..., None] * np.log(probs)[None, None, :]
        + ref_reads[..., None] * np.log(1.0 - probs)[None, None, :]
    )
    log_gl[~obs] = 0.0
    # Supply only the observed likelihoods and their recipient-excluded law.
    _, bg = cohort(log_gl, obs, leave_one_out=True)
    blk = LocalBlock(log_gl, bg, obs, np.full(length - 1, 0.0002))
    proj, axis = prepare_block(blk)
    res = search_panel(proj, max_founders=12, mass=0.003)
    recovered = axis.alleles(res.candidates[0].panel)
    assert len(recovered) == 4
    assert set(map(tuple, recovered)) == set(map(tuple, truth))


def _private_splits(extra):
    k = 8
    roots = np.pad(np.repeat(np.eye(k, dtype=np.int8), 4, axis=1), ((0, 0), (0, 1)))
    private = roots.copy()
    private[:, -1] = 1
    truth = np.vstack((roots, private))
    copies = np.repeat([16, 8], k)
    copies[-1] += extra
    dose = np.repeat(2 * truth, copies, axis=0)
    gl = np.where(np.arange(3) == dose[..., None], 0., -10.)
    seen = np.ones_like(dose, bool)
    _, bg = cohort(gl, seen, leave_one_out=True)
    block = LocalBlock(gl, bg, seen, np.zeros(gl.shape[1] - 1))
    return block, roots, private


@pytest.mark.parametrize("extra", (0, 4))
def test_final_challenge_includes_all_ties_at_the_second_place(extra):
    block, roots, private = _private_splits(extra)
    k = len(roots)
    # Only the final, one-off challenge can afford all the ties at
    # the second slot. Each possible parent must get its own split.
    search = _Search(block, .01, 2*k, None)
    fitted = _score(block, roots, .01, search.prior, "supplied")
    proposals = list(_split_panels(search.split_evidence, fitted, .01, search.prior,
                                   search.omit, growth=False))
    assert len(proposals) == k
    assert {frozenset(map(tuple, panel)) for panel in proposals} == {
        frozenset(map(tuple, np.vstack((roots, extra)))) for extra in private
    }
    assert "tied split births" not in search.omitted

    early = list(_split_panels(search.split_evidence, fitted, .01, search.prior,
                               search.omit, growth=True))
    assert len(early) == 2 and search.omitted["tied split births"] == k-2
    if extra:
        # The last parent's split is strictly ahead of seven tied
        # runners-up. Truncating all but the top tie would miss six.
        assert tuple(private[-1]) in set(map(tuple, proposals[0]))
        assert tuple(private[-1]) in set(map(tuple, early[0]))


def test_symmetric_growth_keeps_count_support_without_scoring_every_split_at_every_count():
    # Eight equal subfamilies each carry a split at the last position.
    # Every split is real. Refitting all ties on every step would produce
    # 8+7+...+1 distinct residual panels even before other proposal types.
    block, roots, private = _private_splits(0)
    k = len(roots)
    truth = np.vstack((roots, private))
    search = _Search(block, .01, 2*k, None)
    # Deliberately supply a partial, competing frontier to isolate growth.
    search.grow(tuple(roots[:i] for i in range(1, k + 1)))
    raised = [x for x in search.visited.values() if x.origin in ("residual", "split") and len(x.panel) > k]
    assert search.omitted["tied split births"] >= k - 2
    assert len(raised) < k * (k + 1) // 2
    winner = max(search.visited.values(), key=lambda x: x.objective)
    assert set(map(tuple, winner.panel)) == set(map(tuple, truth))


def test_frontier_and_run_wide_pilot_selection():
    # Compact frontier retains tied leaders, near-tied leaders (<= 10 nats) and best per K.
    def cand(rows, obj):
        arr = np.asarray(rows, np.int8)
        k = len(arr)
        return LocalCandidate(arr, np.full(k, 1.0 / k), obj, 0.0, 0.0, 0.0, obj, True, "test")

    c_best_a = cand([[0, 0], [1, 1]], -100.0)
    c_best_b = cand([[0, 1], [1, 0]], -100.0)
    c_near = cand([[0, 0], [1, 0]], -105.0)
    c_bad_k2 = cand([[0, 0], [0, 1]], -130.0)
    c_k3 = cand([[0, 0], [1, 1], [0, 1]], -120.0)
    c_k1 = cand([[0, 0]], -200.0)
    c_k1_worse = cand([[1, 1]], -220.0)
    search = PanelSearch(
        (c_best_a, c_best_b, c_near, c_k3, c_bad_k2, c_k1, c_k1_worse),
        np.array([-np.inf, -200.0, -100.0, -120.0]),
        2,
        (),
        7,
        "test",
    )
    front = _frontier(search)
    assert len(front) == 5
    keys = {p.tobytes() for p in front}
    assert c_best_a.panel.tobytes() in keys
    assert c_best_b.panel.tobytes() in keys
    assert c_near.panel.tobytes() in keys
    assert c_k3.panel.tobytes() in keys
    assert c_k1.panel.tobytes() in keys
    assert c_bad_k2.panel.tobytes() not in keys
    assert c_k1_worse.panel.tobytes() not in keys

    # All blocks remain eligible in small runs. The physical sample
    # of a larger run does not depend on chromosome processing order.
    for n, expected in ((20, 40), (400, 256), (16_000, 320), (30_000, 512)):
        mids = dict.fromkeys(("c1", "c2"), range(1, n+1))
        selected = _pilot_selection(mids)
        assert sum(map(len, selected.values())) == expected
        assert selected == _pilot_selection(dict(reversed(mids.items())))


def test_supplied_leader_can_drop_more_than_one_unneeded_row():
    # Neither the pooled selection nor the original assembly feedback
    # offered the true count. The two unsupported rows have no carriers.
    supplied = np.array([[0, 0, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0], [1, 1, 1, 1]])
    block = _block(np.repeat([[0]*4, [2]*4], [22, 11], axis=0))
    for proposal in (supplied, supplied[::-1]):
        result = search_panel(block, max_founders=4, mass=.01, starts=(proposal,))
        np.testing.assert_array_equal(result.candidates[0].panel, supplied[[0, 3]])
        assert len({c.panel.tobytes() for c in result.candidates}) == result.evaluations
        # A genuine third sequence competes on exactly the same path.
        observed = _block(np.repeat(2*supplied[[0, 1, 3]], [22, 9, 11], axis=0))
        fit = search_panel(observed, max_founders=4, mass=.01, starts=(proposal,))
        np.testing.assert_array_equal(fit.candidates[0].panel, supplied[[0, 1, 3]])


def test_repair_a_surviving_row_after_a_reduction():
    # A single wrong marker in each supplied row. Every sample favours
    # the same physical sequence, which is absent from both proposals.
    block = _block(np.zeros((32, 4), dtype=int))
    offered = np.array([[0, 0, 0, 1], [0, 1, 0, 0]])
    result = search_panel(block, max_founders=2, mass=.01, starts=(offered,))
    np.testing.assert_array_equal(result.candidates[0].panel, [[0, 0, 0, 0]])
    assert any(len(c.panel) == 1 and c.panel.any() for c in result.candidates)


def test_supplied_panels_do_not_cancel_unprofiled_nominations():
    # Offer a panel directly, then score three distinct one-row nominations.
    # A weak nomination can still reach a full fit as a replacement.
    # Report only proposals that never had their frequencies fitted.
    block = _block(np.zeros((24, 8), dtype=int))
    candidates = np.eye(8, dtype=np.int8)[[0, 1, 2]]
    supplied = np.ones((1, 8), dtype=np.int8)
    search = _Search(block, .01, 1, None)
    search.offer((supplied,))
    search.evaluate(np.zeros_like(supplied), "pooled")
    for row in candidates:
        search.evaluate(row[None], "split")
    nominated = set(search.visited)
    assert supplied.tobytes() not in nominated
    fit = search.finish("fixture")
    profiled = {x.panel.tobytes() for x in fit.candidates}
    assert supplied.tobytes() in profiled
    assert len(nominated - profiled) > 0
    assert dict(fit.omitted)["nomination only"] == len(nominated - profiled)


def test_training_panel_needs_full_data_refinement_and_one_common_score():
    block = _block(np.repeat([[0, 0], [1, 1], [2, 2]], [8, 5, 3], axis=0))
    incumbent = np.array([[0, 0]])
    start = np.array([[0, 0], [1, 0]])
    optimum = np.array([[0, 0], [1, 1]])
    for seed in (start, start[::-1]):
        result = search_panel(block, max_founders=2, mass=.03,
                              starts=(incumbent, seed))
        assert result.tied == 1
        np.testing.assert_array_equal(result.candidates[0].panel, optimum)
        # Neither supplied panel has the winning alleles. The training
        # nomination and the incumbent also get the ordinary full fit.
        by_panel = {tuple(map(tuple, c.panel)): c for c in result.candidates}
        for h in (incumbent, start, optimum):
            actual = by_panel[tuple(map(tuple, h))]
            _check(actual.objective, _enumerate(block, h, .03, actual))


def test_tied_training_leaders_compete_symmetrically_and_obey_admission():
    from dataclasses import replace


    from haploom.local import LargerPanel
    from haploom.local_release import release

    block = _block(np.ones((18, 4), dtype=int))
    a = np.array([[0, 0, 0, 0], [1, 1, 1, 1]])
    b = np.array([[0, 1, 0, 1], [1, 0, 1, 0]])
    c = np.array([[0, 0, 1, 1], [1, 1, 0, 0]])
    for starts in ((b, c), (c[::-1], b[::-1], a)):
        fit = search_panel(block, max_founders=2, mass=.01, starts=(a, *starts))
        tied = {tuple(map(tuple, leader.panel)) for leader in fit.candidates[:fit.tied]}
        assert len(tied) == fit.tied
        assert {tuple(map(tuple, panel)) for panel in (a, b, c)} <= tied
        assert np.all(release(block, fit, .01).calls == -1)
    with pytest.raises(LargerPanel) as need:
        search_panel(replace(block, row_room=1), max_founders=2, mass=.01,
                     starts=(a[:1], b, c))
    assert need.value.args == (2,)


def test_inactive_libraries_preserve_search_release_and_pooled_exposure():
    from haploom import local

    # In this sparse example the extra blank library used to change
    # selection from four to three rows without supplying a single read.
    n, length = 16, 48
    rng = np.random.default_rng(1644718)
    h = rng.integers(0, 2, (8, length), dtype=np.int8)
    dosage = h[rng.integers(0, 8, (n, 2))].sum(1)
    d = rng.poisson(.75, size=dosage.shape)
    p = np.array([.01, .5, .99])
    alt = rng.binomial(d, p[dosage])
    gaps = np.full(length-1, .001/(length-1))

    def infer(blank, one=False):
        depth = np.pad(d, ((0, blank), (0, 0)))
        a = np.pad(alt, ((0, blank), (0, 0)))
        if one:
            depth[-1, -1] = 1
        seen = depth > 0
        gl = a[..., None]*np.log(p) + (depth-a)[..., None]*np.log1p(-p)
        gl -= gl.max(axis=2, keepdims=True)
        _, bg = local.cohort(gl, seen, leave_one_out=True)
        return local.discover(gl, bg, seen, gaps, np.ones(length, bool), np.ones(length),
                              depth=depth, bp=np.arange(length)+1, outlier=.002)

    ref = infer(0)
    for number in (1, n):
        fit = infer(number)
        _check(fit.mass, ref.mass)
        assert len(ref.blocks) == len(fit.blocks) == 1
        for phase in ("initial", "selected"):
            before, after = (getattr(t.blocks[0], phase) for t in (ref, fit))
            np.testing.assert_array_equal(after.calls, before.calls)
            np.testing.assert_array_equal(after.has_depth, np.arange(n+number) < n)
            np.testing.assert_array_equal(after.unknown_slots[n:], 2)
            np.testing.assert_array_equal(after.unknown_slots[:n], before.unknown_slots)
            _check(after.marginal_alt(), before.marginal_alt())
            _check(after.search.by_count, before.search.by_count)
            _check(after.search.candidates[0].frequency, before.search.candidates[0].frequency)
    partial = infer(1, one=True).blocks[0]
    assert partial.initial.copies == 2*(n+1)
    assert partial.selected.has_depth[-1] and partial.selected.calls.shape[1] == length


def test_real_selection_reuses_one_blind_training_fit_and_handles_unsplittable_depth(monkeypatch):
    from dataclasses import replace

    from haploom import local
    from haploom.local_release import release

    dosage = np.repeat([[0, 0], [1, 1], [2, 2]], [12, 8, 8], axis=0)
    block = _block(dosage)
    # Simulate a discovery frontier missing the true count. No supplied
    # discovery panel can give a two-row solution by re-profiling alone.
    first = release(block, search_panel(block, max_founders=1, mass=.03), .03)
    block = replace(block, depth=np.arange(1, dosage.size+1).reshape(dosage.shape))
    data = local.Projected(block, np.array([3, 8]), np.zeros(2, bool))
    original = local._release
    calls = []

    def observe(cohort, *args, **kwargs):
        fit = original(cohort, *args, **kwargs)
        calls.append((cohort, kwargs, fit))
        return fit

    monkeypatch.setattr(local, "_release", observe)
    initial, terms = local._discover(data, 0.)
    assert len(terms) == 1 and len(calls) == 2
    train, options, training = calls[0]
    assert not options
    expected, _, _ = local._split(data)
    _check(train.log_gl, expected.log_gl)
    _check(train.background, expected.background)
    full, options, _ = calls[1]
    assert full is block and options["initial"]
    for seed, leader in zip(options["starts"], local._frontier(training.search), strict=True):
        np.testing.assert_array_equal(seed, leader)
    assert initial.search.stop == "independent training nominations"
    # Deliberately replace the nomination list with an incomplete one.
    # All-sample growth must recover the second row with no extra training.
    selected = local._select(data, first, 0., .03)
    assert len(calls) == 3 and calls[-1][0] is block
    np.testing.assert_array_equal(np.unique(selected.calls, axis=0), [[0, 0], [1, 1]])
    calls.clear()
    # One repeated coverage profile cannot supply an independent fold.
    block = replace(block, depth=np.ones_like(data.depth))
    repeated = replace(data, block=block)
    start, terms = local._discover(repeated, 0.)
    assert not terms and len(calls) == 1 and not calls[0][1]["starts"]
    assert calls[0][0] is block and len(start.calls) == 2
    alone = local._select(repeated, first, 0., .03)
    assert len(calls) == 2 and calls[-1][0] is block
    np.testing.assert_array_equal(alone.calls, [[0, 0], [1, 1]])
    assert alone.count_margin > 1.
