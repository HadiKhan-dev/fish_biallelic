"""Biological linkage can differ from linkage in a shared transmission."""
from scipy.special import logit
from dataclasses import replace

import numpy as np
import pytest

from haploom import chromosome, path_data, path_identity, path_profile, path_search as search, path_transmission
from haploom.local import LocalResult


def _cross(tied, relabel, *, counts=None):
    # Homozygous diploids carry the four possible pairs of block labels.
    # Joining 00 and 11 explains more intact copies than joining 01 and
    # 10 in the first design. The symmetric design removes that evidence.
    words = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
    if counts is None:
        counts = [6, 2, 6, 2] if tied else [10, 2, 4, 4]
    dosage = 2 * np.repeat(np.repeat(words, counts, axis=0), 8, axis=1)
    gl = np.where(dosage[..., None] == np.arange(3), 0., -7.)
    seen = np.ones_like(dosage, bool)
    m = np.repeat([0., .001], 8)
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape), seen,
                                  1 + np.arange(len(m)), depth=12 * seen, outlier=.001, gaps=np.diff(m))
    blocks = []
    # Independently rename the right dictionary and reorder both sets
    # of whole paths. No sample or physical allele changes.
    code = np.array([0, int(relabel)], np.int8)
    for j, flip in enumerate(code):
        first = 8*j
        h = np.repeat(np.array([[0], [1]], np.int8) ^ flip, 8, axis=1)
        row = chromosome._Selected(h, logit(h.astype(float)), logit(np.ones_like(h, float)),
                                   np.broadcast_to(np.arange(2)[:, None], h.shape), np.zeros(8))
        blocks.append(LocalResult(first, first+8, first+np.arange(8), None, row))
    grid = search.prepare(data, blocks, m, .005, map)
    return data, blocks, grid, m, words ^ code


@pytest.mark.parametrize("relabel", [False, True])
@pytest.mark.parametrize("case", ["linked", "symmetric", "untested"])
def test_owner_linkage_after_omitting_a_shared_word(case, relabel):
    data, blocks, grid, m, words = _cross(case == "symmetric", relabel)
    # Supply a real fitted K+1 competitor. Omitting 00 is the only
    # projection retaining both labels on each side of the junction.
    order = [0, 2, 3] if relabel else [2, 3, 0]
    emitted = search.fit(grid, words[order].T.copy())
    crossed = search.fit(grid, words[[3, 2] if relabel else [2, 3]].T.copy())
    if case == "untested":
        # A previous search left the 01 link untested. Its two ends
        # belong to different rows after the biological exchange.
        emitted = replace(emitted, untested=((order.index(2), 1),))
    history, rivals = [], [emitted]
    winner = search._ownership(grid, blocks, data, np.diff(m), crossed, history, rivals)
    origin, = [e for e in history if e["operation"] == "origin"]
    source = rivals[origin["transmitted"]]
    np.testing.assert_array_equal(source.paths, emitted.paths)
    assert origin["count"] == len(winner.frequency) == 2
    assert origin["omitted_row"] == order.index(0)
    assert origin["tied_rows"] == [origin["omitted_row"]]
    np.testing.assert_array_equal(np.sort(winner.paths, axis=1), np.sort(crossed.paths, axis=1))

    # Independently refit all three omissions and the other possible
    # linkage of the winning label counts. If the two paths coincide
    # on just one side, only one direction loses the coupling term.
    linked = search.fit(grid, words[:2].T.copy())
    # Conditional on this transmitted set being inherited, compare
    # its omissions directly, without assigning them the intact mass.
    from haploom.path_novelty import origin_contrasts

    keys, sharing = [], []
    for i in range(3):
        paths = np.delete(emitted.paths, i, axis=1)
        same = paths[:, 0] == paths[:, 1]
        keys.append(search._signature(paths))
        sharing.append(1.-.25*(1.-grid.reset[0])**2 if same.any() else 1.)
    contrast = origin_contrasts(data, blocks, grid, emitted, np.diff(m))
    weight = np.log(sharing)-contrast
    expected = dict(zip(keys, weight.max()-weight, strict=True))
    # The origin comparison ends before resolving owner phase.
    assert "assignment_scores" not in origin
    assert search._signature(winner.paths) == search._signature(crossed.paths)
    # Frequency refits have different initial values. Only roundoff and
    # convergence noise well below the decisive likelihood gaps are allowed.
    np.testing.assert_allclose(winner.score, origin["score"], rtol=1.e-9, atol=1.e-7)
    remaining = set(expected)
    for other in [winner, *rivals]:
        key = search._signature(other.paths)
        if key in remaining:
            np.testing.assert_allclose(winner.score-other.score, expected[key],
                                       rtol=1.e-8, atol=1.e-6)
            remaining.remove(key)
    assert not remaining

    # A mesh needs the best carrier representation of the same K
    # labels. It does not add that preliminary score to the phase odds.
    from haploom.path_hierarchy import _proxy
    projected = _proxy(grid, winner, history)
    if case == "symmetric":
        assert projected is winner
    else:
        assert search._signature(projected.paths) == search._signature(linked.paths)
        np.testing.assert_array_equal(np.sort(projected.paths, axis=1), np.sort(winner.paths, axis=1))
        assert any(e["operation"] == "proxy exchange" and e["gain"] > 1. for e in history)
    # The original owner assignment stays available to the full comparison.
    assert search._signature(winner.paths) == search._signature(crossed.paths)

    winner = path_transmission.resolve(grid, blocks, data, np.diff(m), winner, history, rivals)
    decision = path_identity.identity(grid, winner, rivals, np.arange(len(m)))
    if case == "symmetric":
        # Flipping all right labels permutes the observations exactly.
        np.testing.assert_allclose(linked.score, crossed.score, rtol=1.e-9, atol=1.e-7)
        assert any(e["kind"] == "history" for e in decision.intervals)
        assert decision.breaks == (8,)
        assert decision.flags == ((0, 8), (1, 8))
    else:
        # The independent-copy calculation confidently selects 00/11.
        # With all four transmissions supported at a tiny map distance
        # the shared term is common, leaving effectively even odds.
        assert linked.score > crossed.score + 1.
        _, template, size = path_transmission._union(grid, linked, crossed, None)
        left, right = path_profile.contrast(grid, blocks, data, np.diff(m), template, linked, crossed, size)
        assert abs(left-right) < 1.e-4
    if case == "untested":
        assert (int(relabel), 1) in set(winner.untested)


@pytest.mark.parametrize("same_partner", [True, False])
def test_inherited_copy_retains_its_emission_from_either_founder_start(same_partner):
    """An alternating founder and one inherited crossover have the same donors."""
    from itertools import product
    from math import comb, fsum
    from scipy.special import beta
    from haploom.path_novelty import novelty, origin_contrasts

    t = np.arange(12)
    words = np.stack((np.zeros_like(t), np.ones_like(t), t % 2, t >= 6))
    # Every alternating copy has the same partner, or half have the
    # opposite one. In either case the copies are physically present.
    first, second = np.repeat([[0,0],[1,1],[0,1],[3,0],[3,1],[2,1],[2,0]],
                              [6,6,4,4,4,6,0] if same_partner else [6,6,4,4,4,3,3], axis=0).T
    dosage = np.repeat(words[first]+words[second], 8, axis=1)
    gl = np.where(dosage[...,None] == np.arange(3), 0., -7.)
    m = np.repeat(.01*t, 8)
    gaps = np.diff(m)
    data = path_data.prepare_data(gl, np.broadcast_to([.25,.5,.25],gl.shape), dosage >= 0,
                                  1+np.arange(len(m)), depth=np.full_like(dosage,12), outlier=.001)
    bits = np.repeat(np.arange(2, dtype=np.int8)[:,None], 8, axis=1)
    local = chromosome._Selected(bits, logit(bits.astype(float)), logit(np.ones_like(bits,float)),
                                 bits.astype(np.int64), np.zeros(8))
    blocks = [LocalResult(i,i+8,i+np.arange(8),None,local) for i in range(0,len(m),8)]
    grid = search.prepare(data, blocks, m, .005, map)
    sent = search.fit(grid,words.T.copy())
    physical = origin_contrasts(data, blocks, grid, sent, gaps)
    profiled = novelty(data, blocks, grid, sent, gaps).contrast

    def exact(h):
        # n equal positive gaps and x=exp(-rate/n), rate ~ Exp(1).
        # A matching history with s stays has mass
        # (1+2x)^s (1-x)^(n-s) / 3^(n+1). Integrate against n*x^(n-1).
        # Neither target is an intact donor, so condition on a redraw
        # by dividing by P(at least one redraw) = 1/2.
        n = len(t)-1
        donors = np.delete(words,h,axis=0)
        matches = [np.flatnonzero(column == bit) for column,bit in zip(donors.T,words[h],strict=True)]
        total = []
        for path in product(*matches):
            s = n-int(np.count_nonzero(np.diff(path)))
            total.extend(comb(s,i)*2**i*beta(n+i, n-s+1) for i in range(s+1))
        return -np.log(2*n*fsum(total)/3**(n+1))

    # High-information limit versus finite emissions and rate quadrature.
    np.testing.assert_allclose(physical[2:], [exact(2),exact(3)], rtol=1.e-8, atol=1.e-5)
    # At eight markers per word, substituting exposed partners for
    # every private bit no longer has appreciable prior probability.
    assert profiled[2] > profiled[3] + 1.

    for third in (2, 3):
        history, rivals = [], [sent]
        initial = search.fit(grid, words[[0,1,third]].T.copy())
        winner = search._ownership(grid,blocks,data,gaps,initial,history,rivals)
        event, = [item for item in history if item["operation"] == "origin"]
        emission = rivals[event["transmitted"]]
        np.testing.assert_array_equal(emission.paths[:,event["omitted_row"]], words[3])
        assert search._signature(winner.paths) == search._signature(words[:3].T)


@pytest.mark.parametrize("relabel", [False, True])
@pytest.mark.parametrize("copies", [8, 40, 160])
def test_repeated_direction_is_charged_as_a_single_transmission(copies, relabel):
    """Additional copies of 01 cannot create independent support for 10."""
    data, blocks, g, m, words = _cross(False, relabel, counts=[4, 4, copies, 0])
    intact, alternate = [search.fit(g, p.T.copy()) for p in (words[:2], words[2:])]
    assert alternate.score > intact.score
    gaps = np.diff(m)
    def compare(a, b):
        _, template, size = path_transmission._union(g, a, b, None)
        return path_profile.contrast(g, blocks, data, gaps, template, a, b, size)
    score = compare(intact, alternate)
    assert score[0] > score[1] + 1.
    # Both directions may fit the same alphabet in a different column order.
    np.testing.assert_allclose(compare(alternate, intact)[::-1], score, rtol=1.e-9, atol=1.e-7)
    kept = path_transmission.resolve(g, blocks, data, gaps, intact, [], [])
    assert search._signature(kept.paths) == search._signature(intact.paths)


@pytest.mark.parametrize("relabel", [False, True])
def test_strong_reciprocal_link_and_untested_both_follow_the_arms(relabel):
    data, blocks, g, m, words = _cross(False, relabel, counts=[40, 40, 1, 1])
    linked = search.fit(g, words[:2].T.copy())
    crossed = search.fit(g, words[2:].T.copy())
    for held in (False, True):
        initial = replace(crossed, untested=((0, 1),)) if held else crossed
        history, rivals = [], []
        winner = path_transmission.resolve(g, blocks, data, np.diff(m), initial, history, rivals)
        assert search._signature(winner.paths) == search._signature(linked.paths)
        assert any(e.get("accepted") and e["gain"] > 1. for e in history)
        assert set(winner.untested) == ({(0, 1), (1, 1)} if held else set())
        decision = path_identity.identity(g, winner, rivals, np.arange(len(m)))
        assert decision.breaks == ((8,) if held else ())
        assert decision.flags == (((0, 8), (1, 8)) if held else ())


def test_transmission_score_sums_every_subset_and_charges_biological_count_once():
    from itertools import combinations
    from math import log
    from scipy.special import logsumexp

    data, blocks, g, m, words = _cross(False, False)
    gaps = np.diff(m)
    a, b = [search.fit(g, p.T.copy()) for p in (words[:2], words[2:])]
    rank, template, size = path_transmission._union(g, a, b, None)
    assert size == 2
    # Two independent draws, conditional on distinct representatives.
    w = template.frequency
    np.testing.assert_allclose(rank, log(w[2]*w[3]/(w[0]*w[1])), rtol=1.e-9, atol=1.e-9)
    scores = path_profile.contrast(g, blocks, data, gaps, template, a, b, size)
    # At this depth each transmitted bit is effectively known. A particular
    # recombinant draws its first donor at 1/2 then the other at reset/2.
    # Enumerate all four latent carrier panels, each priced only once.
    for index, owner in enumerate((a, b)):
        subset = words[2:] if index == 0 else words[:2]
        terms = []
        for n in range(3):
            for optional in combinations(subset, n):
                x = np.column_stack([owner.paths, *optional])
                panel = search.fit(g, x)
                width = 2+n
                terms.append(panel.score-search._path_prior(g, x)+log(width*(width+1)/6.)
                             +n*log(g.reset[0]/4.))
        prior = search._path_prior(g, owner.paths)+search._shared_labels(g, owner.paths)[0]
        # Allow small finite-depth effects and frequency-fit convergence noise.
        np.testing.assert_allclose(scores[index], prior+logsumexp(terms)-log(len(terms)), rtol=1.e-8, atol=1.e-5)


@pytest.mark.parametrize("internal", [True, False])
@pytest.mark.parametrize("counts", [(6, 6, 6, 6), (6, 6, 1), (24, 24, 1)])
def test_owner_omission_on_the_same_physical_reads(internal, counts):
    """Move the dictionary edge without changing a read or the one positive gap."""
    m = len(counts)
    words = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])[:m]
    alt = 12*np.repeat(np.repeat(words, counts, axis=0), 8, axis=1)[..., None]
    p = np.array([.01, .5, .99])
    gl = alt*np.log(p) + (12-alt)*np.log1p(-p)
    gl -= gl.max(axis=2, keepdims=True)
    axis = np.repeat([0., .005], 8)
    gaps = np.diff(axis)
    seen = np.ones(gl.shape[:2], bool)
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape), seen,
                                  1+np.arange(16), depth=12*seen, outlier=.001, gaps=gaps)
    width = 16 if internal else 8
    bits = np.repeat(np.arange(2, dtype=np.int8)[:, None], width, axis=1)
    panel = chromosome._Selected(bits, logit(bits.astype(float)), logit(np.ones_like(bits, float)),
                                 bits.astype(np.int64), np.zeros(width))
    blocks = [LocalResult(i, i+width, i+np.arange(width), None, panel) for i in range(0, 16, width)]
    grid = search.prepare(data, blocks, axis, .005, map)
    np.testing.assert_array_equal(grid.starts, [0, 8])
    emitted = search.fit(grid, words.T.copy())
    owner = search.fit(grid, words[:-1].T.copy())
    events = []
    selected = search._ownership(grid, blocks, data, gaps, owner, events, [emitted])

    # One dictionary has one uniform start and a stay or redraw.
    # With two, a pair splitting at a common source has coupling
    # ratio 1-(1-r)^2/2. For m=4 every remaining triple has one
    # split per direction. For m=3 dropping 00 or 11 leaves one
    # split in just one direction. The incoming roster omits the last.
    r = -np.expm1(-2*.005)
    sharing = np.zeros(m)
    if internal:
        probability = .5*np.where(words[:, 0] == words[:, 1], 1.-r/2, r/2)
    else:
        probability = np.full(m, .25)
        if m == 3:
            sharing[:2] = np.log(1.-(1.-r)**2/4)
    refund = np.log((m+1)/((m-1)*m*probability)) + sharing

    # Conditional on a redraw the two donors are independent. Each end
    # has one match among m-1 donors, except the two impossible m=3
    # omissions. These high-depth limits give weights 1/13 and 1/5
    # after including the independent class. Allow finite emissions and
    # numerical reduction error below the ordinary score resolution.
    shift = np.log(np.exp(refund).sum()/13.) if m == 4 else refund[2]-np.log(5.)
    gain = emitted.score-owner.score+shift
    origins = [e for e in events if e["operation"] == "origin"]
    if counts[0] == 24:
        assert gain < -search._SCORE_TOLERANCE and not origins
        assert search._signature(selected.paths) == search._signature(owner.paths)
        return
    assert gain > search._SCORE_TOLERANCE
    origin, = origins
    assert origin["tied_rows"] == ([2] if m == 3 else [2, 3] if internal else [0, 1, 2, 3])
    np.testing.assert_allclose(selected.score-owner.score, gain, rtol=1.e-9, atol=1.e-7)
    np.testing.assert_allclose(origin["sharing_log_ratios"], sharing, rtol=1.e-9, atol=1.e-9)
    np.testing.assert_allclose(origin["omission_refunds"], refund, rtol=1.e-9, atol=1.e-9)
    support = refund-np.asarray(origin["derived_contrasts"])
    np.testing.assert_allclose(origin["conditional_support"], support, rtol=1.e-9, atol=1.e-9)


@pytest.mark.parametrize("m", [20, 21, 30])
def test_omission_prices_agree_with_full_prior_after_each_removal(m):
    from types import SimpleNamespace

    # Distinct binary words sharing names within and across dictionaries.
    paths = (np.arange(m)[None, :] >> np.arange(5)[:, None]) & 1
    grid = SimpleNamespace(rows=np.full(5, 2), spans=np.array([[0, 2], [2, 3], [3, 5]]),
                           reset=np.array([.05, .11, .05, .17]))

    def prior(x):
        k = x.shape[1]
        return search._path_prior(grid, x)+search._shared_labels(grid, x)[0]-np.log(k*(k+1))

    shared = search._shared_labels(grid, paths)
    full = prior(paths)
    expected = [prior(np.delete(paths, h, axis=1))-full for h in range(m)]
    refund = search._omission_refunds(grid, paths, shared[1:]-shared[0])
    # Independent sums over all remaining words lose more roundoff than
    # the analytic one-word change, still far below the decision scale.
    np.testing.assert_allclose(refund, expected, rtol=1.e-9, atol=1.e-9)
    np.testing.assert_allclose(search._private_prices(grid, paths), np.add(expected, np.log(m)),
                               rtol=1.e-9, atol=1.e-9)
