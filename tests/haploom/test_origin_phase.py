"""Biological linkage can differ from linkage in a shared transmission."""
from dataclasses import replace

import numpy as np
import pytest

from haploom import chromosome, path_data, path_identity, path_search as search
from haploom.local import LocalResult


def _cross(tied, relabel):
    # Homozygous diploids carry the four possible pairs of block labels.
    # Joining 00 and 11 explains more intact copies than joining 01 and
    # 10 in the first design. The symmetric design removes that evidence.
    words = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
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
        row = chromosome._Selected(h, h.astype(float), np.ones_like(h, float),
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
    # With one pair, one informative cut and no within-bin distance,
    # the two possible phase states have equal prior mass. Their
    # conditional choice cannot strengthen the earlier omission decision.
    # The incoming roster has the winning projected symbols already.
    # Reconstructing phase can neither change its assignment nor
    # introduce a second latent cost for the same junction.
    assert "assignment_scores" not in origin
    peak = max(crossed.score, linked.score)
    expected[search._signature(linked.paths)] = peak-linked.score
    expected[search._signature(crossed.paths)] = peak-crossed.score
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

    decision = path_identity.identity(grid, winner, rivals, np.arange(len(m)))
    if case == "symmetric":
        # Flipping all right labels permutes the observations exactly.
        np.testing.assert_allclose(linked.score, crossed.score, rtol=1.e-9, atol=1.e-7)
        assert any(e["kind"] == "history" for e in decision.intervals)
    else:
        assert linked.score > crossed.score + 1.
        assert search._signature(winner.paths) == search._signature(linked.paths)
    if case == "untested":
        assert set(winner.untested) == {(0, 1), (1, 1)}
    assert decision.breaks == (() if case == "linked" else (8,))
    assert decision.flags == (() if case == "linked" else ((0, 8), (1, 8)))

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
    local = chromosome._Selected(bits, bits.astype(float), np.ones_like(bits,float),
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


def test_marginal_phase_prior_preserves_the_mass_of_all_cuts():
    from collections import defaultdict
    from itertools import combinations

    # Five unequal-width bins include a flat gap, interchangeable
    # internal labels and silent exchanges in both terminal intervals.
    paths = np.array([[0,0,1,1], [0,1,0,1], [1,1,1,1], [0,1,1,0], [1,1,0,0]])
    starts = np.array([0, 2, 3, 6, 8])
    gaps = np.array([.05, .01, 0., .02, .03, .1, 0., .04, .002])
    base = search._signature(paths)
    for spacing in (gaps, np.zeros_like(gaps)):
        null, center = search._junction_measure(paths, starts, spacing)
        expected = defaultdict(float)
        expected[base] = 6*sum(spacing)
        got = {base: null}
        for i, j in combinations(range(4), 2):
            for t, length in enumerate(spacing):
                a, b = np.searchsorted(starts, [t, t+1], side="right")
                # Each within-bin gap contributes half to each edge.
                cuts = (a-1, a) if a == b else (a,)
                for cut in cuts:
                    key = search._signature(search._relabel(paths, cut, i, j))
                    expected[key] += length/len(cuts)
            diff = np.flatnonzero(paths[:, i] != paths[:, j])
            for a, b in zip(diff[:-1], diff[1:]):
                key = search._signature(search._relabel(paths, b, i, j))
                got[key] = center[b]-center[a]
        assert got.keys() == expected.keys()
        # Center differences and direct integration differ by roundoff.
        np.testing.assert_allclose([got[k] for k in expected], list(expected.values()), rtol=1e-9, atol=1e-10)

