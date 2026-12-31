"""Independent probability checks for suppression, count competition and marker yield."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from haploom.dosages import cohort
from haploom.local import LocalBlock, discover
from haploom.local_copy import copying
from haploom.local_search import _loss_layout, _loss_odds, _score


def test_interval_enclosure_with_partial_reads_and_reflection():
    from haploom import local
    from haploom.local_search import _intervals

    rng = np.random.default_rng(2490459)
    for width in (1, 5, 14, 25):
        # Directly enumerate inclusive footprints, with a second
        # peak at mate distance, mixed missingness and low exposure.
        n = 6
        bp = rng.integers(1, 21, width).cumsum()
        shared = rng.choice([0., .2, .8, 1.], size=(n, 6))
        edges = np.array([3, 8, 12, 20, 42, 66])
        d = rng.integers(-1, 4, size=(n, width))
        seen = d > 0
        g = np.where(seen, rng.normal(size=d.shape), 0.)
        evidence = rng.normal(size=width)
        matrix = np.column_stack((shared, np.zeros(n)))[:, np.searchsorted(edges, abs(bp[:, None]-bp))]
        matrix[:, np.arange(width), np.arange(width)] = 0.
        present = np.ones((2, width)) * (width*(width+1)//2)*(n+1)
        cover = np.zeros_like(present)
        for start in range(width):
            for stop in range(start+1, width+1):
                region = slice(start, stop)
                overlap = (matrix[:, region, region]*seen[:, None, region]).sum(2)
                allele = np.exp((g[:, region]/(1.+overlap)).sum())
                physical = allele*np.exp(evidence[region].sum())
                price = np.array([allele, .5*(allele+physical)])
                present += price[:, None]
                cover[:, region] += price[:, None]
        truth = np.max(cover/present, axis=0)
        risk = []
        for step in (1, -1):
            y = d[:, ::step]
            empty = np.zeros((n, width, 3))
            axis = bp if step == 1 else bp[-1]-bp[::-1]
            b = LocalBlock(empty, empty, y > 0, np.zeros(width-1), depth=y,
                           molecules=local._Molecules(axis, edges, shared))
            geo = b.loss_geometry
            terms = g[:, ::step]
            linked = None
            if geo[-1].size:
                terms = geo[-1]*terms
                linked = terms[None]
            log = _intervals(terms.sum(0)[None], n+1, evidence[::step].copy()[None], geo, linked)
            risk.append(np.exp(log[0, ::step]))
        # The upper bound must cover explicit enumeration. Summation
        # order can reverse without changing the event measure.
        assert np.all(risk[0] >= truth-1.e-9)
        np.testing.assert_allclose(*risk, rtol=1.e-8, atol=1.e-9)


@pytest.mark.parametrize("sharing,loss", [(0., True), (.2, True), (.9, True), (.2, False)])
def test_shared_reads_cannot_hide_a_single_distinguishing_loss(sharing, loss):
    from haploom.emissions import emissions

    size, marker = 24, 12
    truth = np.random.default_rng(775313).integers(2, size=(3, size), dtype=np.int8)
    truth[:, marker] = [1, 0, 1]
    ids = np.array([[0, 1]]*10 + [[0, 2]]*3 + [[1, 1], [2, 2]]*4)
    n = len(ids)
    depth = np.full((n, size), 12)
    alt = truth[ids].sum(axis=1)*6
    if loss:
        depth[:13, marker] = 6
        alt[:13, marker] = 6*truth[ids[:13, 1], marker]
    ad = np.stack((depth-alt, alt), axis=2).astype(np.int32)
    skew = np.empty_like(alt, float)
    gl, seen = emissions(ad, independent=True, skew_out=skew)
    bg = cohort(gl, seen, leave_one_out=True)[1]
    law = SimpleNamespace(upper_bp=np.array([1000]), weights=np.full((n, 1), sharing),
                          reach_bp=np.full(n, 1000), dispersion=np.ones(n))
    fit = discover(gl, bg, seen, np.zeros(size-1), np.ones(size, bool), np.ones(size),
                   depth=depth, bp=10*np.arange(size)+1, outlier=.002, swapped=np.zeros(size, bool),
                   heterozygote_skew=skew, sharing=law).blocks[0].selected
    flank = np.arange(size) != marker
    lead = fit.search.candidates[0]
    i, = np.flatnonzero((lead.panel[:, flank] == truth[0, flank]).all(axis=1))
    assert fit.tied == 1 and len(lead.panel) == 3
    assert fit.calls[i, marker] == (-1 if loss else 1)
    assert bool(lead.loss_ambiguous[i, marker]) is loss


def test_block_and_single_library_lag_weights_use_the_same_physical_pairs():
    from haploom import read_dependence as dependence

    # Irregular marker spacing, exact bin boundaries, empty lag bins
    # and a nonmonotone mate lobe. Reverse bp and mask together.
    bp = np.array([1, 21, 31, 41, 46, 136, 137, 316, 326, 491])
    upper = np.array([5, 20, 35, 40, 90, 180, 400])
    rng = np.random.default_rng(1076)
    measured = rng.random((35, len(bp))) < .7
    weights = rng.choice([0., .17, .36, .91], size=(35, len(upper)))
    measured[0] = False
    weights[1] = 0.
    for axis, seen in ((bp, measured), (bp[-1]-bp[::-1], measured[:, ::-1])):
        got = dependence.group_exposure(seen, axis, upper, weights)[-1]
        expected = np.ones_like(got)
        for n, mask in enumerate(seen):
            expected[n, mask] = dependence.neighbor_weights(axis[mask], upper, weights[n])
        np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-10)
    independent = dependence.group_exposure(measured, bp, upper, np.zeros_like(weights))[-1]
    np.testing.assert_allclose(independent, 1., rtol=1e-9, atol=1e-10)


def _read_block(ad, gap):
    d = ad.sum(axis=2)
    seen = d > 0
    p = np.array([.01, .5, .99])
    gl = ad[..., :1] * np.log1p(-p) + ad[..., 1:] * np.log(p)
    _, background = cohort(gl, seen, leave_one_out=True)
    return LocalBlock(gl, background, seen, np.full(ad.shape[1]-1, gap), depth=d)


@pytest.mark.parametrize("dispersion", [1., 3.])
def test_more_markers_on_the_same_molecules_do_not_multiply_the_depth_score(dispersion):
    from haploom import local

    coarse = None
    for m in (1, 5, 100):
        # Two independent windows, with the same molecules shared by
        # all m markers within each window. The two carriers have eight
        # molecules in the first window and twelve in the other.
        d = np.full((20, 2*m), 10)
        d[:2, :m], d[:2, m:] = 8, 12
        bp = np.r_[1+np.arange(m), 5001+np.arange(m)]
        sharing = SimpleNamespace(upper_bp=np.array([500, 10000]), weights=np.tile([1., 0.], (20, 1)),
                                  reach_bp=np.full(20, 500), dispersion=np.full(20, dispersion))
        block = _read_block(np.stack([d, np.zeros_like(d)], axis=2), 0.)
        linked = local._projected(block, d, bp, None, sharing).block
        y, mean, margins = linked.coverage
        # The technical likelihood sees one observation per cluster.
        # Variation in total coverage belongs only to the yield model.
        test = np.zeros((2, 2*m), np.int8)
        test[1, :m] = 1
        detail = copying(linked, test, [.45, .55], .01, details=True, separation=True)
        reduced = detail.loss.sum(axis=0).T / m
        np.testing.assert_allclose(detail.row_loss, reduced, rtol=1e-8, atol=1e-9)
        # Variance per measured depth is dispersion times Poisson.
        np.testing.assert_allclose(y.sum(axis=1), 20./dispersion, rtol=1e-9, atol=1e-10)
        keep = np.ones((2, *d.shape))
        keep[1, :2] = .5
        rows = np.zeros((2, 2*m), np.int8)
        rows[1, :m] = 1
        score = _loss_odds(rows, np.zeros_like(rows, float), y, mean, keep, margins)[0][1, 0]
        if coarse is None:
            coarse = score
        # Allow summation order drift well below an inference decision.
        np.testing.assert_allclose(score, coarse, rtol=1e-8, atol=1e-9)
        assert 0. < score < .3


@pytest.mark.parametrize("one", [0, 1])
def test_low_density_partner_does_not_eliminate_an_established_row(one):
    # Twenty observations each of x/i and x/j. The scarce library
    # has only seven observations. It sees the final allele just once.
    ad = np.zeros((41, 61, 2), np.int32)
    ad[:40, :-1] = 1, 1
    ad[:20, -1] = 10, 0
    ad[20:40, -1] = 5, 5
    ad[40, :3] = 1, 0
    ad[40, 3:6] = 0, 1
    ad[40, -1] = 1-one, one
    block = _read_block(ad, 0.)
    panel = np.vstack([np.zeros(61), np.ones((2, 61))]).astype(np.int8)
    panel[1, -1] = 0
    for b in (block, replace(block, depth=None)):
        fit = _score(b, panel, .5/41, None, "three")
        simpler = _score(b, panel[[0, 2]], .5/41, None, "two")
        assert fit.distinguishable and fit.objective > simpler.intact + 60.


def test_one_distinguishing_site_keeps_one_observation_per_library():
    from haploom.local_search import _contrast

    # Row 0 has one molecule shared by the entire block. In row 1
    # only two sites are observed, each on an independent molecule.
    measured = np.array([[3., 3., 3., 3.], [0., 4., 5., 0.]])
    raw = np.array([[-2., -2., -2., -2.], [0., -5., 2., 0.]])
    sharing = SimpleNamespace(upper_bp=np.array([20]), weights=np.array([[1.], [0.]]),
                              reach_bp=np.array([20, 0]), dispersion=np.array([3., 3.]))
    data = _read_block(np.stack([measured, np.zeros_like(measured)], axis=2), 0.)
    from haploom import local
    geo = local._projected(data, measured, np.arange(4), None, sharing).block.loss_geometry
    terms = geo[-1]*raw
    for sites, expected in (([0], -2.), ([1], -7.), ([1, 2], -5.), ([0, 1, 2, 3], -5.)):
        result = _contrast(np.array(sites), terms.sum(0)[None], *_loss_layout(geo, terms[None]), 0, 0)[0]
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("dispersion", [1., 3.])
def test_loss_footprint_respects_two_molecules_and_partial_overlap(dispersion):
    from haploom import local
    from haploom.local_search import _contrast

    # Three distant read clusters. The middle cluster has a measured
    # zero. Check every possible comparison against a dense calculation.
    depth = np.array([[2, 2, 0, 4, 4, 5], [3, 4, 1, -1, 2, 3], [1, 0, 1, 1, 1, 1]])
    bp = np.array([1, 5, 201, 211, 220, 989])
    curve = np.array([[1., 1.], [.7, .3], [0., 0.]])
    upper = np.array([9, 20])
    law = SimpleNamespace(upper_bp=upper, weights=curve, reach_bp=np.full(3, 20),
                          dispersion=np.full(3, dispersion))
    g = np.zeros((*depth.shape, 3))
    base = LocalBlock(g, g, depth > 0, np.zeros(5))
    block = local._projected(base, depth, bp, None, law).block
    geo = block.loss_geometry
    raw = np.where(depth > 0, np.arange(depth.size).reshape(depth.shape)-12., 0.)
    terms = geo[-1]*raw
    for mask in range(1, 1 << len(bp)):
        sites = np.flatnonzero(mask & (1 << np.arange(len(bp))))
        exact = 0.
        for i in range(len(depth)):
            t = sites[depth[i, sites] > 0]
            d = abs(bp[t, None] - bp[t])
            mass = 1 + ((d > 0) & (d <= 9)).sum(1)*curve[i, 0] + ((d > 9) & (d <= 20)).sum(1)*curve[i, 1]
            exact += np.sum(raw[i, t]/mass)
        # The reductions add the same terms in different orders.
        pair = np.stack((terms, -2*terms))
        got = _contrast(sites, pair.sum(1), *_loss_layout(geo, pair), 0, 1)
        np.testing.assert_allclose(got, [exact, -2*exact], rtol=1e-9, atol=1e-9)


def test_unresolved_rows_cannot_earn_a_label_ordering_bonus():
    from itertools import combinations
    from math import lgamma
    from scipy.linalg import hadamard
    from haploom.local_search import _CohortPrior, _sequence_score

    # Exhaust the subsets independently of the production ordering.
    rng = np.random.default_rng(46151)
    for k in range(1, 8):
        mass = -rng.uniform(0., 5., k)
        odds = rng.normal(size=(k, 4))
        integrated = mass + np.logaddexp(0, -abs(odds)).sum(1)
        expected = min(lgamma(n+1)+sum(integrated[i] for i in indices)
                       for n in range(k+1) for indices in combinations(range(k), n))
        np.testing.assert_allclose(_sequence_score(mass, odds), expected, rtol=1e-8, atol=1e-9)

    words = (hadamard(16) > 0).astype(np.int8)
    h = np.vstack((words[1:5], 1-words[1:5]))
    a = np.repeat(h, 2, axis=0) * 6
    block = _read_block(np.stack((6-a, a), axis=2), 0.)
    prior = _CohortPrior(block)
    scores = [_score(block, np.vstack((h, words[12:12+j])), .5/len(a), prior, "test").objective
              for j in range(3)]
    assert scores[0] > scores[1] > scores[2]


def test_an_untransmitted_common_row_cannot_refund_other_rows():
    from haploom.local_search import _CohortPrior

    # The all-REF word has high prior mass in this rare-allele panel.
    # All libraries have observations from the eight original rows only.
    h = np.eye(8, dtype=np.int8)
    alt = 20*np.repeat(h, 2, axis=0)
    ad = np.stack([20-alt, alt], axis=-1)
    summaries = []
    for pad in (0, 4):
        block = _read_block(np.pad(ad, ((0, 0), (0, pad), (0, 0))), 0.)
        prior = _CohortPrior(block)
        observed = np.pad(h, ((0, 0), (0, pad)))
        extra = np.vstack((observed, np.zeros_like(observed[0])))
        first, more = [_score(block, words, .5/len(ad), prior, "common") for words in (observed, extra)]
        assert first.objective > more.objective
        summaries.append([first.intact, more.intact])
    # Neutral columns may move the order of arithmetic, not the evidence.
    np.testing.assert_allclose(summaries[0], summaries[1], rtol=1e-8, atol=1e-8)


def test_unobserved_bits_integrate_to_unit_mass_without_a_row_bonus():
    # The rows differ at observed homozygotes. Adding unobserved
    # columns costs neither row extra evidence and cannot earn a bonus.
    gap = []
    for width in (4, 44):
        ad = np.zeros((24, width, 2), np.int32)
        ad[:12, :4, 0] = 10
        ad[12:, :4, 1] = 10
        block = _read_block(ad, 0.)
        h = np.repeat(np.array([[0], [1]], np.int8), width, axis=1)
        solo = _score(block, h[:1], .01, None, "one")
        both = _score(block, h, .01, None, "two")
        assert both.distinguishable and both.objective > solo.objective
        gap.append(both.objective-solo.objective)
    # Much smaller than the cost of even one observed bit.
    np.testing.assert_allclose(gap[0], gap[1], atol=1e-8, rtol=1e-9)
    empty = _read_block(np.zeros((2, 4, 2), np.int32), 0.)
    h = np.array([[0, 0, 0, 0], [0, 1, 0, 1], [1, 1, 1, 1]], np.int8)
    fits = [_score(empty, h[:k], .01, None, "empty") for k in (1, 2, 3)]
    assert all(x.sequence_prior + x.sequence_adjustment <= 1.e-9 for x in fits)
    assert fits[0].objective > fits[1].objective > fits[2].objective


def _full_loss_check(panel, raw, y, mean, keep, margins, **kwargs):
    from unittest.mock import patch

    from haploom import local_search as search

    def every_pair(*args):
        return np.triu(np.ones((len(panel), len(panel)), bool), 1)

    args = panel, raw, y, mean, keep, margins
    score, depth, span = _loss_odds(*args, **kwargs)
    # Request the same exact pair kernel for all unordered pairs so
    # the direct likelihood oracle below still checks every entry.
    with patch.object(search, "_loss_pairs", every_pair):
        full, _, entire = _loss_odds(*args, **kwargs)
    skipped = np.isfinite(full) & ~np.isfinite(score)
    assert skipped.any()
    np.testing.assert_allclose(score[~skipped], full[~skipped], rtol=1e-8, atol=1e-9)
    maxima = []
    decisions = []
    for gain, broad in ((score, span), (full, entire)):
        paired = np.logaddexp(gain, gain.T) - np.log(2.)
        maxima.append(paired.max())
        opposed = (paired > search._ROUNDING) & (gain > search._ROUNDING)
        risk = search.WITHHOLD
        viable = gain >= np.log(risk/(1.-risk)) - search._ROUNDING
        decisions.append((opposed, viable, search._disputes(panel, viable, broad),
                          search._disputes(panel, opposed & opposed.T, broad)))
    # Compare the reported separation far below the margin of a call.
    np.testing.assert_allclose(*maxima, rtol=1e-8, atol=1e-9)
    for actual, expected in zip(*decisions, strict=True):
        np.testing.assert_array_equal(actual, expected)
    return full, depth


def test_loss_bounds_with_shared_reads_and_one_library_losing_all_exposure():
    from haploom import local

    rng = np.random.default_rng(2968)
    panel = rng.integers(2, size=(7, 32), dtype=np.int8)
    # Give the bound a strong nearby competitor as well as the
    # remote words. The library with zero survival is on row zero.
    panel[2] = panel[1]
    panel[2, 0] ^= 1
    depth = np.full((70, 32), 5)
    alt = depth*panel[np.arange(len(depth)) % len(panel)]
    block = _read_block(np.stack((depth-alt, alt), axis=2), .0001)
    sharing = SimpleNamespace(upper_bp=np.array([10, 1000]), weights=np.tile([.25, 0.], (70, 1)),
                              reach_bp=np.full(70, 10))
    b = local._projected(block, depth, np.arange(32)+1, None, sharing).block
    fit = copying(b, panel, np.full(7, 1/7), .01, details=True, separation=True)
    y, mean, margins = b.coverage
    keep = fit.retained_depth.copy()
    keep[0, 0] = 0.
    _full_loss_check(panel, fit.row_loss, y, mean, keep, margins, geometry=b.loss_geometry,
                     terms=fit.weighted_loss)


def test_erasure_retains_the_conditional_carrier_and_both_observed_margins():
    rng = np.random.default_rng(67003)
    panel = np.array([[0, 1, 0, 1, 0], [0, 0, 0, 0, 0], [1, 1, 1, 0, 0]], np.int8)
    ad = rng.poisson(1., (22, 5, 2)).astype(np.int32)
    block = _read_block(ad, .00015)
    detail = copying(block, panel, [.1, .3, .6], .08, details=True, separation=True)
    # A single intact posterior predicts exposure, including at
    # measured zero. Do not learn presence from survival a second time.
    assert np.any(detail.copies[block.depth == 0, :3] > 1.)
    expected = 1. - .5 * detail.copies[:, :, :3]
    # Well below a read, above rounding in either likelihood calculation.
    np.testing.assert_allclose(detail.retained_depth, expected.transpose(2, 0, 1), rtol=1e-8, atol=1e-9)

    # Remove observations before fitting the cohort and all copying
    # probabilities. Mark missing depth separately from a measured zero.
    ad[:4, 2] = 0
    block = _read_block(ad, .00015)
    depth = block.depth.copy()
    depth[:4, 2] = -1
    block = replace(block, depth=depth)
    detail = copying(block, panel, [.1, .3, .6], .08, details=True, separation=True)
    assert not block.observed[:4, 2].any()
    np.testing.assert_allclose(detail.loss[:4, 2], 0., atol=1.e-9)
    y, exposure, margins = block.coverage
    assert not exposure[:4, 2].any()
    reference = np.divide(exposure, exposure.sum(0), out=np.zeros_like(y), where=exposure.sum(0)>0)
    contrast = np.ascontiguousarray(detail.loss.sum(axis=0).T)
    result, localized = _full_loss_check(panel, contrast, y, exposure, detail.retained_depth, margins)
    # Localize with library exposure held fixed. Independently condition
    # each marker on the observed total, using dense probabilities.
    for i, p in enumerate(detail.retained_depth):
        event = exposure*p
        event /= event.sum(axis=0)
        site = np.zeros_like(y)
        site[y > 0] = y[y > 0]*np.log(event[y > 0]/reference[y > 0])
        np.testing.assert_allclose(localized[i], site.sum(0), rtol=1e-8, atol=1e-9)
    for i, j in np.ndindex(result.shape):
        if i == j:
            continue
        diff = np.flatnonzero(panel[i] != panel[j])
        alternatives = []
        for at in (diff, np.arange(diff[0], diff[-1]+1)):
            fit = exposure.copy()
            fit[:, at] *= detail.retained_depth[i][:, at]
            fit *= np.divide(y.sum(1), fit.sum(1), out=np.zeros(len(y)), where=fit.sum(1)>0)[:, None]
            fit = np.divide(fit, fit.sum(0), out=np.zeros_like(y), where=fit.sum(0)>0)
            alternate = (y[y>0]*np.log(fit[y>0]/reference[y>0])).sum()
            alternatives.append(np.exp(alternate + contrast[i, at].sum()))
        # Half the mass on a caller error, the other half shared across
        # physical extents. Compare far above summation-order variation.
        expected = np.log(.5*np.exp(contrast[i, diff].sum()) + .5*np.mean(alternatives))
        np.testing.assert_allclose(result[i, j], expected, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("target", [.1, .25])
@pytest.mark.parametrize("lost", [False, True])
def test_the_same_segregating_alleles_with_intact_or_reduced_coverage(target, lost):
    # The middle row can be carried only with the same partner. These
    # paired designs have the same dosage at every observed cell.
    rng = np.random.default_rng(800123)
    m = 80
    h = rng.integers(2, size=(3, m), dtype=np.int8)
    sites = np.arange(24, 36)
    h[1] = h[2]
    h[1, sites] ^= 1
    h[0, sites] = h[1, sites]
    pairs = np.repeat([[0, 1], [0, 2], [0, 0], [2, 2]], [20, 20, 13, 13], axis=0)
    depth = rng.poisson(10., (len(pairs), m))
    if lost:
        depth[:20, sites] = rng.binomial(depth[:20, sites], .5)
    alt = rng.binomial(depth, .01 + .49*h[pairs].sum(1))
    b = _read_block(np.stack((depth-alt, alt), axis=2), target*.0099/(m-1))
    result = discover(b.log_gl, b.background, b.observed, b.gaps, np.ones(m, bool), np.ones(m),
                      outlier=.002, depth=depth, bp=1+250*np.arange(m), target_cm=target)
    block, = result.blocks
    target_rows = h[[0, 2]] if lost else h
    assert sorted(map(tuple, block.selected.search.candidates[0].panel)) == sorted(map(tuple, target_rows))
