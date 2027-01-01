"""Marker-level read reliability, independent exact likelihoods and physical exposure."""

from dataclasses import replace
from itertools import product
from math import pi

import numpy as np
import pytest
from scipy.special import beta

from haploom import evidence, site_quality
from haploom.emissions import ReadFit, ReadLaw
from haploom.observation_law import marker_incidence


def _close(x, y):
    # Well below read-count resolution, including the independent integrals.
    np.testing.assert_allclose(x, y, rtol=1.e-8, atol=1.e-9)


def _fit(n):
    law = ReadLaw("test", np.full(n, .02), np.full(n, .5), 0., np.full(n, .5))
    return ReadFit((law,), np.ones(1), np.zeros(1), {})


def _moments(clean, unknown):
    # Enumerate the damaged subsets. Conditional on one affected marker,
    # each subset contributes two beta integrals for mass and first moment.
    total = first = 0.
    for mask in product((False, True), repeat=len(clean)):
        weight = np.prod(np.where(mask, unknown, clean))
        a, b = .5+sum(mask), .5+len(mask)-sum(mask)
        total += weight*beta(a, b)/pi
        first += weight*beta(a+1, b)/pi
    return total, first


def test_unlinked_projection_skips_only_the_founder_adjustment(monkeypatch):
    n = 5
    calls = np.array([[6, 0], [4, 3], [5, 10], [2, 11], [0, 0]], np.int32)
    ad = np.repeat(calls[:, None, :], 2, axis=1)
    inputs = evidence._TileReads(np.arange(2), ad, np.ones(2, dtype=int),
                                 replace(_fit(n), marker_incidence=.35),
                                 np.array([1., 1., .2, .7, 1.]), None)
    full, basis = inputs.project(False)
    assert basis is not None

    def unexpected(*args, **kwargs):
        pytest.fail("a family request performed an unused marker integration")

    monkeypatch.setattr(evidence._MarkerBasis, "apply", unexpected)
    direct, basis = inputs.project(False, adjust=False)
    assert basis is None
    np.testing.assert_array_equal(full.observed, direct.observed)
    _close(full.log_likelihoods, direct.log_likelihoods)
    _close(full.background, direct.background)
    assert np.max(abs(direct.founder-full.founder)) > .01


def test_founder_response_against_exact_read_mixture():
    # One-column views can be contiguous in both orders. The observed
    # count ratio must survive the in-place integration over other rows.
    ad = np.array([[8, 0], [5, 4], [16, 4], [20, 5], [0, 8], [-1, 2], [0, 0]], np.int32)[:, None, :]
    n = len(ad)
    raw = _fit(n)
    fraction = .17
    unadjusted = np.empty((n, 1))
    gl, seen, _, _, prior, _ = evidence._laws(ad, raw, np.ones(n), exclude=True, skew_out=unadjusted)
    adjusted = np.empty_like(unadjusted)
    actual, mask, founder, pooled, q, _ = evidence._laws(ad, replace(raw, marker_incidence=fraction),
                                                 np.ones(n), exclude=True, skew_out=adjusted)
    np.testing.assert_array_equal(mask, seen)
    _close(actual, gl)
    _close(q, prior)
    ref, alt = np.where(seen, ad[..., 0], 0), np.where(seen, ad[..., 1], 0)
    p = np.array([.02, .5, .98])
    cells = p**alt * (1.-p)**ref
    clean = (cells*pooled[0]).sum(1)
    uncertain = beta(.5+ref[:, 0], .5+alt[:, 0])/pi
    factors = np.empty(1)
    evidence.site_support(ad, raw, np.ones(n), n, factors=factors)
    total, _ = _moments(clean, uncertain)
    _close(factors[0], np.log(total)-np.log(clean).sum())
    for i in range(n):
        keep = np.arange(n) != i
        z, first = _moments(clean[keep], uncertain[keep])
        rate = fraction*first/((1.-fraction)*clean[keep].prod() + fraction*z)
        predicted = (1.-rate)*cells[i] + rate*uncertain[i]
        _close(founder[i, 0]-founder[i, 0, 1], np.log(predicted/predicted[1]))
        _close(adjusted[i, 0], unadjusted[i, 0]*(1.-rate)*cells[i, 1]/predicted[1])


def test_chromosome_prevalence_survives_tiles_swaps_and_neutral_libraries():
    ad = np.array([[[20, 0], [16, 4], [2, 1], [20, 5]]]*12, np.int32)
    n, m = ad.shape[:2]
    ad[::2, 0] = [0, 20]
    fit = _fit(n)
    factors = np.empty(m)
    evidence.site_support(ad, fit, np.ones(n), n, factors=factors)
    incidence = marker_incidence(factors)
    assert 0. < incidence < 1.
    fit = replace(fit, marker_incidence=incidence)
    def emit(a, weights):
        skew = np.empty(a.shape[:2])
        v = evidence._laws(a, fit, weights, exclude=True, skew_out=skew)
        return v[2], skew
    whole, skew = emit(ad, np.ones(n))
    assert np.isfinite(whole).all()
    for j in range(m):
        reverse, signed = emit(ad[::-1, j:j+1, ::-1], np.ones(n))
        _close(reverse[::-1, :, ::-1], whole[:, j:j+1])
        _close(-signed[::-1], skew[:, j:j+1])
    no_weight = np.ones(n)
    no_weight[-1] = 0.
    missing = ad.copy()
    missing[-1] = -1
    held, _ = emit(missing, np.ones(n))
    ignored, _ = emit(ad, no_weight)
    _close(held[:-1], ignored[:-1])
    _close(np.ptp(ignored[-1], axis=1), 0.)


def test_balanced_one_read_has_no_evidence_for_discordance():
    n = 32
    reads = np.zeros((n, 1, 2), np.int32)
    reads[np.arange(n), 0, np.arange(n) % 2] = 1
    factors = np.empty(1)
    evidence.site_support(reads, _fit(n), np.ones(n), n, factors=factors)
    # The pooled dosage mixture and the free fraction both predict
    # each allele with probability 1/2, whatever the error incidence.
    _close(factors, [0.])


def test_clean_and_damaged_f2_share_the_same_calibration():
    rng = np.random.default_rng(39688)
    for n, depth, incidence in ((32, 1., 0.), (320, 1., 0.), (320, 11., .08)):
        m = 384
        truth = rng.binomial(2, .5, size=(n, m))
        total = rng.poisson(depth, size=truth.shape)
        bad = rng.random(m) < incidence
        affected = bad & (rng.random(truth.shape) < rng.beta(.5, .5, m))
        p = np.where(affected, rng.beta(.5, .5, truth.shape), .02+.48*truth)
        alt = rng.binomial(total, p)
        ad = np.stack((total-alt, alt), 2).astype(np.int32)
        factors = np.empty(m)
        evidence.site_support(ad, _fit(n), np.ones(n), n, factors=factors)
        fitted = marker_incidence(factors)
        if not bad.any():
            _close(fitted, 0.)
        else:
            # Affected markers with a tiny anomalous fraction can be
            # unidentifiable. Allow the sampling error of the planted rate.
            assert abs(fitted-bad.mean()) < .04
            assert np.median(factors[bad]) > 1. > np.median(factors[~bad])


def _packet(ad, clean):
    from haploom import local_stage

    n, width = ad.shape[:2]
    sites = np.arange(width)
    reads = evidence._TileReads(sites, ad, np.ones(width, dtype=int),
                                replace(_fit(n), marker_incidence=.2), clean, None)
    return local_stage._BlockReads(reads, np.full(width-1, .0001), 1+sites, None, map, None)


def test_low_weight_has_proportionate_influence_on_peer_marker_evidence():
    ad = np.array([[10, 0], [0, 10], [5, 5], [6, 4], [8, 2], [80, 20]], np.int32)[:, None, :]
    def estimate(w):
        packet = _packet(ad, np.r_[np.ones(5), w])
        x = packet.reads
        factors = np.empty(1)
        evidence.site_support(ad, x.fit, x.clean, x.clean.sum(), factors=factors)
        tile = packet.project().block
        return np.r_[factors, tile.log_gl[:-1].ravel(), tile.heterozygote_skew[:-1].ravel()]
    excluded, tiny, half, full = map(estimate, (0., 1.e-12, .5, 1.))
    _close(excluded, tiny)
    # The 80:20 counts are unlikely even under a heterozygote. Support
    # for the shared error process grows as their influence increases.
    assert excluded[0] < half[0] < full[0]
    assert np.max(np.abs(full[1:]-excluded[1:])) > .01


def test_pilot_training_reconstructs_marker_evidence_without_the_held_libraries():
    from haploom import local

    # Split by fixed physical depth. Only the allele counts differ.
    n, width = 16, 7
    depth = np.broadcast_to((12+np.arange(n))[:, None], (n, width)).copy()
    depth[:, 2] = 100
    train, held = local._holdout(depth, np.ones_like(depth, bool))
    dosage = (np.arange(n)[:, None] + np.arange(width)) % 3
    alt = (depth * dosage)//2
    alt[:, 2] = 2
    alt[train[0], 2] = 8
    first = np.stack([depth-alt, alt], 2).astype(np.int32)
    second = first.copy()
    second[held[0], 2] = [80, 20]
    def split(ad):
        data = _packet(ad, np.ones(n)).project()
        a, b, indices = local._split(data)
        np.testing.assert_array_equal(indices, held)
        return data.block, a, b
    full, before, left = split(first)
    changed, after, right = split(second)
    assert np.max(np.abs(full.log_gl[train]-changed.log_gl[train])) > .01
    for field in ("log_gl", "background", "heterozygote_skew"):
        _close(getattr(before, field), getattr(after, field))
        _close(getattr(left, field)[1:], getattr(right, field)[1:])
    assert np.max(np.abs(left.log_gl[0]-right.log_gl[0])) > .01


def test_sparse_depth_cluster_supplies_weights_without_censoring_the_chromosome():
    n, sites = 32, 512
    reads = np.zeros((n, sites, 2), np.int32)
    reads[..., 0] = 8
    reads[:, 210:242] *= 2
    totals, products = site_quality.survey(reads)
    stats = site_quality.site_statistics(reads, totals, site_quality.classification_error(products))
    fitted = site_quality.fit_sites(np.column_stack((stats, products)))
    assert not fitted.applied and fitted.kept.all() and not fitted.rule_bits.any()
    assert fitted.extra_weight[225] > .9
    _close(fitted.extra_weight[:190], 0.)
    off = site_quality.fit_sites(np.column_stack((stats, products)), enabled=False)
    assert off.extra_weight is None and off.kept.all()
    flat = stats.copy()
    flat[:, :2] = 0.
    assert site_quality.fit_sites(np.column_stack((flat, products))).extra_weight is None
