"""One designated read, using the original conditional law for the rest."""

from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import betabinom, binom

from haploom.emissions import ReadFit, ReadLaw, emissions
from haploom.evidence import Assessment
from haploom.site_quality import inactive_screen


def test_ordered_tile_conditions_on_one_base_then_integrates_sign_and_library():
    # Every possible count for D=1...8 and its reversed physical coding.
    d, a = np.array([(n, j) for n in range(1, 9) for j in range(n+1)]).T
    ad = np.stack((d-a, a), axis=1).astype(np.int32)
    ad = np.tile(np.vstack((ad, ad[:, ::-1])), (3, 1, 1))
    ref = np.repeat(["A", "C"], len(a))
    data = dict(ad=ad, ref=ref, alt=ref[::-1])

    def read(key, *, sites):
        return data[key][:, sites] if key == "ad" else data[key][sites]

    reader = SimpleNamespace(input_id="source", contig="x", samples=("a", "b", "c"), read=read)
    n = len(ref)
    bp = np.arange(1, n+1)
    # The omitted stretch has odds 3:1. The pooled fit would face the other way.
    odds = np.repeat(np.log([.25, 3.]), 6)
    biased = ReadLaw("biased", np.full(3, .02), np.full(3, .30), .2, np.full(3, .6), odds)
    fair = ReadLaw("fair", np.full(3, .04), np.full(3, .50), 0., np.full(3, .6))
    fit = ReadFit((biased, fair), np.array([.6, .4]), np.ones(2),
                  dict(fold_bp=n, held_starts=[1], origin_bp=1))
    clean = np.array([1., .35, 0.])
    assessment = Assessment("source", "x", reader.samples, bp, inactive_screen(n, enabled=False),
                            SimpleNamespace(clean_weight=clean), None, fit, np.arange(n),
                            np.diff(bp)*1e-8, np.diff(bp), np.tile(d >= 2, 2), np.tile(3*d, 2),
                            np.full(n, 3), np.zeros(n), np.full((n, 3), 1/3), np.full(n, -1),
                            np.zeros(n), np.zeros(n), np.full(n, ""))
    plain = assessment.tile(reader, 0, n)
    tile = assessment.tile(reader, 0, n, ordered=True)
    assert plain.heterozygote_skew is None
    assert_array_equal(tile.coding, np.repeat([7, -7], len(a)))
    # Analytic PMFs and log-domain mixtures agree far below one read's evidence.
    for field in ("log_likelihoods", "founder", "background"):
        assert_allclose(getattr(tile, field), getattr(plain, field), atol=1e-9, rtol=1e-9)

    # Explicitly sum the designated REF/ALT base and then the other D-1.
    # The beta concentration is 4. A tagged ALT increments its first shape.
    pair = np.zeros((2, len(a)))
    for p, weight, tag in ((.30, .75, [.02, .58]), (.70, .25, [.42, .98])):
        alt = betabinom.pmf(a-1, d-1, 4*p+1, 4*(1-p))
        ref = betabinom.pmf(a, d-1, 4*p, 4*(1-p)+1)
        tag = np.array(tag)[:, None]
        pair += .6*weight*((1-tag)*ref + tag*alt)
    tag = np.array([.04, .96])[:, None]
    pair += .4*((1-tag)*binom.pmf(a, d-1, .5) + tag*binom.pmf(a-1, d-1, .5))
    norm = pair.mean(axis=0)
    for error, weight in ((.02, .6), (.04, .4)):
        norm += weight*(binom.pmf(a, d, error) + binom.pmf(a, d, 1-error))
    w = clean[:, None]
    first, second = w*pair[:, None, :]/norm + (1-w)/3
    expected = (first-second)/(first+second)
    expected = np.hstack((expected, -expected))
    assert_allclose(tile.heterozygote_skew, expected, atol=1e-9, rtol=1e-9)
    indices = [n-2, 3, n-2, 0]
    sparse = assessment.gather(reader, indices, ordered=True)
    assert_allclose(sparse.heterozygote_skew, expected[:, indices], atol=1e-9, rtol=1e-9)


def test_origin_and_dispersed_counts_integrate_over_balance_and_additional_copy():
    # Integrate the tagged read and then the remaining D-1 reads using
    # ordinary beta-binomial PMFs. A tagged ALT increments the first
    # shape, a tagged REF the second. The two hidden signs are not fair.
    d, a = np.array([(i, j) for i in range(1, 10) for j in range(i+1)]).T
    ad = np.stack((d-a, a), axis=1).astype(np.int32)[None]
    extra = np.linspace(0., 1., len(a))
    models = tuple(ReadLaw("disp", np.array([e]), np.array([b]), rho, np.array([.6]),
                           np.array([np.log(3.)])) for e, b, rho in ((.01, .36, .2), (.04, .47, .1)))
    fit = ReadFit(models, np.array([.6, .4]), np.zeros(2), {})
    codings = np.where(np.arange(len(a))%2 == 0, 1, -1)
    skew = np.empty(ad.shape[:2])
    values, _ = emissions(ad, fit, coding=codings, independent=True, skew_out=skew,
                          extra_weight=extra)
    ordered = np.zeros((2, len(a)))
    homo = np.zeros_like(ordered)
    sign = np.where(codings > 0, .75, .25)
    for model, w in zip(models, fit.weights, strict=True):
        e, b = model.error[0], model.balance[0]
        strength = 1./model.dispersion - 1.
        # The designated role is the first or second target homologue.
        # A third copy supplies that read with probability one third.
        for z in (0, 1):
            p = e + (1.-2*e)*(1+z)/3.
            homo[z] += w*((1.-extra/2)*binom.pmf(a, d, e if z == 0 else 1.-e)
                          + extra/2*betabinom.pmf(a, d, p*strength, (1.-p)*strength))
            tagged = (e+(1.-2*e)*(2*np.arange(2)+z)/3.)[:, None]
            for prob, weight, tag in (
                (p, extra/2, tagged),
                (b, .5*(1.-extra)*sign, np.array([[e], [2*b-e]])),
                (1.-b, .5*(1.-extra)*(1.-sign), np.array([[1.-2*b+e], [1.-e]])),
            ):
                yes = betabinom.pmf(a-1, d-1, prob*strength+1., (1.-prob)*strength)
                no = betabinom.pmf(a, d-1, prob*strength, (1.-prob)*strength+1.)
                ordered += w*weight*(tag*yes + (1.-tag)*no)
    marginal = np.column_stack((homo[0], ordered.mean(axis=0), homo[1]))
    # The oracle sums probabilities, while the fitter works on log ratios.
    assert_allclose(values[0], np.log(marginal/marginal.max(1, keepdims=True)), atol=1e-9, rtol=1e-8)
    assert_allclose(skew[0], (ordered[0]-ordered[1])/ordered.sum(0), atol=1e-9, rtol=1e-8)


def test_deep_and_missing_counts_retain_finite_ordered_logs():
    hi = np.iinfo(np.int32).max
    ad = np.array([[[1, 0], [0, 1], [0, 0], [0, -1], [-1, 2], [-1, -1],
                    [hi, hi], [0, hi], [hi, 0], [12000, 4000]]], np.int32)
    skew = np.empty(ad.shape[:2])
    gl, _ = emissions(ad, independent=True, skew_out=skew)
    # At fair balance the signed fraction is (1-2e)(r-a)/D at every depth.
    assert_allclose(skew[0], [.96, -.96, 0., 0., 0., 0., 0., -.96, .96, .48], atol=1e-9, rtol=1e-9)
    assert np.isfinite(gl[..., 1] + np.log1p(-abs(skew))).all()
    # Neither model has a representable raw PMF in the deep mixed cells.
    law = ReadLaw("biased", np.array([.01]), np.array([.32]), .16, np.array([.5]), np.array([2.]))
    fair = ReadLaw("fair", np.array([.02]), np.array([.5]), 0., np.array([.5]))
    fit = ReadFit((law, fair), np.array([.5, .5]), np.ones(2), {})
    gl, seen = emissions(ad, fit, independent=True, coding=np.ones(ad.shape[1], int), skew_out=skew)
    assert np.isfinite(gl[..., 1] + np.log1p(-abs(skew))).all()
    assert_allclose(skew[~seen], 0., atol=1e-9, rtol=1e-9)
