"""Independent checks of regional depth evidence and the allele-count mixture."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
from scipy.stats import binom

from haploom.emissions import ReadFit, ReadLaw, emissions
from haploom.quality_store import read_assessment, write_assessment
from haploom.records import observation_reader, observation_writer
from haploom.site_quality import TailFit, _copy_weights, _tail
from tests.haploom.test_quality_store import _fixture


def test_total_depth_separates_context_from_exclusion():
    # 200 ordinary tail candidates make the 1% bound less stringent than
    # one expected clean rejection. 3.2 has about 1.37 clean hits per 1,000.
    values = np.zeros(1000)
    values[25:225] = 3.2
    values[400:410] = -6.
    flags, fit = _tail(values, two_sided=True, center=0., width=1., total_depth=True)
    assert_array_equal(np.flatnonzero(flags), np.arange(400, 410))
    # Probabilities can differ by rounding, far below one expected hit.
    assert_allclose([fit.context_cut, fit.cut, fit.expected_clean],
                    [3.2, 6., 2000*ndtr(-6.)], rtol=1e-8, atol=1e-10)
    assert fit.expected_clean < 1.
    weight = _copy_weights(values, fit)
    assert weight[100] > .9
    assert not weight[401]  # A low-depth run never supplies high-depth votes.


def test_pooled_excess_matches_direct_integration_including_edges_and_missing_depth():
    # Gauss-Chebyshev nodes integrate the degree-14 binomial exactly under
    # the arcsine law. Omit the focal observation and unexposed neighbours.
    z = np.zeros(256)
    z[[0, 1, 2, 5, 10, 46, 47, 161, 201, 253, 254]] = 4.
    # Missing marker 100 lies in the quiet background, away from all highs.
    z[[3, 48, 50, 100, 252]] = np.nan
    tail = TailFit(251, center=0., scale=1., context_cut=3.)
    oracle = []
    q = np.sin((np.arange(32)+.5)*np.pi/64.)**2
    isolated = [x for i, x in enumerate(z) if np.isfinite(x)
                and np.sum(z[max(0, i-7):i+8] >= 3.) == int(x >= 3.)]
    p = max(ndtr(-3.), (sum(x >= 3. for x in isolated)+.5)/(len(isolated)+1))
    for i in range(len(z)):
        region = z[max(0, i-7):i+8]
        count = np.sum(region >= 3.) - int(z[i] >= 3.)
        total = np.isfinite(region).sum() - int(np.isfinite(z[i]))
        w = q+(1-q)*p
        clean = p**count * (1-p)**(total-count)
        marginal = np.mean(w**count * (1-w)**(total-count))
        none = clean*np.mean((1-q)**total)
        oracle.append((clean, marginal, marginal-none))
    clean, marginal, nonempty = np.transpose(oracle)
    opt = minimize_scalar(lambda f: -np.log((1-f)*clean+f*marginal).sum(),
                          bounds=(0., 1.), method="bounded")
    expected = opt.x*nonempty/((1-opt.x)*clean+opt.x*marginal)
    observed = _copy_weights(z, tail)
    # The bounded scalar search terminates within a few parts per million.
    assert_allclose(observed, expected, rtol=2e-5, atol=1e-5)
    assert_allclose(observed, _copy_weights(z[::-1], tail)[::-1], rtol=1e-8, atol=1e-9)
    assert not observed[161]
    assert _copy_weights(-np.abs(z), tail) is None


def test_only_a_local_concentration_of_depth_spikes_changes_ordinary_read_support():
    # A 5% chromosome-wide frequency of high sites, arranged differently
    # at the same depth. A lone extreme used to change 14 nearby sites.
    signal = np.zeros(2400)
    signal[10::20] = 12.
    flags, fit = _tail(signal, two_sided=True, center=0., width=1., total_depth=True)
    assert flags.sum() == 120
    assert _copy_weights(signal, fit) is None
    # Scattered extremes can still include nearby pairs by chance. Across
    # many random placements most ordinary sites should keep full weight.
    rng = np.random.default_rng(87519)
    ordinary = affected = 0
    for _ in range(16):
        shuffled = rng.permutation(signal)
        clean = shuffled < fit.context_cut
        ordinary += np.count_nonzero(clean)
        weight = _copy_weights(shuffled, fit)
        if weight is not None:
            affected += np.count_nonzero(weight[clean] > .5)
    assert affected < .01 * ordinary
    clustered = np.sort(signal)
    weights = _copy_weights(clustered, fit)
    assert weights[-1] > .99
    assert not weights[60]


def test_depth_warning_survives_when_no_removal_can_meet_the_clean_loss_limit():
    signal = np.zeros(1000)
    signal[200:400] = 3.2
    flags, fit = _tail(signal, two_sided=True, center=0., width=1., total_depth=True)
    assert not flags.any() and fit.cut is None and fit.context_cut is not None
    assert fit.reason == "depth tail exceeds clean-loss budget"
    assert _copy_weights(signal, fit)[301] > .9


def test_signed_third_copy_agrees_with_explicit_read_origin():
    # Enumerate which homologue supplied one read. The remaining reads
    # are iid conditional on the extra allele. Include both endpoints.
    d, e = 12, .02
    a = np.arange(d+1)
    ad = np.stack((d-a, a), axis=1)[None].astype(np.int32)
    weight = np.linspace(0., 1., len(a))
    skew = np.empty_like(ad[..., 0], float)
    gl, seen = emissions(ad, independent=True, skew_out=skew, extra_weight=weight)
    assert seen.all()
    raw = np.zeros((len(a), 3))
    for dosage in range(3):
        for extra, prob in ((None, 1-weight), (0, .5*weight), (1, .5*weight)):
            p = dosage/2 if extra is None else (dosage+extra)/3
            raw[:, dosage] += prob*binom.pmf(a, d, e+(1-2*e)*p)
    target = np.log(raw)
    # Independent binomial formulas have different summation order.
    assert_allclose(gl[0], target-target.max(1, keepdims=True), atol=1e-9, rtol=1e-9)
    for bit in (0, 1):
        likelihood = np.zeros(len(a))
        for extra, prob in ((None, 1-weight), (0, .5*weight), (1, .5*weight)):
            p = .5 if extra is None else e+(1-2*e)*(1+extra)/3
            first = bit if extra is None else (2*bit+extra)/3
            first = e+(1-2*e)*first
            likelihood += prob*((1-first)*binom.pmf(a, d-1, p)+first*binom.pmf(a-1, d-1, p))
        assert_allclose(1+(1-2*bit)*skew[0], likelihood/raw[:, 1], atol=1e-9, rtol=1e-9)


def test_third_copy_preserves_missingness_read_dispersion_and_label_symmetry():
    law = ReadLaw("sample", np.array([.008, .024]), np.array([.32, .41]), .037, np.array([.6, .7]))
    fit = ReadFit((law,), np.ones(1), np.ones(1), {})
    ad = np.array([[[0, 2], [8, 1], [9, 4000], [1, -1]], [[2, 5], [2, 0], [11, 4], [0, 0]]], np.int32)
    w = np.array([1., .7, 0., .48])
    skew, rev = (np.empty(ad.shape[:2]) for _ in range(2))
    a, mask = emissions(ad, fit, extra_weight=w, independent=True, skew_out=skew)
    b, _ = emissions(ad[:, :, ::-1], fit, extra_weight=w, independent=True, skew_out=rev)
    assert np.isfinite(a).all() and np.all(abs(skew) <= 1.+1e-9)
    assert not mask[:, -1].any()
    assert_allclose(a[~mask], 0., atol=1e-9)
    assert_allclose(a, b[..., ::-1], rtol=1e-8, atol=1e-8)
    assert_allclose(skew, -rev, rtol=1e-8, atol=1e-8)
    # The nuisance sign uses only the rest of the observed cohort.
    shared, _ = emissions(ad, fit, extra_weight=w)
    opposite, _ = emissions(ad[:, :, ::-1], fit, extra_weight=w)
    assert_allclose(shared, opposite[..., ::-1], rtol=1e-8, atol=1e-8)
    for bad in ([-.01, 0., 0., 1.], [1.1]*4, [np.nan]*4, [.3]):
        with pytest.raises(ValueError, match="weight"):
            emissions(ad, fit, extra_weight=bad)


def test_copy_weight_follows_original_indices_after_reopen(tmp_path):
    block, a = _fixture(True)
    weight = np.array([0., .1, .2, .5, 1.])
    current = replace(a, sites=replace(a.sites, extra_weight=weight))
    src, file = tmp_path/"ad", tmp_path/"quality"
    with observation_writer(src, a.input_id) as writer:
        writer.append(block)
        writer.finish()
    write_assessment(file, "assay", current)
    saved = read_assessment(file, "assay")
    # The vector is copied verbatim by the checkpoint codec.
    assert_array_equal(saved.sites.extra_weight, weight)
    at = np.array([3, 1, 3, 0])
    with observation_reader(src, a.input_id) as reader:
        view = saved.gather(reader, at, ordered=True)
        all_sites = saved.tile(reader, 0, len(saved.kept), ordered=True)
    ix = saved.kept[at]
    assert_array_equal(view.original, ix)
    gl, _ = emissions(view.ad, saved.fit, independent=True, coding=view.coding, extra_weight=weight[ix])
    assert_allclose(view.log_likelihoods, gl, atol=1e-8, rtol=1e-8)
    for key in ("log_likelihoods", "founder", "background", "heterozygote_skew"):
        assert_allclose(getattr(view, key), getattr(all_sites, key)[:, at], atol=1e-8, rtol=1e-8)
    prediction = saved.predict(view.ad, coding=view.coding, original=view.original)
    full = saved.predict(all_sites.ad, coding=all_sites.coding, original=all_sites.original)
    assert_allclose(prediction, full[:, at], atol=1e-8, rtol=1e-8)


def test_worker_packet_keeps_signed_read_laws_and_releases_the_reader(tmp_path):
    from pickle import dumps, loads

    block, fit = _fixture(True)
    block = replace(block, ref="ATACA", alt="TATAG")
    # The same allele pair has a different direction when a different
    # stretch is omitted. Repeated and reversed markers must keep both.
    models = tuple(replace(m, direction=np.linspace(-2., 2., 24)) for m in fit.fit.models)
    readings = replace(fit.fit, models=models,
                       diagnostics=dict(fold_bp=15, origin_bp=0, held_starts=[2, 17, 42]))
    fit = replace(fit, fit=readings, sites=replace(fit.sites, extra_weight=np.linspace(0., 1., 5)))
    path = tmp_path/"counts"
    with observation_writer(path, fit.input_id) as w:
        w.append(block)
        w.finish()
    at = np.array([3, 1, 3, 0, 2])
    with observation_reader(path, fit.input_id) as reader:
        direct = fit.gather(reader, at, ordered=True)
        packet = fit._read(reader, fit.kept[at]).compact()
    assert not packet.fit.diagnostics and not hasattr(packet.fit, "_held")
    assert all(len(m.direction) == len(at) for m in packet.fit.models)
    restored = loads(dumps(packet)).emit(ordered=True)
    assert_array_equal(restored.original, direct.original)
    assert_array_equal(restored.observed, direct.observed)
    assert_array_equal(restored.coding < 0, direct.coding < 0)
    assert (restored.coding < 0).any() and (restored.coding > 0).any()
    for name in ("log_likelihoods", "founder", "background", "heterozygote_skew"):
        # Repacking can change vector layout, far below the fitted resolution.
        assert_allclose(getattr(restored, name), getattr(direct, name), atol=1e-9, rtol=1e-8)
