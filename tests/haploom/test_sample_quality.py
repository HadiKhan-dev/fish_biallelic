"""Private-read QC using independent count PMFs and original marker coordinates."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize_scalar
from scipy.stats import betabinom, binom, norm

import haploom.sample_quality as sq

# Natural log scores and fractions. Tolerances cover reduction and CDF
# roundoff far below a single reportable count or unit of log evidence.
TOLERANCE = dict(atol=1e-8, rtol=1e-8)


def _cohort():
    rng = np.random.default_rng(87265)
    n, size, depth = 12, 1280, 60
    p = np.full((n, size), .003)
    p[1, :220] = .5
    p[2:4, 500:700] = .5
    p[4, 900:960] = rng.uniform(size=60)
    p[5, rng.random(size) < .28] = .09
    alt = rng.binomial(depth, p)
    ad = np.stack((depth-alt, alt), axis=-1).astype(np.int32)
    ad[:, 0] = 0
    ad[7, 5] = (-1, 100)
    passing = rng.random(size) > .015
    return ad, 3000*np.arange(size)+1, passing


def test_direct_partition_swap_and_order():
    ad, bp, passing = _cohort()
    original = ad.copy()
    params = dict(error=.004, balance=(.5, .5))
    direct = sq.sample_quality(ad, bp, passing, **params)
    assert_array_equal(ad, original)
    assert_array_equal(np.flatnonzero(direct.flagged), [5])
    assert direct.clean_weight[5] == 0  # saturated endpoint by construction
    assert 0.06 < direct.libraries[5].amplitude < .13
    assert direct.libraries[4].artefact_peak > direct.libraries[4].artefact_share
    assert any(s.sample == 2 and s.partner == 3 for s in direct.segments)
    assert any(s.sample == 1 and s.partner is None for s in direct.segments)
    perm = np.random.default_rng(3).permutation(len(ad))
    recoded = ad[perm]
    recoded[:, ::3] = recoded[:, ::3, ::-1]
    cuts = [0, 13, 147, 582, 700, len(bp)]
    pieces = [sq.private_sites(recoded[:, i:j], passing[i:j], error=params["error"])
              for i, j in zip(cuts[:-1], cuts[1:], strict=True)]
    sites = sq.merge_sites(pieces)
    fits = [sq.fit_library(row, bp, sites, row=i, **params) for i, row in enumerate(recoded)]
    split = sq.summarize_samples(fits, **params)
    assert_array_equal(split.flagged, direct.flagged[perm])
    assert_allclose(split.clean_weight, direct.clean_weight[perm], **TOLERANCE)
    for i, row in enumerate(perm):
        left, right = split.libraries[i], direct.libraries[row]
        assert (left.eligible, left.minor_cells, left.near_private, left.reason, left.related_capped,
                left.divergent_capped) == (right.eligible, right.minor_cells, right.near_private,
                                          right.reason, right.related_capped, right.divergent_capped)
        for field in ("score", "amplitude", "share", "error_fit", "related_limit", "divergent_limit"):
            a, b = getattr(left, field), getattr(right, field)
            if a is None:
                assert b is None
            else:
                assert_allclose(a, b, **TOLERANCE)
    def keys(tracks, translate):
        return sorted((translate[s.sample], -1 if s.partner is None else translate[s.partner],
                       s.start_bp, s.end_bp, s.cells, s.events) for s in tracks)
    assert keys(split.segments, perm) == keys(direct.segments, np.arange(len(ad)))


def test_carrier_mask_weighting_and_fragment_events():
    bp = np.array([10, 12, 50, 62, 80, 150, 210, 400, 480])
    ad = np.zeros((6, len(bp), 2), dtype=np.int32)
    ad[:, :, 0] = 40
    ad[:2, :5] = [20, 20]
    ad[0, 2] = [35, 5]
    ad[2, 5] = [10, -1]
    ad[2, 6] = [0, 0]
    ad[:, 7] = [20, 20]  # tied totals have no identifiable minority
    ad[:, 8] = [0, 40]  # a REF minority with zero occurrences
    passing = np.ones(len(bp), bool)
    params = dict(error=.004, balance=(.5, .5))
    sharing = SimpleNamespace(upper_bp=np.array([5, 100]), range_bp=np.full(6, 5),
                              weights=np.tile([.9, .25], (6, 1)))
    decision = sq.sample_quality(ad, bp, passing, sharing=sharing, **params)
    row = decision.libraries[0]
    assert (row.near_private, row.eligible, row.minor_cells) == (5, 3, 0)
    assert decision.libraries[2].observed == 7
    distance = abs(bp[[5,6,8], None]-bp[None, [5,6,8]])
    expected = np.sum(1/(1+.25*((distance > 0) & (distance <= 100)).sum(axis=0)))
    assert_allclose(row.effective_cells, expected, **TOLERANCE)
    region, = row.segments
    assert (region.partner, region.events, region.cells, region.start_bp, region.end_bp) == (1, 3, 5, 10, 80)
    assert_allclose([region.minor_fraction, region.partner_fraction], [85/200, .5], **TOLERANCE)


def test_unsupported_missing_and_no_information():
    ad = np.ones((4, 4, 2), np.int32)
    ad[:, :, 1] = -1
    ad[-1] = [12, 0]
    bp = np.arange(1, 5)
    passing = np.ones(4, bool)
    def apply(ad, error=.004, balance=(.49,.51)):
        result = sq.sample_quality(ad, bp, passing, error=error, balance=balance)
        assert not result.applied
        assert not result.flagged.any()
        assert_array_equal(result.clean_weight, 1.)  # identity by construction
        assert all(item.reason and item.amplitude is None for item in result.libraries)
    apply(ad)
    ad[:, :] = [1, 0]
    apply(ad)
    ad[:, :] = [120, 0]
    apply(ad, error=None, balance=None)
    apply(ad, error=.12, balance=(.4, .6))
    passing[:] = False
    apply(ad)


def test_zero_and_graded_influence_are_not_binary_flags():
    # Construct scores around the actual model's threshold to isolate the
    # reporting rule without pinning a simulated library at a rounding tie.
    row = sq.LibraryQuality(0, 40, 40, 7, 2, 27., .02, threshold=17.)
    rows = [replace(row, row=i, score=x) for i, x in enumerate([0., 16., 18., 40., None])]
    result = sq.summarize_samples(rows, error=.002, balance=(.45,.55))
    assert_array_equal(result.flagged, [False, False, True, True, False])
    assert result.clean_weight[1] > .5 > result.clean_weight[2] > 0
    assert_allclose(result.clean_weight[[0,3,4]], [1.,0.,1.], **TOLERANCE)


def test_count_profile_matches_direct_optimizer():
    d = np.array([30, 30, 48, 48, 70, 70])
    k = np.array([0, 3, 1, 7, 0, 4])
    r = np.array([0, 0, 1, 1, 1, 1])
    weight = np.array([50., 10., 16., 21., 22., 11.])
    local = np.array([.02, .08])
    u = local[r]
    baseline = (1-u)*(.99*binom.pmf(k,d,.005) + .01*betabinom.pmf(k,d,12,12)) + u/(d+1)
    null = sq._Null(.005, .01, local, baseline, 8, True)
    grid = np.array([.03,.05,.09,.16,.22])
    score, amplitude, share = sq._profile(d,k,r,weight,np.log(binom.pmf(k,d,.5))+d*np.log(2),null,grid)
    candidates = []
    for a in grid:
        other = (1-u)*binom.pmf(k,d,a)+u/(d+1)
        def objective(f, other=other):
            return -2*weight @ np.log(((1-f)*baseline+f*other)/baseline)
        peak = minimize_scalar(objective, method="bounded", bounds=(0,1), options={"xatol": 1e-9})
        candidates.append((-peak.fun, peak.x))
    assert_allclose(score, max(candidates)[0], **TOLERANCE)
    # A bounded scalar optimum has poorer precision in x than its score.
    assert_allclose(share, max(candidates)[1], atol=1e-6, rtol=1e-6)
    assert grid[0] <= amplitude <= grid[-1]


def test_conditional_error_fit_matches_explicit_class_probabilities():
    # Enumerate the three latent classes with their normalized count PMFs.
    # The weighted cells include zero minor observations and empty regions.
    d = np.array([5, 5, 6, 16, 16, 24, 24, 32])
    k = np.array([0, 1, 0, 0, 8, 0, 4, 18])
    region = np.array([0, 0, 0, 3, 3, 4, 4, 4], dtype=np.int8)
    count = np.array([100., 7.5, 20., 31., 5.5, 55., 6., 1.])
    log_choose = binom.logpmf(k, d, .5) + d*np.log(2)
    fitted = sq._fit_null(d, k, region, count, log_choose, 12, .02)
    artefact = np.full(16, .01)
    # Independent weighted median via half-observation units.
    values = np.repeat((k+.5)/(d+1.), (2*count).astype(int))
    error, het, last = min(.02, np.sort(values)[(len(values)-1)//2]), .01, -np.inf
    heterozygote = betabinom.pmf(k, d, 12, 12)
    for _step in range(1, 2049):
        u = artefact[region]
        mass = np.stack(((1-u)*(1-het)*binom.pmf(k, d, error),
                         (1-u)*het*heterozygote, u/(d+1)))
        likelihood = mass.sum(axis=0)
        value = np.log(likelihood) @ count + .5*np.log(artefact*(1-artefact)).sum()
        if abs(value-last) <= 1e-7:
            break
        last = value
        own, private, local = mass*(count/likelihood)
        error = min(.02, (own@k)/(own@d))
        het = private.sum()/(private+own).sum()
        artefact = ((.5+np.bincount(region, weights=local, minlength=16)) /
                    (1+np.bincount(region, weights=count, minlength=16)))
    assert fitted.converged and fitted.iterations == _step
    assert_allclose([fitted.error, fitted.heterozygote], [error, het], **TOLERANCE)
    assert_allclose(fitted.region, artefact, **TOLERANCE)
    assert_allclose(fitted.mass, likelihood, **TOLERANCE)

    # A fitted zero error still gives finite mass to k=0.
    zero = sq._fit_null(d, np.zeros_like(k), region, count, np.zeros_like(count), 12, .02)
    assert zero.converged and np.all(np.isfinite(zero.mass)) and np.all(zero.mass > 0.)
    assert_allclose(zero.error, 0., **TOLERANCE)


def test_detection_limits_include_absent_private_source_and_deep_counts():
    for shape in (3,12):
        k = np.arange(0, 129)
        expected = betabinom.cdf(k-1, 127, shape, shape)
        assert_allclose(sq._private_cdf(k, 127, shape), expected, **TOLERANCE)
    # No private carrier in any library. A same-population difference has
    # no predicted exposure, yet a fixed difference is still detectable.
    ad = np.zeros((3, 80, 2), np.int32)
    ad[:, :, 0] = 1000
    bp = np.arange(1,81)
    result = sq.sample_quality(ad,bp,np.ones(80,bool),error=.0001,balance=(.5,.5))
    for row in result.libraries:
        assert row.amplitude is None
        assert row.related_capped and not row.divergent_capped
        assert row.divergent_limit < row.related_limit
        assert row.eligible == len(bp)


def test_deep_clean_library_pooled_with_noisier_peers():
    sites = 1024
    rng = np.random.default_rng(4982)
    ad = np.empty((16, sites, 2), np.int32)
    ad[1:, :, 1] = rng.binomial(12, .05, (15, sites))
    ad[1:, :, 0] = 12-ad[1:, :, 1]
    ad[0, :, 1] = rng.binomial(2000, .001, sites)
    ad[0, :, 0] = 2000-ad[0, :, 1]
    mask = np.ones(sites, bool)
    panel = sq.private_sites(ad, mask, error=.05)
    row = sq.fit_library(ad[0], 1+100*np.arange(sites), panel, row=0, error=.05, balance=(.35,.65))
    # About two million independent reads at an error of one in 1000.
    # The broad tolerance separates sampling variation from the artefact fit.
    assert row.converged and row.artefact_share < .05 and row.score < row.threshold
    assert abs(row.error_fit-.001) < .0002


def test_intermediate_counts_are_not_private_heterozygotes_at_high_depth():
    # The beta-binomial tail of a heterozygote can beat a *fixed* 25%
    # alternative at 8% minor counts. The low model includes 8% too.
    counts = np.zeros((6, 40, 2), np.int32)
    counts[:, :, 0] = 1000
    counts[0, :10] = [920, 80]
    counts[1, 20:31] = [550, 450]
    decision = sq.sample_quality(counts, np.arange(1,41), np.ones(40,bool),
                                 error=.001, balance=(.5,.5))
    assert decision.libraries[0].near_private == 10
    assert not decision.libraries[0].segments
    segment, = decision.libraries[1].segments
    assert (segment.start_bp,segment.end_bp,segment.events) == (21,31,11)


def test_disjoint_controls_protect_raised_errors_without_hiding_diffuse_support():
    # A passing marker with an independent carrier is unavailable to the
    # private test. The libraries have one discrepant read about every
    # three 50-read controls, with carrier status rotating across rows.
    n, markers = 12, 1600
    k = np.zeros((n, markers), int)
    k[:, :800:3] = 1
    k[np.arange(800) % n, np.arange(800)] = 25
    k[0, 800::3] = 1
    k[1, 800::4] = 6
    ad = np.stack((50-k, k), axis=2).astype(np.int32)
    bp = 100*np.arange(markers)+1
    keep = np.ones(markers, bool)
    result = sq.sample_quality(ad, bp, keep, error=.002, balance=(.5,.5))
    # The one-read control rate is 1/150. The heterozygote is the carrier.
    assert result.libraries[0].control_reads > 0
    assert .005 < result.libraries[0].control_floor < .009
    assert not result.flagged[0]
    assert result.flagged[1]
    sections = (sq.private_sites(ad[:,sub],keep[sub],error=.002)
                for sub in (slice(0,671),slice(671,None)))
    merged = sq.merge_sites(sections)
    assert_allclose(merged.control_floor, result.libraries[0].control_floor, **TOLERANCE)
    # With each control site removed, a private observation cannot serve
    # as its own error control.
    retained = sq.private_sites(ad[:,800:], keep[800:], error=.002)
    assert retained.controls[1] == 0


def test_working_limits_against_full_count_enumeration():
    # All count classes are preserved for the one- and two-read cells.
    d = np.array([1, 1, 2, 2, 2])
    region = np.array([0, 0, 0, 1, 1])
    count = np.array([1100, 650, 1700, 580, 830.])
    grid = np.array([.02, .06, .12, .2])
    local = np.array([.02, .10])
    null = sq._Null(.01, .03, local, np.empty(0), 0, True)
    observed = sq._limits(d, region, count, null, grid, 12, .2, 13.)
    for j, c in enumerate((.2, 1.)):
        values = []
        for a in grid:
            evidence = 0.
            for depth, r, mass in zip(d, region, count, strict=True):
                support = np.arange(depth+1)
                clean = .97*binom.pmf(support,depth,.01)+.03*betabinom.pmf(support,depth,12,12)
                changed = (1-c)*clean+c*binom.pmf(support,depth,a)
                p = (1-local[r])*clean + local[r]/(depth+1)
                q = (1-local[r])*changed + local[r]/(depth+1)
                evidence += 2*mass*(q @ np.log(q/p))
            values.append(evidence)
        reached = np.flatnonzero(np.sqrt(values) >= np.sqrt(13)+norm.ppf(.8))
        assert observed[j+2] == (len(reached) == 0)
        amplitude = grid[reached[0] if len(reached) else -1]
        assert_allclose(observed[j], amplitude*(2-j), **TOLERANCE)
