"""Folded read law, one-sided boundary slopes and the joint library update."""

from importlib import import_module
from itertools import product

import numpy as np
import pytest
from scipy.special import expit, logit

law = import_module("haploom.emissions")


def _ordered(count, p, rho):
    step = rho / (1.-rho)
    return np.prod(p + step*np.arange(count))


def _value(params, hist):
    # Sum independent products for both heterozygote signs and both
    # homozygotes. The omitted binomial coefficient has no derivative.
    h, e = expit(params[0]), .5*expit(params[1])
    q = .5-(.5-e)*np.sqrt(params[2])
    rho = params[3]
    result = .5*(np.log(h)+np.log1p(-h)+np.log(e)) + 24.5*np.log1p(-e)
    for y, x, n in zip(*hist, strict=True):
        hom = e**x*(1.-e)**y + (1.-e)**x*e**y
        het = (_ordered(x, q, rho)*_ordered(y, 1.-q, rho)
               + _ordered(y, q, rho)*_ordered(x, 1.-q, rho))/_ordered(x+y, 1., rho)
        result += n*np.log(((1.-h)*hom+h*het)*.5)
    return result


@pytest.mark.parametrize("squared", [0., .08, .97])
@pytest.mark.parametrize("rho", [0., .02, .6])
def test_gradient_of_folded_rising_products(squared, rho):
    p = np.array([logit(.37), logit(.038), squared, rho])
    h, e, c = np.array([.37]), np.array([.019]), np.array([np.sqrt(squared)])
    q = e + (.5-e)*(1.-c)
    r, a, count = np.array([1, 2, 3, 7, 14, 19]), np.array([0, 2, 0, 1, 14, 5]), np.arange(1, 7)
    ends = np.array([len(r)])
    terms = law._components(r, a, ends, e, q, rho, True)
    actual = law._reducer()(terms, r, a, ends, count, e, h, c, rho)[0, :5]
    hist = r, a, count
    ref = _value(p, hist)
    slopes = []
    for shift in np.eye(4):
        d = 2.e-6
        x = _value(p+d*shift, hist)
        y = _value(p+2*d*shift, hist)
        slopes.append((4.*(x-ref)-(y-ref))/(2.*d))
    # The reference differences two sums of logs one-sidedly at the
    # binomial and equal-balance boundaries. Its absolute noise is O(eps/d).
    np.testing.assert_allclose(actual, [ref, *slopes], rtol=2.e-6, atol=2.e-6)


@pytest.mark.parametrize("squared,rho", [(0., 0.), (.09, .04), (.4, .35)])
def test_logit_curvature_at_fixed_and_fitted_balance(squared, rho):
    # The two analytic directions are independent of how many
    # local coefficients are pooled across libraries in the solve.
    hist = np.array([1, 3, 4, 7, 21]), np.array([0, 0, 3, 6, 1]), np.arange(1, 6)
    r, a, count = hist
    ends = np.array([len(r)])
    point = np.array([[logit(.4), logit(.06), squared, rho]])
    axes = [0, 1, 2, 3] if squared else [0, 1]

    def score(x):
        h, e = expit(x[:, 0]), .5*expit(x[:, 1])
        c, rate = np.sqrt(x[:, 2]), x[0, 3]
        terms = law._components(r, a, ends, e, e+(.5-e)*(1.-c), rate, True)
        t = law._reducer()(terms, r, a, ends, count, e, h, c, rate)
        return t[:, 0], t[:, 1:5][:, axes], t[:, 5:]

    _, slope, fixed = score(point)
    actual = law._curvature(score, point, np.ones(4), axes, slope, fixed)
    num = []
    for k in axes:
        delta = 2.e-6*np.eye(4)[k]
        num.append((score(point-delta)[1][0]-score(point+delta)[1][0])/(4.e-6))
    # The two logit columns use the conditional mixture identity.
    # Columns involving the shape use a one-sided finite difference.
    np.testing.assert_allclose(actual[0], num, rtol=2.e-4, atol=6.e-4)


@pytest.mark.parametrize("step", [0., 1.e-12, .001, .05, 7.])
def test_balance_limit_across_and_beyond_the_prefix(step):
    for d in (0, 4, 12, law._PREFIX+1, 100_012):
        # The direct sum is independent of the bounded Stirling tail.
        expected = np.sum((.5 + np.arange(d)*step)**-2)
        np.testing.assert_allclose(law._squares(d, step), expected, rtol=1.e-8, atol=1.e-9)


@pytest.mark.parametrize("local", [1, 2, 3, 4])
def test_projected_step_matches_dense_system(local):
    rng = np.random.default_rng(345)
    n, q = 6, 4
    rows = rng.normal(size=(n, q, q))
    curvature = rows@rows.transpose(0, 2, 1) + np.eye(q)
    score = rng.normal(size=(n, q))
    fixed = np.zeros((n, q), bool)
    fixed[-1, 0] = True
    if local < q:
        fixed[:, -1] = True
    actual = law._direction_step(score, curvature, local, fixed, 0.)
    shared = np.arange(n*local, n*local+q-local)
    axis = np.column_stack((np.arange(n*local).reshape(n, local), np.tile(shared, (n, 1))))
    dim = n*local+q-local
    full = np.zeros((dim, dim))
    rhs = np.zeros(dim)
    for i, take in enumerate(axis):
        rhs[take] += score[i]
        full[np.ix_(take, take)] += curvature[i]
    blocked = axis[fixed]
    full[blocked] = full[:, blocked] = 0.
    full[blocked, blocked] = 1.
    rhs[blocked] = 0.
    # Equivalent elimination of well-conditioned small systems.
    np.testing.assert_allclose(actual, np.linalg.solve(full, rhs)[axis], rtol=1.e-8, atol=1.e-9)


@pytest.mark.parametrize("central", [49, 50])
def test_dispersion_can_escape_a_stationary_binomial_fit(central):
    # Four independent fitting / validation stretches with the same
    # histogram. At zero dispersion almost all 13/100 observations
    # are attributed to error and the one-sided derivative points out.
    minor = np.tile(np.repeat([0, 13, central], [400, 50, 50]), 4)
    ad = np.stack((100-minor, minor), axis=1)[None, :, :].astype(np.int32)
    fit = law.fit_reads(ad, np.arange(1, 2001))
    result = dict(zip(fit.diagnostics["models"], fit.diagnostics["unordered"], strict=True))
    baseline = sum(result["shared_binomial_fair"])
    assert sum(result["shared_beta_fair"]) > baseline + 2000.
    beta = next(m for m in fit.models if m.name == "shared_beta_fair")
    assert .15 < beta.dispersion < .4 and beta.error[0] < .001


def test_folded_fits_share_only_matching_successful_parameters(monkeypatch):
    original = law._candidate
    origins = {}

    def fitted(hist, initial, individual, spread, fair, **kwargs):
        name = law._model_name(individual, spread, fair)
        origins[name] = initial.name
        return original(hist, initial, individual, spread, fair, **kwargs)

    monkeypatch.setattr(law, "_candidate", fitted)
    rng = np.random.default_rng(337)
    ad = rng.poisson(3., (6, 600, 2)).astype(np.int32)
    fit = law.fit_reads(ad, np.arange(1, 601))
    assert not fit.diagnostics["failures"]
    for individual, fair in product((False, True), repeat=2):
        key = law._model_name(individual, True, fair)
        assert origins[key] == law._model_name(individual, False, fair)


def test_a_small_terminal_step_still_has_to_preserve_the_score():
    # Deliberately narrow smooth peak. The gradient and quadratic model
    # predict a negligible change at the origin, but the quartic makes
    # the proposed point worse even at the solver's target resolution.
    def score(z):
        x, y = z[0, :2]
        value = 1.e-4*x-.5*(x*x+y*y)-1.e12*x**4
        grad = np.array([[1.e-4-x-4.e12*x**3, -y]])
        return np.array([value]), grad, np.array([[-1.-12.e12*x*x, 0., -1.]])

    start = np.zeros((1, 4))
    answer, _ = law._maximize(score, start, -np.ones(4), np.ones(4), [0, 1], 2, 0.)
    assert score(answer)[0][0] >= -1.e-7


def test_read_calibration_skips_only_unneeded_ad_reads():
    rng = np.random.default_rng(8869)
    x = rng.poisson(2.2, (7, 1024, 2)).astype(np.int32)
    bp = np.arange(1024, dtype=np.int64)*5000+1
    letters = np.full(1024, b'A'), np.full(1024, b'T')
    expected = law.fit_reads(x, bp, alleles=letters)
    starts = []

    def slices():
        for at in range(0, len(bp), 100):
            ix = slice(at, at+100)
            yield ix, bp[ix]

    def mapper(f, jobs):
        work = []
        starts.append(work)
        for ix, *rows in jobs:
            work.append(ix.start)
            yield f((x[:, ix], *rows))

    got = law.fit_read_tiles(slices, len(x), alleles=letters, map_tiles=mapper, span=(bp[0], bp[-1]))
    assert starts == [list(range(0, 1024, 100)), [200, 300, 600, 700, 1000], [200, 300, 600, 700, 1000]]
    # Independent direct and reordered tile reductions on the same axis.
    assert got.diagnostics["models"] == expected.diagnostics["models"]
    np.testing.assert_allclose(got.weights, expected.weights, rtol=1.e-7, atol=1.e-8)
