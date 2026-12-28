"""Conditional marker discordance against independent beta integrals."""

from itertools import product
from math import comb, prod

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import beta

from haploom.path_calibration import _rates


def _close(observed, expected):
    # Allow numerical integration and incidence-fit error well below
    # the precision of any reported probability.
    np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=1e-9, equal_nan=False)


def _moments(x):
    """Sum all subsets of discordant libraries under the arcsine prior."""
    mass = first = 0.
    for changed in product((False, True), repeat=len(x)):
        k = sum(changed)
        clean = prod(v for v, drop in zip(x, changed) if not drop)
        term = clean * beta(k+.5, len(x)-k+.5) / np.pi
        mass += term
        first += term * (k+.5)/(len(x)+1)
    return mass, first


def _direct(x):
    # These examples have an interior maximum. Estimate incidence once
    # on the complete set. Only the per-library posterior omits a factor.
    clean = x.prod(axis=1)
    gain = np.array([_moments(row)[0] for row in x]) - clean
    incidence = brentq(lambda p: np.sum(gain/(clean+p*gain)), 0., 1.)
    expected = np.empty_like(x)
    for j, row in enumerate(x):
        for i in range(len(row)):
            rest = np.delete(row, i)
            mass, first = _moments(rest)
            expected[j, i] = incidence*first / ((1.-incidence)*rest.prod() + incidence*mass)
    return incidence, expected


def test_continuous_response_and_axis_reversal():
    x = np.array([[.08, .16, .12, .4], [9., 2.1, 3.7, 4.3], [1., 1., 1., 1.]])
    estimates = []
    for value in np.linspace(.12, .8, 5):
        x[0, 2] = value
        prior, expected = _direct(x)
        rate, actual = _rates(np.log(x))
        estimates.append(rate)
        _close(rate, prior)
        _close(actual, expected)
        reverse, flipped = _rates(np.log(x)[::-1, ::-1].copy())
        _close(reverse, prior)
        _close(flipped, expected[::-1, ::-1])
    # Improving the clean fit in one library continuously reduces
    # the fitted incidence, with no depth category or grid choice.
    assert np.all(np.diff(estimates) < 0.)
    # A library with no information contributes a unit factor at every site.
    padded, same = _rates(np.column_stack((np.log(x), np.zeros(len(x)))))
    _close(padded, prior)
    _close(same[:, :-1], expected)


def test_no_discordance_evidence():
    for log_x in (np.zeros((3, 7)), np.full((3, 7), np.log(2.))):
        rate, extra = _rates(log_x)
        _close(rate, 0.)
        _close(extra, np.zeros_like(log_x))


# The suppressed factor at either extreme is smaller than binary64 can
# represent. Its analytic limit gives an independent beta posterior.
_EXTREME = -2*np.log(np.finfo(np.float64).tiny)


@pytest.mark.parametrize("impossible", [-np.inf, -1e24])
def test_omitting_the_only_impossible_prediction(impossible):
    n = 11
    logs = np.zeros((2, n))
    logs[0, n//2] = impossible
    logs[1] = _EXTREME
    rate, extra = _rates(logs)
    # Site likelihoods are proportional to e and (1-e)**n. Integrating
    # the latter gives the central binomial coefficient divided by 4**n.
    mass = comb(2*n, n)/4**n
    prior = .5/(1-mass)
    _close(rate, prior)
    expected = np.full(n, .75)
    expected[n//2] = .5*prior
    _close(extra[0], expected)
    other = comb(2*n-2, n-1)/4**(n-1)
    _close(extra[1], prior*other/(1-prior+prior*other) * (.5/n))


def test_concentrated_posteriors_and_reflection():
    n = 10_000
    bad = np.arange(n) < n//3
    row = np.where(bad, -_EXTREME, _EXTREME)
    one = np.arange(n) == n//2
    logs = np.stack((row, -row, np.full(n, -np.inf), np.where(one, -np.inf, _EXTREME)))
    rate, extra = _rates(logs)
    _close(rate, 1.)
    # After omitting one sample the remaining n-1 Bernoulli outcomes
    # and the two half-counts give total beta shape n.
    _close(extra[0], (bad.sum()+.5-bad)/n)
    _close(extra[1], 1.-extra[0])
    _close(extra[2], 1.-.5/n)
    _close(extra[3], (1.5-one)/n)

def test_marker_prediction_marginalizes_aliases_and_the_unknown_partner():
    from haploom import chromosome, path_data
    from haploom.path_calibration import _forecast
    from haploom.read_dependence import _view

    rng = np.random.default_rng(52533)
    n, width = 5, 7
    q = rng.random((n, 5, 5))
    q /= q.sum(axis=(1, 2), keepdims=True)
    labels = [0, 1, 0, 2]
    p = rng.uniform(.05, .95, (3, width))
    h = rng.uniform(.5, .95, (2, width))
    group = np.broadcast_to([[0], [0], [1]], p.shape)
    fail = np.linspace(0., .9, width)
    row = chromosome._Selected((p > .5).astype(np.int8), p, h[[0, 0, 1]], group, fail)
    background = rng.dirichlet([2., 3., 5.], (n, width))
    likelihood = rng.uniform(.02, 2., (n, width, 3))
    likelihood /= (likelihood*background).sum(axis=-1, keepdims=True)
    seen = rng.random((n, width)) > .2
    actual = np.empty((width, n))
    _forecast(_view(np.log(likelihood), float), _view(background, float), _view(seen, bool),
              _view(q, float), _view(labels, np.int64), _view(np.arange(width), np.int64),
              *path_data.site_alleles(row), actual)

    # Enumerate a correlated orientation, three *physical* bits, one
    # possible redraw and two ordered carriers. A repeated name cannot
    # turn into a heterozygote even across two chromosome slots.
    expected = np.zeros_like(actual)
    for t in range(width):
        for signs in product((0, 1), repeat=2):
            polarity = np.array(signs)
            keep = prod(np.where(polarity, 1.-h[:, t], h[:, t]))
            choices = p[:, t]
            a = np.where(polarity[group[:, t]], 1.-choices, choices)
            for replace in range(-1, 3):
                mass = keep * (1.-fail[t] if replace < 0 else fail[t]/3)
                prob = a.copy()
                if replace >= 0:
                    prob[replace] = .5
                for bits in product((0, 1), repeat=3):
                    shared = np.array(bits)
                    weight = mass * prod(np.where(shared, prob, 1.-prob))
                    alt = background[:, t, 2]+.5*background[:, t, 1]
                    calls = likelihood[:, t]
                    for i, j in product(range(5), repeat=2):
                        present = [bits[labels[z]] for z in (i, j) if z < 4]
                        if len(present) == 2:
                            value = calls[:, sum(present)]
                        elif present:
                            value = (1.-alt)*calls[:, present[0]] + alt*calls[:, present[0]+1]
                        else:
                            value = np.ones(n)
                        expected[t] += weight*q[:, i, j]*value
    _close(actual, np.where(seen.T, np.log(expected), 0.))


def test_feedback_estimates_once_and_uses_one_ordered_observation_law():
    from haploom import chromosome, local, path_calibration, path_data, path_search

    n = 20
    sites = np.arange(12)
    dose = np.repeat(2*(np.arange(n)[:, None] % 2), len(sites), axis=1)
    dose[:, 5] = 2-dose[:, 5]
    gl = np.where(dose[:, :, None] == np.arange(3), 0., -8.)
    seen = np.ones_like(dose, bool)
    seen[-1, 5] = False
    background = np.broadcast_to([.25, .5, .25], gl.shape)
    skew = np.where(seen, .35, 0.)
    data = path_data.prepare_data(gl, background, seen, sites+1, depth=9*seen, outlier=.01,
                                  gaps=np.zeros(11), heterozygote_skew=skew)
    initial = data.log_ratio.copy()
    word = np.repeat(np.array([[0], [1]], np.int8), 4, axis=1)
    release = chromosome._Selected(word, .005+.99*word, np.ones((2, 4)), word, np.zeros(4))
    blocks = [local.LocalResult(a, a+4, sites[a:a+4], None, release) for a in range(0, 12, 4)]
    grid = path_search.prepare(data, blocks, np.zeros(12), .005, map)
    result, event = path_calibration.calibrate(data, blocks, grid, sites)
    assert 0. < event["incidence"] < 1.
    assert result.marker_rate[:-1, 5].min() > .75
    assert result.marker_rate[:, 4].max() < .05
    _close(data.log_ratio, initial)
    # The two independent redraw opportunities have one joint survival
    # probability. An outlier has no signed read preference.
    survive = (1.-data.outlier)*(1.-result.marker_rate)
    raw = np.exp(gl)
    cohort = (raw*background).sum(axis=-1, keepdims=True)
    mixture = survive[:, :, None]*raw + (1.-survive[:, :, None])*cohort
    expected = np.log(mixture/cohort)
    _close(result.log_ratio[seen], expected[seen])
    _close(result.log_ratio[~seen], 0.)
    _close(result.heterozygote_skew, skew*survive*raw[:, :, 1]/mixture[:, :, 1])
    for block in blocks:
        ix = block.indices
        # Local re-selection and chromosome scoring meet the same law.
        view = result.block(ix, map, None)
        mixed = local._mixed(view, result.outlier)
        _close(mixed.log_gl, np.log(mixture[:, ix]))
        _close(mixed.heterozygote_skew, result.heterozygote_skew[:, ix])


@pytest.mark.parametrize("outlier", [0., .015, 1.])
@pytest.mark.parametrize("ordered", [False, True])
def test_centered_redraw_has_the_same_two_orders_as_a_single_cohort_mixture(outlier, ordered):
    from haploom import local, path_data

    # The second cell rules out both heterozygote orders. The last is
    # neutral. Use an asymmetric cohort and both boundary probabilities.
    raw = np.array([[[1., .6, .05], [.2, 0., .8], [.04, .7, .3], [.2, .2, .2]]])
    prior = np.broadcast_to([.25, .55, .2], raw.shape)
    seen = np.ones(raw.shape[:2], bool)
    rates = np.array([[1., 0., .7, .05]])
    s = np.array([[.44, .6, -.31, 0.]]) if ordered else None
    with np.errstate(divide="ignore"):
        block = local.LocalBlock(np.log(raw), prior, seen, np.zeros(3), heterozygote_skew=s)
    ratio, skew = path_data.centered(block, outlier)
    result, tilt = local._redraw(ratio, 0., rates, np.broadcast_to(skew, seen.shape))
    weight = (1.-rates)*(1.-outlier)
    base = (prior*raw).sum(axis=-1)
    reference = (1.-weight[..., None])+weight[..., None]*raw/base[..., None]
    _close(np.exp(result), reference)
    for sign in (-1., 1.):
        ordered_het = raw[..., 1]*(1.+sign*s if ordered else 1.)
        _close(np.exp(result[..., 1])*(1.+sign*tilt), 1.-weight+weight*ordered_het/base)
    _close(tilt[:, 1], 0.)

