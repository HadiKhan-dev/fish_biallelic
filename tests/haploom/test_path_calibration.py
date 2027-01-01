"""Conditional marker discordance against independent beta integrals."""

from scipy.special import logit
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
    # The log prior contributes -1/(1-p) to the derivative.
    incidence = brentq(lambda p: (1.-p)*np.sum(gain/(clean+p*gain))-1., 0., 1.)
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


@pytest.mark.parametrize("first", [0., .25, .5, 1.])
def test_linked_marker_calibration_excludes_the_whole_measurement(first):
    from haploom.library_overlap import LibraryEvidence

    x = np.array([[.08, .16, .12, .4], [9., 2.1, 3.7, 4.3], [1., 1., 1., 1.]])
    # Splitting one likelihood power over two copies keeps its total
    # and the joint omission. The reference integrates all subsets.
    prior, expected = _direct(x)
    alias = np.array([0, 1, 2, 3, 1])
    weight = np.array([1., first, 1., 1., 1.-first])
    evidence = LibraryEvidence(np.arange(5), alias, weight, 3, 1, 1, 0.)
    incidence, actual = _rates(np.log(x[:, alias]).copy(order="C"), precision=evidence)
    _close(incidence, prior)
    _close(actual, expected[:, alias])


def test_no_discordance_evidence():
    # A tiny preference for erasure used to attenuate every library
    # by roughly one half even at one uninformative marker.
    for log_x in (np.zeros((3, 7)), np.full((3, 7), np.log(2.)), np.full((1, 20), -1.e-4)):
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
    prior = brentq(lambda p: (1.-2*p)*(1.-p*(1.-mass))-p*(1.-p)*(1.-mass), 0., 1.)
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
    # Four incompatible clean predictions and one clean pseudo-marker.
    _close(rate, .8)
    # After omitting one sample the remaining n-1 Bernoulli outcomes
    # and the two half-counts give total beta shape n.
    _close(extra[0], (bad.sum()+.5-bad)/n)
    _close(extra[1], 1.-extra[0])
    _close(extra[2], 1.-.5/n)
    expected = (1.5-one)/n
    # Omitting the only discordant library leaves n-1 concordant
    # observations and the clean point mass in the denominator.
    mass = np.exp(np.log(1.-.5/np.arange(1, n)).sum())
    expected[one] *= .8*mass/(.2+.8*mass)
    _close(extra[3], expected)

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
    row = chromosome._Selected((p > .5).astype(np.int8), logit(p), logit(h[[0, 0, 1]]), group, fail)
    background = rng.dirichlet([2., 3., 5.], (n, width))
    likelihood = rng.uniform(.02, 2., (n, width, 3))
    likelihood /= (likelihood*background).sum(axis=-1, keepdims=True)
    seen = rng.random((n, width)) > .2
    draw = rng.dirichlet(np.ones(5))
    prior = np.outer(draw, draw)
    actual, baseline = np.empty((width, n)), np.empty((n, width))
    _forecast(_view(np.log(likelihood), float), _view(background, float), _view(seen, bool),
              _view(q, float), _view(prior, float), _view(labels, np.int64), _view(np.arange(width), np.int64),
              *path_data.site_alleles(row), actual, baseline)

    # Enumerate a correlated orientation, three *physical* bits, one
    # possible redraw and two ordered carriers. A repeated name cannot
    # turn into a heterozygote even across two chromosome slots.
    linked, neutral = np.zeros_like(actual), np.zeros_like(actual)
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
                        linked[t] += weight*q[:, i, j]*value
                        neutral[t] += weight*prior[i, j]*value
    _close(actual, np.where(seen.T, np.log(linked/neutral), 0.))
    _close(baseline, np.where(seen, np.log(neutral.T), -np.inf))


@pytest.mark.parametrize("mass", [0., 1.e-12, 1.e-8, .005])
def test_changing_slots_on_a_single_ref_row_cannot_explain_alt_reads(mass):
    from haploom import chromosome, path_data
    from haploom.path_calibration import _forecast
    from haploom.read_dependence import _view

    a = .5*(1.-mass)
    prior = np.outer([a, a, mass], [a, a, mass])
    pair = np.stack((prior, prior, np.diag([0., 1., 0.])))
    # Move all named copies to slot 1, keeping both unknown margins.
    pair[1] = np.outer([0., 1.-mass, mass], [0., 1.-mass, mass])
    row = np.zeros((1, 1), np.int8)
    release = chromosome._Selected(row, logit(row.astype(float)), logit(np.ones_like(row)), row, np.zeros(1))
    bg = np.broadcast_to([.81, .18, .01], (3, 1, 3))
    raw = np.exp([-8., -4., 0.])
    cohort = bg[0, 0] @ raw
    gl = np.broadcast_to(np.log(raw/cohort), bg.shape)
    observed = np.ones((3, 1), bool)
    actual, baseline = np.empty((1, 3)), np.empty((3, 1))
    _forecast(_view(gl, float), _view(bg, float), _view(observed, bool), _view(pair, float),
              _view(prior, float), _view([0, 0], np.int64), _view([0], np.int64),
              *path_data.site_alleles(release), actual, baseline)

    # Only the chance of an unexplained copy can rescue the mismatch.
    one = .9*raw[0] + .1*raw[1]
    neutral = (1.-mass)**2*raw[0] + 2.*mass*(1.-mass)*one + mass**2*cohort
    _close(baseline, np.full((3, 1), np.log(neutral/cohort)))
    _close(actual, [[0., 0., np.log(raw[0]/neutral)]])


def test_normalized_erasure_matches_the_signed_stationary_draw():
    from haploom import chromosome, local, path_calibration, path_data, path_search

    # Four libraries and two alleles. One damaged observation in each
    # library makes incidence interior. Use an asymmetric cohort so a
    # stationary replacement cannot be mistaken for a cohort replacement.
    dose = np.repeat([[0], [0], [2], [2]], 12, axis=1)
    dose[:, 5] = 2-dose[:, 5]
    gl = np.where(dose[..., None] == np.arange(3), 0., -8.)
    observed = np.ones_like(dose, bool)
    bg = np.broadcast_to([.5, .35, .15], gl.shape)
    sites = np.arange(12)
    data = path_data.prepare_data(gl, bg, observed, sites+1, depth=8*observed, outlier=.01,
                                  heterozygote_skew=.4*observed, gaps=np.zeros(11))
    bit = np.repeat(np.array([[0], [1]], np.int8), 4, axis=1)
    row = chromosome._Selected(bit, logit(bit.astype(float)), logit(np.ones_like(bit)), bit, np.zeros(4))
    blocks = [local.LocalResult(t, t+4, sites[t:t+4], None, row) for t in (0, 4, 8)]
    grid = path_search.prepare(data, blocks, np.zeros(12), .005, map)
    panel = grid.initial
    pair = grid.messages(panel, spans=grid.spans).cavity
    p = np.r_[(1.-grid.mass)*panel.frequency, grid.mass]
    raw = np.exp(data.log_ratio)
    neutral = np.empty_like(dose, float)
    first = np.empty_like(neutral)
    for t in sites:
        order = panel.paths[t//4]
        # The independent pair contraction includes a single unknown
        # partner with ALT marginal .325 and a full cohort draw for two.
        joint = raw[:, t, order[:, None]+order[None, :]]
        one = .675*raw[:, t, order] + .325*raw[:, t, order+1]
        matrix = np.ones((len(dose), 3, 3))
        matrix[:, :2, :2] = joint
        matrix[:, :2, 2] = matrix[:, 2, :2] = one
        first[:, t] = (pair[:, t//4]*matrix).sum(axis=(1, 2))
        neutral[:, t] = p @ matrix @ p

    incidence, e = _direct((first/neutral).T)
    updated, event = path_calibration.calibrate(data, blocks, grid, sites)
    _close(event["incidence"], incidence)
    scale = 1.-e.T + e.T*neutral
    _close(updated.marker_rate, e.T*neutral/scale)
    _close(np.exp(updated.log_ratio)*scale[..., None],
           (1.-e.T[..., None])*raw + (e.T*neutral)[..., None])
    for sign in (-1., 1.):
        actual = np.exp(updated.log_ratio[..., 1])*(1.+sign*updated.heterozygote_skew)
        signed = raw[..., 1]*(1.+sign*data.heterozygote_skew)
        _close(actual*scale, (1.-e.T)*signed + e.T*neutral)


def test_discovered_homozygous_block_without_flanks_keeps_its_rows():
    from haploom import chromosome, local
    from haploom.dosages import cohort

    bits = np.array([0, 1, 0, 0, 1, 1, 1, 0])
    dosage = 2*np.repeat([bits, 1-bits], 8, axis=0)
    reads = 6*dosage
    p = np.array([.005, .5, .995])
    gl = reads[..., None]*np.log(p) + (12-reads)[..., None]*np.log1p(-p)
    seen = np.ones_like(dosage, bool)
    _, q = cohort(gl, seen, leave_one_out=True)
    bp = np.arange(8)*170 + 100
    gaps = np.full(7, 1.e-5)
    options = dict(depth=12*seen, outlier=.002)
    panels = local.discover(gl, q, seen, gaps, np.ones(8, bool), np.ones(8), bp=bp, **options)
    component, = chromosome.assemble(gl, q, seen, bp, gaps, panels, feedback_rounds=2, **options).components
    assert sorted(component.calls.tolist()) == sorted([bits.tolist(), (1-bits).tolist()])
    event, = [item for item in component.history if item["operation"] == "marker calibration"]
    _close(event["mean_extra"], 0.)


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
    release = chromosome._Selected(word, logit(.005+.99*word), logit(np.ones((2, 4))), word, np.zeros(4))
    blocks = [local.LocalResult(a, a+4, sites[a:a+4], None, release) for a in range(0, 12, 4)]
    grid = path_search.prepare(data, blocks, np.zeros(12), .005, map)
    result, event = path_calibration.calibrate(data, blocks, grid, sites)
    assert 0. < event["incidence"] < 1.
    assert result.marker_rate[:-1, 5].min() > .75
    assert result.marker_rate[:, 4].max() < .05
    _close(result.marker_rate[-1, 5], 0.)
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

