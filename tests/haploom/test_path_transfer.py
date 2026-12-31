"""Ordered chromosome evidence, tested by explicit tiny state enumeration."""

from tests.haploom.bit_fixtures import ProbabilityRows
from itertools import product
from types import SimpleNamespace

import numpy as np

from haploom.path_data import block_scores, marginal_scores, prepare_data


def _near(actual, expected):
    # Allow reduction drift in the exhaustive sums, well below reporting scales.
    np.testing.assert_allclose(actual, expected, rtol=1.e-9, atol=1.e-10, equal_nan=False)


def _panel(p, groups, keep, failure):
    return ProbabilityRows(alt_probability=np.asarray(p), row_orientation=np.asarray(keep),
                           orientation_groups=np.asarray(groups), failure_probability=np.asarray(failure))


def _curve(overlap):
    return SimpleNamespace(upper_bp=np.array([10]), weights=np.array([[overlap]]),
                           reach_bp=np.array([10]))


def _operators(log_scores, i, j):
    return np.stack((np.exp(log_scores[..., i, j, :]), np.exp(log_scores[..., j, i, ::-1])), axis=-2)


def _site(gl, q, skew, panel, t):
    """Draw bits, group signs, one possible redraw and one unknown partner."""
    p = panel.alt_probability[:, t]
    failure = panel.failure_probability[t]
    keep = panel.row_orientation[:, t]
    groups = panel.orientation_groups[:, t]
    k = len(p)
    labels, first, index = np.unique(groups, return_index=True, return_inverse=True)
    event = np.array(list(product((0, 1), repeat=k+len(labels)+2)))
    prob = np.r_[p, 1.-keep[first], .5, q[2]+.5*q[1]]
    mass = np.prod(np.where(event, prob, 1.-prob), axis=1)
    actual = np.column_stack((event[:, :k] ^ event[:, k+index], event[:, -1]))
    out = np.zeros((k+1, k+1))
    for selected in range(-1, k):
        state = actual.copy()
        if selected >= 0:
            state[:, selected] = event[:, -2]
        i, j = state[:, :, None], state[:, None, :]
        law = np.exp(gl[i+j]) * (1.+skew*(j-i))
        weight = 1.-failure if selected < 0 else failure/k
        out += weight * np.einsum("n,nij->ij", mass, law)
    out[k, k] = q @ np.exp(gl)
    return out


def test_block_scores_match_all_role_histories_and_recompose_across_cuts():
    panel = _panel([[1., 0., .65, .9], [0., .58, .4, .72], [.45, .84, .25, .1]],
                   [[0, 0, 0, 0], [0, 1, 0, 1], [2, 1, 2, 2]],
                   [[.61, .7, .8, .99], [.61, .79, .8, .71], [1., .79, .5, .92]],
                   [1., 0., .24, .36])
    gl = np.log([[[.7, .4, .03], [.02, .34, .89], [.3, .55, .3], [.8, .3, .02]]])
    q = np.broadcast_to([.39, .38, .23], gl.shape)
    data = prepare_data(gl, q, np.ones((1, 4), bool), [2, 4, 5, 9], depth=[[1, 1, 2, 1]],
                        sharing=_curve(.8), outlier=.01,
                        heterozygote_skew=np.array([[.9, -.98, .54, .86]]))
    sites = np.arange(4)
    whole = block_scores(data, panel, sites, [0, 4])[0, 0]
    split = block_scores(data, panel, sites, [0, 1, 3, 4])[0]
    expected = np.zeros_like(whole)
    emission = [_site(data.log_ratio[0, t], q[0, t], data.heterozygote_skew[0, t], panel, t)
                for t in sites]
    # Given a tag at each end, one shared arrival competes with two
    # private arrivals. Only half of depth two can match depth one.
    paired = .8/(.8 + .2**2)
    for path in product((0, 1), repeat=4):
        value = np.ones((4, 4))
        previous = 0
        for role, current, rho in zip(path, emission, [0., paired, paired/2, paired/2], strict=True):
            value *= .5*(1.+rho if previous == role else 1.-rho)
            value *= current.T if role else current
            previous = role
        expected[..., previous] += value
    _near(np.exp(whole), expected)
    for i, j in product(range(4), repeat=2):
        a, b, c = _operators(split, i, j)
        _near(a @ b @ c, _operators(whole, i, j))


def test_mark_survives_unknown_repeated_or_missing_middle_bin():
    gl = np.zeros((1, 3, 3))
    q = np.full_like(gl, 1./3)
    panel = _panel([[0., 0., 0.], [1., 0., 1.]], [[0, 0, 0], [1, 1, 1]],
                   np.ones((2, 3)), np.zeros(3))
    for observed in (False, True):
        data = prepare_data(gl, q, [[True, observed, True]], [1, 2, 3],
                            depth=[[1, 1, 1]], sharing=_curve(1.), outlier=0.,
                            heterozygote_skew=np.array([[.95, 0., .95]]))
        scores = block_scores(data, panel, np.arange(3), np.arange(4))[0]
        edges = _operators(scores, 0, 1)
        for label in (0, 2):
            mid = _operators(scores[1], label, label)
            joined = edges[0] @ mid @ edges[2]
            _near(joined.sum()*.5, 1.+.95**2)
        _near(marginal_scores(scores), 0.)


def test_unbroken_read_retains_extreme_finite_evidence_across_numeric_pieces():
    length = 64
    sites = np.arange(length)
    panel = _panel(np.broadcast_to([[0.], [1.]], (2, length)),
                   np.broadcast_to([[0], [1]], (2, length)),
                   np.ones((2, length)), np.zeros(length))
    gl = np.broadcast_to([-34., -16., 0.], (1, length, 3)).copy()
    gl[0, 32] = [-19000., -3000., 0.]
    skew = np.full((1, length), .95)
    skew[0, 32] = 1.
    q = np.full_like(gl, 1./3)
    data = prepare_data(gl, q, np.ones_like(skew, bool), sites, depth=np.ones_like(skew, int),
                        sharing=_curve(1.), outlier=0., heterozygote_skew=skew)
    score = block_scores(data, panel, sites, [0, length])[0, 0]
    # At the midpoint only one original role survives. No physical switch
    # is possible anywhere on this positive-depth stretch.
    lead = np.sum(data.log_ratio[0, :, 1]+np.log1p(skew[0])) - np.log(2.)
    _near(score[0, 1, 0], lead)
    assert np.isneginf(score[0, 1, 1])
    _near(marginal_scores(score)[0, 0], data.log_ratio[0, :, 0].sum())
