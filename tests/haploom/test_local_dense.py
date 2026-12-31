"""Dense carrier and phase controls for the local row calibration law."""

from scipy.special import logit
from itertools import product

import numpy as np
import pytest

from haploom.local import LocalBlock
from haploom.local_copy import copying
from haploom.local_release import _row_models, forecasts, heldout, release
from haploom.local_search import LocalCandidate, PanelSearch


def _check(result, expected):
    # Independent probability products and log sums use different reduction orders.
    np.testing.assert_allclose(result, expected, rtol=1.e-9, atol=1.e-8, equal_nan=False)


def _block(dosage):
    gl = np.where(np.arange(3) == dosage[..., None], 1., .001)
    return LocalBlock(np.log(gl), np.full_like(gl, 1/3), dosage >= 0, np.zeros(gl.shape[1]-1))


def _dense(i, j, gl, p, keep, groups):
    """Force each validation pair using distinct exact flanks on a plateau."""
    k, n = len(p), len(i)
    panel = np.column_stack((p > .5, np.eye(k, dtype=np.int8)))
    flanks = panel[i, 1:]+panel[j, 1:]
    likelihood = np.concatenate((gl[:, None], np.eye(3)[flanks]), axis=1)
    with np.errstate(divide="ignore"):
        test = LocalBlock(np.log(likelihood), np.full_like(likelihood, 1/3),
                          np.ones((n, k+1), bool), np.zeros(k))
    alt = np.column_stack((p, panel[:, 1:]))
    signs = np.column_stack((keep, np.ones((k, k))))
    labels = np.column_stack((groups, np.broadcast_to(np.arange(k)[:, None], (k, k))))
    fit = copying(test, panel, np.full(k, 1/k), 0., details=True, bit_log_odds=logit(alt),
                  orientation_log_odds=logit(signs), groups=labels, calibration=True)
    return fit.row_log_likelihood[0]


def _enumerate(i, j, gl, p, keep, groups):
    """Fix one bit and sign across carriers, enumerate the remaining bits within each cell."""
    k = len(p)
    z = np.array(list(product((0, 1), repeat=k)))
    density = gl/gl.max(axis=1, keepdims=True)
    entries = density[np.arange(len(i)), z[:, i]+z[:, j]]
    result = np.empty((k, 2, 2))
    for row, sign, allele in product(range(k), (0, 1), (0, 1)):
        weight = (z[:, row] == allele).astype(float)
        for group in np.unique(groups):
            members = np.flatnonzero((groups == group) & (np.arange(k) != row))
            if len(members):
                mass = np.where(z[:, members], p[members], 1.-p[members])
                chance = 1-sign if groups[row] == group else keep[members[0]]
                weight *= chance*mass.prod(axis=1) + (1.-chance)*(1.-mass).prod(axis=1)
        result[row, sign, allele] = np.log(weight @ entries).sum()
    return result


@pytest.mark.parametrize("k,count", [(6, 2), (6, 3), (8, 4)])
def test_missing_training_column_cannot_identify_an_extra_fair_draw(k, count):
    i, j = np.triu_indices(k, 1)
    truth = np.column_stack((np.arange(k) < count, np.tile(np.eye(k, dtype=np.int8), (1, 4))))
    test = _block(truth[i] + truth[j])
    train = np.repeat(2*truth, 2*(k-1), axis=0)
    train[:, 0] = -1
    for fill in (np.zeros(k, np.int8), np.arange(k) % 2):
        h = truth.copy()
        h[:, 0] = fill
        candidate = LocalCandidate(h, np.full(k, 1/k), 0., 0., 0., 0., 0., True, "conditional")
        search = PanelSearch((candidate,), np.r_[np.full(k, -np.inf), 0.], 1, (), 1, "fixed")
        result = release(_block(train), search, 0.)
        _check(result.alt_probability[:, 0], .5)
        _check(heldout(forecasts(result), test, 0.).failure_log_ratio[0], 0.)


@pytest.mark.parametrize("split", [False, True])
def test_disjoint_networks_with_shared_or_independent_training_signs(split):
    k = 8
    i, j = np.triu_indices(k, 1)
    take = (i < 4) & (j >= 4) & ((i % 2) == (j % 2))
    i, j = i[take], j[take]
    gl = np.tile([.001, 1., .001], (len(i), 1))
    p = np.where(np.arange(k)%2, .1, .9)
    groups = np.arange(k)//4 if split else np.zeros(k, np.int64)
    m = np.choose(groups, [.7, .3])
    logs = _dense(i, j, gl, p, m, groups)
    _check(logs, _enumerate(i, j, gl, p, m, groups))
    order = np.array([7, 2, 4, 3, 1, 0, 5, 6])
    mapped = np.argsort(order)
    flipped = _dense(mapped[j], mapped[i], gl[:, ::-1], 1.-p[order], m[order], groups[order])
    _check(flipped, logs[order, :, ::-1])


def test_complete_conflict_is_neutral_for_a_fair_training_bit():
    k = 8
    i, j = np.triu_indices(k, 1)
    gl = np.tile([.001, 1., .001], (len(i), 1))
    p = np.full(k, .5)
    m = np.ones(k)
    logs = _dense(i, j, gl, p, m, np.arange(k))
    # Each focal choice still has a fair nonfocal partner on every edge.
    _check(logs, len(i)*np.log(.5005))
    null, redraw = _row_models(logs[None], logit(p[:, None]), logit(m[:, None]))
    _check(null, redraw)


def test_deterministic_signs_and_neutral_validation_retain_the_prior():
    k = 12
    i, j = np.triu_indices(k, 1)
    groups = np.arange(k)//4
    p = np.array([0., 1., .01, .5] * 3)
    m = np.choose(groups, [0., 1., .3])
    _check(_dense(i, j, np.ones((len(i), 3)), p, m, groups), 0.)
    flip = m == 0.
    gl = np.tile([.99, 1., .973], (len(i), 1))
    old = _row_models(_dense(i, j, gl, p, m, groups)[None], logit(p[:, None]), logit(m[:, None]))
    p, m = np.where(flip, 1.-p, p), np.where(flip, 1., m)
    new = _row_models(_dense(i, j, gl, p, m, groups)[None], logit(p[:, None]), logit(m[:, None]))
    _check(old, new)
    assert len(i)*np.log(.973) <= old[0][0] <= 1.e-8


def test_held_carriers_can_overcome_extreme_finite_bit_or_orientation_odds():
    # One row, with a 1200-nat observation opposing 900 nats of
    # training evidence. Neither odds ratio fits in ordinary coordinates.
    cells = np.array([[[[0., -1200.], [0., -1200.]]]])
    for bit, sign in ((900., np.inf), (np.inf, 900.)):
        null, fair = _row_models(cells, np.array([[bit]]), np.array([[sign]]))
        _check(null, [-900.])
        _check(fair, [-np.log(2.)])
        recoded = _row_models(cells[..., ::-1], np.array([[-bit]]), np.array([[sign]]))
        _check(recoded, (null, fair))


def test_k30_complete_pair_support_and_structural_zeros():
    k = 30
    i, j = np.triu_indices(k, 1)
    truth = np.arange(k) % 2
    gl = np.eye(3)[truth[i]+truth[j]]
    logs = _dense(i, j, gl, truth, np.ones(k), np.arange(k))
    _check(logs[np.arange(k), 0, truth], 0.)
    assert np.isneginf(logs[np.arange(k), 0, 1-truth]).all()
    # The chosen bit is shared across all 29 of its carriers. A single
    # fair replacement retains the correct bit with probability one half.
    null, fair = _row_models(logs[None], logit(truth[:, None]), logit(np.ones((k, 1))))
    _check(null, 0.)
    _check(fair, -np.log(2.))


@pytest.mark.parametrize("k,opposition", [(6, False), (8, True)])
def test_discovery_keeps_a_coherent_cross_with_a_neutral_or_opposing_cell(k, opposition):
    from haploom.dosages import cohort
    from haploom.local import _holdout, discover

    # No training reads at the target. Every validation carrier links
    # opposite sides, except that the first observation is uninformative
    # or confidently wrong. Neither case identifies an extra redraw at the missing marker.
    flank = np.tile(np.eye(k, dtype=np.int8), (1, 4))
    i, j = np.triu_indices(k, 1)
    cross = (i < k//2) & (j >= k//2)
    i, j = i[cross], j[cross]
    n = len(i)
    train = np.column_stack((np.full(k, -1), 2*flank))
    test = np.column_stack((np.ones(n, int), flank[i] + flank[j]))
    data = _block(np.vstack((np.repeat(train, k, axis=0), test)))
    data.log_gl[4*n, 0] = np.log([1., .001, .001]) if opposition else 0.
    _, bg = cohort(data.log_gl, data.observed, leave_one_out=True)
    depth = np.where(data.observed, 12, -1)
    # Hold out exactly the cross by its distinct coverage profile.
    for d in range(8, 80):
        depth[4*n:] = d
        _, held = _holdout(depth, data.observed)
        if len(held) == n:
            break
    np.testing.assert_array_equal(np.sort(held), np.arange(4*n, 5*n))
    width = depth.shape[1]
    fit = discover(data.log_gl, bg, data.observed, data.gaps, np.ones(width, bool),
                   np.ones(width), depth=depth, bp=np.arange(1, width+1),
                   swapped=np.zeros(width, bool), outlier=.001)
    # An absent training bit must not manufacture an alarm on this cross.
    assert fit.blocks[0].selected.failure_probability[0] < .01


def test_neutral_and_weaker_conflict_on_an_ambiguous_cross():
    i, j = np.triu_indices(8, 1)
    cross = (i < 4) & (j >= 4)
    i, j = np.r_[i[cross], 0], np.r_[j[cross], 1]
    gl = np.tile([.001, 1., .001], (len(i), 1))
    gl[-1] = 1.
    p = np.repeat([.15, .85], 4)
    m = np.full(8, .5)
    groups = np.zeros(8, int)
    neutral = _dense(i, j, gl, p, m, groups)
    _check(neutral, _dense(i[:-1], j[:-1], gl[:-1], p, m, groups))
    gl[-1] = [.15, 1., .15]
    conflict = _dense(i, j, gl, p, m, groups)
    _check(conflict, _enumerate(i, j, gl, p, m, groups))
    assert np.all(conflict < neutral)
    # A weakly incompatible heterozygote still cannot anchor either pole.
    _check(conflict[:, 0], conflict[:, 1, ::-1])
