"""Common posterior summaries on either side of a sample-vector boundary."""

import numpy as np
import pytest

from haploom import dosages, family_sources, local_copy, local_sweep
from haploom.local import LocalBlock, _Molecules


def _close(actual, reference):
    # A change in addition order is harmless far below one read or one nat.
    np.testing.assert_allclose(actual, reference, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("n,depth,flat,linked", [
    (1, 1, True, False), (31, 2, False, True), (32, 5, True, False),
    (33, 1000, False, True), (65, 20, False, False),
])
def test_reduced_products_equal_materialized_marginals(n, depth, flat, linked):
    rng = np.random.default_rng([464059, n, depth])
    k, width = 4, 13
    h = rng.integers(0, 2, (k, width), dtype=np.int8)
    p = np.array([.02, .5, .98])
    dosage = h[rng.integers(0, k, (n, 2))].sum(axis=1)
    total = rng.poisson(depth, (n, width))
    total[:, 1] = 0
    alt = rng.binomial(total, p[dosage])
    logs = alt[..., None]*np.log(p) + (total-alt)[..., None]*np.log1p(-p)
    logs -= logs.max(axis=2, keepdims=True)
    gaps = np.zeros(width-1)
    if not flat:
        gaps[1::3] = .0003
    sign = rng.uniform(-.8, .8, (n, width)) if linked else None
    dependence = np.broadcast_to(np.r_[0., np.full(width-1, .4)], (n, width)) if linked else None
    law = _Molecules(np.arange(width), np.array([3]), np.full((n, 1), .4)) if linked else None
    v = LocalBlock(logs, np.broadcast_to([.2, .5, .3], logs.shape), total > 0, gaps,
                   depth=total, molecules=law, heterozygote_skew=sign, persistence=dependence)
    f = np.array([.1, .4, .3, .2])
    data = local_copy.copying(v, h, f, .03, details=True, separation=True)
    compact = local_copy.copying(v, h, f, .03, details=True, separation=True, summaries=True)
    _close(compact.copies[:, :, -1], data.copies[:, :, -1])
    _close(compact.unknown_probability, data.unknown_probability)
    _close(compact.log_odds, data.log_odds)
    _close(compact.row_loss, data.row_loss)
    _close(compact.retained_depth, data.retained_depth)
    if linked:
        _close(compact.weighted_loss, data.weighted_loss)
    assert compact.carrier is compact.known is compact.loss is None
    assert compact.copies.shape[-1] == 1
    tol = local_sweep.VOTE_TOLERANCE
    d = data.log_odds.transpose(0, 2, 1)
    carrier = data.carrier.transpose(0, 2, 1)
    vote = (np.abs(d) > tol) & (carrier > tol) & ((d > 0.) == h) & (total > 0)[:, None, :]
    np.testing.assert_array_equal(compact.voters, (vote & (carrier > .5 + tol)).sum(axis=0))
    _close(compact.carrier_mass, np.where(vote, carrier, 0.).sum(axis=0))
    _close(compact.bit_odds, d.sum(axis=0))
    _close(compact.peak_response, np.abs(d).max(axis=0))
    law = dict(bit_log_odds=rng.normal(size=h.shape), orientation_log_odds=rng.normal(size=h.shape),
               groups=np.broadcast_to(np.arange(k)[:, None], h.shape))
    full = local_copy.copying(v, h, f, .03, details=True, calibration=True, **law)
    predicted = local_copy.copying(v, h, f, .03, details=True, summaries=True, **law)
    assessed = local_copy.copying(v, h, f, .03, details=True, summaries=True, calibration=True, **law)
    _close(predicted.soft_known, full.soft_known)
    _close(predicted.soft_unexplained, full.soft_unexplained)
    _close(assessed.row_log_likelihood, full.row_log_likelihood)
    assert assessed.known is assessed.soft_known is assessed.copies is predicted.copies is None


def test_readonly_source_and_dosage_views_share_the_compiled_inputs():
    rng = np.random.default_rng(120497)
    x = -rng.exponential(1., (16, 19, 3))
    x -= x.max(axis=2, keepdims=True)
    flags = np.ones(x.shape[:2], bool)
    weight = np.ones(len(x))
    gaps = np.r_[np.inf, np.full(18, .001)]
    freq = np.full(19, .4)
    units = np.array([[0, 2], [2, 19]], np.int64)

    def solve():
        full, omitted = dosages.cohort(x, flags, weight, leave_one_out=True)
        fit = family_sources.fit_sources(x, freq, gaps, units, populations=2)
        return full, omitted, fit.frequencies

    expected = solve()
    assert all(a.flags.writeable for a in (x, flags, weight, units))
    dispatch = (dosages._cohort, family_sources._update, family_sources._linked, family_sources._refine)
    before = [len(f.signatures) for f in dispatch]
    for a in (x, flags, weight, units):
        a.flags.writeable = False
    for actual, target in zip(solve(), expected, strict=True):
        _close(actual, target)
    assert before == [len(f.signatures) for f in dispatch]
    with pytest.raises(ValueError, match="maximum zero"):
        family_sources.fit_sources(x-1000., freq, gaps, units, populations=2)
