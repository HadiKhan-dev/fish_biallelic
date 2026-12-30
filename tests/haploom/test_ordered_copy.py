"""Explicit physical-copy and read-source histories for local founder inference."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from haploom.local import LocalBlock
from haploom.local_copy import _component_gains, copying
from tests.haploom.test_local_copy import _check, _data, _histories


def _enumerate(block, panel, n, probability, keep):
    """Cross every copying history with all eight assignments of the read source."""
    a, b, weight, draws = _histories(-np.expm1(-2*block.gaps))
    sources = np.array(list(product((0, 1), repeat=3)))
    path, read = np.indices((len(weight), len(sources))).reshape(2, -1)
    same = sources[:, 1:] == sources[:, :-1]
    rho = block.persistence[n, 1:]
    source_mass = .5 * np.prod(np.where(same, (1+rho)/2, (1-rho)/2), axis=1)
    prior = weight[path] * source_mass[read]
    first = np.where(sources[read], b[path], a[path])
    second = np.where(sources[read], a[path], b[path])
    absent = (first == 2).astype(int) + (second == 2)
    site = np.arange(3)
    seen, bg = block.observed[n], block.background[n]
    gl = np.where(seen[:, None], np.exp(block.log_gl[n]), 1.)
    mark = np.where(seen, block.heterozygote_skew[n], 0.)
    unknown = bg[:, 2] + bg[:, 1]/2

    def cell(bits):
        # First copy bears the designated read. Two absent copies draw
        # one cohort dosage with either heterozygote order equally likely.
        allele = np.vstack((bits, unknown))
        x, y = allele[first, site], allele[second, site]
        ref = np.where(absent == 2, bg[:, 0], (1-x)*(1-y))
        alt = np.where(absent == 2, bg[:, 2], x*y)
        ab = np.where(absent == 2, bg[:, 1]/2, (1-x)*y)
        ba = np.where(absent == 2, bg[:, 1]/2, x*(1-y))
        value = ref*gl[:, 0] + (ab*(1+mark) + ba*(1-mark))*gl[:, 1] + alt*gl[:, 2]
        return value, np.stack((ref, ab+ba, alt), axis=-1)

    value, dose = cell(panel)
    full = prior * value.prod(axis=1)
    total = full.sum()
    posterior = full / total
    # All factors in this fixture are positive. Remove the focal factor
    # while preserving the designated read's geometry on both sides.
    leave = full[:, None] / value
    cavity = leave / leave.sum(axis=0)
    known = (cavity * (absent == 0))[..., None]
    other = (cavity * (absent > 0))[..., None]

    # Score every two-bit completion independently at each focal site.
    scores = np.empty((3, 2, 2))
    soft_known = np.zeros((3, 3))
    soft_other = np.zeros_like(soft_known)
    for i, j in product((0, 1), repeat=2):
        bits = np.repeat([[i], [j]], 3, axis=1)
        changed, law = cell(bits)
        scores[:, i, j] = (leave*changed).sum(axis=0)
        chance = np.where(bits, probability, 1-probability)
        mix = keep*chance.prod(axis=0) + (1-keep)*(1-chance).prod(axis=0)
        soft_known += mix[:, None]*(known*law).sum(axis=0)
        soft_other += mix[:, None]*(other*law).sum(axis=0)

    counts = (first[..., None] == site).astype(int) + (second[..., None] == site)
    loss, odds = np.empty((3, 2)), np.empty((3, 2))
    calibration = np.empty((3, 2, 2, 2))
    allele = np.vstack((panel, unknown))
    for i in range(2):
        partner = allele[np.where(first == i, second, first), site]
        doubled = (1-partner)*gl[:, 0] + partner*gl[:, 2]
        lost = np.where(counts[..., i] == 0, value, np.where(counts[..., i] == 1, doubled, 0.))
        loss[:, i] = np.where(seen, np.log((leave*lost).sum(axis=0)/total), 0.)
        table = scores if i == 0 else scores.swapaxes(1, 2)
        odds[:, i] = np.log(table[site, 1, panel[1-i]] / table[site, 0, panel[1-i]])
        # Both names share the sampled sign. Fix the focal bit, integrate
        # the partner and remove the per-person log GL offset.
        p = probability[1-i]
        for sign, alt in enumerate((p, 1-p)):
            mix = (1-alt[:, None])*table[:, :, 0] + alt[:, None]*table[:, :, 1]
            calibration[:, i, sign] = np.log(mix/(leave.sum(axis=0)*gl.max(axis=1))[:, None])
    # One surviving homologue is equally likely to be either copy.
    # Sum the altered emission over the original ordered paths. All
    # other markers still carry their signed molecular contrasts.
    survivor = ((dose[..., 0]+.5*dose[..., 1])*gl[:, 0] +
                (dose[..., 2]+.5*dose[..., 1])*gl[:, 2])
    library = np.where(seen, np.log((leave*survivor).sum(axis=0)/total), 0.)
    gain = np.log(scores[site, 1-panel[0], 1-panel[1]]/total)
    return dict(sample_log_likelihood=np.log(total), draws=posterior @ draws[path],
                copies=np.einsum("p,pti->ti", posterior, counts),
                carrier=np.einsum("p,pti->ti", posterior, counts[..., :2] > 0),
                unknown_probability=np.einsum("p,pti->ti", posterior, absent[..., None] == site),
                known=(known*dose).sum(axis=0), unexplained=(other*dose).sum(axis=0),
                log_odds=odds, loss=loss, library_loss=library, component_gain=gain[:, None],
                soft_known=soft_known,
                soft_unexplained=soft_other, row_log_likelihood=calibration)


@pytest.mark.parametrize("reverse,flat", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("force_log", [False, True])
def test_copy_details_and_shared_sign_against_all_histories(reverse, flat, force_log):
    base, panel = _data()
    order = slice(None, None, -1 if reverse else 1)
    # The second individual has a masked cell between two observed ends.
    # Its real GL and contrast remain stored, as in held-region prediction.
    seen = np.array([[True, True, True], [True, False, True]])
    skew = np.array([[.81, -.52, .37], [-.63, .92, .41]])
    rho = np.array([[0., .85, .25], [0., 1., .67]])
    rho[0, 1:] = rho[0, 1:][order]
    block = LocalBlock(base.log_gl[:, order], base.background[:, order], seen,
                       np.zeros(2) if flat else base.gaps[order],
                       heterozygote_skew=skew[:, order], persistence=rho)
    panel = panel[:, order]
    p = np.array([[.17, .63, .82], [.94, .04, .28]])[:, order]
    keep = np.array([.35, .76, .41])[order]
    if force_log:
        # Exercise the ordered log recurrence against actual path sums,
        # including survivor, erasure and calibration under missingness.
        packed = block.copying
        block.__dict__["copying"] = (*packed[:-1], np.full_like(packed[-1], -np.inf))
    args = block, panel, [.375, .625], .2
    tree = np.tile([0, 1], (3, 1, 1))
    fit = copying(*args, details=True, tree=tree)
    _check(_component_gains(*args, tree), fit.component_gain)
    held = copying(*args, details=True, probability=p, groups=np.zeros_like(panel),
                   orientation=np.broadcast_to(keep, p.shape), calibration=True)
    expected = [_enumerate(block, panel, n, p, keep) for n in range(2)]
    for key in expected[0]:
        value = np.stack([x[key] for x in expected])
        if key in ("draws", "row_log_likelihood"):
            value = value.sum(axis=0)
        result = held if key.startswith("soft_") or key == "row_log_likelihood" else fit
        _check(getattr(result, key), value)
    summary = copying(*args)
    _check(summary.draws, fit.draws)
    _check(summary.sample_log_likelihood, fit.sample_log_likelihood)


def test_repeated_one_read_flanks_with_excluded_centre():
    # With perfect sharing, repeated REF observations of one homologue
    # leave the other homologue at its fair prior, even on a flat map.
    gl = np.log([[[.98, .5, .02], [.02, .5, .98], [.98, .5, .02]]])
    panel = np.array([[0, 0, 0], [1, 1, 1]])
    block = LocalBlock(gl, np.full_like(gl, 1/3), np.array([[True, False, True]]), np.zeros(2),
                       heterozygote_skew=np.array([[.96, -.96, .96]]), persistence=np.array([[0., 1., 1.]]))
    for rho, het in ((0., .5*.5**2), (1., .25*(.98**2+.02**2))):
        held = replace(block, persistence=np.array([[0., 1., rho]]))
        missing = replace(held, log_gl=np.where(held.observed[..., None], gl, 0.),
                          heterozygote_skew=np.where(held.observed, held.heterozygote_skew, 0.))
        target = np.array([.25*.98**2, het, .25*.02**2])
        for data in (held, missing):
            out = copying(data, panel, [.5, .5], 0., details=True)
            _check(out.known[0, 1], target/target.sum())
            _check(out.log_likelihood, np.log(target.sum()))
