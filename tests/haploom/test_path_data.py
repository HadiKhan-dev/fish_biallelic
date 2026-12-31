"""Independent finite-state and physical overlap checks for assembly evidence."""

from tests.haploom.bit_fixtures import ProbabilityRows
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from haploom.local_release import _calibrated
from haploom.path_data import block_scores, marginal_scores, prepare_data


def _marginal(*args, **kwargs):
    """Compare with the enumerated law for a single bin with fair incoming order."""
    return marginal_scores(block_scores(*args, **kwargs))


def _close(actual, expected):
    # Enumeration sums in a different order. This tolerates roundoff
    # while resolving changes far smaller than a meaningful log score.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, equal_nan=False)


def _release(p, *, groups=None, keep=None, failure=None):
    p = np.asarray(p, float)
    rows, length = p.shape
    if groups is None:
        groups = np.broadcast_to(np.arange(rows)[:, None], p.shape)
    if keep is None:
        keep = np.ones_like(p)
    failure = np.zeros(length) if failure is None else np.asarray(failure)
    return ProbabilityRows(alt_probability=p, calibrated_alt_probability=_calibrated(p, failure),
                           failure_probability=failure, row_orientation=np.asarray(keep),
                           orientation_groups=np.asarray(groups), calls=np.full(p.shape, -1, np.int8))


def _oracle(p, keep, groups, failure, gl, q):
    """One dosage prediction by summing all allele and group configurations."""
    labels, index = np.unique(groups, return_inverse=True)
    signs = np.array(list(product([0, 1], repeat=len(labels))))
    probability = np.array([keep[groups == label][0] for label in labels])
    sign_mass = np.prod(np.where(signs, 1.-probability, probability), axis=1)
    # An extra bit represents a single unnamed homologue.
    bits = np.array(list(product([0, 1], repeat=len(p)+1)))
    alt = np.r_[p, q @ [0., .5, 1.]]
    bit_mass = np.prod(np.where(bits, alt, 1.-alt), axis=1)
    flips = np.column_stack((signs[:, index], np.zeros(len(signs), int)))
    actual = (bits[None] ^ flips[:, None]).reshape(-1, len(p)+1)
    # One redraw affects every occurrence of the same row, regardless
    # of its group sign. The unexplained copy is never selected.
    def integrate(bits):
        dosage = bits[:, None, :] + bits[:, :, None]
        return np.einsum("r,rij->ij", np.outer(sign_mass, bit_mass).ravel(), gl[dosage])

    pred = (1.-failure)*integrate(actual)
    for i, value in product(range(len(p)), (0, 1)):
        redrawn = actual.copy()
        redrawn[:, i] = value
        pred += failure/(2*len(p))*integrate(redrawn)
    pred[-1, -1] = q @ gl
    return np.log(pred/(q @ gl))


def test_disjoint_scores_against_all_alleles_signs_unknowns_and_failure():
    gl = np.array([[[.03, .12, .9], [.25, .6, .05], [.92, .1, .01], [.9, .2, .1]],
                   [[.97, .13, .1], [.14, .1, .8], [.15, .4, .17], [.05, .64, .02]]])
    q = np.array([[[.17, .65, .18], [.8, .11, .09], [.06, .04, .9], [.65, .08, .27]],
                  [[.49, .2, .31], [.07, .61, .32], [.7, .15, .15], [.25, .5, .25]]])
    p = np.array([[1., 0., .5, .2], [0., .2, 1., .3], [.51, 1., .5, .9]])
    keep = np.array([[.5, .97, .71, .7], [.5, .6, .71, .8], [.8, .97, .8, .9]])
    groups = np.array([[0, 0, 1, 0], [0, 1, 1, 1], [2, 0, 2, 2]])
    fail = np.array([0., .75, .25, 1.])
    release = _release(p, groups=groups, keep=keep, failure=fail)
    seen = np.array([[True, True, True, True], [False, True, True, True]])
    data = prepare_data(np.log(gl), q, seen, np.arange(4), depth=3*seen, outlier=.02)
    individual = _marginal(data, release, np.arange(4), np.arange(5))
    expected = np.empty_like(individual)
    for n, t in np.ndindex(seen.shape):
        mixed = .98*gl[n, t] + .02*(q[n, t] @ gl[n, t])
        expected[n, t] = (_oracle(p[:, t], keep[:, t], groups[:, t], fail[t],
                                  mixed, q[n, t]) if seen[n, t] else 0.)
    _close(individual, expected)
    _close(individual, individual.swapaxes(2, 3))
    assert np.max(abs(individual[:, -1])) > .1  # a certain redraw leaves two rows intact
    _close(individual[:, :, -1, -1], 0.)
    cuts = _marginal(data, release, np.arange(4), [0, 2, 4])
    _close(cuts, expected.reshape(2, 2, 2, 4, 4).sum(axis=2))
    np.testing.assert_array_equal(release.calls, np.full((3, 4), -1))

    order = [2, 0, 1]
    other = _release(1.-p[order], groups=groups[order], keep=keep[order], failure=fail)
    reverse = prepare_data(np.log(gl[..., ::-1]), q[..., ::-1], seen, np.arange(4),
                           depth=3*seen, outlier=.02)
    indices = order + [3]
    _close(_marginal(reverse, other, np.arange(4), np.arange(5)),
           expected[:, :, indices, :][:, :, :, indices])


def test_opposite_bits_reverse_together_and_a_withheld_bit_can_link():
    gl = np.array([.04, .8, .12])
    q = np.array([.7, .2, .1])
    data = prepare_data(np.log(gl[None, None]), q[None, None], np.array([[True]]), [20],
                        depth=[[5]], outlier=0.)
    release = _release([[0.], [1.], [.5], [.5], [.94]],
                       keep=[[.5], [.5], [1.], [1.], [1.]], groups=[[0], [0], [2], [3], [4]])
    result = np.exp(_marginal(data, release, [0], [0, 1])[0, 0])*(q @ gl)
    _close(result[0, 1], gl[1])
    _close(result[2, 2], .5*(gl[0]+gl[2]))
    _close(result[2, 3], .25*(gl[0]+gl[2])+.5*gl[1])
    _close(result[4, 4], .06*gl[0]+.94*gl[2])
    _close(result[4, -1], np.array([.06*.8, .06*.2+.94*.8, .94*.2]) @ gl)
    _close(result[-1, -1], q @ gl)
    assert release.calls[4, 0] == -1


@pytest.mark.parametrize("depth", [8, 30, 1000])
def test_recoding_keeps_the_small_opposing_mass_through_local_storage(tmp_path, depth):
    from haploom import local, local_store
    from haploom.emissions import fit_reads
    from haploom.evidence import _laws, discovery_support, site_support

    n, length = 11, 10
    sites = np.arange(length)
    ad = np.zeros((n, length, 2), np.int32)
    ad[:, :, 1] = depth
    ad[-1, 0] = [depth, 0]
    ref, alt = np.full(length, b"T"), np.full(length, b"A")

    def run(label):
        law = fit_reads(ad, sites+1, read_calibration=False)
        d, info, *_ = site_support(ad, law, np.ones(n), n)
        use, info = discovery_support(d, info)
        coding = law.coding(ref, alt, sites+1)
        _, seen, gl, _, bg, _ = _laws(ad, law, np.ones(n), coding=coding, exclude=True)
        gap = np.zeros(length-1)
        opts = dict(bp=sites+1, outlier=0., depth=ad.sum(-1), swapped=coding < 0)
        fit = local.discover(gl, bg, seen, gap, use, info, **opts)
        path = tmp_path/label
        local_store.write_panels(path, label, fit)
        stored = local_store.read_panels(path, label)
        data = prepare_data(gl, bg, seen, gaps=gap, **opts)
        block, = stored.blocks
        score = _marginal(data, block.selected, block.indices, [0, len(block.indices)])
        _close(score, _marginal(data, fit.blocks[0].selected, block.indices, [0, len(block.indices)]))
        return block.selected, score

    original, a = run("one")
    ad[:, 0] = ad[:, 0, ::-1]
    ref[0], alt[0] = b"A", b"T"
    exchanged, b = run("two")
    assert len(original.calls) == len(exchanged.calls) == 1
    _close(original.bit_log_odds[:, 0], -exchanged.bit_log_odds[:, 0])
    _close(a, b)


def test_unmixed_deep_cells_preserve_severe_finite_log_contrasts():
    gl = np.array([[[0., -3000., -19000.], [-19000., -3000., 0.]]])
    q = np.full_like(gl, 1./3)
    data = prepare_data(gl, q, np.ones((1, 2), bool), [1, 2], depth=[[4000, 4000]], outlier=0.)
    rel = _release([[1., 0.], [0., 1.]], groups=[[0, 0], [0, 0]])
    pairs = _marginal(data, rel, [0, 1], [0, 2])[0, 0]
    assert np.all(np.isfinite(pairs))
    _close(pairs[0, 0], 2.*(np.log(3.)-19000.))
    _close(pairs[1, 0], 2.*(np.log(3.)-3000.))
    _close(pairs[1, 1], 2.*np.log(3.))

    # Both unknown labels and repeated bits are represented even at
    # depths requiring log arithmetic. One of the two rows redraws.
    rel.failure_probability[:] = 1.
    revised = _marginal(data, rel, [0, 1], [0, 2])[0, 0]
    _close(revised[0, 0], 2.*np.log(3./4.))
    _close(revised[1, 0], 2.*np.log(3./4.))
    _close(revised[1, 1], 2.*np.log(9./4.))


def test_sparse_projection_skips_unselected_markers_and_respects_missingness():
    gl = np.log([[[.3, .7, .1], [.1, .8, .2], [.2, .3, .6], [.1, .8, .1]]])
    seen = np.array([[True, False, True, True]])
    q = np.full_like(gl, 1./3)
    data = prepare_data(gl, q, seen, [1, 9, 30, 36], depth=[[2, 2, 0, 3]], outlier=0.)
    _close(data.log_ratio[0, 1:3], 0.)
    rel = _release([[0., 1., 1.]])
    result = _marginal(data, rel, [0, 1, 2], [0, 3])
    _close(result[0, 0, 0, 0], np.log(.3/(1.1/3)))
    _close(_marginal(data, _release(np.empty((0, 3))), [1, 2, 3], [0, 3]), 0.)
    with pytest.raises(ValueError, match="partition"):
        _marginal(data, rel, [0, 1, 2], [0, 2, 2, 3])


def _sharing(upper, weights):
    upper, weights = np.asarray(upper), np.asarray(weights)
    return SimpleNamespace(upper_bp=upper, weights=weights, reach_bp=(upper*(weights > 0)).max(axis=1))


def test_retained_role_follows_observed_gaps_depth_and_mate_lobes():
    bp = np.iinfo(np.int64).max - np.array([2001, 1981, 1976, 1975, 1951, 1626, 1601, 50, 0])
    curve = _sharing([25, 50, 350, 400], [[.97, .83, 0., .4], [0., 0., 0., .5],
                                          [0., 0., 0., 0.], [.8, 0., 0., .4]])
    depth = np.array([[8, 1, 4, 3, 1, 4, 1000, 2, 3], [8, 0, 2, 1, 4, 3, 9, 0, 1],
                      [1, 6, 1, 8, 4, 8, 1, 2, 3], [0]*9])
    observed = depth > 0
    observed[:, 2] = False
    gl = np.broadcast_to([.965, .46, .08], (*depth.shape, 3)).copy()
    gl[1, ::2] = [.03, .92, .22]
    q = np.broadcast_to([.13, .3, .57], gl.shape)
    skew = np.full(depth.shape, .8)
    data = prepare_data(np.log(gl), q, observed, bp, depth=depth, sharing=curve,
                        heterozygote_skew=skew, outlier=.01)
    # Outliers draw from the background, with no preferred copy. Sharing
    # changes the edge only. Count a real base error at each observed site.
    mixed = .99*gl + .01*(q*gl).sum(axis=2, keepdims=True)
    expected = mixed / (q*mixed).sum(axis=2, keepdims=True)
    _close(data.log_ratio, np.where(observed[..., None], np.log(expected), 0.))
    _close(data.heterozygote_skew, np.where(observed, .99*gl[...,1]*skew/mixed[...,1], 0.))
    rho = np.ones_like(depth, float)
    rho[:, 0] = 0.
    for n in range(len(depth)):
        previous = None
        for t in np.flatnonzero(observed[n]):
            rho[n,t] = 0.
            if previous is not None:
                lag = curve.upper_bp.searchsorted(bp[t]-bp[previous])
                if lag < len(curve.upper_bp):
                    d = depth[n,[previous,t]]
                    s = curve.weights[n,lag]
                    rho[n,t] = s/(s+(1.-s)**2)*min(d)/max(d)
            previous = t
    _close(data.persistence, rho)
    np.testing.assert_array_equal(data.reach_bp, curve.reach_bp)


def test_one_long_molecule_carries_its_allele_without_erasing_base_error():
    length = 50
    bp = 1+2000*np.arange(length)
    # One REF read at every site. Under a truly heterozygous pair
    # select its source once for the molecule and sequence each base.
    gl = np.broadcast_to([.98, .5, .02], (1, length, 3))
    q = np.full_like(gl, 1./3)
    depth = np.ones((1,length), np.int64)
    rel = _release([[0.]*length, [1.]*length])
    data = prepare_data(np.log(gl), q, depth>0, bp, depth=depth, outlier=0.,
                        sharing=_sharing([100000], [[1.]]), heterozygote_skew=.96*depth)
    scores = _marginal(data, rel, np.arange(length), [0, length])
    _close(scores[0,0,0,0]-scores[0,0,0,1], np.log(2./(1.+(.02/.98)**length)))
    # The homozygote contrast still uses all independent base errors.
    _close(scores[0,0,0,0]-scores[0,0,1,1], length*np.log(.98/.02))


def test_large_depth_uses_endpoint_exposure_under_complete_overlap():
    depth = np.array([[2*np.iinfo(np.int32).max, 0, 4, 50000]], np.int64)
    gl = np.broadcast_to([0., -2., -6.], (1, depth.size, 3))
    data = prepare_data(gl, np.full_like(gl, 1./3), depth>0, np.arange(depth.size),
                        depth=depth, sharing=_sharing([4], [[1.]]), outlier=0.,
                        heterozygote_skew=np.full(depth.shape,.9))
    _close(data.persistence, [[0., 1., 4./depth[0,0], 4./50000]])
    depth[0, 1] = -1
    missed = prepare_data(gl, np.full_like(gl, 1./3), depth>0, np.arange(depth.size),
                          depth=depth, sharing=_sharing([4], [[1.]]), outlier=0.,
                          heterozygote_skew=np.full(depth.shape,.9))
    _close(missed.persistence, [[0., 1., 4./depth[0,0], 4./50000]])


def test_sample_tile_reordering_and_row_permutations_at_thirty_founders():
    n, width = 17, 11
    g = (np.arange(n)[:, None]+np.arange(width)) % 3
    gl = np.where(g[:, :, None] == np.arange(3), .99, .02)
    depth = 1 + g
    q = np.full_like(gl, 1./3)
    p = np.arange(30*width).reshape(30, width) % 13 / 12.
    sites = np.arange(width)
    bp = 1+100*sites
    cuts = [0, 3, 4, 8, 11]
    curve = _sharing([110, 200], np.tile([.71, .2], (n, 1)))

    def score(p, task_map):
        data = prepare_data(np.log(gl), q, g >= 0, bp, depth=depth, sharing=curve,
                            outlier=.015, map_work=task_map)
        return _marginal(data, _release(p), sites, cuts, map_work=task_map)

    expected = score(p, map)
    # The map accepts any iterable, including streamed tiles. Reverse all of them.
    other = score(p[::-1], lambda fn, work: map(fn, reversed(tuple(work))))
    order = np.r_[np.arange(29, -1, -1), 30]
    _close(other, expected[:, :, order, :][:, :, :, order])
