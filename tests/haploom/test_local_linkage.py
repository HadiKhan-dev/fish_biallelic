"""Retained coordinates, copy roles and withheld observations share one geometry."""

from tests.haploom.bit_fixtures import ProbabilityRows
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from haploom import local, local_blocks, local_copy, local_stage

# Allow log-domain mixtures and reflected summations, well below read-level variation.
_TOL = dict(rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("missing", [0, -1])
def test_missing_positions_cannot_choose_the_start_of_a_founder_search(missing):
    from haploom.dosages import cohort
    from haploom.emissions import emissions
    from haploom.read_dependence import fit_read_dependence

    # Palindromic map and site summaries, but a non-palindromic joint
    # pattern. A gap in one row can occur at either end on reflection.
    reads = ("0010011", "1110021", "0001001", "0101011", "0000000", "0000100",
             "0000000", "0001100", "1210000", "1001000", "0000110", "1101000")
    alt = np.array(list(map(list, reads)), np.int32)
    ad = np.where((alt == 2)[..., None], missing, np.stack((1-alt, alt), axis=2))
    bp = 20 + 70*np.arange(7)
    gaps = np.full(6, 3.5e-6)
    keep = np.ones(7, bool)
    fits = []
    axes = []
    for x in (ad, ad[::-1, ::-1].copy()):
        signed = np.empty(alt.shape)
        gl, seen = emissions(x, independent=True, skew_out=signed)
        _, bg = cohort(gl, seen, leave_one_out=True)
        curve = fit_read_dependence(bp, x, keep)
        depth = x.sum(2)
        raw = local.LocalBlock(gl, bg, seen, gaps, heterozygote_skew=signed)
        data = local._projected(raw, depth, bp, ~keep, curve)
        _, axis = local_blocks.prepare_block(data.block, swapped=~keep)
        axes.append(axis)
        result = local.discover(gl, bg, seen, gaps, keep, np.ones(7), outlier=.001,
                                depth=depth, bp=bp, swapped=~keep, heterozygote_skew=signed,
                                sharing=curve)
        fits.append(result.blocks[0].selected)
    left, right = fits
    assert sorted(map(tuple, left.calls)) == sorted(map(tuple, right.calls[:, ::-1]))
    np.testing.assert_array_equal(axes[0].site_index, 6 - axes[1].site_index)
    np.testing.assert_array_equal(axes[0].active, axes[1].active)
    np.testing.assert_allclose(left.search.candidates[0].objective, right.search.candidates[0].objective,
                               **_TOL)


@pytest.mark.parametrize("mass", [0., .04])
def test_unlinked_orders_match_a_directed_batch_with_a_linked_neighbor(mass):
    # Place identical observations in a symmetric batch and in a batch
    # that needs both orders for a different person. One empty position
    # separates the two informative sites. Its incoming role persists.
    width = local_copy._LANES
    n = 2*width + 1
    seen = np.broadcast_to([True, False, True], (n, 3))
    gl = np.broadcast_to(np.log([[.97, .5, .03], [1., 1., 1.], [.88, .5, .12]]), (n, 3, 3))
    signed = np.broadcast_to([.94, 0., .76], seen.shape)
    rho = np.tile([0., 1., 0.], (n, 1))
    rho[width+1, 2] = .95
    # A very small positive transfer still admits two read orders.
    rho[-1, 2] = 1.e-20
    block = local.LocalBlock(gl, np.full_like(gl, 1/3), seen, np.array([0., .01]),
                             heterozygote_skew=signed, persistence=rho)
    np.testing.assert_array_equal(block.copying[-3], [False, True, True])
    panel = np.array([[0, 0, 0], [1, 1, 1]])
    result = local_copy.copying(block, panel, [.4, .6], mass, details=True,
                                tree=np.tile([0, 1], (3, 1, 1)))
    for field in ("sample_log_likelihood", "copies", "carrier", "log_odds",
                  "loss", "component_gain", "known", "unexplained", "unknown_probability"):
        values = getattr(result, field)
        np.testing.assert_allclose(values[0], values[width], **_TOL)
    assert abs(result.sample_log_likelihood[width+1] - result.sample_log_likelihood[0]) > .01


def test_sparse_projection_between_observations_uses_bp_and_unequal_depth():
    bp = np.array([1, 5, 23, 28, 51, 80, 92])
    keep = np.array([0, 2, 3, 5, 6])
    discovery = np.array([True, False, True, True, True])
    gaps = np.array([.01, .003, 0., .001])
    depth = np.array([[4, 5, 2, 0, 1], [0, 2, 6, 4, 5], [1, 1, 1, 1, 1]])
    skew = np.where(depth > 0, .4, 0.)
    gl = np.broadcast_to([0., -.2, -.7], (*depth.shape, 3))
    bg = np.full_like(gl, 1/3)
    sharing = SimpleNamespace(upper_bp=np.array([12, 27, 60]), reach_bp=np.full(3, 60),
                              weights=np.array([[.95, .8, .3], [.9, .6, .4], [.9, .8, .7]]))
    clean = np.array([1., 1., 0.])

    def read(reader, original):
        at = np.searchsorted(keep, original)
        d = depth[:, at]

        def project(*, ordered):
            assert ordered
            tile = SimpleNamespace(observed=d > 0, ad=np.stack((d, d*0), axis=2),
                                   founder=gl[:, at], background=bg[:, at], coding=np.ones(len(at)),
                                   heterozygote_skew=skew[:, at])
            return tile, None  # Fixed likelihoods, no marker calibration.

        return SimpleNamespace(clean=clean, project=project, precision=None)

    fit = SimpleNamespace(kept=keep, positions_bp=bp, discovery=discovery, sharing=sharing, _read=read)
    at, managed = local_stage._projection(fit, None, gaps, 0, 5, map, 16)
    seen = (depth > 0) & (clean[:, None] > 0)
    _, load = local._inputs(gl, bg, seen, gaps, discovery, np.ones(5), depth, bp[keep], None, skew, sharing)
    indices, direct = load(0)
    np.testing.assert_array_equal(at, indices)
    for sample in (managed, direct):
        np.testing.assert_array_equal(sample.bp, [1, 28, 80, 92])
        np.testing.assert_allclose(sample.block.gaps, [.013, 0., .001], **_TOL)
        np.testing.assert_allclose(sample.block.heterozygote_skew, .4 * seen[:, at], **_TOL)
        # Lag 64 across a missing cell lies outside support. Passing through
        # the missing site itself preserves the role, the next edge resets it.
        # One Poisson tag at each end, shared versus two private.
        def common(s):
            return s/(s+(1-s)**2)
        np.testing.assert_allclose(sample.block.persistence, [[0., common(.8)*2/4, 1., 0.],
                                   [0., 0., common(.4)*4/6, common(.9)*4/5], [0., 1., 1., 1.]], **_TOL)


@pytest.mark.parametrize("rate", [0., .13, 1.])
def test_outlier_dilutes_the_heterozygote_contrast_once(rate):
    raw = np.array([[[.5, .8, .3], [.3, .2, .6], [.5, 0., .3]]])
    q = np.broadcast_to([.1, .3, .6], raw.shape)
    s = np.array([[-.4, .7, 0.]])
    with np.errstate(divide="ignore"):
        block = local.LocalBlock(np.log(raw)-1200., q, np.ones(s.shape, bool), np.zeros(2),
                                 heterozygote_skew=s, persistence=np.array([[0., .8, .5]]))
    mixed = local._mixed(block, rate)
    for sign in (-1, 1):
        target = (1-rate)*raw[..., 1]*(1+sign*s) + rate*(q*raw).sum(-1)
        actual = np.exp(1200.+mixed.log_gl[..., 1]) * (1+sign*mixed.heterozygote_skew)
        np.testing.assert_allclose(actual, target, **_TOL)


def test_reverse_edges_swap_alleles_and_keep_only_joint_role_support():
    seen = np.array([[True, False, True, True], [True]*4])
    gl = np.broadcast_to([-.8, 0., -.8], (*seen.shape, 3))
    s = np.array([[.7, .1, -.3, -.7], [.2, 0., .4, .2]])
    rho = np.array([[0., 1., .6, 0.], [0., 0., .3, 0.]])
    raw = local.LocalBlock(gl, np.full_like(gl, 1/3), seen, np.array([.2, 0., .01]),
                           row_room=17, heterozygote_skew=s, persistence=rho)
    swap = np.array([True, False, False, True])
    block, axis = local_blocks.prepare_block(raw, swapped=swap)
    assert block.row_room == 17
    np.testing.assert_array_equal(axis.site_index, [3, 2, 1, 0])
    np.testing.assert_array_equal(axis.sites(axis.unoriented), [False, True, False, True])
    expected = np.where(seen, np.where(swap, -s, s), 0.)
    np.testing.assert_allclose(axis.samples(block.heterozygote_skew), expected[:, ::-1], **_TOL)
    np.testing.assert_allclose(axis.samples(block.persistence), np.c_[np.zeros(2), rho[:, :0:-1]], **_TOL)


def test_partial_depth_is_unmeasured_even_when_the_sum_is_zero():
    from haploom.read_overlap import cell_depth

    x = np.array([[[-1, 1], [1, -1], [-1, -1], [0, 0], [3, 4]]], np.int32)
    np.testing.assert_array_equal(cell_depth(x), [[-1, -1, -1, 0, 7]])


def test_molecular_edges_depend_only_on_the_two_observed_ends():
    positions = np.array([1, 176, 351])
    d = np.array([[1, 0, 1], [1, -1, 1], [1, 0, 1]])
    gl = np.zeros((*d.shape, 3))
    raw = local.LocalBlock(gl, np.full_like(gl, 1/3), d>0, np.zeros(2), heterozygote_skew=.9*np.ones_like(d))
    upper = np.array([175, 350])
    weights = np.array([[2/3, 1/3], [2/3, 1/3], [0., .5]])
    b = local._linked(raw, d, positions, (upper, weights))
    # Losing the middle base cannot rule out a surviving molecule.
    # A non-discovery marker is absent in the initial local projection
    # and retained, unobserved, on the chromosome feedback axis.
    np.testing.assert_allclose(b.persistence[:, -1], [3/7, 3/7, 2/3], **_TOL)
    ends = raw.observed[:, ::2]
    thin = local.LocalBlock(gl[:, ::2], raw.background[:, ::2], ends, np.zeros(1),
                            heterozygote_skew=.9*np.ones_like(ends))
    paired = local._linked(thin, d[:, ::2], positions[::2], (upper, weights))
    np.testing.assert_allclose(paired.persistence[:, -1], b.persistence[:, -1], **_TOL)


def test_pilot_rebuilds_edges_for_validation_rows_and_physical_guards(monkeypatch):
    n, width = 15, 12
    bp = 10*np.arange(width)
    depth = (1+np.arange(n)[:, None]) + np.arange(width)
    skew = .01*depth
    observed = depth > 0
    gl = np.broadcast_to([0., -.6, -1.], (n, width, 3))
    sharing = SimpleNamespace(upper_bp=np.array([10, 20]), reach_bp=np.full(n, 10),
                              weights=np.column_stack((.03*np.arange(1, n+1), np.zeros(n))))
    base = local.LocalBlock(gl, np.full_like(gl, 1/3), observed, np.zeros(width-1), heterozygote_skew=skew)
    data = local._projected(base, depth, bp, None, sharing)
    train, test = local._holdout(depth, observed)
    training, held, subset = local._split(data)
    np.testing.assert_array_equal(subset, test)
    for block, rows in ((training, train), (held, test)):
        np.testing.assert_allclose(block.persistence, data.block.persistence[rows], **_TOL)
        np.testing.assert_allclose(block.depth_weight, data.block.depth_weight[rows], **_TOL)
        np.testing.assert_allclose(block.loss_geometry[-1], data.block.loss_geometry[-1][rows], **_TOL)
        np.testing.assert_allclose(block.heterozygote_skew, skew[rows], **_TOL)
    mixed = local._mixed(held, local.STRICT_RATE)
    # Probe the real pilot with one fixed, unambiguous two-row training panel.
    panel = np.tile(np.arange(2)[:, None], (1, width))
    candidate = SimpleNamespace(panel=panel, frequency=np.full(2, .5))
    model = ProbabilityRows(search=SimpleNamespace(candidates=[candidate]), tied=1, tied_evidence=None,
                            alt_probability=panel.astype(float), row_orientation=np.ones_like(panel),
                            orientation_groups=np.zeros_like(panel))
    monkeypatch.setattr(local, "_release", lambda *args: model)
    blocks = []
    original = local_copy.copying

    def capture(block, *args, **kwargs):
        blocks.append(block)
        return original(block, *args, **kwargs)

    monkeypatch.setattr(local_copy, "copying", capture)
    _, live, known, absent, _ = local._pilot_prediction(local._Validation(data))
    assert live.all()
    np.testing.assert_allclose((known+absent).sum(-1), 1., **_TOL)
    assert len(blocks) == 2
    for b, positions in zip(blocks, ([0, 1, 10, 11], [4, 5, 6, 7]), strict=True):
        context = np.broadcast_to(np.isin(np.arange(width), positions), b.observed.shape)
        np.testing.assert_array_equal(b.observed, context)
        np.testing.assert_allclose(b.heterozygote_skew, np.where(context, mixed.heterozygote_skew, 0.), **_TOL)
        expected = np.ones(b.observed.shape)
        expected[:, [0, positions[0]]] = 0.
        for left, right in zip(positions, positions[1:]):
            weight = sharing.weights[test, 0] if right == left+1 else 0.
            expected[:, right] = weight/(weight+(1-weight)**2)*depth[test, left]/depth[test, right]
        np.testing.assert_allclose(b.persistence, expected, **_TOL)

    # The guard erases every predictive flank for these samples, but
    # the original AD, observation mask and training fit are unchanged.
    empty = replace(data, reach_bp=np.full(n, bp[-1]))
    mixed_reach = data.reach_bp.copy()
    mixed_reach[test[0]] = bp[-1]
    _, use, *_ = local._pilot_prediction(local._Validation(replace(data, reach_bp=mixed_reach)))
    assert not use[0].any() and use[1:].all()
    def unused(*args):
        pytest.fail("training without any independent context")
    monkeypatch.setattr(local, "_release", unused)
    scores = local._strict_fit(local._Validation(empty))
    assert scores.observed == scores.informative == 0
    assert not local.estimate_outliers([scores]).estimated
