"""Conditional chromosome count checks with explicit diploid and donor histories."""

from scipy.special import logit
from tests.haploom.bit_fixtures import ProbabilityRows, donor_logs
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from haploom.local import LocalResult
from haploom.path_data import prepare_data
from haploom.path_novelty import _donor, _fractions, novelty
from haploom.path_search import Panel, prepare


def _close(actual, expected):
    # The direct products and the log-domain recurrence are summed in
    # different orders. This tolerance is well below a useful log contrast.
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9, equal_nan=False)


def _fixture(order=(0, 1, 2), *, flip=False, impossible=False, signed=False, copies=1, independent=False):
    gl = np.array([[[.8,.1,.2], [.3,.9,.1], [1.,.2,.5], [.1,.8,.2]],
                   [[.1,.3,.7], [.2,.6,.1], [.2,.8,.4], [.6,.4,.3]],
                   [[.8,.5,.2], [.4,.1,.1], [.7,.9,.1], [.8,.2,.2]]])
    if impossible:
        gl[0, 2:, 0] = 0.
        gl[1, 2, 2] = 0.
    gl = np.tile(gl, (copies, 1, 1))
    n = len(gl)
    q = np.broadcast_to([.1,.5,.4], gl.shape)
    if flip:
        gl, q = gl[..., ::-1], q[..., ::-1]
    skew = np.array([[.8, .73, -.6, .5], [-.7, .2, .68, -.9], [.1, .83, .3, .2]])
    curve = SimpleNamespace(upper_bp=np.array([1]), reach_bp=np.ones(n, int),
                            weights=np.tile([[.9], [.45], [1.]], (copies, 1)))
    skew = np.tile(skew, (copies, 1))
    with np.errstate(divide="ignore"):
        data = prepare_data(np.log(gl), q, np.ones((n, 4), bool), np.arange(4),
                            depth=np.full((n, 4), 5), outlier=0.,
                            heterozygote_skew=-skew if flip else skew,
                            sharing=curve if signed else None)
    blocks = []
    # Two different paths alias the first local row. Other rows of this
    # block share one sign. On the right their continuation is distinct.
    for b, bits in enumerate(([[.85,.25],[.05,.91]], [[0.,0.],[0.,1.],[1.,1.]])):
        p = np.asarray(bits)
        fail = np.array([.21, .03]) if b == 0 else np.zeros(2)
        keep = np.full_like(p, .73 if b == 0 else 1.)
        release = ProbabilityRows(
            alt_probability=1.-p if flip else p,
            failure_probability=fail, row_orientation=keep, calls=np.full_like(p, -1),
            orientation_groups=np.zeros_like(p, dtype=np.int64))
        if independent and b == 0:
            # Slots 0 and 1 share one row, while 2 is an independent
            # partner. Both orientation sums contribute in one cell.
            release.orientation_groups[1] = 1
            keep[1] = .61
        blocks.append(LocalResult(2*b, 2*b+2, np.arange(2*b, 2*b+2), None, release))
    grid = prepare(data, blocks, np.array([0., 0., .01, .01]), .07, map)
    rows = np.array([[0, 0, 1], [0, 1, 2]])[:, order]
    panel = Panel(rows, np.array([.25, .55, .20])[list(order)], 0., np.zeros(n), True, 1)
    return data, tuple(blocks), grid, panel, np.array([0., .01, 0.])


def _emissions(data, blocks, panel):
    """Integrate original pair uncertainty without calling either scoring kernel.

    Average every group sign and possible row redraw before summing
    over the physical read-origin trajectories.
    """
    n, width = data.observed.shape
    k = len(panel.frequency)
    out = np.zeros((n, width, k+1, k+1))
    for b, block in enumerate(blocks):
        rel = block.selected
        for col, t in enumerate(block.indices):
            p = rel.alt_probability[:, col]
            _, first, group = np.unique(rel.orientation_groups[:, col],
                                        return_index=True, return_inverse=True)
            keep = rel.row_orientation[first, col]
            failure = rel.failure_probability[col]
            q = data.background[:, t]
            g = np.exp(data.log_ratio[:, t])
            h = g[:, 1]*data.heterozygote_skew[:, t]
            for signs in product((False, True), repeat=len(keep)):
                weight = np.prod(np.where(signs, 1.-keep, keep))
                sign = np.asarray(signs)[group]
                for lost, draw in product(range(-1, len(p)), (0, 1)):
                    chance = weight*((1-failure)/2 if lost < 0 else failure/(2*len(p)))
                    bits = np.where(sign, 1.-p, p)
                    if lost >= 0:
                        bits[lost] = draw
                    alt = np.column_stack((np.tile(bits, (n, 1)), q[:, 2]+q[:, 1]/2))
                    a, c = alt[:, :, None], alt[:, None, :]
                    likelihood = (((1.-a)*(1.-c))*g[:, 0, None, None] +
                                  ((1.-a)*c)*(g[:, 1]+h)[:, None, None] +
                                  (a*(1.-c))*(g[:, 1]-h)[:, None, None] +
                                  (a*c)*g[:, 2, None, None])
                    for i in range(len(bits)):
                        likelihood[:, i, i] = (1.-bits[i])*g[:, 0] + bits[i]*g[:, 2]
                    likelihood[:, -1, -1] = (g*q).sum(1)
                    index = np.r_[panel.paths[b], len(bits)]
                    out[:, t] += chance*likelihood[:, index[:, None], index]
    return out


def _enumerate(data, blocks, grid, panel, gaps, *, copies=1, physical=None, allow_loss=True):
    """Replace a site and score all ordered diploid histories *from scratch*."""
    k, n = 3, len(data.observed)
    p = np.r_[(1-grid.mass)*panel.frequency, grid.mass]
    transition = (1-grid.reset[0])*np.eye(k+1) + grid.reset[0]*p
    initial = np.outer(p, p)
    donor, oriented, keep, groups, failures = [], [], [], [], []
    for b, block in enumerate(blocks):
        rel = block.selected
        alias = np.r_[panel.paths[b], len(rel.calls)]
        fail = rel.failure_probability
        failures.extend(fail)
        bit = rel.alt_probability
        marginal = rel.row_orientation*bit + (1.-rel.row_orientation)*(1.-bit)
        donor.extend(marginal[alias[:-1]].T)
        oriented.extend(bit[alias[:-1]].T)
        keep.extend(rel.row_orientation[alias[:-1]].T)
        groups.extend(rel.orientation_groups[alias[:-1]].T)
    original = _emissions(data, blocks, panel)
    # Enumerate the 16 possible sequences of read origins, independently
    # of the two biological ancestry histories. A flat map can still swap roles.
    role = np.asarray(list(product((0, 1), repeat=4)), bool)
    rho = data.persistence[:, None, 1:]
    role_mass = .5*np.prod((1.+np.where(np.diff(role, axis=1), -rho, rho))/2., axis=2)

    def histories(cell):
        data = np.where(role[None, :, :, None, None], cell[:, None].swapaxes(-1, -2), cell[:, None])
        left, right = initial*data[:, :, 0]*data[:, :, 1], data[:, :, 2]*data[:, :, 3]
        return np.einsum("nr,nrij,ik,jl,nrkl->n", role_mass, left, transition, transition, right)
    donor, oriented, keep = np.asarray(donor), np.asarray(oriented), np.asarray(keep)
    support = np.zeros((n, k))
    contrast = np.empty(k)
    for f in range(k):
        alleles = np.empty((4, k, 2))
        conditional = np.empty((4, k))
        for t, fail in enumerate(failures):
            q = data.background[:, t]
            same = groups[t] == groups[t][f]
            conditional[t] = np.where(same, oriented[t], donor[t])
            g = np.exp(data.log_ratio[:, t])
            total = np.zeros((k, 3))
            for flip, weight in enumerate((keep[t, f], 1-keep[t, f])):
                bits = np.where(same, 1-oriented[t] if flip else oriented[t], donor[t])
                marginal = np.column_stack((np.tile(bits, (n, 1)), q[:, 2] + q[:, 1]/2))
                scores = []
                for a in range(3):  # 0, 1 and shared loss
                    cell = original.copy()
                    for order in (1, -1):
                        replacement = np.zeros_like(marginal)
                        for row, draw in product(range(-1, k), (0, 1)):
                            prob = (1-fail)/2 if row < 0 else fail/(2*k)
                            other = marginal.copy()
                            if row >= 0:
                                other[:, row] = draw
                            bit = draw if row == f and a != 2 else a
                            lo, hi = (bit, bit+1) if a != 2 else (0, 2)
                            prediction = (1-other)*g[:, lo:lo+1] + other*g[:, hi:hi+1]
                            if a != 2:
                                mark = g[:, 1]*data.heterozygote_skew[:, t]
                                prediction += order*mark[:, None]*(other-bit)
                            prediction[:, f] = g[:, 2*bit] if a != 2 else 0.
                            replacement += prob*prediction
                        if order == 1:
                            cell[:, t, f, :] = replacement
                        else:
                            cell[:, t, :, f] = replacement
                    scores.append(histories(cell))
                support[:, f] += weight*abs(np.log(scores[1]/scores[0]))
                joint = np.prod(scores, axis=1)**copies
                for j in range(k):
                    total[j] += weight*(joint[[1, 0, 2]] if same[j] and flip else joint)
            if physical is not None:
                physical[t, f] = total[f]
            # Independent calculation on the likelihood scale. One
            # shared loss competes with the physical bit at odds 1/L.
            alleles[t] = total[:, :2] + total[:, 2:]/len(alleles) if allow_loss else total[:, :2]
        # All map distance lies at the central gap. Conditional on
        # at least one redraw the two donors are independent there,
        # including the possibility that they are the same donor.
        reset = np.array([0., 1., 0.])
        donors = np.flatnonzero(np.arange(k) != f)
        paths = np.array(list(product(donors, repeat=4)))
        # Equal ancestral sources. The fitted frequencies already set
        # the two copying paths in the carrier model above.
        prior = np.ones_like(panel.frequency)
        prior[f] = 0.
        prior /= prior.sum()
        chain = prior[paths[:, 0]] * np.prod(
            (1-reset)*(paths[:, :-1] == paths[:, 1:]) + reset*prior[paths[:, 1:]], axis=1)
        alt = conditional[np.arange(4), paths]
        cell = alleles[np.arange(4), paths]
        same = (1-alt)*cell[..., 0] + alt*cell[..., 1]
        target = conditional[:,f]
        own = (1.-target)*alleles[:,f,0] + target*alleles[:,f,1]
        contrast[f] = np.log(own.prod() / (same.prod(-1) @ chain))
    return contrast, support


@pytest.mark.parametrize("impossible", [False, True])
@pytest.mark.parametrize("signed", [False, True])
def test_focal_substitution_against_every_donor_history(impossible, signed):
    args = _fixture(impossible=impossible, signed=signed)
    expected, support = _enumerate(*args)
    result = novelty(*args)
    _close(result.contrast, expected)
    _close(result.support, support)
    _close(result.concentration, support.max(axis=0)/support.sum(axis=0))
    np.testing.assert_array_equal(result.single, result.concentration > .5)
    order = [1, 2, 0]
    renamed = _fixture(order, flip=True, impossible=impossible, signed=signed)
    msg = renamed[2].messages(renamed[3], flanks=True)
    other = novelty(*renamed, messages=msg)
    _close(other.contrast, expected[order])
    _close(other.support, support[:, order])


@pytest.mark.parametrize("signed", [False, True])
def test_a_supplied_donor_cannot_replace_a_bit_by_loss_of_the_copy(signed):
    from haploom.path_novelty import conditional, origin_contrasts

    args = _fixture(signed=signed)
    expected = np.empty((4, 3, 3))
    raw, _ = _enumerate(*args, physical=expected, allow_loss=False)
    _close(origin_contrasts(*args), raw)
    evidence = conditional(*args[:4])[0]
    measured = np.exp(evidence[:, :, [3, 4, 2]])
    # The centered implementation removes a common normalizer. Recover
    # the physical probabilities up to that scalar and verify a cell
    # on which loss would substitute a different value for a real bit.
    _close(measured/measured.sum(-1, keepdims=True), expected/expected.sum(-1, keepdims=True))
    assert np.any(expected[:, :, 2:] > 1.01*expected[:, :, :2])


def test_shared_loss_exposes_different_surviving_partners_on_a_flat_map():
    from haploom import chromosome
    from haploom.path_novelty import conditional, origin_contrasts
    from haploom.path_search import fit

    sites = np.arange(21)
    words = np.array([sites*0, sites*0+1, sites % 2], dtype=np.int8)
    # Founder zero is absent at the middle site. Its two partners have
    # opposite alleles there. No single replacement bit explains both.
    partners = np.repeat([1, 2], 4)
    dosage = words[0]+words[partners]
    dosage[:,10] = 2*words[partners,10]
    gl = np.where(dosage[...,None] == np.arange(3), 0., -7.)
    data = prepare_data(gl, np.broadcast_to([.25,.5,.25],gl.shape), dosage >= 0,
                        sites+1, depth=np.full_like(dosage,12), outlier=.001)
    release = chromosome._Selected(words, logit(words.astype(float)), logit(np.ones_like(words,float)),
                                   np.broadcast_to(np.arange(3)[:,None],words.shape), np.zeros(len(sites)))
    blocks = [LocalResult(0,len(sites),sites,None,release)]
    grid = prepare(data,blocks,np.zeros(len(sites)),.005,map)
    panel = fit(grid,np.arange(3)[None,:])
    gaps = np.zeros(len(sites)-1)
    scores = conditional(data,blocks,grid,panel)[0][:,0]
    assert scores[10,2] > scores[10,:2].max()+1.
    # Only two intact donor histories on a plateau, equally likely.
    def ratio(cells):
        support = cells[sites,words].sum(axis=1)
        return support[0] - np.logaddexp(*support[1:]) + np.log(2.)

    args = data,blocks,grid,panel,gaps
    _close(novelty(*args).contrast[0], ratio(np.logaddexp(scores[:,:2], scores[:,2:3]-np.log(len(sites)))))
    _close(origin_contrasts(*args)[0], ratio(scores[:,:2]))


def test_donor_descriptors_need_only_the_local_rows_and_bin_geometry():
    from dataclasses import replace
    from haploom.path_novelty import conditional, descriptors

    data, blocks, _, panel, _ = _fixture(signed=True, independent=True)
    grid = prepare(data, blocks, np.array([0., .01, .02, .02]), .07, map)
    paths = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 2]])
    # Reassign a row within block one, then keep both sites of block two together.
    geometry = SimpleNamespace(starts=grid.starts, spans=grid.spans)
    values, groups = descriptors(blocks, geometry, paths)
    _, pooled_values, pooled_groups, _ = conditional(data, blocks, grid, replace(panel, paths=paths), targets=1)
    _close(values, pooled_values)
    np.testing.assert_array_equal(groups, pooled_groups)
    for site, rows in enumerate(paths[[0, 1, 2, 2]]):
        release = blocks[site//2].selected
        p = release.alt_probability[rows, site%2]
        keep = release.row_orientation[rows, site%2]
        alt = keep*p + (1.-keep)*(1.-p)
        _close(np.exp(values[site]), np.column_stack((1.-alt, alt, 1.-p, p)))
        np.testing.assert_array_equal(groups[site], release.orientation_groups[rows, site%2])
    order = np.arange(30) % 3
    expanded, signs = descriptors(blocks, geometry, paths[:, order])
    _close(expanded, values[:, order])
    np.testing.assert_array_equal(signs, groups[:, order])


def test_substitution_after_contracting_a_large_dictionary():
    from dataclasses import replace

    data, blocks, _, panel, gaps = _fixture(impossible=True, signed=True)
    # At the second block some unused pure REF rows have zero likelihood.
    # The fitted rows have positive mass, including a shared local name.
    names = np.array([17, 2, 29])
    for block in blocks:
        rel = block.selected
        p = np.zeros((30, 2))
        p[names[:len(rel.calls)]] = np.clip(rel.alt_probability, .04, .96)
        rel.alt_probability = p
        rel.row_orientation = np.broadcast_to(rel.row_orientation[0], p.shape)
        rel.orientation_groups = np.zeros_like(p, dtype=np.int64)
        rel.calls = np.full_like(p, -1)
    panel = replace(panel, paths=names[panel.paths])
    grid = prepare(data, blocks, np.cumsum(np.r_[0., gaps]), .07, map)
    args = data, blocks, grid, panel, gaps
    contrast, support = _enumerate(*args)
    for targets in (1, 3):
        result = novelty(*args, targets=targets)
        _close(result.contrast, contrast[:targets])
        _close(result.support, support[:, :targets])


def test_private_support_is_reported_on_the_current_axis():
    from haploom.path_search import _private_support

    data, blocks, grid, panel, gaps = _fixture((1, 2, 0), signed=True)
    expected, support = _enumerate(data, blocks, grid, panel, gaps)
    record = _private_support(grid, blocks, data, gaps, panel)
    # An independent word has probability 1/(2*3). Two copies of left
    # label zero diverge. Only forward inheritance without either redraw
    # rules this out, with mass .5 (direction) * .5 (shared) * stay**2.
    # Removing the singleton leaves that same divergence on both sides.
    stay = 1.-grid.reset[0]
    relative = np.where(panel.paths[0] == 0, 1.-.25*stay**2, 1.)
    price = np.log(12./relative)  # count cost (3+1)/(3-1) times six labels
    _close(record["row_costs"], price)
    _close(record["private_margin"], (expected-price).min())
    _close(record["critical_multiplier"], (expected/price).min())
    _close(record["max_person_fractions"], support.max(axis=0)/support.sum(axis=0))
    _close(record["row_contrasts"], expected)
    assert record["opposed_rows"] == np.flatnonzero(expected < price-1.e-7).tolist()


def test_conditional_copying_gain_after_omitting_each_sample():
    from haploom.path_search import _count_evidence

    a = np.array([-8., -6., -5., -2.])
    b = np.array([-5., -5., -6., -7.])
    correction = -.75
    large = SimpleNamespace(log_likelihood=a, score=a.sum()+correction)
    small = SimpleNamespace(log_likelihood=b, score=b.sum())
    report = _count_evidence(large, small, -1., None)
    deleted = [np.delete(a-b, i).sum()+correction for i in range(len(a))]
    _close(report["omission_range"], [min(deleted), max(deleted)])
    covariance = (len(a)*np.eye(len(a))-1.)/(len(a)+1)
    _close(report["weight_sd"]**2, (a-b) @ covariance @ (a-b))
    assert min(deleted) < 0 < max(deleted)


def test_reversal_mixes_only_partners_in_the_focal_group():
    args = _fixture(signed=True, independent=True)
    expected, support = _enumerate(*args)
    result = novelty(*args)
    _close(result.contrast, expected)
    _close(result.support, support)


def test_orientation_is_shared_across_sample_batches():
    # Replicate the three carriers enough to span two sample jobs. The
    # exact comparison multiplies the carrier likelihoods before mixing
    # the signs, even when copies land in different batches.
    copies = 23
    expected, support = _enumerate(*_fixture(signed=True), copies=copies)
    result = novelty(*_fixture(signed=True, copies=copies))
    _close(result.contrast, expected)
    _close(result.support, np.tile(support, (copies, 1)))


def test_shared_mosaic_uses_relative_genetic_distance():
    gaps = np.array([0., 50., 150., 0.])
    _close(_fractions(gaps), [0., .25, .75, 0.])
    _close(_fractions(gaps*1.e-5), _fractions(gaps))
    _close(_fractions(np.zeros(4)), 0.)
    _close(_fractions(np.ones(1_000_000)).sum(), 1.)


@pytest.mark.parametrize("gaps", [[1., 3., 2.], [1., 0., 4.], [0., 0., 0.]])
def test_one_rate_across_all_junctions_against_exact_history_integrals(gaps):
    # Enumerate which intervals have any redraw. Expand each positive
    # interval factor (1-exp(-r*g)), then integrate each exponential
    # exactly against exp(-r). A redraw may pick the same donor again.
    g = _fractions(np.array(gaps))
    alt = np.array([[.25, .1, .7], [.1, .85, .2], [.6, .65, .05], [.9, .5, .8]])
    like = np.array([[.2, .9], [.3, .1], [.1, .75], [1., .25]])
    obs = (1.-alt)*like[:, :1] + alt*like[:, 1:]
    mass = 0.
    for mask in product((0, 1), repeat=len(g)):
        if any(mask) != bool(g.sum()):
            continue
        selected = np.array(mask, bool)
        intact = g[~selected].sum()
        prior = sum((-1)**sum(sub)/(1.+intact+g[selected] @ sub)
                    for sub in product((0, 1), repeat=sum(mask)))
        if any(mask):
            prior *= 2.  # P(at least one redraw) = 1/2.
        for labels in product((1, 2), repeat=1+sum(mask)):
            sources = np.take(labels, np.cumsum((0, *mask)))
            mass += prior * obs[np.arange(len(obs)), sources].prod() / 2**len(labels)

    pooled = np.zeros((4, 1, 6))
    pooled[:, 0, :2] = pooled[:, 0, 3:5] = np.log(like)
    alleles = donor_logs(alt)
    groups = np.broadcast_to(np.arange(3), alt.shape)
    expected = np.log(obs[:, 0].prod()/mass)
    for order in (slice(None), slice(None, None, -1)):
        # Use the same contiguous read-only layout as production.
        args = [np.ascontiguousarray(a[order]).view() for a in (pooled, alleles, groups, g)]
        for a in args:
            a.flags.writeable = False
        _close(_donor(*args, 0), expected)


@pytest.mark.parametrize("first", [1.e-250, 1.e-45, .3])
def test_supported_donor_change_at_a_short_gap(first):
    # The first observation requires donor 1, the second requires donor 2.
    # The last marker is uninformative. Under exponential mixing, the
    # probability of any change opportunity in the first gap given at
    # least one overall is 2g/(1+g). The two labels contribute 1/4.
    pooled = np.zeros((3, 1, 6))
    pooled[0, 0, 1] = pooled[1, 0, 0] = -3000.
    alt = np.broadcast_to([.5, 0., 1.], (3, 3))
    args = [pooled, donor_logs(alt),
            np.tile(np.arange(3), (3, 1)), np.array([first, 1.-first])]
    for a in args:
        a.flags.writeable = False
    _close(_donor(*args, 0), np.log(2.) + np.log1p(first) - np.log(first))


@pytest.mark.parametrize("small", [1.e-9, 1.e-38])
def test_rare_pair_mass_against_complete_substitution(small):
    # The central row can be negligible as a homozygote while still
    # contributing as a partner. Check both sides of that distinction.
    from dataclasses import replace

    data, blocks, grid, panel, gaps = _fixture(signed=True, independent=True)
    panel = replace(panel, frequency=np.array([.7-small, small, .3]))
    args = data, blocks, grid, panel, gaps
    expected, support = _enumerate(*args)
    result = novelty(*args)
    _close(result.contrast, expected)
    _close(result.support, support)


def test_relative_orientation_identifies_distinct_bits_without_naming_them():
    n, width = 8, 6
    gl = np.broadcast_to(np.log([.004, 1., .004]), (n, width, 3))
    q = np.broadcast_to([.25, .5, .25], gl.shape)
    seen = np.ones((n, width), bool)
    data = prepare_data(gl, q, seen, np.arange(width), depth=seen*8, outlier=0.)
    panel = Panel(np.array([[0, 1]]), np.full(2, .5), 0., np.zeros(n), True, 1)

    def score(keep, together):
        p = np.repeat([[0.], [1.]], width, axis=1)
        release = ProbabilityRows(calls=np.full(p.shape, -1), alt_probability=p,
                                  failure_probability=np.zeros(width), row_orientation=np.full_like(p, keep),
                                  orientation_groups=np.zeros(p.shape, int) if together else p.astype(int))
        blocks = [LocalResult(0, width, np.arange(width), None, release)]
        grid = prepare(data, blocks, np.zeros(width), .01, map)
        return novelty(data, blocks, grid, panel, np.zeros(width-1))

    fixed = score(1., True)
    assert np.all(fixed.contrast > 0.)
    joint = score(.5, True)
    _close(joint.contrast, fixed.contrast)
    _close(joint.support, fixed.support)
    _close(score(.5, False).contrast, 0.)


@pytest.mark.parametrize("signed", [False, True])
def test_conditional_challenge_uses_the_same_contrast_as_all_paths(signed):
    args = _fixture(signed=signed)
    reference = novelty(*args)
    for i in range(3):
        order = [i] + [j for j in range(3) if j != i]
        moved = _fixture(order, signed=signed)
        trial = novelty(*moved, targets=1)
        _close(trial.contrast, reference.contrast[[i]])
        _close(trial.support, reference.support[:, [i]])
        np.testing.assert_array_equal(trial.single, reference.single[[i]])


@pytest.mark.parametrize("owned", [False, True])
def test_novelty_releases_all_borrowed_cpu_and_ram_after_last_donor(owned):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from dataclasses import replace
    from functools import partial
    from haploom.resources import NodeBudget, _ordered, _workers, _workload

    data, blocks, grid, panel, gaps = _fixture(signed=True)
    expected = novelty(data, blocks, grid, panel, gaps)
    budget = NodeBudget(1, 16 << 20, resident_bytes=0)
    slot = 1 << 20
    with _workload(budget, 1, budget.capacity, 5.) as client, _workers(client, ThreadPoolExecutor(1)) as team:
        with (client.setup(workspace=slot) if owned else nullcontext()):
            mapping = partial(_ordered, team, client, scratch=slot, owner_bytes=slot if owned else None)
            result = novelty(data, blocks, replace(grid, map_work=mapping), panel, gaps)
            _close(result.contrast, expected.contrast)
            assert budget.snapshot().cpus == int(owned)
            assert budget.snapshot().active_bytes == int(owned)*slot
        assert budget.snapshot().reserved_bytes == 0


def test_neutral_observation_still_transfers_the_read_origin():
    from dataclasses import replace

    data, blocks, _, panel, gaps = _fixture(signed=True)
    gl, skew = data.log_ratio.copy(), data.heterozygote_skew.copy()
    gl[:, 1], skew[:, 1] = 0., 0.
    scores = []
    for incoming in (1., .35):
        rho = data.persistence.copy()
        rho[:, 1] = incoming
        changed = replace(data, log_ratio=gl, heterozygote_skew=skew, persistence=rho)
        grid = prepare(changed, blocks, np.cumsum(np.r_[0., gaps]), .07, map)
        args = changed, blocks, grid, panel, gaps
        expected, support = _enumerate(*args)
        result = novelty(*args)
        _close(result.contrast, expected)
        _close(result.support, support)
        scores.append(result.contrast)
    # A genuine change in physical exchange must survive the identity optimization.
    assert np.max(np.abs(scores[0]-scores[1])) > 1.e-5


@pytest.mark.parametrize("persistence", [.47, 1.])
def test_long_role_run_agrees_with_exact_partition_of_plateau(persistence):
    """An ancestry plateau may be evaluated as one or many bin transfers."""
    from dataclasses import replace
    from haploom.path_data import block_scores, marginal_scores

    width = 144
    sites = np.arange(width)
    gl = np.broadcast_to(np.log([.31, .92, .48]), (2, width, 3))
    bg = np.broadcast_to([.17, .51, .32], gl.shape)
    data = prepare_data(gl, bg, np.ones(gl.shape[:2], bool), sites,
                        depth=np.full(gl.shape[:2], 4), outlier=.01)
    # With no exchange the full run's possible odds span exceeds the
    # linear range. Alternating observations keep both roles relevant.
    skew = np.tile([[.93, -.93], [-.88, .88]], (1, width//2))
    rho = np.full_like(skew, persistence)
    rho[:, 0] = 0.
    data = replace(data, heterozygote_skew=skew, persistence=rho)
    p = np.broadcast_to([[.06], [.88]], (2, width))
    release = ProbabilityRows(alt_probability=p, calls=np.full_like(p, -1),
                              row_orientation=np.full_like(p, .83),
                              orientation_groups=np.zeros_like(p, dtype=np.int64),
                              failure_probability=np.full(width, .025))
    block = LocalResult(0, width, sites, None, release)
    grid = prepare(data, [block], np.zeros(width), .04, map)
    cuts = np.arange(0, width+1, 12)
    transfer = block_scores(data, release, sites, cuts)
    bins = len(cuts)-1
    parts = replace(grid, starts=cuts[:-1], spans=np.array([[0, bins]]),
                    reset=np.zeros(bins-1), rows=np.full(bins, len(p)),
                    offsets=np.arange(bins+1)*(len(p)+1)**2,
                    transfer=transfer.reshape(2, -1, 2),
                    pair=marginal_scores(transfer).reshape(2, -1))
    # Thirty chromosome slots share two local alleles. Replacing a slot
    # frees only that slot, including when the partner is a local alias.
    panel = Panel(np.tile([[0, 0, 1]], (1, 10)), np.full(30, 1./30), 0., np.zeros(2), True, 1)
    expanded = replace(panel, paths=np.repeat(panel.paths, bins, axis=0))
    for targets in (None, 1):
        whole = novelty(data, [block], grid, panel, np.zeros(width-1), targets=targets)
        split = novelty(data, [block], parts, expanded, np.zeros(width-1), targets=targets)
        _close(whole.contrast, split.contrast)
        _close(whole.support, split.support)


def test_connection_price_conserves_probability_under_reflection_and_unused_names():
    from haploom.path_search import _private_prices

    donors = np.array([[0, 1, 1, 2, 1], [1, 0, 1, 1, 2]])
    for width in (3, 4):
        grid = SimpleNamespace(rows=np.array([3, width]), spans=np.array([[0, 1], [1, 2]]),
                               reset=np.zeros(1))
        reverse = SimpleNamespace(rows=grid.rows[::-1], spans=grid.spans, reset=grid.reset)
        probability = np.zeros((3, width))
        for a, b in np.ndindex(probability.shape):
            paths = np.column_stack((donors, [a, b]))
            price = _private_prices(grid, paths)[-1]
            _close(price, _private_prices(reverse, paths[::-1, ::-1])[0])
            probability[a, b] = np.exp(np.log(7./5.)-price)
        _close(probability.sum(), 1.)
        # On a plateau, 0→0 conflicts with a singleton continuation
        # whichever side is first. Only the independent half remains.
        _close(probability[0, 0], .5/(3*width))
        if width == 4:
            # A new right label has no peers in reverse. Forward,
            # left names 0 and 2 contradict their sole peer, while
            # the mixed group at 1 already requires independence.
            _close(probability[:, 3], np.array([.75, 1., .75])/12.)


def test_private_word_prices_marginalize_internal_redraws_and_repeated_names():
    from haploom import path_search as search

    grid = SimpleNamespace(rows=np.array([2, 3, 3, 2]), spans=np.array([[0, 1], [1, 3], [3, 4]]),
                           reset=np.array([0., .19, .31]))
    peers = np.array([[0, 0, 0, 1], [0, 0, 1, 2], [0, 1, 2, 0], [1, 0, 0, 1]])
    k = peers.shape[1]+1
    count_cost = np.log((k+1)/(k-1))

    def prior(x):
        return search._path_prior(grid, x) + search._shared_labels(grid, x)[0]

    total = 0.
    for word in product(*(range(n) for n in grid.rows)):
        paths = np.column_stack((peers, word))
        price = search._private_prices(grid, paths)[-1]
        total += np.exp(count_cost-price)
        # Include duplicates in the probability sum. Only distinct
        # complete words admit all k! permutations of an unordered set.
        if not np.any(np.all(peers == paths[:, -1:], axis=0)):
            _close(price, prior(peers)-prior(paths)+np.log(k)+count_cost)
    _close(total, 1.)


@pytest.mark.parametrize("novel", [False, True])
def test_count_prices_the_represented_link_and_a_real_new_word(novel):
    from haploom import chromosome, path_search

    donors = [[0, 1], [1, 0], [1, 1], [2, 1], [1, 2]]
    paths = np.array(donors+[[3 if novel else 0, 0]], np.int64).T.copy()
    letters = np.repeat(np.eye(4, dtype=np.int8), 3, axis=1)
    dosage = 2*np.repeat(np.hstack([letters[part] for part in paths]), [10]*5+[2], axis=0)
    gl = np.where(dosage[..., None] == np.arange(3), 0., -7.)
    seen = np.ones_like(dosage, bool)
    morgans = np.repeat([0., .001], 12)
    data = prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape), seen, 1+np.arange(24),
                        depth=12*seen, outlier=.001, gaps=np.diff(morgans))
    blocks = []
    for i, rows in enumerate(1+paths.max(axis=1)):
        names = letters[:rows]
        label = np.broadcast_to(np.arange(rows)[:, None], names.shape)
        release = chromosome._Selected(names, logit(names.astype(float)), logit(np.ones_like(names, float)),
                                       label, np.zeros(12))
        blocks.append(LocalResult(12*i, 12*i+12, 12*i+np.arange(12), None, release))
    grid = prepare(data, blocks, morgans, .005, map)
    big = path_search.fit(grid, paths)
    small = path_search.fit(grid, paths[:, :-1].copy())
    margin, private = path_search._separation(grid, blocks, data, np.diff(morgans), big, small)
    prices = path_search._private_prices(grid, paths)
    # The ordinary evidence is measured on the same shared-label
    # prior for both arrangements. The private comparison is separate.
    sharing = path_search._shared_labels
    total = big.score-small.score + sharing(grid, paths)[0]-sharing(grid, paths[:, :-1])[0]
    # Price each omission independently by rebuilding its unordered
    # prior. The explicitly proposed word has a separate named price.
    def prior(x):
        n = x.shape[1]
        return path_search._path_prior(grid, x) + sharing(grid, x)[0] - np.log(n*(n+1))

    contrast = novelty(data, blocks, grid, big, np.diff(morgans)).contrast
    odds = [np.exp(prior(np.delete(paths, h, axis=1))-prior(paths)-v)
            for h, v in enumerate(contrast)]
    collective = -np.log(sum(odds))
    specified = min(total, private-prices[-1])
    _close(margin, min(collective, specified))
    if novel:
        assert specified > 1. and margin > path_search._SCORE_TOLERANCE
    else:
        # Under an inherited redraw, exactly one of five donors supplies
        # each side of 0→0. The high-information contrast tends to log(25).
        # As an independent path this conflicts with one peer in either
        # direction, ruling out joint survival of those two copies.
        survive = 1.-grid.reset[0]
        probability = (1.-.5*survive**2)/9.
        _close(prices[-1], np.log((7./5.)/probability))
        _close(specified, np.log(25.*probability/(7./5.)))
        assert margin < -path_search._SCORE_TOLERANCE
    diagnostic = path_search._private_support(grid, blocks, data, np.diff(morgans), big)
    _close(diagnostic["row_costs"], prices)
    delta = np.array(diagnostic["row_contrasts"])-prices
    _close(diagnostic["private_margin"], delta.min())
    assert diagnostic["opposed_rows"] == np.flatnonzero(delta < -1.e-7).tolist()


@pytest.mark.parametrize("reverse,extra", [(False, False), (True, False), (False, True), (True, True)])
def test_private_sequence_is_priced_against_the_other_repaired_words(reverse, extra):
    from haploom import chromosome, path_search as search

    # The smaller panel loses the original link at two cuts. A word in
    # the completed panel is not allowed to donate to its own challenge.
    x = np.array([[0, 0, 1, 2], [1, 2, 0, 0], [3, 0, 1, 2], [1, 2, 3, 0]])
    broken = x[:, :3].copy()
    broken[2:, [0, 1]] = broken[2:, [1, 0]]
    if extra:
        broken[1:, [1, 2]] = broken[1:, [2, 1]]
    if reverse:
        x, broken = x[::-1, ::-1].copy(), broken[::-1, ::-1].copy()
    labels = np.repeat(np.eye(4, dtype=np.int8), 2, axis=1)
    blocks = []
    for i in range(4):
        row = chromosome._Selected(labels, logit(labels.astype(float)), logit(np.ones_like(labels, float)),
                                    np.broadcast_to(np.arange(4)[:, None], labels.shape), np.zeros(8))
        blocks.append(LocalResult(8*i, 8*i+8, 8*i+np.arange(8), None, row))
    dosage = 2*np.repeat(np.hstack([labels[indices] for indices in x]), 5, axis=0)
    gl = np.where(dosage[..., None] == np.arange(3), 0., -8.)
    seen = np.ones_like(dosage, bool)
    axis = np.repeat(np.arange(4)*.005, 8)
    d = prepare_data(gl, np.broadcast_to([.25,.5,.25],gl.shape), seen, 1+np.arange(32),
                     depth=16*seen, outlier=.001, gaps=np.diff(axis))
    g = prepare(d, blocks, axis, .005, map)
    full, damaged = search.fit(g, x), search.fit(g, broken)
    observed = novelty(d, blocks, g, full, np.diff(axis))
    private = observed.contrast-search._private_prices(g, x)
    absent = [i for i, word in enumerate(x.T) if not np.any(np.all(broken == word[:, None], axis=0))]
    assert len(absent) > 1
    gain = search._roster_score(g, full)-search._roster_score(g, damaged)
    margin = min(gain, private[absent].min())
    assert margin > 1.
    for prior in (None, observed):
        actual, contrast = search._separation(g, blocks, d, np.diff(axis), full, damaged, prior)
        _close(actual, margin)
        assert any(np.isclose(contrast, observed.contrast[i], rtol=1.e-8, atol=1.e-9) for i in absent)
