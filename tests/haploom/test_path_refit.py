"""Tiny exact site calculations. The public GLs and flanks contain no founder truth."""

from itertools import product
from types import SimpleNamespace

import numpy as np

from haploom.local import LocalResult
from haploom.path_data import prepare_data
from haploom.path_refit import _extension, _promote, _tile_sites, feedback, refit
from haploom.path_search import Grid, Panel


def _pairs(k, *entries):
    q = np.zeros((len(entries), k+1, k+1))
    for n, weights in enumerate(entries):
        for (i, j), w in weights.items():
            q[n, i, j] += w/2
            q[n, j, i] += w/2
    return q


def _site(q, dosages, owner=None, **kwargs):
    d = np.asarray(dosages)
    if d.ndim == 1:
        d = d[:, None]
    logged = np.where(d[:, :, None] == np.arange(3), 0., np.log(1e-7))
    bg = np.broadcast_to([.3, .2, .5], logged.shape)
    if owner is None:
        owner = np.arange(q.shape[1]-1)
    return refit(q, logged, bg, d >= 0, owner, **kwargs)


def _exact(q, likelihood, bg):
    """Enumerate every configuration and ordered ancestry pair without regrouping."""
    k = q.shape[1]-1
    states = np.array(list(product((0, 1), repeat=k)))
    values = np.zeros((len(q), len(states)))
    f = bg[:, 2] + .5*bg[:, 1]
    for i, j in product(range(k+1), repeat=2):
        if i == k and j == k:
            term = (likelihood * bg).sum(axis=1)[:, None]
        elif max(i, j) == k:
            a = states[:, min(i, j)]
            term = (1-f[:, None])*likelihood[:, a] + f[:, None]*likelihood[:, 1+a]
        else:
            term = likelihood[:, states[:, i]+states[:, j]]
        values += q[:, i, j, None] * term
    mass = values.prod(axis=0)
    return mass @ states / mass.sum()


def test_conflicting_edges_keep_the_same_alleles_after_relabelling():
    # Three mutually opposing pairs cannot all be satisfied. Each extra
    # owner has a weaker opposing edge to owner zero and no unary field.
    k = 7
    anchors = [{(i, i): 1.} for i in range(3)]*2
    edges = [{(0, 1): 1.}, {(0, 2): 1.}, {(1, 2): 1.}]
    leaves = [{(0, i): 1.} for i in range(3, k)]
    q = _pairs(k, *anchors, *edges, *leaves)
    d = np.r_[[0, 2, 2]*2, np.ones(k)]
    ratios = np.r_[np.full(6, .2), np.full(3, .06), np.full(k-3, .09)]
    gl = np.where(d[:, None] == np.arange(3), 1., ratios[:, None])
    bg = np.broadcast_to([.3, .2, .5], gl.shape)
    labels = np.arange(k)
    observed = np.ones((len(q), 1), bool)
    truth = _exact(q, gl, bg)
    assert np.min(np.maximum(truth, 1.-truth)) > .91
    result = refit(q, np.log(gl[:, None]), bg[:, None], observed, labels)
    np.testing.assert_array_equal(result.calls[:, 0], truth > .5)
    swapped = refit(q, np.log(gl[:, None, ::-1]), bg[:, None, ::-1], observed, labels)
    order = np.r_[labels[::-1], k]
    reverse = refit(q[:, order][:, :, order], np.log(gl[:, None]), bg[:, None], observed, labels[::-1])
    np.testing.assert_array_equal(1-swapped.calls, result.calls)
    np.testing.assert_array_equal(reverse.calls[::-1], result.calls)
    # Interchanging homologues or allele names only changes reduction order.
    np.testing.assert_allclose(1.-swapped.alt_probability, result.alt_probability, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(reverse.alt_probability[::-1], result.alt_probability, rtol=1e-9, atol=1e-10)


def test_equally_exposed_opposing_anchors_leave_symmetric_owners_unoriented():
    # Exchanging anchors 0 and 1 while complementing all alleles preserves
    # the data. The exact marginal of every other owner must be one half.
    k = 7
    anchors = [{(0, 0): 1.}, {(1, 1): 1.}]*2
    edges = [{(i, j): 1.} for i in range(2) for j in range(2, k)]
    edges += [{(2, j): 1.} for j in range(3, k)]
    q = _pairs(k, *anchors, *edges)
    calls = np.array([0, 2, 0, 2] + [1]*len(edges))
    logged = np.where(calls[:, None, None] == np.arange(3), 0., np.log(.1))
    bg = np.broadcast_to([.3, .2, .5], logged.shape)
    observed = np.ones((len(q), 1), bool)
    baseline = refit(q, logged, bg, observed, np.arange(k))
    order = np.array([1, 2, 3, 4, 0, 5, 6, k])
    other = refit(q[:, order][:, :, order], logged, bg, observed, order[:-1])
    inv = np.argsort(order[:-1])
    # Absolute tolerance covers only differences in the finite sums.
    np.testing.assert_allclose(baseline.alt_probability[2:], .5, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(other.alt_probability[inv], baseline.alt_probability, rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(other.calls[inv], baseline.calls)
    np.testing.assert_array_equal(other.witness[inv], baseline.witness)
    assert not baseline.witness[2:].any()


def test_complete_joint_small_components_and_unexplained():
    bg = np.broadcast_to([.1, .4, .5], (6, 3))
    values = np.array([[1., .6, .3], [.1, .8, .2], [.2, .9, 1.], [.1, .9, .1],
                       [1., .1, .01], [.01, .1, 1.]])
    for k in range(1, 6):
        q = np.arange(6*(k+1)**2, dtype=float).reshape(6, k+1, k+1) % 11
        q /= q.sum(axis=(1, 2), keepdims=True)
        result = refit(q, np.log(values[:, None]), bg[:, None], np.ones((6, 1), bool), np.arange(k))
        # Full configurations covered algebraically. Only summation/log arithmetic may differ.
        np.testing.assert_allclose(result.alt_probability[:, 0], _exact(q, values, bg), rtol=1e-9, atol=1e-10)


def test_joint_likelihood_can_shift_the_center_and_exhaust_a_shell():
    # The unary contrasts favor REF everywhere. Two mild REF observations
    # do not cancel the strong ALT likelihood ratio in slot zero. The best
    # assignment flips that bit. At six owners every distance-three state
    # is now within two flips of that assignment or its complement.
    k = 6
    rows = np.r_[0, 0, np.arange(k)]
    q = np.zeros((len(rows), k+1, k+1))
    q[:, np.arange(k), np.arange(k)] = .1/k
    q[np.arange(len(rows)), rows, rows] += .9
    gl = np.array([[.01, .2, 1.]] + [[1., .5, .4]]*2 + [[1., .5, .5]]*(k-1))
    bg = np.broadcast_to([.3, .2, .5], gl.shape)
    expected = _exact(q, gl, bg)
    result = refit(q, np.log(gl[:, None]), bg[:, None], np.ones((len(q), 1), bool), np.arange(k))
    # The union is the whole cube. Only reduction order can differ.
    np.testing.assert_allclose(result.alt_probability[:, 0], expected, rtol=1e-9, atol=1e-10)


def test_extension_ties_and_linked_reversal_leaders():
    # Test the isolated nomination without compiling another production layout.
    outer = np.full((2, 8, 8), -np.inf)
    masks = np.array([[1, 1, 1, 0, 0, 0, 0]])
    outer[0, 0, 0] = 0.
    assert not _extension.py_func(outer, masks, np.array([-1.])).size
    outer[0, 0, 1] = outer[1, 0, 1] = 1.  # Same two neighborhoods.
    step = _extension.py_func(outer, masks, np.array([0.]))
    np.testing.assert_array_equal(step, [1, 0, 0, 0, 0, 0, 0])
    assert not _extension.py_func(outer, masks, np.array([1.])).size
    np.testing.assert_array_equal(_extension.py_func(outer, masks, np.array([2.])), masks[0])


def test_union_counts_each_state_once_after_linked_reversals():
    # Literal set difference is independent of the endpoint corrections.
    k = 7
    states = np.array(list(product((0, 1), repeat=k)))
    distance = states.sum(1)
    masks = np.array([[1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0]])
    old = (distance <= 2) | (distance >= k-2)
    for mask in masks:
        old |= (states == mask).all(1)
    score = -np.log1p(np.arange(len(states)))
    for width in (1, 2, 3):
        shift = (np.arange(k) < width).astype(int)
        packet = np.full((2, k+1, k+1), -np.inf)
        covered = np.zeros(len(states), bool)
        for pole in (0, 1):
            flips = states ^ shift ^ pole
            for r in np.flatnonzero(flips.sum(1) <= 2):
                indices = list(np.flatnonzero(flips[r]) + 1)
                i, j = [0]*(2-len(indices)) + indices
                packet[pole, i, j] = score[r]
                covered[r] = True
        count, total = np.zeros((2, k+1))
        hits = np.zeros((k+1, k))
        _promote.py_func(packet, shift, masks, count, total, hits)
        new = covered & ~old
        assert np.isfinite(packet).sum() == new.sum()
        for d in range(k+1):
            selected = new & (distance == d)
            # Counts and memberships are integers by construction.
            assert count[d] == selected.sum()
            np.testing.assert_array_equal(hits[d], states[selected].sum(0))
            # Log weights can be accumulated in a different order.
            np.testing.assert_allclose(total[d], score[selected].sum(), rtol=1e-9, atol=1e-10)


def test_competing_pair_keeps_a_marginal_below_the_release_threshold():
    # CD's heterozygous relation is learned from the same two samples as
    # AB's. Treating C,D as independent fair bits gives .94118 for B.
    mixed = {(0, 1): .6, (2, 3): .4}
    q = _pairs(10, {(0, 0): 1.}, {(0, 0): 1.}, mixed, mixed)
    result = _site(q, [0, 0, 1, 1])
    expected = _exact(q, np.where(np.array([0, 0, 1, 1])[:, None] == np.arange(3), 1., 1e-7),
                      np.broadcast_to([.3, .2, .5], (4, 3)))
    np.testing.assert_allclose(result.alt_probability[:, 0], expected, atol=1e-10, rtol=1e-9)
    assert .89 < result.alt_probability[1, 0] < .90
    assert result.witness[1, 0]
    np.testing.assert_array_equal(result.calls[:, 0], [0] + [-1]*9)


def test_locked_heterozygote_requires_an_anchor_and_homozygote_can_be_loss():
    q = _pairs(2, {(0, 0): 1.}, {(0, 0): 1.}, {(0, 1): 1.})
    result = _site(q, [[0, 0, -1, -1], [0, 0, -1, -1], [1, 0, 1, -1]])
    # A single-carrier homozygote has well-determined conditional odds,
    # but these observations cannot separate the missing homologue.
    assert result.alt_probability[1, 1] < .01
    np.testing.assert_array_equal(result.calls, [[0, 0, -1, -1], [1, -1, -1, -1]])
    np.testing.assert_array_equal(result.witness[1], [True, False, False, False])
    np.testing.assert_allclose(result.alt_probability[:, 2:], .5, atol=1e-10, rtol=1e-9)


def test_alias_multiplicity_and_separation_use_actual_observed_carriers():
    q = _pairs(3, {(0, 0): 1.}, {(1, 1): 1.}, {(0, 2): 1.}, {(1, 2): 1.})
    # Pool the repeated source name first. A disputed assignment can then
    # be tested with distinct names on identical flanking probabilities.
    same = _site(q, [0, 0, 1, 1], owner=[9, 9, 13])
    np.testing.assert_array_equal(same.calls[:, 0], [0, 0, 1])
    np.testing.assert_allclose(same.support[:, 0], [4., 4., 2.], atol=1e-10, rtol=1e-9)
    separate = _site(q, [0, 2, 1, 0])
    assert separate.calls[1, 0] == -1
    repeated = _pairs(2, {(0, 1): 1.}, {(0, 1): 1.})
    equivocal = _site(repeated, [1, 1], owner=[5, 5])
    np.testing.assert_allclose(equivocal.alt_probability, .5, atol=1e-10, rtol=1e-9)
    assert not equivocal.witness.any()


def test_complements_disconnected_components_and_cancellation():
    q = _pairs(10, {(0, 0): 1.}, {(0, 0): 1.}, *({(i, i+1): 1.} for i in range(0, 10, 2)))
    result = _site(q, [0, 0, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(result.calls[:, 0], [0, 1] + [-1]*8)
    np.testing.assert_allclose(result.alt_probability[2:], .5, atol=1e-10, rtol=1e-9)
    # At high depth neither homozygote need survive exponentiation on the
    # global dosage scale, yet their likelihood ratio is well identified.
    gl = np.broadcast_to([-2000., 0., -2002.], (2, 1, 3))
    bg = np.broadcast_to([.3, .2, .5], gl.shape)
    for k in (1, 5):
        # All possible assignments are far below log weight zero.
        # For five founders the peak spans both poles and all pairs.
        diagonal = {(i, i): 1./k for i in range(k)}
        q = _pairs(k, diagonal, diagonal)
        result = refit(q, gl, bg, np.ones((2, 1), bool), np.arange(k))
        feasible = np.broadcast_to([1., 0., np.exp(-2.)], (2, 3))
        expected = _exact(q, feasible, bg[:, 0])
        np.testing.assert_allclose(result.alt_probability[:, 0], expected, atol=1e-10, rtol=1e-9)


def test_broad_shells_and_weak_singleton_approximations():
    k = 10
    uniform = {(i, i): 1./k for i in range(k)}
    q = _pairs(k, uniform, uniform, uniform)
    result = _site(q, [0, 0, 0])
    expected = _exact(q, np.broadcast_to([1., 1e-7, 1e-7], (3, 3)), np.broadcast_to([.3, .2, .5], (3, 3)))
    # Conditional on the shell the factor is constant, so uniform integration is exact.
    np.testing.assert_allclose(result.alt_probability[:, 0], expected, atol=1e-10, rtol=1e-9)
    assert not result.witness.any()
    q = _pairs(k, *({(i, i): .7, (k, k): .2, (0, 1): .1} for i in range(k)))
    mixed = _site(q, 2*(np.arange(k) % 2))
    # A narrow shell around the leading assignment can be overconfident.
    # No homozygous singleton is independent confirmation against dropout.
    assert np.all(mixed.calls == -1)


def test_site_map_and_recoding():
    k = 10
    q = _pairs(k, {(0, 0): 1.}, {(0, 0): 1.}, *({(i, i+1): 1.} for i in range(k-1)))
    tile = _tile_sites(len(q), k)
    d = np.ones((len(q), 2*tile+1), dtype=int)  # Includes a one-site tail.
    d[:2] = 0
    d[:2, tile::tile] = 2
    order = np.arange(k)[::-1]
    axis = np.r_[order, k]
    left = _site(q, d)
    right = _site(q[:, axis][:, :, axis], 2-d, map_work=lambda fun, jobs: map(fun, reversed(jobs)))
    # The strongly anchored chain concentrates at one pole. No sampled truth enters the fit.
    anchored = (np.arange(k)[:, None] + [0, 1, 1]) % 2
    np.testing.assert_allclose(left.alt_probability[:, ::tile], anchored, atol=2e-6, rtol=1e-9)
    np.testing.assert_allclose(left.alt_probability, 1-right.alt_probability[order], atol=1e-10, rtol=1e-9)
    np.testing.assert_array_equal(left.witness, right.witness[order])
    np.testing.assert_array_equal(left.calls, np.where(right.calls[order] < 0, -1, 1-right.calls[order]))


def test_disjoint_heterozygote_signs_with_a_shared_alternative():
    # Each factor can instead be the same named homozygote. That ambiguity
    # couples the pairs but flipping either entire pair still changes nothing.
    q = _pairs(9, {(0, 0): 1.}, {(0, 0): 1.}, *({(0, 0): .01, (i, i+1): .99} for i in range(1, 9, 2)))
    result = _site(q, [0, 0, 1, 1, 1, 1])
    np.testing.assert_allclose(result.alt_probability[1:], .5, atol=1e-10, rtol=1e-9)


def test_nearly_separate_phase_groups_cannot_be_oriented_by_a_tiny_competing_pair():
    for k in (6, 9, 12):
        # Each successive triple has two opposite links. The other
        # orientation requires changing three bits at once. The first
        # three names have clear anchors, so global reversal also fails.
        entries = [{(i, i): 1.} for i in range(3)]
        entries.extend({(i, i+1): 1.} for i in range(3, k) if i % 3 < 2)
        hard = _pairs(k, *entries, *entries)
        d = np.tile([0]*3 + [1]*(len(entries)-3), 2)
        likelihood = np.where(d[:, None] == np.arange(3), 1., 1e-7)
        bg = np.broadcast_to([.3, .2, .5], likelihood.shape)
        for residual in (1.e-9, .05):
            q = (1.-residual)*hard + residual/(k+1)**2
            fit = _site(q, d)
            expected = _exact(q, likelihood, bg)
            # The uniform residual shell may miss diffuse mass. A shift
            # of .001 is small compared with the .4 release margin.
            np.testing.assert_allclose(fit.alt_probability[:, 0], expected, atol=.001, rtol=1e-9)
            np.testing.assert_array_equal(fit.calls[:, 0], [0]*3 + [-1]*(k-3))


def test_dominant_anchors_survive_minor_unrelated_carrier_weights():
    k = 9
    q = np.full((2*k, k+1, k+1), .001/(k+1)**2)
    rows = np.arange(2*k) % k
    q[np.arange(2*k), rows, rows] += .999
    dosage = 2*(rows >= 5)
    expected = _exact(q, np.where(dosage[:, None] == np.arange(3), 1., 1e-7),
                      np.broadcast_to([.3, .2, .5], (2*k, 3)))
    result = _site(q, dosage)
    # The repeated anchors separate second choices by more than 10 nats.
    np.testing.assert_allclose(result.alt_probability[:, 0], expected, rtol=1e-9, atol=1e-6)
    np.testing.assert_array_equal(result.calls[:, 0], (np.arange(k) >= 5).astype(np.int8))


def _feedback_fixture(reach=0, target=0, missing=False):
    # Three bins with a noncontiguous retained axis. Both flanks have
    # two observations on each homozygous label. The middle local row
    # was used twice and has separate, shared, and redrawn positions.
    indices = ([0], [2, 3, 4], [6])
    blocks = [LocalResult(idx[0], idx[-1]+1, np.array(idx), None,
                          SimpleNamespace(failure_probability=np.array([0., 0., 1.]) if len(idx)>1 else np.zeros(1)))
              for idx in indices]
    paths = np.array([[0, 1], [0, 0], [0, 1]])
    panel = Panel(paths, np.array([.5, .5]), 0., np.zeros(4), True, 1)
    pair = np.full((4, 3, 3, 3), -40.)
    row = np.arange(4)//2
    pair[np.arange(4), 0, row, row] = 0.
    pair[np.arange(4), 2, row, row] = 0.
    pair[:, 1] = -100.
    pair[:, 1, target, target] = 0.
    grid = Grid(pair.reshape(4, -1), np.arange(4)*9, np.full(3, 2), np.zeros(2),
                np.array([[0, 1], [1, 2], [2, 3]]), np.array([0, 1, 4]), .05,
                np.repeat(pair.reshape(4, -1)[..., None], 2, axis=2) - np.log(2.))
    gl = np.zeros((4, 7, 3))
    gl[:, 2] = gl[:, 4] = np.where(2*row[:, None] == np.arange(3), 0., -12.)
    gl[:, 3] = [0., -12., -12.]
    observed = np.ones((4, 7), bool)
    observed[:, 2] = not missing
    from dataclasses import replace
    data = prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape), observed,
                        np.arange(7)*100, depth=12*observed, outlier=0.)
    data = replace(data, reach_bp=np.broadcast_to(reach, (4,)))
    return data, blocks, grid, panel


def test_feedback_omits_whole_target_and_requires_fresh_carriers():
    a = feedback(*_feedback_fixture())
    b = feedback(*_feedback_fixture(target=2))
    np.testing.assert_array_equal(a.calls[:, 1:4], [[0, 0, -1], [1, 0, -1]])
    np.testing.assert_array_equal(a.split[:, 1:4], [[True, False, False]]*2)
    np.testing.assert_array_equal(a.calls[:, 1:4], b.calls[:, 1:4])
    np.testing.assert_allclose(a.alt_probability[:, 1:4], b.alt_probability[:, 1:4], atol=1e-10, rtol=1e-9)
    # Two free rows share the event. The observations remain credible
    # witnesses but the calibrated marginals cannot justify a call.
    assert a.witness[:, 3].all()
    np.testing.assert_allclose(a.alt_probability[:, 3], .25+.5*a.alt_probability[:, 1],
                               rtol=1e-9, atol=1e-10)
    missing = feedback(*_feedback_fixture(missing=True))
    assert not missing.witness[:, 1].any()
    assert not missing.split[:, 1].any()
    np.testing.assert_array_equal(missing.calls[:, 1], [-1, -1])


def test_feedback_uses_physical_reach_and_withholds_without_an_outside_block():
    inside = feedback(*_feedback_fixture(reach=199))
    touching = feedback(*_feedback_fixture(reach=200))
    assert inside.split[:, 1].all()
    assert not touching.witness[:, 1:4].any()
    data, blocks, grid, panel = _feedback_fixture()
    only = feedback(data, blocks[1:2], grid, panel)
    assert not only.witness.any()
    assert np.all(only.calls == -1)


def test_identity_transmission_leaves_the_guarded_proposal_unchanged():
    from haploom.path_refit import _proposal

    for reach in (0, 200):
        data, blocks, grid, panel = _feedback_fixture(reach=reach)
        assignment = np.broadcast_to([0, 1], (5, 2))
        a = feedback(data, blocks, grid, panel)
        b = _proposal(data, blocks, grid, panel, map, transmission=(panel, assignment))
        for key in ("calls", "witness", "split", "disputed"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        for key in ("alt_probability", "support"):
            np.testing.assert_allclose(getattr(a, key), getattr(b, key), atol=1e-10, rtol=1e-9)


def test_transmission_reassigns_the_same_emitted_pair_inside_a_bin(monkeypatch):
    from dataclasses import replace
    from haploom import path_refit, path_revision

    data, blocks, grid, panel = _feedback_fixture()
    # Physical indices 2, 3 and 4 are positions 1, 2 and 3 in the packed
    # arrays. Two slots share a donor, then swap with the third. Finally
    # all three copy one owner, so the other has no witness.
    data = replace(data, log_ratio=data.log_ratio[:, [0, 1, 2, 2, 2, 5, 6]])
    blocks[1].selected.failure_probability[:] = 0.
    slots = np.array([0, 1, 0, 2])  # Last is the unexplained state.
    # The original transfer uses a three by three table per bin.
    lookup = grid.offsets[:-1, None, None]+3*slots[:, None]+slots[None, :]
    emitted = replace(panel, paths=panel.paths[:, slots[:-1]], frequency=np.array([.3, .5, .2]))
    rendered = path_revision._Revised(
        grid.pair, np.arange(4)*len(slots)**2, grid.rows, grid.reset, grid.spans, grid.starts, grid.mass,
        np.ascontiguousarray(grid.transfer[:, lookup.ravel()]))
    h = np.array([[0, 1, 0], [0, 1, 0], [1, 0, 1], [0, 0, 0], [0, 1, 0]], np.int32)
    original = path_refit._owner_pairs
    chunks = []

    def record(q, address, k):
        chunks.append(q.shape)
        result = original(q, address, k)
        transform = np.eye(k+1)[np.r_[address, k]]
        np.testing.assert_allclose(result, transform.T@q@transform, atol=1e-10, rtol=1e-9)
        return result

    monkeypatch.setattr(path_refit, "_owner_pairs", record)
    out = path_refit._proposal(data, blocks, rendered, panel, map, (1, 2), transmission=(emitted, h))
    np.testing.assert_array_equal(out.calls[:, 1:3], [[0, 1], [1, 0]])
    assert out.split[:, 1:3].all()
    assert out.calls[1, 3] == -1 and not out.witness[1, 3]
    assert not out.witness[:, [0, 4]].any()
    # The four ordered sample pairs and their neutral law, once per run.
    assert chunks == [(5, 4, 4)]*3
    chunks.clear()
    h[2] = h[1]
    path_refit._proposal(data, blocks, rendered, panel, map, (1, 2), transmission=(emitted, h))
    assert chunks == [(5, 4, 4)]*2
    # Removing both flanks leaves only the emitted neutral mass. Its
    # projection for a single occupied owner differs from Q's two-row
    # draw, but the dosage cannot become its own external witness.
    h[:] = 0
    data = replace(data, reach_bp=np.full(4, 200),
                   log_ratio=np.broadcast_to(data.log_ratio[0], data.log_ratio.shape))
    guarded = path_refit._proposal(data, blocks, rendered, panel, map, (1, 2), transmission=(emitted, h))
    assert not guarded.witness.any()
    assert (guarded.calls < 0).all()



def test_ordinary_shares_one_sweep_at_the_original_frequencies():
    from haploom.path_refit import _ordinary

    for reach in (0, 200):
        data, blocks, grid, panel = _feedback_fixture(reach=reach)
        expected = feedback(data, blocks, grid, panel)
        direct = grid.messages(panel, flanks=True)
        (got, _, _), flanks = _ordinary(data, blocks, grid, panel, map, donors=True)
        assert flanks.cavity is None
        for field in ("calls", "split", "witness", "disputed"):
            np.testing.assert_array_equal(getattr(got, field), getattr(expected, field))
        # The omitted block must leave the separate signed flanks unchanged.
        for a, b in ((got.alt_probability, expected.alt_probability), (got.support, expected.support),
                     (flanks.left, direct.left), (flanks.right, direct.right)):
            np.testing.assert_allclose(a, b, rtol=1.e-9, atol=1.e-9, equal_nan=False)
