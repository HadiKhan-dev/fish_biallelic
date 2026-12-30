"""Tiny exact site calculations. The public GLs and flanks contain no founder truth."""

from itertools import combinations, product
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest

from haploom.local import LocalResult
from haploom.path_data import prepare_data
from haploom.path_refit import _tile_sites, feedback, refit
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


def test_seen_mask_counts_only_observed_carriers_in_full_and_partial_groups():
    observed = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]], bool)
    d = np.array([0, 0, 2, 2])
    # The unobserved entries deliberately retain their sharp likelihoods.
    gl = np.where(d[:, None, None] == np.arange(3), 0., -20.)
    gl = np.broadcast_to(gl, (4, 3, 3))
    for k in (4, 30):
        q = _pairs(k, *[{(0, 0): 1.}]*4)
        out = refit(q, gl, np.broadcast_to([.3, .2, .5], gl.shape), observed, np.arange(k))
        np.testing.assert_array_equal(out.calls[0], [0, -1, 1])
        np.testing.assert_array_equal(out.witness[0], [True, False, True])
        np.testing.assert_allclose(out.support[0], [2., 1., 2.], rtol=1e-9, atol=1e-10)


def test_orientation_cancellation_preserves_weak_carrier_and_deep_dosage_signals():
    from haploom.path_refit import _orientation

    def signs(w, law):
        labels = np.arange(2)
        marked = np.zeros(2, bool)
        _orientation(w, np.asarray(law), np.array([.7, .2, .1]), labels, marked)
        return labels, marked

    w = np.zeros((3, 3))
    w[0, 1] = w[1, 0] = 1e-240
    w[2, 2] = 1.
    # Zero curvature is a structural reversal symmetry. Even a tiny
    # nonzero carrier weight retains real curvature when it is present.
    assert signs(w, np.log([.2, .4, .6]))[0][1] == 1
    assert signs(w, np.log([.2, .41, .6]))[0][1] == 0
    w.fill(0.)
    w[0, 0] = w[0, 2] = w[2, 0] = .5
    # A self-pair contrast of -.5 cancels the unknown-partner +.5.
    assert not signs(w, np.log([1., 2., .5]))[1][0]
    assert signs(w, np.log([1., 2.1, .5]))[1][0]
    w.fill(0.)
    w[0, 0], w[2, 2] = 1e-240, 1.
    assert signs(w, [-2000., 0., -2002.])[1][0]


def test_complete_joint_small_components_and_unexplained():
    bg = np.broadcast_to([.1, .4, .5], (6, 3))
    values = np.array([[1., .6, .3], [.1, .8, .2], [.2, .9, 1.], [.1, .9, .1],
                       [1., .1, .01], [.01, .1, 1.]])
    for k in range(1, 7):
        q = np.arange(6*(k+1)**2, dtype=float).reshape(6, k+1, k+1) % 11
        q /= q.sum(axis=(1, 2), keepdims=True)
        result = refit(q, np.log(values[:, None]), bg[:, None], np.ones((6, 1), bool), np.arange(k))
        # Full configurations covered algebraically. Only summation/log arithmetic may differ.
        np.testing.assert_allclose(result.alt_probability[:, 0], _exact(q, values, bg), rtol=1e-9, atol=1e-10)


def test_joint_likelihood_can_reverse_the_unary_contrast():
    # The unary contrasts favor REF everywhere. Two mild REF observations
    # do not cancel the strong ALT likelihood ratio in slot zero.
    k = 6
    rows = np.r_[0, 0, np.arange(k)]
    q = np.zeros((len(rows), k+1, k+1))
    q[:, np.arange(k), np.arange(k)] = .1/k
    q[np.arange(len(rows)), rows, rows] += .9
    gl = np.array([[.01, .2, 1.]] + [[1., .5, .4]]*2 + [[1., .5, .5]]*(k-1))
    bg = np.broadcast_to([.3, .2, .5], gl.shape)
    expected = _exact(q, gl, bg)
    result = refit(q, np.log(gl[:, None]), bg[:, None], np.ones((len(q), 1), bool), np.arange(k))
    # All six bits fit in one region. Only reduction order can differ.
    np.testing.assert_allclose(result.alt_probability[:, 0], expected, rtol=1e-9, atol=1e-10)


def test_folded_ordered_ancestry_with_six_distinct_names():
    # Two founders have aliases. Combine their ordered pairs independently
    # and compare to literal enumeration of the six distinct bits.
    owners = np.array([5, 0, 2, 3, 4, 5, 1, 3])
    assign = np.eye(7)[np.r_[owners, 6]]
    q = np.arange(4*9*9, dtype=float).reshape(4, 9, 9) % 13
    q /= q.sum(axis=(1, 2), keepdims=True)
    d = np.array([0, 2, 1, 1])
    exact = _exact(assign.T @ q @ assign, np.where(d[:, None] == np.arange(3), 1., 1e-7),
                   np.broadcast_to([.3, .2, .5], (4, 3)))
    np.testing.assert_allclose(_site(q, d, owners).alt_probability[:, 0], exact[owners], atol=1e-10, rtol=1e-9)


def test_repeated_observations_of_each_pair_contribute_once():
    # Independent observations can share the same carrier pair. Compare
    # with direct enumeration including both copies of every factor.
    k = 10
    edges = [{(i, i+1): 1.} for i in range(k-1)]
    q = _pairs(k, {(0, 0): 1.}, *edges, *edges)
    law = np.tile([.25, 1., .22], (len(q), 1))
    law[0] = [1., .5, .16]
    bg = np.broadcast_to([.3, .2, .5], law.shape)
    fit = refit(q, np.log(law[:, None]), bg[:, None], np.ones((len(q), 1), bool), np.arange(k))
    np.testing.assert_allclose(fit.alt_probability[:, 0], _exact(q, law, bg), atol=1e-10, rtol=1e-9)


def test_repeated_shared_alternatives_at_thirty_owners():
    k = 30
    # Seven copies of the same four-owner problem. A tiny diffuse
    # probability gives every pair a nonzero role in every observation.
    rows = []
    for i in range(0, 28, 4):
        mixed = {(i, i+1): .6, (i+2, i+3): .4}
        rows.extend([{(i, i): 1.}, {(i, i): 1.}, mixed, mixed])
    d = np.tile([0, 0, 1, 1], 7)
    exact = _exact(_pairs(4, *rows[:4]), np.where(d[:4, None] == np.arange(3), 1., 1e-7),
                   np.broadcast_to([.3, .2, .5], (4, 3)))
    for diffuse in (0., 1e-12):
        q = (1.-diffuse)*_pairs(k, *rows)
        q[:, :k, :k] += diffuse/k**2
        fit = _site(q, d)
        # The perturbation is negligible relative to the release margin.
        np.testing.assert_allclose(fit.alt_probability[:28, 0], np.tile(exact, 7), atol=1e-8, rtol=1e-9)
        np.testing.assert_array_equal(fit.calls[:28, 0], np.tile([0, -1, -1, -1], 7))


def test_dense_and_nearly_exchangeable_evidence_cannot_orient_individual_owners():
    k = 10
    for law, counts in ((np.eye(k)/k, [21, 0, 29]), (np.full((k, k), 1./k**2), [10, 21, 19])):
        d = np.repeat(np.arange(3), counts)
        for mix in (0., 1e-5):
            q = np.zeros((len(d), k+1, k+1))
            q[:, :k, :k] = (1.-mix)*law
            q[:, 0, 0] += mix
            fit = _site(q, d)
            exact = _exact(q, np.where(d[:, None] == np.arange(3), 1., 1e-7),
                           np.broadcast_to([.3, .2, .5], (len(d), 3)))
            # The sample count informs the ALT fraction but leaves
            # individual labels uncertain. All assignments fit here.
            assert np.max(np.abs(exact-.5)) < .15
            np.testing.assert_allclose(fit.alt_probability[:, 0], exact, atol=1e-9, rtol=1e-9)
            assert not np.any(fit.calls >= 0)


def test_overlapping_factors_at_thirty_owners_match_the_complete_local_sum():
    # Seven windows each reuse three bits of the preceding window.
    # Every pair within each window fits in the overlapping calculation.
    # The remaining labels are untouched. A full local sum over ten
    # distinct owners is an independent oracle for the 30-owner fit.
    rows = [{(0, 0): 1.}]*2
    for i in range(7):
        rows += [{(i, i+1): .6, (i+2, i+3): .4}]*2
    d = np.array([0, 0] + [1, 1, 0, 1, 1, 2, 1]*2)
    law = np.where(d[:, None] == np.arange(3), 1., .035)
    bg = np.broadcast_to([.25, .5, .25], law.shape)
    observed = np.ones((len(d), 1), bool)
    out = refit(_pairs(30, *rows), np.log(law[:, None]), bg[:, None], observed, np.arange(30))
    exact = _exact(_pairs(10, *rows), law, bg)
    np.testing.assert_allclose(out.alt_probability[:10, 0], exact, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(out.alt_probability[10:, 0], .5, rtol=1e-9, atol=1e-9)


def test_shared_count_retains_distinguished_owner_uncertainty():
    # A full collection of posterior states would be far too large.
    # One owner has 2% extra occupancy. The other 29 are exchangeable,
    # so a separate calculation only needs that bit and their count.
    k, mix = 30, .02
    d = np.repeat(np.arange(3), [61, 50, 69])
    q = np.zeros((len(d), k+1, k+1))
    q[:, :k, :k] = .5*(1.-mix)*(np.eye(k)/k + 1./k**2)
    q[:, 0, 0] += mix
    z, t = np.indices((2, k)).reshape(2, -1)
    f = (t+z)/k
    ref = .5*(1.-mix)*((1.-f)**2 + 1.-f) + mix*(1.-z)
    alt = .5*(1.-mix)*(f**2+f) + mix*z
    dosage = np.stack((ref, (1.-mix)*f*(1.-f), alt))
    law = np.where(d[:, None] == np.arange(3), 1., 1e-7)
    log = np.log([comb(k-1, int(i)) for i in t]) + np.log(law @ dosage).sum(axis=0)
    mass = np.exp(log-log.max())
    mass /= mass.sum()
    expected = np.r_[z @ mass, np.full(k-1, t @ mass/(k-1))]
    result = _site(q, d)
    # Integrating the common part once is exact for this carrier law.
    np.testing.assert_allclose(result.alt_probability[:, 0], expected, atol=1e-9, rtol=1e-9)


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


@pytest.mark.parametrize("k", [14, 20, 30])
def test_dense_unrelated_clique_cannot_split_a_four_owner_decision(k):
    from haploom.path_refit import _width

    # CD heterozygosity is shared by the two samples. B is just below
    # the release boundary. Its two carriers are not independent of CD.
    mixed = {(0, 1): .6, (2, 3): .4}
    focal = [{(0, 0): 1.}]*2 + [mixed]*2
    nearby = [{(i, i): 1.} for i in (2, 3)]*2
    stop = 4 + _width(k) + 2
    edges = list(combinations(range(4, stop), 2))
    q = _pairs(k, *focal, *nearby, *({edge: 1.} for edge in edges))
    d = np.zeros((len(q), 4), np.int8)
    d[2:4] = 1
    d[4:8, :3] = -1
    d[8:, 0] = -1
    d[8:, 1][np.asarray(edges)[:, 1] == stop-1] = -1
    law = np.where(d[:8, -1, None] == np.arange(3), 1., 1.e-7)
    bg = np.broadcast_to([.3, .2, .5], law.shape)
    exact = _exact(_pairs(4, *focal), law[:4], bg[:4])
    connected = _exact(_pairs(4, *focal, *nearby), law, bg)
    assert .89 < exact[1] < .90 < connected[1]
    for leakage in (0., 1.e-23):
        # Permit finite cross-group flanking likelihoods. The perturbation
        # divided by the minimum dosage likelihood is negligible here.
        carriers = q.copy()
        carriers[2, 4, 4] += leakage
        carriers[8, 0, 0] += leakage
        result = _site(carriers, d)
        expected = np.column_stack([exact, exact, exact, connected])
        np.testing.assert_allclose(result.alt_probability[:4], expected, rtol=1.e-9, atol=1.e-10)
        assert result.witness[1].all()
        np.testing.assert_array_equal(result.calls[1], [-1, -1, -1, 1])
        assert result.split_factors[2] >= len(edges)
        assert np.all(np.isfinite(result.message_residual))
        order = np.r_[np.arange(k)[::-1], k]
        reverse = _site(carriers[::-1, order][:, :, order], np.where(d[::-1] < 0, -1, 2-d[::-1]))
        np.testing.assert_array_equal(result.calls, np.where(reverse.calls[::-1] < 0, -1, 1-reverse.calls[::-1]))
        np.testing.assert_allclose(result.alt_probability, 1.-reverse.alt_probability[::-1], rtol=1.e-9, atol=1.e-10)


def test_failed_contact_merger_keeps_both_affordable_children_at_fourteen_owners():
    # The first pair is stronger than the other 44 contacts of a
    # ten-owner clique, which cannot fit in eight live bits. A weaker
    # three-owner path is affordable. A final bridge joins both groups.
    edges = list(combinations(range(10), 2)) + [(10, 11), (11, 12), (9, 10)]
    strength = [.9] + [.8]*44 + [.6, .55, .2]
    q = _pairs(14, *({edge: w, (14, 14): 1.-w} for edge, w in zip(edges, strength, strict=True)))
    d = np.ones((len(q), 3), np.int8)
    d[1:45, 0] = -1
    d[-1, 1] = -1
    result = _site(q, d)
    # No oversized component, the disjoint clique, then the attempted
    # merger. The strongest pair and the weaker path always stay intact.
    np.testing.assert_array_equal(result.split_factors, [0, 44, 45])
    # Every named contrast favors a heterozygote. Joint reversal is a
    # symmetry, so rounding aside each allele retains probability one half.
    np.testing.assert_allclose(result.alt_probability, .5, rtol=1.e-9, atol=1.e-10)
    assert (result.calls < 0).all()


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
        # Each owner assignment must keep its conditional likelihood.
        diagonal = {(i, i): 1./k for i in range(k)}
        q = _pairs(k, diagonal, diagonal)
        result = refit(q, gl, bg, np.ones((2, 1), bool), np.arange(k))
        feasible = np.broadcast_to([1., 0., np.exp(-2.)], (2, 3))
        expected = _exact(q, feasible, bg[:, 0])
        np.testing.assert_allclose(result.alt_probability[:, 0], expected, atol=1e-10, rtol=1e-9)


def test_broad_exchangeable_evidence_and_weak_singletons():
    k = 10
    uniform = {(i, i): 1./k for i in range(k)}
    q = _pairs(k, uniform, uniform, uniform)
    result = _site(q, [0, 0, 0])
    expected = _exact(q, np.broadcast_to([1., 1e-7, 1e-7], (3, 3)), np.broadcast_to([.3, .2, .5], (3, 3)))
    # All ten owners fit. Symmetry and literal joint enumeration agree.
    np.testing.assert_allclose(result.alt_probability[:, 0], expected, atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(result.alt_probability, result.alt_probability[0, 0], atol=1e-10, rtol=1e-9)
    assert not result.witness.any()
    q = _pairs(k, *({(i, i): .7, (k, k): .2, (0, 1): .1} for i in range(k)))
    mixed = _site(q, 2*(np.arange(k) % 2))
    # No homozygous singleton is independent confirmation against dropout.
    assert np.all(mixed.calls == -1)


def test_compiled_refit_dimensions_follow_the_same_state_budget():
    from numba import njit
    from haploom.path_refit import _columns, _width

    @njit
    def dimensions(k):
        width = _width(k)
        return width, _columns(k, 1 << width) if width < k else k+1

    # Probe dimensions alone across the native shift boundary and
    # where even one live word consumes a whole square table.
    for k in (1, 13, 14, 30, 62, 63, 64, 65, 361, 362, 1024, 10000):
        width, columns = dimensions(k)
        assert width == _width(k)
        assert (width == k) == ((1 << k) <= max(2, k**3*k.bit_length()))
        assert 5*columns >= k+1


@pytest.mark.parametrize("n, room", [(27, 32), (47, 22)])
def test_workspace_covers_simultaneous_refit_tables_and_gathered_rows(n, room):
    from haploom import chromosome
    from haploom.path_refit import _width

    # Opening reservation and the narrower admission on a tight grant.
    k = 21
    length = _tile_sites(n, k)
    calls = (np.arange(k)[:, None] >> (np.arange(length) % 5)) & 1
    calls[:, 0] = np.arange(k) >= 9
    selected = SimpleNamespace(calls=calls.astype(np.int8), has_depth=np.ones(n, bool))
    blocks = tuple(LocalResult(i, i+length, np.arange(i, i+length), None, selected)
                   for i in (0, length))
    # Two dense plateau blocks with distinct map coordinates.
    gaps = np.zeros(2*length-1)
    gaps[length-1] = .001
    _, lane, _, _ = chromosome.workspace(SimpleNamespace(blocks=blocks), n, 2*length, gaps,
                                         path_room=room, partitioning=(np.array([0, length]),)*2)
    # Flank reads that distinguish only the first site can expose the
    # nine REF owners equally. Before the last entrant to their clique,
    # all assignments to the preceding eight remain live.
    words = 1 << _width(k)
    assert words == 1 << 8
    columns = (1 << 19)//(16*k*words)
    advance = 16*k*words
    counts = 8*(k+2)*(k+1)*words
    weights = 16*columns*k*words
    pairs = 8*(n+1)*(k+1)**2
    # Gathered GL and background and their contiguous copies, the
    # alias table and one result coexist inside the omitted block fit.
    gathered = (96*n + (8+18)*k)*length
    assert lane >= pairs + gathered + weights + counts + advance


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
            # The full joint group covers these triples and their weak alternatives.
            np.testing.assert_allclose(fit.alt_probability[:, 0], expected, atol=1e-9, rtol=1e-9)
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


def test_guarded_omission_preserves_the_original_signed_flanks():
    from haploom.path_refit import _omissions

    for reach in (0, 200):
        data, blocks, grid, panel = _feedback_fixture(reach=reach)
        expected = feedback(data, blocks, grid, panel)
        direct = grid.messages(panel, flanks=True)
        got, flanks = _omissions(data, blocks, grid, panel, map, flanks=True)
        assert flanks.cavity is None
        for field in ("calls", "split", "witness", "disputed"):
            np.testing.assert_array_equal(getattr(got, field), getattr(expected, field))
        # The omitted block must leave the separate signed flanks unchanged.
        for a, b in ((got.alt_probability, expected.alt_probability), (got.support, expected.support),
                     (flanks.left, direct.left), (flanks.right, direct.right)):
            np.testing.assert_allclose(a, b, rtol=1.e-9, atol=1.e-9, equal_nan=False)
