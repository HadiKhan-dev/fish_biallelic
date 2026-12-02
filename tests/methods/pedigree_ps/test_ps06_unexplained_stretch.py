"""ps06: an unexplained-stretch indicator mixed into a candidate's transmitted law (projection.transmission_unexplained,
failure_joint, chain_joint, either_joint).

While the indicator is on, the observed transmitted state is BACKGROUND, else the parent's; the indicator is an
independent stationary chain (the painting-failure process F, the painting's panel-error chain, or either). The closed
forms are compared with brute-force enumeration over (parent state, indicator states) at both ends of an edge."""

import itertools
import math

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree import projection

pytestmark = pytest.mark.method_unit("ps06")

# Sums of a few products of probabilities: exact algorithms agree to ~1e-16; 1e-12 is far below any meaningful scale.
ATOL = 1e-12
RATE, LENGTH = 0.2, 0.0025


def _parent_laws(rng, n, bins, states):
    """Random adjacent joints J_b [n, B-1, S, S] of a parent's transmitted chain with consistent marginals, and their
    laws pi [n, B, S] and flows (diagonal, outgoing, incoming) [n, B-1, S]."""
    pi = rng.dirichlet(np.ones(states), size=(n, bins))
    joints = np.empty((n, bins - 1, states, states))
    for k, b in itertools.product(range(n), range(bins - 1)):
        independent = np.outer(pi[k, b], pi[k, b + 1])
        shared = np.minimum(pi[k, b], pi[k, b + 1])
        rest_row, rest_col = pi[k, b] - shared, pi[k, b + 1] - shared
        heavy = np.diag(shared) + (np.outer(rest_row, rest_col) / rest_row.sum() if rest_row.sum() > 0 else 0.0)
        w = rng.uniform()
        joints[k, b] = w * independent + (1 - w) * heavy
    diagonal = np.einsum("nbss->nbs", joints)
    outgoing = joints.sum(axis=3) - diagonal
    incoming = joints.sum(axis=2) - diagonal
    return pi, joints, diagonal, outgoing, incoming


def _chains(selector, share, entry, exit_):
    """Per edge the two indicator chains' (start [2], transition [2, 2]): F on the Haldane distance, and a chain of
    stationary share ``share`` with the given entry / exit."""
    lam, mu = RATE, 1.0 / LENGTH
    p = lam / (lam + mu)
    out = []
    for b in range(len(selector)):
        z = -math.expm1(-(lam + mu) * (-0.5 * math.log1p(-2.0 * selector[b])))
        f = (np.array([1 - p, p]), np.array([[1 - p * z, p * z], [(1 - p) * z, 1 - (1 - p) * z]]))
        t = (np.array([1 - share, share]), np.array([[1 - entry[b], entry[b]], [exit_[b], 1 - exit_[b]]]))
        out.append((f, t))
    return out


def _brute(joints, chains, b, k, use):
    """Observed (y_b, y_b+1) joint [S, S] by enumeration over the parent's states and both indicators' states;
    ``use`` selects which indicators act ("F", "T" or "FT")."""
    states = joints.shape[2]
    bg = states - 1
    (sf, tf), (st, tt) = chains[b]
    out = np.zeros((states, states))
    for x, x2, u, u2, v, v2 in itertools.product(range(states), range(states), *[range(2)] * 4):
        weight = joints[k, b, x, x2] * sf[u] * tf[u, u2] * st[v] * tt[v, v2]
        on = ("F" in use and u) or ("T" in use and v)
        on2 = ("F" in use and u2) or ("T" in use and v2)
        out[bg if on else x, bg if on2 else x2] += weight
    return out


@pytest.mark.parametrize("use", ["F", "T", "FT"])
@pytest.mark.parametrize("seed,states,bins", [(1, 3, 4), (2, 5, 6)])
def test_mixed_flows_equal_the_enumerated_joint(seed, states, bins, use):
    rng = np.random.default_rng(seed)
    n = 3
    pi, joints, diagonal, outgoing, incoming = _parent_laws(rng, n, bins, states)
    selector = rng.uniform(1e-4, 0.3, size=bins - 1)
    share = 0.01
    exit_ = rng.uniform(0.05, 0.5, size=bins - 1)
    entry = share * exit_ / (1 - share)  # stationary
    jf = projection.failure_joint(selector, RATE, LENGTH)
    jt = projection.chain_joint(share, entry, exit_)
    joint = {"F": jf, "T": jt, "FT": projection.either_joint(jf, jt)}[use]
    sizes = np.full(bins, 2)
    background_alt = rng.uniform(size=(n, 2 * bins))
    law = rng.uniform(size=2 * bins)
    new_pi, d2, o2, i2, alt2 = projection.transmission_unexplained(
        pi, diagonal, outgoing, incoming, background_alt, law, sizes, joint)
    chains = _chains(selector, share, entry, exit_)
    for k, b in itertools.product(range(n), range(bins - 1)):
        brute = _brute(joints, chains, b, k, use)
        np.testing.assert_allclose(d2[k, b], np.diag(brute), rtol=0, atol=ATOL)
        np.testing.assert_allclose(o2[k, b], brute.sum(axis=1) - np.diag(brute), rtol=0, atol=ATOL)
        np.testing.assert_allclose(i2[k, b], brute.sum(axis=0) - np.diag(brute), rtol=0, atol=ATOL)
        np.testing.assert_allclose(new_pi[k, b], brute.sum(axis=1), rtol=0, atol=ATOL)
        np.testing.assert_allclose(new_pi[k, b + 1], brute.sum(axis=0), rtol=0, atol=ATOL)
    # BACKGROUND's ALT: the posterior mixture of the parent's conditioned law and the unexplained copy's law
    p = float(joint[4])
    marker_bin = np.repeat(np.arange(bins), 2)
    weight = (1 - p) * pi[:, marker_bin, -1]
    np.testing.assert_allclose(alt2, (weight * background_alt + p * law) / (weight + p), rtol=0, atol=ATOL)


def test_without_a_process_the_parent_laws_are_kept():
    rng = np.random.default_rng(7)
    pi, _, diagonal, outgoing, incoming = _parent_laws(rng, 2, 4, 3)
    background_alt = rng.uniform(size=(2, 8))
    joint = projection.failure_joint(np.full(3, 0.1), 0.0, LENGTH)
    out = projection.transmission_unexplained(pi, diagonal, outgoing, incoming, background_alt, np.full(8, 0.3),
                                              np.full(4, 2), joint)
    for new, old in zip(out, (pi, diagonal, outgoing, incoming, background_alt)):
        np.testing.assert_array_equal(new, old)  # exact: returned copies, no arithmetic


def test_the_failure_share_is_stationary_and_zero_distance_keeps_the_state():
    """pi'(BACKGROUND) = (1 - p) pi(BACKGROUND) + p on every bin, and across a zero-length edge F neither starts nor
    ends: the parent's own changes scaled by 1 - p."""
    rng = np.random.default_rng(3)
    pi, _, diagonal, outgoing, incoming = _parent_laws(rng, 2, 5, 4)
    selector = np.array([0.0, 0.05, 0.0, 0.2])
    joint = projection.failure_joint(selector, RATE, LENGTH)
    new_pi, d2, o2, i2, _ = projection.transmission_unexplained(
        pi, diagonal, outgoing, incoming, np.zeros((2, 10)), np.zeros(10), np.full(5, 2), joint)
    p = RATE / (RATE + 1.0 / LENGTH)
    np.testing.assert_allclose(new_pi[..., -1], (1 - p) * pi[..., -1] + p, rtol=0, atol=ATOL)
    for edge in (0, 2):
        np.testing.assert_allclose(o2[:, edge, :-1], (1 - p) * outgoing[:, edge, :-1], rtol=0, atol=ATOL)
        np.testing.assert_allclose(i2[:, edge, :-1], (1 - p) * incoming[:, edge, :-1], rtol=0, atol=ATOL)


def test_a_source_concentrated_on_background_keeps_its_cross_flows_balanced():
    """Sol R3 #1: founder mass far below the resolution of 1 - pi(BG). The BACKGROUND cross-flows the indicator adds
    must equal the founders' exactly, relative to the (tiny) off-diagonal total: sum_s o'(s) = sum_s i'(s)."""
    states, bins = 4, 3
    pi = np.zeros((1, bins, states))
    pi[0, :, :-1] = 4.81e-28 / 3
    pi[0, :, -1] = 1.0
    diagonal = np.minimum(pi[:, :-1], pi[:, 1:])
    outgoing = pi[:, :-1] - diagonal
    incoming = pi[:, 1:] - diagonal
    joint = projection.failure_joint(np.full(bins - 1, 1e-6), RATE, LENGTH)
    _, d2, o2, i2, _ = projection.transmission_unexplained(
        pi, diagonal, outgoing, incoming, np.zeros((1, 2 * bins)), np.zeros(2 * bins), np.full(bins, 2), joint)
    total_out, total_in = o2.sum(axis=2), i2.sum(axis=2)
    assert np.all(total_out > 0)
    np.testing.assert_allclose(total_out, total_in, rtol=1e-12, atol=0)
    np.testing.assert_allclose(o2[..., -1], i2[..., :-1].sum(axis=2), rtol=1e-12, atol=0)
    np.testing.assert_allclose(i2[..., -1], o2[..., :-1].sum(axis=2), rtol=1e-12, atol=0)


def test_a_single_bin_component_carries_the_stationary_share():
    """Sol R3 #4: with no edge the marginal and BACKGROUND's ALT still mix at the stationary share."""
    pi = np.array([[[0.5, 0.3, 0.2]]])
    joint = projection.either_joint(projection.failure_joint(np.zeros(0), RATE, LENGTH),
                                    projection.chain_joint(0.01, np.zeros(0), np.zeros(0)))
    p = 1 - (1 - RATE / (RATE + 1 / LENGTH)) * (1 - 0.01)
    empty = np.zeros((1, 0, 3))
    new_pi, _, _, _, alt = projection.transmission_unexplained(
        pi, empty, empty, empty, np.array([[0.1]]), np.array([0.75]), np.array([1]), joint)
    np.testing.assert_allclose(new_pi[0, 0], (1 - p) * pi[0, 0] + p * np.array([0, 0, 1]), rtol=0, atol=ATOL)
    weight = (1 - p) * 0.2
    np.testing.assert_allclose(alt[0, 0], (weight * 0.1 + p * 0.75) / (weight + p), rtol=0, atol=ATOL)


def test_either_joint_keeps_rare_switches_to_relative_precision():
    """Sol R3 #8: events of 'either on' are sums of positive products, exact to rounding even at 1e-11."""
    first = projection.chain_joint(1e-3, np.array([1e-15]), np.array([1e-12]))
    second = projection.chain_joint(1e-3, np.array([1e-11]), np.array([1e-8]))
    k1, e1, l1, u1, _ = first
    k2, e2, l2, u2, _ = second
    off_on = k1 * e2 + e1 * k2 + e1 * e2
    on_off = k1 * l2 + l1 * k2 + l1 * l2
    joint = projection.either_joint(first, second)
    np.testing.assert_allclose(joint[1], off_on, rtol=1e-14, atol=0)
    np.testing.assert_allclose(joint[2], on_off, rtol=1e-14, atol=0)
    np.testing.assert_allclose(sum(np.asarray(x) for x in joint[:4]), 1.0, rtol=0, atol=1e-15)


def test_a_half_switch_edge_reaches_the_stationary_law():
    """Sol R3 #8: at tau = 1/2 the edge is infinitely long: the two ends are independent at the share."""
    joint = projection.failure_joint(np.array([0.5]), 0.01, 100.0)
    p = 0.01 / (0.01 + 0.01)
    np.testing.assert_allclose([x[0] for x in joint[:4]], [(1 - p) ** 2, (1 - p) * p, p * (1 - p), p * p],
                               rtol=0, atol=1e-15)
