"""FP15: the exact conditional block forward/backward posterior (gauge starting at zero, an anchor mask enforced in
both directions, gauge and other-slot states summed in declared row order, the small-log-mass cutoff), the label-pair
posterior, and the release's descendant order that is the same in both solves."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.science.phase import release_kernels as rk
from haplotype_reconstruction.science.phase.release import label_pair_posterior, release_tables
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp15")

PEDIGREE = [[-1, -1], [-1, -1], [0, 1], [0, -1], [3, -1]]
S, B = 2, 3
# Posteriors are probabilities from sums of ~10^3 exponentials; 1e-10 is far above rounding, far below any threshold.
ATOL = 1e-10


def _setup(seed, reverse=False):
    rng = np.random.default_rng(seed)
    E = fb.symmetric_emissions(rng, len(PEDIGREE), S, B, scale=1.5)
    rates = fb.random_rates(rng, B, S)
    X, V = fb.random_state(rng, PEDIGREE, S, B, not_copy=0.2)
    model = fb.label_model(E, PEDIGREE, rates, reverse=reverse)
    model.X[:], model.V[:] = X, V
    return model, fb.Reference(E, PEDIGREE, rates), X, V


def _brute_posterior(reference, X, V, n, model, mask=None, anchor=-1):
    """Sum-product over every block path: post[b, s0, s1] with weights exp(J(path))."""
    n0 = S + 2 if model.par[n, 0] >= 0 else S
    n1 = S + 2 if model.par[n, 1] >= 0 else S
    values, paths = fb.enumerate_block(reference, X, V, n)
    keep = np.ones(len(paths), dtype=bool)
    if anchor >= 0:
        keep = np.asarray([mask[p[0][anchor], p[1][anchor]] for p in paths])
    weights = np.exp(values - values[keep].max()) * keep
    post = np.zeros((B, n0, n1))
    for w, (p0, p1, _) in zip(weights, paths):
        post[np.arange(B), p0, p1] += w
    return post / weights.sum()


@pytest.mark.parametrize("sample", [0, 2, 3, 4])
@pytest.mark.parametrize("seed", [71, 72])
def test_block_posterior_equals_brute_force_sum_product_over_every_block_path(seed, sample):
    model, reference, X, V = _setup(seed)
    tables = release_tables(model, sample)
    post = rk.forward_backward(
        tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition, -1, np.ones((1, 1), bool)
    )
    np.testing.assert_allclose(post, _brute_posterior(reference, X, V, sample, model), rtol=0, atol=ATOL)
    np.testing.assert_allclose(post.sum(axis=(1, 2)), 1.0, rtol=0, atol=1e-10)


@pytest.mark.parametrize("anchor", [0, 1, 2])
@pytest.mark.parametrize("seed", [73, 74])
def test_anchor_mask_is_enforced_in_both_directions(seed, anchor):
    model, reference, X, V = _setup(seed)
    sample = 0  # a parent with children: the gauge is part of the block
    tables = release_tables(model, sample)
    rng = np.random.default_rng(seed + 100)
    mask = rng.random((S, S)) < 0.5
    mask[0, 1] = True  # never empty
    em, T0, T1, TG = tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition
    post = rk.forward_backward(em, T0, T1, TG, anchor, mask)
    expected = _brute_posterior(reference, X, V, sample, model, mask=mask, anchor=anchor)
    np.testing.assert_allclose(post, expected, rtol=0, atol=ATOL)
    assert np.all(post[anchor][~mask] == 0.0)  # excluded states carry no mass at the anchor (exact: NEG weights)
    # the partial-message kernels the release uses give the same anchored posteriors
    alpha, beta = rk.chain_messages(em, T0, T1, TG)
    np.testing.assert_allclose(rk.posterior_bins(alpha, beta), rk.forward_backward(em, T0, T1, TG, -1, mask), atol=1e-10)
    pieces = np.zeros_like(post)
    if anchor > 0:
        before = rk.backward_to(beta[anchor], em, T0, T1, TG, 0, anchor, mask)
        pieces[:anchor] = rk.posterior_bins(alpha[:anchor], before)
    last = rk.restricted(alpha[anchor], mask)
    pieces[anchor] = rk.posterior_bins(last[None], beta[anchor : anchor + 1])[0]
    if anchor + 1 < B:
        forward = rk.forward_from(last, em, T0, T1, TG, anchor + 1, B)
        pieces[anchor + 1 :] = rk.posterior_bins(forward, beta[anchor + 1 :])
    np.testing.assert_allclose(pieces, post, rtol=0, atol=1e-10)


@pytest.mark.parametrize("seed", [75, 76])
def test_gauge_starts_at_zero(seed):
    model, _, _, _ = _setup(seed)
    tables = release_tables(model, 0)
    alpha, _ = rk.chain_messages(tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition)
    assert np.all(alpha[0, :, :, 1] <= -1e299)  # gauge 1 is impossible at bin 0 (the NEG weight)


@pytest.mark.parametrize("sample", [0, 2, 3])
def test_label_pair_posterior_sums_block_states_by_their_labels(sample):
    model, _, X, _ = _setup(77)
    tables = release_tables(model, sample)
    post = rk.forward_backward(
        tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition, -1, np.ones((1, 1), bool)
    )
    pairs = label_pair_posterior(post, tables.labels0, tables.labels1, S)
    expected = np.zeros((B, S, S))
    for b in range(B):
        for s0 in range(post.shape[1]):
            for s1 in range(post.shape[2]):
                expected[b, tables.labels0[b, s0], tables.labels1[b, s1]] += post[b, s0, s1]
    np.testing.assert_allclose(pairs, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(pairs.sum(axis=(1, 2)), 1.0, rtol=0, atol=1e-10)
    # a linked slot's copy states carry the parent's labels, its not-a-copy states their own label
    for k in range(2):
        p = model.par[sample, k]
        labels = (tables.labels0, tables.labels1)[k]
        if p >= 0:
            np.testing.assert_array_equal(labels[:, 0], X[p, 0])
            np.testing.assert_array_equal(labels[:, 1], X[p, 1])
            np.testing.assert_array_equal(labels[:, 2:], np.tile(np.arange(S), (B, 1)))


def test_release_tables_are_identical_in_both_solves_for_the_same_state():
    """Release sums descendants in depth / ascending-index order for both solves: the same final state gives
    bit-identical factors (same operations in the same order)."""
    first, _, X, V = _setup(78, reverse=False)
    mirror, _, _, _ = _setup(78, reverse=True)
    for n in range(len(PEDIGREE)):
        a, b = release_tables(first, n), release_tables(mirror, n)
        for field in ("emissions", "transition0", "transition1", "gauge_transition", "labels0", "labels1"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def test_small_log_mass_is_cut_without_renormalisation():
    """A state whose log mass is more than 700 nats below the bin total contributes exactly zero."""
    alpha = np.full((1, 2, 2, 1), -1e300)
    beta = np.zeros((1, 2, 2, 1))
    alpha[0, 0, 0, 0] = 0.0
    alpha[0, 0, 1, 0] = -699.0
    alpha[0, 1, 0, 0] = -701.0
    post = rk.posterior_bins(alpha, beta)
    assert post[0, 1, 0] == 0.0 and post[0, 1, 1] == 0.0  # below the floor: dropped (exact)
    np.testing.assert_allclose(post[0, 0, 1], np.exp(-699.0), rtol=1e-9)
    np.testing.assert_allclose(post[0, 0, 0], 1.0, rtol=1e-9)
