"""Projected read history against independent dense contractions and fixed-recipient scores."""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import pilot, read_factor, read_operator
from haplotype_reconstruction.science.painting.transitions import destination_law
from haplotype_reconstruction.science.shared.observation import miss_likelihoods

pytestmark = pytest.mark.method_unit("pr06")


def _problem(classes=5, *, founders=3, foreign=True, compact=False):
    """Symmetric class chain, no sharing through high persistence, missing runs and a bypassed row."""
    rng = np.random.default_rng(449)
    n, sites = 5, 60
    starts = np.array([0, 20, 28, 34, 40], dtype=np.int64)
    stops = np.r_[starts[1:], sites]
    labels = founders + 1
    persistence = np.array([0.98, 0.75, 0.96, 0.0, 0.4])
    survival = np.repeat(persistence[:, None], sites, axis=1)
    survival[:, 0] = 1.0
    law = np.full((sites, n, classes), 1.0 / classes)
    keep = survival.T[..., None, None]
    transition = keep * np.eye(classes) + (1.0 - keep) * law[:, :, None]
    depth = np.array([0.02, 0.08, 0.0, 0.0, 0.0]) if foreign else np.zeros(n)
    counts = rng.integers(1, 6, (n, sites, 2)).astype(float)
    counts[0, 2:5] = counts[1, 27:38] = counts[2, 18:21] = counts[3, -4:] = 0.0
    seen = counts.sum(axis=2) > 0
    error = np.full(n, 0.01)
    alt = rng.uniform(0.02, 0.98, (labels, sites))
    if compact:
        # Duplicate deterministic and fractional named calls, both heterozygote
        # orders and independent BACKGROUND. Rotate across tile and bin boundaries.
        calls = np.array([0.0, 1.0, 0.0, 1.0, 0.27, 0.27])
        alt[:-1] = calls[(np.arange(founders)[:, None] + np.arange(sites)) % len(calls)]
        alt[-1] = 0.73
    half = np.linspace(0.62, 0.99, (classes - 1) // 2)
    het = np.r_[0.5, half, 1.0 - half]
    success = np.stack((np.full_like(het, 0.01), het, 1.0 - het, np.full_like(het, 0.99)))
    class_lik = success ** counts[..., 1, None, None] * (1.0 - success) ** counts[..., 0, None, None]
    p = np.array([0.01, 0.5, 0.99])
    gl = p ** counts[..., 1, None] * (1.0 - p) ** counts[..., 0, None]
    gl /= gl.sum(axis=2, keepdims=True)
    miss = rng.choice([-0.035, 0.0, 0.02], sites)
    gl = miss_likelihoods(gl, miss, 0.5)
    background = gl @ np.array([0.25, 0.5, 0.25])
    bypass = np.array([False, False, False, False, True])
    tape, initial = read_operator.coherent_site_tables(
        (transition, law, class_lik),
        seen,
        alt,
        gl,
        background,
        0.02,
        starts,
        stops,
        counts,
        error,
        rng.uniform(0.0, 0.05, seen.shape),
        survival,
        depth,
        bypass,
        allele_misread=0.003,
        miss=miss,
        homozygote_factor=0.5,
    )
    raw = rng.normal(-20.0, 1.0, size=(n, labels, labels, len(starts)))
    raw = raw + raw.swapaxes(1, 2)
    inv_design = rng.uniform(0.2, 1.0, (n, len(starts)))
    prior = destination_law(labels, 0.03)
    return tape, initial, raw.reshape(n, labels**2, -1), inv_design, prior, np.array([0.03, 0.45, 0.004, 0.015])


@pytest.mark.parametrize("classes", [3, 5, 7, 9])
def test_fixed_recipient_limit_including_zero_donor_and_compressed_runs(classes):
    tape, initial, raw, strength, prior, resets = _problem(classes)
    correction = pilot.coherent_likelihood(tape, initial, raw, strength, prior, np.zeros_like(resets))
    matrices, scales = read_operator.coherent_bin_matrices(tape, initial, strength)
    # With no copying reset each pair keeps its own history. Undo the matched
    # tempering of the matrix action, one bin at a time in chronological order.
    law = np.broadcast_to(initial[:, None, :], (*correction.shape[:2], initial.shape[1]))
    expected = np.empty_like(scales)
    for b in range(len(resets) + 1):
        law = np.einsum("npi,npij->npj", law, matrices[:, :, b])
        mass = law.sum(axis=-1)
        expected[:, :, b] = (scales[:, :, b] + np.log(mass)) / strength[:, b, None]
        law /= mass[..., None]
    # Both terms use the same stored matrix, so its float32 normalization cancels.
    np.testing.assert_allclose(correction, expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(correction[-1], 0.0, atol=1e-10)
    for kernel in (pilot._filter, pilot._filter_sample, pilot._transport):
        assert set(kernel.signatures) <= set(kernel.kernel_declaration.overloads)


@pytest.mark.parametrize("classes", [3, 5, 7, 9])
def test_compact_coefficients_preserve_pair_specific_histories(classes, monkeypatch):
    args = _problem(classes, founders=6, compact=True)
    assert read_operator._compact_codes(args[0][4]).size
    reused = pilot.coherent_likelihood(*args)
    monkeypatch.setattr(pilot, "_compact_codes", lambda alt: np.empty((0, 0), dtype=np.int64))
    fresh = pilot.coherent_likelihood(*args)
    # Both sweep the same chronological observations and transport every pair.
    np.testing.assert_allclose(reused, fresh, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("reset", [0.0, 0.02, 0.43, 1.0])
def test_unordered_transport_matches_two_independent_dense_track_redraws(reset):
    rng = np.random.default_rng(448)
    classes, labels = 5, 4
    first, second = np.triu_indices(labels)
    swap = read_factor.swap_classes(1)
    prior = np.array([0.36, 0.22, 0.31, 0.11])
    weights = rng.random((labels, labels))
    weights += weights.T
    weights /= weights.sum()
    # The first two features are joint own and donor mass. The third is
    # conditional on foreign occupancy, and must travel with that mass.
    own, donor, conditional = (rng.random((labels, labels, c)) for c in (classes, labels, classes))
    own += own.swapaxes(0, 1)[..., swap]
    donor += donor.swapaxes(0, 1)
    conditional += conditional.swapaxes(0, 1)[..., swap]
    norm = own.sum(axis=-1) + donor.sum(axis=-1)
    own /= norm[..., None]
    donor /= norm[..., None]
    conditional /= conditional.sum(axis=-1, keepdims=True)
    weights_new, own_new, donor_new, conditional_new = (
        array[first, second].copy() for array in (weights, own, donor, conditional)
    )
    columns = 1 + labels + 2 * classes
    pilot._transport(
        first,
        second,
        prior,
        reset,
        swap,
        weights_new,
        own_new,
        donor_new,
        conditional_new,
        np.empty((labels, columns)),
        np.empty(columns),
    )
    transition = (1.0 - reset) * np.eye(labels) + reset * prior
    expected = (transition.T @ weights @ transition)[first, second]
    np.testing.assert_allclose(weights_new, expected, rtol=1e-9, atol=1e-10)

    def mixed(values):
        return np.einsum("ij,ia,jb,ijc->abc", weights, transition, transition, values)[first, second]

    joint_donor = mixed(donor)
    ref = mixed(conditional * donor.sum(axis=-1, keepdims=True)) / joint_donor.sum(axis=1, keepdims=True)
    # The dense and factored contractions have different summation orders.
    np.testing.assert_allclose(own_new, mixed(own) / expected[:, None], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(donor_new, joint_donor / expected[:, None], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(conditional_new, ref, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("founders,foreign", [(3, False), (30, True)])
def test_reordering_founders_reflects_read_orientation_and_keeps_background(founders, foreign):
    tape, initial, raw, strength, prior, resets = _problem(founders=founders, foreign=foreign)
    labels = len(prior)
    order = np.r_[np.arange(founders)[::-1], founders]
    original = pilot.coherent_likelihood(tape, initial, raw, strength, prior, resets)
    permuted = (*tape[:4], tape[4][order], *tape[5:])
    scores = raw.reshape(len(initial), labels, labels, -1)[:, order][:, :, order]
    result = pilot.coherent_likelihood(permuted, initial, scores.reshape(raw.shape), strength, prior[order], resets)
    x, y = np.triu_indices(labels)
    index = np.empty((labels, labels), dtype=np.int64)
    index[x, y] = index[y, x] = np.arange(len(x))
    assert np.isfinite(result).all()
    # Label order changes floating point sums over donors and pairs.
    np.testing.assert_allclose(result, original[:, index[order[x], order[y]]], rtol=1e-9, atol=1e-9)


def test_zero_donor_filter_matches_ordered_recipient_and_read_law_at_every_edge():
    """Direct ordered recipient × class filter with positive read survival and copying resets.

    No donor means no conditional factorization. Work through a single sample,
    retaining every orientation and transition, including wholly missing bins.
    """
    tape, initial, raw, strength, prior, resets = _problem(foreign=False)
    result = pilot.coherent_likelihood(tape, initial, raw, strength, prior, resets)
    starts, stops, first, second, alt, transition, _, _, kappa, _, _, _, seen, gl, bg, eps, err = tape[:17]
    s = 1
    labels, classes = len(prior), initial.shape[1] - 1
    named = np.arange(labels - 1)
    channel = np.array([[1.0 - err, err], [err, 1.0 - err]])
    ordered_channel = np.kron(channel, channel)
    current = np.broadcast_to(initial[s, :classes], (labels, labels, classes))
    pair_mass = np.outer(prior, prior)
    for b, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        log_change = np.zeros_like(pair_mass)
        # Every transition, including gaps within an unobserved run, applies
        # before the site observation. Only the production kernel compresses.
        for t in range(start, stop):
            current = current @ transition[t, s]
            if not seen[s, t]:
                continue
            x, y = alt[:, t, None], alt[None, :, t]
            cfg = np.stack(((1.0 - x) * (1.0 - y), (1.0 - x) * y, x * (1.0 - y), x * y), axis=-1)
            cfg[named, named, 0] = 1.0 - alt[named, t]
            cfg[named, named, 1:3] = 0.0
            cfg[named, named, 3] = alt[named, t]
            components = (cfg @ ordered_channel) * gl[s, t, [0, 1, 1, 2]]
            base = (1.0 - eps) * components.sum(axis=-1) + eps * bg[s, t]
            actual = (1.0 - eps) * (components @ kappa[s, t]) + eps * bg[s, t]
            current *= actual / base[..., None]
            increment = current.sum(axis=-1)
            current /= increment[..., None]
            log_change += np.log(increment)
        # Direct and compressed gap products have different reduction orders.
        np.testing.assert_allclose(result[s, :, b], log_change[first, second], rtol=1e-9, atol=1e-9)
        if b < len(resets):
            tr = (1.0 - resets[b]) * np.eye(labels) + resets[b] * prior
            pair_mass *= np.exp(strength[s, b] * (raw[s, :, b].reshape(labels, labels) + log_change))
            joint = np.einsum("ia,jb,ij,ijc->abc", tr, tr, pair_mass, current)
            pair_mass = joint.sum(axis=-1)
            current = joint / pair_mass[..., None]
            pair_mass /= pair_mass.sum()
