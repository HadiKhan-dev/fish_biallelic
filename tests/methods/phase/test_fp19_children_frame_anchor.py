"""FP19: the frame anchor of a sample without a linked parent but with children.

Its homologue order is a convention that only its children's chains tie to its alleles. In each interval between its
non-tie forced breaks the release reads the posterior relative to its frame at the interval's first confidently
heterozygous bin: P(M) post(. | M) + P(M') swap(post(. | M')), with M each label pair's more probable orientation there
(``frame_mask``; an exact tie the gauge's), M' the other orientations and swap exchanging the homologues. With one
weakly informative child the chain given M' mirrors the chain given M, so the sample is phased in its children's frame;
where the children orient parts of the interval independently of the anchor (across a painting tie, or across a label
change), the released relative phase never exceeds the model's own probability. Genotype calls stay those of the
unconditioned posterior."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.contracts.phase import PhaseRates
from haplotype_reconstruction.science.phase import release_kernels as kernels
from haplotype_reconstruction.science.phase.release import (
    anchor_mask,
    frame_mask,
    label_pair_posterior,
    release_sample,
    release_tables,
)
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp19")

B, SITES = 6, 2


def _one_child_model(child_weight):
    """Parent 0 (no linked parent) carries labels (0, 1) on every bin; its one child copies parent homologue 0
    (label 0) and carries label 2 on its other homologue. ``child_weight``: the child's log-emission penalty for
    carrying label 1 instead of 0, per bin (0 = the child gives no frame)."""
    S = 4
    par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    E = np.full((2, S, S, B), -25.0)
    for b in range(B):
        E[0, 0, 1, b] = E[0, 1, 0, b] = 0.0
        E[1, 0, 2, b] = E[1, 2, 0, b] = 0.0
        E[1, 1, 2, b] = E[1, 2, 1, b] = -child_weight
    rates = PhaseRates(np.full(B - 1, 0.02), np.full(B - 1, 0.005), np.full(B - 1, 1e-4), np.full(B - 1, 0.3))
    model = fb.label_model(E, par, rates)
    model.X[0, 0], model.X[0, 1] = 0, 1
    model.V[1, 0] = 0
    model.X[1, 0], model.X[1, 1] = 0, 2
    return model


def _sites():
    site_bin = np.repeat(np.arange(B, dtype=np.int64), SITES)
    # Labels 0 and 2 carry allele 0, labels 1 and 3 allele 1: every bin is heterozygous for the parent.
    alleles = np.repeat(np.array([[0] * B, [1] * B, [0] * B, [1] * B], dtype=np.int8), SITES, axis=1)
    return site_bin, alleles, fb.het_gl(B * SITES)


@pytest.mark.parametrize("child_weight", [0.5, 1.0, 1.5])
def test_one_weak_child_phases_the_parent_in_the_childs_frame(child_weight):
    """The mirrored mode (probability about exp(-B * weight)) is below phase_posterior's odds, yet every
    heterozygote is released phased, homologue 0 carrying label 0's allele (the copy the child takes)."""
    site_bin, alleles, gl = _sites()
    release = release_sample(_one_child_model(child_weight), 0, fb.release_context(site_bin, alleles, gl))
    assert not release.undetermined.any()
    np.testing.assert_array_equal(release.calls, np.tile(np.array([[0, 1]], dtype=np.int8), (B * SITES, 1)))
    assert release.set_breaks == ()


def test_child_without_frame_falls_back_to_the_gauge():
    """A child that gives no frame leaves the two orientations exactly equally probable: the anchor keeps the
    gauge's orientation (label order here), as for a sample without children, and phases every heterozygote."""
    site_bin, alleles, gl = _sites()
    release = release_sample(_one_child_model(0.0), 0, fb.release_context(site_bin, alleles, gl))
    assert not release.undetermined.any()
    np.testing.assert_array_equal(np.sort(release.calls, axis=1), np.tile(np.array([[0, 1]], dtype=np.int8), (B * SITES, 1)))


def test_forced_non_tie_break_anchors_each_interval_and_keeps_the_break():
    """A withheld join (a forced break that is not a painting tie) bounds the anchored intervals: the break stays
    and both sides are phased in the child's frame."""
    site_bin, alleles, gl = _sites()
    ctx = fb.release_context(site_bin, alleles, gl, break_bins=(3,), tie_bins=())
    release = release_sample(_one_child_model(1.0), 0, ctx)
    assert release.set_breaks == (3,)
    assert not release.undetermined.any()
    np.testing.assert_array_equal(release.calls[:, 0], np.zeros(B * SITES, dtype=np.int8))


def test_frame_mask_keeps_the_more_probable_orientation_and_the_gauge_on_exact_ties():
    """One ordering of every pair of distinct labels: the more probable one, or anchor_mask's on an exact tie;
    homozygous pairs always allowed."""
    S = 4
    labels = np.arange(S, dtype=np.int64)
    alleles = np.array([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=np.int8)
    pair = np.zeros((S, S))
    pair[1, 0], pair[0, 1] = 0.6, 0.3  # (1, 0) more probable than the label order
    pair[2, 3] = pair[3, 2] = 0.05  # exact tie
    mask = frame_mask(pair, labels, labels, alleles)
    gauge = anchor_mask(pair, labels, labels, alleles)
    assert mask[1, 0] and not mask[0, 1]
    assert mask[2, 3] == gauge[2, 3] and mask[3, 2] == gauge[3, 2] and mask[2, 3] != mask[3, 2]
    assert np.all(np.diag(mask))
    off = ~np.eye(S, dtype=bool)
    np.testing.assert_array_equal((mask ^ mask.T)[off], np.ones(S * S - S, dtype=bool))


# ------------------------------------------------- relative phase that the children orient apart from the anchor
def _relative_phase_probability(model, S, pair_a, b, pair_b):
    """The model's own probability that the orientation of ``pair_b`` at bin ``b`` relative to that of ``pair_a`` at
    bin 0 is (pair_a, pair_b) or its mirror: P(a) P(b | a) + P(a') (1 - P(b | a')), each orientation restricted at
    bin 0 of the complete chain."""
    tables = release_tables(model, 0)
    em, T0, T1, TG = tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition
    labs0, labs1 = tables.labels0, tables.labels1
    B = em.shape[0]
    alpha, beta = kernels.chain_messages(em, T0, T1, TG)
    post = label_pair_posterior(kernels.posterior_bins(alpha, beta), labs0, labs1, S)
    first = post[0, pair_a[0], pair_a[1]] / (post[0, pair_a[0], pair_a[1]] + post[0, pair_a[1], pair_a[0]])

    def given(orientation):
        mask = np.eye(S, dtype=np.bool_)
        mask[orientation] = True
        forward = kernels.forward_from(kernels.restricted(alpha[0], mask), em, T0, T1, TG, 1, B)
        later = label_pair_posterior(kernels.posterior_bins(forward, beta[1:]), labs0[1:], labs1[1:], S)
        x, y = pair_b
        return later[b - 1, x, y] / (later[b - 1, x, y] + later[b - 1, y, x])

    return first * given(pair_a) + (1.0 - first) * (1.0 - given(pair_a[::-1]))


def _phased_together(release, sites_a, sites_b, bin_a, bin_b):
    """True when some site of each group is released phased and no phase-set break separates the two bins."""
    phased = ~release.undetermined & (release.calls[:, 0] != release.calls[:, 1]) & (release.calls[:, 0] >= 0)
    separated = any(bin_a < cut <= bin_b for cut in release.set_breaks)
    return bool(phased[sites_a].any() and phased[sites_b].any() and not separated)


def _tie_model(weak, strong):
    """Parent 0 (no linked parent): bins 0-3 pair (0, 1), bins 4-5 homozygous (2, 2) (painting ties at 4 and 6), bins
    6-11 pair (3, 4). Its one child copies parent homologue 0 and carries label 5; its evidence for that copy is
    ``weak`` nats per bin before the tie and ``strong`` after it."""
    S, B = 6, 12
    par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    pairs = [(0, 1)] * 4 + [(2, 2)] * 2 + [(3, 4)] * 6
    E = np.full((2, S, S, B), -25.0)
    for b, (x, y) in enumerate(pairs):
        E[0, x, y, b] = E[0, y, x, b] = 0.0
        good, bad, weight = (0, 1, weak) if b < 4 else (2, None, 0.0) if b < 6 else (3, 4, strong)
        E[1, good, 5, b] = E[1, 5, good, b] = 0.0
        if bad is not None:
            E[1, bad, 5, b] = E[1, 5, bad, b] = -weight
    rates = PhaseRates(np.full(B - 1, 0.02), np.full(B - 1, 1e-5), np.full(B - 1, 1e-4), np.full(B - 1, 0.3))
    model = fb.label_model(E, par, rates)
    model.X[0, 0] = [p[0] for p in pairs]
    model.X[0, 1] = [p[1] for p in pairs]
    model.V[1, 0] = 0
    model.X[1, 0] = model.X[0, 0]
    model.X[1, 1] = 5
    return model, S, B


def test_relative_phase_across_a_painting_tie_does_not_exceed_the_models_probability():
    """The child orients the two sides of the tie separately: the far side's frame is nearly certain, the anchor
    side's is not (the model puts the relative phase across the tie near 0.77). The anchor side is phased; the far
    side is not released in the same phase set (the tie bridging reads the posterior relative to the anchor)."""
    model, S, B = _tie_model(0.3, 5.0)
    probability = _relative_phase_probability(model, S, (0, 1), 6, (3, 4))
    assert probability < 0.9  # the fixture's margin below phase_posterior (0.999)
    site_bin = np.repeat(np.arange(B, dtype=np.int64), SITES)
    alleles = np.repeat(np.array([0, 1, 0, 0, 1, 0], dtype=np.int8)[:, None], B * SITES, axis=1)
    gl = fb.het_gl(B * SITES)
    gl[4 * SITES : 6 * SITES] = np.array([1.0, 1e-4, 1e-4], dtype=np.float32)  # homozygous across the tie
    release = release_sample(model, 0, fb.release_context(site_bin, alleles, gl, break_bins=(4, 6), tie_bins=(4, 6)))
    near, far = np.flatnonzero(site_bin < 4), np.flatnonzero(site_bin >= 6)
    assert not release.undetermined[near].any()
    assert not _phased_together(release, near, far, 0, 6)


def test_relative_phase_across_a_label_change_does_not_exceed_the_models_probability():
    """No tie: bins 0-3 pair (0, 1) with no child evidence, then homologue 1 changes label (pair (0, 2)) where the
    child's evidence is strong. Which homologue changed is uncertain, so the model puts the relative phase of bin 0
    and bin 8 near 0.9966, below phase_posterior: the two are not released phased in one set."""
    S, B = 6, 12
    par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    pairs = [(0, 1)] * 4 + [(0, 2)] * 8
    E = np.full((2, S, S, B), -25.0)
    for b, (x, y) in enumerate(pairs):
        E[0, x, y, b] = E[0, y, x, b] = 0.0
        other, weight = (1, 0.0) if b < 4 else (2, 5.0)
        E[1, 0, 5, b] = E[1, 5, 0, b] = 0.0  # the child copies parent homologue 0 (label 0)
        E[1, other, 5, b] = E[1, 5, other, b] = -weight
    rates = PhaseRates(np.full(B - 1, 0.02), np.full(B - 1, 1e-5), np.full(B - 1, 1e-4), np.full(B - 1, 0.3))
    model = fb.label_model(E, par, rates)
    model.X[0, 0] = [p[0] for p in pairs]
    model.X[0, 1] = [p[1] for p in pairs]
    model.V[1, 0] = 0
    model.X[1, 0] = model.X[0, 0]
    model.X[1, 1] = 5
    probability = _relative_phase_probability(model, S, (0, 1), 8, (0, 2))
    assert probability < 0.998  # the fixture's margin below phase_posterior (0.999)
    site_bin = np.repeat(np.arange(B, dtype=np.int64), SITES)
    # Labels 1 and 2 both carry allele 1: every site is heterozygous.
    alleles = np.repeat(np.array([0, 1, 1, 0, 1, 0], dtype=np.int8)[:, None], B * SITES, axis=1)
    release = release_sample(model, 0, fb.release_context(site_bin, alleles, fb.het_gl(B * SITES)))
    first, eighth = np.flatnonzero(site_bin == 0), np.flatnonzero(site_bin == 8)
    assert not release.undetermined[first].any()
    assert not _phased_together(release, first, eighth, 0, 8)
