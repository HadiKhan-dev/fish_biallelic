"""The observation law's ALT-loss (miss) channel: algebra against independent enumerations, m = 0 identity, views."""

import itertools

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.refit import SiteMiss
from haplotype_reconstruction.science.shared.observation import (
    MissedLikelihoods,
    background_likelihoods,
    coded_source,
    miss_class_ratios,
    miss_likelihoods,
    miss_rates,
    miss_unordered,
    missed_view,
    misread_matrix,
    misread_ordered,
    mix_likelihoods,
)
from haplotype_reconstruction.science.shared.parameters import HOMOZYGOTE_MISS_FACTOR

# Continuous values agree to well above last-bit drift of a few products and sums, well below any meaningful scale.
# AGENTS 2.6: well above last-bit drift of a few products and sums, well below any meaningful scale.
RTOL, ATOL = 1e-9, 1e-10


def _channel(likelihood, m, f):
    """Independent L_m: the read dosage h is reported as itself with probability 1 - loss(h), else as REF-only reads."""
    loss = (0.0, m, m * f)
    return np.array([(1 - loss[h]) * likelihood[h] + loss[h] * likelihood[0] for h in range(3)])


def _enumerated(likelihood, law, cohort, epsilon, d, m, f):
    """sum over the generative model: keep (1 - eps): true g ~ law, each allele misread with d, the read dosage's
    evidence lost with m (h = 1) or m f (h = 2); redraw (eps): latent g ~ cohort law, lost likewise, no misread."""
    loss = (0.0, m, m * f)
    observed = lambda h: (1 - loss[h]) * likelihood[h] + loss[h] * likelihood[0]  # noqa: E731
    keep = 0.0
    for g, p in enumerate(law):
        alleles = [(0, 0), (0, 1), (1, 1)][g]
        for flips in itertools.product((0, 1), repeat=2):
            weight = np.prod([d if f_ else 1 - d for f_ in flips])
            h = sum(a ^ f_ for a, f_ in zip(alleles, flips, strict=True))
            keep += p * weight * observed(h)
    redraw = sum(q * observed(g) for g, q in enumerate(cohort))
    return (1 - epsilon) * keep + epsilon * redraw


@pytest.mark.method_unit("ob02")
def test_zero_rate_changes_nothing_and_returns_the_same_objects():
    rng = np.random.default_rng(1)
    gl = rng.random((5, 7, 3))
    assert miss_likelihoods(gl, np.zeros(7)) is gl  # m = 0: the very same input
    assert missed_view(gl, np.zeros(7)) is gl
    assert missed_view(gl, None) is gl
    assert SiteMiss(np.zeros(0, np.int64), np.zeros(0)).dense(7) is None
    # exact by construction: the scalar kernel returns its inputs at m = 0
    assert miss_unordered(0.3, 0.5, 0.2, 0.0, 0.0) == (0.3, 0.5, 0.2)
    ratios = rng.random((4, 3))
    before = ratios.copy()
    miss_class_ratios(ratios, 0.3, 0.5, 0.2, 0.0, 0.0)
    assert_array_equal(ratios, before)
    assert HOMOZYGOTE_MISS_FACTOR == 0.0


@pytest.mark.method_unit("ob02")
@pytest.mark.parametrize("f", [0.0, 0.3])
def test_channel_and_mixture_match_the_enumerated_model_at_nonzero_rates(f):
    rng = np.random.default_rng(2)
    epsilon, d = 0.03, 0.004
    for _ in range(20):
        likelihood = rng.random(3) + 1e-3
        m = rng.uniform(0.05, 0.97)
        law = rng.dirichlet(np.ones(3))
        cohort = rng.dirichlet(np.ones(3))
        lm = miss_likelihoods(likelihood[None, None, :], np.array([m]), f)[0, 0]
        assert_allclose(lm, _channel(likelihood, m, f), rtol=RTOL, atol=ATOL)
        assert_allclose(miss_unordered(*likelihood, m, f), lm, rtol=RTOL, atol=ATOL)
        # the mixed likelihoods and the redraw on L_m (B_m from the latent cohort law), scored under a law
        background = background_likelihoods(lm[None, None, :], np.array([[[cohort[0], cohort[2]]]]))
        mixed = mix_likelihoods(lm[None, None, :], background, epsilon, d)[0, 0]
        scored = float(law @ mixed)
        assert_allclose(scored, _enumerated(likelihood, law, cohort, epsilon, d, m, f), rtol=RTOL, atol=ATOL)
        # centred score log(P' / B_m) >= log eps
        assert np.log(scored / background[0, 0]) >= np.log(epsilon) - 1e-10


@pytest.mark.method_unit("ob02")
def test_genotype_posterior_algebra_under_the_channel():
    """Posterior of the true dosage given a law: (1 - eps) p(g) (K_d L_m)(g) + eps q(g) L_m(g), normalised, equals
    the enumeration over the latent branches; a REF-only cell at a hard site no longer contradicts a het."""
    epsilon, d, m = 0.01, 0.002, 0.9
    law = np.array([0.0, 1.0, 0.0])                 # the model says het
    cohort = np.array([0.5, 0.4, 0.1])
    ref_only = np.array([1.0, 2.0**-12, 1e-30])       # 12 REF reads, no ALT
    lm = miss_likelihoods(ref_only[None, None], np.array([m]))[0, 0]
    keep = misread_matrix(d) @ lm
    posterior = (1 - epsilon) * law * keep + epsilon * cohort * lm
    posterior /= posterior.sum()
    enumerated = np.array([
        (1 - epsilon) * law[g] * sum(misread_matrix(d)[g, h] * _channel(ref_only, m, 0.0)[h] for h in range(3))
        + epsilon * cohort[g] * _channel(ref_only, m, 0.0)[g] for g in range(3)])
    assert_allclose(posterior, enumerated / enumerated.sum(), rtol=RTOL, atol=ATOL)
    assert posterior[1] > 0.99                     # with m = 0 the redraw would carry the cell to hom-REF
    plain = (1 - epsilon) * law * (misread_matrix(d) @ ref_only) + epsilon * cohort * ref_only
    assert plain[0] / plain.sum() > 0.5


@pytest.mark.method_unit("ob02")
@pytest.mark.parametrize("f", [0.0, 0.2])
def test_read_class_terms_split_the_miss_branch_before_the_misread(f):
    """(1 - m) L(1) kappa_1(c) + m L(0) kappa_0(c) per ordered configuration, then K_d, plus eps B_m; the class law
    still averages every kappa' to 1."""
    rng = np.random.default_rng(3)
    epsilon, d = 0.02, 0.003
    classes = 5
    for _ in range(10):
        likelihood = rng.random(3) + 1e-3
        m = rng.uniform(0.1, 0.95)
        law = rng.dirichlet(np.ones(classes))
        counts = rng.random((4, classes)) + 0.05
        kappa = counts / (counts @ law)[:, None]       # sum_c law(c) kappa_g(c) = 1
        lm = np.array(miss_unordered(*likelihood, m, f))
        adjusted = kappa.copy()
        miss_class_ratios(adjusted, lm[0], lm[1], lm[2], m, f)
        assert_allclose(adjusted @ law, np.ones(4), rtol=RTOL, atol=ATOL)
        cohort = rng.dirichlet(np.ones(3))
        background = float(cohort @ lm)
        loss = (0.0, m, m, m * f)
        raw = (likelihood[0], likelihood[1], likelihood[1], likelihood[2])
        for c in range(classes):
            # independent: terms before K_d, then kron(F, F) in 00, 01, 10, 11 order
            terms = np.array([(1 - loss[a]) * raw[a] * kappa[a, c] + loss[a] * likelihood[0] * kappa[0, c]
                              for a in range(4)])
            flip = np.array([[1 - d, d], [d, 1 - d]])
            expected = (1 - epsilon) * (np.kron(flip, flip) @ terms) + epsilon * background
            k00, k01, k10, k11 = adjusted[:, c]
            got = (1.0 - epsilon) * np.array(
                misread_ordered(lm[0] * k00, lm[1] * k01, lm[1] * k10, lm[2] * k11, d)
            ) + epsilon * background
            assert_allclose(got, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("ob02")
def test_zero_depth_cells_are_unchanged_by_the_channel():
    flat = np.full((2, 3, 3), 1.0 / 3.0)
    lm = miss_likelihoods(flat, np.array([0.0, 0.5, 0.97]))
    assert_allclose(lm, flat, rtol=RTOL, atol=ATOL)  # L(1) = L(0): the lost and kept branches coincide
    kappa = np.ones((4, 3))
    miss_class_ratios(kappa, 1 / 3, 1 / 3, 1 / 3, 0.9, 0.0)
    assert_allclose(kappa, 1.0, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("ob02")
def test_the_view_gathers_through_the_channel_and_is_accepted_as_evidence_likelihoods():
    rng = np.random.default_rng(4)
    gl = rng.random((4, 6, 3))
    rates = np.array([0.0, 0.9, 0.0, 0.5, 0.0, 0.0])
    view = MissedLikelihoods(gl, rates)
    columns = np.array([1, 3, 4])
    assert_allclose(view.gather(slice(1, 3), columns), miss_likelihoods(gl[1:3][:, columns], rates[columns]),
                    rtol=RTOL, atol=ATOL)
    assert_allclose(view.gather(slice(None), slice(0, 6)), miss_likelihoods(gl, rates), rtol=RTOL, atol=ATOL)
    assert not hasattr(view, "resident_columns")  # a dense source offers no resident copy
    assert coded_source(view) is gl
    got, f = miss_rates(view, columns)
    assert_array_equal(got, rates[columns])
    assert f == HOMOZYGOTE_MISS_FACTOR
    assert_array_equal(miss_rates(gl, columns)[0], np.zeros(3))
    evidence = ContigEvidence(
        contig="c", sample_ids=tuple("abcd"), positions=np.arange(6) * 10 + 1, likelihoods=view,
        observed=np.ones((4, 6), bool), discovery_sites=np.ones(6, bool), founder_excluded=np.zeros(4, bool),
        site_information=np.zeros(6, dtype=np.float64), counts=None, cohort_frequencies=None, loo_frequencies=None,
        payload_identity="p",
    )
    assert evidence.likelihoods is view


@pytest.mark.method_unit("ob02")
@pytest.mark.parametrize("factor", [0.0, 0.3])
def test_the_loss_channel_is_equivariant_under_swapping_ref_and_alt(factor):
    """L_m of the swapped likelihoods (0 <-> 2) at the reversed rates is the swapped L_m, for the dense channel, the
    scalar kernel and the read-class factors (configurations 00 <-> 11, 01 <-> 10)."""
    from haplotype_reconstruction.science.shared.observation import miss_class_ratios, miss_likelihoods, miss_unordered

    rng = np.random.default_rng(41)
    likelihoods = rng.dirichlet(np.ones(3), size=(4, 6))
    rates = np.array([0.0, 0.9, -0.9, 0.4, -0.6, 0.97])
    channel = miss_likelihoods(likelihoods, rates, factor)
    # the same operations on mirrored values: agreement to rounding (scientific tolerance, AGENTS 2.6)
    assert_allclose(miss_likelihoods(likelihoods[..., ::-1], -rates, factor), channel[..., ::-1], rtol=1e-9,
                    atol=1e-10)
    for rate, (l0, l1, l2) in zip(rates, likelihoods[0], strict=True):
        assert_allclose(miss_unordered(l2, l1, l0, -rate, factor)[::-1], miss_unordered(l0, l1, l2, rate, factor),
                        rtol=1e-9, atol=1e-10)
        ratios = rng.uniform(0.2, 2.0, (4, 5))
        g = miss_unordered(l0, l1, l2, rate, factor)
        direct = ratios.copy()
        miss_class_ratios(direct, g[0], g[1], g[2], rate, factor)
        mirrored = np.ascontiguousarray(ratios[::-1])
        miss_class_ratios(mirrored, g[2], g[1], g[0], -rate, factor)
        assert_allclose(mirrored[::-1], direct, rtol=1e-9, atol=1e-10)
