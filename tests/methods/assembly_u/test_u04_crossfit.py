"""u04: cross-fitted variational EM, conservative release and held-out carrier profiles.

Spec (docs/methods/assembly.md#u04): each held-out fold is painted with calls released by a fit on the other fold;
without informative training data the pre-fill panel is kept and the absence recorded; only conservative calls are
released (posterior, carrier support, non-exchangeable founders); held-out carrier profiles never use the sample's
own evidence in the release that defines them.
"""

from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.alleles import site_posterior
from haplotype_reconstruction.science.assembly.completion.crossfit import crossfit_block, founder_profiles
from haplotype_reconstruction.science.assembly.completion.observation import unordered_pairs
from haplotype_reconstruction.science.assembly.completion.parameters import CrossFitParameters
from tests.methods.assembly_u._builders import genotype_scoring

pytestmark = pytest.mark.method_unit("u04")

K, L, N = 3, 24, 24
UNKNOWN_SITE = 7


def block(rng, *, duplicate=False):
    """Three distinct founders (or rows 1 and 2 identical), founder 2 unresolved at UNKNOWN_SITE (truth ALT), samples
    copying known pairs, centred evidence strongly supporting the true dosage at every site."""
    truth = rng.integers(0, 2, size=(K, L)).astype(np.int8)
    truth[:, :3] = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]  # rows differ at three anchor sites
    if duplicate:
        truth[2] = truth[1]
    truth[2, UNKNOWN_SITE] = 1
    truth[0, UNKNOWN_SITE] = truth[1, UNKNOWN_SITE] = 0
    alleles = truth.copy()
    alleles[2, UNKNOWN_SITE] = -1
    if duplicate:
        alleles[1, UNKNOWN_SITE] = -1
    pairs = unordered_pairs(K)
    states = np.arange(N) % len(pairs)
    dosage = truth[pairs[states, 0]] + truth[pairs[states, 1]]
    evidence = genotype_scoring(dosage).astype(np.float64)
    observed = np.ones((N, L), bool)
    folds = (np.arange(N) // 2 % 2).astype(np.int8)  # two samples of every pair state in each fold
    return alleles, evidence, observed, folds, pairs[states]


def test_founder_profiles_closed_form():
    pairs = unordered_pairs(3)  # (0,0) (0,1) (0,2) (1,1) (1,2) (2,2)
    probabilities = np.array([[0.5, 0.25, 0.0, 0.0, 0.25, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    profiles = founder_profiles(pairs, probabilities, np.array([3, 0]), 3)
    # sample 0: copies f0 = 2(0.5) + 0.25, f1 = 0.25 + 0.25, f2 = 0.25; carriers count a homozygote once
    np.testing.assert_allclose(profiles.expected_copies, [[1.25, 0.5, 0.25], [0.0, 2.0, 0.0]], rtol=0, atol=1e-10)
    np.testing.assert_allclose(profiles.carrier_probability, [[0.75, 0.5, 0.25], [0.0, 1.0, 0.0]], rtol=0, atol=1e-10)
    assert profiles.informative_samples.tolist() == [True, False]
    assert profiles.informative_site_count.tolist() == [3, 0]


def test_profiles_are_normalised_expectations(rng):
    alleles, evidence, observed, folds, _ = block(rng)
    noisy = evidence * rng.uniform(0.6, 1.4, size=evidence.shape)  # weaker, uneven evidence
    fit = crossfit_block(alleles, noisy, observed, folds, CrossFitParameters(), site_posterior.settings())
    copies, carriers = fit.profiles.expected_copies, fit.profiles.carrier_probability
    # two homologues per sample (tolerance 1e-9: sums of K(K+1)/2 normalised masses)
    np.testing.assert_allclose(copies.sum(axis=1), 2.0, rtol=0, atol=1e-9)
    assert np.all((copies >= 0) & (copies <= 2)) and np.all((carriers >= 0) & (carriers <= 1))
    # P(carry) >= E[copies] / 2 and P(carry) <= E[copies] (at most two copies, at least one when carried)
    assert np.all(carriers >= copies / 2 - 1e-10) and np.all(carriers <= copies + 1e-10)


def test_heldout_profiles_recover_the_true_pairs(rng):
    alleles, evidence, observed, folds, pairs = block(rng)
    fit = crossfit_block(alleles, evidence, observed, folds, CrossFitParameters(), site_posterior.settings())
    expected = np.zeros((N, K))
    for sample, (a, b) in enumerate(pairs):
        expected[sample, a] += 1
        expected[sample, b] += 1
    # strong evidence at 20+ sites: copies within 0.01 of the truth
    np.testing.assert_allclose(fit.profiles.expected_copies, expected, rtol=0, atol=0.01)


def test_a_sample_never_informs_its_own_fold(rng):
    alleles, evidence, observed, folds, _ = block(rng)
    config, settings = CrossFitParameters(), site_posterior.settings()
    base = crossfit_block(alleles, evidence, observed, folds, config, settings)
    changed = evidence.copy()
    target = 0
    changed[target] = changed[target][:, ::-1]  # contradict the sample's genotypes everywhere
    other = crossfit_block(alleles, changed, observed, folds, config, settings)
    mates = (folds == folds[target]) & (np.arange(N) != target)
    # fold-mates are painted with calls learnt on the other fold and their own evidence only: identical by
    # construction (the same arithmetic on the same inputs)
    assert np.array_equal(other.profiles.expected_copies[mates], base.profiles.expected_copies[mates])
    assert not np.allclose(other.profiles.expected_copies[target], base.profiles.expected_copies[target])


def test_released_unknown_allele_completes_the_site_for_heldout_samples(rng):
    alleles, evidence, observed, folds, _ = block(rng)
    settings = site_posterior.settings()
    fit = crossfit_block(alleles, evidence, observed, folds, CrossFitParameters(), settings)
    # the training fold calls founder 2 ALT confidently: every held-out sample sees all L sites complete
    assert fit.profiles.informative_site_count.tolist() == [L] * N
    assert fit.absent_informative_training == ()


def test_carrier_support_gates_the_release(rng):
    alleles, evidence, observed, folds, _ = block(rng)
    strict = replace(CrossFitParameters(), minimum_carriers=N + 1)  # no founder can reach this support
    fit = crossfit_block(alleles, evidence, observed, folds, strict, site_posterior.settings())
    assert fit.profiles.informative_site_count.tolist() == [L - 1] * N


def test_exchangeable_founders_are_never_filled(rng):
    alleles, evidence, observed, folds, _ = block(rng, duplicate=True)
    fit = crossfit_block(alleles, evidence, observed, folds, CrossFitParameters(), site_posterior.settings())
    # rows 1 and 2 have identical pre-fill vectors: neither unknown allele is released, the site stays incomplete
    assert fit.profiles.informative_site_count.tolist() == [L - 1] * N


def test_absent_training_keeps_the_prefill_panel_and_is_recorded(rng):
    alleles, evidence, observed, folds, _ = block(rng)
    observed = observed.copy()
    observed[folds == 1] = False  # fold 1 has no observation at all
    fit = crossfit_block(alleles, evidence, observed, folds, CrossFitParameters(), site_posterior.settings())
    heldout0 = int(np.count_nonzero(folds == 0))
    assert fit.absent_informative_training == ((0, heldout0),)
    # fold 0 is painted on the unmodified pre-fill panel: the unresolved site never counts
    assert np.all(fit.profiles.informative_site_count[folds == 0] == L - 1)
    # fold 1 samples have no usable site at all
    assert np.all(fit.profiles.informative_site_count[folds == 1] == 0)
    assert not np.any(fit.profiles.informative_samples[folds == 1])


def test_complete_panel_is_painted_unchanged(rng):
    alleles, evidence, observed, folds, _ = block(rng)
    complete = alleles.copy()
    complete[2, UNKNOWN_SITE] = 1
    fit = crossfit_block(complete, evidence, observed, folds, CrossFitParameters(), site_posterior.settings())
    assert fit.profiles.informative_site_count.tolist() == [L] * N
    assert fit.guard_skipped == 0
