"""rl02: each family site's allele frequency is read from the cohort genotype law stored with the evidence,
p = q1 / 2 + q2, without a clip; a latent parent's prior is Hardy-Weinberg at p (not the outlier law q itself)."""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.run import contig_terms
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl02")

EVERY_SITE = FamilyParameters(minor_allele_frequency=0.0, minimum_observed=0.0, coldspot_plateau_cap=10_000)


def _terms(evidence, outlier_rate=0.0):
    return contig_terms(evidence, ChromosomeGeneticMap("c"), EVERY_SITE, outlier_rate=outlier_rate)


def test_prior_is_hardy_weinberg_at_the_stored_law_frequency():
    # Laws far from Hardy-Weinberg, and genotype likelihoods that all call genotype 0: the prior must follow the
    # stored law's p (read, not refitted from the likelihoods) in Hardy-Weinberg proportions (not q itself).
    cohort = np.array([[0.5, 0.0, 0.5], [0.1, 0.2, 0.7], [0.3, 0.6, 0.1], [0.0005, 0.001, 0.9985]])
    n, sites = 5, len(cohort)
    gl = np.full((n, sites, 3), 0.01)
    gl[..., 0] = 1.0
    terms = _terms(B.evidence(gl, np.ones((n, sites), bool), cohort, np.arange(sites) * 1000))
    p = 0.5 * cohort[:, 1] + cohort[:, 2]
    np.testing.assert_allclose(p, [0.5, 0.8, 0.4, 0.999], rtol=1e-9)  # the hand values of the law
    # logs of products of O(1) numbers; the smallest prior (1e-6) has rtol 1e-12 headroom
    np.testing.assert_allclose(np.exp(terms.log_prior), B.hardy_weinberg(p), rtol=1e-9, atol=0)


def test_no_clip_near_fixation():
    # p = 1 - 1e-4: the prior keeps (1 - p)^2 = 1e-8 rather than a clipped frequency
    cohort = np.array([[1e-8 / 2, 2e-4 - 1e-8, 1 - 2e-4 + 1e-8 / 2]])
    p = 0.5 * cohort[0, 1] + cohort[0, 2]
    terms = _terms(B.evidence(np.ones((2, 1, 3)), np.ones((2, 1), bool), cohort, [10]))
    np.testing.assert_allclose(np.exp(terms.log_prior[0]), B.hardy_weinberg(np.array([p]))[0], rtol=1e-9)
    assert np.exp(terms.log_prior[0, 0]) < 1e-7


@pytest.mark.parametrize("outlier_rate", [0.0, 0.05])
def test_terms_are_built_in_the_contig_search_coding(rng, outlier_rate):
    # A contig whose search coding swaps REF and ALT reflects the law and the likelihoods together: its terms equal
    # those of the same evidence written in the swapped coding.
    n, sites = 6, 30
    gl = np.exp(rng.normal(0.0, 2.0, size=(n, sites, 3)))
    observed = rng.random((n, sites)) > 0.1
    cohort = rng.dirichlet(np.ones(3), size=sites)
    loo = cohort[None, :, ::2] * rng.uniform(0.9, 1.0, size=(n, sites, 1))
    positions = np.arange(sites) * 500
    reflected = _terms(B.evidence(gl, observed, cohort, positions, loo=loo, reversed_alleles=True), outlier_rate)
    swapped = _terms(
        B.evidence(gl[..., ::-1], observed, cohort[:, ::-1], positions, loo=loo[..., ::-1]), outlier_rate
    )
    for a, b in zip((reflected.child, reflected.log_prior, reflected.log_posterior),
                    (swapped.child, swapped.log_prior, swapped.log_posterior)):
        # the same arithmetic on reflected inputs; 1e-12 nats covers an operand-order difference
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)


def test_evidence_without_the_cohort_law_is_refused():
    evidence = B.evidence(np.ones((2, 3, 3)), np.ones((2, 3), bool), np.ones((3, 3)) / 3, [1, 2, 3])
    evidence.cohort_frequencies = None
    with pytest.raises(InputError):
        _terms(evidence)
