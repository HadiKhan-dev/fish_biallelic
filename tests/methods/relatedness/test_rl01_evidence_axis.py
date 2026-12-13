"""rl01: the genome-wide evidence pass and the concatenated family-site axis.

Family transmission terms use the shared observation model (mixed likelihoods at the pilot outlier rate); the
family-site axis is the contigs' sites concatenated in configuration order, so that order fixes the axis.
"""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.run import ContigTerms, concatenate_terms, contig_terms
from haplotype_reconstruction.stages.relatedness.evidence_pass import EvidenceInput, evidence_pass
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl01")

# Keep every site: these tests are about the terms, not the site gates or map budget (rl03).
EVERY_SITE = FamilyParameters(minor_allele_frequency=0.0, minimum_observed=0.0, coldspot_plateau_cap=10_000)


def _random_evidence(rng, n=6, sites=40):
    gl = np.exp(rng.normal(0.0, 2.0, size=(n, sites, 3)))
    observed = rng.random((n, sites)) > 0.2
    p = rng.uniform(0.1, 0.9, sites)
    loo = np.stack([(1 - p) ** 2, p**2], axis=-1)[None] * rng.uniform(0.8, 1.0, size=(n, sites, 1))
    positions = np.cumsum(rng.integers(100, 1000, sites))
    return gl, observed, p, loo, positions


@pytest.mark.parametrize("outlier_rate", [0.0, 0.01, 0.2])
def test_terms_use_the_mixed_likelihoods_of_the_observation_model(rng, outlier_rate):
    gl, observed, p, loo, positions = _random_evidence(rng)
    evidence = B.evidence(gl, observed, B.hw_law(p), positions, loo=loo)
    got = contig_terms(evidence, ChromosomeGeneticMap("c"), EVERY_SITE, outlier_rate=outlier_rate)
    # Reference: (1 - eps) L(g) + eps B with B = sum_g q_loo(g) L(g), the sample's leave-one-out cohort law.
    q0, q2 = loo[..., 0], loo[..., 1]
    background = q0 * gl[..., 0] + (1 - q0 - q2) * gl[..., 1] + q2 * gl[..., 2]
    mixed = (1 - outlier_rate) * gl + outlier_rate * background[..., None]
    want = B.reference_terms(mixed, observed, p)
    for name, a, b in zip(("child", "log_prior", "log_posterior"), (got.child, got.log_prior, got.log_posterior), want):
        # log-domain terms of O(1-10) nats from the same products in another order: rtol=1e-9 / atol=1e-10 above float ULP/FMA/SIMD drift
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10, err_msg=name)


def test_family_site_coordinates_are_working_map_morgans(rng):
    gl, observed, p, loo, positions = _random_evidence(rng)
    evidence = B.evidence(gl, observed, B.hw_law(p), positions, loo=loo)
    fallback = contig_terms(evidence, ChromosomeGeneticMap("c", default_rate_cm_per_mb=5.0), EVERY_SITE,
                            outlier_rate=0.0)
    # 5 cM/Mb = 5e-8 Morgans per bp; relative 1e-12 covers the float product
    np.testing.assert_allclose(fallback.coordinates, positions * 5e-8, rtol=1e-9)
    knots = ChromosomeGeneticMap("c", np.array([0.0, 1e6]), np.array([0.0, 30.0]))
    mapped = contig_terms(evidence, knots, EVERY_SITE, outlier_rate=0.0)
    inside = positions <= 1e6
    np.testing.assert_allclose(mapped.coordinates[inside], positions[inside] * 30.0 / 1e6 / 100, rtol=1e-9)
    assert np.all(np.diff(mapped.coordinates) >= 0)
    np.testing.assert_array_equal(fallback.positions, positions)  # stored copies of the integer positions


def _contig(rng, n, m, offset):
    child = rng.normal(size=(n, m, 9))
    return ContigTerms(child, rng.normal(size=(m, 3)), rng.normal(size=(n, m, 3)), offset + np.arange(m) * 0.01)


def test_concatenation_follows_the_supplied_contig_order(rng):
    n = 4
    parts = {"z": _contig(rng, n, 7, 0.0), "a": _contig(rng, n, 0, 0.0), "b": _contig(rng, n, 5, 0.0)}
    samples = tuple(f"s{i}" for i in range(n))
    for order in (("z", "a", "b"), ("b", "z", "a")):
        terms = concatenate_terms(samples, order, tuple(parts[c] for c in order))
        assert terms.contigs == order
        assert terms.chromosome_sites == tuple(parts[c].child.shape[1] for c in order)
        # concatenated copies of the inputs: exact by construction
        np.testing.assert_array_equal(terms.child, np.concatenate([parts[c].child for c in order], axis=1))
        np.testing.assert_array_equal(terms.log_prior, np.concatenate([parts[c].log_prior for c in order], axis=0))
        np.testing.assert_array_equal(
            terms.log_posterior, np.concatenate([parts[c].log_posterior for c in order], axis=1)
        )


def test_concatenation_refuses_unbound_axes(rng):
    part = _contig(rng, 3, 4, 0.0)
    with pytest.raises(InputError):
        concatenate_terms(("a", "b", "c"), ("x", "y"), (part,))
    with pytest.raises(InputError):
        concatenate_terms(("a", "b", "c"), (), ())


def test_evidence_pass_refuses_an_empty_or_repeated_contig_axis(tmp_path):
    item = EvidenceInput("c1", "identity", ChromosomeGeneticMap("c1"))
    with pytest.raises(InputError):
        evidence_pass(tmp_path, (), ("a",), lambda *_: None)
    with pytest.raises(InputError):
        evidence_pass(tmp_path, (item, item), ("a",), lambda *_: None)


def test_a_contig_without_sites_contributes_an_empty_block(rng):
    n = 3
    evidence = B.evidence(np.ones((n, 0, 3)), np.ones((n, 0), bool), np.ones((0, 3)) / 3, np.empty(0))
    empty = contig_terms(evidence, ChromosomeGeneticMap("c"), FamilyParameters(), outlier_rate=0.0)
    assert empty.child.shape == (n, 0, 9) and empty.log_prior.shape == (0, 3) and empty.log_posterior.shape == (n, 0, 3)
    full = _contig(rng, n, 6, 0.0)
    terms = concatenate_terms(tuple("abc"), ("e", "f"), (empty, full))
    assert terms.chromosome_sites == (0, 6) and terms.child.shape == (n, 6, 9)
