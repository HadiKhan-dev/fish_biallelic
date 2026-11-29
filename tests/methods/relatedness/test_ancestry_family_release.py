"""Differentiated parental ancestries remain aligned with the released family axes."""

import numpy as np

from haplotype_reconstruction.science.relatedness import ancestry
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.run import ContigTerms, concatenate_terms, fit_families
from tests.methods.relatedness import _builders as builders


def test_two_source_family_publication_binds_latent_classes_and_sample_order():
    rng = np.random.default_rng(422)
    sites = 230
    source_a = rng.uniform(0.08, 0.38, sites)
    source_b = 1.0 - source_a
    siblings = [(8, 9)] * 4 + [(10, 11)] * 4
    parents = (rng.random((4, 2, sites)) < np.array([source_a, source_a, source_b, source_b])[:, None, :])
    rows = np.asarray(siblings) - 8
    haplotypes = parents[rows[:, :, None], rng.integers(0, 2, size=(8, 2, sites)), np.arange(sites)[None, None, :]]
    genotype = haplotypes.sum(axis=1)
    gl = np.full((8, sites, 3), 0.003)
    np.put_along_axis(gl, genotype[..., None], 1.0, axis=2)
    seen = np.ones((8, sites), dtype=bool)
    child, log_prior, log_posterior = builders.terms(gl, seen, (source_a + source_b) / 2)
    terms = ContigTerms(child, log_prior, log_posterior, np.arange(sites) * 0.017, scaled=gl, observed=seen)
    # This test supplies a known ancestry model, then checks its use by the fit and its publication on the sample axis.
    shares = np.array([0.0, 0.5, 1.0])
    sample_shares = np.array([[0.99, 0.009, 0.001]] * 4 + [[0.001, 0.009, 0.99]] * 4)
    source_model = ancestry.SourceModel(
        shares, ancestry.class_types(shares), (np.stack((source_a, source_b)),), sample_shares,
        -120.0, (-120.0, -142.0), 7, sites, 6.0,
    )
    parameters = FamilyParameters(source_populations=2, max_sweeps=12)
    names = tuple(f"s{i}" for i in range(len(genotype)))
    source_terms = ancestry.apply_sources((terms,), source_model, parameters)
    combined = concatenate_terms(names, ("chr1",), source_terms, parameters, source_model)
    released = fit_families(combined, parameters, sources=source_model)
    assert released.sample_ids == names and released.contigs == ("chr1",)
    assert set(released.family[:4]).isdisjoint(released.family[4:])
    assert released.sources.populations == 2
    np.testing.assert_array_equal(released.sources.sample_shares, sample_shares)
    assert released.sources.slot_class.shape == released.parents.shape
    latent = released.parents < 0
    np.testing.assert_array_equal(released.sources.slot_class >= 0, latent)
    assert np.all(released.sources.slot_class[latent] < len(released.sources.classes))
    assert np.all((released.sources.slot_class_probability >= 0.0) &
                  (released.sources.slot_class_probability <= 1.0 + 1e-10))
