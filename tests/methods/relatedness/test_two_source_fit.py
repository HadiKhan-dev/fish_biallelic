"""A differentiated synthetic cohort exercises the complete two-source fit."""

import numpy as np

from haplotype_reconstruction.science.relatedness import ancestry
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.run import ContigTerms, with_sources
from tests.methods.relatedness import _builders as builders


def test_source_fit_recovers_differentiation_and_emits_normalized_family_inputs():
    rng = np.random.default_rng(937)
    group = np.repeat(np.arange(3), 10)
    # Different source frequencies on alternating sites avoid confounding ancestry with
    # an overall allele dosage shift. The middle group has one allele from each source.
    low = np.tile([0.05, 0.90], 48)
    high = 1.0 - low
    left = np.where(group[:, None] == 2, high, low)
    right = np.where(group[:, None] == 0, low, high)
    genotype = (rng.random(left.shape) < left).astype(int) + (rng.random(right.shape) < right)
    gl = np.full((*genotype.shape, 3), 0.005, dtype=np.float32)
    np.put_along_axis(gl, genotype[..., None], 1.0, axis=2)
    observed = rng.random(genotype.shape) > 0.1
    gl[~observed] = 1.0
    parameters = FamilyParameters(
        source_populations=2, source_fit_sites=72, source_starts=4,
        source_iterations=25, source_site_iterations=4, source_chunk=20,
    )
    inputs = []
    for sites in (slice(0, 50), slice(50, 96)):
        sub_gl = np.ascontiguousarray(gl[:, sites])
        mask = np.ascontiguousarray(observed[:, sites])
        m = sub_gl.shape[1]
        child, log_prior, log_posterior = builders.terms(sub_gl, mask, np.full(m, 0.5))
        inputs.append(ContigTerms(child, log_prior, log_posterior, np.arange(m) * 0.02,
                                  scaled=sub_gl, observed=mask))

    updated, model = with_sources(tuple(inputs), parameters)
    assert 0 < model.fit_sites <= parameters.source_fit_sites
    assert model.iterations <= parameters.source_iterations
    np.testing.assert_allclose(model.loglik, max(model.start_logliks), atol=1e-10)
    # Source labels are exchangeable. Compare the inferred separation and hybrid share.
    assert min(np.mean(np.abs(f[0] - f[1])) for f in model.frequencies) > 0.65
    assert model.sample_shares[group == 1, 1].mean() > 0.75
    pure = model.sample_shares[group != 1].reshape(2, 10, 3).mean(axis=1)
    assert {int(np.argmax(row)) for row in pure} == {0, 2}
    assert np.all(pure.max(axis=1) > 0.80)

    for original, record in zip(inputs, updated, strict=True):
        assert record.child is original.child
        assert record.ancestry_child.shape[:2] == original.scaled.shape[:2]
        np.testing.assert_allclose(np.exp(record.ancestry_prior).sum(axis=-1), 1.0, atol=1e-10)
        np.testing.assert_allclose(np.exp(record.ancestry_posterior).sum(axis=-1), 1.0, atol=1e-10)
        np.testing.assert_allclose(np.exp(record.log_posterior).sum(axis=-1), 1.0, atol=1e-10)
        assert record.ancestry_emission.shape == original.scaled.shape
    assert np.isfinite(ancestry.read_depth(updated))
