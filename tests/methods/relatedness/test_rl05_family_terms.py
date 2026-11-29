"""rl05: family-model site terms: child-genotype terms over the nine parent genotype pairs, the latent
Hardy-Weinberg parent prior and the sequenced-parent genotype posterior (floored logs, posterior normalised in the
declared genotype order 0, 1, 2)."""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.terms import family_terms, scaled_likelihoods
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl05")


def _random(rng, n=5, m=60):
    gl = np.exp(rng.normal(0.0, 3.0, size=(n, m, 3)))
    observed = rng.random((n, m)) > 0.25
    p = rng.uniform(0.05, 0.95, m)
    return gl, observed, p


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_terms_agree_with_the_mendelian_reference(seed):
    gl, observed, p = _random(np.random.default_rng(seed))
    got = family_terms(gl, observed, p)
    want = B.reference_terms(gl, observed, p)
    for name, a, b in zip(("child", "log_prior", "log_posterior"), got, want):
        # same products and sums in another order; 1e-12 nats is far above rounding of O(1-10) nat terms
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10, err_msg=name)
        assert a.dtype == np.float64


def test_unobserved_cells_are_neutral(rng):
    gl, observed, p = _random(rng)
    observed[:, :10] = False
    child, _, post = family_terms(gl, observed, p)
    # a Mendelian row sums to exactly 1 in binary (quarters and halves), so log(1) = 0 holds by construction
    assert np.all(child[:, :10] == 0.0)
    # an unobserved sample's posterior is its prior
    np.testing.assert_allclose(np.exp(post[:, :10]), np.broadcast_to(B.hardy_weinberg(p[:10]), (len(gl), 10, 3)),
                               rtol=1e-9)


def test_posterior_is_normalised_and_prior_is_hardy_weinberg(rng):
    gl, observed, p = _random(rng)
    _, prior, post = family_terms(gl, observed, p)
    # probabilities summing to 1 up to rounding of three terms
    np.testing.assert_allclose(np.exp(post).sum(axis=2), 1.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.exp(prior), B.hardy_weinberg(p), rtol=1e-9)
    # the declared order: a sample called homozygous for allele 1 has its mass on genotype index 2
    called = np.full((1, 1, 3), 1e-6)
    called[0, 0, 2] = 1.0
    _, _, one = family_terms(called, np.ones((1, 1), bool), np.array([0.5]))
    assert int(np.argmax(one[0, 0])) == 2


def test_terms_depend_on_likelihoods_only_through_their_per_cell_scale(rng):
    gl, observed, p = _random(rng)
    factor = np.exp(rng.normal(0.0, 5.0, size=gl.shape[:2]))[..., None]
    for a, b in zip(family_terms(gl, observed, p), family_terms(gl * factor, observed, p)):
        # per-cell rescaling divides out up to rounding
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(scaled_likelihoods(gl, observed).max(axis=2), 1.0, rtol=0, atol=1e-10)


def test_impossible_cells_are_floored_not_infinite():
    # A child called homozygous 2 with exactly zero likelihood at genotypes 0 and 1 cannot descend from two
    # homozygous-0 parents: the term is floored at log(term_floor), finite.
    gl = np.array([[[0.0, 0.0, 1.0]]])
    child, _, post = family_terms(gl, np.ones((1, 1), bool), np.array([0.5]))
    floor = np.log(FamilyParameters().term_floor)
    assert np.all(np.isfinite(child)) and np.all(np.isfinite(post))
    assert child[0, 0, 0] == pytest.approx(floor)  # parents (0, 0)
    np.testing.assert_allclose(child[0, 0, 8], 0.0, atol=1e-10)  # parents (2, 2): certain
    assert post[0, 0, 0] == pytest.approx(floor)
