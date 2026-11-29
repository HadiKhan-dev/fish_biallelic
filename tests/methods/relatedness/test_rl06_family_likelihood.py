"""rl06: the composite full-sib family likelihood (member sum plus parent laws, log-sum over the nine parent
genotype pairs, sites summed in order), one family function for predicted and realised member updates, the
half-sib link likelihood with one shared latent parent, and the objective as a sum of family terms."""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness.family_kernels import (
    alone_logliks,
    family_loglik,
    family_loglik_parallel,
    half_sib_loglik,
)
from haplotype_reconstruction.science.relatedness.search import fit
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl06")


@pytest.mark.parametrize("m", [1, 17, 300])
def test_family_loglik_agrees_with_the_reference(rng, m):
    S = rng.normal(-15.0, 8.0, size=(m, 9))
    Au, Av = (np.log(rng.dirichlet(np.ones(3), size=m)) for _ in range(2))
    want = B.family_loglik(S, Au, Av)
    # O(m) site terms of O(10) nats; 1e-12 relative is far above reassociation drift
    np.testing.assert_allclose(family_loglik(S, S, 0.0, Au, Av, 0, m), want, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(family_loglik_parallel(S, S, 0.0, Au, Av, 0, m), want, rtol=1e-9, atol=1e-10)
    lo, hi = m // 3, m
    np.testing.assert_allclose(family_loglik(S, S, 0.0, Au, Av, lo, hi), B.family_loglik(S[lo:hi], Au[lo:hi], Av[lo:hi]),
                               rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_predicted_member_update_equals_the_realised_family(rng, sign):
    m = 120
    S = rng.normal(-20.0, 10.0, size=(m, 9))
    D = rng.normal(-2.0, 1.0, size=(m, 9))
    Au, Av = (np.log(rng.dirichlet(np.ones(3), size=m)) for _ in range(2))
    predicted = family_loglik(S, D, sign, Au, Av, 0, m)
    changed = S + sign * D
    realised = family_loglik_parallel(changed, changed, 0.0, Au, Av, 0, m)
    # the documented single expression evaluated two ways; 1e-10 nats is below any decision tolerance (1e-6)
    np.testing.assert_allclose(predicted, realised, rtol=0, atol=1e-10)


def test_half_sib_loglik_agrees_with_the_reference(rng):
    m = 200
    SF, SG = rng.normal(-6.0, 3.0, size=(2, m, 9))
    logpi = np.log(rng.dirichlet(np.ones(3), size=m))
    np.testing.assert_allclose(half_sib_loglik(SF, SG, logpi, 0, m), B.half_sib_loglik(SF, SG, logpi),
                               rtol=1e-9, atol=1e-10)


def test_one_member_latent_family_is_the_sample_under_hardy_weinberg(rng):
    # Closed form: with both parents Hardy-Weinberg at p the child genotype is Hardy-Weinberg at p, so a latent
    # one-member family scores sum_sites log sum_g HW_p(g) Lt(g).
    n, m = 4, 80
    gl = np.exp(rng.normal(0.0, 2.0, size=(n, m, 3)))
    observed = rng.random((n, m)) > 0.2
    p = rng.uniform(0.05, 0.95, m)
    C, logpi, _ = B.terms(gl, observed, p)
    out = np.empty(n)
    alone_logliks(C, logpi, out)
    want = np.log((B.scaled(gl, observed) * B.hardy_weinberg(p)[None]).sum(axis=2)).sum(axis=1)
    np.testing.assert_allclose(out, want, rtol=1e-9, atol=1e-10)


def test_half_sib_link_of_unrelated_uninformative_families_is_neutral():
    # With all-neutral child terms every family term is exactly 0 (each is log of a probability sum of 1): the
    # full-sib and half-sib alternatives tie at 0 (exact by construction: products of exact binary fractions).
    m = 5
    logpi = np.log(B.hardy_weinberg(np.full(m, 0.5)))
    zero = np.zeros((m, 9))
    np.testing.assert_allclose(half_sib_loglik(zero, zero, logpi, 0, m), 0.0, atol=1e-10)
    np.testing.assert_allclose(family_loglik(zero, zero, 0.0, logpi, logpi, 0, m), 0.0, atol=1e-10)


def test_fitted_objective_is_the_sum_of_its_family_terms(rng):
    _, gl, observed, p = B.sibships(B.TWO_SIBSHIPS, 150, rng, missing=0.1)
    C, logpi, logpost = B.terms(gl, observed, p)
    fitted = fit(C, logpi, logpost, ((0, 150),), max_sweeps=30)
    # a sum of ~10 family terms of O(100-1000) nats: 1e-9 relative is above any summation-order drift
    np.testing.assert_allclose(fitted.loglik, B.objective(C, logpi, logpost, fitted), rtol=1e-9)
