"""Frozen cavity messages and complement support in the large-founder site posterior."""

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.alleles import site_posterior as sp

pytestmark = pytest.mark.method_unit("u09", "u10")


@pytest.mark.parametrize("delta", [2e-11, 1e-70])
def test_cancellation_uses_same_iteration_incoming_odds(delta):
    """The first bit updates normally. The second needs a positive sum, linear or log."""
    k = 12
    weights = np.zeros((1, k + 1, k + 1))
    weights[0, 0, 1] = weights[0, 1, 0] = .25
    weights[0, 1, 1] = .5
    gl = np.array([[delta, delta, 1.]])
    observed, cohort = np.ones(1, bool), np.full((1, 2), .25)
    settings = sp.settings()
    settings[sp.SETTING_BP_ITERATIONS] = 1
    const, unary, coupling, use, guarded, _, *_ = sp._feedback_quadratics_and_guard(
        gl, observed, weights, cohort, 0.
    )
    c0, u, e, scales = sp._feedback_positive_terms_factorized(gl, observed, weights, cohort, guarded)
    odds, _, _ = sp._loopy_bp_impl(
        const, unary, coupling, c0, u, np.empty((0, 0, 0, 0)), scales, use, guarded, True,
        np.zeros(k), settings, weights, e,
    )
    # Direct conditional expectations under the old uniform independent incoming beliefs.
    wanted = .5 * np.log([(.5 + .5 * delta) / (.25 + .75 * delta), (.75 + .25 * delta) / delta])
    np.testing.assert_allclose(odds[:2], wanted, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("k", [12, 30])
def test_complementary_core_marginals_in_weakly_informed_panel(k):
    n = k // 2
    gl = np.tile(np.array([5461., 5462., 5461.]) / 16384., (n, 1))
    observed = np.ones(n, bool)
    cohort = np.full((n, 2), .25)
    weights = np.zeros((n, k + 1, k + 1))
    a = np.arange(n)
    weights[a, 2 * a, 2 * a + 1] = weights[a, 2 * a + 1, 2 * a] = .5
    # Pairwise evidence is unchanged under complementation. Every exact marginal
    # is one half. Also independently enumerate the 4096 states of the small case.
    expected = np.full(k, .5)
    if k == 12:
        bits = (np.arange(4096)[:, None] >> np.arange(k)) & 1
        probabilities = gl[a, bits[:, ::2] + bits[:, 1::2]].prod(axis=1)
        expected = np.average(bits, axis=0, weights=probabilities)
    for reverse in (False, True):
        q, _, _, _, info, *_ = sp.site_release_marginals(gl, observed, weights, cohort, sp.settings(reverse=reverse))
        assert info[sp.INFO_METHOD] == sp.METHOD_CORE_BALL
        np.testing.assert_allclose(q, expected, atol=1e-8, rtol=1e-8)

    # One background copy carrying an asymmetric cohort law breaks the symmetry
    # even with identical homozygote likelihoods. A forced half would be wrong.
    weights[0] = 0
    weights[0, k, 0] = 1
    gl[0] = [.1, .8, .1]
    cohort[0] = [.9, .05]
    q, *_ = sp.site_release_marginals(gl, observed, weights, cohort, sp.settings())
    assert q[0] > .75
