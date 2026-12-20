"""u10: the context-refit site posterior with a background state.

Spec (docs/methods/assembly.md#u10 and site_release_marginals): ordered-pair weights over K founders plus a background
state, a copy no founder explains, under the unexplained copy's law (docs/methods/observation.md#ux01): one
background copy is ALT with the sample's cohort ALT frequency f = q2 + q1 / 2, two background copies draw the cohort
genotype (q0, q1, q2); exact enumeration up to MAX_EXACT_BITS founders, the
uncertain-core route above; the carrier support count (more likely than not by more than the half band) and the
carrier mass are returned separately, so a mass exactly at a threshold is not rounded into a supporter.
"""

import itertools

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.alleles import site_posterior as sp

pytestmark = pytest.mark.method_unit("u10")


def copy_terms(e, x, shares, i, j, k):
    """P(e | ordered copies i, j) with founder alleles x and background copies (index k) under the cohort law
    ``shares`` = (q0, q2) of the sample: one background copy ALT with f = q2 + q1 / 2, two the cohort genotype."""
    q0, q2 = shares
    q1 = 1.0 - q0 - q2
    f = q2 + 0.5 * q1

    def law(c):
        return np.array([1.0, 0.0]) if c < k and x[c] == 0 else np.array([0.0, 1.0]) if c < k else np.array([1 - f, f])

    if i == j and i < k:  # one founder on both homologues: one shared allele
        return e[2 * x[i]]
    if i == k and j == k:  # two unexplained copies: a random member of the cohort
        return q0 * e[0] + q1 * e[1] + q2 * e[2]
    a, b = law(i), law(j)
    return a[0] * b[0] * e[0] + (a[0] * b[1] + a[1] * b[0]) * e[1] + a[1] * b[1] * e[2]


def cohort_shares(rng, n):
    """float64[n, 2]: cohort homozygote shares (q0, q2) with every genotype share away from zero."""
    return np.ascontiguousarray(rng.dirichlet([2.0, 2.0, 2.0], size=n)[:, [0, 2]])


def reference(gl, observed, weights, cohort, half_band=2.0 ** -20):
    n, s, _ = weights.shape
    k = s - 1
    used = []
    for sample in range(n):
        total = gl[sample].sum()
        if not observed[sample] or total <= 0:
            continue
        e = gl[sample] / total
        if e.max() - e.min() < 1e-12:
            continue
        used.append((sample, e))
    log_joint = np.zeros(1 << k)
    for code, x in enumerate(itertools.product((0, 1), repeat=k)):
        x = x[::-1]  # little-endian: bit i of the code is founder i
        for sample, e in used:
            value = sum(weights[sample, i, j] * copy_terms(e, x, cohort[sample], i, j, k)
                        for i in range(s) for j in range(s))
            log_joint[code] += np.log(max(value, 1e-300))
    p = np.exp(log_joint - log_joint.max())
    p /= p.sum()
    codes = (np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1
    q = p @ codes
    count, mass, inside = np.zeros(k), np.zeros(k), 0
    for sample, _ in used:
        w = weights[sample]
        for i in range(k):
            carried = w[i].sum() + w[:, i].sum() - w[i, i]
            mass[i] += carried
            if carried > 0.5 + half_band:
                u = min(1.0, (carried - 0.5 - half_band) / 0.05)
                count[i] += u**2 * (3 - 2 * u)
            elif carried >= 0.5 - half_band:
                inside += 1
    return q, count, mass, inside


@pytest.mark.parametrize("founders", [1, 3, 5])
def test_exact_route_matches_direct_enumeration(rng, founders):
    n = 8
    gl = rng.dirichlet([0.6, 0.6, 0.6], size=n)
    observed = rng.random(n) < 0.8
    gl[0] = 1.0 / 3.0  # a flat sample carries no evidence
    weights = rng.dirichlet(np.ones((founders + 1) ** 2), size=n).reshape(n, founders + 1, founders + 1)
    cohort = cohort_shares(rng, n)
    q, count, mass, shell, info, boundary, inside = sp.site_release_marginals(
        gl, observed, np.ascontiguousarray(weights), cohort, sp.settings())
    ref_q, ref_count, ref_mass, ref_inside = reference(gl, observed, weights, cohort)
    # 1e-10: products of n sample likelihoods normalised once; far below any release threshold
    np.testing.assert_allclose(q, ref_q, rtol=0, atol=1e-10)
    np.testing.assert_allclose(mass, ref_mass, rtol=1e-9, atol=0)
    np.testing.assert_allclose(count, ref_count, rtol=1e-9, atol=1e-10)
    assert inside == ref_inside
    assert info[sp.INFO_METHOD] == sp.METHOD_CUBE and info[sp.INFO_CORE] == -1
    assert np.all(shell == 0.0) and boundary == 0.0


def test_count_and_mass_are_separate_at_one_half():
    # two samples each carrying founder 0 with probability exactly 1/2 (exact binary fractions)
    k = 2
    weights = np.zeros((2, k + 1, k + 1))
    weights[:, 0, 2] = 0.5  # founder 0 with the background state
    weights[:, 1, 2] = 0.5  # founder 1 with the background state
    gl = np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]])
    q, count, mass, *_, inside = sp.site_release_marginals(gl, np.ones(2, bool), weights, np.full((2, 2), 0.25), sp.settings())
    assert count.tolist() == [0.0, 0.0]  # an exact half is not a supporter
    assert mass.tolist() == [1.0, 1.0]  # but its mass is reported in full: a sum of halves exactly at 1
    assert inside == 4


def test_samples_without_evidence_do_not_enter(rng):
    k, n = 3, 6
    gl = rng.dirichlet([1, 1, 1], size=n)
    weights = rng.dirichlet(np.ones((k + 1) ** 2), size=n).reshape(n, k + 1, k + 1)
    cohort = cohort_shares(rng, n + 2)
    base = sp.site_release_marginals(gl, np.ones(n, bool), weights, np.ascontiguousarray(cohort[:n]), sp.settings())
    gl_more = np.vstack([gl, [[1.0, 1.0, 1.0], [0.4, 0.4, 0.2]]])
    weights_more = np.concatenate([weights, rng.dirichlet(np.ones((k + 1) ** 2), size=2).reshape(2, k + 1, k + 1)])
    observed_more = np.array([True] * n + [True, False])  # one flat sample, one unobserved
    more = sp.site_release_marginals(gl_more, observed_more, weights_more, cohort, sp.settings())
    np.testing.assert_allclose(more[0], base[0], rtol=0, atol=1e-10)
    assert more[1].tolist() == base[1].tolist()
    np.testing.assert_allclose(more[2], base[2], rtol=1e-9, atol=0)


def test_background_only_samples_do_not_move_founder_alleles(rng):
    # weight only on the (background, background) state: the likelihood is constant in the founder alleles
    k, n = 3, 5
    gl = rng.dirichlet([1, 1, 1], size=n)
    weights = np.zeros((n, k + 1, k + 1))
    weights[:, k, k] = 1.0
    q, count, mass, *_ = sp.site_release_marginals(gl, np.ones(n, bool), weights, cohort_shares(rng, n), sp.settings())
    np.testing.assert_allclose(q, 0.5, rtol=0, atol=1e-10)
    assert count.tolist() == [0.0] * k and mass.tolist() == [0.0] * k


def test_above_the_ceiling_the_core_route_matches_exact_enumeration(rng):
    k = 12
    truth = rng.integers(0, 2, k)
    pairs = [(f, f) for f in range(10) for _ in range(6)] + [(10, f) for f in range(10)] + [(11, f) for f in range(10)]
    n = len(pairs)
    weights = np.zeros((n, k + 1, k + 1))
    strengths = np.where([a == b for a, b in pairs], 0.9999, 0.45)
    gl = np.repeat(((1 - strengths) / 2)[:, None], 3, axis=1)
    for sample, (a, b) in enumerate(pairs):
        weights[sample, a, b] = 1.0
        gl[sample, truth[a] + truth[b]] = strengths[sample]
    gl = 0.99 * gl + 0.01 / 3
    q, count, mass, shell, info, boundary, inside = sp.site_release_marginals(
        gl, np.ones(n, bool), weights, np.full((n, 2), 0.25), sp.settings())
    assert info[sp.INFO_METHOD] in (sp.METHOD_CORE_CUBE, sp.METHOD_CORE_BALL)
    codes = (np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    dosage = np.where(a == b, 2 * codes[:, a], codes[:, a] + codes[:, b])
    e = gl / gl.sum(axis=1, keepdims=True)
    log_joint = np.log(e[np.arange(n)[None, :], dosage]).sum(axis=1)
    p = np.exp(log_joint - log_joint.max())
    p /= p.sum()
    # certain founders resist every single and pair flip by > 20 nats: the omitted mass is far below 1e-6
    np.testing.assert_allclose(q, p @ codes, rtol=0, atol=1e-6)
    # founders 0-9: six homozygous carriers and one het carrier with each of founders 10 and 11
    assert count[:10].tolist() == [8.0] * 10
