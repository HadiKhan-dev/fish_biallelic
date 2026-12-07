"""FP16: the site model. Ordered allele posteriors per site: each known label pair weighs its ordered allele prior
(per-copy panel-allele flip uncertainty) by the misread-projected likelihood in the retained branch, the site-deviation
branch uses the raw likelihood and the ordered cohort genotype prior; unknown pairs and nonpositive normalisers are
skipped; the phase-set statistic's model (no departure) gives a fully determined heterozygote certainty 1, while a
departure caps it."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.science.phase import release_kernels as rk

pytestmark = pytest.mark.method_unit("fp16")

# Posteriors in [0, 1] from a handful of products; 1e-12 is far above rounding and far below any call threshold.
ATOL = 1e-10


def _dosage_channel(m):
    """P(read dosage r | true dosage d) for independent per-allele misreads with probability m."""
    flip = np.array([[1 - m, m], [m, 1 - m]])
    channel = np.zeros((3, 3))
    for a in range(2):
        for b in range(2):
            for ra in range(2):
                for rb in range(2):
                    channel[a + b, ra + rb] += flip[a, ra] * flip[b, rb] / (2 if a != b else 1)
    # true heterozygote: both orders (0,1) and (1,0) average to one row
    return channel


def reference_site_posteriors(P, site_bin, alleles, gl, cohort, epsilon, flips, own_state, own_flip, misread=0.0):
    """Plain statement of the documented site model."""
    S = P.shape[1]
    m = len(site_bin)
    out = np.zeros((4, m))
    channel = _dosage_channel(misread)
    for i in range(m):
        b = site_bin[i]
        d = flips[:, i].copy()
        for t in range(2):
            if own_state[t, i] >= 0:
                d[own_state[t, i]] = own_flip[t, i]
        g = gl[i]
        retained = channel @ g  # true dosage -> probability of the reads
        q = cohort[i]
        e = 1.0 - np.sqrt(1.0 - epsilon)  # each homologue departs; the pair departs with probability epsilon
        a = 1.0 - e
        pi1 = q[2] + q[1] / 2  # a departed homologue's allele: the cohort ALT frequency
        for x in range(S):
            for y in range(S):
                ax, ay = alleles[x, i], alleles[y, i]
                if ax < 0 or ay < 0 or P[b, x, y] == 0:
                    continue
                f1x = 1 - d[x] if ax == 1 else d[x]  # P(homologue 0 carries allele 1)
                f1y = 1 - d[y] if ay == 1 else d[y]
                w = np.zeros(4)
                for h, (u, v) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                    pu = f1x if u else 1 - f1x
                    pv = f1y if v else 1 - f1y
                    hu = a * pu + e * (pi1 if u else 1 - pi1)
                    hv = a * pv + e * (pi1 if v else 1 - pi1)
                    # no departure reads through the misread channel; any departure, the raw likelihoods
                    w[h] = a * a * pu * pv * retained[u + v] + (hu * hv - a * a * pu * pv) * g[u + v]
                z = w.sum()
                if z > 0:
                    out[:, i] += P[b, x, y] * w / z
    return out


def _random_inputs(rng, S=4, B=3, m=12, unknown=0.15, flip_share=0.4):
    P = rng.dirichlet(np.ones(S * S), size=B).reshape(B, S, S)
    site_bin = np.sort(rng.integers(0, B, m))
    alleles = rng.integers(0, 2, size=(S, m)).astype(np.int8)
    alleles[rng.random((S, m)) < unknown] = -1
    gl = rng.dirichlet(np.ones(3), size=m).astype(np.float32)
    cohort = rng.dirichlet(np.ones(3), size=m)
    flips = np.where(rng.random((S, m)) < flip_share, rng.uniform(0, 0.5, (S, m)), 0.0)
    own_state = np.full((2, m), -1, dtype=np.int64)
    own_flip = np.zeros((2, m))
    pick = rng.random(m) < 0.5
    own_state[0, pick] = rng.integers(0, S, pick.sum())
    own_flip[0, pick] = rng.uniform(0, 0.5, pick.sum())
    return P, site_bin, alleles, gl, cohort, flips, own_state, own_flip


@pytest.mark.parametrize("misread", [0.0, 0.002])
@pytest.mark.parametrize("epsilon", [0.0, 0.005, 0.2])
@pytest.mark.parametrize("seed", [81, 82, 83])
def test_site_posteriors_match_the_documented_mixture(seed, epsilon, misread):
    rng = np.random.default_rng(seed)
    P, site_bin, alleles, gl, cohort, flips, own_state, own_flip = _random_inputs(rng)
    got = rk.site_posteriors(P, site_bin, alleles, gl, cohort, epsilon, flips, own_state, own_flip, misread)
    expected = reference_site_posteriors(
        P, site_bin, alleles, gl.astype(np.float64), cohort, epsilon, flips, own_state, own_flip, misread
    )
    # The nonzero misread channel projects float32 reads before the ordered normalizations.
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10 if misread else ATOL)


@pytest.mark.parametrize("seed", [84, 85])
def test_unknown_pairs_leave_their_mass_undecided(seed):
    """Each site's four posteriors sum to the label-pair mass with both panel alleles known."""
    rng = np.random.default_rng(seed)
    P, site_bin, alleles, gl, cohort, flips, own_state, own_flip = _random_inputs(rng, unknown=0.4)
    got = rk.site_posteriors(P, site_bin, alleles, gl, cohort, 0.01, flips, own_state, own_flip, 0.0)
    known = alleles >= 0
    mass = np.asarray([(P[site_bin[i]] * np.outer(known[:, i], known[:, i])).sum() for i in range(len(site_bin))])
    np.testing.assert_allclose(got.sum(axis=0), mass, rtol=0, atol=ATOL)


def test_pairs_with_a_nonpositive_normaliser_are_skipped():
    """Reads impossible under every ordered state of a pair (zero likelihood with no redraw) contribute nothing."""
    P = np.zeros((1, 2, 2))
    P[0, 0, 1] = 1.0
    alleles = np.array([[0], [1]], dtype=np.int8)
    gl = np.zeros((1, 3), dtype=np.float32)
    out = rk.site_posteriors(
        P, np.zeros(1, np.int64), alleles, gl, np.full((1, 3), 1 / 3), 0.0, np.zeros((2, 1)),
        np.full((2, 1), -1, np.int64), np.zeros((2, 1)), 0.0,
    )
    assert np.all(out == 0.0)


def test_own_flip_replaces_the_solve_flip_only_for_the_samples_own_labels():
    rng = np.random.default_rng(86)
    P, site_bin, alleles, gl, cohort, flips, own_state, own_flip = _random_inputs(rng, unknown=0.0, flip_share=1.0)
    none = np.full_like(own_state, -1)
    with_own = rk.site_posteriors(P, site_bin, alleles, gl, cohort, 0.01, flips, own_state, own_flip, 0.0)
    replaced = flips.copy()
    for i in range(len(site_bin)):
        for t in range(2):
            if own_state[t, i] >= 0:
                replaced[own_state[t, i], i] = own_flip[t, i]
    without = rk.site_posteriors(P, site_bin, alleles, gl, cohort, 0.01, replaced, none, own_flip, 0.0)
    np.testing.assert_allclose(with_own, without, rtol=0, atol=ATOL)


def test_a_certain_pair_without_flips_or_deviation_gives_its_panel_alleles():
    """epsilon 0 and no flips: a pair with known alleles is certain whatever the reads (if they allow it)."""
    P = np.zeros((1, 3, 3))
    P[0, 2, 0] = 1.0
    alleles = np.array([[0, 1], [1, 1], [1, 0]], dtype=np.int8)
    gl = np.full((2, 3), 0.3, dtype=np.float32)
    out = rk.site_posteriors(
        P, np.zeros(2, np.int64), alleles, gl, np.full((2, 3), 1 / 3), 0.0, np.zeros((3, 2)),
        np.full((2, 2), -1, np.int64), np.zeros((2, 2)), 0.0,
    )
    np.testing.assert_allclose(out[:, 0], [0, 0, 1, 0], atol=ATOL)  # (a_2, a_0) = (1, 0): ordered state 10
    np.testing.assert_allclose(out[:, 1], [0, 1, 0, 0], atol=ATOL)  # (0, 1): ordered state 01


def _determined_heterozygote_certainty(epsilon, misread, alt_frequency):
    """max(P01, P10) / (P01 + P10) of a certain (0, 1) label pair without flips at reads (0, 1, 0) under the site model
    (kernel) at departure ``epsilon``, the site's cohort law in Hardy-Weinberg proportions at ALT frequency
    ``alt_frequency``."""
    P = np.zeros((1, 2, 2))
    P[0, 0, 1] = 1.0
    p = alt_frequency
    cohort = np.array([[(1 - p) ** 2, 2 * p * (1 - p), p * p]])
    out = rk.site_posteriors(
        P, np.zeros(1, np.int64), np.array([[0], [1]], np.int8), np.array([[0.0, 1.0, 0.0]], np.float32),
        cohort, epsilon, np.zeros((2, 1)), np.full((2, 1), -1, np.int64), np.zeros((2, 1)), misread,
    )
    return max(out[1, 0], out[2, 0]) / (out[1, 0] + out[2, 0])


@pytest.mark.parametrize("misread", [0.0, 0.001, 0.01, 0.1])
@pytest.mark.parametrize("alt_frequency", [0.05, 0.5, 0.95])
def test_with_no_departure_a_determined_heterozygote_has_certain_orientation(misread, alt_frequency):
    """The phase-set statistic's site model (no departure): the wrong order of a heterozygote whose label pair is
    certain and carries no flip has probability 0 for every misread rate and genotype law, so such a witness never
    ends a set and set_posterior needs no check against a ceiling."""
    got = _determined_heterozygote_certainty(0.0, misread, alt_frequency)
    np.testing.assert_allclose(got, 1.0, rtol=1e-9)  # exact by construction (P10 = 0); tolerance per policy


@pytest.mark.parametrize("epsilon", [3e-5, 0.001, 0.0087, 0.05])
@pytest.mark.parametrize("misread", [0.0, 0.01])
@pytest.mark.parametrize("alt_frequency", [0.05, 0.5])
def test_a_departure_caps_a_determined_heterozygote_below_certainty(epsilon, misread, alt_frequency):
    """Each homologue departs separately (e = 1 - sqrt(1 - eps)) to an allele drawn at the cohort ALT frequency pi1, so
    the wrong order needs two departures: certainty R / (R + e^2 pi0 pi1), R = a^2 t + (a + e pi0)(a + e pi1) - a^2,
    a = 1 - e, t = (1 - m)^2 + m^2. The per-site phase calls carry this cap; the set statistic does not (a departure
    says nothing about the frame)."""
    e = 1 - np.sqrt(1 - epsilon)
    a = 1 - e
    t = (1 - misread) ** 2 + misread**2
    pi1 = alt_frequency
    pi0 = 1 - pi1
    right = a * a * t + (a + e * pi0) * (a + e * pi1) - a * a
    expected = right / (right + e * e * pi0 * pi1)
    got = _determined_heterozygote_certainty(epsilon, misread, alt_frequency)
    np.testing.assert_allclose(got, expected, rtol=1e-9)  # a few float products: rtol far above rounding
    assert got < 1.0 - 1e-12
