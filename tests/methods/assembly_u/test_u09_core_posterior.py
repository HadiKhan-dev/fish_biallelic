"""u09: the uncertain-core site posterior above the exact-enumeration ceiling.

Spec (docs/methods/assembly.md#u09 and the site-posterior module): above MAX_EXACT_BITS free alleles, damped loopy BP
gives a start, steepest single/pair-flip ascent runs from it and from its complement; two comparable unconnected
optima flag the site multimodal (no release); founders whose single and pair flips cost more than SITE_CERTAIN_NATS
are certain; the remaining core is enumerated (cube up to MAX_EXACT_BITS, else the Hamming ball of the largest radius
within SITE_BALL_CONFIGURATIONS, at least SITE_BALL_MINIMUM_RADIUS); nonconverged BP is flagged; the shell guard
withholds releases within SITE_SHELL_GUARD x shell mass of the threshold.
"""

import math

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.alleles import site_posterior as sp
from haplotype_reconstruction.science.assembly.alleles.parameters import SitePosteriorParameters


def unordered_pairs(founders: int) -> np.ndarray:
    """int64[K(K+1)/2, 2]: the unordered founder pairs (a, b), a <= b, in lexicographic order (the pair-state order of
    the site posterior's callers)."""
    return np.asarray([(a, b) for a in range(founders) for b in range(a, founders)], dtype=np.int64)


pytestmark = pytest.mark.method_unit("u09")

K = 12  # above the exact ceiling of 10 free alleles


def centred(dosage, strength):
    strength = np.broadcast_to(np.asarray(strength, float), (len(dosage),))
    gl = np.repeat(((1.0 - strength) / 2.0)[:, None], 3, axis=1)
    gl[np.arange(len(dosage)), dosage] = strength
    return 3.0 * (0.99 * gl + 0.01 / 3.0)


def site(truth, sample_pairs, strengths):
    """Evidence, one-hot pair weights and the unordered pair table of samples copying ``sample_pairs``."""
    pairs = unordered_pairs(len(truth))
    index = {tuple(p): s for s, p in enumerate(pairs.tolist())}
    weights = np.zeros((len(sample_pairs), len(pairs)))
    for n, (a, b) in enumerate(sample_pairs):
        weights[n, index[(min(a, b), max(a, b))]] = 1.0
    dosage = np.array([truth[a] + truth[b] for a, b in sample_pairs])
    return np.ascontiguousarray(centred(dosage, np.asarray(strengths, float))), weights, pairs


def run(evidence, weights, pairs, settings=None, prior=None):
    k = int(pairs.max()) + 1
    n = len(evidence)
    w3 = np.zeros((n, k + 1, k + 1), dtype=np.float64)
    for s in range(len(pairs)):
        a, b = int(pairs[s, 0]), int(pairs[s, 1])
        if a == b:
            w3[:, a, a] += weights[:, s]
        else:
            w3[:, a, b] += 0.5 * weights[:, s]
            w3[:, b, a] += 0.5 * weights[:, s]
    q, _, _, shell, info, _, _ = sp.site_release_marginals(
        evidence,
        np.ones(n, bool),
        w3,
        np.full((n, 2), 1.0 / 3.0, dtype=np.float64),
        sp.settings() if settings is None else settings,
    )
    return q, shell, info


def certain_design(rng, uncertain=()):
    """Six homozygous samples per founder (certain), except ``uncertain`` founders seen only in weak het pairs."""
    truth = rng.integers(0, 2, K)
    sample_pairs, strengths = [], []
    for f in range(K):
        if f in uncertain:
            continue
        sample_pairs += [(f, f)] * 6
        strengths += [0.9999] * 6
    for a in uncertain:
        for b in range(K):
            if b != a:
                sample_pairs.append((a, b))
                strengths.append(0.45)
    return truth, sample_pairs, strengths


def test_strong_evidence_gives_the_true_mode_with_every_founder_certain(rng):
    truth, sample_pairs, strengths = certain_design(rng)
    q, shell, info = run(*site(truth, sample_pairs, strengths))
    np.testing.assert_allclose(q, truth.astype(float), rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(shell, 0.0, rtol=1e-9, atol=1e-10)
    assert info[sp.INFO_METHOD] == sp.METHOD_CORE_CUBE and info[sp.INFO_CORE] == 0
    assert info[sp.INFO_MULTIMODAL] == 0 and info[sp.INFO_BP_NONCONVERGED] == 0


def exact_marginals(evidence, weights, pairs, k):
    """Exact posterior ALT marginals by enumerating all 2^k assignments (uniform prior; one-hot pair weights)."""
    codes = (np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1
    state = weights.argmax(axis=1)
    dosage = codes[:, pairs[state, 0]] + codes[:, pairs[state, 1]]  # [C, N]
    per_sample = evidence[np.arange(len(evidence))[None, :], dosage]
    log_joint = np.log(per_sample).sum(axis=1)
    p = np.exp(log_joint - log_joint.max())
    p /= p.sum()
    return p @ codes


def test_core_cube_marginals_agree_with_exact_enumeration(rng):
    uncertain = (9, 10, 11)
    truth, sample_pairs, strengths = certain_design(rng, uncertain)
    evidence, weights, pairs = site(truth, sample_pairs, strengths)
    q, _, info = run(evidence, weights, pairs)
    assert info[sp.INFO_METHOD] == sp.METHOD_CORE_CUBE
    assert 1 <= int(info[sp.INFO_CORE]) <= len(uncertain)
    # every omitted configuration flips a certain founder (> 20 nats): neglected mass far below 1e-6
    np.testing.assert_allclose(q, exact_marginals(evidence, weights, pairs, K), rtol=0, atol=1e-6)


def complement_symmetric_chain():
    """Het-looking samples on a chain of distinct-founder pairs: Q_n(b) = Q_n(1 - b) for every sample."""
    truth = np.arange(K) % 2
    sample_pairs = [(f, f + 1) for f in range(K - 1)] * 3
    evidence, weights, pairs = site(truth, sample_pairs, [0.9] * len(sample_pairs))
    return evidence, weights, pairs


@pytest.mark.parametrize("reverse", [False, True])
def test_complement_basins_are_flagged_multimodal(reverse):
    evidence, weights, pairs = complement_symmetric_chain()
    np.testing.assert_allclose(evidence[:, 0], evidence[:, 2], rtol=0, atol=0)  # by construction
    _, _, info = run(evidence, weights, pairs, settings=sp.settings(reverse=reverse))
    assert info[sp.INFO_MULTIMODAL] == 1


def test_reversal_does_not_change_a_data_decided_mode(rng):
    uncertain = (10, 11)
    truth, sample_pairs, strengths = certain_design(rng, uncertain)
    evidence, weights, pairs = site(truth, sample_pairs, strengths)
    q_plain, s_plain, i_plain = run(evidence, weights, pairs, settings=sp.settings(reverse=False))
    q_rev, s_rev, i_rev = run(evidence, weights, pairs, settings=sp.settings(reverse=True))
    assert i_plain.tolist() == i_rev.tolist()
    np.testing.assert_allclose(q_plain, q_rev, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(s_plain, s_rev, rtol=1e-9, atol=1e-10)
    assert sp.settings(reverse=True)[sp.SETTING_REVERSE] == 1.0 and sp.settings()[sp.SETTING_REVERSE] == 0.0


def test_nonconverged_belief_propagation_is_flagged(rng):
    truth, sample_pairs, strengths = certain_design(rng, uncertain=(8, 9, 10, 11))
    evidence, weights, pairs = site(truth, sample_pairs, strengths)
    settings = sp.settings()
    settings[sp.SETTING_BP_ITERATIONS] = 1
    _, _, info = run(evidence, weights, pairs, settings=settings)
    assert info[sp.INFO_BP_NONCONVERGED] == 1
    _, _, info = run(evidence, weights, pairs)
    assert info[sp.INFO_BP_NONCONVERGED] == 0


def test_large_core_uses_a_hamming_ball():
    # every founder weakly informed and unconnected certainty: core above the cube ceiling
    truth = np.zeros(K, int)
    sample_pairs = [(f, (f + 1) % K) for f in range(K)]
    evidence, weights, pairs = site(truth, sample_pairs, [0.4] * K)
    q, shell, info = run(evidence, weights, pairs)
    assert info[sp.INFO_CORE] > sp.MAX_EXACT_BITS
    assert info[sp.INFO_METHOD] == sp.METHOD_CORE_BALL
    radius = int(info[sp.INFO_RADIUS])
    assert radius == sp.ball_radius(int(info[sp.INFO_CORE]), sp.settings())
    assert np.all(np.isfinite(q)) and np.all(np.isfinite(shell))


def reference_radius(core, budget=1024, minimum=1):
    if core <= 0:
        return 0
    radius, size = 0, 1
    while radius < core and size + math.comb(core, radius + 1) <= budget:
        radius += 1
        size += math.comb(core, radius)
    if minimum > 0 and radius < 1:
        return 1
    return radius


@pytest.mark.parametrize("core", [1, 3, 10, 11, 14, 18, 20, 30, 45])
def test_ball_radius_is_the_largest_within_the_budget_and_respects_cap(core):
    r = sp.ball_radius(core, sp.settings())
    assert r == reference_radius(core)
    if core <= 45:
        assert sum(math.comb(core, d) for d in range(r + 1)) <= 1024


def test_ball_budget_is_inclusive():
    # 1 + 11 + 55 + 165 + 330 + 462 = 1024 configurations: radius 5 fits exactly
    assert sp.ball_radius(11, sp.settings()) == 5
    # A20-08: c = 30 stays within budget (r = 2 -> 466 <= 1024, NOT r = 3 -> 4526)
    assert sp.ball_radius(30, sp.settings()) == 2


def test_shell_guard_boundaries():
    settings = sp.settings()
    settings[sp.SETTING_SHELL_GUARD] = 2.0
    threshold = 0.75
    # exact binary fractions: q - 2 x shell lands exactly on the threshold, which is not "within" it
    assert not sp.guard_withholds(0.875, 0.0625, threshold, settings)
    assert sp.guard_withholds(0.875, 0.0625 + 2.0 ** -20, threshold, settings)
    assert not sp.guard_withholds(0.125, 0.0625, threshold, settings)  # the REF side mirrors it
    assert sp.guard_withholds(0.125, 0.0625 + 2.0 ** -20, threshold, settings)
    assert not sp.guard_withholds(0.875, 0.0, threshold, settings)  # no shell mass, no guard
    assert not sp.guard_withholds(0.5, 0.25, threshold, settings)  # below the threshold on both sides


def test_settings_vector_follows_the_parameter_record():
    params = SitePosteriorParameters(certain_nats=7.0, ball_configurations=99)
    vector = sp.settings(params)
    assert vector[sp.SETTING_CERTAIN_NATS] == 7.0 and vector[sp.SETTING_BALL_CONFIGURATIONS] == 99
    assert vector[sp.SETTING_EXACT_BITS] == sp.MAX_EXACT_BITS == 10
    assert len(vector) == 14 and vector[sp.SETTING_MULTIMODAL_NATS] == SitePosteriorParameters().multimodal_nats


def test_loopy_bp_uses_positive_pairwise_expectation():
    """BUG-02 regression: _loopy_bp absent term must add +(pairwise - belief[i] * field[i]), not subtract it."""
    constants = np.array([0.05], dtype=np.float64)
    unaries = np.array([[0.10, 0.10, 0.10]], dtype=np.float64)
    couplings = np.zeros((1, 3, 3), dtype=np.float64)
    couplings[0, 0, 1] = couplings[0, 1, 0] = 0.80
    couplings[0, 0, 2] = couplings[0, 2, 0] = 0.05
    couplings[0, 1, 2] = couplings[0, 2, 1] = 0.05
    use = np.array([True], dtype=np.bool_)
    prior = np.zeros(3, dtype=np.float64)
    settings = sp.settings().copy()
    settings[sp.SETTING_BP_ITERATIONS] = 1.0
    settings[sp.SETTING_BP_DAMPING] = 0.0
    total, _, _ = sp._loopy_bp(constants, unaries, couplings, use, prior, settings)
    # Under q = [0.5, 0.5, 0.5]: for i=2, E[Q | b_2=0] = 0.05 + 0.10 + 0.80*0.25 = 0.35,
    # E[Q | b_2=1] = 0.35 + 0.10 + 0.05 = 0.50 -> log(0.50 / 0.35), NOT +688 nats from negative absent!
    expected_i2 = math.log(0.50 / 0.35)
    np.testing.assert_allclose(total[2], expected_i2, rtol=1e-9, atol=1e-10)
