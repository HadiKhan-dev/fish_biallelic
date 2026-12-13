"""Wave 5 regressions for science/assembly/alleles (B-001 P0, B-045, B-169, B-170, B-271).

Covers:
  - B-001 (P0): zero-evidence bit factorization + carrier-mass & barrier multimodal guard for K = 12..25
    with uncarried, weakly carried (< 0.25 mass), and 50/50 tied founders (INFO_MULTIMODAL == 0, exact
    0/1 REF/ALT swap equivariance, both unguarded and cancellation-guarded paths).
  - B-045 (P1): per-component / clique complement search on the 0/1-swap-invariant Hessian graph:
    detects unbiased multimodal clique B alongside biased/trapped clique A (INFO_MULTIMODAL == 1,
    q[B] == 0.5, |q_fwd - (1 - q_rev)| < 1e-10) and upgrades sub-optimal per-component modes.
  - B-169 (P2): ball-recentre core refresh recomputes ascent/single/pair/core/value after _core_ball*
    recentring, shrinking core into METHOD_CORE_CUBE or pulling newly uncertain founders into METHOD_CORE_BALL.
  - B-170: completion_site sensitivity mask evaluates every configuration in the enumerated support
    (catching 2-flip sensitivity in both METHOD_CORE_CUBE and METHOD_CORE_BALL, unguarded & guarded).
  - B-271: cavity._ceil_snap delegates directly to science.shared.symmetry.ceil_snap.
  - Zero undeclared Numba overloads across all exercised kernels.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.assembly.alleles import cavity, gap_refit, polynomials, site_posterior as sp
from haplotype_reconstruction.science.shared import symmetry


def _unordered_pairs(founders: int) -> np.ndarray:
    return np.asarray([(a, b) for a in range(founders) for b in range(a, founders)], dtype=np.int64)


def _exact_feedback_marginals(gl: np.ndarray, observed: np.ndarray, weights: np.ndarray, cohort: np.ndarray) -> np.ndarray:
    """Exact 2^K enumeration reference for site_release_marginals."""
    n, s, _ = weights.shape
    k = s - 1
    codes = (np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1
    log_joint = np.zeros(1 << k, dtype=np.float64)
    for sample in range(n):
        if not observed[sample]:
            continue
        tot = float(gl[sample].sum())
        if tot <= 0.0:
            continue
        e = gl[sample] / tot
        if float(e.max() - e.min()) < sp.FEEDBACK_UNIFORM_TOLERANCE:
            continue
        w = weights[sample]
        q0, q2 = float(cohort[sample, 0]), float(cohort[sample, 1])
        q1 = max(0.0, 1.0 - q0 - q2)
        q_bg = q2 + 0.5 * q1
        val = np.full(1 << k, w[k, k] * (q0 * e[0] + q1 * e[1] + q2 * e[2]), dtype=np.float64)
        for i in range(k):
            bi = codes[:, i]
            mass_bg = w[i, k] + w[k, i]
            val += mass_bg * ((1.0 - q_bg) * e[bi] + q_bg * e[bi + 1])
            val += w[i, i] * e[2 * bi]
            for j in range(i + 1, k):
                val += (w[i, j] + w[j, i]) * e[bi + codes[:, j]]
        log_joint += np.log(np.maximum(val, sp.TINY_LIKELIHOOD))
    p = np.exp(log_joint - log_joint.max())
    p /= p.sum()
    return p @ codes


def _gl_hom(allele: int, *, guarded: bool, strength: float = 0.995) -> np.ndarray:
    if guarded:
        arr = np.array([1e-18, 1e-18, 1e-18], dtype=np.float64)
        arr[2 * allele] = 1.0
        arr[2 * (1 - allele)] = 0.0
        return arr
    other = 0.5 * (1.0 - strength)
    arr = np.array([other, other, other], dtype=np.float64)
    arr[2 * allele] = strength
    return arr


def _gl_het(*, guarded: bool, strength: float = 0.99) -> np.ndarray:
    if guarded:
        return np.array([1e-15, 1.0, 1e-15], dtype=np.float64)
    side = 0.5 * (1.0 - strength)
    return np.array([side, strength, side], dtype=np.float64)


# ---------------------------------------------------------------------------
# B-001 (P0): uncarried, low-mass, and 50/50 tied founders at K = 12..25
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [12, 16, 20, 25])
@pytest.mark.parametrize("guarded", [False, True])
def test_b001_uncarried_weak_and_tied_founders_never_trigger_false_multimodal(k: int, guarded: bool):
    rng = np.random.default_rng(1000 + 10 * k + int(guarded))
    n_carried = 8
    truth = rng.integers(0, 2, size=k, dtype=np.int64)

    rows_gl: list[np.ndarray] = []
    rows_w: list[np.ndarray] = []

    # 8 well-carried homozygous founders (4 samples each -> single-flip cost ~24 nats > SITE_CERTAIN_NATS)
    for f in range(n_carried):
        for _ in range(4):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[f, f] = 1.0
            rows_w.append(w)
            rows_gl.append(_gl_hom(int(truth[f]), guarded=guarded))

    # Founder k-2: weakly carried tail mass (0.05 < _MIN_MULTIMODAL_MASS = 0.25) alongside background
    weak_f = k - 2
    w_weak = np.zeros((k + 1, k + 1), dtype=np.float64)
    w_weak[weak_f, weak_f] = 0.05
    w_weak[k, k] = 0.95
    rows_w.append(w_weak)
    rows_gl.append(_gl_hom(1, guarded=guarded))

    # Founder k-1: 50/50 tied carried founder (mass = 2.0 >= 0.25, exact balanced opposite evidence)
    tied_f = k - 1
    for allele in (0, 1):
        w_t = np.zeros((k + 1, k + 1), dtype=np.float64)
        w_t[tied_f, tied_f] = 1.0
        rows_w.append(w_t)
        rows_gl.append(_gl_hom(allele, guarded=guarded, strength=0.98))

    # Founders 8 .. k-3 are completely uncarried (zero weight everywhere).
    gl = np.ascontiguousarray(rows_gl, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    observed = np.ones(len(gl), dtype=np.bool_)
    cohort = np.full((len(gl), 2), 0.25, dtype=np.float64)
    settings = sp.settings()

    q_fwd, count_fwd, mass_fwd, shell_fwd, info_fwd, _, _ = sp.site_release_marginals(
        gl, observed, weights, cohort, settings
    )
    assert info_fwd[sp.INFO_MULTIMODAL] == 0
    # Uncarried founders are factored out of core -> core only holds the <= 2 uncertain active bits!
    assert info_fwd[sp.INFO_METHOD] == sp.METHOD_CORE_CUBE
    assert info_fwd[sp.INFO_CORE] <= 2

    # Carried founders match truth cleanly
    for f in range(n_carried):
        expected = float(truth[f])
        assert abs(q_fwd[f] - expected) < 1e-4

    # Uncarried founders get exact 0.5 marginal and 0.0 shell
    for f in range(n_carried, weak_f):
        assert mass_fwd[f] == 0.0
        assert_allclose(q_fwd[f], 0.5, rtol=1e-9, atol=1e-10)
        assert shell_fwd[f] == 0.0

    # 50/50 tied carried founder gets exact 0.5 marginal without triggering INFO_MULTIMODAL
    assert_allclose(mass_fwd[tied_f], 2.0, rtol=1e-9, atol=1e-10)
    assert_allclose(q_fwd[tied_f], 0.5, rtol=1e-9, atol=1e-10)

    # Exact 0/1 REF/ALT swap equivariance across all K founders
    gl_rev = np.ascontiguousarray(gl[:, ::-1])
    cohort_rev = np.ascontiguousarray(cohort[:, ::-1])
    q_rev, _, _, shell_rev, info_rev, _, _ = sp.site_release_marginals(
        gl_rev, observed, weights, cohort_rev, settings
    )
    assert info_rev[sp.INFO_MULTIMODAL] == 0
    assert_allclose(q_fwd, 1.0 - q_rev, rtol=1e-9, atol=1e-10)
    assert_allclose(shell_fwd, shell_rev, rtol=1e-9, atol=1e-10)


def test_b001_all_uncarried_k14_site_is_clean_and_not_multimodal():
    k, n = 14, 4
    gl = np.tile(np.array([0.8, 0.15, 0.05], dtype=np.float64), (n, 1))
    weights = np.zeros((n, k + 1, k + 1), dtype=np.float64)
    weights[:, k, k] = 1.0  # background only -> zero active founder bits
    observed = np.ones(n, dtype=np.bool_)
    cohort = np.full((n, 2), 0.25, dtype=np.float64)

    q, count, mass, shell, info, boundary, _ = sp.site_release_marginals(gl, observed, weights, cohort, sp.settings())
    assert info[sp.INFO_MULTIMODAL] == 0
    assert info[sp.INFO_METHOD] == sp.METHOD_CORE_CUBE
    assert info[sp.INFO_CORE] == 0
    assert_allclose(q, 0.5, rtol=1e-9, atol=1e-10)
    assert_allclose(shell, 0.0, rtol=1e-9, atol=1e-10)
    assert boundary == 0.0
    assert_array_equal(count, np.zeros(k))
    assert_array_equal(mass, np.zeros(k))


def test_b001_single_het_pair_inside_core_cube_does_not_flag_multimodal():
    # K = 12: founders 0..9 strongly homozygous (certain); founders 10..11 coupled by one het sample -> core = [10, 11].
    # Because METHOD_CORE_CUBE enumerates all 4 assignments of (10, 11) exactly, INFO_MULTIMODAL must stay 0!
    k = 12
    truth = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1], dtype=np.int64)
    rows_gl, rows_w = [], []
    for f in range(10):
        for _ in range(4):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[f, f] = 1.0
            rows_w.append(w)
            rows_gl.append(_gl_hom(int(truth[f]), guarded=False))
    w_het = np.zeros((k + 1, k + 1), dtype=np.float64)
    w_het[10, 11] = 1.0
    rows_w.append(w_het)
    rows_gl.append(_gl_het(guarded=False, strength=0.98))

    gl = np.ascontiguousarray(rows_gl, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    observed = np.ones(len(gl), dtype=np.bool_)
    cohort = np.full((len(gl), 2), 0.25, dtype=np.float64)

    q, _, _, _, info, _, _ = sp.site_release_marginals(gl, observed, weights, cohort, sp.settings())
    ref = _exact_feedback_marginals(gl, observed, weights, cohort)
    assert info[sp.INFO_METHOD] == sp.METHOD_CORE_CUBE
    assert info[sp.INFO_MULTIMODAL] == 0
    assert_allclose(q, ref, rtol=1e-9, atol=1e-6)
    assert_allclose(q[10:12], 0.5, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# B-045 (P1): per-component complement search (biased clique A + unbiased het clique B)
# ---------------------------------------------------------------------------


def _two_clique_biased_plus_het_fixture(*, guarded: bool):
    """K = 14: Clique A (0..7) is a strongly coupled het chain biased toward truth_A (so 1 - truth_A is a
    strict local trap ~40 nats worse); Clique B (8..13) is a 6-founder unbiased het chain whose two complement
    basins have equal posterior and single-flip barrier > 20 nats. Global 1 - start lands in (1 - truth_A, 1 - b_B)
    which is ~40 nats worse than (truth_A, b_B), so ONLY per-component complement search detects Clique B!"""
    k = 14
    truth_a = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    rows_gl, rows_w = [], []

    # Clique A: 8-founder strong het chain (each edge has 4 strong het samples -> barrier >> 20 nats)
    for f in range(7):
        for _ in range(4):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[f, f + 1] = 1.0
            rows_w.append(w)
            rows_gl.append(_gl_het(guarded=guarded, strength=0.99))
    # Moderate bias on founders 0..3 favoring truth_a (~35-45 nats total gap between truth_a and 1 - truth_a,
    # while still far smaller than the ~100-nat chain barrier so 1 - truth_a stays a local optimum!)
    for f in range(4):
        for _ in range(2):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[f, f] = 1.0
            rows_w.append(w)
            rows_gl.append(_gl_hom(int(truth_a[f]), guarded=False, strength=0.92))

    # Clique B: 6-founder completely unbiased strong het cycle 8-9-10-11-12-13-8 (each edge 4 strong het samples)
    b_nodes = [8, 9, 10, 11, 12, 13]
    for idx in range(len(b_nodes)):
        u = b_nodes[idx]
        v = b_nodes[(idx + 1) % len(b_nodes)]
        for _ in range(4):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[u, v] = 1.0
            rows_w.append(w)
            rows_gl.append(_gl_het(guarded=guarded, strength=0.99))

    gl = np.ascontiguousarray(rows_gl, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    observed = np.ones(len(gl), dtype=np.bool_)
    cohort = np.full((len(gl), 2), 0.25, dtype=np.float64)
    return truth_a, gl, observed, weights, cohort


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_b045_biased_clique_a_plus_unbiased_het_clique_b_flags_multimodal_and_is_swap_equivariant(
    guarded: bool, reverse: bool
):
    truth_a, gl, observed, weights, cohort = _two_clique_biased_plus_het_fixture(guarded=guarded)
    settings = sp.settings(reverse=reverse)

    q_fwd, _, _, shell_fwd, info_fwd, _, _ = sp.site_release_marginals(gl, observed, weights, cohort, settings)
    assert info_fwd[sp.INFO_MULTIMODAL] == 1
    # Clique B is barrier-trapped multimodal -> q == 0.5, shell == 0.0
    assert_allclose(q_fwd[8:14], 0.5, rtol=1e-9, atol=1e-10)
    assert_allclose(shell_fwd[8:14], 0.0, rtol=1e-9, atol=1e-10)
    # Clique A resolves cleanly to truth_a
    assert_allclose(q_fwd[:8], truth_a.astype(np.float64), rtol=1e-9, atol=1e-6)

    # REF/ALT 0/1 swap equivariance: |q_fwd - (1 - q_rev)| < 1e-10 across all 14 founders
    gl_rev = np.ascontiguousarray(gl[:, ::-1])
    cohort_rev = np.ascontiguousarray(cohort[:, ::-1])
    q_rev, _, _, shell_rev, info_rev, _, _ = sp.site_release_marginals(gl_rev, observed, weights, cohort_rev, settings)
    assert info_rev[sp.INFO_MULTIMODAL] == 1
    assert_allclose(q_fwd, 1.0 - q_rev, rtol=1e-9, atol=1e-10)
    assert_allclose(shell_fwd, shell_rev, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("guarded", [False, True])
def test_b045_per_component_complement_upgrades_suboptimal_clique_and_rebuilds_once(guarded: bool):
    """3-clique site (K = 12): Clique A (0..3) biased +25 nats, Clique B (4..7) biased +20 nats,
    Clique C (8..11) unbiased het cycle. With BP disabled and a prior pushing start to (good_A, bad_B, b_C)
    and 1 - start to (bad_A, good_B, 1 - b_C), neither global start finds (good_A, good_B). Step B must
    upgrade Clique B via component complement, rebuild components once, and still detect Clique C as multimodal."""
    k = 12
    good_a = np.array([0, 1, 0, 1], dtype=np.int64)
    good_b = np.array([1, 0, 1, 0], dtype=np.int64)
    rows_gl, rows_w = [], []

    # 3 strong het cycles of size 4 each: (0-1-2-3-0), (4-5-6-7-4), (8-9-10-11-8)
    for base_node in (0, 4, 8):
        for off in range(4):
            u = base_node + off
            v = base_node + (off + 1) % 4
            for _ in range(4):
                w = np.zeros((k + 1, k + 1), dtype=np.float64)
                w[u, v] = 1.0
                rows_w.append(w)
                rows_gl.append(_gl_het(guarded=guarded, strength=0.99))

    # Data bias: Clique A strongly prefers good_a (~+25 nats), Clique B strongly prefers good_b (~+20 nats)
    for f in range(4):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[f, f] = 1.0
        rows_w.append(w)
        rows_gl.append(_gl_hom(int(good_a[f]), guarded=False, strength=0.995))
    for off in range(4):
        f = 4 + off
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[f, f] = 1.0
        rows_w.append(w)
        rows_gl.append(_gl_hom(int(good_b[off]), guarded=False, strength=0.985))

    gl = np.ascontiguousarray(rows_gl, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    observed = np.ones(len(gl), dtype=np.bool_)
    cohort = np.full((len(gl), 2), 0.25, dtype=np.float64)

    settings = sp.settings().copy()
    settings[sp.SETTING_BP_ITERATIONS] = 0.0  # start directly from sign(prior)
    # Tiny prior (+/- 0.05 nats) steers start = (good_a, 1 - good_b, 0101) and 1 - start = (1 - good_a, good_b, 1010)
    prior = np.zeros(k, dtype=np.float64)
    for off in range(4):
        prior[off] = 0.05 if good_a[off] == 1 else -0.05
        prior[4 + off] = -0.05 if good_b[off] == 1 else 0.05
        prior[8 + off] = 0.0

    constants, unaries, couplings, use, _, mass, _ = sp._feedback_quadratics(
        gl, observed, weights, cohort, settings[sp.SETTING_HALF_BAND]
    )
    # Also exercise readonly=True carrier_mass overload on both kernels
    mass_ro = mass.copy()
    mass_ro.setflags(write=False)
    if guarded:
        c0, u_pos, p_pos, scales = sp._feedback_positive_terms(gl, observed, weights, cohort)
        b, _, _, _, _, _, _, _, _, info, active_bit, mm_bits = sp._compact_core_support_guarded(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, mass_ro, settings
        )
    else:
        b, _, _, _, _, _, _, _, _, info, active_bit, mm_bits = sp._compact_core_support(
            constants, unaries, couplings, use, prior, mass_ro, settings
        )

    assert np.all(active_bit)
    assert_array_equal(b[:4], good_a)
    assert_array_equal(b[4:8], good_b)
    assert info[sp.INFO_MULTIMODAL] == 1
    assert not np.any(mm_bits[:8])
    assert np.all(mm_bits[8:12])


# ---------------------------------------------------------------------------
# B-169 (P2): ball-recentre core refresh (shrink to cube & pull new uncertain bit)
# ---------------------------------------------------------------------------


def _ball_recentre_shrink_fixture(*, guarded: bool):
    """K = 12 single-component site where start is trapped at (T1=[0,0,0], T2=[0,0,0], ...), 1 - start is
    trapped at (T1=[1,1,1], T2=[1,1,1], ...), and ONLY the 3-flip move inside _core_ball* flips T2 from
    [0,0,0] to [1,1,1]. Once b[3] becomes 1, founders 6..11 (coupled to founder 3 via e=[1, 1, tiny])
    become certain (< -20 nats), shrinking core from 12 (>10, ball) down to <= 6 (METHOD_CORE_CUBE)!"""
    k = 12
    rows_gl, rows_w = [], []

    # Same-allele preference: dosage 0 or 2 has likelihood 1.0, dosage 1 has 0.04 (~3.219 nats per sample).
    # 2 samples per pair -> 1-flip/2-flip breaks 2 edges = 4 samples = -12.88 nats.
    # Triplet 1 bias: 3 * log(0.996/0.002) / 3 -> ~4.4 nats/founder? Keep single = -12.88 - 5.2 = -18.08 > -20
    # (stays in core, total +15.6 nats favoring [0,0,0] over [1,1,1]).
    same_gl = np.array([1.0, 0.04, 1.0], dtype=np.float64)
    for u, v in ((0, 1), (1, 2), (0, 2)):
        for _ in range(2):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[u, v] = 1.0
            rows_w.append(w)
            rows_gl.append(same_gl.copy())
    for f in (0, 1, 2):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[f, f] = 1.0
        rows_w.append(w)
        rows_gl.append(np.array([0.994, 0.0005, 0.0055], dtype=np.float64))

    # Triplet 2 (3, 4, 5): 2 samples per pair (-12.88 nats), bias +4.6 nats/founder (+13.8 nats total >> log(64)=4.16):
    #   - at [0,0,0]: 1-flip = -12.88 + 4.6 = -8.28 < 0, 2-flip = -12.88 + 9.2 = -3.68 < 0 (strict local trap!)
    #   - at [1,1,1]: 1-flip = -12.88 - 4.6 = -17.48 > -20 (stays in core), and T2=[0,0,0] weight is 64*exp(-13.8) < 1e-4!
    for u, v in ((3, 4), (4, 5), (3, 5)):
        for _ in range(2):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[u, v] = 1.0
            rows_w.append(w)
            rows_gl.append(same_gl.copy())
    for f in (3, 4, 5):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[f, f] = 1.0
        rows_w.append(w)
        rows_gl.append(np.array([0.01, 0.001, 0.989], dtype=np.float64))

    # Strong bridge (2, 3) connecting T1 and T2 into one component even at _STRONG_COMPONENT_INTERACTION_NATS (1.5):
    # 2 samples of [0.25, 0.50, 0.25] give |Hessian| = 4*log(2) ~ 2.77 > 1.5 while keeping T2=[0,0,0] a strict trap.
    for _ in range(2):
        w_bridge = np.zeros((k + 1, k + 1), dtype=np.float64)
        w_bridge[2, 3] = 1.0
        rows_w.append(w_bridge)
        rows_gl.append(np.array([0.25, 0.50, 0.25], dtype=np.float64))

    # Founders 6..11 coupled to BOTH founder 3 and founder 4 with e = [1.0, 1.0, tiny]:
    #   - at T2 = [0,0,0]: dosage is 0 or 1 on both -> flat (single[f] == 0.0 -> uncertain, initial core = 12!)
    #   - at T2 = [1,1,1]: flipping f alone or any pair (j, f) still violates at least one of (3, f)/(4, f)
    #     by > 27 nats -> CERTAIN (< -20 nats for all single and pair flips -> leaves core, shrinking core to 6!)
    tiny_val = 1e-18 if guarded else 1e-4
    cond_gl = np.array([1.0, 1.0, tiny_val], dtype=np.float64)
    for f in range(6, 12):
        for anchor in (3, 4):
            for _ in range(3):
                w = np.zeros((k + 1, k + 1), dtype=np.float64)
                w[anchor, f] = 1.0
                rows_w.append(w)
                rows_gl.append(cond_gl.copy())

    gl = np.ascontiguousarray(rows_gl, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    observed = np.ones(len(gl), dtype=np.bool_)
    cohort = np.full((len(gl), 2), 0.25, dtype=np.float64)
    return gl, observed, weights, cohort


@pytest.mark.parametrize("guarded", [False, True])
def test_b169_ball_recentre_refreshes_and_shrinks_core_to_exact_cube(guarded: bool):
    gl, observed, weights, cohort = _ball_recentre_shrink_fixture(guarded=guarded)
    settings = sp.settings().copy()
    settings[sp.SETTING_BP_ITERATIONS] = 0.0  # start = [0]*12, 1 - start = [1]*12

    q, _, _, shell, info, _, _ = sp.site_release_marginals(gl, observed, weights, cohort, settings)
    ref = _exact_feedback_marginals(gl, observed, weights, cohort)

    # _core_ball* must have recentred T2 via 3-flip, then refreshed core down to <= 6 -> METHOD_CORE_CUBE!
    assert info[sp.INFO_RECENTRES] >= 1
    assert info[sp.INFO_METHOD] == sp.METHOD_CORE_CUBE
    assert info[sp.INFO_CORE] <= 6
    assert info[sp.INFO_RADIUS] == 0
    assert_allclose(shell, 0.0, rtol=1e-9, atol=1e-10)
    # T2=[0,0,0] has 64 free-bit states suppressed by exp(-13.8) ~ 6e-5 relative to T2=[1,1,1]
    assert_allclose(q, ref, rtol=1e-9, atol=2e-4)


@pytest.mark.parametrize("guarded", [False, True])
def test_b169_ball_recentre_pulls_newly_uncertain_founder_into_refreshed_ball_core(guarded: bool):
    """K = 14: at initial b (T2=[0,0,0]), founder 13 is CERTAIN (outside core, single < -25 via (3, 13) with
    e=[tiny, 1, 1]), while founders 0..12 are uncertain (c = 13 -> METHOD_CORE_BALL). After _core_ball* flips
    T2 to [1,1,1], founder 13's evidence becomes flat (dosage 1 or 2 -> both e=1.0), so Step C MUST pull
    founder 13 INTO the refreshed core (c = 14) and give q[13] == 0.5 instead of stale 1.0!"""
    k = 14
    rows_gl, rows_w = [], []
    same_gl = np.array([1.0, 0.08, 1.0], dtype=np.float64)

    # Triplet 1 (0, 1, 2): favors [0,0,0] by +10 nats, single/pair flips > -20 (stays in core)
    for u, v in ((0, 1), (1, 2), (0, 2)):
        for _ in range(3):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[u, v] = 1.0
            rows_w.append(w)
            rows_gl.append(same_gl.copy())
    for f in (0, 1, 2):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[f, f] = 1.0
        rows_w.append(w)
        rows_gl.append(np.array([0.96, 0.005, 0.035], dtype=np.float64))

    # Triplet 2 (3, 4, 5): favors [1,1,1] by +6 nats
    for u, v in ((3, 4), (4, 5), (3, 5)):
        for _ in range(3):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[u, v] = 1.0
            rows_w.append(w)
            rows_gl.append(same_gl.copy())
    for f in (3, 4, 5):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[f, f] = 1.0
        rows_w.append(w)
        rows_gl.append(np.array([0.11, 0.01, 0.88], dtype=np.float64))

    # Strong bridge (2, 3): 2 samples of [0.25, 0.50, 0.25] (|Hessian| ~ 2.77 > 1.5) keeps T1+T2 one strong component
    # and raises val(T2=111) - val(T2=000) to 7.63 > mm_nats so the site is genuinely unimodal.
    for _ in range(2):
        w_bridge = np.zeros((k + 1, k + 1), dtype=np.float64)
        w_bridge[2, 3] = 1.0
        rows_w.append(w_bridge)
        rows_gl.append(np.array([0.25, 0.50, 0.25], dtype=np.float64))

    # Founders 6..12: moderately informed self-homozygotes (~-4.5 nats -> stay in core so refreshed core == 14,
    # while keeping distance-3 ball shell mass negligible ~1e-5 so q[13] stays close to exact 0.5)
    for f in range(6, 13):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[f, f] = 1.0
        rows_w.append(w)
        rows_gl.append(np.array([0.98, 0.01, 0.01], dtype=np.float64))

    # Founder 13: coupled to BOTH founder 3 and founder 4 with e = [tiny, 1.0, 1.0]:
    #   - at T2 = [0,0,0]: b[13]=1 satisfies both; any single or pair flip breaks >= 1 edge (> 27 nats) -> OUTSIDE core!
    #   - at T2 = [1,1,1]: dosage is 1 or 2 on both (e=1.0) -> flat (single[13]=0.0 -> pulled INTO core, q[13]=0.5!)
    tiny_val = 1e-18 if guarded else 1e-4
    cond_gl = np.array([tiny_val, 1.0, 1.0], dtype=np.float64)
    for anchor in (3, 4):
        for _ in range(3):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[anchor, 13] = 1.0
            rows_w.append(w)
            rows_gl.append(cond_gl.copy())

    gl = np.ascontiguousarray(rows_gl, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    observed = np.ones(len(gl), dtype=np.bool_)
    cohort = np.full((len(gl), 2), 0.25, dtype=np.float64)
    settings = sp.settings().copy()
    settings[sp.SETTING_BP_ITERATIONS] = 0.0

    q, _, _, _, info, _, _ = sp.site_release_marginals(gl, observed, weights, cohort, settings)
    assert info[sp.INFO_RECENTRES] >= 1
    assert info[sp.INFO_METHOD] == sp.METHOD_CORE_BALL
    assert info[sp.INFO_CORE] == 14
    # Without B-169 core refresh, founder 13 stayed outside core and reported stale q[13] == 1.0;
    # with refresh, founder 13 enters the ball core and approaches 0.5 (tiny residual from distance-3 shell).
    assert_allclose(q[13], 0.5, rtol=1e-9, atol=5e-3)


# ---------------------------------------------------------------------------
# B-170: completion_site 2-flip sensitivity check (core cube & core ball, unguarded & guarded)
# ---------------------------------------------------------------------------


def _brute_support_sensitivity(
    evidence: np.ndarray,
    use: np.ndarray,
    weights: np.ndarray,
    pairs: np.ndarray,
    b: np.ndarray,
    core: np.ndarray,
    flips: np.ndarray,
    sizes: np.ndarray,
    method: int,
    tol: float,
) -> np.ndarray:
    """Brute-force reference for completion_site's sensitive[i, sample] across every support config."""
    bits = len(b)
    n = len(evidence)
    c = len(core)
    configs: list[np.ndarray] = []
    if method == sp.METHOD_CORE_BALL:
        for row in range(len(sizes)):
            x = b.copy()
            for a in range(int(sizes[row])):
                x[core[int(flips[row, a])]] = 1 - x[core[int(flips[row, a])]]
            configs.append(x)
    else:
        for code in range(1 << c):
            x = b.copy()
            for t in range(c):
                x[core[t]] = (code >> t) & 1
            configs.append(x)

    def eval_sample(sample: int, x: np.ndarray) -> float:
        dosage = x[pairs[:, 0]] + x[pairs[:, 1]]
        val = float(np.sum(weights[sample] * evidence[sample, dosage]))
        return float(np.log(max(val, sp.TINY_LIKELIHOOD)))

    sensitive = np.zeros((bits, n), dtype=np.bool_)
    for sample in range(n):
        if not use[sample]:
            continue
        for x in configs:
            base_ll = eval_sample(sample, x)
            for i in range(bits):
                if sensitive[i, sample]:
                    continue
                x[i] = 1 - x[i]
                alt_ll = eval_sample(sample, x)
                x[i] = 1 - x[i]
                if abs(alt_ll - base_ll) > tol:
                    sensitive[i, sample] = True
    return sensitive


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("use_ball", [False, True])
def test_b170_completion_site_catches_two_flip_sensitivity_on_core_and_noncore_bits(
    guarded: bool, use_ball: bool
):
    """Sample s_test puts weight 0.999 on core pair (9, 10) and 0.001 on (i, i) with e = [1.0, 1.0, tiny].
    At mode b (where b_9=b_10=0) and at BOTH single core flips b^e_9 and b^e_10, dosage of (9, 10) is 0 or 1
    so e=1.0 and flipping i changes log Q by only ~0.001 (< tol=0.05). At the 2-flip b^e_9^e_10, (9, 10) has
    dosage 2 (e=tiny), collapsing Q to 0.001 so flipping i changes log Q by >> 4 nats!"""
    k = 12
    pairs = _unordered_pairs(k)
    pair_idx = {tuple(p): s for s, p in enumerate(pairs.tolist())}

    rows_ev: list[np.ndarray] = []
    rows_w: list[np.ndarray] = []
    if not use_ball:
        # 0..8 certain at 0; 9, 10, 11 weakly informed -> core = [9, 10, 11] (METHOD_CORE_CUBE)
        for f in range(9):
            for _ in range(5):
                w = np.zeros(len(pairs), dtype=np.float64)
                w[pair_idx[(f, f)]] = 1.0
                rows_w.append(w)
                rows_ev.append(np.array([0.995, 0.0025, 0.0025], dtype=np.float64))
        for f in (9, 10, 11):
            w = np.zeros(len(pairs), dtype=np.float64)
            w[pair_idx[(f, f)]] = 1.0
            rows_w.append(w)
            rows_ev.append(np.array([0.60, 0.20, 0.20], dtype=np.float64))
    else:
        # All 12 founders weakly informed -> core = all 12 (METHOD_CORE_BALL)
        for f in range(k):
            w = np.zeros(len(pairs), dtype=np.float64)
            w[pair_idx[(f, f)]] = 1.0
            rows_w.append(w)
            rows_ev.append(np.array([0.60, 0.20, 0.20], dtype=np.float64))

    tiny = 1e-18 if guarded else 1e-5
    # Two 2-flip-only sensitive samples: one targeting core bit 11, one targeting bit 0 (non-core in cube mode)
    for target_bit in (11, 0):
        w = np.zeros(len(pairs), dtype=np.float64)
        w[pair_idx[(9, 10)]] = 0.999
        w[pair_idx[(target_bit, target_bit)]] = 0.001
        rows_w.append(w)
        rows_ev.append(np.array([1.0, 1.0, tiny], dtype=np.float64))

    evidence = np.ascontiguousarray(rows_ev, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    use = np.ones(len(evidence), dtype=np.bool_)
    fixed = np.zeros(k, dtype=np.int8)
    unknown = np.arange(k, dtype=np.int64)
    prior = np.zeros(k, dtype=np.float64)
    tol = 0.05

    b, core, flips, sizes, _, info, sensitive = sp.completion_site(
        evidence, use, weights, pairs, fixed, unknown, prior, tol, sp.settings()
    )
    assert info[sp.INFO_METHOD] == (sp.METHOD_CORE_BALL if use_ball else sp.METHOD_CORE_CUBE)
    assert 9 in core and 10 in core
    # Both 2-flip-only samples MUST be flagged sensitive (single-flip heuristic missed both!)
    assert sensitive[11, -2]
    assert sensitive[0, -1]
    # Exact match against brute-force sensitivity across every configuration in the support
    expected = _brute_support_sensitivity(
        evidence, use, weights, pairs, b, core, flips, sizes, int(info[sp.INFO_METHOD]), tol
    )
    assert_array_equal(sensitive, expected)


# ---------------------------------------------------------------------------
# B-271: cavity._ceil_snap delegates to science.shared.symmetry.ceil_snap
# ---------------------------------------------------------------------------


def test_b271_cavity_and_gap_refit_use_shared_ceil_snap():
    assert cavity._ceil_snap is symmetry.ceil_snap
    assert gap_refit._ceil_snap is symmetry.ceil_snap
    assert cavity._ceil_snap(2.0 + 1e-13) == 2
    assert cavity._ceil_snap(2.0 + 1e-6) == 3
    assert cavity._ceil_snap(0.0) == 0


# ---------------------------------------------------------------------------
# 5R-1 patch regressions (MUST-FIX #1, #2; SHOULD-FIX #4, #5, #6, #7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_must_fix_1_completion_site_uncarried_support_contract_and_true_carrier_mass(guarded: bool, reverse: bool):
    """MUST-FIX #1: completion_site preserves its 7-tuple support contract so support_marginals
    reconstructs exact 0.5 for uncarried founders in both reverse=False and reverse=True, and
    computes true per-unknown-founder carrier_mass so weakly carried (<0.25) isolated traps do
    not falsely flag INFO_MULTIMODAL."""
    k = 12
    pairs = _unordered_pairs(k)
    pair_idx = {tuple(p): s for s, p in enumerate(pairs.tolist())}
    truth = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0], dtype=np.int64)

    # Part 1: 10 certain homozygous founders + 2 completely uncarried founders (10, 11).
    rows_ev, rows_w = [], []
    for f in range(10):
        for _ in range(4):
            w = np.zeros(len(pairs), dtype=np.float64)
            w[pair_idx[(f, f)]] = 1.0
            rows_w.append(w)
            rows_ev.append(_gl_hom(int(truth[f]), guarded=guarded))

    evidence = np.ascontiguousarray(rows_ev, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    use = np.ones(len(evidence), dtype=np.bool_)
    fixed = np.zeros(k, dtype=np.int8)
    unknown = np.arange(k, dtype=np.int64)
    prior = np.zeros(k, dtype=np.float64)
    settings = sp.settings(reverse=reverse)

    b, core, flips, sizes, ll, info, sens = sp.completion_site(
        evidence, use, weights, pairs, fixed, unknown, prior, 1e-3, settings
    )
    assert info[sp.INFO_MULTIMODAL] == 0
    assert info[sp.INFO_METHOD] == sp.METHOD_CORE_CUBE
    assert 10 in core and 11 in core
    assert not np.any(sens[10]) and not np.any(sens[11])

    # Reconstruct marginals through support_marginals (7-tuple caller contract).
    c = len(core)
    count = 1 << c
    rows = np.empty((count, c), dtype=np.int8)
    for code in range(count):
        for t in range(c):
            rows[code, t] = (code >> t) & 1
    q, shell, _, _ = sp.support_marginals(b, core, rows, np.zeros((count, c), dtype=np.bool_), ll, np.zeros(count))
    assert_allclose(q[:10], truth[:10].astype(np.float64), rtol=1e-9, atol=1e-6)
    assert_allclose(q[10:12], 0.5, rtol=1e-9, atol=1e-10)
    assert_allclose(shell, 0.0, rtol=1e-9, atol=1e-10)

    # Part 2: true carrier_mass gating in completion_site.
    # 8 certain founders (0..7) + 4 weakly carried founders (8..11) forming a het cycle with
    # weight 0.01 across 4 samples per edge (total carrier_mass = 0.08 < _MIN_MULTIMODAL_MASS = 0.25 per founder),
    # placed alongside certain founder 0 carrying weight 0.99 -> barriers exist on 8..11 yet
    # carrier_mass < 0.25, so completion_site must NOT falsely flag multimodal!
    rows_ev2, rows_w2 = [], []
    for f in range(8):
        for _ in range(4):
            w = np.zeros(len(pairs), dtype=np.float64)
            w[pair_idx[(f, f)]] = 1.0
            rows_w2.append(w)
            rows_ev2.append(_gl_hom(int(truth[f]), guarded=guarded))
    cycle = (8, 9, 10, 11)
    for idx in range(4):
        u, v = cycle[idx], cycle[(idx + 1) % 4]
        lo, hi = (u, v) if u < v else (v, u)
        for _ in range(4):
            w = np.zeros(len(pairs), dtype=np.float64)
            w[pair_idx[(lo, hi)]] = 0.01  # 4 * 2 edges * 0.01 = 0.08 < 0.25 carrier_mass per founder
            w[pair_idx[(0, 0)]] = 0.99
            rows_w2.append(w)
            # Zero likelihood on dosage 0 forces (0, 0) (allele 0) to contribute 0 while (lo, hi) contributes 0.01*e[dosage]!
            rows_ev2.append(np.array([0.0 if guarded else 1e-6, 1.0, 0.0 if guarded else 1e-6], dtype=np.float64))

    ev2 = np.ascontiguousarray(rows_ev2, dtype=np.float64)
    w2 = np.ascontiguousarray(rows_w2, dtype=np.float64)
    *_, info2, _ = sp.completion_site(
        ev2, np.ones(len(ev2), dtype=np.bool_), w2, pairs, fixed, unknown, prior, -1.0, settings
    )
    assert info2[sp.INFO_MULTIMODAL] == 0


@pytest.mark.parametrize("guarded", [False, True])
def test_should_fix_7_site_release_marginals_sample_and_founder_permutation_invariance(guarded: bool):
    """site_release_marginals is invariant under sample-row permutations and equivariant under
    founder-row permutations for both uncarried/weak/tied sites and multimodal multi-clique sites."""
    rng = np.random.default_rng(7701 + int(guarded))
    settings = sp.settings()

    # Case 1: Multimodal two-clique K = 14 site (B-045)
    _, gl, observed, weights, cohort = _two_clique_biased_plus_het_fixture(guarded=guarded)
    k = weights.shape[1] - 1
    q0, cnt0, mass0, shell0, info0, bnd0, _ = sp.site_release_marginals(gl, observed, weights, cohort, settings)
    assert info0[sp.INFO_MULTIMODAL] == 1

    # Sample-row permutation
    s_perm = rng.permutation(len(gl))
    q_s, cnt_s, mass_s, shell_s, info_s, bnd_s, _ = sp.site_release_marginals(
        np.ascontiguousarray(gl[s_perm]),
        np.ascontiguousarray(observed[s_perm]),
        np.ascontiguousarray(weights[s_perm]),
        np.ascontiguousarray(cohort[s_perm]),
        settings,
    )
    assert info_s[sp.INFO_MULTIMODAL] == info0[sp.INFO_MULTIMODAL]
    assert_allclose(q_s, q0, rtol=1e-9, atol=1e-10)
    assert_allclose(cnt_s, cnt0, rtol=1e-9, atol=1e-10)
    assert_allclose(mass_s, mass0, rtol=1e-9, atol=1e-10)
    assert_allclose(shell_s, shell0, rtol=1e-9, atol=1e-10)
    assert_allclose(bnd_s, bnd0, rtol=1e-9, atol=1e-10)

    # Founder-row permutation (background state k stays at index k)
    f_perm = rng.permutation(k)
    s_idx = np.concatenate([f_perm, np.array([k], dtype=np.int64)])
    w_fp = np.ascontiguousarray(weights[:, s_idx, :][:, :, s_idx])
    q_f, cnt_f, mass_f, shell_f, info_f, _, _ = sp.site_release_marginals(gl, observed, w_fp, cohort, settings)
    assert info_f[sp.INFO_MULTIMODAL] == info0[sp.INFO_MULTIMODAL]
    assert_allclose(q_f, q0[f_perm], rtol=1e-9, atol=1e-10)
    assert_allclose(cnt_f, cnt0[f_perm], rtol=1e-9, atol=1e-10)
    assert_allclose(mass_f, mass0[f_perm], rtol=1e-9, atol=1e-10)
    assert_allclose(shell_f, shell0[f_perm], rtol=1e-9, atol=1e-10)

    # Case 2: Uncarried + weakly carried + tied K = 14 site (B-001)
    k2 = 14
    rows_gl, rows_w = [], []
    for f in range(8):
        for _ in range(4):
            w = np.zeros((k2 + 1, k2 + 1), dtype=np.float64)
            w[f, f] = 1.0
            rows_w.append(w)
            rows_gl.append(_gl_hom(f % 2, guarded=guarded))
    w_weak = np.zeros((k2 + 1, k2 + 1), dtype=np.float64)
    w_weak[12, 12] = 0.05
    w_weak[k2, k2] = 0.95
    rows_w.append(w_weak)
    rows_gl.append(_gl_hom(1, guarded=guarded))
    for allele in (0, 1):
        w_t = np.zeros((k2 + 1, k2 + 1), dtype=np.float64)
        w_t[13, 13] = 1.0
        rows_w.append(w_t)
        rows_gl.append(_gl_hom(allele, guarded=guarded, strength=0.98))
    gl2 = np.ascontiguousarray(rows_gl, dtype=np.float64)
    w2 = np.ascontiguousarray(rows_w, dtype=np.float64)
    obs2 = np.ones(len(gl2), dtype=np.bool_)
    coh2 = np.full((len(gl2), 2), 0.25, dtype=np.float64)
    q2, _, mass2, shell2, info2, _, _ = sp.site_release_marginals(gl2, obs2, w2, coh2, settings)
    assert info2[sp.INFO_MULTIMODAL] == 0

    s_perm2 = rng.permutation(len(gl2))
    f_perm2 = rng.permutation(k2)
    s_idx2 = np.concatenate([f_perm2, np.array([k2], dtype=np.int64)])
    q2_p, _, mass2_p, shell2_p, info2_p, _, _ = sp.site_release_marginals(
        np.ascontiguousarray(gl2[s_perm2]),
        np.ascontiguousarray(obs2[s_perm2]),
        np.ascontiguousarray(w2[s_perm2][:, s_idx2, :][:, :, s_idx2]),
        np.ascontiguousarray(coh2[s_perm2]),
        settings,
    )
    assert info2_p[sp.INFO_MULTIMODAL] == 0
    assert_allclose(q2_p, q2[f_perm2], rtol=1e-9, atol=1e-10)
    assert_allclose(mass2_p, mass2[f_perm2], rtol=1e-9, atol=1e-10)
    assert_allclose(shell2_p, shell2[f_perm2], rtol=1e-9, atol=1e-10)


def test_must_fix_2a_2b_detect_multimodal_decoupled_witness_and_support_coverage():
    """MUST-FIX #2 counterexamples 2A & 2B:
    - 2A: METHOD_CORE_BALL (radius=3) with 3 carried barrier bits + 4th bit flat at b (single[3]=0)
      but barrier-trapped at cand_b (cand_single[3]=-15) -> d_req=4 > radius=3 must flag multimodal
      and mark all 4 bits.
    - 2B (BALL): METHOD_CORE_BALL (radius=3) with 3 carried barrier bits + 4th weakly carried bit
      (mass=0.10 < 0.25) with barrier -> d_req=4 > radius=3 must flag multimodal and mark all 4 bits.
    - 2B (CUBE): METHOD_CORE_CUBE with 3 carried barrier bits inside core + 4th weakly carried bit
      (mass=0.10 < 0.25) OUTSIDE core -> req_outside_core must flag multimodal and mark all 4 bits.
    - B-001 guard: weak-only differing bits (n_carried_bar == 0) must NOT flag multimodal."""
    m = 14
    settings = sp.settings()
    b = np.zeros(m, dtype=np.int64)
    cand_b = np.zeros((1, m), dtype=np.int64)
    cand_b[0, :4] = 1
    active = np.ones(m, dtype=np.bool_)
    cand_vals = np.array([0.0], dtype=np.float64)

    # 2A: flat-at-b 4th bit in METHOD_CORE_BALL (radius=3)
    single_2a = np.full(m, -10.0, dtype=np.float64)
    single_2a[3] = 0.0  # flat at b!
    cand_single_2a = np.full((1, m), -10.0, dtype=np.float64)
    cand_single_2a[0, 3] = -15.0  # strict barrier at cand_b!
    mass_2a = np.full(m, 2.0, dtype=np.float64)
    core_all = np.arange(m, dtype=np.int64)
    flagged_2a, mm_2a = sp._detect_multimodal(
        b, single_2a, 0.0, core_all, active, mass_2a, cand_b, cand_single_2a, cand_vals, 1, sp.METHOD_CORE_BALL, 3, settings
    )
    assert flagged_2a
    assert_array_equal(mm_2a[:4], np.ones(4, dtype=np.bool_))
    assert not np.any(mm_2a[4:])

    # 2B (METHOD_CORE_BALL): weakly carried 4th bit (mass = 0.10 < 0.25) pushes d_req = 4 > radius = 3
    single_2b = np.full(m, -10.0, dtype=np.float64)
    cand_single_2b = np.full((1, m), -10.0, dtype=np.float64)
    mass_2b = np.full(m, 2.0, dtype=np.float64)
    mass_2b[3] = 0.10
    flagged_2b_ball, mm_2b_ball = sp._detect_multimodal(
        b, single_2b, 0.0, core_all, active, mass_2b, cand_b, cand_single_2b, cand_vals, 1, sp.METHOD_CORE_BALL, 3, settings
    )
    assert flagged_2b_ball
    assert_array_equal(mm_2b_ball[:4], np.ones(4, dtype=np.bool_))
    assert not np.any(mm_2b_ball[4:])

    # 2B (METHOD_CORE_CUBE): weakly carried 4th bit (mass = 0.10 < 0.25) sits OUTSIDE core = [0, 1, 2]
    core_3 = np.array([0, 1, 2], dtype=np.int64)
    single_2b_cube = np.full(m, -10.0, dtype=np.float64)
    single_2b_cube[3] = -25.0
    cand_single_2b_cube = np.full((1, m), -10.0, dtype=np.float64)
    cand_single_2b_cube[0, 3] = -25.0
    flagged_2b_cube, mm_2b_cube = sp._detect_multimodal(
        b,
        single_2b_cube,
        0.0,
        core_3,
        active,
        mass_2b,
        cand_b,
        cand_single_2b_cube,
        cand_vals,
        1,
        sp.METHOD_CORE_CUBE,
        0,
        settings,
    )
    assert flagged_2b_cube
    assert_array_equal(mm_2b_cube[:4], np.ones(4, dtype=np.bool_))
    assert not np.any(mm_2b_cube[4:])

    # B-001 preservation: when ALL differing bits are weakly carried (< 0.25), n_carried_bar == 0 -> NOT multimodal
    mass_all_weak = np.full(m, 0.10, dtype=np.float64)
    flagged_weak, mm_weak = sp._detect_multimodal(
        b,
        single_2b_cube,
        0.0,
        core_3,
        active,
        mass_all_weak,
        cand_b,
        cand_single_2b_cube,
        cand_vals,
        1,
        sp.METHOD_CORE_CUBE,
        0,
        settings,
    )
    assert not flagged_weak
    assert not np.any(mm_weak)


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_must_fix_2c_k15_swap_equivariance_weakly_carried_founder_coupled_to_multimodal_clique(
    guarded: bool, reverse: bool
):
    """MUST-FIX #2 counterexample 2C: K = 15 with biased Clique A (0..7), unbiased het Clique B (8..13),
    and weakly carried founder 14 (carrier_mass = 0.10 < 0.25) coupled to founder 8 in Clique B.
    Founder 14 must be marked in multimodal_bits -> q[14] == 0.5 and exact 0/1 REF/ALT swap equivariance."""
    truth_a, gl14, obs14, w14, coh14 = _two_clique_biased_plus_het_fixture(guarded=guarded)
    k = 15
    n14 = len(gl14)
    # Expand 14-founder weights to 15 founders (moving background from index 14 to index 15).
    w15 = np.zeros((n14 + 1, k + 1, k + 1), dtype=np.float64)
    w15[:n14, :14, :14] = w14[:, :14, :14]
    w15[:n14, :14, k] = w14[:, :14, 14]
    w15[:n14, k, :14] = w14[:, 14, :14]
    w15[:n14, k, k] = w14[:, 14, 14]
    # Add 1 weakly carried het sample coupling founder 8 (in Clique B) with founder 14 (mass = 0.10 < 0.25).
    w15[n14, 8, 14] = 0.10
    w15[n14, k, k] = 0.90
    gl15 = np.vstack([gl14, _gl_het(guarded=guarded, strength=0.99)[None, :]])
    obs15 = np.ones(n14 + 1, dtype=np.bool_)
    coh15 = np.full((n14 + 1, 2), 0.25, dtype=np.float64)

    settings = sp.settings(reverse=reverse)
    q_fwd, _, mass_fwd, shell_fwd, info_fwd, _, _ = sp.site_release_marginals(gl15, obs15, w15, coh15, settings)
    assert mass_fwd[14] < sp._MIN_MULTIMODAL_MASS
    assert info_fwd[sp.INFO_MULTIMODAL] == 1
    assert_allclose(q_fwd[:8], truth_a.astype(np.float64), rtol=1e-9, atol=1e-6)
    # Both Clique B (8..13) AND weakly carried coupled founder 14 must emit exact 0.5 and 0.0 shell!
    assert_allclose(q_fwd[8:15], 0.5, rtol=1e-9, atol=1e-10)
    assert_allclose(shell_fwd[8:15], 0.0, rtol=1e-9, atol=1e-10)

    # Exact 0/1 REF/ALT swap equivariance across all 15 founders (including founder 14!).
    gl_rev = np.ascontiguousarray(gl15[:, ::-1])
    coh_rev = np.ascontiguousarray(coh15[:, ::-1])
    q_rev, _, _, shell_rev, info_rev, _, _ = sp.site_release_marginals(gl_rev, obs15, w15, coh_rev, settings)
    assert info_rev[sp.INFO_MULTIMODAL] == 1
    assert_allclose(q_fwd, 1.0 - q_rev, rtol=1e-9, atol=1e-10)
    assert_allclose(shell_fwd, shell_rev, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_should_fix_4_weak_bridge_between_cliques_still_flags_multimodal(guarded: bool, reverse: bool):
    """SHOULD-FIX #4 counterexample: adding 1 weak bridge sample (7, 8) with e=[0.30, 0.40, 0.30]
    (|Hessian| ~ 0.58 nats, between 0.05 and 1.5) between biased Clique A (0..7) and unbiased het
    Clique B (8..13) must NOT merge away Step B; INFO_MULTIMODAL == 1 and q[8:14] == 0.5."""
    truth_a, gl0, _, w0, _ = _two_clique_biased_plus_het_fixture(guarded=guarded)
    k = w0.shape[1] - 1
    w_bridge = np.zeros((1, k + 1, k + 1), dtype=np.float64)
    w_bridge[0, 7, 8] = 1.0
    gl = np.ascontiguousarray(np.vstack([gl0, np.array([[0.30, 0.40, 0.30]], dtype=np.float64)]))
    weights = np.ascontiguousarray(np.concatenate([w0, w_bridge], axis=0))
    observed = np.ones(len(gl), dtype=np.bool_)
    cohort = np.full((len(gl), 2), 0.25, dtype=np.float64)
    settings = sp.settings(reverse=reverse)

    q_fwd, _, _, shell_fwd, info_fwd, _, _ = sp.site_release_marginals(gl, observed, weights, cohort, settings)
    assert info_fwd[sp.INFO_MULTIMODAL] == 1
    assert_allclose(q_fwd[8:14], 0.5, rtol=1e-9, atol=1e-10)
    assert_allclose(shell_fwd[8:14], 0.0, rtol=1e-9, atol=1e-10)
    assert_allclose(q_fwd[:8], truth_a.astype(np.float64), rtol=1e-9, atol=1e-6)

    gl_rev = np.ascontiguousarray(gl[:, ::-1])
    coh_rev = np.ascontiguousarray(cohort[:, ::-1])
    q_rev, _, _, shell_rev, info_rev, _, _ = sp.site_release_marginals(gl_rev, observed, weights, coh_rev, settings)
    assert info_rev[sp.INFO_MULTIMODAL] == 1
    assert_allclose(q_fwd, 1.0 - q_rev, rtol=1e-9, atol=1e-10)
    assert_allclose(shell_fwd, shell_rev, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("guarded", [False, True])
def test_should_fix_4_full_active_complement_tested_when_other_converged_to_b(guarded: bool):
    """SHOULD-FIX #4 part 2: on a single strongly connected component (sz == n_active), when BOTH
    start and 1 - start ascend into the exact same mode b (so cand_b[0] == b), Step B must still
    test 1 - b instead of skipping sz == n_active, catching the true complement basin."""
    k = 12
    rows_gl, rows_w = [], []
    # Single strong 12-founder het cycle; edge (0, 1) has 5 samples (others have 4) and founder 0 has
    # a slight +0.54-nat bias toward 0. From start=[0]*12, bit 1 flips first -> b=[0,1,0,1,...]; from
    # 1 - start=[1]*12, bit 0 flips first -> SAME b=[0,1,0,1,...]! Only Step B testing 1 - b finds
    # the competing basin [1,0,1,0,...] (0.54 nats worse << mm_nats = 6.91).
    for i in range(k):
        j = (i + 1) % k
        reps = 5 if i == 0 else 4
        for _ in range(reps):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[i, j] = 1.0
            rows_w.append(w)
            rows_gl.append(_gl_het(guarded=guarded, strength=0.99))
    w0 = np.zeros((k + 1, k + 1), dtype=np.float64)
    w0[0, 0] = 1.0
    rows_w.append(w0)
    rows_gl.append(np.array([0.60, 0.05, 0.35], dtype=np.float64))

    gl = np.ascontiguousarray(rows_gl, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    observed = np.ones(len(gl), dtype=np.bool_)
    cohort = np.full((len(gl), 2), 0.25, dtype=np.float64)
    settings = sp.settings().copy()
    settings[sp.SETTING_BP_ITERATIONS] = 0.0  # start = [0]*12, 1 - start = [1]*12

    constants, unaries, couplings, use, _, mass, _ = sp._feedback_quadratics(
        gl, observed, weights, cohort, settings[sp.SETTING_HALF_BAND]
    )
    prior = np.zeros(k, dtype=np.float64)
    if guarded:
        c0, u_pos, p_pos, scales = sp._feedback_positive_terms(gl, observed, weights, cohort)
        b_s = sp._ascended_guarded(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, np.zeros(k, np.int64), settings
        )[0]
        b_c = sp._ascended_guarded(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, np.ones(k, np.int64), settings
        )[0]
        assert_array_equal(b_s, b_c)
        _, _, _, _, _, _, _, _, _, info, _, mm_bits = sp._compact_core_support_guarded(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, mass, settings, True
        )
    else:
        b_s = sp._ascended(constants, unaries, couplings, use, prior, np.zeros(k, np.int64), settings)[0]
        b_c = sp._ascended(constants, unaries, couplings, use, prior, np.ones(k, np.int64), settings)[0]
        assert_array_equal(b_s, b_c)
        _, _, _, _, _, _, _, _, _, info, _, mm_bits = sp._compact_core_support(
            constants, unaries, couplings, use, prior, mass, settings, True
        )
    assert info[sp.INFO_MULTIMODAL] == 1
    assert np.all(mm_bits)


@pytest.mark.parametrize("guarded", [False, True])
def test_should_fix_5_ball_recentre_retains_pre_recentre_optimum_for_multimodal_check(guarded: bool):
    """SHOULD-FIX #5: when _core_ball* recentres from local trap b_0 to b_1 with val(b_1) - val(b_0)
    < mm_nats and Step C core refresh removes a required differing bit (founder 6) from core,
    retaining (b_0, single_0, value_0) in cand_b causes Step D to detect INFO_MULTIMODAL == 1."""
    k = 12
    rows_gl, rows_w = [], []
    same_gl = np.array([1.0, 0.04, 1.0], dtype=np.float64)

    # Triplet 1 (0, 1, 2): strongly favors [0, 0, 0] (+15.6 nats -> 1 - start stays trapped at T1=[1,1,1], far worse)
    for u, v in ((0, 1), (1, 2), (0, 2)):
        for _ in range(2):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[u, v] = 1.0
            rows_w.append(w)
            rows_gl.append(same_gl.copy())
    for f in (0, 1, 2):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[f, f] = 1.0
        rows_w.append(w)
        rows_gl.append(np.array([0.994, 0.0005, 0.0055], dtype=np.float64))

    # Triplet 2 (3, 4, 5): gentle bias toward [1, 1, 1] (+1.62 nats) so val(b_1) - val(b_0) ~ +2.69 < mm_nats (6.91)!
    for u, v in ((3, 4), (4, 5), (3, 5)):
        for _ in range(2):
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[u, v] = 1.0
            rows_w.append(w)
            rows_gl.append(same_gl.copy())
    for f in (3, 4, 5):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[f, f] = 1.0
        rows_w.append(w)
        rows_gl.append(np.array([0.35, 0.05, 0.60], dtype=np.float64))

    # Strong bridge (2, 3): 2 samples of [0.25, 0.50, 0.25] (|Hessian| ~ 2.77 > 1.5 -> single strong component).
    for _ in range(2):
        w_bridge = np.zeros((k + 1, k + 1), dtype=np.float64)
        w_bridge[2, 3] = 1.0
        rows_w.append(w_bridge)
        rows_gl.append(np.array([0.25, 0.50, 0.25], dtype=np.float64))

    # Founder 6: slight hom bias toward 1 (+0.32 nats) so b_0[6] = 1 (single_0[6] = -0.32 < -imp), while
    # founders 6..11 are coupled to (3, 4) with e = [1.0, 1.0, tiny]:
    # - at b_0 (T2=000): all 6..11 are in initial core (c=12 -> METHOD_CORE_BALL, radius=4).
    # - _core_ball* recentres via 4-flip {3, 4, 5, 6} to b_1 (T2=111, b[6]=0), gaining ~+2.69 nats (< mm_nats!).
    # - core refresh at b_1 makes 6..11 CERTAIN (single_1 < -27), shrinking core to [0..5] (METHOD_CORE_CUBE).
    # - b_0 differs from b_1 at bit 6 (outside refreshed core!) -> retained b_0 triggers INFO_MULTIMODAL == 1!
    w6 = np.zeros((k + 1, k + 1), dtype=np.float64)
    w6[6, 6] = 1.0
    rows_w.append(w6)
    rows_gl.append(np.array([0.40, 0.05, 0.55], dtype=np.float64))

    tiny_val = 1e-18 if guarded else 1e-4
    cond_gl = np.array([1.0, 1.0, tiny_val], dtype=np.float64)
    for f in range(6, 12):
        for anchor in (3, 4):
            for _ in range(3):
                w = np.zeros((k + 1, k + 1), dtype=np.float64)
                w[anchor, f] = 1.0
                rows_w.append(w)
                rows_gl.append(cond_gl.copy())

    gl = np.ascontiguousarray(rows_gl, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    observed = np.ones(len(gl), dtype=np.bool_)
    cohort = np.full((len(gl), 2), 0.25, dtype=np.float64)
    settings = sp.settings().copy()
    settings[sp.SETTING_BP_ITERATIONS] = 0.0

    q, _, _, _, info, _, _ = sp.site_release_marginals(gl, observed, weights, cohort, settings)
    assert info[sp.INFO_RECENTRES] >= 1
    assert info[sp.INFO_METHOD] == sp.METHOD_CORE_CUBE
    assert info[sp.INFO_CORE] <= 6
    assert info[sp.INFO_MULTIMODAL] == 1
    # Bits 3, 4, 5, 6 differ between b_0 and b_1 with barriers -> symmetrized to 0.5!
    assert_allclose(q[3:7], 0.5, rtol=1e-9, atol=1e-10)


def test_should_fix_6_cavity_log_fallback_zero_mass_on_unreachable_background():
    """SHOULD-FIX #6 counterexample: N=2, B=3, S=4, background_mass=0.0 where bin 1 has -inf on
    all reachable states [:3, :3] and 0.0 on unreachable background (3, 3), plus the lse_w=-inf
    disjoint-support zero-distance fallback. Unreachable state 3 must receive EXACT 0.0 cavity mass."""
    # Case 1: 5R-1 exact counterexample (positive genetic distances, bin 1 -inf on reachable [:3, :3] and 0.0 on (3, 3))
    n, bins, s = 2, 3, 4
    w = np.full((n, bins, s, s), -10.0, dtype=np.float64)
    w[:, 0, 0, 0] = 0.0
    w[:, 2, 1, 1] = 0.0
    w[:, 1, :3, :3] = -np.inf
    w[:, 1, 3, 3] = 0.0
    intervals = np.array([0.01, 0.01], dtype=np.float64)

    slots = cavity._carrier_weights_lanes(w, intervals, 2.0, 0.0, 0.01, 2)
    assert np.all(np.isfinite(w))
    assert np.all(w[:, :, 3, :] == 0.0)
    assert np.all(w[:, :, :, 3] == 0.0)
    assert_allclose(w.sum(axis=(2, 3)), 1.0, rtol=1e-9, atol=1e-10)
    assert_array_equal(slots, np.zeros((n, bins), dtype=np.int8))

    # Case 2: Force lse_w = -inf fallback (u = 0.0 between bins, bin 0 only (0,0), bin 2 only (1,1)):
    # at bin 1, predicted[1] has support {(0,0)} and log_beta has support {(1,1)} -> lse_w = -inf,
    # must fall back to pi[i] * pi[j] (1/9 on [:3, :3], EXACT 0.0 on unreachable state 3!).
    w2 = np.full((n, bins, s, s), -np.inf, dtype=np.float64)
    w2[:, 0, 0, 0] = 0.0
    w2[:, 1, 3, 3] = 0.0
    w2[:, 2, 1, 1] = 0.0
    zero_iv = np.array([0.0, 0.0], dtype=np.float64)
    slots2 = cavity._carrier_weights_lanes(w2, zero_iv, 2.0, 0.0, 0.01, 2)
    assert np.all(np.isfinite(w2))
    assert np.all(w2[:, :, 3, :] == 0.0)
    assert np.all(w2[:, :, :, 3] == 0.0)
    assert_allclose(w2[:, 1, :3, :3], 1.0 / 9.0, rtol=1e-9, atol=1e-10)
    assert_allclose(w2.sum(axis=(2, 3)), 1.0, rtol=1e-9, atol=1e-10)
    assert_array_equal(slots2, np.zeros((n, bins), dtype=np.int8))


# ---------------------------------------------------------------------------
# Zero undeclared Numba overloads across all alleles kernels
# ---------------------------------------------------------------------------


def test_w5_zero_undeclared_numba_overloads_in_alleles_modules():
    target_modules = {sp.__name__, polynomials.__name__, cavity.__name__}
    audited = 0
    undeclared = []
    for decl in declarations():
        if decl.module not in target_modules:
            continue
        audited += 1
        declared_sigs = set(decl.overloads)
        for sig in decl.dispatcher.signatures:
            if sig not in declared_sigs:
                undeclared.append((decl.module, decl.function, sig))
    assert audited > 0
    assert not undeclared, f"undeclared Numba signatures compiled at runtime: {undeclared}"
