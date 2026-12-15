"""M-B07 (Release 4.45.0): profile-Hessian gate of the per-sample read-model effect variances.

``fit._profile_effect_variances`` replaces the 4.44 full 4x4 Hessian gate that discarded both
(error_logit, balance_logit) variances whenever any genotype class was absent from a sample. Covers
(W0-P5 Part A): agreement with the full inverse on interior fits, RIL (p1 = 0) error recovery,
backcross REF/ALT symmetry (p2 = 0 vs p0 = 0 rank-1 nuisance null space), clean libraries on the
lower error bound kept with their large variance, and rejection of an indefinite nuisance block.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import logit

from haplotype_reconstruction.science.evidence.read_model import calibrate as calibration
from haplotype_reconstruction.science.evidence.read_model import fit
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters

pytestmark = pytest.mark.method_unit("ec19")

_BOUNDS = [fit._ERROR_LOGIT_BOUNDS, fit._BALANCE_LOGIT_BOUNDS, fit._MIXING_BOUNDS, fit._MIXING_BOUNDS]
_N_SITES = 4000


def _cohort(seed, probabilities, depth, error, balance):
    """int32[N, L, 2] (REF, ALT) counts: per-sample genotype probabilities, Poisson depth, binomial reads."""
    rng = np.random.default_rng(seed)
    n = len(error)
    counts = np.zeros((n, _N_SITES, 2), dtype=np.int32)
    for s in range(n):
        genotype = rng.choice(3, size=_N_SITES, p=probabilities[s])
        total = rng.poisson(depth, size=_N_SITES)
        alt = rng.binomial(total, np.choose(genotype, (error[s], balance[s], 1.0 - error[s])))
        counts[s, :, 0] = total - alt
        counts[s, :, 1] = alt
    return counts


def _pooled(counts):
    """(training histograms, depth, alt, shared fit, pooled fit) of one cohort."""
    positions = np.arange(1, counts.shape[1] + 1, dtype=np.int64) * 1000
    config = ReadModelParameters()
    hist, _, depth, alt, _, _ = calibration.histograms(counts, positions, config)
    shared = fit.fit_shared(hist, depth, alt, config)
    return hist, depth, alt, shared, fit.fit_pooled_samples(hist, depth, alt, shared)


def _full_hessian(vector, counts, depth, alt):
    """The 4.44 observed 4x4 Hessian over (error_logit, balance_logit, mixing 0, mixing 1)."""
    zeros = np.zeros(2)
    hessian = np.empty((4, 4))
    for column in range(4):
        upper, lower = vector.copy(), vector.copy()
        upper[column] += fit._HESSIAN_STEP
        lower[column] -= fit._HESSIAN_STEP
        gu = fit._objective(upper[None], 0.0, counts[None], depth, alt, zeros, zeros)[1][0, :4]
        gl = fit._objective(lower[None], 0.0, counts[None], depth, alt, zeros, zeros)[1][0, :4]
        hessian[:, column] = (gu - gl) / (2 * fit._HESSIAN_STEP) * counts.sum()
    return (hessian + hessian.T) / 2


@pytest.fixture(scope="module")
def f2_cohort():
    error = np.geomspace(0.004, 0.02, 12)
    return _pooled(_cohort(11, [[0.25, 0.5, 0.25]] * 12, 6.0, error, np.full(12, 0.5)))


def test_profile_effect_variances_matches_full_rank_inverse(f2_cohort):
    hist, depth, alt, shared, _ = f2_cohort
    for sample in range(len(hist)):
        vector, variances, _, _ = fit._fit_sample((sample, hist[sample]), depth, alt, shared)
        hessian = _full_hessian(vector, hist[sample], depth, alt)
        assert np.linalg.eigvalsh(hessian).min() > fit._HESSIAN_EIGENVALUE_FLOOR
        # Schur complement and full inverse are the same algebra in another evaluation order; the gap is
        # conditioning-amplified rounding (measured <= 1e-10 relative), far below the variances' meaning.
        assert_allclose(variances, np.diag(np.linalg.inv(hessian))[:2], rtol=1e-7, atol=1e-10)


def test_profile_effect_variances_ril_recovers_error_leaves_balance_inf():
    n = 24
    error = np.geomspace(0.001, 0.05, n)
    hist, depth, alt, shared, pooled = _pooled(_cohort(42, [[0.5, 0.0, 0.5]] * n, 6.0, error, np.full(n, 0.5)))
    variances = np.array([fit._fit_sample((s, hist[s]), depth, alt, shared)[1] for s in range(n)])
    # Inbred lines have no heterozygote mass: the error is identified in every sample, the balance mostly not.
    assert np.all(np.isfinite(variances[:, 0]))
    assert int(np.isinf(variances[:, 1]).sum()) > n // 2
    assert pooled.details.identifiable_sample_effects[0] == n
    # The 4.44 gate kept 3 of 24 samples and put the pooled mean at -4.05 (truth -4.94).
    assert abs(pooled.details.hyper_mean[0] - np.mean(logit(error))) < 0.1


def test_profile_effect_variances_backcross_ref_alt_symmetry():
    n = 20
    error = np.geomspace(0.002, 0.04, n)
    balance = np.linspace(0.45, 0.55, n)
    counts = _cohort(7, [[0.5, 0.5, 0.0]] * n, 6.0, error, balance)
    _, _, _, _, ref_het = _pooled(counts)
    _, _, _, _, het_alt = _pooled(np.ascontiguousarray(counts[..., ::-1]))
    # p2 = 0 leaves the (m0 + m1) nuisance direction unidentified; p0 = 0 is its REF/ALT mirror.
    assert ref_het.details.identifiable_sample_effects == (n, n)
    assert het_alt.details.identifiable_sample_effects == (n, n)
    # The two codings are fitted from different optimizer starts (measured differences <= 7e-5), so the
    # pooled moments agree to an optimisation tolerance far below their sampling error (~0.2).
    assert_allclose(het_alt.details.hyper_mean, ref_het.details.hyper_mean * [1.0, -1.0], rtol=0, atol=1e-3)
    assert_allclose(het_alt.details.hyper_variance, ref_het.details.hyper_variance, rtol=0, atol=1e-3)


def test_profile_effect_variances_preserves_boundary_clean_libraries():
    error = np.concatenate([np.zeros(4), np.full(16, 0.01)])
    probabilities = [[0.5, 0.0, 0.5]] * 4 + [[0.25, 0.5, 0.25]] * 16
    hist, depth, alt, shared, pooled = _pooled(_cohort(5, probabilities, 6.0, error, np.full(20, 0.5)))
    fits = [fit._fit_sample((s, hist[s]), depth, alt, shared) for s in range(20)]
    vectors = np.array([f[0] for f in fits])
    variances = np.array([f[1] for f in fits])
    # Error-free inbred libraries sit at the lower error bound with a finite, large variance (not censored).
    assert np.all(vectors[:4, 0] <= fit._ERROR_LOGIT_BOUNDS[0] + 1.0)
    assert np.all(np.isfinite(variances[:4, 0])) and np.all(variances[:4, 0] > 1.0)
    assert pooled.details.identifiable_sample_effects[0] == 20
    # Their large variances carry negligible weight: the pooled mean stays at the noisy libraries' truth.
    assert abs(pooled.details.hyper_mean[0] - logit(0.01)) < 0.1


def test_profile_effect_variances_rejects_indefinite_nuisance(f2_cohort):
    hist, depth, alt, shared, _ = f2_cohort
    vector = fit._fit_sample((0, hist[0]), depth, alt, shared)[0].copy()
    # A prior concentrated on hom-ALT (m0 = m1 = -8) against F2 data: the posterior genotype covariance
    # exceeds the prior's, so the nuisance curvature is negative (a saddle, not a zero mode).
    vector[2:] = -8.0
    nuisance = _full_hessian(vector, hist[0], depth, alt)[2:, 2:]
    evals = np.linalg.eigvalsh(nuisance)
    assert evals.min() < -fit._HESSIAN_EIGENVALUE_FLOOR * max(1.0, evals.max())
    variances = fit._profile_effect_variances(vector, hist[0][None], depth, alt, _BOUNDS)
    assert np.all(np.isinf(variances))


def test_adv2_f1_f2_100pct_het_and_ref_alt_swap_symmetry():
    """ADV-2 F1/F2: 100%-het F1 cohorts never collapse to e=0.5 or abort with SharedStationarityError;
    fit_shared and _fit_sample/_profile_effect_variances are REF/ALT-swap symmetric on boundary cohorts."""
    from scipy.special import expit

    def _make_hist(probs_g, err, q, rng):
        depth_dist = {4: 0.25, 8: 0.25, 12: 0.25, 20: 0.25}
        depths, alts, counts = [], [], []
        for d, w in depth_dist.items():
            n_d = max(1, int(round(10_000 * w)))
            gs = rng.choice(3, size=n_d, p=probs_g)
            ps = np.where(gs == 0, err, np.where(gs == 1, q, 1.0 - err))
            a = rng.binomial(d, ps)
            bc = np.bincount(a, minlength=d + 1)
            for k_a in range(d + 1):
                depths.append(d)
                alts.append(k_a)
                counts.append(bc[k_a])
        return np.asarray(counts, dtype=np.float64), np.asarray(depths, dtype=np.int64), np.asarray(alts, dtype=np.int64)

    def _swap_hist(counts, depth, alt):
        idx = {(int(d), int(a)): i for i, (d, a) in enumerate(zip(depth, alt, strict=True))}
        return np.asarray([counts[idx[(int(d), int(d - a))]] for d, a in zip(depth, alt, strict=True)], dtype=np.float64)

    cfg = ReadModelParameters()
    # F1: 100%-het F1 cohort across multiple seeds succeeds cleanly without collapsing to e=0.50.
    for seed in (42, 43, 44):
        c_het, depth, alt = _make_hist((0.0, 1.0, 0.0), 0.015, 0.48, np.random.default_rng(seed))
        h_het = np.vstack([c_het * (0.8 + 0.1 * k) for k in range(4)])
        sh = fit.fit_shared(h_het, depth, alt, cfg)
        err_est, het_est = sh.error_and_heterozygote()
        assert sh.success
        assert_allclose(err_est[0], cfg.fixed_error, rtol=1e-9, atol=1e-10)
        assert abs(float(het_est[0]) - 0.48) < 0.01

    # F2a: pure_hom_ref <-> pure_hom_alt in fit_shared both succeed with identical e and neutral balance.
    c_h0, depth, alt = _make_hist((1.0, 0.0, 0.0), 0.015, 0.50, np.random.default_rng(7))
    c_h2 = _swap_hist(c_h0, depth, alt)
    h_h0 = np.vstack([c_h0 * (0.8 + 0.1 * k) for k in range(4)])
    h_h2 = np.vstack([c_h2 * (0.8 + 0.1 * k) for k in range(4)])
    sh0 = fit.fit_shared(h_h0, depth, alt, cfg)
    sh2 = fit.fit_shared(h_h2, depth, alt, cfg)
    assert_allclose(expit(sh0.error_logit), expit(sh2.error_logit), rtol=1e-7, atol=1e-8)
    assert_allclose(sh0.balance_logit, -sh2.balance_logit, rtol=1e-7, atol=1e-8)

    # F2b: _fit_sample + _profile_effect_variances mirror symmetry on pure-hom and 100%-het samples.
    sh_fix = fit.fixed_model(0.02, 4)
    v_ref, var_ref, _, pol_ref = fit._fit_sample((0, c_h0), depth, alt, sh_fix)
    v_alt, var_alt, _, pol_alt = fit._fit_sample((0, c_h2), depth, alt, sh_fix)
    assert pol_ref == pol_alt is True
    assert_allclose(var_ref, var_alt, rtol=1e-6, atol=1e-8)
    assert_allclose(v_ref[0], v_alt[0], rtol=1e-6, atol=1e-8)

    c_het50, _, _ = _make_hist((0.0, 1.0, 0.0), 0.015, 0.50, np.random.default_rng(42))
    c_het50_sw = _swap_hist(c_het50, depth, alt)
    _, vh1, _, ph1 = fit._fit_sample((0, c_het50), depth, alt, sh_fix)
    _, vh2, _, ph2 = fit._fit_sample((0, c_het50_sw), depth, alt, sh_fix)
    assert ph1 == ph2 is True
    assert_allclose(vh1, vh2, rtol=1e-6, atol=1e-8)


def test_t2_1_low_coverage_f2_and_ril_keep_3_component_fit_without_bic_override():
    """T2-1: fit_shared and calibrate never override converged interior 3-component fits on low-coverage
    multi-sample F2/RIL cohorts with a pure-homozygote boundary fit, and choose between boundary models
    by exact log-likelihood rather than unconditional pure-hom priority."""
    cfg = ReadModelParameters()

    def _sim_contig(
        seed: int,
        n_samples: int,
        n_sites: int,
        geno_probs,
        e_true: float,
        q_true: float,
        mean_depth: float,
    ):
        rng = np.random.default_rng(seed)
        counts = np.zeros((n_samples, n_sites, 2), dtype=np.int32)
        for s in range(n_samples):
            d = rng.poisson(mean_depth, size=n_sites)
            g = rng.choice(3, size=n_sites, p=geno_probs)
            p = np.where(g == 0, e_true, np.where(g == 1, q_true, 1.0 - e_true))
            a = rng.binomial(d, p)
            counts[s, :, 0] = d - a
            counts[s, :, 1] = a
        positions = np.arange(n_sites, dtype=np.int64) * 5000 + 1000
        return counts, positions

    # High-N low-coverage F2 (N=200, 1.0x): fit_shared must retain the converged 3-component optimum.
    counts_f2, pos_f2 = _sim_contig(42, 200, 2000, (0.25, 0.50, 0.25), 0.01, 0.50, 1.0)
    hist_f2, _, depth_f2, alt_f2, _, _ = calibration.histograms(counts_f2, pos_f2, cfg)
    sh_f2 = fit.fit_shared(hist_f2, depth_f2, alt_f2, cfg)
    assert sh_f2.details.message == "shared-binomial EM with stationary polish"
    e_f2, _ = sh_f2.error_and_heterozygote()
    assert 0.005 <= float(np.median(e_f2)) <= 0.02

    # End-to-end calibrate() on low-het RIL (10% het, 2.0x, N=100): recovers true e ~ 0.01 cleanly.
    counts_ril, pos_ril = _sim_contig(42, 100, 800, (0.45, 0.10, 0.45), 0.01, 0.50, 2.0)
    chosen, dec = calibration.calibrate(counts_ril, pos_ril, cfg)
    assert chosen is not None
    assert dec.candidates[fit.BINOMIAL].details.message == "shared-binomial EM with stationary polish"
    e_ril, _ = chosen.error_and_heterozygote()
    assert 0.005 <= float(np.median(e_ril)) <= 0.02

    # Boundary tie-break selects exact higher log-likelihood (not unconditional if pure-hom elif pure-het).
    depth = np.array([4, 4, 4, 4, 4], dtype=np.int64)
    alt = np.arange(5, dtype=np.int64)
    hist_het = np.array([[62.5, 250.0, 375.0, 250.0, 62.5]] * 4, dtype=np.float64)
    sel_het = fit._select_boundary_fit(hist_het, depth, alt, cfg)
    assert sel_het is not None and "pure-heterozygote" in sel_het[2]


def test_t2_3_objective_sym_readonly_inputs_compile_zero_undeclared_overloads():
    """T2-3: _objective_sym copies read-only C/F-contiguous arrays so Numba never compiles undeclared
    readonly=True overloads on sample_objective_sym or samples_objective_sym_{serial,parallel}."""
    from haplotype_reconstruction.core.kernels import declarations

    depth = np.array([2, 2, 2], dtype=np.int64)
    alt = np.array([0, 1, 2], dtype=np.int64)
    mean = np.zeros(2, dtype=np.float64)
    var = np.zeros(2, dtype=np.float64)
    depth.flags.writeable = False
    alt.flags.writeable = False
    mean.flags.writeable = False
    var.flags.writeable = False

    for n in (1, 3):
        loc_rw = np.zeros((n, 4), dtype=np.float64)
        hist_rw = np.ones((n, 3), dtype=np.float64)
        val_rw, grad_rw = fit._objective_sym(loc_rw, 0.0, hist_rw, depth, alt, mean, var)

        loc_ro = loc_rw.copy()
        loc_ro.flags.writeable = False
        for hist_ro in (hist_rw.copy(), np.asfortranarray(hist_rw)):
            hist_ro.flags.writeable = False
            val_ro, grad_ro = fit._objective_sym(loc_ro, 0.0, hist_ro, depth, alt, mean, var)
            # Identical computation on copied writable buffers; tolerance covers harmless reduction rounding.
            assert_allclose(val_ro, val_rw, rtol=1e-9, atol=1e-10)
            assert_allclose(grad_ro, grad_rw, rtol=1e-9, atol=1e-10)

    target_mod = "haplotype_reconstruction.science.evidence.read_model.emission"
    for decl in declarations():
        if decl.module == target_mod and "sym" in decl.function:
            undeclared = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert undeclared == set(), f"{decl.function} compiled undeclared overloads: {undeclared}"


def test_t2_4_held_boundary_drift_and_profile_variances_exact_ref_alt_symmetry():
    """T2-4: _held and _profile_effect_variances snap 1-ULP sym->mixing->sym roundtrip drift at
    u_het = +25.0, u_skew = +-25.0 (and _polish converges at exact zero-gradient positive-definite minima)."""
    import math

    depth = np.full(9, 8, dtype=np.int64)
    alt = np.arange(9, dtype=np.int64)
    hist_a = np.array([[1000.0 * math.comb(8, k) * (0.5**8) for k in range(9)]], dtype=np.float64)
    hist_b = hist_a[:, ::-1].copy()
    lb = np.array([b[0] for b in _BOUNDS], dtype=np.float64)
    ub = np.array([b[1] for b in _BOUNDS], dtype=np.float64)

    for u_skew in (25.0, 22.0, 10.25):
        m0_a, m1_a = fit._sym_to_mixing(25.0, u_skew)
        m0_b, m1_b = fit._sym_to_mixing(25.0, -u_skew)
        v_a = np.array([-4.0, 0.0, float(m0_a), float(m1_a)], dtype=np.float64)
        v_b = np.array([-4.0, 0.0, float(m0_b), float(m1_b)], dtype=np.float64)
        uh_a, us_a = fit._mixing_to_sym(v_a[2], v_a[3])
        uh_b, us_b = fit._mixing_to_sym(v_b[2], v_b[3])
        sym_a = np.array([v_a[0], v_a[1], float(uh_a), float(us_a)], dtype=np.float64)
        sym_b = np.array([v_b[0], v_b[1], float(uh_b), float(us_b)], dtype=np.float64)
        ga = fit._objective_sym(sym_a[None], 0.0, hist_a, depth, alt, np.zeros(2), np.zeros(2))[1][0, :4]
        gb = fit._objective_sym(sym_b[None], 0.0, hist_b, depth, alt, np.zeros(2), np.zeros(2))[1][0, :4]
        ha = fit._held(sym_a, ga, lb, ub)
        hb = fit._held(sym_b, gb, lb, ub)
        assert np.array_equal(ha, hb)
        assert ha.tolist() == [False, False, True, False]

        va = fit._profile_effect_variances(v_a, hist_a, depth, alt, _BOUNDS)
        vb = fit._profile_effect_variances(v_b, hist_b, depth, alt, _BOUNDS)
        assert np.array_equal(np.isfinite(va), np.isfinite(vb))
        # Finite balance variance agrees across mirrored orientations well below any sampling scale.
        assert_allclose(va[1], vb[1], rtol=1e-9, atol=1e-10)
        va_direct = fit._profile_effect_variances(
            v_a, hist_a, depth, alt, _BOUNDS, sym_vector=np.array([-4.0, 0.0, 25.0, u_skew])
        )
        assert_allclose(va_direct[1], vb[1], rtol=1e-9, atol=1e-10)

    # Exact zero-gradient positive-definite optimum converges cleanly in _polish without non-descent failure.
    x_opt, iters, conv = fit._polish(
        lambda x: (float(x[0] ** 2), np.array([2.0 * x[0]])),
        np.array([0.0]),
        np.array([-5.0]),
        np.array([5.0]),
    )
    assert conv is True and iters == 0 and abs(float(x_opt[0])) == 0.0  # exact zero input unchanged
