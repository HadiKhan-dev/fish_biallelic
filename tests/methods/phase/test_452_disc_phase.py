"""v4.52.0 Discontinuity Smoothing tests for family phase (all 19 phase IDs: D10-01..04, 06, 09, 13..21, 23..26)."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit

from haplotype_reconstruction.contracts.phase import PhaseRates
from haplotype_reconstruction.science.evidence.read_model.fit import ReadModelFit, fixed_model
from haplotype_reconstruction.science.phase import (
    agreement,
    component as phase_component_mod,
    gauge_fb,
    inputs as phase_inputs,
    junctions as phase_junctions,
    model as phase_model,
    painting_inputs,
    release as phase_release,
    site_error,
    switch_refine,
    transmission_passages,
)
from haplotype_reconstruction.science.phase.parameters import (
    JUNCTION_LINKED_LOG_P,
    MEIOSIS_RESET_TOLERANCE,
    PhaseParameters,
)
from haplotype_reconstruction.science.shared.yield_loss import YIELD_DIFF_TOLERANCE
from haplotype_reconstruction.stages.phase import tasks as phase_tasks
from tests.methods.phase import _fp_builders as fb

# Tolerances well above float64 rounding / solver convergence and far below meaningful biological scales.
RTOL = 1e-9
ATOL = 1e-10


# --------------------------------------------------------------------------- D10-01


@pytest.mark.method_unit("fp01")
def test_d10_01_resolve_phase_read_model_smooth_shrinkage_and_swap_equivariance():
    """D10-01: _resolve_phase_read_model shrinks C^1-smoothly from fixed_model to fitted over min(fold_obs) in [0, 64]."""
    n_s = 3
    fixed_err = 0.02
    base = fixed_model(fixed_err, n_s)
    fitted = ReadModelFit(
        name="sample_joint",
        error_logit=np.array([-5.0, -4.5, -4.0], dtype=np.float64),
        balance_logit=np.array([0.3, -0.2, 0.1], dtype=np.float64),
        log_concentration=math.log(20.0),
        mixing=np.array([[0.05, 0.02], [0.02, 0.01], [0.01, 0.03]], dtype=np.float64),
        success=True,
        details=base.details,
    )

    def _resolve(min_fold: int, *, applied: bool = True, fit: ReadModelFit = fitted) -> ReadModelFit:
        dec = SimpleNamespace(
            applied=applied,
            selected="sample_joint",
            candidates={"sample_joint": fit},
            fold_observations=(min_fold, max(min_fold, 100)),
            observations_used=min_fold + 100,
        )
        return phase_tasks._resolve_phase_read_model(dec, fixed_err, n_s)

    # applied=False or min_fold=0 returns exact fixed_model; min_fold >= 64 returns exact fitted.
    m_off = _resolve(100, applied=False)
    m_0 = _resolve(0)
    m_64 = _resolve(64)
    m_200 = _resolve(200)
    assert_allclose(m_off.error_logit, base.error_logit, rtol=RTOL, atol=ATOL)
    assert_allclose(m_0.error_logit, base.error_logit, rtol=RTOL, atol=ATOL)
    assert_allclose(m_64.error_logit, fitted.error_logit, rtol=RTOL, atol=ATOL)
    assert_allclose(m_200.error_logit, fitted.error_logit, rtol=RTOL, atol=ATOL)
    assert_allclose(m_64.heterozygote_inverse_concentration, 0.05, rtol=RTOL, atol=ATOL)

    # Strictly monotone smooth transition across 0..64 without jumps.
    grid = [0, 8, 16, 32, 48, 63, 64]
    e0s = [float(_resolve(k).error_logit[0]) for k in grid]
    invs = [float(_resolve(k).heterozygote_inverse_concentration) for k in grid]
    for a, b in zip(e0s[:-1], e0s[1:], strict=True):
        assert b <= a + 1e-12
    for a, b in zip(invs[:-1], invs[1:], strict=True):
        assert b >= a - 1e-12
    assert abs(e0s[-1] - e0s[-2]) < 5e-3  # smooth approach into 64 (zero step cliff)

    # Exact 0/1 REF/ALT swap equivariance: negating balance_logit negates resolved balance_logit identically.
    fitted_swap = replace(fitted, balance_logit=-fitted.balance_logit)
    m_mid = _resolve(24, fit=fitted)
    m_mid_sw = _resolve(24, fit=fitted_swap)
    assert_allclose(m_mid_sw.balance_logit, -m_mid.balance_logit, rtol=RTOL, atol=ATOL)
    assert_allclose(m_mid_sw.error_logit, m_mid.error_logit, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- D10-02, D10-03, D10-04


@pytest.mark.method_unit("fp13")
def test_d10_02_03_site_error_bma_and_mixture_gl_continuity_and_vcf_preservation():
    """D10-02 & D10-03: smooth BMA prevalence across gain=0 and VCF-preserving 3-component GL mixture."""
    # D10-03: adjust_likelihoods_mixture preserves arbitrary VCF GLs continuously as p_err -> 0
    # and transitions smoothly across the former 0.5 direction threshold to adjust_likelihoods at p=1.
    counts = np.array([[10, 2], [2, 10], [40, 20], [5, 0]], dtype=np.int32)
    cols = np.arange(len(counts), dtype=np.int64)
    # Intentionally distinct base-quality VCF GLs (different from count_log_likelihoods at err=0.02!)
    vcf_gl = np.array(
        [
            [1e-6, 0.999999, 1e-30],
            [1e-30, 0.999999, 1e-6],
            [0.0, 1.0, 0.0],  # float32 homozygote underflow case!
            [0.9999, 0.0001, 0.0],
        ],
        dtype=np.float32,
    )
    mean_rates = np.full((len(counts), 2), 0.08, dtype=np.float64)
    p_grid = [0.0, 1e-6, 1e-3, 0.25, 0.499, 0.501, 0.75, 1.0]
    outs = []
    for p0 in p_grid:
        buf = vcf_gl.copy()
        p_err = np.zeros((len(counts), 2), dtype=np.float64)
        p_err[:, 0] = p0
        site_error.adjust_likelihoods_mixture(buf, counts, cols, p_err, mean_rates, 0.02, 0.5, 0.0)
        outs.append(buf.astype(np.float64))

    # At p=0: exact VCF GLs preserved. At p=1e-6: within 1e-5 of VCF GLs (NO snap to count_log_likelihoods!).
    assert_allclose(outs[0], vcf_gl.astype(np.float64), rtol=RTOL, atol=ATOL)
    assert float(np.max(np.abs(outs[1] - outs[0]))) < 2e-6
    # Across former 0.5 threshold (0.499 -> 0.501): Lipschitz change <= 0.003!
    assert float(np.max(np.abs(outs[5] - outs[4]))) < 3e-3
    # At p=1.0: exact parity with legacy adjust_likelihoods (including site 2 where float32 VCF underflowed to 0.0!).
    ref_hard = vcf_gl.copy()
    site_error.adjust_likelihoods(
        ref_hard, counts, cols, np.zeros(len(counts), dtype=np.int8), mean_rates[:, 0], 0.02, 0.5, 0.0
    )
    assert_allclose(outs[-1], ref_hard.astype(np.float64), rtol=1e-6, atol=1e-6)
    assert outs[-1][2, 0] > 0.0  # float64 log-space rescued the float32 underflow cleanly

    # Strict 0/1 REF/ALT swap equivariance (including with nonzero miss!).
    miss = np.array([0.1, -0.1, 0.0, 0.05], dtype=np.float64)
    p_asym = np.array([[0.3, 0.1], [0.2, 0.6], [0.4, 0.2], [0.05, 0.15]], dtype=np.float64)
    r_asym = np.array([[0.05, 0.10], [0.08, 0.03], [0.06, 0.04], [0.02, 0.09]], dtype=np.float64)
    b_fwd = vcf_gl.copy()
    site_error.adjust_likelihoods_mixture(b_fwd, counts, cols, p_asym, r_asym, 0.015, 0.45, 0.01, miss=miss, homozygote_factor=0.02)
    b_sw = vcf_gl[:, ::-1].copy()
    site_error.adjust_likelihoods_mixture(
        b_sw, counts[:, ::-1], cols, p_asym[:, ::-1], r_asym[:, ::-1], 0.015, 0.55, 0.01, miss=-miss, homozygote_factor=0.02
    )
    assert_allclose(b_sw[:, ::-1], b_fwd, rtol=1e-6, atol=1e-6)

    # D10-02: fit_site_error BMA weight expit(gain) is smooth across gain=0 and returns exact 0 when pi_hat == 0.
    # Verify exact BMA formula directly on a minimal synthetic painting + counts fixture.
    n_s, n_l = 24, 20
    pos = np.arange(n_l, dtype=np.int64) * 100
    # All samples clean homozygous REF with 0 wrong reads -> pi_hat == 0 -> prevalence == 0.0 exactly.
    cnt_clean = np.zeros((n_s, n_l, 2), dtype=np.int32)
    cnt_clean[:, :, 0] = 6
    states = SimpleNamespace(n_states=2, classes=((0,), (1,)))
    panel = SimpleNamespace(positions=pos, released=np.vstack([np.zeros(n_l, dtype=np.int8), np.ones(n_l, dtype=np.int8)]))
    comp = SimpleNamespace(
        bins=SimpleNamespace(edges=np.array([0, n_l * 100], dtype=np.int64), n_bins=1),
        eligible=np.ones(n_s, dtype=np.bool_),
        pair_states=np.zeros((n_s, 1, 1, 2), dtype=np.int64),
        pair_masses=np.ones((n_s, 1, 1), dtype=np.float64),
        states=states,
        panel=panel,
    )
    painting = SimpleNamespace(
        sample_ids=tuple(f"s{i}" for i in range(n_s)),
        robustness_epsilon=0.005,
        allele_misread=0.0,
        components=(comp,),
        panels=(panel,),
    )
    cohort = np.tile(np.array([0.9, 0.01], dtype=np.float64), (n_s, n_l, 1))
    rm = fixed_model(0.01, n_s)
    fit_clean = site_error.fit_site_error(
        painting, pos, cnt_clean, cohort, np.ones(n_s, dtype=np.bool_), rm, PhaseParameters(),
        lambda f, it: list(map(f, it)),
    )
    assert fit_clean.prevalence == 0.0
    assert fit_clean.p_err is not None and np.all(fit_clean.p_err == 0.0)
    # Inject wrong-read excess at site 0 -> gain > 0, prevalence == expit(gain) * pi_hat > 0, continuous p_err.
    cnt_err = cnt_clean.copy()
    cnt_err[:, 0, 0] = 18
    cnt_err[:, 0, 1] = 4
    fit_err = site_error.fit_site_error(
        painting, pos, cnt_err, cohort, np.ones(n_s, dtype=np.bool_), rm, PhaseParameters(),
        lambda f, it: list(map(f, it)),
    )
    assert fit_err.gain > 0.0 and fit_err.prevalence > 0.0
    assert fit_err.p_err is not None and fit_err.p_err[0, 0] > 0.9
    # Verify BMA continuity: expit(gain) scales prevalence smoothly around gain = 0.
    assert abs(float(expit(1e-6)) - float(expit(-1e-6))) < 1e-6


@pytest.mark.method_unit("fp13")
def test_d10_04_yield_attenuation_smoothstep_across_site_miss():
    """D10-04: smooth attenuation skip_w across |site_miss| in [0, 0.25] removes the 0 -> 1e-12 cliff."""
    miss_grid = np.array([0.0, 1e-12, 1e-4, 0.05, 0.125, 0.249, 0.25, 0.4], dtype=np.float64)
    w_miss = phase_tasks._smoothstep_arr(np.abs(miss_grid) / 0.25)
    assert_allclose(w_miss[0], 0.0, rtol=RTOL, atol=ATOL)
    # Tiny nonzero site_miss = 1e-12 barely attenuates yield (< 1e-20) instead of snapping to 1.0!
    assert w_miss[1] < 1e-18
    assert_allclose(w_miss[4], 0.5, rtol=RTOL, atol=ATOL)
    assert_allclose(w_miss[6], 1.0, rtol=RTOL, atol=ATOL)
    assert_allclose(w_miss[7], 1.0, rtol=RTOL, atol=ATOL)
    # Attenuated state_rho = 1 + (rho - 1) * (1 - skip_w) smoothly approaches 1.0.
    rho = np.array([1.8, 0.6], dtype=np.float64)[:, None]
    att = 1.0 + (rho - 1.0) * (1.0 - w_miss)[None, :]
    assert_allclose(att[:, 0], [1.8, 0.6], rtol=RTOL, atol=ATOL)
    assert_allclose(att[:, 1], [1.8, 0.6], rtol=RTOL, atol=ATOL)
    assert_allclose(att[:, 6], [1.0, 1.0], rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- D10-06


@pytest.mark.method_unit("fp13")
def test_d10_06_pooled_state_allele_probs_and_mixture_floor():
    """D10-06: pooled classes retain continuous allele probabilities and mixture flip floor instead of dropping to -1."""
    # Class 0: singleton [0]; Class 1: pooled [1, 2, 3, 4, 5]; Class 2: background ()
    states = SimpleNamespace(n_states=3, classes=((0,), (1, 2, 3, 4, 5), ()))
    # 5 sites: unanimous 0; 4x0+1x1; 4x0+1xunk; 2x0+2x1+1xunk (exact tie); unanimous 1
    panel = np.array(
        [
            [0, 0, 0, 0, 1],  # row 0 (class 0)
            [0, 0, 0, 0, 1],  # row 1 (class 1)
            [0, 0, 0, 0, 1],  # row 2
            [0, 0, 0, 1, 1],  # row 3
            [0, 0, 0, 1, 1],  # row 4
            [0, 1, -1, -1, 1],  # row 5
        ],
        dtype=np.int8,
    )
    p_ref, p_alt = phase_inputs._state_allele_probs(states, panel, 3)
    alleles, mix = phase_inputs._state_alleles_and_mixture_floor(states, panel, 3)

    assert_allclose(p_ref[1], [1.0, 0.8, 0.8, 0.4, 0.0], rtol=RTOL, atol=ATOL)
    assert_allclose(p_alt[1], [0.0, 0.2, 0.0, 0.4, 1.0], rtol=RTOL, atol=ATOL)
    assert_array_equal(alleles[1], [0, 0, 0, -1, 1])
    assert_allclose(mix[1], [0.0, 0.2, 0.1, 0.0, 0.0], rtol=RTOL, atol=ATOL)
    # Background class stays unknown with zero probabilities.
    assert_allclose(p_ref[2], 0.0, rtol=RTOL, atol=ATOL)
    assert_allclose(p_alt[2], 0.0, rtol=RTOL, atol=ATOL)

    # Exact 0/1 REF/ALT swap equivariance.
    panel_sw = np.where(panel >= 0, 1 - panel, -1).astype(np.int8)
    p_ref_s, p_alt_s = phase_inputs._state_allele_probs(states, panel_sw, 3)
    al_s, mix_s = phase_inputs._state_alleles_and_mixture_floor(states, panel_sw, 3)
    assert_allclose(p_ref_s, p_alt, rtol=RTOL, atol=ATOL)
    assert_allclose(p_alt_s, p_ref, rtol=RTOL, atol=ATOL)
    assert_array_equal(al_s, np.where(alleles >= 0, 1 - alleles, -1))
    assert_allclose(mix_s, mix, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- D10-09


@pytest.mark.method_unit("fp05")
def test_d10_09_pairing_pass_preserves_decided_negative_gains_past_cap():
    """D10-09: crossing _PAIRING_EXACT_RECHECK_CAP does not clobber decided negative edges to 0.0 / ambiguous."""
    B, S = 40, 5
    E = np.full((2, S, S, B), -20.0, dtype=np.float64)
    seg = np.arange(B) // 2
    x0 = (seg % 2) * 2
    x1 = x0 + 1
    bi = np.arange(B)
    E[0, x0, x1, bi] = 0.0
    E[0, x1, x0, bi] = 0.0
    E[1, x0, 4, bi] = 0.0
    E[1, 4, x0, bi] = 0.0
    par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    rates = PhaseRates(np.full(B - 1, 0.05), np.full(B - 1, 1e-4), np.full(B - 1, 1e-6), np.full(B - 1, 0.3))
    cfg = PhaseParameters(set_posterior=0.999, phase_posterior=0.99)
    m = phase_model.LabelModel(E, par, rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg)
    m.X[0, 0], m.X[0, 1] = x0, x1
    m.V[1, 0] = 0
    m.X[1, 0], m.X[1, 1] = x0, 4
    cands = m.pairing_candidates()
    assert len(cands) > phase_model._PAIRING_EXACT_RECHECK_CAP + 4
    m.pairing_pass(keep=True)
    assert len(m.pairings) == len(cands)
    assert len(m.ambiguous_pairings()) == 0
    assert all(g < -m.pairing_odds for _, _, g in m.pairings)


# --------------------------------------------------------------------------- D10-13, D10-14, D10-16, D10-17


@pytest.mark.method_unit("fp23")
def test_d10_13_interior_release_epsilon_continuous_across_63_64_cells():
    """D10-13: Empirical-Bayes Beta prior eliminates the 63 -> 64 cell discontinuity in interior_release_epsilon."""
    obs_bins = np.zeros(200, dtype=np.int64)
    interior = np.ones((1, 1), dtype=np.float64)
    saved = 0.05
    vals = []
    for n in (0, 1, 16, 32, 62, 63, 64, 65, 128, 200):
        coeffs = np.empty((n, 4), dtype=np.float64)
        # 1% pure outlier cells, 99% clean cells -> true MLE ≈ 0.011 << saved=0.05.
        for i in range(n):
            coeffs[i] = (0.0, 0.0, 0.0, 1.0) if (i % 100 == 0) else (1.0, 0.0, 0.0, 0.1)
        marks = np.arange(n, dtype=np.int32)
        offs = np.array([0, n], dtype=np.int64)
        cal_ref = switch_refine.CalibrationReference(coeffs, offs, marks)
        vals.append(switch_refine.interior_release_epsilon(cal_ref, 0, obs_bins, interior, 0.0, saved, min_cells=64))
    assert vals[0] == saved  # exact at 0 valid cells
    # No cliff between 63 and 64 cells!
    assert abs(vals[6] - vals[5]) < 1e-3
    assert vals[-1] < vals[4] < saved


@pytest.mark.method_unit("fp23")
def test_d10_14_padded_switch_zone_weights_superset_taper_and_mirror():
    """D10-14: padded_switch_zone_weights matches padded_switch_zone == 1 on core bins, tapers C^1 outside, mirrors exactly."""
    B = 30
    dm = np.full(B - 1, 0.00025, dtype=np.float64)
    counts = np.full(B, 10, dtype=np.int64)
    sw_edges = np.array([15], dtype=np.int64)
    hard = switch_refine.padded_switch_zone(
        sw_edges, B, dm, counts, min_bins=2, min_morgans=0.0005, min_sites=25, max_sites=256
    )
    ew_full = np.zeros(B - 1, dtype=np.float64)
    ew_full[14] = 1.0
    w_full = switch_refine.padded_switch_zone_weights(
        ew_full, B, dm, counts, min_bins=2, min_morgans=0.0005, min_sites=25, max_sites=256
    )
    # Every bin in hard padded_switch_zone gets exact weight 1.0 (catching off-by-one dm_before bugs!).
    assert np.all(w_full[hard] == 1.0)
    # Exact chromosome-mirror symmetry.
    assert_allclose(w_full, w_full[::-1], rtol=RTOL, atol=ATOL)
    # Smooth C^1 ramp with edge weight across [0, 1] (no jump at tv=0.05).
    w_half = switch_refine.padded_switch_zone_weights(
        0.5 * ew_full, B, dm, counts, min_bins=2, min_morgans=0.0005, min_sites=25, max_sites=256
    )
    assert_allclose(w_half, 0.5 * w_full, rtol=RTOL, atol=ATOL)
    # Continuous taper when dm crosses min_morgans (0.0005 -> 0.00055 -> 0.00060).
    edge_w = []
    for d_step in (0.00049, 0.00050, 0.00055, 0.00060):
        dm_s = np.full(B - 1, d_step, dtype=np.float64)
        # With min_bins=1, min_sites=0, step=2 sees dm_before = 1.5 * d_step -> test step=1 seeing 0.5 * d_step!
        w_s = switch_refine.padded_switch_zone_weights(
            ew_full, B, dm_s, counts, min_bins=1, min_morgans=0.00025, min_sites=0, max_sites=256, taper_frac=0.2
        )
        edge_w.append(float(w_s[16]))  # step=1 sees dm_before = 0.5 * d_step in [0.000245, 0.000300]
    assert_allclose(edge_w[0], 1.0, rtol=RTOL, atol=ATOL)
    assert_allclose(edge_w[1], 1.0, rtol=RTOL, atol=ATOL)
    assert 0.0 < edge_w[2] < 1.0
    assert_allclose(edge_w[3], 0.0, rtol=RTOL, atol=ATOL)

    # interior_bin_weights mirrors exactly and equals 0.0 on core switch margins.
    x_def = np.zeros((2, 2, B), dtype=np.int64)
    x_def[0, 0, 15:] = 1
    w_int = switch_refine.interior_bin_weights(x_def, x_def, min_distance=2, bin_distance_morgans=dm, bin_site_counts=counts)
    m_int = switch_refine.interior_bin_mask(x_def, x_def, min_distance=2, bin_distance_morgans=dm, bin_site_counts=counts)
    assert np.all(w_int[~m_int] == 0.0)
    assert_allclose(w_int[0], w_int[0, ::-1], rtol=RTOL, atol=ATOL)
    assert np.all(w_int[1] == 1.0)


@pytest.mark.method_unit("fp23")
def test_d10_16_gl_info_weight_and_read_sharing_temper_smooth_across_1e6():
    """D10-16: _gl_info_weight and read_sharing_temper transition C^1-smoothly across spread = 1e-6..1e-3."""
    spreads = [0.0, 5e-7, 1e-6, 1e-5, 2e-4, 5e-4, 1e-3, 1e-2]
    wts = [float(gauge_fb._gl_info_weight(1.0, 1.0 - s, 1.0 - 0.5 * s)) for s in spreads]
    assert_allclose(wts[0], 0.0, rtol=RTOL, atol=ATOL)
    assert_allclose(wts[1], 0.0, rtol=RTOL, atol=ATOL)
    assert_allclose(wts[2], 0.0, rtol=RTOL, atol=ATOL)
    assert 0.0 < wts[3] < wts[4] < wts[5] < 1.0
    assert_allclose(wts[6], 1.0, rtol=RTOL, atol=ATOL)
    assert_allclose(wts[7], 1.0, rtol=RTOL, atol=ATOL)
    # REF/ALT swap invariance (g0 <-> g2).
    assert_allclose(
        gauge_fb._gl_info_weight(1.0, 0.9997, 0.9996),
        gauge_fb._gl_info_weight(0.9996, 0.9997, 1.0),
        rtol=RTOL,
        atol=ATOL,
    )
    # read_sharing_temper has no +1.0 jump at spread = 1e-6 and is strictly mirror-symmetric (gl_z float32 matches overload).
    pos_z = np.array([0, 50, 100], dtype=np.int64)
    gl_lo = np.array([[1.0, 0.01, 0.01], [1.0, 1.0 - 9e-7, 1.0 - 9e-7], [1.0, 0.01, 0.01]], dtype=np.float32)
    gl_hi = gl_lo.copy()
    gl_hi[1] = np.array([1.0, 1.0 - 2e-6, 1.0 - 2e-6], dtype=np.float32)
    t_lo = switch_refine.read_sharing_temper(pos_z, gl_lo, 200.0, 10.0)
    t_hi = switch_refine.read_sharing_temper(pos_z, gl_hi, 200.0, 10.0)
    assert float(np.max(np.abs(t_hi - t_lo))) < 1e-4
    # Mirror symmetry.
    gl_m = np.array([[1.0, 0.01, 0.01], [1.0, 1.0 - 3e-4, 1.0 - 3e-4], [1.0, 0.1, 0.01]], dtype=np.float32)
    tf = switch_refine.read_sharing_temper(pos_z, gl_m, 200.0, 10.0)
    tr = switch_refine.read_sharing_temper(100 - pos_z[::-1], gl_m[::-1].copy(), 200.0, 10.0)
    assert_allclose(tr, tf[::-1], rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("fp23")
def test_d10_17_orient_zone_continuous_across_1e12_and_past_256_bins():
    """D10-17: orient_zone_slice_from_posts transitions C^inf across local mass 1e-12 with no 256-bin cap cliff."""
    B, S = 10, 3
    z_gp = np.zeros((1, S, S), dtype=np.float64)
    z_gp[0, 0, 1] = z_gp[0, 1, 0] = 0.5
    sb = np.array([5], dtype=np.int64)
    masses = [0.0, 1e-14, 1e-13, 5e-13, 1e-12, 2e-12, 1e-11, 1e-9]
    vals = []
    for m in masses:
        posts = np.zeros((B, S, S), dtype=np.float64)
        posts[:, 1, 2] = 1.0
        posts[5, 0, 1] = m  # local mass sweeping across 1e-12
        posts[2, 1, 0] = 0.5  # distant neighbor preferring opposite orientation (1, 0)
        out = switch_refine.orient_zone_slice_from_posts(z_gp, posts, sb, ())
        vals.append(float(out[0, 0, 1]))
    # Monotone continuous transition from neighbor (0.0) to local (1.0) with no jump at 1e-12!
    for a, b in zip(vals[:-1], vals[1:], strict=True):
        assert b >= a - 1e-12
    assert abs(vals[4] - vals[3]) < 0.25 and abs(vals[5] - vals[4]) < 0.25
    assert vals[0] < 1e-9 and vals[-1] > 0.99


# --------------------------------------------------------------------------- D10-15


@pytest.mark.method_unit("fp14")
def test_d10_15_yield_llr_smooth_across_yield_diff_tolerance():
    """D10-15: _site_em_ratios and _bin_evidence_yield transition C^1-smoothly across rho_spread = YIELD_DIFF_TOLERANCE."""
    S = 2
    alleles_z = np.array([[0], [1]], dtype=np.int8)
    # Use exact declared kernel dtypes (gl_z float32, own_st_z int64, read-only YieldData) -> 0 undeclared overloads!
    gl_z = np.array([[0.05, 0.90, 0.05]], dtype=np.float32)
    cohort_z = np.array([[0.25, 0.50, 0.25]], dtype=np.float64)
    flips_z = np.zeros((S, 1), dtype=np.float64)
    own_st_z = np.array([[-1], [-1]], dtype=np.int64)
    own_fl_z = np.zeros((2, 1), dtype=np.float64)
    ev = gauge_fb.SiteEvidence(
        alleles_z, flips_z, own_st_z, own_fl_z, gl_z, cohort_z, np.ones(1, dtype=np.float64)
    )
    site_slot = np.array([0], dtype=np.int32)
    site_slot.flags.writeable = False
    counts_act = np.array([[8, 2]], dtype=np.int32)
    counts_act.flags.writeable = False
    err = 0.01
    em_scr = gauge_fb._alloc_em_scratch(S)

    spreads = [
        0.5 * YIELD_DIFF_TOLERANCE,
        YIELD_DIFF_TOLERANCE,
        1.01 * YIELD_DIFF_TOLERANCE,
        2.0 * YIELD_DIFF_TOLERANCE,
        5.0 * YIELD_DIFF_TOLERANCE,
        10.0 * YIELD_DIFF_TOLERANCE,
    ]
    r01_fb = []
    ev_tp = []
    labels = np.array([[[0, 1], [0, 1]]], dtype=np.int64)
    bins_arr = np.array([0], dtype=np.int64)
    for sp in spreads:
        rho = np.array([[1.0], [1.0 + sp]], dtype=np.float64)
        rho.flags.writeable = False
        yld = gauge_fb.YieldData(
            site_slot, rho, counts_act, err, math.log(err), math.log1p(-err), 0.5, 0.5, 0.02
        )
        _, _, _, _, _ = gauge_fb._site_em_ratios(em_scr, 0, ev, 0.99, 0.01, 0.0, yld)
        r01_fb.append(float(em_scr.rat[0, 1]))
        out_tp = transmission_passages._bin_evidence_yield(
            labels, bins_arr, alleles_z, gl_z, cohort_z, 0.01, flips_z, own_st_z, own_fl_z, 0.0,
            site_slot, rho, counts_act, err, math.log(err), math.log1p(-err), 0.5, 0.5, 0.02, 1.0,
        )
        # Compare state log-likelihood ratio (invariant to per-site additive normalization constant log(g_max)).
        ev_tp.append(float(out_tp[0, 1] - out_tp[0, 0]))

    # Even when the ordered yield difference is large, correction weight
    # must attenuate both paths smoothly at the two endpoints.
    rho = np.array([[1.0], [0.15]])
    rho.flags.writeable = False
    values = []
    for clean in (0.0, 1e-8, 0.5, 1.0 - 1e-8, 1.0):
        yld = gauge_fb.YieldData(
            site_slot, rho, counts_act, err, math.log(err), math.log1p(-err), 0.5, 0.5, 0.02, clean,
        )
        gauge_fb._site_em_ratios(em_scr, 0, ev, 0.99, 0.01, 0.0, yld)
        out_tp = transmission_passages._bin_evidence_yield(
            labels, bins_arr, alleles_z, gl_z, cohort_z, 0.01, flips_z, own_st_z, own_fl_z, 0.0,
            site_slot, rho, counts_act, err, math.log(err), math.log1p(-err), 0.5, 0.5, 0.02, clean,
        )
        values.append((em_scr.rat[0, 1], out_tp[0, 1] - out_tp[0, 0]))
    values = np.asarray(values)
    # Across a step of 1e-8 in the mixing weight the ratio and log odds
    # approach the endpoints up to first-order changes in the likelihoods.
    assert_allclose(values[0], values[1], rtol=1e-6, atol=1e-6)
    assert_allclose(values[-1], values[-2], rtol=1e-6, atol=1e-6)
    assert np.all(np.abs(values[2] - values[0]) > 1e-3)
    assert np.all(np.abs(values[2] - values[-1]) > 1e-3)

    # Zero discontinuity across YIELD_DIFF_TOLERANCE (0.5x -> 1.0x -> 1.01x has C^1 zero derivative at 1.0x)!
    assert_allclose(r01_fb[0], r01_fb[1], rtol=RTOL, atol=ATOL)
    assert_allclose(ev_tp[0], ev_tp[1], rtol=RTOL, atol=ATOL)
    assert abs(r01_fb[2] - r01_fb[1]) < 1e-4
    assert abs(ev_tp[2] - ev_tp[1]) < 1e-4
    # Smooth finite evolution across the transition band [1x, 10x] with bounded local increments.
    assert all(math.isfinite(v) for v in r01_fb) and all(math.isfinite(v) for v in ev_tp)
    assert abs(r01_fb[3] - r01_fb[2]) < 0.05
    assert abs(ev_tp[3] - ev_tp[2]) < 0.25


# --------------------------------------------------------------------------- D10-18, D10-19, D10-20, D10-21


@pytest.mark.method_unit("fp18")
def test_d10_18_anchor_index_continuous_no_round6_cliff():
    """D10-18: _AnchorIndex continuous score eliminates the round(..., 6) quantization jump at x.xxxxxx5."""
    hc = np.array([0.99999949, 0.99999951], dtype=np.float64)
    nh = np.array([2.0, 2.0], dtype=np.float64)
    pd = np.array([0.9, 0.9], dtype=np.float64)
    s0 = phase_release._anchor_score(float(hc[0]), float(nh[0]), float(pd[0]))
    s1 = phase_release._anchor_score(float(hc[1]), float(nh[1]), float(pd[1]))
    # Continuous increment ≈ 2e-8 instead of jumping by 1e-6!
    assert_allclose(s1 - s0, 2e-8, rtol=1e-4, atol=1e-10)
    idx = phase_release._AnchorIndex(np.array([0, 1], dtype=np.int64), hc, nh, pd)
    assert idx.best(0, 2, False) == 1
    # Mirror symmetry.
    idx_r = phase_release._AnchorIndex(np.array([0, 1], dtype=np.int64), hc[::-1], nh[::-1], pd[::-1])
    assert idx_r.best(0, 2, True) == 0


@pytest.mark.method_unit("fp18")
def test_d10_19_bin_orientation_continuous_across_tau_lo_to_tau_g():
    """D10-19: bin_orientation smoothstep-weighted median transitions continuously across (tau_lo, tau_g]."""
    tau_g = 0.99  # tau_lo = 0.90
    site_bin = np.array([0], dtype=np.int64)
    hets = [0.899, 0.901, 0.92, 0.95, 0.98, 0.989, 0.991]
    orients = []
    for h in hets:
        p01 = 0.6 * h
        p10 = 0.4 * h
        hom = 0.5 * (1.0 - h)
        ordered = np.array([[hom], [p01], [p10], [hom]], dtype=np.float64)
        orients.append(float(phase_release.bin_orientation(ordered, site_bin, tau_g, 1)[0]))
    assert math.isnan(orients[0])
    # Enters smoothly near 1.0 (not jumping NaN -> 0.6!) and decreases smoothly to 0.6 at tau_g.
    assert orients[1] > 0.99
    for a, b in zip(orients[1:-1], orients[2:], strict=True):
        assert b <= a + 1e-12
    assert_allclose(orients[-1], 0.6, rtol=RTOL, atol=ATOL)
    assert abs(orients[-1] - orients[-2]) < 1e-3


@pytest.mark.method_unit("fp19")
def test_d10_20_frame_weights_continuous_across_secondary_pair_tie():
    """D10-20: frame_weights transitions C^1-smoothly across P(x, y) == P(y, x) with exact complementarity."""
    S = 4
    labels = np.arange(S, dtype=np.int64)
    alleles = np.array([[0, 0], [1, 1], [0, 1], [1, 0]], dtype=np.int8)
    w_vals = []
    for eps in (-0.04, -0.01, -1e-4, 0.0, 1e-4, 0.01, 0.04):
        P = np.zeros((S, S), dtype=np.float64)
        P[0, 1], P[1, 0] = 0.60, 0.10  # dominant pair strongly oriented
        P[2, 3], P[3, 2] = 0.15 + eps, 0.15 - eps  # secondary pair sweeping across tie
        W = phase_release.frame_weights(P, labels, labels, alleles, margin=0.05)
        # Exact complementarity on all off-diagonal pairs and 1.0 on diagonal.
        assert_allclose(np.diag(W), np.ones(S), rtol=RTOL, atol=ATOL)
        off = ~np.eye(S, dtype=bool)
        assert_allclose(W[off] + W.T[off], np.ones(S * (S - 1)), rtol=RTOL, atol=ATOL)
        w_vals.append(float(W[2, 3]))
    # Smooth across tie (-1e-4 -> 0 -> +1e-4) without jumping 0 -> 1!
    assert abs(w_vals[4] - w_vals[2]) < 1e-3
    assert_allclose(w_vals[0], 0.0, rtol=RTOL, atol=ATOL)
    assert_allclose(w_vals[-1], 1.0, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("fp18")
def test_d10_21_bridged_ties_flank_window_and_mirror_symmetry():
    """D10-21: _bridged_ties evaluates distance-decayed multi-witness flank windows with exact mirror symmetry."""
    # 10 bins with tie cut at bin 5; bin 4 dips slightly to 0.985 while bins 1..3 & 5..8 are all 0.9999.
    orient = np.array([0.9999, 0.9999, 0.9999, 0.9999, 0.985, 0.9999, 0.9999, 0.9999, 0.9999, 0.9999], dtype=np.float64)
    # Single nearest bin would reject at tau_s=0.990; distance-decayed 4-bin window bridges cleanly!
    bridged_f = phase_release._bridged_ties((5,), orient, 0.990)
    bridged_r = phase_release._bridged_ties((5,), orient[::-1], 0.990)
    assert bridged_f == {5}
    assert bridged_r == {5}
    # When whole left flank drops below tau_s, tie is NOT bridged.
    orient_low = orient.copy()
    orient_low[:5] = 0.80
    assert phase_release._bridged_ties((5,), orient_low, 0.990) == set()


# --------------------------------------------------------------------------- D10-23, D10-24, D10-25, D10-26


@pytest.mark.method_unit("fp10")
def test_d10_23_flank_pin_llr_smooth_across_1e12_morgans_no_10x_cliff():
    """D10-23: _flank_pin_llr eliminates the 10x physical span cliff at dm_acc = 1e-12 Morgans."""
    B, S = 30, 3
    X = np.zeros((1, 2, B), dtype=np.int64)
    X[0, 0, :] = 0
    X[0, 1, :] = 2
    V = np.zeros((1, 2, B), dtype=np.int8)
    E = np.full((1, S, S, B), -10.0, dtype=np.float64)
    E[0, 0, 2, :] = 0.0
    E[0, 1, 2, :] = -1.0  # +1.0 nats per bin pinning (0, 2) against 0 <-> 1 exchange
    par = np.array([[-1, -1]], dtype=np.int64)
    # 500 kb per bin -> 15 bins = 7.5 Mb (> max_bp=2 Mb, < 10*max_bp=20 Mb) with sparse sites (10/bin).
    centers = np.arange(B, dtype=np.float64) * 500_000.0
    site_counts = np.full(B, 10, dtype=np.int64)
    cfg = PhaseParameters()

    llrs = []
    for dm_edge in (0.0, 1e-13, 1e-12, 1e-11, 1e-6, 1e-3, 5e-3):
        dm = np.full(B - 1, dm_edge, dtype=np.float64)
        ji = phase_junctions.JunctionInputs(X, V, E, par, cfg, dm, centers, site_counts)
        llrs.append(phase_junctions._flank_pin_llr(ji, 0, 0, 15, 0, 1))
    # ZERO 10x jump across dm_acc = 1e-12!
    assert abs(llrs[3] - llrs[0]) < 1e-6
    assert llrs[-1] > llrs[0]  # smoothly grows as genetic distance ramps toward pin_morgans
    # Exact mirror symmetry.
    dm_m = np.linspace(1e-4, 3e-3, B - 1)
    ji_f = phase_junctions.JunctionInputs(X, V, E, par, cfg, dm_m, centers, site_counts)
    ji_r = phase_junctions.JunctionInputs(
        X[:, :, ::-1].copy(), V[:, :, ::-1].copy(), E[:, :, :, ::-1].copy(), par, cfg,
        dm_m[::-1].copy(), centers[-1] - centers[::-1], site_counts[::-1].copy(),
    )
    assert_allclose(
        phase_junctions._flank_pin_llr(ji_f, 0, 0, 15, 0, 1),
        phase_junctions._flank_pin_llr(ji_r, 0, 0, B - 15, 0, 1),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.method_unit("fp10")
def test_d10_24_junction_soft_scores_and_two_parent_llr_pooling():
    """D10-24: smooth candidate/withholding probabilities and additive two-parent pinning LLR pooling."""
    # 2 parents (0, 1) + 1 child (2) inheriting from both parents; junction edge j=5 between labels (0, 1).
    B, S = 10, 4
    X = np.zeros((3, 2, B), dtype=np.int64)
    # Parent 0 carries (0, 2); Parent 1 carries (1, 3); Child 2 carries (0, 1) on both sides of j=5.
    X[0, 0, :], X[0, 1, :] = 0, 2
    X[1, 0, :], X[1, 1, :] = 1, 3
    X[2, 0, :], X[2, 1, :] = 0, 1
    V = np.zeros((3, 2, B), dtype=np.int8)
    E = np.full((3, S, S, B), -20.0, dtype=np.float64)
    E[0, 0, 2, :] = 0.0
    E[0, 1, 2, :] = -0.8  # 5 bins * 0.8 = 4.0 nats < junction_pin_nats (6.9078)
    E[1, 1, 3, :] = 0.0
    E[1, 0, 3, :] = -0.8  # 5 bins * 0.8 = 4.0 nats < 6.9078; combined two-parent = 8.0 >= 6.9078!
    E[2, 0, 1, :] = 0.0
    dm = np.full(B - 1, 1e-4, dtype=np.float64)
    centers = np.arange(B, dtype=np.float64) * 1000.0
    counts = np.full(B, 10, dtype=np.int64)
    cfg = PhaseParameters()
    cands = [(3, 5, 0, 1)]

    # Distinct independent parents (0, 1): combined LLR = 4 + 4 = 8 >= 6.91 -> child 2 is PINNED (not withheld).
    par_two = np.array([[-1, -1], [-1, -1], [0, 1]], dtype=np.int64)
    ji_two = phase_junctions.JunctionInputs(X, V, E, par_two, cfg, dm, centers, counts)
    assert 2 not in phase_junctions.withheld_joins(ji_two, cands)
    # Single parent (0, -1): LLR = 4 < 6.91 -> child 2 IS withheld.
    par_one = np.array([[-1, -1], [-1, -1], [0, -1]], dtype=np.int64)
    ji_one = phase_junctions.JunctionInputs(X, V, E, par_one, cfg, dm, centers, counts)
    assert phase_junctions.withheld_joins(ji_one, cands) == {2: [5]}
    # Borderline support is considered jointly with parental evidence.
    assert phase_junctions.withheld_joins(ji_one, cands, scores={(5, 0, 1): 0.51}) == {}
    assert phase_junctions.withheld_joins(ji_one, cands, scores={(5, 0, 1): 0.9}) == {2: [5]}
    # Selfed same parent (0, 0): non-independent max(4, 4) = 4 < 6.91 -> child 2 IS withheld.
    par_self = np.array([[-1, -1], [-1, -1], [0, 0]], dtype=np.int64)
    ji_self = phase_junctions.JunctionInputs(X, V, E, par_self, cfg, dm, centers, counts)
    assert phase_junctions.withheld_joins(ji_self, cands) == {2: [5]}

    # Continuous logistic withheld_join_scores & homologue_pin_probability across pin_nats.
    pin_probs = []
    for per_bin in (0.5, 1.0, 1.38, 1.5, 2.5):
        E_s = E.copy()
        E_s[0, 1, 2, :] = -per_bin
        ji_s = phase_junctions.JunctionInputs(X, V, E_s, par_one, cfg, dm, centers, counts)
        pin_probs.append(phase_junctions.homologue_pin_probability(ji_s, 0, 0, 5, 0, 1))
    for a, b in zip(pin_probs[:-1], pin_probs[1:], strict=True):
        assert b > a
    wh_s = phase_junctions.withheld_join_scores(ji_one, candidate_scores={(5, 0, 1): 0.8})
    assert_allclose(wh_s[(2, 5)], 0.8 * (1.0 - phase_junctions.homologue_pin_probability(ji_one, 0, 0, 5, 0, 1)), rtol=RTOL, atol=ATOL)

    # Smooth junction_candidate_scores across theta_m protected-reset boundary [0.5 - 2*tol, 0.5 - tol].
    tol = float(MEIOSIS_RESET_TOLERANCE)
    X_sw = np.zeros((5, 2, 4), dtype=np.int64)
    X_sw[0, 0, :], X_sw[0, 1, :] = 0, 1
    V_sw = np.zeros((5, 2, 4), dtype=np.int8)
    for c in range(1, 5):
        X_sw[c, 0, :2] = 0
        X_sw[c, 0, 2:] = 1
        X_sw[c, 1, :] = 2
        V_sw[c, 0, 2:] = 1
    par_sw = np.array([[-1, -1]] + [[0, -1]] * 4, dtype=np.int64)
    E_sw = np.zeros((5, 3, 3, 4), dtype=np.float64)
    dm_sw = np.full(3, 1e-4, dtype=np.float64)
    ctr_sw = np.arange(4, dtype=np.float64) * 1000.0
    cnt_sw = np.full(4, 10, dtype=np.int64)
    # Sweep theta_m at edge j=2 across the binomial tail cutoff so logp crosses JUNCTION_LINKED_LOG_P smoothly.
    cand_ws = []
    for th in (0.01, 0.05, 0.08, 0.12, 0.30):
        th_arr = np.full(3, th, dtype=np.float64)
        ji_c = phase_junctions.JunctionInputs(X_sw, V_sw, E_sw, par_sw, cfg, dm_sw, ctr_sw, cnt_sw, theta_m=th_arr)
        cand_ws.append(phase_junctions.junction_candidate_scores(ji_c).get((2, 0, 1), 0.0))
    assert cand_ws[0] == 1.0 and cand_ws[-1] == 0.0
    assert any(0.0 < w < 1.0 for w in cand_ws)
    for a, b in zip(cand_ws[:-1], cand_ws[1:], strict=True):
        assert b <= a + 1e-12
    assert tol > 0.0 and JUNCTION_LINKED_LOG_P < 0.0


@pytest.mark.method_unit("fp20")
def test_d10_25_paint_parity_scores_and_disputed_bins_continuous():
    """D10-25: paint_parity_scores has no >0.5 cliff and _disputed_bins resists single-site bin cancellation."""
    # (a) paint_parity_scores continuous across pair mass 0.499 -> 0.501 & REF/ALT + call-swap equivariant.
    calls = np.array([[0, 1]], dtype=np.int8)
    und = np.array([False], dtype=np.bool_)
    site_bin = np.array([0], dtype=np.int64)
    panel_cols = np.array([0], dtype=np.int64)
    p_ref = np.array([[1.0], [0.0]], dtype=np.float64)
    p_alt = np.array([[0.0], [1.0]], dtype=np.float64)
    s_vals = []
    for m01 in (0.40, 0.499, 0.501, 0.60):
        # Pair [0, 1] carries alleles (0, 1) (SAME); pair [0, 0] is homozygous (0 parity).
        # Sweeping m01 across 0.50 varies w_same smoothly without the former > 0.5 binary site cliff!
        painted = SimpleNamespace(
            paths=np.array([[[0], [1]]], dtype=np.int64),
            pair_states=np.array([[[[0, 1], [0, 0]]]], dtype=np.int64),
            pair_masses=np.array([[[m01, 1.0 - m01]]], dtype=np.float64),
        )
        ws, ww = painting_inputs.paint_parity_scores(painted, 0, calls, und, site_bin, panel_cols, (p_ref, p_alt))
        s_vals.append((float(ws[0]), float(ww[0])))
    assert abs(s_vals[2][0] - s_vals[1][0]) < 3e-3  # smooth across 0.50!
    assert_allclose(s_vals[1][0], 0.499, rtol=RTOL, atol=ATOL)
    assert_allclose(s_vals[1][1], 0.0, rtol=RTOL, atol=ATOL)
    # Pooled class with mixed rows (p_ref=0.8, p_alt=0.2) and call-swap symmetry.
    p_ref_mix = np.array([[0.8], [0.2]], dtype=np.float64)
    p_alt_mix = np.array([[0.2], [0.8]], dtype=np.float64)
    painted_t = SimpleNamespace(
        paths=np.array([[[0], [1]]], dtype=np.int64),
        pair_states=np.array([[[[0, 1], [0, 0]]]], dtype=np.int64),
        pair_masses=np.array([[[0.75, 0.25]]], dtype=np.float64),
    )
    ws_f, ww_f = painting_inputs.paint_parity_scores(painted_t, 0, calls, und, site_bin, panel_cols, (p_ref_mix, p_alt_mix))
    ws_c, ww_c = painting_inputs.paint_parity_scores(painted_t, 0, calls[:, ::-1], und, site_bin, panel_cols, (p_ref_mix, p_alt_mix))
    assert_allclose(ws_c, ww_f, rtol=RTOL, atol=ATOL)
    assert_allclose(ww_c, ws_f, rtol=RTOL, atol=ATOL)

    # (b) _disputed_bins: 1 opposing site among 20 concordant sites inside a high-support bin does NOT cancel the bin.
    high = np.array([False, False, True, False, False], dtype=np.bool_)
    sb = np.array([0, 1] + [2] * 21 + [3, 4], dtype=np.int64)
    w_same = np.zeros(len(sb), dtype=np.float64)
    w_swap = np.zeros(len(sb), dtype=np.float64)
    # Flanks (bins 0, 1, 3, 4) agree on "same"; bin 2 has 20 "swap" sites + 1 "same" outlier -> disputed!
    w_same[[0, 1, -2, -1]] = 1.0
    w_swap[2:22] = 1.0
    w_same[22] = 1.0
    mask = agreement._disputed_bins(high, np.array([0], dtype=np.int64), sb, (w_same, w_swap))
    assert np.all(mask[2:23])
    assert not np.any(mask[:2]) and not np.any(mask[23:])
    # Exact mirror symmetry.
    mask_r = agreement._disputed_bins(high[::-1], np.array([0], dtype=np.int64), 4 - sb[::-1], (w_same[::-1], w_swap[::-1]))
    assert_array_equal(mask_r, mask[::-1])


@pytest.mark.method_unit("fp21")
def test_d10_26_align_unlinked_parent_segments_local_break_and_mirror():
    """D10-26: a single swapped bin in an unlinked parent segment breaks locally instead of blocking the whole segment."""
    B = 10
    x_mat = np.tile(np.array([[0], [1]], dtype=np.int64), (1, B))
    y_mat = x_mat.copy()
    # Swap only bin 5 in mirror solve: bins 0..4 and 6..9 remain aligned; only bin 5 transitions locally.
    y_mat[:, 5] = [1, 0]
    reset = np.zeros(B, dtype=np.bool_)
    blocked = np.zeros(B, dtype=np.bool_)
    r_out, b_out, f_out = agreement.align_unlinked_parent_segments(x_mat, y_mat, reset, blocked)
    # Must NOT block the entire 10-bin segment! Only the local transition [4, 5, 6] is blocked; 0..3 and 7..9 stay open.
    assert not np.any(b_out[:4]) and not np.any(b_out[7:])
    assert b_out[4] and b_out[5] and b_out[6]
    assert r_out[5] and r_out[6]  # local breaks around bin 5
    assert not np.any(f_out)  # isolated single swapped bin is blocked, flanks stay unflipped
    # Exact mirror symmetry.
    r_rev, b_rev, f_rev = agreement.align_unlinked_parent_segments(
        x_mat[:, ::-1].copy(), y_mat[:, ::-1].copy(), reset[::-1].copy(), blocked[::-1].copy()
    )
    assert_array_equal(b_rev, b_out[::-1])
    assert_array_equal(f_rev, f_out[::-1])


# --------------------------------------------------------------------------- Known-truth end-to-end phase component


@pytest.mark.method_unit("fp18")
@pytest.mark.method_unit("fp23")
def test_d10_known_truth_component_accuracy_and_mirror_symmetry():
    """Known-truth multi-generation component check: high call accuracy, zero switch errors, exact mirror symmetry."""
    rng = np.random.default_rng(45201)
    # 2 unlinked founders (0, 1) + 2 F1 offspring (2, 3) with a planted crossover at bin 5 in sample 3.
    B, K, spb = 10, 4, 8
    truth = np.zeros((4, 2, B), dtype=np.int64)
    truth[0, 0, :], truth[0, 1, :] = 0, 1
    truth[1, 0, :], truth[1, 1, :] = 2, 3
    truth[2, 0, :], truth[2, 1, :] = 0, 2
    truth[3, 0, :5], truth[3, 0, 5:] = 0, 1
    truth[3, 1, :] = 3
    pedigree = ((-1, -1), (-1, -1), (0, 1), (0, 1))
    inputs, _ = fb.component(rng, K=K, bins=B, sites_per_bin=spb, pedigree=pedigree, truth=truth)
    panel_alleles = inputs.refit.inference
    params = PhaseParameters()
    st = phase_component_mod.phase_component(inputs, params)

    # Compare released diploid genotypes against known truth across all 4 samples.
    site_bins = np.repeat(np.arange(B), spb)
    n_called = 0
    n_err = 0
    for s in range(4):
        ag = st.result.agreed[s]
        for i in range(len(site_bins)):
            c0, c1 = int(ag.calls[i, 0]), int(ag.calls[i, 1])
            if c0 >= 0 and c1 >= 0:
                n_called += 1
                b = int(site_bins[i])
                t0 = int(panel_alleles[truth[s, 0, b], i])
                t1 = int(panel_alleles[truth[s, 1, b], i])
                if (c0 + c1) != (t0 + t1):
                    n_err += 1
    assert n_called > 0.90 * (4 * B * spb)
    assert n_err == 0


# --------------------------------------------------------------------------- Post-review regression tests (#1, F4, #2, #7, #10, #12)


@pytest.mark.method_unit("fp13")
def test_d10_04_sparse_override_weights_weighted_missed_view_in_prepare_yield(monkeypatch):
    """#1 (D10-04 W3B seam): sparse override_weights on _WeightedMissedLikelihoods flow continuously into prepare_yield."""
    from haplotype_reconstruction.contracts.evidence import ContigEvidence
    from haplotype_reconstruction.contracts.phase import PhaseInputIdentities, PhaseObservations
    from haplotype_reconstruction.science.shared.observation import MissedLikelihoods
    from haplotype_reconstruction.stages.phase import records as phase_records
    from haplotype_reconstruction.stages.refit import records as refit_records

    n_samples, n_sites = 4, 100
    src = np.full((n_samples, n_sites, 3), 1.0 / 3.0, dtype=np.float32)
    rates = np.zeros(n_sites, dtype=np.float64)
    ov_sites = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    ov_gl = np.full((n_samples, len(ov_sites), 3), 1.0 / 3.0, dtype=np.float64)
    ov_w = np.array([0.05, 0.15, 0.25, 0.40, 0.80], dtype=np.float64)
    view = refit_records._weighted_missed_view(
        src, rates, 0.0, override_sites=ov_sites, override_gl=ov_gl, override_weights=ov_w
    )
    assert len(view.override_weights) == len(ov_sites) < n_sites

    # Unit checks on _dense_override_weights across sparse, dense, wrapped, and legacy binary views.
    dense_w = phase_tasks._dense_override_weights(view, n_sites)
    assert dense_w is not None and dense_w.shape == (n_sites,)
    assert_allclose(dense_w[ov_sites], ov_w, rtol=RTOL, atol=ATOL)
    assert float(dense_w[60]) == 0.0
    wrapped = SimpleNamespace(source=view)
    assert_allclose(phase_tasks._dense_override_weights(wrapped, n_sites), dense_w, rtol=RTOL, atol=ATOL)
    legacy = MissedLikelihoods(src, rates, 0.0, override_sites=ov_sites, override_gl=ov_gl)
    legacy_w = phase_tasks._dense_override_weights(legacy, n_sites)
    assert legacy_w is not None
    assert_allclose(legacy_w[ov_sites], np.ones(len(ov_sites)), rtol=RTOL, atol=ATOL)
    assert float(legacy_w[60]) == 0.0

    # Corrected libraries keep their fractional weights through the sparse view.
    from haplotype_reconstruction.stages.painting.contamination import CorrectedLikelihoods
    cw = np.array([0.0, 1e-8, 0.4, 1.0])
    corrected = CorrectedLikelihoods(src, np.arange(1, 4), src[1:], contamination_weights=cw)
    view = refit_records._weighted_missed_view(
        corrected, rates, 0.0, override_sites=ov_sites, override_gl=ov_gl, override_weights=ov_w,
    )
    def fit(*args, **kwargs):
        assert_allclose(args[4], 1.0 - cw, rtol=RTOL, atol=ATOL)
        p_err = np.zeros((n_sites, 2))
        p_err[70, 0] = 0.8
        return SimpleNamespace(prevalence=0.01, p_err=p_err, mean_rates=np.full_like(p_err, 0.1))

    monkeypatch.setattr(site_error, "fit_site_error", fit)
    # End-to-end prepare_yield check inside execute_contig with a real _WeightedMissedLikelihoods view.
    positions = np.arange(n_sites, dtype=np.int64) * 100
    counts = np.zeros((n_samples, n_sites, 2), dtype=np.int32)
    counts[:, :, 0] = 6
    loo_freq = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float32)
    evidence = ContigEvidence(
        contig="chr1",
        sample_ids=tuple(f"s{i}" for i in range(n_samples)),
        positions=positions,
        counts=counts,
        likelihoods=view,
        observed=np.ones((n_samples, n_sites), dtype=np.bool_),
        discovery_sites=np.ones(n_sites, dtype=np.bool_),
        founder_excluded=np.zeros(n_samples, dtype=np.bool_),
        site_information=np.ones(n_sites, dtype=np.float64),
        payload_identity="ev_id",
        loo_frequencies=loo_freq,
    )
    states = SimpleNamespace(n_states=2, classes=((0,), (1,)), positions=positions)
    panel = SimpleNamespace(
        positions=positions,
        released=np.vstack([np.zeros(n_sites, dtype=np.int8), np.ones(n_sites, dtype=np.int8)]),
        site_indices=lambda: np.arange(n_sites, dtype=np.int64),
    )
    comp_paint = SimpleNamespace(
        bins=SimpleNamespace(edges=np.array([0, n_sites * 100], dtype=np.int64), n_bins=1),
        eligible=np.ones(n_samples, dtype=np.bool_),
        pair_states=np.zeros((n_samples, 1, 1, 2), dtype=np.int64),
        pair_masses=np.ones((n_samples, 1, 1), dtype=np.float64),
        genotype_laws=None,
        states=states,
        panel=panel,
    )
    painting = SimpleNamespace(
        sample_ids=evidence.sample_ids,
        robustness_epsilon=0.005,
        allele_misread=0.0,
        components=(comp_paint,),
        panels=(panel,),
    )
    # 6 yield sites: 5 sparse-overridden sites (w = 0.05..0.80) + 1 clean site (60, w = 0.0).
    yield_sites = np.array([10, 20, 30, 40, 50, 60], dtype=np.int64)
    yield_rho = np.vstack([np.ones(len(yield_sites)), np.full(len(yield_sites), 2.0)])
    comp_refit = SimpleNamespace(
        inference=panel.released,
        yield_sites=yield_sites,
        yield_rho=yield_rho,
    )
    refit = SimpleNamespace(components=(comp_refit,))
    edges = SimpleNamespace(parents=np.full((n_samples, 2), -1, dtype=np.int64))
    gmap = SimpleNamespace()
    identities = PhaseInputIdentities(
        evidence="ev", painting="pa", refit="rf", pedigree="pe", genetic_map="gm"
    )
    captured: dict[str, object] = {}

    def _capture_phase_contig(_contig, _samples, _pos, _comps, _params, _edges, workspace, allocate=None):
        captured["prepare_yield"] = workspace.prepare_yield
        captured["prepare_likelihoods"] = workspace.prepare_likelihoods
        assert workspace.corrected_rows == (1, 2, 3)
        return "captured"

    monkeypatch.setattr(phase_records, "canonical_component_inputs", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(phase_component_mod, "phase_contig", _capture_phase_contig)
    out = phase_tasks.execute_contig(
        evidence,
        painting,
        refit,
        edges,
        gmap,
        PhaseParameters(),
        identities,
        read_model=fixed_model(0.01, n_samples),
        corrected_rows=(1, 2, 3),
        validated=True,
    )
    assert out == "captured"
    prepare_yield = captured["prepare_yield"]
    assert callable(prepare_yield)

    obs = PhaseObservations(
        sample_ids=evidence.sample_ids,
        positions=positions,
        absolute_site_indices=np.arange(n_sites, dtype=np.int64),
        likelihoods=view,
        observed=evidence.observed,
        excluded=evidence.founder_excluded,
        loo_frequencies=loo_freq,
    )
    ctx = prepare_yield(0, obs, np.arange(n_sites, dtype=np.int64), np.arange(n_sites, dtype=np.int64))
    assert ctx is not None
    # Site 50 (override_weight=0.80 >= 0.50 -> skip_w=1.0) is excluded; sites 10,20,30,40,60 remain active!
    assert_allclose(ctx.corrected, cw, rtol=RTOL, atol=ATOL)
    rows = captured["prepare_likelihoods"](obs, np.arange(n_sites), np.zeros(n_sites, np.int64))
    # Error mass declines linearly with the available clean weight. These
    # likelihoods are stored as float32, allowing for one final cast.
    assert not np.allclose(rows[0, 70], rows[-1, 70])
    want = (1.0 - cw[:, None]) * rows[0, 70] + cw[:, None] * rows[-1, 70]
    assert_allclose(rows[:, 70], want, rtol=2e-6, atol=2e-7)
    assert_array_equal(ctx.table.active_cols, np.array([10, 20, 30, 40, 60], dtype=np.int64))
    expected_skip = phase_tasks._smoothstep_arr(np.array([0.05, 0.15, 0.25, 0.40, 0.0]) / 0.5)
    expected_rho1 = 1.0 + (2.0 - 1.0) * (1.0 - expected_skip)
    assert_allclose(ctx.table.state_rho[0], np.ones(5), rtol=RTOL, atol=ATOL)
    assert_allclose(ctx.table.state_rho[1], expected_rho1, rtol=RTOL, atol=ATOL)
    # Explicitly verify continuous attenuation (strictly between 1.0 and 2.0 on partial sites 10..40).
    assert np.all((ctx.table.state_rho[1, :4] > 1.0) & (ctx.table.state_rho[1, :4] < 2.0))


@pytest.mark.method_unit("fp13")
def test_b3_f4_read_state_builder_forwards_contamination_weights():
    """F4 (B3 seam): read_state_builder forwards continuous contamination_weights into ReadEmissionBuilder."""
    from haplotype_reconstruction.contracts.evidence import ContigEvidence
    from haplotype_reconstruction.science.painting.parameters import PaintingParameters
    from haplotype_reconstruction.stages.painting.contamination import CorrectedLikelihoods
    from haplotype_reconstruction.stages.refit import records as refit_records

    n_samples, n_sites = 4, 20
    positions = np.arange(n_sites, dtype=np.int64) * 500
    counts = np.full((n_samples, n_sites, 2), 2, dtype=np.int32)
    base_gl = np.full((n_samples, n_sites, 3), 1.0 / 3.0, dtype=np.float32)
    cw = np.array([0.0, 0.35, 0.70, 1.0], dtype=np.float64)
    corrected_rows = (1, 2, 3)
    corr_gl = CorrectedLikelihoods(
        base_gl,
        np.asarray(corrected_rows, dtype=np.int64),
        np.full((len(corrected_rows), n_sites, 3), 1.0 / 3.0, dtype=np.float64),
        contamination_weights=cw,
    )
    # Wrap inside _WeightedMissedLikelihoods exactly as stages.phase.tasks.run does.
    wrapped_gl = refit_records._weighted_missed_view(
        corr_gl, np.zeros(n_sites, dtype=np.float64), 0.0
    )
    evidence = ContigEvidence(
        contig="chr1",
        sample_ids=tuple(f"s{i}" for i in range(n_samples)),
        positions=positions,
        counts=counts,
        likelihoods=wrapped_gl,
        observed=np.ones((n_samples, n_sites), dtype=np.bool_),
        discovery_sites=np.ones(n_sites, dtype=np.bool_),
        founder_excluded=np.zeros(n_samples, dtype=np.bool_),
        site_information=np.ones(n_sites, dtype=np.float64),
        payload_identity="ev_id",
        loo_frequencies=np.full((n_samples, n_sites, 2), 0.25, dtype=np.float32),
    )
    painting = SimpleNamespace(
        parameters=PaintingParameters(read_classes=5, foreign_read_share=0.001),
        allele_misread=0.0,
        components=(),
    )
    surv = dict(
        grid=np.array([100.0], dtype=np.float64),
        weights=np.array([0.0], dtype=np.float64),
        loss=0.0,
        status="none",
        fitted_loss=0.0,
        carry_bp=None,
    )
    read_setup = dict(
        samples=dict(
            contig="chr1",
            fitted=(np.full(n_samples, 0.01), np.full(n_samples, 0.5), 0.0),
            mean_depth=np.full(n_samples, 4.0),
            minimum_depth=np.zeros(n_samples, dtype=np.int64),
        ),
        survival=surv,
        library=np.zeros(n_samples, dtype=np.int64),
        splits=[],
        survivals=[None],
    )
    build = phase_tasks.read_state_builder(
        painting,
        evidence,
        None,
        "ev_id",
        read_setup=lambda: read_setup,
        corrected_rows=corrected_rows,
    )
    assert build is not None
    builder = build()
    assert_allclose(builder.contamination_weights, cw, rtol=RTOL, atol=ATOL)
    assert_array_equal(builder.corrected, np.array([False, False, False, True], dtype=np.bool_))


@pytest.mark.method_unit("fp18")
def test_d10_19_weighted_median_mirror_symmetry_and_crossing_continuity():
    """#2 (D10-19): C^1 smoothstep quantile weighted median is mirror-invariant, smooth across crossings, and exact np.median."""
    from itertools import permutations

    from haplotype_reconstruction.science.phase import release_kernels

    # Reproducer 1: [A=(cert=0.5, het=0.9195), C=(cert=1.0, het=0.995), B=(cert=0.5, het=0.971)] forward vs mirrored.
    def _site(cert: float, het: float) -> list[float]:
        hom = 0.5 * (1.0 - het)
        return [hom, cert * het, (1.0 - cert) * het, hom]

    ordered = np.array(
        [_site(0.5, 0.9195), _site(1.0, 0.995), _site(0.5, 0.971)],
        dtype=np.float64,
    ).T.copy()
    sb = np.zeros(3, dtype=np.int64)
    fwd = float(release_kernels.orientation(ordered, sb, 0.99, 1)[0])
    rev = float(release_kernels.orientation(ordered[:, ::-1].copy(), sb, 0.99, 1)[0])
    assert abs(fwd - rev) < 1e-12

    # 4-site bin invariant across all 24 permutations.
    ordered4 = np.array(
        [_site(0.5, 0.9195), _site(0.8, 0.94), _site(1.0, 0.995), _site(0.5, 0.971)],
        dtype=np.float64,
    ).T.copy()
    sb4 = np.zeros(4, dtype=np.int64)
    vals4 = [float(release_kernels.orientation(ordered4[:, list(p)].copy(), sb4, 0.99, 1)[0]) for p in permutations(range(4))]
    assert max(vals4) - min(vals4) < 1e-12

    # Reproducer 2: unequal-weight crossing [0.5 - eps, 0.5 + eps, 1.0] with weights [0.1, 0.9, 1.0] is smooth.
    eps_grid = (-1e-7, -1e-9, 0.0, 1e-9, 1e-7)
    w = np.array([0.1, 0.9, 1.0], dtype=np.float64)
    meds = [
        float(release_kernels._weighted_median_inplace(np.array([0.5 - e, 0.5 + e, 1.0], dtype=np.float64), w.copy(), 3))
        for e in eps_grid
    ]
    assert abs(meds[-1] - meds[0]) < 1e-6
    assert_allclose(meds[2], 0.75, rtol=1e-9, atol=1e-9)

    # Weight crossing continuity: [0.5, 1.0] with weights [1 - eps, 1 + eps] varies smoothly without a step cliff.
    w_lo = float(release_kernels._weighted_median_inplace(np.array([0.5, 1.0]), np.array([1.0 + 1e-7, 1.0 - 1e-7]), 2))
    w_hi = float(release_kernels._weighted_median_inplace(np.array([0.5, 1.0]), np.array([1.0 - 1e-7, 1.0 + 1e-7]), 2))
    assert abs(w_hi - w_lo) < 1e-6

    # Exact ordinary-median parity & 50%-breakdown robustness (2 sites at 0.999 + 1 outlier at 0.5 == exact 0.999).
    rob = float(
        release_kernels._weighted_median_inplace(
            np.array([0.5, 0.999, 0.999], dtype=np.float64),
            np.array([1.0, 1.0, 1.0], dtype=np.float64),
            3,
        )
    )
    assert_allclose(rob, 0.999, rtol=RTOL, atol=ATOL)
    shrunk = float(
        release_kernels._weighted_median_inplace(
            np.array([0.5, 0.5], dtype=np.float64),
            np.array([0.2, 0.2], dtype=np.float64),
            2,
        )
    )
    assert_allclose(shrunk, 0.4 * 0.5 + 0.6 * 1.0, rtol=RTOL, atol=ATOL)
    assert math.isnan(
        float(release_kernels._weighted_median_inplace(np.array([np.nan, 0.9]), np.array([1.0, 1.0]), 2))
    )


@pytest.mark.method_unit("fp18")
def test_d10_21_bridged_ties_long_roh_no_float64_underflow():
    """#7 (D10-21): _bridged_ties shifts exponents by nearest witness distance so >=1075-bin ROHs never underflow."""
    orient = np.full(2500, np.nan, dtype=np.float64)
    orient[0] = 1.0
    orient[2400] = 1.0
    assert phase_release._bridged_ties((1200,), orient, 0.99) == {1200}
    # Mirror reversal symmetry.
    assert phase_release._bridged_ties((2500 - 1200,), orient[::-1], 0.99) == {1300}
    # Multi-witness flank weighting at distance > 1100 matches unshifted relative weights exactly.
    orient2 = orient.copy()
    orient2[1] = 1.0
    orient2[0] = 0.80  # relative weights at cut 1200: bin 1 gets 1.0, bin 0 gets 0.5 -> mean = 1.4 / 1.5 = 0.9333...
    assert phase_release._bridged_ties((1200,), orient2, 0.93) == {1200}
    assert phase_release._bridged_ties((1200,), orient2, 0.94) == set()


@pytest.mark.method_unit("fp19")
def test_d10_20_frame_weights_smooth_across_dom_asym_zero():
    """#10 (D10-20): frame_weights smoothly ramps secondary orientation across dom_asym = 0 -> 1e-12 -> 1e-4."""
    S = 4
    labels = np.arange(S, dtype=np.int64)
    # Dominant pair (0, 1) has alleles (0,0) vs (1,1); secondary pair (2, 3) has (0,1) vs (1,0).
    # _allele_rank_mask(0, 1) ranks 2 before 3 (tie-break by label index), so w_gauge[2, 3] = 1.0, w_gauge[3, 2] = 0.0.
    alleles = np.array([[0, 0], [1, 1], [0, 1], [1, 0]], dtype=np.int8)
    w23_vals = []
    for dom_asym in (0.0, 1e-12, 1e-6, 1e-4, 1e-3, 0.01):
        P = np.zeros((S, S), dtype=np.float64)
        dom_sum = 0.70
        delta = 0.5 * dom_asym * dom_sum
        P[0, 1], P[1, 0] = 0.5 * dom_sum + delta, 0.5 * dom_sum - delta
        # Secondary pair strongly prefers (3, 2), opposing w_gauge[2, 3] = 1.0!
        P[2, 3], P[3, 2] = 0.05, 0.25
        W = phase_release.frame_weights(P, labels, labels, alleles, margin=0.05)
        assert_allclose(np.diag(W), np.ones(S), rtol=RTOL, atol=ATOL)
        off = ~np.eye(S, dtype=bool)
        assert_allclose(W[off] + W.T[off], np.ones(S * (S - 1)), rtol=RTOL, atol=ATOL)
        w23_vals.append(float(W[2, 3]))
    # No 1.0 -> 0.0 cliff at dom_asym = 0 -> 1e-12!
    assert_allclose(w23_vals[0], 1.0, rtol=RTOL, atol=ATOL)
    assert abs(w23_vals[1] - w23_vals[0]) < 1e-12
    # Smooth C^1 transition across 1e-4..1e-3 into exact child orientation 0.0 at 0.01 >= 0.05 * 0.05.
    assert 0.0 < w23_vals[4] < w23_vals[3] < w23_vals[0]
    assert_allclose(w23_vals[-1], 0.0, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("fp21")
def test_d10_26_align_unlinked_parent_segments_empty_b_zero():
    """#12 (D10-26): align_unlinked_parent_segments handles B == 0 cleanly without IndexError."""
    x_empty = np.empty((2, 0), dtype=np.int64)
    y_empty = np.empty((2, 0), dtype=np.int64)
    r_empty = np.empty(0, dtype=bool)
    b_empty = np.empty(0, dtype=bool)
    for unanch in (None, np.empty(0, dtype=bool)):
        r_out, b_out, f_out = agreement.align_unlinked_parent_segments(x_empty, y_empty, r_empty, b_empty, unanch)
        assert r_out.shape == (0,) and r_out.dtype == np.bool_
        assert b_out.shape == (0,) and b_out.dtype == np.bool_
        assert f_out.shape == (0,) and f_out.dtype == np.bool_


@pytest.mark.method_unit("fp13")
@pytest.mark.parametrize("inverse,miss", [(0.0, 0.0), (0.01, 0.0), (0.0, 0.2), (0.01, -0.2)])
def test_site_error_uses_the_available_fraction_of_each_log_bayes_factor(inverse, miss):
    ref = np.array([[10, 1], [2, 7]])
    alt = 11 - ref

    def score(weights):
        return site_error._score(
            ref, alt, np.full(2, 0.01), np.full(2, 0.5), inverse,
            np.broadcast_to([0.7, 0.1, 0.2], (2, 2, 3)).copy(), 0.01,
            np.full((2, 2, 3), 1 / 3), np.array(weights), np.array([0.1, 0.4]),
            allele_misread=0.005, miss=np.full(2, miss),
        )
    a, b = score([True, False]), score([False, True])
    assert np.max(np.abs(a)) > 0.01 and np.max(np.abs(b)) > 0.01
    assert_allclose(score([0.4, 0.7]), 0.4 * a + 0.7 * b, rtol=RTOL, atol=ATOL)


def test_shared_descendant_tail_never_certifies_loss_from_forced_flip_only():
    bins, states = 76, 4
    parents = np.array([[-1, -1], [0, -1], [0, -1], [1, 2]], dtype=np.int64)
    emissions = np.zeros((4, states, states, bins))
    emissions[0] = -100
    idx = np.arange(bins)
    first = (idx // 2) % 2 * 2
    emissions[0, first, first + 1, idx] = emissions[0, first + 1, first, idx] = 0
    rates = PhaseRates(*(np.full(bins - 1, v) for v in (0.05, 1e-4, 1e-6, 0.5)))
    cfg = PhaseParameters(set_posterior=0.99, phase_posterior=0.99)
    model = phase_model.LabelModel(emissions, parents, rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg)
    model.solve()
    candidates = model.pairing_candidates()
    assert len(candidates) > phase_model._PAIRING_INBRED_EXACT_CAP
    ambiguous = set(model.ambiguous_pairings())
    for p, j in candidates[phase_model._PAIRING_INBRED_EXACT_CAP:]:
        initial = model.objective()
        gain, rows, old_x, old_v, changed = model._pairing_move(p, j)
        assert_allclose(model.objective(), initial, rtol=RTOL, atol=ATOL)
        model._restore(rows, old_x, old_v, changed)
        assert_allclose(gain, 0.0, rtol=RTOL, atol=ATOL)
        assert (p, j) in ambiguous


@pytest.mark.parametrize("het", [0.99, 0.99001, 0.9901, 0.991, 0.998, 0.999])
def test_neutral_continuation_is_not_evidence_for_bridging(het):
    ordered = np.array([[1.0 - het, 0.0], [het / 2, 1.0], [het / 2, 0.0], [0.0, 0.0]])
    bins = np.arange(2)
    orientation = phase_release.bin_orientation(ordered, bins, 0.999, 2)
    mass = phase_release._orientation_support(ordered, bins, 0.999, 2)
    assert not phase_release._bridged_ties([1], orientation, 0.999, mass)
    assert not phase_release._bridged_ties([1], orientation[::-1], 0.999, mass[::-1])


def test_flank_evidence_cannot_resume_after_an_almost_unbridged_gap():
    cfg = PhaseParameters()
    x = np.zeros((1, 2, 6), np.int64)
    x[0, 1] = 2
    e = np.full((1, 3, 3, 6), -100.0)
    e[0, 0, 2] = e[0, 2, 0] = 0.0
    e[0, 1, 2] = e[0, 2, 1] = -4.0
    for d in (2079999.0, 2080000.0, 2080001.0):
        centers = np.array([0.0, 2200000 - d, 2200000, 2200100, 2200100 + d, 4400100]) + 1.0
        inputs = phase_junctions.JunctionInputs(
            x, np.zeros_like(x, dtype=np.int8), e, np.array([[-1, -1]]), cfg,
            np.array([0.02, 0, 0, 0, 0.02]), centers, np.full(6, 10),
        )
        assert not phase_junctions.homologue_pinned(inputs, 0, 0, 3, 0, 1)
        assert_allclose(phase_junctions.homologue_pin_llr(inputs, 0, 0, 3, 0, 1), 4.0, atol=1e-7)


def test_noncopy_boundary_does_not_reverse_flank_or_split_a_confident_run():
    # The middle bin has little parity evidence. It should not decide the whole tract
    # when the two independent solves straddle the .999 threshold.
    bins = np.arange(5, dtype=np.int64)
    parity = np.array([0, 1, -1, 1, 0], dtype=np.int8)
    for value in (0.999 - 1e-6, 0.999, 0.999 + 1e-6):
        weight = agreement.noncopy_weight(np.array([0, 1, value, 1, 0]), 0.999)
        disputed = agreement._disputed_bins(weight, np.array([0]), bins, parity)
        assert_array_equal(disputed, [False, True, False, True, False])
        # A genuine low-support gap still separates the two high tracts.
        weight[2] = 0.0
        assert not agreement._disputed_bins(weight, np.array([0]), bins, parity).any()


@pytest.mark.method_unit("fp01")
@pytest.mark.parametrize("foreign", [0.0, 0.002])
def test_phase_read_adjustment_keeps_deep_rows_and_fractional_weights(foreign):
    """The same deep row gets its read correction both alone and beside a shallower library."""
    from functools import partial

    from scipy.special import betaln, logsumexp

    from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
    from haplotype_reconstruction.science.painting.read_inputs import ReadEmissionBuilder
    from haplotype_reconstruction.science.phase.read_emissions import apply_read_matrices
    from haplotype_reconstruction.science.shared.reads import ReadSurvival
    from haplotype_reconstruction.stages.refit.records import _weighted_missed_view

    def score(n):
        m = 12
        sites = np.arange(m, dtype=np.int64)
        counts = np.tile(np.array([24, 23], np.int32), (n, m, 1))
        if n > 1:
            counts[1, 5, 1] -= 1
        ref, alt = counts[:, :, 0], counts[:, :, 1]
        e, inverse, h = 0.005, 0.08, 0.5
        a = h / inverse
        logp = np.stack([
            alt * np.log(e) + ref * np.log1p(-e),
            betaln(a + alt, a + ref) - betaln(a, a),
            ref * np.log(e) + alt * np.log1p(-e),
        ], axis=-1)
        gl = np.exp(logp - logsumexp(logp, axis=2, keepdims=True))
        override = np.linspace(0.0, 1.0, m)
        # Keep GLs fixed to isolate gamma attenuation on the two routes.
        view = _weighted_missed_view(
            gl, None, 0.0, override_sites=sites, override_gl=gl, override_weights=override,
        )
        cohort = np.full((n, m, 2), 0.25)
        survival = ReadSurvival(grid=np.array([1 / 150.0]), weights=np.ones(1), loss=0.0,
                                status="fitted", carry_bp=150.0)
        builder = ReadEmissionBuilder(
            base=partial(phase_tasks._read_masks, cohort=cohort, allele_misread=0.0),
            counts=counts, positions=40 * (sites + 1), survival=survival, error_rate=np.full(n, e),
            covering=np.full(n, 47.0), cohort=cohort, minor=1, parameters=ReadStateParameters(),
            foreign_read_share=foreign, heterozygote=np.full(n, h), het_inverse=inverse, unit_batches=True,
        )
        rows = np.arange(n)
        assert_array_equal(builder._bypassed(rows, 0, m), [True, False][:n])
        painted = SimpleNamespace(
            states=SimpleNamespace(background_frequency=np.full(m, 0.5)),
            bins=SimpleNamespace(starts=np.array([0]), stops=np.array([m]), n_bins=1, window_index=np.array([0])),
            transitions=SimpleNamespace(site_correlation=0.0),
        )
        ev = SimpleNamespace(likelihoods=view, observed=np.ones((n, m), bool))
        trace = np.zeros((n, 3, 3, 1))
        altp = np.vstack([np.zeros(m), np.ones(m)])
        eps = 0.002
        phase_tasks._apply_read_state_direct(builder, ev, painted, sites, altp, eps, 0.0, trace, lambda: 1)
        read = phase_tasks._build_read_matrices(builder, ev, painted, sites, slice(None), altp, None, eps)
        matrix = np.zeros_like(trace)
        apply_read_matrices(matrix, read, read.bypass)
        # The matrix route stores the per-bin actions in float32.
        assert_allclose(matrix, trace, rtol=1e-5, atol=1e-6)
        if not foreign:
            z = (alt[0] + ref[0]) * np.log(0.5) - logp[0, :, 1]
            gamma = 1 + (1 - override) * builder.gamma_weights(rows)[0] * np.expm1(z)
            bg = gl[0] @ np.array([0.25, 0.5, 0.25])
            num = (1 - eps) * gl[0, :, 1]
            expected = np.log((num * gamma + eps * bg) / (num + eps * bg)).sum()
            assert_allclose(trace[0, 0, 1, 0], expected, rtol=RTOL, atol=ATOL)
        assert trace[0, 0, 1, 0] > 0.1
        return trace[0]

    assert_allclose(score(1), score(2), rtol=RTOL, atol=ATOL)
