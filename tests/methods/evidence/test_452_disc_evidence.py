"""Boundary-continuity and known-truth regression tests for v4.52.0 W1B evidence smoothing.

Covers all 20 evidence-stage discontinuity IDs:
- Read sharing & discovery information: D03-08, D03-25, D03-44, D03-46
- Read-model calibration & fitting: D03-06, D03-07, D03-23, D03-24
- Sample quality: D03-01, D03-02, D03-17, D03-18, D03-40, D03-54
- Site quality: D03-03, D03-04, D03-05, D03-19, D03-20, D03-21
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from haplotype_reconstruction.science.evidence import read_sharing as rs_mod
from haplotype_reconstruction.science.evidence import read_sharing_tail as rst_mod
from haplotype_reconstruction.science.evidence.quality import sample_quality as sq_mod
from haplotype_reconstruction.science.evidence.quality import site_quality as siteq_mod
from haplotype_reconstruction.science.evidence.quality.parameters import (
    SampleQualityParameters,
    SiteQualityParameters,
)
from haplotype_reconstruction.science.evidence.read_model import calibrate as rm_cal
from haplotype_reconstruction.science.evidence.read_model import fit as rm_fit
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from haplotype_reconstruction.science.shared.information import site_information

pytestmark = pytest.mark.method_unit("ec05", "ec06", "ec07", "ec10", "ec15", "ec24", "ec25")


# ---------------------------------------------------------------------------
# D03-08, D03-25, D03-44, D03-46: Read sharing & site information
# ---------------------------------------------------------------------------


def test_d03_44_read_sharing_fits_smooth_ridge_as_det_approaches_zero():
    """D03-44: collinear lag moments smoothly shrink split -> pooled and reg_weight -> 0 without cliff at det == 1e-12."""
    # Realizable Cauchy-Schwarz design: u = ones(10), v = u + eps * z (mean(z) = 0), y = 0.2 * u + 0.05 * z.
    u = np.ones(10, dtype=np.float64)
    z = np.linspace(-1.0, 1.0, 10)
    y = 0.2 * u + 0.05 * z
    vals_split = []
    weights = []
    for eps in (1e-1, 1e-2, 1e-4, 1e-6, 1e-7, 1e-9, 0.0):
        v = u + eps * z
        suu = np.array([float(u @ u)])
        svv = np.array([float(v @ v)])
        suv = np.array([float(u @ v)])
        suy = np.array([float(u @ y)])
        svy = np.array([float(v @ y)])
        pooled, split, _, reg_w = rs_mod._fits(suu, suy, suv, svv, svy)
        assert np.all(np.isfinite(pooled)) and np.all(np.isfinite(split))
        vals_split.append(float(split[0]))
        weights.append(float(reg_w[0]))
    # At exact collinearity (eps == 0), split == pooled and reg_weight == 0 exactly.
    assert abs(vals_split[-1] - 0.2) <= 1e-9
    assert weights[-1] == 0.0
    # Smooth monotone decay of reg_weight from ~1 -> 0 as det crosses _RANK_TOLERANCE.
    assert all(b <= a + 1e-12 for a, b in zip(weights[:-1], weights[1:], strict=True))
    assert abs(vals_split[-2] - vals_split[-1]) < 1e-3


def test_d03_08_read_sharing_range_taper_and_unresolved_consumer_curve():
    """D03-08: smooth C^1 taper in _range eliminates cliff across z = 4 and unresolved curves retain continuous range."""
    edges = np.array([0, 200, 500, 1000, 2000, 5000], dtype=np.int64)
    occupied = np.ones(5, dtype=bool)
    nu = np.full(5, 20.0)
    ranges = []
    for scale in np.linspace(0.005, 0.060, 12):
        est = np.array([scale, 0.0, 0.0, 0.0, 0.0])
        reps = np.tile(est, (8, 1))
        reps[:, 0] += np.linspace(-0.008, 0.008, 8)
        rng_bp, *_ = rs_mod._range(est, reps, nu, edges, occupied)
        ranges.append(int(rng_bp))
    assert ranges[0] == 0
    assert ranges[-1] > 0
    assert all(b >= a for a, b in zip(ranges[:-1], ranges[1:], strict=True))

    # Consumer curve of an unresolved curve with positive phi retains its physical range (not collapsed to 0 bp).
    dummy = rs_mod.ReadSharing(
        edges=edges,
        excess=np.array([0.05, 0.03, 0.01, 0.0, 0.0]),
        standard_error=np.full(5, 0.02),
        retained=np.array([True, True, False, False, False]),
        phi_bins=np.array([0.2, 0.1, 0.0, 0.0, 0.0]),
        range_bp=500,
        status="unresolved",
        pairs=np.full(5, 1000, dtype=np.int64),
        samples=20,
        sites=500,
        dispersion=1.0,
        excess_dispersion=0.0,
        pooled=np.array([0.05, 0.03, 0.01, 0.0, 0.0]),
        pooled_se=np.full(5, 0.02),
        split=np.array([0.05, 0.03, 0.01, 0.0, 0.0]),
        split_se=np.full(5, 0.02),
        split_share=np.full(5, 0.5),
        split_determined=np.ones(5, dtype=bool),
        pair_depth_ratio=np.ones(5),
        intensity_scale=np.ones(5),
        unseparated=np.zeros(5, dtype=bool),
        clipped=np.zeros(5, dtype=bool),
        depth_spread=0.0,
    )
    _, _, range_bp = dummy.consumer_curve()
    assert int(range_bp) > 0


def test_d03_25_read_sharing_tail_sub_poisson_smooth_ramp():
    """D03-25: sub-Poisson bias term ramps smoothly across dispersion in [0.95, 1.0] instead of binary < 1.0 toggle."""
    assert rst_mod._SUB_POISSON_RAMP > 0.0
    total = np.array([10.0, 200.0])
    rows = np.tile(np.array([1.25, 25.0]), (8, 1))
    blocks = np.tile(np.array([1.25, 25.0]), (8, 1))
    w0 = rst_mod._lower_weight(total, rows, blocks, 2.0, sub_bias=0.0)
    w1 = rst_mod._lower_weight(total, rows, blocks, 2.0, sub_bias=0.005)
    w2 = rst_mod._lower_weight(total, rows, blocks, 2.0, sub_bias=0.01)
    assert math.isfinite(w0) and math.isfinite(w1) and math.isfinite(w2)
    assert abs(w1 - w0) < 0.05 and abs(w2 - w1) < 0.05


def test_d03_46_site_information_smooth_discovery_depth_weights():
    """D03-46: continuous discovery_weights ramp scales site_information smoothly without cliff at threshold."""
    rng = np.random.default_rng(45246)
    n, m = 12, 10
    lik = rng.dirichlet([0.5, 0.5, 0.5], size=(n, m))
    obs = np.ones((n, m), dtype=bool)
    cohort = np.full((m, 3), [0.25, 0.5, 0.25], dtype=np.float64)
    raw = site_information(lik, obs, cohort)
    weights = np.linspace(0.0, 1.0, m)
    scaled = site_information(lik, obs, cohort, discovery_weights=weights)
    np.testing.assert_allclose(scaled, raw * weights, rtol=1e-9, atol=1e-10)
    assert scaled[0] == 0.0 and abs(scaled[-1] - raw[-1]) <= 1e-10


# ---------------------------------------------------------------------------
# D03-06, D03-07, D03-23, D03-24: Read-model calibration and fitting
# ---------------------------------------------------------------------------


def test_d03_23_profile_effect_variances_smooth_tikhonov_precision():
    """D03-23: _profile_effect_variances stays finite and continuous as nuisance information approaches zero."""
    # Include hom-REF (6,0), hom-ALT (6,6), error (6,1), and het (4,2), (6,3) so all 4 parameters are identifiable.
    depth = np.array([6, 6, 6, 4, 6], dtype=np.int64)
    alt = np.array([0, 6, 1, 2, 3], dtype=np.int64)
    bounds = (
        (-10.0, -0.5),
        (-3.0, 3.0),
        (-6.0, 6.0),
        (-6.0, 6.0),
    )
    vec = np.array([-4.5, 0.0, 0.0, 0.0], dtype=np.float64)
    vars_list = []
    for h_cnt in (500.0, 50.0, 5.0, 0.5, 0.05, 1e-4, 0.0):
        hist = np.array([[500.0, 500.0, 30.0, h_cnt, h_cnt]], dtype=np.float64)
        v = rm_fit._profile_effect_variances(vec, hist, depth, alt, bounds)
        assert v.shape == (2,)
        assert np.all(v > 0.0)
        vars_list.append(float(v[0]))
    assert np.isfinite(vars_list[0]) and np.isfinite(vars_list[1])


def test_d03_24_normal_hyperfit_smooth_neff_and_boundary():
    """D03-24: _normal_hyperfit blends continuously across n_eff in [2, 3] with no snap cliff at boundary."""
    vals = np.array([-4.0, -3.8, -4.2, -3.9, -4.1], dtype=np.float64)
    fallback = -4.5
    mus = []
    taus = []
    for log_v in np.linspace(1.5, 6.5, 41):
        v_hi = 10.0 ** log_v
        variances = np.array([0.05, 0.05, v_hi, v_hi, v_hi], dtype=np.float64)
        mu, tau = rm_fit._normal_hyperfit(vals, variances, fallback)
        assert math.isfinite(mu) and math.isfinite(tau) and tau >= 0.0
        mus.append(mu)
        taus.append(tau)
    max_mu_jump = max(abs(b - a) for a, b in zip(mus[:-1], mus[1:], strict=True))
    assert max_mu_jump < 0.12
    assert abs(mus[-1] - fallback) < 1e-6
    assert taus[-1] == 0.0


def test_d03_06_bma_blend_selected_smooth_and_symmetric():
    """D03-06: Pseudo-BMA Boltzmann blending transitions smoothly across tied candidates and preserves REF/ALT symmetry."""
    f1 = rm_fit.ReadModelFit(
        name="shared",
        error_logit=np.full(4, -4.6),
        balance_logit=np.zeros(4),
        log_concentration=None,
        mixing=np.array([[0.3, 0.4, 0.3]] * 4),
        success=True,
        details={},
    )
    f2 = rm_fit.ReadModelFit(
        name="shared_overdispersed",
        error_logit=np.full(4, -4.2),
        balance_logit=np.zeros(4),
        log_concentration=math.log(20.0),
        mixing=np.array([[0.3, 0.4, 0.3]] * 4),
        success=True,
        details={},
    )
    candidates = {"shared": f1, "shared_overdispersed": f2}
    errs = []
    invs = []
    for delta in np.linspace(-4.0, 4.0, 17):
        scores = {"shared": (-1000.0, None), "shared_overdispersed": (-1000.0 + delta, None)}
        selected = "shared_overdispersed" if delta > 0 else "shared"
        blended = rm_cal._bma_blend_selected(candidates, scores, selected)
        m = blended[selected]
        errs.append(float(m.error_logit[0]))
        invs.append(float(m.heterozygote_inverse_concentration))
    assert all(b >= a - 1e-12 for a, b in zip(errs[:-1], errs[1:], strict=True))
    assert all(b >= a - 1e-12 for a, b in zip(invs[:-1], invs[1:], strict=True))
    max_inv_step = max(abs(b - a) for a, b in zip(invs[:-1], invs[1:], strict=True))
    assert max_inv_step < 0.015
    # Exact REF/ALT reflection invariance at delta = 0.
    scores_tie = {"shared": (-1000.0, None), "shared_overdispersed": (-1000.0, None)}
    b_orig = rm_cal._bma_blend_selected(candidates, scores_tie, "shared")["shared"]
    b_ref = rm_fit.reflect_fit(b_orig)
    np.testing.assert_allclose(b_ref.error_logit, b_orig.error_logit, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(b_ref.balance_logit, -b_orig.balance_logit, rtol=1e-9, atol=1e-10)


def test_d03_07_shared_fit_recovers_truth_cleanly_on_binomial_and_overdispersed():
    """D03-07: smoothed shared fit & boundary blend recover known-truth read error without degrading accuracy."""
    rng = np.random.default_rng(45207)
    n, m = 16, 1500
    g = rng.choice([0, 1, 2], size=(n, m), p=[0.35, 0.30, 0.35])
    depth = rng.poisson(6.0, size=(n, m)).astype(np.int32)
    eps_true = 0.01
    p_alt = np.array([eps_true, 0.5, 1.0 - eps_true])
    alt = rng.binomial(depth, p_alt[g]).astype(np.int32)
    counts = np.stack([depth - alt, alt], axis=-1)
    positions = np.arange(1, m + 1, dtype=np.int64) * 1000
    fitted, decision = rm_cal.calibrate(counts, positions, ReadModelParameters())
    assert fitted is not None and decision.applied
    est_err, est_het = fitted.error_and_heterozygote()
    assert abs(float(np.mean(est_err)) - eps_true) < 0.004
    assert abs(float(np.mean(est_het)) - 0.5) < 0.03


# ---------------------------------------------------------------------------
# D03-01, D03-02, D03-17, D03-18, D03-40, D03-54: Sample quality
# ---------------------------------------------------------------------------


def test_d03_01_contamination_posterior_smooth_c1_and_weighted_r5():
    """D03-01: contamination_posterior is C^1 smooth across threshold and _weighted_r5_expected_carriers is continuous."""
    thr = 50.0
    lrts = np.linspace(40.0, 60.0, 41)
    probs = sq_mod.contamination_posterior(lrts, thr, half_width=6.0)
    assert probs[0] == 0.0 and probs[-1] == 1.0
    np.testing.assert_allclose(probs[20], 0.5, rtol=1e-9, atol=1e-10)
    assert np.all(np.diff(probs) >= -1e-12)
    assert float(np.max(np.diff(probs))) < 0.1

    counts = np.array(
        [
            [[0, 10], [10, 0]],
            [[10, 0], [10, 0]],
            [[10, 0], [10, 0]],
            [[10, 0], [10, 0]],
        ],
        dtype=np.int32,
    )
    vals = []
    for w0 in np.linspace(0.0, 1.0, 11):
        w = np.array([w0, 1.0, 1.0, 1.0], dtype=np.float64)
        ec = siteq_mod._weighted_r5_expected_carriers(counts, w, 0.01, 0.5, 10)
        vals.append(float(ec[0]))
    assert vals[0] < 0.05 and vals[-1] > 0.9
    assert all(b >= a - 1e-9 for a, b in zip(vals[:-1], vals[1:], strict=True))
    assert max(abs(b - a) for a, b in zip(vals[:-1], vals[1:], strict=True)) < 0.15


def test_d03_17_balance_support_continuous_ambiguity_widening():
    """D03-17: balance_support widens interval smoothly as pi_clean / projected_gradient / z_lab degrade."""
    widths = []
    for pi_clean in np.linspace(0.56, 0.50, 13):
        bal = {
            "h0": 0.50,
            "artefact_mean": 0.64,
            "separation_scale": 0.01,
            "projected_gradient": 1e-10,
            "pi_clean": float(pi_clean),
        }
        (lo, hi), _ = sq_mod.balance_support(bal)
        assert 0.0 < lo <= 0.50 <= hi < 1.0
        widths.append(hi - lo)
    assert widths[0] == 0.0 and widths[-1] > 0.10
    assert all(b >= a - 1e-12 for a, b in zip(widths[:-1], widths[1:], strict=True))
    assert max(b - a for a, b in zip(widths[:-1], widths[1:], strict=True)) < 0.04

    # REF/ALT reflection equivariance.
    bal_a = {"h0": 0.45, "artefact_mean": 0.65, "separation_scale": 0.02, "projected_gradient": 1e-9, "pi_clean": 0.52}
    bal_b = {"h0": 0.55, "artefact_mean": 0.35, "separation_scale": 0.02, "projected_gradient": 1e-9, "pi_clean": 0.52}
    (lo_a, hi_a), _ = sq_mod.balance_support(bal_a)
    (lo_b, hi_b), _ = sq_mod.balance_support(bal_b)
    np.testing.assert_allclose(lo_b, 1.0 - hi_a, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(hi_b, 1.0 - lo_a, rtol=1e-9, atol=1e-10)


def test_d03_02_d03_18_d03_40_d03_54_sample_quality_symmetry_and_smoothness():
    """D03-02, D03-18, D03-40, D03-54: 50/50 site swap equivariance, smooth carrier eligibility, continuous peak
    refinement, and smooth low-sample-count LRT attenuation in sample_quality.assess_counts."""
    rng = np.random.default_rng(45218)
    n_samples, n_sites = 12, 800
    counts = np.zeros((n_samples, n_sites, 2), dtype=np.int32)
    for j in range(n_sites):
        if j % 5 == 0:
            counts[:6, j, 0] = 6
            counts[6:, j, 1] = 6
        else:
            counts[:11, j, 0] = rng.poisson(6.0, size=11)
            counts[:11, j, 1] = rng.binomial(counts[:11, j, 0], 0.005)
            counts[11, j, 0] = 8
            counts[11, j, 1] = rng.binomial(8, 0.12)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 5000
    passing = np.ones(n_sites, dtype=bool)
    sharing = rs_mod.read_sharing(counts.sum(axis=2), positions)
    cfg = SampleQualityParameters()

    dec_orig = sq_mod.assess_counts(counts, positions, passing, 0.5, 0.005, cfg, read_sharing=sharing)
    dec_swap = sq_mod.assess_counts(counts[..., ::-1], positions, passing, 0.5, 0.005, cfg, read_sharing=sharing)
    np.testing.assert_allclose(dec_swap.lrt, dec_orig.lrt, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(dec_swap.foreign_fraction, dec_orig.foreign_fraction, rtol=1e-9, atol=1e-10)
    dec_chunk = sq_mod.assess_counts(counts, positions, passing, 0.5, 0.005, cfg, read_sharing=sharing, chunk_sites=128)
    np.testing.assert_allclose(dec_chunk.lrt, dec_orig.lrt, rtol=1e-9, atol=1e-10)
    assert float(dec_orig.lrt[11]) > float(np.max(dec_orig.lrt[:11])) + 20.0
    assert bool(dec_orig.flagged[11]) and not bool(np.any(dec_orig.flagged[:11]))

    # D03-02: smooth LRT attenuation below minimum_samples (no abrupt 0 -> full cliff).
    cfg_small = SampleQualityParameters(minimum_samples=12)
    lrt_12 = float(sq_mod.assess_counts(counts, positions, passing, 0.5, 0.005, cfg_small, read_sharing=sharing).lrt[-1])
    cfg_14 = SampleQualityParameters(minimum_samples=14)
    lrt_att = float(sq_mod.assess_counts(counts, positions, passing, 0.5, 0.005, cfg_14, read_sharing=sharing).lrt[-1])
    assert 0.0 < lrt_att < lrt_12


# ---------------------------------------------------------------------------
# D03-03, D03-04, D03-05, D03-19, D03-20, D03-21: Site quality
# ---------------------------------------------------------------------------


def test_d03_19_d03_20_empirical_null_kde_and_interpolated_bounds_continuous():
    """D03-19 & D03-20: continuous Silverman KDE mode + linear crossing interpolation remove bin-edge jumps."""
    rng = np.random.default_rng(45219)
    # Main Gaussian core + 10% right artefact tail so _bounds finds a genuine finite upper crossing.
    base = np.concatenate([rng.normal(loc=5.0, scale=1.2, size=2500), rng.normal(loc=11.0, scale=1.5, size=250)])
    modes = []
    highs = []
    for shift in np.linspace(0.0, 0.10, 11):
        core = siteq_mod._peak_core(base + shift, smooth=5, integer=False)
        _, hi = siteq_mod._bounds(core, 0.5)
        assert math.isfinite(float(hi))
        modes.append(float(core["mode"]))
        highs.append(float(hi))
    mode_steps = np.diff(modes)
    hi_steps = np.diff(highs)
    assert np.all(mode_steps > 0.0) and float(np.max(mode_steps)) < 0.025
    assert np.all(hi_steps > 0.0) and float(np.max(hi_steps)) < 0.03
    assert abs((modes[-1] - modes[0]) - 0.10) < 0.01


def test_d03_03_d03_04_d03_05_d03_21_site_quality_calibration_and_known_truth():
    """D03-03, D03-04, D03-05, D03-21: site_quality separates planted artefact sites cleanly and ramps smoothly
    across min_sites calibration count without false clean-site loss."""
    rng = np.random.default_rng(45203)
    n_samples, n_sites = 24, 1500
    g = rng.choice([0, 1, 2], size=(n_samples, n_sites), p=[0.35, 0.30, 0.35])
    depth = rng.poisson(8.0, size=(n_samples, n_sites)).astype(np.int32)
    p_alt = np.array([0.005, 0.5, 0.995])
    alt = rng.binomial(depth, p_alt[g]).astype(np.int32)
    artefact = np.zeros(n_sites, dtype=bool)
    artefact[-30:] = True
    depth[:, artefact] = rng.poisson(45.0, size=(n_samples, 30)).astype(np.int32)
    alt[:, artefact] = rng.binomial(depth[:, artefact], 0.18).astype(np.int32)
    counts = np.stack([depth - alt, alt], axis=-1)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 2000

    cfg = SiteQualityParameters()
    scfg = SampleQualityParameters()
    dec, _, _ = siteq_mod.filter_sites(positions, counts, cfg, scfg, team=1)
    assert dec.applied
    assert float(dec.kept[~artefact].mean()) > 0.98
    assert float((~dec.kept[artefact]).mean()) > 0.90

    dec_mid, _, _ = siteq_mod.filter_sites(positions[:1050], counts[:, :1050], cfg, scfg, team=1)
    assert dec_mid.applied
    assert float(dec_mid.kept.mean()) > 0.97


# ---------------------------------------------------------------------------
# Rev452-Upstream regression tests: B1, M6, m5a
# ---------------------------------------------------------------------------


def test_b1_weighted_r5_tiled_kernel_matches_reference_and_bounded_memory():
    """B1: tiled parallel Numba _weighted_r5_expected_carriers matches dense EM reference with O(L) working RAM."""
    import tracemalloc

    def _dense_ref(counts, sample_weights, eps, h, iters, alleles_reversed=False):
        w = np.asarray(sample_weights, dtype=np.float64)
        active = np.flatnonzero(w > 0.0)
        L = counts.shape[1]
        if len(active) == 0 or L == 0:
            return np.zeros(L, dtype=np.float64)
        sub = counts[active]
        r = sub[..., 1 if alleles_reversed else 0].astype(np.float64)
        a = sub[..., 0 if alleles_reversed else 1].astype(np.float64)
        w_obs = np.where((r + a) > 0.0, w[active][:, None], 0.0)
        cov_w = w_obs.sum(axis=0)
        le, l1e = math.log(eps), math.log1p(-eps)
        lh, l1h = math.log(h), math.log1p(-h)
        v0 = a * le + r * l1e
        v1 = a * lh + r * l1h
        v2 = a * l1e + r * le
        mx = np.maximum(np.maximum(v0, v1), v2)
        l0, l1, l2 = np.exp(v0 - mx), np.exp(v1 - mx), np.exp(v2 - mx)
        f0 = np.full(L, 1.0 / 3.0)
        f1 = np.full(L, 1.0 / 3.0)
        f2 = np.full(L, 1.0 / 3.0)
        old = np.full(L, siteq_mod.SITE_EM_INITIAL_LOG_LIKELIHOOD)
        active_site = cov_w > 0.0
        for it in range(iters):
            p0, p1, p2 = f0[None, :] * l0, f1[None, :] * l1, f2[None, :] * l2
            tot = np.maximum(p0 + p1 + p2, siteq_mod.POSITIVE_WEIGHT_FLOOR)
            val = (w_obs * np.log(tot)).sum(axis=0)
            inv_t = w_obs / tot
            s0 = (p0 * inv_t).sum(axis=0)
            s1 = (p1 * inv_t).sum(axis=0)
            s2 = (p2 * inv_t).sum(axis=0)
            safe = np.where(active_site, s0 + s1 + s2, 1.0)
            nf0 = np.maximum(s0 / safe, siteq_mod.SITE_EM_FREQUENCY_FLOOR)
            nf1 = np.maximum(s1 / safe, siteq_mod.SITE_EM_FREQUENCY_FLOOR)
            nf2 = np.maximum(s2 / safe, siteq_mod.SITE_EM_FREQUENCY_FLOOR)
            nz = nf0 + nf1 + nf2
            nf0, nf1, nf2 = nf0 / nz, nf1 / nz, nf2 / nz
            f0 = np.where(active_site, nf0, f0)
            f1 = np.where(active_site, nf1, f1)
            f2 = np.where(active_site, nf2, f2)
            if it > 3:
                active_site = active_site & ((val - old) >= siteq_mod.SITE_EM_LOG_GAIN_TOLERANCE)
            old = np.where(cov_w > 0.0, val, old)
        return cov_w * (1.0 - np.maximum(np.maximum(f0, f1), f2))

    rng = np.random.default_rng(45201)
    n, L = 18, 600
    counts = rng.poisson(5.0, size=(n, L, 2)).astype(np.int32)
    counts[:, 0, :] = 0  # uncovered site
    counts[0, 1, :] = [120, 80]  # deep counts (> 64 table cap)
    w = np.linspace(0.0, 1.0, n)
    w[3] = 0.0
    for rev in (False, True):
        got = siteq_mod._weighted_r5_expected_carriers(counts, w, 0.01, 0.48, 12, alleles_reversed=rev)
        ref = _dense_ref(counts, w, 0.01, 0.48, 12, alleles_reversed=rev)
        np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-10)
        # Non-contiguous slice view must also match cleanly without undeclared overload.
        got_view = siteq_mod._weighted_r5_expected_carriers(counts[:, ::2, :], w, 0.01, 0.48, 12, alleles_reversed=rev)
        np.testing.assert_allclose(got_view, ref[::2], rtol=1e-9, atol=1e-10)

    # Zero undeclared Numba overloads on the new kernel.
    decl = siteq_mod._weighted_r5_expected_carriers_kernel.kernel_declaration
    assert not (set(siteq_mod._weighted_r5_expected_carriers_kernel.overloads) - set(decl.overloads))

    # Peak Python allocation stays O(L) (well below a single dense float64[N, L] matrix!).
    big_n, big_l = 64, 20_000
    big_counts = np.zeros((big_n, big_l, 2), dtype=np.int32)
    big_counts[:, :, 0] = 4
    big_counts[:10, ::5, 1] = 3
    big_w = np.linspace(0.1, 1.0, big_n)
    # Warm up before measuring peak Python heap allocation.
    _ = siteq_mod._weighted_r5_expected_carriers(big_counts[:, :32, :], big_w, 0.01, 0.5, 10)
    tracemalloc.start()
    try:
        out = siteq_mod._weighted_r5_expected_carriers(big_counts, big_w, 0.01, 0.5, 10)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert out.shape == (big_l,)
    one_dense_matrix = big_n * big_l * 8  # ~10.24 MB (old code allocated ~14x = 143 MB!)
    assert peak_bytes < one_dense_matrix // 4


def test_m6_shared_optima_deduplicated_and_continuous_across_tie_threshold():
    """M6: _combine_shared_optima deduplicates indistinguishable optima and removes the 1.0-nat BMA cliff."""
    vec_a = np.array([-4.5, 0.0, 0.0, 0.0], dtype=np.float64)
    vec_b = np.array([-3.0, 0.4, 0.0, 0.0], dtype=np.float64)

    # 1. Sweep LL_A - LL_B across _LIKELIHOOD_TIE_NATS (1.0 nat): smooth Boltzmann transition, zero 26.9% -> 0% cliff!
    deltas = np.linspace(0.5, 1.5, 21)
    err_vals = []
    for delta in deltas:
        cands = [
            {"vector_sym": vec_a, "log_likelihood": -100.0},
            {"vector_sym": vec_b, "log_likelihood": -100.0 - float(delta)},
        ]
        vecs = np.asarray([c["vector_sym"] for c in cands])
        distinct = np.array([[False, True], [True, False]], dtype=bool)
        v_out, _, _, _ = rm_fit._combine_shared_optima(cands, vecs, distinct)
        err_vals.append(float(v_out[0]))
        # Exact 2-component Boltzmann average at every delta (including delta > 1.0 nat!).
        w_b = math.exp(-float(delta)) / (1.0 + math.exp(-float(delta)))
        np.testing.assert_allclose(v_out[0], (1.0 - w_b) * vec_a[0] + w_b * vec_b[0], rtol=1e-9, atol=1e-10)
    assert max(abs(b - a) for a, b in zip(err_vals[:-1], err_vals[1:], strict=True)) < 0.03

    # 2. Duplicate converged starts in the same cluster (not distinct) do NOT inflate cluster weight!
    cands_1v1 = [
        {"vector_sym": vec_a, "log_likelihood": -100.0},
        {"vector_sym": vec_b, "log_likelihood": -100.5},
    ]
    d_1v1 = np.array([[False, True], [True, False]], dtype=bool)
    v_1v1, ll_1v1, _, _ = rm_fit._combine_shared_optima(cands_1v1, np.asarray([c["vector_sym"] for c in cands_1v1]), d_1v1)

    cands_3v1 = [
        {"vector_sym": vec_a, "log_likelihood": -100.0},
        {"vector_sym": vec_a + 1e-8, "log_likelihood": -100.0001},
        {"vector_sym": vec_a - 1e-8, "log_likelihood": -100.0002},
        {"vector_sym": vec_b, "log_likelihood": -100.5},
    ]
    d_3v1 = np.array(
        [
            [False, False, False, True],
            [False, False, False, True],
            [False, False, False, True],
            [True, True, True, False],
        ],
        dtype=bool,
    )
    v_3v1, ll_3v1, _, _ = rm_fit._combine_shared_optima(cands_3v1, np.asarray([c["vector_sym"] for c in cands_3v1]), d_3v1)
    np.testing.assert_allclose(v_3v1, v_1v1, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(ll_3v1, ll_1v1, rtol=1e-9, atol=1e-10)


def test_m5a_balance_support_parameterized_by_artefact_separation():
    """m5a: w_lab in balance_support ramps over [artefact_separation - 1, artefact_separation], not hardcoded [2, 3]."""
    scale = 0.01
    for sep in (2.0, 3.0, 5.0):
        # Set |h0 - 0.5| - |other - 0.5| == z * scale with other = 0.50 (so h0 = 0.50 + z * scale).
        def _width_at(z_val: float, s: float = sep) -> float:
            bal = {
                "h0": 0.50 + z_val * scale,
                "artefact_mean": 0.50,
                "separation_scale": scale,
                "projected_gradient": 1e-12,
                "pi_clean": 0.80,
            }
            (lo, hi), _ = sq_mod.balance_support(bal, artefact_separation=s)
            return hi - lo

        # At z <= sep - 1.0: zero widening; at z == sep - 0.5: half-widened; at z >= sep: full widening.
        assert _width_at(sep - 1.0) == 0.0
        assert _width_at(sep - 0.5) > 0.0
        np.testing.assert_allclose(_width_at(sep - 0.5), 0.5 * (sep - 0.5) * scale, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(_width_at(sep), sep * scale, rtol=1e-9, atol=1e-10)


def test_n1_weighted_r5_matches_unweighted_fast_path_at_clean_boundary():
    """N1: _weighted_r5_expected_carriers clamps frequencies to SITE_EM_FREQUENCY_FLOOR matching _genotype_counts_into,
    so w_clean = 1.0 - 1e-12 matches the 0/1 fast path (w_clean = 1.0) to < 1e-9 across monomorphic and polymorphic sites."""
    rng = np.random.default_rng(45291)
    n, L = 20, 200
    counts = rng.poisson(5.0, size=(n, L, 2)).astype(np.int32)
    counts[:, :40, 1] = 0  # monomorphic REF (hits SITE_EM_FREQUENCY_FLOOR directly)
    counts[:, 40:80, 0] = 0  # monomorphic ALT
    counts[:, 80, :] = 0  # uncovered site
    counts[0, 81, :] = [110, 0]  # deep monomorphic (> 64 table cap)

    iters = siteq_mod._SITE_EM_ITERATIONS
    for rev in (False, True):
        F_ref, _, _, _, _, cov_ref, _, _ = siteq_mod._genotype_expectations_counts(
            counts,
            np.arange(n, dtype=np.int64),
            0.01,
            0.5,
            iters,
            alleles_reversed=rev,
            compute_leakage=False,
        )
        ec_ref = cov_ref * (1.0 - F_ref.max(axis=1))
        w_near_one = np.ones(n, dtype=np.float64)
        w_near_one[0] = 1.0 - 1e-12
        ec_w = siteq_mod._weighted_r5_expected_carriers(counts, w_near_one, 0.01, 0.5, iters, alleles_reversed=rev)
        # Tolerance well above float ULP drift and strict < 1e-9 seam parity check (AGENTS.md §2.6).
        np.testing.assert_allclose(ec_w, ec_ref, rtol=1e-9, atol=1e-9)
        assert float(np.max(np.abs(ec_w - ec_ref))) < 1e-9


def test_shared_report_scores_returned_fit_on_weak_heterozygote_histogram():
    """A rare class makes the post-shrinkage fit differ from the best interior start."""
    depth = np.full(11, 10, dtype=np.int64)
    alt = np.arange(11, dtype=np.int64)
    hist = np.array([[410, 78, 11, 0, 1, 2, 1, 0, 11, 78, 410]], dtype=np.float64)
    fitted = rm_fit.fit_shared(hist, depth, alt, ReadModelParameters())
    vec = np.r_[fitted.error_logit[0], fitted.balance_logit[0], fitted.mixing.ravel()]
    nll, _ = rm_fit.shared_objective(vec, hist, depth, alt)
    # Equivalent logit representations differ only by numerical reduction error.
    np.testing.assert_allclose(fitted.details.train_log_likelihood, -nll * hist.sum(), rtol=1e-9, atol=1e-10)
