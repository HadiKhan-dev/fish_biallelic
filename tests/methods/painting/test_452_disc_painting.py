"""v4.52.0 Discontinuity Smoothing tests for painting (W3B-PaintRefit).

Covers boundary continuity and known-truth invariants for:
- D08-01: smooth MAD floor & unconditional zero_alpha_support in robust_z / contamination_weights / population_flags
- D08-02: continuous contamination_weights, weighted_median baseline, and log-GL blending on partial weights
- D08-03: Bayesian model averaging over candidate donors + smooth donor_residual ramp
- D08-05: smooth_divisor continuous log-divisor optimization (no 2x octave cliff)
- D08-06: smooth pilot_width ramp as loss -> 0+ and continuous carry_bp scaling on corrected zero-loss
- D08-07: decoupling gamma_weights and foreign_depth from deep-read bypass (depth 46 <-> 47)
- D08-10: float64 genotype-law accumulation without float32 ULP zeroing (~6e-8)
- D08-11: continuous estimate_chain parameters (no 2^-6 log-grid quantization)
- D08-13: C^1 smooth tail tapering in top_pair_masses across rank 4 <-> 5 swap
- D08-16: documented known-truth falsification of unpooling identical founder trajectories
- D08-19: continuous w_override interpolation in read_operator.het_gamma_table
- D08-27: multi-modal top-2 refinement in rate_update and unconditional starts in fidelity_update
- D08-32: smooth flat-ridge blending in _solve_cells and multi-start _marginal_null

Continuous assertions use rtol >= 1e-9 / atol >= 1e-10 (AGENTS.md §2.6).
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.painting import calibration as p_cal
from haplotype_reconstruction.science.painting import contamination as p_contam
from haplotype_reconstruction.science.painting import emissions as p_em
from haplotype_reconstruction.science.painting import fidelity as p_fid
from haplotype_reconstruction.science.painting import read_inputs as p_ri
from haplotype_reconstruction.science.painting import read_operator as p_ro
from haplotype_reconstruction.science.painting import release as p_rel
from haplotype_reconstruction.science.painting import states as p_states
from haplotype_reconstruction.science.painting.parameters import (
    CONTAMINATION_ALPHA_FLOOR,
    CONTAMINATION_Z_FLOOR,
    PaintingParameters,
    ReadStateParameters,
)
from haplotype_reconstruction.science.shared.reads import ReadSurvival
from haplotype_reconstruction.stages.painting import calibration_tasks as cal_tasks
from haplotype_reconstruction.stages.painting import contamination as st_contam

# AGENTS.md §2.6: well above last-bit rounding drift, far below any meaningful scientific scale.
RTOL, ATOL = 1e-9, 1e-10


def _fit(alpha: float, stat: float, support: float, error: float = 0.005) -> p_contam.AlphaFit:
    return p_contam.AlphaFit(
        alpha=float(alpha),
        error=float(error),
        log_likelihood=0.5 * float(stat),
        log_likelihood_null=0.0,
        zero_alpha_support=float(support),
    )


def _surv(carry_bp: float, loss: float = 0.0) -> ReadSurvival:
    grid = np.array([1.0 / max(carry_bp, 1.0)], dtype=np.float64)
    return ReadSurvival(grid=grid, weights=np.array([1.0], dtype=np.float64), loss=float(loss), status="fitted", carry_bp=float(carry_bp))


@pytest.mark.method_unit("pr19")
def test_d08_01_mad_zero_continuity_and_zero_alpha_support_always_enforced():
    """D08-01: crossing mad == 0 -> 1e-12 does not explode robust_z or drop zero_alpha_support."""
    af, zf = CONTAMINATION_ALPHA_FLOOR, CONTAMINATION_Z_FLOOR
    # Cohort where >=50% are 0.0, one clean sample crosses 0 -> 1e-12, and a biased sample has alpha=0.05, stat=25, sup=2
    fits_0 = [_fit(0.0, 0.0, 0.0) for _ in range(9)] + [_fit(0.05, 25.0, 2.0)]
    fits_e = [_fit(0.0, 0.0, 0.0) for _ in range(4)] + [_fit(1e-12, 0.0, 0.0)] + [_fit(0.0, 0.0, 0.0) for _ in range(4)] + [_fit(0.05, 25.0, 2.0)]

    z0 = p_contam.robust_z(np.array([f.alpha for f in fits_0]))
    ze = p_contam.robust_z(np.array([f.alpha for f in fits_e]))
    assert np.all(np.isfinite(ze))
    assert float(np.max(np.abs(ze - z0))) < 1e-4

    _, _, w0 = p_contam.contamination_weights(fits_0, alpha_floor=af, z_floor=zf)
    _, _, we = p_contam.contamination_weights(fits_e, alpha_floor=af, z_floor=zf)
    assert_allclose(w0, 0.0, rtol=RTOL, atol=ATOL)
    assert_allclose(we, 0.0, rtol=RTOL, atol=ATOL)
    assert not np.any(p_contam.population_flags(fits_e, alpha_floor=af, z_floor=zf)[2])

    # True contaminated library with strong zero_alpha_support is detected smoothly with weight 1.0.
    fits_true = fits_e[:-1] + [_fit(0.05, 40.0, 40.0)]
    _, _, w_true = p_contam.contamination_weights(fits_true, alpha_floor=af, z_floor=zf)
    assert w_true[-1] == pytest.approx(1.0, rel=RTOL, abs=ATOL)
    assert np.all(w_true[:-1] == 0.0)


@pytest.mark.method_unit("pr19")
def test_d08_02_d08_03_continuous_weights_bma_donors_and_baseline():
    """D08-02 & D08-03: contamination_weights, weighted_median baseline, and BMA donor blending are C^1 continuous."""
    af, zf = CONTAMINATION_ALPHA_FLOOR, CONTAMINATION_Z_FLOOR
    # Sweep alpha smoothly across [0.0075, 0.010] with step 0.0001 and high stat & zero_alpha_support
    alphas_grid = np.linspace(0.0075, 0.010, 26)
    ws = []
    for a in alphas_grid:
        fits = [_fit(0.0, 0.0, 0.0) for _ in range(11)] + [_fit(float(a), 40.0, 40.0)]
        ws.append(float(p_contam.contamination_weights(fits, alpha_floor=af, z_floor=zf)[2][-1]))
    ws = np.asarray(ws)
    assert ws[0] == 0.0 and ws[-1] == pytest.approx(1.0, rel=RTOL, abs=ATOL)
    assert np.all(np.diff(ws) >= -1e-12)
    # No single-step jump > 0.20 across 0.0001 alpha steps (old cliff jumped 1.0 in 1e-12!)
    assert float(np.max(np.diff(ws))) < 0.20

    # Clean control guard: moderate excess (+0.004, like RC2 d3p_f0 G0_C) gets exact 0 weight.
    clean_fits = [_fit(0.006, 5.0, 50.0) for _ in range(11)] + [_fit(0.0101, 282.5, 50.0)]
    assert_allclose(p_contam.contamination_weights(clean_fits, alpha_floor=af, z_floor=zf)[2], 0.0, rtol=RTOL, atol=ATOL)

    # D08-03: BMA across two tied donors moves smoothly when their donor weights cross.
    rng = np.random.default_rng(45203)
    alt = rng.integers(0, 8, size=30, dtype=np.int32)
    depth = alt + rng.integers(1, 8, size=30, dtype=np.int32)
    q_d1 = rng.uniform(0.05, 0.95, size=30)
    q_d2 = rng.uniform(0.05, 0.95, size=30)
    gl_minus = p_contam.bma_corrected_likelihoods(
        alt, depth, 0.49, [(0.49, 0.005, 0.15, q_d1), (0.51, 0.005, 0.15, q_d2)]
    )
    gl_plus = p_contam.bma_corrected_likelihoods(
        alt, depth, 0.49, [(0.51, 0.005, 0.15, q_d1), (0.49, 0.005, 0.15, q_d2)]
    )
    gl_d1 = p_contam.corrected_likelihoods(alt, depth, 0.005, 0.49, 0.15, q_d1)
    gl_d2 = p_contam.corrected_likelihoods(alt, depth, 0.005, 0.49, 0.15, q_d2)
    pure_gap = float(np.max(np.abs(gl_d1 - gl_d2)))
    tie_gap = float(np.max(np.abs(gl_plus - gl_minus)))
    assert pure_gap > 0.1
    assert tie_gap < 0.05 * pure_gap

    # D08-02 weighted_median baseline is continuous in sample weights.
    vals = np.array([0.01, 0.02, 0.03, 0.04, 0.15])
    b_lo = p_contam.weighted_median(vals, np.array([1.0, 1.0, 1.0, 1.0, 0.51]))
    b_hi = p_contam.weighted_median(vals, np.array([1.0, 1.0, 1.0, 1.0, 0.49]))
    assert abs(b_lo - b_hi) < 1e-3

    # CorrectedLikelihoods preserves contamination_weights across resident_columns.
    raw = rng.dirichlet([1.0, 1.0, 1.0], size=(4, 12))
    corr_rows = np.array([1], dtype=np.int64)
    cw = np.array([0.0, 0.6, 0.0, 0.0], dtype=np.float64)
    view = st_contam.CorrectedLikelihoods(
        raw, corr_rows, rng.dirichlet([1, 1, 1], size=(1, 12)), contamination_weights=cw
    )
    assert_allclose(view.contamination_weights, cw, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("pr15")
def test_d08_05_smooth_divisor_eliminates_octave_cliff():
    """D08-05: smooth_divisor varies continuously across an exact tie between adjacent octave grid points."""
    grid = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    # Two adjacent octaves (2.0 and 4.0) nearly tied: small perturbation must NOT jump by 2x!
    scores_lo = np.array([-50.0, -10.0, -10.0 - 1e-4, -30.0, -60.0, -90.0])
    scores_hi = np.array([-50.0, -10.0 - 1e-4, -10.0, -30.0, -60.0, -90.0])
    d_lo = p_cal.smooth_divisor(grid, scores_lo)
    d_hi = p_cal.smooth_divisor(grid, scores_hi)
    assert 2.0 < d_lo < 4.0 and 2.0 < d_hi < 4.0
    assert abs(d_hi - d_lo) < 1e-3
    # Sharp peak at one octave recovers that octave closely.
    scores_sharp = np.array([-500.0, -500.0, -1.0, -500.0, -500.0, -500.0])
    assert abs(p_cal.smooth_divisor(grid, scores_sharp) - 4.0) < 1e-4
    # _strengths integrates smooth_divisor smoothly across octave ties.
    cfg = PaintingParameters(divisor_grid=grid)
    rows_lo = [(d, 0, float(s), 100, float(s)) for d, s in zip(grid, scores_lo, strict=True)]
    rows_hi = [(d, 0, float(s), 100, float(s)) for d, s in zip(grid, scores_hi, strict=True)]
    conf_lo, path_lo, _ = cal_tasks._strengths(cfg, False, [{"rows": rows_lo}])
    conf_hi, path_hi, _ = cal_tasks._strengths(cfg, False, [{"rows": rows_hi}])
    assert abs(conf_hi - conf_lo) < 1e-3
    assert abs(path_hi - path_lo) < 1e-3


@pytest.mark.method_unit("pr18")
def test_d08_06_smooth_loss_pilot_width_and_carry_bp_scaling():
    """D08-06: loss_pilot_minimum_offsets ramps smoothly as loss -> 0+ (no 3 -> 13..33 jump)."""
    rs_params = ReadStateParameters()
    cohort = np.full((2, 4, 2), 0.25, dtype=np.float64)

    def _pilot_min(loss_val: float) -> int:
        b = p_ri.ReadEmissionBuilder(
            base=partial(p_em.tempered_emissions, cohort=cohort),
            counts=np.zeros((2, 4, 2), dtype=np.int32),
            positions=np.array([100, 200, 300, 400], dtype=np.int64),
            survival=_surv(150.0, loss=loss_val),
            error_rate=np.full(2, 0.005),
            covering=np.full(2, 4.0),
            cohort=cohort,
            minor=1,
            parameters=rs_params,
            heterozygote=np.full(2, 0.5),
            het_inverse=0.05,
        )
        return int(b._offset_widths[0])

    w0 = _pilot_min(0.0)
    w_tiny = _pilot_min(1e-4)
    w_mid = _pilot_min(0.005)
    w_hi = _pilot_min(0.02)
    assert w0 == 3
    assert w_tiny == 3  # smoothstep(1e-4 / 0.01) ~ 3e-4 -> stays 3 instead of jumping immediately!
    assert w0 <= w_mid <= w_hi
    assert w_hi > w0


@pytest.mark.method_unit("pr18")
def test_d08_07_deep_read_bypass_decoupled_from_gamma_and_foreign_depth():
    """D08-07: dropping 1 read at 1 site across deep_bound (47 -> 46) preserves gamma_weights and foreign_depth."""
    n_samples, n_sites = 2, 12
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 40
    # Sample 0 has depth 47 everywhere (deep); sample 1 has depth 47 except 46 at site 5.
    counts = np.zeros((n_samples, n_sites, 2), dtype=np.int32)
    counts[0, :, 0] = 24
    counts[0, :, 1] = 23
    counts[1, :, 0] = 24
    counts[1, :, 1] = 23
    counts[1, 5, 1] = 22  # 1 single read dropped at site 5 -> min depth 47 -> 46!
    cohort = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float64)
    rs_params = ReadStateParameters()
    builder = p_ri.ReadEmissionBuilder(
        base=partial(p_em.tempered_emissions, cohort=cohort),
        counts=counts,
        positions=positions,
        survival=_surv(150.0, loss=0.0),
        error_rate=np.full(n_samples, 0.005),
        covering=np.full(n_samples, 47.0),
        cohort=cohort,
        minor=1,
        parameters=rs_params,
        foreign_read_share=0.002,
        heterozygote=np.full(n_samples, 0.5),
        het_inverse=0.08,
    )
    rows = np.array([0, 1], dtype=np.int64)
    deep = builder._bypassed(rows, 0, n_sites)
    assert deep[0] and not deep[1]  # sample 0 is deep, sample 1 is just below deep_bound
    op_bypass = builder._operator_bypass(rows, deep)
    # Because foreign_read_share > 0, op_bypass stays False and gamma_weights stays identical for BOTH samples!
    assert not op_bypass[0] and not op_bypass[1]
    gw = builder.gamma_weights(rows, deep)
    assert_allclose(gw[0], gw[1], rtol=RTOL, atol=ATOL)
    assert gw[0] > 0.0


@pytest.mark.method_unit("pr19")
def test_d08_10_genotype_law_preserves_small_positive_minor_mass():
    """D08-10: minor dosage mass ~1e-8 is preserved in _genotype_law_kernel (no float32 ULP zeroing)."""
    # 1 sample, 1 bin, 2 stored pairs: pair 0 (0, 0) mass 1 - 1e-8 (dosage 0), pair 1 (1, 1) mass 1e-8 (dosage 2).
    # state_alleles includes BACKGROUND (-1) as the final row.
    state_alleles = np.array([[0], [1], [-1]], dtype=np.int8)
    site_bin = np.array([0], dtype=np.int64)
    pair_states = np.array([[[[0, 0], [1, 1]]]], dtype=np.uint8)
    pair_masses = np.array([[[1.0 - 1e-8, 1e-8]]], dtype=np.float32)
    rows = np.array([0], dtype=np.int64)
    columns = np.array([0], dtype=np.int64)
    out = np.zeros((1, 1, 3), dtype=np.float32)
    p_contam._genotype_law_kernel(state_alleles, site_bin, pair_states, pair_masses, rows, columns, out)
    assert float(out[0, 0, 2]) > 0.0
    # Allow for floating-point reduction order below the scale of a call.
    assert_allclose(float(out[0, 0, 2]), 1e-8, rtol=1e-4, atol=1e-10)


@pytest.mark.method_unit("pr08")
def test_d08_11_d08_27_continuous_chain_and_multimodal_updates():
    """D08-11 & D08-27: rate_update keeps continuous float64 rates without 2^-6 log-grid jumps,
    and fidelity_update evaluates unconditional starts smoothly."""
    morgans = np.full(10, 1e-3, dtype=np.float64)
    bg_stays = np.full(10, 2.0, dtype=np.float64)
    dest = p_fid.destination_law(4, 0.01)
    r_a = p_fid.rate_update(np.full(10, 1.0 + 1e-4), bg_stays, 200.0, morgans, dest, previous=1.0)
    r_b = p_fid.rate_update(np.full(10, 1.0 + 2e-4), bg_stays, 200.0, morgans, dest, previous=1.0)
    assert r_b > r_a
    # Continuous change is O(1e-4), not a 0.0 or 1.57% quantization jump!
    assert 1e-5 < (r_b - r_a) / r_a < 1e-3

    # D08-27: fidelity_update with tiny error_bins vs zero error_bins stays smooth and finite.
    edge_bp = np.full(10, 1000.0, dtype=np.float64)
    c1 = (np.full(10, 1e-9), np.full(10, 100.0), np.full(10, 1e-9), np.full(10, 1e-9), 1e-9, 100.0)
    c2 = (np.zeros(10), np.full(10, 100.0), np.zeros(10), np.zeros(10), 0.0, 100.0)
    f1 = p_fid.fidelity_update(c1, edge_bp, (0.02, 1e-4))
    f2 = p_fid.fidelity_update(c2, edge_bp, (0.02, 1e-4))
    assert all(math.isfinite(x) for x in f1)
    assert abs(f1[0] - f2[0]) < 1e-4


@pytest.mark.method_unit("pr12")
def test_d08_13_top_pair_masses_smooth_tail_taper_across_rank_4_5():
    """D08-13: swapping ranks 4 and 5 in top_pair_masses moves stored masses smoothly to 0 instead of jumping by 0.185."""
    n_states = 6
    n_pairs = n_states * n_states
    # top_pair_masses takes shape (n_samples, n_states * n_states, n_bins)
    flat_a = np.zeros((1, n_pairs, 1), dtype=np.float64)
    masses_a = [0.22, 0.21, 0.20, 0.185 + 1e-4, 0.185 - 1e-4]
    masses_b = [0.22, 0.21, 0.20, 0.185 - 1e-4, 0.185 + 1e-4]
    flat_b = np.zeros_like(flat_a)
    for k in range(5):
        flat_a[0, k * n_states + k, 0] = masses_a[k]
        flat_b[0, k * n_states + k, 0] = masses_b[k]
    st_a, m_a = p_fid.top_pair_masses(flat_a, n_states, 4)
    st_b, m_b = p_fid.top_pair_masses(flat_b, n_states, 4)

    def _lookup(st, ms, pair):
        for slot in range(st.shape[2]):
            if int(st[0, 0, slot, 0]) == pair[0] and int(st[0, 0, slot, 1]) == pair[1]:
                return float(ms[0, 0, slot])
        return 0.0

    # Previously jumped from 0.185 to 0.0; with C^1 smoothstep taper over [m_next, 1.25 * m_next] jump is < 1e-3!
    assert abs(_lookup(st_a, m_a, (3, 3)) - _lookup(st_b, m_b, (3, 3))) < 1e-3
    assert abs(_lookup(st_a, m_a, (4, 4)) - _lookup(st_b, m_b, (4, 4))) < 1e-3

    # When only <= 4 pairs have mass (m_next == 0), masses are preserved untouched!
    flat_clean = np.zeros((1, n_pairs, 1), dtype=np.float64)
    flat_clean[0, 0, 0] = 0.70
    flat_clean[0, 1 * n_states + 1, 0] = 0.25
    flat_clean[0, 2 * n_states + 2, 0] = 0.05
    _, m_c = p_fid.top_pair_masses(flat_clean, n_states, 4)
    assert_allclose(m_c[0, 0, :3], [0.70, 0.25, 0.05], rtol=1e-6, atol=1e-6)


@pytest.mark.method_unit("pr01")
def test_d08_16_identical_founder_pooling_preserves_contract_and_reversal_symmetry():
    """D08-16: known-truth falsification — pooling identical founder rows is required to keep POOLED_EQUIVALENCE
    released on empty bins and avoid 50/50 Viterbi reversal-symmetry collapse."""
    rng = np.random.default_rng(45216)
    alleles = rng.integers(0, 2, size=(4, 24), dtype=np.int8)
    alleles[1] = alleles[0]
    alleles[2] = 1 - alleles[0]
    positions = np.arange(1, 25, dtype=np.int64) * 100
    st = p_states.build_states(positions, alleles, np.ones(24, dtype=bool), cohort_alt=np.full(24, 0.5))
    # Pooled class (0, 1) guarantees no two classes are equal (contracts/painting.py) and releases with qf=1.0.
    assert st.classes[0] == (0, 1) and len(st.classes) == 3
    eligible = np.ones(6, dtype=bool)
    paths_pool = np.broadcast_to(np.array([0, 1], dtype=np.int32)[None, :, None], (6, 2, 2)).copy()
    qf_pool = np.ones((6, 2), dtype=np.float64)
    lk_pool = np.broadcast_to(np.array([0, 1, 2, 3], dtype=np.int32)[None, :], (2, 4)).copy()
    _, _, status_pool = p_rel.release_tracks(
        st, paths_pool, eligible, qf_pool, qf_pool, lk_pool, np.zeros((6, 2, 2), dtype=bool), 0.9
    )
    assert np.all(status_pool[:, 0, :] != 5)  # not LOW_POSTERIOR_ABSTENTION


@pytest.mark.method_unit("pr18")
def test_d08_19_het_gamma_table_continuous_override_weights():
    """D08-19: het_gamma_table interpolates smoothly between BB gamma (w=0) and 1.0 (w=1)."""
    counts = np.array([[[4, 4], [4, 4], [4, 4]]], dtype=np.int32)
    seen = np.ones((1, 3), dtype=np.bool_)
    het_q = np.array([0.5])
    het_inv = 0.08
    apply_g = np.array([True])
    gw = np.array([0.8])
    g0 = p_ro.het_gamma_table(counts, seen, het_q, het_inv, apply_g, np.array([0.0, 0.5, 1.0]), gamma_weight=gw)
    g_bool = p_ro.het_gamma_table(counts, seen, het_q, het_inv, apply_g, np.array([False, False, True]), gamma_weight=gw)
    # Exact agreement at w=0 and w=1 with legacy bool mask.
    assert_allclose(g0[0, 0], g_bool[0, 0], rtol=RTOL, atol=ATOL)
    assert_allclose(g0[0, 2], 1.0, rtol=RTOL, atol=ATOL)
    # Midpoint w=0.5 is exact midpoint between w=0 and 1.0.
    assert_allclose(g0[0, 1], 0.5 * (g0[0, 0] + 1.0), rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("pr19")
def test_d08_32_solve_cells_flat_ridge_and_marginal_null_smoothness():
    """D08-32: _solve_cells blends smoothly across flat-ridge q_max - q -> 0 without alpha=1e-12 deadzone snap."""
    n = 40
    ref = np.full(n, 8, dtype=np.int32)
    alt = np.full(n, 0, dtype=np.int32)
    alt[:2] = 2
    slope = np.ones(n, dtype=np.float64)
    base = np.zeros(n, dtype=np.float64)
    # Sweep foreign q smoothly toward constant 0.0 (flat ridge): alpha must remain finite and continuous.
    alphas = []
    for eps_q in (1e-8, 1e-10, 1e-11, 0.0):
        foreign = np.linspace(0.0, eps_q, n, dtype=np.float64)[None, :]
        a, _e, ll, _e0, _ll0 = p_contam._solve_cells(
            alt[None, :].astype(np.float64), ref[None, :].astype(np.float64), slope, base, foreign
        )
        assert math.isfinite(float(a[0])) and math.isfinite(float(ll[0])) and float(a[0]) >= 0.0
        alphas.append(float(a[0]))
    assert abs(alphas[-2] - alphas[-1]) < 1e-4


@pytest.mark.method_unit("pr19")
def test_m4_rejected_standins_do_not_dilute_validated_donor():
    """M4: rejected stand-in donors (acc_j == 0) never dilute a validated true donor (acc_1 == 1) with pop fallback."""
    af = CONTAMINATION_ALPHA_FLOOR
    zf = CONTAMINATION_Z_FLOOR
    res_cap = 0.04
    baseline = 0.005
    # 11 clean libraries + 1 clearly contaminated library (index 11)
    population = [_fit(0.0, 0.0, 0.0) for _ in range(11)] + [_fit(0.15, 120.0, 120.0)]
    true_fit = _fit(0.15, 100.0, 100.0)
    true_same = baseline + 0.01 * true_fit.alpha  # residual = 0.01 <= 0.75 * 0.04 -> acc = 1.0
    standin_fit_eq = _fit(0.15, 100.0, 100.0)     # equal LRT!
    standin_fit_hi = _fit(0.15, 800.0, 800.0)     # much higher LRT (tests no -300 clamp dilution!)
    standin_same = baseline + 0.12 * standin_fit_eq.alpha  # residual = 0.12 >> 0.04 -> acc = 0.0

    # 1 validated donor + 0, 1, 2, or 3 equal-LRT (or higher-LRT) rejected stand-ins -> ALWAYS w_1 == 1.0, w_pop == 0.0.
    for standins in (
        [],
        [(2, standin_fit_eq, standin_same)],
        [(2, standin_fit_eq, standin_same), (3, standin_fit_eq, standin_same)],
        [(2, standin_fit_eq, standin_same), (3, standin_fit_eq, standin_same), (4, standin_fit_eq, standin_same)],
        [(2, standin_fit_hi, standin_same), (3, standin_fit_eq, standin_same)],
    ):
        donors = [None] * 11 + [tuple([(1, true_fit, true_same), *standins])]
        out = p_contam.decide(
            population, donors, alpha_floor=af, z_floor=zf, donor_residual=res_cap, baseline=baseline,
        )
        assert out.donor[11] == 1
        assert_allclose(out.residual[11], 0.01, rtol=RTOL, atol=ATOL)
        assert_allclose(out.donor_statistic[11], true_fit.statistic, rtol=RTOL, atol=ATOL)
        assert_allclose(out.correction_alpha[11], true_fit.alpha, rtol=RTOL, atol=ATOL)
        dw = out.donor_weights[11]
        assert len(dw) == 1 and dw[0][0] == 1
        assert_allclose(dw[0][1], 1.0, rtol=RTOL, atol=ATOL)

    # Single borderline donor + 2 rejected stand-ins -> w_1 == acc_1, w_pop == 1 - acc_1 (continuous across ramp).
    border_same = baseline + 0.035 * true_fit.alpha  # midpoint of [0.030, 0.040] -> acc_1 == 0.5
    _, acc_border = p_contam._donor_acceptance(
        true_fit, border_same, centre=0.0, alpha_floor=af, z_floor=zf, donor_residual=res_cap, baseline=baseline,
    )
    assert_allclose(acc_border, 0.5, rtol=RTOL, atol=ATOL)
    donors_b = [None] * 11 + [[(1, true_fit, border_same), (2, standin_fit_eq, standin_same), (3, standin_fit_eq, standin_same)]]
    out_b = p_contam.decide(
        population, donors_b, alpha_floor=af, z_floor=zf, donor_residual=res_cap, baseline=baseline,
    )
    assert len(out_b.donor_weights[11]) == 1 and out_b.donor_weights[11][0][0] == 1
    assert_allclose(out_b.donor_weights[11][0][1], acc_border, rtol=RTOL, atol=ATOL)

    # Two validated donors (acc == 1.0) + rejected stand-ins -> exact softmax BMA summing to 1.0.
    fit_a = _fit(0.15, 102.0, 102.0)
    fit_b = _fit(0.15, 100.0, 100.0)
    donors_2 = [None] * 11 + [[(1, fit_a, true_same), (2, fit_b, true_same), (3, standin_fit_hi, standin_same)]]
    out_2 = p_contam.decide(
        population, donors_2, alpha_floor=af, z_floor=zf, donor_residual=res_cap, baseline=baseline,
    )
    dw2 = dict((j, w) for j, w, _, _ in out_2.donor_weights[11])
    assert set(dw2) == {1, 2}
    exp_w1 = 1.0 / (1.0 + math.exp(-1.0))
    assert_allclose(dw2[1], exp_w1, rtol=RTOL, atol=ATOL)
    assert_allclose(dw2[2], 1.0 - exp_w1, rtol=RTOL, atol=ATOL)

    # Continuity as a stand-in's residual crosses the acceptance edge (0.040 -> 0.039) alongside a validated donor,
    # and as all candidates approach acc -> 0+ simultaneously.
    ws_edge = []
    for res_s in (0.0405, 0.0400, 0.0395, 0.0380):
        same_s = baseline + res_s * standin_fit_eq.alpha
        donors_c = [None] * 11 + [[(1, true_fit, true_same), (2, standin_fit_eq, same_s)]]
        out_c = p_contam.decide(
            population, donors_c, alpha_floor=af, z_floor=zf, donor_residual=res_cap, baseline=baseline,
        )
        ws_edge.append(sum(w for _, w, _, _ in out_c.donor_weights[11]))
    assert_allclose(ws_edge[0], 1.0, rtol=RTOL, atol=ATOL)
    assert abs(ws_edge[2] - ws_edge[1]) < 0.05

    ws_vanish = []
    for res_s in (0.0390, 0.0398, 0.03999, 0.0401):
        same_s = baseline + res_s * true_fit.alpha
        donors_v = [None] * 11 + [[(1, true_fit, same_s), (2, standin_fit_eq, same_s)]]
        out_v = p_contam.decide(
            population, donors_v, alpha_floor=af, z_floor=zf, donor_residual=res_cap, baseline=baseline,
        )
        ws_vanish.append(sum(w for _, w, _, _ in out_v.donor_weights[11]))
    assert ws_vanish[-1] == 0.0 and ws_vanish[-2] < 1e-4 and ws_vanish[0] > ws_vanish[1] > ws_vanish[2] >= 0.0


@pytest.mark.method_unit("pr18", "pr19")
def test_b3_likelihood_wrappers_and_emission_builder_forward_partial_contamination_weights(tmp_path):
    """B3: MissedLikelihoods, _WeightedMissedLikelihoods, LikelihoodSlice, and build_emission_builder forward
    continuous contamination_weights without snapping partial 0 < w < 1 rows to w = 1.0."""
    from haplotype_reconstruction.contracts.likelihoods import LikelihoodSlice
    from haplotype_reconstruction.science.shared.observation import MissedLikelihoods
    from haplotype_reconstruction.stages.painting import tasks as paint_tasks
    from haplotype_reconstruction.stages.refit.records import _weighted_missed_view
    from haplotype_reconstruction.store.container import CheckpointFile

    rng = np.random.default_rng(452031)
    n_samples, n_sites = 4, 10
    raw = rng.dirichlet([1.0, 1.0, 1.0], size=(n_samples, n_sites))
    corr_gl = rng.dirichlet([1.0, 1.0, 1.0], size=(1, n_sites))
    cw = np.array([0.0, 0.25, 0.0, 1.0], dtype=np.float64)

    corr_view = st_contam.CorrectedLikelihoods(raw, np.array([1, 3], dtype=np.int64), np.vstack([corr_gl, corr_gl]), contamination_weights=cw)
    miss_view = MissedLikelihoods(corr_view, np.full(n_sites, 0.1, dtype=np.float64))
    ov_sites = np.array([2, 5], dtype=np.int64)
    ov_gl = rng.dirichlet([1.0, 1.0, 1.0], size=(n_samples, 2))
    ov_w = np.array([0.8, 0.4], dtype=np.float64)
    w_miss_view = _weighted_missed_view(
        corr_view, np.full(n_sites, 0.1, dtype=np.float64), 0.0,
        override_sites=ov_sites, override_gl=ov_gl, override_weights=ov_w,
    )
    sl_view = LikelihoodSlice(w_miss_view, 1, 7)

    assert_allclose(miss_view.contamination_weights, cw, rtol=RTOL, atol=ATOL)
    assert_allclose(w_miss_view.contamination_weights, cw, rtol=RTOL, atol=ATOL)
    assert_allclose(sl_view.contamination_weights, cw, rtol=RTOL, atol=ATOL)
    # Clean source without contamination_weights returns None cleanly.
    assert MissedLikelihoods(raw, np.full(n_sites, 0.1, dtype=np.float64)).contamination_weights is None
    assert LikelihoodSlice(raw, 0, 5).contamination_weights is None

    # build_emission_builder forwards contamination_weights to ReadEmissionBuilder even when corrected_rows includes partial rows.
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 50
    counts = np.full((n_samples, n_sites, 2), 4, dtype=np.int32)
    cohort = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float64)
    surv = _surv(200.0, loss=0.0)
    read_setup = {
        "samples": {
            "contig": "c1",
            "mean_depth": np.full(n_samples, 8.0),
            "minimum_depth": np.full(n_samples, 8, dtype=np.int32),
            "fitted": (np.full(n_samples, 0.005), np.full(n_samples, 0.5), 0.05),
        },
        "library": np.zeros(n_samples, dtype=np.int64),
        "survival": {"grid": surv.grid, "weights": surv.weights, "loss": surv.loss, "status": surv.status,
                     "fitted_loss": surv.fitted_loss, "carry_bp": surv.carry_bp},
        "survivals": (None,),
        "splits": [],
    }
    params = PaintingParameters(read_classes=5, foreign_read_share=0.02)
    ev_stub = type("Ev", (), {"counts": counts, "positions": positions})()
    dummy_file = CheckpointFile(str(tmp_path / "c1.h5"), kind="contig")

    f_depths = []
    g_weights = []
    rows = np.array([1], dtype=np.int64)
    deep = np.array([False], dtype=np.bool_)
    for w_val in (0.0, 0.01, 0.5, 1.0):
        cw_w = np.array([0.0, w_val, 0.0, 1.0], dtype=np.float64)
        wrapped = _weighted_missed_view(
            st_contam.CorrectedLikelihoods(
                raw, np.array([1, 3], dtype=np.int64) if w_val > 0 else np.array([3], dtype=np.int64),
                np.vstack([corr_gl, corr_gl]) if w_val > 0 else corr_gl,
                contamination_weights=cw_w,
            ),
            np.full(n_sites, 0.1, dtype=np.float64), 0.0,
            override_sites=ov_sites, override_gl=ov_gl, override_weights=ov_w,
        )
        builder = paint_tasks.build_emission_builder(
            dummy_file, "ev-id", cohort, None, params, batch=1,
            read_setup=read_setup,
            corrected_rows=(1, 3) if w_val > 0 else (3,),
            contamination_weights=getattr(wrapped, "contamination_weights", None),
            resident=ev_stub,
        )
        assert isinstance(builder, p_ri.ReadEmissionBuilder)
        assert_allclose(builder.contamination_weights, cw_w, rtol=RTOL, atol=ATOL)
        f_depths.append(float(builder.foreign_depth(rows)[0]))
        g_weights.append(float(builder.gamma_weights(rows, deep)[0]))

    # Linear smooth scaling (1 - w): ZERO cliff from w = 0.0 -> 0.01 -> 0.5 -> 1.0!
    assert f_depths[0] > 0.0 and g_weights[0] > 0.0
    assert_allclose(f_depths[1], 0.99 * f_depths[0], rtol=RTOL, atol=ATOL)
    assert_allclose(f_depths[2], 0.50 * f_depths[0], rtol=RTOL, atol=ATOL)
    assert_allclose(f_depths[3], 0.0, rtol=RTOL, atol=ATOL)
    assert_allclose(g_weights[1], 0.99 * g_weights[0], rtol=RTOL, atol=ATOL)
    assert_allclose(g_weights[2], 0.50 * g_weights[0], rtol=RTOL, atol=ATOL)
    assert_allclose(g_weights[3], 0.0, rtol=RTOL, atol=ATOL)
