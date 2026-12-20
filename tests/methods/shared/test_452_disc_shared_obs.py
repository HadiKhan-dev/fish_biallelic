"""Boundary-continuity and known-truth regression tests for v4.52.0 W1B shared & observation smoothing.

Covers all 13 remaining assigned discontinuity IDs plus bonus D03-26:
- Shared reads & read loss: D03-09, D03-10, D03-11, D03-15, D03-16
- Shared yield loss: D03-65
- Shared calibration: D03-36, D03-52, D03-64
- Shared copying & copying model: D03-63, D03-37
- Observation pilot & rate estimation: D03-47, D03-59, D03-26
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from haplotype_reconstruction.science.evidence.read_sharing import ReadSharing, read_sharing
from haplotype_reconstruction.science.observation.estimate import rate_grid, smooth_one_rate, two_level_rate
from haplotype_reconstruction.science.observation.pilot import decode_units, pilot_block_indices
from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.shared import calibration as cal
from haplotype_reconstruction.science.shared import copying, copying_model, read_loss, reads, yield_loss
from haplotype_reconstruction.science.shared.observation import background_likelihoods, refined_maximum
from haplotype_reconstruction.science.shared.parameters import CALIBRATION_EVIDENCE_EDGES, YIELD_DIFF_TOLERANCE

pytestmark = pytest.mark.method_unit(
    "painting:pr10",
    "discovery:di30",
    "genetic_map:cp01",
    "selection:ls01",
    "observation:ob01",
    "refit:fr01",
)


# ---------------------------------------------------------------------------
# D03-15, D03-16, D03-09, D03-10, D03-11: Shared reads & read loss
# ---------------------------------------------------------------------------


def test_d03_15_deep_site_continuous_across_deep_threshold_with_loss():
    """D03-15: exact hypergeometric thinning in _deep_site removes the ~50x jump at depth = deep - 1 -> deep when loss > 0."""
    p = ReadStateParameters()
    minor = 1
    deep = reads.deep_depth(minor, p.deep_tail)
    nmax = deep + p.offsets + 8
    surv = reads.ReadSurvival(
        grid=np.array([0.0, 5000.0]),
        weights=np.array([0.5, 0.5]),
        loss=0.25,
        status="detected",
        fitted_loss=0.25,
        carry_bp=2500.0,
    )
    covering = np.array([float(deep) / 2.0])
    gaps = np.array([0, 500, 500], dtype=np.int64)
    tables = reads.build_tables(gaps, surv, covering, nmax, minor, p)
    d_lo = np.array([[deep - 1, deep - 1, deep - 1]], dtype=np.int64)
    d_hi = np.array([[deep, deep, deep]], dtype=np.int64)
    # operators is the 2nd return value of offset_operators_fast: shape [L-1, S, C, C]
    _, op_lo, _ = reads.offset_operators_fast(d_lo, covering, surv.loss, tables)
    _, op_hi, _ = reads.offset_operators_fast(d_hi, covering, surv.loss, tables)
    # Tail class 0 -> 0 transition probability stays continuous (not a ~50x cliff!).
    ratio = (float(op_hi[0, 0, 0, 0]) + 1e-12) / (float(op_lo[0, 0, 0, 0]) + 1e-12)
    assert 0.3 < ratio < 3.0


def test_d03_16_bilinear_depth_and_survival_interpolation_continuous():
    """D03-16: offset_operators_fast is continuous across depth_step and survival_step bin boundaries."""
    p = ReadStateParameters()
    surv = reads.ReadSurvival(
        grid=np.array([0.0, 5000.0]),
        weights=np.array([0.3, 0.7]),
        loss=0.15,
        status="detected",
        fitted_loss=0.15,
        carry_bp=3500.0,
    )
    gaps = np.array([0, 400, 800, 1200], dtype=np.int64)
    depth = np.array([[2, 3, 2, 1]], dtype=np.int64)
    posts = []
    for cov in np.linspace(0.32, 0.43, 12):
        c_arr = np.array([cov])
        tables = reads.build_tables(gaps, surv, c_arr, 16, 1, p)
        post, _, _ = reads.offset_operators_fast(depth, c_arr, surv.loss, tables)
        posts.append(float(post[1, 0, 0]))
    max_jump = max(abs(b - a) for a, b in zip(posts[:-1], posts[1:], strict=True))
    assert max_jump < 0.015

    w_a = reads.offset_pilot_width(np.array([2.49]), 0.1, p)
    w_b = reads.offset_pilot_width(np.array([2.51]), 0.1, p)
    assert abs(w_b - w_a) <= 1


def test_d03_09_fit_survival_smooth_shrinkage_across_detection_z():
    """D03-09: fit_survival shrinks smoothly to zero survival/loss as max_z -> z+ instead of jumping at z."""
    p = ReadStateParameters()
    edges = np.array([0, 200, 500, 1000, 2000, 5000], dtype=np.int64)
    losses = []
    carries = []
    z_thr = 4.0
    for z_val in np.linspace(3.6, 6.4, 15):
        se = np.full(5, 0.01)
        exc = np.array([z_val * 0.01, z_val * 0.008, z_val * 0.005, 0.0, 0.0])
        sh = ReadSharing(
            edges=edges,
            excess=exc,
            standard_error=se,
            retained=np.array([True, True, True, False, False]),
            phi_bins=np.array([0.5, 0.35, 0.2, 0.0, 0.0]),
            range_bp=1000,
            status="resolved",
            pairs=np.full(5, 5000, dtype=np.int64),
            samples=20,
            sites=1000,
            dispersion=1.0,
            excess_dispersion=0.0,
            pooled=exc,
            pooled_se=se,
            split=exc,
            split_se=se,
            split_share=np.full(5, 0.5),
            split_determined=np.ones(5, dtype=bool),
            pair_depth_ratio=np.ones(5),
            intensity_scale=np.ones(5),
            unseparated=np.zeros(5, dtype=bool),
            clipped=np.zeros(5, dtype=bool),
            depth_spread=0.0,
        )
        law = reads.fit_survival(sh, p, z=z_thr)
        losses.append(float(law.loss))
        carries.append(0.0 if law.carry_bp is None else float(law.carry_bp))
    assert losses[0] == 0.0 and carries[0] == 0.0
    assert carries[-1] > 10.0
    assert all(b >= a - 1e-9 for a, b in zip(carries[:-1], carries[1:], strict=True))
    assert max(b - a for a, b in zip(carries[:-1], carries[1:], strict=True)) < 0.35 * carries[-1]


def test_d03_10_two_means_median_imputation_and_library_groups():
    """D03-10: _two_means retains lag columns with >= 2 finite rows (imputing missing to column median)
    and library_groups runs cleanly on homogeneous clean controls without false splitting."""
    mat = np.array(
        [
            [0.8, 0.6, np.nan],
            [0.75, 0.55, 0.4],
            [0.05, 0.02, 0.01],
            [0.02, 0.01, np.nan],
        ],
        dtype=np.float64,
    )
    labels = reads._two_means(mat, np.array([0, 1, 2], dtype=np.int64), 0, 10)
    assert labels.shape == (4,)
    assert labels[0] == labels[1] and labels[2] == labels[3] and labels[0] != labels[2]

    # Homogeneous independent Poisson depth at realistic sample/site count -> single library group.
    rng = np.random.default_rng(45210)
    depth = rng.poisson(4.0, size=(20, 4000)).astype(np.int64)
    positions = np.arange(1, 4001, dtype=np.int64) * 100
    _, survivals, _, _ = reads.library_groups(depth, positions, "c1", ReadStateParameters(), read_sharing, z=4.0)
    assert len(survivals) == 1


def test_d03_11_read_loss_smooth_activation_near_zero_loss():
    """D03-11: check_zero_loss activates smoothly across law.loss in [0, 0.02] instead of exact law.loss == 0.0 cliff."""
    rng = np.random.default_rng(45211)
    p = ReadStateParameters()
    depth = rng.poisson(5.0, size=(12, 600)).astype(np.int64)
    positions = np.arange(1, 601, dtype=np.int64) * 400
    rows = np.arange(12, dtype=np.int64)
    edges = np.array([0, 400, 1000, 2500, 5000], dtype=np.int64)
    losses = []
    for base_loss in (0.0, 0.005, 0.01, 0.015, 0.02, 0.05):
        law = reads.ReadSurvival(
            grid=np.array([0.0, 5000.0]),
            weights=np.array([0.4, 0.6]),
            loss=base_loss,
            status="detected",
            fitted_loss=base_loss,
            carry_bp=3000.0,
        )
        out_law, _ = read_loss.check_zero_loss(law, depth, rows, positions, edges, p, z=4.0)
        assert math.isfinite(float(out_law.loss))
        losses.append(float(out_law.loss))
    assert max(abs(b - a) for a, b in zip(losses[:-1], losses[1:], strict=True)) <= 0.035


# ---------------------------------------------------------------------------
# D03-65: Yield loss
# ---------------------------------------------------------------------------


def test_d03_65_ordered_yield_het_logs_scale_invariant_and_smooth():
    """D03-65: scale-normalized ordered_yield_het_logs stays smooth down to 1e-300 without _DENOM_FLOOR cliff."""
    ref_pair = yield_loss.ordered_yield_het_logs(3, 5, 0.01, 0.99, 0.5, 0.5, 0.0, 0.0, 0, 2.0, 1.0)
    for scale in (1.0, 1e-10, 1e-25, 1e-50, 1e-150):
        got = yield_loss.ordered_yield_het_logs(
            3, 5, 0.01, 0.99, 0.5, 0.5, 0.0, 0.0, 0, 2.0 * scale, 1.0 * scale
        )
        np.testing.assert_allclose(got, ref_pair, rtol=1e-9, atol=1e-10)
    vals = []
    for delta in np.linspace(-20.0 * YIELD_DIFF_TOLERANCE, 20.0 * YIELD_DIFF_TOLERANCE, 17):
        v0, v1 = yield_loss.ordered_yield_het_logs(
            4, 2, 0.01, 0.99, 0.5, 0.5, 0.0, 0.0, 0, 1.0 + delta, 1.0
        )
        vals.append(v0 - v1)
    assert max(abs(b - a) for a, b in zip(vals[:-1], vals[1:], strict=True)) < 1e-4


# ---------------------------------------------------------------------------
# D03-36, D03-52, D03-64: Calibration
# ---------------------------------------------------------------------------


def test_d03_36_d03_52_d03_64_calibration_continuity_and_binned_parity():
    """D03-36, D03-52, D03-64: piecewise-linear calibrate, smooth tie-band panel_ll, smooth cell_tie weights
    in both single-bin and binned held-out kernels, and continuous _failure_rate -> 1e-12 limit."""
    n_e = len(CALIBRATION_EVIDENCE_EDGES) - 1
    fit = cal.CalibrationFit(
        map_logit=np.linspace(0.0, 8.0, n_e),
        failure_rate=0.0,
        carriers=10_000.0,
        sites=100,
        bins=n_e,
    )
    ps = np.linspace(0.5, 0.99, 200)
    out = cal.calibrate(ps[None, :], np.zeros(len(ps)), np.full(len(ps), 0.5), fit)[0]
    assert out[0] == 0.5
    assert np.all(np.diff(out) >= -1e-12)
    assert float(np.max(np.diff(out))) < 0.05

    # D03-64: _failure_rate approaches _FAILURE_BOUNDS[0] continuously as negative (clean) llr -> 0-.
    r_zero = cal._failure_rate(np.zeros(50))
    r_clean_tiny = cal._failure_rate(np.full(50, -1e-10))
    assert r_zero == cal._FAILURE_BOUNDS[0]
    assert r_clean_tiny == cal._FAILURE_BOUNDS[0]

    # D03-52: smooth C^1 carrier weight ramp across |d| in [cell_tie, 2 * cell_tie] (single-bin & binned parity).
    cell_tie = 0.05
    sites = 10
    rows = np.full((1, sites), 0.001, dtype=np.float64)
    observed = np.ones((3, sites), dtype=bool)
    cohort = np.full((3, sites, 2), 0.25)
    morgans = np.linspace(0.0, 0.002, sites)
    totals_single = []
    totals_binned = []
    for d0 in np.linspace(0.04, 0.11, 15):
        lik = np.full((3, sites, 3), 1e-4, dtype=np.float64)
        lik[:, 1:, 0] = 0.9998
        lik[0, 0, 0] = 1.0 / (1.0 + math.exp(d0))
        lik[0, 0, 2] = math.exp(d0) / (1.0 + math.exp(d0))
        lik[1:, 0, 0] = 1.0 / (1.0 + math.exp(2.1))
        lik[1:, 0, 2] = math.exp(2.1) / (1.0 + math.exp(2.1))
        t_s = cal.block_terms(lik, observed, cohort, rows, 0.01, cell_tie)
        t_b = cal.block_terms(lik, observed, cohort, rows, 0.01, cell_tie, morgans=morgans)
        np.testing.assert_allclose(t_b.heldout, t_s.heldout, rtol=1e-9, atol=1e-10)
        totals_single.append(float(t_s.heldout.sum()))
        totals_binned.append(float(t_b.heldout.sum()))
    assert abs((totals_single[-1] - totals_single[0]) - 1.0) < 1e-9
    assert max(abs(b - a) for a, b in zip(totals_single[:-1], totals_single[1:], strict=True)) < 0.25

    # D03-36: smooth C^1 tie-band panel_ll in both single-bin and binned assign_states.
    h_rows = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int64)
    coh2 = np.full((1, 4, 2), 0.25)
    sample_tie = 0.2
    p_single = []
    p_binned = []
    for delta in np.linspace(-0.5, 0.5, 21):
        logl = np.full((1, 4, 3), -4.0, dtype=np.float64)
        logl[0, :, 0] = -0.5 + 0.25 * delta
        logl[0, :, 2] = -0.5 - 0.25 * delta
        _, _, ps1, _ = cal.assign_states(logl, coh2, h_rows, 5.0, sample_tie=sample_tie)
        _, _, pb1, _ = cal.assign_states(
            logl, coh2, h_rows, 5.0, sample_tie=sample_tie, morgans=np.array([0.0, 0.0, 0.001, 0.001])
        )
        p_single.append(float(ps1[0, 0]))
        p_binned.append(float(pb1[0, 0]))
    assert max(abs(b - a) for a, b in zip(p_single[:-1], p_single[1:], strict=True)) < 0.08
    assert max(abs(b - a) for a, b in zip(p_binned[:-1], p_binned[1:], strict=True)) < 0.08


# ---------------------------------------------------------------------------
# D03-63, D03-37: Copying & copying model
# ---------------------------------------------------------------------------


def test_d03_63_typical_bin_gap_continuous_across_single_to_two_bins():
    """D03-63: typical_bin_gap transitions continuously across sites == sites_per_bin (1 -> 2 bins)."""
    size = 10
    gaps = []
    for n_sites in range(8, 22):
        morgans = np.linspace(0.0, 0.001 * (n_sites - 1), n_sites)
        gaps.append(float(copying.typical_bin_gap([morgans], size)))
    step_10_11 = abs(gaps[3] - gaps[2])
    assert step_10_11 < 0.003


def test_d03_37_copying_model_release_smooth_mass_ramp():
    """D03-37: carrier_mass in release_statistics ramps smoothly across exact_gain in [-favourable_margin, 0]."""
    n, m = 2, 8
    h = np.array([[0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.int64)
    obs = np.ones((n, m), dtype=bool)
    intervals = np.full(m - 1, 1e-4, dtype=np.float64)
    masses = []
    for logit in np.linspace(-2.0, 1.5, 15):
        gl = np.full((n, m, 3), 1e-3, dtype=np.float64)
        gl[:, :, 0] = 0.998
        p_ref = 1.0 / (1.0 + math.exp(logit))
        gl[0, 0] = [p_ref, 0.05, 1.0 - p_ref]
        gl /= gl.sum(axis=-1, keepdims=True)
        prep = copying_model.PreparedBlock(gl, obs, intervals, redraw_rate=2.0, unknown_mass=0.01)
        rel = copying_model.release_statistics(h, np.array([0.5, 0.5]), prep, favourable_margin=1.0, unknown_count_band=1.0)
        masses.append(float(rel["carrier_mass"][0, 0]))
    assert all(b <= a + 1e-9 for a, b in zip(masses[:-1], masses[1:], strict=True))
    assert max(abs(b - a) for a, b in zip(masses[:-1], masses[1:], strict=True)) < 0.35


# ---------------------------------------------------------------------------
# D03-47, D03-59, D03-26: Observation pilot & rate estimation
# ---------------------------------------------------------------------------


def test_d03_47_decode_units_smooth_across_known_unknown_and_state_ties():
    """D03-47: soft-marginal Boltzmann decode_units transitions C^infty-smoothly across known/unknown and state ties."""
    grid = rate_grid(1e-6, 0.25, 11)
    latent = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int8)
    obs = np.ones((1, 6), dtype=bool)
    coh = np.full((1, 6, 2), 0.25, dtype=np.float64)
    gl = np.broadcast_to([0.95, 0.04, 0.01], (1, 6, 3)).copy()
    bg = background_likelihoods(gl, coh)

    lls = []
    for ue in np.linspace(-4.5, -1.5, 25):
        u_ll, _ = decode_units(
            gl, bg, obs, latent, snps_per_bin=6, cohort=coh, switch_penalty=2.0,
            unknown_entry=float(ue), decode_rate=1e-6, grid=grid,
        )
        lls.append(float(u_ll[0, 0]))
    max_step = max(abs(b - a) for a, b in zip(lls[:-1], lls[1:], strict=True))
    total_span = abs(lls[-1] - lls[0])
    assert total_span > 0.1
    assert max_step < 0.25 * total_span


def test_d03_59_smooth_one_rate_and_two_level_rate_continuous():
    """D03-59: smooth_one_rate is continuous across bimodal peak handoffs, and two_level_rate refines continuously."""
    grid = rate_grid(1e-6, 0.3, 31)
    theta = np.log(grid)

    rates = []
    for shift in np.linspace(-4.0, 4.0, 33):
        p1 = -20.0 * (theta - theta[8]) ** 2
        p2 = -20.0 * (theta - theta[22]) ** 2 + shift
        total = np.maximum(p1, p2)
        r_hat, _ = smooth_one_rate(grid, total)
        rates.append(math.log(r_hat))
    assert all(b >= a - 1e-9 for a, b in zip(rates[:-1], rates[1:], strict=True))
    max_log_step = max(b - a for a, b in zip(rates[:-1], rates[1:], strict=True))
    assert max_log_step < 0.25 * (rates[-1] - rates[0])

    uni = -15.0 * (theta - (0.3 * theta[12] + 0.7 * theta[13])) ** 2
    r_smooth, _ = smooth_one_rate(grid, uni)
    r_ref = refined_maximum(grid, uni, int(np.argmax(uni)))
    np.testing.assert_allclose(r_smooth, r_ref, rtol=1e-9, atol=1e-10)

    out_rates = []
    for log_c in np.linspace(theta[8], theta[10], 17):
        u_good = -40.0 * (theta - log_c) ** 2
        u_bad = -40.0 * (theta - theta[24]) ** 2
        units = np.vstack([np.tile(u_good, (15, 1)), np.tile(u_bad, (5, 1))])
        est = two_level_rate(units, 4000, grid, fallback=1e-6)
        assert est.outlier_rate < est.unexplained_rate
        out_rates.append(math.log(est.outlier_rate))
    assert all(b >= a - 1e-6 for a, b in zip(out_rates[:-1], out_rates[1:], strict=True))
    grid_step = theta[1] - theta[0]
    assert max(abs(b - a) for a, b in zip(out_rates[:-1], out_rates[1:], strict=True)) < 0.5 * grid_step


def test_d03_26_pilot_block_indices_midpoint_bp_hash_stability():
    """D03-26: midpoint-bp hashing keeps downstream pilot block selection stable under an upstream boundary insertion."""
    mids_a = np.arange(1, 51, dtype=np.int64) * 500_000
    mids_b = np.concatenate(([250_000], mids_a))
    sel_a = pilot_block_indices("chr1", len(mids_a), 10, midpoints_bp=mids_a)
    sel_b = pilot_block_indices("chr1", len(mids_b), 10, midpoints_bp=mids_b)
    bps_a = set(mids_a[sel_a].tolist())
    bps_b = set(mids_b[sel_b].tolist())
    assert len(bps_a & bps_b) >= 9


def test_m4_two_level_rate_adjacent_grid_optimum_refines_smoothly():
    """m4: adjacent grid optimum (j0 == i0 + 1) refines smoothly off discrete grid points while keeping rate < bad."""
    grid = rate_grid(1e-4, 0.3, 15)
    theta = np.log(grid)
    step = float(theta[1] - theta[0])
    # Sweep good-component peak smoothly across theta[5]..theta[7] with bad component near theta[7.4]
    # so the discrete grid optimum transitions from (5, 7) (j0 = i0 + 2) into adjacent (6, 7) (j0 = i0 + 1).
    out_rates = []
    bad_rates = []
    hit_adjacent_off_grid = False
    for log_c in np.linspace(theta[5] + 0.1 * step, theta[6] + 0.3 * step, 21):
        u_good = -60.0 * (theta - log_c) ** 2
        u_bad = -60.0 * (theta - (theta[7] + 0.25 * step)) ** 2
        units = np.vstack([np.tile(u_good, (16, 1)), np.tile(u_bad, (8, 1))])
        est = two_level_rate(units, 4000, grid, fallback=1e-4)
        assert est.outlier_rate < est.unexplained_rate
        lr = math.log(est.outlier_rate)
        lb = math.log(est.unexplained_rate)
        out_rates.append(lr)
        bad_rates.append(lb)
        if abs(lr - theta[6]) < 0.45 * step and abs(lr - theta[6]) > 1e-3 * step and abs(lb - theta[7]) > 1e-3 * step:
            hit_adjacent_off_grid = True
    assert hit_adjacent_off_grid, "Expected smooth off-grid refinement when j0 == i0 + 1"
    assert all(b >= a - 1e-6 for a, b in zip(out_rates[:-1], out_rates[1:], strict=True))
    assert max(abs(b - a) for a, b in zip(out_rates[:-1], out_rates[1:], strict=True)) < 0.35 * step
    assert max(abs(b - a) for a, b in zip(bad_rates[:-1], bad_rates[1:], strict=True)) < 0.35 * step


def test_favourable_count_credit_at_both_reporting_thresholds():
    """Two equally uncertain carriers cannot acquire one extra supporter by rounding."""
    band = copying_model._CARRIER_BAND
    margin = 2.0**-14
    for carrier, gain, expected in (
        (0.5 + band * 0.5, -3 * margin, 0.5),
        (0.9, -1.5 * margin, 0.5),
        (0.5 + band, -2 * margin, 1.0),
        (0.5 + 1e-12, -3 * margin, 0.0),
        (0.9, -margin - 1e-12, 0.0),
    ):
        # The tiny offsets test the continuous limit at each threshold.
        np.testing.assert_allclose(
            copying_model._favourable_credit(carrier, gain, margin), expected, rtol=1e-9, atol=1e-10
        )
