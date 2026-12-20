"""v4.52.0 Discontinuity Smoothing tests for founder refit & yield loss (W3B-PaintRefit).

Covers boundary continuity and known-truth invariants for:
- D08-08: joint multi-rate site-class mixture over loss_grid (eliminating 5-pt argmax cliff)
- D08-09: hierarchical Empirical-Bayes class_priors shrinkage (eliminating MINIMUM_CLASS_CELLS=4096 cliff)
- D08-17: ungated continuous pair_mass carriers in _artefact_carriers and refit_chromosome yield_loss
- D08-18: smooth posterior-mean site_rates ramped C^1 over [0.5, 0.999] + smooth FR10 attenuation
- D08-19: smooth posterior-mixed gated_site_classes over [0.5, 0.999] + continuous override_weights
- D08-20: continuous log2(carriers) prior interpolation, smooth supporter ramp, and leader-anchored tie balls
- D08-21: continuous lam_eff = max(lam1, 1e-6) floor and lam + 1e-30 in _yield_deviance_fstat
- D08-22: Kish-scaled Laplace distance kernel, weighted quantile + smooth exposure shrinkage, soft multi-scale blend
- D08-23: continuous C^1 prior & supporter attenuation across [0.50, 0.70] in refit_yield_loss
- D08-24: LSE marginalization over DROPOUT_RATE_GRID, compact smoothstep carrier support, smooth pooled site_sum
- D08-30: unconditional dual [0, 1] starts in _start_alleles for all uncalled sites

Continuous assertions use rtol >= 1e-9 / atol >= 1e-10 (AGENTS.md §2.6).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.refit import miss as r_miss
from haplotype_reconstruction.science.refit import refit as r_refit
from haplotype_reconstruction.science.refit import run as r_run
from haplotype_reconstruction.science.refit import yield_loss as r_yl
from haplotype_reconstruction.science.refit.parameters import (
    GAIN_BIN_WIDTH,
    GAIN_LIMIT,
    MISS_BALANCE_GRID,
    MISS_CONVERSION_GRID,
    MISS_MISFIT_GRID,
    MISS_RATE_GRID,
    REFIT_TIE_QUANTUM,
)

# AGENTS.md §2.6: well above last-bit rounding drift, far below any meaningful scientific scale.
RTOL, ATOL = 1e-9, 1e-10


@pytest.mark.method_unit("fr09")
def test_d08_08_d08_30_joint_loss_mixture_and_unconditional_dual_starts():
    """D08-08 & D08-30: fit_site_classes fits all loss_grid rates jointly without argmax cliffs,
    and _start_alleles always searches both [0, 1] starts whenever any founder is uncalled."""
    # D08-30: crossing sum(q2 - q0) == 0 produces identical dual starts.
    released = np.array([[-1, 0, -1], [1, 1, 0]], dtype=np.int8)
    laws_neg = np.full((6, 3, 2), [0.4, 0.1], dtype=np.float64)
    laws_pos = np.full((6, 3, 2), [0.1, 0.4], dtype=np.float64)
    s_n, a_n, b_n = r_miss._start_alleles(released, laws_neg)
    s_p, a_p, b_p = r_miss._start_alleles(released, laws_pos)
    assert_array_equal(s_n, s_p)
    assert_array_equal(a_n, a_p)
    assert_array_equal(b_n, [True, False, True])
    assert_array_equal(b_n, b_p)

    # D08-08: two adjacent loss rates (0.7 and 0.8) nearly tied -> continuous hard_rate, zero 0.10 jump!
    n_sites = 400
    g_loss = np.asarray(MISS_RATE_GRID, dtype=np.float64)
    g_conv = np.asarray(MISS_CONVERSION_GRID, dtype=np.float64)
    g_mis = np.asarray(MISS_MISFIT_GRID, dtype=np.float64)
    g_bal = np.asarray(MISS_BALANCE_GRID, dtype=np.float64)

    def _make_prof(delta: float):
        alt_l = np.full((n_sites, len(g_loss)), -30.0)
        ref_l = np.full((n_sites, len(g_loss)), -30.0)
        # 10 hard sites preferring loss_grid[2]=0.7 and 10 preferring loss_grid[3]=0.8 (old 5-pt argmax jumped 0.7 -> 0.8 at delta=0!)
        alt_l[:10, 2] = 12.5 - delta
        alt_l[:10, 3] = 12.0 + delta
        alt_l[10:20, 2] = 12.0 - delta
        alt_l[10:20, 3] = 12.5 + delta
        return r_miss.SiteProfiles(
            sites=np.arange(n_sites, dtype=np.int64),
            cells=np.full(n_sites, 10, dtype=np.int64),
            ordinary=np.zeros(n_sites),
            alt_loss=alt_l,
            ref_loss=ref_l,
            ref_to_alt=np.full((n_sites, len(g_conv)), -30.0),
            alt_to_ref=np.full((n_sites, len(g_conv)), -30.0),
            misfit=np.full((n_sites, len(g_mis)), -30.0),
            alt_deficit=np.full((n_sites, len(g_bal)), -30.0),
            ref_deficit=np.full((n_sites, len(g_bal)), -30.0),
            loss_grid=g_loss,
            conversion_grid=g_conv,
            misfit_grid=g_mis,
            balance_grid=g_bal,
        )

    f_lo, _ = r_miss.fit_site_classes([_make_prof(-1e-3)])
    f_hi, _ = r_miss.fit_site_classes([_make_prof(+1e-3)])
    assert 0.70 < f_lo.hard_rate < 0.80 and 0.70 < f_hi.hard_rate < 0.80
    assert abs(f_hi.hard_rate - f_lo.hard_rate) < 5e-3


@pytest.mark.method_unit("fr09")
def test_d08_18_d08_19_smooth_site_rates_and_gated_classes():
    """D08-18 & D08-19: site_rates and gated_site_classes ramp C^1 continuously over [0.5, 0.999] with zero cliff."""
    g_loss = np.asarray(MISS_RATE_GRID, dtype=np.float64)
    g_conv = np.asarray(MISS_CONVERSION_GRID, dtype=np.float64)
    g_mis = np.asarray(MISS_MISFIT_GRID, dtype=np.float64)
    g_bal = np.asarray(MISS_BALANCE_GRID, dtype=np.float64)

    # D08-18: sweep loss posterior w from 0.49 to 1.0 -> rate moves smoothly from 0 to E[m|ALT].
    ws = np.linspace(0.49, 1.0, 20)
    prof = r_miss.SiteProfiles(
        sites=np.arange(len(ws), dtype=np.int64),
        cells=np.full(len(ws), 10, dtype=np.int64),
        ordinary=np.zeros(len(ws)),
        alt_loss=np.tile(np.array([-5.0, -2.0, 10.0, 10.0, -1.0]), (len(ws), 1)),
        ref_loss=np.full((len(ws), len(g_loss)), -20.0),
        ref_to_alt=np.full((len(ws), len(g_conv)), -20.0),
        alt_to_ref=np.full((len(ws), len(g_conv)), -20.0),
        misfit=np.full((len(ws), len(g_mis)), -20.0),
        alt_deficit=np.full((len(ws), len(g_bal)), -20.0),
        ref_deficit=np.full((len(ws), len(g_bal)), -20.0),
        loss_grid=g_loss,
        conversion_grid=g_conv,
        misfit_grid=g_mis,
        balance_grid=g_bal,
    )
    weight = np.column_stack([ws, np.zeros_like(ws)])
    uniform = (1.0,) * len(r_miss._component_groups_joint(prof)[0])
    sites, rates = r_miss.site_rates(prof, weight, uniform)
    dense = np.zeros(len(ws), dtype=np.float64)
    dense[sites] = rates
    assert dense[0] == 0.0  # w = 0.49 <= 0.5
    assert_allclose(dense[-1], 0.75, rtol=1e-4, atol=1e-4)  # exact softmax mean of tied 0.7 & 0.8
    assert np.all(np.diff(dense) >= -1e-12)
    assert float(np.max(np.diff(dense))) < 0.12  # smooth C^1 transition, no 0.75 jump at 0.999!

    # D08-19: sweep conversion log-likelihood continuously across w_conv in (0.4, 0.9999) -> smooth class_weights.
    lls = np.linspace(0.0, 14.0, 25)
    p_conv = r_miss.SiteProfiles(
        sites=np.arange(len(lls), dtype=np.int64),
        cells=np.full(len(lls), 10, dtype=np.int64),
        ordinary=np.zeros(len(lls)),
        alt_loss=np.full((len(lls), len(g_loss)), -30.0),
        ref_loss=np.full((len(lls), len(g_loss)), -30.0),
        ref_to_alt=np.column_stack([lls, np.full((len(lls), len(g_conv) - 1), -30.0)]),
        alt_to_ref=np.full((len(lls), len(g_conv)), -30.0),
        misfit=np.full((len(lls), len(g_mis)), -30.0),
        alt_deficit=np.full((len(lls), len(g_bal)), -30.0),
        ref_deficit=np.full((len(lls), len(g_bal)), -30.0),
        loss_grid=g_loss,
        conversion_grid=g_conv,
        misfit_grid=g_mis,
        balance_grid=g_bal,
    )
    n_comp = 1 + 2 * len(g_loss) + 2 * len(g_conv) + len(g_mis) + 2 * len(g_bal)
    comp_shares = np.full(n_comp, 1e-4, dtype=np.float64)
    comp_shares[0] = 1.0 - comp_shares[1:].sum()
    fake_fit = r_miss.SiteClasses(
        0.7, (0.99, 0.001, 0.005, 0.002, 0.002), 0.0, len(lls), 0, (len(lls), 0, 0, 0, 0), 1,
        component_shares=tuple(comp_shares.tolist()),
    )
    cs, cw = r_miss.gated_site_classes(p_conv, fake_fit)
    ov_w = np.zeros(len(lls), dtype=np.float64)
    ov_w[cs] = 1.0 - cw[:, 0]
    assert ov_w[0] == 0.0 and ov_w[-1] > 0.99
    assert np.all(np.diff(ov_w) >= -1e-12)
    assert float(np.max(np.diff(ov_w))) < 0.35  # smooth C^1 transition instead of 0 -> 1 cliff at 0.999


@pytest.mark.method_unit("fr07")
def test_d08_09_class_priors_no_4096_cliff():
    """D08-09: crossing MINIMUM_CLASS_CELLS (4095 -> 4096) produces negligible smooth penalty change."""
    bins = 2 * round(GAIN_LIMIT / GAIN_BIN_WIDTH) + 1
    centre = bins // 2
    lo = centre - 40   # -2.0 nats
    hi = centre + 40   # +2.0 nats
    # Test both single-class total crossing 4095 -> 4096 (old `reached` collapse) and class-1 crossing 4095 -> 4096
    h_4095 = np.zeros((7, bins), dtype=np.int64)
    h_4095[1, lo] = 4000
    h_4095[1, hi] = 95
    h_4096 = h_4095.copy()
    h_4096[1, hi] = 96
    p_4095 = r_refit.class_priors(h_4095)
    p_4096 = r_refit.class_priors(h_4096)
    # Previously jumped from floor penalty (9.01 nats) to ~3.7 nats (5.3-nat cliff)! Now < 0.02 nats.
    assert abs(float(p_4096.penalty[1] - p_4095.penalty[1])) < 0.02

    # Multi-class case: class 1 crossing 4095 -> 4096 alongside class 2 with 10,000 cells.
    h2_lo = h_4095.copy()
    h2_lo[2, lo] = 9900
    h2_lo[2, hi] = 100
    h2_hi = h2_lo.copy()
    h2_hi[1, hi] = 96
    q_lo = r_refit.class_priors(h2_lo)
    q_hi = r_refit.class_priors(h2_hi)
    assert float(np.max(np.abs(q_hi.penalty[1:] - q_lo.penalty[1:]))) < 0.02


@pytest.mark.method_unit("fr02", "fr03")
def test_d08_20_continuous_threshold_interpolation_and_leader_anchored_ties():
    """D08-20: _interpolated_threshold eliminates carrier-class step jumps at 2.5, 4.5, 8.5, 16.5, 32.5,
    and _decision_order uses leader-anchored balls with no 4q -> 0 wide-class collapse."""
    thr = np.array([np.inf, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0], dtype=np.float64)
    # Check continuity across every former class edge!
    for edge in (2.5, 4.5, 8.5, 16.5, 32.5):
        t_lo = r_refit._interpolated_threshold(edge - 1e-4, thr)
        t_hi = r_refit._interpolated_threshold(edge + 1e-4, thr)
        assert abs(t_hi - t_lo) < 1e-3

    # Leader-anchored balls: chain of 6 moves spaced by 0.9q never collapses from 4q -> 0 singletons.
    values = 1.0 + np.arange(6, dtype=np.float64) * (0.9 * REFIT_TIE_QUANTUM)
    carriers = np.full(6, 2, dtype=np.int64)
    cls_fwd = np.empty(6, dtype=np.int64)
    cls_rev = np.empty(6, dtype=np.int64)
    r_refit._decision_order(values, carriers, 6, False, cls_fwd)
    r_refit._decision_order(values, carriers, 6, True, cls_rev)
    assert_array_equal(cls_fwd, cls_rev)
    # Forms 3 bounded leader balls {5,4}, {3,2}, {1,0} (each span 0.9q <= q), NOT 6 collapsed singletons.
    assert np.unique(cls_fwd).size == 3


@pytest.mark.method_unit("fr10")
def test_d08_21_yield_deviance_fstat_continuous_at_1e6_and_1e30():
    """D08-21: _yield_deviance_fstat has no 1e6 chi2 jump at lam1 = 1e-6 or deviance drop at lam1 = 1e-30."""
    W_O = np.ascontiguousarray(np.array([[1.0], [1.0], [1.0], [1.0]], dtype=np.float64))
    W_O.flags.writeable = False
    mu = np.ascontiguousarray(np.ones(4, dtype=np.float64))
    mu.flags.writeable = False
    vn = np.arange(4, dtype=np.int64)
    va = np.array([0, 0, 1, 1], dtype=np.int64)
    vc = np.array([0, 0, 1, 1], dtype=np.int64)
    f_lo, _, _, phi_lo = r_yl._yield_deviance_fstat(
        0, 1.0, W_O, mu, 4, vn, va, vc, np.array([0.99e-6, 1.0]), 0.5, 2
    )
    f_hi, _, _, phi_hi = r_yl._yield_deviance_fstat(
        0, 1.0, W_O, mu, 4, vn, va, vc, np.array([1.01e-6, 1.0]), 0.5, 2
    )
    # Previously phi jumped by ~5e5x across 1e-6! Now agrees within 2%.
    assert abs(phi_hi - phi_lo) / max(phi_lo, 1.0) < 0.02
    assert abs(f_hi - f_lo) / max(f_lo, 1e-9) < 0.02


@pytest.mark.method_unit("fr10")
def test_d08_22_laplace_kernel_bp_continuity_and_chunk_parity():
    """D08-22: shifting a marker by 1 bp across 150 bp moves yield estimates smoothly (no boxcar cliff),
    and chunked streaming matches unchunked Laplace kernel within rtol=1e-9 / atol=1e-10."""
    rng = np.random.default_rng(45222)
    N, K, L = 40, 4, 60
    pos_a = np.arange(1, L + 1, dtype=np.int64) * 50
    pos_b = pos_a.copy()
    # Shift site 23 across the former 150 bp boundary relative to site 20 (150 bp -> 151 bp)
    pos_b[23] += 1
    edges = np.array([0, int(pos_b[-1]) + 10], dtype=np.int64)
    x0 = np.array([[n % K] for n in range(N)], dtype=np.int64)
    x1 = np.array([[(n // K) % K] for n in range(N)], dtype=np.int64)
    ymap = np.ones((K, L), dtype=np.float64)
    ymap[0, 15:35] = 0.05
    lam = 10.0 * 0.5 * (ymap[x0[:, 0]] + ymap[x1[:, 0]])
    dp = rng.poisson(lam).astype(np.int32)
    counts = np.ascontiguousarray(np.stack([dp, np.zeros_like(dp)], axis=-1), dtype=np.int32)
    excl = np.zeros(N, dtype=bool)
    mu, sdp, den = r_yl.contig_depth_profile(counts, excl)
    sidx = np.arange(L, dtype=np.int64)
    est_a = r_yl.estimate_component_yields(counts, sidx, pos_a, x0, x1, edges, excl, K, mu, sdp, den)
    est_b = r_yl.estimate_component_yields(counts, sidx, pos_b, x0, x1, edges, excl, K, mu, sdp, den)
    # 1 bp shift changes f_stat at site 20 smoothly (< 1% relative change, no boxcar jump).
    assert abs(est_b.f_stat[20] - est_a.f_stat[20]) / max(est_a.f_stat[20], 1.0) < 0.02

    # Chunked streaming parity (force chunking by setting _YIELD_CHUNK_TARGET_BYTES small).
    old_cap = r_yl._YIELD_CHUNK_TARGET_BYTES
    try:
        r_yl._YIELD_CHUNK_TARGET_BYTES = N * 12 * 16
        est_ch = r_yl.estimate_component_yields(counts, sidx, pos_a, x0, x1, edges, excl, K, mu, sdp, den)
    finally:
        r_yl._YIELD_CHUNK_TARGET_BYTES = old_cap
    assert_array_equal(est_ch.active_sites, est_a.active_sites)
    assert_allclose(est_ch.rho_loss, est_a.rho_loss, rtol=RTOL, atol=ATOL)
    assert_allclose(est_ch.f_stat, est_a.f_stat, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("fr10")
def test_d08_23_yield_refit_no_cliff_at_rho_070():
    """D08-23: crossing rho = 0.70 downward does not violently wipe a weakly supported intact base call to -1."""
    K, N = 2, 4
    # Founder 0 called 0 in primary refit: 1 hom (0,0) + 2 het (0,1) with 1 REF read each -> ~5.9 nats < 6.907 alone,
    # > 6.907 with prior penalty 8.0!
    labels = np.array([[[0], [0]], [[0], [1]], [[0], [1]], [[1], [1]]], dtype=np.int16)
    counts = np.array([[[1, 0]], [[1, 0]], [[1, 0]], [[4, 0]]], dtype=np.int32)
    base = np.array([[0], [0]], dtype=np.int8)
    pm = np.ones((N, 1), dtype=np.float64)
    obs = np.ones((N, 1), dtype=bool)
    laws = np.full((N, 1, 2), 0.25)
    err = np.full(N, 0.01)
    het = np.full(N, 0.5)
    sidx = np.array([0], dtype=np.int64)
    kept = np.ones(1, dtype=bool)
    priors = np.full((K, 1), 8.0, dtype=np.float64)

    rel_hi, _ = r_yl.refit_yield_loss(
        base, base, kept, labels, pm, obs, counts, sidx, laws, sidx, np.array([[0.701], [1.0]]),
        err, het, 0.0, 0.01, 0.0, 2, prior_penalties=priors,
    )
    rel_lo, _ = r_yl.refit_yield_loss(
        base, base, kept, labels, pm, obs, counts, sidx, laws, sidx, np.array([[0.699], [1.0]]),
        err, het, 0.0, 0.01, 0.0, 2, prior_penalties=priors,
    )
    # Previously rel_hi[0, 0] == 0 while rel_lo[0, 0] == -1 (instant cliff at 0.70)! Now both stay 0!
    assert rel_hi[0, 0] == 0 and rel_lo[0, 0] == 0

    # At severe deletion (rho = 0.20, w_dep == 1.0 -> flat prior), weak evidence < 6.907 is still withheld to -1.
    rel_del, _ = r_yl.refit_yield_loss(
        base, base, kept, labels, pm, obs, counts, sidx, laws, sidx, np.array([[0.20], [1.0]]),
        err, het, 0.0, 0.01, 0.0, 2, prior_penalties=priors,
    )
    assert rel_del[0, 0] == -1


@pytest.mark.method_unit("fr10")
def test_d08_24_artefact_withholding_smooth_lse_and_carrier_support():
    """D08-24: artefact statistics (llr_a1, sup_a1, sup_hom, sup_all) vary continuously with pair_mass (no floor/best_g jumps)."""
    K, N = 2, 10
    lab0 = np.zeros((N, 1), dtype=np.int64)
    lab1 = np.ones((N, 1), dtype=np.int64)
    counts = np.zeros((N, 1, 2), dtype=np.int32)
    counts[:2, 0] = [4, 4]   # 2 surviving heterozygotes
    counts[2:, 0] = [10, 0]  # 8 dropped hom-REF carriers
    released = np.zeros((K, 1), dtype=np.int8)
    laws = np.full((N, 1, 2), [0.8, 0.04], dtype=np.float64)
    err = np.full(N, 0.005)
    het = np.full(N, 0.5)
    llrs = []
    sups = []
    for m_val in np.linspace(0.60, 0.90, 7):
        _, _, _, st = r_yl.withhold_artefact_alleles(
            released, np.ones(1, dtype=bool), lab0, lab1, np.zeros(1, dtype=np.int64),
            np.full((N, 1), m_val), counts, np.zeros(1, dtype=np.int64), laws,
            np.zeros(0, dtype=np.int64), np.ones((K, 0)), err, het, 0.0, 0.003, 0.0007, 2,
            return_stats=True,
        )
        llrs.append(float(st["llr_a1"][0, 0]))
        sups.append(float(st["sup_a1"][0, 0]))
    # Continuous strictly increasing in pair_mass (no 0 -> 1 integer floor jumps in sup_a1!).
    assert np.all(np.diff(llrs) > 0.0)
    assert np.all(np.diff(sups) > 0.0)
    assert float(np.max(np.diff(sups))) < 0.25


@pytest.mark.method_unit("fr08", "fr10")
def test_d08_17_ungated_carriers_ignore_09_release_gate():
    """D08-17: _artefact_carriers uses decoded paths weighted by pair_masses regardless of component.labels (-1 at qf=0.899)."""
    paths = np.array([[[0], [1]], [[0], [0]]], dtype=np.int64)
    pair_states = np.array([[[[0, 1]]], [[[0, 0]]]], dtype=np.uint8)
    pm_hi = np.array([[[0.901]], [[0.95]]], dtype=np.float32)
    pm_lo = np.array([[[0.899]], [[0.95]]], dtype=np.float32)
    states = SimpleNamespace(n_states=3, classes=((0,), (1,)), anchored=np.array([True, True]))
    bins = SimpleNamespace(n_bins=1, edges=np.array([0, 1000], dtype=np.int64))
    panel = SimpleNamespace(positions=np.array([500], dtype=np.int64))
    comp_hi = SimpleNamespace(
        labels=paths.copy(), paths=paths, pair_states=pair_states, pair_masses=pm_hi,
        states=states, bins=bins, eligible=np.array([True, True]),
    )
    # Simulate qf=0.899 failing release_tracks -> labels[0] becomes -1, while paths stay [0, 1]!
    labels_lo = paths.copy()
    labels_lo[0, :, :] = -1
    comp_lo = SimpleNamespace(
        labels=labels_lo, paths=paths, pair_states=pair_states, pair_masses=pm_lo,
        states=states, bins=bins, eligible=np.array([True, True]),
    )
    l0_hi, l1_hi, _, m_hi = r_run._artefact_carriers(comp_hi, panel)
    l0_lo, l1_lo, _, m_lo = r_run._artefact_carriers(comp_lo, panel)
    assert_array_equal(l0_hi, l0_lo)
    assert_array_equal(l1_hi, l1_lo)
    assert abs(float(m_hi[0, 0] - m_lo[0, 0])) < 0.003


@pytest.mark.method_unit("fr07")
def test_m2_class_priors_single_neighbor_cell_does_not_collapse_penalty():
    """M2: 1 positive-gain cell in an adjacent class must not amplify 1391x or collapse penalty[1] to 0."""
    bins = 2 * round(GAIN_LIMIT / GAIN_BIN_WIDTH) + 1
    centre = bins // 2
    lo = centre - 40   # -2.0 nats
    hi = centre + 200  # +10.0 nats

    h_base = np.zeros((7, bins), dtype=np.int64)
    h_base[1, lo] = 4000
    h_one_nb = h_base.copy()
    h_one_nb[2, hi] = 1  # single positive-gain cell in adjacent class 2

    p_base = r_refit.class_priors(h_base)
    p_one = r_refit.class_priors(h_one_nb)
    # Previously (_EB_NEIGHBOR_CELLS / n_nb) amplified 1 cell to 512 cells and crashed penalty[1] from ~9.011 -> 0.000!
    assert float(p_base.penalty[1]) > 8.5
    assert float(p_one.penalty[1]) > 8.0
    assert abs(float(p_one.penalty[1] - p_base.penalty[1])) < 0.5

    # Asymptotic borrowing still tracks a large neighbor class (n_nb >> 512).
    h_large = np.zeros((7, bins), dtype=np.int64)
    h_large[1, lo] = 50
    h_large[2, lo] = 9000
    h_large[2, hi] = 1000
    p_large = r_refit.class_priors(h_large)
    assert 1.5 < float(p_large.penalty[1]) < 3.5


@pytest.mark.method_unit("fr10")
def test_m8_yield_refit_no_withhold_cliff_for_mild_negative_evidence():
    """M8: crossing rho = 0.7000 -> 0.6999 on a base-called cell with mild negative evidence and
    base_prior <= release_log_odds (and s_signed == 0 or n_sc == 0) has ZERO withhold cliff."""
    from haplotype_reconstruction.science.shared.parameters import RELEASE_LOG_ODDS

    K, N = 2, 4
    # Founder 0 called 1 in base refit; its hom (0,0) and het (0,1) carriers have slight REF tilt (mild e1 < 0, s1m == 0).
    labels = np.array([[[0], [0]], [[0], [1]], [[0], [1]], [[1], [1]]], dtype=np.int16)
    counts = np.array([[[2, 1]], [[2, 1]], [[2, 1]], [[4, 0]]], dtype=np.int32)
    base = np.array([[1], [0]], dtype=np.int8)
    pm = np.ones((N, 1), dtype=np.float64)
    obs = np.ones((N, 1), dtype=bool)
    laws = np.full((N, 1, 2), 0.25)
    err = np.full(N, 0.01)
    het = np.full(N, 0.5)
    sidx = np.array([0], dtype=np.int64)
    kept = np.ones(1, dtype=bool)

    # Test with base_prior == RELEASE_LOG_ODDS, base_prior < RELEASE_LOG_ODDS (1.0 nat), and degenerate base_prior == 0.0 (F6).
    for bp_val in (float(RELEASE_LOG_ODDS), 1.0, 0.0):
        priors = np.full((K, 1), bp_val, dtype=np.float64)
        rel_7000, _ = r_yl.refit_yield_loss(
            base, base, kept, labels, pm, obs, counts, sidx, laws, sidx, np.array([[0.7000], [1.0]]),
            err, het, 0.0, 0.01, 0.0, 2, prior_penalties=priors,
        )
        rel_6999, _ = r_yl.refit_yield_loss(
            base, base, kept, labels, pm, obs, counts, sidx, laws, sidx, np.array([[0.6999], [1.0]]),
            err, het, 0.0, 0.01, 0.0, 2, prior_penalties=priors,
        )
        # ZERO withhold cliff across 0.7000 -> 0.6999!
        assert rel_7000[0, 0] == 1 and rel_6999[0, 0] == 1
        # Severe deletion (rho = 0.50, w_dep == 1.0) still withholds to -1 identically to flat-prior FR10.
        rel_5000, _ = r_yl.refit_yield_loss(
            base, base, kept, labels, pm, obs, counts, sidx, laws, sidx, np.array([[0.5000], [1.0]]),
            err, het, 0.0, 0.01, 0.0, 2, prior_penalties=priors,
        )
        assert rel_5000[0, 0] == -1

        # Exact 0/1 REF/ALT swap equivariance across the transition band.
        counts_sw = counts[:, :, ::-1].copy()
        base_sw = np.where(base >= 0, 1 - base, -1).astype(np.int8)
        for rho_val in (0.7000, 0.6999, 0.6500, 0.5500, 0.5000):
            r_orig, _ = r_yl.refit_yield_loss(
                base, base, kept, labels, pm, obs, counts, sidx, laws, sidx, np.array([[rho_val], [1.0]]),
                err, het, 0.0, 0.01, 0.0, 2, prior_penalties=priors,
            )
            r_swap, _ = r_yl.refit_yield_loss(
                base_sw, base_sw, kept, labels, pm, obs, counts_sw, sidx, laws, sidx, np.array([[rho_val], [1.0]]),
                err, het, 0.0, 0.01, 0.0, 2, prior_penalties=priors,
            )
            assert_array_equal(np.where(r_swap >= 0, 1 - r_swap, -1), r_orig)

    # Also test n_sc == 0 (sole het carrier paired with uncalled partner -1): zero cliff at 0.7000 -> 0.6999,
    # still withheld at rho = 0.50 (w_dep == 1.0).
    base_un = np.array([[1], [-1]], dtype=np.int8)
    labels_het = np.array([[[0], [1]], [[0], [1]], [[1], [1]], [[1], [1]]], dtype=np.int16)
    priors_rel = np.full((K, 1), float(RELEASE_LOG_ODDS), dtype=np.float64)
    r_nsc_hi, _ = r_yl.refit_yield_loss(
        base_un, base_un, kept, labels_het, pm, obs, counts, sidx, laws, sidx, np.array([[0.7000], [1.0]]),
        err, het, 0.0, 0.01, 0.0, 2, prior_penalties=priors_rel,
    )
    r_nsc_lo, _ = r_yl.refit_yield_loss(
        base_un, base_un, kept, labels_het, pm, obs, counts, sidx, laws, sidx, np.array([[0.6999], [1.0]]),
        err, het, 0.0, 0.01, 0.0, 2, prior_penalties=priors_rel,
    )
    r_nsc_50, _ = r_yl.refit_yield_loss(
        base_un, base_un, kept, labels_het, pm, obs, counts, sidx, laws, sidx, np.array([[0.5000], [1.0]]),
        err, het, 0.0, 0.01, 0.0, 2, prior_penalties=priors_rel,
    )
    assert r_nsc_hi[0, 0] == 1 and r_nsc_lo[0, 0] == 1 and r_nsc_50[0, 0] == -1


@pytest.mark.method_unit("fr09", "fr10")
def test_b3_end_to_end_partial_contamination_continuity_overrides_and_refit(tmp_path):
    """B3: w: 0.0 -> 0.01 -> 0.5 -> 1.0 flows continuously through CorrectedLikelihoods -> site_class_overrides ->
    missed_evidence -> refit_chromosome / refit_yield_loss with ZERO 0 -> 0.01 cliff even when corrected_rows includes
    the partial sample."""
    from haplotype_reconstruction.contracts.evidence import ContigEvidence, ReadModelFit
    from haplotype_reconstruction.contracts.painting import (
        ComponentPainting,
        Painting,
        PaintingBins,
        PaintingStates,
        PaintingTransitions,
        TrackStatus,
    )
    from haplotype_reconstruction.contracts.panels import ComponentPanel
    from haplotype_reconstruction.contracts.refit import SiteMiss
    from haplotype_reconstruction.science.painting.parameters import PaintingParameters
    from haplotype_reconstruction.science.refit.parameters import RefitParameters
    from haplotype_reconstruction.stages.painting.contamination import CorrectedLikelihoods
    from haplotype_reconstruction.stages.refit import records as refit_records
    from haplotype_reconstruction.store.store import CheckpointStore

    N, K, L = 24, 2, 30
    positions = np.arange(1, L + 1, dtype=np.int64) * 500
    counts = np.zeros((N, L, 2), dtype=np.int32)
    # Samples 0..11 carry het (0, 1); samples 12..23 carry hom (1, 1).
    # Sites 0..29: founder 0 has REF=0, founder 1 has ALT=1.
    # Outside deletion (sites 0..9, 20..29): het (0,1) has ~[10, 10], hom (1,1) has [0, 20].
    counts[:12, :, 0] = 10
    counts[:12, :, 1] = 10
    counts[12:, :, 1] = 20
    # At sites 10..19, founder 0 is strongly deleted (rho[0] ~ 0.08, rho[1] = 1.0):
    # het (0, 1) carriers drop from total depth 20 to ~11 ([1, 10]) while hom (1, 1) stays at 20 ([0, 20]).
    counts[:12, 10:20, 0] = 1
    counts[:12, 10:20, 1] = 10
    # At site 15, founder 0 is uncalled (-1) in panel.released; only samples 0 and 1 are observed with [3, 18]:
    # Under primary refit (rho=1.0, p_het=0.5), 0.5^21 = 4.77e-7 < 0.01^3 * 0.99^18 = 8.34e-7 so primary refit
    # cannot fill 0, while under FR10 (rho[0] ~ 0.1, p_ref ~ 0.09..0.14), [3, 18] strongly favours (0, 1) over (1, 1)
    # (+5.3 nats per carrier, > RELEASE_LOG_ODDS across 2 carriers, and not withheld by M-B16)!
    counts[:12, 15, :] = 0
    counts[0, 15] = [3, 18]
    counts[1, 15] = [3, 18]

    # Simple binomial GLs from counts (err = 0.01)
    err_rate = 0.01
    alt_c = counts[:, :, 1].astype(np.float64)
    ref_c = counts[:, :, 0].astype(np.float64)
    raw_l = np.stack([
        (err_rate ** alt_c) * ((1.0 - err_rate) ** ref_c),
        (0.5 ** (alt_c + ref_c)),
        ((1.0 - err_rate) ** alt_c) * (err_rate ** ref_c),
    ], axis=-1)
    raw_l /= np.maximum(raw_l.sum(axis=-1, keepdims=True), 1e-300)
    raw_l[counts.sum(axis=-1) == 0] = 1.0 / 3.0
    observed = counts.sum(axis=-1) > 0

    loo = np.full((N, L, 2), [0.25, 0.25], dtype=np.float32)
    sample_ids = tuple(f"s{i}" for i in range(N))
    err_logit = float(np.log(err_rate / (1.0 - err_rate)))
    read_model = ReadModelFit(
        name="fixed",
        error_logit=np.full(N, err_logit, dtype=np.float64),
        balance_logit=np.zeros(N, dtype=np.float64),
        log_concentration=None,
        mixing=np.zeros((N, 2), dtype=np.float64),
        success=True,
        details={},
    )

    released = np.zeros((K, L), dtype=np.int8)
    released[1, :] = 1
    released[0, 15] = -1  # FR10 fill target where sample 0 is decisive 2nd supporter!
    panel = ComponentPanel(
        index=0,
        start=0,
        stop=1,
        positions=positions,
        released=released.copy(),
        inference=released.copy(),
        kept=np.ones(L, dtype=bool),
        alt_probability=np.where(released >= 0, released.astype(np.float64), 0.5),
        support=np.full((K, L), 10.0, dtype=np.float64),
        atomic_offsets=np.array([0], dtype=np.int64),
        atomic_site_starts=np.array([0], dtype=np.int64),
        rows=np.arange(K, dtype=np.int32)[:, None],
    )
    states = PaintingStates(
        site_indices=np.arange(L, dtype=np.int64),
        positions=positions,
        named_alleles=released.copy(),
        classes=((0,), (1,)),
        background_frequency=np.full(L, 0.5, dtype=np.float64),
    )
    bins = PaintingBins(
        starts=np.array([0], dtype=np.int64),
        stops=np.array([L], dtype=np.int64),
        centers=np.array([float(positions.mean())], dtype=np.float64),
        edges=np.array([0, int(positions[-1]) + 100], dtype=np.int64),
        window_index=np.array([0], dtype=np.int64),
    )
    paths = np.zeros((N, 2, 1), dtype=np.int8)
    paths[:12, 0, 0] = 0
    paths[:12, 1, 0] = 1
    paths[12:, :, 0] = 1
    pair_states = np.zeros((N, 1, 1, 2), dtype=np.uint8)
    pair_states[:12, 0, 0, :] = [0, 1]
    pair_states[12:, 0, 0, :] = [1, 1]
    pair_masses = np.ones((N, 1, 1), dtype=np.float32)
    member_ids = paths.astype(np.int32)
    comp = ComponentPainting(
        panel=panel,
        states=states,
        bins=bins,
        transitions=PaintingTransitions(
            n_states=3,
            reset=np.zeros(0, dtype=np.float64),
            destination=np.array([0.495, 0.495, 0.01], dtype=np.float64),
        ),
        local_keys=np.array([[0, 1, 2]], dtype=np.int32),
        eligible=np.ones(N, dtype=bool),
        labels=paths.astype(np.int32),
        classes=paths.astype(np.int32),
        status=np.full((N, 2, 1), int(TrackStatus.SINGLETON_NAMED), dtype=np.uint8),
        direct=np.ones((N, 2, 1), dtype=bool),
        member_ids=member_ids,
        member_sets=((0,), (1,)),
        switch_counts=np.zeros((N, 2), dtype=np.int64),
        paths=paths,
        pair_states=pair_states,
        pair_masses=pair_masses,
    )
    painting = Painting(
        contig="c1",
        sample_ids=sample_ids,
        components=(comp,),
        label_continuity=(),
        parameters=PaintingParameters(read_classes=5),
        robustness_epsilon=0.001,
        emission_divisor=1.0,
        path_divisor=1.0,
        allele_misread=0.0,
    )

    # SiteMiss with a gated conversion override at site 2 (far from yield deletion sites 10..19).
    g_conv = np.asarray(MISS_CONVERSION_GRID, dtype=np.float64)
    g_mis = np.asarray(MISS_MISFIT_GRID, dtype=np.float64)
    cw_site = np.zeros((1, 1 + 2 * len(g_conv) + len(g_mis)), dtype=np.float64)
    cw_site[0, 1] = 1.0  # pure ref_to_alt conversion class at site 2
    site_miss = SiteMiss(
        sites=np.zeros(0, dtype=np.int64),
        rates=np.zeros(0, dtype=np.float64),
        homozygote_factor=0.0,
        class_sites=np.array([2], dtype=np.int64),
        class_weights=cw_site,
        conversion_grid=g_conv,
        misfit_grid=g_mis,
    )
    store = CheckpointStore(tmp_path / "run")
    manifest = {"sample_ids": list(sample_ids), "contigs": ["c1"]}
    corr_alt_row = np.full((1, L, 3), [0.1, 0.8, 0.1], dtype=np.float64)

    ov_gl_by_w = []
    fill_by_w = []
    rho_by_w = []
    for w_val in (0.0, 0.01, 0.5, 1.0):
        cw = np.zeros(N, dtype=np.float64)
        cw[0] = w_val
        # Blend row 0 smoothly in log-GL space just like stages/painting/contamination.py:corrected_evidence_with_rows.
        if w_val > 0.0:
            log_m = (1.0 - w_val) * np.log(np.maximum(raw_l[0], 1e-300)) + w_val * np.log(np.maximum(corr_alt_row[0], 1e-300))
            log_m -= log_m.max(axis=-1, keepdims=True)
            row0 = np.exp(log_m)
            row0 /= row0.sum(axis=-1, keepdims=True)
            lik_view = CorrectedLikelihoods(raw_l, np.array([0], dtype=np.int64), row0[None, :, :], contamination_weights=cw)
            corr_rows = (0,)
        else:
            lik_view = raw_l
            corr_rows = ()

        ev = ContigEvidence(
            contig="c1",
            sample_ids=sample_ids,
            positions=positions,
            counts=counts,
            likelihoods=lik_view,
            observed=observed,
            discovery_sites=np.ones(L, dtype=bool),
            founder_excluded=np.zeros(N, dtype=bool),
            site_information=np.ones(L, dtype=np.float64),
            loo_frequencies=loo,
            payload_identity="pid",
        )

        # (1) site_class_overrides must smoothly blend sample 0 even when corrected_rows == (0,)!
        ov_sites, ov_gl = refit_records.site_class_overrides(
            store, manifest, "c1", ev, site_miss,
            corrected_rows=corr_rows,
            contamination_weights=getattr(ev.likelihoods, "contamination_weights", None),
            painting=painting,
            read_model=read_model,
        )
        assert_array_equal(ov_sites, [2])
        if w_val < 1.0:
            assert np.all(np.isfinite(ov_gl[0, 0]))
            ov_gl_by_w.append(ov_gl[0, 0].copy())
        else:
            assert np.all(np.isnan(ov_gl[0, 0]))
            ov_gl_by_w.append(corr_alt_row[0, 2].copy())

        # (2) Wrap through _weighted_missed_view -> contamination_weights must still forward cleanly!
        ov_w = np.clip(1.0 - site_miss.class_weights[:, 0], 0.0, 1.0)
        wrapped_lik = refit_records._weighted_missed_view(
            ev.likelihoods, site_miss.dense(L), site_miss.homozygote_factor,
            override_sites=ov_sites, override_gl=ov_gl, override_weights=ov_w,
        )
        if w_val > 0.0:
            assert_allclose(wrapped_lik.contamination_weights, cw, rtol=RTOL, atol=ATOL)
        else:
            assert wrapped_lik.contamination_weights is None

        # (3) refit_chromosome with wrapped MissedLikelihoods AND corrected_rows=(0,) (NO explicit contamination_weights!):
        # Must auto-extract contamination_weights through MissedLikelihoods and keep sample 0 active for w < 1!
        ev_wrapped = ContigEvidence(
            contig="c1",
            sample_ids=sample_ids,
            positions=positions,
            counts=counts,
            likelihoods=wrapped_lik,
            observed=observed,
            discovery_sites=np.ones(L, dtype=bool),
            founder_excluded=np.zeros(N, dtype=bool),
            site_information=np.ones(L, dtype=np.float64),
            loo_frequencies=loo,
            payload_identity="pid",
        )
        site_with_ov = SiteMiss(
            sites=site_miss.sites, rates=site_miss.rates, homozygote_factor=site_miss.homozygote_factor,
            class_sites=site_miss.class_sites, class_weights=site_miss.class_weights,
            conversion_grid=site_miss.conversion_grid, misfit_grid=site_miss.misfit_grid,
            override_sites=ov_sites, override_gl=ov_gl,
        )
        res = r_run.refit_chromosome(
            painting, ev_wrapped, RefitParameters(),
            site_miss=site_with_ov, read_model=read_model, corrected_rows=corr_rows,
        )
        fill_by_w.append(int(res.components[0].released[0, 15]))
        ys = res.components[0].yield_sites
        yr = res.components[0].yield_rho
        assert ys is not None and yr is not None and 15 in set(ys.tolist())
        pos15 = int(np.searchsorted(ys, 15))
        rho_by_w.append(float(yr[0, pos15]))

    # Check continuity of override_gl[0] across w = 0.0 -> 0.01 -> 0.5 -> 1.0 (ZERO 0 -> 0.01 cliff!).
    d_0_01 = float(np.max(np.abs(ov_gl_by_w[1] - ov_gl_by_w[0])))
    d_0_1 = float(np.max(np.abs(ov_gl_by_w[3] - ov_gl_by_w[0])))
    assert d_0_1 > 0.1
    assert d_0_01 < 0.05 * d_0_1
    assert float(np.max(np.abs(ov_gl_by_w[2] - ov_gl_by_w[0]))) > d_0_01

    # Check yield_rho continuity from w = 0.0 -> 0.01 (tiny change) and FR10 fill at site 15:
    # At w = 0.0 and w = 0.01 sample 0 contributes (1 - w) >= 0.99 supporter mass so founder 0 fills cleanly to 0;
    # at w = 1.0 sample 0 is hard-excluded leaving only 1 supporter (< 1.5) -> stays -1!
    assert abs(rho_by_w[1] - rho_by_w[0]) < 0.01
    assert fill_by_w[0] == 0
    assert fill_by_w[1] == 0  # previously hard-excluded by corrected_rows=(0,) -> -1 cliff at w = 0 -> 0.01!
    assert fill_by_w[3] == -1


@pytest.mark.method_unit("fr09")
@pytest.mark.parametrize("alt_loss", [True, False])
def test_loss_rate_conditions_the_joint_fit_on_direction(alt_loss):
    """One ambiguous site among nine that identify a high loss rate."""
    n = 80
    grid = np.linspace(0.5, 0.9, 5)
    other = np.full((n, 1), -21.0)
    loss = np.full((n, len(grid)), -21.0)
    loss[70:79] = [-30, -20, -10, -4, 0]
    loss[79] = [-2, -1, -0.5, -0.1, 0]
    null = np.full_like(loss, -21.0)
    profile = r_miss.SiteProfiles(
        np.arange(n), np.full(n, 100), np.where(np.arange(n) < 70, 0.0, -15.0),
        loss if alt_loss else null, null if alt_loss else loss,
        other, other, other, other, other, grid, np.array([0.5]), np.array([0.5]), np.array([0.5]),
    )
    fit, (weight,) = r_miss.fit_site_classes([profile])
    sites, rates = r_miss.site_rates(profile, weight, fit.component_shares)
    assert sites[-1] == 79 and weight[-1, int(not alt_loss)] > 0.999
    first = 1 if alt_loss else 1 + len(grid)
    unnormalised = np.exp(loss[-1]) * fit.component_shares[first : first + len(grid)]
    expected = np.dot(unnormalised, grid) / unnormalised.sum()
    assert expected > 0.89
    # Linear-space conditional likelihood and the log-sum implementation differ by roundoff.
    assert_allclose(rates[-1], expected if alt_loss else -expected, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("fr09")
def test_opposite_donor_ratios_follow_site_class_likelihoods():
    """Enumerate the replaced read instead of treating a conversion mixture as ordinary sequencing error."""
    from math import comb

    def pmf(n, a, p):
        return 0.0 if a < 0 or a > n else comb(n, a) * p**a * (1.0 - p)**(n - a)

    e = 0.01
    w = np.array([0.15, 0.10, 0.55, 0.20])
    counts = np.array([[(d - a, a) for d in (1, 2, 6) for a in range(d + 1)]], np.int32)
    laws = np.tile([0.3, 0.4], (1, counts.shape[1], 1))
    ratios = np.empty_like(laws)
    gl = r_miss.site_class_likelihoods(
        counts, laws, np.tile(w, (counts.shape[1], 1)), np.array([e]), np.array([0.5]), 0.0,
        np.array([0.12]), np.array([0.4]), donor_ratios=ratios,
    )
    # Misfit redraw is common to both hypotheses. Conversion acts on
    # the donor just as it acts on each ordinary read in that class.
    for j, (ref, alt) in enumerate(counts[0]):
        n = int(ref + alt)
        draw = 0.2 * 0.4 * sum(q * pmf(n, alt, p) for q, p in zip([0.3, 0.3, 0.4], [e, 0.5, 1 - e]))
        for g, p in enumerate((e, 1.0 - e)):
            bot = top = draw
            for mass, x, y in (
                (0.15 + 0.2 * 0.6, p, 1 - p),
                (0.10, 0.12 + 0.88 * p, 1 - 0.88 * p),
                (0.55, 0.88 * p, 0.88 * (1 - p)),
            ):
                bot += mass * pmf(n, alt, x)
                top += mass * (y * pmf(n - 1, alt - 1, x) + (1 - y) * pmf(n - 1, alt, x))
            assert_allclose(ratios[0, j, g], top / bot, rtol=1e-9, atol=1e-10)
        if n == 1:
            # If the sole base is from a REF donor, the recipient drops out.
            assert_allclose(gl[0, j, 2] * ratios[0, j, 1], gl[0, j, 0], rtol=1e-9, atol=1e-10)
    # The ratio remains well-defined even for a negligible recipient likelihood.
    r_miss.site_class_likelihoods(
        np.array([[[0, 512]]]), laws[:, :1], np.array([[1., 0., 0., 0.]]),
        np.array([e]), np.array([0.5]), 0.0, np.array([0.12]), np.array([0.4]), donor_ratios=ratios[:, :1],
    )
    assert_allclose(ratios[0, 0, 0], (1 - e) / e, rtol=1e-9, atol=1e-10)
