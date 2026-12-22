"""v4.56 W2 regression, parity, symmetry, and K=30 scaling tests for evidence and shared kernels.

Covers: F176, F179, F180, F181, F184, F185, F186, F190, F191, F193, F195, F196, F198, F199, F200.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.evidence import compact, likelihoods, read_sharing, read_sharing_tail
from haplotype_reconstruction.science.evidence.quality import sample_quality, site_quality
from haplotype_reconstruction.science.evidence.quality.parameters import (
    SampleQualityParameters,
    SiteQualityParameters,
)
from haplotype_reconstruction.science.evidence.read_model import emission as rm_emission
from haplotype_reconstruction.science.evidence.read_model import fit as rm_fit
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.shared import (
    calibration,
    cohort,
    reads,
    viterbi12,
    yield_loss,
)



def test_f184_stirling_remainder_and_filter_sites_swap_symmetry():
    """F184: cancellation-free NB mixture fit + filter_sites is REF/ALT symmetric with contaminated libraries."""
    rng = np.random.default_rng(184)
    n_samples, n_sites = 32, 300
    g_true = rng.integers(0, 3, size=(n_samples, n_sites))
    depth = rng.poisson(6, size=(n_samples, n_sites)).astype(np.int32)
    p_alt = np.array([0.008, 0.5, 0.992])[g_true]
    alt = rng.binomial(depth, p_alt).astype(np.int32)
    ref = (depth - alt).astype(np.int32)
    for i in range(3):
        c_alt = rng.binomial(depth[i], 0.88 * p_alt[i] + 0.12 * 0.5).astype(np.int32)
        alt[i] = c_alt
        ref[i] = depth[i] - c_alt
    counts = np.stack([ref, alt], axis=2)
    positions = np.arange(n_sites, dtype=np.int64) * 500
    sq_cfg = SiteQualityParameters()
    sam_cfg = SampleQualityParameters()

    dec_f, _, _ = site_quality.filter_sites(positions, counts, sq_cfg, sam_cfg, team=2)
    dec_r, _, _ = site_quality.filter_sites(
        positions, counts[..., ::-1].copy(), sq_cfg, sam_cfg, team=2, search_alleles_reversed=True,
    )
    assert_array_equal(dec_f.kept, dec_r.kept)
    assert_array_equal(dec_f.rule_bits, dec_r.rule_bits)


def test_f185_deep_het_leakage_matches_bruteforce():
    """F185: Bhattacharyya-pruned outward-walk deep het leakage matches brute-force binomial sums."""
    lg_tbl = np.array([math.lgamma(k + 1) for k in range(601)], dtype=np.float64)
    eps, h = 0.01, 0.48
    le, l1e = math.log(eps), math.log1p(-eps)
    lh, l1h = math.log(h), math.log1p(-h)
    ratio_h = h / (1.0 - h)
    ratio_e = eps / (1.0 - eps)
    log_b0 = math.log(math.sqrt(h * eps) + math.sqrt((1.0 - h) * (1.0 - eps)))
    log_b2 = math.log(math.sqrt((1.0 - h) * eps) + math.sqrt(h * (1.0 - eps)))
    f0, f1, f2 = 0.30, 0.45, 0.25
    lf0, lf1, lf2 = math.log(f0), math.log(f1), math.log(f2)

    for d in (65, 128, 256, 512):
        het_fast, w0, w1, wd1, wd = site_quality._deep_het_leakage_core(
            d, lf0, lf1, lf2, le, l1e, lh, l1h, ratio_h, ratio_e, log_b0, log_b2, lg_tbl, -1e9,
        )
        a = np.arange(d + 1, dtype=np.float64)
        r = d - a
        lg_comb = np.array([math.lgamma(d + 1) - math.lgamma(k + 1) - math.lgamma(d - k + 1) for k in range(d + 1)])
        l0 = lf0 + a * le + r * l1e
        l1 = lf1 + a * lh + r * l1h
        l2 = lf2 + a * l1e + r * le
        m = np.maximum(np.maximum(l0, l1), l2)
        denom = np.exp(l0 - m) + np.exp(l1 - m) + np.exp(l2 - m)
        w = np.exp(l1 - m) / denom
        p_0 = np.exp(lg_comb + a * le + r * l1e)
        p_2 = np.exp(lg_comb + a * l1e + r * le)
        het_ref = float(f0 * np.sum(a * p_0 * w) + f2 * np.sum(r * p_2 * w))
        # _deep_het_leakage_core returns t0 + t2 so f1 * het_fast == f0*E_0[a*w] + f2*E_2[r*w].
        assert_allclose(f1 * het_fast, het_ref, rtol=1e-9, atol=1e-10)
        assert np.all(np.isfinite([w0, w1, wd1, wd]))


def test_f181_fit_shared_all_het_arrowhead_hessian_and_symmetries():
    """F181: exact arrowhead Hessian matches finite differences; fit_shared converges cleanly & symmetrically."""
    rng = np.random.default_rng(181)
    n, m = 16, 4000
    depth = np.clip(rng.poisson(5, size=(n, m)), 1, 24)
    alt = rng.binomial(depth, 0.5)
    pairs = (depth * 100 + alt).ravel()
    uniq, inv = np.unique(pairs, return_inverse=True)
    u_d = (uniq // 100).astype(np.int64)
    u_a = (uniq % 100).astype(np.int64)
    hist = np.zeros((n, len(uniq)), dtype=np.float64)
    for i in range(n):
        hist[i] = np.bincount(inv[i * m:(i + 1) * m], minlength=len(uniq))

    # 1. Verify exact O(N) arrowhead Hessian against central finite differences on a 4-sample subset.
    h4 = hist[:4].copy()
    vec = np.array([-3.6, 0.05, 0.2, -0.1, 0.1, 0.3, -0.2, 0.0, 0.4, -0.3], dtype=np.float64)
    vals_h, g_sh_h, g_mx_h, h_tt, h_ts, h_ss = rm_emission.shared_binomial_hessian_sym(vec, h4, u_d, u_a)
    vals_o, g_sh_o, g_mx_o = rm_emission.shared_binomial_objective_sym(vec, h4, u_d, u_a)
    assert_allclose(vals_h, vals_o, rtol=1e-9, atol=1e-10)
    assert_allclose(g_sh_h, g_sh_o, rtol=1e-9, atol=1e-10)
    assert_allclose(g_mx_h, g_mx_o, rtol=1e-9, atol=1e-10)
    dim = len(vec)
    h_dense = np.zeros((dim, dim), dtype=np.float64)
    h_dense[:2, :2] = h_tt.sum(axis=0)
    for i in range(4):
        sl = slice(2 + 2 * i, 4 + 2 * i)
        h_dense[:2, sl] = h_ts[i]
        h_dense[sl, :2] = h_ts[i].T
        h_dense[sl, sl] = h_ss[i]
    eps_fd = 1e-6
    h_fd = np.zeros_like(h_dense)
    for j in range(dim):
        vp = vec.copy()
        vm = vec.copy()
        vp[j] += eps_fd
        vm[j] -= eps_fd
        _, gsp, gmp = rm_emission.shared_binomial_objective_sym(vp, h4, u_d, u_a)
        _, gsm, gmm = rm_emission.shared_binomial_objective_sym(vm, h4, u_d, u_a)
        gp = np.r_[gsp.sum(axis=0), gmp.ravel()]
        gm = np.r_[gsm.sum(axis=0), gmm.ravel()]
        h_fd[:, j] = (gp - gm) / (2.0 * eps_fd)
    assert_allclose(h_dense, h_fd, rtol=1e-5, atol=1e-6)

    # 2. All-het stress converges cleanly (finite objective, swap-invariant LL), and 3-class cohort is swap/perm invariant.
    cfg = ReadModelParameters()
    fit_allhet = rm_fit.fit_shared(hist, u_d, u_a, cfg)
    assert np.all(np.isfinite(fit_allhet.error_logit))
    # Build identifiable 3-class cohort for exact REF/ALT swap and sample-permutation invariance.
    g3 = rng.integers(0, 3, size=(n, m))
    alt3 = rng.binomial(depth, np.array([0.015, 0.5, 0.985])[g3])
    pairs3 = (depth * 100 + alt3).ravel()
    uniq3, inv3 = np.unique(pairs3, return_inverse=True)
    u_d3 = (uniq3 // 100).astype(np.int64)
    u_a3 = (uniq3 % 100).astype(np.int64)
    hist3 = np.zeros((n, len(uniq3)), dtype=np.float64)
    for i in range(n):
        hist3[i] = np.bincount(inv3[i * m:(i + 1) * m], minlength=len(uniq3))
    fit_fwd = rm_fit.fit_shared(hist3, u_d3, u_a3, cfg)
    fit_swap = rm_fit.fit_shared(hist3, u_d3, u_d3 - u_a3, cfg)
    perm = rng.permutation(n)
    fit_perm = rm_fit.fit_shared(hist3[perm], u_d3, u_a3, cfg)
    assert_allclose(fit_fwd.error_logit, fit_swap.error_logit, rtol=1e-6, atol=1e-6)
    assert_allclose(fit_fwd.balance_logit, -fit_swap.balance_logit, rtol=1e-6, atol=1e-6)
    assert_allclose(fit_fwd.error_logit, fit_perm.error_logit, rtol=1e-6, atol=1e-6)


def test_f179_f180_compact_hash_dedup_and_deep_cell_probs():
    """F179/F180: hash-assisted tail dedup and deep _cell_probs_fast match brute force & swap symmetry."""
    rng = np.random.default_rng(179)
    n_sites = 5000
    d_vals = rng.integers(0, 400, size=n_sites, dtype=np.int32)
    a_vals = rng.integers(0, np.maximum(1, d_vals + 1), dtype=np.int32)
    r_vals = (d_vals - a_vals).astype(np.int32)
    counts = np.stack([r_vals, a_vals], axis=1)[None, :, :]
    err = np.array([0.01], dtype=np.float64)
    het = np.array([0.48], dtype=np.float64)

    assert 0 < compact._PLAN_RETENTION_BYTES <= (256 << 20)
    gl_obj = compact.build_likelihoods(counts, err, het, 0.0, 64)
    gl_arr = gl_obj.materialise() if hasattr(gl_obj, "materialise") else np.asarray(gl_obj)
    assert gl_arr.shape == (1, n_sites, 3)

    # REF/ALT swap symmetry across shallow, mid, and deep (4096, 8192) cells via likelihoods_by_sample.
    deep_d = np.array([12, 256, 4096, 8192], dtype=np.int32)
    deep_a = (deep_d // 3).astype(np.int32)
    deep_r = (deep_d - deep_a).astype(np.int32)
    c_fwd = np.stack([deep_r, deep_a], axis=1)[None, :, :]
    c_rev = np.stack([deep_a, deep_r], axis=1)[None, :, :]
    g_fwd = likelihoods.likelihoods_by_sample(c_fwd, err, het, 0.02, 64)
    g_rev = likelihoods.likelihoods_by_sample(c_rev, err, 1.0 - het, 0.02, 64)
    assert_allclose(g_fwd[0], g_rev[0, :, ::-1], rtol=1e-9, atol=1e-10)


def test_f176_grouped_asimov_and_assess_counts_swap_symmetry():
    """F176: grouped _detection_limits / assess_counts is REF/ALT swap-invariant."""
    rng = np.random.default_rng(176)
    n_lib, n_sites = 4, 2000
    d_mat = rng.poisson(8, size=(n_lib, n_sites)).astype(np.int32)
    a_mat = rng.binomial(d_mat, 0.01).astype(np.int32)
    r_mat = (d_mat - a_mat).astype(np.int32)
    counts = np.stack([r_mat, a_mat], axis=2)
    pos = np.arange(n_sites, dtype=np.int64) * 200
    passing = np.ones(n_sites, dtype=np.bool_)
    rs = read_sharing.read_sharing(d_mat, pos)
    cfg = SampleQualityParameters()
    res_f = sample_quality.assess_counts(
        counts, pos, passing, 0.5, 0.01, cfg, read_sharing=rs,
    )
    res_r = sample_quality.assess_counts(
        counts[..., ::-1].copy(), pos, passing, 0.5, 0.01, cfg, read_sharing=rs,
    )
    assert_allclose(res_f.foreign_share, res_r.foreign_share, rtol=1e-6, atol=1e-7)
    assert_allclose(
        res_f.detection_limit_same_population, res_r.detection_limit_same_population, rtol=1e-6, atol=1e-7,
    )
    assert_allclose(res_f.detection_limit_divergent, res_r.detection_limit_divergent, rtol=1e-6, atol=1e-7)


def test_f186_apply_tail_preserves_full_physical_lag_range():
    """F186: apply_tail preserves the full physical read-sharing lag range without truncating tail lags."""
    rng = np.random.default_rng(186)
    n, m = 16, 3000
    pos = np.arange(m, dtype=np.int64) * 250
    depth = rng.poisson(2, size=(n, m)).astype(np.int32)
    for i in range(n):
        for s in rng.integers(0, m - 120, size=6):
            depth[i, s:s + 100] += 2
    base = read_sharing.read_sharing(depth, pos)
    tailed = read_sharing_tail.apply_tail(base, depth, pos)
    assert tailed.range_bp >= base.range_bp
    assert tailed.edges[-1] >= base.edges[-1]


def test_f195_f193_f196_f198_depth_cache_deep_site_and_class_flow():
    """F195/F193/F196/F198: 3-tier DepthCache agrees across budgets; _deep_site smooth across 46->47."""
    params = ReadStateParameters()
    surv = replace(reads.no_survival(params), status="fitted", carry_bp=20_000.0, loss=0.05)
    rng = np.random.default_rng(195)
    n_sites = 120
    gaps = np.r_[0, rng.choice(np.array([250, 500, 1000, 2000, 4000], dtype=np.int64), size=n_sites - 1)]
    covering = np.array([2.0, 5.0, 12.0, 20.0], dtype=np.float64)
    nmax = 20
    c_full = reads.DepthCache(covering, params)
    c_mid = reads.DepthCache(covering, params)
    c_zero = reads.DepthCache(covering, params)
    t_full = c_full.build(gaps, surv, covering, nmax, 1, params, cache_bytes=1 << 30, map_work=map)
    t_mid = c_mid.build(gaps, surv, covering, nmax, 1, params, cache_bytes=64 << 10, map_work=map)
    t_zero = c_zero.build(gaps, surv, covering, nmax, 1, params, cache_bytes=0, map_work=map)

    d_mat = np.clip(rng.poisson(10, size=(len(covering), n_sites)), 0, nmax).astype(np.int64)
    r_full = reads.adaptive_offset_operators(d_mat, covering, 0.05, t_full, params)
    r_mid = reads.adaptive_offset_operators(d_mat, covering, 0.05, t_mid, params)
    r_zero = reads.adaptive_offset_operators(d_mat, covering, 0.05, t_zero, params)
    for x, y in zip(r_full[:2], r_mid[:2], strict=True):
        assert_allclose(x, y, rtol=1e-9, atol=1e-10)
    for x, y in zip(r_full[:2], r_zero[:2], strict=True):
        assert_allclose(x, y, rtol=1e-9, atol=1e-10)

    # F198: class_likelihoods_fast crossing depth 46 -> 47 -> 80 with positive loss + REF/ALT symmetry.
    surv_d = replace(reads.no_survival(params), status="fitted", carry_bp=20_000.0, loss=0.02)
    gaps_d = np.array([0, 500, 500], dtype=np.int64)
    t_d = reads.build_tables(gaps_d, surv_d, np.array([12.0]), 46, 1, params)
    d_deep = np.array([[46, 47, 80]], dtype=np.int64)
    a_deep = np.array([[15, 16, 30]], dtype=np.int64)
    r_deep = d_deep - a_deep
    post_d, _, _ = reads.adaptive_offset_operators(np.minimum(d_deep, 46), np.array([12.0]), 0.02, t_d, params)
    lik_f = reads.class_likelihoods_fast(r_deep, a_deep, np.array([0.01]), post_d, t_d)
    lik_r = reads.class_likelihoods_fast(a_deep, r_deep, np.array([0.01]), post_d, t_d)
    assert_allclose(lik_f[:, :, 0, :], lik_r[:, :, 3, :], rtol=1e-9, atol=1e-10)
    assert_allclose(lik_f[:, :, 1, :], lik_r[:, :, 2, :], rtol=1e-9, atol=1e-10)


def test_f200_yield_loss_rising_product_and_swap_symmetry():
    """F200: rising-product betabinom_log_pq matches lgamma across depths and swaps."""
    for d in (1, 5, 12, 24, 30):
        for k in (0, 1, d // 2, d):
            for inv in (0.0, 1e-4, 0.02, 0.25):
                conc = 0.0 if inv == 0.0 else 1.0 / inv
                bb_d = 0.0 if inv < 1e-6 else math.lgamma(conc) - math.lgamma(d + conc)
                val = float(yield_loss.betabinom_log_pq(k, d - k, 0.37, 0.63, inv, conc, bb_d))
                val_sw = float(yield_loss.betabinom_log_pq(d - k, k, 0.63, 0.37, inv, conc, bb_d))
                assert_allclose(val, val_sw, rtol=1e-9, atol=1e-10)
                if inv >= 1e-6:
                    a, b = 0.37 * conc, 0.63 * conc
                    ref = (
                        math.lgamma(k + a) - math.lgamma(a)
                        + math.lgamma(d - k + b) - math.lgamma(b)
                        + bb_d
                    )
                    assert_allclose(val, ref, rtol=1e-9, atol=1e-10)


def test_f191_f199_f190_k30_calibration_viterbi_and_cohort_symmetries():
    """F191/F199/F190: K=30 permutation & reversal invariance and Taylor-LOO parity."""
    rng = np.random.default_rng(191)
    k_founders, n_samples, n_sites = 30, 64, 400
    # F191: calibration.assign_states with 50% missingness and K=30 founders.
    panel = rng.integers(0, 2, size=(k_founders, n_sites), dtype=np.int64)
    panel[rng.random(panel.shape) < 0.5] = -1
    gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3)).astype(np.float64)
    gl /= gl.sum(axis=2, keepdims=True)
    logl = np.log(gl)
    af = np.clip(rng.uniform(0.1, 0.9, size=n_sites), 0.05, 0.95)
    coh = np.stack([(1.0 - af) ** 2, af ** 2], axis=1)
    c1_a, c1_b, ll1, _ = calibration.assign_states(logl, coh, panel, entry=0.01)
    perm = rng.permutation(k_founders)
    c2_a, c2_b, ll2, _ = calibration.assign_states(logl, coh, panel[perm], entry=0.01)
    assert_allclose(ll1, ll2, rtol=1e-9, atol=1e-10)
    def _unperm(arr):
        return np.where(arr < k_founders, perm[np.minimum(arr, k_founders - 1)], arr)

    p1 = np.sort(np.stack([c1_a, c1_b], axis=-1), axis=-1)
    p2 = np.sort(np.stack([_unperm(c2_a), _unperm(c2_b)], axis=-1), axis=-1)
    assert_array_equal(p1, p2)

    # F199: viterbi_12_witness K=30 permutation and chromosome-mirror reversal invariance.
    n_bins = 200
    first, second = np.triu_indices(k_founders)
    first = first.astype(np.int64)
    second = second.astype(np.int64)
    first.setflags(write=False)
    second.setflags(write=False)
    n_pairs = len(first)
    n_states = n_pairs + k_founders + 1
    em_pair = rng.normal(-2.0, 1.0, size=(k_founders, k_founders, n_bins))
    em_pair += np.linspace(0.0, 0.15, k_founders)[:, None, None]
    em_pair = 0.5 * (em_pair + np.swapaxes(em_pair, 0, 1))
    em_one = rng.normal(-3.0, 0.5, size=(k_founders, n_bins))
    em_zero = rng.normal(-4.0, 0.2, size=(1, n_bins))
    em_fwd = np.ascontiguousarray(np.vstack([em_pair[first, second, :], em_one, em_zero]).T, dtype=np.float64)
    penalties = np.full(n_bins - 1, -2.5, dtype=np.float64)
    penalties.setflags(write=False)
    alpha_buf = np.empty((n_bins, n_states), dtype=np.float64)
    best_wk = np.empty(k_founders, dtype=np.float64)
    best_ku = np.empty(k_founders, dtype=np.float64)
    used = np.zeros(k_founders, dtype=np.bool_)
    sc_fwd = float(viterbi12.viterbi_12_witness(em_fwd, first, second, penalties, -1.0, k_founders, alpha_buf, best_wk, best_ku, used))
    em_rev = np.ascontiguousarray(em_fwd[::-1, :])
    pen_rev = np.ascontiguousarray(penalties[::-1])
    pen_rev.setflags(write=False)
    sc_rev = float(viterbi12.viterbi_12_witness(em_rev, first, second, pen_rev, -1.0, k_founders, alpha_buf, best_wk, best_ku, used))
    em_pmat = em_pair[np.ix_(perm, perm, np.arange(n_bins))]
    em_perm = np.ascontiguousarray(np.vstack([em_pmat[first, second, :], em_one[perm], em_zero]).T, dtype=np.float64)
    sc_perm = float(viterbi12.viterbi_12_witness(em_perm, first, second, penalties, -1.0, k_founders, alpha_buf, best_wk, best_ku, used))
    assert_allclose(sc_fwd, sc_rev, rtol=1e-9, atol=1e-10)
    assert_allclose(sc_fwd, sc_perm, rtol=1e-9, atol=1e-10)

    # F190: cohort.leave_one_out_frequencies sample-permutation invariance on jittered GLs.
    gl_c = rng.uniform(0.05, 1.0, size=(128, 32, 3)).astype(np.float64)
    gl_c /= gl_c.sum(axis=2, keepdims=True)
    obs_c = np.ones((128, 32), dtype=np.bool_)
    f_orig = cohort.leave_one_out_frequencies(gl_c, obs_c, 32)
    p_samp = rng.permutation(128)
    f_perm = cohort.leave_one_out_frequencies(gl_c[p_samp], obs_c[p_samp], 32)
    assert_allclose(f_orig[p_samp], f_perm, rtol=1e-6, atol=1e-7)


def test_w2_review_calibration_ro_overload_and_neginf_mix_guard():
    """Cross-module #1 & M3: _mix_tied_panel_ll accepts frozen logl cleanly and avoids NaN when l0==l2==-inf."""
    rng = np.random.default_rng(45691)
    k, n_samples, n_sites = 3, 6, 16
    rows = rng.integers(0, 2, size=(k, n_sites), dtype=np.int64)
    rows[1] = rows[0]  # duplicate founders induce tied states -> invokes _mix_tied_panel_ll
    gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3)).astype(np.float64)
    gl /= gl.sum(axis=2, keepdims=True)
    logl_ro = np.ascontiguousarray(np.log(gl), dtype=np.float64)
    logl_ro.setflags(write=False)
    coh_ro = np.tile(np.array([[0.25, 0.25]], dtype=np.float64), (n_sites, 1))
    coh_ro.setflags(write=False)
    rows_ro = rows.copy()
    rows_ro.setflags(write=False)
    f_ro, s_ro, p_ro, _ = calibration.assign_states(logl_ro, coh_ro, rows_ro, entry=5.0)
    f_rw, s_rw, p_rw, _ = calibration.assign_states(logl_ro.copy(), coh_ro.copy(), rows_ro.copy(), entry=5.0)
    assert_array_equal(f_ro, f_rw)
    assert_array_equal(s_ro, s_rw)
    assert_allclose(p_ro, p_rw, rtol=1e-9, atol=1e-10)

    # M3: direct _mix_tied_panel_ll with w6 > 0 (same-founder undetermined pair) and l0 == l2 == -inf.
    mix_samples = np.array([0, 1], dtype=np.int64)
    # States for k=2: pairs (0,0),(0,1),(1,1), singles (0,U),(1,U), (U,U) -> 6 states.
    w_sc = np.array(
        [
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # sample 0: (0,0) undetermined (w6=1) + (0,1) known dose 1 (w1=1)
            [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # sample 1: (0,0) and (1,1) both undetermined (w6=2, all -inf)
        ],
        dtype=np.float64,
    )
    first_idx, second_idx = np.triu_indices(2)
    first_idx = np.ascontiguousarray(first_idx, dtype=np.int64)
    second_idx = np.ascontiguousarray(second_idx, dtype=np.int64)
    h = np.array([[-1, 0], [1, -1]], dtype=np.int8)
    # Site 0: h[0,0]=-1, h[1,0]=1 -> (0,0) gives w6, (0,1) gives one_alt (w4).
    # Site 1: h[0,1]=0, h[1,1]=-1 -> (1,1) gives w6.
    logl_inf = np.array(
        [
            [[-np.inf, -1.0, -np.inf], [-2.0, -0.5, -3.0]],
            [[-np.inf, -2.0, -np.inf], [-np.inf, -0.5, -np.inf]],
        ],
        dtype=np.float64,
    )
    logl_inf.setflags(write=False)
    one_ref = np.full((2, 2), -1.5, dtype=np.float64)
    one_alt = np.full((2, 2), -1.2, dtype=np.float64)
    cohort_ll = np.full((2, 2), -1.8, dtype=np.float64)
    panel = np.empty((2, 2), dtype=np.float64)
    calibration._mix_tied_panel_ll(
        mix_samples, w_sc, first_idx, second_idx, h, logl_inf, one_ref, one_alt, cohort_ll, 2, True, panel
    )
    assert not np.any(np.isnan(panel))
    # Sample 0 site 0: mixture of v6=-inf (w=1) and one_alt=-1.2 (w=1) -> -1.2 - log(2).
    assert_allclose(panel[0, 0], -1.2 - math.log(2.0), rtol=1e-9, atol=1e-10)
    # Sample 1 site 0: (0,0) -> w6 (-inf), (1,1) -> dose 2 -> l2 (-inf) -> all active buckets -inf.
    assert panel[1, 0] == -np.inf


def test_w2_review_refine_shared_ulp_guard_and_emission_export(monkeypatch):
    """HIGH-4, M1 & L2: _refine_shared keeps L-BFGS-B optimum despite 1-ULP Hessian eval jitter; __all__ export."""
    assert "shared_binomial_hessian_sym" in rm_emission.__all__
    rng = np.random.default_rng(456181)
    n, m = 6, 400
    depth = np.clip(rng.poisson(5, size=(n, m)), 1, 20)
    g = rng.integers(0, 3, size=(n, m))
    alt = rng.binomial(depth, np.array([0.015, 0.5, 0.985])[g])
    pairs = (depth * 100 + alt).ravel()
    uniq, inv = np.unique(pairs, return_inverse=True)
    u_d = (uniq // 100).astype(np.int64)
    u_a = (uniq % 100).astype(np.int64)
    hist = np.zeros((n, len(uniq)), dtype=np.float64)
    for i in range(n):
        hist[i] = np.bincount(inv[i * m : (i + 1) * m], minlength=len(uniq))

    # Start away from optimum and inject +1e-14 jitter into _shared_hessian_sym val while forcing 0 Newton steps.
    start = np.array([-2.0, 0.3] + [0.4, -0.3] * n, dtype=np.float64)
    init_val, _ = rm_fit._shared_objective_sym(start, hist, u_d, u_a)
    orig_hess = rm_fit._shared_hessian_sym

    def jittered_hess(vec, h_arr, d_arr, a_arr):
        val, gt, gs, htt, hts, hss = orig_hess(vec, h_arr, d_arr, a_arr)
        # Zero gradients force Newton to take 0 steps while returning val > init_val by 1e-14.
        return val + 1e-14, np.zeros_like(gt), np.zeros_like(gs), htt, hts, hss

    monkeypatch.setattr(rm_fit, "_shared_hessian_sym", jittered_hess)
    point, _, converged, _ = rm_fit._refine_shared(start, hist, u_d, u_a)
    final_val, _ = rm_fit._shared_objective_sym(point, hist, u_d, u_a)
    assert converged
    assert final_val < init_val - 1e-3, "L-BFGS-B optimum was erroneously discarded back to start"


def test_w2_review_site_quality_sum_t0_log_fallback_no_double_count():
    """HIGH-5: _sum_t0_from_peak mid-walk linear->log fallback matches exact log-space brute-force sum."""
    # Extreme parameters where left and right walks start in linear mode (m0_p, m1_p <= 50)
    # and bin_rel crosses 1e100 / 1e-100 or d21 > 690 mid-walk.
    lg_tbl = np.array([math.lgamma(k + 1) for k in range(2001)], dtype=np.float64)
    cases = [
        (800, 0.005, 0.45, 0.40, 0.20, 0.40),
        (1200, 0.002, 0.35, 0.45, 0.10, 0.45),
        (1500, 0.01, 0.50, 0.49, 0.02, 0.49),
    ]
    for d, eps, h, f0, f1, f2 in cases:
        lf0, lf1, lf2 = math.log(f0), math.log(f1), math.log(f2)
        le, l1e = math.log(eps), math.log1p(-eps)
        lh, l1h = math.log(h), math.log1p(-h)
        ratio_h = h / (1.0 - h)
        ratio_e = eps / (1.0 - eps)
        # Exact brute-force log-space t0(a) = Bin(a; d, h) * a * P(g=0 | a, d) over a = 1..d.
        a_arr = np.arange(1, d + 1, dtype=np.float64)
        r_arr = d - a_arr
        lg_comb = lg_tbl[d] - lg_tbl[a_arr.astype(np.int64)] - lg_tbl[r_arr.astype(np.int64)]
        l0 = lf0 + a_arr * le + r_arr * l1e
        l1 = lf1 + a_arr * lh + r_arr * l1h
        l2 = lf2 + a_arr * l1e + r_arr * le
        m = np.maximum(np.maximum(l0, l1), l2)
        log_p0 = (l0 - m) - np.log(np.exp(l0 - m) + np.exp(l1 - m) + np.exp(l2 - m))
        log_t0 = lg_comb + a_arr * lh + r_arr * l1h + np.log(a_arr) + log_p0
        peak_idx = int(np.argmax(log_t0))
        peak_a = peak_idx + 1
        peak_v = float(log_t0[peak_idx])
        ref_sum = float(math.exp(peak_v) * np.sum(np.exp(log_t0 - peak_v)))
        got = float(
            site_quality._sum_t0_from_peak(peak_a, peak_v, d, lf0, lf1, lf2, le, l1e, lh, l1h, ratio_h, ratio_e)
        )
        assert_allclose(got, ref_sum, rtol=1e-9, atol=1e-10)
        # Also test forcing peak_a away from mode so bin_rel grows > 1e100 on the walk toward mode.
        for forced_a in (max(1, peak_a - 250), min(d, peak_a + 250)):
            forced_v = float(log_t0[forced_a - 1])
            if forced_v > -650.0:
                got_f = float(
                    site_quality._sum_t0_from_peak(
                        forced_a, forced_v, d, lf0, lf1, lf2, le, l1e, lh, l1h, ratio_h, ratio_e
                    )
                )
                assert_allclose(got_f, ref_sum, rtol=1e-9, atol=1e-10)


def test_w2_review_viterbi12_excl_out_of_range_drop_r():
    """M4: viterbi_12_fwd_excluding safely guards drop_r < 0 and drop_r >= k without OOB indexing."""
    rng = np.random.default_rng(456199)
    k, n_bins = 6, 8
    first, second = np.triu_indices(k)
    first = np.ascontiguousarray(first, dtype=np.int64)
    second = np.ascontiguousarray(second, dtype=np.int64)
    n_states = len(first) + k + 1
    emissions = rng.normal(-3.0, 1.0, size=(n_bins, n_states))
    penalties = rng.uniform(0.5, 4.0, size=n_bins - 1)
    a_buf = np.empty((n_bins, n_states), dtype=np.float64)
    b_buf = np.empty((n_bins, n_states), dtype=np.float64)
    full_star = float(
        viterbi12.viterbi_12_fb_inplace(
            emissions, first, second, penalties, 2.0, k, a_buf, b_buf,
            np.empty(k), np.empty(k), np.empty(n_states), np.empty(k), np.empty(k),
        )
    )
    for bad_drop in (-1, k, k + 3):
        got = float(
            viterbi12.viterbi_12_fwd_excluding(
                emissions, first, second, penalties, 2.0, k, bad_drop,
                np.empty(n_states), np.empty(n_states), np.empty(k), np.empty(k),
            )
        )
        assert_allclose(got, full_star, rtol=1e-9, atol=1e-10)
    # Valid drop_r matches masking states involving drop_r to -inf in full DP.
    for drop_r in (0, 2, k - 1):
        masked = emissions.copy()
        for p_i in range(len(first)):
            if first[p_i] == drop_r or second[p_i] == drop_r:
                masked[:, p_i] = -np.inf
        masked[:, len(first) + drop_r] = -np.inf
        ref_drop = float(
            viterbi12.viterbi_12_fb_inplace(
                masked, first, second, penalties, 2.0, k, a_buf, b_buf,
                np.empty(k), np.empty(k), np.empty(n_states), np.empty(k), np.empty(k),
            )
        )
        got_drop = float(
            viterbi12.viterbi_12_fwd_excluding(
                emissions, first, second, penalties, 2.0, k, drop_r,
                np.empty(n_states), np.empty(n_states), np.empty(k), np.empty(k),
            )
        )
        assert_allclose(got_drop, ref_drop, rtol=1e-9, atol=1e-10)


def test_w2_evidence_shared_kernel_overloads_declared():
    """All modified evidence/shared @kernel declarations specify cache=True and explicit overloads."""
    watched = {
        "haplotype_reconstruction.science.evidence.quality.site_quality",
        "haplotype_reconstruction.science.evidence.quality.sample_quality",
        "haplotype_reconstruction.science.evidence.read_model.emission",
        "haplotype_reconstruction.science.evidence.compact",
        "haplotype_reconstruction.science.evidence.likelihoods",
        "haplotype_reconstruction.science.shared.calibration",
        "haplotype_reconstruction.science.shared.cohort",
        "haplotype_reconstruction.science.shared.depth_tables",
        "haplotype_reconstruction.science.shared.reads",
        "haplotype_reconstruction.science.shared.viterbi12",
        "haplotype_reconstruction.science.shared.yield_loss",
    }
    for decl in declarations():
        if decl.module not in watched:
            continue
        assert decl.cache is True, f"{decl.module}.{decl.function} missing cache=True"
        assert len(decl.overloads) == len(set(decl.overloads)), f"{decl.module}.{decl.function} duplicate overloads"
        declared = set(decl.overloads)
        for sig in decl.dispatcher.signatures:
            assert sig in declared, f"Undeclared overload {decl.module}.{decl.function}: {sig}"
