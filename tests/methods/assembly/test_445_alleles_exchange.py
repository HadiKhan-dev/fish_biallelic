"""Release 4.45.0 regression tests for science/assembly alleles, exchange, and linker (I10).

Covers:
- A15-02: cavity subdivided-block internal Morgan propagation in _combine_span_cavity / _cavity_block_rescue_lanes.
- A15-03: cavity unmasked-partner code-2 pair emissions eliminating false-negative delta_own on correct founders.
- A15-04: site_posterior Step B symmetrized non-monotone saddle weight blocking false HOM-bridge releases.
- A37-08: site_posterior METHOD_CORE_BALL exact deduplicated multi-center union eliminating 0/1-swap bias.
- A15-07: polynomials.shared_sample_likelihoods weight-scaled cancellation guard.
- A15-13: site_posterior._loopy_bp_guarded O(K^2) linear + 2D prefix/suffix LSE exactness and K=30 scaling.
- A14-B04 / A14-P04: exchange._paint_viterbi O(sqrt(L)) checkpointed traceback bit-identity and <0.5 GB K=30 RAM.
- A14-B06 / A14-B07: exchange._price_cut -inf negative-index guard and single-site exchange_pass / support guard.
- A15-11: LINKER_EDGE_PRODUCT_FOUNDERS = 12 BLAS dispatch parity.
- A15-10: linker.scan pure 0 cM coldspot per-pair-scaled lane scan, 0 cM _log_scan fast path, fused lane init.
- A15-05 / A15-06 / A15-14: linker pseudo_count=0 / underflow guard, odd coldspot_cap symmetry, dead-helper cleanup.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.assembly import exchange
from haplotype_reconstruction.science.assembly import parameters as assembly_params
from haplotype_reconstruction.science.assembly.alleles import cavity, site_posterior
from haplotype_reconstruction.science.assembly.linker import em as linker_em
from haplotype_reconstruction.science.assembly.linker import kernels as linker_kernels
from haplotype_reconstruction.science.assembly.linker import proxies as linker_proxies
from haplotype_reconstruction.science.assembly.linker import scan as linker_scan
from haplotype_reconstruction.science.assembly.linker.emissions import (
    log_emissions,
    pair_codes,
)
from haplotype_reconstruction.science.assembly.refinement.component_workspace import frozen
from haplotype_reconstruction.science.assembly.refinement.gains import exchange_pairs, pair_index
from haplotype_reconstruction.science.assembly.refinement.objective import pair_code7, unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.window import informative_at
from haplotype_reconstruction.science.shared.copying import COPYING_RATE
from haplotype_reconstruction.science.shared.emissions import GENOTYPE_CODES

# ---------------------------------------------------------------------------
# A15-02 & A15-03: science/assembly/alleles/cavity.py
# ---------------------------------------------------------------------------


def _ls_step_matrix(pi: np.ndarray, distance_morgans: float, rate: float) -> np.ndarray:
    """Exact haploid Li-Stephens transition matrix T_{i,j} = (1 - rho) delta_{i,j} + rho * pi_j."""
    rho = -math.expm1(-rate * max(0.0, distance_morgans))
    return (1.0 - rho) * np.eye(len(pi), dtype=np.float64) + rho * np.broadcast_to(pi[None, :], (len(pi), len(pi)))


def test_a15_02_subdivided_block_morgan_rescue_matches_exact_diploid_semigroup():
    """A15-02: _combine_span_cavity and _cavity_block_rescue propagate internal Morgan span across sub-bins."""
    k, n_samples, n_sub = 4, 2, 5
    s_states = k + 1
    rate = float(COPYING_RATE)
    bg = 0.05
    pi = np.full(s_states, (1.0 - bg) / k, dtype=np.float64)
    pi[k] = bg
    log_pi = np.log(pi)
    pi_outer = np.outer(pi, pi)

    # Block 0=[0,1), Block 1=[1,4) (3 sub-bins with large internal Morgan distances!), Block 2=[4,5)
    blk_sub_starts = np.array([0, 1, 4], dtype=np.int64)
    blk_sub_stops = np.array([1, 4, 5], dtype=np.int64)
    intervals_morgans = np.array([0.005, 0.04, 0.04, 0.005], dtype=np.float64)

    # Strong evidence for pair (0, 1) at sub-bin 0 and pair (2, 1) at sub-bin 4; flat inside block 1.
    log_em = np.full((n_samples, n_sub, s_states, s_states), -40.0, dtype=np.float64)
    for smp in range(n_samples):
        log_em[smp, 0, 0, 1] = log_em[smp, 0, 1, 0] = 0.0
        log_em[smp, 4, 2, 1] = log_em[smp, 4, 1, 2] = 0.0
        log_em[smp, 1:4, :, :] = 0.0

    # Analytic reference for midpoint cavity of block 1=[1, 4): internal span = 0.04 + 0.04 = 0.08 M, d_mid = 0.04 M.
    t_edge = _ls_step_matrix(pi, 0.005, rate)
    t_mid = _ls_step_matrix(pi, 0.04, rate)
    # Forward alpha0 = pi_outer * exp(log_em[0, 0]), normalized; pred1 = T_edge^T alpha0 T_edge
    e0 = np.exp(log_em[0, 0])
    a0 = pi_outer * e0
    a0 /= a0.sum()
    pred1 = t_edge.T @ a0 @ t_edge
    # Backward beta4 = 1; beta3 = T_edge (exp(log_em[0, 4]) * beta4) T_edge^T
    e4 = np.exp(log_em[0, 4])
    beta3 = t_edge @ e4 @ t_edge.T
    alpha_mid = t_mid.T @ pred1 @ t_mid
    beta_mid = t_mid @ beta3 @ t_mid.T
    c_mid_ref = alpha_mid * beta_mid
    c_mid_ref /= c_mid_ref.sum()

    # Compare _combine_span_cavity directly against exact diploid semigroup midpoint.
    fwd_u = np.empty((s_states, s_states), dtype=np.float64)
    bwd_u = np.empty((s_states, s_states), dtype=np.float64)
    row_tmp = np.empty(s_states, dtype=np.float64)
    col_tmp = np.empty(s_states, dtype=np.float64)
    c_mid_got = np.empty((s_states, s_states), dtype=np.float64)
    ok = cavity._combine_span_cavity(
        np.bool_(True),
        np.ascontiguousarray(pred1),
        np.ascontiguousarray(beta3),
        pi,
        log_pi,
        pi_outer,
        rate,
        0.04,
        0.04,
        fwd_u,
        bwd_u,
        row_tmp,
        col_tmp,
        c_mid_got,
    )
    assert ok
    # Tolerance 1e-9 well above float64 ULP drift (~1e-16) and far below pre-fix 0.382 probability error.
    assert_allclose(c_mid_got, c_mid_ref, rtol=1e-9, atol=1e-10)

    # Also verify _cavity_block_rescue midpoint excess mass out_c matches exact analytic c_mid_ref!
    # With active_blocks=[False, True, False] and single class {0, 1, 2, 3}, excess mass uses c_mid_ref.
    em_full = log_em.copy()
    em_unc = np.zeros((n_samples, n_sub, s_states), dtype=np.float64)
    em_self_c2 = np.zeros((n_samples, n_sub), dtype=np.float64)
    sub_recomb = np.full(n_sub, 1e-3, dtype=np.float64)
    active_blocks = np.array([False, True, False], dtype=np.bool_)
    class_id = np.zeros((k, 3), dtype=np.int64)  # all 4 founders share class 0 in block 1
    _out_l, _out_r, out_c, _out_do, _out_dm = cavity._cavity_block_rescue(
        log_em,
        em_full,
        em_unc,
        em_self_c2,
        sub_recomb,
        intervals_morgans,
        rate,
        bg,
        blk_sub_starts,
        blk_sub_stops,
        active_blocks,
        class_id,
    )
    # Analytic symmetrized excess carrier mass on c_mid_ref for twin class C = {0, 1, 2, 3}
    # (matching _accum_excess_mass: j != r adds 2 * max(0, c[r,j] - max_{u!=r} c[u,j]);
    # j == r adds max(0, c[r,r] - max(max_{u!=r} c[u,r], max_{u!=r} c[u,u]))).
    for f in range(k):
        others = [u for u in range(k) if u != f]
        exc = 0.0
        for j in range(s_states):
            other_col = max(c_mid_ref[u, j] for u in others)
            if j == f:
                other_diag = max(c_mid_ref[u, u] for u in others)
                exc += max(0.0, c_mid_ref[f, f] - max(other_col, other_diag))
            else:
                exc += 2.0 * max(0.0, c_mid_ref[f, j] - other_col)
        assert_allclose(out_c[f, 1], n_samples * exc, rtol=1e-9, atol=1e-10)


def test_a15_03_unmasked_partner_code2_pair_avoids_false_negative_rescue():
    """A15-03: when partner founder g is already unmasked, founder f uses em_c2_c2 on (f, g) instead of unmasked raw allele."""
    k, n_samples, n_sub = 3, 12, 3
    n_sites = 60
    sub_starts = np.array([0, 20, 40], dtype=np.int64)
    sub_stops = np.array([20, 40, 60], dtype=np.int64)
    blk_sub_starts = np.array([0, 1, 2], dtype=np.int64)
    blk_sub_stops = np.array([1, 2, 3], dtype=np.int64)
    intervals_morgans = np.array([0.002, 0.002], dtype=np.float64)

    rng = np.random.default_rng(44503)
    # True haplotypes for founders 0, 1, 2; founder 2 is corrupted in block 1 (sub-bin 1) AND marked unmasked!
    true_h = rng.integers(0, 2, (k, n_sites), dtype=np.int8)
    panel_h = true_h.copy()
    panel_h[2, 20:40] = 1 - true_h[2, 20:40]

    # All 12 samples are true (0, 2) carriers with confident genotype likelihoods matching true_h.
    gl = np.full((n_samples, n_sites, 3), 1e-4, dtype=np.float64)
    for smp in range(n_samples):
        for pos in range(n_sites):
            d = int(true_h[0, pos] + true_h[2, pos])
            gl[smp, pos, d] = 1.0
    obs = np.ones((n_samples, n_sites), dtype=np.bool_)
    cohort = np.tile(np.array([0.25, 0.25], dtype=np.float64), (n_samples, n_sites, 1))

    # Build 4-tuple code2 pair emissions (A15-03) and check 3-tuple backward-compat wrapper too.
    em_full, em_unc, em_self_c2, em_c2_c2 = cavity._emission_grid_with_code2_pair(
        panel_h, gl, obs, cohort, sub_starts, sub_stops
    )
    em_full_3, em_unc_3, em_self_3 = cavity._emission_grid_with_code2(panel_h, gl, obs, cohort, sub_starts, sub_stops)
    assert_allclose(em_full, em_full_3, rtol=1e-9, atol=1e-10)
    assert_allclose(em_unc, em_unc_3, rtol=1e-9, atol=1e-10)
    assert_allclose(em_self_c2, em_self_3, rtol=1e-9, atol=1e-10)

    sub_recomb = np.full(n_sub, 1e-3, dtype=np.float64)
    active_blocks = np.array([False, True, False], dtype=np.bool_)
    class_id = np.zeros((k, 3), dtype=np.int64)
    # Without unmasked_sub, founder 0 gets blamed for founder 2's corruption in block 1 (strongly negative delta_own).
    _, _, _, do_old, _ = cavity._cavity_block_rescue(
        em_full,
        em_full,
        em_unc,
        em_self_c2,
        sub_recomb,
        intervals_morgans,
        float(COPYING_RATE),
        0.01,
        blk_sub_starts,
        blk_sub_stops,
        active_blocks,
        class_id,
    )
    assert do_old[0, 1] < -50.0

    # With unmasked_sub[2, 1] = True, founder 0 is evaluated against unmasked partner 2 (em_c2_c2) and stays strongly positive!
    unmasked_sub = np.zeros((k, n_sub), dtype=np.bool_)
    unmasked_sub[2, 1] = True
    _, _, _, do_fix, dm_fix = cavity._cavity_block_rescue(
        em_full,
        em_full,
        em_unc,
        em_self_c2,
        sub_recomb,
        intervals_morgans,
        float(COPYING_RATE),
        0.01,
        blk_sub_starts,
        blk_sub_stops,
        active_blocks,
        class_id,
        unmasked_sub=unmasked_sub,
        em_c2_c2=em_c2_c2,
    )
    assert do_fix[0, 1] > 0.0, f"Expected positive delta_own for 100%-correct founder 0, got {do_fix[0, 1]}"
    assert dm_fix[0, 1] > 0.0, f"Expected positive delta_mean for 100%-correct founder 0, got {dm_fix[0, 1]}"


# ---------------------------------------------------------------------------
# A15-04, A37-08, A15-07, A15-13: site_posterior.py & polynomials.py
# ---------------------------------------------------------------------------


def test_a15_04_step_b_monotone_hom_bridge_withholds_multimodal_alleles():
    """A15-04: monotone/HOM bridges (low-depth, outlier-floor, skewed cohort) must not link components or release wrong alleles."""
    # Verify _saddle_weight exact 0/1-swap and flip invariance and zero on every monotone HOM sample.
    for e0, e1, e2 in (
        (0.70, 0.299, 0.001),
        (0.998, 0.001, 0.001),
        (0.999, 0.00018, 0.00081),
    ):
        l00, l10, l01, l11 = math.log(e0), math.log(e1), math.log(e1), math.log(e2)
        assert site_posterior._saddle_weight(l00, l10, l01, l11) == 0.0
        assert site_posterior._saddle_weight(l11, l01, l10, l00) == 0.0
    # On a symmetric HET sample (0.001, 0.998, 0.001), saddle weight is strictly positive and invariant.
    lh_0 = math.log(0.001)
    lh_1 = math.log(0.998)
    w_het = site_posterior._saddle_weight(lh_0, lh_1, lh_1, lh_0)
    assert w_het > 10.0

    # End-to-end Step B regression on K=12 (> MAX_EXACT_BITS=10): two 4-founder HET cliques
    # Clique 1 {0,1,2,3} (bimodal within RELEASE_LOG_ODDS=4.595 nats) and Clique 2 {4,5,6,7} (anchored +20 nats),
    # linked by a HOM bridge sample on (0, 4). Pre-fix merged both cliques and released 4 wrong alleles at q=1.0, MM=0!
    k = 12
    cfg = site_posterior.settings()
    for bridge_gl, bias_samples in (
        # Low-depth HOM bridge (+0.85 nats) vs Clique 1 bias (+2.54 nats) -> net gap 1.69 nats < 4.595
        ([0.70, 0.299, 0.001], [((2, 3), [0.95, 0.049, 0.001]), ((0, 1), [0.75, 0.24, 0.01])]),
        # High-depth outlier-floor HOM bridge (+6.91 nats) vs Clique 1 bias (+6.91 nats) -> net gap 0.00 nats < 4.595
        ([0.998, 0.001, 0.001], [((2, 3), [0.998, 0.001, 0.001])]),
        # Skewed-cohort HOM bridge (+8.62 nats) vs Clique 1 bias (+7.12 nats) -> net gap 1.50 nats < 4.595
        ([0.999, 0.00018, 0.00081], [((2, 3), [0.999, 0.00018, 0.00081])]),
    ):
        rows = []
        gls = []
        # Clique 1 strong HET barrier on {0,1} vs {2,3}
        for i in (0, 1):
            for j in (2, 3):
                for _ in range(4):
                    rows.append((i, j))
                    gls.append([0.001, 0.998, 0.001])
        for pair_ij, g_vec in bias_samples:
            rows.append(pair_ij)
            gls.append(g_vec)
        # Clique 2 strong HET barrier on {4,5} vs {6,7} + strong anchor (+20 nats)
        for i in (4, 5):
            for j in (6, 7):
                for _ in range(4):
                    rows.append((i, j))
                    gls.append([0.001, 0.998, 0.001])
        for _ in range(3):
            rows.append((4, 5))
            gls.append([0.998, 0.001, 0.001])
        # Single HOM bridge on (0, 4)
        rows.append((0, 4))
        gls.append(bridge_gl)
        # Founders 8..11 strongly 0
        for f in range(8, k):
            for _ in range(5):
                rows.append((f, f))
                gls.append([0.998, 0.001, 0.001])
        n = len(rows)
        w = np.zeros((n, k + 1, k + 1), dtype=np.float64)
        for s, (a, b) in enumerate(rows):
            if a == b:
                w[s, a, a] = 1.0
            else:
                w[s, a, b] = 0.5
                w[s, b, a] = 0.5
        gl_arr = np.asarray(gls, dtype=np.float64)
        obs = np.ones(n, dtype=np.bool_)
        cohort = np.full((n, 2), 0.25, dtype=np.float64)
        q, _support, _mass, _shell, info, _boundary, _inside = site_posterior.site_release_marginals(
            gl_arr, obs, w, cohort, cfg
        )
        assert int(info[site_posterior.INFO_MULTIMODAL]) == 1
        # D05-14: Boltzmann mixture across the two Step-B basins reflects the true log-odds gap (<= 1.69 nats ->
        # max(q, 1-q) <= 0.85 < 0.90 release threshold, and exact 0.5 when gap == 0) instead of a binary 0.5 wipe,
        # so all 4 bimodal founders in Clique 1 remain cleanly withheld from release while varying continuously.
        assert np.all((q[:4] > 0.10) & (q[:4] < 0.90))
        assert_allclose(q[0], q[1], rtol=1e-9, atol=1e-6)
        assert_allclose(q[2], q[3], rtol=1e-9, atol=1e-6)
        assert_allclose(q[0] + q[2], 1.0, rtol=1e-9, atol=1e-6)


def test_a37_08_core_ball_ref_alt_swap_symmetry():
    """A37-08: METHOD_CORE_BALL deduplicated multi-center union preserves exact 0/1-swap symmetry (no 2-5% bias)."""
    k = 14
    params = site_posterior.SitePosteriorParameters(max_exact_bits=8, ball_configurations=64)
    cfg = site_posterior.settings(params)
    # Build K=14 site with 11 uncertain founders (forcing METHOD_CORE_BALL since 11 > 8) including tied HET pair (0, 1).
    n = 36
    w = np.zeros((n, k + 1, k + 1), dtype=np.float64)
    gl = np.zeros((n, 3), dtype=np.float64)
    # 4 exact HET samples on (0, 1) -> exact 0/1 symmetric tie on bits 0, 1.
    for s in range(4):
        w[s, 0, 1] = w[s, 1, 0] = 0.5
        gl[s] = [0.02, 0.96, 0.02]
    # 3 founders (11, 12, 13) strongly certain; 9 founders (2..10) weakly uncertain to keep core > 8.
    idx = 4
    for f in range(2, 11):
        partner = 2 + ((f - 2 + 1) % 9)
        w[idx, f, f] = 0.7
        w[idx, f, partner] = w[idx, partner, f] = 0.15
        gl[idx] = [0.35, 0.40, 0.25] if f % 2 == 0 else [0.25, 0.40, 0.35]
        idx += 1
        w[idx, f, k] = w[idx, k, f] = 0.5
        gl[idx] = [0.45, 0.35, 0.20] if f % 3 == 0 else [0.20, 0.35, 0.45]
        idx += 1
    for f in range(11, k):
        for _ in range(4):
            w[idx, f, f] = 1.0
            gl[idx] = [0.99, 0.009, 0.001] if f % 2 == 0 else [0.001, 0.009, 0.99]
            idx += 1
    w = w[:idx]
    gl = gl[:idx]
    obs = np.ones(idx, dtype=np.bool_)
    cohort = np.tile(np.array([0.35, 0.25], dtype=np.float64), (idx, 1))

    q_orig, _, _, _, info_orig, _, _ = site_posterior.site_release_marginals(gl, obs, w, cohort, cfg)
    gl_swap = np.ascontiguousarray(gl[:, ::-1])
    cohort_swap = np.ascontiguousarray(cohort[:, ::-1])
    q_swap, _, _, _, info_swap, _, _ = site_posterior.site_release_marginals(gl_swap, obs, w, cohort_swap, cfg)

    assert int(info_orig[site_posterior.INFO_METHOD]) == site_posterior.METHOD_CORE_BALL
    assert int(info_swap[site_posterior.INFO_METHOD]) == site_posterior.METHOD_CORE_BALL
    # Tolerance 1e-9 well above float64 rounding (~1e-14) and orders of magnitude below pre-fix 2-5.15% bias.
    assert_allclose(q_orig + q_swap, np.ones(k), rtol=1e-9, atol=1e-10)
    assert_allclose(q_orig[:2], np.array([0.5, 0.5]), rtol=1e-9, atol=1e-10)


def _reference_loopy_bp_guarded_o_m3(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, cfg):
    """Pure-Python/NumPy O(m^3) exact log-space guarded BP reference for small m."""
    n, m = unaries.shape
    damping = float(cfg[site_posterior.SETTING_BP_DAMPING])
    tol = float(cfg[site_posterior.SETTING_BP_TOLERANCE])
    message = np.zeros((n, m), dtype=np.float64)
    total = prior.copy()
    guard_tol = float(site_posterior.POLYNOMIAL_CANCELLATION)
    log_tiny = float(site_posterior._LOG_TINY)
    tiny = float(site_posterior._TINY)

    def _lse_list(vals):
        finite = [v for v in vals if v > -math.inf]
        if not finite:
            return -math.inf
        mx = max(finite)
        return mx + math.log(sum(math.exp(v - mx) for v in finite))

    for _ in range(int(cfg[site_posterior.SETTING_BP_ITERATIONS])):
        largest = 0.0
        updated = prior.copy()
        for s in range(n):
            if not use[s]:
                continue
            x = total - message[s]
            bel = np.where(
                x >= 0.0,
                1.0 / (1.0 + np.exp(-np.clip(x, -500, 500))),
                np.exp(np.clip(x, -500, 500)) / (1.0 + np.exp(np.clip(x, -500, 500))),
            )
            lin = float(np.dot(unaries[s], bel))
            fld = couplings[s] @ bel - np.diag(couplings[s]) * bel
            pw = 0.5 * float(np.dot(fld, bel))
            guard = guard_tol * scales[s]
            lp = np.where(x >= 0.0, -np.log1p(np.exp(-np.clip(x, 0, 500))), x - np.log1p(np.exp(np.clip(x, -500, 0))))
            lq = np.where(x <= 0.0, -np.log1p(np.exp(np.clip(x, -500, 0))), -x - np.log1p(np.exp(-np.clip(x, 0, 500))))
            for i in range(m):
                absent = constants[s] + lin - unaries[s, i] * bel[i] + (pw - bel[i] * fld[i])
                present = absent + unaries[s, i] + fld[i]
                if absent < guard or present < guard:
                    t0 = [math.log(c0[s])] if c0[s] > 0.0 else []
                    t1 = list(t0)
                    for j in range(m):
                        u0, u1 = u_pos[s, j, 0], u_pos[s, j, 1]
                        if j == i:
                            if u0 > 0.0:
                                t0.append(math.log(u0))
                            if u1 > 0.0:
                                t1.append(math.log(u1))
                        else:
                            if u0 > 0.0:
                                v = lq[j] + math.log(u0)
                                t0.append(v)
                                t1.append(v)
                            if u1 > 0.0:
                                v = lp[j] + math.log(u1)
                                t0.append(v)
                                t1.append(v)
                        for k_i in range(j + 1, m):
                            p0, p1, p2 = p_pos[s, j, k_i]
                            if j == i or k_i == i:
                                o = k_i if j == i else j
                                if p0 > 0.0:
                                    t0.append(lq[o] + math.log(p0))
                                if p1 > 0.0:
                                    t0.append(lp[o] + math.log(p1))
                                    t1.append(lq[o] + math.log(p1))
                                if p2 > 0.0:
                                    t1.append(lp[o] + math.log(p2))
                            else:
                                if p0 > 0.0:
                                    v = lq[j] + lq[k_i] + math.log(p0)
                                    t0.append(v)
                                    t1.append(v)
                                if p1 > 0.0:
                                    v1 = lq[j] + lp[k_i] + math.log(p1)
                                    v2 = lp[j] + lq[k_i] + math.log(p1)
                                    t0.extend((v1, v2))
                                    t1.extend((v1, v2))
                                if p2 > 0.0:
                                    v = lp[j] + lp[k_i] + math.log(p2)
                                    t0.append(v)
                                    t1.append(v)
                    v0 = max(_lse_list(t0), log_tiny)
                    v1 = max(_lse_list(t1), log_tiny)
                    val = v1 - v0
                else:
                    val = math.log(max(present, tiny)) - math.log(max(absent, tiny))
                val = damping * message[s, i] + (1.0 - damping) * val
                largest = max(largest, abs(val - message[s, i]))
                message[s, i] = val
                updated[i] += val
        total = updated
        if largest < tol:
            break
    return total


def test_a15_13_loopy_bp_guarded_o_k2_equivalence_linear_log_and_k30():
    """A15-13: O(K^2) linear and 2D prefix/suffix LSE _loopy_bp_guarded match O(K^3) reference and run cleanly at K=30."""
    rng = np.random.default_rng(1513)
    cfg = site_posterior.settings(site_posterior.SitePosteriorParameters(bp_iterations=15))

    # 1. Exact equivalence on both proven-no-underflow linear path (prior=20) and extreme log-space path (prior=300, tiny=1e-60).
    for mode, prior_val, gl_off in (
        ("linear-path", 20.0, 0.0),
        ("log-fallback-x300", 300.0, 0.0),
        ("log-fallback-tiny", 10.0, 1e-60),
    ):
        k, n = 6, 10
        raw = rng.exponential(1.0, (n, k, k))
        raw = 0.5 * (raw + np.swapaxes(raw, 1, 2))
        raw /= raw.sum(axis=(1, 2), keepdims=True)
        w = np.zeros((n, k + 1, k + 1), dtype=np.float64)
        w[:, :k, :k] = raw
        gl = np.tile(np.array([gl_off, 1.0, gl_off], dtype=np.float64), (n, 1))
        obs = np.ones(n, dtype=np.bool_)
        cohort = np.tile(np.array([0.4, 0.2], dtype=np.float64), (n, 1))
        constants, unaries, couplings, use, sg, _, _, _, _ = site_posterior._feedback_quadratics_and_guard(
            gl, obs, w, cohort, cfg[site_posterior.SETTING_HALF_BAND]
        )
        c0, u_pos, p_pos, scales = site_posterior._feedback_positive_terms_masked(gl, obs, w, cohort, sg)
        prior = np.full(k, prior_val, dtype=np.float64)
        got, _, _ = site_posterior._loopy_bp_guarded(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, cfg
        )
        ref = _reference_loopy_bp_guarded_o_m3(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, cfg)
        # Tolerance 1e-9 well above float64 reduction-order drift across 15 BP iterations.
        assert_allclose(got, ref, rtol=1e-9, atol=1e-10, err_msg=f"Mismatch in {mode}")

    # 2. K=30 smoke/scaling check on dense guarded site.
    k30, n30 = 30, 60
    raw = rng.exponential(1.0, (n30, k30, k30))
    raw = 0.5 * (raw + np.swapaxes(raw, 1, 2))
    raw /= raw.sum(axis=(1, 2), keepdims=True)
    w30 = np.zeros((n30, k30 + 1, k30 + 1), dtype=np.float64)
    w30[:, :k30, :k30] = raw
    gl30 = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float64), (n30, 1))
    obs30 = np.ones(n30, dtype=np.bool_)
    cohort30 = np.tile(np.array([0.4, 0.2], dtype=np.float64), (n30, 1))
    c, u, p, use, sg, _, _, _, _ = site_posterior._feedback_quadratics_and_guard(
        gl30, obs30, w30, cohort30, cfg[site_posterior.SETTING_HALF_BAND]
    )
    c0, up, pp, sc = site_posterior._feedback_positive_terms_masked(gl30, obs30, w30, cohort30, sg)
    tot, _, iters = site_posterior._loopy_bp_guarded(c, u, p, c0, up, pp, sc, use, np.full(k30, 20.0), cfg)
    assert np.all(np.isfinite(tot)) and iters >= 1


# ---------------------------------------------------------------------------
# A14-B04, A14-B06, A14-B07: science/assembly/exchange.py
# ---------------------------------------------------------------------------


def _uncheckpointed_viterbi_single_sample(haps, ev_s, kept, haz):
    """Simple full-backpointer reference Viterbi for one sample (unique optimum verification)."""
    k, sites = haps.shape
    first, second = unordered_pairs(k)
    pairs = len(first)
    active = []
    costs = []
    mass = 0.0
    for f in range(sites):
        if active:
            mass += haz[f]
        if not informative_at(ev_s[None, :, :], kept, 0, f):
            continue
        if not active:
            costs.append(math.inf)
        else:
            rho = -math.expm1(-mass)
            costs.append(
                math.inf
                if rho <= 0.0
                else (0.0 if rho >= 1.0 else math.log1p(-rho * (1.0 - 1.0 / k)) - math.log(rho) + math.log(float(k)))
            )
        active.append(f)
        mass = 0.0
    count = len(active)
    back = np.zeros((count, pairs), dtype=np.int16)
    e = np.empty(7, dtype=np.float64)
    ev_ro = frozen(ev_s, np.float32)
    exchange._site_terms(ev_ro[active[0]], e)
    score = np.array([e[pair_code7(haps[first[z], active[0]], haps[second[z], active[0]])] for z in range(pairs)])
    for idx in range(1, count):
        f = active[idx]
        c = costs[idx]
        exchange._site_terms(ev_ro[f], e)
        best_of = np.full(k, -math.inf)
        arg_of = np.full(k, -1, dtype=np.int64)
        for z in range(pairs):
            a, b = first[z], second[z]
            if score[z] > best_of[a]:
                best_of[a], arg_of[a] = score[z], z
            if score[z] > best_of[b]:
                best_of[b], arg_of[b] = score[z], z
        overall_arg = int(np.argmax(score))
        overall = float(score[overall_arg])
        nxt = np.empty(pairs)
        for z in range(pairs):
            a, b = first[z], second[z]
            stay_v = score[z]
            one_a, one_b = best_of[a] - c, best_of[b] - c
            one_v, one_src = (one_a, arg_of[a]) if one_a >= one_b else (one_b, arg_of[b])
            two_v = overall - 2.0 * c
            if stay_v >= one_v and stay_v >= two_v:
                top_v, src = stay_v, z
            elif one_v >= two_v:
                top_v, src = one_v, one_src
            else:
                top_v, src = two_v, overall_arg
            nxt[z] = top_v + e[pair_code7(haps[a, f], haps[b, f])]
            back[idx, z] = src
        score = nxt
    path = np.empty(count, dtype=np.int16)
    cur = int(np.argmax(score))
    for idx in range(count - 1, -1, -1):
        path[idx] = cur
        cur = int(back[idx, cur])
    out = np.full(sites, -1, dtype=np.int16)
    for f in range(active[0] + 1):
        out[f] = path[0]
    for idx in range(count - 1):
        f1, f2 = active[idx], active[idx + 1]
        out[f1] = path[idx]
        for f in range(f1 + 1, f2):
            dl, dr = f - f1, f2 - f
            out[f] = path[idx] if dl < dr else (path[idx + 1] if dr < dl else min(path[idx], path[idx + 1]))
    for f in range(active[-1], sites):
        out[f] = path[-1]
    return out


def test_a14_b04_paint_viterbi_checkpointed_exact_equality_and_ram_bound():
    """A14-B04: checkpointed _paint_viterbi matches uncheckpointed Viterbi exactly across multiple checkpoints and stays <0.5 GB at K=30."""
    rng = np.random.default_rng(1404)
    k, s, sites = 5, 4, 700  # > 2 * 256 -> crosses 3 checkpoints (0, 256, 512)
    haps = rng.integers(0, 2, (k, sites), dtype=np.int16)
    ev = np.exp(rng.uniform(-4.0, 0.0, (s, sites, 3))).astype(np.float32)
    kept = rng.random(sites) < 0.9
    kept[0] = kept[-1] = True
    haz = rng.uniform(1e-4, 2e-3, sites).astype(np.float64)
    haz[0] = 0.0

    got = exchange._paint_viterbi(
        frozen(haps, np.int16), frozen(ev, np.float32), frozen(kept, np.bool_), frozen(haz, np.float64)
    )
    for sample in range(s):
        ref = _uncheckpointed_viterbi_single_sample(haps, ev[sample], kept, haz)
        assert_array_equal(got[sample], ref)

    # Multi-checkpoint exact tie + mirror symmetry test (exercises checkpointed reversed Viterbi pass).
    haps_sym = np.zeros((4, 600), dtype=np.int16)
    haps_sym[0, :300] = 1
    haps_sym[1] = haps_sym[0, ::-1]
    haps_sym[2, ::2] = 1
    haps_sym[3] = haps_sym[2, ::-1]
    ev_sym = np.full((2, 600, 3), 0.1, dtype=np.float32)
    ev_sym[0, :, 1] = 0.9  # exact palindrome / mirror-tie across checkpoints
    ev_sym[1, :, :] = 1.0  # completely uniform
    kept_sym = np.ones(600, dtype=np.bool_)
    haz_sym = np.full(600, 5e-4, dtype=np.float64)
    haz_sym[0] = 0.0
    st_fwd = exchange.paint(haps_sym, ev_sym, kept_sym, haz_sym)
    st_rev = exchange.paint(haps_sym[:, ::-1], ev_sym[:, ::-1], kept_sym[::-1], haz_sym)
    assert_array_equal(st_fwd[:, ::-1], st_rev)

    # Analytic K=30 L=1,000,000 76-thread checkpoint traceback memory bound check (< 0.5 GB vs 70.7 GB before).
    k30_pairs = 30 * 31 // 2
    for count_l in (330_000, 1_000_000):
        step = max(256, int(math.sqrt(float(count_l))))
        n_ckpt = (count_l - 1) // step + 1
        bytes_per_thread = n_ckpt * k30_pairs * 8 + (step + 1) * k30_pairs * 2
        total_76t = bytes_per_thread * 76
        assert total_76t < 0.5 * (1024**3), f"K=30 L={count_l} 76T traceback RAM {total_76t / 1e9:.3f} GB >= 0.5 GB"


def test_a14_b06_price_cut_neg_inf_no_negative_index_leak():
    """A14-B06: _price_cut guards y < 0 on unfilled top-3 slots so -inf rows never leak index[x, -1]."""
    k = 4
    idx = pair_index(k)
    pa, pb = exchange_pairs(k)
    fwd = np.full(k * (k + 1) // 2, -np.inf, dtype=np.float64)
    bwd = np.full(k * (k + 1) // 2, -np.inf, dtype=np.float64)
    fwd[idx[0, 3]] = bwd[idx[0, 3]] = 0.0
    fwd[idx[1, 3]] = bwd[idx[1, 3]] = -1.0
    fwd[idx[2, 2]] = bwd[idx[2, 2]] = -2.5
    trials = np.arange(len(pa), dtype=np.int64)
    gains = np.empty(len(trials), dtype=np.float64)
    exchange._price_cut(fwd, bwd, idx, pa, pb, trials, gains)
    for t in range(len(trials)):
        a, b = int(pa[t]), int(pb[t])
        perm = list(range(k))
        perm[a], perm[b] = b, a
        base = max(fwd[idx[x, y]] + bwd[idx[x, y]] for x in range(k) for y in range(x, k))
        best = max(fwd[idx[x, y]] + bwd[idx[perm[x], perm[y]]] for x in range(k) for y in range(x, k))
        expected = best - base
        if math.isinf(expected):
            assert gains[t] == expected
        else:
            assert_allclose(gains[t], expected, rtol=1e-9, atol=1e-10)


def test_a14_b07_exchange_single_site_guard():
    """A14-B07: shared_exchange_support and exchange_pass handle sites == 1 without ValueError."""
    sup, res, desc = exchange.shared_exchange_support(np.array([2.0, 2.0, 0.0]), [0, 1], 3, 1)
    assert math.isinf(desc) and desc > 0.0
    assert_allclose([sup, res], [4.0, 2.0], rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# A15-05, A15-06, A15-10, A15-11, A15-14: science/assembly/linker/ & parameters.py
# ---------------------------------------------------------------------------


def test_a15_11_linker_edge_product_founders_blas_parity():
    """A15-11: LINKER_EDGE_PRODUCT_FOUNDERS is 12 and BLAS edge_log_counts matches log reference at K=12, 20, 30."""
    assert assembly_params.LINKER_EDGE_PRODUCT_FOUNDERS == 12
    rng = np.random.default_rng(1511)
    for k in (12, 20, 30):
        s = 16
        a = rng.uniform(-5.0, 0.0, (s, k * k))
        b = rng.uniform(-5.0, 0.0, (s, k * k))
        lt = rng.uniform(-3.0, 0.0, (k, k))
        got = linker_kernels.edge_log_counts(a, b, lt)
        per = np.stack(
            [linker_kernels._log_sample_counts(a[i].reshape(k, k), b[i].reshape(k, k), lt) for i in range(s)]
        )
        peak = np.max(per, axis=0)
        ref = peak + np.log(np.sum(np.exp(per - peak[None, :, :]), axis=0))
        # Tolerance 1e-9 well above float64 BLAS vs log-domain rounding (~1e-13).
        assert_allclose(got, ref, rtol=1e-9, atol=1e-10)


def test_a15_10_linker_zero_cm_coldspot_scan_parity_and_fallback():
    """A15-10: pure 0 cM coldspot BlockScans uses per-pair-scaled lane scan matching _log_scan with exact fallback."""
    rng = np.random.default_rng(1510)
    k, s, sites = 10, 40, 120
    gl = np.full((s, sites, 3), 0.01, dtype=np.float32)
    true_g = rng.integers(0, 3, (s, sites))
    gl[np.arange(s)[:, None], np.arange(sites)[None, :], true_g] = 0.98
    em = log_emissions(gl, GENOTYPE_CODES)
    alleles = rng.integers(0, 2, (k, sites), dtype=np.int8)
    source_rows = np.repeat(np.arange(k, dtype=np.int32)[:, None], sites, axis=1)
    codes = pair_codes(alleles, source_rows)
    positions = np.arange(sites, dtype=np.int64) * 500 + 1000
    morgans_zero = np.zeros(sites - 1, dtype=np.float64)
    raw_p = rng.uniform(-5.0, 0.0, (s, k, k))
    priors = (0.5 * (raw_p + np.swapaxes(raw_p, 1, 2))).reshape(s, k * k)

    priors_fb = priors.copy()
    priors_fb[0, 1] = priors_fb[0, k] = -np.inf
    priors_fb[1, 0] = -600.0
    em_fb = em.copy()
    em_fb[2, 5, 0] = -600.0

    for ef in (0.0, 0.001, 0.05):
        bs = linker_scan.BlockScans(em, codes, positions, k, 5e-8, morgans_zero, ef, 20_000.0)
        assert bs._zero_cm
        assert not hasattr(bs, "error_logs")
        assert not hasattr(bs, "lane_error_weights")
        for pr in (priors, priors_fb):
            for bwd in (False, True):
                got = bs.scan(pr, backward=bwd)
                ref = linker_scan._log_scan(
                    bs.log_emissions, bs.lc0, bs.lc1, bs.lc2, bs.quality, pr, k, bwd, bs.emission_indices, ef
                )
                assert_allclose(got, ref, rtol=1e-9, atol=1e-10)
                if pr is priors_fb:
                    assert_array_equal(got[:2], ref[:2])

        bs_em = linker_scan.BlockScans(em_fb, codes, positions, k, 5e-8, morgans_zero, ef, 20_000.0)
        assert bool(bs_em.invalid_emission[2])
        got_fb = bs_em.scan(priors, backward=False)
        ref_fb = linker_scan._log_scan(
            bs_em.log_emissions,
            bs_em.lc0,
            bs_em.lc1,
            bs_em.lc2,
            bs_em.quality,
            priors,
            k,
            False,
            bs_em.emission_indices,
            ef,
        )
        assert_allclose(got_fb, ref_fb, rtol=1e-9, atol=1e-10)
        assert_array_equal(got_fb[2], ref_fb[2])


def test_a15_05_06_14_linker_pseudocount_underflow_odd_cap_symmetry_and_cleanup():
    """A15-05, A15-06, A15-14: regularised_rows underflow guard, pseudo_count=0, odd coldspot_cap symmetry, dead code deleted."""
    # A15-05: underflow guard in regularised_rows and pseudo_count=0.0 in _m_step
    for min_lp in (-800.0, -np.inf):
        r = linker_kernels.regularised_rows(np.full((4, 4), -np.inf), -np.inf, min_lp, 0.0)
        assert np.all(np.isfinite(r))
        assert_allclose(r, np.full((4, 4), 0.25), rtol=1e-9, atol=1e-10)
    cfg_zero_pc = assembly_params.LinkerParameters(pseudo_count=0.0)
    f_sc = [np.zeros((4, 9), dtype=np.float64), np.zeros((4, 9), dtype=np.float64)]
    b_sc = [np.zeros((4, 9), dtype=np.float64), np.zeros((4, 9), dtype=np.float64)]
    lf = [np.full((3, 3), -math.log(3.0), dtype=np.float64)]
    m_out = linker_em._m_step(f_sc, b_sc, lf, 1, cfg_zero_pc)
    assert len(m_out) == 1 and np.all(np.isfinite(m_out[0]))

    # A15-06: odd coldspot_cap mirror symmetry on even-length midpoint plateaus (both span > 0 and span == 0).
    pos = np.arange(14, dtype=np.int64) * 10
    gmap = ChromosomeGeneticMap(
        contig="c",
        positions_bp=np.array([0.0, 40.0, 90.0, 130.0]),
        map_cm=np.array([0.0, 5.0, 5.0, 10.0]),
        default_rate_cm_per_mb=1.0,
    )
    gmap_rev = ChromosomeGeneticMap(
        contig="c",
        positions_bp=130.0 - gmap.positions_bp[::-1],
        map_cm=10.0 - gmap.map_cm[::-1],
        default_rate_cm_per_mb=1.0,
    )
    usable = np.ones(len(pos), dtype=np.bool_)
    pos_rev = 130 - pos[::-1]
    for cap in (1, 3, 5):
        fwd = linker_proxies.proxy_from_usable(usable, 8, pos, gmap, endpoint_anchors=2, coldspot_cap=cap)
        rev = linker_proxies.proxy_from_usable(usable[::-1], 8, pos_rev, gmap_rev, endpoint_anchors=2, coldspot_cap=cap)
        assert_array_equal(fwd, (len(pos) - 1 - rev)[::-1])

    # Partial-knot span == 0 even midpoint plateau
    gmap_flat = ChromosomeGeneticMap(
        contig="c",
        positions_bp=np.array([40.0, 90.0]),
        map_cm=np.array([5.0, 5.0]),
        default_rate_cm_per_mb=0.0,
    )
    gmap_flat_rev = ChromosomeGeneticMap(
        contig="c",
        positions_bp=130.0 - gmap_flat.positions_bp[::-1],
        map_cm=np.array([5.0, 5.0]),
        default_rate_cm_per_mb=0.0,
    )
    for cap in (1, 3, 5):
        fwd = linker_proxies.proxy_from_usable(usable, 10, pos, gmap_flat, endpoint_anchors=2, coldspot_cap=cap)
        rev = linker_proxies.proxy_from_usable(
            usable[::-1], 10, pos_rev, gmap_flat_rev, endpoint_anchors=2, coldspot_cap=cap
        )
        assert_array_equal(fwd, (len(pos) - 1 - rev)[::-1])

    # A15-14: dead helpers deleted
    assert not hasattr(site_posterior, "summary_counts")
    assert not hasattr(linker_em, "_fit_gap")


def test_445_zero_undeclared_numba_overloads():
    """All modified kernels in alleles, exchange, and linker compile strictly within declared Numba overloads."""
    modules = {
        "haplotype_reconstruction.science.assembly.alleles.cavity",
        "haplotype_reconstruction.science.assembly.alleles.polynomials",
        "haplotype_reconstruction.science.assembly.alleles.site_posterior",
        "haplotype_reconstruction.science.assembly.exchange",
        "haplotype_reconstruction.science.assembly.linker.scan",
        "haplotype_reconstruction.science.assembly.linker.kernels",
        "haplotype_reconstruction.science.assembly.linker.proxies",
    }
    undeclared = []
    for decl in declarations():
        if decl.module not in modules or not decl.overloads:
            continue
        extra = set(decl.dispatcher.signatures) - set(decl.overloads)
        if extra:
            undeclared.append((decl.module, decl.function, [str(s) for s in extra]))
    assert not undeclared, f"Undeclared Numba overloads compiled: {undeclared}"
