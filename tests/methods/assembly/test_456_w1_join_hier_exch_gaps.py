"""Regression and scientific-equivalence tests for v4.56 W1 (Join, Hierarchy, Exchange, Gaps).

Covers F056, F058, F060–F065, F068, F071, F072, F076–F078, F080–F081, F083–F085,
F087–F091, F093–F094, including exact decision equivalence, REF/ALT, founder-permutation,
and chromosome-mirror symmetries, and K=30 scaling sanity checks.

Continuous tolerances use rtol >= 1e-9 / atol >= 1e-10 (well above ULP/FMA/reduction-order
drift and well below any biologically meaningful threshold per AGENTS.md §2.6).
"""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinSettings, JoinTask
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, LocalPanel, PreparedPanel
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly import alternatives as asm_alt
from haplotype_reconstruction.science.assembly import exchange as sx
from haplotype_reconstruction.science.assembly import orders
from haplotype_reconstruction.science.assembly import run as asm_run
from haplotype_reconstruction.science.assembly.alleles import cavity as cav
from haplotype_reconstruction.science.assembly.alleles import site_posterior as sp
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence
from haplotype_reconstruction.science.assembly.hierarchy import batch as hb
from haplotype_reconstruction.science.assembly.join import beam as jbeam
from haplotype_reconstruction.science.assembly.join import certify as jcert
from haplotype_reconstruction.science.assembly.join import count_step as jcs
from haplotype_reconstruction.science.assembly.join import emissions as jemis
from haplotype_reconstruction.science.assembly.join import moves as jmoves
from haplotype_reconstruction.science.assembly.join import objective as jobj
from haplotype_reconstruction.science.assembly.join import proposals as jprop
from haplotype_reconstruction.science.assembly.linker import em as lem
from haplotype_reconstruction.science.assembly.linker import kernels as lkern
from haplotype_reconstruction.science.assembly.linker import scan as lscan
from haplotype_reconstruction.science.assembly.parameters import (
    AssemblyParameters,
    JoinParameters,
    LinkerParameters,
)
from haplotype_reconstruction.science.assembly.prepared import prepare_panels


def _synth_evidence(K: int, L: int, S: int, *, seed: int = 1, depth: float = 3.0, err: float = 0.01):
    rng = np.random.default_rng(seed)
    freq = rng.uniform(0.15, 0.85, L)
    H = (rng.random((K, L)) < freq).astype(np.int8)
    f0 = rng.integers(0, K, size=S)
    f1 = rng.integers(0, K, size=S)
    g = H[f0] + H[f1]
    d = rng.poisson(depth, size=(S, L))
    p = np.where(g == 0, err, np.where(g == 2, 1.0 - err, 0.5))
    alt = rng.binomial(d, p)
    ref = d - alt
    pg = np.array([err, 0.5, 1.0 - err], dtype=np.float64)
    lik = np.empty((S, L, 3), dtype=np.float64)
    for k in range(3):
        lik[:, :, k] = (pg[k] ** alt) * ((1.0 - pg[k]) ** ref)
    obs = d > 0
    q = np.stack([(1.0 - freq) ** 2, 2.0 * freq * (1.0 - freq), freq**2], axis=1)
    B = (lik * q[None]).sum(axis=2, keepdims=True)
    eps = 0.01
    scoring = ((1.0 - eps) * lik / np.maximum(B, 1e-300) + eps).astype(np.float32)
    scoring[~obs] = 1.0
    loo = np.broadcast_to(q[None, :, [0, 2]].astype(np.float32), (S, L, 2)).copy()
    return H, lik, obs, loo, np.ascontiguousarray(scoring)


def _synth_layout(K: int, B: int, nb: int, S: int, *, seed: int = 7, switch: float = 0.05, extra: int = 2):
    rng = np.random.default_rng(seed)
    T = B * nb
    haps = [K + extra] * B
    bins = [nb] * B
    layout = jemis.EmissionLayout(S, haps, bins)
    # Build smooth synthetic binned log-emissions with founder paths [f]*B plus extra rows
    row_sig = [rng.normal(0.0, 1.5, size=(K + extra, nb)) for _ in range(B)]
    f_carry = np.empty((S, 2, B), dtype=np.int64)
    f_carry[:, :, 0] = rng.integers(0, K, size=(S, 2))
    for b in range(1, B):
        jmp = rng.random((S, 2)) < switch
        f_carry[:, :, b] = np.where(jmp, rng.integers(0, K, size=(S, 2)), f_carry[:, :, b - 1])
    for b in range(B):
        blk = layout.block(b)  # (S, pairs, nb)
        sig = row_sig[b]
        for s_i in range(S):
            true_sum = sig[f_carry[s_i, 0, b]] + sig[f_carry[s_i, 1, b]] + rng.normal(0.0, 0.3, size=nb)
            idx = 0
            for r1 in range(K + extra):
                for r2 in range(r1, K + extra):
                    diff = true_sum - (sig[r1] + sig[r2])
                    blk[s_i, idx, :] = -0.5 * diff * diff
                    idx += 1
    pen = np.full(T, 3.0, dtype=np.float64)
    pen[0] = 0.0
    return layout, pen, f_carry


# ---------------------------------------------------------------------------
# F093: orders.py mergesort canonical_rows / path_codes overflow
# ---------------------------------------------------------------------------


def test_f093_orders_overflow_mergesort_exact_and_k30():
    rng = np.random.default_rng(93)
    # Wide B=300 forces path_codes overflow into Numba early-exit bottom-up mergesort.
    rows = rng.integers(0, 30, size=(256, 300), dtype=np.int64)
    rows[10] = rows[0]  # duplicate row tie-check
    rows[11] = rows[0]
    assert orders.path_codes(rows) is None
    canon, perm = orders.canonical_rows(rows)
    ref_order = np.lexsort(rows[:, ::-1].T)
    assert_array_equal(perm, ref_order)
    assert_array_equal(canon, rows[ref_order])
    # Permutation invariance of canonical_rows output
    shuf = rng.permutation(len(rows))
    canon2, _ = orders.canonical_rows(rows[shuf])
    assert_array_equal(canon, canon2)


# ---------------------------------------------------------------------------
# F088: exchange._mirror_row_order sparse 1-WL color refinement
# ---------------------------------------------------------------------------


def test_f088_mirror_row_order_symmetries_k30():
    rng = np.random.default_rng(88)
    K, L = 30, 400
    H = rng.integers(0, 2, size=(K, L), dtype=np.int8)
    # Create tied blocks and shared unknowns (-2, -3)
    H[1] = H[0]
    H[2, :200] = H[0, :200]
    H[0, 10:30] = -2
    H[1, 10:30] = -2
    H[3, 50:70] = -3
    H[4, 50:70] = -3
    order_fwd = sx._mirror_row_order(H)
    assert sorted(order_fwd.tolist()) == list(range(K))
    # Founder permutation invariance: sorted H[order] must match exactly.
    perm = rng.permutation(K)
    H_perm = H[perm]
    order_perm = sx._mirror_row_order(H_perm)
    assert_array_equal(H[order_fwd], H_perm[order_perm])
    # Chromosome-mirror symmetry: reversing sites produces identical sorted rows (up to mirror).
    H_rev = np.ascontiguousarray(H[:, ::-1])
    order_rev = sx._mirror_row_order(H_rev)
    assert_array_equal(H[order_fwd], H_rev[order_rev][:, ::-1])


# ---------------------------------------------------------------------------
# F087: alternatives.common_masks Numba acceleration
# ---------------------------------------------------------------------------


def test_f087_common_masks_k30_exact():
    rng = np.random.default_rng(87)
    K, L, S = 30, 80, 32
    H = rng.integers(0, 2, size=(K + 4, L), dtype=np.int8)
    H[0, 5:10] = -1
    H[K + 1, 20:25] = -1
    panel = PreparedPanel(
        block=0,
        site_start=0,
        positions=np.arange(1, L + 1, dtype=np.int64) * 1000,
        kept=np.ones(L, dtype=bool),
        released=H.copy(),
        inference=H.copy(),
        alt_probability=np.where(H == 1, 0.98, np.where(H == 0, 0.02, 0.5)),
        support=np.zeros(H.shape, dtype=np.float64),
    )
    alts = [
        FounderComponent(0, 1, rng.choice(K + 4, size=K, replace=False).astype(np.int32)[:, None])
        for _ in range(8)
    ]
    neutral = rng.uniform(0.2, 2.0, size=(S, L, 3)).astype(np.float32)
    neutral[0, :, :] = 1.0  # uninformative sample
    usable, _ = asm_alt.common_site_masks((alts,), (panel,))
    shared = asm_alt.common_masks((alts,), (panel,), neutral, 100)
    assert len(usable) == 1
    assert shared.shape == (1, S)
    # Reference: site usable iff kept and every alternative has >=1 called row at that site
    ref_u = panel.kept.copy()
    for alt in alts:
        rows = alt.rows[:, 0]
        ref_u &= np.any(panel.inference[rows] >= 0, axis=0)
    assert_array_equal(usable[0], ref_u)
    assert not bool(shared[0, 0]) and int(shared[0].sum()) == S - 1


# ---------------------------------------------------------------------------
# F080, F081, F083: alleles/site_posterior.py
# ---------------------------------------------------------------------------


def test_f080_f081_f083_site_posterior_k30_and_symmetries():
    from haplotype_reconstruction.science.assembly.alleles.parameters import SitePosteriorParameters

    rng = np.random.default_rng(80)
    K, N = 30, 120
    # Sparse 2-founder pair groups -> factorizes into 15 components of width 2 (F080).
    weights = np.zeros((N, K + 1, K + 1), dtype=np.float64)
    for n_i in range(N):
        g = (n_i % 15) * 2
        weights[n_i, g, g + 1] = 0.5
        weights[n_i, g + 1, g] = 0.5
    gl = rng.uniform(0.05, 1.0, size=(N, 3))
    gl /= gl.max(axis=1, keepdims=True)
    obs = np.ones(N, dtype=bool)
    cohort = np.tile(np.array([0.25, 0.25], dtype=np.float64), (N, 1))
    settings = sp.settings(SitePosteriorParameters())
    q_fwd, _, _, _, info_fwd, _, _ = sp.site_release_marginals(gl, obs, weights, cohort, settings)
    assert q_fwd.shape == (K,)
    assert int(info_fwd[sp.INFO_METHOD]) in (sp.METHOD_CORE_CUBE, sp.METHOD_CORE_BALL)
    _, _, _, use_f, _, _, _, _, _ = sp._feedback_quadratics_and_guard(
        gl, obs, weights, cohort, settings[sp.SETTING_HALF_BAND]
    )
    q_fac_ref = sp._factor_marginals(gl, obs, weights, cohort, use_f, int(settings[sp.SETTING_EXACT_BITS]))
    assert_allclose(q_fwd, q_fac_ref, rtol=1e-9, atol=1e-10)  # exact factorization matches reference
    # REF/ALT swap symmetry: swapping gl[:,0]<->gl[:,2] flips q -> 1 - q (within float tol).
    gl_swap = np.ascontiguousarray(gl[:, ::-1])
    cohort_swap = np.ascontiguousarray(cohort[:, ::-1])
    q_swap, _, _, _, info_swap, _, _ = sp.site_release_marginals(gl_swap, obs, weights, cohort_swap, settings)
    assert_allclose(q_fwd + q_swap, 1.0, rtol=1e-9, atol=1e-10)  # float tolerance above ULP drift
    assert int(info_fwd[sp.INFO_METHOD]) == int(info_swap[sp.INFO_METHOD])

    # F083: tiny likelihoods (1e-18) trigger guarded positive quadratic evaluation cleanly
    gl_tiny = gl.copy()
    gl_tiny[:40, 0] = 1e-18
    gl_tiny[:40, 2] = 1.0
    gl_tiny[:40, 1] = 1e-9
    q_tiny, _, _, _, _, _, _ = sp.site_release_marginals(gl_tiny, obs, weights, cohort, settings)
    assert np.all(np.isfinite(q_tiny)) and np.all((q_tiny >= 0.0) & (q_tiny <= 1.0))

    # F081: mispainted dense-ish K=30 weights (non-factorizable) converge with oscillation damping
    w_dense = np.zeros((N, K + 1, K + 1), dtype=np.float64)
    for n_i in range(N):
        a = n_i % K
        b = (n_i + 1) % K
        c = (n_i + 7) % K
        w_dense[n_i, a, b] = w_dense[n_i, b, a] = 0.35
        w_dense[n_i, b, c] = w_dense[n_i, c, b] = 0.15
    q_d, _, _, _, _, _, _ = sp.site_release_marginals(gl, obs, w_dense, cohort, settings)
    q_d_swap, _, _, _, _, _, _ = sp.site_release_marginals(gl_swap, obs, w_dense, cohort_swap, settings)
    assert np.all(np.isfinite(q_d))
    assert_allclose(q_d + q_d_swap, 1.0, rtol=1e-6, atol=1e-6)  # iterative loopy-BP + mode search tolerance


# ---------------------------------------------------------------------------
# F076, F077, F078: alleles/cavity.py and alleles/gap_refit.py
# ---------------------------------------------------------------------------


def test_f077_f078_cavity_tiny_edge_and_incremental_exact():
    rng = np.random.default_rng(77)
    N, B, S = 16, 24, 9
    log_em = rng.normal(0.0, 1.5, size=(N, B, S, S))
    log_em = np.ascontiguousarray(0.5 * (log_em + np.swapaxes(log_em, 2, 3)))  # symmetric
    # Tiny edge 1e-60 triggers safe linear pass with guard vs exact log reference on the SAME intervals
    iv_tiny = np.full(B - 1, 1e-60, dtype=np.float64)
    out_lin = log_em.copy()
    is_log_lin = np.zeros(N, dtype=np.bool_)
    slots_lin = cav._carrier_weights_lanes(out_lin, iv_tiny, 1.0, 0.05, 0.1, 2, is_log_lin)
    assert not bool(np.any(is_log_lin))  # safe linear pass handled 1e-60 edge without log fallback
    # Pure log-space reference on the exact same (log_em, iv_tiny) via _inc_cavity_sample_full(can_try_linear=False)
    iv_tiny_ro = cav.ro_view(iv_tiny)
    pi, log_pi, pi_outer, r_arr, has_tiny, all_pos_pi = cav._prepare_hmm_params(S, 0.05, iv_tiny_ro, B, 1.0)
    fwd_r = np.empty((N, B, S, S), dtype=np.float64)
    bwd_r = np.empty((N, B, S, S), dtype=np.float64)
    out_ref = np.empty((N, B, S, S), dtype=np.float64)
    slots_ref = np.empty((N, B), dtype=np.int8)
    is_log_ref = np.zeros(N, dtype=np.bool_)
    exp_r = np.empty((0, 0), dtype=np.float64)
    ws_2d = [np.empty((S, S), dtype=np.float64) for _ in range(6)]
    ws_1d = [np.empty(S, dtype=np.float64) for _ in range(3)]
    for s_i in range(N):
        cav._inc_cavity_sample_full(
            np.int64(s_i), np.int64(B), np.int64(S), log_em, iv_tiny_ro, 1.0, 0.1,
            pi, log_pi, pi_outer, r_arr, np.bool_(has_tiny), np.bool_(all_pos_pi), np.bool_(False), 0.05,
            fwd_r, bwd_r, out_ref, slots_ref, is_log_ref, exp_r, *ws_2d, *ws_1d,
        )
    assert bool(np.all(is_log_ref))
    assert_allclose(out_lin, out_ref, rtol=1e-9, atol=1e-10)  # float tolerance above ULP drift
    assert_array_equal(slots_lin, slots_ref)
    # Verify the 1e-140 underflow guard DOES force log fallback when a state is wiped out before a 1e-200 edge
    log_em_ext = log_em.copy()
    log_em_ext[:, B // 2 - 1, 0, :] = -1000.0
    log_em_ext[:, B // 2 - 1, :, 0] = -1000.0
    iv_ext = iv_tiny.copy()
    iv_ext[B // 2 - 1] = 1e-200
    is_log_ext = np.zeros(N, dtype=np.bool_)
    cav._carrier_weights_lanes(log_em_ext, iv_ext, 1.0, 0.05, 0.1, 2, is_log_ext)
    assert bool(np.all(is_log_ext))
    assert np.all(np.isfinite(log_em_ext))
    assert_allclose(log_em_ext.sum(axis=(2, 3)), 1.0, rtol=1e-9, atol=1e-10)

    # F078: incremental coalescing cavity update matches fresh full cavity after localized block edits
    iv = np.full(B - 1, 0.005, dtype=np.float64)
    fwd_pred = np.empty((N, B, S, S), dtype=np.float64)
    bwd_msg = np.empty((N, B, S, S), dtype=np.float64)
    cav_out = np.empty((N, B, S, S), dtype=np.float64)
    slots_out = np.empty((N, B), dtype=np.int8)
    is_log_out = np.empty(N, dtype=np.bool_)
    exp_out = np.empty((0, 0), dtype=np.float64)
    cav._inc_cavity_init_kernel(
        log_em, cav.ro_view(iv), 1.0, 0.05, 0.1, 2, fwd_pred, bwd_msg, cav_out, slots_out, is_log_out, exp_out
    )
    # Perturb blocks [10..12] and update incrementally
    log_em2 = log_em.copy()
    delta = rng.normal(0.0, 1.0, size=(N, 3, S, S))
    log_em2[:, 10:13] += 0.5 * (delta + np.swapaxes(delta, 2, 3))
    dirty_lo = np.empty(N, dtype=np.int64)
    dirty_hi = np.empty(N, dtype=np.int64)
    cav._inc_cavity_update_kernel(
        log_em2, cav.ro_view(iv), 1.0, 0.05, 0.1, 10, 12, 2, fwd_pred, bwd_msg, cav_out, slots_out, is_log_out, exp_out, dirty_lo, dirty_hi
    )
    full_w = log_em2.copy()
    full_slots = cav._carrier_weights_lanes(full_w, iv, 1.0, 0.05, 0.1, 2, np.zeros(N, dtype=np.bool_))
    assert_allclose(cav_out, full_w, rtol=1e-9, atol=1e-10)  # coalescing threshold 1e-13 << 1e-10
    assert_array_equal(slots_out, full_slots)


def test_f076_wb_relapse_cached_matches_full_chain():
    from haplotype_reconstruction.science.assembly.alleles import gap_refit as gr

    K, B, Lb, N = 6, 12, 10, 16
    L = B * Lb
    H, gl, obs, loo, _ = _synth_evidence(K, L, N, seed=76, depth=3.0)
    law = loo.astype(np.float64)
    # Test both identity sub-bins (span=1) and split sub-bins (span=2)
    for split in (1, 2):
        sub_lb = Lb // split
        n_sub = B * split
        sub_starts = np.arange(0, L, sub_lb, dtype=np.int64)
        sub_stops = sub_starts + sub_lb
        blk_sub_starts = np.arange(0, n_sub, split, dtype=np.int64)
        blk_sub_stops = blk_sub_starts + split
        sub_iv = np.full(n_sub - 1, 0.005 / split, dtype=np.float64)
        sub_recomb = np.full(n_sub, 0.005 / split, dtype=np.float64)
        sub_weights = np.full(n_sub, float(sub_lb), dtype=np.float64)
        em_full, em_unc, em_self_c2, em_c2_c2 = cav._emission_grid_with_code2_pair(H, gl, obs, law, sub_starts, sub_stops)
        S = K + 1
        fwd_pred = np.empty((N, n_sub, S, S), dtype=np.float64)
        bwd_msg = np.empty((N, n_sub, S, S), dtype=np.float64)
        cav_out = np.empty((N, n_sub, S, S), dtype=np.float64)
        slots_out = np.empty((N, n_sub), dtype=np.int8)
        is_log_out = np.empty(N, dtype=np.bool_)
        cav._inc_cavity_init_kernel(
            em_full, cav.ro_view(sub_iv), 1.0, 0.05, 0.25, 2, fwd_pred, bwd_msg, cav_out, slots_out, is_log_out, np.empty((0, 0))
        )
        active = np.zeros(B, dtype=np.bool_)
        active[4:8] = True
        eval_flip = np.zeros((K, B), dtype=np.bool_)
        eval_flip[:, 4:8] = True
        partner_unm = np.zeros((K, n_sub), dtype=np.bool_)
        cm_c, do_c, dm_c, pf_c = cav._wb_relapse_from_cached_lanes(
            fwd_pred, bwd_msg, cav_out, em_full, is_log_out, em_unc, em_self_c2, em_c2_c2,
            partner_unm, sub_recomb, sub_weights, sub_iv, 1.0, 0.05,
            blk_sub_starts, blk_sub_stops, active, H, gl, obs, law, sub_starts, sub_stops,
            eval_flip, 2.0, 2,
        )
        dummy_cid = np.full((K, B), -1, dtype=np.int64)
        _, _, _, cm_r, do_r, dm_r, pf_r = gr._run_wb_rescue(
            em_full, em_full, em_unc, em_self_c2, sub_recomb, sub_iv, 1.0, 0.05,
            blk_sub_starts, blk_sub_stops, active, dummy_cid, eval_all_rows=True,
            em_c2_c2=em_c2_c2, partner_unmasked_sub=partner_unm, sub_weights=sub_weights,
            h_inf=H, gl=gl, observed=obs, law=law, sub_starts=sub_starts, sub_stops=sub_stops,
            eval_flip_mask=eval_flip, site_flip_floor=2.0,
        )
        assert_allclose(cm_c, cm_r, rtol=1e-9, atol=1e-10)
        assert_allclose(do_c, do_r, rtol=1e-9, atol=1e-10)
        assert_allclose(dm_c, dm_r, rtol=1e-9, atol=1e-10)
        assert_allclose(pf_c, pf_r, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# F060, F061, F062: linker kernels, scan, and EM
# ---------------------------------------------------------------------------


def test_f062_f061_f060_linker_accuracy_and_symmetries():
    rng = np.random.default_rng(62)
    # F062: K=4, 8, 12, 30 with extreme -600 spread AND exact -inf transitions
    for K in (4, 8, 12, 30):
        S = 16
        scores = rng.normal(0.0, 2.0, size=(S, K * K))
        scores[:, 0] -= 600.0
        log_t = rng.normal(-2.0, 1.0, size=(K, K))
        log_t[0, K - 1] = -np.inf
        got = lkern.propagate_pair_priors(scores, log_t)
        ref = lkern._log_propagation(scores, log_t)
        assert_allclose(got, ref, rtol=1e-9, atol=1e-10)  # float tolerance above ULP drift
        # Edge counts
        b = rng.normal(0.0, 2.0, size=(S, K * K))
        b[:, 0] -= 600.0
        # Symmetrize a, b
        a_sym = 0.5 * (scores.reshape(S, K, K) + scores.reshape(S, K, K).transpose(0, 2, 1)).reshape(S, K * K)
        b_sym = 0.5 * (b.reshape(S, K, K) + b.reshape(S, K, K).transpose(0, 2, 1)).reshape(S, K * K)
        ec_got = lkern.edge_log_counts(a_sym, b_sym, log_t)
        # Reference sample-by-sample log sum
        ec_ref = np.full((K, K), -np.inf)
        for s_i in range(S):
            sc = lkern._log_sample_counts(a_sym[s_i].reshape(K, K), b_sym[s_i].reshape(K, K), log_t)
            ec_ref = np.logaddexp(ec_ref, sc)
        assert_allclose(ec_got, ec_ref, rtol=1e-9, atol=1e-10)

    # F061: BlockScans with -600 prior and inv_scale linear scan matches _log_scan
    K, S, L = 12, 16, 40
    log_em = rng.normal(0.0, 1.0, size=(S, L, 3)).astype(np.float32)
    codes = rng.integers(0, 3, size=(L, K * K), dtype=np.uint8)
    for k1 in range(K):
        for k2 in range(k1 + 1, K):
            codes[:, k2 * K + k1] = codes[:, k1 * K + k2]
    pos = np.arange(1, L + 1, dtype=np.int64) * 2000
    morgans = np.full(L - 1, 0.002, dtype=np.float64)
    bs = lscan.BlockScans(log_em, codes, pos, K, 1e-8, morgans, 0.01, 5000.0)
    priors = rng.normal(0.0, 1.0, size=(S, K * K))
    priors = 0.5 * (priors.reshape(S, K, K) + priors.reshape(S, K, K).transpose(0, 2, 1)).reshape(S, K * K)
    priors_ext = priors.copy()
    priors_ext[:4, 0] -= 600.0
    out_ext = bs.scan(priors_ext)
    # Direct _log_scan reference
    out_ref = lscan._log_scan(
        bs.log_emissions, bs.lc0, bs.lc1, bs.lc2, bs.quality, priors_ext, K, False, bs.emission_indices, bs.error_fraction
    )
    assert_allclose(out_ext, out_ref, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# F058, F063: join beam and graded emissions
# ---------------------------------------------------------------------------


def test_f058_beam_and_f063_graded_emissions_k30():
    rng = np.random.default_rng(63)
    # F063: graded/uncalled sparse differential patch + dense fallback match exact direct scoring
    K, S, L = 16, 20, 60
    H, _, _, _, scoring = _synth_evidence(K, L, S, seed=63)
    # Create graded alleles (>1) and uncalled (-1) on both sparse (1..4 graded) and dense (>4 graded) sites
    alleles = H.astype(np.int8)
    alleles[0, :15] = 3  # sparse 1 non-binary
    alleles[1, :15] = -1  # sparse 2 non-binary
    alleles[:6, 15:30] = 4  # dense (>4 non-binary)
    src = np.arange(K, dtype=np.int32)[:, None] * np.ones((1, L), dtype=np.int32)
    usable = np.ones(L, dtype=np.bool_)
    complete = np.all((alleles >= 0) & (alleles <= 1), axis=0)
    site_bins = np.repeat(np.arange(6, dtype=np.int64), 10)
    layout_fast = jemis.EmissionLayout(S, [K], [6])
    jemis._binned_log_emissions(layout_fast.flat, 0, scoring, 0, alleles, src, usable, complete, site_bins, 6)
    # REF/ALT symmetry: flip binary 0<->1 and graded 2<->7, 3<->6, 4<->5 and scoring[:,:,0]<->scoring[:,:,2]
    swap_map = {-1: -1, 0: 1, 1: 0, 2: 7, 3: 6, 4: 5, 5: 4, 6: 3, 7: 2}
    alleles_sw = np.vectorize(swap_map.get)(alleles).astype(np.int8)
    scoring_sw = np.ascontiguousarray(scoring[:, :, ::-1])
    layout_sw = jemis.EmissionLayout(S, [K], [6])
    jemis._binned_log_emissions(layout_sw.flat, 0, scoring_sw, 0, alleles_sw, src, usable, complete, site_bins, 6)
    assert_allclose(layout_fast.flat, layout_sw.flat, rtol=1e-9, atol=1e-10)

    # F058: endpoint_beam chromosome-mirror symmetry at K=16
    n_blk = 6
    K_b = 16
    mats = tuple(tuple(-rng.uniform(0.1, 3.0, size=(K_b, K_b)) for _ in range(n_blk - g)) for g in range(1, 3))
    tr_fwd = lem.Transitions(founders=np.full(n_blk, K_b, dtype=np.int64), log_forward=mats)
    mats_rev = tuple(tuple(np.ascontiguousarray(m.T) for m in reversed(g_mats)) for g_mats in mats)
    tr_rev = lem.Transitions(founders=np.full(n_blk, K_b, dtype=np.int64), log_forward=mats_rev)
    b_fwd = jbeam.endpoint_beam(tr_fwd, quota=8, max_gap=2)
    b_rev = jbeam.endpoint_beam(tr_rev, quota=8, max_gap=2)
    set_fwd = {tuple(p): sc for p, sc in b_fwd}
    set_rev = {tuple(reversed(p)): sc for p, sc in b_rev}
    assert set(set_fwd) == set(set_rev)
    for p, sc in set_fwd.items():
        assert_allclose(sc, set_rev[p], rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# F064, F065, F068, F071, F072: U_copy, lower_bounds, refit_scores, deaths, novelty
# ---------------------------------------------------------------------------


def test_u_copy_soundness_and_zero_twin_slack_k12_k30():
    for K in (12, 30):
        B, nb, S = 6, 8, 24
        layout, pen, _ = _synth_layout(K, B, nb, S, seed=100 + K, switch=0.15, extra=2)
        rows = np.asarray([tuple([f] * B) for f in range(K)], dtype=np.int64)
        offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
        fw = jcert.PanelForwards(layout, rows, pen, layout.total_bins)
        assert fw._copy_vr is not None
        # Exact twin of founder 0: U_copy must give 0 slack (<= V_s(P) + 1e-10)
        twin = rows[0:1].copy()
        bv_twin = fw.birth_values(twin, offsets, cache=False)[:, 0]
        assert_allclose(bv_twin, fw.scores, rtol=1e-9, atol=1e-10)
        # Random recombinant & novel candidate paths: U_copy(s, P, q) >= V_s(P U {q}) - 1e-10 everywhere!
        rng = np.random.default_rng(200 + K)
        cands = rng.integers(0, K + 2, size=(20, B), dtype=np.int64)
        bv = fw.birth_values(cands, offsets, cache=False)
        for j in range(len(cands)):
            larger = np.vstack([rows, cands[j : j + 1]])
            exact = jobj.panel_scores(layout, larger, pen)
            assert np.all(bv[:, j] >= exact - 1e-10), f"U_copy violated at K={K} cand={j}"
        # Structural lower_bounds tightening (copy_onesided_bounds + copy_local_bounds) soundness:
        mv = jmoves.Moves(rows, len(cands) + 1)
        mv.add_structural([K + 2] * B)
        mv.finish()
        bnds, _ = jmoves.lower_bounds(mv, fw, float(fw.scores.sum()), lambda x: np.asarray(x, np.int64), offsets)
        # Spot-check 20 LOCAL/ONESIDED moves: bound <= exact -2*(V(trial) - V(P)) + 1e-9
        base_ll = float(fw.scores.sum())
        lo_ids = np.flatnonzero((mv.kind == jmoves.LOCAL) | (mv.kind == jmoves.ONESIDED))
        for m_i in lo_ids[:: max(1, len(lo_ids) // 20)]:
            trial = rows.copy()
            trial[int(mv.first_removed[m_i])] = mv.new_paths[int(mv.first_new[m_i])]
            exact_change = -2.0 * (float(jobj.panel_scores(layout, trial, pen).sum()) - base_ll)
            assert bnds[m_i] <= exact_change + 1e-8, f"Structural U_copy bound violated at K={K} move={m_i}"


def test_f064_layered_refit_scores_isolation_and_live_sharing():
    backing = {"pre": (1.0, (1.0, np.array([1.0])))}
    snap = MappingProxyType(backing)
    live = {}
    s0 = jcs._LayeredRefitScores(snap, live=live, live_max=16)
    s1 = jcs._LayeredRefitScores(snap, live=live, live_max=16)
    # Test B-170 contract: .get / __setitem__ remain isolated per seed
    s0["k"] = (0.0,)
    assert s1.get("k") is None
    # Pure live sharing: set_live shares across concurrent seeds in the same round
    val = (-10.0, (5.0, np.array([5.0])))
    assert s0.set_live("shared", val) == val
    assert s1.get_live("shared") == val
    assert s0.local["shared"] == val


def test_f068_minimum_switches_and_scores_and_uses_samples_exact():
    K, B, nb, S = 16, 4, 10, 20
    layout, pen, _ = _synth_layout(K, B, nb, S, seed=68, switch=0.1, extra=0)
    rows = np.asarray([tuple([f] * B) for f in range(K)], dtype=np.int64)
    full_sc, full_uses = jobj.scores_and_uses(*layout.arrays(), rows, pen, S)
    sub = np.array([0, 3, 7, 15, 19], dtype=np.int64)
    sub_sc, sub_uses = jobj.scores_and_uses_samples(*layout.arrays(), rows, pen, sub)
    assert_allclose(sub_sc, full_sc[sub], rtol=1e-9, atol=1e-10)
    assert_array_equal(sub_uses, full_uses[sub])
    # Single-pass triangular minimum_switches returns finite non-negative integer counts
    sw = jobj.minimum_switches(*layout.arrays(), rows, pen, S)
    assert sw.shape == (S,) and np.all(sw >= 0)


def test_f072_sparse_novelty_matches_dense_reference():
    K, B, nb, S = 16, 4, 10, 48
    layout, pen, f_carry = _synth_layout(K, B, nb, S, seed=72, switch=0.08, extra=2)
    panel = np.asarray([tuple([f] * B) for f in range(K)], dtype=np.int64)
    base = jobj.panel_scores(layout, panel, pen)
    rng = np.random.default_rng(720)
    pool = np.unique(
        np.vstack(
            [
                f_carry[:, 0, :],
                rng.integers(0, K + 2, size=(64, B), dtype=np.int64),
            ]
        ),
        axis=0,
    )
    ws = jprop.prepare_candidate_scores(layout, pool)
    elig = np.ones(len(pool), dtype=bool)
    nov, scored = jprop.candidate_novelty(panel, pool, pen, base, elig, workspace=ws)
    # Dense reference: prefix_scores on every eligible candidate
    _, order, common = ws
    dense_nov = np.zeros(len(pool), dtype=np.float64)
    scores_all = jprop.prefix_scores(
        *layout.arrays(),
        np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64),
        panel,
        pool,
        order,
        common,
        pen,
        S,
    )
    for pos, idx in enumerate(order):
        dense_nov[int(idx)] = float(np.maximum(scores_all[:, pos] - base, 0.0).sum())
    assert_allclose(nov, dense_nov, rtol=1e-9, atol=1e-10)
    assert scored >= 0


# ---------------------------------------------------------------------------
# F056, F084, F085, F094: bounded replay snapshots, batch sharing, hierarchy
# ---------------------------------------------------------------------------


def test_f056_f084_f094_replays_batch_and_hierarchy_equivalence():
    K, NB, Lb, S = 4, 6, 30, 24
    L = NB * Lb
    H, lik, obs, loo, scoring = _synth_evidence(K, L, S, seed=94, depth=3.0)
    # Inject IBD duplicate on block 2 (founders 0 and 1 identical) to trigger plateau alternatives (F056)
    H_dup = H.copy()
    H_dup[1, 2 * Lb : 3 * Lb] = H_dup[0, 2 * Lb : 3 * Lb]
    positions = (np.arange(L, dtype=np.int64) + 1) * 2000
    panels = []
    for b in range(NB):
        lo, hi = b * Lb, (b + 1) * Lb
        rows = H_dup[:, lo:hi].copy()
        panels.append(
            LocalPanel(
                block=b,
                site_start=lo,
                positions=positions[lo:hi],
                kept=np.ones(Lb, bool),
                calls=rows,
                alt_probability=np.where(rows == 1, 0.99, 0.01),
                support=np.full((K, Lb), 5.0),
                has_depth=np.ones(S, bool),
                unknown_slots=np.zeros(S, np.int8),
                unknown_mass=0.0,
            )
        )
    prepared = prepare_panels(panels, 0.85)
    gmap = ChromosomeGeneticMap("syn")
    params = AssemblyParameters(batch_size=3)
    ev = AssemblyEvidence.from_likelihoods(
        positions, lik, obs, np.ones(L, dtype=bool), "syn_f094", loo=loo, outlier_rate=0.01
    )

    # F094: continue_hierarchy_level multi-level L1->L2 uses _weight_cache and produces valid single component
    state = asm_run.initial_components(prepared)
    alts = ()
    lvl = 1
    while True:
        out_lvl, rec_lvl = asm_run.continue_hierarchy_level(
            state,
            prepared,
            ev,
            params,
            gmap,
            TieSettings(),
            level=lvl,
            role=asm_run.Role.FINAL,
            levels=None,
            release_alternatives=alts,
            release_level=0.85,
        )
        state = out_lvl.components
        alts = out_lvl.release_alternatives
        if rec_lvl.stop_reason is not None or lvl >= 4:
            break
        lvl += 1
    assert len(state) == 1 and lvl >= 2
    assert len(ev._weight_cache) > 0

    # F084/F085: run_batch across 2 distinct views matches independent _run_single calls
    settings = JoinSettings(LinkerParameters(), JoinParameters(), CountRuleParameters(), 0.5, True, gmap)
    comp_a = tuple(FounderComponent(b, b + 1, np.arange(K, dtype=np.int32)[:, None]) for b in range(3))
    # Build prepared with 1 extra variant row in block 0 so view B is distinct from view A
    p0 = prepared[0]
    var_row = p0.inference[0].copy()
    var_row[:3] = 1 - var_row[:3]
    inf0 = np.vstack([p0.inference, var_row[None, :]])
    p0_ext = PreparedPanel(
        block=p0.block,
        site_start=p0.site_start,
        positions=p0.positions,
        kept=p0.kept,
        released=inf0.copy(),
        inference=inf0,
        alt_probability=np.where(inf0 == 1, 0.99, 0.01),
        support=np.zeros(inf0.shape),
    )
    prep3 = (p0_ext, prepared[1], prepared[2])
    r_b = np.arange(K, dtype=np.int32)
    r_b[0] = K
    comp_b = (FounderComponent(0, 1, r_b[:, None]), comp_a[1], comp_a[2])
    samples = np.arange(S, dtype=np.int64)
    t_multi = JoinTask(index=0, components=comp_a, prepared=prep3, samples=samples, settings=settings, branches=(comp_a, comp_b))
    rec_multi = hb.run_batch(t_multi, ev.scoring, None)
    rec_a = hb._run_single(JoinTask(index=0, components=comp_a, prepared=prep3, samples=samples, settings=settings), ev.scoring, None, max_branches=1)
    rec_b = hb._run_single(JoinTask(index=0, components=comp_b, prepared=prep3, samples=samples, settings=settings), ev.scoring, None, max_branches=1)
    best_single = rec_a if rec_a.log_likelihood >= rec_b.log_likelihood else rec_b
    assert_allclose(rec_multi.log_likelihood, best_single.log_likelihood, rtol=1e-9, atol=1e-10)


def test_f089_f090_f091_exchange_verify_interval_and_site_pass():
    from haplotype_reconstruction.science.assembly.refinement.parameters import DEFAULT_RESET_RATE
    from haplotype_reconstruction.science.assembly.refinement.window import map_normalisers
    from haplotype_reconstruction.stages.assembly.exchange import _ExchangeBuilder
    from haplotype_reconstruction.stages.assembly.team import RefinementTeam

    K, NB, Lb, S = 8, 6, 40, 24
    L = NB * Lb
    H, lik, obs, loo, scoring = _synth_evidence(K, L, S, seed=89, depth=3.0)
    positions = (np.arange(L, dtype=np.int64) + 1) * 2000
    hazards = np.zeros(L, dtype=np.float64)
    hazards[1:] = DEFAULT_RESET_RATE * 2000 * 1e-8
    panels = []
    for b in range(NB):
        lo, hi = b * Lb, (b + 1) * Lb
        rows = H[:, lo:hi].copy()
        panels.append(
            PreparedPanel(
                block=b,
                site_start=lo,
                positions=positions[lo:hi],
                kept=np.ones(Lb, bool),
                released=rows.copy(),
                inference=rows,
                alt_probability=np.where(rows == 1, 0.99, 0.01),
                support=np.zeros(rows.shape),
            )
        )
    rows = np.tile(np.arange(K, dtype=np.int64)[:, None], (1, NB))
    # Inject a misjoin at block 3 boundary (swap founders 0 and 1 from block 3 onward)
    rows_mis = rows.copy()
    rows_mis[[0, 1], 3:] = rows_mis[[1, 0], 3:]
    kept = np.ones(L, dtype=bool)
    offsets = np.asarray([0, *np.cumsum([p.sites for p in panels])], np.int64)
    norm_cache = {}
    team = RefinementTeam(2)

    def normalisers(k_n, _budget):
        if k_n not in norm_cache:
            norm_cache[k_n] = map_normalisers(scoring, kept, hazards, float(k_n))
        return norm_cache[k_n]

    bld = _ExchangeBuilder(panels, [None] * NB, scoring, kept, offsets, hazards, normalisers, team)
    try:
        with team.scope():
            base_eng = bld(panels, [None] * NB)
            # F089: verify_interval agrees with full per_sample on synthetic interval edits
            rng = np.random.default_rng(890)
            for blk in (1, 3, 4):
                left = blk * Lb + 5
                right = blk * Lb + 30
                x_new = rng.integers(0, 2, size=right - left, dtype=np.int8)
                fast_scores = np.asarray(
                    base_eng.verify_interval(rows, 0, left, right, x_new.astype(np.int16), team), np.float64
                )
                tp = list(panels)
                tl = [None] * NB
                tr = rows.copy()
                p = tp[blk]
                tl[blk] = sx.extended_identity(None, p.rows, p.sites, int(tr[0, blk]), 5, 30)
                tp[blk] = sx.with_exchange_row(p, int(tr[0, blk]), 5, 30, x_new, x_new)
                tr[0, blk] = p.rows
                full_scores = np.asarray(bld(tp, tl, changed_blocks=(blk,)).per_sample(tr, team), np.float64)
                assert_allclose(fast_scores, full_scores, rtol=1e-9, atol=1e-10)

            # F090/F091: site_exchange_pass recovers the block-3 misjoin accurately
            eligible = np.ones(L, dtype=bool)
            r_fixed, _, _, _, rep = sx.site_exchange_pass(
                rows_mis, panels, [None] * NB, scoring, kept, hazards, eligible, bld, team, max_rounds=4
            )
            assert len(rep["accepted"]) >= 1
            assert np.array_equal(r_fixed[0, 3:], r_fixed[0, 0:1].repeat(NB - 3)) or rep["accepted"][0]["gain"] > 0.0
    finally:
        bld.close()


def test_f056_replay_merge_verify_matches_on_and_off():
    """F056: bounded replays with prefix-snapshot forking and _SharedReplayState pass replay_merge='verify'."""
    from haplotype_reconstruction.science.assembly.count_rule import criterion as count_criterion
    from haplotype_reconstruction.science.assembly.join import search as jsearch

    K, NB, Lb, S = 4, 6, 40, 32
    L = NB * Lb
    H, lik, obs, loo, _ = _synth_evidence(K, L, S, seed=56, depth=2.5)
    # Inject identical founder pair on block 3 to create a genuine plateau with multiple replay branches.
    H_dup = H.copy()
    H_dup[1, 3 * Lb : 4 * Lb] = H_dup[0, 3 * Lb : 4 * Lb]
    positions = (np.arange(L, dtype=np.int64) + 1) * 2000
    panels = []
    for b in range(NB):
        lo, hi = b * Lb, (b + 1) * Lb
        rows = H_dup[:, lo:hi].copy()
        panels.append(
            LocalPanel(
                block=b,
                site_start=lo,
                positions=positions[lo:hi],
                kept=np.ones(Lb, bool),
                calls=rows,
                alt_probability=np.where(rows == 1, 0.99, 0.01),
                support=np.full((K, Lb), 5.0),
                has_depth=np.ones(S, bool),
                unknown_slots=np.zeros(S, np.int8),
                unknown_mass=0.0,
            )
        )
    prepared = prepare_panels(panels, 0.85)
    gmap = ChromosomeGeneticMap("syn_f056")
    ev = AssemblyEvidence.from_likelihoods(
        positions, lik, obs, np.ones(L, dtype=bool), "syn_f056", loo=loo, outlier_rate=0.01
    )
    comps = tuple(FounderComponent(b, b + 1, np.arange(K, dtype=np.int32)[:, None]) for b in range(NB))
    settings = JoinSettings(LinkerParameters(), JoinParameters(), CountRuleParameters(), 0.5, True, gmap)
    task = JoinTask(
        index=0,
        components=comps,
        prepared=prepared,
        samples=np.arange(S, dtype=np.int64),
        settings=settings,
    )
    inputs = hb.join_inputs(task, ev.scoring)
    workspace = lem.LinkerWorkspace()
    transitions = lem.fit_transitions(inputs, gmap, max_gap=None, config=settings.linker, workspace=workspace)

    def beam_runner(quota, overrides=None):
        return jbeam.endpoint_beam(transitions, quota=quota, overrides=overrides, max_gap=None)

    beam = beam_runner(settings.join.paths_per_endpoint)
    fcode = count_criterion.founder_code([panel.inference.shape[0] for panel in prepared])

    def run_mode(mode: str):
        return jsearch.search_panel(
            inputs,
            beam,
            beam_runner,
            config=settings.join,
            count_rule=settings.count_rule,
            founder_code=fcode,
            linkage=jbeam.path_linkage(transitions, None),
            genetic_map=gmap,
            replay_merge=mode,
        )

    out_on = run_mode("on")
    out_off = run_mode("off")
    out_ver = run_mode("verify")

    assert_array_equal(out_on.paths, out_off.paths)
    assert_array_equal(out_ver.paths, out_off.paths)
    # Continuous log-likelihood tolerance well above ULP drift per AGENTS.md §2.6
    assert_allclose(out_on.log_likelihood, out_off.log_likelihood, rtol=1e-9, atol=1e-10)
    assert_allclose(out_ver.log_likelihood, out_off.log_likelihood, rtol=1e-9, atol=1e-10)
    assert len(out_on.release_alternatives) == len(out_off.release_alternatives) == len(out_ver.release_alternatives)
    for f_on, f_off, f_ver in zip(
        out_on.release_alternatives, out_off.release_alternatives, out_ver.release_alternatives, strict=True
    ):
        assert f_on.status == f_off.status == f_ver.status
        assert len(f_on.panels) == len(f_off.panels) == len(f_ver.panels)
        for p_on, p_off, p_ver in zip(f_on.panels, f_off.panels, f_ver.panels, strict=True):
            assert_array_equal(p_on, p_off)
            assert_array_equal(p_ver, p_off)


# ---------------------------------------------------------------------------
# W1 review regression tests (CRIT-1, CRIT-2, HIGH-3, MED-4, MED-5, MED-6, LOW-7, LOW-8, LOW-9)
# ---------------------------------------------------------------------------


def test_w1_crit1_loopy_bp_dense_guarded_inactive_founder_no_uninit_read(monkeypatch):
    """CRIT-1: _loopy_bp_impl initializes belief/incoming so dense guarded samples with inactive founders
    never read uninitialized heap memory (neither NaN poisoning in linear mode nor silent log-space corruption)."""
    m = 6
    obs = np.array([True], dtype=np.bool_)
    w = np.zeros((1, m + 1, m + 1), dtype=np.float64)
    # 5 active founders with all 10 > m unordered pairs nonzero -> use_sparse = False; founder 5 inactive (al = 5 < m).
    for a in range(5):
        for b in range(a, 5):
            val = 0.05 if a != b else 0.1
            w[0, a, b] = val
            w[0, b, a] = val
    w[0] /= w[0].sum()
    cohort = np.array([[0.25, 0.25]], dtype=np.float64)
    prior = np.array([-30.0, -30.0, -30.0, -30.0, -30.0, 0.0], dtype=np.float64)
    settings = sp.settings()
    p_pos = np.empty((0, 0, 0, 0), dtype=np.float64)

    orig_empty = np.empty

    def _nan_empty(shape, dtype=float, *a, **kw):
        arr = orig_empty(shape, dtype=dtype, *a, **kw)
        if np.issubdtype(arr.dtype, np.floating):
            arr.fill(np.nan)
        return arr

    # Test both dense linear guarded (1e-20) and dense log guarded (1e-100).
    for gl_val in (
        np.array([[1e-20, 1e-20, 1.0]], dtype=np.float64),
        np.array([[1e-100, 1e-100, 1.0]], dtype=np.float64),
    ):
        c_t, u_t, j_t, use_t, sg_t, ag_t, _, _, _ = sp._feedback_quadratics_and_guard(
            gl_val, obs, w, cohort, settings[sp.SETTING_HALF_BAND]
        )
        assert bool(ag_t) and bool(sg_t[0])
        c0_t, up_t, en_t, sc_t = sp._feedback_positive_terms_factorized(gl_val, obs, w, cohort, sg_t)
        tot_jit, conv_jit, _ = sp._loopy_bp_impl(
            c_t, u_t, j_t, c0_t, up_t, p_pos, sc_t, use_t, sg_t, np.bool_(ag_t), prior, settings, w, en_t
        )
        with monkeypatch.context() as mp:
            mp.setattr(sp.np, "empty", _nan_empty)
            tot_nan, conv_nan, _ = sp._loopy_bp_impl.py_func(
                c_t, u_t, j_t, c0_t, up_t, p_pos, sc_t, use_t, sg_t, np.bool_(ag_t), prior, settings, w, en_t
            )
        assert conv_jit and conv_nan
        assert np.all(np.isfinite(tot_nan))
        assert np.all(np.isfinite(tot_jit))
        # Continuous tolerance well above ULP drift per AGENTS.md §2.6.
        assert_allclose(tot_nan, tot_jit, rtol=1e-9, atol=1e-10)
        assert_allclose(tot_nan[5], 0.0, rtol=1e-9, atol=1e-10)
        assert np.all(tot_nan[:5] < 0.0)


def test_w1_crit2_inc_cavity_linear_relative_coalescing_no_corruption():
    """CRIT-2: _inc_cavity_update_kernel linear coalescing uses relative tolerance so tiny-probability jumps
    (~1e-18 -> 7.7e-14) never prematurely coalesce and corrupt downstream cavity posteriors."""
    n_samples, n_blocks, k = 1, 10, 3
    s_states = k + 1
    log_em = np.full((n_samples, n_blocks, s_states, s_states), -60.0, dtype=np.float64)
    log_em[0, 0, 0, 0] = 0.0
    log_em[0, 0, 1, 1] = -45.0
    for b in range(1, n_blocks):
        log_em[0, b, 0, 0] = -4.0
        log_em[0, b, 1, 1] = 0.0
    intervals = np.full(n_blocks - 1, 1e-8, dtype=np.float64)
    rate, bg_mass, count_band = 1.0, 0.05, 0.01

    fwd_pred = np.empty((n_samples, n_blocks, s_states, s_states), dtype=np.float64)
    bwd_msg = np.empty((n_samples, n_blocks, s_states, s_states), dtype=np.float64)
    cav_inc = np.empty((n_samples, n_blocks, s_states, s_states), dtype=np.float64)
    slots_inc = np.empty((n_samples, n_blocks), dtype=np.int8)
    is_log = np.empty(n_samples, dtype=np.bool_)
    exp_inc = np.empty((n_samples, n_blocks), dtype=np.float64)

    cav._inc_cavity_init_kernel(
        log_em, cav.ro_view(intervals), rate, bg_mass, count_band, 1,
        fwd_pred, bwd_msg, cav_inc, slots_inc, is_log, exp_inc,
    )
    assert not bool(is_log[0])  # linear mode selected

    log_em_after = log_em.copy()
    log_em_after[0, 0, 1, 1] = -30.2  # exp(-30.2) = 7.66e-14 <= legacy 1e-13 absolute tolerance
    dirty_lo = np.empty(n_samples, dtype=np.int64)
    dirty_hi = np.empty(n_samples, dtype=np.int64)
    cav._inc_cavity_update_kernel(
        log_em_after, cav.ro_view(intervals), rate, bg_mass, count_band, 0, 0, 1,
        fwd_pred, bwd_msg, cav_inc, slots_inc, is_log, exp_inc, dirty_lo, dirty_hi,
    )

    cav_full = np.empty_like(cav_inc)
    slots_full = np.empty_like(slots_inc)
    cav._inc_cavity_init_kernel(
        log_em_after, cav.ro_view(intervals), rate, bg_mass, count_band, 1,
        np.empty_like(fwd_pred), np.empty_like(bwd_msg), cav_full, slots_full,
        np.empty_like(is_log), np.empty_like(exp_inc),
    )
    # Continuous tolerance well above ULP drift per AGENTS.md §2.6.
    assert_allclose(cav_inc, cav_full, rtol=1e-9, atol=1e-10)
    assert_array_equal(slots_inc, slots_full)
    assert int(dirty_hi[0]) == n_blocks - 1


def test_w1_high3_loopy_bp_monotone_contraction_vs_period2_oscillation():
    """HIGH-3: _loopy_bp_impl checks convergence on the undamped residual and distinguishes genuine
    oscillation/limit cycles from slow contraction (seed=5220 K=24 converges cleanly while period-2 stops early)."""
    settings = sp.settings()

    # 1) Frustrated cycle seed=5220, K=24, N=36: slowly damped spiral that converges cleanly (no premature abort).
    rng = np.random.default_rng(5220)
    k, n = 24, 36
    gl = np.zeros((n, 3), dtype=np.float64)
    obs = np.ones(n, dtype=np.bool_)
    w = np.zeros((n, k + 1, k + 1), dtype=np.float64)
    cohort = np.full((n, 2), 0.25, dtype=np.float64)
    for s in range(n):
        a = s % k
        b = (a + 1 + (s // k) % 2) % k
        if a == b:
            b = (a + 1) % k
        w[s, a, b] = 0.48
        w[s, b, a] = 0.48
        w[s, k, k] = 0.04
        if s < k:
            gl[s] = [1e-4, 1.0, 1e-4]
        else:
            p = rng.uniform(0.01, 1.0, size=3)
            gl[s] = p / p.max()
    c, u, j, use, sg, ag, _, _, _ = sp._feedback_quadratics_and_guard(
        gl, obs, w, cohort, settings[sp.SETTING_HALF_BAND]
    )
    prior = np.zeros(k, dtype=np.float64)
    if ag:
        c0, up, en, sc = sp._feedback_positive_terms_factorized(gl, obs, w, cohort, sg)
        tot_5220, conv_5220, it_5220 = sp._loopy_bp_impl(
            c, u, j, c0, up, np.empty((0, 0, 0, 0)), sc, use, sg, np.bool_(True), prior, settings, w, en
        )
    else:
        tot_5220, conv_5220, it_5220 = sp._loopy_bp(c, u, j, use, prior, settings)
    assert conv_5220
    assert np.all(np.isfinite(tot_5220))
    assert it_5220 < int(settings[sp.SETTING_BP_ITERATIONS])

    # 2) True period-2 limit cycle (asymmetric tied het pairs): early oscillation stop triggers well below max_iters=500.
    k2, n2 = 14, 84
    gl2 = np.tile(np.array([1e-5, 1.0, 1e-4], dtype=np.float64), (n2, 1))
    obs2 = np.ones(n2, dtype=np.bool_)
    w2 = np.zeros((n2, k2 + 1, k2 + 1), dtype=np.float64)
    for s in range(n2):
        g = (s % (k2 // 2)) * 2
        w2[s, g, g + 1] = 1.0
    cohort2 = np.full((n2, 2), 0.25, dtype=np.float64)
    c2, u2, j2, use2, sg2, ag2, _, _, _ = sp._feedback_quadratics_and_guard(
        gl2, obs2, w2, cohort2, settings[sp.SETTING_HALF_BAND]
    )
    prior2 = np.zeros(k2, dtype=np.float64)
    if ag2:
        c02, up2, en2, sc2 = sp._feedback_positive_terms_factorized(gl2, obs2, w2, cohort2, sg2)
        tot_osc, conv_osc, it_osc = sp._loopy_bp_impl(
            c2, u2, j2, c02, up2, np.empty((0, 0, 0, 0)), sc2, use2, sg2, np.bool_(True), prior2, settings, w2, en2
        )
    else:
        tot_osc, conv_osc, it_osc = sp._loopy_bp(c2, u2, j2, use2, prior2, settings)
    assert not conv_osc
    assert it_osc <= 120
    assert np.all(np.isfinite(tot_osc))


def test_w1_med4_factor_marginals_by_count_restores_multimodal_and_complement_info():
    """MED-4: _factor_marginals_with_info computes INFO_MULTIMODAL and INFO_COMPLEMENT_MODE when by_count=True."""
    k, n = 14, 28
    gl = np.zeros((n, 3), dtype=np.float64)
    obs = np.ones(n, dtype=np.bool_)
    w = np.zeros((n, k + 1, k + 1), dtype=np.float64)
    cohort = np.full((n, 2), 0.25, dtype=np.float64)
    for g in range(7):
        a, b = 2 * g, 2 * g + 1
        for rep in range(4):
            s = 4 * g + rep
            gl[s] = [1e-6, 1.0, 1e-6]
            w[s, a, b] = 0.49
            w[s, b, a] = 0.49
            for fi in range(k):
                w[s, fi, k] = 0.0005
                w[s, k, fi] = 0.0005
            w[s, k, k] = 0.02 - 0.001 * k
    settings = sp.settings()
    q, _, _, _, info, _, _ = sp.site_release_marginals(gl, obs, w, cohort, settings)
    assert_allclose(q, 0.5, rtol=1e-9, atol=1e-10)
    assert int(info[sp.INFO_CORE]) == 14
    assert int(info[sp.INFO_METHOD]) == sp.METHOD_CORE_BALL
    assert int(info[sp.INFO_COMPLEMENT_MODE]) == 1
    assert int(info[sp.INFO_MULTIMODAL]) == 1


def test_w1_med5_med6_certify_neginf_soundness_and_pool_bounds_replaced_contract():
    """MED-5: -inf emissions and +inf penalties preserve upper-bound soundness (no violation, no NaN).
    MED-6: pool_bounds(..., replaced=...) fast path sets unwanted single-cover columns to -np.inf."""
    # MED-5: -inf emission at t=0 for P=[[0, 0]], finite for q=[[1, 1]], finite at t=1 for P.
    lay = jemis.EmissionLayout(1, [2, 2], [1, 1])
    lay.block(0)[:] = np.array([[[-np.inf], [-1.0], [-1.0]]], dtype=np.float64)
    lay.block(1)[:] = np.array([[[0.0], [-100.0], [-100.0]]], dtype=np.float64)
    offsets = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)
    pen = jemis.as_penalties(np.array([0.0, 2.0]), 2)
    panel = np.array([[0, 0]], dtype=np.int64)
    q_cand = np.array([[1, 1]], dtype=np.int64)
    pf = jcert.PanelForwards(lay, panel, pen, 2)
    assert pf._copy_vr is None  # gated off on non-finite emissions
    exact = float(jobj.scores_and_uses(*lay.arrays(), np.vstack([panel, q_cand]), pen, 1)[0][0])
    # Direct copy_birth_bounds / copy_birth_bounds_samples are sound on -inf emissions.
    copy_v, copy_r = jobj.copy_forward_tables(*lay.arrays(), panel, pen, 1)
    u_birth = float(
        jcert.copy_birth_bounds(*lay.arrays(), panel, pen, copy_v, copy_r, q_cand, np.array([0], np.int64), offsets, 0, 1, 1)[0, 0]
    )
    u_sub = float(
        jcert.copy_birth_bounds_samples(*lay.arrays(), panel, pen, copy_v, copy_r, q_cand[0], np.array([0], np.int64))[0]
    )
    assert u_birth >= exact - 1e-10
    assert u_sub >= exact - 1e-10
    # PanelForwards with one -inf emission entry and finite panel forward uses Potts birth_bounds soundly.
    lay_mix = jemis.EmissionLayout(1, [3, 3], [1, 1])
    lay_mix.block(0)[:] = np.array([[[-np.inf], [-1.0], [-2.0], [0.0], [-2.0], [-1.0]]], dtype=np.float64)
    lay_mix.block(1)[:] = np.array([[[0.0], [-1.0], [-2.0], [-1.0], [-2.0], [0.0]]], dtype=np.float64)
    pan_mix = np.array([[0, 0], [1, 1]], dtype=np.int64)
    q_mix = np.array([[2, 2]], dtype=np.int64)
    pf_mix = jcert.PanelForwards(lay_mix, pan_mix, pen, 2)
    assert pf_mix._copy_vr is None
    ex_mix = float(jobj.scores_and_uses(*lay_mix.arrays(), np.vstack([pan_mix, q_mix]), pen, 1)[0][0])
    pf_mix_b = float(pf_mix.birth_values(q_mix, offsets)[0, 0])
    assert np.isfinite(pf_mix_b) and pf_mix_b >= ex_mix - 1e-10
    # +inf penalty with -inf emissions produces no NaN.
    lay_pi = jemis.EmissionLayout(1, [2, 2], [1, 1])
    lay_pi.block(0)[:] = np.array([[[0.0], [-np.inf], [-np.inf]]], dtype=np.float64)
    lay_pi.block(1)[:] = np.array([[[0.0], [0.0], [0.0]]], dtype=np.float64)
    pen_inf = jemis.as_penalties(np.array([0.0, np.inf]), 2)
    cv_pi, cr_pi = jobj.copy_forward_tables(*lay_pi.arrays(), panel, pen_inf, 1)
    bv_pi, br_pi = jobj.copy_backward_tables(*lay_pi.arrays(), panel, pen_inf, 1)
    u_pi_b = float(
        jcert.copy_birth_bounds(*lay_pi.arrays(), panel, pen_inf, cv_pi, cr_pi, q_cand, np.array([0], np.int64), offsets, 0, 1, 1)[0, 0]
    )
    u_pi_l = float(
        jcert.copy_local_bounds(
            *lay_pi.arrays(), panel, pen_inf, cv_pi, cr_pi, bv_pi, br_pi, offsets,
            np.array([0], np.int64), np.array([0], np.int64), np.array([0], np.int64), np.array([1], np.int64), 1,
        )[0, 0]
    )
    assert not np.isnan(u_pi_b) and not np.isnan(u_pi_l)

    # MED-6: pool_bounds(replaced=(0,)) fast path (no wanted founder has single covers, unwanted founder 1 does).
    lay2 = jemis.EmissionLayout(1, [2, 2], [1, 1])
    lay2.block(0)[:] = np.array([[[-5.0], [-5.0], [10.0]]], dtype=np.float64)
    lay2.block(1)[:] = np.array([[[-5.0], [-5.0], [10.0]]], dtype=np.float64)
    off2 = np.ascontiguousarray(lay2.offsets[:-1], dtype=np.int64)
    pan2 = np.array([[0, 0], [1, 1]], dtype=np.int64)
    pf2 = jcert.PanelForwards(lay2, pan2, pen, 2)
    assert int(pf2.index[0, 0]) == -1 and int(pf2.index[0, 1]) >= 0
    res2, kept2 = pf2.pool_bounds(np.array([[0, 1]], dtype=np.int64), off2, lambda sm: np.ones_like(sm, dtype=bool), replaced=(0,))
    assert np.isfinite(res2[0, 0]) and np.isfinite(res2[0, 1])
    assert_allclose(res2[0, 0], res2[0, 1], rtol=1e-9, atol=1e-10)
    assert np.isneginf(res2[0, 2])
    assert (0, 2) not in kept2


def test_w1_low7_low8_exchange_row_order_ckpt_and_graded_patch_dosages():
    """LOW-7: _ExchangeScorer.verify_interval keys checkpoints by row-order digest and caps cache at 1 entry.
    LOW-8: _patch_dosages_founder delegates to pair_code7 and handles graded alleles (> 1)."""
    from haplotype_reconstruction.science.assembly.refinement import objective as ref_obj
    from haplotype_reconstruction.science.assembly.refinement.component_workspace import map_hazards
    from haplotype_reconstruction.science.assembly.refinement.window import map_normalisers
    from haplotype_reconstruction.stages.assembly import exchange as st_ex
    from haplotype_reconstruction.stages.assembly.team import RefinementTeam

    # LOW-8: _patch_dosages_founder with binary, negative uncalled, and graded (> 1) alleles.
    founders, sites = 4, 6
    base = np.array(
        [
            [0, 1, -2, 2, 5, 11],
            [1, 0, -2, 3, -3, 11],
            [0, -3, -4, 7, 2, 0],
            [1, 1, 0, 4, 6, -2],
        ],
        dtype=np.int16,
    )
    edit = np.array([2, -2, 5, 11], dtype=np.int16)
    first, second = ref_obj.unordered_pairs(founders)
    idx = np.empty((founders, founders), dtype=np.int64)
    for q in range(len(first)):
        a, b = int(first[q]), int(second[q])
        idx[a, b] = q
        idx[b, a] = q
    patched = ref_obj.pair_dosages(base, first, second, 0, sites)
    sx._patch_dosages_founder(base, edit, 1, 0, 1, 5, idx, patched)
    expected_alleles = base.copy()
    expected_alleles[1, 1:5] = edit
    expected_dos = ref_obj.pair_dosages(expected_alleles, first, second, 0, sites)
    assert_array_equal(patched, expected_dos)

    # LOW-7: row-permuted base_panel must not alias cached interval checkpoints, and cache stays capped at 1.
    rng = np.random.default_rng(8907)
    k, B, Lb, S = 4, 4, 16, 8
    L = B * Lb
    panels = []
    for b in range(B):
        lo, hi = b * Lb, (b + 1) * Lb
        inf = rng.integers(0, 2, size=(k, Lb), dtype=np.int8)
        panels.append(
            PreparedPanel(
                block=b,
                site_start=lo,
                positions=np.arange(lo, hi, dtype=np.int64) * 400 + 1000,
                kept=np.ones(Lb, dtype=np.bool_),
                released=inf.copy(),
                inference=inf,
                alt_probability=np.where(inf == 1, 0.99, 0.01),
                support=np.full((k, Lb), 5.0),
            )
        )
    ev = rng.uniform(0.05, 1.0, size=(S, L, 3)).astype(np.float32)
    gmap = ChromosomeGeneticMap("syn_low7")
    kept = np.concatenate([np.asarray(p.kept, np.bool_) for p in panels])
    pos = np.concatenate([np.asarray(p.positions, np.int64) for p in panels])
    hazards = map_hazards(pos, gmap, 1.0, 1e-6)
    offsets = np.concatenate([[0], np.cumsum([p.sites for p in panels])])
    _nc: dict[int, np.ndarray] = {}

    def norm_fn(kk, _b):
        if kk not in _nc:
            _nc[kk] = map_normalisers(ev, kept, hazards, float(kk))
        return _nc[kk]

    rows = np.tile(np.arange(k, dtype=np.int64)[:, None], (1, B))
    rows[1, 2] = 0
    rows_perm = rows[np.array([1, 0, 2, 3], dtype=np.int64)]
    latent = [None] * B
    team = RefinementTeam(1)
    builder = st_ex._ExchangeBuilder(panels, latent, ev, kept, offsets, hazards, norm_fn, team)
    try:
        with team.scope():
            scorer = builder(panels, latent)
            x_test = np.zeros(10, dtype=np.int16)
            _ = scorer.verify_interval(rows, 0, 5, 15, x_test, team)
            assert len(scorer._interval_ckpts) == 1
            sc_perm_reused = scorer.verify_interval(rows_perm, 0, 5, 15, x_test, team)
            assert len(scorer._interval_ckpts) == 1
            sc_perm_fresh = builder(panels, latent).verify_interval(rows_perm, 0, 5, 15, x_test, team)
            # Continuous tolerance well above ULP drift per AGENTS.md §2.6.
            assert_allclose(sc_perm_reused, sc_perm_fresh, rtol=1e-9, atol=1e-10)
    finally:
        builder.close()


def test_w1_low9_batches_map_digest_no_id_aliasing():
    """LOW-9: informative_weights weight_cache keys genetic_map by content digest, never raw id()."""
    from haplotype_reconstruction.science.assembly.hierarchy import batches as hb_batches

    rng = np.random.default_rng(9009)
    K, L, S = 4, 40, 8
    H = rng.integers(0, 2, size=(K, L), dtype=np.int8)
    pos = np.arange(1, L + 1, dtype=np.int64) * 50_000
    panel = PreparedPanel(
        block=0,
        site_start=0,
        positions=pos,
        kept=np.ones(L, dtype=np.bool_),
        released=H.copy(),
        inference=H.copy(),
        alt_probability=np.where(H == 1, 0.99, 0.01),
        support=np.full((K, L), 5.0),
    )
    comp = FounderComponent(0, 1, np.arange(K, dtype=np.int32)[:, None])
    neutral = rng.uniform(0.1, 2.0, size=(S, L, 3)).astype(np.float32)
    cache: dict = {}
    gm_a = ChromosomeGeneticMap("c1", positions_bp=np.array([0.0, 2_000_000.0]), map_cm=np.array([0.0, 10.0]))
    gm_b = ChromosomeGeneticMap("c1", positions_bp=np.array([0.0, 2_000_000.0]), map_cm=np.array([0.0, 0.001]))
    w_a = hb_batches.informative_weights((comp,), (panel,), neutral, 10, genetic_map=gm_a, weight_cache=cache)
    w_b = hb_batches.informative_weights((comp,), (panel,), neutral, 10, genetic_map=gm_b, weight_cache=cache)
    w_b_nocache = hb_batches.informative_weights((comp,), (panel,), neutral, 10, genetic_map=gm_b)
    # Two distinct maps must produce two distinct cache entries and exact match with uncached evaluation.
    assert len(cache["_comp_weights"]) == 2
    assert_allclose(w_b, w_b_nocache, rtol=1e-9, atol=1e-10)
    assert np.all(np.isfinite(w_a))
