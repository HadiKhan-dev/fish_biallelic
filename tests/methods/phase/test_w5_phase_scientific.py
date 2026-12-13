"""Focused unit tests for Wave 5 phase scientific fixes (B-085/086/087/088/092/094/224/228/229/230)."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.phase import (
    AgreedRelease,
    PhaseRates,
    PhaseTransitions,
    SampleRelease,
)
from haplotype_reconstruction.core.kernels import declarations, install_signature_guard
from haplotype_reconstruction.science.phase import release as release_mod
from haplotype_reconstruction.science.phase import release_kernels as rkernels
from haplotype_reconstruction.science.phase import switch_refine as sr
from haplotype_reconstruction.science.phase.agreement import (
    agreed_bin_resets,
    edge_chains,
    unanchored_frame_bins,
)
from haplotype_reconstruction.science.phase.component import _component_copy_switch_rate
from haplotype_reconstruction.science.phase.parameters import (
    LABEL_SWITCH_MINIMUM,
    MEIOSIS_SWITCH_MINIMUM,
    PhaseParameters,
)
from haplotype_reconstruction.science.phase.release import (
    ReleaseInputs,
    label_pair_posterior,
    release_sample_with_refine,
    release_tables,
)
from haplotype_reconstruction.science.phase.switch_refine import (
    _EMPTY_F2,
    _EMPTY_F2_W,
    _EMPTY_F3_W,
    _EMPTY_F4_W,
    _EMPTY_I1_W,
    _EMPTY_I32_2_RO,
    _EMPTY_I32_RO,
    ParentHomologues,
    SwitchRefineContext,
    _extract_zone_child_factors,
    _interval_copy_reset,
    _resolve_copy_switch_rate,
    _site_copy_reset_vector,
    _site_em_tile_inplace,
    _site_recomb_vector,
    _site_zone_fb_gauge_onthefly,
    _site_zone_fb_gauge_onthefly_log,
    _step_lin_bwd_2d,
    _step_lin_fwd_2d,
    _step_log_bwd_2d,
    _step_log_fwd_2d,
    _temper_vector,
    _unlinked_parent_bin_marginals,
    _zone_gauge_boundaries,
    orient_zone_slice_from_posts,
    read_sharing_temper,
    refine_sample_posteriors,
)
from haplotype_reconstruction.science.phase.transmission_passages import transmission_breaks
from haplotype_reconstruction.science.shared.yield_loss import (
    _PROB_FLOOR,
    PhaseYieldContext,
    StateYieldTable,
    library_allele_balance,
    ordered_yield_gl_hoisted,
)
from tests.methods.phase import _fp_builders as fb


# ---------------------------------------------------------------------------- B-085: tempering uses max(bin_de, rs_t)
def test_b085_temper_vector_takes_maximum_of_bin_de_and_read_sharing():
    pos = np.arange(0, 100, 10, dtype=np.int64)
    gl = np.tile(np.array([1.0, 0.05, 1e-4], dtype=np.float32), (len(pos), 1))
    sb = np.zeros(len(pos), dtype=np.int64)

    # High read-sharing exceeds low bin_de=1.0 -> must take rs_t (> 2.0), never min!
    rs_only = read_sharing_temper(pos, gl, 5000.0, 5.0)
    assert float(rs_only.min()) > 2.0
    t_high_rs = _temper_vector(pos, gl, sb, np.array([1.0], dtype=np.float64), 5000.0)
    assert_allclose(t_high_rs, rs_only, rtol=1e-9, atol=1e-10)

    # High bin_de=6.0 exceeds zero read-sharing (carry_bp=0.0 -> rs_t=1.0) -> must take 6.0!
    t_high_bd = _temper_vector(pos, gl, sb, np.array([6.0], dtype=np.float64), 0.0)
    assert_allclose(t_high_bd, np.full(len(pos), 6.0), rtol=1e-9, atol=1e-10)

    # Absent carry_bp falls back directly to bin_de
    t_none = _temper_vector(pos, gl, sb, np.array([3.5], dtype=np.float64), None)
    assert_allclose(t_none, np.full(len(pos), 3.5), rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- B-086: framed unoriented breaks & chains
def test_b086_framed_unoriented_transition_breaks_and_unanchored_edge_chains():
    # Part A: Framed unlinked parent with 1 child, NO tie_bins, loses orientation at bin 3 and regains it at bin 5
    B, S, spb = 7, 3, 4
    L = B * spb
    site_bin = np.repeat(np.arange(B, dtype=np.int64), spb)
    alleles = np.zeros((S, L), dtype=np.int8)
    alleles[1, :] = 1
    alleles[2, :] = 1
    gl = np.tile(np.array([1e-4, 1.0, 1e-4], dtype=np.float32), (L, 1))
    par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    E = np.full((2, S, S, B), -40.0, dtype=np.float64)
    # Parent 0 carries {0, 1} across all bins; child 1 copies hom 0 and strongly identifies label 0 on bins 0..2 and 5..6,
    # while bins 3..4 are completely flat for child 1 and separated by reset=0.5 edges!
    E[0, 0, 1, :] = E[0, 1, 0, :] = 0.0
    E[1, 0, 2, :3] = E[1, 2, 0, :3] = 0.0
    E[1, :, :, 3:5] = 0.0
    E[1, 0, 2, 5:] = E[1, 2, 0, 5:] = 0.0
    # High copy-reset (0.9999) on edges 2 and 4 erases parent's own transition memory across bins 3..4 where child is
    # flat (so orientation drops to ~0.50 on bins 3..4), while tight child meiosis (theta=1e-4) keeps bins 5..6
    # confidently oriented (~0.9997 >= tau_s) relative to bins 0..2 -> transitions at BOTH 3 and 5!
    reset = np.array([0.005, 0.005, 0.9999, 0.005, 0.9999, 0.005], dtype=np.float64)
    theta = np.full(B - 1, 1e-4, dtype=np.float64)
    rates = PhaseRates(reset, theta, np.full(B - 1, 1e-5), np.full(B - 1, 0.02))
    model = fb.label_model(E, par, rates)
    model.X[0, 0], model.X[0, 1] = np.zeros(B, dtype=np.int64), np.ones(B, dtype=np.int64)
    model.V[1, 0] = np.zeros(B, dtype=np.int8)
    model.X[1, 0], model.X[1, 1] = np.zeros(B, dtype=np.int64), np.full(B, 2, dtype=np.int64)

    ctx = fb.release_context(site_bin, alleles, gl, epsilon=1e-4)
    rel, _ = release_sample_with_refine(model, 0, ctx, refine=None)
    # Bins 3..4 are unoriented despite tie_bins=() -> both transitions (3 and 5) MUST appear in set_breaks!
    assert 3 in rel.set_breaks
    assert 5 in rel.set_breaks

    # Part B: unanchored_frame_bins & edge_chains(unanchored=...)
    # Construct agreed sample 0 with: bin 0 phased het, bin 1 unphased het only, bin 2 hom only, bin 3 mixed
    calls = np.array(
        [
            [0, 1], [0, 1],  # bin 0: phased het
            [0, 1], [0, 1],  # bin 1: unphased het only -> UNANCHORED!
            [0, 0], [1, 1],  # bin 2: hom only -> NOT unanchored
            [0, 1], [0, 1],  # bin 3: 1 phased + 1 unphased het -> anchored
        ],
        dtype=np.int8,
    )
    undet = np.array([False, False, True, True, False, False, False, True], dtype=bool)
    sb_u = np.repeat(np.arange(4, dtype=np.int64), 2)
    agreed_0 = AgreedRelease(calls, undet, np.zeros(0, dtype=np.int64), None)
    u_mask = unanchored_frame_bins(agreed_0, sb_u, 4)
    assert_array_equal(u_mask, [False, True, False, False])

    # Build a 3-sample pedigree: 0 (unlinked) -> 1 (linked to 0) -> 2 (linked to 1)
    par3 = np.array([[-1, -1], [0, -1], [1, -1]], dtype=np.int64)
    E3 = np.zeros((3, 2, 2, 4), dtype=np.float64)
    rates3 = PhaseRates(np.full(3, 0.01), np.full(3, 0.01), np.full(3, 1e-5), np.full(3, 0.02))
    m3 = fb.label_model(E3, par3, rates3)
    m3.X[:, 0, :] = 0
    m3.X[:, 1, :] = 1
    m3.V[1, 0, :] = 0
    m3.V[2, 0, :] = 0
    chain_p = np.zeros((2, 2, 4), dtype=np.float64)
    chain_c = np.zeros((2, 2, 4), dtype=np.float64)
    chain_c[0, 0, :] = 0.99  # slot 0 copies parent hom 0 confidently
    chains = (chain_p, chain_c, chain_c)
    starts = tuple((np.zeros(4, dtype=bool), np.zeros(4, dtype=bool)) for _ in range(3))
    unanch = (u_mask, u_mask, np.zeros(4, dtype=bool))
    out_chains = edge_chains(
        m3, m3, chains, chains, rates3.theta_m, starts, 0.9, unanchored=unanch
    )
    src_01, _, rst_01 = out_chains[(0, 1, 0)]
    src_12, _, rst_12 = out_chains[(1, 2, 0)]
    # Edge (0 -> 1) has unlinked parent 0: bin 1 blocked (-1), reset at bin 1 AND bin 2!
    assert src_01[1] == -1
    assert rst_01[1] and rst_01[2]
    # Edge (1 -> 2) has linked parent 1 (anchored by its own parent): unaffected by unanchored!
    assert src_12[1] == 0
    assert not rst_12[1] and not rst_12[2]


# ---------------------------------------------------------------------------- B-087: exact child-frame ParentHomologues
def test_b087_exact_child_frame_parent_homologues_and_align_retired():
    assert not hasattr(sr, "align_parent_homologues")
    assert "align_parent_homologues" not in sr.__all__

    # Unlinked parent with G == 2: exact swap symmetry P(u, v, g=0) == P(v, u, g=1).
    # Child-frame Q[u, v] = P(u, v, 0) + P(v, u, 1) puts 0.8 on (0, 1) and 0.2 on (0, 2) -> hom0=[1,0,0], hom1=[0,0.8,0.2]!
    B, S = 3, 3
    NEG = sr.NEG
    alpha = np.full((B, S, S, 2), NEG, dtype=np.float64)
    beta = np.zeros((B, S, S, 2), dtype=np.float64)
    # Set equal log-weights for (0, 1, g=0) and (1, 0, g=1) at 0.4 each, and (0, 2, g=0) and (2, 0, g=1) at 0.1 each
    alpha[:, 0, 1, 0] = math.log(0.4)
    alpha[:, 1, 0, 1] = math.log(0.4)
    alpha[:, 0, 2, 0] = math.log(0.1)
    alpha[:, 2, 0, 1] = math.log(0.1)
    # Gauge-summed posterior loses homologue identity (50/50 symmetric between (0, 1) and (1, 0)):
    pb = rkernels.posterior_bins(alpha, beta)
    assert_allclose(pb[:, 0, 1], np.full(B, 0.4), rtol=1e-9, atol=1e-10)
    assert_allclose(pb[:, 1, 0], np.full(B, 0.4), rtol=1e-9, atol=1e-10)
    # Exact child-frame marginals recover exact hom0=[1.0, 0.0, 0.0] and hom1=[0.0, 0.8, 0.2]!
    h0, h1 = _unlinked_parent_bin_marginals(alpha, beta)
    # Float64 log-sum-exp tolerances well above ULP drift and far below probability scale.
    assert_allclose(h0, np.tile([1.0, 0.0, 0.0], (B, 1)), rtol=1e-9, atol=1e-10)
    assert_allclose(h1, np.tile([0.0, 0.8, 0.2], (B, 1)), rtol=1e-9, atol=1e-10)

    # Also verify refine_sample_posteriors site-level ParentHomologues on an unlinked G==2 parent
    # is independent of arbitrary MAP orientation in model.X!
    par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    E = np.full((2, S, S, B), -30.0, dtype=np.float64)
    E[0, 0, 1, :2] = E[0, 1, 0, :2] = 0.0
    E[0, 0, 2, 2] = E[0, 2, 0, 2] = 0.0
    E[1, 0, 2, :] = E[1, 2, 0, :] = 0.0  # child copies hom 0 -> identifies hom 0 == founder 0 across all bins!
    d_m = 0.01
    r_m = float(0.5 * (-np.expm1(-2.0 * d_m)))
    rates = PhaseRates(np.full(B - 1, r_m), np.full(B - 1, r_m), np.full(B - 1, 1e-5), np.full(B - 1, 0.02))
    model_a = fb.label_model(E, par, rates)
    model_a.X[0, 0], model_a.X[0, 1] = [0, 0, 0], [1, 1, 2]
    model_a.V[1, 0] = [0, 0, 0]
    model_a.X[1, 0], model_a.X[1, 1] = [0, 0, 0], [2, 2, 2]
    model_b = fb.label_model(E, par, rates)
    # Flip model_b's MAP X[0] on bin 1 without changing V[1] or child evidence:
    model_b.X[0, 0], model_b.X[0, 1] = [0, 1, 0], [1, 0, 2]
    model_b.V[1, 0] = [0, 0, 0]
    model_b.X[1, 0], model_b.X[1, 1] = [0, 0, 0], [2, 2, 2]

    site_bin = np.repeat(np.arange(B, dtype=np.int64), 2)
    alleles = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1]], dtype=np.int8)
    gl = np.tile(np.array([1e-3, 1.0, 1e-3], dtype=np.float32), (6, 1))
    flips = (np.zeros((S, 6)), np.full((2, 6), -1, dtype=np.int64), np.zeros((2, 6)))
    ref = SwitchRefineContext(
        site_pos=np.arange(1, 7, dtype=np.int64) * 5000,
        site_cum_morgans=np.linspace(0.0, 2.0 * d_m, 6),
        bin_distance_morgans=np.full(B - 1, d_m),
        protected=(),
        bin_first=np.array([0, 2, 4], dtype=np.int64),
        bin_last=np.array([2, 4, 6], dtype=np.int64),
        bin_de=np.ones(B, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        return_parent_state=True,
    )
    coh = np.full((6, 3), 1.0 / 3.0, dtype=np.float64)
    states = []
    for mdl in (model_a, model_b):
        t = release_tables(mdl, 0)
        a, b = rkernels.chain_messages(t.emissions, t.transition0, t.transition1, t.gauge_transition)
        pb_m = rkernels.posterior_bins(a, b)
        gp_m = label_pair_posterior(pb_m, t.labels0, t.labels1, S)
        _, _, pstate = refine_sample_posteriors(mdl, 0, t, a, b, pb_m, gp_m, flips, site_bin, alleles, gl, coh, 1e-4, 0.0, ref)
        states.append(pstate)
    # Child-frame bin & site homologue marginals are identical regardless of arbitrary MAP flip in model.X!
    assert_allclose(states[0].bin_hom0, states[1].bin_hom0, rtol=1e-9, atol=1e-10)
    assert_allclose(states[0].bin_hom1, states[1].bin_hom1, rtol=1e-9, atol=1e-10)
    assert states[0].bin_hom0[1, 0] > 0.99 and states[0].bin_hom1[1, 1] > 0.99
    assert set(states[0].site_hom) == set(states[1].site_hom)
    for b_idx in states[0].site_hom:
        assert_allclose(states[0].site_hom[b_idx][0], states[1].site_hom[b_idx][0], rtol=1e-9, atol=1e-10)
        assert_allclose(states[0].site_hom[b_idx][1], states[1].site_hom[b_idx][1], rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- B-088: separate r_meiosis vs rho_copy
def test_b088_separate_meiosis_and_copy_switch_rates_and_wiring():
    # 1. PhaseTransitions.switch_rate field & _component_copy_switch_rate resolution
    tr_explicit = PhaseTransitions(
        reset=np.array([0.05, 0.05]),
        destination=np.array([0.5, 0.5]),
        site_correlation=0.0,
        switch_rate=12.5,
    )
    assert tr_explicit.switch_rate == 12.5
    assert _component_copy_switch_rate(tr_explicit, np.array([0.01, 0.01])) == 12.5

    # Infer from reset & distance when switch_rate == 0.0
    dm = np.array([0.005, 0.01, 0.02], dtype=np.float64)
    true_rate = 8.0
    sw = -np.expm1(-true_rate * dm)
    tr_inferred = PhaseTransitions(reset=sw, destination=np.array([0.5, 0.5]), site_correlation=0.0)
    assert_allclose(_component_copy_switch_rate(tr_inferred, dm), true_rate, rtol=1e-9, atol=1e-10)

    # Fallback 1.0 when no valid positive edges exist
    tr_empty = PhaseTransitions(reset=np.array([]), destination=np.array([0.5, 0.5]), site_correlation=0.0)
    assert _component_copy_switch_rate(tr_empty, np.array([])) == 1.0

    # 2. _resolve_copy_switch_rate recovers rate from model.lmove when refine.copy_switch_rate is None
    rates = PhaseRates(sw, np.full(3, 0.01), np.full(3, 1e-5), np.full(3, 0.02))
    mdl = fb.label_model(np.zeros((1, 2, 2, 4)), [[-1, -1]], rates)
    ref_base = SwitchRefineContext(
        site_pos=np.array([1000, 2000, 3000, 4000], dtype=np.int64),
        site_cum_morgans=np.r_[0.0, np.cumsum(dm)],
        bin_distance_morgans=dm,
        protected=((1500, 2500),),
        bin_first=np.arange(4, dtype=np.int64),
        bin_last=np.arange(1, 5, dtype=np.int64),
        bin_de=np.ones(4, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
    )
    assert_allclose(_resolve_copy_switch_rate(mdl, ref_base), true_rate, rtol=1e-9, atol=1e-10)
    assert _resolve_copy_switch_rate(mdl, replace(ref_base, copy_switch_rate=20.0)) == 20.0

    # 3. Protected intervals force r_site == 0.5 (meiosis) while rho_site NEVER resets on protected!
    r_vec = _site_recomb_vector(ref_base.site_pos, ref_base.site_cum_morgans, ref_base.protected)
    rho_vec = _site_copy_reset_vector(ref_base.site_cum_morgans, true_rate)
    assert r_vec[1] == 0.5
    assert_allclose(rho_vec[1], _interval_copy_reset(dm[1], true_rate), rtol=1e-9, atol=1e-10)
    assert rho_vec[1] < 0.15
    assert _interval_copy_reset(0.0, true_rate) == LABEL_SWITCH_MINIMUM
    assert r_vec[0] >= MEIOSIS_SWITCH_MINIMUM

    # 4. Linear vs log transition kernels agree for distinct r_meiosis != rho_copy across all 4 (kind0, kind1)
    rng = np.random.default_rng(88)
    S = 4
    dest = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
    ldest = np.log(dest)
    r_meiosis, rho_copy, d_e = 0.015, 0.28, 0.015
    a_e, b_e = 0.003, 0.05
    # Verify kind=(0, 0) is strictly invariant to r_meiosis and depends ONLY on rho_copy!
    v_free = rng.normal(0.0, 1.0, size=(S, S))
    out_r1 = _step_log_fwd_2d(v_free, 0, 0, 0.001, rho_copy, d_e, 0.2, 0.0025, ldest)
    out_r2 = _step_log_fwd_2d(v_free, 0, 0, 0.5, rho_copy, d_e, 0.2, 0.0025, ldest)
    # Exact by construction: r_meiosis is unused in _step_log_fwd_2d when kind == (0, 0).
    assert_array_equal(out_r1, out_r2)
    out_rho2 = _step_log_fwd_2d(v_free, 0, 0, 0.001, 0.02, d_e, 0.2, 0.0025, ldest)
    assert not np.allclose(out_r1, out_rho2, atol=1e-3)

    for k0, k1 in ((0, 0), (1, 0), (0, 1), (1, 1)):
        n0 = S + 2 if k0 == 1 else S
        n1 = S + 2 if k1 == 1 else S
        log_in = rng.normal(0.0, 1.0, size=(n0, n1))
        lin_in = np.exp(log_in)
        tmp = np.empty((n0, n1), dtype=np.float64)
        out_lin = np.empty((n0, n1), dtype=np.float64)
        ca = np.empty(n1, dtype=np.float64)
        cb = np.empty(n1, dtype=np.float64)
        a_k, b_k = sr._failure_edge_params(d_e, 0.2, 0.0025)
        log_f = _step_log_fwd_2d(log_in, k0, k1, r_meiosis, rho_copy, d_e, 0.2, 0.0025, ldest)
        _step_lin_fwd_2d(lin_in, tmp, out_lin, ca, cb, k0, k1, r_meiosis, rho_copy, a_k, b_k, dest)
        assert_allclose(np.log(out_lin), log_f, rtol=1e-9, atol=1e-10)
        log_b = _step_log_bwd_2d(log_in, k0, k1, r_meiosis, rho_copy, d_e, 0.2, 0.0025, ldest)
        _step_lin_bwd_2d(lin_in, tmp, out_lin, ca, cb, k0, k1, r_meiosis, rho_copy, a_k, b_k, dest)
        assert_allclose(np.log(out_lin), log_b, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- B-094: soft parent marginals in site EM
def test_b094_soft_parent_marginals_match_exact_marginalization():
    S = 3
    # Founder 0 -> allele 0, Founder 1 -> allele 1, Founder 2 -> allele 0
    alleles = np.array([[0], [1], [0]], dtype=np.int8)
    flips = np.zeros((S, 1), dtype=np.float64)
    own_state = np.full((2, 1), -1, dtype=np.int64)
    own_flip = np.zeros((2, 1), dtype=np.float64)
    # Strong homozygous 0/0 read evidence
    gl = np.array([[1.0, 0.02, 1e-5]], dtype=np.float32)
    cohort = np.array([[0.25, 0.5, 0.25]], dtype=np.float64)
    temper = np.array([2.0], dtype=np.float64)
    eps_em = 0.01
    e_dep = 1.0 - math.sqrt(1.0 - eps_em)
    a_keep = 1.0 - e_dep
    # Soft parent marginals: parent 0 hom0 is 50/50 split between founder 0 (allele 0) and founder 1 (allele 1)!
    p0_h0 = np.array([[0.5, 0.5, 0.0]], dtype=np.float64)
    p0_h1 = np.array([[0.1, 0.7, 0.2]], dtype=np.float64)
    p1_h0 = np.array([[0.8, 0.2, 0.0]], dtype=np.float64)
    p1_h1 = np.array([[0.0, 0.3, 0.7]], dtype=np.float64)

    # First compute base free-slot S x S ratios from (kind0=0, kind1=0) at temper=1.0
    em_base = np.zeros((S, S), dtype=np.float64)
    rat = np.empty((S, S), dtype=np.float64)
    r0 = np.empty(S, dtype=np.float64)
    r1 = np.empty(S, dtype=np.float64)
    floc = np.empty(S, dtype=np.float64)
    flat_b = _site_em_tile_inplace(
        em_base, rat, r0, r1, np.int64(0), 0, 0,
        _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        alleles, flips, own_state, own_flip, gl, cohort, np.array([1.0]), a_keep, e_dep, 0.01, floc,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    assert not flat_b
    base_rat = np.exp(em_base)

    # Now test (1, 1) with soft marginals and temper=2.0 -> exact log(P0 @ R @ P1^T) / temper!
    em_11 = np.zeros((S + 2, S + 2), dtype=np.float64)
    flat_11 = _site_em_tile_inplace(
        em_11, rat, r0, r1, np.int64(0), 1, 1,
        p0_h0, p0_h1, p1_h0, p1_h1,
        alleles, flips, own_state, own_flip, gl, cohort, temper, a_keep, e_dep, 0.01, floc,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    assert not flat_11
    inv_t = 1.0 / 2.0
    # Copy-copy quadrant (0..1, 0..1)
    for i0, q0 in enumerate((p0_h0[0], p0_h1[0])):
        for i1, q1 in enumerate((p1_h0[0], p1_h1[0])):
            expected = math.log(float(q0 @ base_rat @ q1)) * inv_t
            # Exact algebra agreement within float64 rounding tolerance.
            assert_allclose(em_11[i0, i1], expected, rtol=1e-9, atol=1e-10)
    # Copy-free (0, 2+y) and free-copy (2+x, 0)
    assert_allclose(em_11[0, 2:], np.log(p0_h0[0] @ base_rat) * inv_t, rtol=1e-9, atol=1e-10)
    assert_allclose(em_11[2:, 1], np.log(base_rat @ p1_h1[0]) * inv_t, rtol=1e-9, atol=1e-10)
    # Verify soft marginalization differs sharply from hard argmax (where p0_h0=[0.5, 0.5, 0] would collapse to founder 0)!
    assert em_11[0, 2] < em_11[2, 2] - 0.25


# ---------------------------------------------------------------------------- B-092: FR10 yield in switch_refine & passages
def test_b092_yield_in_site_em_and_transmission_passages_and_swap_invariance():
    install_signature_guard()
    S = 2
    # Founder 0 carries REF (0) with yield=1.0; Founder 1 carries ALT (1) with depressed yield=0.05!
    alleles = np.array([[0], [1]], dtype=np.int8)
    flips = np.zeros((S, 1), dtype=np.float64)
    own_state = np.full((2, 1), -1, dtype=np.int64)
    own_flip = np.zeros((2, 1), dtype=np.float64)
    # Observed 37 REF, 3 ALT at err=0.005: unordered GL strongly favours hom 0/0 (+11.6 nats over het),
    # while FR10 ordered yield with rho=(1.0, 0.08) strongly favours het (0, 1) (+5.4 nats over hom 0/0)!
    err, het, inv = 0.005, 0.5, 0.0
    ref_c, alt_c = 37, 3
    b_alt, b_ref = library_allele_balance(err, het)
    log_e, log_1me = math.log(err), math.log1p(-err)
    g00, g01, _, g11 = ordered_yield_gl_hoisted(
        ref_c, alt_c, err, b_alt, b_ref, inv, 0.0,
        alt_c * log_e + ref_c * log_1me, ref_c * log_e + alt_c * log_1me, 0.0, 1.0, 1.0, 0.0, 0.0,
    )
    gl = np.array([[g00, g01, g11]], dtype=np.float32)
    cohort = np.array([[0.25, 0.5, 0.25]], dtype=np.float64)
    temper = np.array([1.0], dtype=np.float64)

    y_slot = np.array([0], dtype=np.int32)
    y_slot.setflags(write=False)
    y_rho = np.array([[1.0], [0.08]], dtype=np.float64)
    y_rho.setflags(write=False)
    y_counts = np.array([[ref_c, alt_c]], dtype=np.int32)
    y_counts.setflags(write=False)

    em_no = np.zeros((S, S), dtype=np.float64)
    em_y = np.zeros((S, S), dtype=np.float64)
    rat = np.empty((S, S), dtype=np.float64)
    r0 = np.empty(S, dtype=np.float64)
    r1 = np.empty(S, dtype=np.float64)
    floc = np.empty(S, dtype=np.float64)
    _site_em_tile_inplace(
        em_no, rat, r0, r1, np.int64(0), 0, 0,
        _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        alleles, flips, own_state, own_flip, gl, cohort, temper, 1.0, 0.0, 0.0, floc,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    _site_em_tile_inplace(
        em_y, rat, r0, r1, np.int64(0), 0, 0,
        _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        alleles, flips, own_state, own_flip, gl, cohort, temper, 1.0, 0.0, 0.0, floc,
        y_slot, y_rho, y_counts, err, log_e, log_1me, b_alt, b_ref, inv,
    )
    # Without yield, hom 0/0 dominates; with FR10 yield (rho_1=0.08), het (0, 1) flips decisively (+5.4 nats)!
    assert em_no[0, 0] > em_no[0, 1] + 5.0
    assert em_y[0, 1] > em_y[0, 0] + 5.0

    # Exact 0/1 REF/ALT swap invariance on _site_em_tile_inplace with active yield
    alleles_sw = (1 - alleles).astype(np.int8)
    gl_sw = np.ascontiguousarray(gl[:, ::-1])
    cohort_sw = np.ascontiguousarray(cohort[:, ::-1])
    y_counts_sw = np.ascontiguousarray(y_counts[:, ::-1])
    y_counts_sw.setflags(write=False)
    em_sw = np.zeros((S, S), dtype=np.float64)
    _site_em_tile_inplace(
        em_sw, rat, r0, r1, np.int64(0), 0, 0,
        _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        alleles_sw, flips, own_state, own_flip, gl_sw, cohort_sw, temper, 1.0, 0.0, 0.0, floc,
        y_slot, y_rho, y_counts_sw, err, log_e, log_1me, b_ref, b_alt, inv,
    )
    assert_allclose(em_sw, em_y, rtol=1e-9, atol=1e-10)

    # Also test transmission_breaks with active yield_ctx (triggers _bin_evidence_yield & verifies overload audit)
    B, S_t, spb = 4, 2, 2
    L_t = B * spb
    par_t = np.array([[-1, -1], [-1, -1], [0, 1]], dtype=np.int64)
    E_t = np.zeros((3, S_t, S_t, B), dtype=np.float64)
    rates_t = PhaseRates(np.full(B - 1, 0.01), np.full(B - 1, 0.01), np.full(B - 1, 1e-5), np.full(B - 1, 0.02))
    m_t = fb.label_model(E_t, par_t, rates_t)
    # Parents carry {0, 1}; child 2 has distinct anchors (0, 1) at bins 0 & 3 around equal bins 1..2 -> passage (0, 3)!
    m_t.X[0, 0], m_t.X[0, 1] = [0, 0, 0, 0], [1, 1, 1, 1]
    m_t.X[1, 0], m_t.X[1, 1] = [0, 0, 0, 0], [1, 1, 1, 1]
    m_t.V[2, 0] = [0, 0, 0, 0]
    m_t.V[2, 1] = [1, 0, 0, 1]
    m_t.X[2, 0] = [0, 0, 0, 0]
    m_t.X[2, 1] = [1, 0, 0, 1]
    sb_t = np.repeat(np.arange(B, dtype=np.int64), spb)
    al_t = np.zeros((S_t, L_t), dtype=np.int8)
    al_t[1, :] = 1
    gl_t = np.tile(np.array([g00, g01, g11], dtype=np.float32), (L_t, 1))
    ctx_t = fb.release_context(sb_t, al_t, gl_t, epsilon=1e-4)
    flips_t = (np.zeros((S_t, L_t)), np.full((2, L_t), -1, dtype=np.int64), np.zeros((2, L_t)))
    slots_t = np.arange(L_t, dtype=np.int32)
    rho_t = np.tile(np.array([[1.0], [0.08]], dtype=np.float64), (1, L_t))
    cnts_t = np.tile(np.array([[ref_c, alt_c]], dtype=np.int32), (3, L_t, 1))
    tbl_t = StateYieldTable(site_slot=slots_t, active_cols=np.arange(L_t, dtype=np.int64), state_rho=rho_t)
    yctx_act = PhaseYieldContext(
        table=tbl_t,
        counts_active=cnts_t,
        error=np.full(3, err, dtype=np.float64),
        het=np.full(3, het, dtype=np.float64),
        inverse=0.0,
        corrected=np.array([False, False, False], dtype=bool),
    )
    yctx_corr = replace(yctx_act, corrected=np.array([False, False, True], dtype=bool))
    br_none = transmission_breaks(m_t, 2, ctx_t, flips_t)
    br_corr = transmission_breaks(m_t, 2, replace(ctx_t, yield_ctx=yctx_corr), flips_t)
    br_y = transmission_breaks(m_t, 2, replace(ctx_t, yield_ctx=yctx_act), flips_t)
    # QC-A corrected bypass matches yield_ctx=None identically
    assert br_corr == br_none
    assert isinstance(br_y, tuple)

    # Verify transmission_passages kernel overloads have zero undeclared signatures
    for decl in declarations():
        if decl.module == "haplotype_reconstruction.science.phase.transmission_passages":
            undeclared = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert not undeclared, f"{decl.function} compiled undeclared overloads: {undeclared}"


# ---------------------------------------------------------------------------- B-224: symmetric strongest-anchor partition
def test_b224_partition_strongest_anchor_is_reversal_symmetric():
    # Gauge sample (no parents, no children) with 6 bins: bin 4 is the clearest het anchor, bin 1 is weaker het,
    # bin 3 has a sharp reset=0.5 break between {0, 1} and {0, 2}.
    B, S, spb = 6, 3, 4
    L = B * spb
    site_bin = np.repeat(np.arange(B, dtype=np.int64), spb)
    alleles = np.zeros((S, L), dtype=np.int8)
    alleles[1, :] = 1
    alleles[2, :] = 1
    # Make bin 1 have only 1 het site and bin 4 have all 4 het sites so bin 4 is strictly stronger!
    gl = np.tile(np.array([1.0, 1e-4, 1e-4], dtype=np.float32), (L, 1))
    gl[4] = np.array([1e-4, 1.0, 1e-4], dtype=np.float32)  # 1 het in bin 1
    gl[8:12] = np.array([1e-4, 1.0, 1e-4], dtype=np.float32)  # 4 hets in bin 2
    gl[16:20] = np.array([1e-4, 1.0, 1e-4], dtype=np.float32)  # 4 hets in bin 4
    gl[20:24] = np.array([1e-4, 1.0, 1e-4], dtype=np.float32)  # 4 hets in bin 5

    E = np.full((1, S, S, B), -30.0, dtype=np.float64)
    E[0, 0, 1, :3] = E[0, 1, 0, :3] = 0.0
    E[0, 0, 2, 3:] = E[0, 2, 0, 3:] = 0.0
    reset = np.array([0.005, 0.005, 0.5, 0.005, 0.005], dtype=np.float64)
    rates = PhaseRates(reset, reset.copy(), np.full(B - 1, 1e-5), np.full(B - 1, 0.02))

    # Forward chromosome (reverse=False)
    m_fwd = fb.label_model(E, [[-1, -1]], rates, reverse=False)
    m_fwd.X[0, 0] = [0, 0, 0, 0, 0, 0]
    m_fwd.X[0, 1] = [1, 1, 1, 2, 2, 2]
    ctx_fwd = fb.release_context(site_bin, alleles, gl, epsilon=1e-4)
    rel_fwd, _ = release_sample_with_refine(m_fwd, 0, ctx_fwd, refine=None)

    # Mirror-reversed chromosome (reverse=True)
    E_rev = np.ascontiguousarray(E[:, :, :, ::-1])
    rates_rev = PhaseRates(reset[::-1].copy(), reset[::-1].copy(), np.full(B - 1, 1e-5), np.full(B - 1, 0.02))
    m_rev = fb.label_model(E_rev, [[-1, -1]], rates_rev, reverse=True)
    m_rev.X[0, 0] = m_fwd.X[0, 0, ::-1]
    m_rev.X[0, 1] = m_fwd.X[0, 1, ::-1]
    site_bin_rev = (B - 1) - site_bin[::-1]
    ctx_rev = fb.release_context(site_bin_rev, np.ascontiguousarray(alleles[:, ::-1]), np.ascontiguousarray(gl[::-1]), epsilon=1e-4)
    rel_rev, _ = release_sample_with_refine(m_rev, 0, ctx_rev, refine=None)

    # Set breaks mirror cleanly: break b in forward <-> break B - b in reversed!
    expected_rev_breaks = tuple(sorted(B - b for b in rel_fwd.set_breaks))
    assert rel_rev.set_breaks == expected_rev_breaks
    # Phased/unphased undetermined mask mirrors cleanly across the entire chromosome!
    assert_array_equal(rel_rev.undetermined[::-1], rel_fwd.undetermined)


# ---------------------------------------------------------------------------- B-228: symmetric breaks & agreed_bin_resets
def test_b228_symmetric_transmission_breaks_and_agreed_bin_resets():
    # Part A: transmission_breaks returns BOTH left + 1 AND right for a tied uncertain passage (symmetric & asymmetric)
    S, spb = 2, 2
    par = np.array([[-1, -1], [-1, -1], [0, 1]], dtype=np.int64)

    def _run_tb(B_len: int, v1_fwd: list[int], theta_fwd: list[float], rev: bool):
        L_len = B_len * spb
        E = np.zeros((3, S, S, B_len), dtype=np.float64)
        theta_arr = np.array(theta_fwd, dtype=np.float64)
        if rev:
            theta_arr = theta_arr[::-1].copy()
        rates = PhaseRates(np.full(B_len - 1, 0.01), theta_arr, np.full(B_len - 1, 1e-5), np.full(B_len - 1, 0.02))
        m = fb.label_model(E, par, rates, reverse=rev)
        m.X[0, 0], m.X[0, 1] = np.zeros(B_len, dtype=np.int64), np.ones(B_len, dtype=np.int64)
        m.X[1, 0], m.X[1, 1] = np.zeros(B_len, dtype=np.int64), np.ones(B_len, dtype=np.int64)
        v0 = np.zeros(B_len, dtype=np.int8)
        v1 = np.array(v1_fwd, dtype=np.int8)
        if rev:
            v0, v1 = v0[::-1], v1[::-1]
        m.V[2, 0], m.V[2, 1] = v0, v1
        m.X[2, 0], m.X[2, 1] = v0.astype(np.int64), v1.astype(np.int64)
        sb = np.repeat(np.arange(B_len, dtype=np.int64), spb)
        al = np.zeros((S, L_len), dtype=np.int8)
        al[1, :] = 1
        # Flat GLs everywhere -> odds = 0.0 < threshold -> passage (left, right) breaks at BOTH left+1 and right!
        gl = np.ones((L_len, 3), dtype=np.float32)
        ctx = fb.release_context(sb, al, gl, epsilon=1e-4)
        flips = (np.zeros((S, L_len)), np.full((2, L_len), -1, dtype=np.int64), np.zeros((2, L_len)))
        return transmission_breaks(m, 2, ctx, flips)

    # Symmetric case: B = 6, passage (1, 4) -> breaks (2, 4), mirror maps {2, 4} -> {6-4, 6-2} = {2, 4}
    br_f = _run_tb(6, [1, 1, 0, 0, 1, 1], [0.01, 0.01, 0.5, 0.01, 0.01], False)
    br_r = _run_tb(6, [1, 1, 0, 0, 1, 1], [0.01, 0.01, 0.5, 0.01, 0.01], True)
    assert br_f == (2, 4)
    assert br_r == tuple(sorted(6 - b for b in br_f))

    # Asymmetric case: B = 7, passage (1, 4) -> breaks (2, 4); reversed passage is (2, 5) -> breaks (3, 5) = (7-4, 7-2)
    br_af = _run_tb(7, [1, 1, 0, 0, 1, 1, 1], [0.01, 0.01, 0.5, 0.01, 0.01, 0.01], False)
    br_ar = _run_tb(7, [1, 1, 0, 0, 1, 1, 1], [0.01, 0.01, 0.5, 0.01, 0.01, 0.01], True)
    assert br_af == (2, 4)
    assert br_ar == (3, 5)
    assert br_ar == tuple(sorted(7 - b for b in br_af))

    # Part B: agreed_bin_resets symmetry under chromosome reversal for set_breaks, same-bin flip, and cross-bin flip
    B2 = 7
    sb2 = np.repeat(np.arange(B2, dtype=np.int64), 2)
    # Construct two releases with:
    # - set_break at bin 1 in first
    # - same-bin flip at bin 3 (site 6 is 0|1 vs 0|1, site 7 is 0|1 vs 1|0)
    # - cross-bin flip between bin 4 (site 8: same) and bin 6 (site 12: flipped; bin 5 homozygous)
    c1 = np.array(
        [
            [0, 1], [0, 0],  # bin 0
            [0, 1], [0, 0],  # bin 1 (set_break at 1)
            [0, 0], [0, 0],  # bin 2
            [0, 1], [0, 1],  # bin 3 (same-bin flip)
            [0, 1], [0, 0],  # bin 4
            [0, 0], [0, 0],  # bin 5 (no het)
            [0, 1], [0, 0],  # bin 6 (flipped vs bin 4)
        ],
        dtype=np.int8,
    )
    c2 = c1.copy()
    c2[7] = [1, 0]   # same-bin flip at bin 3
    c2[12] = [1, 0]  # cross-bin flip between bin 4 and bin 6
    u_zero = np.zeros(len(sb2), dtype=bool)
    r1 = SampleRelease(c1, u_zero, (1,), None, None)
    r2 = SampleRelease(c2, u_zero, (), None, None)
    ag = AgreedRelease(c1, u_zero, np.zeros(0, dtype=np.int64), None)
    rst, blk = agreed_bin_resets(r1, r2, ag, sb2, B2)
    assert rst[1] and not blk[1]
    assert blk[3] and rst[3] and rst[4]
    assert rst[5] and rst[6]

    # Reverse chromosome and verify exact mirror symmetry:
    # Edge reset[b] (between b-1 and b) mirrors to reset[B2 - b]; blocked[b] mirrors to blocked[B2 - 1 - b]!
    sb2_rev = (B2 - 1) - sb2[::-1]
    r1_rev = SampleRelease(c1[::-1].copy(), u_zero, (B2 - 1,), None, None)
    r2_rev = SampleRelease(c2[::-1].copy(), u_zero, (), None, None)
    ag_rev = AgreedRelease(c1[::-1].copy(), u_zero, np.zeros(0, dtype=np.int64), None)
    rst_r, blk_r = agreed_bin_resets(r1_rev, r2_rev, ag_rev, sb2_rev, B2)
    assert_array_equal(blk_r, blk[::-1])
    assert_array_equal(rst_r[1:], rst[1:][::-1])


# ---------------------------------------------------------------------------- B-229: symmetric outward expansion
def test_b229_orient_zone_slice_symmetric_multibin_expansion():
    B, S = 7, 3
    posts = np.zeros((B, S, S), dtype=np.float64)
    posts[0, 1, 0] = 1.0  # opposite orientation further away (d=3 from bin 3)
    posts[1, 0, 1] = 1.0  # d=2 from bin 3
    posts[2, 0, 0] = 1.0  # hom
    posts[3, 0, 0] = 1.0  # hom (target bin!)
    posts[4, 0, 0] = 1.0  # hom
    posts[5, 0, 1] = 1.0  # d=2 from bin 3
    posts[6, 1, 0] = 1.0  # opposite orientation further away (d=3 from bin 3)

    z_gp = np.zeros((B, S, S), dtype=np.float64)
    z_gp[:, 0, 1] = 0.5
    z_gp[:, 1, 0] = 0.5
    sb = np.arange(B, dtype=np.int64)

    out_fwd = orient_zone_slice_from_posts(z_gp, posts, sb, ())
    # Bin 3 finds {0, 1} at distance d=2 (posts[1] + posts[5] -> (0, 1)), NOT d=3!
    assert_allclose(out_fwd[3, 0, 1], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(out_fwd[3, 1, 0], 0.0, rtol=1e-9, atol=1e-10)

    # Exact reversal symmetry with asymmetric breaks
    breaks = (2,)
    out_b = orient_zone_slice_from_posts(z_gp, posts, sb, breaks)
    # Break at 2 blocks bin 3 from reaching bin 1 (and bin 0), so it reaches bin 5 at d=2 -> (0, 1)!
    assert_allclose(out_b[3, 0, 1], 1.0, rtol=1e-9, atol=1e-10)
    # Break at (2, 5) isolates [2, 5) with NO {0, 1} anywhere -> honest 50/50!
    out_iso = orient_zone_slice_from_posts(z_gp, posts, sb, (2, 5))
    assert_allclose(out_iso[3, 0, 1], 0.5, rtol=1e-9, atol=1e-10)
    assert_allclose(out_iso[3, 1, 0], 0.5, rtol=1e-9, atol=1e-10)

    # Full chromosome reversal invariance
    posts_asym = posts.copy()
    posts_asym[1, 0, 1] = 0.7
    posts_asym[1, 1, 0] = 0.3
    out_f = orient_zone_slice_from_posts(z_gp, posts_asym, sb, (2,))
    out_r = orient_zone_slice_from_posts(
        np.ascontiguousarray(z_gp[::-1]), np.ascontiguousarray(posts_asym[::-1]), sb, (B - 2,)
    )
    assert_allclose(out_r[::-1], out_f, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- B-230: descendant emissions & tg inside zone
def test_b230_descendant_emissions_and_gauge_transitions_inside_zone():
    # 4-bin unlinked parent (G == 2) with STRONG child emissions INSIDE bins 1 and 2 AND gauge transition between 1 and 2!
    B, S = 4, 3
    r_edge = 0.05
    d_m = float(-0.5 * np.log(1.0 - 2.0 * r_edge))
    par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    E = np.full((2, S, S, B), -25.0, dtype=np.float64)
    # Parent 0 own emissions: anchor at bin 0 and bin 3; bins 1 & 2 completely flat!
    E[0, 0, 1, 0] = E[0, 1, 0, 0] = 0.0
    E[0, :, :, 1:3] = 0.0
    E[0, 0, 2, 3] = E[0, 2, 0, 3] = 0.0
    # Child 1 has STRONG emission INSIDE bins 1 and 2 favouring label 0 on hom 0 (at bin 1) and label 1 on hom 1 (at bin 2)!
    E[1, 0, 2, 0] = E[1, 2, 0, 0] = 0.0
    E[1, 0, 2, 1] = E[1, 2, 0, 1] = 0.0
    E[1, 1, 2, 1] = E[1, 2, 1, 1] = -8.0
    E[1, 1, 2, 2] = E[1, 2, 1, 2] = 0.0
    E[1, 0, 2, 2] = E[1, 2, 0, 2] = -8.0
    E[1, 0, 2, 3] = E[1, 2, 0, 3] = 0.0
    dest = np.array([0.45, 0.35, 0.20], dtype=np.float64)
    rates = PhaseRates(
        np.full(B - 1, r_edge), np.full(B - 1, r_edge),
        np.full(B - 1, 1e-5), np.full(B - 1, 0.02),
        destination=dest,
    )
    model = fb.label_model(E, par, rates)
    model.X[0, 0], model.X[0, 1] = [0, 0, 0, 0], [1, 1, 2, 2]
    # Child switches V from 0 to 1 between bin 1 and bin 2 -> non-trivial TG[2]!
    model.V[1, 0] = [0, 0, 1, 0]
    model.X[1, 0], model.X[1, 1] = [0, 0, 1, 0], [2, 2, 2, 2]

    tables = release_tables(model, 0)
    assert tables.emissions.shape[3] == 2
    alpha, beta = rkernels.chain_messages(tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition)
    fb_post = rkernels.posterior_bins(alpha, beta)

    site_pos = np.arange(1, B + 1, dtype=np.int64) * 10_000
    site_cum = np.arange(B, dtype=np.float64) * d_m
    refine = SwitchRefineContext(
        site_pos=site_pos,
        site_cum_morgans=site_cum,
        bin_distance_morgans=np.full(B - 1, d_m),
        protected=(),
        bin_first=np.arange(B, dtype=np.int64),
        bin_last=np.arange(1, B + 1, dtype=np.int64),
        bin_de=np.ones(B, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        bin_centers=site_pos.astype(np.float64),
    )
    ldest = np.ascontiguousarray(model.ldest, dtype=np.float64)
    copy_rate = _resolve_copy_switch_rate(model, refine)
    # Run site-zone FB over multi-bin interior zone [1, 2] with flat own GLs!
    init_g, end_g = _zone_gauge_boundaries(
        1, 2, 1, 3, B, B, alpha, beta, tables.emissions, tables.gauge_transition,
        tables.labels0, tables.labels1, 0, 0, S, refine,
        float(model.config.failure_rate), float(model.config.failure_length), ldest,
        copy_rate=copy_rate,
    )
    child_em, sb_loc, tg_site = _extract_zone_child_factors(
        model, 0, tables, 1, 2, 1, 3, np.arange(B, dtype=np.int64), refine.bin_first, refine.bin_last, None
    )
    r_z = np.array([r_edge], dtype=np.float64)
    d_z = np.array([d_m], dtype=np.float64)
    al_z = np.zeros((S, 2), dtype=np.int8)
    fl_z = np.zeros((S, 2), dtype=np.float64)
    os_z = np.full((2, 2), -1, dtype=np.int64)
    of_z = np.zeros((2, 2), dtype=np.float64)
    gl_z = np.ones((2, 3), dtype=np.float32)  # flat own GL -> LOSO posterior includes child_em and matches fb_post!
    coh_z = np.full((2, 3), 1.0 / 3.0, dtype=np.float64)
    tmp_z = np.ones(2, dtype=np.float64)

    post_lin, lz_lin = _site_zone_fb_gauge_onthefly(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_z, fl_z, os_z, of_z, gl_z, coh_z, tmp_z, 0.0, 0.0,
        init_g, end_g, r_z, r_z, d_z, float(model.config.failure_rate), float(model.config.failure_length), ldest,
        child_em, sb_loc, tg_site,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    post_log, lz_log = _site_zone_fb_gauge_onthefly_log(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_z, fl_z, os_z, of_z, gl_z, coh_z, tmp_z, 0.0, 0.0,
        init_g, end_g, r_z, r_z, d_z, float(model.config.failure_rate), float(model.config.failure_length), ldest,
        child_em, sb_loc, tg_site,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    # Exact match between linear, log-space, and bin-level forward_backward across BOTH bins 1 and 2!
    assert_allclose(post_lin, post_log, rtol=1e-9, atol=1e-10)
    assert_allclose(lz_lin, lz_log, rtol=1e-9, atol=1e-10)
    assert_allclose(post_lin.sum(axis=3), fb_post[1:3], rtol=1e-9, atol=1e-10)
    # Verify child_em actually drove the posterior (without child_em, bin 1 and bin 2 would differ sharply!)
    post_no_child, _ = _site_zone_fb_gauge_onthefly(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_z, fl_z, os_z, of_z, gl_z, coh_z, tmp_z, 0.0, 0.0,
        init_g, end_g, r_z, r_z, d_z, float(model.config.failure_rate), float(model.config.failure_length), ldest,
        _EMPTY_F4_W, _EMPTY_I1_W, tg_site,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    assert np.max(np.abs(post_lin.sum(axis=3) - post_no_child.sum(axis=3))) > 0.1

    # Multi-checkpoint (W = 140 > _CHECKPOINT_STRIDE=128) parity between linear and log-space with G==2 + child_em + tg!
    W_big = 140
    rng = np.random.default_rng(230)
    sb_big = np.repeat(np.array([0, 1], dtype=np.int64), W_big // 2)
    tg_big = np.full((W_big - 1, 2, 2), sr.NEG, dtype=np.float64)
    tg_big[:, 0, 0] = 0.0
    tg_big[:, 1, 1] = 0.0
    tg_big[W_big // 2 - 1] = tables.gauge_transition[2]
    al_big = rng.integers(0, 2, size=(S, W_big), dtype=np.int8)
    gl_big = rng.uniform(0.05, 1.0, size=(W_big, 3)).astype(np.float32)
    # Include dead gauge 1 at site 0 (lo_b == 0 behaviour) waking up at midpoint tg_big!
    init_dead1 = init_g.copy()
    init_dead1[:, :, 1] = sr.NEG
    p_lin_b, lz_lin_b = _site_zone_fb_gauge_onthefly(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_big, np.zeros((S, W_big)), np.full((2, W_big), -1, dtype=np.int64), np.zeros((2, W_big)),
        gl_big, np.full((W_big, 3), 1.0 / 3.0), np.ones(W_big), 0.01, 0.01,
        init_dead1, end_g, np.full(W_big - 1, 0.002), np.full(W_big - 1, 0.005), np.full(W_big - 1, 0.002),
        0.2, 0.0025, ldest, child_em / 70.0, sb_big, tg_big,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    p_log_b, lz_log_b = _site_zone_fb_gauge_onthefly_log(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_big, np.zeros((S, W_big)), np.full((2, W_big), -1, dtype=np.int64), np.zeros((2, W_big)),
        gl_big, np.full((W_big, 3), 1.0 / 3.0), np.ones(W_big), 0.01, 0.01,
        init_dead1, end_g, np.full(W_big - 1, 0.002), np.full(W_big - 1, 0.005), np.full(W_big - 1, 0.002),
        0.2, 0.0025, ldest, child_em / 70.0, sb_big, tg_big,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    assert_allclose(p_lin_b, p_log_b, rtol=1e-9, atol=1e-10)
    assert_allclose(lz_lin_b, lz_log_b, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- SF-1: G==2 with empty tg_site parity
def test_sf1_gauge_empty_tg_site_preserves_both_sectors_and_linear_log_parity():
    S = 3
    dest = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    ldest = np.log(dest)
    tg_empty = np.empty((0, 2, 2), dtype=np.float64)

    for W in (8, 140):  # single-chunk (W <= 128) and multi-checkpoint (W > 128)
        rng = np.random.default_rng(501 + W)
        al = rng.integers(0, 2, size=(S, W), dtype=np.int8)
        gl = rng.uniform(0.05, 1.0, size=(W, 3)).astype(np.float32)
        fl = np.zeros((S, W), dtype=np.float64)
        os_z = np.full((2, W), -1, dtype=np.int64)
        of_z = np.zeros((2, W), dtype=np.float64)
        coh = np.full((W, 3), 1.0 / 3.0, dtype=np.float64)
        tmp = np.ones(W, dtype=np.float64)
        r_z = np.full(W - 1, 0.004, dtype=np.float64)
        rho_z = np.full(W - 1, 0.01, dtype=np.float64)
        d_z = np.full(W - 1, 0.004, dtype=np.float64)

        tg_ident = np.full((W - 1, 2, 2), sr.NEG, dtype=np.float64)
        tg_ident[:, 0, 0] = 0.0
        tg_ident[:, 1, 1] = 0.0

        # Distinct asymmetric boundaries across sectors g = 0 and g = 1
        init_both = rng.normal(0.0, 1.0, size=(S, S, 2))
        end_both = rng.normal(0.0, 1.0, size=(S, S, 2))
        init_dead0 = init_both.copy()
        end_dead0 = end_both.copy()
        init_dead0[:, :, 0] = sr.NEG
        end_dead0[:, :, 0] = sr.NEG

        for init_g, end_g in ((init_both, end_both), (init_dead0, end_dead0)):
            p_lin, lz_lin = _site_zone_fb_gauge_onthefly(
                0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
                al, fl, os_z, of_z, gl, coh, tmp, 0.01, 0.01,
                init_g, end_g, r_z, rho_z, d_z, 0.2, 0.0025, ldest,
                _EMPTY_F4_W, _EMPTY_I1_W, tg_empty,
                _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
            )
            p_log, lz_log = _site_zone_fb_gauge_onthefly_log(
                0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
                al, fl, os_z, of_z, gl, coh, tmp, 0.01, 0.01,
                init_g, end_g, r_z, rho_z, d_z, 0.2, 0.0025, ldest,
                _EMPTY_F4_W, _EMPTY_I1_W, tg_empty,
                _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
            )
            p_ref, lz_ref = _site_zone_fb_gauge_onthefly_log(
                0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
                al, fl, os_z, of_z, gl, coh, tmp, 0.01, 0.01,
                init_g, end_g, r_z, rho_z, d_z, 0.2, 0.0025, ldest,
                _EMPTY_F4_W, _EMPTY_I1_W, tg_ident,
                _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
            )
            # Linear vs log and empty-tg vs explicit-identity-tg agree well above ULP drift and far below probability scale.
            assert_allclose(p_lin, p_log, rtol=1e-9, atol=1e-10)
            assert_allclose(lz_lin, lz_log, rtol=1e-9, atol=1e-10)
            assert_allclose(p_lin, p_ref, rtol=1e-9, atol=1e-10)
            assert_allclose(lz_lin, lz_ref, rtol=1e-9, atol=1e-10)
            assert float(p_lin[:, :, :, 1].sum()) > 0.1


# ---------------------------------------------------------------------------- SF-2 & NIT-1: clamped y_err & nonfinite carry_bp
def test_sf2_yield_error_clamping_and_nit1_read_sharing_temper_nonfinite():
    # Part A (SF-2): yield_ctx.error == 0.0 (and 1.0) clamps once to [_PROB_FLOOR, 1 - _PROB_FLOOR] uniformly
    B, S, spb = 3, 2, 2
    L = B * spb
    par = np.array([[-1, -1], [-1, -1], [0, 1]], dtype=np.int64)
    E = np.full((3, S, S, B), -20.0, dtype=np.float64)
    E[0, 0, 1, :2] = E[0, 1, 0, :2] = 0.0
    E[0, 0, 0, 2] = 0.0  # triggers switch zone on unlinked sample 0
    E[1, 0, 1, :] = E[1, 1, 0, :] = 0.0
    E[2, 0, 1, :2] = E[2, 1, 0, :2] = 0.0
    E[2, 0, 0, 2] = 0.0  # triggers switch zone on linked sample 2
    d_m = 0.01
    r_m = float(0.5 * (-np.expm1(-2.0 * d_m)))
    rates = PhaseRates(np.full(B - 1, r_m), np.full(B - 1, r_m), np.full(B - 1, 1e-5), np.full(B - 1, 0.02))
    model = fb.label_model(E, par, rates)
    model.X[0, 0], model.X[0, 1] = [0, 0, 0], [1, 1, 0]
    model.X[1, 0], model.X[1, 1] = [0, 0, 0], [1, 1, 1]
    model.V[2, 0], model.V[2, 1] = [0, 0, 0], [1, 1, 0]
    model.X[2, 0], model.X[2, 1] = [0, 0, 0], [1, 1, 0]

    sb = np.repeat(np.arange(B, dtype=np.int64), spb)
    alleles = np.zeros((S, L), dtype=np.int8)
    alleles[1, :] = 1
    gl = np.tile(np.array([0.8, 0.19, 0.01], dtype=np.float32), (L, 1))
    coh = np.full((L, 3), 1.0 / 3.0, dtype=np.float64)
    flips = (np.zeros((S, L)), np.full((2, L), -1, dtype=np.int64), np.zeros((2, L)))
    tbl = StateYieldTable(
        site_slot=np.arange(L, dtype=np.int32),
        active_cols=np.arange(L, dtype=np.int64),
        state_rho=np.tile(np.array([[1.0], [0.08]], dtype=np.float64), (1, L)),
    )
    cnts = np.tile(np.array([[20, 4]], dtype=np.int32), (3, L, 1))
    base_ref = SwitchRefineContext(
        site_pos=np.arange(1, L + 1, dtype=np.int64) * 5000,
        site_cum_morgans=np.linspace(0.0, 2.0 * d_m, L),
        bin_distance_morgans=np.full(B - 1, d_m),
        protected=(),
        bin_first=np.arange(0, L, spb, dtype=np.int64),
        bin_last=np.arange(spb, L + 1, spb, dtype=np.int64),
        bin_de=np.ones(B, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        return_parent_state=True,
    )

    def _run_with_err(err_val: float):
        yctx = PhaseYieldContext(
            table=tbl,
            counts_active=cnts,
            error=np.full(3, err_val, dtype=np.float64),
            het=np.full(3, 0.35, dtype=np.float64),
            inverse=0.0,
            corrected=np.zeros(3, dtype=bool),
        )
        pstates = []
        zones_out = {}
        for idx in (0, 1, 2):
            t = release_tables(model, idx)
            a, b = rkernels.chain_messages(t.emissions, t.transition0, t.transition1, t.gauge_transition)
            pb_m = rkernels.posterior_bins(a, b)
            gp_m = label_pair_posterior(pb_m, t.labels0, t.labels1, S)
            p_arg = (None, None) if idx < 2 else (pstates[0], pstates[1])
            ref_i = replace(base_ref, parent_states=p_arg)
            _, zs, ps = refine_sample_posteriors(
                model, idx, t, a, b, pb_m, gp_m, flips, sb, alleles, gl, coh, 1e-4, 0.0, ref_i, yield_ctx=yctx
            )
            pstates.append(ps)
            zones_out[idx] = zs
        return zones_out

    for raw_err, clamped_err in ((0.0, _PROB_FLOOR), (1.0, 1.0 - _PROB_FLOOR)):
        z_raw = _run_with_err(raw_err)
        z_clamped = _run_with_err(clamped_err)
        for idx in (0, 2):
            assert len(z_raw[idx]) > 0 and len(z_raw[idx]) == len(z_clamped[idx])
            for (lo_a, hi_a, gp_a), (lo_b, hi_b, gp_b) in zip(z_raw[idx], z_clamped[idx], strict=True):
                assert (lo_a, hi_a) == (lo_b, hi_b)
                assert np.all(np.isfinite(gp_a))
                # Exact by construction: both clamp y_err identically before library_allele_balance, logs, and kernels.
                assert_array_equal(gp_a, gp_b)

    # Part B (NIT-1): read_sharing_temper guards NaN / inf / non-positive carry_bp cleanly by returning ones
    pos = np.arange(0, 100, 10, dtype=np.int64)
    gl_t = np.tile(np.array([1.0, 0.05, 1e-4], dtype=np.float32), (len(pos), 1))
    ones = np.ones(len(pos), dtype=np.float64)
    for bad_carry in (float("nan"), float("inf"), float("-inf"), 0.0, -50.0):
        # Exact by construction: early-return guard returns np.ones(W, float64).
        assert_array_equal(read_sharing_temper(pos, gl_t, bad_carry, 5.0), ones)
    sb_t = np.zeros(len(pos), dtype=np.int64)
    assert_array_equal(_temper_vector(pos, gl_t, sb_t, np.array([2.5]), float("nan")), np.full(len(pos), 2.5))
    assert_array_equal(_temper_vector(pos, gl_t, sb_t, np.array([2.5]), float("inf")), np.full(len(pos), 2.5))
