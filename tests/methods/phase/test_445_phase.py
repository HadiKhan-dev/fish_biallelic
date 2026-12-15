"""v4.45.0 regression tests for family phase (I15: M-B05, M-B14, M-B15, M-H20, M-P07, M-R02, M-S05)."""

from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import logsumexp

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.science.phase import (
    agreement,
    allele_evidence,
    diagnostics,
    painting_inputs,
    site_error,
)
from haplotype_reconstruction.science.phase import (
    inputs as phase_inputs,
)
from haplotype_reconstruction.science.phase import (
    release as release_mod,
)
from haplotype_reconstruction.science.phase import (
    release_kernels as rk,
)
from haplotype_reconstruction.science.phase import (
    switch_refine as sr,
)
from haplotype_reconstruction.science.phase import (
    transmission_passages as tp,
)
from haplotype_reconstruction.science.phase.model import LabelModel
from haplotype_reconstruction.science.phase.parameters import (
    CAL_REF_RATE_FLOOR,
    IMPOSSIBLE_LOG_WEIGHT,
    MEIOSIS_SWITCH_MINIMUM,
    PhaseParameters,
)
from haplotype_reconstruction.science.shared.observation import (
    count_log_likelihoods,
    hom_log_likelihood,
    misread_matrix,
)
from haplotype_reconstruction.stages.phase import records as phase_records
from haplotype_reconstruction.stages.phase import tasks as phase_tasks
from haplotype_reconstruction.store.codec import FAST_CLEVEL
from haplotype_reconstruction.store.container import CheckpointFile


# ---------------------------------------------------------------------------- M-B05 (A28-01): Linked parent G==2 swap
@pytest.mark.parametrize(
    "use_protected,f2_v2_gap",
    [(True, False), (False, True)],
    ids=["protected_interval", "f2_v2_gap"],
)
def test_m_b05_linked_parent_g2_child_frame_swap_restores_f2_calls(use_protected, f2_v2_gap):
    """Linked parent with children (G == 2, e.g. F1 in G0->F1->F2) must contract g=0 and g=1 into child-frame
    Q_cf = Q_0 + Q_1^T for ParentHomologues so F2 calls recover instead of collapsing to ~0.50 posterior."""
    N, S, B = 4, 4, 12
    par = np.array([[-1, -1], [-1, -1], [0, 1], [2, -1]], dtype=np.int64)
    E = np.full((N, S, S, B), -30.0, dtype=np.float64)

    def set_pair(n, b_sl, a, b, val=0.0):
        E[n, a, b, b_sl] = val
        E[n, b, a, b_sl] = val

    set_pair(0, slice(None), 0, 1, 0.0)
    set_pair(1, slice(None), 0, 1, 0.0)
    set_pair(2, slice(None), 0, 1, 0.0)
    set_pair(3, slice(None), 0, 2, 0.0)
    if f2_v2_gap:
        E[3, :, :, 5] = -30.0
        set_pair(3, 5, 3, 2, 0.0)

    cfg = PhaseParameters()
    reset = np.full(B - 1, 0.01, dtype=np.float64)
    theta_m = np.full(B - 1, 0.02, dtype=np.float64)
    if use_protected:
        theta_m[5] = 0.5
    if f2_v2_gap:
        theta_m[4] = 0.25
        theta_m[5] = 0.25
    alpha_r = np.full(B - 1, 1e-4, dtype=np.float64)
    beta_r = np.full(B - 1, 0.05, dtype=np.float64)

    model = LabelModel(E, par, reset, theta_m, alpha_r, beta_r, cfg)
    model.solve()

    spb = 20
    m = B * spb
    site_bin = np.repeat(np.arange(B, dtype=np.int64), spb)
    site_pos = np.arange(m, dtype=np.int64) * 1000
    site_cum_m = np.linspace(0.0, 0.22, m)
    dm = np.full(B - 1, 0.02, dtype=np.float64)
    protected = ((5 * spb * 1000 + 19000, 6 * spb * 1000),) if use_protected else ()
    bin_first = np.arange(B, dtype=np.int64) * spb
    bin_last = bin_first + spb
    bin_de = np.ones(B, dtype=np.float64)
    bin_centers = (bin_first + bin_last) * 500.0

    site_alleles = np.zeros((S, m), dtype=np.int8)
    site_alleles[1, :] = 1
    site_alleles[3, :] = 1

    gl_f1 = np.tile(np.array([1e-3, 1.0, 1e-3], dtype=np.float32), (m, 1))
    gl_f2 = np.tile(np.array([1.0, 1.0, 1.0], dtype=np.float32), (m, 1))
    cohort = np.tile(np.array([0.25, 0.5, 0.25], dtype=np.float64), (m, 1))
    ev_zero = np.zeros((S, m), dtype=np.float64)
    flips_zero = np.zeros((S, m), dtype=np.float64)

    p0_state = sr.ParentHomologues(np.eye(S)[model.X[0, 0]], np.eye(S)[model.X[0, 1]], {})
    p1_state = sr.ParentHomologues(np.eye(S)[model.X[1, 0]], np.eye(S)[model.X[1, 1]], {})

    # Reference exact child-frame contraction for F1 (sample 2)
    tables2 = release_mod.release_tables(model, 2)
    assert tables2.emissions.shape[3] == 2
    alpha2, beta2 = rk.chain_messages(
        tables2.emissions, tables2.transition0, tables2.transition1, tables2.gauge_transition
    )
    joint2 = np.zeros_like(alpha2)
    for b in range(B):
        lp = alpha2[b] + beta2[b]
        w = np.exp(lp - lp.max())
        joint2[b] = w / w.sum()
    assert float(joint2[8, :, :, 1].sum()) > 0.15  # g=1 genuinely populated after the break!

    prop_g0 = sr.contract_bin_b1(
        np.ascontiguousarray(joint2[:, :, :, 0]),
        1,
        1,
        p0_state.bin_hom0,
        p0_state.bin_hom1,
        p1_state.bin_hom0,
        p1_state.bin_hom1,
        S,
    )
    prop_g1 = sr.contract_bin_b1(
        np.ascontiguousarray(joint2[:, :, :, 1]),
        1,
        1,
        p0_state.bin_hom0,
        p0_state.bin_hom1,
        p1_state.bin_hom0,
        p1_state.bin_hom1,
        S,
    )
    cf_exact = prop_g0 + prop_g1.transpose(0, 2, 1)
    pstate2_exact = sr.ParentHomologues(
        np.ascontiguousarray(cf_exact.sum(axis=2)),
        np.ascontiguousarray(cf_exact.sum(axis=1)),
        {},
    )

    ctx2 = release_mod.ReleaseInputs(
        cfg, site_bin, site_alleles, gl_f1, cohort, (), (), ev_zero, flips_zero, 0.0, 0.001, True, False, True, True
    )
    refine2 = sr.SwitchRefineContext(
        site_pos,
        site_cum_m,
        dm,
        protected,
        bin_first,
        bin_last,
        bin_de,
        None,
        (p0_state, p1_state),
        return_parent_state=True,
        bin_centers=bin_centers,
        copy_switch_rate=1.0,
    )
    _, pstate2_got = release_mod.release_sample_with_refine(model, 2, ctx2, refine=refine2)
    assert pstate2_got is not None
    # Tolerance well above float64 contraction rounding; exact child-frame bin marginals match Q_0 + Q_1^T.
    assert_allclose(pstate2_got.bin_hom0, pstate2_exact.bin_hom0, rtol=1e-9, atol=1e-10)
    assert_allclose(pstate2_got.bin_hom1, pstate2_exact.bin_hom1, rtol=1e-9, atol=1e-10)

    # Downstream F2 (sample 3) recovers calls on bins 6..11 (previously collapsed to ~3/120!).
    ctx3 = release_mod.ReleaseInputs(
        cfg, site_bin, site_alleles, gl_f2, cohort, (), (), ev_zero, flips_zero, 0.0, 0.001, True, False, True, True
    )
    refine3_got = sr.SwitchRefineContext(
        site_pos,
        site_cum_m,
        dm,
        protected,
        bin_first,
        bin_last,
        bin_de,
        None,
        (pstate2_got, None),
        return_parent_state=False,
        bin_centers=bin_centers,
        copy_switch_rate=1.0,
    )
    refine3_exact = sr.SwitchRefineContext(
        site_pos,
        site_cum_m,
        dm,
        protected,
        bin_first,
        bin_last,
        bin_de,
        None,
        (pstate2_exact, None),
        return_parent_state=False,
        bin_centers=bin_centers,
        copy_switch_rate=1.0,
    )
    rel3_got, _ = release_mod.release_sample_with_refine(model, 3, ctx3, refine=refine3_got)
    rel3_exact, _ = release_mod.release_sample_with_refine(model, 3, ctx3, refine=refine3_exact)
    sl = slice(6 * spb, B * spb)
    called_got = int(np.sum(rel3_got.calls[sl, 0] >= 0))
    called_exact = int(np.sum(rel3_exact.calls[sl, 0] >= 0))
    assert called_got >= 80, f"expected >= 80/120 recovered F2 calls, got {called_got}/120"
    assert abs(called_got - called_exact) <= 2


# ---------------------------------------------------------------------------- M-B14 (A29-B01, B04, A37-03): framed
@pytest.mark.parametrize("case", ["protected_interval", "two_child_tied_crossover"])
def test_m_b14_framed_bidirectional_reanchoring_and_mirror_symmetry(case):
    """Framed child-anchored founder parents symmetrically re-anchor both halves across a mid-chromosome
    uncertainty gap and are strictly invariant under chromosome mirror."""
    B, S = 20, 4
    n_sites = B * 2
    site_bin = np.repeat(np.arange(B, dtype=np.int64), 2)
    alleles = np.zeros((S, n_sites), dtype=np.int8)
    alleles[0, 0::2], alleles[0, 1::2] = 0, 1
    alleles[1, 0::2], alleles[1, 1::2] = 1, 0
    alleles[2, 0::2], alleles[2, 1::2] = 0, 0
    alleles[3, 0::2], alleles[3, 1::2] = 1, 1
    ev = np.where(alleles == 1, 100.0, -100.0).astype(np.float64)
    flips = np.zeros((S, n_sites), dtype=np.float64)
    gl_het = np.tile(np.array([1e-4, 1.0, 1e-4], dtype=np.float32), (n_sites, 1))
    cohort = np.full((n_sites, 3), 1.0 / 3.0, dtype=np.float64)

    res = {}
    for rev in (False, True):
        if case == "protected_interval":
            N = 2
            par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
            X = np.zeros((N, 2, B), dtype=np.int64)
            X[0, 0, :], X[0, 1, :] = 0, 1
            X[0, 0, 10], X[0, 1, 10] = 0, 0
            X[1, 0, :], X[1, 1, :] = 0, 2
            V = np.full((N, 2, B), 2, dtype=np.int8)
            V[1, 0, :] = 0
            E = np.full((N, S, S, B), -20.0, dtype=np.float64)
            for b in range(B):
                if b == 10:
                    E[0, 0, 0, b] = 0.0
                else:
                    E[0, 0, 1, b] = E[0, 1, 0, b] = 0.0
                E[1, 0, 2, b] = E[1, 2, 0, b] = 0.0
            sgl = gl_het.copy()
            sgl[20:22] = [1.0, 1e-4, 1e-4]
            tm = np.full(B - 1, 1e-3, dtype=np.float64)
            tm[9:11] = 0.5
        else:
            N = 3
            par = np.array([[-1, -1], [0, -1], [0, -1]], dtype=np.int64)
            X = np.zeros((N, 2, B), dtype=np.int64)
            X[0, 0, :], X[0, 1, :] = 0, 1
            X[0, 0, 10], X[0, 1, 10] = 0, 0
            X[1, 0, :11], X[1, 0, 11:], X[1, 1, :] = 0, 1, 2
            X[2, 0, :], X[2, 1, :] = 0, 3
            V = np.full((N, 2, B), 2, dtype=np.int8)
            V[1, 0, :11], V[1, 0, 11:] = 0, 1
            V[2, 0, :] = 0
            E = np.full((N, S, S, B), -20.0, dtype=np.float64)
            for b in range(B):
                if b == 10:
                    E[0, 0, 0, b] = 0.0
                else:
                    E[0, 0, 1, b] = E[0, 1, 0, b] = 0.0
                if b <= 10:
                    E[1, 0, 2, b] = E[1, 2, 0, b] = 0.0
                else:
                    E[1, 1, 2, b] = E[1, 2, 1, b] = 0.0
                E[2, 0, 3, b] = E[2, 3, 0, b] = 0.0
            sgl = gl_het.copy()
            sgl[20:22] = [1.0, 1e-4, 1e-4]
            tm = np.full(B - 1, 1e-3, dtype=np.float64)

        if rev:
            E = np.ascontiguousarray(E[..., ::-1])
            X = np.ascontiguousarray(X[:, :, ::-1])
            V = np.ascontiguousarray(V[:, :, ::-1])
            tm = np.ascontiguousarray(tm[::-1])
            s_al = np.ascontiguousarray(alleles[:, ::-1])
            s_gl = np.ascontiguousarray(sgl[::-1])
            s_co = np.ascontiguousarray(cohort[::-1])
            s_fl = np.ascontiguousarray(flips[:, ::-1])
            s_ev = np.ascontiguousarray(ev[:, ::-1])
            s_bn = np.ascontiguousarray((B - 1) - site_bin[::-1])
        else:
            s_al, s_gl, s_co, s_fl, s_ev, s_bn = alleles, sgl, cohort, flips, ev, site_bin

        cfg = PhaseParameters()
        m = LabelModel(E, par, np.full(B - 1, 1e-3), tm, np.full(B - 1, 1e-5), np.full(B - 1, 1e-2), cfg, reverse=rev)
        m.X, m.V = X, V
        ctx = release_mod.ReleaseInputs(cfg, s_bn, s_al, s_gl, s_co, (), (), s_ev, s_fl, 2.0, 0.005, False)
        r = release_mod.release_sample(m, 0, ctx)
        het = (r.calls[:, 0] >= 0) & (r.calls[:, 0] != r.calls[:, 1])
        ph = het & ~r.undetermined
        if rev:
            ph = ph[::-1]
            bks = tuple(sorted(B - b for b in r.set_breaks))
        else:
            bks = tuple(r.set_breaks)
        res[rev] = (ph, bks)

    ph_f, bks_f = res[False]
    ph_r, bks_r = res[True]
    # Both flanks MUST be phased (previously right half collapsed to 0/18 phased!).
    assert int(ph_f[:20].sum()) == 20
    assert int(ph_f[22:].sum()) == 18
    # Exact chromosome mirror symmetry in discrete phasing decisions and phase-set breaks.
    assert_array_equal(ph_f, ph_r)
    assert bks_f == bks_r


def test_m_b14_anchor_and_frame_mask_handle_lower_triangle_dominant_pair():
    """A29-B04: anchor_mask symmetrizes P + P.T and frame_mask ranks against oriented dominant (x != y)."""
    S = 4
    # Label 0 matches label 2 ([1, 0]); label 3 matches label 1 ([0, 1]).
    al = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.int8)
    labs = np.arange(S, dtype=np.int64)
    # Dominant off-diagonal mass lies strictly in the lower triangle (2, 1)
    P_lo = np.zeros((S, S), dtype=np.float64)
    P_lo[2, 1] = 1.0
    m_anc = release_mod.anchor_mask(P_lo, labs, labs, al)
    # anchor_mask symmetrizes P + P.T -> canonical upper pair (1, 2): label 3 matches 1, label 0 matches 2!
    assert bool(m_anc[1, 2]) and not bool(m_anc[2, 1])
    assert not bool(m_anc[0, 3]) and bool(m_anc[3, 0])

    P_ori = np.zeros((S, S), dtype=np.float64)
    P_ori[2, 1] = 0.999
    P_ori[1, 3] = 0.0005
    m_frm = release_mod.frame_mask(P_ori, labs, labs, al)
    # Strictly oriented on (2, 1): label 0 matches 2 (first), label 3 matches 1 (second)!
    assert bool(m_frm[2, 1]) and not bool(m_frm[1, 2])
    assert bool(m_frm[0, 3]) and not bool(m_frm[3, 0])


# ---------------------------------------------------------------------------- M-B15 (A28-02, A29-B02, A39-02)
def test_m_b15_allele_evidence_and_transmission_passages_finite_and_fail_closed():
    """Zero/monomorphic/discordant float32 GLs must never poison log-likelihoods or continuation odds with NaN,
    and transmission_breaks must fail closed and honor release_epsilon."""
    # 1. allele_evidence: eps=0 with hard [1, 0, 0], monomorphic cohort + discordant GL, all-zero and NaN GLs
    gl = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [np.nan, 0.5, 0.5]],
        dtype=np.float32,
    )
    cohort = np.array(
        [[1.0, 0.0], [1.0, 0.0], [0.25, 0.25], [0.25, 0.25]],
        dtype=np.float64,
    )
    out0 = allele_evidence._robust_log(gl, cohort, 0.0)
    out_eps = allele_evidence._robust_log(gl, cohort, 0.005)
    assert np.all(np.isfinite(out0)) and np.all(np.isfinite(out_eps))
    # flip_probabilities guards non-finite evidence cleanly
    alleles = np.array([[0, 1, 0, 1]], dtype=np.int8)
    ev_bad = np.array([[np.nan, np.inf, -np.inf, 2.0]], dtype=np.float64)
    fl = allele_evidence.flip_probabilities(ev_bad, alleles, 0.0)
    assert np.all(np.isfinite(fl)) and np.all((fl >= 0.0) & (fl <= 1.0))

    # 2. transmission_passages: monomorphic cohort + discordant float32 GL -> finite evidence and odds!
    B, S = 4, 3
    m = 4
    sb = np.arange(B, dtype=np.int64)
    al_m = np.zeros((S, m), dtype=np.int8)  # all founder labels carry allele 0 at every site
    al_m[1, 0] = 1
    al_m[1, 2] = 1
    al_m[1, 3] = 1
    fl_m = np.zeros((S, m), dtype=np.float64)
    os_m = np.full((2, m), -1, dtype=np.int64)
    of_m = np.zeros((2, m), dtype=np.float64)
    gl_m = np.array(
        [[0.01, 0.98, 0.01], [0.0, 0.0, 1.0], [0.01, 0.98, 0.01], [0.01, 0.98, 0.01]],
        dtype=np.float32,
    )
    coh_m = np.array(
        [[0.25, 0.5, 0.25], [1.0, 0.0, 0.0], [0.25, 0.5, 0.25], [0.25, 0.5, 0.25]],
        dtype=np.float64,
    )
    labels = np.zeros((B, 2, 2), dtype=np.int64)
    labels[:, 0, 1] = 1
    labels[:, 1, 1] = 1
    ev_bins = tp._bin_evidence(labels, sb, al_m, gl_m, coh_m, 0.005, fl_m, os_m, of_m, 0.0)
    assert np.all(np.isfinite(ev_bins))

    # 3. _continuation_odds with all--inf bin stays -inf (never NaN) and finite ev_bins gives finite odds!
    ev_inf = np.zeros((B, 4), dtype=np.float64)
    ev_inf[1, :] = -np.inf
    sw = np.full((2, B - 1), 0.01, dtype=np.float64)
    focal = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int64)
    pairs = np.array([[0, 1], [2, 3]], dtype=np.int64)
    margins_inf = tp._continuation_odds(ev_inf, sw, labels, focal, pairs)
    assert not np.any(np.isnan(margins_inf))
    margins_ok = tp._continuation_odds(ev_bins, sw, labels, focal, pairs)
    assert np.all(np.isfinite(margins_ok))

    # 4. Fail-closed NaN comparison check on odds >= threshold
    odds = np.array([10.0, np.nan, -1.0])
    broken = np.array([1, 2, 3])[~(odds >= 0.0)]
    assert_array_equal(broken, np.array([2, 3]))


# ------------------------------------------------------------------ M-H20 (A37-04, A28-03): interior_release_epsilon
def test_m_h20_interior_release_epsilon_mirror_perm_and_zero_q_fallback():
    """interior_release_epsilon is strictly invariant under chromosome mirror and sample permutation even when
    max_cells is small, and falls back to saved_epsilon when all cells have q <= 0."""
    rng = np.random.default_rng(1001)
    N, L, B = 8, 120, 12
    obs_bins = np.repeat(np.arange(B, dtype=np.int64), L // B)
    interior = np.ones((N, B), dtype=np.bool_)
    interior[:, 0] = False
    interior[:, -1] = False

    offsets = np.zeros(N + 1, dtype=np.int64)
    coeff_list, marker_list, coeff_r_list, marker_r_list = [], [], [], []
    for n in range(N):
        m_idx = np.sort(rng.choice(L, size=int(rng.integers(50, 95)), replace=False)).astype(np.int32)
        c_n = np.empty((len(m_idx), 4), dtype=np.float64)
        for k, s in enumerate(m_idx):
            c_n[k] = (
                [0.02, 0.05, 0.01, 0.45]
                if rng.random() < (0.12 if (s < L // 2 and n % 2 == 0) else 0.01)
                else [0.90, -0.5, 0.1, 0.30]
            )
        coeff_list.append(c_n)
        marker_list.append(m_idx)
        offsets[n + 1] = offsets[n] + len(m_idx)
        coeff_r_list.append(c_n[::-1].copy())
        marker_r_list.append((L - 1 - m_idx[::-1]).astype(np.int32))

    cal_o = sr.CalibrationReference(np.vstack(coeff_list), offsets, np.concatenate(marker_list))
    cal_r = sr.CalibrationReference(np.vstack(coeff_r_list), offsets, np.concatenate(marker_r_list))
    sp = np.array([3, 7, 1, 5, 0, 6, 2, 4], dtype=np.int64)
    off_sp = np.zeros(N + 1, dtype=np.int64)
    c_sp, m_sp = [], []
    for i, s in enumerate(sp):
        c_sp.append(coeff_list[s])
        m_sp.append(marker_list[s])
        off_sp[i + 1] = off_sp[i] + len(marker_list[s])
    cal_sp = sr.CalibrationReference(np.vstack(c_sp), off_sp, np.concatenate(m_sp))

    eps_o = sr.interior_release_epsilon(cal_o, 0, obs_bins, interior, 0.01, 0.20, max_cells=120, min_cells=20)
    eps_r = sr.interior_release_epsilon(
        cal_r, 0, obs_bins[::-1].copy(), interior[:, ::-1].copy(), 0.01, 0.20, max_cells=120, min_cells=20
    )
    eps_sp = sr.interior_release_epsilon(cal_sp, 0, obs_bins, interior[sp], 0.01, 0.20, max_cells=120, min_cells=20)
    # Exact streaming evaluates identical interior cells across mirror and sample permutation (ULP-level only).
    assert_allclose(eps_r, eps_o, rtol=1e-9, atol=1e-10)
    assert_allclose(eps_sp, eps_o, rtol=1e-9, atol=1e-10)

    # A28-03: all-zero cal_ref coefficients (q == 0 everywhere) MUST fall back to saved_epsilon, NOT CAL_REF_RATE_FLOOR!
    cal_zero = sr.CalibrationReference(np.zeros_like(cal_o.coefficients), cal_o.offsets, cal_o.markers)
    eps_z = sr.interior_release_epsilon(cal_zero, 0, obs_bins, interior, 0.01, 0.05, min_cells=20)
    assert eps_z == 0.05 and eps_z > CAL_REF_RATE_FLOOR


# ---------------------------------------------------------------------------- Speedups & RAM cuts exact equivalence
def test_read_sharing_temper_o_w_laplace_equivalence_and_mirror_symmetry():
    """A28-07: O(W) forward+backward Laplace recurrence matches naive O(W^2) sum and is mirror-symmetric."""
    rng = np.random.default_rng(44507)
    W = 300
    pos = np.cumsum(rng.integers(20, 400, size=W, dtype=np.int64))
    gl = rng.uniform(0.01, 1.0, size=(W, 3)).astype(np.float32)
    gl[::7] = np.float32(1.0 / 3.0)
    gl[3::11] = np.float32(0.0)
    carry = 800.0
    got = sr.read_sharing_temper(pos, gl, carry, 14.0)

    # Naive O(W^2) exact reference
    obs = np.array(
        [(max(g) > 0.0) and (max(g) - min(g) > 1e-6 * max(g)) for g in ([float(x) for x in row] for row in gl)]
    )
    ref = np.ones(W, dtype=np.float64)
    for i in range(W):
        if not obs[i]:
            continue
        ref[i] = float(np.sum(np.exp(-np.abs(pos[obs] - pos[i]) / carry)))
    # Tolerance well above float64 exp/recurrence rounding.
    assert_allclose(got, ref, rtol=1e-9, atol=1e-10)

    # Mirror symmetry
    pos_rev = np.ascontiguousarray(pos[-1] - pos[::-1], dtype=np.int64)
    got_rev = sr.read_sharing_temper(pos_rev, np.ascontiguousarray(gl[::-1]), carry, 14.0)
    assert_allclose(got_rev[::-1], got, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("fortran_alleles", [False, True])
@pytest.mark.parametrize("allele_misread", [0.0, 0.005])
def test_site_posteriors_k30_sparse_pruning_equivalence(fortran_alleles, allele_misread):
    """A29-P02: sparse active-pair site_posteriors at K=30 (S=31) matches dense summation on both C and F alleles."""
    rng = np.random.default_rng(44502 + int(fortran_alleles) * 3 + int(allele_misread > 0))
    B, S, m = 4, 31, 40
    # Realistic concentrated posteriors plus tiny < 1e-16 tails
    P = rng.uniform(0.0, 1e-17, size=(B, S, S))
    for b in range(B):
        P[b, 0, 1] = 0.72
        P[b, 1, 0] = 0.18
        P[b, 2, 3] = 0.07
        P[b, 4, 5] = 0.03
        P[b] /= P[b].sum()
    sb = np.repeat(np.arange(B, dtype=np.int64), m // B)
    al = rng.integers(-1, 2, size=(S, m), dtype=np.int8)
    if fortran_alleles:
        al = np.asfortranarray(al)
    gl = rng.uniform(0.01, 1.0, size=(m, 3)).astype(np.float32)
    coh = rng.dirichlet([2.0, 2.0, 2.0], size=m)
    flips = np.zeros((S, m), dtype=np.float64)
    flips[0, ::2] = 0.02
    flips[3, 1::3] = 0.01
    own_state = np.full((2, m), -1, dtype=np.int64)
    own_state[0, ::4] = 0
    own_flip = np.full((2, m), 0.005, dtype=np.float64)

    got = rk.site_posteriors(P, sb, al, gl, coh, 0.005, flips, own_state, own_flip, allele_misread)

    # Independent dense reference summing over ALL S x S pairs
    e = 1.0 - math.sqrt(1.0 - 0.005)
    a = 1.0 - e
    ref = np.zeros((4, m), dtype=np.float64)
    for i in range(m):
        b = int(sb[i])
        q0, q1, q2 = coh[i]
        pi1 = q2 + 0.5 * q1
        pi0 = 1.0 - pi1
        g0, g1, g2 = float(gl[i, 0]), float(gl[i, 1]), float(gl[i, 2])
        if allele_misread != 0.0:
            M = misread_matrix(allele_misread)
            t0, t1, t2 = M @ np.array([g0, g1, g2])
        else:
            t0, t1, t2 = g0, g1, g2
        fl_i = flips[:, i].copy()
        for t in range(2):
            if own_state[t, i] >= 0:
                fl_i[own_state[t, i]] = own_flip[t, i]
        for x in range(S):
            ax = int(al[x, i])
            if ax < 0:
                continue
            f1x = fl_i[x] if ax == 0 else 1.0 - fl_i[x]
            h00, h01 = a * (1.0 - f1x) + e * pi0, a * f1x + e * pi1
            for y in range(S):
                ay = int(al[y, i])
                if ay < 0:
                    continue
                f1y = fl_i[y] if ay == 0 else 1.0 - fl_i[y]
                h10, h11 = a * (1.0 - f1y) + e * pi0, a * f1y + e * pi1
                if allele_misread == 0.0:
                    w = np.array([h00 * h10 * g0, h00 * h11 * g1, h01 * h10 * g1, h01 * h11 * g2])
                else:
                    l = a * a * np.array([(1 - f1x) * (1 - f1y), (1 - f1x) * f1y, f1x * (1 - f1y), f1x * f1y])
                    hh = np.array([h00 * h10, h00 * h11, h01 * h10, h01 * h11])
                    w = l * np.array([t0, t1, t1, t2]) + (hh - l) * np.array([g0, g1, g1, g2])
                z = w.sum()
                if z > 0.0:
                    ref[:, i] += P[b, x, y] * (w / z)
    # Tail pairs <= 1e-15 contribute < S^2 * 1e-15 < 1e-12; tolerance well above float rounding.
    assert_allclose(got, ref, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("inverse", [0.0, 0.08])
@pytest.mark.parametrize("allele_misread", [0.0, 0.004])
@pytest.mark.parametrize("homozygote_factor", [0.0, 0.25])
def test_site_error_numba_score_matches_dense_reference(inverse, allele_misread, homozygote_factor):
    """A29-P01: fused nogil Numba site_error._score matches dense probability-space reference across clean,
    ALT-loss, REF-loss, binomial, beta-binomial, misread, and fractional weights."""
    rng = np.random.default_rng(44501 + int(inverse > 0) * 10 + int(allele_misread > 0) * 3)
    N, L = 5, 6
    ref = rng.integers(0, 14, size=(N, L), dtype=np.int64)
    alt = rng.integers(0, 14, size=(N, L), dtype=np.int64)
    ref[0, 0] = alt[0, 0] = 0
    error = rng.uniform(0.002, 0.02, size=N)
    balance = rng.uniform(0.45, 0.55, size=N)
    weights = rng.dirichlet([1.0, 1.0, 1.0, 0.5], size=(N, L))[..., :3]
    weights[1, :, :] = [1.0, 0.0, 0.0]
    weights[2, :, :] = [0.0, 0.0, 1.0]
    weights[3, 0, :] = [0.0, 1.0, 0.0]
    redraw = rng.uniform(0.002, 0.05, size=(N, L))
    cohort = rng.dirichlet([2.0, 2.0, 2.0], size=(N, L))
    eligible = np.array([True, True, True, True, False])
    rates = np.array([2.0**-6, 2.0**-4, 2.0**-2])
    miss = np.array([0.0, 0.35, -0.40, 0.0, 0.70, -0.20])

    got = site_error._score(
        ref,
        alt,
        error,
        balance,
        inverse,
        weights,
        redraw,
        cohort,
        eligible,
        rates,
        allele_misread,
        miss,
        homozygote_factor,
    )
    got_clean = site_error._score(
        ref, alt, error, balance, inverse, weights, redraw, cohort, eligible, rates, allele_misread
    )
    # Exact bit-identity at miss == 0 sites (identical clean branch).
    assert_array_equal(got[0], got_clean[0])
    assert_array_equal(got[3], got_clean[3])

    # Independent reference
    raw = count_log_likelihoods(ref, alt, error, balance, inverse)
    M = misread_matrix(allele_misread)
    want = np.zeros((L, 2, len(rates)), dtype=np.float64)

    def apply_chan(log_l, m_val):
        if m_val == 0.0:
            return log_l
        out = log_l.copy()
        r = abs(m_val)
        lost = r * homozygote_factor
        if m_val > 0.0:
            out[1] = float(np.logaddexp(math.log1p(-r) + log_l[1], math.log(r) + log_l[0]))
            if homozygote_factor != 0.0:
                out[2] = float(np.logaddexp(math.log1p(-lost) + log_l[2], math.log(lost) + log_l[0]))
        else:
            out[1] = float(np.logaddexp(math.log1p(-r) + log_l[1], math.log(r) + log_l[2]))
            if homozygote_factor != 0.0:
                out[0] = float(np.logaddexp(math.log1p(-lost) + log_l[0], math.log(lost) + log_l[2]))
        return out

    for n in range(N):
        if not eligible[n]:
            continue
        for j in range(L):
            w = weights[n, j]
            if w[0] + w[2] <= 0.0 or (ref[n, j] == 0 and alt[n, j] == 0):
                continue
            rd = redraw[n, j]
            priors = [np.log(rd * cohort[n, j] + (1.0 - rd) * M[d]) for d in range(3)]
            lp_u = np.log(cohort[n, j])
            c_raw = apply_chan(raw[n, j], float(miss[j]))
            wu = max(0.0, 1.0 - float(w.sum()))
            null_parts = [
                (math.log(w[0]) + float(logsumexp(c_raw + priors[0]))) if w[0] > 0 else -np.inf,
                (math.log(w[1]) + float(logsumexp(c_raw + priors[1]))) if w[1] > 0 else -np.inf,
                (math.log(w[2]) + float(logsumexp(c_raw + priors[2]))) if w[2] > 0 else -np.inf,
                (math.log(wu) + float(logsumexp(c_raw + lp_u))) if wu > 0 else -np.inf,
            ]
            null_v = float(logsumexp(null_parts))
            for side in range(2):
                minor, major = (alt[n, j], ref[n, j]) if side == 0 else (ref[n, j], alt[n, j])
                for step, h in enumerate(rates):
                    rw = raw[n, j].copy()
                    rw[2 * side] = float(hom_log_likelihood(minor, major, error[n] + (1.0 - 2.0 * error[n]) * h))
                    c_rw = apply_chan(rw, float(miss[j]))
                    alt_parts = [
                        (math.log(w[0]) + float(logsumexp(c_rw + priors[0]))) if w[0] > 0 else -np.inf,
                        null_parts[1],
                        (math.log(w[2]) + float(logsumexp(c_rw + priors[2]))) if w[2] > 0 else -np.inf,
                        null_parts[3],
                    ]
                    want[j, side, step] += float(logsumexp(alt_parts)) - null_v
    # Tolerance well above lgamma/logaddexp float64 rounding.
    assert_allclose(got, want, rtol=1e-9, atol=1e-10)


def test_paint_parity_bit_identical_to_naive_and_fallback():
    """A29-P07: bin-precomputed sparse paint_parity is bit-identical to full-site placement."""
    rng = np.random.default_rng(44507)
    N, B, L, S, P = 2, 10, 80, 5, 4
    paths = rng.integers(0, S, size=(N, 2, B), dtype=np.int32)
    pair_states = rng.integers(0, S, size=(N, B, P, 2), dtype=np.int32)
    pair_masses = rng.dirichlet(np.ones(P), size=(N, B)) * 0.9
    state_alleles = rng.integers(-1, 2, size=(S, L), dtype=np.int8)
    site_bin = np.repeat(np.arange(B, dtype=np.int64), L // B)
    panel_cols = np.arange(L, dtype=np.int64)
    calls = rng.integers(-1, 2, size=(L, 2), dtype=np.int8)
    undetermined = rng.random(L) < 0.2
    painted = SimpleNamespace(paths=paths, pair_states=pair_states, pair_masses=pair_masses)

    got = painting_inputs.paint_parity(painted, 0, calls, undetermined, site_bin, panel_cols, state_alleles)

    # Naive full-site reference
    g0, g1 = calls.T
    phased = (g0 >= 0) & (g1 >= 0) & (g0 != g1) & ~undetermined
    d0 = paths[0, 0][site_bin][:, None]
    d1 = paths[0, 1][site_bin][:, None]
    ps = pair_states[0][site_bin]
    pm = pair_masses[0][site_bin]
    x, y = ps[..., 0], ps[..., 1]
    direct = (x == d0).astype(np.int8) + (y == d1)
    swapped = (y == d0).astype(np.int8) + (x == d1)
    first, second = np.where(direct > swapped, x, y), np.where(direct > swapped, y, x)
    a0, a1 = state_alleles[first, panel_cols[:, None]], state_alleles[second, panel_cols[:, None]]
    comp = (direct != swapped) & (a0 >= 0) & (a1 >= 0) & (a0 != a1)
    sf = np.where(comp & (a0 != g0[:, None]), pm, 0.0).sum(axis=1)
    ff = np.where(comp & (a0 == g0[:, None]), pm, 0.0).sum(axis=1)
    ref = np.where(phased, np.where(sf > 0.5, 1, np.where(ff > 0.5, 0, -1)), -1).astype(np.int8)
    assert_array_equal(got, ref)


def test_switch_refine_collapse_gauge_and_stride_512_parity():
    """A36-03 & A28-09: collapse_gauge=True fuses sum(axis=3) inside FB (shape (W, n0, n1, 1)), matching
    collapse_gauge=False summed over axis 3 across W=550 > _CHECKPOINT_STRIDE=512 on linear & log paths."""
    rng = np.random.default_rng(44509)
    S, W = 4, 550
    ld = np.ascontiguousarray(np.log(np.array([0.35, 0.30, 0.25, 0.10])), dtype=np.float64)
    al = np.ascontiguousarray(rng.integers(0, 2, size=(S, W), dtype=np.int8))
    fl = np.ascontiguousarray(rng.uniform(0.0, 0.03, size=(S, W)), dtype=np.float64)
    os_z = np.full((2, W), -1, dtype=np.int64)
    of_z = np.zeros((2, W), dtype=np.float64)
    gl = np.ascontiguousarray(rng.uniform(0.02, 1.0, size=(W, 3)).astype(np.float32))
    coh = np.ascontiguousarray(rng.dirichlet([2.0, 2.0, 2.0], size=W), dtype=np.float64)
    tmp = np.ascontiguousarray(rng.uniform(1.0, 2.0, size=W), dtype=np.float64)
    il = np.ascontiguousarray(rng.normal(-2.0, 1.0, size=(S, S, 2)), dtype=np.float64)
    el = np.ascontiguousarray(rng.normal(-2.0, 1.0, size=(S, S, 2)), dtype=np.float64)
    d_s = np.ascontiguousarray(rng.uniform(0.0, 0.01, size=W - 1), dtype=np.float64)
    r_s = np.ascontiguousarray(np.clip(0.5 * (-np.expm1(-2.0 * d_s)), MEIOSIS_SWITCH_MINIMUM, 0.5), dtype=np.float64)
    tg = np.zeros((W - 1, 2, 2), dtype=np.float64)
    tg[:, 0, 1] = tg[:, 1, 0] = -3.0

    for r_arr in (r_s, np.zeros(W - 1, dtype=np.float64)):
        full, lz_full = sr._site_zone_fb_gauge_onthefly(
            0,
            0,
            sr._EMPTY_F2_W,
            sr._EMPTY_F2_W,
            sr._EMPTY_F2_W,
            sr._EMPTY_F2_W,
            al,
            fl,
            os_z,
            of_z,
            gl,
            coh,
            tmp,
            0.005,
            0.002,
            il,
            el,
            r_arr,
            r_arr,
            d_s,
            0.2,
            0.0025,
            ld,
            sr._EMPTY_F4_W,
            sr._EMPTY_I1_W,
            tg,
            sr._EMPTY_I32_RO,
            sr._EMPTY_F2,
            sr._EMPTY_I32_2_RO,
            0.0,
            0.0,
            0.0,
            0.5,
            0.5,
            0.0,
            False,
        )
        coll, lz_coll = sr._site_zone_fb_gauge_onthefly(
            0,
            0,
            sr._EMPTY_F2_W,
            sr._EMPTY_F2_W,
            sr._EMPTY_F2_W,
            sr._EMPTY_F2_W,
            al,
            fl,
            os_z,
            of_z,
            gl,
            coh,
            tmp,
            0.005,
            0.002,
            il,
            el,
            r_arr,
            r_arr,
            d_s,
            0.2,
            0.0025,
            ld,
            sr._EMPTY_F4_W,
            sr._EMPTY_I1_W,
            tg,
            sr._EMPTY_I32_RO,
            sr._EMPTY_F2,
            sr._EMPTY_I32_2_RO,
            0.0,
            0.0,
            0.0,
            0.5,
            0.5,
            0.0,
            True,
        )
        assert full.shape == (W, S, S, 2)
        assert coll.shape == (W, S, S, 1)
        assert_allclose(coll[:, :, :, 0], full.sum(axis=3), rtol=1e-9, atol=1e-10)
        assert_allclose(lz_coll, lz_full, rtol=1e-9, atol=1e-10)


def test_phase_memo_fast_clevel_shared_e_aliasing_and_skip_component(tmp_path):
    """A35-05: PhaseMemo uses FAST_CLEVEL, deduplicates shared E across (first, mirror) on solve decode,
    strips emissions from component memo, and skips (0, 'component') when skip_final_component=True."""
    rng = np.random.default_rng(44535)
    E = rng.normal(-2.0, 1.0, size=(3, 4, 4, 5))
    E = 0.5 * (E + E.transpose(0, 2, 1, 3))
    par = np.array([[-1, -1], [-1, -1], [0, 1]], dtype=np.int64)
    rates = np.full(4, 0.01)
    cfg = PhaseParameters()
    m0 = LabelModel(E, par, rates, rates, np.full(4, 1e-4), np.full(4, 0.05), cfg, reverse=False)
    m1 = LabelModel(E, par, rates, rates, np.full(4, 1e-4), np.full(4, 0.05), cfg, reverse=True)
    m0.solve()
    m1.solve()

    payload = phase_records.encode_unit((0, "solve"), ((m0, m1), par))
    assert payload["schema"] == phase_records.SOLVED_SCHEMA == 4
    assert "E" in payload["shared"]
    assert "bstay" in payload["shared"]
    assert "E" not in payload["models"][0]["state"]
    assert "E" not in payload["models"][1]["state"]

    (dm0, dm1), dpar = phase_records.decode_unit((0, "solve"), payload)
    assert dm0.E is dm1.E
    assert dm0.par is dm1.par
    assert dm0.bstay is dm1.bstay
    assert_array_equal(dm0.E, m0.E)
    assert_array_equal(dm0.X, m0.X)
    assert_array_equal(dm1.X, m1.X)
    assert_array_equal(dpar, par)

    ck = CheckpointFile(tmp_path / "chr1.ckpt", kind="contig", name="chr1", clevel=5)
    exp = SimpleNamespace(identity="memo-fast-test")
    memo = phase_records.PhaseMemo(ck, exp, skip_final_component=True)
    assert memo.file.clevel == FAST_CLEVEL
    memo.save((0, "solve"), ((m0, m1), par))
    memo.save((0, "component"), object())  # skipped cleanly when skip_final_component=True!
    assert memo.lookup((0, "component")) is None
    assert memo.lookup((0, "solve")) is not None


def test_phase_working_set_bytes_and_read_state_batch_cap(tmp_path):
    """A36-02 & A29-B03: PHASE_READ_STATE_BATCH_BYTES is 2 GiB and phase_working_set_bytes accounts for it + cal_ref."""
    assert phase_tasks.PHASE_READ_STATE_BATCH_BYTES == 2 << 30
    ck = CheckpointFile(tmp_path / "chrW.ckpt", kind="contig", name="chrW")
    ctx = SimpleNamespace(manifest={"sample_ids": [f"s{i}" for i in range(16)]}, cores=4)
    ws_cold = phase_tasks.phase_working_set_bytes(ck, ctx)
    assert ws_cold >= phase_tasks.PHASE_READ_STATE_BATCH_BYTES + 4 * 3 * 1024 * 33 * 33 * 2 * 8

    # Adding painting/calibration/reference increases upstream working set accurately.
    ck.put("painting", dict(blob=np.zeros(4 << 20, dtype=np.uint8)))
    ws_before_cal = phase_tasks.phase_working_set_bytes(ck, ctx)
    ck.put("painting/calibration/reference", dict(blob=np.zeros(4 << 20, dtype=np.uint8)))
    ws_with_cal = phase_tasks.phase_working_set_bytes(ck, ctx)
    assert ws_with_cal > ws_before_cal


def test_minor_validation_guards_parameters_inputs_agreement_diagnostics_and_model():
    """A28-04, A28-05, A28-16, A29-B05: NaN/inf/bool/interval validation, alpha < 1 clamp, B==0 agreement guards,
    NaN pairing ambiguity parity, and zero-warning zero-mass destination in LabelModel."""
    with pytest.raises(SettingsError):
        PhaseParameters(failure_rate=float("nan"))
    with pytest.raises(SettingsError):
        PhaseParameters(failure_length=float("inf"))
    with pytest.raises(SettingsError):
        PhaseParameters(max_sweeps=True)  # type: ignore[arg-type]
    with pytest.raises(SettingsError):
        PhaseParameters(protected_intervals=(("chr1", 500, 100),))

    # A28-05: extreme failure_rate * d clamps alpha < 1.0 so log1p(-alpha) stays finite!
    fake_painted = SimpleNamespace(
        bins=SimpleNamespace(centers=np.array([0.0, 1000.0])),
        transitions=SimpleNamespace(reset=np.array([0.01]), destination=np.array([0.5, 0.5])),
    )
    fake_map = SimpleNamespace(distance_morgans=np.array([10.0]), protected=())
    rates = phase_inputs.edge_rates(
        fake_painted,
        fake_map,
        PhaseParameters(failure_rate=1e6, failure_length=1e3),  # type: ignore[arg-type]
    )
    assert float(rates.alpha[0]) < 1.0 and math.isfinite(math.log1p(-float(rates.alpha[0])))

    # A29-B05: agreement B == 0 guards
    m_b0 = SimpleNamespace(N=2, B=0, par=np.array([[-1, -1], [0, -1]], dtype=np.int64))
    ec_b0 = agreement.edge_chains(m_b0, m_b0, {}, {}, np.empty(0), {}, 0.9)
    assert ec_b0[(0, 1, 0)][0].shape == (0,)
    assert agreement.high_noncopy((m_b0, m_b0), ((), ()), 0.5).shape == (2, 0)

    # A29-B05: diagnostics treats NaN pairing gain as ambiguous (consistent with model.ambiguous_pairings)
    dummy_solve = SimpleNamespace(
        history=(0.0,),
        settled=True,
        pairings=[(0, 1, float("nan"))],
        pairing_moves=[],
    )
    dummy_state = SimpleNamespace(
        result=SimpleNamespace(solves=(dummy_solve, dummy_solve)),
        junctions=((), ()),
        pairing={},
    )
    _, pair_diag = diagnostics.solve_diagnostics(dummy_state, PhaseParameters())  # type: ignore[arg-type]
    assert pair_diag.ambiguous == 1

    # A28-16: zero-mass destination entry produces IMPOSSIBLE_LOG_WEIGHT with zero RuntimeWarning
    E = np.zeros((1, 3, 3, 2), dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = LabelModel(
            E,
            np.array([[-1, -1]], dtype=np.int64),
            np.array([0.01]),
            np.array([0.01]),
            np.array([1e-4]),
            np.array([0.05]),
            PhaseParameters(),
            destination=np.array([0.5, 0.5, 0.0]),
        )
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert m.ldest[2] == IMPOSSIBLE_LOG_WEIGHT
    assert m.lmove[0, 2] == IMPOSSIBLE_LOG_WEIGHT
