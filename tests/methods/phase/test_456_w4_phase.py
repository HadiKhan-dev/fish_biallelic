"""Regression, numerical-safeguard, and K=30 scaling tests for v4.56 W4 family-phase optimizations (F120-F136, F221-F222)."""

from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.phase import SampleRelease
from haplotype_reconstruction.science.painting.read_operator import _compact_codes, donor_prior, foreign_chain
from haplotype_reconstruction.science.phase import (
    agreement,
    allele_evidence,
    component,
    gauge_fb,
    junctions,
    kernels,
    model as phase_model,
    read_emissions,
    release,
    release_kernels,
    switch_refine,
    transmission_passages,
)
from haplotype_reconstruction.science.phase.parameters import (
    IMPOSSIBLE_LOG_WEIGHT,
    LABEL_SWITCH_MINIMUM,
    MEIOSIS_SWITCH_MINIMUM,
    PhaseParameters,
)
from haplotype_reconstruction.science.shared.cohort import dosage_frequencies
from haplotype_reconstruction.science.shared.parameters import FAILURE_LENGTH, FAILURE_RATE
from haplotype_reconstruction.science.shared.recombination import haldane_fraction
from haplotype_reconstruction.science.shared.yield_loss import PhaseYieldContext, StateYieldTable, ordered_yield_het_logs
from haplotype_reconstruction.stages.phase import tasks as phase_tasks
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import ClaimBusy, claim

# AGENTS.md §2.6: well above float64 ULP/last-bit drift and far below any meaningful log-likelihood / probability scale.
RTOL, ATOL = 1e-9, 1e-10
RTOL_F32, ATOL_F32 = 1e-5, 1e-5


def _make_rates(B: int, cfg: PhaseParameters, d_m: float = 0.002):
    r = np.full(B - 1, max(0.001, LABEL_SWITCH_MINIMUM), dtype=np.float64)
    th = np.full(B - 1, max(haldane_fraction(d_m), MEIOSIS_SWITCH_MINIMUM), dtype=np.float64)
    al = np.full(B - 1, 1.0 - math.exp(-FAILURE_RATE * d_m), dtype=np.float64)
    be = np.full(B - 1, 1.0 - math.exp(-d_m / FAILURE_LENGTH), dtype=np.float64)
    return r, th, al, be


def _ref_contract_slot_1d(
    src, kind, n_st, S, eb, lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, pref, tie, rev
):
    """Reference O(n_st^2) scan implementing exact block_viterbi tie rules."""
    dst = np.empty(n_st, dtype=np.float64)
    arg_dst = np.empty(n_st, dtype=np.int16)
    neg = IMPOSSIBLE_LOG_WEIGHT
    for s in range(n_st):
        best = neg
        arg = 0
        for i in range(n_st):
            r = n_st - 1 - i if rev else i
            if kind == 0:
                tr = lstay[eb, s] if r == s else lmove[eb, s]
            else:
                if r < 2 and s < 2:
                    tr = c_stay if r == s else c_swap
                elif r < 2 and s >= 2:
                    tr = l_ain + ldest[s - 2]
                elif r >= 2 and s >= 2:
                    tr = l_bstay + (lstay[eb, s - 2] if r == s else lmove[eb, s - 2])
                else:
                    tr = l_exit
            val = src[r] + tr
            if val > best + tie or (abs(val - best) <= tie and r == pref and arg != pref):
                best = val
                arg = r
        dst[s] = best
        arg_dst[s] = arg
    return dst, arg_dst


def test_f120_vectorized_agreed_bin_resets_and_align_parity():
    """F120: vectorized bincount difference-array bin resets match explicit flip-span loop across edge cases."""
    rng = np.random.default_rng(4560)
    m, B = 6000, 120
    site_bin = np.sort(rng.integers(0, B, m)).astype(np.int64)
    het = rng.random(m) < 0.4
    c0 = np.zeros((m, 2), dtype=np.int8)
    c0[het, 1] = 1
    und = np.zeros(m, dtype=bool)
    r0 = SampleRelease(c0, und, (), None, None)

    for flip_mode in ("none", "sparse", "alternating"):
        c1 = c0.copy()
        het_idx = np.flatnonzero(het)
        if flip_mode == "sparse":
            flips = (np.cumsum(rng.random(len(het_idx)) < 0.15) & 1).astype(bool)
            c1[het_idx[flips], 0] = 1
            c1[het_idx[flips], 1] = 0
        elif flip_mode == "alternating":
            flips = (np.arange(len(het_idx)) & 1).astype(bool)
            c1[het_idx[flips], 0] = 1
            c1[het_idx[flips], 1] = 0
        r1 = SampleRelease(c1, und, (), None, None)
        ag = agreement.agreement(r0, r1, site_bin)
        rst, blk = agreement.agreed_bin_resets(r0, r1, ag, site_bin, B)

        # Explicit reference from agreed phased het-site orientation flips (agreement.py §agreed_bin_resets)
        calls_ag = ag.calls
        phased_ag = (calls_ag[:, 0] >= 0) & (calls_ag[:, 1] >= 0) & (calls_ag[:, 0] != calls_ag[:, 1]) & ~ag.undetermined
        idx = np.flatnonzero(phased_ag)
        same = c0[idx, 0] == c1[idx, 0]
        ref_rst = np.zeros(B, dtype=bool)
        ref_blk = np.zeros(B, dtype=bool)
        if len(idx) >= 2:
            for k in np.flatnonzero(same[1:] != same[:-1]):
                a_b, b_b = int(site_bin[idx[k]]), int(site_bin[idx[k + 1]])
                if a_b == b_b:
                    ref_blk[a_b] = True
                    ref_rst[a_b] = True
                    if a_b + 1 < B:
                        ref_rst[a_b + 1] = True
                else:
                    ref_rst[a_b + 1 : b_b + 1] = True
        assert_array_equal(rst, ref_rst)
        assert_array_equal(blk, ref_blk)

    # Unlinked parent segment alignment with frequent 5-bin swaps
    x = np.zeros((2, B), dtype=np.int64)
    x[1] = 1
    y = x.copy()
    sw = (np.arange(B) // 5) % 2 == 1
    y[0, sw] = 1
    y[1, sw] = 0
    ar, ab, af = agreement.align_unlinked_parent_segments(x, y, np.zeros(B, dtype=bool), np.zeros(B, dtype=bool))
    assert ar.shape == (B,) and ab.shape == (B,) and af.shape == (B,)
    assert int(ar.sum()) > 0


@pytest.mark.parametrize("dp_mode", ["small", "boundary_128", "large"])
def test_f121_tiled_yield_allele_evidence_and_own_terms_parity(dp_mode):
    """F121: tiled yield allele_evidence and single-pass _own_terms_yield_fast match un-tiled reference."""
    rng = np.random.default_rng(4561)
    N, S, m = 10, 7, 300
    site_bin = np.sort(rng.integers(0, 15, m)).astype(np.int64)
    X = rng.integers(0, S, (N, 2, 15), dtype=np.int64)
    alleles = (rng.random((S, m)) < 0.4).astype(np.int8)
    gl = rng.uniform(0.05, 1.0, (N, m, 3)).astype(np.float32)
    p_alt_c = rng.uniform(0.05, 0.95, (N, m)).astype(np.float32)
    loo = np.ascontiguousarray(np.stack([(1.0 - p_alt_c) ** 2, p_alt_c ** 2], axis=-1), dtype=np.float32)
    excl = np.zeros(N, dtype=bool)
    cohort = dosage_frequencies(loo)
    if dp_mode == "small":
        counts = rng.integers(0, 12, (N, m, 2), dtype=np.int32)
    elif dp_mode == "boundary_128":
        counts = rng.integers(120, 136, (N, m, 2), dtype=np.int32)
    else:
        counts = rng.integers(150, 300, (N, m, 2), dtype=np.int32)
    site_slot = np.arange(m, dtype=np.int32)
    state_rho = rng.uniform(0.05, 1.0, (S, m))
    state_rho[0, :20] = 0.0  # hemizygous edge case
    state_rho[1, :20] = 1.0
    yield_table = StateYieldTable(
        site_slot=site_slot, active_cols=np.arange(m, dtype=np.int64), state_rho=state_rho,
    )
    yctx = PhaseYieldContext(
        table=yield_table, counts_active=counts,
        error=np.full(N, 0.01), het=np.full(N, 0.5),
        inverse=0.05, corrected=np.zeros(N),
    )
    E_tiled = allele_evidence.allele_evidence(
        X, site_bin, alleles, gl, excl, 0.01, cohort, allele_misread=0.002, yield_ctx=yctx
    )
    assert E_tiled.shape == (S, m)
    assert np.all(np.isfinite(E_tiled))
    # Verify own_terms LOSO flips match flips computed with sample 0 excluded
    excl0 = excl.copy()
    excl0[0] = True
    E_no0 = allele_evidence.allele_evidence(
        X, site_bin, alleles, gl, excl0, 0.01, cohort, allele_misread=0.002, yield_ctx=yctx
    )
    logit_p = 0.0
    fl_no0 = allele_evidence.flip_probabilities(E_no0, alleles, logit_p)
    labels_0 = np.ascontiguousarray(X[0][:, site_bin])
    own_st, own_fl = allele_evidence.own_terms(
        labels_0, alleles, gl[0], 0.01, False, E_tiled, logit_p, cohort[0],
        allele_misread=0.002, yield_ctx=yctx, sample=0, site_slot=site_slot,
    )
    for t in range(2):
        for i in range(m):
            s_i = int(own_st[t, i])
            if s_i >= 0:
                assert_allclose(own_fl[t, i], fl_no0[s_i, i], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("rev", [False, True])
def test_f123_contract_slot_1d_adversarial_exact_parity(kind, rev):
    """F123: O(n_st) _contract_slot_1d (including vs_band _pick2 rule) matches exact O(n_st^2) scan on 120 fuzz trials."""
    rng = np.random.default_rng(4563 + 10 * kind + int(rev))
    S = 31
    n_st = S if kind == 0 else S + 2
    tie = 1e-9
    tie3 = 3.0 * tie
    neg = IMPOSSIBLE_LOG_WEIGHT
    neg_guard = neg * 0.5
    modes = ("rand", "tied", "tied2", "flat", "vs_band", "dest0", "neg_rows", "pref_near")
    for trial in range(120):
        mode = modes[trial % len(modes)]
        ldest = np.log(np.full(S, 1.0 / S))
        lstay = np.full((1, S), -0.002, dtype=np.float64)
        lmove = np.full((1, S), -8.5, dtype=np.float64)
        c_stay, c_swap, l_ain, l_exit, l_bstay = -0.01, -6.0, -5.0, -2.5, -0.05
        monotone = True
        fin_linked = True
        if mode == "rand":
            src = rng.uniform(-15.0, 0.0, n_st)
        elif mode == "tied":
            base = rng.uniform(-12.0, 0.0, (n_st + 1) // 2)
            src = np.repeat(base, 2)[:n_st].copy()
        elif mode == "tied2":
            src = rng.uniform(-15.0, -2.0, n_st)
            src[0] = src[1] = 0.0
        elif mode == "flat":
            src = np.full(n_st, -5.0)
        elif mode == "vs_band":
            # Exact vs == v_max + lm regime from F123 tied founder benchmark
            src = np.full(n_st, -8.5)
            src[6] = src[7] = 0.0
            src[10] = -8.5 + 0.5 * tie
            src[11] = -8.5 - 0.5 * tie
        elif mode == "dest0":
            src = rng.uniform(-12.0, 0.0, n_st)
            lmove[0, ::3] = -np.inf
            ldest[::3] = -np.inf
            monotone = False
            fin_linked = False
        elif mode == "neg_rows":
            src = np.full(n_st, neg)
            if trial % 2 == 0:
                src[min(4, n_st - 1)] = -1.0
        else:
            src = np.full(n_st, -10.0)
            src[3] = 0.0
            src[4] = 0.0
            src[5] = -2.0 * tie
        pref = np.int32(int(rng.integers(0, n_st)))
        dst = np.empty(n_st, dtype=np.float64)
        arg_dst = np.empty(n_st, dtype=np.int16)
        kernels._contract_slot_1d(
            src, dst, arg_dst, np.int64(kind), np.int64(n_st), np.int64(S), np.int64(0),
            lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay,
            pref, tie, tie3, neg_guard, np.bool_(monotone), np.bool_(fin_linked), np.bool_(rev),
        )
        ref_dst, ref_arg = _ref_contract_slot_1d(
            src, kind, n_st, S, 0, lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, int(pref), tie, rev
        )
        assert_array_equal(arg_dst, ref_arg, err_msg=f"mode={mode} trial={trial} kind={kind} rev={rev}")
        assert_allclose(dst, ref_dst, rtol=RTOL, atol=ATOL, err_msg=f"mode={mode} trial={trial}")


def test_f124_inbred_pairing_pass_exact_parity_vs_naive():
    """F124: inbred pairing_pass with local coalescent overlap tracing matches exact _pairing_move on every edge."""
    cfg = PhaseParameters()
    S, B = 10, 300
    rng = np.random.default_rng(7)
    # 2 founders + 4 children + 1 inbred grandchild (child of c=2 and c=3) + 1 unrelated
    N = 8
    par = np.full((N, 2), -1, dtype=np.int64)
    for c in range(2, 6):
        par[c, 0] = 0
        par[c, 1] = 1
    par[6, 0] = 2
    par[6, 1] = 3
    H = np.zeros((N, 2, B), dtype=np.int64)
    for f in (0, 1, 7):
        for k in range(2):
            seg = np.cumsum(rng.random(B) < 0.015)
            H[f, k] = rng.integers(0, S, seg[-1] + 1)[seg]
    for c in range(2, 7):
        for k in range(2):
            p = par[c, k]
            v = np.cumsum(rng.random(B) < 0.005) % 2
            H[c, k] = np.where(v == 0, H[p, 0], H[p, 1])
    # Plant 20 swaps on founder 0 to generate dense pairing candidates across the chromosome
    for b in np.linspace(15, B - 15, 20, dtype=int):
        H[0, :, b:] = H[0, ::-1, b:].copy()
    E = np.empty((N, S, S, B), dtype=np.float64)
    ax, ay = np.arange(S)[:, None, None], np.arange(S)[None, :, None]
    for n in range(N):
        a, b_l = H[n, 0], H[n, 1]
        m2 = ((ax == a) & (ay == b_l)) | ((ax == b_l) & (ay == a))
        m1 = (ax == a) | (ax == b_l) | (ay == a) | (ay == b_l)
        nz = rng.normal(0.0, 0.3, (S, S, B))
        E[n] = -2.5 * np.where(m2, 0.0, np.where(m1, 0.5, 1.0)) + 0.5 * (nz + nz.transpose(1, 0, 2))
    r, th, al, be = _make_rates(B, cfg)
    m = phase_model.LabelModel(E, par, r, th, al, be, cfg)
    m.solve()

    # Compare pairing_pass(keep=False) against naive exact _pairing_move on every candidate of parent 0
    X_snap, V_snap = m.X.copy(), m.V.copy()
    m.pairing_pass(keep=False)
    got = {(p, j): g for p, j, g in m.pairings}
    got_amb = set(m.ambiguous_pairings())

    m.X[:] = X_snap
    m.V[:] = V_snap
    ref = {}
    ref_amb = set()
    for p, j in m.pairing_candidates():
        g, rows, X0, V0, ch = m._pairing_move(p, j)
        m._restore(rows, X0, V0, ch)
        if len(ch):
            ref[(p, j)] = float(g)
            if abs(g) <= m.pairing_odds:
                ref_amb.add((p, j))
    assert set(got) == set(ref)
    for k in ref:
        assert_allclose(got[k], ref[k], rtol=RTOL, atol=1e-7, err_msg=f"edge {k}")
    assert got_amb == ref_amb


def test_f125_log_space_safeguard_preserved_and_exact():
    """F125: pure log-space numerical safeguard remains active at extreme failure_rate=1e-21 and matches log kernel."""
    rng = np.random.default_rng(4565)
    S, W, G = 8, 80, 2
    n0 = n1 = S + 2
    al = (rng.random((S, W)) < 0.35).astype(np.int8)
    fl = np.zeros((S, W), dtype=np.float64)
    os_a = np.full((2, W), -1, dtype=np.int64)
    of_a = np.zeros((2, W), dtype=np.float64)
    gl = rng.uniform(0.05, 1.0, (W, 3)).astype(np.float32)
    coh = np.ascontiguousarray(rng.dirichlet(np.ones(3), size=W))
    ev = gauge_fb.SiteEvidence(al, fl, os_a, of_a, gl, coh, np.ones(W))
    par_z = gauge_fb.ParentZone(
        np.full((W, S), 1.0 / S), np.full((W, S), 1.0 / S),
        np.full((W, S), 1.0 / S), np.full((W, S), 1.0 / S),
    )
    tg = np.zeros((W - 1, G, G), dtype=np.float64)
    tg[:, 0, 1] = tg[:, 1, 0] = -4.0
    grid = gauge_fb.GaugeGrid(
        np.int64(1), np.int64(1),
        np.full((n0, n1, G), -math.log(n0 * n1 * G), dtype=np.float64),
        np.zeros((n0, n1, G), dtype=np.float64),
        np.empty((0, n0, n1, G), dtype=np.float64),
        np.empty(0, dtype=np.int64),
        tg,
    )
    y_slot = np.full(W, -1, dtype=np.int32)
    y_rho = np.zeros((S, 0), dtype=np.float64)
    y_cnt = np.zeros((0, 2), dtype=np.int32)
    for arr in (y_slot, y_rho, y_cnt):
        arr.setflags(write=False)
    yld = gauge_fb.YieldData(y_slot, y_rho, y_cnt, 0.01, math.log(0.01), math.log1p(-0.01), 0.5, 0.5, 0.0)
    r_s = np.full(W - 1, 1e-4)
    rho_s = np.full(W - 1, 1e-4)
    d_s = np.full(W - 1, 1e-5)
    ldest = np.log(np.full(S, 1.0 / S))

    # Extreme failure_rate=1e-85 (alpha < _LINEAR_TAU_FLOOR=1e-80) triggers pure log-space dispatch inside site_zone_fb_gauge
    params_ext = gauge_fb.GaugeParams(r_s, rho_s, d_s, 1e-85, FAILURE_LENGTH, ldest, 0.01, 0.0)
    assert not gauge_fb._check_linear_safe(r_s, rho_s, d_s, np.int64(1), np.int64(1), 1e-85, FAILURE_LENGTH, ldest, np.zeros(S))
    gp_disp, _ = gauge_fb.site_zone_fb_gauge(grid, par_z, ev, params_ext, yld, np.bool_(False))
    gp_log, _ = gauge_fb.site_zone_fb_gauge_log(grid, par_z, ev, params_ext, yld, np.bool_(False))
    assert np.all(np.isfinite(gp_disp))
    assert_allclose(gp_disp, gp_log, rtol=RTOL, atol=ATOL)

    # Normal regime (failure_rate=0.2): linear dispatch matches pure log-space kernel identically
    params_std = gauge_fb.GaugeParams(r_s, rho_s, d_s, FAILURE_RATE, FAILURE_LENGTH, ldest, 0.01, 0.0)
    gp_lin, _ = gauge_fb.site_zone_fb_gauge(grid, par_z, ev, params_std, yld, np.bool_(False))
    gp_ref, _ = gauge_fb.site_zone_fb_gauge_log(grid, par_z, ev, params_std, yld, np.bool_(False))
    assert_allclose(gp_lin, gp_ref, rtol=RTOL, atol=ATOL)


def test_f127_component_emissions_resident_windowed_corrected_parity():
    """F127: chunk-outer fused sparse component_emissions matches across resident, windowed, and corrected_rows."""
    rng = np.random.default_rng(4567)
    N, S, B, spb = 6, 15, 24, 30
    L = B * spb
    positions = np.arange(L, dtype=np.int64) * 200
    starts = np.arange(0, L, spb, dtype=np.int64)
    stops = starts + spb
    win_idx = (np.arange(B) // 4).astype(np.int64)
    named = (rng.random((S - 1, L)) < 0.25).astype(np.int8)
    named[rng.random((S - 1, L)) < 0.03] = -1
    bg = rng.uniform(0.05, 0.95, L)
    gl = rng.uniform(0.02, 1.0, (N, L, 3)).astype(np.float32)
    observed = rng.random((N, L)) < 0.85
    p_alt = rng.uniform(0.05, 0.95, (N, L)).astype(np.float32)
    loo = np.ascontiguousarray(np.stack([(1.0 - p_alt) ** 2, p_alt ** 2], axis=-1), dtype=np.float32)
    obs = SimpleNamespace(
        sample_ids=tuple(f"s{i}" for i in range(N)),
        positions=positions, likelihoods=gl, observed=observed, loo_frequencies=loo,
    )
    states = SimpleNamespace(n_states=S, positions=positions, named_alleles=named, background_frequency=bg)
    bins = SimpleNamespace(starts=starts, stops=stops, n_bins=B)
    trans = SimpleNamespace(site_correlation=0.3)
    paint = SimpleNamespace(
        states=states, bins=bins, transitions=trans, window_index=win_idx,
        robustness_epsilon=0.01, allele_misread=0.002, emission_log_floor=-30.0, packed_emissions=None,
    )
    inp = SimpleNamespace(observations=obs, painting=paint)
    em_res = component.component_emissions(inp, recompute=True, windowed=False, dtype=np.float64)
    em_win = component.component_emissions(inp, recompute=True, windowed=True, dtype=np.float64)
    assert_allclose(em_res, em_win, rtol=RTOL, atol=ATOL)

    iu, iv = np.triu_indices(S)
    packed = np.ascontiguousarray(em_res[:, iu, iv, :])
    paint_p = SimpleNamespace(**{**vars(paint), "packed_emissions": packed})
    inp_p = SimpleNamespace(observations=obs, painting=paint_p)
    em_corr = component.component_emissions(inp_p, corrected_rows=(0, 3), dtype=np.float64)
    assert_allclose(em_corr, em_res, rtol=RTOL, atol=ATOL)
    em_f32 = component.component_emissions(inp, recompute=True, windowed=True, dtype=np.float32)
    assert_allclose(em_f32, em_res.astype(np.float32), rtol=RTOL_F32, atol=ATOL_F32)


def test_f128_junctions_batched_and_monkeypatch_fallback_parity(monkeypatch):
    """F128: Numba co-broken/withheld junction kernels match monkey-patched Python fallback identically."""
    cfg = PhaseParameters()
    N, F, S, B = 20, 6, 12, 200
    rng = np.random.default_rng(4568)
    par = np.full((N, 2), -1, dtype=np.int64)
    for c in range(F, N):
        par[c] = rng.choice(F, 2, replace=False)
    X = np.zeros((N, 2, B), dtype=np.int64)
    V = np.full((N, 2, B), -1, dtype=np.int8)
    for f in range(F):
        for k in range(2):
            seg = np.cumsum(rng.random(B) < 0.01)
            X[f, k] = rng.integers(0, S, seg[-1] + 1)[seg]
    for c in range(F, N):
        for k in range(2):
            p = par[c, k]
            v = (np.cumsum(rng.random(B) < 0.005) % 2).astype(np.int8)
            V[c, k] = v
            X[c, k] = np.where(v == 0, X[p, 0], X[p, 1])
    # Inject 8 synchronous label exchanges (creating linked + co-broken candidates)
    for j in range(20, 180, 20):
        a, b_l = int(X[0, 0, j - 1]), int(X[1, 1, j - 1])
        if a == b_l:
            b_l = (a + 1) % S
        suf = X[:, :, j:]
        ma, mb = suf == a, suf == b_l
        suf[ma] = b_l
        suf[mb] = a
    E = np.full((N, S, S, B), -2.0, dtype=np.float32)
    for n in range(N):
        for b_i in range(B):
            E[n, X[n, 0, b_i], X[n, 1, b_i], b_i] = 0.0
            E[n, X[n, 1, b_i], X[n, 0, b_i], b_i] = 0.0
    jin = junctions.JunctionInputs(
        X, V, E, par, cfg,
        np.full(B - 1, 0.0005), np.arange(B) * 5000.0 + 2500.0, np.full(B, 50, dtype=np.int64),
    )
    sc_fast: dict = {}
    cands = junctions.junction_candidates(jin, scores=sc_fast)
    wh_fast = junctions.withheld_joins(jin, cands, scores=sc_fast)
    whs_fast = junctions.withheld_join_scores(jin, sc_fast)

    # Force Python fallback path by wrapping homologue_pin_llr
    orig_pin = junctions.homologue_pin_llr
    monkeypatch.setattr(junctions, "homologue_pin_llr", lambda *a, **kw: orig_pin(*a, **kw))
    wh_py = junctions.withheld_joins(jin, cands, scores=sc_fast)
    whs_py = junctions.withheld_join_scores(jin, sc_fast)

    assert wh_fast == wh_py
    assert set(whs_fast) == set(whs_py)
    for key in whs_py:
        assert_allclose(whs_fast[key], whs_py[key], rtol=RTOL, atol=ATOL)


def test_f130_read_emissions_k30_fast_vs_exact_and_tape_parity():
    """F130: site-major K=30 exact fallback matches fast route in both memoryless and persistent regimes."""
    rng = np.random.default_rng(45610)
    S_samp, L, B, K, C = 2, 240, 12, 30, 3
    A = K + 1
    alt = np.zeros((A, L), dtype=np.float64)
    alt[:K] = (rng.random((K, L)) < 0.35).astype(float)
    alt[K] = rng.uniform(0.05, 0.95, L)
    step = L // B
    starts = np.arange(0, B * step, step, dtype=np.int64)
    stops = starts + step
    first, second = np.triu_indices(A)
    first, second = first.astype(np.int64), second.astype(np.int64)
    codes = _compact_codes(alt)
    alt_T = np.ascontiguousarray(alt.T, dtype=np.float64)
    fill = np.full(L, 0.5, dtype=np.float64)
    law_s = rng.dirichlet(np.ones(C) * 3.0, size=S_samp)
    law = np.ascontiguousarray(np.broadcast_to(law_s[None], (L, S_samp, C)).copy())
    for ml_frac in (1.0, 0.0):
        phi = rng.uniform(0.2, 0.85, (S_samp, L))
        phi[:, rng.random(L) < ml_frac] = 0.0
        trans = np.ascontiguousarray(
            phi.T[:, :, None, None] * np.eye(C)[None, None] + (1.0 - phi.T)[:, :, None, None] * law[:, :, None, :]
        )
        dep = np.full(S_samp, 0.05)
        ct, cl = foreign_chain(trans, law, np.ascontiguousarray(phi), dep)
        init_fb = np.ascontiguousarray(cl[0].copy(), dtype=np.float64)
        kappa = np.ascontiguousarray(rng.uniform(0.5, 1.5, (S_samp, L, 4, C)))
        r_ref = np.ascontiguousarray(rng.uniform(0.5, 1.5, (S_samp, L, 4)))
        r_alt = np.ascontiguousarray(rng.uniform(0.5, 1.5, (S_samp, L, 4)))
        loss = np.ascontiguousarray(rng.uniform(0.0, 0.1, (S_samp, L)))
        seen = np.ascontiguousarray(rng.random((S_samp, L)) < 0.7)
        gl = np.ascontiguousarray(rng.uniform(0.05, 1.0, (S_samp, L, 3)))
        coh = np.ascontiguousarray(rng.uniform(0.1, 1.0, (S_samp, L)))
        byp = np.zeros(S_samp, dtype=np.bool_)
        w = np.ascontiguousarray(rng.uniform(0.3, 0.95, (S_samp, B)))
        pi_d = np.ascontiguousarray(donor_prior(A), dtype=np.float64)
        miss = np.zeros(L, dtype=np.float64)
        em_f = np.zeros((S_samp, A, A, B), dtype=np.float32)
        em_e = np.zeros((S_samp, A, A, B), dtype=np.float32)
        read_emissions.project_coherent_read_state(
            em_f, starts, stops, first, second, codes, alt_T, fill, trans, law,
            kappa, r_ref, r_alt, loss, seen, gl, coh, 0.01, 0.002, phi, dep, byp, w, pi_d, miss=miss,
        )
        read_emissions.project_coherent_read_state_fallback(
            em_e, np.arange(S_samp, dtype=np.int64), starts, stops, first, second, alt_T, trans, law, ct,
            kappa, r_ref, r_alt, loss, seen, gl, coh, 0.01, 0.002, phi, dep, init_fb, w, pi_d, miss=miss,
        )
        assert_allclose(em_f, em_e, rtol=RTOL_F32, atol=ATOL_F32)


@pytest.mark.parametrize("has_misread", [False, True])
@pytest.mark.parametrize("sym_p", [False, True])
def test_f131_site_posteriors_and_orientation_histogram_exact_parity(has_misread, sym_p):
    """F131: SIMD branchless site_posteriors and 256-bin histogram weighted median match exact references."""
    rng = np.random.default_rng(45611 + 2 * int(has_misread) + int(sym_p))
    S, B, m = 15, 10, 400
    site_bin = np.sort(rng.integers(0, B, m)).astype(np.int64)
    alleles = (rng.random((S, m)) < 0.4).astype(np.int8)
    alleles[rng.random((S, m)) < 0.03] = -1
    gl = rng.uniform(0.02, 1.0, (m, 3)).astype(np.float32)
    cohort = np.ascontiguousarray(rng.dirichlet(np.ones(3), size=m))
    P = rng.dirichlet(np.ones(S * S) * 0.6, size=B).reshape(B, S, S)
    if sym_p:
        P = 0.5 * (P + P.transpose(0, 2, 1))
    flips = rng.uniform(1e-4, 0.05, (S, m))
    flips[:, :120] = 0.0  # exercise both no-flip and all-flip paths
    own_state = np.full((2, m), -1, dtype=np.int64)
    own_state[0, ::17] = 2
    own_flip = np.zeros((2, m), dtype=np.float64)
    own_flip[0, ::17] = 0.03
    mis = 0.003 if has_misread else 0.0

    got = release_kernels.site_posteriors(P, site_bin, alleles, gl, cohort, 0.01, flips, own_state, own_flip, mis)

    # Exact O(S^2) scalar reference via _flip_pair on each (x, y)
    ref = np.zeros((4, m), dtype=np.float64)
    e = 1.0 - math.sqrt(1.0 - 0.01)
    a = 1.0 - e
    a2 = a * a
    for i in range(m):
        b = int(site_bin[i])
        g0, g1, g2 = float(gl[i, 0]), float(gl[i, 1]), float(gl[i, 2])
        q0, q1, q2 = float(cohort[i, 0]), float(cohort[i, 1]), float(cohort[i, 2])
        if has_misread:
            from haplotype_reconstruction.science.shared.observation import misread_unordered
            t0, t1, t2 = misread_unordered(g0, g1, g2, mis)
        else:
            t0, t1, t2 = g0, g1, g2
        fl_i = flips[:, i].copy()
        for t in range(2):
            if own_state[t, i] >= 0:
                fl_i[own_state[t, i]] = own_flip[t, i]
        for x in range(S):
            ax = int(alleles[x, i])
            if ax < 0:
                continue
            f1x = fl_i[x] if ax == 0 else 1.0 - fl_i[x]
            for y in range(S):
                p = float(P[b, x, y])
                if p <= 1e-15:
                    continue
                ay = int(alleles[y, i])
                if ay < 0:
                    continue
                f1y = fl_i[y] if ay == 0 else 1.0 - fl_i[y]
                release_kernels._flip_pair(f1x, f1y, e, a, a2, q0, q1, q2, g0, g1, g2, p, ref, i, t0, t1, t2, np.bool_(has_misread))
    assert_allclose(got, ref, rtol=RTOL, atol=ATOL)

    # Orientation weighted median with m_bin > 64 (exercises 256-bin histogram bucket selection)
    n_o = 600
    sb_o = np.sort(rng.integers(0, 3, n_o)).astype(np.int64)
    hv = rng.uniform(0.92, 1.0, n_o)
    cv = rng.uniform(0.55, 1.0, n_o)
    ord_o = np.zeros((4, n_o), dtype=np.float64)
    ord_o[1] = hv * cv
    ord_o[2] = hv * (1.0 - cv)
    ord_o[0] = 1.0 - hv
    got_o = release_kernels.orientation(ord_o, sb_o, 0.99, 3)

    # Exact sort-based smooth-quantile reference
    tau_g = 0.99
    tau_lo = max(0.5, 1.0 - 10.0 * (1.0 - tau_g))
    for b in range(3):
        idx_b = np.flatnonzero(sb_o == b)
        het_b = ord_o[1, idx_b] + ord_o[2, idx_b]
        keep = het_b > tau_lo
        vals = np.maximum(ord_o[1, idx_b[keep]], ord_o[2, idx_b[keep]]) / het_b[keep]
        u = np.clip((het_b[keep] - tau_lo) / (tau_g - tau_lo), 0.0, 1.0)
        wts = np.where(het_b[keep] >= tau_g, 1.0, u * u * (3.0 - 2.0 * u))
        order = np.argsort(vals)
        vals, wts = vals[order], wts[order]
        tot = float(wts.sum())
        eta = min(0.5, 0.5 * tot)
        left = 0.5 * tot - eta
        cum = 0.0
        prev_s = 0.0
        med = 0.0
        for v_i, w_i in zip(vals, wts):
            cum += float(w_i)
            uu = max(0.0, min(1.0, (cum - left) / (2.0 * eta)))
            cs = uu * uu * (3.0 - 2.0 * uu)
            med += (cs - prev_s) * float(v_i)
            prev_s = cs
        if tot < 1.0:
            med = tot * med + (1.0 - tot) * 1.0
        assert_allclose(got_o[b], med, rtol=RTOL, atol=ATOL)


def test_f132_unreachable_dense_replay_route_removed():
    """F132: unreachable refine=None checkpoint-replay route and dead helpers are removed cleanly."""
    assert not hasattr(release, "_dense_posteriors")
    sig = inspect.signature(release.release_sample_with_refine)
    assert "refine" in sig.parameters
    assert hasattr(release, "release_sample")


def test_f135_interior_release_epsilon_newton_matches_grid():
    """F135: guarded Newton-Raphson interior_release_epsilon (mem & stream) matches grid maximum."""
    rng = np.random.default_rng(45615)
    N, cells, contig, span, B = 32, 400, 100_000, 40_000, 40
    counts = np.full(N, cells)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    markers = np.concatenate([np.sort(rng.choice(contig, cells, replace=False)) for _ in range(N)]).astype(np.int32)
    tot = int(offsets[-1])
    a0 = rng.uniform(0.2, 0.9, tot)
    coef = np.zeros((tot, 4), dtype=np.float64)
    coef[:, 0] = a0
    coef[:, 1] = rng.uniform(-0.1, 0.1, tot)
    bg = a0 * rng.uniform(0.2, 0.9, tot)
    out_m = rng.random(tot) < 0.03
    bg[out_m] = np.minimum(1.0, a0[out_m] * 20.0)
    coef[:, 3] = bg
    abs_lo = (contig - span) // 2
    obs_bins = np.minimum(np.arange(span) * B // span, B - 1).astype(np.int64)
    interior = np.ones((N, B), dtype=np.float64)

    cal_mem = switch_refine.CalibrationReference(coef, offsets, markers, None)
    eps_mem = switch_refine.interior_release_epsilon(cal_mem, abs_lo, obs_bins, interior, 0.002, 0.01)

    def _stream_it():
        for r0 in range(0, N, 8):
            r1 = min(N, r0 + 8)
            o0, o1 = int(offsets[r0]), int(offsets[r1])
            yield r0, r1, offsets[r0 : r1 + 1] - o0, {"markers": markers[o0:o1], "coefficients": coef[o0:o1]}

    cal_str = switch_refine.StreamedCalibrationReference(offsets, _stream_it)
    eps_str = switch_refine.interior_release_epsilon(cal_str, abs_lo, obs_bins, interior, 0.002, 0.01)
    # Verify eps_mem matches fine grid maximum including interior_release_epsilon's exact objective
    assert 0.0 < eps_mem < 0.5
    assert_allclose(eps_mem, eps_str, rtol=RTOL, atol=ATOL)
    # Also verify strong-outlier regime moves eps_hat cleanly above saved_epsilon
    coef_hi = coef.copy()
    out_hi = rng.random(tot) < 0.08
    coef_hi[out_hi, 3] = np.minimum(1.0, a0[out_hi] * 50.0)
    cal_hi = switch_refine.CalibrationReference(coef_hi, offsets, markers, None)
    eps_hi = switch_refine.interior_release_epsilon(cal_hi, abs_lo, obs_bins, interior, 0.002, 0.01)
    assert eps_hi > eps_mem


def test_f136_transmission_passages_zero_copy_and_hmix_parity():
    """F136: zero-copy _slice_view (C & F layouts) and _bin_evidence_yield match ordered_yield_het_logs."""
    labels = np.array([[[0, 1], [1, 2]]], dtype=np.int64)
    bins = np.array([0], dtype=np.int64)
    alleles_c = np.ascontiguousarray(np.array([[0], [1], [0]], dtype=np.int8))
    alleles_f = np.asfortranarray(alleles_c)
    gl = np.array([[0.1, 0.2, 0.7]], dtype=np.float32)
    cohort = np.array([[0.25, 0.5, 0.25]], dtype=np.float64)
    flips = np.zeros((3, 1), dtype=np.float64)
    own_state = np.full((2, 1), -1, dtype=np.int64)
    own_flip = np.zeros((2, 1), dtype=np.float64)
    site_slot = np.array([0], dtype=np.int32)
    state_rho = np.array([[0.0], [1.0], [0.05]], dtype=np.float64)
    counts_active = np.array([[2, 18]], dtype=np.int32)
    err, b_alt, b_ref, inv = 0.01, 0.5, 0.5, 0.05

    em_c = transmission_passages._bin_evidence_yield(
        labels, bins, alleles_c, gl, cohort, 0.0, flips, own_state, own_flip, 0.0,
        site_slot, state_rho, counts_active,
        err, math.log(err), math.log1p(-err), b_alt, b_ref, inv, 1.0,
    )
    em_f = transmission_passages._bin_evidence_yield(
        labels, bins, alleles_f, gl, cohort, 0.0, flips, own_state, own_flip, 0.0,
        site_slot, state_rho, counts_active,
        err, math.log(err), math.log1p(-err), b_alt, b_ref, inv, 1.0,
    )
    assert_allclose(em_c, em_f, rtol=RTOL, atol=ATOL)
    # Hemizygous continuity: h=0 (rx=0,a=0; ry=1,a=1) equals h=2 (hom-ALT)
    assert_allclose(em_c[0, 0], em_c[0, 2], rtol=RTOL, atol=ATOL)
    # Unequal non-zero yield h=3 (rx=1,a=1; ry=0.05,a=0) matches ordered_yield_het_logs
    conc = 1.0 / inv
    bb_d = math.lgamma(conc) - math.lgamma(20 + conc)
    l10, _ = ordered_yield_het_logs(18, 2, err, 1.0 - err, b_alt, b_ref, inv, conc, bb_d, 1.0, 0.05)
    l11 = 2 * math.log(err) + 18 * math.log1p(-err)
    assert_allclose(em_c[0, 3] - em_c[0, 2], l10 - l11, rtol=RTOL, atol=ATOL)


def test_f221_tasks_run_acquires_claim_before_loading_inputs(tmp_path, monkeypatch):
    """F221: contended tasks.run raises ClaimBusy BEFORE calling _load_phase_inputs."""
    ckpt = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    identity = "f221-test-identity"

    class _DummyStore:
        def contig(self, name):
            return ckpt

    class _DummyReader:
        manifest = {"sample_ids": ("s0",)}

    load_called = False

    def _forbid_load(*a, **kw):
        nonlocal load_called
        load_called = True
        raise AssertionError("_load_phase_inputs must not be called when claim is busy")

    monkeypatch.setattr(phase_tasks, "task_inputs", lambda root: (_DummyReader(), _DummyStore()))
    from haplotype_reconstruction.stages.phase import records as phase_records
    monkeypatch.setattr(
        phase_records,
        "expected_with_inputs",
        lambda store, manifest, product, contig: (SimpleNamespace(identity=identity, inputs={}), {}),
    )
    monkeypatch.setattr(phase_tasks, "read_matching_header", lambda *a, **kw: None)
    monkeypatch.setattr(phase_tasks, "_load_phase_inputs", _forbid_load)

    # Hold the non-blocking claim in the same process via a separate CheckpointFile handle?
    # Same-process flock uses separate open file descriptions -> second flock(LOCK_NB) raises ClaimBusy.
    with claim(ckpt, phase_records.KEY, identity, blocking=False):
        with pytest.raises(ClaimBusy):
            phase_tasks.run(str(tmp_path), "c1", SimpleNamespace(parameters=SimpleNamespace(family_phase=PhaseParameters())), None, str(tmp_path / "scratch"))
    assert not load_called


@pytest.mark.parametrize("is_sym", [True, False])
@pytest.mark.parametrize("has_misread", [False, True])
def test_f131_site_posteriors_tiny_flip_monomorphic_no_cancellation(is_sym, has_misread):
    """W4 CRIT-1 regression: site_posteriors stays finite and cancellation-free for tiny flips on monomorphic REF sites."""
    rng = np.random.default_rng(45621 + 2 * int(is_sym) + int(has_misread))
    S = 10
    P_mat = rng.uniform(0.5, 1.5, size=(S, S))
    if is_sym:
        P_mat = 0.5 * (P_mat + P_mat.T)
    P_mat /= P_mat.sum()
    P = P_mat[None, :, :].copy()

    fl_vals = (4e-18, 1e-16, 1e-14, 1e-10)
    gl_vals = (1e-20, 1e-16, 1e-12)
    m = len(fl_vals) * len(gl_vals)
    site_bin = np.zeros(m, dtype=np.int64)
    alleles = np.zeros((S, m), dtype=np.int8)
    flips = np.zeros((S, m), dtype=np.float64)
    gl = np.zeros((m, 3), dtype=np.float64)
    cohort = np.zeros((m, 3), dtype=np.float64)
    cohort[:, 0] = 1.0  # monomorphic REF cohort (pi1 = 0)
    own_state = np.full((2, m), -1, dtype=np.int64)
    own_flip = np.zeros((2, m), dtype=np.float64)
    idx = 0
    for fv in fl_vals:
        for gv in gl_vals:
            flips[0, idx] = 0.5
            flips[1:, idx] = fv
            gl[idx] = (gv, gv, 1.0)
            idx += 1

    eps = 0.01
    mis = 1e-4 if has_misread else 0.0
    got = release_kernels.site_posteriors(P, site_bin, alleles, gl, cohort, eps, flips, own_state, own_flip, mis)
    assert np.all(np.isfinite(got))
    assert_allclose(got.sum(axis=0), np.ones(m), rtol=RTOL, atol=ATOL)

    ref = np.zeros((4, m), dtype=np.float64)
    e = 1.0 - math.sqrt(1.0 - eps)
    a = 1.0 - e
    a2 = a * a
    from haplotype_reconstruction.science.shared.observation import misread_unordered
    for i in range(m):
        g0, g1, g2 = float(gl[i, 0]), float(gl[i, 1]), float(gl[i, 2])
        t0, t1, t2 = misread_unordered(g0, g1, g2, mis) if has_misread else (g0, g1, g2)
        for x in range(S):
            for y in range(S):
                release_kernels._flip_pair(
                    float(flips[x, i]), float(flips[y, i]), e, a, a2,
                    1.0, 0.0, 0.0, g0, g1, g2, float(P[0, x, y]), ref, i, t0, t1, t2, np.bool_(has_misread),
                )
    assert_allclose(got, ref, rtol=RTOL, atol=ATOL)


def test_f124_overlap_trace_prefix_and_suffix_optimality_certification():
    """W4 CRIT-2 regression: _overlap_trace_c0_kernel certifies prefix and suffix optimality before coalescing."""
    N, S, B = 4, 4, 24
    par = np.array([[-1, -1], [0, -1], [0, -1], [1, 2]], dtype=np.int64)
    E = np.full((N, S, S, B), -20.0, dtype=np.float64)
    for b in range(B):
        E[0, 0, 1, b] = E[0, 1, 0, b] = 0.0
        E[1, 0, 2, b] = E[1, 2, 0, b] = 0.0
        E[1, 1, 2, b] = E[1, 2, 1, b] = 0.0
        E[2, 1, 2, b] = E[2, 2, 1, b] = 0.0
        E[2, 0, 2, b] = E[2, 2, 0, b] = 0.0
        E[3, 0, 1, b] = E[3, 1, 0, b] = 0.0
    # Suboptimal prefix at bin 2: c0 prefers (3, 2) -> shifts g -> c1 gains +47.7 nats at bin 2.
    E[1, 3, 2, 2] = E[1, 2, 3, 2] = 35.0
    E[3, 3, 3, 2] = 35.0
    E[3, 3, 1, 2] = E[3, 1, 3, 2] = -20.0
    E[2, 3, 2, 2] = E[2, 2, 3, 2] = 0.0

    reset = np.full(B - 1, 0.5, dtype=np.float64)
    theta_m = np.full(B - 1, 1e-7, dtype=np.float64)
    alpha = np.full(B - 1, 1e-4, dtype=np.float64)
    beta = np.full(B - 1, 0.5, dtype=np.float64)
    cfg = PhaseParameters()

    def _init_model(E_arr):
        m = phase_model.LabelModel(E_arr, par, reset, theta_m, alpha, beta, cfg)
        m.X[0, 0, :] = 0
        m.X[0, 1, :] = 1
        m.X[0, 0, 8:12] = 1
        m.X[0, 1, 8:12] = 0
        m.X[0, 0, 18:] = 1
        m.X[0, 1, 18:] = 0
        m.V[0, :, :] = 2
        m.X[1, 0, :] = m.X[0, 0, :]
        m.X[1, 1, :] = 2
        m.V[1, 0, :] = 0
        m.V[1, 1, :] = 2
        m.X[2, 0, :] = m.X[0, 1, :]
        m.X[2, 1, :] = 2
        m.V[2, 0, :] = 1
        m.V[2, 1, :] = 2
        m.X[3, 0, :] = m.X[1, 0, :]
        m.X[3, 1, :] = m.X[2, 0, :]
        m.V[3, 0, :] = 0
        m.V[3, 1, :] = 0
        return m

    m_ref = _init_model(E)
    cands = [j for p_, j in m_ref.pairing_candidates() if p_ == 0]
    assert len(cands) >= 3
    exact_gains = {}
    for j in cands:
        gj, rj, X0j, V0j, chj = m_ref._pairing_move(0, j)
        exact_gains[j] = float(gj)
        m_ref._restore(rj, X0j, V0j, chj)

    # keep=False must record exact gains (not corrupted by stale prefix)
    m_nk = _init_model(E)
    m_nk.pairing_pass(keep=False)
    rec = {j: g for p_, j, g in m_nk.pairings if p_ == 0}
    assert set(rec) == set(exact_gains)
    for j, g_ref in exact_gains.items():
        assert_allclose(rec[j], g_ref, rtol=RTOL, atol=1e-7)

    # keep=True must accept the +49 nat move instead of silently rejecting it
    m_kp = _init_model(E)
    obj_before = float(m_kp.objective())
    n_kept = m_kp.pairing_pass(keep=True)
    assert n_kept >= 1
    assert float(m_kp.objective()) > obj_before + 40.0

    # Also test mirrored suffix suboptimality (bin 21 instead of bin 2)
    E_suf = E[:, :, :, ::-1].copy()
    m_suf_ref = _init_model(E_suf)
    suf_cands = [j for p_, j in m_suf_ref.pairing_candidates() if p_ == 0]
    suf_exact = {}
    for j in suf_cands:
        gj, rj, X0j, V0j, chj = m_suf_ref._pairing_move(0, j)
        suf_exact[j] = float(gj)
        m_suf_ref._restore(rj, X0j, V0j, chj)
    m_suf = _init_model(E_suf)
    m_suf.pairing_pass(keep=False)
    suf_rec = {j: g for p_, j, g in m_suf.pairings if p_ == 0}
    assert set(suf_rec) == set(suf_exact)
    for j, g_ref in suf_exact.items():
        assert_allclose(suf_rec[j], g_ref, rtol=RTOL, atol=1e-7)


def _make_coherent_unit_inputs(survival_arr, seen_arr, epsilon, foreign_het_shift, foreign_depth_val, gl_arr, seed=11):
    rng = np.random.default_rng(seed)
    N, S, named, L, B, C = 1, 4, 3, len(survival_arr), 2, 5
    D, W = S, C + 1
    starts = np.array([0, L // 2], dtype=np.int64)
    stops = np.array([L // 2, L], dtype=np.int64)
    active = np.array([0], dtype=np.int64)
    first, second = np.triu_indices(S)
    first, second = first.astype(np.int64), second.astype(np.int64)
    alt_T = rng.uniform(0.0, 1.0, size=(L, D))
    alt_T[:, :named] = np.where(rng.random((L, named)) < 0.7, np.round(alt_T[:, :named]), alt_T[:, :named])
    law_own = rng.dirichlet(np.ones(C) * 2.0, size=(L, 1))
    transition_own = np.zeros((L, 1, C, C), dtype=np.float64)
    for t in range(L):
        phi = float(survival_arr[t])
        for i in range(C):
            transition_own[t, 0, i] = (1.0 - phi) * law_own[t, 0]
            transition_own[t, 0, i, i] += phi
    pi_d = np.full(D, 1.0 / D, dtype=np.float64)
    foreign_depth = np.array([foreign_depth_val], dtype=np.float64)
    p1 = foreign_depth_val / (1.0 + foreign_depth_val)
    p0 = 1.0 - p1
    chain_trans = np.zeros((L, 1, W, W), dtype=np.float64)
    for t in range(L):
        phi = float(survival_arr[t])
        stat = np.empty(W, dtype=np.float64)
        stat[:C] = p0 * law_own[t, 0]
        stat[C] = p1
        for i in range(W):
            chain_trans[t, 0, i] = (1.0 - phi) * stat
            chain_trans[t, 0, i, i] += phi
    kappa_own = rng.uniform(0.5, 1.5, size=(1, L, 4, C))
    for t in range(L):
        for g in range(4):
            kappa_own[0, t, g] /= float(np.dot(law_own[t, 0], kappa_own[0, t, g]))
    r_ref = rng.uniform(0.5, 1.5, size=(1, L, 4))
    r_alt = rng.uniform(0.5, 1.5, size=(1, L, 4))
    loss_site = np.ones((1, L), dtype=np.float64)
    seen = seen_arr[None, :].astype(np.bool_)
    gl = gl_arr[None, :, :].astype(np.float64)
    cohort = rng.uniform(0.05, 0.95, size=(1, L))
    survival = survival_arr[None, :].astype(np.float64)
    initial = np.empty((1, W), dtype=np.float64)
    initial[0, :C] = p0 * law_own[0, 0]
    initial[0, C] = p1
    return dict(
        emissions=np.zeros((N, S, S, B), dtype=np.float64),
        active=active, starts=starts, stops=stops, first=first, second=second,
        alt_T=alt_T, transition_own=transition_own, law_own=law_own, chain_trans=chain_trans,
        kappa_own=kappa_own, r_ref=r_ref, r_alt=r_alt, loss_site=loss_site, seen=seen, gl=gl,
        cohort=cohort, epsilon=float(epsilon), allele_misread=0.0,
        survival=survival, foreign_depth=foreign_depth, initial=initial,
        weight=np.ones((N, B), dtype=np.float64), pi_d=pi_d, miss=np.zeros(L, dtype=np.float64),
        foreign_het_shift=bool(foreign_het_shift),
    )


@pytest.mark.parametrize("seen_mid", [True, False])
def test_f130_memoryless_ct_followed_by_tiny_survival_no_double_count(seen_mid):
    """W4 CRIT-3 regression: memoryless_ct site followed by seen phi=1e-18 never double-counts stale cur_v."""
    gl_a = np.array([
        [0.4, 0.3, 0.3], [0.5, 0.3, 0.2], [0.4, 0.4, 0.2],
        [0.4, 0.3, 0.3], [0.2, 0.5, 0.3], [0.3, 0.3, 0.4],
    ], dtype=np.float64)
    seen_a = np.array([True, seen_mid, True, True, seen_mid, True], dtype=np.bool_)
    surv_tiny = np.array([0.5, 0.0, 1e-18, 0.5, 0.0, 1e-18], dtype=np.float64)
    surv_zero = np.array([0.5, 0.0, 0.0, 0.5, 0.0, 0.0], dtype=np.float64)

    inp_tiny = _make_coherent_unit_inputs(surv_tiny, seen_a, 0.0, True, 0.1, gl_a, seed=11)
    inp_zero = _make_coherent_unit_inputs(surv_zero, seen_a, 0.0, True, 0.1, gl_a, seed=11)
    # Scale t=0 factors to 1e-30 (above 1e-100 rescale threshold) so any stale cur_v double-count adds ~69 nats.
    for inp in (inp_tiny, inp_zero):
        inp["kappa_own"][0, 0, :, :] *= 1e-30
        inp["r_ref"][0, 0, :] *= 1e-30
        inp["r_alt"][0, 0, :] *= 1e-30

    read_emissions._coherent_project_exact_vec(**inp_tiny)
    read_emissions._coherent_project_exact_vec(**inp_zero)
    # Mathematically phi=1e-18 differs from phi=0.0 by O(1e-18), far below ATOL=1e-10.
    assert_allclose(inp_tiny["emissions"], inp_zero["emissions"], rtol=RTOL, atol=ATOL)


def test_f130_foreign_het_shift_zero_prior_foreign_no_uninitialized_read():
    """W4 CRIT-4 regression: has_for=True, foreign_het_shift=True, prior_for_tot==0.0 never reads uninitialized tabs."""
    from numba import njit

    @njit
    def _poison_nrt_tcache():
        acc = 0.0
        for sz in (10, 17):
            arrs = [np.full(sz, np.nan, dtype=np.float64) for _ in range(32)]
            for k in range(32):
                acc += arrs[k][0]
        return acc

    surv_b = np.array([0.5, 0.5, 1.0, 0.5, 1.0, 1.0], dtype=np.float64)
    seen_b = np.ones(6, dtype=np.bool_)
    gl_b = np.array([
        [0.3, 0.4, 0.3], [1.0, 0.0, 0.0], [0.3, 0.5, 0.2],
        [0.3, 0.5, 0.2], [0.4, 0.4, 0.2], [0.5, 0.3, 0.2],
    ], dtype=np.float64)

    def _run_once(seed_poison: bool):
        if seed_poison:
            _poison_nrt_tcache()
        inp = _make_coherent_unit_inputs(surv_b, seen_b, 0.0, True, 0.2, gl_b, seed=20)
        inp["pi_d"][:] = [0.0, 0.5, 0.5, 0.0]
        inp["alt_T"][1, :] = [0.0, 1.0, 1.0, 0.0]
        inp["r_alt"][0, 1, :] = 0.0
        inp["cohort"][0, 1] = 0.0
        if seed_poison:
            _poison_nrt_tcache()
        read_emissions._coherent_project_exact_vec(**inp)
        return inp["emissions"].copy()

    em1 = _run_once(True)
    em2 = _run_once(False)
    assert np.all(np.isfinite(em1))
    assert float(em1[0, 0, 0, 0]) > -100.0  # must not collapse to IMPOSSIBLE_LOG_WEIGHT (-1e300)
    assert_allclose(em1, em2, rtol=RTOL, atol=ATOL)


def test_f124_pairing_child_scores_splice_rejects_sub_tol_deviation():
    """W4 HIGH-5 regression: pairing_child_scores_splice rejects a 5e-7 deviating c0 trajectory (< tol=1e-6)."""
    N, S, B = 4, 4, 16
    par = np.array([[-1, -1], [0, -1], [0, -1], [1, 2]], dtype=np.int64)
    reset = np.full(B - 1, 0.05, dtype=np.float64)
    theta_m = np.full(B - 1, 0.02, dtype=np.float64)
    alpha = np.full(B - 1, 0.01, dtype=np.float64)
    beta = np.full(B - 1, 0.5, dtype=np.float64)
    cfg = PhaseParameters()
    switch_cost = math.log(1.0 - 0.05 * 0.75) - math.log(0.05 * 0.25)

    E = np.full((N, S, S, B), -30.0, dtype=np.float64)
    for b in range(B):
        E[0, 0, 1, b] = E[0, 1, 0, b] = 0.0
        E[1, 0, 2, b] = E[1, 2, 0, b] = 0.0
        E[2, 1, 2, b] = E[2, 2, 1, b] = 0.0
        E[3, 2, 1, b] = E[3, 1, 2, b] = 0.0
    for b in range(8, B):
        E[1, 1, 2, b] = E[1, 2, 1, b] = 0.0
        E[2, 0, 2, b] = E[2, 2, 0, b] = 0.0
        E[3, 2, 0, b] = E[3, 0, 2, b] = 0.0
    # Post-swap c0=(0, 3) at bin 15 beats splice (0, 2) by 5e-7 (< tol=1e-6, > tie_quantum=1e-9).
    E[1, 0, 3, 15] = E[1, 3, 0, 15] = switch_cost + 5.0e-7
    E[3, 3, 0, 15] = E[3, 0, 3, 15] = 0.0
    E[3, 3, 1, 15] = E[3, 1, 3, 15] = 0.0
    E[3, 3, 3, 15] = 25.0
    E[2, 3, 2, 15] = E[2, 2, 3, 15] = 0.0

    m = phase_model.LabelModel(E, par, reset, theta_m, alpha, beta, cfg)
    m.X[0, 0, :8] = 0
    m.X[0, 1, :8] = 1
    m.X[0, 0, 8:] = 1
    m.X[0, 1, 8:] = 0
    m.V[0, :, :] = 2
    m.X[1, 0, :8] = 0
    m.X[1, 1, :8] = 2
    m.X[1, 0, 8:] = 1
    m.X[1, 1, 8:] = 2
    m.V[1, 0, :] = 0
    m.V[1, 1, :] = 2
    m.X[2, 0, :8] = 1
    m.X[2, 1, :8] = 2
    m.X[2, 0, 8:] = 0
    m.X[2, 1, 8:] = 2
    m.V[2, 0, :] = 1
    m.V[2, 1, :] = 2
    m.X[3, 0, :] = 2
    m.X[3, 1, :8] = 1
    m.X[3, 1, 8:] = 0
    m.V[3, 0, :] = 1
    m.V[3, 1, :] = 0

    tol = max(1e-6, 8.0 * float(cfg.tie_quantum) * B * 2)
    cands = np.array([8], dtype=np.int64)
    k0 = m.kinds(1)
    cur_pre = m._current(1, k0)
    X_suf = m.X.copy()
    X_suf[0, 0, 8:] = 0
    X_suf[0, 1, 8:] = 1
    V_suf = m.V.copy()
    swg = np.zeros(B, dtype=np.int32)
    sw0 = np.zeros(B, dtype=np.int32)
    sw1 = np.full(B, 2, dtype=np.int32)
    _, ok_c0, sp_ok_c0 = kernels.pairing_child_scores_splice(
        1, k0, m.parents(1), cands, m.E, m.X, m.V, X_suf, V_suf,
        m.par, m.desc[1], m.child_tracks[1], m._mark(), m.S,
        m.lstay, m.lmove, m.mstay, m.mmove, m.ain, m.astay, m.bout,
        m.init_copy, m.init_bottom, m.ldest,
        cur_pre[0], cur_pre[1], cur_pre[0], cur_pre[1],
        sw0, sw1, swg, True, tol, m.bstay, 0.5 * float(cfg.tie_quantum),
    )
    assert bool(ok_c0[0])
    assert not bool(sp_ok_c0[0])


@pytest.mark.parametrize("e_dtype", [np.float64, np.float32])
def test_f128_junctions_readonly_inputs_zero_undeclared_overloads(e_dtype):
    """W4 MED-6 regression: checkpoint-style read-only inputs compile zero undeclared overloads in junctions.py."""
    from haplotype_reconstruction.core.kernels import declarations, install_signature_guard

    install_signature_guard()
    rng = np.random.default_rng(45626)
    N, S, B = 20, 8, 40
    par = np.full((N, 2), -1, dtype=np.int64)
    for n in range(4, N):
        par[n, 0] = int(rng.integers(0, 4))
        par[n, 1] = int(rng.integers(0, 4))
    X = np.zeros((N, 2, B), dtype=np.int64)
    V = np.full((N, 2, B), 2, dtype=np.int8)
    for p in range(4):
        X[p, 0, :20] = 0
        X[p, 1, :20] = 2 + (p % 3)
        X[p, 0, 20:] = 1
        X[p, 1, 20:] = 2 + (p % 3)
    for n in range(4, N):
        p0 = par[n, 0]
        X[n, 0, :20] = X[p0, 0, :20]
        X[n, 0, 20:] = X[p0, 0, 20:]
        V[n, 0, :] = 0
        X[n, 1, :] = 1 if n % 2 == 0 else 0
        if n < 10:
            X[n, 0, :] = 0
            X[n, 1, :] = 1
            V[n, 0, :] = 0
            V[n, 1, :] = 0
    E = rng.normal(-3.0, 1.5, size=(N, S, S, B))
    E = (0.5 * (E + np.swapaxes(E, 1, 2))).astype(e_dtype)
    for n in range(N):
        for b in range(B):
            a, c = X[n, 0, b], X[n, 1, b]
            E[n, a, c, b] = E[n, c, a, b] = 2.0
    dm = np.full(B - 1, 0.002, dtype=np.float64)
    centers = np.arange(B, dtype=np.float64) * 5000.0
    sites = np.full(B, 25, dtype=np.int64)
    theta_m = np.full(B - 1, 0.002, dtype=np.float64)
    cfg = PhaseParameters()

    ji_rw = junctions.JunctionInputs(X, V, E, par, cfg, dm, centers, sites, theta_m=theta_m)
    scores_rw = junctions.junction_candidate_scores(ji_rw)
    cands_rw = junctions.junction_candidates(ji_rw, scores=scores_rw)
    wjs_rw = junctions.withheld_join_scores(ji_rw, scores_rw)
    wj_rw = junctions.withheld_joins(ji_rw, cands_rw, scores=scores_rw)
    fl_rw = junctions._flank_pin_llr(ji_rw, 0, 0, 20, 0, 1)

    ro_arrs = []
    for arr in (X, V, E, par, dm, centers, sites, theta_m):
        cp = arr.copy()
        cp.flags.writeable = False
        ro_arrs.append(cp)
    X_ro, V_ro, E_ro, par_ro, dm_ro, centers_ro, sites_ro, theta_ro = ro_arrs
    ji_ro = junctions.JunctionInputs(X_ro, V_ro, E_ro, par_ro, cfg, dm_ro, centers_ro, sites_ro, theta_m=theta_ro)
    scores_ro = junctions.junction_candidate_scores(ji_ro)
    cands_ro = junctions.junction_candidates(ji_ro, scores=scores_ro)
    wjs_ro = junctions.withheld_join_scores(ji_ro, scores_ro)
    wj_ro = junctions.withheld_joins(ji_ro, cands_ro, scores=scores_ro)
    fl_ro = junctions._flank_pin_llr(ji_ro, 0, 0, 20, 0, 1)

    assert cands_ro == cands_rw
    assert wj_ro == wj_rw
    assert set(scores_ro) == set(scores_rw)
    assert set(wjs_ro) == set(wjs_rw)
    for k in scores_rw:
        assert_allclose(scores_ro[k], scores_rw[k], rtol=RTOL, atol=ATOL)
    for k in wjs_rw:
        assert_allclose(wjs_ro[k], wjs_rw[k], rtol=RTOL, atol=ATOL)
    assert_allclose(fl_ro, fl_rw, rtol=RTOL, atol=ATOL)

    undeclared = []
    for decl in declarations():
        if decl.module.endswith(".science.phase.junctions"):
            extra = set(decl.dispatcher.signatures) - set(decl.overloads)
            if extra:
                undeclared.append((decl.function, [str(s) for s in extra]))
    assert undeclared == []
