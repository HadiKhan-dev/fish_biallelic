"""Unit and equivalence tests for v4.46.0 phase transitions (A38-K03) and gauge_fb bundles (A38-B05)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import (
    decode_signature,
    declarations,
    encode_signature,
    install_signature_guard,
)
from haplotype_reconstruction.science.phase import gauge_fb, release_kernels, switch_refine as sr, transitions as tr
from haplotype_reconstruction.science.phase.gauge_fb import (
    GaugeGrid,
    GaugeParams,
    ParentZone,
    SiteEvidence,
    YieldData,
    site_zone_fb_gauge,
    site_zone_fb_gauge_log,
)
from haplotype_reconstruction.science.phase.parameters import IMPOSSIBLE_LOG_WEIGHT
from haplotype_reconstruction.science.phase.transitions import (
    failure_edge_params,
    lin_slot_from_packed,
    log_rate_slots,
    log_slot_from_packed,
    step_lin_bwd_2d,
    step_lin_fwd_2d,
    step_lin_rates_bwd_2d,
    step_lin_rates_fwd_2d,
    step_log_bwd_2d,
    step_log_fwd_2d,
    step_log_rates_bwd_2d,
    step_log_rates_fwd_2d,
)

NEG = IMPOSSIBLE_LOG_WEIGHT
_NG = NEG * 0.5


def _dense_slot_matrix(kind: int, S: int, c_stay: float, c_swap: float, l_ain: float, l_exit: float, l_bstay: float, lstay: np.ndarray, lmove: np.ndarray, ldest: np.ndarray) -> np.ndarray:
    """Explicit O(n^2) log-transition matrix matching LogSlot semantics."""
    n = S + 2 if kind == 1 else S
    mat = np.full((n, n), NEG, dtype=np.float64)
    if kind == 0:
        for s in range(S):
            for t in range(S):
                mat[s, t] = lstay[t] if s == t else lmove[t]
        return mat
    for s in range(n):
        for t in range(n):
            if s < 2 and t < 2:
                mat[s, t] = c_stay if s == t else c_swap
            elif s < 2:
                mat[s, t] = l_ain + ldest[t - 2] if (l_ain > _NG and ldest[t - 2] > _NG) else NEG
            elif t >= 2:
                lt = lstay[t - 2] if s == t else lmove[t - 2]
                mat[s, t] = l_bstay + lt if (l_bstay > _NG and lt > _NG) else NEG
            else:
                mat[s, t] = l_exit
    return mat


def _dense_rate_log_matrix(kind: int, r: float, rho: float, d_edge: float, f_rate: float, f_len: float, ldest: np.ndarray) -> np.ndarray:
    """Explicit O(n^2) log-transition matrix for the scalar-rate copying + failure chain."""
    S = len(ldest)
    cstay = math.log1p(-rho) if rho < 1.0 else NEG
    cmove = math.log(rho) if rho > 0.0 else NEG
    lmove = np.array([cmove + ld if (cmove > _NG and ld > _NG) else NEG for ld in ldest], dtype=np.float64)
    lstay = np.empty(S, dtype=np.float64)
    for l in range(S):
        lstay[l] = np.logaddexp(cstay, lmove[l]) if (cstay > _NG and lmove[l] > _NG) else max(cstay, lmove[l])
    if kind == 0:
        return _dense_slot_matrix(0, S, NEG, NEG, NEG, NEG, NEG, lstay, lmove, ldest)
    a_e, b_e = failure_edge_params(d_edge, f_rate, f_len)
    mstay = math.log1p(-r) if r < 1.0 else NEG
    mmove = math.log(r) if r > 0.0 else NEG
    astay = math.log1p(-a_e)
    bstay = math.log1p(-b_e)
    return _dense_slot_matrix(
        1, S,
        astay + mstay if mstay > _NG else NEG,
        astay + mmove if mmove > _NG else NEG,
        math.log(a_e),
        math.log(b_e) + math.log(0.5),
        bstay,
        lstay, lmove, ldest,
    )


def _lse2(arr: np.ndarray, axis) -> np.ndarray:
    m = np.max(arr, axis=axis, keepdims=True)
    ok = m > _NG
    shifted = np.where(ok & (arr > _NG), arr - np.where(ok, m, 0.0), -np.inf)
    s = np.sum(np.exp(shifted), axis=axis, keepdims=True)
    out = np.where(ok & (s > 0.0), m + np.log(np.where(s > 0.0, s, 1.0)), NEG)
    return np.squeeze(out, axis=axis)


@pytest.mark.parametrize("kind0,kind1", [(0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("S", [1, 5, 31])
def test_transitions_packed_lin_log_dense_and_adjoint_parity(kind0: int, kind1: int, S: int):
    """Packed linear and log 2D steppers match dense matrix products and satisfy the adjoint identity."""
    rng = np.random.default_rng(44600 + 100 * S + 10 * kind0 + kind1)
    B = 3
    b = 1
    dest = rng.dirichlet(np.ones(S))
    ldest = np.log(dest)
    # Build heterogeneous T0 != T1 with arbitrary non-uniform lstay/lmove (lstay > lmove).
    def _make_packed(kind: int) -> np.ndarray:
        lmove = np.log(rng.uniform(1e-4, 0.05, size=(B - 1, S)))
        lstay = lmove + rng.uniform(0.5, 4.0, size=(B - 1, S))
        r = rng.uniform(1e-3, 0.2, size=B - 1)
        a = rng.uniform(1e-3, 0.1, size=B - 1)
        bo = rng.uniform(1e-3, 0.1, size=B - 1)
        return release_kernels._pack_slot_transitions(
            kind, B, S, lstay, lmove, np.log1p(-r), np.log(r), np.log(a), np.log1p(-a), np.log(bo), ldest, np.log1p(-bo)
        )

    T0 = _make_packed(kind0)
    T1 = _make_packed(kind1)
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    x_log = rng.normal(-2.0, 1.5, size=(n0, n1))
    y_log = rng.normal(-2.0, 1.5, size=(n0, n1))
    x_lin = np.exp(x_log)
    y_lin = np.exp(y_log)

    tmp = np.empty((n0, n1))
    dst_lf = np.empty((n0, n1))
    dst_lb = np.empty((n0, n1))
    dst_gf = np.empty((n0, n1))
    dst_gb = np.empty((n0, n1))
    ca, cb = np.empty(n1), np.empty(n1)
    pref, ubuf = np.empty(S), np.empty(S)

    lin0 = lin_slot_from_packed(T0, b, np.empty(S), np.empty(S), np.empty(S))
    lin1 = lin_slot_from_packed(T1, b, np.empty(S), np.empty(S), np.empty(S))
    log0 = log_slot_from_packed(T0, b)
    log1 = log_slot_from_packed(T1, b)

    step_lin_fwd_2d(x_lin, tmp, dst_lf, ca, cb, S, lin0, lin1)
    step_lin_bwd_2d(y_lin, tmp, dst_lb, ca, cb, S, lin0, lin1)
    step_log_fwd_2d(x_log, tmp, dst_gf, pref, S, log0, log1, _NG)
    step_log_bwd_2d(y_log, tmp, dst_gb, pref, ubuf, S, log0, log1, _NG)

    # Tolerance well above float64 exp/log/sum reduction drift across up to 33x33 states.
    assert_allclose(np.log(dst_lf), dst_gf, rtol=1e-9, atol=1e-10)
    assert_allclose(np.log(dst_lb), dst_gb, rtol=1e-9, atol=1e-10)
    # Adjoint identity: <T x, y> == <x, T^T y>.
    assert_allclose(np.sum(dst_lf * y_lin), np.sum(x_lin * dst_lb), rtol=1e-9, atol=1e-10)
    assert_allclose(_lse2(dst_gf + y_log, axis=(0, 1)), _lse2(x_log + dst_gb, axis=(0, 1)), rtol=1e-9, atol=1e-10)

    if S <= 5:
        M0 = np.exp(_dense_slot_matrix(kind0, S, log0.c_stay, log0.c_swap, log0.l_ain, log0.l_exit, log0.l_bstay, log0.lstay, log0.lmove, log0.ldest))
        M1 = np.exp(_dense_slot_matrix(kind1, S, log1.c_stay, log1.c_swap, log1.l_ain, log1.l_exit, log1.l_bstay, log1.lstay, log1.lmove, log1.ldest))
        assert_allclose(dst_lf, M0.T @ x_lin @ M1, rtol=1e-9, atol=1e-10)
        assert_allclose(dst_lb, M0 @ y_lin @ M1.T, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("kind0,kind1", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_transitions_rate_extremes_and_axis_swap_symmetry(kind0: int, kind1: int):
    """Scalar-rate log steppers handle extreme rho/r/ldest (incl. -1000 and NEG) and obey axis-swap symmetry."""
    rng = np.random.default_rng(44699 + 3 * kind0 + kind1)
    S = 4
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    src = rng.normal(-3.0, 2.0, size=(n0, n1))

    for r_m, rho_c, ldest in (
        (0.0, 0.0, np.log([0.4, 0.3, 0.2, 0.1])),
        (0.5, 1.0, np.log([0.5, 0.2, 0.2, 0.1])),
        (0.0, 1.0, np.array([0.0, -1000.0, NEG, -50.0])),
        (0.03, 0.15, np.array([-0.5, -1.2, -1000.0, NEG])),
    ):
        d_edge, f_rate, f_len = 0.005, 0.2, 0.0025
        s0, s1 = log_rate_slots(kind0, kind1, r_m, rho_c, d_edge, f_rate, f_len, ldest, sr._NEG_GUARD)
        tmp, dst_f, dst_b = np.empty((n0, n1)), np.empty((n0, n1)), np.empty((n0, n1))
        step_log_rates_fwd_2d(src, tmp, dst_f, S, s0, s1, sr._NEG_GUARD)
        step_log_rates_bwd_2d(src, tmp, dst_b, S, s0, s1, sr._NEG_GUARD)

        M0 = _dense_rate_log_matrix(kind0, r_m, rho_c, d_edge, f_rate, f_len, ldest)
        M1 = _dense_rate_log_matrix(kind1, r_m, rho_c, d_edge, f_rate, f_len, ldest)
        ref_f = _lse2(src[:, None, :, None] + M0[:, :, None, None] + M1[None, None, :, :], axis=(0, 2))
        ref_b = _lse2(M0[:, :, None, None] + M1[None, None, :, :] + src[None, :, None, :], axis=(1, 3))
        # Tolerance well above float64 log-sum-exp ordering drift; impossible entries both sit <= _NG.
        live_f = (dst_f > sr._NEG_GUARD) | (ref_f > sr._NEG_GUARD)
        assert_allclose(dst_f[live_f], ref_f[live_f], rtol=1e-9, atol=1e-10)
        assert np.all(dst_f[~live_f] <= sr._NEG_GUARD)
        live_b = (dst_b > sr._NEG_GUARD) | (ref_b > sr._NEG_GUARD)
        assert_allclose(dst_b[live_b], ref_b[live_b], rtol=1e-9, atol=1e-10)
        assert np.all(dst_b[~live_b] <= sr._NEG_GUARD)

    # Scalar-rate linear/log parity and axis-swap symmetry: stepping src.T with (kind1, kind0) produces dst.T.
    ldest = np.log([0.4, 0.3, 0.2, 0.1])
    pi = np.exp(ldest)
    a_e, b_e = failure_edge_params(0.01, 0.2, 0.0025)
    x = np.exp(src)
    xt = np.ascontiguousarray(x.T)
    df, dft = np.empty((n0, n1)), np.empty((n1, n0))
    db, dbt = np.empty((n0, n1)), np.empty((n1, n0))
    step_lin_rates_fwd_2d(x, np.empty((n0, n1)), df, np.empty(n1), np.empty(n1), kind0, kind1, 0.02, 0.08, a_e, b_e, pi)
    step_lin_rates_fwd_2d(xt, np.empty((n1, n0)), dft, np.empty(n0), np.empty(n0), kind1, kind0, 0.02, 0.08, a_e, b_e, pi)
    step_lin_rates_bwd_2d(x, np.empty((n0, n1)), db, np.empty(n1), np.empty(n1), kind0, kind1, 0.02, 0.08, a_e, b_e, pi)
    step_lin_rates_bwd_2d(xt, np.empty((n1, n0)), dbt, np.empty(n0), np.empty(n0), kind1, kind0, 0.02, 0.08, a_e, b_e, pi)
    assert_allclose(dft, df.T, rtol=1e-9, atol=1e-10)
    assert_allclose(dbt, db.T, rtol=1e-9, atol=1e-10)
    r0, r1 = log_rate_slots(kind0, kind1, 0.02, 0.08, 0.01, 0.2, 0.0025, ldest, sr._NEG_GUARD)
    lgf, lgb = np.empty((n0, n1)), np.empty((n0, n1))
    step_log_rates_fwd_2d(src, np.empty((n0, n1)), lgf, S, r0, r1, sr._NEG_GUARD)
    step_log_rates_bwd_2d(src, np.empty((n0, n1)), lgb, S, r0, r1, sr._NEG_GUARD)
    assert_allclose(np.log(df), lgf, rtol=1e-9, atol=1e-10)
    assert_allclose(np.log(db), lgb, rtol=1e-9, atol=1e-10)

    # Degenerate S = 0 linked-only edge (no out-of-bounds access on pref or ldest).
    ld0 = np.empty(0, dtype=np.float64)
    z0, z1 = log_rate_slots(1, 1, 0.1, 0.1, 0.01, 0.2, 0.0025, ld0, sr._NEG_GUARD)
    src2 = np.array([[0.0, -1.0], [-2.0, -0.5]], dtype=np.float64)
    out2 = np.empty((2, 2))
    step_log_rates_fwd_2d(src2, np.empty((2, 2)), out2, 0, z0, z1, sr._NEG_GUARD)
    assert np.all(np.isfinite(out2))


@pytest.mark.parametrize("W,G,kind0,kind1,force_log,collapse", [
    (1, 1, 0, 0, False, False),
    (12, 2, 1, 0, False, False),
    (12, 2, 1, 1, False, True),
    (12, 2, 1, 1, True, False),
    (515, 2, 0, 1, False, False),
])
def test_gauge_bundle_matches_legacy_wrapper_and_log_fallback(
    W: int, G: int, kind0: int, kind1: int, force_log: bool, collapse: bool
):
    """Bundled site_zone_fb_gauge matches the legacy 36-arg wrapper and exact log-space fallback."""
    rng = np.random.default_rng(44650 + W + 17 * G + 5 * kind0 + kind1)
    S = 3
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    p0_h0 = rng.dirichlet(np.ones(S), size=W) if kind0 == 1 else sr._EMPTY_F2_W
    p0_h1 = rng.dirichlet(np.ones(S), size=W) if kind0 == 1 else sr._EMPTY_F2_W
    p1_h0 = rng.dirichlet(np.ones(S), size=W) if kind1 == 1 else sr._EMPTY_F2_W
    p1_h1 = rng.dirichlet(np.ones(S), size=W) if kind1 == 1 else sr._EMPTY_F2_W
    alleles = np.ascontiguousarray(rng.integers(-1, 2, size=(S, W), dtype=np.int8))
    flips = rng.uniform(0.0, 0.03, size=(S, W))
    own_state = np.full((2, W), -1, dtype=np.int64)
    own_flip = np.zeros((2, W), dtype=np.float64)
    gl = np.ascontiguousarray(rng.uniform(0.02, 1.0, size=(W, 3)).astype(np.float32))
    cohort = rng.dirichlet([2.0, 2.0, 2.0], size=W)
    temper = rng.uniform(1.0, 2.5, size=W)
    init_g = rng.normal(0.0, 1.0, size=(n0, n1, G))
    end_g = rng.normal(0.0, 1.0, size=(n0, n1, G))
    r_site = np.full(max(0, W - 1), 0.0 if force_log else 0.004, dtype=np.float64)
    rho_site = np.full(max(0, W - 1), 0.0 if force_log else 0.015, dtype=np.float64)
    d_site = np.full(max(0, W - 1), 0.004, dtype=np.float64)
    ldest = np.log(np.array([0.5, 0.3, 0.2], dtype=np.float64))
    if G == 2:
        n_b = 3
        child_em = rng.normal(-0.5, 0.4, size=(n_b, n0, n1, 2))
        sb_local = np.ascontiguousarray(np.arange(W, dtype=np.int64) % n_b)
        tg_site = np.full((max(0, W - 1), 2, 2), NEG, dtype=np.float64)
        if W > 1:
            tg_site[:, 0, 0] = 0.0
            tg_site[:, 1, 1] = 0.0
            tg_site[W // 2 - 1] = np.array([[-0.1, -1.8], [-1.8, -0.1]])
    else:
        child_em, sb_local, tg_site = sr._EMPTY_F4_W, sr._EMPTY_I1_W, sr._EMPTY_F3_W

    y_slot = np.full(W, -1, dtype=np.int32)
    y_slot[0] = 0
    y_slot.setflags(write=False)
    y_rho = np.array([[1.0], [0.3], [1.0]], dtype=np.float64)
    y_rho.setflags(write=False)
    y_counts = np.array([[7, 3]], dtype=np.int32)
    y_counts.setflags(write=False)
    y_err = 0.01
    y_args = (y_slot, y_rho, y_counts, y_err, math.log(y_err), math.log1p(-y_err), 0.5, 0.5, 0.05)

    grid = GaugeGrid(kind0, kind1, init_g, end_g, child_em, sb_local, tg_site)
    parents = ParentZone(p0_h0, p0_h1, p1_h0, p1_h1)
    ev = SiteEvidence(alleles, flips, own_state, own_flip, gl, cohort, temper)
    params = GaugeParams(r_site, rho_site, d_site, 0.2, 0.0025, ldest, 0.005, 0.01)
    yld = YieldData(*y_args)

    p_bun, lz_bun = site_zone_fb_gauge(grid, parents, ev, params, yld, collapse)
    p_leg, lz_leg = sr._site_zone_fb_gauge_onthefly(
        kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1,
        alleles, flips, own_state, own_flip, gl, cohort, temper, 0.005, 0.01,
        init_g, end_g, r_site, rho_site, d_site, 0.2, 0.0025, ldest,
        child_em, sb_local, tg_site, *y_args, collapse,
    )
    # Exact by construction: legacy wrapper calls the exact same compiled kernel with identical arguments.
    assert_array_equal(p_bun, p_leg)
    assert_array_equal(lz_bun, lz_leg)

    p_log, lz_log = site_zone_fb_gauge_log(grid, parents, ev, params, yld, collapse)
    # Linear and exact log-space sweeps agree well below meaningful scale across W <= 515.
    assert_allclose(p_bun, p_log, rtol=1e-9, atol=1e-10)
    assert_allclose(lz_bun, lz_log, rtol=1e-9, atol=1e-10)


def test_gauge_bundle_mirror_and_allele_swap_symmetry():
    """Bundled site_zone_fb_gauge is strictly symmetric under chain reversal (mirror) and 0/1 allele swap."""
    rng = np.random.default_rng(44677)
    W, S, G = 10, 3, 2
    n0 = n1 = S + 2
    p0_h0 = rng.dirichlet(np.ones(S), size=W)
    p0_h1 = rng.dirichlet(np.ones(S), size=W)
    p1_h0 = rng.dirichlet(np.ones(S), size=W)
    p1_h1 = rng.dirichlet(np.ones(S), size=W)
    alleles = np.ascontiguousarray(rng.integers(0, 2, size=(S, W), dtype=np.int8))
    flips = rng.uniform(0.0, 0.02, size=(S, W))
    own_state = np.full((2, W), -1, dtype=np.int64)
    own_flip = np.zeros((2, W), dtype=np.float64)
    gl = np.ascontiguousarray(rng.uniform(0.05, 1.0, size=(W, 3)).astype(np.float32))
    cohort = rng.dirichlet([2.0, 2.0, 2.0], size=W)
    temper = rng.uniform(1.0, 2.0, size=W)
    init_g = rng.normal(0.0, 0.8, size=(n0, n1, G))
    end_g = rng.normal(0.0, 0.8, size=(n0, n1, G))
    r_site = rng.uniform(0.002, 0.02, size=W - 1)
    rho_site = rng.uniform(0.005, 0.05, size=W - 1)
    d_site = rng.uniform(0.002, 0.02, size=W - 1)
    ldest = np.log(np.array([0.4, 0.35, 0.25], dtype=np.float64))
    child_em = rng.normal(-0.3, 0.3, size=(W, n0, n1, G))
    sb_local = np.arange(W, dtype=np.int64)
    tg = rng.normal(-0.5, 0.5, size=(W - 1, 2, 2))
    yld = YieldData(sr._EMPTY_I32_RO, sr._EMPTY_F2, sr._EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0)

    p_fwd, lz_fwd = site_zone_fb_gauge(
        GaugeGrid(1, 1, init_g, end_g, child_em, sb_local, tg),
        ParentZone(p0_h0, p0_h1, p1_h0, p1_h1),
        SiteEvidence(alleles, flips, own_state, own_flip, gl, cohort, temper),
        GaugeParams(r_site, rho_site, d_site, 0.2, 0.0025, ldest, 0.004, 0.01),
        yld, False,
    )
    # Mirror reversal: by detailed balance stat[x] T[x, y] = stat[y] T[y, x], reverse the site axis,
    # swap boundaries with stationary log-density shift (init_rev = end + log_stat, end_rev = init - log_stat),
    # and transpose each tg edge matrix.
    occ = 0.2 * 0.0025
    bottom = occ / (1.0 + occ)
    lstat_1d = np.concatenate(([math.log(0.5 * (1.0 - bottom))] * 2, math.log(bottom) + ldest))
    lstat = (lstat_1d[:, None] + lstat_1d[None, :])[:, :, None]
    p_rev, lz_rev = site_zone_fb_gauge(
        GaugeGrid(1, 1, np.ascontiguousarray(end_g + lstat), np.ascontiguousarray(init_g - lstat), np.ascontiguousarray(child_em[::-1]), sb_local, np.ascontiguousarray(tg[::-1].transpose(0, 2, 1))),
        ParentZone(np.ascontiguousarray(p0_h0[::-1]), np.ascontiguousarray(p0_h1[::-1]), np.ascontiguousarray(p1_h0[::-1]), np.ascontiguousarray(p1_h1[::-1])),
        SiteEvidence(np.ascontiguousarray(alleles[:, ::-1]), np.ascontiguousarray(flips[:, ::-1]), own_state, own_flip, np.ascontiguousarray(gl[::-1]), np.ascontiguousarray(cohort[::-1]), np.ascontiguousarray(temper[::-1])),
        GaugeParams(np.ascontiguousarray(r_site[::-1]), np.ascontiguousarray(rho_site[::-1]), np.ascontiguousarray(d_site[::-1]), 0.2, 0.0025, ldest, 0.004, 0.01),
        yld, False,
    )
    assert_allclose(p_rev[::-1], p_fwd, rtol=1e-9, atol=1e-10)
    assert_allclose(lz_rev[::-1], lz_fwd, rtol=1e-9, atol=1e-10)

    # 0/1 REF/ALT allele swap symmetry.
    p_sw, lz_sw = site_zone_fb_gauge(
        GaugeGrid(1, 1, init_g, end_g, child_em, sb_local, tg),
        ParentZone(p0_h0, p0_h1, p1_h0, p1_h1),
        SiteEvidence(np.ascontiguousarray(1 - alleles, dtype=np.int8), flips, own_state, own_flip, np.ascontiguousarray(gl[:, ::-1]), np.ascontiguousarray(cohort[:, ::-1]), temper),
        GaugeParams(r_site, rho_site, d_site, 0.2, 0.0025, ldest, 0.004, 0.01),
        yld, False,
    )
    assert_allclose(p_sw, p_fwd, rtol=1e-9, atol=1e-10)
    assert_allclose(lz_sw, lz_fwd, rtol=1e-9, atol=1e-10)


def test_phase_refactored_modules_overloads_and_codec_roundtrip():
    """Every @kernel in transitions, gauge_fb, switch_refine, and release_kernels has cache=True, unique overloads,
    zero undeclared compiled signatures, and clean manifest codec round-trip for NamedTuple signatures."""
    install_signature_guard()
    _ = (tr, gauge_fb, sr, release_kernels)
    mods = {
        "haplotype_reconstruction.science.phase.transitions",
        "haplotype_reconstruction.science.phase.gauge_fb",
        "haplotype_reconstruction.science.phase.switch_refine",
        "haplotype_reconstruction.science.phase.release_kernels",
    }
    found = 0
    for decl in declarations():
        if decl.module not in mods:
            continue
        found += 1
        assert decl.cache, f"{decl.module}.{decl.function} missing cache=True"
        assert len(decl.overloads) == len(set(decl.overloads)), f"duplicate overloads in {decl.module}.{decl.function}"
        extra = set(decl.dispatcher.signatures) - set(decl.overloads)
        assert not extra, f"undeclared overloads in {decl.module}.{decl.function}: {extra}"
        for sig in decl.overloads:
            assert decode_signature(encode_signature(sig)) == sig
    assert found >= 60
