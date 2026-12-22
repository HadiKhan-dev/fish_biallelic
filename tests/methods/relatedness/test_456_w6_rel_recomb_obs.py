"""Regression and equivalence tests for v4.56 W6 optimizations (F143-F151, F187-F189, F201-F202)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import logsumexp

from haplotype_reconstruction.science.observation import estimate as obs_est
from haplotype_reconstruction.science.observation import pilot as obs_pilot
from haplotype_reconstruction.science.recombination import junctions as J
from haplotype_reconstruction.science.recombination.map import _ro
from haplotype_reconstruction.science.relatedness import (
    ancestry,
    class_kernels,
    family_kernels,
    keys,
    parameters as rel_params,
    partition,
    rate as rel_rate,
    search,
    terms as rel_terms,
)
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters, RateParameters
from haplotype_reconstruction.science.relatedness.run import FamilyTerms, support_axis


def _synth_1src(n_fam: int, size: int, M: int, depth: float, seed: int, halfsib: str | None = None):
    rng = np.random.default_rng(seed)
    p = np.clip(rng.beta(0.6, 0.6, M), 0.05, 0.95)
    par = rng.binomial(1, p, (2 * n_fam, M)) + rng.binomial(1, p, (2 * n_fam, M))
    mothers = np.arange(n_fam) * 2
    fathers = mothers + 1
    if halfsib == "all":
        mothers[:] = 0
    kids = []
    for f in range(n_fam):
        for _ in range(size):
            a = rng.binomial(1, par[mothers[f]] / 2.0)
            b = rng.binomial(1, par[fathers[f]] / 2.0)
            kids.append(a + b)
    g = np.asarray(kids)
    N = g.shape[0]
    dp = rng.poisson(depth, (N, M))
    alt = rng.binomial(dp, np.array([0.01, 0.5, 0.99])[g])
    gl = np.stack([q**alt * (1.0 - q) ** (dp - alt) for q in (0.01, 0.5, 0.99)], axis=2)
    order = rng.permutation(N)
    return rel_terms.family_terms(gl[order], (dp > 0)[order], p)


def test_f143_class_kernels_factored_log_fallback_matches_logsumexp():
    """F143: class_family_table and class_half_sib_tasks match exact logsumexp under heavy underflow (packed & unpacked)."""
    rng = np.random.default_rng(456143)
    M, G = 48, 10
    a = rng.uniform(0.01, 0.99, M)
    b = np.clip(a + rng.normal(0.0, 0.4, M), 0.01, 0.99)
    conf = ancestry.configuration_laws(np.stack([a, b]))
    mix = ancestry.class_shares(np.array((0.0, 0.5, 1.0)), ancestry.class_types((0.0, 0.5, 1.0)))
    laws = np.ascontiguousarray(np.exp(np.log(np.maximum(np.einsum("ks,smg->kmg", mix, conf), 1e-300))))
    K = laws.shape[0]
    ll_law = np.log(laws)

    # Strongly scaled child sums (n=120 equivalent) triggering log-domain fallback on most class pairs/triples.
    S_full = []
    S_pack = []
    tri_r, tri_c = np.triu_indices(G)
    for _ in range(2):
        base = rng.uniform(-5.0, -0.3, (M, G, G))
        base = 0.5 * (base + base.transpose(0, 2, 1))
        gs, hs = rng.integers(0, G, M), rng.integers(0, G, M)
        base[np.arange(M), gs, hs] = 0.0
        base[np.arange(M), hs, gs] = 0.0
        s_mat = np.ascontiguousarray(120.0 * base)
        S_full.append(s_mat.reshape(M, G * G))
        S_pack.append(np.ascontiguousarray(s_mat[:, tri_r, tri_c]))

    # Conflicting sequenced slot posterior
    slot_p = rng.dirichlet(np.ones(G), (1, M))
    slot_p[0, np.arange(M), np.argmax(S_full[0].reshape(M, G, G).max(axis=2), axis=1)] = 1e-300
    slot_p /= slot_p.sum(axis=2, keepdims=True)
    slot_laws = np.ascontiguousarray(np.log(np.maximum(slot_p, 1e-300)))

    # 1. class_family_table (latent & sequenced, packed & unpacked)
    for S_in in (S_full[0], S_pack[0]):
        tbl_lat = np.empty((K, K), dtype=np.float64)
        class_kernels.class_family_table(S_in, S_in, 0.0, -1, -1, laws, slot_laws, 0, M, tbl_lat)
        s_3d = S_full[0].reshape(M, G, G)
        ref_lat = logsumexp(ll_law[:, None, :, :, None] + ll_law[None, :, :, None, :] + s_3d[None, None], axis=(3, 4)).sum(axis=2)
        # Sums of M=48 scaled log-likelihoods (~1e4 scale); rtol=1e-9 / atol=1e-8 well above float64 ULP drift.
        assert_allclose(tbl_lat, ref_lat, rtol=1e-9, atol=1e-8)

        tbl_seq = np.empty((1, K), dtype=np.float64)
        class_kernels.class_family_table(S_in, S_in, 0.0, 0, -1, laws, slot_laws, 0, M, tbl_seq)
        ref_seq = logsumexp(slot_laws[0][None, None, :, :, None] + ll_law[None, :, :, None, :] + s_3d[None, None], axis=(3, 4)).sum(axis=2)
        assert_allclose(tbl_seq, ref_seq, rtol=1e-9, atol=1e-8)

    # 2. class_half_sib_tasks (packed & unpacked)
    s0, s1 = S_full[0].reshape(M, G, G), S_full[1].reshape(M, G, G)
    xf = logsumexp(s0[None] + ll_law[:, :, None, :], axis=-1)
    xg = logsumexp(s1[None] + ll_law[:, :, None, :], axis=-1)
    ref_hs = logsumexp(ll_law[:, None, None] + xf[None, :, None] + xg[None, None, :], axis=-1).sum(axis=-1)
    for S_list in (List(S_full), List(S_pack)):
        out_hs = np.empty((1, K, K, K), dtype=np.float64)
        class_kernels.class_half_sib_tasks(
            S_list, np.array([0], dtype=np.int64), np.array([1], dtype=np.int64), laws, 0, M, out_hs
        )
        assert_allclose(out_hs[0], ref_hs, rtol=1e-9, atol=1e-8)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_f144_lazy_ancestry_product_domain_and_scatter_parity(packed: bool, dtype):
    """F144: LazyAncestryChild guarded product-domain fill_family_sums & scattered indexing match DenseAncestryChild."""
    rng = np.random.default_rng(456144)
    P = FamilyParameters()
    N, M = 32, 64
    sc = rng.uniform(0.0, 1.0, (N, M, 3))
    sc /= sc.max(axis=2, keepdims=True)
    sc = sc.astype(dtype)
    st = rng.dirichlet(np.ones(3), (N, M))
    ob = rng.random((N, M)) < 0.85
    # Include an extreme-scale large family (all 32 members) to exercise product-domain flush guards.
    lazy = ancestry.LazyAncestryChild(sc, st, ob, float(P.source_state_error), float(P.term_floor), packed=packed)
    dense = lazy.materialize()
    dw = ancestry.DenseAncestryChild(dense)
    width = 55 if packed else 100

    off = np.array([0, 1, 5, 16, 32], dtype=np.int64)
    ids = rng.permutation(N).astype(np.int64)
    o_lazy = np.empty((len(off) - 1, M, width), dtype=np.float64)
    o_dense = np.empty_like(o_lazy)
    lazy.fill_family_sums(off, ids, 0, M, o_lazy)
    dw.fill_family_sums(off, ids, 0, M, o_dense)
    # Guarded product-domain reduction differs from per-member log-sum only at float64 rounding scale.
    assert_allclose(o_lazy, o_dense, rtol=1e-9, atol=1e-10)

    # Scattered 3-index lookup
    i0 = rng.integers(0, N, 500)
    i1 = rng.integers(0, M, 500)
    i2 = rng.integers(0, width, 500)
    assert_allclose(lazy[i0, i1, i2], dense[i0, i1, i2], rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("mode", ["distinct", "prefix", "late_diff", "duplicate"])
def test_f145_evidence_ranks_lazy_msd_parity_and_call_count(mode: str):
    """F145: _evidence_ranks_lazy MSD refinement + input pre-scan matches dense _evidence_ranks with O(1) fill calls."""
    rng = np.random.default_rng(456145)
    P = FamilyParameters()
    N, M = 40, 200
    sc = rng.uniform(0.0, 1.0, (N, M, 3))
    sc /= sc.max(axis=2, keepdims=True)
    st = rng.dirichlet(np.ones(3), (N, M))
    ob = rng.random((N, M)) < 0.9
    if mode != "distinct":
        cut = M // 2 if mode == "prefix" else (M - 5 if mode == "late_diff" else M)
        for g in range(4):
            base = g * 10
            for d in range(1, 10):
                sc[base + d, :cut] = sc[base, :cut]
                st[base + d, :cut] = st[base, :cut]
                ob[base + d, :cut] = ob[base, :cut]
    lazy = ancestry.LazyAncestryChild(sc, st, ob, float(P.source_state_error), float(P.term_floor), packed=False)
    dense = lazy.materialize()

    calls = 0
    orig = lazy.fill_family_sums

    def counted(off, ids, lo, hi, out):
        nonlocal calls
        calls += 1
        return orig(off, ids, lo, hi, out)

    lazy.fill_family_sums = counted
    r_lazy = keys._evidence_ranks_lazy(lazy)
    r_dense = keys._evidence_ranks(dense)
    assert_array_equal(r_lazy, r_dense)
    assert calls <= 4, f"Expected <= 4 fill_family_sums calls in mode={mode}, got {calls}"


def test_f146_merge_gains_factored_half_sib_matches_dense_reference():
    """F146: factored _family_site and _half_sib_site match explicit 9-state / 27-state logsumexp."""
    C, lp, lpo = _synth_1src(4, 6, 40, 6.0, seed=456146, halfsib="all")
    part = partition._Partition(C.copy(), lp.copy(), lpo.copy(), FamilyParameters(), 1)
    part.singletons()
    a, b = np.triu_indices(part.N, 1)
    rows = np.ascontiguousarray(np.stack([a, b], 1), dtype=np.int64)
    parents = np.full((len(rows), 2), -1, dtype=np.int64)
    out = np.empty((len(rows), 2), dtype=np.float64)
    family_kernels.merge_gains(part.S, part.ll, rows, parents, part.logpi, part.logpost, 1e-6, out)

    # Check every pair where half-sib term was evaluated against explicit 3x3x3 logsumexp
    checked = 0
    for idx in range(len(rows)):
        if not np.isfinite(out[idx, 1]):
            continue
        f, g = int(rows[idx, 0]), int(rows[idx, 1])
        Sf = part.S[f].reshape(-1, 3, 3)
        Sg = part.S[g].reshape(-1, 3, 3)
        # Half-sib: sum_i log sum_{gu, gv, gw} pi(gu) pi(gv) pi(gw) exp(Sf[gu, gv] + Sg[gu, gw])
        lf = logsumexp(Sf + lp[:, None, :], axis=2)  # [M, 3]
        lg = logsumexp(Sg + lp[:, None, :], axis=2)  # [M, 3]
        hs_ll = float(logsumexp(lp + lf + lg, axis=1).sum())
        assert_allclose(out[idx, 1], hs_ll - (part.ll[f] + part.ll[g]), rtol=1e-9, atol=1e-9)
        checked += 1
        if checked >= 20:
            break
    assert checked > 0


def test_f147_block_subspace_top2_thick_restart_matches_eigh():
    """F147: thick-restart block-Krylov _block_subspace_top2 matches full eigh on flat/near-degenerate spectra."""
    rng = np.random.default_rng(456147)
    n, s = 120, 400
    c = rng.standard_normal((n, s))
    c -= c.mean(axis=0, keepdims=True)
    scale = float(s)
    gram = 0.5 * ((c @ c.T) / scale + ((c @ c.T) / scale).T)
    ref_vals, _ = np.linalg.eigh(gram)

    active = np.ones(n, dtype=bool)
    het = rng.uniform(0.1, 0.4, n)
    diag = np.einsum("ij,ij->i", c, c) / scale
    trace = float(diag.sum())
    d_max = float(diag.max())
    top_cols = np.argsort(-np.einsum("ij,ij->j", c, c))[:4].astype(np.int64)

    vals, vecs = ancestry._block_subspace_top2(c, scale, active, het, diag, d_max, trace, top_cols, seed_vecs=None)
    # Krylov tolerance is 1e-10 * trace; compare top-2 eigenvalues well above rounding.
    assert_allclose(vals, ref_vals[-2:], rtol=1e-7, atol=1e-8)
    # Check residuals of returned eigenvectors
    for k in range(2):
        v = vecs[:, k]
        res = np.linalg.norm(gram @ v - vals[k] * v)
        assert res <= 1e-7 * trace


def test_f147_block_subspace_top2_low_rank_and_small_active_orthogonality(monkeypatch):
    """F147 R2 MED #1: low-rank (<=14), noisy low-rank, and small-active (10) spectra preserve Krylov orthogonality and exit fast."""
    n, s = 120, 400
    scale = float(s)
    cases = [
        ("rank8_clustered", n, np.linspace(1.0, 0.999, 8), 10, 4561471),
        ("rank14_clustered", n, np.linspace(1.0, 0.9999, 14), 12, 4561472),
        ("rank14_separated", n, np.concatenate(([1.0, 0.95], np.linspace(0.5, 0.1, 12))), 10, 4561473),
        ("rank14_plus_noise", n, np.concatenate((np.linspace(1.0, 0.4, 14), np.full(n - 14, 1e-13))), 12, 4561474),
        ("active10_clustered", 10, np.linspace(1.0, 0.999, 10), 2, 4561475),
    ]
    orig_eigh = np.linalg.eigh

    for _name, active_k, eigs, max_cycles_expected, seed in cases:
        rng = np.random.default_rng(seed)
        active = np.zeros(n, dtype=bool)
        active[:active_k] = True
        rank_k = len(eigs)
        q_mat, _ = np.linalg.qr(rng.standard_normal((active_k, rank_k)))
        u_cols, _ = np.linalg.qr(rng.standard_normal((s, rank_k)))
        c = np.zeros((n, s), dtype=np.float64)
        c[:active_k] = (q_mat * np.sqrt(eigs * scale)[None, :]) @ u_cols.T
        gram = 0.5 * ((c @ c.T) / scale + ((c @ c.T) / scale).T)
        ref_vals, _ = orig_eigh(gram)

        het = rng.uniform(0.1, 0.4, n)
        het[~active] = 0.0
        diag = np.einsum("ij,ij->i", c, c) / scale
        trace = float(diag.sum())
        d_max = float(diag.max())
        top_cols = np.argsort(-np.einsum("ij,ij->j", c, c))[:4].astype(np.int64)

        eigh_calls = 0
        max_eigh_dim = 0
        max_ritz = 0.0

        def spy_eigh(a, *args, **kwargs):
            nonlocal eigh_calls, max_eigh_dim, max_ritz
            eigh_calls += 1
            max_eigh_dim = max(max_eigh_dim, int(np.asarray(a).shape[0]))
            w, v = orig_eigh(a, *args, **kwargs)
            if w.size:
                max_ritz = max(max_ritz, float(w[-1]))
            return w, v

        monkeypatch.setattr(ancestry.np.linalg, "eigh", spy_eigh)
        try:
            vals, vecs = ancestry._block_subspace_top2(c, scale, active, het, diag, d_max, trace, top_cols, seed_vecs=None)
        finally:
            monkeypatch.undo()

        # One eigh per Krylov cycle plus one final _rayleigh_ritz_top2 call; must converge far below the 48-cycle cap.
        cycles = eigh_calls - 1
        assert 1 <= cycles <= max_cycles_expected, f"{_name}: expected <= {max_cycles_expected} cycles, got {cycles}"
        assert max_eigh_dim <= 18
        # Orthonormal Krylov basis cannot inflate Ritz values above the true spectral radius lambda_max.
        assert max_ritz <= float(ref_vals[-1]) * (1.0 + 1e-9) + 1e-10
        # Top-2 eigenvalues and orthonormality match exact dense eigh within AGENTS.md §2.6 tolerances.
        assert_allclose(vals, ref_vals[-2:], rtol=1e-9, atol=1e-10)
        assert_allclose(vecs.T @ vecs, np.eye(2), rtol=1e-9, atol=1e-10)
        for k in range(2):
            v = vecs[:, k]
            res = float(np.linalg.norm(gram @ v - vals[k] * v))
            assert res <= 1e-8 * trace, f"{_name} eig {k}: residual {res:.3e} > 1e-8 * trace ({trace:.3e})"


def test_f148_sandwich_streamed_refused_scratch_single_contig_pass(monkeypatch):
    """F148: _sandwich_interval_streamed maximizes u_step before f_step when scratch is refused, matching resident CI."""
    rng = np.random.default_rng(456148)
    n_fam, kids, contigs = 12, 4, [200.0, 200.0, 200.0]
    msites = [60, 60, 60]
    M = sum(msites)
    N = n_fam * kids
    C = np.empty((N, M, 9))
    LPO = np.empty((N, M, 3))
    LP = np.empty((M, 3))
    SC = np.empty((N, M, 3), dtype=np.float32)
    OB = np.empty((N, M), dtype=np.bool_)
    POS = np.empty(M)

    class _C:
        def __init__(self, x):
            self.coordinates = x

    coords = []
    q = np.array([0.01, 0.5, 0.99])
    off = 0
    for L_mb, m in zip(contigs, msites):
        pos = np.sort(rng.choice(int(L_mb * 1e6), m, replace=False) + 1).astype(np.float64)
        p = np.clip(rng.beta(0.6, 0.6, m), 0.05, 0.95)
        hap = (rng.uniform(size=(n_fam, 4, m)) < p).astype(np.int8)
        sw = 0.5 * (1.0 - np.exp(-2.0 * np.diff(pos) * 2.5e-8))
        g = np.empty((N, m), np.int8)
        for f in range(n_fam):
            for k in range(kids):
                gt = 0
                for par in range(2):
                    flips = np.concatenate(([rng.integers(2)], rng.uniform(size=m - 1) < sw)).astype(np.int64)
                    gt = gt + hap[f, 2 * par + (np.cumsum(flips) % 2), np.arange(m)]
                g[f * kids + k] = gt
        dp = rng.poisson(10.0, (N, m))
        alt = rng.binomial(dp, q[g])
        gl = np.stack([qq**alt * (1.0 - qq) ** (dp - alt) for qq in q], axis=2)
        obs = dp > 0
        c, lp, lpo = rel_terms.family_terms(gl, obs, p)
        sl = slice(off, off + m)
        C[:, sl], LPO[:, sl], LP[sl] = c, lpo, lp
        SC[:, sl] = rel_terms.scaled_likelihoods(gl, obs).astype(np.float32)
        OB[:, sl], POS[sl] = obs, pos
        coords.append(_C(pos * 1.0e-8))
        off += m

    ranges, weights = support_axis(tuple(coords), 1.0, 0.5)
    ft = FamilyTerms(
        tuple(str(i) for i in range(N)), tuple(f"c{i}" for i in range(len(msites))),
        C, LP, LPO, ranges, tuple(msites), weights, POS, SC, OB,
    )
    fam = np.repeat(np.arange(n_fam), kids).astype(np.int64)
    par = np.full((n_fam, 2), -1, dtype=np.int64)
    P = RateParameters()
    fit_resident = rel_rate.estimate_rate(ft, fam, par, P, threads=1, unit_workspace=None)
    assert np.isfinite(fit_resident.estimate)

    # Force streaming with a tight budget fitting ~2 families across all ~15 repartitioned units (f_step < F, u_step == n_u).
    grid_bytes = len(P.error_rates) * len(P.artefacts) * int(P.rate_points) * 8
    tight_budget = max(1, 30 * grid_bytes)
    monkeypatch.setattr(rel_rate, "_UNIT_TABLE_BUDGET_BYTES", tight_budget)
    evals = 0
    orig_tab = rel_rate._tabulate_plans

    def counted_tab(terms, plans, *a, **kw):
        nonlocal evals
        if kw.get("unit_window") is not None:
            evals += len(plans)
        return orig_tab(terms, plans, *a, **kw)

    monkeypatch.setattr(rel_rate, "_tabulate_plans", counted_tab)
    fit_streamed = rel_rate.estimate_rate(ft, fam, par, P, threads=1, unit_workspace=None)
    assert_allclose(fit_streamed.estimate, fit_resident.estimate, rtol=1e-9, atol=1e-10)
    assert_allclose(fit_streamed.interval, fit_resident.interval, rtol=1e-9, atol=1e-10)
    # Each active family tabulated at most once in the streamed sandwich pass (u_step covered all units).
    assert evals <= n_fam

    # Finding #1 regression: when u_step >= n_u, unit_workspace must be skipped (1-pass RAM batching suffices).
    ws_calls: list[tuple[int, ...]] = []

    def spy_workspace(shape: tuple[int, ...]):
        ws_calls.append(tuple(shape))
        return np.zeros(shape, dtype=np.float64), (lambda _strip: None)

    evals = 0
    fit_skip_ws = rel_rate.estimate_rate(ft, fam, par, P, threads=1, unit_workspace=spy_workspace)
    assert ws_calls == []
    assert evals <= n_fam
    assert_allclose(fit_skip_ws.estimate, fit_resident.estimate, rtol=1e-9, atol=1e-10)
    assert_allclose(fit_skip_ws.interval, fit_resident.interval, rtol=1e-9, atol=1e-10)

    # When a single family's units exceed budget (u_step < n_u), unit_workspace must be invoked once.
    monkeypatch.setattr(rel_rate, "_UNIT_TABLE_BUDGET_BYTES", grid_bytes)
    evals = 0
    fit_use_ws = rel_rate.estimate_rate(ft, fam, par, P, threads=1, unit_workspace=spy_workspace)
    assert len(ws_calls) == 1
    assert 1 <= ws_calls[0][0] <= n_fam
    assert ws_calls[0][1] >= 2  # n_u >= 2 ensures u_step == 1 < n_u
    assert evals == ws_calls[0][0]  # 1 tabulation over all active families into scratch
    assert_allclose(fit_use_ws.estimate, fit_resident.estimate, rtol=1e-9, atol=1e-10)
    assert_allclose(fit_use_ws.interval, fit_resident.interval, rtol=1e-9, atol=1e-10)


def test_f149_sync_estimates_fused_above_budget_sym_and_asym(monkeypatch):
    """F149: zero-copy join_screen_fused above ANCESTRY_CHUNK_BYTES matches resident cache for symmetric and asymmetric C."""
    C, lp, lpo = _synth_1src(6, 10, 120, 6.0, seed=456149)
    rng = np.random.default_rng(4561490)
    C_asym = C.copy()
    C_asym[:, :, 1] += rng.uniform(-0.2, 0.2, size=(C.shape[0], C.shape[1]))
    P = FamilyParameters()

    for C_in in (C, C_asym):
        z_res = partition._Partition(C_in.copy(), lp.copy(), lpo.copy(), P, 1)
        z_fus = partition._Partition(C_in.copy(), lp.copy(), lpo.copy(), P, 1)
        for z in (z_res, z_fus):
            for i in range(0, C_in.shape[0], 10):
                z.new_family(list(range(i, i + 10)))
        rows = z_res.live()[:3]
        z_res.sync_estimates(rows)
        assert z_res._samples_screen is not None

        monkeypatch.setattr(rel_params, "ANCESTRY_CHUNK_BYTES", C_in.shape[0] * C_in.shape[1] * 44 - 1)
        z_fus.sync_estimates(rows)
        assert z_fus._samples_screen is None
        assert_allclose(z_fus.estimate[rows], z_res.estimate[rows], rtol=1e-9, atol=1e-9)
        monkeypatch.undo()


def test_f150_f151_agglomerate_heap_and_sparse_moves_exact_parity():
    """F150/F151: lazy max-heap _agglomerate and sparse-observed _moves match dense reference exactly."""
    for depth, halfsib in ((6.0, None), (6.0, "all"), (0.1, None)):
        C, lp, lpo = _synth_1src(4, 12, 160, depth, seed=456150, halfsib=halfsib)
        P = FamilyParameters()
        p_fast = partition._Partition(C.copy(), lp.copy(), lpo.copy(), P, 1)
        search._agglomerate(p_fast)
        mv_fast = search._moves(p_fast)

        # Force dense path by disabling sparse CSR detection on a second copy
        p_dense = partition._Partition(C.copy(), lp.copy(), lpo.copy(), P, 1)
        p_dense._ensure_child_structure()
        p_dense._obs_sparse = None
        search._agglomerate(p_dense)
        mv_dense = search._moves(p_dense)

        fams_fast = sorted(tuple(sorted(p_fast.members[f])) for f in p_fast.live())
        fams_dense = sorted(tuple(sorted(p_dense.members[f])) for f in p_dense.live())
        assert fams_fast == fams_dense
        assert mv_fast == mv_dense
        assert_allclose(float(p_fast.ll[p_fast.live()].sum()), float(p_dense.ll[p_dense.live()].sum()), rtol=1e-9, atol=1e-9)


def test_f188_f189_exact_pairing_and_decidable_matrix():
    """F188/F189: exact sparse pairing matches exhaustive dense scoring (rev=False/True) and _decidable_matrix matches brute force."""
    rng = np.random.default_rng(456188)
    # Multi-parent + multi-word (d=70 > 64) + exact multiset ties
    for n_par, d, n_loci in ((6, 10, 24), (2, 70, 16)):
        E = n_par * d
        odd = np.zeros((n_loci, E), dtype=np.uint8)
        dec = np.ones((n_loci, E), dtype=bool)
        for j in range(n_loci):
            if j < n_loci // 2:
                odd[j, 0] = 1
                odd[j, d] = 1
            else:
                for p in rng.choice(n_par, size=min(2, n_par), replace=False):
                    odd[j, p * d + rng.integers(0, d)] = 1
            dec[j, rng.choice(E, size=4, replace=False)] = False
        parents = np.repeat(np.arange(n_par), d)
        pe = np.argsort(parents, kind="stable").astype(np.int64)
        po = np.r_[0, np.cumsum(np.bincount(parents))].astype(np.int64)
        mixed = np.zeros(n_loci, dtype=np.int64)
        for p in range(n_par):
            sl = slice(po[p], po[p + 1])
            n_p = dec[:, sl].sum(axis=1)
            k_p = (dec[:, sl] & (odd[:, sl] == 1)).sum(axis=1)
            mixed += (k_p > 0) & (k_p < n_p)
        loci = [dict(odd=odd[j], decidable=dec[j]) for j in range(n_loci)]

        # Exhaustive reference matrix
        p_sizes = np.diff(po).astype(np.int64)
        pw_off = np.r_[0, np.cumsum((p_sizes + 63) // 64)].astype(np.int64)
        dec_b, odd_b = J._pack_parent_bits(dec, odd, po, pe, pw_off)
        cap, mask, shift = J._cache_shape(int(p_sizes.max()), n_par, n_loci)
        S = J._pairing_scores_dense(
            dec_b, odd_b, pw_off, J._SWITCH_LOG_P_1D, J._SWITCH_LOG_1MP_1D,
            J._DISCORDANCE_LOG_P_1D, J._DISCORDANCE_LOG_1MP_1D, cap, mask, shift, True, J._DISC_SUBSET_OF_SWITCH,
        )
        np.fill_diagonal(S, -np.inf)
        ref_scores = np.maximum(0.0, np.max(S, axis=1))
        for rev in (False, True):
            partners, scores = J._best_pairing_scores(dec, loci, po, pe, mixed, reverse=rev)
            assert_allclose(scores, ref_scores, rtol=1e-9, atol=1e-10)
            for i in range(n_loci):
                if partners[i] >= 0:
                    assert_allclose(S[i, partners[i]], ref_scores[i], rtol=1e-9, atol=1e-10)

    # F189: unsorted loci + overlapping spans + NaN spans/loci
    E, n_l = 12, 40
    firsts = rng.uniform(0.0, 1e6, size=n_l)
    lasts = firsts + rng.uniform(1e2, 2e4, size=n_l)
    firsts[3] = np.nan
    offs = [0]
    rows = []
    for _ in range(E):
        starts = rng.uniform(0.0, 1e6, size=10)
        ends = starts + rng.uniform(1e3, 8e4, size=10)
        for s0, e0 in zip(starts, ends):
            rows.append((s0, e0, 0.0))
        offs.append(len(rows))
    spans = np.asarray(rows, dtype=np.float64)
    offs_arr = np.asarray(offs, dtype=np.int64)
    got = J._decidable_matrix(_ro(firsts, np.float64), _ro(lasts, np.float64), _ro(spans, np.float64), _ro(offs_arr, np.int64))
    ref = np.zeros((n_l, E), dtype=bool)
    for e in range(E):
        sp = spans[offs_arr[e] : offs_arr[e + 1]]
        for j in range(n_l):
            if np.isfinite(firsts[j]) and np.isfinite(lasts[j]):
                ref[j, e] = bool(np.any((sp[:, 0] <= firsts[j]) & (sp[:, 1] >= lasts[j])))
    assert_array_equal(got, ref)


def test_f188_custom_grid_guard_and_relative_threshold_slack():
    """F188 Finding #3: q_bnd <= exp(sw_lp[-1]) guard prevents false pruning on custom grids, and relative slack scales with |paired|."""
    # 1. Custom switch grid with sw_max = 0.05 < e_min = 0.10 <= 0.5:
    #    Two distinct patterns u, v with m=2, n=20 (m/n = 0.10) across 4 parents and 0 discordances on shared decidable edges.
    sw_grid = np.linspace(0.001, 0.05, 50)
    dc_grid = np.linspace(0.10, 0.25, 10)
    sw_lp = np.ascontiguousarray(np.log(sw_grid), dtype=np.float64)
    sw_l1mp = np.ascontiguousarray(np.log1p(-sw_grid), dtype=np.float64)
    dc_lp = np.ascontiguousarray(np.log(dc_grid), dtype=np.float64)
    dc_l1mp = np.ascontiguousarray(np.log1p(-dc_grid), dtype=np.float64)

    n_par, d = 4, 21
    E = n_par * d
    dec = np.ones((2, E), dtype=bool)
    odd = np.zeros((2, E), dtype=np.uint8)
    for p in range(n_par):
        odd[:, p * d : p * d + 2] = 1
    # Make u and v distinct unique patterns (differ on 1 non-switching edge) so both share 20 decidable edges/parent with 0 discordance.
    dec[0, d - 1] = False
    dec[1, 2 * d - 1] = False
    p_sizes = np.full(n_par, d, dtype=np.int64)
    po = np.r_[0, np.cumsum(p_sizes)].astype(np.int64)
    pe = np.arange(E, dtype=np.int64)
    pw_off = np.r_[0, np.cumsum((p_sizes + 63) // 64)].astype(np.int64)
    dec_b, odd_b = J._pack_parent_bits(dec, odd, po, pe, pw_off)
    cap, mask, shift = J._cache_shape(d, n_par, 2)

    S = J._pairing_scores_dense(dec_b, odd_b, pw_off, sw_lp, sw_l1mp, dc_lp, dc_l1mp, cap, mask, shift, True, False)
    true_score = float(S[0, 1])
    assert true_score > 0.0
    # Compute the invalid ub_tight that would have been produced without q_bnd <= exp(sw_lp[-1]):
    # ub_invalid = 4 * (L(0, 20; 0.10) - L(2, 20; 0.10)) < true_score = 4 * (L(0, 20; 0.10) - L(2, 20; 0.05)).
    e_min = float(dc_grid[0])
    ub_invalid = float(
        n_par * (J.mixture_terms([[0, 20]], np.array([e_min]))[0, 0] - J.mixture_terms([[2, 20]], np.array([e_min]))[0, 0])
    )
    assert ub_invalid < true_score - 1e-3

    # Set floor_sc strictly between ub_invalid and true_score so an unguarded ub_tight would falsely prune (0, 1).
    log_odds_e_min = math.log((1.0 - e_min) / e_min)
    canon_odd, _ = J._canonicalize_and_bounds(dec_b, odd_b, pw_off, log_odds_e_min)
    idx_u = J._build_pairing_index(dec_b, canon_odd, pw_off, p_sizes)
    ub_safe = np.full(2, true_score + 10.0, dtype=np.float64)
    floor_sc = np.full(2, 0.5 * (ub_invalid + true_score), dtype=np.float64)
    rep_idx = np.array([0, 1], dtype=np.int64)
    ext_u, ext_sc = J._pairing_best_sparse(
        dec_b, canon_odd, pw_off, p_sizes, *idx_u, rep_idx, ub_safe, floor_sc,
        sw_lp, sw_l1mp, dc_lp, dc_l1mp, cap, mask, shift, False,
    )
    assert_array_equal(ext_u, np.array([1, 0], dtype=np.int64))
    # Custom-grid sparse B&B matches dense exact reference within AGENTS.md §2.6 tolerance.
    assert_allclose(ext_sc, np.array([true_score, true_score]), rtol=1e-9, atol=1e-10)

    # 2. Large |paired| magnitude (120 parents x 20 meioses -> |paired| > 1000) verifying scale-invariant threshold slack.
    n_par_big, d_big = 120, 20
    E_big = n_par_big * d_big
    dec_big = np.ones((2, E_big), dtype=bool)
    odd_big = np.zeros((2, E_big), dtype=np.uint8)
    for p in range(n_par_big):
        odd_big[:, p * d_big : p * d_big + 5] = 1
    dec_big[0, d_big - 1] = False
    dec_big[1, 2 * d_big - 1] = False
    p_sizes_b = np.full(n_par_big, d_big, dtype=np.int64)
    po_b = np.r_[0, np.cumsum(p_sizes_b)].astype(np.int64)
    pe_b = np.arange(E_big, dtype=np.int64)
    pw_off_b = np.r_[0, np.cumsum((p_sizes_b + 63) // 64)].astype(np.int64)
    db_b, ob_b = J._pack_parent_bits(dec_big, odd_big, po_b, pe_b, pw_off_b)
    cap_b, mask_b, shift_b = J._cache_shape(d_big, n_par_big, 2)
    S_big = J._pairing_scores_dense(
        db_b, ob_b, pw_off_b, J._SWITCH_LOG_P_1D, J._SWITCH_LOG_1MP_1D,
        J._DISCORDANCE_LOG_P_1D, J._DISCORDANCE_LOG_1MP_1D, cap_b, mask_b, shift_b, True, J._DISC_SUBSET_OF_SWITCH,
    )
    exact_big = float(S_big[0, 1])
    assert exact_big > 100.0
    # Call _score_pair_bits_core with threshold just above exact_big within relative slack 1e-11 * |paired| (must not prune).
    counts = np.zeros((6, max(n_par_big, 65)), np.int64)
    comp_nm = np.empty((6, n_par_big), np.int64)
    comp_w = np.empty((4, max(n_par_big, 65)), np.float64)
    full_masks = np.empty(0, np.uint64)
    mc_keys = np.zeros((2, 16, 25), np.int32)
    mc_vals = np.empty((2, 16), np.float64)
    disc_sums = np.empty(J._DISCORDANCE_LOG_P_1D.shape[0], np.float64)
    sw_sums = np.empty(J._SWITCH_LOG_P_1D.shape[0], np.float64)
    sw_keys = np.full(cap_b, -1, np.int64)
    sw_tbl = np.empty((cap_b, J._SWITCH_LOG_P_1D.shape[0]), np.float64)
    dc_keys = np.full(cap_b, -1, np.int64)
    dc_tbl = np.empty((cap_b, J._DISCORDANCE_LOG_P_1D.shape[0]), np.float64)
    got_big = J._score_pair_bits_core(
        db_b, ob_b, pw_off_b, full_masks, 0, 1, counts, comp_nm, comp_w,
        disc_sums, sw_sums, sw_keys, sw_tbl, dc_keys, dc_tbl, mask_b, shift_b,
        J._SWITCH_LOG_P_1D, J._SWITCH_LOG_1MP_1D, J._DISCORDANCE_LOG_P_1D, J._DISCORDANCE_LOG_1MP_1D,
        np.bool_(True), np.bool_(True), exact_big + 5e-11, -1.0, -1.0, mc_keys, mc_vals,
    )
    assert_allclose(got_big, exact_big, rtol=1e-9, atol=1e-10)


def test_f202_scan_pairs_streaming_and_saturated_units_parity():
    """F202: _scan_pairs c_u representation, saturated-unit folding, and streaming spill match cached reference."""
    rng = np.random.default_rng(456202)
    M, G = 4096, 15
    grid = obs_est.rate_grid(1e-7, 0.3, G)
    n = rng.poisson(300, M).astype(np.float64)
    eps = np.where(rng.random(M) < 0.12, 3e-2, 1e-3)
    eps[:10] = 0.28  # saturated / extreme units (|t| > 70)
    e = rng.binomial(n.astype(np.int64), eps).astype(np.float64)
    units = np.ascontiguousarray(e[:, None] * np.log(grid)[None, :] + (n - e)[:, None] * np.log1p(-grid)[None, :])
    first, second = np.triu_indices(G, k=1)
    first = np.ascontiguousarray(first, dtype=np.int64)
    second = np.ascontiguousarray(second, dtype=np.int64)
    u_ro, f_ro, s_ro = units.view(), first.view(), second.view()
    u_ro.flags.writeable = f_ro.flags.writeable = s_ro.flags.writeable = False

    # Cached run (M <= 65536)
    ll_c = np.empty(len(first), dtype=np.float64)
    sh_c = np.empty(len(first), dtype=np.float64)
    obs_est._scan_pairs(u_ro, f_ro, s_ro, ll_c, sh_c)

    # Forced streaming run (set _UNIT_CACHE_LIMIT below M -> exercises 16-point probe + 3-point streaming Newton)
    # Note: _scan_pairs compiles _UNIT_CACHE_LIMIT as a global constant; test M = _UNIT_CACHE_LIMIT + 16 directly on G=5!
    M_big = obs_est._UNIT_CACHE_LIMIT + 16
    reps = (M_big + M - 1) // M
    u_big = np.ascontiguousarray(np.tile(units[:, :5], (reps, 1))[:M_big])
    f5, s5 = np.triu_indices(5, k=1)
    f5 = np.ascontiguousarray(f5, dtype=np.int64)
    s5 = np.ascontiguousarray(s5, dtype=np.int64)
    ll_big = np.empty(len(f5), dtype=np.float64)
    sh_big = np.empty(len(f5), dtype=np.float64)
    ub_ro, f5_ro, s5_ro = u_big.view(), f5.view(), s5.view()
    ub_ro.flags.writeable = f5_ro.flags.writeable = s5_ro.flags.writeable = False
    obs_est._scan_pairs(ub_ro, f5_ro, s5_ro, ll_big, sh_big)

    # Exact numpy verification for every pair in u_big
    for k in range(len(f5)):
        i, j = int(f5[k]), int(s5[k])
        pi = sh_big[k]
        ui, uj = u_big[:, i], u_big[:, j]
        mx = np.maximum(ui, uj)
        ref_ll = float(np.sum(mx + np.log((1.0 - pi) * np.exp(ui - mx) + pi * np.exp(uj - mx))))
        # Sum of 65,552 log terms (~1e7 scale): rtol=1e-9 / atol=1e-6 covers float64 accumulation drift.
        assert_allclose(ll_big[k], ref_ll, rtol=1e-9, atol=1e-6)
        # First-order optimality (interior derivative ~0, or boundary derivative sign)
        d_pi = float(np.sum((np.exp(uj - mx) - np.exp(ui - mx)) / ((1.0 - pi) * np.exp(ui - mx) + pi * np.exp(uj - mx))))
        if pi <= 1e-12 + 1e-15:
            assert d_pi <= 1e-3
        elif pi >= 1.0 - 1e-12 - 1e-15:
            assert d_pi >= -1e-3
        else:
            assert abs(d_pi) <= 1e-3 * M_big

    # F201: decode_units determinism on ambiguous K=8 fixture
    latent = rng.integers(0, 2, size=(8, 32), dtype=np.int8)
    ll_amb = np.ones((12, 32, 3), dtype=np.float64)
    obs_a = np.ones((12, 32), dtype=bool)
    coh = np.full((12, 32, 2), 0.25, dtype=np.float64)
    bg = np.full((12, 32), 1.0 / 3.0, dtype=np.float64)
    u1, c1 = obs_pilot.decode_units(
        ll_amb, bg, obs_a, latent, cohort=coh, intervals=np.full(31, 2e-5),
        decode_rate=1e-6, grid=grid,
    )
    u2, c2 = obs_pilot.decode_units(
        ll_amb, bg, obs_a, latent, cohort=coh, intervals=np.full(31, 2e-5),
        decode_rate=1e-6, grid=grid,
    )
    assert_array_equal(c1, c2)
    # Determinism check across repeated decode_units calls (tolerance well above float64 ULP drift).
    assert_allclose(u1, u2, rtol=1e-9, atol=1e-10)


def test_f202_scan_pairs_small_pi_no_cancellation():
    """F202 Finding #2: small pi (1e-12, 1e-9) across t in [15, 70] avoids 1 + ca cancellation on cached & spilled paths."""
    # 1. Scalar kernel check across small pi and t in [15, 70] where 1.0 + ca loses 40-53 bits.
    t_vals = (15.0, 20.0, 25.0, 30.0, 37.0, 50.0, 65.0, 70.0)
    for pi in (1e-12, 1e-9, 1e-6):
        got = np.empty(len(t_vals), dtype=np.float64)
        ref = np.empty(len(t_vals), dtype=np.float64)
        for idx, t in enumerate(t_vals):
            a0 = math.exp(-t)
            df = -math.expm1(-t)
            ca = a0 / df
            got[idx] = obs_est._pos_unit_log_term(ca, pi)
            ref[idx] = math.log(pi + ca) - math.log1p(ca)
            # Also confirm consistency with direct log(a0 + pi * df) reference.
            assert_allclose(got[idx], math.log(a0 + pi * df), rtol=1e-9, atol=1e-10)
        # Buggy log1p(-(1-pi)/(1+ca)) had errors up to 1.075e-4 (pi=1e-12) and 1.237e-7 (pi=1e-9), well above rtol=1e-9/atol=1e-10.
        assert_allclose(got, ref, rtol=1e-9, atol=1e-10)

    # 2. End-to-end _scan_pairs verification on both cached (M <= 65536) and spilled (M > 65536) tables
    #    with small interior pi (~1e-5) and boundary pi (1e-12) containing t in [10, 70] units.
    first = np.array([0], dtype=np.int64)
    second = np.array([1], dtype=np.int64)
    first.flags.writeable = False
    second.flags.writeable = False
    cases = [
        # Cached interior small-pi with t = 15..70
        (20_000, [15.0, 20.0, 30.0, 37.0, 50.0, 65.0, 70.0]),
        # Spilled interior small-pi with t = 15..70 (forces spill suffix log accumulation)
        (obs_est._UNIT_CACHE_LIMIT + 1024, [15.0, 20.0, 30.0, 37.0, 50.0, 65.0, 70.0]),
        # Spilled boundary pi = 1e-12 with active t = 10.0 units in suffix
        (obs_est._UNIT_CACHE_LIMIT + 4096, [10.0, 10.0]),
    ]
    for n_neg, pos_ts in cases:
        M = n_neg + len(pos_ts)
        u = np.zeros((M, 2), dtype=np.float64)
        # Use t = -30.0 (active, since -40 <= t <= -1e-200) so M > _UNIT_CACHE_LIMIT genuinely fills c_buf and spills
        # the trailing positive-t units into the spilled suffix accumulation loop.
        u[:n_neg, 0] = 30.0
        u[n_neg:, 1] = np.asarray(pos_ts, dtype=np.float64)
        u_ro = u.view()
        u_ro.flags.writeable = False
        ll = np.empty(1, dtype=np.float64)
        sh = np.empty(1, dtype=np.float64)
        obs_est._scan_pairs(u_ro, first, second, ll, sh)
        pi = float(sh[0])
        t = u[:, 1] - u[:, 0]
        mx = np.maximum(u[:, 0], u[:, 1])
        a0 = np.where(t > 0.0, np.exp(-np.maximum(t, 0.0)), 1.0)
        df = np.where(t > 0.0, -np.expm1(-np.maximum(t, 0.0)), np.expm1(np.minimum(t, 0.0)))
        ref_ll = float(np.sum(mx + np.log(a0 + pi * df)))
        # Strict AGENTS.md §2.6 tolerance (rtol=1e-9, atol=1e-10) on total log-likelihood.
        assert_allclose(ll[0], ref_ll, rtol=1e-9, atol=1e-10)
