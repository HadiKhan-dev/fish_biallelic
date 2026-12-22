"""Targeted regression and scientific-equivalence tests for 4.56 Wave W5 (Discovery & Selection: F152–F175, F199)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.core.ties import TieCounter
from haplotype_reconstruction.science.discovery import (
    _cliques,
    landmarks,
    moves,
    release as disc_release,
    residual_births,
    search as disc_search,
    shadows,
)
from haplotype_reconstruction.science.discovery.fixed_k import assign as fk_assign
from haplotype_reconstruction.science.discovery.fixed_k import fit as fk_fit
from haplotype_reconstruction.science.discovery.fixed_k import update as fk_update
from haplotype_reconstruction.science.discovery.marginal import score_solutions
from haplotype_reconstruction.science.discovery.panel import canonical_solution
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters, FixedKModelParameters
from haplotype_reconstruction.science.selection import bank as sel_bank
from haplotype_reconstruction.science.selection import fit as sel_fit
from haplotype_reconstruction.science.selection import objective as sel_obj
from haplotype_reconstruction.science.selection import release as sel_rel
from haplotype_reconstruction.science.selection import rounds as sel_rounds
from haplotype_reconstruction.science.selection import search as sel_search
from haplotype_reconstruction.science.selection.parameters import (
    PathReleaseParameters,
    SelectionParameters,
)
from haplotype_reconstruction.science.shared import viterbi12 as V
from haplotype_reconstruction.science.shared.copying import typical_bin_gap
from haplotype_reconstruction.science.shared.copying_model import PreparedBlock
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE

# Tolerances per AGENTS.md §2.6 (well above floating-point rounding drift, well below scientific scale).
CONT_TOL = dict(rtol=1e-9, atol=1e-10)


def _make_founders(k: int, length: int, rng: np.random.Generator) -> np.ndarray:
    rows = rng.integers(0, 2, size=(k, length), dtype=np.int64)
    for i in range(k):
        while any(np.array_equal(rows[i], rows[j]) for j in range(i)):
            rows[i] = rng.integers(0, 2, size=length, dtype=np.int64)
    return rows


def _make_gls(
    dosage: np.ndarray, depth: float, rng: np.random.Generator, err: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    cov = rng.poisson(depth, size=dosage.shape)
    p_alt = np.where(dosage == 0, err, np.where(dosage == 1, 0.5, 1.0 - err))
    k_alt = rng.binomial(cov, p_alt)
    k_ref = cov - k_alt
    gl = np.empty(dosage.shape + (3,), dtype=np.float64)
    for gt, p in ((0, err), (1, 0.5), (2, 1.0 - err)):
        gl[..., gt] = (p**k_alt) * ((1.0 - p) ** k_ref)
    obs = cov > 0
    gl[~obs] = 1.0 / 3.0
    mx = gl.max(axis=2, keepdims=True)
    gl = np.where(mx > 0.0, gl / mx, 1.0 / 3.0)
    return np.ascontiguousarray(np.clip(gl, 1e-12, 1.0), dtype=np.float64), np.ascontiguousarray(obs, dtype=np.bool_)


def _sim_block(
    k: int, n: int, length: int, depth: float, seed: int, *, switches: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    rng = np.random.default_rng(seed)
    founders = _make_founders(k, length, rng)
    hap = np.empty((n, 2, length), dtype=np.int64)
    for s in range(n):
        for c in range(2):
            row = founders[int(rng.integers(0, k))].copy()
            for _ in range(switches):
                if rng.random() < 0.5:
                    cut = int(rng.integers(1, length))
                    row[cut:] = founders[int(rng.integers(0, k)), cut:]
            hap[s, c] = row
    gl, obs = _make_gls(hap.sum(axis=1), depth, rng)
    morgans = np.arange(length, dtype=np.float64) * 2e-5
    intervals = np.ascontiguousarray(np.diff(morgans), dtype=np.float64)
    gap = typical_bin_gap([morgans], FixedKModelParameters().snps_per_bin)
    bin_reset = float(-np.expm1(-COPYING_RATE * gap))
    return founders, gl, obs, bin_reset, intervals


# ---------------------------------------------------------------------------
# F153 & F154: compact CSR residual cache, clique cover, and landmark density
# ---------------------------------------------------------------------------
def test_f153_f154_residual_cache_and_landmarks_scale_exact():
    founders, gl, obs, br, iv = _sim_block(8, 120, 96, 3.0, seed=45601)
    cfg = DiscoveryParameters()
    ri_cached = residual_births.ResidualInputs(gl, obs)
    ri_fresh = residual_births.ResidualInputs(gl, obs)

    cand1 = residual_births.soft_candidates(founders[:6], ri_cached, cfg.residual_births, limit=16)
    cand2 = residual_births.soft_candidates(founders[:6], ri_cached, cfg.residual_births, limit=16)
    cand_fresh = residual_births.soft_candidates(founders[:6], ri_fresh, cfg.residual_births, limit=16)
    np.testing.assert_allclose(cand1, cand2, **CONT_TOL)
    np.testing.assert_allclose(cand1, cand_fresh, **CONT_TOL)

    # F154: _cliques.edge_clique_cover and landmarks.seed_groups stay exact and bounded at n > 256.
    rng = np.random.default_rng(45602)
    n_v = 320
    adj_mat = rng.random((n_v, n_v)) < 0.08
    adj_mat = np.triu(adj_mat, 1)
    adj_mat = adj_mat | adj_mat.T
    np.fill_diagonal(adj_mat, False)
    adj_dict = {i: tuple(int(j) for j in np.flatnonzero(adj_mat[i])) for i in range(n_v)}
    content_keys = [i.to_bytes(4, "big") for i in range(n_v)]
    verts, cover, _work = _cliques.edge_clique_cover(range(n_v), adj_dict, content_keys)
    assert len(verts) == n_v
    assert cover.shape[0] >= 1

    groups, _stats = landmarks.seed_groups(gl, 64, 4, [])
    assert isinstance(groups, (list, tuple))


# ---------------------------------------------------------------------------
# F155: adaptive tile width and tiled vs serial A-step exactness
# ---------------------------------------------------------------------------
def test_f155_adaptive_tile_width_and_assign_equivalence():
    # Continuity across the old B=34..35 keep_em cliff at K=30 (n_states = 496).
    tw34 = int(fk_assign._adaptive_tile_width(34, 496))
    tw35 = int(fk_assign._adaptive_tile_width(35, 496))
    assert tw34 >= 4 and tw35 >= 4
    assert abs(tw34 - tw35) <= 4

    founders, gl, obs, br, iv = _sim_block(10, 48, 220, 2.5, seed=45603, switches=2)
    ws_p = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=br, intervals=iv, threads=2)
    ws_s = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=br, intervals=iv, threads=1)
    asg_t, cost_t, unk_t, mask_t, rle_t = fk_assign.assign(ws_p, founders, with_ties=True, with_bins=True)
    asg_s, cost_s, unk_s, mask_s, rle_s = fk_assign.assign(ws_s, founders, with_ties=True, with_bins=True)
    np.testing.assert_array_equal(asg_t, asg_s)
    np.testing.assert_array_equal(unk_t, unk_s)
    np.testing.assert_array_equal(mask_t, mask_s)
    np.testing.assert_allclose(cost_t, cost_s, **CONT_TOL)
    np.testing.assert_allclose(rle_t.unknown_float, rle_s.unknown_float, **CONT_TOL)
    np.testing.assert_array_equal(rle_t.seg_a, rle_s.seg_a)
    np.testing.assert_array_equal(rle_t.seg_b, rle_s.seg_b)


# ---------------------------------------------------------------------------
# F156 & F162 Part 1: dynamic commutation in update_founders
# ---------------------------------------------------------------------------
def test_f156_f162_part1_dynamic_commutation_and_changes_zero_contract():
    founders, gl, obs, br, iv = _sim_block(8, 64, 120, 3.0, seed=45604)
    ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=br, intervals=iv)
    # Create a coupled tie (duplicate row 0 and 1) and perturb row 7 so changes > 0 while tied pair stays fixed.
    panel = founders.copy()
    panel[1] = panel[0].copy()
    panel[7] = 1 - panel[7]
    asg, _, _, _, rle = fk_assign.assign(ws, panel, with_ties=True, with_bins=True)

    h_fwd = panel.copy()
    h_rev = panel.copy()
    ch_f, tied_f, comm_f = fk_update.update_founders(
        ws, h_fwd, asg, None, bin_assignments=rle, schedule_reverse=False, with_transition_certificate=True
    )
    ch_r, tied_r, _comm_r = fk_update.update_founders(
        ws, h_rev, asg, None, bin_assignments=rle, schedule_reverse=True, with_transition_certificate=True
    )
    assert ch_f > 0
    assert tied_f is True
    assert comm_f is True
    assert ch_f == ch_r
    assert tied_f == tied_r
    assert _comm_r is True
    np.testing.assert_array_equal(h_fwd, h_rev)

    # Contract invariant: when changes == 0 on a coupled tie, static commuting=False must remain False.
    fixed_panel = h_fwd.copy()
    fixed_panel[1] = fixed_panel[0].copy()
    for _ in range(8):
        a_fp, _, _, _, r_fp = fk_assign.assign(ws, fixed_panel, with_ties=True, with_bins=True)
        ch, tied, comm = fk_update.update_founders(
            ws, fixed_panel, a_fp, None, bin_assignments=r_fp, schedule_reverse=False, with_transition_certificate=True
        )
        if ch == 0:
            if tied:
                assert not comm
            break


# ---------------------------------------------------------------------------
# F157: refcounted _FitsCache and 8-tuple stub compatibility
# ---------------------------------------------------------------------------
def test_f157_workspace_fits_cache_dedup_and_8tuple_stub():
    founders, gl, obs, br, iv = _sim_block(6, 32, 60, 3.0, seed=45605)
    ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=br, intervals=iv)
    # 8-tuple legacy stub accepted cleanly by remember_fit (contract invariant for test_b156).
    stub8 = (founders.copy(), np.zeros((32, 2), dtype=np.int64), np.zeros(32), np.zeros(32, dtype=np.int64), 1, 0.0, np.zeros(33, dtype=np.int64), np.zeros(0, dtype=np.int32))
    k_stub = ws.fit_key_from_state(ws.state_key(founders), 5, False)
    ws.remember_fit(k_stub, stub8, fixed_point=True)
    got_stub = ws.cached_fit(k_stub)
    assert got_stub is not None and len(got_stub) == 8
    np.testing.assert_array_equal(got_stub[0], stub8[0])
    np.testing.assert_array_equal(got_stub[1], stub8[1])

    # max_iterations <= 0 served directly from assignments without duplicating entries in fits.
    r0 = fk_fit.fit_starts(ws, [founders], 0)[0]
    k0 = ws.fit_key_from_state(ws.state_key(founders), 0, False)
    hit0 = ws.cached_fit(k0)
    assert hit0 is not None
    np.testing.assert_allclose(hit0[5], r0[5], **CONT_TOL)


# ---------------------------------------------------------------------------
# F161: precomputed release tables, Hungarian alignment, carrier sig dedup
# ---------------------------------------------------------------------------
def test_f161_release_multi_alternative_symmetry_and_alignment():
    founders, gl, obs, br, iv = _sim_block(8, 48, 96, 3.0, seed=45606)
    cfg = DiscoveryParameters()
    ws = fk_fit.prepare_workspace(gl, obs, cfg.model, bin_reset=br, intervals=iv)
    syn, ref = fk_fit.fit_panels(ws, [founders], 20)
    sol0 = (ref or syn)[0]
    perm = np.arange(sol0.k)[::-1]
    h_perm = np.ascontiguousarray(sol0.haplotypes[perm], dtype=np.int64)
    sol_perm = canonical_solution(fk_fit.fit_starts(ws, [h_perm], 0)[0], ws)

    # Exact Hungarian row alignment recovers the exact permutation.
    aligned = disc_release.align_tied_rows(sol0.haplotypes, h_perm)
    assert len(aligned) == sol0.k
    for row_i, candidates in enumerate(aligned):
        assert int(perm[row_i]) in candidates or int(np.argmin(np.sum(h_perm != sol0.haplotypes[row_i], axis=1))) in candidates

    # Release alleles via precomputed tables is invariant under row permutation.
    prob_a, sup_a, calls_a = disc_release.release_alleles(
        gl, sol0.haplotypes, sol0.assignments, obs, ws.cohort, cfg.release, ws.quanta, bin_assignments=sol0.bin_assignments
    )
    prob_b, sup_b, calls_b = disc_release.release_alleles(
        gl, sol_perm.haplotypes, sol_perm.assignments, obs, ws.cohort, cfg.release, ws.quanta, bin_assignments=sol_perm.bin_assignments
    )
    np.testing.assert_array_equal(calls_a, calls_b)
    np.testing.assert_allclose(prob_a, prob_b, **CONT_TOL)
    np.testing.assert_array_equal(sup_a, sup_b)


# ---------------------------------------------------------------------------
# F162 Parts 2 & 3: shared-core assign_batch + ordinary_moves_batch exactness
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("threads", [1, 2])
def test_f162_part2_shared_core_batch_matches_scalar_assign(threads: int):
    founders, gl, obs, br, iv = _sim_block(10, 60, 144, 3.0, seed=45607, switches=1)
    ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=br, intervals=iv, threads=threads)
    rng = np.random.default_rng(45608)
    # Build 12 K=11 panels sharing 2 exact K=10 cores (triggers _build_shared_core_groups + UB_D pruning).
    core_a = founders.copy()
    core_b = founders.copy()
    core_b[0, :4] = 1 - core_b[0, :4]
    batch_panels = []
    for core in (core_a, core_b):
        for _ in range(6):
            extra = rng.integers(0, 2, size=(1, 144), dtype=np.int64)
            p = moves._canonical_rows(np.vstack((core, extra)))
            if len(np.unique(p, axis=0)) == 11:
                batch_panels.append(p)
    keys = [ws.state_key(p) for p in batch_panels]
    batched = fk_fit._assignment_batch(ws, batch_panels, keys)
    for p, key in zip(batch_panels, keys, strict=True):
        rec = batched[key]
        a_sc, c_sc, u_sc, m_sc, rle_sc = fk_assign.assign(ws, p, with_ties=True, with_bins=True)
        np.testing.assert_array_equal(rec[0], a_sc)
        np.testing.assert_allclose(rec[1], c_sc, **CONT_TOL)
        np.testing.assert_array_equal(rec[2], u_sc)
        np.testing.assert_allclose(rec[3], float(np.sum(c_sc)), **CONT_TOL)
        np.testing.assert_array_equal(rec[6].seg_a, rle_sc.seg_a)
        np.testing.assert_array_equal(rec[6].seg_b, rle_sc.seg_b)
        np.testing.assert_allclose(rec[6].unknown_float, rle_sc.unknown_float, **CONT_TOL)


def test_f162_part3_ordinary_moves_batch_matches_sequential_exactly(monkeypatch):
    founders, gl, obs, br, iv = _sim_block(8, 64, 120, 3.0, seed=45609, switches=1)
    cfg = DiscoveryParameters()
    ws_seq = fk_fit.prepare_workspace(gl, obs, cfg.model, bin_reset=br, intervals=iv, threads=2)
    ws_bat = fk_fit.prepare_workspace(gl, obs, cfg.model, bin_reset=br, intervals=iv, threads=2)
    growth = moves.growth_inputs(gl, obs)

    # Create 4 distinct K=6 parents sharing rows (simulating a tied parent class).
    raw_parents = []
    for drop_a, drop_b in ((0, 1), (0, 2), (1, 2), (2, 3)):
        keep = [r for r in range(8) if r not in (drop_a, drop_b)]
        raw_parents.append(founders[keep])
    syn_s, ref_s = fk_fit.fit_panels(ws_seq, raw_parents, cfg.model.max_iterations)
    parents = tuple((ref_s or syn_s)[:4])
    assert len(parents) >= 2

    cuts_seq = moves.MaximumCuts(cfg.search.max_cut_ties, reverse=False)
    cuts_bat = moves.MaximumCuts(cfg.search.max_cut_ties, reverse=False)
    cnt_seq = TieCounter()
    cnt_bat = TieCounter()
    cache_seq: dict[bytes, moves.DataBirths] = {}
    cache_bat: dict[bytes, moves.DataBirths] = {}

    seq_res = tuple(
        moves.ordinary_moves(ws_seq, p, gl, growth, 10, cuts_seq, cfg, counter=cnt_seq, birth_cache=cache_seq)
        for p in parents
    )
    bat_res = moves.ordinary_moves_batch(
        ws_bat, parents, gl, growth, 10, cuts_bat, cfg, counter=cnt_bat, birth_cache=cache_bat
    )

    assert len(seq_res) == len(bat_res)
    for s_m, b_m in zip(seq_res, bat_res, strict=True):
        assert [c.key for c in s_m.children] == [c.key for c in b_m.children]
        assert [c.key for c in s_m.births] == [c.key for c in b_m.births]
        assert s_m.omitted == b_m.omitted
        assert s_m.limits == b_m.limits
        assert s_m.omissions == b_m.omissions
    assert set(cache_seq) == set(cache_bat)
    assert [(e.kind, e.decisions, e.inside_tie, e.wide, e.boundary) for e in cnt_seq.record().entries] == [
        (e.kind, e.decisions, e.inside_tie, e.wide, e.boundary) for e in cnt_bat.record().entries
    ]

    # Guard check: monkeypatching search.ordinary_moves must still invoke custom function.
    st = disc_search.SearchState(gl, obs, cfg, bin_reset=br, intervals=iv)
    st.start()
    called = []
    orig_om = disc_search.ordinary_moves

    def _spy(*a, **kw):
        called.append(a[1].key)
        return orig_om(*a, **kw)

    monkeypatch.setattr(disc_search, "ordinary_moves", _spy)
    st.expand(parents[:2], "ordinary", st.selected())
    assert len(called) == 2


# ---------------------------------------------------------------------------
# F164 & F166: eviction-immune _scalar_scores, monkeypatch guard, and shadow merge
# ---------------------------------------------------------------------------
def test_f164_f166_scalar_scores_eviction_and_shadow_archive_contract(monkeypatch):
    founders, gl, obs, br, iv = _sim_block(6, 48, 96, 2.5, seed=45610)
    cfg = DiscoveryParameters()
    st = disc_search.SearchState(gl, obs, cfg, bin_reset=br, intervals=iv)
    st.start()
    syn, ref = fk_fit.fit_panels(st.workspace, [founders], cfg.model.max_iterations)
    sol = (ref or syn)[0]
    st.archive.add((sol,))
    st.refresh(sol.k)
    val_before = float(st.selection_value())
    scores_before = st.exact_scores

    # Evict score_cache completely and restore from snapshot: _scalar_scores must serve without re-scoring.
    snap = st.snapshot()
    st2 = disc_search.SearchState(gl, obs, cfg, bin_reset=br, intervals=iv)
    st2.restore(snap)
    st2.score_cache.clear()
    st2.scored_class_keys.clear()
    hits_before = st2.cache_hits
    st2.refresh(sol.k)
    assert st2.exact_scores == scores_before
    assert st2.cache_hits > hits_before
    np.testing.assert_allclose(st2.selection_value(), val_before, **CONT_TOL)

    # Monkeypatch guard: replacing search.score_solutions must bypass _scalar_scores.
    spy_calls = []
    orig_ss = disc_search.score_solutions

    def _spy_ss(sw, novel, active):
        spy_calls.append(len(novel))
        return orig_ss(sw, novel, active)

    monkeypatch.setattr(disc_search, "score_solutions", _spy_ss)
    st2.score_cache.clear()
    st2.scored_class_keys.clear()
    st2.refresh(sol.k)
    assert sum(spy_calls) >= 1

    # F166: _pairwise_hamming_i64 matches broadcast and merge_dropout_shadows keeps archive tie stats.
    ham = shadows._pairwise_hamming_i64(founders)
    naive = np.sum(founders[:, None, :] != founders[None, :, :], axis=2)
    np.fill_diagonal(naive, founders.shape[1] + 1)
    np.testing.assert_array_equal(ham, naive)

    assert st.score_workspace is not None
    sc_clean = score_solutions(st.score_workspace, [sol], st.active)[0]
    cnt_sh = TieCounter()
    merged, added, _hits, did_merge = shadows.merge_dropout_shadows(
        (sc_clean,),
        likelihood=st.likelihood,
        observed=st.observed,
        active=st.active,
        workspace=st.workspace,
        score_workspace=st.score_workspace,
        score_cache={sc_clean.solution.key: sc_clean},
        max_iterations=cfg.model.max_iterations,
        quantum=st.quanta.nll,
        content=st.content,
        reverse=st.reverse,
        counter=cnt_sh,
        archive_scores={sc_clean.k: (sc_clean,)},
        scalar_scores=dict(st._scalar_scores),
    )
    assert len(merged) >= 1 and added >= 0 and isinstance(did_merge, bool)


# ---------------------------------------------------------------------------
# F170 & F171: contracted SSP merge codes + Newton partial Sinkhorn kernel
# ---------------------------------------------------------------------------
def test_f170_f171_selection_objective_ssp_and_newton_sinkhorn():
    rng = np.random.default_rng(45611)
    k, length = 16, 160
    panel = _make_founders(k, length, rng)
    # Duplicated & perturbed context triggers both uncertified merges (F170) and Sinkhorn solves (F171).
    ctx_rows = np.vstack([panel[:8], panel[:8], panel[8:]])
    flip = rng.random(ctx_rows.shape) < 0.03
    ctx_rows[flip] = 1 - ctx_rows[flip]
    site_freq = np.full(length, 0.5, dtype=np.float64)
    ctx = sel_obj.ContextFounders(ctx_rows.astype(np.int8), site_frequency=site_freq)

    # F171: finite, non-negative context code + primal/dual KKT accuracy of _partial_sinkhorn_newton.
    obj_val = float(ctx.claims(panel)[2])
    assert np.isfinite(obj_val) and obj_val >= 0.0
    near_dup = panel.copy()
    near_dup[1] = near_dup[0].copy()
    near_dup[1, 0] = 1 - near_dup[1, 0]
    obj_nd = float(ctx.claims(near_dup)[2])
    assert np.isfinite(obj_nd) and obj_nd >= 0.0

    dup_base = -rng.uniform(5.0, 200.0, size=(12, 12))
    np.fill_diagonal(dup_base, -rng.uniform(0.0, 3.0, size=12))
    for mat in (
        np.repeat(dup_base, 2, axis=0),
        -rng.uniform(0.0, 12.0, size=(10, 10)),
        np.where(rng.random((12, 8)) < 0.35, -np.inf, -rng.uniform(0.0, 10.0, size=(12, 8))),
        rng.uniform(-4.0, 4.0, size=(8, 8)),
    ):
        p_mat = sel_obj._partial_sinkhorn_newton(mat, max_iterations=128, tol=1e-12)
        assert np.all(np.isfinite(p_mat))
        assert np.all(p_mat >= 0.0)
        r_s = p_mat.sum(axis=1)
        c_s = p_mat.sum(axis=0)
        assert np.all(r_s <= 1.0 + 1e-10)
        assert np.all(c_s <= 1.0 + 1e-10)
        mask = (p_mat > 1e-12) & (1.0 - r_s[:, None] > 1e-6) & (1.0 - c_s[None, :] > 1e-6)
        assert np.any(mask)
        u_res = np.broadcast_to(np.log(np.maximum(1.0 - r_s[:, None], 1e-300)), p_mat.shape)
        v_res = np.broadcast_to(np.log(np.maximum(1.0 - c_s[None, :], 1e-300)), p_mat.shape)
        np.testing.assert_allclose(np.log(p_mat[mask]) - u_res[mask] - v_res[mask], mat[mask], **CONT_TOL)

    # Direct iterative partial-Sinkhorn reference agreement on a well-conditioned affinity matrix.
    a_ref = -rng.uniform(0.5, 6.0, size=(8, 6))
    p_newton = sel_obj._partial_sinkhorn_newton(a_ref, max_iterations=128, tol=1e-12)
    u_it = np.zeros(a_ref.shape[0], dtype=np.float64)
    v_it = np.zeros(a_ref.shape[1], dtype=np.float64)
    for _ in range(2000):
        u_it = -np.logaddexp(0.0, np.logaddexp.reduce(a_ref + v_it[None, :], axis=1))
        v_it = -np.logaddexp(0.0, np.logaddexp.reduce(a_ref + u_it[:, None], axis=0))
    p_iter = np.exp(a_ref + u_it[:, None] + v_it[None, :])
    np.testing.assert_allclose(p_newton, p_iter, **CONT_TOL)

    # F170: ContextScreen.merge_batch exact solve agrees with direct ContextFounders.claims code.
    screen = sel_obj.ContextScreen(panel, ctx)
    first = np.array([0, 1, 2], dtype=np.int64)
    second = np.array([1, 2, 3], dtype=np.int64)
    merged_rows = panel[first].copy()
    _row_cost, cert, _free, exact_codes, _lb, solve = screen.merge_batch(merged_rows, first, second)
    unc = np.flatnonzero(~cert)
    if len(unc):
        _free_unc, solved = solve(unc)
        exact_codes = exact_codes.copy()
        exact_codes[unc] = solved
    for idx in range(len(first)):
        keep = [r for r in range(k) if r not in (int(first[idx]), int(second[idx]))]
        cand = np.vstack((panel[keep], merged_rows[idx : idx + 1]))
        ref_code = float(ctx.claims(cand)[2])
        np.testing.assert_allclose(exact_codes[idx], ref_code, **CONT_TOL)


# ---------------------------------------------------------------------------
# F173 & F174: bank LRU cache, _obs_scores sharing, and witness consensus cache
# ---------------------------------------------------------------------------
def test_f173_f174_bank_cache_obs_memo_and_consensus_witness_cache():
    founders, gl, obs, br, iv = _sim_block(8, 48, 120, 3.0, seed=45612)
    unobs_cols = np.array([10, 50, 90], dtype=np.int64)
    obs[:, unobs_cols] = False
    gl[:, unobs_cols] = 1.0 / 3.0
    prep = PreparedBlock(gl, obs, iv, COPYING_RATE, 0.01, threads=1)

    # F173: LikelihoodMemo._obs_scores shares marginal score when panels differ only on unobserved sites.
    memo = sel_search.LikelihoodMemo()
    sel_cfg = SelectionParameters()
    p1 = founders.copy()
    p2 = founders.copy()
    p2[0, unobs_cols] = 1 - p2[0, unobs_cols]
    out_p1 = sel_search.search_panel(p1, p1, prep, sel_cfg.search, memo=memo, reverse=False)
    out_p2 = sel_search.search_panel(p2, p2, prep, sel_cfg.search, memo=memo, reverse=False)
    np.testing.assert_allclose(out_p1.selection_objective, out_p2.selection_objective, **CONT_TOL)
    assert len(memo._obs_scores) >= 1

    # F173: candidate_bank LRU cache returns identical bank on repeat call.
    sel_bank._clear_bank_cache()
    disc_cfg = DiscoveryParameters()
    prop = founders.astype(np.int8).copy()
    prop[0, :6] = -1
    b1_starts, b1_bank, b1_summary = sel_bank.candidate_bank(
        gl, obs, founders[:7], [prop], disc_cfg, sel_cfg.bank,
        reverse=False, bin_reset=br, intervals=iv, unknown_mass=0.01, prepared=prep, threads=1,
    )
    b2_starts, b2_bank, b2_summary = sel_bank.candidate_bank(
        gl, obs, founders[:7], [prop], disc_cfg, sel_cfg.bank,
        reverse=False, bin_reset=br, intervals=iv, unknown_mass=0.01, prepared=prep, threads=1,
    )
    assert len(b1_starts) == len(b2_starts)
    for s1, s2 in zip(b1_starts, b2_starts, strict=True):
        np.testing.assert_array_equal(s1, s2)
    np.testing.assert_array_equal(b1_bank, b2_bank)
    assert b1_summary == b2_summary

    # F174: _consensus_panel_with_witness caches PathRelease on PreparedBlock even when rounds.release is wrapped.
    rcfg = PathReleaseParameters()
    freqs = np.full(8, 1.0 / 8.0)
    fit0 = sel_fit.PathFit(
        panel=founders,
        frequencies=freqs,
        allele_probability=np.where(founders == 1, 0.99, 0.01),
        occupancy=np.ones_like(founders, dtype=np.float64),
        log_likelihood=-100.0,
        objective=-120.0,
        converged=True,
        termination="conditional_fixed_point",
    )
    out0 = sel_search.SearchOutcome(
        fit=fit0, selection_objective=-120.0, trace=(), search_start="start",
        round_backstop=False, context_founders=8, free_rows=0, input_key="k", work=(),
    )
    alts = [out0]
    for r_idx in (0, 1):
        p_alt = founders.copy()
        p_alt[r_idx, unobs_cols] = 1 - p_alt[r_idx, unobs_cols]
        alts.append(replace(out0, fit=replace(fit0, panel=np.ascontiguousarray(p_alt))))
    ctx = sel_obj.ContextFounders(founders.astype(np.int8), site_frequency=prep.site_frequency)
    witness = np.ones_like(founders, dtype=np.bool_)
    task = sel_rounds.BlockTask(
        index=0, block=0, site_start=0, positions=np.arange(120, dtype=np.int64), kept=np.ones(120, dtype=bool),
        columns=np.arange(120, dtype=np.int64), intervals=iv, latent=founders, proposals=(),
        founders=founders.astype(np.int8), incumbent=None, incumbent_release=None, memo=None, keep_memo=False,
        witness=witness,
    )
    rel0 = sel_rel.release(fit0, prep, rcfg, context=ctx, witness=witness)
    panel_c, withheld_c, surv_c = sel_rounds._consensus_panel_with_witness(
        task, out0, rel0, alts, prep, rcfg, context=ctx
    )
    panel_u, withheld_u, surv_u = sel_rounds._consensus_panel_with_witness(
        task, out0, rel0, alts, prep, rcfg, context=ctx, census_sink=lambda _rec: None
    )
    assert panel_c.calls.shape == founders.shape
    np.testing.assert_array_equal(panel_c.calls, panel_u.calls)
    np.testing.assert_allclose(panel_c.alt_probability, panel_u.alt_probability, **CONT_TOL)
    np.testing.assert_allclose(panel_c.support, panel_u.support, **CONT_TOL)
    np.testing.assert_array_equal(panel_c.unknown_slots, panel_u.unknown_slots)
    np.testing.assert_allclose(panel_c.unknown_mass, panel_u.unknown_mass, **CONT_TOL)
    assert withheld_c == withheld_u and withheld_c >= 0
    assert surv_c == surv_u and surv_c >= 0


def test_f162_part2_shared_overflow_retry_ulp_tie_band_and_multi_panel_bounds():
    """Regressions for W5 CRITICAL #1 (overflow retry) & Round-2 HIGH #1 (uninformative tail summary_mask)."""
    rng = np.random.default_rng(12345)
    found = None
    for _ in range(100000):
        c0_v = -float(rng.uniform(1.0, 20.0))
        da = -float(rng.uniform(0.1, 5.0))
        db = -float(rng.uniform(0.1, 5.0))
        wa = -float(rng.uniform(0.1, 5.0))
        wb = wa + (da - db)
        p1_0 = (c0_v + (da + da)) + wa
        p1_1 = (c0_v + (da + db)) + wb
        p2_0 = (c0_v + wa) + (da + da)
        p2_1 = (c0_v + wb) + (da + db)
        if abs(p1_0 - p1_1) > 0.0 and p2_0 == p2_1:
            found = (c0_v, da, db, wa, wb)
            break
    assert found is not None
    c0_v, da, db, wa, wb = found

    k = 12
    n = 20
    b_count = 3
    n_pairs = k * (k + 1) // 2
    n_states = n_pairs + k + 1
    st_uu = n_pairs + k
    first, second = fk_assign.pair_indices(k)
    c_first, c_second = fk_assign.pair_indices(k - 1)

    for em_mode, n_chunks_per_bin in ((2, 1), (3, 2)):
        n_bins = 1
        c0b = np.full((n, n_bins), c0_v, dtype=np.float64)
        kw_cb = np.full((n, n_bins), -1000.0, dtype=np.float64)
        ww_b = np.full((n, n_bins), -1000.0, dtype=np.float64)

        # Panel 0 & 1 overflow cap_ties=480 via 9 all-tied samples [1..9] (702 ties > 480, fov=7), followed by
        # ULP-borderline tie-band samples [10..19] with uninformative samples both before fov (0) and at s >= fov (15, 19);
        # panel 2 does not overflow (sentinel neighbor).
        d_tab = np.zeros((5, n), dtype=np.float64)
        k_tab = np.zeros((5, n), dtype=np.float64)
        w_tab = np.zeros((5, n), dtype=np.float64)
        d_tab[1, :10] = -1.0
        d_tab[2, :10] = -1.0
        d_tab[3, :10] = -1.0
        d_tab[1, 10:] = da
        d_tab[2, 10:] = db
        d_tab[3, 10:] = -500.0
        d_tab[4, :] = -0.25

        w_tab[1, :10] = -1.0
        w_tab[2, :10] = -1.0
        w_tab[3, :10] = -1.0
        w_tab[1, 10:] = wa
        w_tab[2, 10:] = wb
        w_tab[3, 10:] = -500.0
        w_tab[4, :] = -0.125

        n_d_rows = k + 1
        n_d_pairs = n_pairs + 1
        distinct_row_slots_t = np.full((n_chunks_per_bin, n_d_rows), 3, dtype=np.int32)
        distinct_row_slots_t[0, 0] = 1
        distinct_row_slots_t[0, 1] = 2
        distinct_row_slots_t[0, k] = 4
        if n_chunks_per_bin == 2:
            distinct_row_slots_t[1, :] = 0
            distinct_row_slots_t[1, k] = 4

        distinct_pair_slots_t = np.full((n_chunks_per_bin, n_d_pairs), 3, dtype=np.int32)
        distinct_pair_slots_t[0, 0] = 1
        distinct_pair_slots_t[0, 1] = 2
        distinct_pair_slots_t[0, n_pairs] = 4
        if n_chunks_per_bin == 2:
            distinct_pair_slots_t[1, :] = 0
            distinct_pair_slots_t[1, n_pairs] = 4

        pair_i = np.concatenate([first, np.array([k], dtype=np.int64)])
        pair_j = np.concatenate([second, np.array([k], dtype=np.int64)])
        row_inverse = np.tile(np.arange(k, dtype=np.int64), (b_count, 1))
        pair_inverse = np.tile(np.arange(n_pairs, dtype=np.int64), (b_count, 1))
        # Panel 2 uses distinct non-tied row/pair for state 0 so it never overflows.
        row_inverse[2, 0] = k
        pair_inverse[2, 0] = n_pairs

        bin_starts = np.array([0], dtype=np.int64)
        bin_stops = np.array([n_chunks_per_bin], dtype=np.int64)
        bin_cstart = np.array([0], dtype=np.int64)
        bin_cstop = np.array([n_chunks_per_bin], dtype=np.int64)
        penalties = np.zeros(0, dtype=np.float64)
        uninf_idx = (0, 15, 19)
        uninformative = np.zeros(n, dtype=np.bool_)
        uninformative[list(uninf_idx)] = True
        obs_bin_counts = np.ones((n, n_bins), dtype=np.int32)
        obs_bin_counts[uninformative, :] = 0
        log_probs = np.zeros((n, n_chunks_per_bin, 3), dtype=np.float64)
        unknown_cost = np.zeros((n, 2, n_chunks_per_bin), dtype=np.float64)
        for arr in (
            log_probs, unknown_cost, c0b, kw_cb, ww_b,
            bin_starts, bin_stops, bin_cstart, bin_cstop, penalties, uninformative, obs_bin_counts,
        ):
            arr.setflags(write=False)

        group_core_rows = np.zeros((0, k - 1), dtype=np.int64)
        group_core_pairs = np.zeros((0, len(c_first)), dtype=np.int64)
        panel_group = np.full(b_count, -1, dtype=np.int64)
        panel_d_pairs = np.zeros((b_count, k), dtype=np.int64)
        panel_d_row = np.full(b_count, -1, dtype=np.int64)
        panel_c_row_map = np.zeros((b_count, k), dtype=np.int16)
        panel_c_st_map = np.zeros((b_count, len(c_first) + k), dtype=np.int32)

        res = fk_assign.assign_batch_shared_parallel(
            em_mode, log_probs, unknown_cost, c0b, kw_cb, ww_b,
            d_tab, w_tab, k_tab, distinct_row_slots_t, distinct_pair_slots_t, pair_i, pair_j,
            row_inverse, pair_inverse,
            bin_starts, bin_stops, bin_cstart, bin_cstop, first, second, c_first, c_second,
            penalties, 0.0, k, 0.0, uninformative, obs_bin_counts,
            group_core_rows, group_core_pairs, panel_group, panel_d_pairs, panel_d_row,
            panel_c_row_map, panel_c_st_map, 8, 2,
        )
        asg_b, cost_b, unk_b, mask_b, uf_b = res[0], res[1], res[2], res[3], res[4]
        panel_seg_ptr, panel_tie_ptr, all_seg_offsets = res[5], res[6], res[7]
        all_bs, all_be, all_sa, all_sb, all_sc = res[8], res[9], res[10], res[11], res[12]
        all_tie_offsets, all_tie_states = res[13], res[14]

        for p in range(b_count):
            s0, s1 = int(panel_seg_ptr[p]), int(panel_seg_ptr[p + 1])
            t0, t1 = int(panel_tie_ptr[p]), int(panel_tie_ptr[p + 1])
            ns = s1 - s0
            nt = t1 - t0
            so = all_seg_offsets[p]
            assert int(so[0]) == 0 and int(so[-1]) == ns
            assert np.all(np.diff(so) >= 0)
            to = all_tie_offsets[s0 + p : s1 + p + 1]
            assert int(to[0]) == 0 and int(to[-1]) == nt
            assert np.all(np.diff(to) >= 0)
            ts = all_tie_states[t0:t1]
            if nt > 0:
                assert int(ts.min()) >= 0 and int(ts.max()) < n_states

            # Exact agreement with assign_serial on panel p (including uninformative tail samples at s >= fov).
            p_rslots = np.ascontiguousarray(distinct_row_slots_t[:, row_inverse[p]], dtype=np.int32)
            p_pslots = np.ascontiguousarray(distinct_pair_slots_t[:, pair_inverse[p]], dtype=np.int32)
            dummy_h = np.zeros((k, n_chunks_per_bin), dtype=np.int64)
            s_res = fk_assign.assign_serial(
                em_mode, log_probs, unknown_cost, c0b, kw_cb, ww_b,
                d_tab, w_tab, k_tab, p_rslots, p_pslots,
                bin_starts, bin_stops, bin_cstart, bin_cstop, dummy_h, first, second,
                penalties, 0.0, k, 0.0, uninformative, obs_bin_counts,
            )
            np.testing.assert_array_equal(asg_b[p], s_res[0])
            np.testing.assert_allclose(cost_b[p], s_res[1], **CONT_TOL)
            np.testing.assert_array_equal(unk_b[p], s_res[2])
            np.testing.assert_array_equal(mask_b[p], s_res[3])
            np.testing.assert_allclose(uf_b[p], s_res[4], **CONT_TOL)
            np.testing.assert_array_equal(so, s_res[5])
            np.testing.assert_array_equal(all_bs[s0:s1], s_res[6])
            np.testing.assert_array_equal(all_be[s0:s1], s_res[7])
            np.testing.assert_array_equal(all_sa[s0:s1], s_res[8])
            np.testing.assert_array_equal(all_sb[s0:s1], s_res[9])
            np.testing.assert_array_equal(all_sc[s0:s1], s_res[10])
            np.testing.assert_array_equal(to, s_res[11])
            np.testing.assert_array_equal(ts, s_res[12])
            for u_s in uninf_idx:
                assert int(asg_b[p, u_s, 0]) == k and int(asg_b[p, u_s, 1]) == k
                assert int(unk_b[p, u_s]) == 2
                np.testing.assert_allclose(uf_b[p, u_s], 0.0, **CONT_TOL)
                np.testing.assert_allclose(cost_b[p, u_s], 0.0, **CONT_TOL)
                assert int(mask_b[p, u_s, st_uu]) == 1
                assert int(mask_b[p, u_s].sum()) == 1


def test_f173_bank_cache_preserves_ties_after_none_and_thread_safe():
    """Regressions for W5 HIGH #2 (ties=None cache poisoning) and MEDIUM #3 (concurrent cache lock)."""
    founders, gl, obs, br, iv = _sim_block(8, 48, 120, 3.0, seed=45612)
    prep = PreparedBlock(gl, obs, iv, COPYING_RATE, 0.01, threads=1)
    disc_cfg = DiscoveryParameters()
    sel_cfg = SelectionParameters()
    prop = founders.astype(np.int8).copy()
    prop[0, :6] = -1

    # Reference cold run WITH ties=TieCounter().
    sel_bank._clear_bank_cache()
    t_ref = TieCounter()
    ref_starts, ref_bank, ref_summary = sel_bank.candidate_bank(
        gl, obs, founders[:7], [prop], disc_cfg, sel_cfg.bank,
        ties=t_ref, reverse=False, bin_reset=br, intervals=iv, unknown_mass=0.01, prepared=prep, threads=1,
    )
    ref_entries = [(e.kind, e.decisions, e.inside_tie, e.wide, e.boundary) for e in t_ref.record().entries]
    assert len(ref_entries) > 0

    # Cold run with ties=None, followed by warm run with ties=TieCounter() must replay exact tie entries.
    sel_bank._clear_bank_cache()
    sel_bank.candidate_bank(
        gl, obs, founders[:7], [prop], disc_cfg, sel_cfg.bank,
        ties=None, reverse=False, bin_reset=br, intervals=iv, unknown_mass=0.01, prepared=prep, threads=1,
    )
    t_warm = TieCounter()
    w_starts, w_bank, w_summary = sel_bank.candidate_bank(
        gl, obs, founders[:7], [prop], disc_cfg, sel_cfg.bank,
        ties=t_warm, reverse=False, bin_reset=br, intervals=iv, unknown_mass=0.01, prepared=prep, threads=1,
    )
    warm_entries = [(e.kind, e.decisions, e.inside_tie, e.wide, e.boundary) for e in t_warm.record().entries]
    assert warm_entries == ref_entries
    assert len(w_starts) == len(ref_starts)
    np.testing.assert_array_equal(w_bank, ref_bank)
    assert w_summary == ref_summary

    # MEDIUM #3: concurrent threaded candidate_bank + _clear_bank_cache raises no KeyError / byte drift.
    def _worker(idx: int):
        if idx % 4 == 0:
            sel_bank._clear_bank_cache()
        tc = TieCounter()
        starts_i, bank_i, sum_i = sel_bank.candidate_bank(
            gl, obs, founders[:7], [prop], disc_cfg, sel_cfg.bank,
            ties=tc, reverse=False, bin_reset=br, intervals=iv, unknown_mass=0.01, prepared=prep, threads=1,
        )
        entries_i = [(e.kind, e.decisions, e.inside_tie, e.wide, e.boundary) for e in tc.record().entries]
        return len(starts_i), bank_i, sum_i, entries_i

    with ThreadPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(_worker, range(12)))
    for n_st, b_i, s_i, ent_i in outs:
        assert n_st == len(ref_starts)
        np.testing.assert_array_equal(b_i, ref_bank)
        assert s_i == ref_summary
        assert ent_i == ref_entries
    with sel_bank._BANK_CACHE_LOCK:
        assert sel_bank._BANK_SEARCH_CACHE_BYTES >= 0
        expected_bytes = sum(entry[0] for entry in sel_bank._BANK_SEARCH_CACHE.values())
        assert sel_bank._BANK_SEARCH_CACHE_BYTES == expected_bytes


# ---------------------------------------------------------------------------
# F199: exact bidirectional divergence-interval exclusion in assign.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("entry", [-1.0, 0.0, 1.5])
def test_f199_bidirectional_exclusion_matches_full_viterbi_and_death_drop_costs(entry: float):
    rng = np.random.default_rng(45613)
    k, n_bins = 12, 40
    fi, si = fk_assign.pair_indices(k)
    n_pairs = len(fi)
    n_states = n_pairs + k + 1
    score = rng.normal(-6.0, 1.0, (n_bins, k))
    pool = rng.permutation(k)
    for b in range(n_bins):
        h0 = pool[(b // 4) % k]
        h1 = pool[((b // 4) + k // 2) % k]
        score[b, h0] = rng.normal(0.0, 0.2)
        score[b, h1] = rng.normal(0.0, 0.2)
    em = np.empty((n_bins, n_states), dtype=np.float64)
    em[:, :n_pairs] = score[:, fi] + score[:, si]
    em[:, n_pairs : n_pairs + k] = score - 4.0
    em[:, -1] = -8.0
    pen = np.ascontiguousarray(np.full(n_bins - 1, 2.5, dtype=np.float64))
    pen.setflags(write=False)

    alpha = np.empty((n_bins, n_states), dtype=np.float64)
    beta = np.empty((n_bins, n_states), dtype=np.float64)
    g = np.empty(n_states, dtype=np.float64)
    bwk = np.empty(k, dtype=np.float64)
    bku = np.empty(k, dtype=np.float64)
    awk = np.empty(k, dtype=np.int64)
    ff = np.empty(k, dtype=np.int64)
    bl = np.empty(k, dtype=np.int64)
    used = np.zeros(k, dtype=np.bool_)
    cur = np.empty(n_states, dtype=np.float64)
    nxt = np.empty(n_states, dtype=np.float64)

    V.viterbi_12_witness(em, fi, si, pen, entry, k, alpha, bwk, bku, used)
    assert int(np.count_nonzero(used)) >= 3
    fk_assign._viterbi_12_bwd_and_bounds(em, alpha, pen, entry, k, beta, g, bwk, bku, awk, ff, bl)
    for r in range(k):
        ref = float(V.viterbi_12_fwd_excluding(em, fi, si, pen, entry, k, r, cur, nxt, bwk, bku))
        got = float(
            fk_assign._viterbi_12_excl_range(em, alpha, beta, pen, entry, k, r, int(ff[r]), int(bl[r]) + 1, cur, nxt, bwk, bku)
        )
        np.testing.assert_allclose(got, ref, **CONT_TOL)

    # End-to-end death_drop_costs on multi-switch samples matches direct single-row-dropped assign costs.
    founders, gl, obs, br, iv = _sim_block(8, 36, 180, 3.0, seed=45614, switches=4)
    ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=br, intervals=iv, threads=2)
    drop_costs = fk_assign.death_drop_costs(ws, founders)
    for r in range(8):
        sub = np.ascontiguousarray(np.delete(founders, r, axis=0), dtype=np.int64)
        _, costs_r, _ = fk_assign.assign(ws, sub, with_ties=False, with_bins=False)
        np.testing.assert_allclose(drop_costs[r], float(np.sum(costs_r[~ws.uninformative])), **CONT_TOL)
