"""v4.51.0 Fresh-Eyes Audit P7 regression tests (P7-01 through P7-12)."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.assembly.refinement import (
    beam,
    checkpoints,
    costs,
    count,
    fit,
    polish_cache,
    proposals,
    run,
    seeded_search,
    window,
)
from haplotype_reconstruction.science.assembly.refinement.count import CountPass
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    DEFAULT_RESET_RATE,
    MAP_PROBABILITY_FLOOR,
    RefinementParameters,
)
from haplotype_reconstruction.science.assembly.refinement.beam import potts_bin_messages
from haplotype_reconstruction.science.shared.copying import switch_cost as shared_switch_cost
from haplotype_reconstruction.stages.assembly.storage import Windows
from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("refinement:rs01", "refinement:rs05", "refinement:rc02")

# Tolerance well above ULP reassociation drift and well below scientific scale (AGENTS.md §2.6).
TOL = dict(rtol=1e-9, atol=1e-10)


def _make_coarse_window_inputs(k: int, w: int, n: int, b_u: int, seed: int):
    rng = np.random.default_rng(seed)
    q = k * (k + 1) // 2
    em = [np.ascontiguousarray(rng.normal(scale=0.6, size=(n, q, b_u)), dtype=np.float64) for _ in range(w)]
    cols = rng.integers(0, k, size=(w, k), dtype=np.int64)
    start = np.ascontiguousarray(rng.normal(scale=0.4, size=(n, q)), dtype=np.float64)
    end = np.ascontiguousarray(rng.normal(scale=0.4, size=(n, q)), dtype=np.float64)
    return em, cols, start, end


# ---------------------------------------------------------------------------
# P7-01: O(b_u) linear DP in coarse refinement windows & seeded_search + costs
# ---------------------------------------------------------------------------


def test_p7_01_proposals_linear_coarse_exact_parity_and_b200_scaling(monkeypatch):
    """Coarse L2+ windows eliminate O(b_u^2) runs/seg tables with <1e-10 parity and linear b_u=200 scaling."""
    # 1. Parity at b_u = 18 (> _SEG_TABLE_MAX_BINS=16), k = 16 (states = 136 >= 6 * 18 = 108) vs quadratic ref.
    k, w, n, b_u = 16, 3, 4, 18
    em, cols, start, end = _make_coarse_window_inputs(k, w, n, b_u, seed=45101)
    first, second = unordered_pairs(k)
    focal = 0
    fz = np.flatnonzero((first == focal) | (second == focal))
    bg = np.flatnonzero((first != focal) & (second != focal))
    cost = 1.75

    em_ro = proposals._ro_f64_list(em)
    cands = np.tile(np.arange(k, dtype=np.int64), w)
    offs = np.arange(w + 1, dtype=np.int64) * k

    # _state_tables_ro omits O(b_u^2) segment tables above _SEG_TABLE_MAX_BINS.
    st_lin = [proposals._state_tables_ro(em_ro[u], cols[u], first, second) for u in range(w)]
    assert st_lin[0][2].size == 0  # best/bx/by/mx/my are 0-sized sentinels
    p_l, t_l, s_l = List(), List(), List()
    for u in range(w):
        pr, sf, sg = proposals._unit_tables(*st_lin[u], focal, bg)
        assert sg.size == 0
        p_l.append(pr)
        t_l.append(sf)
        s_l.append(sg)

    # Compare against quadratic reference by raising _SEG_TABLE_MAX_BINS in py_func.
    monkeypatch.setattr(proposals, "_SEG_TABLE_MAX_BINS", 64)
    st_quad = [proposals._state_tables_ro.py_func(em_ro[u], cols[u], first, second) for u in range(w)]
    monkeypatch.undo()
    assert st_quad[0][2].size > 0
    p_q, t_q, s_q = List(), List(), List()
    for u in range(w):
        pr, sf, sg = proposals._unit_tables(*st_quad[u], focal, bg)
        assert sg.size > 0
        p_q.append(pr)
        t_q.append(sf)
        s_q.append(sg)

    box_lin = proposals._window_box_ro(em_ro, cols, cands, offs, focal, first, second, cost, end, fz, bg, p_l, t_l, s_l)
    box_quad = proposals._window_box_ro(em_ro, cols, cands, offs, focal, first, second, cost, end, fz, bg, p_q, t_q, s_q)
    assert_allclose(box_lin, box_quad, **TOL)

    # Full WindowSolver._template on coarse b_u=18 window; verify exact value agreement with _samples_value_linear.
    k_s = 6
    em_s, cols_s, start_s, end_s = _make_coarse_window_inputs(k_s, w, 5, b_u, seed=451011)
    first_s, second_s = unordered_pairs(k_s)
    fz_s = np.flatnonzero((first_s == 0) | (second_s == 0))
    bg_s = np.flatnonzero((first_s != 0) & (second_s != 0))
    s_lin = proposals.WindowSolver(em_s, None, cost, RefinementParameters().window_work_coefficient)
    out_lin = s_lin._template(s_lin.emissions, None, cols_s, np.full(w, k_s, np.int64), start_s, end_s)
    assert len(out_lin) == k_s
    for _f, rows_f, diag_f in out_lin:
        assert diag_f["status"] in (proposals.CHANGED, proposals.UNCHANGED)
        if rows_f is not None:
            assert rows_f.shape == (w,)

    total_bs = w * b_u
    bg_s_em = np.empty((5, total_bs, len(bg_s)), dtype=np.float64)
    fe_s_all = np.empty((5, total_bs, k_s, k_s), dtype=np.float64)
    unit_s = np.empty(total_bs, dtype=np.int64)
    for u in range(w):
        for m in range(b_u):
            t = u * b_u + m
            unit_s[t] = u
            for bi, z in enumerate(bg_s):
                pz = int(proposals.pair_index(int(cols_s[u, int(first_s[z])]), int(cols_s[u, int(second_s[z])])))
                bg_s_em[:, t, bi] = em_s[u][:, pz, m]
            for r_opt in range(k_s):
                for c_idx in range(k_s):
                    pr = r_opt if c_idx == 0 else int(cols_s[u, c_idx])
                    fe_s_all[:, t, r_opt, c_idx] = em_s[u][:, int(proposals.pair_index(r_opt, pr)), m]
    inc_v = seeded_search._samples_value_linear(
        fe_s_all, bg_s_em, unit_s, cols_s[:, 0].copy(), 0, total_bs, start_s, end_s, fz_s, bg_s, cost
    ).sum()
    if out_lin[0][1] is not None:
        best_v = seeded_search._samples_value_linear(
            fe_s_all, bg_s_em, unit_s, out_lin[0][1], 0, total_bs, start_s, end_s, fz_s, bg_s, cost
        ).sum()
        assert best_v >= inc_v - 1e-9

    # 2. b_u = 200 scaling & memory accounting at K = 30.
    em_100 = [np.zeros((1, 1, 100), dtype=np.float64) for _ in range(4)]
    em_200 = [np.zeros((1, 1, 200), dtype=np.float64) for _ in range(4)]
    s_100 = proposals.WindowSolver(em_100, None, 2.0, RefinementParameters().window_work_coefficient)
    s_200 = proposals.WindowSolver(em_200, None, 2.0, RefinementParameters().window_work_coefficient)
    tb_100 = s_100.template_bytes("fine", 0, 4, samples=40, founders=30)
    tb_200 = s_200.template_bytes("fine", 0, 4, samples=40, founders=30)
    assert tb_200 < 2.2 * tb_100  # linear in b_u (not 4x quadratic; zero 568 MiB runs array)
    assert tb_200 < (1 << 30)

    # Active b_u = 200 solve completes cleanly and fast.
    em_big, cols_big, st_big, en_big = _make_coarse_window_inputs(8, 3, 6, 200, seed=45102)
    t0 = time.perf_counter()
    s_big = proposals.WindowSolver(em_big, None, 2.0, RefinementParameters().window_work_coefficient)
    out_big = s_big._template(s_big.emissions, None, cols_big, np.full(3, 8, np.int64), st_big, en_big)
    elapsed = time.perf_counter() - t0
    assert len(out_big) == 8
    assert elapsed < 5.0, f"b_u=200 coarse window solve took too long: {elapsed:.2f}s"

    # 3. Residual seg_tables bytes included in template_bytes when active (K=12, states=78 >= 6*12=72).
    em_seg = [np.zeros((1, 1, 12), dtype=np.float64) for _ in range(2)]
    em_noseg = [np.zeros((1, 1, 1), dtype=np.float64) for _ in range(24)]
    tb_seg = proposals.WindowSolver(em_seg, None, 2.0, 1).template_bytes("fine", 0, 2, samples=20, founders=12)
    tb_noseg = proposals.WindowSolver(em_noseg, None, 2.0, 1).template_bytes("fine", 0, 24, samples=20, founders=12)
    assert tb_seg > 0 and tb_noseg > 0
    # At K=12, b_u=12: 48 * samples * 2 * 12^2 = 276,480 extra bytes for active seg_tables.
    assert tb_seg >= 48 * 20 * 2 * 144


def test_p7_01_seeded_search_linear_dp_exact_parity_and_b200_scaling():
    """seeded_search linear DP matches quadratic context/samples_value to <1e-10 and scales linearly at B=200."""
    k, w, n, b_u = 6, 3, 5, 12  # total_bins = 36 > _RUNS_MAX_BINS = 32
    total_b = w * b_u
    first, second = unordered_pairs(k)
    focal = 0
    fz = np.flatnonzero((first == focal) | (second == focal))
    bg = np.flatnonzero((first != focal) & (second != focal))
    em, cols, start, end = _make_coarse_window_inputs(k, w, n, b_u, seed=45103)
    cost = 1.5

    # Compare _samples_value_linear vs quadratic context + samples_value on candidate rows.
    cand_rows = cols[:, focal].copy()
    cand_rows[1] = (cand_rows[1] + 1) % k
    bg_em = np.empty((n, total_b, len(bg)), dtype=np.float64)
    fe_all = np.empty((n, total_b, k, k), dtype=np.float64)
    unit_map = np.empty(total_b, dtype=np.int64)
    for u in range(w):
        for m in range(b_u):
            t = u * b_u + m
            unit_map[t] = u
            for bi, z in enumerate(bg):
                a, b = int(first[z]), int(second[z])
                pz = int(proposals.pair_index(int(cols[u, a]), int(cols[u, b])))
                bg_em[:, t, bi] = em[u][:, pz, m]
            for r_opt in range(k):
                for c_idx in range(k):
                    partner_row = r_opt if c_idx == focal else int(cols[u, c_idx])
                    pz = int(proposals.pair_index(r_opt, partner_row))
                    fe_all[:, t, r_opt, c_idx] = em[u][:, pz, m]

    bg_ctx = seeded_search.context(bg_em, start, end, fz, bg, cost)
    ref_vals = seeded_search.samples_value(fe_all, unit_map, cand_rows, 0, total_b, bg_ctx, cost)
    lin_vals = seeded_search._samples_value_linear(
        fe_all, bg_em, unit_map, cand_rows, 0, total_b, start, end, fz, bg, cost
    )
    assert_allclose(lin_vals, ref_vals, **TOL)

    # Compare _incumbent_fb_linear boundary maxima against _samples_value_linear.
    base_rows = cols[:, focal].copy()
    bins_arr = np.arange(w + 1, dtype=np.int64) * b_u
    inc_lin = seeded_search._samples_value_linear(
        fe_all, bg_em, unit_map, base_rows, 0, total_b, start, end, fz, bg, cost
    )
    nb = len(bg)
    F_f = np.empty((w + 1, k), dtype=np.float64)
    F_b = np.empty((w + 1, nb), dtype=np.float64)
    F_top = np.empty(w + 1, dtype=np.float64)
    G_f = np.empty((w + 1, k), dtype=np.float64)
    G_b = np.empty((w + 1, nb), dtype=np.float64)
    for s in range(n):
        seeded_search._incumbent_fb_linear(
            s, fe_all, bg_em, bins_arr, base_rows, start, end, fz, bg, cost,
            w, k, nb, F_f, F_b, F_top, G_f, G_b,
        )
        end_v = max(float(np.max(F_f[w] + end[s, fz])), float(np.max(F_b[w] + end[s, bg])))
        assert_allclose(end_v, inc_lin[s], **TOL)
        # Forward + backward across interior boundary u=1 must also equal full incumbent value!
        mid_v = max(
            float(np.max(F_f[1] + G_f[1])),
            float(np.max(F_b[1] + G_b[1])),
            float(F_top[1] - cost + max(float(np.max(G_f[1])), float(np.max(G_b[1])))),
        )
        assert_allclose(mid_v, inc_lin[s], **TOL)

    # Full _search_emissions_kernel run at total_bins = 200 (w=4, b_u=50) stays linear and fast.
    k2, w2, n2, b_u2 = 8, 4, 6, 50
    q2 = k2 * (k2 + 1) // 2
    f2, s2 = unordered_pairs(k2)
    fz2 = np.flatnonzero((f2 == 0) | (s2 == 0))
    bg2 = np.flatnonzero((f2 != 0) & (s2 != 0))
    em2, cols2, st2, en2 = _make_coarse_window_inputs(k2, w2, n2, b_u2, seed=45104)
    cands2 = np.tile(np.arange(k2, dtype=np.int64), w2)
    offs2 = np.arange(w2 + 1, dtype=np.int64) * k2
    t0 = time.perf_counter()
    rows_out, gain_out, stats_out = seeded_search._search_emissions_kernel(
        seeded_search._ro_f64_list(em2),
        cols2,
        cands2,
        offs2,
        0,
        cols2[:, 0].copy(),
        f2,
        s2,
        fz2,
        bg2,
        1.5,
        st2,
        en2,
        np.full((w2 + 1, n2, q2), 100.0),
        1e-6,
        False,
        0,
    )
    elapsed = time.perf_counter() - t0
    assert rows_out.shape == (w2,)
    assert math.isfinite(float(gain_out))
    assert stats_out[1] == n2
    assert elapsed < 5.0, f"total_bins=200 seeded search took too long: {elapsed:.2f}s"

    # costs.seeded_search_bytes at K=30, bins=200 is linear (<< 1 GiB, not 2.64+ GiB quadratic!).
    sb_200 = costs.seeded_search_bytes(samples=100, units=4, bins=200, rows=30, founders=30)
    sb_100 = costs.seeded_search_bytes(samples=100, units=4, bins=100, rows=30, founders=30)
    assert sb_200 < (512 << 20)
    assert sb_200 < 2.2 * sb_100


# ---------------------------------------------------------------------------
# P7-02: checkpoints.stride() bounded to fixed MESSAGE_BYTES without N=71 cliff
# ---------------------------------------------------------------------------


def test_p7_02_checkpoints_stride_bounded_ram_no_cliff():
    """stride(founders, blocks, samples, guarded) bounds RAM to <= MESSAGE_BYTES with no N=70/71 cliff."""
    assert not hasattr(checkpoints, "MESSAGE_BOUNDARY_BYTES")
    k, blocks = 30, 20_000
    q = k * (k + 1) // 2
    for guarded in (False, True):
        arrays = 4 if guarded else 2
        prev_ram = None
        for n in (10, 50, 70, 71, 80, 200):
            s = checkpoints.stride(k, blocks, n, guarded)
            per_boundary = arrays * 8 * n * q
            stored = len(checkpoints.boundaries(blocks, s))
            ram = stored * per_boundary
            assert ram <= checkpoints.MESSAGE_BYTES + per_boundary, (n, guarded, s, ram)
            if n == 71 and prev_ram is not None:
                # Zero 16x RAM cliff at N=71!
                assert max(ram, prev_ram) <= 1.25 * min(ram, prev_ram)
            if n == 70:
                prev_ram = ram

    # Small B still uses stride == 1 when total dense messages fit MESSAGE_BYTES.
    assert checkpoints.stride(30, 250, 200, False) == 1
    assert checkpoints.stride(30, 250, 200, True) > 1


# ---------------------------------------------------------------------------
# P7-03: branch_status derived strictly from finalized live_alternatives
# ---------------------------------------------------------------------------


def _dummy_count_pass(r0, r1, *, branch_status="none", live_alternatives=()):
    s0 = np.array([-5.0, -5.0], dtype=np.float64)
    return CountPass(
        rows=r0,
        scores=s0,
        F=-10.0,
        founders_before=2,
        fits=(),
        decisions=(),
        final_fit="start",
        weak_junctions=(),
        ambiguous=False,
        live_alternatives=live_alternatives,
        unresolved_alternatives=(),
        continuation_families=(),
        count_unverified=(),
        branch_evaluations=1,
        branch_reused_fits=0,
        branch_status=branch_status,
        selected_branch="b0",
        input_F0=-10.0,
        count_continuations=(),
        branch_replays=(),
        count_branch_evaluations=0,
    )


def test_p7_03_branch_status_derived_from_live_alternatives(monkeypatch):
    """resolve_branch_status keeps branch_status synchronized across fast exit, full exit, and _polish."""
    assert count.resolve_branch_status(live_alternatives=(), branched=False) == "none"
    assert count.resolve_branch_status(live_alternatives=(), branched=True) == "resolved"
    assert count.resolve_branch_status(live_alternatives=(dict(panels=(1, 2)),), branched=False) == "same_k_tie"
    assert count.resolve_branch_status(live_alternatives=(), overflow=True) == "unresolved_budget"
    assert count.resolve_branch_status(live_alternatives=(), unresolved_continuation=True) == "unresolved_count_continuation"
    assert count.resolve_branch_status(live_alternatives=(), ambiguous_k=True) == "ambiguous_k"

    # _polish opening a tie from initial branch_status == "none" must update to "same_k_tie"!
    r0 = np.array([[0, 0], [1, 1]], dtype=np.int64)
    r1 = np.array([[0, 1], [1, 0]], dtype=np.int64)
    t0 = tuple(tuple(row) for row in r0.tolist())
    t1 = tuple(tuple(row) for row in r1.tolist())

    def _fit(rows, f_val, label):
        return fit.Fit(
            rows=rows.copy(),
            summary=fit.FitSummary(
                label=label, founders=2, F0=f_val, F=f_val, converged=True, sweeps=1, first="fwd",
                F_fwd=f_val, F_rev=None, max_frontier=1, frontier_fallbacks=0, accepted=1, max_deviation=0.0,
            ),
            weak_junctions=(),
        )

    class _FakeEngine:
        reverse = False
        speculative = False

        def bind_fits(self, cnt, _items):
            return tuple(range(cnt))

        def converge(self, panel, label, _budget, *, polish=False, ordinal=None):
            return _fit(panel, -10.0, label)

        def per_sample(self, _panel, _budget):
            return np.array([-5.0, -5.0], dtype=np.float64)

    base_none = _dummy_count_pass(r0, r1, branch_status="none", live_alternatives=())
    new_live = (dict(panels=(t0, t1)),)
    monkeypatch.setattr(run, "_terminal_family", lambda _e, _fits, final, scores, _b: (final, scores, new_live))
    polished, _ = run._polish(_FakeEngine(), base_none, B.team(1), concurrent=False)
    assert polished.live_alternatives == new_live
    assert polished.branch_status == "same_k_tie"


# ---------------------------------------------------------------------------
# P7-04: _beam_template_tiled O(W) checkpointed suffix/forward + log_mode fast path
# ---------------------------------------------------------------------------


def test_p7_04_beam_tiled_linear_work_parity_and_non_tiled_log_mode():
    """Tiled beam matches dense beam to <1e-10 across small/large budgets and log_mode=0,1."""
    syn = B.make_component(45104, founders=4, blocks=10, sites=4, samples=8, extra_rows=2)
    ws = B.workspace(syn, resident=True)
    start_rows = np.asarray(syn.component.rows, dtype=np.int64)
    wb = beam.WindowBeam(ws, None, syn.genetic_map, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    k = start_rows.shape[0]
    first, second = unordered_pairs(k)
    states = len(first)
    haps = np.ascontiguousarray(np.repeat(start_rows, wb.bin_counts, axis=1), np.int64)
    ff, gg = potts_bin_messages(haps, wb.logs, wb.bin_offsets, wb.rho)
    groups_arr = np.asarray([(b, b + 1) for b in range(wb.blocks)], np.int64)
    logs_l, cc_l, cols_l, choices_l = List(), List(), List(), List()
    cur = np.zeros((wb.blocks, k), np.int64)
    unit_mp = np.full(wb.blocks, wb._max_pairs, np.int64)
    for u in range(wb.blocks):
        p = np.arange(ws.panels[u].rows, dtype=np.int64)[:, None]
        for f in range(k):
            cur[u, f] = int(start_rows[f, u])
        lo, hi = int(wb.bin_offsets[u]), int(wb.bin_offsets[u + 1])
        logs_l.append(np.ascontiguousarray(wb.logs[:, lo:hi]))
        cc_l.append(np.ascontiguousarray(wb.rho[:, lo:hi]))
        cols_l.append(np.ascontiguousarray(haps[:, lo:hi]))
        choices_l.append(np.ascontiguousarray(np.repeat(p[:, 0:1], wb.bin_counts[u], axis=1), np.int64))

    empty_dense = np.empty((0, 0, 0), np.float64)
    empty_flat = np.empty((0, 0), np.float64)
    empty_i64 = np.empty(0, np.int64)
    empty_em = List.empty_list(beam._F64_3)
    empty_rho = np.empty((0, 0), np.float64)
    empty_shared = List.empty_list(beam._BEAM_TABLE)
    empty_cc = List.empty_list(beam._F64_2)

    a, c, width, quantum = 1, 9, 4, 1e-6
    ff_a = np.ascontiguousarray(ff[a])
    gg_c = np.ascontiguousarray(gg[c])
    ref = beam.beam_template(
        logs_l, cc_l, states, cols_l, choices_l, first, second, 0, groups_arr, ff, gg, a, c, width, cur, quantum
    )
    for lm in (0, 1):
        for s_budget in (1, 1 << 12, 1 << 30):
            got = beam._beam_template_budget(
                logs_l if lm == 0 else empty_em,
                cc_l if lm == 0 else empty_cc,
                wb._dense_logs if lm == 1 else empty_dense,
                empty_flat,
                empty_i64,
                empty_em,
                wb.rho if lm != 0 else empty_rho,
                wb.bin_offsets if lm != 0 else empty_i64,
                unit_mp if lm != 0 else empty_i64,
                np.int64(lm),
                states,
                cols_l,
                choices_l,
                first,
                second,
                0,
                groups_arr,
                ff_a,
                gg_c,
                a,
                c,
                width,
                cur,
                quantum,
                empty_shared,
                False,
                np.int64(s_budget),
            )
            assert_array_equal(got[0], ref[0])
            assert_allclose(got[1], ref[1], **TOL)
            assert_array_equal(got[2], ref[2])


# ---------------------------------------------------------------------------
# P7-05: WindowSolver._solve_stage2 parallel chunking via team.thread_map
# ---------------------------------------------------------------------------


def test_p7_05_stage2_parallel_chunking_exact_parity(monkeypatch):
    """WindowSolver._solve_stage2 dispatches active focals across team.thread_map with exact parity."""
    monkeypatch.setattr(proposals, "THREAD_WORK_FLOOR", 1024)
    k, w, n = 8, 4, 8
    q = k * (k + 1) // 2
    rng = np.random.default_rng(45105)
    em = [np.ascontiguousarray(rng.normal(scale=1.5, size=(n, q, 1)), dtype=np.float64) for _ in range(w)]
    cols = rng.integers(0, k, size=(w, k), dtype=np.int64)
    start = np.ascontiguousarray(rng.normal(scale=0.3, size=(n, q)), dtype=np.float64)
    end = np.ascontiguousarray(rng.normal(scale=0.3, size=(n, q)), dtype=np.float64)
    cost = 2.0
    sizes = np.full(w, k, np.int64)

    solver_ser = proposals.WindowSolver(em, None, cost, RefinementParameters().window_work_coefficient)
    stage1_cache = solver_ser._stage1(solver_ser.emissions, cols, sizes, start, end)
    # Force >=4 focals into S1_CANONICAL so stage-2 parallel chunking is always exercised cleanly.
    forced_code = stage1_cache["code"].copy()
    forced_code[:4] = proposals.S1_CANONICAL
    stage1_forced = dict(stage1_cache, code=forced_code)
    out_ser = solver_ser._template(solver_ser.emissions, None, cols, sizes, start, end, team=None, stage1=stage1_forced)

    map_calls = []

    class _FakeTeam:
        def threads(self):
            return 4

        def thread_map(self, fn, items, *, label=None):
            items_l = list(items)
            map_calls.append((len(items_l), label))
            return [fn(x) for x in items_l]

    solver_par = proposals.WindowSolver(em, None, cost, RefinementParameters().window_work_coefficient)
    out_par = solver_par._template(
        solver_par.emissions, None, cols, sizes, start, end, team=_FakeTeam(), stage1=stage1_forced, split=4
    )
    assert len(out_par) == len(out_ser) == k
    for f in range(k):
        assert out_par[f][0] == out_ser[f][0]
        if out_ser[f][1] is None:
            assert out_par[f][1] is None
        else:
            assert_array_equal(out_par[f][1], out_ser[f][1])
        assert out_par[f][2]["status"] == out_ser[f][2]["status"]
    assert len(map_calls) >= 1 and map_calls[0][0] == 4 and "stage2" in (map_calls[0][1] or "")


# ---------------------------------------------------------------------------
# P7-06: fit.boundary_costs avoids streaming window allocation; storage caches partial_count
# ---------------------------------------------------------------------------


def test_p7_06_boundary_costs_no_window_alloc_and_storage_partial_cache():
    """fit.boundary_costs computes costs directly without allocating a 128 MiB streaming window."""
    syn = B.make_component(45106, founders=3, blocks=4, sites=6, samples=4, uncalled=0.1)
    ws = B.workspace(syn, resident=False, capacity=4)
    eng = B.engine(ws)
    expected = window.boundary_costs(ws.evidence, ws.kept, ws.hazards, ws.offsets, 3)

    def _forbid_window(*_a, **_kw):
        raise AssertionError("boundary_costs must not allocate an unleased streaming window")

    ws.windows.view = _forbid_window
    got = eng.boundary_costs(3, B.team(1))
    assert_allclose(got, expected, **TOL)

    # Windows.samples_view() reuses cached _partial_count without re-summing self.partial.
    w_store = Windows(ws.evidence, ws.kept, ws.partial, ws.hazards, resident=False, capacity=4)
    assert w_store._partial_count == int(ws.partial.sum())
    sv = w_store.samples_view(3, 0, 2)
    assert sv[5].shape[1] == max(1, w_store._partial_count)


# ---------------------------------------------------------------------------
# P7-08: _polish concurrent failure aborts work immediately and re-raises child error
# ---------------------------------------------------------------------------


def test_p7_08_polish_concurrent_aborts_work_on_child_failure():
    """Concurrent _polish calls engine.windows.work.abort() on child failure and propagates original error."""
    # Four genuinely distinct 2x3 panels (not row permutations of each other) so >=2 run concurrently.
    r0 = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int64)
    r1 = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64)
    r2 = np.array([[0, 0, 1], [1, 1, 0]], dtype=np.int64)
    r3 = np.array([[0, 1, 1], [1, 0, 0]], dtype=np.int64)
    aborted = []

    class _Work:
        def abort(self):
            aborted.append(True)

    def _fit(rows, f_val, label):
        return fit.Fit(
            rows=rows.copy(),
            summary=fit.FitSummary(
                label=label, founders=2, F0=f_val, F=f_val, converged=True, sweeps=1, first="fwd",
                F_fwd=f_val, F_rev=None, max_frontier=1, frontier_fallbacks=0, accepted=1, max_deviation=0.0,
            ),
            weak_junctions=(),
        )

    class _FailingEngine:
        reverse = False
        speculative = False
        windows = SimpleNamespace(work=_Work())

        def bind_fits(self, cnt, _items):
            return tuple(range(cnt))

        def converge(self, panel, label, _budget, *, polish=False, ordinal=None):
            # r1 runs inside the concurrent pool (r3 is farthest and runs sequentially first).
            if np.array_equal(panel, r1):
                raise RuntimeError("polish child boom")
            return _fit(panel, -10.0, label)

        def per_sample(self, _panel, _budget):
            return np.array([-5.0, -5.0], dtype=np.float64)

    res_in = _dummy_count_pass(
        r0, r1, branch_status="same_k_tie", live_alternatives=(dict(panels=(r0, r1, r2, r3)),)
    )
    with pytest.raises(RuntimeError, match="polish child boom"):
        run._polish(_FailingEngine(), res_in, B.team(2), concurrent=True)
    assert len(aborted) >= 1


# ---------------------------------------------------------------------------
# P7-10: _block_endpoints_task held/fused fast path parity vs fallback
# ---------------------------------------------------------------------------


def test_p7_10_block_endpoints_held_fused_exact_parity():
    """_block_endpoints_task fused held() path matches step==0 locate/site_logs fallback to <1e-10."""
    syn = B.make_component(45110, founders=3, blocks=4, sites=8, samples=5, uncalled=0.15)
    ws_res = B.workspace(syn, resident=True)
    ws_str = B.workspace(syn, resident=False, capacity=3)  # capacity < 8 forces step==0 fallback in held()
    win_held = ws_res.windows.view(3)
    win_fb = ws_str.windows.private_view(3, capacity=3)
    out_held = count._block_endpoints(ws_res.leaves, ws_res.offsets, win_held)
    out_fb = count._block_endpoints(ws_str.leaves, ws_str.offsets, win_fb)
    assert len(out_held) == len(out_fb)
    for arr_h, arr_f in zip(out_held, out_fb, strict=True):
        if arr_h.dtype == np.bool_:
            assert_array_equal(arr_h, arr_f)
        else:
            assert_allclose(arr_h, arr_f, **TOL)


# ---------------------------------------------------------------------------
# P7-11: All -inf rows never produce NaN in guard, beam, or polish_cache
# ---------------------------------------------------------------------------


def test_p7_11_all_neginf_rows_no_nan():
    """Shifting all -inf rows in polish_cache, beam, and guard produces -inf, never NaN."""
    mat = np.full((2, 3, 4), -np.inf, dtype=np.float64)
    out = polish_cache._shift_rows(mat)
    assert not np.any(np.isnan(out))
    assert np.all(out == -np.inf)

    mixed = np.array([[-1.0, -2.0], [-np.inf, -np.inf]], dtype=np.float64)
    shifted = polish_cache._shift_rows(mixed)
    assert not np.any(np.isnan(shifted))
    assert_allclose(shifted[0], [0.0, -1.0], **TOL)
    assert np.all(shifted[1] == -np.inf)

    # Beam _box_unit_core with all -inf incoming tail produces no NaN.
    k = 3
    first, second = unordered_pairs(k)
    q = len(first)
    n = 2
    focal = 0
    active = np.flatnonzero((first == focal) | (second == focal))
    active_other = np.where(first[active] == focal, second[active], first[active])
    bg = np.flatnonzero((first != focal) & (second != focal))
    logs_u = np.zeros((n, 1, 6), dtype=np.float64)
    rho_u = np.full((n, 1), 0.1, dtype=np.float64)
    cols_u = np.array([[0], [1], [2]], dtype=np.int64)
    cands_u = np.array([[0], [1], [2]], dtype=np.int64)
    prefix_u = np.zeros((n, 2, len(bg)), dtype=np.float64)
    seg_u = np.zeros((n, 1, 1), dtype=np.float64)
    tail_u = np.full((n, q), -np.inf, dtype=np.float64)
    out_b = np.empty((n, q), dtype=np.float64)
    endseg_u = np.empty((0, 0), dtype=np.float64)
    beam._box_unit_core(
        logs_u, rho_u, np.int64(q), cols_u, cands_u, np.int64(focal),
        active, active_other, bg, prefix_u, seg_u, tail_u, out_b, endseg_u,
    )
    assert not np.any(np.isnan(out_b))


# ---------------------------------------------------------------------------
# P7-12: window.switch_cost(rho, 1) matches shared copying.switch_cost(rho, 1) == 0.0
# ---------------------------------------------------------------------------


def test_p7_12_switch_cost_single_founder_matches_shared():
    """window.switch_cost(rho, 1) returns 0.0 for rho > 0 (matching shared/copying.py) and inf at rho == 0."""
    for rho in (1e-6, 1e-3, 0.1, 0.5):
        assert window.switch_cost(rho, 1) == 0.0
        assert_allclose(window.switch_cost(rho, 1), shared_switch_cost(rho, 1), **TOL)
    assert math.isinf(window.switch_cost(0.0, 1))
    assert window.switch_cost(0.0, 1) > 0.0
    for k in (2, 5, 30):
        assert_allclose(window.switch_cost(0.05, k), shared_switch_cost(0.05, k), **TOL)
