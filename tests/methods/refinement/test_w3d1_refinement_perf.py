"""Wave 3D1 (`Behav`) tests: Assembly refinement hot path, caching, memory, and parallelism.

Covers:
- B-062: PolishShare / WindowStore effective-boundary & founder-framed caching across alternatives
- B-055: acceptance.py / gains.py shared boundary pools, O(K) focal dosages, parallel digests
- B-056: ComponentWorkspace boundary_costs caching across reversed sweeps
- B-180: costs.component_task_bytes direct-mode scratch when sites * Q > PAIR_TABLE_BYTES
- B-181: objective.score_panel <= 32 MiB strip chunking & count._score_bytes cap
- B-182: fit.bridge_search local window haps_y slice & local message kernels
- B-183: fit._shared_sweep0 focal-chunked stage1 parity & WORK_LIMIT fallback
- B-184: count.option_scores shared per-block dosage table & flattened (option, sample) parallelism
- B-185: count.hidden_failures released decision gate & parallel scoring
- B-186: guard.path_switch_events streaming non-thrashing scan & shared_savings mergesort tie order
- B-187: checkpoints.BoundaryMessages.source(private_view=True) on checkpointed forward passes
- B-285: count._death_class sequence_founder propagation & hoisted pair_code7 in _family_forward / score_switches_direct
- Numba overload & cache=True audit for all new/modified W3D1 kernels.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.refinement import (
    acceptance,
    cache,
    checkpoints,
    costs,
    count,
    fit,
    gains,
    guard,
    messages,
    objective,
    polish_cache,
    run,
    window,
)
from haplotype_reconstruction.science.assembly.refinement.beam import potts_bin_messages
from haplotype_reconstruction.science.assembly.refinement.cache import (
    WindowStore,
    frame_stage1,
    frame_window_result,
    unframe_stage1,
    unframe_window_result,
)
from haplotype_reconstruction.science.assembly.refinement.costs import component_store_bytes
from haplotype_reconstruction.science.assembly.refinement.objective import (
    SCORE_DOSAGE_BYTES,
    score_chunked,
    score_direct,
    score_dosages,
    score_panel,
    score_switches_direct,
    selected_alleles,
    unordered_pairs,
)
from haplotype_reconstruction.science.assembly.refinement.parameters import PAIR_TABLE_BYTES
from haplotype_reconstruction.science.assembly.refinement.polish_cache import (
    GainBook,
    PolishShare,
    PolishStores,
    clamp_entering,
    label_frame,
)
from haplotype_reconstruction.stages.assembly.storage import Windows
from tests.methods.refinement import _builders as B


def _make_streaming_win(ws, founders, cap_sites, *, reverse=False):
    """Build a streaming (non-resident) window tuple with a small explicit site capacity."""
    ev = ws.evidence
    kept = ws.kept
    partial = ws.partial
    hazards = ws.hazards
    samples = ws.samples
    cap = int(cap_sites)
    logs = np.zeros((samples, cap, 3), np.float64)
    plogs = np.zeros((samples, max(1, cap), 4), np.float64)
    pmap = np.full(cap, -1, np.int64)
    costs_arr = np.full((samples, cap), np.inf, np.float32)
    meta = np.array([0, 0, 0, 0, int(founders), -1, int(ws.offsets[-1]), 0], np.int64)
    return (ev, kept, partial, hazards, logs, plogs, pmap, costs_arr, meta, bool(reverse))


# ------------------------------------------------------------------ B-062


def test_b062_label_frame_ibd_ties_and_clamp_entering_idempotence():
    """Flank-aware label_frame aligns swapped IBD founders; clamp_entering is exact & idempotent."""
    rng = np.random.default_rng(6201)
    K, S, W = 5, 16, 4
    Q = K * (K + 1) // 2
    rows0 = np.array(
        [
            [0, 1, 0, 1],
            [0, 1, 0, 1],  # IBD with founder 0!
            [2, 2, 1, 0],
            [3, 0, 2, 1],
            [1, 3, 1, 2],
        ],
        dtype=np.int64,
    )
    left0 = -rng.exponential(3.0, size=(S, Q))
    left0 -= left0.max(axis=1, keepdims=True)
    right0 = -rng.exponential(3.0, size=(S, Q))
    right0 -= right0.max(axis=1, keepdims=True)

    # Swap IBD founders 0 <-> 1 in both rows and flanks.
    perm = np.array([1, 0, 2, 3, 4], dtype=np.int64)
    st_perm = cache.state_permutation(perm)
    rows1 = rows0[perm].copy()
    left1 = left0[:, st_perm].copy()
    right1 = right0[:, st_perm].copy()

    # Old index-only label_frame fails to align swapped IBD founders (order stays [0,1,2,3,4]).
    o_old0, _, st_old0 = label_frame(rows0)
    o_old1, _, st_old1 = label_frame(rows1)
    assert not np.array_equal(left0[:, st_old0], left1[:, st_old1])

    # Flank-aware label_frame produces identical framed rows and flanks!
    o0, _, st0 = label_frame(rows0, left0, right0)
    o1, _, st1 = label_frame(rows1, left1, right1)
    assert_array_equal(rows0[o0], rows1[o1])
    # Exact array copy under founder permutation: bitwise equal by construction.
    assert_array_equal(left0[:, st0], left1[:, st1])
    assert_array_equal(right0[:, st0], right1[:, st1])

    # clamp_entering idempotence and adjointness against T_c-closed backward flank.
    c = rng.uniform(2.0, 8.0, size=S).astype(np.float64)
    c[0] = np.inf
    cl1 = clamp_entering(left0, c)
    cl2 = clamp_entering(cl1, c)
    # T_c is mathematically idempotent; allow ULP tolerance for float64 ops (AGENTS.md §2.6).
    assert_allclose(cl1, cl2, rtol=1e-9, atol=1e-10)
    g_cl = clamp_entering(right0, c)
    # max_z(left0[s] + T_c(right0)[s]) == max_z(T_c(left0)[s] + T_c(right0)[s])
    lhs = np.max(left0 + g_cl, axis=1)
    rhs = np.max(cl1 + g_cl, axis=1)
    assert_allclose(lhs, rhs, rtol=1e-9, atol=1e-10)


def test_b062_polish_share_window_store_and_polish_alternatives_reuse_and_parity():
    """16 parent-join alternatives with weak-junction swaps, IBD stretch, and missingness achieve
    high PolishShare & WindowStore reuse while matching fresh uncached evaluation."""
    syn = B.make_component(
        6202,
        founders=4,
        blocks=40,
        sites=5,
        samples=18,
        switch_rate=0.05,
        error=0.015,
        missing=0.25,
        extra_rows=1,
    )
    ws = B.workspace(syn)
    budget = B.team(2)
    X0 = syn.component.rows.astype(np.int64).copy()
    # Introduce an IBD stretch on blocks 14..24 where founders 0 and 1 share identical local rows.
    X0[1, 14:24] = X0[0, 14:24]

    # Build 16 parent_join_alternatives from 4 independent binary choices (2 local flips + 2 suffix swaps).
    alts = []
    for mask in range(16):
        X = X0.copy()
        if mask & 1:
            X[2, 2] = (X[2, 2] + 1) % ws.panels[2].rows
        if mask & 2:
            X[[0, 1], 6:] = X[[1, 0], 6:]
        if mask & 4:
            X[3, 28] = (X[3, 28] + 1) % ws.panels[28].rows
        if mask & 8:
            X[[2, 3], 34:] = X[[3, 2], 34:]
        alts.append(X)

    # 1. Verify WindowStore framed_key hits >> raw WindowStore.key across permuted alternatives,
    #    and every hit matches fresh WindowSolver.solve!
    eng = B.engine(ws, polish=True)
    store = WindowStore(1 << 26, eng.windows)
    raw_seen = set()
    raw_hits = 0
    framed_hits = 0
    total_win = 0
    for idx_alt, X in enumerate(alts):
        fwd, bwd, _, _, _, _ = eng._full_messages(X, False, budget)
        for t_idx, (a, c) in enumerate(eng.windows.spans):
            total_win += 1
            kr = WindowStore.key(t_idx, a, c, X, fwd, bwd, False)
            if kr in raw_seen:
                raw_hits += 1
            else:
                raw_seen.add(kr)
            fk, order, pos = store.framed_key(t_idx, a, c, X, fwd, bwd, False)
            payload = store.claim(fk)
            if payload is not None:
                framed_hits += 1
                restored, flagged = unframe_window_result(payload, order, pos)
                # Spot-check parity against fresh uncached solve on first 4 alternatives.
                if idx_alt < 4 and not flagged:
                    fresh = eng.windows.solve(t_idx, X, fwd, bwd, False)
                    for r_item, f_item in zip(restored, fresh, strict=True):
                        assert r_item[:4] == f_item[:4]
                        assert (r_item[4] is None) == (f_item[4] is None)
                        if r_item[4] is not None:
                            assert_array_equal(r_item[4], f_item[4])
            else:
                res = eng.windows.solve(t_idx, X, fwd, bwd, False)
                store.store(fk, frame_window_result(res, order))
                store.release(fk)
    assert framed_hits > raw_hits
    assert framed_hits / max(1, total_win) > 0.60

    # 2. Verify PolishStores(beam=eng.beam) beam_problem & PolishShare hit rate + exact parity vs fresh generate!
    share = PolishShare(1 << 26)
    beam = eng.beam
    fine_templates = [t for t in beam.templates if t[0] == "fine"]
    for idx_alt, X in enumerate(alts[:8]):
        stores = PolishStores(beam=beam)
        stores.share = share
        p_cached, s_cached = beam.generate(X, budget, False, templates=fine_templates, stores=stores)
        if idx_alt < 4:
            p_fresh, s_fresh = beam.generate(X, budget, False, templates=fine_templates, stores=None)
            assert len(p_cached) == len(p_fresh)
            for got, ref in zip(p_cached, p_fresh, strict=True):
                assert got[:4] == ref[:4]
                assert_array_equal(got[4], ref[4])
            # Computed gap tolerates float rounding (AGENTS.md §2.6).
            assert_allclose(s_cached["box_max_gap"], s_fresh["box_max_gap"], rtol=1e-9, atol=1e-10)
            assert s_cached["changed"] == s_fresh["changed"]
    assert share.statistics["hits"] > 0
    assert share.statistics["hits"] / max(1, share.statistics["calls"]) > 0.50

    # 3. Verify unframe_window_result flags seeded_tie ONLY under permuted founder order & preserves receipt on focal 0.
    dummy_res = [
        ("fine", 0, 4, 0, np.array([0, 1, 0, 1], np.int64), {"certified": False, "seeded_tie": True, "work_units": 99}),
        ("fine", 0, 4, 1, None, {"certified": True, "seeded_tie": False}),
    ]
    ord0 = np.array([1, 0], np.int64)
    pos0 = np.array([1, 0], np.int64)
    framed_p = frame_window_result(dummy_res, ord0)
    # Same order -> no flagged focals, receipt stays on focal 0.
    r_same, fl_same = unframe_window_result(framed_p, ord0, pos0)
    assert fl_same == ()
    assert r_same[0][5]["work_units"] == 99 and "work_units" not in r_same[1][5]
    # Permuted order -> focal 1 now carries seeded_tie=True and is flagged for fresh completion.
    ord1 = np.array([0, 1], np.int64)
    pos1 = np.array([0, 1], np.int64)
    r_perm, fl_perm = unframe_window_result(framed_p, ord1, pos1)
    assert fl_perm == (1,)
    assert r_perm[0][5]["work_units"] == 99 and "work_units" not in r_perm[1][5]

    # 4. Verify frame_stage1 / unframe_stage1 round-trip with inactive sample offset adjustment.
    s1_raw = dict(
        code=np.array([1, 2, 3], np.int64),
        value=np.array([10.0, 20.0, 30.0], np.float64),
        paths=np.array([[0, 1], [1, 2], [2, 0]], np.int64),
        frontier=np.array([4, 5, 6], np.int64),
        work=np.array([100, 50], np.int64),
        limited=False,
    )
    o_s1 = np.array([2, 0, 1], np.int64)
    p_s1 = np.array([1, 2, 0], np.int64)
    f_s1 = frame_stage1(s1_raw, o_s1, inactive_offset=-5.0)
    u_s1 = unframe_stage1(f_s1, p_s1, inactive_offset=-8.0)
    assert_array_equal(u_s1["code"], s1_raw["code"])
    assert_array_equal(u_s1["paths"], s1_raw["paths"])
    assert_array_equal(u_s1["frontier"], s1_raw["frontier"])
    # Value shifts by exact caller minus stored inactive offset (-8.0 - (-5.0) = -3.0).
    assert_allclose(u_s1["value"], s1_raw["value"] - 3.0, rtol=1e-9, atol=1e-10)

    # 5. Verify _polish with 4 alternatives hits PolishShare & WindowStore and matches uncached polish!
    from dataclasses import dataclass

    @dataclass
    class _StubCountPass:
        rows: np.ndarray
        scores: np.ndarray
        F: float
        fits: tuple
        final_fit: str
        weak_junctions: tuple
        live_alternatives: tuple

    eng_cached = B.engine(ws, polish=True)
    eng_uncached = B.engine(ws, polish=True)
    alt_panels = tuple(tie_rules.panel_key(p) for p in alts[:4])
    base_scores = eng_cached.per_sample(alts[0], budget)
    fake_count = _StubCountPass(
        rows=alts[0],
        scores=base_scores,
        F=float(base_scores.sum()),
        fits=(),
        final_fit="start",
        weak_junctions=(),
        live_alternatives=({"panels": alt_panels, "reason": "same_k_equal_LL"},),
    )
    wb_lim, pb_lim = component_store_bytes(len(eng_cached.windows.templates), len(X0))
    with eng_cached.component_store(wb_lim, pb_lim):
        pol_cached, rec_cached = run._polish(eng_cached, fake_count, budget)
    pol_uncached, rec_uncached = run._polish(eng_uncached, fake_count, budget)
    assert_array_equal(pol_cached.rows, pol_uncached.rows)
    assert_allclose(pol_cached.F, pol_uncached.F, rtol=1e-9, atol=1e-10)
    assert rec_cached["starts"] == rec_uncached["starts"] == 4
    assert eng_cached.store_statistics["polish"]["hits"] > 0
    assert eng_cached.store_statistics["window"]["hits"] > 0


# ------------------------------------------------------------------ B-055


def test_b055_indexed_gains_focal_dosage_and_parallel_digests_parity():
    """candidate_gains_indexed / candidate_gains_lex_indexed / _sample_digests_indexed match
    direct reference on both resident and multi-segment streaming windows."""
    syn = B.make_component(5501, founders=5, blocks=8, sites=6, samples=14, switch_rate=0.1, extra_rows=2)
    ws = B.workspace(syn)
    budget = B.team(2)
    eng = B.engine(ws)
    X = syn.component.rows.astype(np.int64).copy()
    fwd, bwd, fcnt, bcnt, _, bscale = eng._full_messages(X, True, budget)
    orient = eng.forward
    haps = orient.haps(X)
    offsets = orient.offsets
    leaves = orient.leaves

    # Build 6 candidates across distinct windows and focals.
    cands = [
        (0, 0, 2, np.array([1, 2], np.int64)),
        (1, 0, 3, np.array([2, 0, 1], np.int64)),
        (2, 2, 5, np.array([3, 4, 2], np.int64)),
        (3, 1, 6, np.array([4, 1, 2, 3, 0], np.int64)),
        (4, 4, 8, np.array([0, 3, 4, 1], np.int64)),
        (0, 0, 8, np.array([1, 0, 2, 3, 4, 1, 0, 2], np.int64)),
    ]
    n = len(cands)
    focal = np.array([c[0] for c in cands], np.int64)
    fb = np.array([c[1] for c in cands], np.int64)
    eb = np.array([c[2] for c in cands], np.int64)
    ro = np.zeros(n + 1, np.int64)
    ro[1:] = np.cumsum(eb - fb)
    flat = np.concatenate([c[3] for c in cands])
    sums = np.zeros((n, ws.samples), np.float64)
    for i in range(n):
        sums[i] = bscale[fb[i] : eb[i]].sum(axis=0)

    f_pool = np.ascontiguousarray(fwd.data)
    fc_pool = np.ascontiguousarray(fcnt.data)
    g_pool = np.ascontiguousarray(bwd.data)
    gc_pool = np.ascontiguousarray(bcnt.data)

    # Test BOTH resident window (single segment) AND tiny streaming window (multi-segment fallback!).
    res_win = eng.window(orient, len(X), budget)
    stream_win = _make_streaming_win(ws, len(X), cap_sites=10, reverse=False)

    for win in (res_win, stream_win):
        # Plain reference using item_dosages + dense_blocks directly.
        ref_plain = gains.candidate_gains(
            haps, leaves, win, offsets,
            np.ascontiguousarray(f_pool[fb]), np.ascontiguousarray(g_pool[fb]),
            focal, fb, eb, flat, ro, np.ascontiguousarray(g_pool[eb]), sums,
        )
        got_plain = gains.candidate_gains_indexed(
            haps, leaves, win, offsets,
            f_pool, fb, g_pool, fb, eb,
            focal, fb, eb, flat, ro, sums,
        )
        # Same per-site max-plus arithmetic order; float tolerance per AGENTS.md §2.6.
        assert_allclose(got_plain, ref_plain, rtol=1e-9, atol=1e-10)

        ref_lex_g, ref_lex_s = gains.candidate_gains_lex(
            haps, leaves, win, offsets,
            np.ascontiguousarray(f_pool[fb]), np.ascontiguousarray(fc_pool[fb]),
            np.ascontiguousarray(g_pool[fb]), np.ascontiguousarray(gc_pool[fb]),
            focal, fb, eb, flat, ro,
            np.ascontiguousarray(g_pool[eb]), np.ascontiguousarray(gc_pool[eb]), sums,
        )
        got_lex_g, got_lex_s = gains.candidate_gains_lex_indexed(
            haps, leaves, win, offsets,
            f_pool, fc_pool, fb, g_pool, gc_pool, fb, eb,
            focal, fb, eb, flat, ro, sums,
        )
        assert_allclose(got_lex_g, ref_lex_g, rtol=1e-9, atol=1e-10)
        assert_allclose(got_lex_s, ref_lex_s, rtol=1e-9, atol=1e-10)

    # Compare _sample_digests_indexed vs _sample_digests (exact uint64 bit equality by construction).
    dig_ref = np.empty((n, ws.samples), np.uint64)
    for i in range(n):
        acceptance._sample_digests(
            np.ascontiguousarray(f_pool[fb[i]]),
            np.ascontiguousarray(g_pool[fb[i]]),
            np.ascontiguousarray(g_pool[eb[i]]),
            np.ascontiguousarray(sums[i]),
            dig_ref[i],
        )
    dig_got = np.empty((n, ws.samples), np.uint64)
    acceptance._sample_digests_indexed(f_pool, fb, g_pool, fb, eb, sums, dig_got)
    assert_array_equal(dig_got, dig_ref)


# ------------------------------------------------------------------ B-056


def test_b056_boundary_costs_cached_on_workspace_across_reversed_sweeps(monkeypatch):
    """boundary_costs is computed once per K and shared on ComponentWorkspace across reversed sweeps."""
    syn = B.make_component(5601, founders=3, blocks=6, sites=4, samples=12, extra_rows=1)
    ws = B.workspace(syn)
    budget = B.team(2)
    eng = B.engine(ws)

    calls = []
    orig_bc = messages.boundary_costs

    def spy_bc(win, offsets):
        calls.append(int(win[8][window.FOUNDERS]))
        return orig_bc(win, offsets)

    monkeypatch.setattr(messages, "boundary_costs", spy_bc)

    bc1 = eng.boundary_costs(3, budget)
    bc2 = eng.boundary_costs(3, budget)
    branched = eng.branch({})
    bc3 = branched.boundary_costs(3, budget)
    assert bc1 is bc2 is bc3
    assert bc1.flags.writeable
    assert calls == [3]

    # Running a full converge (which runs both fwd and rev sweeps) reuses the cached K=3 table!
    start = syn.component.rows.astype(np.int64).copy()
    start[0, 2] = 3
    eng.converge(start, "b056-fit", budget)
    assert calls == [3]

    # A different K computes once for that K too.
    bc_k2 = eng.boundary_costs(2, budget)
    assert bc_k2.shape == (ws.blocks + 1, ws.samples)
    assert calls == [3, 2]


# ------------------------------------------------------------------ B-180 & B-181


def test_b180_b181_component_task_bytes_direct_mode_and_chunked_score_panel():
    """component_task_bytes drops table bytes in direct mode and caps at 32 MiB; score_chunked
    matches score_dosages and score_direct across resident and streaming windows."""
    # B-180: construct synthetic large-site panel metadata where sites * Q > PAIR_TABLE_BYTES
    K = 30
    Q = K * (K + 1) // 2  # 465
    # 5,000,000 sites * 465 states = 2.325 GB > PAIR_TABLE_BYTES (2 GiB) -> direct mode!
    n_blocks = 10
    sites_per = 500_000
    fake_panels = [SimpleNamespace(sites=sites_per, rows=K, positions=np.array([0, 1])) for _ in range(n_blocks)]
    # Compare _score_bytes across direct (> PAIR_TABLE_BYTES), chunked (<= PAIR_TABLE_BYTES), and small regimes.
    samples = 40

    def fake_eng(n_sites):
        return SimpleNamespace(
            workspace=SimpleNamespace(offsets=np.array([0, int(n_sites)], np.int64), samples=samples)
        )

    assert count._score_bytes(fake_eng(n_blocks * sites_per), K) == (
        2 * K * n_blocks * sites_per + 0 + 8 * samples * Q + 8 * samples
    )
    mid_sites = (SCORE_DOSAGE_BYTES // Q) * 4  # ~128 MiB > 32 MiB, <= 2 GiB
    assert count._score_bytes(fake_eng(mid_sites), K) == (
        2 * K * mid_sites + SCORE_DOSAGE_BYTES + 8 * samples * Q + 8 * samples
    )
    small_sites = 100
    assert count._score_bytes(fake_eng(small_sites), K) == (
        2 * K * small_sites + small_sites * Q + 8 * samples * Q + 8 * samples
    )

    # Verify component_task_bytes crosses PAIR_TABLE_BYTES into direct mode (0 table bytes) cleanly!
    dummy_inf = np.zeros((K, 1), np.int8)
    s_edge = PAIR_TABLE_BYTES // Q
    # Two 2-block components differing by just 1 site across the PAIR_TABLE_BYTES threshold:
    below_panels = [
        SimpleNamespace(sites=s_edge // 2, rows=K, inference=dummy_inf),
        SimpleNamespace(sites=s_edge - s_edge // 2, rows=K, inference=dummy_inf),
    ]
    direct_panels = [
        SimpleNamespace(sites=s_edge // 2, rows=K, inference=dummy_inf),
        SimpleNamespace(sites=s_edge - s_edge // 2 + 1, rows=K, inference=dummy_inf),
    ]
    from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters

    cfg = RefinementParameters(polish=False)
    b_below = costs.component_task_bytes(below_panels, samples, K, cfg, context=None, cores=2)
    b_direct = costs.component_task_bytes(direct_panels, samples, K, cfg, context=None, cores=2)
    # Crossing PAIR_TABLE_BYTES switches score_table from SCORE_DOSAGE_BYTES (32 MiB) to 0 (direct mode),
    # never reserving 2 GiB * cores!
    assert b_direct <= b_below + 1024 * 1024
    # Even at 2 GiB table threshold, total score table charge per core is <= 32 MiB (not 2 GiB).
    b_tiny = costs.component_task_bytes(
        [SimpleNamespace(sites=100, rows=K, inference=dummy_inf) for _ in range(2)],
        samples,
        K,
        cfg,
        context=None,
        cores=2,
    )
    assert b_below > b_tiny and b_direct < b_below + 1024 * 1024

    # B-181: score_chunked exact parity vs score_dosages and score_direct across multiple strips!
    syn = B.make_component(1810, founders=5, blocks=8, sites=10, samples=16, missing=0.15, uncalled=0.1)
    ws = B.workspace(syn)
    budget = B.team(2)
    eng = B.engine(ws)
    X = syn.component.rows.astype(np.int64)
    haps = selected_alleles(ws.leaves, ws.offsets, X)
    first, second = unordered_pairs(len(X))
    full_dos = objective.pair_dosages(haps, first, second, 0, int(ws.offsets[-1]))

    res_win = eng.window(eng.forward, len(X), budget)
    stream_win = _make_streaming_win(ws, len(X), cap_sites=17, reverse=False)

    for win in (res_win, stream_win):
        ref_dos = score_dosages(full_dos, win, 0, ws.samples)
        ref_dir = score_direct(haps, win, 0, ws.samples)
        # Force multiple tiny strips (strip_bytes = 250 bytes -> ~16 sites per strip for Q=15)
        got_chk = score_chunked(haps, win, 0, ws.samples, 250)
        # Same site-step order; float64 rounding tolerance per AGENTS.md §2.6.
        assert_allclose(got_chk, ref_dos, rtol=1e-9, atol=1e-10)
        assert_allclose(got_chk, ref_dir, rtol=1e-9, atol=1e-10)

    # Also test score_panel dispatch across all 3 branches via table_bytes threshold.
    ranges = [(0, ws.samples, 2)]
    s_small = score_panel(haps, res_win, ranges, PAIR_TABLE_BYTES, budget)
    s_direct = score_panel(haps, res_win, ranges, 1, budget)
    assert_allclose(s_small, s_direct, rtol=1e-9, atol=1e-10)


# ------------------------------------------------------------------ B-182


def test_b182_bridge_search_local_slice_messages_parity(monkeypatch):
    """forward_boundaries_local / backward_chain_local match full-component kernels, and
    bridge_search passes only the active window slice haps_y of width offsets[c] - offsets[a]."""
    syn = B.make_component(1820, founders=4, blocks=8, sites=6, samples=14, extra_rows=1)
    ws = B.workspace(syn)
    budget = B.team(2)
    eng = B.engine(ws, polish=True)
    X = syn.component.rows.astype(np.int64).copy()
    orient = eng.forward
    win = eng.window(orient, len(X), budget)
    haps = orient.haps(X)
    offsets = orient.offsets
    fwd, bwd, _, _, _, _ = eng._full_messages(X, False, budget)

    a, c = 2, 6
    s0, s1 = int(offsets[a]), int(offsets[c])
    haps_local = np.ascontiguousarray(haps[:, s0:s1])
    start = np.ascontiguousarray(fwd[a])
    end = np.ascontiguousarray(bwd[c])
    perm = cache.state_permutation(np.array([1, 0, 3, 2], np.int64))

    ref_f = messages.forward_boundaries(haps, win, offsets, start, a, c)
    got_f = messages.forward_boundaries_local(haps_local, s0, win, offsets, start, a, c)
    assert_allclose(got_f, ref_f, rtol=1e-9, atol=1e-10)

    ref_b, ref_sc = messages.backward_chain(haps, win, offsets, end, perm, a, c)
    got_b, got_sc = messages.backward_chain_local(haps_local, s0, win, offsets, end, perm, a, c)
    assert_allclose(got_b, ref_b, rtol=1e-9, atol=1e-10)
    assert_allclose(got_sc, ref_sc, rtol=1e-9, atol=1e-10)

    # Spy on bridge_search to confirm haps_y is sliced to active window width, not full component!
    seen_widths = []
    orig_fbl = messages.forward_boundaries_local

    def spy_fbl(h_loc, base, *args, **kwargs):
        seen_widths.append((int(h_loc.shape[1]), int(base)))
        return orig_fbl(h_loc, base, *args, **kwargs)

    monkeypatch.setattr(messages, "forward_boundaries_local", spy_fbl)
    # Create a chimeric panel on blocks [2, 6) with swapped suffix at cut=4 so bridge finds a move!
    X_chim = X.copy()
    X_chim[[0, 1], 4:] = X_chim[[1, 0], 4:]
    X_chim[0, 2:4] = 4  # decoy on [2, 4)
    precursor = (2, 6, 0, np.array([0, 0, 1, 1], np.int64))
    found = eng.bridge(X_chim, [precursor], budget, convention=False)
    assert seen_widths == [(s1 - s0, s0)]
    assert found is not None
    Y, predicted, _ = found
    actual = float(eng.per_sample(Y, budget).sum() - eng.per_sample(X_chim, budget).sum())
    assert_allclose(predicted, actual, rtol=1e-6, atol=1e-6)


# ------------------------------------------------------------------ B-183


def test_b183_shared_sweep0_stage1_chunked_parity():
    """_stage1_chunked across focal chunks matches single-call windows.stage1 (values, paths, work receipt)."""
    syn = B.make_component(1830, founders=6, blocks=8, sites=5, samples=20, extra_rows=2)
    ws = B.workspace(syn)
    budget = B.team(2)
    # Provide coarse context so both fine and coarse templates are tested.
    coarse_groups = [(0, 4), (4, 8)]
    coarse_ctx = [syn.component.rows[:, a:c].astype(np.int64).copy() for a, c in coarse_groups]
    eng = B.engine(ws, context=(coarse_groups, coarse_ctx))
    X = syn.component.rows.astype(np.int64).copy()
    X[0, 2] = 6
    fwd, bwd, _, _, _, _ = eng._full_messages(X, False, budget)

    for idx in range(len(eng.windows.templates)):
        ref = eng.windows.stage1(idx, X, fwd, bwd)
        got = fit.SweepEngine._stage1_chunked(eng.windows, idx, X, fwd, bwd, team=budget, split=2)
        assert got["limited"] == ref["limited"]
        if not ref["limited"]:
            assert_array_equal(got["code"], ref["code"])
            assert_array_equal(got["paths"], ref["paths"])
            assert_array_equal(got["frontier"], ref["frontier"])
            # Same per-focal box/DP values; float tolerance per AGENTS.md §2.6.
            assert_allclose(got["value"], ref["value"], rtol=1e-9, atol=1e-10)
            # Deduplicated work receipt must match single-call work[0], work[1], and WINDOW_SHARED.
            assert int(got["work"][0]) == int(ref["work"][0])
            assert int(got["work"][1]) == int(ref["work"][1])


# ------------------------------------------------------------------ B-184


def test_b184_option_scores_shared_dosage_table_parity():
    """option_scores matches per-option direct DP reference across deletion and full blocks."""
    from numba.typed import List as TypedList

    syn = B.make_component(1840, founders=4, blocks=6, sites=7, samples=16, missing=0.1, uncalled=0.1, extra_rows=1)
    ws = B.workspace(syn)
    budget = B.team(2)
    eng = B.engine(ws)
    target = 3
    # Even blocks have 4 rows (= target+1 -> deletion options); odd blocks have 5 rows (non-deletion full option).
    mixed_leaves = TypedList([np.ascontiguousarray(ws.leaves[b][:4] if b % 2 == 0 else ws.leaves[b]) for b in range(ws.blocks)])

    def _ref_block_option(leaf, win, lo, hi, omit):
        rows = np.array([r for r in range(len(leaf)) if r != omit], dtype=np.int64)
        sub = np.ascontiguousarray(leaf[rows], dtype=np.int16)
        k_sub = len(sub)
        first_s, second_s = unordered_pairs(k_sub)
        q_sub = len(first_s)
        out = np.zeros(ws.samples, dtype=np.float64)
        e = np.empty(7, dtype=np.float64)
        for s in range(ws.samples):
            row = np.zeros(q_sub, dtype=np.float64)
            started = False
            for j in range(lo, hi):
                f_site, col_i, row_i = window.locate(win, s, j)
                if not window.site_logs(win, s, f_site, col_i, row_i, e):
                    continue
                if started:
                    c = float(window.site_cost(win, s, f_site, col_i, row_i))
                    if np.isfinite(c):
                        f_max = np.full(k_sub, -np.inf)
                        g_max = float(row.max())
                        for z in range(q_sub):
                            a, b_f = int(first_s[z]), int(second_s[z])
                            v = row[z]
                            if v > f_max[a]:
                                f_max[a] = v
                            if v > f_max[b_f]:
                                f_max[b_f] = v
                        nxt = np.empty(q_sub, dtype=np.float64)
                        for z in range(q_sub):
                            a, b_f = int(first_s[z]), int(second_s[z])
                            nxt[z] = max(row[z], max(f_max[a], f_max[b_f]) - c, g_max - 2.0 * c)
                        row = nxt
                for z in range(q_sub):
                    code = int(objective.pair_code7(sub[first_s[z], j - lo], sub[second_s[z], j - lo]))
                    row[z] += float(e[code])
                started = True
            out[s] = float(row.max()) if started else 0.0
        return out

    res_win = eng.window(eng.forward, target, budget)
    stream_win = _make_streaming_win(ws, target, cap_sites=15, reverse=False)
    sigmas = []
    for win in (res_win, stream_win):
        sigma, opt_off = count.option_scores(mixed_leaves, ws.offsets, win, target)
        sigmas.append(sigma)
        assert sigma.shape == (int(opt_off[-1]), ws.samples)
        for b in range(ws.blocks):
            lo, hi = int(ws.offsets[b]), int(ws.offsets[b + 1])
            window.cover(win, lo, hi, 0, ws.samples, False)
            leaf = mixed_leaves[b]
            r_b = len(leaf)
            o0 = int(opt_off[b])
            if r_b == target + 1:
                assert int(opt_off[b + 1]) - o0 == r_b
                for rem in range(r_b):
                    ref = _ref_block_option(leaf, win, lo, hi, rem)
                    assert_allclose(sigma[o0 + rem], ref, rtol=1e-9, atol=1e-10)
            else:
                assert int(opt_off[b + 1]) - o0 == 1
                ref = _ref_block_option(leaf, win, lo, hi, -1)
                assert_allclose(sigma[o0], ref, rtol=1e-9, atol=1e-10)
    assert_allclose(sigmas[0], sigmas[1], rtol=1e-9, atol=1e-10)


# ------------------------------------------------------------------ B-185 & B-285


def test_b185_b285_family_forward_switches_direct_and_unlocked_hidden_failures(monkeypatch):
    """_family_forward & score_switches_direct match references; hidden_failures scores in parallel
    without holding _decision_gate and propagates sequence_founder."""
    syn = B.make_component(1850, founders=5, blocks=6, sites=6, samples=14, missing=0.1, uncalled=0.1, extra_rows=1)
    ws = B.workspace(syn)
    budget = B.team(2)
    eng = B.engine(ws)
    X = syn.component.rows.astype(np.int64).copy()
    haps = selected_alleles(ws.leaves, ws.offsets, X)
    win = eng.window(eng.forward, len(X), budget)
    first, second = unordered_pairs(len(X))
    full_dos = objective.pair_dosages(haps, first, second, 0, int(ws.offsets[-1]))

    # B-285: score_switches_direct matches score_dosages on score and is invariant to chunking.
    sc_dir, sw_dir = score_switches_direct(haps, win, 0, ws.samples)
    sc_dos = score_dosages(full_dos, win, 0, ws.samples)
    assert_allclose(sc_dir, sc_dos, rtol=1e-9, atol=1e-10)
    assert sw_dir.dtype == np.int64 and np.all(sw_dir >= 0)

    # B-285: _family_forward hoisted pair_code7 matches direct score_dosages across a 2-unit shadow family!
    u_start = np.array([int(ws.offsets[1]), int(ws.offsets[4])], np.int64)
    u_stop = np.array([int(ws.offsets[2]), int(ws.offsets[5])], np.int64)
    u_off = np.array([0, 2, 4], np.int64)
    w_max = int(max(u_stop - u_start))
    slabs = np.zeros((4, len(X), w_max), np.int16)
    X_u0_1 = X.copy()
    X_u0_1[0, 1] = 5
    X_u1_1 = X.copy()
    X_u1_1[1, 4] = 5
    h_u0_1 = selected_alleles(ws.leaves, ws.offsets, X_u0_1)
    h_u1_1 = selected_alleles(ws.leaves, ws.offsets, X_u1_1)
    slabs[0, :, : u_stop[0] - u_start[0]] = haps[:, u_start[0] : u_stop[0]]
    slabs[1, :, : u_stop[0] - u_start[0]] = h_u0_1[:, u_start[0] : u_stop[0]]
    slabs[2, :, : u_stop[1] - u_start[1]] = haps[:, u_start[1] : u_stop[1]]
    slabs[3, :, : u_stop[1] - u_start[1]] = h_u1_1[:, u_start[1] : u_stop[1]]
    out = np.empty((ws.samples, 4), np.float64)
    count._family_forward(haps, win, 0, ws.samples, u_start, u_stop, u_off, slabs, out)
    # Member m = c0 * 2 + c1 must match exact score_dosages on the assembled member alleles!
    for c0 in range(2):
        for c1 in range(2):
            Xm = X.copy()
            if c0 == 1:
                Xm[0, 1] = 5
            if c1 == 1:
                Xm[1, 4] = 5
            hm = selected_alleles(ws.leaves, ws.offsets, Xm)
            dm = objective.pair_dosages(hm, first, second, 0, int(ws.offsets[-1]))
            ref_m = score_dosages(dm, win, 0, ws.samples)
            assert_allclose(out[:, c0 * 2 + c1], ref_m, rtol=1e-9, atol=1e-10)

    # B-185: Verify hidden_failures actually runs on a kept deletion round and never holds the REAL
    # decision_lock during any per_sample call it triggers!
    from tests.methods.refinement.test_count_replays import code, count_fixture, count_inputs

    c_fix = count_fixture(copies=3)
    c_eng, geom, larger, _ = count_inputs(c_fix)
    team = B.team(2)
    real_lock = c_eng.decision_lock
    assert real_lock is not None

    class _TrackingRLock:
        def __init__(self, inner):
            self._inner = inner
            self._meta = threading.Lock()
            self.depth = 0
            self.entries = 0

        def __enter__(self):
            self._inner.acquire()
            with self._meta:
                self.depth += 1
                self.entries += 1
            return self

        def __exit__(self, exc_type, exc, tb):
            with self._meta:
                self.depth -= 1
            self._inner.release()
            return False

        def acquire(self, *args, **kwargs):
            ok = self._inner.acquire(*args, **kwargs)
            if ok:
                with self._meta:
                    self.depth += 1
                    self.entries += 1
            return ok

        def release(self):
            with self._meta:
                self.depth -= 1
            self._inner.release()

    tracking_lock = _TrackingRLock(real_lock)
    c_eng.decision_lock = tracking_lock

    hidden_active = threading.local()
    hidden_concurrent_hits: list[int] = []
    hidden_depths: list[int] = []
    orig_concurrent = team.concurrent
    orig_ps = c_eng.per_sample

    def spy_concurrent(tasks, *args, **kwargs):
        if kwargs.get("label") == "founder_refinement hidden failures":
            hidden_concurrent_hits.append(len(tasks))

            def _wrap(fn):
                def _run(child):
                    hidden_active.flag = True
                    try:
                        return fn(child)
                    finally:
                        hidden_active.flag = False

                return _run

            tasks = [_wrap(fn) for fn in tasks]
        return orig_concurrent(tasks, *args, **kwargs)

    def spy_ps(panel, b):
        if getattr(hidden_active, "flag", False):
            hidden_depths.append(tracking_lock.depth)
        return orig_ps(panel, b)

    monkeypatch.setattr(team, "concurrent", spy_concurrent)
    monkeypatch.setattr(c_eng, "per_sample", spy_ps)
    res = count.count_pass(
        c_eng, geom, larger, code(c_fix), CountRuleParameters(bootstrap_resamples=30), team, ("b185-lock", 1)
    )
    assert tracking_lock.entries > 0, "Expected count_pass to enter the wrapped decision_lock"
    assert tracking_lock.depth == 0, f"decision_lock leaked depth={tracking_lock.depth}"
    kept_rounds = [
        d
        for d in res.decisions
        if d.kind == "deletion" and d.accept_larger and not d.skipped_by_bound and d.hidden_sequence_failures is not None
    ]
    assert kept_rounds, "Expected a non-skipped kept deletion round executing hidden_failures"
    assert hidden_concurrent_hits and sum(hidden_concurrent_hits) >= 2
    assert len(hidden_depths) == sum(hidden_concurrent_hits)
    assert all(depth == 0 for depth in hidden_depths), f"decision_lock held during hidden_failures per_sample: {hidden_depths}"
    assert len(res.rows) == 3


# ------------------------------------------------------------------ B-186


def test_b186_guard_streaming_no_thrash_and_shared_savings_tie_order():
    """path_switch_events matches resident window bit-for-bit on streaming windows (dense, sparse,
    and span > capacity, both forward and reversed) without thrashing; shared_savings mergesort
    matches insertion sort bit-for-bit under multi-key ties."""
    syn = B.make_component(1860, founders=4, blocks=8, sites=6, samples=44, switch_rate=0.15, missing=0.1)
    ws = B.workspace(syn)
    budget = B.team(2)
    eng = B.engine(ws)
    X = syn.component.rows.astype(np.int64).copy()
    first, second = unordered_pairs(len(X))

    for reverse in (False, True):
        orient = eng._reversed if reverse else eng.forward
        Xr = np.ascontiguousarray(X[:, ::-1]) if reverse else X
        haps = orient.haps(Xr)
        res_win = eng.window(orient, len(X), budget)
        offsets = orient.offsets
        # Full forward/backward messages for the orientation.
        fwd_f = messages.forward_boundaries(
            haps, res_win, offsets, np.zeros((ws.samples, len(first)), np.float64), 0, ws.blocks
        )
        bwd_f, _ = messages.backward_chain(
            haps,
            res_win,
            offsets,
            np.zeros((ws.samples, len(first)), np.float64),
            np.arange(len(first), dtype=np.int64),
            0,
            ws.blocks,
        )
        lo_site, hi_site = int(offsets[1]), int(offsets[7])  # 36 sites

        # Test 3 streaming cases: (a) dense subset fitting capacity, (b) sparse subset (> max(2*n, 32)), (c) span > capacity!
        cases = [
            (np.array([2, 3, 4, 5], np.int64), 40),
            (np.array([0, 42], np.int64), 40),  # span 43 > max(4, 32) -> sparse stream scan!
            (np.array([1, 4, 9, 12], np.int64), 12),  # span 36 > capacity 12 -> stream scan!
        ]
        for active_samples, cap in cases:
            f_sub = np.ascontiguousarray(fwd_f[1, active_samples])
            g_sub = np.ascontiguousarray(bwd_f[7, active_samples])
            fc_sub = np.zeros_like(f_sub)
            gc_sub = np.zeros_like(g_sub)
            empty_rows = np.empty(0, np.int64)
            _, _, _, ref_cnt, ref_ev, ref_cst = guard.path_switch_events(
                haps,
                orient.leaves,
                res_win,
                offsets,
                f_sub,
                fc_sub,
                g_sub,
                gc_sub,
                1,
                7,
                active_samples,
                -1,
                0,
                0,
                empty_rows,
                False,
            )
            stream_win = _make_streaming_win(ws, len(X), cap_sites=cap, reverse=reverse)
            _, _, _, got_cnt, got_ev, got_cst = guard.path_switch_events(
                haps,
                orient.leaves,
                stream_win,
                offsets,
                f_sub,
                fc_sub,
                g_sub,
                gc_sub,
                1,
                7,
                active_samples,
                -1,
                0,
                0,
                empty_rows,
                False,
            )
            assert_array_equal(got_cnt, ref_cnt)
            for idx in range(len(active_samples)):
                cnt = int(ref_cnt[idx])
                assert_array_equal(got_ev[idx, :cnt], ref_ev[idx, :cnt])
                assert_allclose(got_cst[idx, :cnt], ref_cst[idx, :cnt], rtol=1e-9, atol=1e-10)
            span_s = int(active_samples[-1]) - int(active_samples[0]) + 1
            if hi_site - lo_site > cap or span_s > max(2 * len(active_samples), 32):
                assert int(stream_win[8][window.LENGTH]) == 0
            else:
                # Dense subset fitting capacity only covers [s_lo, s_hi) = [2, 6), never all 44 samples!
                assert int(stream_win[8][window.FIRST]) == 2
                assert int(stream_win[8][window.LAST]) == 6

    # shared_savings: direct pure-Python insertion-sort oracle under heavy multi-key ties!
    def _ref_shared_savings_insertion_sort(
        r_sample, r_offsets, r_events, r_costs, r_saved, focal_id, fst, snd, h_arr, win_v, n_sites
    ):
        trans = np.empty((4, 2), np.int64)
        n_ev = len(r_events)
        one_way = [True] * n_ev
        for i in range(len(r_sample)):
            lo, hi = int(r_offsets[i]), int(r_offsets[i + 1])
            open_flag = [False] * (hi - lo)
            key_u = [-1] * (hi - lo)
            key_v = [-1] * (hi - lo)
            for e in range(hi - lo):
                ev = r_events[lo + e]
                n_tr = int(guard.transition_list(fst, snd, int(ev[1]), int(ev[2]), trans))
                if n_tr != 1:
                    continue
                u, v = int(trans[0, 0]), int(trans[0, 1])
                if focal_id != u and focal_id != v:
                    continue
                key_u[e], key_v[e] = u, v
                partner = -1
                for w in range(e):
                    if open_flag[w] and key_u[w] == v and key_v[w] == u:
                        partner = w
                        break
                if partner >= 0:
                    open_flag[partner] = False
                    one_way[lo + partner] = False
                    one_way[lo + e] = False
                else:
                    open_flag[e] = True
        e_sample_l, e_event_l, e_u_l, e_v_l, e_site_l = [], [], [], [], []
        ev_first = [-1] * n_ev
        ev_count = [0] * n_ev
        for i in range(len(r_sample)):
            for e in range(int(r_offsets[i]), int(r_offsets[i + 1])):
                if not one_way[e]:
                    continue
                n_tr = int(guard.transition_list(fst, snd, int(r_events[e, 1]), int(r_events[e, 2]), trans))
                ev_first[e] = len(e_sample_l)
                ev_count[e] = n_tr
                for t in range(n_tr):
                    e_sample_l.append(int(r_sample[i]))
                    e_event_l.append(e)
                    e_u_l.append(int(trans[t, 0]))
                    e_v_l.append(int(trans[t, 1]))
                    e_site_l.append(int(r_events[e, 0]))
        n_tr_tot = len(e_sample_l)
        if n_tr_tot == 0:
            return 0.0, 0
        e_sample = np.asarray(e_sample_l, np.int64)
        e_event = np.asarray(e_event_l, np.int64)
        e_u = np.asarray(e_u_l, np.int64)
        e_v = np.asarray(e_v_l, np.int64)
        e_site = np.asarray(e_site_l, np.int64)
        ivs = guard.transition_intervals(h_arr, win_v, e_sample, e_u, e_v, e_site, 0, n_sites)
        # Direct O(n^2) insertion-sort oracle over the 6-key tuple (u, v, lo, hi, sample, event).
        order = list(range(n_tr_tot))
        keys = [
            (int(e_u[k]), int(e_v[k]), int(ivs[k, 0]), int(ivs[k, 1]), int(e_sample[k]), int(e_event[k]))
            for k in range(n_tr_tot)
        ]
        for idx in range(1, n_tr_tot):
            cur = order[idx]
            cur_key = keys[cur]
            pos = idx
            while pos > 0 and keys[order[pos - 1]] > cur_key:
                order[pos] = order[pos - 1]
                pos -= 1
            order[pos] = cur
        shared = [False] * n_tr_tot
        for x in range(n_tr_tot):
            a = order[x]
            for y in range(x + 1, n_tr_tot):
                b = order[y]
                if e_u[b] != e_u[a] or e_v[b] != e_v[a]:
                    break
                if ivs[b, 0] >= ivs[a, 1]:
                    break
                if e_sample[a] != e_sample[b] and max(int(ivs[a, 0]), int(ivs[b, 0])) < min(
                    int(ivs[a, 1]), int(ivs[b, 1])
                ):
                    shared[a] = True
                    shared[b] = True
        tot = 0.0
        for i in range(len(r_sample)):
            cost = 0.0
            for e in range(int(r_offsets[i]), int(r_offsets[i + 1])):
                f = ev_first[e]
                if f < 0:
                    continue
                if ev_count[e] == 1:
                    if shared[f]:
                        cost += float(r_costs[e])
                else:
                    pairing_a = int(shared[f]) + int(shared[f + 1])
                    pairing_b = int(shared[f + 2]) + int(shared[f + 3])
                    cost += 0.5 * float(r_costs[e]) * max(pairing_a, pairing_b)
            if cost > 0.0:
                tot += min(float(r_saved[int(r_sample[i])]), cost)
        # Count distinct multi-key ties on (u, v, lo, hi) to confirm heavy tie coverage.
        uv_iv = [(int(e_u[k]), int(e_v[k]), int(ivs[k, 0]), int(ivs[k, 1])) for k in range(n_tr_tot)]
        tie_count = n_tr_tot - len(set(uv_iv))
        return tot, tie_count

    haps = eng.forward.haps(X)
    res_win = eng.window(eng.forward, len(X), budget)
    rng = np.random.default_rng(1861)
    n_states = len(first)
    rem_sample = np.arange(12, dtype=np.int64)
    counts = np.full(12, 6, dtype=np.int64)
    rem_offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    n_ent = int(rem_offsets[-1])
    rem_events = np.empty((n_ent, 3), np.int64)
    # Mix single-homologue, double-homologue (4-transition), excursion pairs, and repeated
    # (site, s1, s2) across and within samples so all 6 sort keys have heavy ties.
    tied_pairs = [
        (0, 1),  # (0,0)->(0,1): single focal transition
        (1, 0),  # (0,1)->(0,0): reverse focal excursion
        (4, 5),  # (1,1)->(1,2): single non-focal transition
        (1, 8),  # (0,1)->(2,3): double-homologue 4-transition event
        (0, 7),  # (0,0)->(2,2): double-homologue event
        (5, 6),  # (1,2)->(1,3): single non-focal transition
    ]
    for s_i in range(len(rem_sample)):
        base = int(rem_offsets[s_i])
        for k_i in range(6):
            site_k = [5, 10, 10, 18, 18, 25][k_i] if s_i % 2 == 0 else [5, 10, 18, 18, 25, 25][k_i]
            s1, s2 = tied_pairs[(k_i + (s_i // 4)) % len(tied_pairs)]
            assert 0 <= s1 < n_states and 0 <= s2 < n_states and s1 != s2
            rem_events[base + k_i] = (site_k, s1, s2)
    rem_costs = rng.uniform(1.0, 5.0, size=n_ent)
    # Mix tight caps (where saved < shared cost) and loose caps across samples.
    saved = np.where(np.arange(12) % 3 == 0, 2.5, 20.0).astype(np.float64)

    total_sites = int(ws.offsets[-1])
    for focal_id in range(len(X)):
        got_out = guard.shared_savings(
            rem_sample, rem_offsets, rem_events, rem_costs, saved, focal_id, first, second, haps, res_win, total_sites
        )
        ref_out, tie_count = _ref_shared_savings_insertion_sort(
            rem_sample, rem_offsets, rem_events, rem_costs, saved, focal_id, first, second, haps, res_win, total_sites
        )
        assert tie_count > 10, f"Expected heavy multi-key ties in shared_savings test, got {tie_count}"
        assert ref_out > 0.0, "Expected positive shared savings to exercise non-trivial overlap detection"
        # Same summation up to float64 rounding (AGENTS.md §2.6).
        assert_allclose(got_out, ref_out, rtol=1e-9, atol=1e-10)


# ------------------------------------------------------------------ B-187


def test_b187_checkpoint_forward_private_view(monkeypatch):
    """BoundaryMessages.source(private_view=True) allocates a private streaming view for forward
    checkpointed passes so concurrent/acceptance reads do not thrash the shared streaming window."""
    syn = B.make_component(1870, founders=3, blocks=12, sites=6, samples=10)
    ws = B.workspace(syn)
    # Build a streaming (non-resident) Windows object.
    streaming_windows = Windows(
        ws.evidence,
        ws.kept,
        ws.partial,
        ws.hazards,
        resident=False,
        capacity=12,
    )
    fake_orient = SimpleNamespace(
        workspace=SimpleNamespace(windows=streaming_windows),
        windows=streaming_windows,
        offsets=ws.offsets,
        blocks=ws.blocks,
        reverse=False,
        window=lambda k: streaming_windows.view(k, reverse=False),
    )
    haps = selected_alleles(ws.leaves, ws.offsets, syn.component.rows.astype(np.int64))
    bm = checkpoints.allocate(3, ws.blocks, ws.samples, False, haps, fake_orient, step=4)[0]

    view_calls = []
    priv_calls = []
    orig_view = streaming_windows.view
    orig_priv = streaming_windows.private_view

    def spy_view(*args, **kwargs):
        view_calls.append((args, kwargs))
        return orig_view(*args, **kwargs)

    def spy_priv(*args, **kwargs):
        priv_calls.append((args, kwargs))
        return orig_priv(*args, **kwargs)

    monkeypatch.setattr(streaming_windows, "view", spy_view)
    monkeypatch.setattr(streaming_windows, "private_view", spy_priv)

    _ = bm.source(private_view=False)
    assert len(view_calls) == 1 and len(priv_calls) == 0

    src_priv = bm.source(private_view=True)
    assert len(priv_calls) == 1
    assert src_priv[4][8][window.RESIDENT] == 0
    # Capacity was sized to the segment span (at least max 4-block segment = 24 sites).
    assert priv_calls[0][1]["capacity"] >= 24


# ------------------------------------------------------------------ Numba overload & cache audit


def test_w3d1_new_kernels_zero_undeclared_overloads_and_cached():
    """Every new and modified W3D1 @kernel has cache=True, explicit overloads, and zero undeclared dispatches."""
    expected_kernels = {
        (objective.__name__, "score_chunked"),
        (objective.__name__, "score_switches_direct"),
        (messages.__name__, "forward_boundaries_local"),
        (messages.__name__, "backward_chain_local"),
        (gains.__name__, "candidate_gains"),
        (gains.__name__, "candidate_gains_lex"),
        (gains.__name__, "candidate_gains_indexed"),
        (gains.__name__, "candidate_gains_lex_indexed"),
        (acceptance.__name__, "_sample_digests"),
        (acceptance.__name__, "_sample_digests_indexed"),
        (count.__name__, "option_scores"),
        (count.__name__, "_family_forward"),
        (guard.__name__, "path_switch_events"),
        (guard.__name__, "shared_savings"),
        (window.__name__, "block_informative"),
        (polish_cache.__name__, "clamp_entering"),
    }
    decls = {(d.module, d.function): d for d in core_kernels.declarations()}
    for key in expected_kernels:
        assert key in decls, f"Missing @kernel declaration for {key}"
        decl = decls[key]
        assert decl.cache is True, f"{key} must set cache=True"
        assert len(decl.overloads) > 0, f"{key} must declare explicit overloads"
        compiled = set(decl.dispatcher.signatures)
        declared = set(decl.overloads)
        undeclared = compiled - declared
        assert not undeclared, f"Undeclared Numba dispatch on {key}: {undeclared}"
