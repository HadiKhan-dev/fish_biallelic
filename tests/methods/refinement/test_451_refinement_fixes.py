"""v4.51.0 regression tests for science/assembly/refinement fixes (BH04-01 through BH04-07)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.assembly.refinement import (
    acceptance,
    checkpoints,
    costs,
    fit,
    guard,
    proposals,
    run,
)
from haplotype_reconstruction.science.assembly.refinement.count import CountPass
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from tests.methods.refinement import _builders as B

# Floating-point tolerance well above ULP drift and well below scientific scale (AGENTS.md §2.6).
TOL = dict(rtol=1e-9, atol=1e-10)


def _ref_shared_savings_unrestricted(rem_sample, rem_offsets, rem_events, rem_costs, saved, focal, first, second, haps, inf_mask):
    """Exact brute-force reference scanning the entire chromosome [0, L) for every one-way transition."""
    k, total_sites = haps.shape
    trans = np.empty((4, 2), np.int64)
    n_ev = len(rem_events)
    one_way = np.ones(n_ev, dtype=bool)
    for i in range(len(rem_sample)):
        lo, hi = int(rem_offsets[i]), int(rem_offsets[i + 1])
        queues: dict[tuple[int, int], list[int]] = {}
        for idx in range(lo, hi):
            n = int(guard.transition_list(first, second, int(rem_events[idx, 1]), int(rem_events[idx, 2]), trans))
            if n != 1:
                continue
            u, v = int(trans[0, 0]), int(trans[0, 1])
            if focal != u and focal != v:
                continue
            if queues.get((v, u)):
                p = queues[(v, u)].pop(0)
                one_way[p] = False
                one_way[idx] = False
            else:
                queues.setdefault((u, v), []).append(idx)

    entries = []
    ev_first = [-1] * n_ev
    ev_count = [0] * n_ev
    for i in range(len(rem_sample)):
        s = int(rem_sample[i])
        for e in range(int(rem_offsets[i]), int(rem_offsets[i + 1])):
            if not one_way[e]:
                continue
            bf, af = int(rem_events[e, 1]), int(rem_events[e, 2])
            n = int(guard.transition_list(first, second, bf, af, trans))
            partner = -1
            if n == 1:
                x1, y1 = int(first[bf]), int(second[bf])
                x2, y2 = int(first[af]), int(second[af])
                partner = x1 if (x1 == x2 or x1 == y2) else y1
            ev_first[e] = len(entries)
            ev_count[e] = n
            site = int(rem_events[e, 0])
            for t in range(n):
                u, v = int(trans[t, 0]), int(trans[t, 1])
                lo_i = -1
                for j in range(min(site, total_sites) - 1, -1, -1):
                    if not inf_mask[s, j]:
                        continue
                    hu, hv = int(haps[u, j]), int(haps[v, j])
                    if hu == hv:
                        continue
                    if hu >= 0 or hv >= 0:
                        lo_i = j
                        break
                    if partner >= 0:
                        hw = int(haps[partner, j])
                        if hw == hu or hw == hv:
                            lo_i = j
                            break
                    else:
                        if any(int(haps[w, j]) in (hu, hv) for w in range(k) if w != u and w != v):
                            lo_i = j
                            break
                hi_i = total_sites
                for j in range(max(site, 0), total_sites):
                    if not inf_mask[s, j]:
                        continue
                    hu, hv = int(haps[u, j]), int(haps[v, j])
                    if hu == hv:
                        continue
                    if hu >= 0 or hv >= 0:
                        hi_i = j
                        break
                    if partner >= 0:
                        hw = int(haps[partner, j])
                        if hw == hu or hw == hv:
                            hi_i = j
                            break
                    else:
                        if any(int(haps[w, j]) in (hu, hv) for w in range(k) if w != u and w != v):
                            hi_i = j
                            break
                entries.append((s, u, v, lo_i, hi_i))

    shared = [False] * len(entries)
    for a, (sa, ua, va, la, ha) in enumerate(entries):
        if la >= ha:
            continue
        for _b, (sb, ub, vb, lb, hb) in enumerate(entries):
            if sa != sb and ua == ub and va == vb and lb < hb and la < hb and lb < ha:
                shared[a] = True
                break
    total = 0.0
    for i in range(len(rem_sample)):
        cost = 0.0
        for e in range(int(rem_offsets[i]), int(rem_offsets[i + 1])):
            f0 = ev_first[e]
            if f0 < 0:
                continue
            if ev_count[e] == 1:
                if shared[f0]:
                    cost += float(rem_costs[e])
            else:
                pa = int(shared[f0]) + int(shared[f0 + 1])
                pb = int(shared[f0 + 2]) + int(shared[f0 + 3])
                cost += 0.5 * float(rem_costs[e]) * max(pa, pb)
        if cost > 0.0:
            total += min(float(saved[int(rem_sample[i])]), cost)
    return total


def test_bh04_01_accept_pass_single_founder_no_oob():
    """BH04-01: accept_pass / _pass_chunk_run_kernel handles K = 1 (empty pa/pb) without OOB indexing."""
    syn = B.make_component(45401, founders=2, blocks=5, sites=6, samples=4)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    budget = B.team(1)
    x1 = np.zeros((1, ws.blocks), dtype=np.int64)
    fwd, bwd, _, _, _, bscale = eng._full_messages(x1, False, budget)
    win = eng.window(eng.forward, 1, budget)
    record, junction_gain, junction_pair = acceptance.accept_pass(
        eng.forward, x1, bwd, None, bscale, {}, win, False, budget, start_fwd=fwd, scale=1.0, reverse=False
    )
    assert isinstance(record, dict)
    assert junction_gain.shape == (ws.blocks + 1,)
    assert junction_pair.shape == (ws.blocks + 1, 2)
    assert_array_equal(x1, np.zeros((1, ws.blocks), dtype=np.int64))


def test_bh04_02_bridge_search_single_founder_returns_none():
    """BH04-02: _bridge_search_canonical and bridge_search return None cleanly when founders < 2."""
    syn = B.make_component(45402, founders=2, blocks=4, sites=5, samples=4)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    budget = B.team(1)
    x1 = np.zeros((1, ws.blocks), dtype=np.int64)
    fine_props = [(0, 2, 0, np.array([0, 0], dtype=np.int64))]
    assert eng._bridge_search_canonical(x1, fine_props, budget) is None
    assert eng.bridge_search(x1, fine_props, budget) is None


def test_bh04_03_shared_savings_exactness_mirror_and_linear_ibd_scaling():
    """BH04-03: _shared_savings_impl matches unrestricted [0, L) scan identically, preserves mirror invariance,
    and scales linearly O(L) (not O(L^2)) across sliding local junctions on long IBD chromosomes."""
    rng = np.random.default_rng(45403)
    k, n_samp, length = 5, 8, 80
    syn = B.make_component(45403, founders=k, blocks=16, sites=5, samples=n_samp, missing=0.25, not_kept=0.1)
    ws = B.workspace(syn)
    win = ws.windows.view(k, reverse=False)
    win_rev = ws.windows.view(k, reverse=True)
    inf_fwd = B.informative(syn.evidence, ws.kept)
    first, second = unordered_pairs(k)
    n_states = len(first)

    # 1. Randomized exactness vs unrestricted [0, L) brute-force reference (with long IBD flanks & uncalled codes).
    for _ in range(20):
        haps = np.zeros((k, length), dtype=np.int16)
        # Put distinguishing sites only in a few spots and leave wide IBD flanks.
        haps[:, 20:60] = rng.choice(np.array([0, 1, -2, -3], np.int16), size=(k, 40), p=[0.4, 0.4, 0.1, 0.1])
        focal = int(rng.integers(0, k))
        rem_sample, rem_offsets, evs, costs_l = [], [0], [], []
        for s in range(n_samp):
            cnt = int(rng.integers(0, 8))
            if cnt == 0:
                continue
            rem_sample.append(s)
            sites = sorted(rng.integers(15, 65, size=cnt).tolist())
            for st in sites:
                evs.append([st, int(rng.integers(0, n_states)), int(rng.integers(0, n_states))])
                costs_l.append(float(rng.uniform(0.2, 4.0)))
            rem_offsets.append(len(evs))
        if not rem_sample:
            continue
        rs = np.array(rem_sample, np.int64)
        ro = np.array(rem_offsets, np.int64)
        re_arr = np.array(evs, np.int64).reshape(-1, 3)
        rc = np.array(costs_l, np.float64)
        saved = rng.uniform(0.0, 20.0, size=n_samp)
        ref = _ref_shared_savings_unrestricted(rs, ro, re_arr, rc, saved, focal, first, second, haps, inf_fwd)
        got = guard.shared_savings(rs, ro, re_arr, rc, saved, focal, first, second, haps, win, length)
        assert_allclose(got, ref, **TOL)

        # Mirror invariance check (reversing sites and transition direction before <-> after).
        haps_m = np.ascontiguousarray(haps[:, ::-1])
        re_m_list, rc_m_list = [], []
        for i in range(len(rem_sample)):
            sl = slice(int(ro[i]), int(ro[i + 1]))
            rev_ev = re_arr[sl][::-1].copy()
            rev_ev[:, 0] = length - rev_ev[:, 0]
            rev_ev[:, 1], rev_ev[:, 2] = rev_ev[:, 2].copy(), rev_ev[:, 1].copy()
            # Keep site in [0, length - 1] only when mirroring cleanly inside interior: test with length-1-site when no ambiguity.
            re_m_list.append(rev_ev)
            rc_m_list.append(rc[sl][::-1])
        re_m = np.vstack(re_m_list)
        rc_m = np.concatenate(rc_m_list)
        got_m = guard.shared_savings(rs, ro, re_m, rc_m, saved, focal, first, second, haps_m, win_rev, length)
        ref_m = _ref_shared_savings_unrestricted(
            rs, ro, re_m, rc_m, saved, focal, first, second, haps_m, inf_fwd[:, ::-1]
        )
        assert_allclose(got_m, ref_m, **TOL)

    # 2. IBD scaling benchmark: L = 10,000 vs L = 40,000 across B = L / 20 sliding junctions -> linear (~4x), NOT 16x!
    def _time_ibd_sweep(total_l: int) -> float:
        n_blocks = total_l // 20
        syn_l = B.make_component(45404, founders=4, blocks=n_blocks, sites=20, samples=6)
        ws_l = B.workspace(syn_l)
        win_l = ws_l.windows.view(4)
        f4, s4 = unordered_pairs(4)
        haps_ibd = np.zeros((4, total_l), np.int16)  # 100% IBD across entire chromosome
        rs_l = np.arange(6, dtype=np.int64)
        ro_l = np.arange(7, dtype=np.int64)
        rc_l = np.ones(6, dtype=np.float64)
        saved_l = np.full(6, 10.0, dtype=np.float64)
        # Warm up JIT once before timing.
        ev_w = np.column_stack([np.full(6, 40, np.int64), np.zeros(6, np.int64), np.ones(6, np.int64)])
        guard.shared_savings(rs_l, ro_l, ev_w, rc_l, saved_l, 0, f4, s4, haps_ibd, win_l, total_l)
        t0 = time.perf_counter()
        for blk in range(1, n_blocks - 2):
            base_s = blk * 20
            ev_b = np.column_stack(
                [
                    np.array([base_s, base_s + 5, base_s + 10, base_s + 15, base_s + 20, base_s + 25], dtype=np.int64),
                    np.zeros(6, dtype=np.int64),
                    np.ones(6, dtype=np.int64),
                ]
            )
            val = guard.shared_savings(rs_l, ro_l, ev_b, rc_l, saved_l, 0, f4, s4, haps_ibd, win_l, total_l)
            assert_allclose(val, 6.0, **TOL)
        return time.perf_counter() - t0

    t_10k = _time_ibd_sweep(10_000)
    t_40k = _time_ibd_sweep(40_000)
    # 4x length should take ~4x time (well below 10x, vs ~16x for O(L^2)).
    ratio = t_40k / max(t_10k, 1e-6)
    assert ratio < 9.0, f"IBD guard scaling looks super-linear: L=10k={t_10k:.4f}s, L=40k={t_40k:.4f}s (ratio={ratio:.2f}x)"


def test_bh04_04_converge_locks_ledger_fits_and_reused_fits_under_concurrency(monkeypatch):
    """BH04-04: concurrent _converge calls synchronize reads/writes to ledger.fits and reused_fits."""
    syn = B.make_component(45405, founders=2, blocks=3, sites=4, samples=4)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    x = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int64)
    dummy_fit = fit.Fit(
        rows=x.copy(),
        summary=fit.FitSummary(
            label="tok", founders=2, F0=-1.0, F=-1.0, converged=True, sweeps=1, first="fwd",
            F_fwd=-1.0, F_rev=-1.0, max_frontier=1, frontier_fallbacks=0, accepted=0, max_deviation=0.0,
        ),
        weak_junctions=(),
    )
    compute_calls = 0
    compute_lock = threading.Lock()

    def fake_converge_token(token, *_a, **_kw):
        nonlocal compute_calls
        with compute_lock:
            compute_calls += 1
        time.sleep(0.01)
        with eng.ledger.lock:
            eng.ledger.fits[token] = (dummy_fit,)
        return dummy_fit

    monkeypatch.setattr(eng, "_converge_token", fake_converge_token)
    budget = B.team(1)
    n_threads = 8
    barrier = threading.Barrier(n_threads)
    results = []
    errors = []

    def _worker():
        try:
            barrier.wait()
            for _ in range(5):
                results.append(eng._converge(x, "lbl", budget, False, 0))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert not errors
    assert compute_calls == 1
    assert len(results) == n_threads * 5
    # 1 computation + (n_threads * 5 - 1) cached reuses.
    assert eng.reused_fits == n_threads * 5 - 1
    assert len(eng.ledger.requests) == n_threads * 5


def test_bh04_05_context_free_lex_stride_uses_four_arrays():
    """BH04-05: context-free (guarded=False) lex=True message stride and costs._long_guard_bytes use the
    4-array checkpoints.stride(..., True) so lex allocations stay within MESSAGE_BYTES."""
    # Pick (founders, blocks, samples) where 2-array stride != 4-array stride:
    # 8 * 200 * 465 * (250 + 1) * 2 = 373 MiB <= 512 MiB (step2 == 1), while * 4 = 747 MiB > 512 MiB (step4 > 1)!
    k, blocks, samples = 30, 250, 200
    step2 = checkpoints.stride(k, blocks, samples, False)
    step4 = checkpoints.stride(k, blocks, samples, True)
    assert step2 == 1 and step4 > 1

    # SweepEngine.message_bytes(k, lex=True) on an unguarded engine must use step4, not step2.
    eng_stub = fit.SweepEngine.__new__(fit.SweepEngine)
    eng_stub.blocks = blocks
    eng_stub.guarded = False
    eng_stub.workspace = SimpleNamespace(samples=samples, message_step=0)
    states = k * (k + 1) // 2
    expected_lex_bytes = 8 * samples * (len(checkpoints.boundaries(blocks, step4)) * states * 4 + 2 * blocks)
    assert eng_stub.message_bytes(k, True) == expected_lex_bytes
    assert eng_stub.message_bytes(k, True) < 8 * samples * ((blocks + 1) * states * 4 + 2 * blocks)

    # costs.fit_bytes(polish=True, guarded=False) must use step4 for _long_guard_bytes.
    ws_stub = SimpleNamespace(blocks=blocks, samples=samples, message_step=0, windows=SimpleNamespace(window_bytes=lambda: 0))
    fb_no = costs.fit_bytes(ws_stub, k, False, 10, polish=False)
    fb_pol = costs.fit_bytes(ws_stub, k, False, 10, polish=True)
    from haplotype_reconstruction.science.assembly.refinement.beam import potts_message_bytes

    extra_span = 8 * samples * states * 2 * (64 - 48)
    expected_guard = costs._long_guard_bytes(blocks, samples, states, step4, len(checkpoints.boundaries(blocks, step4)))
    assert fb_pol - fb_no == potts_message_bytes(blocks, samples, k) + extra_span + expected_guard


def test_bh04_06_polish_updates_branch_status_when_tie_resolves_or_opens(monkeypatch):
    """BH04-06: _polish updates CountPass.branch_status between 'same_k_tie' and 'resolved' cleanly."""
    r0 = np.array([[0, 0], [1, 1]], dtype=np.int64)
    r1 = np.array([[0, 1], [1, 0]], dtype=np.int64)
    s0 = np.array([-5.0, -5.0], dtype=np.float64)
    s1 = np.array([-2.0, -2.0], dtype=np.float64)

    def _fit(rows, f_val, label):
        return fit.Fit(
            rows=rows.copy(),
            summary=fit.FitSummary(
                label=label, founders=2, F0=f_val, F=f_val, converged=True, sweeps=1, first="fwd",
                F_fwd=f_val, F_rev=None, max_frontier=1, frontier_fallbacks=0, accepted=1, max_deviation=0.0,
            ),
            weak_junctions=(),
        )

    base_pass = CountPass(
        rows=r0,
        scores=s0,
        F=-10.0,
        founders_before=2,
        fits=(),
        decisions=(),
        final_fit="start",
        weak_junctions=(),
        ambiguous=False,
        live_alternatives=(dict(panels=(r0, r1)),),
        unresolved_alternatives=(),
        continuation_families=(),
        count_unverified=(),
        branch_evaluations=2,
        branch_reused_fits=0,
        branch_status="same_k_tie",
        selected_branch="b0",
        input_F0=-10.0,
        count_continuations=(),
        branch_replays=(),
        count_branch_evaluations=0,
    )

    class _FakeEngine:
        reverse = False
        speculative = False

        def __init__(self, f_for_alt):
            self._f_alt = f_for_alt

        def bind_fits(self, count, _items):
            return tuple(range(count))

        def converge(self, panel, label, _budget, *, polish=False, ordinal=None):
            if np.array_equal(panel, r0):
                return _fit(r0, -10.0, label)
            return _fit(r1, self._f_alt, label)

        def per_sample(self, panel, _budget):
            return s1 if np.array_equal(panel, r1) else s0

    # Case 1: polish breaks the same_k_tie (r1 gains +6 nats over r0 -> live == ()) -> branch_status becomes "resolved".
    monkeypatch.setattr(run, "_terminal_family", lambda _e, _fits, final, scores, _b: (final, scores, ()))
    polished, _ = run._polish(_FakeEngine(-4.0), base_pass, B.team(1), concurrent=False)
    assert polished.live_alternatives == ()
    assert polished.branch_status == "resolved"

    # Case 2: polish turns a "resolved" pass into a live tie -> branch_status becomes "same_k_tie".
    t0 = tuple(tuple(row) for row in r0.tolist())
    t1 = tuple(tuple(row) for row in r1.tolist())
    resolved_pass = CountPass(**{**base_pass.__dict__, "branch_status": "resolved", "live_alternatives": ()})
    new_live = (dict(panels=(t0, t1)),)
    monkeypatch.setattr(run, "_terminal_family", lambda _e, _fits, final, scores, _b: (final, scores, new_live))
    tied, _ = run._polish(_FakeEngine(-10.0), resolved_pass, B.team(1), concurrent=False)
    assert tied.live_alternatives == new_live
    assert tied.branch_status == "same_k_tie"


def test_bh04_07_macro_context_and_window_solver_validate_interior_contiguity():
    """BH04-07: macro_context rejects interior gaps between L1 spans, and WindowSolver rejects non-contiguous,
    overlapping, or out-of-bounds coarse groups while allowing uncovered edges."""
    comp = SimpleNamespace(start=0, stop=8)
    # Uncovered edges (blocks 0..1 and 6..8 uncovered) with contiguous interior groups [(1, 3), (3, 6)] is valid.
    valid_l1 = (
        SimpleNamespace(start=1, stop=3, rows=np.array([[0, 0]], dtype=np.int64)),
        SimpleNamespace(start=3, stop=6, rows=np.array([[0, 0, 0]], dtype=np.int64)),
    )
    ctx = run.macro_context(comp, valid_l1)
    assert ctx is not None and ctx[0] == [(1, 3), (3, 6)]

    # Interior gap between (0, 2) and (4, 6) raises InvariantError in macro_context.
    gapped_l1 = (
        SimpleNamespace(start=0, stop=2, rows=np.array([[0, 0]], dtype=np.int64)),
        SimpleNamespace(start=4, stop=6, rows=np.array([[0, 0]], dtype=np.int64)),
    )
    with pytest.raises(InvariantError, match="interior gap"):
        run.macro_context(comp, gapped_l1)

    # WindowSolver enforces strict interior contiguity (rejecting both gaps and overlaps).
    arrays = [np.zeros((2, 1, 1), dtype=np.float64) for _ in range(8)]
    with pytest.raises(InvariantError, match="contiguous"):
        proposals.WindowSolver(
            arrays,
            ([(0, 2), (3, 5)], [np.zeros((1, 2), np.int64), np.zeros((1, 2), np.int64)]),
            penalty=1.0,
            work_coefficient=1,
        )
    with pytest.raises(InvariantError, match="contiguous"):
        proposals.WindowSolver(
            arrays,
            ([(0, 3), (2, 5)], [np.zeros((1, 3), np.int64), np.zeros((1, 3), np.int64)]),
            penalty=1.0,
            work_coefficient=1,
        )
    # Valid contiguous interior groups with uncovered edges pass cleanly.
    solver = proposals.WindowSolver(arrays, ctx, penalty=1.0, work_coefficient=1)
    assert solver.coarse_units == 2
