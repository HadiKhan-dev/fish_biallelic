"""Focused v4.47.0 regression tests for refinement half B (`I47-09b`).

Covers:
- ACT-07: proposals._charge_window phase-12 O(N W b K^2) debit (O(K^3) across K focals) & _work_shape_terms parity.
- ACT-09: WindowStore._track sub-budget (limit // 4), 32-byte BLAKE2b tag digests, _template_active accounting/LRU/clear.
- ACT-12: cross-junction & cross-chunk persistent guard memo (gm_*), exact invalidation, _GUARD_MAX_WIDTH = 512
  conservative horizon charge, and exact endpoint coalescence (lo == 0 / hi == blocks).
- ACT-13: window._COST_INDEX_CACHE weakref-only lifetime (no entry/byte cap thrash) & unsorted/duplicate missed.
- ACT-55: acceptance.pass_chunk internal & junction_proposal_limit(K) guard; proposals.window_dp backstop > 64 rejection,
  unconditional factored dominance in _window_dp_core (no _check_kept_dominance), and _coarse_problem alphabet bound.
- T2-61: acceptance._advance_lex_subset streaming hoisted _resolve_stream_bounds parity (forward/reverse, gaps > 256).
- T2-62: window._lookup_cost_index emits zero NumbaWarning under `-W error`.
- T2-63: acceptance.accept_pass `try/finally` flushes pending suf_perm from `mat_p` without double-permuting.
- T2-64: run._reset_macro_context_after_fork, summarise() cache clear, and _AttemptRecords thread lock.
- T2-65: acceptance._ensure_chain_buf rolling-leftward buffer reuse/detach & dirty_epoch parity vs pass_chunk.
- T2-66: window.map_normalisers canonical dyadic hazard sum across gaps > _LOCAL_PROBE.
- costs.py:228 & 338: FLANK_CACHE_BYTES cap in component_task_bytes/fit_bytes & samples forwarded to founder_gate.
- checkpoints._LazyFlanks & fit.py: bounded thread-safe LRU, checkpointed proposals/_shared_sweep0 parity,
  _weak_junctions O(B) order, and _score_candidates_indexed BoundaryMessages cleanup.
- Secondary: component_workspace.binned_emissions oversized single-block tiling & proposals.solve_template parity.
- Zero undeclared overloads on modified refinement B kernels.
"""

from __future__ import annotations

import gc
import math
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numba
import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.panels import FounderComponent
from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.count_rule import founder_gate
from haplotype_reconstruction.science.assembly.refinement import (
    acceptance,
    cache,
    checkpoints,
    component_workspace,
    costs,
    fit,
    messages,
    parameters,
    proposals,
    run,
    window as W,
)
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    DOMINANCE_CACHE_BYTES,
    HYBRID_FRONTIER,
    RefinementParameters,
    alphabet_row_limit,
    junction_proposal_limit,
)
from haplotype_reconstruction.science.assembly.refinement.window import BASE, cover
from haplotype_reconstruction.stages.assembly.team import RefinementTeam
from tests.methods.refinement import _builders as B
from tests.methods.refinement.test_446_k3_refinement import _build_window_fixture
from tests.methods.refinement.test_446_l_ref_guard import _run_flushed_per_junction

pytestmark = pytest.mark.method_unit("rc04", "rc08", "rs05", "rs08", "rs09", "rs10")

_INFO = np.array([[0.98, 0.01, 0.01], [0.01, 0.98, 0.01], [0.01, 0.01, 0.98]], dtype=np.float32)


@numba.njit
def _invoke_charge_phase12(work, em, cols, domain):
    proposals._charge_window(work, np.int64(12), em, cols, domain)


def _charge_phase12(n: int, w: int, k: int, r: int, b: int) -> int:
    from haplotype_reconstruction.core.kernels import ro_view

    qr = r * (r + 1) // 2
    em = List()
    for _ in range(w):
        em.append(ro_view(np.zeros((n, qr, b), np.float64)))
    cols = np.zeros((w, k), np.int64)
    domain = np.arange(0, (w + 1) * r, r, dtype=np.int64)
    work = np.zeros(22, np.int64)
    work[0] = 10**18
    _invoke_charge_phase12(work, em, cols, domain)
    return int(work[4 + 12])


# --------------------------------------------------------------------------- ACT-07
def test_act07_phase12_debit_k3_and_matches_work_shape_terms():
    n, w, b = 10, 4, 3
    for k in (4, 8, 16, 30):
        r = 3 * k
        got = _charge_phase12(n, w, k, r, b)
        terms = proposals._work_shape_terms(n, w, k, r, b, HYBRID_FRONTIER)
        q = k * (k + 1) // 2
        use_seg = 1 < b <= proposals._SEG_TABLE_MAX_BINS and 6 * b <= q
        b_quad = b * b if (b <= 1 or use_seg) else b * q
        row = b * k + b_quad + 1
        expected_term = 4 * q * (b + 1) + (r + 1) * row
        assert terms[6] == expected_term
        expected_debit = 128 * n * w * expected_term + 128 * w * w * (r + 1) * (r + 1)
        assert got == expected_debit
    # Doubling K (with R = 3K) grows per-focal phase-12 debit by ~4x (O(K^2)), not ~8x (O(K^3));
    # across K focals this keeps total work strictly O(K^3) rather than O(K^4).
    d16 = _charge_phase12(100, 4, 16, 48, 3)
    d32 = _charge_phase12(100, 4, 32, 96, 3)
    assert d32 < 4.5 * d16


# --------------------------------------------------------------------------- ACT-09
def test_act09_window_store_track_budget_tag_digest_and_template_active():
    track_b = parameters.WINDOW_STORE_TRACK_BYTES
    limit = 64 * track_b
    arr0 = np.zeros((16, 3, 1), np.float64)
    arr0[::2] = 1.0
    solver_stub = SimpleNamespace(arrays=[arr0 for _ in range(12)], penalty=1.0)
    store = cache.WindowStore(limit=limit, solver=solver_stub)
    assert store.track_limit == limit // 4
    assert store.active_limit == limit // 8

    # Short str tag stays unhashed; tuple (label, PanelKey) normalizes to a 32-byte BLAKE2b digest.
    big_tag = ("fit-0", tuple(tuple(range(i, i + 40)) for i in range(4)))
    dig = cache.WindowStore.tag_digest(big_tag[0], big_tag[1])
    assert isinstance(dig, bytes) and len(dig) == 32
    assert store._normalize_tag("fitA") == "fitA"
    assert store._normalize_tag(big_tag) == dig

    store.store("keep-me", b"v" * 32, tag=None)
    assert "keep-me" in store.entries
    # Flood tracking across many distinct keys/tags: tracked_used never exceeds track_limit,
    # and the cached entry is never starved to zero capacity.
    for t in range(32):
        tag = (f"fit-{t}", tuple(range(20)))
        for k in range(40):
            store.claim(f"k-{t}-{k}", tag=tag)
            store._track(tag, f"k-{t}-{k}")
            assert store.tracked_used <= store.track_limit
            assert store.used + store.stage1_used + store._template_active_used <= store.limit
    assert "keep-me" in store.entries
    assert all(isinstance(tk, bytes) and len(tk) == 32 for tk in store.tracked)

    # Single-tag flood also respects track_limit by skipping overflow keys.
    store.clear()
    for k in range(100):
        store._track("solo", f"s-{k}")
        assert store.tracked_used <= store.track_limit
    assert store.used == store.tracked_used

    # pin(None) is a no-op; pin(big_tag) matches precomputed tag_digest and frees tracked_used.
    store.clear()
    store.pin(None)
    store.store("p1", b"x" * 16, tag=dig)
    assert store.tracked_used == track_b
    store.pin(big_tag)
    assert store.tracked_used == 0
    assert "p1" in store.pinned
    pkey = tie_rules.panel_key(np.array([[0, 1], [1, 0]], np.int64))
    pdig = cache.WindowStore.tag_digest("fit-k2", pkey)
    assert isinstance(pdig, bytes) and len(pdig) == 32
    store.store("p2", b"y" * 16, tag=pdig)
    eng_stub = SimpleNamespace(_window_store=store, ledger=SimpleNamespace(invocations={"fit-k2": pkey}))
    fit_stub = SimpleNamespace(summary=SimpleNamespace(label="fit-k2"))
    fit.SweepEngine.pin_fit(eng_stub, fit_stub)
    assert "p2" in store.pinned

    # _template_active is bounded by active_limit, included in eviction, and reset by clear().
    store.clear()
    for idx in range(12):
        act, inact = store._active_samples(idx, idx, idx + 1)
        assert_array_equal(act, np.arange(0, 16, 2, dtype=np.int64))
        assert_array_equal(inact, np.arange(1, 16, 2, dtype=np.int64))
        assert store._template_active_used <= store.active_limit
        assert store.used + store.stage1_used + store._template_active_used <= store.limit
    assert len(store._template_active) >= 1
    assert store._template_active_used == sum(a.nbytes + i.nbytes + 128 for a, i in store._template_active.values())
    store.clear()
    assert len(store._template_active) == 0
    assert store._block_active is None
    assert store.used == store.pinned_bytes == store.stage1_used == 0
    assert store.tracked_used == store._template_active_used == 0


# --------------------------------------------------------------------------- ACT-12
def _make_guard_reject_fixture(n_blk: int, spb: int, edit_start: int):
    """3-founder fixture where replacing founder 0 on [edit_start, n_blk) with row 1 is guard-rejected."""
    n_s = 1 + 12 + 14
    L_g = n_blk * spb
    truth = np.zeros((3, L_g), np.int8)
    truth[1, :] = 1
    truth[2, 1::2] = 1
    labels = np.zeros((n_s, 2, n_blk), np.int64)
    labels[:, 1, :] = 2
    labels[1:13, 0, edit_start:] = 1
    labels[13:, 0, :] = 1
    syn = B.make_component(
        44712, founders=3, blocks=n_blk, sites=spb, samples=n_s, error=0.02, truth=truth, labels=labels, extra_rows=1
    )
    ev = syn.evidence.copy()
    ev[0, edit_start * spb + 1 :, :] = 1.0
    return replace(syn, evidence=ev)


def test_act12_guard_memo_persists_across_junctions_and_chunks_and_invalidates():
    # 24 blocks spans 2 chunks (JUNCTION_BATCH = 16). Propose the exact same trimmed coarse edit
    # [17, 24) anchored at junctions 15 (chunk 0) and 16 & 17 (chunk 1), padding with identical prefix rows.
    n_blk, spb, edit_start = 24, 6, 17
    syn = _make_guard_reject_fixture(n_blk, spb, edit_start)
    ws = B.workspace(syn, resident=True)
    eng = B.engine(ws)
    budget = B.team(1)
    X0 = syn.component.rows.astype(np.int64).copy()
    fwd, bwd, fcnt, bcnt, _, bscale = eng._full_messages(X0, True, budget)
    win = eng.window(eng.forward, 3, budget)

    row_15 = np.array([0, 0] + [1] * (n_blk - edit_start), np.int64)
    row_16 = np.array([0] + [1] * (n_blk - edit_start), np.int64)
    row_17 = np.ones(n_blk - edit_start, np.int64)
    props_one = {15: [(acceptance.MOVE_COARSE, n_blk, 0, row_15)]}
    props_cross = {
        15: [(acceptance.MOVE_COARSE, n_blk, 0, row_15)],
        16: [(acceptance.MOVE_COARSE, n_blk, 0, row_16)],
        17: [(acceptance.MOVE_COARSE, n_blk, 0, row_17)],
    }
    X_one, X_cross = X0.copy(), X0.copy()
    r_one, _, _ = acceptance.accept_pass(
        eng.forward, X_one, bwd, bcnt, bscale, props_one, win, True, budget,
        start_fwd=fwd, start_fcnt=fcnt, scale=1.0, reverse=False,
    )
    r_cross, jg_c, jp_c = acceptance.accept_pass(
        eng.forward, X_cross, bwd, bcnt, bscale, props_cross, win, True, budget,
        start_fwd=fwd, start_fcnt=fcnt, scale=1.0, reverse=False,
    )
    X_ref, r_ref, jg_r, jp_r, _ = _run_flushed_per_junction(
        eng.forward, X0, bwd, bcnt, bscale, props_cross, win, True, budget,
        start_fwd=fwd, start_fcnt=fcnt, scale=1.0, reverse=False,
    )
    assert r_one["guard_shared_tests"] == 1 and r_one["guard_rejected"] == 1
    assert r_cross["guard_shared_tests"] == 3 and r_cross["guard_rejected"] == 3
    # Both chunk-1 repeats hit the persisted cross-chunk guard memo without re-tracing.
    assert r_cross["guard_traced_blocks"] == r_one["guard_traced_blocks"]
    assert r_cross["guard_traced_blocks"] < r_ref["guard_traced_blocks"]
    assert_array_equal(X_cross, X_ref)
    assert_array_equal(jp_c, jp_r)
    # Continuous junction gains agree well inside 1e-9 (above ULP drift).
    assert_allclose(jg_c, jg_r, rtol=1e-9, atol=1e-10)
    assert_allclose(r_cross["guard_shared_switches"], r_ref["guard_shared_switches"], rtol=1e-9, atol=1e-10)

    # Suffix exchange on an unrelated pair (3, 4) at block 16 clears persisted gm_* populated at 15,
    # forcing a re-trace at junction 17 while matching per-junction flush exactly.
    n_s5 = 1 + 12 + 14 + 4
    L_g = n_blk * spb
    truth5 = np.zeros((5, L_g), np.int8)
    truth5[1, :] = 1
    truth5[2, 1::2] = 1
    truth5[3, ::3] = 1
    truth5[4, 2::3] = 1
    labels5 = np.zeros((n_s5, 2, n_blk), np.int64)
    labels5[:27, 1, :] = 2
    labels5[1:13, 0, edit_start:] = 1
    labels5[13:27, 0, :] = 1
    labels5[27:29, :, :] = 3
    labels5[29:31, :, :] = 4
    syn5 = B.make_component(
        44714, founders=5, blocks=n_blk, sites=spb, samples=n_s5, error=0.02, truth=truth5, labels=labels5
    )
    ev5 = syn5.evidence.copy()
    ev5[0, edit_start * spb + 1 :, :] = 1.0
    syn5 = replace(syn5, evidence=ev5)
    ws5 = B.workspace(syn5, resident=True)
    eng5 = B.engine(ws5)
    win5 = eng5.window(eng5.forward, 5, budget)
    X_sw = syn5.component.rows.astype(np.int64).copy()
    X_sw[:, 16:] = X_sw[[0, 1, 2, 4, 3], 16:]
    f_sw, b_sw, fc_sw, bc_sw, _, bs_sw = eng5._full_messages(X_sw, True, budget)
    row_13 = np.array([0, 0, 0, 0] + [1] * (n_blk - edit_start), np.int64)
    props_sw = {
        13: [(acceptance.MOVE_COARSE, n_blk, 0, row_13)],
        17: [(acceptance.MOVE_COARSE, n_blk, 0, row_17)],
    }
    Xg_sw = X_sw.copy()
    ex_sw: list[tuple[int, int, int]] = []
    rg_sw, _, _ = acceptance.accept_pass(
        eng5.forward, Xg_sw, b_sw, bc_sw, bs_sw, props_sw, win5, True, budget,
        start_fwd=f_sw, start_fcnt=fc_sw, scale=1.0, reverse=False, exchanges=ex_sw,
    )
    Xr_sw, rr_sw, _, _, ex_ref = _run_flushed_per_junction(
        eng5.forward, X_sw, b_sw, bc_sw, bs_sw, props_sw, win5, True, budget,
        start_fwd=f_sw, start_fcnt=fc_sw, scale=1.0, reverse=False,
    )
    assert_array_equal(Xg_sw, Xr_sw)
    assert ex_sw == ex_ref and any(13 < p <= 17 and (a, b) == (3, 4) for p, a, b in ex_sw)
    assert rg_sw["exchange"] == rr_sw["exchange"] and rg_sw["exchange"] >= 1
    assert rg_sw["guard_shared_tests"] == 2 and rg_sw["guard_rejected"] == 2
    assert rg_sw["guard_traced_blocks"] == rr_sw["guard_traced_blocks"]


def test_act12_guard_max_width_horizon_and_endpoint_coalescence():
    assert int(acceptance._GUARD_MAX_WIDTH) == 512
    # Two identical founders (0 and 1) and one distinct (2) across 12 blocks; edit founder 0 at [5, 6) to row 3
    # (all-1) with ambiguous samples on [0, 12) so a sample remains uncoalesced at max_width=2.
    n_blk, spb, n_s = 12, 4, 2
    L = n_blk * spb
    truth = np.zeros((3, L), np.int8)
    truth[2, :] = 1
    labels = np.zeros((n_s, 2, n_blk), np.int64)
    labels[:, 1, :] = 2
    syn = B.make_component(
        44713, founders=3, blocks=n_blk, sites=spb, samples=n_s, error=0.02, truth=truth, labels=labels, extra_rows=1
    )
    ws = B.workspace(syn, resident=True)
    eng = B.engine(ws)
    budget = B.team(1)
    X = syn.component.rows.astype(np.int64).copy()
    haps = eng.forward.haps(X)
    fwd, bwd, fcnt, bcnt, _, _ = eng._full_messages(X, True, budget)
    win = eng.window(eng.forward, 3, budget)
    bwd.clear()
    stored = bwd.source(private_view=True)
    first, second = unordered_pairs(3)
    states = len(first)
    gperm = np.arange(states, dtype=np.int64)
    ident_f = np.arange(3, dtype=np.int64)
    gains_s = np.array([1.0, 0.0], np.float64)
    switches_s = np.array([-2.5, 0.0], np.float64)
    cand_rows = np.array([2], np.int64)
    count3 = np.zeros((1, 1, 1))

    def _run_u(max_w: int, p1: int, p2: int):
        acc = np.zeros(len(acceptance.ACC_KEYS))
        ahead = acceptance.Ahead(False, 0, -1, count3.copy(), count3.copy())
        chain = acceptance.Chain(False, 0, 0, count3.copy(), count3.copy(), np.zeros((1, 1)))
        cbuf = (count3.copy(), count3.copy(), np.zeros((1, 1)), np.array([0, -1], np.int64))
        shared, *_rest = acceptance._uncredited_switches_impl(
            haps, eng.forward.leaves, win, eng.forward.offsets,
            np.int64(p1), np.int64(0), np.int64(p1), np.int64(p2),
            cand_rows, np.int64(0), gains_s, switches_s, np.int64(0),
            fwd.data[:1], fcnt[:1], stored, bcnt, gperm, False,
            fwd.data[p1], fcnt[p1], first, second,
            chain, chain, np.zeros(n_blk, np.bool_), ahead, acc,
            False, ident_f, False, gperm, gperm,
            np.zeros(0, np.int64), np.int64(0), cbuf, np.int64(max_w), True,
        )
        return float(shared), int(_rest[3]), int(_rest[4])

    # With max_width=2, [5, 6) stays inside [3, 8) (never reaches 0 or 12); uncoalesced sample 0 adds -(-2.5) = 2.5.
    shared_cap, lo_cap, hi_cap = _run_u(2, 5, 6)
    shared_unb, lo_unb, hi_unb = _run_u(0, 5, 6)
    assert lo_cap >= 3 and hi_cap <= 8
    assert shared_cap >= 0.0
    if lo_unb < 3 or hi_unb > 8:
        # Horizon charge is conservative: max(0, -switches_s[0]) = 2.5 added directly to C_shared.
        assert_allclose(shared_cap, 2.5, rtol=1e-9, atol=1e-10)
        assert shared_cap >= shared_unb
    # Endpoint coalescence: edit at left boundary [0, 1) stops as soon as right side coalesces (lo == 0).
    shared_l, lo_l, _ = _run_u(0, 0, 1)
    assert lo_l == 0 and math.isfinite(shared_l)


# --------------------------------------------------------------------------- ACT-13
def test_act13_cost_index_weakref_only_no_eviction_and_unsorted_missed():
    W._clear_cost_index_cache()
    sites = 5000
    kept = np.ones(sites, np.bool_)
    haz = np.full(sites, 1e-4, np.float64)
    live = []
    for _ in range(16):
        ev = np.ones((4, sites, 3), np.float32)
        ev[:, 10] = _INFO[0]
        ev[:, 4900] = _INFO[1]
        # Unsorted + duplicate missed array takes the np.unique fallback cleanly.
        prev_inf, next_inf, haz_tree = W._get_cost_index(ev, kept, haz, np.array([3, 1, 3, 0, 1], np.int64))
        assert prev_inf[3, 0] == 10 and next_inf[1, 0] == 10
        assert haz_tree.size > 0
        # Strictly-ascending fast path succeeds and stays cached.
        W._get_cost_index(ev, kept, haz, np.array([0, 2, 3], np.int64))
        live.append(ev)
    assert len(W._COST_INDEX_CACHE) == 16
    del live, ev
    gc.collect()
    assert len(W._COST_INDEX_CACHE) == 0


# --------------------------------------------------------------------------- ACT-55
def test_act55_pass_chunk_internal_and_bound_and_window_dp_backstop_and_coarse_alphabet():
    assert "pass_chunk" not in acceptance.__all__
    assert callable(acceptance.pass_chunk)
    assert not hasattr(proposals, "_check_kept_dominance")

    # pass_chunk enforces junction_proposal_limit(K).
    syn = B.make_component(44755, founders=3, blocks=4, sites=4, samples=4, extra_rows=1)
    ws = B.workspace(syn, resident=True)
    eng = B.engine(ws)
    budget = B.team(1)
    X = syn.component.rows.astype(np.int64).copy()
    fwd, bwd, _, _, _, bscale = eng._full_messages(X, False, budget)
    win = eng.window(eng.forward, 3, budget)
    over = junction_proposal_limit(3) + 1
    bad_props = {1: [(acceptance.MOVE_FINE, 2, 0, np.array([0], np.int64))] * over}
    with pytest.raises(InputError):
        _run_flushed_per_junction(
            eng.forward, X, bwd, None, bscale, bad_props, win, False, budget, start_fwd=fwd, scale=1.0
        )

    # window_dp rejects backstop > HYBRID_FRONTIER; _window_dp_core still uses factored dominance.
    k, r, samples = 3, 4, 4
    bin_counts = [1, 2, 1]
    em, _, cols, sizes, start, end, penalty = _build_window_fixture(44756, k, r, bin_counts, samples, penalty=1.2)
    first, second = unordered_pairs(k)
    st_n, st_c = proposals._closed_start(start, penalty)
    en_c = proposals._closed_end(end, penalty)
    offs = np.zeros(len(bin_counts) + 1, dtype=np.int64)
    offs[1:] = np.cumsum(sizes)
    cands = np.concatenate([np.arange(r, dtype=np.int64) for _ in bin_counts])
    tabs = List([proposals._state_tables(em[u], cols[u], first, second) for u in range(len(bin_counts))])
    fz, bg = proposals._focal_layout(0, first, second)
    prefs, suffs, segs = List(), List(), List()
    for u in range(len(bin_counts)):
        pr, su, sg = proposals._unit_tables(*tabs[u], 0, bg)
        prefs.append(pr)
        suffs.append(su)
        segs.append(sg)
    upper = proposals.window_box(em, cols, cands, offs, 0, first, second, penalty, en_c, fz, bg, prefs, suffs, segs)
    inc = np.ascontiguousarray(cols[:, 0])
    lower = float(proposals.path_value(em, cols, 0, inc, first, second, penalty, st_n, st_c, en_c)) - 0.5
    no_work = np.zeros(0, dtype=np.int64)
    with pytest.raises(InputError):
        proposals.window_dp(
            em, cols, cands, offs, 0, inc, first, second, penalty, st_n, st_c, 0, en_c,
            upper, lower, 0.0, 1e-6, HYBRID_FRONTIER + 1, 1, fz, bg, prefs, suffs, segs, no_work,
        )
    st_64, v_64, p_64, _, _ = proposals._window_dp_core(
        em, cols, cands, offs, 0, inc, first, second, penalty, st_n, st_c, 0, en_c,
        upper, lower, 0.0, 1e-6, HYBRID_FRONTIER, 1, fz, bg, prefs, suffs, segs, no_work, DOMINANCE_CACHE_BYTES,
    )
    st_65, v_65, p_65, _, _ = proposals._window_dp_core(
        em, cols, cands, offs, 0, inc, first, second, penalty, st_n, st_c, 0, en_c,
        upper, lower, 0.0, 1e-6, HYBRID_FRONTIER + 1, 1, fz, bg, prefs, suffs, segs, no_work, DOMINANCE_CACHE_BYTES,
    )
    assert st_64 == proposals.OK and st_65 == proposals.OK
    assert_array_equal(p_64, p_65)
    # Identical factored dominance math; tolerance covers float reduction order.
    assert_allclose(v_64, v_65, rtol=1e-9, atol=1e-10)

    # _coarse_problem enforces alphabet_row_limit(K) before gather_macro.
    lim = alphabet_row_limit(3)
    bad_ctx = [np.array([i, 0], np.int64) for i in range(lim + 2)]
    solver = SimpleNamespace(coarse=([(0, 2)], [bad_ctx]), emissions=None)
    with pytest.raises(InputError):
        proposals.WindowSolver._coarse_problem(solver, X, 0, 1)


# --------------------------------------------------------------------------- T2-61
@pytest.mark.parametrize("reverse", [False, True])
def test_t2_61_advance_lex_subset_streaming_large_gap_parity(reverse: bool):
    W._clear_cost_index_cache()
    n_blk, spb, n_s = 12, 40, 10  # 480 sites > _LOCAL_PROBE (256)
    syn = B.make_component(44761, founders=3, blocks=n_blk, sites=spb, samples=n_s, switch_rate=0.05)
    # Create an all-missing gap > _LOCAL_PROBE spanning blocks [1, 9) for subset samples 0, 3, 7,
    # while leaving sample 5 completely missing across the chromosome.
    ev = syn.evidence.copy()
    ev[:, spb : 9 * spb, :] = 1.0
    ev[5, :, :] = 1.0
    ev[3, :spb, :] = 1.0  # first informative site is after the gap (forward) / before (reverse)
    ev[7, 10 * spb :, :] = 1.0
    syn = replace(syn, evidence=ev)

    ws_res = B.workspace(syn, resident=True)
    ws_str = B.workspace(syn, resident=False, capacity=60)
    eng_res = B.engine(ws_res)
    eng_str = B.engine(ws_str)
    orient_res = eng_res._reversed if reverse else eng_res.forward
    orient_str = eng_str._reversed if reverse else eng_str.forward
    X = syn.component.rows.astype(np.int64).copy()
    haps = orient_res.haps(X)
    states = len(unordered_pairs(3)[0])
    rng = np.random.default_rng(44761 + int(reverse))
    start = rng.normal(size=(n_s, states))
    start_cnt = rng.uniform(0.0, 3.0, size=(n_s, states))

    # Unsorted + duplicate subset strictly smaller than total_samples / 2 (4 < 5).
    subset = np.array([7, 0, 5, 3], np.int64)
    win_res = orient_res.window(3)
    win_str = orient_str.window(3)
    # Pre-cover an unrelated region [0, 40) so the target stretch [8*spb, 11*spb) is uncovered.
    cover(win_str, 0, 40, 0, n_s, False)
    base_before = int(win_str[8][BASE])

    ref_f, ref_c = messages.advance_lex(haps, win_res, orient_res.offsets, start, start_cnt, 8, 11)
    got_f, got_c = acceptance._advance_lex_subset(haps, win_str, orient_str.offsets, start, start_cnt, subset, 8, 11)
    assert int(win_str[8][BASE]) == base_before  # did not clobber cached streaming window
    assert len(W._COST_INDEX_CACHE) >= 1  # hoisted _lookup_cost_index populated the cache
    # DP log-messages and switch-cost counts; tolerance absorbs float64 reduction order differences.
    assert_allclose(got_f, ref_f[subset], rtol=1e-9, atol=1e-10)
    assert_allclose(got_c, ref_c[subset], rtol=1e-9, atol=1e-10)

    # Also verify duplicate entries in subset match cleanly.
    dup_subset = np.array([7, 0, 7], np.int64)
    df, dc = acceptance._advance_lex_subset(haps, win_str, orient_str.offsets, start, start_cnt, dup_subset, 8, 11)
    assert_allclose(df[0], df[2], rtol=1e-9, atol=1e-10)
    assert_allclose(dc[0], dc[2], rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- T2-62
def test_t2_62_lookup_cost_index_no_numba_warning_under_werror(tmp_path: Path):
    repo_root = str(Path(__file__).resolve().parents[3])
    env = dict(os.environ)
    env.update(
        NUMBA_CACHE_DIR=str(tmp_path / "nc_werror"),
        NUMBA_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=repo_root,
    )
    script = (
        "import warnings, numpy as np\n"
        "from numba.core.errors import NumbaWarning\n"
        "warnings.simplefilter('error', NumbaWarning)\n"
        "from haplotype_reconstruction.science.assembly.refinement import window as W\n"
        "ev = np.ones((2, 600, 3), np.float32)\n"
        "ev[0, 5] = [0.98, 0.01, 0.01]; ev[0, 550] = [0.01, 0.98, 0.01]\n"
        "kept = np.ones(600, np.bool_); haz = np.full(600, 1e-4, np.float64)\n"
        "out = np.empty((2, 100), np.float32)\n"
        "W._fill_costs(ev, kept, haz, out, 500, 0, 2, 0, 100, 3, False)\n"
        "W._resolve_stream_bounds(ev, kept, haz, np.array([0, 1], np.int64), np.int64(500), np.int64(600), False)\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-P", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


# --------------------------------------------------------------------------- T2-63
class _FailingBudget(RefinementTeam):
    """RefinementTeam that raises on the N-th `scope()` entry."""

    def __init__(self, fail_on_call: int) -> None:
        super().__init__(1)
        self._fail_on_call = fail_on_call
        self._calls = 0

    @contextmanager
    def scope(self, threads: int):
        self._calls += 1
        if self._calls == self._fail_on_call:
            raise RuntimeError("injected chunk failure")
        with super().scope(threads):
            yield


def test_t2_63_accept_pass_finally_flushes_suf_perm_without_double_permute():
    # 24 blocks > JUNCTION_BATCH (16). Inject a swap at block 5 (chunk 0) so suf_perm is pending
    # across the chunk 0 -> chunk 1 boundary, then fail on scope call 3 (chunk 1).
    syn = B.make_component(44763, founders=3, blocks=24, sites=5, samples=10, switch_rate=0.0)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    X0 = syn.component.rows.astype(np.int64).copy()
    X0[:, 5:] = X0[[1, 0, 2], 5:]
    fwd, bwd, _, _, _, bscale = eng._full_messages(X0, False, B.team(1))
    win = eng.window(eng.forward, 3, B.team(1))

    # Reference full pass resolves the swap strictly in chunk 0 (p < 16) with no chunk-1 swaps.
    X_full = X0.copy()
    ex_full: list[tuple[int, int, int]] = []
    acceptance.accept_pass(
        eng.forward, X_full, bwd, None, bscale, {}, win, False, B.team(1),
        start_fwd=fwd, scale=1.0, reverse=False, exchanges=ex_full,
    )
    assert len(ex_full) >= 1 and all(p < 16 for p, _, _ in ex_full)
    assert not np.array_equal(X_full[:, 16:], X0[:, 16:])

    # Aborted pass: scope call 1 = setup, call 2 = chunk 0 [0, 16), call 3 = chunk 1 [16, 24) -> raises.
    # `finally:` must flush pending suf_perm on [16, 24) without re-permuting [0, 16).
    X_abort = X0.copy()
    with pytest.raises(RuntimeError, match="injected chunk failure"):
        acceptance.accept_pass(
            eng.forward, X_abort, bwd, None, bscale, {}, win, False, _FailingBudget(3),
            start_fwd=fwd, scale=1.0, reverse=False,
        )
    assert_array_equal(X_abort, X_full)


# --------------------------------------------------------------------------- T2-64
def test_t2_64_macro_context_fork_reset_summarise_clear_and_attempt_records_lock():
    run.clear_macro_context_cache()
    ctx = (FounderComponent(0, 2, np.array([[0, 0], [1, 1]], np.int32)),)
    comp = FounderComponent(0, 4, np.array([[0, 0, 0, 0], [1, 1, 1, 1]], np.int32))
    assert run.macro_context(comp, ctx) is not None
    assert len(run._MACRO_CONTEXT_CACHE) == 1
    old_lock = run._MACRO_CONTEXT_LOCK
    # Simulate forked child resetting lock and cache.
    run._reset_macro_context_after_fork()
    assert run._MACRO_CONTEXT_LOCK is not old_lock
    assert len(run._MACRO_CONTEXT_CACHE) == 0 and run._MACRO_CONTEXT_USED == 0

    # summarise() clears _MACRO_CONTEXT_CACHE at level end.
    assert run.macro_context(comp, ctx) is not None
    assert len(run._MACRO_CONTEXT_CACHE) == 1
    summary = run.summarise(1, 5, [], 0.1)
    assert summary.fits == 0
    assert len(run._MACRO_CONTEXT_CACHE) == 0 and run._MACRO_CONTEXT_USED == 0

    # _AttemptRecords synchronizes concurrent save() and hiding() snapshots.
    inner = B.MemoryRecords()
    rec = run._AttemptRecords(inner, "root")
    errs: list[Exception] = []

    def _writer(tid: int) -> None:
        try:
            sub = rec.scoped(f"w{tid}")
            for i in range(40):
                sub.save(f"k{i}", i)
                _ = rec.hiding()
        except Exception as exc:  # pragma: no cover
            errs.append(exc)

    threads = [threading.Thread(target=_writer, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs
    assert len(rec.saved) == 160


# --------------------------------------------------------------------------- T2-65
@pytest.mark.parametrize("guarded", [False, True])
def test_t2_65_ensure_chain_buf_rolling_reuse_and_dirty_epoch_parity(guarded: bool):
    syn = B.make_component(44765, founders=3, blocks=32, sites=5, samples=8, switch_rate=0.05, extra_rows=2)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    budget = B.team(1)
    X = syn.component.rows.astype(np.int64).copy()
    haps = eng.forward.haps(X)
    _, bwd, _, bcnt, _, _ = eng._full_messages(X, guarded, budget)
    bwd.clear()
    stored = bwd.source(private_view=True)
    win = eng.window(eng.forward, 3, budget)
    states = len(unordered_pairs(3)[0])
    gperm = np.arange(states, dtype=np.int64)
    count3 = np.zeros((1, 1, 1))
    clean = np.zeros(32, np.bool_)
    dirty_epoch = np.zeros(32, np.int64)
    empty = acceptance.Chain(False, np.int64(0), np.int64(0), count3.copy(), count3.copy(), np.zeros((1, 1)))
    ch = empty
    cbuf = (count3.copy(), count3.copy(), np.zeros((1, 1)), np.array([0, -1], np.int64))
    acc = np.zeros(len(acceptance.ACC_KEYS))

    # Repeated small leftward extensions from frontier=32 down to 0 should reuse cbuf's backing array.
    base_ptrs = set()
    for p in range(30, -1, -2):
        ch, _, cbuf = acceptance._ensure_chain_buf(
            ch, empty, clean, np.int64(32), np.int64(p), haps, win, ws.offsets,
            stored, bcnt if guarded else count3, gperm, guarded, acc, False, gperm, gperm,
            dirty_epoch, np.int64(1), cbuf, True,
        )
        base_ptrs.add(cbuf[0].__array_interface__["data"][0])
    assert len(base_ptrs) < 8  # geometric rolling growth (vs 16 concatenations)

    ref_ch, _ = acceptance._ensure_chain_impl(
        empty, empty, clean, np.int64(32), np.int64(0), haps, win, ws.offsets,
        stored, bcnt if guarded else count3, gperm, guarded, acc, False, gperm, gperm,
    )
    # DP backward chains; tolerance absorbs float64 reduction order.
    assert_allclose(ch.values, ref_ch.values, rtol=1e-9, atol=1e-10)
    assert_allclose(ch.scales, ref_ch.scales, rtol=1e-9, atol=1e-10)
    if guarded:
        assert_allclose(ch.counts, ref_ch.counts, rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- T2-66
def test_t2_66_map_normalisers_large_gap_dyadic_parity():
    sites = 600
    ev = np.ones((2, sites, 3), np.float32)
    ev[0, 10] = _INFO[0]
    ev[0, 450] = _INFO[1]  # gap = 440 > _LOCAL_PROBE (256)
    ev[1, 20] = _INFO[0]
    ev[1, 40] = _INFO[1]   # gap = 20 <= _LOCAL_PROBE
    kept = np.ones(sites, np.bool_)
    rng = np.random.default_rng(44766)
    haz = rng.uniform(1e-6, 1e-2, size=sites)
    haz[0] = 0.0
    k = 5
    got = W.map_normalisers(ev, kept, haz, float(k))
    mass0 = float(W._hazard_sum_direct(haz, np.int64(11), np.int64(451)))
    mass1 = float(np.sum(haz[21:41]))
    exp0 = -2.0 * math.log(k) + 2.0 * math.log1p(-(-math.expm1(-mass0)) * (1.0 - 1.0 / k))
    exp1 = -2.0 * math.log(k) + 2.0 * math.log1p(-(-math.expm1(-mass1)) * (1.0 - 1.0 / k))
    # Scalar log-sum normalisers; compare within 1e-9 / 1e-10 (above float64 ULP drift).
    assert_allclose(got, [exp0, exp1], rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- costs.py:228 & 338
def test_costs_lazy_flank_cap_and_founder_gate_samples(monkeypatch):
    cfg = RefinementParameters()
    # Large checkpointed reference scale: previously reserved 2*(B+1)*8*N*Q (~5.14 TiB) of cached flanks.
    big_panels = [SimpleNamespace(sites=50, rows=30, inference=None, kept=None) for _ in range(4000)]
    est_big = costs.component_task_bytes(big_panels, 2500, 30, cfg, context=None, cores=1)
    assert est_big < (1 << 40), f"expected < 1 TiB after FLANK_CACHE_BYTES cap, got {est_big}"

    # fit_bytes clamps cached_boundaries on checkpointed workspaces.
    ws_stub = SimpleNamespace(
        blocks=4000,
        samples=2500,
        message_step=checkpoints.CHECKPOINT_BLOCKS,
        windows=SimpleNamespace(window_bytes=lambda: 0),
    )
    f_small = costs.fit_bytes(ws_stub, 30, False, 100)
    f_huge = costs.fit_bytes(ws_stub, 30, False, 100_000)
    assert f_small == f_huge

    # costs.py:338 forwards `samples` to founder_gate.working_bytes (below flat 256 MiB floor on tiny spans).
    seen_kwargs: list[dict] = []
    orig_wb = founder_gate.working_bytes

    def _spy(sites, maximum_k, cores, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return orig_wb(sites, maximum_k, cores, **kwargs)

    monkeypatch.setattr(founder_gate, "working_bytes", _spy)
    tiny_panels = [SimpleNamespace(sites=25, rows=4, inference=None, kept=None) for _ in range(2)]
    costs.component_task_bytes(tiny_panels, 4, 4, cfg, context=None, cores=1)
    assert seen_kwargs == [{"samples": 4}]


# --------------------------------------------------------------------------- checkpoints & fit
def test_checkpoints_lazy_flanks_lru_thread_safety_and_fit_parity():
    syn = B.make_component(44770, founders=3, blocks=10, sites=5, samples=8, switch_rate=0.05, extra_rows=2)
    ws_dense = B.workspace(syn, resident=True, message_step=1)
    ws_ckpt = B.workspace(syn, resident=True, message_step=2)
    eng_d = B.engine(ws_dense)
    eng_c = B.engine(ws_ckpt)
    budget = B.team(1)
    X = syn.component.rows.astype(np.int64).copy()

    fwd_d, bwd_d, *_ = eng_d._full_messages(X, False, budget)
    fwd_c, bwd_c, *_ = eng_c._full_messages(X, False, budget)
    assert isinstance(fwd_d.lazy_flanks(), np.ndarray)
    lf = fwd_c.lazy_flanks(max_bytes=1)  # forces _max_entries == 2
    assert isinstance(lf, checkpoints._LazyFlanks)
    assert lf._max_entries == 2
    assert lf.shape == fwd_c.shape

    def _read(idx: int) -> np.ndarray:
        return lf[idx]

    with ThreadPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(_read, list(range(11)) * 2))
    assert len(lf._cache) <= 2
    for idx, arr in zip(list(range(11)) * 2, outs, strict=True):
        # Reconstructed checkpointed boundary matches dense boundary; tolerance above ULP drift.
        assert_allclose(arr, fwd_d.data[idx], rtol=1e-9, atol=1e-10)
    lf.clear()
    assert len(lf._cache) == 0 and lf._source is None

    # SweepEngine.proposals & _shared_sweep0 match between dense and checkpointed (_LazyFlanks).
    props_d, stats_d = eng_d.proposals(X, fwd_d, bwd_d, budget)
    props_c, stats_c = eng_c.proposals(X, fwd_c, bwd_c, budget)
    assert stats_d == stats_c
    assert len(props_d) == len(props_c)
    for (kd, ad, cd, fd, rd), (kc, ac, cc, fc, rc) in zip(props_d, props_c, strict=True):
        assert (kd, ad, cd, fd) == (kc, ac, cc, fc)
        assert_array_equal(rd, rc)
    s_d = eng_d._shared_sweep0(X, budget)
    s_c = eng_c._shared_sweep0(X, budget)
    for key in s_d:
        assert len(s_d[key]["stage1"]) == len(s_c[key]["stage1"])
    fwd_c.clear()
    bwd_c.clear()

    # _weak_junctions O(B) ordering matches sorted junctions for both reverse=False and True.
    gains = np.array([-10.0, -0.5, -0.4, -5.0, -0.2, -0.1, -0.3])
    pairs = np.array([[0, 0], [0, 1], [0, 1], [0, 2], [1, 2], [1, 2], [1, 2]])
    wf = fit._weak_junctions(gains, pairs, False, 7, 1.0)
    wr = fit._weak_junctions(gains, pairs, True, 7, 1.0)
    assert [(w.first, w.last, w.pair) for w in wf] == [(1, 2, (0, 1)), (4, 6, (1, 2))]
    assert [(w.first, w.last, w.pair) for w in wr] == [(1, 3, (1, 2)), (5, 6, (0, 1))]
    assert [w.first for w in wr] == sorted(w.first for w in wr)


# --------------------------------------------------------------------------- Secondary
@pytest.mark.parametrize("is_full", [True, False])
def test_secondary_binned_emissions_oversized_tile_and_solve_template_parity(is_full: bool):
    # R = 200 -> n_pairs = 20,100; cnt = 900 -> 18.09 MB > 16 MiB (triggers single-block tiling).
    # Splitting into two 450-site blocks (9.045 MB each) takes the standard untiled path; sums must match.
    r, sites, samples, n_bins = 200, 900, 1, 3
    n_pairs = r * (r + 1) // 2
    rng = np.random.default_rng(44780 + int(is_full))
    ev = np.ones((samples, sites, 3), np.float32)
    ev[0, ::5] = _INFO[rng.integers(0, 3, size=sites // 5)]
    ev.setflags(write=False)
    local = rng.integers(0, 2, size=(r, sites), dtype=np.int16)
    if not is_full:
        local[:5, :50] = -1
    kept = np.ones(sites, np.bool_)
    kept[100] = False
    sb = (np.arange(sites, dtype=np.int64) * n_bins) // sites

    out_tiled = List([np.zeros((samples, n_pairs, n_bins), np.float64)])
    component_workspace.binned_emissions(
        ev, np.array([0], np.int64), List([local]), List([kept]),
        np.array([is_full], np.bool_), List([sb]), out_tiled,
    )
    mid = sites // 2
    out_split = List([
        np.zeros((samples, n_pairs, n_bins), np.float64),
        np.zeros((samples, n_pairs, n_bins), np.float64),
    ])
    component_workspace.binned_emissions(
        ev, np.array([0, mid], np.int64),
        List([np.ascontiguousarray(local[:, :mid]), np.ascontiguousarray(local[:, mid:])]),
        List([np.ascontiguousarray(kept[:mid]), np.ascontiguousarray(kept[mid:])]),
        np.array([is_full, is_full], np.bool_),
        List([np.ascontiguousarray(sb[:mid]), np.ascontiguousarray(sb[mid:])]),
        out_split,
    )
    # Tiled accumulation preserves left-to-right site sum order; tolerance absorbs any ULP drift across tiles.
    assert_allclose(out_tiled[0], out_split[0] + out_split[1], rtol=1e-9, atol=1e-10)

    if is_full:
        # solve_template with hoisted _focal_scales matches per-focal solve_focal.
        em, _, cols, sizes, start, end, penalty = _build_window_fixture(44781, 3, 4, [1, 2, 1], 4, penalty=1.1)
        focals = np.array([0, 1, 2], np.int64)
        no_work = np.zeros(0, dtype=np.int64)
        st_t, rows_t, bx_t, _, _, _, _ = proposals.solve_template(
            em, cols, sizes, focals, penalty, start, end, 1 << 20, False, no_work
        )
        en_c = proposals._closed_end(end, penalty)
        st_n, st_c = proposals._closed_start(start, penalty)
        offs, cands, first, second = proposals._template_axes(sizes, 3, False)
        inc_val = proposals.path_value(em, cols, 0, np.ascontiguousarray(cols[:, 0]), first, second, penalty, st_n, st_c, en_c)
        tabs = List([proposals._state_tables(em[u], cols[u], first, second) for u in range(len(em))])
        for i in range(3):
            st_f, rows_f, bx_f, *_ = proposals.solve_focal(
                em, cols, cands, offs, i, np.ascontiguousarray(cols[:, i]), first, second, penalty,
                st_n, st_c, en_c, inc_val, tabs, 1 << 20, no_work,
            )
            assert int(st_t[i]) == int(st_f)
            assert bool(bx_t[i]) == bool(bx_f)
            assert_array_equal(rows_t[i], rows_f)


# --------------------------------------------------------------------------- Overloads
_COMPILED_BEFORE: dict[tuple[str, str], frozenset] = {}


@pytest.fixture(scope="module", autouse=True)
def _signatures_compiled_before_this_module():
    """Signatures each declared kernel had compiled before this module's first test ran in this process.

    Other test modules call kernels directly with argument types production never passes (writable arrays in
    test_446_l_ref_win.py, for one). Those overloads say nothing about the calls made here, and without this
    snapshot the check below depended on which tests had run earlier in the same process."""
    _COMPILED_BEFORE.clear()
    _COMPILED_BEFORE.update(
        {(d.module, d.function): frozenset(d.dispatcher.signatures) for d in core_kernels.declarations()}
    )
    yield


def test_zero_undeclared_overloads_refinement_b():
    checked = 0
    for mod in (acceptance, W, proposals, component_workspace):
        for decl in core_kernels.declarations():
            if decl.module != mod.__name__ or not decl.overloads:
                continue
            before = _COMPILED_BEFORE.get((decl.module, decl.function), frozenset())
            undeclared = set(decl.dispatcher.signatures) - set(decl.overloads) - before
            assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"
            checked += 1
    assert checked > 0
