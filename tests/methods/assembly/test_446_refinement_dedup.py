"""Release v4.46.0 tests for refinement deduplication (A18-17/A38-K06) and sweep >= 1 stage-1 reuse (A20-10).

Covers:
- WindowStore ``stage1`` sweep >= 1 reuse in ``SweepEngine.proposals``:
  - exact equivalence of ``converge`` with ``stage1`` enabled vs ``stage1_limit=0`` vs ``verify_reuse=True``
    vs no store, plus ``store_statistics["stage1"]`` reporting;
  - direct cross-convention hit rate (``convention=False`` then ``convention=True`` on the same or
    founder-permuted panel/flanks), 4-tuple and 5-tuple ``framed_keys`` compatibility, and
    ``share_stage1=False`` (polish) read-only ``peek_stage1`` behavior;
  - ``inactive_offset`` invariance under large perturbations of inactive-sample flanks;
  - exception cleanup (``release_stage1`` wakes waiters without hanging) and concurrent safety
    (barrier-synced ``pending -> stage1_pending`` lock order, plus multi-threaded ``converge``).
- ``gains`` dedup equivalence (``candidate_gains``, ``candidate_gains_indexed``,
  ``candidate_gains_indexed_dirty``, ``candidate_gains_lex``, ``candidate_gains_lex_indexed``)
  across both single-segment and forced multi-segment windows, plus removal of dead ``item_dosages``.
- ``beam`` dedup equivalence (``potts_bin_messages`` vs ``potts_bin_messages_ragged``,
  ``beam_template`` vs ``_beam_template_shared``).
- ``objective`` / ``messages`` / ``count`` dedup equivalence (plain vs lex, local vs global,
  ``score_direct`` / ``score_switches_direct`` / ``score_chunked``, ``option_scores`` with both
  ``rem >= 0`` and ``rem < 0``, and ``_family_forward`` direct fallback).
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.refinement import (
    beam,
    cache,
    count,
    gains,
    messages,
    objective,
    overloads,
)
from tests.methods.refinement import _builders as B


class _Flanks(dict):
    """Minimal dict wrapper exposing the ``.flanks(indices)`` hook expected by ``SweepEngine.proposals``."""

    def flanks(self, indices):
        return {int(i): self[int(i)] for i in set(int(x) for x in indices)}


def _proposal_signature(props):
    return [(kind, int(a), int(c), int(k), None if r is None else tuple(int(x) for x in r)) for kind, a, c, k, r in props]


def _state_permutation(perm):
    k = len(perm)
    first, second = objective.unordered_pairs(k)
    pair_of = {(int(a), int(b)): z for z, (a, b) in enumerate(zip(first, second, strict=True))}
    out = np.empty(len(first), dtype=np.int64)
    for z in range(len(first)):
        u, v = int(perm[first[z]]), int(perm[second[z]])
        out[z] = pair_of[(u, v) if u <= v else (v, u)]
    return out


def _build_stage1_fixture(seed=44650, founders=3, blocks=6, sites=6, samples=12, extra_rows=2):
    syn = B.make_component(
        seed, founders=founders, blocks=blocks, sites=sites, samples=samples, extra_rows=extra_rows, uncalled=0.05
    )
    # Perturb starting panel slightly so converge performs multiple sweeps and edits.
    rng = np.random.default_rng(seed + 1)
    X = syn.component.rows.astype(np.int64).copy()
    for b in range(blocks):
        if rng.random() < 0.7:
            X[int(rng.integers(0, founders)), b] = founders + int(rng.integers(0, extra_rows))
    ws = B.workspace(syn)
    return syn, ws, np.ascontiguousarray(X, np.int64)


def test_stage1_sweep_ge1_converge_equivalence_and_mirror():
    """Enabling sweep >= 1 stage-1 reuse matches no-store, stage1_limit=0, and verify_reuse=True exactly."""
    _, ws, X = _build_stage1_fixture(44650, founders=3, blocks=6, sites=6, samples=14, extra_rows=2)
    budget = B.team(2)

    eng_plain = B.engine(ws, sweep_limit=6)
    fit_plain = eng_plain.converge(X, "plain", budget)
    canon_plain, _ = tie_rules.canonical_rows(fit_plain.rows)

    eng_s1 = B.engine(ws, sweep_limit=6)
    with eng_s1.component_store(16 << 20, 4 << 20):
        fit_s1 = eng_s1.converge(X, "s1", budget)
    assert "stage1" in eng_s1.store_statistics
    assert eng_s1.store_statistics["stage1"]["calls"] > 0
    assert_array_equal(tie_rules.canonical_rows(fit_s1.rows)[0], canon_plain)
    # 1e-9/1e-10 tolerance covers reduction-order floating drift across threads and stage-1 framing offsets.
    assert_allclose(float(fit_s1.summary.F), float(fit_plain.summary.F), rtol=1e-9, atol=1e-10)

    eng_zero = B.engine(ws, sweep_limit=6)
    with eng_zero.component_store(16 << 20, 4 << 20) as store:
        store.stage1_limit = 0
        fit_zero = eng_zero.converge(X, "zero", budget)
        assert len(store.stage1_entries) == 0
        assert store.stage1_statistics["hits"] == 0
        # Only _shared_sweep0 touches claim_stage1 for in-flight deduplication; proposals() skips sweep >= 1.
        assert store.stage1_statistics["calls"] <= len(eng_zero.windows.templates)
    assert_array_equal(tie_rules.canonical_rows(fit_zero.rows)[0], canon_plain)
    assert_allclose(float(fit_zero.summary.F), float(fit_plain.summary.F), rtol=1e-9, atol=1e-10)

    eng_ver = B.engine(ws, sweep_limit=6)
    eng_ver.verify_reuse = True
    with eng_ver.component_store(16 << 20, 4 << 20):
        fit_ver = eng_ver.converge(X, "verify", budget)
    assert_array_equal(tie_rules.canonical_rows(fit_ver.rows)[0], canon_plain)
    assert_allclose(float(fit_ver.summary.F), float(fit_plain.summary.F), rtol=1e-9, atol=1e-10)


def test_stage1_proposals_cross_convention_hits_peek_and_framed_keys():
    """proposals() hits stage1 across opposite conventions & founder permutations, and polish only peeks."""
    _, ws, X = _build_stage1_fixture(44652, founders=3, blocks=6, sites=6, samples=12, extra_rows=2)
    budget = B.team(1)
    eng = B.engine(ws)
    fwd, bwd, _, _, _, _ = eng._full_messages(X, False, budget)

    ref_f, _ = eng.proposals(X, fwd, bwd, budget, convention=False)
    ref_t, _ = eng.proposals(X, fwd, bwd, budget, convention=True)

    # 1. share_stage1=False on a cold store peeks only (never inserts stage-1 entries).
    with eng.component_store(16 << 20, 4 << 20) as store:
        got_f, _ = eng.proposals(X, fwd, bwd, budget, convention=False, share_stage1=False)
        assert len(store.stage1_entries) == 0
        assert store.stage1_statistics["calls"] > 0
        assert store.stage1_statistics["hits"] == 0
        assert _proposal_signature(got_f) == _proposal_signature(ref_f)

    # 2. share_stage1=True stores under convention=False, hits on convention=True, and hits on peek & 4/5-tuple keys.
    with eng.component_store(16 << 20, 4 << 20) as store:
        got_f, _ = eng.proposals(X, fwd, bwd, budget, convention=False, share_stage1=True)
        assert _proposal_signature(got_f) == _proposal_signature(ref_f)
        assert len(store.stage1_entries) > 0
        hits_after_f = store.stage1_statistics["hits"]

        # Opposite convention misses full-window cache, hits convention-free stage-1 cache.
        got_t, _ = eng.proposals(X, fwd, bwd, budget, convention=True, share_stage1=True)
        assert _proposal_signature(got_t) == _proposal_signature(ref_t)
        assert store.stage1_statistics["hits"] > hits_after_f

        # Clear only full-window entries, keep stage-1 entries; verify share_stage1=False (polish) peeks and hits.
        store.entries.clear()
        store.used = 0
        hits_before_peek = store.stage1_statistics["hits"]
        waits_before_peek = store.stage1_statistics["waits"]
        got_t_peek, _ = eng.proposals(X, fwd, bwd, budget, convention=True, share_stage1=False)
        assert _proposal_signature(got_t_peek) == _proposal_signature(ref_t)
        assert store.stage1_statistics["hits"] > hits_before_peek
        assert store.stage1_statistics["waits"] == waits_before_peek

        # Permuted founder rows & flanks produce the same canonical stage-1 key and hit.
        perm = np.array([2, 0, 1], dtype=np.int64)
        inv_perm = np.argsort(perm)
        sp = _state_permutation(perm)
        X_p = np.ascontiguousarray(X[perm], np.int64)
        fwd_p = _Flanks({b: np.ascontiguousarray(fwd[b][:, sp]) for b in range(ws.blocks + 1)})
        bwd_p = _Flanks({b: np.ascontiguousarray(bwd[b][:, sp]) for b in range(ws.blocks + 1)})
        store.entries.clear()
        store.used = 0
        hits_before_perm = store.stage1_statistics["hits"]
        got_p, _ = eng.proposals(X_p, fwd_p, bwd_p, budget, convention=False, share_stage1=True)
        assert store.stage1_statistics["hits"] > hits_before_perm
        # Unpermute focal index back to original founder labels and compare.
        unperm = sorted((kind, int(a), int(c), int(perm[k]), tuple(int(x) for x in r)) for kind, a, c, k, r in got_p)
        expected = sorted((kind, int(a), int(c), int(k), tuple(int(x) for x in r)) for kind, a, c, k, r in ref_f)
        assert unperm == expected and len(inv_perm) == 3

        # 4-tuple legacy framed_keys (framed_keys_with_frame) and 5-tuple (framed_keys_all) both work cleanly.
        fk4 = [store.framed_keys_with_frame(i, a, c, X, fwd, bwd) for i, (a, c) in enumerate(eng.windows.spans)]
        fk5 = [store.framed_keys_all(i, a, c, X, fwd, bwd) for i, (a, c) in enumerate(eng.windows.spans)]
        assert len(fk4[0]) == 4 and len(fk5[0]) == 5
        store.entries.clear()
        store.used = 0
        g4, _ = eng.proposals(X, fwd, bwd, budget, convention=True, framed_keys=fk4)
        store.entries.clear()
        store.used = 0
        g5, _ = eng.proposals(X, fwd, bwd, budget, convention=True, framed_keys=fk5)
        assert _proposal_signature(g4) == _proposal_signature(ref_t)
        assert _proposal_signature(g5) == _proposal_signature(ref_t)


def test_stage1_inactive_offset_invariance():
    """Perturbing flanks of inactive samples inside a window still hits stage1 and returns identical proposals."""
    syn, _, X = _build_stage1_fixture(44654, founders=3, blocks=6, sites=6, samples=10, extra_rows=2)
    ws_tmp = B.workspace(syn)
    eng_tmp = B.engine(ws_tmp)
    t_idx = next(i for i, (kind, a, c) in enumerate(eng_tmp.windows.templates) if kind == "fine" and c - a >= 2)
    ta, tc = eng_tmp.windows.spans[t_idx]
    ev = syn.evidence.copy()
    ev[5:, int(ws_tmp.offsets[ta]) : int(ws_tmp.offsets[tc]), :] = 1.0
    ws = B.workspace(SimpleNamespace(panels=syn.panels, evidence=ev, genetic_map=syn.genetic_map, component=syn.component))
    eng = B.engine(ws)
    budget = B.team(1)
    fwd, bwd, _, _, _, _ = eng._full_messages(X, False, budget)
    fwd_pert = _Flanks({b: fwd[b].copy() for b in range(ws.blocks + 1)})
    bwd_pert = _Flanks({b: bwd[b].copy() for b in range(ws.blocks + 1)})
    fwd_pert[ta][5:, :] += 4e4
    bwd_pert[tc][5:, :] -= 2.5e4

    ref_pert_t = B.engine(ws).windows.solve(t_idx, X, fwd_pert, bwd_pert, True)
    with eng.component_store(16 << 20, 4 << 20) as store:
        _, s1_k0, _, _ = store.framed_key_with_stage1(t_idx, ta, tc, X, fwd, bwd, False)
        _, s1_k1, order1, pos1 = store.framed_key_with_stage1(t_idx, ta, tc, X, fwd_pert, bwd_pert, True)
        assert s1_k0 == s1_k1
        eng.proposals(X, fwd, bwd, budget, convention=False, share_stage1=True)
        hits_before = store.stage1_statistics["hits"]
        s1_hit = eng._get_stage1(store, t_idx, s1_k1, order1, pos1, X, fwd_pert, bwd_pert, claim=True)
        assert store.stage1_statistics["hits"] == hits_before + 1
        got_pert_t = B.engine(ws).windows.solve(t_idx, X, fwd_pert, bwd_pert, True, stage1=s1_hit)
        assert _proposal_signature(
            [(r[0], r[1], r[2], r[3], r[4]) for r in got_pert_t if r[4] is not None]
        ) == _proposal_signature(
            [(r[0], r[1], r[2], r[3], r[4]) for r in ref_pert_t if r[4] is not None]
        )


def test_stage1_exception_cleanup_and_concurrent_safety(monkeypatch):
    """Failed stage-1 worker releases stage1_pending cleanly; concurrent pending->stage1_pending never deadlocks."""
    _, ws, X = _build_stage1_fixture(44656, founders=3, blocks=5, sites=6, samples=10, extra_rows=2)
    eng = B.engine(ws)
    budget = B.team(1)
    fwd, bwd, _, _, _, _ = eng._full_messages(X, False, budget)
    a, c = eng.windows.spans[0]

    # 1. Exception cleanup wakes a waiting thread without hanging and succeeds on retry.
    orig = eng._stage1_chunked
    # Warm stage-1 kernel before joining threads under a tight timeout.
    orig(eng.windows, 0, X, fwd, bwd)
    entered = threading.Event()
    release_err = threading.Event()
    calls = {"n": 0}
    lock = threading.Lock()

    def flaky(windows, index, X_, fwd_, bwd_, team=None, split=1):
        with lock:
            calls["n"] += 1
            n = calls["n"]
        if n == 1:
            entered.set()
            assert release_err.wait(timeout=3.0)
            raise RuntimeError("injected stage1 failure")
        return orig(windows, index, X_, fwd_, bwd_, team=team, split=split)

    monkeypatch.setattr(eng, "_stage1_chunked", flaky)
    with eng.component_store(16 << 20, 4 << 20) as store:
        _, s1_key, order, pos = store.framed_key_with_stage1(0, a, c, X, fwd, bwd, False)
        out = {}

        def w_fail():
            with pytest.raises(RuntimeError, match="injected stage1 failure"):
                eng._get_stage1(store, 0, s1_key, order, pos, X, fwd, bwd, claim=True)
            out["failed"] = True

        def w_wait():
            assert entered.wait(timeout=3.0)
            out["val"] = eng._get_stage1(store, 0, s1_key, order, pos, X, fwd, bwd, claim=True)

        t1 = threading.Thread(target=w_fail)
        t2 = threading.Thread(target=w_wait)
        t1.start()
        t2.start()
        deadline = time.monotonic() + 3.0
        while store.stage1_statistics["waits"] == 0:
            assert time.monotonic() < deadline
            threading.Event().wait(0.005)
        release_err.set()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert out.get("failed") is True and out.get("val") is not None
        assert not store.stage1_pending
    monkeypatch.setattr(eng, "_stage1_chunked", orig)

    # 2. Barrier-synced pending -> stage1_pending lock order across opposite-convention window keys.
    with eng.component_store(16 << 20, 4 << 20) as store:
        k_f, k_t, s1_key, order, pos = store.framed_keys_all(0, a, c, X, fwd, bwd)
        barrier = threading.Barrier(2)
        results = {}

        def worker(name, win_key, conv):
            assert store.claim(win_key) is None
            try:
                barrier.wait(timeout=3.0)
                s1 = eng._get_stage1(store, 0, s1_key, order, pos, X, fwd, bwd, claim=True)
                res = eng.windows.solve(0, X, fwd, bwd, conv, stage1=s1)
                store.store(win_key, cache.frame_window_result(res, order))
                results[name] = len(res)
            finally:
                store.release(win_key)

        ta_thr = threading.Thread(target=worker, args=("f", k_f, False))
        tb_thr = threading.Thread(target=worker, args=("t", k_t, True))
        ta_thr.start()
        tb_thr.start()
        ta_thr.join(timeout=30.0)
        tb_thr.join(timeout=30.0)
        assert not ta_thr.is_alive() and not tb_thr.is_alive()
        assert results == {"f": 3, "t": 3}
        assert not store.pending and not store.stage1_pending

    # 3. Concurrent multi-threaded converge + proposals sharing one WindowStore matches sequential no-store.
    ref_fit = B.engine(ws).converge(X, "ref", B.team(1))
    canon_ref, _ = tie_rules.canonical_rows(ref_fit.rows)
    perm = np.array([1, 2, 0], dtype=np.int64)
    X_perm = np.ascontiguousarray(X[perm], np.int64)
    eng_c = B.engine(ws)
    with eng_c.component_store(16 << 20, 4 << 20) as store:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(eng_c.converge, X, "c1", B.team(2))
            f2 = pool.submit(eng_c.converge, X_perm, "c2", B.team(2))
            r1, r2 = f1.result(timeout=30.0), f2.result(timeout=30.0)
        assert not store.pending and not store.stage1_pending
    assert_array_equal(tie_rules.canonical_rows(r1.rows)[0], canon_ref)
    assert_allclose(float(r1.summary.F), float(ref_fit.summary.F), rtol=1e-9, atol=1e-10)
    assert_allclose(float(r2.summary.F), float(ref_fit.summary.F), rtol=1e-9, atol=1e-10)


def test_gains_dedup_single_and_multi_segment_and_dead_removal():
    """All 5 candidate_gains entry points agree across single- and multi-segment windows; item_dosages is gone."""
    assert not hasattr(gains, "item_dosages")
    assert "item_dosages" not in gains.__all__
    assert "haplotype_reconstruction.science.assembly.refinement.gains.item_dosages" not in overloads._SIGNATURES

    syn = B.make_component(44660, founders=3, blocks=6, sites=8, samples=10, extra_rows=2, uncalled=0.1)
    X = syn.component.rows.astype(np.int64)
    ws_full = B.workspace(syn, resident=True)
    ws_small = B.workspace(syn, resident=False, capacity=16)  # forces multi-segment splits (6*8=48 > 16)
    msg = B.messages(ws_full, X, lex=True)
    haps = msg["haps"]
    fwd, bwd, fcnt, bcnt, bscale = msg["fwd"], msg["bwd"], msg["fcnt"], msg["bcnt"], msg["bscale"]

    # Build 5 candidate moves spanning 1 to 4 blocks (crossing multiple 16-site segments).
    cands = [
        (0, 0, 1, [3]),
        (1, 0, 4, [4, 3, 1, 4]),
        (2, 1, 5, [3, 4, 2, 3]),
        (0, 2, 6, [4, 0, 3, 4]),
        (1, 3, 5, [3, 4]),
    ]
    n_c = len(cands)
    focal = np.array([c[0] for c in cands], dtype=np.int64)
    fb = np.array([c[1] for c in cands], dtype=np.int64)
    eb = np.array([c[2] for c in cands], dtype=np.int64)
    rows_list = [r for c in cands for r in c[3]]
    row_off = np.zeros(n_c + 1, dtype=np.int64)
    for i, c in enumerate(cands):
        row_off[i + 1] = row_off[i] + len(c[3])
    rows = np.array(rows_list, dtype=np.int64)
    scale_sum = np.array([bscale[a:c].sum(axis=0) for _, a, c, _ in cands], dtype=np.float64)
    f_start = np.ascontiguousarray(fwd[fb])
    g_start = np.ascontiguousarray(bwd[fb])
    g_end = np.ascontiguousarray(bwd[eb])
    fc_start = np.ascontiguousarray(fcnt[fb])
    gc_start = np.ascontiguousarray(bcnt[fb])
    gc_end = np.ascontiguousarray(bcnt[eb])

    win_full = ws_full.windows.view(3)
    ref_g = gains.candidate_gains(
        haps, ws_full.leaves, win_full, ws_full.offsets, f_start, g_start, focal, fb, eb, rows, row_off, g_end, scale_sum
    )
    ref_lg, ref_ls = gains.candidate_gains_lex(
        haps, ws_full.leaves, win_full, ws_full.offsets,
        f_start, fc_start, g_start, gc_start, focal, fb, eb, rows, row_off, g_end, gc_end, scale_sum,
    )
    # 1e-9/1e-10 tolerance covers reduction-order and segment-boundary floating differences.
    assert_allclose(ref_lg, ref_g, rtol=1e-9, atol=1e-10)

    rng = np.random.default_rng(44661)
    dirty_partial = rng.random((n_c, ws_full.samples)) < 0.45
    dirty_partial[0, :] = False  # one candidate completely clean
    for ws in (ws_full, ws_small):
        win = ws.windows.view(3)
        g_idx = gains.candidate_gains_indexed(
            haps, ws.leaves, win, ws.offsets, fwd, fb, bwd, fb, eb, focal, fb, eb, rows, row_off, scale_sum
        )
        assert_allclose(g_idx, ref_g, rtol=1e-9, atol=1e-10)
        lg_idx, ls_idx = gains.candidate_gains_lex_indexed(
            haps, ws.leaves, win, ws.offsets,
            fwd, fcnt, fb, bwd, bcnt, fb, eb, focal, fb, eb, rows, row_off, scale_sum,
        )
        assert_allclose(lg_idx, ref_lg, rtol=1e-9, atol=1e-10)
        assert_allclose(ls_idx, ref_ls, rtol=1e-9, atol=1e-10)

        sentinel = -12345.0
        buf = np.full_like(ref_g, sentinel)
        gains.candidate_gains_indexed_dirty(
            haps, ws.leaves, win, ws.offsets, fwd, fb, bwd, fb, eb, focal, fb, eb, rows, row_off, scale_sum,
            dirty_partial, buf,
        )
        assert_allclose(buf[dirty_partial], ref_g[dirty_partial], rtol=1e-9, atol=1e-10)
        # Exact-by-construction: clean entries are never written by candidate_gains_indexed_dirty.
        assert_array_equal(buf[~dirty_partial], np.full(int(np.sum(~dirty_partial)), sentinel))

        buf_none = np.full_like(ref_g, sentinel)
        gains.candidate_gains_indexed_dirty(
            haps, ws.leaves, win, ws.offsets, fwd, fb, bwd, fb, eb, focal, fb, eb, rows, row_off, scale_sum,
            np.zeros_like(dirty_partial), buf_none,
        )
        assert_array_equal(buf_none, np.full_like(ref_g, sentinel))

        buf_all = np.full_like(ref_g, sentinel)
        gains.candidate_gains_indexed_dirty(
            haps, ws.leaves, win, ws.offsets, fwd, fb, bwd, fb, eb, focal, fb, eb, rows, row_off, scale_sum,
            np.ones_like(dirty_partial), buf_all,
        )
        assert_allclose(buf_all, ref_g, rtol=1e-9, atol=1e-10)


def test_beam_dedup_potts_and_shared_template_parity():
    """Dense vs ragged Potts messages and beam_template vs _beam_template_shared agree."""
    syn = B.make_component(44670, founders=4, blocks=5, sites=6, samples=8, extra_rows=2)
    ws = B.workspace(syn)
    eng = B.engine(ws, polish=True)
    X = syn.component.rows.astype(np.int64)
    wb = eng.beam
    haps_b = np.ascontiguousarray(np.repeat(X, wb.bin_counts, axis=1), np.int64)
    emis_list = List(ws.emissions)
    dense_logs = beam.rank_table(emis_list, wb.bin_offsets, wb._max_pairs)
    col_off = np.zeros(haps_b.shape[1] + 1, dtype=np.int64)
    for b in range(ws.blocks):
        mp = int(beam.pair(len(ws.panels[b].inference) - 1, len(ws.panels[b].inference) - 1)) + 1
        for j in range(int(wb.bin_offsets[b]), int(wb.bin_offsets[b + 1])):
            col_off[j + 1] = col_off[j] + 1 + mp
    flat_logs, _ = beam.rank_table_ragged(emis_list, wb.bin_offsets, col_off)
    f_d, g_d = beam.potts_bin_messages(haps_b, dense_logs, wb.bin_offsets, wb.rho)
    f_r, g_r = beam.potts_bin_messages_ragged(haps_b, flat_logs, col_off, wb.bin_offsets, wb.rho)
    assert_allclose(f_r, f_d, rtol=1e-9, atol=1e-10)
    assert_allclose(g_r, g_d, rtol=1e-9, atol=1e-10)

    # beam_template vs _beam_template_shared on a 2-unit synthetic problem with K=3.
    rng = np.random.default_rng(44671)
    n, k, rmax, n_u = 6, 3, 4, 2
    first, second = objective.unordered_pairs(k)
    states = len(first)
    mp = int(beam.pair(rmax - 1, rmax - 1)) + 1
    logs = List()
    costs = List()
    cols = List()
    cands = List()
    st_list = List.empty_list(beam._BEAM_TABLE)
    for _ in range(n_u):
        lu = rng.uniform(-2.0, 2.0, size=(n, 2, 1 + mp))
        lu[:, :, 0] = 1.0
        cu = rng.uniform(0.01, 0.2, size=(n, 2))
        col = np.array([[0, 0], [1, 1], [2, 2]], dtype=np.int64)
        cand = np.array([[r, (r + 1) % rmax] for r in range(rmax)], dtype=np.int64)
        logs.append(lu)
        costs.append(cu)
        cols.append(col)
        cands.append(cand)
        st_list.append(beam._beam_state_tables(lu, col, first, second))
    fwd = rng.uniform(-3.0, 0.0, size=(n_u + 1, n, states))
    bwd = rng.uniform(-3.0, 0.0, size=(n_u + 1, n, states))
    groups = np.array([[0, 1], [1, 2]], dtype=np.int64)
    current = np.zeros((k, 2), dtype=np.int64)
    for focal in range(k):
        rd = beam.beam_template(
            logs, costs, states, cols, cands, first, second, focal, groups, fwd, bwd, 0, n_u, 8, current, 1e-9
        )
        rs = beam._beam_template_shared(
            logs, costs, states, cols, cands, first, second, focal, groups, fwd, bwd, 0, n_u, 8, current, 1e-9, st_list
        )
        assert_array_equal(rd[0], rs[0])
        assert_allclose(float(rd[1]), float(rs[1]), rtol=1e-9, atol=1e-10)


def test_objective_messages_and_count_dedup_parity():
    """Unified objective, messages (plain/lex/local), and count kernels preserve exact outputs."""
    syn = B.make_component(44680, founders=3, blocks=5, sites=6, samples=8, extra_rows=2, uncalled=0.1)
    ws = B.workspace(syn)
    X = syn.component.rows.astype(np.int64)
    m_plain = B.messages(ws, X, lex=False)
    m_lex = B.messages(ws, X, lex=True)
    for key in ("fwd", "bwd", "fscale", "bscale"):
        assert_allclose(m_lex[key], m_plain[key], rtol=1e-9, atol=1e-10)

    haps = m_plain["haps"]
    win = ws.windows.view(3)
    a, c = 1, 4
    s_lo, s_hi = int(ws.offsets[a]), int(ws.offsets[c])
    haps_local = np.ascontiguousarray(haps[:, s_lo:s_hi])
    fb_g = messages.forward_boundaries(haps, win, ws.offsets, m_plain["fwd"][a], a, c)
    fb_l = messages.forward_boundaries_local(haps_local, s_lo, win, ws.offsets, m_plain["fwd"][a], a, c)
    assert_allclose(fb_l, fb_g, rtol=1e-9, atol=1e-10)

    gperm = np.array([0, 2, 1, 5, 4, 3], dtype=np.int64)
    bc_g, sc_g = messages.backward_chain(haps, win, ws.offsets, m_plain["bwd"][c], gperm, a, c)
    bc_l, sc_l = messages.backward_chain_local(haps_local, s_lo, win, ws.offsets, m_plain["bwd"][c], gperm, a, c)
    assert_allclose(bc_l, bc_g, rtol=1e-9, atol=1e-10)
    assert_allclose(sc_l, sc_g, rtol=1e-9, atol=1e-10)

    # clamp_reverse vs clamp_reverse_lex, and update_messages vs update_messages_lex.
    entering = messages.boundary_costs(win, ws.offsets)
    cr = messages.clamp_reverse(m_plain["bwd"], entering)
    crl, _ = messages.clamp_reverse_lex(m_lex["bwd"], m_lex["bcnt"], entering)
    assert_allclose(crl, cr, rtol=1e-9, atol=1e-10)

    X2 = X.copy()
    X2[0, 2] = 3
    haps2 = objective.selected_alleles(ws.leaves, ws.offsets, X2)
    changed = np.array([False, False, True, False, False], dtype=np.bool_)
    fwd_u, bwd_u = m_plain["fwd"].copy(), m_plain["bwd"].copy()
    fs_u, bs_u = m_plain["fscale"].copy(), m_plain["bscale"].copy()
    messages.update_messages(haps2, win, ws.offsets, changed, fwd_u, bwd_u, fs_u, bs_u, True, 0, ws.samples)
    fwd_ul, bwd_ul = m_lex["fwd"].copy(), m_lex["bwd"].copy()
    fc_ul, bc_ul = m_lex["fcnt"].copy(), m_lex["bcnt"].copy()
    fs_ul, bs_ul = m_lex["fscale"].copy(), m_lex["bscale"].copy()
    messages.update_messages_lex(
        haps2, win, ws.offsets, changed, fwd_ul, bwd_ul, fc_ul, bc_ul, fs_ul, bs_ul, True, 0, ws.samples
    )
    assert_allclose(fwd_ul, fwd_u, rtol=1e-9, atol=1e-10)
    assert_allclose(bwd_ul, bwd_u, rtol=1e-9, atol=1e-10)

    # objective.score_direct vs score_switches_direct vs score_chunked, plus forward_sites_direct parity.
    sd = objective.score_direct(haps, win, 0, ws.samples)
    ss, sw_cnt = objective.score_switches_direct(haps, win, 0, ws.samples)
    sc = objective.score_chunked(haps, win, 0, ws.samples, 1 << 20)
    assert_allclose(ss, sd, rtol=1e-9, atol=1e-10)
    assert_allclose(sc, sd, rtol=1e-9, atol=1e-10)
    assert np.all(sw_cnt >= 0)

    first, second = objective.unordered_pairs(3)
    dos = objective.pair_dosages(haps, first, second, s_lo, s_hi)
    r_tab = np.zeros(len(first), dtype=np.float64)
    r_dir = np.zeros(len(first), dtype=np.float64)
    objective.forward_sites(r_tab, dos, s_lo, win, 0, s_lo, s_hi, np.empty(3), np.empty(7))
    objective.forward_sites_direct(r_dir, haps_local, s_lo, win, 0, s_lo, s_hi, np.empty(3), np.empty(7))
    assert_allclose(r_dir, r_tab, rtol=1e-9, atol=1e-10)

    # count.option_scores covering both rem >= 0 (R_b == target + 1) and rem < 0 (R_b != target + 1).
    # Every block has 5 rows (3 + 2): target = 4 triggers rem >= 0 (5 options), target = 2 triggers rem < 0 (1 option).
    for target in (4, 2):
        win_t = ws.windows.view(target)
        sigma, opt_off = count.option_scores(ws.leaves, ws.offsets, win_t, target)
        assert len(opt_off) == ws.blocks + 1
        assert sigma.shape == (int(opt_off[-1]), ws.samples)
        for b in range(ws.blocks):
            lo, hi = int(ws.offsets[b]), int(ws.offsets[b + 1])
            leaf = np.asarray(ws.leaves[b], dtype=np.int16)
            o0 = int(opt_off[b])
            subsets = [[r for r in range(5) if r != rem] for rem in range(5)] if target == 4 else [list(range(5))]
            for k_i, keep in enumerate(subsets):
                sub = leaf[keep]
                f_sub, s_sub = objective.unordered_pairs(len(keep))
                d_sub = objective.pair_dosages(np.ascontiguousarray(sub), f_sub, s_sub, 0, hi - lo)
                for smp in range(ws.samples):
                    row = np.zeros(len(f_sub), dtype=np.float64)
                    objective.forward_sites(row, d_sub, lo, win_t, smp, lo, hi, np.empty(len(keep)), np.empty(7))
                    assert_allclose(sigma[o0 + k_i, smp], float(np.max(row)), rtol=1e-9, atol=1e-10)
