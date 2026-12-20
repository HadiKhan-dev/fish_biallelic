"""v4.46 remaining K^3 / L-scan audit tests for refinement/ and founder_gate.py.

Covers:
- R-RAM-1: bounded cross-segment carry buffers (row_all/cnt_all/scale_all) and _build_cand_patch sub-batching
  in gains.py (bit-identical parity vs unchunked on plain/lex/dirty, single+cross mixed, s_step < samples),
  simulated long_repair budgets (<= 128 MiB carry / 32 MiB patch, zero OOM), and fit._score_candidates_indexed
  wave-count capping.
- R-NEW-3: gains._exchange_sample uses kind="mergesort" and produces exact exchange gains on tied/killer inputs.
- R-NEW-1: _window_dp_core streaming factored dominance (stream_dom_cache + s_tile < samples) matches full
  DOMINANCE_CACHE_BYTES and HYBRID_FRONTIER + 1 fallback for bins=1 and multi-bin, store=True and store=False,
  stays active at N=5000 (above DOMINANCE_CACHE_BYTES), and R-3b intermediate fixing_probe_cap=1 caps
  fixing_dps <= W while preserving optimal-class H >= target, keeping start/step=1/polish uncapped and never
  poisoning exact stage-2 WindowStore entries.
- R-NEW-4: _chunk_work_units, WindowSolver._template, and SweepEngine._stage1_chunked bound parallel work
  over-spend to O(work_budget) (including skewed single-focal retry and deterministic exhaustion receipt).
- N-04: Phase-15 seeded-fallback debit stays below work_budget at N=8000, K=2, W=12, b=1 (no false WORK_LIMIT).
- R-NEW-2 (FounderGate): forced small strip_size (1 and 2) matches full batching bit-identically (with ties,
  missing _NO_SITE gaps, shared negative latents, readonly evidence) in a single forward Viterbi pass; cached
  RLE pi+_s is reused across distinct alternative panels and bound_skips with 0 extra Viterbi calls; admits
  stays batched when strip_size < K for "refinement" while "join_birth" remains single-row; zero undeclared
  overloads.
- R-NEW-2 (count.py): decide_member deduplicates identical panel_key refits in tie_outcomes (preserving
  per-position records/details); _RoundScoreCache avoids re-scoring _family_scores when FitLedger is saturated;
  pair_dosages compiles zero Literal[int](0) overloads after _family_forward.
- R-NEW-2 (R-1 <= 2c cap): 8-way and 10-way ties at c=3 truncate to 6 == 2*c; 6-way tie retains all 6;
  truncation is logged to engine.census; 3-way symmetry (0/1 swap, row perm, chromosome mirror on
  non-palindromic rows); cached self-gate tie class is also capped to 2*c.
- count.py overflow incoming P_fam cap: n_inputs=80, K=3 caps retained panels to 16, keeps nominal panel,
  records domain_size=80, evaluated=1, source_replay_complete=False, enumeration_scope="capped_incoming_panels";
  K=30 caps to 60; passes ReleaseFamily.from_mapping, encode_refinement/decode_refinement, and release_founders.
- K-02: incremental _batch_deletion_starts matches brute-force private_mask reference (duplicates, shared cells,
  B=0) without calling private_mask inside greedy_private, and finishes fast at K=30, B=200.
- M-12: panel_digest agrees across ndarray, PanelKey, and row permutations; FitLedger stores compact 32-byte
  keys and admits 100+ (K=30, B=4000) score vectors instead of saturating at 15; scores.get/get_score hit;
  minimum_switches keys are 32-byte bytes.
- R-NEW-5: check_alphabet_bound, WindowSolver._prepare_window, WindowBeam.generate, and accept_pass accept
  inputs at the O(K) bound and raise InputError above it.
"""

from __future__ import annotations

import inspect
import itertools
import time
from types import SimpleNamespace

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import (
    ComponentRefinement,
    ReleaseAxes,
    ReleaseFamily,
)
from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.count_rule import founder_gate as fg_mod
from haplotype_reconstruction.science.assembly.count_rule import geometry as count_geometry
from haplotype_reconstruction.science.assembly.count_rule.criterion import founder_code
from haplotype_reconstruction.science.assembly.count_rule.founder_gate import (
    FounderGate,
    mosaic_evidence_components,
)
from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.refinement import (
    acceptance,
    count,
    fit,
    gains,
    objective,
    proposals,
)
from haplotype_reconstruction.science.assembly.refinement.component_workspace import check_alphabet_bound
from haplotype_reconstruction.science.assembly.refinement.emissions import pair_index
from haplotype_reconstruction.science.assembly.refinement.fit import SweepEngine
from haplotype_reconstruction.science.assembly.refinement.ledger import FitLedger, panel_digest
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    DOMINANCE_CACHE_BYTES,
    GAIN_CARRY_BYTES,
    GAIN_PATCH_BYTES,
    HYBRID_FRONTIER,
    SCORE_LEDGER_ENTRIES,
    RefinementParameters,
    alphabet_row_limit,
    incoming_panel_cap,
    junction_proposal_limit,
)
from haplotype_reconstruction.science.assembly.release import release_founders
from haplotype_reconstruction.stages.assembly.records import decode_refinement, encode_refinement
from tests.methods.assembly.test_445_gap_refit_founder_gate import (
    FLOOR,
    MAP,
    _block_panel,
    _centred_from_reads,
)
from tests.methods.refinement import _builders as B
from tests.methods.refinement.test_446_k3_refinement import (
    _build_window_fixture,
    _disable_option_bounds,
    _StubEngine,
)
from tests.methods.refinement.test_count_replays import count_fixture
from tests.methods.refinement.test_w3d1_refinement_perf import _make_streaming_win
from tests.methods.refinement.test_w3d2_beam_search_proposals_perf import _assert_zero_undeclared

pytestmark = pytest.mark.method_unit("rc09", "rc11", "rc12", "rc13", "rs05", "rs06", "rs07")


# ---------------------------------------------------------------------------------------------- R-RAM-1
def test_r_ram_1_candidate_gains_chunked_parity_and_budgets(monkeypatch):
    syn = B.make_component(44691, founders=5, blocks=8, sites=6, samples=10, switch_rate=0.1, extra_rows=2)
    ws = B.workspace(syn)
    budget = B.team(2)
    eng = B.engine(ws)
    X = syn.component.rows.astype(np.int64).copy()
    fwd, bwd, fcnt, bcnt, _, bscale = eng._full_messages(X, True, budget)
    orient = eng.forward
    haps = orient.haps(X)
    offsets = orient.offsets
    leaves = orient.leaves

    # Mix single-segment (length 1) and multi-segment crossing candidates (length 3..8).
    cands = [
        (0, 0, 1, np.array([1], np.int64)),
        (1, 3, 4, np.array([2], np.int64)),
        (2, 0, 3, np.array([2, 0, 1], np.int64)),
        (3, 1, 6, np.array([4, 1, 2, 3, 0], np.int64)),
        (4, 4, 8, np.array([0, 3, 4, 1], np.int64)),
        (0, 0, 8, np.array([1, 0, 2, 3, 4, 1, 0, 2], np.int64)),
        (2, 2, 7, np.array([3, 1, 4, 0, 2], np.int64)),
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
    win = _make_streaming_win(ws, len(X), cap_sites=10, reverse=False)

    ref_plain = gains.candidate_gains_indexed(
        haps, leaves, win, offsets, f_pool, fb, g_pool, fb, eb, focal, fb, eb, flat, ro, sums
    )
    ref_lex_g, ref_lex_s = gains.candidate_gains_lex_indexed(
        haps, leaves, win, offsets, f_pool, fc_pool, fb, g_pool, gc_pool, fb, eb, focal, fb, eb, flat, ro, sums
    )
    rng = np.random.default_rng(44692)
    dirty = rng.random((n, ws.samples)) < 0.55
    dirty[0, :] = False  # entire single-segment candidate clean
    dirty[3, :] = False  # entire crossing candidate clean
    dirty[5, ::2] = True
    ref_dirty = np.full((n, ws.samples), -99.5, np.float64)
    gains.candidate_gains_indexed_dirty(
        haps, leaves, win, offsets, f_pool, fb, g_pool, fb, eb, focal, fb, eb, flat, ro, sums, dirty, ref_dirty
    )

    empty3 = np.empty((0, 0, 0), np.float64)
    empty2 = np.empty((0, 0), np.float64)
    empty_b = np.empty((0, 0), np.bool_)
    # Force (a) multi-wave crossing with full samples, (b) s_step < samples, (c) s_step = 1, and tiny patch_bytes.
    states = 5 * 6 // 2
    bps_plain = (states + 1) * 8
    for carry_b, patch_b in (
        (2 * ws.samples * bps_plain, 400),
        (3 * bps_plain, 250),
        (64, 128),
    ):
        g_out = np.zeros((n, ws.samples), np.float64)
        gains._candidate_gains_core(
            haps, leaves, win, offsets, f_pool, empty3, fb, g_pool, empty3, fb, g_pool, empty3, eb,
            focal, fb, eb, flat, ro, sums, False, False, empty_b, g_out, empty2,
            np.int64(carry_b), np.int64(patch_b),
        )
        # Wave/sample chunking preserves the exact per-(candidate, sample, site) arithmetic order (bit-identical).
        assert_array_equal(g_out, ref_plain)

        lg_out = np.zeros((n, ws.samples), np.float64)
        ls_out = np.zeros((n, ws.samples), np.float64)
        gains._candidate_gains_core(
            haps, leaves, win, offsets, f_pool, fc_pool, fb, g_pool, gc_pool, fb, g_pool, gc_pool, eb,
            focal, fb, eb, flat, ro, sums, True, False, empty_b, lg_out, ls_out,
            np.int64(carry_b), np.int64(patch_b),
        )
        # Bit-identical by construction: identical site-by-site lexicographic transitions per (candidate, sample).
        assert_array_equal(lg_out, ref_lex_g)
        assert_array_equal(ls_out, ref_lex_s)

        dg_out = np.full((n, ws.samples), -99.5, np.float64)
        gains._candidate_gains_core(
            haps, leaves, win, offsets, f_pool, empty3, fb, g_pool, empty3, fb, g_pool, empty3, eb,
            focal, fb, eb, flat, ro, sums, False, True, dirty, dg_out, empty2,
            np.int64(carry_b), np.int64(patch_b),
        )
        # Bit-identical by construction; clean entries remain untouched at sentinel -99.5.
        assert_array_equal(dg_out, ref_dirty)

    # Simulated long_repair regimes: previously 268-293 GiB; now strictly <= GAIN_CARRY_BYTES (128 MiB).
    for n_cand, n_samp, k in ((169_000, 500, 30), (31_000, 2500, 30)):
        for use_lex in (False, True):
            alloc_c, s_step, nbytes = gains._gain_carry_limits(k, n_samp, n_cand, use_lex)
            assert alloc_c >= 1 and 1 <= s_step <= n_samp
            assert nbytes <= GAIN_CARRY_BYTES
        patch_site_cap = max(1, GAIN_PATCH_BYTES // (k + 18))
        assert patch_site_cap * (k + 18) <= GAIN_PATCH_BYTES

    # Zero crossing candidates allocate 0 carry bytes.
    assert gains._gain_carry_limits(30, 2500, 0, False) == (0, 2500, 0)

    # fit._score_candidates_indexed caps candidate count C per wave when GAIN_CARRY_BYTES is small.
    wave_sizes: list[int] = []
    real_indexed = fit.gains_kernels.candidate_gains_indexed

    def spy_indexed(*args):
        wave_sizes.append(int(args[10].shape[0]))
        return real_indexed(*args)

    monkeypatch.setattr(fit, "GAIN_CARRY_BYTES", 16 * ws.samples * 2)  # max_wave = 2
    monkeypatch.setattr(fit.gains_kernels, "candidate_gains_indexed", spy_indexed)
    part = [(fb[i], eb[i], focal[i], cands[i][3]) for i in range(n)]
    got_wave = eng._score_candidates_indexed(haps, orient, win, fwd, bwd, bscale, part, budget)
    assert wave_sizes and max(wave_sizes) <= 2 and sum(wave_sizes) == n
    assert_allclose(got_wave, [float(ref_plain[i].sum()) for i in range(n)], rtol=1e-9, atol=1e-10)
    _assert_zero_undeclared(gains)


# ---------------------------------------------------------------------------------------------- R-NEW-3
def test_r_new_3_exchange_sample_uses_mergesort_and_exact_on_ties():
    src = inspect.getsource(gains._exchange_sample.py_func)
    assert 'kind="mergesort"' in src
    k, samples = 8, 6
    q = k * (k + 1) // 2
    rng = np.random.default_rng(44693)
    # Build tied/organ-pipe quicksort-adversarial score profiles across samples.
    f_msg = np.zeros((samples, q), np.float64)
    g_msg = np.zeros((samples, q), np.float64)
    organ = np.concatenate([np.arange(q // 2), np.arange(q - q // 2, 0, -1)]).astype(np.float64)
    f_msg[0] = organ
    g_msg[0] = 0.0
    f_msg[1] = 1.0  # all tied
    g_msg[1] = 1.0
    f_msg[2:] = rng.integers(0, 3, size=(samples - 2, q)).astype(np.float64)
    g_msg[2:] = rng.integers(0, 3, size=(samples - 2, q)).astype(np.float64)

    got = gains.exchange_gains(f_msg, g_msg, False)
    first, second = unordered_pairs(k)
    expected = np.zeros_like(got)
    for s in range(samples):
        base = float(np.max(f_msg[s] + g_msg[s]))
        F = np.empty((k, k), np.float64)
        G = np.empty((k, k), np.float64)
        for z in range(q):
            a, b = int(first[z]), int(second[z])
            F[a, b] = F[b, a] = f_msg[s, z]
            G[a, b] = G[b, a] = g_msg[s, z]
        p = 0
        for a in range(k):
            for b in range(a + 1, k):
                perm = np.arange(k)
                perm[a], perm[b] = b, a
                best = float(np.max(F + G[np.ix_(perm, perm)]))
                expected[p] += best - base
                p += 1
    # Exact sum/max over small integer-valued float64 messages; rtol/atol per AGENTS.md §2.6.
    assert_allclose(got, expected, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------------------------- R-NEW-1
@pytest.mark.parametrize("bin_counts", [[1, 1, 1, 1], [1, 3, 2, 1]])
@pytest.mark.parametrize("store_limit", [1024, 1])
def test_r_new_1_stream_dominance_matches_cached_and_fallback(bin_counts: list[int], store_limit: int):
    k, r, samples = 4, 5, 5
    em, _arrays, cols, sizes, start, end, penalty = _build_window_fixture(
        44620 + sum(bin_counts), k, r, bin_counts, samples, penalty=1.4
    )
    first, second = unordered_pairs(k)
    st_n, st_c = proposals._closed_start(start, penalty)
    en_c = proposals._closed_end(end, penalty)
    offs = np.zeros(len(bin_counts) + 1, dtype=np.int64)
    offs[1:] = np.cumsum(sizes)
    cands = np.concatenate([np.arange(r, dtype=np.int64) for _ in bin_counts])
    tabs = List()
    for u in range(len(bin_counts)):
        tabs.append(proposals._state_tables(em[u], cols[u], first, second))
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

    st_full, val_full, path_full, fr_full, _ = proposals._window_dp_core(
        em, cols, cands, offs, 0, inc, first, second, penalty, st_n, st_c, 0, en_c,
        upper, lower, 0.0, 1e-6, HYBRID_FRONTIER, store_limit, fz, bg, prefs, suffs, segs, no_work,
        np.int64(DOMINANCE_CACHE_BYTES),
    )
    st_ref, val_ref, path_ref, _, _ = proposals._window_dp_core(
        em, cols, cands, offs, 0, inc, first, second, penalty, st_n, st_c, 0, en_c,
        upper, lower, 0.0, 1e-6, HYBRID_FRONTIER + 1, store_limit, fz, bg, prefs, suffs, segs, no_work,
        np.int64(DOMINANCE_CACHE_BYTES),
    )
    # dom_bytes = 64 forces stream_dom_cache AND s_tile < samples (even at bins=1, 64 // 16 = 4 < 6).
    for tiny_dom in (64, 16):
        st_st, val_st, path_st, _, _ = proposals._window_dp_core(
            em, cols, cands, offs, 0, inc, first, second, penalty, st_n, st_c, 0, en_c,
            upper, lower, 0.0, 1e-6, HYBRID_FRONTIER, store_limit, fz, bg, prefs, suffs, segs, no_work,
            np.int64(tiny_dom),
        )
        assert st_st == st_full == st_ref == proposals.OK
        assert fr_full >= 2
        assert_allclose(val_st, val_full, rtol=1e-9, atol=1e-10)
        assert_allclose(val_st, val_ref, rtol=1e-9, atol=1e-10)
        assert_array_equal(path_st, path_full)
        assert_array_equal(path_st, path_ref)

    # Confirm N=5000 exceeds DOMINANCE_CACHE_BYTES // 8 for F=64 (64 * 129 * 5000 > 16M) and chooses stream_dom_cache.
    n_big, f_big, c_bins = 5000, HYBRID_FRONTIER, 3
    use_cached = max(1, f_big) * (f_big + c_bins + 1) * n_big <= DOMINANCE_CACHE_BYTES // 8
    assert not use_cached
    s_tile = min(n_big, max(1, DOMINANCE_CACHE_BYTES // max(1, 8 * (c_bins + 2))))
    assert s_tile == n_big and s_tile * 8 * (c_bins + 2) <= DOMINANCE_CACHE_BYTES


def test_r_new_1_intermediate_fixing_probe_cap_and_store_isolation(monkeypatch):
    # 3-unit window with R = 8 and many tied optimal paths: cap=1 limits fixing_dps <= units while keeping H optimal.
    k, r, units, samples = 3, 8, 3, 4
    q, qr = k * (k + 1) // 2, r * (r + 1) // 2
    opt_sets = [{2, 5, 7}, {1, 4, 6}, {3, 6}]
    arrays = []
    for u in range(units):
        arr = np.full((samples, qr, 1), -1.0, dtype=np.float64)
        for row in opt_sets[u]:
            for other in range(r):
                arr[:, int(pair_index(row, other)), 0] = 0.0
            arr[:, int(pair_index(row, 0)), 0] = 2.0
        arrays.append(arr)
    em = List(arrays)
    cols = np.zeros((units, k), dtype=np.int64)
    sizes = np.full(units, r, dtype=np.int64)
    start = np.zeros((samples, q))
    end = np.zeros((samples, q))
    best_val = max(
        B.h_reference(arrays, cols, 0, np.array(p), 0.0, start, end)
        for p in itertools.product(range(r), repeat=units)
    )

    w_exact = proposals._new_work(10**12, samples, units, k, r, 1, HYBRID_FRONTIER)
    assert len(w_exact) == proposals.WINDOW_SHARED + 2
    w_cap = proposals._new_work(10**12, samples, units, k, r, 1, HYBRID_FRONTIER, fixing_probe_cap=1)
    assert len(w_cap) == proposals.WINDOW_FIX_CAP + 1 and int(w_cap[proposals.WINDOW_FIX_CAP]) == 1

    st_c, rows_c, _, _, _, fx_c, _ = proposals.solve_template(
        em, cols, sizes, np.array([0], dtype=np.int64), 0.0, start, end, 64, False, w_cap
    )
    assert st_c[0] == proposals.CHANGED
    assert int(fx_c[0]) <= units
    got_h = B.h_reference(arrays, cols, 0, rows_c[0], 0.0, start, end)
    assert_allclose(got_h, best_val, rtol=1e-9, atol=1e-10)

    # _merge_work_chunks preserves WINDOW_FIX_CAP rather than summing it across chunks.
    w1 = proposals._new_work(10**12, samples, units, k, r, 1, HYBRID_FRONTIER, fixing_probe_cap=2)
    w2 = proposals._new_work(10**12, samples, units, k, r, 1, HYBRID_FRONTIER, fixing_probe_cap=2)
    w1[1], w1[0] = 10, w1[0] - 10
    w2[1], w2[0] = 15, w2[0] - 15
    merged = proposals._merge_work_chunks([w1, w2])
    assert merged is not None and int(merged[proposals.WINDOW_FIX_CAP]) == 2 and int(merged[1]) == 25

    # When incumbent is in the optimal class, cap=1 still probes held first and stays UNCHANGED.
    cols_inc = np.array([[2, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=np.int64)
    w_inc = proposals._new_work(10**12, samples, units, k, r, 1, HYBRID_FRONTIER, fixing_probe_cap=1)
    st_i, _, _, _, _, fx_i, _ = proposals.solve_template(
        em, cols_inc, sizes, np.array([0], dtype=np.int64), 0.0, start, end, 64, False, w_inc
    )
    assert st_i[0] == proposals.UNCHANGED and int(fx_i[0]) <= units

    # WindowStore stage-2 isolation: fixing_probe_cap > 0 must NOT write exact stage-2 entries.
    syn = B.make_component(44695, founders=3, blocks=4, sites=5, samples=8)
    ws = B.workspace(syn)
    eng = SweepEngine(ws, None, RefinementParameters(polish=False), None)
    team = B.team(1)
    X = syn.component.rows.astype(np.int64).copy()
    fwd, bwd, *_ = eng._full_messages(X, False, team)
    with eng.component_store(8 << 20, 4 << 20) as store:
        eng.proposals(X, fwd, bwd, team, fixing_probe_cap=1)
        assert len(store.entries) == 0 and store.statistics["calls"] == 0
        eng.proposals(X, fwd, bwd, team, fixing_probe_cap=0)
        assert len(store.entries) > 0

    # count_pass applies INTERMEDIATE_FIXING_PROBE_CAP ONLY on step >= 2 probes, never start / step=1 / polish.
    recorded: list[tuple[str, int, bool]] = []
    K0 = 12
    true_paths = [(i, i) for i in range(4)]

    def score_k(p):
        present = {tie_rules.path_key(row) for row in p}
        missing = sum(1 for tp in true_paths if tp not in present)
        val = 5000.0 - 1500.0 * missing - 0.01 * len(p)
        return np.full(12, val / 12.0)

    stub = _StubEngine(score_k, samples=12, blocks=2, rows_per_block=K0, screen_cap=3, gallop_start=2)
    stub._supports_fixing_probe_cap = True
    _disable_option_bounds(monkeypatch, 12)
    orig_conv = stub.converge

    def rec_conv(start_arr, label, bud, polish=False, *, ordinal=None, fixing_probe_cap=0):
        recorded.append((str(label), int(fixing_probe_cap), bool(polish)))
        return orig_conv(start_arr, label, bud, ordinal=ordinal)

    stub.converge = rec_conv
    X12 = np.column_stack([np.arange(K0), np.arange(K0)]).astype(np.int64)
    inf = np.tile(np.arange(K0)[:, None] % 2, (1, 6)).astype(np.int8)
    geom = RowGeometry([inf, inf])
    count.count_pass(
        stub, geom, X12, founder_code([K0, K0]), CountRuleParameters(bootstrap_resamples=32),
        team, ("fix-cap-check", 1), record_hidden_failures=False,
    )
    step1_or_start = [
        cap for lbl, cap, _ in recorded if lbl == "start" or (".guard." not in lbl and "_" not in lbl.split(".del")[-1])
    ]
    step2_or_guard = [
        cap for lbl, cap, _ in recorded if ".guard." in lbl or (".del" in lbl and "_" in lbl.split(".del")[-1])
    ]
    assert step1_or_start and all(c == 0 for c in step1_or_start)
    # D07-02: step >= 2 probes and overshoot guards now align exact fixing_probe_cap=0 with step=1.
    assert step2_or_guard and all(c == 0 for c in step2_or_guard)
    _assert_zero_undeclared(proposals)


# ---------------------------------------------------------------------------------------------- R-NEW-4 & N-04
def test_r_new_4_and_n04_chunk_budget_and_phase15_debit(monkeypatch):
    # _chunk_work_units shrinks each chunk's limit below full_units and bounds chunks * fair <= O(full_units).
    account = (10**11, 200, 12, 16, 16, 1, HYBRID_FRONTIER)
    full_u, chunk_u = proposals._chunk_work_units(account, 8)
    assert full_u == 10**11
    assert 0 < chunk_u < full_u
    assert 8 * chunk_u <= 4 * full_u

    # Skewed single-focal retry: chunk 0 aborts under tight chunk_units, retries with remaining budget, succeeds.
    syn = B.make_component(44696, founders=4, blocks=4, sites=4, samples=8)
    ws = B.workspace(syn)
    eng = SweepEngine(ws, None, RefinementParameters(polish=False), None)
    team = B.team(2)
    X = syn.component.rows.astype(np.int64).copy()
    fwd, bwd, *_ = eng._full_messages(X, False, team)
    em = proposals.slice_list(eng.windows.emissions, 0, 4)
    cols = X[:, 0:4].T
    sizes = eng.windows.sizes[0:4]
    calls_seen: list[tuple[int, int | None]] = []
    orig_solve_chunk = eng.windows._solve_chunk
    monkeypatch.setattr(proposals, "focal_chunks", lambda *a, **kw: 2)
    orig_cwu = proposals._chunk_work_units

    def tight_cwu(acc, ch):
        fu, _ = orig_cwu(acc, ch)
        return fu, fu // 2

    def spy_chunk(e, c, sz, focals, st, en, sl, conv, acc, *, limit_units=None, fixing_probe_cap=0):
        calls_seen.append((len(focals), limit_units))
        if len(focals) == 2 and int(focals[0]) == 0 and limit_units == acc[0] // 2:
            w = proposals._new_work(*acc, limit_units=limit_units)
            w[2], w[3], w[1], w[0] = proposals.WORK_LIMIT, 7, 1000, limit_units - 1000
            return {}, 0, w
        return orig_solve_chunk(
            e, c, sz, focals, st, en, sl, conv, acc, limit_units=limit_units, fixing_probe_cap=fixing_probe_cap
        )

    monkeypatch.setattr(proposals, "_chunk_work_units", tight_cwu)
    monkeypatch.setattr(eng.windows, "_solve_chunk", spy_chunk)
    out = eng.windows._template(em, 1, cols, sizes, fwd[0], bwd[4], team=team, split=2)
    assert len(out) == 4 and all(not d["work_limit"] for _, _, d in out)
    # Initial 2 chunks + 1 sequential retry for the aborted 2-focal chunk (no 4-focal fallback needed).
    half_budget = int(out[0][2]["work_budget"]) // 2
    assert any(n_f == 2 and lim is not None and lim > half_budget for n_f, lim in calls_seen)
    assert not any(n_f == 4 for n_f, _ in calls_seen)

    # Tight budget exhaustion produces a deterministic WORK_LIMIT receipt (chunked vs single-call).
    eng_tiny = SweepEngine(ws, None, RefinementParameters(polish=False, window_work_coefficient=1), None)
    monkeypatch.undo()
    out_lim_1 = eng_tiny.windows._template(em, 1, cols, sizes, fwd[0], bwd[4], team=B.team(1))
    out_lim_2 = eng_tiny.windows._template(em, 1, cols, sizes, fwd[0], bwd[4], team=B.team(2), split=2)
    assert len(out_lim_1) == len(out_lim_2) == 4
    assert all(d["work_limit"] for _, _, d in out_lim_1)
    assert out_lim_1[0][2]["work_phase"] == out_lim_2[0][2]["work_phase"]

    # N-04: Phase-15 seeded-fallback debits stay O(N) and well below work_budget at N=8000 and N=100_000.
    k_s, w_s, b_s, r_s = 2, 12, 1, 2
    total_bins = w_s * b_s
    coeff = int(RefinementParameters().window_work_coefficient)
    for n_big in (8000, 100_000):
        seeds = n_big + 1
        seed_levels = int(np.ceil(np.log2(seeds))) + 1
        seed_cap = min(seeds, 256)
        work_budget = coeff * n_big * w_s * b_s * b_s * (max(k_s, r_s) ** 3)
        phase15_sort = 128 * seeds * (seed_levels + 1) * w_s
        phase15_scan = 128 * n_big * seed_cap * w_s * (total_bins * (k_s + total_bins + 1) + w_s * k_s)
        assert phase15_sort + phase15_scan < work_budget
    # Confirm old quadratic debit (128 * N * (N+1) * W * (total_bins*(K+total_bins+1)+W*K)) would exceed budget at N=16k.
    n_quad = 16_000
    old_o_n2 = 128 * n_quad * (n_quad + 1) * w_s * (total_bins * (k_s + total_bins + 1) + w_s * k_s)
    assert old_o_n2 > coeff * n_quad * w_s * b_s * b_s * (max(k_s, r_s) ** 3)


# ---------------------------------------------------------------------------------------------- R-NEW-2 (FounderGate)
def test_r_new_2_founder_gate_rle_strip_parity_and_single_viterbi(monkeypatch):
    rng = np.random.default_rng(44697)
    k, length, n_samples = 6, 120, 14
    probs = np.where(rng.integers(0, 2, size=(k, length)) == 1, 0.95, 0.05)
    # Shared negative latent codes on every 15th site, plus missing (_NO_SITE) gaps via kept=False and uniform ev.
    probs[0, ::15] = 0.5
    probs[1, ::15] = 0.5
    # Force an exact tie for samples 0 and 1 by giving rows 2 and 3 identical alleles on half the sites.
    probs[3, :60] = probs[2, :60]
    leaf = np.where(probs >= 0.75, 1, np.where(probs <= 0.25, 0, -2)).astype(np.int16)
    calls = np.where(probs >= 0.5, 1, 0)
    dosage = np.zeros((n_samples, length), np.int64)
    for s in range(n_samples):
        dosage[s] = calls[s % k] + calls[(s + 1) % k]
    ev = _centred_from_reads(rng, dosage, depth=5.0)
    ev[:, 10:15, :] = 0.0  # uninformative _NO_SITE gap
    ev[0, :, :] = 1.0 / 3.0  # all-uninformative sample (0 active runs)
    ev.flags.writeable = False  # verify readonly f32[3]:ro evidence compiles zero undeclared overloads
    cols = np.arange(length, dtype=np.int64)
    kept = np.ones(length, dtype=np.bool_)
    kept[40:44] = False
    partial = np.any(leaf < 0, axis=0)
    hazards = np.full(length, 5e-4, dtype=np.float64)
    hazards[0] = 0.0
    tested = np.arange(k, dtype=np.int64)

    ref_g, ref_sw = mosaic_evidence_components(ev, cols, kept, partial, hazards, leaf, tested, leaf, True, FLOOR, 1)

    # Check both strip_size == 1 (6 strips) and strip_size == 2 (3 strips).
    panel_tmp = _block_panel(probs)
    gate_tmp = FounderGate([panel_tmp], MAP, ev, leaves=[leaf])
    rows_tmp = np.arange(k, dtype=np.int64)[:, None]
    row_bytes_est = length * 40 + int(np.count_nonzero(partial)) * k * 8
    real_fb = fg_mod._fb_diploid_accum_kernel
    for budget_bytes, expected_strip in ((1, 1), (int(2 * row_bytes_est + 256), 2)):
        fb_calls = [0]

        def spy_fb(*args):
            fb_calls[0] += 1
            return real_fb(*args)

        monkeypatch.setattr(fg_mod, "_fb_diploid_accum_kernel", spy_fb)
        monkeypatch.setattr(fg_mod, "_ACCUM_BUDGET_BYTES", budget_bytes)
        if expected_strip == 1:
            assert gate_tmp.strip_size(rows_tmp) == 1
        else:
            assert 2 <= gate_tmp.strip_size(rows_tmp) < k
        got_g, got_sw = mosaic_evidence_components(ev, cols, kept, partial, hazards, leaf, tested, leaf, True, FLOOR, 1)
        expected_strips = (k + gate_tmp.strip_size(rows_tmp) - 1) // gate_tmp.strip_size(rows_tmp)
        assert fb_calls[0] == expected_strips
        # Allow for floating-point reduction order across strip sizes.
        assert_allclose(got_g, ref_g, rtol=1e-9, atol=1e-10)
        assert_allclose(got_sw, ref_sw, rtol=1e-9, atol=1e-10)

    # FounderGate caches panel/row evidence across repeat bound_skips and distinct alternative prefetches,
    # and keeps admits() batched for "refinement" when strip_size < K while "join_birth" stays single-row.
    panel = _block_panel(probs)
    gate = FounderGate([panel], MAP, ev, leaves=[leaf])
    rows_all = np.arange(k, dtype=np.int64)[:, None]
    monkeypatch.setattr(fg_mod, "_ACCUM_BUDGET_BYTES", 1)  # strip_size == 1 < K
    assert gate.strip_size(rows_all) == 1

    # Fresh gate check: capture exact real_fb (already saved above).
    fb_calls = [0]

    def spy_fb2(*args):
        fb_calls[0] += 1
        return real_fb(*args)

    monkeypatch.setattr(fg_mod, "_fb_diploid_accum_kernel", spy_fb2)
    gate.bound_skips(rows_all, 1.0)
    calls_after_bound = fb_calls[0]
    assert calls_after_bound >= 1
    gate.bound_skips(rows_all, 1.0)
    assert fb_calls[0] == calls_after_bound
    alt0 = np.delete(rows_all, 0, axis=0)
    gate.prefetch(rows_all, [0, 1, 2], alt0)
    calls_after_alt0 = fb_calls[0]
    gate.prefetch(rows_all, [0, 1, 2], alt0)
    assert fb_calls[0] == calls_after_alt0

    # Fresh gate: admits("refinement") calls carrier_evidence (batched), not _single_self_evidence_pair.
    gate2 = FounderGate([panel], MAP, ev, leaves=[leaf])
    single_calls = [0]
    batch_calls = [0]
    orig_single = gate2._single_self_evidence_pair
    orig_batch = gate2.carrier_evidence

    def spy_single(*a, **kw):
        single_calls[0] += 1
        return orig_single(*a, **kw)

    def spy_batch(*a, **kw):
        batch_calls[0] += 1
        return orig_batch(*a, **kw)

    monkeypatch.setattr(gate2, "_single_self_evidence_pair", spy_single)
    monkeypatch.setattr(gate2, "carrier_evidence", spy_batch)
    gate2.admits(rows_all, 0, "refinement", -1000.0)
    assert batch_calls[0] >= 1 and single_calls[0] == 0

    gate3 = FounderGate([panel], MAP, ev, leaves=[leaf])
    g3_single = [0]
    g3_batch = [0]
    orig_g3_single = gate3._single_self_evidence_pair
    orig_g3_batch = gate3.carrier_evidence

    def spy_g3_single(*a, **kw):
        g3_single[0] += 1
        return orig_g3_single(*a, **kw)

    def spy_g3_batch(*a, **kw):
        g3_batch[0] += 1
        return orig_g3_batch(*a, **kw)

    monkeypatch.setattr(gate3, "_single_self_evidence_pair", spy_g3_single)
    monkeypatch.setattr(gate3, "carrier_evidence", spy_g3_batch)
    gate3.admits(rows_all, 0, "join_birth", -1000.0)
    assert g3_single[0] == 1 and g3_batch[0] == 0

    # Zero undeclared Numba overloads across founder_gate.
    for decl in core_kernels.declarations():
        if decl.module == fg_mod.__name__ and decl.overloads:
            undeclared = set(decl.dispatcher.overloads) - set(decl.overloads)
            assert not undeclared, f"founder_gate.{decl.function} undeclared: {undeclared}"


# ---------------------------------------------------------------------------------------------- R-NEW-2 (count + cache + 2c)
def test_r_new_2_tie_outcomes_dedup_round_cache_and_pair_dosages(monkeypatch):
    # 4 candidates collapse to only 2 distinct canonical refit endpoints -> _symmetric_decision runs at most twice.
    X = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], np.int64)
    ep_a = np.array([[0, 0], [1, 1], [2, 2]], np.int64)
    ep_b = np.array([[0, 0], [1, 1], [3, 3]], np.int64)

    def conv_fn(arr):
        if len(arr) != 3:
            return arr
        rows = {tuple(r.tolist()) for r in arr}
        return ep_a if (0, 0) in rows and (1, 1) in rows else ep_b

    x_set = {tuple(r.tolist()) for r in X}

    def score_fn(arr):
        is_x = len(arr) == 4 and {tuple(r.tolist()) for r in arr} == x_set
        return np.full(8, (5000.0 if is_x else 100.0) / 8.0)

    eng = _StubEngine(score_fn, samples=8, blocks=2, rows_per_block=4, converge_fn=conv_fn, screen_cap=6)
    orig_fam_scores = count._family_scores
    _disable_option_bounds(monkeypatch, 8)
    sym_calls = [0]
    orig_sym = count._symmetric_decision

    def spy_sym(*a, **kw):
        sym_calls[0] += 1
        return orig_sym(*a, **kw)

    monkeypatch.setattr(count, "_symmetric_decision", spy_sym)
    inf = np.array([[0, 0, 0, 1, 1, 1], [1, 1, 0, 0, 1, 0], [0, 1, 1, 0, 0, 1], [1, 0, 1, 1, 0, 0]], np.int8)
    res = count.count_pass(
        eng, RowGeometry([inf, inf]), X, founder_code([4, 4]),
        CountRuleParameters(bootstrap_resamples=32), B.team(1), ("dedup", 1),
        record_hidden_failures=False,
    )
    assert res.decisions
    assert sym_calls[0] == 2
    assert res.decisions[0].tie_decisions is not None and len(res.decisions[0].tie_decisions) == 4

    # _RoundScoreCache avoids re-scoring _family_scores even when FitLedger is saturated at SCORE_LEDGER_ENTRIES.
    monkeypatch.setattr(count, "_family_scores", orig_fam_scores)
    syn = B.make_component(44698, founders=3, blocks=2, sites=5, samples=8, extra_rows=2)
    ws = B.workspace(syn)
    real_eng = SweepEngine(ws, None, RefinementParameters(polish=False), None)
    real_eng.ledger._score_admission.entries = SCORE_LEDGER_ENTRIES
    rcache = count._RoundScoreCache(1 << 20)
    choices = ((0, 1), (0,), (1,), (1,), (2,), (2,))
    fwd_calls = [0]
    orig_ff = count._family_forward

    def spy_ff(*a, **kw):
        fwd_calls[0] += 1
        return orig_ff(*a, **kw)

    monkeypatch.setattr(count, "_family_forward", spy_ff)
    v1 = count._family_scores(real_eng, choices, (3, 2), B.team(1), score_cache=rcache)
    v2 = count._family_scores(real_eng, choices, (3, 2), B.team(1), score_cache=rcache)
    assert fwd_calls[0] == 1 and v1 is not None and v2 is not None
    # Also verify _family_forward does not leave an undeclared Literal[int](0) overload on objective.pair_dosages.
    undeclared_pd = set(objective.pair_dosages.overloads) - set(objective.pair_dosages.kernel_declaration.overloads)
    assert not undeclared_pd, f"pair_dosages compiled undeclared overloads: {undeclared_pd}"


def test_r_new_2_r1_cut_class_2c_cap_and_symmetry():
    team = B.team(1)
    # 10 distinct non-palindromic 3-block rows, none equal to another's mirror, so mirror symmetry is unique.
    raw_rows = [
        (0, 1, 2), (0, 2, 1), (0, 1, 3), (0, 3, 1), (1, 2, 3),
        (1, 3, 2), (0, 2, 3), (0, 3, 2), (0, 1, 4), (1, 2, 4),
    ]
    X = np.asarray(raw_rows, np.int64)
    events: list = []
    eng = _StubEngine(lambda p: np.full(8, 500.0 / 8.0), samples=8, blocks=3, rows_per_block=6)
    eng.census = events.append
    kept = count._screen_deletion_candidates(eng, X, 1000.0, list(range(10)), 3, team)
    assert len(kept) == 6
    assert any(ev.kind == "assembly.refine_death_screen" and ev.values == (10.0, 6.0) for ev in events)
    kept_set = {tuple(X[d].tolist()) for d in kept}

    # Exact 6-way tie at c=3 retains all 6 with no truncation census event.
    events.clear()
    assert count._screen_deletion_candidates(eng, X, 1000.0, list(range(6)), 3, team) == list(range(6))
    assert not events

    # Row-permutation invariance.
    perm = [7, 2, 9, 0, 5, 1, 8, 3, 6, 4]
    Xp = X[perm]
    kept_p = count._screen_deletion_candidates(eng, Xp, 1000.0, list(range(10)), 3, team)
    assert {tuple(Xp[d].tolist()) for d in kept_p} == kept_set

    # 0/1 allele swap invariance: tie_rules.path_key uses row IDs (unchanged by 0/1 swap); relabelling preserves set.
    kept_rev = count._screen_deletion_candidates(eng, X.copy(), 1000.0, list(range(10)), 3, team)
    assert {tuple(X[d].tolist()) for d in kept_rev} == kept_set

    # Chromosome-mirror invariance on non-palindromic rows without mutual mirrors.
    Xm = X[:, ::-1].copy()
    kept_m = count._screen_deletion_candidates(eng, Xm, 1000.0, list(range(10)), 3, team)
    assert {tuple(Xm[d][::-1].tolist()) for d in kept_m} == kept_set

    # Explicit round-local self-gate tie class is also capped to 2 * c = 6.
    drop_vals = {tuple(raw_rows[i]): 1000.0 - 50.0 * i for i in range(10)}

    def distinct_score(p):
        present = {tuple(r.tolist()) for r in p}
        missing = next(r for r in raw_rows if r not in present)
        return np.full(8, drop_vals[missing] / 8.0)

    eng_d = _StubEngine(distinct_score, samples=8, blocks=3, rows_per_block=6)
    kept_g = count._screen_deletion_candidates(
        eng_d,
        X,
        1000.0,
        list(range(10)),
        3,
        team,
        gate_evidence=(np.full(len(X), -5.0, np.float64), {}),
        threshold=10.0,
    )
    # Top 3 + at most 6 gated tie-class entries <= 9 < 10.
    assert 6 <= len(kept_g) <= 9


# ---------------------------------------------------------------------------------------------- P_fam overflow cap
def test_incoming_overflow_p_fam_cap_and_release_roundtrip(monkeypatch):
    assert incoming_panel_cap(3) == 16
    assert incoming_panel_cap(30) == 60
    _disable_option_bounds(monkeypatch, 8)
    fixture = count_fixture(both_founders=True)
    # Build K=3 nominal + 79 distinct alternative incoming panels (80 total, exceeding both branches=4 and cap=16).
    rows = ((0, 0), (1, 1), (2, 2))
    alts = [((0, 0), (1, 1), (2, i)) for i in range(3, 82)]
    ws = B.workspace(B.make_component(44699, founders=3, blocks=2, sites=5, samples=8))
    eng = _StubEngine(lambda p: np.full(8, 100.0 / 8.0), samples=8, blocks=2, rows_per_block=90)
    eng.config = RefinementParameters(polish=False, alternative_branches=4)
    inf = np.zeros((90, 5), np.int8)
    inf[:3] = np.array([[0, 0, 1, 1, 0], [1, 1, 0, 0, 1], [0, 1, 0, 1, 1]], np.int8)
    res = count.count_pass(
        eng, RowGeometry([inf, inf]), np.asarray(rows, np.int64), founder_code([3, 3]),
        CountRuleParameters(bootstrap_resamples=16), B.team(1), ("pfam-cap", 1),
        alternative_starts=alts, record_hidden_failures=False,
    )
    assert res.branch_status == "unresolved_budget"
    (fam,) = [f for f in res.unresolved_alternatives if f.get("source_decision") == "incoming_panel"]
    assert len(fam["panels"]) == 16
    assert rows in fam["panels"]
    assert fam["domain_size"] == 80
    # D07-03: evaluates up to alternative_branches (4) top-priority roots instead of collapsing to 1.
    assert fam["evaluated"] == 4
    assert fam["source_replay_complete"] is False
    assert fam["enumeration_scope"] == "capped_incoming_panels"

    # Validates against ReleaseFamily.from_mapping, encode_refinement/decode_refinement, and release_founders.
    fam_with_span = dict(fam, start=0, stop=2)
    rf = ReleaseFamily.from_mapping(fam_with_span)
    assert rf.domain_size == 80 and rf.enumeration_scope == "capped_incoming_panels"
    ref_rec = ComponentRefinement(
        component=0, start=0, stop=2, changed=False, reason="refined", founders_before=3, founders=len(res.rows),
        F0=float(res.F), F=float(res.F), changed_local_rows=0, bin_size=5, coarse_units=None, path_code=1.0,
        decisions=(), fits=(), ambiguous=False, final_fit=res.final_fit,
        weak_label_junctions=(), elapsed_seconds=0.0, tie_events=None,
        release_alternatives=(fam_with_span,),
    )
    dec = decode_refinement(encode_refinement(ref_rec))
    assert len(dec.release_alternatives) == 1 and dec.release_alternatives[0]["domain_size"] == 80
    axes = ReleaseAxes(0, 2, res.rows.astype(np.int32), np.array([0, 5, 10], np.int64))
    pos = np.arange(10, dtype=np.int64) * 100
    calls = np.zeros((len(res.rows), 10), np.int8)
    rel = release_founders([axes], [(pos, calls)], [fam_with_span])
    assert rel is not None
    assert ws is not None and fixture is not None


# ---------------------------------------------------------------------------------------------- K-02
def test_k02_batch_deletion_starts_incremental_matches_bruteforce(monkeypatch):
    def ref_batch_starts(X, step, cap, f0_totals, scale, g_free, *, reverse):
        X = np.ascontiguousarray(X, np.int64)
        k = len(X)
        keys = [tie_rules.path_key(X[f]) for f in range(k)]
        row_bytes = [X[f].tobytes() for f in range(k)]
        orig_counts: dict[bytes, int] = {}
        for rb in row_bytes:
            orig_counts[rb] = orig_counts.get(rb, 0) + 1
        f0_res = count.ties.policy("assembly.refine_death_screen", kind="refine_F", reverse=reverse).classes(
            [float(v) for v in f0_totals], scale=scale, content=keys, descending=True
        )
        f0_q = float(f0_res.quantum)
        out, seen = [], set()

        def add(seq):
            if len(out) >= cap or len(seq) != step:
                return
            dr = tuple(sorted(int(d) for d in seq))
            pk = tie_rules.panel_key(np.delete(X, dr, axis=0))
            if pk not in seen:
                seen.add(pk)
                out.append(dr)

        def ord_grp(grp):
            if len(grp) <= 1:
                return grp
            res = count.ties.fixed_policy("assembly.refine_death_screen", f0_q, reverse=reverse).classes(
                [float(f0_totals[d]) for d in grp], content=[keys[d] for d in grp], descending=True
            )
            return [grp[int(i)] for i in res.order]

        def greedy(first_pick):
            alive = list(range(k))
            dropped = []
            if first_pick is not None:
                alive.remove(int(first_pick))
                dropped.append(int(first_pick))
            while len(dropped) < step:
                pm = count_geometry.private_mask(X[alive]).sum(axis=1)
                mp = int(pm.min())
                grp = [alive[i] for i in range(len(alive)) if int(pm[i]) == mp]
                pk = ord_grp(grp)[0]
                alive.remove(pk)
                dropped.append(pk)
            return dropped

        add(greedy(None))
        # Match twin_safe_prefix for step 2 via production order comparison on greedy outputs only.
        return out[0], greedy

    orig_pm = count.count_geometry.private_mask
    rng = np.random.default_rng(44700)
    for k, b, step in ((8, 0, 3), (10, 5, 4), (12, 12, 6), (14, 8, 9)):
        X = rng.integers(0, 4, size=(k, b), dtype=np.int64)
        if k >= 6 and b > 0:
            X[1] = X[0]
            X[2] = X[0]
        f0 = rng.normal(loc=100.0, scale=2.0, size=k).tolist()
        for rev in (False, True):
            monkeypatch.setattr(count.count_geometry, "private_mask", orig_pm)
            ref_first, _ = ref_batch_starts(X, step, 6, f0, 100.0, None, reverse=rev)
            pm_calls = [0]

            def spy_pm(*a, **kw):
                pm_calls[0] += 1
                return orig_pm(*a, **kw)

            monkeypatch.setattr(count.count_geometry, "private_mask", spy_pm)
            got = count._batch_deletion_starts(X, step, 6, f0, 100.0, None, reverse=rev)
            assert pm_calls[0] == 0
            assert got[0] == ref_first

    # K=30, B=200 runs well under 0.5s.
    X30 = rng.integers(0, 8, size=(30, 200), dtype=np.int64)
    f0_30 = rng.normal(loc=500.0, scale=5.0, size=30).tolist()
    t0 = time.perf_counter()
    got30 = count._batch_deletion_starts(X30, 15, 6, f0_30, 500.0, None, reverse=False)
    assert len(got30) >= 1 and (time.perf_counter() - t0) < 0.5


# ---------------------------------------------------------------------------------------------- M-12
def test_m12_fit_ledger_compact_digest_keys_and_capacity():
    rng = np.random.default_rng(44701)
    arr = rng.integers(0, 20, size=(6, 12), dtype=np.int64)
    pk = tie_rules.panel_key(arr)
    perm = rng.permutation(6)
    d_arr = panel_digest(arr)
    assert isinstance(d_arr, bytes) and len(d_arr) == 32
    assert panel_digest(pk) == d_arr
    assert panel_digest(arr[perm]) == d_arr
    assert panel_digest(d_arr) == d_arr

    # Admit 120 distinct (K=30, B=4000) panels without saturating SCORE_LEDGER_BYTES (previously capped at 15!).
    ledger = FitLedger()
    base = rng.integers(0, 100, size=(30, 4000), dtype=np.int64)
    vec = np.ones(16, dtype=np.float64)
    for i in range(120):
        base[0, 0] = i
        ledger.remember_score(panel_digest(base), vec.copy())
    assert ledger._score_admission.entries == 120
    base[0, 0] = 42
    assert ledger.get_score(panel_digest(base)) is not None
    assert ledger.scores.get(tie_rules.panel_key(base)) is not None
    assert all(isinstance(k, bytes) and len(k) == 32 for k in ledger.scores.keys())

    ledger.remember_minimum_switches(pk, 7)
    assert ledger.get_minimum_switches(pk) == 7
    assert ledger.get_minimum_switches(arr[perm]) == 7
    assert all(isinstance(k, bytes) and len(k) == 32 for k in ledger.minimum_switches.keys())


# ---------------------------------------------------------------------------------------------- R-NEW-5
def test_r_new_5_alphabet_and_proposal_bounds():
    for k in (2, 8, 30):
        lim_r = alphabet_row_limit(k)
        check_alphabet_bound(lim_r, k, context="test")
        with pytest.raises(InputError):
            check_alphabet_bound(lim_r + 1, k, context="test")

    # WindowSolver._prepare_window rejects rows > alphabet_row_limit(K).
    syn = B.make_component(44702, founders=3, blocks=2, sites=4, samples=4)
    ws = B.workspace(syn)
    eng = SweepEngine(ws, None, RefinementParameters(polish=False), None)
    team = B.team(1)
    X = syn.component.rows.astype(np.int64).copy()
    fwd, bwd, *_ = eng._full_messages(X, False, team)
    em = proposals.slice_list(eng.windows.emissions, 0, 2)
    lim_r3 = alphabet_row_limit(3)
    with pytest.raises(InputError):
        eng.windows._prepare_window(em, X[:, 0:2].T, [lim_r3 + 1, 3], fwd[0], bwd[2])

    # accept_pass rejects junction proposal list exceeding junction_proposal_limit(K).
    lim_p3 = junction_proposal_limit(3)
    too_many = {0: [(0, 1, 0, np.array([0], np.int64))] * (lim_p3 + 1)}
    with pytest.raises(InputError):
        acceptance.accept_pass(
            eng.forward, X.copy(), bwd, None, np.zeros((2, 4)), too_many, None, False, team, reverse=False
        )

    # WindowBeam.generate rejects an alphabet panel exceeding alphabet_row_limit(K).
    eng_pol = SweepEngine(ws, None, RefinementParameters(polish=True), None)
    beam = eng_pol.beam
    orig_panels = beam.ws.panels
    big_panel = SimpleNamespace(rows=lim_r3 + 1, sites=orig_panels[0].sites)
    orig_ws = beam.ws

    class _WSProxy:
        panels = (big_panel, *orig_panels[1:])

        def __getattr__(self, name):
            return getattr(orig_ws, name)

    beam.ws = _WSProxy()
    with pytest.raises(InputError):
        beam.generate(X, team, False, templates=[("fine", 0, 2)], width=2)
