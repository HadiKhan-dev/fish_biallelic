"""Focused regression tests for v4.47.0 Wave 2c secondary LINEAR-RAM fixes (I47-13a).

Covers all 10 assigned items without changing scientific outputs:
1. guard.py: exact CSR storage in _path_switch_events_impl (no n * max_ev padding on >64 overflow),
   2-bit route packing parity, and _trace_sample_batch scratch bounding (<= 256 MiB at width=1M, K=30).
2. polish_cache.py: byte-bounded LRU _beam_window_meta on both PolishStores and PolishShare across K.
3. acceptance.py: gain_cache / gain_cache_bytes / gain_cache_slots bounded to <= 256 MiB per orientation
   (power of two, floor 64 slots) with exact hit/miss semantics.
4. count.py: _coupled_deletion_bound_excludes & deletion_bound_excludes subset/chunk parity (no full
   view.rows copies), _block_endpoints_samples / _pigeonhole_block_scores_samples parity, and
   _HeldRecords thread-safety + superseded intermediate pruning on .done + discard() cleanup.
5. ledger.py: _FitTokenDict digesting PanelKey tokens in FitLedger.fits / inflight / chosen_panels /
   forced_panels (and _HeldFits.local) without retaining raw nested PanelKey tuples, preserving 2/3-tuple
   arity and branch/confirm/discard compatibility.
6. seeded_search.py: sample-chunked _search_emissions_impl matches unchunked search_emissions across
   chunk sizes (cs=1, 2, 3) and both reverse=False/True, with zero undeclared overloads.
7. exchange.py: in-place _remap_states_inplace in paint() matches un-remapped/reference state mapping,
   preserves -1, avoids extra full-size temporaries, and has zero undeclared overloads.
8. count_rule/founder_gate.py: working_bytes accounts for _step_c_cache (<= 64 MiB) and 5 bounded
   result-dict LRUs (<= 192 MiB), stays monotonic, stays < 2 GiB at (1M, 31, 76), and preserves
   small-span samples= bounds.
9. count_rule/criterion.py: deletion_bound_excludes skips copy when order is identity, chunks column
   gathering across blocks via _summed_optimum(..., cols=...), and supports sample_indices=.
10. hierarchy/costs.py: batch_memory_bytes matches certify.forwards_budget_bytes metadata term,
    proposals._NOVELTY_CHUNK_BYTES, BIRTH_SETS * certify._BIRTH_CACHE_BYTES, tensor_budget_mb
    for objective.painting_both, and POOL_EXTENDED_DOUBLINGS + concurrent refit_seeds scratch.
"""

from __future__ import annotations

import math
import threading
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest
from numba.typed import List as NumbaList
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinSettings, JoinTask
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.assembly import exchange
from haplotype_reconstruction.science.assembly.count_rule import criterion, founder_gate
from haplotype_reconstruction.science.assembly.count_rule.parameters import BIRTH_SETS, CountRuleParameters
from haplotype_reconstruction.science.assembly.hierarchy.costs import POOL_BYTES_PER_PATH_PAIR, batch_memory_bytes
from haplotype_reconstruction.science.assembly.join import certify as join_certify
from haplotype_reconstruction.science.assembly.join import proposals as join_proposals
from haplotype_reconstruction.science.assembly.join.search import FORWARDS_KEPT
from haplotype_reconstruction.science.assembly.parameters import (
    JoinParameters,
    LinkerParameters,
    POOL_EXTENDED_DOUBLINGS,
    POOL_QUOTA_DOUBLINGS,
)
from haplotype_reconstruction.science.assembly.refinement import (
    acceptance,
    count,
    guard,
    ledger,
    polish_cache,
    seeded_search,
)
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.stages.assembly.storage import Windows
from tests.methods.refinement import _builders as B

# Continuous tolerance well above float64 ULP/reassociation drift (~1e-13) and well below scientific scale (AGENTS.md §2.6).
FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)


_COMPILED_BEFORE: dict[tuple[str, str], frozenset] = {}


@pytest.fixture(scope="module", autouse=True)
def _signatures_compiled_before_this_module():
    """Signatures each declared kernel had compiled before this module's first test ran in this process.

    Other test modules call kernels directly with argument types production never passes; without this snapshot
    the overload checks below depended on which tests had run earlier in the same process (as in test_447_ref_a)."""
    _COMPILED_BEFORE.clear()
    _COMPILED_BEFORE.update({(d.module, d.function): frozenset(d.dispatcher.signatures) for d in declarations()})
    yield


def _assert_zero_undeclared(module) -> None:
    for decl in declarations():
        if decl.module != module.__name__ or not decl.overloads:
            continue
        before = _COMPILED_BEFORE.get((decl.module, decl.function), frozenset())
        undeclared = set(decl.dispatcher.signatures) - set(decl.overloads) - before
        assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"


# --------------------------------------------------------------------------- 1. guard.py
def test_guard_csr_overflow_no_dense_padding_and_scratch_batch():
    # _trace_sample_batch bounds 2-bit packed scratch at width=1M, K=30 (Q=465) to <= 256 MiB.
    k30, q30 = 30, 30 * 31 // 2
    route_cols = (q30 + 3) >> 2
    per_sample = 1_000_000 * (route_cols + 2 * k30 + 16)
    batch = int(guard._trace_sample_batch.py_func(1_000_000, k30, q30, guard._TRACE_SCRATCH_BUDGET_BYTES))
    assert batch >= 1
    assert batch * per_sample <= guard._TRACE_SCRATCH_BUDGET_BYTES
    # Narrow window allows wide concurrency without throttling.
    assert int(guard._trace_sample_batch.py_func(1_000, k30, q30, guard._TRACE_SCRATCH_BUDGET_BYTES)) >= 1000

    # Construct K=3, L=480, S=20 where only sample 0 has >64 switches and samples 1..19 have 0.
    k, length, n_samples = 3, 480, 20
    haps = np.zeros((k, length), dtype=np.int16)
    haps[1, :] = 1
    haps[2, ::2] = 1
    ev = np.full((n_samples, length, 3), 0.01, dtype=np.float32)
    for j in range(length):
        ev[0, j, 0 if (j // 6) % 2 == 0 else 1] = 2.98
        ev[1:, j, 0] = 2.98
    kept = np.ones(length, dtype=np.bool_)
    partial = np.zeros(length, dtype=np.bool_)
    hazards = np.full(length, 0.5, dtype=np.float64)
    hazards[0] = 0.0
    win = Windows(ev, kept, partial, hazards, resident=True, capacity=length).view(k)
    leaves = NumbaList([haps])
    offsets = np.array([0, length], dtype=np.int64)
    q = k * (k + 1) // 2
    zeros = np.zeros((n_samples, q), dtype=np.float64)
    rows = np.array([0], dtype=np.int64)
    s_ids = np.arange(n_samples, dtype=np.int64)
    suf_perm = np.arange(k, dtype=np.int64)

    st_c, en_c, tot_c, cnt_c, ev_off, ev_flat, cost_flat = guard._path_switch_events_impl(
        haps, leaves, win, offsets, zeros, zeros, zeros, zeros, 0, 1, s_ids, -1, 0, 0, rows, False, np.int64(2), suf_perm
    )
    assert int(cnt_c[0]) > guard._EVENT_INITIAL_CAP
    assert int(cnt_c[1:].sum()) == 0
    # CSR length equals exact sum(counts), strictly smaller than dense n * max_ev.
    assert ev_off.shape == (n_samples + 1,)
    assert int(ev_off[-1]) == int(cnt_c.sum())
    assert ev_flat.shape == (int(cnt_c.sum()), 3)
    assert cost_flat.shape == (int(cnt_c.sum()),)
    assert ev_flat.shape[0] < n_samples * int(cnt_c[0])
    assert_allclose(float(cost_flat[: int(cnt_c[0])].sum()), float(tot_c[0]), **FLOAT_TOL)

    # Empty sample array returns valid CSR offset array [0].
    empty_s = np.empty(0, dtype=np.int64)
    ez = np.zeros((0, q), dtype=np.float64)
    _, _, _, cnt_e, off_e, ev_e, co_e = guard._path_switch_events_impl(
        haps, leaves, win, offsets, ez, ez, ez, ez, 0, 1, empty_s, -1, 0, 0, rows, False, np.int64(2), suf_perm
    )
    assert cnt_e.shape == (0,) and off_e.tolist() == [0] and ev_e.shape == (0, 3) and co_e.shape == (0,)

    # Public dense wrapper matches CSR entries and keeps 6-tuple dense shape contract.
    for rev in (False, True):
        st_d, en_d, tot_d, cnt_d, ev_d, co_d = guard.path_switch_events(
            haps, leaves, win, offsets, zeros, zeros, zeros, zeros, 0, 1, s_ids, -1, 0, 0, rows, rev
        )
        st_r, en_r, tot_r, cnt_r, off_r, flat_r, cflat_r = guard._path_switch_events_impl(
            haps, leaves, win, offsets, zeros, zeros, zeros, zeros, 0, 1, s_ids, -1, 0, 0, rows, rev, np.int64(2), suf_perm
        )
        assert_array_equal(st_d, st_r)
        assert_array_equal(en_d, en_r)
        assert_array_equal(cnt_d, cnt_r)
        assert_allclose(tot_d, tot_r, **FLOAT_TOL)
        assert ev_d.shape == (n_samples, int(cnt_d[0]), 3)
        for i in range(n_samples):
            o0, o1 = int(off_r[i]), int(off_r[i + 1])
            assert_array_equal(ev_d[i, : int(cnt_d[i])], flat_r[o0:o1])
            assert_allclose(co_d[i, : int(cnt_d[i])], cflat_r[o0:o1], **FLOAT_TOL)
    _assert_zero_undeclared(guard)


# --------------------------------------------------------------------------- 2. polish_cache.py
def test_polish_cache_beam_window_meta_lru_bounded():
    n_samples, n_bins = 64, 4
    wb = SimpleNamespace(
        n_samples=n_samples,
        bin_offsets=np.array([0, 2, 4], dtype=np.int64),
        informative=np.ones((n_samples, n_bins), dtype=np.bool_),
        rho=np.full((n_samples, n_bins), 0.1, dtype=np.float64),
    )
    entry_bytes = 256 + n_samples * (8 + 8)
    limit = 2 * entry_bytes + 16

    # Standalone PolishStores LRU eviction across distinct K/states.
    stores = polish_cache.PolishStores(beam=wb, meta_limit=limit)
    a1, c1 = stores._beam_window("fine", 0, 1, 6)
    stores._beam_window("fine", 0, 1, 10)
    # Refresh states=6 recency so states=10 is evicted when states=15 arrives.
    a1_hit, c1_hit = stores._beam_window("fine", 0, 1, 6)
    assert a1_hit is a1 and c1_hit is c1
    stores._beam_window("fine", 0, 1, 15)
    assert ("fine", 0, 1, 6) in stores._beam_window_meta
    assert ("fine", 0, 1, 15) in stores._beam_window_meta
    assert ("fine", 0, 1, 10) not in stores._beam_window_meta
    assert stores._beam_window_meta_bytes <= limit

    # Evicted entry recomputes identically.
    a2_ref, c2_ref = polish_cache.PolishStores(beam=wb)._beam_window("fine", 0, 1, 10)
    a2_re, c2_re = stores._beam_window("fine", 0, 1, 10)
    assert_array_equal(a2_re, a2_ref)
    assert_allclose(c2_re, c2_ref, **FLOAT_TOL)

    # PolishShare LRU eviction + clear() + limit=0 (no entry retained).
    share = polish_cache.PolishShare(limit=limit)
    assert share._beam_window_meta_limit == limit
    s_a = polish_cache.PolishStores(beam=wb)
    s_a.share = share
    for st in (3, 6, 10, 15, 21):
        s_a._beam_window("fine", 0, 1, st)
        assert share._beam_window_meta_bytes <= limit
        assert len(share._beam_window_meta) <= 2
    share.clear()
    assert len(share._beam_window_meta) == 0 and share._beam_window_meta_bytes == 0

    zero_share = polish_cache.PolishShare(limit=0)
    s_z = polish_cache.PolishStores(beam=wb)
    s_z.share = zero_share
    s_z._beam_window("fine", 0, 1, 6)
    assert len(zero_share._beam_window_meta) == 0


# --------------------------------------------------------------------------- 3. acceptance.py
def test_acceptance_gain_cache_byte_bounded_and_power_of_two():
    # Reference scale: templates=8000 (2^18=262144 raw slots), N=2500 -> bounded to <= 256 MiB (4096 slots).
    slots_ref = acceptance.gain_cache_slots(8000, samples=2500)
    assert slots_ref == 4096
    assert (slots_ref & (slots_ref - 1)) == 0
    raw_slots = acceptance.gain_cache_slots(8000)
    assert raw_slots == 1 << 18
    assert acceptance.gain_cache_bytes(raw_slots, 2500) <= acceptance._GAIN_CACHE_MAX_BYTES
    assert acceptance.gain_cache_bytes(raw_slots, 2500) == slots_ref * (24 + 16 * 2500) + 128

    # Huge sample count respects minimum floor of 64 slots.
    assert acceptance.gain_cache_slots(8000, samples=100_000_000) == acceptance._GAIN_CACHE_FLOOR_SLOTS
    # gain_cache allocates exact bounded slot count matching gain_cache_bytes.
    tbl = acceptance.gain_cache(1024, 16, max_bytes=4096)
    expected_slots = acceptance._bounded_gain_cache_slots(1024, 16, max_bytes=4096)
    assert expected_slots == 64  # floor 64 even when 4096 < 64 * (24 + 256)
    assert tbl[0].shape == (expected_slots,)
    assert tbl[4].shape == (expected_slots, 16)
    actual_bytes = sum(arr.nbytes for arr in tbl)
    assert actual_bytes == acceptance.gain_cache_bytes(1024, 16, max_bytes=4096)
    # Explicit small power-of-two request is preserved without enlargement.
    tbl_small = acceptance.gain_cache(16, 4)
    assert tbl_small[0].shape == (16,)


# --------------------------------------------------------------------------- 4. count.py
def test_count_subset_endpoints_and_held_records_pruning():
    syn = B.make_component(44713, founders=3, blocks=5, sites=6, samples=10, switch_rate=0.08, extra_rows=2)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    budget = B.team(1)
    win = eng.window(eng.forward, 2, budget)
    sub = np.array([1, 3, 6, 8], dtype=np.int64)

    full = count._block_endpoints(ws.leaves, ws.offsets, win)
    part = count._block_endpoints_samples(ws.leaves, ws.offsets, win, sub)
    assert_array_equal(part[0], full[0])
    for f_arr, p_arr in zip(full[1:], part[1:], strict=True):
        assert p_arr.shape[1] == len(sub)
        assert_allclose(p_arr, f_arr[:, sub], **FLOAT_TOL)

    omit = np.array([[0, 1, 2]], dtype=np.int64)
    big_blocks = np.array([0], dtype=np.int64)
    pf = count._pigeonhole_block_scores(ws.leaves, ws.offsets, win, big_blocks, omit)
    pp = count._pigeonhole_block_scores_samples(ws.leaves, ws.offsets, win, big_blocks, omit, sub)
    assert pp.shape == (3, len(sub))
    assert_allclose(pp, pf[:, sub], **FLOAT_TOL)

    # _coupled_deletion_bound_excludes parity across full vs chunked sing_sig and subset view.rows.
    X = syn.component.rows.astype(np.int64).copy()
    scores = eng.per_sample(X, budget)
    scores_boosted = scores.copy()
    scores_boosted[sub] += 500.0
    sigma, opt_off = count.option_scores(ws.leaves, ws.offsets, win, 2)
    norms = eng.normalisers(2, budget)
    rule = CountRuleParameters(bootstrap_resamples=64)
    terms = criterion.CountCost(1, 0.0, 1.0)
    view_sub = count._CountSamples(sub)
    ref_ex, ref_bd, ref_opt = count._coupled_deletion_bound_excludes(
        ws, X, scores_boosted, sigma, opt_off, norms, terms, rule, ["s"], view_sub, budget
    )
    old_chunk = criterion._CHUNK_ENTRIES
    try:
        criterion._CHUNK_ENTRIES = 16  # force 1 block per chunk
        chk_ex, chk_bd, chk_opt = count._coupled_deletion_bound_excludes(
            ws, X, scores_boosted, sigma, opt_off, norms, terms, rule, ["s"], view_sub, budget
        )
    finally:
        criterion._CHUNK_ENTRIES = old_chunk
    assert chk_ex == ref_ex
    assert_allclose(chk_opt, ref_opt, **FLOAT_TOL)
    if ref_bd is not None:
        assert_allclose(chk_bd, ref_bd, **FLOAT_TOL)

    # _HeldRecords prunes superseded sweeps and fwd/rev records on .done without touching sibling fits,
    # hides pruned keys from stale inner records, and is thread-safe.
    inner = B.MemoryRecords({"k4.fwd.sweep0": {"stale": True}})
    held = count._HeldRecords(inner)
    held.save("k4.del0.done", {"sibling": True})
    held.save("k4.fwd.sweep0", {"s": 0})
    held.save("k4.fwd.sweep1", {"s": 1})
    held.save("k4.fwd.done", {"d": "fwd"})
    assert "k4.fwd.sweep0" not in held.saved and "k4.fwd.sweep1" not in held.saved
    assert held.load("k4.fwd.sweep0") is None  # does not expose stale inner record
    assert held.load("k4.fwd.done") == {"d": "fwd"}
    held.save("k4.rev.sweep0", {"s": 0})
    held.save("k4.rev.done", {"d": "rev"})
    held.save("k4.done", {"d": "fit"})
    assert set(held.saved.keys()) == {"k4.del0.done", "k4.done"}

    errs: list[Exception] = []

    def _worker(tid: int) -> None:
        try:
            for sw in range(20):
                held.save(f"t{tid}.fwd.sweep{sw}", sw)
            held.save(f"t{tid}.fwd.done", tid)
            held.save(f"t{tid}.done", tid)
        except Exception as exc:  # pragma: no cover
            errs.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs
    for i in range(4):
        assert f"t{i}.done" in held.saved
        assert f"t{i}.fwd.done" not in held.saved
    held.flush()
    assert not held.saved
    assert inner.load("k4.done") == {"d": "fit"}
    assert inner.load("k4.del0.done") == {"sibling": True}
    held.save("tmp.done", 1)
    held.clear()
    assert not held.saved


# --------------------------------------------------------------------------- 5. ledger.py
def test_ledger_fit_token_dict_digests_panel_keys_and_preserves_arity():
    fl = ledger.FitLedger()
    pk = ((0, 1, 2, 3), (4, 5, 6, 7))
    tok2 = ("start", pk)
    tok3 = ("start", pk, 1)
    fl.fits[tok2] = ("v2",)
    fl.fits[tok3] = ("v3",)
    assert len(fl.fits) == 2
    assert tok2 in fl.fits and tok3 in fl.fits
    assert fl.fits[tok2] == ("v2",) and fl.fits[tok3] == ("v3",)
    # Stored keys hold 32-byte bytes digests, not the raw PanelKey tuple.
    for stored_key in dict.keys(fl.fits):
        assert isinstance(stored_key[1], bytes) and len(stored_key[1]) == 32
    # Also works with _HeldFits overlay and branch() forced_panels.
    hf = count._HeldFits(fl.fits)
    pk2 = ((1, 1, 1, 1),)
    hf[("local", pk2)] = ("vl",)
    assert ("local", pk2) in hf and ("local", pk2) not in fl.fits
    for stored_key in dict.keys(hf.local):
        assert isinstance(stored_key[1], bytes) and len(stored_key[1]) == 32
    child = fl.branch({tok2: pk2})
    assert child.forced_panels.get(tok2) == pk2
    for stored_key in dict.keys(child.forced_panels):
        assert isinstance(stored_key[1], bytes) and len(stored_key[1]) == 32
    # Unhashable non-panel lookup returns False cleanly on `in`.
    assert ("start", [1, 2]) not in fl.fits


# --------------------------------------------------------------------------- 6. seeded_search.py
@pytest.mark.parametrize("reverse", [False, True])
def test_seeded_search_chunked_matches_unchunked(reverse):
    rng = np.random.default_rng(44706 + int(reverse))
    n, w, k, r_u = 11, 4, 3, 4
    q = k * (k + 1) // 2
    first, second = unordered_pairs(k)
    focal = 1
    fz = np.array([z for z in range(q) if first[z] == focal or second[z] == focal], dtype=np.int64)
    bg = np.array([z for z in range(q) if first[z] != focal and second[z] != focal], dtype=np.int64)
    n_pairs_u = r_u * (r_u + 1) // 2
    emissions = NumbaList([np.ascontiguousarray(rng.normal(size=(n, n_pairs_u, 2)), dtype=np.float64) for _ in range(w)])
    cols = np.ascontiguousarray(rng.integers(0, r_u, size=(w, k)), dtype=np.int64)
    cands = np.tile(np.arange(r_u, dtype=np.int64), w)
    if reverse:
        cands = np.tile(np.arange(r_u - 1, -1, -1, dtype=np.int64), w)
    offsets = np.arange(0, (w + 1) * r_u, r_u, dtype=np.int64)
    incumbent = cols[:, focal].copy()
    penalty = 1.25
    start = np.ascontiguousarray(rng.normal(scale=0.5, size=(n, q)), dtype=np.float64)
    end = np.ascontiguousarray(rng.normal(scale=0.5, size=(n, q)), dtype=np.float64)
    upper = np.full((w + 1, n, q), 100.0, dtype=np.float64)
    tol = 1e-6

    ref_best, ref_gain, ref_stats = seeded_search.search_emissions(
        emissions, cols, cands, offsets, focal, incumbent, first, second, fz, bg, penalty, start, end, upper, tol, bool(reverse)
    )
    assert int(ref_stats[1]) == n  # all samples relevant so chunking truly splits them
    total_bins = 2 * w
    per_sample = 8 * (total_bins * (r_u * k + len(bg) + total_bins + 2) + q * (2 + w + 1))
    for cs in (1, 2, 3, 5):
        got_best, got_gain, got_stats = seeded_search._search_emissions_impl(
            emissions,
            cols,
            cands,
            offsets,
            focal,
            incumbent,
            first,
            second,
            fz,
            bg,
            penalty,
            start,
            end,
            upper,
            tol,
            bool(reverse),
            np.int64(cs * per_sample),
        )
        assert_array_equal(got_best, ref_best)
        assert_allclose(got_gain, ref_gain, **FLOAT_TOL)
        assert_array_equal(got_stats, ref_stats)
    _assert_zero_undeclared(seeded_search)


# --------------------------------------------------------------------------- 7. exchange.py
def test_exchange_paint_inplace_remap_exact_and_preserves_missing():
    rng = np.random.default_rng(44707)
    k, length, n_samples = 4, 24, 6
    haps = np.array(
        [
            [1, 1, 0, 1] * 6,
            [0, 0, 1, 0] * 6,
            [1, 0, 1, 0] * 6,
            [0, 1, 0, 1] * 6,
        ],
        dtype=np.int16,
    )
    ev = rng.uniform(0.05, 1.0, size=(n_samples, length, 3)).astype(np.float32)
    ev[0, :, :] = 0.0  # uninformative sample -> stays -1
    kept = np.ones(length, dtype=np.bool_)
    hazards = np.full(length, 0.05, dtype=np.float64)
    hazards[0] = 0.0

    got = exchange.paint(haps, ev, kept, hazards)
    assert got.dtype == np.int16 and got.shape == (n_samples, length)
    assert np.all(got[0] == -1)

    # Verify directly against _paint_viterbi + reference np.where unmapping on the same non-canonical haps.
    order = exchange._mirror_row_order(haps)
    assert not np.array_equal(order, np.arange(k, dtype=np.int64))
    canon = exchange._paint_viterbi(
        exchange.frozen(haps[order], np.int16),
        exchange.frozen(ev, np.float32),
        exchange.frozen(kept, np.bool_),
        exchange.frozen(hazards, np.float64),
    )
    first_c, second_c = unordered_pairs(k)
    oa, ob = order[first_c], order[second_c]
    lo, hi = np.minimum(oa, ob), np.maximum(oa, ob)
    smap = (lo * k - lo * (lo - 1) // 2 + (hi - lo)).astype(np.int16)
    ref = np.where(canon >= 0, smap[np.maximum(canon, 0)], np.int16(-1)).astype(np.int16)
    assert_array_equal(got, ref)
    # Direct _remap_states_inplace mutates in place and preserves -1.
    buf = canon.copy()
    smap_ro = smap.copy()
    smap_ro.setflags(write=False)
    exchange._remap_states_inplace(buf, smap_ro)
    assert_array_equal(buf, ref)
    _assert_zero_undeclared(exchange)


# --------------------------------------------------------------------------- 8. founder_gate.py
def test_founder_gate_working_bytes_includes_bounded_caches():
    wb_1m = founder_gate.working_bytes(1_000_000, 31, 76)
    cache_1m = founder_gate._gate_cache_bytes(1_000_000, 31, None)
    assert cache_1m == (
        min(founder_gate._STEP_C_CACHE_MAX_BYTES, founder_gate._STEP_C_CACHE_MAX_ENTRIES * 8 * 1_000_000)
        + 2 * founder_gate._PANEL_CACHE_MAX_BYTES
        + founder_gate._ROW_EVIDENCE_MAX_BYTES
        + 2 * founder_gate._ROW_UPPER_MAX_BYTES
    )
    assert wb_1m < (2 << 30)
    # Small-span samples= stays compact and monotonic (no regression of tiny-task floor).
    wb_0 = founder_gate.working_bytes(50, 4, 1, samples=0)
    wb_16 = founder_gate.working_bytes(50, 4, 1, samples=16)
    wb_huge = founder_gate.working_bytes(50, 4, 1, samples=10_000_000)
    wb_none = founder_gate.working_bytes(50, 4, 1)
    assert wb_0 < wb_16 < (4 << 20)
    assert wb_16 <= wb_huge <= wb_none
    assert founder_gate.working_bytes(50, 4, 1, samples=-5) == wb_0


# --------------------------------------------------------------------------- 9. criterion.py
def test_criterion_deletion_bound_identity_chunked_and_sample_indices(monkeypatch):
    rng = np.random.default_rng(44709)
    n_all = 14
    sub = np.array([0, 2, 4, 5, 7, 9, 11, 13], dtype=np.int64)
    n_sub = len(sub)
    opts = (3, 2, 4, 3, 2, 3)
    starts = np.cumsum((0,) + opts[:-1], dtype=np.int64)
    sigma_full = rng.normal(size=(sum(opts), n_all))
    score_sub = np.linspace(50.0, 60.0, n_sub)  # strictly sorted -> identity order
    norm_sub = rng.normal(scale=0.1, size=n_sub)
    cost = criterion.CountCost(1, 0.0, 5.0)
    cfg = CountRuleParameters(bootstrap_resamples=64)

    ref_ex, ref_bd = criterion.deletion_bound_excludes(
        score_sub, sigma_full[:, sub].copy(), starts, norm_sub, cost, tolerance=1e-9, config=cfg, seed_key="k9"
    )
    # Identity order + sample_indices avoids copying sigma_full[:, sub] and matches exactly.
    got_ex, got_bd = criterion.deletion_bound_excludes(
        score_sub, sigma_full, starts, norm_sub, cost, tolerance=1e-9, config=cfg, seed_key="k9", sample_indices=sub
    )
    assert got_ex == ref_ex and ref_bd is not None
    assert_allclose(got_bd, ref_bd, **FLOAT_TOL)

    # Non-identity permutation with tiny _CHUNK_ENTRIES matches unchunked reference.
    perm = rng.permutation(n_sub)
    monkeypatch.setattr(criterion, "_CHUNK_ENTRIES", 12)
    p_ex, p_bd = criterion.deletion_bound_excludes(
        score_sub[perm],
        sigma_full,
        starts,
        norm_sub[perm],
        cost,
        tolerance=1e-9,
        config=cfg,
        seed_key="k9",
        sample_indices=sub[perm],
    )
    assert p_ex == ref_ex and p_bd is not None
    assert_allclose(p_bd, ref_bd, **FLOAT_TOL)

    # Non-identity order with large sigma_full does not allocate a second full copy of sigma_full.
    big_b, big_k, big_n = 200, 10, 500
    big_sigma = np.zeros((big_b * big_k, big_n), dtype=np.float64)  # 8 MB
    big_starts = np.arange(0, big_b * big_k, big_k, dtype=np.int64)
    big_score = np.linspace(1000.0, 500.0, big_n)  # descending -> reversed order
    big_norm = np.zeros(big_n, dtype=np.float64)
    monkeypatch.setattr(criterion, "_CHUNK_ENTRIES", 1 << 16)  # 512 KiB chunks
    cfg_small = CountRuleParameters(bootstrap_resamples=16)
    tracemalloc.start()
    try:
        criterion.deletion_bound_excludes(
            big_score, big_sigma, big_starts, big_norm, cost, tolerance=1e-9, config=cfg_small, seed_key="mem"
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < big_sigma.nbytes


# --------------------------------------------------------------------------- 10. hierarchy/costs.py
def test_hierarchy_costs_reconciles_forwards_novelty_birth_painting_and_extended_quota():
    gm = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=1.0)
    k, n_samples, blocks, spb = 8, 64, 2, 100
    prepared = tuple(
        PreparedPanel(
            b,
            b * spb,
            np.linspace(b * 100_000, (b + 1) * 100_000 - 10, spb, dtype=np.int64),
            np.ones(spb, dtype=bool),
            np.zeros((1, spb), dtype=np.int8),
            np.zeros((1, spb), dtype=np.int8),
            np.full((1, spb), 0.5, dtype=np.float64),
            np.ones((1, spb), dtype=np.float64),
        )
        for b in range(blocks)
    )
    comps = tuple(FounderComponent(b, b + 1, np.zeros((k, 1), dtype=np.int32)) for b in range(blocks))
    samples = np.arange(n_samples, dtype=np.int64)

    def _task(tensor_mb: int, paths_per_ep: int = 16) -> JoinTask:
        cfg = JoinParameters(tensor_budget_mb=tensor_mb, paths_per_endpoint=paths_per_ep)
        return JoinTask(0, comps, prepared, samples, JoinSettings(LinkerParameters(), cfg, CountRuleParameters(), 0.5, False, gm))

    # One chunk of kept forward scores for objective.painting_both.
    m1 = batch_memory_bytes(_task(4), max_cores=1)
    m2 = batch_memory_bytes(_task(12), max_cores=1)
    assert m2 - m1 == (12 - 4) * (1024**2)

    # Includes BIRTH_SETS * certify._BIRTH_CACHE_BYTES (256 MiB) for multi-block tasks with samples > 0.
    assert m1 > BIRTH_SETS * join_certify._BIRTH_CACHE_BYTES
    # 1-block task stays compact (no multi-block pool / birth cache).
    t1 = JoinTask(0, comps[:1], prepared[:1], samples[:8], JoinSettings(LinkerParameters(), JoinParameters(tensor_budget_mb=1), CountRuleParameters(), 0.5, False, gm))
    assert batch_memory_bytes(t1, max_cores=1) < (16 << 20)

    # Uses POOL_EXTENDED_DOUBLINGS (q = 1024) rather than POOL_QUOTA_DOUBLINGS (q = 256) and
    # forwards_bytes includes the certify.forwards_budget_bytes metadata and score term samples * (8 + rows * (18 + 2 * rows)).
    assert POOL_EXTENDED_DOUBLINGS > POOL_QUOTA_DOUBLINGS
    stub_search = SimpleNamespace(samples=n_samples, total_bins=sum(math.ceil(0.001 / 0.0005) for _ in range(blocks)), block_sizes=(k, k))
    fb = join_certify.forwards_budget_bytes(stub_search, default_kept=FORWARDS_KEPT)
    assert fb == FORWARDS_KEPT * (8 * n_samples * stub_search.total_bins * (k + 2) + n_samples * (8 + k * (18 + 2 * k)))
    assert join_proposals._NOVELTY_CHUNK_BYTES == (64 << 20)
    # Doubling paths_per_endpoint increases pool_bytes by extended_quota delta when replace/novelty are saturated.
    mp16 = batch_memory_bytes(_task(4, paths_per_ep=16), max_cores=1)
    mp32 = batch_memory_bytes(_task(4, paths_per_ep=32), max_cores=1)
    expected_pool_delta = POOL_BYTES_PER_PATH_PAIR * blocks * (16 * 2**POOL_EXTENDED_DOUBLINGS) * k * k
    assert mp32 - mp16 >= expected_pool_delta
    # Larger max_cores reflects concurrent refit_seeds certify_pass workers.
    mc1 = batch_memory_bytes(_task(4), max_cores=1)
    mc4 = batch_memory_bytes(_task(4), max_cores=8)
    assert mc4 >= mc1


# --------------------------------------------------------------------------- ADV47-02 regressions
@pytest.mark.parametrize("guarded", [False, True])
def test_adv47_02_01_ensure_chain_buf_no_left_pad_and_expired_chain_reset(guarded: bool):
    """pad_left=False allocates zero leftward slack in _ensure_chain_buf; pass_chunk resets expired chain/cbuf."""
    syn = B.make_component(447801, founders=3, blocks=24, sites=5, samples=8, switch_rate=0.05, extra_rows=2)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    budget = B.team(1)
    X = syn.component.rows.astype(np.int64).copy()
    haps = eng.forward.haps(X)
    fwd, bwd, fcnt, bcnt, _, bscale = eng._full_messages(X, guarded, budget)
    stored = bwd.source(private_view=True)
    win = eng.window(eng.forward, 3, budget)
    states = len(unordered_pairs(3)[0])
    gperm = np.arange(states, dtype=np.int64)
    count3 = np.zeros((1, 1, 1))
    clean = np.zeros(24, np.bool_)
    dirty_epoch = np.zeros(24, np.int64)
    empty = acceptance.Chain(False, np.int64(0), np.int64(0), count3.copy(), count3.copy(), np.zeros((1, 1)))
    acc = np.zeros(len(acceptance.ACC_KEYS))

    # Build chain on [16, 24], detach cbuf (as _pass_chunk_run does when saving old_chain), extend to p=10.
    ch0, _, _ = acceptance._ensure_chain_buf(
        empty, empty, clean, np.int64(24), np.int64(16), haps, win, ws.offsets,
        stored, bcnt if guarded else count3, gperm, guarded, acc, False, gperm, gperm,
        dirty_epoch, np.int64(1), acceptance._empty_cbuf(), False,
    )
    ch_nopad, _, cb_nopad = acceptance._ensure_chain_buf(
        ch0, empty, clean, np.int64(24), np.int64(10), haps, win, ws.offsets,
        stored, bcnt if guarded else count3, gperm, guarded, acc, False, gperm, gperm,
        dirty_epoch, np.int64(1), acceptance._empty_cbuf(), False,
    )
    assert int(cb_nopad[3][0]) == 10 and int(cb_nopad[3][1]) == 24
    assert cb_nopad[0].shape[0] == 24 - 10 + 1  # zero dead leftward padding

    ch_pad, _, cb_pad = acceptance._ensure_chain_buf(
        ch0, empty, clean, np.int64(24), np.int64(10), haps, win, ws.offsets,
        stored, bcnt if guarded else count3, gperm, guarded, acc, False, gperm, gperm,
        dirty_epoch, np.int64(1), acceptance._empty_cbuf(), True,
    )
    assert cb_pad[0].shape[0] > cb_nopad[0].shape[0]
    assert_allclose(ch_nopad.values, ch_pad.values, **FLOAT_TOL)
    if guarded:
        assert_allclose(ch_nopad.counts, ch_pad.counts, **FLOAT_TOL)

    # _pass_chunk_run resets chain/cbuf once p > chain.end (chain ends at 10, p runs [11, 13), frontier=11).
    from haplotype_reconstruction.science.assembly.refinement import gains as gains_mod

    ch_early, _, cb_early = acceptance._ensure_chain_buf(
        empty, empty, clean, np.int64(10), np.int64(6), haps, win, ws.offsets,
        stored, bcnt if guarded else count3, gperm, guarded, acc, False, gperm, gperm,
        dirty_epoch, np.int64(1), acceptance._empty_cbuf(), False,
    )
    assert ch_early.ok and int(ch_early.end) == 10 and int(cb_early[3][1]) == 10
    pa, pb = gains_mod.exchange_pairs(3)
    gm = (
        np.zeros(1, np.uint8),
        np.empty((1, 8), np.int64),
        np.empty(1, np.float64),
        np.empty((1, 7), np.uint64),
        np.zeros(3, np.int64),
    )
    reuse = (*acceptance.disabled_gain_cache(), np.zeros((1, 3), np.int64))
    res_run = acceptance._pass_chunk_run(
        haps.copy(), X.copy(), ws.leaves, win, ws.offsets,
        np.int64(11), np.int64(13), np.int64(11),
        fwd[11].copy(), fcnt[11].copy() if guarded else np.zeros((1, 1)),
        np.zeros((2, 8, states)), np.zeros((2, 8, states)),
        stored, bcnt if guarded else count3, bscale,
        gperm.copy(), np.arange(3, dtype=np.int64),
        np.zeros(25, np.int64), np.empty(0, np.int64), np.empty(0, np.int64),
        np.empty(0, np.int64), np.zeros(1, np.int64), np.empty(0, np.int64),
        pa, pb, guarded, False, acc.copy(),
        acceptance.Ahead(False, np.int64(0), np.int64(0), count3.copy(), count3.copy()),
        ch_early, empty, clean.copy(),
        count3.copy(), count3.copy(), False, 1e-6, False, False, reuse,
        np.arange(3, dtype=np.int64), False, np.int64(0), np.zeros((1, 1), np.uint64),
        gm, dirty_epoch.copy(), np.zeros(2, np.int64), cb_early,
    )
    out_chain, out_cbuf = res_run[8], res_run[13]
    assert not out_chain.ok and int(out_cbuf[3][1]) == -1 and out_cbuf[0].shape == (1, 1, 1)
    _assert_zero_undeclared(acceptance)


def test_adv47_02_02_gains_comp_dos_capped_at_dosage_bytes(monkeypatch):
    """_candidate_gains_core caps comp_dos at DOSAGE_BYTES under sample chunking with exact parity."""
    from haplotype_reconstruction.science.assembly.refinement import gains, objective

    syn = B.make_component(447802, founders=3, blocks=12, sites=6, samples=10, switch_rate=0.05, extra_rows=2)
    ws = B.workspace(syn, resident=True)
    eng = B.engine(ws)
    budget = B.team(1)
    X = syn.component.rows.astype(np.int64).copy()
    haps = eng.forward.haps(X)
    win = eng.window(eng.forward, 3, budget)
    fwd, bwd, _, _, _, bscale = eng._full_messages(X, False, budget)
    # 3 overlapping candidates forming a single connected crossing component across blocks 0..12.
    fb = np.array([0, 3, 6], dtype=np.int64)
    eb = np.array([6, 9, 12], dtype=np.int64)
    focal = np.array([0, 1, 2], dtype=np.int64)
    rows = np.full(18, 3, dtype=np.int64)
    ro = np.array([0, 6, 12, 18], dtype=np.int64)
    f_pool = np.ascontiguousarray(np.stack([fwd[int(b)] for b in fb]))
    gs_pool = np.ascontiguousarray(np.stack([bwd[int(b)] for b in fb]))
    ge_pool = np.ascontiguousarray(np.stack([bwd[int(b)] for b in eb]))
    sums = np.stack([bscale[a:c].sum(axis=0) for a, c in zip(fb, eb, strict=True)])
    ref = gains.candidate_gains(haps, ws.leaves, win, ws.offsets, f_pool, gs_pool, focal, fb, eb, rows, ro, ge_pool, sums)

    # Force 1-block segments (patch_bytes=200 -> seg_cap=9 < 2*6) and tiny carry_bytes (sample chunking).
    calls_big: list[tuple[int, int]] = []
    calls_mid: list[tuple[int, int]] = []
    calls_small: list[tuple[int, int]] = []
    orig_pd = objective.pair_dosages

    def run_with_cap(cap_bytes: int, log: list[tuple[int, int]]):
        monkeypatch.setattr(gains, "DOSAGE_BYTES", cap_bytes)
        monkeypatch.setattr(
            gains, "pair_dosages", lambda h, fst, snd, lo_p, hi_p: (log.append((int(lo_p), int(hi_p))), orig_pd(h, fst, snd, lo_p, hi_p))[1]
        )
        out = np.zeros((3, 10), dtype=np.float64)
        ident = np.arange(3, dtype=np.int64)
        e3 = np.empty((0, 0, 0), dtype=np.float64)
        gains._candidate_gains_core.py_func(
            haps, ws.leaves, win, ws.offsets, f_pool, e3, ident, gs_pool, e3, ident, ge_pool, e3, ident,
            focal, fb, eb, rows, ro, sums, False, False, np.empty((0, 0), np.bool_), out, np.empty((0, 0)),
            np.int64(112), np.int64(200),
        )
        return out

    got_big = run_with_cap(1 << 20, calls_big)
    got_mid = run_with_cap(72, calls_mid)  # fits ~2 of the 12 36-byte segments at once
    got_small = run_with_cap(1, calls_small)  # cannot cache any segment -> recomputes across sample chunks
    assert len(calls_big) == len(set(calls_big)) > 1
    assert len(calls_big) < len(calls_mid) < len(calls_small)
    assert_allclose(got_big, ref, **FLOAT_TOL)
    assert_allclose(got_mid, ref, **FLOAT_TOL)
    assert_allclose(got_small, ref, **FLOAT_TOL)
    _assert_zero_undeclared(gains)


def test_adv47_02_03_seeded_search_releases_ctx_and_upper_full(monkeypatch):
    """_search_emissions_chunked releases ctx before wishes and drops upper_full on tail chunk / after Pass 1."""
    import gc
    import weakref

    rng = np.random.default_rng(447803)
    n, w, k, r_u = 7, 3, 2, 3  # n=7 with cs=3 -> chunks 3, 3, 1 (ragged tail)
    q = k * (k + 1) // 2
    first, second = unordered_pairs(k)
    focal = 0
    fz = np.array([z for z in range(q) if first[z] == focal or second[z] == focal], dtype=np.int64)
    bg = np.array([z for z in range(q) if first[z] != focal and second[z] != focal], dtype=np.int64)
    npairs = r_u * (r_u + 1) // 2
    emissions = [np.ascontiguousarray(rng.normal(size=(n, npairs, 2)), dtype=np.float64) for _ in range(w)]
    cols = np.ascontiguousarray(rng.integers(0, r_u, size=(w, k)), dtype=np.int64)
    cands = np.tile(np.arange(r_u, dtype=np.int64), w)
    offsets = np.arange(0, (w + 1) * r_u, r_u, dtype=np.int64)
    incumbent = cols[:, focal].copy()
    start = np.ascontiguousarray(rng.normal(size=(n, q)), dtype=np.float64)
    end = np.ascontiguousarray(rng.normal(size=(n, q)), dtype=np.float64)
    upper = np.full((w + 1, n, q), 100.0, dtype=np.float64)

    ref_best, ref_gain, ref_stats = seeded_search.search_emissions(
        NumbaList(emissions), cols, cands, offsets, focal, incumbent, first, second, fz, bg, 1.0, start, end, upper, 1e-6, False
    )

    # Track whether ctx is dead before wishes() and whether upper_full is dead on tail chunk / Pass 2 (via py_func).
    orig_ctx = seeded_search.context
    orig_wishes = seeded_search.wishes
    orig_gather = seeded_search._gather_sample_chunk
    ctx_alive_flags: list[dict[str, bool]] = []
    ctx_live_in_wishes: list[bool] = []
    upper_full_state = {"alive": False, "seen": False}
    upper_alive_on_tail: list[bool] = []
    upper_alive_in_pass2: list[bool] = []

    def wrap_ctx(*a):
        c = orig_ctx(*a)
        state = {"alive": True}
        weakref.finalize(c[0], state.__setitem__, "alive", False)
        ctx_alive_flags.append(state)
        return c

    def wrap_wishes(*a):
        ctx_live_in_wishes.append(any(s["alive"] for s in ctx_alive_flags))
        return orig_wishes(*a)

    def wrap_gather(*a):
        cl_arg, want_u, upper_c = int(a[3]), bool(a[14]), a[19]
        if want_u and cl_arg == 3 and not upper_full_state["seen"]:
            upper_full_state["seen"] = True
            upper_full_state["alive"] = True
            weakref.finalize(upper_c, upper_full_state.__setitem__, "alive", False)
        elif want_u and cl_arg < 3:
            gc.collect()
            upper_alive_on_tail.append(upper_full_state["alive"])
        elif not want_u:
            gc.collect()
            upper_alive_in_pass2.append(upper_full_state["alive"])
        return orig_gather(*a)

    monkeypatch.setattr(seeded_search, "context", wrap_ctx)
    monkeypatch.setattr(seeded_search, "_chunk_initial_value", seeded_search._chunk_initial_value.py_func)
    monkeypatch.setattr(seeded_search, "wishes", wrap_wishes)
    monkeypatch.setattr(seeded_search, "_gather_sample_chunk", wrap_gather)

    total_bins = 2 * w
    bins = np.arange(0, (w + 1) * 2, 2, dtype=np.int64)
    unit = np.repeat(np.arange(w, dtype=np.int64), 2)
    bg_pair = np.array([[seeded_search.pair_index.py_func(cols[u, first[z]], cols[u, second[z]]) for z in bg] for u in range(w)], np.int64)
    focal_pair = np.array(
        [[[seeded_search.pair_index.py_func(ri if c == focal else cols[u, c], ri) for c in range(k)] for ri in range(r_u)] for u in range(w)],
        np.int64,
    )
    stats = np.zeros(len(ref_stats), dtype=np.int64)
    got_best, got_gain, _ = seeded_search._search_emissions_chunked.py_func(
        seeded_search._ro_f64_list(NumbaList(emissions)), np.arange(n, dtype=np.int64), n, 3, total_bins, r_u, unit, bins,
        cands, offsets, incumbent, fz, bg, bg_pair, focal_pair, 1.0, start, end, upper, 1e-6, False, stats,
    )
    assert len(ctx_live_in_wishes) == 3  # 3 chunks: 3, 3, 1
    assert not any(ctx_live_in_wishes), "ctx must be released before wishes() runs"
    assert upper_alive_on_tail == [False], "upper_full must be released before tail upper_c gather"
    assert upper_alive_in_pass2 and not any(upper_alive_in_pass2), "upper_full must stay released after Pass 1"
    assert_array_equal(got_best, ref_best)
    assert_allclose(got_gain, ref_gain, **FLOAT_TOL)
    _assert_zero_undeclared(seeded_search)
