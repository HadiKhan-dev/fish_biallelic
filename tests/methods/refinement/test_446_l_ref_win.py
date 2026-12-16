"""Exact-parity, cache-safety, and scaling tests for L-04/N-03 and L-06 in refinement/window.py."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import math
import os
import subprocess
import sys
import threading
import time
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from haplotype_reconstruction.science.assembly.refinement import window as W
from haplotype_reconstruction.stages.assembly.storage import Windows

pytestmark = pytest.mark.method_unit("rc04")

_INFO_TRIPLES = np.array(
    [
        [0.98, 0.01, 0.01],
        [0.01, 0.98, 0.01],
        [0.01, 0.01, 0.98],
        [0.70, 0.25, 0.05],
        [0.20, 0.60, 0.20],
        [0.05, 0.15, 0.80],
        [0.50, 0.40, 0.10],
        [0.10, 0.30, 0.60],
        [0.85, 0.10, 0.05],
        [0.30, 0.35, 0.35],
        [0.45, 0.05, 0.50],
        [0.12, 0.76, 0.12],
    ],
    dtype=np.float32,
)


def _make_raw_win(
    ev: np.ndarray,
    kept: np.ndarray,
    partial: np.ndarray,
    hazards: np.ndarray,
    capacity: int,
    founders: int,
    reverse: bool = False,
) -> tuple:
    samples, sites = ev.shape[0], ev.shape[1]
    cap = min(sites, max(1, capacity)) if sites else 0
    if sites:
        cum = np.concatenate(([0], np.cumsum(partial, dtype=np.int64)))
        pcap = int(np.max(cum[cap:] - cum[:-cap]))
    else:
        pcap = 0
    return (
        ev,
        kept,
        partial,
        hazards,
        np.empty((samples, cap, 3), np.float64),
        np.empty((samples, max(1, pcap), 4), np.float64),
        np.full(cap, -1, np.int64),
        np.empty((samples, cap), np.float32),
        np.array([0, 0, 0, 0, founders, -1, sites, 0], np.int64),
        bool(reverse),
    )


def _assert_costs_match(got: np.ndarray, ref: np.ndarray) -> None:
    assert not np.any(np.isnan(got))
    assert_array_equal(np.isfinite(got), np.isfinite(ref))  # +inf placement is discrete
    fin = np.isfinite(ref)
    if np.any(fin):
        # float32 switch costs; compare at float32 resolution (well above 1 ULP, far below meaningful cost scale).
        assert_allclose(got[fin], ref[fin], rtol=1e-6, atol=0.0)


# ------------------------------------------------------------------ L-04 / N-03


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("founders", [2, 30])
@pytest.mark.parametrize("cap", [17, 257, 1000, 4096, 4097])
@pytest.mark.parametrize("readonly", ["none", "ev", "all"])
def test_fill_costs_chunk_index_matches_full_oracle_and_cost_value(reverse, founders, cap, readonly):
    """Streaming `_fill_costs` matches full-component fill and `cost_value` across chunk boundaries,
    all-missing rows, `kept=False` spans, intra-chunk case-3 scans, and extreme hazards (0, 1e-12, 1e12, inf)."""
    W._clear_cost_index_cache()
    chunk = W._COST_INDEX_CHUNK
    sites = 3 * chunk + 1212
    samples = 8
    rng = np.random.default_rng(44601)
    ev = np.ones((samples, sites, 3), np.float32)  # uninformative by default
    # s0: dense informative
    pick = rng.integers(0, len(_INFO_TRIPLES), size=sites)
    ev[0] = _INFO_TRIPLES[pick]
    # s1: all-missing
    # s2: exact chunk boundaries and ends
    for pos in (0, chunk - 1, chunk, 2 * chunk - 1, 2 * chunk, sites - 1):
        ev[2, pos] = _INFO_TRIPLES[pos % len(_INFO_TRIPLES)]
    # s3: single huge gap spanning >3 chunks
    ev[3, 10] = _INFO_TRIPLES[0]
    ev[3, sites - 15] = _INFO_TRIPLES[1]
    # s4: informative sites straddling every chunk's interior (exercises n < stop <= p intra-chunk scan)
    for m in range(4):
        lo = m * chunk
        if lo + 37 < sites:
            ev[4, lo + 37] = _INFO_TRIPLES[2]
        if lo + chunk - 53 < sites:
            ev[4, lo + chunk - 53] = _INFO_TRIPLES[3]
    # s5: single informative site in the middle (all +inf on one side)
    ev[5, chunk + 500] = _INFO_TRIPLES[4]
    # s6: sparse random (1 per ~600 sites)
    for pos in rng.choice(sites, size=22, replace=False):
        ev[6, pos] = _INFO_TRIPLES[pos % len(_INFO_TRIPLES)]
    # s7: informative only near local probe thresholds of chunk boundaries
    for pos in (
        chunk - W._LOCAL_PROBE - 1,
        chunk - W._LOCAL_PROBE,
        chunk - 1,
        2 * chunk + W._LOCAL_PROBE,
        2 * chunk + W._LOCAL_PROBE + 1,
    ):
        ev[7, pos] = _INFO_TRIPLES[5]

    kept = np.ones(sites, np.bool_)
    kept[chunk - 120 : 2 * chunk + 300] = False  # whole-chunk masked span

    hazards = rng.uniform(1e-5, 1e-3, size=sites).astype(np.float64)
    hazards[100:250] = 0.0
    hazards[500:700] = 1e-12
    hazards[chunk + 10] = 1e12  # huge finite barrier (naive prefix sum would cancel 1e-12!)
    hazards[chunk + 11 : chunk + 40] = 1e-12
    hazards[2 * chunk + 50] = np.inf  # exact reset (naive prefix sum would yield inf - inf = NaN!)
    hazards[2 * chunk + 500 : 2 * chunk + 700] = 1e-12

    if readonly in ("ev", "all"):
        ev = ev.view()
        ev.flags.writeable = False
    if readonly == "all":
        kept.flags.writeable = False
        hazards.flags.writeable = False

    ref = np.empty((samples, sites), np.float32)
    W._fill_costs(ev, kept, hazards, ref, 0, 0, samples, 0, sites, founders, reverse)

    got = np.empty((samples, sites), np.float32)
    buf = np.empty((samples, cap), np.float32)
    for f0 in range(0, sites, cap):
        f1 = min(sites, f0 + cap)
        W._fill_costs(ev, kept, hazards, buf, f0, 0, samples, 0, f1 - f0, founders, reverse)
        got[:, f0:f1] = buf[:, : f1 - f0]
    _assert_costs_match(got, ref)

    # Also verify non-zero (s0, c0) slice and base offset against ref and cost_value.
    sub_buf = np.full((4, 320), -7.0, np.float32)
    W._fill_costs(ev, kept, hazards, sub_buf, 2 * chunk + 300, 2, 6, 40, 290, founders, reverse)
    _assert_costs_match(sub_buf[:, 40:290], ref[2:6, 2 * chunk + 340 : 2 * chunk + 590])
    # Untouched sentinel columns stay exactly -7.0 by construction.
    assert np.all(sub_buf[:, :40] == -7.0)
    assert np.all(sub_buf[:, 290:] == -7.0)
    for s in (0, 2, 3, 4, 6, 7):
        for f in (0, 10, chunk - 1, chunk + 500, 2 * chunk + 300, 3 * chunk + 37, sites - 15, sites - 1):
            cv = W.cost_value(ev, kept, hazards, s, f, founders, reverse)
            _assert_costs_match(np.array([got[s, f]], np.float32), np.array([cv], np.float32))


def test_hazard_sum_matches_fsum_without_cancellation():
    """`_hazard_sum` matches exact non-negative sums even with tiny + huge + inf barriers."""
    sites = 4096 + 73
    haz = np.full(sites, 1e-12, np.float64)
    haz[100] = 1e14
    haz[200] = np.inf
    haz[201:3000] = 1e-10
    haz[3000] = 0.0
    tree = W._build_hazard_tree(haz)
    leaves = len(tree) >> 1
    for a, b in [(0, 1), (0, 64), (1, 129), (101, 200), (201, 2999), (201, 300), (63, 4097), (0, 201)]:
        got = float(W._hazard_sum(haz, tree, leaves, a, b))
        ref = math.fsum(haz[a:b].tolist()) if np.all(np.isfinite(haz[a:b])) else math.inf
        if math.isinf(ref):
            assert math.isinf(got) and got > 0.0
        else:
            # Zero-subtraction tree summation over non-negative float64s: far tighter than 1e-9 relative.
            assert got == pytest.approx(ref, rel=1e-9, abs=1e-10)


def test_cost_index_lazy_weakref_lru_clear_and_threads():
    """Index stays empty for dense/resident inputs, indexes only sparse samples, evicts on GC,
    respects the LRU cap, updates after `_clear_cost_index_cache()`, and is thread-safe."""
    W._clear_cost_index_cache()
    sites = 9000
    kept = np.ones(sites, np.bool_)
    partial = np.zeros(sites, np.bool_)
    haz = np.full(sites, 1e-4, np.float64)

    # Dense: never creates an index entry.
    dense = np.broadcast_to(_INFO_TRIPLES[0], (4, sites, 3)).copy()
    buf = np.empty((4, 500), np.float32)
    W._fill_costs(dense, kept, haz, buf, 4500, 0, 4, 0, 500, 4, False)
    assert len(W._COST_INDEX_CACHE) == 0

    # Mixed (only sample 1 is sparse): only sample 1 is indexed; resident fill creates no entry.
    mixed = np.broadcast_to(_INFO_TRIPLES[0], (6, sites, 3)).copy()
    mixed[1, :, :] = 1.0
    full = np.empty((6, sites), np.float32)
    W._fill_costs(mixed, kept, haz, full, 0, 0, 6, 0, sites, 4, False)
    assert len(W._COST_INDEX_CACHE) == 0

    w = Windows(mixed, kept, partial, haz, resident=False, capacity=500)
    view = w.view(4)
    W.refill(view, 4500, 5000, 0, 6)
    assert len(W._COST_INDEX_CACHE) == 1
    entry = next(iter(W._COST_INDEX_CACHE.values()))
    assert int(entry.indexed.sum()) == 1
    assert bool(entry.indexed[1])

    # Concurrent threads reading disjoint slices share the same entry safely.
    mixed_ro = mixed.copy()
    mixed_ro[4, :6000, :] = 1.0
    mixed_ro.flags.writeable = False
    ref_ro = np.empty((6, sites), np.float32)
    W._fill_costs(mixed_ro, kept, haz, ref_ro, 0, 0, 6, 0, sites, 4, False)
    W._clear_cost_index_cache()

    def _worker(slice_id: int, arr: np.ndarray = mixed_ro) -> np.ndarray:
        s0, s1 = (0, 3) if slice_id % 2 == 0 else (3, 6)
        out = np.empty((s1 - s0, 500), np.float32)
        W._fill_costs(arr, kept, haz, out, 4500, s0, s1, 0, 500, 4, False)
        return out

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker, range(8)))
    for sid, out in enumerate(results):
        s0, s1 = (0, 3) if sid % 2 == 0 else (3, 6)
        _assert_costs_match(out, ref_ro[s0:s1, 4500:5000])
    assert len(W._COST_INDEX_CACHE) == 1

    # Weakref GC eviction when arrays are dropped.
    del _worker, view, w, entry, mixed_ro
    gc.collect()
    assert len(W._COST_INDEX_CACHE) == 0

    # Weakref-only lifetime (ACT-13): > 8 live arrays stay cached without LRU eviction.
    live = []
    for _ in range(12):
        arr = np.ones((2, sites, 3), np.float32)
        out = np.empty((2, 100), np.float32)
        W._fill_costs(arr, kept, haz, out, 4500, 0, 2, 0, 100, 3, False)
        live.append(arr)
    assert len(W._COST_INDEX_CACHE) == 12
    del live, arr
    gc.collect()
    assert len(W._COST_INDEX_CACHE) == 0

    # In-place mutation followed by explicit cache clear picks up the new informative site.
    mut = np.ones((1, sites, 3), np.float32)
    mut[0, 5000] = _INFO_TRIPLES[0]
    out = np.empty((1, 100), np.float32)
    W._fill_costs(mut, kept, haz, out, 4950, 0, 1, 0, 100, 3, False)
    assert np.isinf(out[0, 50])
    mut[0, 100] = _INFO_TRIPLES[1]
    W._clear_cost_index_cache()
    W._fill_costs(mut, kept, haz, out, 4950, 0, 1, 0, 100, 3, False)
    assert np.isfinite(out[0, 50])
    W._clear_cost_index_cache()


@pytest.mark.parametrize("reverse", [False, True])
def test_fill_costs_linear_scaling_on_uninformative_gaps(reverse):
    """Streaming `_fill_costs` across an all-missing chromosome scales linearly `O(S L)` rather than
    quadratically `O(S L^2 / W_win)`, and keeps one cached index across all refills."""
    samples = 16
    cap = 1024

    def _sweep(sites: int, writable: bool) -> float:
        W._clear_cost_index_cache()
        ev = np.ones((samples, sites, 3), np.float32)
        if not writable:
            ev.flags.writeable = False
        kept = np.ones(sites, np.bool_)
        haz = np.full(sites, 1e-4, np.float64)
        buf = np.empty((samples, cap), np.float32)
        t0 = time.perf_counter()
        for f0 in range(0, sites, cap):
            f1 = min(sites, f0 + cap)
            W._fill_costs(ev, kept, haz, buf, f0, 0, samples, 0, f1 - f0, 4, reverse)
        dt = time.perf_counter() - t0
        assert len(W._COST_INDEX_CACHE) == 1
        assert np.all(np.isinf(buf[:, : sites % cap or cap]))
        return dt

    # Warm JIT
    _sweep(8192, writable=False)
    _sweep(8192, writable=True)
    # 4x increase in L: O(L) gives ~4x, O(L^2) gives ~16x (measure min of 2 to absorb jitter).
    t_small = min(_sweep(65_536, writable=False), _sweep(65_536, writable=False))
    t_large = min(_sweep(262_144, writable=False), _sweep(262_144, writable=False))
    assert t_large < max(9.0 * t_small, t_small + 0.05), f"t_small={t_small:.4f}s t_large={t_large:.4f}s"
    # Writable ev also uses the cached index (no quadratic fallback).
    t_wr = _sweep(262_144, writable=True)
    assert t_wr < max(3.5 * t_large, t_large + 0.05), f"t_wr={t_wr:.4f}s t_large={t_large:.4f}s"
    W._clear_cost_index_cache()


def test_numba_disk_cache_cold_to_warm_roundtrip(tmp_path):
    """`cover`/`refill`/`_fill_costs` with `_lookup_cost_index` compile cold and reload warm cleanly."""
    cache_dir = tmp_path / "numba_cache"
    code = f"""
import numpy as np
from haplotype_reconstruction.core.kernels import enable_caches, install_signature_guard
install_signature_guard()
enable_caches({str(cache_dir)!r})
from haplotype_reconstruction.science.assembly.refinement import window as W
from haplotype_reconstruction.stages.assembly.storage import Windows
sites = 9000
ev = np.ones((3, sites, 3), np.float32)
ev[0, 5] = (0.95, 0.03, 0.02)
ev[0, 8500] = (0.02, 0.03, 0.95)
kept = np.ones(sites, np.bool_)
partial = np.zeros(sites, np.bool_)
partial[::3] = True
haz = np.full(sites, 1e-4, np.float64)
ws = Windows(ev, kept, partial, haz, resident=False, capacity=600)
win = ws.view(4)
W.cover(win, 0, 1200, 0, 3, False)
W.cover(win, 8200, 9000, 0, 3, False)
f, k, r = W.locate(win, 0, 8500)
print(round(float(W.site_cost(win, 0, f, k, r)), 5), sum(W.cover._cache_hits.values()))
"""
    env = dict(os.environ, NUMBA_CACHE_DIR=str(cache_dir), NUMBA_NUM_THREADS="1")
    out1 = subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)
    out2 = subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)
    val1, _ = out1.stdout.strip().split()
    val2, hits2 = out2.stdout.strip().split()
    assert val1 == val2
    assert int(hits2) >= 1


# ------------------------------------------------------------------ L-06


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("cap", [800, 1000, 1200, 1400])
def test_cover_amortizes_sliding_refills_and_preserves_exact_reads(reverse, backward, cap):
    """When sliding a reach `L_24 = 1200` over `cap in {800, 1000}` (`reach > cap`), `cover`
    amortizes refills to at most `ceil(2 * L / cap) + 1`; when `cap in {1200, 1400}` (`reach <= cap`),
    every request fits in the window and is covered completely with no uncovered fallback tail.
    Every site read via `locate`/`site_logs`/`site_cost` matches the resident window."""
    W._clear_cost_index_cache()
    sites = 10_000
    block = 50
    blocks = sites // block
    reach = 24 * block
    samples = 4
    rng = np.random.default_rng(44606)
    ev = np.ones((samples, sites, 3), np.float32)
    mask = rng.random((samples, sites)) > 0.15
    ev[mask] = _INFO_TRIPLES[rng.integers(0, len(_INFO_TRIPLES), size=int(mask.sum()))]
    kept = rng.random(sites) > 0.1
    partial = rng.random(sites) < 0.25
    haz = rng.uniform(1e-5, 5e-4, size=sites).astype(np.float64)

    res_win = Windows(ev, kept, partial, haz, resident=True, capacity=sites).view(5, reverse)
    str_win = Windows(ev, kept, partial, haz, resident=False, capacity=cap).view(5, reverse)

    prev_base = -1
    prev_len = 0
    refills = 0
    e_res = np.empty(7, np.float64)
    e_str = np.empty(7, np.float64)
    order = range(blocks - 1, -1, -1) if backward else range(blocks)
    for p in order:
        if backward:
            hi = (p + 1) * block
            lo = max(0, hi - reach)
        else:
            lo = p * block
            hi = min(sites, lo + reach)
        W.cover(str_win, lo, hi, 0, samples, backward)
        cur_base, cur_len = int(str_win[8][W.BASE]), int(str_win[8][W.LENGTH])
        if cur_base != prev_base or cur_len != prev_len:
            refills += 1
            prev_base, prev_len = cur_base, cur_len
        if hi - lo <= cap:
            req_lo, req_hi = (sites - hi, sites - lo) if reverse else (lo, hi)
            assert cur_base <= req_lo and cur_base + cur_len >= req_hi
        if p % 25 == 0:
            for j in (lo, min(hi - 1, lo + cap // 2), hi - 1):
                for s in range(samples):
                    fr, kr, rr = W.locate(res_win, s, j)
                    fs, ks, rs = W.locate(str_win, s, j)
                    assert fr == fs
                    ok_r = W.site_logs(res_win, s, fr, kr, rr, e_res)
                    ok_s = W.site_logs(str_win, s, fs, ks, rs, e_str)
                    assert ok_r == ok_s
                    if ok_r:
                        n_codes = 7 if partial[fr] else 3
                        # Identical float64 log-evidence arithmetic on hit and fallback.
                        assert_allclose(e_str[:n_codes], e_res[:n_codes], rtol=1e-9, atol=1e-10)
                    cr = W.site_cost(res_win, s, fr, kr, rr)
                    cs = W.site_cost(str_win, s, fs, ks, rs)
                    _assert_costs_match(np.array([cs], np.float32), np.array([cr], np.float32))

    if reach > cap:
        bound = math.ceil(2 * sites / cap) + 1
        assert refills <= bound, f"refills={refills} > bound={bound} (blocks={blocks})"
        assert refills < blocks // 4
    else:
        stride = ((cap - reach) // block + 1) * block
        assert refills == math.ceil((sites - cap) / stride) + 1


def test_cover_edge_cases_small_request_narrow_manual_refill_samples_and_resident():
    """Fitting requests (`<= size`, including `half < span <= size`), partial-length windows, sample
    widening, orientation flips, and resident windows keep exact `cover` behavior."""
    sites, cap, samples = 500, 100, 6
    rng = np.random.default_rng(44607)
    ev = _INFO_TRIPLES[rng.integers(0, len(_INFO_TRIPLES), size=(samples, sites))]
    kept = np.ones(sites, np.bool_)
    partial = (np.arange(sites) % 3) == 0
    haz = np.full(sites, 2e-4, np.float64)

    win = Windows(ev, kept, partial, haz, resident=False, capacity=cap).view(3, False)
    W.cover(win, 0, 80, 0, 3, False)
    assert (int(win[8][W.BASE]), int(win[8][W.LENGTH])) == (0, 100)
    # Oversized request (`span = 110 > size = 100`) still amortizes while >= half remains covered.
    W.cover(win, 30, 140, 0, 3, False)
    assert (int(win[8][W.BASE]), int(win[8][W.LENGTH])) == (0, 100)
    # Fitting request with `half < span <= size` (90 and 100) must refill to cover completely.
    W.cover(win, 30, 120, 0, 3, False)
    assert int(win[8][W.BASE]) <= 30 and int(win[8][W.BASE]) + int(win[8][W.LENGTH]) >= 120
    W.cover(win, 0, 80, 0, 3, False)
    W.cover(win, 30, 130, 0, 3, False)
    assert (int(win[8][W.BASE]), int(win[8][W.LENGTH])) == (30, 100)
    # Backward fitting request with `half < span <= size` also refills completely.
    W.cover(win, 10, 100, 0, 3, True)
    assert int(win[8][W.BASE]) <= 10 and int(win[8][W.BASE]) + int(win[8][W.LENGTH]) >= 100
    # Small request extending just past held_hi (len = 20 <= half = 50) must refill to cover it completely.
    W.cover(win, 0, 80, 0, 3, False)
    W.cover(win, 90, 110, 0, 3, False)
    assert int(win[8][W.BASE]) <= 90 and int(win[8][W.BASE]) + int(win[8][W.LENGTH]) >= 110
    # Widening sample range must refill even when sites are covered.
    W.cover(win, 95, 105, 0, 6, False)
    assert (int(win[8][W.FIRST]), int(win[8][W.LAST])) == (0, 6)
    # Partial-length window (`LENGTH < size`) must expand to full capacity on large request.
    W.refill(win, 0, 60, 0, 6)
    assert int(win[8][W.LENGTH]) == 60
    W.cover(win, 0, 80, 0, 6, False)
    assert int(win[8][W.LENGTH]) == 100
    # Flipping orientation must refill costs for the new orientation.
    rev_win = (*win[:9], True)
    W.cover(rev_win, 400, 500, 0, 6, False)
    assert int(rev_win[8][W.COST_ORIENT]) == 1
    # Resident window is never touched.
    res_win = Windows(ev, kept, partial, haz, resident=True, capacity=sites).view(3, False)
    meta_before = res_win[8].copy()
    W.cover(res_win, 10, 200, 0, 6, False)
    assert_array_equal(res_win[8], meta_before)


def test_refill_shifts_plogs_compactly_and_invalidates_on_partial_mutation():
    """`refill` shifts `plogs` in place on overlapping windows (left, right, expand, shrink, flip, no-op)
    without recomputing unchanged partial sites, and falls back to `_fill_partial` if `partial` mutates."""
    sites, cap, samples, founders = 600, 200, 5, 4
    rng = np.random.default_rng(44608)
    ev = _INFO_TRIPLES[rng.integers(0, len(_INFO_TRIPLES), size=(samples, sites))].copy()
    ev[rng.random((samples, sites)) < 0.2] = 1.0
    kept = rng.random(sites) > 0.1
    partial = rng.random(sites) < 0.45
    haz = rng.uniform(1e-5, 1e-3, size=sites).astype(np.float64)

    res_fwd = _make_raw_win(ev, kept, partial, haz, sites, founders, False)
    res_rev = _make_raw_win(ev, kept, partial, haz, sites, founders, True)
    W.refill(res_fwd, 0, sites, 0, samples)
    W.refill(res_rev, 0, sites, 0, samples)

    win = _make_raw_win(ev, kept, partial, haz, cap, founders, False)

    def _verify(cur_win, f0, f1, s0, s1, rev):
        ref = res_rev if rev else res_fwd
        assert (int(cur_win[8][W.BASE]), int(cur_win[8][W.LENGTH])) == (f0, f1 - f0)
        assert (int(cur_win[8][W.FIRST]), int(cur_win[8][W.LAST])) == (s0, s1)
        assert int(cur_win[8][W.COST_ORIENT]) == (1 if rev else 0)
        length = f1 - f0
        if length == 0:
            return
        # Same float64 site_values arithmetic; compare well above last-bit drift.
        assert_allclose(cur_win[4][: s1 - s0, :length], ref[4][s0:s1, f0:f1], rtol=1e-9, atol=1e-10)
        _assert_costs_match(cur_win[7][: s1 - s0, :length], ref[7][s0:s1, f0:f1])
        exp_slot = 0
        for k in range(length):
            f = f0 + k
            slot = int(cur_win[6][k])
            if partial[f]:
                assert slot == exp_slot
                exp_slot += 1
                ref_slot = int(ref[6][f])
                for s in range(s0, s1):
                    if W.informative_at(ev, kept, s, f):
                        assert_allclose(
                            cur_win[5][s - s0, slot],
                            ref[5][s, ref_slot],
                            rtol=1e-9,
                            atol=1e-10,
                        )
            else:
                assert slot == -1

    transitions = [
        (100, 300, 0, 5, False),  # initial
        (150, 350, 0, 5, False),  # shift right
        (120, 320, 0, 5, False),  # shift left
        (120, 320, 0, 5, False),  # no-op
        (120, 320, 0, 5, True),  # orientation flip (same range)
        (160, 260, 0, 5, True),  # shrink
        (110, 310, 0, 5, True),  # expand both sides
        (400, 580, 0, 5, False),  # disjoint
        (420, 550, 1, 4, False),  # sample slice change
        (420, 420, 1, 4, False),  # empty
        (0, 200, 0, 5, False),  # refill after empty
    ]
    for f0, f1, s0, s1, rev in transitions:
        cur = (*win[:9], rev)
        W.refill(cur, f0, f1, s0, s1)
        _verify(cur, f0, f1, s0, s1, rev)

    # Prove plogs are shifted in place (not recomputed) when partial/pmap match: plant sentinel on overlap slot.
    partial_idx = np.array(
        [f for f in range(60, 150) if partial[f] and W.informative_at(ev, kept, 0, f)],
        dtype=np.int64,
    )
    assert len(partial_idx) >= 2
    probe_f = int(partial_idx[0])
    old_slot = int(win[6][probe_f])
    sentinel = -999.25
    win[5][0, old_slot, 0] = sentinel
    W.refill(win, 50, 250, 0, 5)
    new_slot = int(win[6][probe_f - 50])
    assert new_slot < old_slot or int(partial[:50].sum()) == 0
    assert win[5][0, new_slot, 0] == sentinel  # exact bitwise copy by construction

    # Flip orientation without moving: sentinel also stays untouched (no redundant _fill_partial).
    W.refill((*win[:9], True), 50, 250, 0, 5)
    assert win[5][0, new_slot, 0] == sentinel  # exact bitwise copy by construction

    # Mutate `partial` inside the overlap (False->True, then True->False): invalidates reuse_plogs and recomputes!
    partial_all_cap = np.ones(sites, np.bool_)
    mut_partial = partial.copy()
    mut_win = _make_raw_win(ev, kept, partial_all_cap, haz, cap, founders, False)
    mut_win = (mut_win[0], mut_win[1], mut_partial, *mut_win[3:])
    W.refill(mut_win, 50, 250, 0, 5)
    s_slot = int(mut_win[6][probe_f - 50])
    mut_win[5][0, s_slot, 0] = sentinel
    flip_off = int(np.flatnonzero(~mut_partial[60:200] & kept[60:200])[0] + 60)
    mut_partial[flip_off] = True
    W.refill(mut_win, 50, 250, 0, 5)  # same range after mutation
    ref_v = np.empty(7, np.float64)
    assert W.site_values(ev, kept, mut_partial, 0, flip_off, ref_v) or not W.informative_at(ev, kept, 0, flip_off)
    if W.informative_at(ev, kept, 0, flip_off):
        assert_allclose(mut_win[5][0, int(mut_win[6][flip_off - 50])], ref_v[3:], rtol=1e-9, atol=1e-10)
    if W.informative_at(ev, kept, 0, probe_f):
        assert W.site_values(ev, kept, mut_partial, 0, probe_f, ref_v)
        assert_allclose(mut_win[5][0, int(mut_win[6][probe_f - 50])], ref_v[3:], rtol=1e-9, atol=1e-10)

    # Now mutate True->False while shifting right.
    mut_partial[flip_off] = False
    W.refill(mut_win, 55, 255, 0, 5)
    assert int(mut_win[6][flip_off - 55]) == -1
    if W.informative_at(ev, kept, 0, probe_f):
        assert_allclose(mut_win[5][0, int(mut_win[6][probe_f - 55])], ref_v[3:], rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("n_partial", [0, 1, 255, 256, 600])
def test_fill_partial_memo_parity_and_no_cross_call_staleness(n_partial):
    """`_fill_partial` matches `site_values` below and above the 256-column memo cutoff, handles
    out-of-domain triples, unkept/non-partial guards, offsets, and never retains cross-call state."""
    sites = 900
    samples = 6
    rng = np.random.default_rng(44609 + n_partial)
    ev = _INFO_TRIPLES[rng.integers(0, len(_INFO_TRIPLES), size=(samples, sites))].copy()
    ev[rng.random((samples, sites)) < 0.2] = 1.0
    kept = rng.random(sites) > 0.1
    partial = np.zeros(sites, np.bool_)
    base, c0, c1 = 100, 20, 20 + n_partial + 40
    pmap = np.full(sites, -1, np.int64)
    if n_partial:
        cols = np.arange(c0, c0 + n_partial)
        partial[base + cols] = True
        pmap[cols] = np.arange(n_partial, dtype=np.int64)
        # Inject out-of-domain triples and -0.0
        if n_partial >= 5:
            ev[1, base + cols[0]] = (-1.0, 0.5, 0.5)
            ev[1, base + cols[1]] = (1.5e6, 0.1, 0.1)
            ev[1, base + cols[2]] = (np.nan, 0.5, 0.5)
            ev[1, base + cols[3]] = (np.inf, 0.5, 0.5)
            ev[1, base + cols[4]] = (-0.0, 0.8, 0.2)
            kept[base + cols[:5]] = True
        # Non-partial column with a slot >= 0 must be ignored cleanly (no garbage copy).
        extra_col = c0 + n_partial + 10
        pmap[extra_col] = n_partial
        kept[base + extra_col] = True

    s0, s1 = 1, 5
    sentinel = -123.5
    plogs = np.full((s1 - s0, max(1, n_partial + 2), 4), sentinel, np.float64)
    W._fill_partial(ev, kept, partial, plogs, pmap, base, s0, s1, c0, c1)

    v = np.empty(7, np.float64)
    for s in range(s0, s1):
        r = s - s0
        for k in range(c0, c1):
            slot = int(pmap[k])
            if slot < 0:
                continue
            f = base + k
            if partial[f] and W.site_values(ev, kept, partial, s, f, v):
                # Identical float64 arithmetic via call-local exact-triple memo.
                assert_allclose(plogs[r, slot], v[3:], rtol=1e-9, atol=1e-10)
            else:
                assert np.all(plogs[r, slot] == sentinel)  # untouched sentinel by construction

    # Empty calls are no-ops.
    snap = plogs.copy()
    W._fill_partial(ev, kept, partial, plogs, pmap, base, s0, s1, c0, c0)
    W._fill_partial(ev, kept, partial, plogs, pmap, base, s0, s0, c0, c1)
    assert_array_equal(plogs, snap)  # exact copy by construction

    # Mutating ev between calls is immediately reflected (zero cross-call stale memo state).
    if n_partial >= 1:
        k0 = c0
        f0 = base + k0
        kept[f0] = True
        partial[f0] = True
        ev[s0, f0] = np.array([0.001, 0.998, 0.001], np.float32)
        W._fill_partial(ev, kept, partial, plogs, pmap, base, s0, s1, c0, c1)
        assert W.site_values(ev, kept, partial, s0, f0, v)
        assert_allclose(plogs[0, int(pmap[k0])], v[3:], rtol=1e-9, atol=1e-10)


def test_hazard_sum_canonical_dyadic_bitwise_parity_on_midpoint_and_random_gaps():
    """`_hazard_sum` and `_hazard_sum_direct` execute the identical IEEE-754 addition DAG, so `cost_value`,
    resident `_fill_costs`, streaming `_fill_costs` (any placement/orientation), and `boundary_costs`
    produce identical float32 switch-cost bits even on float32-midpoint-straddling gaps (ADV_REF_GA #1)."""
    W._clear_cost_index_cache()
    assert len(W._build_hazard_tree(np.empty(0, np.float64))) == 0

    # ADV_REF_GA #1 midpoint repro: K=6, lo=0.010000003191067698, haz[1]=lo-1e-16, haz[2:320]=4e-19.
    sites = 420
    ev = np.ones((1, sites, 3), np.float32)
    ev[0, 0] = _INFO_TRIPLES[0]
    ev[0, 320] = _INFO_TRIPLES[1]
    kept = np.ones(sites, np.bool_)
    haz = np.zeros(sites, np.float64)
    lo = 0.010000003191067698
    haz[1] = lo - 1e-16
    haz[2:320] = 4e-19

    cv_fwd = np.float32(W.cost_value(ev, kept, haz, 0, 320, 6, False))
    cv_rev = np.float32(W.cost_value(ev, kept, haz, 0, 0, 6, True))
    # Exact bit equality holds by construction: all routes share the same canonical dyadic DAG.
    assert cv_fwd.view(np.uint32) == cv_rev.view(np.uint32)

    offsets = np.array([0, 100, 320, sites], np.int64)
    bc = W.boundary_costs(ev, kept, haz, offsets, 6)
    assert np.float32(bc[2, 0]).view(np.uint32) == cv_fwd.view(np.uint32)

    for reverse in (False, True):
        res = np.empty((1, sites), np.float32)
        W._fill_costs(ev, kept, haz, res, 0, 0, 1, 0, sites, 6, reverse)
        probe = 0 if reverse else 320
        assert res[0, probe].view(np.uint32) == cv_fwd.view(np.uint32)
        for f0 in (0, 1, 40, 63, 64, 100, 200, 256, 300, 320):
            for length in (1, 17, 64, 128, 300):
                f1 = min(sites, f0 + length)
                if not (f0 <= probe < f1):
                    continue
                buf = np.empty((1, f1 - f0), np.float32)
                W._fill_costs(ev, kept, haz, buf, f0, 0, 1, 0, f1 - f0, 6, reverse)
                assert buf[0, probe - f0].view(np.uint32) == cv_fwd.view(np.uint32)

    # Randomized gaps including non-power-of-two sites, extremes, inf, and NaN.
    rng = np.random.default_rng(44611)
    n_sites = 5 * W._HAZ_LEAF * 13 + 37
    rhaz = rng.lognormal(mean=-8.0, sigma=6.0, size=n_sites).astype(np.float64)
    rhaz[300] = 0.0
    rhaz[900] = np.inf
    rhaz[1700] = np.nan
    tree = W._build_hazard_tree(rhaz)
    leaves = len(tree) >> 1
    assert leaves > 0 and (leaves & (leaves - 1)) == 0
    for _ in range(250):
        a = int(rng.integers(0, n_sites))
        b = int(rng.integers(a, n_sites + 1))
        g_tree = np.float64(W._hazard_sum(rhaz, tree, leaves, a, b))
        g_dir = np.float64(W._hazard_sum_direct(rhaz, a, b))
        if np.isnan(g_dir):
            assert np.isnan(g_tree)
        else:
            # Identical summation DAG by construction.
            assert g_tree.view(np.uint64) == g_dir.view(np.uint64)
    W._clear_cost_index_cache()


def test_cost_index_dtype_sig_oversized_skip_rlock_and_concurrent_gc(monkeypatch):
    """`_get_cost_index` uses a re-entrant lock, records dtypes in `meta_sig`, skips caching entries
    exceeding `_COST_INDEX_MAX_BYTES`, and stays race-free under concurrent calls + GC (ADV_REF_GA #5)."""
    W._clear_cost_index_cache()
    assert type(W._COST_INDEX_LOCK) is type(threading.RLock())
    with W._COST_INDEX_LOCK:
        assert W._COST_INDEX_LOCK.acquire(blocking=False)
        W._COST_INDEX_LOCK.release()

    sites = 9000
    ev = np.ones((2, sites, 3), np.float32)
    ev[0, 5] = _INFO_TRIPLES[0]
    ev[0, 8500] = _INFO_TRIPLES[1]
    kept = np.ones(sites, np.bool_)
    haz = np.full(sites, 1e-4, np.float64)
    missed = np.array([0], np.int64)

    W._get_cost_index(ev, kept, haz, missed)
    assert len(W._COST_INDEX_CACHE) == 1
    entry = next(iter(W._COST_INDEX_CACHE.values()))
    assert ev.dtype in entry.meta_sig and kept.dtype in entry.meta_sig and haz.dtype in entry.meta_sig
    old_token = entry.token
    # Mutating a dtype slot in the cached signature forces cache invalidation on next lookup.
    entry.meta_sig = (*entry.meta_sig[:-1], np.dtype(np.int64))
    W._get_cost_index(ev, kept, haz, missed)
    new_entry = next(iter(W._COST_INDEX_CACHE.values()))
    assert new_entry.token > old_token

    # ACT-13 removed fixed entry/byte caps; cache lifetime follows (ev, kept, haz) weakrefs.
    assert not hasattr(W, "_COST_INDEX_MAX_BYTES")
    assert not hasattr(W, "_COST_INDEX_MAX_ENTRIES")
    W._clear_cost_index_cache()
    for reverse in (False, True):
        ref = np.empty((2, sites), np.float32)
        W._fill_costs(ev, kept, haz, ref, 0, 0, 2, 0, sites, 4, reverse)
        buf = np.empty((2, 600), np.float32)
        f0 = 0 if reverse else 8200
        W._fill_costs(ev, kept, haz, buf, f0, 0, 2, 0, 600, 4, reverse)
        assert len(W._COST_INDEX_CACHE) == 1
        _assert_costs_match(buf, ref[:, f0 : f0 + 600])

    # Concurrent insertions + weakref GC evictions stay race-free and leave no orphans.
    W._clear_cost_index_cache()
    def _churn(tid: int) -> None:
        for _ in range(12):
            arr = np.ones((1, 5000, 3), np.float32)
            out = np.empty((1, 100), np.float32)
            W._fill_costs(arr, kept[:5000], haz[:5000], out, 4500, 0, 1, 0, 100, 3, False)
            del arr
            if tid % 2 == 0:
                gc.collect()

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_churn, range(4)))
    gc.collect()
    assert len(W._COST_INDEX_CACHE) == 0
