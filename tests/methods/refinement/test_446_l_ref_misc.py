"""Focused tests for L-17, L-18, L-23, B-01, M-12, and N-01 in assembly refinement."""

from __future__ import annotations

import dataclasses
import gc
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.assembly.refinement import (
    cache,
    component_workspace,
    gains,
    messages,
    parameters,
    proposals,
    run,
    seeded_search,
)


def _ref_plan_segments(first_block, end_block, any_dirty, use_dirty, blocks, states, offsets, win_cap):
    count = len(first_block)
    used = np.zeros(blocks, np.bool_)
    for i in range(count):
        if use_dirty and not any_dirty[i]:
            continue
        for b in range(int(first_block[i]), int(end_block[i])):
            used[b] = True
    seg_lo_l: list[int] = []
    seg_hi_l: list[int] = []
    b = 0
    while b < blocks:
        if not used[b]:
            b += 1
            continue
        r0 = b
        while b < blocks and used[b]:
            b += 1
        bounds = messages.segments(offsets[r0 : b + 1], states, win_cap)
        for u in range(len(bounds) - 1):
            seg_lo_l.append(r0 + int(bounds[u]))
            seg_hi_l.append(r0 + int(bounds[u + 1]))
    seg_lo = np.asarray(seg_lo_l, dtype=np.int64)
    seg_hi = np.asarray(seg_hi_l, dtype=np.int64)
    cand_seg_lo = np.zeros(count, np.int64)
    cand_seg_hi = np.zeros(count, np.int64)
    for i in range(count):
        if use_dirty and not any_dirty[i]:
            continue
        s0, s1 = int(first_block[i]), int(end_block[i])
        if s0 >= s1:
            continue
        lo = next(idx for idx in range(len(seg_lo) - 1, -1, -1) if seg_lo[idx] <= s0)
        elo = next(idx for idx in range(lo, len(seg_hi)) if seg_hi[idx] >= s1)
        cand_seg_lo[i] = lo
        cand_seg_hi[i] = elo + 1
    return seg_lo, seg_hi, cand_seg_lo, cand_seg_hi


def test_l17_plan_segments_parity_and_sublinear_in_blocks():
    rng = np.random.default_rng(17)
    cases = [
        # (blocks, first, end, dirty, use_dirty, win_cap)
        (0, [], [], [], False, 100),
        (50, [], [], [], False, 100),
        (50, [3, 10, 49], [3, 10, 49], [True, True, True], False, 100),
        (50, [3, 10], [8, 12], [False, False], True, 100),
        # Adjacent and overlapping intervals (must merge identically to boolean mask).
        (60, [20, 2, 5, 4, 30, 10], [25, 5, 10, 7, 31, 10], [True] * 6, False, 12),
        # Unsorted with dirty mask filtering out bridge intervals.
        (60, [20, 5, 2, 10], [22, 10, 5, 14], [True, False, True, True], True, 8),
        # Widely separated sparse pair inside large B.
        (10_000, [9_995, 2], [9_998, 5], [True, True], False, 10),
    ]
    for _ in range(25):
        blocks = int(rng.integers(5, 120))
        cnt = int(rng.integers(1, 30))
        fb = rng.integers(0, blocks, size=cnt, dtype=np.int64)
        eb = np.minimum(blocks, fb + rng.integers(0, 15, size=cnt, dtype=np.int64))
        dirty = rng.random(cnt) < 0.65
        cases.append((blocks, fb.tolist(), eb.tolist(), dirty.tolist(), bool(rng.integers(0, 2)), int(rng.integers(4, 40))))

    for blocks, first, end, dirty, use_dirty, win_cap in cases:
        sizes = rng.integers(1, 7, size=blocks, dtype=np.int64)
        offsets = np.empty(blocks + 1, dtype=np.int64)
        offsets[0] = 0
        if blocks:
            offsets[1:] = np.cumsum(sizes)
        fb = np.asarray(first, dtype=np.int64)
        eb = np.asarray(end, dtype=np.int64)
        ad = np.asarray(dirty if use_dirty else [], dtype=np.bool_)
        ref = _ref_plan_segments(fb, eb, ad, use_dirty, blocks, 15, offsets, win_cap)
        got = gains._plan_segments.py_func(fb, eb, ad, use_dirty, blocks, 15, offsets, win_cap)
        for g, r in zip(got, ref, strict=True):
            assert_array_equal(g, r)
        # Also exercise the compiled Numba path (exercises np.searchsorted + mergesort inside kernel).
        got_jit = gains._plan_segments(fb, eb, ad, use_dirty, blocks, 15, offsets, win_cap)
        for g, r in zip(got_jit, ref, strict=True):
            assert_array_equal(g, r)

    # Scaling sanity: single narrow window inside B=50_000 must stay fast (no O(B) scan/alloc).
    big_b = 50_000
    big_offsets = np.arange(big_b + 1, dtype=np.int64) * 3
    fb = np.array([25_000, 25_002], dtype=np.int64)
    eb = np.array([25_004, 25_006], dtype=np.int64)
    empty_b = np.empty(0, dtype=np.bool_)
    gains._plan_segments(fb, eb, empty_b, False, big_b, 10, big_offsets, 100)
    t0 = time.perf_counter()
    for _ in range(1000):
        gains._plan_segments(fb, eb, empty_b, False, big_b, 10, big_offsets, 100)
    assert time.perf_counter() - t0 < 0.25


def _ref_macro_context(component, l1_context):
    if l1_context is None:
        return None
    by_span = {}
    for ctx in l1_context:
        if ctx.start < component.start or ctx.stop > component.stop:
            continue
        rows = by_span.setdefault((ctx.start - component.start, ctx.stop - component.start), {})
        for row in np.asarray(ctx.rows, np.int64):
            rows.setdefault(tuple(row.tolist()), row)
    groups = sorted(by_span)
    if not groups or all(e - s == 1 for s, e in groups):
        return None
    return groups, [np.asarray(list(by_span[g].values()), np.int64) for g in groups]


def test_l18_macro_context_parity_gc_safety_and_mutability():
    assert run.macro_context(SimpleNamespace(start=0, stop=5), None) is None
    assert run.macro_context(SimpleNamespace(start=0, stop=5), ()) is None
    assert run.macro_context(SimpleNamespace(start=0, stop=5), []) is None

    # Unsorted tuple with duplicate spans (first-seen row order preserved), crossing spans, and 1-block spans.
    items = (
        SimpleNamespace(start=4, stop=6, rows=np.array([[2, 3], [0, 1]])),
        SimpleNamespace(start=0, stop=1, rows=np.array([[9]])),
        SimpleNamespace(start=4, stop=6, rows=np.array([[0, 1], [5, 6]])),
        SimpleNamespace(start=2, stop=5, rows=np.array([[1, 1, 1]])),
        SimpleNamespace(start=1, stop=3, rows=np.array([[4, 4]])),
        SimpleNamespace(start=6, stop=4, rows=np.empty((0, 0), np.int64)),  # inverted degenerate span
    )
    for start in range(0, 7):
        for stop in range(start, 8):
            comp = SimpleNamespace(start=start, stop=stop)
            got = run.macro_context(comp, items)
            ref = _ref_macro_context(comp, items)
            assert (got is None) == (ref is None)
            if got is not None:
                assert got[0] == ref[0]
                for ga, ra in zip(got[1], ref[1], strict=True):
                    assert_array_equal(ga, ra)

    # Mutable list inputs are not cached stale across in-place replacement.
    comp = SimpleNamespace(start=0, stop=4)
    mut = [SimpleNamespace(start=0, stop=3, rows=np.array([[1, 2, 3]]))]
    g0 = run.macro_context(comp, mut)
    assert g0 is not None
    assert_array_equal(g0[1][0], np.array([[1, 2, 3]]))
    mut[0] = SimpleNamespace(start=0, stop=3, rows=np.array([[7, 8, 9]]))
    g1 = run.macro_context(comp, mut)
    assert g1 is not None
    assert_array_equal(g1[1][0], np.array([[7, 8, 9]]))

    # Repeated same-length fresh tuples across eviction + GC never return stale cached entries.
    for val in range(run._MACRO_CONTEXT_CACHE_MAX * 3):
        fresh = (
            SimpleNamespace(start=0, stop=2, rows=np.array([[val, val + 1]])),
            SimpleNamespace(start=2, stop=4, rows=np.array([[val + 2, val + 3]])),
        )
        got = run.macro_context(comp, fresh)
        assert got is not None
        assert_array_equal(got[1][0], np.array([[val, val + 1]]))
        assert_array_equal(got[1][1], np.array([[val + 2, val + 3]]))
        del fresh
        gc.collect()
    assert len(run._MACRO_CONTEXT_CACHE) <= run._MACRO_CONTEXT_CACHE_MAX

    # Indexed lookup on large tuple stays O(log B + k).
    n_spans = 4000
    big_l1 = tuple(
        SimpleNamespace(start=2 * i, stop=2 * i + 2, rows=np.array([[i % 7, (i + 1) % 7]]))
        for i in range(n_spans)
    )
    comps = [SimpleNamespace(start=4 * j, stop=4 * j + 4) for j in range(n_spans // 2)]
    t0 = time.perf_counter()
    out = [run.macro_context(c, big_l1) for c in comps]
    assert time.perf_counter() - t0 < 1.5
    assert out[0] is not None and out[0][0] == [(0, 2), (2, 4)]
    assert out[-1] is not None and out[-1][0] == [(0, 2), (2, 4)]


@pytest.mark.parametrize("bins", [1, 2, 6])
@pytest.mark.parametrize("n_bg", [0, 4])
def test_l23_same_parent_bounds_skips_probe_loop_when_infinite(bins: int, n_bg: int):
    rng = np.random.default_rng(23 + bins * 10 + n_bg)
    samples, founders = 12, 4
    mi = rng.normal(0.0, 2.0, size=samples)
    mj = rng.normal(0.0, 2.0, size=samples)
    fi = rng.normal(0.0, 2.0, size=(samples, founders))
    fj = rng.normal(0.0, 2.0, size=(samples, founders))
    si = rng.normal(-1.0, 1.0, size=(samples, bins))
    sj = rng.normal(-1.0, 1.0, size=(samples, bins))
    pmax = rng.normal(0.0, 1.0, size=samples)
    hi = rng.normal(1.0, 1.0, size=samples)
    lo = hi - rng.uniform(0.1, 2.0, size=samples)
    arg = rng.integers(0, max(1, n_bg), size=samples, dtype=np.int64)
    parent_n = rng.normal(0.0, 1.0, size=(samples, max(1, n_bg)))
    bg = np.arange(n_bg, dtype=np.int64)
    prefix = rng.normal(-0.5, 0.5, size=(samples, n_bg, bins))
    suffix = rng.normal(-0.5, 0.5, size=(samples, n_bg, bins + 1))
    probes = rng.integers(0, max(1, n_bg), size=(samples, bins), dtype=np.int64)
    penalty = 2.5

    up_fin, low_fin = proposals._same_parent_bounds(
        mi, fi, si, 10.0, mj, fj, sj, 7.5, bins, pmax, hi, lo, arg, parent_n, bg, prefix, suffix, probes, penalty, 1e100
    )
    up_inf, low_inf = proposals._same_parent_bounds(
        mi, fi, si, 10.0, mj, fj, sj, 7.5, bins, pmax, hi, lo, arg, parent_n, bg, prefix, suffix, probes, penalty, math.inf
    )
    # Exact by construction: upper_sum is computed identically regardless of whether lb is evaluated.
    assert up_inf == up_fin
    assert np.isfinite(low_inf) and low_inf <= low_fin + 1e-10

    # When bins > 1 and n_bg > 0, NaN prefix/suffix/probes would poison lb if the probe loop ran; with inf it stays skipped.
    if bins > 1 and n_bg > 0:
        nan_prefix = np.full_like(prefix, np.nan)
        nan_suffix = np.full_like(suffix, np.nan)
        bad_probes = np.full_like(probes, 999_999)
        up_skip, low_skip = proposals._same_parent_bounds(
            mi, fi, si, 10.0, mj, fj, sj, 7.5, bins, pmax, hi, lo, arg, parent_n, bg,
            nan_prefix, nan_suffix, bad_probes, penalty, np.inf,
        )
        # Exact by construction: identical upper_sum and lower_sum with probe arrays untouched.
        assert up_skip == up_inf
        assert low_skip == low_inf


def _ref_surrogate_block_bins(positions, genetic_map, *, one_bin_morgans=0.0025, max_bins_per_block=4):
    pos = np.asarray(positions, dtype=np.int64).reshape(-1)
    length = len(pos)
    snap = component_workspace._SURROGATE_SNAP_REL
    if length == 0:
        return np.zeros(0, dtype=np.int64), 0, np.zeros(0, dtype=np.float64)
    if genetic_map is None:
        return np.zeros(length, dtype=np.int64), 1, np.zeros(1, dtype=np.float64)
    m = np.asarray(genetic_map.cumulative_morgans(pos), dtype=np.float64).reshape(-1)
    if length == 1:
        return np.zeros(1, dtype=np.int64), 1, np.array([float(m[0])], dtype=np.float64)
    span = float(genetic_map.interval_morgans(int(pos[0]), int(pos[-1])))
    if span <= 0.0 or span <= one_bin_morgans * (1.0 + snap) or max_bins_per_block == 1:
        return np.zeros(length, dtype=np.int64), 1, np.array([0.5 * (float(m[0]) + float(m[-1]))], dtype=np.float64)
    ratio = span / one_bin_morgans
    m_b = min(max_bins_per_block, max(1, int(math.ceil(ratio - snap * max(1.0, ratio)))))
    if m_b <= 1:
        return np.zeros(length, dtype=np.int64), 1, np.array([0.5 * (float(m[0]) + float(m[-1]))], dtype=np.float64)
    d_left = np.maximum(0.0, np.asarray(genetic_map.interval_morgans(int(pos[0]), pos), dtype=np.float64))
    d_right = np.maximum(0.0, np.asarray(genetic_map.interval_morgans(pos, int(pos[-1])), dtype=np.float64))
    diff = d_left - d_right
    mid_eps = snap * span
    left = diff < -mid_eps
    right = diff > mid_eps
    mid = ~(left | right)
    raw = np.empty(length, dtype=np.int64)
    even = (m_b % 2) == 0
    half_max = (m_b // 2 - 1) if even else (m_b // 2)
    right_top = m_b if even else (m_b - 1)
    if np.any(left):
        raw[left] = np.minimum(half_max, np.floor((d_left[left] / span) * m_b + snap).astype(np.int64))
    if np.any(mid):
        raw[mid] = m_b // 2
    if np.any(right):
        raw[right] = right_top - np.minimum(half_max, np.floor((d_right[right] / span) * m_b + snap).astype(np.int64))
    uniq, first_idx, counts = np.unique(raw, return_index=True, return_counts=True)
    n_bins = int(len(uniq))
    comp = np.repeat(np.arange(n_bins, dtype=np.int64), counts)
    centers = 0.5 * (m[first_idx] + m[first_idx + counts - 1])
    return np.ascontiguousarray(comp, np.int64), n_bins, np.ascontiguousarray(centers, np.float64)


def test_b01_surrogate_block_bins_linear_dedup_parity():
    gm = ChromosomeGeneticMap("c1", np.array([0.0, 1_000_000.0]), np.array([0.0, 0.1]))
    cold = ChromosomeGeneticMap("c1", np.array([0.0, 1_000_000.0]), np.array([0.0, 0.0]))
    rng = np.random.default_rng(1)
    pos_cases = [
        np.array([], dtype=np.int64),
        np.array([500], dtype=np.int64),
        np.array([0, 500_000], dtype=np.int64),
        np.array([0, 250_000, 500_000], dtype=np.int64),  # exact midpoint
        np.array([0, 1000, 2000, 498_000, 499_000, 500_000], dtype=np.int64),  # gapped interior bin
        np.sort(rng.integers(0, 1_000_000, size=250, dtype=np.int64)),
    ]
    for gmap in (None, cold, gm):
        for max_b in (1, 2, 3, 4, 5, 8):
            for pos in pos_cases:
                got = component_workspace.surrogate_block_bins(pos, gmap, max_bins_per_block=max_b)
                ref = _ref_surrogate_block_bins(pos, gmap, max_bins_per_block=max_b)
                assert got[1] == ref[1]
                assert_array_equal(got[0], ref[0])
                # Exact by construction: identical first_idx, last_idx, and 0.5 * (m[first] + m[last]).
                assert_array_equal(got[2], ref[2])


def test_m12_window_store_track_deduplicates_and_preserves_pin_order():
    track_b = parameters.WINDOW_STORE_TRACK_BYTES
    # Store 3 small entries; size each via pickle payload length + overhead.
    store = cache.WindowStore(limit=100_000)
    assert store.claim("k1", tag="fitA") is None
    store.store("k1", b"a" * 100, tag="fitA")
    store.release("k1")
    used_after_first = store.used

    # Repeated hits on the same (tag, key) must not inflate `used` or evict siblings.
    for _ in range(500):
        assert store.claim("k1", tag="fitA") == b"a" * 100
    assert store.used == used_after_first
    assert len(store.tracked["fitA"]) == 1
    assert store.statistics["evictions"] == 0

    # Duplicate store call also does not inflate `used`.
    store.store("k1", b"a" * 100, tag="fitA")
    assert store.used == used_after_first

    # Pin preserves first-seen insertion order when limit // 2 only fits the first 2 of 3 entries.
    entry_size = store.entries["k1"][1]
    ordered_store = cache.WindowStore(limit=4 * entry_size + 1000)
    for k in ("first", "second", "third"):
        assert ordered_store.claim(k, tag="t1") is None
        ordered_store.store(k, b"x" * 100, tag="t1")
        ordered_store.release(k)
    # Re-hit "first" and "third" before pinning: order must stay first, second, third.
    ordered_store.claim("third", tag="t1")
    ordered_store.claim("first", tag="t1")
    assert ordered_store.used == 3 * entry_size + 3 * track_b
    ordered_store.pin("t1")
    assert list(ordered_store.pinned) == ["first", "second"]
    assert "third" in ordered_store.entries
    assert ordered_store.pinned_bytes == 2 * entry_size
    assert ordered_store.used == 3 * entry_size

    # Overflowing WINDOW_STORE_TRACKED_FITS subtracts exact distinct tracked bytes.
    evict_store = cache.WindowStore(limit=1_000_000)
    evict_store.store("shared", b"z", tag=None)
    base_used = evict_store.used
    n_tags = parameters.WINDOW_STORE_TRACKED_FITS + 10
    for idx in range(n_tags):
        tag = f"f{idx}"
        for _ in range(5):
            evict_store.claim("shared", tag=tag)
    assert len(evict_store.tracked) == parameters.WINDOW_STORE_TRACKED_FITS
    assert evict_store.used == base_used + parameters.WINDOW_STORE_TRACKED_FITS * track_b


def test_n01_parameter_and_cap_seeds_contract():
    assert parameters.SEEDED_SEARCH_MAX_SEEDS == 128
    assert type(parameters.SEEDED_SEARCH_MAX_SEEDS) is int
    assert "SEEDED_SEARCH_MAX_SEEDS" in parameters.__all__
    assert "SEEDED_SEARCH_MAX_SEEDS" in parameters.PARAMETER_PROVENANCE
    assert "seeded_search_max_seeds" not in {f.name for f in dataclasses.fields(parameters.RefinementParameters)}

    rng = np.random.default_rng(101)
    width = 5
    incumbent = np.array([0, 0, 0, 0, 0], dtype=np.int64)

    for reverse in (False, True):
        # 1. len(seeds) <= 128 (including 116 and exact 128) is returned unchanged.
        for n_distinct in (10, 116, 128):
            pool = np.zeros((n_distinct, width), dtype=np.int64)
            for i in range(n_distinct):
                pool[i, 0] = i // 32
                pool[i, 1] = i % 32
            seeds = seeded_search.unique.py_func(pool, len(pool), incumbent, reverse)
            assert len(seeds) == n_distinct
            wish = pool[1:]
            capped = seeded_search._cap_seeds.py_func(seeds, wish, incumbent, 128)
            assert_array_equal(capped, seeds)

        # 2. len(seeds) > 128 retains incumbent (even with 0 carriers) + top (-carrier_count, before).
        n_distinct = 180
        pool = np.zeros((n_distinct, width), dtype=np.int64)
        for i in range(n_distinct):
            pool[i, 0] = i // 16
            pool[i, 1] = i % 16
        seeds = seeded_search.unique.py_func(pool, len(pool), incumbent, reverse)
        assert len(seeds) == n_distinct
        assert_array_equal(seeds[0], incumbent)

        # Build wishes with incumbent having 0 carriers and varied/tied counts on non-incumbent seeds.
        wish_rows = []
        counts_map = {}
        for idx in range(1, n_distinct):
            c = 1 if idx % 3 == 0 else (4 if idx % 11 == 0 else 2)
            counts_map[tuple(seeds[idx].tolist())] = c
            wish_rows.extend([seeds[idx]] * c)
        wish = np.asarray(wish_rows, dtype=np.int64)

        got = seeded_search._cap_seeds.py_func(seeds, wish, incumbent, 128)
        assert got.shape == (128, width)
        assert_array_equal(got[0], incumbent)
        # Exact reference: incumbent + top 127 by (-count, before_rank), then re-sorted by before_rank.
        non_inc = list(range(1, n_distinct))
        non_inc.sort(key=lambda i: (-counts_map[tuple(seeds[i].tolist())], i))
        keep_idx = sorted([0] + non_inc[:127])
        assert_array_equal(got, seeds[keep_idx])

        # Invariant to arbitrary permutation of wish rows.
        perm = rng.permutation(len(wish))
        got_perm = seeded_search._cap_seeds.py_func(seeds, wish[perm], incumbent, 128)
        assert_array_equal(got_perm, got)


def test_n01_search_core_caps_at_128_and_is_sample_order_invariant():
    rng = np.random.default_rng(202)
    width = 2
    rmax = 16  # 16 * 16 = 256 possible 2-unit paths (> 128)
    k = 1
    q = 1
    unit = np.array([0, 1], dtype=np.int64)
    bins = np.array([0, 1, 2], dtype=np.int64)
    cands = np.concatenate([np.arange(rmax, dtype=np.int64), np.arange(rmax, dtype=np.int64)])
    offsets = np.array([0, rmax, 2 * rmax], dtype=np.int64)
    incumbent = np.array([0, 0], dtype=np.int64)
    fz = np.array([0], dtype=np.int64)
    bg = np.empty(0, dtype=np.int64)
    penalty = 1.0
    tol = 1e-6

    def _run_for_pairs(pairs: np.ndarray, reverse: bool = False):
        m = len(pairs)
        fe = np.full((m, 2, rmax, k), -10.0, dtype=np.float64)
        for s in range(m):
            fe[s, 0, pairs[s, 0], 0] = 0.0
            fe[s, 1, pairs[s, 1], 0] = 0.0
        be = np.empty((m, 2, 0), dtype=np.float64)
        start = np.zeros((m, q), dtype=np.float64)
        end = np.zeros((m, q), dtype=np.float64)
        upper = np.zeros((width + 1, m, q), dtype=np.float64)
        stats = np.zeros(8, dtype=np.int64)
        best, gain, stats = seeded_search._search_core(
            fe, be, unit, bins, cands, offsets, incumbent, fz, bg, penalty, start, end, upper, tol, reverse, stats
        )
        return best, gain, stats

    # 160 samples all wanting distinct non-incumbent paths -> 161 unique seeds -> capped to 128.
    all_pairs = np.array([(a, b) for a in range(rmax) for b in range(rmax) if (a, b) != (0, 0)], dtype=np.int64)
    pairs_160 = all_pairs[:160].copy()
    best_a, gain_a, stats_a = _run_for_pairs(pairs_160)
    assert int(stats_a[2]) == parameters.SEEDED_SEARCH_MAX_SEEDS

    perm = rng.permutation(len(pairs_160))
    best_b, gain_b, stats_b = _run_for_pairs(pairs_160[perm])
    assert_array_equal(best_b, best_a)
    assert_array_equal(stats_b, stats_a)
    # Tolerance accommodates float reduction-order drift across permuted samples, far below tol=1e-6.
    assert gain_b == pytest.approx(gain_a, rel=1e-9, abs=1e-10)

    # 200 samples with only 40 distinct paths (<= 128) -> all 41 seeds (incl. incumbent) retained.
    pairs_200_few = np.tile(all_pairs[:40], (5, 1))
    _, _, stats_few = _run_for_pairs(pairs_200_few)
    assert int(stats_few[2]) == 41

    # 115 samples with distinct paths (<= 128) -> all 116 seeds retained unchanged.
    _, _, stats_small = _run_for_pairs(all_pairs[:115])
    assert int(stats_small[2]) == 116
