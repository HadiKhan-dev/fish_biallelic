"""Regression and complexity-bound tests for v4.46.0 discovery <= O(K^3 log K) fixes (U-DIS-1..6)."""

from __future__ import annotations

import ast
import dataclasses
import sys
import tracemalloc
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import _discovery_builders as B
import numpy as np
import pytest

from haplotype_reconstruction.core.ties import BlockQuanta, TieCounter
from haplotype_reconstruction.science.discovery import (
    landmarks,
    moves,
    panel,
    parameters as disc_params,
    residual_births,
    search,
    shadows,
)
from haplotype_reconstruction.science.discovery.fixed_k import assign as fk_assign
from haplotype_reconstruction.science.discovery.fixed_k import fit as fk_fit
from haplotype_reconstruction.science.discovery.fixed_k.workspace import FIXED_POINT_CACHE_ENTRIES
from haplotype_reconstruction.science.discovery.marginal import PanelScore, ScoreWorkspace
from haplotype_reconstruction.science.discovery.parameters import (
    ARCHIVE_TIED_SCIENCE_BASE,
    ARCHIVE_TIED_SCIENCE_PER_FOUNDER,
    FIT_PANELS_COLLAPSE_BASE,
    GAUGE_CUT_SDP_MAX_RANK,
    MAX_TIED_PARTNER_ROUTES,
    DiscoveryParameters,
    FixedKModelParameters,
    ResidualBirthParameters,
    SearchParameters,
)

ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# U-DIS-5: O(K L log K) row sort, _unknown_alleles_binned, replacements RAM,
#          and heavily-tied _Archive science cap.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.bool_, np.int64, np.uint8])
@pytest.mark.parametrize("shape", [(0, 5), (1, 5), (5, 0), (17, 1), (32, 20), (45, 64)])
def test_u_dis_5_lexicographic_row_order_matches_lexsort_and_is_stable(dtype, shape):
    rng = np.random.default_rng(100 + shape[0] * 7 + shape[1])
    k, length = shape
    if dtype is np.bool_:
        rows = rng.integers(0, 2, size=(k, length)).astype(np.bool_)
    elif dtype is np.uint8:
        rows = rng.integers(0, 4, size=(k, length), dtype=np.uint8)
    else:
        rows = rng.integers(-2, 3, size=(k, length), dtype=np.int64)
    # Inject repeated rows and long shared prefixes to exercise stability and merge comparisons.
    if k >= 4 and length >= 4:
        rows[2] = rows[0]
        rows[3] = rows[0]
        rows[3, -1] = not rows[0, -1] if dtype is np.bool_ else (rows[0, -1] ^ 1)
    got = panel.lexicographic_row_order(rows)
    expected = np.lexsort(rows.T[::-1]).astype(np.int64) if (k > 0 and length > 0) else np.arange(k, dtype=np.int64)
    np.testing.assert_array_equal(got, expected)

    if dtype is np.int64:
        ro = rows.copy()
        ro.setflags(write=False)
        np.testing.assert_array_equal(panel.lexicographic_row_order(ro), expected)


def test_u_dis_5_unique_rows_and_canonical_solution_exact_parity():
    rng = np.random.default_rng(77)
    rows = rng.integers(0, 2, size=(36, 40), dtype=np.int64)
    rows[10] = rows[0]
    rows[20] = rows[5]
    rows[35] = rows[0]
    got = panel.unique_rows(rows)
    expected = np.unique(rows, axis=0)
    np.testing.assert_array_equal(got, expected)
    assert got.flags.c_contiguous and got.dtype == np.int64

    # Signed-byte unsigned ordering (e.g. -1 -> 255) in _canonical_panel_kernel.
    signed = np.array([[0, 1], [-1, 0], [0, 0], [1, 0], [-1, 0]], dtype=np.int64)
    asg = np.array([[1, 2], [4, 5]], dtype=np.int64)
    ch, ca, cb, inv = panel._canonical_panel_kernel(signed, asg)
    ref_order = sorted(range(len(signed)), key=lambda i: (signed[i].astype(np.int8).tobytes(), i))
    np.testing.assert_array_equal(ch, signed[ref_order])
    assert cb.tobytes() == signed[ref_order].astype(np.int8).tobytes()
    np.testing.assert_array_equal(inv[ref_order], np.arange(len(signed)))
    assert tuple(ca[0].tolist()) == tuple(sorted((int(inv[1]), int(inv[2]))))
    assert tuple(ca[1].tolist()) == (int(inv[4]), 5)


def test_u_dis_5_unknown_alleles_binned_dedup_matches_membership_mask():
    rng = np.random.default_rng(91)
    k, n, length = 12, 8, 24
    n_pairs = k * (k + 1) // 2
    n_states = n_pairs + k + 1
    obs = rng.random((n, length)) < 0.7
    mask = np.zeros((n, n_states), dtype=np.uint8)
    for s in range(n):
        if s % 2 == 0:
            # Heavily tied across all known pairs.
            mask[s, :n_pairs] = 1
        elif s == 1:
            mask[s, :5] = 1
        else:
            mask[s, n_pairs + (s % k)] = 1
    asg = np.full((n, 2), k, dtype=np.int64)
    rle = panel.whole_block_bin_assignments(k, length, asg, mask)
    ref = panel.unknown_alleles(asg, obs, k, tie_mask=mask)
    got = panel.unknown_alleles(asg, obs, k, bin_assignments=rle)
    np.testing.assert_array_equal(got, ref)


def _reference_replacement_keys(parent, births, limit, reverse):
    width = parent.sites
    pool = [b for b in panel.deduplicate(births, reverse=reverse) if b.k == parent.k + 1]
    from haplotype_reconstruction.core.ties import fixed_policy, tie_classes

    classes = tie_classes(
        [b.nll for b in pool],
        fixed_policy("discovery.replacement", panel._nll_quantum(pool, None), reverse=reverse).quantum(),
        content=[b.key for b in pool],
        reverse=reverse,
    )
    by_class = {}
    for idx in classes.order:
        by_class.setdefault(int(classes.classes[int(idx)]), []).append(pool[int(idx)])
    seen = {parent.key}
    desc, dcls = [], []
    for cls in sorted(by_class):
        unit = {}
        for b in by_class[cls]:
            buckets = moves._row_usage_buckets(b)
            for d in range(b.k):
                off = d * width
                key = b.key[:off] + b.key[off + width :]
                if key in seen:
                    continue
                bk = int(buckets[d])
                prev = unit.get(key)
                if prev is None or bk < prev[0]:
                    unit[key] = (bk, b, d)
        by_b = {}
        for key, (bk, _, _) in unit.items():
            by_b.setdefault(bk, []).append(key)
        for bk in sorted(by_b):
            for key in sorted(by_b[bk], reverse=reverse):
                _, b, d = unit[key]
                desc.append((key, b, d))
                dcls.append((cls, bk))
        seen.update(unit)
    omissions = []
    retained, _ = panel.whole_class_cut(
        desc, dcls, limit, omissions, cause="replacement", scope=f"K={parent.k} birth NLL classes"
    )
    return [item[0] for item in retained], len(desc) - len(retained), omissions


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("limit", [1, 3, 6, 50])
def test_u_dis_5_replacements_matches_reference_exact_and_bounds_ram(monkeypatch, reverse, limit):
    rng = np.random.default_rng(123)
    k, length, n = 5, 16, 10
    base = B.distinct_rows(rng, k + 12, length)
    quanta = BlockQuanta.floors()

    def make_sol(rows, nll, asg_rows=None):
        rows = panel.unique_rows(rows)
        asg = np.zeros((n, 2), dtype=np.int64) if asg_rows is None else asg_rows
        return panel.canonical_solution(
            (rows, asg, np.full(n, nll / n), np.zeros(n, dtype=np.int64), 0, float(nll)), None, quanta
        )

    parent = make_sol(base[:k], 20.0)
    births = []
    for i in range(k, k + 10):
        asg = np.column_stack([rng.integers(0, k + 1, size=n), rng.integers(0, k + 1, size=n)])
        nll = 10.0 if i < k + 4 else (10.0 + 0.1 * quanta.nll if i < k + 6 else 12.0)
        births.append(make_sol(np.vstack([base[:k], base[i : i + 1]]), nll, asg))
    # Also add a birth replacing one row of parent so deletion overlaps happen across births.
    births.append(make_sol(np.vstack([base[1:k], base[k : k + 2]]), 10.0))

    sim = B.simulate_block(5, n=n, length=length, k=2, depth=3.0)
    ws = fk_fit.prepare_workspace(sim.likelihoods, sim.observed, FixedKModelParameters(), quanta, bin_reset=B.BIN_RESET, reverse=reverse)
    captured = []

    def fake_screen(_ws, starts, _width, _phase, _om):
        captured.extend(panel.panel_key(s) for s in starts)
        return starts

    monkeypatch.setattr(moves, "_screen_starts", fake_screen)
    monkeypatch.setattr(moves, "fit_panels", lambda _ws, _s, _it: ((), ()))
    om_got = []
    _, omitted_got = moves.replacements(ws, parent, births, DiscoveryParameters(), limit=limit, omissions=om_got)
    ref_keys, omitted_ref, om_ref = _reference_replacement_keys(parent, births, limit, reverse)
    assert captured == ref_keys
    assert omitted_got == omitted_ref
    assert om_got == om_ref


def test_u_dis_5_replacements_k30_peak_memory_is_bounded(monkeypatch):
    rng = np.random.default_rng(303)
    k, length, n = 30, 800, 4
    pool_rows = B.distinct_rows(rng, k + 180, length)
    quanta = BlockQuanta.floors()
    parent = panel.canonical_solution(
        (pool_rows[:k], np.zeros((n, 2), dtype=np.int64), np.zeros(n), np.zeros(n, dtype=np.int64), 0, 50.0),
        None,
        quanta,
    )
    births = [
        panel.canonical_solution(
            (
                np.vstack([pool_rows[:k], pool_rows[i : i + 1]]),
                np.zeros((n, 2), dtype=np.int64),
                np.zeros(n),
                np.zeros(n, dtype=np.int64),
                0,
                40.0 + (i % 5) * 0.5,
            ),
            None,
            quanta,
        )
        for i in range(k, k + 180)
    ]
    gl = np.full((n, length, 3), 1.0 / 3.0)
    obs = np.ones((n, length), dtype=bool)
    ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), quanta, bin_reset=B.BIN_RESET)
    monkeypatch.setattr(moves, "_screen_starts", lambda _ws, starts, *_a: [])
    monkeypatch.setattr(moves, "fit_panels", lambda *_a: ((), ()))
    tracemalloc.start()
    _, omitted = moves.replacements(ws, parent, births, DiscoveryParameters(), limit=64)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # 180 * 31 = 5,580 full 24 KB keys would be ~134 MB; rank-based streaming stays far below 40 MB.
    assert peak < 40 * 1024 * 1024, f"peak RAM too high: {peak}"
    assert omitted > 4000


def test_u_dis_5_archive_caps_heavily_tied_known_key_calls(monkeypatch):
    k, n, length = 6, 4, 16
    cap = max(ARCHIVE_TIED_SCIENCE_BASE, ARCHIVE_TIED_SCIENCE_PER_FOUNDER * k)
    rng = np.random.default_rng(55)
    n_pairs = k * (k + 1) // 2
    n_states = n_pairs + k + 1
    mask = np.zeros((n, n_states), dtype=np.uint8)
    mask[:, :n_pairs] = 1
    # Ensure tie_states exceeds 4 * k * n (here 21 * 4 = 84 <= 96, so use k = 10 -> 55 * 4 = 220 > 160).
    k = 10
    cap = max(ARCHIVE_TIED_SCIENCE_BASE, ARCHIVE_TIED_SCIENCE_PER_FOUNDER * k)
    n_pairs = k * (k + 1) // 2
    mask = np.zeros((n, n_pairs + k + 1), dtype=np.uint8)
    mask[:, :n_pairs] = 1
    asg = np.full((n, 2), k, dtype=np.int64)
    rle = panel.whole_block_bin_assignments(k, length, asg, mask)
    assert len(rle.tie_states) > 4 * k * n
    obs = np.ones((n, length), dtype=bool)
    archive = search._Archive(2, BlockQuanta.floors(), lambda s: s.key, TieCounter(), observed=obs)
    calls = 0
    orig = search.known_content_key

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(search, "known_content_key", counted)
    # Single huge batch of cap + 40 distinct heavily-tied panels should skip _unknown_alleles_binned whole-batch.
    rows_pool = B.distinct_rows(rng, k + cap + 50, length)
    sols = [
        panel.canonical_solution(
            (np.vstack([rows_pool[: k - 1], rows_pool[k - 1 + i : k + i]]), asg, np.zeros(n), np.zeros(n, dtype=np.int64), 0, 10.0, None, None, rle),
            None,
            BlockQuanta.floors(),
        )
        for i in range(cap + 40)
    ]
    archive.add(sols)
    # D04-19: bounded archive_unknown_alleles handles heavily-tied panels in O(N B K + N L K) without disabling dedup.
    assert calls == len(sols)
    assert archive.heavy_science_skipped is False
    assert [o for o in archive.omissions if o["cause"] == "archive_tied_science_key_fallback"] == []


# ---------------------------------------------------------------------------
# U-DIS-1: O(log K) data_births budgets, O(1) replacement limit, data_birth_cache,
#          and O(N B_hmm K^2) death_drop_costs pre-screen.
# ---------------------------------------------------------------------------
def test_u_dis_1_budgets_preserve_small_k_and_grow_sublinearly():
    sp = SearchParameters()
    # Unchanged for K <= 11.
    for k in range(1, 12):
        assert sp.data_birth_attempts(k) == max(16, 2 * (k + 1)) * 3
        assert sp.data_birth_children(k) == (k + 1) * 3
    # Strictly O(log K) at large K (far below linear 6(K+1) / 3(K+1)).
    assert sp.data_birth_attempts(30) == 90 < 186
    assert sp.data_birth_children(30) == 45 < 93
    assert sp.data_birth_attempts(1024) <= 6 * 12 * 3
    assert sp.data_birth_children(1024) <= 3 * 12 * 3
    # Monotonic non-decreasing.
    for k in range(1, 64):
        assert sp.data_birth_attempts(k) <= sp.data_birth_attempts(k + 1)
        assert sp.data_birth_children(k) <= sp.data_birth_children(k + 1)
    # Replacement limit unchanged for K <= 15, constant O(1) = 64 above.
    assert sp.replacement_children_limit(15) == 64
    assert sp.replacement_children_limit(30) == 64
    assert sp.replacement_children_limit(1000) == 64


def test_u_dis_1_data_births_cache_avoids_recompute(monkeypatch):
    sim = B.simulate_block(17, n=12, length=12, k=3, depth=5.0)
    cfg = DiscoveryParameters()
    ws = fk_fit.prepare_workspace(sim.likelihoods, sim.observed, cfg.model, bin_reset=B.BIN_RESET)
    growth = moves.growth_inputs(sim.likelihoods, sim.observed)
    parent = panel.canonical_solution(fk_fit.fit_starts(ws, [sim.founders[:1]], 10)[0], ws)
    cache = {}
    calls = 0
    orig = moves.fit_families

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(moves, "fit_families", counted)
    r1 = moves.data_births(ws, parent, growth, cfg.model.max_iterations, cfg.search, cache=cache)
    first_calls = calls
    r2 = moves.data_births(ws, parent, growth, cfg.model.max_iterations, cfg.search, cache=cache)
    assert first_calls >= 1
    assert calls == first_calls
    assert r1 is r2


def test_u_dis_1_death_drop_costs_matches_exact_single_bin_and_is_symmetric():
    rng = np.random.default_rng(404)
    k, n, length = 6, 16, 16
    founders = B.distinct_rows(rng, k, length)
    sim = B.simulate_block(404, n=n, length=length, k=k, depth=4.0, founders=founders)
    # Huge max_bin_morgans forces 1 HMM bin so switching is impossible and death_drop_costs is exact.
    model = FixedKModelParameters(max_bin_morgans=10.0)
    zero_iv = np.zeros(length - 1, dtype=np.float64)
    ws = fk_fit.prepare_workspace(sim.likelihoods, sim.observed, model, bin_reset=B.BIN_RESET, intervals=zero_iv)
    assert ws.n_bins == 1
    h = panel.unique_rows(founders)
    got = fk_assign.death_drop_costs(ws, h)
    exact = np.array([float(fk_fit.fit_starts(ws, [np.delete(h, r, axis=0)], 0)[0][5]) for r in range(k)])
    np.testing.assert_allclose(got, exact, rtol=1e-9, atol=1e-10)

    # Row permutation, 0/1 swap, and chromosome mirror invariance.
    perm = rng.permutation(k)
    np.testing.assert_allclose(fk_assign.death_drop_costs(ws, h[perm]), got[perm], rtol=1e-9, atol=1e-10)
    ws_sw = fk_fit.prepare_workspace(
        np.ascontiguousarray(sim.likelihoods[..., ::-1]), sim.observed, model, bin_reset=B.BIN_RESET, intervals=zero_iv
    )
    np.testing.assert_allclose(fk_assign.death_drop_costs(ws_sw, 1 - h), got, rtol=1e-9, atol=1e-10)
    ws_mir = fk_fit.prepare_workspace(
        np.ascontiguousarray(sim.likelihoods[:, ::-1, :]),
        np.ascontiguousarray(sim.observed[:, ::-1]),
        model,
        bin_reset=B.BIN_RESET,
        intervals=zero_iv,
    )
    np.testing.assert_allclose(fk_assign.death_drop_costs(ws_mir, np.ascontiguousarray(h[:, ::-1])), got, rtol=1e-9, atol=1e-10)


def test_u_dis_1_data_births_single_parent_count_rest_matches_exact():
    sim = B.simulate_block(19, n=20, length=12, k=3, depth=4.0)
    cfg = replace(DiscoveryParameters(), search=replace(SearchParameters(), data_birth_attempts_factor=1))
    ws = fk_fit.prepare_workspace(sim.likelihoods, sim.observed, cfg.model, bin_reset=B.BIN_RESET)
    growth = moves.growth_inputs(sim.likelihoods, sim.observed)
    parent = panel.canonical_solution(fk_fit.fit_starts(ws, [sim.founders[:1]], 10)[0], ws)
    out = moves.data_births(ws, parent, growth, cfg.model.max_iterations, cfg.search)
    # Every omission count must be non-negative and exact.
    assert all(item["count"] >= 0 for item in out.omissions)
    assert out.omitted == sum(item["count"] for item in out.omissions)


# ---------------------------------------------------------------------------
# U-DIS-2: Indexed shadow evidence parity, symmetric-tie frontier cap (no 2^K),
#          drop screening, and exact_budget enforcement.
# ---------------------------------------------------------------------------
def test_u_dis_2_indexed_shadow_evidence_matches_unindexed_binned():
    rng = np.random.default_rng(88)
    k, n, length = 8, 16, 20
    h = B.distinct_rows(rng, k, length)
    gl = rng.uniform(0.05, 0.95, size=(n, length, 3))
    gl /= gl.sum(axis=2, keepdims=True)
    obs = rng.random((n, length)) < 0.85
    active = obs.any(axis=1)
    ll = np.where(obs[:, :, None], np.log(gl), 0.0)
    bin_starts = np.array([0, 7, 14], dtype=np.int64)
    bin_stops = np.array([7, 14, 20], dtype=np.int64)
    seg_offsets = np.arange(0, 3 * n + 1, 3, dtype=np.int32)
    seg_bstart = np.tile(np.array([0, 1, 2], dtype=np.int32), n)
    seg_bstop = np.tile(np.array([1, 2, 3], dtype=np.int32), n)
    raw = rng.integers(0, k + 1, size=(3 * n, 2), dtype=np.int16)
    seg_a = np.ascontiguousarray(np.minimum(raw[:, 0], raw[:, 1]))
    seg_b = np.ascontiguousarray(np.maximum(raw[:, 0], raw[:, 1]))
    for arr in (bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b):
        arr.setflags(write=False)
    _, co, cs, cg = shadows._build_carrier_seg_index(k, seg_offsets, seg_a, seg_b, active)
    for r in range(k):
        for x in range(k):
            if r == x:
                continue
            ref_v, _, ref_n = shadows._dropout_null_evidence_binned(
                h, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, active, ll, obs, r, x
            )
            got_v, got_n = shadows._dropout_null_evidence_indexed(
                h, bin_starts, bin_stops, seg_bstart, seg_bstop, seg_a, seg_b, ll, obs, co, cs, cg, r, x
            )
            assert got_n == ref_n
            np.testing.assert_allclose(got_v, ref_v, rtol=1e-9, atol=1e-10)


def test_u_dis_2_symmetric_tie_frontier_stays_bounded_not_exponential(monkeypatch):
    # Symmetric identity-matrix panel H = I_K with K = 16 where every row is a tied shadow and every
    # deletion ties on exact score: C(16, 8) = 12,870 without the beam cap; with beam_width=2 -> <= 4!
    k = 16
    h0 = np.eye(k, dtype=np.int64)
    n = 4
    gl = np.full((n, k, 3), 1.0 / 3.0)
    obs = np.ones((n, k), dtype=bool)
    active = np.ones(n, dtype=bool)
    cfg = DiscoveryParameters()
    ws = fk_fit.prepare_workspace(gl, obs, cfg.model, bin_reset=B.BIN_RESET)
    sws = ScoreWorkspace(gl, obs, np.full(k - 1, 1e-4), ws.unknown_copy_mass)
    asg = np.full((n, 2), k, dtype=np.int64)
    sol0 = panel.canonical_solution((h0, asg, np.zeros(n), np.zeros(n, dtype=np.int64), 0, 10.0), ws)
    sc0 = PanelScore(sol0, -100.0, 0.0, 0.0, -100.0)
    score_cache = {sol0.key: sc0}

    max_starts_seen = 0
    total_scored = 0

    monkeypatch.setattr(shadows, "shadow_drop_candidates", lambda h, *_a, **_kw: tuple(range(h.shape[0])) if h.shape[0] > 1 else ())

    def fake_fit_panels(_ws, starts, _it, *, omissions=None):
        nonlocal max_starts_seen
        max_starts_seen = max(max_starts_seen, len(starts))
        sols = tuple(
            panel.canonical_solution(
                (s, np.full((n, 2), s.shape[0], dtype=np.int64), np.zeros(n), np.zeros(n, dtype=np.int64), 0, 10.0),
                ws,
            )
            for s in starts
        )
        return sols, sols

    def fake_score(_sws, novel, _act):
        nonlocal total_scored
        total_scored += len(novel)
        return [PanelScore(s, -100.0 + (k - s.k), 0.0, 0.0, -100.0 + (k - s.k)) for s in novel]

    monkeypatch.setattr(shadows, "fit_panels", fake_fit_panels)
    monkeypatch.setattr(shadows, "score_solutions", fake_score)
    monkeypatch.setattr(shadows, "death_drop_costs", lambda _ws, h: np.zeros(h.shape[0], dtype=np.float64))
    monkeypatch.setattr(
        shadows,
        "fit_starts",
        lambda _ws, starts, _it: [
            (s, np.full((n, 2), s.shape[0], dtype=np.int64), np.zeros(n), np.zeros(n, dtype=np.int64), 0, 10.0)
            for s in starts
        ],
    )
    omissions = []
    merged, added_exact, _, changed = shadows.merge_dropout_shadows(
        (sc0,),
        likelihood=gl,
        observed=obs,
        active=active,
        workspace=ws,
        score_workspace=sws,
        score_cache=score_cache,
        max_iterations=5,
        quantum=ws.quanta.nll,
        content=lambda s: s.key,
        reverse=False,
        beam_width=2,
        screen_width=2,
        exact_budget=20,
        omissions=omissions,
    )
    assert changed
    assert len(merged) <= 4
    assert max_starts_seen <= 4
    assert added_exact <= 40 and total_scored == added_exact
    assert any("shadow_" in item["cause"] for item in omissions)


def test_u_dis_2_symmetric_orbit_cap_is_equivariant():
    rng = np.random.default_rng(66)
    items = [panel.unique_rows(rng.integers(0, 2, size=(4, 10), dtype=np.int64)) for _ in range(40)]
    kept, dropped = panel.symmetric_orbit_cap(items, lambda x: x, cap=12)
    assert 1 <= len(kept) <= 12 and dropped == len(items) - len(kept)
    kept_set = {panel.panel_key(x) for x in kept}

    # 0/1 swap equivariance (even with reverse=False!).
    swapped = [panel.unique_rows(1 - x) for x in items]
    kept_sw, _ = panel.symmetric_orbit_cap(swapped, lambda x: x, cap=12)
    assert {panel.panel_key(panel.unique_rows(1 - x)) for x in kept_sw} == kept_set

    # Chromosome mirror equivariance.
    mirrored = [panel.unique_rows(np.ascontiguousarray(x[:, ::-1])) for x in items]
    kept_m, _ = panel.symmetric_orbit_cap(mirrored, lambda x: x, cap=12)
    assert {panel.panel_key(panel.unique_rows(np.ascontiguousarray(x[:, ::-1]))) for x in kept_m} == kept_set

    # Row permutation + item shuffle invariance.
    perm_items = [x[rng.permutation(len(x))] for x in reversed(items)]
    kept_p, _ = panel.symmetric_orbit_cap(perm_items, lambda x: x, cap=12)
    assert {panel.panel_key(x) for x in kept_p} == kept_set


# ---------------------------------------------------------------------------
# U-DIS-3: Bounded recursive collapse in fit_panels and LRU fixed_point_keys.
# ---------------------------------------------------------------------------
def test_u_dis_3_fit_panels_branching_collapse_is_bounded(monkeypatch):
    k = 18
    n, length = 4, 24
    gl = np.full((n, length, 3), 1.0 / 3.0)
    obs = np.ones((n, length), dtype=bool)
    ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=B.BIN_RESET)
    h0 = np.eye(k, length, dtype=np.int64)
    total_fitted = 0

    def fake_fit_families(_ws, group, _it, with_initial=False):
        nonlocal total_fitted
        out = []
        for mat in group:
            total_fitted += 1
            cur_k = mat.shape[0]
            asg = np.zeros((n, 2), dtype=np.int64)
            init = (mat, asg, np.zeros(n), np.zeros(n, dtype=np.int64), 0, float(cur_k))
            if cur_k <= 2:
                fam = (init,)
            else:
                # Two distinct schedules each duplicate one row and collapse to a different (cur_k - 1)-row panel.
                f1 = mat.copy()
                f1[-1] = f1[0]
                f2 = mat.copy()
                f2[-1] = f2[1]
                fam = (
                    (f1, asg, np.zeros(n), np.zeros(n, dtype=np.int64), 1, float(cur_k - 1)),
                    (f2, asg, np.zeros(n), np.zeros(n, dtype=np.int64), 1, float(cur_k - 1)),
                )
            out.append((init, fam) if with_initial else fam)
        return out

    monkeypatch.setattr(fk_fit, "fit_families", fake_fit_families)
    sync, refit, families = fk_fit.fit_panels(ws, [h0], max_iterations=5, with_families=True)
    # Without cap, 2-schedule branching from K=18 would explore thousands of panels; capped to O(1) for S=1.
    assert total_fitted <= 1 + FIT_PANELS_COLLAPSE_BASE + 4
    assert len(sync) == 1 and len(families) == 1
    assert sync[0].key in families[0]
    assert all(s.k == len(panel.unique_rows(s.haplotypes)) for s in refit)


def test_u_dis_3_fixed_point_keys_lru_is_bounded(monkeypatch):
    from haplotype_reconstruction.science.discovery.fixed_k import workspace as fk_ws

    monkeypatch.setattr(fk_ws, "FIXED_POINT_CACHE_ENTRIES", 16)
    gl = np.full((2, 8, 3), 1.0 / 3.0)
    obs = np.ones((2, 8), dtype=bool)
    ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=B.BIN_RESET)
    for i in range(40):
        row = np.array([[(i >> b) & 1 for b in range(8)]], dtype=np.int64)
        ws.certify_fixed_point(row, schedule_reverse=False)
    assert len(ws.fixed_point_keys) <= 16
    assert FIXED_POINT_CACHE_ENTRIES >= 4096


# ---------------------------------------------------------------------------
# U-DIS-4: Dense landmark_budget=0 eliminated, min_soft_responsibility floor,
#          tied partner-route cap, early break on stopped, huge-tie landmarks.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [0, -1, -256, True, 1.5])
def test_u_dis_4_dense_landmark_budget_zero_and_invalid_rejected(bad):
    with pytest.raises(ValueError):
        ResidualBirthParameters(landmark_budget=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SearchParameters(seed_landmark_budget=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        landmarks.select(np.zeros((4, 4), dtype=np.int8), bad, kind="hamming")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        moves._soft_cluster_seeds(np.full((4, 4, 3), 1.0 / 3.0), 4, 2, landmark_budget=bad)


@pytest.mark.parametrize("bad", [0.0, 0.01, 0.099, -0.5, 2.1, float("nan"), True])
def test_u_dis_4_min_soft_responsibility_floor_enforced(bad):
    with pytest.raises(ValueError):
        ResidualBirthParameters(min_soft_responsibility=bad)  # type: ignore[arg-type]
    # Floor itself (0.1) remains accepted.
    assert ResidualBirthParameters(min_soft_responsibility=0.1).min_soft_responsibility == 0.1


def test_u_dis_4_landmarks_huge_all_tied_never_exceeds_budget(monkeypatch):
    # 600 distinct all-equidistant one-hot Hamming rows and matching GL rows with budget = 16.
    n, length, budget = 600, 600, 16
    ham = np.zeros((n, length), dtype=np.int8)
    ham[np.arange(n), np.arange(n)] = 1
    om_h = []
    ls_h = landmarks.select(ham, budget, kind="hamming", omissions=om_h)
    assert 1 <= len(ls_h.anchors) <= budget
    assert ls_h.matrix.shape == (len(ls_h.anchors), len(ls_h.anchors))
    assert any(o["cause"] == "hamming_landmark_tie_class_at_budget" for o in om_h)

    seen_cluster_n = []
    orig_cluster = residual_births._cluster

    def spy_cluster(distance, *args, **kwargs):
        seen_cluster_n.append(distance.shape[0])
        return orig_cluster(distance, *args, **kwargs)

    monkeypatch.setattr(residual_births, "_cluster", spy_cluster)
    landmarks.residual_groups(ham, budget, 1, ResidualBirthParameters(landmark_budget=budget))
    assert seen_cluster_n and all(sz <= budget for sz in seen_cluster_n)

    gl = np.full((n, 64, 3), 0.1, dtype=np.float64)
    # 600 rows with 2 balanced sites each (symmetric distance ties).
    gl[:, :, 0] = 0.8
    for i in range(n):
        gl[i, i % 64, :] = [0.1, 0.8, 0.1]
    om_a = []
    ls_a = landmarks.select(gl, budget, kind="agreement", omissions=om_a)
    assert 1 <= len(ls_a.anchors) <= budget

    seen_density_n = []
    orig_density = residual_births.exact_density_labels

    def spy_density(distance, *args, **kwargs):
        seen_density_n.append(distance.shape[0])
        return orig_density(distance, *args, **kwargs)

    monkeypatch.setattr(residual_births, "exact_density_labels", spy_density)
    landmarks.seed_groups(gl, budget, min_cluster_size=2)
    assert all(sz <= budget for sz in seen_density_n)


def test_u_dis_4_partner_routes_skips_over_tied_records_symmetrically():
    k = MAX_TIED_PARTNER_ROUTES + 6
    subtracted = np.array([0, 1], dtype=np.int64)
    membership = np.zeros((2, k), dtype=np.uint8)
    membership[0, :MAX_TIED_PARTNER_ROUTES] = 1  # exactly at cap -> all kept
    membership[1, :] = 1  # over cap -> smoothly capped at MAX_TIED_PARTNER_ROUTES (no 8->0 drop, D04-18)
    routes = residual_births._partner_routes(subtracted, membership)
    assert len(routes) == 2 * MAX_TIED_PARTNER_ROUTES
    r0 = [r for r, idx in routes.items() if r[0] == 0 and idx == (0,)]
    r1 = [r for r, idx in routes.items() if r[0] == 1 and idx == (1,)]
    assert len(r0) == MAX_TIED_PARTNER_ROUTES
    assert len(r1) == MAX_TIED_PARTNER_ROUTES


def test_u_dis_4_soft_candidates_skips_dedup_after_stopped(monkeypatch):
    # Build two clearly separated support classes so limit=1 emits the top class and breaks before the second.
    n_sites = 12
    h = np.zeros((1, n_sites), dtype=np.int64)
    # 4 samples in support-4 class + 2 samples in support-2 class.
    gl = np.full((6, n_sites, 3), 0.01, dtype=np.float64)
    gl[:4, :6, 1] = 0.98
    gl[:4, 6:, 0] = 0.98
    gl[4:, :6, 0] = 0.98
    gl[4:, 6:, 1] = 0.98
    obs = np.ones((6, n_sites), dtype=bool)
    inp = residual_births.ResidualInputs(gl, obs)
    cfg = ResidualBirthParameters(
        min_soft_responsibility=0.1,
        min_candidate_known_fraction=0.5,
        min_unique_sample_support=2,
        min_effective_sample_support=1.0,
    )
    dedup_calls = 0
    orig = residual_births._has_near_duplicate_precomp

    def counted(*args, **kwargs):
        nonlocal dedup_calls
        dedup_calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(residual_births, "_has_near_duplicate_precomp", counted)
    omissions = []
    out = residual_births.soft_candidates(h, inp, cfg, limit=1, omissions=omissions)
    assert len(out) == 1
    assert dedup_calls == 1
    assert any(o["cause"] == "soft_residual_proposal_ranked_truncation" and o["count_kind"] == "upper_bound" for o in omissions)


# ---------------------------------------------------------------------------
# U-DIS-6: MaximumCuts singleton cap, local-search sweep cap, SDP rank/sweep cap.
# ---------------------------------------------------------------------------
def test_u_dis_6_maximum_cuts_caps_starts_and_sdp_rank_at_k30(monkeypatch):
    k = 30
    rng = np.random.default_rng(606)
    w = rng.integers(0, 10, size=(k, k), dtype=np.int64)
    w = w + w.T
    np.fill_diagonal(w, 0)
    local_calls = 0
    orig_local = moves._local_search_cut
    seen_ranks = []
    seen_sweeps = []
    orig_mix = moves._mixing_sweeps

    def counted_local(*args, **kwargs):
        nonlocal local_calls
        local_calls += 1
        return orig_local(*args, **kwargs)

    def counted_mix(weights, vectors, sweeps, tol):
        seen_ranks.append(vectors.shape[1])
        seen_sweeps.append(sweeps)
        return orig_mix(weights, vectors, sweeps, tol)

    monkeypatch.setattr(moves, "_local_search_cut", counted_local)
    monkeypatch.setattr(moves, "_mixing_sweeps", counted_mix)
    cuts = moves.MaximumCuts(4)
    res = cuts.partitions(w)
    assert res
    assert k <= local_calls <= k + disc_params.GAUGE_CUT_GW_PLANES
    assert seen_ranks == [GAUGE_CUT_SDP_MAX_RANK]
    assert seen_sweeps == [disc_params.GAUGE_CUT_SDP_LARGE_K_SWEEPS]


# ---------------------------------------------------------------------------
# Parameters metadata/AST contract and static hygiene (no types.Array / bic).
# ---------------------------------------------------------------------------
def test_discovery_parameters_metadata_counts_and_ast_catalog():
    dcs = [
        v
        for v in vars(disc_params).values()
        if isinstance(v, type) and dataclasses.is_dataclass(v) and v.__module__ == disc_params.__name__
    ]
    assert len(dcs) == 6
    assert sum(len(dataclasses.fields(c)) for c in dcs) == 49
    for name in disc_params.__all__:
        val = getattr(disc_params, name)
        assert not isinstance(val, MappingProxyType)
    assert "dense reference path" not in ResidualBirthParameters.__dataclass_fields__["landmark_budget"].metadata["provenance"]

    # Confirm AST literal field(...) contract parses cleanly and generate_references accepts it.
    src = (ROOT / "haplotype_reconstruction/science/discovery/parameters.py").read_text()
    tree = ast.parse(src)
    assert isinstance(tree, ast.Module)
    docs_dir = str(ROOT / "docs")
    if docs_dir not in sys.path:
        sys.path.insert(0, docs_dir)
    import generate_references as gen_ref

    rows = [r for r in gen_ref.parameter_catalog() if "discovery" in str(r)]
    assert len(rows) >= 49


def test_discovery_k30_smoke_ordinary_moves_with_death_prescreen():
    rng = np.random.default_rng(300)
    k, n, length = 30, 8, 24
    founders = B.distinct_rows(rng, k, length)
    gl = np.full((n, length, 3), 0.1, dtype=np.float64)
    for s in range(n):
        g = founders[s] + founders[s + 1]
        gl[s, np.arange(length), g] = 0.8
    obs = np.ones((n, length), dtype=bool)
    cfg = replace(
        DiscoveryParameters(),
        model=FixedKModelParameters(max_iterations=2),
        search=replace(SearchParameters(), death_screen_width=2, gauge_screen_width=2, data_birth_attempts_factor=1, data_birth_children_factor=1),
    )
    ws = fk_fit.prepare_workspace(gl, obs, cfg.model, bin_reset=B.BIN_RESET)
    sol = panel.canonical_solution(fk_fit.fit_starts(ws, [founders], 0)[0], ws)
    growth = moves.growth_inputs(gl, obs)
    cuts = moves.MaximumCuts(cfg.search.max_cut_ties)
    out = moves.ordinary_moves(ws, sol, gl, growth, ceiling=k, cuts=cuts, config=cfg)
    # v4.53.0 D04-15: exact switching-Viterbi death screening runs uniformly across all K (no K=24->25 prescreen cliff).
    assert any("death_screen" in o["cause"] for o in out.omissions)
