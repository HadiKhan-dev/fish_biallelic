"""Regression tests for join/ L, borderline, and RAM fixes (L-15, B-01, M-03, M-04)."""

from __future__ import annotations

import math
import pathlib
import re
import time
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly.count_rule import criterion, geometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.join import certify, count_step, emissions, objective
from haplotype_reconstruction.science.assembly.join import moves as join_moves
from tests.methods.assembly_aj.test_aj01_aj04_join_objective import component

# Well above float64 ULP drift (~1e-13) and far below scientific scale (AGENTS.md §2.6).
FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)
JOIN_DIR = pathlib.Path(certify.__file__).resolve().parent


def _reference_coalesce_bins(
    spans: list[tuple[int, int]],
    pos: np.ndarray,
    m: np.ndarray,
    *,
    has_map: bool,
    fallback_rate: float,
    min_sites: int,
    max_merge_morgans: float,
    coord_scale: float,
) -> list[tuple[int, int]]:
    """Verbatim pre-L-15 O(m_b^2) reference for bit-exact parity verification."""
    if len(spans) <= 1 or min_sites <= 1 or max_merge_morgans <= 0.0:
        return list(spans)
    dm_tol = max(
        emissions._CEIL_SNAP_TOLERANCE * max(max_merge_morgans, 1e-6),
        emissions._COORD_ULP_SCALE * coord_scale,
    )

    def span_dm(s_lo: int, e_hi: int) -> float:
        if not has_map:
            return float((pos[e_hi - 1] - pos[s_lo]) * fallback_rate)
        return max(0.0, float(m[e_hi - 1] - m[s_lo]))

    def can_merge(s_lo: int, e_hi: int) -> tuple[bool, float, int, int]:
        dm = span_dm(s_lo, e_hi)
        if dm > max_merge_morgans + dm_tol:
            return False, math.inf, 0, 0
        return True, dm, e_hi - s_lo, int(pos[e_hi - 1] - pos[s_lo])

    current = list(spans)
    while len(current) > 1:
        m_bins = len(current)
        under = [(e - s) < min_sites for s, e in current]
        if not any(under):
            break
        n_edges = m_bins - 1
        eligible = [False] * n_edges
        edge_dm = [0.0] * n_edges
        edge_cnt = [0] * n_edges
        edge_bp = [0] * n_edges
        any_eligible = False
        for i in range(n_edges):
            if not (under[i] or under[i + 1]):
                continue
            ok, dm, cnt, bp = can_merge(current[i][0], current[i + 1][1])
            if ok:
                eligible[i] = True
                edge_dm[i] = dm
                edge_cnt[i] = cnt
                edge_bp[i] = bp
                any_eligible = True
        if not any_eligible:
            break

        def edge_less(a: int, b: int) -> bool:
            if edge_dm[a] < edge_dm[b] - dm_tol:
                return True
            if abs(edge_dm[a] - edge_dm[b]) <= dm_tol:
                return (edge_cnt[a], edge_bp[a]) < (edge_cnt[b], edge_bp[b])
            return False

        blocked = [False] * n_edges
        merged_round = False
        while True:
            active = [eligible[i] and not blocked[i] for i in range(n_edges)]
            if not any(active):
                break
            local_best = [False] * n_edges
            for i in range(n_edges):
                if not active[i]:
                    continue
                if i > 0 and active[i - 1] and edge_less(i - 1, i):
                    continue
                if i + 1 < n_edges and active[i + 1] and edge_less(i + 1, i):
                    continue
                local_best[i] = True
            runs: list[tuple[int, int]] = []
            idx = 0
            while idx < n_edges:
                if local_best[idx]:
                    lo = idx
                    while idx + 1 < n_edges and local_best[idx + 1]:
                        idx += 1
                    runs.append((lo, idx))
                idx += 1
            merges: dict[int, int] = {}
            newly_blocked = False
            for lo, hi in runs:
                run_len = hi - lo + 2
                if run_len % 2 == 0:
                    for w in range(lo, hi + 1, 2):
                        merges[w] = w + 1
                elif run_len % 4 == 3:
                    center = lo + run_len // 2
                    for w in range(lo, center - 1, 2):
                        merges[w] = w + 1
                    if can_merge(current[center - 1][0], current[center + 1][1])[0]:
                        merges[center - 1] = center + 1
                    elif run_len == 3:
                        blocked[lo] = True
                        blocked[hi] = True
                        newly_blocked = True
                    for w in range(center + 2, hi + 1, 2):
                        merges[w] = w + 1
                else:
                    center = lo + run_len // 2
                    for w in range(lo, center, 2):
                        merges[w] = w + 1
                    for w in range(center + 1, hi + 1, 2):
                        merges[w] = w + 1
            if merges:
                nxt: list[tuple[int, int]] = []
                w = 0
                while w < m_bins:
                    if w in merges:
                        end_w = merges[w]
                        nxt.append((current[w][0], current[end_w][1]))
                        w = end_w + 1
                    else:
                        nxt.append(current[w])
                        w += 1
                current = nxt
                merged_round = True
                break
            if not newly_blocked:
                break
        if not merged_round:
            break
    return current


@pytest.mark.method_unit("aj01")
def test_l15_coalesce_exact_parity_mirror_and_speed():
    """L-15: linked-list + dirty-set _symmetric_coalesce_bins matches reference exactly and is linear at m_b=20k."""
    rng = np.random.default_rng(446301)
    max_merge = 0.005
    dm_tol = max(emissions._CEIL_SNAP_TOLERANCE * max_merge, emissions._COORD_ULP_SCALE)

    # Edge cases: empty, singleton, disabled thresholds, dense bins, all-wide gaps.
    pos4 = np.array([0, 1000, 2000, 3000], dtype=np.int64)
    m4 = pos4.astype(np.float64) * 1e-6
    base_kw = dict(has_map=True, fallback_rate=0.0, min_sites=5, max_merge_morgans=max_merge, coord_scale=1.0)
    assert emissions._symmetric_coalesce_bins([], pos4, m4, **base_kw) == []
    assert emissions._symmetric_coalesce_bins([(0, 1)], pos4, m4, **base_kw) == [(0, 1)]
    assert emissions._symmetric_coalesce_bins([(0, 2), (2, 4)], pos4, m4, **{**base_kw, "min_sites": 1}) == [
        (0, 2),
        (2, 4),
    ]
    assert emissions._symmetric_coalesce_bins([(0, 2), (2, 4)], pos4, m4, **{**base_kw, "max_merge_morgans": 0.0}) == [
        (0, 2),
        (2, 4),
    ]
    dense_pos = np.arange(10, dtype=np.int64) * 10
    dense_m = dense_pos.astype(np.float64) * 1e-6
    assert emissions._symmetric_coalesce_bins([(0, 5), (5, 10)], dense_pos, dense_m, **base_kw) == [(0, 5), (5, 10)]

    # Targeted stalled-triple, nested tier-2, and unmergeable-center odd runs (run_len = 3, 5, 7, 9, 11, 15).
    for gaps_list in (
        [0.003, 0.003, 0.0035, 0.003, 0.003],
        [0.003, 0.003, 0.0035, 0.0035, 0.003, 0.003],
        [0.003, 0.003, 0.0035, 0.0035, 0.0035, 0.003, 0.003],
        [0.003, 0.003, 0.0031, 0.0032, 0.0033, 0.0034],
        [0.002, 0.002, 0.0021, 0.002, 0.002],
        [0.003] * 2,
        [0.003] * 4,
        [0.003] * 6,
        [0.003] * 8,
        [0.003] * 10,
        [0.003] * 14,
    ):
        mb = len(gaps_list) + 1
        spans = [(i, i + 1) for i in range(mb)]
        m = np.concatenate(([0.0], np.cumsum(gaps_list)))
        pos = np.concatenate(([0], np.cumsum(np.round(np.asarray(gaps_list) * 1e6).astype(np.int64))))
        for has_map in (True, False):
            kw = dict(
                has_map=has_map,
                fallback_rate=1e-6 if not has_map else 0.0,
                min_sites=5,
                max_merge_morgans=max_merge,
                coord_scale=1.0 if has_map else 0.0,
            )
            assert emissions._symmetric_coalesce_bins(spans, pos, m, **kw) == _reference_coalesce_bins(
                spans, pos, m, **kw
            )

    # Randomized parity across random, heavily tied, monotone-ramp, 1-ULP dm_tol, and bp-tie cases.
    for trial in range(600):
        mode = trial % 5
        mb = int(rng.integers(2, 28))
        counts = np.ones(mb, dtype=np.int64) if mode in (1, 2, 4) else rng.choice([1, 2, 3, 5], size=mb)
        ends = np.cumsum(counts)
        starts = np.concatenate(([0], ends[:-1]))
        spans = [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]
        length = int(ends[-1])
        if mode == 0:
            gaps = rng.uniform(0.0, 0.008, size=length - 1)
            bp_gaps = np.maximum(1, np.round(gaps * 1e6).astype(np.int64))
        elif mode == 1:
            gaps = rng.choice([0.0, 0.0025, 0.003, 0.0035, 0.004, 0.006], size=length - 1)
            bp_gaps = rng.choice([10, 20, 30], size=length - 1).astype(np.int64)
        elif mode == 2:
            gaps = np.linspace(0.0026, 0.0049, length - 1)
            bp_gaps = np.maximum(1, np.round(gaps * 1e6).astype(np.int64))
        elif mode == 3:
            choices = [
                0.003,
                0.003 + dm_tol,
                0.003 - dm_tol,
                np.nextafter(0.003 + dm_tol, 0.0),
                0.004,
                0.005,
                np.nextafter(0.005 + dm_tol, 0.0),
            ]
            gaps = rng.choice(choices, size=length - 1)
            bp_gaps = rng.choice([10, 11, 12], size=length - 1).astype(np.int64)
        else:
            pat = [0.003, 0.003, 0.0035, 0.0035, 0.003, 0.003, 0.01]
            gaps = np.array([pat[i % len(pat)] for i in range(length - 1)], dtype=np.float64)
            bp_gaps = np.maximum(1, np.round(gaps * 1e6).astype(np.int64))
        offset = float(rng.choice([0.0, 2.5]))
        m = np.concatenate(([offset], offset + np.cumsum(gaps)))
        pos = np.concatenate(([100], 100 + np.cumsum(bp_gaps)))
        has_map = bool(trial % 2 == 0 or mode == 3)
        kw = dict(
            has_map=has_map,
            fallback_rate=1e-6 if not has_map else 0.0,
            min_sites=int(rng.choice([2, 3, 5])),
            max_merge_morgans=max_merge,
            coord_scale=max(1.0, float(m[-1] - m[0])) if has_map else 0.0,
        )
        got = emissions._symmetric_coalesce_bins(spans, pos, m, **kw)
        ref = _reference_coalesce_bins(spans, pos, m, **kw)
        assert got == ref, f"trial={trial} mode={mode}"

    # Mirror-reversal invariance (exact integer fallback map and coordinate-scaled genetic map).
    for trial in range(40):
        mb = int(rng.integers(3, 40))
        counts = rng.choice([1, 2, 3, 5], size=mb)
        ends = np.cumsum(counts)
        starts = np.concatenate(([0], ends[:-1]))
        spans = [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]
        length = int(ends[-1])
        bp_gaps = rng.choice([0, 500, 1500, 2500, 3000, 3500, 6000], size=length - 1).astype(np.int64)
        pos = np.concatenate(([100], 100 + np.cumsum(bp_gaps)))
        pos_rev = (int(pos[-1]) + 100) - pos[::-1]
        spans_rev = [(length - e, length - s) for s, e in reversed(spans)]
        m = pos.astype(np.float64) * 1e-6
        m_rev = pos_rev.astype(np.float64) * 1e-6
        out_f = emissions._symmetric_coalesce_bins(
            spans, pos, m, has_map=False, fallback_rate=1e-6, min_sites=5, max_merge_morgans=max_merge, coord_scale=0.0
        )
        out_r = emissions._symmetric_coalesce_bins(
            spans_rev,
            pos_rev,
            m_rev,
            has_map=False,
            fallback_rate=1e-6,
            min_sites=5,
            max_merge_morgans=max_merge,
            coord_scale=0.0,
        )
        assert [(length - e, length - s) for s, e in reversed(out_r)] == out_f, f"mirror trial={trial}"

    # Linear-time speed on tight worst-case m_b = 20,000 monotone ramp and stalled-triples + ramp (< 0.5 s).
    mb_big = 20_000
    spans_big = [(i, i + 1) for i in range(mb_big)]
    for kind in ("ramp", "stalled_plus_ramp", "random", "all_tied"):
        if kind == "ramp":
            g = np.linspace(0.0026, 0.0049, mb_big - 1)
        elif kind == "stalled_plus_ramp":
            pat = [0.003, 0.003, 0.0035, 0.0035, 0.003, 0.003, 0.01]
            half = mb_big // 2
            g = np.concatenate(([pat[i % len(pat)] for i in range(half)], np.linspace(0.0026, 0.0049, mb_big - 1 - half)))
        elif kind == "random":
            g = rng.uniform(0.0, 0.008, size=mb_big - 1)
        else:
            g = np.full(mb_big - 1, 0.001, dtype=np.float64)
        m_big = np.concatenate(([0.0], np.cumsum(g)))
        p_big = np.concatenate(([0], np.cumsum(np.maximum(1, np.round(g * 1e6).astype(np.int64)))))
        t0 = time.perf_counter()
        res = emissions._symmetric_coalesce_bins(
            spans_big,
            p_big,
            m_big,
            has_map=True,
            fallback_rate=0.0,
            min_sites=5,
            max_merge_morgans=max_merge,
            coord_scale=float(m_big[-1]),
        )
        dt = time.perf_counter() - t0
        assert dt < 0.5, f"{kind} m_b={mb_big} took {dt:.3f}s"
        if kind == "ramp":
            assert len(res) == mb_big // 2
        elif kind == "all_tied":
            assert len(res) == mb_big // 4


@pytest.mark.method_unit("aj01")
def test_b01_morgan_join_bins_linear_dedup_and_invariance():
    """B-01: morgan_join_bins avoids np.unique, matches run-length encoding exactly, and stays mirror/swap invariant."""
    assert "np.unique(" not in (JOIN_DIR / "emissions.py").read_text()
    rng = np.random.default_rng(446302)

    for length, gap_bp, max_bin, min_sites in (
        (0, 1000, 0.0005, 5),
        (1, 1000, 0.0005, 5),
        (2, 0, 0.0005, 5),
        (2, 100_000, 0.0005, 1),
        (17, 50_000, 0.0005, 1),
        (18, 50_000, 0.0005, 3),
        (100, 20_000, 0.0005, 5),
        (200, 1_000, 0.0005, 5),
    ):
        pos = np.arange(length, dtype=np.int64) * gap_bp + 1000
        calls = rng.integers(0, 2, size=(2, length), dtype=np.int8)
        blk = component(calls, pos, start=0)
        gmap = ChromosomeGeneticMap("chr1")
        out = emissions.morgan_join_bins((blk,), gmap, max_bin_morgans=max_bin, min_bin_sites=min_sites)
        sb = out.site_bins[0]
        assert sb.dtype == np.int64 and len(sb) == length
        if length == 0:
            assert out.bin_counts == (0,) and len(out.bin_morgans) == 0
            continue
        assert sb[0] == 0 and int(sb[-1]) == out.bin_counts[0] - 1
        assert np.all(np.diff(sb) >= 0) and np.all(np.diff(sb) <= 1)

        # 0/1 allele swap invariance: binning does not depend on alleles at all (exact equality by construction).
        blk_sw = component(1 - calls, pos, start=0)
        out_sw = emissions.morgan_join_bins((blk_sw,), gmap, max_bin_morgans=max_bin, min_bin_sites=min_sites)
        assert_array_equal(out_sw.site_bins[0], sb)
        assert_array_equal(out_sw.bin_morgans, out.bin_morgans)

        # Mirror-reversal invariance.
        span_bp = int(pos[-1]) + 1000
        blk_rev = component(calls[:, ::-1].copy(), span_bp - pos[::-1], start=0)
        out_rev = emissions.morgan_join_bins((blk_rev,), gmap, max_bin_morgans=max_bin, min_bin_sites=min_sites)
        assert out_rev.bin_counts == out.bin_counts
        assert_array_equal(out_rev.site_bins[0], (out.bin_counts[0] - 1) - sb[::-1])

    # Explicit non-uniform map with duplicate positions and empty middle bins vs np.unique reference.
    pos_map = np.array([0, 0, 10, 50_000, 100_000, 250_000, 250_000], dtype=np.int64)
    gmap_nonunif = ChromosomeGeneticMap(
        "chr1",
        positions_bp=np.array([0, 50_000, 100_000, 250_000], dtype=np.float64),
        map_cm=np.array([0.0, 0.2, 0.2, 0.9], dtype=np.float64),
    )
    blk_m = component(np.zeros((2, len(pos_map)), dtype=np.int8), pos_map, start=0)
    res_m = emissions.morgan_join_bins((blk_m,), gmap_nonunif, max_bin_morgans=0.001, min_bin_sites=1)
    assert res_m.bin_counts == (3,)
    assert res_m.site_bins[0].tolist() == [0, 0, 0, 1, 1, 2, 2]


@pytest.mark.method_unit("aj17", "aj21", "aj23")
def test_m03_birth_values_prealloc_and_streaming(monkeypatch):
    """M-03: birth_values preallocates without np.stack; pool_bounds, birth, and refit_seeds stream & trim caches."""
    cert_src = (JOIN_DIR / "certify.py").read_text()
    assert "np.stack(" not in cert_src.split("def birth_values", 1)[1].split("def pool_bounds", 1)[0]

    rng = np.random.default_rng(446303)
    k, samples, blocks = 4, 8, 4
    haps = [5, 5, 5, 5]
    lay = emissions.EmissionLayout(samples, haps, [2, 2, 2, 2])
    lay.flat[:] = rng.normal(-1.5, 1.5, size=lay.flat.shape)
    rows = np.asarray([[i] * blocks for i in range(k)], dtype=np.int64)
    pen = emissions.as_penalties(1.2, lay.total_bins)
    offs = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)
    pf = certify.PanelForwards(lay, rows, pen, lay.total_bins)

    # Unsorted duplicates + partial pre-cache hit + small chunking + cache cap + owned cache vectors.
    q = np.array(
        [[4, 0, 1, 2], [0, 4, 2, 1], [4, 0, 1, 2], [3, 4, 0, 1], [0, 4, 2, 1], [2, 1, 4, 3]],
        dtype=np.int64,
    )
    ref_cols = []
    sids = np.arange(samples, dtype=np.int64)
    for idx in range(len(q)):
        ref_cols.append(
            certify.move_bounds(
                *lay.arrays(), rows, pen, lay.total_bins, pf.forward, pf.index, pf.excluded,
                pf.second, pf.pairs, np.ascontiguousarray(q[idx : idx + 1]), -1, -1, sids,
            )
        )
    ref = np.stack(ref_cols, axis=1)

    pf.birth_values(q[1:2], offs)  # pre-cache one entry
    monkeypatch.setattr(certify, "_BIRTH_CHUNK", 2)
    got = pf.birth_values(q, offs, max_cache_bytes=2 * 8 * samples)
    assert len(pf.births) == 2
    assert_allclose(got, ref, **FLOAT_TOL)
    # Exact duplicates match by construction (copied from the same first-seen column).
    assert_array_equal(got[:, 0], got[:, 2])
    assert_array_equal(got[:, 1], got[:, 4])
    # Mutating returned array must not corrupt cached entries.
    snap_cache = {key: val.copy() for key, val in pf.births.items()}
    got[:] = -999.0
    for key, val in snap_cache.items():
        assert_array_equal(pf.births[key], val)
    assert pf.birth_values(q[:0], offs).shape == (samples, 0)

    # pool_bounds streams birth_values per step-chunk and omits unwanted rows from kept (even uncovered ones).
    pool = rng.integers(0, 5, size=(150, blocks), dtype=np.int64)
    pf_full = certify.PanelForwards(lay, rows, pen, lay.total_bins)
    bv_sizes: list[int] = []
    orig_bv = pf_full.birth_values

    def spy_bv(pts, o, **kw):
        bv_sizes.append(len(pts))
        return orig_bv(pts, o, **kw)

    monkeypatch.setattr(certify, "_REPLACE_CHUNK_BYTES", 8 * samples * k * 64)
    monkeypatch.setattr(pf_full, "birth_values", spy_bv)
    sums_stream, kept_stream = pf_full.pool_bounds(
        pool, offs, lambda sm: np.ones_like(sm, dtype=bool), replaced=[0, 2]
    )
    assert len(bv_sizes) >= 2 and max(bv_sizes) < len(pool)
    assert all((col - 1) in {0, 2} for _, col in kept_stream)
    # Verify numerical parity against move_bounds on a sample of (path, wanted founder) pairs.
    for pi in (0, 37, 149):
        for f in (0, 2):
            mb_ref = certify.move_bounds(
                *lay.arrays(), rows, pen, lay.total_bins, pf_full.forward, pf_full.index, pf_full.excluded,
                pf_full.second, pf_full.pairs, np.ascontiguousarray(pool[pi : pi + 1]), f, -1, sids,
            )
            assert_allclose(kept_stream[(pi, 1 + f)], mb_ref, **FLOAT_TOL)
            assert_allclose(sums_stream[pi, 1 + f], float(mb_ref.sum()), **FLOAT_TOL)

    # CountStep.birth streams in _BIRTH_CHUNK chunks with exact parity vs single chunk.
    calls_geom = [rng.integers(0, 2, size=(5, 10), dtype=np.int8) for _ in range(blocks)]
    geom = geometry.RowGeometry(calls_geom)
    panel = [(i,) * blocks for i in range(k)]
    base = objective.panel_scores(lay, rows, pen)
    cs_a = count_step.CountStep(
        layout=lay, penalty=pen, code=criterion.founder_code(haps), samples=samples,
        geometry=geom, config=CountRuleParameters(bootstrap_resamples=50),
        score=lambda p: objective.panel_scores(lay, np.asarray(p, dtype=np.int64), pen),
        tie_settings=TieSettings(),
    )
    cs_b = count_step.CountStep(
        layout=lay, penalty=pen, code=criterion.founder_code(haps), samples=samples,
        geometry=geom, config=CountRuleParameters(bootstrap_resamples=50),
        score=lambda p: objective.panel_scores(lay, np.asarray(p, dtype=np.int64), pen),
        tie_settings=TieSettings(),
    )
    cand_pool = [tuple(int(x) for x in row) for row in pool[:10]] + [(0, 1, 2, 3), (3, 2, 1, 0)]
    pf_a = certify.PanelForwards(lay, rows, pen, lay.total_bins)
    pf_b = certify.PanelForwards(lay, rows, pen, lay.total_bins)
    rec_a, pan_a, val_a, trap_a = cs_a.birth(panel, cand_pool, pf_a, base)
    monkeypatch.setattr(count_step, "_BIRTH_CHUNK", 3)
    rec_b, pan_b, val_b, trap_b = cs_b.birth(panel, cand_pool, pf_b, base)
    assert rec_b == rec_a and pan_b == pan_a and trap_b == trap_a
    if val_a is not None:
        assert_allclose(val_b, val_a, **FLOAT_TOL)

    # refit_seeds warms births in chunks, stops at _BIRTH_CACHE_BYTES, and trims births_by_set in finally (even on error).
    monkeypatch.setattr(count_step, "_BIRTH_CHUNK", 2)
    monkeypatch.setattr(count_step, "_BIRTH_CACHE_BYTES", 3 * 8 * samples)
    warm_calls: list[int] = []
    pf_warm = SimpleNamespace(births={})

    def fake_warm(pts, _o, **kw):
        warm_calls.append(len(pts))
        for r in pts:
            if len(pf_warm.births) < 3:
                pf_warm.births[r.tobytes()] = np.zeros(samples, dtype=np.float64)
        return np.zeros((samples, len(pts)), dtype=np.float64)

    pf_warm.birth_values = fake_warm
    stub_ref = SimpleNamespace(
        selected=[(0, 0), (1, 1)],
        baseline_scores=np.zeros(samples, dtype=np.float64),
        likelihood=0.0,
        candidates=[(0, 0), (1, 1)] + [(i, 0) for i in range(2, 14)],
        count_steps=1,
        sweep_backstop=2,
        block_offsets=np.array([0, 1], dtype=np.int64),
        birth_sets=1,
        forwards_kept=2,
        forwards_cache={(((i, 0),),): object() for i in range(6)},
        births_by_set={(((i, 0),),): {} for i in range(10)},
        tie_settings=TieSettings(),
        panel_forwards=lambda _p, wanted=None: pf_warm,
        rows=lambda p: np.asarray(p, dtype=np.int64),
        claim=lambda: 1,
        concurrent=lambda fn, items: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        count_step.refit_seeds(stub_ref, [0], {})
    # 12 outside paths, chunk=2, cache cap=3 -> stops after 2 chunks (4 paths), not all 6 chunks!
    assert warm_calls == [2, 2] and len(pf_warm.births) == 3
    assert stub_ref.birth_sets == count_step.BIRTH_SETS
    assert len(stub_ref.births_by_set) <= count_step.BIRTH_SETS
    assert len(stub_ref.forwards_cache) <= 2


@pytest.mark.method_unit("aj17")
def test_m04_moves_add_pool_slots_parity_and_no_copy():
    """M-04: Moves.add_pool filters by slots with exact parity to unfiltered Moves and omits redundant copies."""
    rng = np.random.default_rng(446304)
    k, samples, blocks = 6, 8, 3
    haps = [7, 7, 7]
    lay = emissions.EmissionLayout(samples, haps, [2, 2, 2])
    lay.flat[:] = rng.normal(-1.5, 2.0, size=lay.flat.shape)
    rows = np.asarray([[i] * blocks for i in range(k)], dtype=np.int64)
    pool = rng.integers(0, 7, size=(20, blocks), dtype=np.int64)
    # Include an in-panel row to exercise eligibility filtering.
    pool[3] = rows[1]
    pen = emissions.as_penalties(1.0, lay.total_bins)
    offs = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)
    pf = certify.PanelForwards(lay, rows, pen, lay.total_bins)
    ll = float(objective.panel_scores(lay, rows, pen).sum())
    to_local = lambda pts: np.asarray(pts, dtype=np.int64).reshape(-1, blocks)  # noqa: E731

    mv_full = join_moves.Moves(rows, k + 2)
    added_full = mv_full.add_pool(pool, pool_offset=50)
    mv_full.add_structural(haps)
    mv_full.finish()
    b_full, sb_full = join_moves.lower_bounds(mv_full, pf, ll, to_local, offs, include_flat=True)
    full_map = {mv_full.description(i): (i, float(b_full[i]), sb_full.get(i)) for i in range(len(mv_full))}

    for slots_arg, include_births, replaced_arg in (
        (frozenset({4, 1}), None, None),
        ([4, 1, 1], None, frozenset({1, 4})),
        ({2}, True, {2}),
        ({0, 3, 5}, None, {3}),
        (set(), None, None),
    ):
        mv_s = join_moves.Moves(rows, k + 2)
        added_s = mv_s.add_pool(pool, pool_offset=50, slots=slots_arg, include_births=include_births)
        assert added_s == added_full
        slot_set = {int(s) for s in slots_arg if 0 <= int(s) < k}
        expect_births = bool(include_births) if include_births is not None else False
        assert mv_s.pool_moves == added_full * (len(slot_set) + int(expect_births))
        mv_s.add_structural(haps, slots=slots_arg)
        mv_s.finish()
        if not expect_births:
            assert not np.any(mv_s.kind == join_moves.BIRTH)
        else:
            assert int(np.count_nonzero(mv_s.kind == join_moves.BIRTH)) == added_full
        rep_mask = mv_s.kind == join_moves.REPLACE
        assert set(mv_s.first_removed[rep_mask].tolist()) <= slot_set

        b_s, sb_s = join_moves.lower_bounds(mv_s, pf, ll, to_local, offs, replaced=replaced_arg, include_flat=True)
        b_ref, sb_ref = join_moves.lower_bounds(mv_full, pf, ll, to_local, offs, replaced=replaced_arg, include_flat=True)
        ref_map = {mv_full.description(i): (float(b_ref[i]), sb_ref.get(i)) for i in range(len(mv_full))}
        for idx in range(len(mv_s)):
            desc = mv_s.description(idx)
            assert desc in ref_map
            if mv_s.kind[idx] == join_moves.BIRTH:
                assert np.isinf(b_s[idx])
                continue
            ref_val, ref_vec = ref_map[desc]
            if replaced_arg is None or (
                (desc[0] == "replace" and desc[1] in replaced_arg)
                or (desc[0] == "splice" and (desc[1] in replaced_arg or desc[2] in replaced_arg))
                or desc[0] in ("local", "onesided")
            ):
                assert_allclose(b_s[idx], full_map[desc][1], **FLOAT_TOL)
                if full_map[desc][2] is not None and idx in sb_s:
                    assert_allclose(sb_s[idx], full_map[desc][2], **FLOAT_TOL)
            if np.isinf(ref_val):
                assert np.isinf(b_s[idx])
            else:
                assert_allclose(b_s[idx], ref_val, **FLOAT_TOL)
            if ref_vec is not None and (desc[0] != "replace" or desc[1] in slot_set):
                assert idx in sb_s
                assert_allclose(sb_s[idx], ref_vec, **FLOAT_TOL)
            else:
                assert idx not in sb_s

        # Verify exact relative order of retained REPLACE moves matches unfiltered Moves.
        rep_descs_s = [mv_s.description(i) for i in np.flatnonzero(rep_mask).tolist()]
        rep_descs_ref = [
            mv_full.description(i)
            for i in range(len(mv_full))
            if mv_full.kind[i] == join_moves.REPLACE and int(mv_full.first_removed[i]) in slot_set
        ]
        assert rep_descs_s == rep_descs_ref

    # Single-part pool-only finish reuses array buffers without duplicating in _add or finish.
    mv_only = join_moves.Moves(rows, k)
    mv_only.add_pool(pool, slots={0, 2})
    part_kind, part_canon = mv_only._parts[0][0][0], mv_only._parts[0][1]
    part_paths = mv_only._paths[0]
    mv_only.finish()
    assert mv_only.kind is part_kind and mv_only.canonical is part_canon and mv_only.new_paths is part_paths


@pytest.mark.method_unit("aj01", "aj17")
def test_join_hygiene_owned_files():
    """No types.Array( or forbidden bic token in edited join/ files; pair_segment_dp remains test-only."""
    for name in ("emissions.py", "count_step.py", "certify.py", "moves.py", "pair_segments.py", "kernels.py"):
        text = (JOIN_DIR / name).read_text()
        assert "types.Array(" not in text, name
        assert re.search(r"\bbic\b", text, re.IGNORECASE) is None, name
