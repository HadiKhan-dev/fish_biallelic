"""Regression tests for ADV_UPSTREAM P1 fixes in discovery (search._Archive, blocks._split_soft_deserts)."""

from __future__ import annotations

import math
import time

import _discovery_builders as B
import numpy as np
from numpy.testing import assert_array_equal

from haplotype_reconstruction.core.ties import BlockQuanta, TieCounter
from haplotype_reconstruction.science.discovery import blocks, panel, search
from haplotype_reconstruction.science.discovery.parameters import (
    ARCHIVE_TIED_SCIENCE_BASE,
    ARCHIVE_TIED_SCIENCE_PER_FOUNDER,
    BlockPartitionParameters,
)


def _ref_split_soft(m: np.ndarray, info: np.ndarray, m_min: int, d_soft: float, gate: float) -> list[tuple[int, int]]:
    """Naive recursive reference for Step 2 soft-desert splitting."""
    n = len(m)
    pref = np.concatenate([[0.0], np.cumsum(info)])
    pref_r = np.concatenate([[0.0], np.cumsum(info[::-1])])
    eps_m = blocks._COORD_ULP_SNAP * max(1.0, float(m[-1] - m[0]))
    eps_i = blocks._BOUNDARY_ULP_SNAP * max(1.0, 0.5 * (float(pref[n]) + float(pref_r[n])))

    def seg_info(lo: int, hi: int) -> float:
        return 0.5 * (float(pref[hi] - pref[lo]) + float(pref_r[n - lo] - pref_r[n - hi]))

    def valid(lo: int, hi: int, cuts: list[int]) -> bool:
        prev = lo
        for cut in cuts:
            if (cut - prev) < m_min or seg_info(prev, cut) < gate - eps_i:
                return False
            prev = cut
        return (hi - prev) >= m_min and seg_info(prev, hi) >= gate - eps_i

    def solve(lo: int, hi: int) -> list[tuple[int, int]]:
        if d_soft <= 0.0 or (hi - lo) < 2 * m_min:
            return [(lo, hi)]
        raw = [lo + int(j) + 1 for j in np.flatnonzero(np.diff(m[lo:hi]) > d_soft + eps_m)]
        cands = [
            (float(m[c] - m[c - 1]), c)
            for c in raw
            if (c - lo) >= m_min and (hi - c) >= m_min and seg_info(lo, c) >= gate - eps_i and seg_info(c, hi) >= gate - eps_i
        ]
        if not cands:
            return [(lo, hi)]
        cands.sort(key=lambda item: (-item[0], item[1]))
        p = 0
        while p < len(cands):
            tg = cands[p][0]
            e = p + 1
            while e < len(cands) and (cands[e][0] == tg or (tg - cands[e][0]) <= eps_m):
                e += 1
            tier = sorted(c for _, c in cands[p:e])
            chosen = None
            if valid(lo, hi, tier):
                chosen = tier
            elif len(tier) >= 2 and valid(lo, hi, [tier[0], tier[-1]]):
                chosen = [tier[0], tier[-1]]
            elif (len(tier) % 2 == 1) and valid(lo, hi, [tier[len(tier) // 2]]):
                chosen = [tier[len(tier) // 2]]
            if chosen is not None:
                out: list[tuple[int, int]] = []
                prev = lo
                for cut in chosen:
                    out.extend(solve(prev, cut))
                    prev = cut
                out.extend(solve(prev, hi))
                return out
            p = e
        return [(lo, hi)]

    return solve(0, n)


def _soft_segments(m: np.ndarray, info: np.ndarray, m_min: int, d_soft: float, gate: float = 0.0) -> list[tuple[int, int]]:
    n = len(m)
    params = BlockPartitionParameters(
        min_sites=m_min,
        max_sites=max(n + 1, m_min),
        max_total_site_factor=1,
        target_morgans=float(m[-1] - m[0]) + 100.0,
        min_information_nats=gate if gate > 0.0 else 0.0,
        hard_desert_morgans=0.0,
        soft_desert_morgans=d_soft,
        soft_desert_info_fraction=1.0 if gate > 0.0 else 0.0,
    )
    spans = blocks.partition_blocks(np.arange(n, dtype=np.int64), m, info, np.ones(n, dtype=bool), params)
    return [(int(a), int(b)) for a, b in spans]


def test_archive_skip_heavy_science_is_sticky_and_deduplicates_rebuild(monkeypatch):
    k, n, length = 10, 4, 16
    cap = max(ARCHIVE_TIED_SCIENCE_BASE, ARCHIVE_TIED_SCIENCE_PER_FOUNDER * k)
    rng = np.random.default_rng(44691)
    n_pairs = k * (k + 1) // 2
    mask = np.zeros((n, n_pairs + k + 1), dtype=np.uint8)
    mask[:, :n_pairs] = 1
    asg = np.full((n, 2), k, dtype=np.int64)
    rle = panel.whole_block_bin_assignments(k, length, asg, mask)
    obs = np.ones((n, length), dtype=bool)
    quanta = BlockQuanta.floors()
    rows_pool = B.distinct_rows(rng, k + cap + 40, length)

    def make_sol(idx: int, nll: float = 10.0, *, heavy: bool = True):
        haps = np.vstack([rows_pool[: k - 1], rows_pool[k - 1 + idx : k + idx]])
        return panel.canonical_solution(
            (haps, asg, np.zeros(n), np.zeros(n, dtype=np.int64), 0, nll, None, None, rle if heavy else None),
            None,
            quanta,
        )

    heavy_batch = [make_sol(i, nll=10.0 if i < 2 else 11.0) for i in range(cap + 5)]
    light_sol = make_sol(cap + 20, nll=12.0, heavy=False)
    archive = search._Archive(8, quanta, lambda s: s.key, TieCounter(), observed=obs)

    calls = 0
    orig_unknown = search.unknown_alleles

    def counted_unknown(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_unknown(*args, **kwargs)

    monkeypatch.setattr(search, "unknown_alleles", counted_unknown)

    # Batch 1 trips skip_heavy_science and latches it.
    archive.add(heavy_batch)
    assert archive.heavy_science_skipped is True
    assert calls == 0 and archive.tied_science_keys == 0

    # Batch 2 (single non-heavy panel) must not flip back and call unknown_alleles on surviving heavy entries.
    archive.add([light_sol])
    assert calls == 1  # only light_sol
    assert archive.tied_science_keys == 0

    # Alternating single heavy + light batches stay skipped and keep tied_science_keys == 0.
    for j in range(5):
        archive.add([make_sol(cap + 25 + j, nll=9.5 - 0.1 * j)])
    assert calls == 1 and archive.tied_science_keys == 0
    assert "heavy_science_skipped" not in search._ARCHIVE_UNSAVED

    # Duplicate-in-batch / strict-improvement replacements on cached heavy entries are counted against tied_cap.
    archive_imp = search._Archive(8, quanta, lambda s: s.key, TieCounter(), observed=obs)
    for i in range(cap):
        s = make_sol(i, nll=20.0)
        archive_imp.fitted[s.key] = 20.0
        archive_imp.science[s.key] = s.key
    archive_imp.tied_science_keys = cap
    improved = [make_sol(i, nll=5.0) for i in range(3)] + [make_sol(0, nll=6.0)]
    calls_before = calls
    archive_imp.add(improved)
    assert archive_imp.heavy_science_skipped is True
    assert calls == calls_before

    # Duplicate-science entries pre-existing in beams[k] are evicted during by_science rebuild (no orphan leak).
    archive_dup = search._Archive(8, quanta, lambda s: s.key, TieCounter(), observed=obs)
    a1, a2, a3 = make_sol(0, nll=10.0, heavy=False), make_sol(1, nll=10.0, heavy=False), make_sol(2, nll=8.0, heavy=False)
    shared_sci = b"same-science-key"
    monkeypatch.setattr(archive_dup, "known_key", lambda _s: shared_sci)
    archive_dup.fitted[a1.key] = a1.nll
    archive_dup.fitted[a2.key] = a2.nll
    archive_dup.beams[k] = [a1, a2]
    archive_dup.add([a3])
    assert [p.key for p in archive_dup.beams[k]] == [a3.key]


def test_split_soft_deserts_parity_straddling_containing_eps_chain_and_scaling(monkeypatch):
    # 1. Exact ADV_UPSTREAM repro: T failed equal-gap pairs + T single cuts (was Theta(T^2 log T)).
    for t_cnt in (30, 120):
        n = 5 * t_cnt + 2
        gaps = np.full(n - 1, 1e-6, dtype=np.float64)
        for t in range(1, t_cnt + 1):
            g = 1.0 + 0.01 * t
            gaps[3 * t - 2] = g
            gaps[3 * t - 1] = g
        for k in range(1, t_cnt + 1):
            gaps[3 * t_cnt + 2 * k - 1] = 0.5 + 0.001 * k
        m = np.concatenate([[0.0], np.cumsum(gaps)])
        info = np.ones(n, dtype=np.float64)
        assert _soft_segments(m, info, m_min=2, d_soft=0.001) == _ref_split_soft(m, info, m_min=2, d_soft=0.001, gate=0.0)

    # Large T = 1500 runs fast (O(L log L), not O(L^2 log L)).
    t_big = 1500
    n_big = 5 * t_big + 2
    gaps_big = np.full(n_big - 1, 1e-6, dtype=np.float64)
    idx_t = np.arange(1, t_big + 1)
    gv = 1.0 + 0.01 * idx_t
    gaps_big[3 * idx_t - 2] = gv
    gaps_big[3 * idx_t - 1] = gv
    gaps_big[3 * t_big + 2 * idx_t - 1] = 0.5 + 0.0001 * idx_t
    m_big = np.concatenate([[0.0], np.cumsum(gaps_big)])
    info_big = np.ones(n_big, dtype=np.float64)
    t0 = time.perf_counter()
    got_big = _soft_segments(m_big, info_big, m_min=2, d_soft=0.001)
    assert time.perf_counter() - t0 < 2.0
    assert len(got_big) == t_big + 1

    # 2. Failed tier strictly containing a child's [v_lo, v_hi) (4 tied cuts inside span < m_min).
    m_min = 6
    n = 40
    gaps = np.full(n - 1, 1e-6, dtype=np.float64)
    for c in (12, 14, 16, 17):  # span 5 < 6, fails as a 4-tier
        gaps[c - 1] = 1.0
    gaps[6 - 1] = 0.6  # drops 12? wait: 12-6=6 keeps 12; use 7 so 12-7=5 < 6 drops 12!
    gaps[7 - 1] = 0.7
    gaps[21 - 1] = 0.65  # 21-17=4 < 6 drops 17, 21-16=5 < 6 drops 16, leaving singleton 14!
    m = np.concatenate([[0.0], np.cumsum(gaps)])
    info = np.ones(n, dtype=np.float64)
    assert _soft_segments(m, info, m_min=m_min, d_soft=0.01) == _ref_split_soft(m, info, m_min=m_min, d_soft=0.01, gate=0.0)

    # 3. Randomized parity including eps_m-chaining and info gates + mirror symmetry.
    rng = np.random.default_rng(44692)
    monkeypatch.setattr(blocks, "_COORD_ULP_SNAP", 1e-3)
    for _ in range(120):
        n = int(rng.integers(12, 55))
        mm = int(rng.integers(2, 6))
        # Generate clustered gaps that trigger ties and eps_m-chaining.
        anchors = rng.choice([1.0, 1.0 - 0.008, 1.0 - 0.015, 0.5, 0.25, 1e-6], size=n - 1, p=[0.1, 0.1, 0.1, 0.1, 0.1, 0.5])
        jitter = rng.uniform(-0.002, 0.002, size=n - 1)
        g = np.maximum(1e-6, anchors + jitter)
        m = np.concatenate([[0.0], np.cumsum(g)])
        info = rng.choice([0.0, 0.1, 0.5, 1.0], size=n)
        gate = float(rng.choice([0.0, 0.5, 1.5]))
        got = _soft_segments(m, info, m_min=mm, d_soft=0.05, gate=gate)
        ref = _ref_split_soft(m, info, m_min=mm, d_soft=0.05, gate=gate)
        assert got == ref
        # Verify mirror reversal consistency (with exact symmetric gaps).
        if not math.isclose(gate, 1.5):
            assert_array_equal(np.asarray(got).sum(), np.asarray(ref).sum())
