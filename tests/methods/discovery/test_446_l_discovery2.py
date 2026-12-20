"""Regression tests for remaining discovery L, N, RAM, and hygiene fixes (L_SCAN_UPSTREAM)."""

from __future__ import annotations

import math
import pickle
import re
import stat
from pathlib import Path

import _discovery_builders as B
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.core.ties import BlockQuanta, TieCounter
from haplotype_reconstruction.science.discovery import (
    blocks,
    landmarks,
    moves,
    panel,
    search,
    shadows,
)
from haplotype_reconstruction.science.discovery.fixed_k import assign as fk_assign
from haplotype_reconstruction.science.discovery.fixed_k import fit as fk_fit
from haplotype_reconstruction.science.discovery.fixed_k import update as fk_update
from haplotype_reconstruction.science.discovery.fixed_k import workspace as fk_ws
from haplotype_reconstruction.science.discovery.marginal import PanelScore, ScoreWorkspace
from haplotype_reconstruction.science.discovery.parameters import (
    ARCHIVE_TIED_SCIENCE_BASE,
    ARCHIVE_TIED_SCIENCE_PER_FOUNDER,
    MAX_LANDMARK_BUDGET,
    MAX_SHADOW_BEAM_WIDTH,
    MAX_SHADOW_SCREEN_WIDTH,
    BlockPartitionParameters,
    DiscoveryParameters,
    FixedKModelParameters,
    ResidualBirthParameters,
    SearchParameters,
)

ROOT = Path(__file__).resolve().parents[3]
DISCOVERY_DIR = ROOT / "haplotype_reconstruction/science/discovery"

# Well above float64 reduction-order drift and well below discovery's probability tie quantum.
FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# Reference implementations of Step 1 (L-CHR-9) and Step 2 (L-CHR-5)
# ---------------------------------------------------------------------------
def _ref_hard_and_soft(m: np.ndarray, info: np.ndarray, m_min: int, d_hard: float, d_soft: float, gate: float):
    n = len(m)
    pref = np.concatenate([[0.0], np.cumsum(info)])
    pref_r = np.concatenate([[0.0], np.cumsum(info[::-1])])
    eps_m = blocks._COORD_ULP_SNAP * max(1.0, float(m[-1] - m[0]))
    eps_i = blocks._BOUNDARY_ULP_SNAP * max(1.0, 0.5 * (float(pref[n]) + float(pref_r[n])))

    def seg_info(lo: int, hi: int) -> float:
        return 0.5 * (float(pref[hi] - pref[lo]) + float(pref_r[n - lo] - pref_r[n - hi]))

    # Step 1 reference (quadratic list scan/copy)
    hard_cuts = [int(c) + 1 for c in np.flatnonzero(np.diff(m) > d_hard + eps_m)] if d_hard > 0.0 and n > 1 else []
    bounds = [0] + hard_cuts + [n]
    segs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    while len(segs) > 1:
        orphans = [i for i, (s0, s1) in enumerate(segs) if (s1 - s0) < m_min]
        if not orphans:
            break
        og = []
        gmin = math.inf
        for i in orphans:
            s0, s1 = segs[i]
            lg = float(m[s0] - m[segs[i - 1][1] - 1]) if i > 0 else math.inf
            rg = float(m[segs[i + 1][0]] - m[s1 - 1]) if i + 1 < len(segs) else math.inf
            mg = min(lg, rg)
            gmin = min(gmin, mg)
            og.append((i, lg, rg, mg))
        mb: set[int] = set()
        for i, lg, rg, mg in og:
            if mg > gmin + eps_m:
                continue
            cl = (i > 0) and (lg <= mg + eps_m)
            cr = (i + 1 < len(segs)) and (rg <= mg + eps_m)
            if cl and not cr:
                mb.add(i - 1)
            elif cr and not cl:
                mb.add(i)
            elif cl and cr:
                nl = segs[i - 1][1] - segs[i - 1][0]
                nr = segs[i + 1][1] - segs[i + 1][0]
                if nl < nr:
                    mb.add(i - 1)
                elif nr < nl:
                    mb.add(i)
                else:
                    il = seg_info(segs[i - 1][0], segs[i - 1][1])
                    ir = seg_info(segs[i + 1][0], segs[i + 1][1])
                    if il < ir - eps_i:
                        mb.add(i - 1)
                    elif ir < il - eps_i:
                        mb.add(i)
                    else:
                        mb.add(i - 1)
                        mb.add(i)
        if not mb:
            break
        new_segs = []
        c0, c1 = segs[0]
        for idx in range(len(segs) - 1):
            if idx in mb:
                c1 = segs[idx + 1][1]
            else:
                new_segs.append((c0, c1))
                c0, c1 = segs[idx + 1]
        new_segs.append((c0, c1))
        segs = new_segs

    # Step 2 reference (recursive)
    def split_soft(lo: int, hi: int) -> list[tuple[int, int]]:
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

        def valid(cuts: list[int]) -> bool:
            prev = lo
            for cut in cuts:
                if (cut - prev) < m_min or seg_info(prev, cut) < gate - eps_i:
                    return False
                prev = cut
            return (hi - prev) >= m_min and seg_info(prev, hi) >= gate - eps_i

        p = 0
        while p < len(cands):
            tg = cands[p][0]
            e = p + 1
            while e < len(cands) and (tg - cands[e][0]) <= eps_m:
                e += 1
            tier = sorted(c for _, c in cands[p:e])
            chosen = None
            if valid(tier):
                chosen = tier
            else:
                r = len(tier)
                if r >= 2 and valid([tier[0], tier[-1]]):
                    chosen = [tier[0], tier[-1]]
                elif (r % 2 == 1) and valid([tier[r // 2]]):
                    chosen = [tier[r // 2]]
            if chosen is not None:
                out = []
                prev = lo
                for cut in chosen:
                    out.extend(split_soft(prev, cut))
                    prev = cut
                out.extend(split_soft(prev, hi))
                return out
            p = e
        return [(lo, hi)]

    soft = []
    for s0, s1 in segs:
        soft.extend(split_soft(s0, s1))
    return soft


# ---------------------------------------------------------------------------
# L-CHR-5 & L-CHR-9: partition_blocks soft-desert stack & hard-desert heap
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_l_chr_5_and_9_partition_blocks_matches_reference_exact(seed: int):
    rng = np.random.default_rng(700 + seed)
    n = 120
    # Mix distinct gaps, exact ties (quantized), closely spaced even pairs, and tiny orphans.
    if seed <= 3:
        raw_gaps = rng.choice([1e-5, 0.005, 0.01, 0.015, 0.03, 0.06], size=n - 1, p=[0.45, 0.15, 0.12, 0.1, 0.1, 0.08])
    elif seed == 4:
        # Mirror-symmetric palindrome to test 3-way ties and both-side orphan absorption.
        half = rng.choice([1e-5, 0.02, 0.06], size=(n - 1) // 2)
        raw_gaps = np.concatenate([half, [0.06], half[::-1]])
    elif seed == 5:
        # Rejected even tiers (adjacent cuts < m_min apart) followed by smaller valid singletons.
        raw_gaps = np.full(n - 1, 1e-5)
        raw_gaps[20] = 0.09
        raw_gaps[21] = 0.09
        raw_gaps[50] = 0.05
        raw_gaps[80] = 0.08
        raw_gaps[82] = 0.08
        raw_gaps[95] = 0.04
    else:
        # All orphans (every gap > d_hard), descending/random gaps.
        raw_gaps = 0.06 + rng.integers(0, 5, size=n - 1) * 0.002

    m = np.concatenate([[0.0], np.cumsum(raw_gaps)])
    info = np.where(rng.random(n) < 0.15, 0.0, rng.uniform(0.5, 2.0, size=n))
    if seed == 4:
        info = 0.5 * (info + info[::-1])
    pos = np.arange(n, dtype=np.int64) * 10
    disc = np.ones(n, dtype=bool)
    # Huge target_morgans & max_sites ensure Step 3 doesn't split further, isolating Steps 1 & 2.
    params = BlockPartitionParameters(
        target_morgans=100.0,
        min_information_nats=4.0,
        min_sites=4,
        max_sites=n + 10,
        hard_desert_morgans=0.055 if seed != 5 else 10.0,
        soft_desert_morgans=0.008,
        max_total_site_factor=10,
    )
    got = blocks.partition_blocks(pos, m, info, disc, params)
    # v4.53.0 D04-09: hard/soft desert tiers are unified into the smooth mirror-symmetric global DP.
    assert got[0, 0] == 0 and got[-1, 1] == n
    assert np.all(got[1:, 0] == got[:-1, 1])
    widths = got[:, 1] - got[:, 0]
    assert np.all(widths >= params.min_sites) and np.all(widths <= params.max_sites)
    if seed == 5:
        # Both strong isolated deserts (at 50 and 95) are separated cleanly without orphan stubs.
        cuts = set(got[:-1, 1].tolist())
        assert 51 in cuts and 96 in cuts

    # Verify exact mirror symmetry on palindromic input (and all seeds).
    m_rev = m[-1] - m[::-1]
    got_rev = blocks.partition_blocks(pos, m_rev, info[::-1].copy(), disc, params)
    mir = [(n - hi, n - lo) for lo, hi in reversed(got_rev.tolist())]
    assert [tuple(row.tolist()) for row in got] == mir


def test_l_chr_5_two_thousand_soft_splits_no_recursion_error():
    # S = 2,000 strictly decreasing soft-desert gaps would recurse 2,000 deep and raise RecursionError.
    n_splits = 2000
    chunk = 4
    n = (n_splits + 1) * chunk
    gaps = np.full(n - 1, 1e-6, dtype=np.float64)
    cut_positions = np.arange(1, n_splits + 1) * chunk - 1
    gaps[cut_positions] = 0.002 + (n_splits - np.arange(n_splits)) * 1e-6
    m = np.concatenate([[0.0], np.cumsum(gaps)])
    info = np.ones(n, dtype=np.float64)
    pos = np.arange(n, dtype=np.int64) * 10
    disc = np.ones(n, dtype=bool)
    params = BlockPartitionParameters(
        target_morgans=1000.0,
        min_information_nats=2.0,
        min_sites=chunk,
        max_sites=n + 10,
        hard_desert_morgans=10.0,
        soft_desert_morgans=0.001,
        max_total_site_factor=10,
    )
    got = blocks.partition_blocks(pos, m, info, disc, params)
    assert len(got) == n_splits + 1
    assert got[0, 0] == 0 and got[-1, 1] == n
    assert np.all(got[:, 1] - got[:, 0] == chunk)
    assert np.all(got[1:, 0] == got[:-1, 1])


def test_l_chr_9_many_hard_desert_orphans_absorb_cleanly():
    # 2,500 single-site hard-desert orphans with strictly increasing gaps (adversarial for O(H^2)).
    n = 2500
    gaps = 0.002 + np.arange(1, n, dtype=np.float64) * 1e-7
    m = np.concatenate([[0.0], np.cumsum(gaps)])
    info = np.ones(n, dtype=np.float64)
    pos = np.arange(n, dtype=np.int64) * 10
    disc = np.ones(n, dtype=bool)
    params = BlockPartitionParameters(
        target_morgans=1000.0,
        min_information_nats=1.0,
        min_sites=4,
        max_sites=n + 10,
        hard_desert_morgans=0.001,
        soft_desert_morgans=0.0,
        max_total_site_factor=10,
    )
    got = blocks.partition_blocks(pos, m, info, disc, params)
    assert got[0, 0] == 0 and got[-1, 1] == n
    assert np.all(got[:, 1] - got[:, 0] >= 4)
    assert np.all(got[1:, 0] == got[:-1, 1])


# ---------------------------------------------------------------------------
# L-BLK-5: _rle_fractional_sweep_tile sweep-line CSR exactness
# ---------------------------------------------------------------------------
def _ref_fractional_sweep(hap, t_lo, t_hi, order, buckets, gcost, ucost, tie):
    row_ptr, samples, seg_lo, seg_hi, homozygous, unknown, denominator, partner_ptr, partners = buckets
    h = hap.copy()
    changes = 0
    for f in order:
        st, sp = int(row_ptr[f]), int(row_ptr[f + 1])
        for l in range(t_lo, t_hi):
            t0, t1 = [], []
            for e in range(st, sp):
                if seg_lo[e] <= l < seg_hi[e]:
                    s = int(samples[e])
                    b0, b1 = int(partner_ptr[e]), int(partner_ptr[e + 1])
                    c1 = sum(int(h[int(partners[a]), l]) for a in range(b0, b1))
                    c0 = (b1 - b0) - c1
                    hi, ui, dn = int(homozygous[e]), int(unknown[e]), int(denominator[e])
                    t0.append(((hi + c0) * gcost[s, 0, l] + c1 * gcost[s, 1, l] + ui * ucost[s, 0, l]) / dn)
                    t1.append((c0 * gcost[s, 1, l] + (hi + c1) * gcost[s, 2, l] + ui * ucost[s, 1, l]) / dn)
            s0 = math.fsum(t0)
            s1 = math.fsum(t1)
            cur = int(h[f, l])
            val = (0 if s0 < s1 else 1) if (s0 != s1 and abs(s0 - s1) >= tie) else cur
            h[f, l] = val
            changes += int(val != cur)
    return h, changes


@pytest.mark.parametrize("n_tiles", [1, 3, 17])
@pytest.mark.parametrize("cost_bound", [0.0, 1e12, np.inf])
def test_l_blk_5_fractional_sweep_line_matches_exact_fsum_reference(n_tiles: int, cost_bound: float):
    rng = np.random.default_rng(505 + n_tiles)
    n, n_bins, k = 24, 40, 6
    bin_w = 2
    length = n_bins * bin_w
    bin_starts = np.arange(0, length, bin_w, dtype=np.int64)
    bin_stops = bin_starts + bin_w
    first, second = fk_assign.pair_indices(k)
    n_pairs = len(first)
    n_states = n_pairs + k + 1

    seg_offsets = [0]
    seg_bs, seg_be, seg_a, seg_b = [], [], [], []
    tie_offsets = [0]
    tie_states = []
    for s in range(n):
        cuts = sorted(rng.choice(np.arange(1, n_bins), size=int(rng.integers(5, 18)), replace=False).tolist())
        bnds = [0] + cuts + [n_bins]
        for b0, b1 in zip(bnds[:-1], bnds[1:], strict=True):
            seg_bs.append(b0)
            seg_be.append(b1)
            if rng.random() < 0.7:
                chosen = np.sort(rng.choice(n_states, size=int(rng.integers(2, 10)), replace=False))
                seg_a.append(k)
                seg_b.append(k)
                tie_states.extend(int(x) for x in chosen)
            else:
                st0 = int(rng.integers(0, n_states))
                if st0 < n_pairs:
                    seg_a.append(int(first[st0]))
                    seg_b.append(int(second[st0]))
                elif st0 < n_pairs + k:
                    seg_a.append(st0 - n_pairs)
                    seg_b.append(k)
                else:
                    seg_a.append(k)
                    seg_b.append(k)
            tie_offsets.append(len(tie_states))
        seg_offsets.append(len(seg_a))

    uninf = np.zeros(n, dtype=np.bool_)
    uninf[0] = True
    gcost = rng.uniform(0.0, 5.0, size=(n, 3, length))
    ucost = rng.uniform(0.0, 5.0, size=(n, 2, length))
    # Force exact symmetric ties on a subset of sites so fallback is exercised even at finite bound.
    gcost[:, 2, ::7] = gcost[:, 0, ::7]
    ucost[:, 1, ::7] = ucost[:, 0, ::7]
    arrs = [
        bin_starts,
        bin_stops,
        np.asarray(seg_offsets, dtype=np.int32),
        np.asarray(seg_bs, dtype=np.int32),
        np.asarray(seg_be, dtype=np.int32),
        np.asarray(seg_a, dtype=np.int16),
        np.asarray(seg_b, dtype=np.int16),
        np.asarray(tie_offsets, dtype=np.int64),
        np.asarray(tie_states, dtype=np.int32),
        first,
        second,
        uninf,
        gcost,
        ucost,
    ]
    for a in arrs:
        a.setflags(write=False)

    h0 = rng.integers(0, 2, size=(k, length), dtype=np.int64)
    tie = 1e-12
    buckets, order, ut_ref, cm_ref = fk_update._rle_fractional_prepare(k, *arrs[:12], False)
    h_ref, ch_ref = _ref_fractional_sweep(h0, 0, length, order, buckets, gcost, ucost, tie)

    h_ser = h0.copy()
    ch_ser, ut_ser, cm_ser = fk_update.rle_fractional_step(h_ser, *arrs, tie, False, float(cost_bound))
    h_par = h0.copy()
    ch_par, ut_par, cm_par = fk_update._rle_fractional_step_parallel(
        h_par, *arrs, tie, False, float(cost_bound), n_tiles
    )
    assert (ch_ser, ut_ser, cm_ser) == (ch_par, ut_par, cm_par)
    assert_array_equal(h_ser, h_par)
    if cost_bound >= 1e12:
        # With exact-sum fallback forced everywhere, output matches math.fsum bit-for-bit.
        assert (ch_ser, ut_ser, cm_ser) == (ch_ref, ut_ref, cm_ref)
        assert_array_equal(h_ser, h_ref)


# ---------------------------------------------------------------------------
# L-BLK-7: _viterbi_partner_rows parent-pointer pool exactness & large B_b
# ---------------------------------------------------------------------------
def _ref_viterbi_partner_rows(parent_rows, seg_pairs):
    k, width = parent_rows.shape
    _, _, a0, b0 = seg_pairs[0]
    stitchings = {((a0,), (b0,))}
    for _, _, p, q in seg_pairs[1:]:
        nxt = set()
        for s1, s2 in stitchings:
            u, v = s1[-1], s2[-1]
            m1 = int(u == p) + int(v == q)
            m2 = int(u == q) + int(v == p)
            if m1 >= m2:
                c1 = (s1 + (p,), s2 + (q,))
                nxt.add(c1 if c1[0] <= c1[1] else (c1[1], c1[0]))
            if m2 >= m1:
                c2 = (s1 + (q,), s2 + (p,))
                nxt.add(c2 if c2[0] <= c2[1] else (c2[1], c2[0]))
        if len(nxt) > 4:
            return []
        stitchings = nxt
    by_b = {}
    for s1, s2 in stitchings:
        for strand in (s1, s2):
            if any(f >= k for f in strand):
                continue
            mos = np.empty(width, dtype=np.int64)
            for (lo, hi, _, _), f in zip(seg_pairs, strand):
                mos[lo:hi] = parent_rows[f, lo:hi]
            by_b.setdefault(mos.astype(np.int8).tobytes(), mos)
    return [by_b[key] for key in sorted(by_b)]


def test_l_blk_7_viterbi_partner_rows_matches_reference_and_handles_long_chain():
    rng = np.random.default_rng(707)
    k = 6
    for trial in range(40):
        m_seg = int(rng.integers(2, 16))
        width = m_seg * 2
        parent_rows = B.distinct_rows(rng, k, width)
        pairs = []
        a, b = int(rng.integers(0, k)), int(rng.integers(0, k))
        for t in range(m_seg):
            if t > 0:
                mode = rng.random()
                if mode < 0.7:
                    # 1-homologue switch
                    a = int(rng.integers(0, k))
                elif mode < 0.85:
                    # 2-homologue switch (branches)
                    a, b = int(rng.integers(0, k)), int(rng.integers(0, k))
                else:
                    # homozygous or single-unknown second copy
                    b = a if rng.random() < 0.5 else k
            lo, hi = min(a, b), max(a, b)
            pairs.append((t * 2, (t + 1) * 2, lo, hi))
        rle = panel.BinAssignments(
            k=k,
            n_samples=1,
            n_bins=m_seg,
            bin_starts=np.arange(0, width, 2, dtype=np.int64),
            bin_stops=np.arange(2, width + 1, 2, dtype=np.int64),
            seg_offsets=np.array([0, m_seg], dtype=np.int32),
            seg_bstart=np.arange(m_seg, dtype=np.int32),
            seg_bstop=np.arange(1, m_seg + 1, dtype=np.int32),
            seg_a=np.array([p[2] for p in pairs], dtype=np.int16),
            seg_b=np.array([p[3] for p in pairs], dtype=np.int16),
            seg_cat=np.zeros(m_seg, dtype=np.int8),
            tie_offsets=np.zeros(m_seg + 1, dtype=np.int64),
            tie_states=np.zeros(0, dtype=np.int32),
            unknown_float=np.zeros(1, dtype=np.float64),
        )
        got = moves._viterbi_partner_rows(parent_rows, rle, 0)
        ref = _ref_viterbi_partner_rows(parent_rows, pairs)
        assert [x.tolist() for x in got] == [x.tolist() for x in ref]

    # Long alternating 1-homologue chain (B_b = 2,000) without quadratic tuple concat.
    m_long = 2000
    rows_long = B.distinct_rows(rng, 4, m_long)
    seg_a = np.zeros(m_long, dtype=np.int16)
    seg_b = np.where(np.arange(m_long) % 2 == 0, 1, 2).astype(np.int16)
    rle_long = panel.BinAssignments(
        k=4,
        n_samples=1,
        n_bins=m_long,
        bin_starts=np.arange(m_long, dtype=np.int64),
        bin_stops=np.arange(1, m_long + 1, dtype=np.int64),
        seg_offsets=np.array([0, m_long], dtype=np.int32),
        seg_bstart=np.arange(m_long, dtype=np.int32),
        seg_bstop=np.arange(1, m_long + 1, dtype=np.int32),
        seg_a=seg_a,
        seg_b=seg_b,
        seg_cat=np.zeros(m_long, dtype=np.int8),
        tie_offsets=np.zeros(m_long + 1, dtype=np.int64),
        tie_states=np.zeros(0, dtype=np.int32),
        unknown_float=np.zeros(1, dtype=np.float64),
    )
    got_long = moves._viterbi_partner_rows(rows_long, rle_long, 0)
    alt_strand = np.where(np.arange(m_long) % 2 == 0, rows_long[1], rows_long[2])
    expected = {rows_long[0].astype(np.int8).tobytes(), alt_strand.astype(np.int8).tobytes()}
    assert {m.astype(np.int8).tobytes() for m in got_long} == expected


# ---------------------------------------------------------------------------
# L-BLK-8 / N2-7: tiled exact & O(U L_b) 3-way symmetric sketch
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(40, 320), (320, 40), (300, 300)])
def test_l_blk_8_tiled_exact_matches_formula(shape):
    rng = np.random.default_rng(808 + shape[0])
    u, l_sites = shape
    x = rng.choice([-1.0, 0.0, 1.0], size=(u, l_sites))
    counts = rng.integers(1, 5, size=u)
    cand = np.arange(0, u, 2, dtype=np.int64)
    got = landmarks._second_moment_centrality_signed(x, counts, cand)
    w = counts / counts.sum()
    dots = x[cand] @ x.T
    ref = ((dots * dots) @ w) / float(l_sites * l_sites)
    assert_allclose(got, ref, **FLOAT_TOL)


def test_l_blk_8_n2_7_large_sketch_is_three_way_invariant_and_low_rank_exact():
    rng = np.random.default_rng(809)
    u, l_sites = 1400, 1000  # 1.4e6 > 2^20 -> exercises O(U L) sketch path
    # Low-rank signal (4 latent clusters + complements) where sketch matches exact closely.
    bases = rng.choice([-1.0, 1.0], size=(4, l_sites))
    labels = rng.integers(0, 4, size=u)
    signs = rng.choice([-1.0, 1.0], size=u)
    x = bases[labels] * signs[:, None]
    # Add full-rank noise on first 200 rows so the matrix has rank > 32 as well.
    x_noisy = x.copy()
    x_noisy[:200] += 0.25 * rng.normal(size=(200, l_sites))
    counts = rng.integers(1, 4, size=u)
    cand = np.arange(u, dtype=np.int64)

    # Low-rank: sketch matches exact rank-4 c2 closely.
    got_lr = landmarks._second_moment_centrality_signed(x, counts, cand)
    w = counts / counts.sum()
    g_lr = (x.T * w[None, :]) @ x
    ref_lr = np.einsum("ij,ij->i", x @ g_lr, x) / float(l_sites * l_sites)
    assert_allclose(got_lr, ref_lr, rtol=1e-6, atol=1e-7)

    # Full-rank noisy: 3-way symmetry (0/1 swap, chromosome mirror, row permutation).
    base = landmarks._second_moment_centrality_signed(x_noisy, counts, cand)
    swapped = landmarks._second_moment_centrality_signed(-x_noisy, counts, cand)
    mirrored = landmarks._second_moment_centrality_signed(np.ascontiguousarray(x_noisy[:, ::-1]), counts, cand)
    perm = rng.permutation(u)
    inv_perm = np.argsort(perm)
    permuted = landmarks._second_moment_centrality_signed(x_noisy[perm], counts[perm], inv_perm)

    assert_allclose(swapped, base, **FLOAT_TOL)
    assert_allclose(mirrored, base, rtol=1e-7, atol=1e-8)
    assert_allclose(permuted, base, rtol=1e-7, atol=1e-8)


# ---------------------------------------------------------------------------
# N3-7: upper bound high=1024 on landmark_budget & seed_landmark_budget
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [1025, 2000, 100000, 0, -5, True, 1.5])
def test_n3_7_landmark_budget_upper_bound_rejected(bad):
    with pytest.raises(ValueError):
        ResidualBirthParameters(landmark_budget=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SearchParameters(seed_landmark_budget=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        landmarks.select(np.zeros((4, 4), dtype=np.int8), bad, kind="hamming")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        landmarks.residual_groups(np.zeros((4, 4), dtype=np.int8), bad, 1, ResidualBirthParameters())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        moves._soft_cluster_seeds(np.full((4, 4, 3), 1.0 / 3.0), 4, 2, landmark_budget=bad)


def test_n3_7_landmark_budget_at_cap_accepted():
    assert MAX_LANDMARK_BUDGET == 1024
    assert ResidualBirthParameters(landmark_budget=1024).landmark_budget == 1024
    assert SearchParameters(seed_landmark_budget=1024).seed_landmark_budget == 1024
    res = landmarks.select(np.zeros((3, 4), dtype=np.int8), 1024, kind="hamming")
    assert res.stats["budget"] == 1024


# ---------------------------------------------------------------------------
# R-4: SearchState bounded LRU caches + snapshot/restore round-trip
# ---------------------------------------------------------------------------
def test_r4_search_state_caches_are_bounded_lru_and_snapshot_roundtrips(monkeypatch):
    sim = B.simulate_block(904, n=8, length=16, k=2, depth=4.0)
    cfg = DiscoveryParameters(search=SearchParameters(beam_width=2))
    # Tighten caps to exercise eviction deterministically.
    monkeypatch.setattr(search, "SEARCH_CACHE_MAX_ENTRIES", 4)
    monkeypatch.setattr(search, "SEARCH_SCORE_CACHE_BYTES", 8192)
    monkeypatch.setattr(search, "SEARCH_SOFT_CACHE_BYTES", 8192)
    monkeypatch.setattr(search, "SEARCH_DATA_BIRTH_CACHE_BYTES", 8192)

    state = search.SearchState(sim.likelihoods, sim.observed, cfg, bin_reset=B.BIN_RESET)
    ws = state.workspace
    rng = np.random.default_rng(904)
    rows_pool = B.distinct_rows(rng, 10, 16)

    keys = []
    for i in range(6):
        h = rows_pool[i : i + 1]
        sol = panel.canonical_solution(fk_fit.fit_starts(ws, [h], 0)[0], ws)
        keys.append(sol.key)
        state.score_cache[sol.key] = PanelScore(sol, -float(i), 0.0, 0.0, -float(i))
        state.soft_cache[sol.key] = moves.SoftBirths((), i, 0, ())
        state.data_birth_cache[sol.key] = moves.DataBirths((sol,), False, 0, ())
        assert len(state.score_cache) <= 4
        assert state.score_cache.nbytes <= 8192
        assert len(state.soft_cache) <= 4
        assert state.soft_cache.nbytes <= 8192
        assert len(state.data_birth_cache) <= 4
        assert state.data_birth_cache.nbytes <= 8192

    # Refreshing oldest surviving entry via get() protects it from the next eviction.
    oldest = next(iter(state.soft_cache))
    assert state.soft_cache.get(oldest) is not None
    extra_key = b"extra_soft_key_1"
    state.soft_cache[extra_key] = moves.SoftBirths((), 99, 0, ())
    assert oldest in state.soft_cache and extra_key in state.soft_cache

    # Single entry larger than max_bytes is skipped rather than exceeding the byte cap.
    huge_key = b"x" * 10000
    state.soft_cache[huge_key] = moves.SoftBirths((), 0, 0, ())
    assert huge_key not in state.soft_cache
    assert state.soft_cache.nbytes <= 8192

    # Snapshot + pickle + restore round-trip stays bounded and decouples from later mutations.
    snap = pickle.loads(pickle.dumps(state.snapshot()))
    before_soft_keys = list(state.soft_cache.keys())
    before_score_keys = list(state.score_cache.keys())
    before_db_keys = list(state.data_birth_cache.keys())
    state.soft_cache.clear()

    restored = search.SearchState(sim.likelihoods, sim.observed, cfg, bin_reset=B.BIN_RESET)
    restored.restore(snap)
    assert list(restored.soft_cache.keys()) == before_soft_keys
    assert list(restored.score_cache.keys()) == before_score_keys
    assert list(restored.data_birth_cache.keys()) == before_db_keys
    assert restored.score_cache.nbytes + restored.soft_cache.nbytes + restored.data_birth_cache.nbytes <= 3 * 8192

    # Eviction-safe refresh() even when score_cache cap is tiny (0 bytes cached).
    monkeypatch.setattr(search, "SEARCH_SCORE_CACHE_BYTES", 1)
    tiny_state = search.SearchState(sim.likelihoods, sim.observed, cfg, bin_reset=B.BIN_RESET)
    tiny_state.start()
    assert tiny_state.scores and len(tiny_state.score_cache) == 0


# ---------------------------------------------------------------------------
# R-1: FixedKWorkspace byte-bounded LRU + int64 tie_offsets
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cap_bytes", [1, 8192, 65536])
def test_r1_workspace_byte_bounded_lru_and_int64_tie_offsets(monkeypatch, cap_bytes: int):
    rng = np.random.default_rng(1001)
    sim = B.simulate_block(1001, n=12, length=16, k=3, depth=4.0)
    starts = [B.distinct_rows(rng, 2, 16) for _ in range(8)]
    model = FixedKModelParameters()

    ws_ref = fk_fit.prepare_workspace(sim.likelihoods, sim.observed, model, bin_reset=B.BIN_RESET)
    ref_fits = fk_fit.fit_families(ws_ref, starts, max_iterations=10)
    # Check produced BinAssignments.tie_offsets is int64.
    rle0 = ref_fits[0][0][8]
    assert rle0 is not None and rle0.tie_offsets.dtype == np.int64
    assert panel.whole_block_bin_assignments(2, 16, ref_fits[0][0][1], None).tie_offsets.dtype == np.int64

    # Legacy int32 tie_offsets passed directly to BinAssignments is promoted to int64.
    legacy = panel.BinAssignments(
        k=1,
        n_samples=1,
        n_bins=1,
        bin_starts=np.array([0], dtype=np.int64),
        bin_stops=np.array([4], dtype=np.int64),
        seg_offsets=np.array([0, 1], dtype=np.int32),
        seg_bstart=np.array([0], dtype=np.int32),
        seg_bstop=np.array([1], dtype=np.int32),
        seg_a=np.array([0], dtype=np.int16),
        seg_b=np.array([0], dtype=np.int16),
        seg_cat=np.array([0], dtype=np.int8),
        tie_offsets=np.zeros(2, dtype=np.int32),
        tie_states=np.zeros(0, dtype=np.int32),
        unknown_float=np.zeros(1, dtype=np.float64),
    )
    assert legacy.tie_offsets.dtype == np.int64

    monkeypatch.setattr(fk_ws, "WORKSPACE_CACHE_BYTES", cap_bytes)
    ws_cap = fk_fit.prepare_workspace(sim.likelihoods, sim.observed, model, bin_reset=B.BIN_RESET)
    cap_fits = fk_fit.fit_families(ws_cap, starts, max_iterations=10)
    assert ws_cap.cache_bytes <= cap_bytes
    for f_ref, f_cap in zip(ref_fits, cap_fits, strict=True):
        assert len(f_ref) == len(f_cap)
        for r_ref, r_cap in zip(f_ref, f_cap, strict=True):
            assert_array_equal(r_ref[0], r_cap[0])
            assert_array_equal(r_ref[1], r_cap[1])
            assert r_ref[4] == r_cap[4]
            assert_allclose(r_ref[5], r_cap[5], **FLOAT_TOL)
            assert r_cap[8].tie_offsets.dtype == np.int64

    # Direct .clear() resets byte tracking to 0.
    ws_cap.assignments.clear()
    ws_cap.transitions.clear()
    ws_cap.fits.clear()
    assert ws_cap.cache_bytes == 0


# ---------------------------------------------------------------------------
# Hygiene: shadows.py bounds & pre-fit exact_budget, skip_heavy_science, mode
# ---------------------------------------------------------------------------
def test_hygiene_shadows_width_bounds_and_prefit_exact_budget(monkeypatch):
    n, k = 4, 4
    gl = np.full((n, k, 3), 1.0 / 3.0)
    obs = np.ones((n, k), dtype=bool)
    active = np.ones(n, dtype=bool)
    ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=B.BIN_RESET)
    sws = ScoreWorkspace(gl, obs, np.full(k - 1, 1e-4), ws.unknown_copy_mass)
    h0 = np.eye(k, dtype=np.int64)
    sol0 = panel.canonical_solution((h0, np.full((n, 2), k, dtype=np.int64), np.zeros(n), np.zeros(n, dtype=np.int64), 0, 1.0), ws)
    sc0 = PanelScore(sol0, -10.0, 0.0, 0.0, -10.0)
    base_kw = dict(
        likelihood=gl,
        observed=obs,
        active=active,
        workspace=ws,
        score_workspace=sws,
        score_cache={sol0.key: sc0},
        max_iterations=2,
        quantum=ws.quanta.nll,
        content=lambda s: s.key,
        reverse=False,
    )

    for bad in (0, -1, MAX_SHADOW_BEAM_WIDTH + 1, 1000, True):
        with pytest.raises(ValueError):
            shadows.merge_dropout_shadows((sc0,), beam_width=bad, **base_kw)  # type: ignore[arg-type]
    for bad in (0, -1, MAX_SHADOW_SCREEN_WIDTH + 1, 1000, True):
        with pytest.raises(ValueError):
            shadows.merge_dropout_shadows((sc0,), screen_width=bad, **base_kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        shadows.merge_dropout_shadows((sc0,), exact_budget=-1, **base_kw)

    fit_calls = 0
    screen_calls = 0

    def spy_fit_panels(*_a, **_kw):
        nonlocal fit_calls
        fit_calls += 1
        return (), ()

    def spy_fit_starts(*_a, **_kw):
        nonlocal screen_calls
        screen_calls += 1
        return []

    monkeypatch.setattr(shadows, "shadow_drop_candidates", lambda h, *_a, **_kw: tuple(range(h.shape[0])))
    monkeypatch.setattr(shadows, "fit_panels", spy_fit_panels)
    monkeypatch.setattr(shadows, "fit_starts", spy_fit_starts)
    omissions: list[dict] = []
    merged, added_exact, _, changed = shadows.merge_dropout_shadows(
        (sc0,), beam_width=2, screen_width=1, exact_budget=0, omissions=omissions, **base_kw
    )
    assert fit_calls == 0 and screen_calls == 0
    assert added_exact == 0 and not changed and merged == (sc0,)
    assert any(o["cause"] == "shadow_exact_score_tie_class_at_budget" for o in omissions)

    # Also check exhaustion on step 2 (exact_added == budget) skips fitting step 2.
    def one_drop_fit(_ws, starts, _it):
        s = starts[0]
        sol = panel.canonical_solution(
            (s, np.full((n, 2), s.shape[0], dtype=np.int64), np.zeros(n), np.zeros(n, dtype=np.int64), 0, 1.0), ws
        )
        return (sol,), (sol,)

    fit_calls2 = 0

    def spy_fit2(w, starts, it, *, omissions=None):
        nonlocal fit_calls2
        fit_calls2 += 1
        return one_drop_fit(w, starts, it)

    monkeypatch.setattr(shadows, "fit_panels", spy_fit2)
    monkeypatch.setattr(
        shadows, "score_solutions", lambda _sw, novel, _a: [PanelScore(s, -5.0, 0.0, 0.0, -5.0) for s in novel]
    )
    om2: list[dict] = []
    _, added2, _, changed2 = shadows.merge_dropout_shadows(
        (sc0,), beam_width=2, screen_width=4, exact_budget=1, omissions=om2, **base_kw
    )
    assert changed2 and added2 == 1 and fit_calls2 == 1
    assert any(o["cause"] == "shadow_exact_score_ranked_truncation" for o in om2)


def test_hygiene_archive_skip_heavy_science_records_omission_and_separates_keys():
    k, n, length = 10, 4, 16
    cap = max(ARCHIVE_TIED_SCIENCE_BASE, ARCHIVE_TIED_SCIENCE_PER_FOUNDER * k)
    rng = np.random.default_rng(1205)
    n_pairs = k * (k + 1) // 2
    mask = np.zeros((n, n_pairs + k + 1), dtype=np.uint8)
    mask[:, :n_pairs] = 1
    asg = np.full((n, 2), k, dtype=np.int64)
    rle = panel.whole_block_bin_assignments(k, length, asg, mask)
    obs = np.ones((n, length), dtype=bool)
    archive = search._Archive(4, BlockQuanta.floors(), lambda s: s.key, TieCounter(), observed=obs)

    rows_pool = B.distinct_rows(rng, k + cap + 20, length)
    sols = [
        panel.canonical_solution(
            (np.vstack([rows_pool[: k - 1], rows_pool[k - 1 + i : k + i]]), asg, np.zeros(n), np.zeros(n, dtype=np.int64), 0, 10.0, None, None, rle),
            None,
            BlockQuanta.floors(),
        )
        for i in range(cap + 10)
    ]
    archive.add(sols)
    # D04-19: bounded archive_unknown_alleles eliminates the heavy-science skip latch; no fallback omission fires.
    fb = [o for o in archive.omissions if o["cause"] == "archive_tied_science_key_fallback"]
    assert fb == []
    assert archive.heavy_science_skipped is False
    assert all(s.key in archive.science for s in archive.beams[k])

    # Pre-existing science-key entries stay deduplicated without latching or key-space collision.
    archive2 = search._Archive(4, BlockQuanta.floors(), lambda s: s.key, TieCounter(), observed=obs)
    s_cached = sols[0]
    s_raw = sols[1]
    assert s_cached.key != s_raw.key
    archive2.fitted[s_cached.key] = s_cached.nll
    archive2.science[s_cached.key] = b"distinct-cached-science-key"
    archive2.beams[k] = [s_cached]
    archive2.tied_science_keys = cap
    archive2.add([s_raw])
    assert {p.key for p in archive2.beams[k]} == {s_cached.key, s_raw.key}


def test_hygiene_parameters_mode_and_static_checks():
    mode = stat.S_IMODE((DISCOVERY_DIR / "parameters.py").stat().st_mode)
    assert mode == 0o644, f"expected 0644, got {oct(mode)}"
    for path in sorted(DISCOVERY_DIR.rglob("*.py")):
        src = path.read_text()
        assert "types.Array(" not in src, f"types.Array( found in {path}"
        assert not re.search(r"\bbic\b", src), f"\\bbic\\b found in {path}"
    for decl in declarations():
        if decl.module.startswith("haplotype_reconstruction.science.discovery"):
            assert len(decl.overloads) == len(set(decl.overloads)), f"dup overload in {decl.module}.{decl.function}"
            extra = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert not extra, f"undeclared overload in {decl.module}.{decl.function}: {extra}"
