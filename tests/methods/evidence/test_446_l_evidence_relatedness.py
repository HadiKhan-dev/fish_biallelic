"""Release v4.46.0 regression tests for upstream L/N/RAM linearity fixes.

Covers ``science/evidence/``, ``science/relatedness/``, and ``science/shared/``
(``symmetry.py``, ``observation.py``, ``reads.py``) findings from ``L_SCAN_UPSTREAM.md``:
- L-CHR-3 / N2-2: ``sample_quality._segments`` lexsort + searchsorted.
- L-CHR-4 / N2-3: ``sample_quality._Collector._reduce`` geometric doubling.
- L-CHR-7 / N2-5: ``sample_quality._Collector.add`` monotonic ready cursor.
- L-CHR-10: ``read_model.calibrate.select`` O(B_fold) leave-one-out flips.
- L-CHR-11: ``sample_quality._detection_limits`` equal-pi merge & ``_detection_amplitude`` DFS node cap.
- N2-4 & R-6: ``site_quality._genotype_counts_into`` over-depth sort/RLE & ``_peak_core`` sparse histogram.
- N2-6: ``read_model.fit._fit_sample`` direct scalar indexing (no per-sample ``shared.local()`` copy).
- N3-1 & N3-4: ``relatedness.partition`` ``slots_version``, ``blocked_for_any``, and O(N) ``targets``.
- N3-2: ``relatedness.search._moves`` lazy per-sample max-heap & incremental parent-block invalidation.
- N3-3: ``relatedness.rate._exclude_inconsistent`` O(F_r^2 G_r) non-finite LOO counts.
- N3-5: ``relatedness.search._agglomerate_loop`` lazy max-heap + canonical tie-band heap.
- N3-6: ``relatedness.ancestry._spectral_starts`` matrix-free deterministic ``eigsh`` for N > 64.
- N3-9: ``relatedness.pair_index.pair_indices`` O(1) upper-triangle seek.
- T_anc guard: ``FamilyParameters.source_shares`` length bound (1..4).
- LL-CHR-1: ``shared.symmetry.split_symmetric_distances`` monotone O(L) fast path.
- L-CHR-8: ``shared.observation`` direct 2-axis override gather (no full-M copy).
- R-3: ``shared.reads._held_bytes`` ``"rows"`` accounting & ``READ_TABLE_CACHE_BYTES`` streaming cap.
"""

from __future__ import annotations

import math
import time
import tracemalloc
import types

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import ReadModelFit
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.evidence.quality import sample_quality as sqc
from haplotype_reconstruction.science.evidence.quality import site_quality as sq
from haplotype_reconstruction.science.evidence.quality.parameters import SampleQualityParameters
from haplotype_reconstruction.science.evidence.read_model import calibrate as cal
from haplotype_reconstruction.science.evidence.read_model import fit as rm_fit
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from haplotype_reconstruction.science.evidence.read_sharing import ReadSharing
from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.relatedness import ancestry, pair_index, partition, rate, search
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.shared import observation, reads, symmetry
from haplotype_reconstruction.stages.assembly.join_records import JOIN_CODE_ROOTS
from haplotype_reconstruction.store.identity import dependency_closure
from tests.methods.relatedness import _builders as RB


def _make_sharing(edges, phi_bins, *, range_bp: int) -> ReadSharing:
    k = len(edges) - 1
    z = np.zeros(k, dtype=np.float64)
    return ReadSharing(
        edges=np.asarray(edges, dtype=np.int64),
        excess=np.asarray(phi_bins, dtype=np.float64),
        standard_error=np.full(k, np.inf),
        retained=np.ones(k, dtype=bool),
        phi_bins=np.asarray(phi_bins, dtype=np.float64),
        range_bp=int(range_bp),
        status="fitted",
        pairs=np.ones(k, dtype=np.int64),
        samples=10,
        sites=100,
        dispersion=1.0,
        excess_dispersion=0.0,
        pooled=z,
        pooled_se=np.full(k, np.inf),
        split=z,
        split_se=np.full(k, np.inf),
        split_share=z,
        split_determined=np.zeros(k, dtype=bool),
        pair_depth_ratio=z,
        intensity_scale=z,
        unseparated=z,
        clipped=z,
        depth_spread=0.0,
    )


# ---------------------------------------------------------------------------
# 1. science/evidence/
# ---------------------------------------------------------------------------


def test_l_chr_3_segments_parity_and_scaling():
    rng = np.random.default_rng(44601)
    n_samples = 20
    n_cells = 600
    d = rng.integers(8, 25, size=n_cells).astype(np.float64)
    k = rng.binomial(d.astype(np.int64), rng.choice([0.1, 0.5], size=n_cells)).astype(np.float64)
    k = np.maximum(k, 1.0)
    het = np.full(n_cells, 0.5, dtype=np.float64)
    pos = np.sort(rng.integers(0, 50_000, size=n_cells, dtype=np.int64))
    sample = rng.integers(0, n_samples, size=n_cells, dtype=np.int32)
    partner = rng.integers(-1, n_samples, size=n_cells, dtype=np.int32)
    pk = rng.integers(0, 5, size=n_cells, dtype=np.int64)
    pd = pk + rng.integers(1, 10, size=n_cells, dtype=np.int64)
    flagged = np.zeros(n_samples, dtype=bool)
    flagged[[2, 7]] = True
    cfg = SampleQualityParameters(segment_gap_bp=10_000, segment_minimum_events=2)
    cells = (k, d, het, pos, sample, partner, pk, pd)

    got = sqc._segments(n_samples, cells, flagged, cfg, reach_bp=200)

    # Brute-force reference matching pre-fix full-array np.flatnonzero.
    hetlike = np.flatnonzero(sqc._low_log_ratio(k, d, het) <= 0)
    hetlike = hetlike[np.lexsort((pos[hetlike], partner[hetlike], sample[hetlike]))]
    pair = sample[hetlike].astype(np.int64) * (n_samples + 1) + partner[hetlike].astype(np.int64) + 1
    weight = sqc._event_weights(pair, pos[hetlike], 200)
    region = np.ones(len(hetlike), bool)
    region[1:] = (pair[1:] != pair[:-1]) | (np.diff(pos[hetlike]) >= cfg.segment_gap_bp)
    bounds = np.flatnonzero(np.r_[region, True])
    ref = []
    for start, stop in zip(bounds[:-1], bounds[1:], strict=False):
        events = float(weight[start:stop].sum())
        s, p = int(sample[hetlike[start]]), int(partner[hetlike[start]])
        if events < cfg.segment_minimum_events or flagged[s]:
            continue
        fp, lp = pos[hetlike[start]], pos[hetlike[stop - 1]]
        members = np.flatnonzero((sample == s) & (partner == p) & (pos >= fp) & (pos <= lp))
        pf = float(pk[members].sum() / pd[members].sum()) if p >= 0 else None
        ref.append((s, p, int(fp), int(lp), events, len(members), float(k[members].sum() / d[members].sum()), pf))

    assert len(got) == len(ref)
    for g_seg, r_seg in zip(got, ref, strict=True):
        assert (g_seg.sample, g_seg.partner, g_seg.start, g_seg.end, g_seg.cells) == (
            r_seg[0], r_seg[1], r_seg[2], r_seg[3], r_seg[5]
        )
        # rtol=1e-9, atol=1e-10: well above summation-order float drift, far below report precision.
        assert_allclose(g_seg.events, r_seg[4], rtol=1e-9, atol=1e-10)
        assert_allclose(g_seg.minor_read_fraction, r_seg[6], rtol=1e-9, atol=1e-10)
        if r_seg[7] is None:
            assert g_seg.partner_minor_read_fraction is None
        else:
            assert_allclose(g_seg.partner_minor_read_fraction, r_seg[7], rtol=1e-9, atol=1e-10)

    # Empty input.
    empty = tuple(a[:0] for a in cells)
    assert sqc._segments(n_samples, empty, flagged, cfg, reach_bp=200) == ()

    # Scaling: 40k cells, ~4k emitted segments.
    m = 40_000
    s_big = np.repeat(np.arange(100, dtype=np.int64), m // 100)
    p_big = np.tile(np.arange(m // 100, dtype=np.int64), 100)
    k_big = np.full(m, 5.0)
    d_big = np.full(m, 10.0)
    # 10 cells per segment, gap 1_000_000 between segments.
    pos_big = (p_big // 10) * 1_000_000 + (p_big % 10) * 10
    cells_big = (k_big, d_big, np.full(m, 0.5), pos_big, s_big, np.full(m, -1, np.int64), np.zeros(m, np.int64), np.ones(m, np.int64))
    t0 = time.perf_counter()
    segs = sqc._segments(100, cells_big, np.zeros(100, bool), SampleQualityParameters(segment_gap_bp=10_000, segment_minimum_events=1), reach_bp=1)
    assert len(segs) == 4_000
    assert time.perf_counter() - t0 < 5.0


def test_l_chr_4_collector_reduce_geometric_doubling(monkeypatch):
    monkeypatch.setattr(sqc, "_REDUCE_ENTRIES", 16)
    sh = _make_sharing([0, 10], [0.0], range_bp=10)
    col = sqc._Collector(8, 0.01, 0.01, 0.5, sh, np.zeros(0, np.int64))
    reduce_calls = 0
    orig_reduce = col._reduce

    def counting_reduce():
        nonlocal reduce_calls
        reduce_calls += 1
        return orig_reduce()

    monkeypatch.setattr(col, "_reduce", counting_reduce)
    n_flushes = 120
    all_codes = []
    for i in range(n_flushes):
        # 20 distinct new codes per flush so U_total grows to ~2,400 >> 16.
        sample = np.full(20, i % 8, dtype=np.int64)
        pos = np.full(20, i * 100, dtype=np.int64)
        ori = np.zeros(20, dtype=np.int64)
        d = np.arange(i * 20 + 1, i * 20 + 21, dtype=np.int64)
        k = np.zeros(20, dtype=np.int64)
        col._weigh(sample, pos, ori, d, k, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
        all_codes.append((((sample * col.regions + 0) * 2 + ori) * sqc._CODE + d) * sqc._CODE + k)
    assert col.pending_entries <= max(16, len(col.codes[0]))
    # Geometric doubling fires O(log(2400 / 16)) <= 12 times instead of ~120 times.
    assert reduce_calls < 20
    hist, _, _ = col.finish()
    s, r, o, d, k, w = hist
    got_codes = (((s * col.regions + r) * 2 + o) * sqc._CODE + d) * sqc._CODE + k
    ref_codes, ref_cnt = np.unique(np.concatenate(all_codes), return_counts=True)
    assert_array_equal(got_codes, ref_codes)
    assert_allclose(w, ref_cnt.astype(np.float64), rtol=1e-9, atol=1e-10)


def test_l_chr_7_collector_add_monotonic_cursor(monkeypatch):
    sh = _make_sharing([0, 50, 500, 10_000], [0.5, 0.2, 0.05], range_bp=10_000)
    rng = np.random.default_rng(44603)
    n_sites, n_samples = 400, 5
    pos = np.cumsum(rng.integers(5, 80, size=n_sites, dtype=np.int64))
    dep = rng.poisson(4, size=(n_sites, n_samples)).astype(np.int64)
    dep[20:28, :] = 0  # produce empty chunk
    alt = rng.binomial(dep, 0.03).astype(np.int64)

    c_single = sqc._Collector(n_samples, 0.01, 0.01, 0.5, sh, np.array([pos[n_sites // 2]]))
    c_single.add(alt, dep, pos)
    h_single, _, _ = c_single.finish()

    c_chunked = sqc._Collector(n_samples, 0.01, 0.01, 0.5, sh, np.array([pos[n_sites // 2]]))
    search_calls = 0
    orig_ss = np.searchsorted

    def wrapped_ss(*a, **kw):
        nonlocal search_calls
        search_calls += 1
        return orig_ss(*a, **kw)

    monkeypatch.setattr(sqc.np, "searchsorted", wrapped_ss)
    n_chunks = 0
    for lo in range(0, n_sites, 2):
        if lo == 100:
            c_chunked.reach = 20_000  # also exercise mid-stream reach increase (cursor reset)
        elif lo == 140:
            c_chunked.reach = 10_000
        c_chunked.add(alt[lo : lo + 2], dep[lo : lo + 2], pos[lo : lo + 2])
        n_chunks += 1
    # Linear in n_chunks (plus a handful inside _weigh), nowhere near O(n_chunks^2).
    assert search_calls < n_chunks + 30
    monkeypatch.undo()
    h_chunked, _, _ = c_chunked.finish()
    for a, b in zip(h_chunked[:-1], h_single[:-1], strict=True):
        assert_array_equal(a, b)
    assert_allclose(h_chunked[-1], h_single[-1], rtol=1e-9, atol=1e-10)


def test_l_chr_10_calibrate_select_parity_and_scaling():
    cfg = ReadModelParameters()
    rng = np.random.default_rng(44604)
    for b_cnt in (1, 2, 15, 80):
        blocks = rng.normal(0.0, 2.0, size=(b_cnt, 3))
        if b_cnt == 2:
            blocks[:, 0] = 0.0
            blocks[:, 1] = [1.0, 1e-17]  # cancellation near zero: LOO(0) = 1e-17 > 0
            blocks[:, 2] = [1.0, -1.0]
        elif b_cnt == 80:
            blocks[:, 0] = 0.0
            # > 64 near-zero LOO entries (exercises prefix/suffix path).
            blocks[:, 1] = np.zeros(80)
            blocks[0, 1] = 1e12
            blocks[1, 1] = -1e12
            blocks[2:, 2] = 0.0
            blocks[0, 2] = np.nan
        exp = np.ones(b_cnt, dtype=np.int64)
        _, steps = cal.select(blocks, ["m0", "m1", "m2"], cfg, exp)
        cur = 0
        s_idx = 0
        totals = blocks.sum(axis=0)
        for nxt in (1, 2):
            if not np.isfinite(totals[nxt]):
                continue
            gains = blocks[:, nxt] - blocks[:, cur]
            _, _, _, acc = cal._step(gains, cfg)
            ref_flips = sum(cal._step(np.delete(gains, b), cfg)[3] != acc for b in range(len(gains)))
            assert steps[s_idx]["leave_one_out_flips"] == ref_flips
            if acc:
                cur = nxt
            s_idx += 1

    # Scaling on 50k stretches.
    big = rng.normal(0.01, 1.0, size=(50_000, 2))
    t0 = time.perf_counter()
    _, steps = cal.select(big, ["m0", "m1"], cfg)
    assert len(steps) == 1
    assert time.perf_counter() - t0 < 2.0


def test_l_chr_11_detection_limits_merge_pi_and_node_cap():
    off = np.array([0, 2], dtype=np.int64)
    ori = np.array([0, 0], dtype=np.int64)
    dep = np.array([6.0, 6.0], dtype=np.float64)
    lab = np.array([0, 0], dtype=np.int64)
    err = np.array([0.01], dtype=np.float64)
    bal = np.array([[0.5, 0.0]], dtype=np.float64)
    mix = np.array([[0.99, 0.01]], dtype=np.float64)

    # 8 regions sharing only 2 distinct pi values vs pre-merged 2 regions.
    pis = np.array([0.0, 0.08, 0.0, 0.08, 0.0, 0.08, 0.0, 0.08], dtype=np.float64)
    rs8 = np.arange(0, 17, 2, dtype=np.int64)[None, :]
    po8 = np.array([0, 16], dtype=np.int64)
    pb8 = np.tile(np.array([0, 1], dtype=np.int64), 8)
    pw8 = np.tile(np.array([5.0, 0.5], dtype=np.float64), 8)
    lim8, cap8 = sqc._detection_limits(off, ori, dep, lab, rs8, po8, pb8, pw8, err, bal, mix, pis[None, :], 0.01, 0.25, 0.15, 8.0)

    rs2 = np.array([[0, 2, 4]], dtype=np.int64)
    po2 = np.array([0, 4], dtype=np.int64)
    pb2 = np.array([0, 1, 0, 1], dtype=np.int64)
    pw2 = np.array([20.0, 2.0, 20.0, 2.0], dtype=np.float64)
    lim2, cap2 = sqc._detection_limits(off, ori, dep, lab, rs2, po2, pb2, pw2, err, bal, mix, np.array([[0.0, 0.08]]), 0.01, 0.25, 0.15, 8.0)
    assert_array_equal(cap8, cap2)
    assert_allclose(lim8, lim2, rtol=1e-9, atol=1e-10)

    # Exact crossing below node cap.
    d = 10.0
    rows = []
    for k_i in range(11):
        kf = float(k_i)
        lc = math.lgamma(d + 1.0) - math.lgamma(kf + 1.0) - math.lgamma(d - kf + 1.0)
        mp = 1.0 if k_i in (0, 10) else math.exp(lc + kf * math.log(kf / d) + (d - kf) * math.log(1.0 - kf / d))
        lo_null = lc + kf * math.log(0.01) + (d - kf) * math.log(0.99)
        rows.append([d, kf, lc, mp, math.exp(lo_null), 0.0, lo_null, 1.0, 20.0])
    law_cross = np.asarray(rows, dtype=np.float64)
    amp, capped = sqc._detection_amplitude(law_cross, 1.0, 0.02, 0.30, 10.0)
    assert not capped and 0.02 < amp < 0.30

    # Wide interval (0.05, 0.95) with exact KL strictly below target everywhere, forcing
    # branch-and-bound exploration on the loose convex interval bound -> returns (ceiling, True).
    rows2 = [[2.0, float(k_i), 0.0, 1.0, 0.25, 0.25, math.log(0.5), 0.5, 1.0] for k_i in (0, 2)]
    law_plat = np.asarray(rows2, dtype=np.float64)
    exact_max = max(sqc._asimov_bound(law_plat, 1.0, a, a) for a in np.linspace(0.05, 0.95, 2001))
    assert np.isfinite(exact_max) and sqc._asimov_bound(law_plat, 1.0, 0.05, 0.95) > exact_max
    t0 = time.perf_counter()
    amp_c, cap_c = sqc._detection_amplitude(law_plat, 1.0, 0.05, 0.95, exact_max * 1.0001)
    assert cap_c is True and amp_c == 0.95  # exact ceiling returned when capped
    assert time.perf_counter() - t0 < 2.0


def test_n2_4_and_r6_site_quality_over_depth_and_sparse_peak_core(monkeypatch):
    rng = np.random.default_rng(44605)
    # N2-4: mixed d <= 256, duplicate d > 256, single d > 256, and sample-order permutation invariance.
    depths = np.array([0, 10, 256, 300, 300, 500, 260, 300, 420], dtype=np.int32)
    n_s = len(depths)
    alt = rng.binomial(depths, 0.25).astype(np.int32)
    ref = depths - alt
    cnt = np.ascontiguousarray(np.stack([ref, alt], axis=-1)[:, None, :], dtype=np.int32)
    # Second site with a single d > 256 sample.
    cnt2 = cnt.copy()
    cnt2[:, 0, :] = 0
    cnt2[4, 0, :] = [180, 120]
    counts = np.concatenate([cnt, cnt2], axis=1)
    res_fwd = sq._genotype_expectations_counts(counts, np.arange(n_s, dtype=np.int64), 0.01, 0.5, 25, compute_leakage=True)
    perm = rng.permutation(n_s).astype(np.int64)
    res_perm = sq._genotype_expectations_counts(counts, perm, 0.01, 0.5, 25, compute_leakage=True)
    for idx in (0, 1, 2, 3, 4, 6, 7):
        assert_allclose(res_perm[idx], res_fwd[idx], rtol=1e-9, atol=1e-10)
    # Exact leakage reference from fitted frequencies on site 0.
    f0, f1, f2 = res_fwd[0][0]
    eps, h = 0.01, 0.5
    lam_ref = 0.0
    for d_v in depths[depths > 0].tolist():
        het = 0.0
        w0 = wd = 0.0
        lgd = math.lgamma(d_v + 1.0)
        for a_i in range(d_v + 1):
            l0 = math.log(f0) + a_i * math.log(eps) + (d_v - a_i) * math.log(1 - eps)
            l1 = math.log(f1) + a_i * math.log(h) + (d_v - a_i) * math.log(1 - h)
            l2 = math.log(f2) + a_i * math.log(1 - eps) + (d_v - a_i) * math.log(eps)
            m = max(l0, l1, l2)
            e0, e1, e2 = math.exp(l0 - m), math.exp(l1 - m), math.exp(l2 - m)
            w = (e0 * a_i + e2 * (d_v - a_i)) / (e0 + e1 + e2)
            pr = math.exp(lgd - math.lgamma(a_i + 1.0) - math.lgamma(d_v - a_i + 1.0) + a_i * math.log(h) + (d_v - a_i) * math.log(1 - h))
            het += pr * w
            if a_i == 0:
                w0 = w
            if a_i == d_v:
                wd = w
        lam_ref += f1 * het + f0 * w0 + f2 * wd
    assert_allclose(res_fwd[6][0], lam_ref, rtol=1e-9, atol=1e-10)

    # R-6: sparse _peak_core matches dense exactly across smooth/reverse and avoids OOM at 1e9.
    x = np.concatenate([
        np.repeat([10.0, 11.0, 12.0, 13.0, 14.0], [50, 150, 400, 120, 30]),
        np.full(50, 500.0),
        np.full(5, 2000.0),
    ])
    for sm in (1, 4, 5):
        for rev in (False, True):
            monkeypatch.setattr(sq, "_WALK_MAXIMUM_BINS", 100_000)
            c_dense = sq._peak_core(x, sm, integer=True, reverse=rev)
            b_dense = sq._bounds(c_dense, 0.5)
            monkeypatch.setattr(sq, "_WALK_MAXIMUM_BINS", 10)
            c_sparse = sq._peak_core(x, sm, integer=True, reverse=rev)
            b_sparse = sq._bounds(c_sparse, 0.5)
            assert c_sparse["bins"] == c_dense["bins"]
            assert c_sparse["tied_mode"] == c_dense["tied_mode"]
            for key in ("mode", "sd_left", "sd_right", "peak_density", "core_weight", "width"):
                assert_allclose(c_sparse[key], c_dense[key], rtol=1e-9, atol=1e-10)
            assert_allclose(b_sparse, b_dense, rtol=1e-9, atol=1e-10)
    monkeypatch.undo()
    x_big = np.concatenate([np.full(990, 10.0), np.full(10, 1e9)])
    c_big = sq._peak_core(x_big, 5, integer=True)
    assert c_big["bins"] > 10**8 and len(c_big["centres"]) < 100
    assert_allclose(c_big["mode"], 10.0, rtol=1e-9, atol=1e-10)


def test_n2_6_read_model_fit_sample_avoids_local_copy(monkeypatch):
    n = 12
    shared = ReadModelFit(
        name="binomial",
        error_logit=np.full(n, -4.5, dtype=np.float64),
        balance_logit=np.zeros(n, dtype=np.float64),
        log_concentration=None,
        mixing=np.zeros((n, 2), dtype=np.float64),
        success=True,
        details=None,  # type: ignore[arg-type]
    )
    depth = np.array([1, 1, 2, 2, 2], dtype=np.int64)
    alt = np.array([0, 1, 0, 1, 2], dtype=np.int64)
    hist = np.zeros((n, len(depth)), dtype=np.float64)
    hist[0] = [40.0, 2.0, 30.0, 25.0, 30.0]
    hist[1:] = 0.0  # exercise empty-histogram branch too

    calls = 0
    orig_local = ReadModelFit.local

    def spy_local(self):
        nonlocal calls
        calls += 1
        return orig_local(self)

    monkeypatch.setattr(ReadModelFit, "local", spy_local)
    for i in range(n):
        vec, var, ok, _ = rm_fit._fit_sample((i, hist[i]), depth, alt, shared)
        assert ok and vec.shape == (4,) and var.shape == (2,)
        assert vec.flags.writeable
    assert calls == 0


# ---------------------------------------------------------------------------
# 2. science/relatedness/
# ---------------------------------------------------------------------------


def test_n3_1_and_n3_4_partition_slots_version_and_targets(monkeypatch):
    rng = np.random.default_rng(44606)
    ped = [None, None, (0, 1), (0, 1), (0, 1), None, (2, 5), (2, 5), None, (6, 8)]
    _, gl, obs, p = RB.simulate(ped, 120, rng, error=0.02, missing=0.05)
    C, logpi, logpost = RB.terms(gl, obs, p)
    part = partition._Partition(C, logpi, logpost)
    part.singletons()
    f_mid = int(part.of[2])
    part.move(0, f_mid)
    part.move(3, f_mid)
    part.move(4, f_mid)
    f_kid = int(part.of[6])
    part.move(7, f_kid)
    f_gk = int(part.of[9])
    part.slots[f_kid] = (2, 5)
    part.touch(f_kid)
    part.slots[f_gk] = (6, 8)
    part.touch(f_gk)

    v0 = part.slots_version
    _ = part._children_map()
    eq_calls = 0
    orig_eq = np.array_equal

    def spy_eq(*a, **kw):
        nonlocal eq_calls
        eq_calls += 1
        return orig_eq(*a, **kw)

    monkeypatch.setattr(partition.np, "array_equal", spy_eq)
    for _ in range(20):
        part._children_map()
    assert eq_calls == 0
    # Moving a sample without changing slots does not bump slots_version.
    part.move(7, int(part.of[8]))
    assert part.slots_version == v0
    # Changing slots + touch bumps slots_version.
    part.slots[f_gk] = (7, 8)
    part.touch(f_gk)
    assert part.slots_version == v0 + 1
    monkeypatch.undo()

    # blocked_for_any matches union of blocked_for, and _offer_gain keeps placement acyclic.
    seeds = part.members[f_mid]
    expected_blocked = set().union(*(part.blocked_for(m) for m in seeds))
    assert part.blocked_for_any(seeds) == expected_blocked
    offer = search._offer_gain(part, f_mid, 0, 0, True)
    assert offer is not None and offer[1] not in expected_blocked and offer[1] != f_mid

    # N3-4 targets parity across exclude container types and out-of-range ids.
    for excl in ((), [f_kid, -1, 999], {f_kid, f_gk}, np.array([f_gk], dtype=np.int64)):
        got = part.targets(0, exclude=excl)
        live = part.live()
        keep = live != part.of[0]
        for g in excl:
            keep &= live != g
        keep &= (part.slots[live] != 0).all(axis=1)
        blk = part.blocked_for(0)
        if blk:
            keep &= ~np.isin(live, np.fromiter(blk, dtype=np.int64, count=len(blk)))
        assert_array_equal(got, live[keep])


def _ref_moves(part: partition._Partition) -> int:
    N = part.N
    everyone = part.everyone
    changed = 0
    for _ in range(N):
        live = part.live()
        part.sync_estimates(live)
        part.sync_leave(everyone)
        leave = part.leave
        estimate = part.estimate[live].T.copy()
        excluded = part.of[:, None] == live[None, :]
        for j, g in enumerate(live):
            if (part.slots[g] >= 0).any():
                excluded[list(part.blocked(g)), j] = True
        estimate[excluded] = -np.inf
        finite = estimate[np.isfinite(estimate)]
        error = part.screen_error(
            2 * np.abs(part.ll[live]).max() + np.abs(part.solo).max() + (np.abs(finite).max() if len(finite) else 0.0)
        )
        low = np.maximum(part.solo, (estimate - error).max(axis=1))
        upper = leave + np.maximum(part.solo, (estimate + error).max(axis=1))
        lower = leave + low - part.parameters.gain_tolerance
        candidates = np.flatnonzero(
            (upper >= lower.max() - part.parameters.gain_tolerance) & (upper > part.parameters.gain_tolerance)
        )
        if not len(candidates):
            break
        rows, cols = np.nonzero(
            estimate[candidates] + error >= (low[candidates] - part.parameters.gain_tolerance)[:, None]
        )
        part.sync_pairs(live[cols], candidates[rows])
        gains = np.full((len(candidates), len(live)), -np.inf)
        gains[rows, cols] = part.join[live[cols], candidates[rows]]
        family_keys = [part.key(g) for g in live]
        key_rank = {key: i for i, key in enumerate(sorted(set(family_keys)))}
        keys = np.asarray([key_rank[key] for key in family_keys], dtype=np.int64)
        solo = part.solo[candidates]
        best = np.maximum(gains.max(axis=1, initial=-np.inf), solo)
        prefer_alone = solo >= best - part.parameters.gain_tolerance
        tied = gains >= (best - part.parameters.gain_tolerance)[:, None]
        pick = np.where(tied, keys[None, :], -1).argmax(axis=1)
        target = np.where(prefer_alone, -1, live[pick])
        gain = leave[candidates] + np.where(target >= 0, gains[np.arange(len(candidates)), pick], solo)
        eligible = np.where(gain > part.parameters.gain_tolerance, gain, -np.inf)
        if not np.isfinite(eligible).any():
            break
        j = search._top(eligible, part.evidence_rank[candidates], part.parameters.gain_tolerance)
        c, g = int(candidates[j]), int(target[j])
        if g < 0:
            fresh = part.leave_gain(c) + part.solo[c]
        else:
            u, v = part.slots[g]
            fresh = part.leave_gain(c) + search.family_loglik_parallel(
                part.S[g], part.C[c], 1.0, part.law(u), part.law(v), 0, part.M
            ) - part.ll[g]
        if not fresh > part.parameters.gain_tolerance or (g >= 0 and c in part.blocked(g)):
            continue
        part.move(c, g)
        changed += 1
    return changed


def test_n3_2_moves_heap_parity_and_parent_reblock():
    ped = [None] * 4 + [(0, 1)] * 5 + [(2, 3)] * 5 + [(4, 9)] * 4
    for seed in (11, 22, 33):
        rng = np.random.default_rng(44610 + seed)
        _, gl, obs, p = RB.simulate(ped, 200, rng, error=0.02, missing=0.1)
        C, logpi, logpost = RB.terms(gl, obs, p)
        pr = partition._Partition(C.copy(), logpi.copy(), logpost.copy())
        pn = partition._Partition(C.copy(), logpi.copy(), logpost.copy())
        perm = rng.permutation(len(ped))
        for chunk in np.array_split(perm, 5):
            pr.new_family([int(x) for x in chunk])
            pn.new_family([int(x) for x in chunk])
        for obj in (pr, pn):
            fk = int(obj.of[14])
            if 4 not in obj.members[fk]:
                obj.slots[fk] = (4, -1)
                obj.ll[fk] = obj.score(fk)
                obj.touch(fk)
            fm = int(obj.of[4])
            if 0 not in obj.members[fm] and 0 not in obj.descendants_of(obj.members[fm]):
                obj.slots[fm] = (0, -1)
                obj.ll[fm] = obj.score(fm)
                obj.touch(fm)
        assert search._moves(pn) == _ref_moves(pr)
        assert [sorted(pn.members[f]) for f in pn.live()] == [sorted(pr.members[f]) for f in pr.live()]
        assert_array_equal(pn.slots[pn.live()], pr.slots[pr.live()])


def test_n3_3_rate_exclude_inconsistent_nonfinite_parity_and_scaling():
    rng = np.random.default_rng(44607)
    for seed in range(6):
        fams = []
        for k in range(10):
            tab = rng.normal(-10.0, 2.0, size=(2, 3, 4, 5))
            if k in (0, 1):
                tab[0, 0, 0, 0] = -np.inf
            if seed % 2 == 0 and k == 2:
                tab[0, 0, 0, 0] = np.inf
            if seed % 3 == 0 and k == 3:
                tab[0, 1, 1, 1] = np.nan
            if k == 4:
                tab[:, 2, 3, 4] += 40.0
            if seed == 5 and k == 5:
                tab = fams[4].table.copy()
            fams.append(types.SimpleNamespace(family=k, table=tab))
        # Naive reference.
        keep = {item.family: item for item in fams}
        ref_drop = {}
        with np.errstate(invalid="ignore"):
            while len(keep) >= 3:
                rk = sorted(keep)
                xf = np.stack([keep[k].table for k in rk])
                order = rate._canonical_family_order(xf)
                keys = [rk[int(i)] for i in order]
                x = xf[order].sum(axis=1)
                tot = x.sum(0)
                af = bool(np.isfinite(tot).all())
                lrs = np.empty(len(keys))
                for i in range(len(keys)):
                    loo = (tot - x[i]) if af else np.delete(x, i, axis=0).sum(axis=0)
                    lrs[i] = float(x[i].max() - x[i][np.unravel_index(int(np.argmax(loo)), loo.shape)])
                valid = ~np.isnan(lrs)
                if not np.any(valid):
                    break
                best = float(np.max(lrs[valid]))
                if not (best > 5.0):
                    break
                cut = best if math.isinf(best) else best - 1e-9
                pick = int(np.flatnonzero(valid & (lrs >= cut))[0])
                w = keys[pick]
                ref_drop[w] = float(lrs[pick])
                del keep[w]
            got_keep, got_drop = rate._exclude_inconsistent(fams, 5.0)
        assert [x.family for x in got_keep] == sorted(keep)
        assert set(got_drop) == set(ref_drop)
        for k in ref_drop:
            assert_allclose(got_drop[k], ref_drop[k], rtol=1e-9, atol=1e-10)

    # Scaling with -inf entries across 150 families (G_r = 256).
    big_fams = []
    for k in range(150):
        tab = rng.normal(-20.0, 1.0, size=(1, 4, 4, 16))
        tab[0, 0, 0, 0] = -np.inf
        if k < 40:
            tab[0, 3, 3, 15] += 100.0
        else:
            tab[0, 1, 1, 1] += 50.0  # 110 * 50 > 40 * 100 so (1,1,1) anchors pooled LOO max
        big_fams.append(types.SimpleNamespace(family=k, table=tab))
    t0 = time.perf_counter()
    kept_b, drop_b = rate._exclude_inconsistent(big_fams, 10.0)
    assert len(drop_b) == 40 and len(kept_b) == 110
    assert time.perf_counter() - t0 < 5.0


def test_n3_5_agglomerate_loop_parity_and_hub_scaling():
    class _DummyPart:
        def __init__(self, n: int, ranks: np.ndarray, tol: float):
            self.N = n
            self.parameters = types.SimpleNamespace(gain_tolerance=tol)
            self.threads = 1
            self.members = [[i] for i in range(n)]
            self.ranks = ranks
            self.merges: list[tuple[int, int]] = []

        def live(self):
            return [i for i in range(self.N) if self.members[i]]

        def key(self, f: int):
            return (tuple(sorted((int(self.ranks[c]) for c in self.members[f]), reverse=True)), (-1, -1))

        def pair_key(self, f: int, g: int):
            return tuple(sorted((self.key(f), self.key(g)), reverse=True))

        def merge(self, f: int, g: int, _parents):
            self.merges.append((f, g))
            self.members[f] = self.members[f] + self.members[g]
            self.members[g] = []

    def ref_loop(part, gain, upd):
        tol = part.parameters.gain_tolerance
        rowmax = np.asarray([gain.maximum(f) for f in range(part.N)], dtype=np.float64)
        while True:
            maximum = float(rowmax.max(initial=-np.inf))
            if maximum <= tol:
                break
            bound = maximum - tol
            tied = []
            for r in np.flatnonzero(rowmax >= bound):
                row = gain.row(r)
                tied.extend((int(r), int(r + 1 + c)) for c in np.flatnonzero((row > tol) & (row >= bound)))
            f, g = tied[0] if len(tied) == 1 else max(tied, key=lambda pair: part.pair_key(*pair))
            part.merge(f, g, np.array([-1, -1]))
            prev = np.arange(g, dtype=np.int64)
            col = gain.get(prev, g)
            gain.row(g)[:] = -np.inf
            gain.put(prev, g, -np.inf)
            recount = set(prev[(col == rowmax[:g]) & (col > -np.inf)].tolist()) | {f, g}
            others = np.asarray([h for h in part.live() if h != f], dtype=np.int64)
            if not len(others):
                break
            below = others[others < f]
            before = gain.get(below, f)
            low, high = np.minimum(others, f), np.maximum(others, f)
            upd(f, others, low, high)
            after = gain.get(below, f)
            rise = after > rowmax[below]
            rowmax[below[rise]] = after[rise]
            recount |= set(below[(before == rowmax[below]) & (after < before) & (before > -np.inf)].tolist())
            for ri in recount:
                rowmax[ri] = gain.maximum(ri)

    rng = np.random.default_rng(44608)
    for mode in ("random", "all_tied", "near_tied", "oscillating", "clones", "hub_high", "zero_tol"):
        n = 32
        ranks = np.zeros(n, dtype=np.int64) if mode == "clones" else rng.integers(0, 12, size=n)
        tol = 0.0 if mode == "zero_tol" else 1e-6
        gr, gn = search._PairGains(n), search._PairGains(n)
        if mode in ("all_tied", "clones"):
            vals = np.full(len(gr.values), 4.0)
        elif mode == "near_tied":
            vals = 4.0 + rng.uniform(-2e-6, 2e-6, size=len(gr.values))
        elif mode == "hub_high":
            vals = rng.uniform(0.1, 1.0, size=len(gr.values))
            for r in range(n - 1):
                vals[gr.offset[r] + (n - 1) - r - 1] = 10.0 + r * 0.01
        else:
            vals = rng.uniform(-1.0, 5.0, size=len(gr.values))
        gr.values[:] = vals
        gn.values[:] = vals
        pr, pn = _DummyPart(n, ranks, tol), _DummyPart(n, ranks, tol)

        def make_upd(g_obj):
            step = [0]

            def upd(_f, others, low, high):
                s = step[0]
                step[0] += 1
                if mode == "oscillating":
                    nv = np.full(len(others), 15.0 if s % 2 == 0 else 3.9999995)
                elif mode == "all_tied":
                    nv = np.full(len(others), 4.0)
                else:
                    nv = np.random.default_rng(500 + s).uniform(-1.0, 5.0, size=len(others))
                g_obj.put(low, high, nv)

            return upd

        ref_loop(pr, gr, make_upd(gr))
        search._agglomerate_loop(pn, gn, make_upd(gn))
        assert pn.merges == pr.merges, mode

    # Adversarial high-index hub scaling at N = 250.
    n_big = 250
    gb = search._PairGains(n_big)
    gb.values[:] = rng.uniform(0.01, 0.5, size=len(gb.values))
    for r in range(n_big - 1):
        gb.values[gb.offset[r] + (n_big - 1) - r - 1] = 5.0
    pb = _DummyPart(n_big, np.arange(n_big, dtype=np.int64), 1e-6)
    t0 = time.perf_counter()
    search._agglomerate_loop(pb, gb, lambda f, o, lo, hi: gb.put(lo, hi, np.full(len(o), -np.inf)))
    assert len(pb.merges) == n_big // 2  # merged pairs get -inf, yielding 125 disjoint pairs
    assert time.perf_counter() - t0 < 3.0


def test_n3_6_ancestry_spectral_starts_eigsh_parity_and_invariance(monkeypatch):
    rng = np.random.default_rng(44609)
    n, m = 90, 250
    z_lat = np.concatenate([np.full(45, 0.1), np.full(30, 0.5), np.full(15, 0.9)])
    fa = rng.uniform(0.05, 0.25, m)
    fb = rng.uniform(0.75, 0.95, m)
    p = z_lat[:, None] * fb[None, :] + (1.0 - z_lat[:, None]) * fa[None, :]
    g = np.clip(np.stack([(1 - p) ** 2, 2 * p * (1 - p), p ** 2], axis=-1) + rng.uniform(0.01, 0.04, (n, m, 3)), 1e-6, 1.0)
    obs = rng.random((n, m)) > 0.1
    obs[-1, :] = False
    w = obs.astype(np.float64)
    calls = np.maximum(w.sum(axis=1), 1.0)
    unobs = w.sum(axis=1) <= 0.0

    # Ensure eigsh path runs without calling dense np.linalg.eigh.
    eigh_calls = 0
    orig_eigh = np.linalg.eigh

    def spy_eigh(*a, **kw):
        nonlocal eigh_calls
        eigh_calls += 1
        return orig_eigh(*a, **kw)

    monkeypatch.setattr(ancestry.np.linalg, "eigh", spy_eigh)
    inits, _ = ancestry._spectral_starts(g, obs, w, calls, unobs, 5)
    assert eigh_calls == 0

    perm = rng.permutation(n)
    inits_perm, _ = ancestry._spectral_starts(g[perm], obs[perm], w[perm], calls[perm], unobs[perm], 5)
    flip = rng.random(m) < 0.5
    g_sw = g.copy()
    g_sw[:, flip] = g_sw[:, flip, ::-1]
    inits_sw, _ = ancestry._spectral_starts(g_sw, obs, w, calls, unobs, 5)
    for k in range(5):
        # Iterative eigsh tolerance is 1e-10; compare spectral coordinates at rtol=1e-6, atol=1e-7.
        assert_allclose(inits_perm[k], inits[k][perm], rtol=1e-6, atol=1e-7)
        assert_allclose(inits_sw[k], inits[k], rtol=1e-6, atol=1e-7)
    monkeypatch.undo()

    # Compare leading eigenvector start against dense eigh reference.
    post = g / g.sum(axis=2, keepdims=True)
    d = post[..., 1] + 2.0 * post[..., 2]
    het = np.where(unobs, 0.0, (w * post[..., 1]).sum(axis=1) / calls)
    so = w.sum(axis=0)
    sm = np.where(so > 0, (w * d).sum(axis=0) / np.maximum(so, 1.0), 1.0)
    c = np.where(obs, d - sm[None, :], 0.0)
    gram = (c @ c.T) / float(m)
    _, evecs = orig_eigh(0.5 * (gram + gram.T))
    u1 = ancestry._canonical_sign(evecs[:, -1], het, ~unobs)
    z0_ref = ancestry._hwe_shares(ancestry._unit_coord(u1, ~unobs))
    z0_ref[unobs] = 1.0 / 3.0
    assert_allclose(inits[0], z0_ref, rtol=1e-6, atol=1e-7)

    # Degenerate 50/50 exact-symmetric and all-unobserved inputs stay finite.
    g_sym = np.zeros((70, 80, 3))
    g_sym[:35, :, 0] = 1.0
    g_sym[35:, :, 2] = 1.0
    g_sym[:, :40] = g_sym[:, :40, ::-1]
    in_s, _ = ancestry._spectral_starts(g_sym, np.ones((70, 80), bool), np.ones((70, 80)), np.full(70, 80.0), np.zeros(70, bool), 2)
    assert np.all(np.isfinite(in_s[0]))
    in_z, _ = ancestry._spectral_starts(np.ones((70, 10, 3)) / 3.0, np.zeros((70, 10), bool), np.zeros((70, 10)), np.ones(70), np.ones(70, bool), 2)
    assert_allclose(in_z[0], 1.0 / 3.0, rtol=1e-9, atol=1e-10)


def test_n3_9_pair_indices_o1_seek():
    for n in (0, 1, 2, 3, 7, 19):
        total = n * (n - 1) // 2
        iu, iv = np.triu_indices(n, k=1)
        ref = np.stack([iu, iv], axis=1).astype(np.int64).reshape(-1, 2)
        for lo in range(0, total + 1, max(1, total // 7)):
            for hi in (lo, min(total, lo + 5), total):
                assert_array_equal(pair_index.pair_indices(n, lo, hi), ref[lo:hi])
    # Far offset at n = 100_000 (last 3 pairs).
    n_big = 100_000
    tot = n_big * (n_big - 1) // 2
    tail = pair_index.pair_indices(n_big, tot - 3, tot)
    assert_array_equal(tail, np.array([[99_997, 99_998], [99_997, 99_999], [99_998, 99_999]], dtype=np.int64))


def test_source_shares_t_anc_guard():
    assert len(FamilyParameters(source_shares=(0.0, 0.25, 0.75, 1.0)).source_shares) == 4
    for bad in ((), (0.0, 0.25, 0.5, 0.75, 1.0)):
        with pytest.raises(SettingsError):
            FamilyParameters(source_shares=bad)


# ---------------------------------------------------------------------------
# 3. science/shared/
# ---------------------------------------------------------------------------


def test_shared_symmetry_monotone_fast_path(monkeypatch):
    rng = np.random.default_rng(44610)
    for n_int in (2, 3, 4, 7):
        coords = np.sort(rng.uniform(0.0, 10.0, size=50))
        coords[25] = 0.5 * (coords[0] + coords[-1])
        d_left = coords - coords[0]
        d_right = coords[-1] - coords
        span = float(coords[-1] - coords[0])
        uniq_calls = 0
        orig_u = np.unique

        def spy_u(*a, **kw):
            nonlocal uniq_calls
            uniq_calls += 1
            return orig_u(*a, **kw)

        monkeypatch.setattr(symmetry.np, "unique", spy_u)
        got = symmetry.split_symmetric_distances(5, 55, d_left, d_right, span, n_int, 10.0)
        assert uniq_calls == 0
        # Mirror symmetry.
        rev = symmetry.split_symmetric_distances(5, 55, d_right[::-1], d_left[::-1], span, n_int, 10.0)
        assert rev == [(5 + (55 - b), 5 + (55 - a)) for a, b in reversed(got)]
        monkeypatch.undo()
        # Non-monotone direct input falls back to np.unique without error.
        got_nm = symmetry.split_symmetric_distances(0, 4, np.array([0.0, 2.0, 1.0, 3.0]), np.array([3.0, 1.0, 2.0, 0.0]), 3.0, 3, 3.0)
        assert sum(b - a for a, b in got_nm) == 4


def test_shared_observation_column_first_override_slice():
    rng = np.random.default_rng(44611)
    n, length, m_ov = 12, 100, 20
    ov_sites = np.sort(rng.choice(length, size=m_ov, replace=False)).astype(np.int64)
    ov_gl = rng.uniform(0.0, 1.0, size=(n, m_ov, 3))
    ov_gl[2, 3, :] = np.nan
    base = rng.uniform(0.0, 1.0, size=(n, length, 3))
    cols = np.array([int(ov_sites[1]), int(ov_sites[3]), int(ov_sites[15])], dtype=np.int64)
    bool_mask = np.zeros(n, dtype=bool)
    bool_mask[[0, 2, 5, 11]] = True
    for samples in (slice(1, 6), slice(0, n, 2), [0, 2, 7], np.array([2, 0, -1]), bool_mask):
        sub_base = base[samples][:, cols]
        got = observation.apply_site_overrides(sub_base, cols, length, ov_sites, ov_gl, samples=samples)
        ref = sub_base.copy()
        patch = ov_gl[samples][:, np.array([1, 3, 15])]
        ref = np.where(np.isfinite(patch).all(axis=-1, keepdims=True), patch, ref)
        assert_allclose(got, ref, rtol=1e-9, atol=1e-10)
        class _ResSource:
            shape = base.shape
            def resident_columns(self, c, s=slice(None)):
                return base[s][:, c]
        view = observation.MissedLikelihoods(_ResSource(), None, override_sites=ov_sites, override_gl=ov_gl)
        res_view = view.resident_columns(cols, samples)
        assert_allclose(res_view.override_gl, patch, rtol=1e-9, atol=1e-10)

    # Anti-copy peak check: M = 100_000, n = 40, 1 hit with fancy samples must not allocate 40 * 100k * 24 = 96 MB.
    big_m = 100_000
    big_sites = np.arange(big_m, dtype=np.int64) * 2
    big_ov = np.zeros((40, big_m, 3), dtype=np.float64)
    big_ov[:, 500, :] = 0.25
    vals = np.zeros((40, 2, 3), dtype=np.float64)
    fancy = np.arange(40, dtype=np.int64)
    tracemalloc.start()
    try:
        out = observation.apply_site_overrides(vals, np.array([1, 1000]), big_m * 2, big_sites, big_ov, samples=fancy, has_nan=False)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 5_000_000
    assert_allclose(out[:, 1, :], 0.25, rtol=1e-9, atol=1e-10)


def test_shared_reads_held_bytes_and_streaming_cap():
    rp = ReadStateParameters(offsets=6)
    law = reads.ReadSurvival(np.array([100.0, 500.0]), np.array([0.008, 0.002]), 0.05, "fitted", carry_bp=500.0)
    covering = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 1.0])
    gaps = np.array([0, 10, 25, 100, 300, 1000, 50, 15], dtype=np.float64)
    rng = np.random.default_rng(44612)
    depth = rng.poisson(covering[:, None] * 2.0, size=(len(covering), len(gaps))).astype(np.int64)

    # table_batch_bytes matches exact stacked nbytes.
    t_eager = reads.build_tables(gaps, law, covering, 12, 1, rp)
    assert t_eager.stacked is not None
    order_arr, bd, bc = t_eager.stacked
    assert reads.table_batch_bytes(bd.shape[0], len(order_arr), 12, 1) == bd.nbytes + bc.nbytes

    # cache_bytes=0 must not retain "rows" or tables.
    c0: dict = {}
    reads.build_tables(gaps, law, covering[:1], 8, 0, rp, cache=c0, cache_bytes=0)
    assert len(c0) == 0 and reads._held_bytes(c0) == 0

    # _held_bytes includes "rows" and stays <= cache_bytes.
    c_rows = {("rows", 0.5, 8): np.zeros((9, 9), dtype=np.float64)}
    assert reads._held_bytes(c_rows) == 9 * 9 * 8

    cache: dict = {}
    t_stream = reads.build_tables(gaps, law, covering, 12, 1, rp, cache=cache, cache_bytes=120_000, max_table_bytes=1)
    assert t_stream._stream is not None and t_stream.stacked is None
    p_e, o_e, cv_e = reads.adaptive_offset_operators(depth, covering, 0.05, t_eager, ReadStateParameters(offsets=2))
    p_s, o_s, cv_s = reads.adaptive_offset_operators(depth, covering, 0.05, t_stream, ReadStateParameters(offsets=2))
    assert_allclose(p_s, p_e, rtol=1e-9, atol=1e-10)
    assert_allclose(o_s, o_e, rtol=1e-9, atol=1e-10)
    assert_array_equal(cv_s, cv_e)
    pf_e, of_e, cvf_e = reads.offset_operators_fast(depth, covering, 0.05, t_eager)
    pf_s, of_s, cvf_s = reads.offset_operators_fast(depth, covering, 0.05, t_stream)
    assert_allclose(pf_s, pf_e, rtol=1e-9, atol=1e-10)
    assert_allclose(of_s, of_e, rtol=1e-9, atol=1e-10)
    assert_array_equal(cvf_s, cvf_e)
    assert reads._held_bytes(cache) <= 120_000
    for b in t_eager.classes:
        assert_allclose(t_stream.classes[b], t_eager.classes[b], rtol=1e-9, atol=1e-10)
        assert_allclose(t_stream.depth[b], t_eager.depth[b], rtol=1e-9, atol=1e-10)
    assert reads._held_bytes(cache) <= 120_000

    # Huge batch (would be ~10+ GB eagerly) defers immediately without allocating big_classes.
    many_cov = np.arange(1, 501, dtype=np.float64) * 0.5
    many_gaps = np.concatenate(([0.0], np.geomspace(1.0, 1e6, 200)))
    t_huge = reads.build_tables(many_gaps, law, many_cov, 52, 1, ReadStateParameters(offsets=3))
    assert t_huge._stream is not None and t_huge.stacked is None


def test_kernel_overloads_and_join_code_roots():
    # Touch all modified @kernel functions and verify zero undeclared compiled overloads.
    pair_index.pair_indices(4, 0, 6)
    touched_mods = {
        "haplotype_reconstruction.science.evidence.quality.sample_quality",
        "haplotype_reconstruction.science.evidence.quality.site_quality",
        "haplotype_reconstruction.science.relatedness.pair_index",
    }
    for decl in declarations():
        if decl.module in touched_mods and decl.overloads:
            compiled = set(decl.dispatcher.overloads)
            undeclared = compiled - set(decl.overloads)
            assert not undeclared, f"{decl.module}.{decl.function}: undeclared {undeclared}"

    closure = set(dependency_closure(JOIN_CODE_ROOTS))
    assert "haplotype_reconstruction.science.shared.reads" not in closure
    assert not any(".science.evidence." in m or ".science.relatedness." in m or "scipy.sparse" in m for m in closure)
