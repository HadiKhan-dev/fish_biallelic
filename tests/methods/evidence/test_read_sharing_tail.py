"""B-122: direct kernel and statistical coverage for science.evidence.read_sharing_tail."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.science.evidence import read_sharing as rs_mod
from haplotype_reconstruction.science.evidence import read_sharing_tail as tail_mod


def _assert_no_undeclared_overloads(*kernels):
    for fn in kernels:
        declared = set(fn.kernel_declaration.overloads)
        compiled = set(fn.overloads)
        assert compiled.issubset(declared), f"{fn.__name__} compiled undeclared overloads: {compiled - declared}"


def _naive_paired_moments(depth, anchors, intervals, blocks, n_blocks):
    """Brute-force O(N * B * anchors * partners) reference for _paired_moments."""
    n_rows = depth.shape[0]
    n_bins = intervals.shape[0]
    n_anchors = len(anchors)
    rows = np.zeros((n_rows, n_bins, 2), dtype=np.float64)
    omitted = np.zeros((n_bins, n_blocks, 2), dtype=np.float64)
    for r in range(n_rows):
        for b in range(n_bins):
            for q in range(2 * n_anchors):
                start, stop = int(intervals[b, q, 0]), int(intervals[b, q, 1])
                if stop <= start:
                    continue
                anc = int(anchors[q % n_anchors])
                a = float(depth[r, anc])
                own = int(blocks[anc])
                for j in range(start, stop):
                    d = float(depth[r, j])
                    sq = (a - d) ** 2
                    exp = a + d
                    rows[r, b, 0] += sq
                    rows[r, b, 1] += exp
                    omitted[b, own, 0] += sq
                    omitted[b, own, 1] += exp
                    blk = int(blocks[j])
                    if blk != own:
                        omitted[b, blk, 0] += sq
                        omitted[b, blk, 1] += exp
    return rows, omitted.transpose(1, 0, 2)


def test_slab_and_paired_moments_match_naive_including_intervening_blocks_and_mirror():
    rng = np.random.default_rng(7122)
    # 5 physical blocks of 1 Mb each, 12 sites per block (60 sites total) so wide lags span intervening blocks!
    positions = np.concatenate([
        b * 1_000_000 + np.sort(rng.integers(10_000, 990_000, size=12, dtype=np.int64)) for b in range(5)
    ])
    depth = rng.poisson(5.0, size=(6, len(positions))).astype(np.int64)
    edges = np.array([0, 500_000, 1_500_000, 3_500_000], dtype=np.int64)
    selected = np.array([0, 1, 2], dtype=np.int64)
    anchors = np.arange(len(positions), dtype=np.int64)
    intervals = tail_mod._partner_intervals(positions, anchors, edges, selected)
    _, starts, blocks = np.unique(positions // tail_mod._BLOCK_BP, return_index=True, return_inverse=True)
    blocks = np.ascontiguousarray(blocks, dtype=np.int64)
    cuts = np.ascontiguousarray(np.r_[starts, len(positions)], dtype=np.int64)

    # Direct _slab_moments check on writable float64 prefix sums.
    x = depth[0].astype(np.float64)
    pref = np.ascontiguousarray(np.r_[0.0, np.cumsum(x)], dtype=np.float64)
    pref2 = np.ascontiguousarray(np.r_[0.0, np.cumsum(x * x)], dtype=np.float64)
    sq_k, exp_k = tail_mod._slab_moments(np.int64(3), np.int64(17), float(x[1]), pref, pref2)
    np.testing.assert_allclose(sq_k, np.sum((x[1] - x[3:17]) ** 2), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(exp_k, np.sum(x[1] + x[3:17]), rtol=1e-9, atol=1e-10)

    # Direct _paired_moments check against brute force (exercises partial + intervening blocks!).
    rows_fast, blk_fast = tail_mod._statistics(depth, anchors, intervals, blocks, cuts)
    rows_ref, blk_ref = _naive_paired_moments(depth, anchors, intervals, blocks, len(cuts) - 1)
    # Integer-valued moments accumulated in float64: tolerance well above ULP drift.
    np.testing.assert_allclose(rows_fast, rows_ref, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(blk_fast, blk_ref, rtol=1e-9, atol=1e-10)

    # Chromosome-mirror symmetry of _statistics: reverse positions across [0, 5_000_000 - 1] so 1 Mb blocks mirror cleanly.
    span = 5_000_000 - 1
    rev_pos = np.ascontiguousarray(span - positions[::-1], dtype=np.int64)
    rev_depth = np.ascontiguousarray(depth[:, ::-1], dtype=np.int64)
    rev_intervals = tail_mod._partner_intervals(rev_pos, anchors, edges, selected)
    _, rev_starts, rev_blocks = np.unique(rev_pos // tail_mod._BLOCK_BP, return_index=True, return_inverse=True)
    rev_blocks = np.ascontiguousarray(rev_blocks, dtype=np.int64)
    rev_cuts = np.ascontiguousarray(np.r_[rev_starts, len(rev_pos)], dtype=np.int64)
    rows_rev, blk_rev = tail_mod._statistics(rev_depth, anchors, rev_intervals, rev_blocks, rev_cuts)
    np.testing.assert_allclose(rows_rev, rows_fast, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(blk_rev, blk_fast[::-1], rtol=1e-9, atol=1e-10)

    _assert_no_undeclared_overloads(tail_mod._slab_moments, tail_mod._paired_moments)


def test_apply_tail_poisson_null_stays_zero_and_long_range_tail_adds_weight():
    rng = np.random.default_rng(7123)
    # 6 physical blocks of 1 Mb each; inside each block place 100 pairs at lag 150 bp (inside [100, 200)) spaced 8 kb apart.
    n_blocks = 6
    per_block = 100
    n_pairs = n_blocks * per_block
    n_samples = 20
    pair_starts = np.concatenate([
        b * 1_000_000 + np.arange(per_block, dtype=np.int64) * 8_000 + 10_000 for b in range(n_blocks)
    ])
    positions = np.ascontiguousarray(np.column_stack((pair_starts, pair_starts + 150)).ravel(), dtype=np.int64)

    # Build a synthetic ReadSharing whose fitted range stops at 100 bp (so first omitted octave is [100, 200)).
    base_null_depth = rng.poisson(4.0, size=(n_samples, len(positions))).astype(np.int64)
    base_sh = rs_mod.read_sharing(base_null_depth, positions)
    stop_100 = replace(base_sh, status="resolved_within", range_bp=100)

    # 1. Pure Poisson null (independent reads): apply_tail must add no positive tail weight.
    res_null = tail_mod.apply_tail(stop_100, base_null_depth, positions)
    assert res_null.applied_tail is None
    assert res_null.neighbour_weight == stop_100.neighbour_weight

    # 2. Planted strong long-range sharing at lag 150 bp (shared molecules across each pair):
    shared = rng.poisson(4.0, size=(n_samples, n_pairs))
    indep = rng.poisson(1.0, size=(n_samples, n_pairs, 2))
    tail_depth = np.ascontiguousarray((shared[..., None] + indep).reshape(n_samples, -1), dtype=np.int64)
    res_tail = tail_mod.apply_tail(stop_100, tail_depth, positions)
    assert res_tail.applied_tail is not None
    bin_150 = int(np.searchsorted(stop_100.edges, 150, side="right") - 1)
    assert res_tail.applied_tail[bin_150] > 0.3
    expected_added = float((stop_100.pairs @ res_tail.applied_tail) * (2.0 / stop_100.sites))
    np.testing.assert_allclose(
        res_tail.neighbour_weight, stop_100.neighbour_weight + expected_added, rtol=1e-9, atol=1e-10
    )
    # Mirror symmetry of apply_tail on symmetric 6 Mb block span:
    span = n_blocks * 1_000_000 - 1
    rev_pos = np.ascontiguousarray(span - positions[::-1], dtype=np.int64)
    rev_depth = np.ascontiguousarray(tail_depth[:, ::-1], dtype=np.int64)
    res_tail_rev = tail_mod.apply_tail(stop_100, rev_depth, rev_pos)
    assert res_tail_rev.applied_tail is not None
    np.testing.assert_allclose(res_tail_rev.applied_tail, res_tail.applied_tail, rtol=1e-9, atol=1e-10)
    _assert_no_undeclared_overloads(tail_mod._slab_moments, tail_mod._paired_moments)


def test_apply_tail_degenerate_guards_return_unchanged():
    rng = np.random.default_rng(7124)
    positions = np.arange(40, dtype=np.int64) * 500  # all inside a single 1 Mb block
    depth = rng.poisson(3.0, size=(8, len(positions))).astype(np.int64)
    sh = rs_mod.read_sharing(depth, positions)

    # Non-resolved_within or zero range: no-op.
    sh_none = replace(sh, status="none_detected", range_bp=0)
    assert tail_mod.apply_tail(sh_none, depth, positions) is sh_none
    sh_unres = replace(sh, status="unresolved", range_bp=int(sh.edges[-1]))
    assert tail_mod.apply_tail(sh_unres, depth, positions) is sh_unres
    # Range already at horizon edge: no-op.
    sh_edge = replace(sh, status="resolved_within", range_bp=int(sh.edges[-1]))
    assert tail_mod.apply_tail(sh_edge, depth, positions) is sh_edge
    # Single physical 1 Mb block (< 2 blocks): no-op.
    sh_one_blk = replace(sh, status="resolved_within", range_bp=25)
    assert tail_mod.apply_tail(sh_one_blk, depth, positions) is sh_one_blk

    # Extreme depth exceeding exact float64 integer support (bounds.sum() >= 2**53): leaves curve unchanged.
    pos2 = np.array([100, 200, 1_000_100, 1_000_200], dtype=np.int64)
    huge_depth = np.full((4, 4), 10**9, dtype=np.int64)
    edges = np.array([0, 50, 250, 500], dtype=np.int64)
    z = np.zeros(3)
    sh_huge = rs_mod.ReadSharing(
        edges=edges, excess=z, standard_error=np.ones(3), retained=np.array([True, False, False]),
        phi_bins=z, range_bp=50, status="resolved_within", pairs=np.array([0, 2, 0], dtype=np.int64),
        samples=4, sites=4, dispersion=1.0, excess_dispersion=0.0, pooled=z, pooled_se=np.ones(3),
        split=z, split_se=np.ones(3), split_share=z, split_determined=np.ones(3, bool),
        pair_depth_ratio=z, intensity_scale=z, unseparated=z, clipped=z, depth_spread=0.0, horizon_bp=500,
    )
    assert tail_mod.apply_tail(sh_huge, huge_depth, pos2) is sh_huge
