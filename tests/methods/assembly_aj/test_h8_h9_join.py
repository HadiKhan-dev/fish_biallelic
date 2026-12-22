"""Release 4.40.0 H8 & H9 join verification: equal-Morgan binning, per-edge penalties[t],
pair_segments soundness, continuous Morgan length_factor, K=30 cost scaling, and kernel overloads.
"""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinInputs, JoinSettings, JoinTask
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.hierarchy.costs import batch_memory_bytes, batch_threads
from haplotype_reconstruction.science.assembly.join.certify import PanelForwards, move_bounds, structural_bounds
from haplotype_reconstruction.science.assembly.join.emissions import (
    as_penalties,
    binned_emissions,
    length_factor,
    morgan_bin_count_bound,
    morgan_join_bins,
    switch_penalties,
)
from haplotype_reconstruction.science.assembly.join.moves import (
    BIRTH,
    LOCAL,
    ONESIDED,
    SPLICE,
    Moves,
    lower_bounds,
    structural_move_bounds,
)
from haplotype_reconstruction.science.assembly.join.objective import (
    minimum_switches,
    pair_lists,
    painting,
    panel_scores,
)
from haplotype_reconstruction.science.assembly.join.pair_segments import interval_values, pair_segment_dp
from haplotype_reconstruction.science.assembly.join.proposals import (
    block_restart_scores,
    candidate_novelty,
    prefix_scores,
    prepare_candidate_scores,
)
from haplotype_reconstruction.science.assembly.join.splice import pair_column, splice_scores
from haplotype_reconstruction.science.assembly.parameters import (
    EXPLORATORY_PENALTY_FRACTION,
    JoinParameters,
    LinkerParameters,
)
from haplotype_reconstruction.science.shared.copying import RESET_PROBABILITY_FLOOR, switch_cost
from tests.methods.assembly_aj._builders import design, pair_index, random_layout, run_join, search_for, viterbi
from tests.methods.assembly_aj.test_aj01_aj04_join_objective import component

# Float64 DP recurrences in different reduction orders (prefix/suffix, segment DP, brute-force) agree
# far above float rounding (~1e-13) and far below any meaningful log-likelihood difference (~1e-2).
DP_TOL = dict(rtol=1e-9, atol=1e-9)


def _brute_force_excluded_viterbi(
    emission: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    a: int,
    b: int,
    penalties: np.ndarray,
) -> np.ndarray:
    """Exact Viterbi forward maxima G^{-{a,b}}(t) over states avoiding both a and b."""
    m, q = emission.shape
    keep = np.array(
        [z for z in range(q) if first[z] != a and second[z] != a and first[z] != b and second[z] != b],
        dtype=np.int64,
    )
    scores = np.empty(len(keep), dtype=np.float64)
    out = np.empty(m, dtype=np.float64)
    for t in range(m):
        if t == 0:
            scores[:] = emission[0, keep]
        else:
            sw = float(scores.max()) - float(penalties[t])
            scores = np.maximum(scores, sw) + emission[t, keep]
        out[t] = float(scores.max())
    return out


def _brute_force_mate_hmm(layout, local: np.ndarray, candidate: np.ndarray, penalties: np.ndarray) -> np.ndarray:
    """Reference mate-HMM score: one strand fixed on ``candidate``, mate switching among panel rows + candidate."""
    k, blocks = local.shape
    pen = as_penalties(penalties, layout.total_bins)
    dp = None
    global_t = 0
    for b in range(blocks):
        c = int(candidate[b])
        block = layout.block(b)
        em = np.stack(
            [block[:, pair_index(c, int(local[m, b]) if m < k else c), :] for m in range(k + 1)],
            axis=1,
        )
        for site in range(em.shape[2]):
            if dp is None:
                dp = em[:, :, site].copy()
            else:
                sw = dp.max(axis=1, keepdims=True) - pen[global_t]
                dp = np.maximum(dp, sw) + em[:, :, site]
            global_t += 1
    return dp.max(axis=1)


def _materialise_move(description, rows, pool):
    kind, *args = description
    new = rows.copy()
    if kind == "replace":
        founder, candidate = args
        new[founder] = pool[candidate]
    elif kind == "local":
        founder, block, row = args
        new[founder, block] = row
    elif kind == "onesided":
        first, second, boundary = args
        new[first, boundary:] = rows[second, boundary:]
    elif kind == "splice":
        first, second, boundary = args
        new[first, boundary:], new[second, boundary:] = rows[second, boundary:], rows[first, boundary:]
    return new


def _score_painting(layout, rows, paths: np.ndarray, penalties: np.ndarray) -> np.ndarray:
    """Evaluate the exact objective score of a decoded painting path matrix int32[S, T]."""
    k = rows.shape[0]
    pen = as_penalties(penalties, layout.total_bins)
    scores = np.zeros(layout.samples, dtype=np.float64)
    t = 0
    for b in range(rows.shape[1]):
        block = layout.block(b)
        for m in range(int(layout.bins[b])):
            state = paths[:, t]
            a = state // k
            c = state % k
            for s in range(layout.samples):
                scores[s] += block[s, pair_index(int(rows[a[s], b]), int(rows[c[s], b])), m]
                if t > 0:
                    (a0, c0), (a1, c1) = divmod(int(paths[s, t - 1]), k), divmod(int(paths[s, t]), k)
                    scores[s] -= pen[t] * min((a0 != a1) + (c0 != c1), (a0 != c1) + (c0 != a1))
            t += 1
    return scores


# ---------------------------------------------------------------------------
# 1. Morgan join binning (H8) & continuous Morgan length_factor (H9)
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj01")
def test_morgan_join_bins_are_mirror_symmetric_with_ulp_snap_and_midpoint_slots():
    # Piecewise-linear map with hotspot, normal stretch, coldspot plateau, and high coordinate offset
    # to exercise IEEE-754 subtraction drift near integer multiples of max_bin_morgans = 0.0005 M.
    chrom_len = 50_000_000
    knots_bp = np.array([0.0, 10_000_000.0, 15_000_000.0, 35_000_000.0, 40_000_000.0, float(chrom_len)])
    knots_cm = np.array([0.0, 120.0, 120.15, 120.15, 120.35, 150.0])  # exact 0.15 cM (= 3 * 0.05 cM) and 0.20 cM (= 4 * 0.05 cM)
    gm_fwd = ChromosomeGeneticMap("fwd", knots_bp, knots_cm)
    gm_rev = ChromosomeGeneticMap("rev", chrom_len - knots_bp[::-1], knots_cm[-1] - knots_cm[::-1])

    # Include: exact 3*l_max block (odd n_int), exact 4*l_max block with a site at exact u=0.5 (even n_int),
    # a 0 cM coldspot block, and a sparse block with empty interior intervals.
    raw_blocks = [
        np.linspace(10_000_000, 15_000_000, 17, dtype=np.int64),  # exact 0.15 cM -> 3 bins (tests _ceil_snap at 1.2 M offset!)
        np.array([15_500_000, 20_000_000, 30_000_000, 34_500_000], dtype=np.int64),  # 0 cM coldspot -> 1 bin
        np.array([35_000_000, 36_000_000, 37_500_000, 38_500_000, 40_000_000], dtype=np.int64),  # exact 0.20 cM, u=0.5 site at 37.5 Mb!
        np.array([40_100_000, 40_110_000, 40_500_000], dtype=np.int64),  # sparse gap -> empty bins omitted
    ]
    blocks_fwd = [SimpleNamespace(positions=p, founders=6) for p in raw_blocks]
    blocks_rev = [SimpleNamespace(positions=(chrom_len - p[::-1]), founders=6) for p in reversed(raw_blocks)]

    bf = morgan_join_bins(blocks_fwd, gm_fwd, max_bin_morgans=0.0005)
    br = morgan_join_bins(blocks_rev, gm_rev, max_bin_morgans=0.0005)

    # Exact integer-cM block must not jump to 4 bins under 1.2 M coordinate offset.
    assert bf.bin_counts[0] == 3
    # Zero-recombination coldspot collapses to 1 bin regardless of physical width.
    assert bf.bin_counts[1] == 1
    # Mirror symmetry: bin counts, site-to-bin assignments, centres, edge distances, and batch span all reverse cleanly.
    assert br.bin_counts == bf.bin_counts[::-1]
    for sb_f, sb_r, nb in zip(bf.site_bins, reversed(br.site_bins), bf.bin_counts, strict=True):
        assert_array_equal(sb_r, (nb - 1) - sb_f[::-1])
    total_m = float(knots_cm[-1] / 100.0)
    assert_allclose(br.bin_morgans, total_m - bf.bin_morgans[::-1], **DP_TOL)
    assert_allclose(np.diff(br.bin_morgans), np.diff(bf.bin_morgans)[::-1], **DP_TOL)
    assert_allclose(br.span_morgans, bf.span_morgans, **DP_TOL)

    # Per-edge penalties and length_factor are exact mirror images.
    pf = switch_penalties(blocks_fwd, bf, corrected=True)
    pr = switch_penalties(blocks_rev, br, corrected=True)
    assert pf[0] == 0.0 and pr[0] == 0.0  # entry 0 is 0.0 by construction
    assert_allclose(pr[1:], pf[1:][::-1], **DP_TOL)
    assert_allclose(length_factor(br.span_morgans), length_factor(bf.span_morgans), **DP_TOL)


@pytest.mark.method_unit("aj01")
def test_morgan_join_bins_500_cm_ulp_and_single_site_mirror_symmetry():
    # 500 cM (5.0 M) chromosome where float64 ULP subtraction drift at ~5 M / 0.0005 M exceeds 1e-12
    # (up to ~1.8e-12) and tests _CEIL_SNAP_TOLERANCE = _FLOOR_SNAP_TOLERANCE = 1e-11, plus L == 1 blocks.
    chrom_len = 100_000_000
    knots_bp = np.array([0.0, 20_000_000.0, 50_000_000.0, 80_000_000.0, float(chrom_len)])
    knots_cm = np.array([0.0, 125.0, 312.5, 499.75, 500.0])  # final 20 Mb = exact 0.25 cM (5 * 0.05 cM) near 500 cM
    gm_fwd = ChromosomeGeneticMap("fwd500", knots_bp, knots_cm)
    gm_rev = ChromosomeGeneticMap("rev500", chrom_len - knots_bp[::-1], knots_cm[-1] - knots_cm[::-1])

    raw_blocks = [
        np.array([1_234_567], dtype=np.int64),  # L == 1 single-site component
        np.linspace(80_000_000, 100_000_000, 101, dtype=np.int64),  # exact 0.25 cM at 500 cM offset -> 5 bins
        np.array([99_999_999], dtype=np.int64),  # L == 1 at opposite chromosome end
    ]
    blocks_fwd = [SimpleNamespace(positions=p, founders=4) for p in raw_blocks]
    blocks_rev = [SimpleNamespace(positions=(chrom_len - p[::-1]), founders=4) for p in reversed(raw_blocks)]

    bf = morgan_join_bins(blocks_fwd, gm_fwd, max_bin_morgans=0.0005)
    br = morgan_join_bins(blocks_rev, gm_rev, max_bin_morgans=0.0005)

    assert bf.bin_counts == (1, 5, 1)
    assert br.bin_counts == bf.bin_counts[::-1]
    for sb_f, sb_r, nb in zip(bf.site_bins, reversed(br.site_bins), bf.bin_counts, strict=True):
        assert_array_equal(sb_r, (nb - 1) - sb_f[::-1])
    total_m = float(knots_cm[-1] / 100.0)
    assert_allclose(br.bin_morgans, total_m - bf.bin_morgans[::-1], **DP_TOL)
    pf = switch_penalties(blocks_fwd, bf, corrected=True)
    pr = switch_penalties(blocks_rev, br, corrected=True)
    assert_allclose(pr[1:], pf[1:][::-1], **DP_TOL)


@pytest.mark.method_unit("aj01")
def test_coldspot_single_bin_and_ref_alt_swap_invariance():
    # A 0 cM coldspot with 2,000 sites collapses to 1 bin and incurs the RESET_PROBABILITY_FLOOR switch cost
    # across zero-distance inter-component edges.
    knots_bp = np.array([0.0, 20_000_000.0])
    knots_cm = np.array([5.0, 5.0])
    gm_zero = ChromosomeGeneticMap("coldspot", knots_bp, knots_cm, default_rate_cm_per_mb=0.0)
    b0 = component(
        np.tile(np.array([[0, 1], [1, 0]], dtype=np.int8), (1, 1000)),
        np.arange(2000, dtype=np.int64) * 5000 + 100,
    )
    b1 = component(
        np.array([[0, 1, -1, 0], [1, 0, -1, 1]], dtype=np.int8),
        np.array([15_000_000, 15_001_000, 15_002_000, 15_003_000], dtype=np.int64),
        start=1,
    )
    binning = morgan_join_bins((b0, b1), gm_zero, max_bin_morgans=0.0005)
    assert binning.bin_counts == (1, 1)
    assert binning.span_morgans == 0.0
    pen = switch_penalties((b0, b1), binning, corrected=True)
    assert pen[0] == 0.0
    assert_allclose(pen[1], switch_cost(RESET_PROBABILITY_FLOOR, 2), **DP_TOL)

    # 0/1 REF/ALT swap invariance of binned emissions (swapping calls 0<->1 and GLs (p0,p1,p2)<->(p2,p1,p0)).
    rng = np.random.default_rng(44001)
    calls = rng.choice([-1, 0, 1], size=(4, 40), p=[0.15, 0.425, 0.425]).astype(np.int8)
    swapped_calls = np.where(calls >= 0, 1 - calls, -1).astype(np.int8)
    pos = np.arange(40, dtype=np.int64) * 2_000 + 10_000
    gl = (3.0 * (0.99 * rng.dirichlet([0.6, 0.6, 0.6], size=(6, 40)) + 0.01 / 3.0)).astype(np.float32)
    gm = ChromosomeGeneticMap("swap", default_rate_cm_per_mb=5.0)
    blk_orig = component(calls, pos)
    blk_swap = component(swapped_calls, pos)
    bin_orig = morgan_join_bins((blk_orig,), gm, max_bin_morgans=0.0005)
    bin_swap = morgan_join_bins((blk_swap,), gm, max_bin_morgans=0.0005)
    assert bin_orig.bin_counts == bin_swap.bin_counts
    lay_orig = binned_emissions(JoinInputs((blk_orig,), gl, np.array([0, 40]), np.arange(6, dtype=np.int64)), bin_orig)
    lay_swap = binned_emissions(
        JoinInputs((blk_swap,), gl[:, :, ::-1].copy(), np.array([0, 40]), np.arange(6, dtype=np.int64)), bin_swap
    )
    assert_allclose(lay_orig.flat, lay_swap.flat, **DP_TOL)


@pytest.mark.method_unit("aj02")
def test_h9_length_factor_is_continuous_and_density_and_coldspot_invariant():
    # Continuous at the 0.015 M hinge (zero discontinuity cliff).
    assert length_factor(0.0) == 1.0
    assert length_factor(0.015) == 1.0
    assert abs(length_factor(0.015 + 1e-9) - length_factor(0.015)) < 1e-6
    assert_allclose(length_factor(0.06), 2.0, **DP_TOL)

    # Density invariance: 10x denser sites over the exact same genetic span give identical length_factor.
    gm = ChromosomeGeneticMap("dense", default_rate_cm_per_mb=5.0)
    sparse_blk = (SimpleNamespace(positions=np.linspace(0, 1_000_000, 100, dtype=np.int64), founders=6),)
    dense_blk = (SimpleNamespace(positions=np.linspace(0, 1_000_000, 1000, dtype=np.int64), founders=6),)
    b_sparse = morgan_join_bins(sparse_blk, gm)
    b_dense = morgan_join_bins(dense_blk, gm)
    assert_allclose(length_factor(b_sparse.span_morgans), length_factor(b_dense.span_morgans), **DP_TOL)

    # Coldspot invariance: inserting a 20 Mb 0 cM coldspot inside the batch leaves span_morgans & length_factor unchanged.
    gm_cold = ChromosomeGeneticMap(
        "cold",
        np.array([0.0, 500_000.0, 20_500_000.0, 21_000_000.0]),
        np.array([0.0, 2.5, 2.5, 5.0]),
    )
    cold_blk = (
        SimpleNamespace(positions=np.linspace(0, 21_000_000, 5000, dtype=np.int64), founders=6),
    )
    b_cold = morgan_join_bins(cold_blk, gm_cold)
    assert_allclose(b_cold.span_morgans, 0.05, **DP_TOL)
    assert_allclose(length_factor(b_cold.span_morgans), math.sqrt(0.05 / 0.015), **DP_TOL)


@pytest.mark.method_unit("aj02")
def test_h9_length_factor_sparse_site_guard_wgs_density_and_coldspot_invariance():
    from haplotype_reconstruction.core.errors import SettingsError

    defaults = JoinParameters()
    assert defaults.length_reference_sites == 2000
    assert defaults.min_bin_sites == 5
    assert defaults.bin_merge_max_morgans == 0.005  # exact: declared default
    for bad in (
        dict(length_reference_sites=0),
        dict(min_bin_sites=0),
        dict(bin_merge_max_morgans=0.0),
        dict(bin_merge_max_morgans=-0.001),
    ):
        with pytest.raises(SettingsError):
            JoinParameters(**bad)

    # Sparse 125 cM / 1,500-site array stays at 1.0 (no 9-10x Morgan penalty explosion).
    assert length_factor(1.25, n_sites=1500) == 1.0
    assert length_factor(0.31, n_sites=375) == 1.0

    # Dense WGS: 50k vs 500k sites over 30 cM (0.30 M) give identical Morgan-governed sqrt(0.30 / 0.015).
    expected_wgs = math.sqrt(0.30 / 0.015)
    assert_allclose(length_factor(0.30, n_sites=50_000), expected_wgs, **DP_TOL)
    assert_allclose(length_factor(0.30, n_sites=500_000), expected_wgs, **DP_TOL)
    assert_allclose(length_factor(0.30, n_sites=50_000), length_factor(0.30, n_sites=500_000), **DP_TOL)

    # 20 Mb 0 cM coldspot with 500k sites stays strictly at 1.0.
    assert length_factor(0.0, n_sites=500_000) == 1.0

    # Non-finite or non-positive reference values raise ValueError.
    for bad_ref in (0.0, -0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            length_factor(0.05, reference_morgans=bad_ref)
    for bad_sites in (0, -5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            length_factor(0.05, n_sites=100, reference_sites=bad_sites)


@pytest.mark.method_unit("aj01")
def test_h8_sparse_join_bin_coalescing_mirror_symmetry_and_wgs_noop():
    # 1. Sparse 12 sites/cM block (like core: 150 sites across 2.5 Mb at 5 cM/Mb = 12.5 cM):
    # uncoalesced explodes into ~130-150 1-SNP bins; coalesced merges cleanly to ~30 bins (~5 sites/bin).
    rng = np.random.default_rng(44088)
    gm_sparse = ChromosomeGeneticMap("sparse", default_rate_cm_per_mb=5.0)
    pos_sparse = np.cumsum(rng.integers(8_000, 26_000, size=150)).astype(np.int64) + 10_000
    blk_sparse = (SimpleNamespace(positions=pos_sparse, founders=6),)
    b_uncoal = morgan_join_bins(blk_sparse, gm_sparse, max_bin_morgans=0.0005, min_bin_sites=1)
    b_coal = morgan_join_bins(blk_sparse, gm_sparse, max_bin_morgans=0.0005, min_bin_sites=5, max_merge_morgans=0.005)
    assert b_uncoal.total_bins >= 120
    assert b_coal.total_bins <= 40
    assert b_coal.total_sites == 150
    counts = np.bincount(b_coal.site_bins[0])
    assert np.median(counts) >= 5.0
    m_sparse = gm_sparse.cumulative_morgans(pos_sparse)
    for b_idx in range(b_coal.total_bins):
        members = np.flatnonzero(b_coal.site_bins[0] == b_idx)
        assert m_sparse[members[-1]] - m_sparse[members[0]] <= 0.005 * (1.0 + 1e-9)

    # 2. Exact chromosome-mirror symmetry across sparse & mixed (coldspot + sparse + high-offset 500 cM) maps.
    chrom_len = 80_000_000
    knots_bp = np.array([0.0, 20_000_000.0, 40_000_000.0, 60_000_000.0, float(chrom_len)])
    knots_cm = np.array([0.0, 200.0, 200.0, 350.0, 500.0])
    gm_fwd = ChromosomeGeneticMap("mix_fwd", knots_bp, knots_cm)
    gm_rev = ChromosomeGeneticMap("mix_rev", chrom_len - knots_bp[::-1], knots_cm[-1] - knots_cm[::-1])
    raw_blocks = [
        np.cumsum(rng.integers(4_000, 18_000, size=90)).astype(np.int64) + 50_000,           # sparse 10 cM/Mb
        np.linspace(21_000_000, 39_000_000, 40, dtype=np.int64),                             # 0 cM coldspot
        np.cumsum(rng.integers(6_000, 22_000, size=110)).astype(np.int64) + 41_000_000,      # sparse 7.5 cM/Mb
        np.cumsum(rng.integers(5_000, 20_000, size=85)).astype(np.int64) + 61_000_000,       # high-offset ~400-500 cM
    ]
    blocks_fwd = [SimpleNamespace(positions=p, founders=6) for p in raw_blocks]
    blocks_rev = [SimpleNamespace(positions=(chrom_len - p[::-1]), founders=6) for p in reversed(raw_blocks)]
    bf = morgan_join_bins(blocks_fwd, gm_fwd)
    br = morgan_join_bins(blocks_rev, gm_rev)
    assert br.bin_counts == bf.bin_counts[::-1]
    for sb_f, sb_r, nb in zip(bf.site_bins, reversed(br.site_bins), bf.bin_counts, strict=True):
        assert_array_equal(sb_r, (nb - 1) - sb_f[::-1])
    total_m = float(knots_cm[-1] / 100.0)
    assert_allclose(br.bin_morgans, total_m - bf.bin_morgans[::-1], **DP_TOL)

    # 3. Exact 100% no-op on dense WGS (>= 5 sites per 0.05 cM bin).
    pos_wgs = np.arange(1, 2001, dtype=np.int64) * 200  # 400 kb at 5 cM/Mb = 2 cM -> 40 bins of 50 sites each
    blk_wgs = (SimpleNamespace(positions=pos_wgs, founders=6),)
    wgs_coal = morgan_join_bins(blk_wgs, gm_sparse, max_bin_morgans=0.0005, min_bin_sites=5, max_merge_morgans=0.005)
    wgs_uncoal = morgan_join_bins(blk_wgs, gm_sparse, max_bin_morgans=0.0005, min_bin_sites=1)
    assert wgs_coal.bin_counts == wgs_uncoal.bin_counts
    assert_array_equal(wgs_coal.site_bins[0], wgs_uncoal.site_bins[0])
    assert_allclose(wgs_coal.bin_morgans, wgs_uncoal.bin_morgans, **DP_TOL)


# ---------------------------------------------------------------------------
# 2. pair_segments.py:116 soundness proof under coldspots & random penalties[t]
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj17")
def test_pair_segments_coldspot_adversarial_and_50_random_nonuniform_trials():
    # Adversarial Delta M = 0 coldspot transition from Wave 0B Check 3:
    # penalties = [0, 10, 10, 37, 37] where buggy pruning at t=2 using penalties[2]=10 drops the exact optimum
    # by 10.0 nats (206.0 vs 212.0), whereas fixed pruning using penalties[t+1] is exact (212.0).
    k = 4
    first, second = pair_lists(np.ones(k, np.bool_))
    q = len(first)
    qa = np.array([2], dtype=np.int64)
    qb = np.array([3], dtype=np.int64)
    z00 = int(np.flatnonzero((first == 0) & (second == 0))[0])
    z11 = int(np.flatnonzero((first == 1) & (second == 1))[0])
    em = np.full((5, q), -50.0, dtype=np.float64)
    em[0, z00], em[0, z11] = 4.0, 8.0
    em[1, z00], em[1, z11] = 4.0, 8.0
    em[2, z00], em[2, z11] = 4.0, 9.0
    em[3, z00], em[3, z11] = 100.0, 0.0
    em[4, z00], em[4, z11] = 100.0, 0.0
    penalties = np.array([0.0, 10.0, 10.0, 37.0, 37.0], dtype=np.float64)

    exact = _brute_force_excluded_viterbi(em, first, second, 2, 3, penalties)
    v_pruned, _, _, _ = pair_segment_dp(em, first, second, qa, qb, penalties, True)
    v_unpruned, _, _, _ = pair_segment_dp(em, first, second, qa, qb, penalties, False)
    assert_allclose(exact[-1], 212.0, **DP_TOL)
    assert_allclose(v_pruned[:, 0], exact, **DP_TOL)
    assert_allclose(v_unpruned[:, 0], exact, **DP_TOL)

    # 50 randomized non-uniform penalty trials with mixed hotspots (2.0) and coldspots (37.0).
    rng = np.random.default_rng(44008)
    for _ in range(50):
        kk = int(rng.choice([4, 6, 8]))
        f_k, s_k = pair_lists(np.ones(kk, np.bool_))
        mk = int(rng.integers(8, 25))
        em_k = rng.normal(0.0, 12.0, size=(mk, len(f_k)))
        pen_k = rng.choice([2.0, 8.0, 11.0, 37.0], size=mk).astype(np.float64)
        pen_k[0] = 0.0
        pairs_q = [(a, b) for a in range(kk) for b in range(a + 1, kk)]
        qa_k = np.array([p[0] for p in pairs_q], dtype=np.int64)
        qb_k = np.array([p[1] for p in pairs_q], dtype=np.int64)
        vf, _, _, _ = pair_segment_dp(em_k, f_k, s_k, qa_k, qb_k, pen_k, True)
        for d_i, (a, b) in enumerate(pairs_q):
            ex = _brute_force_excluded_viterbi(em_k, f_k, s_k, a, b, pen_k)
            assert_allclose(vf[:, d_i], ex, **DP_TOL)


# ---------------------------------------------------------------------------
# 3. Constant-vector & non-uniform equivalence across ALL 6 join modules
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj02", "aj17", "aj19")
@pytest.mark.parametrize("mode", ["constant_edge_vec", "nonuniform_coldspot"])
def test_all_six_join_modules_match_brute_force_viterbi(mode):
    rng = np.random.default_rng(44019 if mode == "constant_edge_vec" else 44020)
    founders = (4, 5, 4, 4)
    bins = (3, 2, 4, 3)
    samples = 6
    k = 6  # exercises both direct and segment routes in structural_bounds
    layout = random_layout(rng, samples, founders, bins, low=-5.0, high=2.0)
    total_bins = layout.total_bins

    if mode == "constant_edge_vec":
        # Edge-length (B - 1) constant vector: tests edge-length normalisation and constant-penalty equivalence.
        penalty_spec = np.full(total_bins - 1, 2.3, dtype=np.float64)
    else:
        # Wild non-uniform per-edge penalties mixing hotspot (0.8) and coldspot (36.0) edges.
        penalty_spec = rng.choice([0.8, 4.5, 11.0, 36.0], size=total_bins).astype(np.float64)
        penalty_spec[0] = 0.0
    penalties = as_penalties(penalty_spec, total_bins)

    paths = set()
    while len(paths) < k + 8:
        paths.add(tuple(int(rng.integers(0, f)) for f in founders))
    paths = sorted(paths)
    rows = np.asarray(paths[:k], dtype=np.int64)
    pool = np.asarray(paths[k:], dtype=np.int64)

    # 1) objective: panel_scores, painting, minimum_switches
    exact_scores = viterbi(layout, rows, penalties)
    assert_allclose(panel_scores(layout, rows, penalty_spec), exact_scores, **DP_TOL)
    traced = painting(layout, rows, penalty_spec, 16, lambda: 1, reverse=False)
    assert_allclose(_score_painting(layout, rows, traced, penalties), exact_scores, **DP_TOL)
    min_sw = minimum_switches(*layout.arrays(), rows, penalties, samples)
    assert np.all((min_sw >= 0) & (min_sw < total_bins))

    # 2) certify + 3) pair_segments: removal_scores, birth_values, lower_bounds (all 4 kinds), replacement_scores
    forwards = PanelForwards(layout, rows, penalty_spec, total_bins)
    removal = forwards.removal_scores()
    for f in range(k):
        assert_allclose(removal[:, f], viterbi(layout, np.delete(rows, f, axis=0), penalties), **DP_TOL)
    birth_b = forwards.birth_values(pool, layout.offsets[:-1])
    for j, path in enumerate(pool):
        exact_b = viterbi(layout, np.concatenate([rows, path[None]]), penalties)
        assert np.all(birth_b[:, j] >= exact_b - 1e-9)

    ll = float(exact_scores.sum())
    moves = Moves(rows, k + 1)
    moves.add_pool(pool, 0)
    moves.add_structural(layout.founders.tolist())
    moves.finish()
    to_local = lambda arr: np.asarray(arr, dtype=np.int64).reshape(-1, rows.shape[1])  # noqa: E731
    bounds, sample_bounds = lower_bounds(moves, forwards, ll, to_local, layout.offsets[:-1])
    for move in np.flatnonzero(moves.kind != BIRTH):
        trial = _materialise_move(moves.description(move), rows, pool)
        ex_trial = viterbi(layout, trial, penalties)
        change = -2.0 * (float(ex_trial.sum()) - ll)
        assert bounds[move] <= change + 1e-8, moves.description(move)
        if move in sample_bounds:
            assert np.all(sample_bounds[move] >= ex_trial - 1e-9)

    for f in range(2):
        trial = rows.copy()
        trial[f] = pool[0]
        rep_scores, _ = forwards.replacement_scores(f, pool[0], trial, removal)
        assert_allclose(rep_scores, viterbi(layout, trial, penalties), **DP_TOL)

    # Direct pair_segments.interval_values check on pair exclusions (regions retired by J-EXACT).
    qa = np.array([0, 1, 2], dtype=np.int64)
    qb = np.array([3, 4, 5], dtype=np.int64)
    p_first, p_second = pair_lists(np.ones(k, np.bool_))
    weights = rng.normal(0.0, 2.0, size=len(p_first))
    iv_out = np.empty(len(qa), dtype=np.float64)
    interval_values(weights, p_first, p_second, qa, qb, iv_out)
    for idx in range(len(qa)):
        a_i, b_i = int(qa[idx]), int(qb[idx])
        keep_z = (p_first != a_i) & (p_second != a_i) & (p_first != b_i) & (p_second != b_i)
        assert_allclose(iv_out[idx], float(weights[keep_z].max()), **DP_TOL)

    # 4) proposals: block_restart_scores >= prefix_scores, candidate_novelty == brute-force mate-HMM
    offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    workspace = prepare_candidate_scores(layout, pool)
    eligible = np.ones(len(pool), dtype=bool)
    nov, _ = candidate_novelty(rows, pool, penalty_spec, exact_scores, eligible, workspace=workspace)
    restart = block_restart_scores(*layout.arrays(), offsets, rows, penalties, samples)
    order = workspace[1]
    common = workspace[2]
    pref = prefix_scores(*layout.arrays(), offsets, rows, pool, order, common, penalties, samples)
    for c_idx in range(len(pool)):
        ref_mate = _brute_force_mate_hmm(layout, rows, pool[c_idx], penalties)
        assert_allclose(pref[:, c_idx], ref_mate, **DP_TOL)
        restart_ub = sum(restart[:, b, int(pool[c_idx, b])] for b in range(rows.shape[1]))
        assert np.all(restart_ub >= ref_mate - 1e-9)
        expected_nov = float(np.maximum(ref_mate - exact_scores, 0.0).sum())
        assert_allclose(nov[c_idx], expected_nov, **DP_TOL)

    # 5) splice: splice_scores matches brute-force Viterbi at every boundary and founder pair
    table = splice_scores(layout, rows, penalty_spec)
    for boundary in range(1, len(founders)):
        for a in range(k):
            for c in range(a + 1, k):
                trial = rows.copy()
                trial[a, boundary:], trial[c, boundary:] = rows[c, boundary:], rows[a, boundary:]
                assert_allclose(
                    table[:, boundary - 1, pair_column(k, a, c)],
                    viterbi(layout, trial, penalties),
                    **DP_TOL,
                )


@pytest.mark.method_unit("aj17")
def test_structural_and_replace_bounds_match_move_bounds_under_wild_asymmetric_penalties():
    """Verify exact max-plus forward/backward adjoint identity: structural_bounds == move_bounds (local,
    onesided, splice) and replace_bounds == move_bounds (single-cover pool replacements) under wildly
    asymmetric per-edge penalties including 0.0 (free switch) and 37.0 (coldspot)."""
    rng = np.random.default_rng(44099)
    founders = (4, 5, 4, 4)
    bins = (3, 2, 4, 3)
    samples = 6
    k = 6  # exercises both direct and segment pair-exclusion routes
    layout = random_layout(rng, samples, founders, bins, low=-5.0, high=2.0)
    total_bins = layout.total_bins
    penalties = np.array([0.0, 0.0, 37.0, 0.5, 37.0, 0.0, 12.5, 37.0, 0.0, 2.0, 37.0, 0.0], dtype=np.float64)
    assert len(penalties) == total_bins

    paths = set()
    while len(paths) < k + 8:
        paths.add(tuple(int(rng.integers(0, f)) for f in founders))
    paths = sorted(paths)
    rows = np.asarray(paths[:k], dtype=np.int64)
    pool = np.asarray(paths[k:], dtype=np.int64)

    forwards = PanelForwards(layout, rows, penalties, total_bins)
    offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    sample_ids = np.arange(samples, dtype=np.int64)

    moves = Moves(rows, k + 1)
    moves.add_pool(pool, 0)
    moves.add_structural(layout.founders.tolist())
    moves.finish()

    # 1) structural_bounds: local/onesided match move_bounds; splice matches exact splice_scores and <= move_bounds
    keep_all = lambda sums: np.ones(len(sums), dtype=bool)  # noqa: E731
    _, struct_per_sample = structural_move_bounds(forwards, moves, moves.new_paths, offsets, keep_all)
    sp_table = splice_scores(layout, rows, penalties)
    checked_kinds = {LOCAL: 0, ONESIDED: 0, SPLICE: 0}
    lo = moves.pool_moves
    for pos, vec in struct_per_sample.items():
        move = lo + pos
        kind = int(moves.kind[move])
        a = int(moves.first_removed[move])
        b = int(moves.second_removed[move])
        first_new = int(moves.first_new[move])
        second_new = int(moves.second_new[move])
        new_rows = (
            np.ascontiguousarray(moves.new_paths[[first_new, second_new]], dtype=np.int64)
            if second_new >= 0
            else np.ascontiguousarray(moves.new_paths[first_new : first_new + 1], dtype=np.int64)
        )
        direct = move_bounds(
            *layout.arrays(),
            rows,
            penalties,
            total_bins,
            forwards.forward,
            forwards.index,
            forwards.excluded,
            forwards.second,
            forwards.pairs,
            new_rows,
            a,
            b,
            sample_ids,
        )
        if kind == SPLICE:
            cut = int(moves.canonical[move, 3])
            sp_ref = sp_table[:, cut - 1, pair_column(k, a, b)]
            assert_allclose(vec, sp_ref, **DP_TOL)
            assert np.all(vec <= direct + 2.5e-10 * (1.0 + np.abs(direct)))
        else:
            assert_allclose(vec, direct, **DP_TOL)
        checked_kinds[kind] += 1
    assert all(count > 0 for count in checked_kinds.values())

    # 2) pool_bounds replacement bounds take min(birth_values, replace_bounds) on single-cover samples
    # (v4.56 F065 tightens birth_values via copy_birth_bounds; valid since (P\{f}) U {q} <= P U {q}).
    _, pool_per_sample = forwards.pool_bounds(
        moves.pool_paths, offsets, lambda sums: np.ones(sums.shape, dtype=bool)
    )
    birth_vals = forwards.birth_values(moves.pool_paths, offsets)
    replace_checked = 0
    for (path_idx, column), vec in pool_per_sample.items():
        if column == 0:
            continue
        founder = column - 1
        single_mask = forwards.index[:, founder] >= 0
        if not np.any(single_mask):
            continue
        new_row = np.ascontiguousarray(moves.pool_paths[path_idx : path_idx + 1], dtype=np.int64)
        direct = move_bounds(
            *layout.arrays(),
            rows,
            penalties,
            total_bins,
            forwards.forward,
            forwards.index,
            forwards.excluded,
            forwards.second,
            forwards.pairs,
            new_row,
            founder,
            -1,
            sample_ids,
        )
        p_rep = rows.copy()
        p_rep[founder] = new_row[0]
        exact_r = panel_scores(layout, p_rep, penalties)
        expected_single = np.minimum(birth_vals[single_mask, path_idx], direct[single_mask])
        assert_allclose(vec[single_mask], expected_single, **DP_TOL)
        assert np.all(vec[single_mask] <= direct[single_mask] + 2.5e-10 * (1.0 + np.abs(direct[single_mask])))
        assert np.all(exact_r[single_mask] <= vec[single_mask] + 2.5e-10 * (1.0 + np.abs(vec[single_mask])))
        replace_checked += 1
    assert replace_checked > 0


@pytest.mark.method_unit("aj17")
@pytest.mark.parametrize(
    "k,founders_blk,bins_blk,samples",
    [
        (1, (3, 3, 3), (4, 5, 4), 6),
        (2, (3, 4, 3), (4, 5, 4), 8),
        (4, (4, 4, 4, 4), (4, 5, 4, 5), 8),
        (8, (4, 4, 4), (15, 16, 15), 6),
        (12, (4, 4, 4), (18, 18, 18), 5),
        # Multi-tile (> 64 bins/block) verifies 64-bin emission tiling in Pass 1, Pass 2 and _eval_local_block.
        (4, (4, 4, 4), (70, 72, 68), 5),
    ],
)
def test_p6a_structural_bounds_exhaustive_move_bounds_parity(k, founders_blk, bins_blk, samples):
    """Exhaustive P6a parity against move_bounds across K = 1, 2, 4, 8, 12, multi-tile blocks (> 64 bins),
    varying penalties, coldspots (pen = 0 and 37), multi-way exact ties, and founder-chunked calls."""
    rng = np.random.default_rng(44100 + k * 100 + sum(bins_blk))
    layout = random_layout(rng, samples, founders_blk, bins_blk, low=-4.0, high=2.0)
    if k >= 4:
        # Sample 0 has an exact multi-way tie across all states and bins.
        for b in range(len(bins_blk)):
            layout.block(b)[0, :, :] = 0.0
    total_bins = layout.total_bins
    penalties = rng.choice([0.0, 0.5, 4.0, 12.0, 37.0], size=total_bins).astype(np.float64)
    penalties[0] = 0.0
    # Ensure explicit coldspot (0.0) and high-penalty (37.0) edges are always present.
    penalties[1] = 0.0
    if total_bins > 2:
        penalties[2] = 37.0

    paths = set()
    while len(paths) < k:
        paths.add(tuple(int(rng.integers(0, f)) for f in founders_blk))
    rows = np.asarray(sorted(paths), dtype=np.int64)
    forwards = PanelForwards(layout, rows, penalties, total_bins)
    offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    sample_ids = np.arange(samples, dtype=np.int64)

    moves = Moves(rows, k + 1)
    moves.add_structural(layout.founders.tolist())
    moves.finish()
    n_moves = moves.kernel_moves - moves.pool_moves
    assert n_moves >= 2

    keep_all = lambda sums: np.ones(len(sums), dtype=bool)  # noqa: E731
    # Unchunked vs founder-chunked (limit forcing multiple founder chunks when k > 1).
    unchunked_sums, unchunked_per = structural_move_bounds(
        forwards, moves, moves.new_paths, offsets, keep_all, limit=n_moves + 1
    )
    chunk_limit = max(1, n_moves // 3)
    chunked_sums, chunked_per = structural_move_bounds(
        forwards, moves, moves.new_paths, offsets, keep_all, limit=chunk_limit
    )

    # Founder chunking preserves summed bounds, exact top-2 ordering, and top-2 gap well below meaningful scale.
    assert_allclose(chunked_sums, unchunked_sums, **DP_TOL)
    u_ord = np.argsort(-unchunked_sums, kind="stable")
    c_ord = np.argsort(-chunked_sums, kind="stable")
    assert int(c_ord[0]) == int(u_ord[0])
    assert int(c_ord[1]) == int(u_ord[1])
    gap_unchunked = float(unchunked_sums[u_ord[0]] - unchunked_sums[u_ord[1]])
    gap_chunked = float(chunked_sums[c_ord[0]] - chunked_sums[c_ord[1]])
    assert_allclose(gap_chunked, gap_unchunked, **DP_TOL)

    # Exhaustive per-sample verification: local/onesided == move_bounds; splice == splice_scores <= move_bounds.
    sp_table = splice_scores(layout, rows, penalties)
    ref_sums = np.empty(n_moves, dtype=np.float64)
    lo = moves.pool_moves
    for pos in range(n_moves):
        mv = lo + pos
        kind = int(moves.kind[mv])
        a = int(moves.first_removed[mv])
        b = int(moves.second_removed[mv])
        n1 = int(moves.first_new[mv])
        n2 = int(moves.second_new[mv])
        new_rows = (
            np.ascontiguousarray(moves.new_paths[[n1, n2]], dtype=np.int64)
            if n2 >= 0
            else np.ascontiguousarray(moves.new_paths[n1 : n1 + 1], dtype=np.int64)
        )
        direct = move_bounds(
            *layout.arrays(),
            rows,
            penalties,
            total_bins,
            forwards.forward,
            forwards.index,
            forwards.excluded,
            forwards.second,
            forwards.pairs,
            new_rows,
            a,
            b,
            sample_ids,
        )
        if kind == SPLICE:
            cut = int(moves.canonical[mv, 3])
            sp_ref = sp_table[:, cut - 1, pair_column(k, a, b)]
            assert_allclose(chunked_per[pos], sp_ref, **DP_TOL)
            assert np.all(chunked_per[pos] <= direct + 2.5e-10 * (1.0 + np.abs(direct)))
            ref_sums[pos] = float(sp_ref.sum())
        else:
            # Prefix+suffix reassociation vs forward-only move_bounds agrees within DP_TOL.
            assert_allclose(chunked_per[pos], direct, **DP_TOL)
            ref_sums[pos] = float(direct.sum())

    r_ord = np.argsort(-ref_sums, kind="stable")
    # Exact winner and exact second-best match reference, and top-2 gap agrees within DP_TOL.
    assert int(c_ord[0]) == int(r_ord[0])
    assert int(c_ord[1]) == int(r_ord[1])
    gap_ref = float(ref_sums[r_ord[0]] - ref_sums[r_ord[1]])
    assert_allclose(gap_chunked, gap_ref, **DP_TOL)


@pytest.mark.method_unit("aj17")
def test_p6a_structural_bounds_zero_local_moves_and_partial_tables():
    """P6a handles n_local == 0, splice-only tables, and onesided-only tables with exact move_bounds parity."""
    rng = np.random.default_rng(44199)
    samples = 6
    layout = random_layout(rng, samples, (4, 4, 4), (6, 7, 6), low=-4.0, high=2.0)
    rows = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]], dtype=np.int64)
    penalties = rng.choice([0.0, 2.0, 37.0], size=layout.total_bins).astype(np.float64)
    penalties[0] = 0.0
    forwards = PanelForwards(layout, rows, penalties, layout.total_bins)
    offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    sample_ids = np.arange(samples, dtype=np.int64)

    # 1. n_local == 0 with both onesided and splice moves
    lm_empty = np.zeros((0, 4), dtype=np.int64)
    os_tab = np.full((4, 4, 3), -1, dtype=np.int64)
    sp_tab = np.full((4, 4, 3), -1, dtype=np.int64)
    os_tab[0, 1, 1] = 0
    os_tab[2, 3, 2] = 1
    sp_tab[0, 1, 2] = 2
    sp_tab[1, 3, 1] = 3
    active = np.array([True, False, True, False], dtype=np.bool_)
    got = structural_bounds(
        *layout.arrays(),
        rows,
        penalties,
        layout.total_bins,
        forwards.forward,
        forwards.index,
        forwards.excluded,
        forwards.second,
        forwards.pairs,
        offsets,
        active,
        lm_empty,
        os_tab,
        sp_tab,
        4,
    )
    sp_table = splice_scores(layout, rows, penalties)
    expected_specs = [
        (np.array([[0, 1, 1]], np.int64), 0, -1, None),
        (np.array([[2, 2, 3]], np.int64), 2, -1, None),
        (np.array([[0, 0, 1], [1, 1, 0]], np.int64), 0, 1, 2),
        (np.array([[1, 3, 3], [3, 1, 1]], np.int64), 1, 3, 1),
    ]
    for col, (nr, a, b, cut) in enumerate(expected_specs):
        ref = move_bounds(
            *layout.arrays(),
            rows,
            penalties,
            layout.total_bins,
            forwards.forward,
            forwards.index,
            forwards.excluded,
            forwards.second,
            forwards.pairs,
            nr,
            a,
            b,
            sample_ids,
        )
        if cut is not None:
            assert_allclose(got[:, col], sp_table[:, cut - 1, pair_column(4, a, b)], **DP_TOL)
            assert np.all(got[:, col] <= ref + 2.5e-10 * (1.0 + np.abs(ref)))
        else:
            assert_allclose(got[:, col], ref, **DP_TOL)

    # 2. Splice-only chunk (active all False, n_local == 0, onesided all -1)
    sp_only = np.full((4, 4, 3), -1, dtype=np.int64)
    sp_only[0, 2, 1] = 0
    got_sp = structural_bounds(
        *layout.arrays(),
        rows,
        penalties,
        layout.total_bins,
        forwards.forward,
        forwards.index,
        forwards.excluded,
        forwards.second,
        forwards.pairs,
        offsets,
        np.zeros(4, dtype=np.bool_),
        lm_empty,
        np.full((4, 4, 3), -1, dtype=np.int64),
        sp_only,
        1,
    )
    ref_sp = move_bounds(
        *layout.arrays(),
        rows,
        penalties,
        layout.total_bins,
        forwards.forward,
        forwards.index,
        forwards.excluded,
        forwards.second,
        forwards.pairs,
        np.array([[0, 2, 2], [2, 0, 0]], np.int64),
        0,
        2,
        sample_ids,
    )
    assert_allclose(got_sp[:, 0], sp_table[:, 0, pair_column(4, 0, 2)], **DP_TOL)
    assert np.all(got_sp[:, 0] <= ref_sp + 2.5e-10 * (1.0 + np.abs(ref_sp)))


@pytest.mark.method_unit("aj03")
def test_minimum_switches_matches_exact_enumeration_under_nonuniform_penalties():
    layout = random_layout(np.random.default_rng(44003), 3, [2, 2], [2, 2], low=-3.0, high=3.0)
    rows = np.array([[0, 0], [1, 1]], dtype=np.int64)
    penalties = np.array([0.0, 1.5, 9.0, 0.75], dtype=np.float64)
    # Build (S, 3, 4) emission array
    em = np.concatenate([layout.block(0), layout.block(1)], axis=2)
    all_seq = np.array(list(itertools.product(range(3), repeat=4)))
    # Packed codes 0, 1, 2 are {0, 0}, {0, 1}, {1, 1}: their difference is the number of homologues that change.
    diffs = np.abs(np.diff(all_seq, axis=1)).astype(np.float64)
    pen_cost = diffs @ penalties[1:]
    sw_counts = diffs.sum(axis=1).astype(np.int64)
    scores = em[:, all_seq, np.arange(4)].sum(axis=-1) - pen_cost[None, :]
    best = scores.max(axis=1)
    # Exact tie detection for integer/clean float combinations; allow 1e-12 for summation-order ties.
    expected_min = np.array([int(sw_counts[scores[s] >= best[s] - 1e-12].min()) for s in range(3)], dtype=np.int64)
    assert_allclose(panel_scores(layout, rows, penalties), best, **DP_TOL)
    assert_array_equal(minimum_switches(*layout.arrays(), rows, penalties, 3), expected_min)


@pytest.mark.method_unit("aj12")
def test_end_to_end_join_search_recovers_truth_and_uses_unscaled_exploratory_penalties():
    task, evidence, truth = design(44009, blocks=4, sites=20, samples=50, founders=4, decoys=1)
    search = search_for(task, evidence)
    assert search.base_penalty.shape == (search.total_bins,)
    assert search.penalty.shape == (search.total_bins,)
    assert search.base_penalty[0] == 0.0 and search.penalty[0] == 0.0
    lf = length_factor(
        search.binning.span_morgans,
        search.config.length_reference_morgans,
        n_sites=search.binning.total_sites,
        reference_sites=search.config.length_reference_sites,
    )
    assert_allclose(search.penalty, search.base_penalty * lf, **DP_TOL)
    # Exploratory painting multiplies base_penalty by EXPLORATORY_PENALTY_FRACTION without length_factor.
    assert_allclose(
        EXPLORATORY_PENALTY_FRACTION * search.base_penalty,
        0.5 * search.base_penalty,
        **DP_TOL,
    )
    record = run_join(task, evidence)
    assert [tuple(int(x) for x in row) for row in record.rows] == truth


# ---------------------------------------------------------------------------
# 4. hierarchy/costs.py Morgan-binned memory & K=30 scaling
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("u17")
def test_costs_scale_with_morgan_bins_at_k30_without_2000_bin_cap():
    # Match Wave 0B Check 3 Part C geometry: K=30, S=200, 10 blocks, 1.5 M total span, 170k sites.
    # At max_bin_morgans = 0.0005 M -> 3,000 bins (no 2,000-bin cap!), doubling span to 3.0 M doubles
    # Morgan bins to 6,000 and increases batch_memory_bytes proportionally.
    def make_k30_task(rate_cm_per_mb: float) -> JoinTask:
        gm = ChromosomeGeneticMap("k30", default_rate_cm_per_mb=rate_cm_per_mb)
        prepared = []
        components = []
        sites_per_block = 17_000
        bp_per_block = 3_000_000  # 10 blocks * 3 Mb = 30 Mb -> 1.5 M at 5 cM/Mb, 3.0 M at 10 cM/Mb
        for b in range(10):
            # Lightweight 1-row stub with 30-founder component row table (costs.py only reads sites, positions, founders)
            pos = np.linspace(b * bp_per_block, (b + 1) * bp_per_block - 100, sites_per_block, dtype=np.int64)
            prepared.append(
                PreparedPanel(
                    b,
                    b * sites_per_block,
                    pos,
                    np.ones(sites_per_block, dtype=bool),
                    np.zeros((1, sites_per_block), dtype=np.int8),
                    np.zeros((1, sites_per_block), dtype=np.int8),
                    np.full((1, sites_per_block), 0.5, dtype=np.float64),
                    np.ones((1, sites_per_block), dtype=np.float64),
                )
            )
            components.append(FounderComponent(b, b + 1, np.zeros((30, 1), dtype=np.int32)))
        settings = JoinSettings(
            LinkerParameters(),
            JoinParameters(),
            CountRuleParameters(),
            0.5,
            False,
            gm,
        )
        return JoinTask(0, tuple(components), tuple(prepared), np.arange(200, dtype=np.int64), settings)

    task_15m = make_k30_task(5.0)   # 1.5 M -> ~3,000 bins
    task_30m = make_k30_task(10.0)  # 3.0 M -> ~6,000 bins
    task_cold = make_k30_task(0.0)  # 0.0 M -> 10 bins (1 per block)

    mem_15m = batch_memory_bytes(task_15m)
    mem_30m = batch_memory_bytes(task_30m)
    mem_cold = batch_memory_bytes(task_cold)

    # Wave 0B measured 2.64 GB peak HWM at K=30, S=200, 1.5 M; the working-set upper estimate must cover it.
    assert mem_15m > 2.64 * 1024**3
    # Dropping the 2,000-bin cap means 3.0 M (6,000 bins) reserves significantly more RAM than 1.5 M (3,000 bins).
    assert mem_30m > mem_15m + 2.0 * 1024**3
    # A 0 cM coldspot collapses to 1 bin per block and reserves far less than a recombining chromosome.
    assert mem_cold < mem_15m - 2.0 * 1024**3
    assert batch_threads(task_15m) >= 1 and batch_threads(task_cold) >= 1

    # Strict upper bound check: morgan_bin_count_bound >= actual morgan_join_bins bin count across edge cases.
    gm = ChromosomeGeneticMap("bound", default_rate_cm_per_mb=5.0)
    for n_sites, step_bp in [(1, 100), (3, 10_000), (5, 5_000), (50, 1_000), (200, 500)]:
        pos = np.arange(n_sites, dtype=np.int64) * step_bp
        blk = SimpleNamespace(positions=pos, founders=4)
        binning = morgan_join_bins((blk,), gm, max_bin_morgans=0.0005)
        span = float(gm.interval_morgans(int(pos[0]), int(pos[-1])))
        bound = morgan_bin_count_bound(span, n_sites, 0.0005)
        assert bound >= binning.bin_counts[0]


# ---------------------------------------------------------------------------
# 5. Kernel overload declaration completeness check
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj02")
def test_join_kernels_compile_only_declared_overloads():
    """Exercising all join kernels on supported inputs (including frozen JoinInputs) compiles only declared overloads."""
    from haplotype_reconstruction.core.kernels import declarations

    # Run a realistic search (which exercises _binned_log_emissions, forward, score_samples, paint,
    # minimum_switches, forward_covers, single_exclusions, move_bounds, structural_bounds, birth_bounds,
    # replace_bounds, prefix_scores, block_restart_scores, score_splices, and pair_segments).
    task, evidence, _ = design(44030, blocks=4, sites=16, samples=24, founders=4, decoys=1, recomb=0.25)
    run_join(task, evidence, report_switches=True)

    # Also exercise both segment (short span) and anchor-grouped (long span) paths in structural_bounds
    # plus explicit prune=False in pair_segment_dp.
    for bins_blk in ([3, 3, 3], [20, 22, 24]):
        rng = np.random.default_rng(44031 + sum(bins_blk))
        layout = random_layout(rng, 4, [4, 4, 4], bins_blk)
        rows = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [0, 1, 2], [1, 2, 3]], dtype=np.int64)
        pen = np.array([0.0] + [1.5] * (layout.total_bins - 1), dtype=np.float64)
        forwards = PanelForwards(layout, rows, pen, layout.total_bins)
        moves = Moves(rows, len(rows))
        moves.add_structural(layout.founders.tolist())
        moves.finish()
        lower_bounds(
            moves, forwards, float(panel_scores(layout, rows, pen).sum()), lambda x: np.asarray(x, np.int64), layout.offsets[:-1]
        )
    splice_scores(layout, rows, pen)
    offs = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    structural_move_bounds(forwards, moves, moves.new_paths, offs, lambda sums: np.ones(len(sums), dtype=bool))
    sp_tab = np.full((len(rows), len(rows), rows.shape[1]), -1, dtype=np.int64)
    sp_tab[0, 1, 1] = 0
    structural_bounds(
        *layout.arrays(),
        rows,
        pen,
        layout.total_bins,
        forwards.forward,
        forwards.index,
        forwards.excluded,
        forwards.second,
        forwards.pairs,
        offs,
        np.zeros(len(rows), dtype=np.bool_),
        np.zeros((0, 4), dtype=np.int64),
        np.full((len(rows), len(rows), rows.shape[1]), -1, dtype=np.int64),
        sp_tab,
        1,
    )

    first, second = pair_lists(np.ones(4, np.bool_))
    em = rng.normal(size=(5, len(first)))
    pair_segment_dp(em, first, second, np.array([0], np.int64), np.array([1], np.int64), pen[:5], False)

    undeclared = []
    for decl in declarations():
        if not decl.module.startswith("haplotype_reconstruction.science.assembly.join."):
            continue
        compiled = set(decl.dispatcher.signatures)
        declared = set(decl.overloads)
        extra = compiled - declared
        if extra:
            undeclared.append((f"{decl.module}.{decl.function}", [str(s) for s in extra]))
    assert not undeclared, f"Join kernels compiled undeclared overloads: {undeclared}"
