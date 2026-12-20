"""v4.53.0 Tier-3A Discontinuity Smoothing tests for discovery (G2: 10 discovery IDs).

Covers:
  D04-01, D04-08, D04-09, D04-35: O(L) mirror-symmetric smooth global DP in blocks.partition_blocks
  D04-02: Unified weighted landmark K=1 seed clustering across N=256 -> 257 (no regime switch)
  D04-03: Unified weighted diameter-respecting residual clustering across size=256 -> 257
  D04-10: Noise-band symmetric direction tie-breaking in presentation.block_presentation
  D04-12: Exact tiled BLAS second-moment centrality (no 1 << 20 sketch cliff)
  D04-15: Exact sparse-carrier switching-Viterbi death_drop_costs across all K (no K=24 -> 25 cliff)
  D04-16: Fixed-seed GW starts (no CRC-32 hash avalanche), smooth SDP sweeps, rounded positive binned graph
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import _discovery_builders as B
from haplotype_reconstruction.science.discovery import blocks, landmarks, moves, presentation, residual_births
from haplotype_reconstruction.science.discovery.fixed_k import assign as fk_assign
from haplotype_reconstruction.science.discovery.fixed_k import fit as fk_fit
from haplotype_reconstruction.science.discovery.parameters import (
    BlockPartitionParameters,
    FixedKModelParameters,
    ResidualBirthParameters,
)
from haplotype_reconstruction.science.discovery.residual_births import HALF_BAND

FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# D04-01, D04-08, D04-09, D04-35: Smooth global DP block partitioning
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di01")
def test_d04_01_08_09_35_partition_blocks_local_perturbation_no_peeling_cascade():
    """Perturbing a single interior site's info perturbs only local block boundaries, not the whole contig,
    and respects exact mirror symmetry and min_sites across extreme gaps."""
    n = 1500
    pos = np.arange(n, dtype=np.int64) * 100
    m = np.linspace(0.0, 0.075, n, dtype=np.float64)  # 7.5 cM -> ~30 blocks of 0.25 cM
    info_base = np.full(n, 0.6, dtype=np.float64)
    disc = np.ones(n, dtype=bool)
    params = BlockPartitionParameters()

    base = blocks.partition_blocks(pos, m, info_base, disc, params)
    # Perturb info near the start (site 10): greedy inward peeling cascaded across the entire contig;
    # global DP absorbs the change locally so distant interior/right boundaries stay identical!
    info_pert = info_base.copy()
    info_pert[10] = 0.0
    pert = blocks.partition_blocks(pos, m, info_pert, disc, params)

    base_cuts = set(base[:-1, 1].tolist())
    pert_cuts = set(pert[:-1, 1].tolist())
    far_base = {c for c in base_cuts if c > 400}
    far_pert = {c for c in pert_cuts if c > 400}
    assert far_base == far_pert

    # Exact mirror symmetry on asymmetric desert + info profile.
    rng = np.random.default_rng(45301)
    gaps = rng.uniform(1e-5, 2e-4, size=n - 1)
    gaps[300] = 0.025  # soft desert
    gaps[950] = 0.065  # hard desert
    m_asym = np.concatenate([[0.0], np.cumsum(gaps)])
    info_asym = rng.uniform(0.1, 1.4, size=n)
    fwd = blocks.partition_blocks(pos, m_asym, info_asym, disc, params)
    rev = blocks.partition_blocks(
        pos[-1] - pos[::-1], m_asym[-1] - m_asym[::-1], info_asym[::-1].copy(), disc, params
    )
    assert_array_equal(fwd, n - rev[::-1, ::-1])
    assert np.all(fwd[:, 1] - fwd[:, 0] >= params.min_sites)
    assert np.all(fwd[:, 1] - fwd[:, 0] <= params.max_sites)


# ---------------------------------------------------------------------------
# D04-02: Unified weighted landmark K=1 seed clustering across N=256 -> 257
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di12", "di13")
def test_d04_02_soft_cluster_seeds_continuous_across_256_to_257():
    """Adding 1 sample crossing landmark_budget (256 -> 257) causes no clustering regime switch."""
    rng = np.random.default_rng(45302)
    length = 24
    f0 = np.zeros(length, dtype=np.int64)
    f1 = np.ones(length, dtype=np.int64)
    f2 = np.array([0, 1] * (length // 2), dtype=np.int64)
    base_rows = np.vstack([f0, f1, f2])
    # Build 257 noisy samples belonging to 3 well-separated founder clusters.
    labels_true = np.repeat([0, 1, 2], [90, 90, 77])
    gl = np.empty((257, length, 3), dtype=np.float64)
    for i, c in enumerate(labels_true):
        p = np.where(2 * base_rows[c][:, None] == np.arange(3), 0.90, 0.05)
        jitter = rng.uniform(0.0, 0.01, size=(length, 3))
        p = p + jitter
        gl[i] = p / p.sum(axis=1, keepdims=True)

    seeds_256 = moves._soft_cluster_seeds(gl[:256], n_seeds=8, min_cluster_size=4, landmark_budget=256)
    seeds_257 = moves._soft_cluster_seeds(gl[:257], n_seeds=8, min_cluster_size=4, landmark_budget=256)
    set_256 = {r.astype(np.int8).tobytes() for r in seeds_256}
    set_257 = {r.astype(np.int8).tobytes() for r in seeds_257}
    assert set_256 == set_257
    for true_row in base_rows:
        assert true_row.astype(np.int8).tobytes() in set_257

    # Duplicate multiplicity preservation: 2 distinct rows repeated 10 times each -> 2 clusters, not 0!
    dup_gl = np.vstack([np.tile(gl[0:1], (10, 1, 1)), np.tile(gl[90:91], (10, 1, 1))])
    dup_groups, _ = landmarks.seed_groups(dup_gl, budget=256, min_cluster_size=4)
    assert len(dup_groups) == 2
    assert {tuple(g.tolist()) for g in dup_groups} == {tuple(range(10)), tuple(range(10, 20))}


# ---------------------------------------------------------------------------
# D04-03: Unified weighted diameter-respecting residual clustering across 256 -> 257
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di12", "di18")
def test_d04_03_residual_pool_groups_smooth_across_256_to_257_and_respects_diameter():
    """Crossing landmark_budget=256->257 stays on one unified route and never lifts diameter violations."""
    length = 100
    # 257 records in 2 tight clusters (internal Hamming <= 0.04, inter-cluster Hamming = 0.50).
    c0 = np.zeros((130, length), dtype=np.int8)
    c1 = np.ones((127, length), dtype=np.int8)
    for i in range(130):
        c0[i, i % 4] = 1
    for i in range(127):
        c1[i, i % 4] = 0
    calls = np.vstack([c0, c1])
    cfg = ResidualBirthParameters(landmark_budget=256, max_cluster_hamming=0.10)
    g256, ov256, _ = residual_births._residual_pool_groups(None, calls[:256], None, 10, cfg, {}, {})
    g257, ov257, _ = residual_births._residual_pool_groups(None, calls[:257], None, 10, cfg, {}, {})
    assert not ov256 and not ov257
    # Both recover the exact 2 clusters (cluster 0 identical, cluster 1 grows smoothly by record 256).
    sets256 = {frozenset(g) for g in g256}
    sets257 = {frozenset(g) for g in g257}
    assert frozenset(range(130)) in sets256 and frozenset(range(130)) in sets257
    assert frozenset(range(130, 256)) in sets256 and frozenset(range(130, 257)) in sets257


# ---------------------------------------------------------------------------
# D04-10: Noise-immune direction tie-breaking in block_presentation
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di01")
def test_d04_10_presentation_direction_immune_to_ulp_noise_and_mirror_exact():
    """1-ULP or sub-HALF_BAND perturbation on a palindromic block must not flip reversed_sites."""
    ref = np.array([0.90, 0.08, 0.02], dtype=np.float64)
    alt = np.array([0.02, 0.08, 0.90], dtype=np.float64)
    gl = np.array([[ref, alt, alt, ref], [alt, ref, ref, alt]], dtype=np.float64)
    obs = np.ones((2, 4), dtype=bool)
    iv = np.array([0.001, 0.002, 0.001], dtype=np.float64)

    base = presentation.block_presentation(gl, obs, intervals=iv)
    assert base.reversed_sites is False

    # Perturb site 0 by 1e-12 (<< HALF_BAND) and interval 0 by 1e-15 (<< 1e-11): direction stays stable!
    gl_eps = gl.copy()
    gl_eps[0, 0, 0] += 1e-12
    gl_eps[0, 0, 2] -= 1e-12
    iv_eps = iv.copy()
    iv_eps[0] += 1e-15
    assert presentation.block_presentation(gl_eps, obs, intervals=iv_eps).reversed_sites is False

    # Decisive asymmetry (> HALF_BAND) flips cleanly and is strictly mirror-antisymmetric.
    gl_asym = gl.copy()
    gl_asym[0, 0] = [0.95, 0.04, 0.01]
    assert abs(gl_asym[0, 0, 0] - gl_asym[0, 3, 0]) > HALF_BAND
    p_fwd = presentation.block_presentation(gl_asym, obs, intervals=iv)
    p_rev = presentation.block_presentation(
        np.ascontiguousarray(gl_asym[:, ::-1]), np.ascontiguousarray(obs[:, ::-1]), intervals=iv[::-1]
    )
    assert p_fwd.reversed_sites != p_rev.reversed_sites


# ---------------------------------------------------------------------------
# D04-12: Exact tiled centrality (no 1 << 20 sketch cliff)
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di12")
def test_d04_12_centrality_exact_across_1m_cell_threshold():
    """Crossing 1 << 20 cells uses exact tiled BLAS (no jump to Rademacher sketch)."""
    rng = np.random.default_rng(45312)
    l_sites = 512
    # u = 2048 -> 1,048,576 cells (<= 1<<20); u = 2049 -> 1,049,088 (> 1<<20).
    x = rng.choice([-1.0, 0.0, 1.0], size=(2049, l_sites))
    counts = np.ones(2049, dtype=np.int64)
    cand = np.arange(32, dtype=np.int64)

    got_below = landmarks._second_moment_centrality_signed(x[:2048], counts[:2048], cand)
    got_above = landmarks._second_moment_centrality_signed(x, counts, cand)
    # Exact mathematical formula on both sides (zero random-sketch error!).
    w_above = counts / counts.sum()
    dots = x[cand] @ x.T
    ref_above = ((dots * dots) @ w_above) / float(l_sites * l_sites)
    assert_allclose(got_above, ref_above, **FLOAT_TOL)
    # Adding 1 row out of 2049 shifts c2 smoothly by O(1/2049), never a sketch jump!
    assert float(np.max(np.abs(got_above - got_below))) < 1e-3


# ---------------------------------------------------------------------------
# D04-15: Exact switching-Viterbi death_drop_costs at K=24, 25, 30
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di14", "di18")
@pytest.mark.parametrize("k", [24, 25, 30])
def test_d04_15_death_drop_costs_matches_exact_switching_viterbi_across_k(k: int):
    """death_drop_costs equals exact switching-Viterbi assign() NLL for every deletion across K=24, 25, 30."""
    rng = np.random.default_rng(45315 + k)
    n, length = 12, 30
    founders = B.distinct_rows(rng, k, length)
    # Create switching samples (first half from founder 0/1, second half from founder 2/3) to exercise multi-bin DP.
    gl = np.full((n, length, 3), 0.02, dtype=np.float64)
    for s in range(n):
        a0, b0 = s % k, (s + 1) % k
        a1, b1 = (s + 2) % k, (s + 3) % k
        g_l = founders[a0, :15] + founders[b0, :15]
        g_r = founders[a1, 15:] + founders[b1, 15:]
        gl[s, np.arange(15), g_l] = 0.96
        gl[s, 15 + np.arange(15), g_r] = 0.96
    obs = np.ones((n, length), dtype=bool)
    gaps = np.full(length - 1, 1e-5, dtype=np.float64)
    gaps[14] = 0.002  # force multi-bin HMM with real switching
    ws = fk_fit.prepare_workspace(
        gl, obs, FixedKModelParameters(), bin_reset=0.001, intervals=gaps, unknown_copy_mass=0.02
    )
    assert ws.n_bins >= 2

    got = fk_assign.death_drop_costs(ws, founders)
    for r in range(k):
        _, c_ref, _ = fk_assign.assign(ws, np.delete(founders, r, axis=0))
        assert_allclose(got[r], float(c_ref.sum()), **FLOAT_TOL)


# ---------------------------------------------------------------------------
# D04-16: Fixed-seed GW starts, smooth SDP sweeps, rounded positive binned graph
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di15")
def test_d04_16_gauge_cut_no_crc32_avalanche_and_binned_graph_no_zeroing():
    """Small edge weight change causes no CRC-32 seed jump; tiny positive edges are never zeroed."""
    k = 10
    w = np.zeros((k, k), dtype=np.int64)
    for i in range(k // 2):
        for j in range(k // 2, k):
            w[i, j] = w[j, i] = 100
    # Clear bipartite graph: ±1 weight tweak must preserve identical optimal cut (no CRC-32 RNG scramble!).
    w_pert = w.copy()
    w_pert[0, k - 1] = w_pert[k - 1, 0] = 101
    starts_base = moves._gauge_cut_starts(w, planes=8)
    starts_pert = moves._gauge_cut_starts(w_pert, planes=8)
    assert len(starts_base) > 0 and len(starts_pert) > 0
    assert [s.tolist() for s in starts_base] == [s.tolist() for s in starts_pert]

    # Tiny positive edge (< 1/64 of total_sites) in _assignment_graph_binned stays >= 1 (no zeroing / jump!).
    bin_starts = np.array([0, 1, 1000], dtype=np.int64)
    bin_stops = np.array([1, 1000, 1001], dtype=np.int64)
    seg_offsets = np.array([0, 2], dtype=np.int32)
    seg_bstart = np.array([0, 1], dtype=np.int32)
    seg_bstop = np.array([1, 3], dtype=np.int32)
    seg_a = np.array([0, 1], dtype=np.int16)
    seg_b = np.array([2, 3], dtype=np.int16)
    for arr in (bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b):
        arr.setflags(write=False)
    gw = moves._assignment_graph_binned(4, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b)
    # Pair (0, 2) spans 1/1001 sites (< 1/64) and must keep positive weight 1, not collapse to 0!
    assert gw[0, 2] >= 1 and gw[1, 3] > gw[0, 2]
    assert gw[0, 2] == 1 and gw[1, 3] == 1000
    assert math.gcd(int(gw[0, 2]), int(gw[1, 3])) == 1

@pytest.mark.method_unit("di12", "di18")
def test_non_anchors_and_missing_duplicates_obey_the_full_diameter():
    calls = np.zeros((3, 100), dtype=np.int8)
    calls[1, :10] = 1
    calls[2, 10:20] = 1
    cfg = ResidualBirthParameters(landmark_budget=1, max_cluster_hamming=0.1)
    groups, _, _ = landmarks.residual_groups(calls, 1, 10, cfg)
    assert all(not {1, 2}.issubset(g) for g in groups)
    for known in [0, 2]:
        masked = np.full_like(calls, -1)
        masked[:, :known] = 0
        assert not landmarks.residual_groups(masked, 1, 10, cfg)[0]
    # Record indices still refer to the input even when descriptors are excluded.
    calls[0] = -1
    calls[2] = calls[1]
    assert landmarks.residual_groups(calls, 1, 10, cfg)[0] == ((1, 2),)


@pytest.mark.method_unit("di01")
def test_target_pitch_at_different_densities_and_near_mirror_tie():
    for markers in (10, 45, 200):
        n = 40 * markers
        spans = blocks.partition_blocks(np.arange(n), np.arange(n)*0.0025/markers, np.full(n, 4.), np.ones(n, bool))
        assert len(spans) == 40
    x = np.linspace(0., 1., 805)**2 * 2.5e-12
    fwd = blocks.partition_blocks(np.arange(805), x, np.full(805, 0.8), np.ones(805, bool))
    rev = blocks.partition_blocks(np.arange(805), x[-1]-x[::-1], np.full(805, 0.8), np.ones(805, bool))
    assert len(fwd) == 2
    assert_array_equal(fwd, 805-rev[::-1, ::-1])


@pytest.mark.method_unit("di12", "di18")
def test_one_incompatible_outlier_does_not_veto_all_lifted_records():
    calls = np.zeros((8, 10), dtype=np.int8)
    calls[np.arange(2, 7), np.arange(5)] = 1
    calls[7, 5:7] = 1
    cfg = ResidualBirthParameters(landmark_budget=1, max_cluster_hamming=0.2)
    for x in (calls, 1 - calls, calls[:, ::-1]):
        for order in (np.arange(8), np.arange(7, -1, -1)):
            groups, overflow, stats = landmarks.residual_groups(x[order], 1, 1, cfg)
            assert not overflow
            assert stats["diameter_excluded_memberships"] == 1
            assert len(groups) == 1
            assert sorted(order[list(groups[0])]) == list(range(7))


@pytest.mark.method_unit("di14")
def test_tied_deletions_keep_an_optimal_surviving_path_including_unknowns():
    rng = np.random.default_rng(453316)
    k, length = 8, 40
    rows = B.distinct_rows(rng, k // 2, length)
    panel = np.repeat(rows, 2, axis=0)
    gl = rng.dirichlet([.2, .2, .2], size=(12, length))
    observed = rng.random(gl.shape[:2]) > .25
    observed[:, 0] = True
    for background in (0.02, 0.85):
        ws = fk_fit.prepare_workspace(
            gl, observed, FixedKModelParameters(), bin_reset=.001,
            intervals=np.full(length - 1, .001), unknown_copy_mass=background,
        )
        got = fk_assign.death_drop_costs(ws, panel)
        for omitted in range(k):
            _, score, _ = fk_assign.assign(ws, np.delete(panel, omitted, axis=0))
            assert_allclose(got[omitted], score.sum(), **FLOAT_TOL)
