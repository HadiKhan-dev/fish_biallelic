"""H2 pure site-information and genetic-map block partitioning tests (Release 4.40.0).

Covers:
- Bit-exact 0/1 REF/ALT swap invariance of site_information and partition_blocks.
- Zero mutual information on degenerate sites (all 0/0, all 1/1, fixed 0/1 paralogs, uniform GLs, unobserved).
- Exact reference formula agreement on random cohort/GL inputs.
- Wave 0A Catch #1: D_hard = 5.0 cM pre-split with narrower-gap < M_min orphan absorption
  (TroMau chr3-like 2-stray-SNP before a 9.67 cM desert trap).
- Wave 0A Catch #1: D_soft = 2.0 cM gated strictly by cum_info >= 0.5 * I_min
  (suite_equiv-like 2.5 cM Poisson gap).
- M_max = 800 coldspot cap and under-powered tail balancing.
- Exact mirror symmetry under coordinate reversal (sub-1e-12 ULP snap).
- Non-discovery genetic-midpoint boundary assignment and contiguous full-contig coverage.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.discovery.blocks import partition_blocks, site_information
from haplotype_reconstruction.science.discovery.parameters import BlockPartitionParameters

pytestmark = pytest.mark.method_unit("di01")

# Information sums over ~50 samples: 1e-9 relative / 1e-10 absolute is far above float rounding
# and far below the 25-nat information target.
INFO_TOL = dict(rtol=1e-9, atol=1e-10)


def _reference_site_info(likelihoods, observed, cohort, active=None, discovery=None):
    """Pure-Python reference for I_bar_j = (N_obs / N_act) * [H(p_bar_j) - mean_{obs} H(p_s,j)]."""
    n, length, _ = likelihoods.shape
    act_idx = np.arange(n) if active is None else np.flatnonzero(active)
    n_act = len(act_idx)
    out = np.zeros(length, dtype=np.float64)
    if n_act == 0:
        return out

    def entropy(p0, p1, p2):
        h = 0.0
        for p in (p0, p1, p2):
            if p > 0.0:
                h -= p * math.log(p)
        return h

    for j in range(length):
        if discovery is not None and not discovery[j]:
            continue
        p0_sum = p1_sum = p2_sum = 0.0
        h_sum = 0.0
        n_obs = 0
        q0 = float(cohort[j, 0])
        q1 = float(cohort[j, 1])
        q2 = float(cohort[j, 2])
        for s in act_idx:
            if not observed[s, j]:
                continue
            a0 = q0 * float(likelihoods[s, j, 0])
            a1 = q1 * float(likelihoods[s, j, 1])
            a2 = q2 * float(likelihoods[s, j, 2])
            z = (a0 + a2) + a1
            if z <= 0.0:
                p0, p1, p2 = q0, q1, q2
            else:
                p0, p1, p2 = a0 / z, a1 / z, a2 / z
            p0_sum += p0
            p1_sum += p1
            p2_sum += p2
            h_sum += entropy(p0, p1, p2)
            n_obs += 1
        if n_obs > 0:
            mi = (n_obs / n_act) * (entropy(p0_sum / n_obs, p1_sum / n_obs, p2_sum / n_obs) - h_sum / n_obs)
            out[j] = 0.0 if mi < 1e-12 else mi
    return out


def test_site_information_matches_reference_and_is_bit_exact_under_allele_swap():
    rng = np.random.default_rng(42)
    n, length = 32, 80
    gl = rng.dirichlet((0.6, 0.6, 0.6), (n, length))
    obs = rng.random((n, length)) > 0.15
    gl[~obs] = 1.0 / 3.0
    cohort = np.ascontiguousarray(rng.dirichlet((1.5, 1.5, 1.5), length), dtype=np.float64)
    disc = rng.random(length) > 0.1
    active = rng.random(n) > 0.1

    info = site_information(gl, obs, cohort, active_samples=active, discovery_sites=disc)
    ref = _reference_site_info(gl, obs, cohort, active=active, discovery=disc)
    np.testing.assert_allclose(info, ref, **INFO_TOL)
    assert np.all(info >= 0.0)
    assert np.all(info <= math.log(3.0) + 1e-12)
    assert np.all(info[~disc] == 0.0)  # exact by construction: non-discovery sites skipped

    # REF/ALT (0/1) swap must be bit-for-bit identical by symmetric (a0 + a2) + a1 construction.
    swapped = site_information(
        np.ascontiguousarray(gl[..., ::-1]),
        obs,
        np.ascontiguousarray(cohort[..., ::-1]),
        active_samples=active,
        discovery_sites=disc,
    )
    np.testing.assert_array_equal(info, swapped)  # exact by construction: symmetric 0/2 summation


def test_site_information_is_exact_zero_on_degenerate_and_fixed_het_paralog_sites():
    n = 20
    # 5 sites: all 0/0, all 1/1, fixed 0/1 paralog, all uniform GL, all unobserved.
    gl = np.empty((n, 5, 3), dtype=np.float64)
    gl[:, 0] = [1.0, 1e-9, 1e-9]
    gl[:, 1] = [1e-9, 1e-9, 1.0]
    gl[:, 2] = [1e-9, 1.0, 1e-9]  # fixed het paralog across every sample
    gl[:, 3] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    gl[:, 4] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    gl /= gl.sum(axis=-1, keepdims=True)
    obs = np.ones((n, 5), dtype=bool)
    obs[:, 4] = False
    cohort = np.tile(np.array([0.25, 0.5, 0.25], dtype=np.float64), (5, 1))

    info = site_information(gl, obs, cohort)
    # Exact zero by construction via sub-1e-12 zero-snap on identical posteriors.
    np.testing.assert_array_equal(info, np.zeros(5, dtype=np.float64))

    # A polymorphic segregating site (half 0/0, half 1/1) has high information (~log 2).
    gl_poly = np.empty((n, 1, 3), dtype=np.float64)
    gl_poly[: n // 2, 0] = [1.0, 1e-9, 1e-9]
    gl_poly[n // 2 :, 0] = [1e-9, 1e-9, 1.0]
    gl_poly /= gl_poly.sum(axis=-1, keepdims=True)
    info_poly = site_information(gl_poly, np.ones((n, 1), dtype=bool), np.array([[0.25, 0.5, 0.25]]))
    assert info_poly[0] > 0.65


def test_hard_desert_pre_split_absorbs_stray_orphans_into_narrower_gap():
    """Wave 0A Catch #1 (TroMau chr3 trap): 2 stray SNPs before a 9.67 cM hard desert must NEVER
    form a 2-SNP orphan block; they absorb into whichever adjacent segment has the narrower gap."""
    # Rate = 10 cM/Mb = 1e-7 M/bp -> 1 cM = 100,000 bp.
    gmap = ChromosomeGeneticMap("chr3", default_rate_cm_per_mb=10.0)
    # Segment A: 20 SNPs at 0..0.19 cM (0..19,000 bp), each with 2.0 nats info (total 40 nats).
    seg_a = np.arange(20, dtype=np.int64) * 1_000
    # 2 stray SNPs separated from A by 6.0 cM (hard desert!) and from B by 9.67 cM (wider hard desert!).
    stray = np.array([620_000, 621_000], dtype=np.int64)
    # Segment B: 20 SNPs starting 9.67 cM past stray.
    seg_b = 621_000 + 967_000 + np.arange(20, dtype=np.int64) * 1_000
    positions = np.concatenate([seg_a, stray, seg_b])
    site_info = np.full(len(positions), 2.0, dtype=np.float64)
    disc = np.ones(len(positions), dtype=bool)
    params = BlockPartitionParameters()

    spans = partition_blocks(positions, gmap, site_info, disc, params)
    # Must partition into 2 blocks (stray absorbed into Segment A, whose 6.0 cM gap < 9.67 cM gap).
    assert spans.shape == (2, 2)
    assert spans[0, 0] == 0 and spans[-1, 1] == len(positions)
    assert spans[0, 1] == 22  # 20 from seg_a + 2 absorbed strays
    assert spans[1, 0] == 22 and spans[1, 1] == 42
    # Every emitted block has >= min_sites = 4 discovery sites.
    for lo, hi in spans:
        assert int(disc[lo:hi].sum()) >= params.min_sites

    # Reverse the gap widths (9.67 cM on left, 6.0 cM on right): stray absorbs into Segment B!
    seg_a2 = np.arange(20, dtype=np.int64) * 1_000
    stray2 = np.array([986_000, 987_000], dtype=np.int64)
    seg_b2 = 987_000 + 600_000 + np.arange(20, dtype=np.int64) * 1_000
    pos2 = np.concatenate([seg_a2, stray2, seg_b2])
    spans2 = partition_blocks(pos2, gmap, site_info, disc, params)
    # Segment A is untouched ([0, 20)); stray [20, 22) is absorbed into Segment B (>= min_sites everywhere!).
    assert spans2[0, 0] == 0 and spans2[0, 1] == 20
    assert spans2[-1, 1] == 42
    for lo, hi in spans2:
        assert int(disc[lo:hi].sum()) >= params.min_sites


def test_soft_desert_is_gated_by_half_min_information():
    """Wave 0A Catch #1 (suite_equiv Poisson gap): a 2.5 cM soft desert breaks ONLY when
    cum_info >= 0.5 * I_min (12.5 nats); below 12.5 nats it does not emit an underpowered stub."""
    # Rate = 10 cM/Mb -> 1 cM = 100,000 bp; soft_desert = 2.0 cM = 200,000 bp.
    gmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=10.0)
    left = np.arange(6, dtype=np.int64) * 1_000
    right = 255_000 + np.arange(20, dtype=np.int64) * 1_000  # 2.5 cM gap (> 2.0 cM soft, < 5.0 cM hard)
    positions = np.concatenate([left, right])
    disc = np.ones(len(positions), dtype=bool)
    params = BlockPartitionParameters()  # I_min = 25.0, soft gate = 12.5 nats

    # Case 1: left has 6 sites * 1.0 nat = 6.0 nats (< 12.5) -> must NOT split at the 2.5 cM gap!
    info_low = np.concatenate([np.full(6, 1.0), np.full(20, 2.0)])
    spans_low = partition_blocks(positions, gmap, info_low, disc, params)
    # Wait: left cannot break at soft desert, so site 6 joins the block (now 26 sites total).
    assert spans_low[0, 1] > 6

    # Case 2: left has 6 sites * 3.0 nats = 18.0 nats (>= 12.5, >= M_min = 4) -> breaks cleanly at 2.5 cM!
    info_high = np.concatenate([np.full(6, 3.0), np.full(20, 2.0)])
    spans_high = partition_blocks(positions, gmap, info_high, disc, params)
    assert spans_high[0, 0] == 0 and spans_high[0, 1] == 6
    assert spans_high[1, 0] == 6 and spans_high[-1, 1] == len(positions)


def test_coldspot_cap_tail_balancing_and_mirror_symmetry():
    """1,200 discovery sites in a 0.01 cM coldspot must split cleanly at <= M_max = 800 with
    balanced tail and exact mirror symmetry."""
    gmap = ChromosomeGeneticMap("cold", default_rate_cm_per_mb=1.0)  # 1e-8 M/bp
    # 1,200 sites 10 bp apart -> total span = 0.012 cM << target 0.25 cM.
    positions = np.arange(1_200, dtype=np.int64) * 10
    info = np.full(1_200, 0.5, dtype=np.float64)  # total 600 nats >> 25
    disc = np.ones(1_200, dtype=bool)
    params = BlockPartitionParameters()

    spans = partition_blocks(positions, gmap, info, disc, params)
    assert spans[0, 0] == 0 and spans[-1, 1] == 1_200
    assert np.all(spans[1:, 0] == spans[:-1, 1])
    widths = spans[:, 1] - spans[:, 0]
    assert len(spans) == 2
    assert np.all(widths <= params.max_sites)
    assert np.all(widths >= params.min_sites)

    # Under-powered tail (805 odd uniform sites -> palindromic mirror-symmetric split, no tiny tail).
    pos_tail = np.arange(805, dtype=np.int64) * 10
    info_tail = np.full(805, 0.1, dtype=np.float64)
    disc_tail = np.ones(805, dtype=bool)
    spans_tail = partition_blocks(pos_tail, gmap, info_tail, disc_tail, params)
    widths_tail = spans_tail[:, 1] - spans_tail[:, 0]
    assert np.all(widths_tail <= params.max_sites) and np.all(widths_tail >= params.min_sites)
    assert widths_tail.tolist() == [268, 269, 268]
    rev_tail = partition_blocks(int(pos_tail[-1]) - pos_tail[::-1], gmap, info_tail[::-1], disc_tail[::-1], params)
    np.testing.assert_array_equal(spans_tail, 805 - rev_tail[::-1, ::-1])

    # Exact mirror symmetry on an exact-boundary symmetric contig (5 exact 20-site blocks of
    # 25.0 nats and 0.25 cM each, where sub-1e-12 ULP snapping prevents float drift from
    # shifting boundaries by 1 site under reversal).
    gmap_sym = ChromosomeGeneticMap("sym", default_rate_cm_per_mb=10.0)  # 1 cM = 100,000 bp; 0.25 cM = 25,000 bp
    # 5 blocks of 20 sites, each spanning 19 * 1,000 = 19,000 bp (0.19 cM) with 7,000 bp gaps (next_span = 0.26 cM > 0.25 cM).
    sym_blocks = [b * 26_000 + np.arange(20, dtype=np.int64) * 1_000 for b in range(5)]
    sym_pos = np.concatenate(sym_blocks)
    p_max = int(sym_pos[-1])
    sym_info = np.full(len(sym_pos), 1.25, dtype=np.float64)  # 20 * 1.25 = 25.0 nats EXACTLY
    sym_disc = np.ones(len(sym_pos), dtype=bool)
    fwd = partition_blocks(sym_pos, gmap_sym, sym_info, sym_disc, params)
    rev_pos = p_max - sym_pos[::-1]
    rev = partition_blocks(rev_pos, gmap_sym, sym_info[::-1], sym_disc[::-1], params)
    assert len(fwd) == 5
    mirrored = len(sym_pos) - rev[::-1, ::-1]
    np.testing.assert_array_equal(fwd, mirrored)


def test_non_discovery_sites_map_to_genetically_closer_block():
    """Non-discovery sites between two discovery blocks split at the genetic midpoint."""
    gmap = ChromosomeGeneticMap("chr2", default_rate_cm_per_mb=10.0)  # 1 cM = 100,000 bp
    # Block 0 discovery sites: 0..10,000 bp; Block 1 discovery sites: 50,000..60,000 bp (0.4 cM gap > 0.25 cM target).
    # Non-discovery sites at 20,000 bp (closer to 10,000) and 40,000 bp (closer to 50,000).
    b0 = np.linspace(0, 10_000, 15, dtype=np.int64)
    mid = np.array([20_000, 40_000], dtype=np.int64)
    b1 = np.linspace(50_000, 60_000, 15, dtype=np.int64)
    positions = np.concatenate([b0, mid, b1])
    disc = np.zeros(len(positions), dtype=bool)
    disc[:15] = True
    disc[17:] = True
    info = np.where(disc, 3.0, 0.0)  # 45 nats each block >= 25 nats
    spans = partition_blocks(positions, gmap, info, disc, BlockPartitionParameters())

    assert spans.shape == (2, 2)
    assert spans[0, 0] == 0 and spans[0, 1] == 16  # includes site 15 (20,000 bp)
    assert spans[1, 0] == 16 and spans[1, 1] == 32  # includes site 16 (40,000 bp)
