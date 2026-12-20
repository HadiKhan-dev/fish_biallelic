"""H5 cavity sub-bins (l_cav = 0.50 cM), exact own-span rho_b, and Morgan zipper reach (Release 4.40.0)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import ComponentPanel, FounderComponent, LocalPanel, PreparedPanel
from haplotype_reconstruction.science.assembly.alleles.cavity import (
    _carrier_weights,
    _cavity_block_rescue,
    _cavity_block_stats,
    _emission_grid,
    _emission_grid_with_code2,
    block_recombination_probability,
    build_cavity_subbins,
    endpoint_midpoint_intervals,
)
from haplotype_reconstruction.science.assembly.alleles.gap_refit import (
    _allele_class_ids,
    _fill_masked_emissions,
    cavity_zipper_unmask,
    gap_refit_component,
    local_row_multiplicity,
    single_carrier_block_calls,
    zipper_iteration_budget,
)
from haplotype_reconstruction.science.assembly.alleles.parameters import SitePosteriorParameters
from haplotype_reconstruction.science.assembly.parameters import GapRefitParameters
from haplotype_reconstruction.science.selection import context_refit
from haplotype_reconstruction.science.selection.parameters import ContextRefitParameters, SelectionParameters
from haplotype_reconstruction.science.shared.alleles import complement_calls
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE
from haplotype_reconstruction.stages.assembly.gap_refit import GapEvidence, gap_refit_components
from haplotype_reconstruction.stages.selection.tasks import _run_refit, context_expansion
from tests.methods.assembly_u.test_gap_refit import _build_stretch_fixture, _gl_from_dosage


def _build_sparse_wide_component(
    seed: int = 44001,
    *,
    k: int = 4,
    blocks: int = 8,
    sites_per_block: int = 48,
    samples: int = 18,
    block_span_morgans: float = 0.05,
    gap_between_blocks_morgans: float = 0.002,
    duplicate_block: int | None = 4,
    mid_block_recomb: bool = False,
):
    """Build a synthetic wide-sparse component (4-10 cM per block) with realistic non-uniform site Morgans."""
    rng = np.random.default_rng(seed)
    total_sites = blocks * sites_per_block
    starts = np.arange(0, total_sites, sites_per_block, dtype=np.int64)
    stops = starts + sites_per_block

    # Non-uniform strictly increasing Morgan positions per block (avoiding exact midpoints so reversal is generic).
    site_morgans = np.empty(total_sites, dtype=np.float64)
    cursor = 0.0
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        steps = rng.uniform(0.3, 1.7, size=sites_per_block - 1)
        rel = np.concatenate([[0.0], np.cumsum(steps)])
        rel = rel * (block_span_morgans / rel[-1])
        site_morgans[lo:hi] = cursor + rel
        cursor = float(site_morgans[hi - 1]) + gap_between_blocks_morgans

    # Distinct founder haplotypes across every sub-region of each block.
    h_true = rng.integers(0, 2, size=(k, total_sites), dtype=np.int8)
    for lo_tag in range(0, total_sites, 6):
        hi_tag = min(lo_tag + 4, total_sites)
        for f in range(k):
            h_true[f, lo_tag:hi_tag] = (f >> np.arange(hi_tag - lo_tag)) & 1

    # Multi-carrier flanks on blocks 0..1 (samples 0..3) and blocks (blocks-2)..(blocks-1) (samples 0, 4..6).
    # Sample 0 is the sole interior carrier of founder k-1 paired with founder 0 across blocks 2..blocks-3.
    dosage = np.zeros((samples, total_sites), dtype=np.int64)
    for s in range(samples):
        for b in range(blocks):
            lo, hi = int(starts[b]), int(stops[b])
            if s == 0:
                f1, f2 = 0, k - 1
            elif 1 <= s <= 3 and b < 2:
                f1, f2 = s % (k - 1), k - 1
            elif 4 <= s <= 6 and b >= blocks - 2:
                f1, f2 = s % (k - 1), k - 1
            else:
                f1, f2 = s % (k - 1), (s + 1) % (k - 1)
            if mid_block_recomb and s in (7, 8, 9) and b == 3:
                # Recombine mid-block inside wide block 3 from (0, 2) on left half to (1, 2) on right half.
                mid = (lo + hi) // 2
                dosage[s, lo:mid] = h_true[0, lo:mid] + h_true[2, lo:mid]
                dosage[s, mid:hi] = h_true[1, mid:hi] + h_true[2, mid:hi]
            else:
                dosage[s, lo:hi] = h_true[f1, lo:hi] + h_true[f2, lo:hi]

    gl, obs, cohort = _gl_from_dosage(rng, dosage, depth=12.0, error=0.004)
    h_inf = h_true.copy()
    mult = np.ones((k, blocks), dtype=np.int64)
    if duplicate_block is not None:
        lo_d, hi_d = int(starts[duplicate_block]), int(stops[duplicate_block])
        h_inf[k - 1, lo_d:hi_d] = h_true[1, lo_d:hi_d]
        mult[1, duplicate_block] = 2
        mult[k - 1, duplicate_block] = 2

    intervals = endpoint_midpoint_intervals(site_morgans, starts, stops)
    return dict(
        h_true=h_true,
        h_inf=h_inf,
        h_rel=h_inf.copy(),
        mult=mult,
        gl=gl,
        obs=obs,
        cohort=cohort,
        starts=starts,
        stops=stops,
        site_morgans=site_morgans,
        intervals=intervals,
    )


def test_dense_wgs_blocks_are_exact_one_subbin_per_block_noop():
    """Dense WGS blocks (span_b <= 0.50 cM, including exact 0.50 cM boundary and 0 cM coldspot)
    produce s_b == 1 identically and match single-bin gap_refit / context_refit."""
    starts = np.array([0, 20, 40, 60], dtype=np.int64)
    stops = np.array([20, 40, 60, 80], dtype=np.int64)
    # Block 0: 0.25 cM; Block 1: exact 0.50 cM with large offset (testing float ceil_snap);
    # Block 2: 0.00 cM coldspot; Block 3: 0.49 cM.
    m = np.concatenate(
        [
            np.linspace(0.3000, 0.3025, 20),
            np.linspace(0.3050, 0.3100, 20),  # 0.3100 - 0.3050 = 0.005 + tiny float rounding
            np.full(20, 0.3120),
            np.linspace(0.3130, 0.3179, 20),
        ]
    )
    sub = build_cavity_subbins(starts, stops, m, max_bin_morgans=0.005)
    assert_array_equal(sub.starts, starts)
    assert_array_equal(sub.stops, stops)
    assert_array_equal(sub.sub_to_block, np.arange(4, dtype=np.int64))
    assert_array_equal(sub.block_sub_starts, np.arange(4, dtype=np.int64))
    assert_array_equal(sub.block_sub_stops, np.arange(1, 5, dtype=np.int64))
    assert_allclose(sub.spans_morgans, [0.0025, 0.005, 0.0, 0.0049], rtol=1e-9, atol=1e-10)
    assert_allclose(sub.intervals_morgans, sub.block_intervals_morgans, rtol=1e-9, atol=1e-10)

    # Confirm context_refit shares the exact assembly.api sub-bin helper (no duplicated implementation).
    assert context_refit.build_cavity_subbins is build_cavity_subbins
    assert context_refit.endpoint_midpoint_intervals is endpoint_midpoint_intervals

    # Dense WGS fixture (0.25 cM blocks, 0.25 cM uniform block spacing -> own span == flanking mean):
    # passing site_morgans produces scientifically identical gap_refit and context_refit results.
    fx = _build_stretch_fixture(seed=44010, mode="single_carrier")
    blocks = len(fx["starts"])
    # Place sites uniformly across 0..blocks*0.0025 M so each block has span ~0.00243 M <= 0.005 M.
    m_dense = np.linspace(0.0, blocks * 0.0025, fx["h_inf"].shape[1], endpoint=False, dtype=np.float64)
    iv_dense = endpoint_midpoint_intervals(m_dense, fx["starts"], fx["stops"])

    res_base = gap_refit_component(
        fx["h_inf"], fx["h_rel"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], iv_dense, COPYING_RATE, 0.01,
    )
    res_h5 = gap_refit_component(
        fx["h_inf"], fx["h_rel"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], iv_dense, COPYING_RATE, 0.01,
        site_morgans=m_dense,
    )
    assert_array_equal(res_h5.unmasked, res_base.unmasked)
    assert_array_equal(res_h5.nondrop_passed, res_base.nondrop_passed)
    assert_array_equal(res_h5.calls, res_base.calls)
    assert_allclose(res_h5.posterior_alt, res_base.posterior_alt, rtol=1e-9, atol=1e-10)
    assert_allclose(res_h5.carrier_mass, res_base.carrier_mass, rtol=1e-9, atol=1e-10)

    cfg = ContextRefitParameters(posterior_threshold=0.99, min_support=2.0)
    ctx_base = context_refit.refit_component(
        fx["h_inf"], fx["gl"], fx["obs"], fx["starts"], fx["stops"], iv_dense,
        COPYING_RATE, cfg, 0.01, cohort=fx["cohort"], reverse=False,
    )
    ctx_h5 = context_refit.refit_component(
        fx["h_inf"], fx["gl"], fx["obs"], fx["starts"], fx["stops"], iv_dense,
        COPYING_RATE, cfg, 0.01, cohort=fx["cohort"], reverse=False,
        site_morgans=m_dense,
    )
    assert_array_equal(ctx_h5[0], ctx_base[0])
    assert_array_equal(ctx_h5[3], ctx_base[3])
    assert_array_equal(ctx_h5[5], ctx_base[5])
    assert_allclose(ctx_h5[1], ctx_base[1], rtol=1e-9, atol=1e-10)
    assert_allclose(ctx_h5[2], ctx_base[2], rtol=1e-9, atol=1e-10)


def test_wide_sparse_blocks_subbin_splitting_and_endpoint_midpoints():
    """Wide sparse blocks (4-10 cM) split symmetrically on a centre-anchored grid of non-empty sub-bins,
    omit empty deserts, and keep endpoint-midpoint intervals invariant to skewed interior SNP density."""
    # Block 0: 4.0 cM (9 centred sub-bins, 40 sites);
    # Block 1: 10.0 cM with a 6.0 cM empty desert in the middle (empty sub-intervals omitted);
    # Block 2: 6.0 cM (13 centred sub-bins, 60 sites).
    m0 = np.linspace(0.0, 0.04, 40)
    m1 = np.concatenate([np.linspace(0.05, 0.07, 10), np.linspace(0.13, 0.15, 10)])
    m2 = np.linspace(0.16, 0.22, 60)
    m = np.concatenate([m0, m1, m2])
    starts = np.array([0, 40, 60], dtype=np.int64)
    stops = np.array([40, 60, 120], dtype=np.int64)

    sub = build_cavity_subbins(starts, stops, m, max_bin_morgans=0.005)
    # Every sub-bin is non-empty, contiguous, covers all sites, and has own span <= 0.005 M.
    assert sub.starts[0] == 0 and sub.stops[-1] == 120
    assert_array_equal(sub.starts[1:], sub.stops[:-1])
    assert np.all(sub.stops > sub.starts)
    assert np.all(sub.spans_morgans <= 0.005 + 1e-12)
    # Block 0 -> 9 sub-bins; Block 1 -> empty 6 cM desert omitted (< 20 sub-bins); Block 2 -> 13 sub-bins.
    assert int(sub.block_sub_stops[0] - sub.block_sub_starts[0]) == 9
    assert 4 <= int(sub.block_sub_stops[1] - sub.block_sub_starts[1]) <= 10
    assert int(sub.block_sub_stops[2] - sub.block_sub_starts[2]) == 13
    assert sub.sub_to_block.shape == sub.starts.shape
    for b in range(3):
        s0, s1 = int(sub.block_sub_starts[b]), int(sub.block_sub_stops[b])
        assert np.all(sub.sub_to_block[s0:s1] == b)
        assert int(sub.starts[s0]) == int(starts[b]) and int(sub.stops[s1 - 1]) == int(stops[b])

    # Endpoint-midpoint intervals are invariant to skewed interior SNP density (only endpoints decide midpoint).
    m_uniform = np.concatenate([np.linspace(0.0, 0.004, 10), np.linspace(0.010, 0.014, 10)])
    m_skewed = np.concatenate(
        [
            np.array([0.0, 0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.004]),
            np.array([0.010, 0.0132, 0.0133, 0.0134, 0.0135, 0.0136, 0.0137, 0.0138, 0.0139, 0.014]),
        ]
    )
    s2 = np.array([0, 10], dtype=np.int64)
    e2 = np.array([10, 20], dtype=np.int64)
    iv_u = endpoint_midpoint_intervals(m_uniform, s2, e2)
    iv_k = endpoint_midpoint_intervals(m_skewed, s2, e2)
    assert_allclose(iv_k, iv_u, rtol=1e-9, atol=1e-10)
    assert_allclose(iv_u, [0.010], rtol=1e-9, atol=1e-10)


def test_exact_own_span_rho_immune_to_flanking_5cm_gap():
    """Exact own-span rho_b eliminates the ~10x flanking-mean distortion next to a 5 cM gap."""
    # Four dense 0.25 cM blocks: blocks 0-1 before a 5.0 cM centromeric gap, blocks 2-3 after it.
    m = np.concatenate(
        [
            np.linspace(0.0000, 0.0025, 20),
            np.linspace(0.0026, 0.0051, 20),
            np.linspace(0.0551, 0.0576, 20),  # 5.0 cM gap after block 1!
            np.linspace(0.0577, 0.0602, 20),
        ]
    )
    starts = np.array([0, 20, 40, 60], dtype=np.int64)
    stops = np.array([20, 40, 60, 80], dtype=np.int64)
    sub = build_cavity_subbins(starts, stops, m, max_bin_morgans=0.005)
    assert len(sub.starts) == 4  # dense 0.25 cM blocks -> 1 sub-bin per block

    # Old flanking-mean formula distorts gap-adjacent blocks 1 and 2 by ~10x!
    rho_flank = block_recombination_probability(sub.intervals_morgans, COPYING_RATE, 4)
    # Exact own-span formula uses each sub-bin's own 0.0025 M span -> zero distortion!
    rho_own = block_recombination_probability(
        sub.intervals_morgans, COPYING_RATE, 4, spans_morgans=sub.spans_morgans
    )
    expected = -np.expm1(-(COPYING_RATE * 0.0025))
    assert_allclose(rho_own, np.full(4, expected), rtol=1e-9, atol=1e-10)
    assert float(rho_flank[1] / rho_own[1]) > 9.5
    assert float(rho_flank[2] / rho_own[2]) > 9.5

    # Floor and Haldane ceiling bounds under explicit spans_morgans.
    assert_allclose(
        block_recombination_probability(np.empty(0), COPYING_RATE, 2, spans_morgans=np.array([0.0, 5.0])),
        [1e-6, 0.5],
        rtol=1e-9,
        atol=1e-10,
    )


def test_whole_block_unmasking_prevents_duplicate_self_leakage_on_wide_blocks():
    """On wide sparse blocks (5 cM -> 11 sub-bins/block), cavity_zipper_unmask keeps masking at
    whole-block granularity so duplicated alleles never self-leak across sub-bins, and recovers
    the single-carrier founder cleanly in both gap_refit and context_refit."""
    fx = _build_sparse_wide_component(seed=44021, block_span_morgans=0.05, duplicate_block=4)
    unmask = cavity_zipper_unmask(
        fx["h_inf"],
        fx["mult"],
        fx["gl"],
        fx["obs"],
        fx["cohort"],
        fx["starts"],
        fx["stops"],
        fx["intervals"],
        COPYING_RATE,
        0.01,
        site_morgans=fx["site_morgans"],
    )
    assert unmask.subbins is not None
    assert len(unmask.subbins.starts) == 8 * 11  # Centre plus five occupied cells on each side.
    assert unmask.unmasked.shape == (4, 8)
    assert unmask.cavity is not None and unmask.cavity.shape[1] == 88
    assert unmask.slots is not None and unmask.slots.shape == (fx["gl"].shape[0], 8)
    expected_unm = np.zeros((4, 8), dtype=np.bool_)
    expected_unm[3, 4] = True
    assert_array_equal(unmask.unmasked, expected_unm)

    res = gap_refit_component(
        fx["h_inf"],
        fx["h_rel"],
        fx["mult"],
        fx["gl"],
        fx["obs"],
        fx["cohort"],
        fx["starts"],
        fx["stops"],
        fx["intervals"],
        COPYING_RATE,
        0.01,
        site_morgans=fx["site_morgans"],
    )
    assert_array_equal(res.unmasked, expected_unm)
    assert_array_equal(res.nondrop_passed, expected_unm)
    assert float(res.nondrop_llr[3, 4]) > 0.0
    lo4, hi4 = int(fx["starts"][4]), int(fx["stops"][4])
    called = res.calls[3, lo4:hi4] >= 0
    assert int(called.sum()) >= 36  # >= 75% of 48 sites at 12x
    assert int(np.count_nonzero(called & (res.calls[3, lo4:hi4] != fx["h_true"][3, lo4:hi4]))) == 0

    # Same wide block in context_refit (M-B) recovers founder 3 cleanly with zero errors.
    cfg = ContextRefitParameters(posterior_threshold=0.99, min_support=2.0)
    ctx_res, _q, _sup, ctx_slots, ctx_rep, ctx_rel = context_refit.refit_component(
        fx["h_inf"],
        fx["gl"],
        fx["obs"],
        fx["starts"],
        fx["stops"],
        fx["intervals"],
        COPYING_RATE,
        cfg,
        0.01,
        cohort=fx["cohort"],
        reverse=False,
        site_morgans=fx["site_morgans"],
    )
    assert ctx_slots.shape == (fx["gl"].shape[0], 8)
    assert ctx_rep["gap_refit_unmasked_blocks"] == 1
    assert ctx_rep["gap_refit_recovered_blocks"] == 1
    called_ctx = ctx_rel[3, lo4:hi4]
    assert int(called_ctx.sum()) >= 36
    assert int(np.count_nonzero(called_ctx & (ctx_res[3, lo4:hi4] != fx["h_true"][3, lo4:hi4]))) == 0


def test_per_subbin_single_carrier_contiguous_run_nondropout_llr():
    """single_carrier_block_calls aggregates contiguous single-carrier sub-bin runs for non_dropout_llr
    while isolating mid-block carrier switches and deletion-shadow runs."""
    k, m_sub, sub_w = 4, 6, 4
    length = m_sub * sub_w
    s_starts = np.arange(0, length, sub_w, dtype=np.int64)
    s_stops = s_starts + sub_w
    settings = SitePosteriorParameters().vector(False)
    unm_blk = np.array([False, False, False, True], dtype=np.bool_)
    multi_blk = np.zeros(length, dtype=np.bool_)
    shell_blk = np.zeros((k, length), dtype=np.float64)
    obs_blk = np.ones((3, length), dtype=np.bool_)

    # Founder 0 = all 0; Founder 1 = all 1; Original chimeric row 3 = all 0 (on sub-bins 0..2)
    # and all 1 (on sub-bins 3..5).
    h_inf_blk = np.zeros((k, length), dtype=np.int8)
    h_inf_blk[1, :] = 1
    h_inf_blk[3, 0 : 3 * sub_w] = 0
    h_inf_blk[3, 3 * sub_w : length] = 1

    # Posterior q_blk for row 3:
    # - Sub-bins 0..1: agrees with h_inf_blk[3] == 0 (no differing sites -> 0.0 local LLR!)
    # - Sub-bin 2: differs (q=0.999 vs orig=0) with HET_over_HOM reads in sample 0 paired with partner 0!
    # - Sub-bins 3..5: carried by sample 1 paired with partner 0 (orig=1, refitted q=0.001 matches partner 0
    #   -> pure HOM_over_HET deletion shadow, excluded -> 0.0 LLR!)
    q_blk = np.full((k, length), 0.5, dtype=np.float64)
    q_blk[3, 0 : 2 * sub_w] = 0.001
    q_blk[3, 2 * sub_w : 3 * sub_w] = 0.999
    q_blk[3, 3 * sub_w : length] = 0.001

    gl_blk = np.full((3, length, 3), 1.0 / 3.0, dtype=np.float64)
    gl_blk[0, 0 : 2 * sub_w] = [0.99, 0.008, 0.002]  # (0, 0) HOM REF
    gl_blk[0, 2 * sub_w : 3 * sub_w] = [0.002, 0.996, 0.002]  # (0, 1) HET -> strong HET_over_HOM vs orig (0, 0)!
    gl_blk[1, 3 * sub_w : length] = [0.99, 0.008, 0.002]  # (0, 0) HOM REF -> HOM_over_HET deletion shadow vs orig (0, 1)!

    cav_sub = np.zeros((3, m_sub, k + 1, k + 1), dtype=np.float64)
    # Sample 0 carries (3, 0) across contiguous sub-bins 0..2; sample 1 carries (3, 0) across sub-bins 3..5;
    # sample 2 carries (0, 1) everywhere.
    cav_sub[0, 0:3, 3, 0] = 0.5
    cav_sub[0, 0:3, 0, 3] = 0.5
    cav_sub[1, 3:6, 3, 0] = 0.5
    cav_sub[1, 3:6, 0, 3] = 0.5
    cav_sub[2, :, 0, 1] = 1.0

    calls, passed, nd, cnt = single_carrier_block_calls(
        h_inf_blk, unm_blk, gl_blk, obs_blk, cav_sub, q_blk, shell_blk, multi_blk, settings,
        sub_starts=s_starts, sub_stops=s_stops,
    )
    assert bool(passed[3])
    assert float(nd[3]) > 0.0
    # Run 0..2 (sample 0) pooled sub-bin 2's HET_over_HOM evidence across sub-bins 0..2 -> ALL 12 sites called!
    assert_array_equal(calls[3, 0 : 2 * sub_w], np.zeros(2 * sub_w, dtype=np.int8))
    assert_array_equal(calls[3, 2 * sub_w : 3 * sub_w], np.ones(sub_w, dtype=np.int8))
    # Run 3..5 (sample 1 deletion shadow) stayed completely isolated and uncalled (-1)!
    assert_array_equal(calls[3, 3 * sub_w : length], np.full(3 * sub_w, -1, dtype=np.int8))
    assert int(cnt[3]) == 3 * sub_w

    # Unknown/background partner (state k) in sub-bin 0 must break off from sample 0's known-partner run 1..2!
    cav_unk = cav_sub.copy()
    cav_unk[0, 0, :, :] = 0.0
    cav_unk[0, 0, 3, k] = 0.5
    cav_unk[0, 0, k, 3] = 0.5
    calls_u, passed_u, _nd_u, cnt_u = single_carrier_block_calls(
        h_inf_blk, unm_blk, gl_blk, obs_blk, cav_unk, q_blk, shell_blk, multi_blk, settings,
        sub_starts=s_starts, sub_stops=s_stops,
    )
    assert bool(passed_u[3])
    assert_array_equal(calls_u[3, 0:sub_w], np.full(sub_w, -1, dtype=np.int8))
    assert_array_equal(calls_u[3, sub_w : 2 * sub_w], np.zeros(sub_w, dtype=np.int8))
    assert_array_equal(calls_u[3, 2 * sub_w : 3 * sub_w], np.ones(sub_w, dtype=np.int8))
    assert int(cnt_u[3]) == 2 * sub_w


def test_morgan_zipper_reach_clamping_and_coldspot_safety():
    """Morgan zipper iteration budget clamps ceil(5.0 cM / med_block_morgans) to [10, 40],
    handles 0 cM coldspots safely, and allows narrow blocks to unzip beyond legacy 20 iterations."""
    params = GapRefitParameters()
    assert params.cavity_max_bin_morgans == 0.005
    assert params.zipper_reach_morgans == 0.05
    assert params.zipper_min_iterations == 10
    assert params.zipper_max_iterations == 40
    assert params.max_iterations is None
    assert zipper_iteration_budget(np.full(10, 0.0025), params) == 20  # exact 0.05 / 0.0025
    assert zipper_iteration_budget(np.full(10, 0.0040), params) == 13  # ceil(12.5) = 13
    assert zipper_iteration_budget(np.full(10, 0.0500), params) == 10  # sparse lower clamp
    assert zipper_iteration_budget(np.full(10, 0.0005), params) == 40  # dense upper clamp
    assert zipper_iteration_budget(np.zeros(10), params) == 40         # 0 cM coldspot safe!
    assert zipper_iteration_budget(np.empty(0), params) == 10

    # Custom GapRefitParameters reach/clamps and explicit max_iterations overrides.
    custom = GapRefitParameters(zipper_reach_morgans=0.06, zipper_min_iterations=8, zipper_max_iterations=30)
    assert zipper_iteration_budget(np.full(5, 0.003), custom) == 20
    assert zipper_iteration_budget(np.zeros(5), custom) == 30
    assert zipper_iteration_budget(np.full(5, 0.10), custom) == 8
    assert zipper_iteration_budget(np.full(5, 0.003), custom, max_iterations=None) == 20
    assert zipper_iteration_budget(np.full(5, 0.003), custom, max_iterations=0) == 0
    assert zipper_iteration_budget(np.full(5, 0.003), custom, max_iterations=15) == 15
    assert zipper_iteration_budget(np.full(10, 0.0005), GapRefitParameters(max_iterations=0)) == 0
    assert zipper_iteration_budget(np.full(10, 0.0005), GapRefitParameters(max_iterations=1)) == 1
    assert zipper_iteration_budget(np.full(10, 0.0005), GapRefitParameters(max_iterations=15)) == 15
    assert zipper_iteration_budget(np.full(10, 0.0005), GapRefitParameters(max_iterations=20)) == 20

    # End-to-end zipper propagation past legacy 20 iterations on narrow 0.05 cM blocks:
    # Seed 1 duplicated block at b=3 followed by 23 contiguous wrong mult==1 blocks (b=4..26):
    # frontier expands 1 block/iteration -> needs > 20 iterations, succeeds under Morgan reach (budget=40)!
    rng = np.random.default_rng(44031)
    k, blocks, spb, samples = 5, 32, 24, 20
    total = blocks * spb
    starts = np.arange(0, total, spb, dtype=np.int64)
    stops = starts + spb
    m_narrow = np.linspace(0.0, blocks * 0.0005, total, endpoint=False, dtype=np.float64)
    iv_narrow = endpoint_midpoint_intervals(m_narrow, starts, stops)
    assert zipper_iteration_budget(iv_narrow, params) == 40

    # Balance founders 0..3 (2 REF, 2 ALT per site) so masked panel-mean code=2 equals cohort ALT=0.5 cleanly.
    h_true = np.zeros((k, total), dtype=np.int8)
    perms = np.array([[0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 1, 0], [1, 1, 0, 0]], dtype=np.int8)
    h_true[:4] = perms[rng.integers(0, len(perms), size=total)].T
    h_true[4] = rng.integers(0, 2, size=total, dtype=np.int8)

    dosage = np.zeros((samples, total), dtype=np.int64)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        for s in range(samples):
            if s < 6:
                f1, f2 = s % 4, 4
            else:
                f1, f2 = s % 4, (s + 1) % 4
            dosage[s, lo:hi] = h_true[f1, lo:hi] + h_true[f2, lo:hi]
    gl, obs, cohort = _gl_from_dosage(rng, dosage, depth=14.0, error=0.003)

    h_inf = h_true.copy()
    mult = np.ones((k, blocks), dtype=np.int64)
    # Seed duplicate at b=3 and 23 wrong mult==1 blocks b=4..26 (distance 23 > legacy cap 20, <= new cap 40!).
    h_inf[4, starts[3] : stops[3]] = h_true[1, starts[3] : stops[3]]
    mult[1, 3] = 2
    mult[4, 3] = 2
    for b in range(4, 27):
        h_inf[4, starts[b] : stops[b]] = 1 - h_true[4, starts[b] : stops[b]]

    unm = cavity_zipper_unmask(
        h_inf, mult, gl, obs, cohort, starts, stops, iv_narrow, COPYING_RATE, 0.01, params,
        site_morgans=m_narrow,
    )
    assert unm.iterations > 20
    assert np.all(unm.unmasked[4, 3:27])
    assert not np.any(unm.unmasked[4, :3]) and not np.any(unm.unmasked[4, 27:])


def test_exact_chromosome_mirror_symmetry_and_ref_alt_swap_invariance():
    """Sub-binning, gap_refit_component, context_refit.refit_component, and stages.assembly.gap_refit
    are strictly chromosome-mirror symmetric and 0/1 REF/ALT swap equivariant on wide sparse blocks."""
    fx = _build_sparse_wide_component(seed=44041, block_span_morgans=0.045, duplicate_block=3, mid_block_recomb=True)
    h_inf, h_rel, mult = fx["h_inf"], fx["h_rel"], fx["mult"]
    gl, obs, cohort = fx["gl"], fx["obs"], fx["cohort"]
    starts, stops, m = fx["starts"], fx["stops"], fx["site_morgans"]
    iv = fx["intervals"]
    k, total = h_inf.shape
    blocks = len(starts)

    # --- 1. Chromosome-mirror symmetry of sub-bin layout ---
    m_rev = np.ascontiguousarray(m[-1] - m[::-1], dtype=np.float64)
    starts_rev = np.ascontiguousarray(total - stops[::-1], dtype=np.int64)
    stops_rev = np.ascontiguousarray(total - starts[::-1], dtype=np.int64)
    sub_fwd = build_cavity_subbins(starts, stops, m, max_bin_morgans=0.005)
    sub_rev = build_cavity_subbins(starts_rev, stops_rev, m_rev, max_bin_morgans=0.005)
    assert_array_equal(sub_rev.starts, total - sub_fwd.stops[::-1])
    assert_array_equal(sub_rev.stops, total - sub_fwd.starts[::-1])
    assert_array_equal(sub_rev.sub_to_block, (blocks - 1) - sub_fwd.sub_to_block[::-1])
    assert_allclose(sub_rev.intervals_morgans, sub_fwd.intervals_morgans[::-1], rtol=1e-9, atol=1e-10)
    assert_allclose(sub_rev.spans_morgans, sub_fwd.spans_morgans[::-1], rtol=1e-9, atol=1e-10)
    assert_allclose(sub_rev.block_intervals_morgans, sub_fwd.block_intervals_morgans[::-1], rtol=1e-9, atol=1e-10)

    # --- 2. Chromosome-mirror symmetry of gap_refit_component & context_refit.refit_component ---
    h_inf_rev = np.ascontiguousarray(h_inf[:, ::-1])
    h_rel_rev = np.ascontiguousarray(h_rel[:, ::-1])
    mult_rev = np.ascontiguousarray(mult[:, ::-1])
    gl_rev = np.ascontiguousarray(gl[:, ::-1, :])
    obs_rev = np.ascontiguousarray(obs[:, ::-1])
    cohort_rev = np.ascontiguousarray(cohort[:, ::-1, :])
    iv_rev = np.ascontiguousarray(iv[::-1])

    gr_fwd = gap_refit_component(
        h_inf, h_rel, mult, gl, obs, cohort, starts, stops, iv, COPYING_RATE, 0.01, site_morgans=m,
    )
    gr_rev = gap_refit_component(
        h_inf_rev, h_rel_rev, mult_rev, gl_rev, obs_rev, cohort_rev,
        starts_rev, stops_rev, iv_rev, COPYING_RATE, 0.01, site_morgans=m_rev,
    )
    assert_array_equal(gr_rev.unmasked[:, ::-1], gr_fwd.unmasked)
    assert_array_equal(gr_rev.nondrop_passed[:, ::-1], gr_fwd.nondrop_passed)
    assert_array_equal(gr_rev.calls[:, ::-1], gr_fwd.calls)
    assert_allclose(gr_rev.delta_own[:, ::-1], gr_fwd.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(gr_rev.carrier_mass[:, ::-1], gr_fwd.carrier_mass, rtol=1e-9, atol=1e-10)
    assert_allclose(gr_rev.nondrop_llr[:, ::-1], gr_fwd.nondrop_llr, rtol=1e-9, atol=1e-10)
    assert_allclose(gr_rev.posterior_alt[:, ::-1], gr_fwd.posterior_alt, rtol=1e-9, atol=1e-10)

    cfg = ContextRefitParameters(posterior_threshold=0.99, min_support=2.0)
    cr_fwd = context_refit.refit_component(
        h_inf, gl, obs, starts, stops, iv, COPYING_RATE, cfg, 0.01, cohort=cohort, reverse=False, site_morgans=m,
    )
    cr_rev = context_refit.refit_component(
        h_inf_rev, gl_rev, obs_rev, starts_rev, stops_rev, iv_rev, COPYING_RATE, cfg, 0.01,
        cohort=cohort_rev, reverse=False, site_morgans=m_rev,
    )
    assert_array_equal(cr_rev[0][:, ::-1], cr_fwd[0])
    # Mean background copies allow roundoff in the reverse traversal.
    assert_allclose(cr_rev[3][:, ::-1], cr_fwd[3], rtol=1e-9, atol=1e-10)
    assert_array_equal(cr_rev[5][:, ::-1], cr_fwd[5])
    assert_allclose(cr_rev[1][:, ::-1], cr_fwd[1], rtol=1e-9, atol=1e-10)
    assert_allclose(cr_rev[2][:, ::-1], cr_fwd[2], rtol=1e-9, atol=1e-10)

    # Also test unmasked (mult == 1) wide-block context_refit mirror symmetry!
    h_clean = fx["h_true"]
    h_clean_rev = np.ascontiguousarray(h_clean[:, ::-1])
    uc_fwd = context_refit.refit_component(
        h_clean, gl, obs, starts, stops, iv, COPYING_RATE, cfg, 0.01, cohort=cohort, reverse=False, site_morgans=m,
    )
    uc_rev = context_refit.refit_component(
        h_clean_rev, gl_rev, obs_rev, starts_rev, stops_rev, iv_rev, COPYING_RATE, cfg, 0.01,
        cohort=cohort_rev, reverse=False, site_morgans=m_rev,
    )
    assert_array_equal(uc_rev[0][:, ::-1], uc_fwd[0])
    # Mean background copies allow roundoff in the reverse traversal.
    assert_allclose(uc_rev[3][:, ::-1], uc_fwd[3], rtol=1e-9, atol=1e-10)
    assert_array_equal(uc_rev[5][:, ::-1], uc_fwd[5])
    assert_allclose(uc_rev[1][:, ::-1], uc_fwd[1], rtol=1e-9, atol=1e-10)
    assert_allclose(uc_rev[2][:, ::-1], uc_fwd[2], rtol=1e-9, atol=1e-10)

    # --- 3. Exact 0/1 REF/ALT swap invariance on wide sparse blocks ---
    gl_swap = np.ascontiguousarray(gl[..., ::-1])
    coh_swap = np.ascontiguousarray(cohort[..., ::-1])
    gr_swap = gap_refit_component(
        complement_calls(h_inf), complement_calls(h_rel), mult, gl_swap, obs, coh_swap,
        starts, stops, iv, COPYING_RATE, 0.01, site_morgans=m,
    )
    assert_array_equal(gr_swap.unmasked, gr_fwd.unmasked)
    assert_array_equal(gr_swap.nondrop_passed, gr_fwd.nondrop_passed)
    assert_array_equal(complement_calls(gr_swap.calls), gr_fwd.calls)
    assert_allclose(gr_swap.delta_own, gr_fwd.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(gr_swap.carrier_mass, gr_fwd.carrier_mass, rtol=1e-9, atol=1e-10)
    assert_allclose(gr_swap.nondrop_llr, gr_fwd.nondrop_llr, rtol=1e-9, atol=1e-10)
    assert_allclose(1.0 - gr_swap.posterior_alt, gr_fwd.posterior_alt, rtol=1e-9, atol=1e-10)

    cr_swap = context_refit.refit_component(
        complement_calls(h_inf), gl_swap, obs, starts, stops, iv, COPYING_RATE, cfg, 0.01,
        cohort=coh_swap, reverse=False, site_morgans=m,
    )
    assert_array_equal(complement_calls(cr_swap[0]), cr_fwd[0])
    # Mean background copies allow roundoff in the reverse traversal.
    assert_allclose(cr_swap[3], cr_fwd[3], rtol=1e-9, atol=1e-10)
    assert_array_equal(cr_swap[5], cr_fwd[5])
    assert_allclose(1.0 - cr_swap[1], cr_fwd[1], rtol=1e-9, atol=1e-10)
    assert_allclose(cr_swap[2], cr_fwd[2], rtol=1e-9, atol=1e-10)

    # --- 4. Stage adapter stages.assembly.gap_refit passes exact site_morgans on wide sparse PreparedPanels ---
    # 5 cM/Mb map -> 1 M = 20 Mb -> 0.045 M/block = 900 kb/block.
    positions = np.round(m / 5e-8).astype(np.int64) + 1000
    # Guarantee strictly increasing integer bp positions.
    for idx in range(1, len(positions)):
        if positions[idx] <= positions[idx - 1]:
            positions[idx] = positions[idx - 1] + 1
    gmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=5.0)
    prepared: list[PreparedPanel] = []
    comp_rows = np.zeros((k, blocks), dtype=np.int32)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        if b == 3:
            rows_arr = h_inf[:3, lo:hi].copy()
            comp_rows[:, b] = [0, 1, 2, 1]
        else:
            rows_arr = h_inf[:, lo:hi].copy()
            comp_rows[:, b] = [0, 1, 2, 3]
        prepared.append(
            PreparedPanel(
                block=b,
                site_start=lo,
                positions=positions[lo:hi],
                kept=np.ones(hi - lo, dtype=np.bool_),
                released=rows_arr,
                inference=rows_arr,
                alt_probability=np.where(rows_arr >= 0, rows_arr, 0.5).astype(np.float64),
                support=np.full(rows_arr.shape, 4.0, dtype=np.float64),
            )
        )
    comp = FounderComponent(0, blocks, comp_rows)
    gap_ev = GapEvidence(
        positions=positions,
        likelihoods=gl,
        observed=obs,
        loo_frequencies=cohort,
        outlier_rate=0.0,
        allele_misread=0.0,
        unknown_mass=0.01,
        redraw_rate=COPYING_RATE,
    )
    _comps, ex_out, _alts = gap_refit_components((comp,), prepared, None, (), gmap, gap_ev)
    assert ex_out["report"]["gap_refit"]["unmasked_blocks"] == 1
    assert ex_out["report"]["gap_refit"]["recovered_blocks"] == 1
    assert ex_out["report"]["gap_refit"]["appended_rows"] == 1


def test_odd_length_uniform_grid_exact_mirror_symmetry_and_empty_block_guards():
    """MAJOR-1 & MINOR-2 regression: odd-L uniform grids with even s_b (exact midpoint site at u=0.5)
    and large-offset (>= 500 cM) maps are strictly chromosome-mirror symmetric, and empty bounds raise ValueError."""
    # Exact odd-L uniform grid: 41 sites over 0.04 M (4 cM) with the middle marker at the centre of the grid.
    for offset in (0.0, 5.0):
        m = offset + np.linspace(0.0, 0.04, 41, dtype=np.float64)
        starts = np.array([0], dtype=np.int64)
        stops = np.array([41], dtype=np.int64)
        m_rev = (m[0] + m[-1]) - m[::-1]
        sub_f = build_cavity_subbins(starts, stops, m, max_bin_morgans=0.005)
        sub_r = build_cavity_subbins(starts, stops, m_rev, max_bin_morgans=0.005)
        assert_array_equal(sub_r.starts, 41 - sub_f.stops[::-1])
        assert_array_equal(sub_r.stops, 41 - sub_f.starts[::-1])
        assert_allclose(sub_r.spans_morgans, sub_f.spans_morgans[::-1], rtol=1e-9, atol=1e-10)
        assert_allclose(sub_r.intervals_morgans, sub_f.intervals_morgans[::-1], rtol=1e-9, atol=1e-10)
        assert np.all(sub_f.spans_morgans <= 0.005 + 1e-11)
        # The centre stays full and the two outer cells share the remainder.
        assert_array_equal(sub_f.stops - sub_f.starts, [3, 5, 5, 5, 5, 5, 5, 5, 3])

    # Sweep 40 random odd/even uniform and non-uniform grids at >= 500 cM coordinate offsets.
    rng = np.random.default_rng(44051)
    for trial in range(40):
        length = int(rng.integers(5, 85))
        span = float(rng.choice([0.005, 0.01, 0.015, 0.02, 0.035, 0.04, 0.055]))
        offset = float(rng.uniform(0.0, 8.0))
        if trial % 2 == 0:
            m = offset + np.linspace(0.0, span, length, dtype=np.float64)
        else:
            steps = rng.uniform(0.1, 2.0, size=length - 1)
            m = offset + np.concatenate([[0.0], np.cumsum(steps) * (span / np.sum(steps))])
        m_rev = (m[0] + m[-1]) - m[::-1]
        s0, e0 = np.array([0], dtype=np.int64), np.array([length], dtype=np.int64)
        sf = build_cavity_subbins(s0, e0, m, max_bin_morgans=0.005)
        sr = build_cavity_subbins(s0, e0, m_rev, max_bin_morgans=0.005)
        assert_array_equal(sr.starts, length - sf.stops[::-1])
        assert_array_equal(sr.stops, length - sf.starts[::-1])
        assert np.all(sf.spans_morgans <= 0.005 + 1e-11)

    # Empty or out-of-range bounds raise ValueError instead of silent negative indexing.
    m_small = np.linspace(0.0, 0.01, 10)
    with pytest.raises(ValueError):
        build_cavity_subbins(np.array([0, 5]), np.array([5, 5]), m_small)
    with pytest.raises(ValueError):
        endpoint_midpoint_intervals(m_small, np.array([0, 5]), np.array([5, 5]))
    with pytest.raises(ValueError):
        build_cavity_subbins(np.array([0]), np.array([11]), m_small)


def test_emission_kernels_accept_readonly_h_with_writeable_subbin_bounds():
    """BLOCKER-2 regression: frozen task.h + writeable sub_starts/sub_stops hit predeclared Numba overloads
    on both _emission_grid and _emission_grid_with_code2 without undeclared runtime compilations."""
    fx = _build_sparse_wide_component(
        seed=44061, blocks=4, sites_per_block=24, block_span_morgans=0.02, duplicate_block=2
    )
    sub = build_cavity_subbins(fx["starts"], fx["stops"], fx["site_morgans"], max_bin_morgans=0.005)
    assert sub.starts.flags.writeable and sub.stops.flags.writeable

    h_write = np.ascontiguousarray(fx["h_inf"], dtype=np.int8)
    h_frozen = h_write.copy()
    h_frozen.flags.writeable = False
    gl = np.ascontiguousarray(fx["gl"], dtype=np.float64)
    obs = np.ascontiguousarray(fx["obs"], dtype=np.bool_)
    coh = np.ascontiguousarray(fx["cohort"], dtype=np.float64)

    em_w, bg_w = _emission_grid(h_write, gl, obs, coh, sub.starts, sub.stops)
    em_f, bg_f = _emission_grid(h_frozen, gl, obs, coh, sub.starts, sub.stops)
    assert_allclose(em_f, em_w, rtol=1e-9, atol=1e-10)
    assert_allclose(bg_f, bg_w, rtol=1e-9, atol=1e-10)

    ef_w, eu_w, es_w = _emission_grid_with_code2(h_write, gl, obs, coh, sub.starts, sub.stops)
    ef_f, eu_f, es_f = _emission_grid_with_code2(h_frozen, gl, obs, coh, sub.starts, sub.stops)
    assert_allclose(ef_f, ef_w, rtol=1e-9, atol=1e-10)
    assert_allclose(eu_f, eu_w, rtol=1e-9, atol=1e-10)
    assert_allclose(es_f, es_w, rtol=1e-9, atol=1e-10)

    # Every compiled signature exercised above must be in the kernel's predeclared overloads!
    for fn in (_emission_grid, _emission_grid_with_code2):
        declared = set(fn.kernel_declaration.overloads)
        assert len(declared) == 4
        assert set(fn.signatures).issubset(declared)


def test_selection_tasks_context_expansion_and_run_refit_wire_h5_subbins():
    """BLOCKER-1 end-to-end regression: refit_tasks -> context_expansion -> _run_refit wires
    site_morgans into refit_component and sizes ResourceRequest memory with spec.cavity_bins."""
    fx = _build_sparse_wide_component(seed=44071, blocks=6, sites_per_block=40, block_span_morgans=0.048, duplicate_block=3)
    h_inf, gl, obs, cohort = fx["h_inf"], fx["gl"], fx["obs"], fx["cohort"]
    starts, stops, m = fx["starts"], fx["stops"], fx["site_morgans"]
    k, total = h_inf.shape
    blocks = len(starts)
    n = gl.shape[0]

    # Map Morgans to strictly increasing bp under a 5 cM/Mb map.
    positions = np.round(m / 5e-8).astype(np.int64) + 1000
    for i in range(1, len(positions)):
        if positions[i] <= positions[i - 1]:
            positions[i] = positions[i - 1] + 1
    gmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=5.0)
    sel_params = SelectionParameters()

    panels: list[LocalPanel] = []
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        calls_b = h_inf[:, lo:hi]
        panels.append(
            LocalPanel(
                block=b,
                site_start=lo,
                positions=positions[lo:hi],
                kept=np.ones(hi - lo, dtype=np.bool_),
                calls=calls_b,
                alt_probability=np.where(calls_b >= 0, calls_b, 0.5).astype(np.float64),
                support=np.full(calls_b.shape, 4.0, dtype=np.float64),
                has_depth=np.ones(n, dtype=np.bool_),
                unknown_slots=np.zeros(n, dtype=np.int8),
                unknown_mass=0.0,
            )
        )
    comp = ComponentPanel(
        index=0,
        start=0,
        stop=blocks,
        positions=positions,
        released=h_inf,
        inference=h_inf,
        kept=np.ones(total, dtype=np.bool_),
        alt_probability=np.where(h_inf >= 0, h_inf, 0.5).astype(np.float64),
        support=np.full(h_inf.shape, 4.0, dtype=np.float64),
        atomic_offsets=starts,
        atomic_site_starts=starts,
        rows=np.tile(np.arange(k, dtype=np.int32)[:, None], (1, blocks)),
    )
    evidence = SimpleNamespace(
        positions=positions,
        likelihoods=gl,
        observed=obs,
        loo_frequencies=cohort,
        search_alleles_reversed=False,
    )

    expansion = context_expansion(
        panels,
        (comp,),
        evidence,
        gmap,
        sel_params,
        unknown_mass=0.01,
        outlier_rate=0.0,
        allele_misread=0.0,
        contig="c1",
        round_name="l1",
        max_threads=2,
    )
    assert len(expansion.subtasks) == 1
    task_node = expansion.subtasks[0]
    spec = task_node.args[0]
    assert spec.site_morgans is not None
    assert not spec.h.flags.writeable
    assert spec.cavity_bins == 6 * 11  # 6 blocks with five occupied cells either side of the centre.
    assert spec.cavity_bins > len(spec.starts)
    assert task_node.resources.working_set_bytes == context_refit.refit_task_bytes(
        n, len(spec.columns), spec.cavity_bins, len(spec.h), 2, zero_distances=False
    )

    # Execute _run_refit end-to-end and verify wide-block single-carrier recovery on block 3!
    index, proposals, _changes, _fills, sites_out, founders_out, report = _run_refit(
        *task_node.args, **task_node.kwargs, threads=1
    )
    assert index == 0 and sites_out == total and founders_out == k
    assert report["gap_refit_unmasked_blocks"] == 1
    assert report["gap_refit_recovered_blocks"] == 1
    prop3 = proposals[3]
    lo3, hi3 = int(starts[3]), int(stops[3])
    assert prop3.calls.shape[0] == 4
    matches = [
        ri
        for ri in range(len(prop3.calls))
        if int((prop3.calls[ri] >= 0).sum()) >= 30
        and int(np.count_nonzero((prop3.calls[ri] >= 0) & (prop3.calls[ri] != fx["h_true"][3, lo3:hi3]))) == 0
    ]
    assert len(matches) == 1
    assert_array_equal(prop3.witnessed[matches[0]], prop3.calls[matches[0]] >= 0)


def test_wide_block_subbinned_whole_block_rescue_zero_self_leakage():
    """On a wide sub-binned block (4.0 cM -> 9 sub-bins/block), _cavity_block_rescue evaluates
    strictly-outside L, R, and C with zero sub-bin self-leakage: samples carrying duplicate partner
    r1 inside wide block 3 leak huge positive delta_own onto absent r5 under a per-sub-bin cavity,
    whereas whole-block rescue excludes all 9 sub-bins of block 3, gives zero excess on those
    samples and negative whole-block delta_own on absent r5, keeping (5, 3) unmasked while keeping
    real owner (1, 3) and genuine IBD wide block (2, 5)/(4, 5) intact."""
    rng = np.random.default_rng(44421)
    k, blocks, spb = 6, 8, 48
    total = blocks * spb
    starts = np.arange(0, total, spb, dtype=np.int64)
    stops = starts + spb
    # 4.0 cM per block -> 9 sub-bins per block at cavity_max_bin_morgans=0.005!
    m = np.empty(total, dtype=np.float64)
    cur = 0.0
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        if b > 0:
            cur += 0.001
        m[lo:hi] = cur + np.linspace(0.0, 0.04, spb)
        cur = float(m[hi - 1])
    intervals = endpoint_midpoint_intervals(m, starts, stops)
    sub = build_cavity_subbins(starts, stops, m, max_bin_morgans=0.005)
    assert int(sub.block_sub_stops[3] - sub.block_sub_starts[3]) == 9

    # Distinct founder haplotypes across every sub-bin of every block.
    h_true = rng.integers(0, 2, size=(k, total), dtype=np.int8)
    for lo_tag in range(0, total, 6):
        hi_tag = min(lo_tag + 4, total)
        for f in range(k):
            h_true[f, lo_tag:hi_tag] = (f >> np.arange(hi_tag - lo_tag)) & 1

    # Block 3: absent duplicate (row 5 duplicates row 1 across all 9 sub-bins of block 3).
    # Block 5: genuine multi-carrier IBD (row 4 matches row 2 across all 9 sub-bins, both carried steadily).
    lo3, hi3 = int(starts[3]), int(stops[3])
    lo5, hi5 = int(starts[5]), int(stops[5])
    h_true[4, lo5:hi5] = h_true[2, lo5:hi5]
    h_inf = h_true.copy()
    h_inf[5, lo3:hi3] = h_true[1, lo3:hi3]

    # Cohort for end-to-end wide-block unmasking + rescue:
    # - 12 steady carriers of (0, 1) (real owner r1 on block 3)
    # - 10 steady carriers of (0, 2) and 10 steady carriers of (3, 4) (genuine IBD wide block 5)
    # - 8 left-only flank carriers of r5 (0..2 -> r3 on 3..7) and 8 right-only (r3 on 0..3 -> r5 on 4..7):
    #   r5 is established on blocks 0..2 and 4..7, yet has 0 carriers inside wide block 3!
    n = 12 + 10 + 10 + 8 + 8
    pairs = np.zeros((n, blocks, 2), dtype=np.int64)
    idx = 0
    for _ in range(12):
        pairs[idx, :, 0], pairs[idx, :, 1] = 0, 1
        idx += 1
    for _ in range(10):
        pairs[idx, :, 0], pairs[idx, :, 1] = 0, 2
        idx += 1
    for _ in range(10):
        pairs[idx, :, 0], pairs[idx, :, 1] = 3, 4
        idx += 1
    for _ in range(8):
        pairs[idx, :3, 0], pairs[idx, :3, 1] = 0, 5
        pairs[idx, 3:, 0], pairs[idx, 3:, 1] = 0, 3
        idx += 1
    for _ in range(8):
        pairs[idx, :4, 0], pairs[idx, :4, 1] = 0, 3
        pairs[idx, 4:, 0], pairs[idx, 4:, 1] = 0, 5
        idx += 1

    dosage = np.zeros((n, total), dtype=np.int64)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        for s in range(n):
            dosage[s, lo:hi] = h_true[pairs[s, b, 0], lo:hi] + h_true[pairs[s, b, 1], lo:hi]
    gl, obs, coh = _gl_from_dosage(rng, dosage, depth=12.0, error=0.004)
    mult = local_row_multiplicity(h_inf, starts, stops)
    assert int(mult[1, 3]) == 2 and int(mult[5, 3]) == 2
    assert int(mult[2, 5]) == 2 and int(mult[4, 5]) == 2

    em_full, em_unc, em_self_c2 = _emission_grid_with_code2(h_inf, gl, obs, coh, sub.starts, sub.stops)
    sub_recomb = block_recombination_probability(
        sub.intervals_morgans, COPYING_RATE, len(sub.starts), spans_morgans=sub.spans_morgans
    )
    active = np.zeros(blocks, dtype=np.bool_)
    active[3] = True
    active[5] = True
    cid = _allele_class_ids(h_inf, starts, stops, active)
    cav_trial = np.empty_like(em_full)
    _fill_masked_emissions(
        h_inf, np.zeros((k, len(sub.starts)), dtype=np.bool_), em_full, gl, obs, coh, sub.starts, sub.stops, cav_trial
    )

    # 1. Direct sub-bin self-leakage probe: 8 samples carrying (2, 3) outside wide block 3 and switching
    #    into (0, 1) inside wide block 3. Naive per-subbin cavity self-leaks massive positive carrier mass
    #    and delta_own onto absent r5 across the sub-bins, whereas whole-block _cavity_block_rescue
    #    excludes all 9 sub-bins of block 3 and is invariant to the entire held-out likelihood table.
    n_leak = 8
    dos_leak = np.zeros((n_leak, total), dtype=np.int64)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        f0, f1 = (0, 1) if b == 3 else (2, 3)
        dos_leak[:, lo:hi] = h_true[f0, lo:hi] + h_true[f1, lo:hi]
    gl_l, obs_l, coh_l = _gl_from_dosage(rng, dos_leak, depth=12.0, error=0.004)
    ef_l, eu_l, es_l = _emission_grid_with_code2(h_inf, gl_l, obs_l, coh_l, sub.starts, sub.stops)
    l_leak, r_leak, c_leak, do_leak, _ = _cavity_block_rescue(
        ef_l.copy(), ef_l, eu_l, es_l, sub_recomb, sub.intervals_morgans,
        COPYING_RATE, 0.01, sub.block_sub_starts, sub.block_sub_stops, active, cid,
    )
    # Uncertain flanks can put real mass on a noncarrier. Directly test
    # leakage by blanking every emission in the held block. Its left, right
    # and joint cavity masses must not depend on any of those values.
    altered = ef_l.copy()
    altered[:, sub.block_sub_starts[3]:sub.block_sub_stops[3]] = 0.
    left, right, joint, _, _ = _cavity_block_rescue(
        altered, ef_l, eu_l, es_l, sub_recomb, sub.intervals_morgans,
        COPYING_RATE, 0.01, sub.block_sub_starts, sub.block_sub_stops, active, cid,
    )
    for before, after in ((l_leak, left), (r_leak, right), (c_leak, joint)):
        assert_allclose(before[:, 3], after[:, 3], rtol=1e-9, atol=1e-10)
    assert abs(float(do_leak[5, 3])) < 1.0
    cav_subbin = ef_l.copy()
    _carrier_weights(cav_subbin, sub.intervals_morgans, COPYING_RATE, 0.01, GapRefitParameters().background_count_band)
    cm_sb, do_sb, _ = _cavity_block_stats(cav_subbin, ef_l, eu_l, es_l, sub_recomb)
    s0_3, s1_3 = int(sub.block_sub_starts[3]), int(sub.block_sub_stops[3])
    assert float(cm_sb[5, s0_3:s1_3].mean()) > 2.0 + float(c_leak[5, 3])
    assert float(do_sb[5, s0_3:s1_3].sum()) > 30.0

    # 2. Full-cohort whole-block rescue: absent r5 has strongly negative whole-block delta_own and delta_mix
    #    (blocking false rescue), while real owner r1 (block 3) and genuine IBD twins r2, r4 (block 5) pass cleanly!
    l_exc, r_exc, c_exc, do_wb, dm_wb = _cavity_block_rescue(
        cav_trial, em_full, em_unc, em_self_c2, sub_recomb, sub.intervals_morgans,
        COPYING_RATE, 0.01, sub.block_sub_starts, sub.block_sub_stops, active, cid,
    )
    assert float(do_wb[5, 3]) < -20.0 and float(dm_wb[5, 3]) < 0.0
    assert float(c_exc[1, 3]) > 8.0 and float(do_wb[1, 3]) > 0.0 and float(dm_wb[1, 3]) > 0.0
    assert float(c_exc[2, 5]) > 6.0 and float(c_exc[4, 5]) > 6.0

    # 3. End-to-end cavity_zipper_unmask: ONLY absent wide block (5, 3) is unmasked; real owner (1, 3) and
    #    genuine IBD wide block (2, 5)/(4, 5) remain intact!
    res = cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, intervals, COPYING_RATE, 0.01, site_morgans=m,
    )
    expected = np.zeros((k, blocks), dtype=np.bool_)
    expected[5, 3] = True
    assert_array_equal(res.unmasked, expected)

    # Chromosome-mirror symmetry on the wide-block rescue path.
    m_rev = np.ascontiguousarray(m[-1] - m[::-1], dtype=np.float64)
    st_rev = np.ascontiguousarray(total - stops[::-1], dtype=np.int64)
    sp_rev = np.ascontiguousarray(total - starts[::-1], dtype=np.int64)
    iv_rev = np.ascontiguousarray(intervals[::-1], dtype=np.float64)
    res_rev = cavity_zipper_unmask(
        np.ascontiguousarray(h_inf[:, ::-1]), np.ascontiguousarray(mult[:, ::-1]),
        np.ascontiguousarray(gl[:, ::-1, :]), np.ascontiguousarray(obs[:, ::-1]),
        np.ascontiguousarray(coh[:, ::-1, :]), st_rev, sp_rev, iv_rev,
        COPYING_RATE, 0.01, site_morgans=m_rev,
    )
    assert_array_equal(res_rev.unmasked[:, ::-1], res.unmasked)
    assert_allclose(res_rev.delta_own[:, ::-1], res.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(res_rev.carrier_mass[:, ::-1], res.carrier_mass, rtol=1e-9, atol=1e-10)

