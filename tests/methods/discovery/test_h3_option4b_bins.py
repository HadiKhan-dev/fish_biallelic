"""H3 Option 4B decoupled Morgan HMM bins + jagged uint8 chunk pattern tables tests (Release 4.40.0).

Covers:
- Exact equivalence of Option 4B emissions and A-step costs vs direct per-site summation across
  ALL four emission modes:
    mode 0: all_unit & one_chunk_per_bin (1 site per bin, zero pattern tables)
    mode 1: all_unit & multi-site bins (pattern_chunk_sites=1 inside multi-site Morgan bins)
    mode 2: one_chunk_per_bin (Wave 0A Catch #4b direct 1-chunk-per-bin table lookup)
    mode 3: multi-chunk coldspot bins (multiple uint8 chunks per Morgan HMM bin)
- 800-site coldspot inside 0.01 cM: 1 HMM bin, 100 chunks, zero OOM, exact emissions.
- search_bytes upper-bounds PatternTables.max_possible_bytes() accurately without hardcoded 1024.
"""

from __future__ import annotations

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.science.discovery.blocks import chunk_layout, edge_penalties, hmm_bin_layout
from haplotype_reconstruction.science.discovery.fixed_k.assign import _emission_mode, assign
from haplotype_reconstruction.science.discovery.fixed_k.fit import prepare_workspace
from haplotype_reconstruction.science.discovery.fixed_k.workspace import search_bytes
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters

pytestmark = pytest.mark.method_unit("di03")

# Reassociated per-bin log-emission sums over up to 800 sites: 1e-9 relative / 1e-10 absolute
# is far above float rounding and far below the 2^-13-nat sample tie quantum.
COST_TOL = dict(rtol=1e-9, atol=1e-10)


def _direct_option4b_cost(likelihoods, observed, haplotypes, cohort, intervals, max_bin_morgans, mass):
    """Brute-force direct-site-summation Option 4B reference using exact per-edge penalties."""
    length = likelihoods.shape[1]
    morgans = np.zeros(length, dtype=np.float64)
    if length > 1:
        morgans[1:] = np.cumsum(np.maximum(intervals, 0.0))
    bin_starts, bin_stops = hmm_bin_layout(morgans, max_bin_morgans)
    k = haplotypes.shape[0]
    pen = edge_penalties(morgans, bin_starts, bin_stops, k)
    site_em = B.site_log_emissions(likelihoods, observed, haplotypes, cohort)
    per_bin = np.stack([site_em[..., s0:s1].sum(axis=-1) for s0, s1 in zip(bin_starts, bin_stops, strict=True)], axis=-1)
    u_entry = B.unknown_entry(mass, k)
    n, n_s, n_bins = per_bin.shape
    unk = B.unknown_copies(k)
    add_pen, drop_pen = max(float(u_entry), 0.0), max(-float(u_entry), 0.0)
    alpha = per_bin[:, :, 0] - (add_pen * unk + drop_pen * (2.0 - unk))[None, :]
    for b in range(1, n_bins):
        trans = B._transition_cost_matrix(k, float(pen[b - 1]), u_entry)
        alpha = (alpha[:, :, None] - trans[None, :, :]).max(axis=1) + per_bin[:, :, b]
    cost = -alpha.max(axis=1)
    cost[~observed.any(axis=1)] = 0.0
    return cost, bin_starts, bin_stops


@pytest.mark.parametrize(
    "case,expected_mode,length,intervals_m,chunk_sites",
    [
        # mode 0: every site > 0.025 cM apart -> 1 site per bin, 1 chunk per bin, all_unit=True
        ("unit_bins", 0, 12, np.full(11, 0.0005), 8),
        # mode 1: 4 sites per Morgan bin, pattern_chunk_sites=1 -> all_unit=True, multi-chunk bins
        ("unit_chunks_multi_site", 1, 20, np.full(19, 0.00007), 1),
        # mode 2 (Catch #4b): 4 sites per Morgan bin, chunk_sites=8 -> one_chunk_per_bin=True, all_unit=False
        ("one_chunk_per_bin", 2, 24, np.full(23, 0.00007), 8),
        # mode 3: 16 sites per Morgan bin, chunk_sites=4 -> 4 chunks per bin, all_unit=False, one_chunk_per_bin=False
        ("multi_chunk", 3, 32, np.full(31, 0.000016), 4),
    ],
)
def test_all_four_option4b_emission_modes_match_direct_site_summation(case, expected_mode, length, intervals_m, chunk_sites):
    rng = np.random.default_rng(100 + expected_mode)
    n, k = 10, 4
    likelihoods, observed = B.random_likelihoods(rng, n, length, missing=0.15)
    cohort = B.random_cohort(rng, n, length)
    rows = B.distinct_rows(rng, k, length)
    model = FixedKModelParameters(max_bin_morgans=0.00025, pattern_chunk_sites=chunk_sites)
    mass = 0.02
    ws = prepare_workspace(
        likelihoods,
        observed,
        model,
        bin_reset=B.BIN_RESET,
        intervals=intervals_m,
        cohort=cohort,
        unknown_copy_mass=mass,
    )
    assert _emission_mode(ws) == expected_mode
    if expected_mode in (0, 1):
        assert ws.all_unit
        assert ws.patterns.current_bytes() == 0
        assert ws.patterns.max_possible_bytes() == 0
    else:
        assert not ws.all_unit
        assert ws.one_chunk_per_bin == (expected_mode == 2)

    _, cost, _, _, rle = assign(ws, rows, with_ties=True, with_bins=True)
    ref_cost, ref_bs, ref_be = _direct_option4b_cost(
        likelihoods, observed, rows, cohort, intervals_m, model.max_bin_morgans, mass
    )
    np.testing.assert_array_equal(ws.bin_starts, ref_bs)
    np.testing.assert_array_equal(ws.bin_stops, ref_be)
    assert rle.n_bins == len(ref_bs)
    # All four modes agree with direct site summation within float64 reassociation tolerance.
    np.testing.assert_allclose(cost, ref_cost, **COST_TOL)


def test_one_chunk_per_bin_fast_path_matches_multi_chunk_exact():
    """Wave 0A Catch #4b: one_chunk_per_bin (mode 2) must give identical decisions and costs to
    multi_chunk (mode 3) on the exact same Morgan HMM bins."""
    rng = np.random.default_rng(77)
    n, length, k = 12, 24, 5
    likelihoods, observed = B.random_likelihoods(rng, n, length, missing=0.2)
    cohort = B.random_cohort(rng, n, length)
    rows = B.distinct_rows(rng, k, length)
    # 6 sites per Morgan bin (4 bins total)
    intervals = np.full(length - 1, 0.000045, dtype=np.float64)

    ws_fast = prepare_workspace(
        likelihoods,
        observed,
        FixedKModelParameters(max_bin_morgans=0.00025, pattern_chunk_sites=8),
        bin_reset=B.BIN_RESET,
        intervals=intervals,
        cohort=cohort,
    )
    ws_multi = prepare_workspace(
        likelihoods,
        observed,
        FixedKModelParameters(max_bin_morgans=0.00025, pattern_chunk_sites=3),
        bin_reset=B.BIN_RESET,
        intervals=intervals,
        cohort=cohort,
    )
    assert _emission_mode(ws_fast) == 2 and _emission_mode(ws_multi) == 3
    np.testing.assert_array_equal(ws_fast.bin_starts, ws_multi.bin_starts)
    np.testing.assert_array_equal(ws_fast.bin_stops, ws_multi.bin_stops)

    a_f, c_f, u_f, m_f, rle_f = assign(ws_fast, rows, with_ties=True, with_bins=True)
    a_m, c_m, u_m, m_m, rle_m = assign(ws_multi, rows, with_ties=True, with_bins=True)
    np.testing.assert_array_equal(a_f, a_m)
    np.testing.assert_array_equal(u_f, u_m)
    np.testing.assert_array_equal(m_f, m_m)
    np.testing.assert_array_equal(rle_f.seg_a, rle_m.seg_a)
    np.testing.assert_array_equal(rle_f.seg_b, rle_m.seg_b)
    np.testing.assert_allclose(c_f, c_m, **COST_TOL)


def test_800_site_coldspot_uses_one_hmm_bin_and_100_byte_chunks_without_oom():
    """An 800-site coldspot spanning 0.01 cM (< 0.025 cM) yields 1 HMM bin and 100 uint8 chunks
    (<= 256 slots each) and matches direct site summation."""
    rng = np.random.default_rng(800)
    n, length, k = 16, 800, 4
    likelihoods, observed = B.random_likelihoods(rng, n, length, missing=0.1)
    rows = B.distinct_rows(rng, k, length)
    intervals = np.full(length - 1, 0.0001 / (length - 1), dtype=np.float64)

    ws = prepare_workspace(
        likelihoods, observed, FixedKModelParameters(), bin_reset=B.BIN_RESET, intervals=intervals
    )
    assert ws.n_bins == 1
    assert ws.n_chunks == 100
    assert ws.patterns.max_width == 8
    assert not ws.all_unit and not ws.one_chunk_per_bin

    asgn, cost, slots, _, rle = assign(ws, rows, with_ties=True, with_bins=True)
    ref_cost, _, _ = _direct_option4b_cost(likelihoods, observed, rows, None, intervals, 0.00025, ws.unknown_copy_mass)
    np.testing.assert_allclose(cost, ref_cost, **COST_TOL)
    assert rle.n_bins == 1
    assert len(rle.seg_a) == n  # every sample has exactly 1 segment
    assert ws.patterns.current_bytes() <= ws.patterns.max_possible_bytes()
    assert ws.patterns.max_possible_bytes() <= search_bytes(n, length, k, max_chunk_sites=8)


def test_search_bytes_tracks_jagged_chunk_budget_not_legacy_1024():
    """search_bytes scales with actual chunk width (<= 256 slots) and upper-bounds PatternTables."""
    n = 64
    for sites, chunk_w in ((1, 8), (8, 8), (50, 8), (800, 8), (50, 4), (50, 1)):
        morgans = np.zeros(sites, dtype=np.float64)
        bs, be = hmm_bin_layout(morgans, 0.00025)
        cs, ce, _, _ = chunk_layout(bs, be, chunk_w)
        est = search_bytes(n, sites, 8, max_chunk_sites=chunk_w)
        max_slots = 0 if chunk_w == 1 else (1 << min(chunk_w, sites))
        pattern_upper = 3 * 8 * len(cs) * max_slots * n
        assert est > pattern_upper
    # Unit chunks allocate zero pattern tables, so search_bytes(w=1) < search_bytes(w=8) on wide blocks.
    assert search_bytes(200, 800, 10, max_chunk_sites=1) < search_bytes(200, 800, 10, max_chunk_sites=8)
    # Must be strictly less than the legacy 1024-slot 10-site estimate on an 800-site coldspot.
    legacy_patterns_only = 3 * 8 * 80 * 1024 * 500
    assert search_bytes(500, 800, 10, max_chunk_sites=8) - search_bytes(500, 800, 10, max_chunk_sites=1) < legacy_patterns_only


def test_heterogeneous_multibin_wgs_pattern_tables_and_validation():
    """Flat-jagged 2D PatternTables prevents rectangular bloat on heterogeneous WGS layouts
    (e.g. 1x8-site bin + 792x1-site bins at N=200, L=800, K=30), search_bytes bounds persistent
    tables + PatternTables + DP scratch, and invalid widths/parameters fail fast."""
    from haplotype_reconstruction.science.discovery.fixed_k.workspace import PatternTables

    n, length, k = 200, 800, 30
    diff1 = np.zeros((length, n), dtype=np.float64)
    w = np.zeros((length, n), dtype=np.float64)
    kw = np.zeros((length, n), dtype=np.float64)

    # Heterogeneous layout 1: one 8-site chunk + 792 unit chunks (previously 974 MB rectangular!).
    cs1 = np.concatenate([[0], np.arange(8, length, dtype=np.int64)])
    ce1 = np.concatenate([[8], np.arange(9, length + 1, dtype=np.int64)])
    pt1 = PatternTables(diff1, w, kw, cs1, ce1)
    assert pt1.max_total_slots == 1 + 255 + 792
    assert pt1.max_possible_bytes() < 15 * 1024 * 1024  # < 15 MB vs 974 MB rectangular bloat
    assert pt1.current_bytes() <= pt1.max_possible_bytes()

    # Heterogeneous layout 2: one 8-site chunk + 396 width-2 chunks.
    cs2 = np.concatenate([[0], np.arange(8, length, 2, dtype=np.int64)])
    ce2 = np.concatenate([[8], np.arange(10, length + 1, 2, dtype=np.int64)])
    pt2 = PatternTables(diff1, w, kw, cs2, ce2)
    assert pt2.max_total_slots == 1 + 255 + 396 * 3
    assert pt2.max_possible_bytes() < 15 * 1024 * 1024

    # Worst-case homogeneous layout (100x8-site chunks) still fits cleanly inside search_bytes.
    cs3 = np.arange(0, length, 8, dtype=np.int64)
    ce3 = cs3 + 8
    pt3 = PatternTables(diff1, w, kw, cs3, ce3)
    est = search_bytes(n, length, k, max_chunk_sites=8, threads=4)
    n_states = k * (k + 1) // 2 + k + 1
    actual_floor = 180 * n * length + pt3.max_possible_bytes() + 3 * 8 * n_states * length * 4
    assert est >= actual_floor
    assert pt1.max_possible_bytes() <= pt3.max_possible_bytes() <= est
    assert pt2.max_possible_bytes() <= pt3.max_possible_bytes() <= est

    # Parameter & chunk-width validation (MAJOR-4).
    with pytest.raises(ValueError, match="pattern_chunk_sites"):
        FixedKModelParameters(pattern_chunk_sites=0)
    with pytest.raises(ValueError, match="pattern_chunk_sites"):
        FixedKModelParameters(pattern_chunk_sites=9)
    with pytest.raises(ValueError, match="max_bin_morgans"):
        FixedKModelParameters(max_bin_morgans=-1e-4)
    with pytest.raises(ValueError, match="max_iterations"):
        FixedKModelParameters(max_iterations=-1)
    with pytest.raises(ValueError, match="chunk widths"):
        PatternTables(diff1, w, kw, np.array([0], dtype=np.int64), np.array([9], dtype=np.int64))
    with pytest.raises(ValueError, match="chunk widths"):
        PatternTables(diff1, w, kw, np.array([0], dtype=np.int64), np.array([0], dtype=np.int64))
