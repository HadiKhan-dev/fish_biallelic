"""Wave 3F behaviour-preserving perf, memory, and cycle-policy tests for Discovery, Fixed-K & Selection.

Covers:
- B-028: compiled/RLE `_bin_resolving_samples_at_site` & `gauge_starts`
- B-029: fused sample-parallel `_diplotype_responsibility` (zero 3D F-order tensor)
- B-033: `ScoreWorkspace` thread propagation + parallel candidate-bank batch scoring
- B-034, B-035: thread-scaled frontier budget, transposed `(n_bins, n_states)` DP, preallocated scratch, parallel RLE compaction
- B-036: exact `min_pen + unknown_entry > 0` non-switching Viterbi certificate with `-2 * unknown_entry` upper bound
- B-151: canonical visit-order-invariant `_best_cycle_state` with `cycle_policy.reverse`
- B-153: O(N * segs * K^2) single-pass scatter in `fractional_buckets` & `_rle_fractional_buckets`
- B-156: effective non-commuting tie recording in `FixedKWorkspace.remember_transition`
- B-281: fused single-pass `FixedKWorkspace.__init__` sample tables
- B-148: `_Archive` O(1) twin lookup & cached `beam_classes`, reduced `state_key`/`canonical_solution` churn
- B-277: per-component hash table in `_cliques.py`, segment-outer `release.py`, single `cumulative_morgans` in `discovery/tasks.py`
- B-154 & B-172 caller: C-contiguous cavity slices in `context_refit.py` and exact `B_sub` (`cavity_bins`) byte sizing
- B-155: deferred exact posterior E-step on losing selection proposals (`with_posteriors=False`)
- B-157: spatial-grid `_Starts`, chunked bit-packed Hamming distances, buffer-reusing/fast-path `_merge_certificates`
- Kernel overload audit across all modified Wave 3F modules.

All continuous tolerances follow AGENTS.md §2.6 (`rtol >= 1e-9, atol >= 1e-10` with rationale).
"""

from __future__ import annotations

import math
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.core.ties import TieCounter, TiePolicy, tie_classes
from haplotype_reconstruction.science.discovery import _cliques, marginal, moves, release, residual_births, search as d_search
from haplotype_reconstruction.science.discovery.blocks import partition_blocks
from haplotype_reconstruction.science.discovery.fixed_k import assign as fk_assign
from haplotype_reconstruction.science.discovery.fixed_k import fit as fk_fit
from haplotype_reconstruction.science.discovery.fixed_k import update as fk_update
from haplotype_reconstruction.science.discovery.fixed_k import workspace as fk_workspace
from haplotype_reconstruction.science.discovery.panel import BinAssignments, canonical_solution, panel_key
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters, FixedKModelParameters
from haplotype_reconstruction.science.discovery.run import bin_reset, block_bin_reset, block_intervals
from haplotype_reconstruction.science.selection import bank, context_refit
from haplotype_reconstruction.science.selection import fit as sel_fit
from haplotype_reconstruction.science.selection import objective as sel_obj
from haplotype_reconstruction.science.selection import search as sel_search
from haplotype_reconstruction.science.selection.parameters import (
    PROPOSAL_FREQUENCY_TIE,
    CandidateBankParameters,
    ContextRefitParameters,
    PathSearchParameters,
)
from haplotype_reconstruction.science.shared.copying_model import EXACT, PathWorkspace
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE
from tests.methods.assembly_u.test_gap_refit import _build_stretch_fixture
from tests.methods.discovery import _discovery_builders as DB
from tests.methods.selection import _builders as SB

# Continuous float64 tolerance well above ULP / FMA / reduction-order drift and far below scientific scale (§2.6).
FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)


def _make_recombinant_block(seed: int = 44301, n_nonrec: int = 14, n_rec: int = 8, length: int = 48, k: int = 4):
    """Multi-bin recombinant block with K founders and samples switching mid-block."""
    rng = np.random.default_rng(seed)
    founders = np.zeros((k, length), dtype=np.int64)
    founders[0] = rng.integers(0, 2, length)
    founders[1] = 1 - founders[0]
    for r in range(2, k):
        split = (r * length) // (k + 1)
        founders[r] = np.concatenate([founders[r % 2, :split], founders[(r + 1) % 2, split:]])
        founders[r, r::3] ^= 1
    while len({row.tobytes() for row in founders}) < k:
        founders[-1] = rng.integers(0, 2, length)
    n = n_nonrec + n_rec
    genotypes = np.empty((n, length), dtype=np.int64)
    for s in range(n_nonrec):
        a = s % k
        b = (s // k) % k
        genotypes[s] = founders[a] + founders[b]
    mid = length // 2
    for idx in range(n_rec):
        s = n_nonrec + idx
        genotypes[s, :mid] = founders[0, :mid] + founders[1, :mid]
        genotypes[s, mid:] = founders[0, mid:] + founders[min(2, k - 1), mid:]
    gl, obs = DB.read_likelihoods(rng, genotypes, depth=7.0, error=0.01)
    intervals = np.full(length - 1, 0.010 / (length - 1), dtype=np.float64)
    cohort = DB.random_cohort(rng, n, length)
    return founders, gl, obs, cohort, intervals


# ---------------------------------------------------------------------------
# B-028: compiled/RLE `_bin_resolving_samples_at_site` & `gauge_starts`
# ---------------------------------------------------------------------------


def _naive_bin_resolving_samples_at_site(rle: BinAssignments, site: int, side: np.ndarray, k: int):
    """Reference pure-Python scan of RLE segments covering `site` with both founders on same cut side."""
    n = len(rle.seg_offsets) - 1
    out_s, out_a, out_b = [], [], []
    for s in range(n):
        for seg in range(int(rle.seg_offsets[s]), int(rle.seg_offsets[s + 1])):
            lo = int(rle.bin_starts[rle.seg_bstart[seg]])
            hi = int(rle.bin_stops[rle.seg_bstop[seg] - 1])
            if lo <= site < hi:
                a = int(rle.seg_a[seg])
                b = int(rle.seg_b[seg])
                if a < k and b < k and bool(side[a]) == bool(side[b]):
                    out_s.append(s)
                    out_a.append(a)
                    out_b.append(b)
                break
    return (
        np.asarray(out_s, dtype=np.int64),
        np.asarray(out_a, dtype=np.int64),
        np.asarray(out_b, dtype=np.int64),
    )


def _naive_rle_gauge_flips(haplotypes, likelihoods, sites, side, rle, quantum, tiny):
    """Independent pure-Python reference for RLE sitewise gauge flip decisions using math.fsum."""
    k = haplotypes.shape[0]
    flips = np.zeros(len(sites), dtype=np.bool_)
    for pos, site in enumerate(sites):
        s_idx, a_idx, b_idx = _naive_bin_resolving_samples_at_site(rle, int(site), side, k)
        if len(s_idx) == 0:
            continue
        cur_terms = []
        opp_terms = []
        for s, a, b in zip(s_idx, a_idx, b_idx, strict=True):
            dosage = int(haplotypes[a, site] + haplotypes[b, site])
            v_cur = float(likelihoods[s, site, dosage])
            v_opp = float(likelihoods[s, site, 2 - dosage])
            cur_terms.append(math.log(v_cur if v_cur > tiny else tiny))
            opp_terms.append(math.log(v_opp if v_opp > tiny else tiny))
        current = -math.fsum(cur_terms)
        opposite = -math.fsum(opp_terms)
        if opposite < current - quantum:
            flips[pos] = True
    return flips


def test_b028_bin_resolving_samples_and_rle_gauge_starts_equivalence():
    founders, gl, obs, cohort, intervals = _make_recombinant_block(seed=44302, k=4, length=48)
    hap = founders.copy()
    gauge_cols = np.array([2, 7, 15, 23, 24, 31, 40, 47], dtype=np.int64)
    for idx, col in enumerate(gauge_cols):
        val = idx % 2
        hap[0, col] = val
        hap[1, col] = val
        hap[2, col] = 1 - val
        hap[3, col] = 1 - val
    rng = np.random.default_rng(443021)
    n_nonrec, n_rec = 14, 8
    n = n_nonrec + n_rec
    genotypes = np.empty((n, 48), dtype=np.int64)
    for s in range(n_nonrec):
        genotypes[s] = hap[s % 4] + hap[(s // 4) % 4]
    for idx in range(n_rec):
        s = n_nonrec + idx
        genotypes[s, :24] = hap[0, :24] + hap[1, :24]
        genotypes[s, 24:] = hap[0, 24:] + hap[2, 24:]
    gl, obs = DB.read_likelihoods(rng, genotypes, depth=12.0, error=0.01)
    ws = fk_fit.prepare_workspace(
        gl, obs, FixedKModelParameters(), bin_reset=0.05, intervals=intervals, cohort=cohort, threads=1
    )
    assert ws.n_bins > 8
    asgn, cost, unk, _, rle = fk_assign.assign(ws, hap, with_ties=True, with_bins=True)
    assert any(int(rle.seg_offsets[s + 1] - rle.seg_offsets[s]) >= 2 for s in range(len(gl)))

    side = np.array([False, False, True, True], dtype=np.bool_)
    k = hap.shape[0]
    sites = np.flatnonzero(moves._gauge_sites(hap, side)).astype(np.int64)
    assert len(sites) >= len(gauge_cols)
    tiny = float(np.finfo(np.float64).tiny)
    got_flips = moves._gauge_rle_sitewise_flips(
        moves._ro_view(hap, np.int64),
        moves._ro_view(gl, np.float64),
        moves._ro_view(sites, np.int64),
        moves._ro_view(side, np.bool_),
        moves._ro_view(rle.bin_starts, np.int64),
        moves._ro_view(rle.bin_stops, np.int64),
        moves._ro_view(rle.seg_offsets, np.int32),
        moves._ro_view(rle.seg_bstart, np.int32),
        moves._ro_view(rle.seg_bstop, np.int32),
        moves._ro_view(rle.seg_a, np.int16),
        moves._ro_view(rle.seg_b, np.int16),
        k,
        1e-9,
        tiny,
    )
    ref_flips = _naive_rle_gauge_flips(hap, gl, sites, side, rle, 1e-9, tiny)
    assert_array_equal(got_flips, ref_flips)

    # Read-only side arrays must hit the exact same single readonly overload with zero new compilations.
    sigs_gauge_before = set(moves._gauge_rle_sitewise_flips.signatures)

    # Full `gauge_starts` with RLE must be strictly 0/1 REF/ALT swap equivariant!
    fit_rec = fk_fit.fit_starts(ws, [hap], max_iterations=0)[0]
    sol = canonical_solution(fit_rec, ws)
    side_canon = np.array([False, False, True, True], dtype=np.bool_)
    g_fwd = moves.gauge_starts(sol, gl, (side_canon,), ws.quanta.nll)
    side_canon_ro = side_canon.copy()
    side_canon_ro.flags.writeable = False
    g_fwd_ro = moves.gauge_starts(sol, gl, (side_canon_ro,), ws.quanta.nll)
    assert [panel_key(a) for a in g_fwd_ro] == [panel_key(a) for a in g_fwd]
    assert set(moves._gauge_rle_sitewise_flips.signatures) == sigs_gauge_before
    assert len(moves._gauge_rle_sitewise_flips.signatures) == 1
    ws_swap = fk_fit.prepare_workspace(
        np.ascontiguousarray(gl[..., ::-1]),
        obs,
        FixedKModelParameters(),
        bin_reset=0.05,
        intervals=intervals,
        cohort=np.ascontiguousarray(cohort[..., ::-1]),
        threads=1,
    )
    sol_swap = canonical_solution(fk_fit.fit_starts(ws_swap, [1 - hap], max_iterations=0)[0], ws_swap)
    # Match canonical row permutation between `sol` and `sol_swap` (`1 - sol.haplotypes` reversed is `sol_swap.haplotypes`).
    inv_map = [int(np.flatnonzero(np.all(sol_swap.haplotypes == (1 - row), axis=1))[0]) for row in sol.haplotypes]
    side_swap = np.zeros(k, dtype=np.bool_)
    for idx, mapped in enumerate(inv_map):
        side_swap[mapped] = side_canon[idx]
    g_swap = moves.gauge_starts(sol_swap, np.ascontiguousarray(gl[..., ::-1]), (side_swap,), ws_swap.quanta.nll)
    fwd_keys = {panel_key(1 - arr) for arr in g_fwd}
    swap_keys = {panel_key(arr) for arr in g_swap}
    assert fwd_keys == swap_keys


# ---------------------------------------------------------------------------
# B-029: fused sample-parallel `_diplotype_responsibility`
# ---------------------------------------------------------------------------


def _ref_diplotype_responsibility(ll: np.ndarray, hap: np.ndarray, pair_i: np.ndarray, pair_j: np.ndarray) -> np.ndarray:
    n, length, _ = ll.shape
    n_pairs = len(pair_i)
    if n_pairs == 1:
        return np.ones((n, 1), dtype=np.float64)
    if n == 0:
        return np.empty((0, n_pairs), dtype=np.float64)
    out = np.empty((n, n_pairs), dtype=np.float64)
    for p in range(n_pairs):
        g = hap[pair_i[p]] + hap[pair_j[p]]
        out[:, p] = ll[:, np.arange(length), g].sum(axis=1)
    out -= out.max(axis=1, keepdims=True)
    np.exp(out, out=out)
    out /= out.sum(axis=1, keepdims=True)
    return out


@pytest.mark.parametrize("k", [1, 2, 6, 30])
def test_b029_diplotype_responsibility_equivalence_and_edge_cases(k):
    rng = np.random.default_rng(44303 + k)
    n, length = 18, 28
    gl, _ = DB.random_likelihoods(rng, n, length, missing=0.15)
    ll = np.log(gl)
    hap = rng.integers(0, 2, size=(k, length), dtype=np.int64)
    pair_i, pair_j = fk_assign.pair_indices(k)

    got = residual_births._diplotype_responsibility(ll, hap, pair_i, pair_j)
    ref = _ref_diplotype_responsibility(ll, hap, pair_i, pair_j)
    assert_allclose(got, ref, **FLOAT_TOL)
    assert_allclose(got.sum(axis=1), np.ones(n), **FLOAT_TOL)

    ll_ro = ll.copy()
    hap_ro = hap.copy()
    ll_ro.setflags(write=False)
    hap_ro.setflags(write=False)
    got_ro = residual_births._diplotype_responsibility(ll_ro, hap_ro, pair_i, pair_j)
    assert_allclose(got_ro, ref, **FLOAT_TOL)

    got_empty_n = residual_births._diplotype_responsibility(ll[:0], hap, pair_i, pair_j)
    assert got_empty_n.shape == (0, len(pair_i))
    got_empty_l = residual_births._diplotype_responsibility(ll[:, :0, :], hap[:, :0], pair_i, pair_j)
    assert_allclose(got_empty_l, np.full((n, len(pair_i)), 1.0 / len(pair_i)), **FLOAT_TOL)


def test_b029_diplotype_responsibility_peak_memory_k30():
    rng = np.random.default_rng(44304)
    n, length, k = 64, 64, 30
    gl, _ = DB.random_likelihoods(rng, n, length, missing=0.1)
    ll = np.log(gl)
    hap = rng.integers(0, 2, size=(k, length), dtype=np.int64)
    pair_i, pair_j = fk_assign.pair_indices(k)
    _ = residual_births._diplotype_responsibility(ll[:4], hap, pair_i, pair_j)

    tracemalloc.start()
    try:
        out = residual_births._diplotype_responsibility(ll, hap, pair_i, pair_j)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert out.shape == (n, len(pair_i))
    assert peak < 2 * 1024 * 1024


# ---------------------------------------------------------------------------
# B-033: `ScoreWorkspace` thread propagation & parallel candidate-bank scoring
# ---------------------------------------------------------------------------


def test_b033_score_workspace_threads_and_parallel_candidate_bank():
    rng = np.random.default_rng(44305)
    sim = DB.simulate_block(44305, n=24, length=24, k=3, depth=5.0)
    intervals = np.full(23, 0.004, dtype=np.float64)
    cohort = DB.random_cohort(rng, 24, 24)
    model = FixedKModelParameters()

    sw_t2 = marginal.ScoreWorkspace(
        sim.likelihoods, sim.observed, intervals, 0.01, cohort=cohort, threads=2
    )
    assert sw_t2.prepared._threads == 2

    ws_fk = fk_fit.prepare_workspace(
        sim.likelihoods, sim.observed, model, bin_reset=DB.BIN_RESET, intervals=intervals, cohort=cohort, threads=1
    )
    row_sets = [DB.distinct_rows(np.random.default_rng(100 + s_idx), 3, 24) for s_idx in range(6)]
    fits = fk_fit.fit_starts(ws_fk, row_sets, max_iterations=0)
    solutions = [canonical_solution(fit_rec, ws_fk) for fit_rec in fits]

    active = np.ones(len(sim.observed), dtype=np.bool_)
    sw_ser = marginal.ScoreWorkspace(
        sim.likelihoods, sim.observed, intervals, 0.01, cohort=cohort, threads=1, map_work=map
    )
    scores_ser = marginal.score_solutions(sw_ser, solutions, active)

    with ThreadPoolExecutor(max_workers=2) as pool:
        sw_par = marginal.ScoreWorkspace(
            sim.likelihoods, sim.observed, intervals, 0.01, cohort=cohort, threads=2, map_work=pool.map
        )
        scores_par = marginal.score_solutions(sw_par, solutions, active)
        assert sw_par.prepared._threads == 2

    assert len(scores_par) == len(scores_ser)
    for ps, pp in zip(scores_ser, scores_par, strict=True):
        assert_allclose(pp.log_likelihood, ps.log_likelihood, **FLOAT_TOL)
        assert_allclose(pp.log_k_prior, ps.log_k_prior, **FLOAT_TOL)
        assert_allclose(pp.log_set_code, ps.log_set_code, **FLOAT_TOL)
        assert_allclose(pp.log_score, ps.log_score, **FLOAT_TOL)

    start = sim.founders.copy()
    alt1 = start.copy()
    alt1[0, 0] ^= 1
    alt2 = start.copy()
    alt2[1, 3] ^= 1
    alt3 = start.copy()
    alt3[2, 5] ^= 1
    d_cfg = DiscoveryParameters()
    b_cfg = CandidateBankParameters()

    batch_sizes: list[int] = []

    def spy_map(fn, items):
        seq = list(items)
        batch_sizes.append(len(seq))
        return [fn(item) for item in seq]

    res_ser = bank.candidate_bank(
        sim.likelihoods,
        sim.observed,
        start,
        (alt1, alt2, alt3),
        d_cfg,
        b_cfg,
        reverse=False,
        bin_reset=DB.BIN_RESET,
        intervals=intervals,
        alternatives=(alt1, alt2),
        unknown_mass=0.01,
        cohort=cohort,
        threads=1,
        map_work=map,
    )
    res_spy = bank.candidate_bank(
        sim.likelihoods,
        sim.observed,
        start,
        (alt1, alt2, alt3),
        d_cfg,
        b_cfg,
        reverse=False,
        bin_reset=DB.BIN_RESET,
        intervals=intervals,
        alternatives=(alt1, alt2),
        unknown_mass=0.01,
        cohort=cohort,
        threads=2,
        map_work=spy_map,
    )
    assert any(sz >= 2 for sz in batch_sizes), f"Expected multi-panel batch in candidate_bank, got {batch_sizes}"

    with ThreadPoolExecutor(max_workers=2) as pool:
        res_par = bank.candidate_bank(
            sim.likelihoods,
            sim.observed,
            start,
            (alt1, alt2, alt3),
            d_cfg,
            b_cfg,
            reverse=False,
            bin_reset=DB.BIN_RESET,
            intervals=intervals,
            alternatives=(alt1, alt2),
            unknown_mass=0.01,
            cohort=cohort,
            threads=2,
            map_work=pool.map,
        )
    for res_check in (res_spy, res_par):
        assert len(res_check[0]) == len(res_ser[0])
        for s_arr, p_arr in zip(res_ser[0], res_check[0], strict=True):
            assert_array_equal(p_arr, s_arr)
        assert_array_equal(res_check[1], res_ser[1])
        assert res_check[2] == res_ser[2]


# ---------------------------------------------------------------------------
# B-034 & B-035: transposed DP, preallocated scratch, parallel RLE & frontier
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expected_mode,chunk_sites,iv_scale",
    [
        (0, 1, 5.0),   # all_unit & one_chunk_per_bin (1 site/bin)
        (1, 1, 0.25),  # all_unit & multi-site bins
        (2, 8, 0.35),  # multi-site chunks & one_chunk_per_bin
        (3, 2, 0.25),  # multi-site chunks & multi-chunk bins
    ],
)
def test_b034_b035_transposed_dp_parallel_and_frontier_equivalence(expected_mode, chunk_sites, iv_scale):
    """Covers all 4 emission modes (0, 1, 2, 3), serial vs parallel A-step with multi-tied samples
    (triggering parallel multi-tied RLE refill), and scalar vs frontier-parallel fits."""
    founders, gl, obs, cohort, intervals = _make_recombinant_block(seed=44306, n_nonrec=16, n_rec=8, length=32, k=3)
    iv = intervals * iv_scale
    tied_hap = np.vstack([founders, founders[:1]]).copy()
    model = FixedKModelParameters(pattern_chunk_sites=chunk_sites)

    ws1 = fk_fit.prepare_workspace(
        gl, obs, model, bin_reset=DB.BIN_RESET, intervals=iv, cohort=cohort, threads=1
    )
    ws2 = fk_fit.prepare_workspace(
        gl, obs, model, bin_reset=DB.BIN_RESET, intervals=iv, cohort=cohort, threads=2
    )
    assert fk_assign._emission_mode(ws1) == expected_mode

    for panel in (founders, tied_hap):
        a1, c1, u1, m1, rle1 = fk_assign.assign(ws1, panel, with_ties=True, with_bins=True)
        a2, c2, u2, m2, rle2 = fk_assign.assign(ws2, panel, with_ties=True, with_bins=True)
        assert_array_equal(a2, a1)
        assert_allclose(c2, c1, **FLOAT_TOL)
        assert_array_equal(u2, u1)
        assert_array_equal(m2, m1)
        assert_array_equal(rle2.seg_offsets, rle1.seg_offsets)
        assert_array_equal(rle2.seg_bstart, rle1.seg_bstart)
        assert_array_equal(rle2.seg_bstop, rle1.seg_bstop)
        assert_array_equal(rle2.seg_a, rle1.seg_a)
        assert_array_equal(rle2.seg_b, rle1.seg_b)
        assert_array_equal(rle2.tie_offsets, rle1.tie_offsets)
        assert_array_equal(rle2.tie_states, rle1.tie_states)

    _, _, _, _, rle_tied = fk_assign.assign(ws2, tied_hap, with_ties=True, with_bins=True)
    assert len(rle_tied.tie_states) > 0

    rng = np.random.default_rng(44307)
    starts = [DB.distinct_rows(rng, 3, gl.shape[1]) for _ in range(6)]
    ws_scalar = fk_fit.prepare_workspace(
        gl, obs, model, bin_reset=DB.BIN_RESET, intervals=iv, cohort=cohort, threads=1
    )
    ws_front = fk_fit.prepare_workspace(
        gl, obs, model, bin_reset=DB.BIN_RESET, intervals=iv, cohort=cohort, threads=2
    )
    scalar_res = [fk_fit.fit_starts(ws_scalar, [st], max_iterations=4)[0] for st in starts]
    front_res = fk_fit.fit_starts(ws_front, starts, max_iterations=4)
    for sc, fr in zip(scalar_res, front_res, strict=True):
        assert_array_equal(fr[0], sc[0])
        assert_array_equal(fr[1], sc[1])
        assert_allclose(fr[5], sc[5], **FLOAT_TOL)
        assert fr[4] == sc[4]


def test_b034_frontier_buffer_budget_scales_with_threads():
    assert fk_fit._FRONTIER_BUFFER_BYTES_PER_THREAD > 0
    budget_t1 = max(fk_fit._FRONTIER_BUFFER_BYTES, fk_fit._FRONTIER_BUFFER_BYTES_PER_THREAD * 1)
    budget_t32 = max(fk_fit._FRONTIER_BUFFER_BYTES, fk_fit._FRONTIER_BUFFER_BYTES_PER_THREAD * 32)
    assert budget_t1 == 32 * 1024 * 1024
    assert budget_t32 == 32 * fk_fit._FRONTIER_BUFFER_BYTES_PER_THREAD
    assert budget_t32 > budget_t1
    b1 = fk_workspace.search_bytes(samples=100, sites=64, founders=30, snps_per_bin=8, threads=1)
    b32 = fk_workspace.search_bytes(samples=100, sites=64, founders=30, snps_per_bin=8, threads=32)
    assert b32 > b1


# ---------------------------------------------------------------------------
# B-036: exact `min_pen + unknown_entry > 0` non-switching certificate
# ---------------------------------------------------------------------------


def _brute_force_viterbi_exact(
    em_bn: np.ndarray, first: np.ndarray, second: np.ndarray, penalties: np.ndarray, unknown_entry: float, k: int
) -> float:
    """Exhaustive O(B * S^2) Viterbi reference over all unordered state pairs (A37-07 symmetric add_pen/drop_pen)."""
    n_bins, n_states = em_bn.shape
    n_pairs = len(first)
    st_a = np.empty(n_states, dtype=np.int64)
    st_b = np.empty(n_states, dtype=np.int64)
    for st in range(n_pairs):
        st_a[st], st_b[st] = first[st], second[st]
    for r in range(k):
        st_a[n_pairs + r], st_b[n_pairs + r] = r, k
    st_a[n_pairs + k], st_b[n_pairs + k] = k, k

    def u_count(st: int) -> int:
        return (1 if st_a[st] == k else 0) + (1 if st_b[st] == k else 0)

    add_pen = max(float(unknown_entry), 0.0)
    drop_pen = max(-float(unknown_entry), 0.0)
    dp = em_bn[0].copy()
    for st in range(n_states):
        u_s = u_count(st)
        dp[st] -= u_s * add_pen + (2 - u_s) * drop_pen
    for b in range(n_bins - 1):
        pen = float(penalties[b])
        nxt = np.full(n_states, -np.inf, dtype=np.float64)
        for cur in range(n_states):
            a2, b2 = int(st_a[cur]), int(st_b[cur])
            best = -np.inf
            for prev in range(n_states):
                a1, b1 = int(st_a[prev]), int(st_b[prev])
                if a1 == a2 and b1 == b2:
                    tc = 0.0
                else:
                    d = 1.0 if (a1 == a2 or a1 == b2 or b1 == a2 or b1 == b2) else 2.0
                    add_unk = max(0, u_count(cur) - u_count(prev))
                    drop_unk = max(0, u_count(prev) - u_count(cur))
                    tc = d * pen + float(add_unk) * add_pen + float(drop_unk) * drop_pen
                val = dp[prev] - tc
                if val > best:
                    best = val
            nxt[cur] = best + em_bn[b + 1, cur]
        dp = nxt
    return float(np.max(dp))


def test_b036_counterexample_2bin_negative_unknown_entry():
    """Explicit 2-bin edge case under A37-07 symmetric add_pen/drop_pen (unknown_entry=-4.0, min_pen=6.0).
    Optimal switching path `(U,U)->(0,U)` scores `-10.0` (0 - (6 + 4) + 0), strictly beating constant `(U,U)`
    at `-12.0`. The exact `m_all - min_pen < v_const` bound (`-6.0 > -12.0`) does NOT falsely certify and
    recovers the exact reversible switch (identical under chromosome reversal!)."""
    k = 1
    first, second = fk_assign.pair_indices(k)
    em_bn = np.array(
        [
            [-100.0, -12.0, 0.0],
            [-100.0, 0.0, -12.0],
        ],
        dtype=np.float64,
    )
    penalties = np.array([6.0], dtype=np.float64)
    unknown_entry = -4.0
    tie = 1e-9

    ref_best = _brute_force_viterbi_exact(em_bn, first, second, penalties, unknown_entry, k)
    assert_allclose(ref_best, -10.0, **FLOAT_TOL)

    m_all = float(em_bn.max(axis=1).sum())
    v_const = -12.0
    assert not ((m_all - penalties[0]) < v_const)  # Exact bound DOES NOT certify!

    a_t = np.empty_like(em_bn)
    b_t = np.empty_like(em_bn)
    opt_score = fk_assign._viterbi_12_fb_inplace(
        np.ascontiguousarray(em_bn, dtype=np.float64), first, second, penalties, float(unknown_entry), int(k),
        a_t, b_t, np.empty(k), np.empty(k), np.empty(em_bn.shape[1]), np.empty(k), np.empty(k),
    )
    marginals = (a_t + b_t).T
    assert_allclose(opt_score, ref_best, **FLOAT_TOL)
    ties_out = marginals >= (opt_score - tie)
    assert_array_equal(ties_out[:, 0], np.array([False, False, True]))
    assert_array_equal(ties_out[:, 1], np.array([False, True, False]))


def test_b036_randomized_exhaustive_viterbi_equivalence_negative_unknown_entry():
    """Randomized exhaustive-Viterbi equivalence test covering `unknown_entry < 0` with BOTH
    `min_pen + unknown_entry > 0` and `min_pen + unknown_entry <= 0`: under the A37-07 symmetric
    add_pen/drop_pen convention, every bin-0 penalty is >= 0 and every switching edge costs >= min_pen > 0,
    so `m_all - min_pen < v_const - tie` is sound and certifies cleanly across both regimes!"""
    rng = np.random.default_rng(44308)

    def _run_case(k: int, n_bins: int, unknown_entry: float, min_pen: float, em_bn: np.ndarray, tie: float = 1e-9):
        first, second = fk_assign.pair_indices(k)
        n_states = em_bn.shape[1]
        penalties = np.full(n_bins - 1, min_pen, dtype=np.float64)
        const_tot = np.zeros(n_states, dtype=np.float64)
        m_all = 0.0
        for b in range(n_bins):
            row_max = -np.inf
            for st in range(n_states):
                v = em_bn[b, st]
                const_tot[st] += v
                if v > row_max:
                    row_max = v
            m_all += row_max
        n_pairs = len(first)
        add_pen = max(float(unknown_entry), 0.0)
        drop_pen = max(-float(unknown_entry), 0.0)
        for p in range(n_pairs):
            const_tot[p] -= 2.0 * drop_pen
        for r in range(k):
            const_tot[n_pairs + r] -= add_pen + drop_pen
        const_tot[n_pairs + k] -= 2.0 * add_pen
        v_const = float(np.max(const_tot))
        can_cert = min_pen > 0.0
        certified = bool(can_cert and (m_all - min_pen) < (v_const - tie))

        ref_best = _brute_force_viterbi_exact(em_bn, first, second, penalties, unknown_entry, k)
        a_t = np.empty_like(em_bn)
        b_t = np.empty_like(em_bn)
        got_best = fk_assign._viterbi_12_fb_inplace(
            np.ascontiguousarray(em_bn, dtype=np.float64), first, second, penalties, float(unknown_entry), int(k),
            a_t, b_t, np.empty(k), np.empty(k), np.empty(em_bn.shape[1]), np.empty(k), np.empty(k),
        )
        marginals = (a_t + b_t).T
        assert_allclose(got_best, ref_best, **FLOAT_TOL)
        if certified:
            assert_allclose(ref_best, v_const, **FLOAT_TOL)
            const_tied = const_tot >= (v_const - tie)
            got_ties = marginals >= (got_best - tie)
            for b in range(n_bins):
                assert_array_equal(got_ties[:, b], const_tied)
        return certified

    # Case A: unknown_entry < 0 AND min_pen + unknown_entry > 0 across 90 diverse instances
    cert_hits_pos = 0
    for trial in range(90):
        k = int(rng.integers(1, 5))
        n_bins = int(rng.integers(2, 6))
        n_states = k * (k + 1) // 2 + k + 1
        unknown_entry = -float(rng.uniform(0.2, 5.0))
        min_pen = -unknown_entry + float(rng.uniform(0.1, 15.0))
        if trial % 3 == 0:
            em_bn = rng.uniform(-12.0, -4.0, size=(n_bins, n_states))
            winner = int(rng.integers(0, n_states))
            em_bn[:, winner] = rng.uniform(-0.5, 0.0, size=n_bins)
        elif trial % 3 == 1:
            em_bn = rng.uniform(-15.0, -5.0, size=(n_bins, n_states))
            em_bn[0, n_states - 1] = 0.0  # (U, U)
            em_bn[1:, max(0, n_states - 2)] = 0.0  # (r, U)
        else:
            em_bn = rng.uniform(-8.0, 0.0, size=(n_bins, n_states))
        if _run_case(k, n_bins, unknown_entry, min_pen, em_bn):
            cert_hits_pos += 1
    assert cert_hits_pos > 15, f"Expected non-switching certificate to fire when min_pen+u>0, got {cert_hits_pos}"

    # Case B: unknown_entry < 0 AND min_pen + unknown_entry <= 0 across 30 instances -> STILL sound (zero false certs!)
    cert_hits_neg = 0
    for _ in range(30):
        k = int(rng.integers(1, 4))
        n_bins = int(rng.integers(2, 5))
        n_states = k * (k + 1) // 2 + k + 1
        unknown_entry = -float(rng.uniform(2.0, 6.0))
        min_pen = float(rng.uniform(0.1, -unknown_entry))
        em_bn = rng.uniform(-10.0, -5.0, size=(n_bins, n_states))
        em_bn[:, n_states - 1] = 0.0  # constant (U, U) beats switching cleanly
        if _run_case(k, n_bins, unknown_entry, min_pen, em_bn):
            cert_hits_neg += 1
    assert cert_hits_neg > 0

    # End-to-end check inside actual `FixedKWorkspace` + `assign` with negative `unknown_entry` (high unknown_copy_mass):
    founders, gl, obs, cohort, intervals = _make_recombinant_block(seed=44309, n_nonrec=10, n_rec=6, length=32, k=3)
    ws_neg = fk_fit.prepare_workspace(
        gl,
        obs,
        FixedKModelParameters(pattern_chunk_sites=1),
        bin_reset=1e-5,
        intervals=intervals,
        cohort=cohort,
        threads=1,
        unknown_copy_mass=0.90,
    )
    u_entry = ws_neg.unknown_entry(3)
    pens = ws_neg.edge_penalties(3)
    assert u_entry < 0.0 and float(np.min(pens)) + u_entry > 0.0
    _, c_got, _, _, _ = fk_assign.assign(ws_neg, founders, with_ties=True, with_bins=True)
    first, second = fk_assign.pair_indices(3)
    n_states = len(first) + 4
    em_buf = np.empty((ws_neg.n_bins, n_states), dtype=np.float64)
    f_d1 = np.empty(3, dtype=np.float64)
    h_col = np.empty(3, dtype=np.int64)
    em_mode = fk_assign._emission_mode(ws_neg)
    empty_tab = fk_assign._EMPTY_TABLE
    empty_sl = fk_assign._EMPTY_SLOTS
    for s in range(len(gl)):
        fk_assign._fill_emissions_sample(
            s,
            em_mode,
            ws_neg.log_probs,
            ws_neg.unknown_cost_by_sample,
            ws_neg.c0b,
            ws_neg.kw_cb,
            ws_neg.ww_bin_emissions,
            empty_tab,
            empty_tab,
            empty_tab,
            empty_sl,
            empty_sl,
            ws_neg.bin_starts,
            ws_neg.bin_stops,
            ws_neg.bin_chunk_starts,
            ws_neg.bin_chunk_stops,
            founders,
            first,
            second,
            3,
            f_d1,
            h_col,
            em_buf,
        )
        ref_score = _brute_force_viterbi_exact(em_buf, first, second, pens, u_entry, 3)
        assert_allclose(c_got[s], -ref_score, **FLOAT_TOL)


# ---------------------------------------------------------------------------
# B-151: canonical visit-order-invariant `_best_cycle_state`
# ---------------------------------------------------------------------------


def test_b151_best_cycle_state_canonical_and_swap_equivariant():
    rng = np.random.default_rng(44310)
    gl, obs = DB.random_likelihoods(rng, 8, 6, missing=0.0)
    p_a = np.array([[0, 0, 1, 0, 1, 0], [1, 1, 0, 1, 0, 1]], dtype=np.int64)
    p_b = np.array([[0, 1, 0, 0, 1, 0], [1, 0, 1, 1, 0, 1]], dtype=np.int64)
    p_c = np.array([[1, 0, 0, 0, 1, 0], [0, 1, 1, 1, 0, 1]], dtype=np.int64)

    def _run_cycle(panels, reverse: bool):
        ws = fk_fit.prepare_workspace(
            gl, obs, FixedKModelParameters(), bin_reset=DB.BIN_RESET, reverse=reverse
        )
        keys = [ws.state_key(p) for p in panels]
        q = ws.cycle_policy.quantum()
        dummy_asgn = np.zeros((8, 2), dtype=np.int64)
        dummy_cost = np.zeros(8, dtype=np.float64)
        dummy_unk = np.zeros(8, dtype=np.int64)
        dummy_off = np.zeros(9, dtype=np.int64)
        dummy_st = np.zeros(0, dtype=np.int64)
        nlls = [10.0 + 0.25 * q, 10.0, 10.0 + 5.0 * q]
        for key, nll in zip(keys, nlls, strict=True):
            ws.remember_assignment(key, (dummy_asgn, dummy_cost, dummy_unk, nll, dummy_off, dummy_st, None))
        winners = []
        for rot in range(len(keys)):
            rotated = keys[rot:] + keys[:rot]
            w_key, _ = fk_fit._best_cycle_state(ws, rotated)
            winners.append(ws.state_from_key(w_key))
        for w in winners[1:]:
            assert_array_equal(w, winners[0])
        return winners[0]

    # A12-08a: _best_cycle_state uses canonical sorted row keys (descending on reverse=True) so it is BOTH
    # row-permutation invariant AND exact 0/1 REF/ALT swap equivariant (even on self-complementary panels!).
    w_fwd = _run_cycle([p_a, p_b, p_c], reverse=False)
    assert_array_equal(w_fwd, p_a)
    # Row-permuted inputs choose the same canonical unordered panel.
    w_perm = _run_cycle([p_a[::-1], p_b[::-1], p_c[::-1]], reverse=False)
    assert panel_key(w_perm) == panel_key(w_fwd)
    # Self-complementary 0/1 swap under reverse=True matches 1 - w_fwd!
    w_swap_rev = _run_cycle([1 - p_a, 1 - p_b, 1 - p_c], reverse=True)
    assert_array_equal(w_swap_rev, 1 - w_fwd)
    # Non-self-complementary panels flip winner between reverse=False and reverse=True, and swap-reverse == 1 - fwd.
    q_a = np.array([[0, 0, 0, 0, 1, 0], [0, 1, 0, 1, 0, 0]], dtype=np.int64)
    q_b = np.array([[0, 0, 1, 0, 1, 0], [0, 1, 1, 1, 0, 0]], dtype=np.int64)
    q_c = np.array([[1, 0, 0, 0, 1, 0], [1, 1, 0, 1, 0, 0]], dtype=np.int64)
    qw_fwd = _run_cycle([q_a, q_b, q_c], reverse=False)
    qw_rev = _run_cycle([q_a, q_b, q_c], reverse=True)
    qw_swap_rev = _run_cycle([1 - q_a, 1 - q_b, 1 - q_c], reverse=True)
    assert_array_equal(qw_fwd, q_a)
    assert_array_equal(qw_rev, q_b)
    assert_array_equal(qw_swap_rev, 1 - qw_fwd)


# ---------------------------------------------------------------------------
# B-153: O(N * segs * K^2) single-pass scatter in `fractional_buckets` & `_rle_fractional_buckets`
# ---------------------------------------------------------------------------


def _ref_rle_fractional_buckets(
    k,
    bin_starts,
    bin_stops,
    seg_offsets,
    seg_bstart,
    seg_bstop,
    seg_a,
    seg_b,
    tie_offsets,
    tie_states,
    first,
    second,
    uninformative,
):
    """Independent O(N * segs * K^3) founder-outer reference for `_rle_fractional_buckets` (usage in site counts)."""
    n = len(uninformative)
    n_pairs = len(first)

    row_ptr = [0]
    samples, seg_lo, seg_hi, hom, unk, denom, part_ptr, partners, u_terms = [], [], [], [], [], [], [0], [], []
    usage = np.zeros(k, dtype=np.float64)

    for f in range(k):
        for s in range(n):
            if uninformative[s]:
                continue
            for seg in range(int(seg_offsets[s]), int(seg_offsets[s + 1])):
                lo = int(bin_starts[seg_bstart[seg]])
                hi = int(bin_stops[seg_bstop[seg] - 1])
                w_sites = float(hi - lo)
                t0, t1 = int(tie_offsets[seg]), int(tie_offsets[seg + 1])
                if t1 == t0:
                    a, b = int(seg_a[seg]), int(seg_b[seg])
                    if a == f or b == f:
                        samples.append(s)
                        seg_lo.append(lo)
                        seg_hi.append(hi)
                        denom.append(1)
                        if a == f and b == f:
                            hom.append(1)
                            unk.append(0)
                            u = 2.0 * w_sites
                        elif (a == f and b >= k) or (b == f and a >= k):
                            hom.append(0)
                            unk.append(1)
                            u = w_sites
                        else:
                            hom.append(0)
                            unk.append(0)
                            partners.append(b if a == f else a)
                            u = w_sites
                        part_ptr.append(len(partners))
                        u_terms.append(u)
                        usage[f] += u
                else:
                    sz = t1 - t0
                    has_hom = 0
                    has_unk = 0
                    found_partners = []
                    hits = 0
                    for ti in range(t0, t1):
                        st = int(tie_states[ti])
                        if st < n_pairs:
                            a, b = int(first[st]), int(second[st])
                            if a == f and b == f:
                                has_hom = 1
                                hits += 2
                            elif a == f:
                                found_partners.append(b)
                                hits += 1
                            elif b == f:
                                found_partners.append(a)
                                hits += 1
                        elif st == n_pairs + f:
                            has_unk = 1
                            hits += 1
                    if hits > 0:
                        samples.append(s)
                        seg_lo.append(lo)
                        seg_hi.append(hi)
                        hom.append(has_hom)
                        unk.append(has_unk)
                        denom.append(sz)
                        partners.extend(found_partners)
                        part_ptr.append(len(partners))
                        u = (float(hits) / float(sz)) * w_sites
                        u_terms.append(u)
                        usage[f] += u
        row_ptr.append(len(samples))

    return (
        np.asarray(row_ptr, dtype=np.int64),
        np.asarray(samples, dtype=np.int64),
        np.asarray(seg_lo, dtype=np.int64),
        np.asarray(seg_hi, dtype=np.int64),
        np.asarray(hom, dtype=np.uint8),
        np.asarray(unk, dtype=np.uint8),
        np.asarray(denom, dtype=np.int64),
        np.asarray(part_ptr, dtype=np.int64),
        np.asarray(partners, dtype=np.int64),
        usage,
        np.asarray(u_terms, dtype=np.float64),
    )


def test_b153_rle_and_whole_block_fractional_buckets_exact_equivalence():
    rng = np.random.default_rng(44311)
    k = 10
    n = 18
    n_bins = 6
    bin_starts = np.arange(0, n_bins * 5, 5, dtype=np.int64)
    bin_stops = bin_starts + 5
    first, second = fk_assign.pair_indices(k)
    n_pairs = len(first)
    n_states = n_pairs + k + 1

    seg_offsets = [0]
    seg_bstart, seg_bstop, seg_a, seg_b = [], [], [], []
    tie_offsets = [0]
    tie_states = []
    for s in range(n):
        cuts = sorted(rng.choice(np.arange(1, n_bins), size=int(rng.integers(1, 3)), replace=False).tolist())
        bounds = [0] + cuts + [n_bins]
        for lo_b, hi_b in zip(bounds[:-1], bounds[1:], strict=True):
            seg_bstart.append(lo_b)
            seg_bstop.append(hi_b)
            if rng.random() < 0.55:
                chosen = np.sort(rng.choice(n_states, size=int(rng.integers(2, 15)), replace=False))
                st0 = int(chosen[0])
                if st0 < n_pairs:
                    seg_a.append(int(first[st0]))
                    seg_b.append(int(second[st0]))
                elif st0 < n_pairs + k:
                    seg_a.append(st0 - n_pairs)
                    seg_b.append(k)
                else:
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

    uninformative = np.zeros(n, dtype=np.bool_)
    uninformative[0] = True
    uninformative[-1] = True
    # Match production read-only arrays on workspace/RLE fields to avoid undeclared writable overloads.
    uninformative.setflags(write=False)
    bin_starts.setflags(write=False)
    bin_stops.setflags(write=False)
    s_off_arr = np.asarray(seg_offsets, dtype=np.int32)
    s_bs_arr = np.asarray(seg_bstart, dtype=np.int32)
    s_be_arr = np.asarray(seg_bstop, dtype=np.int32)
    s_a_arr = np.asarray(seg_a, dtype=np.int16)
    s_b_arr = np.asarray(seg_b, dtype=np.int16)
    t_off_arr = np.asarray(tie_offsets, dtype=np.int32)
    t_st_arr = np.asarray(tie_states, dtype=np.int32)
    for arr in (s_off_arr, s_bs_arr, s_be_arr, s_a_arr, s_b_arr, t_off_arr, t_st_arr):
        arr.setflags(write=False)

    args = (
        k,
        bin_starts,
        bin_stops,
        s_off_arr,
        s_bs_arr,
        s_be_arr,
        s_a_arr,
        s_b_arr,
        t_off_arr,
        t_st_arr,
        first,
        second,
        uninformative,
    )
    got = fk_update._rle_fractional_buckets(*args)
    ref = _ref_rle_fractional_buckets(*args)
    for idx in range(9):
        assert_array_equal(got[idx], ref[idx])
    assert_allclose(got[9], ref[9], **FLOAT_TOL)
    assert isinstance(bool(got[10]), bool)

    # Whole-block `fractional_buckets` matches single-segment (width 1) RLE with identical mask!
    mask = np.zeros((n, n_states), dtype=np.uint8)
    s_off = np.arange(n + 1, dtype=np.int32)
    s_bs = np.zeros(n, dtype=np.int32)
    s_be = np.ones(n, dtype=np.int32)
    s_a = np.zeros(n, dtype=np.int16)
    s_b = np.zeros(n, dtype=np.int16)
    t_off = [0]
    t_st = []
    for s in range(n):
        chosen = np.sort(rng.choice(n_states, size=int(rng.integers(1, 10)), replace=False))
        mask[s, chosen] = 1
        if len(chosen) > 1:
            t_st.extend(int(x) for x in chosen)
        st0 = int(chosen[0])
        if st0 < n_pairs:
            s_a[s], s_b[s] = first[st0], second[st0]
        elif st0 < n_pairs + k:
            s_a[s], s_b[s] = st0 - n_pairs, k
        else:
            s_a[s], s_b[s] = k, k
        t_off.append(len(t_st))
    got_wb = fk_update.fractional_buckets(mask, k)
    ref_wb = _ref_rle_fractional_buckets(
        k,
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int64),
        s_off,
        s_bs,
        s_be,
        s_a,
        s_b,
        np.asarray(t_off, dtype=np.int32),
        np.asarray(t_st, dtype=np.int32),
        first,
        second,
        np.zeros(n, dtype=np.bool_),
    )
    assert_array_equal(got_wb[0], ref_wb[0])
    assert_array_equal(got_wb[1], ref_wb[1])
    assert_array_equal(got_wb[2], ref_wb[4])
    assert_array_equal(got_wb[3], ref_wb[5])
    assert_array_equal(got_wb[4], ref_wb[6])
    assert_array_equal(got_wb[5], ref_wb[7])
    assert_array_equal(got_wb[6], ref_wb[8])
    assert_allclose(got_wb[7], ref_wb[9], **FLOAT_TOL)


# ---------------------------------------------------------------------------
# B-156: effective non-commuting tie recording in `remember_transition`
# ---------------------------------------------------------------------------


def test_b156_commuting_tie_does_not_branch_non_commuting_still_certifies():
    rng = np.random.default_rng(44312)
    gl, obs = DB.random_likelihoods(rng, 8, 6, missing=0.0)
    ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=DB.BIN_RESET)
    p1 = np.array([[0, 0, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=np.int64)
    p2 = np.array([[0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0]], dtype=np.int64)
    k1 = ws.state_key(p1)
    k2 = ws.state_key(p2)
    rec = (
        np.zeros((8, 2), dtype=np.int64),
        np.zeros(8, dtype=np.float64),
        np.zeros(8, dtype=np.int64),
        0.0,
        np.zeros(9, dtype=np.int64),
        np.zeros(0, dtype=np.int64),
        None,
    )

    ws.remember_transition(k1, rec, k1, 0, False, True, commuting=True)
    _, _, _, effective_comm = ws.cached_transition(k1, False)
    assert effective_comm is False
    ws.remember_fit(ws.fit_key_from_state(k1, 1, False), (p1, *rec), fixed_point=True, schedule_reverse=False, usage_tie=False, packed=k1)
    assert ws.certifies_fixed_point(p1) is True

    ws.remember_transition(k2, rec, k2, 0, False, True, commuting=False)
    _, _, _, effective_noncomm = ws.cached_transition(k2, False)
    assert effective_noncomm is True
    ws.remember_fit(ws.fit_key_from_state(k2, 1, False), (p2, *rec), fixed_point=True, schedule_reverse=False, usage_tie=True, packed=k2)
    assert ws.certifies_fixed_point(p2) is False
    ws.remember_transition(k2, rec, k2, 0, True, True, commuting=False)
    ws.remember_fit(ws.fit_key_from_state(k2, 1, True), (p2, *rec), fixed_point=True, schedule_reverse=True, usage_tie=True, packed=k2)
    assert ws.certifies_fixed_point(p2) is True


# ---------------------------------------------------------------------------
# B-281: fused single-pass `FixedKWorkspace.__init__` sample tables
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_cohort", [False, True])
def test_b281_fused_workspace_init_exact_equivalence(use_cohort):
    rng = np.random.default_rng(44313 + int(use_cohort))
    n, length = 20, 36
    gl, obs = DB.random_likelihoods(rng, n, length, missing=0.25, low=1e-6)
    gl[0, 0] = [1.0, 0.0, 0.0]
    obs[0, 0] = True
    obs[1, 5] = False
    gl[1, 5] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    cohort = DB.random_cohort(rng, n, length) if use_cohort else None
    intervals = np.full(length - 1, 0.006 / (length - 1), dtype=np.float64)
    model = FixedKModelParameters()

    ws = fk_fit.prepare_workspace(
        gl, obs, model, bin_reset=DB.BIN_RESET, intervals=intervals, cohort=cohort, threads=1
    )

    gl_floor = 1e-300
    gl_eff = np.where(obs[:, :, None], np.maximum(gl, gl_floor), 1.0 / 3.0)
    ref_log = np.where(obs[:, :, None], np.log(gl_eff), 0.0)
    if cohort is None:
        ref_u0 = np.where(obs, -np.log(np.maximum(0.5 * gl_eff[:, :, 0] + 0.5 * gl_eff[:, :, 1], gl_floor)), 0.0)
        ref_u1 = np.where(obs, -np.log(np.maximum(0.5 * gl_eff[:, :, 1] + 0.5 * gl_eff[:, :, 2], gl_floor)), 0.0)
        ref_ww = np.where(
            obs,
            -np.log(np.maximum(0.25 * gl_eff[:, :, 0] + 0.5 * gl_eff[:, :, 1] + 0.25 * gl_eff[:, :, 2], gl_floor)),
            0.0,
        )
    else:
        q0 = cohort[:, :, 0]
        q2 = cohort[:, :, 1]
        q1 = np.maximum(0.0, 1.0 - q0 - q2)
        p1 = q2 + 0.5 * q1
        p0 = q0 + 0.5 * q1
        ref_u0 = np.where(obs, -np.log(np.maximum(p0 * gl_eff[:, :, 0] + p1 * gl_eff[:, :, 1], gl_floor)), 0.0)
        ref_u1 = np.where(obs, -np.log(np.maximum(p0 * gl_eff[:, :, 1] + p1 * gl_eff[:, :, 2], gl_floor)), 0.0)
        ref_ww = np.where(
            obs, -np.log(np.maximum(q0 * gl_eff[:, :, 0] + q1 * gl_eff[:, :, 1] + q2 * gl_eff[:, :, 2], gl_floor)), 0.0
        )

    assert_allclose(ws.log_probs, ref_log, **FLOAT_TOL)
    assert_allclose(ws.cost_ww, ref_ww, **FLOAT_TOL)
    assert_allclose(ws.ww_total_cost, ref_ww.sum(axis=1), **FLOAT_TOL)
    assert_allclose(ws.genotype_cost_by_sample[:, 0, :], -ref_log[:, :, 0], **FLOAT_TOL)
    assert_allclose(ws.genotype_cost_by_sample[:, 1, :], -ref_log[:, :, 1], **FLOAT_TOL)
    assert_allclose(ws.genotype_cost_by_sample[:, 2, :], -ref_log[:, :, 2], **FLOAT_TOL)
    assert_allclose(ws.unknown_cost_by_sample[:, 0, :], ref_u0, **FLOAT_TOL)
    assert_allclose(ws.unknown_cost_by_sample[:, 1, :], ref_u1, **FLOAT_TOL)
    assert_allclose(ws.diff1, (ref_log[:, :, 1] - ref_log[:, :, 0]).T, **FLOAT_TOL)
    assert_allclose(ws.w, (ref_log[:, :, 2] - 2.0 * ref_log[:, :, 1] + ref_log[:, :, 0]).T, **FLOAT_TOL)
    assert_allclose(ws.kw_diff, ((-ref_u1) - (-ref_u0)).T, **FLOAT_TOL)

    for b in range(ws.n_bins):
        lo, hi = int(ws.bin_starts[b]), int(ws.bin_stops[b])
        assert_allclose(ws.c0b[:, b], ref_log[:, lo:hi, 0].sum(axis=1), **FLOAT_TOL)
        assert_allclose(ws.kw_cb[:, b], (-ref_u0[:, lo:hi]).sum(axis=1), **FLOAT_TOL)
        assert_allclose(ws.ww_bin_emissions[:, b], (-ref_ww[:, lo:hi]).sum(axis=1), **FLOAT_TOL)
        assert_array_equal(ws.obs_bin_counts[:, b], obs[:, lo:hi].sum(axis=1))


# ---------------------------------------------------------------------------
# B-148: `_Archive` O(1) twin lookup / cached `beam_classes` & `fit_key_from_state`
# ---------------------------------------------------------------------------


def test_b148_archive_and_fit_key_equivalence():
    sim = DB.simulate_block(44314, n=16, length=14, k=3, depth=5.0)
    ws = fk_fit.prepare_workspace(
        sim.likelihoods, sim.observed, FixedKModelParameters(), bin_reset=DB.BIN_RESET
    )
    for row_set in (sim.founders, sim.founders[::-1], sim.founders[:2]):
        packed = ws.state_key(row_set)
        assert ws.fit_key_from_state(packed, 10, False) == ws.fit_key(row_set, 10, False)
        assert ws.fit_key_from_state(packed, 10, True) == ws.fit_key(row_set, 10, True)

    counter = TieCounter()
    archive = d_search._Archive(4, ws.quanta, lambda sol: sol.key, counter, sim.observed, reverse=False)
    sols = []
    for idx in range(7):
        rows = DB.distinct_rows(np.random.default_rng(700 + idx), 2 + (idx % 2), 14)
        fit_rec = fk_fit.fit_starts(ws, [rows], max_iterations=0)[0]
        sol = canonical_solution(fit_rec, ws)
        sols.append(sol)
    archive.add(sols)
    # Re-adding a twin with worse NLL must not displace the stored entry.
    sample_sol = sols[0]
    worse = replace(sample_sol, nll=sample_sol.nll + 10.0)
    archive.add([worse])
    assert archive.fitted[sample_sol.key] == sample_sol.nll

    for k in archive.beams:
        ordered, fresh_cls = archive._ordered(archive.beams[k])
        assert archive.beam_classes[k] == fresh_cls
        first_cls = archive.first_class(k)
        expected_first = [s for s, c in zip(ordered, fresh_cls, strict=True) if c == 0]
        assert [s.key for s in first_cls] == [s.key for s in expected_first]


# ---------------------------------------------------------------------------
# B-277: `_cliques`, `release`, and `stages/discovery/tasks` single `cumulative_morgans`
# ---------------------------------------------------------------------------


def test_b277_cliques_release_and_tasks_morgans_equivalence():
    rng = np.random.default_rng(44315)
    # 1. `_cliques.screened_components`: heterogeneous components (tiny 2-node + larger 10-node)
    n_nodes = 12
    adjacent: dict[int, set[int]] = {i: set() for i in range(n_nodes)}
    adjacent[0].add(1)
    adjacent[1].add(0)
    for i in range(2, 12):
        for j in range(i + 1, 12):
            if rng.random() < 0.45:
                adjacent[i].add(j)
                adjacent[j].add(i)
    components = [[0, 1], list(range(2, 12))]
    content_keys = [f"v{i:02d}".encode() for i in range(n_nodes)]
    groups, capped, work, unique_total = _cliques.screened_components(
        components, adjacent, content_keys, cap=64
    )
    assert work > 0
    assert unique_total >= len(groups)
    assert (0, 1) in groups
    for grp in groups:
        for idx_a in range(len(grp)):
            for idx_b in range(idx_a + 1, len(grp)):
                assert grp[idx_b] in adjacent[grp[idx_a]]

    # 2. `release_alleles` segment-outer RLE kernel matches 0/1 swap equivariance & whole-block release
    founders, gl, obs, cohort, intervals = _make_recombinant_block(seed=44316, k=3, length=36)
    tied_hap = np.vstack([founders, founders[:1]]).copy()
    ws = fk_fit.prepare_workspace(
        gl, obs, FixedKModelParameters(), bin_reset=DB.BIN_RESET, intervals=intervals, cohort=cohort, threads=1
    )
    asgn, _, _, _, rle = fk_assign.assign(ws, tied_hap, with_ties=True, with_bins=True)
    rel_params = DiscoveryParameters().release
    rel_prob, rel_sup, rel_calls = release.release_alleles(gl, tied_hap, asgn, obs, cohort, rel_params, bin_assignments=rle)
    swap_prob, swap_sup, swap_calls = release.release_alleles(
        np.ascontiguousarray(gl[..., ::-1]),
        1 - tied_hap,
        asgn,
        obs,
        np.ascontiguousarray(cohort[..., ::-1]),
        rel_params,
        bin_assignments=rle,
    )
    expected_calls = np.where(rel_calls >= 0, 1 - rel_calls, -1)
    assert_array_equal(swap_calls, expected_calls)
    assert_array_equal(swap_sup, rel_sup)
    assert_allclose(swap_prob, 1.0 - rel_prob, **FLOAT_TOL)

    # Single-bin RLE release must match whole-block non-RLE release identically!
    ws_1bin = fk_fit.prepare_workspace(
        gl, obs, FixedKModelParameters(max_bin_morgans=1.0), bin_reset=DB.BIN_RESET, intervals=intervals, cohort=cohort, threads=1
    )
    assert ws_1bin.n_bins == 1
    asgn1, _, _, _, rle1 = fk_assign.assign(ws_1bin, founders, with_ties=True, with_bins=True)
    p_rle1, s_rle1, c_rle1 = release.release_alleles(gl, founders, asgn1, obs, cohort, rel_params, bin_assignments=rle1)
    p_flat1, s_flat1, c_flat1 = release.release_alleles(gl, founders, asgn1, obs, cohort, rel_params)
    assert_array_equal(c_rle1, c_flat1)
    assert_array_equal(s_rle1, s_flat1)
    assert_allclose(p_rle1, p_flat1, **FLOAT_TOL)

    # 3. Single `cumulative_morgans` slicing matches `block_bin_reset` and `block_intervals` within float tolerance.
    positions = np.cumsum(rng.integers(500, 15_000, size=180), dtype=np.int64)
    gmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=2.5)
    disc_mask = rng.random(180) < 0.75
    disc_mask[:5] = True
    info = np.where(disc_mask, 1.0, 0.0)
    d_cfg = DiscoveryParameters()
    spans = partition_blocks(positions, gmap, info, disc_mask, d_cfg.blocks)
    assert len(spans) >= 2
    contig_m = np.asarray(gmap.cumulative_morgans(positions), dtype=np.float64)
    for b_idx, (s0, s1) in enumerate(spans):
        s0, s1 = int(s0), int(s1)
        m_slice = contig_m[s0:s1][disc_mask[s0:s1]]
        ev = replace(
            DB.block_evidence(
                np.full((4, s1 - s0, 3), 1.0 / 3.0),
                np.ones((4, s1 - s0), dtype=bool),
                block=b_idx,
                kept=disc_mask[s0:s1],
            ),
            positions=positions[s0:s1],
        )
        # Computed float64 genetic distances / bin reset: rtol=1e-9 / atol=1e-10 well above float64 ULP drift.
        assert_allclose(bin_reset(m_slice, d_cfg), block_bin_reset(ev, d_cfg, gmap), rtol=1e-9, atol=1e-10)
        assert_allclose(
            np.ascontiguousarray(np.diff(m_slice), dtype=np.float64),
            block_intervals(ev, gmap),
            rtol=1e-9,
            atol=1e-10,
        )


# ---------------------------------------------------------------------------
# B-154 & B-172 caller: C-contiguous cavity slices & exact `B_sub` byte sizing
# ---------------------------------------------------------------------------


def test_b154_b172_context_refit_contiguous_cavity_and_bytes():
    fx = _build_stretch_fixture(seed=44317, mode="single_carrier")
    k, total_sites = fx["h_inf"].shape
    n_blocks = len(fx["starts"])
    cfg = ContextRefitParameters(posterior_threshold=0.99, min_support=2.0)

    out_fwd = context_refit.refit_component(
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
    )
    out_swap = context_refit.refit_component(
        np.where(fx["h_inf"] >= 0, 1 - fx["h_inf"], -1),
        np.ascontiguousarray(fx["gl"][..., ::-1]),
        fx["obs"],
        fx["starts"],
        fx["stops"],
        fx["intervals"],
        COPYING_RATE,
        cfg,
        0.01,
        cohort=np.ascontiguousarray(fx["cohort"][..., ::-1]),
        reverse=True,
    )
    res_f, q_f, sup_f, _, _, _ = out_fwd
    res_s, q_s, sup_s, _, _, _ = out_swap
    assert_array_equal(res_s, np.where(res_f >= 0, 1 - res_f, -1))
    assert_allclose(q_s, 1.0 - q_f, **FLOAT_TOL)
    assert_allclose(sup_s, sup_f, **FLOAT_TOL)

    wide_intervals = fx["intervals"] * 25.0
    out_wide = context_refit.refit_component(
        fx["h_inf"],
        fx["gl"],
        fx["obs"],
        fx["starts"],
        fx["stops"],
        wide_intervals,
        COPYING_RATE,
        cfg,
        0.01,
        cohort=fx["cohort"],
        reverse=False,
    )
    assert out_wide[0].shape == fx["h_inf"].shape

    b_small = context_refit.refit_task_bytes(
        samples=64, sites=total_sites, blocks=n_blocks, founders=k, cavity_bins=n_blocks
    )
    b_large = context_refit.refit_task_bytes(
        samples=64, sites=total_sites, blocks=n_blocks, founders=k, cavity_bins=n_blocks * 4
    )
    assert b_large > b_small


# ---------------------------------------------------------------------------
# B-155: deferred exact posterior E-step on losing proposals
# ---------------------------------------------------------------------------


def test_b155_deferred_posteriors_skips_uncached_exact_and_preserves_search_winner(monkeypatch):
    rng = np.random.default_rng(44318)
    d = SB.simulate_block(rng, n=28, length=18, k=3, depth=5.0)
    iv = SB.intervals(rng, 18)
    prep = SB.prepared(d["gl"], d["observed"], iv)
    start = d["founders"].copy()
    start[0, :4] ^= 1
    start[1, 6:10] ^= 1
    # Update 0 evaluates EXACT (since K=3 <= EXACT_FIRST_UPDATE_MAX_K=16), then update 1 performs a joint GEM step
    # (which updates `panel` and caches only FLIPS, not EXACT!). Stopping at backstop=2 leaves `EXACT` uncached!
    cfg_short = PathSearchParameters(update_backstop_base=2, update_backstop_per_founder=0, update_backstop_per_site=0)

    exact_calls = 0
    orig_state = PathWorkspace.state

    def spy_state(self, panel, frequencies, level=EXACT, **kwargs):
        nonlocal exact_calls
        if level == EXACT:
            exact_calls += 1
        return orig_state(self, panel, frequencies, level, **kwargs)

    monkeypatch.setattr(PathWorkspace, "state", spy_state)

    exact_calls = 0
    fit_def = sel_fit.fit_fixed(start, None, prep, cfg_short, with_posteriors=False)
    def_exact_calls = exact_calls
    assert fit_def.allele_probability is None
    assert fit_def.occupancy is None

    exact_calls = 0
    fit_eag = sel_fit.fit_fixed(start, None, prep, cfg_short, with_posteriors=True)
    eag_exact_calls = exact_calls
    assert def_exact_calls < eag_exact_calls, f"Expected fewer EXACT calls ({def_exact_calls} vs {eag_exact_calls})"
    assert fit_eag.allele_probability is not None
    assert_array_equal(fit_def.panel, fit_eag.panel)
    assert_allclose(fit_def.frequencies, fit_eag.frequencies, **FLOAT_TOL)
    assert_allclose(fit_def.objective, fit_eag.objective, **FLOAT_TOL)

    comp_prob, comp_occ = sel_fit.posteriors(
        PathWorkspace(len(fit_def.panel), prep).state(fit_def.panel, fit_def.frequencies, EXACT),
        fit_def.panel,
    )
    assert_allclose(comp_prob, fit_eag.allele_probability, **FLOAT_TOL)
    assert_allclose(comp_occ, fit_eag.occupancy, **FLOAT_TOL)

    # When EXACT is already cached (converged fit), with_posteriors=False emits posteriors for free.
    cfg_full = PathSearchParameters()
    fit_conv = sel_fit.fit_fixed(start, None, prep, cfg_full, with_posteriors=False)
    assert fit_conv.converged
    assert fit_conv.allele_probability is not None
    assert fit_conv.occupancy is not None

    monkeypatch.undo()
    bank_rows = np.unique(np.vstack([start, d["founders"]]), axis=0)
    out_def = sel_search.search_panel(start, bank_rows, prep, cfg_full, reverse=False)

    orig_fit_fixed = sel_fit.fit_fixed

    def eager_fit_fixed(*args, **kwargs):
        kwargs["with_posteriors"] = True
        return orig_fit_fixed(*args, **kwargs)

    monkeypatch.setattr(sel_search, "fit_fixed", eager_fit_fixed)
    out_eag = sel_search.search_panel(start, bank_rows, prep, cfg_full, reverse=False)
    assert_array_equal(out_def.fit.panel, out_eag.fit.panel)
    assert_allclose(out_def.fit.frequencies, out_eag.fit.frequencies, **FLOAT_TOL)
    assert_allclose(out_def.selection_objective, out_eag.selection_objective, **FLOAT_TOL)
    assert_allclose(out_def.fit.allele_probability, out_eag.fit.allele_probability, **FLOAT_TOL)
    assert_allclose(out_def.fit.occupancy, out_eag.fit.occupancy, **FLOAT_TOL)


# ---------------------------------------------------------------------------
# B-157: `_Starts` spatial grid, bit-packed Hamming distances, `_merge_certificates`
# ---------------------------------------------------------------------------


class _NaiveStarts:
    def __init__(self):
        self.seen: dict[bytes, list[np.ndarray]] = {}

    def add(self, panel, frequencies) -> bool:
        key = np.ascontiguousarray(panel).tobytes()
        f = np.asarray(frequencies, dtype=np.float64)
        group = self.seen.setdefault(key, [])
        if any(other.shape == f.shape and np.max(np.abs(other - f)) <= PROPOSAL_FREQUENCY_TIE for other in group):
            return False
        group.append(f)
        return True


def test_b157_starts_grid_bitpacked_distances_and_merge_certificates():
    rng = np.random.default_rng(44319)

    starts_fast = sel_search._Starts()
    starts_naive = _NaiveStarts()
    panel_bin = SB.distinct_rows(rng, 4, 16)
    panel_k1 = panel_bin[:1]
    panel_nonbin = panel_bin.copy()
    panel_nonbin[0, 0] = -1
    base = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
    step = PROPOSAL_FREQUENCY_TIE
    probes = [
        (panel_bin, base),
        (panel_bin, base + np.array([0.5 * step, -0.5 * step, 0.0, 0.0])),
        (panel_bin, base + np.array([0.999 * step, 0.999 * step, -0.5 * step, 0.0])),
        (panel_bin, base + np.array([1.001 * step, 0.0, 0.0, 0.0])),
        (panel_bin, base + np.array([0.0, 0.0, 1.001 * step, 0.0])),
        (panel_k1, np.array([1.0])),
        (panel_k1, np.array([1.0 - 0.5 * step])),
        (panel_k1, np.array([1.0 - 1.5 * step])),
        (panel_nonbin, base),
        (panel_nonbin, base + np.array([0.5 * step, 0.0, 0.0, 0.0])),
        (panel_bin, np.array([np.nan, 0.2, 0.3, 0.5])),
        (panel_bin, np.array([np.inf, 0.2, 0.3, 0.5])),
    ]
    for _ in range(280):
        center = base if rng.random() < 0.5 else rng.dirichlet(np.ones(4))
        jitter = rng.uniform(-2.2 * step, 2.2 * step, size=4)
        probes.append((panel_bin, center + jitter))
    for p, f in probes:
        assert starts_fast.add(p, f) == starts_naive.add(p, f)
    # Discriminator tag prevents any bit-packed ("b") vs raw ("r") byte collision (e.g., uint8 [[1]] vs [[128]]).
    k_b = sel_search._panel_packed_key(np.array([[1]], dtype=np.uint8))
    k_r = sel_search._panel_packed_key(np.array([[128]], dtype=np.uint8))
    assert k_b[0] == "b" and k_r[0] == "r" and k_b != k_r

    k_big, l_big = 30, 1000
    a_big = rng.integers(0, 2, size=(k_big, l_big), dtype=np.int64)
    b_big = rng.integers(0, 2, size=(k_big, l_big), dtype=np.int64)
    got_d = sel_search._binary_hamming_distances(a_big, b_big)
    ref_d = np.count_nonzero(a_big[:, None, :] != b_big[None, :, :], axis=2)
    assert_array_equal(got_d, ref_d)

    ctx_rows = rng.integers(0, 2, size=(k_big, l_big), dtype=np.int64)
    ctx_rows[rng.random(ctx_rows.shape) < 0.2] = -1
    ctx = sel_obj.ContextFounders(ctx_rows)
    screen = sel_obj.ContextScreen(a_big, ctx)
    m_rows = rng.integers(0, 2, size=(k_big * (k_big - 1) // 2, l_big), dtype=np.int64)
    ref_sub = np.count_nonzero((m_rows[:40, None, :] != ctx_rows[None, :, :]) & (ctx_rows[None, :, :] >= 0), axis=2)
    assert_array_equal(screen._masked_distances(m_rows[:40]), ref_sub)

    tracemalloc.start()
    try:
        full_md = screen._masked_distances(m_rows)
        _, peak_md = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert full_md.shape == (len(m_rows), k_big)
    assert peak_md < 2 * 1024 * 1024

    for seed_idx, (k_m, f_m, noise) in enumerate([(5, 5, 0.05), (6, 4, 0.1), (6, 8, 0.15), (7, 3, 0.2), (8, 8, 0.02)]):
        r = np.random.default_rng(44320 + seed_idx)
        length = 24
        panel = SB.distinct_rows(r, k_m, length)
        f_rows = r.integers(0, 2, size=(f_m, length), dtype=np.int64)
        for idx in range(min(k_m, f_m)):
            if r.random() < 0.7:
                f_rows[idx] = panel[idx].copy()
                flip = r.random(length) < noise
                f_rows[idx, flip] ^= 1
        f_rows[r.random(f_rows.shape) < 0.1] = -1
        c_obj = sel_obj.ContextFounders(f_rows)
        sc = sel_obj.ContextScreen(panel, c_obj)
        pairs = [(i, j) for i in range(k_m) for j in range(i + 1, k_m)]
        first_arr = np.asarray([p[0] for p in pairs], dtype=np.int64)
        second_arr = np.asarray([p[1] for p in pairs], dtype=np.int64)
        merged_rows = np.asarray(
            [np.where(r.random(length) < 0.5, panel[i], panel[j]) for i, j in pairs], dtype=np.int64
        )
        _, certified, free_c, desc_c, lower_c, solve = sc.merge_batch(merged_rows, first_arr, second_arr)
        uncert = np.flatnonzero(~certified)
        exact_free, exact_desc = solve(uncert) if len(uncert) else (np.zeros(0, dtype=np.int64), np.zeros(0))
        uncert_pos = {int(m): idx for idx, m in enumerate(uncert)}
        for m_idx, (i, j) in enumerate(pairs):
            keep = [idx for idx in range(k_m) if idx != i and idx != j]
            cand_panel = np.vstack([panel[keep], merged_rows[m_idx : m_idx + 1]])
            _, ref_free, ref_desc = c_obj.claims(cand_panel)
            assert lower_c[m_idx] <= ref_desc + 1e-8
            if certified[m_idx]:
                assert int(free_c[m_idx]) == int(ref_free)
                assert_allclose(desc_c[m_idx], ref_desc, **FLOAT_TOL)
            else:
                u_idx = uncert_pos[m_idx]
                assert int(exact_free[u_idx]) == int(ref_free)
                assert_allclose(exact_desc[u_idx], ref_desc, **FLOAT_TOL)


# ---------------------------------------------------------------------------
# Kernel overload audit across all Wave 3F modified modules
# ---------------------------------------------------------------------------


def test_w3f_kernel_overload_audit():
    """Every `@kernel` in Wave 3F modified modules must set `cache=True`, declare zero duplicate
    overloads, and execute with zero undeclared compiled overloads."""
    watched = {
        "haplotype_reconstruction.science.discovery.moves",
        "haplotype_reconstruction.science.discovery.residual_births",
        "haplotype_reconstruction.science.discovery.marginal",
        "haplotype_reconstruction.science.discovery.release",
        "haplotype_reconstruction.science.discovery.fixed_k.workspace",
        "haplotype_reconstruction.science.discovery.fixed_k.assign",
        "haplotype_reconstruction.science.discovery.fixed_k.update",
        "haplotype_reconstruction.science.discovery.fixed_k.fit",
        "haplotype_reconstruction.science.selection.context_refit",
        "haplotype_reconstruction.science.selection.objective",
    }
    decls = [d for d in declarations() if d.module in watched]
    assert len(decls) > 0

    duplicates = []
    uncached = []
    undeclared = []
    for d in decls:
        if not d.cache:
            uncached.append((d.module, d.function))
        if len(d.overloads) != len(set(d.overloads)):
            duplicates.append((d.module, d.function))
        declared = set(d.overloads)
        for sig in d.dispatcher.signatures:
            if sig not in declared:
                undeclared.append((d.module, d.function, sig))

    assert not uncached, f"Uncached kernels in Wave 3F modules: {uncached}"
    assert not duplicates, f"Duplicate declared overloads in Wave 3F modules: {duplicates}"
    assert not undeclared, f"Undeclared compiled overloads in Wave 3F modules: {undeclared}"
