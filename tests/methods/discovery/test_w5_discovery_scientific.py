"""Wave 5 discovery scientific & chromosome-mirror symmetry tests.

Covers:
- B-030: align_tied_rows complete optimal-partner matching (release.py & api.py) and
  per-site conservative alternative call withholding in _shared_alternative_calls.
- B-024: Symmetric LOG_ODDS_MIN == -LOG_ODDS_MAX in residual_births.py.
- B-142: _has_near_duplicate checks ALL existing rows jointly for distance, overlap and coverage.
- B-146: Bounded OrderedDict LRU cluster_cache in residual_births.py.
- B-025: Wide-class anchored quantum banding in data_birth_order and canonical leading-class
  admission in collect_birth_starts / data_births.
- B-144: K-scaled SearchParameters.replacement_children_limit, resolution-64 gcd-normalized
  _assignment_graph_binned (W <= sites * N), and usage-bucketed replacements.
- B-026: Three-tier 0/1-swap-equivariant Hamming landmark fallback in landmarks.py.
- B-147: Shadow-free archived panel competition in merge_dropout_shadows and clean k_log_scores
  / score_margin updates in search.py.
- B-027 + B-143: Chromosome-mirror-symmetric partition_blocks strictly enforcing max_total_span,
  symmetric hmm_bin_layout, and symmetric_site_cap_split fallback in observation/pilot.py.
- B-150: Mirror-symmetric 4-level dominant-segment selection in fixed_k/assign.py.
- B-280: Non-negative per-edge known->unknown transition clamping in fixed_k/assign.py.
"""

from __future__ import annotations

import itertools
import math
from collections import OrderedDict
from dataclasses import replace

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.discovery import api as discovery_api
from haplotype_reconstruction.science.discovery import landmarks, moves, residual_births, shadows
from haplotype_reconstruction.science.discovery.blocks import hmm_bin_layout, partition_blocks
from haplotype_reconstruction.science.discovery.fixed_k.assign import (
    _viterbi_12_fb_inplace,
    assign,
    pair_indices,
)
from haplotype_reconstruction.science.discovery.fixed_k.fit import fit_panels, fit_starts, prepare_workspace
from haplotype_reconstruction.science.discovery.marginal import PanelScore, score_solutions
from haplotype_reconstruction.science.discovery.panel import BinAssignments, canonical_solution
from haplotype_reconstruction.science.discovery.parameters import (
    LOG_ODDS_MAX,
    LOG_ODDS_MIN,
    BlockPartitionParameters,
    DiscoveryParameters,
    FixedKModelParameters,
    SearchParameters,
)
from haplotype_reconstruction.science.discovery.release import (
    _shared_alternative_calls,
    align_tied_rows,
)
from haplotype_reconstruction.science.discovery.run import discover_block, search_block
from haplotype_reconstruction.science.discovery.search import SearchState
from haplotype_reconstruction.science.observation.pilot import decode_units
from haplotype_reconstruction.science.shared.observation import background_likelihoods

# Continuous log-likelihood / probability sums over <= 50 bins or samples: 1e-9 rel / 1e-10 abs
# is far above float rounding and far below any model decision threshold.
TOL = dict(rtol=1e-9, atol=1e-10)


def _brute_force_optimal_partners(ref_rows: np.ndarray, other_rows: np.ndarray) -> list[tuple[int, ...]]:
    k = ref_rows.shape[0]
    dist = np.count_nonzero(ref_rows[:, None, :] != other_rows[None, :, :], axis=2)
    best_cost = min(sum(int(dist[i, perm[i]]) for i in range(k)) for perm in itertools.permutations(range(k)))
    partners = [set() for _ in range(k)]
    for perm in itertools.permutations(range(k)):
        if sum(int(dist[i, perm[i]]) for i in range(k)) == best_cost:
            for i in range(k):
                partners[i].add(perm[i])
    return [tuple(sorted(p)) for p in partners]


# ---------------------------------------------------------------------------------------------
# B-030: align_tied_rows & per-site conservative alternative call withholding
# ---------------------------------------------------------------------------------------------


def test_b030_align_tied_rows_export_complete_ties_and_symmetries():
    assert discovery_api.align_tied_rows is align_tied_rows
    assert "align_tied_rows" in discovery_api.__all__

    # Edge cases: empty K=0, K=1, and unequal row counts fallback.
    assert align_tied_rows(np.empty((0, 4), dtype=np.int8), np.empty((0, 4), dtype=np.int8)) == []
    assert align_tied_rows(np.array([[0, 1]], dtype=np.int8), np.array([[1, 0]], dtype=np.int8)) == [(0,)]
    ref2 = np.array([[0, 0, 1], [1, 1, 0]], dtype=np.int8)
    other3 = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int8)
    assert align_tied_rows(ref2, other3) == [(2,), (0,)]

    # Tied optimal matchings verified against exact K! brute-force enumeration.
    # Four equidistant rows: every permutation that swaps (0,1) or (2,3) achieves optimal cost.
    ref = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0],
            [1, 1, 0, 0, 1, 1],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=np.int8,
    )
    other = np.array(
        [
            [0, 0, 1, 0, 0, 0],  # dist 1 to ref[0], dist 1 to ref[1]
            [0, 0, 0, 1, 0, 0],  # dist 1 to ref[0], dist 1 to ref[1]
            [1, 1, 1, 0, 1, 1],  # dist 1 to ref[2], dist 1 to ref[3]
            [1, 1, 0, 1, 1, 1],  # dist 1 to ref[2], dist 1 to ref[3]
        ],
        dtype=np.int8,
    )
    got = align_tied_rows(ref, other)
    want = _brute_force_optimal_partners(ref, other)
    assert got == want == [(0, 1), (0, 1), (2, 3), (2, 3)]

    # Exact equivariance under row permutation, 0/1 swap, and chromosome mirror.
    perm = np.array([3, 1, 0, 2])
    inv = np.argsort(perm)
    got_perm = align_tied_rows(ref, other[perm])
    assert got_perm == [tuple(sorted(int(inv[j]) for j in js)) for js in got]
    assert align_tied_rows(1 - ref, 1 - other) == got
    assert align_tied_rows(ref[:, ::-1], other[:, ::-1]) == got


def test_b030_shared_alternative_calls_withholds_only_disagreeing_sites():
    # Two founders over 10 sites; alternative panel differs ONLY at site 4 on founder 0.
    hap = np.array([[0, 1, 0, 1, 0, 1, 0, 1, 0, 1], [1, 1, 1, 0, 0, 0, 1, 1, 0, 0]], dtype=np.int64)
    alt_hap = hap.copy()
    alt_hap[0, 4] = 1  # single-site flip on founder 0
    # Permute rows of alternative panel so founder 0 is at index 1 in alternative!
    alt_hap = alt_hap[[1, 0]]
    unk = np.zeros_like(hap, dtype=bool)
    prob = np.where(hap == 1, 0.96, 0.04).astype(np.float64)
    sup = np.full(hap.shape, 8, dtype=np.int64)
    calls = hap.astype(np.int8)

    alt_prob = np.where(alt_hap == 1, 0.92, 0.08).astype(np.float64)
    alt_sup = np.full(alt_hap.shape, 5, dtype=np.int64)
    alt_calls = alt_hap.astype(np.int8)

    _shared_alternative_calls(hap, unk, prob, sup, calls, [(alt_hap, unk, alt_prob, alt_sup, alt_calls)])
    # Founder 0 keeps 9 of 10 sites and withholds ONLY site 4!
    assert calls[0, 4] == -1
    assert prob[0, 4] == 0.5
    assert sup[0, 4] == 0
    agree_sites = [s for s in range(10) if s != 4]
    np.testing.assert_array_equal(calls[0, agree_sites], hap[0, agree_sites])
    np.testing.assert_array_equal(sup[0, agree_sites], 5)
    # Conservative probability moves toward 0.5 (0.92 for ALT, 0.08 for REF).
    expected_p0 = np.where(hap[0, agree_sites] == 1, 0.92, 0.08)
    np.testing.assert_allclose(prob[0, agree_sites], expected_p0, **TOL)
    # Founder 1 agrees at all 10 sites.
    np.testing.assert_array_equal(calls[1], hap[1])
    np.testing.assert_array_equal(sup[1], 5)


def test_b030_align_tied_rows_o_k3_exactness_and_k30_speed():
    """Exact O(K^3) Floyd-Warshall align_tied_rows matches K! brute force on random K=1..6 with
    duplicates and -1 unknowns, and runs in milliseconds at K=30."""
    import time

    rng = np.random.default_rng(30030)
    for k in range(1, 7):
        for trial in range(25):
            n_sites = int(rng.integers(0, 10))
            ref = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(k, n_sites))
            other = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(k, n_sites))
            if trial % 3 == 0 and k >= 2:
                ref[0] = ref[1]
                other[0] = other[1]
            got = align_tied_rows(ref, other)
            want = _brute_force_optimal_partners(ref, other)
            assert got == want

    # K = 30 heavy-tie speed check (AGENTS.md §2.5: <= O(K^3), never O(K^5)).
    ref30 = rng.integers(0, 2, size=(30, 128), dtype=np.int8)
    other30 = ref30.copy()
    other30[:15] = ref30[:15]
    other30[15:] = ref30[0]
    t0 = time.perf_counter()
    got30 = align_tied_rows(ref30, other30)
    elapsed = time.perf_counter() - t0
    assert len(got30) == 30
    assert all(len(js) >= 1 for js in got30)
    assert elapsed < 0.5


def test_b030_shared_alternative_calls_connected_components_symmetries():
    """Connected-component consensus in _shared_alternative_calls eliminates representative-choice
    asymmetry on both the 2-panel K=3 2x2 tie and the 3-panel K=2 tie under panel permutation,
    row permutation, 0<->1 REF/ALT swap, and chromosome mirror reversal."""

    def _run_shared(panels):
        p0 = panels[0]
        unk0 = np.zeros_like(p0, dtype=bool)
        prob0 = np.where(p0 == 1, 0.96, 0.04).astype(np.float64)
        sup0 = np.full(p0.shape, 7, dtype=np.int32)
        calls0 = p0.astype(np.int8).copy()
        alts = []
        for pa in panels[1:]:
            alts.append(
                (
                    pa,
                    np.zeros_like(pa, dtype=bool),
                    np.where(pa == 1, 0.92, 0.08).astype(np.float64),
                    np.full(pa.shape, 5, dtype=np.int32),
                    pa.astype(np.int8),
                )
            )
        _shared_alternative_calls(p0, unk0, prob0, sup0, calls0, alts)
        # Canonicalize row multiset for panel/row permutation invariance checks.
        rows_out = sorted(
            (tuple(calls0[i].tolist()), tuple(round(float(x), 12) for x in prob0[i]), tuple(sup0[i].tolist()))
            for i in range(len(calls0))
        )
        return rows_out

    # 1. 2-panel K=3 2x2 tie (star alignment broke when swapping A vs B as representative).
    panel_a = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int64)
    panel_b = np.array([[0, 1, 0, 0, 0, 1], [0, 1, 0, 0, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int64)
    base_2p = _run_shared([panel_a, panel_b])
    assert _run_shared([panel_b, panel_a]) == base_2p
    assert _run_shared([panel_a[[2, 0, 1]], panel_b[[1, 2, 0]]]) == base_2p
    expected_calls_2p = [[-1, -1, 0, 0, -1, -1], [-1, -1, 0, 0, -1, -1], [1, 1, 1, 1, 1, 1]]
    assert [list(r[0]) for r in base_2p] == expected_calls_2p
    # 0 <-> 1 REF/ALT swap equivariance:
    sw_2p = _run_shared([1 - panel_a, 1 - panel_b])
    sw_expected = sorted(
        (
            tuple(-1 if c < 0 else 1 - c for c in r[0]),
            tuple(round(1.0 - p, 12) for p in r[1]),
            r[2],
        )
        for r in base_2p
    )
    assert sw_2p == sw_expected
    # Chromosome mirror reversal equivariance:
    mir_2p = _run_shared([panel_a[:, ::-1].copy(), panel_b[:, ::-1].copy()])
    mir_expected = sorted((r[0][::-1], r[1][::-1], r[2][::-1]) for r in base_2p)
    assert mir_2p == mir_expected

    # 2. 3-panel K=2 tie: P0<->P2 has 2x2 tie, P0<->P1 and P1<->P2 unique -> all 6 rows form one component.
    p0 = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int64)
    p1 = np.array([[0, 0, 0, 1], [1, 1, 1, 0]], dtype=np.int64)
    p2 = np.array([[0, 0, 1, 1], [1, 1, 0, 0]], dtype=np.int64)
    base_3p = _run_shared([p0, p1, p2])
    assert [list(r[0]) for r in base_3p] == [[-1, -1, -1, -1], [-1, -1, -1, -1]]
    for perm in itertools.permutations([p0, p1, p2]):
        assert _run_shared(list(perm)) == base_3p
    assert _run_shared([1 - p1, 1 - p0, 1 - p2]) == base_3p
    assert _run_shared([p1[:, ::-1].copy(), p2[:, ::-1].copy(), p0[:, ::-1].copy()]) == base_3p


# ---------------------------------------------------------------------------------------------
# B-024, B-142, B-146: residual_births symmetry, multi-row dedup, bounded cluster_cache
# ---------------------------------------------------------------------------------------------


def test_b024_log_odds_bounds_are_exact_negatives_and_swap_symmetric():
    # Exact by construction: LOG_ODDS_MIN == -LOG_ODDS_MAX.
    assert LOG_ODDS_MIN == -LOG_ODDS_MAX
    # Analytic log((1 - eps) / eps) value well above float ULP drift and far below meaningful log-odds scale (AGENTS §2.6).
    assert math.isclose(LOG_ODDS_MAX, 36.04365338911715, rel_tol=1e-9, abs_tol=1e-10)

    # Two samples with exact-zero opposite residual likelihoods: 1 extreme ALT + 1 extreme REF must cancel to 0.5!
    gl = np.array(
        [
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],  # sample 0: strong ALT at site 0, strong REF at site 1
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],  # sample 1: strong REF at site 0, strong ALT at site 1
        ],
        dtype=np.float64,
    )
    obs = np.ones((2, 2), dtype=bool)
    rows = np.array([[0, 0]], dtype=np.int64)
    # Subtracting row 0 (all REF): residual_zero = GL[0], residual_one = GL[1] -> use het/hom so zero/one hit 0!
    gl_res = np.array(
        [
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],  # residual_zero=0 (ALT=1) at site 0; residual_one=0 (REF=0) at site 1
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],  # residual_one=0 (REF=0) at site 0; residual_zero=0 (ALT=1) at site 1
        ],
        dtype=np.float64,
    )
    resp = np.ones((2, 1), dtype=np.float64)
    pi = np.array([0], dtype=np.int64)
    pj = np.array([0], dtype=np.int64)
    out = residual_births._residual_records(resp, pi, pj, 1, gl_res, obs, rows, 0.8, 0.25, 1e-6, 1e-6)
    out_sw = residual_births._residual_records(
        resp, pi, pj, 1, np.ascontiguousarray(gl_res[..., ::-1]), obs, 1 - rows, 0.8, 0.25, 1e-6, 1e-6
    )
    odds = out[6]
    odds_sw = out_sw[6]
    np.testing.assert_allclose(odds_sw, -odds, **TOL)
    # Equal extreme REF and ALT evidence cancels exactly to posterior 0.5.
    prob, _ = residual_births._consensus(np.array([0, 1], dtype=np.int64), out[0], out[2], out[5], odds, 0.9)
    np.testing.assert_allclose(prob, [0.5, 0.5], **TOL)


def test_b142_has_near_duplicate_checks_all_rows_not_just_closest():
    n_sites = 100
    # Candidate is called on all 100 sites (all 0.01 -> allele 0).
    candidate = np.full(n_sites, 0.01, dtype=np.float64)
    # Row 0: agrees at 70 sites (distance 0.0!) and uncalled (0.5) at 30 sites -> coverage = 0.70 < 0.95.
    row0 = np.full(n_sites, 0.01, dtype=np.float64)
    row0[:30] = 0.5
    # Row 1: called on all 100 sites, 1 mismatch at site 0 (distance = 0.01 <= 0.02, coverage = 1.0 >= 0.95!).
    row1 = np.full(n_sites, 0.01, dtype=np.float64)
    row1[0] = 0.99
    existing = np.ascontiguousarray(np.stack([row0, row1]))

    # _has_near_duplicate finds row1 (passing coverage >= 0.95) even when row0 has smaller distance 0.0
    # with insufficient coverage 0.70, and is invariant under row order & 0/1 swap.
    assert residual_births._has_near_duplicate(candidate, existing, 60, n_sites, 0.90, 0.02, 0.95) is True
    assert residual_births._has_near_duplicate(candidate, existing[::-1].copy(), 60, n_sites, 0.90, 0.02, 0.95) is True
    assert residual_births._has_near_duplicate(1.0 - candidate, 1.0 - existing, 60, n_sites, 0.90, 0.02, 0.95) is True
    # Strict distance bound 0.005 excludes row1 (0.01 > 0.005) and coverage excludes row0 -> False.
    assert residual_births._has_near_duplicate(candidate, existing, 60, n_sites, 0.90, 0.005, 0.95) is False


def test_b146_cluster_cache_is_bounded_lru():
    gl = np.full((2, 4, 3), 1.0 / 3.0, dtype=np.float64)
    obs = np.ones((2, 4), dtype=bool)
    inputs = residual_births.ResidualInputs(gl, obs)
    assert isinstance(inputs.cluster_cache, OrderedDict)

    # Insert 300 distinct 2x2 distance matrices -> cache stays capped at 256.
    keys = (b"\x00\x01", b"\x01\x00")
    for idx in range(300):
        d = np.array([[0.0, 0.05 + idx * 1e-4], [0.05 + idx * 1e-4, 0.0]], dtype=np.float64)
        residual_births._cluster_cached(d, 0.5, inputs.cluster_cache, keys)
        if idx == 100:
            # Touch entry 0 so LRU moves it to the MRU end before capacity is exceeded.
            d0 = np.array([[0.0, 0.05], [0.05, 0.0]], dtype=np.float64)
            residual_births._cluster_cached(d0, 0.5, inputs.cluster_cache, keys)
    assert len(inputs.cluster_cache) == 256
    # Entry 0 was refreshed at idx=100 (within last 256 entries) so it survives, whereas entry 1 was evicted.
    d0 = np.array([[0.0, 0.05], [0.05, 0.0]], dtype=np.float64)
    d1 = np.array([[0.0, 0.05 + 1e-4], [0.05 + 1e-4, 0.0]], dtype=np.float64)
    prev_len = len(inputs.cluster_cache)
    # Calling with d0 hits cache without changing cache keys.
    keys_before = set(inputs.cluster_cache.keys())
    residual_births._cluster_cached(d0, 0.5, inputs.cluster_cache, keys)
    assert set(inputs.cluster_cache.keys()) == keys_before and len(inputs.cluster_cache) == prev_len
    # Calling with d1 misses cache and inserts a new key while keeping size at 256.
    residual_births._cluster_cached(d1, 0.5, inputs.cluster_cache, keys)
    assert set(inputs.cluster_cache.keys()) != keys_before and len(inputs.cluster_cache) == 256


# ---------------------------------------------------------------------------------------------
# B-025 & B-144: data_birth_order, collect_birth_starts, replacement limit, binned graph, buckets
# ---------------------------------------------------------------------------------------------


def test_b025_wide_class_anchored_bands_and_leading_class_admission():
    # 20 samples spaced at 0.5 * q steps: leader-anchored balls (D01-02 / D04-04) partition them into
    # bounded-span classes (span <= q, wide_classes == 0) instead of chaining into one wide class.
    q = 0.01
    n = 20
    excess = 10.0 - np.arange(n, dtype=np.float64) * (0.5 * q)
    obs = np.where(np.arange(n) % 2 == 0, 50, 80).astype(np.int64)
    order, groups, classes = moves.data_birth_order(excess, obs, range(n), q, reverse=False)
    assert classes is not None and classes.wide_classes == 0
    # Leader-anchored classes partition the 20 samples into multiple span-<=q groups, contiguous and best-first.
    assert len(set(groups)) > 1
    # Within leader class 0 (samples 0, 1, 2 within 1.0 * q of 10.0), obs=80 (sample 1) precedes obs=50!
    assert order[0] == 1 and groups[0][0] == 0
    assert groups[0][-1] == 80
    # Groups appear in non-decreasing (class, -obs) order so identical groups are contiguous.
    assert groups == sorted(groups, key=lambda g: (g[0], -g[1]))

    # collect_birth_starts: overlarge leading class (total == 0, len(unique) > hard_cap) admits hard_cap!
    keys_all = [bytes([i]) for i in range(10)]
    omissions_fwd: list[dict] = []
    collected_fwd, cut_fwd = moves.collect_birth_starts(
        order=[0],
        groups=[(0, 0)],
        seeds_of=lambda _: keys_all,
        budget=2,
        hard_cap=4,
        omissions=omissions_fwd,
        key_of=lambda x: x,
        reverse=False,
    )
    assert cut_fwd is True
    assert len(collected_fwd) == 1 and collected_fwd[0] == keys_all[:4]
    assert omissions_fwd[0]["cause"] == "data_birth_tie_class_at_budget"
    assert omissions_fwd[0]["count"] == 6

    omissions_rev: list[dict] = []
    collected_rev, cut_rev = moves.collect_birth_starts(
        order=[0],
        groups=[(0, 0)],
        seeds_of=lambda _: keys_all,
        budget=2,
        hard_cap=4,
        omissions=omissions_rev,
        key_of=lambda x: x,
        reverse=True,
    )
    assert cut_rev is True
    assert len(collected_rev) == 1 and collected_rev[0] == list(reversed(keys_all))[:4]
    assert omissions_rev[0]["count"] == 6


def test_b144_replacement_limit_binned_graph_normalization_and_usage_buckets():
    sp = SearchParameters()
    assert sp.replacement_children_limit(1) == 48
    assert sp.replacement_children_limit(11) == 48
    assert sp.replacement_children_limit(12) == 52
    assert sp.replacement_children_limit(15) == 64
    assert sp.replacement_children_limit(30) == 64

    # _assignment_graph_binned: bounded W <= sites * N, gcd-normalized, mirror & sample-order invariant.
    k, n, length = 4, 10, 800
    bin_starts = np.array([0, 397], dtype=np.int64)
    bin_stops = np.array([397, 800], dtype=np.int64)
    seg_offsets = np.arange(0, 2 * n + 1, 2, dtype=np.int32)
    seg_bstart = np.tile(np.array([0, 1], dtype=np.int32), n)
    seg_bstop = np.tile(np.array([1, 2], dtype=np.int32), n)
    seg_a = np.tile(np.array([0, 1], dtype=np.int16), n)
    seg_b = np.tile(np.array([2, 3], dtype=np.int16), n)
    for arr in (bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b):
        arr.setflags(write=False)

    w = moves._assignment_graph_binned(k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b)
    np.testing.assert_array_equal(w, w.T)
    upper_w = int(np.triu(w, 1).sum())
    assert upper_w == length and w[0, 2] == 397 and w[1, 3] == 403
    nz = w[np.triu_indices(k, 1)]
    nz = nz[nz > 0]
    assert math.gcd(*nz.tolist()) == 1

    # Single-segment RLE with L=800 matches assignment_graph up to gcd.
    one_bs = np.array([0], dtype=np.int64)
    one_be = np.array([800], dtype=np.int64)
    one_off = np.arange(0, n + 1, dtype=np.int32)
    one_bstart = np.zeros(n, dtype=np.int32)
    one_bstop = np.ones(n, dtype=np.int32)
    one_a = np.array([0, 0, 0, 1, 1, 2, 0, 0, 1, 0], dtype=np.int16)
    one_b = np.array([1, 1, 1, 2, 2, 3, 2, 2, 3, 1], dtype=np.int16)
    for arr in (one_bs, one_be, one_off, one_bstart, one_bstop, one_a, one_b):
        arr.setflags(write=False)
    w_one = moves._assignment_graph_binned(k, one_bs, one_be, one_off, one_bstart, one_bstop, one_a, one_b)
    asg = np.stack([one_a, one_b], axis=1).astype(np.int64)
    asg.setflags(write=False)
    w_ref = moves.assignment_graph(asg, k)
    np.testing.assert_array_equal(w_one, w_ref)

    # Usage-bucketed replacements: least-used deleted row enters before heavily-used deleted rows!
    rows3 = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],  # heavy usage (8 hom samples -> 16 copies)
            [1, 1, 1, 1, 1, 1, 1, 1],  # heavy usage (8 hom samples -> 16 copies)
            [0, 1, 0, 1, 0, 1, 0, 1],  # low usage (1 hom sample -> 2 copies)
        ],
        dtype=np.int64,
    )
    dosage = np.vstack([np.tile(2 * rows3[0], (8, 1)), np.tile(2 * rows3[1], (8, 1)), 2 * rows3[2][None, :]])
    gl = np.where(dosage[..., None] == np.arange(3), 0.998, 0.001)
    obs = np.ones(dosage.shape, dtype=bool)
    cfg = DiscoveryParameters()
    ws = prepare_workspace(gl, obs, cfg.model, bin_reset=B.BIN_RESET)
    # Use a distinct 2-row parent so deleting low-usage row 2 produces a genuine replacement != parent2 (A12-08c).
    alt_parent2 = np.array([[0, 0, 1, 1, 0, 0, 1, 1], [1, 1, 0, 0, 1, 1, 0, 0]], dtype=np.int64)
    (fit2,) = fit_starts(ws, [alt_parent2], 0)
    parent2 = canonical_solution(fit2, ws)
    (fit3,) = fit_starts(ws, [rows3], 10)
    birth3 = canonical_solution(fit3, ws)
    # limit=1 admits ONLY the least-used deletion bucket (deleting row 2 -> keeping rows 0 and 1)!
    omissions: list[dict] = []
    children, omitted = moves.replacements(ws, parent2, [birth3], cfg, limit=1, omissions=omissions)
    assert omitted == 2
    assert len(children) == 1
    assert B.rows_as_set(children[0].haplotypes) == B.rows_as_set(rows3[:2])
    # And when parent IS rows3[:2], deleting row 2 is skipped so parent.key is never re-emitted.
    (fit_same,) = fit_starts(ws, [rows3[:2]], 10)
    parent_same = canonical_solution(fit_same, ws)
    same_children, _ = moves.replacements(ws, parent_same, [birth3], cfg, limit=1)
    assert all(child.key != parent_same.key for child in same_children)


# ---------------------------------------------------------------------------------------------
# B-026: Three-tier 0/1-swap-equivariant Hamming landmark selection
# ---------------------------------------------------------------------------------------------


def test_b026_hamming_landmarks_never_return_zero_anchors_across_all_three_tiers():
    # Tier 1: exact 50/50 prototype is all -1 (< minimum_joint), differentiated by n_called / counts.
    rows_t1 = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1],
            [0, 1, 0, 1, -1, -1],
            [1, 0, 1, 0, -1, -1],
        ],
        dtype=np.int8,
    )
    res_t1 = landmarks.select(rows_t1, 2, kind="hamming", minimum_joint=2)
    res_t1_sw = landmarks.select(np.where(rows_t1 < 0, -1, 1 - rows_t1).astype(np.int8), 2, kind="hamming", minimum_joint=2)
    assert len(res_t1.anchors) == 2
    assert B.rows_as_set(res_t1_sw.rows[res_t1_sw.anchors]) == B.rows_as_set(
        np.where(res_t1.rows[res_t1.anchors] < 0, -1, 1 - res_t1.rows[res_t1.anchors])
    )

    # Tier 2: exact 50/50 fraction, equal n_called, equal counts -> c2 centrality isolates the tight cluster!
    # 4 pairs of mutually close/complement rows around [0,0,0,0,0,0,0,0] + 4 orthogonal rows (equal counts=1, all called).
    cluster_rows = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [1, 1, 1, 1, 1, 1, 0, 1],
            [0, 1, 0, 1, 0, 1, 0, 1],
            [1, 0, 1, 0, 1, 0, 1, 0],
        ],
        dtype=np.int8,
    )
    res_t2 = landmarks.select(cluster_rows, 2, kind="hamming", minimum_joint=4)
    res_t2_sw = landmarks.select((1 - cluster_rows).astype(np.int8), 2, kind="hamming", minimum_joint=4)
    res_t2_mir = landmarks.select(np.ascontiguousarray(cluster_rows[:, ::-1]), 2, kind="hamming", minimum_joint=4)
    assert len(res_t2.anchors) == 2
    # All-0 and all-1 have highest c2 centrality!
    assert B.rows_as_set(res_t2.rows[res_t2.anchors]) == B.rows_as_set(cluster_rows[:2])
    assert B.rows_as_set(res_t2_sw.rows[res_t2_sw.anchors]) == B.rows_as_set(1 - res_t2.rows[res_t2.anchors])
    assert B.rows_as_set(res_t2_mir.rows[res_t2_mir.anchors]) == B.rows_as_set(res_t2.rows[res_t2.anchors][:, ::-1])

    # Tier 3: Walsh/Hadamard symmetric set with missing sites where e_dist, n_called, counts AND c2 ALL tie!
    walsh = np.array(
        [
            [0, 0, 0, 0, -1],
            [1, 1, 1, 1, -1],
            [0, 0, 1, 1, -1],
            [1, 1, 0, 0, -1],
            [0, 1, 0, 1, -1],
            [1, 0, 1, 0, -1],
            [0, 1, 1, 0, -1],
            [1, 0, 0, 1, -1],
        ],
        dtype=np.int8,
    )
    res_t3 = landmarks.select(walsh, 2, kind="hamming", minimum_joint=2)
    walsh_sw = np.where(walsh < 0, -1, 1 - walsh).astype(np.int8)
    res_t3_sw = landmarks.select(walsh_sw, 2, kind="hamming", minimum_joint=2)
    assert len(res_t3.anchors) == 2
    # Min/max swap-symmetric pair is exact 0/1-swap equivariant even with -1 missing entries!
    assert B.rows_as_set(res_t3_sw.rows[res_t3_sw.anchors]) == B.rows_as_set(
        np.where(res_t3.rows[res_t3.anchors] < 0, -1, 1 - res_t3.rows[res_t3.anchors])
    )


def test_landmarks_select_empty_rows_or_sites_guard():
    """landmarks.select handles 0 rows or 0 sites cleanly without reshape ValueError or ZeroDivisionError."""
    for empty_ham in (
        np.empty((0, 6), dtype=np.int8),
        np.empty((0, 0), dtype=np.int8),
        np.empty((5, 0), dtype=np.int8),
    ):
        res = landmarks.select(empty_ham, 4, kind="hamming", minimum_joint=1)
        assert res.anchors.size == 0
        assert res.matrix.shape == (0, 0)
        assert res.stats["records"] == len(empty_ham)
        assert res.stats["anchors"] == 0
        assert res.lift([]) == ()
        assert res.packed_membership().shape[0] == 0

    for empty_agr in (
        np.empty((0, 6, 3), dtype=np.float64),
        np.empty((4, 0, 3), dtype=np.float64),
    ):
        res = landmarks.select(empty_agr, 4, kind="agreement")
        assert res.anchors.size == 0
        assert res.matrix.shape == (0, 0)
        assert res.stats["records"] == len(empty_agr)

    with pytest.raises(ValueError):
        landmarks.select(np.empty((0, 4), dtype=np.int8), 4, kind="bogus")


# ---------------------------------------------------------------------------------------------
# B-147: archive_scores in merge_dropout_shadows & clean k_log_scores / score_margin in search.py
# ---------------------------------------------------------------------------------------------


def test_b147_shadow_merge_competes_against_clean_archive_and_drops_dirty_keys():
    length = 28
    f0 = np.tile([0, 1], 14).astype(np.int64)
    f1 = (1 - f0).astype(np.int64)
    f2 = np.tile([0, 0, 1, 1], 7).astype(np.int64)
    f0_del = f0.copy()
    f0_del[8:12] = f1[8:12]
    genotypes = np.stack(
        [f0 + f1] * 10 + [f0 + f2] * 8 + [f1 + f2] * 6 + [f0_del + f1] * 12,
        axis=0,
    )
    low = 0.002
    table = np.array([[0.996, low, low], [low, 0.996, low], [low, low, 0.996]], dtype=np.float64)
    gl = np.ascontiguousarray(table[genotypes])
    obs = np.ones(genotypes.shape, dtype=bool)
    cfg = DiscoveryParameters()

    # 1. Direct merge_dropout_shadows with archive_scores: clean higher-scoring archived K=3 wins,
    #    while a dirty higher-scoring archived K=3 is excluded.
    state = SearchState(gl, obs, cfg, bin_reset=B.BIN_RESET)
    _, ref4 = fit_panels(state.workspace, [np.stack([f0, f0_del, f1, f2])], cfg.model.max_iterations)
    sol4 = next(s for s in ref4 if s.k == 4)
    sc4 = score_solutions(state.score_workspace, [sol4], state.active)[0]
    state.score_cache[sol4.key] = sc4
    _, ref3 = fit_panels(state.workspace, [np.stack([f0, f1, f2])], cfg.model.max_iterations)
    sol3_clean = ref3[0]
    # Fabricate a clean archived PanelScore with a boosted score (and a dirty one with an even higher score)
    # to confirm shadow-free archive inclusion and dirty-archive exclusion cleanly.
    sol3_alt_rows = np.stack([f0, f1, f2 ^ 1])
    _, ref3_alt = fit_panels(state.workspace, [sol3_alt_rows], cfg.model.max_iterations)
    # Use a genuinely clean K=3 solution with distinct key and higher log_score in archive_scores.
    boosted_clean = PanelScore(sol3_clean, 0.0, 0.0, 0.0, 999.0)
    boosted_dirty = PanelScore(sol4, 0.0, 0.0, 0.0, 9999.0)
    merged, _, _, changed = shadows.merge_dropout_shadows(
        (sc4,),
        likelihood=state.likelihood,
        observed=state.observed,
        active=state.active,
        workspace=state.workspace,
        score_workspace=state.score_workspace,
        score_cache=state.score_cache,
        max_iterations=cfg.model.max_iterations,
        quantum=state.quanta.nll,
        content=state.content,
        reverse=False,
        archive_scores={3: (boosted_clean,), 4: (boosted_dirty,)},
    )
    assert changed is True and len(merged) == 1 and merged[0].k == 3
    # Dirty K=4 panel was NOT re-admitted; clean archived K=3 competed cleanly.
    assert merged[0].solution.key == sol3_clean.key

    # 2. End-to-end search_block: dirty K=4 dropped from summary.k_values, k_log_scores[selected_k] matches
    #    selected panel score, and score_margin compares strictly against surviving clean K's (positive!).
    res = search_block(gl, obs, cfg, bin_reset=B.BIN_RESET)
    assert res.selected is not None and res.selected.k == 3
    assert res.summary.shadow_merged is True
    assert 4 not in res.summary.k_values.tolist()
    assert 3 in res.summary.k_values.tolist()
    k_idx = res.summary.k_values.tolist().index(3)
    sc3_actual = score_solutions(state.score_workspace, [res.selected], state.active)[0]
    np.testing.assert_allclose(res.summary.k_log_scores[k_idx], sc3_actual.log_score, **TOL)
    other_scores = [res.summary.k_log_scores[i] for i in range(len(res.summary.k_values)) if i != k_idx]
    expected_margin = float(sc3_actual.log_score - max(other_scores)) if other_scores else math.inf
    np.testing.assert_allclose(res.summary.score_margin, expected_margin, **TOL)
    assert res.summary.score_margin > 0.0
    assert res.summary.shadow_merge_delta_nats < 0.0


def test_b142_shadow_merge_admits_all_clean_archived_ks_and_nonnegative_margin(monkeypatch):
    """B-142: merge_dropout_shadows admits clean archived panels across ALL archived K values (not only
    candidate_ks), so a higher-scoring clean archived K=2 wins over a reduced K=3 and search_block never
    reports a negative score_margin."""
    f0 = np.tile([0, 1], 14).astype(np.int64)
    f1 = (1 - f0).astype(np.int64)
    f2 = np.tile([0, 0, 1, 1], 7).astype(np.int64)
    f0_del = f0.copy()
    f0_del[8:12] = f1[8:12]
    genotypes = np.stack([f0 + f1] * 10 + [f0 + f2] * 8 + [f1 + f2] * 6 + [f0_del + f1] * 12, axis=0)
    low = 0.002
    table = np.array([[0.996, low, low], [low, 0.996, low], [low, low, 0.996]], dtype=np.float64)
    gl = np.ascontiguousarray(table[genotypes])
    obs = np.ones(genotypes.shape, dtype=bool)
    cfg = DiscoveryParameters()

    state = SearchState(gl, obs, cfg, bin_reset=B.BIN_RESET)
    _, ref4 = fit_panels(state.workspace, [np.stack([f0, f0_del, f1, f2])], cfg.model.max_iterations)
    sol4 = next(s for s in ref4 if s.k == 4)
    sc4 = score_solutions(state.score_workspace, [sol4], state.active)[0]
    state.score_cache[sol4.key] = sc4
    _, ref2 = fit_panels(state.workspace, [np.stack([f0, f1])], cfg.model.max_iterations)
    sol2_clean = next(s for s in ref2 if s.k == 2)
    # Give clean archived K=2 a higher score than the reduced K=3 candidate (and include a dirty K=4 higher still).
    boosted_k2_clean = PanelScore(sol2_clean, 0.0, 0.0, 0.0, 500.0)
    boosted_k4_dirty = PanelScore(sol4, 0.0, 0.0, 0.0, 9999.0)
    merged, _, _, changed = shadows.merge_dropout_shadows(
        (sc4,),
        likelihood=state.likelihood,
        observed=state.observed,
        active=state.active,
        workspace=state.workspace,
        score_workspace=state.score_workspace,
        score_cache=state.score_cache,
        max_iterations=cfg.model.max_iterations,
        quantum=state.quanta.nll,
        content=state.content,
        reverse=False,
        archive_scores={2: (boosted_k2_clean,), 4: (boosted_k4_dirty,)},
    )
    assert changed is True
    assert len(merged) == 1
    assert merged[0].k == 2
    assert merged[0].solution.key == sol2_clean.key

    # End-to-end search_block check: inject a clean K=2 panel that outscores reduced K=3 into forward.class_scores
    # right after forward.run() to verify selected winner, k_values/k_log_scores, and non-negative score_margin.
    orig_run = SearchState.run

    def patched_run(self, progress=None):
        orig_run(self, progress)
        if 2 in self.class_scores and self.class_scores[2] and 4 in self.class_scores:
            k4_max = max(sc.log_score for sc in self.class_scores[4])
            # Place clean K=2 below dirty K=4 (so K=4 triggers shadow merge) and strictly above K=3!
            k3_max = max(sc.log_score for sc in self.class_scores[3]) if 3 in self.class_scores else k4_max - 500.0
            target_k2 = 0.5 * (k4_max + k3_max)
            base_k2 = self.class_scores[2][0]
            elevated_k2 = replace(base_k2, log_score=target_k2)
            self.class_scores[2] = (elevated_k2,)
            self.scores[2] = elevated_k2
            self.representatives[2] = elevated_k2.solution

    monkeypatch.setattr(SearchState, "run", patched_run)
    res_k2 = search_block(gl, obs, cfg, bin_reset=B.BIN_RESET)
    assert res_k2.selected is not None and res_k2.selected.k == 2
    assert res_k2.summary.shadow_merged is True
    assert 4 not in res_k2.summary.k_values.tolist()
    assert res_k2.summary.score_margin > 0.0
    idx_k2 = res_k2.summary.k_values.tolist().index(2)
    assert res_k2.summary.k_log_scores[idx_k2] == float(np.max(res_k2.summary.k_log_scores))


# ---------------------------------------------------------------------------------------------
# B-027 + B-143: Mirror-symmetric partition_blocks (strict max_total_span), hmm_bin_layout & pilot
# ---------------------------------------------------------------------------------------------


def test_b143_hmm_bin_layout_is_mirror_symmetric_and_readonly():
    rng = np.random.default_rng(143)
    for case in (
        np.linspace(0.0, 0.002, 40),
        10.0 + np.arange(40, dtype=np.float64) * 0.00005,
        np.cumsum(np.concatenate([[0.0], rng.exponential(0.00012, 60)])),
        np.array([0.0, 0.0, 0.0001, 0.001, 0.0011, 0.0012, 0.005, 0.0051]),
    ):
        bs, be = hmm_bin_layout(case, 0.00025)
        assert not bs.flags.writeable and not be.flags.writeable
        assert bs[0] == 0 and be[-1] == len(case)
        assert np.all(bs[1:] == be[:-1])
        rev_m = case[-1] - case[::-1]
        r_bs, r_be = hmm_bin_layout(rev_m, 0.00025)
        n = len(case)
        np.testing.assert_array_equal(bs, n - r_be[::-1])
        np.testing.assert_array_equal(be, n - r_bs[::-1])


def test_b027_and_b143_partition_blocks_mirror_symmetry_and_strict_max_total_span():
    gmap = ChromosomeGeneticMap("chr_sym", default_rate_cm_per_mb=10.0)
    params = BlockPartitionParameters()

    # 1. Exact mirror symmetry across diverse regimes:
    #    (a) 805 odd coldspot sites, (b) 1200 even coldspot sites,
    #    (c) hard desert with symmetric orphan tie, (d) soft deserts with tied gaps,
    #    (e) non-discovery even midpoint run, (f) randomized asymmetric maps.
    rng = np.random.default_rng(2026)
    cases = []
    # (a) 805 odd coldspot
    cases.append((np.arange(805, dtype=np.int64) * 10, np.full(805, 0.1), np.ones(805, dtype=bool), params))
    # (b) 1200 even coldspot
    cases.append((np.arange(1200, dtype=np.int64) * 10, np.full(1200, 0.5), np.ones(1200, dtype=bool), params))
    # (c) symmetric orphan tie: 15 SNPs --6cM-- 2 orphans --6cM-- 15 SNPs
    p_orp = np.concatenate(
        [np.arange(15) * 1_000, np.array([614_000, 615_000]), 1_215_000 + np.arange(15) * 1_000]
    ).astype(np.int64)
    cases.append((p_orp, np.full(len(p_orp), 2.0), np.ones(len(p_orp), dtype=bool), params))
    # (d) tied soft deserts
    p_soft = np.concatenate(
        [np.arange(10) * 1_000, 260_000 + np.arange(10) * 1_000, 520_000 + np.arange(10) * 1_000]
    ).astype(np.int64)
    cases.append((p_soft, np.full(len(p_soft), 2.0), np.ones(len(p_soft), dtype=bool), params))
    # (e) non-discovery even midpoint run (4 sites all at exact midpoint 30,000 bp)
    p_mid = np.concatenate(
        [np.linspace(0, 10_000, 15, dtype=np.int64), np.full(4, 30_000, dtype=np.int64), np.linspace(50_000, 60_000, 15, dtype=np.int64)]
    )
    d_mid = np.array([True] * 15 + [False] * 4 + [True] * 15)
    cases.append((p_mid, np.where(d_mid, 3.0, 0.0), d_mid, params))
    # (f) randomized asymmetric contigs (with & without non-discovery sites)
    for seed in range(6):
        r = np.random.default_rng(500 + seed)
        n_all = int(r.integers(60, 250))
        steps = r.exponential(3_000.0, size=n_all - 1).astype(np.int64) + 10
        pos_r = np.concatenate([[0], np.cumsum(steps)])
        disc_r = r.random(n_all) > 0.25
        disc_r[0] = True
        disc_r[-1] = True
        info_r = np.where(disc_r, r.uniform(0.2, 4.0, size=n_all), 0.0)
        p_small = BlockPartitionParameters(max_sites=30, max_total_site_factor=2)
        cases.append((pos_r, info_r, disc_r, p_small))

    for pos, info, disc, cfg in cases:
        fwd = partition_blocks(pos, gmap, info, disc, cfg)
        rev_pos = (pos[0] + pos[-1]) - pos[::-1]
        rev = partition_blocks(rev_pos, gmap, info[::-1], disc[::-1], cfg)
        mirrored = len(pos) - rev[::-1, ::-1]
        np.testing.assert_array_equal(fwd, mirrored)
        assert fwd[0, 0] == 0 and fwd[-1, 1] == len(pos)
        assert np.all(fwd[1:, 0] == fwd[:-1, 1])

    # 2. B-027: strict max_total_span enforcement even when cum_info < i_min!
    cfg_tight = BlockPartitionParameters(min_sites=4, max_sites=20, max_total_site_factor=2)  # max_total_span = 40
    # 2a. Single huge non-discovery desert (100 non-disc sites > 40) with very low info (< i_min).
    disc_desert = np.zeros(120, dtype=bool)
    disc_desert[:6] = True
    disc_desert[114:] = True
    pos_desert = np.arange(120, dtype=np.int64) * 10
    info_low = np.where(disc_desert, 0.1, 0.0)  # total 1.2 nats << 25.0
    spans_d = partition_blocks(pos_desert, gmap, info_low, disc_desert, cfg_tight)
    assert len(spans_d) >= 2
    for lo, hi in spans_d:
        d_in = np.flatnonzero(disc_desert[lo:hi]) + lo
        assert len(d_in) <= cfg_tight.max_sites
        if len(d_in) >= 2:
            assert int(d_in[-1] - d_in[0]) <= cfg_tight.max_total_site_factor * cfg_tight.max_sites

    # 2b. Sparse discovery sites every 10 sites (total span 190 > 40, no single gap > 40, low info).
    disc_sparse = np.zeros(200, dtype=bool)
    disc_sparse[::10] = True
    pos_sparse = np.arange(200, dtype=np.int64) * 10
    info_sparse = np.where(disc_sparse, 0.1, 0.0)
    spans_s = partition_blocks(pos_sparse, gmap, info_sparse, disc_sparse, cfg_tight)
    for lo, hi in spans_s:
        d_in = np.flatnonzero(disc_sparse[lo:hi]) + lo
        assert len(d_in) <= cfg_tight.max_sites
        if len(d_in) >= 2:
            assert int(d_in[-1] - d_in[0]) <= cfg_tight.max_total_site_factor * cfg_tight.max_sites


def test_b027_step4_flat_zero_cm_and_odd_midpoint_mirror_symmetry():
    """B-027/B-143 Step 4: flat 0-cM intervals fall back to exact physical midpoint, and odd 1-site
    midpoint runs break ties mirror-symmetrically with 0 non-palindrome asymmetries across 200 trials."""
    flat_map = ChromosomeGeneticMap("chr_flat", default_rate_cm_per_mb=0.0)
    cfg = BlockPartitionParameters(min_sites=4, max_sites=16, max_total_site_factor=2, min_information_nats=5.0)

    # 1. Explicit flat 0-cM interval with 1-site odd midpoint and unequal adjacent blocks (left 6 vs right 8 disc sites).
    #    17 non-discovery sites separate left (0..5) and right (23..30) so Step 0 splits across the gap (> max_total_span=16),
    #    placing index 14 at the exact physical midpoint 15_000 between pos[5]=5_000 and pos[23]=25_000.
    pos_odd = np.concatenate(
        [
            np.arange(6, dtype=np.int64) * 1_000,
            6_000 + np.arange(8, dtype=np.int64) * 1_000,
            np.array([15_000], dtype=np.int64),
            17_000 + np.arange(8, dtype=np.int64) * 1_000,
            25_000 + np.arange(8, dtype=np.int64) * 1_000,
        ]
    )
    disc_odd = np.array([True] * 6 + [False] * 17 + [True] * 8, dtype=bool)
    info_odd = np.where(disc_odd, 2.0, 0.0)
    cfg_small = BlockPartitionParameters(min_sites=4, max_sites=8, max_total_site_factor=2, min_information_nats=5.0)
    fwd_o = partition_blocks(pos_odd, flat_map, info_odd, disc_odd, cfg_small)
    rev_o = partition_blocks((pos_odd[0] + pos_odd[-1]) - pos_odd[::-1], flat_map, info_odd[::-1], disc_odd[::-1], cfg_small)
    np.testing.assert_array_equal(fwd_o, len(pos_odd) - rev_o[::-1, ::-1])
    # Smaller block (left, 6 disc sites < right, 8 disc sites) receives the exact midpoint site 14 -> cut == 15.
    assert fwd_o.shape == (2, 2) and int(fwd_o[0, 1]) == 15

    # 2. 200 randomized trials (100 flat 0-cM + 100 variable rate, including uniform physical grids to trigger exact midpoints).
    asym = 0
    for trial in range(200):
        r = np.random.default_rng(14300 + trial)
        n_all = int(r.integers(25, 140))
        if trial < 100:
            steps = np.full(n_all - 1, 100, dtype=np.int64) if trial % 3 == 0 else r.integers(1, 2_000, size=n_all - 1, dtype=np.int64)
            gmap_t = flat_map
        else:
            steps = np.full(n_all - 1, 1_000, dtype=np.int64) if trial % 3 == 0 else r.exponential(2_500.0, size=n_all - 1).astype(np.int64) + 1
            gmap_t = ChromosomeGeneticMap("chr_var", default_rate_cm_per_mb=float(r.uniform(0.5, 20.0)))
        pos_t = np.concatenate([[0], np.cumsum(steps)])
        disc_t = r.random(n_all) > 0.45
        disc_t[0] = True
        disc_t[-1] = True
        info_t = np.where(disc_t, 1.0 if trial % 4 == 0 else r.uniform(0.1, 3.0, size=n_all), 0.0)
        fwd = partition_blocks(pos_t, gmap_t, info_t, disc_t, cfg)
        rev = partition_blocks((pos_t[0] + pos_t[-1]) - pos_t[::-1], gmap_t, info_t[::-1], disc_t[::-1], cfg)
        mir = len(pos_t) - rev[::-1, ::-1]
        if not np.array_equal(fwd, mir):
            is_pal = (
                np.array_equal(np.diff(pos_t), np.diff(pos_t)[::-1])
                and np.array_equal(disc_t, disc_t[::-1])
                and np.allclose(info_t, info_t[::-1], rtol=1e-12, atol=1e-12)
            )
            if not is_pal:
                asym += 1
    assert asym == 0


def test_b143_pilot_decode_units_fallback_is_mirror_symmetric_on_non_multiple_sites():
    rng = np.random.default_rng(1430)
    n_samples, n_sites, k = 6, 20, 2  # 20 is NOT a multiple of snps_per_bin=8 -> palindromic [6, 8, 6]!
    latent = rng.integers(0, 2, size=(k, n_sites), dtype=np.int8)
    lh = rng.dirichlet([0.5, 0.5, 0.5], size=(n_samples, n_sites))
    obs = rng.random((n_samples, n_sites)) > 0.1
    q = rng.dirichlet([1.5, 1.5, 1.5], size=(n_samples, n_sites))
    coh = np.ascontiguousarray(np.stack((q[..., 0], q[..., 2]), axis=-1))
    bg = background_likelihoods(lh, coh)
    grid = np.array([1e-6, 0.01, 0.1], dtype=np.float64)

    ll_f, cells_f = decode_units(
        lh, bg, obs, latent, snps_per_bin=8, cohort=coh, switch_penalty=2.0, unknown_entry=1.5, decode_rate=1e-6, grid=grid
    )
    ll_r, cells_r = decode_units(
        np.ascontiguousarray(lh[:, ::-1, :]),
        np.ascontiguousarray(bg[:, ::-1]),
        np.ascontiguousarray(obs[:, ::-1]),
        np.ascontiguousarray(latent[:, ::-1]),
        snps_per_bin=8,
        cohort=np.ascontiguousarray(coh[:, ::-1, :]),
        switch_penalty=2.0,
        unknown_entry=1.5,
        decode_rate=1e-6,
        grid=grid,
    )
    np.testing.assert_array_equal(cells_f, cells_r)
    np.testing.assert_allclose(ll_f, ll_r, **TOL)


# ---------------------------------------------------------------------------------------------
# B-150 & B-280: Mirror-symmetric dominant segment & non-negative known->unknown clamping
# ---------------------------------------------------------------------------------------------


def test_b150_dominant_segment_selection_is_mirror_symmetric_on_obs_ties():
    # Two equal-length bins (3 observed sites each) where sample 0 makes a 1-homologue switch (0, 0) -> (0, 1):
    # cnt_obs ties (3 == 3), bin_span ties (1 == 1), center distance ties (1 == 1) -> canonical (0, 0) < (0, 1) wins
    # in BOTH forward and chromosome-mirrored orientations!
    founders = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int64)
    g0 = np.array([0.999998, 0.000001, 0.000001], dtype=np.float64)
    g1 = np.array([0.000001, 0.999998, 0.000001], dtype=np.float64)
    gl = np.array([[g0, g0, g0, g1, g1, g1]], dtype=np.float64)
    obs = np.ones((1, 6), dtype=bool)
    iv = np.array([0.0, 0.0, 0.05, 0.0, 0.0], dtype=np.float64)  # 2 bins: [0,3) and [3,6), c1 ~ 13 nats << 3*13.8

    ws_f = prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=B.BIN_RESET, intervals=iv, unknown_copy_mass=0.01)
    ws_r = prepare_workspace(
        np.ascontiguousarray(gl[:, ::-1, :]),
        np.ascontiguousarray(obs[:, ::-1]),
        FixedKModelParameters(),
        bin_reset=B.BIN_RESET,
        intervals=iv[::-1],
        unknown_copy_mass=0.01,
    )
    a_f, _, _, _, rle_f = assign(ws_f, founders, with_ties=True, with_bins=True)
    a_r, _, _, _, rle_r = assign(ws_r, np.ascontiguousarray(founders[:, ::-1]), with_ties=True, with_bins=True)
    assert rle_f.seg_offsets[1] == 2 and rle_r.seg_offsets[1] == 2
    # Both forward and mirror pick canonical smaller state (0, 0)!
    np.testing.assert_array_equal(a_f[0], [0, 0])
    np.testing.assert_array_equal(a_r[0], [0, 0])

    # Bin-span tie-break: segment 0 = 1 bin [0, 1) with 2 obs sites (0, 0), segment 1 = 2 bins [1, 3) with 2 obs sites (0, 1).
    # Equal cnt_obs (2 == 2), larger bin span (2 > 1) picks (0, 1) in both forward and mirrored orientations!
    gl_span = np.array([[g0, g0, g1, g1, g1, g1]], dtype=np.float64)
    obs_span = np.array([[True, True, True, False, True, False]], dtype=bool)
    iv_span = np.array([0.0, 0.05, 0.0, 0.05, 0.0], dtype=np.float64)  # 3 bins: [0,2), [2,4), [4,6)
    ws_sf = prepare_workspace(gl_span, obs_span, FixedKModelParameters(), bin_reset=B.BIN_RESET, intervals=iv_span, unknown_copy_mass=0.01)
    ws_sr = prepare_workspace(
        np.ascontiguousarray(gl_span[:, ::-1, :]),
        np.ascontiguousarray(obs_span[:, ::-1]),
        FixedKModelParameters(),
        bin_reset=B.BIN_RESET,
        intervals=iv_span[::-1],
        unknown_copy_mass=0.01,
    )
    a_sf, _, _, _, rle_sf = assign(ws_sf, founders, with_ties=True, with_bins=True)
    a_sr, _, _, _, rle_sr = assign(ws_sr, np.ascontiguousarray(founders[:, ::-1]), with_ties=True, with_bins=True)
    assert rle_sf.seg_offsets[1] == 2 and rle_sr.seg_offsets[1] == 2
    np.testing.assert_array_equal(a_sf[0], [0, 1])
    np.testing.assert_array_equal(a_sr[0], [0, 1])

    # Center-distance tie-break: 3 segments of equal obs count (2 each) and equal span (1 bin each):
    # bin 0 = (0, 0), bin 1 = (0, 1), bin 2 = (0, 0) -> center bin 1 has cdist=0 < outer cdist=2 -> (0, 1) wins!
    f3 = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int64)
    gl3 = np.array([[g0, g0, g1, g1, g0, g0]], dtype=np.float64)
    iv3 = np.array([0.0, 0.25, 0.0, 0.25, 0.0], dtype=np.float64)  # 3 bins: [0,2), [2,4), [4,6), c1 ~ 7.5 nats
    ws3 = prepare_workspace(gl3, np.ones((1, 6), dtype=bool), FixedKModelParameters(), bin_reset=B.BIN_RESET, intervals=iv3, unknown_copy_mass=1e-4)
    a3, _, _, _, rle3 = assign(ws3, f3, with_ties=True, with_bins=True)
    assert rle3.seg_offsets[1] == 3
    np.testing.assert_array_equal(a3[0], [0, 1])


def _clamped_brute_force_viterbi_fb(emissions, penalties, unknown_entry, k):
    """Independent O(B * S^2) brute-force DP with A37-07 symmetric add_pen/drop_pen (non-negative & reversible)."""
    n_s, n_bins = emissions.shape
    every = B.states(k)
    unk = np.array([(a == k) + (b == k) for a, b in every], dtype=np.int64)
    add_pen = max(float(unknown_entry), 0.0)
    drop_pen = max(-float(unknown_entry), 0.0)
    alpha = np.empty((n_s, n_bins), dtype=np.float64)
    alpha[:, 0] = emissions[:, 0] - (add_pen * unk + drop_pen * (2 - unk))
    trans_list = []
    for e in range(n_bins - 1):
        c1 = float(penalties[e])
        mat = np.empty((n_s, n_s), dtype=np.float64)
        for u, (a0, a1) in enumerate(every):
            for v, (b0, b1) in enumerate(every):
                if a0 == b0 and a1 == b1:
                    dist = 0
                elif a0 == b0 or a0 == b1 or a1 == b0 or a1 == b1:
                    dist = 1
                else:
                    dist = 2
                add_unk = max(0, int(unk[v] - unk[u]))
                drop_unk = max(0, int(unk[u] - unk[v]))
                mat[u, v] = dist * c1 + add_pen * add_unk + drop_pen * drop_unk
        trans_list.append(mat)
    for b in range(1, n_bins):
        alpha[:, b] = (alpha[:, b - 1, None] - trans_list[b - 1]).max(axis=0) + emissions[:, b]
    beta = np.zeros((n_s, n_bins), dtype=np.float64)
    for b in range(n_bins - 2, -1, -1):
        g = beta[:, b + 1] + emissions[:, b + 1]
        beta[:, b] = (g[None, :] - trans_list[b]).max(axis=1)
    return alpha, beta, alpha + beta, float(alpha[:, -1].max())


@pytest.mark.parametrize("k", [1, 2, 6, 12])
@pytest.mark.parametrize("u_entry", [-10.0, -3.0, -0.5, 0.0, 4.0])
def test_b280_viterbi_clamped_transitions_match_oracle_and_prevent_oscillation_arbitrage(k, u_entry):
    rng = np.random.default_rng(2800 + 31 * k + int(round((u_entry + 20.0) * 10)))
    n_bins = 6
    n_s = k * (k + 1) // 2 + k + 1
    emissions = rng.uniform(-10.0, -0.1, size=(n_s, n_bins))
    # Include zero and tiny penalties where c1 + u_entry < 0 when u_entry < 0!
    penalties = np.array([0.0, 0.25, 1.5, 0.0, 6.0], dtype=np.float64)
    first, second = pair_indices(k)

    em_t = np.ascontiguousarray(emissions.T, dtype=np.float64)
    a_t = np.empty((n_bins, n_s), dtype=np.float64)
    b_t = np.empty((n_bins, n_s), dtype=np.float64)
    v_star = _viterbi_12_fb_inplace(
        em_t, first, second, penalties, float(u_entry), int(k), a_t, b_t,
        np.empty(k), np.empty(k), np.empty(n_s), np.empty(k), np.empty(k),
    )
    alpha, beta = a_t.T.copy(), b_t.T.copy()
    marginals = alpha + beta
    ref_a, ref_b, ref_m, ref_v = _clamped_brute_force_viterbi_fb(emissions, penalties, u_entry, k)

    np.testing.assert_allclose(alpha, ref_a, **TOL)
    np.testing.assert_allclose(beta, ref_b, **TOL)
    np.testing.assert_allclose(marginals, ref_m, **TOL)
    np.testing.assert_allclose(v_star, ref_v, **TOL)
    # Exact forward-backward duality at every bin!
    np.testing.assert_allclose(marginals.max(axis=0), np.full(n_bins, v_star), **TOL)
    # Non-negative per-edge transition costs guarantee no path can ever exceed sum_b max_st em[st, b] + max(0, -2*u_entry).
    upper = float(emissions.max(axis=0).sum()) + max(0.0, -2.0 * u_entry)
    assert v_star <= upper + 1e-10


def test_w5_new_kernel_overloads_are_fully_declared():
    watched = {
        "haplotype_reconstruction.science.discovery.residual_births",
        "haplotype_reconstruction.science.discovery.moves",
        "haplotype_reconstruction.science.discovery.fixed_k.assign",
    }
    undeclared = []
    for decl in declarations():
        if decl.module not in watched:
            continue
        declared = set(decl.overloads)
        for sig in decl.dispatcher.signatures:
            if sig not in declared:
                undeclared.append((decl.module, decl.function, sig))
    assert not undeclared, f"Undeclared compiled Numba overloads: {undeclared}"
