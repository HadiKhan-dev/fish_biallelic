"""Regression, parity, and scaling-guard tests for v4.47.0 painting/refit/shared fixes (I47-04).

Covers:
- ACT-11 (A06-R1): inline Binomial & capped 2048 prefix table + math.lgamma fallback in het_gamma_table.
- ACT-54 (A06-L1, L-01): dense-run two-pointer streaming in estimate_component_yields; sorted-slice fallback in
  PaintingCohort.gather for overlapping pieces.
- ACT-55 (A06-L2): bounded single-entry caching & prefix doubling in ReadEmissionBuilder.build_at.
- T2-16..T2-25: apply_bin width slice, SharedEmissions shared max_bytes budget, HiddenObserved sorted non-negative
  guard, format_masses empty-slice shape, hmm_core subnormal scale division, read-only Numba inputs without
  undeclared overloads, states.py cleanup, and docs/docstrings for refit/painting.
- LINEAR-RAM & constant-factor wins: scalar fidelity._chain_kernel sqrt(B) checkpointing, sample_bytes accounting
  (_correction_rows, coherent-run scratch, gamma_site), O(M (N + K^3)) _refit_yield_loss_kernel sufficient stats,
  chunked refit_yield_loss & streaming refit_chromosome yield path, and native-dtype chunked _correlation_curves /
  library_groups.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.painting import (
    calibration,
    emissions,
    fidelity,
    hmm_core,
    read_chain,
    read_decode,
    read_inputs,
    read_operator,
    transitions,
)
from haplotype_reconstruction.science.painting.parameters import (
    PaintingParameters,
    ReadStateParameters,
    SHORT_READ_CARRY_REF_BP,
)
from haplotype_reconstruction.science.refit import refit, run as refit_run, yield_loss as refit_yl
from haplotype_reconstruction.science.refit.parameters import REFIT_TIE_QUANTUM, RefitParameters
from haplotype_reconstruction.science.refit.refit import AcceptancePriors
from haplotype_reconstruction.science.shared import cohort as shared_cohort, reads as shared_reads
from haplotype_reconstruction.science.shared.parameters import RELEASE_LOG_ODDS
from haplotype_reconstruction.science.shared.yield_loss import betabinom_log_pq, ordered_yield_mixed_logs, sample_read_scalars

# Float comparison tolerances well above float64 rounding / reduction-order / lgamma drift and well below
# any scientifically meaningful scale (AGENTS.md §2.6).
RTOL = 1e-9
ATOL = 1e-10


def _freeze(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True)
    out.flags.writeable = False
    return out


# --------------------------------------------------------------------------- ACT-11 (A06-R1)


def test_act11_het_gamma_table_binomial_cap_and_lgamma_parity():
    """Inline Binomial (inv_c == 0), capped 2048 prefix table, and math.lgamma fallback for dp > 2048."""
    log_half = math.log(0.5)

    # 1. Extreme depth (1e7) with inv_c == 0.0 runs in O(1) RAM via inline Binomial and preserves 0/1 swap symmetry.
    counts_bin = np.array(
        [
            [[0, 0], [5, 7], [100, 100], [5_000_000, 5_000_000], [10_000_000, 0], [-1, 5]],
            [[5_000_000, 5_000_000], [7, 5], [10, 20], [20, 10], [0, 0], [3, -2]],
        ],
        dtype=np.float64,
    )
    seen = np.array(
        [
            [True, True, True, True, True, True],
            [False, True, True, True, True, True],
        ],
        dtype=np.bool_,
    )
    override = np.array([False, False, True, False, False, False], dtype=np.bool_)
    apply_g = np.array([True, True], dtype=np.bool_)
    het_q = np.array([0.48, 0.52], dtype=np.float64)

    got = read_operator.het_gamma_table(counts_bin, seen, het_q, 0.0, apply_g, override)
    got_swap = read_operator.het_gamma_table(counts_bin[..., ::-1].copy(), seen, 1.0 - het_q, 0.0, apply_g, override)
    assert_allclose(got, got_swap, rtol=RTOL, atol=ATOL)
    # Exact 1.0 by construction for inactive/zero-depth/override/negative/unseen cells.
    assert got[0, 0] == 1.0 and got[0, 2] == 1.0 and got[0, 5] == 1.0
    assert got[1, 0] == 1.0 and got[1, 4] == 1.0 and got[1, 5] == 1.0
    # Extreme clamped site and balanced huge-depth site (finite, no overflow).
    assert np.all(np.isfinite(got))
    exp_01 = math.exp(12 * log_half - (7 * math.log(0.48) + 5 * math.log1p(-0.48)))
    assert_allclose(got[0, 1], exp_01, rtol=RTOL, atol=ATOL)
    exp_04 = math.exp(max(-700.0, min(700.0, 10_000_000 * log_half - 10_000_000 * math.log1p(-0.48))))
    assert_allclose(got[0, 4], exp_04, rtol=RTOL, atol=ATOL)

    # 2. inv_c > 0 across dp <= 2048 (table) and dp > 2048 (lgamma fallback) matches betabinom_log_pq & prefix.
    rng = np.random.default_rng(44701)
    pairs = [
        (0, 0), (1, 0), (12, 19), (1024, 1024), (1024, 1025), (1500, 1500), (2400, 2600), (5000, 0),
    ]
    cnt = np.array([pairs, pairs[::-1]], dtype=np.float64)
    seen2 = np.ones((2, len(pairs)), dtype=np.bool_)
    qs = np.array([0.45, 0.60], dtype=np.float64)
    for inv_c in (1e-13, 0.002, 0.05, 0.35):
        out = read_operator.het_gamma_table(cnt, seen2, qs, inv_c, np.array([True, True]))
        assert np.all(np.isfinite(out))
        for s in range(2):
            q = float(qs[s])
            pref_s = read_operator._beta_binomial_log_prefix(q, inv_c, 2048)
            for t, (r_i, a_i) in enumerate(cnt[s].astype(int)):
                dp = r_i + a_i
                if dp == 0:
                    assert out[s, t] == 1.0
                    continue
                if dp <= 2048:
                    log_bb_ref = pref_s[0, a_i] + pref_s[1, r_i] - pref_s[2, dp]
                else:
                    conc = (1.0 / inv_c) if inv_c > 1e-12 else 0.0
                    bb_d = (math.lgamma(conc) - math.lgamma(dp + conc)) if inv_c > 1e-12 else 0.0
                    log_bb_ref = betabinom_log_pq.py_func(a_i, r_i, q, 1.0 - q, inv_c, conc, bb_d)
                log_g = max(-700.0, min(700.0, dp * log_half - log_bb_ref))
                assert_allclose(out[s, t], math.exp(log_g), rtol=RTOL, atol=ATOL)

    # 3. Direct parity against exact uncapped _beta_binomial_log_prefix at dp = 2049..4000 and huge dp = 1e7.
    inv_test = 0.05
    pref_exact = read_operator._beta_binomial_log_prefix(0.47, inv_test, 4000)
    pts = [(int(r), int(4000 - r)) for r in rng.integers(1800, 2200, size=6)] + [(1024, 1025)]
    cnt_p = np.array([pts], dtype=np.float64)
    out_p = read_operator.het_gamma_table(cnt_p, np.ones((1, len(pts)), dtype=bool), np.array([0.47]), inv_test, np.array([True]))
    for t, (r_i, a_i) in enumerate(pts):
        dp = r_i + a_i
        log_bb = pref_exact[0, a_i] + pref_exact[1, r_i] - pref_exact[2, dp]
        assert_allclose(out_p[0, t], math.exp(max(-700.0, min(700.0, dp * log_half - log_bb))), rtol=RTOL, atol=ATOL)

    huge = np.array([[[5_000_000, 5_000_000], [10_000_000, 0]]], dtype=np.float64)
    out_huge = read_operator.het_gamma_table(huge, np.ones((1, 2), dtype=bool), np.array([0.47]), 0.05, np.array([True]))
    assert np.all(np.isfinite(out_huge))
    # Extreme huge inv_c where 1/inv_c underflows to 0 does not produce NaN.
    out_ext = read_operator.het_gamma_table(
        np.array([[[3000, 0], [0, 3000], [1500, 1500]]], dtype=np.float64),
        np.ones((1, 3), dtype=bool),
        np.array([0.5]),
        1e308,
        np.array([True]),
    )
    assert np.all(np.isfinite(out_ext))


# --------------------------------------------------------------------------- ACT-54 (A06-L1, L-01)


class _CountingLazyCounts:
    """Minimal PairArray-like wrapper recording total sites gathered and max single-call width."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.int32)
        self.shape = self._arr.shape
        self.total_sites = 0
        self.max_width = 0

    def gather(self, rows, cols) -> np.ndarray:
        c = np.asarray(cols, dtype=np.int64)
        self.total_sites += int(c.size)
        if c.size > self.max_width:
            self.max_width = int(c.size)
        return self._arr[rows, c].copy()


@pytest.mark.parametrize("mode", ["colocated", "mixed_dense_sparse", "wide_window"])
def test_act54_estimate_component_yields_dense_streaming_parity(monkeypatch, mode):
    """Dense-run two-pointer streaming matches unchunked estimate_component_yields with linear site reads."""
    rng = np.random.default_rng(44702 if mode == "colocated" else (44703 if mode == "mixed_dense_sparse" else 44704))
    n_samples, m, K = 10, 120, 3
    counts = rng.poisson(6, size=(n_samples, m, 2)).astype(np.int32)
    # Depress founder 0 carriers across sites 20..80 to trigger active F-test calls.
    x0 = np.zeros((n_samples, 1), dtype=np.int64)
    x1 = np.array([[0], [0], [1], [1], [1], [2], [2], [2], [0], [1]], dtype=np.int64)
    x0[:, 0] = [0, 1, 1, 2, 2, 2, 0, 1, 2, 2]
    dep_mask = (x0[:, 0] == 0) | (x1[:, 0] == 0)
    counts[dep_mask, 20:80, :] = (counts[dep_mask, 20:80, :] // 4).astype(np.int32)
    depth = counts.sum(axis=2, dtype=np.int32)
    site_idx = np.arange(m, dtype=np.int64)
    excluded = np.zeros(n_samples, dtype=np.bool_)
    mu, site_dp, denom = refit_yl.contig_depth_profile(counts, excluded)

    if mode == "colocated":
        positions = np.full(m, 5000, dtype=np.int64)
        windows = (150, 1000)
    elif mode == "mixed_dense_sparse":
        positions = np.concatenate([
            np.arange(0, 30, dtype=np.int64) * 5000,
            np.full(60, 200_000, dtype=np.int64),
            200_000 + np.arange(1, 31, dtype=np.int64) * 5000,
        ])
        windows = (0, 150, 1000)
    else:
        positions = np.arange(m, dtype=np.int64) * 10
        windows = (100, 100_000)
    bin_edges = np.array([int(positions[0]), int(positions[-1]) + 1], dtype=np.int64)

    ref = refit_yl.estimate_component_yields(
        counts, site_idx, positions, x0, x1, bin_edges, excluded, K, mu, site_dp, denom, windows_bp=windows,
    )

    # Force chunk_sites = 4 (sub_sites = 2) so dense halo h1 - h0 >> 2 * chunk_sites triggers streaming.
    target = n_samples * 16 * 4
    monkeypatch.setattr(refit_yl, "_YIELD_CHUNK_TARGET_BYTES", target)
    lazy = _CountingLazyCounts(counts)
    got_lazy = refit_yl.estimate_component_yields(
        lazy, site_idx, positions, x0, x1, bin_edges, excluded, K, mu, site_dp, denom, windows_bp=windows,
    )
    got_depth = refit_yl.estimate_component_yields(
        counts, site_idx, positions, x0, x1, bin_edges, excluded, K, mu, site_dp, denom,
        windows_bp=windows, depth=depth,
    )
    for got in (got_lazy, got_depth):
        assert_array_equal(got.active_sites, ref.active_sites)
        assert_array_equal(got.gain_sites, ref.gain_sites)
        assert_allclose(got.rho_loss, ref.rho_loss, rtol=RTOL, atol=ATOL)
        assert_allclose(got.gain_rho, ref.gain_rho, rtol=RTOL, atol=ATOL)
        assert_allclose(got.pval, ref.pval, rtol=RTOL, atol=ATOL)
        assert_allclose(got.phi, ref.phi, rtol=RTOL, atol=ATOL)
        assert_allclose(got.f_stat, ref.f_stat, rtol=RTOL, atol=ATOL)

    # Strictly linear read count (quadratic legacy path would gather ~m^2 / 4 = 3600 sites on colocated/wide).
    assert lazy.total_sites <= 6 * len(windows) * m
    if mode in ("colocated", "wide_window"):
        assert lazy.max_width <= 8


def test_act54_painting_cohort_gather_overlapping_sorted_slice():
    """Overlapping PaintingCohort.gather sorted-slice path matches direct precedence on sorted/unsorted/dup cols."""
    rng = np.random.default_rng(44705)
    n_samples, n_sites = 5, 40
    evidence = rng.dirichlet([1.0, 1.0, 1.0], size=(n_samples, n_sites))[:, :, :2].copy()

    def _make_piece(sites_list):
        s = np.asarray(sites_list, dtype=np.int64)
        own = rng.dirichlet([1.0, 1.0, 1.0], size=(n_samples, len(s)))[:, :, :2].copy()
        return shared_cohort.GenotypePredictions(s, own, own.sum(axis=0, dtype=np.float64))

    pieces = (
        _make_piece([2, 3, 5, 6, 8, 10]),
        _make_piece([5, 6, 7, 12, 15, 20]),
        _make_piece([18, 20, 21, 25, 30]),
        _make_piece([0, 2, 3, 5, 6, 7, 8]),  # overlaps piece 0 and 1; tests full-cover early return & override
    )
    pc = shared_cohort.PaintingCohort(evidence, pieces)
    assert not pc._disjoint

    def _brute(samples, raw_cols):
        cols = shared_cohort._column_indices(raw_cols, n_sites)
        if len(cols) == 0:
            return np.asarray(shared_cohort.gather_laws(evidence, cols, samples), dtype=np.float64)
        res = None
        for i, piece in enumerate(pieces):
            idx = np.searchsorted(piece.sites, cols)
            found = idx < len(piece.sites)
            found[found] = piece.sites[idx[found]] == cols[found]
            if not np.any(found):
                continue
            pred = shared_cohort._leave_one_out_rows(piece.own, piece.sums, samples, idx[found])
            if i == len(pieces) - 1 and np.all(found):
                return np.asarray(pred, dtype=np.float64)
            if res is None:
                res = np.array(shared_cohort.gather_laws(evidence, cols, samples), dtype=np.float64, copy=True)
            res[:, found] = pred
        return np.asarray(shared_cohort.gather_laws(evidence, cols, samples), dtype=np.float64) if res is None else res

    queries = [
        np.array([], dtype=np.int64),
        np.array([2, 3, 5], dtype=np.int64),  # covered by piece 0 and overridden by piece 3 (last-piece-wins, BH01-01)
        np.array([5, 2, 5, 3], dtype=np.int64),  # unsorted + duplicates, overridden by piece 3
        np.array([30, 1, 5, 20, 6, 5, 39, 0], dtype=np.int64),  # unsorted + duplicates + uncovered + overlaps
        np.array([0, 5, 6, 7, 8, 12, 20, 25], dtype=np.int64),  # sorted with overlaps
        np.array([-10, -20, -35], dtype=np.int64),  # negative indices
        slice(4, 22),
    ]
    for samples in (slice(None), slice(1, 4), np.array([4, 0, 2], dtype=np.int64)):
        for q in queries:
            got = pc.gather(samples, q)
            ref = _brute(samples, q)
            assert got.shape == ref.shape
            assert_allclose(got, ref, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- ACT-55 (A06-L2)


@pytest.mark.parametrize("foreign_share", [0.0, 0.15])
def test_act55_build_at_cache_and_prefix_doubling(monkeypatch, foreign_share):
    """Repeated per-bin build_at reuses bounded cache (1 build for own; O(log B) prefix doublings for foreign)."""
    rng = np.random.default_rng(44706)
    n_samples, n_sites, n_bins = 4, 32, 8
    counts = rng.integers(0, 4, size=(n_samples, n_sites, 2), dtype=np.int32)
    positions = np.arange(n_sites, dtype=np.int64) * 150
    params = ReadStateParameters()
    surv = shared_reads.no_survival(params)
    gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3))
    gl /= gl.sum(axis=2, keepdims=True)
    obs = np.ones((n_samples, n_sites), dtype=np.bool_)
    cohort = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float64)
    alt = _freeze(np.array([[0.0, 1.0] * (n_sites // 2), [1.0, 0.0] * (n_sites // 2)], dtype=np.float64))
    bg = _freeze(np.full(n_sites, 0.5, dtype=np.float64))
    sites = _freeze(np.arange(n_sites, dtype=np.int64))
    starts = _freeze(np.arange(0, n_sites, 4, dtype=np.int64))
    stops = _freeze(starts + 4)
    w_idx = _freeze(np.arange(n_bins, dtype=np.int64))
    cfg = PaintingParameters()

    base_calls = [0]

    def dummy_base(lik, ob, st, sm, ap, bf, b0, b1, c, **kw):
        base_calls[0] += 1
        ns = sm.stop - sm.start
        nl = ap.shape[0] + 1
        return (
            np.arange(ns * nl * nl * len(b0), dtype=np.float64).reshape(ns, nl * nl, len(b0)) * 0.01,
            np.ones((ns, len(st)), dtype=np.bool_),
            np.ones((ns, len(st)), dtype=np.bool_),
        )

    builder = read_inputs.ReadEmissionBuilder(
        dummy_base, counts, positions, surv, np.full(n_samples, 0.01),
        np.full(n_samples, 2.5), cohort, 1, params, foreign_read_share=foreign_share,
    )
    r_corr = 0.25
    full, full_flags, full_inf = builder(
        gl, obs, sites, slice(0, 3), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=r_corr, window_index=w_idx,
    )

    own_calls = []
    real_own = builder.own_blocks

    def spy_own(*a, **kw):
        own_calls.append(len(a[6]))  # len(starts)
        return real_own(*a, **kw)

    monkeypatch.setattr(builder, "own_blocks", spy_own)
    base_calls[0] = 0

    for b in range(n_bins):
        em_b, fl_b, inf_b = builder.build_at(
            gl, obs, sites, slice(0, 3), alt, bg, starts, stops, cfg,
            robustness_epsilon=0.01, site_correlation=r_corr, bins=[b], window_index=w_idx,
        )
        assert_allclose(em_b.raw, full.raw[:, :, [b]], rtol=RTOL, atol=ATOL)
        assert_allclose(em_b.read, full.read[:, :, [b]], rtol=RTOL, atol=ATOL)
        assert_allclose(em_b.read_log, full.read_log[:, :, [b]], rtol=RTOL, atol=ATOL)
        assert_array_equal(fl_b, full_flags)
        assert_array_equal(inf_b, full_inf)

    assert base_calls[0] == 1
    if foreign_share == 0.0:
        assert own_calls == [n_bins]
    else:
        assert own_calls == [1, 2, 4, 8]

    # Empty bins, bounds error, and cache_bytes=0 bypass.
    em_empty, _, _ = builder.build_at(
        gl, obs, sites, slice(0, 3), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=r_corr, bins=[], window_index=w_idx,
    )
    assert em_empty.read.shape[2] == 0
    with pytest.raises(IndexError):
        builder.build_at(
            gl, obs, sites, slice(0, 3), alt, bg, starts, stops, cfg,
            robustness_epsilon=0.01, site_correlation=r_corr, bins=[n_bins], window_index=w_idx,
        )

    # Writable alt mutation invalidates cache cleanly.
    alt_w = np.array(alt, copy=True)
    builder.build_at(
        gl, obs, sites, slice(0, 3), alt_w, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=r_corr, bins=[0], window_index=w_idx,
    )
    n_before = len(own_calls)
    alt_w[0, 0] = 1.0 - alt_w[0, 0]
    em_mut, _, _ = builder.build_at(
        gl, obs, sites, slice(0, 3), alt_w, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=r_corr, bins=[0], window_index=w_idx,
    )
    assert len(own_calls) == n_before + 1
    assert np.all(np.isfinite(em_mut.read))

    # Setting foreign_read_share clears cache.
    builder.foreign_read_share = 0.0
    assert builder._last_build_at is None

    # cache_bytes=0 never stores an entry.
    builder0 = read_inputs.ReadEmissionBuilder(
        dummy_base, counts, positions, surv, np.full(n_samples, 0.01),
        np.full(n_samples, 2.5), cohort, 1, params, cache_bytes=0, foreign_read_share=foreign_share,
    )
    builder0.build_at(
        gl, obs, sites, slice(0, 2), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=0.0, bins=[1], window_index=w_idx,
    )
    assert builder0._last_build_at is None


# --------------------------------------------------------------------------- T2-17..T2-25


@pytest.mark.parametrize("backward", [False, True])
def test_t2_17_apply_bin_swap_wider_work(backward):
    """apply_bin with swap=True and work.shape[1] > len(v) must not read stale trailing work columns."""
    rng = np.random.default_rng(44707)
    mat_big = np.full((1, 1, 1, 5, 5), 2.0, dtype=np.float32)
    mat_exact = np.ascontiguousarray(mat_big[:, :, :, :3, :3])
    mat_exact[0, 0, 0] = rng.uniform(0.1, 3.0, size=(3, 3)).astype(np.float32)
    mat_big[0, 0, 0, :3, :3] = mat_exact[0, 0, 0]
    v = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    perm = np.array([0, 2, 1], dtype=np.int64)

    out_ref = np.zeros(3, dtype=np.float64)
    work_ref = np.zeros((4, 3), dtype=np.float64)
    hmm_core.apply_bin(mat_exact, 0, 0, 0, True, perm, v, out_ref, work_ref, backward)

    out_big = np.zeros(3, dtype=np.float64)
    work_big = np.full((4, 5), 100.0, dtype=np.float64)
    hmm_core.apply_bin(mat_big, 0, 0, 0, True, perm, v, out_big, work_big, backward)
    assert_allclose(out_big, out_ref, rtol=RTOL, atol=ATOL)

    # Also ensure matrix.shape[-1] == len(v) < work.shape[1] stays in-bounds.
    out_fit = np.zeros(3, dtype=np.float64)
    hmm_core.apply_bin(mat_exact, 0, 0, 0, True, perm, v, out_fit, np.full((4, 5), 99.0), backward)
    assert_allclose(out_fit, out_ref, rtol=RTOL, atol=ATOL)


def test_t2_18_shared_emissions_shared_max_bytes_budget():
    """SharedEmissions shares one max_bytes budget across kept and _ro_digest."""
    cfg = SimpleNamespace(emission_log_floor=1e-12)
    n_s, n_p, n_b, n_l = 1, 1, 1, 1  # sums=8, flags=1, informative=1, extra=8 -> entry_bytes=18

    def _builder(*a, **kw):
        return (
            np.ones((n_s, n_p, n_b), dtype=np.float64),
            np.ones((n_s, n_l), dtype=np.bool_),
            np.ones((n_s, n_l), dtype=np.bool_),
        )

    alt = _freeze(np.zeros((1, n_l), dtype=np.float64))  # 8 B
    bg = _freeze(np.full(n_l, 0.5, dtype=np.float64))     # 8 B
    sites = _freeze(np.arange(n_l, dtype=np.int64))       # 8 B
    starts = _freeze(np.array([0], dtype=np.int64))       # 8 B
    stops = _freeze(np.array([1], dtype=np.int64))        # 8 B
    widx = _freeze(np.array([0], dtype=np.int64))         # 8 B

    max_b = 34  # fits entry_bytes=18 plus at most 16 B (2 x 8 B) in _ro_digest
    se = emissions.SharedEmissions(_builder, max_bytes=max_b)
    se(None, None, sites, slice(0, 1), alt, bg, starts, stops, cfg, robustness_epsilon=0.0, site_correlation=0.0, window_index=widx)
    kept_bytes = sum(sum(x.nbytes for x in v) for v in se.kept.values())
    assert kept_bytes == 18 and se.remaining == 16
    assert se._ro_digest_bytes == sum(a.nbytes for a, _ in se._ro_digest.values())
    assert kept_bytes + se._ro_digest_bytes <= max_b

    # Further _digest calls stay capped at remaining (16 B), not max_bytes (34 B).
    a24 = _freeze(np.zeros(3, dtype=np.float64))
    se._digest("big", a24)
    assert "big" not in se._ro_digest and kept_bytes + se._ro_digest_bytes <= max_b

    # When entry_bytes > max_bytes and kept is empty, _ro_digest is cleared instead of retaining inputs.
    se_small = emissions.SharedEmissions(_builder, max_bytes=16)
    se_small(None, None, sites, slice(0, 1), alt, bg, starts, stops, cfg, robustness_epsilon=0.0, site_correlation=0.0, window_index=widx)
    assert len(se_small.kept) == 0 and se_small._ro_digest_bytes == 0 and len(se_small._ro_digest) == 0

    # When max_bytes == 0, neither kept nor _ro_digest stores anything (even 0-byte arrays).
    se_zero = emissions.SharedEmissions(_builder, max_bytes=0)
    se_zero(None, None, sites, slice(0, 1), alt, bg, starts, stops, cfg, robustness_epsilon=0.0, site_correlation=0.0, window_index=widx)
    assert len(se_zero.kept) == 0 and len(se_zero._ro_digest) == 0 and se_zero._ro_digest_bytes == 0


def test_t2_19_hidden_observed_sorted_nonnegative_guard():
    """HiddenObserved auto-sorts unsorted integer indices and rejects negative / malformed indices."""
    src = np.ones((3, 10), dtype=np.bool_)
    ho_unsorted = calibration.HiddenObserved(src, np.array([7, 1, 4], dtype=np.int64))
    ho_sorted = calibration.HiddenObserved(src, np.array([1, 4, 7], dtype=np.int64))
    mask = np.zeros(10, dtype=np.bool_)
    mask[[1, 4, 7]] = True
    ho_bool = calibration.HiddenObserved(src, mask)
    for cols in (slice(None), np.array([0, 1, 2, 4, 7, 9], dtype=np.int64), np.array([9, 4, 1], dtype=np.int64)):
        assert_array_equal(ho_unsorted.gather(slice(None), cols), ho_sorted.gather(slice(None), cols))
        assert_array_equal(ho_unsorted.gather(slice(None), cols), ho_bool.gather(slice(None), cols))
    assert_array_equal(ho_unsorted.hidden, np.array([1, 4, 7], dtype=np.int64))

    with pytest.raises(ValueError, match="non-negative"):
        calibration.HiddenObserved(src, np.array([2, -1], dtype=np.int64))
    with pytest.raises(ValueError, match="1D"):
        calibration.HiddenObserved(src, np.array([[1, 2]], dtype=np.int64))
    with pytest.raises(ValueError, match="integer"):
        calibration.HiddenObserved(src, np.array([1.0, 2.0], dtype=np.float64))
    assert_array_equal(calibration.HiddenObserved(src, np.array([], dtype=np.int64)).gather(slice(None), slice(0, 4)), src[:, :4])


def test_t2_21_format_masses_empty_slice_preserves_n_samples():
    """format_masses returns (n_samples, 0, n_bins) when n_slices == 0 and slice_major=False."""
    assert hmm_core.format_masses(np.zeros((0, 5, 4, 10)), slice_major=False).shape == (5, 0, 10)
    assert hmm_core.format_masses(np.zeros((0, 0, 4, 10)), slice_major=False).shape == (0, 0, 10)
    assert hmm_core.format_masses(np.zeros((0, 5, 4, 10)), slice_major=True).shape == (0, 5, 4, 10)


def test_t2_24_hmm_core_subnormal_scale_no_nan():
    """Subnormal scale (1e-320) divides directly instead of multiplying by inf to produce NaN."""
    em = np.array([[[-900.0], [0.0], [-900.0], [-900.0]]], dtype=np.float64)
    src = np.array([[1.0], [1e-320], [0.0], [0.0]], dtype=np.float64)
    dst = np.zeros_like(src)
    gate = np.empty((0, 0), dtype=np.float64)
    em_label = np.array([0, 1], dtype=np.int64)
    em_bin = np.empty(0, dtype=np.float64)
    with np.errstate(over="ignore"):
        term = hmm_core._scalar_emit_scale.py_func(em, False, em_label, em_bin, 0, 0, 2, 2, src, gate, False, dst, False, True)
    assert math.isfinite(term)
    assert np.all(np.isfinite(dst))
    assert_allclose(dst[:, 0], [0.0, 1.0, 0.0, 0.0], rtol=RTOL, atol=ATOL)

    # Full forward-backward with extreme subnormal-inducing emissions produces zero NaN.
    capable = np.array([1, 0], dtype=np.int64)
    tracks = fidelity.track_states(capable)
    dest = np.array([0.8, 0.2], dtype=np.float64)
    tr = transitions.track_transition(np.array([1e-300, 1e-300, 1e-300]), dest)
    fid = fidelity.fidelity_table(np.array([100.0, 100.0, 100.0]), 0.01, 1e-6)
    em_c = np.full((1, 4, 4), -730.0, dtype=np.float64)
    em_c[0, 0, 0] = 0.0
    em_c[0, 1, 1] = 0.0
    em_c[0, 2, 2] = 0.0
    em_c[0, 3, 3] = 0.0
    outs = fidelity.chain_statistics(
        em_c, tracks, capable, tr, fid, 0.01, np.array([True]), dest,
        want_masses=True, label_masses=True, emission_masses=True, bin_likelihood=True, stays=True,
    )
    for arr in outs:
        assert not np.any(np.isnan(arr))


def test_t2_25_readonly_inputs_no_undeclared_overloads():
    """Read-only C-contiguous inputs work across refit, fidelity, and read_decode with zero undeclared overloads."""
    rng = np.random.default_rng(44708)
    # 1. refit.start_gain_histogram & refit.refit_alleles (including mixed ro/w likelihoods/observed).
    K, N, L = 3, 4, 5
    calls = np.zeros((K, L), dtype=np.int8)
    first = np.array([[0, 0, 1, 2, 0]] * N, dtype=np.int16)
    second = np.array([[1, 2, 2, 0, 1]] * N, dtype=np.int16)
    lik = rng.uniform(0.05, 1.0, size=(N, L, 3))
    obs = np.ones((N, L), dtype=np.bool_)
    ev = np.arange(L, dtype=np.int64)
    thr = np.array([np.inf, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    calt = np.full(L, 0.5, dtype=np.float64)

    h_w = refit.start_gain_histogram(calls, first, second, lik, obs, ev)
    r_w = refit.refit_alleles(calls, first, second, lik, obs, ev, thresholds=thr, cohort_alt=calt, coordinate_sweeps=2, min_supporters=2)
    for lik_in, obs_in in ((_freeze(lik), _freeze(obs)), (_freeze(lik), obs), (lik, _freeze(obs))):
        h_r = refit.start_gain_histogram(_freeze(calls), _freeze(first), _freeze(second), lik_in, obs_in, _freeze(ev))
        r_r = refit.refit_alleles(
            _freeze(calls), _freeze(first), _freeze(second), lik_in, obs_in, _freeze(ev),
            thresholds=_freeze(thr), cohort_alt=_freeze(calt), coordinate_sweeps=2, min_supporters=2,
        )
        assert_array_equal(h_r, h_w)
        assert_array_equal(r_r[0], r_w[0])

    # 2. fidelity & read_decode.
    capable = np.array([1, 1, 0], dtype=np.int64)
    tracks = fidelity.track_states(capable)
    dest = np.array([0.45, 0.45, 0.10], dtype=np.float64)
    B, n_s = 5, 2
    em = rng.normal(0.0, 0.5, size=(n_s, 9, B))
    tr = transitions.track_transition(np.full(B - 1, 0.05), dest)
    fid = fidelity.fidelity_table(np.full(B - 1, 1000.0), 0.05, 1e-5)
    elig = np.ones(n_s, dtype=np.bool_)
    model = fidelity.ChainModel(
        rate=1.0, share=0.05, error_rate=1e-5, site_correlation=0.0, destination=dest,
        transition=tr, fidelity=fid, trajectory=(),
    )

    cs_w = fidelity.chain_statistics(em, tracks, capable, tr, fid, 0.05, elig, dest, want_masses=True)
    cs_r = fidelity.chain_statistics(_freeze(em), tracks, _freeze(capable), _freeze(tr), _freeze(fid), 0.05, _freeze(elig), dest, want_masses=True)
    assert_allclose(cs_r[9], cs_w[9], rtol=RTOL, atol=ATOL)
    assert_array_equal(
        fidelity.viterbi_track_states(_freeze(em), tracks, _freeze(capable), _freeze(tr), _freeze(fid), 0.05, dest),
        fidelity.viterbi_track_states(em, tracks, capable, tr, fid, 0.05, dest),
    )
    for rev in (False, True):
        assert_array_equal(
            fidelity.label_paths(_freeze(em), model, _freeze(capable), reverse=rev),
            fidelity.label_paths(em, model, capable, reverse=rev),
        )

    U, W = 6, 3
    r_mat = np.broadcast_to(np.eye(W, dtype=np.float32), (n_s, U, B, W, W)).copy()
    r_log = np.zeros((n_s, U, B), dtype=np.float64)
    init = np.full((n_s, W), 1.0 / W, dtype=np.float64)
    byp = np.zeros(n_s, dtype=np.bool_)
    re_w = read_decode.ReadEmissions(em, r_mat, r_log, init, 0, bypass=byp)
    re_r = read_decode.ReadEmissions(_freeze(em), _freeze(r_mat), _freeze(r_log), _freeze(init), 0, bypass=_freeze(byp))
    rcs_w = read_decode.chain_statistics(re_w, tracks, capable, tr, fid, 0.05, elig, dest, want_masses=True)
    rcs_r = read_decode.chain_statistics(re_r, tracks, _freeze(capable), _freeze(tr), _freeze(fid), 0.05, _freeze(elig), dest, want_masses=True)
    assert_allclose(rcs_r[9], rcs_w[9], rtol=RTOL, atol=ATOL)
    for rev in (False, True):
        assert_array_equal(
            read_decode.label_paths(re_r, model, _freeze(capable), reverse=rev),
            read_decode.label_paths(re_w, model, capable, reverse=rev),
        )

    for mod_name, mod, names in (
        ("haplotype_reconstruction.science.refit.refit", refit, ("_start_gains", "_refit_kernel")),
        ("haplotype_reconstruction.science.painting.fidelity", fidelity, ("_viterbi_kernel", "_chain_kernel")),
        ("haplotype_reconstruction.science.painting.read_chain", read_chain, ("_read_chain_kernel", "_read_viterbi_kernel")),
    ):
        decl = {d.function: set(d.overloads) for d in declarations() if d.module == mod_name}
        for name in names:
            extra = set(getattr(mod, name).signatures) - decl[name]
            assert not extra, f"Undeclared overloads on {mod_name}.{name}: {extra}"


# --------------------------------------------------------------------------- LINEAR-RAM & constant-factor wins


@pytest.mark.parametrize("n_bins", [1, 2, 3, 7, 13])
@pytest.mark.parametrize("symmetric", [True, False])
def test_linear_ram_fidelity_chain_checkpoint_parity(n_bins, symmetric):
    """Scalar fidelity.chain_statistics with sqrt(B) checkpointing matches stride=1 across all outputs."""
    rng = np.random.default_rng(44709 + n_bins + (100 if symmetric else 0))
    capable = np.array([1, 1, 0], dtype=np.int64)
    tracks = fidelity.track_states(capable)
    dest = np.array([0.45, 0.45, 0.10], dtype=np.float64)
    em = rng.normal(0.0, 0.8, size=(2, 9, n_bins))
    if symmetric:
        em = 0.5 * (em + em.reshape(2, 3, 3, n_bins).transpose(0, 2, 1, 3).reshape(2, 9, n_bins))
    tr = transitions.track_transition(np.full(max(0, n_bins - 1), 0.08), dest)
    fid = fidelity.fidelity_table(np.full(max(0, n_bins - 1), 2000.0), 0.04, 2e-5)
    elig = np.array([True, False], dtype=np.bool_)

    ref = fidelity.chain_statistics(
        em, tracks, capable, tr, fid, 0.04, elig, dest,
        want_masses=True, label_masses=True, emission_masses=True, bin_likelihood=True, stays=True,
        need_stats=True, checkpoint_stride=1,
    )
    for stride in (2, 3, 4, 100):
        got = fidelity.chain_statistics(
            em, tracks, capable, tr, fid, 0.04, elig, dest,
            want_masses=True, label_masses=True, emission_masses=True, bin_likelihood=True, stays=True,
            need_stats=True, checkpoint_stride=stride,
        )
        for a, b in zip(got, ref, strict=True):
            assert a.shape == b.shape
            assert_allclose(a, b, rtol=RTOL, atol=ATOL)

    # Large B enables checkpointing; small B stays direct.
    assert fidelity.chain_checkpoint_stride(4000, 61 * 61) > 1
    assert fidelity.chain_checkpoint_stride(4000, 61 * 61) <= 100
    assert fidelity.chain_checkpoint_stride(100, 4) == 1


def test_linear_ram_sample_bytes_accounting():
    """sample_bytes covers _correction_rows, coherent-run scratch, and gamma_site."""
    params = ReadStateParameters()
    surv_short = shared_reads.no_survival(params)
    surv_long = replace(surv_short, carry_bp=SHORT_READ_CARRY_REF_BP * 10.0)
    n_s, n_l, n_b, n_lab = 4, 100, 2000, 31
    counts = np.zeros((n_s, n_l, 2), dtype=np.int32)
    pos = np.arange(n_l, dtype=np.int64) * 100
    cohort = np.full((n_s, n_l, 2), 0.25)
    sites = np.arange(n_l, dtype=np.int64)

    b_own = read_inputs.ReadEmissionBuilder(
        lambda *a, **kw: None, counts, pos, surv_short, np.full(n_s, 0.01),
        np.full(n_s, 3.0), cohort, 1, params, foreign_read_share=0.0,
    )
    pairs = n_lab * (n_lab + 1) // 2
    width = 5
    actual_corr = 16 * pairs * n_b * (width + 1) + 16 * n_b * width
    sb_own = b_own.sample_bytes(sites, n_lab, n_b, 0, search=False)
    assert sb_own > actual_corr + b_own.matrix_bytes(n_lab, n_b)

    # Long-read carry adds 8 * len(sites) for gamma_site.
    b_long = read_inputs.ReadEmissionBuilder(
        lambda *a, **kw: None, counts, pos, surv_long, np.full(n_s, 0.01),
        np.full(n_s, 3.0), cohort, 1, params, foreign_read_share=0.0,
    )
    assert b_long.sample_bytes(sites, n_lab, n_b, 0, search=False) - sb_own == 8 * n_l

    # Foreign coherent chain accounts for run_chain/for/fa/fv/ff scratch (752 B/run at C=5, W=6).
    n_l_coh = 5000
    sites_coh = np.arange(n_l_coh, dtype=np.int64)
    b_for = read_inputs.ReadEmissionBuilder(
        lambda *a, **kw: None, np.zeros((n_s, n_l_coh, 2), dtype=np.int32),
        np.arange(n_l_coh, dtype=np.int64) * 10, surv_short, np.full(n_s, 0.01),
        np.full(n_s, 3.0), np.full((n_s, n_l_coh, 2), 0.25), 1, params, foreign_read_share=0.1,
    )
    sb_for = b_for.sample_bytes(sites_coh, 2, 10, 0, search=False)
    max_runs = min(n_l_coh, (n_l_coh + 10) // 2)
    assert sb_for >= max_runs * 752


def _naive_refit_yield_loss_kernel(
    refit_base, lab0, lab1, pair_mass, mf, ms, observed, counts, laws, rho,
    error, het, inverse, eps, misread, release_log_odds, min_supporters, loss_threshold,
):
    """Direct O(M K^3 N) pure-Python reference for _refit_yield_loss_kernel."""
    K, M = refit_base.shape
    N = lab0.shape[0]
    out = np.empty((K, M), dtype=np.int8)
    err_f, log_e, log_1me, b_alt, b_ref = sample_read_scalars(error, het)
    use_bb = inverse > 1e-12
    conc = 1.0 / inverse if use_bb else 0.0
    lgc = math.lgamma(conc) if use_bb else 0.0
    for j in range(M):
        cur = refit_base[:, j].copy()
        dep = rho[:, j] < loss_threshold
        if not np.any(dep):
            out[:, j] = cur
            continue
        lg = np.zeros((N, 4), dtype=np.float64)
        has_car = np.zeros(K, dtype=bool)
        for n in range(N):
            if not observed[n, j]:
                continue
            a, c = int(lab0[n, j]), int(lab1[n, j])
            if a < 0 or a >= K or c < 0 or c >= K or not (dep[a] or dep[c]):
                continue
            if dep[a]:
                has_car[a] = True
            if dep[c]:
                has_car[c] = True
            r_i, a_i = int(counts[n, j, 0]), int(counts[n, j, 1])
            dp = r_i + a_i
            l00 = a_i * log_e[n] + r_i * log_1me[n]
            l11 = r_i * log_e[n] + a_i * log_1me[n]
            bbd = (lgc - math.lgamma(dp + conc)) if (use_bb and dp > 0) else 0.0
            lg[n] = ordered_yield_mixed_logs.py_func(
                r_i, a_i, float(err_f[n]), float(b_alt[n]), float(b_ref[n]), inverse, conc, l00, l11, bbd,
                float(rho[a, j]), float(rho[c, j]), 0.0, 0.0, float(laws[n, j, 0]), float(laws[n, j, 1]),
                eps, misread, float(pair_mass[n, j]),
            )
        active = dep & has_car
        n_act = int(active.sum())
        if n_act == 0:
            out[:, j] = cur
            continue

        def _ev(r):
            e1 = s0 = s1 = 0.0
            n_sc = 0
            for n in range(N):
                if not observed[n, j]:
                    continue
                a, c = int(lab0[n, j]), int(lab1[n, j])
                if a < 0 or a >= K or c < 0 or c >= K:
                    continue
                if a == r and c == r:
                    d, w = lg[n, 3] - lg[n, 0], mf[n, j]
                elif a == r:
                    if cur[c] < 0:
                        continue
                    d = (lg[n, 3] - lg[n, 1]) if cur[c] == 1 else (lg[n, 2] - lg[n, 0])
                    w = mf[n, j]
                elif c == r:
                    if cur[a] < 0:
                        continue
                    d = (lg[n, 3] - lg[n, 2]) if cur[a] == 1 else (lg[n, 1] - lg[n, 0])
                    w = ms[n, j]
                else:
                    continue
                e1 += d
                n_sc += 1
                if d > REFIT_TIE_QUANTUM:
                    s1 += w
                elif d < -REFIT_TIE_QUANTUM:
                    s0 += w
            return e1, s0, s1, n_sc

        frozen = np.zeros(K, dtype=bool)
        for _ in range(2 * n_act + 2):
            gain = np.zeros(K)
            want = cur.copy()
            for r in range(K):
                if not active[r] or frozen[r]:
                    continue
                e1, s0, s1, _ = _ev(r)
                sup1, sup0 = math.floor(s1 + 0.5), math.floor(s0 + 0.5)
                if cur[r] == 0 and e1 > REFIT_TIE_QUANTUM and sup1 >= min_supporters:
                    gain[r], want[r] = e1, 1
                elif cur[r] == 1 and -e1 > REFIT_TIE_QUANTUM and sup0 >= min_supporters:
                    gain[r], want[r] = -e1, 0
                elif cur[r] < 0:
                    if e1 >= release_log_odds and e1 > REFIT_TIE_QUANTUM and sup1 >= min_supporters:
                        gain[r], want[r] = e1, 1
                    elif -e1 >= release_log_odds and -e1 > REFIT_TIE_QUANTUM and sup0 >= min_supporters:
                        gain[r], want[r] = -e1, 0
            best = float(gain.max())
            if best <= REFIT_TIE_QUANTUM:
                break
            tied = [r for r in range(K) if active[r] and not frozen[r] and want[r] != cur[r] and best - gain[r] <= REFIT_TIE_QUANTUM]
            if len(tied) == 1:
                cur[tied[0]] = want[tied[0]]
                continue
            conf = set()
            for i, ri in enumerate(tied):
                for rj in tied[i + 1 :]:
                    for n in range(N):
                        if observed[n, j] and {(int(lab0[n, j]), int(lab1[n, j]))} <= {(ri, rj), (rj, ri)}:
                            conf.add(ri)
                            conf.add(rj)
                            break
            for r in tied:
                if r in conf:
                    cur[r] = -1
                    frozen[r] = True
                else:
                    cur[r] = want[r]
        out[:, j] = cur
        for r in range(K):
            if not active[r] or frozen[r]:
                continue
            e1, s0, s1, n_sc = _ev(r)
            sup1, sup0 = math.floor(s1 + 0.5), math.floor(s0 + 0.5)
            if n_sc > 0 and e1 >= release_log_odds and e1 > REFIT_TIE_QUANTUM and sup1 >= min_supporters:
                out[r, j] = 1
            elif n_sc > 0 and -e1 >= release_log_odds and -e1 > REFIT_TIE_QUANTUM and sup0 >= min_supporters:
                out[r, j] = 0
            else:
                out[r, j] = -1
    return out


def test_linear_ram_refit_yield_loss_stats_and_chunking_parity(monkeypatch):
    """O(M (N + K^3)) sufficient-stats kernel matches naive O(M K^3 N) reference and chunked refit_yield_loss."""
    rng = np.random.default_rng(44710)
    K, N, M = 6, 18, 20
    rel = rng.choice([-1, 0, 1], size=(K, M)).astype(np.int8)
    inf = rel.copy()
    kept = rng.choice([False, True], size=M)
    labels = rng.integers(-1, K, size=(N, 2, M), dtype=np.int16)
    pm = rng.uniform(0.3, 1.0, size=(N, M))
    mf = rng.uniform(0.4, 1.0, size=(N, M))
    ms = rng.uniform(0.4, 1.0, size=(N, M))
    obs = rng.uniform(size=(N, M)) > 0.15
    counts = rng.integers(0, 12, size=(N, M, 2), dtype=np.int32)
    laws = np.full((N, M, 2), 0.25, dtype=np.float64)
    rho = np.where(rng.uniform(size=(K, M)) < 0.45, rng.uniform(0.05, 0.5, size=(K, M)), 1.0)
    # Plant exact tied conflicting pair (0, 1) and commuting pair (2, 3) at site 0 and site 1.
    rel[:, 0] = 0
    rho[:2, 0] = 0.2
    labels[:, :, 0] = np.array([[0, 1]] * N)
    obs[:, 0] = True
    pm[:, 0] = mf[:, 0] = ms[:, 0] = 1.0
    counts[:, 0] = [0, 8]
    rel[:, 1] = 0
    rho[:4, 1] = 0.2
    labels[:6, :, 1] = [0, 0]
    labels[6:12, :, 1] = [1, 1]
    labels[12:, :, 1] = [2, 3]
    obs[:, 1] = True
    pm[:, 1] = mf[:, 1] = ms[:, 1] = 1.0
    counts[:, 1] = [0, 8]

    err = np.full(N, 0.01)
    het = np.full(N, 0.5)
    y_sites = np.arange(M, dtype=np.int64)
    ev_sites = np.arange(M, dtype=np.int64) * 2
    full_counts = np.zeros((N, M * 2, 2), dtype=np.int32)
    full_counts[:, ev_sites] = counts
    full_laws = np.full((N, M * 2, 2), 0.25, dtype=np.float64)

    ref_sub = _naive_refit_yield_loss_kernel(
        rel, labels[:, 0], labels[:, 1], pm, mf, ms, obs, counts, laws, rho,
        err, het, 0.05, 0.01, 0.005, float(RELEASE_LOG_ODDS), 2, 0.7,
    )
    got_rel, got_inf = refit_yl.refit_yield_loss(
        rel, inf, kept, labels, pm, obs, full_counts, ev_sites, full_laws, y_sites, rho,
        err, het, 0.05, 0.01, 0.005, 2, mass_first=mf, mass_second=ms, loss_threshold=0.7,
    )
    assert_array_equal(got_rel, np.where(rho < 0.7, ref_sub, rel))

    # 1-site chunking + lazy counts wrapper matches unchunked exactly.
    monkeypatch.setattr(refit_yl, "_YIELD_REFIT_CHUNK_BYTES", 1)
    lazy = _CountingLazyCounts(full_counts)
    chk_rel, chk_inf = refit_yl.refit_yield_loss(
        rel, inf, kept, labels, pm, obs, lazy, ev_sites, full_laws, y_sites, rho,
        err, het, 0.05, 0.01, 0.005, 2, mass_first=mf, mass_second=ms, loss_threshold=0.7,
    )
    assert_array_equal(chk_rel, got_rel)
    assert_array_equal(chk_inf, got_inf)
    assert lazy.max_width == 1

    # 0/1 REF/ALT swap equivariance (symmetric het = 0.5, laws = (0.25, 0.25)).
    rel_sw = np.where(rel < 0, -1, 1 - rel).astype(np.int8)
    sw_rel, _ = refit_yl.refit_yield_loss(
        rel_sw, rel_sw.copy(), kept, labels, pm, obs, full_counts[..., ::-1].copy(), ev_sites, full_laws, y_sites, rho,
        err, het, 0.05, 0.01, 0.005, 2, mass_first=mf, mass_second=ms, loss_threshold=0.7,
    )
    assert_array_equal(sw_rel, np.where(got_rel < 0, -1, 1 - got_rel))


def test_linear_ram_refit_run_stream_yield_parity(monkeypatch):
    """Streaming refit_yield_loss per chunk in refit_chromosome matches buffered active-site path identically."""
    rng = np.random.default_rng(44711)
    K, N, L = 2, 10, 12
    base_rel = rng.choice([-1, 0, 1], size=(K, L)).astype(np.int8)
    positions = np.arange(L, dtype=np.int64) * 500
    bin_edges = np.array([0, int(positions[-1]) + 1], dtype=np.int64)
    gl = rng.uniform(0.1, 1.0, size=(N, L, 3))
    gl /= gl.sum(axis=2, keepdims=True)
    obs = np.ones((N, L), dtype=np.bool_)
    laws = np.full((N, L, 2), 0.25, dtype=np.float64)
    counts = np.zeros((N, L, 2), dtype=np.int32)
    counts[:, :, 1] = 10  # strong ALT support to trigger flips/fills on depressed founder 0
    paths = np.zeros((N, 2, 1), dtype=np.int16)
    paths[:, 1, 0] = 1
    pair_states = np.zeros((N, 1, 1, 2), dtype=np.uint8)
    pair_states[:, 0, 0, 1] = 1
    pair_masses = np.ones((N, 1, 1), dtype=np.float32)

    @dataclass(frozen=True)
    class _Panel:
        released: np.ndarray
        inference: np.ndarray
        positions: np.ndarray
        kept: np.ndarray

        def site_indices(self) -> np.ndarray:
            return np.arange(L, dtype=np.int64)

    kept = np.array([i % 2 == 0 for i in range(L)], dtype=np.bool_)
    panel = _Panel(base_rel.copy(), base_rel.copy(), positions, kept)
    comp = SimpleNamespace(
        panel=panel, labels=paths, paths=paths,
        states=SimpleNamespace(
            n_states=K + 1, classes=((0,), (1,)), anchored=np.ones(K, dtype=np.bool_),
            positions=positions, site_indices=np.arange(L, dtype=np.int64),
        ),
        bins=SimpleNamespace(n_bins=1, edges=bin_edges, starts=np.array([0]), window_index=np.array([0])),
        eligible=np.ones(N, dtype=np.bool_), pair_states=pair_states, pair_masses=pair_masses,
        genotype_laws=None, transitions=SimpleNamespace(site_correlation=0.0),
    )
    painting = SimpleNamespace(
        contig="chrT", sample_ids=tuple(f"s{i}" for i in range(N)), components=(comp,),
        robustness_epsilon=0.01, allele_misread=0.0,
        parameters=SimpleNamespace(read_classes=2, emission_log_floor=1e-12),
    )
    ev = SimpleNamespace(
        contig="chrT", sample_ids=painting.sample_ids, positions=positions, likelihoods=gl, observed=obs,
        loo_frequencies=laws, founder_excluded=np.zeros(N, dtype=np.bool_), counts=counts, n_sites=L,
        founder_weights=np.ones(N),
    )
    ev.founder_view = lambda: ev
    rm = SimpleNamespace(
        error_and_heterozygote=lambda: (np.full(N, 0.005), np.full(N, 0.5)),
        heterozygote_inverse_concentration=0.0,
    )
    priors = AcceptancePriors(
        classes=(-1, 0, 0, 1, 1, 1, 1), cells=np.full(7, 100, dtype=np.int64),
        positive=np.full(7, 5, dtype=np.int64), coefficient=np.array([np.nan] + [0.05] * 6),
        penalty=np.array([np.inf] + [5.0] * 6), bound=np.zeros(7, dtype=np.bool_), floor=0.01,
    )
    active_sites = np.array([0, 2, 3, 5, 7, 10, 11], dtype=np.int64)
    active_rho = np.vstack([np.full(len(active_sites), 0.15), np.ones(len(active_sites))])
    monkeypatch.setattr(
        refit_run, "estimate_component_yields",
        lambda *a, **kw: refit_yl.ComponentYieldEstimate(
            active_sites=active_sites, rho_loss=active_rho, pval=np.ones(L), phi=np.ones(L), f_stat=np.zeros(L),
        ),
    )

    monkeypatch.setattr(refit_run, "_REFIT_CHUNK_BYTES", 256 << 20)
    monkeypatch.setattr(refit_run, "_YIELD_BUFFER_BYTES", 256 << 20)
    rf_buf = refit_run.refit_chromosome(painting, ev, RefitParameters(), priors=priors, read_model=rm)

    # Force multiple stream_chunks (target ~3 sites/chunk) AND stream_yield=True.
    monkeypatch.setattr(refit_run, "_REFIT_CHUNK_BYTES", N * 120 * 3)
    monkeypatch.setattr(refit_run, "_YIELD_BUFFER_BYTES", 1)
    rf_str = refit_run.refit_chromosome(painting, ev, RefitParameters(), priors=priors, read_model=rm)

    cb, cs = rf_buf.components[0], rf_str.components[0]
    assert_array_equal(cs.released, cb.released)
    assert_array_equal(cs.inference, cb.inference)
    assert_array_equal(cs.changed_rows, cb.changed_rows)
    assert_array_equal(cs.changed_sites, cb.changed_sites)
    assert_array_equal(cs.filled, cb.filled)
    assert_array_equal(cs.move_source, cb.move_source)
    assert_array_equal(cs.yield_sites, cb.yield_sites)
    assert_allclose(cs.yield_rho, cb.yield_rho, rtol=RTOL, atol=ATOL)
    assert_allclose(cs.gain_nats, cb.gain_nats, rtol=RTOL, atol=ATOL, equal_nan=True)
    assert cs.yield_reversed_alleles == cb.yield_reversed_alleles
    assert_array_equal(rf_str.class_filled, rf_buf.class_filled)
    assert_array_equal(rf_str.class_changed, rf_buf.class_changed)


def test_linear_ram_reads_correlation_curves_and_library_groups_int32(monkeypatch):
    """Chunked _correlation_curves matches direct float64 (incl. constant 1e6 & mirror); library_groups keeps int32."""
    rng = np.random.default_rng(44712)
    n_samples, n_sites = 12, 150
    depth_i32 = rng.poisson(7, size=(n_samples, n_sites)).astype(np.int32)
    depth_i32[0] = 1_000_000  # constant huge depth: must yield 0.0 without catastrophic cancellation
    depth_ro = _freeze(depth_i32)
    positions = np.cumsum(rng.integers(5, 40, size=n_sites, dtype=np.int64))
    lags = (10, 50, 200, 10_000_000)  # last lag has no pairs -> NaN
    rows = np.array([11, 0, 5, 2, 9, 3], dtype=np.int64)

    def _direct(d, pos, ls):
        df = np.asarray(d, dtype=np.float64)
        out = np.full((len(df), len(ls)), np.nan)
        for k, lag in enumerate(ls):
            jr = np.searchsorted(pos, pos + lag, side="left")
            vr = jr < len(pos)
            jl = np.searchsorted(pos, pos - lag, side="right") - 1
            vl = jl >= 0
            left = np.concatenate((np.flatnonzero(vr), np.flatnonzero(vl)))
            right = np.concatenate((jr[vr], jl[vl]))
            if left.size:
                a = df[:, left] - df[:, left].mean(axis=1, keepdims=True)
                b = df[:, right] - df[:, right].mean(axis=1, keepdims=True)
                out[:, k] = (a * b).mean(axis=1) / np.sqrt((a * a).mean(axis=1) * (b * b).mean(axis=1) + 1e-300)
        return out

    ref = _direct(depth_i32[rows], positions, lags)
    monkeypatch.setattr(shared_reads, "_CORRELATION_PAIR_CHUNK", 17)
    got = shared_reads._correlation_curves(depth_ro, positions, lags, rows=rows)
    assert_allclose(got, ref, rtol=RTOL, atol=ATOL, equal_nan=True)
    assert_allclose(got[1, :3], 0.0, rtol=RTOL, atol=ATOL)
    assert np.all(np.isnan(got[:, 3]))
    assert shared_reads._correlation_curves(depth_ro, positions, lags, rows=[]).shape == (0, len(lags))

    # Chromosome-mirror symmetry.
    got_rev = shared_reads._correlation_curves(
        depth_i32[:, ::-1].copy(), positions[-1] - positions[::-1], lags, rows=rows,
    )
    assert_allclose(got_rev, got, rtol=RTOL, atol=ATOL, equal_nan=True)

    # library_groups passes native int32 slices to estimator (no whole-array float64 upcast).
    seen_dtypes = []
    edges = np.array([1, 50, 200, 1000], dtype=np.int64)
    d2 = np.empty((12, 80), dtype=np.int32)
    d2[:6] = rng.poisson(5, size=(6, 80)).astype(np.int32)
    base = rng.poisson(5, size=(6, 20)).astype(np.int32)
    d2[6:] = np.repeat(base, 4, axis=1)
    pos2 = np.arange(80, dtype=np.int64) * 20

    def _est(sub, p, c):
        seen_dtypes.append(sub.dtype)
        return SimpleNamespace(
            edges=edges, excess=np.array([0.1, 0.1, 0.0]), standard_error=np.array([0.1, 0.1, 0.1]),
            pairs=np.array([50, 50, 50]),
        )

    params = ReadStateParameters(
        library_minimum_samples=4, library_lags_bp=(20, 60, 120), library_seed_lag_bp=20,
        library_levels=1, minimum_sharing_bins=2,
    )
    shared_reads.library_groups(d2, pos2, "chr1", params, _est, z=3.0)
    assert seen_dtypes and all(dt == np.int32 for dt in seen_dtypes)
