"""Regression and parity tests for v4.47.0 Wave 2c LINEAR-RAM sweep (I47-13f).

Covers:
1. ``science/selection/context_refit.py`` + ``science/assembly/alleles/gap_refit.py`` (AUDIT-04:184):
   sample-chunked streaming ``refit_component`` (``has_dup`` True/False, wide sub-bins with incremental
   multi-sub-bin ``dom_by_row``, ``census_sink`` exact sequence parity, log-space fallback, ``0/1`` swap
   and chromosome-mirror symmetry, ``gap_refit._CAVITY_GRID_BUDGET_BYTES`` alone triggering streaming,
   chunked ``_sum_carried_subbin_mass``, and bounded 4D allocation).
2. ``science/assembly/alleles/cavity.py`` (AUDIT-02:155):
   sample-chunked ``cavity_workspace_bytes`` estimates and updated documentation.
3. ``science/assembly/alleles/site_posterior.py`` (AUDIT-02:151):
   factorized on-demand ``p_pos`` (``_feedback_positive_terms_factorized``), single-sample ``log_p_pair``
   and ``log_u0/log_u1`` scratch, and compact ``int32 (N, m)`` ``nz_pa/nz_pb`` across sparse, boundary,
   dense, linear-positive, and extreme log-space fallback regimes, plus ``site_release_marginals`` parity
   for core-cube and core-ball paths.
4. ``science/phase/release.py`` + ``science/phase/transmission_passages.py`` (AUDIT-07:151):
   zero-copy reuse for contiguous C/F-order ``alleles`` and C-order ``flips`` when ``windowed=False``,
   and bounded ``RELEASE_WINDOW`` chunking (including oversized single bins) for strided/non-contiguous spans.
5. ``science/phase/release_kernels.py`` + ``science/phase/release.py`` (AUDIT-07:150):
   ``forward_backward_stream``, ``chain_checkpoints`` + ``_CheckpointedChain`` (including cross-segment
   slices), free-free ``gposts`` aliasing, chunked ``pair_dom``, and full ``release_sample_with_refine``
   parity across gauge, framed, and anchored samples (including parallel ``map_work``).
6. ``science/phase/site_error.py`` (AUDIT-07:153), ``science/phase/kernels.py`` &
   ``science/phase/read_emissions.py`` (AUDIT-07:154):
   sample-chunked ``_project`` / ``_score`` / ``fit_site_error``, ``O(sqrt(B))``-checkpointed
   ``_block_viterbi_core`` and ``_pairing_child_scores_core``, and fused streaming ``cur_R`` in
   ``_coherent_project_exact_vec``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.core.ties import TieCensus
from haplotype_reconstruction.science.assembly.alleles import cavity, gap_refit, site_posterior as sp
from haplotype_reconstruction.science.assembly.parameters import GapRefitParameters
from haplotype_reconstruction.science.phase import (
    component as comp_mod,
    kernels as pk,
    model as phase_model,
    read_emissions as re_mod,
    release as phase_release,
    release_kernels as rk,
    site_error as se_mod,
    switch_refine as sr_mod,
    transmission_passages as tp_mod,
)
from haplotype_reconstruction.science.phase.inputs import PhaseRates
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.selection import context_refit
from haplotype_reconstruction.science.selection.parameters import ContextRefitParameters
from haplotype_reconstruction.science.shared.alleles import complement_calls
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE

# Well above float64 reduction-order/FMA drift across chunks and well below any decision scale (AGENTS.md §2.6).
_FTOL = dict(rtol=1e-9, atol=1e-10)
# Slightly wider tolerance for iterative site_release_marginals posteriors across chunked HMM sums.
_POST_TOL = dict(rtol=1e-8, atol=1e-9)
# float32 tolerance for f32 emission arrays.
_F32_TOL = dict(rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Item 1: context_refit.refit_component streaming
# ---------------------------------------------------------------------------


def _gl_from_dosage(dosage: np.ndarray, err: float = 0.002) -> np.ndarray:
    table = np.array(
        [
            [1.0 - 2.0 * err, err, err],
            [err, 1.0 - 2.0 * err, err],
            [err, err, 1.0 - 2.0 * err],
        ],
        dtype=np.float64,
    )
    return table[dosage]


def _make_refit_fixture(
    seed: int = 19,
    *,
    k: int = 4,
    blocks: int = 8,
    spb: int = 16,
    n_samples: int = 7,
    dup_blocks: tuple[int, ...] = (2, 4, 5),
    invert_dup: bool = True,
    err: float = 0.002,
):
    rng = np.random.default_rng(seed)
    length = blocks * spb
    h_true = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    for b in range(blocks):
        lo = b * spb
        for r in range(min(k, spb)):
            h_true[r, lo + r] = 1 - h_true[r, lo + r]
    if invert_dup and dup_blocks:
        for b in dup_blocks:
            lo, hi = b * spb, (b + 1) * spb
            h_true[0, lo:hi] = 0
            h_true[1, lo:hi] = (np.arange(spb) & 1).astype(np.int8)
            h_true[k - 1, lo:hi] = 1
    h_inf = h_true.copy()
    for b in dup_blocks:
        h_inf[k - 1, b * spb : (b + 1) * spb] = h_true[0, b * spb : (b + 1) * spb]
    pairs = [(a % k, b_f % k) for a, b_f in ((k - 1, 1), (2, 1), (2, 0))]
    pool = [(a % k, b_f % k) for a, b_f in ((0, 1), (0, 2), (1, 2), (2, 1), (0, 0), (1, 1), (2, 2), (0, 2))]
    while len(pairs) < n_samples:
        pairs.append(pool[(len(pairs) - 1) % len(pool)])
    dosage = np.empty((n_samples, length), dtype=np.int64)
    for s_idx, (a, b_f) in enumerate(pairs):
        dosage[s_idx] = h_true[a] + h_true[b_f]
    if invert_dup and dup_blocks and n_samples >= 3:
        dup_set = set(dup_blocks)
        for b in (0, 1, blocks - 2, blocks - 1):
            if b not in dup_set:
                lo, hi = b * spb, (b + 1) * spb
                dosage[1, lo:hi] = h_true[k - 1, lo:hi] + h_true[1, lo:hi]
                dosage[2, lo:hi] = h_true[k - 1, lo:hi] + h_true[2, lo:hi]
    gl = _gl_from_dosage(dosage, err=err)
    obs = np.ones((n_samples, length), dtype=np.bool_)
    coh = np.full((n_samples, length, 2), 0.25, dtype=np.float64)
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    iv = np.full(blocks - 1, 0.002, dtype=np.float64)
    return h_inf, gl, obs, coh, starts, stops, iv


@pytest.mark.parametrize("has_dup", [False, True])
@pytest.mark.parametrize("wide_subbins", [False, True])
@pytest.mark.parametrize("budget_samples", [1, 2, 3])
def test_item1_refit_component_streaming_parity_and_bound(monkeypatch, has_dup, wide_subbins, budget_samples):
    """Streamed refit_component matches dense exactly and never materializes the full (N, B_sub, S, S) grid."""
    h, gl, obs, coh, starts, stops, iv = _make_refit_fixture(
        seed=23, k=4, blocks=8, spb=16, n_samples=7,
        dup_blocks=(2, 4, 5) if has_dup else (), invert_dup=has_dup,
    )
    site_morgans = np.linspace(0.0, 0.06, gl.shape[1]) if wide_subbins else None
    cfg = ContextRefitParameters()
    gparams = GapRefitParameters(established_carriers=1.5)
    k = h.shape[0]
    s = k + 1
    n_sub = len(starts) if site_morgans is None else len(
        cavity.build_cavity_subbins(starts, stops, site_morgans, max_bin_morgans=float(gparams.cavity_max_bin_morgans)).starts
    )

    monkeypatch.setattr(context_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    ref_events: list[TieCensus] = []
    ref = context_refit.refit_component(
        h, gl, obs, starts, stops, iv, float(COPYING_RATE), cfg, 0.01,
        census_key="c0", cohort=coh, reverse=False, census_sink=ref_events.append,
        gap_parameters=gparams, site_morgans=site_morgans,
    )

    small_budget = budget_samples * 8 * n_sub * s * s
    monkeypatch.setattr(context_refit, "_CAVITY_GRID_BUDGET_BYTES", small_budget)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", small_budget)

    seen_return_cavity: list[bool] = []
    seen_returned_none: list[bool] = []
    orig_unmask = gap_refit.cavity_zipper_unmask

    def spy_unmask(*args, **kwargs):
        seen_return_cavity.append(bool(kwargs.get("return_cavity", True)))
        res = orig_unmask(*args, **kwargs)
        seen_returned_none.append(res.cavity is None)
        return res

    max_em_samples = 0
    orig_em = gap_refit._emission_grid

    def spy_em(h_a, gl_a, *args, **kwargs):
        nonlocal max_em_samples
        max_em_samples = max(max_em_samples, int(gl_a.shape[0]))
        return orig_em(h_a, gl_a, *args, **kwargs)

    monkeypatch.setattr(context_refit, "cavity_zipper_unmask", spy_unmask)
    monkeypatch.setattr(gap_refit, "_emission_grid", spy_em)

    got_events: list[TieCensus] = []
    got = context_refit.refit_component(
        h, gl, obs, starts, stops, iv, float(COPYING_RATE), cfg, 0.01,
        census_key="c0", cohort=coh, reverse=False, census_sink=got_events.append,
        gap_parameters=gparams, site_morgans=site_morgans,
    )

    assert seen_return_cavity == [False]
    assert seen_returned_none == [True]
    assert max_em_samples <= budget_samples

    assert_array_equal(got[0], ref[0])
    assert_allclose(got[1], ref[1], **_POST_TOL)
    assert_allclose(got[2], ref[2], **_POST_TOL)
    assert_allclose(got[3], ref[3], rtol=1e-9, atol=1e-10)  # posterior mean, allow recurrence roundoff
    assert got[4] == ref[4]
    assert_array_equal(got[5], ref[5])
    assert [(e.kind, e.key) for e in got_events] == [(e.kind, e.key) for e in ref_events]
    for eg, er in zip(got_events, ref_events, strict=True):
        assert_allclose(eg.values, er.values, **_FTOL)


def test_item1_refit_component_gap_budget_alone_and_log_fallback_and_symmetries(monkeypatch):
    """Lowering only gap_refit budget triggers streaming; log-space fallback, 0/1 swap, and mirror hold."""
    h, gl, obs, coh, starts, stops, iv = _make_refit_fixture(
        seed=31, k=4, blocks=6, spb=10, n_samples=5, dup_blocks=(2, 3), invert_dup=True, err=1e-4,
    )
    cfg = ContextRefitParameters()
    gparams = GapRefitParameters(established_carriers=1.5)

    # 1. Lowering only gap_refit._CAVITY_GRID_BUDGET_BYTES streams on has_dup=True (zero full cavity).
    monkeypatch.setattr(context_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    ref = context_refit.refit_component(
        h, gl, obs, starts, stops, iv, float(COPYING_RATE), cfg, 0.01,
        cohort=coh, reverse=False, gap_parameters=gparams,
    )
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1024)
    got = context_refit.refit_component(
        h, gl, obs, starts, stops, iv, float(COPYING_RATE), cfg, 0.01,
        cohort=coh, reverse=False, gap_parameters=gparams,
    )
    assert_array_equal(got[0], ref[0])
    assert_allclose(got[1], ref[1], **_POST_TOL)
    assert_allclose(got[3], ref[3], rtol=1e-9, atol=1e-10)  # posterior mean, allow recurrence roundoff
    assert_array_equal(got[5], ref[5])

    # 2. Extreme opposing emissions at 0 cM (forces log-space fallback in _carrier_weights / _cavity_span_lanes).
    iv_zero = np.zeros_like(iv)
    gl_ext = np.where(gl > 0.5, 1.0, 1e-180)
    monkeypatch.setattr(context_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    ref_ext = context_refit.refit_component(
        h, gl_ext, obs, starts, stops, iv_zero, float(COPYING_RATE), cfg, 0.01,
        cohort=coh, reverse=False, gap_parameters=gparams,
    )
    monkeypatch.setattr(context_refit, "_CAVITY_GRID_BUDGET_BYTES", 1024)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1024)
    got_ext = context_refit.refit_component(
        h, gl_ext, obs, starts, stops, iv_zero, float(COPYING_RATE), cfg, 0.01,
        cohort=coh, reverse=False, gap_parameters=gparams,
    )
    assert_array_equal(got_ext[0], ref_ext[0])
    assert_allclose(got_ext[1], ref_ext[1], **_POST_TOL)
    assert_allclose(got_ext[3], ref_ext[3], rtol=1e-9, atol=1e-10)  # posterior mean, allow recurrence roundoff

    # 3. 0/1 REF/ALT swap equivariance and chromosome-mirror symmetry under tight streaming budget.
    monkeypatch.setattr(context_refit, "_CAVITY_GRID_BUDGET_BYTES", 1024)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1024)
    sw = context_refit.refit_component(
        complement_calls(h), gl[:, :, ::-1].copy(), obs, starts, stops, iv, float(COPYING_RATE), cfg, 0.01,
        cohort=coh[:, :, ::-1].copy(), reverse=True, gap_parameters=gparams,
    )
    assert_array_equal(complement_calls(sw[0]), got[0])
    assert_allclose(1.0 - sw[1], got[1], **_POST_TOL)
    assert_allclose(sw[3], got[3], rtol=1e-9, atol=1e-10)  # posterior mean, allow recurrence roundoff

    mir = context_refit.refit_component(
        h[:, ::-1].copy(), gl[:, ::-1].copy(), obs[:, ::-1].copy(), starts, stops, iv[::-1].copy(),
        float(COPYING_RATE), cfg, 0.01, cohort=coh[:, ::-1].copy(), reverse=False, gap_parameters=gparams,
    )
    assert_array_equal(mir[0][:, ::-1], got[0])
    assert_allclose(mir[1][:, ::-1], got[1], **_POST_TOL)
    assert_allclose(mir[3][:, ::-1], got[3], rtol=1e-9, atol=1e-10)  # posterior mean, allow recurrence roundoff

    # 4. Chunked _sum_carried_subbin_mass matches full sum.
    rng = np.random.default_rng(99)
    cav = rng.random((11, 7, 5, 5))
    cav /= cav.sum(axis=(2, 3), keepdims=True)
    ref_cm = (cav[:, :, :4, :].sum(axis=3) + cav[:, :, :, :4].sum(axis=2) - np.diagonal(cav, axis1=2, axis2=3)[:, :, :4]).sum(axis=0).T
    monkeypatch.setattr(context_refit, "_CARRIED_TEMP_BUDGET_BYTES", 1)
    assert_allclose(context_refit._sum_carried_subbin_mass(cav, 4), ref_cm, **_FTOL)


def test_item1_refit_component_census_and_single_block_and_empty(monkeypatch):
    """Chunked refit_component exercises exact census hits (carried ~ 0.5) and 1-block wide sub-bins."""
    h, gl, obs, coh, starts, stops, iv = _make_refit_fixture(
        seed=5, k=2, blocks=1, spb=20, n_samples=4, dup_blocks=(), invert_dup=False, err=0.25,
    )
    site_morgans = np.linspace(0.0, 0.03, gl.shape[1])
    cfg = ContextRefitParameters()
    gparams = GapRefitParameters()
    monkeypatch.setattr(context_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    ref_ev: list[TieCensus] = []
    ref = context_refit.refit_component(
        h, gl, obs, starts, stops, iv, float(COPYING_RATE), cfg, 0.01,
        census_key="c1", cohort=coh, reverse=False, census_sink=ref_ev.append,
        gap_parameters=gparams, site_morgans=site_morgans,
    )
    monkeypatch.setattr(context_refit, "_CAVITY_GRID_BUDGET_BYTES", 64)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 64)
    got_ev: list[TieCensus] = []
    got = context_refit.refit_component(
        h, gl, obs, starts, stops, iv, float(COPYING_RATE), cfg, 0.01,
        census_key="c1", cohort=coh, reverse=False, census_sink=got_ev.append,
        gap_parameters=gparams, site_morgans=site_morgans,
    )
    assert_array_equal(got[0], ref[0])
    assert_allclose(got[1], ref[1], **_POST_TOL)
    assert [(e.kind, e.key) for e in got_ev] == [(e.kind, e.key) for e in ref_ev]


# ---------------------------------------------------------------------------
# Item 2: cavity_workspace_bytes follows the sample-chunked and streamed routes
# ---------------------------------------------------------------------------


def test_item2_cavity_workspace_bytes_follows_the_chunked_routes():
    """Beyond the 256 MiB grid budget the refit streams its 4-D arrays in sample chunks, and the admission figure
    charges those chunks, never whole (N, B_sub, S, S) arrays (all comparisons are integer arithmetic)."""
    n, l_sites, b_sub, k, threads = 2500, 20_000, 4000, 30, 76
    s = k + 1
    cell = 8 * b_sub * s * s  # one sample's (B_sub, S, S) slice: 30.8 MB
    budget = gap_refit._CAVITY_GRID_BUDGET_BYTES
    assert n * cell > 64 << 30  # one whole array would be 76.9 GB

    def transient(samples, bins):
        total = gap_refit.cavity_workspace_bytes(samples, l_sites, bins, k, threads)
        # One int8 MAP and one float64 mean per sample for both sub-bins and blocks.
        slots = 2 * (1 + 8) * samples * bins
        return total - samples * l_sites * (3 * 8 + 2 * 8 + 1) - (33 * k + 8 * 14) * l_sites - slots

    site_work = threads * 8 * n * (k * k + 8 * k + 16)
    lanes = gap_refit._cavity_sample_chunk_size(n, b_sub, s, budget, include_em_full=False)
    assert lanes == 8
    # One chunk of 4-D arrays within the budget, two (B_sub, S, S) buffers per kernel lane and the chunk's merged
    # zero-distance runs (one more per lane here), and the site posterior's per-thread work. The merged slab exceeds rescue scratch.
    sums = 3 * 8 * lanes * b_sub * k  # carrier marginal row, column and sum arrays
    assert transient(n, b_sub) == budget + 3 * cell * lanes + site_work + sums
    # More samples add site slices, slot counts and site-posterior work.
    assert transient(2 * n, b_sub) - transient(n, b_sub) == site_work
    # One sample's arrays beyond the budget: the chunk is that one sample (emission and cavity slices and its
    # code-2 terms) on one lane (two buffers and its merged runs), so the figure grows with the bins of one sample,
    # not with N x B_sub.
    wide = 10 * b_sub
    assert 10 * cell > budget
    assert transient(n, wide) == 2 * 10 * cell + 8 * wide * (s + 2) + 3 * 10 * cell + site_work + 3 * 8 * wide * k
    # The task figure is this account.
    assert context_refit.refit_task_bytes(n, l_sites, b_sub, k, threads) == gap_refit.cavity_workspace_bytes(
        n, l_sites, b_sub, k, threads
    )


# ---------------------------------------------------------------------------
# Item 3: site_posterior factorized p_pos, single-sample log_p_pair, int32 nz_pa/nz_pb
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["sparse_lin", "boundary_lin", "dense_lin", "sparse_log", "dense_log_tiny"])
def test_item3_site_posterior_loopy_bp_factorized_and_compact_scratch(mode):
    """Factorized _loopy_bp_impl matches dense _loopy_bp_core across sparse/boundary/dense and lin/log regimes."""
    rng = np.random.default_rng(100 + hash(mode) % 1000)
    n, m = 18, 12
    w = np.zeros((n, m + 1, m + 1), dtype=np.float64)
    for si in range(n):
        if mode.startswith("sparse"):
            # Strictly fewer than m nonzero off-diagonal pairs.
            for idx in range(m // 2):
                w[si, idx, (idx + 1) % m] = rng.uniform(0.1, 1.0)
        elif mode.startswith("boundary"):
            # Exactly m nonzero pairs (upper triangle).
            cnt = 0
            for i in range(m):
                for j in range(i + 1, m):
                    if cnt < m:
                        w[si, i, j] = rng.uniform(0.1, 1.0)
                        cnt += 1
        else:
            raw = rng.exponential(1.0, (m, m))
            w[si, :m, :m] = raw
        w[si] = 0.5 * (w[si] + w[si].T)
        w[si, m, m] = 1e-4 if not mode.endswith("tiny") else 1e-80
        w[si] /= w[si].sum()
    gl_off = 1e-120 if mode.endswith("tiny") else 0.0
    gl = np.tile(np.array([gl_off, 1.0, gl_off], dtype=np.float64), (n, 1))
    obs = np.ones(n, dtype=np.bool_)
    cohort = np.tile(np.array([0.35, 0.25], dtype=np.float64), (n, 1))
    cfg = sp.settings()
    consts, unaries, couplings, use, sg, any_g, _, _, _ = sp._feedback_quadratics_and_guard(
        gl, obs, w, cohort, cfg[sp.SETTING_HALF_BAND]
    )
    assert any_g
    c0, u_pos, p_pos, scales = sp._feedback_positive_terms_masked(gl, obs, w, cohort, sg)
    c0_f, u_f, e_norm, sc_f = sp._feedback_positive_terms_factorized(gl, obs, w, cohort, sg)
    assert_allclose(c0_f, c0, **_FTOL)
    assert_allclose(u_f, u_pos, **_FTOL)
    assert_allclose(sc_f, scales, **_FTOL)

    prior_val = 400.0 if mode == "sparse_log" else 3.0
    prior = rng.choice([-prior_val, prior_val], size=m).astype(np.float64)
    ref_tot, ref_conv, ref_it = sp._loopy_bp_core(
        consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True), prior, cfg
    )
    got_tot, got_conv, got_it = sp._loopy_bp_impl(
        consts, unaries, couplings, c0_f, u_f, np.empty((0, 0, 0, 0)), sc_f, use, sg, np.bool_(True),
        prior, cfg, w, e_norm,
    )
    assert got_conv == ref_conv and got_it == ref_it
    assert_allclose(got_tot, ref_tot, **_FTOL)


@pytest.mark.parametrize("k", [14, 22])
def test_item3_site_release_marginals_matches_dense_p_pos(k):
    """site_release_marginals (factorized p_pos) matches dense p_pos across core, ball, and uncovered-basin mixture."""
    rng = np.random.default_rng(700 + k)
    n = 24
    raw = rng.exponential(0.5, (n, k, k))
    raw[rng.random(raw.shape) < 0.7] = 0.0
    w = np.zeros((n, k + 1, k + 1), dtype=np.float64)
    w[:, :k, :k] = raw
    w = 0.5 * (w + np.swapaxes(w, 1, 2))
    w[:, k, k] = 1e-6
    w /= w.sum(axis=(1, 2), keepdims=True)
    # Sharp cancellation GLs force guarded evaluation on every sample.
    choices = np.array([[1.0, 1e-12, 1e-24], [1e-12, 1.0, 1e-12], [1e-24, 1e-12, 1.0]], dtype=np.float64)
    gl = choices[rng.integers(0, 3, size=n)]
    obs = np.ones(n, dtype=np.bool_)
    cohort = np.tile(np.array([0.4, 0.2], dtype=np.float64), (n, 1))
    cfg = sp.settings()

    q_got, cnt_got, mass_got, sh_got, info_got, bnd_got, ins_got = sp.site_release_marginals(gl, obs, w, cohort, cfg)

    consts, unaries, couplings, use, sg, any_g, cnt_r, mass_r, ins_r = sp._feedback_quadratics_and_guard(
        gl, obs, w, cohort, cfg[sp.SETTING_HALF_BAND]
    )
    assert any_g
    c0, u_pos, p_pos, scales = sp._feedback_positive_terms_masked(gl, obs, w, cohort, sg)
    prior = np.zeros(k)
    ew, ee = np.empty((0, 0, 0)), np.empty((0, 0))
    res = sp._compact_core_support_full(
        consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True),
        prior, mass_r, cfg, np.bool_(True), ew, ee,
    )
    b, core, rows, flips, sizes, ll, lp, _, _, info_r, act, _mm, single, pair, val, cb, cv, nc = res
    if info_r[sp.INFO_METHOD] == sp.METHOD_CORE_BALL:
        q_r, sh_r, bnd_r = sp._symmetric_ball_marginals(
            consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True),
            prior, b, core, act, flips, sizes, info_r[sp.INFO_RADIUS], ll, lp,
            single, pair, val, cb, cv, nc, cfg, ew, ee,
        )
    else:
        q_r, sh_r, bnd_r, _ = sp.support_marginals(b, core, rows, np.zeros(rows.shape, np.bool_), ll, lp)

    # Mirror D05-14 + m1 + F3 uncovered-basin Boltzmann mixture using the dense p_pos evaluation path.
    if nc > 0:
        in_core = np.zeros(k, dtype=np.bool_)
        in_core[core] = True
        c_len = len(core)
        n_active = int(np.count_nonzero(act))
        is_ball = info_r[sp.INFO_METHOD] == sp.METHOD_CORE_BALL
        radius = int(info_r[sp.INFO_RADIUS])
        multi_ball_active = is_ball and c_len <= 60 and radius > 0
        in_sub = np.zeros(k, dtype=np.bool_)
        has_sub = False
        has_ucomp_sub = False
        if multi_ball_active:
            sub_pos, n_sub = sp._select_sub_core(
                core, single, pair, int(cfg[sp.SETTING_EXACT_BITS]), cfg[sp.SETTING_IMPROVEMENT]
            )
            if n_sub > radius:
                has_sub = True
                in_sub[core[sub_pos[:n_sub]]] = True
                if float(cv[0]) >= float(val) - float(cfg[sp.SETTING_MULTIMODAL_NATS]):
                    diff0 = act & (cb[0] != b)
                    d0_u = int(np.count_nonzero(diff0 & in_core))
                    if not np.any(diff0 & ~in_core) and (c_len - radius) <= d0_u < c_len and d0_u > 0:
                        has_ucomp_sub = True

        def _is_covered(vec: np.ndarray) -> bool:
            diff = act & (vec != b)
            if not np.any(diff):
                return True
            if np.any(diff & ~in_core):
                return False
            if not is_ball:
                return True
            d_core = int(np.count_nonzero(diff & in_core))
            if d_core <= radius or (multi_ball_active and d_core >= c_len - radius):
                return True
            if has_sub:
                out_sub = act & in_core & ~in_sub
                if not np.any(diff & out_sub) or not np.any((~diff) & out_sub):
                    return True
                if has_ucomp_sub and not np.any((vec != cb[0]) & out_sub):
                    return True
            return False

        base_u = np.zeros(len(use), dtype=np.float64)
        field_u = np.zeros((len(use), k), dtype=np.float64)
        uniq_b: list[np.ndarray] = []
        uniq_val: list[float] = []
        for idx in range(int(nc)):
            vc = float(cv[idx])
            if vc < val - 40.0 or _is_covered(cb[idx]):
                continue
            hit = next((ui for ui, ub in enumerate(uniq_b) if np.array_equal(cb[idx, act], ub[act])), -1)
            if hit >= 0:
                if vc > uniq_val[hit]:
                    uniq_val[hit] = vc
            else:
                uniq_b.append(cb[idx].copy())
                uniq_val.append(vc)
            comp = np.where(act, 1 - cb[idx], cb[idx]).astype(np.int64)
            if not _is_covered(comp) and not any(np.array_equal(comp[act], ub[act]) for ub in uniq_b):
                sp._local_fields_impl(
                    consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True),
                    comp, base_u, field_u, ew, ee,
                )
                vcomp = float(sp._log_posterior(base_u, use, prior, comp))
                if vcomp >= val - 40.0:
                    uniq_b.append(comp)
                    uniq_val.append(vcomp)
        if uniq_b:
            comp0 = np.where(act, 1 - b, b).astype(np.int64)
            add_comp0 = False
            vcomp0 = -np.inf
            if multi_ball_active and c_len == n_active:
                sp._local_fields_impl(
                    consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True),
                    comp0, base_u, field_u, ew, ee,
                )
                vcomp0 = float(sp._log_posterior(base_u, use, prior, comp0))
                if float(cv[0]) > vcomp0:
                    diff0 = act & (cb[0] != b)
                    if not np.any(diff0 & ~in_core) and int(np.count_nonzero(diff0 & in_core)) >= c_len - radius:
                        vcomp0 = float(cv[0])
                add_comp0 = vcomp0 >= val - 40.0
            elif not any(np.array_equal(comp0[act], ub[act]) for ub in uniq_b):
                sp._local_fields_impl(
                    consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True),
                    comp0, base_u, field_u, ew, ee,
                )
                vcomp0 = float(sp._log_posterior(base_u, use, prior, comp0))
                if vcomp0 >= val - 40.0:
                    uniq_b.append(comp0)
                    uniq_val.append(vcomp0)
            max_v = max([float(val), *uniq_val] + ([vcomp0] if add_comp0 else []))
            w_primary = np.exp(float(val) - max_v) + (np.exp(vcomp0 - max_v) if add_comp0 else 0.0)
            w_u = np.exp(np.asarray(uniq_val, dtype=np.float64) - max_v)
            z_tot = w_primary + float(w_u.sum())
            q_num = np.where(act, w_primary * q_r, 0.0)
            single_u = np.empty(k, dtype=np.float64)
            pair_u = np.zeros((k, k), dtype=np.float64)
            saddle_u = np.zeros((k, k), dtype=np.float64)
            exact_bits_u = int(cfg[sp.SETTING_EXACT_BITS])
            for ub, wu in zip(uniq_b, w_u, strict=True):
                sp._local_fields_impl(
                    consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True),
                    ub, base_u, field_u, ew, ee,
                )
                sp._flip_gains_impl(
                    couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True),
                    prior, ub, base_u, field_u, single_u, pair_u, saddle_u, ew, ee,
                )
                adj = np.zeros((k, k), dtype=bool)
                for i in range(k):
                    if not act[i]:
                        continue
                    for j in range(i + 1, k):
                        if not act[j]:
                            continue
                        inter_ij = abs(float(pair_u[i, j] - single_u[i] - single_u[j]))
                        if inter_ij > sp._COMPONENT_INTERACTION_NATS or float(saddle_u[i, j]) > sp._COMPONENT_INTERACTION_NATS:
                            adj[i, j] = adj[j, i] = True
                vis = np.zeros(k, dtype=bool)
                qu = np.zeros(k, dtype=np.float64)
                for root in range(k):
                    if not act[root] or vis[root]:
                        continue
                    comp_nodes = [root]
                    vis[root] = True
                    head = 0
                    while head < len(comp_nodes):
                        cur_n = comp_nodes[head]
                        head += 1
                        for nxt in range(k):
                            if act[nxt] and not vis[nxt] and adj[cur_n, nxt]:
                                vis[nxt] = True
                                comp_nodes.append(nxt)
                    sz = len(comp_nodes)
                    if sz == 1:
                        i0 = comp_nodes[0]
                        pf = 1.0 / (1.0 + np.exp(-float(np.clip(single_u[i0], -500.0, 500.0))))
                        qu[i0] = (1.0 - pf) if ub[i0] else pf
                    elif sz == 2:
                        lo_i, hi_i = (comp_nodes[0], comp_nodes[1]) if comp_nodes[0] < comp_nodes[1] else (comp_nodes[1], comp_nodes[0])
                        vals4 = np.array([0.0, single_u[lo_i], single_u[hi_i], pair_u[lo_i, hi_i]], dtype=np.float64)
                        w4 = np.exp(vals4 - vals4.max())
                        w4 /= w4.sum()
                        pf_lo = float(w4[1] + w4[3])
                        pf_hi = float(w4[2] + w4[3])
                        qu[lo_i] = (1.0 - pf_lo) if ub[lo_i] else pf_lo
                        qu[hi_i] = (1.0 - pf_hi) if ub[hi_i] else pf_hi
                    else:
                        use_exact_comp = False
                        if sz <= exact_bits_u:
                            all_soft = True
                            for a, ia in enumerate(comp_nodes):
                                best_g = float(single_u[ia])
                                for bb, ib in enumerate(comp_nodes):
                                    if bb == a:
                                        continue
                                    pv = float(pair_u[ia, ib] if ia < ib else pair_u[ib, ia])
                                    if pv > best_g:
                                        best_g = pv
                                if best_g <= -sp._SOFT_COMPONENT_GAIN_NATS:
                                    all_soft = False
                                    break
                            use_exact_comp = all_soft
                        if use_exact_comp:
                            comp_arr = np.asarray(comp_nodes, dtype=np.int64)
                            comp_ll = sp._core_cube_impl(
                                consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg,
                                np.bool_(True), ub, comp_arr, ew, ee,
                            )
                            codes = np.arange(1 << sz, dtype=np.int64)
                            bits = (codes[:, None] >> np.arange(sz)[None, :]) & 1
                            lw_c = comp_ll + bits @ prior[comp_arr]
                            wc = np.exp(lw_c - lw_c.max())
                            wc /= wc.sum()
                            qu[comp_arr] = wc @ bits
                        else:
                            lws = [0.0] + [float(single_u[ia]) for ia in comp_nodes]
                            pairs_l = []
                            for a in range(sz):
                                ia = comp_nodes[a]
                                for bb in range(a + 1, sz):
                                    ib = comp_nodes[bb]
                                    pv = float(pair_u[ia, ib] if ia < ib else pair_u[ib, ia])
                                    pairs_l.append((a, bb, pv))
                                    lws.append(pv)
                            mx_c = max(lws)
                            zc = float(np.exp(-mx_c))
                            fm = np.zeros(sz, dtype=np.float64)
                            for a, ia in enumerate(comp_nodes):
                                w1 = float(np.exp(float(single_u[ia]) - mx_c))
                                zc += w1
                                fm[a] += w1
                            for a, bb, pv in pairs_l:
                                w2 = float(np.exp(pv - mx_c))
                                zc += w2
                                fm[a] += w2
                                fm[bb] += w2
                            for a, ia in enumerate(comp_nodes):
                                pf = float(fm[a] / zc)
                                qu[ia] = (1.0 - pf) if ub[ia] else pf
                q_num += float(wu) * np.where(act, qu, 0.0)
            q_r = np.where(act, np.clip(q_num / z_tot, 0.0, 1.0), q_r)
            sh_r = np.where(act, sh_r * (w_primary / z_tot), sh_r)
    q_r[~act] = 0.5
    sh_r[~act] = 0.0

    assert_array_equal(info_got, info_r)
    assert ins_got == ins_r
    assert_allclose(cnt_got, cnt_r, **_FTOL)
    assert_allclose(mass_got, mass_r, **_FTOL)
    assert_allclose(q_got, q_r, **_FTOL)
    assert_allclose(sh_got, sh_r, **_FTOL)
    assert_allclose(bnd_got, bnd_r, **_FTOL)
    # Verify exact 0/1 REF/ALT swap equivariance on the guarded site.
    q_rev, _, _, sh_rev, info_rev, _, _ = sp.site_release_marginals(
        np.ascontiguousarray(gl[:, ::-1]), obs, w, np.ascontiguousarray(cohort[:, ::-1]), cfg
    )
    assert_array_equal(info_rev, info_got)
    assert_allclose(q_got, 1.0 - q_rev, **_FTOL)
    assert_allclose(sh_got, sh_rev, **_FTOL)


def test_m1_site_release_marginals_active_complement_boltzmann_symmetry():
    """m1: active-bit complement closure {b, ~b_active} removes the 2x Boltzmann misweighting on multi-clique
    METHOD_CORE_BALL sites (matching exact 2^12 enumeration to < 1e-4) while preserving REF/ALT swap equivariance."""
    k = 12
    codes = (np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1
    cfg = sp.settings()
    gl_het = np.array([0.05, 0.90, 0.05], dtype=np.float64)

    def _exact_k12(gl_arr, w_arr, coh_arr):
        log_joint = np.zeros(1 << k, dtype=np.float64)
        for s in range(len(gl_arr)):
            e = gl_arr[s] / gl_arr[s].sum()
            q0, q2 = float(coh_arr[s, 0]), float(coh_arr[s, 1])
            q1 = max(0.0, 1.0 - q0 - q2)
            q_bg = q2 + 0.5 * q1
            ws = w_arr[s]
            val = np.full(1 << k, ws[k, k] * (q0 * e[0] + q1 * e[1] + q2 * e[2]), dtype=np.float64)
            for i in range(k):
                bi = codes[:, i]
                val += (ws[i, k] + ws[k, i]) * ((1.0 - q_bg) * e[bi] + q_bg * e[bi + 1])
                val += ws[i, i] * e[2 * bi]
                for j in range(i + 1, k):
                    val += (ws[i, j] + ws[j, i]) * e[bi + codes[:, j]]
            log_joint += np.log(np.maximum(val, sp.TINY_LIKELIHOOD))
        p = np.exp(log_joint - log_joint.max())
        p /= p.sum()
        return p @ codes

    for bias_a, bias_b in ((0.5, 0.5), (0.0, 0.5), (0.0, 0.0), (1.0, 0.3)):
        rows_gl, rows_w = [], []
        for base in (0, 6):
            for i in range(6):
                u, v = base + i, base + ((i + 1) % 6)
                for _ in range(2):
                    wm = np.zeros((k + 1, k + 1), dtype=np.float64)
                    wm[u, v] = 1.0
                    rows_w.append(wm)
                    rows_gl.append(gl_het)
        for f_idx, bval in ((0, bias_a), (6, bias_b)):
            e2 = float(np.exp(bval))
            gb = np.array([1.0, 0.5 * (1.0 + e2), e2], dtype=np.float64)
            gb /= gb.sum()
            wm = np.zeros((k + 1, k + 1), dtype=np.float64)
            wm[f_idx, f_idx] = 1.0
            rows_w.append(wm)
            rows_gl.append(gb)
        gl = np.ascontiguousarray(rows_gl, dtype=np.float64)
        w = np.ascontiguousarray(rows_w, dtype=np.float64)
        obs = np.ones(len(gl), dtype=np.bool_)
        coh = np.full((len(gl), 2), 0.25, dtype=np.float64)

        q_got, _, _, _, info_got, _, _ = sp.site_release_marginals(gl, obs, w, coh, cfg)
        q_ex = _exact_k12(gl, w, coh)
        assert info_got[sp.INFO_METHOD] == sp.METHOD_CORE_BALL
        assert info_got[sp.INFO_CORE] == k
        # Eliminates the 0.018..0.029 2x Boltzmann misweighting error (now < 1e-4 vs exact 2^12).
        assert_allclose(q_got, q_ex, rtol=1e-3, atol=1e-4)
        q_rev, _, _, _, _, _, _ = sp.site_release_marginals(
            np.ascontiguousarray(gl[:, ::-1]), obs, w, np.ascontiguousarray(coh[:, ::-1]), cfg
        )
        if bias_a != 0.0 or bias_b == 0.0:
            assert_allclose(q_got, 1.0 - q_rev, **_FTOL)
        else:
            # Eliminates the 5.7e-2 swap violation (residual ~4.4e-5 is pure ball-volume vs single-mode curvature).
            assert_allclose(q_got, 1.0 - q_rev, rtol=1e-3, atol=1e-4)


# ---------------------------------------------------------------------------
# Item 4: release._piece_orientation & transmission_passages zero-copy / chunking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ["C", "F"])
def test_item4_piece_orientation_zero_copy_and_oversized_bin_chunking(monkeypatch, order):
    """_piece_orientation reuses contiguous views (C and F alleles) and chunks oversized single bins."""
    S, B = 5, 6
    site_bin = np.repeat(np.arange(B, dtype=np.int64), 4)
    m = len(site_bin)
    lp = np.zeros((B, S, S), dtype=np.float64)
    lp[:, 0, 1] = 0.96
    lp[:, 1, 0] = 0.04
    alleles = np.array(np.zeros((S, m), dtype=np.int8), order=order)
    alleles[1, :] = 1
    gl = np.tile(np.array([0.02, 1.0, 0.02], dtype=np.float32), (m, 1))
    flips = (np.full((S, m), 0.002), np.full((2, m), -1, dtype=np.int64), np.zeros((2, m)))

    ref = phase_release._piece_orientation(lp, site_bin, alleles, gl, flips, 0.9, 0, B, windowed=False)

    # Full-span contiguous reuse (no copy of alleles or flips).
    seen_ids: list[tuple[bool, bool]] = []
    orig_sp = rk.site_posteriors

    def spy_sp(p, loc, al, g, law, eps, f0, os0, of0, am):
        seen_ids.append((al is alleles, f0 is flips[0]))
        return orig_sp(p, loc, al, g, law, eps, f0, os0, of0, am)

    monkeypatch.setattr(rk, "site_posteriors", spy_sp)
    got_full = phase_release._piece_orientation(lp, site_bin, alleles, gl, flips, 0.9, 0, B, windowed=False)
    assert_array_equal(got_full, ref)
    assert seen_ids == [(True, True)]

    # Strided sub-slice + oversized single bin (> RELEASE_WINDOW) with windowed=False bounds per-call width.
    max_w = 0

    def spy_w(p, loc, al, g, law, eps, f0, os0, of0, am):
        nonlocal max_w
        max_w = max(max_w, int(al.shape[1]))
        return orig_sp(p, loc, al, g, law, eps, f0, os0, of0, am)

    monkeypatch.setattr(rk, "site_posteriors", spy_w)
    monkeypatch.setattr(phase_release, "RELEASE_WINDOW", 3)
    got_sub = phase_release._piece_orientation(lp[1:5], site_bin, alleles, gl, flips, 0.9, 1, 5, windowed=False)
    assert_allclose(got_sub, ref[1:5], **_FTOL)
    assert max_w <= 3


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("cohort_kind", ["ndarray", "none"])
def test_item4_transmission_breaks_zero_copy_and_chunking(monkeypatch, order, cohort_kind):
    """transmission_breaks reuses contiguous full-contig arrays (C/F) and chunks when windowed/non-contiguous."""
    rng = np.random.default_rng(404)
    cfg = PhaseParameters()
    B, S, spb = 10, 4, 6
    site_bin = np.repeat(np.arange(B, dtype=np.int64), spb)
    E = np.zeros((3, S, S, B), dtype=np.float64)
    E[:, 0, 1, :] = 0.0
    E[:, 1, 0, :] = 0.0
    E[:, 0, 0, B // 2] = 0.0
    par = np.array([[-1, -1], [-1, -1], [0, 1]], dtype=np.int64)
    rates = PhaseRates(np.full(B - 1, 0.05), np.full(B - 1, 0.01), np.full(B - 1, 1e-4), np.full(B - 1, 0.5))
    mdl = phase_model.LabelModel(E, par, rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg)
    for b in range(B):
        mdl.X[0, :, b] = [0, 1]
        mdl.X[1, :, b] = [1, 0]
        mdl.X[2, :, b] = [0, 0] if b == B // 2 else [0, 1]
        mdl.V[2, :, b] = [0, 0]
    m = len(site_bin)
    alleles = np.array(rng.integers(0, 2, size=(S, m), dtype=np.int8), order=order)
    gl = np.tile(np.array([0.05, 0.9, 0.05], dtype=np.float32), (m, 1))
    flips = (np.full((S, m), 0.01), np.full((2, m), -1, dtype=np.int64), np.zeros((2, m)))
    coh = np.full((m, 3), 1.0 / 3.0) if cohort_kind == "ndarray" else None
    ctx = phase_release.ReleaseInputs(
        config=cfg, site_bin=site_bin, site_alleles=alleles, site_gl=gl, site_cohort=coh,
        break_bins=(), tie_bins=(), allele_evidence=np.zeros((S, m)), flips=flips[0],
        logit_prior=0.0, robust_epsilon=0.01, excluded=False, windowed=False,
    )

    seen_same: list[bool] = []
    seen_w: list[int] = []
    orig_be = tp_mod._bin_evidence

    def spy_be(labels, bins, al, *rest):
        seen_same.append(al is alleles)
        seen_w.append(int(al.shape[1]))
        return orig_be(labels, bins, al, *rest)

    monkeypatch.setattr(tp_mod, "_bin_evidence", spy_be)
    ref = tp_mod.transmission_breaks(mdl, 2, ctx, flips)
    if cohort_kind == "ndarray":
        assert seen_same == [True]
    seen_w.clear()
    monkeypatch.setattr(tp_mod, "RELEASE_WINDOW", 4)
    got_win = tp_mod.transmission_breaks(mdl, 2, replace(ctx, windowed=True), flips)
    assert got_win == ref
    assert seen_w and all(w <= 4 for w in seen_w)


# ---------------------------------------------------------------------------
# Item 5: release_kernels forward_backward_stream / chain_checkpoints & release.py
# ---------------------------------------------------------------------------


def _build_pedigree_model(seed: int, B: int, S: int = 4, *, f32: bool = False, with_bstay: bool = True):
    rng = np.random.default_rng(seed)
    N = 4  # 0: unlinked parent, 1: gauge (unlinked, no children), 2: linked child (0, -1) w/ child 3, 3: leaf child (2, 0)
    E = rng.normal(-2.0, 1.5, size=(N, S, S, B)).astype(np.float32 if f32 else np.float64)
    E = 0.5 * (E + np.swapaxes(E, 1, 2))
    par = np.array([[-1, -1], [-1, -1], [0, -1], [2, 0]], dtype=np.int64)
    rates = PhaseRates(np.full(B - 1, 0.08), np.full(B - 1, 0.02), np.full(B - 1, 0.01), np.full(B - 1, 0.4))
    cfg = PhaseParameters()
    mdl = phase_model.LabelModel(E, par, rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg)
    for n in range(N):
        mdl.X[n, 0] = rng.integers(0, S, size=B)
        mdl.X[n, 1] = rng.integers(0, S, size=B)
        for k in (0, 1):
            if par[n, k] >= 0:
                mdl.V[n, k] = rng.integers(0, 3, size=B, dtype=np.int8)
    if not with_bstay:
        mdl.bstay = None
    return mdl


@pytest.mark.parametrize("B", [1, 7, 19])
@pytest.mark.parametrize("f32", [False, True])
@pytest.mark.parametrize("with_bstay", [False, True])
def test_item5_forward_backward_stream_and_chain_checkpoints_parity(B, f32, with_bstay):
    """forward_backward_stream and chain_checkpoints + _CheckpointedChain match dense kernels."""
    mdl = _build_pedigree_model(500 + B + int(f32), B, S=4, f32=f32, with_bstay=with_bstay)
    for n in range(4):
        tables = phase_release.release_tables(mdl, n)
        em, T0, T1, TG = tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition
        kinds = tables.kinds
        alpha_r, beta_r = rk.chain_messages(em, T0, T1, TG)
        post_r = rk.posterior_bins(alpha_r, beta_r)
        gp_r = phase_release.label_pair_posterior(post_r, tables.labels0, tables.labels1, mdl.S)
        ch_r = np.full((2, 2, B), np.nan)
        for k in (0, 1):
            if kinds[k] == 1:
                src = post_r.sum(axis=2 - k)
                ch_r[k, 0] = src[:, 0]
                ch_r[k, 1] = src[:, 1]

        gp_s, ch_s = rk.forward_backward_stream(
            n, kinds, mdl.parents(n), mdl.E, mdl.X, mdl.V, mdl.par,
            mdl.release_desc[n], mdl.child_tracks[n], np.full_like(mdl.mark, -1),
            mdl.S, mdl.lstay, mdl.lmove, mdl.mstay, mdl.mmove,
            mdl.ain, mdl.astay, mdl.bout, mdl.init_copy, mdl.init_bottom, mdl.ldest,
            True, mdl.bstay,
        )
        assert_allclose(gp_s, gp_r, **_FTOL)
        assert_allclose(ch_s, ch_r, equal_nan=True, **_FTOL)

        chk_a, chk_b, post_c, stride = rk.chain_checkpoints(em, T0, T1, TG)
        assert_allclose(post_c, post_r, **_FTOL)
        cc = phase_release._CheckpointedChain(chk_a, chk_b, int(stride), em, T0, T1, TG)
        cur = cc.cursor()
        for b in (0, B // 2, B - 1):
            assert_allclose(cur.alpha_at(b), alpha_r[b], **_FTOL)
            assert_allclose(cur.beta_at(b), beta_r[b], **_FTOL)
        assert_allclose(cur.alpha_slice(0, B), alpha_r, **_FTOL)
        assert_allclose(cur.beta_slice(0, B), beta_r, **_FTOL)


def test_item5_release_sample_checkpointed_vs_dense_with_threads(monkeypatch):
    """release_sample_with_refine matches dense when checkpointing & streaming are forced (incl. map_work)."""
    B, S, spb = 18, 4, 4
    mdl = _build_pedigree_model(555, B, S=S)
    rng = np.random.default_rng(556)
    m = B * spb
    site_bin = np.repeat(np.arange(B, dtype=np.int64), spb)
    alleles = rng.integers(0, 2, size=(S, m), dtype=np.int8)
    alleles[-1, :] = -1
    gl = rng.uniform(0.01, 1.0, size=(m, 3)).astype(np.float32)
    flips0 = rng.uniform(0.0, 0.05, size=(S, m))
    cohort = np.full((m, 3), 1.0 / 3.0)
    cfg = PhaseParameters()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for n in range(4):
            ctx = phase_release.ReleaseInputs(
                config=cfg, site_bin=site_bin, site_alleles=alleles, site_gl=gl, site_cohort=cohort,
                break_bins=(6, 12), tie_bins=(6,), allele_evidence=np.zeros((S, m)), flips=flips0,
                logit_prior=0.0, robust_epsilon=0.01, excluded=False, windowed=False, scores=True, chain=True,
            )
            monkeypatch.setattr(phase_release, "_CHAIN_CHECKPOINT_MIN_B", 10_000)
            monkeypatch.setattr(phase_release, "_PAIR_DOM_CHUNK", 10_000)
            ref, _ = phase_release.release_sample_with_refine(mdl, n, ctx, refine=None)

            monkeypatch.setattr(phase_release, "_CHAIN_CHECKPOINT_MIN_B", 3)
            monkeypatch.setattr(phase_release, "_PAIR_DOM_CHUNK", 4)
            got, _ = phase_release.release_sample_with_refine(mdl, n, ctx, refine=None, map_work=pool.map)

            assert_array_equal(got.calls, ref.calls)
            assert_array_equal(got.undetermined, ref.undetermined)
            assert got.set_breaks == ref.set_breaks
            assert_allclose(got.scores, ref.scores, equal_nan=True, **_F32_TOL)
            assert_allclose(got.chain, ref.chain, equal_nan=True, **_FTOL)


# ---------------------------------------------------------------------------
# Item 6: site_error, kernels (block_viterbi, pairing_child_scores), read_emissions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("broadcast_coh", [False, True])
@pytest.mark.parametrize("overlapping", [False, True])
def test_item6_site_error_sample_chunked_parity(monkeypatch, broadcast_coh, overlapping):
    """Sample-chunked _project, _score, and fit_site_error match full-N execution (incl. ineligible chunks)."""
    rng = np.random.default_rng(601 + int(broadcast_coh) + 2 * int(overlapping))
    N, L, K, B, P = 15, 24, 3, 6, 4
    positions = np.arange(100, 100 + L * 10, 10, dtype=np.int64)

    def _make_comp(lo_idx, hi_idx, c_seed):
        cr = np.random.default_rng(c_seed)
        pos_c = positions[lo_idx:hi_idx]
        edges = np.linspace(pos_c[0], pos_c[-1] + 1, B + 1, dtype=np.int64)
        released = cr.integers(0, 2, size=(K, len(pos_c)), dtype=np.int8)
        ps = cr.integers(0, K, size=(N, B, P, 2), dtype=np.int16)
        pm = cr.dirichlet(np.ones(P + 1), size=(N, B))[:, :, :P]
        elig_c = cr.random(N) > 0.2
        states = SimpleNamespace(n_states=K + 1, classes=tuple((i,) for i in range(K)))
        return SimpleNamespace(
            panel=SimpleNamespace(positions=pos_c, released=released),
            bins=SimpleNamespace(n_bins=B, edges=edges),
            states=states, pair_states=ps, pair_masses=pm, eligible=elig_c,
        )

    comps = (_make_comp(0, 16, 1), _make_comp(10, L, 2)) if overlapping else (_make_comp(0, 12, 1), _make_comp(12, L, 2))
    painting = SimpleNamespace(
        sample_ids=tuple(f"s{i}" for i in range(N)),
        components=comps, robustness_epsilon=0.02, allele_misread=0.003,
    )
    counts = rng.integers(0, 8, size=(N, L, 2), dtype=np.int32)
    cohort = (
        np.broadcast_to(np.array([[[0.4, 0.2]]]), (1, L, 2)).copy()
        if broadcast_coh
        else np.tile(np.array([0.35, 0.25]), (N, L, 1))
    )
    eligible = np.ones(N, dtype=bool)
    eligible[3:6] = False  # whole chunk ineligible when chunk=3
    read_model = SimpleNamespace(
        error_and_heterozygote=lambda: (np.full(N, 0.005), np.full(N, 0.5)),
        heterozygote_inverse_concentration=0.02,
    )
    params = PhaseParameters()
    miss = rng.uniform(-0.05, 0.05, size=L)

    monkeypatch.setattr(se_mod, "_SITE_ERROR_SAMPLE_CHUNK", 10_000)
    w_ref, r_ref = se_mod._project(painting, positions)
    fit_ref = se_mod.fit_site_error(painting, positions, counts, cohort, eligible, read_model, params, map, miss=miss)

    monkeypatch.setattr(se_mod, "_SITE_ERROR_SAMPLE_CHUNK", 3)
    w_got, r_got = se_mod._project(painting, positions)
    fit_got = se_mod.fit_site_error(painting, positions, counts, cohort, eligible, read_model, params, map, miss=miss)

    assert r_got == r_ref
    assert_allclose(w_got, w_ref, **_FTOL)
    assert_array_equal(fit_got.direction, fit_ref.direction)
    assert_allclose(fit_got.rate, fit_ref.rate, **_FTOL)
    assert_allclose(fit_got.probability, fit_ref.probability, **_FTOL)
    assert_allclose(fit_got.prevalence, fit_ref.prevalence, **_FTOL)
    assert_allclose(fit_got.gain, fit_ref.gain, **_FTOL)


@pytest.mark.parametrize("B", [4, 7, 16, 25])
@pytest.mark.parametrize("rev", [False, True])
@pytest.mark.parametrize("f32", [False, True])
@pytest.mark.parametrize("with_bstay", [False, True])
def test_item6_block_viterbi_checkpointed_parity(B, rev, f32, with_bstay):
    """Checkpointed _block_viterbi_core matches dense backpointers exactly across G=1/2, rev, f32/f64, bstay."""
    mdl = _build_pedigree_model(620 + B + int(rev) + 2 * int(f32), B, S=4, f32=f32, with_bstay=with_bstay)
    for n in range(4):
        kinds = mdl.kinds(n)
        cur = mdl._current(n, kinds)
        args = (
            n, kinds, mdl.parents(n), mdl.E, mdl.X, mdl.V, mdl.par, mdl.desc[n], mdl.child_tracks[n],
            np.full_like(mdl.mark, -1), mdl.S, mdl.lstay, mdl.lmove, mdl.mstay, mdl.mmove,
            mdl.ain, mdl.astay, mdl.bout, mdl.init_copy, mdl.init_bottom, mdl.ldest,
            cur[0], cur[1], 1e-9, rev, mdl.bstay,
        )
        p0_r, p1_r, gp_r, b_r = pk._block_viterbi_core(*args, np.int64(1 << 30))
        p0_g, p1_g, gp_g, b_g = pk._block_viterbi_core(*args, np.int64(16))
        assert_array_equal(p0_g, p0_r)
        assert_array_equal(p1_g, p1_r)
        assert_array_equal(gp_g, gp_r)
        assert_allclose(b_g, b_r, **_FTOL)


@pytest.mark.parametrize("cands_list", [[1, 2, 3, 7, 15, 24], [2, 20], list(range(1, 25))])
@pytest.mark.parametrize("f32", [False, True])
@pytest.mark.parametrize("swaps", [(True, False), (False, True), (True, True)])
def test_item6_pairing_child_scores_checkpointed_parity(cands_list, f32, swaps):
    """Checkpointed _pairing_child_scores_core matches dense fwd_pred exactly."""
    B = 26
    mdl = _build_pedigree_model(660 + int(f32), B, S=4, f32=f32, with_bstay=True)
    c_arr = np.asarray(cands_list, dtype=np.int64)
    for n in (2, 3):  # n=2 has G=2 (child 3), n=3 has G=1 (leaf)
        kinds = mdl.kinds(n)
        cur = mdl._current(n, kinds)
        args = (
            n, kinds, mdl.parents(n), swaps[0], swaps[1], c_arr, mdl.E, mdl.X, mdl.V, mdl.par,
            mdl.desc[n], mdl.child_tracks[n], np.full_like(mdl.mark, -1), mdl.S,
            mdl.lstay, mdl.lmove, mdl.mstay, mdl.mmove, mdl.ain, mdl.astay, mdl.bout,
            mdl.init_copy, mdl.init_bottom, mdl.ldest, cur[0], cur[1], mdl.bstay,
        )
        d_r, v_r = pk._pairing_child_scores_core(*args, np.int64(1 << 30))
        d_g, v_g = pk._pairing_child_scores_core(*args, np.int64(16))
        assert_array_equal(v_g, v_r)
        assert_allclose(d_g, d_r, **_FTOL)


def _reference_coherent_exact_vec(
    emissions, active, starts, stops, first, second, alt_T, transition_own, law_own, chain_trans,
    kappa_own, r_ref, r_alt, loss_site, seen, gl, cohort, epsilon, allele_misread,
    survival, foreign_depth, initial, weight, pi_d, miss, foreign_het_shift,
):
    """Simple reference using the original two-pass bin_R buffer per bin."""
    from haplotype_reconstruction.science.painting.api import configuration_weights
    from haplotype_reconstruction.science.shared.observation import misread_ordered
    from haplotype_reconstruction.science.phase.parameters import IMPOSSIBLE_LOG_WEIGHT

    out = emissions.copy()
    W = initial.shape[1]
    C = W - 1
    D = len(pi_d)
    named = D - 1
    entry_t = max(0, int(starts[0]) - 1)
    om_e = 1.0 - epsilon
    for loc_i, s in enumerate(active):
        for p in range(len(first)):
            x, y = int(first[p]), int(second[p])
            same = (x == y) and (x < named)
            m = float(foreign_depth[loc_i])
            p0, p1 = np.exp(-m), -np.expm1(-m)
            has_for = m > 0.0
            a_own = p0 * law_own[entry_t, loc_i].copy()
            a_for = p1 * pi_d.copy()
            inc_v = initial[loc_i].copy()
            any_temper = bool(np.any(weight[loc_i] != 1.0))
            for b in range(len(starts)):
                b0, b1 = int(starts[b]), int(stops[b])
                blen = b1 - b0
                bin_R = np.empty((blen, W), dtype=np.float64)
                ll_untemp = 0.0
                for off in range(blen):
                    t = b0 + off
                    phi = float(survival[loc_i, t])
                    qv = np.exp(-m * (1.0 - phi))
                    p01v = -np.expm1(-m * (1.0 - phi))
                    lv = p0 * (p01v / p1) if has_for else 1.0 - phi
                    ps = -np.expm1(-m * phi) / p1 if has_for else 0.0
                    pf = max(0.0, (1.0 - lv) - ps)
                    so, sf = a_own.sum(), a_for.sum()
                    a_own = qv * (a_own @ transition_own[t, loc_i]) + lv * sf * law_own[t, loc_i]
                    a_for = ps * a_for + (p01v * so + pf * sf) * pi_d
                    pft = a_for.sum()
                    if not seen[loc_i, t]:
                        bin_R[off, :] = 1.0
                        continue
                    g0, g1, g2 = gl[loc_i, t]
                    bg = cohort[loc_i, t]
                    w00, w01, w10, w11 = misread_ordered(*configuration_weights(alt_T[t, x], alt_T[t, y], same), allele_misread)
                    mixed = om_e * (w00 * g0 + (w01 + w10) * g1 + w11 * g2) + epsilon * bg
                    if mixed <= 0.0:
                        bin_R[off, :C] = 1.0
                        bin_R[off, C] = 1.0 if has_for else 0.0
                        continue
                    for c in range(C):
                        num = w00 * g0 * kappa_own[loc_i, t, 0, c] + (w01 * kappa_own[loc_i, t, 1, c] + w10 * kappa_own[loc_i, t, 2, c]) * g1 + w11 * g2 * kappa_own[loc_i, t, 3, c]
                        rc = (om_e * num + epsilon * bg) / mixed
                        bin_R[off, c] = rc
                        a_own[c] *= rc
                    if not has_for:
                        bin_R[off, C] = 0.0
                    else:
                        assert not foreign_het_shift
                        num_r = w00 * g0 * r_ref[loc_i, t, 0] + (w01 * r_ref[loc_i, t, 1] + w10 * r_ref[loc_i, t, 2]) * g1 + w11 * g2 * r_ref[loc_i, t, 3]
                        num_a = w00 * g0 * r_alt[loc_i, t, 0] + (w01 * r_alt[loc_i, t, 1] + w10 * r_alt[loc_i, t, 2]) * g1 + w11 * g2 * r_alt[loc_i, t, 3]
                        rr = (om_e * num_r + epsilon * bg) / mixed
                        ra = (om_e * num_a + epsilon * bg) / mixed
                        a_for = a_for * (alt_T[t] * ra + (1.0 - alt_T[t]) * rr)
                        bin_R[off, C] = a_for.sum() / pft if pft > 0 else alt_T[t, named] * ra + (1.0 - alt_T[t, named]) * rr
                    tot = a_own.sum() + a_for.sum()
                    if tot > 0:
                        ll_untemp += np.log(tot)
                        a_own /= tot
                        a_for /= tot
                    else:
                        a_own = p0 * law_own[t, loc_i].copy()
                        a_for = p1 * pi_d.copy()
                wv = float(weight[loc_i, b])
                cur_v = inc_v.copy()
                lg_inc = 0.0
                for off in range(blen):
                    t = b0 + off
                    rv = bin_R[off]
                    wj = rv if wv == 1.0 else np.where(rv > 0.0, rv ** wv, 0.0)
                    cur_v = (cur_v @ chain_trans[t, loc_i]) * wj
                    top = cur_v.max()
                    if top == 0.0:
                        cur_v[:] = 0.0
                        lg_inc = -np.inf
                        break
                    if top < 1e-100 or top > 1e100 or off + 1 == blen:
                        lg_inc += np.log(top)
                        cur_v /= top
                mass_inc = cur_v.sum()
                sc = IMPOSSIBLE_LOG_WEIGHT
                if mass_inc > 0.0:
                    log_inc = lg_inc + np.log(mass_inc)
                    inc_v = cur_v / mass_inc
                    sc = max(IMPOSSIBLE_LOG_WEIGHT, float(out[s, x, y, b]) + (log_inc if not any_temper else wv * ll_untemp))
                out[s, x, y, b] = sc
                out[s, y, x, b] = sc
    return out


@pytest.mark.parametrize("any_temper", [False, True])
@pytest.mark.parametrize("has_for", [False, True])
@pytest.mark.parametrize("dead_chain", [False, True])
def test_item6_coherent_project_exact_vec_fused_streaming(any_temper, has_for, dead_chain):
    """Fused cur_R in _coherent_project_exact_vec matches two-pass bin_R reference (incl. unseen, mixed<=0, empty bin, dead chain)."""
    rng = np.random.default_rng(701 + int(any_temper) + 2 * int(has_for) + 4 * int(dead_chain))
    n_act, T, C, D = 2, 14, 3, 4
    W = C + 1
    starts = np.array([0, 5, 5, 10], dtype=np.int64)  # includes empty bin [5, 5)
    stops = np.array([5, 5, 10, 14], dtype=np.int64)
    n_bins = len(starts)
    first = np.array([0, 0, 1], dtype=np.int64)
    second = np.array([0, 1, 2], dtype=np.int64)
    active = np.array([0, 1], dtype=np.int64)
    em_in = rng.normal(-1.0, 0.5, size=(n_act, D, D, n_bins))
    em_in = np.ascontiguousarray(0.5 * (em_in + np.swapaxes(em_in, 1, 2)))
    alt_T = rng.uniform(0.05, 0.95, size=(T, D))
    tr_own = rng.dirichlet(np.ones(C), size=(T, n_act, C))
    law_own = rng.dirichlet(np.ones(C), size=(T, n_act))
    ch_tr = rng.dirichlet(np.ones(W), size=(T, n_act, W))
    if dead_chain:
        ch_tr[7, 0, :, :] = 0.0
    kappa_own = rng.uniform(0.2, 2.0, size=(n_act, T, 4, C))
    r_ref = rng.uniform(0.2, 2.0, size=(n_act, T, 4))
    r_alt = rng.uniform(0.2, 2.0, size=(n_act, T, 4))
    loss_site = rng.uniform(0.0, 0.2, size=(n_act, T))
    seen = np.ones((n_act, T), dtype=np.bool_)
    seen[0, 2] = False
    gl = rng.uniform(0.05, 1.0, size=(n_act, T, 3))
    cohort = rng.uniform(0.1, 0.5, size=(n_act, T))
    # Force mixed <= 0 at (1, 11) with epsilon == 0.
    eps = 0.0
    gl[1, 11] = 0.0
    cohort[1, 11] = 0.0
    survival = rng.uniform(0.5, 0.95, size=(n_act, T))
    f_depth = np.array([0.3, 0.0] if has_for else [0.0, 0.0], dtype=np.float64)
    initial = rng.dirichlet(np.ones(W), size=n_act)
    weight = np.full((n_act, n_bins), 0.7 if any_temper else 1.0, dtype=np.float64)
    pi_d = rng.dirichlet(np.ones(D))
    miss = np.zeros(T, dtype=np.float64)

    ref = _reference_coherent_exact_vec(
        em_in, active, starts, stops, first, second, alt_T, tr_own, law_own, ch_tr,
        kappa_own, r_ref, r_alt, loss_site, seen, gl, cohort, eps, 0.002,
        survival, f_depth, initial, weight, pi_d, miss, False,
    )
    got = em_in.copy()
    re_mod._coherent_project_exact_vec(
        got, active, starts, stops, first, second, alt_T, tr_own, law_own, ch_tr,
        kappa_own, r_ref, r_alt, loss_site, seen, gl, cohort, eps, 0.002,
        survival, f_depth, initial, weight, pi_d, miss, False,
    )
    assert_allclose(got, ref, **_FTOL)


# ---------------------------------------------------------------------------
# ADV47-04-01..08, ADV47-08-03, ADV47-08-07 regressions
# ---------------------------------------------------------------------------


def _base_mmap(arr: np.ndarray):
    import mmap

    owner: object = arr
    while isinstance(owner, (np.ndarray, memoryview)):
        owner = owner.base if isinstance(owner, np.ndarray) else owner.obj
    return owner if isinstance(owner, mmap.mmap) else None


@pytest.mark.parametrize("bad_kind", ["neg", "neg_guard", "nan"])
def test_adv47_04_01_normalize_bin_posterior_zeroes_degenerate_buffer(bad_kind):
    """_normalize_bin_posterior zeroes post_b on m_max <= _NEG_GUARD and all-NaN (no stale or garbage values)."""
    n0, n1, G = 4, 5, 2
    alpha_ok = np.zeros((n0, n1, G), dtype=np.float64)
    beta_ok = np.zeros((n0, n1, G), dtype=np.float64)
    post_b = np.full((n0, n1), 999.0, dtype=np.float64)
    post_b[0, 1] = np.nan
    post_b[1, 2] = np.inf

    val = rk.NEG if bad_kind == "neg" else (rk._NEG_GUARD if bad_kind == "neg_guard" else np.nan)
    alpha_bad = np.full((n0, n1, G), val, dtype=np.float64)
    beta_bad = np.zeros((n0, n1, G), dtype=np.float64)

    # First-bin poisoned buffer -> exact zeros by construction.
    rk._normalize_bin_posterior(alpha_bad, beta_bad, post_b)
    assert_array_equal(post_b, np.zeros((n0, n1), dtype=np.float64))

    # Populate with a valid bin (simulating b + 1), then call on degenerate bin b < B - 1 -> no stale reuse.
    rk._normalize_bin_posterior(alpha_ok, beta_ok, post_b)
    assert float(post_b.sum()) > 0.5
    rk._normalize_bin_posterior(alpha_bad, beta_bad, post_b)
    assert_array_equal(post_b, np.zeros((n0, n1), dtype=np.float64))


@pytest.mark.parametrize("deg_bin", [11, 5])
@pytest.mark.parametrize("deg_val", [rk.NEG, np.nan])
def test_adv47_04_01_forward_backward_stream_degenerate_bin_parity(deg_bin, deg_val):
    """forward_backward_stream matches forward_backward + label_pair_posterior with exact 0.0 on degenerate bins."""
    B, S = 12, 4
    mdl = _build_pedigree_model(4701 + deg_bin, B, S=S, f32=False)
    for n in range(4):
        mdl.E[n, :, :, deg_bin] = deg_val
        tables = phase_release.release_tables(mdl, n)
        em, T0, T1, TG = tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition
        kinds = tables.kinds
        post_r = rk.forward_backward(em, T0, T1, TG, -1, np.ones((1, 1), dtype=np.bool_))
        gp_r = phase_release.label_pair_posterior(post_r, tables.labels0, tables.labels1, S)
        ch_r = np.full((2, 2, B), np.nan)
        for k in (0, 1):
            if kinds[k] == 1:
                src = post_r.sum(axis=2 - k)
                ch_r[k, 0] = src[:, 0]
                ch_r[k, 1] = src[:, 1]

        gp_s, ch_s = rk.forward_backward_stream(
            n, kinds, mdl.parents(n), mdl.E, mdl.X, mdl.V, mdl.par,
            mdl.release_desc[n], mdl.child_tracks[n], np.full_like(mdl.mark, -1),
            S, mdl.lstay, mdl.lmove, mdl.mstay, mdl.mmove,
            mdl.ain, mdl.astay, mdl.bout, mdl.init_copy, mdl.init_bottom, mdl.ldest,
            True, mdl.bstay,
        )
        # Exact zero-fill on degenerate bins (no stale/uninitialized floats or NaNs).
        assert_array_equal(gp_s[deg_bin], np.zeros((S, S), dtype=np.float64))
        assert_allclose(gp_s, gp_r, **_FTOL)
        assert_allclose(ch_s, ch_r, equal_nan=True, **_FTOL)
        for k in (0, 1):
            if kinds[k] == 1:
                assert_array_equal(ch_s[k, :, deg_bin], np.zeros(2, dtype=np.float64))


def test_adv47_04_02_stream_batch_buf_file_backed_and_scores_dropped(tmp_path):
    """Pending memo batch_buf arrays spill via allocate + discard_pages, and phase_contig drops scores even with memo."""
    from haplotype_reconstruction.stages.phase.records import PhaseMemo
    from haplotype_reconstruction.store.container import CheckpointFile
    from haplotype_reconstruction.store.mapped import discard_pages, mapped_array
    from tests.methods.phase import _fp_builders as fb

    rng = np.random.default_rng(4702)
    ped = np.array([[-1, -1], [0, 2], [-1, -1], [0, 2]], dtype=np.int64)  # waves interleaved in batch 0 & 1 (batch=2)
    inputs, _ = fb.component(rng, K=3, bins=6, sites_per_bin=5, pedigree=ped)
    obs = inputs.observations
    params = PhaseParameters()
    ref = comp_mod.phase_contig(inputs.contig, obs.sample_ids, obs.positions, (inputs,), params, inputs.pedigree)

    evicted_count = [0]
    alloc_shapes: list[tuple[tuple[int, ...], str]] = []

    def _alloc(shape, fill, *, dtype):
        alloc_shapes.append((tuple(shape), str(np.dtype(dtype))))
        return mapped_array(shape, dtype, fill, root=tmp_path)

    def _evict(arr):
        if _base_mmap(arr) is not None:
            evicted_count[0] += 1
        discard_pages(arr)

    spilled_entries = [0]
    seen_scores: list[object] = []

    class _SpyMemo(PhaseMemo):
        def save(self, unit, value):
            if unit[1] == "release":
                for per_solve in value:
                    for rel in per_solve:
                        seen_scores.append(rel.scores)
                        if _base_mmap(rel.calls) is not None and _base_mmap(rel.undetermined) is not None:
                            spilled_entries[0] += 1
            super().save(unit, value)

    ckpt = CheckpointFile(tmp_path / "adv02.ckpt", name=inputs.contig, kind="contig")
    memo = _SpyMemo(ckpt, SimpleNamespace(identity="adv47-04-02"))
    # Even when caller passes scores=True (default), phase_contig must force scores=False for consistency & RAM.
    ws = comp_mod.PhaseWorkspace(memo=memo, release_batch=2, scores=True, discard_pages=_evict)
    got = comp_mod.phase_contig(
        inputs.contig, obs.sample_ids, obs.positions, (inputs,), params, inputs.pedigree, ws, allocate=_alloc,
    )
    assert_array_equal(got.calls, ref.calls)
    assert_array_equal(got.frame_undetermined, ref.frame_undetermined)
    assert_array_equal(got.phase_breaks, ref.phase_breaks)
    assert seen_scores and all(s is None for s in seen_scores)
    # 2 batches of 2 samples x 2 solves = 4 entries/batch; at least 3/batch spill (last completes directly).
    assert spilled_entries[0] >= 6
    assert evicted_count[0] >= 6
    assert any(dt == "uint8" for _, dt in alloc_shapes)


def test_adv47_04_03_zone_chunk_budget_alignment_and_gauge_collapse(monkeypatch):
    """chunk_limit obeys _ZONE_CHUNK_BYTES, release_sites aligns to chunk grid, and lazy zones collapse gauge + drop joint_g_bin."""
    assert sr_mod._ZONE_CHUNK_BYTES == 16 << 20
    assert sr_mod._ZONE_CHUNK_SITES == 16_384

    # 1. Byte budget formula at K=30 (S=31, n0=n1=33): out_g=2 -> 962 (<= 16 MiB), out_g=1 -> 1925 (<= 16 MiB).
    assert 962 * 33 * 33 * 2 * 8 <= sr_mod._ZONE_CHUNK_BYTES
    assert 1925 * 33 * 33 * 1 * 8 <= sr_mod._ZONE_CHUNK_BYTES

    rng = np.random.default_rng(4703)
    B, spb, S = 6, 5, 3
    L = B * spb
    par = np.array([[-1, -1], [-1, -1], [0, 1], [2, -1]], dtype=np.int64)
    E = rng.normal(-2.0, 0.8, size=(4, S, S, B))
    d_m = 0.01
    r_m = float(0.5 * (-np.expm1(-2.0 * d_m)))
    rates = PhaseRates(np.full(B - 1, r_m), np.full(B - 1, r_m), np.full(B - 1, 1e-5), np.full(B - 1, 0.02))
    cfg = PhaseParameters(set_posterior=0.95, phase_posterior=0.95)
    mdl = phase_model.LabelModel(E, par, rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg)
    mdl.X[0, 0], mdl.X[0, 1] = [0, 0, 1, 1, 0, 0], [1, 1, 2, 2, 1, 1]
    mdl.X[1, 0], mdl.X[1, 1] = [0, 0, 0, 0, 0, 0], [2, 2, 2, 2, 2, 2]
    mdl.V[2, 0], mdl.V[2, 1] = [0, 0, 0, 1, 1, 1], [0, 1, 1, 1, 0, 0]
    mdl.V[3, 0], mdl.X[3, 1] = [0, 0, 1, 1, 0, 0], [1, 1, 0, 0, 2, 2]
    mdl.propagate(mdl.desc[0])

    sb = np.repeat(np.arange(B, dtype=np.int64), spb)
    alleles = np.ascontiguousarray(rng.integers(0, 2, size=(S, L), dtype=np.int8))
    gl = np.ascontiguousarray(rng.uniform(0.05, 1.0, size=(L, 3)).astype(np.float32))
    coh = np.full((L, 3), 1.0 / 3.0, dtype=np.float64)
    flips = (rng.uniform(0.0, 0.02, size=(S, L)), np.full((2, L), -1, dtype=np.int64), np.zeros((2, L)))
    base_ref = sr_mod.SwitchRefineContext(
        site_pos=np.arange(1, L + 1, dtype=np.int64) * 5000,
        site_cum_morgans=np.linspace(0.0, (B - 1) * d_m, L),
        bin_distance_morgans=np.full(B - 1, d_m),
        protected=(),
        bin_first=np.arange(0, L, spb, dtype=np.int64),
        bin_last=np.arange(spb, L + 1, spb, dtype=np.int64),
        bin_de=np.ones(B, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        return_parent_state=True,
    )

    def _collect_closure_objects(fn):
        seen: set[int] = set()
        out: list[object] = []
        stack = [fn]
        while stack:
            cur = stack.pop()
            if id(cur) in seen:
                continue
            seen.add(id(cur))
            out.append(cur)
            closure = getattr(cur, "__closure__", None)
            if closure:
                for cell in closure:
                    try:
                        stack.append(cell.cell_contents)
                    except ValueError:
                        pass
            defaults = getattr(cur, "__defaults__", None)
            if defaults:
                stack.extend(defaults)
            if isinstance(cur, (list, tuple)):
                stack.extend(cur)
            elif isinstance(cur, dict):
                stack.extend(cur.values())
        return out

    # Byte budget governs chunk_limit when zone_chunk_sites is None: for sample 2 (n0=n1=5, G=2, out_g=2),
    # 5 * 5 * 2 * 8 = 400 B/site -> budget=2000 gives chunk_limit=5.
    t0 = phase_release.release_tables(mdl, 0)
    a0, b0 = rk.chain_messages(t0.emissions, t0.transition0, t0.transition1, t0.gauge_transition)
    pb0 = rk.posterior_bins(a0, b0)
    gp0 = phase_release.label_pair_posterior(pb0, t0.labels0, t0.labels1, S)
    _, z0_ref, ps0_ref = sr_mod.refine_sample_posteriors(
        mdl, 0, t0, a0, b0, pb0, gp0, flips, sb, alleles, gl, coh, 1e-4, 0.01, base_ref, zone_chunk_sites=10_000,
    )
    with monkeypatch.context() as mp:
        # Unlinked sample 0: n0=n1=3, out_g=2 -> 144 B/site; budget 1008 -> chunk_limit=7.
        mp.setattr(sr_mod, "_ZONE_CHUNK_BYTES", 1008)
        _, z0_lazy, ps0_lazy = sr_mod.refine_sample_posteriors(
            mdl, 0, t0, a0, b0, pb0, gp0, flips, sb, alleles, gl, coh, 1e-4, 0.01, base_ref, lazy_zones=True,
        )
    assert z0_lazy and isinstance(z0_lazy[0][2], sr_mod._ChunkedZonePosterior)
    assert z0_lazy[0][2].chunk_size == 7
    runners0 = [o for o in _collect_closure_objects(z0_lazy[0][2]._eval_fn) if isinstance(o, sr_mod._ChunkedZoneRunner)]
    assert runners0 and all(r.collapse_gauge and r.out_g == 1 for r in runners0)
    assert_allclose(z0_lazy[0][2][:], z0_ref[0][2], **_FTOL)
    assert ps0_lazy is not None and ps0_ref is not None
    assert_allclose(ps0_lazy.bin_hom0, ps0_ref.bin_hom0, **_FTOL)

    # Linked parent sample 2 (G=2, need_gauge_cf=True): verify own_runners collapsed, joint_g_bin dropped,
    # and _ZONE_CHUNK_BYTES sets chunk_size=5 (400 B/site * 5 = 2000).
    t2 = phase_release.release_tables(mdl, 2)
    a2, b2 = rk.chain_messages(t2.emissions, t2.transition0, t2.transition1, t2.gauge_transition)
    pb2 = rk.posterior_bins(a2, b2)
    gp2 = phase_release.label_pair_posterior(pb2, t2.labels0, t2.labels1, S)
    ref2 = replace(base_ref, parent_states=(ps0_ref, None), return_parent_state=True)
    _, z2_ref, ps2_ref = sr_mod.refine_sample_posteriors(
        mdl, 2, t2, a2, b2, pb2, gp2, flips, sb, alleles, gl, coh, 1e-4, 0.01, ref2, zone_chunk_sites=10_000,
    )
    with monkeypatch.context() as mp:
        mp.setattr(sr_mod, "_ZONE_CHUNK_BYTES", 2000)
        _, z2_lazy, ps2_lazy = sr_mod.refine_sample_posteriors(
            mdl, 2, t2, a2, b2, pb2, gp2, flips, sb, alleles, gl, coh, 1e-4, 0.01, ref2, lazy_zones=True,
        )
    assert z2_lazy and isinstance(z2_lazy[0][2], sr_mod._ChunkedZonePosterior)
    assert z2_lazy[0][2].chunk_size == 5
    objs2 = _collect_closure_objects(z2_lazy[0][2]._eval_fn)
    runners2 = [o for o in objs2 if isinstance(o, sr_mod._ChunkedZoneRunner)]
    assert runners2 and all(r.collapse_gauge and r.out_g == 1 for r in runners2)
    # joint_g_bin has shape (B, 5, 5, 2) and must not remain referenced in the lazy closure (child_em_site is on runner).
    comb_fn = next(o for o in objs2 if callable(o) and getattr(o, "__name__", "") == "_eval_comb_slice")
    comb_cells = dict(zip(comb_fn.__code__.co_freevars, (c.cell_contents for c in comb_fn.__closure__), strict=True))
    assert comb_cells["joint_g_bin"] is None
    assert comb_cells["need_gauge_cf"] is False
    assert comb_cells["own_post_g_by_bin"] == {}
    # ADV47-04-04: direct _eval_comb_slice with abs_hi <= abs_lo returns empty (0, S, S) without ValueError.
    assert comb_fn(5, 2).shape == (0, S, S)
    assert comb_fn(5, 5).shape == (0, S, S)
    assert_allclose(z2_lazy[0][2][:], z2_ref[0][2], **_FTOL)
    for bk in ps2_ref.site_hom:
        assert_allclose(ps2_lazy.site_hom[bk][0], ps2_ref.site_hom[bk][0], **_FTOL)
        assert_allclose(ps2_lazy.site_hom[bk][1], ps2_ref.site_hom[bk][1], **_FTOL)

    # Also exercise own_post_g_by_bin collapse (not use_chunked_own, total_comb_sites > chunk_limit) via a par_zone-only bin.
    mdl.V[2, 0] = 0
    mdl.V[2, 1] = 0
    t2b = phase_release.release_tables(mdl, 2)
    a2b, b2b = rk.chain_messages(t2b.emissions, t2b.transition0, t2b.transition1, t2b.gauge_transition)
    pb2b = rk.posterior_bins(a2b, b2b)
    gp2b = phase_release.label_pair_posterior(pb2b, t2b.labels0, t2b.labels1, S)
    _, z2b_ref, _ = sr_mod.refine_sample_posteriors(
        mdl, 2, t2b, a2b, b2b, pb2b, gp2b, flips, sb, alleles, gl, coh, 1e-4, 0.01, ref2, zone_chunk_sites=10_000,
    )
    _, z2b_lazy, _ = sr_mod.refine_sample_posteriors(
        mdl, 2, t2b, a2b, b2b, pb2b, gp2b, flips, sb, alleles, gl, coh, 1e-4, 0.01, ref2,
        lazy_zones=True, zone_chunk_sites=7,
    )
    for (_, _, zr), (_, _, zl) in zip(z2b_ref, z2b_lazy, strict=True):
        assert_allclose(zl[:], zr, **_FTOL)

    # Alignment: release_sites steps aligned to s_lo + k * chunk_size so eval_slice never straddles two chunks.
    orig_eval_slice = sr_mod._ChunkedZoneRunner.eval_slice
    straddles: list[tuple[int, int, int]] = []

    def _spy_eval_slice(self, a, b):
        if b > a and (a // self.chunk_w) != ((b - 1) // self.chunk_w):
            straddles.append((a, b, self.chunk_w))
        return orig_eval_slice(self, a, b)

    ctx = phase_release.ReleaseInputs(
        config=cfg, site_bin=sb, site_alleles=alleles, site_gl=gl, site_cohort=coh,
        break_bins=(), tie_bins=(), allele_evidence=np.zeros((S, L)), flips=flips[0],
        logit_prior=0.0, robust_epsilon=1e-4, excluded=False, windowed=False, scores=False, chain=True,
        allele_misread=0.01,
    )
    with monkeypatch.context() as mp:
        mp.setattr(phase_release, "RELEASE_WINDOW", 11)
        mp.setattr(sr_mod, "_ZONE_CHUNK_SITES", 7)
        mp.setattr(sr_mod._ChunkedZoneRunner, "eval_slice", _spy_eval_slice)
        # Unlinked sample 0 (own runner starts at s_lo) must have zero chunk straddles across misaligned RELEASE_WINDOW=11.
        sr0_aln, _ = phase_release.release_sample_with_refine(mdl, 0, ctx, refine=base_ref)
    assert straddles == []
    with monkeypatch.context() as mp:
        mp.setattr(phase_release, "RELEASE_WINDOW", 11)
        mp.setattr(sr_mod, "_ZONE_CHUNK_SITES", 10_000)
        sr0_ref, _ = phase_release.release_sample_with_refine(mdl, 0, ctx, refine=base_ref)
    assert_array_equal(sr0_aln.calls, sr0_ref.calls)
    assert_array_equal(sr0_aln.undetermined, sr0_ref.undetermined)


def test_adv47_04_04_chunked_zone_empty_negative_slices_and_zero_length_runner():
    """_ChunkedZonePosterior handles empty negative-step slices and _ChunkedZoneRunner handles W == 0."""
    S = 3
    base = np.arange(10 * S * S, dtype=np.float64).reshape(10, S, S)

    def _eval(a: int, b: int) -> np.ndarray:
        assert b >= a, f"negative span ({a}, {b}) passed to eval_fn"
        return base[a:b].copy()

    zp = sr_mod._ChunkedZonePosterior(10, 4, S, _eval)
    for sl in (slice(2, 5, -1), slice(0, 0, -1), slice(20, 15, -1), slice(5, 5, -2)):
        got = zp[sl]
        assert got.shape == (0, S, S)
        assert got.dtype == np.float64
    for sl in (slice(5, 2, -1), slice(5, 2, -2), slice(None, None, -1)):
        assert_array_equal(zp[sl], base[sl])
    zp_empty = sr_mod._ChunkedZonePosterior(0, 4, S, _eval)
    assert zp_empty[slice(None, None, -1)].shape == (0, S, S)

    # _ChunkedZoneRunner with W == 0 (s_lo == s_hi) -> n_chk == 0, empty chk lists, empty eval_slice.
    runner = sr_mod._ChunkedZoneRunner(
        0, 0, 5, 5, 0, 0, S, True, 4,
        np.zeros((S, S, 1)), np.zeros((S, S, 1)),
        sr_mod._EMPTY_F4_W, sr_mod._EMPTY_I1_W, sr_mod._EMPTY_F3_W,
        np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
        sr_mod._EMPTY_I32_RO, None, None,
        np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64),
        np.zeros((S, 5), dtype=np.int8), np.zeros((S, 5)), np.full((2, 5), -1, dtype=np.int64),
        np.zeros((2, 5)), np.zeros((5, 3), dtype=np.float32), np.zeros((5, 3)),
        (1e-4, 1.0, np.zeros(S), 0.0, 0.0),
        (sr_mod._EMPTY_F2, sr_mod._EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0),
    )
    assert runner.n_chk == 0
    assert runner.chk_alpha == [] and runner.chk_beta == []
    assert runner.eval_slice(0, 0).shape == (0, S, S, 1)


def test_adv47_04_05_phase_component_rejects_slim_contig_memo(tmp_path):
    """phase_component recomputes full SampleRelease records instead of returning phase_contig's slim shells."""
    from haplotype_reconstruction.stages.phase.records import PhaseMemo
    from haplotype_reconstruction.store.container import CheckpointFile
    from tests.methods.phase import _fp_builders as fb

    rng = np.random.default_rng(4705)
    inputs, _ = fb.component(rng, K=3, bins=5, sites_per_bin=6)
    obs = inputs.observations
    params = PhaseParameters()
    ckpt = CheckpointFile(tmp_path / "adv05.ckpt", name=inputs.contig, kind="contig")
    exp = SimpleNamespace(identity="adv47-04-05")
    memo = PhaseMemo(ckpt, exp)
    comp_mod.phase_contig(
        inputs.contig, obs.sample_ids, obs.positions, (inputs,), params, inputs.pedigree,
        comp_mod.PhaseWorkspace(memo=memo, release_batch=memo.batch),
    )
    raw_saved = memo.lookup((0, "component"))
    assert raw_saved is not None
    assert comp_mod._is_slim_component_state(raw_saved) is True
    assert raw_saved.result.releases[0][0].calls.shape == (0, 2)

    # Reading the shared memo from phase_component (both scores=True and scores=False) returns full releases.
    for want_scores in (True, False):
        memo_r = PhaseMemo(ckpt, exp)
        st = comp_mod.phase_component(
            inputs, params, comp_mod.PhaseWorkspace(memo=memo_r, release_batch=memo_r.batch, scores=want_scores)
        )
        n_sites = len(st.result.site_indices)
        assert n_sites > 0
        for per_solve in st.result.releases:
            for rel in per_solve:
                assert rel.calls.shape == (n_sites, 2)
                assert rel.undetermined.shape == (n_sites,)
                assert rel.chain is not None
                assert (rel.scores is not None) is want_scores
        for ag in st.result.agreed:
            assert (ag.scores is not None) is want_scores

    # A full component memo written by phase_component is still reused directly on repeat calls.
    ckpt_full = CheckpointFile(tmp_path / "adv05_full.ckpt", name=inputs.contig, kind="contig")
    memo_f1 = PhaseMemo(ckpt_full, exp)
    comp_mod.phase_component(inputs, params, comp_mod.PhaseWorkspace(memo=memo_f1, release_batch=memo_f1.batch))
    memo_f2 = PhaseMemo(ckpt_full, exp)
    st_f2 = comp_mod.phase_component(inputs, params, comp_mod.PhaseWorkspace(memo=memo_f2, release_batch=memo_f2.batch))
    assert memo_f2.reused == 1
    assert not comp_mod._is_slim_component_state(st_f2, need_scores=True)

    # Even with n_sites == 0, chain=None distinguishes a slim shell from a full phase_component state.
    slim_zero = replace(raw_saved, result=replace(raw_saved.result, site_indices=np.empty(0, dtype=np.int64)))
    assert comp_mod._is_slim_component_state(slim_zero) is True


def test_adv47_04_06_skip_final_component_multicomp_and_agreed_memo_alloc(tmp_path):
    """Multi-component _skip_last_component skips only the last component, and agreed_memo uses allocate + discard_pages."""
    from haplotype_reconstruction.contracts.phase import PhaseComponentInputs
    from haplotype_reconstruction.stages.phase.records import PhaseMemo
    from haplotype_reconstruction.store.container import CheckpointFile
    from haplotype_reconstruction.store.mapped import discard_pages, mapped_array
    from tests.methods.phase import _fp_builders as fb

    rng = np.random.default_rng(4706)
    c0, _ = fb.component(rng, K=3, bins=5, sites_per_bin=5)
    c1, _ = fb.component(rng, K=3, bins=5, sites_per_bin=5)
    l0 = len(c0.observations.positions)
    shift = int(c0.observations.positions[-1]) + 10_000
    c1_pos = c1.observations.positions + shift
    # Drop one interior site from c0.refit.positions so idx_key is non-consecutive (exercises ag_calls allocation).
    keep0 = np.delete(np.arange(len(c0.refit.positions)), 2)
    c0 = replace(c0, refit=replace(c0.refit, positions=c0.refit.positions[keep0], inference=c0.refit.inference[:, keep0]))
    c1 = PhaseComponentInputs(
        contig=c0.contig,
        component=1,
        observations=replace(c1.observations, positions=c1_pos, absolute_site_indices=c1.observations.absolute_site_indices + l0),
        painting=replace(
            c1.painting,
            states=replace(c1.painting.states, positions=c1_pos),
            bins=replace(c1.painting.bins, centers=c1.painting.bins.centers + shift, edges=c1.painting.bins.edges + shift),
        ),
        refit=replace(c1.refit, positions=c1_pos),
        pedigree=c0.pedigree,
        genetic_map=c1.genetic_map,
    )
    pos = np.concatenate([c0.observations.positions, c1_pos])
    params = PhaseParameters()

    saved_comp_units: list[tuple] = []
    agreed_mmap_ok = [False]

    class _SpyMemo(PhaseMemo):
        def save(self, unit, value):
            if unit[1] == "component":
                saved_comp_units.append(unit)
                agreed_mmap_ok[0] = all(
                    _base_mmap(ag.calls) is not None and _base_mmap(ag.undetermined) is not None
                    for ag in value.result.agreed
                )
            super().save(unit, value)

    ckpt = CheckpointFile(tmp_path / "adv06.ckpt", name=c0.contig, kind="contig")
    memo = _SpyMemo(ckpt, SimpleNamespace(identity="adv47-04-06"), skip_final_component=False)
    setattr(memo, "_skip_last_component", True)
    evict_calls = [0]

    def _evict(arr):
        evict_calls[0] += 1
        discard_pages(arr)

    got = comp_mod.phase_contig(
        c0.contig, c0.observations.sample_ids, pos, (c0, c1), params, c0.pedigree,
        comp_mod.PhaseWorkspace(memo=memo, release_batch=memo.batch, discard_pages=_evict),
        allocate=lambda shape, fill, *, dtype: mapped_array(shape, dtype, fill, root=tmp_path),
    )
    ref = comp_mod.phase_contig(c0.contig, c0.observations.sample_ids, pos, (c0, c1), params, c0.pedigree)
    assert_array_equal(got.calls, ref.calls)
    assert saved_comp_units == [(0, "component")]
    assert memo.lookup((0, "component")) is not None
    assert memo.lookup((1, "component")) is None
    assert agreed_mmap_ok[0] is True
    assert evict_calls[0] >= 2 * len(c0.observations.sample_ids)

    # Also verify publish_contig passes _skip_last_component=True for 1- and 2-component contigs without setting
    # PhaseMemo._skip_final_component=True on 2-component contigs (which would drop (0, "component") in records.py).
    from unittest.mock import patch
    from haplotype_reconstruction.stages.phase import records as phase_records, tasks as phase_tasks

    seen_flags: list[tuple[bool, bool]] = []
    exp_pub = SimpleNamespace(identity="pub-id", tie_reverse=False, code="c", numerical_policy="p", parameters={})
    ckpt_pub = CheckpointFile(tmp_path / "adv06_pub.ckpt", name=c0.contig, kind="contig")
    for n_comps in (1, 2):
        pt_pub = SimpleNamespace(components=(object(),) * n_comps)
        ev_pub = SimpleNamespace(contig=c0.contig, sample_ids=c0.observations.sample_ids)
        with (
            patch.object(phase_records, "validate_canonical_inputs"),
            patch.object(phase_records, "derivation", return_value=SimpleNamespace(identity="pub-id")),
            patch.object(phase_records, "load", return_value=None),
            patch.object(phase_records, "write"),
            patch.object(phase_tasks, "read_matching_header", return_value={}),
            patch(
                "haplotype_reconstruction.store.protocol.mark_complete",
            ),
            patch.object(
                phase_tasks, "execute_contig",
                side_effect=lambda *_a, memo=None, **_kw: seen_flags.append(
                    (bool(getattr(memo, "_skip_final_component", False)), bool(getattr(memo, "_skip_last_component", False)))
                ),
            ),
        ):
            phase_tasks.publish_contig(ckpt_pub, ev_pub, pt_pub, None, None, None, params, None, exp_pub)  # type: ignore[arg-type]
    assert seen_flags == [(True, True), (False, True)]


def test_adv47_04_07_orientation_flip_starts_deduplicates_first_sites(monkeypatch):
    """_orientation_flip_starts passes strictly unique first_sites to np.setdiff1d even across empty bins."""
    site_bin = np.array([0, 2, 2, 4, 4], dtype=np.int64)  # bins 1 and 3 are empty -> duplicate searchsorted hits
    set_starts = np.array([1, 2, 3, 4], dtype=np.int64)
    seen_ar2: list[np.ndarray] = []
    orig_setdiff1d = np.setdiff1d

    def _spy_setdiff1d(ar1, ar2, assume_unique=False):
        if assume_unique:
            seen_ar2.append(np.asarray(ar2).copy())
        return orig_setdiff1d(ar1, ar2, assume_unique=assume_unique)

    monkeypatch.setattr(np, "setdiff1d", _spy_setdiff1d)
    got = comp_mod._orientation_flip_starts(set_starts, (1, 2), (3, 4), site_bin)
    assert_array_equal(got, np.array([2, 4], dtype=np.int64))
    assert len(seen_ar2) == 1
    assert len(seen_ar2[0]) == len(np.unique(seen_ar2[0]))
    assert_array_equal(seen_ar2[0], np.array([1, 3], dtype=np.int64))


@pytest.mark.parametrize("redraw_shape", ["nl", "n1", "1l"])
def test_adv47_04_08_fit_site_error_slices_2d_redraw_across_chunks(monkeypatch, redraw_shape):
    """fit_site_error slices per-sample 2D redraw from a monkeypatched _project across sample chunks."""
    rng = np.random.default_rng(4708)
    N, L = 11, 16
    positions = np.arange(10, 10 + L * 10, 10, dtype=np.int64)
    painting = SimpleNamespace(
        sample_ids=tuple(f"s{i}" for i in range(N)),
        components=(), robustness_epsilon=0.02, allele_misread=0.002,
    )
    counts = rng.integers(0, 6, size=(N, L, 2), dtype=np.int32)
    cohort = np.tile(np.array([0.4, 0.2]), (1, L, 1))
    eligible = np.ones(N, dtype=bool)
    read_model = SimpleNamespace(
        error_and_heterozygote=lambda: (np.full(N, 0.005), np.full(N, 0.5)),
        heterozygote_inverse_concentration=0.01,
    )
    weights = rng.dirichlet(np.ones(4), size=(N, L))[:, :, :3]
    if redraw_shape == "nl":
        redraw = rng.uniform(0.01, 0.2, size=(N, L))
    elif redraw_shape == "n1":
        redraw = rng.uniform(0.01, 0.2, size=(N, 1))
    else:
        redraw = rng.uniform(0.01, 0.2, size=(1, L))

    monkeypatch.setattr(se_mod, "_project", lambda _p, _pos, components=(): (weights, redraw))
    params = PhaseParameters()

    monkeypatch.setattr(se_mod, "_SITE_ERROR_SAMPLE_CHUNK", 100)
    ref = se_mod.fit_site_error(painting, positions, counts, cohort, eligible, read_model, params, map)
    monkeypatch.setattr(se_mod, "_SITE_ERROR_SAMPLE_CHUNK", 3)
    got = se_mod.fit_site_error(painting, positions, counts, cohort, eligible, read_model, params, map)

    assert_array_equal(got.direction, ref.direction)
    assert_allclose(got.rate, ref.rate, **_FTOL)
    assert_allclose(got.probability, ref.probability, **_FTOL)
    assert_allclose(got.gain, ref.gain, **_FTOL)


def test_adv47_08_03_07_streamed_cal_ref_working_set_alloc_and_dead_helper(tmp_path, monkeypatch):
    """Sharded cal_ref streams without load_reference_cells, working-set adds max shard, large emissions allocate, dead helper gone."""
    from haplotype_reconstruction.core.errors import InvariantError
    from haplotype_reconstruction.stages.evidence import records as evidence_records
    from haplotype_reconstruction.stages.painting import calibration_records, calibration_tasks
    from haplotype_reconstruction.stages.phase import records as phase_records, tasks as phase_tasks
    from haplotype_reconstruction.store.container import CheckpointFile
    from haplotype_reconstruction.store.protocol import publish
    from haplotype_reconstruction.store.store import CheckpointStore

    # ADV47-08-07: dead _load_pedigree_edges removed.
    assert not hasattr(phase_tasks, "_load_pedigree_edges")

    # Build monolithic & sharded painting/calibration/reference via _gather_reference (key-format agnostic).
    def _build_store(name: str, chunk_bytes: int):
        rng = np.random.default_rng(47083)
        n_s, n_m = 6, 180
        store = CheckpointStore(tmp_path / name)
        store.bind_layout()
        contig = "c1"
        mf = {"schema": 1, "contigs": [contig], "sample_ids": [f"s{i}" for i in range(n_s)], "excluded_contigs": []}
        store.run.put("manifest/run", mf)
        f = store.contig(contig)
        gl = rng.uniform(0.05, 1.0, size=(n_s, n_m, 3))
        gl /= gl.sum(axis=2, keepdims=True)
        obs = rng.random((n_s, n_m)) < 0.85
        obs[2, :] = False  # empty sample slab skipped by sharding
        ev_id = "e" * 64
        ref_id = "r" * 64
        publish(
            f, evidence_records.EVIDENCE, ev_id,
            {"schema": evidence_records.SCHEMA, "contig": contig, "sample_ids": mf["sample_ids"],
             "gl_encoding": "dense", "positions": np.arange(1, n_m + 1, dtype=np.int64) * 1000,
             "likelihoods": gl, "observed": obs},
        )
        own = rng.dirichlet([3.0, 2.0, 3.0], size=(n_s, n_m))[..., [0, 2]].astype(np.float32)
        for fold in (0, 1, 2):
            cols = np.arange(fold, n_m, 3, dtype=np.int64)
            publish(
                f, calibration_records.reference_fold_key(fold), f"fold-{fold}",
                {"schema": 1, "sites": cols, "own": np.ascontiguousarray(own[:, cols, :]),
                 "seconds": 0.1, "cpu_seconds": 0.1},
            )
        with monkeypatch.context() as mp:
            mp.setattr(
                calibration_records, "expected",
                lambda _s, _m, *, product="calibration", contig=None, fold=None, divisor=None: (
                    calibration_records.Reader(ref_id, calibration_records.KEYS["reference"])
                    if product == "reference"
                    else calibration_records.Reader(f"fold-{fold}", calibration_records.reference_fold_key(fold))
                ),
            )
            mp.setattr(evidence_records, "expected", lambda *_a, **_kw: SimpleNamespace(identity=ev_id))
            calibration_tasks._gather_reference(str(store.root), contig, (0, 1, 2), team=1, chunk_bytes=chunk_bytes)
        return store, mf, contig, ref_id

    store_m, mf, contig, ref_id = _build_store("mono", 128 << 20)
    store_s, _, _, _ = _build_store("sharded", 4096)
    monkeypatch.setattr(
        calibration_records, "expected",
        lambda *_a, **_kw: calibration_records.Reader(ref_id, calibration_records.KEYS["reference"]),
    )
    cal_m = phase_tasks._calibrated_reference(store_m, mf, contig)
    assert isinstance(cal_m, sr_mod.CalibrationReference)

    # Sharded _calibrated_reference + interior_release_epsilon must never call load_reference_cells.
    shard_calls = [0]
    orig_iter = calibration_records.iter_reference_shards

    def _spy_iter(*args, **kwargs):
        shard_calls[0] += 1
        return orig_iter(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(
            calibration_records, "load_reference_cells",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("load_reference_cells called on sharded ref")),
        )
        mp.setattr(calibration_records, "iter_reference_shards", _spy_iter)
        cal_s = phase_tasks._calibrated_reference(store_s, mf, contig)
        assert cal_s is not None and comp_mod._resolve_calibration_reference(cal_s) is cal_s
        obs_bins = np.repeat(np.arange(6, dtype=np.int64), 25)
        interior = np.ones((6, 6), dtype=bool)
        interior[1, :] = False  # whole sample excluded
        interior[:, 2] = False
        eps_m = sr_mod.interior_release_epsilon(cal_m, 10, obs_bins, interior, 0.005, 0.4, min_cells=10)
        eps_s = sr_mod.interior_release_epsilon(cal_s, 10, obs_bins, interior, 0.005, 0.4, min_cells=10)
        assert shard_calls[0] >= 1
        assert_allclose(eps_s, eps_m, **_FTOL)
        # Non-overlapping marker span and floor-saved epsilon short-circuit without scanning shards.
        before = shard_calls[0]
        assert sr_mod.interior_release_epsilon(cal_s, 10_000, obs_bins, interior, 0.005, 0.4, min_cells=10) == 0.4
        assert shard_calls[0] == before
        assert sr_mod.interior_release_epsilon(cal_s, 10, obs_bins, interior, 0.005, sr_mod.CAL_REF_RATE_FLOOR, min_cells=10) == sr_mod.CAL_REF_RATE_FLOOR
        assert shard_calls[0] == before
        # D10-13: min_cells is a conjugate Empirical-Bayes Beta prior strength m_0 rather than a hard cutoff,
        # so min_cells=10**9 streams shards identically to monolithic cal_m and shrinks tightly toward saved=0.4.
        eps_m_eb = sr_mod.interior_release_epsilon(cal_m, 10, obs_bins, interior, 0.005, 0.4, min_cells=10**9)
        eps_s_eb = sr_mod.interior_release_epsilon(cal_s, 10, obs_bins, interior, 0.005, 0.4, min_cells=10**9)
        assert_allclose(eps_s_eb, eps_m_eb, **_FTOL)
        assert_allclose(eps_s_eb, 0.4, rtol=1e-4, atol=1e-4)

    # phase_working_set_bytes includes max shard size (not 0, and not full sum of all shards).
    f_sh = store_s.contig(contig)
    ref_key = calibration_records.KEYS["reference"]
    shard_sizes = [int(si.decoded_bytes) for si in f_sh.infos(f"{ref_key}/shard/")]
    assert len(shard_sizes) == 5
    ws_ctx = SimpleNamespace(manifest=mf, cores=2)
    ws_sh = phase_tasks.phase_working_set_bytes(f_sh, ws_ctx)
    hdr_only = CheckpointFile(tmp_path / "hdr_only.ckpt", name=contig, kind="contig")
    hdr_only.put("evidence", f_sh.get("evidence"))
    hdr_only.put(ref_key, f_sh.get(ref_key))
    ws_hdr = phase_tasks.phase_working_set_bytes(hdr_only, ws_ctx)
    assert ws_sh - ws_hdr >= max(shard_sizes)
    assert ws_sh - ws_hdr < 2 * sum(shard_sizes)

    # Cross-shard note: execute_contig passes file-backed allocate + discard_pages when max_comp_emissions > threshold
    # even when 24 * N * L <= RESIDENT_EVIDENCE_BYTES (windowed=False).
    seen_alloc: list[tuple[bool, bool, bool]] = []
    ev_stub = SimpleNamespace(
        contig="c1", sample_ids=("s0", "s1", "s2", "s3"), positions=np.arange(10, dtype=np.int64),
        loo_frequencies=np.zeros((4, 10, 2), dtype=np.float32), counts=None,
        founder_excluded=np.zeros(4, dtype=bool), likelihoods=np.zeros((4, 10, 3), dtype=np.float32),
        observed=np.zeros((4, 10), dtype=bool),
    )
    pt_stub = SimpleNamespace(components=(SimpleNamespace(states=SimpleNamespace(n_states=31), bins=SimpleNamespace(n_bins=40)),))
    rf_stub = SimpleNamespace(components=(SimpleNamespace(inference=np.zeros((2, 10), dtype=np.int8), yield_sites=None),))
    ids_stub = SimpleNamespace(evidence="e", painting="p", refit="r", pedigree="d", genetic_map="m")
    with monkeypatch.context() as mp:
        from haplotype_reconstruction.science.shared import cohort as shared_cohort

        mp.setattr(comp_mod, "_EMISSION_ALLOC_BYTES", 1024)
        mp.setattr(shared_cohort, "painting_cohort", lambda *_a, **_kw: None)
        mp.setattr(phase_tasks, "chromosome_prior_counts", lambda *_a, **_kw: None)
        mp.setattr(phase_records, "canonical_component_inputs", lambda *_a, **_kw: None)
        mp.setattr(
            comp_mod, "phase_contig",
            lambda *_a, allocate=None, **_kw: (seen_alloc.append((_a[6].windowed, allocate is not None, _a[6].discard_pages is not None)), "ok")[1],
        )
        assert phase_tasks.execute_contig(ev_stub, pt_stub, rf_stub, SimpleNamespace(), SimpleNamespace(), PhaseParameters(), ids_stub, root=tmp_path, validated=True) == "ok"  # type: ignore[arg-type]
        assert phase_tasks.execute_contig(ev_stub, pt_stub, rf_stub, SimpleNamespace(), SimpleNamespace(), PhaseParameters(), ids_stub, storage="resident", root=None, validated=True) == "ok"  # type: ignore[arg-type]
        with pytest.raises(InvariantError, match="scratch root"):
            phase_tasks.execute_contig(ev_stub, pt_stub, rf_stub, SimpleNamespace(), SimpleNamespace(), PhaseParameters(), ids_stub, root=None, validated=True)  # type: ignore[arg-type]
    assert seen_alloc == [(False, True, True), (False, False, False)]


def test_all_edited_modules_zero_undeclared_or_duplicate_overloads():
    """Every edited kernel module has zero duplicate and zero undeclared compiled overloads."""
    modules = {
        sp.__name__,
        rk.__name__,
        pk.__name__,
        re_mod.__name__,
        tp_mod.__name__,
        se_mod.__name__,
        sr_mod.__name__,
        context_refit.__name__,
        cavity.__name__,
        gap_refit.__name__,
    }
    bad: list[str] = []
    for decl in declarations():
        if decl.module not in modules:
            continue
        if len(decl.overloads) != len(set(decl.overloads)):
            bad.append(f"duplicate overload: {decl.module}.{decl.function}")
        extra = set(decl.dispatcher.signatures) - set(decl.overloads)
        if extra:
            bad.append(f"undeclared overload on {decl.module}.{decl.function}: {extra}")
    assert not bad, "\n".join(bad)
