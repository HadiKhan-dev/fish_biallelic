"""Regression, parity, invariance, RAM, and linearity tests for assembly L/N & RAM fixes.

Covers L-01 (gap_refit), M-05 & L-16 (cavity), B-01 & mergesort (site_posterior),
L-07..L-10 (release), and L-18 (hierarchy/level).
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import FounderIdentityFlag, ReleaseAxes, ReleaseFamily
from haplotype_reconstruction.contracts.panels import FounderComponent, partner_changes
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.assembly.alleles import cavity, gap_refit, site_posterior as sp
from haplotype_reconstruction.science.assembly.hierarchy import level as hier_level
from haplotype_reconstruction.science.assembly.parameters import GapRefitParameters
from haplotype_reconstruction.science.assembly.release import (
    _overflow_content,
    _sort_continuation,
    _sweep_overlaps,
    _terminal_anchor_masks,
    identity_flags,
    release_founders,
)
from haplotype_reconstruction.science.shared.alleles import complement_calls
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE
from haplotype_reconstruction.stages.assembly.join_records import JOIN_CODE_ROOTS
from haplotype_reconstruction.store.identity import dependency_closure
from tests.methods.assembly_u._builders import identity_components, join_settings, prepared_chain

# Well above IEEE-754 summation-order drift across site tiles and far below any decision scale (AGENTS.md §2.6).
_FTOL = dict(rtol=1e-9, atol=1e-10)
_TINY = float(cavity.TINY_LIKELIHOOD)


def _current_rss_bytes() -> int:
    with open("/proc/self/status", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return 0


def _ref_cavity_emissions(h, gl, observed, cohort, starts, stops):
    n = gl.shape[0]
    k = h.shape[0]
    s = k + 1
    bins = len(starts)
    em = np.zeros((n, bins, s, s), dtype=np.float64)
    em_unc = np.zeros((n, bins, s), dtype=np.float64)
    em_self_c2 = np.zeros((n, bins), dtype=np.float64)
    em_c2_c2 = np.zeros((n, bins), dtype=np.float64)
    for b in range(bins):
        lo, hi = int(starts[b]), int(stops[b])
        if hi <= lo:
            continue
        hb = h[:, lo:hi]
        called = np.sum(hb >= 0, axis=0)
        alt = np.sum(hb == 1, axis=0)
        inf = called > 0
        if not np.any(inf):
            continue
        bg = (1.0 + alt) / (2.0 + called)
        code = np.where(hb >= 0, hb, 2)
        for sample in range(n):
            act = np.flatnonzero(observed[sample, lo:hi] & inf)
            if len(act) == 0:
                continue
            terms = np.empty((len(act), cavity._EMISSION_TERMS), dtype=np.float64)
            for idx, off in enumerate(act):
                site = lo + int(off)
                cavity._fill_site_terms(
                    gl[sample, site], float(cohort[sample, site, 0]), float(cohort[sample, site, 1]),
                    float(bg[off]), _TINY, terms[idx],
                )
            em_self_c2[sample, b] = float(np.sum(terms[:, cavity._SELF_UNCALLED_TERM]))
            em_c2_c2[sample, b] = float(np.sum(terms[:, cavity._CODE2_PAIR_TERM]))
            pt = cavity._CODE_PAIR_TERM
            ca = code[:, act]
            for j in range(k):
                em_unc[sample, b, j] = float(np.sum(terms[np.arange(len(act)), [pt[8 + int(c)] for c in ca[j]]]))
            em_unc[sample, b, k] = float(np.sum(terms[:, pt[11]]))
            for i in range(k):
                ci = ca[i]
                em[sample, b, i, i] = float(np.sum(terms[np.arange(len(act)), [cavity._SELF_TERM + int(c) for c in ci]]))
                for j in range(i + 1, k):
                    cj = ca[j]
                    v = float(np.sum(terms[np.arange(len(act)), [pt[4 * int(a) + int(c)] for a, c in zip(ci, cj, strict=True)]]))
                    em[sample, b, i, j] = em[sample, b, j, i] = v
                vb = float(np.sum(terms[np.arange(len(act)), [pt[4 * int(c) + 3] for c in ci]]))
                em[sample, b, i, k] = em[sample, b, k, i] = vb
            em[sample, b, k, k] = float(np.sum(terms[:, cavity._BACKGROUND_PAIR_TERM]))
    return em, em_unc, em_self_c2, em_c2_c2


def _make_gl_from_dosage(rng: np.random.Generator, dosage: np.ndarray, *, depth: float = 10.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, length = dosage.shape
    err = 0.005
    gl = np.empty((n, length, 3), dtype=np.float64)
    p_alt = np.array([err, 0.5, 1.0 - err], dtype=np.float64)
    d_cnt = np.full((n, length), int(depth), dtype=np.int64)
    k_alt = rng.binomial(d_cnt, p_alt[dosage])
    for g in range(3):
        lg = k_alt * math.log(p_alt[g]) + (d_cnt - k_alt) * math.log(1.0 - p_alt[g])
        gl[:, :, g] = lg
    gl -= np.max(gl, axis=2, keepdims=True)
    gl = np.exp(gl)
    obs = np.ones((n, length), dtype=np.bool_)
    coh = np.full((n, length, 2), 0.25, dtype=np.float64)
    return gl, obs, coh


# ---------------------------------------------------------------------------
# M-05: cavity CSR + tiled _emission_grid_blocks / _emission_grid_core
# ---------------------------------------------------------------------------


def test_m05_cavity_emission_csr_tiled_parity_and_invariances():
    """CSR + TILE=1024 emission builders match reference across multi-tile blocks, empty bins, and symmetries."""
    rng = np.random.default_rng(446101)
    k, n = 4, 3
    # Include a multi-tile block (2500 > 1024), an empty bin (0), a 1-site bin, an exact tile (1024), and a sparse bin.
    widths = [2500, 0, 1, 1024, 17, 13]
    starts = np.zeros(len(widths), dtype=np.int64)
    starts[1:] = np.cumsum(widths[:-1])
    stops = starts + np.asarray(widths, dtype=np.int64)
    length = int(stops[-1])

    h = rng.choice([-1, 0, 1], size=(k, length), p=[0.2, 0.4, 0.4]).astype(np.int8)
    h[:, 1200] = -1  # all-uncalled site inside wide block
    h[:, starts[4] : stops[4]] = -1  # completely uninformative block
    gl = rng.uniform(0.01, 2.0, size=(n, length, 3)).astype(np.float64)
    obs = rng.random((n, length)) < 0.7
    obs[1, starts[0] : stops[0]] = False  # unobserved wide block for sample 1
    coh = rng.uniform(0.05, 0.45, size=(n, length, 2)).astype(np.float64)

    ref_em, ref_unc, ref_self, ref_c2 = _ref_cavity_emissions(h, gl, obs, coh, starts, stops)
    em, unc, self_c2, c2_c2 = cavity._emission_grid_with_code2_pair(h, gl, obs, coh, starts, stops)
    assert_allclose(em, ref_em, **_FTOL)
    assert_allclose(unc, ref_unc, **_FTOL)
    assert_allclose(self_c2, ref_self, **_FTOL)
    assert_allclose(c2_c2, ref_c2, **_FTOL)

    # Read-only starts/stops + pre-filled garbage overwritten on requested blocks (including empty & uninformative).
    starts_ro = starts.copy()
    stops_ro = stops.copy()
    starts_ro.setflags(write=False)
    stops_ro.setflags(write=False)
    blocks = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    out = np.full_like(ref_em, -777.0)
    cavity._emission_grid_blocks(h, gl, obs, coh, starts_ro, stops_ro, blocks, out)
    assert_allclose(out[:, blocks], ref_em[:, blocks], **_FTOL)
    # Exact untouched copy by construction: block 5 is excluded from `blocks`.
    assert_array_equal(out[:, 5], np.full_like(ref_em[:, 5], -777.0))

    # Empty `blocks` is a no-op.
    out_empty = np.full_like(ref_em, 42.0)
    cavity._emission_grid_blocks(h, gl, obs, coh, starts, stops, np.empty(0, dtype=np.int64), out_empty)
    assert_array_equal(out_empty, np.full_like(ref_em, 42.0))

    # 0/1 REF/ALT swap invariance across multi-tile blocks.
    h_swap = complement_calls(h)
    gl_swap = np.ascontiguousarray(gl[:, :, ::-1])
    coh_swap = np.ascontiguousarray(coh[:, :, ::-1])
    out_swap = np.empty_like(ref_em)
    cavity._emission_grid_blocks(h_swap, gl_swap, obs, coh_swap, starts, stops, blocks, out_swap)
    assert_allclose(out_swap[:, blocks], out[:, blocks], **_FTOL)

    # Founder-row permutation equivariance.
    perm = np.array([2, 0, 3, 1], dtype=np.int64)
    sperm = np.array([2, 0, 3, 1, 4], dtype=np.int64)
    out_perm = np.empty_like(ref_em)
    cavity._emission_grid_blocks(np.ascontiguousarray(h[perm]), gl, obs, coh, starts, stops, blocks, out_perm)
    assert_allclose(out_perm[:, blocks], out[:, blocks][:, :, sperm, :][:, :, :, sperm], **_FTOL)

    # Mirror equivariance.
    h_rev = np.ascontiguousarray(h[:, ::-1])
    gl_rev = np.ascontiguousarray(gl[:, ::-1])
    obs_rev = np.ascontiguousarray(obs[:, ::-1])
    coh_rev = np.ascontiguousarray(coh[:, ::-1])
    s_rev = np.ascontiguousarray((length - stops)[::-1])
    e_rev = np.ascontiguousarray((length - starts)[::-1])
    em_rev, _, _, _ = cavity._emission_grid_with_code2_pair(h_rev, gl_rev, obs_rev, coh_rev, s_rev, e_rev)
    assert_allclose(em_rev[:, ::-1], em, **_FTOL)


def test_m05_skewed_widths_ram_and_speed():
    """1 block of width 5,000 + 2,000 blocks of width 1 (K=30) stays tiny in RAM (CSR, not O(B K max_width))."""
    rng = np.random.default_rng(446102)
    k, n = 30, 1
    m = 2001
    widths = [5000] + [1] * 2000
    starts = np.zeros(m, dtype=np.int64)
    starts[1:] = np.cumsum(widths[:-1])
    stops = starts + np.asarray(widths, dtype=np.int64)
    length = int(stops[-1])

    h = rng.choice([-1, 0, 1], size=(k, length), p=[0.1, 0.45, 0.45]).astype(np.int8)
    gl = rng.uniform(0.05, 1.5, size=(n, length, 3)).astype(np.float64)
    obs = np.ones((n, length), dtype=np.bool_)
    coh = np.full((n, length, 2), 0.25, dtype=np.float64)
    blocks = np.arange(m, dtype=np.int64)
    out = np.empty((n, m, k + 1, k + 1), dtype=np.float64)

    # Warm up compilation before checking RSS delta.
    cavity._emission_grid_blocks(h, gl, obs, coh, starts, stops, blocks[:2], out)

    rss_before = _current_rss_bytes()
    t0 = time.perf_counter()
    cavity._emission_grid_blocks(h, gl, obs, coh, starts, stops, blocks, out)
    elapsed = time.perf_counter() - t0
    rss_after = _current_rss_bytes()

    # Rectangular (2001, 30, 5000) + bg/inf would allocate ~390 MB; CSR + tile=1024 allocates < 0.5 MB.
    assert elapsed < 3.0
    assert (rss_after - rss_before) < 120 * 1024 * 1024
    # Spot-check parity with _emission_grid on the wide block and two 1-site blocks.
    em_ref, _ = cavity._emission_grid(h, gl, obs, coh, starts, stops)
    assert_allclose(out[:, [0, 1, 1000, 2000]], em_ref[:, [0, 1, 1000, 2000]], **_FTOL)


# ---------------------------------------------------------------------------
# L-16: cavity._accum_block_rescue O(span_b) prefix/suffix sum
# ---------------------------------------------------------------------------


def test_l16_accum_block_rescue_linear_and_exact_mirror():
    """_cavity_block_rescue (midpoint_c=True) matches exact sums with mixed scales, mirror symmetry, and O(span_b)."""
    rng = np.random.default_rng(446103)
    n, k = 2, 4
    s = k + 1
    # 3 blocks: [0, 1), [1, 7) (wide multi-span), [7, 8). Include negative/zero and huge+tiny Morgan steps.
    n_sub = 8
    blk_s = np.array([0, 1, 7], dtype=np.int64)
    blk_e = np.array([1, 7, 8], dtype=np.int64)
    iv = np.array([0.005, 1.0, 0.0, -0.01, 1e-9, 2e-9, 0.005], dtype=np.float64)
    sr = cavity.block_recombination_probability(iv, COPYING_RATE, n_sub)
    log_em = rng.normal(-2.0, 1.0, size=(n, n_sub, s, s))
    log_em = np.ascontiguousarray(0.5 * (log_em + np.swapaxes(log_em, 2, 3)))
    em_unc = rng.normal(-3.0, 0.8, size=(n, n_sub, s))
    em_self = rng.normal(-3.0, 0.8, size=(n, n_sub))
    em_c2 = rng.normal(-3.5, 0.8, size=(n, n_sub))
    unm = rng.random((k, n_sub)) < 0.3
    act = np.array([False, True, False], dtype=np.bool_)
    cid = np.full((k, 3), -1, dtype=np.int64)
    cid[[0, 1], 1] = 0

    for use_pm in (False, True):
        got = cavity._cavity_block_rescue(
            log_em, log_em, em_unc, em_self, sr, iv, COPYING_RATE, 0.02, blk_s, blk_e, act, cid,
            unm if use_pm else None, em_c2 if use_pm else None,
        )
        # Mirror reversal: L swaps with R, C/do/dm invariant!
        got_rev = cavity._cavity_block_rescue(
            np.ascontiguousarray(log_em[:, ::-1]), np.ascontiguousarray(log_em[:, ::-1]),
            np.ascontiguousarray(em_unc[:, ::-1]), np.ascontiguousarray(em_self[:, ::-1]),
            np.ascontiguousarray(sr[::-1]), np.ascontiguousarray(iv[::-1]),
            COPYING_RATE, 0.02, blk_s, blk_e, act, cid,
            np.ascontiguousarray(unm[:, ::-1]) if use_pm else None,
            np.ascontiguousarray(em_c2[:, ::-1]) if use_pm else None,
        )
        assert_allclose(got_rev[0][:, ::-1], got[1], **_FTOL)
        assert_allclose(got_rev[1][:, ::-1], got[0], **_FTOL)
        for idx in (2, 3, 4):
            assert_allclose(got_rev[idx][:, ::-1], got[idx], **_FTOL)

    # Large span_b = 400 stays linear and fast.
    span_big = 400
    n_sub_b = span_big + 2
    blk_sb = np.array([0, 1, span_big + 1], dtype=np.int64)
    blk_eb = np.array([1, span_big + 1, n_sub_b], dtype=np.int64)
    iv_b = np.full(n_sub_b - 1, 0.001, dtype=np.float64)
    sr_b = cavity.block_recombination_probability(iv_b, COPYING_RATE, n_sub_b)
    le_b = np.ascontiguousarray(rng.normal(-1.0, 0.2, size=(1, n_sub_b, 3, 3)))
    le_b = np.ascontiguousarray(0.5 * (le_b + np.swapaxes(le_b, 2, 3)))
    eu_b = np.zeros((1, n_sub_b, 3), dtype=np.float64)
    es_b = np.zeros((1, n_sub_b), dtype=np.float64)
    cid_b = np.full((2, 3), -1, dtype=np.int64)
    cid_b[:, 1] = 0
    t0 = time.perf_counter()
    cavity._cavity_block_rescue(le_b, le_b, eu_b, es_b, sr_b, iv_b, COPYING_RATE, 0.02, blk_sb, blk_eb, act, cid_b)
    assert time.perf_counter() - t0 < 2.0


# ---------------------------------------------------------------------------
# L-01: gap_refit incremental _fill_masked_emissions & relapse-round cap
# ---------------------------------------------------------------------------


def test_l01_incremental_fill_masked_emissions_parity_and_cache(monkeypatch):
    """Incremental h_work, prev_unmasked diff, and bounded dirty_cache match full rebuild bit-for-bit."""
    rng = np.random.default_rng(446104)
    k, n, bins, spb = 5, 6, 8, 10
    length = bins * spb
    starts = np.arange(bins, dtype=np.int64) * spb
    stops = starts + spb
    h_inf = rng.choice([-1, 0, 1], size=(k, length), p=[0.1, 0.45, 0.45]).astype(np.int8)
    gl = rng.uniform(0.05, 2.0, size=(n, length, 3)).astype(np.float64)
    obs = rng.random((n, length)) < 0.8
    law = np.full((n, length, 2), 0.25, dtype=np.float64)
    em_full, _, _, _ = cavity._emission_grid_with_code2_pair(h_inf, gl, obs, law, starts, stops)

    rebuilt_counts: list[int] = []
    copied_counts: list[int] = []
    orig_grid = gap_refit._emission_grid_blocks
    orig_copy = gap_refit._copy_blocks

    def _spy_grid(hw, g, o, lw, st, sp_a, blks, out):
        rebuilt_counts.append(len(blks))
        return orig_grid(hw, g, o, lw, st, sp_a, blks, out)

    def _spy_copy(src, dst, blks):
        copied_counts.append(len(blks))
        return orig_copy(src, dst, blks)

    monkeypatch.setattr(gap_refit, "_emission_grid_blocks", _spy_grid)
    monkeypatch.setattr(gap_refit, "_copy_blocks", _spy_copy)

    sub_bytes = int(em_full[:, 0].size * em_full.itemsize)
    # Limit cache to 2 sub-bins to exercise cache hit, skip, replacement, and clean pruning.
    for limit in (2 * sub_bytes, 10 * sub_bytes, 0):
        dirty_cache: dict[int, tuple[bytes, np.ndarray]] = {}
        budget = [0, limit]
        h_work = h_inf.copy()
        h_work_mask = np.zeros((k, bins), dtype=np.bool_)
        out_inc = np.empty_like(em_full)
        prev: np.ndarray | None = None
        masks = [rng.random((k, bins)) < p for p in (0.0, 0.25, 0.25, 0.4, 0.1, 0.0, 0.3)]
        masks.insert(2, masks[1].copy())  # exact repeat to verify zero-work diff & cache hits
        for step, unm in enumerate(masks):
            # Simulate _carrier_weights overwriting out on odd steps (prev=None).
            if step % 2 == 1 and step != 2:
                out_inc.fill(-123.0)
                prev = None
            rebuilt_counts.clear()
            copied_counts.clear()
            gap_refit._fill_masked_emissions(
                h_inf, unm, em_full, gl, obs, law, starts, stops, out_inc,
                h_work=h_work, h_work_mask=h_work_mask, prev_unmasked=prev,
                dirty_cache=dirty_cache, dirty_cache_budget=budget,
            )
            prev = unm
            assert budget[0] <= limit
            assert budget[0] == sum(arr.nbytes for _, arr in dirty_cache.values())
            if step == 2:
                assert rebuilt_counts == [] and copied_counts == []
            out_ref = np.empty_like(em_full)
            gap_refit._fill_masked_emissions(h_inf, unm, em_full, gl, obs, law, starts, stops, out_ref)
            assert_allclose(out_inc, out_ref, **_FTOL)

    # With sufficient cache, re-filling the same mask after _carrier_weights overwrite invokes zero grid rebuilds.
    dirty_cache_big: dict[int, tuple[bytes, np.ndarray]] = {}
    budget_big = [0, 10 * sub_bytes]
    unm_fix = np.zeros((k, bins), dtype=np.bool_)
    unm_fix[0, [1, 3]] = True
    out_a = np.empty_like(em_full)
    gap_refit._fill_masked_emissions(
        h_inf, unm_fix, em_full, gl, obs, law, starts, stops, out_a,
        dirty_cache=dirty_cache_big, dirty_cache_budget=budget_big,
    )
    out_a.fill(-50.0)
    rebuilt_counts.clear()
    gap_refit._fill_masked_emissions(
        h_inf, unm_fix, em_full, gl, obs, law, starts, stops, out_a,
        dirty_cache=dirty_cache_big, dirty_cache_budget=budget_big,
    )
    assert rebuilt_counts == []


def test_l01_relapse_round_budget_and_cap_sync(monkeypatch):
    """_relapse_round_budget scales as max(64, 2*ceil(log2(max(2, K)))) and syncs final cavity when hit."""
    for k_val, expected in ((1, 64), (2, 64), (12, 64), (30, 64), (64, 64), (1 << 32, 64), (1 << 33, 66)):
        assert gap_refit._relapse_round_budget(k_val) == expected

    rng = np.random.default_rng(446105)
    k, blocks, spb = 4, 14, 12
    length = blocks * spb
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    h_true = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    h_inf = h_true.copy()
    # Mark interior blocks 1..12 duplicated between row 2 and row 3 so every cell is a rescue candidate.
    h_inf[3, spb : 13 * spb] = h_inf[2, spb : 13 * spb]
    dos = np.vstack([h_true[i % k] + h_true[(i + 1) % k] for i in range(16)])
    gl, obs, coh = _make_gl_from_dosage(rng, dos, depth=10.0)
    iv = np.full(blocks - 1, 0.002, dtype=np.float64)
    mult = gap_refit.local_row_multiplicity(h_inf, starts, stops)

    def _force_rescue(*_args, **_kwargs):
        pos = np.full((k, blocks), 20.0, dtype=np.float64)
        zero = np.zeros((k, blocks), dtype=np.float64)
        return pos, pos, pos, pos, pos, zero

    relapse_calls = 0

    def _cascade_relapse(*args, **_kwargs):
        nonlocal relapse_calls
        relapse_calls += 1
        still_res = args[20]
        zero = np.zeros((k, blocks), dtype=np.float64)
        pos_flip = np.zeros((k, blocks), dtype=np.float64)
        # Relapse strictly one symmetric pair (leftmost and rightmost remaining rescued cell) per round.
        cols = np.flatnonzero(np.any(still_res, axis=0))
        if len(cols):
            pos_flip[:, cols[0]] = 100.0
            pos_flip[:, cols[-1]] = 100.0
        return zero, zero, zero, pos_flip

    # Force u_base to have row 3 unmasked on 1..12 while keeping all 4 founders established on 0 and 13.
    orig_stats = gap_refit._cavity_block_stats

    def _force_base_stats(*args, **kwargs):
        cm, do, dm = orig_stats(*args, **kwargs)
        cm = np.maximum(cm, 10.0)
        if kwargs.get("partner_unmasked_sub") is None:
            do = do.copy()
            dm = dm.copy()
            do[3, 1:13] = -50.0
            dm[3, 1:13] = -50.0
        else:
            do = np.maximum(do, 50.0)
            dm = np.maximum(dm, 50.0)
        return cm, do, dm

    monkeypatch.setattr(gap_refit, "_cavity_block_rescue", _force_rescue)
    monkeypatch.setattr(gap_refit, "_whole_block_relapse_eval", _cascade_relapse)
    monkeypatch.setattr(gap_refit, "_cavity_block_stats", _force_base_stats)
    monkeypatch.setattr(gap_refit, "_relapse_round_budget", lambda _k: 3)

    # Track global np.ascontiguousarray (N, S, S) copies (must be 0; mirrors context_refit P3 spy)
    # and verify dirty_cache activates only during relapse (rebuilding only newly relapsed blocks).
    orig_ascontig = np.ascontiguousarray
    orig_grid = gap_refit._emission_grid_blocks
    orig_fill = gap_refit._fill_masked_emissions
    bad_copies: list[tuple[int, ...]] = []
    rebuilt_sets: list[list[int]] = []
    fill_cache_flags: list[tuple[bool, bool]] = []

    def _spy_ascontig(a, dtype=None):
        arr = np.asarray(a)
        if arr.ndim == 3 and arr.shape == (gl.shape[0], k + 1, k + 1):
            bad_copies.append(arr.shape)
        return orig_ascontig(a, dtype=dtype)

    def _spy_grid(hw, g, o, lw, st, sp_a, blks, out):
        rebuilt_sets.append(list(map(int, blks)))
        return orig_grid(hw, g, o, lw, st, sp_a, blks, out)

    def _spy_fill(*args, **kwargs):
        fill_cache_flags.append((kwargs.get("dirty_cache") is not None, kwargs.get("dirty_cache_budget") is not None))
        return orig_fill(*args, **kwargs)

    monkeypatch.setattr(np, "ascontiguousarray", _spy_ascontig)
    monkeypatch.setattr(gap_refit, "_emission_grid_blocks", _spy_grid)
    monkeypatch.setattr(gap_refit, "_fill_masked_emissions", _spy_fill)

    res = gap_refit.cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01,
        GapRefitParameters(max_iterations=1), return_cavity=True,
    )
    assert bad_copies == []
    # Frontier pass-0 + u_base sync: cache disabled; relapse rounds 0..2: cache enabled; final sync: read-only hit.
    assert fill_cache_flags == [(False, False), (False, False), (True, True), (True, True), (True, True), (True, False)]
    # Frontier + u_base rebuild 1..12 (no cache); relapse rounds rebuild [1,12], [2,11]; budget exhaustion
    # fails closed to u_base (1..12) so final sync reuses cached [1,2,11,12] and rebuilds [3..10] (T2-26 / F-1).
    assert rebuilt_sets[2:] == [[1, 12], [2, 11], list(range(3, 11))]
    assert relapse_calls == 3
    assert res.relapse_budget_exhausted is True
    assert_array_equal(np.flatnonzero(res.unmasked[3]), np.arange(1, 13))
    assert res.cavity is not None and res.slots is not None
    # Final sync must recompute cav and slots for the post-cap unmasked mask!
    em_full, _, _, _ = cavity._emission_grid_with_code2_pair(h_inf, gl, obs, coh, starts, stops)
    ref_cav = np.empty_like(em_full)
    gap_refit._fill_masked_emissions(h_inf, res.unmasked, em_full, gl, obs, coh, starts, stops, ref_cav)
    ref_slots = cavity._carrier_weights(ref_cav, iv, float(COPYING_RATE), 0.01, GapRefitParameters().background_count_band)
    assert_allclose(res.cavity, ref_cav, **_FTOL)
    assert_array_equal(res.slots, ref_slots)

    # Verify mirror equivariance under the cap.
    relapse_calls = 0
    res_rev = gap_refit.cavity_zipper_unmask(
        np.ascontiguousarray(h_inf[:, ::-1]), np.ascontiguousarray(mult[:, ::-1]),
        np.ascontiguousarray(gl[:, ::-1]), np.ascontiguousarray(obs[:, ::-1]),
        np.ascontiguousarray(coh[:, ::-1]), starts, stops, np.ascontiguousarray(iv[::-1]),
        float(COPYING_RATE), 0.01, GapRefitParameters(max_iterations=1), return_cavity=False,
    )
    assert relapse_calls == 3
    assert res_rev.relapse_budget_exhausted is True
    assert_array_equal(res_rev.unmasked[:, ::-1], res.unmasked)


# ---------------------------------------------------------------------------
# B-01 & mergesort: site_posterior
# ---------------------------------------------------------------------------


def test_b01_summarize_sites_exact_and_linear():
    """summarize_sites matches np.unique on empty, cube-only, small-int, large-int, and negative arrays."""
    cases = [
        (np.array([], dtype=np.int64), np.array([], dtype=np.int64)),
        (np.full(5, sp.METHOD_CUBE, dtype=np.int64), np.full(5, -1, dtype=np.int64)),
        (
            np.array([sp.METHOD_CUBE, sp.METHOD_CORE_CUBE, sp.METHOD_CORE_BALL, sp.METHOD_CORE_CUBE, sp.METHOD_CORE_BALL]),
            np.array([-1, 0, 14, 0, 30]),
        ),
        (
            np.array([sp.METHOD_CORE_CUBE, sp.METHOD_CORE_BALL, sp.METHOD_CORE_CUBE]),
            np.array([10**9, 2, 10**9]),
        ),
        (
            np.array([sp.METHOD_CORE_CUBE, sp.METHOD_CORE_BALL]),
            np.array([-3, 5]),
        ),
    ]
    for method, core in cases:
        n_s = len(method)
        info = np.zeros((sp.INFO_FIELDS, n_s), dtype=np.int64)
        info[sp.INFO_METHOD] = method
        info[sp.INFO_CORE] = core
        got = sp.summarize_sites(info, np.zeros(n_s, dtype=np.float64), np.zeros(n_s, dtype=np.bool_))
        sel = core[method != sp.METHOD_CUBE]
        sizes, counts = np.unique(sel, return_counts=True)
        expected = {int(sz): int(cnt) for sz, cnt in zip(sizes, counts, strict=True)}
        assert got["core_size_histogram"] == expected
        assert list(got["core_size_histogram"].keys()) == sorted(expected.keys())

    # Linear speed at L = 200,000.
    rng = np.random.default_rng(446106)
    n_big = 200_000
    info_big = np.zeros((sp.INFO_FIELDS, n_big), dtype=np.int64)
    info_big[sp.INFO_METHOD] = sp.METHOD_CORE_BALL
    info_big[sp.INFO_CORE] = rng.integers(0, 31, size=n_big, dtype=np.int64)
    t0 = time.perf_counter()
    rep = sp.summarize_sites(info_big, np.zeros(n_big), np.zeros(n_big, dtype=np.bool_))
    assert time.perf_counter() - t0 < 1.0
    assert sum(rep["core_size_histogram"].values()) == n_big


def test_site_posterior_symmetric_ball_mergesort_invariances():
    """_symmetric_ball_marginals with mergesort stays 0/1-swap equivariant, perm equivariant, and 0-bad overloads."""
    # Construct 12 founders arranged as 6 identical-information HET pairs so METHOD_CORE_BALL hits multiple tied centres.
    k = 12
    s = k + 1
    n = 6
    gl = np.tile(np.array([1e-3, 1.0, 1e-3], dtype=np.float64), (n, 1))
    obs = np.ones(n, dtype=np.bool_)
    weights = np.zeros((n, s, s), dtype=np.float64)
    for i in range(n):
        weights[i, 2 * i, 2 * i + 1] = 0.5
        weights[i, 2 * i + 1, 2 * i] = 0.5
    coh = np.full((n, 2), 0.25, dtype=np.float64)
    cfg = sp.settings(sp.SitePosteriorParameters(max_exact_bits=4, ball_configurations=40, ball_minimum_radius=1))

    q, _, _, shell, info, bnd, _ = sp.site_release_marginals(gl, obs, weights, coh, cfg)
    assert int(info[sp.INFO_METHOD]) == sp.METHOD_CORE_BALL
    assert int(info[sp.INFO_CORE]) == k

    # 0/1 REF/ALT swap equivariance.
    qs, _, _, shells, infos, bnds, _ = sp.site_release_marginals(
        np.ascontiguousarray(gl[:, ::-1]), obs, weights, np.ascontiguousarray(coh[:, ::-1]), cfg
    )
    assert int(infos[sp.INFO_METHOD]) == sp.METHOD_CORE_BALL
    assert_allclose(qs, 1.0 - q, **_FTOL)
    assert_allclose(shells, shell, **_FTOL)
    assert_allclose(bnds, bnd, **_FTOL)

    # Founder permutation equivariance.
    perm = np.array([5, 4, 1, 0, 9, 8, 11, 10, 3, 2, 7, 6], dtype=np.int64)
    sperm = np.append(perm, k)
    qp, _, _, shellp, _, bndp, _ = sp.site_release_marginals(
        gl, obs, np.ascontiguousarray(weights[:, sperm, :][:, :, sperm]), coh, cfg
    )
    assert_allclose(qp, q[perm], **_FTOL)
    assert_allclose(shellp, shell[perm], **_FTOL)
    assert_allclose(bndp, bnd, **_FTOL)


# ---------------------------------------------------------------------------
# L-07: release._overflow_content integer g_idx keys
# ---------------------------------------------------------------------------


def test_l07_overflow_content_linear_and_shared_anchor():
    """_overflow_content avoids tuple re-hashing across bad blocks, keeps source_anchor schema & list sharing."""
    rng = np.random.default_rng(446107)
    b_f, k, n_sites, a_cnt = 1200, 12, 4, 4
    base = np.tile(np.arange(k, dtype=np.int32)[:, None], (1, b_f))
    panels = []
    for p_i in range(a_cnt):
        arr = base.copy()
        # Make every odd block (600 bad blocks) vary on row p_i % k while 600 even blocks form the long anchor.
        arr[p_i % k, 1::2] = k + (p_i % 3)
        panels.append(arr)
    cat = rng.integers(0, 2, size=(k + 4, n_sites), dtype=np.int8)
    cat[k:, :] = 1 - cat[0, :]
    prepared = (cat,) * b_f
    nom = base.copy()
    nom[0, 1::2] = k
    nom[k - 1, 1] = 999
    axes = ReleaseAxes(0, b_f, nom, np.arange(0, b_f * n_sites, n_sites, dtype=np.int64))
    fam = dict(start=0, stop=b_f, panels=tuple(panels), representative_prior="smaller_k")
    comp = FounderComponent(0, b_f, base)

    t0 = time.perf_counter()
    updates, diag = _overflow_content(fam, 0, b_f, axes, prepared, comp)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert len(updates) == b_f // 2
    assert len(diag["local_groups"]) == a_cnt * (b_f // 2)
    # Schema preserved and identical anchor lists are shared by reference in RAM across bad blocks.
    first_by_anchor: dict[tuple[int, ...], list[int]] = {}
    for entry in diag["local_groups"]:
        anc = entry["source_anchor"]
        assert isinstance(anc, list) and len(anc) == b_f // 2
        key = tuple(anc)
        if key in first_by_anchor:
            assert anc is first_by_anchor[key]
        else:
            first_by_anchor[key] = anc


# ---------------------------------------------------------------------------
# L-08: release._terminal_anchor_masks hoisted row lookup
# ---------------------------------------------------------------------------


def _ref_terminal_anchor_masks(paths, panel, lo, hi, bad, prepared_alleles):
    if prepared_alleles is None or not bad or len({len(path) for path in paths}) != 1:
        return {}
    bad_set = set(bad)
    good = [block for block in range(hi - lo) if block not in bad_set]
    if not good:
        return {}
    by_anchor = []
    for path in paths:
        keys = [tuple(map(int, row[good])) for row in path]
        if len(set(keys)) != len(keys):
            return {}
        by_anchor.append(dict(zip(keys, path, strict=False)))
    if any(set(value) != set(by_anchor[0]) for value in by_anchor[1:]):
        return {}
    displayed = np.asarray(panel.rows)[:, lo - panel.start : hi - panel.start]
    result = {}
    for local in bad:
        alleles = np.asarray(prepared_alleles[lo + local], dtype=np.int8)
        matched = np.zeros(len(displayed), dtype=bool)
        mask = np.zeros((len(displayed), alleles.shape[1]), dtype=bool)
        for index, row in enumerate(displayed):
            anchor = tuple(map(int, row[good]))
            if anchor not in by_anchor[0]:
                continue
            identities = [int(value[anchor][local]) for value in by_anchor]
            if int(row[local]) not in identities:
                continue
            data = alleles[identities]
            matched[index] = True
            mask[index] = np.any(data < 0, axis=0) | np.any(data != data[0], axis=0)
        result[local] = (matched, mask)
    return result


def test_l08_terminal_anchor_masks_parity_invariance_and_linear():
    """Hoisted _terminal_anchor_masks matches reference across edge cases, symmetries, and large B_f."""
    rng = np.random.default_rng(446108)
    for trial in range(25):
        lo = int(rng.integers(0, 3))
        width = int(rng.integers(2, 8))
        hi = lo + width
        k = int(rng.integers(0, 5))
        n_paths = int(rng.integers(2, 5))
        base = rng.integers(0, 3, size=(k, width), dtype=np.int32)
        if k > 0 and trial % 3 != 0:
            base[:, 0] = np.arange(k, dtype=np.int32)
        bad = tuple(sorted(int(x) for x in rng.choice(width, size=int(rng.integers(0, width + 1)), replace=False)))
        paths = []
        for pi in range(n_paths):
            arr = base.copy()
            if k > 0 and pi > 0 and bad:
                for b in bad:
                    r = int(rng.integers(0, k))
                    arr[r, b] = int(rng.integers(0, 5))
                if trial % 7 == 0:
                    arr[0, 0] = 99  # mismatched anchor set
                arr = arr[rng.permutation(k)]
            paths.append(arr)
        disp = np.vstack([base, rng.integers(0, 5, size=(2, width), dtype=np.int32)]) if k > 0 else np.empty((0, width), dtype=np.int32)
        p_start = lo
        axes = ReleaseAxes(p_start, p_start + width, disp, np.arange(0, width * 4, 4, dtype=np.int64))
        prepared = tuple(rng.integers(-1, 2, size=(100, 4), dtype=np.int8) for _ in range(hi))
        got = _terminal_anchor_masks(tuple(paths), axes, lo, hi, bad, prepared)
        ref = _ref_terminal_anchor_masks(tuple(paths), axes, lo, hi, bad, prepared)
        assert set(got) == set(ref)
        for b in ref:
            assert_array_equal(got[b][0], ref[b][0])
            assert_array_equal(got[b][1], ref[b][1])

        # 0/1 swap invariance (preserving -1).
        got_s = _terminal_anchor_masks(tuple(paths), axes, lo, hi, bad, tuple(complement_calls(a) for a in prepared))
        assert set(got_s) == set(got)
        for b in got:
            assert_array_equal(got_s[b][0], got[b][0])
            assert_array_equal(got_s[b][1], got[b][1])

    # Linearity at B_f = 1600, |bad| = 800, K = 20, A = 3.
    b_f, k, n_sites = 1600, 20, 2
    base_l = np.tile(np.arange(k, dtype=np.int32)[:, None], (1, b_f))
    alt1 = base_l.copy()
    alt2 = base_l.copy()
    alt1[:, 1::2] = (alt1[:, 1::2] + 1) % (k + 2)
    alt2[:, 1::2] = (alt2[:, 1::2] + 2) % (k + 2)
    cat = rng.integers(0, 2, size=(k + 2, n_sites), dtype=np.int8)
    axes_l = ReleaseAxes(0, b_f, base_l, np.arange(0, b_f * n_sites, n_sites, dtype=np.int64))
    t0 = time.perf_counter()
    res_l = _terminal_anchor_masks((base_l, alt1, alt2), axes_l, 0, b_f, tuple(range(1, b_f, 2)), (cat,) * b_f)
    assert time.perf_counter() - t0 < 2.0
    assert len(res_l) == b_f // 2


# ---------------------------------------------------------------------------
# L-09: release._sweep_overlaps, _sort_continuation, release_founders
# ---------------------------------------------------------------------------


def test_l09_sweep_overlaps_and_lazy_continuation_sort():
    """_sweep_overlaps matches brute force (including empty points & overlapping spans); repr runs only on ties."""
    rng = np.random.default_rng(446109)
    for include_pts in (False, True):
        for _ in range(30):
            n_spans = int(rng.integers(0, 12))
            spans = []
            for _s in range(n_spans):
                a = int(rng.integers(0, 15))
                b = a + int(rng.integers(0, 6))
                spans.append((a, b))
            n_ent = int(rng.integers(0, 20))
            entries = []
            for i in range(n_ent):
                a = int(rng.integers(0, 15))
                b = a if rng.random() < 0.25 else a + int(rng.integers(1, 6))
                entries.append((i, a, b, {"id": i, "a": a, "b": b}))
            got = _sweep_overlaps(spans, entries, include_empty_points=include_pts)
            ref = [
                [
                    payload
                    for _, a, b, payload in entries
                    if start < stop and ((start <= a <= stop) if (include_pts and a == b) else (a < b and a < stop and b > start))
                ]
                for start, stop in spans
            ]
            assert got == ref

    class _NoRepr:
        def __repr__(self) -> str:
            raise AssertionError("repr() must not be called without a 7-key scalar tie")

    def _rec(start: int, panels) -> dict:
        return dict(
            source_start=start, source_stop=start + 2, source_level=1,
            source_decision="cont", cause="c", source_fit="f",
            representative_prior="p", evaluated_source_panels=panels,
        )

    # Single entry & distinct scalar keys never invoke repr.
    assert len(_sort_continuation([_rec(0, _NoRepr())])) == 1
    out_distinct = _sort_continuation([_rec(5, _NoRepr()), _rec(1, _NoRepr()), _rec(3, _NoRepr())])
    assert [r["source_start"] for r in out_distinct] == [1, 3, 5]

    # Exact tie on all 7 scalar keys uses repr order ("10" < "2" lexicographically) and preserves stability.
    r2 = _rec(1, (((2,),),))
    r10 = _rec(1, (((10,),),))
    r10_dup = _rec(1, (((10,),),))
    out_tie = _sort_continuation([r2, r10, r10_dup, _rec(0, _NoRepr())])
    assert out_tie[0]["source_start"] == 0
    assert out_tie[1] is r10 and out_tie[2] is r10_dup and out_tie[3] is r2


def test_l09_release_founders_scaling_and_invariance():
    """release_founders handles 1,500 components & 1,500 families plus 1,000 bad-block cuts without O(B^2)."""
    n_comp = 1500
    comp_panels = []
    panels = []
    alts = []
    prepared = []
    for c in range(n_comp):
        lo = 2 * c
        rows = np.array([[0, 0], [1, 1]], dtype=np.int32)
        comp_panels.append(ReleaseAxes(lo, lo + 2, rows, np.array([0, 1], dtype=np.int64)))
        pos = np.array([10 * lo + 1, 10 * lo + 2], dtype=np.int64)
        calls = np.array([[0, 0], [1, 1]], dtype=np.int8)
        panels.append((pos, calls))
        prepared.extend([np.array([[0], [1], [1]], dtype=np.int8)] * 2)
        if c % 3 == 0:
            alts.append(dict(start=lo, stop=lo + 2, reason="equal_F", panels=(rows, np.array([[0, 1], [1, 0]], dtype=np.int32))))
        elif c % 3 == 1:
            alts.append(dict(start=lo, stop=lo + 2, reason="count", status="count_unverified", panels=()))
        else:
            alts.append(dict(start=lo, stop=lo + 2, reason="unresolved_search", unresolved_search=True, panels=(rows,)))

    t0 = time.perf_counter()
    rel = release_founders(comp_panels, panels, list(reversed(alts)), prepared_alleles=prepared)
    assert time.perf_counter() - t0 < 3.0
    assert rel.founder_continuity_breaks == n_comp // 3
    assert rel.assembly_count_unverified_records == n_comp // 3
    assert rel.assembly_continuation_unverified_records == n_comp // 3
    # Every component's segment gets only its own single overlapping family's annotations.
    assert all(len(seg.ambiguity) <= 1 and len(seg.count_unverified) <= 1 and len(seg.continuation_unverified) <= 1 for seg in rel.segments)

    # Single component with 1,000 disjoint 1-block bad cuts + boundary point intervals.
    b_big = 2000
    rows_big = np.vstack([np.zeros(b_big, dtype=np.int32), np.ones(b_big, dtype=np.int32)])
    alt_big = rows_big.copy()
    alt_big[0, 1::2] = 2
    axes_big = ReleaseAxes(0, b_big, rows_big, np.arange(b_big, dtype=np.int64))
    pos_big = np.arange(1, b_big + 1, dtype=np.int64)
    calls_big = np.vstack([np.zeros(b_big, dtype=np.int8), np.ones(b_big, dtype=np.int8)])
    cat_big = np.array([[0], [1], [1]], dtype=np.int8)
    fam_big = dict(start=0, stop=b_big, reason="equal_F", panels=(rows_big, alt_big))
    t1 = time.perf_counter()
    rel_big = release_founders([axes_big], [(pos_big, calls_big)], [fam_big], prepared_alleles=[cat_big] * b_big)
    assert time.perf_counter() - t1 < 3.0
    assert rel_big.assembly_ambiguous_alleles == b_big // 2
    assert len(rel_big.segments) == b_big

    # Family-order permutation invariance & 0/1 swap invariance on an overlapping fixture.
    r0 = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int32)
    ax0 = ReleaseAxes(0, 4, r0, np.arange(4, dtype=np.int64))
    c0 = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int8)
    p0 = np.array([10, 20, 30, 40], dtype=np.int64)
    prep0 = [np.array([[0], [1], [1]], dtype=np.int8)] * 4
    fams = [
        dict(start=0, stop=3, reason="equal_F", panels=(r0[:, :3], np.array([[0, 1, 1], [1, 0, 0]], np.int32))),
        dict(start=1, stop=4, reason="equal_F", panels=(r0[:, 1:], np.array([[0, 2, 0], [1, 1, 1]], np.int32))),
        dict(start=0, stop=4, reason="unresolved_search", unresolved_search=True, panels=(r0,)),
        dict(start=2, stop=4, reason="count", status="count_unverified", panels=()),
    ]
    ra = release_founders([ax0], [(p0, c0)], fams, prepared_alleles=prep0)
    rb = release_founders([ax0], [(p0, c0)], list(reversed(fams)), prepared_alleles=prep0)
    assert [(s.block_start, s.block_stop, s.ambiguity, s.continuation_unverified, s.count_unverified) for s in ra.segments] == [
        (s.block_start, s.block_stop, s.ambiguity, s.continuation_unverified, s.count_unverified) for s in rb.segments
    ]
    rc = release_founders([ax0], [(p0, complement_calls(c0))], fams, prepared_alleles=[complement_calls(a) for a in prep0])
    assert rc.assembly_ambiguous_alleles == ra.assembly_ambiguous_alleles
    assert rc.founder_continuity_breaks == ra.founder_continuity_breaks


# ---------------------------------------------------------------------------
# L-10: release.identity_flags pre-grouped dict + bisect_right
# ---------------------------------------------------------------------------


def _ref_identity_flags(identity_paths, segments=None):
    output = []
    for source, (first_block, positions, offsets, rows) in enumerate(identity_paths):
        positions = np.asarray(positions, dtype=np.int64)
        offsets = np.asarray(offsets, dtype=np.int64)
        if segments is None:
            owners = [(source, first_block, first_block + len(offsets), tuple(range(len(rows))))]
        else:
            owners = [
                (index, s.block_start, s.block_stop, tuple(s.source_founder_rows))
                for index, s in enumerate(segments)
                if s.source_component == source
            ]

        def owner(block):
            return next((item for item in owners if item[1] <= first_block + block < item[2]), None)

        for flag in partner_changes(rows):
            ro = owner(flag.block)
            if ro is None:
                continue
            r_map = {row: col for col, row in enumerate(ro[3])}
            at_break = first_block + flag.block == ro[1]
            lo = (owner(flag.block - 1) if at_break else ro) or ro
            l_map = {row: col for col, row in enumerate(lo[3])}
            output.append(
                FounderIdentityFlag(
                    ro[0], r_map[flag.row], source, flag.row, first_block + flag.block,
                    int(positions[offsets[flag.block] - 1]), int(positions[offsets[flag.block]]),
                    flag.left_local_row, flag.right_local_row, lo[0],
                    tuple(l_map[r] for r in flag.left_partners),
                    tuple(r_map[r] for r in flag.right_partners),
                    bool(at_break),
                )
            )
    return tuple(output)


def test_l10_identity_flags_parity_edge_cases_and_linear():
    """identity_flags matches naive scan on sorted, unsorted, empty, gap, and overlapping segments, and scales fast."""
    rows = np.array([[0, 0, 0, 1], [0, 1, 2, 1], [1, 0, 2, 2]], dtype=np.int32)
    pos = np.array([10, 20, 30, 40], dtype=np.int64)
    off = np.array([0, 1, 2, 3], dtype=np.int64)
    id_paths = [(5, pos, off, rows)]
    assert identity_flags(id_paths, None) == _ref_identity_flags(id_paths, None)

    seg_variants = [
        [SimpleNamespace(source_component=0, block_start=5, block_stop=7, source_founder_rows=(2, 0, 1)),
         SimpleNamespace(source_component=0, block_start=7, block_stop=9, source_founder_rows=(1, 2, 0))],
        # Unsorted disjoint + empty segment.
        [SimpleNamespace(source_component=0, block_start=7, block_stop=9, source_founder_rows=(1, 2, 0)),
         SimpleNamespace(source_component=0, block_start=5, block_stop=5, source_founder_rows=(0, 1, 2)),
         SimpleNamespace(source_component=0, block_start=5, block_stop=7, source_founder_rows=(2, 0, 1))],
        # Gap (missing left owner) + missing right owner.
        [SimpleNamespace(source_component=0, block_start=6, block_stop=7, source_founder_rows=(0, 1, 2)),
         SimpleNamespace(source_component=0, block_start=8, block_stop=9, source_founder_rows=(2, 1, 0))],
        # Overlapping segments (fallback preserves first-match order).
        [SimpleNamespace(source_component=0, block_start=5, block_stop=8, source_founder_rows=(2, 0, 1)),
         SimpleNamespace(source_component=0, block_start=6, block_stop=9, source_founder_rows=(0, 1, 2))],
    ]
    for segs in seg_variants:
        assert identity_flags(id_paths, segs) == _ref_identity_flags(id_paths, segs)

    bad_seg = [SimpleNamespace(source_component=0, block_start=5, block_stop=9, source_founder_rows=(0, 0, 1))]
    with pytest.raises(InvariantError):
        identity_flags(id_paths, bad_seg)

    # Scalability: 2,000 components × 2,000 segments + 1 component with 2,000 single-block segments.
    n_c = 2000
    pair_rows = np.array([[0, 0], [0, 1], [1, 0]], np.int32)
    many_paths = [(2 * i, np.array([0, 1], np.int64), np.array([0, 1], np.int64), pair_rows) for i in range(n_c)]
    many_segs = [SimpleNamespace(source_component=i, block_start=2 * i, block_stop=2 * i + 2, source_founder_rows=(2, 0, 1)) for i in range(n_c)]
    t0 = time.perf_counter()
    got_many = identity_flags(many_paths, many_segs)
    assert time.perf_counter() - t0 < 2.0
    assert len(got_many) > 0

    b_big = 2000
    alt_parity = np.arange(b_big, dtype=np.int32) % 2
    big_rows = np.vstack([np.zeros(b_big, np.int32), alt_parity, 1 - alt_parity])
    big_segs = [SimpleNamespace(source_component=0, block_start=i, block_stop=i + 1, source_founder_rows=(i % 3, (i + 1) % 3, (i + 2) % 3)) for i in range(b_big)]
    t1 = time.perf_counter()
    got_big = identity_flags([(0, np.arange(b_big, dtype=np.int64), np.arange(b_big, dtype=np.int64), big_rows)], big_segs)
    assert time.perf_counter() - t1 < 2.0
    assert len(got_big) == b_big - 1


# ---------------------------------------------------------------------------
# L-18: hierarchy.level.plan_level O(C_lvl) consumable lookup
# ---------------------------------------------------------------------------


def test_l18_plan_level_consumable_order_extra_and_scaling(monkeypatch):
    """plan_level indexes consumable families in O(C_lvl) while preserving exact consumable input order."""
    calls = [np.array([[0, 0], [1, 1], [0, 1]], dtype=np.int8) for _ in range(6)]
    prepared = prepared_chain(calls)
    components = identity_components(prepared)
    rng = np.random.default_rng(446110)
    neutral = rng.dirichlet([1, 1, 1], size=(6, 12)) * 3.0
    ev = SimpleNamespace(neutral=neutral)
    settings = join_settings()

    # Reversed order with 2 families on component 1 and 1 on component 0 (batch (0, 2)).
    fams = [
        ReleaseFamily.from_mapping(dict(start=5, stop=6, reason="r5", panels=(components[5].rows, np.array([[0], [2]], np.int32)))),
        ReleaseFamily.from_mapping(dict(start=1, stop=2, reason="r1a", panels=(components[1].rows, np.array([[0], [2]], np.int32)))),
        ReleaseFamily.from_mapping(dict(start=0, stop=1, reason="r0", panels=(components[0].rows, np.array([[0], [2]], np.int32)))),
        ReleaseFamily.from_mapping(dict(start=1, stop=2, reason="r1b", panels=(components[1].rows, np.array([[1], [2]], np.int32)))),
    ]
    plan = hier_level.plan_level(components, prepared, ev, settings, batch_size=2, min_informative=1, release_alternatives=fams)
    task0 = plan.tasks[0]
    assert [f["reason"] for f in task0.branch_sources] == ["r1a", "r0", "r1b"]

    # Exercise ordered consumable_extra path (multi-component consumable emitted via monkeypatched component_choices).
    extra_fams = (
        ReleaseFamily.from_mapping(dict(start=1, stop=2, reason="e_last")),
        ReleaseFamily.from_mapping(dict(start=0, stop=2, reason="e_span")),
        ReleaseFamily.from_mapping(dict(start=0, stop=1, reason="e_first")),
    )
    monkeypatch.setattr(hier_level, "component_choices", lambda comps, _alts: (tuple((c,) for c in comps), extra_fams, ()))
    monkeypatch.setattr(hier_level, "common_site_masks", lambda ch, _p: (tuple(np.ones(2, bool) for _ in ch), tuple(0 for _ in ch)))
    monkeypatch.setattr(hier_level, "common_masks", lambda ch, *_a, **_kw: np.ones((len(ch), 6), bool))
    monkeypatch.setattr(hier_level, "joint_choices", lambda ch: (tuple(), 2))
    monkeypatch.setattr(hier_level, "partition", lambda comps, *_a, **_kw: SimpleNamespace(
        components=tuple(comps), ranges=((0, 2), (2, 4), (4, 6)),
        batch_samples=(np.arange(6), np.arange(6), np.arange(6)),
    ))
    plan_extra = hier_level.plan_level(components, prepared, ev, settings, batch_size=2, min_informative=1)
    assert [f["reason"] for f in plan_extra.retained] == ["e_last", "e_span", "e_first"]

    # Exercise extra-only ordered batch (no single-component matches, reversed start order) and duplicate-span fallback.
    only_extra_ordered = (
        ReleaseFamily.from_mapping(dict(start=0, stop=2, reason="o2")),
        ReleaseFamily.from_mapping(dict(start=0, stop=3, reason="o3")),
    )
    monkeypatch.setattr(hier_level, "component_choices", lambda comps, _alts: (tuple((c,) for c in comps), only_extra_ordered, ()))
    monkeypatch.setattr(hier_level, "partition", lambda comps, *_a, **_kw: SimpleNamespace(
        components=tuple(comps), ranges=((0, 4), (4, 6)), batch_samples=(np.arange(6), np.arange(6)),
    ))
    plan_ord_extra = hier_level.plan_level(components, prepared, ev, settings, batch_size=4, min_informative=1)
    assert [f["reason"] for f in plan_ord_extra.retained] == ["o2", "o3"]

    only_extra_rev = (
        ReleaseFamily.from_mapping(dict(start=1, stop=3, reason="r2")),
        ReleaseFamily.from_mapping(dict(start=0, stop=2, reason="r1")),
    )
    monkeypatch.setattr(hier_level, "component_choices", lambda comps, _alts: (tuple((c,) for c in comps), only_extra_rev, ()))
    plan_ord_rev = hier_level.plan_level(components, prepared, ev, settings, batch_size=4, min_informative=1)
    assert [f["reason"] for f in plan_ord_rev.retained] == ["r2", "r1"]

    only_extra = (
        ReleaseFamily.from_mapping(dict(start=0, stop=2, reason="x2")),
        ReleaseFamily.from_mapping(dict(start=0, stop=1, reason="x1")),
    )
    comps_dup = (FounderComponent(0, 2, components[0].rows),) * 2
    monkeypatch.setattr(hier_level, "component_choices", lambda comps, _alts: (tuple((c,) for c in comps), only_extra, ()))
    monkeypatch.setattr(hier_level, "partition", lambda comps, *_a, **_kw: SimpleNamespace(
        components=tuple(comps), ranges=((0, 2),), batch_samples=(np.arange(6),),
    ))
    plan_dup = hier_level.plan_level(comps_dup, prepared, ev, settings, batch_size=2, min_informative=1)
    assert [f["reason"] for f in plan_dup.retained] == ["x2", "x1"]

    # Scalability at C_lvl = 1,200 with 1,200 consumable families in reversed order.
    n_lvl = 1200
    comps_big = tuple(FounderComponent(i, i + 1, np.array([[0], [1]], np.int32)) for i in range(n_lvl))
    prep_big = (prepared[0],) * n_lvl
    cons_big = tuple(ReleaseFamily.from_mapping(dict(start=i, stop=i + 1, reason=f"f{i}")) for i in range(n_lvl - 1, -1, -1))
    monkeypatch.setattr(hier_level, "component_choices", lambda comps, _alts: (tuple((c,) for c in comps), cons_big, ()))
    monkeypatch.setattr(hier_level, "joint_choices", lambda _ch: ((), 1))
    monkeypatch.setattr(hier_level, "partition", lambda comps, *_a, **_kw: SimpleNamespace(
        components=tuple(comps),
        ranges=tuple((i, min(i + 2, n_lvl)) for i in range(0, n_lvl, 2)),
        batch_samples=tuple(np.arange(6) for _ in range(0, n_lvl, 2)),
    ))
    t0 = time.perf_counter()
    plan_big = hier_level.plan_level(comps_big, prep_big, ev, settings, batch_size=2, min_informative=1)
    assert time.perf_counter() - t0 < 2.0
    assert len(plan_big.tasks) == n_lvl // 2


# ---------------------------------------------------------------------------
# Overloads & JOIN_CODE_ROOTS closure
# ---------------------------------------------------------------------------


def test_overloads_and_join_code_roots_intact():
    """Zero undeclared/duplicate kernel overloads across edited allele modules; JOIN_CODE_ROOTS unchanged."""
    target_mods = {cavity.__name__, gap_refit.__name__, sp.__name__}
    exact_checked = {
        (cavity.__name__, "_accum_bin_pair_emissions"),
        (cavity.__name__, "_emission_grid_core"),
        (cavity.__name__, "_emission_grid_blocks"),
        (cavity.__name__, "_accum_block_rescue"),
        (sp.__name__, "_symmetric_ball_marginals"),
    }
    seen_exact = set()
    for decl in declarations():
        if decl.module not in target_mods:
            continue
        assert decl.cache is True, f"{decl.module}.{decl.function} missing cache=True"
        assert len(decl.overloads) == len(set(decl.overloads)), f"duplicate overload on {decl.module}.{decl.function}"
        key = (decl.module, decl.function)
        if key in exact_checked:
            seen_exact.add(key)
            for sig in decl.overloads:
                decl.dispatcher.compile(sig)
            assert set(decl.dispatcher.signatures) == set(decl.overloads), (
                f"signature mismatch on {key}: {set(decl.dispatcher.signatures) ^ set(decl.overloads)}"
            )
        else:
            extra = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert not extra, f"undeclared overload on {decl.module}.{decl.function}: {extra}"
    assert seen_exact == exact_checked

    closure = set(dependency_closure(JOIN_CODE_ROOTS))
    for mod in (
        "haplotype_reconstruction.science.assembly.alleles.gap_refit",
        "haplotype_reconstruction.science.assembly.alleles.cavity",
        "haplotype_reconstruction.science.assembly.alleles.site_posterior",
        "haplotype_reconstruction.science.assembly.release",
        "haplotype_reconstruction.science.assembly.hierarchy.level",
    ):
        assert mod not in closure
