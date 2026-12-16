"""Regression and parity tests for v4.47.0 LINEAR-RAM fixes in phase & gap_refit (I47-12b).

Covers:
- §4 Row 7 (``science/assembly/alleles/gap_refit.py`` + ``cavity.py``): sample-chunked ``em_full + cav``
  in ``cavity_zipper_unmask`` and ``gap_refit_component`` (including whole-block rescue ``site_flip_floor``
  hinge summed across chunks before thresholding, wide sub-bins, ``T2-26`` fail-closed relapse rollback,
  ``return_cavity=True/False``, all three Pass-2 refit branches including recursive midpoint checkpointing,
  log-space fallback, ``search_alleles_reversed``, REF/ALT swap equivariance, and chromosome-mirror symmetry).
- §4 Row 10 (``science/phase/release_kernels.py``): single-bin streaming CSR and tiled mergesort fallback
  for unsorted ``site_bin`` in ``site_posteriors`` (dense 1-bin/site, multi-site/bin, descending, multi-tile
  unsorted, K=30, misread, flips + own_state, Fortran alleles, empty/pruned bins, bounded RSS).
- §4 Row 13 (``science/phase/component.py``): caller-``allocate``-backed chunked ``component_emissions``
  (packed & recompute, plus ``float64`` streaming above threshold), streaming ``phase_contig`` releases/agreed/
  chains in bounded wave sub-batches, immediate release deallocation, ``withhold_local_phase`` parity,
  ``PhaseMemo`` pause/resume with deferred ``withhold_local_phase`` (``_orientation_flip_starts``), and
  multi-component ``PhaseMemo`` resume with slim ``SampleRelease`` shells + ``skip_final_component=True``.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.phase import PhaseComponentInputs, SampleRelease
from haplotype_reconstruction.science.assembly.alleles import cavity, gap_refit
from haplotype_reconstruction.science.assembly.parameters import GapRefitParameters
from haplotype_reconstruction.science.painting.emissions import pack_emissions
from haplotype_reconstruction.science.phase import agreement as agreement_mod
from haplotype_reconstruction.science.phase import component as comp_mod
from haplotype_reconstruction.science.phase import release_kernels as rk
from haplotype_reconstruction.science.phase.component import PhaseWorkspace, component_emissions, phase_component, phase_contig
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.shared.alleles import complement_calls
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE
from haplotype_reconstruction.stages.phase.records import PhaseMemo
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.mapped import mapped_array
from tests.methods.phase import _fp_builders as fb

# Well above float64 reduction-order/FMA drift across chunk boundaries and well below any decision scale (AGENTS.md §2.6).
_FTOL = dict(rtol=1e-9, atol=1e-10)
# Slightly wider tolerance for iterative site_release_marginals posteriors across chunked float64 HMM sums.
_POST_TOL = dict(rtol=1e-8, atol=1e-9)
# float32 tolerance for chain_support stored in float32.
_F32_TOL = dict(rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# Row 7: gap_refit sample-chunked em_full + cav
# ---------------------------------------------------------------------------


def _gl_from_dosage(dosage: np.ndarray, err: float = 0.005) -> np.ndarray:
    """Deterministic sharp genotype likelihoods from diploid dosage (0, 1, 2)."""
    table = np.array(
        [
            [1.0 - 2.0 * err, err, err],
            [err, 1.0 - 2.0 * err, err],
            [err, err, 1.0 - 2.0 * err],
        ],
        dtype=np.float64,
    )
    return table[dosage]


def _make_gap_fixture(
    seed: int = 7,
    *,
    k: int = 4,
    blocks: int = 10,
    spb: int = 8,
    n_samples: int = 10,
    dup_blocks: tuple[int, ...] = (3, 4, 6),
    trapped_twin_block: int | None = None,
    invert_dup: bool = False,
):
    """Build a synthetic component where founder ``k - 1`` is copied from founder ``0`` on ``dup_blocks``."""
    rng = np.random.default_rng(seed)
    length = blocks * spb
    h_true = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    # Keep distinct founder signatures in every block so cavity HMM anchors cleanly.
    for b in range(blocks):
        lo = b * spb
        for r in range(min(k, spb)):
            h_true[r, lo + r] = 1 - h_true[r, lo + r]
    if invert_dup:
        for b in dup_blocks:
            lo, hi = b * spb, (b + 1) * spb
            h_true[0, lo:hi] = 0
            h_true[1, lo:hi] = (np.arange(spb) & 1).astype(np.int8)
            h_true[k - 1, lo:hi] = 1
    h_inf = h_true.copy()
    for b in dup_blocks:
        h_inf[k - 1, b * spb : (b + 1) * spb] = h_true[0, b * spb : (b + 1) * spb]
    if trapped_twin_block is not None:
        lo, hi = trapped_twin_block * spb, (trapped_twin_block + 1) * spb
        h_true[k - 1, lo:hi] = h_true[0, lo:hi]
        h_inf[k - 1, lo:hi] = h_true[0, lo:hi]

    # Sample 0 carries (k - 1, 1) across all blocks (single carrier of founder k - 1 on dup_blocks).
    # Samples 1 and 2 carry (k - 1, 1) on the outer anchor blocks (0, 1, blocks-2, blocks-1) so founder k - 1
    # exceeds established_carriers, and carry (2, 1) across the interior so dup_blocks stay single-carrier.
    pairs = [(k - 1, 1), (2, 1), (2, 0)]
    pool = [(0, 1), (0, 2), (1, 2), (2, 1), (0, 0), (1, 1), (2, 2), (0, 2), (1, 0)]
    while len(pairs) < n_samples:
        pairs.append(pool[(len(pairs) - 1) % len(pool)])
    dosage = np.empty((n_samples, length), dtype=np.int64)
    for s_idx, (a, b_f) in enumerate(pairs):
        dosage[s_idx] = h_true[a] + h_true[b_f]
    if invert_dup and n_samples >= 3:
        dup_set = set(dup_blocks)
        for b in (0, 1, blocks - 2, blocks - 1):
            if b not in dup_set:
                lo, hi = b * spb, (b + 1) * spb
                dosage[1, lo:hi] = h_true[k - 1, lo:hi] + h_true[1, lo:hi]
                dosage[2, lo:hi] = h_true[k - 1, lo:hi] + h_true[2, lo:hi]
    gl = _gl_from_dosage(dosage, err=0.002)
    obs = np.ones((n_samples, length), dtype=np.bool_)
    coh = np.full((n_samples, length, 2), 0.25, dtype=np.float64)
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    iv = np.full(blocks - 1, 0.002, dtype=np.float64)
    mult = gap_refit.local_row_multiplicity(h_inf, starts, stops)
    return h_inf, h_inf.copy(), mult, gl, obs, coh, starts, stops, iv


@pytest.mark.parametrize("chunk_samples", [1, 2, 3])
@pytest.mark.parametrize("wide_subbins", [False, True])
@pytest.mark.parametrize("return_cavity", [False, True])
def test_row7_cavity_zipper_unmask_chunked_parity_and_bound(monkeypatch, chunk_samples, wide_subbins, return_cavity):
    """Multi-chunk cavity_zipper_unmask matches single-chunk exactly while bounding per-chunk 4D sample count."""
    h_inf, _h_rel, mult, gl, obs, coh, starts, stops, iv = _make_gap_fixture(
        seed=13, k=4, blocks=10, spb=16, n_samples=7, dup_blocks=(2, 3, 5, 7), invert_dup=True
    )
    site_morgans = np.linspace(0.0, 0.08, gl.shape[1]) if wide_subbins else None
    params = GapRefitParameters(established_carriers=1.5)

    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    ref = gap_refit.cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01,
        params, return_cavity=return_cavity, site_morgans=site_morgans,
    )
    assert np.any(ref.unmasked)

    n_sub = len(starts) if ref.subbins is None else len(ref.subbins.starts)
    s = h_inf.shape[0] + 1
    per_sample = 8 * n_sub * (2 * s * s + s + 2)
    budget = chunk_samples * per_sample
    assert gap_refit._cavity_sample_chunk_size(gl.shape[0], n_sub, s, budget, include_em_full=True) == chunk_samples

    seen_n: list[int] = []
    orig_grid = gap_refit._emission_grid_with_code2_pair

    def _spy_grid(h, g, o, lw, st, sp):
        seen_n.append(int(g.shape[0]))
        return orig_grid(h, g, o, lw, st, sp)

    monkeypatch.setattr(gap_refit, "_emission_grid_with_code2_pair", _spy_grid)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", budget)
    got = gap_refit.cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01,
        params, return_cavity=return_cavity, site_morgans=site_morgans,
    )

    assert seen_n and max(seen_n) <= chunk_samples
    assert_array_equal(got.unmasked, ref.unmasked)
    assert got.iterations == ref.iterations
    assert got.relapse_budget_exhausted == ref.relapse_budget_exhausted
    assert_allclose(got.delta_own, ref.delta_own, **_FTOL)
    assert_allclose(got.carrier_mass, ref.carrier_mass, **_FTOL)
    if return_cavity:
        assert got.cavity is not None and ref.cavity is not None
        assert got.slots is not None and ref.slots is not None
        assert_allclose(got.cavity, ref.cavity, **_FTOL)
        assert_array_equal(got.slots, ref.slots)
        assert got.sub_carrier_mass is not None and ref.sub_carrier_mass is not None
        assert_allclose(got.sub_carrier_mass, ref.sub_carrier_mass, **_FTOL)
    else:
        assert got.cavity is None and got.slots is None


def test_row7_wb_rescue_site_flip_floor_hinge_summed_across_chunks():
    """Raw site flips sum across sample chunks BEFORE subtracting site_flip_floor (non-additive hinge check)."""
    h_inf, _h_rel, _mult, gl, obs, coh, starts, stops, iv = _make_gap_fixture(
        seed=21, k=4, blocks=6, spb=6, n_samples=4, dup_blocks=(2,)
    )
    k, blocks = h_inf.shape[0], len(starts)
    # Give samples 0 and 1 identical single-site disagreement against row 0/3 at block 2 so each contributes ~half.
    # Floor is chosen strictly between 1 sample's flip and 2 samples' combined flip.
    gl[1] = gl[0].copy()
    em_full, em_unc, em_self_c2, em_c2_c2 = cavity._emission_grid_with_code2_pair(h_inf, gl, obs, coh, starts, stops)
    sub_recomb = cavity.block_recombination_probability(iv, float(COPYING_RATE), blocks)
    blk_st = np.arange(blocks, dtype=np.int64)
    blk_sp = np.arange(1, blocks + 1, dtype=np.int64)
    active = np.zeros(blocks, dtype=np.bool_)
    active[2] = True
    cid = gap_refit._allele_class_ids(h_inf, starts, stops, active)
    eval_mask = np.zeros((k, blocks), dtype=np.bool_)
    eval_mask[0, 2] = True
    eval_mask[3, 2] = True
    pm = np.zeros((k, blocks), dtype=np.bool_)
    sub_w = (stops - starts).astype(np.float64)

    # Measure single-sample vs two-sample flip excess at floor = 0, then pick a mid-point floor.
    _, _, _, _, _, _, pf_zero_1 = gap_refit._run_wb_rescue(
        em_full[:1], em_full[:1], em_unc[:1], em_self_c2[:1], sub_recomb, iv, float(COPYING_RATE), 0.01,
        blk_st, blk_sp, active, cid, eval_all_rows=False, em_c2_c2=em_c2_c2[:1], partner_unmasked_sub=pm,
        sub_weights=sub_w, h_inf=h_inf, gl=gl[:1], observed=obs[:1], law=coh[:1],
        sub_starts=starts, sub_stops=stops, eval_flip_mask=eval_mask, site_flip_floor=0.0,
    )
    _, _, _, _, _, _, pf_zero_all = gap_refit._run_wb_rescue(
        em_full, em_full, em_unc, em_self_c2, sub_recomb, iv, float(COPYING_RATE), 0.01,
        blk_st, blk_sp, active, cid, eval_all_rows=False, em_c2_c2=em_c2_c2, partner_unmasked_sub=pm,
        sub_weights=sub_w, h_inf=h_inf, gl=gl, observed=obs, law=coh,
        sub_starts=starts, sub_stops=stops, eval_flip_mask=eval_mask, site_flip_floor=0.0,
    )
    # Pick floor inside (0.6 * max_single, 0.9 * max_all) when positive, else 0.5.
    n_act, n_flip, entries = gap_refit._wb_flip_layout(active, blk_st, blk_sp, cid, starts, stops, eval_mask, blocks, k, False)
    assert n_act == 1 and n_flip > 0
    probe_1 = np.zeros(n_flip, dtype=np.float64)
    gap_refit._run_wb_rescue(
        em_full[:1], em_full[:1], em_unc[:1], em_self_c2[:1], sub_recomb, iv, float(COPYING_RATE), 0.01,
        blk_st, blk_sp, active, cid, eval_all_rows=False, em_c2_c2=em_c2_c2[:1], partner_unmasked_sub=pm,
        sub_weights=sub_w, h_inf=h_inf, gl=gl[:1], observed=obs[:1], law=coh[:1],
        sub_starts=starts, sub_stops=stops, eval_flip_mask=eval_mask, site_flip_floor=0.0, ext_flip_acc=probe_1,
    )
    probe_all = np.zeros(n_flip, dtype=np.float64)
    for s0 in range(gl.shape[0]):
        s1 = s0 + 1
        gap_refit._run_wb_rescue(
            em_full[s0:s1], em_full[s0:s1], em_unc[s0:s1], em_self_c2[s0:s1], sub_recomb, iv, float(COPYING_RATE), 0.01,
            blk_st, blk_sp, active, cid, eval_all_rows=False, em_c2_c2=em_c2_c2[s0:s1], partner_unmasked_sub=pm,
            sub_weights=sub_w, h_inf=h_inf, gl=gl[s0:s1], observed=obs[s0:s1], law=coh[s0:s1],
            sub_starts=starts, sub_stops=stops, eval_flip_mask=eval_mask, site_flip_floor=0.0, ext_flip_acc=probe_all,
        )
    max_all = float(np.max(probe_all))
    max_1 = float(np.max(probe_1))
    assert max_all > max_1 > 0.0, (max_1, max_all, pf_zero_1, pf_zero_all)
    mid_floor = 0.5 * (max_1 + max_all)

    ref_out = gap_refit._run_wb_rescue(
        em_full, em_full, em_unc, em_self_c2, sub_recomb, iv, float(COPYING_RATE), 0.01,
        blk_st, blk_sp, active, cid, eval_all_rows=False, em_c2_c2=em_c2_c2, partner_unmasked_sub=pm,
        sub_weights=sub_w, h_inf=h_inf, gl=gl, observed=obs, law=coh,
        sub_starts=starts, sub_stops=stops, eval_flip_mask=eval_mask, site_flip_floor=mid_floor,
    )
    acc = np.zeros(n_flip, dtype=np.float64)
    got_l = np.zeros((k, blocks), dtype=np.float64)
    got_r = np.zeros((k, blocks), dtype=np.float64)
    got_c = np.zeros((k, blocks), dtype=np.float64)
    got_do = np.zeros((k, blocks), dtype=np.float64)
    got_dm = np.zeros((k, blocks), dtype=np.float64)
    for s0 in range(gl.shape[0]):
        s1 = s0 + 1
        lc, rc, cc, _cm, doc, dmc, _pf = gap_refit._run_wb_rescue(
            em_full[s0:s1], em_full[s0:s1], em_unc[s0:s1], em_self_c2[s0:s1], sub_recomb, iv, float(COPYING_RATE), 0.01,
            blk_st, blk_sp, active, cid, eval_all_rows=False, em_c2_c2=em_c2_c2[s0:s1], partner_unmasked_sub=pm,
            sub_weights=sub_w, h_inf=h_inf, gl=gl[s0:s1], observed=obs[s0:s1], law=coh[s0:s1],
            sub_starts=starts, sub_stops=stops, eval_flip_mask=eval_mask, site_flip_floor=mid_floor, ext_flip_acc=acc,
        )
        got_l += lc
        got_r += rc
        got_c += cc
        got_do += doc
        got_dm += dmc
    got_pf = np.zeros((k, blocks), dtype=np.float64)
    gap_refit._finalize_wb_flip(acc, entries, mid_floor, got_pf)

    # Confirm the naive per-chunk hinge would have dropped below ref (strictly 0 on each sample < mid_floor).
    assert float(np.max(got_pf)) > 0.0
    for got_arr, ref_arr in (
        (got_l, ref_out[0]), (got_r, ref_out[1]), (got_c, ref_out[2]),
        (got_do, ref_out[4]), (got_dm, ref_out[5]), (got_pf, ref_out[6]),
    ):
        assert_allclose(got_arr, ref_arr, **_FTOL)


def test_row7_gap_refit_component_all_pass2_branches_and_symmetries(monkeypatch):
    """gap_refit_component matches single-chunk across Pass-1 capture, single-pass elig_cav, recursive bisect,
    log-space fallback, search_alleles_reversed, REF/ALT swap, and chromosome mirror."""
    h_inf, h_rel, mult, gl, obs, coh, starts, stops, iv = _make_gap_fixture(
        seed=31, k=4, blocks=12, spb=20, n_samples=8, dup_blocks=(2, 4, 6, 8, 9), invert_dup=True
    )
    # Keep all 5 dup_blocks recovering cleanly; test 1, 2, and 6-slice budgets (bisect, elig_cav, active_cav).
    params = GapRefitParameters(established_carriers=1.5)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    ref = gap_refit.gap_refit_component(
        h_inf, h_rel, mult, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01, params
    )
    assert np.count_nonzero(ref.recovered) >= 2

    # Budget = 1 forces sample_chunk = 1 AND recursive midpoint bisect (per_slice_bytes > budget) on Pass 2.
    # Budget covering 1..2 slices also exercises the intermediate elig_cav / active_cav branches.
    span_calls = [0]
    orig_span = gap_refit._cavity_span_lanes

    def _spy_span(*args, **kwargs):
        span_calls[0] += 1
        return orig_span(*args, **kwargs)

    monkeypatch.setattr(gap_refit, "_cavity_span_lanes", _spy_span)
    s = h_inf.shape[0] + 1
    per_slice = 8 * gl.shape[0] * s * s
    for budget in (1, per_slice * 2, per_slice * 6):
        monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", budget)
        got = gap_refit.gap_refit_component(
            h_inf, h_rel, mult, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01, params
        )
        assert_array_equal(got.unmasked, ref.unmasked)
        assert_array_equal(got.nondrop_passed, ref.nondrop_passed)
        assert_array_equal(got.calls, ref.calls)
        assert_array_equal(got.called_counts, ref.called_counts)
        assert_allclose(got.posterior_alt, ref.posterior_alt, **_POST_TOL)
        assert_allclose(got.nondrop_llr, ref.nondrop_llr, **_POST_TOL)
        assert_allclose(got.delta_own, ref.delta_own, **_FTOL)
        assert_allclose(got.carrier_mass, ref.carrier_mass, **_FTOL)
    assert span_calls[0] > 0  # confirms recursive midpoint checkpointing fired on budget=1

    # Wide sub-bins + recursive bisect + log-space fallback (zero Morgan intervals force has_tiny_edge -> is_log=True).
    site_m = np.linspace(0.0, 0.09, gl.shape[1])
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    ref_wide = gap_refit.gap_refit_component(
        h_inf, h_rel, mult, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01, params, site_morgans=site_m
    )
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1)
    got_wide = gap_refit.gap_refit_component(
        h_inf, h_rel, mult, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01, params, site_morgans=site_m
    )
    assert_array_equal(got_wide.unmasked, ref_wide.unmasked)
    assert_array_equal(got_wide.calls, ref_wide.calls)
    assert_allclose(got_wide.posterior_alt, ref_wide.posterior_alt, **_POST_TOL)

    iv_zero = np.zeros_like(iv)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    ref_log = gap_refit.gap_refit_component(
        h_inf, h_rel, mult, gl, obs, coh, starts, stops, iv_zero, float(COPYING_RATE), 0.01, params
    )
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1)
    got_log = gap_refit.gap_refit_component(
        h_inf, h_rel, mult, gl, obs, coh, starts, stops, iv_zero, float(COPYING_RATE), 0.01, params
    )
    assert_array_equal(got_log.unmasked, ref_log.unmasked)
    assert_array_equal(got_log.calls, ref_log.calls)
    assert_allclose(got_log.posterior_alt, ref_log.posterior_alt, **_POST_TOL)

    # REF/ALT swap equivariance, search_alleles_reversed, and chromosome mirror under chunked mode.
    got_rev_flag = gap_refit.gap_refit_component(
        h_inf, h_rel, mult, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01, params,
        search_alleles_reversed=True,
    )
    assert_array_equal(got_rev_flag.calls, ref.calls)
    assert_allclose(got_rev_flag.posterior_alt, ref.posterior_alt, **_POST_TOL)

    got_swap = gap_refit.gap_refit_component(
        np.ascontiguousarray(complement_calls(h_inf)),
        np.ascontiguousarray(complement_calls(h_rel)),
        mult,
        np.ascontiguousarray(gl[..., ::-1]),
        obs,
        np.ascontiguousarray(coh[..., ::-1]),
        starts, stops, iv, float(COPYING_RATE), 0.01, params,
    )
    assert_array_equal(got_swap.unmasked, ref.unmasked)
    assert_array_equal(got_swap.calls, complement_calls(ref.calls))
    assert_allclose(got_swap.posterior_alt, 1.0 - ref.posterior_alt, **_POST_TOL)

    got_mir = gap_refit.gap_refit_component(
        np.ascontiguousarray(h_inf[:, ::-1]),
        np.ascontiguousarray(h_rel[:, ::-1]),
        np.ascontiguousarray(mult[:, ::-1]),
        np.ascontiguousarray(gl[:, ::-1]),
        np.ascontiguousarray(obs[:, ::-1]),
        np.ascontiguousarray(coh[:, ::-1]),
        starts, stops, np.ascontiguousarray(iv[::-1]),
        float(COPYING_RATE), 0.01, params,
    )
    assert_array_equal(got_mir.unmasked[:, ::-1], ref.unmasked)
    assert_array_equal(got_mir.calls[:, ::-1], ref.calls)


def test_row7_chunked_preserves_t2_26_relapse_rollback(monkeypatch):
    """Chunked cavity_zipper_unmask preserves I47-06 T2-26 fail-closed relapse rollback."""
    k, blocks, spb, n = 4, 8, 4, 6
    h_inf, h_rel, mult, gl, obs, coh, starts, stops, iv = _make_gap_fixture(
        seed=41, k=k, blocks=blocks, spb=spb, n_samples=n, dup_blocks=tuple(range(1, 7))
    )
    orig_stats = gap_refit._cavity_block_stats

    def _force_stats(*args, **kwargs):
        cm, do, dm = orig_stats(*args, **kwargs)
        cm = np.maximum(cm, 10.0)
        if kwargs.get("partner_unmasked_sub") is None:
            do, dm = do.copy(), dm.copy()
            do[3, 1:7] = -50.0
            dm[3, 1:7] = -50.0
        else:
            do, dm = np.maximum(do, 50.0), np.maximum(dm, 50.0)
        return cm, do, dm

    def _force_wb(*args, **kwargs):
        eval_all = kwargs.get("eval_all_rows", False)
        pos = np.full((k, blocks), 20.0, dtype=np.float64)
        zero = np.zeros((k, blocks), dtype=np.float64)
        ext = kwargs.get("ext_flip_acc")
        if not eval_all:
            if ext is not None:
                ext[:] = 0.0
            return pos, pos, pos, zero, pos, pos, zero
        # Relapse only the leftmost still-rescued column each round.
        still_res = kwargs["eval_flip_mask"]
        cols = np.flatnonzero(np.any(still_res, axis=0))
        if ext is not None and len(cols):
            ext[0 : 0 + spb] = 100.0
        return zero, zero, zero, zero, zero, zero, zero

    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1)
    monkeypatch.setattr(gap_refit, "_cavity_block_stats", _force_stats)
    monkeypatch.setattr(gap_refit, "_run_wb_rescue", _force_wb)
    monkeypatch.setattr(gap_refit, "_relapse_round_budget", lambda _k: 2)

    res = gap_refit.cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01,
        GapRefitParameters(max_iterations=1), return_cavity=False,
    )
    assert res.relapse_budget_exhausted is True
    assert_array_equal(np.flatnonzero(res.unmasked[3]), np.arange(1, 7))


# ---------------------------------------------------------------------------
# Row 10: release_kernels.site_posteriors streaming CSR
# ---------------------------------------------------------------------------


def _dense_site_posteriors_ref(P, site_bin, alleles, gl, cohort, epsilon, flips, own_state, own_flip, misread):
    S = P.shape[1]
    m = len(site_bin)
    out = np.zeros((4, m), dtype=np.float64)
    e = 1.0 - np.sqrt(1.0 - epsilon)
    a = 1.0 - e
    a2 = a * a
    has_misread = misread != 0.0
    for i in range(m):
        b = int(site_bin[i])
        g = gl[i].astype(np.float64)
        if has_misread:
            # Compiled site_posteriors receives float32 gl and inlined misread_unordered adds l0 + l2 in float32.
            same, one, both = (1.0 - misread) ** 2, misread * (1.0 - misread), misread * misread
            t = np.array([
                same * g[0] + (2.0 * one) * g[1] + both * g[2],
                one * float(np.float32(gl[i, 0] + gl[i, 2])) + (same + both) * g[1],
                both * g[0] + (2.0 * one) * g[1] + same * g[2],
            ])
        else:
            t = g
        pi1 = float(cohort[i, 2] + 0.5 * cohort[i, 1])
        pi0 = 1.0 - pi1
        d = flips[:, i].copy()
        for k_s in range(2):
            u = int(own_state[k_s, i])
            if u >= 0:
                d[u] = own_flip[k_s, i]
        for x in range(S):
            ax = int(alleles[x, i])
            if ax < 0:
                continue
            f1x = d[x] if ax == 0 else 1.0 - d[x]
            for y in range(S):
                p = float(P[b, x, y])
                if p <= rk._PAIR_MASS_FLOOR:
                    continue
                ay = int(alleles[y, i])
                if ay < 0:
                    continue
                f1y = d[y] if ay == 0 else 1.0 - d[y]
                h00, h01 = a * (1.0 - f1x) + e * pi0, a * f1x + e * pi1
                h10, h11 = a * (1.0 - f1y) + e * pi0, a * f1y + e * pi1
                if not has_misread:
                    w = np.array([h00 * h10 * g[0], h00 * h11 * g[1], h01 * h10 * g[1], h01 * h11 * g[2]])
                else:
                    l = a2 * np.array([(1.0 - f1x) * (1.0 - f1y), (1.0 - f1x) * f1y, f1x * (1.0 - f1y), f1x * f1y])
                    w = l * np.array([t[0], t[1], t[1], t[2]]) + (
                        np.array([h00 * h10, h00 * h11, h01 * h10, h01 * h11]) - l
                    ) * np.array([g[0], g[1], g[1], g[2]])
                z = float(w.sum())
                if z > 0.0:
                    out[:, i] += p * w / z
    return out


@pytest.mark.parametrize("order_kind", ["inc_unique", "inc_grouped", "dec_grouped", "unsorted_sparse"])
@pytest.mark.parametrize("misread", [0.0, 0.015])
@pytest.mark.parametrize("fortran", [False, True])
def test_row10_site_posteriors_streaming_matches_dense_k30(order_kind, misread, fortran):
    """Streaming single-bin CSR matches dense reference at K=30 across monotonic and unsorted site_bin."""
    rng = np.random.default_rng(101)
    S = 31
    if order_kind == "inc_unique":
        B, m = 40, 40
        site_bin = np.arange(m, dtype=np.int64)
    elif order_kind == "inc_grouped":
        B, m = 8, 40
        site_bin = np.repeat(np.arange(B, dtype=np.int64), 5)
    elif order_kind == "dec_grouped":
        B, m = 8, 40
        site_bin = np.repeat(np.arange(B - 1, -1, -1, dtype=np.int64), 5)
    else:
        B, m = 250, 40
        site_bin = np.array(([0, 249, 17, 249, 0, 120, 17, 248] * 5), dtype=np.int64)
    P = rng.uniform(0.0, 1.0, size=(B, S, S))
    P[P < 0.7] = 0.0
    P[1] = 0.0  # empty/all-pruned bin
    sums = P.sum(axis=(1, 2), keepdims=True)
    P = np.where(sums > 0, P / np.where(sums > 0, sums, 1.0), 0.0)
    alleles = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(S, m), p=[0.1, 0.45, 0.45])
    if fortran:
        alleles = np.asfortranarray(alleles)
    gl = rng.uniform(0.05, 1.0, size=(m, 3)).astype(np.float32)
    coh = rng.dirichlet([1.0, 1.0, 1.0], size=m)
    flips = np.where(rng.random((S, m)) < 0.2, rng.uniform(0.0, 0.15, size=(S, m)), 0.0)
    flips[:, ::4] = 0.0  # exercise zero-flip fast path too
    own_state = np.full((2, m), -1, dtype=np.int64)
    own_state[0, 1::2] = rng.integers(0, S, size=m // 2)
    own_flip = rng.uniform(0.0, 0.1, size=(2, m))

    got = rk.site_posteriors(P, site_bin, alleles, gl, coh, 0.02, flips, own_state, own_flip, misread)
    ref = _dense_site_posteriors_ref(P, site_bin, alleles, gl, coh, 0.02, flips, own_state, own_flip, misread)
    assert_allclose(got, ref, **_FTOL)

    # Empty site slice returns (4, 0).
    empty = rk.site_posteriors(
        P, np.empty(0, np.int64), np.empty((S, 0), np.int8), np.empty((0, 3), np.float32),
        np.empty((0, 3), np.float64), 0.02, np.empty((S, 0)), np.empty((2, 0), np.int64), np.empty((2, 0)), misread,
    )
    assert empty.shape == (4, 0)


def test_row10_site_posteriors_multi_tile_unsorted_and_bounded_rss():
    """Unsorted site_bin crossing _SITE_CSR_UNSORTED_TILE matches sorted permutation, and dense 1-bin/site RSS stays bounded."""
    rng = np.random.default_rng(202)
    S, B = 4, 16
    m = rk._SITE_CSR_UNSORTED_TILE + 2500
    P = rng.dirichlet(np.ones(S * S), size=B).reshape(B, S, S)
    site_bin = rng.integers(0, B, size=m, dtype=np.int64)
    alleles = rng.integers(0, 2, size=(S, m), dtype=np.int8)
    gl = rng.uniform(0.1, 1.0, size=(m, 3)).astype(np.float32)
    coh = np.full((m, 3), 1.0 / 3.0, dtype=np.float64)
    flips = np.where(rng.random((S, m)) < 0.1, 0.03, 0.0)
    own_state = np.full((2, m), -1, dtype=np.int64)
    own_flip = np.zeros((2, m), dtype=np.float64)

    got = rk.site_posteriors(P, site_bin, alleles, gl, coh, 0.01, flips, own_state, own_flip, 0.0)
    perm = np.argsort(site_bin, kind="mergesort")
    sorted_out = rk.site_posteriors(
        P, np.ascontiguousarray(site_bin[perm]), np.ascontiguousarray(alleles[:, perm]),
        np.ascontiguousarray(gl[perm]), np.ascontiguousarray(coh[perm]), 0.01,
        np.ascontiguousarray(flips[:, perm]), np.ascontiguousarray(own_state[:, perm]),
        np.ascontiguousarray(own_flip[:, perm]), 0.0,
    )
    inv = np.empty_like(perm)
    inv[perm] = np.arange(m)
    assert_allclose(got, sorted_out[:, inv], **_FTOL)

    # Dense 1-bin/site at K=30 (S=31, m=12_000): legacy CSR allocated 12000 * 961 * 24 = 277 MB.
    def _rss_bytes() -> int:
        with open("/proc/self/statm", encoding="ascii") as fh:
            return int(fh.read().split()[1]) * 4096

    m_d, s_d = 12_000, 31
    P_d = np.full((m_d, s_d, s_d), 1.0 / (s_d * s_d), dtype=np.float64)
    sb_d = np.arange(m_d, dtype=np.int64)
    al_d = np.zeros((s_d, m_d), dtype=np.int8)
    gl_d = np.ones((m_d, 3), dtype=np.float32)
    coh_d = np.full((m_d, 3), 1.0 / 3.0, dtype=np.float64)
    fl_d = np.zeros((s_d, m_d), dtype=np.float64)
    os_d = np.full((2, m_d), -1, dtype=np.int64)
    of_d = np.zeros((2, m_d), dtype=np.float64)
    # Warm compilation first on tiny slice so RSS delta excludes LLVM JIT memory.
    rk.site_posteriors(P_d[:2], sb_d[:2], np.ascontiguousarray(al_d[:, :2]), gl_d[:2], coh_d[:2], 0.01,
                       np.ascontiguousarray(fl_d[:, :2]), np.ascontiguousarray(os_d[:, :2]), np.ascontiguousarray(of_d[:, :2]), 0.0)
    rss_before = _rss_bytes()
    out_d = rk.site_posteriors(P_d, sb_d, al_d, gl_d, coh_d, 0.01, fl_d, os_d, of_d, 0.0)
    rss_after = _rss_bytes()
    assert out_d.shape == (4, m_d)
    assert (rss_after - rss_before) < 64 * 1024 * 1024


# ---------------------------------------------------------------------------
# Row 13: component.py allocate-backed emissions & streaming phase_contig
# ---------------------------------------------------------------------------


def _assert_phased_equal(left, right):
    for field in ("calls", "frame_undetermined", "phase_breaks", "phase_break_offsets", "chain_source", "chain_reset"):
        assert_array_equal(getattr(left, field), getattr(right, field), err_msg=field)
    assert_allclose(left.chain_support, right.chain_support, **_F32_TOL)
    assert left.diagnostics.withheld_joins == right.diagnostics.withheld_joins
    assert left.diagnostics.tie_breaks == right.diagnostics.tie_breaks
    assert left.diagnostics.called_alleles == right.diagnostics.called_alleles
    assert left.diagnostics.phased_heterozygotes == right.diagnostics.phased_heterozygotes
    assert left.diagnostics.unphased_heterozygotes == right.diagnostics.unphased_heterozygotes
    assert left.diagnostics.phase_sets == right.diagnostics.phase_sets


def _make_multicomp_contig(rng, pedigree, *, K=3, bins=5, sites_per_bin=5):
    c0, _ = fb.component(rng, K=K, bins=bins, sites_per_bin=sites_per_bin, pedigree=pedigree)
    c1, _ = fb.component(rng, K=K, bins=bins, sites_per_bin=sites_per_bin, pedigree=pedigree)
    l0 = len(c0.observations.positions)
    shift = int(c0.observations.positions[-1]) + 10_000
    c1_pos = c1.observations.positions + shift
    c1 = PhaseComponentInputs(
        contig=c0.contig,
        component=1,
        observations=replace(
            c1.observations,
            positions=c1_pos,
            absolute_site_indices=c1.observations.absolute_site_indices + l0,
        ),
        painting=replace(
            c1.painting,
            states=replace(c1.painting.states, positions=c1_pos),
            bins=replace(c1.painting.bins, centers=c1.painting.bins.centers + shift, edges=c1.painting.bins.edges + shift),
        ),
        refit=replace(c1.refit, positions=c1_pos),
        pedigree=c0.pedigree,
        genetic_map=c1.genetic_map,
    )
    positions = np.concatenate([c0.observations.positions, c1_pos])
    return (c0, c1), positions


def test_row13_component_emissions_allocate_and_f64_streaming(monkeypatch, tmp_path):
    """component_emissions uses allocate above _EMISSION_ALLOC_BYTES (packed & recompute) and streams f64 above threshold."""
    rng = np.random.default_rng(303)
    inputs, _ = fb.component(rng, K=3, bins=6, sites_per_bin=5)
    ref_f64 = component_emissions(inputs, dtype=np.float64)
    ref_f32 = component_emissions(inputs, dtype=np.float32)

    # f64 streaming above _COMPACT_EMISSION_WINDOW_BYTES even with windowed=False.
    monkeypatch.setattr(comp_mod, "_COMPACT_EMISSION_WINDOW_BYTES", 1)
    got_f64_stream = component_emissions(inputs, windowed=False, dtype=np.float64)
    assert_allclose(got_f64_stream, ref_f64, **_FTOL)

    # Below _EMISSION_ALLOC_BYTES, allocate is NOT called; above it, allocate IS called (recompute & packed).
    alloc_calls: list[tuple[tuple[int, ...], str]] = []

    def _alloc(shape, fill, *, dtype):
        alloc_calls.append((tuple(shape), str(np.dtype(dtype))))
        return mapped_array(shape, dtype, fill, root=tmp_path)

    monkeypatch.setattr(comp_mod, "_EMISSION_ALLOC_BYTES", 1 << 30)
    component_emissions(inputs, dtype=np.float32, allocate=_alloc)
    assert alloc_calls == []

    monkeypatch.setattr(comp_mod, "_EMISSION_ALLOC_BYTES", 1)
    got_recomp = component_emissions(inputs, dtype=np.float32, allocate=_alloc)
    assert len(alloc_calls) == 1
    assert_allclose(got_recomp, ref_f32, **_F32_TOL)

    # Packed emissions unpack in chunks into allocated buffer, including corrected_rows refresh.
    n, s, _, b = ref_f64.shape
    packed = np.empty((n, s * (s + 1) // 2, b), dtype=np.float64)
    pack_emissions(np.ascontiguousarray(ref_f64.reshape(n, s * s, b)), packed, 0, s)
    inp_packed = replace(inputs, painting=replace(inputs.painting, packed_emissions=packed))
    unpack_ns: list[int] = []
    orig_unpack = comp_mod.unpack_emissions_f32

    def _spy_unpack(arr, ns):
        unpack_ns.append(int(arr.shape[0]))
        return orig_unpack(arr, ns)

    monkeypatch.setattr(comp_mod, "unpack_emissions_f32", _spy_unpack)
    got_packed = component_emissions(inp_packed, corrected_rows=(1,), dtype=np.float32, allocate=_alloc)
    assert len(alloc_calls) == 2
    assert unpack_ns and max(unpack_ns) == 1
    assert_allclose(got_packed, ref_f32, **_F32_TOL)


def test_row13_phase_contig_streaming_parity_lifetime_and_resume(monkeypatch, tmp_path):
    """Streaming phase_contig matches single-batch & phase_component, frees releases promptly, and resumes PhaseMemo."""
    rng = np.random.default_rng(404)
    # 3-generation pedigree with an interleaved child before a parent in sample order so batch 0 holds a child
    # whose parent is in batch 1 (testing deferred withhold_local_phase & _orientation_flip_starts on resume!).
    ped = np.array(
        [
            [-1, -1],  # 0: G0
            [0, 3],    # 1: F1 (parent 3 is in later batch!)
            [1, 4],    # 2: F2
            [-1, -1],  # 3: G0
            [-1, -1],  # 4: G0
            [0, 4],    # 5: F1
        ],
        dtype=np.int64,
    )
    inputs, _ = fb.component(rng, K=3, bins=8, sites_per_bin=6, pedigree=ped)
    obs = inputs.observations
    params = PhaseParameters()

    def _alloc(shape, fill, *, dtype):
        return mapped_array(shape, dtype, fill, root=tmp_path)

    # Baseline via phase_component (full non-streaming path).
    st = phase_component(inputs, params, PhaseWorkspace(scores=False))
    ref_calls = np.full((len(ped), len(obs.positions), 2), -1, dtype=np.int8)
    ref_und = np.zeros((len(ped), len(obs.positions)), dtype=np.int8)
    for i_s in range(len(ped)):
        ag = st.result.agreed[i_s]
        ref_calls[i_s, st.result.site_indices] = ag.calls
        ref_und[i_s, st.result.site_indices] = np.where(ag.undetermined, 3, 0)

    # Full-wave streaming baseline (large budget).
    monkeypatch.setattr(comp_mod, "_RELEASE_STREAM_BUDGET_BYTES", 1 << 30)
    monkeypatch.setattr(comp_mod, "_EMISSION_ALLOC_BYTES", 1 << 30)
    full_c = phase_contig(inputs.contig, obs.sample_ids, obs.positions, (inputs,), params, inputs.pedigree)
    assert_array_equal(full_c.calls, ref_calls)
    assert_array_equal(full_c.frame_undetermined, ref_und)

    # 1-sample sub-batch streaming + allocate-backed emissions; verify SampleRelease objects do not accumulate.
    live_refs: list[weakref.ref[SampleRelease]] = []
    peak_live = [0]
    orig_rel = comp_mod.release_sample_with_refine

    def _spy_rel(*args, **kwargs):
        rel, ps = orig_rel(*args, **kwargs)
        live_refs.append(weakref.ref(rel))
        alive = sum(1 for r in live_refs if r() is not None)
        if alive > peak_live[0]:
            peak_live[0] = alive
        return rel, ps

    monkeypatch.setattr(comp_mod, "release_sample_with_refine", _spy_rel)
    monkeypatch.setattr(comp_mod, "_RELEASE_STREAM_BUDGET_BYTES", 1)
    monkeypatch.setattr(comp_mod, "_EMISSION_ALLOC_BYTES", 1)
    small_c = phase_contig(
        inputs.contig, obs.sample_ids, obs.positions, (inputs,), params,
        inputs.pedigree, PhaseWorkspace(windowed=True, scores=False), allocate=_alloc,
    )
    _assert_phased_equal(small_c, full_c)
    # At most 2 solves for the 1 active sample (plus the just-created one) — far below 2 * N = 12.
    assert peak_live[0] <= 2
    assert sum(1 for r in live_refs if r() is not None) == 0

    # PhaseMemo resume where batch 0 (samples 0, 1 — sample 1 is F1 child of pending sample 3!) is already saved
    # while batch 1 (2, 3) and batch 2 (4, 5) are pending; also verify skip_final_component=True skips component save.
    monkeypatch.setattr(comp_mod, "release_sample_with_refine", orig_rel)
    ckpt = CheckpointFile(tmp_path / "resume.ckpt", name=inputs.contig, kind="contig")
    exp = SimpleNamespace(identity="row13-resume")
    memo_full = PhaseMemo(ckpt, exp)
    phase_contig(inputs.contig, obs.sample_ids, obs.positions, (inputs,), params, inputs.pedigree,
                 PhaseWorkspace(memo=memo_full, release_batch=2))
    # Build a fresh partial store containing only (0, "solve") and (0, "release", 0).
    ckpt2 = CheckpointFile(tmp_path / "resume_partial.ckpt", name=inputs.contig, kind="contig")
    memo_part = PhaseMemo(ckpt2, exp)
    memo_part.save((0, "solve"), memo_full.lookup((0, "solve")))
    memo_part.save((0, "release", 0), memo_full.lookup((0, "release", 0)))
    memo_res = PhaseMemo(ckpt2, exp, skip_final_component=True)
    resumed = phase_contig(
        inputs.contig, obs.sample_ids, obs.positions, (inputs,), params,
        inputs.pedigree, PhaseWorkspace(memo=memo_res, release_batch=2), allocate=_alloc,
    )
    _assert_phased_equal(resumed, full_c)
    assert memo_res.reused == 2  # solve + release batch 0
    assert memo_res.lookup((0, "component")) is None

    # Multi-component PhaseMemo resume with slim_releases saved for component 0.
    comps, mc_pos = _make_multicomp_contig(np.random.default_rng(505), ped, K=3, bins=5, sites_per_bin=5)
    mc_ref = phase_contig(comps[0].contig, obs.sample_ids, mc_pos, comps, params, comps[0].pedigree)
    mc_ckpt = CheckpointFile(tmp_path / "mc.ckpt", name=comps[0].contig, kind="contig")
    mc_exp = SimpleNamespace(identity="row13-mc")

    class _StopAfterComp0(PhaseMemo):
        def save(self, unit, value):
            super().save(unit, value)
            if unit == (0, "component"):
                raise RuntimeError("stop-comp0")

    with pytest.raises(RuntimeError, match="stop-comp0"):
        phase_contig(
            comps[0].contig, obs.sample_ids, mc_pos, comps, params, comps[0].pedigree,
            PhaseWorkspace(memo=_StopAfterComp0(mc_ckpt, mc_exp), release_batch=2), allocate=_alloc,
        )
    mc_res_memo = PhaseMemo(mc_ckpt, mc_exp)
    saved_c0 = mc_res_memo.lookup((0, "component"))
    assert saved_c0 is not None
    assert saved_c0.emissions.shape == (0, 0, 0, 0)
    assert saved_c0.result.releases[0][0].calls.shape == (0, 2)
    mc_res = phase_contig(
        comps[0].contig, obs.sample_ids, mc_pos, comps, params, comps[0].pedigree,
        PhaseWorkspace(memo=mc_res_memo, release_batch=2), allocate=_alloc,
    )
    _assert_phased_equal(mc_res, mc_ref)


def test_row13_orientation_flip_starts_matches_agreed_bin_resets_after_withhold():
    """_agreed_bin_resets_from_flips matches agreed_bin_resets identically after masking arbitrary subsets of hets."""
    rng = np.random.default_rng(606)
    B, m = 10, 60
    site_bin = np.sort(rng.integers(0, B, size=m, dtype=np.int64))
    calls_a = np.full((m, 2), -1, dtype=np.int8)
    calls_b = np.full((m, 2), -1, dtype=np.int8)
    und_a = np.zeros(m, dtype=bool)
    und_b = np.zeros(m, dtype=bool)
    for i in range(m):
        kind = int(rng.integers(0, 4))
        if kind == 0:
            calls_a[i] = calls_b[i] = [0, 0]
        elif kind == 1:
            calls_a[i] = calls_b[i] = [1, 1]
        elif kind == 2:
            a0 = int(rng.integers(0, 2))
            b0 = int(rng.integers(0, 2))
            calls_a[i] = [a0, 1 - a0]
            calls_b[i] = [b0, 1 - b0]
            und_a[i] = bool(rng.random() < 0.15)
            und_b[i] = bool(rng.random() < 0.15)
    breaks_a = (2, 7)
    breaks_b = (5, 7)
    ra = SampleRelease(calls_a, und_a, breaks_a, None, None)
    rb = SampleRelease(calls_b, und_b, breaks_b, None, None)
    ag = agreement_mod.agreement(ra, rb, site_bin)
    flip_starts = comp_mod._orientation_flip_starts(ag.set_starts, breaks_a, breaks_b, site_bin)
    # Simulate withholding random subsets of phased heterozygotes (including dropping an entire flipped run).
    for _ in range(10):
        und_mod = ag.undetermined | (rng.random(m) < 0.35)
        ag_mod = replace(ag, undetermined=und_mod)
        r_ref, b_ref = agreement_mod.agreed_bin_resets(ra, rb, ag_mod, site_bin, B)
        r_got, b_got = comp_mod._agreed_bin_resets_from_flips(breaks_a, breaks_b, ag.calls, und_mod, flip_starts, site_bin, B)
        assert_array_equal(r_got, r_ref)
        assert_array_equal(b_got, b_ref)
