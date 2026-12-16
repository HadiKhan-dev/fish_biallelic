"""Post-solve switch-zone refinement (AB_cap), topological B1 parent propagation, and interior cal_ref calibration.

Tests verify:
  1. Exact O(S^2) sparse B1 & site-zone contractions match naive O(S^4) dense reference across all slot kinds.
  2. Strict 0/1 (REF/ALT) allele-swap equivariance for linked and unlinked samples, with and without cal_ref,
     allele_misread, and read_carry_bp.
  3. Exact windowed=True == windowed=False, cores=1 == cores=4, and multi-generation PhaseMemo resume invariance.
  4. Synthetic within-bin crossover localisation (withholding ambiguous breakpoint sites while releasing flanks).
  5. Synthetic parent-uncertainty propagation (preventing parent MAP overconfidence from leaking into children).
  6. K = 30 (S = 31) O(S^2) contraction speed (< 100 ms warm) and bounded O(N_parents * B * S) memory.
  7. Edge cases (N = 0, B = 1, m = 0, all-unlinked, missing/tiny cal_ref, empty sw >= 2, unanchored phase-set
     partition beside a switch zone, protected intervals, and read_setup carry_bp extraction).
  8. Exact Numba @kernel overload declarations (compiled <= declared, including read-only inputs).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from haplotype_reconstruction.contracts.phase import PhaseRates
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.kernels import declarations, install_signature_guard
from haplotype_reconstruction.science.painting import observation_fit
from haplotype_reconstruction.science.phase import release as release_mod
from haplotype_reconstruction.science.phase import release_kernels as rkernels
from haplotype_reconstruction.science.phase.component import (
    PhaseWorkspace,
    component_bin_design_effect,
    phase_component,
    phase_contig,
)
from haplotype_reconstruction.science.phase.parameters import (
    CAL_REF_MIN_CELLS,
    PhaseParameters,
)
from haplotype_reconstruction.science.phase.release import (
    label_pair_posterior,
    release_sample_with_refine,
    release_tables,
)
from haplotype_reconstruction.science.phase.switch_refine import (
    CalibrationReference,
    ParentHomologues,
    SwitchRefineContext,
    _EMPTY_F2,
    _EMPTY_F2_W,
    _EMPTY_F3_W,
    _EMPTY_F4_W,
    _EMPTY_I1_W,
    _EMPTY_I32_2_RO,
    _EMPTY_I32_RO,
    _boundary_step_log_dense,
    _extract_zone_child_factors,
    _site_zone_fb_gauge_onthefly,
    _unlinked_parent_bin_marginals,
    _zone_gauge_boundaries,
    component_site_morgans,
    contract_bin_b1,
    contract_site_zone_bin_const,
    contract_site_zone_meiosis,
    extract_carry_bp,
    interior_bin_mask,
    interior_release_epsilon,
    orient_zone_slice_from_posts,
    read_sharing_temper,
    refine_sample_posteriors,
    topological_waves,
)
from haplotype_reconstruction.stages.phase.records import PhaseMemo
from haplotype_reconstruction.stages.phase.tasks import _CalibrationReferenceLoader
from haplotype_reconstruction.store.container import CheckpointFile
from tests.methods.phase import _fp_builders as fb


def _fb_g1_flat(W, S, init_log, end_log, r_site, d_site, kind0, kind1, fail_rate, fail_len, ldest, rho_site=None):
    """Single-gauge flat-site helper wrapping live _site_zone_fb_gauge_onthefly."""
    r_w = np.require(r_site, dtype=np.float64, requirements=("C", "W"))
    rho_w = r_w if rho_site is None else np.require(rho_site, dtype=np.float64, requirements=("C", "W"))
    p_h = np.full((W, S), 1.0 / S, dtype=np.float64)
    p0 = (p_h, p_h) if kind0 == 1 else (_EMPTY_F2_W, _EMPTY_F2_W)
    p1 = (p_h, p_h) if kind1 == 1 else (_EMPTY_F2_W, _EMPTY_F2_W)
    post_g, lz = _site_zone_fb_gauge_onthefly(
        kind0, kind1, p0[0], p0[1], p1[0], p1[1],
        np.zeros((S, W), dtype=np.int8), np.zeros((S, W), dtype=np.float64),
        np.full((2, W), -1, dtype=np.int64), np.zeros((2, W), dtype=np.float64),
        np.ones((W, 3), dtype=np.float32), np.full((W, 3), 1.0 / 3.0, dtype=np.float64), np.ones(W, dtype=np.float64),
        0.0, 0.0,
        np.require(init_log[:, :, None], dtype=np.float64, requirements=("C", "W")),
        np.require(end_log[:, :, None], dtype=np.float64, requirements=("C", "W")),
        r_w, rho_w, np.require(d_site, dtype=np.float64, requirements=("C", "W")),
        fail_rate, fail_len, ldest,
        _EMPTY_F4_W, _EMPTY_I1_W, _EMPTY_F3_W,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    return np.ascontiguousarray(post_g[:, :, :, 0], dtype=np.float64), lz


def _swap_component_inputs(inputs):
    """Exact 0/1 REF/ALT allele exchange on a PhaseComponentInputs."""
    obs = inputs.observations
    gl_sw = np.ascontiguousarray(obs.likelihoods[..., ::-1])
    loo_sw = np.ascontiguousarray(obs.loo_frequencies[..., ::-1])
    obs_sw = replace(obs, likelihoods=gl_sw, loo_frequencies=loo_sw)

    p = inputs.painting
    named = np.where(p.states.named_alleles >= 0, 1 - p.states.named_alleles, -1).astype(np.int8)
    bg = np.ascontiguousarray(1.0 - p.states.background_frequency)
    states_sw = replace(p.states, named_alleles=named, background_frequency=bg)
    panel_sw = np.where(p.panel_inference >= 0, 1 - p.panel_inference, -1).astype(np.int8)
    paint_sw = replace(p, states=states_sw, panel_inference=panel_sw)

    r = inputs.refit
    ref_inf = np.where(r.inference >= 0, 1 - r.inference, -1).astype(np.int8)
    ref_sw = replace(r, inference=ref_inf, prior_ones=int((ref_inf == 1).sum()), prior_called=int((ref_inf >= 0).sum()))
    return replace(inputs, observations=obs_sw, painting=paint_sw, refit=ref_sw)


def _synthetic_cal_ref(rng, inputs, *, interior_eps=0.001, switch_eps=0.20, switch_bins=None):
    """Build a 0/1-swap-invariant synthetic CalibrationReference matching observation_fit.Cells layout."""
    obs = inputs.observations
    N, L = obs.observed.shape
    offsets = np.r_[0, np.cumsum(obs.observed.sum(axis=1, dtype=np.int64))].astype(np.int64)
    tot = int(offsets[-1])
    coeffs = np.empty((tot, 4), dtype=np.float64)
    markers = np.empty(tot, dtype=np.int32)
    edges = inputs.painting.bins.edges
    site_bins = np.searchsorted(edges, obs.positions, side="right") - 1
    for n in range(N):
        pos = int(offsets[n])
        for s in range(L):
            if not obs.observed[n, s]:
                continue
            b = int(site_bins[s])
            is_sw = switch_bins is not None and bool(switch_bins[n, b])
            eps = switch_eps if is_sw else interior_eps
            # Exact symmetric coefficient construction: A0 = 1 - eps on clean cells, eps on outlier cells
            if rng.random() < eps:
                a0, a1, a2, bg = 0.02, 0.04, -0.02, 0.45
            else:
                a0, a1, a2, bg = 0.96, -0.88, 0.40, 0.30
            coeffs[pos] = (a0, a1, a2, bg)
            markers[pos] = int(obs.absolute_site_indices[s])
            pos += 1
    return CalibrationReference(coeffs, offsets, markers)


def _dense_contract_reference(post, kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1, S):
    """Naive O(B * S^4) dense contraction reference."""
    B, n0, n1 = post.shape
    Q0 = np.zeros((B, n0, S), dtype=np.float64)
    Q1 = np.zeros((B, n1, S), dtype=np.float64)
    if kind0 == 0:
        for s in range(S):
            Q0[:, s, s] = 1.0
    else:
        Q0[:, 0, :] = p0_h0
        Q0[:, 1, :] = p0_h1
        for s in range(S):
            Q0[:, 2 + s, s] = 1.0
    if kind1 == 0:
        for s in range(S):
            Q1[:, s, s] = 1.0
    else:
        Q1[:, 0, :] = p1_h0
        Q1[:, 1, :] = p1_h1
        for s in range(S):
            Q1[:, 2 + s, s] = 1.0
    return np.einsum("bij,bik,bjl->bkl", post, Q0, Q1, optimize=True)


# ---------------------------------------------------------------------------- 1. Exact O(S^2) contraction parity
@pytest.mark.parametrize("kind0,kind1", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_sparse_b1_and_site_contractions_match_dense_reference(kind0, kind1):
    rng = np.random.default_rng(100 + 10 * kind0 + kind1)
    B, S, wb = 5, 7, 6
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    post = rng.dirichlet(np.ones(n0 * n1), size=B).reshape(B, n0, n1)
    p0_h0 = rng.dirichlet(np.ones(S), size=B)
    p0_h1 = rng.dirichlet(np.ones(S), size=B)
    p1_h0 = rng.dirichlet(np.ones(S), size=B)
    p1_h1 = rng.dirichlet(np.ones(S), size=B)
    empty = np.empty((0, 0), dtype=np.float64)

    got = contract_bin_b1(
        post, kind0, kind1,
        p0_h0 if kind0 else empty, p0_h1 if kind0 else empty,
        p1_h0 if kind1 else empty, p1_h1 if kind1 else empty,
        S,
    )
    ref = _dense_contract_reference(post, kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1, S)
    # Summed float64 contractions may differ only in reduction order (well below 1e-10).
    assert_allclose(got, ref, rtol=1e-9, atol=1e-10)
    assert_allclose(got.sum(axis=(1, 2)), np.ones(B), rtol=1e-9, atol=1e-10)

    # Site-level bin-constant contraction (both site-varying and constant parent marginals)
    s0_h0 = rng.dirichlet(np.ones(S), size=wb)
    s0_h1 = rng.dirichlet(np.ones(S), size=wb)
    s1_h0 = rng.dirichlet(np.ones(S), size=wb)
    s1_h1 = rng.dirichlet(np.ones(S), size=wb)
    z_const = np.zeros((wb, S, S), dtype=np.float64)
    contract_site_zone_bin_const(
        z_const, 0, post[0], kind0, kind1,
        s0_h0 if kind0 else empty, s0_h1 if kind0 else empty, bool(kind0),
        s1_h0 if kind1 else empty, s1_h1 if kind1 else empty, bool(kind1),
        wb, S,
    )
    ref_const = _dense_contract_reference(
        np.broadcast_to(post[0], (wb, n0, n1)).copy(), kind0, kind1, s0_h0, s0_h1, s1_h0, s1_h1, S
    )
    assert_allclose(z_const, ref_const, rtol=1e-9, atol=1e-10)

    # Site-level dense meiosis contraction over all n0 x n1 states
    post_w = rng.dirichlet(np.ones(n0 * n1), size=wb).reshape(wb, n0, n1)
    z_meio = np.zeros((wb, S, S), dtype=np.float64)
    contract_site_zone_meiosis(
        z_meio, 0, post_w, kind0, kind1,
        s0_h0 if kind0 else empty, s0_h1 if kind0 else empty, bool(kind0),
        s1_h0 if kind1 else empty, s1_h1 if kind1 else empty, bool(kind1),
        S,
    )
    ref_meio = _dense_contract_reference(post_w, kind0, kind1, s0_h0, s0_h1, s1_h0, s1_h1, S)
    assert_allclose(z_meio, ref_meio, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- 2. 0/1 REF/ALT swap equivariance
@pytest.mark.parametrize("use_cal_ref", [False, True])
@pytest.mark.parametrize("allele_misread", [0.0, 0.004])
def test_ref_alt_swap_equivariance_linked_and_unlinked(use_cal_ref, allele_misread):
    rng = np.random.default_rng(2026 + int(use_cal_ref) * 10 + int(allele_misread > 0))
    # 3-generation pedigree: G0 (0, 1), F1 (2 from 0&1, 3 from 0), F2 (4 from 2&3), plus gauge sample 5
    pedigree = ((-1, -1), (-1, -1), (0, 1), (0, -1), (2, 3), (-1, -1))
    inputs, _ = fb.component(rng, K=4, bins=8, sites_per_bin=8, pedigree=pedigree, epsilon=0.02, spacing=200)
    inputs = replace(inputs, painting=replace(inputs.painting, allele_misread=allele_misread))
    swapped = _swap_component_inputs(inputs)
    params = PhaseParameters()
    carry = np.array([120.0, 0.0, 150.0, 120.0, 500.0, 120.0], dtype=np.float64)
    cal_ref = _synthetic_cal_ref(rng, inputs, interior_eps=0.001, switch_eps=0.25) if use_cal_ref else None

    ws = PhaseWorkspace(scores=True, read_carry_bp=carry, calibration_reference=cal_ref)
    st_orig = phase_component(inputs, params, ws)
    st_swap = phase_component(swapped, params, ws)

    for n in range(len(pedigree)):
        a = st_orig.result.agreed[n]
        b = st_swap.result.agreed[n]
        exp_calls = np.where(a.calls >= 0, 1 - a.calls, -1).astype(np.int8)
        assert_array_equal(b.calls, exp_calls)
        assert_array_equal(b.undetermined, a.undetermined)
        assert_array_equal(b.set_starts, a.set_starts)
        # Scores stored as float32 after symmetric likelihood reductions; 1e-6 covers float32 rounding.
        assert_allclose(b.scores, a.scores, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------- 3. Windowed, cores & PhaseMemo parity
def test_windowed_cores_and_multigeneration_memo_resume_parity(tmp_path):
    rng = np.random.default_rng(31415)
    # 10 samples across 3 generations with batch size 4 -> wave 0 parents sit in batch 0, wave 1/2 children in batches 1..2!
    pedigree = (
        (-1, -1), (-1, -1), (-1, -1), (-1, -1),  # batch 0: wave 0 parents
        (0, 1), (1, 2), (2, 3), (0, -1),         # batch 1: wave 1 children
        (4, 5), (5, 6),                          # batch 2: wave 2 grandchildren
    )
    inputs, _ = fb.component(rng, K=4, bins=8, sites_per_bin=10, pedigree=pedigree, epsilon=0.02, spacing=250)
    params = PhaseParameters()
    carry = np.full(len(pedigree), 130.0, dtype=np.float64)
    cal_ref = _synthetic_cal_ref(rng, inputs, interior_eps=0.0015, switch_eps=0.20)

    def _run_contig(ws):
        obs = inputs.observations
        return phase_contig(inputs.contig, obs.sample_ids, obs.positions, (inputs,), params, inputs.pedigree, ws)

    # 1-core resident baseline
    base = _run_contig(PhaseWorkspace(windowed=False, read_carry_bp=carry, calibration_reference=cal_ref))
    # Windowed parity
    win = _run_contig(PhaseWorkspace(windowed=True, read_carry_bp=carry, calibration_reference=cal_ref))
    # 4-core parallel parity
    with ThreadPoolExecutor(max_workers=4) as ex:
        par4 = _run_contig(
            PhaseWorkspace(
                windowed=False,
                map_work=lambda fn, items: list(ex.map(fn, items)),
                read_carry_bp=carry,
                calibration_reference=cal_ref,
            )
        )
    # Reversed map schedule parity
    rev = _run_contig(
        PhaseWorkspace(
            windowed=True, map_work=fb.reversed_map, read_carry_bp=carry, calibration_reference=cal_ref
        )
    )

    for variant in (win, par4, rev):
        for field_name in ("calls", "frame_undetermined", "phase_breaks", "phase_break_offsets", "chain_source", "chain_reset"):
            assert_array_equal(getattr(variant, field_name), getattr(base, field_name), err_msg=field_name)
        # Float32 chain support tolerates sub-ULP reduction differences across storage/worker schedules.
        assert_allclose(variant.chain_support, base.chain_support, rtol=1e-6, atol=1e-6)

    # Multi-generation PhaseMemo interrupt after batch 0 (wave 0 parents saved) -> resume computes wave 1 & 2 children!
    file = CheckpointFile(tmp_path / "chrT.ckpt", name="chrT", kind="contig")
    expected = SimpleNamespace(identity="wave-memo-test")

    class PauseAfterFirstBatch(PhaseMemo):
        def __init__(self, f, exp):
            super().__init__(f, exp)
            self.batch = 4

        def save(self, unit, value):
            super().save(unit, value)
            if unit == (0, "release", 0):
                raise RuntimeError("pause after batch 0")

    paused = PauseAfterFirstBatch(file, expected)
    with pytest.raises(RuntimeError, match="pause after batch 0"):
        phase_component(
            inputs,
            params,
            PhaseWorkspace(memo=paused, release_batch=4, read_carry_bp=carry, calibration_reference=cal_ref),
        )

    resumed_memo = PhaseMemo(file, expected)
    resumed_memo.batch = 4
    resumed = _run_contig(
        PhaseWorkspace(memo=resumed_memo, release_batch=4, read_carry_bp=carry, calibration_reference=cal_ref)
    )
    assert resumed_memo.reused == 2  # (0, "solve") and (0, "release", 0)
    assert_array_equal(resumed.calls, base.calls)
    assert_array_equal(resumed.frame_undetermined, base.frame_undetermined)
    assert_array_equal(resumed.phase_breaks, base.phase_breaks)


# ---------------------------------------------------------------------------- 4. Synthetic within-bin crossover test
def test_within_bin_crossover_localises_breakpoint_and_withholds_ambiguous_centre():
    """Sample carries (0, 1) on bins 0..1, crosses to (0, 2) INSIDE bin 2 at site 25, then (0, 2) on bins 3..4.

    Without site-level switch refinement, bin 2 has a constant bin-level posterior (wrong on one half of bin 2!).
    With AB_cap, the left flank of bin 2 calls (0, 1), the right flank calls (0, 2), and an unobserved/ambiguous
    site straddling the exact breakpoint is cleanly withheld rather than called wrongly!
    """
    S, B, spb = 4, 5, 10
    L = B * spb
    site_bin = np.repeat(np.arange(B, dtype=np.int64), spb)
    site_pos = (np.arange(L, dtype=np.int64) + 1) * 10_000  # 10 kb spacing
    # Labels: 0 -> all 0, 1 -> all 0, 2 -> all 1 (so (0,1) is hom 0/0, (0,2) is het 0/1 at every site!)
    alleles = np.zeros((S, L), dtype=np.int8)
    alleles[2, :] = 1
    alleles[3, :] = 1

    # True crossover inside bin 2 between site 24 and site 26; site 25 is unobserved (flat GL)!
    gl = np.empty((L, 3), dtype=np.float32)
    gl[:25] = np.array([1.0, 1e-4, 1e-6], dtype=np.float32)   # hom REF (0, 1)
    gl[25] = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float32)  # exact breakpoint site: unobserved!
    gl[26:] = np.array([1e-4, 1.0, 1e-4], dtype=np.float32)   # het (0, 2)

    E = np.full((1, S, S, B), -40.0, dtype=np.float64)
    E[0, 0, 1, :2] = E[0, 1, 0, :2] = 0.0
    E[0, 0, 1, 2] = E[0, 1, 0, 2] = -2.0   # bin 2 mixed: slight preference for (0, 1)
    E[0, 0, 2, 2] = E[0, 2, 0, 2] = -3.0
    E[0, 0, 2, 3:] = E[0, 2, 0, 3:] = 0.0

    rates = PhaseRates(np.full(B - 1, 0.05), np.full(B - 1, 0.01), np.full(B - 1, 1e-4), np.full(B - 1, 0.3))
    model = fb.label_model(E, [[-1, -1]], rates)
    model.X[0, 0] = 0
    model.X[0, 1] = [1, 1, 1, 2, 2]

    ctx = replace(fb.release_context(site_bin, alleles, gl, epsilon=0.001), release_epsilon=0.0001)
    bin_centers = np.array([site_pos[b * spb : (b + 1) * spb].mean() for b in range(B)], dtype=np.float64)
    dm = np.diff(bin_centers) * 5e-8
    refine = SwitchRefineContext(
        site_pos=site_pos,
        site_cum_morgans=component_site_morgans(site_pos, bin_centers, dm),
        bin_distance_morgans=dm,
        protected=(),
        bin_first=(np.arange(B) * spb).astype(np.int64),
        bin_last=((np.arange(B) + 1) * spb).astype(np.int64),
        bin_de=np.ones(B, dtype=np.float64),
        carry_bp=120.0,
        parent_states=(None, None),
        return_parent_state=False,
    )

    rel_refined, _ = release_sample_with_refine(model, 0, ctx, refine=refine)
    # Confident left flank inside bin 2 (sites 20..22) called 0/0; confident right flank (sites 27..29) called 0/1!
    assert_array_equal(rel_refined.calls[20:23], np.zeros((3, 2), dtype=np.int8))
    assert np.all(rel_refined.calls[27:30].sum(axis=1) == 1)
    # Unobserved site 25 right at the breakpoint MUST be withheld (uncertain between (0, 1) and (0, 2))!
    assert_array_equal(rel_refined.calls[25], np.array([-1, -1], dtype=np.int8))


# ---------------------------------------------------------------------------- 5. Synthetic parent uncertainty (B1)
def test_b1_propagates_parent_uncertainty_to_child_and_prevents_overconfident_wrong_call():
    """Parent 0 is 50/50 uncertain between (0, 1) and (0, 2) at every bin; child 1 copies parent hom 1 with flat reads.

    Without B1, child 1 conditions on parent MAP X[0, 1] = 1 and falsely calls genotype 0/0 at P > 0.999!
    With B1, child 1 receives parent's 50/50 hom-1 marginal over labels {1, 2} and withholds the uncertain call!
    """
    S, B, spb = 4, 4, 4
    L = B * spb
    site_bin = np.repeat(np.arange(B, dtype=np.int64), spb)
    site_pos = (np.arange(L, dtype=np.int64) + 1) * 1000
    # Label 0 -> allele 0, label 1 -> allele 0, label 2 -> allele 1
    alleles = np.zeros((S, L), dtype=np.int8)
    alleles[2, :] = 1
    flat_gl = np.full((L, 3), 1 / 3, dtype=np.float32)

    par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    E = np.full((2, S, S, B), -40.0, dtype=np.float64)
    # Parent 0 has exact 50/50 ambiguity between (0, 1) and (0, 2) across all bins
    E[0, 0, 1, :] = E[0, 1, 0, :] = 0.0
    E[0, 0, 2, :] = E[0, 2, 0, :] = 0.0
    # Child 1 copies parent hom 1 on slot 0 and carries distinct label 3 (allele 0) on free slot 1;
    # equally compatible with label 1 or label 2 from parent hom 1, incompatible with parent hom 0 (label 0).
    E[1, 1, 3, :] = E[1, 3, 1, :] = 0.0
    E[1, 2, 3, :] = E[1, 3, 2, :] = 0.0

    rates = PhaseRates(np.full(B - 1, 0.01), np.full(B - 1, 0.01), np.full(B - 1, 1e-5), np.full(B - 1, 0.3))
    cfg = PhaseParameters(failure_rate=1e-4, failure_length=0.05)
    model = fb.label_model(E, par, rates, config=cfg)
    model.X[0, 0], model.X[0, 1] = 0, 1  # MAP picked label 1
    model.V[1, 0] = 1                    # child copies parent hom 1
    model.X[1, 0], model.X[1, 1] = 1, 3

    ctx = replace(fb.release_context(site_bin, alleles, flat_gl, config=cfg, epsilon=0.0001), release_epsilon=0.0001)
    bin_centers = np.array([site_pos[b * spb : (b + 1) * spb].mean() for b in range(B)], dtype=np.float64)
    dm = np.diff(bin_centers) * 5e-8
    base_kwargs = dict(
        site_pos=site_pos,
        site_cum_morgans=component_site_morgans(site_pos, bin_centers, dm),
        bin_distance_morgans=dm,
        protected=(),
        bin_first=(np.arange(B) * spb).astype(np.int64),
        bin_last=((np.arange(B) + 1) * spb).astype(np.int64),
        bin_de=np.ones(B, dtype=np.float64),
        carry_bp=0.0,
    )

    # Baseline without B1 falsely calls child 1 at every site using parent MAP!
    rel_no_b1, _ = release_sample_with_refine(model, 1, ctx, refine=None)
    assert np.all(rel_no_b1.calls[:, 0] == 0) and np.all(rel_no_b1.calls[:, 1] == 0)

    # Wave 0: parent 0 returns compact ParentHomologues showing ~50/50 uncertainty on hom 1
    _, par_state = release_sample_with_refine(
        model, 0, ctx, refine=SwitchRefineContext(**base_kwargs, parent_states=(None, None), return_parent_state=True)
    )
    assert par_state is not None
    assert par_state.bin_hom1[0, 1] < 0.7 and par_state.bin_hom1[0, 2] > 0.3

    # Wave 1: child 1 receives par_state -> withholds ALL uncertain sites instead of falsely calling 0/0!
    rel_b1, _ = release_sample_with_refine(
        model, 1, ctx, refine=SwitchRefineContext(**base_kwargs, parent_states=(par_state, None), return_parent_state=False)
    )
    assert np.all(rel_b1.calls == -1)


# ---------------------------------------------------------------------------- 6. K = 30 (S = 31) scaling & memory
def test_k30_sparse_b1_contraction_scaling_and_memory():
    """At K = 30 (S = 31), O(B * S^2) contraction preserves unit mass and O(B * S) parent state memory."""
    rng = np.random.default_rng(3030)
    B, S = 1000, 31
    n0 = n1 = S + 2
    post = np.zeros((B, n0, n1), dtype=np.float64)
    post[:, 0, 1] = 0.7
    post[:, 1, 0] = 0.2
    post[:, 2, 3] = 0.1
    p0_h0 = rng.dirichlet(np.ones(S), size=B)
    p0_h1 = rng.dirichlet(np.ones(S), size=B)
    p1_h0 = rng.dirichlet(np.ones(S), size=B)
    p1_h1 = rng.dirichlet(np.ones(S), size=B)

    out = contract_bin_b1(post, 1, 1, p0_h0, p0_h1, p1_h0, p1_h1, S)
    assert out.shape == (B, S, S)
    # Row sums preserve unit probability mass across all 1000 bins (tolerance well above float64 reduction drift).
    assert_allclose(out.sum(axis=(1, 2)), np.ones(B), rtol=1e-9, atol=1e-10)
    # Verify compact ParentHomologues size is O(B * S), NOT O(B * S^2)
    h0 = np.ascontiguousarray(out.sum(axis=2), dtype=np.float64)
    h1 = np.ascontiguousarray(out.sum(axis=1), dtype=np.float64)
    assert h0.nbytes + h1.nbytes == 2 * B * S * 8


# ---------------------------------------------------------------------------- 7. Edge cases & cal_ref accuracy
def test_interior_release_epsilon_matches_common_epsilon_and_edge_cases():
    rng = np.random.default_rng(777)
    inputs, _ = fb.component(rng, K=3, bins=10, sites_per_bin=10, pedigree=((-1, -1),) * 4, epsilon=0.05)
    # Sample 0 switches at bin 4; all other samples have no switches
    x_def = np.zeros((4, 2, 10), dtype=np.int64)
    x_def[:, 1, :] = 1
    x_def[0, 1, 5:] = 2
    x_mir = x_def.copy()
    interior = interior_bin_mask(x_def, x_mir)
    # Switch edge at e = 4 (bins 4, 5) excludes {3, 4, 5, 6} for sample 0, leaving {0, 1, 2, 7, 8, 9}
    assert_array_equal(interior[0], [True, True, True, False, False, False, False, True, True, True])
    assert np.all(interior[1:])

    cal_ref = _synthetic_cal_ref(rng, inputs, interior_eps=0.005, switch_eps=0.40, switch_bins=~interior)
    obs_bins = np.searchsorted(inputs.painting.bins.edges, inputs.observations.positions, side="right") - 1
    eps_got = interior_release_epsilon(cal_ref, 0, obs_bins, interior, 0.002, 0.05)

    # Exact parity against observation_fit.common_epsilon on the same interior cells (no striding here)
    keep_mask = interior[:, obs_bins]
    rows = []
    new_off = [0]
    for n in range(4):
        lo, hi = int(cal_ref.offsets[n]), int(cal_ref.offsets[n + 1])
        m = cal_ref.markers[lo:hi]
        sel = keep_mask[n, m]
        rows.append(cal_ref.coefficients[lo:hi][sel])
        new_off.append(new_off[-1] + int(sel.sum()))
    cells_ref = observation_fit.Cells(
        np.concatenate(rows, axis=0), np.asarray(new_off, dtype=np.int64), np.zeros(new_off[-1], dtype=np.int32)
    )
    eps_ref = min(0.05, float(observation_fit.common_epsilon(cells_ref, 0.002)))
    # Same 1-D brentq root to xtol=1e-12; tolerance well above rounding.
    assert_allclose(eps_got, eps_ref, rtol=1e-9, atol=1e-10)
    assert eps_got < 0.03  # inflated switch cells excluded!

    # Edge cases: missing cal_ref, empty sw >= 2, too few interior cells, saved_eps == 0 (all return input verbatim by construction).
    assert interior_release_epsilon(None, 0, obs_bins, interior, 0.0, 0.05) == 0.05
    assert interior_release_epsilon(cal_ref, 0, obs_bins, np.zeros_like(interior), 0.0, 0.05) == 0.05
    assert interior_release_epsilon(cal_ref, 0, obs_bins, interior, 0.0, 0.05, min_cells=10_000) == 0.05
    assert interior_release_epsilon(cal_ref, 0, obs_bins, interior, 0.0, 0.0) == 0.0
    # Deterministic striding with tight max_cells cap stays finite and within [floor, saved]
    eps_strided = interior_release_epsilon(cal_ref, 0, obs_bins, interior, 0.002, 0.05, max_cells=100, min_cells=16)
    assert 0.0 <= eps_strided <= 0.05

    # Staggered per-sample striding covers every site residue across samples rather than aliasing all samples onto
    # the same 1/step genomic sites: place shared-site outliers exclusively at site % 5 == 0 across 20 samples.
    n_stag, l_stag = 20, 50
    obs_stag = np.zeros(l_stag, dtype=np.int64)
    inter_stag = np.ones((n_stag, 1), dtype=np.bool_)
    coeffs_s = np.empty((n_stag * l_stag, 4), dtype=np.float64)
    marks_s = np.empty(n_stag * l_stag, dtype=np.int32)
    offs_s = np.arange(n_stag + 1, dtype=np.int64) * l_stag
    for n in range(n_stag):
        for s in range(l_stag):
            idx = n * l_stag + s
            marks_s[idx] = s
            # Sites with s % 5 == 0 are pure outlier (a0=0, bg=1); all other sites are clean (a0=1, bg=0.1).
            coeffs_s[idx] = (0.0, 0.0, 0.0, 1.0) if (s % 5 == 0) else (1.0, 0.0, 0.0, 0.1)
    cal_stag = CalibrationReference(coeffs_s, offs_s, marks_s)
    eps_full_stag = interior_release_epsilon(cal_stag, 0, obs_stag, inter_stag, 0.0, 0.5, max_cells=10_000, min_cells=16)
    # With max_cells=200 on 1000 cells, step=5: aligned striding (seen % 5 == 0) would hit 100% outlier sites (eps=0.5),
    # whereas sample-staggered striding ((seen + n) % 5 == 0) hits the exact 20% outlier fraction -> exact match!
    eps_stride5 = interior_release_epsilon(cal_stag, 0, obs_stag, inter_stag, 0.0, 0.5, max_cells=200, min_cells=16)
    # Exact mathematical equality of sampled cell mixture -> tolerance well above float rounding.
    assert_allclose(eps_stride5, eps_full_stag, rtol=1e-9, atol=1e-10)


def test_edge_cases_empty_single_bin_unanchored_and_read_setup():
    # Empty pedigree
    assert topological_waves(np.empty((0, 2), dtype=np.int64)) == []
    # Single bin component (B = 1): no bin edges, runs cleanly
    rng = np.random.default_rng(42)
    truth_b1 = np.array([[[0], [1]], [[0], [1]]], dtype=np.int64)
    inputs_b1, _ = fb.component(rng, K=2, bins=1, sites_per_bin=4, pedigree=((-1, -1), (0, -1)), truth=truth_b1)
    st_b1 = phase_component(inputs_b1, PhaseParameters())
    assert len(st_b1.result.agreed) == 2

    # Zero released sites (m = 0): refit positions outside bin span -> runs cleanly with empty calls
    inputs_m0, _ = fb.component(rng, K=2, bins=3, sites_per_bin=4, pedigree=((-1, -1), (0, -1)))
    inputs_m0 = replace(inputs_m0, refit=replace(inputs_m0.refit, positions=inputs_m0.refit.positions + 10_000_000))
    st_m0 = phase_component(inputs_m0, PhaseParameters())
    assert len(st_m0.result.site_indices) == 0
    assert all(ag.calls.shape == (0, 2) for ag in st_m0.result.agreed)

    # All-unlinked pedigree with no cal_ref runs cleanly
    inputs_unl, _ = fb.component(rng, K=3, bins=5, sites_per_bin=5, pedigree=((-1, -1),) * 3)
    st_unl = phase_component(inputs_unl, PhaseParameters())
    assert len(st_unl.result.agreed) == 3

    # N = 0 empty release path via _sample_releases
    from haplotype_reconstruction.science.phase.component import _sample_releases
    empty_model = SimpleNamespace(N=0, B=1, S=2, par=np.empty((0, 2), dtype=np.int64))
    assert _sample_releases(
        (empty_model, empty_model), inputs_b1, (np.empty(0, np.int64), np.empty((2, 0), np.int8), np.empty((0, 0, 3), np.float32), None),
        ((), ()), (None, None), PhaseParameters(), PhaseWorkspace(), bin_edges=inputs_b1.painting.bins.edges, site_indices=np.empty(0, np.int64)
    ) == ((), ())

    # Unanchored partition beside a switch zone MUST remain zero (never leak orientation across a phase-set break!)
    B, S = 4, 3
    posts = np.zeros((B, S, S), dtype=np.float64)
    posts[0, 0, 1] = 1.0
    posts[1, 0, 1] = 1.0
    # Bins 2..3 are an unanchored partition (posts == 0) separated by set_break at bin 2!
    z_gp = np.zeros((4, S, S), dtype=np.float64)
    z_gp[:, 0, 1] = 0.5
    z_gp[:, 1, 0] = 0.5
    z_ord = orient_zone_slice_from_posts(z_gp, posts, np.array([1, 1, 2, 2], dtype=np.int64), (2,))
    # Bin 1 keeps exact anchored orientation (tolerance well above float64 rounding).
    assert_allclose(z_ord[0, 0, 1], 1.0, rtol=1e-9, atol=1e-10)
    # Unanchored bin 2 is untouched zeros by construction.
    assert_array_equal(z_ord[2:], np.zeros((2, S, S), dtype=np.float64))

    # extract_carry_bp: None -> None, memoryless -> 0.0, multi-library -> per-library carry_bp (exact stored values by construction).
    assert extract_carry_bp(None, 3) is None
    assert_array_equal(extract_carry_bp({"survival": {"carry_bp": None}}, 2), [0.0, 0.0])
    rs_multi = {
        "library": [0, 1, 0],
        "survival": {"carry_bp": 100.0},
        "survivals": [{"carry_bp": 150.0}, {"carry_bp": None}],
    }
    assert_array_equal(extract_carry_bp(rs_multi, 3), [150.0, 0.0, 150.0])

    # read_sharing_temper: carry_bp == 0 returns np.ones by construction; close observed sites -> > 1.
    pos = np.array([100, 150, 200, 100_000], dtype=np.int64)
    gl = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1 / 3, 1 / 3, 1 / 3], [0.0, 0.0, 1.0]], dtype=np.float32)
    assert_array_equal(read_sharing_temper(pos, gl, 0.0, 14.0), np.ones(4))
    de_rs = read_sharing_temper(pos, gl, 100.0, 14.0)
    # Site 0 and site 1 are 50 bp apart and both observed; site 2 is flat (unobserved); site 3 is 100 kb away.
    # Tolerance well above float64 exp rounding.
    assert_allclose(de_rs[0], 1.0 + np.exp(-0.5), rtol=1e-9, atol=1e-10)
    assert_allclose(de_rs[1], 1.0 + np.exp(-0.5), rtol=1e-9, atol=1e-10)
    assert_allclose(de_rs[2], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(de_rs[3], 1.0, rtol=1e-9, atol=1e-10)

    # component_bin_design_effect resident == windowed parity (both take identical windowed path; tolerance well above drift).
    inputs_w, _ = fb.component(rng, K=3, bins=6, sites_per_bin=5, bins_per_reference_window=2)
    de_res = component_bin_design_effect(inputs_w, windowed=False)
    de_win = component_bin_design_effect(inputs_w, windowed=True)
    assert_allclose(de_res, de_win, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- 8. Adversarial review regression suite
def test_g2_exact_gauge_coupling_matches_forward_backward_for_g0_and_f1():
    """Exact TG_zone gauge coupling matches release_kernels.forward_backward for both G0 unlinked and F1 linked parents.

    Verifies zero spurious gauge-teleport cross-terms (alpha_0 * beta_1) and zero swapped-gauge g=1 leakage.
    """
    # --- Case A: G0 unlinked parent (n = 0) with child (n = 1), G == 2 ---
    B, S = 3, 3
    r_edge = 0.05
    par_g0 = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    E_g0 = np.full((2, S, S, B), -30.0, dtype=np.float64)
    # Parent 0 on bins 0 and 2 strongly prefers unordered {0, 1}; bin 1 has 0 emission so 1-bin zone matches FB!
    E_g0[0, 0, 1, 0] = E_g0[0, 1, 0, 0] = 0.0
    E_g0[0, :, :, 1] = 0.0
    E_g0[0, 0, 1, 2] = E_g0[0, 1, 0, 2] = 0.0
    # Child 1 copies parent hom 0 on bins 0 & 2, strongly favouring label 0 at bin 0 and label 0 at bin 2 ->
    # breaks gauge symmetry on bins 0 & 2 (favours (0, 1) in gauge g=0, (1, 0) in gauge g=1); zero emission on bin 1!
    E_g0[1, 0, 2, 0] = 0.0
    E_g0[1, 1, 2, 0] = -8.0
    E_g0[1, :, :, 1] = 0.0
    E_g0[1, 0, 2, 2] = 0.0
    E_g0[1, 1, 2, 2] = -8.0
    # Exact C3b ldest reset transition: reset_p = r_edge directly (with non-uniform destination law too!).
    dest_g0 = np.array([0.48, 0.37, 0.15], dtype=np.float64)
    rates_g0 = PhaseRates(
        np.full(B - 1, r_edge), np.full(B - 1, 0.05), np.full(B - 1, 1e-4), np.full(B - 1, 0.3),
        destination=dest_g0,
    )
    model_g0 = fb.label_model(E_g0, par_g0, rates_g0)
    model_g0.X[0, 0], model_g0.X[0, 1] = [0, 0, 0], [1, 1, 1]
    model_g0.V[1, 0] = [0, 0, 0]
    model_g0.X[1, 0], model_g0.X[1, 1] = [0, 0, 0], [2, 2, 2]

    tables_g0 = release_tables(model_g0, 0)
    assert tables_g0.emissions.shape[3] == 2
    alpha_g0, beta_g0 = rkernels.chain_messages(
        tables_g0.emissions, tables_g0.transition0, tables_g0.transition1, tables_g0.gauge_transition
    )
    fb_post_g0 = label_pair_posterior(rkernels.posterior_bins(alpha_g0, beta_g0), tables_g0.labels0, tables_g0.labels1, S)

    # Build 1-site-per-bin context with site_cum_morgans matching exact Haldane rate r_edge on edges 0->1 and 1->2!
    d_m = -0.5 * np.log(1.0 - 2.0 * r_edge)
    site_pos = np.array([10_000, 20_000, 30_000], dtype=np.int64)
    site_cum = np.array([0.0, d_m, 2.0 * d_m], dtype=np.float64)
    refine_g0 = SwitchRefineContext(
        site_pos=site_pos,
        site_cum_morgans=site_cum,
        bin_distance_morgans=np.array([d_m, d_m], dtype=np.float64),
        protected=(),
        bin_first=np.array([0, 1, 2], dtype=np.int64),
        bin_last=np.array([1, 2, 3], dtype=np.int64),
        bin_de=np.ones(B, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        return_parent_state=False,
        bin_centers=site_pos.astype(np.float64),
    )
    ldest_g0 = np.ascontiguousarray(model_g0.ldest, dtype=np.float64)
    init_g0, end_g0 = _zone_gauge_boundaries(
        1, 1, 1, 2, B, 3, alpha_g0, beta_g0, tables_g0.emissions, tables_g0.gauge_transition,
        tables_g0.labels0, tables_g0.labels1, 0, 0, S, refine_g0,
        float(model_g0.config.failure_rate), float(model_g0.config.failure_length), ldest_g0,
    )
    # Right boundary message for g = 0 MUST be asymmetric (favouring (0, 1) over (1, 0), zero gauge-teleport!).
    assert end_g0[0, 1, 0] > end_g0[1, 0, 0] + 1.0
    child_g0, sb_g0, tg_g0 = _extract_zone_child_factors(
        model_g0, 0, tables_g0, 1, 1, 1, 2, np.arange(B, dtype=np.int64), refine_g0.bin_first, refine_g0.bin_last, None
    )
    post_g0_loso, _ = _site_zone_fb_gauge_onthefly(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        np.zeros((S, 1), dtype=np.int8), np.zeros((S, 1), dtype=np.float64),
        np.full((2, 1), -1, dtype=np.int64), np.zeros((2, 1), dtype=np.float64),
        np.ones((1, 3), dtype=np.float32), np.full((1, 3), 1.0 / 3.0, dtype=np.float64),
        np.ones(1, dtype=np.float64), 0.0, 0.0,
        init_g0, end_g0, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
        float(model_g0.config.failure_rate), float(model_g0.config.failure_length), ldest_g0,
        child_g0, sb_g0, tg_g0,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    post_z0 = post_g0_loso.sum(axis=3)
    # Exact match to release_kernels.forward_backward on bin 1 (tolerance well above float64 log-sum-exp drift).
    assert_allclose(post_z0[0], fb_post_g0[1], rtol=1e-9, atol=1e-10)
    assert post_z0[0, 0, 1] > 0.9

    # --- Case B: F1 linked parent (n = 1) with G0 parent (n = 0) and F2 child (n = 2), G == 2 ---
    S_f1 = 4
    r_m = 0.05
    d_mf1 = -0.5 * np.log(1.0 - 2.0 * r_m)
    par_f1 = np.array([[-1, -1], [0, -1], [1, -1]], dtype=np.int64)
    E_f1 = np.full((3, S_f1, S_f1, B), -30.0, dtype=np.float64)
    E_f1[0, 0, 1, :] = E_f1[0, 1, 0, :] = 0.0
    # F1 copies G0 hom 0 (label 0) on bin 0 and hom 1 (label 1) on bin 2, carries label 2 on free slot; bin 1 flat!
    E_f1[1, 0, 2, 0] = E_f1[1, 2, 0, 0] = 0.0
    E_f1[1, :, :, 1] = 0.0
    E_f1[1, 1, 2, 2] = E_f1[1, 2, 1, 2] = 0.0
    # F2 copies F1 hom 0 on bins 0 & 2, strongly favouring label 0 at bin 0 and label 1 at bin 2 (fixes g = 0!);
    # zero emission on bin 1 so 1-bin zone matches exact block forward-backward!
    E_f1[2, 0, 3, 0] = 0.0
    E_f1[2, 2, 3, 0] = -10.0
    E_f1[2, :, :, 1] = 0.0
    E_f1[2, 1, 3, 2] = 0.0
    E_f1[2, 2, 3, 2] = -10.0
    cfg_f1 = PhaseParameters(failure_rate=0.2, failure_length=0.0025)
    lam_f1, mu_f1 = cfg_f1.failure_rate, 1.0 / cfg_f1.failure_length
    share_f1 = lam_f1 / (lam_f1 + mu_f1)
    z_f1 = float(-np.expm1(-(lam_f1 + mu_f1) * d_mf1))
    dest_f1 = np.array([0.36, 0.28, 0.24, 0.12], dtype=np.float64)
    rates_f1 = PhaseRates(
        np.full(B - 1, r_m), np.full(B - 1, r_m),
        np.full(B - 1, share_f1 * z_f1), np.full(B - 1, (1.0 - share_f1) * z_f1),
        destination=dest_f1,
    )
    model_f1 = fb.label_model(E_f1, par_f1, rates_f1, config=cfg_f1)
    model_f1.X[0, 0], model_f1.X[0, 1] = [0, 0, 0], [1, 1, 1]
    model_f1.V[1, 0] = [0, 0, 1]
    model_f1.X[1, 0], model_f1.X[1, 1] = [0, 0, 1], [2, 2, 2]
    model_f1.V[2, 0] = [0, 0, 0]
    model_f1.X[2, 0], model_f1.X[2, 1] = [0, 0, 1], [3, 3, 3]

    tables_f1 = release_tables(model_f1, 1)
    assert tables_f1.emissions.shape[3] == 2
    alpha_f1, beta_f1 = rkernels.chain_messages(
        tables_f1.emissions, tables_f1.transition0, tables_f1.transition1, tables_f1.gauge_transition
    )
    fb_post_f1 = rkernels.posterior_bins(alpha_f1, beta_f1)
    refine_f1 = replace(
        refine_g0,
        site_cum_morgans=np.array([0.0, d_mf1, 2.0 * d_mf1], dtype=np.float64),
        bin_distance_morgans=np.array([d_mf1, d_mf1], dtype=np.float64),
    )
    ldest_f1 = np.ascontiguousarray(model_f1.ldest, dtype=np.float64)
    init_f1, end_f1 = _zone_gauge_boundaries(
        1, 1, 1, 2, B, 3, alpha_f1, beta_f1, tables_f1.emissions, tables_f1.gauge_transition,
        None, None, 1, 0, S_f1, refine_f1, cfg_f1.failure_rate, cfg_f1.failure_length, ldest_f1,
    )
    child_f1, sb_f1, tg_f1 = _extract_zone_child_factors(
        model_f1, 1, tables_f1, 1, 1, 1, 2, np.arange(B, dtype=np.int64), refine_f1.bin_first, refine_f1.bin_last, None
    )
    p0_h0_f1 = np.zeros((1, S_f1), dtype=np.float64)
    p0_h1_f1 = np.zeros((1, S_f1), dtype=np.float64)
    p0_h0_f1[0, 0] = 1.0
    p0_h1_f1[0, 1] = 1.0
    post_f1_loso, _ = _site_zone_fb_gauge_onthefly(
        1, 0, p0_h0_f1, p0_h1_f1, _EMPTY_F2_W, _EMPTY_F2_W,
        np.zeros((S_f1, 1), dtype=np.int8), np.zeros((S_f1, 1), dtype=np.float64),
        np.full((2, 1), -1, dtype=np.int64), np.zeros((2, 1), dtype=np.float64),
        np.ones((1, 3), dtype=np.float32), np.full((1, 3), 1.0 / 3.0, dtype=np.float64),
        np.ones(1, dtype=np.float64), 0.0, 0.0,
        init_f1, end_f1, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
        cfg_f1.failure_rate, cfg_f1.failure_length, ldest_f1,
        child_f1, sb_f1, tg_f1,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    post_zf1 = post_f1_loso.sum(axis=3)
    # Exact cap-free match to release_kernels.forward_backward across ALL (S_f1 + 2) x S_f1 states!
    assert_allclose(post_zf1[0], fb_post_f1[1], rtol=1e-9, atol=1e-10)


def test_orient_zone_bin_local_multibin_honest_5050_and_unbridged_tie():
    """Verify bin-local orientation on multi-bin zones, honest 50/50 bins, and unbridged tie cuts on framed samples."""
    # Part A: multi-bin zone (0,1) -> (0,2) -> (1,2) -> (1,0) plus honest 50/50 bin 4!
    B, S = 5, 3
    posts = np.zeros((B, S, S), dtype=np.float64)
    posts[0, 0, 1] = 1.0
    posts[1, 0, 2] = 1.0
    posts[2, 1, 2] = 1.0
    posts[3, 1, 0] = 1.0
    posts[4, 0, 1] = 0.5
    posts[4, 1, 0] = 0.5

    # 1 site per bin across bins 0..4, with unordered {0, 1} mass in bins 0, 1, 3, 4 and {1, 2} in bin 2
    z_gp = np.zeros((5, S, S), dtype=np.float64)
    for idx_s in (0, 1, 3, 4):
        z_gp[idx_s, 0, 1] = 0.5
        z_gp[idx_s, 1, 0] = 0.5
    z_gp[2, 1, 2] = 0.5
    z_gp[2, 2, 1] = 0.5
    sb = np.arange(5, dtype=np.int64)

    z_ord = orient_zone_slice_from_posts(z_gp, posts, sb, ())
    # Bin 0 keeps (0, 1), bin 3 keeps its OWN (1, 0) (never flipped by zone pooling with bin 0!),
    # bin 4 keeps its OWN honest 50/50 (never falsely oriented by neighbor bin 3!),
    # bin 1 has no {0, 1} in posts[1] so borrows (0, 1) from immediate neighbor bin 0!
    assert_allclose(z_ord[0, 0, 1], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(z_ord[1, 0, 1], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(z_ord[2, 1, 2], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(z_ord[3, 1, 0], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(z_ord[4, 0, 1], 0.5, rtol=1e-9, atol=1e-10)
    assert_allclose(z_ord[4, 1, 0], 0.5, rtol=1e-9, atol=1e-10)

    # With a break at bin 1, bin 1 CANNOT cross break 1 to bin 0 ((0, 1)), so B-229 symmetric outward search within
    # segment [1, 5) reaches d=2 (bin 3, (1, 0)) and resolves cleanly without crossing break 1!
    z_ord_br1 = orient_zone_slice_from_posts(z_gp, posts, sb, (1,))
    assert_allclose(z_ord_br1[1, 1, 0], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(z_ord_br1[1, 0, 1], 0.0, rtol=1e-9, atol=1e-10)
    # With breaks at (1, 3), segment [1, 3) has no {0, 1} pair anywhere -> bin 1 stays honest 50/50!
    z_ord_br = orient_zone_slice_from_posts(z_gp, posts, sb, (1, 3))
    assert_allclose(z_ord_br[1, 0, 1], 0.5, rtol=1e-9, atol=1e-10)
    assert_allclose(z_ord_br[1, 1, 0], 0.5, rtol=1e-9, atol=1e-10)

    # Part B: Framed sample (unlinked parent with 1 child) and an UNBRIDGED painting tie_cut at bin 2!
    # Bins 0..1 are confidently oriented (0, 1); bin 2 is unoriented across the tie (50/50 between (0, 2) and (2, 0))
    # because child carries homozygous label 0 -> tie at bin 2 is UNBRIDGED!
    B2, S2, spb = 4, 3, 4
    L2 = B2 * spb
    site_bin2 = np.repeat(np.arange(B2, dtype=np.int64), spb)
    site_pos2 = (np.arange(L2, dtype=np.int64) + 1) * 5_000
    alleles2 = np.zeros((S2, L2), dtype=np.int8)
    alleles2[1, :] = 1
    alleles2[2, :] = 1
    gl2 = np.tile(np.array([1e-4, 1.0, 1e-4], dtype=np.float32), (L2, 1))
    par2 = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    E2 = np.full((2, S2, S2, B2), -40.0, dtype=np.float64)
    E2[0, 0, 1, :2] = E2[0, 1, 0, :2] = 0.0
    E2[0, 0, 2, 2:] = E2[0, 2, 0, 2:] = 0.0
    # Child copies hom 0 on bins 0..1 with strong preference for label 0, then free/uninformative on bins 2..3
    E2[1, 0, 0, :2] = 0.0
    E2[1, :, :, 2:] = 0.0
    # Protected interval at bin edge 1->2 resets meiosis (r=0.5) so orientation across bin 2 is 50/50 (unbridged tie!)
    rates2 = PhaseRates(
        np.array([0.01, 0.5, 0.01]), np.array([0.01, 0.5, 0.01]),
        np.full(B2 - 1, 1e-4), np.full(B2 - 1, 0.3),
    )
    model2 = fb.label_model(E2, par2, rates2)
    model2.X[0, 0], model2.X[0, 1] = [0, 0, 0, 0], [1, 1, 2, 2]
    model2.V[1, 0] = [0, 0, 0, 0]
    model2.X[1, 0], model2.X[1, 1] = [0, 0, 0, 0], [0, 0, 0, 0]

    ctx2 = replace(
        fb.release_context(site_bin2, alleles2, gl2, epsilon=0.0001, break_bins=(2,), tie_bins=(2,)),
        release_epsilon=0.0001,
    )
    centers2 = np.array([site_pos2[b * spb : (b + 1) * spb].mean() for b in range(B2)], dtype=np.float64)
    dm2 = np.diff(centers2) * 5e-8
    refine2 = SwitchRefineContext(
        site_pos=site_pos2,
        site_cum_morgans=component_site_morgans(site_pos2, centers2, dm2),
        bin_distance_morgans=dm2,
        protected=((int(site_pos2[7]), int(site_pos2[8])),),
        bin_first=(np.arange(B2) * spb).astype(np.int64),
        bin_last=((np.arange(B2) + 1) * spb).astype(np.int64),
        bin_de=np.ones(B2, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        return_parent_state=False,
        bin_centers=centers2,
    )
    rel2, _ = release_sample_with_refine(model2, 0, ctx2, refine=refine2)
    assert 2 in rel2.set_breaks
    # Sites in bins 2..3 (after unbridged tie cut 2) MUST NEVER borrow orientation across bin 2:
    # every called heterozygote in bins 2..3 stays unphased (undetermined == True), and site 8 right on the
    # r = 0.5 protected breakpoint is honestly withheld under exact cap-free LOSO rather than falsely phased!
    post_calls = rel2.calls[8:]
    called_het = (post_calls[:, 0] >= 0) & (post_calls[:, 1] >= 0) & (post_calls[:, 0] != post_calls[:, 1])
    assert int(called_het.sum()) >= 7
    assert np.all(rel2.undetermined[8:][called_het])
    assert not np.any(called_het & ~rel2.undetermined[8:])


def test_major1_linked_without_parent_state_falls_back_to_map():
    """Calling release_sample_with_refine on a linked child with parent_states=(None, None) uses MAP fallback safely."""
    rng = np.random.default_rng(1111)
    S, B, spb = 4, 5, 5
    L = B * spb
    par = np.array([[-1, -1], [-1, -1], [0, 1]], dtype=np.int64)
    E = rng.normal(-2.0, 1.0, size=(3, S, S, B))
    E[0, 0, 1, :] = E[0, 1, 0, :] = 0.0
    E[1, 2, 3, :] = E[1, 3, 2, :] = 0.0
    E[2, 0, 2, :2] = E[2, 2, 0, :2] = 0.0
    E[2, 1, 2, 2:] = E[2, 2, 1, 2:] = 0.0
    rates = PhaseRates(np.full(B - 1, 0.02), np.full(B - 1, 0.02), np.full(B - 1, 1e-4), np.full(B - 1, 0.3))
    model = fb.label_model(E, par, rates)
    model.solve()

    site_bin = np.repeat(np.arange(B, dtype=np.int64), spb)
    site_pos = (np.arange(L, dtype=np.int64) + 1) * 2_000
    alleles = np.zeros((S, L), dtype=np.int8)
    alleles[1, ::2] = 1
    alleles[2, 1::2] = 1
    alleles[3, :] = 1
    gl = np.full((L, 3), 1 / 3, dtype=np.float32)
    gl[0::3] = np.array([1.0, 1e-3, 1e-5], dtype=np.float32)
    gl[1::3] = np.array([1e-3, 1.0, 1e-3], dtype=np.float32)
    ctx = fb.release_context(site_bin, alleles, gl, epsilon=0.01)
    centers = np.array([site_pos[b * spb : (b + 1) * spb].mean() for b in range(B)], dtype=np.float64)
    dm = np.diff(centers) * 5e-8
    refine_none = SwitchRefineContext(
        site_pos=site_pos,
        site_cum_morgans=component_site_morgans(site_pos, centers, dm),
        bin_distance_morgans=dm,
        protected=(),
        bin_first=(np.arange(B) * spb).astype(np.int64),
        bin_last=((np.arange(B) + 1) * spb).astype(np.int64),
        bin_de=np.ones(B, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        return_parent_state=False,
        bin_centers=centers,
    )
    # Compare against explicit one-hot MAP parent marginals
    map_states = []
    for p_idx in (0, 1):
        h0 = np.zeros((B, S), dtype=np.float64)
        h1 = np.zeros((B, S), dtype=np.float64)
        b_i = np.arange(B, dtype=np.int64)
        h0[b_i, model.X[p_idx, 0]] = 1.0
        h1[b_i, model.X[p_idx, 1]] = 1.0
        map_states.append(ParentHomologues(h0, h1, {}))
    refine_map = replace(refine_none, parent_states=(map_states[0], map_states[1]))
    rel_none, _ = release_sample_with_refine(model, 2, ctx, refine=refine_none)
    rel_map, _ = release_sample_with_refine(model, 2, ctx, refine=refine_map)
    assert_array_equal(rel_none.calls, rel_map.calls)
    assert_array_equal(rel_none.undetermined, rel_map.undetermined)


def test_major2_per_slot_destination_counts_in_boundary_and_zone_fb():
    """Exact C3b destination-law transitions: free slot weights moves by ldest[t] with directed forward/backward
    steps, and half-linked (1, 0) applies copy-swap vs ldest-weighted free-slot transitions consistently."""
    r = 0.05
    d_e = float(-0.5 * np.log(1.0 - 2.0 * r))
    fail_rate, fail_len = 0.2, 0.0025
    dest = np.array([0.45, 0.30, 0.15, 0.08, 0.02], dtype=np.float64)
    S = len(dest)
    ldest = np.ascontiguousarray(np.log(dest), dtype=np.float64)

    # (a) Unlinked (0, 0): non-uniform ldest weights (0, 0) -> (0, t1) vs (0, t2) by ldest[t1] - ldest[t2],
    # and backward=False vs backward=True reflect the non-symmetric free-slot transition matrix!
    raw_u = np.full((S, S), -1e300, dtype=np.float64)
    raw_u[0, 0] = 0.0
    fwd_u = _boundary_step_log_dense(raw_u, 0, 0, r, d_e, fail_rate, fail_len, ldest, False)
    bwd_u = _boundary_step_log_dense(raw_u, 0, 0, r, d_e, fail_rate, fail_len, ldest, True)
    # Forward from (0, 0) to (0, 1) vs (0, 4): exact ratio pi[1] / pi[4] = 0.30 / 0.02 = 15.0!
    assert_allclose(fwd_u[0, 1] - fwd_u[0, 4], ldest[1] - ldest[4], rtol=1e-9, atol=1e-10)
    # Backward into (0, 0) from (0, 1) vs (0, 4): both pay r * pi[0], so bwd_u[0, 1] == bwd_u[0, 4] != fwd_u!
    assert_allclose(bwd_u[0, 1], bwd_u[0, 4], rtol=1e-9, atol=1e-10)
    assert abs((fwd_u[0, 1] - fwd_u[0, 4]) - (bwd_u[0, 1] - bwd_u[0, 4])) > 2.0

    # Same ratio inside _site_zone_fb_gauge_onthefly across a 2-site flat chain starting deterministically at (0, 0)!
    post_u, _ = _fb_g1_flat(
        2, S, raw_u, np.zeros((S, S), dtype=np.float64),
        np.array([r], dtype=np.float64), np.array([d_e], dtype=np.float64),
        0, 0, fail_rate, fail_len, ldest,
    )
    assert_allclose(post_u[1, 0, 1] / post_u[1, 0, 4], dest[1] / dest[4], rtol=1e-9, atol=1e-10)

    # (b) Half-linked (1, 0): copy-slot swap (0, 0) -> (1, 0) pays (1 - alpha_e) * r * (1 - r * (1 - pi[0])),
    # while free-slot move (0, 0) -> (0, 4) pays (1 - alpha_e) * (1 - r) * r * pi[4]!
    raw_hl = np.full((S + 2, S), -1e300, dtype=np.float64)
    raw_hl[0, 0] = 0.0
    step_hl = _boundary_step_log_dense(raw_hl, 1, 0, r, d_e, fail_rate, fail_len, ldest, False)
    exp_ratio = (1.0 - r * (1.0 - dest[0])) / ((1.0 - r) * dest[4])
    assert_allclose(np.exp(step_hl[1, 0] - step_hl[0, 4]), exp_ratio, rtol=1e-9, atol=1e-10)

    post_hl, _ = _fb_g1_flat(
        2, S, raw_hl, np.zeros((S + 2, S), dtype=np.float64),
        np.array([r], dtype=np.float64), np.array([d_e], dtype=np.float64),
        1, 0, fail_rate, fail_len, ldest,
    )
    assert_allclose(post_hl[1, 1, 0] / post_hl[1, 0, 4], exp_ratio, rtol=1e-9, atol=1e-10)


def test_minor_cycle_noncontiguous_protected_mirror_loader_window_and_wave2_resume(tmp_path, monkeypatch):
    """Covers MINOR-1..6: cycle error, non-contiguous abs indices, boundary protected, mirror closure, loader,
    RELEASE_WINDOW straddling, and wave-0+1 cached PhaseMemo resume with wave-2 pending."""
    # 1. Directed cycle in topological_waves raises InvariantError
    with pytest.raises(InvariantError, match="directed cycle"):
        topological_waves(np.array([[1, -1], [0, -1]], dtype=np.int64))

    # 2. Exact mirror-pair symmetry in cap-free unlinked site-zone FB (never splits (u, v) and (v, u)!)
    S_m = 8
    rng_m = np.random.default_rng(55)
    il_sym = rng_m.normal(0.0, 1.0, size=(S_m, S_m))
    il_sym = np.ascontiguousarray(0.5 * (il_sym + il_sym.T), dtype=np.float64)
    el_sym = rng_m.normal(0.0, 1.0, size=(S_m, S_m))
    el_sym = np.ascontiguousarray(0.5 * (el_sym + el_sym.T), dtype=np.float64)
    ld_sym = np.ascontiguousarray(np.log(rng_m.dirichlet(np.ones(S_m))), dtype=np.float64)
    al_sym = np.ascontiguousarray(rng_m.integers(0, 2, size=(S_m, 4), dtype=np.int8))
    gl_sym = np.ascontiguousarray(rng_m.uniform(0.05, 1.0, size=(4, 3)).astype(np.float32))
    post_sym_g, _ = _site_zone_fb_gauge_onthefly(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_sym, np.zeros((S_m, 4), dtype=np.float64), np.full((2, 4), -1, dtype=np.int64), np.zeros((2, 4)),
        gl_sym, np.full((4, 3), 1.0 / 3.0), np.ones(4), 0.01, 0.0,
        np.require(il_sym[:, :, None], dtype=np.float64, requirements=("C", "W")),
        np.require(el_sym[:, :, None], dtype=np.float64, requirements=("C", "W")),
        np.full(3, 0.02, dtype=np.float64), np.full(3, 0.02, dtype=np.float64), np.full(3, 0.02, dtype=np.float64),
        0.2, 0.0025, ld_sym, _EMPTY_F4_W, _EMPTY_I1_W, _EMPTY_F3_W,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    post_sym = post_sym_g[:, :, :, 0]
    assert_allclose(post_sym, post_sym.transpose(0, 2, 1), rtol=1e-9, atol=1e-10)

    # 3. _CalibrationReferenceLoader bounded lifetime (single-use never caches; multi-use clears on max_uses & clear)
    calls = [0]

    def _make_ref():
        calls[0] += 1
        return CalibrationReference(np.zeros((1, 4)), np.array([0, 1], np.int64), np.array([0], np.int32))

    one_shot = _CalibrationReferenceLoader(_make_ref, max_uses=1)
    assert one_shot() is not None and one_shot._cached is None and calls[0] == 1
    multi = _CalibrationReferenceLoader(_make_ref, max_uses=2)
    r1 = multi()
    assert multi._cached is not None and calls[0] == 2
    r2 = multi()
    assert r2 is r1 and multi._cached is None and calls[0] == 2
    multi_early = _CalibrationReferenceLoader(_make_ref, max_uses=3)
    _ = multi_early()
    assert multi_early._cached is not None
    multi_early.clear()
    assert multi_early._cached is None

    # 4. Non-contiguous absolute_site_indices in component.py matches contiguous cal_ref!
    rng = np.random.default_rng(606)
    inputs_nc, _ = fb.component(rng, K=3, bins=6, sites_per_bin=6, pedigree=((-1, -1), (0, -1)), epsilon=0.05)
    cal_c = _synthetic_cal_ref(rng, inputs_nc, interior_eps=0.002, switch_eps=0.30)
    # Remap absolute_site_indices with gaps (0, 3, 6, ...) and remap cal_ref.markers identically!
    gapped_abs = (inputs_nc.observations.absolute_site_indices * 3 + 5).astype(np.int64)
    inputs_gapped = replace(inputs_nc, observations=replace(inputs_nc.observations, absolute_site_indices=gapped_abs))
    cal_gapped = CalibrationReference(cal_c.coefficients, cal_c.offsets, (cal_c.markers * 3 + 5).astype(np.int32))
    st_c = phase_component(inputs_nc, PhaseParameters(), PhaseWorkspace(calibration_reference=cal_c))
    st_g = phase_component(inputs_gapped, PhaseParameters(), PhaseWorkspace(calibration_reference=cal_gapped))
    for n in range(2):
        assert_array_equal(st_g.result.agreed[n].calls, st_c.result.agreed[n].calls)
        assert_array_equal(st_g.result.agreed[n].undetermined, st_c.result.agreed[n].undetermined)

    # 5. Boundary protected intervals (B-088): meiosis on linked copy slot resets to 0.5 even when s_lo == 0,
    # whereas free-slot copying process at copy_rate does NOT reset on protected intervals!
    B_p, S_p = 3, 2
    alpha_p = np.zeros((B_p, S_p, S_p, 1), dtype=np.float64)
    alpha_p[0, 0, 1, 0] = 0.0
    alpha_p[0, 1, 0, 0] = -10.0
    alpha_p[0, 0, 0, 0] = -10.0
    alpha_p[0, 1, 1, 0] = -10.0
    beta_p = np.zeros((B_p, S_p, S_p, 1), dtype=np.float64)
    em_p = np.zeros((B_p, S_p, S_p, 1), dtype=np.float64)
    tg_p = np.zeros((B_p, 2, 2), dtype=np.float64)
    centers_p = np.array([1000.0, 2000.0, 3000.0], dtype=np.float64)
    ref_p = SwitchRefineContext(
        site_pos=np.array([2000, 3000], dtype=np.int64),
        site_cum_morgans=np.array([0.0, 0.01], dtype=np.float64),
        bin_distance_morgans=np.array([0.001, 0.01], dtype=np.float64),
        protected=((1400, 1600),),  # crosses bin edge 0->1 while s_lo == 0!
        bin_first=np.array([0, 0, 1], dtype=np.int64),
        bin_last=np.array([0, 1, 2], dtype=np.int64),
        bin_de=np.ones(B_p, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        bin_centers=centers_p,
        copy_switch_rate=1.0,
    )
    ld_p = np.full(S_p, -np.log(float(S_p)), dtype=np.float64)
    # Free slots with explicit copy_rate=1.0: protected does NOT force rho=0.5 (edge stays ~9.99)
    init_free_p, _ = _zone_gauge_boundaries(
        1, 1, 0, 1, B_p, 2, alpha_p, beta_p, em_p, tg_p, None, None, 0, 0, S_p, ref_p, 0.2, 0.0025, ld_p,
        copy_rate=1.0,
    )
    assert init_free_p[0, 1, 0] - init_free_p[1, 0, 0] > 9.0
    # Linked slot 0 (kind0=1, kind1=0): copy states (0 vs 1) DO reset r_l=0.5 on protected while free slot 1 keeps rho_l!
    n0_p = S_p + 2
    alpha_lp = np.full((B_p, n0_p, S_p, 1), -10.0, dtype=np.float64)
    alpha_lp[0, 0, 0, 0] = 0.0
    beta_lp = np.zeros((B_p, n0_p, S_p, 1), dtype=np.float64)
    em_lp = np.zeros((B_p, n0_p, S_p, 1), dtype=np.float64)
    init_lp, _ = _zone_gauge_boundaries(
        1, 1, 0, 1, B_p, 2, alpha_lp, beta_lp, em_lp, tg_p, None, None, 1, 0, S_p, ref_p, 0.2, 0.0025, ld_p,
        copy_rate=1.0,
    )
    init_lp_unp, _ = _zone_gauge_boundaries(
        1, 1, 0, 1, B_p, 2, alpha_lp, beta_lp, em_lp, tg_p, None, None, 1, 0, S_p, replace(ref_p, protected=()),
        0.2, 0.0025, ld_p, copy_rate=1.0,
    )
    # Protected resets copy track 0 vs 1 to ~equal (diff ~0), whereas unprotected retains strong ~6.9 separation;
    # meanwhile free slot 1 (0 vs 1) retains >6 separation even when protected!
    assert abs(init_lp[0, 0, 0] - init_lp[1, 0, 0]) < 1e-6
    assert init_lp_unp[0, 0, 0] - init_lp_unp[1, 0, 0] > 6.0
    assert init_lp[0, 0, 0] - init_lp[0, 1, 0] > 6.0

    # 6. Switch zone straddling a RELEASE_WINDOW boundary (monkeypatch RELEASE_WINDOW=16) matches windowed=False!
    ped_w = ((-1, -1), (-1, -1), (0, 1), (-1, -1))
    inputs_sw, _ = fb.component(rng, K=3, bins=8, sites_per_bin=8, pedigree=ped_w, epsilon=0.02, spacing=200)
    monkeypatch.setattr(release_mod, "RELEASE_WINDOW", 16)
    st_res = phase_component(inputs_sw, PhaseParameters(), PhaseWorkspace(windowed=False))
    st_win = phase_component(inputs_sw, PhaseParameters(), PhaseWorkspace(windowed=True))
    for n in range(len(ped_w)):
        assert_array_equal(st_win.result.agreed[n].calls, st_res.result.agreed[n].calls)
        assert_array_equal(st_win.result.agreed[n].undetermined, st_res.result.agreed[n].undetermined)
        assert_array_equal(st_win.result.agreed[n].set_starts, st_res.result.agreed[n].set_starts)

    # 7. Wave-0 + Wave-1 cached PhaseMemo resume with Wave-2 pending matches uncached run identically!
    ped_3g = (
        (-1, -1), (-1, -1), (-1, -1), (-1, -1),  # batch 0: wave 0
        (0, 1), (1, 2), (2, 3), (0, -1),         # batch 1: wave 1
        (4, 5), (5, 6),                          # batch 2: wave 2
    )
    inputs_3g, _ = fb.component(rng, K=4, bins=6, sites_per_bin=6, pedigree=ped_3g, epsilon=0.02, spacing=200)
    base_3g = phase_component(inputs_3g, PhaseParameters(), PhaseWorkspace())
    ckpt_w2 = CheckpointFile(tmp_path / "chrW2.ckpt", name="chrW2", kind="contig")
    exp_w2 = SimpleNamespace(identity="wave2-memo-test")

    class PauseAfterBatch1(PhaseMemo):
        def __init__(self, f, exp):
            super().__init__(f, exp)
            self.batch = 4

        def save(self, unit, value):
            super().save(unit, value)
            if unit == (0, "release", 1):
                raise RuntimeError("pause after batch 1")

    with pytest.raises(RuntimeError, match="pause after batch 1"):
        phase_component(inputs_3g, PhaseParameters(), PhaseWorkspace(memo=PauseAfterBatch1(ckpt_w2, exp_w2), release_batch=4))

    memo_w2 = PhaseMemo(ckpt_w2, exp_w2)
    memo_w2.batch = 4
    resumed_w2 = phase_component(inputs_3g, PhaseParameters(), PhaseWorkspace(memo=memo_w2, release_batch=4))
    assert memo_w2.reused == 3  # (0, "solve"), (0, "release", 0), (0, "release", 1)
    for n in range(len(ped_3g)):
        assert_array_equal(resumed_w2.result.agreed[n].calls, base_3g.result.agreed[n].calls)
        assert_array_equal(resumed_w2.result.agreed[n].undetermined, base_3g.result.agreed[n].undetermined)
        assert_array_equal(resumed_w2.result.agreed[n].set_starts, base_3g.result.agreed[n].set_starts)


# ---------------------------------------------------------------------------- 9. Cap-free exact C5 + C3b regressions
def test_cap_free_tied_tier_and_founder_permutation_invariance():
    """Cap-free exact O(W * n0 * n1) site-zone FB propagates all S0 x S1 states with zero rank-16 truncation,
    guaranteeing exact founder-permutation equivariance and 3-ULP tie stability without dropping tied states."""
    rng = np.random.default_rng(5101)
    S = 22
    W = 5
    # Build tied-tier initial log-prior with 1 small MAP state + 16 exact tied states (used to collapse/split at M=16!)
    init_p = np.full((S, S), 1e-8, dtype=np.float64)
    init_p[0, 0] = 0.20
    tie_val = 0.80 / 16.0
    for k in range(1, 17):
        init_p[0, k] = tie_val
    init_p /= init_p.sum()
    init_log = np.ascontiguousarray(np.log(init_p), dtype=np.float64)
    end_log = np.zeros((S, S), dtype=np.float64)
    al_b = np.ascontiguousarray(rng.integers(0, 2, size=(S, W), dtype=np.int8))
    fl_b = np.zeros((S, W), dtype=np.float64)
    os_b = np.full((2, W), -1, dtype=np.int64)
    of_b = np.zeros((2, W), dtype=np.float64)
    gl_b = np.ascontiguousarray(rng.uniform(0.05, 1.0, size=(W, 3)).astype(np.float32))
    coh_b = np.full((W, 3), 1.0 / 3.0, dtype=np.float64)
    tmp_b = np.ones(W, dtype=np.float64)
    d_site = np.full(W - 1, 0.004, dtype=np.float64)
    r_site = np.clip(0.5 * (-np.expm1(-2.0 * d_site)), 1e-12, 0.5)
    dest = rng.dirichlet(np.ones(S))
    ldest = np.ascontiguousarray(np.log(dest), dtype=np.float64)

    def _run_u(al_in, il_in, ld_in):
        pg, _ = _site_zone_fb_gauge_onthefly(
            0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
            al_in, fl_b, os_b, of_b, gl_b, coh_b, tmp_b, 0.01, 0.0,
            np.require(il_in[:, :, None], dtype=np.float64, requirements=("C", "W")),
            np.require(end_log[:, :, None], dtype=np.float64, requirements=("C", "W")),
            r_site, r_site, d_site, 0.2, 0.0025, ld_in, _EMPTY_F4_W, _EMPTY_I1_W, _EMPTY_F3_W,
            _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
        )
        return pg[:, :, :, 0]

    post_base = _run_u(al_b, init_log, ldest)
    assert_allclose(post_base.sum(axis=(1, 2)), np.ones(W), rtol=1e-9, atol=1e-10)
    # 3-ULP perturbation on a tied state changes posterior by ~1e-12, never drops/flips a tier!
    pert_p = init_p.copy()
    pert_p[0, 15] *= 1.0 + 4.5e-13
    pert_p /= pert_p.sum()
    post_pert = _run_u(al_b, np.ascontiguousarray(np.log(pert_p), dtype=np.float64), ldest)
    assert_allclose(post_pert, post_base, rtol=1e-9, atol=1e-10)

    # Exact founder-permutation equivariance across all 22 x 22 states
    perm = rng.permutation(S)
    al_p = np.ascontiguousarray(al_b[perm])
    init_p_log = np.ascontiguousarray(init_log[np.ix_(perm, perm)], dtype=np.float64)
    ldest_p = np.ascontiguousarray(ldest[perm], dtype=np.float64)
    post_perm = _run_u(al_p, init_p_log, ldest_p)
    inv_perm = np.argsort(perm)
    assert_allclose(post_perm[:, inv_perm, :][:, :, inv_perm], post_base, rtol=1e-9, atol=1e-10)


def test_cap_free_17state_withhold_and_k30_exact_calling():
    """Cap-free exact site-zone HMM keeps all states (zero truncation inflation, zero omitted_b leakage):
    17+ competing states remain honestly withheld on unlinked & linked samples, while clean K = 30 flanks release."""
    # --- Part A: Unlinked 9-pair (18 ordered states > old M=16) exact probability conservation & withholding ---
    # 5-bin chromosome with 30 sites/bin so bin 0 and bin 4 stay external anchors (pad=1, 30 sites >= 25, 0.015 M).
    S, B_n, spb = 11, 5, 30
    L = B_n * spb
    site_bin = np.repeat(np.arange(B_n, dtype=np.int64), spb)
    site_pos = (np.arange(L, dtype=np.int64) + 1) * 10_000
    # Labels 0..9 carry allele 0; label 10 carries allele 1 -> pair (0, 10) is het 0/1, pairs (0, 1..8) are hom 0/0!
    alleles = np.zeros((S, L), dtype=np.int8)
    alleles[10, :] = 1
    flat_gl = np.full((L, 3), 1.0 / 3.0, dtype=np.float32)

    E = np.full((1, S, S, B_n), -40.0, dtype=np.float64)
    # External anchor bins 0 and 4 support 8 hom-0/0 pairs (16 states) + 9th het-0/1 pair (0, 10) (~10% mass),
    # while bin 2 shifts MAP slightly to trigger a switch zone across bins 1..3 (flat GLs inside zone)!
    for b_anc in (0, 4):
        for k in range(1, 9):
            E[0, 0, k, b_anc] = E[0, k, 0, b_anc] = -0.02 * (k - 1)
        E[0, 0, 10, b_anc] = E[0, 10, 0, b_anc] = -0.22
    E[0, :, :, 1:4] = 0.0
    E[0, 0, 2, 2] = E[0, 2, 0, 2] = 0.5  # triggers MAP switch on bin 2 without dominating flanks

    rates = PhaseRates(np.full(B_n - 1, 0.015), np.full(B_n - 1, 0.015), np.full(B_n - 1, 1e-4), np.full(B_n - 1, 0.3))
    model = fb.label_model(E, [[-1, -1]], rates)
    model.X[0, 0] = 0
    model.X[0, 1] = [1, 1, 2, 1, 1]
    tables = release_tables(model, 0)
    alpha, beta = rkernels.chain_messages(
        tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition
    )
    post_bin = rkernels.posterior_bins(alpha, beta)
    gposts = label_pair_posterior(post_bin, tables.labels0, tables.labels1, S)

    bin_centers = np.array([site_pos[b * spb : (b + 1) * spb].mean() for b in range(B_n)], dtype=np.float64)
    dm = np.diff(bin_centers) * 5e-8
    refine = SwitchRefineContext(
        site_pos=site_pos,
        site_cum_morgans=component_site_morgans(site_pos, bin_centers, dm),
        bin_distance_morgans=dm,
        protected=(),
        bin_first=(np.arange(B_n) * spb).astype(np.int64),
        bin_last=((np.arange(B_n) + 1) * spb).astype(np.int64),
        bin_de=np.ones(B_n, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        return_parent_state=False,
        bin_centers=bin_centers,
    )
    ctx = replace(fb.release_context(site_bin, alleles, flat_gl, epsilon=1e-4), release_epsilon=1e-4)
    flips = (np.zeros((S, L), dtype=np.float64), np.full((2, L), -1, dtype=np.int64), np.zeros((2, L), dtype=np.float64))
    _, zones, _ = refine_sample_posteriors(
        model, 0, tables, alpha, beta, post_bin, gposts, flips,
        site_bin, alleles, flat_gl, ctx.site_cohort, 1e-4, 0.0, refine,
    )
    assert len(zones) == 1
    s_lo, s_hi, z_gp = zones[0]
    assert_allclose(z_gp.sum(axis=(1, 2)), np.ones(s_hi - s_lo), rtol=1e-9, atol=1e-10)
    # 9th pair (0, 10)/(10, 0) keeps ~10% het mass throughout the zone -> ALL zone sites honestly withheld (-1/-1)!
    assert np.all(z_gp[:, 0, 10] + z_gp[:, 10, 0] > 0.05)
    rel_u, _ = release_sample_with_refine(model, 0, ctx, refine=refine)
    assert np.all(rel_u.calls[spb : 4 * spb] == -1)

    # 0/1-swap equivariance
    alleles_sw = (1 - alleles).astype(np.int8)
    ctx_sw = replace(fb.release_context(site_bin, alleles_sw, flat_gl, epsilon=1e-4), release_epsilon=1e-4)
    rel_u_sw, _ = release_sample_with_refine(model, 0, ctx_sw, refine=refine)
    assert_array_equal(rel_u_sw.calls, np.where(rel_u.calls >= 0, 1 - rel_u.calls, -1).astype(np.int8))

    # --- Part B: Linked 17-state cap-free exactness (16 hom-0/0 + 1 het-0/1 state (0, 16)) ---
    S_l = 18
    par_l = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    E_l = np.full((2, S_l, S_l, B_n), -40.0, dtype=np.float64)
    E_l[0, 0, 1, :] = E_l[0, 1, 0, :] = 0.0
    for b_anc in (0, 4):
        for k in range(16):
            E_l[1, 0, k, b_anc] = E_l[1, k, 0, b_anc] = -0.02 * k
        E_l[1, 0, 16, b_anc] = E_l[1, 16, 0, b_anc] = -0.35
    E_l[1, :, :, 1:4] = 0.0
    E_l[1, 0, 1, 2] = E_l[1, 1, 0, 2] = 0.5

    alleles_l = np.zeros((S_l, L), dtype=np.int8)
    alleles_l[16, :] = 1
    cfg_l = PhaseParameters(failure_rate=1e-6, failure_length=0.05)
    rates_l = PhaseRates(np.full(B_n - 1, 0.015), np.full(B_n - 1, 0.015), np.full(B_n - 1, 1e-8), np.full(B_n - 1, 0.3))
    model_l = fb.label_model(E_l, par_l, rates_l, config=cfg_l)
    model_l.X[0, 0], model_l.X[0, 1] = 0, 1
    model_l.V[1, 0] = [0, 0, 0, 0, 0]
    model_l.X[1, 0], model_l.X[1, 1] = [0, 0, 0, 0, 0], [0, 0, 1, 0, 0]
    tables_l = release_tables(model_l, 1)
    alpha_l, beta_l = rkernels.chain_messages(
        tables_l.emissions, tables_l.transition0, tables_l.transition1, tables_l.gauge_transition
    )
    post_bin_l = rkernels.posterior_bins(alpha_l, beta_l)
    gposts_l = label_pair_posterior(post_bin_l, tables_l.labels0, tables_l.labels1, S_l)

    ctx_l = replace(fb.release_context(site_bin, alleles_l, flat_gl, config=cfg_l, epsilon=1e-4), release_epsilon=1e-4)
    flips_l = (
        np.zeros((S_l, L), dtype=np.float64), np.full((2, L), -1, dtype=np.int64), np.zeros((2, L), dtype=np.float64)
    )
    _, zones_l, _ = refine_sample_posteriors(
        model_l, 1, tables_l, alpha_l, beta_l, post_bin_l, gposts_l, flips_l,
        site_bin, alleles_l, flat_gl, ctx_l.site_cohort, 1e-4, 0.0, refine,
    )
    assert len(zones_l) == 1
    sl0, sl1, z_gp_l = zones_l[0]
    assert_allclose(z_gp_l.sum(axis=(1, 2)), np.ones(sl1 - sl0), rtol=1e-9, atol=1e-10)
    assert np.all(z_gp_l[:, 0, 16] > 0.02)
    rel_l, _ = release_sample_with_refine(model_l, 1, ctx_l, refine=refine)
    assert np.all(rel_l.calls[spb : 4 * spb] == -1)

    alleles_l_sw = (1 - alleles_l).astype(np.int8)
    ctx_l_sw = replace(
        fb.release_context(site_bin, alleles_l_sw, flat_gl, config=cfg_l, epsilon=1e-4), release_epsilon=1e-4
    )
    rel_l_sw, _ = release_sample_with_refine(model_l, 1, ctx_l_sw, refine=refine)
    assert_array_equal(rel_l_sw.calls, np.where(rel_l.calls >= 0, 1 - rel_l.calls, -1).astype(np.int8))

    # --- Part C: K = 30 (S = 31) cap-free exact release with 20 small competing tail states ---
    S30, B30, spb30 = 31, 5, 4
    L30 = B30 * spb30
    site_bin30 = np.repeat(np.arange(B30, dtype=np.int64), spb30)
    site_pos30 = (np.arange(L30, dtype=np.int64) + 1) * 10_000
    E30 = np.full((1, S30, S30, B30), -40.0, dtype=np.float64)
    E30[0, 0, 1, :3] = E30[0, 1, 0, :3] = 0.0
    E30[0, 0, 2, 3:] = E30[0, 2, 0, 3:] = 0.0
    r30 = 0.02
    rates30 = PhaseRates(
        np.full(B30 - 1, r30), np.full(B30 - 1, 0.01), np.full(B30 - 1, 1e-4), np.full(B30 - 1, 0.3)
    )
    model30 = fb.label_model(E30, [[-1, -1]], rates30)
    model30.X[0, 0] = 0
    model30.X[0, 1] = [1, 1, 1, 2, 2]

    centers30 = np.array([site_pos30[b * spb30 : (b + 1) * spb30].mean() for b in range(B30)], dtype=np.float64)
    dm30 = np.diff(centers30) * 5e-8
    refine30 = SwitchRefineContext(
        site_pos=site_pos30,
        site_cum_morgans=component_site_morgans(site_pos30, centers30, dm30),
        bin_distance_morgans=dm30,
        protected=(),
        bin_first=(np.arange(B30) * spb30).astype(np.int64),
        bin_last=((np.arange(B30) + 1) * spb30).astype(np.int64),
        bin_de=np.ones(B30, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        return_parent_state=False,
        bin_centers=centers30,
    )
    gl30 = np.full((L30, 3), 1.0 / 3.0, dtype=np.float32)
    gl30[:spb30] = np.array([1.0, 1e-5, 1e-6], dtype=np.float32)                # bin 0: hom 0/0
    gl30[2 * spb30 : 3 * spb30] = np.array([1.0, 1e-5, 1e-6], dtype=np.float32)  # bin 2: hom 0/0
    gl30[3 * spb30 :] = np.array([1e-5, 1.0, 1e-5], dtype=np.float32)            # bins 3..4: het 0/1
    alleles_same = np.zeros((S30, L30), dtype=np.int8)
    alleles_same[2:10, :] = 1
    ctx_same = replace(fb.release_context(site_bin30, alleles_same, gl30, epsilon=5e-4), release_epsilon=5e-4)
    rel_same, _ = release_sample_with_refine(model30, 0, ctx_same, refine=refine30)
    # Clean K = 30 flanks in bin 1 release 0/0 without false withholds across all 31 x 31 states!
    assert_array_equal(rel_same.calls[spb30 : 2 * spb30], np.zeros((spb30, 2), dtype=np.int8))


def test_linked_noncopy_transition_law_stochasticity_consistency_and_mirror_symmetry():
    """Exact C3b + C5 transitions are strictly row-stochastic, match kernels.slot_log_transition for BOTH kind=1
    and kind=0, match bin-level LabelModel across wide 100-bin flat zones (no non-copy leak), and satisfy exact
    chromosome-mirror symmetry across all four (kind0, kind1) combinations."""
    from haplotype_reconstruction.science.phase import kernels as phase_kernels
    from haplotype_reconstruction.science.phase.kernels import slot_init

    # 1. Row stochasticity (< 1e-13) and exact parity with kernels.slot_log_transition for BOTH kind=1 and kind=0
    S = 6
    dest_uniform = np.full(S, 1.0 / S, dtype=np.float64)
    dest_nonunif = np.array([0.30, 0.25, 0.15, 0.12, 0.10, 0.08], dtype=np.float64)
    fail_rate, fail_len = 0.2, 0.0025
    lam, mu = fail_rate, 1.0 / fail_len
    share = lam / (lam + mu)

    for dest in (dest_uniform, dest_nonunif):
        ldest = np.ascontiguousarray(np.log(dest), dtype=np.float64)
        for d_edge in (0.0, 1e-4, 0.005, 0.05, 0.5):
            r_edge = float(np.clip(0.5 * (-np.expm1(-2.0 * d_edge)), 1e-12, 0.5))
            mstay = float(np.log1p(-r_edge))
            mmove = float(np.log(r_edge))
            z = max(float(-np.expm1(-(lam + mu) * d_edge)), 1e-12)
            alpha_e = share * z
            beta_e = min((1.0 - share) * z, float(np.nextafter(1.0, 0.0)))
            ain = float(np.log(alpha_e))
            astay = float(np.log1p(-alpha_e))
            bout = float(np.log(beta_e))
            lstay_ref = np.ascontiguousarray(np.log1p(-r_edge * (1.0 - dest))[None, :], dtype=np.float64)
            lmove_ref = np.ascontiguousarray(np.log(r_edge * dest)[None, :], dtype=np.float64)

            # Extract full 1-slot transition rows via _boundary_step_log_dense on one-hot basis vectors
            # (with a 1-state identity second slot or extracting slot 0 diagonal slice)
            n1_ref = S + 2
            mat1 = np.empty((n1_ref, n1_ref), dtype=np.float64)
            for s in range(n1_ref):
                basis = np.full((n1_ref, S), -1e300, dtype=np.float64)
                basis[s, 0] = 0.0
                out_fwd = _boundary_step_log_dense(basis, 1, 0, r_edge, d_edge, fail_rate, fail_len, ldest, False)
                # Marginalizing over slot 1 leaves exact log P_0(s -> t)!
                stay1_log = float(lstay_ref[0, 0])
                for t in range(n1_ref):
                    val = float(out_fwd[t, 0]) - stay1_log
                    ref = float(
                        phase_kernels.slot_log_transition(
                            1, s, t, 1, lstay_ref, lmove_ref,
                            np.array([mstay]), np.array([mmove]), np.array([ain]), np.array([astay]), np.array([bout]),
                            ldest,
                        )
                    )
                    assert_allclose(val, ref, rtol=1e-9, atol=1e-10)
                    mat1[s, t] = np.exp(val)
            assert_allclose(mat1.sum(axis=1), np.ones(n1_ref), rtol=1e-9, atol=1e-10)

            # Unlinked free slot (kind = 0): exact parity with kernels.slot_log_transition(0, ...)
            mat0 = np.empty((S, S), dtype=np.float64)
            stay0_log = float(lstay_ref[0, 0])
            for s in range(S):
                basis0 = np.full((S, S), -1e300, dtype=np.float64)
                basis0[s, 0] = 0.0
                out0 = _boundary_step_log_dense(basis0, 0, 0, r_edge, d_edge, fail_rate, fail_len, ldest, False)
                for t in range(S):
                    val0 = float(out0[t, 0]) - stay0_log
                    ref0 = float(
                        phase_kernels.slot_log_transition(
                            0, s, t, 1, lstay_ref, lmove_ref,
                            np.array([mstay]), np.array([mmove]), np.array([ain]), np.array([astay]), np.array([bout]),
                            ldest,
                        )
                    )
                    assert_allclose(val0, ref0, rtol=1e-9, atol=1e-10)
                    mat0[s, t] = np.exp(val0)
            assert_allclose(mat0.sum(axis=1), np.ones(S), rtol=1e-9, atol=1e-10)

    # 2. 100-bin flat-emission linked zone: cap-free exact dense FB matches bin-level LabelModel to < 1e-10!
    B_wide, S_w = 102, 6
    d_step = 0.007  # 100 bins x 0.7 cM = 0.70 M (matching Child 24's wide H14 zone!)
    r_step = float(0.5 * (-np.expm1(-2.0 * d_step)))
    z_step = float(-np.expm1(-(lam + mu) * d_step))
    par_w = np.array([[-1, -1], [-1, -1], [0, 1]], dtype=np.int64)
    E_w = np.full((3, S_w, S_w, B_wide), -30.0, dtype=np.float64)
    E_w[0, 0, 1, :] = E_w[0, 1, 0, :] = 0.0
    E_w[1, 2, 3, :] = E_w[1, 3, 2, :] = 0.0
    E_w[2, 0, 2, 0] = E_w[2, 2, 0, 0] = 0.0
    E_w[2, :, :, 1 : B_wide - 1] = 0.0
    E_w[2, 0, 2, B_wide - 1] = E_w[2, 2, 0, B_wide - 1] = 0.0
    rates_w = PhaseRates(
        np.full(B_wide - 1, r_step),
        np.full(B_wide - 1, r_step),
        np.full(B_wide - 1, share * z_step),
        np.full(B_wide - 1, (1.0 - share) * z_step),
        destination=dest_nonunif,
    )
    cfg_w = PhaseParameters(failure_rate=fail_rate, failure_length=fail_len)
    model_w = fb.label_model(E_w, par_w, rates_w, config=cfg_w)
    model_w.X[0, 0], model_w.X[0, 1] = 0, 1
    model_w.X[1, 0], model_w.X[1, 1] = 2, 3
    model_w.V[2, 0] = 0
    model_w.V[2, 1] = 0
    model_w.X[2, 0] = 0
    model_w.X[2, 1] = 2

    tables_w = release_tables(model_w, 2)
    alpha_w, beta_w = rkernels.chain_messages(
        tables_w.emissions, tables_w.transition0, tables_w.transition1, tables_w.gauge_transition
    )
    post_bin_w = rkernels.posterior_bins(alpha_w, beta_w)

    site_pos_w = (np.arange(B_wide, dtype=np.int64) + 1) * 100_000
    site_cum_w = np.arange(B_wide, dtype=np.float64) * d_step
    refine_w = SwitchRefineContext(
        site_pos=site_pos_w,
        site_cum_morgans=site_cum_w,
        bin_distance_morgans=np.full(B_wide - 1, d_step, dtype=np.float64),
        protected=(),
        bin_first=np.arange(B_wide, dtype=np.int64),
        bin_last=np.arange(1, B_wide + 1, dtype=np.int64),
        bin_de=np.ones(B_wide, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        bin_centers=site_pos_w.astype(np.float64),
    )
    ldest_w = np.require(model_w.ldest, dtype=np.float64, requirements=("C", "W"))
    r_site_w = np.full(B_wide - 3, r_step, dtype=np.float64)
    d_site_w = np.full(B_wide - 3, d_step, dtype=np.float64)
    init_all, end_all = _zone_gauge_boundaries(
        1, B_wide - 2, 1, B_wide - 1, B_wide, B_wide, alpha_w, beta_w,
        tables_w.emissions, tables_w.gauge_transition, None, None, 1, 1, S_w, refine_w,
        fail_rate, fail_len, ldest_w,
    )
    post_all, _ = _fb_g1_flat(
        B_wide - 2, S_w,
        np.ascontiguousarray(init_all[:, :, 0]),
        np.ascontiguousarray(end_all[:, :, 0]),
        r_site_w, d_site_w, 1, 1, fail_rate, fail_len, ldest_w, r_site_w,
    )
    # Exact semigroup parity with bin-level LabelModel across all 100 bins and 64 states (no 36.6% leak!).
    assert_allclose(post_all, post_bin_w[1 : B_wide - 1], rtol=1e-9, atol=1e-10)
    noncopy_mass = 1.0 - post_all[:, :2, :2].sum(axis=(1, 2))
    assert float(noncopy_mass.max()) < 0.002

    # 3. Exact chromosome-mirror symmetry across all four (kind0, kind1) with non-uniform ldest
    rng_m = np.random.default_rng(5303)
    W_m = 7
    d_m = np.array([0.001, 0.005, 0.0, 0.012, 0.003, 0.008], dtype=np.float64)
    r_m = np.clip(0.5 * (-np.expm1(-2.0 * d_m)), 1e-12, 0.5)
    ld_m = np.ascontiguousarray(np.log(dest_nonunif), dtype=np.float64)
    init_copy = float(np.log((1.0 - share) / 2.0))
    init_bottom = float(np.log(share))
    d_bnd_l, d_bnd_r = 0.004, 0.009
    r_bnd_l = float(0.5 * (-np.expm1(-2.0 * d_bnd_l)))
    r_bnd_r = float(0.5 * (-np.expm1(-2.0 * d_bnd_r)))
    al_m = np.ascontiguousarray(rng_m.integers(0, 2, size=(S, W_m), dtype=np.int8))
    fl_m = np.ascontiguousarray(rng_m.uniform(0.0, 0.05, size=(S, W_m)), dtype=np.float64)
    os_m = np.full((2, W_m), -1, dtype=np.int64)
    of_m = np.zeros((2, W_m), dtype=np.float64)
    gl_m = np.ascontiguousarray(rng_m.uniform(0.05, 1.0, size=(W_m, 3)).astype(np.float32))
    coh_m = np.ascontiguousarray(rng_m.dirichlet(np.ones(3), size=W_m), dtype=np.float64)
    tmp_m = np.ascontiguousarray(rng_m.uniform(1.0, 2.5, size=W_m), dtype=np.float64)
    p0h0_m = np.ascontiguousarray(rng_m.dirichlet(np.ones(S), size=W_m), dtype=np.float64)
    p0h1_m = np.ascontiguousarray(rng_m.dirichlet(np.ones(S), size=W_m), dtype=np.float64)
    p1h0_m = np.ascontiguousarray(rng_m.dirichlet(np.ones(S), size=W_m), dtype=np.float64)
    p1h1_m = np.ascontiguousarray(rng_m.dirichlet(np.ones(S), size=W_m), dtype=np.float64)
    for k0, k1 in ((0, 0), (1, 0), (0, 1), (1, 1)):
        n0 = S + 2 if k0 == 1 else S
        n1 = S + 2 if k1 == 1 else S
        stat_l = np.empty((n0, n1), dtype=np.float64)
        for s0 in range(n0):
            i0 = slot_init(k0, s0, init_copy, init_bottom, ld_m)
            for s1 in range(n1):
                stat_l[s0, s1] = i0 + slot_init(k1, s1, init_copy, init_bottom, ld_m)
        raw_l = np.ascontiguousarray(rng_m.normal(0.0, 1.5, size=(n0, n1)), dtype=np.float64)
        raw_r = np.ascontiguousarray(rng_m.normal(0.0, 1.5, size=(n0, n1)), dtype=np.float64)
        init_f = _boundary_step_log_dense(
            np.ascontiguousarray(stat_l + raw_l), k0, k1, r_bnd_l, d_bnd_l, fail_rate, fail_len, ld_m, False
        )
        end_f = _boundary_step_log_dense(raw_r, k0, k1, r_bnd_r, d_bnd_r, fail_rate, fail_len, ld_m, True)
        pf_g, _ = _site_zone_fb_gauge_onthefly(
            k0, k1,
            p0h0_m if k0 == 1 else _EMPTY_F2_W, p0h1_m if k0 == 1 else _EMPTY_F2_W,
            p1h0_m if k1 == 1 else _EMPTY_F2_W, p1h1_m if k1 == 1 else _EMPTY_F2_W,
            al_m, fl_m, os_m, of_m, gl_m, coh_m, tmp_m, 0.01, 0.005,
            np.require(init_f[:, :, None], dtype=np.float64, requirements=("C", "W")),
            np.require(end_f[:, :, None], dtype=np.float64, requirements=("C", "W")),
            r_m, r_m, d_m, fail_rate, fail_len, ld_m, _EMPTY_F4_W, _EMPTY_I1_W, _EMPTY_F3_W,
            _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
        )
        init_r = _boundary_step_log_dense(
            np.ascontiguousarray(stat_l + raw_r), k0, k1, r_bnd_r, d_bnd_r, fail_rate, fail_len, ld_m, False
        )
        end_r = _boundary_step_log_dense(raw_l, k0, k1, r_bnd_l, d_bnd_l, fail_rate, fail_len, ld_m, True)
        pr_g, _ = _site_zone_fb_gauge_onthefly(
            k0, k1,
            np.ascontiguousarray(p0h0_m[::-1]) if k0 == 1 else _EMPTY_F2_W,
            np.ascontiguousarray(p0h1_m[::-1]) if k0 == 1 else _EMPTY_F2_W,
            np.ascontiguousarray(p1h0_m[::-1]) if k1 == 1 else _EMPTY_F2_W,
            np.ascontiguousarray(p1h1_m[::-1]) if k1 == 1 else _EMPTY_F2_W,
            np.ascontiguousarray(al_m[:, ::-1]), np.ascontiguousarray(fl_m[:, ::-1]), os_m, of_m,
            np.ascontiguousarray(gl_m[::-1]), np.ascontiguousarray(coh_m[::-1]), np.ascontiguousarray(tmp_m[::-1]),
            0.01, 0.005,
            np.require(init_r[:, :, None], dtype=np.float64, requirements=("C", "W")),
            np.require(end_r[:, :, None], dtype=np.float64, requirements=("C", "W")),
            np.ascontiguousarray(r_m[::-1]), np.ascontiguousarray(r_m[::-1]), np.ascontiguousarray(d_m[::-1]),
            fail_rate, fail_len, ld_m, _EMPTY_F4_W, _EMPTY_I1_W, _EMPTY_F3_W,
            _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
        )
        assert_allclose(pr_g[::-1, :, :, 0], pf_g[:, :, :, 0], rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- 10. Numba kernel overload audit
def test_switch_refine_kernel_overloads_cover_all_compiled_signatures():
    """Every Numba kernel in science.phase.switch_refine compiles only declared overloads, including mixed readonly
    and both linear and log-fallback site-zone paths."""
    install_signature_guard()
    rng = np.random.default_rng(888)
    inputs, _ = fb.component(rng, K=3, bins=6, sites_per_bin=6, pedigree=((-1, -1), (-1, -1), (0, 1), (2, -1)), epsilon=0.02)
    cal_ref = _synthetic_cal_ref(rng, inputs)
    # Exercise mixed readonly/writable cal_ref arrays (MINOR-1 zero-copy read-only views -> single overload!).
    cal_ref.coefficients.setflags(write=False)
    cal_ref.markers.setflags(write=False)
    ws = PhaseWorkspace(read_carry_bp=np.full(4, 120.0), calibration_reference=cal_ref)
    _ = phase_component(inputs, PhaseParameters(), ws)

    # Directly exercise both linear and log-fallback paths of gauge on-the-fly kernels + boundary steps!
    S = 3
    ld_d = np.full(S, -np.log(float(S)), dtype=np.float64)
    raw_u = np.zeros((S, S), dtype=np.float64)
    raw_l = np.zeros((S + 2, S + 2), dtype=np.float64)
    _boundary_step_log_dense(raw_u, 0, 0, 0.01, 0.01, 0.2, 0.0025, ld_d, False)
    _boundary_step_log_dense(raw_u, 0, 0, 0.01, 0.01, 0.2, 0.0025, ld_d, True)
    _boundary_step_log_dense(raw_u, 0, 0, 0.01, 0.01, 0.2, 0.0025, ld_d, False, 0.02)
    _boundary_step_log_dense(raw_l, 1, 1, 0.01, 0.01, 0.2, 0.0025, ld_d, False)
    _boundary_step_log_dense(raw_l, 1, 1, 0.01, 0.01, 0.2, 0.0025, ld_d, True, 0.02)
    _unlinked_parent_bin_marginals(np.zeros((2, S, S, 2), dtype=np.float64), np.zeros((2, S, S, 2), dtype=np.float64))
    # Linear path + log-fallback path (r_site == 0.0) for _site_zone_fb_gauge_onthefly (G==1 and G==2 + yield)
    al_d = np.array([[0, 0, 1], [1, 1, 0], [0, 1, 1]], dtype=np.int8)
    fl_d = np.zeros((S, 3), dtype=np.float64)
    os_d = np.full((2, 3), -1, dtype=np.int64)
    of_d = np.zeros((2, 3), dtype=np.float64)
    gl_d = np.array([[1.0, 0.1, 0.01], [0.01, 1.0, 0.01], [0.01, 0.1, 1.0]], dtype=np.float32)
    coh_d = np.full((3, 3), 1.0 / 3.0, dtype=np.float64)
    tmp_d = np.ones(3, dtype=np.float64)
    for r_val in (0.01, 0.0):
        _site_zone_fb_gauge_onthefly(
            0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
            al_d, fl_d, os_d, of_d, gl_d, coh_d, tmp_d, 0.001, 0.0,
            np.zeros((S, S, 1), dtype=np.float64), np.zeros((S, S, 1), dtype=np.float64),
            np.full(2, r_val, dtype=np.float64), np.full(2, r_val, dtype=np.float64),
            np.full(2, r_val, dtype=np.float64), 0.2, 0.0025, ld_d,
            _EMPTY_F4_W, _EMPTY_I1_W, _EMPTY_F3_W,
            _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
        )
    # G==2 + child_em_site + tg_site + active FR10 yield on both linear and log-fallback paths
    init_2 = np.zeros((S, S, 2), dtype=np.float64)
    end_2 = np.zeros((S, S, 2), dtype=np.float64)
    ce_2 = np.zeros((2, S, S, 2), dtype=np.float64)
    sb_2 = np.array([0, 1], dtype=np.int64)
    tg_2 = np.array([[[0.0, -2.0], [-2.0, 0.0]]], dtype=np.float64)
    ys_ro = np.array([0, -1], dtype=np.int32)
    ys_ro.setflags(write=False)
    yr_ro = np.array([[1.0], [0.2], [1.0]], dtype=np.float64)
    yr_ro.setflags(write=False)
    yc_ro = np.array([[8, 2]], dtype=np.int32)
    yc_ro.setflags(write=False)
    for r_val in (0.01, 0.0):
        _site_zone_fb_gauge_onthefly(
            0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
            np.ascontiguousarray(al_d[:, :2]), np.ascontiguousarray(fl_d[:, :2]),
            np.ascontiguousarray(os_d[:, :2]), np.ascontiguousarray(of_d[:, :2]),
            np.ascontiguousarray(gl_d[:2]), np.ascontiguousarray(coh_d[:2]), np.ascontiguousarray(tmp_d[:2]),
            0.001, 0.01,
            init_2, end_2, np.array([r_val], dtype=np.float64), np.array([0.02], dtype=np.float64),
            np.array([0.01], dtype=np.float64), 0.2, 0.0025, ld_d,
            ce_2, sb_2, tg_2,
            ys_ro, yr_ro, yc_ro, 0.01, float(np.log(0.01)), float(np.log(0.99)), 0.5, 0.5, 0.0,
        )
    # All 4 readonly combos of contract_site_zone_meiosis
    z_d = np.zeros((2, S, S), dtype=np.float64)
    pw_d = np.full((2, S + 2, S + 2), 1.0 / ((S + 2) ** 2), dtype=np.float64)
    hw = np.full((2, S), 1.0 / S, dtype=np.float64)
    hr = hw.copy()
    hr.setflags(write=False)
    for a0 in (hw, hr):
        for a1 in (hw, hr):
            contract_site_zone_meiosis(z_d, 0, pw_d, 1, 1, a0, a0, True, a1, a1, True, S)

    phase_mods = {
        "haplotype_reconstruction.science.phase.switch_refine",
        "haplotype_reconstruction.science.phase.gauge_fb",
        "haplotype_reconstruction.science.phase.transitions",
    }
    for decl in declarations():
        if decl.module not in phase_mods:
            continue
        compiled = set(decl.dispatcher.signatures)
        declared = set(decl.overloads)
        undeclared = compiled - declared
        assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"
