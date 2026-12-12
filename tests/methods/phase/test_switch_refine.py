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
    SWITCH_ZONE_MAX_STATES,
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
    _boundary_step_log,
    _boundary_step_log_linked,
    _linked_slot_log_trans,
    _run_zone_fb,
    _select_active_pairs,
    _site_zone_fb_em,
    _site_zone_fb_em_linked,
    _zone_sector_boundaries,
    align_parent_homologues,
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

    # Site-level meiosis contraction over M active states
    M = 5
    ps0 = rng.integers(0, n0, size=M, dtype=np.int64)
    ps1 = rng.integers(0, n1, size=M, dtype=np.int64)
    post_w = rng.dirichlet(np.ones(M), size=wb)
    z_meio = np.zeros((wb, S, S), dtype=np.float64)
    contract_site_zone_meiosis(
        z_meio, 0, ps0, ps1, post_w, kind0, kind1,
        s0_h0 if kind0 else empty, s0_h1 if kind0 else empty, bool(kind0),
        s1_h0 if kind1 else empty, s1_h1 if kind1 else empty, bool(kind1),
        S,
    )
    dense_w = np.zeros((wb, n0, n1), dtype=np.float64)
    for m_idx in range(M):
        dense_w[:, ps0[m_idx], ps1[m_idx]] += post_w[:, m_idx]
    ref_meio = _dense_contract_reference(dense_w, kind0, kind1, s0_h0, s0_h1, s1_h0, s1_h1, S)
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
    h0, h1 = align_parent_homologues(out, np.zeros(B, dtype=np.int64), np.ones(B, dtype=np.int64))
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
    # Use r_reset = r_edge / (1 - 1/S) so block reset transition matches uniform off-diagonal r_edge / (S - 1)!
    reset_p = r_edge * S / (S - 1)
    rates_g0 = PhaseRates(np.full(B - 1, reset_p), np.full(B - 1, 0.05), np.full(B - 1, 1e-4), np.full(B - 1, 0.3))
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
    px = np.repeat(np.arange(S, dtype=np.int64), S)
    py = np.tile(np.arange(S, dtype=np.int64), S)
    sectors_g0 = _zone_sector_boundaries(
        1, 1, 1, 2, B, 3, px, py, alpha_g0, beta_g0, tables_g0.emissions, tables_g0.gauge_transition,
        tables_g0.labels0, tables_g0.labels1, S, S, S, refine_g0,
    )
    # Right boundary message for g_L = 0 MUST be asymmetric (favouring (0, 1) over (1, 0), zero gauge-teleport!).
    idx_01 = int(np.flatnonzero((px == 0) & (py == 1))[0])
    idx_10 = int(np.flatnonzero((px == 1) & (py == 0))[0])
    assert sectors_g0[0][1][idx_01] > sectors_g0[0][1][idx_10] + 1.0
    post_z0 = _run_zone_fb(
        np.zeros((1, len(px)), dtype=np.float64), px, py, sectors_g0,
        np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), S, S,
    )
    # Exact match to release_kernels.forward_backward on bin 1 (tolerance well above float64 log-sum-exp drift).
    assert_allclose(post_z0[0].reshape(S, S), fb_post_g0[1], rtol=1e-9, atol=1e-10)
    assert post_z0[0, idx_01] > 0.9

    # --- Case B: F1 linked parent (n = 1) with G0 parent (n = 0) and F2 child (n = 2), G == 2 ---
    S_f1 = 4
    r_m = 0.05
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
    reset_f1 = r_m * S_f1 / (S_f1 - 1)
    rates_f1 = PhaseRates(np.full(B - 1, reset_f1), np.full(B - 1, r_m), np.full(B - 1, 1e-12), np.full(B - 1, 0.3))
    cfg_f1 = PhaseParameters(failure_rate=1e-12, failure_length=0.05)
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
    # Restrict active pairs to the 2 copy states x S_f1 free states (non-copy states have ~1e-12 failure mass)
    ps0 = np.repeat(np.arange(2, dtype=np.int64), S_f1)
    ps1 = np.tile(np.arange(S_f1, dtype=np.int64), 2)
    d_mf1 = -0.5 * np.log(1.0 - 2.0 * r_m)
    refine_f1 = replace(
        refine_g0,
        site_cum_morgans=np.array([0.0, d_mf1, 2.0 * d_mf1], dtype=np.float64),
        bin_distance_morgans=np.array([d_mf1, d_mf1], dtype=np.float64),
    )
    sectors_f1 = _zone_sector_boundaries(
        1, 1, 1, 2, B, 3, ps0, ps1, alpha_f1, beta_f1, tables_f1.emissions, tables_f1.gauge_transition,
        None, None, 2, S_f1, S_f1, refine_f1,
    )
    post_zf1 = _run_zone_fb(
        np.zeros((1, len(ps0)), dtype=np.float64), ps0, ps1, sectors_f1,
        np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 2, S_f1,
    )
    # Matches exact block forward-backward on the copy-state block (failure_rate=1e-12 -> agrees well within 1e-8).
    assert_allclose(post_zf1[0].reshape(2, S_f1), fb_post_f1[1, :2, :], rtol=1e-7, atol=1e-8)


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

    # With a break at bin 1, bin 1 CANNOT borrow {0, 1} from bin 0 across the break -> stays honest 50/50!
    z_ord_br = orient_zone_slice_from_posts(z_gp, posts, sb, (1,))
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
    # Sites in bin 2..3 (after unbridged tie cut 2) MUST remain unphased (never borrow orientation across bin 2!).
    assert np.all(rel2.undetermined[8:])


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
    """Single-parent linked sample (n_dest0=2, n_dest1=S) charges r on slot 0 and r/(S-1) on slot 1 consistently."""
    r = 0.05
    S = 6
    # States: 0=(0, 0), 1=(1, 0) [slot 0 switch], 2=(0, 1) [slot 1 switch]
    px = np.array([0, 1, 0], dtype=np.int64)
    py = np.array([0, 0, 1], dtype=np.int64)
    raw = np.array([0.0, -1e300, -1e300], dtype=np.float64)
    step = _boundary_step_log(raw, px, py, r, 2, S)
    # Slot 0 switch pays log(r), slot 1 switch pays log(r / (S - 1)) -> difference equals log(S - 1) exactly!
    assert_allclose(step[1] - step[2], np.log(S - 1), rtol=1e-9, atol=1e-10)

    # Same ratio inside _site_zone_fb_em across a 2-site flat chain starting deterministically at state 0!
    em = np.zeros((2, 3), dtype=np.float64)
    post_loso, _ = _site_zone_fb_em(
        em, px, py, raw, np.zeros(3, dtype=np.float64),
        np.array([np.log(r)], dtype=np.float64), np.array([np.log1p(-r)], dtype=np.float64), 2, S,
    )
    assert_allclose(post_loso[1, 1] / post_loso[1, 2], float(S - 1), rtol=1e-9, atol=1e-10)


def test_minor_cycle_noncontiguous_protected_mirror_loader_window_and_wave2_resume(tmp_path, monkeypatch):
    """Covers MINOR-1..6: cycle error, non-contiguous abs indices, boundary protected, mirror closure, loader,
    RELEASE_WINDOW straddling, and wave-0+1 cached PhaseMemo resume with wave-2 pending."""
    # 1. Directed cycle in topological_waves raises InvariantError
    with pytest.raises(InvariantError, match="directed cycle"):
        topological_waves(np.array([[1, -1], [0, -1]], dtype=np.int64))

    # 2. Mirror-pair closure in _select_active_pairs(pair_symmetric=True) never splits (u, v) and (v, u)!
    S_m = 8
    rng_m = np.random.default_rng(55)
    max_p = rng_m.uniform(0.01, 0.5, size=(S_m, S_m))
    px_s, py_s = _select_active_pairs(max_p, np.array([0, 1]), np.array([2, 3]), pair_symmetric=True)
    assert len(px_s) <= SWITCH_ZONE_MAX_STATES
    pair_set = set(zip(px_s.tolist(), py_s.tolist(), strict=True))
    for u, v in pair_set:
        assert (v, u) in pair_set, f"Mirror pair ({v}, {u}) split from ({u}, {v})"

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

    # 5. Boundary _interval_recomb honours protected intervals when s_lo == 0 (empty bin 0)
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
    )
    px_p = np.array([0, 1], dtype=np.int64)
    py_p = np.array([1, 0], dtype=np.int64)
    secs_p = _zone_sector_boundaries(
        1, 1, 0, 1, B_p, 2, px_p, py_p, alpha_p, beta_p, em_p, tg_p, None, None, S_p, S_p, S_p, ref_p
    )
    # Protected edge 0->1 has r_l = 0.5 -> both (0, 1) and (1, 0) receive identical init_log (0.0)!
    assert_allclose(secs_p[0][0][0], secs_p[0][0][1], rtol=1e-9, atol=1e-10)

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


# ---------------------------------------------------------------------------- 9. Wave 5 Fix B1/B2/B3 regressions
def test_select_active_pairs_tie_tier_non_splitting_and_map_priority():
    """Fix B1: _select_active_pairs prioritizes is_map in both modes and drops any tie/near-tie tier straddling
    SWITCH_ZONE_MAX_STATES, guaranteeing 0/1-swap invariance and founder-permutation invariance."""
    # --- Part A: pair_symmetric=False (linked child rank-16 3-ULP tie split regression) ---
    n_st = 22
    base_p = np.zeros((n_st, n_st), dtype=np.float64)
    # 1 MAP state with tiny posterior (must STILL be retained ahead of 20 higher-mass non-MAP states!)
    base_p[0, 0] = 5e-5
    # 14 clearly separated non-MAP states above the tie tier
    for k in range(1, 15):
        base_p[0, k] = 0.05 - k * 0.002
    # Rank 15 (16th kept slot) vs Rank 16 (17th excluded slot): exact tie perturbed by 3 ULPs (~4.5e-13 rel)
    tie_val = 1.566013526886931e-3
    base_p[0, 15] = tie_val
    base_p[0, 16] = tie_val
    # 2 lower non-MAP states below the tie tier
    base_p[0, 17] = 5e-4
    base_p[0, 18] = 4e-4

    # Perturbed versions flipping the 3-ULP ordering between (0, 15) and (0, 16)
    pert_a = base_p.copy()
    pert_a[0, 15] = tie_val * (1.0 + 4.5e-13)
    pert_b = base_p.copy()
    pert_b[0, 16] = tie_val * (1.0 + 4.5e-13)

    map0 = np.array([0], dtype=np.int64)
    map1 = np.array([0], dtype=np.int64)
    px_base, py_base = _select_active_pairs(base_p, map0, map1, pair_symmetric=False)
    px_a, py_a = _select_active_pairs(pert_a, map0, map1, pair_symmetric=False)
    px_b, py_b = _select_active_pairs(pert_b, map0, map1, pair_symmetric=False)

    assert len(px_base) == 15 <= SWITCH_ZONE_MAX_STATES
    assert (0, 0) in set(zip(px_base.tolist(), py_base.tolist(), strict=True))
    assert (0, 15) not in set(zip(px_base.tolist(), py_base.tolist(), strict=True))
    assert (0, 16) not in set(zip(px_base.tolist(), py_base.tolist(), strict=True))
    assert_array_equal(px_a, px_base)
    assert_array_equal(py_a, py_base)
    assert_array_equal(px_b, px_base)
    assert_array_equal(py_b, py_base)

    # Founder-permutation invariance on pair_symmetric=False
    rng = np.random.default_rng(5101)
    perm = rng.permutation(n_st)
    inv_perm = np.argsort(perm)
    px_p, py_p = _select_active_pairs(
        base_p[np.ix_(perm, perm)], np.array([inv_perm[0]], dtype=np.int64), np.array([inv_perm[0]], dtype=np.int64),
        pair_symmetric=False,
    )
    assert set(zip(perm[px_p].tolist(), perm[py_p].tolist(), strict=True)) == set(
        zip(px_base.tolist(), py_base.tolist(), strict=True)
    )

    # --- Part B: pair_symmetric=True (mirror pairs + mixed diagonal/off-diagonal tie at cap) ---
    S_sym = 12
    sym_p = np.zeros((S_sym, S_sym), dtype=np.float64)
    # 7 clearly separated off-diagonal unordered pairs (14 states), including 1 low-mass MAP pair (0, 1)
    sym_p[0, 1] = sym_p[1, 0] = 2e-5  # MAP pair
    for k in range(2, 8):
        sym_p[0, k] = sym_p[k, 0] = 0.08 - k * 0.005
    # Tie straddling cap=16 between diagonal (8, 8) [cost 1] and off-diagonal (8, 9) [cost 2]
    sym_tie = 0.01
    sym_p[8, 8] = sym_tie
    sym_p[8, 9] = sym_p[9, 8] = sym_tie

    sym_a = sym_p.copy()
    sym_a[8, 8] = sym_tie * (1.0 + 5e-13)
    sym_b = sym_p.copy()
    sym_b[8, 9] = sym_b[9, 8] = sym_tie * (1.0 + 5e-13)

    s_map0 = np.array([0], dtype=np.int64)
    s_map1 = np.array([1], dtype=np.int64)
    sx_0, sy_0 = _select_active_pairs(sym_p, s_map0, s_map1, pair_symmetric=True)
    sx_a, sy_a = _select_active_pairs(sym_a, s_map0, s_map1, pair_symmetric=True)
    sx_b, sy_b = _select_active_pairs(sym_b, s_map0, s_map1, pair_symmetric=True)

    assert len(sx_0) == 14 <= SWITCH_ZONE_MAX_STATES
    assert_array_equal(sx_a, sx_0)
    assert_array_equal(sy_a, sy_0)
    assert_array_equal(sx_b, sx_0)
    assert_array_equal(sy_b, sy_0)
    sym_set = set(zip(sx_0.tolist(), sy_0.tolist(), strict=True))
    assert (0, 1) in sym_set and (1, 0) in sym_set
    assert (8, 8) not in sym_set and (8, 9) not in sym_set and (9, 8) not in sym_set
    for u, v in sym_set:
        assert (v, u) in sym_set


def test_residual_mass_conservation_prevents_truncation_inflation_and_k30_false_withholds():
    """Fix B2: Law-of-Total-Probability residual mass conservation prevents dropped active states from inflating
    withheld genotypes (~0.898) to 1.000 on unlinked & linked samples, while preserving clean K = 30 calls."""
    # --- Part A: Unlinked 9-pair truncation regression (8 hom-0/0 pairs = 0.898 + 1 dropped het-0/1 pair = 0.102) ---
    S = 11
    B_n, spb = 3, 4
    L = B_n * spb
    site_bin = np.repeat(np.arange(B_n, dtype=np.int64), spb)
    site_pos = (np.arange(L, dtype=np.int64) + 1) * 10_000
    # Labels 0..9 carry allele 0; label 10 carries allele 1 -> pair (0, 10) is het 0/1, pairs (0, 1..8) are hom 0/0!
    alleles = np.zeros((S, L), dtype=np.int8)
    alleles[10, :] = 1
    flat_gl = np.full((L, 3), 1.0 / 3.0, dtype=np.float32)

    E = np.full((1, S, S, B_n), -40.0, dtype=np.float64)
    # Bin 0 & 2: confident (0, 9) so all 9 bin-1 pairs {(0, 1..8), (0, 10)} share identical transition distance
    # while TV jump = 1.0 > 0.05 triggers the switch zone across bin 1.
    E[0, 0, 9, 0] = E[0, 9, 0, 0] = 0.0
    E[0, 0, 9, 2] = E[0, 9, 0, 2] = 0.0
    # Bin 1: 8 off-diagonal 0/0 pairs (16 states filling SWITCH_ZONE_MAX_STATES) + 9th pair (0, 10) (0/1, ~10.2% mass)
    for k in range(1, 9):
        E[0, 0, k, 1] = E[0, k, 0, 1] = -0.02 * (k - 1)
    E[0, 0, 10, 1] = E[0, 10, 0, 1] = -0.22  # slightly lower than rank-8 pair -> dropped by SWITCH_ZONE_MAX_STATES=16!

    rates = PhaseRates(np.full(B_n - 1, 0.05), np.full(B_n - 1, 0.01), np.full(B_n - 1, 1e-4), np.full(B_n - 1, 0.3))
    model = fb.label_model(E, [[-1, -1]], rates)
    model.X[0, 0] = 0
    model.X[0, 1] = [9, 1, 9]
    tables = release_tables(model, 0)
    alpha, beta = rkernels.chain_messages(
        tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition
    )
    post_bin = rkernels.posterior_bins(alpha, beta)
    gposts = label_pair_posterior(post_bin, tables.labels0, tables.labels1, S)
    # Confirm bin 1 truly has ~10% mass on (0, 10)/(10, 0) and is withheld at bin level!
    het_bin1 = float(gposts[1, 0, 10] + gposts[1, 10, 0])
    assert 0.05 < het_bin1 < 0.20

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
    # Exact probability conservation at every site in the zone.
    assert_allclose(z_gp.sum(axis=(1, 2)), np.ones(s_hi - s_lo), rtol=1e-9, atol=1e-10)
    # Bin 1 sites MUST retain omitted (0, 10)/(10, 0) mass and remain withheld (-1/-1), NOT falsely called 0/0!
    bin1_slice = slice(spb - s_lo, 2 * spb - s_lo)
    assert_allclose(z_gp[bin1_slice, 0, 10] + z_gp[bin1_slice, 10, 0], het_bin1, rtol=1e-9, atol=1e-10)
    rel_u, _ = release_sample_with_refine(model, 0, ctx, refine=refine)
    assert np.all(rel_u.calls[spb : 2 * spb] == -1)

    # 0/1-swap equivariance of unlinked residual conservation
    alleles_sw = (1 - alleles).astype(np.int8)
    ctx_sw = replace(fb.release_context(site_bin, alleles_sw, flat_gl, epsilon=1e-4), release_epsilon=1e-4)
    rel_u_sw, _ = release_sample_with_refine(model, 0, ctx_sw, refine=refine)
    exp_calls_sw = np.where(rel_u.calls >= 0, 1 - rel_u.calls, -1).astype(np.int8)
    assert_array_equal(rel_u_sw.calls, exp_calls_sw)

    # --- Part B: Linked 17-state truncation regression (16 active states + 1 dropped 0/1 state) ---
    S_l = 18
    par_l = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    E_l = np.full((2, S_l, S_l, B_n), -40.0, dtype=np.float64)
    E_l[0, 0, 1, :] = E_l[0, 1, 0, :] = 0.0
    # Child copies parent hom 0 (label 0) on bin 0 and hom 1 (label 1) on bin 2 with free label 17 so all 17 bin-1
    # states (0, 0..16) share identical transition distance on slot 1: labels 0..15 (allele 0) + 16 (allele 1).
    E_l[1, 0, 17, 0] = E_l[1, 17, 0, 0] = 0.0
    E_l[1, 1, 17, 2] = E_l[1, 17, 1, 2] = 0.0
    for k in range(16):
        E_l[1, 0, k, 1] = E_l[1, k, 0, 1] = -0.02 * k
    E_l[1, 0, 16, 1] = E_l[1, 16, 0, 1] = -0.35  # 17th state (het 0/1) -> dropped by SWITCH_ZONE_MAX_STATES=16!

    alleles_l = np.zeros((S_l, L), dtype=np.int8)
    alleles_l[16, :] = 1
    cfg_l = PhaseParameters(failure_rate=1e-6, failure_length=0.05)
    rates_l = PhaseRates(np.full(B_n - 1, 0.05), np.full(B_n - 1, 0.05), np.full(B_n - 1, 1e-8), np.full(B_n - 1, 0.3))
    model_l = fb.label_model(E_l, par_l, rates_l, config=cfg_l)
    model_l.X[0, 0], model_l.X[0, 1] = 0, 1
    model_l.V[1, 0] = [0, 0, 1]
    model_l.X[1, 0], model_l.X[1, 1] = [0, 0, 1], [17, 0, 17]
    tables_l = release_tables(model_l, 1)
    alpha_l, beta_l = rkernels.chain_messages(
        tables_l.emissions, tables_l.transition0, tables_l.transition1, tables_l.gauge_transition
    )
    post_bin_l = rkernels.posterior_bins(alpha_l, beta_l)
    gposts_l = label_pair_posterior(post_bin_l, tables_l.labels0, tables_l.labels1, S_l)
    het_l_bin1 = float(gposts_l[1, 0, 16])
    assert 0.02 < het_l_bin1 < 0.25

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
    assert_allclose(z_gp_l[spb - sl0 : 2 * spb - sl0, 0, 16], het_l_bin1, rtol=1e-9, atol=1e-10)
    rel_l, _ = release_sample_with_refine(model_l, 1, ctx_l, refine=refine)
    assert np.all(rel_l.calls[spb : 2 * spb] == -1)

    alleles_l_sw = (1 - alleles_l).astype(np.int8)
    ctx_l_sw = replace(
        fb.release_context(site_bin, alleles_l_sw, flat_gl, config=cfg_l, epsilon=1e-4), release_epsilon=1e-4
    )
    rel_l_sw, _ = release_sample_with_refine(model_l, 1, ctx_l_sw, refine=refine)
    assert_array_equal(rel_l_sw.calls, np.where(rel_l.calls >= 0, 1 - rel_l.calls, -1).astype(np.int8))

    # --- Part C: K = 30 (S = 31) tail-state check (20 x 5e-5 dropped by SWITCH_ZONE_ACTIVE_MASS=1e-4) ---
    # 5-bin chromosome: bins 0..2 carry (0, 1) [hom 0/0], bins 3..4 carry (0, 2) [het 0/1].
    # The switch at edge 2->3 triggers a zone covering bins 1..4 (bin 0 is an external (0, 1) anchor; bin 2's
    # strong 0/0 GLs and bin 3's strong 0/1 GLs localize the crossover to edge 2->3 so site_fb keeps bin 1 on (0, 1)).
    # On bin 1 (flat GLs), 20 tail pairs (0, 10..29) each carry ~5e-5 (< SWITCH_ZONE_ACTIVE_MASS=1e-4 -> om_sum ~1e-3).
    S30, B30, spb30 = 31, 5, 4
    L30 = B30 * spb30
    site_bin30 = np.repeat(np.arange(B30, dtype=np.int64), spb30)
    site_pos30 = (np.arange(L30, dtype=np.int64) + 1) * 10_000
    E30 = np.full((1, S30, S30, B30), -40.0, dtype=np.float64)
    E30[0, 0, 1, :3] = E30[0, 1, 0, :3] = 0.0
    E30[0, 0, 2, 3:] = E30[0, 2, 0, 3:] = 0.0
    # Compensate the double-switch transition penalty on bin 1 so each tail pair (0, 10..29) has posterior ~5e-5.
    r30 = 0.02
    stay_p30 = 1.0 - r30 * (1.0 - 1.0 / S30)
    move_p30 = r30 / S30
    tail_em30 = np.log(5e-5) + 2.0 * np.log(stay_p30 / move_p30)
    for k in range(10, 30):
        E30[0, 0, k, 1] = E30[0, k, 0, 1] = tail_em30
    rates30 = PhaseRates(
        np.full(B30 - 1, r30), np.full(B30 - 1, 0.01), np.full(B30 - 1, 1e-4), np.full(B30 - 1, 0.3)
    )
    model30 = fb.label_model(E30, [[-1, -1]], rates30)
    model30.X[0, 0] = 0
    model30.X[0, 1] = [1, 1, 1, 2, 2]
    t30 = release_tables(model30, 0)
    a30, b30 = rkernels.chain_messages(t30.emissions, t30.transition0, t30.transition1, t30.gauge_transition)
    gp30 = label_pair_posterior(rkernels.posterior_bins(a30, b30), t30.labels0, t30.labels1, S30)
    tail_masses = np.array([float(gp30[1, 0, k] + gp30[1, k, 0]) for k in range(10, 30)])
    assert np.all(tail_masses < 1e-4)  # every tail pair dropped by SWITCH_ZONE_ACTIVE_MASS=1e-4
    assert 0.0008 < float(tail_masses.sum()) < 0.0012  # total omitted mass ~1e-3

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
    gl30[:spb30] = np.array([1.0, 1e-5, 1e-6], dtype=np.float32)           # bin 0: hom 0/0
    gl30[2 * spb30 : 3 * spb30] = np.array([1.0, 1e-5, 1e-6], dtype=np.float32)  # bin 2: hom 0/0
    gl30[3 * spb30 :] = np.array([1e-5, 1.0, 1e-5], dtype=np.float32)       # bins 3..4: het 0/1
    # Same-allele tail: labels 0, 1, and tail labels 10..29 carry allele 0 -> P(0/0) ~ 0.99975 >= 0.999 (CALL!).
    alleles_same = np.zeros((S30, L30), dtype=np.int8)
    alleles_same[2:10, :] = 1
    # Opposite-allele tail: tail labels 10..29 carry allele 1 -> omitted mass (~1e-3) is on 0/1 -> P(0/0) ~ 0.99875 < 0.999 (WITHHELD!).
    alleles_opp = alleles_same.copy()
    alleles_opp[10:30, :] = 1
    # Set eps = 5e-4 (so pure abstention (1 - 1e-3) would falsely drop 0.99975 to 0.99875 < 0.999!).
    ctx_same = replace(fb.release_context(site_bin30, alleles_same, gl30, epsilon=5e-4), release_epsilon=5e-4)
    ctx_opp = replace(fb.release_context(site_bin30, alleles_opp, gl30, epsilon=5e-4), release_epsilon=5e-4)
    rel_same, _ = release_sample_with_refine(model30, 0, ctx_same, refine=refine30)
    rel_opp, _ = release_sample_with_refine(model30, 0, ctx_opp, refine=refine30)
    # Bin 1 (flat GLs) with same-allele tail releases 0/0 (zero false withholds); opposite-allele tail stays withheld (-1/-1)!
    assert_array_equal(rel_same.calls[spb30 : 2 * spb30], np.zeros((spb30, 2), dtype=np.int8))
    assert np.all(rel_opp.calls[spb30 : 2 * spb30] == -1)


def test_linked_noncopy_transition_law_stochasticity_consistency_and_mirror_symmetry():
    """Fix B3: linked site-zone transitions are strictly row-stochastic, match bin-level LabelModel across wide
    100-bin flat-emission zones (no 36.6% non-copy leak), and satisfy exact chromosome-mirror symmetry."""
    from haplotype_reconstruction.science.phase import kernels as phase_kernels

    # 1. Row stochasticity (< 1e-13) and exact parity with kernels.slot_log_transition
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
            lr_free = mmove - float(np.log(max(1.0, float(S - 1))))
            z = max(float(-np.expm1(-(lam + mu) * d_edge)), 1e-12)
            alpha_e = share * z
            beta_e = min((1.0 - share) * z, float(np.nextafter(1.0, 0.0)))
            ain = float(np.log(alpha_e))
            astay = float(np.log1p(-alpha_e))
            bout = float(np.log(beta_e))
            bstay = float(np.log1p(-beta_e))

            # Linked slot (kind = 1): S + 2 states
            n_st = S + 2
            mat = np.empty((n_st, n_st), dtype=np.float64)
            lstay_ref = np.ascontiguousarray(np.log1p(-r_edge * (1.0 - dest))[None, :], dtype=np.float64)
            lmove_ref = np.ascontiguousarray(np.log(r_edge * dest)[None, :], dtype=np.float64)
            for s in range(n_st):
                for t in range(n_st):
                    val = float(
                        _linked_slot_log_trans(1, s, t, r_edge, mstay, mmove, lr_free, ain, astay, bout, bstay, ldest)
                    )
                    ref = float(
                        phase_kernels.slot_log_transition(
                            1, s, t, 1, lstay_ref, lmove_ref,
                            np.array([mstay]), np.array([mmove]), np.array([ain]), np.array([astay]), np.array([bout]),
                            ldest,
                        )
                    )
                    assert abs(val - ref) < 1e-13
                    mat[s, t] = np.exp(val)
            # Algebraic row-sum identity over S + 2 = 8 positive terms: 1e-13 is ~450x above float64 ULP.
            assert np.max(np.abs(mat.sum(axis=1) - 1.0)) < 1e-13

            # Unlinked slot (kind = 0): S states
            mat0 = np.empty((S, S), dtype=np.float64)
            for s in range(S):
                for t in range(S):
                    mat0[s, t] = np.exp(
                        float(
                            _linked_slot_log_trans(
                                0, s, t, r_edge, mstay, mmove, lr_free, ain, astay, bout, bstay, ldest
                            )
                        )
                    )
            assert np.max(np.abs(mat0.sum(axis=1) - 1.0)) < 1e-13

    # 2. 100-bin flat-emission linked zone with active non-copy states: matches bin_post with ZERO 36.6% leak!
    B_wide, S_w = 102, 6
    d_step = 0.007  # 100 bins x 0.7 cM = 0.70 M (matching Child 24's wide H14 zone!)
    r_step = float(0.5 * (-np.expm1(-2.0 * d_step)))
    z_step = float(-np.expm1(-(lam + mu) * d_step))
    par_w = np.array([[-1, -1], [-1, -1], [0, 1]], dtype=np.int64)
    E_w = np.full((3, S_w, S_w, B_wide), -30.0, dtype=np.float64)
    E_w[0, 0, 1, :] = E_w[0, 1, 0, :] = 0.0
    E_w[1, 2, 3, :] = E_w[1, 3, 2, :] = 0.0
    # Child 2 confidently copies (0, 0) at outer anchor bins 0 and 101; interior bins 1..100 have flat emissions!
    E_w[2, 0, 2, 0] = E_w[2, 2, 0, 0] = 0.0
    E_w[2, :, :, 1 : B_wide - 1] = 0.0
    E_w[2, 0, 2, B_wide - 1] = E_w[2, 2, 0, B_wide - 1] = 0.0
    rates_w = PhaseRates(
        np.full(B_wide - 1, r_step),
        np.full(B_wide - 1, r_step),
        np.full(B_wide - 1, share * z_step),
        np.full(B_wide - 1, (1.0 - share) * z_step),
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

    # 2a. Full (S_w + 2)^2 state set matches exact bin-level posterior across all 100 bins to float64 precision!
    n_st_w = S_w + 2
    ps0_all = np.repeat(np.arange(n_st_w, dtype=np.int64), n_st_w)
    ps1_all = np.tile(np.arange(n_st_w, dtype=np.int64), n_st_w)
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
    linked_tr = (1, 1, fail_rate, fail_len, ldest_w)
    r_site_w = np.full(B_wide - 3, r_step, dtype=np.float64)
    d_site_w = np.full(B_wide - 3, d_step, dtype=np.float64)
    sectors_all = _zone_sector_boundaries(
        1, B_wide - 2, 1, B_wide - 1, B_wide, B_wide, ps0_all, ps1_all, alpha_w, beta_w,
        tables_w.emissions, tables_w.gauge_transition, None, None, 2, 2, S_w, refine_w,
        linked_transition=linked_tr,
    )
    post_all = _run_zone_fb(
        np.zeros((B_wide - 2, len(ps0_all)), dtype=np.float64), ps0_all, ps1_all, sectors_all,
        np.log(r_site_w), np.log1p(-r_site_w), 2, 2,
        linked_transition=linked_tr, r_site=r_site_w, d_site=d_site_w,
    )
    # Exact semigroup parity with bin-level LabelModel across all 100 bins and 64 states (actual max diff ~6e-15).
    assert_allclose(post_all.reshape(B_wide - 2, n_st_w, n_st_w), post_bin_w[1 : B_wide - 1], rtol=1e-9, atol=1e-10)

    # 2b. Truncated 12-state active set (4 copy + 8 non-copy): non-copy mass stays at stationary ~1e-3 (NO 36.6% leak!)
    ps0_w = np.array([0, 0, 1, 1, 0, 0, 0, 0, 2, 3, 4, 5], dtype=np.int64)
    ps1_w = np.array([0, 1, 0, 1, 2, 3, 4, 5, 0, 0, 0, 0], dtype=np.int64)
    sectors_w = _zone_sector_boundaries(
        1, B_wide - 2, 1, B_wide - 1, B_wide, B_wide, ps0_w, ps1_w, alpha_w, beta_w,
        tables_w.emissions, tables_w.gauge_transition, None, None, 2, 2, S_w, refine_w,
        linked_transition=linked_tr,
    )
    post_linked = _run_zone_fb(
        np.zeros((B_wide - 2, len(ps0_w)), dtype=np.float64), ps0_w, ps1_w, sectors_w,
        np.log(r_site_w), np.log1p(-r_site_w), 2, 2,
        linked_transition=linked_tr, r_site=r_site_w, d_site=d_site_w,
    )
    noncopy_mass = post_linked[:, 4:].sum(axis=1)
    assert float(noncopy_mass.max()) < 0.002
    assert_allclose(post_linked[:, :4], post_bin_w[1 : B_wide - 1, ps0_w[:4], ps1_w[:4]], rtol=0, atol=0.01)

    # 3. Exact chromosome-mirror symmetry for full-linked (1, 1) and half-linked (1, 0)
    rng_m = np.random.default_rng(5303)
    W_m = 7
    d_m = np.array([0.001, 0.005, 0.0, 0.012, 0.003, 0.008], dtype=np.float64)
    r_m = np.clip(0.5 * (-np.expm1(-2.0 * d_m)), 1e-12, 0.5)
    for k0, k1 in ((1, 1), (1, 0)):
        px_m = np.array([0, 1, 2, 3, 0, 1, 2], dtype=np.int64)
        py_m = np.array([0, 0, 0, 1, 2, 3, 2], dtype=np.int64) if k1 == 1 else np.array([0, 1, 2, 0, 1, 2, 3], dtype=np.int64)
        em_m = rng_m.normal(0.0, 1.0, size=(W_m, len(px_m)))
        ld_m = np.ascontiguousarray(np.log(dest_nonunif), dtype=np.float64)
        # Symmetric stationary prior on left & right boundaries via forward/backward steps from identical anchored boundary
        d_bnd_l, d_bnd_r = 0.004, 0.009
        r_bnd_l = float(0.5 * (-np.expm1(-2.0 * d_bnd_l)))
        r_bnd_r = float(0.5 * (-np.expm1(-2.0 * d_bnd_r)))
        # Stationary log-prior vector for exact detailed-balance boundary reversal
        stat_l = np.array([
            (np.log((1.0 - share) / 2.0) if s0 < 2 else np.log(share) + ld_m[s0 - 2])
            + (
                (np.log((1.0 - share) / 2.0) if s1 < 2 else np.log(share) + ld_m[s1 - 2])
                if k1 == 1 else -np.log(S)
            )
            for s0, s1 in zip(px_m.tolist(), py_m.tolist(), strict=True)
        ], dtype=np.float64)
        raw_l = rng_m.normal(0.0, 1.5, size=len(px_m))
        raw_r = rng_m.normal(0.0, 1.5, size=len(px_m))
        # Forward chromosome: left boundary has emission raw_l (with prior stat_l), right boundary has emission raw_r
        init_f = _boundary_step_log_linked(stat_l + raw_l, px_m, py_m, r_bnd_l, d_bnd_l, k0, k1, fail_rate, fail_len, ld_m, False)
        end_f = _boundary_step_log_linked(raw_r, px_m, py_m, r_bnd_r, d_bnd_r, k0, k1, fail_rate, fail_len, ld_m, True)
        post_f, _ = _site_zone_fb_em_linked(em_m, px_m, py_m, init_f, end_f, r_m, d_m, k0, k1, fail_rate, fail_len, ld_m)
        # Mirrored chromosome: swap left/right boundaries and reverse sites/edges
        init_r = _boundary_step_log_linked(stat_l + raw_r, px_m, py_m, r_bnd_r, d_bnd_r, k0, k1, fail_rate, fail_len, ld_m, False)
        end_r = _boundary_step_log_linked(raw_l, px_m, py_m, r_bnd_l, d_bnd_l, k0, k1, fail_rate, fail_len, ld_m, True)
        post_r, _ = _site_zone_fb_em_linked(
            np.ascontiguousarray(em_m[::-1]), px_m, py_m, init_r, end_r,
            np.ascontiguousarray(r_m[::-1]), np.ascontiguousarray(d_m[::-1]), k0, k1, fail_rate, fail_len, ld_m,
        )
        # Detailed balance makes forward and mirrored posteriors identical up to floating-point accumulation order.
        assert_allclose(post_r[::-1], post_f, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- 10. Numba kernel overload audit
def test_switch_refine_kernel_overloads_cover_all_compiled_signatures():
    """Every Numba kernel in science.phase.switch_refine compiles only declared overloads, including mixed readonly."""
    install_signature_guard()
    rng = np.random.default_rng(888)
    inputs, _ = fb.component(rng, K=3, bins=6, sites_per_bin=6, pedigree=((-1, -1), (-1, -1), (0, 1), (2, -1)), epsilon=0.02)
    cal_ref = _synthetic_cal_ref(rng, inputs)
    # Exercise mixed readonly/writable cal_ref arrays (MINOR-1 zero-copy read-only views -> single overload!).
    cal_ref.coefficients.setflags(write=False)
    # Keep offsets writable and markers readonly to explicitly test mixed flags!
    cal_ref.markers.setflags(write=False)
    ws = PhaseWorkspace(read_carry_bp=np.full(4, 120.0), calibration_reference=cal_ref)
    _ = phase_component(inputs, PhaseParameters(), ws)

    # Also invoke linked boundary & FB kernels directly so warm-cache runs still verify their declared overloads.
    px_d = np.array([0, 1, 2], dtype=np.int64)
    py_d = np.array([0, 0, 1], dtype=np.int64)
    ld_d = np.full(3, -np.log(3.0), dtype=np.float64)
    raw_d = np.zeros(3, dtype=np.float64)
    _boundary_step_log_linked(raw_d, px_d, py_d, 0.01, 0.01, 1, 1, 0.2, 0.0025, ld_d, False)
    _boundary_step_log_linked(raw_d, px_d, py_d, 0.01, 0.01, 1, 0, 0.2, 0.0025, ld_d, True)
    _site_zone_fb_em_linked(
        np.zeros((2, 3), dtype=np.float64), px_d, py_d, raw_d, raw_d,
        np.array([0.01], dtype=np.float64), np.array([0.01], dtype=np.float64), 1, 1, 0.2, 0.0025, ld_d,
    )

    for decl in declarations():
        if decl.module != "haplotype_reconstruction.science.phase.switch_refine":
            continue
        compiled = set(decl.dispatcher.signatures)
        declared = set(decl.overloads)
        undeclared = compiled - declared
        assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"
