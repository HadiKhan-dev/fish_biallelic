"""Family phase FR10 per-founder read-yield hook and Front 4A+4B composition tests (4.38).

Covers:
1. Exact own-term cancellation: ``own_terms`` with ``yield_ctx`` (full-length and across non-zero-offset
   windows) removes sample n's exact ordered-yield contribution from ``allele_evidence``, and QC-A
   ``corrected`` rows skip ordered-yield cleanly in both.
2. Combined Front 4A (AB_cap switch-zone HMM + B1 parent propagation + cal_ref) + Front 4B (FR10
   read-yield channel) across linked, framed, and gauge samples with active yield sites BOTH inside and
   outside switch zones:
   - Exact ``windowed=True == windowed=False`` invariance.
   - Exact ``cores=1 == cores=4`` thread-count invariance.
   - Exact multi-generation ``PhaseMemo`` resume invariance (including ``compute_parent_state_only``).
   - Strict ``0/1`` REF/ALT allele-swap equivariance (0 call/undetermined/break diffs).
   - QC-A ``corrected_rows`` sample preservation in ``release_sample_with_refine``.
3. End-to-end ``execute_contig`` sparse ``PairArray`` test (forbidding ``.materialise()``) verifying
   ``O(N * A_m)`` count gathering, defensive exclusion of ``site_error``, ``site_miss``, and
   ``MissedLikelihoods.override_sites``, and ``resident == windowed`` parity.
4. Transitive ``code_dependency_identity`` & ``stage_kernel_modules`` coverage for ``phase`` and strict
   ``compiled <= declared`` Numba overload compliance under ``install_signature_guard()``.

Continuous values compare at rtol=1e-9 / atol=1e-10 (AGENTS 2.6); discrete calls and untouched copies
compare exact.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods
from haplotype_reconstruction.contracts.observations import PairArray
from haplotype_reconstruction.contracts.phase import PhaseInputIdentities
from haplotype_reconstruction.contracts.refit import ComponentRefit, FounderRefit
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.kernels import bounded_team, install_signature_guard
from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.science.evidence.likelihoods import likelihoods_by_sample
from haplotype_reconstruction.science.evidence.read_model.fit import fixed_model
from haplotype_reconstruction.science.phase import release as release_mod
from haplotype_reconstruction.science.phase import release_kernels as rkernels
from haplotype_reconstruction.science.phase import switch_refine as sr_mod
from haplotype_reconstruction.science.phase.allele_evidence import (
    allele_evidence,
    allele_prior,
    flip_probabilities,
    own_terms,
)
from haplotype_reconstruction.science.phase.component import PhaseWorkspace, phase_component
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.phase.release import ReleaseInputs, release_sample_with_refine
from haplotype_reconstruction.science.shared import yield_loss as shared_yl
from haplotype_reconstruction.science.shared.cohort import CohortColumns, dosage_frequencies
from haplotype_reconstruction.science.shared.observation import MissedLikelihoods
from haplotype_reconstruction.science.shared.yield_loss import PhaseYieldContext, build_state_yield_table
from haplotype_reconstruction.stages.graph import stage_kernel_modules
from haplotype_reconstruction.stages.phase import records as phase_records
from haplotype_reconstruction.stages.phase.records import PhaseMemo
from haplotype_reconstruction.stages.phase.tasks import execute_contig
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.identity import code_dependency_identity
from tests.methods.phase import _fp_builders as fb
from tests.methods.phase.test_switch_refine import _swap_component_inputs, _synthetic_cal_ref

pytestmark = pytest.mark.method_unit("fp14", "fp16")

# AGENTS 2.6: well above last-bit rounding drift and well below any meaningful scientific scale.
RTOL, ATOL = 1e-9, 1e-10
# float32 reporting scores (~1e-7 machine epsilon): wider tolerance above float32 ULP drift.
SCORE_RTOL, SCORE_ATOL = 1e-6, 1e-6


def _make_pair_array(counts: np.ndarray, *, forbid_materialise: bool = False) -> PairArray:
    n_samples, n_sites, _ = counts.shape
    coded = CodedLikelihoods(
        sites=n_sites,
        widths=np.zeros(n_samples, dtype=np.uint8),
        rows=np.arange(n_samples, dtype=np.int64),
        offsets=np.zeros(n_samples + 1, dtype=np.int64),
        pairs=np.zeros((0, 2), dtype=np.int32),
        values=np.zeros((0, 3), dtype=np.float64),
        codes8=np.zeros((0, n_sites), dtype=np.uint8),
        codes16=np.zeros((0, n_sites), dtype=np.uint16),
        codes32=np.zeros((0, n_sites), dtype=np.uint32),
        dense=np.zeros((n_samples, n_sites, 3), dtype=np.float64),
    )
    if forbid_materialise:
        class _NoMatPairArray(PairArray):
            def materialise(self):
                raise AssertionError("PairArray.materialise() must never be called by family_phase")

        return _NoMatPairArray(source=coded, dense=np.ascontiguousarray(counts, dtype=np.int32), kind="counts")
    return PairArray(source=coded, dense=np.ascontiguousarray(counts, dtype=np.int32), kind="counts")


def _build_4a_4b_fixture(seed: int = 808):
    """Multi-generation component (2 founders/parents, 2 F1 children, 1 F2 grandchild, 1 gauge sample)
    with a true crossover switch zone (Front 4A) AND a depressed founder 0 spanning BOTH switch-zone and
    interior sites (Front 4B), with counts/GLs generated from the exact ordered-yield read model."""
    rng = np.random.default_rng(seed)
    K, B, spb = 4, 8, 8
    L = B * spb
    # 0, 1: unlinked parents (framed by children); 2, 3: F1 children; 4: F2 grandchild; 5: gauge sample (unlinked, no children)
    pedigree = [(-1, -1), (-1, -1), (0, 1), (0, 1), (2, 3), (-1, -1)]
    N = len(pedigree)

    truth = np.zeros((N, 2, B), dtype=np.int64)
    truth[0, 0, :] = 0
    truth[0, 1, :] = 1
    truth[1, 0, :] = 2
    truth[1, 1, :] = 3
    # Child 2 has a clear crossover at bin 4 on track 0 (from founder 0 -> founder 1) -> triggers Front 4A switch zone!
    truth[2, 0, :4] = 0
    truth[2, 0, 4:] = 1
    truth[2, 1, :] = 2
    # Child 3 carries (0, 3) across bins -> strong depressed-founder carrier in interior & switch zone
    truth[3, 0, :] = 0
    truth[3, 1, :] = 3
    # Grandchild 4 copies child 2 on track 0 and child 3 on track 1 with a crossover at bin 5
    truth[4, 0, :4] = 0
    truth[4, 0, 4:] = 1
    truth[4, 1, :5] = 0
    truth[4, 1, 5:] = 3
    # Gauge sample 5 carries (0, 2) with a crossover at bin 4
    truth[5, 0, :4] = 0
    truth[5, 0, 4:] = 1
    truth[5, 1, :] = 2

    inputs, _ = fb.component(
        rng, K=K, bins=B, sites_per_bin=spb, pedigree=pedigree, truth=truth, epsilon=0.01, morgans_per_bin=0.02
    )
    panel = inputs.refit.inference
    site_bin = np.repeat(np.arange(B, dtype=np.int64), spb)

    # Depressed founder 0 (rho = 0.04) across interior sites (bins 1-2) AND right through switch zone (bins 3-5)!
    active_panel_cols = np.array([10, 11, 12, 18, 28, 30, 32, 34, 36, 42, 44], dtype=np.int64)
    yield_rho = np.ones((K, len(active_panel_cols)), dtype=np.float64)
    yield_rho[0, :] = 0.04
    yield_rho[1, [2, 6]] = 0.45  # also exercise >=2 distinct non-unit yields in switch zone!

    # Generate realistic read counts under the true ordered yields so raw GLs look hom-partner at depressed hets!
    err = np.full(N, 0.006, dtype=np.float64)
    bal = np.full(N, 0.48, dtype=np.float64)
    het = err + (1.0 - 2.0 * err) * bal
    inv = 0.03
    rho_full = np.ones((K, L), dtype=np.float64)
    rho_full[:, active_panel_cols] = yield_rho

    a0 = panel[truth[:, 0, site_bin], np.arange(L)[None, :]]
    a1 = panel[truth[:, 1, site_bin], np.arange(L)[None, :]]
    r0 = rho_full[truth[:, 0, site_bin], np.arange(L)[None, :]]
    r1 = rho_full[truth[:, 1, site_bin], np.arange(L)[None, :]]
    dp = rng.poisson(14.0 * 0.5 * (r0 + r1)).astype(np.int32)
    # Ensure non-zero depth on active sites for sharp posteriors
    dp[:, active_panel_cols] = np.maximum(dp[:, active_panel_cols], 8)
    w_alt = np.where(
        a0 == a1,
        a0.astype(np.float64),
        np.where(
            a0 == 1,
            (r0 * bal[:, None]) / np.maximum(1e-30, r0 * bal[:, None] + r1 * (1.0 - bal[:, None])),
            (r1 * bal[:, None]) / np.maximum(1e-30, r1 * bal[:, None] + r0 * (1.0 - bal[:, None])),
        ),
    )
    p_alt = w_alt * (1.0 - 2.0 * err[:, None]) + err[:, None]
    alt = rng.binomial(dp, np.clip(p_alt, 0.0, 1.0)).astype(np.int32)
    ref = (dp - alt).astype(np.int32)
    counts = np.ascontiguousarray(np.stack([ref, alt], axis=-1), dtype=np.int32)
    gl = likelihoods_by_sample(counts, err, het, inv, 64).astype(np.float32)
    obs_flags = (counts.sum(axis=2) > 0)

    # Set non-zero allele_misread on painting and consistent counts-derived GLs on observations
    obs = replace(inputs.observations, likelihoods=gl, observed=obs_flags)
    paint = replace(inputs.painting, allele_misread=0.002)
    inputs = replace(inputs, observations=obs, painting=paint)

    return dict(
        inputs=inputs,
        truth=truth,
        counts=counts,
        active_panel_cols=active_panel_cols,
        yield_rho=yield_rho,
        err=err,
        het=het,
        inv=inv,
    )


@pytest.mark.parametrize("correction", [1e-8, 0.35, 1.0])
def test_own_terms_exact_cancellation_with_allele_evidence(correction):
    """own_terms with yield_ctx (full & non-zero-offset windows) cancels sample n's exact contribution
    in allele_evidence, including partial and complete QC-A replacement."""
    rng = np.random.default_rng(711)
    N, S, B, m = 8, 5, 2, 14
    state_classes = ((0,), (1,), (2,), (3,))
    panel_cols = np.arange(m, dtype=np.int64)
    yield_sites = np.array([2, 6, 9, 12], dtype=np.int64)
    yield_rho = np.array([
        [0.05, 0.10, 0.08, 0.20],
        [1.00, 0.45, 1.00, 1.00],
        [1.00, 1.00, 1.00, 0.50],
        [1.00, 1.00, 1.00, 1.00],
    ], dtype=np.float64)
    table = build_state_yield_table(yield_sites, yield_rho, panel_cols, state_classes, S)
    assert table is not None

    X = rng.integers(0, 4, size=(N, 2, B), dtype=np.int64)
    n_ord = 2
    n_corr = 4
    X[n_ord, 0, :] = 0
    X[n_ord, 1, :] = 1
    X[n_corr, 0, :] = 0
    X[n_corr, 1, :] = 2
    site_bin = np.array([0] * 7 + [1] * 7, dtype=np.int64)
    alleles = rng.integers(0, 2, size=(S, m), dtype=np.int8)
    alleles[4, :] = -1
    counts = rng.integers(2, 16, size=(N, m, 2), dtype=np.int32)
    err = rng.uniform(0.004, 0.02, size=N)
    het = err + (1.0 - 2.0 * err) * rng.uniform(0.43, 0.55, size=N)
    inv = 0.04
    eps = 0.01
    d_mis = 0.002
    gl = likelihoods_by_sample(counts, err, het, inv, 64).astype(np.float32)
    # Corrupt GLs of corrected sample n_corr to distinguish QC-A GLs from raw counts!
    gl[n_corr] = np.array([0.05, 0.15, 0.80], dtype=np.float32)
    laws3 = rng.dirichlet(np.ones(3), size=(N, m))
    laws2 = np.ascontiguousarray(laws3[..., [0, 2]])
    excluded = np.zeros(N, dtype=np.bool_)
    excluded[0] = True
    corrected = np.zeros(N)
    corrected[n_corr] = correction

    yctx = PhaseYieldContext(
        table=table,
        counts_active=np.ascontiguousarray(counts[:, table.active_cols], dtype=np.int32),
        error=err,
        het=het,
        inverse=inv,
        corrected=corrected,
    )
    cohort = CohortColumns(laws2, np.arange(m, dtype=np.int64))
    weights = np.linspace(0.15, 1.0, N)
    E_full = allele_evidence(X, site_bin, alleles, gl, excluded, eps, cohort, allele_misread=d_mis, yield_ctx=yctx, founder_weights=weights)
    logit_prior = allele_prior(int((alleles == 1).sum()), int((alleles >= 0).sum()))

    for n_check in (n_ord, n_corr):
        excl_wo = excluded.copy()
        excl_wo[n_check] = True
        E_wo = allele_evidence(X, site_bin, alleles, gl, excl_wo, eps, cohort, allele_misread=d_mis, yield_ctx=yctx, founder_weights=weights)
        flips_wo = flip_probabilities(E_wo, alleles, logit_prior)

        labels_n = np.stack([X[n_check, 0, site_bin], X[n_check, 1, site_bin]], axis=0)
        cohort_n = dosage_frequencies(laws2[n_check])

        # Full-length own_terms
        st_full, fl_full = own_terms(
            labels_n, alleles, gl[n_check], eps, False, E_full, logit_prior, cohort_n, d_mis,
            yield_ctx=yctx, sample=n_check, founder_weight=weights[n_check], site_slot=table.site_slot,
        )
        # Windowed own_terms across non-zero-offset slices [0, 5), [5, 10), [10, 14)
        st_win = np.empty_like(st_full)
        fl_win = np.empty_like(fl_full)
        for lo, hi in ((0, 5), (5, 10), (10, m)):
            st_win[:, lo:hi], fl_win[:, lo:hi] = own_terms(
                labels_n[:, lo:hi], alleles[:, lo:hi], gl[n_check, lo:hi], eps, False,
                E_full[:, lo:hi], logit_prior, cohort_n[lo:hi], d_mis,
                yield_ctx=yctx, sample=n_check, founder_weight=weights[n_check], site_slot=table.site_slot[lo:hi],
            )
        assert_array_equal(st_win, st_full)
        assert_allclose(fl_win, fl_full, rtol=RTOL, atol=ATOL)
        # Exact cancellation: removing sample n_check via own_terms reproduces flips from E_without_n!
        for t in range(2):
            valid = st_full[t] >= 0
            expected_fl = flips_wo[st_full[t, valid], np.flatnonzero(valid)]
            assert_allclose(fl_full[t, valid], expected_fl, rtol=RTOL, atol=ATOL)


def test_combined_4a_switch_zone_and_4b_yield_swap_windowed_cores_and_memo(tmp_path, monkeypatch):
    """Combined Front 4A + 4B with yield-active sites inside and outside switch zones: verifies active
    effect inside actual switch zones straddling a RELEASE_WINDOW boundary, corrected_rows preservation,
    excluded-sample release patching, windowed==resident, cores=1==cores=4, PhaseMemo resume, and
    strict 0/1 REF/ALT swap equivariance."""
    fix = _build_4a_4b_fixture(808)
    inputs = fix["inputs"]
    counts = fix["counts"]
    active_cols = fix["active_panel_cols"]
    yield_rho = fix["yield_rho"]
    err, het, inv = fix["err"], fix["het"], fix["inv"]
    N = len(inputs.observations.sample_ids)
    params = PhaseParameters()
    cal_ref = _synthetic_cal_ref(np.random.default_rng(809), inputs, interior_eps=0.002, switch_eps=0.15)
    corrected_rows = (3,)
    corrected_mask = np.zeros(N, dtype=np.bool_)
    corrected_mask[list(corrected_rows)] = True

    def make_prepare_yield(cnt_arr, het_arr):
        def _prep(component, observations, indices, panel_columns):
            states = inputs.painting.states
            table = build_state_yield_table(active_cols, yield_rho, panel_columns, states.classes, states.n_states)
            assert table is not None
            abs_active = observations.absolute_site_indices[indices[table.active_cols]]
            return PhaseYieldContext(
                table=table,
                counts_active=np.ascontiguousarray(cnt_arr[:, abs_active], dtype=np.int32),
                error=err,
                het=het_arr,
                inverse=inv,
                corrected=corrected_mask,
            )

        return _prep

    # Spy on switch-zone intervals emitted by refine_sample_posteriors to prove switch zones genuinely
    # cover yield-active sites and straddle the RELEASE_WINDOW=16 boundary at site 32!
    captured_zones: dict[int, list[tuple[int, int]]] = {}
    orig_refine = release_mod.refine_sample_posteriors

    def _spy_refine(*args, **kwargs):
        sample_idx = int(args[1])
        prop_bin, zones, parent_state = orig_refine(*args, **kwargs)
        if zones:
            captured_zones.setdefault(sample_idx, []).extend((int(lo), int(hi)) for lo, hi, _ in zones)
        return prop_bin, zones, parent_state

    monkeypatch.setattr(release_mod, "refine_sample_posteriors", _spy_refine)

    ws_base = PhaseWorkspace(windowed=False, scores=True, corrected_rows=corrected_rows, calibration_reference=cal_ref)
    ws_4b = PhaseWorkspace(
        windowed=False, scores=True, corrected_rows=corrected_rows, calibration_reference=cal_ref,
        prepare_yield=make_prepare_yield(counts, het),
    )
    st_base = phase_component(inputs, params, ws_base)
    captured_zones.clear()
    st_4b = phase_component(inputs, params, ws_4b)

    # 1. Confirm FR10 actually modifies posteriors/scores on active sites INSIDE child 2's switch zones
    #    (and confirm child 2's switch zone straddles site 32!), while leaving inactive sites bit-identical in E!
    act_mask = np.zeros(len(st_4b.result.site_indices), dtype=np.bool_)
    act_mask[active_cols] = True
    assert_array_equal(
        st_4b.result.uncertainty[0].evidence[:, ~act_mask],
        st_base.result.uncertainty[0].evidence[:, ~act_mask],
    )
    assert not np.allclose(
        st_4b.result.uncertainty[0].evidence[:, act_mask],
        st_base.result.uncertainty[0].evidence[:, act_mask],
    )
    child2_zones = captured_zones.get(2, [])
    assert child2_zones, "expected child 2 crossover to trigger Front 4A switch-zone refinement"
    assert any(lo < 32 < hi for lo, hi in child2_zones), f"expected child 2 zone to straddle site 32, got {child2_zones}"
    in_zone_active = np.array(
        [int(s) for s in active_cols if any(lo <= int(s) < hi for lo, hi in child2_zones)], dtype=np.int64
    )
    assert len(in_zone_active) >= 2
    sc_base_2 = st_base.result.releases[0][2].scores
    sc_4b_2 = st_4b.result.releases[0][2].scores
    assert sc_base_2 is not None and sc_4b_2 is not None
    assert not np.allclose(sc_4b_2[:, in_zone_active], sc_base_2[:, in_zone_active])

    # 2. QC-A corrected sample preservation AND excluded-but-uncorrected sample release patching
    m_all = len(st_4b.result.site_indices)
    table_full = build_state_yield_table(
        active_cols, yield_rho, np.arange(m_all, dtype=np.int64),
        inputs.painting.states.classes, inputs.painting.states.n_states,
    )
    assert table_full is not None
    yctx_full = PhaseYieldContext(
        table=table_full,
        counts_active=np.ascontiguousarray(counts[:, active_cols], dtype=np.int32),
        error=err, het=het, inverse=inv, corrected=corrected_mask,
    )
    model0 = fb.label_model(st_4b.emissions, st_4b.parents, st_4b.rates, params)
    model0.solve()
    n_c = 3
    coh_3 = dosage_frequencies(inputs.observations.loo_frequencies[n_c])
    ctx_c_off = ReleaseInputs(
        params, st_4b.result.site_bins, st_4b.result.site_alleles, inputs.observations.likelihoods[n_c],
        coh_3, st_4b.break_bins[n_c], st_4b.tie_cuts[n_c],
        st_4b.result.uncertainty[0].evidence, st_4b.result.uncertainty[0].flips,
        st_4b.result.uncertainty[0].logit_prior, inputs.painting.robustness_epsilon, False,
        windowed=False, scores=True, allele_misread=inputs.painting.allele_misread, yield_ctx=None,
    )
    ctx_c_on = replace(ctx_c_off, yield_ctx=yctx_full)
    rel_c_off, _ = release_sample_with_refine(model0, n_c, ctx_c_off)
    rel_c_on, _ = release_sample_with_refine(model0, n_c, ctx_c_on)
    # Exact bit identity by construction: corrected[3] is True so yield hook is completely bypassed.
    assert_array_equal(rel_c_on.calls, rel_c_off.calls)
    assert_array_equal(rel_c_on.undetermined, rel_c_off.undetermined)
    assert_array_equal(rel_c_on.scores, rel_c_off.scores)

    # Founder-excluded (excluded=True) but non-corrected sample 2: omitted from allele_evidence / own_terms,
    # yet STILL receives patch_site_posteriors_yield during release!
    n_ex = 2
    excl_2 = np.zeros(N, dtype=np.bool_)
    excl_2[n_ex] = True
    coh_all = CohortColumns(inputs.observations.loo_frequencies, np.arange(m_all, dtype=np.int64))
    E_ex = allele_evidence(
        model0.X, st_4b.result.site_bins, st_4b.result.site_alleles, inputs.observations.likelihoods,
        excl_2, inputs.painting.robustness_epsilon, coh_all, allele_misread=inputs.painting.allele_misread,
        yield_ctx=yctx_full,
    )
    fl_ex = flip_probabilities(E_ex, st_4b.result.site_alleles, st_4b.result.uncertainty[0].logit_prior)
    coh_2 = dosage_frequencies(inputs.observations.loo_frequencies[n_ex])
    st_own_ex, fl_own_ex = own_terms(
        np.stack([model0.X[n_ex, 0, st_4b.result.site_bins], model0.X[n_ex, 1, st_4b.result.site_bins]], axis=0),
        st_4b.result.site_alleles, inputs.observations.likelihoods[n_ex], inputs.painting.robustness_epsilon,
        True, E_ex, st_4b.result.uncertainty[0].logit_prior, coh_2, inputs.painting.allele_misread,
        yield_ctx=yctx_full, sample=n_ex, site_slot=table_full.site_slot,
    )
    assert np.all(st_own_ex == -1) and np.all(fl_own_ex == 0.0)
    ctx_ex_off = ReleaseInputs(
        params, st_4b.result.site_bins, st_4b.result.site_alleles, inputs.observations.likelihoods[n_ex],
        coh_2, st_4b.break_bins[n_ex], st_4b.tie_cuts[n_ex], E_ex, fl_ex,
        st_4b.result.uncertainty[0].logit_prior, inputs.painting.robustness_epsilon, True,
        windowed=False, scores=True, allele_misread=inputs.painting.allele_misread, yield_ctx=None,
    )
    ctx_ex_on = replace(ctx_ex_off, yield_ctx=yctx_full)
    rel_ex_off, _ = release_sample_with_refine(model0, n_ex, ctx_ex_off)
    rel_ex_on, _ = release_sample_with_refine(model0, n_ex, ctx_ex_on)
    assert not np.allclose(rel_ex_on.scores[:, active_cols], rel_ex_off.scores[:, active_cols])

    # 3. Exact windowed=True == windowed=False invariance with RELEASE_WINDOW=16 so child 2's switch zone
    #    actually straddles the left=32 window boundary across multi-window sample_flips & release_sites!
    monkeypatch.setattr(release_mod, "RELEASE_WINDOW", 16)
    ws_win = replace(ws_4b, windowed=True)
    st_win = phase_component(inputs, params, ws_win)
    for n in range(N):
        assert_array_equal(st_win.result.agreed[n].calls, st_4b.result.agreed[n].calls)
        assert_array_equal(st_win.result.agreed[n].undetermined, st_4b.result.agreed[n].undetermined)
        assert_array_equal(st_win.result.agreed[n].set_starts, st_4b.result.agreed[n].set_starts)
        assert_allclose(
            st_win.result.releases[0][n].scores, st_4b.result.releases[0][n].scores, rtol=SCORE_RTOL, atol=SCORE_ATOL
        )

    # 4. Exact cores=1 == cores=4 invariance (ThreadPoolExecutor + bounded_team)
    with bounded_team(1):
        st_1c = phase_component(inputs, params, ws_4b)
    with bounded_team(4), ThreadPoolExecutor(max_workers=4) as pool:
        ws_4c = replace(ws_4b, map_work=lambda fn, items: list(pool.map(fn, items)))
        st_4c = phase_component(inputs, params, ws_4c)
    for n in range(N):
        assert_array_equal(st_1c.result.agreed[n].calls, st_4c.result.agreed[n].calls)
        assert_array_equal(st_1c.result.agreed[n].undetermined, st_4c.result.agreed[n].undetermined)
        assert_array_equal(st_1c.result.agreed[n].set_starts, st_4c.result.agreed[n].set_starts)
        assert_allclose(
            st_1c.result.releases[0][n].scores, st_4c.result.releases[0][n].scores, rtol=SCORE_RTOL, atol=SCORE_ATOL
        )

    # 5. Multi-generation PhaseMemo resume invariance (interrupt after batch 0 of 2 samples, then resume!)
    exp_deriv = phase_records.derivation(
        inputs.contig, inputs.observations.sample_ids,
        PhaseInputIdentities(evidence="e", painting="p", refit="r", pedigree="ped", genetic_map="gm"),
        params,
    )
    ck = CheckpointFile(tmp_path / "memo.ckpt", kind="contig", name=inputs.contig)
    memo1 = PhaseMemo(ck, exp_deriv)
    memo1.batch = 2

    class _InterruptAfterFirstBatch:
        def __init__(self, inner):
            self._inner = inner
            self._saved_rel = 0

        def lookup(self, unit):
            return self._inner.lookup(unit)

        def save(self, unit, value):
            self._inner.save(unit, value)
            if unit[1] == "release":
                self._saved_rel += 1
                if self._saved_rel >= 1:
                    raise RuntimeError("simulated mid-release interruption")

        def __call__(self, unit, compute):
            return self._inner(unit, compute)

    ws_int = replace(ws_4b, memo=_InterruptAfterFirstBatch(memo1), release_batch=2)
    with pytest.raises(RuntimeError, match="simulated mid-release interruption"):
        phase_component(inputs, params, ws_int)
    # Resume with fresh PhaseMemo: batch 0 (parents 0, 1) loads from memo and runs compute_parent_state_only!
    memo2 = PhaseMemo(ck, exp_deriv)
    memo2.batch = 2
    st_resumed = phase_component(inputs, params, replace(ws_4b, memo=memo2, release_batch=2))
    assert memo2.reused >= 2  # solve + batch 0 reused
    for n in range(N):
        assert_array_equal(st_resumed.result.agreed[n].calls, st_4b.result.agreed[n].calls)
        assert_array_equal(st_resumed.result.agreed[n].undetermined, st_4b.result.agreed[n].undetermined)
        assert_array_equal(st_resumed.result.agreed[n].set_starts, st_4b.result.agreed[n].set_starts)

    # 6. Strict 0/1 REF/ALT allele-swap equivariance (0 diffs on linked, framed, and gauge samples!)
    inputs_sw = _swap_component_inputs(inputs)
    ws_sw = PhaseWorkspace(
        windowed=False, scores=True, corrected_rows=corrected_rows, calibration_reference=cal_ref,
        prepare_yield=make_prepare_yield(counts[..., ::-1].copy(), 1.0 - het),
    )
    st_sw = phase_component(inputs_sw, params, ws_sw)
    for n in range(N):
        c_orig = st_4b.result.agreed[n].calls
        c_sw = st_sw.result.agreed[n].calls
        c_unsw = np.where(c_sw >= 0, 1 - c_sw, -1).astype(np.int8)
        assert_array_equal(c_orig, c_unsw)
        assert_array_equal(st_4b.result.agreed[n].undetermined, st_sw.result.agreed[n].undetermined)
        assert_array_equal(st_4b.result.agreed[n].set_starts, st_sw.result.agreed[n].set_starts)


def test_execute_contig_sparse_pair_array_site_error_and_miss_exclusions(tmp_path, monkeypatch):
    """execute_contig gathers ONLY sparse active counts from PairArray (never calling .materialise()),
    defensively excludes site_error, site_miss, and MissedLikelihoods.override_sites, and produces
    identical PhasedSamples across resident and windowed storage routes."""
    fix = _build_4a_4b_fixture(909)
    inputs = fix["inputs"]
    counts = fix["counts"]
    active_cols = fix["active_panel_cols"]
    yield_rho = fix["yield_rho"]
    obs = inputs.observations
    N, L = obs.observed.shape
    K = inputs.refit.inference.shape[0]
    B = len(inputs.painting.bins.starts)
    sample_ids = obs.sample_ids

    # Pick 3 active sites to test all 3 defensive exclusions:
    #   s_miss: non-zero allele-loss rate on MissedLikelihoods
    #   s_ov:   Front-1A conversion/misfit override_sites on MissedLikelihoods
    #   s_se:   site_error.direction >= 0
    s_miss = int(active_cols[0])
    s_ov = int(active_cols[1])
    s_se = int(active_cols[2])

    rates = np.zeros(L, dtype=np.float64)
    rates[s_miss] = 0.7
    ov_gl = np.full((N, 1, 3), 1.0 / 3.0, dtype=np.float64)
    wrapped_gl = MissedLikelihoods(
        obs.likelihoods, rates, 0.0,
        override_sites=np.array([s_ov], dtype=np.int64),
        override_gl=ov_gl,
    )
    pair_counts = _make_pair_array(counts, forbid_materialise=True)

    # Build canonical ContigEvidence, Painting, FounderRefit, ChromosomeGeneticMap, Identities
    @dataclass(frozen=True)
    class _Panel:
        released: np.ndarray
        inference: np.ndarray
        positions: np.ndarray

        def site_indices(self) -> np.ndarray:
            return np.arange(L, dtype=np.int64)

    panel = _Panel(released=inputs.refit.inference.copy(), inference=inputs.refit.inference.copy(), positions=obs.positions)
    ev = SimpleNamespace(
        contig=inputs.contig,
        sample_ids=sample_ids,
        positions=obs.positions,
        likelihoods=wrapped_gl,
        observed=obs.observed,
        loo_frequencies=obs.loo_frequencies,
        founder_excluded=obs.excluded,
        founder_weights=1.0 - obs.excluded,
        counts=pair_counts,
        n_sites=L,
    )
    comp_paint = SimpleNamespace(
        panel=panel,
        states=inputs.painting.states,
        bins=SimpleNamespace(
            starts=inputs.painting.bins.starts,
            stops=inputs.painting.bins.stops,
            centers=inputs.painting.bins.centers,
            edges=inputs.painting.bins.edges,
            window_index=inputs.painting.window_index,
        ),
        transitions=inputs.painting.transitions,
        local_keys=inputs.painting.local_keys,
        eligible=inputs.painting.eligible,
        labels=inputs.painting.labels,
        classes=inputs.painting.classes,
        status=inputs.painting.status,
        member_ids=inputs.painting.member_ids,
        member_sets=inputs.painting.member_sets,
        paths=inputs.painting.paths,
        pair_states=inputs.painting.pair_states,
        pair_masses=inputs.painting.pair_masses,
        genotype_laws=None,
    )
    painting = SimpleNamespace(
        contig=inputs.contig,
        sample_ids=sample_ids,
        components=(comp_paint,),
        robustness_epsilon=inputs.painting.robustness_epsilon,
        allele_misread=inputs.painting.allele_misread,
        parameters=SimpleNamespace(
            read_classes=1,
            emission_log_floor=inputs.painting.emission_log_floor,
        ),
    )
    comp_refit = ComponentRefit(
        released=inputs.refit.inference.copy(),
        inference=inputs.refit.inference.copy(),
        panel=panel,
        changed_rows=np.zeros(0, dtype=np.int64),
        changed_sites=np.zeros(0, dtype=np.int64),
        gain_nats=np.zeros(0, dtype=np.float64),
        filled=np.zeros(0, dtype=np.bool_),
        yield_sites=active_cols,
        yield_rho=yield_rho,
    )
    refit = FounderRefit(
        contig=inputs.contig, sample_ids=sample_ids, components=(comp_refit,), excluded_samples=(),
    )
    gmap = ChromosomeGeneticMap(inputs.contig, default_rate_cm_per_mb=1.0)
    ids = PhaseInputIdentities(
        evidence="ev", painting="pt", refit="rf",
        pedigree=inputs.pedigree.identity, genetic_map=json_digest(gmap.identity()),
    )
    rm = fixed_model(0.006, N)

    # Monkeypatch fit_site_error to return a synthetic site_error flagging s_se so we deterministically verify exclusion!
    from haplotype_reconstruction.science.phase import site_error as se_mod

    se_dir = np.full(L, -1, dtype=np.int8)
    se_dir[s_se] = 0
    se_rate = np.zeros(L, dtype=np.float64)
    se_rate[s_se] = 0.25
    fake_se = SimpleNamespace(prevalence=0.05, direction=se_dir, rate=se_rate)
    monkeypatch.setattr(se_mod, "fit_site_error", lambda *a, **kw: fake_se)

    # Capture the PhaseYieldContext constructed by execute_contig's prepare_yield
    captured: list[PhaseYieldContext | None] = []
    from haplotype_reconstruction.science.phase import component as comp_mod

    orig_phase_contig = comp_mod.phase_contig

    def _spy_phase_contig(*args, **kwargs):
        ws = args[6]
        orig_prep = ws.prepare_yield
        assert orig_prep is not None

        def _wrapped_prep(*pargs, **pkwargs):
            yctx = orig_prep(*pargs, **pkwargs)
            captured.append(yctx)
            return yctx

        new_args = list(args)
        new_args[6] = replace(ws, prepare_yield=_wrapped_prep)
        return orig_phase_contig(*new_args, **kwargs)

    monkeypatch.setattr(comp_mod, "phase_contig", _spy_phase_contig)

    res_resident = execute_contig(
        ev, painting, refit, inputs.pedigree, gmap, PhaseParameters(), ids,
        storage="resident", read_model=rm,
    )
    res_windowed = execute_contig(
        ev, painting, refit, inputs.pedigree, gmap, PhaseParameters(), ids,
        storage="windowed", root=tmp_path / "win_scratch", read_model=rm,
    )

    assert len(captured) == 2
    yctx = captured[0]
    assert yctx is not None
    # Strictly O(N * A_m) sparse counts (A_m = len(active_cols) - 3 excluded sites << L)
    expected_active = np.array([s for s in active_cols if s not in (s_miss, s_ov, s_se)], dtype=np.int64)
    assert_array_equal(yctx.table.active_cols, expected_active)
    assert yctx.counts_active.shape == (N, len(expected_active), 2)
    assert yctx.table.site_slot[s_miss] == -1
    assert yctx.table.site_slot[s_ov] == -1
    assert yctx.table.site_slot[s_se] == -1

    # Exact resident == windowed parity
    assert_array_equal(res_resident.calls, res_windowed.calls)
    assert_array_equal(res_resident.frame_undetermined, res_windowed.frame_undetermined)
    assert_array_equal(res_resident.phase_break_offsets, res_windowed.phase_break_offsets)
    assert_array_equal(res_resident.phase_breaks, res_windowed.phase_breaks)


def test_execute_contig_multicomponent_offset_and_all_excluded_yield(monkeypatch):
    """MINOR-1: multi-component execute_contig handles component 0 (no yields -> None) + component 1
    (non-zero absolute_site_indices offset, gathering exact shifted columns from PairArray), and returns
    None from prepare_yield when every active site is excluded by site_error."""
    fix0 = _build_4a_4b_fixture(920)
    fix1 = _build_4a_4b_fixture(921)
    inp0, inp1 = fix0["inputs"], fix1["inputs"]
    cnt0, cnt1 = fix0["counts"], fix1["counts"]
    L0 = len(inp0.observations.positions)
    L1 = len(inp1.observations.positions)
    N = len(inp0.observations.sample_ids)
    sample_ids = inp0.observations.sample_ids

    # Shift component 1's physical positions past component 0 so absolute_site_indices starts at offset = L0!
    shift_bp = int(inp0.observations.positions[-1]) + 10_000
    pos0 = inp0.observations.positions
    pos1 = inp1.observations.positions + shift_bp
    pos_all = np.concatenate([pos0, pos1])
    gl_all = np.concatenate([inp0.observations.likelihoods, inp1.observations.likelihoods], axis=1)
    obs_all = np.concatenate([inp0.observations.observed, inp1.observations.observed], axis=1)
    loo_all = np.concatenate([inp0.observations.loo_frequencies, inp1.observations.loo_frequencies], axis=1)
    cnt_all = np.ascontiguousarray(np.concatenate([cnt0, cnt1], axis=1), dtype=np.int32)
    pair_counts = _make_pair_array(cnt_all, forbid_materialise=True)

    @dataclass(frozen=True)
    class _Panel:
        released: np.ndarray
        inference: np.ndarray
        positions: np.ndarray

    panel0 = _Panel(inp0.refit.inference.copy(), inp0.refit.inference.copy(), pos0)
    panel1 = _Panel(inp1.refit.inference.copy(), inp1.refit.inference.copy(), pos1)
    st1 = replace(inp1.painting.states, positions=inp1.painting.states.positions + shift_bp)
    bins1 = replace(
        inp1.painting.bins,
        centers=inp1.painting.bins.centers + shift_bp,
        edges=inp1.painting.bins.edges + shift_bp,
    )

    def _mk_comp(inp, pan, st, bn):
        return SimpleNamespace(
            panel=pan, states=st,
            bins=SimpleNamespace(
                starts=bn.starts, stops=bn.stops, centers=bn.centers, edges=bn.edges,
                window_index=inp.painting.window_index,
            ),
            transitions=inp.painting.transitions,
            local_keys=inp.painting.local_keys, eligible=inp.painting.eligible,
            labels=inp.painting.labels, classes=inp.painting.classes, status=inp.painting.status,
            member_ids=inp.painting.member_ids, member_sets=inp.painting.member_sets,
            paths=inp.painting.paths, pair_states=inp.painting.pair_states,
            pair_masses=inp.painting.pair_masses, genotype_laws=None,
        )

    ev = SimpleNamespace(
        contig="chrMC", sample_ids=sample_ids, positions=pos_all, likelihoods=gl_all,
        observed=obs_all, loo_frequencies=loo_all, founder_excluded=np.zeros(N, dtype=np.bool_),
        founder_weights=np.ones(N),
        counts=pair_counts, n_sites=L0 + L1,
    )
    painting = SimpleNamespace(
        contig="chrMC", sample_ids=sample_ids,
        components=(
            _mk_comp(inp0, panel0, inp0.painting.states, inp0.painting.bins),
            _mk_comp(inp1, panel1, st1, bins1),
        ),
        robustness_epsilon=0.01, allele_misread=0.002,
        parameters=SimpleNamespace(read_classes=1, emission_log_floor=-50.0),
    )
    # Component 0 has NO yields (None); component 1 has yield_sites on local panel columns!
    act1 = fix1["active_panel_cols"]
    rho1 = fix1["yield_rho"]
    cr0 = ComponentRefit(
        released=panel0.released, inference=panel0.inference, panel=panel0,
        changed_rows=np.zeros(0, dtype=np.int64), changed_sites=np.zeros(0, dtype=np.int64),
        gain_nats=np.zeros(0, dtype=np.float64), filled=np.zeros(0, dtype=np.bool_),
    )
    cr1 = ComponentRefit(
        released=panel1.released, inference=panel1.inference, panel=panel1,
        changed_rows=np.zeros(0, dtype=np.int64), changed_sites=np.zeros(0, dtype=np.int64),
        gain_nats=np.zeros(0, dtype=np.float64), filled=np.zeros(0, dtype=np.bool_),
        yield_sites=act1, yield_rho=rho1,
    )
    refit = FounderRefit(contig="chrMC", sample_ids=sample_ids, components=(cr0, cr1), excluded_samples=())
    gmap = ChromosomeGeneticMap("chrMC", default_rate_cm_per_mb=1.0)
    ids = PhaseInputIdentities(
        evidence="ev", painting="pt", refit="rf",
        pedigree=inp0.pedigree.identity, genetic_map=json_digest(gmap.identity()),
    )
    rm = fixed_model(0.006, N)

    from haplotype_reconstruction.science.phase import component as comp_mod
    from haplotype_reconstruction.science.phase import site_error as se_mod

    orig_phase_contig = comp_mod.phase_contig
    captured: list[tuple[int, PhaseYieldContext | None]] = []

    def _spy_phase_contig(*args, **kwargs):
        ws = args[6]
        orig_prep = ws.prepare_yield
        assert orig_prep is not None

        def _wrapped_prep(component, *pargs, **pkwargs):
            yctx = orig_prep(component, *pargs, **pkwargs)
            captured.append((int(component), yctx))
            return yctx

        new_args = list(args)
        new_args[6] = replace(ws, prepare_yield=_wrapped_prep)
        return orig_phase_contig(*new_args, **kwargs)

    monkeypatch.setattr(comp_mod, "phase_contig", _spy_phase_contig)
    monkeypatch.setattr(
        se_mod, "fit_site_error",
        lambda *a, **kw: SimpleNamespace(prevalence=0.0, direction=np.full(L0 + L1, -1, dtype=np.int8), rate=np.zeros(L0 + L1)),
    )

    # Case A: component 0 -> None, component 1 -> sparse counts gathered from shifted contig columns L0 + act1!
    execute_contig(ev, painting, refit, inp0.pedigree, gmap, PhaseParameters(), ids, storage="resident", read_model=rm)
    assert len(captured) == 2
    assert captured[0] == (0, None)
    assert captured[1][0] == 1 and captured[1][1] is not None
    yctx1 = captured[1][1]
    assert_array_equal(yctx1.table.active_cols, act1)
    assert_array_equal(yctx1.counts_active, cnt_all[:, L0 + act1])

    # Case B: all active sites of component 1 excluded by site_error -> prepare_yield returns None!
    captured.clear()
    se_dir_all = np.full(L0 + L1, -1, dtype=np.int8)
    se_dir_all[L0 + act1] = 0
    se_rate_all = np.zeros(L0 + L1, dtype=np.float64)
    se_rate_all[L0 + act1] = 0.2
    monkeypatch.setattr(
        se_mod, "fit_site_error",
        lambda *a, **kw: SimpleNamespace(prevalence=0.1, direction=se_dir_all, rate=se_rate_all),
    )
    execute_contig(ev, painting, refit, inp0.pedigree, gmap, PhaseParameters(), ids, storage="resident", read_model=rm)
    assert captured == [(0, None), (1, None)]


def test_phase_code_identity_catalog_and_declared_overloads():
    """Verify code_dependency_identity and stage_kernel_modules cover science.shared.yield_loss for phase,
    and every @kernel invoked by combined 4A+4B compiles strictly within declared overloads."""
    install_signature_guard()

    cid = code_dependency_identity(phase_records.CODE_ROOTS)
    assert "haplotype_reconstruction.science.shared.yield_loss" in cid.modules
    kmods = stage_kernel_modules(SimpleNamespace(key=TaskKey("phase", "contig", "c1")))
    assert "haplotype_reconstruction.science.shared.yield_loss" in kmods

    fix = _build_4a_4b_fixture(910)
    inputs = fix["inputs"]
    counts = fix["counts"]
    active_cols = fix["active_panel_cols"]
    yield_rho = fix["yield_rho"]
    err, het, inv = fix["err"], fix["het"], fix["inv"]
    N = len(inputs.observations.sample_ids)
    corrected_mask = np.zeros(N, dtype=np.bool_)

    def _prep(component, observations, indices, panel_columns):
        states = inputs.painting.states
        table = build_state_yield_table(active_cols, yield_rho, panel_columns, states.classes, states.n_states)
        assert table is not None
        abs_active = observations.absolute_site_indices[indices[table.active_cols]]
        return PhaseYieldContext(
            table=table,
            counts_active=np.ascontiguousarray(counts[:, abs_active], dtype=np.int32),
            error=err, het=het, inverse=inv, corrected=corrected_mask,
        )

    ws = PhaseWorkspace(windowed=True, scores=True, prepare_yield=_prep)
    phase_component(inputs, PhaseParameters(), ws)

    for kern in (
        shared_yl._patch_allele_evidence_yield,
        shared_yl._sample_yield_carrier_terms,
        shared_yl._patch_site_posteriors_yield,
        rkernels.site_posteriors,
        sr_mod._contract_sparse_core,
    ):
        declared = set(kern.kernel_declaration.overloads)
        compiled = {tuple(sig) for sig in kern.signatures}
        assert compiled, f"{kern.kernel_declaration.function} was not exercised"
        assert compiled <= declared, (kern.kernel_declaration.function, compiled - declared)
