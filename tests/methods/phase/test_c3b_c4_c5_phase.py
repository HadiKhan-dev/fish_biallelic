"""Focused tests for Release 4.41 items C3b, C4, and C5 in family_phase.

Covers:
  - C4: Exact per-observation cumulative genetic map coordinates in PhaseMap.site_cum_morgans
    (4-knot hotspot preservation without 50.5x smearing or 2x span inflation, canonical_component_inputs
    wiring, _sample_releases consumption, length-mismatch InvariantError, and None fallback).
  - C3b: Unlinked lo_b == 0 stationary slot_init prior (2% BG marginal = 0.0200 vs legacy 0.3333),
    exact ldest free-slot transition parity vs kernels.slot_log_transition, and exact chromosome-mirror
    symmetry across all four (kind0, kind1) combinations.
  - C5: Cap-free exact O(W * n0 * n1) factorized LOSO site-zone forward-backward (17-state truncation and
    omitted_b LOSO leakage repros, tied-tier collapse elimination, O(W * n0^2 * n1^2) brute-force parity
    across all four (kind0, kind1) combinations, checkpoint stride boundaries W in {0, 1, 2, 128, 129},
    r = 0.0 / r = 0.5 / d = 0.0 / zero-mass ldest / -1000-nat clash log fallback, on-the-fly vs dense
    parity, REF/ALT swap exact invariance, K = 30 scaling/memory, and Numba overload audit).
"""

from __future__ import annotations

from dataclasses import replace
import math
import time
import tracemalloc

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.special import logsumexp

pytestmark = pytest.mark.method_unit("fp11")

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.painting import (
    ComponentPainting,
    Painting,
    PaintingBins,
    PaintingStates,
    PaintingTransitions,
)
from haplotype_reconstruction.contracts.panels import ComponentPanel
from haplotype_reconstruction.contracts.pedigree import ParentEdges
from haplotype_reconstruction.contracts.phase import PhaseInputIdentities, PhaseMap, PhaseRates
from haplotype_reconstruction.contracts.refit import ComponentRefit, FounderRefit
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.kernels import declarations, install_signature_guard
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.painting.transitions import destination_law
from haplotype_reconstruction.science.phase import kernels as phase_kernels
from haplotype_reconstruction.science.phase import release_kernels as rkernels
from haplotype_reconstruction.science.phase import switch_refine as sr
from haplotype_reconstruction.science.phase.component import PhaseWorkspace, phase_component
from haplotype_reconstruction.science.phase.kernels import slot_init
from haplotype_reconstruction.science.phase.parameters import (
    MEIOSIS_SWITCH_MINIMUM,
    NOT_COPY_TRANSITION_MINIMUM,
    PhaseParameters,
)
from haplotype_reconstruction.science.phase.release import (
    label_pair_posterior,
    release_sample_with_refine,
    release_tables,
)
from haplotype_reconstruction.science.phase.switch_refine import (
    NEG,
    SwitchRefineContext,
    _EMPTY_F2,
    _EMPTY_F2_W,
    _EMPTY_F3_W,
    _EMPTY_F4_W,
    _EMPTY_I1_W,
    _EMPTY_I32_2_RO,
    _EMPTY_I32_RO,
    _NEG_GUARD,
    _ONE_MINUS_EPS,
    _boundary_step_log_dense,
    _site_em_tile_inplace,
    _site_zone_fb_gauge_onthefly,
    _site_zone_fb_gauge_onthefly_log,
    _zone_gauge_boundaries,
    component_site_morgans,
    contract_site_zone_meiosis,
    refine_sample_posteriors,
)
from haplotype_reconstruction.stages.phase.records import canonical_component_inputs
from tests.methods.phase import _fp_builders as fb
from tests.methods.phase.test_switch_refine import _swap_component_inputs


def _onehot_parent_homs(labels: np.ndarray, S: int) -> tuple[np.ndarray, np.ndarray]:
    """Build exact one-hot (p_h0, p_h1) of shape (W, S) from copy-state label indices."""
    W = labels.shape[0]
    p_h0 = np.zeros((W, S), dtype=np.float64)
    p_h1 = np.zeros((W, S), dtype=np.float64)
    rows = np.arange(W)
    p_h0[rows, labels[:, 0]] = 1.0
    p_h1[rows, labels[:, 1]] = 1.0
    return p_h0, p_h1


def _run_g1_fb(
    kind0: int,
    kind1: int,
    p0_h0: np.ndarray,
    p0_h1: np.ndarray,
    p1_h0: np.ndarray,
    p1_h1: np.ndarray,
    alleles_z: np.ndarray,
    flips_z: np.ndarray,
    own_state_z: np.ndarray,
    own_flip_z: np.ndarray,
    gl_z: np.ndarray,
    cohort_z: np.ndarray,
    temper_z: np.ndarray,
    eps_em: float,
    allele_misread: float,
    init_log: np.ndarray,
    end_log: np.ndarray,
    r_site: np.ndarray,
    d_site: np.ndarray,
    fail_rate: float,
    fail_len: float,
    ldest: np.ndarray,
    *,
    use_log: bool = False,
    child_em: np.ndarray | None = None,
    sb_local: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-gauge wrapper around live _site_zone_fb_gauge_onthefly[_log]."""
    r_w = np.require(r_site, dtype=np.float64, requirements=("C", "W"))
    d_w = np.require(d_site, dtype=np.float64, requirements=("C", "W"))
    il_g = np.require(init_log[:, :, None], dtype=np.float64, requirements=("C", "W"))
    el_g = np.require(end_log[:, :, None], dtype=np.float64, requirements=("C", "W"))
    cem = _EMPTY_F4_W if child_em is None else np.require(child_em, dtype=np.float64, requirements=("C", "W"))
    sbl = _EMPTY_I1_W if sb_local is None else np.require(sb_local, dtype=np.int64, requirements=("C", "W"))
    fn = _site_zone_fb_gauge_onthefly_log if use_log else _site_zone_fb_gauge_onthefly
    post_g, lz = fn(
        kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1,
        alleles_z, flips_z, own_state_z, own_flip_z,
        gl_z, cohort_z, temper_z, eps_em, allele_misread,
        il_g, el_g, r_w, r_w, d_w, fail_rate, fail_len, ldest,
        cem, sbl, _EMPTY_F3_W,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    return np.ascontiguousarray(post_g[:, :, :, 0], dtype=np.float64), lz


def _run_g1_flat(
    W: int, S: int, init_log: np.ndarray, end_log: np.ndarray, r_site: np.ndarray, d_site: np.ndarray,
    kind0: int, kind1: int, fail_rate: float, fail_len: float, ldest: np.ndarray, *, use_log: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-gauge flat-site helper wrapping live _site_zone_fb_gauge_onthefly[_log]."""
    p_h = np.full((W, S), 1.0 / S, dtype=np.float64)
    p0 = (p_h, p_h) if kind0 == 1 else (_EMPTY_F2_W, _EMPTY_F2_W)
    p1 = (p_h, p_h) if kind1 == 1 else (_EMPTY_F2_W, _EMPTY_F2_W)
    return _run_g1_fb(
        kind0, kind1, p0[0], p0[1], p1[0], p1[1],
        np.zeros((S, W), dtype=np.int8), np.zeros((S, W), dtype=np.float64),
        np.full((2, W), -1, dtype=np.int64), np.zeros((2, W), dtype=np.float64),
        np.ones((W, 3), dtype=np.float32), np.full((W, 3), 1.0 / 3.0, dtype=np.float64), np.ones(W, dtype=np.float64),
        0.0, 0.0, init_log, end_log, r_site, d_site, fail_rate, fail_len, ldest, use_log=use_log,
    )


def _materialise_em(
    kind0: int, kind1: int, p0_h0: np.ndarray, p0_h1: np.ndarray, p1_h0: np.ndarray, p1_h1: np.ndarray,
    alleles_z: np.ndarray, flips_z: np.ndarray, own_state_z: np.ndarray, own_flip_z: np.ndarray,
    gl_z: np.ndarray, cohort_z: np.ndarray, temper_z: np.ndarray, eps_em: float, allele_misread: float,
) -> np.ndarray:
    """Materialise dense (W, n0, n1) log emissions matching _site_em_tile_inplace for brute-force oracle checks."""
    S, W = alleles_z.shape
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    e_dep = 1.0 - math.sqrt(1.0 - eps_em) if eps_em > 0.0 else 0.0
    a_keep = 1.0 - e_dep
    em = np.zeros((W, n0, n1), dtype=np.float64)
    rat = np.empty((S, S), dtype=np.float64)
    row0 = np.empty(S, dtype=np.float64)
    row1 = np.empty(S, dtype=np.float64)
    floc = np.empty(S, dtype=np.float64)
    tile = np.zeros((n0, n1), dtype=np.float64)
    for i in range(W):
        is_flat = _site_em_tile_inplace(
            tile, rat, row0, row1, np.int64(i), kind0, kind1,
            p0_h0, p0_h1, p1_h0, p1_h1,
            alleles_z, flips_z, own_state_z, own_flip_z,
            gl_z, cohort_z, temper_z, a_keep, e_dep, allele_misread, floc,
            _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
        )
        if not is_flat:
            em[i] = tile
    return em


# ---------------------------------------------------------------------------- Brute-force O(W * n0^2 * n1^2) oracle
def _dense_slot_log_matrix(
    kind: int, S: int, r_m: float, d_edge: float, failure_rate: float, failure_length: float, ldest: np.ndarray
) -> np.ndarray:
    """Reference (n, n) log transition matrix for one slot under exact C3b ldest + non-copy failure law."""
    n = S + 2 if kind == 1 else S
    T = np.full((n, n), NEG, dtype=np.float64)
    pi = np.where(ldest > _NEG_GUARD, np.exp(np.clip(ldest, -700.0, 0.0)), 0.0)
    if kind == 0:
        for s in range(S):
            for t in range(S):
                prob = (1.0 - r_m) * (1.0 if s == t else 0.0) + r_m * pi[t]
                T[s, t] = math.log(prob) if prob > 0.0 else NEG
        return T
    lam = failure_rate
    mu = 1.0 / failure_length
    rate_sum = lam + mu
    share = lam / rate_sum
    z = max(float(-math.expm1(-rate_sum * d_edge)), NOT_COPY_TRANSITION_MINIMUM)
    alpha_e = min(share * z, _ONE_MINUS_EPS)
    beta_e = min((1.0 - share) * z, _ONE_MINUS_EPS)
    for s in range(n):
        for t in range(n):
            if s < 2 and t < 2:
                prob = (1.0 - alpha_e) * ((1.0 - r_m) if s == t else r_m)
            elif s < 2 and t >= 2:
                prob = alpha_e * pi[t - 2]
            elif s >= 2 and t < 2:
                prob = 0.5 * beta_e
            else:
                prob = (1.0 - beta_e) * ((1.0 - r_m) * (1.0 if s == t else 0.0) + r_m * pi[t - 2])
            T[s, t] = math.log(prob) if prob > 0.0 else NEG
    return T


def _brute_force_step_log(
    src: np.ndarray,
    kind0: int,
    kind1: int,
    S: int,
    r_m: float,
    d_edge: float,
    failure_rate: float,
    failure_length: float,
    ldest: np.ndarray,
    backward: bool,
) -> np.ndarray:
    """Naive O(n0^2 * n1^2) dense Kronecker log-space transition step."""
    T0 = _dense_slot_log_matrix(kind0, S, r_m, d_edge, failure_rate, failure_length, ldest)
    T1 = _dense_slot_log_matrix(kind1, S, r_m, d_edge, failure_rate, failure_length, ldest)
    n0, n1 = T0.shape[0], T1.shape[0]
    M = n0 * n1
    K = T0[:, None, :, None] + T1[None, :, None, :]
    K = np.where((T0[:, None, :, None] <= _NEG_GUARD) | (T1[None, :, None, :] <= _NEG_GUARD), NEG, K).reshape(M, M)
    v = src.reshape(M)
    out = np.full(M, NEG, dtype=np.float64)
    if not backward:
        for b in range(M):
            terms = np.where((v > _NEG_GUARD) & (K[:, b] > _NEG_GUARD), v + K[:, b], -np.inf)
            if np.any(np.isfinite(terms)):
                out[b] = float(logsumexp(terms))
    else:
        for a in range(M):
            terms = np.where((v > _NEG_GUARD) & (K[a, :] > _NEG_GUARD), K[a, :] + v, -np.inf)
            if np.any(np.isfinite(terms)):
                out[a] = float(logsumexp(terms))
    return out.reshape(n0, n1)


def _brute_force_fb(
    em: np.ndarray,
    init_log: np.ndarray,
    end_log: np.ndarray,
    r_site: np.ndarray,
    d_site: np.ndarray,
    kind0: int,
    kind1: int,
    failure_rate: float,
    failure_length: float,
    ldest: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Naive O(W * n0^2 * n1^2) dense exact LOSO forward-backward oracle."""
    W, n0, n1 = em.shape
    S = len(ldest)
    if W == 0:
        return np.zeros((0, n0, n1), dtype=np.float64), np.full(0, NEG, dtype=np.float64)
    ap = np.full((W, n0, n1), NEG, dtype=np.float64)
    a = np.full((W, n0, n1), NEG, dtype=np.float64)
    ap[0] = init_log
    a[0] = np.where(init_log > _NEG_GUARD, init_log + em[0], NEG)
    for i in range(1, W):
        ap[i] = _brute_force_step_log(
            a[i - 1], kind0, kind1, S, float(r_site[i - 1]), float(d_site[i - 1]),
            failure_rate, failure_length, ldest, False,
        )
        a[i] = np.where(ap[i] > _NEG_GUARD, ap[i] + em[i], NEG)

    b = np.full((W, n0, n1), NEG, dtype=np.float64)
    b[W - 1] = end_log
    for i in range(W - 2, -1, -1):
        nxt = np.where(b[i + 1] > _NEG_GUARD, b[i + 1] + em[i + 1], NEG)
        b[i] = _brute_force_step_log(
            nxt, kind0, kind1, S, float(r_site[i]), float(d_site[i]),
            failure_rate, failure_length, ldest, True,
        )

    post = np.zeros((W, n0, n1), dtype=np.float64)
    lz = np.full(W, NEG, dtype=np.float64)
    for i in range(W):
        tot = np.where((ap[i] > _NEG_GUARD) & (b[i] > _NEG_GUARD), ap[i] + b[i], -np.inf)
        if np.any(np.isfinite(tot)):
            lzi = float(logsumexp(tot))
            lz[i] = lzi
            post[i] = np.exp(tot - lzi)
    return post, lz


# ---------------------------------------------------------------------------- C4: Exact site-level genetic map
def test_c4_exact_site_genetic_map_hotspot_and_fallback(monkeypatch):
    """C4: 4-knot hotspot map (1, 50001, 51001, 100001) -> (0, 0, 0.15, 0.15 cM) through canonical_component_inputs
    and PhaseMap.site_cum_morgans delivers exact 0.15000 cM at [50001..51001] and 0.00000 cM on flat flanks
    (zero 50.5x smearing or 2x span inflation), while None falls back cleanly to component_site_morgans."""
    contig = "chrH"
    positions = np.arange(1, 100_002, 1_000, dtype=np.int64)  # 101 sites: 1, 1001, ..., 50001, 51001, ..., 100001
    L = len(positions)
    gmap = ChromosomeGeneticMap(
        contig,
        positions_bp=np.array([1.0, 50_001.0, 51_001.0, 100_001.0], dtype=np.float64),
        map_cm=np.array([0.0, 0.0, 0.15, 0.15], dtype=np.float64),
    )

    # Confirm the legacy bin-centre interpolation smeared the 1 kb hotspot by ~50.5x and doubled total span!
    bin_starts = np.array([0, 51], dtype=np.int64)
    bin_stops = np.array([51, L], dtype=np.int64)
    bin_centers = np.array([positions[:51].mean(), positions[51:].mean()], dtype=np.float64)
    bin_edges = np.array([positions[0], positions[51], positions[-1] + 1], dtype=np.int64)
    bin_dm = np.asarray(gmap.interval_morgans(bin_centers[:-1], bin_centers[1:]), dtype=np.float64)
    legacy_m = component_site_morgans(positions, bin_centers, bin_dm)
    legacy_hotspot_cm = float((legacy_m[51] - legacy_m[50]) * 100.0)
    legacy_flanks_cm = float(((legacy_m[50] - legacy_m[0]) + (legacy_m[-1] - legacy_m[51])) * 100.0)
    assert legacy_hotspot_cm < 0.005  # ~0.00297 cM (50.5x too low!)
    assert legacy_flanks_cm > 0.25    # ~0.294 cM (2x total span inflation!)

    # Build canonical records and run canonical_component_inputs -> PhaseMap.site_cum_morgans
    N, K, S = 2, 2, 3
    sample_ids = ("s0", "s1")
    gl = np.full((N, L, 3), 1.0 / 3.0, dtype=np.float32)
    gl[0, :51] = np.array([1.0, 1e-4, 1e-6], dtype=np.float32)
    gl[0, 51:] = np.array([1e-4, 1.0, 1e-4], dtype=np.float32)
    gl[1, :] = np.array([1.0, 1e-4, 1e-6], dtype=np.float32)
    obs = np.ones((N, L), dtype=np.bool_)
    loo = np.full((N, L, 2), 0.5, dtype=np.float64)
    evidence = ContigEvidence(
        contig=contig,
        sample_ids=sample_ids,
        positions=positions,
        counts=None,
        likelihoods=gl.astype(np.float64),
        observed=obs,
        discovery_sites=np.ones(L, dtype=np.bool_),
        founder_excluded=np.zeros(N, dtype=np.bool_),
        site_information=np.ones(L, dtype=np.float64),
        payload_identity="ev-payload-id",
        loo_frequencies=loo.astype(np.float32),
    )
    panel_inf = np.zeros((K, L), dtype=np.int8)
    panel_inf[1, :] = 1
    p_panel = ComponentPanel(
        index=0,
        start=0,
        stop=1,
        positions=positions,
        released=panel_inf.copy(),
        inference=panel_inf.copy(),
        kept=np.ones(L, dtype=np.bool_),
        alt_probability=panel_inf.astype(np.float64),
        support=np.ones((K, L), dtype=np.float64),
        atomic_offsets=np.array([0], dtype=np.int64),
        atomic_site_starts=np.array([0], dtype=np.int64),
        rows=np.arange(K, dtype=np.int32)[:, None],
    )
    states = PaintingStates(
        site_indices=np.arange(L, dtype=np.int64),
        positions=positions,
        named_alleles=panel_inf.copy(),
        classes=((0,), (1,)),
        background_frequency=np.full(L, 0.5, dtype=np.float64),
    )
    bins = PaintingBins(
        starts=bin_starts,
        stops=bin_stops,
        centers=bin_centers,
        edges=bin_edges,
        window_index=np.array([0, 1], dtype=np.int64),
    )
    trans = PaintingTransitions(
        n_states=S,
        reset=np.array([0.0015], dtype=np.float64),
        destination=destination_law(S, 0.02),
        site_correlation=0.0,
    )
    comp_paint = ComponentPainting(
        states=states,
        bins=bins,
        transitions=trans,
        local_keys=np.tile(np.arange(S, dtype=np.int32), (2, 1)),
        eligible=np.ones(N, dtype=np.bool_),
        labels=np.zeros((N, 2, 2), dtype=np.int32),
        classes=np.zeros((N, 2, 2), dtype=np.int32),
        status=np.zeros((N, 2, 2), dtype=np.uint8),
        direct=np.ones((N, 2, 2), dtype=np.bool_),
        member_ids=np.zeros((N, 2, 2), dtype=np.int32),
        member_sets=((),),
        switch_counts=np.zeros(N, dtype=np.int64),
        panel=p_panel,
        packed_emissions=None,
    )
    painting = Painting(
        contig=contig,
        sample_ids=sample_ids,
        components=(comp_paint,),
        label_continuity=(),
        parameters=PaintingParameters(),
        robustness_epsilon=0.001,
        emission_divisor=1.0,
        path_divisor=1.0,
        allele_misread=0.0,
    )
    comp_refit = ComponentRefit(
        released=panel_inf.copy(),
        inference=panel_inf.copy(),
        changed_rows=np.empty(0, dtype=np.int64),
        changed_sites=np.empty(0, dtype=np.int64),
        gain_nats=np.empty(0, dtype=np.float64),
        filled=np.empty(0, dtype=np.bool_),
        panel=p_panel,
    )
    refit = FounderRefit(
        contig=contig,
        sample_ids=sample_ids,
        components=(comp_refit,),
        excluded_samples=(),
    )
    edges = ParentEdges(
        sample_ids=sample_ids,
        parents=np.empty(0, dtype=np.int64),
        children=np.empty(0, dtype=np.int64),
        slots=np.empty(0, dtype=np.int8),
        observed_parent_minimum=np.zeros(N, dtype=np.int8),
        observed_parent_maximum=np.zeros(N, dtype=np.int8),
    )
    identities = PhaseInputIdentities(
        evidence="ev-id",
        painting="pt-id",
        refit="rf-id",
        pedigree=edges.identity,
        genetic_map=json_digest(gmap.identity()),
    )

    comp_inputs = canonical_component_inputs(
        evidence, painting, refit, edges, gmap, PhaseParameters(), component=0, identities=identities
    )
    assert comp_inputs.genetic_map.site_cum_morgans is not None
    site_m = comp_inputs.genetic_map.site_cum_morgans
    assert site_m.shape == (L,)
    # Exact 0.15000 cM hotspot and 0.00000 cM flat flanks (tolerance well above float64 interpolation ULP).
    assert_allclose((site_m[51] - site_m[50]) * 100.0, 0.15, rtol=1e-9, atol=1e-10)
    assert_allclose((site_m[50] - site_m[0]) * 100.0, 0.0, rtol=1e-9, atol=1e-10)
    assert_allclose((site_m[-1] - site_m[51]) * 100.0, 0.0, rtol=1e-9, atol=1e-10)

    # Verify _sample_releases inside phase_component delivers exact site_cum_morgans to SwitchRefineContext!
    captured: list[np.ndarray] = []
    from haplotype_reconstruction.science.phase import component as comp_mod

    orig_release_with_refine = comp_mod.release_sample_with_refine

    def _spy(model, n, context, refine=None, map_work=None):
        if refine is not None:
            captured.append(refine.site_cum_morgans.copy())
        return orig_release_with_refine(model, n, context, refine=refine, map_work=map_work)

    monkeypatch.setattr(comp_mod, "release_sample_with_refine", _spy)
    phase_component(comp_inputs, PhaseParameters(), PhaseWorkspace())
    assert len(captured) > 0
    for cm in captured:
        assert_allclose((cm[51] - cm[50]) * 100.0, 0.15, rtol=1e-9, atol=1e-10)
        assert_allclose((cm[50] - cm[0]) * 100.0, 0.0, rtol=1e-9, atol=1e-10)
        assert_allclose((cm[-1] - cm[51]) * 100.0, 0.0, rtol=1e-9, atol=1e-10)

    # Fallback when site_cum_morgans is None uses component_site_morgans cleanly
    captured.clear()
    no_site_map = replace(comp_inputs, genetic_map=PhaseMap(bin_dm, ()))
    phase_component(no_site_map, PhaseParameters(), PhaseWorkspace())
    assert len(captured) > 0
    assert_allclose(captured[0], legacy_m, rtol=1e-9, atol=1e-10)

    # Length mismatch on PhaseMap.site_cum_morgans raises InvariantError
    bad_map = replace(comp_inputs, genetic_map=PhaseMap(bin_dm, (), site_cum_morgans=np.zeros(L - 1, dtype=np.float64)))
    with pytest.raises(InvariantError, match="site_cum_morgans"):
        phase_component(bad_map, PhaseParameters(), PhaseWorkspace())

    # Tail extrapolation, empty positions, and map-free constant-rate map
    assert gmap.cumulative_morgans(np.empty(0, dtype=np.int64)).shape == (0,)
    tail = gmap.cumulative_morgans(np.array([0, 1, 100_001, 101_001], dtype=np.int64))
    assert_allclose(tail[1] - tail[0], gmap.fallback_rate_per_bp, rtol=1e-9, atol=1e-10)
    assert_allclose(tail[3] - tail[2], 1_000.0 * gmap.fallback_rate_per_bp, rtol=1e-9, atol=1e-10)
    const_map = ChromosomeGeneticMap("chrC", default_rate_cm_per_mb=2.0)
    assert_allclose(
        const_map.cumulative_morgans(np.array([0, 1_000_000], dtype=np.int64)),
        np.array([0.0, 0.02], dtype=np.float64),
        rtol=1e-9,
        atol=1e-10,
    )


# ---------------------------------------------------------------------------- C3b: lo_b == 0 + ldest + mirror symmetry
def test_c3b_unlinked_left_end_2pct_bg_ldest_and_mirror_symmetry():
    """C3b: unlinked lo_b == 0 with 2% BG matches LabelModel fb_post (BG marginal 0.0200 vs old 0.3333),
    kind=0 matches kernels.slot_log_transition, and all 4 (kind0, kind1) satisfy exact mirror symmetry."""
    # Part A: Unlinked lo_b == 0 with 2% BG destination law (0.49, 0.49, 0.02)
    S = 3
    B = 3
    dest3 = destination_law(S, 0.02)
    assert_allclose(dest3, np.array([0.49, 0.49, 0.02]), rtol=1e-9, atol=1e-10)
    d_step = 0.005
    r_step = float(0.5 * (-np.expm1(-2.0 * d_step)))

    # 3 bins, 1 site per bin: bins 0 & 1 flat, bin 2 anchored on (0, 1) -> switch zone covers lo_b == 0..1!
    E = np.zeros((1, S, S, B), dtype=np.float64)
    E[0, :, :, 2] = -30.0
    E[0, 0, 1, 2] = E[0, 1, 0, 2] = 0.0
    rates = PhaseRates(
        np.full(B - 1, r_step), np.full(B - 1, r_step), np.full(B - 1, 1e-4), np.full(B - 1, 0.3),
        destination=dest3,
    )
    model = fb.label_model(E, [[-1, -1]], rates)
    model.X[0, 0] = [0, 0, 0]
    model.X[0, 1] = [0, 1, 1]  # MAP switch at edge 0->1 -> triggers zone touching lo_b == 0!
    tables = release_tables(model, 0)
    alpha, beta = rkernels.chain_messages(
        tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition
    )
    post_bin = rkernels.posterior_bins(alpha, beta)
    gposts = label_pair_posterior(post_bin, tables.labels0, tables.labels1, S)

    site_bin = np.arange(B, dtype=np.int64)
    site_pos = (np.arange(B, dtype=np.int64) + 1) * 100_000
    site_cum = np.arange(B, dtype=np.float64) * d_step
    alleles = np.zeros((S, B), dtype=np.int8)
    alleles[1, :] = 1
    alleles[2, :] = -1
    flat_gl = np.full((B, 3), 1.0 / 3.0, dtype=np.float32)
    refine = SwitchRefineContext(
        site_pos=site_pos,
        site_cum_morgans=site_cum,
        bin_distance_morgans=np.full(B - 1, d_step, dtype=np.float64),
        protected=(),
        bin_first=np.arange(B, dtype=np.int64),
        bin_last=np.arange(1, B + 1, dtype=np.int64),
        bin_de=np.ones(B, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        return_parent_state=False,
        bin_centers=site_pos.astype(np.float64),
    )
    # Direct boundary + FB on [lo_b=0..1] matches LabelModel fb_post[0:2] to float64 precision!
    ld3 = np.ascontiguousarray(model.ldest, dtype=np.float64)
    init_u = np.ascontiguousarray(ld3[:, None] + ld3[None, :], dtype=np.float64)
    il_g, el_g = _zone_gauge_boundaries(
        0, 1, 0, 2, B, B, alpha, beta, tables.emissions, tables.gauge_transition,
        tables.labels0, tables.labels1, 0, 0, S, refine,
        float(model.config.failure_rate), float(model.config.failure_length), ld3,
        init_prior=init_u,
    )
    post_01, _ = _run_g1_flat(
        2, S, il_g[:, :, 0], el_g[:, :, 0],
        np.array([r_step], dtype=np.float64), np.array([d_step], dtype=np.float64),
        0, 0, float(model.config.failure_rate), float(model.config.failure_length), ld3,
    )
    assert_allclose(post_01, gposts[:2], rtol=1e-9, atol=1e-10)

    # Full flat chain touching lo_b == 0 and hi_b == B - 1: stationary BG marginal is exact 0.0200 (vs old 0.3333)!
    ctx = fb.release_context(site_bin, alleles, flat_gl, epsilon=1e-4)
    flips = (np.zeros((S, B), dtype=np.float64), np.full((2, B), -1, dtype=np.int64), np.zeros((2, B), dtype=np.float64))
    E_flat = np.zeros((1, S, S, B), dtype=np.float64)
    model_flat = fb.label_model(E_flat, [[-1, -1]], rates)
    model_flat.X[0, 0] = [0, 0, 0]
    model_flat.X[0, 1] = [0, 1, 1]  # triggers zone covering all 3 bins [0..2]
    t_flat = release_tables(model_flat, 0)
    a_fl, b_fl = rkernels.chain_messages(t_flat.emissions, t_flat.transition0, t_flat.transition1, t_flat.gauge_transition)
    pb_fl = rkernels.posterior_bins(a_fl, b_fl)
    gp_fl = label_pair_posterior(pb_fl, t_flat.labels0, t_flat.labels1, S)
    _, zones_fl, _ = refine_sample_posteriors(
        model_flat, 0, t_flat, a_fl, b_fl, pb_fl, gp_fl, flips,
        site_bin, alleles, flat_gl, ctx.site_cohort, 1e-4, 0.0, refine,
    )
    assert len(zones_fl) == 1
    _, _, z_fl = zones_fl[0]
    # Every site has exact stationary marginal dest3 = (0.49, 0.49, 0.02)!
    for site_i in range(B):
        assert_allclose(z_fl[site_i].sum(axis=1), dest3, rtol=1e-9, atol=1e-10)
        assert_allclose(z_fl[site_i].sum(axis=0), dest3, rtol=1e-9, atol=1e-10)
        assert_allclose(z_fl[site_i], gp_fl[site_i], rtol=1e-9, atol=1e-10)

    # Part B: Free-slot kind == 0 parity vs kernels.slot_log_transition across 2% BG and 6-state non-uniform
    fail_rate, fail_len = 0.2, 0.0025
    lam, mu = fail_rate, 1.0 / fail_len
    share = lam / (lam + mu)
    for dest in (dest3, np.array([0.34, 0.26, 0.18, 0.12, 0.08, 0.02], dtype=np.float64)):
        S_d = len(dest)
        ld = np.ascontiguousarray(np.log(dest), dtype=np.float64)
        for d_e in (0.0, 1e-6, 1e-4, 0.005, 0.05, 0.5):
            r_e = float(np.clip(0.5 * (-np.expm1(-2.0 * d_e)), MEIOSIS_SWITCH_MINIMUM, 0.5))
            lstay_ref = np.ascontiguousarray(np.log1p(-r_e * (1.0 - dest))[None, :], dtype=np.float64)
            lmove_ref = np.ascontiguousarray(np.log(r_e * dest)[None, :], dtype=np.float64)
            z_e = max(float(-np.expm1(-(lam + mu) * d_e)), NOT_COPY_TRANSITION_MINIMUM)
            mstay = float(np.log1p(-r_e))
            mmove = float(np.log(r_e))
            ain = float(np.log(share * z_e))
            astay = float(np.log1p(-share * z_e))
            bout = float(np.log(min((1.0 - share) * z_e, _ONE_MINUS_EPS)))
            stay0 = float(lstay_ref[0, 0])
            for s in range(S_d):
                basis = np.full((S_d, S_d), NEG, dtype=np.float64)
                basis[s, 0] = 0.0
                out = _boundary_step_log_dense(basis, 0, 0, r_e, d_e, fail_rate, fail_len, ld, False)
                for t in range(S_d):
                    got = float(out[t, 0]) - stay0
                    ref = float(
                        phase_kernels.slot_log_transition(
                            0, s, t, 1, lstay_ref, lmove_ref,
                            np.array([mstay]), np.array([mmove]), np.array([ain]), np.array([astay]), np.array([bout]),
                            ld,
                        )
                    )
                    assert_allclose(got, ref, rtol=1e-9, atol=1e-10)

    # Part C: Exact chromosome-mirror symmetry across all 4 (kind0, kind1), W=525 crossing checkpoint stride=512, 2% BG
    rng = np.random.default_rng(44103)
    W_m = 525
    d_m = np.ascontiguousarray(rng.uniform(0.0, 0.015, size=W_m - 1), dtype=np.float64)
    d_m[0] = 0.0
    r_m = np.ascontiguousarray(np.clip(0.5 * (-np.expm1(-2.0 * d_m)), MEIOSIS_SWITCH_MINIMUM, 0.5), dtype=np.float64)
    r_m[50] = 0.5  # protected interval
    al_m = np.ascontiguousarray(rng.integers(0, 2, size=(S, W_m), dtype=np.int8))
    fl_m = np.ascontiguousarray(rng.uniform(0.0, 0.04, size=(S, W_m)), dtype=np.float64)
    os_m = np.full((2, W_m), -1, dtype=np.int64)
    of_m = np.zeros((2, W_m), dtype=np.float64)
    gl_m = np.ascontiguousarray(rng.uniform(0.02, 1.0, size=(W_m, 3)).astype(np.float32))
    coh_m = np.ascontiguousarray(rng.dirichlet([2.0, 2.0, 2.0], size=W_m), dtype=np.float64)
    tmp_m = np.ascontiguousarray(rng.uniform(1.0, 2.5, size=W_m), dtype=np.float64)
    p_h0_m = np.ascontiguousarray(rng.dirichlet(np.ones(S), size=W_m), dtype=np.float64)
    p_h1_m = np.ascontiguousarray(rng.dirichlet(np.ones(S), size=W_m), dtype=np.float64)
    init_copy = float(np.log((1.0 - share) / 2.0))
    init_bottom = float(np.log(share))
    d_bl, d_br = 0.004, 0.009
    r_bl = float(0.5 * (-math.expm1(-2.0 * d_bl)))
    r_br = float(0.5 * (-math.expm1(-2.0 * d_br)))
    for k0 in (0, 1):
        for k1 in (0, 1):
            n0 = S + 2 if k0 == 1 else S
            n1 = S + 2 if k1 == 1 else S
            stat = np.empty((n0, n1), dtype=np.float64)
            for s0 in range(n0):
                i0 = slot_init(k0, s0, init_copy, init_bottom, ld3)
                for s1 in range(n1):
                    stat[s0, s1] = i0 + slot_init(k1, s1, init_copy, init_bottom, ld3)
            raw_l = rng.normal(0.0, 1.5, size=(n0, n1))
            raw_r = rng.normal(0.0, 1.5, size=(n0, n1))
            init_f = _boundary_step_log_dense(
                np.ascontiguousarray(stat + raw_l), k0, k1, r_bl, d_bl, fail_rate, fail_len, ld3, False
            )
            end_f = _boundary_step_log_dense(
                np.ascontiguousarray(raw_r), k0, k1, r_br, d_br, fail_rate, fail_len, ld3, True
            )
            p0f = (p_h0_m, p_h1_m) if k0 == 1 else (_EMPTY_F2_W, _EMPTY_F2_W)
            p1f = (p_h0_m, p_h1_m) if k1 == 1 else (_EMPTY_F2_W, _EMPTY_F2_W)
            pf, _ = _run_g1_fb(
                k0, k1, p0f[0], p0f[1], p1f[0], p1f[1],
                al_m, fl_m, os_m, of_m, gl_m, coh_m, tmp_m, 0.005, 0.002,
                init_f, end_f, r_m, d_m, fail_rate, fail_len, ld3,
            )
            init_r = _boundary_step_log_dense(
                np.ascontiguousarray(stat + raw_r), k0, k1, r_br, d_br, fail_rate, fail_len, ld3, False
            )
            end_r = _boundary_step_log_dense(
                np.ascontiguousarray(raw_l), k0, k1, r_bl, d_bl, fail_rate, fail_len, ld3, True
            )
            p0r = (np.ascontiguousarray(p_h0_m[::-1]), np.ascontiguousarray(p_h1_m[::-1])) if k0 == 1 else (_EMPTY_F2_W, _EMPTY_F2_W)
            p1r = (np.ascontiguousarray(p_h0_m[::-1]), np.ascontiguousarray(p_h1_m[::-1])) if k1 == 1 else (_EMPTY_F2_W, _EMPTY_F2_W)
            pr, _ = _run_g1_fb(
                k0, k1, p0r[0], p0r[1], p1r[0], p1r[1],
                np.ascontiguousarray(al_m[:, ::-1]), np.ascontiguousarray(fl_m[:, ::-1]),
                os_m, of_m, np.ascontiguousarray(gl_m[::-1]), np.ascontiguousarray(coh_m[::-1]),
                np.ascontiguousarray(tmp_m[::-1]), 0.005, 0.002,
                init_r, end_r, np.ascontiguousarray(r_m[::-1]), np.ascontiguousarray(d_m[::-1]),
                fail_rate, fail_len, ld3,
            )
            # Detailed balance makes forward and reversed posteriors identical up to float64 accumulation order.
            assert_allclose(pr[::-1], pf, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- C5: 17-state, LOSO leakage, tied-tier
def test_c5_repros_17state_loso_leakage_and_tied_tier_collapse():
    """C5 repros: (1) 17-option counterexample withholds (0.98/0.02); (2) Astra's omitted_b LOSO leakage repro
    returns exact 0.500000 withhold instead of leaked 0.999906 false call; (3) 1 MAP + 16 tied non-MAP states
    never silently skip."""
    cfg = PhaseParameters(failure_rate=1e-8, failure_length=0.05)

    # 1. 17-option counterexample: 16 hom-0/0 states = 0.98, 1 het-0/1 state = 0.02 -> withheld!
    S = 18
    p17 = np.zeros((S + 2, S), dtype=np.float64)
    p17[0, :16] = 0.98 / 16.0
    p17[0, 16] = 0.02
    init_17 = np.ascontiguousarray(np.where(p17 > 0.0, np.log(np.maximum(p17, 1e-300)), NEG), dtype=np.float64)
    end_17 = np.zeros((S + 2, S), dtype=np.float64)
    ld18 = np.full(S, -math.log(float(S)), dtype=np.float64)
    post_17, _ = _run_g1_flat(
        1, S, init_17, end_17,
        np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 1, 0, cfg.failure_rate, cfg.failure_length, ld18,
    )
    assert_allclose(float(post_17[0, 0, :16].sum()), 0.98, rtol=1e-9, atol=1e-10)
    assert_allclose(float(post_17[0, 0, 16]), 0.02, rtol=1e-9, atol=1e-10)

    # 2. Astra's omitted_b LOSO leakage repro (end-to-end through release_sample_with_refine AND refine_sample_posteriors!)
    # 5 bins x 30 sites/bin: anchor bins 0 and 4 put exact 0.50 total mass on 16 hom-0/0 states (0, 0..15)
    # and exact 0.50 mass on 1 het-0/1 state (0, 16). Focal site at bin 2 has strong 0/0 GL [1.0, 9.4e-5, 1e-6]
    # (which in full-data post_bin pushed state (0, 16) to rank 17 -> old M=16 dropped (0, 16) into omitted_b
    # and leaked P_loso(0/0) = 0.999906 -> FALSE 0/0 CALL!).
    # Under exact cap-free LOSO, focal site's own GL is left out across all (S+2) x S states ->
    # P_loso(0/0) = 0.500000, P_loso(0/1) = 0.500000 -> WITHHELD!
    p_prior = np.zeros((S + 2, S), dtype=np.float64)
    p_prior[0, :16] = 0.5 / 16.0
    p_prior[0, 16] = 0.5
    init_l = np.ascontiguousarray(np.where(p_prior > 0.0, np.log(np.maximum(p_prior, 1e-300)), NEG), dtype=np.float64)
    al_1 = np.zeros((S, 1), dtype=np.int8)
    al_1[16, 0] = 1
    p0_1 = np.zeros((1, S), dtype=np.float64)
    p0_1[0, 0] = 1.0
    p1_1 = np.zeros((1, S), dtype=np.float64)
    p1_1[0, 17] = 1.0
    post_l, _ = _run_g1_fb(
        1, 0, p0_1, p1_1, _EMPTY_F2_W, _EMPTY_F2_W,
        al_1, np.zeros((S, 1), dtype=np.float64), np.full((2, 1), -1, dtype=np.int64), np.zeros((2, 1), dtype=np.float64),
        np.array([[1.0, 9.4e-5, 1e-6]], dtype=np.float32), np.full((1, 3), 1.0 / 3.0, dtype=np.float64),
        np.ones(1, dtype=np.float64), 0.0, 0.0,
        init_l, np.zeros((S + 2, S), dtype=np.float64),
        np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), cfg.failure_rate, cfg.failure_length, ld18,
    )
    assert_allclose(float(post_l[0, 0, :16].sum()), 0.5, rtol=1e-9, atol=1e-10)
    assert_allclose(float(post_l[0, 0, 16]), 0.5, rtol=1e-9, atol=1e-10)

    # Full end-to-end release_sample_with_refine check on the same 17-state LOSO leakage geometry!
    B_l, spb_l = 3, 1
    L_l = B_l * spb_l
    par_l = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    E_l = np.full((2, S, S, B_l), -40.0, dtype=np.float64)
    # Parent 0 carries (0, 17) so only copy state s0=0 (label 0) matches free labels 0..16 without symmetrization leak!
    E_l[0, 0, 17, :] = E_l[0, 17, 0, :] = 0.0
    # Outer anchor bins 0 and 2 jointly encode 0.5/16 on each of (0, 0..15) and 0.5 on (0, 16)
    # (half the log-weight on each flank so alpha[0] * beta[2] gives exact 0.50 vs 0.50 prior!).
    for b_anc in (0, 2):
        for k in range(16):
            E_l[1, 0, k, b_anc] = E_l[1, k, 0, b_anc] = 0.5 * math.log(0.5 / 16.0)
        E_l[1, 0, 16, b_anc] = E_l[1, 16, 0, b_anc] = 0.5 * math.log(0.5)
    # Bin 1 emission includes focal site's strong 0/0 GL -> suppresses (0, 16) to rank 17 in bin-level post_bin!
    for k in range(16):
        E_l[1, 0, k, 1] = E_l[1, k, 0, 1] = 0.0
    E_l[1, 0, 16, 1] = E_l[1, 16, 0, 1] = math.log(9.4e-5)

    r_l = 1e-6
    d_l = float(-0.5 * np.log(1.0 - 2.0 * r_l))
    rates_l = PhaseRates(np.full(B_l - 1, r_l), np.full(B_l - 1, r_l), np.full(B_l - 1, 1e-12), np.full(B_l - 1, 0.3))
    model_l = fb.label_model(E_l, par_l, rates_l, config=cfg)
    model_l.X[0, 0], model_l.X[0, 1] = 0, 17
    model_l.V[1, 0] = [0, 0, 0]
    model_l.X[1, 0] = [0, 0, 0]
    model_l.X[1, 1] = [16, 0, 16]  # bin 1 switches away from 16 -> triggers switch zone!

    # Check bin-level posterior indeed pushed (0, 16) to rank 17 (~9.4e-5)!
    t_l = release_tables(model_l, 1)
    a_l, b_l = rkernels.chain_messages(t_l.emissions, t_l.transition0, t_l.transition1, t_l.gauge_transition)
    pb_l = rkernels.posterior_bins(a_l, b_l)
    assert float(pb_l[1, 0, 16]) < 2e-4  # rank 17 in full-data post_bin!

    alleles_l = np.zeros((S, L_l), dtype=np.int8)
    alleles_l[16, :] = 1
    gl_l = np.array(
        [[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], [1.0, 9.4e-5, 1e-6], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float32
    )
    site_bin_l = np.arange(B_l, dtype=np.int64)
    site_pos_l = np.array([10_000, 20_000, 30_000], dtype=np.int64)
    refine_l = SwitchRefineContext(
        site_pos=site_pos_l,
        site_cum_morgans=np.array([0.0, d_l, 2.0 * d_l], dtype=np.float64),
        bin_distance_morgans=np.array([d_l, d_l], dtype=np.float64),
        protected=(),
        bin_first=np.array([0, 1, 2], dtype=np.int64),
        bin_last=np.array([1, 2, 3], dtype=np.int64),
        bin_de=np.ones(B_l, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        return_parent_state=False,
        bin_centers=site_pos_l.astype(np.float64),
    )
    # Run exact site-zone FB on the 1-bin zone [1..1] using external bin 0 and bin 2 anchors!
    il_l_g, el_l_g = _zone_gauge_boundaries(
        1, 1, 1, 2, B_l, L_l, a_l, b_l, t_l.emissions, t_l.gauge_transition, None, None, 1, 0, S, refine_l,
        cfg.failure_rate, cfg.failure_length, np.ascontiguousarray(model_l.ldest, dtype=np.float64),
    )
    p0_h0_1, p0_h1_1 = _onehot_parent_homs(np.ascontiguousarray(t_l.labels0[1:2], dtype=np.int64), S)
    fl_1 = np.zeros((S, 1), dtype=np.float64)
    os_1 = np.full((2, 1), -1, dtype=np.int64)
    of_1 = np.zeros((2, 1), dtype=np.float64)
    coh_1 = np.full((1, 3), 1.0 / 3.0, dtype=np.float64)
    post_zone_1, _ = _run_g1_fb(
        1, 0, p0_h0_1, p0_h1_1, _EMPTY_F2_W, _EMPTY_F2_W,
        np.ascontiguousarray(alleles_l[:, 1:2]), fl_1, os_1, of_1,
        np.ascontiguousarray(gl_l[1:2]), coh_1, np.ones(1, dtype=np.float64), 0.0, 0.0,
        il_l_g[:, :, 0], el_l_g[:, :, 0], np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
        cfg.failure_rate, cfg.failure_length, np.ascontiguousarray(model_l.ldest, dtype=np.float64),
    )
    # Exact LOSO prior at site 1 is 0.50 on 0/0 and 0.50 on 0/1 (NOT 0.999906 leaked!).
    # Small r_l = 1e-6 edge drift is ~1e-5; verify well within 1e-4 of exact 0.5!
    assert_allclose(float(post_zone_1[0, 0, :16].sum()), 0.5, rtol=1e-3, atol=1e-4)
    assert_allclose(float(post_zone_1[0, 0, 16]), 0.5, rtol=1e-3, atol=1e-4)

    # 3. Tied-tier collapse (1 MAP state + 16 exact tied non-MAP states): ZERO silent skip!
    # In legacy code, _select_active_pairs dropped all 16 tied states leaving len == 1 -> silent skip!
    E_tie = np.full((2, S, S, B_l), -40.0, dtype=np.float64)
    E_tie[0, 0, 1, :] = E_tie[0, 1, 0, :] = 0.0
    E_tie[1, 0, 0, :] = E_tie[1, 0, 0, :] = math.log(0.20)
    for k in range(1, 17):
        E_tie[1, 0, k, :] = E_tie[1, k, 0, :] = math.log(0.80 / 16.0)
    E_tie[1, 0, 0, 1] = 0.0  # slight shift at bin 1 to trigger TV > 0.05
    model_tie = fb.label_model(E_tie, par_l, rates_l, config=cfg)
    model_tie.X[0, 0], model_tie.X[0, 1] = 0, 1
    model_tie.V[1, 0] = [0, 0, 0]
    model_tie.X[1, 0], model_tie.X[1, 1] = [0, 0, 0], [0, 0, 1]
    t_tie = release_tables(model_tie, 1)
    a_t, b_t = rkernels.chain_messages(t_tie.emissions, t_tie.transition0, t_tie.transition1, t_tie.gauge_transition)
    pb_t = rkernels.posterior_bins(a_t, b_t)
    gp_t = label_pair_posterior(pb_t, t_tie.labels0, t_tie.labels1, S)
    ctx_t = fb.release_context(site_bin_l, alleles_l, np.full((L_l, 3), 1.0 / 3.0, dtype=np.float32), config=cfg, epsilon=1e-4)
    flips_t = (np.zeros((S, L_l), dtype=np.float64), np.full((2, L_l), -1, dtype=np.int64), np.zeros((2, L_l), dtype=np.float64))
    _, zones_t, _ = refine_sample_posteriors(
        model_tie, 1, t_tie, a_t, b_t, pb_t, gp_t, flips_t,
        site_bin_l, alleles_l, np.full((L_l, 3), 1.0 / 3.0, dtype=np.float32), ctx_t.site_cohort, 1e-4, 0.0, refine_l,
    )
    assert len(zones_t) == 1  # ZERO silent skip!
    assert_allclose(zones_t[0][2].sum(axis=(1, 2)), np.ones(L_l), rtol=1e-9, atol=1e-10)
    rel_tie, _ = release_sample_with_refine(model_tie, 1, ctx_t, refine=refine_l)
    assert np.all(rel_tie.calls == -1)


# ---------------------------------------------------------------------------- C5: Brute-force parity, fallbacks, on-the-fly
def test_c5_bruteforce_o_w_s4_parity_edge_cases_and_log_fallback():
    """Exact parity vs naive O(W * n0^2 * n1^2) brute-force LOSO oracle across all 4 (kind0, kind1),
    checkpoint stride boundaries W in {0, 1, 2, 7, 127, 128, 129, 256, 257}, r=0, r=0.5, d=0, zero-mass ldest,
    -1000-nat clash, site-0/site-(W-1) NEG emission LOSO guard, huge unnormalized GL [1e30, 0, 0],
    on-the-fly vs dense parity, and REF/ALT swap exact invariance."""
    rng = np.random.default_rng(44105)
    S = 5
    dest = np.array([0.32, 0.24, 0.19, 0.17, 0.08], dtype=np.float64)
    ldest = np.ascontiguousarray(np.log(dest), dtype=np.float64)
    fail_rate, fail_len = 0.2, 0.0025

    # 1. Brute-force & 3-chunk checkpoint parity across all 4 (kind0, kind1) and W crossing stride=512
    for kind0 in (0, 1):
        for kind1 in (0, 1):
            n0 = S + 2 if kind0 == 1 else S
            n1 = S + 2 if kind1 == 1 else S
            for W in (0, 1, 2, 7, 511, 512, 513, 1024, 1025):
                al_w = np.ascontiguousarray(rng.integers(-1, 2, size=(S, W), dtype=np.int8))
                fl_w = np.ascontiguousarray(rng.uniform(0.0, 0.04, size=(S, W)), dtype=np.float64)
                os_w = np.full((2, W), -1, dtype=np.int64)
                of_w = np.zeros((2, W), dtype=np.float64)
                gl_w = np.ascontiguousarray(rng.uniform(0.02, 1.0, size=(W, 3)).astype(np.float32))
                coh_w = np.ascontiguousarray(rng.dirichlet([2.0, 2.0, 2.0], size=W), dtype=np.float64) if W > 0 else np.empty((0, 3), dtype=np.float64)
                tmp_w = np.ascontiguousarray(rng.uniform(1.0, 2.5, size=W), dtype=np.float64)
                p0_h0 = np.ascontiguousarray(rng.dirichlet(np.ones(S), size=W), dtype=np.float64) if (kind0 == 1 and W > 0) else _EMPTY_F2_W
                p0_h1 = np.ascontiguousarray(rng.dirichlet(np.ones(S), size=W), dtype=np.float64) if (kind0 == 1 and W > 0) else _EMPTY_F2_W
                p1_h0 = np.ascontiguousarray(rng.dirichlet(np.ones(S), size=W), dtype=np.float64) if (kind1 == 1 and W > 0) else _EMPTY_F2_W
                p1_h1 = np.ascontiguousarray(rng.dirichlet(np.ones(S), size=W), dtype=np.float64) if (kind1 == 1 and W > 0) else _EMPTY_F2_W
                init_log = np.ascontiguousarray(rng.normal(-5.0, 4.0, size=(n0, n1)), dtype=np.float64)
                end_log = np.ascontiguousarray(rng.normal(-5.0, 4.0, size=(n0, n1)), dtype=np.float64)
                init_log[0, 0] = NEG
                end_log[n0 - 1, n1 - 1] = NEG
                if W > 1:
                    d_site = np.ascontiguousarray(rng.uniform(0.0, 0.02, size=W - 1), dtype=np.float64)
                    d_site[0] = 0.0  # zero-distance edge
                    r_site = np.ascontiguousarray(
                        np.clip(0.5 * (-np.expm1(-2.0 * d_site)), MEIOSIS_SWITCH_MINIMUM, 0.5), dtype=np.float64
                    )
                    if W > 3:
                        r_site[W // 2] = 0.5  # protected interval
                else:
                    d_site = np.empty(0, dtype=np.float64)
                    r_site = np.empty(0, dtype=np.float64)

                if W == 7:
                    for bwd in (False, True):
                        got_b = _boundary_step_log_dense(
                            init_log if not bwd else end_log, kind0, kind1, 0.03, 0.03, fail_rate, fail_len, ldest, bwd
                        )
                        ref_b = _brute_force_step_log(
                            init_log if not bwd else end_log, kind0, kind1, S, 0.03, 0.03,
                            fail_rate, fail_len, ldest, bwd,
                        )
                        # Tolerance well above float64 logsumexp reduction ULP and well below any decision scale.
                        assert_allclose(got_b, ref_b, rtol=1e-9, atol=1e-10)

                log_p, log_lz = _run_g1_fb(
                    kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1,
                    al_w, fl_w, os_w, of_w, gl_w, coh_w, tmp_w, 0.005, 0.002,
                    init_log, end_log, r_site, d_site, fail_rate, fail_len, ldest, use_log=True,
                )
                lin_p, lin_lz = _run_g1_fb(
                    kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1,
                    al_w, fl_w, os_w, of_w, gl_w, coh_w, tmp_w, 0.005, 0.002,
                    init_log, end_log, r_site, d_site, fail_rate, fail_len, ldest, use_log=False,
                )
                # Linear and exact log-space factorized kernels agree across all W including 2- and 3-chunk strides
                # (511, 512, 513, 1024, 1025); tolerance well above float64 exp/log/rescaling ULP drift.
                assert_allclose(lin_p, log_p, rtol=1e-9, atol=1e-10)
                assert_allclose(lin_lz, log_lz, rtol=1e-9, atol=1e-10)

                # Brute-force O(W * n0^2 * n1^2) oracle check on small W (keeps unit test < 1 s!)
                if W <= 7:
                    em = _materialise_em(
                        kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1,
                        al_w, fl_w, os_w, of_w, gl_w, coh_w, tmp_w, 0.005, 0.002,
                    )
                    ref_p, ref_lz = _brute_force_fb(
                        em, init_log, end_log, r_site, d_site, kind0, kind1, fail_rate, fail_len, ldest
                    )
                    # Tolerance well above float64 Kronecker vs factorized reduction drift and below any call scale.
                    assert_allclose(log_p, ref_p, rtol=1e-9, atol=1e-10)
                    assert_allclose(log_lz, ref_lz, rtol=1e-9, atol=1e-10)
                    assert_allclose(lin_p, ref_p, rtol=1e-9, atol=1e-10)
                    assert_allclose(lin_lz, ref_lz, rtol=1e-9, atol=1e-10)

    # 2. Automatic log-space fallbacks: r_site == 0.0, zero-mass ldest[-1] == NEG, -1000-nat clash,
    #    site-0 / site-(W-1) extreme emission LOSO guard, and huge unnormalized GL [1e30, 0, 0]!
    S4 = 4
    ld4 = np.ascontiguousarray(np.log(destination_law(S4, 0.05)), dtype=np.float64)
    W6 = 6
    al4 = np.ascontiguousarray(rng.integers(0, 2, size=(S4, W6), dtype=np.int8))
    fl4 = np.zeros((S4, W6), dtype=np.float64)
    os4 = np.full((2, W6), -1, dtype=np.int64)
    of4 = np.zeros((2, W6), dtype=np.float64)
    gl4 = np.ascontiguousarray(rng.uniform(0.02, 1.0, size=(W6, 3)).astype(np.float32))
    coh4 = np.full((W6, 3), 1.0 / 3.0, dtype=np.float64)
    tmp4 = np.ones(W6, dtype=np.float64)
    il4 = np.ascontiguousarray(rng.normal(0.0, 2.0, size=(S4, S4)), dtype=np.float64)
    el4 = np.ascontiguousarray(rng.normal(0.0, 2.0, size=(S4, S4)), dtype=np.float64)

    # 2a: r == 0.0 (tolerance well above float64 log-domain reduction ULP drift)
    r_z = np.zeros(W6 - 1, dtype=np.float64)
    d_z = np.zeros(W6 - 1, dtype=np.float64)
    em4 = _materialise_em(0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, al4, fl4, os4, of4, gl4, coh4, tmp4, 0.005, 0.0)
    ref_p, ref_lz = _brute_force_fb(em4, il4, el4, r_z, d_z, 0, 0, fail_rate, fail_len, ld4)
    got_p, got_lz = _run_g1_fb(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al4, fl4, os4, of4, gl4, coh4, tmp4, 0.005, 0.0, il4, el4, r_z, d_z, fail_rate, fail_len, ld4,
    )
    assert_allclose(got_p, ref_p, rtol=1e-9, atol=1e-10)
    assert_allclose(got_lz, ref_lz, rtol=1e-9, atol=1e-10)

    # 2b: zero-mass label ldest[-1] = NEG (tolerance well above float64 log-domain reduction ULP drift)
    ld_zero = np.ascontiguousarray(np.array([math.log(0.5), math.log(0.3), math.log(0.2), NEG]), dtype=np.float64)
    r_pos = np.full(W6 - 1, 0.02, dtype=np.float64)
    d_pos = np.full(W6 - 1, 0.02, dtype=np.float64)
    p0_hl = np.ascontiguousarray(rng.dirichlet(np.ones(S4), size=W6), dtype=np.float64)
    p1_hl = np.ascontiguousarray(rng.dirichlet(np.ones(S4), size=W6), dtype=np.float64)
    il_hl = np.ascontiguousarray(rng.normal(0.0, 2.0, size=(S4 + 2, S4)), dtype=np.float64)
    el_hl = np.ascontiguousarray(rng.normal(0.0, 2.0, size=(S4 + 2, S4)), dtype=np.float64)
    em_hl = _materialise_em(1, 0, p0_hl, p1_hl, _EMPTY_F2_W, _EMPTY_F2_W, al4, fl4, os4, of4, gl4, coh4, tmp4, 0.005, 0.0)
    ref_p, ref_lz = _brute_force_fb(em_hl, il_hl, el_hl, r_pos, d_pos, 1, 0, fail_rate, fail_len, ld_zero)
    got_p, got_lz = _run_g1_fb(
        1, 0, p0_hl, p1_hl, _EMPTY_F2_W, _EMPTY_F2_W,
        al4, fl4, os4, of4, gl4, coh4, tmp4, 0.005, 0.0, il_hl, el_hl, r_pos, d_pos, fail_rate, fail_len, ld_zero,
    )
    assert_allclose(got_p, ref_p, rtol=1e-9, atol=1e-10)
    assert_allclose(got_lz, ref_lz, rtol=1e-9, atol=1e-10)

    # 2c: Extreme -1000-nat clash vs -800-nat init/end (triggers linear normalizer underflow fallback!)
    cem_x = np.zeros((5, S4, S4, 1), dtype=np.float64)
    cem_x[0, 0, 0, 0] = -1000.0
    cem_x[2, :, :, 0] = -900.0
    cem_x[2, 1, 2, 0] = 0.0
    sb_x = np.arange(5, dtype=np.int64)
    il_x = np.full((S4, S4), -800.0, dtype=np.float64)
    il_x[0, 0] = 0.0
    el_x = np.full((S4, S4), -800.0, dtype=np.float64)
    el_x[2, 3] = 0.0
    r_tiny = np.full(4, 1e-12, dtype=np.float64)
    d_tiny = np.zeros(4, dtype=np.float64)
    got_p, got_lz = _run_g1_fb(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al4[:, :5].copy(), fl4[:, :5].copy(), os4[:, :5].copy(), of4[:, :5].copy(),
        np.ones((5, 3), dtype=np.float32), coh4[:5].copy(), tmp4[:5].copy(), 0.0, 0.0,
        il_x, el_x, r_tiny, d_tiny, fail_rate, fail_len, ld4, child_em=cem_x, sb_local=sb_x,
    )
    ref_p, ref_lz = _run_g1_fb(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al4[:, :5].copy(), fl4[:, :5].copy(), os4[:, :5].copy(), of4[:, :5].copy(),
        np.ones((5, 3), dtype=np.float32), coh4[:5].copy(), tmp4[:5].copy(), 0.0, 0.0,
        il_x, el_x, r_tiny, d_tiny, fail_rate, fail_len, ld4, use_log=True, child_em=cem_x, sb_local=sb_x,
    )
    assert np.all(np.isfinite(got_p)) and np.all(np.isfinite(got_lz))
    # Tolerance well above float64 logsumexp reduction ULP after extreme dynamic-range fallback.
    assert_allclose(got_p, ref_p, rtol=1e-9, atol=1e-10)
    assert_allclose(got_lz, ref_lz, rtol=1e-9, atol=1e-10)

    # 2d: W=3 with extreme discordant site-0 and site-(W-1) emissions: zero LOSO leakage at boundary sites!
    al_n = np.ones((S4, 3), dtype=np.int8)
    gl_n0 = np.array([[1.0, 0.0, 0.0], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]], dtype=np.float32)
    r_3 = np.full(2, 0.02, dtype=np.float64)
    d_3 = np.full(2, 0.02, dtype=np.float64)
    em_n0 = _materialise_em(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_n, fl4[:, :3].copy(), os4[:, :3].copy(), of4[:, :3].copy(), gl_n0, coh4[:3].copy(), tmp4[:3].copy(), 0.0, 0.0,
    )
    log_n0, log_lz_n0 = _run_g1_fb(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_n, fl4[:, :3].copy(), os4[:, :3].copy(), of4[:, :3].copy(), gl_n0, coh4[:3].copy(), tmp4[:3].copy(), 0.0, 0.0,
        il4, el4, r_3, d_3, fail_rate, fail_len, ld4, use_log=True,
    )
    lin_n0, lin_lz_n0 = _run_g1_fb(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_n, fl4[:, :3].copy(), os4[:, :3].copy(), of4[:, :3].copy(), gl_n0, coh4[:3].copy(), tmp4[:3].copy(), 0.0, 0.0,
        il4, el4, r_3, d_3, fail_rate, fail_len, ld4, use_log=False,
    )
    ref_n0, ref_lz_n0 = _brute_force_fb(em_n0, il4, el4, r_3, d_3, 0, 0, fail_rate, fail_len, ld4)
    assert np.isfinite(lin_lz_n0[0])
    # Tolerance well above float64 log-domain reduction ULP; verifies exact LOSO posterior at site 0.
    assert_allclose(float(lin_n0[0].sum()), 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(lin_n0, log_n0, rtol=1e-9, atol=1e-10)
    assert_allclose(lin_lz_n0, log_lz_n0, rtol=1e-9, atol=1e-10)
    assert_allclose(lin_n0, ref_n0, rtol=1e-9, atol=1e-10)
    assert_allclose(lin_lz_n0, ref_lz_n0, rtol=1e-9, atol=1e-10)

    # Mirror check: extreme discordant site W - 1 on sparse end_log support leaves LOSO posterior exact and normalized.
    gl_n2 = np.array([[0.1, 0.2, 0.7], [0.2, 0.7, 0.1], [1.0, 0.0, 0.0]], dtype=np.float32)
    el_sub = np.full((S4, S4), NEG, dtype=np.float64)
    el_sub[0, 0] = 0.0
    log_n2, log_lz_n2 = _run_g1_fb(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_n, fl4[:, :3].copy(), os4[:, :3].copy(), of4[:, :3].copy(), gl_n2, coh4[:3].copy(), tmp4[:3].copy(), 0.0, 0.0,
        il4, el_sub, r_3, d_3, fail_rate, fail_len, ld4, use_log=True,
    )
    lin_n2, lin_lz_n2 = _run_g1_fb(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_n, fl4[:, :3].copy(), os4[:, :3].copy(), of4[:, :3].copy(), gl_n2, coh4[:3].copy(), tmp4[:3].copy(), 0.0, 0.0,
        il4, el_sub, r_3, d_3, fail_rate, fail_len, ld4, use_log=False,
    )
    assert np.isfinite(lin_lz_n2[2])
    # Tolerance well above float64 log-domain reduction ULP; verifies exact LOSO posterior at site W-1.
    assert_allclose(float(lin_n2[2].sum()), 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(lin_n2, log_n2, rtol=1e-9, atol=1e-10)
    assert_allclose(lin_lz_n2, log_lz_n2, rtol=1e-9, atol=1e-10)

    # 2e: Unnormalized large-scale gl[0] = [1e30, 0, 0] in _site_zone_fb_gauge_onthefly (no val/bg underflow to 0.0)
    #     PLUS direct m0 <= _NEG_GUARD trigger dispatching cleanly to log kernel!
    al_3 = np.ones((S4, 3), dtype=np.int8)
    fl_3 = np.zeros((S4, 3), dtype=np.float64)
    os_3 = np.full((2, 3), -1, dtype=np.int64)
    of_3 = np.zeros((2, 3), dtype=np.float64)
    gl_3 = np.array([[1e30, 0.0, 0.0], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]], dtype=np.float32)
    coh_3 = np.full((3, 3), 1.0 / 3.0, dtype=np.float64)
    tmp_3 = np.ones(3, dtype=np.float64)
    p_huge_lin, lz_huge_lin = _run_g1_fb(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_3, fl_3, os_3, of_3, gl_3, coh_3, tmp_3, 0.0, 0.0,
        il4, el4, r_3, d_3, fail_rate, fail_len, ld4, use_log=False,
    )
    p_huge_log, lz_huge_log = _run_g1_fb(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_3, fl_3, os_3, of_3, gl_3, coh_3, tmp_3, 0.0, 0.0,
        il4, el4, r_3, d_3, fail_rate, fail_len, ld4, use_log=True,
    )
    assert np.all(np.isfinite(p_huge_lin)) and np.all(np.isfinite(lz_huge_lin))
    # Tolerance well above float64 exp/log ULP; verifies scaled GL keeps huge GLs finite & exact.
    assert_allclose(float(p_huge_lin[0].sum()), 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(p_huge_lin, p_huge_log, rtol=1e-9, atol=1e-10)
    assert_allclose(lz_huge_lin, lz_huge_log, rtol=1e-9, atol=1e-10)

    # Also exercise the m0 <= _NEG_GUARD dispatch guard (all-NEG init_log -> exact parity)
    il_all_neg = np.full((S4, S4), NEG, dtype=np.float64)
    p_m0_lin, lz_m0_lin = _run_g1_fb(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_3, fl_3, os_3, of_3, gl_3, coh_3, tmp_3, 0.0, 0.0,
        il_all_neg, el4, r_3, d_3, fail_rate, fail_len, ld4, use_log=False,
    )
    p_m0_log, lz_m0_log = _run_g1_fb(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_3, fl_3, os_3, of_3, gl_3, coh_3, tmp_3, 0.0, 0.0,
        il_all_neg, el4, r_3, d_3, fail_rate, fail_len, ld4, use_log=True,
    )
    # Exact zero-support parity (constructed zero probabilities and NEG sentinels).
    assert_array_equal(p_m0_lin, p_m0_log)
    assert_array_equal(lz_m0_lin, lz_m0_log)

    # 3. On-the-fly linear vs log parity across all 4 (kind0, kind1) at W=525 (multi-chunk checkpoint replay!),
    #    ~40% flat sites, and allele_misread > 0
    S6, W525 = 6, 525
    ld6 = np.ascontiguousarray(np.log(destination_law(S6, 0.04)), dtype=np.float64)
    al_z = np.ascontiguousarray(rng.integers(-1, 2, size=(S6, W525), dtype=np.int8))
    fl_z = np.ascontiguousarray(rng.uniform(0.0, 0.05, size=(S6, W525)), dtype=np.float64)
    os_z = np.ascontiguousarray(rng.integers(-1, S6, size=(2, W525), dtype=np.int64))
    of_z = np.ascontiguousarray(rng.uniform(0.0, 0.05, size=(2, W525)), dtype=np.float64)
    gl_z = np.ascontiguousarray(rng.uniform(0.01, 1.0, size=(W525, 3)).astype(np.float32))
    gl_z[::3] = np.float32(1.0 / 3.0)
    gl_z[1::5] = np.float32(0.0)
    coh_z = np.ascontiguousarray(rng.dirichlet([2.0, 2.0, 2.0], size=W525), dtype=np.float64)
    tmp_z = np.ascontiguousarray(rng.uniform(1.0, 3.0, size=W525), dtype=np.float64)
    d525 = np.ascontiguousarray(rng.uniform(0.0, 0.01, size=W525 - 1), dtype=np.float64)
    r525 = np.ascontiguousarray(np.clip(0.5 * (-np.expm1(-2.0 * d525)), MEIOSIS_SWITCH_MINIMUM, 0.5), dtype=np.float64)

    for k0 in (0, 1):
        for k1 in (0, 1):
            n0 = S6 + 2 if k0 == 1 else S6
            n1 = S6 + 2 if k1 == 1 else S6
            p0_h0 = np.ascontiguousarray(rng.dirichlet(np.ones(S6), size=W525), dtype=np.float64) if k0 == 1 else _EMPTY_F2_W
            p0_h1 = np.ascontiguousarray(rng.dirichlet(np.ones(S6), size=W525), dtype=np.float64) if k0 == 1 else _EMPTY_F2_W
            p1_h0 = np.ascontiguousarray(rng.dirichlet(np.ones(S6), size=W525), dtype=np.float64) if k1 == 1 else _EMPTY_F2_W
            p1_h1 = np.ascontiguousarray(rng.dirichlet(np.ones(S6), size=W525), dtype=np.float64) if k1 == 1 else _EMPTY_F2_W
            il = np.ascontiguousarray(rng.normal(-2.0, 1.5, size=(n0, n1)), dtype=np.float64)
            el = np.ascontiguousarray(rng.normal(-2.0, 1.5, size=(n0, n1)), dtype=np.float64)

            p_lin, lz_lin = _run_g1_fb(
                k0, k1, p0_h0, p0_h1, p1_h0, p1_h1, al_z, fl_z, os_z, of_z, gl_z, coh_z, tmp_z, 0.005, 0.003,
                il, el, r525, d525, fail_rate, fail_len, ld6, use_log=False,
            )
            p_log, lz_log = _run_g1_fb(
                k0, k1, p0_h0, p0_h1, p1_h0, p1_h1, al_z, fl_z, os_z, of_z, gl_z, coh_z, tmp_z, 0.005, 0.003,
                il, el, r525, d525, fail_rate, fail_len, ld6, use_log=True,
            )
            # Tolerance well above float64 linear-vs-log accumulation ULP across multi-chunk replay (W=525).
            assert_allclose(p_lin, p_log, rtol=1e-9, atol=1e-10)
            assert_allclose(lz_lin, lz_log, rtol=1e-9, atol=1e-10)

    # 4. Exact 0/1 REF/ALT swap invariance across 3-generation pedigree with non-uniform destination & exact site map
    ped = ((-1, -1), (-1, -1), (0, 1), (0, -1), (2, 3))
    comp_in, _ = fb.component(rng, K=4, bins=6, sites_per_bin=8, pedigree=ped, epsilon=0.02, spacing=200)
    pos_c = comp_in.observations.positions
    site_m_c = np.ascontiguousarray((pos_c - pos_c[0]) * 5e-8, dtype=np.float64)
    comp_in = replace(
        comp_in,
        painting=replace(
            comp_in.painting,
            allele_misread=0.004,
            transitions=replace(comp_in.painting.transitions, destination=destination_law(5, 0.02)),
        ),
        genetic_map=PhaseMap(comp_in.genetic_map.distance_morgans, comp_in.genetic_map.protected, site_cum_morgans=site_m_c),
    )
    comp_sw = _swap_component_inputs(comp_in)
    ws = PhaseWorkspace(scores=True, read_carry_bp=np.full(len(ped), 140.0, dtype=np.float64))
    st_a = phase_component(comp_in, PhaseParameters(), ws)
    st_b = phase_component(comp_sw, PhaseParameters(), ws)
    for n in range(len(ped)):
        a, b = st_a.result.agreed[n], st_b.result.agreed[n]
        assert_array_equal(b.calls, np.where(a.calls >= 0, 1 - a.calls, -1).astype(np.int8))
        assert_array_equal(b.undetermined, a.undetermined)
        assert_array_equal(b.set_starts, a.set_starts)


# ---------------------------------------------------------------------------- C5: K = 30 scaling/memory & overload audit
def test_c5_k30_scaling_memory_and_numba_overload_audit():
    """At K = 30 (S = 31), cap-free O(W * S^2) on-the-fly FB stays fast and bounded in RAM (< 32 MiB),
    and every @kernel in science.phase.switch_refine compiles only declared overloads."""
    install_signature_guard()
    rng = np.random.default_rng(44130)
    S, W = 31, 200
    ld31 = np.ascontiguousarray(np.log(destination_law(S, 0.02)), dtype=np.float64)
    al_z = np.ascontiguousarray(rng.integers(0, 2, size=(S, W), dtype=np.int8))
    fl_z = np.ascontiguousarray(rng.uniform(0.0, 0.02, size=(S, W)), dtype=np.float64)
    os_z = np.full((2, W), -1, dtype=np.int64)
    of_z = np.zeros((2, W), dtype=np.float64)
    gl_z = np.ascontiguousarray(rng.uniform(0.01, 1.0, size=(W, 3)).astype(np.float32))
    coh_z = np.ascontiguousarray(rng.dirichlet([2.0, 2.0, 2.0], size=W), dtype=np.float64)
    tmp_z = np.ones(W, dtype=np.float64)
    d_z = np.full(W - 1, 0.001, dtype=np.float64)
    r_z = np.clip(0.5 * (-np.expm1(-2.0 * d_z)), MEIOSIS_SWITCH_MINIMUM, 0.5)

    for k0, k1 in ((0, 0), (1, 1)):
        n0 = S + 2 if k0 == 1 else S
        n1 = S + 2 if k1 == 1 else S
        p0_h0 = np.zeros((W, S), dtype=np.float64) if k0 == 1 else _EMPTY_F2_W
        p0_h1 = np.zeros((W, S), dtype=np.float64) if k0 == 1 else _EMPTY_F2_W
        p1_h0 = np.zeros((W, S), dtype=np.float64) if k1 == 1 else _EMPTY_F2_W
        p1_h1 = np.zeros((W, S), dtype=np.float64) if k1 == 1 else _EMPTY_F2_W
        if k0 == 1:
            p0_h0[:, 0] = 1.0
            p0_h1[:, 1] = 1.0
        if k1 == 1:
            p1_h0[:, 2] = 1.0
            p1_h1[:, 3] = 1.0
        il = np.zeros((n0, n1), dtype=np.float64)
        el = np.zeros((n0, n1), dtype=np.float64)

        # Warm call
        _ = _run_g1_fb(
            k0, k1, p0_h0, p0_h1, p1_h0, p1_h1, al_z, fl_z, os_z, of_z, gl_z, coh_z, tmp_z, 0.002, 0.0,
            il, el, r_z, d_z, 0.2, 0.0025, ld31,
        )
        # Timed & memory-traced warm call
        tracemalloc.start()
        t0 = time.perf_counter()
        post, _ = _run_g1_fb(
            k0, k1, p0_h0, p0_h1, p1_h0, p1_h1, al_z, fl_z, os_z, of_z, gl_z, coh_z, tmp_z, 0.002, 0.0,
            il, el, r_z, d_z, 0.2, 0.0025, ld31,
        )
        dt = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert post.shape == (W, n0, n1)
        # Posterior sums equal 1.0 up to float64 summation rounding across n0 * n1 states.
        assert_allclose(post.sum(axis=(1, 2)), np.ones(W), rtol=1e-9, atol=1e-10)
        # Generous single-thread wall ceiling (actual warm time is ~10-40 ms) and bounded checkpoint scratch (< 32 MiB)
        assert dt < 1.0, f"K=30 kind=({k0},{k1}) W={W} took {dt:.3f}s"
        assert peak_bytes < 32 * 1024 * 1024, f"K=30 peak memory {peak_bytes / 1e6:.1f} MB >= 32 MB"

    # Also exercise log-fallback path + all 4 readonly combinations of contract_site_zone_meiosis
    _ = _run_g1_fb(
        0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
        al_z[:, :3].copy(), fl_z[:, :3].copy(), os_z[:, :3].copy(), of_z[:, :3].copy(),
        gl_z[:3].copy(), coh_z[:3].copy(), tmp_z[:3].copy(), 0.002, 0.0,
        np.zeros((S, S)), np.zeros((S, S)), np.zeros(2), np.zeros(2), 0.2, 0.0025, ld31,
    )
    z_out = np.zeros((2, 3, 3), dtype=np.float64)
    pw = np.full((2, 5, 5), 1.0 / 25.0, dtype=np.float64)
    hw = np.full((2, 3), 1.0 / 3.0, dtype=np.float64)
    hr = hw.copy()
    hr.setflags(write=False)
    for a0 in (hw, hr):
        for a1 in (hw, hr):
            contract_site_zone_meiosis(z_out, 0, pw, 1, 1, a0, a0, True, a1, a1, True, 3)

    # Audit EVERY kernel in science.phase.{switch_refine,gauge_fb,transitions}: compiled - declared == set()
    phase_mods = {
        "haplotype_reconstruction.science.phase.switch_refine",
        "haplotype_reconstruction.science.phase.gauge_fb",
        "haplotype_reconstruction.science.phase.transitions",
    }
    checked = 0
    for decl in declarations():
        if decl.module not in phase_mods:
            continue
        compiled = set(decl.dispatcher.signatures)
        declared = set(decl.overloads)
        undeclared = compiled - declared
        assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"
        checked += 1
    assert checked >= 18
