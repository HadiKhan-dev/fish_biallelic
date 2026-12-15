"""Unit tests for v4.45 phase component perf/RAM optimizations (A28-08, A28-10, A29-S03, theta_m) and ADV3-01."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.painting import TrackStatus
from haplotype_reconstruction.contracts.pedigree import ParentEdges
from haplotype_reconstruction.contracts.phase import (
    PhaseBins,
    PhaseComponentInputs,
    PhaseInputIdentities,
    PhaseMap,
    PhaseObservations,
    PhasePainting,
    PhaseRefit,
    PhaseStates,
    PhaseTransitions,
)
from haplotype_reconstruction.science.phase import component as comp_mod
from haplotype_reconstruction.science.phase.component import (
    PhaseWorkspace,
    _lazy_component_bin_design_effect,
    _release_arguments,
    _solve_models,
    component_bin_design_effect,
    component_emissions,
    phase_component,
    phase_contig,
)
from haplotype_reconstruction.science.phase.inputs import edge_rates
from haplotype_reconstruction.science.phase.junctions import JunctionInputs, _flanks_pinned, homologue_pinned
from haplotype_reconstruction.science.phase.model import LabelModel
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.stages.phase.records import PhaseMemo, decode_unit, encode_unit
from haplotype_reconstruction.store.container import CheckpointFile
from tests.methods.phase import _fp_builders as fb


def _zero_edge_component(rng, *, K: int = 3, bins: int = 8, sites_per_bin: int = 6):
    inputs, _ = fb.component(rng, K=K, bins=bins, sites_per_bin=sites_per_bin)
    empty_edges = replace(
        inputs.pedigree,
        parents=np.zeros(0, dtype=np.int64),
        children=np.zeros(0, dtype=np.int64),
        slots=np.zeros(0, dtype=np.int64),
    )
    return replace(inputs, pedigree=empty_edges)


@pytest.mark.method_unit("fp23")
def test_label_model_theta_m_property_preserves_phase_memo_codec(rng):
    """LabelModel.theta_m is a property (not an instance field), preserving PhaseMemo codec invariants and exact 0.5."""
    inputs, _ = fb.component(rng, K=3, bins=6, sites_per_bin=4)
    params = PhaseParameters()
    rates = edge_rates(inputs.painting, inputs.genetic_map, params)
    theta = rates.theta_m.copy()
    theta[2] = 0.5  # protected meiosis reset
    rates_prot = replace(rates, theta_m=theta)
    E = component_emissions(inputs)
    par = np.full((E.shape[0], 2), -1, dtype=np.int64)
    par[2, 0] = 0

    m0 = LabelModel(E, par, rates_prot.reset, rates_prot.theta_m, rates_prot.alpha, rates_prot.beta, params)
    m1 = LabelModel(
        E, par, rates_prot.reset, rates_prot.theta_m, rates_prot.alpha, rates_prot.beta, params, reverse=True
    )
    m0.solve()
    m1.solve()

    assert "theta_m" not in vars(m0)
    # exp(log(theta_m)) agrees to floating-point rounding; 0.5 is exact in IEEE-754.
    assert_allclose(m0.theta_m, rates_prot.theta_m, rtol=1e-9, atol=1e-10)
    assert float(m0.theta_m[2]) == 0.5

    payload = encode_unit((0, "solve"), ((m0, m1), par))
    (r0, r1), r_par = decode_unit((0, "solve"), payload)
    assert_array_equal(r_par, par)
    assert_allclose(r0.theta_m, rates_prot.theta_m, rtol=1e-9, atol=1e-10)
    assert_allclose(r1.theta_m, rates_prot.theta_m, rtol=1e-9, atol=1e-10)
    assert float(r0.theta_m[2]) == 0.5


@pytest.mark.method_unit("fp16")
def test_a28_08_lazy_bin_design_effect_parity_and_skips_quiet_samples(rng, monkeypatch):
    """A28-08: lazy per-sample design effect matches eager exactly and skips untouched samples/windows."""
    inputs, _ = fb.component(rng, K=3, bins=10, sites_per_bin=6)
    win_idx = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
    painted = replace(
        inputs.painting,
        transitions=replace(inputs.painting.transitions, site_correlation=0.5),
        window_index=win_idx,
    )
    inputs_corr = replace(inputs, painting=painted)
    eager = component_bin_design_effect(inputs_corr)

    calls = []
    orig_gather = comp_mod.gather_sites

    def counted_gather(*args, **kwargs):
        calls.append(args[-1])
        return orig_gather(*args, **kwargs)

    monkeypatch.setattr(comp_mod, "gather_sites", counted_gather)

    lazy = _lazy_component_bin_design_effect(inputs_corr)
    assert len(calls) == 0  # construction performs zero work

    # Querying a single bin of sample 0 touches only sample 0's ref window (1 gather call).
    idx_subset = np.array([2, 3], dtype=np.int64)
    val = lazy[0][idx_subset]
    assert len(calls) == 1
    assert_allclose(val, eager[0, idx_subset], rtol=1e-12, atol=1e-13)
    assert_array_equal(val, eager[0, idx_subset])  # exact same reference-window calculation

    # Re-querying the same window hits the cache (0 new gather calls).
    val_cached = lazy[0][2]
    assert len(calls) == 1
    assert float(val_cached) == float(eager[0, 2])

    # Empty index returns empty array with 0 gather calls on untouched sample 1.
    empty = lazy[1][np.zeros(0, dtype=np.int64)]
    assert empty.shape == (0,)
    assert len(calls) == 1

    # Full array materialization matches eager across all samples.
    for n in range(eager.shape[0]):
        assert_array_equal(np.asarray(lazy[n]), eager[n])

    # Zero site_correlation short-circuits to read-only ones with 0 gather calls.
    calls.clear()
    painted_zero = replace(painted, transitions=replace(painted.transitions, site_correlation=0.0))
    lazy_zero = _lazy_component_bin_design_effect(replace(inputs, painting=painted_zero))
    assert len(calls) == 0
    assert lazy_zero[0] is lazy_zero[1]
    assert not lazy_zero[0].flags.writeable
    assert_array_equal(lazy_zero[0][idx_subset], np.ones(2, dtype=np.float64))


def _synthetic_zero_edge_component(
    *,
    n_samples: int,
    n_bins: int,
    sites_per_bin: int,
    named_alleles: np.ndarray,
    gl: np.ndarray,
    reset: np.ndarray,
    destination: np.ndarray,
    dm: np.ndarray,
    mirror: bool = False,
) -> PhaseComponentInputs:
    C, L = named_alleles.shape
    S = C + 1
    assert L == n_bins * sites_per_bin
    if mirror:
        named_alleles = named_alleles[:, ::-1].copy()
        gl = gl[:, ::-1, :].copy()
        reset = reset[::-1].copy()
        dm = dm[::-1].copy()
    pos = np.arange(1, L + 1, dtype=np.int64) * 100
    starts = np.arange(n_bins, dtype=np.int64) * sites_per_bin
    stops = starts + sites_per_bin
    edges = np.empty(n_bins + 1, dtype=np.int64)
    edges[0] = pos[0]
    edges[-1] = pos[-1] + 1
    for b in range(1, n_bins):
        edges[b] = (pos[stops[b - 1] - 1] + pos[starts[b]] + 1) // 2
    centers = np.array([pos[starts[b] : stops[b]].mean() for b in range(n_bins)], dtype=np.float64)
    sample_ids = tuple(f"s{i}" for i in range(n_samples))
    obs = PhaseObservations(
        sample_ids=sample_ids,
        positions=pos,
        absolute_site_indices=np.arange(L, dtype=np.int64),
        likelihoods=gl.astype(np.float64),
        observed=np.ones((n_samples, L), dtype=np.bool_),
        excluded=np.zeros(n_samples, dtype=np.bool_),
        loo_frequencies=np.full((n_samples, L, 2), 0.25, dtype=np.float64),
    )
    states = PhaseStates(
        positions=pos,
        named_alleles=named_alleles.astype(np.int8),
        classes=tuple((c,) for c in range(C)),
        background_frequency=np.full(L, 0.5, dtype=np.float64),
        n_states=S,
    )
    bins = PhaseBins(starts=starts, stops=stops, centers=centers, edges=edges)
    trans = PhaseTransitions(
        reset=reset.astype(np.float64), destination=destination.astype(np.float64), site_correlation=0.0, switch_rate=1.0
    )
    labels = np.full((n_samples, 2, n_bins), -1, dtype=np.int32)
    classes = np.full((n_samples, 2, n_bins), -1, dtype=np.int32)
    status = np.full((n_samples, 2, n_bins), TrackStatus.SINGLETON_NAMED, dtype=np.uint8)
    painting = PhasePainting(
        sample_ids=sample_ids,
        panel_inference=named_alleles.astype(np.int8),
        states=states,
        bins=bins,
        transitions=trans,
        local_keys=np.tile(np.arange(S, dtype=np.int32), (n_bins, 1)),
        eligible=np.ones(n_samples, dtype=np.bool_),
        labels=labels,
        classes=classes,
        status=status,
        member_ids=np.zeros((n_samples, 2, n_bins), dtype=np.int32),
        member_sets=((),),
        packed_emissions=None,
        robustness_epsilon=1e-4,
        emission_log_floor=-20.0,
        window_index=np.zeros(n_bins, dtype=np.int64),
    )
    refit = PhaseRefit(
        positions=pos,
        inference=named_alleles.astype(np.int8),
        prior_ones=int((named_alleles == 1).sum()),
        prior_called=int((named_alleles >= 0).sum()),
    )
    ped = ParentEdges(
        sample_ids=sample_ids,
        parents=np.zeros(0, dtype=np.int64),
        children=np.zeros(0, dtype=np.int64),
        slots=np.zeros(0, dtype=np.int8),
        observed_parent_minimum=np.zeros(n_samples, dtype=np.int8),
        observed_parent_maximum=np.zeros(n_samples, dtype=np.int8),
    )
    pmap = PhaseMap(distance_morgans=dm.astype(np.float64), protected=())
    idents = PhaseInputIdentities("e", "p", "r", ped.identity, "m")
    return PhaseComponentInputs("chr1", 0, obs, painting, refit, ped, pmap, identities=idents)


@pytest.mark.method_unit("fp09")
def test_adv3_01_zero_edge_component_dual_solve_mirror_viterbi_tie_and_memo_resume(rng, tmp_path):
    """ADV3-01: 0-pedigree-edge component always runs both reverse=False and reverse=True solves, preserving
    chromosome-mirror symmetry on tied anchors, Viterbi tie-convention withholding, and PhaseMemo resume."""
    inputs = _zero_edge_component(rng, K=3, bins=7, sites_per_bin=6)
    params = PhaseParameters()
    E = component_emissions(inputs)
    rates = edge_rates(inputs.painting, inputs.genetic_map, params)

    models, parents = _solve_models(inputs, params, E, rates)
    assert models[0] is not models[1]
    assert models[0].reverse is False and models[1].reverse is True
    assert not np.any(parents >= 0)

    # Repro 1a: exact chromosome-mirror symmetry when bins 0 and 2 tie in _best_anchor (1 step passes tau_s, 2 fail).
    B1, spb1, N1 = 3, 4, 4
    L1 = B1 * spb1
    named1 = np.zeros((2, L1), dtype=np.int8)
    named1[1, :] = 1
    gl1 = np.full((N1, L1, 3), 1.0 / 3.0, dtype=np.float64)
    for b in (0, 2):
        gl1[:, b * spb1 : (b + 1) * spb1] = [1e-4, 1.0 - 2e-4, 1e-4]
    gl1[:, 1 * spb1 : 1 * spb1 + 2] = [1e-4, 1.0 - 2e-4, 1e-4]
    reset1 = np.full(B1 - 1, 0.055, dtype=np.float64)
    dest1 = np.array([0.49, 0.49, 0.02], dtype=np.float64)
    dm1 = np.full(B1 - 1, 0.01, dtype=np.float64)
    inp_fwd = _synthetic_zero_edge_component(
        n_samples=N1, n_bins=B1, sites_per_bin=spb1, named_alleles=named1, gl=gl1, reset=reset1, destination=dest1, dm=dm1, mirror=False
    )
    inp_rev = _synthetic_zero_edge_component(
        n_samples=N1, n_bins=B1, sites_per_bin=spb1, named_alleles=named1, gl=gl1, reset=reset1, destination=dest1, dm=dm1, mirror=True
    )
    st_fwd = phase_component(inp_fwd, params)
    st_rev = phase_component(inp_rev, params)
    br_fwd = tuple(sorted(set(st_fwd.result.releases[0][0].set_breaks) | set(st_fwd.result.releases[1][0].set_breaks)))
    br_rev_mapped = tuple(
        sorted(B1 - b for b in (set(st_rev.result.releases[0][0].set_breaks) | set(st_rev.result.releases[1][0].set_breaks)))
    )
    assert br_fwd == (1, 2)
    assert br_fwd == br_rev_mapped

    # Repro 1b: Viterbi tie convention independence — tied carriers assign to founder 1 (rev=False) vs founder 2 (rev=True),
    # so sample 4 site 0 gets [1, 1] under rev=False and [-1, -1] under rev=True, and agreed MUST withhold [-1, -1].
    B2, spb2, N2 = 2, 8, 5
    L2 = B2 * spb2
    named2 = np.array(
        [
            [0] * 8 + [0, 1] * 4,
            [1] * 8 + [0] * 8,
            [1] * 8 + [1] * 8,
            [0, 1] * 4 + [1, 0] * 4,
        ],
        dtype=np.int8,
    )
    gl2 = np.full((N2, L2, 3), 1.0 / 3.0, dtype=np.float64)
    for s in (0, 1, 2, 3):
        gl2[s, 0:8] = [1e-4, 1e-4, 1.0 - 2e-4]
    gl2[4, 0] = [0.05, 0.25, 0.70]
    gl2[4, 1:8] = [1e-4, 1e-4, 1.0 - 2e-4]
    gl2[4, 8:16] = [1.0 - 2e-4, 1e-4, 1e-4]
    inp_tie = _synthetic_zero_edge_component(
        n_samples=N2,
        n_bins=B2,
        sites_per_bin=spb2,
        named_alleles=named2,
        gl=gl2,
        reset=np.array([1e-5], dtype=np.float64),
        destination=np.array([0.24, 0.24, 0.24, 0.24, 0.04], dtype=np.float64),
        dm=np.array([0.001], dtype=np.float64),
    )
    st_tie = phase_component(inp_tie, params)
    assert_array_equal(st_tie.result.releases[0][4].calls[0], [1, 1])
    assert_array_equal(st_tie.result.releases[1][4].calls[0], [-1, -1])
    assert_array_equal(st_tie.result.agreed[4].calls[0], [-1, -1])

    # PhaseMemo pause/resume on a 0-edge component deduplicates shared E (SOLVED_SCHEMA=3) and matches direct exactly.
    expected = SimpleNamespace(identity="zero-edge-memo")
    ckpt = CheckpointFile(tmp_path / f"{inputs.contig}.ckpt", name=inputs.contig, kind="contig")

    class PausedRelease(RuntimeError):
        pass

    class PausingMemo(PhaseMemo):
        def save(self, unit, value):
            super().save(unit, value)
            if unit[1] == "release":
                raise PausedRelease

    interrupted = PausingMemo(ckpt, expected)
    with pytest.raises(PausedRelease):
        phase_component(inputs, params, PhaseWorkspace(memo=interrupted, release_batch=interrupted.batch))

    resume = PhaseMemo(ckpt, expected)
    restored_models, _ = resume.lookup((0, "solve"))
    assert restored_models[0] is not restored_models[1]
    assert restored_models[0].E is restored_models[1].E
    assert restored_models[0].reverse is False and restored_models[1].reverse is True

    obs = inputs.observations
    resumed = phase_contig(
        inputs.contig,
        obs.sample_ids,
        obs.positions,
        (inputs,),
        params,
        inputs.pedigree,
        PhaseWorkspace(memo=resume, release_batch=resume.batch),
    )
    direct = phase_contig(inputs.contig, obs.sample_ids, obs.positions, (inputs,), params, inputs.pedigree)
    assert_array_equal(resumed.calls, direct.calls)
    assert_array_equal(resumed.frame_undetermined, direct.frame_undetermined)
    assert_array_equal(resumed.phase_breaks, direct.phase_breaks)


@pytest.mark.method_unit("fp22")
def test_a28_10_phase_contig_drops_emissions_and_skips_shared_windows(rng, tmp_path):
    """A28-10: phase_contig drops [N,S,S,B] state.emissions and skips upfront shared_windows copy in windowed mode."""
    inputs, _ = fb.component(rng, K=3, bins=6, sites_per_bin=6)
    params = PhaseParameters()
    obs = inputs.observations

    # Direct phase_component keeps full emissions tensor for callers/diagnostics.
    comp_state = phase_component(inputs, params)
    assert comp_state.emissions.shape == (len(obs.sample_ids), inputs.painting.states.n_states, inputs.painting.states.n_states, 6)

    # phase_contig with PhaseMemo saves empty (0,0,0,0) emissions while producing identical calls/chains.
    ckpt = CheckpointFile(tmp_path / f"{inputs.contig}.ckpt", name=inputs.contig, kind="contig")
    memo = PhaseMemo(ckpt, SimpleNamespace(identity="a28-10-memo"))
    phased_memo = phase_contig(
        inputs.contig,
        obs.sample_ids,
        obs.positions,
        (inputs,),
        params,
        inputs.pedigree,
        PhaseWorkspace(memo=memo, release_batch=memo.batch),
    )
    saved_comp = memo.lookup((0, "component"))
    assert saved_comp is not None
    assert saved_comp.emissions.shape == (0, 0, 0, 0)

    # Windowed mode passes shared_windows=None (zero upfront copy) and matches resident identically.
    phased_win = phase_contig(
        inputs.contig,
        obs.sample_ids,
        obs.positions,
        (inputs,),
        params,
        inputs.pedigree,
        PhaseWorkspace(windowed=True),
    )
    for field in ("calls", "frame_undetermined", "phase_breaks", "phase_break_offsets", "chain_source", "chain_reset"):
        assert_array_equal(getattr(phased_win, field), getattr(phased_memo, field), err_msg=field)
    assert_allclose(phased_win.chain_support, phased_memo.chain_support, atol=5e-7, rtol=0)

    # Explicitly confirm _release_arguments sets shared_windows=None when windowed=True.
    E = component_emissions(inputs)
    rates = edge_rates(inputs.painting, inputs.genetic_map, params)
    models, _ = _solve_models(inputs, params, E, rates)
    n_sites = len(comp_state.result.site_bins)
    site_gl = np.zeros((models[0].N, n_sites, 3), dtype=np.float32)
    args = _release_arguments(
        models[0],
        inputs,
        (comp_state.result.site_bins, comp_state.result.site_alleles, site_gl, None),
        (comp_state.break_bins, comp_state.tie_cuts),
        comp_state.result.uncertainty[0],
        params,
        PhaseWorkspace(windowed=True),
        eps_release=inputs.painting.robustness_epsilon,
    )
    assert all(ctx.shared_windows is None for _, _, ctx in args)


@pytest.mark.method_unit("fp10")
def test_a29_s03_flanks_pinned_direct_ab_and_unaffected_flank():
    """A29-S03: simplified _flanks_pinned(model, p, h, j, a, b) preserves pinning, unaffected flank, and mirror symmetry."""
    S, B = 4, 6
    par = np.array([[-1, -1]], dtype=np.int64)
    X = np.zeros((1, 2, B), dtype=np.int64)
    V = np.full((1, 2, B), -1, dtype=np.int8)
    # Homologue 0 carries label 0 on left of edge j=3 and label 1 on right; homologue 1 carries label 2 everywhere.
    X[0, 0, :3] = 0
    X[0, 0, 3:] = 1
    X[0, 1, :] = 2

    cfg = PhaseParameters(junction_pin_nats=4.0)
    dm = np.full(B - 1, 0.005, dtype=np.float64)
    centers = np.arange(B, dtype=np.float64) * 1e4
    counts = np.full(B, 20, dtype=np.int64)

    # Case 1: Both flanks strongly favor observed pair over swapped junction label -> pinned.
    E = np.full((1, S, S, B), -10.0, dtype=np.float64)
    for t in range(3):
        E[0, 0, 2, t] = E[0, 2, 0, t] = -1.0  # beats E[0, 1, :, t].max() = -10 by 9 nats/bin
    for t in range(3, B):
        E[0, 1, 2, t] = E[0, 2, 1, t] = -1.0  # beats E[0, 0, :, t].max() = -10 by 9 nats/bin
    ji = JunctionInputs(X, V, E, par, cfg, dm, centers, counts)
    assert _flanks_pinned(ji, 0, 0, 3, 0, 1)
    assert homologue_pinned(ji, 0, 0, 3, 0, 1)

    # Mirror symmetry: reverse chromosome -> edge 3 stays edge B - 3 = 3, result identical.
    ji_rev = JunctionInputs(X[:, :, ::-1], V[:, :, ::-1], E[:, :, :, ::-1], par, cfg, dm[::-1], centers[-1] - centers[::-1], counts[::-1])
    assert _flanks_pinned(ji_rev, 0, 0, B - 3, 0, 1)

    # Case 2: Weak right flank (< junction_pin_nats) -> False.
    E_weak = E.copy()
    E_weak[0, 0, :, 3:] = -1.5  # margin only 0.5/bin * 3 = 1.5 < 4.0
    assert not _flanks_pinned(JunctionInputs(X, V, E_weak, par, cfg, dm, centers, counts), 0, 0, 3, 0, 1)

    # Case 3: Unaffected right flank (homologue 0 carries label 3, neither 0 nor 1) -> passes if left flank pinned.
    X_unaff = X.copy()
    X_unaff[0, 0, 3:] = 3
    assert _flanks_pinned(JunctionInputs(X_unaff, V, E_weak, par, cfg, dm, centers, counts), 0, 0, 3, 0, 1)
