"""Release v4.45.0 Final Completeness Sweep (SWEEP-1) regression tests.

Covers all SWEEP-1 items across core/, contracts/, engine/, interface/, outputs/,
evaluation/, simulation/, stages/{inputs,init,export,analysis,sites,release}/,
and docs/generate_records.py:

- ADV-FINAL F7: _contig_reads cleanup of shared_value / share_output / retain on failure (0 leaked /dev/shm)
- A05-05: PhaseComponentState native dict[int, ...] payload roundtrip without breaking untyped string-key guard
- A05-07: GeneticMapSet / ContigReads MappingProxyType immutability + pickle, AnalysisContigs validation,
          frozen ndarrays on stored contract records
- A05-13: relabel_rows permutation/stripped checks, SiteMiss.dense/has_classes invariants,
          DiscoveryPlan / PaintingBins / PhasePainting integer-dtype & span validation,
          ChromosomeGeneticMap scalar float64 consistency, PhaseObservations annotations
- A06-17: --set override raw scalar string preservation for str/path schema fields + injection rejection
- A09-10: vcf_alleles.biallelic_snp rejects case-insensitive REF == ALT
- A32-05: painting report gather decoupled from unconditional contamination dependency
- A39-18 & A38-K08: max_range NaN propagation (Numba overloads intact) + log_add / log_add3
- A07-10 & A35-06: release upstream request reuse & batched evidence reads + right-sized ResourceRequests
- Tier C: stages/record_support.py adoption in simulation_records, export, analysis, init
- A34-S06: consolidated pure-stdlib simulation/validation.py (no eager numpy import)
- A38-D09 & A05-14: deleted dead contract/evaluation symbols, stripped unread axes/dtype,
                    phase.py record_field conversion, docs/generate_records.py column pruning
- A05-11: lossless range-checked on-disk storage_dtype compaction (2x-8x smaller) with runtime dtype restore
- A32-20: write_calibration omits empty calibration_divisor.csv and writes concise diagnostic summary
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import pickle
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import get_args, get_type_hints

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts import (
    assembly as assembly_contracts,
)
from haplotype_reconstruction.contracts import (
    discovery as discovery_contracts,
)
from haplotype_reconstruction.contracts import (
    genetic_map as gm_contracts,
)
from haplotype_reconstruction.contracts import (
    painting as painting_contracts,
)
from haplotype_reconstruction.contracts import (
    panels as panel_contracts,
)
from haplotype_reconstruction.contracts import (
    payload as contract_payload,
)
from haplotype_reconstruction.contracts import (
    pedigree as pedigree_contracts,
)
from haplotype_reconstruction.contracts import (
    phase as phase_contracts,
)
from haplotype_reconstruction.contracts import (
    refit as refit_contracts,
)
from haplotype_reconstruction.contracts import (
    relatedness as relatedness_contracts,
)
from haplotype_reconstruction.contracts import (
    roles as contract_roles,
)
from haplotype_reconstruction.contracts import (
    selection as selection_contracts,
)
from haplotype_reconstruction.contracts import (
    source as source_contracts,
)
from haplotype_reconstruction.contracts.contigs import AnalysisContigs
from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods, LikelihoodSlice, LikelihoodView
from haplotype_reconstruction.contracts.observations import PairArray
from haplotype_reconstruction.core import numerics
from haplotype_reconstruction.core.errors import InputError, InvariantError, SettingsError
from haplotype_reconstruction.core.kernels import declarations, kernel
from haplotype_reconstruction.engine import workers
from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.evaluation import metrics as eval_metrics
from haplotype_reconstruction.interface.settings.load import load_settings, parse_override
from haplotype_reconstruction.outputs.reports import painting as painting_report
from haplotype_reconstruction.outputs.reports import tasks as report_tasks
from haplotype_reconstruction.simulation.artefacts import ArtefactModel
from haplotype_reconstruction.simulation.design import (
    PopulationSpec,
    ReadModel,
    SimulationConfig,
    SiteSpec,
    SourceSpec,
    StockSpec,
)
from haplotype_reconstruction.simulation.source import prepare_contig, prepare_stocks
from haplotype_reconstruction.stages.analysis import records as analysis_records
from haplotype_reconstruction.stages.export import records as export_records
from haplotype_reconstruction.stages.export import tasks as export_tasks
from haplotype_reconstruction.stages.init import records as init_records
from haplotype_reconstruction.stages.inputs import simulation as sim_stage
from haplotype_reconstruction.stages.inputs import simulation_records, vcf_alleles
from haplotype_reconstruction.stages.record_support import RecordReader
from haplotype_reconstruction.stages.release import records as release_records
from haplotype_reconstruction.stages.release import tasks as release_tasks
from haplotype_reconstruction.stages.sites import tasks as sites_tasks
from haplotype_reconstruction.store.store import CheckpointStore


def _zero_acceptance() -> assembly_contracts.FitAcceptanceTotals:
    return assembly_contracts.FitAcceptanceTotals(*([0] * 6 + [0.0] * 6 + [0] * 23))


# ----------------------------------------------------------------------------------------------------------------------
# ADV-FINAL F7: _contig_reads cleanup of shared_value / share_output / retain on injected failures


def _tiny_contig_simulation():
    cfg = SimulationConfig(
        source=SourceSpec(kind="coalescent", populations=(PopulationSpec(name="p0", size=100.0),)),
        stocks=(StockSpec(name="s0", population="p0", founders=2, size=2, generations=0),),
        founders=(("s0", 2),),
        contigs=("c1",),
        genome_contigs=("c1",),
        length_bp=20_000,
        sites=SiteSpec(count=12),
        cohorts=(4,),
        depth=2.0,
        reads=ReadModel(),
        artefacts=ArtefactModel(enabled=True, miss=0.05),
        seed=4451,
    )
    maps = (gm_contracts.ChromosomeGeneticMap("c1", default_rate_cm_per_mb=1.0),)
    records, order = prepare_stocks(cfg, cfg.seed, None)
    return prepare_contig(cfg, cfg.seed, 0, maps, None, records, order, None)


@pytest.mark.parametrize("fail_point", ["share_counts", "share_missed", "retain"])
def test_adv_final_f7_contig_reads_releases_all_shm_on_failure(tmp_path: Path, monkeypatch, fail_point: str):
    """Injected failures in _contig_reads leave 0 leaked /dev/shm segments and allow clean retry."""
    sim_task = _tiny_contig_simulation()
    root = str(tmp_path / "run")
    CheckpointStore(root)

    created_segments: list[str] = []
    real_new_segment = workers.new_segment
    real_share_output = sim_stage.share_output
    real_retain = sim_stage.retain

    def tracking_new_segment(size: int, *, name: str | None = None, track: bool = True):
        handle = real_new_segment(size, name=name, track=track)
        created_segments.append(handle.name)
        return handle

    monkeypatch.setattr(workers, "new_segment", tracking_new_segment)

    def failing_share_output(shape, dtype, key: str):
        if fail_point == "share_counts" and key == "simulation-read-counts":
            raise RuntimeError("injected share_output counts failure")
        if fail_point == "share_missed" and key == "simulation-artefact-missed":
            raise RuntimeError("injected share_output missed failure")
        return real_share_output(shape, dtype, key)

    def failing_retain(value, key: str):
        if fail_point == "retain":
            raise RuntimeError("injected retain failure")
        return real_retain(value, key)

    monkeypatch.setattr(sim_stage, "share_output", failing_share_output)
    monkeypatch.setattr(sim_stage, "retain", failing_retain)

    prev_affinity = workers._ACTIVE_AFFINITY
    workers._ACTIVE_AFFINITY = "c1"
    try:
        with pytest.raises(RuntimeError, match="injected"):
            sim_stage._contig_reads(root, sim_task, "id-" + fail_point, cores=2)

        gc.collect()
        assert created_segments, "expected at least one shared segment to be created before failure"
        assert not workers._SHARED_OWNED, f"leaked _SHARED_OWNED keys: {list(workers._SHARED_OWNED)}"
        assert not workers._RESIDENT, f"leaked _RESIDENT keys: {list(workers._RESIDENT)}"
        leaked_files = [name for name in created_segments if (Path("/dev/shm") / name).exists()]
        assert not leaked_files, f"leaked /dev/shm segments: {leaked_files}"

        # Retrying on the same affinity without failure succeeds cleanly (no key collision).
        monkeypatch.setattr(sim_stage, "share_output", real_share_output)
        monkeypatch.setattr(sim_stage, "retain", real_retain)
        expansion = sim_stage._contig_reads(root, sim_task, "id-retry", cores=2)
        assert hasattr(expansion, "subtasks") and hasattr(expansion, "gather")
    finally:
        # Clean up segments owned by the successful retry call.
        for key in list(workers._RESIDENT):
            workers._RESIDENT.pop(key, None)
        workers._release_all_shared()
        workers._ACTIVE_AFFINITY = prev_affinity


# ----------------------------------------------------------------------------------------------------------------------
# A05-05: PhaseComponentState native dict[int, ...] payload roundtrip


def test_a05_05_phase_component_state_payload_roundtrip_and_untyped_dict_guard():
    solve = phase_contracts.PhaseSolve(
        X=np.array([[0, 1], [1, 0]], dtype=np.int64),
        V=np.array([[0, 1], [1, 0]], dtype=np.int8),
        history=(-10.5, -9.25),
        settled=True,
        pairings=((0, 1, -1.5),),
        pairing_moves=((0, 1, 0.25),),
    )
    unc = phase_contracts.AlleleUncertainty(
        evidence=np.array([[[1.0, -1.0]]], dtype=np.float64),
        flips=np.array([[[0, 1]]], dtype=np.int8),
        logit_prior=0.5,
    )
    rel = phase_contracts.SampleRelease(
        calls=np.array([[0, 1]], dtype=np.int8),
        undetermined=np.array([[0, 0]], dtype=np.int8),
        set_breaks=(0,),
        scores=None,
        chain=None,
    )
    agreed = phase_contracts.AgreedRelease(
        calls=np.array([[0, 1]], dtype=np.int8),
        undetermined=np.array([[0, 0]], dtype=np.int8),
        set_starts=np.array([0], dtype=np.int64),
        scores=None,
    )
    chain = phase_contracts.MeiosisChain(
        source=np.array([[0, 1]], dtype=np.int8),
        support=np.array([[0.9, 0.9]], dtype=np.float32),
        reset=np.array([0.05], dtype=np.float64),
    )
    comp_res = phase_contracts.PhaseComponentResult(
        solves=(solve, solve),
        site_indices=np.array([0, 1], dtype=np.int64),
        site_bins=np.array([0, 0], dtype=np.int64),
        site_alleles=np.array([[0, 1], [1, 0]], dtype=np.int8),
        uncertainty=(unc, unc),
        releases=((rel,), (rel,)),
        agreed=(agreed,),
        chains=(chain,),
    )
    rates = phase_contracts.PhaseRates(
        reset=np.array([0.02], dtype=np.float64),
        theta_m=np.array([0.01], dtype=np.float64),
        alpha=np.array([0.005], dtype=np.float64),
        beta=np.array([0.005], dtype=np.float64),
        destination=np.array([0.5, 0.5], dtype=np.float64),
    )
    state = phase_contracts.PhaseComponentState(
        emissions=np.array([[[0.0, -1.0]]], dtype=np.float64),
        rates=rates,
        parents=np.array([[-1, -1]], dtype=np.int64),
        junctions=(((0, 1, 0, 1),),),
        withheld={0: (1, 2), 3: (4,)},
        pairing={0: (0, 1)},
        break_bins=((0,),),
        tie_cuts=((),),
        starts=((np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)),),
        result=comp_res,
    )

    encoded = contract_payload.to_payload(state)
    assert encoded["withheld"] == {"0": [1, 2], "3": [4]}
    assert encoded["pairing"] == {"0": [0, 1]}
    decoded = contract_payload.from_payload(phase_contracts.PhaseComponentState, encoded)
    assert decoded.withheld == {0: (1, 2), 3: (4,)}
    assert decoded.pairing == {0: (0, 1)}
    assert all(type(k) is int for k in decoded.withheld)
    assert decoded.result.solves[0].X.dtype == np.int64
    assert_array_equal(decoded.result.solves[0].X, solve.X)

    # String-keyed mappings still strictly reject non-string keys.
    @dataclass(frozen=True)
    class _StrMapRec:
        meta: dict[str, int] = contract_roles.record_field("state")

    with pytest.raises(InputError, match="string keys"):
        contract_payload.to_payload(_StrMapRec(meta={1: 2}))  # type: ignore[dict-item]


# ----------------------------------------------------------------------------------------------------------------------
# A05-07: MappingProxyType + pickle, AnalysisContigs coercion/validation, frozen contract ndarrays


def test_a05_07_mapping_proxy_immutability_and_pickle_roundtrip():
    cmap = gm_contracts.ChromosomeGeneticMap("c1", default_rate_cm_per_mb=1.0)
    gset = gm_contracts.GeneticMapSet(maps={"c1": cmap}, default_rate_cm_per_mb=1.0)
    assert isinstance(gset.maps, MappingProxyType)
    with pytest.raises(TypeError):
        gset.maps["c2"] = cmap  # type: ignore[index]
    gset_rt = pickle.loads(pickle.dumps(gset))
    assert isinstance(gset_rt.maps, MappingProxyType)
    assert set(gset_rt.maps) == {"c1"}
    assert_allclose(gset_rt.for_contig("c1").default_rate_cm_per_mb, 1.0, rtol=1e-9, atol=1e-10)

    reads = source_contracts.ContigReads(
        contig="c1",
        sample_ids=("s0",),
        positions=np.array([100], dtype=np.int64),
        counts=np.array([[[2, 0]]], dtype=np.int32),
        dropped={"multiallelic": 1},
    )
    assert isinstance(reads.dropped, MappingProxyType)
    reads_rt = pickle.loads(pickle.dumps(reads))
    assert isinstance(reads_rt.dropped, MappingProxyType)
    assert dict(reads_rt.dropped) == {"multiallelic": 1}


def test_a05_07_analysis_contigs_coercion_and_validation():
    ac = AnalysisContigs(configured=["c1", "c2"])  # type: ignore[arg-type]
    assert ac.configured == ("c1", "c2")
    ac_gen = AnalysisContigs(configured=(c for c in ("c1", "c2")))  # type: ignore[arg-type]
    assert ac_gen.configured == ("c1", "c2")

    for bad in ("c1", b"c1", (), [], ("c1", "c1"), ("c1", ""), ("c1", "  "), (1,)):
        with pytest.raises(SettingsError):
            AnalysisContigs(configured=bad)  # type: ignore[arg-type]


def test_a05_07_contract_ndarrays_frozen_without_mutating_caller_buffers():
    state_buf = np.array([0, 1], dtype=np.int8)
    parents_buf = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    calls = pedigree_contracts.PedigreeCalls(state=state_buf, parents=parents_buf, status=("ok", "ok"))
    assert not calls.state.flags.writeable
    assert not calls.parents.flags.writeable
    assert state_buf.flags.writeable
    assert parents_buf.flags.writeable

    edges = pedigree_contracts.ParentEdges(
        sample_ids=("s0", "s1"),
        parents=np.array([0], dtype=np.int64),
        children=np.array([1], dtype=np.int64),
        slots=np.array([0], dtype=np.int64),
        observed_parent_minimum=np.array([0, 1], dtype=np.int64),
        observed_parent_maximum=np.array([0, 1], dtype=np.int64),
    )
    assert not edges.parents.flags.writeable
    assert not edges.observed_parent_minimum.flags.writeable

    elig = pedigree_contracts.ParentEligibility.unrestricted(("s0", "s1"))
    assert not elig.children.flags.writeable
    assert not elig.parents.flags.writeable

    phased = phase_contracts.PhasedSamples(
        contig="c1",
        sample_ids=("s0",),
        positions=np.array([10], dtype=np.int64),
        component_ids=np.array([0], dtype=np.int32),
        bin_edges=np.array([10, 20], dtype=np.int64),
        bin_edge_offsets=np.array([0, 2], dtype=np.int64),
        bin_centers=np.array([15.0], dtype=np.float64),
        calls=np.array([[[0, 1]]], dtype=np.int8),
        coverage=np.array([1], dtype=np.int64),
        coverage_offsets=np.array([0, 1], dtype=np.int64),
        edges_identity="edges-id",
        frame_undetermined=np.array([[[0, 0]]], dtype=np.int8),
        phase_breaks=np.array([], dtype=np.int64),
        phase_break_offsets=np.array([0, 0], dtype=np.int64),
        chain_source=np.array([[[0, 1]]], dtype=np.int8),
        chain_support=np.array([[[0.9, 0.9]]], dtype=np.float32),
        chain_reset=np.array([], dtype=np.float64),
        diagnostics={},
    )
    assert not phased.calls.flags.writeable
    assert not phased.positions.flags.writeable

    fit_summary = assembly_contracts.FitSummary(
        label="k2",
        founders=2,
        F0=-2.0,
        F=-1.0,
        converged=True,
        sweeps=1,
        first="forward",
        F_fwd=-1.0,
        F_rev=None,
        max_frontier=2,
        frontier_fallbacks=0,
        accepted=_zero_acceptance(),
        max_deviation=0.0,
    )
    fit = assembly_contracts.Fit(
        rows=np.array([[0, 1], [1, 0]], dtype=np.int64), summary=fit_summary, weak_junctions=()
    )
    assert not fit.rows.flags.writeable

    cp = assembly_contracts.CountPass(
        rows=np.array([[0, 1], [1, 0]], dtype=np.int64),
        scores=np.array([-1.0], dtype=np.float64),
        F=-1.0,
        founders_before=2,
        fits=(fit_summary,),
        decisions=(),
        final_fit="k2",
        weak_junctions=(),
        ambiguous=False,
        best_f_replacement=None,
    )
    assert not cp.rows.flags.writeable
    assert not cp.scores.flags.writeable


# ----------------------------------------------------------------------------------------------------------------------
# A05-13: panels, refit, discovery, genetic_map, phase contract invariants


def test_a05_13_panels_relabel_rows_validation_and_stripped_panel():
    panel = panel_contracts.ComponentPanel(
        index=0,
        start=0,
        stop=1,
        positions=np.array([10, 20, 30], dtype=np.int64),
        released=np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int8),
        inference=np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int8),
        kept=np.array([True, True, True], dtype=np.bool_),
        alt_probability=np.full((2, 3), 0.9, dtype=np.float64),
        support=np.full((2, 3), 5.0, dtype=np.float64),
        atomic_offsets=np.array([0], dtype=np.int64),
        atomic_site_starts=np.array([0], dtype=np.int64),
        rows=np.array([[0], [1]], dtype=np.int64),
    )
    # Valid permutation works.
    relabeled = panel_contracts.relabel_rows(panel, np.array([[1, 0]], dtype=np.int64))
    assert_array_equal(relabeled.inference, panel.inference[[1, 0]])
    assert_array_equal(relabeled.rows, np.array([[1], [0]], dtype=np.int64))

    # Non-permutations, floats, bools, wrong shapes fail with InvariantError.
    for bad in (
        np.array([[0, 0]], dtype=np.int64),
        np.array([[0, 2]], dtype=np.int64),
        np.array([[-1, 0]], dtype=np.int64),
        np.array([[1.0, 0.0]], dtype=np.float64),
        np.array([[True, False]], dtype=np.bool_),
        np.array([1, 0], dtype=np.int64),
    ):
        with pytest.raises(InvariantError):
            panel_contracts.relabel_rows(panel, bad)

    # Stripped zero-width panel stays relabelable with (K, 0) shapes preserved.
    stripped = panel_contracts.ComponentPanel(
        index=0,
        start=0,
        stop=1,
        positions=np.array([10, 20, 30], dtype=np.int64),
        released=np.empty((2, 0), dtype=np.int8),
        inference=np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int8),
        kept=np.array([True, True, True], dtype=np.bool_),
        alt_probability=np.empty((2, 0), dtype=np.float64),
        support=np.empty((2, 0), dtype=np.float64),
        atomic_offsets=np.array([0], dtype=np.int64),
        atomic_site_starts=np.array([0], dtype=np.int64),
        rows=np.array([[0], [1]], dtype=np.int64),
    )
    stripped_relabeled = panel_contracts.relabel_rows(stripped, np.array([[1, 0]], dtype=np.int64))
    assert stripped_relabeled.released.shape == (2, 0)
    assert stripped_relabeled.alt_probability.shape == (2, 0)
    assert stripped_relabeled.support.shape == (2, 0)
    assert_array_equal(stripped_relabeled.inference, stripped.inference[[1, 0]])


def test_a05_13_refit_site_miss_dense_and_has_classes():
    miss = refit_contracts.SiteMiss(
        sites=np.array([1, 3], dtype=np.int64),
        rates=np.array([0.1, 0.2], dtype=np.float64),
        class_sites=np.array([1], dtype=np.int64),
        class_weights=None,
    )
    assert miss.has_classes is False
    dense = miss.dense(5)
    assert_allclose(dense, [0.0, 0.1, 0.0, 0.2, 0.0], rtol=1e-9, atol=1e-10)

    miss_with_weights = refit_contracts.SiteMiss(
        sites=np.array([1], dtype=np.int64),
        rates=np.array([0.1], dtype=np.float64),
        class_sites=np.array([1], dtype=np.int64),
        class_weights=np.array([[0.5, 0.5]], dtype=np.float64),
    )
    assert miss_with_weights.has_classes is True

    with pytest.raises(InvariantError):
        miss.dense(-1)
    with pytest.raises(InvariantError):
        miss.dense(3)
    bad_dup = refit_contracts.SiteMiss(
        sites=np.array([1, 1], dtype=np.int64),
        rates=np.array([0.1, 0.2], dtype=np.float64),
    )
    with pytest.raises(InvariantError):
        bad_dup.dense(4)
    bad_neg = refit_contracts.SiteMiss(
        sites=np.array([-1], dtype=np.int64),
        rates=np.array([0.1], dtype=np.float64),
    )
    with pytest.raises(InvariantError):
        bad_neg.dense(4)
    bad_mismatch = refit_contracts.SiteMiss(
        sites=np.array([0, 1], dtype=np.int64),
        rates=np.array([0.1], dtype=np.float64),
    )
    with pytest.raises(InvariantError):
        bad_mismatch.dense(4)


def test_a05_13_discovery_plan_and_window_index_validation():
    # Valid DiscoveryPlan succeeds.
    plan = discovery_contracts.DiscoveryPlan(
        blocks=2,
        block_spans=np.array([[0, 10], [10, 20]], dtype=np.int64),
    )
    assert plan.blocks == 2
    assert not plan.block_spans.flags.writeable

    # Float, bool, negative, inverted, overlapping spans fail.
    for blocks, spans in (
        (1, np.array([[0.5, 2.5]], dtype=np.float64)),
        (1, np.array([[False, True]], dtype=np.bool_)),
        (1, np.array([[-1, 5]], dtype=np.int64)),
        (1, np.array([[5, 5]], dtype=np.int64)),
        (2, np.array([[0, 10], [8, 15]], dtype=np.int64)),
    ):
        with pytest.raises(InvariantError):
            discovery_contracts.DiscoveryPlan(blocks=blocks, block_spans=spans)

    # PaintingBins rejects float window_index.
    with pytest.raises(InvariantError):
        painting_contracts.PaintingBins(
            starts=np.array([0, 5], dtype=np.int64),
            stops=np.array([5, 10], dtype=np.int64),
            centers=np.array([25.0, 75.0], dtype=np.float64),
            edges=np.array([0, 50, 100], dtype=np.int64),
            window_index=np.array([0.0, 1.0], dtype=np.float64),
        )


def test_a05_13_genetic_map_scalar_return_types_and_phase_observations_hints():
    const_map = gm_contracts.ChromosomeGeneticMap("c1", default_rate_cm_per_mb=1.0)
    tab_map = gm_contracts.ChromosomeGeneticMap(
        "c1",
        positions_bp=np.array([0, 1_000_000], dtype=np.float64),
        map_cm=np.array([0.0, 1.0], dtype=np.float64),
        default_rate_cm_per_mb=1.0,
    )
    for gmap in (const_map, tab_map):
        cm = gmap.cumulative_morgans(500_000)
        iv = gmap.interval_morgans(100_000, 600_000)
        fb = gmap.fallback_bp(100_000, 600_000)
        inv = gmap.inverse_morgans(0.005)
        for val in (cm, iv, fb, inv):
            assert isinstance(val, np.float64), f"expected np.float64, got {type(val)}"
        assert_allclose(float(cm), 0.005, rtol=1e-9, atol=1e-10)
        assert_allclose(float(iv), 0.005, rtol=1e-9, atol=1e-10)
        assert_allclose(float(inv), 500_000.0, rtol=1e-9, atol=1e-10)
    assert_allclose(float(const_map.fallback_bp(100_000, 600_000)), 500_000.0, rtol=1e-9, atol=1e-10)
    assert_allclose(float(tab_map.fallback_bp(100_000, 600_000)), 0.0, rtol=1e-9, atol=1e-10)

    hints = get_type_hints(phase_contracts.PhaseObservations)
    lik_args = set(get_args(hints["likelihoods"]))
    obs_args = set(get_args(hints["observed"]))
    assert {np.ndarray, LikelihoodSlice, CodedLikelihoods, LikelihoodView}.issubset(lik_args)
    assert {np.ndarray, PairArray}.issubset(obs_args)


# ----------------------------------------------------------------------------------------------------------------------
# A06-17: --set override numeric/bool tokens for str/path schema fields


def test_a06_17_override_preserves_raw_string_for_str_and_path_fields(tmp_path: Path):
    assert parse_override("run.output=2026") == (["run", "output"], "2026")
    assert parse_override("run.output=2026_01") == (["run", "output"], "2026_01")
    assert parse_override("run.output=true") == (["run", "output"], "true")
    assert parse_override('run.output="2026"') == (["run", "output"], "2026")
    assert parse_override("preset=2026") == (["preset"], "2026")
    # Numeric schema fields still parse as int/float/bool.
    assert parse_override("execution.cores=4") == (["execution", "cores"], 4)

    # Multiline / TOML injection rejected even for str/path targets.
    for bad in (
        "run.output=2026\nfoo=1",
        'run.output="2026"\rfoo=1',
    ):
        with pytest.raises(SettingsError):
            parse_override(bad)

    # End-to-end load_settings with numeric-looking path override succeeds, while non-scalar fails.
    cfg_path = tmp_path / "sim.toml"
    cfg_path.write_text(
        """
[input]
kind = "simulation"
contigs = ["c1"]

[simulation]
cohorts = [4]
seed = 7

[simulation.source]
kind = "coalescent"
[simulation.source.populations.p0]
size = 100.0

[simulation.stocks.s0]
population = "p0"
founders = 2
size = 2
generations = 0

[simulation.founders]
s0 = 2

[simulation.genome]
contigs = ["c1"]
length_bp = 10000

[simulation.sites]
count = 10
"""
    )
    settings = load_settings(cfg_path, cwd=tmp_path, overrides=["run.output=2026_01"])
    assert settings.run.output == (tmp_path / "2026_01").resolve()
    with pytest.raises(SettingsError, match=r"output.*path"):
        load_settings(cfg_path, cwd=tmp_path, overrides=["run.output=[1, 2]"])


# ----------------------------------------------------------------------------------------------------------------------
# A09-10: vcf_alleles.biallelic_snp rejects case-insensitive REF == ALT


def test_a09_10_biallelic_snp_rejects_same_ref_alt():
    for ref, alt in (("A", ["A"]), ("A", ["a"]), ("c", ["C"]), ("G", ["g"])):
        rec = SimpleNamespace(REF=ref, ALT=alt)
        assert vcf_alleles.biallelic_snp(rec) is False

    for ref, alt in (("A", ["C"]), ("A", ["g"]), ("t", ["G"])):
        rec = SimpleNamespace(REF=ref, ALT=alt)
        assert vcf_alleles.biallelic_snp(rec) is True


# ----------------------------------------------------------------------------------------------------------------------
# A32-05: Painting report decoupled from unconditional contamination dependency


def test_a32_05_painting_report_not_blocked_by_missing_contamination(tmp_path: Path):
    fake_results = SimpleNamespace(
        contigs=("c1",),
        store=SimpleNamespace(contig=lambda c: SimpleNamespace(path=tmp_path / f"{c}.chk")),
    )
    deps = {"painting": (TaskKey("painting", "contig", "c1"),)}
    tasks = report_tasks.run_tasks(fake_results, tmp_path / "out", deps)
    painting_task = next(t for t in tasks if t.key == TaskKey("report", "run", "run", "painting"))
    assert TaskKey("contamination", "run", "run") not in painting_task.depends_on

    # When contamination IS present in dependencies, report:run:contamination is wired normally.
    deps_both = {
        "painting": (TaskKey("painting", "contig", "c1"),),
        "contamination": (TaskKey("contamination", "run", "run"),),
    }
    tasks_with_contam = report_tasks.run_tasks(fake_results, tmp_path / "out", deps_both)
    keys = {t.key for t in tasks_with_contam}
    assert TaskKey("report", "run", "run", "painting") in keys
    assert TaskKey("report", "run", "run", "contamination") in keys


# ----------------------------------------------------------------------------------------------------------------------
# A39-18 & A38-K08: max_range NaN propagation + log_add / log_add3


def test_a39_18_and_a38_k08_numerics_nan_and_log_add():
    assert "log_add" in numerics.__all__
    assert "log_add3" in numerics.__all__

    # max_range propagates NaN across both < 8 and >= 8 ranges, float32 & float64, and initial=NaN.
    for dtype in (np.float32, np.float64):
        short_arr = np.array([1.0, np.nan, 3.0], dtype=dtype)
        long_arr = np.arange(16, dtype=dtype)
        long_arr[11] = np.nan
        clean_arr = np.array([1.0, 5.0, 2.0, 9.0, 3.0, 4.0, 6.0, 7.0, 8.0], dtype=dtype)

        assert math.isnan(float(numerics.max_range(short_arr, 0, len(short_arr), -np.inf)))
        assert math.isnan(float(numerics.max_range(long_arr, 0, len(long_arr), -np.inf)))
        assert math.isnan(float(numerics.max_range(clean_arr, 0, len(clean_arr), np.nan)))
        assert_allclose(float(numerics.max_range(clean_arr, 0, len(clean_arr), -np.inf)), 9.0, rtol=1e-9, atol=1e-10)
        assert_allclose(float(numerics.max_range(clean_arr, 0, 0, -2.5)), -2.5, rtol=1e-9, atol=1e-10)

    # log_add & log_add3 accuracy + edge cases + inlinability inside a Numba kernel.
    assert_allclose(
        float(numerics.log_add(-1.0, -2.0)),
        math.log(math.exp(-1.0) + math.exp(-2.0)),
        rtol=1e-9,
        atol=1e-10,
    )
    assert_allclose(
        float(numerics.log_add3(-1.0, -2.0, -3.0)),
        math.log(math.exp(-1.0) + math.exp(-2.0) + math.exp(-3.0)),
        rtol=1e-9,
        atol=1e-10,
    )
    assert float(numerics.log_add(-np.inf, -3.0)) == -3.0
    assert float(numerics.log_add(-np.inf, -np.inf)) == -np.inf
    assert float(numerics.log_add3(-np.inf, -np.inf, -np.inf)) == -np.inf
    assert math.isnan(float(numerics.log_add(np.nan, 0.0)))
    assert math.isnan(float(numerics.log_add3(0.0, np.nan, -1.0)))

    @kernel(overloads="f64, f64, f64", nogil=True, cache=False)
    def _use_log_add3(a: float, b: float, c: float) -> float:
        return numerics.log_add3(a, b, c)

    assert_allclose(
        float(_use_log_add3(-0.5, -1.5, -2.5)),
        float(numerics.log_add3(-0.5, -1.5, -2.5)),
        rtol=1e-9,
        atol=1e-10,
    )

    # Zero undeclared Numba overloads on max_range / log_add / log_add3.
    declared_by_fn = {
        d.function: set(d.overloads)
        for d in declarations()
        if d.module == "haplotype_reconstruction.core.numerics"
    }
    for name in ("max_range", "log_add", "log_add3"):
        disp = getattr(numerics, name)
        undeclared = set(disp.signatures) - declared_by_fn[name]
        assert not undeclared, f"undeclared overloads on core.numerics.{name}: {undeclared}"


# ----------------------------------------------------------------------------------------------------------------------
# A07-10 & A35-06: Release upstream reuse & right-sized ResourceRequests


def test_a35_06_right_sized_resource_requests(tmp_path: Path):
    root = str(tmp_path / "run")
    store = CheckpointStore(root)

    # sites: fresh VCF caps at 4; simulation uses 1; existing uses 1.
    ctx_vcf = SimpleNamespace(root=root, cores=32, source=SimpleNamespace(kind="vcf"))
    ctx_sim = SimpleNamespace(root=root, cores=32, source=SimpleNamespace(kind="simulation"))
    assert sites_tasks.task(TaskKey("sites", "contig", "c1"), ctx_vcf).resources.max_cores == 4
    assert sites_tasks.task(TaskKey("sites", "contig", "c1"), ctx_sim).resources.max_cores == 1
    store.contig("c1").put("sites", {"schema": 1})
    assert sites_tasks.task(TaskKey("sites", "contig", "c1"), ctx_vcf).resources.max_cores == 1

    # release: fresh caps at 8.
    ctx_rel = SimpleNamespace(root=root, cores=32, manifest={}, store=store)
    assert release_tasks.task(TaskKey("release", "contig", "c1"), ctx_rel).resources.max_cores == 8

    # export: fresh caps at 4.
    cfg = SimpleNamespace(products=("founders",))
    ctx_exp = SimpleNamespace(root=root, cores=32, output=str(tmp_path / "out"), export=cfg, manifest={}, store=store)
    assert export_tasks.task(TaskKey("export", "contig", "c1"), ctx_exp).resources.max_cores == 4


def test_a07_10_release_expected_attaches_upstream_requests():
    reader = release_records._ReleaseReader(
        identity="abc",
        key="release",
        decoder=lambda p: p,
        schema=1,
        upstream_requests=MappingProxyType({"evidence": SimpleNamespace(identity="ev1")}),
    )
    assert isinstance(reader, RecordReader)
    assert reader.upstream_requests is not None
    assert reader.upstream_requests["evidence"].identity == "ev1"


# ----------------------------------------------------------------------------------------------------------------------
# Tier C: stages/record_support.py adoption across simulation_records, export, analysis, init


def test_tier_c_record_support_adoption_in_four_records_modules(tmp_path: Path):
    store = CheckpointStore(str(tmp_path / "run"))
    cfile = store.contig("c1")

    r_reads = simulation_records.reads_reader("id-sim")
    r_truth = simulation_records.truth_reader("id-sim")
    assert isinstance(r_reads, RecordReader)
    assert isinstance(r_truth, RecordReader)
    assert simulation_records.progress(cfile)["stage"] == "simulation"

    r_export = export_records.Reader("id-exp")
    assert isinstance(r_export, RecordReader)
    assert export_records.progress(cfile)["stage"] == "export"

    r_init = init_records.Reader("id-init")
    assert isinstance(r_init, RecordReader)
    assert r_init.key == init_records.KEY
    assert r_init.schema == init_records.SCHEMA

    manifest = {"contigs": ["c1", "c2"], "analysis": {"excluded_contigs": ["c2"]}}
    assert analysis_records.selected_contigs(manifest) == ("c1",)
    sel = AnalysisContigs(("c1", "c2"), ("c2",))
    assert analysis_records.progress(store, sel)["stage"] == "analysis"


# ----------------------------------------------------------------------------------------------------------------------
# A34-S06: Consolidated pure-stdlib simulation/validation.py


def test_a34_s06_simulation_validation_shared_and_stdlib_only():
    # Importing simulation.validation must not pull in numpy/numba/scipy (preserves fast CLI startup).
    proc = subprocess.run(
        [
            sys.executable,
            "-P",
            "-c",
            (
                "import sys, haplotype_reconstruction.simulation.validation; "
                "bad = [m for m in ('numpy', 'numba', 'scipy') if m in sys.modules]; "
                "assert not bad, bad"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"unexpected heavy imports: {proc.stderr}"

    # Shared rules reject heterogeneous outlier rate=0.25, NaN/inf, self-donor, duplicate contamination_samples.
    with pytest.raises(SettingsError):
        ReadModel(injected_outlier_pattern="heterogeneous", injected_outlier_rate=0.25)
    with pytest.raises(SettingsError):
        ReadModel(error_rate=float("nan"))
    with pytest.raises(SettingsError):
        ReadModel(contamination_samples=("s0", "s0"), contamination_share=0.1)
    with pytest.raises(SettingsError):
        ReadModel(contamination_samples=("s0",), contamination_donors=("s0",), contamination_share=0.1)
    with pytest.raises(SettingsError):
        ReadModel(foreign_read_share=0.1, read_length_bp=0)
    with pytest.raises(SettingsError):
        ArtefactModel(enabled=True, miss=-0.1)


# ----------------------------------------------------------------------------------------------------------------------
# A38-D09 & A05-14: Deleted dead symbols, stripped unread axes/dtype, generate_records pruning


def test_a38_d09_and_a05_14_dead_symbols_removed_and_records_cleaned():
    assert not hasattr(contract_roles, "FieldSpec")
    assert not hasattr(contract_roles, "field_specs")
    assert not hasattr(selection_contracts, "SelectionProposals")
    assert not hasattr(selection_contracts, "SelectionSelected")
    assert not hasattr(relatedness_contracts, "RelatednessDiagnostics")
    assert not hasattr(source_contracts, "ObservationSource")
    assert not hasattr(eval_metrics, "phase_set_ids")

    # phase.py has no raw dataclasses.field() declarations left.
    phase_src = Path(phase_contracts.__file__).read_text()
    assert "from dataclasses import dataclass, field" not in phase_src

    # docs/generate_records.py renders cleanly without Axes or Dtype table headers.
    repo_root = Path(__file__).resolve().parents[2]
    gen_path = repo_root / "docs" / "generate_records.py"
    spec = importlib.util.spec_from_file_location("_test_generate_records", gen_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rendered = mod.render()
    assert "| Field | Type | Role | Units | Stored | Default/schema |" in rendered
    assert "| Axes |" not in rendered
    assert "| Dtype |" not in rendered
    assert "SelectionProposals" not in rendered
    assert "RelatednessDiagnostics" not in rendered


# ----------------------------------------------------------------------------------------------------------------------
# A05-11: Lossless storage_dtype compaction (2x-8x smaller on disk) + runtime dtype restoration


def test_a05_11_storage_dtype_compaction_and_runtime_restore():
    # 1. PathFit.panel: int64 -> int8 (8x smaller)
    pf = selection_contracts.PathFit(
        panel=np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int64),
        frequencies=np.array([0.5, 0.5], dtype=np.float64),
        allele_probability=None,
        occupancy=None,
        log_likelihood=-1.0,
        objective=-1.0,
        converged=True,
        termination="conditional_fixed_point",
    )
    pf_pay = contract_payload.to_payload(pf)
    assert pf_pay["panel"].dtype == np.int8
    assert pf_pay["panel"].nbytes * 8 == pf.panel.nbytes
    pf_rt = contract_payload.from_payload(selection_contracts.PathFit, pf_pay)
    assert pf_rt.panel.dtype == np.int64
    assert_array_equal(pf_rt.panel, pf.panel)

    # Legacy wide int64 payload still decodes cleanly.
    legacy_pf = {**pf_pay, "panel": pf.panel.copy()}
    assert_array_equal(contract_payload.from_payload(selection_contracts.PathFit, legacy_pf).panel, pf.panel)

    # Overflow safety: values outside int8 range stay int64 without truncation!
    wide_pf = selection_contracts.PathFit(
        panel=np.array([[200, -200]], dtype=np.int64),
        frequencies=np.array([1.0], dtype=np.float64),
        allele_probability=None,
        occupancy=None,
        log_likelihood=-1.0,
        objective=-1.0,
        converged=True,
        termination="conditional_fixed_point",
    )
    wide_pay = contract_payload.to_payload(wide_pf)
    assert wide_pay["panel"].dtype == np.int64
    assert_array_equal(contract_payload.from_payload(selection_contracts.PathFit, wide_pay).panel, wide_pf.panel)

    # 2. PathRelease.supporters: int64 -> int32 (2x smaller)
    pr = selection_contracts.PathRelease(
        calls=np.array([[0, 1]], dtype=np.int8),
        probability=np.array([[0.9, 0.9]], dtype=np.float64),
        supporters=np.array([[12, 34]], dtype=np.int64),
        unknown_copy_fraction=0.0,
        has_depth=np.array([True], dtype=np.bool_),
        unknown_slots=np.array([0], dtype=np.int8),
        unknown_mass=0.0,
    )
    pr_pay = contract_payload.to_payload(pr)
    assert pr_pay["supporters"].dtype == np.int32
    assert pr_pay["supporters"].nbytes * 2 == pr.supporters.nbytes
    pr_rt = contract_payload.from_payload(selection_contracts.PathRelease, pr_pay)
    assert pr_rt.supporters.dtype == np.int64
    assert_array_equal(pr_rt.supporters, pr.supporters)

    # 3. ComponentPainting.{labels, classes}: int32 -> int8 (4x smaller)
    cp = painting_contracts.ComponentPainting(
        states=painting_contracts.PaintingStates(
            site_indices=np.array([0, 1], dtype=np.int64),
            positions=np.array([10, 20], dtype=np.int64),
            named_alleles=np.array([[0, 1]], dtype=np.int8),
            classes=((0,),),
            background_frequency=np.array([0.5, 0.5], dtype=np.float64),
        ),
        bins=painting_contracts.PaintingBins(
            starts=np.array([0], dtype=np.int64),
            stops=np.array([2], dtype=np.int64),
            centers=np.array([15.0], dtype=np.float64),
            edges=np.array([10, 21], dtype=np.int64),
            window_index=np.array([0], dtype=np.int64),
        ),
        transitions=painting_contracts.PaintingTransitions(
            n_states=2,
            reset=np.empty(0, dtype=np.float64),
            destination=np.array([0.9, 0.1], dtype=np.float64),
        ),
        local_keys=np.array([[0, 1]], dtype=np.int32),
        eligible=np.array([True], dtype=np.bool_),
        labels=np.array([[[0], [-1]]], dtype=np.int32),
        classes=np.array([[[0], [-1]]], dtype=np.int32),
        status=np.array([[[1], [0]]], dtype=np.uint8),
        direct=np.array([[[True], [False]]], dtype=np.bool_),
        member_ids=np.array([[[1], [0]]], dtype=np.int32),
        member_sets=((), (0,)),
        switch_counts=np.array([0], dtype=np.int64),
    )
    cp_pay = contract_payload.to_payload(cp)
    assert cp_pay["labels"].dtype == np.int8
    assert cp_pay["classes"].dtype == np.int8
    assert cp_pay["labels"].nbytes * 4 == cp.labels.nbytes
    cp_rt = contract_payload.from_payload(painting_contracts.ComponentPainting, cp_pay)
    assert cp_rt.labels.dtype == np.int32
    assert cp_rt.classes.dtype == np.int32
    assert_array_equal(cp_rt.labels, cp.labels)
    assert_array_equal(cp_rt.classes, cp.classes)

    # 4. PhaseSolve.X: int64 -> int8 (8x smaller)
    ps = phase_contracts.PhaseSolve(
        X=np.array([[0, 1], [1, 0]], dtype=np.int64),
        V=np.array([[0, 1], [1, 0]], dtype=np.int8),
        history=(-1.0,),
        settled=True,
        pairings=(),
        pairing_moves=(),
    )
    ps_pay = contract_payload.to_payload(ps)
    assert ps_pay["X"].dtype == np.int8
    assert ps_pay["X"].nbytes * 8 == ps.X.nbytes
    ps_rt = contract_payload.from_payload(phase_contracts.PhaseSolve, ps_pay)
    assert ps_rt.X.dtype == np.int64
    assert_array_equal(ps_rt.X, ps.X)

    # 5. assembly.Fit.rows & CountPass.rows: int64 -> int32 (2x smaller)
    fs = assembly_contracts.FitSummary(
        label="k2",
        founders=2,
        F0=-2.0,
        F=-1.0,
        converged=True,
        sweeps=1,
        first="forward",
        F_fwd=-1.0,
        F_rev=None,
        max_frontier=2,
        frontier_fallbacks=0,
        accepted=_zero_acceptance(),
        max_deviation=0.0,
    )
    fit = assembly_contracts.Fit(rows=np.array([[0, 1], [1, 0]], dtype=np.int64), summary=fs, weak_junctions=())
    fit_pay = contract_payload.to_payload(fit)
    assert fit_pay["rows"].dtype == np.int32
    assert fit_pay["rows"].nbytes * 2 == fit.rows.nbytes
    fit_rt = contract_payload.from_payload(assembly_contracts.Fit, fit_pay)
    assert fit_rt.rows.dtype == np.int64
    assert_array_equal(fit_rt.rows, fit.rows)

    cpass = assembly_contracts.CountPass(
        rows=np.array([[0, 1], [1, 0]], dtype=np.int64),
        scores=np.array([-1.0], dtype=np.float64),
        F=-1.0,
        founders_before=2,
        fits=(fs,),
        decisions=(),
        final_fit="k2",
        weak_junctions=(),
        ambiguous=False,
        best_f_replacement=None,
    )
    cpass_pay = contract_payload.to_payload(cpass)
    assert cpass_pay["rows"].dtype == np.int32
    cpass_rt = contract_payload.from_payload(assembly_contracts.CountPass, cpass_pay)
    assert cpass_rt.rows.dtype == np.int64
    assert_array_equal(cpass_rt.rows, cpass.rows)


# ----------------------------------------------------------------------------------------------------------------------
# A32-20: write_calibration omits empty calibration_divisor.csv and avoids full diagnostic duplication


def test_a32_20_write_calibration_omits_empty_divisor_csv_and_deduplicates_diagnostic(tmp_path: Path, monkeypatch):
    import haplotype_reconstruction.results.read_sharing as read_sharing_mod

    diagnostic_payload = {
        "label": "read_sharing_diagnostic",
        "schema": 1,
        "libraries": [
            {
                "library": "libA",
                "status": "ok",
                "reach_bp": 500,
                "max_z": 1.2,
                "p_value": 0.3,
                "heavy_per_bin_curve": [0.1] * 200,
            }
        ],
        "huge_matrix": [[1, 2, 3]] * 50,
    }

    # Case 1: read_classes > 1 (empty divisor_contigs and divisor_pooled) -> no calibration_divisor.csv.
    out_empty = tmp_path / "out_multi"
    value_empty = {
        "confidence_divisor": 1.0,
        "path_divisor": 1.0,
        "divisor_contigs": [],
        "divisor_pooled": [],
    }
    monkeypatch.setattr(
        read_sharing_mod,
        "calibration_report_inputs",
        lambda results: (value_empty, "diag-id-1", lambda: diagnostic_payload),
    )
    written_empty = painting_report.write_calibration(out_empty, results=None)
    names_empty = {p.name for p in written_empty}
    assert "calibration.json" in names_empty
    assert "read_sharing_diagnostic.json" in names_empty
    assert "calibration_divisor.csv" not in names_empty
    assert not (out_empty / "painting" / "calibration_divisor.csv").exists()

    cal_json = json.loads((out_empty / "painting" / "calibration.json").read_text())
    diag_ref = cal_json["read_sharing_diagnostic"]
    assert diag_ref["file"] == "read_sharing_diagnostic.json"
    assert diag_ref["schema"] == 1
    assert "huge_matrix" not in diag_ref
    assert "heavy_per_bin_curve" not in diag_ref["libraries"][0]
    assert diag_ref["libraries"][0]["library"] == "libA"

    # Full payload remains intact inside read_sharing_diagnostic.json.
    diag_file = json.loads((out_empty / "painting" / "read_sharing_diagnostic.json").read_text())
    assert "huge_matrix" in diag_file["payload"]

    # Case 2: read_classes == 1 (non-empty divisors) -> calibration_divisor.csv IS written.
    out_div = tmp_path / "out_single"
    value_div = {
        "confidence_divisor": 2.0,
        "path_divisor": 2.0,
        "divisor_contigs": [{"contig": "c1", "rows": [(2.0, 0, -10.0, 50, -9.5)]}],
        "divisor_pooled": [(2.0, -10.0, 50, -9.5)],
    }
    monkeypatch.setattr(
        read_sharing_mod,
        "calibration_report_inputs",
        lambda results: (value_div, "diag-id-2", lambda: diagnostic_payload),
    )
    written_div = painting_report.write_calibration(out_div, results=None)
    assert (out_div / "painting" / "calibration_divisor.csv").exists()
    assert any(p.name == "calibration_divisor.csv" for p in written_div)
