"""Small typed builders for the evaluation method-unit tests (docs/methods/evaluation.md).

Constructs real contract records (ContigTruth, TruthPainting, TruthCrossovers, StagePanel, PedigreeCalls,
ParentEdges, Recombination, PhaseArrays) from tiny synthetic inputs; nothing invokes the pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from haplotype_reconstruction.contracts.pedigree import ParentEdges, PedigreeCalls, SecondParentSet
from haplotype_reconstruction.contracts.recombination import (
    Recombination,
    RecombinationMap,
    RecombinationSummary,
)
from haplotype_reconstruction.results.panels import StagePanel
from haplotype_reconstruction.simulation.pedigree import PedigreeTable
from haplotype_reconstruction.simulation.structure import StructureTruth
from haplotype_reconstruction.simulation.truth import (
    COMPLETE,
    ContigTruth,
    FounderMosaics,
    SimulationManifest,
    TruthCrossovers,
    TruthFlips,
    TruthPainting,
)


def make_painting(chunks_per_sample: Sequence[Sequence[tuple[int, int, int, int]]]) -> TruthPainting:
    """Build TruthPainting from per-sample sequences of (start, end, hap1, hap2) marker-index tuples."""
    offsets = [0]
    starts: list[int] = []
    ends: list[int] = []
    hap1: list[int] = []
    hap2: list[int] = []
    for sample_chunks in chunks_per_sample:
        for s, e, h1, h2 in sample_chunks:
            starts.append(int(s))
            ends.append(int(e))
            hap1.append(int(h1))
            hap2.append(int(h2))
        offsets.append(len(starts))
    return TruthPainting(
        np.asarray(offsets, dtype=np.int64),
        np.asarray(starts, dtype=np.int64),
        np.asarray(ends, dtype=np.int64),
        np.asarray(hap1, dtype=np.int32),
        np.asarray(hap2, dtype=np.int32),
    )


def make_crossovers(
    rows: Sequence[tuple[int, str, str, int, int, Sequence[float]]],
) -> TruthCrossovers:
    """Build TruthCrossovers from (child_index, child, parent, parent_slot, cohort_index, positions) rows."""
    lengths = [len(r[5]) for r in rows]
    positions = (
        np.concatenate([np.asarray(r[5], dtype=np.float64) for r in rows]).astype(np.float64)
        if rows and any(lengths)
        else np.empty(0, dtype=np.float64)
    )
    return TruthCrossovers(
        child_index=np.asarray([r[0] for r in rows], dtype=np.int64),
        child=tuple(r[1] for r in rows),
        parent=tuple(r[2] for r in rows),
        parent_slot=np.asarray([r[3] for r in rows], dtype=np.int8),
        cohort_index=np.asarray([r[4] for r in rows], dtype=np.int64),
        offsets=np.concatenate(([0], np.cumsum(lengths))).astype(np.int64),
        positions=positions,
    )


def make_contig_truth(
    sample_ids: Sequence[str],
    positions: np.ndarray,
    alleles: np.ndarray,
    founder_haplotypes: np.ndarray,
    *,
    painting: TruthPainting | None = None,
    crossovers: TruthCrossovers | None = None,
    structure: StructureTruth | None = None,
) -> ContigTruth:
    """Build a valid ContigTruth whose founder_haplotypes equals the supplied [F, L] int8 array."""
    sample_ids = tuple(sample_ids)
    positions = np.asarray(positions, dtype=np.int64)
    alleles = np.asarray(alleles, dtype=np.int8)
    founders = np.asarray(founder_haplotypes, dtype=np.int8)
    n_founders, n_sites = founders.shape
    n_samples = len(sample_ids)
    if painting is None:
        h2 = 1 if n_founders > 1 else 0
        painting = make_painting([[(0, n_sites, 0, h2)] for _ in range(n_samples)])
    if crossovers is None:
        crossovers = make_crossovers(())
    mosaics = FounderMosaics(
        offsets=np.arange(n_founders + 1, dtype=np.int64),
        start=np.zeros(n_founders, dtype=np.int64),
        source=np.arange(n_founders, dtype=np.int32),
    )
    return ContigTruth(
        sample_ids=sample_ids,
        positions=positions,
        alleles=alleles,
        painting=painting,
        crossovers=crossovers,
        source_haplotypes=founders,
        source_id=np.arange(n_founders, dtype=np.int32),
        source_population=np.zeros(n_founders, dtype=np.int32),
        total_sources=n_founders,
        reference_derived=np.zeros(n_sites, dtype=bool),
        founder_mosaics=mosaics,
        source_painting=painting,
        flips=TruthFlips(np.zeros(2 * n_samples + 1, dtype=np.int64), np.empty(0, dtype=np.int64)),
        dropped_positions=np.empty(0, dtype=np.int64),
        structure=structure,
    )


def make_phase_arrays(
    sample_ids: Sequence[str],
    positions: np.ndarray,
    calls: np.ndarray,
    *,
    component_ids: np.ndarray | None = None,
    frame_undetermined: np.ndarray | None = None,
    phase_breaks: Sequence[Sequence[int]] | None = None,
) -> dict:
    """Build a PhaseArrays dictionary matching the family_phase evaluation input contract."""
    positions = np.asarray(positions, dtype=np.int64)
    calls = np.asarray(calls, dtype=np.int8)
    n_samples, n_sites, _ = calls.shape
    if component_ids is None:
        component_ids = np.zeros(n_sites, dtype=np.int32)
    breaks_arr = None
    offsets_arr = None
    if phase_breaks is not None:
        lengths = [len(b) for b in phase_breaks]
        offsets_arr = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
        breaks_arr = (
            np.concatenate([np.asarray(b, dtype=np.int64) for b in phase_breaks]).astype(np.int64)
            if any(lengths)
            else np.empty(0, dtype=np.int64)
        )
    return dict(
        sample_ids=tuple(sample_ids),
        positions=positions,
        component_ids=np.asarray(component_ids, dtype=np.int32),
        calls=calls,
        frame_undetermined=frame_undetermined,
        phase_breaks=breaks_arr,
        phase_break_offsets=offsets_arr,
    )


def make_recombination(
    contig: str,
    sample_ids: Sequence[str],
    edges: Sequence[tuple[int, int]],
    *,
    crossovers: Sequence[Sequence[tuple[float, float]]] | None = None,
    reported: Sequence[Sequence[tuple[int, int]]] | None = None,
    spans: Sequence[Sequence[tuple[float, float]]] | None = None,
    expected: Sequence[Sequence[float]] | None = None,
    exposure: Sequence[Sequence[float]] | None = None,
) -> Recombination:
    """Build a real Recombination contract object from compact per-edge lists."""
    n_edges = len(edges)
    crossovers = crossovers if crossovers is not None else [() for _ in range(n_edges)]
    reported = reported if reported is not None else [
        [(int(lo), int(hi)) for lo, hi in edge_xo] for edge_xo in crossovers
    ]
    spans = spans if spans is not None else [() for _ in range(n_edges)]

    xo_offsets = np.concatenate(([0], np.cumsum([len(x) for x in crossovers]))).astype(np.int64)
    flat_xo = [
        [float(lo), float(hi), 1.0, 1.0, 0.0] for edge_xo in crossovers for lo, hi in edge_xo
    ]
    xo_arr = np.asarray(flat_xo, dtype=np.float64).reshape(-1, 5)
    flat_rep = [[int(lo), int(hi)] for edge_rep in reported for lo, hi in edge_rep]
    rep_arr = np.asarray(flat_rep, dtype=np.int64).reshape(-1, 2)

    span_offsets = np.concatenate(([0], np.cumsum([len(s) for s in spans]))).astype(np.int64)
    flat_spans = [[float(lo), float(hi), 0.0] for edge_sp in spans for lo, hi in edge_sp]
    spans_arr = np.asarray(flat_spans, dtype=np.float64).reshape(-1, 3)

    if expected is None:
        expected_arr = np.zeros((n_edges, 1), dtype=np.float64)
    else:
        expected_arr = np.asarray(expected, dtype=np.float64)
        if expected_arr.ndim == 1:
            expected_arr = expected_arr[:, None]
    n_bins = expected_arr.shape[1]
    if exposure is None:
        exposure_arr = np.zeros((n_edges, n_bins), dtype=np.float64)
    else:
        exposure_arr = np.asarray(exposure, dtype=np.float64)
        if exposure_arr.ndim == 1:
            exposure_arr = exposure_arr[:, None]

    edges_bp = np.arange(n_bins + 1, dtype=np.float64) * 1000.0
    zeros_b = np.zeros(n_bins, dtype=np.float64)
    rec_map = RecombinationMap(
        edges_bp=edges_bp,
        crossover_count=zeros_b,
        exposure_meiosis_bp=zeros_b,
        expected_crossovers=zeros_b,
        called_exposure_meiosis_bp=zeros_b,
        called_rate_cM_per_Mb=zeros_b,
        covered_bp=zeros_b,
        effective_meioses=zeros_b,
        rate_cM_per_Mb=zeros_b,
        cM_on_covered_bp=zeros_b,
        cumulative_observed_cM=np.zeros(n_bins + 1, dtype=np.float64),
    )
    summary = RecombinationSummary(
        contig=contig,
        meioses=n_edges,
        observable_meioses=n_edges,
        crossovers=len(xo_arr),
        expected_crossovers=float(expected_arr.sum()),
        unresolved_bins=0,
        exposure_meiosis_bp=float(exposure_arr.sum()),
        covered_bp=0.0,
        cumulative_observed_cM=0.0,
        uncovered_bins=0,
        order_breakpoints=0,
        order_breakpoint_masked_sites=0,
        junction_loci=0,
        junction_loci_flagged=0,
        family_phase_converged=True,
    )
    return Recombination(
        contig=contig,
        sample_ids=tuple(sample_ids),
        edge_parent=np.asarray([e[0] for e in edges], dtype=np.int64),
        edge_child=np.asarray([e[1] for e in edges], dtype=np.int64),
        edge_slot=np.zeros(n_edges, dtype=np.int64),
        crossover_offsets=xo_offsets,
        crossovers=xo_arr,
        reported_intervals=rep_arr,
        in_reversed_segment=np.zeros(len(xo_arr), dtype=bool),
        callable_offsets=span_offsets,
        callable_spans=spans_arr,
        marker_counts=np.zeros((n_edges, 3), dtype=np.int64),
        expected_crossovers=expected_arr,
        exposure=exposure_arr,
        map=rec_map,
        junctions=(),
        order_breakpoints=None,
        summary=summary,
    )


def make_parent_edges(sample_ids: Sequence[str], edges: Sequence[tuple[int, int]]) -> ParentEdges:
    """Build ParentEdges from (parent_idx, child_idx) pairs."""
    n = len(sample_ids)
    parents = np.asarray([e[0] for e in edges], dtype=np.int64)
    children = np.asarray([e[1] for e in edges], dtype=np.int64)
    slots = np.zeros(len(edges), dtype=np.int64)
    counts = np.bincount(children, minlength=n) if len(edges) else np.zeros(n, dtype=np.int64)
    return ParentEdges(
        sample_ids=tuple(sample_ids),
        parents=parents,
        children=children,
        slots=slots,
        observed_parent_minimum=counts.astype(np.int64),
        observed_parent_maximum=np.full(n, 2, dtype=np.int64),
    )


@dataclass(frozen=True)
class StubPedigree:
    """Minimal Pedigree view carrying the fields read by evaluation orchestration."""

    sample_ids: tuple[str, ...]
    calls: PedigreeCalls
    edges: ParentEdges
    second_parent_sets: tuple[SecondParentSet, ...] = ()
    undirected_pairs: tuple = ()


@dataclass
class StubEvaluationReader:
    """In-memory EvaluationReader for OU31 orchestration unit tests."""

    root: Path
    checkpoints: Path
    _contigs: tuple[str, ...]
    manifest: SimulationManifest | None
    truths: Mapping[str, ContigTruth] = field(default_factory=dict)
    panels: Mapping[tuple[str, str], Sequence[StagePanel]] = field(default_factory=dict)
    pedigree_product: StubPedigree | None = None
    phases: Mapping[str, object] = field(default_factory=dict)
    recombinations: Mapping[str, Recombination] = field(default_factory=dict)

    @property
    def contigs(self) -> tuple[str, ...]:
        return self._contigs

    def simulation_manifest(self) -> SimulationManifest | None:
        return self.manifest

    def simulation_truth(self, contig: str) -> ContigTruth:
        return self.truths[contig]

    def stage_present(self, contig: str, stage: str) -> bool:
        if stage == "family_phase":
            return contig in self.phases
        if stage == "recombination":
            return contig in self.recombinations
        if stage == "pedigree":
            return self.pedigree_product is not None
        return (contig, stage) in self.panels

    def stage_panels(self, contig: str, stage: str) -> Sequence[StagePanel]:
        return self.panels[(contig, stage)]

    def pedigree(self) -> StubPedigree | None:
        return self.pedigree_product

    def phase(self, contig: str):
        return self.phases.get(contig)

    def recombination(self, contig: str) -> Recombination | None:
        return self.recombinations.get(contig)


def make_complete_manifest(
    sample_ids: Sequence[str],
    contigs: Sequence[str],
    *,
    observed: PedigreeTable | None = None,
    seed: int = 42,
    state: str = COMPLETE,
) -> SimulationManifest:
    """Build a SimulationManifest with matching observed pedigree."""
    sample_ids = tuple(sample_ids)
    if observed is None:
        observed = PedigreeTable(
            samples=sample_ids,
            cohorts=tuple(0 for _ in sample_ids),
            parent1=tuple("" for _ in sample_ids),
            parent2=tuple("" for _ in sample_ids),
        )
    return SimulationManifest(
        state=state,
        requested_seed=seed,
        seed=seed,
        contigs=tuple(contigs),
        identity={"stage": "simulation"},
        sample_ids=sample_ids,
        observed=observed,
        generated=observed,
    )
