"""Describe chromosome evaluation inputs independently of execution and storage.

OU31 evaluates one chromosome per task. The application schedules these plain
records and supplies results readers; this layer imports neither engine nor stages.
The memory estimate is a report, never a scientific admission threshold.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypedDict, cast

import numpy as np

from ..contracts.pedigree import Pedigree
from ..contracts.phase import PhasedSamples
from ..contracts.recombination import Recombination
from ..contracts.roles import record_field
from ..results.panels import StagePanel
from ..simulation.truth import ContigTruth, SimulationManifest
from .parameters import TASK_ALLOWANCE_BYTES

__all__ = [
    "StagePanel",
    "ChromosomeInput",
    "ChromosomeEvaluation",
    "EvaluationTask",
    "EvaluationReader",
    "evaluate_task",
    "plan_evaluation",
]


MetricValue = str | int | float | None | list[int] | dict[str, int]
MetricRow = dict[str, MetricValue]


class PhaseArrays(TypedDict):
    """Released observations on the phase product's own sample and site axes."""

    sample_ids: tuple[str, ...]
    positions: np.ndarray
    component_ids: np.ndarray
    calls: np.ndarray
    frame_undetermined: np.ndarray | None
    phase_breaks: np.ndarray | None
    phase_break_offsets: np.ndarray | None


@dataclass(frozen=True)
class ChromosomeInput:
    """Only the original-axis products selected for one contig, plus its truth.

    Founder stages preserve pipeline/request order; phase is the released product's
    named arrays, recombination supplies the interval views of its contract.
    """

    contig: str
    truth: ContigTruth
    founders: Mapping[str, Sequence[StagePanel]]
    phase: PhaseArrays | None = None
    recombination: Recombination | None = None


@dataclass(frozen=True)
class ChromosomeEvaluation:
    """Sparse rows whose absent keys remain absent in JSON and CSV rendering."""

    chromosome: MetricRow = record_field("report", units="1", dtype="json")
    founders: list[MetricRow] = record_field("report", units="1", dtype="json")
    components: list[MetricRow] = record_field("report", units="1", dtype="json")
    matches: list[MetricRow] = record_field("report", units="1", dtype="json")
    phase_groups: list[MetricRow] = record_field("report", units="1", dtype="json")
    skipped: list[str] = record_field("report", units="1", dtype="json")

    def parts(self) -> tuple[Any, ...]:
        """Return the carried collection order; callers own these fresh row objects."""
        return self.chromosome, self.founders, self.components, self.matches, self.phase_groups, self.skipped


class EvaluationReader(Protocol):
    """Read selected original-axis products without exposing stage implementations."""

    root: Path
    checkpoints: Path

    @property
    def contigs(self) -> tuple[str, ...]: ...

    def simulation_manifest(self) -> SimulationManifest | None: ...
    def simulation_truth(self, contig: str) -> ContigTruth: ...
    def stage_present(self, contig: str, stage: str) -> bool: ...
    def stage_panels(self, contig: str, stage: str) -> Sequence[StagePanel]: ...
    def pedigree(self) -> Pedigree | None: ...
    def phase(self, contig: str) -> PhasedSamples | PhaseArrays | None: ...
    def recombination(self, contig: str) -> Recombination | None: ...


@dataclass(frozen=True)
class EvaluationTask:
    """A chromosome selection in manifest order; the caller gives its thread team."""

    contig: str
    names: tuple[str, ...]
    founder_stages: tuple[str, ...]
    requested: tuple[str, ...]
    parent_counts: np.ndarray | None = None

    def product_names(self) -> tuple[str, ...]:
        """All stage products this task may read (including automatic family_phase/recombination)."""
        automatic = self.requested in (("available",), ("all",))
        downstream = tuple(stage for stage in ("family_phase", "recombination") if automatic or stage in self.requested)
        return (*self.founder_stages, *downstream)

    def working_set_bytes(self, truth_bytes: int, product_bytes: Sequence[int]) -> int:
        """Report the carried decoded-record estimate with its fixed worker allowance."""
        return (truth_bytes + max(product_bytes, default=0)) * 5 // 4 + TASK_ALLOWANCE_BYTES


def _load_phase_arrays(reader: EvaluationReader, contig: str) -> PhaseArrays | None:
    """Load one contig's phase product into a plain PhaseArrays dict and release the wrapper."""
    raw_phase = reader.phase(contig)
    if raw_phase is None:
        return None
    if isinstance(raw_phase, Mapping):
        return cast(PhaseArrays, raw_phase)
    return cast(
        PhaseArrays,
        {
            name: getattr(raw_phase, name)
            for name in (
                "sample_ids",
                "positions",
                "component_ids",
                "calls",
                "frame_undetermined",
                "phase_breaks",
                "phase_break_offsets",
            )
        },
    )


def evaluate_task(task: EvaluationTask, reader: EvaluationReader) -> ChromosomeEvaluation:
    """Load and release each stage product one at a time while scoring a contig."""
    from .evaluate import _score_contig_products

    truth = reader.simulation_truth(task.contig)
    if getattr(reader, "truth_sidecar", None) is not None:
        return _evaluate_projected(task, reader, truth)
    return _score_contig_products(
        task.contig,
        truth,
        task.names,
        task.requested,
        task.founder_stages,
        load_panels=lambda stage: reader.stage_panels(task.contig, stage),
        load_phase=lambda: _load_phase_arrays(reader, task.contig),
        load_recombination=lambda: reader.recombination(task.contig),
        parent_counts=task.parent_counts,
    )


class _TruthEvaluationReader:
    """Give the native planner a sidecar pedigree without inventing run truth."""

    def __init__(self, reader, truth):
        from dataclasses import replace

        from ..core.errors import InputError

        self.reader, self.truth_sidecar = reader, truth
        self.root, self.checkpoints, self.contigs = reader.root, reader.checkpoints, reader.contigs
        names = tuple(reader.manifest["sample_ids"])
        manifest = truth.manifest
        if manifest.observed is None:
            raise InputError("complete observation truth has no observed pedigree")
        by_name = {name: i for i, name in enumerate(manifest.sample_ids)}
        if len(set(names)) != len(names) or set(names) - set(by_name):
            raise InputError("run sample axis differs from observation truth")
        self._manifest = replace(
            manifest,
            sample_ids=names,
            observed=manifest.observed.take(np.asarray([by_name[n] for n in names], np.int64)),
        )

    def __getattr__(self, name):
        reader = self.__dict__.get("reader")
        if reader is None:
            raise AttributeError(name)
        return getattr(reader, name)

    def simulation_manifest(self):
        return self._manifest

    def simulation_truth(self, contig):
        return self.truth_sidecar.truth(contig)


def plan_evaluation(reader, *, truth=None, stages=("available",), contigs=None):
    """Plan native or VCF-route evaluation, returning the reader used by tasks.

    A run without a simulation manifest requires an explicitly bound truth
    sidecar. The native planner still validates all requested stage publications.
    Callers dispatch the returned tasks with the returned evaluation reader.
    """
    from .evaluate import plan_evaluation as native_plan

    requested = tuple(stages)
    contigs_arg = None if contigs is None else tuple(contigs)
    if truth is None:
        report, tasks = native_plan(reader, stages=requested, contigs=contigs_arg)
        return report, tasks, reader
    from ..results.truth import TruthSidecar

    sidecar = truth if isinstance(truth, TruthSidecar) else TruthSidecar(truth)
    evaluates_pedigree = requested in (("available",), ("all",)) or "pedigree" in requested
    validate_contigs = None if evaluates_pedigree else contigs_arg
    sidecar.validate_run(reader, contigs=validate_contigs)
    evaluation_reader = _TruthEvaluationReader(reader, sidecar)
    report, tasks = native_plan(evaluation_reader, stages=requested, contigs=contigs_arg)
    report["observation_truth"] = sidecar.description()
    return report, tasks, evaluation_reader


def _validate_projected_axes(truth: ContigTruth, sites: np.ndarray, sample_ids: Sequence[str]) -> np.ndarray:
    """Validate projected position/sample axes against truth and return sample row indices."""
    from ..core.errors import InputError

    sites_arr = np.asarray(sites)
    if sites_arr.ndim != 1 or not np.issubdtype(sites_arr.dtype, np.integer):
        raise InputError("projected truth requires 1D integer positions")
    if len(sites_arr) > 1 and not bool(np.all(sites_arr[1:] > sites_arr[:-1])):
        raise InputError("projected positions must be strictly increasing")
    truth_pos = np.asarray(truth.positions)
    if len(sites_arr):
        cols = np.searchsorted(truth_pos, sites_arr)
        if np.any(cols >= len(truth_pos)) or not np.array_equal(truth_pos[cols], sites_arr):
            raise InputError("run sites are absent from observation truth")
    names = tuple(map(str, sample_ids))
    if len(set(names)) != len(names):
        raise InputError("projected truth requires unique sample identifiers")
    by_name = {name: idx for idx, name in enumerate(truth.sample_ids)}
    missing = [name for name in names if name not in by_name]
    if missing:
        raise InputError("run samples absent from observation truth")
    return np.asarray([by_name[name] for name in names], dtype=np.int64)


def _slice_truth_painting(painting, rows: np.ndarray):
    """Return a TruthPainting holding only the interval slices for sample indices ``rows``."""
    from ..simulation.truth import TruthPainting

    p_off = painting.offsets
    if len(rows) and int(rows[-1]) - int(rows[0]) + 1 == len(rows) and bool(np.all(rows[1:] == rows[:-1] + 1)):
        r0 = int(rows[0])
        r1 = int(rows[-1]) + 1
        lo = int(p_off[r0])
        hi = int(p_off[r1])
        return TruthPainting(
            offsets=np.asarray(p_off[r0 : r1 + 1] - lo, dtype=np.int64),
            start=np.ascontiguousarray(painting.start[lo:hi], dtype=np.int64),
            end=np.ascontiguousarray(painting.end[lo:hi], dtype=np.int64),
            hap1=np.ascontiguousarray(painting.hap1[lo:hi], dtype=np.int32),
            hap2=np.ascontiguousarray(painting.hap2[lo:hi], dtype=np.int32),
        )
    offsets = [0]
    starts = []
    ends = []
    hap1s = []
    hap2s = []
    for r in rows.tolist():
        lo, hi = int(p_off[r]), int(p_off[r + 1])
        offsets.append(offsets[-1] + (hi - lo))
        if hi > lo:
            starts.append(painting.start[lo:hi])
            ends.append(painting.end[lo:hi])
            hap1s.append(painting.hap1[lo:hi])
            hap2s.append(painting.hap2[lo:hi])
    empty_i64 = np.empty(0, dtype=np.int64)
    empty_i32 = np.empty(0, dtype=np.int32)
    return TruthPainting(
        offsets=np.asarray(offsets, dtype=np.int64),
        start=np.concatenate(starts) if starts else empty_i64,
        end=np.concatenate(ends) if ends else empty_i64,
        hap1=np.concatenate(hap1s) if hap1s else empty_i32,
        hap2=np.concatenate(hap2s) if hap2s else empty_i32,
    )


def _evaluate_projected(task: EvaluationTask, reader: EvaluationReader, truth: ContigTruth) -> ChromosomeEvaluation:
    """Score VCF-route products against a bound truth sidecar without deep-copying full truth arrays."""
    from dataclasses import replace
    from types import SimpleNamespace

    from ..core.errors import InputError
    from .evaluate import _phase_shares, _score_founder_stages, _score_recombination, phase_scores

    founder_truth: Any = truth
    if task.founder_stages and set(map(str, task.names)) != set(map(str, truth.sample_ids)):
        founder_rows = _validate_projected_axes(truth, np.empty(0, dtype=np.int64), task.names)
        founder_truth = SimpleNamespace(
            positions=truth.positions,
            founder_haplotypes=truth.founder_haplotypes,
            founder_mosaics=truth.founder_mosaics,
            painting=_slice_truth_painting(truth.painting, founder_rows),
            structure=truth.structure,
        )
    founders_rows, component_rows, matching_rows = _score_founder_stages(
        task.contig, founder_truth, task.founder_stages, lambda stage: reader.stage_panels(task.contig, stage)
    )
    row: MetricRow = dict(contig=task.contig, sites=len(truth.positions))
    phase_groups: list[MetricRow] = []
    skipped: list[str] = []
    axes = reader.observation_axes(task.contig)
    axes_positions = np.asarray(axes.positions)
    automatic = task.requested in (("available",), ("all",))
    reported: MetricRow = {}
    phase_scored = False

    if automatic or "family_phase" in task.requested:
        loaded_phase = _load_phase_arrays(reader, task.contig)
        if loaded_phase is not None:
            names = tuple(map(str, loaded_phase["sample_ids"]))
            truth_names = tuple(map(str, truth.sample_ids))
            phase_positions = np.asarray(loaded_phase["positions"])
            sample_rows = _validate_projected_axes(truth, phase_positions, names)
            if names == truth_names or len(sample_rows) == len(truth_names):
                # Identity or any full-sample permutation: phase_scores already aligns loaded_phase to score_names
                # via sample_order without copying truth.alleles.
                phase_truth: Any = truth
                score_names = truth_names
            else:
                from ..results.truth import _regular_slice

                row_sel: Any = _regular_slice(sample_rows)
                if row_sel is None:
                    row_sel = sample_rows
                sub_structure = (
                    None
                    if truth.structure is None
                    else replace(truth.structure, sample_carries=truth.structure.sample_carries[row_sel])
                )
                phase_truth = SimpleNamespace(
                    positions=truth.positions,
                    alleles=truth.alleles[row_sel],
                    structure=sub_structure,
                )
                score_names = names
            counts = None
            if task.parent_counts is not None:
                by_name = dict(zip(task.names, task.parent_counts, strict=True))
                counts = np.asarray([by_name[name] for name in score_names], np.int64)
            columns, phase_groups = phase_scores(loaded_phase, phase_truth, score_names, counts, contig=task.contig)
            del loaded_phase, phase_truth
            row.update(columns)
            _phase_shares(row)
            phase_scored = True
        elif not automatic:
            raise InputError(f"{task.contig}: no completed family phase")
        else:
            skipped.append(f"{task.contig}/family_phase")

    if not phase_scored:
        removed_count = len(truth.positions) - len(axes_positions)
        if removed_count:
            row["site_qc_removed_sites"] = int(removed_count)

    if automatic or "recombination" in task.requested:
        loaded_recomb = reader.recombination(task.contig)
        if loaded_recomb is not None:
            names = tuple(map(str, loaded_recomb.sample_ids))
            _validate_projected_axes(truth, axes_positions, names)
            map_metrics, reported = _score_recombination(loaded_recomb, truth, names, filter_children=set(names))
            del loaded_recomb
            row.update(map_metrics)
        elif not automatic:
            raise InputError(f"{task.contig}: no completed recombination map")
        else:
            skipped.append(f"{task.contig}/recombination")
    row.update(reported)
    return ChromosomeEvaluation(row, founders_rows, component_rows, matching_rows, phase_groups, skipped)
