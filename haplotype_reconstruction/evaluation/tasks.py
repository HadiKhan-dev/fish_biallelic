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
    from ..core.errors import InputError
    from .evaluate import (
        REPORTED_INTERVAL_COLUMNS,
        _phase_shares,
        map_counts,
        phase_scores,
        prepare_founder_truth,
        score_founder_stage,
        true_crossover_events,
        true_switch_events,
    )

    truth = reader.simulation_truth(task.contig)
    if getattr(reader, "truth_sidecar", None) is not None:
        return _evaluate_projected(task, reader, truth)

    automatic = task.requested in (("available",), ("all",))
    if tuple(truth.sample_ids) != tuple(task.names):
        raise InputError(f"{task.contig}: simulation truth sample axis differs")
    founders_rows: list[MetricRow] = []
    component_rows: list[MetricRow] = []
    matching_rows: list[MetricRow] = []
    phase_groups: list[MetricRow] = []
    skipped: list[str] = []
    if task.founder_stages:
        prepared_truth = prepare_founder_truth(truth)
        for stage in task.founder_stages:
            stage_panels = reader.stage_panels(task.contig, stage)
            summary, components, matches = score_founder_stage(
                stage, stage_panels, contig=task.contig, prepared_truth=prepared_truth
            )
            del stage_panels
            founders_rows.append(summary)
            component_rows.extend(components)
            matching_rows.extend(matches)
        del prepared_truth
    row: MetricRow = dict(contig=task.contig, sites=len(truth.positions))
    reported: dict[str, Any] = {}
    if automatic or "family_phase" in task.requested:
        phase = _load_phase_arrays(reader, task.contig)
        if phase is not None:
            columns, phase_groups = phase_scores(
                phase, truth, task.names, task.parent_counts, contig=task.contig
            )
            del phase
            row.update(columns)
            _phase_shares(row)
        elif not automatic:
            raise InputError(f"{task.contig}: no completed family phase")
        else:
            skipped.append(f"{task.contig}/family_phase")
    if automatic or "recombination" in task.requested:
        recombination = reader.recombination(task.contig)
        if recombination is not None:
            switches = None if truth.structure is None else true_switch_events(truth.crossovers, truth.structure)
            map_metrics = map_counts(
                recombination, true_crossover_events(truth.crossovers), task.names, switches
            )
            del recombination
            reported = {key: map_metrics.pop(key) for key in REPORTED_INTERVAL_COLUMNS}
            row.update(map_metrics)
        elif not automatic:
            raise InputError(f"{task.contig}: no completed recombination map")
        else:
            skipped.append(f"{task.contig}/recombination")
    row.update(reported)
    return ChromosomeEvaluation(row, founders_rows, component_rows, matching_rows, phase_groups, skipped)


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


def _evaluate_projected(task, reader, truth, founders=None, phase=None, recombination=None):
    """Use two independent truth views without changing any scoring arithmetic.

    Streams each stage one at a time when not preloaded, and reuses the projected truth
    across family_phase and recombination whenever their position and sample axes match.
    """
    from ..core.errors import InputError
    from ..results.truth import project_truth
    from .evaluate import evaluate_chromosome, prepare_founder_truth, score_founder_stage

    founders_rows: list[MetricRow] = []
    component_rows: list[MetricRow] = []
    matching_rows: list[MetricRow] = []
    if founders is None:
        if task.founder_stages:
            prepared_truth = prepare_founder_truth(truth)
            for stage in task.founder_stages:
                stage_panels = reader.stage_panels(task.contig, stage)
                summary, components, matches = score_founder_stage(
                    stage, stage_panels, contig=task.contig, prepared_truth=prepared_truth
                )
                del stage_panels
                founders_rows.append(summary)
                component_rows.extend(components)
                matching_rows.extend(matches)
            del prepared_truth
        row: MetricRow = dict(contig=task.contig, sites=len(truth.positions))
    else:
        full = evaluate_chromosome(
            ChromosomeInput(task.contig, truth, founders), truth.sample_ids, task.founder_stages or ("pedigree",)
        )
        row = dict(full.chromosome)
        founders_rows, component_rows, matching_rows = full.founders, full.components, full.matches

    phase_groups: list[MetricRow] = []
    skipped: list[str] = []
    axes = reader.observation_axes(task.contig)
    # The native route's columns (docs/user/outputs.md): ``sites`` stays the truth marker count (full.chromosome) and
    # the truth sites absent from the analysed axis are site_qc_removed_sites (only when some are, so the totals and
    # the interpretation say that every count is over the kept sites); qc_removed_positions lists them.
    removed = np.setdiff1d(truth.positions, axes.positions)
    row["qc_removed_positions"] = removed.tolist()
    if len(removed):
        row["site_qc_removed_sites"] = len(removed)
    automatic = task.requested in (("available",), ("all",))
    projected = None
    projected_positions: np.ndarray | None = None
    projected_names: tuple[str, ...] | None = None

    if automatic or "family_phase" in task.requested:
        loaded_phase = _load_phase_arrays(reader, task.contig) if phase is None else phase
        if loaded_phase is not None:
            names = tuple(loaded_phase["sample_ids"])
            phase_positions = np.asarray(loaded_phase["positions"])
            projected = project_truth(truth, phase_positions, names)
            projected_positions = phase_positions
            projected_names = names
            counts = None
            if task.parent_counts is not None:
                by_name = dict(zip(task.names, task.parent_counts, strict=True))
                counts = np.asarray([by_name[name] for name in names], np.int64)
            scored = evaluate_chromosome(
                ChromosomeInput(task.contig, projected, {}, loaded_phase), names, ("family_phase",), parent_counts=counts
            )
            del loaded_phase
            row.update({key: value for key, value in scored.chromosome.items() if key != "sites"})
            phase_groups.extend(scored.phase_groups)
        elif not automatic:
            raise InputError(f"{task.contig}: no completed family phase")
        else:
            skipped.append(f"{task.contig}/family_phase")

    if automatic or "recombination" in task.requested:
        loaded_recomb = reader.recombination(task.contig) if recombination is None else recombination
        if loaded_recomb is not None:
            names = tuple(loaded_recomb.sample_ids)
            if (
                projected is None
                or projected_names != names
                or projected_positions is None
                or not np.array_equal(projected_positions, axes.positions)
            ):
                projected = project_truth(truth, axes.positions, names)
            scored = evaluate_chromosome(
                ChromosomeInput(task.contig, projected, {}, recombination=loaded_recomb), names, ("recombination",)
            )
            del loaded_recomb
            # sites stays the truth marker count, as on the native route.
            row.update({key: value for key, value in scored.chromosome.items() if key != "sites"})
        elif not automatic:
            raise InputError(f"{task.contig}: no completed recombination map")
        else:
            skipped.append(f"{task.contig}/recombination")
    del projected
    return ChromosomeEvaluation(row, founders_rows, component_rows, matching_rows, phase_groups, skipped)
