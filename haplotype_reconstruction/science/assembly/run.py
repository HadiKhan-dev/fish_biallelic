"""Assembly hierarchy stop rules, level records and context transitions.

The stage level loop applies these transitions to both final and context assemblies.
Stages own publication, resume, clocks and refinement scheduling.
Method: docs/methods/assembly.md#u02. Inputs are borrowed without mutation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from haplotype_reconstruction.contracts.assembly import JoinSettings, LevelRecord, ReleaseFamily
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, LocalPanel, PreparedPanel
from haplotype_reconstruction.core.ties import TieSettings

from .alternatives import (
    COMPONENT_COUNT_NOT_REDUCED,
    CONTEXT_LEVELS_REACHED,
    ONLY_PHASE_BREAKS_REMAIN,
    SINGLE_COMPONENT,
)
from .evidence import AssemblyEvidence
from .parameters import AssemblyParameters


class Role(Enum):
    """The final hierarchy or a bounded local-selection context."""

    FINAL = "final"
    CONTEXT = "context"


@dataclass(frozen=True)
class AssemblyInputs:
    """Selected local panels, founder evidence and map on the same contig axes."""

    panels: tuple[LocalPanel, ...]
    evidence: AssemblyEvidence
    genetic_map: ChromosomeGeneticMap
    panels_identity: str | None = None
    search_alleles_reversed: bool = False
    # The posterior at which local selection releases an allele (its PathReleaseParameters.min_call_probability):
    # assembly reads the panels' stored posterior at this level (science.assembly.prepared.read_alleles).
    release_level: float = field(kw_only=True)
    # The fit that calibrated the panels' posterior (science.shared.calibration.CalibrationFit.summary), recorded in
    # the completion summary; None when the panels were not calibrated (a direct caller).
    calibration: Mapping[str, Any] | None = field(default=None, kw_only=True)
    # Optional pre-built prepared panels (e.g. reused from read-memory construction when read_classes > 1).
    prepared: tuple[PreparedPanel, ...] | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class AssemblyResult:
    """Prepared panels and components, with all executed level decisions."""

    prepared: tuple[PreparedPanel, ...]
    components: tuple[FounderComponent, ...]
    levels: tuple[LevelRecord, ...]
    release_alternatives: tuple[ReleaseFamily, ...] = ()


def stop_reason(role: Role, levels: int | None, level: int, before: int, components, minimum_levels: int) -> str | None:
    """First matching stop reason, evaluated on joined components before refinement."""
    after = len(components)
    if after == 1:
        return SINGLE_COMPONENT
    if level >= 2 and after >= before:
        return COMPONENT_COUNT_NOT_REDUCED
    if role is Role.CONTEXT:
        assert levels is not None
        return CONTEXT_LEVELS_REACHED if level >= levels else None
    if level >= minimum_levels and all(c.break_after is not None for c in components[:-1]):
        return ONLY_PHASE_BREAKS_REMAIN
    return None


def continue_hierarchy_level(
    components,
    prepared,
    evidence: AssemblyEvidence,
    parameters: AssemblyParameters,
    genetic_map: ChromosomeGeneticMap,
    ties: TieSettings,
    *,
    level: int,
    role: Role,
    levels: int | None,
    release_alternatives=(),
    release_level: float | None = None,
    run_task=None,
):
    """Unified single- and multi-level hierarchy continuation step (F094).

    Plans one level reusing ``evidence._weight_cache`` so unchanged singleton/terminal/pass-through
    components avoid redundant re-materialization and neutral scans across L1->L2->L3->L4, executes
    only genuinely multi-component join tasks (passing singletons straight through by reference),
    composes the output, and evaluates the exact ``level_record`` / ``stop_reason`` transition.
    """
    from .hierarchy.batch import run_batch
    from .hierarchy.level import compose_level, plan_level

    settings = join_settings(parameters, genetic_map, level, ties, corrected=evidence.correction_weight)
    planned = plan_level(
        components,
        prepared,
        evidence,
        settings,
        batch_size=parameters.batch_size,
        min_informative=max(1, int(parameters.min_boundary_informative_samples)),
        release_alternatives=release_alternatives,
        release_level=release_level,
    )
    executor = (lambda task: run_batch(task, evidence.scoring, None)) if run_task is None else run_task
    results = {task.index: executor(task) for task in planned.tasks}
    output = compose_level(planned, results)
    record = level_record(level, len(components), output, parameters, role, levels)
    return output, record


def initial_components(prepared) -> tuple[FounderComponent, ...]:
    """One identity row-path component per prepared panel, in genomic order."""
    return tuple(FounderComponent(i, i + 1, np.arange(p.rows, dtype=np.int32)[:, None]) for i, p in enumerate(prepared))


def next_context(level: int, refined, joined, previous):
    """Retain refined then unrefined L1 paths; later levels cannot reorder them."""
    return (*refined, *joined) if level == 1 else previous


def join_settings(
    parameters: AssemblyParameters, genetic_map: ChromosomeGeneticMap, level: int, ties: TieSettings, *,
    corrected: bool | float = False,
) -> JoinSettings:
    """Capture the owned parameter records and the batch context. ``corrected``: boolean flag or continuous
    stay-mass weight in [0, 1] (AssemblyEvidence.correction_weight, D05-01)."""

    return JoinSettings(
        parameters.linker,
        parameters.join,
        parameters.count_rule,
        parameters.recombination_tolerance,
        level == 1,
        genetic_map,
        reverse=ties.reverse,
        tie_keep=ties.keep,
        corrected=corrected if isinstance(corrected, bool) else float(corrected),
        census=ties.census,
    )


def level_record(
    level: int, before: int, result: Any, parameters: AssemblyParameters, role: Role, levels: int | None
) -> LevelRecord:
    """Record the hierarchy decision independently of subsequent refinement."""
    return LevelRecord(
        level=level,
        batch_size=parameters.batch_size,
        components_before=before,
        components_after=len(result.components),
        stop_reason=stop_reason(role, levels, level, before, result.components, parameters.minimum_levels),
        plan=result.plan,
        joins=result.joins,
        log_likelihoods=result.log_likelihoods,
        reused_joins=result.reused,
        boundary_joint=tuple(int(x) for x in result.partition.joint),
        shadows=result.shadows,
    )
