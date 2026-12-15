"""Build explicit refinement capabilities and run one final refinement component task.

The caller supplies immutable component data, a declared team and record scope.
The stage chooses evidence/message storage and measures elapsed component time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from haplotype_reconstruction.contracts.assembly import ComponentRefinement, JoinedLevel, RefinedLevel
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.engine.cpu import current_budget
from haplotype_reconstruction.engine.graph import Expansion, ResultRef
from haplotype_reconstruction.science.assembly.parameters import AssemblyParameters
from haplotype_reconstruction.science.assembly.refinement.capabilities import RefinementExecution, RefinementRecords
from haplotype_reconstruction.store.protocol import claim

if TYPE_CHECKING:
    from .final import AssemblySession, HierarchyState
    from .records import RecordCapability
from time import perf_counter

from haplotype_reconstruction.engine.workers import SharedArrayRef
from haplotype_reconstruction.science.assembly.refinement.component_workspace import ComponentWorkspace
from haplotype_reconstruction.science.assembly.refinement.run import MacroContext, RefinementSettings
from haplotype_reconstruction.science.assembly.refinement.run import refine_component as science_refine_component
from haplotype_reconstruction.science.assembly.refinement.window import RESIDENT_BYTES, resident_bytes, window_sites

from .completion import attached_scoring
from .storage import StoragePlan, Windows

# A component whose count-search work (costs.component_work: samples x sites x K^3) reaches this
# records every completed sweep and fit, so that an interrupted component resumes from them. Below
# it a component takes under about a minute (TroMau census: median 41 s near the threshold, at
# most 48 s below it), so recomputing it costs little and its records would only add I/O.
FIT_RECORD_WORK = 500_000_000


def refine_component(
    number: int,
    component: FounderComponent,
    panels: Sequence[PreparedPanel],
    evidence: NDArray[np.float32],
    context: MacroContext | None,
    settings: RefinementSettings,
    team: RefinementExecution,
    records: RefinementRecords | None = None,
    *,
    incoming: tuple = (),
    storage: StoragePlan | None = None,
) -> tuple[FounderComponent, ComponentRefinement]:
    """Return (FounderComponent, ComponentRefinement) on the original block span.

    records is an optional load/save/scoped capability; the stage owner chooses
    whether to record small fits. Explicit storage overrides are replay controls.
    """
    storage = StoragePlan() if storage is None else storage
    started = perf_counter()

    def windows_factory(
        evidence: NDArray[np.float32], kept: NDArray[np.bool_], partial: NDArray[np.bool_], hazards: NDArray[np.float64]
    ) -> Windows:
        samples, sites = evidence.shape[:2]
        resident = (
            resident_bytes(samples, sites, int(partial.sum())) <= RESIDENT_BYTES
            if storage.resident is None
            else storage.resident
        )
        capacity = window_sites(samples) if storage.capacity is None else storage.capacity
        return Windows(evidence, kept, partial, hazards, resident=resident, capacity=capacity)

    if component.stop - component.start < 2 or component.founders < 2:
        return science_refine_component(
            number, component, panels, context, settings, team, records, incoming=incoming, workspace=None
        )
    with team.scope():
        workspace = ComponentWorkspace(
            panels,
            evidence,
            surrogate_one_bin_morgans=settings.config.surrogate_one_bin_morgans,
            surrogate_max_bins_per_block=settings.config.surrogate_max_bins_per_block,
            genetic_map=settings.genetic_map,
            genotype_error=settings.config.genotype_error,
            reset_rate=settings.config.reset_rate,
            map_probability_floor=settings.config.map_probability_floor,
            windows_factory=windows_factory,
            message_step=storage.message_step,
            search_alleles_reversed=settings.search_alleles_reversed,
            corrected=settings.corrected,
        )
        component, result = science_refine_component(
            number,
            component,
            panels,
            context,
            settings,
            team,
            records,
            incoming=incoming,
            workspace=workspace,
        )
    return component, replace(result, elapsed_seconds=perf_counter() - started)


def refine(
    *, session: AssemblySession, state: HierarchyState, joined: JoinedLevel, cores: int = 1
) -> RefinedLevel | Expansion:
    """assembly callback: resume components or expand independent final refinement component tasks.

    Results and continuation families return in genomic component order. Each
    component's identity binds its exact ordered coarse context.
    Components whose work reaches FIT_RECORD_WORK record their sweeps and fits (an I/O policy with
    no scientific effect); direct replay may request it for any component.
    """
    from haplotype_reconstruction.engine.graph import ResourceRequest, Task
    from haplotype_reconstruction.engine.lanes import minimum_teams
    from haplotype_reconstruction.science.assembly.refinement.costs import component_task_bytes, component_work
    from haplotype_reconstruction.science.assembly.refinement.run import bin_floor, macro_context
    from haplotype_reconstruction.stages.framework import Expansion

    from .records import RecordCapability, component_derivation, refined_key

    parameters = cast(AssemblyParameters, session.parameters)
    config = parameters.refinement
    settings = RefinementSettings(
        config,
        bin_floor(state.level, state.prepared, config),
        parameters.count_rule,
        state.level,
        session.inputs.genetic_map,
        session.ties.reverse,
        session.ties.census,
        search_alleles_reversed=session.inputs.search_alleles_reversed,
        corrected=session.inputs.evidence.corrected,
        preserve_self_gate=bool(state.level == 1 and joined.record.stop_reason is None),
    )
    records = None if session.records is None else session.records.scoped(refined_key(state.level))
    results: list[Any] = []
    pending_specs: list[tuple[int, FounderComponent, tuple[PreparedPanel, ...], Any, tuple, RecordCapability | None, Any, int, int]] = []
    started = perf_counter()
    samples = int(session.inputs.evidence.samples)
    batch_ctx = records.file.batch() if (records is not None and joined.components) else nullcontext()
    with batch_ctx:
        for number, component in enumerate(joined.components):
            name = f"{number:05d}"
            panels = tuple(state.prepared[component.start : component.stop])
            context = macro_context(component, state.l1_context)
            incoming = tuple(
                dict(f)
                for f in joined.release_alternatives
                if int(f["start"]) < component.stop and int(f["stop"]) > component.start
            )
            bound = None
            if records is not None:
                identity = component_derivation(
                    records.identity,
                    component,
                    level=state.level,
                    context=context,
                    parameters=settings,
                )
                bound = RecordCapability(records.file, records.prefix, identity)
                saved = bound.load(name)
                if saved is not None:
                    results.append(_decode_component(saved))
                    continue
            key = replace(session.parent, unit=f"{session.parent.unit}.refine{state.level}.{name}")
            work = component_work(samples, sum(panel.sites for panel in panels), component.founders)
            # Useful parallelism width for a component: sample-parallel HMM sweeps + K concurrent deletion refits.
            width = max(1, min(session.max_cores, max(samples, int(component.founders) * 2)))
            pending_specs.append((number, component, panels, context, incoming, bound, key, work, width))
            results.append(ResultRef(key))
    if not pending_specs:
        return _gather_level(settings, results, records, started)
    # Give solo/tail straggler components a minimum team sized to their useful width (A35-04 / A35-12)
    # and submit heaviest components first while preserving genomic component order in `results`.
    works = [spec[7] for spec in pending_specs]
    widths = [spec[8] for spec in pending_specs]
    teams = minimum_teams(works, widths, session.max_cores)
    tasks = []
    for spec, team in sorted(
        zip(pending_specs, teams, strict=True), key=lambda pair: (-pair[0][7], pair[0][0])
    ):
        number, component, panels, context, incoming, bound, key, work, width = spec
        working = component_task_bytes(
            panels,
            samples,
            component.founders,
            config,
            context=context,
            cores=min(session.max_cores, max(team, width)),
            incoming=incoming,
        )
        tasks.append(
            Task(
                key,
                _component_stage,
                args=(
                    number,
                    component,
                    panels,
                    session.inputs.evidence.scoring if session.storage is None else session.storage.scoring_ref,
                    context,
                    settings,
                    bound,
                    incoming,
                ),
                kwargs=dict(record_fits=work >= FIT_RECORD_WORK),
                resources=ResourceRequest(
                    team, max(team, session.max_cores), working_set_bytes=working, cost=work, width=width
                ),
                # Components are independent (each records its own scope): not pinned, so they run side by side across
                # the contig's lane rather than one at a time on the parent's worker.
                thread_argument="cores",
            )
        )
    gather = Task(
        replace(session.parent, unit=f"{session.parent.unit}.refine{state.level}.components"),
        _gather_level,
        args=(settings, tuple(results), records, started),
        depends_on=tuple(task.key for task in tasks),
        affinity=session.parent.scope,
    )
    return Expansion(tuple(tasks), gather)


def _decode_component(payload: Mapping[str, Any]) -> tuple[FounderComponent, ComponentRefinement]:
    """Restore the typed component and refinement record from one validated scope."""
    from .records import decode_components, decode_refinement

    (component,) = decode_components(payload["component"])
    return component, decode_refinement(payload["refinement"])


def _component_stage(
    number: int,
    component: FounderComponent,
    panels: Sequence[PreparedPanel],
    evidence: NDArray[np.float32] | SharedArrayRef,
    context: MacroContext | None,
    settings: RefinementSettings,
    records: RecordCapability | None,
    incoming: tuple,
    *,
    cores: int = 1,
    storage: StoragePlan | None = None,
    record_fits: bool = False,
) -> tuple[FounderComponent, ComponentRefinement]:
    """Run and atomically record one independently resumable component.

    With ``record_fits`` (and a record scope) every completed sweep and fit is published under the
    component's identity-checked scope, in the component's own progress container (store.progress), before the
    component record, so that a rerun of an interrupted component resumes its fits exactly where they stopped
    (fit.SweepEngine). The progress container is removed once the component record is published.
    """
    from haplotype_reconstruction.science.assembly.refinement.component_workspace import component_evidence

    from ..framework import close_progress, unit_progress
    from .records import RecordCapability, encode_components, encode_refinement
    from .team import RefinementTeam

    name = f"{number:05d}"
    ownership = (
        nullcontext(True)
        if records is None
        else claim(records.file, records.key(name), records.derivation(name), blocking=False)
    )
    with ownership as needed:
        if not needed:
            assert records is not None
            saved = records.load(name)
            assert saved is not None
            return _decode_component(saved)
        progress = None
        fit_records = None
        if records is not None and record_fits:
            progress = unit_progress(records.file, records.key(name), records.derivation(name))
            # The keys and derivations of the component's scope, in its own container.
            fit_records = RecordCapability(
                progress.records(name=records.file.name), records.key(name + "/fit"), records.derivation(name + "/fit")
            )
        team = RefinementTeam(cores, current_budget())
        # Work of one sample's component messages (core.kernels.sample_team): sites x K^2 diplotype cells.
        team.sample_work = int(sum(panel.sites for panel in panels)) * int(component.founders) ** 2
        with attached_scoring(evidence) as scoring:
            result = refine_component(
                number,
                component,
                panels,
                component_evidence(scoring, panels),
                context,
                settings,
                team,
                fit_records,
                incoming=incoming,
                storage=storage,
            )
        if records is not None:
            records.save(name, dict(component=encode_components([result[0]]), refinement=encode_refinement(result[1])))
        if progress is not None:
            close_progress(progress)
        return result


def _gather_level(
    settings: RefinementSettings,
    results: Sequence[tuple[FounderComponent, ComponentRefinement]],
    records: RecordCapability | None,
    started: float,
) -> RefinedLevel:
    """Publish the level census only after every component is complete."""
    from dataclasses import asdict

    from haplotype_reconstruction.contracts.assembly import RefinedLevel, ReleaseFamily
    from haplotype_reconstruction.science.assembly.refinement.run import summarise

    components = tuple(item[0] for item in results)
    refinements = tuple(item[1] for item in results)
    summary = summarise(
        settings.level, settings.min_sites_per_bin, refinements, perf_counter() - started
    )
    from .refinement_diagnostics import refinement_diagnostics

    census = dict(asdict(summary), cap_diagnostics=refinement_diagnostics(refinements))
    if records is not None:
        records.save("level", census)
    families = tuple(ReleaseFamily.from_mapping(family) for item in refinements for family in item.release_alternatives)
    return RefinedLevel(components, census, families)
