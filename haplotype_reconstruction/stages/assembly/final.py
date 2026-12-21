"""Resume final and context assemblies at completion, join and refinement seams.

Owns the sequential hierarchy and publication. Stop rules and L1 context order
come from science.assembly.run. Refinement is a caller-supplied final refinement stage action,
so storage and execution never enter science.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from haplotype_reconstruction.contracts.assembly import (
    AssemblyProduct,
    CompletionProduct,
    JoinedLevel,
    RefinedLevel,
)
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly import kernel_inventory
from haplotype_reconstruction.science.assembly.hierarchy.level import LevelOutput
from haplotype_reconstruction.science.assembly.parameters import AssemblyParameters
from haplotype_reconstruction.science.assembly.run import (
    AssemblyInputs,
    Role,
    initial_components,
    join_settings,
    level_record,
    next_context,
)
from haplotype_reconstruction.stages.framework import (
    Expansion, RecordKey, ResourceRequest, ResultRef, Task, TaskKey, gather_expansion,
)

from .completion import SharedEvidence, expand_completion
from .join_records import identity_value, objective_sites_mask, prepared_field_digests
from .levels import expand_level
from .records import (
    FINAL,
    RecordCapability,
    decode_joined,
    decode_product,
    decode_refined,
    encode_joined,
    encode_product,
    encode_refined,
    level_key,
    refined_key,
)

# Importing this stage registers its full numerical closure before engine warm-up.
KERNEL_MODULES = kernel_inventory.MODULES


@dataclass(frozen=True)
class AssemblySession:
    """One role's bound inputs, record capability and final refinement orchestration callback."""

    inputs: AssemblyInputs
    parameters: AssemblyParameters
    role: Role
    levels: int | None
    records: RecordCapability | None
    ties: TieSettings
    parent: TaskKey
    max_cores: int
    refine: Callable | None = None
    storage: SharedEvidence | None = None
    # The final role's post-exchange cavity-zipper gap refit (stages.assembly.gap_refit.GapRefitSource), or None.
    gap_refit: Any = None
    scratch: str | None = None  # the run's scratch base for oversized arrays


@dataclass(frozen=True)
class HierarchyState:
    """Reconstructible input of a level, including the ordered L1 alphabet."""

    prepared: tuple
    components: tuple
    level: int = 1
    records: tuple = ()
    alternatives: tuple = ()
    l1_context: tuple | None = None
    objective_mask: Any = None
    prepared_digests: Any = None


def macro_contexts(components: Sequence[Any], l1_context: Any) -> list[Any]:
    """Bucket refined and unrefined ordered L1 spans in two O(M + |l1|) scans."""
    from haplotype_reconstruction.science.assembly.refinement.run import macro_context

    if l1_context is None or not components:
        return [None] * len(components)
    if all(int(c.start) < int(c.stop) for c in components) and all(
        int(components[i].stop) <= int(components[i + 1].start) for i in range(len(components) - 1)
    ):
        starts = None
        previous = pos = -1
        reset = False
        buckets: list[list[Any]] = [[] for _ in components]
        for item in l1_context:
            start = int(item.start)
            if start < previous:
                # next_context concatenates two increasing runs, refined first.
                # Preserve input order for arbitrary nonhierarchical callers too.
                if reset and starts is None:
                    starts = [int(c.start) for c in components]
                reset = True
                pos = -1
            previous = start
            if starts is None:
                while pos + 1 < len(components) and int(components[pos + 1].start) <= start:
                    pos += 1
            else:
                pos = bisect_right(starts, start) - 1
            if pos >= 0 and int(item.stop) <= int(components[pos].stop):
                buckets[pos].append(item)
        return [macro_context(c, bucket) if bucket else None for c, bucket in zip(components, buckets, strict=True)]
    return [macro_context(c, l1_context) for c in components]


def start_assembly(session: AssemblySession, *, cores: int = 1) -> AssemblyProduct | Expansion:
    """Resume the product or publish the prepared panels, then enter the first level expansion."""
    if session.role is Role.CONTEXT and session.levels not in (1, 2):
        raise SettingsError("a context assembly requires levels 1 or 2")
    if session.role is Role.FINAL and session.levels is not None:
        raise SettingsError("final assembly needs an AS8 refinement stage and no level cap")
    return expand_completion(session.inputs, session.records, partial(completed, session), cores=cores)


def completed(
    session: AssemblySession, completion: CompletionProduct, *, cores: int = 1
) -> AssemblyProduct | Expansion:
    """Resume the product or enter the first level expansion of a completed contig."""
    stored = None if session.records is None or session.role is Role.CONTEXT else session.records.load(FINAL)
    if stored is not None:
        return decode_product(stored, prepared=completion.prepared)
    state = HierarchyState(completion.prepared, initial_components(completion.prepared))
    return advance(session, state, cores=cores)


def advance(session: AssemblySession, state: HierarchyState, *, cores: int = 1) -> AssemblyProduct | Expansion:
    """Load a joined level or expand its missing batch tasks."""
    records = session.records
    stored = None if records is None else records.load(level_key(state.level))
    if stored is not None:
        return after_join(session, state, decode_joined(stored))
    evidence = session.inputs.evidence
    objective_mask = state.objective_mask
    if objective_mask is None and evidence.corrected and evidence.scoring_identity is not None:
        objective_mask = objective_sites_mask(state.prepared, evidence.scoring.shape[1])
    prepared_digests = state.prepared_digests
    if prepared_digests is None and len(state.prepared) > 1:
        by_block = prepared_field_digests(state.prepared)
        if len(by_block) == len(state.prepared):
            prepared_digests = by_block
    if objective_mask is not state.objective_mask or prepared_digests is not state.prepared_digests:
        state = replace(state, objective_mask=objective_mask, prepared_digests=prepared_digests)
    key = replace(session.parent, unit=f"{session.parent.unit}.level{state.level}")
    return expand_level(
        state.components,
        state.prepared,
        evidence,
        join_settings(
            session.parameters, session.inputs.genetic_map, state.level, session.ties,
            corrected=evidence.correction_weight,
        ),
        batch_size=session.parameters.batch_size,
        min_informative=session.parameters.min_boundary_informative_samples,
        release_level=session.inputs.release_level,
        records=None if records is None else records.scoped(f"l{state.level}"),
        release_alternatives=state.alternatives,
        parent=key,
        callback=partial(joined, session, state),
        max_cores=session.max_cores,
        cores=cores,
        scoring_ref=None if session.storage is None else session.storage.scoring_ref,
        objective=objective_mask if (evidence.corrected and evidence.scoring_identity is not None) else None,
        prepared_digests=prepared_digests,
    )


def joined(session: AssemblySession, state: HierarchyState, result: LevelOutput) -> AssemblyProduct | Expansion:
    """Persist the join decision before any final-role refinement starts."""
    record = level_record(state.level, len(state.components), result, session.parameters, session.role, session.levels)
    alternatives = tuple(
        f.updated(source_level=f.get("source_level", state.level)) for f in result.release_alternatives
    )
    product = JoinedLevel(result.components, record, alternatives)
    if session.records is not None:
        session.records.save(level_key(state.level), encode_joined(product))
    return after_join(session, state, product)


def _expand_step(
    session: AssemblySession,
    suffix: str,
    function: Callable[..., Any],
    args: tuple[Any, ...],
    gather_fn: Callable[..., Any],
    gather_args: tuple[Any, ...] = (),
    *,
    working_set_bytes: int = 0,
) -> Expansion:
    key = replace(session.parent, unit=f"{session.parent.unit}.{suffix}")
    step = Task(
        key, function, args=args, resources=ResourceRequest(1, session.max_cores, working_set_bytes=working_set_bytes),
        affinity=session.parent.scope, thread_argument="cores",
    )
    return gather_expansion(
        (step,), replace(key, unit=key.unit + ".gather"), gather_fn,
        args=(*gather_args, ResultRef(key)), affinity=session.parent.scope,
    )


def after_join(
    session: AssemblySession, state: HierarchyState, joined_level: JoinedLevel
) -> AssemblyProduct | Expansion:
    """Release neutral evidence only after the terminal join, before final refinement runs."""
    if session.role is Role.CONTEXT:
        return finish_level(session, state, joined_level, None)
    if joined_level.record.stop_reason is not None:
        if session.storage is None:
            session.inputs.evidence.release_neutral()
        else:
            session.storage.release_neutral()
    publish_refinement_index(session, state, joined_level)
    stored = None if session.records is None else session.records.load(refined_key(state.level))
    if stored is not None:
        return finish_level(session, state, joined_level, decode_refined(stored))
    return _expand_step(
        session, f"refine{state.level}", execute_refinement, (session, state, joined_level),
        finish_level, (session, state, joined_level),
    )


def execute_refinement(
    session: AssemblySession, state: HierarchyState, joined_level: JoinedLevel, *, cores: int = 1
) -> RefinedLevel | Expansion:
    """Delegate final refinement's component expansion, or run its explicit stage callback."""
    from .refinement import refine

    action = refine if session.refine is None else session.refine
    return action(session=session, state=state, joined=joined_level, cores=cores)


def finish_level(
    session: AssemblySession, state: HierarchyState, joined_level: JoinedLevel, refined: RefinedLevel | None
) -> AssemblyProduct | Expansion:
    """Publish refinement, rebuild refined-first L1 context and advance or finish."""
    record = joined_level.record
    components, alternatives = joined_level.components, joined_level.release_alternatives
    context = state.l1_context
    if refined is not None:
        if session.records is not None:
            session.records.save(refined_key(state.level), encode_refined(refined))
        components, alternatives = refined.components, refined.release_alternatives
        context = next_context(state.level, components, joined_level.components, context)
        record = replace(record, refinement=refined.summary)
    records = (*state.records, record)
    if record.stop_reason is not None and session.role is Role.FINAL:
        from .gap_refit import gap_gather_bytes

        gather_bytes = 0
        if session.gap_refit is not None:
            gather_bytes = gap_gather_bytes(session.inputs.evidence.samples, components, state.prepared)
        # Diplotype and site exchanges on the refined components of the last level, then publication.
        # An interrupted run resumes here from the level's refined record and runs the step again.
        return _expand_step(
            session, "exchange", run_exchange,
            (session, state.prepared, state.level, state.l1_context, tuple(components), tuple(alternatives)),
            publish_exchanged, (session, state.prepared, records), working_set_bytes=gather_bytes,
        )
    if record.stop_reason is not None:
        return AssemblyProduct(tuple(components), records, tuple(alternatives), state.prepared)
    following = HierarchyState(
        state.prepared,
        tuple(components),
        state.level + 1,
        records,
        tuple(alternatives),
        context,
        objective_mask=state.objective_mask,
        prepared_digests=state.prepared_digests,
    )
    return _expand_step(session, f"advance{following.level}", advance, (session, following), identity_result)


def run_exchange(
    session: AssemblySession,
    prepared: tuple,
    level: int,
    l1_context: Any,
    components: tuple,
    alternatives: tuple,
    *,
    cores: int = 1,
) -> tuple:
    """The exchange step on the final components: (components, exchange record, release families). The record,
    not the extended panels, crosses the task boundary; the gather rebuilds the panels from the completion's."""
    from haplotype_reconstruction.engine.cpu import current_budget
    from haplotype_reconstruction.science.assembly.refinement.run import RefinementSettings, bin_floor

    from .completion import attached_scoring
    from .exchange import empty_exchange, exchange_components, has_candidates
    from .gap_refit import gap_refit_components
    from .team import RefinementTeam

    exchanging = any(
        has_candidates(component, prepared[component.start : component.stop]) for component in components
    )
    gap_refit = getattr(session, "gap_refit", None)
    if not exchanging and gap_refit is None:
        return tuple(components), empty_exchange(components), tuple(alternatives)  # no evidence is attached
    team = RefinementTeam(cores, current_budget())
    if exchanging:
        parameters = session.parameters
        config = parameters.refinement
        settings = RefinementSettings(
            config,
            bin_floor(level, prepared, config),
            parameters.count_rule,
            level,
            session.inputs.genetic_map,
            session.ties.reverse,
            session.ties.census,
            search_alleles_reversed=session.inputs.search_alleles_reversed,
            corrected=session.inputs.evidence.correction_weight,
        )
        contexts = macro_contexts(components, l1_context)
        scoring = session.inputs.evidence.scoring if session.storage is None else session.storage.scoring_ref
        with attached_scoring(scoring) as view:
            result = exchange_components(
                components, prepared, view, contexts, settings, alternatives, team, scratch=session.scratch
            )
    else:
        result = (tuple(components), empty_exchange(components), tuple(alternatives))

    if gap_refit is not None:
        components, exchange, alternatives = result
        result = gap_refit_components(
            components,
            prepared,
            exchange,
            alternatives,
            session.inputs.genetic_map,
            gap_refit,
            reverse=session.ties.reverse,
            team=team,
            scratch=session.scratch,
        )
    return result


def publish_exchanged(session: AssemblySession, prepared: tuple, records: tuple, result: tuple) -> AssemblyProduct:
    """Publish the final product with its exchange record (the completion record keeps the prepared panels)."""
    from .exchange import apply_exchange

    components, exchange, alternatives = result
    product = AssemblyProduct(
        tuple(components), records, tuple(alternatives), apply_exchange(prepared, exchange), exchange
    )
    if session.records is not None:
        session.records.save(FINAL, encode_product(product))
    from .refinement_diagnostics import report_refinement

    report_refinement(session.parent.scope, (level.refinement or {} for level in records))
    return product


def identity_result(value: AssemblyProduct) -> AssemblyProduct:
    """Return the completed child product to its enclosing expansion."""
    return value


def assembly_task(
    session: AssemblySession,
    *,
    depends_on: Sequence[TaskKey] = (),
    inputs: Sequence[RecordKey] = (),
    outputs: Sequence[RecordKey] = (),
) -> Task:
    """Construct the application graph's assembly[c] or context assembly action."""
    return Task(
        session.parent,
        start_assembly,
        args=(session,),
        depends_on=tuple(depends_on),
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        affinity=session.parent.scope,
        resources=ResourceRequest(1, session.max_cores),
        thread_argument="cores",
    )


def publish_refinement_index(session: AssemblySession, state: HierarchyState, joined_level: JoinedLevel) -> None:
    """Bind the component scopes under the level before final refinement or a resume reads them.

    The report reader checks this parent identity and each indexed child identity;
    it never obtains expected identities from the child publication envelopes.
    """
    from haplotype_reconstruction.science.assembly.refinement.run import RefinementSettings, bin_floor

    from .records import component_derivation, refinement_index_key

    records = session.records
    if records is None or records.has(refinement_index_key(state.level)):
        return
    config = session.parameters.refinement
    settings = RefinementSettings(
        config,
        bin_floor(state.level, state.prepared, config),
        session.parameters.count_rule,
        state.level,
        session.inputs.genetic_map,
        session.ties.reverse,
        search_alleles_reversed=session.inputs.search_alleles_reversed,
        corrected=session.inputs.evidence.correction_weight,
        preserve_self_gate=bool(state.level == 1 and joined_level.record.stop_reason is None),
    )
    scope = records.scoped(refined_key(state.level))
    params_id = identity_value(settings) if joined_level.components else None
    contexts = macro_contexts(joined_level.components, state.l1_context)
    entries = []
    for number, (component, context) in enumerate(zip(joined_level.components, contexts, strict=True)):
        identity = component_derivation(
            scope.identity,
            component,
            level=state.level,
            context=context,
            parameters=settings,
            parameters_identity=params_id,
        )
        entries.append(dict(name=f"{number:05d}", prefix=scope.prefix, identity=identity))
    records.save(refinement_index_key(state.level), dict(schema=1, components=entries))
