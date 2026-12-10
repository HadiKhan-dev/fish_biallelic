"""Resume final and context assemblies at completion, join and refinement seams.

Owns the sequential hierarchy and publication. Stop rules and L1 context order
come from science.assembly.run. Refinement is a caller-supplied final refinement stage action,
so storage and execution never enter science.
"""

from __future__ import annotations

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
from haplotype_reconstruction.engine.graph import RecordKey, ResourceRequest, ResultRef, Task, TaskKey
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
from haplotype_reconstruction.stages.framework import Expansion

from .completion import SharedEvidence, expand_completion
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
    # The final role's tail exchange (stages.assembly.tail_exchange.TailExchangeSource), or None (context roles,
    # read_classes = 1).
    tail: Any = None
    # The final role's post-exchange cavity-zipper gap refit (stages.assembly.gap_refit.GapRefitSource), or None.
    gap_refit: Any = None


@dataclass(frozen=True)
class HierarchyState:
    """Reconstructible input of a level, including the ordered L1 alphabet."""

    prepared: tuple
    components: tuple
    level: int = 1
    records: tuple = ()
    alternatives: tuple = ()
    l1_context: tuple | None = None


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
    key = replace(session.parent, unit=f"{session.parent.unit}.level{state.level}")
    return expand_level(
        state.components,
        state.prepared,
        session.inputs.evidence,
        join_settings(
            session.parameters, session.inputs.genetic_map, state.level, session.ties,
            corrected=session.inputs.evidence.corrected,
        ),
        batch_size=session.parameters.batch_size,
        min_informative=session.parameters.min_boundary_informative_samples,
        records=None if records is None else records.scoped(f"l{state.level}"),
        release_alternatives=state.alternatives,
        parent=key,
        callback=partial(joined, session, state),
        max_cores=session.max_cores,
        cores=cores,
        scoring_ref=None if session.storage is None else session.storage.scoring_ref,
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
    key = replace(session.parent, unit=f"{session.parent.unit}.refine{state.level}")
    task = Task(
        key,
        execute_refinement,
        args=(session, state, joined_level),
        resources=ResourceRequest(1, session.max_cores),
        affinity=session.parent.scope,
        thread_argument="cores",
    )
    gather = Task(
        replace(key, unit=key.unit + ".gather"),
        finish_level,
        args=(session, state, joined_level, ResultRef(key)),
        depends_on=(key,),
        affinity=session.parent.scope,
    )
    return Expansion((task,), gather)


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
        # Diplotype and site exchanges on the refined components of the last level, then publication.
        # An interrupted run resumes here from the level's refined record and runs the step again.
        key = replace(session.parent, unit=f"{session.parent.unit}.exchange")
        task = Task(
            key,
            run_exchange,
            args=(session, state.prepared, state.level, state.l1_context, tuple(components), tuple(alternatives)),
            resources=ResourceRequest(1, session.max_cores),
            affinity=session.parent.scope,
            thread_argument="cores",
        )
        gather = Task(
            replace(key, unit=key.unit + ".gather"),
            publish_exchanged,
            args=(session, state.prepared, records, ResultRef(key)),
            depends_on=(key,),
            affinity=session.parent.scope,
        )
        return Expansion((task,), gather)
    if record.stop_reason is not None:
        product = AssemblyProduct(tuple(components), records, tuple(alternatives), state.prepared)
        if session.records is not None and session.role is Role.FINAL:
            session.records.save(FINAL, encode_product(product))
        if session.role is Role.FINAL:
            from .refinement_diagnostics import report_refinement

            report_refinement(session.parent.scope, (level.refinement or {} for level in records))
        return product
    following = HierarchyState(
        state.prepared, tuple(components), state.level + 1, records, tuple(alternatives), context
    )
    key = replace(session.parent, unit=f"{session.parent.unit}.advance{following.level}")
    task = Task(
        key,
        advance,
        args=(session, following),
        affinity=session.parent.scope,
        resources=ResourceRequest(1, session.max_cores),
        thread_argument="cores",
    )
    gather = Task(
        replace(key, unit=key.unit + ".gather"),
        identity_result,
        args=(ResultRef(key),),
        depends_on=(key,),
        affinity=session.parent.scope,
    )
    return Expansion((task,), gather)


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
    from haplotype_reconstruction.science.assembly.refinement.run import RefinementSettings, bin_floor, macro_context

    from .completion import attached_scoring
    from .exchange import empty_exchange, exchange_components, has_candidates
    from .gap_refit import gap_refit_components
    from .team import RefinementTeam

    exchanging = any(
        has_candidates(component, prepared[component.start : component.stop]) for component in components
    )
    gap_refit = getattr(session, "gap_refit", None)
    if not exchanging and session.tail is None and gap_refit is None:
        return tuple(components), empty_exchange(components), tuple(alternatives)  # no evidence is attached
    team = RefinementTeam(cores, current_budget())
    if exchanging or session.tail is not None:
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
            corrected=session.inputs.evidence.corrected,
        )
        contexts = [macro_context(component, l1_context) for component in components]
        scoring = session.inputs.evidence.scoring if session.storage is None else session.storage.scoring_ref
        with attached_scoring(scoring) as view:
            result = (
                exchange_components(components, prepared, view, contexts, settings, alternatives, team)
                if exchanging
                else (tuple(components), empty_exchange(components), tuple(alternatives))
            )
            if session.tail is not None:
                # The tail exchange runs before gap refit: no fit under F follows it (F prefers the joins it
                # undoes).
                from .exchange import apply_exchange, latent_identities
                from .tail_exchange import offers_candidates, open_read_terms, tail_exchange_components

                read = open_read_terms(session.tail) if offers_candidates(result[0]) else None
                if read is not None:
                    components, exchange, alternatives = result
                    components, report, alternatives, origins = tail_exchange_components(
                        components, apply_exchange(prepared, exchange), latent_identities(prepared, exchange), view,
                        settings, alternatives, read, session.tail.weight, team,
                    )
                    exchange = dict(exchange)
                    exchange["report"] = dict(exchange.get("report") or {}, tail_exchange=report)
                    exchange["tail_origin"] = origins
                    result = (tuple(components), exchange, tuple(alternatives))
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
    from haplotype_reconstruction.science.assembly.refinement.run import RefinementSettings, bin_floor, macro_context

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
        corrected=session.inputs.evidence.corrected,
        preserve_self_gate=bool(state.level == 1 and joined_level.record.stop_reason is None),
    )
    scope = records.scoped(refined_key(state.level))
    entries = []
    for number, component in enumerate(joined_level.components):
        identity = component_derivation(
            scope.identity,
            component,
            level=state.level,
            context=macro_context(component, state.l1_context),
            parameters=settings,
        )
        entries.append(dict(name=f"{number:05d}", prefix=scope.prefix, identity=identity))
    records.save(refinement_index_key(state.level), dict(schema=1, components=entries))
