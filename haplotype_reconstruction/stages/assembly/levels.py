"""Expand a hierarchy level into independently resumable batch tasks.

Owns derivation lookup, execution teams and incremental join publication.
Pure planning/composition lives in science.assembly.hierarchy.level; each
completed join is durable before the level gather runs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from time import perf_counter
from typing import TypeVar

import numpy as np

from haplotype_reconstruction.contracts.assembly import JoinRecord, JoinSettings, JoinTask, ReleaseFamily
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.core.digest import array_digest
from haplotype_reconstruction.engine.cpu import thread_team
from haplotype_reconstruction.engine.lanes import minimum_teams
from haplotype_reconstruction.engine.workers import SharedArrayRef, owned_shared_ref
from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence
from haplotype_reconstruction.science.assembly.hierarchy.batch import run_batch
from haplotype_reconstruction.science.assembly.hierarchy.costs import (
    batch_memory_bytes,
    batch_team_width,
    batch_threads,
    batch_work,
)
from haplotype_reconstruction.science.assembly.hierarchy.level import LevelOutput, LevelPlan, compose_level, plan_level
from haplotype_reconstruction.stages.framework import (
    Expansion, ResourceRequest, ResultRef, Task, TaskKey, claim_with_progress, gather_expansion, unit_progress,
)

from .completion import attached_scoring
from .join_records import (
    JOINS,
    identity_value,
    join_code,
    join_identities,
    load_join,
    objective_sites_mask,
    prepared_field_digests,
    save_join,
)
from .join_replay import find_replay, probe_payload, publish_probe
from .join_team import JoinTeam
from .records import RecordCapability

T = TypeVar("T")


def _attached_view(array: np.ndarray | SharedArrayRef | None) -> AbstractContextManager[np.ndarray | None]:
    """Borrow an array or attach a SharedArrayRef read-only, delegating to completion.attached_scoring."""
    if array is None:
        return nullcontext(None)
    return attached_scoring(array)


def execute_join(
    task: JoinTask,
    scoring: np.ndarray | SharedArrayRef,
    records: RecordCapability | None,
    identity: str,
    *,
    cores: int = 1,
    cohort: np.ndarray | None = None,
    plain: np.ndarray | SharedArrayRef | None = None,
    graded_identity: str | None = None,
) -> JoinRecord:
    """Execute one whole batch and atomically publish it before returning. ``plain``: the contig's uncorrected
    centred view for the linker when ``scoring`` carries the read-sharing correction (AssemblyEvidence.neutral).

    A recorded batch snapshots its search (store.progress) at its sweep boundaries, so that a stopped run resumes
    inside it; the snapshot is removed once the join is published. ``graded_identity``: the batch's
    probability-free identity (join_records.join_identities). Under the join's claim the batch first looks for a
    recorded join it repeats exactly (join_replay.find_replay: every input but the stored ALT probabilities is
    equal and every nearest-row answer is unchanged) and publishes that record under its own identity. Otherwise
    it runs the join, recording its nearest-row answers, and once its record is published adds its probe, from
    which a later batch that differs only in those probabilities is replayed. A join resumed from a snapshot
    publishes no probe: its record of the answers before the snapshot is gone. The probe is a cache beside a
    record that is already durable, so a failure to publish it is noted and never fails the join."""
    if records is not None:
        def _load() -> JoinRecord:
            stored = load_join(records.file, identity, index=task.index)
            assert stored is not None
            return stored

        logs: list | None = [] if graded_identity is not None and task.settings.census is None else None
        probed = [False]
        replayed = [False]

        def _compute(progress) -> JoinRecord:
            began = perf_counter()
            stored = find_replay(records.file, task, graded_identity)
            if stored is not None:
                replayed[0] = True
                return replace(stored, seconds=perf_counter() - began)
            result = _execute(task, scoring, cores, progress, cohort, plain, logs)
            probed[0] = not progress.restored
            return result

        def _save(result: JoinRecord) -> None:
            save_join(records.file, identity, result)
            if replayed[0]:
                # The replay read none of the unit's saved progress, which the claim's own handle therefore leaves
                # in place: remove what an interrupted earlier attempt of this join saved, now that it is published.
                stale = unit_progress(records.file, JOINS + identity, identity)
                stale.resuming()
                stale.clear()

        result = claim_with_progress(
            records.file, JOINS + identity, identity, load=_load, compute=_compute, save=_save,
        )
        if replayed[0]:
            from haplotype_reconstruction.engine.records import record_diagnostic

            record_diagnostic(
                f"[replay] {JOINS}{identity}: batch {task.index} repeats a recorded join (unchanged grades and "
                "nearest-row answers)"
            )
        elif probed[0] and logs is not None and graded_identity is not None:
            try:
                probe = probe_payload(task, result, identity, logs)
                if probe is not None:
                    publish_probe(records.file, graded_identity, probe)
            except Exception as error:  # noqa: BLE001 - the join is published; its probe is only a cache
                from haplotype_reconstruction.engine.records import record_diagnostic

                record_diagnostic(
                    f"[replay] {JOINS}{identity}: no probe published for batch {task.index} "
                    f"({type(error).__name__}: {error})"
                )
        return result
    return _execute(task, scoring, cores, None, cohort, plain)


def _execute(
    task: JoinTask,
    scoring: np.ndarray | SharedArrayRef,
    cores: int,
    progress,
    cohort: np.ndarray | None = None,
    plain: np.ndarray | SharedArrayRef | None = None,
    nearest_logs: list | None = None,
) -> JoinRecord:
    began = perf_counter()
    with attached_scoring(scoring) as data, _attached_view(plain) as plain_data, thread_team(default=cores):
        # The task's live allowance: the join search re-reads it at its boundaries, so a long batch grows into CPUs
        # its finished peers left (a fixed budget kept a tail batch on the cores it started with).
        result = run_batch(
            task, data, JoinTeam(batch_threads(task)), progress=progress, cohort=cohort, plain=plain_data,
            nearest_logs=nearest_logs,
        )
    return replace(result, seconds=perf_counter() - began)


def gather_level(
    planned: LevelPlan,
    cached: Mapping[int, JoinRecord],
    finished: Sequence[JoinRecord],
    identities: Mapping[int, str],
    callback: Callable[[LevelOutput], T],
) -> T:
    """Place results by batch index, then call the continuation in parent context."""
    results = dict(cached)
    results.update((record.index, record) for record in finished)
    output = compose_level(planned, results, identities=identities, reused=len(cached))
    return callback(output)


def expand_level(
    components: Sequence[FounderComponent],
    prepared: Sequence[PreparedPanel],
    evidence: AssemblyEvidence,
    settings: JoinSettings,
    *,
    batch_size: int,
    min_informative: int,
    records: RecordCapability | None,
    release_alternatives: Sequence[ReleaseFamily],
    parent: TaskKey,
    callback: Callable[[LevelOutput], T],
    max_cores: int = 1,
    cores: int = 1,
    scoring_ref: SharedArrayRef | None = None,
    objective: np.ndarray | None = None,
    prepared_digests: Mapping[int, Mapping[str, object]] | None = None,
    release_level: float | None = None,
) -> T | Expansion:
    """Create one engine task per missing join, preserving input-order gathering."""
    # Clamp min_informative to >= 1 so zero-overlap boundaries become phase breaks instead of allowing
    # single-pair-per-level merges (H_lvl = O(B)) (plan_level already refuses to join batches with 0 samples).
    requested_min = int(min_informative)
    effective_min = max(1, requested_min)
    with thread_team(default=cores):
        planned = plan_level(
            components,
            prepared,
            evidence,
            settings,
            batch_size=batch_size,
            min_informative=effective_min,
            release_level=release_level,
            release_alternatives=release_alternatives,
        )
    if requested_min <= 0 and planned.partition.joint.size and bool(np.any(planned.partition.joint == 0)):
        from haplotype_reconstruction.engine.records import record_diagnostic

        zero_bounds = int(np.count_nonzero(planned.partition.joint == 0))
        record_diagnostic(
            f"{parent.scope}: min_boundary_informative_samples={requested_min} clamped to 1 at "
            f"{zero_bounds} zero-overlap boundaries to bound hierarchy depth"
        )
    code = join_code()
    if objective is None and evidence.corrected and evidence.scoring_identity is not None:
        objective = objective_sites_mask(prepared, evidence.scoring.shape[1])
    settings_id = identity_value(settings) if planned.tasks else None
    objective_digest = (
        array_digest(np.ascontiguousarray(objective, dtype=np.bool_))
        if (objective is not None and not isinstance(evidence.scoring, np.ndarray) and planned.tasks)
        else None
    )
    if prepared_digests is None and len(planned.tasks) > 1:
        by_block = prepared_field_digests(prepared)
        if len(by_block) == len(prepared):
            prepared_digests = by_block
    with thread_team(default=cores):
        derived = {
            t.index: join_identities(
                t,
                evidence.scoring,
                evidence_identity=evidence.identity,
                scoring_identity=evidence.scoring_identity,
                objective=objective,
                code=code,
                settings_identity=settings_id if t.settings is settings else None,
                objective_digest=objective_digest,
                prepared_digests=prepared_digests,
            )
            for t in planned.tasks
        }
    identities = {index: derivation.identity for index, (derivation, _) in derived.items()}
    # Each batch's probability-free identity: the key of its probes (join_replay). A missing batch looks for its
    # replay in its own task (execute_join), under the join's claim and memory request.
    graded = {index: graded_identity for index, (_, graded_identity) in derived.items()}
    plan = [(a, b, identities.get(index)) for index, (a, b) in enumerate(planned.partition.ranges)]
    if records is not None and not records.has("plan"):
        records.save("plan", dict(schema=1, batches=plan))
    cached, missing = {}, []
    if records is not None and planned.tasks:
        with records.file.batch() as reader:
            for item in planned.tasks:
                stored = load_join(records.file, identities[item.index], index=item.index, reader=reader)
                if stored is not None:
                    cached[item.index] = stored
                else:
                    missing.append(item)
    else:
        missing.extend(planned.tasks)
    # The level's straggler batches start on a minimum team of their useful width (engine minimum_teams).
    works = [batch_work(item) for item in missing]
    teams = minimum_teams(works, [batch_team_width(item) for item in missing], max_cores)
    scoring_arg: np.ndarray | SharedArrayRef = (
        scoring_ref if scoring_ref is not None else (owned_shared_ref(evidence.scoring) or evidence.scoring)
    )
    plain_arg: np.ndarray | SharedArrayRef | None = None
    if evidence.corrected and evidence.neutral is not None:
        plain_arg = owned_shared_ref(evidence.neutral) or evidence.neutral
    # Join search, linker EM and count rule never read cohort; omit it from batch IPC.
    batch_kwargs: dict = dict(plain=plain_arg) if plain_arg is not None else {}
    pending = []
    for item, work, team in zip(missing, works, teams, strict=True):
        key = replace(parent, unit=f"{parent.unit}.batch{item.index}")
        # Batches are independent (each publishes its own join under a claim; the gather places them by index), so
        # they run side by side across the contig's lane. Pinning them to the parent's worker
        # would serialize independent batches on that worker's threads.
        # The count rule uses ALT probabilities. Only support can be omitted from the worker payload.
        pending.append(
            Task(
                key,
                execute_join,
                args=(item.stripped_for_transport(), scoring_arg, records, identities[item.index]),
                kwargs=dict(batch_kwargs, graded_identity=graded[item.index]) if records is not None else batch_kwargs,
                resources=ResourceRequest(
                    team,
                    max(team, max_cores),
                    batch_memory_bytes(item, max_cores=max(team, max_cores)),
                    cost=work,
                    width=batch_team_width(item),
                ),
                thread_argument="cores",
            )
        )
    if not pending:
        return gather_level(planned, cached, (), identities, callback)
    return gather_expansion(
        pending, replace(parent, unit=parent.unit + ".gather"), gather_level,
        args=(planned, cached, tuple(ResultRef(t.key) for t in pending), identities, callback),
        affinity=parent.scope,
    )
