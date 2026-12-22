"""Plan and compose one assembly level without storage or scheduling effects.

Owns common-domain masks, symmetric partitioning and ordered family collection
(U11-U13). The stage executes returned JoinTasks and persists each result.
Method: docs/methods/assembly.md#hierarchy. Borrowed inputs are never mutated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from haplotype_reconstruction.contracts.assembly import JoinRecord, JoinSettings, JoinTask, ReleaseFamily
from haplotype_reconstruction.contracts.panels import FounderComponent

from ..alternatives import common_masks, common_site_masks, component_choices, joint_choices
from ..release import UNRESOLVED_JOINT_BUDGET
from .batches import LevelPartition, batch_cohort, informative_masks, partition


@dataclass(frozen=True)
class LevelPlan:
    """Complete batch choices; tasks are indexed in partition range order."""

    partition: LevelPartition
    tasks: tuple[JoinTask, ...]
    retained: tuple[ReleaseFamily, ...]


@dataclass(frozen=True)
class LevelOutput:
    """Composed components in batch order, with inherited families before joined families."""

    components: tuple[FounderComponent, ...]
    plan: tuple[tuple[int, int, str | None], ...]
    joins: tuple
    log_likelihoods: tuple[float, ...]
    reused: int
    partition: LevelPartition
    release_alternatives: tuple[ReleaseFamily, ...] = ()
    shadows: tuple = ()


def _task(index, components, prepared, samples, settings) -> JoinTask:
    """A batch task with its components re-based on the prepared panels it covers."""
    first = components[0].start
    stop = components[-1].stop
    shifted = tuple(FounderComponent(c.start - first, c.stop - first, c.rows) for c in components)
    return JoinTask(
        index=index, components=shifted, prepared=tuple(prepared[first:stop]), samples=samples, settings=settings
    )


def plan_level(
    components,
    prepared,
    evidence,
    settings: JoinSettings,
    *,
    batch_size: int,
    min_informative: int,
    release_alternatives=(),
    release_level: float | None = None,
) -> LevelPlan:
    """Choose common evidence domains before sampling each proxy for comparable branch scores."""
    choices, consumable, inherited = component_choices(components, release_alternatives)
    shared_sites, lost_sites = common_site_masks(choices, prepared) if consumable else ((), ())
    proxy_kwargs = dict(
        genetic_map=settings.genetic_map,
        endpoint_anchors=settings.linker.endpoint_anchors,
        coldspot_cap=settings.linker.coldspot_cap,
    )
    masks = (
        common_masks(
            choices,
            prepared,
            evidence.neutral,
            settings.linker.max_sites,
            usable_masks=shared_sites,
            **proxy_kwargs,
        )
        if consumable
        else None
    )
    split = partition(
        components,
        prepared,
        evidence.neutral,
        batch_size=batch_size,
        min_informative=min_informative,
        max_sites=settings.linker.max_sites,
        masks=masks,
        release_level=release_level,
        weight_cache=getattr(evidence, "_weight_cache", None),
        **proxy_kwargs,
    )
    tasks = {}
    retained = list(inherited)
    consumable_by_comp: dict[int, list[tuple[int, ReleaseFamily]]] = {}
    consumable_extra: list[tuple[int, int, int, ReleaseFamily]] = []
    ordered_comps = False
    extra_cursor = 0
    if consumable:
        ordered_comps = all(
            components[i].start < components[i].stop
            and (i + 1 == len(components) or components[i].stop <= components[i + 1].start)
            for i in range(len(components))
        )
        span_to_comp = {(int(c.start), int(c.stop)): i for i, c in enumerate(components)} if ordered_comps else {}
        for pos, family in enumerate(consumable):
            c_idx = span_to_comp.get((int(family["start"]), int(family["stop"])))
            if c_idx is not None:
                consumable_by_comp.setdefault(c_idx, []).append((pos, family))
            else:
                consumable_extra.append((int(family["start"]), int(family["stop"]), pos, family))
        if ordered_comps and consumable_extra:
            consumable_extra.sort(key=lambda item: (item[0], item[1], item[2]))
    for index, (first, end) in enumerate(split.ranges):
        samples = split.batch_samples[index]
        if consumable:
            hits: list[tuple[int, ReleaseFamily]] = []
            parts = 0
            if consumable_by_comp:
                for c_idx in range(first, end):
                    bucket = consumable_by_comp.get(c_idx)
                    if bucket:
                        hits.extend(bucket)
                        parts += 1
            if consumable_extra:
                lo_b, hi_b = components[first].start, components[end - 1].stop
                if ordered_comps:
                    n_extra = len(consumable_extra)
                    while extra_cursor < n_extra and consumable_extra[extra_cursor][0] < lo_b:
                        extra_cursor += 1
                    j = extra_cursor
                    while j < n_extra and consumable_extra[j][0] <= hi_b:
                        if consumable_extra[j][1] <= hi_b:
                            hits.append((consumable_extra[j][2], consumable_extra[j][3]))
                        j += 1
                else:
                    for f_start, f_stop, pos, family in consumable_extra:
                        if lo_b <= f_start and f_stop <= hi_b:
                            hits.append((pos, family))
                parts += 1
            if len(hits) > 1 and (parts > 1 or (ordered_comps and consumable_extra)):
                hits.sort(key=lambda item: item[0])
            source = [family for _, family in hits]
        else:
            source = []
        branches, combinations = joint_choices(choices[first:end])
        if end - first >= 2 and len(samples) >= max(1, int(min_informative)):
            task = _task(index, split.components[first:end], prepared, samples, settings)
            if source:
                task = replace(
                    task, common_usable=shared_sites[first:end], common_usable_lost=sum(lost_sites[first:end])
                )
            if source and combinations > 1:
                if branches:
                    origin = components[first].start
                    relative = tuple(
                        tuple(FounderComponent(c.start - origin, c.stop - origin, c.rows) for c in branch)
                        for branch in branches
                    )
                    # Compare like cohorts. The nominal panel can also have partially observed samples.
                    nominal_mask = batch_cohort(
                        informative_masks(
                            components[first:end],
                            prepared,
                            evidence.neutral,
                            settings.linker.max_sites,
                            **proxy_kwargs,
                        )
                    )
                    nominal_mask[samples] = False
                    task = replace(
                        task,
                        branches=relative,
                        branch_sources=tuple(source),
                        common_mask_lost=int(nominal_mask.sum()),
                    )
                else:
                    task = replace(task, overflow=True)
                    retained.extend(
                        family.updated(
                            unresolved_search=True,
                            status=UNRESOLVED_JOINT_BUDGET,
                            joint_combinations=combinations,
                            lost_usable_sites=task.common_usable_lost,
                            usable_site_reference="union_of_input_alternatives",
                        )
                        for family in source
                    )
            tasks[index] = task
        else:
            retained.extend(source)
    return LevelPlan(split, tuple(tasks.values()), tuple(retained))


def compose_level(
    planned: LevelPlan,
    results: Mapping[int, JoinRecord],
    *,
    identities: Mapping[int, str] | None = None,
    reused: int = 0,
) -> LevelOutput:
    """Compose joins in batch order, preserving inherited then joined families."""
    split = planned.partition
    tasks = {task.index: task for task in planned.tasks}
    identities = {} if identities is None else identities
    output: list[FounderComponent] = []
    joins, likelihoods = [], []
    families = list(planned.retained)
    shadows = []
    for index, (first, end) in enumerate(split.ranges):
        inputs = split.components[first:end]
        if index not in tasks:
            output.extend(inputs)
            continue
        result = results[index]
        if result.shadow is not None:
            shadows.append(dict(result.shadow, start=inputs[0].start, stop=inputs[-1].stop))
        families.extend(
            ReleaseFamily.from_mapping(item).updated(
                start=inputs[0].start + int(item["start"]), stop=inputs[0].start + int(item["stop"])
            )
            for item in result.release_alternatives
        )
        output.append(
            FounderComponent(
                inputs[0].start,
                inputs[-1].stop,
                result.rows,
                break_before=inputs[0].break_before,
                break_after=inputs[-1].break_after,
            )
        )
        joins.append(result.summary)
        likelihoods.append(float(result.log_likelihood))
    plan = tuple(
        (first, end, identities.get(index, str(index)) if index in tasks else None)
        for index, (first, end) in enumerate(split.ranges)
    )
    return LevelOutput(
        tuple(output), plan, tuple(joins), tuple(likelihoods), reused, split, tuple(families), tuple(shadows)
    )
