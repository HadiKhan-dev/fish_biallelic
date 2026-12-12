"""Declare production context and final assembly entries over checked stage inputs."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..configure import ResolvedConfiguration
    from ...contracts.genetic_map import GeneticMapSet
    from ...core.ties import TieSettings

from ...core.errors import SettingsError
from ..framework import Expansion, Task, RecordKey, ResourceRequest
from ..context import StageRun
from ..inputs.products import task_inputs
from ..inputs.chain import _chain_evidence, _CHAIN_INPUTS


def _publication_result(root, contig, round_name):
    """Return the independently checked assembly publication after expansion."""
    from . import records

    reader, store = task_inputs(root)
    request = reader.request(records, "assembly", contig, round_name=round_name)
    reader.require_receipt(request, contig)
    return {RecordKey(contig, request.key): request.identity}


def run(
    root: str,
    contig: str,
    round_name: str,
    resolved: ResolvedConfiguration,
    maps: GeneticMapSet,
    ties: TieSettings,
    *,
    cores: int = 1,
) -> Expansion | dict[RecordKey, str]:
    """Expand one assembly context/final role from checked selected panels and founder evidence."""
    from ...engine.graph import Expansion, ResultRef, Task, TaskKey
    from ...science.assembly.run import AssemblyInputs, Role
    from ..assembly.final import assembly_task, AssemblySession
    from ..assembly.join_team import task_cpu_ceiling
    from ..relatedness.working_map import working_maps
    from ..selection import records as selection_records

    reader, store = task_inputs(root)
    context = None if not round_name else round_name.removeprefix("context.")
    # A role already published under the identities this run derives returns the receipt its gather
    # (_publication_result) would, after the same checks, instead of decoding the selected panels, building the
    # evidence view and decoding the stored product's diagnostics again.
    from ...engine.graph import RecordKey
    from ..assembly import records as assembly_records

    done = assembly_records.result_reader(
        store, reader.manifest, product="assembly", contig=contig, round_name=context
    )
    if reader.receipt(done, contig) is not None:
        return {RecordKey(contig, done.key): done.identity}
    capability = assembly_records.expected(store, reader.manifest, contig=contig, round_name=context)
    previous = "l2" if context is None else "initial" if context == "l1" else "l1"
    request = selection_records.result_reader(
        store, reader.manifest, product="selected", contig=contig, stage="local_selection_" + previous
    )
    selected = None if request is None else reader.read(request, contig)
    if request is None or selected is None:
        raise SettingsError(f"{contig}: assembly needs published selection round {previous}")
    evidence_request, evidence, founder, source = _chain_evidence(reader, store, contig)
    # the posterior level at which assembly reads a founder allele of a local panel: local selection's release level
    # (science.assembly.prepared); one value for the role's prepared panels and its correction's objective sites
    release_level = float(resolved.parameters.local_selection.release.min_call_probability)
    from ...engine.cpu import spare_threads, thread_team
    from ...science.assembly.evidence import DEPTH_ROWS
    from ..inputs.calibration import calibrated_panels

    genetic_map = working_maps(store, reader.manifest, maps).for_contig(contig)

    # The selected panels' posterior calibrated against held-out carriers and failed sites, one fit for the contig's
    # panels of this round (science.shared.calibration): every likelihood of assembly reads the calibrated P(ALT);
    # local selection's released calls are unchanged. The fit is recorded in the role's completion summary.
    selected, calibration = calibrated_panels(
        store, reader.manifest, contig, selected, founder,
        genetic_map=genetic_map,
        threads=spare_threads(max(1, len(selected))),
        label="" if context is None else f" context {context}",
    )

    # The views are built in this serial chain step, which the contig's other work waits for: the task's CPUs plus
    # its lane's idle ones.
    with thread_team(spare_threads(DEPTH_ROWS)):
        memory = None
        if int(resolved.parameters.assembly.read_classes) > 1:
            # The read chain of the scoring view's read-sharing correction, on the objective sites of this role's
            # selected panels (science.assembly.evidence); it lives only while the view is built.
            from ...science.assembly.prepared import prepare_panels
            from ..assembly.read_memory import open_read_memory

            # the prepared panels the role's completion step publishes (the same pure function of the selected
            # panels and of the release level): the correction's objective sites are the sites of their reading
            memory = open_read_memory(
                root, contig, resolved.parameters.painting, prepare_panels(tuple(selected), release_level),
                len(source.positions), evidence=evidence, label="" if context is None else f" context {context}",
            )
        view = source(memory)  # no assembly arrays live in the cached chain tuple
        del memory
    if context is None:
        from ...engine.workers import release_resident_namespace

        release_resident_namespace(_CHAIN_INPUTS)  # the final assembly is the chain inputs' last consumer
    child_key = TaskKey("assembly", "compute", contig, round_name)
    tail = None
    gap_refit = None
    if context is None:
        from ..assembly.gap_refit import GapRefitSource
        from ..discovery import records as discovery_records

        gap_refit = GapRefitSource(
            root,
            contig,
            unknown_mass=discovery_records.copy_mass(store, reader.manifest, contig).mass,
            redraw_rate=float(resolved.parameters.local_selection.model.redraw_rate_per_morgan),
            search_alleles_reversed=evidence.search_alleles_reversed,
        )
    if context is None and int(resolved.parameters.assembly.read_classes) > 1:
        from dataclasses import replace

        from ..assembly.tail_exchange import TailExchangeSource

        painting = resolved.parameters.painting
        # the painting's read-state settings and path strength with assembly's class count; own classes only
        tail = TailExchangeSource(
            root, contig,
            replace(painting, read_classes=int(resolved.parameters.assembly.read_classes), foreign_read_share=0.0),
            1.0 / float(painting.path_divisor),
        )
    session = AssemblySession(
        AssemblyInputs(
            tuple(selected), view, genetic_map,
            search_alleles_reversed=evidence.search_alleles_reversed,
            release_level=release_level,
            calibration=calibration.summary(),
        ),
        resolved.parameters.assembly,
        Role.FINAL if context is None else Role.CONTEXT,
        None if context is None else int(context[1:]),
        capability,
        ties, child_key, task_cpu_ceiling(cores), tail=tail, gap_refit=gap_refit,
    )
    child = assembly_task(session)
    gather = Task(
        TaskKey("assembly", "published", contig, round_name),
        _publication_result,
        (root, contig, context),
        depends_on=(child.key,),
        affinity=contig,
    )
    return Expansion((child,), gather)


def task(key, context: StageRun) -> Task:
    """Declare one context or final assembly role on its contig worker."""
    return Task(
        key, run,
        (context.root, key.scope, key.round, context.resolved, context.maps, context.ties),
        kwargs={"cores": context.cores}, resources=ResourceRequest(1, context.cores),
    )
