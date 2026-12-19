"""Declare production context and final assembly entries over checked stage inputs."""

from __future__ import annotations

from dataclasses import replace
from itertools import count
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..configure import ResolvedConfiguration
    from ...contracts.genetic_map import GeneticMapSet
    from ...core.ties import TieSettings

from ...core.errors import SettingsError
from ..framework import (
    Expansion, RecordKey, ResourceRequest, Task, TaskKey, gather_expansion, receipt_if_present, require_receipt,
)
from ..context import StageRun
from ..inputs.products import task_inputs
from ..inputs.chain import _chain_evidence, _CHAIN_INPUTS
from .completion import SharedEvidence

_EVIDENCE_SHM_IDS = count()


class _ManagedSharedEvidence(SharedEvidence):
    """SharedEvidence backed by affinity-owned engine shared outputs (picklable and crash-safe).

    Segments are registered in engine.workers._SHARED_OWNED and announced to the coordinator,
    so aborts/kills unlink them cleanly without storing unpicklable SharedMemory handles on
    AssemblySession. ``release_neutral()`` unlinks the uncorrected neutral segment right after
    the terminal join, before refinement runs.
    """

    def __init__(
        self,
        view: Any,
        references: dict[str, Any],
        scoring_key: str,
        neutral_key: str | None = None,
    ) -> None:
        super().__init__(view=view, references=dict(references), handles={})
        self.scoring_key = scoring_key
        self.neutral_key = neutral_key

    def release_neutral(self) -> None:
        self.view.release_neutral()
        self.references.pop("neutral", None)
        if self.neutral_key is not None:
            from ...engine.workers import release_output

            key = self.neutral_key
            self.neutral_key = None
            release_output(key, missing_ok=True)

    def close(self) -> None:
        from ...engine.workers import release_output

        self.view.release_neutral()
        keys = [k for k in (self.neutral_key, self.scoring_key) if k]
        self.neutral_key = None
        self.scoring_key = ""
        self.references.clear()
        for key in keys:
            release_output(key, missing_ok=True)


def _release_shared_keys(shared_keys: tuple[str, ...]) -> None:
    if not shared_keys:
        return
    from ...engine.workers import release_output

    for key in shared_keys:
        release_output(key, missing_ok=True)


def _publication_result(root, contig, round_name, shared_keys: tuple[str, ...] = ()):
    """Return the independently checked assembly publication after expansion, releasing shared evidence."""
    from . import records

    try:
        _release_shared_keys(shared_keys)
        reader, _store = task_inputs(root)
        request = reader.request(records, "assembly", contig, round_name=round_name)
        return require_receipt(reader, request, contig)
    finally:
        _release_shared_keys(shared_keys)


def run(
    root: str,
    contig: str,
    round_name: str,
    resolved: ResolvedConfiguration,
    maps: GeneticMapSet,
    ties: TieSettings,
    *,
    cores: int = 1,
    scratch: str | None = None,
) -> Expansion | dict[RecordKey, str]:
    """Expand one assembly context/final role from checked selected panels and founder evidence."""
    from ...science.assembly.run import AssemblyInputs, Role
    from ..assembly.final import assembly_task, AssemblySession
    from ..assembly.join_team import task_cpu_ceiling
    from ..relatedness.working_map import working_maps
    from ..selection import records as selection_records
    from . import records as assembly_records

    reader, store = task_inputs(root)
    context = None if not round_name else round_name.removeprefix("context.")
    # A role already published under the identities this run derives returns the receipt its gather
    # (_publication_result) would, after the same checks, instead of decoding the selected panels, building the
    # evidence view and decoding the stored product's diagnostics again.
    done = assembly_records.result_reader(
        store, reader.manifest, product="assembly", contig=contig, round_name=context
    )
    receipt = receipt_if_present(reader, done, contig)
    if receipt is not None:
        return receipt
    capability = assembly_records.expected(store, reader.manifest, contig=contig, round_name=context)
    ctx_levels = getattr(resolved.parameters.local_selection, "context_levels", None)
    previous = assembly_records.previous_selection_round(context, ctx_levels)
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
    from ...engine.runtime import memory_pressure
    from ...science.assembly.evidence import DEFAULT_DEPTH_BUDGET_BYTES, DEPTH_ROWS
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
    # its lane's idle ones. When running on a contig affinity worker, allocate the float32 evidence views directly
    # into affinity-owned shared memory (zero heap copy, zero per-level /dev/shm re-copy across batches/refinement).
    from ...core.digest import json_digest
    from ...engine.workers import current_affinity, release_output, share_output

    active_affinity = current_affinity()
    use_shared = active_affinity == contig
    shared_refs: dict[str, Any] = {}
    shared_keys: dict[str, str] = {}
    shm_tag = f"assembly-evidence/{contig}/{round_name or 'final'}/{next(_EVIDENCE_SHM_IDS)}"

    def allocate_shared(shape, dtype, role: str):
        key = f"{shm_tag}/{role}"
        ref, buf = share_output(shape, dtype, key)
        shared_refs[role] = ref
        shared_keys[role] = key
        return buf

    try:
        with thread_team(spare_threads(DEPTH_ROWS)):
            memory = None
            read_source = None
            prepared_panels = None
            if int(resolved.parameters.assembly.read_classes) > 1:
                # The read chain of the scoring view's read-sharing correction, on the objective sites of this role's
                # selected panels (science.assembly.evidence); it lives only while the view is built.
                from ...science.assembly.prepared import prepare_panels
                from ..assembly.read_memory import open_read_memory, source_identity

                read_source = (
                    capability.read_memory
                    if capability.read_memory is not None
                    else source_identity(store, reader.manifest)
                )
                # Build prepared panels once and pass through AssemblyInputs so complete_stage reuses them.
                prepared_panels = prepare_panels(tuple(selected), release_level)
                memory = open_read_memory(
                    root, contig, resolved.parameters.painting, prepared_panels,
                    len(source.positions), evidence=evidence, label="" if context is None else f" context {context}",
                    reader=reader, store=store,
                )
            pressure = memory_pressure()
            depth_budget = (
                None if pressure is None else min(DEFAULT_DEPTH_BUDGET_BYTES, int(pressure[2]) // 8)
            )
            view = source(memory, allocate=allocate_shared if use_shared else None, budget_bytes=depth_budget)
            del memory
        # If the read chain changed no cell (every sample bypassed the read state), neutral and scoring are
        # identical: alias neutral to scoring and immediately unlink the duplicate neutral shared segment.
        if not view.corrected and "neutral" in shared_keys:
            neutral_key = shared_keys.pop("neutral")
            shared_refs.pop("neutral", None)
            view = replace(view, neutral=view.scoring)
            release_output(neutral_key, missing_ok=True)
        # Base scoring identity excludes whole-contig objective_digest (A20-01 / A35-02): join_derivation
        # binds each batch's exact local objective slice and boundary float32 triples so distant block edits
        # across ctx.l1 -> ctx.l2 -> final never invalidate unchanged join batches.
        scoring_identity = json_digest(
            dict(
                evidence=evidence_request.identity,
                outlier_rate=float(source.outlier_rate),
                allele_misread=float(source.allele_misread),
                corrected=bool(view.corrected),
                read_source=read_source if view.corrected else None,
            )
        )
        view = replace(view, scoring_identity=scoring_identity)
        storage = (
            _ManagedSharedEvidence(
                view,
                shared_refs,
                scoring_key=shared_keys["scoring"],
                neutral_key=shared_keys.get("neutral"),
            )
            if use_shared and "scoring" in shared_keys
            else None
        )
        if context is None:
            from ...engine.workers import release_resident_namespace

            release_resident_namespace(_CHAIN_INPUTS)  # the final assembly is the chain inputs' last consumer
        child_key = TaskKey("assembly", "compute", contig, round_name)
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
        from ...science.selection.run import round_names

        rounds = round_names(ctx_levels)
        context_level_count = (
            None
            if context is None
            else int(ctx_levels[rounds.index(context) - 1])
            if ctx_levels is not None and context in rounds[1:]
            else int(context[1:])
        )
        session = AssemblySession(
            AssemblyInputs(
                tuple(selected), view, genetic_map,
                search_alleles_reversed=evidence.search_alleles_reversed,
                release_level=release_level,
                calibration=calibration.summary(),
                prepared=prepared_panels,
            ),
            resolved.parameters.assembly,
            Role.FINAL if context is None else Role.CONTEXT,
            context_level_count,
            capability,
            ties, child_key, task_cpu_ceiling(cores), storage=storage, gap_refit=gap_refit,
            scratch=scratch,
        )
        child = assembly_task(session)
        return gather_expansion(
            (child,), TaskKey("assembly", "published", contig, round_name), _publication_result,
            (root, contig, context, tuple(shared_keys.values())), affinity=contig,
        )
    except BaseException:
        _release_shared_keys(tuple(shared_keys.values()))
        raise


def task(key, context: StageRun) -> Task:
    """Declare one context or final assembly role on its contig worker."""
    return Task(
        key, run,
        (context.root, key.scope, key.round, context.resolved, context.maps, context.ties),
        kwargs={"cores": context.cores, "scratch": context.scratch}, resources=ResourceRequest(1, context.cores),
    )
