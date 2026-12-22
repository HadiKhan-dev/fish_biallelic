"""Compose validated settings, workflow graph cuts and output tasks at the application boundary.

Owns fail-fast ordering, run paths and user-facing command composition (ENG-02/13).
Science, task scheduling and checkpoint formats belong to their lower layers.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import traceback
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ..core.errors import ResourceError, SettingsError
from ..core.files import atomic_path
from ..results.paths import RunPaths, active_exclusions
from ..stages.context import default_scratch
from ..stages.export import records as export_records
from .report_resume import bind_report_tasks
from .report_tasks import (
    _RECORD_FILE_CACHE as _RECORD_FILE_CACHE,  # re-exported: callers and tests clear the record-file cache here
)
from .report_tasks import (
    _map_output as _map_output,
    _pedigree_report,
    _phase_report,
    _recombination_contig,
    _recombination_report,
    _refit_report,
    _relatedness_report,
    _task_seconds as _task_seconds,  # re-exported: callers and tests inspect timing lookup here
)
from .settings.load import default_output
from .settings.schema import Settings

if TYPE_CHECKING:
    from ..contracts.contigs import AnalysisContigs
    from ..contracts.genetic_map import GeneticMapSet
    from ..core.ties import TieCensus
    from ..engine.graph import Task, TaskKey
    from ..engine.records import RunRecorder
    from ..stages.configure import ResolvedConfiguration, StageConfigs
    from ..stages.graph import Cut, Node, RunGraph
    from ..stages.inputs.sources import CanonicalOrderSource
    from ..store.store import CheckpointStore

__all__ = ["RunPaths", "RunResult", "run_paths", "resolve_cores", "error_report"]


@dataclass(frozen=True)
class RunResult:
    """A complete or cleanly stopped invocation, with its processed contig names."""

    state: str
    stopped_after: str | None
    contigs: tuple[str, ...]


def run_paths(settings: Settings) -> RunPaths:
    """Resolve output, checkpoint and log defaults without making directories."""
    output = settings.run.output or default_output(settings)
    checkpoints = settings.run.checkpoints or output / "checkpoints"
    return RunPaths(output, checkpoints, output / "logs")


def resolve_cores(settings: Settings) -> int:
    """Apply the automatic CPU budget or check an explicit ceiling against affinity."""
    from ..engine.runtime import affinity_cpus, automatic_cpus

    cores = settings.execution.cores
    if cores == "auto":
        return automatic_cpus()
    if isinstance(cores, bool) or not isinstance(cores, int) or cores < 1:
        raise SettingsError("[execution] cores must be auto or a positive integer")
    available = affinity_cpus()
    if cores > available:
        raise ResourceError(f"[execution] cores = {cores} exceeds the CPU affinity ({available})")
    return cores


def error_report(error: BaseException, args: argparse.Namespace) -> Path:
    """Atomically write an internal-error traceback and return the report path."""
    if getattr(args, "command", None) in ("observations", "copy"):
        # observations requires a new or empty --output directory, and copy never writes to the run it reads.
        directory = Path(tempfile.gettempdir()) / "haplotypes-errors"
    else:
        target = getattr(args, "output", None) or getattr(args, "run_directory", None)
        directory = Path(target) / "logs" if target else Path(tempfile.gettempdir()) / "haplotypes-errors"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%f")
    path = directory / f"error_{stamp}_{os.getpid()}.json"
    payload: dict[str, Any] = {
        "command": args.command,
        "type": type(error).__name__,
        "message": str(error),
        "traceback": "".join(traceback.format_exception(error)),
    }
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
    return path


@dataclass(frozen=True)
class TieCensusSink:
    """Append explicit tie-census events to the per-process JSONL log."""

    directory: Path

    def __call__(self, event: TieCensus) -> None:
        import fcntl
        import json

        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"census.{os.getpid()}.jsonl"
        row = dict(kind=event.kind, key=event.key, values=list(event.values))
        with path.open("a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True)
class PreparedRun:
    """The fully checked invocation; construction performs no science or writes."""

    settings: Settings
    paths: RunPaths
    cores: int
    source: CanonicalOrderSource | None
    parameters: StageConfigs
    genetic_maps: GeneticMapSet
    manifest: dict[str, Any] | None
    analysis: AnalysisContigs
    read_only: bool = False
    checked_reuse: dict[str, str] | None = None


def memory_limit(settings: Settings) -> int | None:
    """Translate the execution-only auto sentinel for the runtime's memory governor."""
    value = settings.execution.memory_limit
    return None if value == "auto" else int(value)


def _existing_store(paths: RunPaths) -> CheckpointStore | None:
    """Inspect a present store without creating an absent output or checkpoint root."""
    from ..store.container import CheckpointMismatch
    from ..store.store import CheckpointStore

    if not paths.checkpoints.exists():
        return None
    if not paths.checkpoints.is_dir():
        raise CheckpointMismatch(f"{paths.checkpoints}: checkpoints must be a directory; use a new output root")
    try:
        store = CheckpointStore(paths.checkpoints)
    except RuntimeError as error:
        raise CheckpointMismatch(str(error)) from None
    store.check_layout()
    return store


# The stages whose record identities this process takes from the run folder's remembered sources (interface.reuse),
# by checkpoint directory: the workers of the runtime started for that folder pin the same stages.
_REUSED: dict[str, tuple[str, ...]] = {}


def _apply_record_reuse(paths: RunPaths, settings: Settings, command: str) -> dict[str, str] | None:
    """Apply the run folder's record-reuse state before any record identity is derived (interface.reuse)."""
    from . import reuse

    asked = reuse.requested(settings.execution.reuse_records)
    if not Path(paths.checkpoints).is_dir():
        if asked:
            raise SettingsError(f"{paths.checkpoints}: reuse_records needs an existing run folder")
        # a new run folder reuses nothing, whatever an earlier command of this process pinned
        from ..store.identity import pin_stage_sources

        pin_stage_sources({})
        _REUSED[str(paths.checkpoints)] = ()
        return
    # Pin provisionally while checking the source, manifest and graph prerequisites.
    readonly = command in reuse.READ_ONLY
    pins = reuse.install(paths.checkpoints, asked, command if readonly else "status")
    _REUSED[str(paths.checkpoints)] = tuple(pins)
    return None if readonly or (asked is None and not pins) else pins


def _persist_reuse(prepared: PreparedRun, command: str) -> None:
    if prepared.checked_reuse is not None:
        from . import reuse

        asked = reuse.requested(prepared.settings.execution.reuse_records)
        reuse.install(prepared.paths.checkpoints, asked, command, checked=prepared.checked_reuse)


def check_run(
    settings: Settings, *, command: str = "run", tie_reverse: bool = False, contigs: tuple[str, ...] | None = None
) -> PreparedRun:
    """Apply ENG-02 fail-fast checks in order, before computation or filesystem writes.

    Paths, CPU affinity, release/layout, canonical source check, parameters, maps and
    configured-contig gates are checked in that order. Init and run may lack a bound
    manifest; run performs the same serialized initialization before its graph.
    Numerical policy is checked before importing scientific dependencies.
    """
    from ..core.errors import SettingsError
    from ..engine.runtime import configure_worker

    paths = run_paths(settings)
    cores = resolve_cores(settings)
    configure_worker(cores)
    # after the numerical policy: the record-reuse state reads the store, which imports NumPy
    checked_reuse = _apply_record_reuse(paths, settings, command)
    from ..store.releases import check_directory_release

    check_directory_release(paths.output)
    store = _existing_store(paths)
    from ..contracts.contigs import AnalysisContigs
    from ..stages.configure import configure, genetic_maps

    read_only = command == "report"
    source = None
    if not read_only:
        from ..stages.inputs.sources import observation_source

        try:
            source = observation_source(settings, reverse=tie_reverse)
            source.check()
        except OSError as error:
            from ..core.errors import InputError

            raise InputError(f"cannot read input source: {error}") from error
    parameters = configure(settings)
    maps = genetic_maps(settings)
    if settings.genetic_map.file is not None and not any(maps.for_contig(c).has_map for c in settings.input.contigs):
        # Map chromosomes are matched by exact name (never guessed): a file naming none of the contigs would leave
        # every contig on the fallback rate while the run appears to use the supplied map.
        from ..core.errors import InputError

        raise InputError(
            f"{settings.genetic_map.file}: the genetic map names none of the configured contigs "
            f"({', '.join(settings.input.contigs[:5])}{', ...' if len(settings.input.contigs) > 5 else ''}); "
            f"its chromosomes are {', '.join(sorted(maps.maps)[:5])}{', ...' if len(maps.maps) > 5 else ''}. "
            "Name the map's chromosomes as the input names its contigs."
        )
    manifest = None if store is None else store.manifest("run")
    if contigs is not None and (len(set(contigs)) != len(contigs) or set(contigs) - set(settings.input.contigs)):
        raise SettingsError("selected contigs must be unique members of the initialized contig list")
    analysis = AnalysisContigs(tuple(settings.input.contigs), tuple(settings.run.exclude_contigs))
    if command not in {"init", "run"} and manifest is None:
        raise SettingsError(f"{paths.output}: run has not been initialized; use haplotypes init")
    return PreparedRun(
        settings, paths, cores, source, parameters, maps, manifest, analysis,
        read_only=read_only, checked_reuse=checked_reuse,
    )


def _manifest_for(
    resolved: ResolvedConfiguration, source: CanonicalOrderSource, *, tie_reverse: bool, tie_keep: tuple[str, ...]
) -> dict[str, Any]:
    """Add the source descriptor and explicit conventions to the frozen run binding."""
    from ..core.digest import jsonable
    from ..store.protocol import NumericalPolicy

    return jsonable(
        dict(
            **resolved.manifest(),
            source=dict(
                kind=source.kind,
                identity=source.identity(),
                input_identity=source.inner.identity(),
                input_sample_ids=source.input_sample_ids(),
                reference_vcf=str(source.path) if source.kind == "vcf" else None,
            ),
            ties=dict(reverse=tie_reverse, keep=tie_keep),
            numerical_policy=NumericalPolicy.current(),
        )
    )


def _match_manifest(actual: dict[str, Any], expected: dict[str, Any], *, recombination: bool = False) -> None:
    """Refuse changed upstream science; the alias binds its downstream parameters separately."""
    import copy

    from ..core.digest import canonical_json
    from ..core.errors import SettingsError

    actual, expected = copy.deepcopy(actual), copy.deepcopy(expected)
    # This is display provenance; source/payload identities are content based.
    actual.get("source", {}).pop("reference_vcf", None)
    expected.get("source", {}).pop("reference_vcf", None)
    if recombination:
        actual.get("parameters", {}).pop("recombination", None)
        expected.get("parameters", {}).pop("recombination", None)
    if canonical_json(actual) != canonical_json(expected):
        raise SettingsError("resolved configuration differs from the initialized manifest; use a new output root")


def _match_bound_configuration(
    candidate: dict[str, Any],
    manifest: dict[str, Any],
    store: CheckpointStore,
    resolved: ResolvedConfiguration,
    *,
    allow_new_recombination: bool = False,
    contigs: Sequence[str] | None = None,
    check_recombination: bool = True,
) -> None:
    """Check immutable init science plus recombination's independently bound downstream choice."""
    from ..core.digest import canonical_json

    _match_manifest(candidate, manifest, recombination=True)
    if allow_new_recombination or not check_recombination:
        return  # The alias checks every existing RC binding before its first write.
    changed = canonical_json(candidate["parameters"]["recombination"]) != canonical_json(
        manifest["parameters"]["recombination"]
    )
    from ..stages.analysis import location
    from ..store.store import CheckpointStore

    store = CheckpointStore(location(store.root, resolved.analysis), nthreads=store.nthreads)
    target_contigs = resolved.analysis.included if contigs is None else tuple(contigs)
    if changed and any(not store.contig(c).has("configuration/recombination") for c in target_contigs):
        raise SettingsError(
            "resolved recombination configuration differs from init without a complete stage binding; "
            "use the recombination command on an independent upstream root"
        )
    if contigs is None:
        _check_recombination_bindings(store, resolved)
    elif target_contigs:
        _check_recombination_bindings(store, resolved, contigs=target_contigs)


def _output_selection(output: Path, settings: Settings) -> None:
    """Keep formatting choices beside their outputs, outside the checkpoint root."""
    payload = dict(schema=1, export_enabled=settings.export.enabled, pair_sharing=settings.painting.pair_sharing)
    with atomic_path(output / "output_selection.json") as temporary:
        temporary.write_text(json.dumps(payload, indent=2) + "\n")


def _analysis_selection(prepared: PreparedRun, selection: AnalysisContigs) -> None:
    """Publish the chosen analysis only after the invocation's prerequisite checks."""
    from ..core.digest import canonical_json
    from ..stages.analysis import declare, output_directory
    from ..stages.analysis.records import DEFINITION
    from ..store.store import CheckpointStore

    output = prepared.paths.output
    if selection.excluded:
        store = CheckpointStore(prepared.paths.checkpoints)
        if prepared.read_only:
            if canonical_json(store.control(DEFINITION + selection.namespace)) != canonical_json(selection.document()):
                raise SettingsError("this included-contig set has not been run")
        else:
            declare(store, selection)
        destination = output_directory(output, selection)
        destination.mkdir(parents=True, exist_ok=True)
        with atomic_path(destination / "analysis_contigs.json") as temporary:
            temporary.write_text(json.dumps(selection.document(), indent=2) + "\n")
    if selection.excluded or (output / "analysis_selection.json").exists():
        with atomic_path(output / "analysis_selection.json") as temporary:
            temporary.write_text(
                json.dumps(
                    dict(selection.document(), output_directory=str(output_directory(output, selection))), indent=2
                )
                + "\n"
            )


def _strip_transient_execution(execution: Any) -> Any:
    """Clear node-local / per-invocation execution flags before writing a portable config.toml."""
    return replace(
        execution,
        cores="auto",
        scratch=None,
        memory_limit="auto",
        max_contigs=0,
        serial=False,
        contig_lanes="auto",
        reuse_records=(),
    )


def _initialise(prepared: PreparedRun, *, tie_reverse: bool, tie_keep: tuple[str, ...]) -> ResolvedConfiguration:
    """Serialize init, materialise a simulation once and bind its resolved configuration."""
    import fcntl

    from ..stages.configure import bind_resolved, resolve
    from ..store.protocol import mark_complete
    from ..store.store import CheckpointStore
    from .settings.load import write_settings

    assert prepared.source is not None
    store = CheckpointStore(prepared.paths.checkpoints, nthreads=prepared.cores)
    # This invocation-level lock protects random-seed resolution, including a crash
    # before manifest/run. The store's put-once operation remains the final arbiter.
    with (prepared.paths.checkpoints / ".init.lock").open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            existing = store.manifest("run")
            seeds = None if existing is None else existing.get("realised_seeds")
            if prepared.source.kind == "simulation":
                if existing is not None:
                    checked = resolve(
                        prepared.settings,
                        sample_ids=existing["sample_ids"],
                        maps=prepared.genetic_maps,
                        bound_seeds=seeds,
                        analysis=prepared.analysis,
                    )
                    candidate = dict(
                        existing, **checked.manifest(), ties=dict(reverse=tie_reverse, keep=list(tie_keep))
                    )
                    _match_manifest(candidate, existing)
                store.bind_layout()
                simulated = prepared.source.materialise(store, prepared.settings.input.contigs, cores=prepared.cores)
                seeds = {"simulation": simulated.seed}
            resolved = resolve(
                prepared.settings,
                sample_ids=prepared.source.sample_ids(),
                maps=prepared.genetic_maps,
                bound_seeds=seeds,
                analysis=prepared.analysis,
            )
            manifest = _manifest_for(resolved, prepared.source, tie_reverse=tie_reverse, tie_keep=tie_keep)
            if existing is not None:
                _match_manifest(manifest, existing)
            if existing is not None:
                manifest["source"]["reference_vcf"] = existing["source"].get("reference_vcf")
            _persist_reuse(prepared, "init")
            store.bind_run_manifest(manifest)
            bind_resolved(store.run, resolved)
            _analysis_selection(prepared, resolved.analysis)
            _output_selection(prepared.paths.output, prepared.settings)
            recorded_settings = replace(
                prepared.settings,
                run=replace(prepared.settings.run, stop_after=""),
                execution=_strip_transient_execution(prepared.settings.execution),
            )
            write_settings(recorded_settings, prepared.paths.output / "config.toml")
            mark_complete(
                store.run,
                "init",
                {"configuration/resolved": resolved.identity},
                marker_path=prepared.paths.checkpoints / "markers/init.done",
            )
            from . import reuse

            reuse.record(
                prepared.paths.checkpoints,
                ("init",),
                _REUSED.get(str(prepared.paths.checkpoints), ()),
            )
            return resolved
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _resume_configuration(
    prepared: PreparedRun,
    *,
    tie_reverse: bool,
    tie_keep: tuple[str, ...],
    contigs: Sequence[str] | None = None,
) -> ResolvedConfiguration:
    """Verify the full init binding and attach an already materialised source read-only."""
    from ..core.digest import jsonable
    from ..core.errors import SettingsError
    from ..stages.configure import resolve
    from ..stages.init import records as init_records
    from ..store.protocol import NumericalPolicy, resume
    from ..store.store import CheckpointStore

    store = CheckpointStore(prepared.paths.checkpoints, nthreads=prepared.cores)
    manifest = store.manifest("run")
    if manifest is None:
        raise SettingsError(f"{prepared.paths.output}: run has not been initialized; use haplotypes init")
    resolved = resolve(
        prepared.settings,
        sample_ids=manifest["sample_ids"],
        maps=prepared.genetic_maps,
        bound_seeds=manifest["realised_seeds"],
        analysis=prepared.analysis,
    )
    candidate = dict(
        manifest,
        **resolved.manifest(),
        ties=dict(reverse=tie_reverse, keep=list(tie_keep)),
        numerical_policy=jsonable(NumericalPolicy.current()),
    )
    _match_bound_configuration(candidate, manifest, store, resolved, contigs=contigs)
    if prepared.source is not None and prepared.source.kind == "simulation":
        from ..stages.inputs.simulation import COMPLETE, load_manifest

        saved = load_manifest(store)
        if saved is None or saved.state != COMPLETE:
            raise SettingsError("simulation initialization is incomplete; rerun haplotypes init")
        prepared.source.materialise(store, prepared.settings.input.contigs, cores=prepared.cores)
    if prepared.source is not None:
        _match_bound_configuration(
            _manifest_for(resolved, prepared.source, tie_reverse=tie_reverse, tie_keep=tie_keep),
            manifest,
            store,
            resolved,
            check_recombination=False,
        )
    if resume(store.run, "configuration/resolved", init_records.expected(manifest, resolved)) is None:
        raise SettingsError("resolved configuration publication is missing; rerun haplotypes init")
    return resolved


def _analysis_reader(prepared, selection):
    from ..results.reader import Results
    from ..stages.analysis import location

    # location() already scopes an excluded-contig selection into its StoreLocation namespace (and Results rejects a
    # second exclusion beside an explicit StoreLocation); () keeps a full selection from adopting active exclusions.
    return Results(
        prepared.paths.output,
        checkpoints=location(prepared.paths.checkpoints, selection),
        exclude_contigs=(),
    )


def _report_rate(prepared: PreparedRun) -> None:
    """Print the relatedness stage's recombination-rate decision once in the run log (rl20), with its warning."""
    from ..stages.analysis import location
    from ..stages.relatedness.families_records import load, result_reader
    from ..store.store import CheckpointStore

    store = CheckpointStore(location(prepared.paths.checkpoints, prepared.analysis))
    manifest = store.manifest("run")
    reader = None if manifest is None else result_reader(store, manifest, product="families")
    product = None if reader is None else load(store.run, reader.identity)
    rate = None if product is None else product.rate
    # rl21: a two-source fit outside its validated depth, or on a cohort that does not look like a two-source cross
    for warning in getattr(getattr(product, "sources", None), "warnings", ()):
        print(f"WARNING: {warning}", flush=True)
    if rate is None:
        return
    if rate.gate_passed:
        text = (
            f"genome-wide recombination rate from relatives {rate.estimate_cm_per_mb:.3g} cM/Mb, 95 % "
            f"{rate.interval_kind.replace('_', ' x ')} interval [{rate.interval_low_cm_per_mb:.2f}, "
            f"{rate.interval_high_cm_per_mb:.2f}] ({rate.meioses} meioses, "
            f"{sum(1 for status in rate.family_status if status == 'used')} families)"
        )
    else:
        text = "genome-wide recombination rate from relatives not determined"
    if rate.decision == "adopted":
        text += (
            f"; contigs without a map file use {rate.working_rate_cm_per_mb:g} cM/Mb instead of the supplied "
            f"{rate.supplied_rate_cm_per_mb:g} cM/Mb ({rate.decision_reason})"
        )
    else:
        text += f"; the supplied map is kept ({rate.decision_reason})"
    print(f"Recombination rate: {text}", flush=True)
    if rate.warning:
        print(f"WARNING: {rate.warning}", flush=True)


def _pedigree_identity(receipt: Any) -> str | None:
    """The published pedigree product's identity in a task reply (decision.product_receipt), else None."""
    from collections.abc import Mapping

    from ..stages.pedigree.records import PRODUCT

    if not isinstance(receipt, Mapping):
        return None
    return next((value for key, value in receipt.items() if getattr(key, "key", None) == PRODUCT), None)


def _report_material(prepared: PreparedRun, receipt: Any) -> None:
    """Print the decision rule and the measured material, once per completed run."""
    from ..stages.analysis import location
    from ..stages.pedigree.records import PRODUCT
    from ..store.protocol import read_items
    from ..store.store import CheckpointStore

    identity = _pedigree_identity(receipt)
    if not identity:
        return
    store = CheckpointStore(location(prepared.paths.checkpoints, prepared.analysis))
    record = read_items(store.run, PRODUCT, identity, ("reach",))
    material = None if record is None else record.payload.get("reach")
    if material and material.get("statement"):
        print(material["statement"], flush=True)


def _phase_costs(prepared: PreparedRun, resolved: ResolvedConfiguration) -> dict[str, float]:
    """Plan longest contigs first from site positions, without decoding genotypes.

    Evidence (or initial simulation reads) already carries the site-axis length.
    A fresh VCF uses declared contig lengths when available. Missing sizes get
    a neutral cost. These are scheduling hints only.
    """
    from ..store.store import CheckpointStore

    store = CheckpointStore(prepared.paths.checkpoints)
    costs = {}
    lengths: dict[str, int] = {}
    if prepared.source is not None and prepared.source.kind == "vcf":
        lengths = cast(Any, prepared.source.inner).header.lengths
    for contig in resolved.contigs:
        file = store.contig(contig)
        costs[contig] = float(max(1, lengths.get(contig, 1)))
        info = file.info("evidence")
        if info is None:
            info = file.info("simulation/reads")
        if info is not None:
            # Read ``positions`` shape from metadata placeholders without decoding the int64[L] buffer.
            shape = file._array_shapes(info, ("positions",), nthreads=1, path=("payload",))["positions"]
            n_sites = shape[0] if shape else 1
            costs[contig] = float(max(1, n_sites) * len(resolved.sample_ids))
    return costs


def _model_actions(prepared, resolved, cut, *, outputs=None, ties=None, divisor_gather=False):
    """Bind the stage-owned factories for the selected graph cut."""
    import importlib

    from ..stages import record_support
    from ..stages.analysis import location, output_directory
    from ..stages.analysis.records import ANALYSIS_STAGES
    from ..stages.catalog import STAGES
    from ..stages.context import StageRun
    from ..stages.graph import Node

    context = StageRun(
        str(prepared.paths.checkpoints),
        str(prepared.paths.output),
        resolved,
        prepared.genetic_maps,
        prepared.manifest,
        prepared.cores,
        ties,
        prepared.source,
        str(_scratch_base(prepared)),
    )
    analysis = resolved.analysis
    selected = context
    if analysis.excluded:
        selected = replace(
            context,
            root=location(prepared.paths.checkpoints, analysis),
            manifest=dict(prepared.manifest, analysis=analysis.document()),
            output=str(output_directory(prepared.paths.output, analysis)),
        )
    cut_node_set = frozenset(cut.nodes)
    actions = (
        {}
        if outputs is None
        else {key: value for key, value in outputs.items() if key in cut_node_set and not isinstance(value, Node)}
    )
    with record_support.stamp_scope():
        for key in cut.nodes:
            if key not in actions:
                module = importlib.import_module("haplotype_reconstruction." + STAGES[key.stage].tasks)
                bound = selected if key.stage in ANALYSIS_STAGES else context
                if key.stage == "calibration_divisor":
                    actions[key] = module.task(key, bound, gather_only=divisor_gather)
                elif key.stage == "pedigree":
                    actions[key] = module.task(key, bound, gather_only=cut.step == "pedigree.gather")
                else:
                    actions[key] = module.task(key, bound)
    return actions


def _complete_workflow(
    prepared: PreparedRun, cut: Cut, tasks: Sequence[Task], values: Mapping[TaskKey, object], recorder: RunRecorder
) -> None:
    """Write workflow markers only after verifying the records declared by executed tasks."""

    from ..core.errors import InvariantError
    from ..engine.graph import RecordKey
    from ..stages.analysis import location, output_directory
    from ..stages.graph import complete_cut
    from ..store.store import CheckpointStore

    selection = prepared.analysis
    store = CheckpointStore(location(prepared.paths.checkpoints, selection))
    output = output_directory(prepared.paths.output, selection)
    manifest = store.manifest("run")
    if manifest is None:
        raise InvariantError("completed workflow has no bound run manifest")
    nodes = tuple(key for key in cut.nodes if key.stage != "report")
    node_set = frozenset(nodes)
    containers = {"run": store.run, **{c: store.contig(c) for c in prepared.settings.input.contigs}}
    outputs = {}
    for task in tasks:
        if task.key not in node_set:
            continue
        value = values[task.key]
        if task.key.stage == "pedigree" and task.key.unit == "run":
            # The stored decision replies with its publication receipt, never the product:
            # check it against the independently bound reader and the record on disk.

            reader = _analysis_reader(prepared, selection)
            request = reader.stage_request("pedigree")
            if reader.receipt(request) is None:
                raise InvariantError("pedigree completed without its checked publication")
            checked = {RecordKey("run", request.key): request.identity}
            if value != checked:
                raise InvariantError("pedigree receipt differs from its checked publication")
            outputs[task.key] = checked
        elif (
            isinstance(value, dict)
            and value
            and all(isinstance(key, RecordKey) and isinstance(identity, str) for key, identity in value.items())
        ):
            outputs[task.key] = value
        elif isinstance(value, str) and task.outputs:
            outputs[task.key] = {key: value for key in task.outputs}
        elif task.key.stage == "discovery":
            from ..stages.discovery import records as discovery_records

            discovery_request = discovery_records.result_reader(
                store, manifest, product="discovery", contig=task.key.scope
            )
            if discovery_request is None:
                raise InvariantError("discovery completed without its checked block domain")
            outputs[task.key] = {
                RecordKey(task.key.scope, key): identity for key, identity in discovery_request.identities.items()
            }
        else:
            raise InvariantError(f"{task.key}: stage did not return its declared publication identities")
    if not nodes:
        if cut.step == "report":
            with atomic_path(output / "report.done") as temporary:
                temporary.write_text("complete\n")
        return
    scopes = tuple(dict.fromkeys(key.scope for key in nodes if key.scope != "run"))
    step = cut.step
    if step == "reconstruct" and not any(key.stage == "painting" for key in nodes):
        # Before the run calibration a reconstruction stops at the contig's final assembly, and its marker says
        # so. reconstruct.CONTIG.done includes painting, the contig's site allele-loss profile and contamination cells.
        step = "assembly"
    if step == "calibrate" and len(nodes) == 1:
        step += "." + nodes[0].stage.removeprefix("calibration_")
    name = step + (
        "." + scopes[0]
        if (cut.step in {"evidence", "reconstruct", "phase"} or step.startswith(("calibrate.", "pedigree."))) and len(scopes) == 1
        else ""
    )

    if step == "calibrate.divisor_fit":
        name += "." + nodes[0].round

    # the containers' envelope checks run concurrently (file reads and decodes after the graph).
    if not complete_cut(
        replace(cut, nodes=nodes),
        containers,
        outputs,
        prepared.paths.checkpoints / "markers" / selection.namespace / (name + ".done"),
        map_work=_threaded_each,
    ):
        raise InvariantError(f"{cut.step}: declared products did not pass completion checks")
    recorder.published(
        {key.container + "/" + key.key: identity for records in outputs.values() for key, identity in records.items()}
    )
    if cut.step == "run" and not cut.clean_stop:
        with atomic_path(output / "report.done") as temporary:
            temporary.write_text("complete\n")


def _output_actions(
    prepared: PreparedRun,
    resolved: ResolvedConfiguration,
    *,
    report_only: bool = False,
    nodes_only: bool = False,
    selected: Collection[TaskKey] | None = None,
) -> dict[TaskKey, Task | Node]:
    """Declare output dependencies before cuts, preserving separate scientific release records.

    When ``nodes_only`` is true, return pure ``Node(key, depends_on)`` topology matching the full
    declaration without opening the analysis reader or probing per-contig checkpoint containers.
    When ``selected`` is supplied, materialize ``Task`` objects only for keys in ``selected``.
    """

    from ..engine.graph import ResourceRequest, ResultRef, TaskKey
    from ..stages.graph import Node

    def key(stage: str, c: str = "run") -> TaskKey:
        return TaskKey(stage, "run" if c == "run" else "contig", c)

    included = resolved.analysis.included
    export_enabled = prepared.settings.export.enabled
    dependencies: dict[str, tuple[TaskKey, ...]] = {
        "quality": tuple(key("evidence", c) for c in included),
        "painting": tuple(key("painting", c) for c in included),
        "calibration": (key("calibration"),),
        "contamination": (key("contamination"),),
        "relatedness": (key("relatedness"),),
        "pedigree": (key("pedigree"),),
        "refit": tuple(key("refit", c) for c in included),
        "phase": tuple(key("phase", c) for c in included),
        "recombination": tuple(key("recombination", c) for c in included),
    }
    manifest_key = TaskKey("report", "run", "run", "export_manifest")
    actions: dict[TaskKey, Task | Node] = {}

    if nodes_only:
        synthetic = bool(prepared.manifest and prepared.manifest.get("source", {}).get("kind") == "simulation")
        if prepared.manifest is None and prepared.source is not None:
            synthetic = prepared.source.kind == "simulation"
        if synthetic:
            dependencies["truth"] = (key("init"),)
        for c in included:
            sk = key("sites", c)
            actions[sk] = Node(sk, (key("evidence", c),))
            rk = key("release", c)
            actions[rk] = Node(rk, tuple(key(stage, c) for stage in ("assembly", "painting", "refit", "evidence")))
            if export_enabled:
                ek = key("export", c)
                actions[ek] = Node(ek, (*(key(stage, c) for stage in ("sites", "release", "phase")), key("contamination")))
        if export_enabled:
            part_keys = tuple(TaskKey("report", "contig", c, "export_manifest") for c in included)
            for c, pk in zip(included, part_keys, strict=True):
                actions[pk] = Node(pk, (key("export", c), key("release", c)))
            actions[manifest_key] = Node(manifest_key, part_keys)
        dependencies["complete"] = tuple(dict.fromkeys(k for values in dependencies.values() for k in values))
        dependencies["science"] = dependencies["complete"]
        if export_enabled and not report_only:
            dependencies["complete"] += (manifest_key,)
        for family in ("quality", "painting", "recombination"):
            reader_keys = tuple(TaskKey("report", "contig", c, family) for c in included)
            for dependency, rkey in zip(dependencies[family], reader_keys, strict=True):
                actions[rkey] = Node(rkey, (dependency,))
            gkey = TaskKey("report", "run", "run", family)
            actions[gkey] = Node(gkey, reader_keys)
        if prepared.settings.painting.pair_sharing:
            reader_keys = tuple(TaskKey("report", "contig", c, "pair_sharing") for c in included)
            for dependency, rkey in zip(dependencies["painting"], reader_keys, strict=True):
                actions[rkey] = Node(rkey, (dependency,))
            gkey = TaskKey("report", "run", "run", "pair_sharing")
            actions[gkey] = Node(gkey, reader_keys)
        for name in ("calibration", "contamination", "truth", "relatedness", "pedigree", "refit", "phase", "complete"):
            if name not in dependencies:
                continue
            round_name = "ties" if name == "complete" else name
            after = tuple(dependencies[name])
            if name == "pedigree":
                after += tuple(dependencies.get("contamination", ()))
            elif name == "refit":
                after += (key("miss_fit"),)
            if name == "complete":
                sources = tuple(dependencies.get("painting", ())) or dependencies.get("science", after)
                run_sources: list[TaskKey] = []
                by_scope: dict[str, list[TaskKey]] = {}
                for src in sources:
                    if src.scope == "run":
                        run_sources.append(src)
                    else:
                        by_scope.setdefault(src.scope, []).append(src)
                reader_keys = tuple(TaskKey("report", "contig", c, "ties") for c in included)
                for c, rkey in zip(included, reader_keys, strict=True):
                    actions[rkey] = Node(rkey, tuple(dict.fromkeys((*by_scope.get(c, ()), *run_sources))))
                after += reader_keys
            gkey = TaskKey("report", "run", "run", round_name)
            actions[gkey] = Node(gkey, after)
        return actions

    from ..outputs.reports.tasks import run_tasks
    from ..stages.analysis import location, output_directory
    from ..stages.context import StageRun
    from ..stages.sites.tasks import task as sites_task

    sel = None if selected is None else frozenset(selected)
    reader = _analysis_reader(prepared, resolved.analysis)
    root = location(prepared.paths.checkpoints, resolved.analysis)
    output = output_directory(prepared.paths.output, resolved.analysis)
    manifest = (
        dict(prepared.manifest, analysis=resolved.analysis.document())
        if prepared.manifest is not None and resolved.analysis.excluded
        else prepared.manifest
    )
    context = StageRun(
        root,
        str(output),
        resolved,
        prepared.genetic_maps,
        manifest,
        prepared.cores,
        source=prepared.source,
    )

    if export_enabled:
        from ..stages.export.tasks import task as export_task

    for c in included:
        sk = key("sites", c)
        if sel is None or sk in sel:
            actions[sk] = sites_task(sk, context)
        # Defer release task construction (and its _has_matching_release check) to _model_actions so
        # commands whose cut omits release never inspect release checkpoints serially across every contig.
        rk = key("release", c)
        actions[rk] = Node(rk, tuple(key(stage, c) for stage in ("assembly", "painting", "refit", "evidence")))
        if export_enabled:
            ek = key("export", c)
            if sel is None or ek in sel:
                actions[ek] = export_task(ek, context, full_length=prepared.settings.export.full_length)
    if reader.synthetic:
        dependencies["truth"] = (key("init"),)
    if export_enabled:
        if sel is None or any(k.stage == "report" and k.round == "export_manifest" for k in sel):
            from ..stages.export.tasks import manifest_tasks

            declarations = manifest_tasks(
                context, full_length=prepared.settings.export.full_length, contigs=included
            )
            actions.update((task.key, task) for task in declarations if sel is None or task.key in sel)
            manifest_key = declarations[-1].key
    dependencies["complete"] = tuple(dict.fromkeys(k for values in dependencies.values() for k in values))
    dependencies["science"] = dependencies["complete"]
    if export_enabled and not report_only:
        dependencies["complete"] += (manifest_key,)
    for task in run_tasks(
        reader,
        output,
        dependencies,
        reverse_conventions=reader.manifest["ties"]["reverse"],
        pair_sharing=prepared.genetic_maps if prepared.settings.painting.pair_sharing else None,
        selected=sel,
    ):
        if task.key.round == "recombination":
            if task.key.unit == "contig":
                task = replace(
                    task,
                    function=_recombination_contig,
                    args=(*task.args, ResultRef(key("recombination", task.key.scope))),
                    kwargs={"elapsed_seconds": None, "lookup_elapsed": False},
                )
            else:
                task = replace(task, function=_recombination_report, kwargs={**task.kwargs, "reader": reader})
        elif task.key.round == "painting" and task.key.unit == "contig":
            task = replace(
                task,
                kwargs={**task.kwargs, "painting_identity": ResultRef(key("painting", task.key.scope))},
            )
        elif task.key.round == "ties":
            if task.key.unit == "contig":
                task = replace(
                    task,
                    kwargs={**task.kwargs, "painting_identity": ResultRef(key("painting", task.key.scope))},
                )
            else:
                task = replace(
                    task,
                    kwargs={**task.kwargs, "pedigree_identity": ResultRef(key("pedigree"))},
                )
        elif task.key.round == "phase":
            task = replace(task, function=_phase_report, kwargs={})
        elif task.key.round == "refit":
            task = replace(
                task,
                function=_refit_report,
                depends_on=tuple(dict.fromkeys((*task.depends_on, key("miss_fit")))),
                kwargs={
                    "refits": {c: ResultRef(key("refit", c)) for c in included},
                    "miss_fit": ResultRef(key("miss_fit")),
                },
            )
        elif task.key.round == "relatedness":
            task = replace(
                task,
                function=_relatedness_report,
                kwargs={"relatedness": ResultRef(key("relatedness"))},
            )
        elif task.key.round == "pedigree":
            task = replace(
                task,
                function=_pedigree_report,
                resources=ResourceRequest(1, prepared.cores),
                kwargs={
                    "pedigree": ResultRef(key("pedigree")),
                    "contamination": ResultRef(key("contamination")),
                },
            )
        actions[task.key] = task
    return actions


def _attach_reports(graph: RunGraph, cut: Cut) -> Cut:
    """Attach writers whose science is in this cut, retaining the checked external prerequisites."""

    from ..engine.graph import TaskKey

    if cut.step not in {
        "run", "evidence", "relatedness", "reconstruct", "calibrate", "pedigree", "pedigree.gather", "phase", "recombination",
    }:
        return cut
    selected = set(cut.nodes)
    for node in graph.nodes:
        if node.key.stage == "report" and set(node.dependencies) <= selected:
            selected.add(node.key)
    # A scatter cut cannot publish a run-level family until all its parts are ready.
    selected = {
        key
        for key in selected
        if not (
            key.stage == "report"
            and key.unit == "contig"
            and key.round in {"quality", "painting", "pair_sharing", "recombination", "ties", "export_manifest"}
            and TaskKey("report", "run", "run", key.round) not in selected
        )
    }
    return replace(cut, nodes=tuple(node.key for node in graph.nodes if node.key in selected))


def _prerequisites(prepared, resolved, cut):
    """Resolve the cut's prerequisites through stage-owned requests and one receipt check."""
    from concurrent.futures import ThreadPoolExecutor

    from ..outputs.export.records import SCHEMA, ExportConfig, ExportRecord
    from ..outputs.export.records import complete as export_complete
    from ..results.reader import Results
    from ..stages.analysis import output_directory
    from ..stages.analysis.records import ANALYSIS_STAGES
    from ..stages.init import records as init_records
    from ..stages.init.tasks import check
    from ..store.store import CheckpointStore

    allow_partial = cut.step == "report"
    selected = _analysis_reader(prepared, resolved.analysis)
    upstream = Results(prepared.paths.output, checkpoints=prepared.paths.checkpoints, exclude_contigs=())
    export_dir = output_directory(prepared.paths.output, resolved.analysis) / "export"

    def _resolve_one(key):
        results = selected if key.stage in ANALYSIS_STAGES else upstream
        contig = None if key.scope == "run" else key.scope
        if key.stage == "init":
            return key, check(str(prepared.paths.checkpoints), init_records.expected(results.manifest, resolved))
        if key.stage == "export":
            if allow_partial and not CheckpointStore(results.checkpoint_location).contig(contig).has(export_records.KEY):
                return key, None
            identity = export_records.expected(
                results, contig, ExportConfig(full_length=prepared.settings.export.full_length)
            )
            saved = results.output_receipt("outputs/export", identity, SCHEMA, contig)
            if saved is None:
                if allow_partial:
                    return key, None
                raise SettingsError(f"{contig}: current export is not published")
            if cut.step == "report" and not export_complete(ExportRecord(**saved.payload), identity, export_dir):
                return key, None
            return key, identity
        request = results.stage_request(key.stage, contig, round_name=key.round)
        if results.receipt(request, contig) is None:
            if allow_partial:
                return key, None
            raise SettingsError(f"workflow prerequisite {key.stage} for {key.scope} is not published")
        return key, request.identity

    values = {}
    prereqs = tuple(cut.prerequisites)
    workers = min(max(1, int(prepared.cores)), len(prereqs), 16)
    if len(prereqs) >= 4 and workers > 1:
        # Check init first if present, then verify independent contig prerequisites concurrently (F259),
        # surfacing any error in deterministic cut.prerequisites order.
        ordered_results: list[tuple[Any, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_resolve_one, key) for key in prereqs]
            for fut in futures:
                ordered_results.append(fut.result())
        for key, val in ordered_results:
            if val is not None:
                values[key] = val
    else:
        for key in prereqs:
            _, val = _resolve_one(key)
            if val is not None:
                values[key] = val
    return values


def _available_reports(graph: RunGraph, cut: Cut, completed: Mapping[TaskKey, object]) -> Cut:
    """Retain each ready report gather and its collectors, using only checked publications."""
    from functools import cache

    report_nodes = set(cut.nodes)

    @cache
    def ready(key: TaskKey) -> bool:
        return key in completed or (key in report_nodes and all(ready(dep) for dep in graph.node(key).dependencies))

    ready_roots = [node for node in cut.nodes if node.unit == "run" and ready(node)]
    selected = {key for key in graph.closure(ready_roots) if key in report_nodes}
    prerequisites = {dep for key in selected for dep in graph.node(key).dependencies} - selected
    return replace(
        cut,
        nodes=tuple(key for key in cut.nodes if key in selected),
        prerequisites=tuple(key for key in cut.prerequisites if key in prerequisites),
    )


def execute(
    settings: Settings,
    *,
    command: str = "run",
    contig: str | None = None,
    contigs: tuple[str, ...] | None = None,
    calibration_stage: str | None = None,
    pedigree_stage: str | None = None,
    calibration_fold: int | None = None,
    calibration_divisor: float | None = None,
    list_divisor_fits: bool = False,
    tie_reverse: bool = False,
    tie_keep: tuple[str, ...] = (),
    tie_census: Path | None = None,
    in_process: bool = False,
) -> RunResult:
    """Execute one validated graph cut, returning a clean-stop result when requested."""
    if command == "pedigree" and contig is not None and pedigree_stage is None:
        pedigree_stage = "prepare"
    if pedigree_stage is not None and command != "pedigree":
        raise SettingsError("pedigree steps require the pedigree command")
    divisor_fit = None
    if calibration_fold is not None or calibration_divisor is not None:
        if command != "calibrate" or calibration_stage != "divisor" or contig is None or calibration_fold is None:
            raise SettingsError("use --fold with calibrate --contig CONTIG --stage divisor; --divisor is optional")
        if calibration_fold < 0:
            raise SettingsError("--fold must be nonnegative")
        from ..engine.graph import TaskKey
        from ..stages.painting.calibration_records import fit_round

        divisor_fit = TaskKey(
            "calibration_divisor_fit", "contig", contig, fit_round(calibration_fold, calibration_divisor),
        )
    if list_divisor_fits and (command != "calibrate" or calibration_stage != "divisor" or contig is not None):
        raise SettingsError("--list-fits requires the run-wide calibrate --stage divisor")
    prepared = check_run(settings, command=command, tie_reverse=tie_reverse, contigs=contigs)
    if command == "run" and prepared.manifest is None:
        from ..engine.runtime import isolated

        if prepared.source is not None and prepared.source.kind == "simulation":
            # Init materialises a simulation with its own worker pool. Its separate numerical runtime
            # keeps the subsequent graph free to declare its own complete preload set.
            isolated(
                execute,
                settings,
                cores=prepared.cores,
                command="init",
                tie_reverse=tie_reverse,
                tie_keep=tie_keep,
                tie_census=tie_census,
            )
        else:
            # An observation source's init reads its header and binds the manifest: no kernel, pool or worker, so
            # it runs here, without a second interpreter's start-up and imports before every run.
            execute(
                settings,
                command="init",
                tie_reverse=tie_reverse,
                tie_keep=tie_keep,
                tie_census=tie_census,
                in_process=in_process,
            )
        prepared = check_run(settings, command=command, tie_reverse=tie_reverse, contigs=contigs)
    from ..engine.records import record_run, run_log
    from ..engine.runtime import kernel_run
    from .settings.schema import to_dict

    raw_scope = (contig,) if contig is not None else contigs
    scope_contigs: tuple[str, ...] | None = None
    if raw_scope is not None:
        included_set = frozenset(prepared.analysis.included)
        scope_contigs = tuple(c for c in raw_scope if c in included_set)
    resolved = (
        None
        if command == "init"
        else _resume_configuration(prepared, tie_reverse=tie_reverse, tie_keep=tie_keep, contigs=scope_contigs)
    )
    if list_divisor_fits:
        from ..stages.analysis import location
        from ..stages.painting.calibration_tasks import divisor_fit_plan, divisor_plan
        from ..store.store import CheckpointStore

        assert resolved is not None
        upstream_store = CheckpointStore(prepared.paths.checkpoints)
        missing_evidence = [
            c
            for c in resolved.analysis.included
            if not upstream_store.contig(c).has("input/payload") or not upstream_store.contig(c).has("evidence")
        ]
        if missing_evidence:
            raise SettingsError(
                "calibrate --stage divisor --list-fits requires published evidence and observation pilot "
                f"(missing evidence for {', '.join(missing_evidence)})"
            )
        obs_reader = _analysis_reader(prepared, resolved.analysis)
        obs_request = obs_reader.stage_request("observation")
        if obs_request is None or obs_reader.receipt(obs_request) is None:
            raise SettingsError(
                "calibrate --stage divisor --list-fits requires the observation pilot to be published first"
            )
        plan = divisor_plan(location(prepared.paths.checkpoints, resolved.analysis), resolved, prepared.genetic_maps)
        print(json.dumps(divisor_fit_plan(plan, resolved)))
        return RunResult("complete", "divisor", tuple(plan[2]))
    if resolved is not None:
        if command == "phase" and contig is not None:
            if contig not in resolved.contigs:
                raise SettingsError(
                    f"unknown contig {contig!r}; configured contigs: {', '.join(resolved.contigs)}"
                )
            if contig in resolved.analysis.excluded:
                raise SettingsError(
                    f"{contig}: excluded from the final analysis; included contigs: "
                    + ", ".join(resolved.analysis.included)
                )
    tasks: tuple[Task, ...] = ()
    completed: dict[TaskKey, Any] = {}
    cut = None
    scheduling: dict[str, Any] = {}
    if command != "init":
        assert resolved is not None
        from ..engine.graph import ResultRef, TaskKey, run_graph
        from ..stages.graph import (
            Node,
            bind_tasks,
            build_graph,
            execution_options,
            preload_modules,
            task_preloads,
            with_kernel_tasks,
            workflow_cut,
        )

        output_actions = _output_actions(prepared, resolved, report_only=command == "report", nodes_only=True)
        output_nodes = tuple(
            item if isinstance(item, Node) else Node(item.key, item.depends_on) for item in output_actions.values()
        )
        graph = build_graph(
            settings.input.contigs,
            output_nodes=output_nodes,
            analysis=resolved.analysis,
            adopt_rate=resolved.parameters.relatedness.infers_rate,
            divisor_fit=divisor_fit,
        )
        painted: tuple[str, ...] = ()
        calibrated = False
        if (command == "run" and settings.execution.max_contigs) or command == "reconstruct":
            reader = _analysis_reader(prepared, resolved.analysis)
            if command == "run" and settings.execution.max_contigs:
                painted = tuple(c for c in resolved.analysis.included if reader.stage_present(c, "painting"))
            if command == "reconstruct":
                calibrated = bool(reader.stage_request("calibration"))
        if pedigree_stage is not None:
            from ..stages.graph import pedigree_scatter_cut

            graph, cut = pedigree_scatter_cut(graph, pedigree_stage, contig)
        else:
            cut = workflow_cut(
                graph,
                command,
                contig=contig,
                contigs=contigs,
                calibration_stage=calibration_stage,
                divisor_fit=divisor_fit,
                stop_after=(settings.run.stop_after or None) if command == "run" else None,
                serial=settings.serial if command == "run" else False,
                max_contigs=(settings.execution.max_contigs or None) if command == "run" else None,
                painted=painted,
                calibrated=calibrated,
            )
        cut = _attach_reports(graph, cut)
        completed = _prerequisites(prepared, resolved, cut)
        if command == "report":
            cut = _available_reports(graph, cut, completed)
        selected_outputs = frozenset(
            k
            for k in cut.nodes
            if k in output_actions and isinstance(output_actions[k], Node) and k.stage != "release"
        )
        if selected_outputs:
            output_actions = _output_actions(
                prepared, resolved, report_only=command == "report", selected=selected_outputs
            )
        from ..core.ties import TieSettings

        assert prepared.manifest is not None
        ties = TieSettings(
            reverse=bool(prepared.manifest["ties"]["reverse"]),
            keep=tuple(prepared.manifest["ties"].get("keep", ())),
            census=None if tie_census is None else TieCensusSink(tie_census.expanduser().resolve()),
        )
        actions = _model_actions(
            prepared, resolved, cut, outputs=output_actions, ties=ties,
            divisor_gather=command == "calibrate" and calibration_stage == "divisor",
        )
        painting_report_key = TaskKey("report", "run", "run", "painting")
        contamination_key = TaskKey("contamination", "run", "run")
        if (
            painting_report_key in actions
            and (contamination_key in cut.nodes or contamination_key in completed)
            and contamination_key not in actions[painting_report_key].depends_on
        ):
            # When contamination is in the active cut (or already published), order the painting report after it
            # so sample_switches.csv deterministically includes contamination_tier and the report receipt binds it.
            actions[painting_report_key] = replace(
                actions[painting_report_key],
                depends_on=(*actions[painting_report_key].depends_on, contamination_key),
                kwargs={**actions[painting_report_key].kwargs, "contamination": ResultRef(contamination_key)},
            )
        bound = bind_tasks(graph, cut, actions, completed=completed)
        tasks = bind_report_tasks(bound)
        # the contigs' size estimates (sites x samples) also order and weight the chromosome chains:
        # the largest contigs claim lanes first and a chain at least twice the median keeps a proportional floor.
        need_sizes = (
            bool(cut.nodes)
            and command != "report"
            and contig is None
            and not (command == "calibrate" and calibration_stage == "divisor")
        )
        sizes = _phase_costs(prepared, resolved) if need_sizes else None
        scheduling = execution_options(graph, cut, contig_costs=sizes, phase_costs=sizes)
        preload = tuple(dict.fromkeys((*task_preloads(bound), *preload_modules(tasks))))
        if command == "reconstruct":
            # Both reconstruction passes share one kernel cache, through assembly and then painting,
            # refit histograms and contamination cells.
            from ..stages.graph import step_preloads

            preload = tuple(dict.fromkeys((*preload, *step_preloads("reconstruct"))))
    else:
        preload = (
            ("haplotype_reconstruction.stages.inputs.simulation",)
            if prepared.source is not None and prepared.source.kind == "simulation"
            else ()
        )
    if command != "init":
        _persist_reuse(prepared, command)
    # Init reads its source's header and binds the manifest; it runs kernels only when it simulates the source.
    # Warming kernels during observation-only init or an empty cut avoids redundant compile-pool startup.
    warm = (command != "init" and bool(tasks)) or (
        command == "init" and prepared.source is not None and prepared.source.kind == "simulation"
    )
    if warm:
        _start_runtime(prepared, preload=preload)
    # else: an observation init or empty cut (no kernel, pool or worker) installs no numerical runtime, so a
    # run that follows in this interpreter starts the only one and a live forkserver is never replaced.
    if command != "init" and bool(tasks) and not in_process:
        from ..engine.runtime import start_forkserver

        start_forkserver()
    prepared.paths.logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%f")
    log = prepared.paths.logs / f"{command}_{stamp}_{os.getpid()}.log"
    config_record = dict(
        to_dict(settings),
        developer=dict(
            tie_reverse=tie_reverse, tie_keep=list(tie_keep), tie_census=None if tie_census is None else str(tie_census)
        ),
        records_reused=list(_REUSED.get(str(prepared.paths.checkpoints), ())),
    )
    # Worker-pool graphs compile missing kernels beside unrelated work. Each scientific root waits for its own
    # numerical modules before it can expand into workers; init's simulation and in-process graphs warm eagerly.
    defer = command != "init" and bool(tasks) and not in_process
    with (
        run_log(log),
        record_run(
            prepared.paths.output,
            command,
            log,
            config=config_record,
            checkpoints=prepared.paths.checkpoints,
            source_descriptor=None if prepared.manifest is None else prepared.manifest.get("source"),
        ) as recorder,
        kernel_run(store=_kernel_store(prepared), defer=defer) if warm else nullcontext() as kernels,
    ):
        if command == "init":
            _initialise(prepared, tie_reverse=tie_reverse, tie_keep=tie_keep)
            return RunResult("complete", "init", settings.input.contigs)
        assert resolved is not None
        _analysis_selection(prepared, resolved.analysis)
        calibration_round = command == "calibrate" and (contig is not None or calibration_stage is not None)
        if (command not in {"evidence", "reconstruct", "phase"} and not calibration_round
                and pedigree_stage in (None, "gather")):
            _output_selection(prepared.paths.output, settings)
        assert cut is not None
        if defer:
            tasks, scheduling = with_kernel_tasks(tasks, scheduling, kernels)
        pedigree_receipt = None

        def on_task(task, reply, finished=recorder.task_finished):
            nonlocal pedigree_receipt
            finished(task, reply)
            if task.key.stage == "relatedness" and task.key.round == "" and isinstance(reply.value, str):
                _report_rate(prepared)  # once per invocation that runs or reuses the relatedness gather
            # Once per invocation that publishes or reuses the pedigree product: the first pedigree task replying with
            # the product's receipt (the node itself replies with an expansion before the map scale and the product
            # exist).
            if task.key.stage == "pedigree" and pedigree_receipt is None and _pedigree_identity(reply.value):
                pedigree_receipt = reply.value

        values = (
            {}
            if not tasks
            else run_graph(
                tasks,
                cores=prepared.cores,
                in_process=in_process,
                initial_results=completed,
                **scheduling,
                on_task=on_task,
                contig_lanes=None if settings.execution.contig_lanes == "auto" else int(settings.execution.contig_lanes),
                preload=preload,
            )
        )
        if pedigree_receipt is not None:
            _report_material(prepared, pedigree_receipt)
        if defer:
            from ..engine.kernels import record_compiled

            assert kernels is not None  # a deferring graph is a warm one
            record_compiled(kernels, values)
        _complete_workflow(prepared, cut, tasks, values, recorder)
        # The command read or wrote the records of its stages and of everything upstream of them consistently with
        # the installed code: remember these sources for them (the reused stages keep theirs). A report only reads:
        # it writes nothing into the checkpoint folder, which may be archived (interface.reuse.READ_ONLY).
        from . import reuse

        if command not in reuse.READ_ONLY:
            modelled = {node.key for node in graph.nodes}
            reuse.record(
                prepared.paths.checkpoints,
                {key.stage for key in graph.closure(tuple(key for key in cut.nodes if key in modelled))},
                _REUSED.get(str(prepared.paths.checkpoints), ()),
            )
        if cut.clean_stop:
            recorder.clean_stop()
    cut_scopes = {key.scope for key in cut.nodes}
    selected = tuple(c for c in settings.input.contigs if c in cut_scopes)
    stopped_after = (
        ("painting" if settings.execution.max_contigs else settings.run.stop_after or None)
        if cut.clean_stop
        else None
    )
    return RunResult(
        "stopped" if cut.clean_stop else "complete",
        stopped_after,
        selected,
    )


def _frozen_recombination_rows(
    store: CheckpointStore, contigs: Sequence[str]
) -> tuple[tuple[str, int, int, str], ...] | None:
    """Read frozen order_breakpoints rows from a recorded configuration/recombination binding, if present."""
    from ..contracts.roles import require_schema
    from ..store.protocol import publication_metadata

    for contig in contigs:
        file = store.contig(contig)
        if file.has("configuration/recombination"):
            metadata = publication_metadata(file, "configuration/recombination", ("schema", "parameters"))
            if metadata is not None:
                require_schema(metadata.fields, 1)
                rows = metadata.fields["parameters"].get("order_breakpoints", ())
                return tuple((str(c), int(s), int(e), str(r)) for c, s, e, r in rows)
    return None


def _recorded_config_path(directory: Path, active: tuple[str, ...] | None) -> Path:
    """Locate the recorded config.toml for the active analysis, falling back to the base run snapshot."""
    base = directory / "config.toml"
    if not active or not base.is_file():
        return base
    import tomllib

    from ..core.digest import json_digest

    try:
        raw = tomllib.loads(base.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return base
    contigs = tuple(raw.get("input", {}).get("contigs", ()))
    if not contigs:
        return base
    excluded = set(active)
    included = tuple(c for c in contigs if c not in excluded)
    if not included or len(included) == len(contigs):
        return base
    scoped = directory / "analyses" / json_digest(dict(included_contigs=included)) / "config.toml"
    return scoped if scoped.is_file() else base


def _recorded_run(
    settings: Settings, directory: str | Path, *, recombination: bool = False
) -> tuple[PreparedRun, ResolvedConfiguration]:
    """Check settings against an initialized run without reopening its observation source."""
    from ..contracts.contigs import AnalysisContigs
    from ..contracts.genetic_map import GeneticMapSet
    from ..engine.runtime import configure_worker
    from ..stages.analysis import location
    from ..stages.configure import configure, genetic_maps, resolve
    from ..store.store import CheckpointStore

    cores = resolve_cores(settings)
    configure_worker(cores)
    paths = RunPaths.from_directory(directory)
    settings = replace(settings, run=replace(settings.run, output=paths.output, checkpoints=paths.checkpoints))
    checked_reuse = _apply_record_reuse(paths, settings, "recombination" if recombination else "read")
    store = _existing_store(paths)
    manifest = None if store is None else store.manifest("run")
    if manifest is None or store is None:
        raise SettingsError(f"{paths.output}: run has not been initialized; use haplotypes init")
    analysis = AnalysisContigs(tuple(settings.input.contigs), tuple(settings.run.exclude_contigs))
    if recombination:
        if (
            settings.recombination.order_breakpoints is not None
            and not settings.recombination.order_breakpoints.is_file()
        ):
            raise SettingsError(
                f"{settings.recombination.order_breakpoints}: No such file or directory"
            )
        parameters = configure(settings, frozen_manifest=manifest)
        maps = genetic_maps(settings)
        resolved = resolve(
            settings,
            sample_ids=manifest["sample_ids"],
            maps=maps,
            bound_seeds=manifest["realised_seeds"],
            analysis=analysis,
            frozen_manifest=manifest,
        )
    else:
        scoped_store = CheckpointStore(location(store.root, analysis)) if analysis.excluded else store
        frozen_recomb = (
            _frozen_recombination_rows(scoped_store, analysis.included)
            if settings.recombination.order_breakpoints is not None
            and not settings.recombination.order_breakpoints.is_file()
            else None
        )
        parameters = configure(settings, frozen_manifest=manifest, frozen_recombination=frozen_recomb)
        maps_missing = settings.genetic_map.file is not None and not settings.genetic_map.file.is_file()
        maps = GeneticMapSet({}, settings.genetic_map.rate_cm_per_mb) if maps_missing else genetic_maps(settings)
        resolved = resolve(
            settings,
            sample_ids=manifest["sample_ids"],
            maps=None if maps_missing else maps,
            bound_seeds=manifest["realised_seeds"],
            analysis=analysis,
            frozen_manifest=manifest,
            frozen_recombination=frozen_recomb,
        )
    from ..core.digest import jsonable
    from ..store.protocol import NumericalPolicy

    candidate = dict(manifest, **resolved.manifest(), numerical_policy=jsonable(NumericalPolicy.current()))
    _match_bound_configuration(
        candidate, manifest, store.with_threads(cores), resolved, allow_new_recombination=recombination
    )
    return PreparedRun(
        settings, paths, cores, None, parameters, maps, manifest, resolved.analysis, checked_reuse=checked_reuse
    ), resolved


def _load_recorded_settings(
    directory: Path,
    cores: int | None = None,
    *,
    options: Mapping[str, Mapping[str, Any]] | None = None,
    overrides: Sequence[str] = (),
) -> Settings:
    """Load recorded settings with transient execution fields reset, then configure the numerical runtime once."""
    from ..engine.runtime import configure_worker
    from .settings.load import load_settings

    directory = Path(directory).expanduser().resolve()
    requested: dict[str, dict[str, Any]] = {
        "run": {"stop_after": ""},
        "execution": {
            "cores": "auto",
            "scratch": "",
            "memory_limit": "auto",
            "max_contigs": 0,
            "serial": False,
            "contig_lanes": "auto",
            "reuse_records": [],
        },
    }
    active = active_exclusions(directory)
    if active is not None:
        requested["run"]["exclude_contigs"] = list(active)
    for name, values in (options or {}).items():
        requested.setdefault(name, {}).update(values)
    if cores is not None:
        requested.setdefault("execution", {})["cores"] = cores
    config_path = _recorded_config_path(directory, active)
    if not config_path.is_file():
        # Check release/layout provenance before failing with missing config.toml (e.g. older release export dir).
        target_cores = (
            1
            if cores is None
            else resolve_cores(replace(Settings(), execution=replace(Settings().execution, cores=cores)))
        )
        configure_worker(target_cores)
        paths = RunPaths.from_directory(directory)
        _existing_store(paths)
    try:
        settings = load_settings(config_path, options=requested, overrides=overrides, check_files=False)
    except SettingsError:
        # An older release's config.toml may fail current schema parsing; surface its release mismatch first.
        configure_worker(1)
        paths = RunPaths.from_directory(directory)
        _existing_store(paths)
        raise
    configure_worker(resolve_cores(settings))
    paths = RunPaths.from_directory(directory)
    _existing_store(paths)
    return settings


@contextmanager
def _command_record(prepared: PreparedRun, command: str):
    """Record standalone command failures, resource usage and actual worker timings."""
    from ..engine.records import record_run, run_log
    from ..engine.runtime import kernel_run
    from .settings.schema import to_dict

    prepared.paths.logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%f")
    log = prepared.paths.logs / f"{command}_{stamp}_{os.getpid()}.log"
    with (
        run_log(log),
        record_run(
            prepared.paths.output,
            command,
            log,
            config=to_dict(prepared.settings),
            checkpoints=prepared.paths.checkpoints,
            source_descriptor=None if prepared.manifest is None else prepared.manifest.get("source"),
        ) as recorder,
        kernel_run(store=_kernel_store(prepared)),
    ):
        yield recorder


def _evaluation_tasks(tasks: Any, reader: Any, *, cores: int, recorder: Any) -> list[Any]:
    """Schedule one independent chromosome evaluation per engine task in manifest order."""
    from ..engine.graph import ResourceRequest, Task, TaskKey, run_graph
    from ..evaluation.tasks import evaluate_task

    declarations = tuple(
        Task(
            TaskKey("evaluation", "contig", task.contig),
            evaluate_task,
            args=(task, reader),
            resources=ResourceRequest(
                working_set_bytes=task.working_set_bytes(
                    reader.record_bytes(task.contig, "truth"),
                    # product_names() includes the automatic family_phase/recombination reads of "available"/"all".
                    [reader.record_bytes(task.contig, stage) for stage in task.product_names()],
                )
            ),
        )
        for task in tasks
    )
    result = run_graph(
        declarations,
        cores=cores,
        in_process=False,
        on_task=recorder.task_finished,
        preload=("haplotype_reconstruction.evaluation.tasks",),
    )
    return [result[task.key] for task in declarations]


def observations_command(args: argparse.Namespace) -> int:
    """Load resolved settings and dispatch the observation-package producer."""
    from .observations import write_observations
    from .settings.load import load_settings

    options = {} if args.cores is None else {"execution": {"cores": args.cores}}
    settings = load_settings(args.config, preset=args.preset, options=options, overrides=args.overrides)
    target = write_observations(settings, args.output)
    print(f"Observations written to {target}", flush=True)
    return 0


def evaluate_command(args: argparse.Namespace) -> int:
    """Validate every requested product before runtime writes, then schedule evaluation."""
    if getattr(args, "truth", None) is not None:
        from ..engine.runtime import configure_worker
        from .observations import evaluate_with_truth
        from .settings.schema import ExecutionSection

        cores = resolve_cores(
            replace(
                Settings(),
                execution=replace(ExecutionSection(), cores="auto" if args.cores is None else args.cores),
            )
        )
        configure_worker(cores)
        evaluate_with_truth(
            args.run_directory,
            args.truth,
            output=args.output,
            stages=tuple(args.stages),
            contigs=args.contigs,
            cores=cores,
        )
        print("Evaluation with bound truth completed", flush=True)
        return 0
    if getattr(args, "output", None) is not None:
        raise SettingsError("evaluate --output requires --truth")
    settings = _load_recorded_settings(args.run_directory, args.cores)
    from ..store.identity import fix_installed_sources

    # Fix installed source snapshots before deriving stage identities in _recorded_run and plan_evaluation.
    fix_installed_sources()
    prepared, _ = _recorded_run(settings, args.run_directory)
    from ..evaluation.evaluate import collect, plan_evaluation, write_evaluation
    from ..results.reader import Results

    reader = Results(prepared.paths.output, checkpoints=prepared.paths.checkpoints)
    report, tasks = plan_evaluation(reader, stages=tuple(args.stages), contigs=args.contigs)
    _start_runtime(prepared, preload=("haplotype_reconstruction.evaluation.tasks",))
    with _command_record(prepared, "evaluate") as recorder:
        evaluated = _evaluation_tasks(tasks, reader, cores=prepared.cores, recorder=recorder)
        components, matches = collect(report, [result.parts() for result in evaluated])
        from ..stages.analysis import output_directory

        if reader.analysis.excluded:
            report["analysis"] = reader.analysis.document()
        target = output_directory(prepared.paths.output, reader.analysis) / "evaluation"
        write_evaluation(target, report, components, matches)
        print(f"Evaluation written to {target}", flush=True)
    return 0


def export_command(args: argparse.Namespace) -> int:
    """Format selected published releases into a new destination, publishing its manifest last."""
    from concurrent.futures import ThreadPoolExecutor

    settings = _load_recorded_settings(args.run_directory, args.cores)
    from ..store.identity import fix_installed_sources

    # Fix installed source snapshots before deriving stage identities concurrently across contigs.
    fix_installed_sources()
    from ..stages.export.tasks import map_writers

    prepared, _ = _recorded_run(settings, args.run_directory)
    from ..core.files import is_placement_lock
    from ..engine.graph import run_graph
    from ..outputs.export.records import ExportConfig
    from ..outputs.export.run import write_founder_identity, write_manifest
    from ..outputs.export.task import make_task
    from ..outputs.export.vcf import suffix
    from ..results.reader import Results

    reader = Results(prepared.paths.output, checkpoints=prepared.paths.checkpoints)
    contigs = reader.contigs if args.contigs is None else tuple(args.contigs)
    if not contigs or len(set(contigs)) != len(contigs) or set(contigs) - set(reader.contigs):
        raise SettingsError("export contigs must be unique names in the initialized run")
    destination = args.destination.expanduser().resolve()
    # Empty placement locks left by an earlier failed export into this destination are not contents.
    if destination.exists() and (
        not destination.is_dir()
        or any(not is_placement_lock(entry, (suffix("vcf"), suffix("bcf"))) for entry in destination.iterdir())
    ):
        raise SettingsError("export destination must be new or empty")
    config = ExportConfig(
        full_length=args.full_length, file_format=args.format, products=tuple(dict.fromkeys(args.products))
    )

    def _parallel_map(fn, items):
        items = list(items)
        if len(items) <= 1 or prepared.cores <= 1:
            return [fn(item) for item in items]
        with ThreadPoolExecutor(max_workers=min(prepared.cores, len(items))) as pool:
            return list(pool.map(fn, items))

    # Derive per-contig export identities concurrently across workers (each contig reads its own container).
    identities = _parallel_map(lambda c: export_records.expected(reader, c, config), contigs)
    tasks = [
        make_task(
            reader,
            destination,
            contig,
            config,
            identity,
            max_cores=prepared.cores,
            map_work=map_writers,
        )
        for contig, identity in zip(contigs, identities, strict=True)
    ]
    _start_runtime(prepared, preload=("haplotype_reconstruction.outputs.export.task",))
    with _command_record(prepared, "export") as recorder:
        destination.mkdir(parents=True, exist_ok=True)
        completed = run_graph(
            tasks,
            cores=prepared.cores,
            in_process=False,
            on_task=recorder.task_finished,
            preload=("haplotype_reconstruction.outputs.export.task",),
        )
        entries = [dict(completed[task.key].entry) for task in tasks]
        write_founder_identity(destination, reader, contigs, config.products, map_work=_parallel_map)
        write_manifest(
            destination,
            prepared.paths.checkpoints,
            synthetic=reader.synthetic,
            reference=None if reader.synthetic else str(settings.input.vcf),
            contigs=entries,
            analysis=reader.analysis.document() if reader.analysis.excluded else None,
            settings=config,
        )
        print(f"Export: {len(entries)} chromosomes written to {destination}", flush=True)
    return 0


def _check_recombination_bindings(
    store: CheckpointStore, resolved: ResolvedConfiguration, *, contigs: Sequence[str] | None = None
) -> None:
    """Check downstream bindings for ``contigs`` (default: all included) before writing recombination outputs."""
    from ..contracts.roles import require_schema
    from ..core.errors import InvariantError
    from ..stages.analysis import location
    from ..stages.inputs.protocol import check_receipt
    from ..stages.recombination import records
    from ..store.protocol import read_items
    from ..store.store import CheckpointStore

    # Use a single codec thread per concurrent contig. These checks precede engine startup.
    from ..store.codec import cpu_threads

    cores = cpu_threads(store.nthreads)
    store = CheckpointStore(location(store.root, resolved.analysis))
    candidate = dict(cast(dict[str, Any], store.manifest("run")), **resolved.manifest())

    def check(contig: str) -> None:
        file = store.contig(contig)
        request = records.result_reader(
            store, candidate, product="recombination", contig=contig, parameters=resolved.parameters.recombination
        )
        if request is None:
            if file.has("identity/recombination") or file.has("recombination"):
                raise InvariantError(f"{contig}: recombination adapter omitted an existing binding")
            return
        if file.has("identity/recombination"):
            binding = read_items(file, "identity/recombination", request.identity, ("schema", "derivation"))
            assert binding is not None
            require_schema(binding.payload, 1)
            if binding.payload["derivation"] != request.identity:
                raise InvariantError(f"{contig}: recombination binding payload differs from its derivation")
        check_receipt(file, request)

    # each contig derives its upstream chain (recombination, phase, painting, assembly, selection,
    # discovery readers: envelope reads and decodes); contig after contig this took 20-30 s of a resumed run's start
    # and 165 s of an export of one contig. The checks are independent reads; the first error in contig order wins.
    _check_contigs(check, resolved.analysis.included if contigs is None else contigs, cores)


def _check_contigs(check, contigs, cores):
    """Ordered preflight reads, bounded even before the runtime installs its thread map."""
    from concurrent.futures import ThreadPoolExecutor

    if cores <= 1 or len(contigs) <= 1:
        for contig in contigs:
            check(contig)
        return
    with ThreadPoolExecutor(max_workers=min(cores, len(contigs))) as pool:
        for _ in pool.map(check, contigs):
            pass


def _threaded_each(function: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
    """core.concurrency.threaded_each: bounded threads for a coordinator's independent record reads."""
    from ..core.concurrency import threaded_each

    return threaded_each(function, items)


def rerun_recombination(settings: Settings, run_directory: str | Path) -> RunResult:
    """Alias the recombination graph cut; copied completed roots keep their bindings.

    Changed downstream parameters can run only against an independent upstream
    checkpoint root with no recombination binding or product. Settings and tables
    are rewritten only after every requested contig has completed successfully.
    """
    prepared, resolved = _recorded_run(settings, run_directory, recombination=True)
    from ..engine.graph import run_graph
    from ..engine.records import record_run, run_log
    from ..engine.runtime import kernel_run
    from ..stages.analysis import output_directory
    from ..stages.graph import Node, bind_tasks, build_graph, preload_modules, task_preloads, workflow_cut
    from ..store.store import CheckpointStore
    from .settings.load import write_settings
    from .settings.schema import to_dict

    store = CheckpointStore(prepared.paths.checkpoints, nthreads=prepared.cores)
    assert prepared.manifest is not None
    _check_recombination_bindings(store, resolved)
    outputs = _output_actions(prepared, resolved, nodes_only=True)
    graph = build_graph(
        resolved.contigs,
        output_nodes=tuple(
            item if isinstance(item, Node) else Node(item.key, item.depends_on) for item in outputs.values()
        ),
        analysis=resolved.analysis,
        adopt_rate=resolved.parameters.relatedness.infers_rate,
    )
    cut = _attach_reports(graph, workflow_cut(graph, "recombination"))
    completed = _prerequisites(prepared, resolved, cut)
    selected_outputs = frozenset(
        k for k in cut.nodes if k in outputs and isinstance(outputs[k], Node) and k.stage != "release"
    )
    if selected_outputs:
        outputs = _output_actions(prepared, resolved, selected=selected_outputs)
    bound = bind_tasks(graph, cut, _model_actions(prepared, resolved, cut, outputs=outputs), completed=completed)
    tasks = bind_report_tasks(bound)
    preload = tuple(dict.fromkeys((*task_preloads(bound), *preload_modules(tasks))))
    _persist_reuse(prepared, "recombination")
    _start_runtime(prepared, preload=preload)
    prepared.paths.logs.mkdir(parents=True, exist_ok=True)
    log = prepared.paths.logs / f"recombination_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S_%f')}_{os.getpid()}.log"
    with (
        run_log(log),
        record_run(
            prepared.paths.output,
            "recombination",
            log,
            config=dict(
                to_dict(prepared.settings),
                records_reused=list(_REUSED.get(str(prepared.paths.checkpoints), ())),
            ),
            checkpoints=prepared.paths.checkpoints,
            source_descriptor=None if prepared.manifest is None else prepared.manifest.get("source"),
        ) as recorder,
        kernel_run(store=_kernel_store(prepared)),
    ):
        _analysis_selection(prepared, resolved.analysis)
        values = run_graph(
            tasks,
            cores=prepared.cores,
            in_process=False,
            initial_results=completed,
            preload=preload,
            on_task=recorder.task_finished,
        )
        _complete_workflow(prepared, cut, tasks, values, recorder)
        from . import reuse

        modelled = {node.key for node in graph.nodes}
        reuse.record(
            prepared.paths.checkpoints,
            {key.stage for key in graph.closure(tuple(key for key in cut.nodes if key in modelled))},
            _REUSED.get(str(prepared.paths.checkpoints), ()),
        )
        from .settings.load import load_settings

        saved = load_settings(prepared.paths.output / "config.toml", check_files=False)
        # Preserve saved run paths (output, checkpoints) and execution limits (never pin resolved absolute
        # checkpoints or save invocation --cores / transient flags). Under an active exclusion, write a
        # per-analysis config snapshot with that analysis's exclude_contigs so both OUTPUT/config.toml
        # and OUTPUT/analyses/<digest>/config.toml stay valid and portable.
        recorded = replace(
            prepared.settings,
            run=replace(saved.run, exclude_contigs=resolved.analysis.excluded, stop_after=""),
            execution=_strip_transient_execution(saved.execution),
        )
        target_config = (
            output_directory(prepared.paths.output, resolved.analysis) / "config.toml"
            if resolved.analysis.excluded
            else prepared.paths.output / "config.toml"
        )
        write_settings(recorded, target_config)
    return RunResult("complete", None, resolved.analysis.included)


def _scratch_base(prepared: PreparedRun) -> Path:
    """Resolve the invocation's explicit scratch choice or checkpoint-adjacent default."""
    return prepared.settings.execution.scratch or default_scratch(prepared.paths.checkpoints)


def _kernel_store(prepared: PreparedRun) -> Path:
    """Keep kernel warm-up's disposable persistent cache on the invocation's selected scratch filesystem."""
    return _scratch_base(prepared) / "kernel_store"


def _start_runtime(prepared: PreparedRun, *, preload: tuple[str, ...] = ()) -> None:
    """Enter the engine with declared task roots and a code-keyed optional scratch namespace."""
    from ..engine.runtime import start_run

    # evidence forwards the registered declarations after importing these roots. Keep
    # the caller roots narrow to the active task closure instead of pulling interface.run.
    roots = tuple(dict.fromkeys(preload))
    cache = None
    if prepared.settings.execution.scratch is not None:
        from ..engine.kernels import cache_directory, package_cache_key

        cache = cache_directory(package_cache_key(), base=prepared.settings.execution.scratch / "kernels")
    reused = _REUSED.get(str(prepared.paths.checkpoints), ())
    start_run(
        prepared.cores,
        preload=roots,
        profile=prepared.settings.execution.profile,
        progress_seconds=60.0 * prepared.settings.execution.progress_minutes,
        memory_limit=memory_limit(prepared.settings),
        memory_diagnostics=prepared.paths.logs,
        cache_directory=cache,
        # every worker derives record identities too: it pins the same stages as this process
        worker_hooks=(
            (("haplotype_reconstruction.interface.reuse:worker_install", (str(prepared.paths.checkpoints), reused)),)
            if reused
            else ()
        ),
    )
