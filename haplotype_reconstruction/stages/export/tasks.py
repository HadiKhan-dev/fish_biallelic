"""Orchestrate export placement and the ordered manifest after checked releases."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ...core.errors import SettingsError
from ...engine.cpu import TASK_THREADS
from ...results.reader import Results
from ...store.store import CheckpointStore
from ..context import StageRun
from ..framework import Expansion, Task, TaskKey, RecordKey, ResourceRequest, ResultRef
from ..inputs.protocol import _location_cache_key, _record_token_key
from . import records

MANIFEST_FILE = "manifest.json"
_REPLACING = "replacing:"  # identity prefix of a receipt whose files are being replaced
_OPEN_RUN_CACHE_MAX = 16
_OPEN_RUN_CACHE: OrderedDict[tuple[Any, ...], tuple[Results, CheckpointStore]] = OrderedDict()
_OPEN_RUN_LOCK = threading.Lock()


def _open_run(output, root):
    """Read immutable source products and publish outputs through a separate store capability."""
    store = CheckpointStore(root, nthreads=TASK_THREADS)
    token_key = _record_token_key(store.run, "manifest/run")
    cache_key: tuple[Any, ...] | None = None
    if token_key is not None:
        try:
            cache_key = (
                os.path.realpath(os.fspath(output)),
                *token_key,
                _location_cache_key(store.location),
                TASK_THREADS,
            )
        except (OSError, TypeError):
            cache_key = None
    if cache_key is not None:
        with _OPEN_RUN_LOCK:
            hit = _OPEN_RUN_CACHE.get(cache_key)
            if hit is not None:
                _OPEN_RUN_CACHE.move_to_end(cache_key)
                return hit
    pair = (Results(output, checkpoints=root, nthreads=TASK_THREADS, exclude_contigs=()), store)
    if cache_key is not None and _record_token_key(store.run, "manifest/run") == token_key:
        with _OPEN_RUN_LOCK:
            _OPEN_RUN_CACHE[cache_key] = pair
            _OPEN_RUN_CACHE.move_to_end(cache_key)
            if len(_OPEN_RUN_CACHE) > _OPEN_RUN_CACHE_MAX:
                _OPEN_RUN_CACHE.popitem(last=False)
    return pair


def map_writers(function, items):
    """Map in input order, giving each output writer a live CPU share for compression and indexing."""
    from ...engine.cpu import current_budget

    items = list(items)
    results: list[Any] = [None] * len(items)
    calls = [lambda share, item=item: function(item) for item in items]
    for index, value in current_budget().concurrent(calls, label="output writers"):
        results[index] = value
    return results


def _previous(file):
    from ...contracts.roles import require_schema
    from ...outputs.export.records import SCHEMA, ExportRecord
    from ...store.protocol import read_output

    saved = read_output(file, records.KEY, identity=lambda payload: payload["identity"])
    if saved is None:
        return None
    require_schema(saved.payload, SCHEMA)
    return ExportRecord(**saved.payload)


def run(root: str, output: str, contig: str, full_length: bool, checked=None) -> str:
    """Render checked release products and publish the output selection after its files."""
    from ...core.files import placement_lock
    from ...outputs.export.records import ExportConfig

    reader, store = _open_run(output, root)
    config = ExportConfig(full_length=full_length)
    identity = records.expected(reader, contig, config, checked=checked)
    file = store.contig(contig)
    destination = Path(output) / "export"
    # The receipt describes the complete set of files. Serialize conflicting options
    # from the refreshed receipt through publication, keeping different contigs parallel.
    with placement_lock(Path(file.path + ".export")):
        file._refresh_reads()
        return _publish_contig(reader, file, destination, contig, config, identity)


def _publish_contig(reader, file, destination, contig, config, identity):
    from ...outputs.export.records import complete
    from ...outputs.export.task import write
    from ...store.protocol import publish_output

    previous = _previous(file)
    if complete(previous, identity, destination):
        return identity
    if previous is not None:
        # Withhold the old receipt during replacement (including missing-file re-renders) while
        # keeping its list for stale-file retirement.
        replacing = f"{_REPLACING}{identity}"
        publish_output(
            file, records.KEY, replacing,
            dict(schema=previous.schema, identity=replacing, entry=dict(previous.entry)), supersede=True,
        )
    _withdraw_manifest(destination)
    record = write(reader, destination, contig, config, identity, previous, map_work=map_writers)
    publish_output(
        file,
        records.KEY,
        record.identity,
        dict(schema=record.schema, identity=record.identity, entry=dict(record.entry)),
        supersede=True,
    )
    return identity


def _withdraw_manifest(destination: Path) -> None:
    """Remove the run's manifest before a file it lists changes; the gather writes it again once every contig is
    current. The contig's receipt is withdrawn first and the gather rechecks receipts under the same lock, so an
    interrupted or concurrent export leaves no manifest rather than one that describes a mixture of exports."""
    from ...core.files import placement_lock

    manifest = destination / MANIFEST_FILE
    destination.mkdir(parents=True, exist_ok=True)
    with placement_lock(manifest):
        manifest.unlink(missing_ok=True)


def _resume_or_render(key, root, output, full_length, checked, cores):
    """Check an existing export with one CPU and admit a writer team on a miss."""
    from ...outputs.export.records import ExportConfig, complete

    reader, store = _open_run(output, root)
    identity = records.expected(reader, key.scope, ExportConfig(full_length=full_length), checked=checked)
    if complete(_previous(store.contig(key.scope)), identity, Path(output) / "export"):
        return identity
    return Expansion((), Task(key, run, (root, output, key.scope, full_length, checked),
                              resources=ResourceRequest(1, cores)))


def manifest_part(
    root: str,
    output: str,
    contig: str,
    full_length: bool,
    identity=None,
    release_identity=None,
    *,
    reader: Results | None = None,
    store: CheckpointStore | None = None,
    checked: Mapping[str, Any] | None = None,
    include_identity: bool = False,
):
    """Check one published export and collect just its released identity flags."""
    from ...contracts.assembly import FounderIdentityFlag
    from ...contracts.payload import from_payload
    from ...contracts.roles import require_schema
    from ...outputs.export.records import ExportConfig
    from ...store.protocol import read_items

    if reader is None or store is None:
        reader, store = _open_run(output, root)
    file = store.contig(contig)
    record = _previous(file)
    if record is None:
        raise SettingsError(f"{contig}: export record is missing")
    if identity is None:
        identity = records.expected(reader, contig, ExportConfig(full_length=full_length), checked=checked)
    if record.identity != identity:
        raise SettingsError(f"{contig}: export differs from current published products or options")
    if release_identity is None:
        release_identity = reader.product_identity("release", contig)
    release = None if release_identity is None else read_items(file, "release", release_identity, ("schema", "identity_flags"))
    if release is None:
        raise SettingsError(f"{contig}: released founder identity flags are missing")
    require_schema(release.payload, 1)
    flags = tuple(from_payload(FounderIdentityFlag, flag) for flag in release.payload.get("identity_flags", ()))
    if include_identity:
        return dict(record.entry), (contig, "founder_refit", flags), identity
    return dict(record.entry), (contig, "founder_refit", flags)


def write_manifest(root: str, output: str, contigs: tuple[str, ...], full_length: bool, parts=None) -> list[Path]:
    """Publish the manifest after ordered, independently checked chromosome parts.

    The receipts are read again under the manifest's lock: a contig that another invocation began to replace after its
    part was checked fails here instead of being certified."""
    from ...core.files import placement_lock
    from ...outputs.export.records import ExportConfig
    from ...outputs.export.run import write_founder_identity, write_manifest as publish_manifest

    reader, store = _open_run(output, root)
    config = ExportConfig(full_length=full_length)
    if parts is None:
        shared_checked: dict[str, Any] | None = None
        if contigs and "samples" in config.products:
            shared_checked = {"contamination": reader.product_identity("contamination")}
        parts = tuple(
            manifest_part(
                root, output, contig, full_length, reader=reader, store=store, checked=shared_checked,
                include_identity=True,
            )
            for contig in contigs
        )
    # An empty analysed-contig selection publishes an empty manifest. Accept both 3-tuple parts carrying
    # expected receipt identity and legacy 2-tuple (entry, flags) parts from direct callers.
    entries_list: list[Any] = []
    flags_list: list[Any] = []
    identities_list: list[str | None] = []
    for part in parts:
        if len(part) == 3:
            entry, flag, expected_identity = part
        else:
            entry, flag = part
            expected_identity = None
        entries_list.append(entry)
        flags_list.append(flag)
        identities_list.append(expected_identity)
    entries = tuple(entries_list)
    flags = tuple(flags_list)
    destination = Path(output) / "export"
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / MANIFEST_FILE
    with placement_lock(manifest_path):
        for contig, entry, expected_identity in zip(contigs, entries, identities_list, strict=True):
            file = store.contig(contig)
            file._refresh_reads()
            current = _previous(file)
            if (
                current is None
                or current.identity.startswith(_REPLACING)
                or dict(current.entry) != dict(entry)
                or (expected_identity is not None and current.identity != expected_identity)
            ):
                raise SettingsError(f"{contig}: export changed while its manifest was being written; run again")
        flags_path = write_founder_identity(destination, reader, contigs, config.products, collected=flags)
        publish_manifest(
            destination,
            Path(root),
            synthetic=reader.synthetic,
            reference=reader.manifest["source"].get("reference_vcf"),
            contigs=list(entries),
            settings=config,
            analysis=reader.analysis.document() if reader.analysis.excluded else None,
        )
    return [manifest_path] if flags_path is None else [flags_path, manifest_path]


# Cap per-contig export writers to 4 threads (founders VCF, samples VCF, tracks run concurrently; A35-06).
_EXPORT_MAX_CORES = 4


def task(key, context: StageRun, *, full_length=False) -> Task:
    """Declare export after sites, release, phase and run contamination, with a right-sized writer team."""
    dependencies = (
        *(TaskKey(stage, "contig", key.scope) for stage in ("sites", "release", "phase")),
        TaskKey("contamination", "run", "run"),
    )
    checked = {dependency.stage: ResultRef(dependency) for dependency in dependencies}
    existing = CheckpointStore(context.root).contig(key.scope).has(records.KEY)
    export_cores = min(context.cores, _EXPORT_MAX_CORES)
    function = _resume_or_render if existing else run
    args = (context.root, context.output, key.scope, full_length, checked)
    if existing:
        args = (key, context.root, context.output, full_length, checked, export_cores)
    return Task(
        key,
        function,
        args,
        depends_on=dependencies,
        outputs=(RecordKey(key.scope, records.KEY),),
        resources=ResourceRequest(1, 1 if existing else export_cores),
    )


def manifest_tasks(context: StageRun, *, full_length=False, contigs=None):
    """Gather independent export checks in analysed chromosome order."""
    contigs = context.resolved.analysis.included if contigs is None else tuple(contigs)
    parts = tuple(Task(TaskKey("report", "contig", c, "export_manifest"), manifest_part,
                       (context.root, context.output, c, full_length, ResultRef(TaskKey("export", "contig", c)),
                        ResultRef(TaskKey("release", "contig", c))),
                       kwargs={"include_identity": True},
                       depends_on=(TaskKey("export", "contig", c), TaskKey("release", "contig", c)))
                  for c in contigs)
    gather = Task(TaskKey("report", "run", "run", "export_manifest"), write_manifest,
                  (context.root, context.output, contigs, full_length,
                   tuple(ResultRef(task.key) for task in parts)), depends_on=tuple(task.key for task in parts))
    return (*parts, gather)
