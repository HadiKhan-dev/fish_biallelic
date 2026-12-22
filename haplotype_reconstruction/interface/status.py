"""Report run progress by checking record headers without decoding scientific arrays.

Owns status formatting and run-record inspection (ENG-30). Completion certificates
are checked against committed container headers; workflow markers alone never
certify completion. Stage progress adapters supply index-only summaries.
"""

from __future__ import annotations

import copy
import json
import os
import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..core.errors import InputError, SettingsError
from ..engine.records import task_summaries
from ..results.paths import RunPaths
from ..results.reader import Results
from ..stages.analysis import output_directory
from ..stages.catalog import STAGES
from ..store.status_index import completed_stages
from .copy_run import receipt

__all__ = ["run_status", "format_status"]

_CONTIG_STAGES = tuple(name for name, stage in STAGES.items() if stage.status)


def _natural_key(name: str) -> list[Any]:
    return [int(part) if index % 2 else part for index, part in enumerate(re.split(r"(\d+)", name))]


_RECORD_CACHE: dict[str, tuple[int, int, int, dict[str, Any]]] = {}
_RECORD_CACHE_MAX = 8192


def _copy_record_row(row: dict[str, Any]) -> dict[str, Any]:
    copied = dict(row)
    copied["memory"] = copy.deepcopy(row["memory"])
    copied["task_summaries"] = {k: dict(v) for k, v in row["task_summaries"].items()}
    copied["task_wall_seconds"] = dict(row["task_wall_seconds"])
    copied["active_stages"] = list(row["active_stages"])
    copied["exclusive_stage_seconds"] = dict(row["exclusive_stage_seconds"])
    return copied


def _records(directory: Path) -> list[dict[str, Any]]:
    records_dir = directory / "run_records"
    try:
        with os.scandir(records_dir) as it:
            entries = [entry for entry in it if entry.name.endswith(".json")]
    except FileNotFoundError:
        return []
    entries.sort(key=lambda entry: entry.name)
    rows: list[dict[str, Any]] = []
    cache = _RECORD_CACHE
    for entry in entries:
        path_str = entry.path
        st = entry.stat()
        stamp = (st.st_size, st.st_mtime_ns, st.st_ino)
        cached = cache.get(path_str)
        if cached is not None and cached[:3] == stamp:
            rows.append(_copy_record_row(cached[3]))
            continue
        with open(path_str, "rb") as handle:
            data = json.loads(handle.read())
        stages = data.get("stages", [])
        summaries = task_summaries(data)
        memory = data.get("memory", {})
        row = dict(
            record=path_str,
            command=data.get("command"),
            state=data.get("state"),
            host=data.get("host"),
            pid=data.get("pid"),
            wall_seconds=data.get("wall_seconds"),
            memory=memory,
            peak_live_use_bytes=memory.get("peak_live_use_bytes"),
            task_count=data.get("task_count", 0),
            task_summaries=summaries,
            task_wall_seconds={name: item["wall_seconds"] for name, item in sorted(summaries.items())},
            updated_utc=data.get("updated_utc"),
            active_stages=data.get("active_stages", []),
            error=data.get("error"),
            exclusive_stage_seconds=_exclusive_stage_seconds(stages),
        )
        if len(cache) >= _RECORD_CACHE_MAX:
            cache.clear()
        cache[path_str] = (*stamp, row)
        rows.append(_copy_record_row(row))
    return rows




def _exclusive_stage_seconds(stages: Sequence[dict[str, Any]]) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(int)
    for row in stages:
        if "stage" in row:
            totals[row["stage"]] += row.get("exclusive_seconds", 0)
    return {name: totals[name] for name in sorted(totals)}


def _progress(stage: str, file: Any) -> Any:
    import importlib

    records = importlib.import_module("haplotype_reconstruction." + STAGES[stage].records)
    return records.progress(file)


def _configuration(directory: Path, manifest: dict[str, Any], store: Any, *, analysis: Any = None) -> None:
    """Compare a present recorded settings file without reopening observation payloads or moved external inputs."""
    path = directory / "config.toml"
    if analysis is not None and analysis.excluded:
        scoped_config = output_directory(directory, analysis) / "config.toml"
        if scoped_config.is_file():
            path = scoped_config
    if not path.is_file():
        return  # An interrupted init can publish its manifest before config.toml.
    from ..contracts.roles import require_schema
    from ..core.digest import canonical_json
    from ..stages.configure import resolve
    from ..store.protocol import publication_metadata
    from .run import _frozen_recombination_rows, _match_manifest
    from .settings.load import load_settings

    settings = load_settings(path, check_files=False)
    included = analysis.included if analysis is not None else tuple(manifest.get("contigs", ()))
    frozen_recomb = (
        _frozen_recombination_rows(store, included)
        if settings.recombination.order_breakpoints is not None
        and not settings.recombination.order_breakpoints.is_file()
        else None
    )
    resolved = resolve(
        settings,
        sample_ids=manifest["sample_ids"],
        bound_seeds=manifest["realised_seeds"],
        analysis=analysis,
        frozen_manifest=manifest,
        frozen_recombination=frozen_recomb,
    )
    candidate = resolved.manifest()
    _match_manifest(dict(manifest, **candidate), manifest, recombination=True)
    requested = canonical_json(candidate["parameters"]["recombination"])
    initial = canonical_json(manifest["parameters"]["recombination"])

    # The immutable configuration record is a small control binding, like the
    # run manifest. Status compares that choice without reconstructing products.
    # Results independently derives recombination's scientific identity before decoding it.
    for contig in resolved.analysis.included:
        file = store.contig(contig)
        if file.has("configuration/recombination"):
            metadata = publication_metadata(file, "configuration/recombination", ("schema", "parameters"))
            if metadata is None:
                raise SettingsError(f"{contig}: recombination parameter binding disappeared")
            require_schema(metadata.fields, 1)
            if canonical_json(metadata.fields["parameters"]) != requested:
                raise SettingsError(f"{contig}: recorded settings differ from the recombination parameter binding")
        elif requested != initial:
            raise SettingsError(f"{contig}: changed recombination settings have no stage parameter binding")


def _error_code(error: Exception) -> int:
    from ..store.container import CheckpointMismatch

    if isinstance(error, (CheckpointMismatch, SettingsError)):
        return 2
    return 3 if isinstance(error, InputError) else 1


def run_status(
    output: str | Path, *, checkpoints: str | Path | None = None, contigs: Sequence[str] | None = None
) -> dict[str, Any]:
    """Return layout, manifest, checked progress, invocation records and workflow marker paths.

    An unreadable or uninitialised run is represented in errors (CLI exit 1).
    No record, directory or marker is written. Partial runs retain available progress.
    """
    from ..contracts.roles import require_schema
    from ..store.store import CheckpointStore

    directory = Path(output).expanduser().resolve()
    report: dict[str, Any] = dict(
        output=str(directory), records=[], checkpoints=None, run=None, contigs={}, markers=[], errors=[], exit_code=0
    )
    try:
        paths = RunPaths.from_directory(directory)
        root = paths.checkpoints if checkpoints is None else Path(checkpoints).expanduser().resolve()
        report["checkpoints"] = str(root)
        report["copied_from"] = receipt(directory)
        report["records"] = _records(directory)
        if not directory.is_dir() or not root.is_dir():
            raise OSError(f"{directory}: no initialized run directory")
        store = CheckpointStore(root)
        from ..store.status_index import load_index

        try:
            load_index(store.run)
        except ValueError:
            pass  # Let check_layout() report a mismatched container header as unsupported_release.
        store.check_layout()
        for name in store.contig_names():
            try:
                load_index(store.contig(name))
            except ValueError:
                pass  # Retain healthy contigs; the per-contig loop reports mismatched headers cleanly.
        manifest = store.manifest("run")
        if manifest is None:
            raise OSError(f"{directory}: run has not been initialized; use haplotypes init")
        require_schema(manifest, 1)
        from . import reuse

        reuse.install(root, None, "status")  # the run folder's record-reuse state, if any: read it as the commands do
        reader = Results(directory, checkpoints=root)
        selection = reader.analysis
        if selection.excluded:
            store = CheckpointStore(reader.checkpoint_location)
        report["analysis"] = selection.document()
        report["analysis_output"] = str(output_directory(directory, selection))
        _configuration(directory, manifest, store, analysis=selection)
        report["run"] = dict(complete=completed_stages(store.run), contigs=manifest.get("contigs"), manifest=manifest)
        marker_root = root / "markers" / selection.namespace
        markers = list(marker_root.glob("*.done"))
        shared_init = root / "markers/init.done"
        if selection.excluded and shared_init.is_file():
            markers.append(shared_init)
        report["markers"] = [str(path.relative_to(root)) for path in sorted(markers)]
        ledger = reuse.state(root)
        # the explicit record-reuse override: which stages' records are accepted under remembered sources, and when
        report["records_reused"] = dict(stages=ledger["reused"], uses=len(ledger["history"]), last=ledger["history"][-1:])
        known = list(dict.fromkeys([*manifest.get("contigs", ()), *sorted(store.contig_names(), key=_natural_key)]))
        known_set = frozenset(known)
        if contigs is not None:
            unknown = [name for name in contigs if name not in known_set]
            if unknown:
                raise SettingsError(
                    f"unknown contigs: {', '.join(unknown)}; available contigs: {', '.join(known)}"
                )
            names = list(dict.fromkeys(contigs))
        else:
            names = known
        excluded_set = frozenset(selection.excluded)
        for name in names:
            file = store.contig(name)
            row: dict[str, Any] = dict(size_bytes=file.size(), stages={}, complete=[])
            if name in excluded_set:
                row["excluded_from_analysis"] = True
            try:
                row["complete"] = completed_stages(file)
                all_keys = file.keys()
                key_set = frozenset(all_keys)
                for stage in _CONTIG_STAGES:
                    prefix = STAGES[stage].prefix
                    slash = prefix + "/"
                    pos = bisect_left(all_keys, slash)
                    if (pos < len(all_keys) and all_keys[pos].startswith(slash)) or prefix in key_set:
                        row["stages"][stage] = _progress(stage, file)
            except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as error:
                report["errors"].append(f"{name}: {error}")
                report["exit_code"] = _error_code(error)
                row["error"] = str(error)
            report["contigs"][name] = row
    except (OSError, ValueError, RuntimeError) as error:
        report["errors"].append(str(error))
        report["exit_code"] = _error_code(error)
    return report


def _describe(stage: str, progress: Any) -> str:
    if progress is None:
        return "-"
    if isinstance(progress, dict):
        if progress.get("complete") is True or progress.get("done") is True or progress.get(stage) is True:
            return "done"
        parts = []
        for key, value in progress.items():
            if key in ("stage", "complete", "done", stage, "decoded_bytes") or value is None or value is False:
                continue
            if isinstance(value, (list, tuple)):
                if value and len(value) <= 12 and all(isinstance(item, (str, int)) for item in value):
                    parts.append(f"{key} {','.join(map(str, value))}")
            elif not isinstance(value, dict):
                parts.append(f"{key} {value}")
        return " ".join(parts) or "-"
    return str(progress)


def format_status(report: dict[str, Any]) -> str:
    """Render compact run status and record-checked completion."""
    lines = [f"Run records: {len(report['records'])} in {report['output']}/run_records"]
    for row in report["records"]:
        lines.append(
            f"  {Path(row['record']).stem}  {row['command']} {row['state']}  {row['host']} pid "
            f"{row['pid']}  wall {row['wall_seconds'] or 0:.0f} s  updated {row['updated_utc']}"
        )
        if row.get("peak_live_use_bytes") is not None:
            lines.append(f"    peak live memory: {row['peak_live_use_bytes'] / 2**30:.2f} GiB")
        if row.get("task_wall_seconds"):
            lines.append(
                "    task wall: "
                + ", ".join(f"{stage} {seconds:.2f} s" for stage, seconds in row["task_wall_seconds"].items())
            )
        if row["error"]:
            lines.append(f"    error: {row['error']}")
        if row["active_stages"]:
            lines.append(
                "    active: "
                + " > ".join(f"{stage['stage']} {stage.get('contig') or ''}".strip() for stage in row["active_stages"])
            )
    lines.append(f"Checkpoints: {report['checkpoints']}")
    if copied := report.get("copied_from"):
        which = "" if copied["all_contigs"] else f" ({', '.join(copied['contigs'])})"
        lines.append(f"  copied from {copied['source']} up to {copied['through']}{which}, {copied['copied_utc']}")
    reused = report.get("records_reused") or {}
    reused_stages = reused.get("stages") or []
    reused_uses = int(reused.get("uses") or 0)
    if reused_stages or reused_uses:
        summary = ", ".join(reused_stages) if reused_stages else "none"
        details = []
        if reused_uses:
            details.append(f"{reused_uses} {'use' if reused_uses == 1 else 'uses'}")
        last_entries = reused.get("last") or []
        if last_entries:
            last = last_entries[-1]
            stamp = " ".join(part for part in (last.get("time"), last.get("command")) if part)
            if stamp:
                details.append(f"last {stamp}")
        suffix = f" ({', '.join(details)})" if details else ""
        lines.append(f"  records reused: {summary}{suffix}")
    selection = report.get("analysis", {})
    if selection.get("excluded_contigs"):
        lines.append("  analysed contigs: " + ", ".join(selection["included_contigs"]))
        lines.append("  excluded contigs: " + ", ".join(selection["excluded_contigs"]))
        lines.append("  final outputs: " + report["analysis_output"])
    if report["run"] is not None:
        lines.append(
            "  complete: " + (" ".join(name.removeprefix("complete/") for name in report["run"]["complete"]) or "-")
        )
    for name, row in report["contigs"].items():
        if "error" in row:
            lines.append(f"  {name}: unreadable ({row['error']})")
            continue
        text = " | ".join(f"{stage} {_describe(stage, progress)}" for stage, progress in row["stages"].items())
        lines.append(f"  {name}: {text or 'not started'}"
                     + (" [excluded from final analysis]" if row.get("excluded_from_analysis") else ""))
    lines.extend(f"ERROR: {message}" for message in report["errors"])
    return "\n".join(lines)
