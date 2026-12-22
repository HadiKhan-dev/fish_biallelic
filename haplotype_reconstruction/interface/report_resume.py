"""Reuse complete report families from checked task results and their published files.

Interface layer: it binds report tasks after the stage graph (stages may not import outputs, and outputs may not
import the store's code identities)."""

from __future__ import annotations

import inspect
import json
import shutil
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from ..core.digest import json_digest
from ..core.files import placement_lock
from ..engine.graph import RecordKey, ResultRef, Task, TaskKey


@dataclass(frozen=True)
class _PartialReuse:
    """Checked partial family hit: previous receipt matches ``identity`` with intact sibling files."""

    identity: str
    reuse: frozenset[str]


@dataclass(frozen=True)
class _CollectorSlot:
    """Placeholder for one collector result in gather arg templates during TOCTOU re-collection."""

    task: TaskKey


def _accepts_reuse(function) -> bool:
    """True when ``function`` accepts a ``reuse`` keyword argument."""
    try:
        params = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    return "reuse" in params or any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values())


def _intact_reuse(output: Path, names: list[str]) -> frozenset[str]:
    """Return output-relative POSIX paths of intact files strictly inside ``output``."""
    intact: set[str] = set()
    for name in names:
        file = (output / name).resolve()
        if not file.is_relative_to(output):
            return frozenset()
        if file.is_file():
            intact.add(file.relative_to(output).as_posix())
    return frozenset(intact)


def _mark_collector_slots(value, collector_keys: frozenset[TaskKey]):
    if isinstance(value, ResultRef) and value.task in collector_keys:
        return _CollectorSlot(value.task)
    if isinstance(value, tuple):
        return tuple(_mark_collector_slots(item, collector_keys) for item in value)
    if isinstance(value, list):
        return [_mark_collector_slots(item, collector_keys) for item in value]
    if isinstance(value, dict):
        return {k: _mark_collector_slots(v, collector_keys) for k, v in value.items()}
    return value


def _fill_collector_slots(value, results: dict[TaskKey, object]):
    if isinstance(value, _CollectorSlot):
        return results[value.task]
    if isinstance(value, tuple):
        return tuple(_fill_collector_slots(item, results) for item in value)
    if isinstance(value, list):
        return [_fill_collector_slots(item, results) for item in value]
    if isinstance(value, dict):
        return {k: _fill_collector_slots(v, results) for k, v in value.items()}
    return value


def _cleanup_partial_parts(output: Path, args, kwargs) -> None:
    """Remove temporary private collector directories under ``output`` before TOCTOU re-collection."""
    dirs: set[Path] = set()
    pending: list[object] = [args, kwargs]
    while pending:
        item = pending.pop()
        if isinstance(item, Path):
            parent = item.parent.resolve()
            if parent.parent == output and parent.name.startswith(".") and parent.name != ".report_receipts":
                dirs.add(parent)
        elif isinstance(item, (tuple, list)):
            pending.extend(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
    for directory in dirs:
        shutil.rmtree(directory, ignore_errors=True)


def _identity(roots, options, inputs):
    from ..store.identity import code_dependency_identity

    receipts = []
    for key, value in inputs:
        if isinstance(value, str):
            receipts.append((key, value))
        elif isinstance(value, dict) and value and all(
            isinstance(record, RecordKey) and isinstance(identity, str) for record, identity in value.items()
        ):
            # A live task returns {RecordKey: identity} for each record it published, while _prerequisites() gives a
            # resumed task's single identity. Records sharing one identity (painting's three, pedigree's one)
            # are that same receipt; records with different identities stay listed.
            if len(set(value.values())) == 1:
                receipts.append((key, next(iter(value.values()))))
            else:
                receipts.append((key, sorted(value.items())))
        else:
            return None
    code = code_dependency_identity(roots, pinned=False).digest
    return json_digest(dict(schema=1, code=code, options=options, inputs=receipts))


def _check(path, code, options, inputs):
    identity = _identity(code, options, inputs)
    if identity is None:
        return None
    try:
        saved = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict) or saved.get("identity") != identity:
        return None
    raw_files = saved.get("files")
    if not isinstance(raw_files, list) or not all(isinstance(name, str) for name in raw_files):
        return None
    output = path.parent.parent.resolve()
    resolved: list[tuple[str, Path]] = []
    for name in raw_files:
        file = (output / name).resolve()
        if not file.is_relative_to(output):
            return None
        resolved.append((file.relative_to(output).as_posix(), file))
    if all(file.is_file() for _, file in resolved):
        return tuple(file for _, file in resolved)
    intact = frozenset(rel for rel, file in resolved if file.is_file())
    if intact:
        return _PartialReuse(identity, intact)
    return None


def _collect(cached, function, args, kwargs):
    if cached is None:
        return function(*args, **kwargs)
    if isinstance(cached, _PartialReuse):
        if _accepts_reuse(function):
            return function(*args, **kwargs, reuse=cached.reuse)
        return function(*args, **kwargs)
    return None


def _publish(cached, path, code, options, inputs, function, args, kwargs, *, recollect=None):
    full_hit_fallback = False
    planned_reuse: frozenset[str] = frozenset()
    if cached is not None:
        if isinstance(cached, _PartialReuse):
            planned_reuse = cached.reuse
        elif all(Path(file).is_file() for file in cached):
            return list(cached)
        else:
            # A file present at _check disappeared before _publish; re-verify and regenerate under placement_lock.
            full_hit_fallback = True
            output_root = path.parent.parent.resolve()
            planned_reuse = frozenset(
                resolved.relative_to(output_root).as_posix()
                for file in cached
                if (resolved := Path(file).resolve()).is_relative_to(output_root)
            )

    from ..outputs.reports.tables import write_json

    path.parent.mkdir(parents=True, exist_ok=True)
    with placement_lock(path):
        output = path.parent.parent.resolve()
        previous_identity, previous = _saved_receipt(path)
        identity = _identity(code, options, inputs)
        live_reuse = (
            _intact_reuse(output, previous)
            if (previous and identity is not None and previous_identity == identity)
            else frozenset()
        )
        if recollect is not None and (full_hit_fallback or (planned_reuse and not (planned_reuse <= live_reuse))):
            # One or more siblings assumed intact by collectors vanished (or the receipt changed) before
            # placement_lock(path) was acquired. Discard stale partial temp dirs and re-collect under live_reuse.
            _cleanup_partial_parts(output, args, kwargs)
            collector_specs, args_template, kwargs_template = recollect
            rebuilt = {}
            try:
                for ckey, (cfunc, cargs, ckwargs) in collector_specs.items():
                    if live_reuse and _accepts_reuse(cfunc):
                        rebuilt[ckey] = cfunc(*cargs, **ckwargs, reuse=live_reuse)
                    else:
                        rebuilt[ckey] = cfunc(*cargs, **ckwargs)
            except BaseException:
                _cleanup_partial_parts(output, rebuilt, {})
                raise
            args = _fill_collector_slots(args_template, rebuilt)
            kwargs = _fill_collector_slots(kwargs_template, rebuilt)
        call_kwargs = {**kwargs, "reuse": live_reuse} if (live_reuse and _accepts_reuse(function)) else kwargs
        # A failed multi-file write must leave no receipt certifying the previous family.
        path.unlink(missing_ok=True)
        value = function(*args, **call_kwargs)
        paths = [value] if isinstance(value, Path) else value
        files = [file.resolve().relative_to(output).as_posix() for file in paths]
        # Retire the files the family's previous receipt listed that this write no longer produces (a table a newer
        # release removed), so a reused destination holds only the current family; nothing outside the receipt goes.
        for stale in sorted(set(previous) - set(files)):
            target = (output / stale).resolve()
            if target.is_relative_to(output) and target.is_file():
                target.unlink()
        if identity is not None:
            write_json(path, dict(identity=identity, files=files))
    return value


def _saved_receipt(path: Path) -> tuple[str | None, list[str]]:
    """The identity and relative files in one receipt, or an empty family on read failure."""
    try:
        saved = json.loads(path.read_text())
    except (OSError, ValueError):
        return None, []
    if not isinstance(saved, dict) or not isinstance(saved.get("files"), list):
        return None, []
    return saved.get("identity"), [name for name in saved["files"] if isinstance(name, str)]


def bind_report_tasks(tasks: tuple[Task, ...]) -> tuple[Task, ...]:
    """Keep fresh collectors independent and check a prior family once before reading any parts."""
    families = defaultdict(list)
    for task in tasks:
        if task.key.stage == "report":
            families[task.key.round].append(task)

    replacements = {}
    checks = []
    for family, members in families.items():
        gather = next((task for task in members if task.key.unit == "run"), None)
        if gather is None or not gather.args:
            continue
        external = tuple(dict.fromkeys(
            dependency
            for task in members
            for dependency in task.depends_on
            if dependency.stage != "report"
        ))
        if not external:
            continue
        # All family collectors are identified in their prescribed order, including excluded-contig selections.
        options = [tuple(task.key for task in members), gather.kwargs.get("reverse_conventions")]
        if family == "export_manifest":
            # the checkpoint root's path is not a cause: the export receipts in ``inputs`` bind its records, and a
            # path in the identity made equal runs at different roots disagree (interruption canary, 4.22)
            _, output, _, full_length, _ = gather.args
            options.append(full_length)
        else:
            output = gather.args[0]
        if family == "pair_sharing":
            maps = [task.kwargs["genetic_maps"] for task in members if task != gather]
            if maps and hasattr(maps[0], "maps"):
                options.append(maps[0].identity())
            else:
                options.append(tuple(m.identity() for m in maps))
        path = Path(output) / ".report_receipts" / (family + ".json")
        roots = tuple(dict.fromkeys(task.function.__module__ for task in members))
        inputs = tuple((key, ResultRef(key)) for key in external)
        cached = None
        dependencies = tuple(dict.fromkeys((*gather.depends_on, *external)))
        publish_kwargs: dict[str, object] = {}
        if path.is_file():
            key = TaskKey("report", "check", "run", family)
            checks.append(Task(key, _check, (path, roots, options, inputs), depends_on=external))
            cached = ResultRef(key)
            dependencies += (key,)
            collectors = [task for task in members if task.key != gather.key]
            for task in collectors:
                replacements[task.key] = replace(
                    task, function=_collect, args=(cached, task.function, task.args, task.kwargs),
                    kwargs={}, depends_on=(*task.depends_on, key),
                )
            if collectors:
                collector_keys = frozenset(task.key for task in collectors)
                collector_specs = {task.key: (task.function, task.args, task.kwargs) for task in collectors}
                args_template = _mark_collector_slots(gather.args, collector_keys)
                kwargs_template = _mark_collector_slots(gather.kwargs, collector_keys)
                publish_kwargs["recollect"] = (collector_specs, args_template, kwargs_template)
        replacements[gather.key] = replace(
            gather, function=_publish,
            args=(cached, path, roots, options, inputs, gather.function, gather.args, gather.kwargs),
            kwargs=publish_kwargs, depends_on=dependencies,
        )
    return (*tuple(replacements.get(task.key, task) for task in tasks), *checks)
