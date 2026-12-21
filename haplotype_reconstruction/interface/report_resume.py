"""Reuse complete report families from checked task results and their published files.

Interface layer: it binds report tasks after the stage graph (stages may not import outputs, and outputs may not
import the store's code identities)."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from ..core.digest import json_digest
from ..core.files import placement_lock
from ..engine.graph import RecordKey, ResultRef, Task, TaskKey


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
    files = tuple((output / name).resolve() for name in raw_files)
    if all(file.is_relative_to(output) and file.is_file() for file in files):
        return files
    return None


def _collect(cached, function, args, kwargs):
    if cached is None:
        return function(*args, **kwargs)
    return None


def _publish(cached, path, code, options, inputs, function, args, kwargs):
    if cached is not None:
        return list(cached)

    from ..outputs.reports.tables import write_json
    from .report_tasks import _pedigree_report

    path.parent.mkdir(parents=True, exist_ok=True)
    with placement_lock(path):
        output = path.parent.parent.resolve()
        previous_identity, previous = _saved_receipt(path)
        identity = _identity(code, options, inputs)
        if previous and identity is not None and previous_identity == identity and function is _pedigree_report:
            # Reuse only siblings from the same inputs, code and options under the publication lock.
            directory = output / "pedigree"
            reuse = frozenset(
                file.name for name in previous
                if (file := (output / name).resolve()).parent == directory and file.is_file()
            )
            kwargs = {**kwargs, "reuse": reuse}
        # A failed multi-file write must leave no receipt certifying the previous family.
        path.unlink(missing_ok=True)
        value = function(*args, **kwargs)
        paths = [value] if isinstance(value, Path) else value
        files = [str(file.resolve().relative_to(output)) for file in paths]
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
        if path.is_file():
            key = TaskKey("report", "check", "run", family)
            checks.append(Task(key, _check, (path, roots, options, inputs), depends_on=external))
            cached = ResultRef(key)
            dependencies += (key,)
            for task in members:
                if task.key != gather.key:
                    replacements[task.key] = replace(
                        task, function=_collect, args=(cached, task.function, task.args, task.kwargs),
                        kwargs={}, depends_on=(*task.depends_on, key),
                    )
        replacements[gather.key] = replace(
            gather, function=_publish,
            args=(cached, path, roots, options, inputs, gather.function, gather.args, gather.kwargs),
            kwargs={}, depends_on=dependencies,
        )
    return (*tuple(replacements.get(task.key, task) for task in tasks), *checks)
