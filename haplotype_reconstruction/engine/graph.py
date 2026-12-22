"""Declare tasks and validate their model dependencies before scheduler execution.

Tasks are plain frozen records carrying importable callables and explicit data.
The same graph runs in process or through forkserver workers. Results are placed
by task key, never completion order; worker exceptions/deaths propagate promptly.
Working-set estimates pace outer admission through soft reservations. Scratch estimates are diagnostic.
Scheduler owns expansion, admission, elastic shares and resident affinity; this
module owns task declarations, result references and dependency validation (ENG-20/22).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any

from ..core.errors import SettingsError

__all__ = [
    "ALL_CORES",
    "TaskKey",
    "RecordKey",
    "ResourceRequest",
    "ResultRef",
    "PackedCall",
    "RELEASED_RESULT",
    "resolve_results",
    "Task",
    "dependency_order",
    "run_graph",
    "Expansion",
]

# A task range reaching the whole allocation, whatever its size: the scheduler grants min(cores, max_cores), so no
# stage is held below the CPUs it could use (owner, 8 November 2026: never a fixed cap such as 16 threads).
ALL_CORES = 1 << 16


@dataclass(frozen=True, order=True)
class TaskKey:
    """A semantic task name: stage, unit, scope (run or contig identifier) and round."""

    stage: str
    unit: str
    scope: str = "run"
    round: str = ""

    # The coordinator hashes and compares keys millions of times per run (every dictionary of tasks, results,
    # owners and dependencies is keyed by them): the hash is computed once per object and equal-by-identity keys
    # skip the field comparison. Same semantics as the generated methods; the cached hash is never pickled (string
    # hashes differ between processes).
    def __hash__(self) -> int:
        try:
            return self.__dict__["_hash"]
        except KeyError:
            value = hash((self.stage, self.unit, self.scope, self.round))
            object.__setattr__(self, "_hash", value)
            return value

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if other.__class__ is not self.__class__:
            return NotImplemented
        return (self.stage, self.unit, self.scope, self.round) == (other.stage, other.unit, other.scope, other.round)

    def __getstate__(self) -> dict:
        return {"stage": self.stage, "unit": self.unit, "scope": self.scope, "round": self.round}


@dataclass(frozen=True, order=True)
class RecordKey:
    """A declared input/output key in a run or named contig container."""

    container: str
    key: str


@dataclass(frozen=True)
class ResourceRequest:
    """A CPU range, soft working-set estimate and diagnostic scratch size in bytes."""

    min_cores: int = 1
    max_cores: int = 1
    working_set_bytes: int = 0
    scratch_bytes: int = 0
    cost: float = 0.0  # Estimated work for longest-first dispatch; never a scientific budget.
    # Useful team width for runtime straggler widening (engine.cpu PoolSeat.runtime_team); 1: never widened.
    width: int = 1


@dataclass(frozen=True)
class ResultRef:
    """An explicit reference to a dependency's returned value inside task args/kwargs."""

    task: TaskKey


@dataclass(frozen=True)
class Task:
    """One importable action and its semantic dependencies and resource declaration.

    ``function(*args, **kwargs)`` receives ResultRef values resolved from completed
    dependencies. Args may contain refs in tuples/lists/dicts. ``thread_argument``
    optionally names a keyword receiving the allocated core count. Science-specific
    inputs remain the stage's typed records. ``affinity`` pins a chain to its resident
    worker; it does not enter scientific identities.
    """

    key: TaskKey
    function: Callable[..., Any]
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    depends_on: tuple[TaskKey, ...] = ()
    inputs: tuple[RecordKey, ...] = ()
    outputs: tuple[RecordKey, ...] = ()
    resources: ResourceRequest = field(default_factory=ResourceRequest)
    affinity: str | None = None
    thread_argument: str | None = None
    # Read upstream sizes once when dependencies finish, before scheduling the task.
    working_set_probe: Callable[[], int] | None = None


@dataclass(frozen=True)
class Expansion:
    """Independent outer subtasks followed by a gather in the parent context."""

    subtasks: tuple[Task, ...]
    gather: Task


@dataclass(frozen=True)
class PackedCall:
    """A child task's call (function, arguments) pickled once by the worker that expanded it, or for an affinity
    task's gather kept there (``kept``, _kept_gather), plus the transport segments it refers to and the results it
    reads (``refs``, its gather's children). The coordinator forwards the bytes unread (it neither unpickles nor
    re-pickles them, nor walks them for references), holds those segments while the child is pending or running, and
    sends the referenced results beside the bytes."""

    payload: bytes
    names: tuple[str, ...]
    refs: tuple[TaskKey, ...] = ()
    kept: str | None = None  # the call stayed in the worker that expanded it (_kept_gather): no payload


def _references(value):
    seen: set[int] = set()
    pending: list[Any] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, ResultRef):
            yield item.task
            continue
        if isinstance(item, PackedCall):
            yield from item.refs
            continue
        if isinstance(item, (str, bytes, int, float, complex, bool, type(None))):
            continue
        item_id = id(item)
        if item_id in seen:
            continue
        if isinstance(item, (tuple, list)):
            seen.add(item_id)
            pending.extend(reversed(item))
        else:
            names = _field_names(item)
            if names is not None:
                seen.add(item_id)
                pending.extend(getattr(item, name) for name in reversed(names))
            elif isinstance(item, Mapping):
                seen.add(item_id)
                pending.extend(reversed(tuple(item.values())))


def dependency_order(tasks: Sequence[Task]) -> tuple[TaskKey, ...]:
    """Return a stable topological order, refusing missing dependencies, cycles or duplicate writers."""
    indexed = {task.key: task for task in tasks}
    if len(indexed) != len(tasks):
        raise SettingsError("task keys must be unique")
    writers: dict[RecordKey, TaskKey] = {}
    for task in tasks:
        request = task.resources
        if request.min_cores < 1 or request.max_cores < request.min_cores or request.width < 1:
            raise SettingsError(f"{task.key}: invalid CPU range {request.min_cores}..{request.max_cores}")
        if not math.isfinite(request.cost) or request.cost < 0:
            raise SettingsError(f"{task.key}: task cost must be finite and nonnegative")
        missing = set(task.depends_on) - indexed.keys()
        if missing:
            raise SettingsError(f"{task.key}: unknown dependencies {sorted(missing)}")
        undeclared = set(_references((task.args, task.kwargs))) - set(task.depends_on)
        if undeclared:
            raise SettingsError(f"{task.key}: result references are not declared dependencies {sorted(undeclared)}")
        for output in task.outputs:
            if output in writers:
                raise SettingsError(f"{output}: multiple writers {writers[output]} and {task.key}")
            writers[output] = task.key
    # Sorted layers whose dependencies all lie in earlier layers. Kahn's algorithm visits each task and
    # dependency once; sorting orders the keys within each layer.
    waiting = {key: len(set(task.depends_on)) for key, task in indexed.items()}
    dependents: dict[TaskKey, list[TaskKey]] = {}
    for key, task in indexed.items():
        for dependency in set(task.depends_on):
            dependents.setdefault(dependency, []).append(key)
    layer = sorted(key for key, count in waiting.items() if count == 0)
    order: list[TaskKey] = []
    while layer:
        order.extend(layer)
        following = []
        for key in layer:
            for dependent in dependents.get(key, ()):
                waiting[dependent] -= 1
                if not waiting[dependent]:
                    following.append(dependent)
        layer = sorted(following)
    if len(order) != len(indexed):
        raise SettingsError(f"task graph contains a dependency cycle: {sorted(set(indexed) - set(order))}")
    return tuple(order)


def cyclic_keys(depends: Mapping[TaskKey, Sequence[TaskKey]]) -> list[TaskKey]:
    """The keys of ``depends`` (key -> its dependencies) that no topological order reaches: those on a cycle and
    those behind one, sorted. Dependencies outside the mapping count as finished."""
    waiting = {key: sum(1 for dependency in deps if dependency in depends) for key, deps in depends.items()}
    dependents: dict[TaskKey, list[TaskKey]] = {}
    for key, deps in depends.items():
        for dependency in deps:
            if dependency in depends:
                dependents.setdefault(dependency, []).append(key)
    ready = [key for key, count in waiting.items() if not count]
    while ready:
        for dependent in dependents.get(ready.pop(), ()):
            waiting[dependent] -= 1
            if not waiting[dependent]:
                ready.append(dependent)
    return sorted(key for key, count in waiting.items() if count)


_FIELD_NAMES: dict[type, tuple[str, ...] | None] = {}
_INIT_FIELD_NAMES: dict[type, tuple[str, ...]] = {}
_RESOLVE_ATOMIC = (str, bytes, int, float, complex, bool, type(None))
_RESOLVE_ATOMIC_SET = frozenset(_RESOLVE_ATOMIC)


def _field_names(item) -> tuple[str, ...] | None:
    """A dataclass instance's field names (cached per type); None for anything else, including classes."""
    kind = type(item)
    try:
        return _FIELD_NAMES[kind]
    except KeyError:
        if is_dataclass(item) and not isinstance(item, type):
            all_fields = fields(item)
            names = tuple(f.name for f in all_fields)
            _INIT_FIELD_NAMES[kind] = tuple(f.name for f in all_fields if f.init)
        else:
            names = None
        _FIELD_NAMES[kind] = names
        return names


def _readonly(value):
    """Task-shared arrays are read-only, including after process transport.

    Each container is visited once (a subtree shared by several fields, such as a retained decision referenced
    from two records, is not walked again) and atomic values are never queued: large typed views hold millions
    of scalar fields. Object arrays are containers too: their elements are walked.
    """
    import numpy as np

    ndarray = np.ndarray
    atomic_set = frozenset((
        str, bytes, int, float, complex, bool, type(None),
        np.bool_, np.int8, np.int16, np.int32, np.int64,
        np.uint8, np.uint16, np.uint32, np.uint64,
        np.float16, np.float32, np.float64, np.complex64, np.complex128,
    ))
    atomic = (str, bytes, int, float, complex, bool, type(None), np.generic)
    seen: set[int] = set()
    field_names_fn = _field_names
    pending = [value]
    while pending:
        item = pending.pop()
        kind = type(item)
        if kind in atomic_set:
            continue
        if kind is ndarray or isinstance(item, ndarray):
            item.flags.writeable = False
            if item.dtype.hasobject and id(item) not in seen:
                # The flag freezes only the object references; their arrays are frozen here too.
                seen.add(id(item))
                for child in item.flat:
                    ck = type(child)
                    if ck is ndarray:
                        child.flags.writeable = False
                        if child.dtype.hasobject:
                            pending.append(child)
                    elif ck not in atomic_set and not isinstance(child, atomic):
                        pending.append(child)
            continue
        if isinstance(item, atomic) or id(item) in seen:
            continue
        if kind is list or kind is tuple:
            seen.add(id(item))
            for child in item:
                ck = type(child)
                if ck in atomic_set:
                    continue
                if ck is ndarray:
                    child.flags.writeable = False
                    if child.dtype.hasobject:
                        pending.append(child)
                    continue
                if ck is tuple:
                    # Inline atomic-tuple check avoids seen/pending churn on lists of scalar tuples (F231).
                    all_atom = True
                    for sub in child:
                        if type(sub) not in atomic_set:
                            all_atom = False
                            break
                    if all_atom:
                        continue
                names = field_names_fn(child)
                if names is not None:
                    # Inline atomic-dataclass check avoids seen/pending churn on lists of scalar records (F231).
                    all_atom = True
                    for name in names:
                        if type(getattr(child, name)) not in atomic_set:
                            all_atom = False
                            break
                    if all_atom:
                        continue
                if not isinstance(child, atomic):
                    pending.append(child)
            continue
        names = field_names_fn(item)
        if names is not None:
            seen.add(id(item))
            for name in names:
                child = getattr(item, name)
                ck = type(child)
                if ck in atomic_set:
                    continue
                if ck is ndarray:
                    child.flags.writeable = False
                    if child.dtype.hasobject:
                        pending.append(child)
                elif not isinstance(child, atomic):
                    pending.append(child)
        elif isinstance(item, (list, tuple)):
            seen.add(id(item))
            pending.extend(child for child in item if type(child) not in atomic_set and not isinstance(child, atomic))
        elif isinstance(item, Mapping):
            seen.add(id(item))
            pending.extend(
                child for child in item.values() if type(child) not in atomic_set and not isinstance(child, atomic)
            )
    return value


def run_graph(
    tasks: Sequence[Task], *, cores: int = 1, in_process: bool = True, max_workers: int | None = None, **options: Any
) -> dict[TaskKey, Any]:
    """Run the graph scheduler, including expansion and affinity residency.

    Public task records stay stable. The lazy forwarding import avoids a cycle
    between these contracts and the implementation of their single authority.
    """
    from .scheduler import run_graph as execute

    return execute(tasks, cores=cores, in_process=in_process, max_workers=max_workers, **options)


RELEASED_RESULT = object()


def resolve_results(value: Any, results: Mapping[TaskKey, Any]) -> Any:
    import numpy as np

    ndarray = np.ndarray
    atomic_set = _RESOLVE_ATOMIC_SET
    field_names_fn = _field_names
    init_field_names = _INIT_FIELD_NAMES
    memo: dict[int, tuple[Any, bool, Any]] = {}

    def walk(item: Any) -> tuple[bool, Any, bool]:
        kind = type(item)
        if kind in atomic_set or kind is ndarray or kind is PackedCall:
            return False, item, False
        if kind is ResultRef or isinstance(item, ResultRef):
            result = results[item.task]
            if result is RELEASED_RESULT:
                raise SettingsError(f"{item.task}: expansion-local result already consumed; use retain_intermediates=True")
            return True, result, False
        if kind is list:
            changed = False
            parts: list[Any] | None = None
            for idx, element in enumerate(item):
                ek = type(element)
                if ek in atomic_set or ek is ndarray or ek is PackedCall:
                    if parts is not None:
                        parts.append(element)
                    continue
                if ek is tuple:
                    all_atom = True
                    for sub in element:
                        sk = type(sub)
                        if sk not in atomic_set and sk is not ndarray and sk is not PackedCall:
                            all_atom = False
                            break
                    if all_atom:
                        if parts is not None:
                            parts.append(element)
                        continue
                elif field_names_fn(element) is not None:
                    all_atom = True
                    for name in init_field_names[ek]:
                        fk = type(getattr(element, name))
                        if fk not in atomic_set and fk is not ndarray and fk is not PackedCall:
                            all_atom = False
                            break
                    if all_atom:
                        if parts is not None:
                            parts.append(element)
                        continue
                el_changed, el_resolved, _ = walk(element)
                if el_changed:
                    changed = True
                if parts is None and (el_changed or el_resolved is not element):
                    parts = item[:idx]
                    parts.append(el_resolved)
                elif parts is not None:
                    parts.append(el_resolved)
            return changed, (list(item) if parts is None else parts), True
        item_id = id(item)
        cached = memo.get(item_id)
        if cached is not None and cached[0] is item:
            return cached[1], cached[2], False
        if kind is tuple:
            all_atom = True
            for element in item:
                ek = type(element)
                if ek not in atomic_set and ek is not ndarray and ek is not PackedCall:
                    all_atom = False
                    break
            if all_atom:
                return False, item, False
            changed = False
            same_objs = True
            has_mutable = False
            parts_t = []
            for element in item:
                ek = type(element)
                if ek in atomic_set or ek is ndarray or ek is PackedCall:
                    parts_t.append(element)
                    continue
                el_changed, el_resolved, el_mut = walk(element)
                if el_changed:
                    changed = True
                if el_mut:
                    has_mutable = True
                if el_resolved is not element:
                    same_objs = False
                parts_t.append(el_resolved)
            out = (False, item, has_mutable) if (not changed and same_objs) else (changed, tuple(parts_t), has_mutable)
            if not has_mutable:
                memo[item_id] = (item, out[0], out[1])
            return out
        if isinstance(item, tuple):
            changed = False
            same_objs = True
            has_mutable = False
            parts_nt = []
            for element in item:
                el_changed, el_resolved, el_mut = walk(element)
                if el_changed:
                    changed = True
                if el_mut:
                    has_mutable = True
                if el_resolved is not element:
                    same_objs = False
                parts_nt.append(el_resolved)
            is_named = hasattr(kind, "_fields") and hasattr(kind, "_make")
            if not changed and same_objs and is_named:
                out = (False, item, has_mutable)
            else:
                resolved = tuple(parts_nt)
                if is_named:
                    resolved = kind._make(resolved)
                out = (changed, resolved, has_mutable)
            if not has_mutable:
                memo[item_id] = (item, out[0], out[1])
            return out
        if isinstance(item, list):
            changed = False
            parts_l = []
            for element in item:
                el_changed, el_resolved, _ = walk(element)
                if el_changed:
                    changed = True
                parts_l.append(el_resolved)
            return changed, parts_l, True
        if field_names_fn(item) is not None:
            changed = False
            has_mutable = False
            updates: dict[str, Any] = {}
            mut_updates: dict[str, Any] = {}
            for name in init_field_names[kind]:
                field_val = getattr(item, name)
                fk = type(field_val)
                if fk in atomic_set or fk is ndarray or fk is PackedCall:
                    continue
                f_changed, f_resolved, f_mut = walk(field_val)
                if f_changed:
                    changed = True
                    updates[name] = f_resolved
                elif f_mut:
                    mut_updates[name] = f_resolved
                if f_mut:
                    has_mutable = True
            if changed:
                if mut_updates:
                    updates.update(mut_updates)
                out = (True, replace(item, **updates), has_mutable)
            else:
                out = (False, item, False)
            if not out[2]:
                memo[item_id] = (item, out[0], out[1])
            return out
        if isinstance(item, Mapping):
            changed = False
            rebuilt: dict[Any, Any] = {}
            for key, element in item.items():
                ek = type(element)
                if ek in atomic_set or ek is ndarray or ek is PackedCall:
                    rebuilt[key] = element
                    continue
                el_changed, el_resolved, _ = walk(element)
                if el_changed:
                    changed = True
                rebuilt[key] = el_resolved
            return changed, rebuilt, True
        return False, item, False

    return walk(value)[1]
