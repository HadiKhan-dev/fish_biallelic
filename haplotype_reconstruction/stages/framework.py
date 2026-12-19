"""Give stages a small task and record-adapter protocol for graph execution.

Stages declare units, dependencies and stored products; engine.graph executes them.
Adapters alone translate frozen domain records to codec payloads. There is no stage
registry, inheritance framework or implicit settings lookup.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from ..contracts.roles import require_schema
from ..engine.graph import ALL_CORES, Expansion, RecordKey, ResourceRequest, ResultRef, Task, TaskKey
from ..store.container import CheckpointFile, RecordInfo
from ..store.progress import UnitProgress
from ..store.protocol import ClaimBusy, claim, publish, publish_many, read_items, resume

__all__ = [
    "Expansion",
    "Task",
    "TaskKey",
    "RecordKey",
    "ALL_CORES",
    "ResourceRequest",
    "ResultRef",
    "RecordAdapter",
    "publish_product",
    "load_product",
    "read_matching_header",
    "require_record",
    "record_keys",
    "receipt_if_present",
    "require_receipt",
    "unit_progress",
    "close_progress",
    "claim_or_load",
    "claim_with_progress",
    "claim_and_publish",
    "ClaimedBatch",
    "gather_expansion",
    "has_matching_record",
    "contig_cores",
    "discovery_block_bytes",
]

if TYPE_CHECKING:
    from ..store.store import CheckpointStore
    from .context import StageRun

Product = TypeVar("Product")
_DISCOVERY_BLOCK_BASE_BYTES = 1280 << 20


class RecordAdapter(Protocol[Product]):
    """Translate one product schema between domain records and plain codec payloads."""

    @property
    def schema(self) -> int:
        """The integer payload schema (read-only: frozen adapters satisfy it too)."""
        ...

    def encode(self, product: Product) -> Mapping[str, Any]:
        """Return a payload carrying the integer schema and documented product fields."""
        ...

    def decode(self, payload: Mapping[str, Any]) -> Product:
        """Reconstruct the frozen product with its declared axes, dtypes and ownership."""
        ...


def publish_product(
    file: CheckpointFile, key: str, identity: str, product: Product, adapter: RecordAdapter[Product]
) -> RecordInfo:
    """Validate the adapter's schema and atomically publish a product by derivation identity."""
    payload = adapter.encode(product)
    require_schema(payload, adapter.schema)
    return publish(file, key, identity, payload)


def load_product(file: CheckpointFile, key: str, identity: str, adapter: RecordAdapter[Product]) -> Product | None:
    """Resume a matching product through its versioned adapter, or return None if absent."""
    record = resume(file, key, identity)
    if record is None:
        return None
    supported = getattr(adapter, "read_schemas", None)
    require_schema(record.payload, adapter.schema if supported is None else supported)
    return adapter.decode(record.payload)


def read_matching_header(
    file: CheckpointFile, key: str, identity: str, names: tuple[str, ...] = (), *, schemas: int | tuple[int, ...]
) -> Mapping[str, Any] | None:
    """Read small header items for a matching record and check ``schemas``; return None if absent."""
    saved = read_items(file, key, identity, tuple(dict.fromkeys(("schema", *names))))
    if saved is None:
        return None
    require_schema(saved.payload, schemas)
    return saved.payload


def require_record(file: CheckpointFile, key: str, identity: str, *, error: str | None = None) -> Any:
    """Resume a matching record's payload, raising ``InvariantError`` when absent."""
    saved = resume(file, key, identity)
    if saved is None:
        from ..core.errors import InvariantError

        raise InvariantError(error or f"missing record {file.label}:{key}")
    return saved.payload


def record_keys(container: str, names: Sequence[str]) -> tuple[RecordKey, ...]:
    """Build ``RecordKey(container, name)`` tuples for declared task inputs or outputs."""
    return tuple(RecordKey(container, name) for name in names)


def receipt_if_present(
    reader: Any, request: Any | None, contig: str | None = None
) -> dict[RecordKey, str] | None:
    """Return ``{RecordKey(container, request.key): request.identity}`` when its header matches, else None."""
    if request is None or reader.receipt(request, contig) is None:
        return None
    return {RecordKey("run" if contig is None else contig, request.key): request.identity}


def require_receipt(reader: Any, request: Any | None, contig: str | None = None) -> dict[RecordKey, str]:
    """Check one published product header and return its ``{RecordKey: identity}`` receipt."""
    reader.require_receipt(request, contig)
    assert request is not None
    return {RecordKey("run" if contig is None else contig, request.key): request.identity}


def unit_progress(file: CheckpointFile, key: str, identity: str) -> UnitProgress:
    """The partial progress of the unit published as ``key`` (store.progress), at this run's snapshot interval.

    Created by the unit's claim holder; the unit removes it (``clear``) right after publishing its record."""
    from ..engine.runtime import progress_seconds

    return UnitProgress(file.path, key, identity, interval=progress_seconds())


def close_progress(progress: UnitProgress) -> None:
    """After the unit's record is published: remove its progress, noting in the run log when it resumed from it."""
    if progress.restored:
        from ..engine.records import record_diagnostic

        record_diagnostic(f"[progress] {progress.key}: resumed inside the unit from its saved progress")
    progress.clear()


def claim_or_load(
    file: CheckpointFile, key: str, identity: str, *,
    load: Callable[[], Product], compute: Callable[[], Product],
    save: Callable[[Product], Any] | None = None, blocking: bool = False,
) -> Product:
    """Claim ``(key, identity)``, returning ``load()`` if already complete or computing and saving once."""
    with claim(file, key, identity, blocking=blocking) as needed:
        if not needed:
            return load()
        value = compute()
        if save is not None:
            save(value)
        return value


def claim_with_progress(
    file: CheckpointFile, key: str, identity: str, *,
    load: Callable[[], Product], compute: Callable[[UnitProgress], Product],
    save: Callable[[Product], Any], blocking: bool = False,
) -> Product:
    """Claim ``(key, identity)``, computing with durable ``UnitProgress`` cleared only after ``save`` succeeds."""
    with claim(file, key, identity, blocking=blocking) as needed:
        if not needed:
            return load()
        progress = unit_progress(file, key, identity)
        value = compute(progress)
        save(value)
        close_progress(progress)
        return value


def claim_and_publish(
    file: CheckpointFile, key: str, identity: str, build: Callable[[], Any], *,
    blocking: bool = False, writer: Callable[[CheckpointFile, str, str, Any], Any] = publish,
) -> str:
    """Publish ``(key, identity)`` once under ``claim`` and return ``identity``."""
    with claim(file, key, identity, blocking=blocking) as needed:
        if needed:
            writer(file, key, identity, build())
    return identity


class ClaimedBatch:
    """Hold non-blocking claims across a chunk, flushing staged records and progress via ``publish_many``.

    ``ClaimBusy`` is recorded on ``busy_error`` so sibling items still finish; call ``raise_if_busy()`` after
    exiting to re-raise once completed entries are flushed. Any other exception releases all held claims
    without publishing staged entries or clearing partial progress snapshots.
    """

    def __init__(self, file: CheckpointFile, *, max_pending: int | None = None) -> None:
        self._file = file
        self._max_pending = max_pending
        self._claims = ExitStack()
        self._entries: list[tuple[str, str, Any]] = []
        self._progress: list[UnitProgress] = []
        self._pending = 0
        self.busy_error: ClaimBusy | None = None

    def __enter__(self) -> ClaimedBatch:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            try:
                self.flush()
            except BaseException:
                self._claims.__exit__(*sys.exc_info())
                raise
        else:
            self._claims.__exit__(exc_type, exc, tb)

    @contextmanager
    def acquire(self, key: str, identity: str) -> Iterator[bool | None]:
        """Yield True (fresh claim held until flush), False (already complete), or None (ClaimBusy)."""
        cm = claim(self._file, key, identity, blocking=False)
        try:
            needed = cm.__enter__()
        except ClaimBusy as error:
            self.busy_error = error
            yield None
            return
        if not needed:
            try:
                yield False
            except BaseException:
                cm.__exit__(*sys.exc_info())
                raise
            cm.__exit__(None, None, None)
            return
        self._claims.push(cm)
        yield True

    def stage(self, entries: Sequence[tuple[str, str, Any]], *, progress: UnitProgress | None = None) -> None:
        """Append record entries for the next batch flush and optionally register their ``UnitProgress``."""
        self._entries.extend(entries)
        if progress is not None:
            self._progress.append(progress)
        self._pending += 1
        if self._max_pending is not None and self._pending >= self._max_pending:
            self.flush()

    def flush(self) -> None:
        """Atomically publish staged entries, clear their progress snapshots, and release held claims."""
        if self._entries:
            publish_many(self._file, self._entries)
            self._entries.clear()
        for progress in self._progress:
            close_progress(progress)
        self._progress.clear()
        self._pending = 0
        self._claims.close()

    def raise_if_busy(self) -> None:
        """Re-raise the last deferred ``ClaimBusy`` after exiting the batch context."""
        if self.busy_error is not None:
            raise self.busy_error


def gather_expansion(
    subtasks: Sequence[Task],
    key: TaskKey,
    function: Callable[..., Any],
    args: tuple[Any, ...] = (),
    *,
    kwargs: Mapping[str, Any] | None = None,
    affinity: str | None = None,
    resources: ResourceRequest | None = None,
    outputs: tuple[RecordKey, ...] = (),
    thread_argument: str | None = None,
    working_set_probe: Callable[[], int] | None = None,
) -> Expansion:
    """Wrap ``subtasks`` and a gather ``Task`` whose ``depends_on`` is every subtask's key."""
    tasks = tuple(subtasks)
    gather = Task(
        key,
        function,
        args=args,
        kwargs={} if kwargs is None else kwargs,
        depends_on=tuple(task.key for task in tasks),
        outputs=outputs,
        resources=ResourceRequest() if resources is None else resources,
        affinity=affinity,
        thread_argument=thread_argument,
        working_set_probe=working_set_probe,
    )
    return Expansion(tasks, gather)


def has_matching_record(
    context: StageRun,
    contig: str,
    key: str,
    names: Sequence[str],
    expected_identity_fn: Callable[[CheckpointStore, Mapping[str, Any]], Any],
) -> bool:
    """True when ``contig`` already holds published records matching the expected derivation identity.

    Reads ``store.manifest("run")`` whenever ``context.manifest`` is absent or lacks fields injected
    by a namespaced ``StoreLocation`` (e.g. ``analysis`` for ``exclude_contigs``), fixing A07-05.
    """
    from ..core.errors import InputError, InvariantError
    from ..store.container import CheckpointMismatch
    from ..store.protocol import is_complete
    from ..store.store import CheckpointStore

    store = CheckpointStore(context.root)
    file = store.contig(contig)
    if not file.has(key):
        return False
    manifest = context.manifest
    location = store.location
    needs_store_manifest = manifest is None or (
        location is not None and any(field not in manifest for field in location.manifest_fields)
    )
    if needs_store_manifest:
        try:
            manifest = store.manifest("run")
        except Exception:
            return False
        if manifest is None:
            return False
    try:
        expected = expected_identity_fn(store, manifest)
        if expected is None:
            return False
        identity = expected if isinstance(expected, str) else expected.identity
        return is_complete(file, {name: identity for name in names})
    except (CheckpointMismatch, InputError, InvariantError, KeyError, FileNotFoundError):
        return False


def contig_cores(
    context: StageRun,
    contig: str,
    key: str,
    names: Sequence[str],
    expected_identity_fn: Callable[[CheckpointStore, Mapping[str, Any]], Any],
    *,
    cap: int | None = None,
) -> int:
    """Return 1 when ``contig`` already has matching records, else ``context.cores`` (optionally capped)."""
    if has_matching_record(context, contig, key, names, expected_identity_fn):
        return 1
    cores = max(1, int(context.cores))
    return cores if cap is None else min(cores, max(1, int(cap)))


def discovery_block_bytes(
    n: int,
    sites: int,
    kept: int,
    parameters: Any,
    *,
    search_workspace_bytes: int,
    probability_band: float,
    founders: int = 32,
    base_bytes: int = _DISCOVERY_BLOCK_BASE_BYTES,
) -> int:
    """Working-set estimate (bytes) for one discovery or observation pilot block search."""
    threshold = float(parameters.residual_births.min_soft_responsibility) - float(probability_band)
    rows_per_sample = math.ceil(2.0 / threshold) if threshold > 0.0 else founders
    records = n * rows_per_sample
    a = parameters.residual_births.landmark_budget
    b = parameters.search.seed_landmark_budget
    residual = (
        5 * records * a + 4 * a * a + 5 * n * min(n, a)
        if a and records > a
        else records * records + 2 * n * n
    )
    seeds = 5 * n * b + 5 * b * b if b and n > b else 3 * n * n
    return (
        base_bytes
        + 73 * n * kept
        + (13 * founders + 9) * sites
        + int(search_workspace_bytes)
        + 8 * (residual + seeds)
    )
