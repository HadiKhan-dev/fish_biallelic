"""Give stages a small task and record-adapter protocol for graph execution.

Stages declare units, dependencies and stored products; engine.graph executes them.
Adapters alone translate frozen domain records to codec payloads. There is no stage
registry, inheritance framework or implicit settings lookup.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from ..contracts.roles import require_schema
from ..engine.graph import ALL_CORES, Expansion, RecordKey, ResourceRequest, ResultRef, Task, TaskKey
from ..store.container import CheckpointFile, RecordInfo
from ..store.progress import UnitProgress
from ..store.protocol import publish, resume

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
    "unit_progress",
    "close_progress",
    "has_matching_record",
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
