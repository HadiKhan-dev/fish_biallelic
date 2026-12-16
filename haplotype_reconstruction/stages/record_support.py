"""Pure-leaf record, reader, derivation, and thread-safe cache helpers for stage records modules.

Imports ONLY contracts, core, and store (zero engine.*, zero science.*, zero sibling stages.*),
so adopting these helpers never enlarges a stage's code-dependency closure or leaks engine/science
modules into record boundaries.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ..contracts.payload import from_payload, to_payload
from ..contracts.roles import require_schema
from ..core.digest import json_digest, jsonable
from ..core.errors import InputError, InvariantError
from ..core.ties import TieCounts, TieSettings
from ..store import identity as source_identity
from ..store.container import CheckpointFile
from ..store.identity import CodeIdentity, code_dependency_identity, pin_generation
from ..store.protocol import Derivation, NumericalPolicy, read_items
from ..store.store import CheckpointStore

__all__ = [
    "DataclassAdapter",
    "RecordReader",
    "dataclass_reader",
    "dict_reader",
    "stage_derivation",
    "manifest_policy_and_ties",
    "validated_contig",
    "require_header",
    "record_progress",
    "result_reader_if_present",
    "path_inode",
    "path_stamp",
    "included_contigs",
    "store_binding",
    "DerivationCache",
    "TieSource",
]

class _KeyedRequest(Protocol):
    @property
    def key(self) -> str: ...

    @property
    def identity(self) -> str: ...


@dataclass(frozen=True)
class TieSource:
    """Explicit stage record group and its recorded tie diagnostics for shared reporting."""

    record_group: str
    counters: tuple[TieCounts, ...]
    discovery: tuple[object, ...] = ()
    refinement_agreement: tuple[bool | None, ...] = ()
    count_calls: tuple[object, ...] = ()


@dataclass(frozen=True)
class DataclassAdapter[Product]:
    """Generic schema-checked plain-payload adapter for any frozen contract dataclass."""

    record_type: type[Product]
    schema: int = 1
    read_schemas: int | tuple[int, ...] | None = None

    def encode(self, product: Product) -> dict[str, Any]:
        return to_payload(product)

    def decode(self, payload: Mapping[str, Any]) -> Product:
        require_schema(payload, self.schema if self.read_schemas is None else self.read_schemas)
        return from_payload(self.record_type, payload)


@dataclass(frozen=True)
class RecordReader[Product]:
    """Concrete ProductReader for Results and stage consumers."""

    identity: str
    key: str
    decoder: Callable[[Mapping[str, Any]], Product]
    schema: int = 1
    items: tuple[str, ...] | None = None

    def decode(self, payload: Mapping[str, Any]) -> Product:
        require_schema(payload, self.schema)
        return self.decoder(payload)


def dataclass_reader[Product](
    record_type: type[Product],
    identity: str,
    key: str,
    *,
    schema: int = 1,
    items: tuple[str, ...] | None = None,
) -> RecordReader[Product]:
    """Build a schema-checked RecordReader decoding ``record_type`` via ``from_payload``."""
    return RecordReader(identity, key, lambda payload: from_payload(record_type, payload), schema=schema, items=items)


def dict_reader(
    identity: str,
    key: str,
    *,
    schema: int = 1,
    drop_schema: bool = False,
    items: tuple[str, ...] | None = None,
) -> RecordReader[dict[str, Any]]:
    """Build a schema-checked RecordReader returning a plain payload dict."""
    decode: Callable[[Mapping[str, Any]], dict[str, Any]] = (
        (lambda payload: {name: value for name, value in payload.items() if name != "schema"})
        if drop_schema
        else (lambda payload: dict(payload))
    )
    return RecordReader(identity, key, decode, schema=schema, items=items)


def stage_derivation(
    roots: Sequence[str],
    parameters: Any,
    inputs: Mapping[str, str],
    *,
    policy: NumericalPolicy | None = None,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
    schema: int | None = None,
    code: CodeIdentity | None = None,
) -> Derivation:
    """Build a canonical stage Derivation without cross-importing another stage's records module."""
    return Derivation(
        code_dependency_identity(roots) if code is None else code,
        parameters,
        NumericalPolicy.current() if policy is None else policy,
        dict(inputs),
        tie_reverse=bool(reverse),
        tie_keep=tuple(keep),
        **({} if schema is None else {"schema": schema}),
    )


def manifest_policy_and_ties(manifest: Mapping[str, Any]) -> tuple[NumericalPolicy, TieSettings]:
    """Extract the bound NumericalPolicy and TieSettings from a run manifest."""
    ties = manifest["ties"]
    return (
        NumericalPolicy(**manifest["numerical_policy"]),
        TieSettings(reverse=bool(ties["reverse"]), keep=tuple(ties.get("keep", ()))),
    )


def validated_contig(manifest: Mapping[str, Any], contig: str | None, stage: str) -> str:
    """Enforce consistent InputError for missing or unbound contigs across stage readers."""
    if contig is None:
        raise InputError(f"{stage} reader requires a bound contig")
    contig_set = getattr(manifest, "_contig_set", None)
    if contig_set is not None:
        if contig not in contig_set:
            raise InputError(f"{stage} reader requires a bound contig")
        return contig
    if contig not in manifest.get("contigs", ()):
        raise InputError(f"{stage} reader requires a bound contig")
    return contig


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    """Canonical SHA-256 of ``manifest``, cached in O(1) on deeply immutable frozen manifests (L-37)."""
    if getattr(manifest, "_is_frozen_manifest", False):
        cached = getattr(manifest, "_manifest_digest", None)
        if cached is not None:
            return cached
        digest = json_digest(jsonable(dict(manifest)))
        object.__setattr__(manifest, "_manifest_digest", digest)
        return digest
    return json_digest(jsonable(dict(manifest)))


def require_header(
    file: CheckpointFile,
    key: str,
    identity: str,
    names: tuple[str, ...] = (),
    *,
    schemas: int | tuple[int, ...] = 1,
    context: str = "",
) -> Mapping[str, Any]:
    """Check record identity and schema on small header items without decoding arrays."""
    found = read_items(file, key, identity, tuple(dict.fromkeys(("schema", *names))))
    if found is None:
        prefix = f"{context}: " if context else ""
        raise InvariantError(f"{prefix}missing or incomplete upstream {file.label}:{key}")
    require_schema(found.payload, schemas)
    return found.payload


def record_progress(file: CheckpointFile, key: str, *, stage: str | None = None) -> dict[str, Any]:
    """Status row from container index metadata without decoding arrays."""
    info = file.info(key)
    return {
        "stage": key if stage is None else stage,
        "complete": info is not None,
        **({} if info is None else {"decoded_bytes": info.decoded_bytes}),
    }


def result_reader_if_present[Request: _KeyedRequest](
    file: CheckpointFile,
    key: str,
    build_expected: Callable[[], Request | None],
    *,
    verify_identity: bool = False,
) -> Request | None:
    """Return the expected reader when ``key`` exists in ``file`` (optionally checking its identity header)."""
    if not file.has(key):
        return None
    request = build_expected()
    if request is None:
        return None
    if verify_identity and read_items(file, request.key, request.identity, ("schema",)) is None:
        return None
    return request


def path_inode(path: os.PathLike[str] | str) -> int:
    """Inode of ``path`` or -1 when absent, separating a container recreated at the same path."""
    try:
        return os.stat(path).st_ino
    except OSError:
        return -1


def path_stamp(path: os.PathLike[str] | str) -> tuple[int, int, int, int] | None:
    """(st_dev, st_ino, st_size, st_mtime_ns) of ``path`` or None when absent.

    Detects both container replacement (inode change) and in-place ``CheckpointFile.put`` writes
    (size/mtime change while preserving ``st_ino``).
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def included_contigs(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    """Analysed contigs from ``manifest``, or () when ``manifest`` carries no contig axis."""
    if "contigs" not in manifest:
        return ()
    from ..contracts.contigs import AnalysisContigs

    return AnalysisContigs.from_manifest(manifest).included


def store_binding(
    store: CheckpointStore,
    contig: str | None = None,
    *,
    contigs: Sequence[str] = (),
) -> tuple[Any, ...]:
    """Immutable per-process cache key: root/run realpaths, location, stat stamps and pin_generation."""
    location = getattr(store, "location", None)
    loc_key = (
        None
        if location is None
        else (
            os.path.realpath(str(location.root)),
            location.namespace,
            tuple(location.keys),
            tuple(location.prefixes),
            json_digest(jsonable(dict(location.manifest_fields))),
        )
    )
    run_path = os.path.realpath(str(store.run.path))
    run_stamp = path_stamp(store.run.path)
    contig_stamp: tuple[int, int, int, int] | None = None
    if contig is not None:
        try:
            contig_stamp = path_stamp(store.contig(contig).path)
        except ValueError:
            contig_stamp = None
    contig_stamps: list[tuple[str, tuple[int, int, int, int] | None]] = []
    for name in contigs:
        try:
            stamp = path_stamp(store.contig(name).path)
        except ValueError:
            stamp = None
        contig_stamps.append((name, stamp))
    return (
        os.path.realpath(str(store.root)),
        loc_key,
        run_path,
        run_stamp,
        contig_stamp,
        tuple(contig_stamps),
        pin_generation(),
    )


class DerivationCache[T]:
    """Thread-safe, mutation-proof per-process derivation cache.

    By default active only when ``store.identity._SOURCES_FIXED`` is True so editable readers always
    re-derive; pass ``require_fixed=False`` for pure-header caches keyed on store stat stamps and
    manifest digests. Hashes the manifest canonically (never aliasing caller's mutable dict) and uses
    per-key compute locks so concurrent contig derivations never serialize on one global lock.
    """

    def __init__(self, *, require_fixed: bool = True, maxsize: int = 4096) -> None:
        self._require_fixed = bool(require_fixed)
        self._maxsize = max(1, int(maxsize))
        self._guard = threading.Lock()
        self._values: OrderedDict[tuple[Any, ...], T] = OrderedDict()
        self._locks: dict[tuple[Any, ...], threading.Lock] = {}
        self._generation = 0

    def clear(self) -> None:
        with self._guard:
            self._generation += 1
            self._values.clear()
            self._locks.clear()

    def get_or_compute(
        self,
        store: CheckpointStore,
        manifest: Mapping[str, Any],
        scope: tuple[Any, ...],
        compute: Callable[[], T | None],
        *,
        contig: str | None = None,
        contigs: Sequence[str] = (),
        extra: tuple[Any, ...] = (),
    ) -> T | None:
        if self._require_fixed and not source_identity._SOURCES_FIXED:
            return compute()
        with self._guard:
            gen = self._generation
        key = (
            store_binding(store, contig, contigs=contigs),
            manifest_digest(manifest),
            *scope,
            *extra,
        )
        with self._guard:
            if self._generation != gen:
                return compute()
            if key in self._values:
                self._values.move_to_end(key)
                return self._values[key]
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            with self._guard:
                if self._generation != gen:
                    return compute()
                if key in self._values:
                    self._values.move_to_end(key)
                    return self._values[key]
            value = compute()
            if value is not None:
                with self._guard:
                    if self._generation == gen:
                        self._values[key] = value
                        self._values.move_to_end(key)
                        while len(self._values) > self._maxsize:
                            old_key, _ = self._values.popitem(last=False)
                            old_lock = self._locks.get(old_key)
                            if old_lock is not None and not old_lock.locked():
                                self._locks.pop(old_key, None)
            return value
