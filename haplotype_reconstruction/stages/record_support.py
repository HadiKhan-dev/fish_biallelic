"""Pure-leaf record, reader, derivation, and thread-safe cache helpers for stage records modules.

Imports ONLY contracts, core, and store (zero engine.*, zero science.*, zero sibling stages.*),
so adopting these helpers never enlarges a stage's code-dependency closure or leaks engine/science
modules into record boundaries.
"""

from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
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
    "has_contig",
    "validated_contig",
    "require_header",
    "record_progress",
    "result_reader_if_present",
    "path_inode",
    "path_dev_ino",
    "path_stamp",
    "analysis_contigs",
    "included_contigs",
    "included_contig_set",
    "stamp_contigs",
    "contigs_stamp",
    "stamp_scope",
    "scoped_callable",
    "scoped_map",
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


def has_contig(manifest: Mapping[str, Any], contig: str | None) -> bool:
    """True when ``contig`` is bound in ``manifest['contigs']``, using ``_contig_set`` in O(1) when available."""
    if contig is None:
        return False
    contig_set = getattr(manifest, "_contig_set", None)
    if contig_set is not None:
        return contig in contig_set
    if getattr(manifest, "_is_frozen_manifest", False):
        built = frozenset(manifest.get("contigs", ()))
        object.__setattr__(manifest, "_contig_set", built)
        return contig in built
    return contig in manifest.get("contigs", ())


def validated_contig(manifest: Mapping[str, Any], contig: str | None, stage: str) -> str:
    """Enforce consistent InputError for missing or unbound contigs across stage readers."""
    if contig is None or not has_contig(manifest, contig):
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


def path_dev_ino(path: os.PathLike[str] | str) -> tuple[int, int] | None:
    """(st_dev, st_ino) of ``path`` or None when absent (immune to append-only size/mtime churn)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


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


def analysis_contigs(manifest: Mapping[str, Any]):
    """Cached ``AnalysisContigs`` view on deeply immutable frozen manifests."""
    from ..contracts.contigs import AnalysisContigs

    if getattr(manifest, "_is_frozen_manifest", False):
        cached = getattr(manifest, "_analysis_contigs", None)
        if cached is not None:
            return cached
        parsed = AnalysisContigs.from_manifest(manifest)
        object.__setattr__(manifest, "_analysis_contigs", parsed)
        return parsed
    return AnalysisContigs.from_manifest(manifest)


def included_contigs(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    """Analysed contigs from ``manifest``, or () when ``manifest`` carries no contig axis."""
    if "contigs" not in manifest:
        return ()
    return tuple(analysis_contigs(manifest).included)


def included_contig_set(manifest: Mapping[str, Any]) -> frozenset[str]:
    """Frozenset of analysed contigs from ``manifest``, cached in O(1) on frozen manifests."""
    if "contigs" not in manifest:
        return frozenset()
    if getattr(manifest, "_is_frozen_manifest", False):
        cached = getattr(manifest, "_included_contig_set", None)
        if cached is not None:
            return cached
        built = frozenset(included_contigs(manifest))
        object.__setattr__(manifest, "_included_contig_set", built)
        return built
    return frozenset(included_contigs(manifest))


def stamp_contigs(manifest: Mapping[str, Any], *, include_excluded: bool = False) -> tuple[str, ...]:
    """Contigs whose containers bind a derivation (all manifest contigs when ``include_excluded``)."""
    if "contigs" not in manifest:
        return ()
    if include_excluded:
        raw = manifest["contigs"]
        return raw if isinstance(raw, tuple) else tuple(raw)
    return included_contigs(manifest)


class _StampScope:
    """Thread-safe memo of container stamps and realpaths across one read batch (prevents O(C^2) stat storms)."""

    __slots__ = ("lock", "realpaths", "stamps", "digests")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.realpaths: dict[str, str] = {}
        self.stamps: dict[tuple[Any, ...], Any] = {}
        # Hold a strong reference to the tuple alongside its digest so id(contigs) cannot be recycled in-scope.
        self.digests: dict[tuple[Any, ...], tuple[tuple[str, ...], bytes]] = {}


_STAMP_SCOPE: ContextVar[_StampScope | None] = ContextVar("haplotype_reconstruction_stamp_scope", default=None)
_MISSING = object()


@contextmanager
def stamp_scope() -> Iterator[None]:
    """Reuse per-file stat/key stamps and contig-set digests within a single logical batch (re-entrant)."""
    if _STAMP_SCOPE.get() is not None:
        yield
        return
    token = _STAMP_SCOPE.set(_StampScope())
    try:
        yield
    finally:
        _STAMP_SCOPE.reset(token)


def scoped_callable[T](fn: Callable[..., T]) -> Callable[..., T]:
    """Propagate the active ``stamp_scope()`` into a worker callable executed on another thread."""
    scope = _STAMP_SCOPE.get()
    if scope is None:
        return fn

    def _wrapped(*args: Any, **kwargs: Any) -> T:
        token = _STAMP_SCOPE.set(scope)
        try:
            return fn(*args, **kwargs)
        finally:
            _STAMP_SCOPE.reset(token)

    return _wrapped


def scoped_map[T](fn: Callable[[Any], T], items: Iterable[Any]) -> list[T]:
    """``core.concurrency.threaded_each`` while propagating the active ``stamp_scope()`` to worker threads."""
    from ..core.concurrency import threaded_each

    return threaded_each(scoped_callable(fn), items)


def _cached_realpath(raw: str, scope: _StampScope | None) -> str:
    if scope is None:
        return os.path.realpath(raw)
    with scope.lock:
        found = scope.realpaths.get(raw)
    if found is not None:
        return found
    resolved = os.path.realpath(raw)
    with scope.lock:
        scope.realpaths[raw] = resolved
    return resolved


def _info_token(info: Any) -> str | None:
    if info is None:
        return None
    ident = getattr(info, "identity", None)
    if ident is not None:
        return str(ident)
    return str(info.seq)


def _file_stamp_uncached(file: Any, *, immutable: bool, keys: tuple[str, ...]) -> tuple[Any, ...] | None:
    path = getattr(file, "path", None)
    if path is None:
        return None
    if keys:
        dev_ino = path_dev_ino(path)
        if dev_ino is None:
            return None
        lookup_many = getattr(file, "_lookup_many", None)
        try:
            if callable(lookup_many):
                infos = lookup_many(keys)
                tokens = tuple(_info_token(infos.get(k)) for k in keys)
                return (*dev_ino, *tokens)
            info_fn = getattr(file, "info", None)
            if callable(info_fn):
                tokens = tuple(_info_token(info_fn(k)) for k in keys)
                return (*dev_ino, *tokens)
        except (OSError, AttributeError, TypeError, ValueError):
            return path_stamp(path)
        return path_stamp(path)
    return path_dev_ino(path) if immutable else path_stamp(path)


def _file_stamp(
    file: Any,
    *,
    immutable: bool,
    keys: tuple[str, ...],
    scope: _StampScope | None,
    loc_key: Any = None,
) -> tuple[Any, ...] | None:
    if scope is None:
        return _file_stamp_uncached(file, immutable=immutable, keys=keys)
    path = getattr(file, "path", None)
    if path is None:
        return None
    cache_key = (str(path), loc_key, immutable, keys)
    with scope.lock:
        found = scope.stamps.get(cache_key, _MISSING)
    if found is not _MISSING:
        return found
    stamp = _file_stamp_uncached(file, immutable=immutable, keys=keys)
    with scope.lock:
        scope.stamps[cache_key] = stamp
    return stamp


def _location_key(store: CheckpointStore, scope: _StampScope | None) -> tuple[Any, ...] | None:
    location = getattr(store, "location", None)
    if location is None:
        return None
    return (
        _cached_realpath(str(location.root), scope),
        location.namespace,
        tuple(location.keys),
        tuple(location.prefixes),
        json_digest(jsonable(dict(location.manifest_fields))),
    )


def _update_stamp_hash(hasher: Any, name: str, stamp: tuple[Any, ...] | None) -> None:
    raw_name = name.encode("utf-8", "surrogateescape")
    hasher.update(len(raw_name).to_bytes(4, "little"))
    hasher.update(raw_name)
    if stamp is None:
        hasher.update(b"0")
        return
    hasher.update(b"1")
    hasher.update(len(stamp).to_bytes(4, "little"))
    for item in stamp:
        if item is None:
            hasher.update(b"N")
        elif isinstance(item, int):
            raw = str(item).encode("ascii")
            hasher.update(b"I")
            hasher.update(len(raw).to_bytes(4, "little"))
            hasher.update(raw)
        else:
            raw = str(item).encode("utf-8", "surrogateescape")
            hasher.update(b"S")
            hasher.update(len(raw).to_bytes(4, "little"))
            hasher.update(raw)


def contigs_stamp(
    store: CheckpointStore,
    contigs: Sequence[str],
    *,
    immutable: bool = False,
    contig_keys: Sequence[str] = (),
) -> bytes:
    """Fixed 32-byte BLAKE2b digest of per-contig container stamps (``b''`` when ``contigs`` is empty)."""
    if not contigs:
        return b""
    keys = tuple(contig_keys)
    scope = _STAMP_SCOPE.get()
    loc_key = _location_key(store, scope) if scope is not None else None
    digest_key: tuple[Any, ...] | None = None
    if scope is not None and isinstance(contigs, tuple):
        root_real = _cached_realpath(str(store.root), scope)
        digest_key = (root_real, loc_key, id(contigs), immutable, keys)
        with scope.lock:
            hit = scope.digests.get(digest_key)
        if hit is not None:
            return hit[1]
    hasher = hashlib.blake2b(digest_size=32)
    hasher.update(len(contigs).to_bytes(8, "little"))
    for name in contigs:
        try:
            file = store.contig(name)
            stamp = _file_stamp(file, immutable=immutable, keys=keys, scope=scope, loc_key=loc_key)
        except ValueError:
            stamp = None
        _update_stamp_hash(hasher, name, stamp)
    digest = hasher.digest()
    if digest_key is not None and scope is not None:
        assert isinstance(contigs, tuple)
        with scope.lock:
            scope.digests[digest_key] = (contigs, digest)
    return digest


def store_binding(
    store: CheckpointStore,
    contig: str | None = None,
    *,
    contigs: Sequence[str] = (),
    immutable: bool = False,
    run_keys: Sequence[str] = (),
    contig_keys: Sequence[str] = (),
    include_run: bool = True,
) -> tuple[Any, ...]:
    """Immutable per-process cache key: root/run realpaths, location, stat/key stamps and pin_generation.

    Pass ``run_keys`` / ``contig_keys`` to bind ``(st_dev, st_ino, *RecordInfo.identity)`` for the exact
    upstream records consumed (immune to unrelated append-only writes while still invalidating on in-place
    rewrites or container replacement). Pass ``immutable=True`` (without keys) to bind ``(st_dev, st_ino)``
    alone. ``contigs`` is folded into a fixed 32-byte BLAKE2b digest so cache keys stay O(1) in C.
    """
    scope = _STAMP_SCOPE.get()
    root_real = _cached_realpath(str(store.root), scope)
    loc_key = _location_key(store, scope)
    r_keys = tuple(run_keys)
    c_keys = tuple(contig_keys)
    run_path: str | None = None
    run_stamp: tuple[Any, ...] | None = None
    if include_run:
        run_file = store.run
        run_raw = getattr(run_file, "path", None)
        if run_raw is not None:
            run_path = _cached_realpath(str(run_raw), scope)
            run_stamp = _file_stamp(run_file, immutable=immutable, keys=r_keys, scope=scope, loc_key=loc_key)
    contig_stamp: tuple[Any, ...] | None = None
    if contig is not None:
        try:
            contig_stamp = _file_stamp(
                store.contig(contig), immutable=immutable, keys=c_keys, scope=scope, loc_key=loc_key
            )
        except ValueError:
            contig_stamp = None
    contig_digest = contigs_stamp(store, contigs, immutable=immutable, contig_keys=c_keys)
    return (
        root_real,
        loc_key,
        run_path,
        run_stamp,
        contig_stamp,
        contig_digest,
        pin_generation(),
    )


class DerivationCache[T]:
    """Thread-safe, mutation-proof per-process derivation cache.

    By default active only when ``store.identity._SOURCES_FIXED`` is True so editable readers always
    re-derive; pass ``require_fixed=False`` for pure-header caches keyed on store stat stamps and
    manifest digests. Hashes the manifest canonically (never aliasing caller's mutable dict) and uses
    reference-counted per-key compute locks so concurrent contig derivations never serialize on one
    global lock and finished/failed/None/evicted keys leave zero entries in ``_locks``.
    """

    def __init__(self, *, require_fixed: bool = True, maxsize: int = 4096) -> None:
        self._require_fixed = bool(require_fixed)
        self._maxsize = max(1, int(maxsize))
        self._guard = threading.Lock()
        self._values: OrderedDict[tuple[Any, ...], T] = OrderedDict()
        # key -> [lock, active_waiters]; entry is removed as soon as the last waiter exits.
        self._locks: dict[tuple[Any, ...], list[Any]] = {}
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
        immutable: bool = False,
        run_keys: Sequence[str] = (),
        contig_keys: Sequence[str] = (),
        include_run: bool = True,
    ) -> T | None:
        if self._require_fixed and not source_identity._SOURCES_FIXED:
            return compute()
        with self._guard:
            gen = self._generation
        key = (
            store_binding(
                store,
                contig,
                contigs=contigs,
                immutable=immutable,
                run_keys=run_keys,
                contig_keys=contig_keys,
                include_run=include_run,
            ),
            manifest_digest(manifest),
            *scope,
            *extra,
        )
        stale = False
        entry: list[Any] | None = None
        with self._guard:
            if self._generation != gen:
                stale = True
            elif key in self._values:
                self._values.move_to_end(key)
                return self._values[key]
            else:
                entry = self._locks.get(key)
                if entry is None:
                    entry = [threading.Lock(), 0]
                    self._locks[key] = entry
                entry[1] += 1
        if stale:
            return compute()
        assert entry is not None
        try:
            with entry[0]:
                with self._guard:
                    if self._generation != gen:
                        stale = True
                    elif key in self._values:
                        self._values.move_to_end(key)
                        return self._values[key]
                if not stale:
                    value = compute()
                    if value is not None:
                        with self._guard:
                            if self._generation == gen:
                                self._values[key] = value
                                self._values.move_to_end(key)
                                while len(self._values) > self._maxsize:
                                    self._values.popitem(last=False)
                    return value
        finally:
            with self._guard:
                entry[1] -= 1
                if entry[1] == 0 and self._locks.get(key) is entry:
                    del self._locks[key]
        return compute()
