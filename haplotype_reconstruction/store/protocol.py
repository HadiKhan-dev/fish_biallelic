"""Publish complete results once and resume only by deterministic derivation identity.

The checked, append-only container (ENG-14/15) uses a random
physical record token is never a scientific upstream identity. A single append binds
payload and derivation. Per-result flock claims disappear on process death, and
completion markers are consequences of record checks, never evidence of completion.
Derivation identity binds contig payloads, code closure and numerical-library policy.
"""

from __future__ import annotations

import fcntl
import hashlib
import math
import os
import platform
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.digest import array_digest, json_digest
from ..core.errors import InputError, InvariantError
from .container import _MAX_KEY_BYTES, CheckpointFile, CheckpointMismatch, RecordInfo
from .identity import CodeIdentity

__all__ = [
    "NumericalPolicy",
    "Derivation",
    "ContigPayload",
    "PublishedRecord",
    "PublicationMetadata",
    "publication_metadata",
    "derivation_identity",
    "payload_identity",
    "bind_payload_identity",
    "cached_payload_identity",
    "publish",
    "publish_many",
    "resume",
    "read_items",
    "open_windows",
    "publish_output",
    "read_output",
    "is_complete",
    "claim",
    "ClaimBusy",
    "mark_complete",
]

_PUBLICATION_SCHEMA = 1
# The payload boundary binds GT fallback/header/drop counts, not input FILTER.
_PAYLOAD_SCHEMA = 2


@dataclass(frozen=True)
class NumericalPolicy:
    """Result-affecting runtime settings and the five required toolchain versions."""

    python: str
    numpy: str
    scipy: str
    numba: str
    llvmlite: str
    disable_intel_svml: bool = True
    threading_layer: str = "omp"
    blas_threads: int = 1
    fastmath: bool = False

    @classmethod
    def current(cls) -> NumericalPolicy:
        """Describe production policy using the installed numerical libraries at the explicit boundary.

        This describes intended settings. The engine verifies/applies them at its
        execution boundary; this method never mutates the process environment.
        """
        import llvmlite
        import numba
        import scipy

        return cls(
            platform.python_version(), np.__version__, scipy.__version__, numba.__version__, llvmlite.__version__
        )


@dataclass(frozen=True)
class Derivation:
    """Everything that determines a result, excluding timings and physical storage IDs.

    ``code`` is a static dependency closure rooted at science, stage adapters, input
    construction and codecs. ``inputs`` uses named upstream derivation/payload hashes,
    not RecordInfo.identity. Bound sample and contig orders belong in parameters.
    ``tie_keep`` names discovery reversals explicitly held at their default.
    """

    code: CodeIdentity
    parameters: Any
    numerical_policy: NumericalPolicy
    inputs: Mapping[str, str]
    tie_reverse: bool = False
    tie_keep: tuple[str, ...] = ()
    schema: int = 1

    @property
    def identity(self) -> str:
        """The stable scientific identity, unchanged by duplicate work or retries."""
        return derivation_identity(self)


def derivation_identity(derivation: Derivation) -> str:
    """Hash a resolved derivation using the single canonical digest encoding."""
    return json_digest(derivation)


@dataclass(frozen=True)
class ContigPayload:
    """Bind the source values inference and export consume for one contig.

    positions: int64[L] bp before site-quality filtering; counts: int32[N,L,2]
    loader AD (missing/negative values contribute zero); ref/alt: length-L alleles.
    sample_ids: length-N canonical identifiers. ad_usable: bool[L], a record-level
    flag from the original AD field, not a positive-depth test. False means AD is
    absent or is HTSlib's single all-negative column.
    gt_types: int8[N,L] called-allele classes (0 HOM_REF, 1 HET, 2 UNKNOWN,
    3 HOM_ALT, 4 one REF, 5 one ALT); only columns with ad_usable=False enter
    the identity. It may be None when all AD records are usable. GT phase/order is not consumed.
    contig_length: header length in bp, or None when unspecified. dropped: the
    loader's per-reason record counts, before site-quality rules.

    Input FILTER is not consumed and has no field here. Export derives FILTER
    from site-quality rules. Identity is independent of filename/compression/strides.
    Source adapters supply this record; they must not infer ad_usable
    from counts, since zero AD is usable and must not trigger GT fallback.
    """

    contig: str
    sample_ids: tuple[str, ...]
    positions: np.ndarray
    ref: tuple[str, ...]
    alt: tuple[str, ...]
    counts: np.ndarray
    ad_usable: np.ndarray
    gt_types: np.ndarray | None
    contig_length: int | None
    dropped: Mapping[str, int]


_DIGEST_CHUNK_BYTES = 16 << 20  # max transient copy when streaming masked/reordered array digests


def _require_plain_dtype(dtype: np.dtype) -> None:
    if dtype.hasobject or dtype.fields is not None or dtype.subdtype is not None or dtype.metadata is not None:
        raise TypeError(f"array_digest requires a plain array dtype, not {dtype!r}")


def _masked_columns_digest(array: Any, mask: np.ndarray) -> str:
    """Exact ``array_digest(array[:, mask])`` without materializing a full fancy-index copy."""
    arr = np.asarray(array)
    if arr.ndim < 2 or mask.ndim != 1 or arr.shape[1] != mask.shape[0]:
        return array_digest(arr[:, mask])
    _require_plain_dtype(arr.dtype)
    if bool(mask.all()):
        return array_digest(arr)
    cols = np.flatnonzero(mask)
    out_shape = (arr.shape[0], len(cols), *arr.shape[2:])
    digest = hashlib.sha256()
    digest.update(arr.dtype.str.encode() + b"\0" + repr(out_shape).encode() + b"\0")
    if arr.shape[0] == 0 or len(cols) == 0 or arr.size == 0:
        return digest.hexdigest()
    cell_bytes = max(1, math.prod(arr.shape[2:]) * arr.dtype.itemsize)
    row_bytes = len(cols) * cell_bytes
    if row_bytes <= _DIGEST_CHUNK_BYTES:
        row_step = max(1, _DIGEST_CHUNK_BYTES // row_bytes)
        for r0 in range(0, arr.shape[0], row_step):
            chunk = np.ascontiguousarray(arr[r0 : r0 + row_step, cols])
            digest.update(memoryview(chunk).cast("B"))
    else:
        col_step = max(1, _DIGEST_CHUNK_BYTES // cell_bytes)
        for r in range(arr.shape[0]):
            row = arr[r]
            for c0 in range(0, len(cols), col_step):
                chunk = np.ascontiguousarray(row[cols[c0 : c0 + col_step]])
                digest.update(memoryview(chunk).cast("B"))
    return digest.hexdigest()


def _ordered_rows_digest(array: Any, row_order: Sequence[int] | np.ndarray | None) -> str:
    """Exact ``array_digest(array[row_order])`` without materializing a full reordered copy."""
    if row_order is None:
        return array_digest(array)
    arr = np.asarray(array)
    order = np.asarray(row_order, dtype=np.int64)
    if arr.ndim == 0 or order.ndim != 1 or len(order) == 0 or arr.size == 0:
        return array_digest(arr[order])
    _require_plain_dtype(arr.dtype)
    out_shape = (len(order), *arr.shape[1:])
    digest = hashlib.sha256()
    digest.update(arr.dtype.str.encode() + b"\0" + repr(out_shape).encode() + b"\0")
    row_bytes = max(1, math.prod(arr.shape[1:]) * arr.dtype.itemsize)
    if row_bytes >= _DIGEST_CHUNK_BYTES:
        for idx in order.tolist():
            row = arr[idx]
            if not row.flags.c_contiguous:
                row = np.ascontiguousarray(row)
            digest.update(memoryview(row).cast("B"))
    else:
        step = max(1, _DIGEST_CHUNK_BYTES // row_bytes)
        for start in range(0, len(order), step):
            chunk = np.ascontiguousarray(arr[order[start : start + step]])
            digest.update(memoryview(chunk).cast("B"))
    return digest.hexdigest()


def payload_identity(payload: ContigPayload, *, counts_order: Sequence[int] | np.ndarray | None = None) -> str:
    """Digest consumed AD, conditional GT, alleles, positions, header length and drops.

    Inputs are not mutated. Raises InputError if the AD availability axis differs
    from positions or fallback GT is missing. Other array shape errors propagate.
    GT at usable AD records is ignored, including records whose AD totals are zero.
    Optional ``counts_order`` digests ``payload.counts[counts_order]`` in bounded row
    chunks without copying the full counts tensor.
    """
    usable = np.asarray(payload.ad_usable, dtype=bool)
    if usable.shape != payload.positions.shape:
        raise InputError(f"AD availability shape {usable.shape} differs from positions {payload.positions.shape}")
    fallback = ~usable
    gt_identity = None
    if np.any(fallback):
        if payload.gt_types is None:
            raise InputError("GT types are required where source AD is unusable")
        gt_identity = _masked_columns_digest(payload.gt_types, fallback)
    return json_digest(
        dict(
            payload_schema=_PAYLOAD_SCHEMA,
            contig=payload.contig,
            sample_ids=payload.sample_ids,
            positions=array_digest(payload.positions),
            ref=payload.ref,
            alt=payload.alt,
            counts=_ordered_rows_digest(payload.counts, counts_order),
            ad_usable=array_digest(usable),
            fallback_gt=gt_identity,
            contig_length=payload.contig_length,
            dropped=payload.dropped,
        )
    )


def bind_payload_identity(file: CheckpointFile, identity: str) -> str:
    """Immutably bind this contig's source payload; a changed payload refuses resume."""
    file.put_once("input/payload", dict(payload_schema=_PAYLOAD_SCHEMA, contig=file.name, identity=identity))
    return identity


def cached_payload_identity(file: CheckpointFile, source: Path, compute: Callable[[], str]) -> str:
    """Reuse a payload digest only while source path, size and mtime_ns match its cache key.

    After a touch or move, ``compute`` re-reads the consumed fields. Equal content
    keeps the immutable binding; different content raises CheckpointMismatch. A
    concurrent source change during the read is refused rather than cached. An older
    payload-schema cache is recomputed; its old immutable binding refuses resume.
    """
    source = Path(source)
    status = source.stat()
    key = dict(
        path=str(source.resolve()),
        size=status.st_size,
        mtime_ns=status.st_mtime_ns,
        ino=status.st_ino,
        ctime_ns=status.st_ctime_ns,
    )
    cache_key = "input/payload-cache"
    if file.has(cache_key):
        cached = file.get(cache_key)
        if (
            cached.get("payload_schema") == _PAYLOAD_SCHEMA
            and cached["source"] == key
            and cached.get("source_dev", status.st_dev) == status.st_dev
        ):
            return bind_payload_identity(file, cached["identity"])
    identity = compute()
    after = source.stat()
    if (status.st_dev, status.st_size, status.st_mtime_ns, status.st_ino, status.st_ctime_ns) != (
        after.st_dev,
        after.st_size,
        after.st_mtime_ns,
        after.st_ino,
        after.st_ctime_ns,
    ):
        raise CheckpointMismatch(f"{source}: source changed while computing payload identity")
    bind_payload_identity(file, identity)
    file.put(cache_key, dict(payload_schema=_PAYLOAD_SCHEMA, source=key, source_dev=status.st_dev, identity=identity))
    return identity


def _ensure_verified(file: CheckpointFile) -> None:
    if hasattr(file, "_ensure_verified"):
        file._ensure_verified()


def bound_payload_identity(file: CheckpointFile) -> str:
    """Read the immutable source binding after checking its schema and contig.

    This control record is created by init, before derived publications exist.
    Missing or incompatible bindings raise CheckpointMismatch; this is not a
    shortcut for reading a scientific product's own derivation envelope.
    """
    _ensure_verified(file)
    info = file.info("input/payload")
    if info is None:
        raise CheckpointMismatch(f"{file.label}: no bound contig payload identity")
    bound = file._read(info, 1)
    if bound.get("payload_schema") != _PAYLOAD_SCHEMA:
        raise CheckpointMismatch(f"{file.label}: unsupported source payload schema {bound.get('payload_schema')!r}")
    if bound.get("contig") != file.name:
        raise CheckpointMismatch(f"{file.label}: source payload contig differs from its container")
    identity = bound.get("identity")
    if not isinstance(identity, str) or not identity:
        raise CheckpointMismatch(f"{file.label}: malformed source payload identity")
    return identity


@dataclass(frozen=True)
class PublishedRecord:
    """A complete decoded product and its scientific identity; physical info is diagnostic."""

    identity: str
    payload: Any
    info: RecordInfo


@dataclass(frozen=True)
class PublicationMetadata:
    """Observed status fields, explicitly not a scientific compatibility certificate."""

    recorded_derivation: str
    fields: Mapping[str, Any]
    info: RecordInfo


def publication_metadata(file: CheckpointFile, key: str, items: tuple[str, ...]) -> PublicationMetadata | None:
    """Read array-free status fields from one committed publication snapshot.

    Missing returns None. Unsupported headers raise CheckpointMismatch; requested
    arrays (including nested arrays) raise TypeError before decoding buffer groups.
    No input mutation. The recorded derivation is diagnostic only: readers and
    resume MUST still provide an independently derived identity to read_items.
    This status boundary validates container/publication structure, not scientific
    compatibility or payload schema; the owning status adapter checks its schema.
    """
    info = file.info(key)
    if info is None:
        return None
    label = f"{file.label}:{key}"
    derivation: list[str] = []

    def check_envelope(record: Any) -> None:
        if (
            not isinstance(record, dict)
            or record.get("publication_schema") != _PUBLICATION_SCHEMA
            or not isinstance(record.get("derivation"), str)
        ):
            raise CheckpointMismatch(f"{label}: not a supported 4.0 publication")
        derivation.append(record["derivation"])

    fields = file._read(info, 1, items=items, path=("payload",), metadata_only=True, check=check_envelope)
    return PublicationMetadata(derivation[0], fields, info)


def _check(envelope: Any, expected: str, label: str) -> None:
    if not isinstance(envelope, dict) or envelope.get("publication_schema") != _PUBLICATION_SCHEMA:
        raise CheckpointMismatch(f"{label}: not a supported 4.0 publication")
    actual = envelope.get("derivation")
    if actual != expected:
        raise CheckpointMismatch(f"{label}: derivation {actual} differs from expected {expected}")


def publish(file: CheckpointFile, key: str, identity: str, payload: Any) -> RecordInfo:
    """Atomically publish payload and derivation; an identical duplicate is a no-op.

    A conflicting derivation raises CheckpointMismatch without changing the file.
    The append lock is also the container's writer lock; successful lock exit waits
    for header durability, including duplicates. Crashes use the container's
    torn-tail recovery. Identical identities promise identical computation,
    so this protocol does not redundantly hash all scientific outputs.
    """
    envelope = dict(publication_schema=_PUBLICATION_SCHEMA, derivation=identity, payload=payload)
    if getattr(file, "_group_commit_enabled", False):
        with file.encode(envelope) as encoded:
            return file._commit_published([(key, identity, encoded)])[0]
    with file.encode(envelope) as encoded, file._append_lock() as (fd, index):
        phys_index = getattr(index, "physical", index)
        with phys_index.lock:
            existing = index.records.get(key)
        if existing is not None:
            envelope = file._read(existing, 1, items=("publication_schema", "derivation"))
            _check(envelope, identity, f"{file.label}:{key}")
            return existing
        return file._append(fd, index, key, encoded, None, None)


def publish_many(file: CheckpointFile, records: Sequence[tuple[str, str, Any]]) -> tuple[RecordInfo, ...]:
    """Atomically publish a batch of ``(key, identity, payload)`` records under one lock and sync.

    All payloads are encoded outside ``_append_lock``. Existing keys are verified before any new
    record is appended: a conflicting derivation (against disk or within the batch itself) raises
    ``CheckpointMismatch`` without changing the file. Matching duplicates are idempotent no-ops,
    and all missing records are appended in input order under one ``flock`` and durable header
    sync.
    """
    entries = tuple(records)
    if not entries:
        return ()
    unique: dict[str, tuple[str, Any]] = {}
    order: list[str] = []
    for key, identity, payload in entries:
        key_bytes = str(key).encode()
        if not key_bytes or len(key_bytes) > _MAX_KEY_BYTES:
            raise ValueError(f"invalid checkpoint record key: {key!r}")
        if key in unique:
            prev_identity, _ = unique[key]
            if prev_identity != identity:
                raise CheckpointMismatch(
                    f"{file.label}:{key}: derivation {prev_identity} differs from expected {identity}"
                )
            continue
        unique[key] = (identity, payload)
        order.append(key)
    use_batch = len(order) > 1 and hasattr(file, "_encode_batch")
    with (file._encode_batch() if use_batch else ExitStack()) as spool_ctx:
        encoded: dict[str, Any] = {}
        for key in order:
            identity, payload = unique[key]
            envelope = dict(publication_schema=_PUBLICATION_SCHEMA, derivation=identity, payload=payload)
            encoded[key] = (
                spool_ctx.encode(envelope) if use_batch else spool_ctx.enter_context(file.encode(envelope))
            )
        if getattr(file, "_group_commit_enabled", False):
            committed = file._commit_published([(key, unique[key][0], encoded[key]) for key in order])
            resolved = dict(zip(order, committed, strict=True))
        else:
            with file._append_lock() as (fd, index):
                resolved = {}
                existing_checks: list[tuple[str, str, RecordInfo]] = []
                to_append: list[tuple[str, Any]] = []
                phys_index = getattr(index, "physical", index)
                with phys_index.lock:
                    for key in order:
                        identity, _payload = unique[key]
                        existing = index.records.get(key)
                        if existing is not None:
                            existing_checks.append((key, identity, existing))
                        else:
                            to_append.append((key, encoded[key]))
                if existing_checks:
                    with open(file.path, "rb") as handle:
                        for key, identity, existing in existing_checks:
                            saved = file._decode(handle, existing, 1, items=("publication_schema", "derivation"))
                            _check(saved, identity, f"{file.label}:{key}")
                            resolved[key] = existing
                if to_append:
                    appended = file._append_many(fd, index, to_append, None, None)
                    for (key, _enc), info in zip(to_append, appended, strict=True):
                        resolved[key] = info
    return tuple(resolved[key] for key, _identity, _payload in entries)


def _verified_source(file: CheckpointFile, reader: Any) -> Any:
    if reader is None or not getattr(reader, "_verified", True):
        _ensure_verified(file)
        return file
    return reader


def resume(file: CheckpointFile, key: str, identity: str, *, reader: Any = None) -> PublishedRecord | None:
    """Load a matching complete product; missing returns None, mismatch raises CheckpointMismatch. ``reader``: a
    CheckpointFile.batch() reader of ``file``, for many reads."""
    source = _verified_source(file, reader)
    info = source.info(key)
    if info is None:
        return None
    envelope = source._read(info, file.nthreads)
    _check(envelope, identity, f"{file.label}:{key}")
    return PublishedRecord(identity, envelope["payload"], info)


def read_items(
    file: CheckpointFile,
    key: str,
    identity: str,
    items: tuple[str, ...],
    *,
    out: Mapping[str, np.ndarray] | None = None,
    reader: Any = None,
    metadata_only: bool = False,
) -> PublishedRecord | None:
    """Read selected stored fields from one identity-checked immutable snapshot.

    Missing records return None; absent fields are omitted. An identity mismatch
    raises CheckpointMismatch before any payload buffer group is decompressed (checked
    on the same metadata decode). ``out`` receives matching selected arrays
    in place; inputs are not mutated. ``reader``: a CheckpointFile.batch() reader of ``file``.
    """
    source = _verified_source(file, reader)
    info = source.info(key)
    if info is None:
        return None
    label = f"{file.label}:{key}"
    payload = source._read(
        info,
        file.nthreads,
        items=items,
        out=out,
        path=("payload",),
        metadata_only=metadata_only,
        check=lambda record: _check(record, identity, label),
    )
    return PublishedRecord(identity, payload, info)


@contextmanager
def open_windows(
    file: CheckpointFile,
    key: str,
    identity: str,
    items: tuple[str, ...],
    *,
    cache_bytes: int | None = None,
) -> Iterator[dict | None]:
    """Yield checked payload windows for this context, or None when the record is absent.

    Mismatch raises before array decoding. Windows retain this record's snapshot
    and raise ValueError on use after exit, even for empty gathers.
    """
    _ensure_verified(file)
    info = file.info(key)
    if info is None:
        yield None
        return
    label = f"{file.label}:{key}"
    with file._open_arrays(
        info,
        items,
        path=("payload",),
        check=lambda record: _check(record, identity, label),
        cache_bytes=cache_bytes,
    ) as reader:
        yield reader.arrays


def publish_output(
    file: CheckpointFile, key: str, identity: str, payload: Any, *, supersede: bool = False
) -> RecordInfo:
    """Publish a derived output, optionally replacing an earlier output's identity.

    Only records first published by this function carry the output capability.
    A scientific record cannot be superseded through this API. Equal identities
    are no-ops; changed identities require explicit supersede=True. The append
    lock keeps comparison and publication atomic; failures preserve prior data.
    """
    envelope = dict(
        publication_schema=_PUBLICATION_SCHEMA, derivation=identity, payload=payload, publication_kind="output"
    )
    with file.encode(envelope) as encoded, file._append_lock() as (fd, index):
        phys_index = getattr(index, "physical", index)
        with phys_index.lock:
            existing = index.records.get(key)
        if existing is not None:
            envelope = file._read(existing, 1, items=("publication_schema", "derivation", "publication_kind"))
            if envelope.get("publication_kind") != "output":
                raise InvariantError(f"{file.label}:{key}: cannot supersede a scientific record")
            _check(envelope, str(envelope.get("derivation")), f"{file.label}:{key}")
            if not supersede or envelope.get("derivation") == identity:
                _check(envelope, identity, f"{file.label}:{key}")
                return existing
        return file._append(fd, index, key, encoded, None, None)


def read_output(file: CheckpointFile, key: str, *, identity: Callable[[Any], str]) -> PublishedRecord | None:
    """Read the latest output snapshot and verify its identity from the decoded payload.

    The output adapter supplies its pure identity function (for example the
    selection digest). This API is for mutable output choices only: scientific
    publications are refused. It never treats the envelope's own identity as
    independent evidence. Schema/kind errors raise InvariantError; a recomputed
    identity mismatch raises CheckpointMismatch. The callback's errors propagate.
    """
    _ensure_verified(file)
    info = file.info(key)
    if info is None:
        return None
    label = f"{file.label}:{key}"
    checked_envelope: list[dict[str, Any]] = []

    def check_output(record: Any) -> None:
        if not isinstance(record, dict) or record.get("publication_kind") != "output":
            raise InvariantError(f"{label}: current-output reader requires an output publication")
        token = record.get("derivation")
        if not isinstance(token, str) or not token:
            raise InvariantError(f"{label}: output derivation must be a nonempty string")
        _check(record, token, label)
        checked_envelope.append({"publication_schema": record["publication_schema"], "derivation": token})

    payload = file._read(info, 1, items=("payload",), check=check_output)["payload"]
    expected = identity(payload)
    _check(checked_envelope[0], expected, label)
    return PublishedRecord(expected, payload, info)


def is_complete(file: CheckpointFile, records: Mapping[str, str]) -> bool:
    """Check every declared record's identity; never read a completion marker as truth (many records: one index
    lookup and one open handle, without copying the full container index)."""
    if not records:
        return True
    _ensure_verified(file)
    if len(records) == 1:
        ((key, expected),) = records.items()
        return _envelope_matches(file, file, key, expected)
    infos = file._lookup_many(records.keys())
    present = [(key, expected, info) for key, expected in records.items() if (info := infos[key]) is not None]
    complete = len(present) == len(records)
    if present:
        with open(file.path, "rb") as handle:
            for key, expected, info in present:
                envelope = file._decode(handle, info, 1, items=("publication_schema", "derivation"))
                _check(envelope, expected, f"{file.label}:{key}")
    return complete


def _envelope_matches(file: CheckpointFile, source: Any, key: str, expected: str) -> bool:
    info = source.info(key)
    if info is None:
        return False
    envelope = source._read(info, 1, items=("publication_schema", "derivation"))
    _check(envelope, expected, f"{file.label}:{key}")
    return True


_DIRECTORY_CHECKS = 5  # status checks of an existing directory before a failure is believed


def _ensure_directory(path: Path) -> None:
    """mkdir -p for a directory many processes create at once.

    pathlib's exist_ok re-raises EEXIST when its follow-up status check fails, and on a shared filesystem under a
    burst of metadata requests that check can fail for an existing directory. The entry's existence is then
    confirmed by its own status, retried briefly, before the error is raised.
    """
    import stat
    import time

    try:
        path.mkdir(parents=True, exist_ok=True)
        return
    except FileExistsError as error:
        failure = error
    for attempt in range(_DIRECTORY_CHECKS):
        try:
            if stat.S_ISDIR(os.stat(path).st_mode):
                return
            break  # a non-directory entry: a real error
        except OSError:
            time.sleep(0.05 * (attempt + 1))
    raise failure


class ClaimBusy(Exception):
    """A non-blocking record claim is held by a live competing process."""


def _acquire_claim_handle(lock: Path, file: CheckpointFile, key: str, identity: str, *, blocking: bool):
    """Acquire LOCK_EX on the live inode currently at ``lock``, or return None if the record completed."""
    while True:
        handle = lock.open("a+b")
        locked = False
        try:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
                locked = True
            except BlockingIOError:
                raise ClaimBusy(f"{file.label}:{key}") from None
            fd_stat = os.fstat(handle.fileno())
            try:
                path_stat = os.stat(lock)
            except FileNotFoundError:
                path_stat = None
            if path_stat is not None and (fd_stat.st_dev, fd_stat.st_ino) == (path_stat.st_dev, path_stat.st_ino):
                return handle, fd_stat
        except BaseException:
            if locked:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()
            raise
        # The inode we locked was unlinked while we waited; release it and check if the winner published.
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()
        if hasattr(file, "_refresh_reads"):
            file._refresh_reads()
        if is_complete(file, {key: identity}):
            return None


@contextmanager
def claim(file: CheckpointFile, key: str, identity: str, *, blocking: bool = True) -> Iterator[bool]:
    """Claim one result; yield whether it needs computation.

    With blocking=False, a held incomplete record raises ClaimBusy immediately.
    Completed records still yield False and identity mismatches still raise.

    The kernel releases flock on process death. Acquisition re-stats ``lock`` after
    ``flock`` to confirm it holds the live path inode (retrying if unlinked while
    waiting), and refreshes the container from data reads (defeating lagging ``st_size``
    on parallel filesystems) before deciding completion. Once complete, the holder
    unlinks ``lock`` only if the path still resolves to its own locked inode, so a live
    competitor's claim target is never unlinked. Lock files hold no completion state.
    """
    if is_complete(file, {key: identity}):
        yield False
        return
    path = Path(file.path)
    _ensure_directory(path.parent)
    lock_key = file.physical_key(key) if hasattr(file, "physical_key") else key
    lock = path.with_name(f".{path.name}.{json_digest(lock_key)}.claim")
    acquired = _acquire_claim_handle(lock, file, key, identity, blocking=blocking)
    if acquired is None:
        yield False
        return
    handle, fd_stat = acquired
    completed = False
    needed = True
    try:
        if hasattr(file, "_refresh_reads"):
            file._refresh_reads()
        needed = not is_complete(file, {key: identity})
        yield needed
        completed = True
    finally:
        try:
            if completed and (not needed or is_complete(file, {key: identity})):
                try:
                    path_stat = os.stat(lock)
                except FileNotFoundError:
                    path_stat = None
                if path_stat is not None and (fd_stat.st_dev, fd_stat.st_ino) == (
                    path_stat.st_dev,
                    path_stat.st_ino,
                ):
                    lock.unlink(missing_ok=True)
        finally:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()


def mark_complete(
    file: CheckpointFile, step: str, records: Mapping[str, str], *, marker_path: Path | None = None
) -> None:
    """Derive completion from matching records, then publish optional workflow marker last.

    Rerunning after a crash between record and marker recreates the marker without
    recomputing. Missing records raise InvariantError. Existing conflicting records
    raise CheckpointMismatch before any marker is written.
    """
    if not records or not is_complete(file, records):
        raise InvariantError(f"{file.label}: cannot mark {step} complete before its records exist")
    file.put_once(f"complete/{step}", dict(records=dict(records)))
    from .status_index import save_index

    save_index(file)
    if marker_path is not None:
        marker_path = Path(marker_path)
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{marker_path.name}.", dir=marker_path.parent)
        try:
            with os.fdopen(fd, "w") as handle:
                handle.write(json_digest(records) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, marker_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
