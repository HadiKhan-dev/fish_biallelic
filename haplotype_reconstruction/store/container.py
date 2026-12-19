"""Append-only checkpoint containers (container format 2).

A container is one file holding a sequence of immutable records, each a key and one encoded payload
(store.codec). Committed bytes are never modified: a newer record supersedes an older one with the same key
(the latest complete record wins). Layout: a file header (magic, format version, kind, name, file identity, CRC),
then single records of

    header   magic (HRCKREC2), sequence, written time, stored and decoded payload bytes, payload layout,
             record identity, key, header CRC
    payload  store.codec payload
    trailer  magic (HRCKEND2), sequence, record length, header CRC, whole-record CRC, trailer CRC

or atomic multi-record batch records (for multi-item ``put_many`` and group commit) of

    header   magic (HRCKBAT2), base sequence, written time, total stored bytes, TOC offset, item count,
             TOC CRC, header CRC (fixed 52 bytes)
    payload  concatenated store.codec payloads for all M items, followed by a CRC-checked TOC table
    trailer  magic (HRCKEND2), final sequence (base + M - 1), record length, header CRC, whole-record CRC,
             trailer CRC

A single or batch record is valid only once its header, payload (and TOC), and trailer are complete and pass
both structural and whole-record CRC32 verification. Under the single-``fdatasync`` commit rule, a truncated
suffix with a missing or CRC-invalid header or trailer is ignored by readers and truncated (with one warning)
by the next writer before appending. A record whose header and trailer are both intact and CRC-valid but
whose payload or TOC CRC fails is rejected with ``ValueError`` rather than silently truncated (prioritising
corruption detection over discarding an out-of-order pre-``fdatasync`` write where header and trailer
persisted before an interior payload block; lockless readers retry once after a shared ``flock`` handshake
in case a concurrent multi-RPC filesystem write was observed mid-flight).

Appends are serialised by a per-process thread lock plus ``flock`` on the file (coherent across nodes on a shared
filesystem whose locks are cluster-wide), so threads, processes and nodes may append to one file. Inside the lock a
writer refreshes its index to the end of data as reads see it (a size attribute may lag another node's append),
truncates a torn tail, and writes its pre-encoded, pre-checksummed record or batch sequentially (single ``pwritev``
for in-memory payloads) followed by a single ``fdatasync`` before the append lock and ``flock`` are released and
before the in-process index is updated. Every publisher waits for a sync covering its record before returning.
Readers take no lock: they index complete, CRC-verified records only and refresh incrementally from the last
indexed end. Graph workers in one worker group share a CRC-verified immutable prefix length under
a private scratch lock, never a status snapshot. The record index itself stays process-local.
"""

from __future__ import annotations

import fcntl
import io
import json
import os
import struct
import tempfile
import threading
import time
import warnings
import zlib
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from . import codec
from .identity import canonical_json

CONTAINER_VERSION = 2

CONTAINER_KINDS = ("run", "contig")

# File header: magic, format version, kind, file identity, name length; then the UTF-8 name and a CRC32 of
# everything before it.
_FILE_MAGIC = b"HRCKFILE"
_FILE_HEADER = struct.Struct("<8sHB16sH")

# Record header: magic, sequence, written (UNIX seconds), stored payload bytes, decoded bytes, metadata offset
# (from the payload start), buffer count, record identity, key length; then the UTF-8 key and a CRC32.
_RECORD_MAGIC = b"HRCKREC2"
_RECORD = struct.Struct("<8sQdQQQQ16sH")

# Batch record header (atomic multi-record appends): magic, base sequence, written (UNIX seconds), total stored
# bytes (all item payloads + TOC), TOC offset from batch payload start, item count (>= 2), TOC CRC32; then a
# header CRC32 (fixed 52 bytes total).
_BATCH_MAGIC = b"HRCKBAT2"
_BATCH = struct.Struct("<8sQdQQII")
# Batch TOC entry: payload offset relative to batch payload start, stored bytes, decoded bytes, metadata offset
# (from item payload start), buffer count, record identity, key length; then the UTF-8 key.
_BATCH_ITEM = struct.Struct("<QQQQQ16sH")

# Trailer: magic, sequence (record seq or batch last seq), record length, header CRC, whole-record CRC32
# (covering header + header CRC + payload [+ TOC]); then its own CRC32.
_TRAILER_MAGIC = b"HRCKEND2"
_TRAILER = struct.Struct("<8sQQII")

_U32 = struct.Struct("<I")
_BATCH_HEADER_SIZE = _BATCH.size + _U32.size
_TRAILER_SIZE = _TRAILER.size + _U32.size
_CRC_CHUNK = 256 << 10
_SC_IOV_MAX = (
    os.sysconf("SC_IOV_MAX")
    if hasattr(os, "sysconf") and "SC_IOV_MAX" in os.sysconf_names
    else 1024
)
_IOV_MAX = min(1024, _SC_IOV_MAX) if _SC_IOV_MAX > 0 else 1024

# Positional reads while indexing start small and double up to the cap while records are tightly packed;
# jumping across payloads larger than _SCAN_GROW_AHEAD resets to the small window so scans avoid pulling
# megabytes of compressed payloads into Python bytes.
_SCAN_WINDOW = 8 << 10
_SCAN_WINDOW_MAX = 64 << 10
_SCAN_GROW_AHEAD = 16 << 10
_DATA_END_CHUNK = 64 << 10

_MAX_KEY_BYTES = 0xFFFF

# Cross-process / multi-thread group commit under lock contention (requests <= 4 MiB, swept batch <= 32 MiB).
_GC_REQ_MAGIC = b"HRCKREQ1"
_GC_MAX_REQ_BYTES = 4 << 20
_GC_MAX_BATCH_BYTES = 32 << 20


class CheckpointMismatch(RuntimeError):
    """A bound record (put_once / bind_identity) differs from the value this run would bind."""


_SPOOL_BYTES = 64 << 20  # an encoded record stays in memory up to this size before it spills to a temporary file
_COPY_BYTES = 16 << 20


_CRC32_POWERS: tuple[tuple[int, ...], ...] = ()


def _gf2_matrix_times(mat: list[int] | tuple[int, ...], vec: int) -> int:
    acc = 0
    i = 0
    while vec:
        if vec & 1:
            acc ^= mat[i]
        vec >>= 1
        i += 1
    return acc


def _crc32_combine(crc1: int, crc2: int, len2: int) -> int:
    """Return crc32(a + b) from crc32(a), crc32(b) and len(b) without re-reading ``a`` or ``b``."""
    global _CRC32_POWERS
    if len2 <= 0:
        return crc1 & 0xFFFFFFFF
    powers = _CRC32_POWERS
    if not powers:
        mat = [0xEDB88320] + [1 << i for i in range(31)]
        for _ in range(3):
            mat = [_gf2_matrix_times(mat, row) for row in mat]
        built: list[tuple[int, ...]] = []
        for _ in range(62):
            built.append(tuple(mat))
            mat = [_gf2_matrix_times(mat, row) for row in mat]
        powers = _CRC32_POWERS = tuple(built)
    bit = 0
    while len2:
        if len2 & 1:
            crc1 = _gf2_matrix_times(powers[bit], crc1)
        len2 >>= 1
        bit += 1
    return (crc1 ^ crc2) & 0xFFFFFFFF


def _spool_crc(spool: Any) -> tuple[int, int]:
    """Return ``(stored_bytes, crc32)`` for an encoded ``SpooledTemporaryFile`` or ``BytesIO``."""
    if not getattr(spool, "_rolled", False):
        raw = getattr(spool, "_file", spool)
        with raw.getbuffer() as view:
            return len(view), zlib.crc32(view)
    spool.seek(0)
    total = 0
    crc = 0
    while chunk := spool.read(_CRC_CHUNK):
        total += len(chunk)
        crc = zlib.crc32(chunk, crc)
    return total, crc


def _crc32_range(window: _Window, offset: int, count: int, crc: int = 0) -> int | None:
    """Return CRC32 over ``[offset, offset + count)`` seeded with ``crc``, or None on unexpected EOF."""
    if count == 0:
        return crc if offset <= window.size else None
    if offset + count > window.size:
        return None
    rel = offset - window.start
    if rel >= 0 and rel + count <= len(window.data):
        with memoryview(window.data) as view:
            return zlib.crc32(view[rel : rel + count], crc)
    pos = offset
    remaining = count
    while remaining:
        chunk = os.pread(window.fd, min(_CRC_CHUNK, remaining), pos)
        if not chunk:
            return None
        crc = zlib.crc32(chunk, crc)
        pos += len(chunk)
        remaining -= len(chunk)
    return crc


@dataclass
class Encoded:
    """A record payload encoded and checksummed before the append lock (CheckpointFile.encode)."""

    spool: Any
    metadata_offset: int
    n_buffers: int
    decoded: int
    stored_bytes: int = 0
    crc: int = 0

    def __enter__(self) -> Encoded:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.spool.close()


class _SpoolSlice:
    """Read-only slice over a shared batch spill file (matches a rolled SpooledTemporaryFile)."""

    __slots__ = ("_handle", "_start", "_length", "_pos")
    _rolled = True

    def __init__(self, handle: Any, start: int, length: int) -> None:
        self._handle = handle
        self._start = start
        self._length = length
        self._pos = 0

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            target = offset
        elif whence == os.SEEK_CUR:
            target = self._pos + offset
        elif whence == os.SEEK_END:
            target = self._length + offset
        else:
            raise ValueError(f"unsupported whence: {whence!r}")
        if target < 0:
            raise ValueError("negative seek position")
        self._pos = min(target, self._length)
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        remaining = self._length - self._pos
        if remaining <= 0:
            return b""
        count = remaining if size is None or size < 0 else min(size, remaining)
        self._handle.seek(self._start + self._pos)
        data = self._handle.read(count)
        self._pos += len(data)
        return data

    def close(self) -> None:
        pass


class _RelativeWriter:
    """Append view at an offset inside a shared batch spill file, tracking relative length and CRC32."""

    __slots__ = ("_handle", "written", "crc")

    def __init__(self, handle: Any, start: int) -> None:
        self._handle = handle
        self._handle.seek(start)
        self.written = 0
        self.crc = 0

    def write(self, data: Any) -> int:
        if not data:
            return 0
        self.crc = zlib.crc32(data, self.crc)
        count = self._handle.write(data)
        self.written += count
        return count

    def tell(self) -> int:
        return self.written


class _BatchSpool:
    """Encode a batch with cumulative in-memory spool bytes capped at ``_SPOOL_BYTES`` and <= 1 spill FD."""

    def __init__(self, file: CheckpointFile, *, nthreads=None, clevel=None, budget: int | None = None) -> None:
        self._nthreads = codec.cpu_threads(file.nthreads if nthreads is None else nthreads)
        self._clevel = file.clevel if clevel is None else int(clevel)
        self._remaining = max(0, int(_SPOOL_BYTES if budget is None else budget))
        self._spill: Any = None
        self._spill_end = 0
        self._mem_spools: list[Any] = []

    def __enter__(self) -> _BatchSpool:
        return self

    def _ensure_spill(self) -> Any:
        if self._spill is None:
            self._spill = tempfile.TemporaryFile(mode="w+b")
        return self._spill

    def encode(self, payload: Any) -> Encoded:
        if isinstance(payload, Encoded):
            return payload
        if self._remaining > 0:
            spool = tempfile.SpooledTemporaryFile(max_size=self._remaining, mode="w+b")
            try:
                metadata_offset, n_buffers, decoded = codec.encode(spool, payload, self._nthreads, self._clevel)
                stored_bytes, crc = _spool_crc(spool)
            except BaseException:
                spool.close()
                raise
            if not getattr(spool, "_rolled", False):
                self._remaining = max(0, self._remaining - stored_bytes)
                self._mem_spools.append(spool)
                return Encoded(spool, metadata_offset, n_buffers, decoded, stored_bytes, crc)
            # Consolidate rolled records into one shared spill file so M-item batches never open M FDs.
            try:
                spill = self._ensure_spill()
                start = self._spill_end
                spill.seek(start)
                spool.seek(0)
                while chunk := spool.read(_COPY_BYTES):
                    spill.write(chunk)
                self._spill_end = start + stored_bytes
                self._remaining = 0
            finally:
                spool.close()
            return Encoded(
                _SpoolSlice(spill, start, stored_bytes), metadata_offset, n_buffers, decoded, stored_bytes, crc
            )
        spill = self._ensure_spill()
        start = self._spill_end
        writer = _RelativeWriter(spill, start)
        metadata_offset, n_buffers, decoded = codec.encode(writer, payload, self._nthreads, self._clevel)
        self._spill_end = start + writer.written
        return Encoded(
            _SpoolSlice(spill, start, writer.written), metadata_offset, n_buffers, decoded, writer.written, writer.crc
        )

    def __exit__(self, *exc: Any) -> None:
        spools = self._mem_spools
        self._mem_spools = []
        spill = self._spill
        self._spill = None
        for spool in spools:
            try:
                spool.close()
            except OSError:
                pass
        if spill is not None:
            try:
                spill.close()
            except OSError:
                pass


class RecordInfo:
    """Index entry of one committed record; reading it needs no payload access.

    ``identity`` (32 hex digits) is unique to this committed record (a rewrite, even with the same content, gets
    a new one). It is a physical storage token only; store.protocol carries the deterministic derivation used
    downstream. ``decoded_bytes`` counts decoded array buffers plus pickle metadata, not the peak memory of a
    consumer. ``written_utc`` is formatted lazily from the raw UNIX timestamp to keep container scans fast.
    """

    __slots__ = (
        "key",
        "seq",
        "offset",
        "stored_bytes",
        "decoded_bytes",
        "_written",
        "identity",
        "payload_offset",
        "metadata_offset",
        "n_buffers",
    )

    def __init__(
        self,
        key: str,
        seq: int,
        offset: int,
        stored_bytes: int,
        decoded_bytes: int,
        written_utc: str | float,
        identity: str,
        payload_offset: int,
        metadata_offset: int,
        n_buffers: int,
    ) -> None:
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "seq", seq)
        object.__setattr__(self, "offset", offset)
        object.__setattr__(self, "stored_bytes", stored_bytes)
        object.__setattr__(self, "decoded_bytes", decoded_bytes)
        object.__setattr__(self, "_written", written_utc)
        object.__setattr__(self, "identity", identity)
        object.__setattr__(self, "payload_offset", payload_offset)
        object.__setattr__(self, "metadata_offset", metadata_offset)
        object.__setattr__(self, "n_buffers", n_buffers)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"cannot delete field {name!r}")

    @property
    def written_utc(self) -> str:
        written = self._written
        return written if isinstance(written, str) else _utc(written)

    @property
    def written_timestamp(self) -> float:
        written = self._written
        if isinstance(written, (int, float)):
            return float(written)
        parsed = datetime.fromisoformat(written)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()

    @property
    def payload_end(self) -> int:
        return self.payload_offset + self.stored_bytes

    def _to_row(self) -> list[Any]:
        return [
            self.key,
            self.seq,
            self.offset,
            self.stored_bytes,
            self.decoded_bytes,
            self.written_utc,
            self.identity,
            self.payload_offset,
            self.metadata_offset,
            self.n_buffers,
        ]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RecordInfo):
            return NotImplemented
        if (
            self.key != other.key
            or self.seq != other.seq
            or self.offset != other.offset
            or self.stored_bytes != other.stored_bytes
            or self.decoded_bytes != other.decoded_bytes
            or self.identity != other.identity
            or self.payload_offset != other.payload_offset
            or self.metadata_offset != other.metadata_offset
            or self.n_buffers != other.n_buffers
        ):
            return False
        a, b = self._written, other._written
        if a == b:
            return True
        return self.written_utc == other.written_utc

    def __hash__(self) -> int:
        return hash(
            (
                self.key,
                self.seq,
                self.offset,
                self.stored_bytes,
                self.decoded_bytes,
                self.written_utc,
                self.identity,
                self.payload_offset,
                self.metadata_offset,
                self.n_buffers,
            )
        )

    def __repr__(self) -> str:
        return (
            f"RecordInfo(key={self.key!r}, seq={self.seq!r}, offset={self.offset!r}, "
            f"stored_bytes={self.stored_bytes!r}, decoded_bytes={self.decoded_bytes!r}, "
            f"written_utc={self.written_utc!r}, identity={self.identity!r})"
        )

    def __getstate__(self) -> tuple[Any, ...]:
        return (
            self.key,
            self.seq,
            self.offset,
            self.stored_bytes,
            self.decoded_bytes,
            self._written,
            self.identity,
            self.payload_offset,
            self.metadata_offset,
            self.n_buffers,
        )

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        for slot, value in zip(self.__slots__, state, strict=True):
            object.__setattr__(self, slot, value)


@dataclass
class PublishTiming:
    """Task-local checkpoint time in seconds; lock waits include append, flock and sync locks."""

    lock_wait_seconds: float = 0.0
    fsync_seconds: float = 0.0


_PUBLISH_TIMING = threading.local()


@contextmanager
def capture_publish_timing():
    """Collect this thread's checkpoint waits/fsyncs without inheriting a parent's task after fork."""
    previous = getattr(_PUBLISH_TIMING, "active", None)
    timing = PublishTiming()
    _PUBLISH_TIMING.active = (os.getpid(), timing)
    try:
        yield timing
    finally:
        _PUBLISH_TIMING.active = previous


def _record_publish_time(field, seconds):
    active = getattr(_PUBLISH_TIMING, "active", None)
    if active is not None and active[0] == os.getpid():
        timing = active[1]
        setattr(timing, field, getattr(timing, field) + seconds)


@contextmanager
def _timed_lock(lock):
    start = time.perf_counter()
    with lock:
        _record_publish_time("lock_wait_seconds", time.perf_counter() - start)
        yield


def _fsync(fd):
    """Flush data and retrieval-critical metadata (size/extents) via fdatasync when available."""
    start = time.perf_counter()
    try:
        if hasattr(os, "fdatasync"):
            os.fdatasync(fd)
        else:
            os.fsync(fd)
    finally:
        _record_publish_time("fsync_seconds", time.perf_counter() - start)


class _Index:
    """Per-process index of one container: the latest complete record per key."""

    def __init__(self):
        self.lock = threading.Lock()
        self.append_lock = threading.Lock()
        self.reset(None)

    def reset(self, inode):
        self.inode = inode
        self.end = 0
        self.next_seq = 1
        self.durable_end = 0
        self.records = {}
        self.header = None
        self.stat_size = 0
        self.ctime_ns = 0
        self.mtime_ns = 0
        self.verified = True
        self._from_fork = False


_INDEXES: dict[str, _Index] = {}
_INDEXES_GUARD = threading.Lock()
_FORK_HELD: list[threading.Lock] = []
_FORK_SKIP: set[str] = set()
_FORK_IN_PROGRESS = False


def _before_fork_indexes() -> None:
    global _FORK_IN_PROGRESS
    _INDEXES_GUARD.acquire()
    _FORK_IN_PROGRESS = True
    _FORK_HELD.clear()
    _FORK_SKIP.clear()
    for path, index in _INDEXES.items():
        if index.lock.acquire(blocking=False):
            _FORK_HELD.append(index.lock)
        else:
            _FORK_SKIP.add(path)


def _after_fork_parent_indexes() -> None:
    global _FORK_IN_PROGRESS
    try:
        for lock in _FORK_HELD:
            lock.release()
        _FORK_HELD.clear()
        _FORK_SKIP.clear()
        _FORK_IN_PROGRESS = False
    finally:
        _INDEXES_GUARD.release()


def _forget_indexes() -> None:
    # A forked child must not inherit locks another thread may hold. Retain consistent, verified
    # committed-prefix snapshots with fresh locks so forked workers only scan/CRC bytes >= end
    # after re-verifying (inode, file_identity, size >= end) on first refresh.
    global _INDEXES_GUARD, _FORK_IN_PROGRESS
    in_fork = _FORK_IN_PROGRESS
    skip = set(_FORK_SKIP)
    _FORK_HELD.clear()
    _FORK_SKIP.clear()
    _FORK_IN_PROGRESS = False
    retained: dict[str, _Index] = {}
    for path, index in list(_INDEXES.items()):
        contended = (path in skip) if in_fork else index.lock.locked()
        if not contended and index.verified and index.header is not None and index.end > 0:
            fresh = _Index()
            fresh.inode = index.inode
            fresh.end = index.end
            fresh.next_seq = index.next_seq
            fresh.durable_end = 0
            fresh.records = dict(index.records)
            fresh.header = dict(index.header)
            fresh.stat_size = index.stat_size
            fresh.ctime_ns = index.ctime_ns
            fresh.mtime_ns = index.mtime_ns
            fresh.verified = True
            fresh._from_fork = True
            retained[path] = fresh
    _INDEXES.clear()
    _INDEXES.update(retained)
    _INDEXES_GUARD = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork_indexes,
        after_in_parent=_after_fork_parent_indexes,
        after_in_child=_forget_indexes,
    )


def forget_index(path) -> None:
    """Drop this process's index of a removed container (a unit's progress records, store.progress)."""
    with _INDEXES_GUARD:
        _INDEXES.pop(os.path.abspath(os.fspath(path)), None)


def _index(path):
    with _INDEXES_GUARD:
        index = _INDEXES.get(path)
        if index is None:
            index = _INDEXES[path] = _Index()
        return index


class _Window:
    """Bounded positional reads of a file prefix through a sliding window."""

    def __init__(self, fd, size):
        self.fd = fd
        self.size = size
        self.start = 0
        self.data = b""
        self.span = _SCAN_WINDOW
        self.verified_end = 0

    def read(self, offset, count):
        if count == 0:
            return b"" if offset <= self.size else None
        if offset + count > self.size:
            return None
        relative = offset - self.start
        if relative < 0 or relative + count > len(self.data):
            ahead = offset - (self.start + len(self.data))
            self.span = (
                min(2 * self.span, _SCAN_WINDOW_MAX)
                if 0 <= ahead < min(self.span, _SCAN_GROW_AHEAD)
                else _SCAN_WINDOW
            )
            self.start = offset
            target = min(max(count, self.span), self.size - offset)
            first = os.pread(self.fd, target, offset)
            if len(first) >= count or not first:
                self.data = first
            else:
                parts = [first]
                got = len(first)
                while got < count:
                    chunk = os.pread(self.fd, target - got, offset + got)
                    if not chunk:
                        break
                    parts.append(chunk)
                    got += len(chunk)
                self.data = b"".join(parts)
            relative = 0
            if len(self.data) < count:
                return None
        return self.data[relative : relative + count]


def _data_end(fd, start):
    """The end of the file's data as reads see it, or None if the byte before ``start`` does not exist.

    A size attribute may lag another node's append: on a parallel file system the append lock (flock) and the
    file size are kept by different services, and a process that has just been granted the lock was observed to
    get, for a fraction of a millisecond, the size from before the previous holder's record. Reads are ordered by
    the file system's own data locks, so under the append lock the end of data is established by reading from
    the last byte the caller believes in, never taken from the attribute.
    """
    position = start - 1 if start else 0
    span = _DATA_END_CHUNK
    count = len(os.pread(fd, span, position))
    if start and not count:
        return None
    position += count
    while count:
        if count == span and span < (4 << 20):
            span = min(span * 2, 4 << 20)
        count = len(os.pread(fd, span, position))
        position += count
    return position


def _read_file_identity(fd) -> str | None:
    """Read the 16-byte container file_identity from byte 0 (or None if missing/invalid)."""
    need = _FILE_HEADER.size
    parts = []
    got = 0
    while got < need:
        chunk = os.pread(fd, need - got, got)
        if not chunk:
            return None
        parts.append(chunk)
        got += len(chunk)
    fixed = parts[0] if len(parts) == 1 else b"".join(parts)
    magic, version, _kind, file_identity, _name_length = _FILE_HEADER.unpack(fixed)
    if magic != _FILE_MAGIC or version != CONTAINER_VERSION:
        return None
    return file_identity.hex()


def _file_header(kind, name, file_identity):
    name_bytes = name.encode()
    header = (
        _FILE_HEADER.pack(_FILE_MAGIC, CONTAINER_VERSION, CONTAINER_KINDS.index(kind), file_identity, len(name_bytes))
        + name_bytes
    )
    return header + _U32.pack(zlib.crc32(header))


def _parse_file_header(window, path):
    fixed = window.read(0, _FILE_HEADER.size)
    if fixed is None:
        raise ValueError(f"{path}: not a checkpoint container (truncated header)")
    magic, version, kind, file_identity, name_length = _FILE_HEADER.unpack(fixed)
    if magic != _FILE_MAGIC:
        raise ValueError(f"{path}: not a checkpoint container (bad magic)")
    if version != CONTAINER_VERSION:
        raise CheckpointMismatch(
            f"{path}: checkpoint container format {version} is not supported by this release "
            f"(format {CONTAINER_VERSION}); use a new output root"
        )
    rest = window.read(_FILE_HEADER.size, name_length + _U32.size)
    if (
        rest is None
        or kind >= len(CONTAINER_KINDS)
        or zlib.crc32(fixed + rest[:name_length]) != _U32.unpack(rest[name_length:])[0]
    ):
        raise ValueError(f"{path}: corrupt checkpoint container header")
    header = dict(kind=CONTAINER_KINDS[kind], name=rest[:name_length].decode(), identity=file_identity.hex())
    return header, _FILE_HEADER.size + name_length + _U32.size


def _utc(timestamp):
    return datetime.fromtimestamp(timestamp, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_batch(window, offset, expected_seq, path, *, match_last_seq=False):
    """The complete batch record's RecordInfos and end at ``offset``, or None if incomplete."""
    fixed = window.read(offset, _BATCH_HEADER_SIZE)
    if fixed is None:
        return None
    magic, seq, written, stored_total, toc_offset, count, toc_crc = _BATCH.unpack(fixed[: _BATCH.size])
    if magic != _BATCH_MAGIC:
        return None
    header_crc = zlib.crc32(fixed[: _BATCH.size])
    if header_crc != _U32.unpack(fixed[_BATCH.size :])[0]:
        return None
    batch_payload_start = offset + _BATCH_HEADER_SIZE
    trailer_offset = batch_payload_start + stored_total
    trailer = window.read(trailer_offset, _TRAILER_SIZE)
    if trailer is None:
        return None
    end = trailer_offset + _TRAILER_SIZE
    last_seq = seq + count - 1
    t_magic, t_seq, t_len, t_hcrc, record_crc = _TRAILER.unpack(trailer[: _TRAILER.size])
    if (
        (t_magic, t_seq, t_len, t_hcrc) != (_TRAILER_MAGIC, last_seq, end - offset, header_crc)
        or zlib.crc32(trailer[: _TRAILER.size]) != _U32.unpack(trailer[_TRAILER.size :])[0]
    ):
        return None
    if seq < 1 or count < 2 or toc_offset > stored_total:
        raise ValueError(f"{path}: corrupt checkpoint container (invalid batch header at byte {offset})")
    if match_last_seq:
        if last_seq != expected_seq:
            raise ValueError(
                f"{path}: corrupt checkpoint container (batch ending at record {last_seq} at byte {offset}, "
                f"expected record {expected_seq})"
            )
    elif seq != expected_seq:
        raise ValueError(
            f"{path}: corrupt checkpoint container (record {seq} at byte {offset}, expected record {expected_seq})"
        )
    toc_len = stored_total - toc_offset
    toc_bytes = window.read(batch_payload_start + toc_offset, toc_len)
    if toc_bytes is None or zlib.crc32(toc_bytes) != toc_crc:
        raise ValueError(f"{path}: corrupt checkpoint container (corrupt batch TOC at byte {offset})")
    if end > window.verified_end:
        actual_crc = _crc32_range(window, batch_payload_start, stored_total, zlib.crc32(fixed[_BATCH.size :], header_crc))
        if actual_crc is None:
            return None
        if actual_crc != record_crc:
            raise ValueError(f"{path}: corrupt checkpoint container (record CRC mismatch at byte {offset})")
    infos = []
    pos = 0
    expected_rel = 0
    for i in range(count):
        if pos + _BATCH_ITEM.size > toc_len:
            raise ValueError(f"{path}: corrupt checkpoint container (truncated batch TOC at byte {offset})")
        rel_payload_offset, stored, decoded, metadata_offset, n_buffers, identity, key_len = (
            _BATCH_ITEM.unpack_from(toc_bytes, pos)
        )
        pos += _BATCH_ITEM.size
        if (
            not (1 <= key_len <= _MAX_KEY_BYTES)
            or pos + key_len > toc_len
            or rel_payload_offset != expected_rel
            or rel_payload_offset + stored > toc_offset
            or not (0 <= metadata_offset <= stored)
        ):
            raise ValueError(f"{path}: corrupt checkpoint container (invalid batch TOC entry at byte {offset})")
        expected_rel = rel_payload_offset + stored
        key = toc_bytes[pos : pos + key_len].decode()
        pos += key_len
        infos.append(
            RecordInfo(
                key=key,
                seq=seq + i,
                offset=offset,
                stored_bytes=stored,
                decoded_bytes=decoded,
                written_utc=written,
                identity=identity.hex(),
                payload_offset=batch_payload_start + rel_payload_offset,
                metadata_offset=metadata_offset,
                n_buffers=n_buffers,
            )
        )
    if pos != toc_len or expected_rel != toc_offset:
        raise ValueError(f"{path}: corrupt checkpoint container (trailing bytes in batch TOC at byte {offset})")
    return tuple(infos), end


def _parse_record(window, offset, expected_seq, path):
    """The complete record at ``offset`` and its end, or None if incomplete.

    For a batch record (used by status_index boundary verification with ``expected_seq == last_seq``),
    returns the batch's final ``RecordInfo`` and end offset.
    """
    magic = window.read(offset, len(_RECORD_MAGIC))
    if magic is None:
        return None
    if magic == _BATCH_MAGIC:
        parsed = _parse_batch(window, offset, expected_seq, path, match_last_seq=True)
        if parsed is None:
            return None
        infos, end = parsed
        return infos[-1], end
    if magic != _RECORD_MAGIC:
        return None
    fixed = window.read(offset, _RECORD.size)
    if fixed is None:
        return None
    (magic, seq, written, stored, decoded, metadata_offset, n_buffers, identity, key_length) = _RECORD.unpack(fixed)
    if magic != _RECORD_MAGIC:
        return None
    rest = window.read(offset + _RECORD.size, key_length + _U32.size)
    if rest is None:
        return None
    header_crc = zlib.crc32(fixed + rest[:key_length])
    if header_crc != _U32.unpack(rest[key_length:])[0]:
        return None
    payload_offset = offset + _RECORD.size + key_length + _U32.size
    trailer_offset = payload_offset + stored
    trailer = window.read(trailer_offset, _TRAILER_SIZE)
    if trailer is None:
        return None
    end = trailer_offset + _TRAILER_SIZE
    t_magic, t_seq, t_len, t_hcrc, record_crc = _TRAILER.unpack(trailer[: _TRAILER.size])
    if (
        (t_magic, t_seq, t_len, t_hcrc) != (_TRAILER_MAGIC, seq, end - offset, header_crc)
        or zlib.crc32(trailer[: _TRAILER.size]) != _U32.unpack(trailer[_TRAILER.size :])[0]
    ):
        return None
    if seq != expected_seq:
        raise ValueError(
            f"{path}: corrupt checkpoint container (record {seq} at byte {offset}, expected record {expected_seq})"
        )
    if key_length < 1 or not (0 <= metadata_offset <= stored):
        raise ValueError(f"{path}: corrupt checkpoint container (invalid record header at byte {offset})")
    if end > window.verified_end:
        actual_crc = _crc32_range(window, payload_offset, stored, zlib.crc32(rest[key_length:], header_crc))
        if actual_crc is None:
            return None
        if actual_crc != record_crc:
            raise ValueError(f"{path}: corrupt checkpoint container (record CRC mismatch at byte {offset})")
    return RecordInfo(
        key=rest[:key_length].decode(),
        seq=seq,
        offset=offset,
        stored_bytes=stored,
        decoded_bytes=decoded,
        written_utc=written,
        identity=identity.hex(),
        payload_offset=payload_offset,
        metadata_offset=metadata_offset,
        n_buffers=n_buffers,
    ), end


_PREFIX_DIRECTORY: str | None = None
_PREFIX_STAT = struct.Struct("<Qqq")


def share_verified_prefixes(directory: str) -> None:
    """Join the current graph's private, temporary CRC cache in a worker."""
    global _PREFIX_DIRECTORY
    _PREFIX_DIRECTORY = directory


def _scan(index, fd, size, path):
    """Index complete frames, sharing only a cold scan of immutable bytes among live peers."""
    window = _Window(fd, size)
    cold = index.header is None
    if cold:
        index.header, index.end = _parse_file_header(window, path)
    if not cold or not index.verified or not _PREFIX_DIRECTORY or size <= _CRC_CHUNK:
        _scan_frames(index, window, path)
        return
    # A container UUID survives a copy, so require the same device and inode as well.
    # The first reader verifies the full prefix. Peers still parse each header, TOC and
    # trailer, and verify every payload past that prefix. No checkpoint locks are taken.
    before = os.fstat(fd)
    name = f"{before.st_dev}-{before.st_ino}-{index.header['identity']}"
    with ExitStack() as stack:
        try:
            handle = stack.enter_context(open(os.path.join(_PREFIX_DIRECTORY, name), "a+b"))
            fcntl.flock(handle, fcntl.LOCK_EX)
            saved = os.pread(handle.fileno(), _PREFIX_STAT.size, 0)
        except OSError:
            _scan_frames(index, window, path)
            return
        if len(saved) == _PREFIX_STAT.size:
            end, mtime, ctime = _PREFIX_STAT.unpack(saved)
            # Same immutable-prefix contract as a local incremental refresh. Reject a
            # truncation or a same-size rewrite, even on an otherwise identical inode.
            if end < size or (end == size and (mtime, ctime) == (before.st_mtime_ns, before.st_ctime_ns)):
                window.verified_end = end
        _scan_frames(index, window, path)
        if index.end != size or window.verified_end == size:
            return
        after = os.fstat(fd)
        if after.st_size != size or after.st_ctime_ns != before.st_ctime_ns:
            return
        try:
            os.ftruncate(handle.fileno(), 0)
            os.write(handle.fileno(), _PREFIX_STAT.pack(index.end, after.st_mtime_ns, after.st_ctime_ns))
        except OSError:
            pass  # A missing or partial entry just costs the next worker a complete scan.


def _scan_frames(index, window, path):
    while True:
        magic = window.read(index.end, len(_RECORD_MAGIC))
        if magic == _RECORD_MAGIC:
            parsed = _parse_record(window, index.end, index.next_seq, path)
            if parsed is None:
                return
            info, index.end = parsed
            index.records[info.key] = info
            index.next_seq += 1
        elif magic == _BATCH_MAGIC:
            parsed = _parse_batch(window, index.end, index.next_seq, path)
            if parsed is None:
                return
            infos, index.end = parsed
            for info in infos:
                index.records[info.key] = info
            index.next_seq += len(infos)
        else:
            return


def _has_valid_trailer_in(window, start, size):
    """Whether any CRC-valid committed trailer appears in [start, size)."""
    if size - start < _TRAILER_SIZE:
        return False
    chunk_step = 64 << 10
    pos = start
    while pos < size:
        read_len = min(chunk_step + _TRAILER_SIZE, size - pos)
        buf = window.read(pos, read_len)
        if not buf:
            break
        idx = buf.find(_TRAILER_MAGIC)
        while idx >= 0:
            candidate = buf[idx : idx + _TRAILER_SIZE]
            if len(candidate) == _TRAILER_SIZE:
                end_magic, end_seq, rec_length, _hdr_crc, _rec_crc = _TRAILER.unpack(candidate[: -_U32.size])
                if (
                    end_magic == _TRAILER_MAGIC
                    and end_seq >= 1
                    and rec_length >= _BATCH_HEADER_SIZE + _TRAILER_SIZE
                    and zlib.crc32(candidate[: -_U32.size]) == _U32.unpack(candidate[-_U32.size :])[0]
                ):
                    return True
            idx = buf.find(_TRAILER_MAGIC, idx + 1)
        if pos + read_len >= size:
            break
        pos += chunk_step
    return False


def _all_zero_from(window, start, size):
    """Whether [start, size) is empty or contains only zero bytes."""
    pos = start
    while pos < size:
        buf = window.read(pos, min(64 << 10, size - pos))
        if buf is None or any(buf):
            return False
        pos += len(buf)
    return True


def _torn(fd, offset, size, expected_seq=None):
    """Whether [offset, size) is an interrupted Format-2 single-write append at EOF.

    Format-2 writes header, payload (plus TOC for batches) and trailer sequentially in one append before a
    single fdatasync. An interruption leaves a truncated prefix (1..record_length-1 bytes) or an all-zero
    unwritten tail/trailer at EOF; any corrupted committed header, trailer, or record followed by later bytes
    is refused so committed data is never silently discarded.
    """
    window = _Window(fd, size)
    tail = size - offset
    head = window.read(offset, min(_RECORD.size, tail))
    if head is None:
        return False
    if not any(head[: min(len(_RECORD_MAGIC), tail)]):
        return _all_zero_from(window, offset, size)
    if tail < len(_RECORD_MAGIC):
        return head == _RECORD_MAGIC[:tail] or head == _BATCH_MAGIC[:tail]
    magic = head[: len(_RECORD_MAGIC)]
    if magic == _BATCH_MAGIC:
        if tail < _BATCH_HEADER_SIZE:
            return True
        hdr = head[:_BATCH_HEADER_SIZE]
        if zlib.crc32(hdr[: _BATCH.size]) != _U32.unpack(hdr[_BATCH.size :])[0]:
            return False
        _m, seq, _w, stored_total, toc_offset, count, _toc_crc = _BATCH.unpack(hdr[: _BATCH.size])
        if seq < 1 or count < 2 or toc_offset > stored_total or (expected_seq is not None and seq != expected_seq):
            return False
        trailer_offset = offset + _BATCH_HEADER_SIZE + stored_total
    elif magic == _RECORD_MAGIC:
        if tail < _RECORD.size:
            return True
        _m, seq, _w, stored_total, _dec, _meta, _nbuf, _ident, key_len = _RECORD.unpack(head)
        if seq < 1 or not (1 <= key_len <= _MAX_KEY_BYTES) or (expected_seq is not None and seq != expected_seq):
            return False
        rest = window.read(offset + _RECORD.size, key_len + _U32.size)
        if rest is None:
            # Truncated inside key or header CRC at EOF; refuse if a valid committed trailer lies ahead
            # (e.g. a corrupted key_length pointing past EOF).
            return not _has_valid_trailer_in(window, offset + _RECORD.size, size)
        if zlib.crc32(head + rest[:key_len]) != _U32.unpack(rest[key_len:])[0]:
            return False
        trailer_offset = offset + _RECORD.size + key_len + _U32.size + stored_total
    else:
        return False
    record_end = trailer_offset + _TRAILER_SIZE
    if record_end > size:
        return True
    return record_end == size and _all_zero_from(window, trailer_offset, size)


def _pwrite_all(fd, data, offset):
    view = memoryview(data)
    while view:
        written = os.pwrite(fd, view, offset)
        if written <= 0:
            raise OSError("short write to checkpoint container")
        view = view[written:]
        offset += written
    return offset


def _pwritev_all(fd, buffers, offset):
    pending = [memoryview(b).cast("B") for b in buffers if len(b)]
    idx = 0
    try:
        while idx < len(pending):
            written = os.pwritev(fd, pending[idx : idx + _IOV_MAX], offset)
            if written <= 0:
                raise OSError("short write to checkpoint container")
            offset += written
            while idx < len(pending) and written >= len(pending[idx]):
                written -= len(pending[idx])
                pending[idx].release()
                idx += 1
            if written and idx < len(pending):
                prev = pending[idx]
                pending[idx] = prev[written:]
                prev.release()
    finally:
        for view in pending[idx:]:
            view.release()
    return offset


class _RetryWithSharedLock(Exception):
    """Internal signal to release index.lock, synchronize via LOCK_SH, and retry _refresh once."""

    def __init__(self, handle=None):
        super().__init__()
        self.handle = handle


class CheckpointFile:
    """One append-only container: a run's ``run.ckpt`` or a contig's file.

    Cheap and picklable (a path plus settings); the record index is cached per process. ``nthreads`` is the
    default CPU budget for encoding and decoding, ``clevel`` the default ZSTD level of puts.
    """

    _group_commit_enabled: bool = True

    def __init__(self, path, *, kind, name="", nthreads=1, clevel=codec.CLEVEL):
        if kind not in CONTAINER_KINDS:
            raise ValueError(f"unknown checkpoint container kind: {kind!r}")
        self.path = os.path.abspath(os.fspath(path))
        self.kind = kind
        self.name = str(name)
        self.nthreads = codec.thread_setting(nthreads)
        self.clevel = int(clevel)

    def __repr__(self):
        return f"CheckpointFile({self.path!r})"

    @property
    def label(self) -> str:
        return self.name or os.path.basename(self.path)

    def exists(self) -> bool:
        return os.path.exists(self.path)

    def size(self) -> int:
        """Bytes on disk (0 when absent)."""
        try:
            return os.stat(self.path).st_size
        except FileNotFoundError:
            return 0

    def _check_header_values(self, header):
        if header is not None and (header["kind"], header["name"]) != (self.kind, self.name):
            raise ValueError(
                f"{self.path}: holds checkpoint {header['kind']} {header['name']!r}, not {self.kind} {self.name!r}"
            )

    def _check_header(self, index):
        self._check_header_values(index.header)

    def _ensure_verified(self) -> None:
        """Discard any unverified status-index snapshot so scientific resume/append scans real headers."""
        index = _index(self.path)
        with index.lock:
            if not index.verified:
                index.reset(None)

    @staticmethod
    def _is_retryable_crc_error(err: ValueError) -> bool:
        msg = str(err)
        return "record CRC mismatch" in msg or "corrupt batch TOC" in msg

    def _sync_shared_lock(self, fd: int | None = None) -> None:
        """Synchronize with any concurrent writer's LOCK_EX without holding ``index.lock``."""
        if fd is not None:
            fcntl.flock(fd, fcntl.LOCK_SH)
            try:
                pass
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
            return
        try:
            with open(self.path, "rb") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
                try:
                    pass
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except FileNotFoundError:
            pass

    @contextmanager
    def _refreshed_lock(self, index, *, verify: bool = False):
        """Acquire ``index.lock`` with a fresh index, dropping it around any LOCK_SH CRC-mismatch retry.

        Preserves the global lock order ``flock -> index.lock`` so a concurrent writer holding
        ``LOCK_EX`` while waiting on ``index.lock`` can never deadlock against a retrying reader.
        """
        for attempt in (0, 1):
            index.lock.acquire()
            keep_locked = False
            retry_handle = None
            try:
                if verify and not index.verified:
                    index.reset(None)
                self._refresh(index, allow_lock_retry=(attempt == 0))
                keep_locked = True
            except _RetryWithSharedLock as retry:
                retry_handle = retry.handle
            finally:
                if not keep_locked:
                    index.lock.release()
            if keep_locked:
                try:
                    yield
                finally:
                    index.lock.release()
                return
            if retry_handle is not None:
                try:
                    self._sync_shared_lock(retry_handle.fileno())
                finally:
                    retry_handle.close()
            else:
                self._sync_shared_lock()

    def _refresh_reads(self) -> None:
        """Refresh the index up to the end of data as reads see it (defeating a lagging st_size attribute)."""
        index = _index(self.path)
        for attempt in (0, 1):
            sync_fd = -1
            with index.lock:
                try:
                    fd = os.open(self.path, os.O_RDONLY)
                except FileNotFoundError:
                    index.reset(None)
                    return
                try:
                    self._refresh(index, fd, allow_lock_retry=(attempt == 0))
                    return
                except _RetryWithSharedLock:
                    sync_fd = fd
                    fd = -1
                finally:
                    if fd >= 0:
                        os.close(fd)
            try:
                self._sync_shared_lock(sync_fd)
            finally:
                os.close(sync_fd)

    def _refresh(self, index, fd=None, *, allow_lock_retry: bool = False):
        """Bring the index up to the file's current complete records (index lock held).

        ``fd``: the descriptor used to establish the end of data as reads see it (_data_end), never taken
        from a possibly lagging size attribute; also refuses any unverified status-index snapshot.
        Without it the size attribute bounds the scan, and a reader may see the file one append behind.
        ``allow_lock_retry``: callers that do not hold ``flock`` (via ``_refreshed_lock`` or
        ``_refresh_reads``) pass ``True`` on their first attempt so a transient Format-2 CRC mismatch
        signals ``_RetryWithSharedLock`` instead of calling blocking ``flock(LOCK_SH)`` under ``index.lock``.
        Tracks ``(st_dev, st_ino)`` plus the 16-byte ``file_identity`` embedded in ``_FILE_HEADER`` so
        ext4 inode reuse resets stale cache entries while keeping zero extra opens on warm unchanged
        containers and preserving lagging-``st_size`` tolerance for the same file.
        """
        try:
            status = os.stat(self.path) if fd is None else os.fstat(fd)
        except FileNotFoundError:
            index.reset(None)
            return 0
        file_id = (status.st_dev, status.st_ino)
        if file_id != index.inode or (fd is not None and not index.verified):
            index.reset(file_id)

        from_fork = index._from_fork
        opened = None
        try:
            if index.header is not None:
                if fd is not None:
                    if _read_file_identity(fd) != index.header["identity"]:
                        index.reset(file_id)
                elif (
                    from_fork
                    or status.st_size != index.stat_size
                    or status.st_ctime_ns != index.ctime_ns
                    or status.st_mtime_ns != index.mtime_ns
                ):
                    opened = open(self.path, "rb")
                    if _read_file_identity(opened.fileno()) != index.header["identity"]:
                        index.reset(file_id)
                    elif (
                        status.st_size < index.end
                        and index.end > 0
                        and not os.pread(opened.fileno(), 1, index.end - 1)
                    ):
                        index.reset(file_id)

            size = max(status.st_size, index.end)
            if fd is not None:
                end = _data_end(fd, size)
                if end is None and size > index.end:
                    # The attribute is ahead of the data: another node has just discarded a torn tail.
                    end = _data_end(fd, index.end)
                if end is None:
                    if from_fork:
                        index.reset(file_id)
                        end = _data_end(fd, 0) or 0
                    else:
                        raise ValueError(
                            f"{self.path}: checkpoint container is shorter than its indexed records "
                            f"(indexed to byte {index.end}); refusing to continue"
                        )
                size = end
                if size == 0:
                    raise ValueError(f"{self.path}: not a checkpoint container (empty file)")
            elif size == 0:
                index._from_fork = False
                return 0

            if size > index.end:
                scan_fd = fd
                if scan_fd is None:
                    if opened is None:
                        opened = open(self.path, "rb")
                    scan_fd = opened.fileno()
                try:
                    _scan(index, scan_fd, size, self.path)
                except ValueError as err:
                    if allow_lock_retry and self._is_retryable_crc_error(err):
                        handle = opened
                        opened = None
                        raise _RetryWithSharedLock(handle) from err
                    raise
            index._from_fork = False
            index.stat_size = max(status.st_size, index.end)
            index.ctime_ns = status.st_ctime_ns
            index.mtime_ns = status.st_mtime_ns
        finally:
            if opened is not None:
                opened.close()
        self._check_header(index)
        return size

    def _lookup_many(self, keys):
        index = _index(self.path)
        with self._refreshed_lock(index):
            return {key: index.records.get(key) for key in keys}

    def _records_snapshot(self, keys=None):
        index = _index(self.path)
        with self._refreshed_lock(index):
            if keys is not None:
                return {k: index.records[k] for k in keys if k in index.records}, index.verified
            return dict(index.records), index.verified

    def _records(self):
        return self._records_snapshot()[0]

    def keys(self, prefix="") -> tuple[str, ...]:
        """Live keys (latest record per key) starting with ``prefix``, sorted."""
        return tuple(sorted(key for key in self._records() if key.startswith(prefix)))

    def infos(self, prefix="") -> tuple[RecordInfo, ...]:
        """RecordInfo of the live keys starting with ``prefix``, sorted by key."""
        records = self._records()
        return tuple(records[key] for key in sorted(records) if key.startswith(prefix))

    def has(self, key) -> bool:
        return self.info(key) is not None

    def info(self, key) -> RecordInfo | None:
        # One lookup in the refreshed index, not a copy of it (a contig holds ~10^4 records, looked up per read).
        index = _index(self.path)
        with self._refreshed_lock(index):
            return index.records.get(key)

    def get(self, key, *, nthreads=None, items=None, out=None, path=()):
        """Decode the latest record of ``key`` (KeyError if absent).

        ``path`` descends dictionary keys; ``items`` selects entries there (missing ones are omitted), decoding only the
        arrays they use. ``out`` supplies caller-owned arrays for selected items (codec.decode_items).
        """
        if (out is not None or path) and items is None:
            raise ValueError("out and path require selected items")
        info = self.info(key)
        if info is None:
            raise KeyError(f"{self.label}: no checkpoint record {key!r}")
        return self._read(info, self.nthreads if nthreads is None else nthreads, items, out, path=path)

    @contextmanager
    def open_arrays(self, key, items, *, nthreads=None, path=(), cache_bytes: int | None = None):
        """Read selected C-contiguous numeric arrays by bounded windows while this context is open."""
        info = self.info(key)
        if info is None:
            raise KeyError(f"{self.label}: no checkpoint record {key!r}")
        with self._open_arrays(info, items, nthreads=nthreads, path=path, cache_bytes=cache_bytes) as reader:
            yield reader

    @contextmanager
    def _open_arrays(self, info, items, *, nthreads=None, path=(), check=None, cache_bytes: int | None = None):
        """Open windows against the caller's immutable record snapshot."""
        from .slices import ArrayReader

        threads = codec.cpu_threads(self.nthreads if nthreads is None else nthreads)
        with open(self.path, "rb") as handle:
            reader = ArrayReader(
                handle,
                info.payload_offset,
                info.payload_end,
                info.payload_offset + info.metadata_offset,
                info.n_buffers,
                tuple(items),
                threads,
                f"{self.label}:{info.key}",
                path=path,
                check=check,
                cache_bytes=cache_bytes,
            )
            try:
                yield reader
            finally:
                reader.close()

    def _read(self, info, nthreads, items=None, out=None, *, path=(), metadata_only=False, check=None):
        with open(self.path, "rb") as handle:
            return self._decode(handle, info, nthreads, items, out, path=path, metadata_only=metadata_only, check=check)

    def _array_shapes(self, info, items, *, nthreads=None, path=(), check=None) -> dict[str, tuple[int, ...]]:
        """Read ``{item: shape}`` from record metadata placeholders without scanning or decoding buffer groups."""
        with open(self.path, "rb") as handle:
            return codec.item_shapes(
                handle,
                info.payload_end,
                info.payload_offset + info.metadata_offset,
                info.n_buffers,
                tuple(items),
                codec.cpu_threads(self.nthreads if nthreads is None else nthreads),
                f"{self.label}:{info.key}",
                path=path,
                check=check,
            )

    def array_shapes(self, key, items, *, nthreads=None, path=()) -> dict[str, tuple[int, ...]]:
        """Return ``{item: shape}`` for selected array entries without scanning or decoding any buffer group."""
        info = self.info(key)
        if info is None:
            raise KeyError(f"{self.label}: no checkpoint record {key!r}")
        return self._array_shapes(info, items, nthreads=nthreads, path=path)

    def _decode(self, handle, info, nthreads, items=None, out=None, *, path=(), metadata_only=False, check=None):
        nthreads = codec.cpu_threads(nthreads)
        metadata_offset = info.payload_offset + info.metadata_offset
        if items is None:
            return codec.decode(
                handle, info.payload_offset, info.payload_end, metadata_offset, info.n_buffers, nthreads
            )
        return codec.decode_items(
            handle,
            info.payload_offset,
            info.payload_end,
            metadata_offset,
            info.n_buffers,
            tuple(items),
            nthreads,
            f"{self.label}:{info.key}",
            out=out,
            path=path,
            metadata_only=metadata_only,
            check=check,
        )

    @contextmanager
    def batch(self, *, keys=None):
        """A reader of many records through one index snapshot and one open handle.

        Each info() refreshes the index (a stat) and each read opens the file: per record, two opens and a stat of a
        network filesystem, for thousands of records per selection round (seconds to tens of seconds on a compute
        node). The container is append-only, so the snapshot and the handle stay valid for every record it holds;
        records appended after the snapshot are not seen. One thread per reader (the handle seeks)."""
        # Chunk consumers need only a few keys, even for a container with thousands of blocks.
        records, verified = self._records_snapshot(keys)
        if not records:
            yield _BatchReader(self, records, None, verified=verified)
            return
        with open(self.path, "rb") as handle:
            yield _BatchReader(self, records, handle, verified=verified)

    def encode(self, payload, *, nthreads=None, clevel=None) -> Encoded:
        """``payload`` encoded for an append (Encoded, a context manager). Writers encode before they take the
        append lock: compression is the costly part of an append, and under the lock every writer of a container
        (a contig's selection blocks, say) waited for the others' compression."""
        nthreads = codec.cpu_threads(self.nthreads if nthreads is None else nthreads)
        clevel = self.clevel if clevel is None else int(clevel)
        spool = tempfile.SpooledTemporaryFile(max_size=_SPOOL_BYTES, mode="w+b")
        try:
            metadata_offset, n_buffers, decoded = codec.encode(spool, payload, nthreads, clevel)
            stored_bytes, crc = _spool_crc(spool)
        except BaseException:
            spool.close()
            raise
        return Encoded(spool, metadata_offset, n_buffers, decoded, stored_bytes, crc)

    def _encode_batch(self, *, nthreads=None, clevel=None, budget: int | None = None) -> _BatchSpool:
        """Context manager encoding many payloads under one shared ``_SPOOL_BYTES`` RAM cap and <= 1 spill FD."""
        return _BatchSpool(self, nthreads=nthreads, clevel=clevel, budget=budget)

    def _prepare_physical_key(self, key: str) -> str:
        phys = self.physical_key(key) if hasattr(self, "physical_key") else str(key)
        key_bytes = phys.encode()
        if not key_bytes or len(key_bytes) > _MAX_KEY_BYTES:
            raise ValueError(f"invalid checkpoint record key: {key!r}")
        return phys

    def put(self, key, payload, *, nthreads=None, clevel=None) -> RecordInfo:
        """Append a record superseding any earlier ``key``; return its RecordInfo (durable on return)."""
        if not self._group_commit_enabled:
            with self.encode(payload, nthreads=nthreads, clevel=clevel) as encoded, self._append_lock() as (fd, index):
                return self._append(fd, index, key, encoded, None, None)
        phys_key = self._prepare_physical_key(key)
        with self.encode(payload, nthreads=nthreads, clevel=clevel) as encoded:
            return self._commit_group(((str(key), phys_key, None, encoded),), check_derivations=False)[0]

    def put_many(self, items, *, nthreads=None, clevel=None) -> tuple[RecordInfo, ...]:
        """Append a batch of ``(key, payload)`` records under one append lock, ``flock`` and durable sync.

        Payloads are encoded and checksummed outside the lock; the batch frame (header, payloads, TOC, and
        whole-record-CRC trailer) is written sequentially and synced once before the in-process index is updated.
        """
        entries = tuple(items)
        if not entries:
            return ()
        prepared_keys = []
        for key, _payload in entries:
            key_bytes = str(key).encode()
            if not key_bytes or len(key_bytes) > _MAX_KEY_BYTES:
                raise ValueError(f"invalid checkpoint record key: {key!r}")
            prepared_keys.append((str(key), self._prepare_physical_key(key)))
        if len(entries) == 1:
            (logical_key, phys_key) = prepared_keys[0]
            payload = entries[0][1]
            with (
                ExitStack() as stack
            ):
                enc = (
                    payload
                    if isinstance(payload, Encoded)
                    else stack.enter_context(self.encode(payload, nthreads=nthreads, clevel=clevel))
                )
                group_entries = [(logical_key, phys_key, None, enc)]
                if not self._group_commit_enabled:
                    with self._append_lock() as (fd, index):
                        return self._append_many(fd, index, [(logical_key, enc)], None, None)
                return self._commit_group(tuple(group_entries), check_derivations=False)
        with self._encode_batch(nthreads=nthreads, clevel=clevel) as batch:
            group_entries = [
                (logical_key, phys_key, None, batch.encode(payload))
                for (logical_key, phys_key), (_key, payload) in zip(prepared_keys, entries, strict=True)
            ]
            if not self._group_commit_enabled:
                with self._append_lock() as (fd, index):
                    return self._append_many(
                        fd, index, [(k, enc) for k, _pk, _id, enc in group_entries], None, None
                    )
            return self._commit_group(tuple(group_entries), check_derivations=False)

    def _commit_published(
        self, items: list[tuple[str, str, Encoded]]
    ) -> tuple[RecordInfo, ...]:
        """Commit pre-encoded ``(logical_key, derivation_identity, encoded)`` publications with group commit."""
        group_entries = tuple(
            (str(key), self._prepare_physical_key(key), str(identity), encoded)
            for key, identity, encoded in items
        )
        return self._commit_group(group_entries, check_derivations=True)

    @staticmethod
    def _encoded_size(encoded: Encoded) -> int:
        return encoded.stored_bytes

    def _gc_prefix(self) -> tuple[str, str]:
        directory, basename = os.path.split(self.path)
        return os.path.join(directory, f".{basename}.gc"), ""

    def _gc_pending_path(self) -> str:
        directory, prefix = self._gc_prefix()
        return os.path.join(directory, f"{prefix}pending.tmp")

    def _touch_gc_pending(self) -> None:
        pending_path = self._gc_pending_path()
        try:
            fd = os.open(pending_path, os.O_CREAT | os.O_WRONLY, 0o666)
            os.close(fd)
        except FileNotFoundError:
            try:
                os.makedirs(os.path.dirname(pending_path), exist_ok=True)
                fd = os.open(pending_path, os.O_CREAT | os.O_WRONLY, 0o666)
                os.close(fd)
            except OSError:
                pass
        except OSError:
            pass

    @staticmethod
    def _write_gc_request(
        stage_path: str,
        req_path: str,
        entries: tuple[tuple[str, str, str | None, Encoded], ...],
        check_derivations: bool,
        file_identity: str,
    ) -> int:
        meta_items = []
        payload_chunks: list[bytes] = []
        for logical_key, phys_key, identity, encoded in entries:
            encoded.spool.seek(0)
            raw = encoded.spool.read()
            payload_chunks.append(raw)
            meta_items.append(
                [logical_key, phys_key, identity, encoded.metadata_offset, encoded.n_buffers, encoded.decoded, len(raw)]
            )
        meta_bytes = json.dumps(
            {"pub": check_derivations, "fid": file_identity, "items": meta_items}, separators=(",", ":")
        ).encode()
        body = _GC_REQ_MAGIC + _U32.pack(len(meta_bytes)) + meta_bytes + b"".join(payload_chunks)
        packet = body + _U32.pack(zlib.crc32(body))
        # Acquire LOCK_SH on the staged inode BEFORE exposing it at req_path so a sweeping
        # leader probing LOCK_EX|LOCK_NB can never mistake a newly staged live request for dead.
        fd = os.open(stage_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o666)
        try:
            view = memoryview(packet)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            fcntl.flock(fd, fcntl.LOCK_SH)
            os.replace(stage_path, req_path)
        except BaseException:
            os.close(fd)
            try:
                os.unlink(stage_path)
            except OSError:
                pass
            raise
        return fd

    @staticmethod
    def _parse_gc_request(data: bytes):
        if len(data) < len(_GC_REQ_MAGIC) + 2 * _U32.size or data[: len(_GC_REQ_MAGIC)] != _GC_REQ_MAGIC:
            raise ValueError("corrupt group-commit request header")
        expected_crc = _U32.unpack(data[-_U32.size :])[0]
        if zlib.crc32(data[: -_U32.size]) != expected_crc:
            raise ValueError("corrupt group-commit request checksum")
        meta_len = _U32.unpack_from(data, len(_GC_REQ_MAGIC))[0]
        meta_start = len(_GC_REQ_MAGIC) + _U32.size
        meta_end = meta_start + meta_len
        if meta_end > len(data) - _U32.size:
            raise ValueError("truncated group-commit request metadata")
        meta = json.loads(data[meta_start:meta_end].decode())
        check_derivations = bool(meta["pub"])
        file_identity = meta.get("fid")
        pos = meta_end
        entries = []
        total_payload = 0
        for logical_key, phys_key, identity, meta_off, n_buffers, decoded, raw_len in meta["items"]:
            end_pos = pos + raw_len
            if end_pos > len(data) - _U32.size:
                raise ValueError("truncated group-commit request payload")
            raw_slice = data[pos:end_pos]
            pos = end_pos
            total_payload += raw_len
            entries.append(
                (
                    logical_key,
                    phys_key,
                    identity,
                    Encoded(io.BytesIO(raw_slice), meta_off, n_buffers, decoded, raw_len, zlib.crc32(raw_slice)),
                )
            )
        return check_derivations, file_identity, tuple(entries), total_payload

    @classmethod
    def _read_gc_request(cls, req_path: str):
        with open(req_path, "rb") as handle:
            data = handle.read()
        return cls._parse_gc_request(data)

    @classmethod
    def _read_gc_request_fd(cls, fd: int):
        chunks = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        data = chunks[0] if len(chunks) == 1 else b"".join(chunks)
        return cls._parse_gc_request(data)

    @staticmethod
    def _write_gc_done(reply_path: str, done_path: str, status: str, payload: Any) -> None:
        encoded = json.dumps([status, payload], separators=(",", ":")).encode()
        try:
            with open(reply_path, "wb") as handle:
                handle.write(encoded)
            os.replace(reply_path, done_path)
        except BaseException:
            try:
                os.unlink(reply_path)
            except OSError:
                pass
            raise

    @staticmethod
    def _consume_gc_done(done_path: str) -> tuple[tuple[RecordInfo, ...], int] | None:
        try:
            with open(done_path, "rb") as handle:
                data = handle.read()
        except FileNotFoundError:
            return None
        try:
            os.unlink(done_path)
        except FileNotFoundError:
            pass
        status, payload = json.loads(data.decode())
        if status == "mismatch":
            raise CheckpointMismatch(payload)
        if status == "error":
            raise RuntimeError(payload)
        if isinstance(payload, dict):
            rows = payload["infos"]
            committed_end = int(payload["end"])
        else:
            rows = payload
            committed_end = 0
        return tuple(RecordInfo(*row) for row in rows), committed_end

    def _apply_gc_done(
        self,
        index,
        done: tuple[tuple[RecordInfo, ...], int],
        *,
        fd: int | None = None,
    ) -> tuple[RecordInfo, ...]:
        """Bring this process's index past the leader's commit offset so read-your-own-writes
        survives a lagging parallel-FS st_size attribute."""
        infos, committed_end = done
        with index.lock:
            stale = index.end < committed_end or any(
                (existing := index.records.get(info.key)) is None or info.seq > existing.seq
                for info in infos
            )
        if stale:
            if fd is not None:
                with index.lock:
                    self._refresh(index, fd, allow_lock_retry=False)
            else:
                self._refresh_reads()
        return infos

    def _check_existing_publication(self, handle, info: RecordInfo, expected: str, label: str) -> None:
        saved = self._decode(handle, info, 1, items=("publication_schema", "derivation"))
        if not isinstance(saved, dict) or saved.get("publication_schema") != 1:
            raise CheckpointMismatch(f"{label}: not a supported 4.0 publication")
        actual = saved.get("derivation")
        if actual != expected:
            raise CheckpointMismatch(f"{label}: derivation {actual} differs from expected {expected}")

    def _refresh_and_recover_locked(self, fd, index) -> None:
        """Refresh the readable prefix and discard a genuine torn tail. Only a sync establishes durability."""
        with index.lock:
            size = self._refresh(index, fd, allow_lock_retry=False)
            if index.header is None:
                raise ValueError(f"{self.path}: not a checkpoint container (missing header)")
            if size > index.end:
                if not _torn(fd, index.end, size, index.next_seq):
                    raise ValueError(
                        f"{self.path}: corrupt checkpoint container at byte {index.end} "
                        "(not an interrupted append); refusing to truncate"
                    )
                os.ftruncate(fd, index.end)
                warnings.warn(
                    f"{self.path}: discarded an incomplete record "
                    f"({size - index.end} bytes) left by an interrupted writer",
                    RuntimeWarning,
                    stacklevel=3,
                )

    def _execute_group_locked(
        self,
        fd,
        index,
        leader_entries: tuple[tuple[str, str, str | None, Encoded], ...],
        leader_check_derivations: bool,
        sweep_peers: bool,
    ) -> tuple[RecordInfo, ...]:
        """Apply leader's request (if non-empty) plus any queued peer requests under one ``flock`` and sync."""
        self._refresh_and_recover_locked(fd, index)

        # Each request is (peer_paths_or_None, check_derivations, entries).
        requests: list[tuple[tuple[str, str, str] | None, bool, tuple[tuple[str, str, str | None, Encoded], ...]]] = []
        if leader_entries:
            requests.append((None, leader_check_derivations, leader_entries))
        corrupt_peers: list[tuple[str, str, str, str]] = []
        remaining_peers = False
        if sweep_peers:
            directory, prefix = self._gc_prefix()
            # Unlink pending marker BEFORE scandir so any peer staging concurrently re-creates it.
            try:
                os.unlink(self._gc_pending_path())
            except FileNotFoundError:
                pass
            batch_bytes = sum(self._encoded_size(enc) for _, _, _, enc in leader_entries)
            try:
                with os.scandir(directory) as entries:
                    peer_names = sorted(
                        entry.name
                        for entry in entries
                        if (not prefix or entry.name.startswith(prefix)) and entry.name.endswith(".req.tmp")
                    )
            except OSError:
                peer_names = []
            with index.lock:
                current_file_id = index.header["identity"]
            for name in peer_names:
                req_path = os.path.join(directory, name)
                stem = name[: -len(".req.tmp")]
                reply_path = os.path.join(directory, stem + ".reply.tmp")
                done_path = os.path.join(directory, stem + ".done.tmp")
                try:
                    try:
                        probe_fd = os.open(req_path, os.O_RDWR)
                    except PermissionError:
                        probe_fd = os.open(req_path, os.O_RDONLY)
                except FileNotFoundError:
                    continue
                try:
                    # Live requesters hold LOCK_SH on req_path while waiting. Acquiring
                    # LOCK_EX|LOCK_NB proves the requester is dead/gone, so discard without committing.
                    try:
                        fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        try:
                            os.unlink(req_path)
                        except FileNotFoundError:
                            pass
                        finally:
                            fcntl.flock(probe_fd, fcntl.LOCK_UN)
                        continue
                    try:
                        peer_pub, peer_file_id, peer_entries, peer_bytes = self._read_gc_request_fd(probe_fd)
                    except Exception as error:
                        corrupt_peers.append((req_path, reply_path, done_path, str(error)))
                        continue
                finally:
                    os.close(probe_fd)
                if peer_file_id != current_file_id:
                    try:
                        os.unlink(req_path)
                    except FileNotFoundError:
                        pass
                    continue
                if batch_bytes + peer_bytes > _GC_MAX_BATCH_BYTES and requests:
                    remaining_peers = True
                    break
                batch_bytes += peer_bytes
                requests.append(((req_path, reply_path, done_path), peer_pub, peer_entries))
            if remaining_peers:
                self._touch_gc_pending()

        if not requests and not corrupt_peers:
            return ()

        # Validate & stage all requests atomically per request.
        to_append: list[tuple[str, Encoded]] = []
        # Map physical key -> (derivation_id, slot_index_in_to_append) for staged publications.
        staged_pub: dict[str, tuple[str, int]] = {}
        raw_touched: set[str] = set()
        # Per-request resolution plan: (peer_paths, outcome_kind, plan_or_msg)
        # plan_or_msg for "ok" is list of ("existing", RecordInfo) | ("slot", int).
        plans: list[tuple[tuple[str, str, str] | None, str, Any]] = []
        deferred_any = False
        read_handle = None
        try:
            for peer_paths, check_derivations, req_entries in requests:
                if not check_derivations:
                    # Raw put/put_many: if a peer touches a key already staged for publication in this batch,
                    # defer that peer to the next lock holder to keep semantics strictly ordered.
                    if peer_paths is not None and any(pk in staged_pub for _, pk, _, _ in req_entries):
                        deferred_any = True
                        continue
                    req_plan = []
                    for _logical, phys_key, _id, enc in req_entries:
                        slot = len(to_append)
                        to_append.append((phys_key, enc))
                        raw_touched.add(phys_key)
                        req_plan.append(("slot", slot))
                    plans.append((peer_paths, "ok", req_plan))
                    continue

                # Derivation-checked publish / publish_many: check all keys before staging any.
                if peer_paths is not None and any(pk in raw_touched for _, pk, _, _ in req_entries):
                    deferred_any = True
                    continue
                req_plan = []
                new_items: list[tuple[str, str, Encoded]] = []
                local_staged: dict[str, tuple[str, int]] = {}
                mismatch_msg: str | None = None
                try:
                    for logical_key, phys_key, expected_id, enc in req_entries:
                        assert expected_id is not None
                        with index.lock:
                            existing = index.records.get(phys_key)
                        if existing is not None:
                            if read_handle is None:
                                read_handle = open(self.path, "rb")
                            self._check_existing_publication(
                                read_handle, existing, expected_id, f"{self.label}:{logical_key}"
                            )
                            req_plan.append(("existing", existing))
                        elif phys_key in staged_pub:
                            prev_id, prev_slot = staged_pub[phys_key]
                            if prev_id != expected_id:
                                raise CheckpointMismatch(
                                    f"{self.label}:{logical_key}: derivation {prev_id} differs from expected {expected_id}"
                                )
                            req_plan.append(("slot", prev_slot))
                        elif phys_key in local_staged:
                            prev_id, prev_slot = local_staged[phys_key]
                            if prev_id != expected_id:
                                raise CheckpointMismatch(
                                    f"{self.label}:{logical_key}: derivation {prev_id} differs from expected {expected_id}"
                                )
                            req_plan.append(("slot", prev_slot))
                        else:
                            slot = len(to_append) + len(new_items)
                            local_staged[phys_key] = (expected_id, slot)
                            new_items.append((phys_key, expected_id, enc))
                            req_plan.append(("slot", slot))
                except CheckpointMismatch as error:
                    mismatch_msg = str(error)

                if mismatch_msg is not None:
                    plans.append((peer_paths, "mismatch", mismatch_msg))
                else:
                    for phys_key, expected_id, enc in new_items:
                        slot = len(to_append)
                        to_append.append((phys_key, enc))
                        staged_pub[phys_key] = (expected_id, slot)
                    plans.append((peer_paths, "ok", req_plan))
        finally:
            if read_handle is not None:
                read_handle.close()

        if deferred_any:
            self._touch_gc_pending()

        appended: tuple[RecordInfo, ...] = ()
        if to_append:
            appended = self._append_records(fd, index, to_append, None, None)
        elif any(status == "ok" for _, status, _ in plans):
            # A writer can die between the trailer and fdatasync. A complete duplicate
            # must be durable before notifying any peer, even without a new append.
            with index.lock:
                sync_end = index.end
            self._sync(fd, index, sync_end)

        # Deliver results to peers only AFTER _append_records (and its durable _sync) has succeeded.
        # Unlink req_path BEFORE publishing done_path so a leader crash between them cannot leave
        # an already-answered request behind to be swept and replayed by a later writer.
        for req_path, reply_path, done_path, err_msg in corrupt_peers:
            try:
                os.unlink(req_path)
            except FileNotFoundError:
                pass
            self._write_gc_done(reply_path, done_path, "error", err_msg)

        leader_result: tuple[RecordInfo, ...] = ()
        leader_mismatch: str | None = None
        for peer_paths, outcome, payload in plans:
            if outcome == "mismatch":
                if peer_paths is None:
                    leader_mismatch = payload
                else:
                    req_path, reply_path, done_path = peer_paths
                    try:
                        os.unlink(req_path)
                    except FileNotFoundError:
                        pass
                    self._write_gc_done(reply_path, done_path, "mismatch", payload)
                continue
            infos = tuple(info if kind == "existing" else appended[info] for kind, info in payload)
            if peer_paths is None:
                leader_result = infos
            else:
                req_path, reply_path, done_path = peer_paths
                try:
                    os.unlink(req_path)
                except FileNotFoundError:
                    pass
                with index.lock:
                    done_end = int(index.end)
                self._write_gc_done(
                    reply_path,
                    done_path,
                    "ok",
                    {"end": done_end, "infos": [info._to_row() for info in infos]},
                )

        if leader_mismatch is not None:
            raise CheckpointMismatch(leader_mismatch)
        return leader_result

    def _commit_group(
        self,
        entries: tuple[tuple[str, str, str | None, Encoded], ...],
        *,
        check_derivations: bool,
    ) -> tuple[RecordInfo, ...]:
        """Commit encoded records, using zero-overhead direct path when uncontended and
        cross-process/thread group commit when the container lock is contended."""
        if not self._group_commit_enabled or not os.path.exists(self.path):
            with self._append_lock() as (fd, index):
                phys_index = getattr(index, "physical", index)
                return self._execute_group_locked(fd, phys_index, entries, check_derivations, sweep_peers=False)

        total_bytes = sum(self._encoded_size(enc) for _, _, _, enc in entries)
        if total_bytes > _GC_MAX_REQ_BYTES:
            with self._append_lock() as (fd, index):
                phys_index = getattr(index, "physical", index)
                return self._execute_group_locked(fd, phys_index, entries, check_derivations, sweep_peers=False)

        index = _index(self.path)
        # Lockless pre-refresh outside flock so cold workers never scan megabytes while blocking peers.
        with self._refreshed_lock(index, verify=True):
            pass

        # Fast uncontended attempt: non-blocking append_lock + non-blocking flock.
        got_thread_lock = index.append_lock.acquire(blocking=False)
        fd = None
        if got_thread_lock:
            try:
                if not os.path.exists(self.path):
                    self._create()
                fd = os.open(self.path, os.O_RDWR)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(fd)
                    fd = None
                else:
                    # Idempotent LOCK_EX call (1 us) keeps blocking-flock observers consistent.
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    try:
                        sweep_now = os.path.exists(self._gc_pending_path())
                        return self._execute_group_locked(
                            fd, index, entries, check_derivations, sweep_peers=sweep_now
                        )
                    finally:
                        fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                if fd is not None:
                    os.close(fd)
                    fd = None
                index.append_lock.release()

        # Contended path: stage our pre-encoded request so the next leader sweeps all queued peers into one
        # atomic _BATCH_MAGIC append. Waiters hold LOCK_SH on req_path so a leader can discard dead requests
        # via LOCK_EX|LOCK_NB, poll .done.tmp (1 us, zero flock needed once served), and try LOCK_EX|LOCK_NB
        # on the container every ~1 ms so one waiter becomes leader the instant the active lock clears.
        with index.lock:
            file_identity = index.header["identity"] if index.header is not None else None
        if file_identity is None:
            with self._append_lock() as (blk_fd, blk_index):
                phys_index = getattr(blk_index, "physical", blk_index)
                return self._execute_group_locked(blk_fd, phys_index, entries, check_derivations, sweep_peers=False)

        directory, prefix = self._gc_prefix()
        token = f"{time.monotonic_ns():020x}.{os.getpid()}.{threading.get_ident()}.{os.urandom(4).hex()}"
        stage_path = os.path.join(directory, f"{prefix}{token}.stage.tmp")
        req_path = os.path.join(directory, f"{prefix}{token}.req.tmp")
        done_path = os.path.join(directory, f"{prefix}{token}.done.tmp")
        req_fd: int | None = None
        try:
            os.makedirs(directory, exist_ok=True)
            req_fd = self._write_gc_request(stage_path, req_path, entries, check_derivations, file_identity)
            self._touch_gc_pending()
        except OSError:
            if req_fd is not None:
                os.close(req_fd)
                req_fd = None
            try:
                os.unlink(req_path)
            except OSError:
                pass
            # Staging failed (e.g. read-only dir): fall back to ordinary blocking append lock.
            with self._append_lock() as (blk_fd, blk_index):
                phys_index = getattr(blk_index, "physical", blk_index)
                return self._execute_group_locked(blk_fd, phys_index, entries, check_derivations, sweep_peers=False)
        except BaseException:
            if req_fd is not None:
                os.close(req_fd)
                req_fd = None
            try:
                os.unlink(req_path)
            except OSError:
                pass
            raise

        wait_start = time.perf_counter()
        delay = 0.0005
        fd = None
        served = False
        try:
            while True:
                done_result = self._consume_gc_done(done_path)
                if done_result is not None:
                    served = True
                    _record_publish_time("lock_wait_seconds", time.perf_counter() - wait_start)
                    return self._apply_gc_done(index, done_result)
                if index.append_lock.acquire(blocking=False):
                    try:
                        done_result = self._consume_gc_done(done_path)
                        if done_result is not None:
                            served = True
                            _record_publish_time("lock_wait_seconds", time.perf_counter() - wait_start)
                            return self._apply_gc_done(index, done_result)
                        if not os.path.exists(self.path):
                            self._create()
                        fd = os.open(self.path, os.O_RDWR)
                        try:
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            os.close(fd)
                            fd = None
                        else:
                            _record_publish_time("lock_wait_seconds", time.perf_counter() - wait_start)
                            try:
                                done_result = self._consume_gc_done(done_path)
                                if done_result is not None:
                                    served = True
                                    return self._apply_gc_done(index, done_result, fd=fd)
                                try:
                                    os.unlink(req_path)
                                except FileNotFoundError:
                                    pass
                                if req_fd is not None:
                                    os.close(req_fd)
                                    req_fd = None
                                served = True
                                return self._execute_group_locked(
                                    fd, index, entries, check_derivations, sweep_peers=True
                                )
                            finally:
                                fcntl.flock(fd, fcntl.LOCK_UN)
                    finally:
                        if fd is not None:
                            os.close(fd)
                            fd = None
                        index.append_lock.release()
                time.sleep(delay)
                if delay < 0.002:
                    delay = min(0.002, delay * 1.5)
        finally:
            if fd is not None:
                os.close(fd)
            if req_fd is not None:
                os.close(req_fd)
            if not served:
                for path in (req_path, done_path):
                    try:
                        os.unlink(path)
                    except OSError:
                        pass

    def put_once(self, key, payload, *, nthreads=None):
        """Bind ``key`` to a JSON-compatible payload, exactly once; return the bound payload.

        The check and the append are atomic across threads, processes and nodes. An existing record must equal
        ``payload`` as canonical JSON, else CheckpointMismatch.
        """
        expected = canonical_json(payload)
        with self.encode(payload, nthreads=nthreads) as encoded, self._append_lock() as (fd, index):
            phys_index = getattr(index, "physical", index)
            with phys_index.lock:
                existing = index.records.get(key)
            if existing is None:
                self._append(fd, index, key, encoded, None, None)
                return payload
            bound = self._read(existing, 1)
        if canonical_json(bound) != expected:
            raise CheckpointMismatch(
                f"{self.label}: checkpoint record {key!r} does not match this run; use a new output root"
            )
        return bound

    def _create(self):
        """Publish a new container with its complete header (atomic: link)."""
        directory = os.path.dirname(self.path)
        temporary = os.path.join(
            directory, f".{os.path.basename(self.path)}.{os.getpid()}.{threading.get_ident()}.{os.urandom(4).hex()}.tmp"
        )
        fd = -1
        for attempt in range(6):
            if directory:
                try:
                    os.makedirs(directory, exist_ok=True)
                except FileNotFoundError:
                    if attempt == 5:
                        raise
                    continue
            try:
                fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
                break
            except FileNotFoundError:
                if attempt == 5:
                    raise
        try:
            try:
                _pwrite_all(fd, _file_header(self.kind, self.name, os.urandom(16)), 0)
                _fsync(fd)
            finally:
                os.close(fd)
            try:
                os.link(temporary, self.path)
            except FileExistsError:
                pass
        finally:
            os.unlink(temporary)

    @contextmanager
    def _append_lock(self):
        """Yield a current, recovered index under append locks; make successful publications durable before unlock.

        Each Format-2 frame is written sequentially and synced once (``_sync``) before ``flock`` and
        ``append_lock`` are released so no other node can observe an unsynced commit or overwrite its bytes.
        Duplicate publications also sync if needed before returning.
        """
        index = _index(self.path)
        if os.path.exists(self.path):
            with self._refreshed_lock(index, verify=True):
                pass
        fd = None
        try:
            with _timed_lock(index.append_lock):
                if not os.path.exists(self.path):
                    self._create()
                fd = os.open(self.path, os.O_RDWR)
                start = time.perf_counter()
                fcntl.flock(fd, fcntl.LOCK_EX)
                _record_publish_time("lock_wait_seconds", time.perf_counter() - start)
                try:
                    self._refresh_and_recover_locked(fd, index)
                    yield fd, index
                    with index.lock:
                        end = index.end
                        needs_sync = index.durable_end < end
                    if needs_sync:
                        self._sync(fd, index, end)
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            if fd is not None:
                os.close(fd)

    def _sync(self, fd, index, end):
        """Make complete headers up to ``end`` durable while holding ``append_lock`` and ``flock``."""
        with index.lock:
            if index.durable_end >= end:
                return
            covered = max(index.end, end)
            inode = index.inode
        _fsync(fd)
        with index.lock:
            if index.inode == inode:
                index.durable_end = max(index.durable_end, covered)

    @staticmethod
    def _write_frame(
        fd: int,
        offset: int,
        header_full: bytes,
        encoded_items: list[tuple[bytes, Encoded]],
        toc_bytes: bytes,
        trailer_full: bytes,
    ) -> None:
        """Write a Format-2 frame sequentially (single ``pwritev`` when all payloads are in memory; trailer last)."""
        if hasattr(os, "pwritev") and all(not getattr(enc.spool, "_rolled", False) for _, enc in encoded_items):
            with ExitStack() as views:
                parts: list[Any] = [header_full]
                for _, enc in encoded_items:
                    raw = getattr(enc.spool, "_file", enc.spool)
                    parts.append(views.enter_context(raw.getbuffer()))
                if toc_bytes:
                    parts.append(toc_bytes)
                parts.append(trailer_full)
                _pwritev_all(fd, parts, offset)
            return
        pos = _pwrite_all(fd, header_full, offset)
        for _, enc in encoded_items:
            spool = enc.spool
            if not getattr(spool, "_rolled", False):
                raw = getattr(spool, "_file", spool)
                with raw.getbuffer() as view:
                    pos = _pwrite_all(fd, view, pos)
            else:
                spool.seek(0)
                while chunk := spool.read(_COPY_BYTES):
                    pos = _pwrite_all(fd, chunk, pos)
        if toc_bytes:
            pos = _pwrite_all(fd, toc_bytes, pos)
        _pwrite_all(fd, trailer_full, pos)

    def _append_records(self, fd, index, items, nthreads, clevel) -> tuple[RecordInfo, ...]:
        if not items:
            return ()
        prepared: list[tuple[bytes, Any]] = []
        for key, payload in items:
            key_bytes = str(key).encode()
            if not key_bytes or len(key_bytes) > _MAX_KEY_BYTES:
                raise ValueError(f"invalid checkpoint record key: {key!r}")
            prepared.append((key_bytes, payload))
        count = len(prepared)
        if count > 0xFFFFFFFF:
            raise ValueError(f"checkpoint batch exceeds maximum item count ({count})")
        with (
            self._encode_batch(nthreads=nthreads, clevel=clevel)
            if count > 1
            else ExitStack()
        ) as spool_ctx:
            encoded_items: list[tuple[bytes, Encoded]] = [
                (
                    key_bytes,
                    spool_ctx.encode(payload)
                    if isinstance(spool_ctx, _BatchSpool)
                    else (
                        payload
                        if isinstance(payload, Encoded)
                        else spool_ctx.enter_context(self.encode(payload, nthreads=nthreads, clevel=clevel))
                    ),
                )
                for key_bytes, payload in prepared
            ]
            # Fixed before anything is written: once the frame reaches the file, a reader thread of this
            # process may index complete records and advance the index.
            with index.lock:
                offset, seq = index.end, index.next_seq
            written = time.time()
            toc_bytes = b""
            if count == 1:
                key_bytes, enc = encoded_items[0]
                payload_offset = offset + _RECORD.size + len(key_bytes) + _U32.size
                identity = os.urandom(16)
                header = (
                    _RECORD.pack(
                        _RECORD_MAGIC,
                        seq,
                        written,
                        enc.stored_bytes,
                        enc.decoded,
                        enc.metadata_offset,
                        enc.n_buffers,
                        identity,
                        len(key_bytes),
                    )
                    + key_bytes
                )
                header_crc = zlib.crc32(header)
                header_crc_bytes = _U32.pack(header_crc)
                header_full = header + header_crc_bytes
                record_crc = _crc32_combine(zlib.crc32(header_crc_bytes, header_crc), enc.crc, enc.stored_bytes)
                end = payload_offset + enc.stored_bytes + _TRAILER_SIZE
                trailer = _TRAILER.pack(_TRAILER_MAGIC, seq, end - offset, header_crc, record_crc)
                infos_tuple = (
                    RecordInfo(
                        key=key_bytes.decode(),
                        seq=seq,
                        offset=offset,
                        stored_bytes=enc.stored_bytes,
                        decoded_bytes=enc.decoded,
                        written_utc=written,
                        identity=identity.hex(),
                        payload_offset=payload_offset,
                        metadata_offset=enc.metadata_offset,
                        n_buffers=enc.n_buffers,
                    ),
                )
            else:
                batch_payload_start = offset + _BATCH_HEADER_SIZE
                toc_parts: list[bytes] = []
                infos: list[RecordInfo] = []
                rel = 0
                for i, (key_bytes, enc) in enumerate(encoded_items):
                    identity = os.urandom(16)
                    toc_parts.append(
                        _BATCH_ITEM.pack(
                            rel,
                            enc.stored_bytes,
                            enc.decoded,
                            enc.metadata_offset,
                            enc.n_buffers,
                            identity,
                            len(key_bytes),
                        )
                        + key_bytes
                    )
                    infos.append(
                        RecordInfo(
                            key=key_bytes.decode(),
                            seq=seq + i,
                            offset=offset,
                            stored_bytes=enc.stored_bytes,
                            decoded_bytes=enc.decoded,
                            written_utc=written,
                            identity=identity.hex(),
                            payload_offset=batch_payload_start + rel,
                            metadata_offset=enc.metadata_offset,
                            n_buffers=enc.n_buffers,
                        )
                    )
                    rel += enc.stored_bytes
                toc_bytes = b"".join(toc_parts)
                toc_crc = zlib.crc32(toc_bytes)
                stored_total = rel + len(toc_bytes)
                batch_header = _BATCH.pack(_BATCH_MAGIC, seq, written, stored_total, rel, count, toc_crc)
                header_crc = zlib.crc32(batch_header)
                header_crc_bytes = _U32.pack(header_crc)
                header_full = batch_header + header_crc_bytes
                record_crc = zlib.crc32(header_crc_bytes, header_crc)
                for _, enc in encoded_items:
                    record_crc = _crc32_combine(record_crc, enc.crc, enc.stored_bytes)
                record_crc = _crc32_combine(record_crc, toc_crc, len(toc_bytes))
                end = batch_payload_start + stored_total + _TRAILER_SIZE
                trailer = _TRAILER.pack(_TRAILER_MAGIC, seq + count - 1, end - offset, header_crc, record_crc)
                infos_tuple = tuple(infos)
            self._write_frame(fd, offset, header_full, encoded_items, toc_bytes, trailer + _U32.pack(zlib.crc32(trailer)))
        # Make the frame durable under append_lock + flock BEFORE mutating the in-process index.
        self._sync(fd, index, end)
        st = os.fstat(fd)
        # Absolute, not incremental: a reader thread of this process may have indexed the record
        # already (its scan holds only index.lock).
        with index.lock:
            for info in infos_tuple:
                index.records[info.key] = info
            index.next_seq = seq + count
            index.end = end
            index.stat_size = max(st.st_size, end)
            index.ctime_ns = st.st_ctime_ns
            index.mtime_ns = st.st_mtime_ns
        return infos_tuple

    def _append_many(self, fd, index, items, nthreads, clevel) -> tuple[RecordInfo, ...]:
        physical_index = getattr(index, "physical", index)
        if hasattr(self, "physical_key"):
            items = tuple((self.physical_key(key), payload) for key, payload in items)
        return self._append_records(fd, physical_index, items, nthreads, clevel)

    def _append(self, fd, index, key, payload, nthreads, clevel):
        return self._append_records(fd, index, ((key, payload),), nthreads, clevel)[0]


__all__ = [
    "CheckpointMismatch", "RecordInfo", "CheckpointFile", "CONTAINER_KINDS",
    "PublishTiming", "capture_publish_timing",
]


class _BatchReader:
    """CheckpointFile.batch's reader: info() and _read() of one container snapshot through one handle."""

    def __init__(self, file, records, handle, *, verified=True):
        self.file = file
        self.records = records
        self.handle = handle
        self._verified = verified

    def info(self, key):
        return self.records.get(key)

    def _read(self, info, nthreads, items=None, out=None, *, path=(), metadata_only=False, check=None):
        return self.file._decode(
            self.handle, info, nthreads, items, out, path=path, metadata_only=metadata_only, check=check
        )
