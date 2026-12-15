"""Append-only checkpoint containers (container format 1).

A container is one file holding a sequence of immutable records, each a key and one encoded payload
(store.codec). Committed bytes are never modified: a newer record supersedes an older one with the same key
(the latest complete record wins). Layout: a file header (magic, format version, kind, name, file identity, CRC),
then single records of

    header   magic (HRCKREC1), sequence, written time, stored and decoded payload bytes, payload layout,
             record identity, key, header CRC
    payload  store.codec payload
    trailer  magic, sequence, record length, header CRC, trailer CRC

or atomic multi-record batch records (for multi-item ``put_many``) of

    header   magic (HRCKBAT1), base sequence, written time, total stored bytes, TOC offset, item count,
             TOC CRC, header CRC (fixed 52 bytes)
    payload  concatenated store.codec payloads for all M items, followed by a CRC-checked TOC table
    trailer  magic, final sequence (base + M - 1), record length, header CRC, trailer CRC

A single or batch record is valid only once its trailer and single validating header are complete. An interruption
can leave an unacknowledged suffix: readers ignore it, and the next writer truncates it (with one warning) before
appending.

Appends are serialised by a per-process thread lock plus ``flock`` on the file (coherent across nodes on a shared
filesystem whose locks are cluster-wide), so threads, processes and nodes may append to one file. Inside the lock a
writer refreshes its index to the end of data as reads see it (a size attribute may lag another node's append),
truncates a torn tail, and appends its pre-encoded record or batch. The payload (and TOC, for batches) plus trailer
fsync precedes the single validating header; the final header fsync completes before the append lock and ``flock``
are released and before the in-process index is updated. Every publisher waits for a sync covering its header before
returning. Readers take no lock: they index complete records only, by scanning record headers, batch TOCs and
trailers (never payloads), and refresh incrementally from the last indexed end. Indexes are cached per process.
"""

from __future__ import annotations

import fcntl
import io
import json
import os
import shutil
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

CONTAINER_VERSION = 1

CONTAINER_KINDS = ("run", "contig")

# File header: magic, format version, kind, file identity, name length; then the UTF-8 name and a CRC32 of
# everything before it.
_FILE_MAGIC = b"HRCKFILE"
_FILE_HEADER = struct.Struct("<8sHB16sH")

# Record header: magic, sequence, written (UNIX seconds), stored payload bytes, decoded bytes, metadata offset
# (from the payload start), buffer count, record identity, key length; then the UTF-8 key and a CRC32.
_RECORD_MAGIC = b"HRCKREC1"
_RECORD = struct.Struct("<8sQdQQQQ16sH")

# Batch record header (atomic multi-record appends): magic, base sequence, written (UNIX seconds), total stored
# bytes (all item payloads + TOC), TOC offset from batch payload start, item count (>= 2), TOC CRC32; then a
# header CRC32 (fixed 52 bytes total).
_BATCH_MAGIC = b"HRCKBAT1"
_BATCH = struct.Struct("<8sQdQQII")
# Batch TOC entry: payload offset relative to batch payload start, stored bytes, decoded bytes, metadata offset
# (from item payload start), buffer count, record identity, key length; then the UTF-8 key.
_BATCH_ITEM = struct.Struct("<QQQQQ16sH")

# Trailer: magic, sequence (record seq or batch last seq), record length, header CRC; then its own CRC32.
_TRAILER_MAGIC = b"HRCKEND1"
_TRAILER = struct.Struct("<8sQQI")

_U32 = struct.Struct("<I")
_BATCH_HEADER_SIZE = _BATCH.size + _U32.size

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


@dataclass
class Encoded:
    """A record payload encoded before the append lock (Container.encode); offsets relative to its start."""

    spool: Any
    metadata_offset: int
    n_buffers: int
    decoded: int

    def __enter__(self) -> Encoded:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.spool.close()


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


_INDEXES: dict[str, _Index] = {}
_INDEXES_GUARD = threading.Lock()


def _forget_indexes():
    # A forked child must not inherit locks another thread may hold.
    global _INDEXES_GUARD
    _INDEXES.clear()
    _INDEXES_GUARD = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_indexes)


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
    count = len(os.pread(fd, _DATA_END_CHUNK, position))
    if start and not count:
        return None
    position += count
    while count:
        count = len(os.pread(fd, _DATA_END_CHUNK, position))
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
    magic, _version, _kind, file_identity, _name_length = _FILE_HEADER.unpack(fixed)
    if magic != _FILE_MAGIC:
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
        raise ValueError(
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
    trailer = window.read(trailer_offset, _TRAILER.size + _U32.size)
    if trailer is None:
        return None
    end = trailer_offset + _TRAILER.size + _U32.size
    last_seq = seq + count - 1
    if (
        _TRAILER.unpack(trailer[: _TRAILER.size]) != (_TRAILER_MAGIC, last_seq, end - offset, header_crc)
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
    trailer = window.read(trailer_offset, _TRAILER.size + _U32.size)
    if trailer is None:
        return None
    end = trailer_offset + _TRAILER.size + _U32.size
    if (
        _TRAILER.unpack(trailer[: _TRAILER.size]) != (_TRAILER_MAGIC, seq, end - offset, header_crc)
        or zlib.crc32(trailer[: _TRAILER.size]) != _U32.unpack(trailer[_TRAILER.size :])[0]
    ):
        return None
    if seq != expected_seq:
        raise ValueError(
            f"{path}: corrupt checkpoint container (record {seq} at byte {offset}, expected record {expected_seq})"
        )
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


def _scan(index, fd, size, path):
    """Index the complete records in [index.end, size); stop at an incomplete one."""
    window = _Window(fd, size)
    if index.header is None:
        index.header, index.end = _parse_file_header(window, path)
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


def _is_zero_padded_prefix(actual, expected):
    """Whether ``actual`` is a prefix of ``expected`` followed by zero bytes."""
    if len(actual) != len(expected):
        return False
    return any(actual == expected[:n] + bytes(len(expected) - n) for n in range(len(expected) + 1))


def _eof_trailer(window, offset, size):
    """Unpacked (seq, length, header_crc) if a valid trailer at EOF spans [offset, size), else None."""
    trailer_size = _TRAILER.size + _U32.size
    length = size - offset
    if length <= _RECORD.size + _U32.size + trailer_size:
        return None
    tail = window.read(size - trailer_size, trailer_size)
    if tail is None or len(tail) != trailer_size:
        return None
    end_magic, end_seq, rec_length, expected_crc = _TRAILER.unpack(tail[: -_U32.size])
    if (
        end_magic == _TRAILER_MAGIC
        and rec_length == length
        and zlib.crc32(tail[: -_U32.size]) == _U32.unpack(tail[-_U32.size :])[0]
    ):
        return end_seq, rec_length, expected_crc
    return None


def _torn_batch_prefix(window, offset, batch_hdr, end_seq, rec_length, expected_crc, expected_seq):
    """Whether ``batch_hdr`` (52 bytes) is a zero-padded partial Phase-2 batch header for a durable trailer."""
    trailer_size = _TRAILER.size + _U32.size
    implied_stored = rec_length - _BATCH_HEADER_SIZE - trailer_size
    if implied_stored <= 0:
        return False
    if end_seq < 2:
        return False
    if expected_seq is not None and not (
        1 <= expected_seq < end_seq and end_seq - expected_seq + 1 <= 0xFFFFFFFF
    ):
        return False
    min_count = (end_seq - expected_seq + 1) if expected_seq is not None else 2
    if implied_stored < min_count * (_BATCH_ITEM.size + 1):
        return False
    magic_bytes = batch_hdr[: len(_BATCH_MAGIC)]
    if magic_bytes != _BATCH_MAGIC:
        return _is_zero_padded_prefix(magic_bytes, _BATCH_MAGIC) and not any(batch_hdr[len(_BATCH_MAGIC) :])
    actual_crc = batch_hdr[_BATCH.size :]
    expected_crc_bytes = _U32.pack(expected_crc)
    if actual_crc == expected_crc_bytes:
        # Intact header CRC on a batch with a valid trailer: committed corruption, not a torn write.
        return False
    _magic, seq, _written, stored_total, toc_offset, count, toc_crc = _BATCH.unpack(batch_hdr[: _BATCH.size])
    if not any(batch_hdr[8:]):
        return True
    if not any(batch_hdr[16:]):
        if expected_seq is not None:
            return expected_seq < end_seq and _is_zero_padded_prefix(batch_hdr[8:16], struct.pack("<Q", expected_seq))
        return seq < end_seq
    if not (1 <= seq < end_seq) or (expected_seq is not None and seq != expected_seq):
        return False
    implied_count = end_seq - seq + 1
    if implied_count < 2 or implied_count > 0xFFFFFFFF:
        return False
    if not any(batch_hdr[24:]):
        return True
    if not any(batch_hdr[32:]):
        return _is_zero_padded_prefix(batch_hdr[24:32], struct.pack("<Q", implied_stored))
    if stored_total != implied_stored:
        return False
    if not any(batch_hdr[40:]):
        return 0 <= toc_offset < implied_stored
    if not (0 <= toc_offset < implied_stored):
        return False
    if not any(batch_hdr[44:]):
        return _is_zero_padded_prefix(batch_hdr[40:44], struct.pack("<I", implied_count))
    if count != implied_count:
        return False
    toc_bytes = window.read(offset + _BATCH_HEADER_SIZE + toc_offset, implied_stored - toc_offset)
    if toc_bytes is None:
        return False
    actual_toc_crc = zlib.crc32(toc_bytes)
    if not any(actual_crc):
        if _is_zero_padded_prefix(batch_hdr[44:48], _U32.pack(actual_toc_crc)):
            if toc_crc == actual_toc_crc and zlib.crc32(batch_hdr[: _BATCH.size]) == expected_crc:
                return True
            return toc_crc != actual_toc_crc
        return False
    return (
        toc_crc == actual_toc_crc
        and zlib.crc32(batch_hdr[: _BATCH.size]) == expected_crc
        and any(actual_crc == expected_crc_bytes[:n] + bytes(_U32.size - n) for n in range(1, _U32.size))
    )


def _has_valid_trailer_in(window, start, size):
    """Whether any CRC-valid committed trailer appears in [start, size)."""
    trailer_size = _TRAILER.size + _U32.size
    if size - start < trailer_size:
        return False
    chunk_step = 64 << 10
    pos = start
    while pos < size:
        read_len = min(chunk_step + trailer_size, size - pos)
        buf = window.read(pos, read_len)
        if not buf:
            break
        idx = buf.find(_TRAILER_MAGIC)
        while idx >= 0:
            candidate = buf[idx : idx + trailer_size]
            if len(candidate) == trailer_size:
                end_magic, end_seq, rec_length, _hdr_crc = _TRAILER.unpack(candidate[: -_U32.size])
                if (
                    end_magic == _TRAILER_MAGIC
                    and end_seq >= 1
                    and rec_length >= _BATCH_HEADER_SIZE + trailer_size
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
    chunk_step = 64 << 10
    pos = start
    while pos < size:
        buf = window.read(pos, min(chunk_step, size - pos))
        if buf is None or any(buf):
            return False
        pos += len(buf)
    return True


def _torn(fd, offset, size, expected_seq=None):
    """Whether the bytes from ``offset`` to EOF are an interrupted append.

    An append writes a zero header, the payload (plus TOC for a batch) and trailer, makes them durable and
    only then writes the single validating header, so an interruption leaves a zero header, a trailing
    incomplete record or batch header at EOF, a partially committed single or batch header backed by its
    durable trailer, or a valid header whose trailer is missing/zero after a node crash. A damaged committed
    header retains its complete CRC, and any mid-file corruption followed by an intact committed record is
    refused.
    """
    window = _Window(fd, size)
    tail_bytes = size - offset
    trailer_size = _TRAILER.size + _U32.size
    batch_hdr = window.read(offset, min(_BATCH_HEADER_SIZE, tail_bytes))
    if batch_hdr is None:
        return False
    eof = _eof_trailer(window, offset, size)
    if not any(batch_hdr):
        if eof is not None:
            if eof[0] < 2 or (expected_seq is not None and eof[0] == expected_seq):
                fixed = window.read(offset, min(_RECORD.size, tail_bytes))
                after_fixed = window.read(offset + _RECORD.size, 1 + _U32.size)
                return fixed is not None and not any(fixed) and (after_fixed is None or not any(after_fixed))
            return True
        return not _has_valid_trailer_in(window, offset + len(batch_hdr), size)
    if len(batch_hdr) < _BATCH_HEADER_SIZE:
        # A trailing incomplete fixed header at EOF (1 <= tail < _BATCH_HEADER_SIZE): must begin with
        # a valid prefix (or zero-padded partial magic) of _RECORD_MAGIC or _BATCH_MAGIC.
        magic_len = min(len(batch_hdr), len(_RECORD_MAGIC))
        for magic_target in (_RECORD_MAGIC, _BATCH_MAGIC):
            if batch_hdr[:magic_len] == magic_target[:magic_len]:
                return True
            if _is_zero_padded_prefix(batch_hdr[:magic_len], magic_target[:magic_len]) and not any(
                batch_hdr[magic_len:]
            ):
                return True
        return False

    # Atomic batch record (_BATCH_MAGIC) torn-tail recovery.
    if eof is not None and (
        batch_hdr[: len(_BATCH_MAGIC)] == _BATCH_MAGIC
        or (
            _is_zero_padded_prefix(batch_hdr[: len(_BATCH_MAGIC)], _BATCH_MAGIC)
            and not any(batch_hdr[len(_BATCH_MAGIC) :])
        )
    ):
        if _torn_batch_prefix(window, offset, batch_hdr, *eof, expected_seq):
            return True
        if batch_hdr[: len(_BATCH_MAGIC)] == _BATCH_MAGIC:
            return False
    if batch_hdr[: len(_BATCH_MAGIC)] == _BATCH_MAGIC:
        _magic, _seq, _written, stored_total, _toc_offset, _count, _toc_crc = _BATCH.unpack(batch_hdr[: _BATCH.size])
        trailer_offset = offset + _BATCH_HEADER_SIZE + stored_total
        if stored_total > 0 and trailer_offset < size:
            tail = window.read(trailer_offset, trailer_size)
            if tail is not None and len(tail) == trailer_size:
                end_magic, end_seq, rec_length, expected_crc = _TRAILER.unpack(tail[: -_U32.size])
                if (
                    end_magic == _TRAILER_MAGIC
                    and rec_length == _BATCH_HEADER_SIZE + stored_total + trailer_size
                    and zlib.crc32(tail[: -_U32.size]) == _U32.unpack(tail[-_U32.size :])[0]
                ):
                    following = trailer_offset + trailer_size
                    if following < size:
                        follow = window.read(following, min(_BATCH_HEADER_SIZE, size - following))
                        if follow is None or any(follow):
                            # A later nonzero header follows a successful payload sync,
                            # which also made this header durable: this is corruption.
                            return False
                    return _torn_batch_prefix(
                        window, offset, batch_hdr, end_seq, rec_length, expected_crc, expected_seq
                    )
        if zlib.crc32(batch_hdr[: _BATCH.size]) != _U32.unpack(batch_hdr[_BATCH.size :])[0]:
            return False
        trailer = window.read(trailer_offset, trailer_size)
        if trailer is None:
            return True
        return not any(trailer) and _all_zero_from(window, trailer_offset + trailer_size, size)

    # Single-record (_RECORD_MAGIC) torn-tail recovery.
    fixed = window.read(offset, min(_RECORD.size, tail_bytes))
    if fixed is None:
        return False
    if len(fixed) < _RECORD.size:
        # A trailing incomplete single-record fixed header at EOF (52 <= tail < _RECORD.size).
        if fixed[: len(_RECORD_MAGIC)] == _RECORD_MAGIC:
            return True
        return _is_zero_padded_prefix(fixed[: len(_RECORD_MAGIC)], _RECORD_MAGIC) and not any(
            fixed[len(_RECORD_MAGIC) :]
        )
    magic, seq, _, stored, _decoded, _metadata, _buffers, _identity, key_length = _RECORD.unpack(fixed)
    # Partial header prefix (bytes 1..32, before decoded/identity/key_length are written) overwritten
    # onto a pre-zeroed header whose payload and trailer are already durable at EOF.
    if eof is not None and not any(fixed[32:]):
        end_seq, _rec_length, _expected_crc = eof
        after_fixed = window.read(offset + _RECORD.size, 1 + _U32.size)
        if after_fixed is not None and not any(after_fixed):
            magic_bytes = fixed[: len(_RECORD_MAGIC)]
            if magic_bytes != _RECORD_MAGIC:
                if _is_zero_padded_prefix(magic_bytes, _RECORD_MAGIC) and not any(fixed[len(_RECORD_MAGIC) :]):
                    return True
            else:
                seq_bytes = struct.pack("<Q", end_seq)
                if fixed[8:16] == seq_bytes or (
                    not any(fixed[16:]) and _is_zero_padded_prefix(fixed[8:16], seq_bytes)
                ):
                    return True
    # A partial header's durable trailer witnesses its length/sequence/CRC.
    # A later appender may have begun before this header's final sync, so that
    # trailer need not be at EOF. Its possible positions span only the key limit.
    # A complete stored CRC must never make ordinary header corruption truncatable.
    first = offset + _RECORD.size + _U32.size + stored
    if magic == _RECORD_MAGIC and stored > 0 and first < size:
        candidates = window.read(first, min(_MAX_KEY_BYTES + trailer_size, size - first))
        position = candidates.find(_TRAILER_MAGIC)
        while position >= 0:
            tail = candidates[position : position + trailer_size]
            header_size = first + position - offset - stored
            if len(tail) == trailer_size:
                end_magic, end_seq, length, expected_crc = _TRAILER.unpack(tail[: -_U32.size])
                if (
                    end_magic == _TRAILER_MAGIC
                    and end_seq == seq
                    and length == header_size + stored + trailer_size
                    and zlib.crc32(tail[: -_U32.size]) == _U32.unpack(tail[-_U32.size :])[0]
                    and _RECORD.size + _U32.size < header_size <= _RECORD.size + _MAX_KEY_BYTES + _U32.size
                ):
                    header = window.read(offset, header_size)
                    expected = _U32.pack(expected_crc)
                    actual = header[-_U32.size :]
                    if actual == expected:
                        # Intact header CRC on a record with a valid trailer: committed header corruption, not a torn write.
                        return False
                    implied_key_length = header_size - _RECORD.size - _U32.size
                    fixed_key_prefix = (
                        not any(header[_RECORD.size :])
                        and _is_zero_padded_prefix(
                            fixed[_RECORD.size - 2 : _RECORD.size], struct.pack("<H", implied_key_length)
                        )
                    )
                    key_or_crc_prefix = key_length == implied_key_length and (
                        not any(actual) or zlib.crc32(header[: -_U32.size]) == expected_crc
                    )
                    if (fixed_key_prefix or key_or_crc_prefix) and any(
                        actual == expected[:n] + bytes(_U32.size - n) for n in range(_U32.size)
                    ):
                        following = first + position + trailer_size
                        if following < size:
                            follow = window.read(following, min(_BATCH_HEADER_SIZE, size - following))
                            if follow is None or any(follow):
                                # A later nonzero header follows a successful payload sync,
                                # which also made this header durable: this is corruption.
                                return False
                        return True
            position = candidates.find(_TRAILER_MAGIC, position + 1)
    rest = window.read(offset + _RECORD.size, key_length + _U32.size)
    if fixed[:8] == _RECORD_MAGIC and rest is None:
        # Trailing incomplete record header truncated inside the key or header CRC at EOF.
        # Refuse if any valid committed trailer exists in the remaining tail (e.g. corrupted key_length).
        if not (1 <= key_length <= _MAX_KEY_BYTES and stored > 0 and eof is None):
            return False
        tail_chunk = window.read(offset + _RECORD.size, size - (offset + _RECORD.size))
        if tail_chunk is not None:
            pos = tail_chunk.find(_TRAILER_MAGIC)
            while pos >= 0:
                candidate = tail_chunk[pos : pos + trailer_size]
                if (
                    len(candidate) == trailer_size
                    and zlib.crc32(candidate[: -_U32.size]) == _U32.unpack(candidate[-_U32.size :])[0]
                ):
                    return False
                pos = tail_chunk.find(_TRAILER_MAGIC, pos + 1)
        return True
    if (
        fixed[:8] != _RECORD_MAGIC
        or rest is None
        or zlib.crc32(fixed + rest[:key_length]) != _U32.unpack(rest[key_length:])[0]
    ):
        return False
    trailer_offset = offset + _RECORD.size + key_length + _U32.size + stored
    trailer = window.read(trailer_offset, trailer_size)
    if trailer is None:
        return True
    return not any(trailer) and _all_zero_from(window, trailer_offset + trailer_size, size)


def _pwrite_all(fd, data, offset):
    view = memoryview(data)
    while view:
        written = os.pwrite(fd, view, offset)
        view = view[written:]
        offset += written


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

    def _refresh_reads(self) -> None:
        """Refresh the index up to the end of data as reads see it (defeating a lagging st_size attribute)."""
        index = _index(self.path)
        with index.lock:
            try:
                fd = os.open(self.path, os.O_RDONLY)
            except FileNotFoundError:
                index.reset(None)
                return
            try:
                self._refresh(index, fd)
            finally:
                os.close(fd)

    def _refresh(self, index, fd=None):
        """Bring the index up to the file's current complete records (index lock held).

        ``fd``: the descriptor used to establish the end of data as reads see it (_data_end), never taken
        from a possibly lagging size attribute; also refuses any unverified status-index snapshot.
        Without it the size attribute bounds the scan, and a reader may see the file one append behind.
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

        opened = None
        try:
            if index.header is not None:
                if fd is not None:
                    if _read_file_identity(fd) != index.header["identity"]:
                        index.reset(file_id)
                elif (
                    status.st_size != index.stat_size
                    or status.st_ctime_ns != index.ctime_ns
                    or status.st_mtime_ns != index.mtime_ns
                ):
                    opened = open(self.path, "rb")
                    if _read_file_identity(opened.fileno()) != index.header["identity"]:
                        index.reset(file_id)

            size = max(status.st_size, index.end)
            if fd is not None:
                end = _data_end(fd, size)
                if end is None and size > index.end:
                    # The attribute is ahead of the data: another node has just discarded a torn tail.
                    end = _data_end(fd, index.end)
                if end is None:
                    raise ValueError(
                        f"{self.path}: checkpoint container is shorter than its indexed records "
                        f"(indexed to byte {index.end}); refusing to continue"
                    )
                size = end
                if size == 0:
                    raise ValueError(f"{self.path}: not a checkpoint container (empty file)")
            elif size == 0:
                return 0

            if size > index.end:
                if fd is None:
                    if opened is None:
                        opened = open(self.path, "rb")
                    _scan(index, opened.fileno(), size, self.path)
                else:
                    _scan(index, fd, size, self.path)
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
        with index.lock:
            self._refresh(index)
            return {key: index.records.get(key) for key in keys}

    def _records_snapshot(self):
        index = _index(self.path)
        with index.lock:
            self._refresh(index)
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
        with index.lock:
            self._refresh(index)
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
    def open_arrays(self, key, items, *, nthreads=None, path=()):
        """Read selected C-contiguous numeric arrays by bounded windows while this context is open."""
        info = self.info(key)
        if info is None:
            raise KeyError(f"{self.label}: no checkpoint record {key!r}")
        with self._open_arrays(info, items, nthreads=nthreads, path=path) as reader:
            yield reader

    @contextmanager
    def _open_arrays(self, info, items, *, nthreads=None, path=(), check=None):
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
            )
            try:
                yield reader
            finally:
                reader.close()

    def _read(self, info, nthreads, items=None, out=None, *, path=(), metadata_only=False, check=None):
        with open(self.path, "rb") as handle:
            return self._decode(handle, info, nthreads, items, out, path=path, metadata_only=metadata_only, check=check)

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
    def batch(self):
        """A reader of many records through one index snapshot and one open handle.

        Each info() refreshes the index (a stat) and each read opens the file: per record, two opens and a stat of a
        network filesystem, for thousands of records per selection round (seconds to tens of seconds on a compute
        node). The container is append-only, so the snapshot and the handle stay valid for every record it holds;
        records appended after the snapshot are not seen. One thread per reader (the handle seeks)."""
        records, verified = self._records_snapshot()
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
        except BaseException:
            spool.close()
            raise
        return Encoded(spool, metadata_offset, n_buffers, decoded)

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

        Payloads are encoded outside the lock; all payloads and trailers are flushed and synced before any
        validating header is written, and the in-process index is updated atomically only after the final
        header ``_sync`` succeeds.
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
        with ExitStack() as stack:
            group_entries = [
                (
                    logical_key,
                    phys_key,
                    None,
                    payload
                    if isinstance(payload, Encoded)
                    else stack.enter_context(self.encode(payload, nthreads=nthreads, clevel=clevel)),
                )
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
        encoded.spool.seek(0, os.SEEK_END)
        return encoded.spool.tell()

    def _gc_prefix(self) -> tuple[str, str]:
        directory, basename = os.path.split(self.path)
        return directory, f".{basename}.gc."

    def _gc_pending_path(self) -> str:
        directory, prefix = self._gc_prefix()
        return os.path.join(directory, f"{prefix}pending.tmp")

    def _touch_gc_pending(self) -> None:
        pending_path = self._gc_pending_path()
        try:
            fd = os.open(pending_path, os.O_CREAT | os.O_WRONLY, 0o666)
            os.close(fd)
        except OSError:
            pass

    @staticmethod
    def _write_gc_request(
        stage_path: str, req_path: str, entries: tuple[tuple[str, str, str | None, Encoded], ...], check_derivations: bool
    ) -> None:
        meta_items = []
        payload_chunks: list[bytes] = []
        for logical_key, phys_key, identity, encoded in entries:
            encoded.spool.seek(0)
            raw = encoded.spool.read()
            payload_chunks.append(raw)
            meta_items.append(
                [logical_key, phys_key, identity, encoded.metadata_offset, encoded.n_buffers, encoded.decoded, len(raw)]
            )
        meta_bytes = json.dumps({"pub": check_derivations, "items": meta_items}, separators=(",", ":")).encode()
        body = _GC_REQ_MAGIC + _U32.pack(len(meta_bytes)) + meta_bytes + b"".join(payload_chunks)
        packet = body + _U32.pack(zlib.crc32(body))
        try:
            with open(stage_path, "wb") as handle:
                handle.write(packet)
            os.replace(stage_path, req_path)
        except BaseException:
            try:
                os.unlink(stage_path)
            except OSError:
                pass
            raise

    @staticmethod
    def _read_gc_request(req_path: str):
        with open(req_path, "rb") as handle:
            data = handle.read()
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
            entries.append((logical_key, phys_key, identity, Encoded(io.BytesIO(raw_slice), meta_off, n_buffers, decoded)))
        return check_derivations, tuple(entries), total_payload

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
                    self._refresh(index, fd)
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
        """Refresh index from ``fd``, discard a genuine torn tail, and mark existing records durable."""
        with index.lock:
            size = self._refresh(index, fd)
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
            index.durable_end = max(index.durable_end, index.end)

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
                peer_names = sorted(
                    entry.name
                    for entry in os.scandir(directory)
                    if entry.name.startswith(prefix) and entry.name.endswith(".req.tmp")
                )
            except OSError:
                peer_names = []
            for name in peer_names:
                req_path = os.path.join(directory, name)
                stem = name[: -len(".req.tmp")]
                reply_path = os.path.join(directory, stem + ".reply.tmp")
                done_path = os.path.join(directory, stem + ".done.tmp")
                try:
                    peer_pub, peer_entries, peer_bytes = self._read_gc_request(req_path)
                except FileNotFoundError:
                    continue
                except Exception as error:
                    corrupt_peers.append((req_path, reply_path, done_path, str(error)))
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

        # Deliver results to peers only AFTER _append_records (and its durable _sync) has succeeded.
        for req_path, reply_path, done_path, err_msg in corrupt_peers:
            self._write_gc_done(reply_path, done_path, "error", err_msg)
            try:
                os.unlink(req_path)
            except FileNotFoundError:
                pass

        leader_result: tuple[RecordInfo, ...] = ()
        leader_mismatch: str | None = None
        for peer_paths, outcome, payload in plans:
            if outcome == "mismatch":
                if peer_paths is None:
                    leader_mismatch = payload
                else:
                    req_path, reply_path, done_path = peer_paths
                    self._write_gc_done(reply_path, done_path, "mismatch", payload)
                    try:
                        os.unlink(req_path)
                    except FileNotFoundError:
                        pass
                continue
            infos = tuple(info if kind == "existing" else appended[info] for kind, info in payload)
            if peer_paths is None:
                leader_result = infos
            else:
                req_path, reply_path, done_path = peer_paths
                self._write_gc_done(
                    reply_path,
                    done_path,
                    "ok",
                    {"end": int(index.end), "infos": [info._to_row() for info in infos]},
                )
                try:
                    os.unlink(req_path)
                except FileNotFoundError:
                    pass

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
        with index.lock:
            if not index.verified:
                index.reset(None)
            self._refresh(index)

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
        # atomic _BATCH_MAGIC append. Waiters poll .done.tmp (1 us, zero flock needed once served) and try
        # LOCK_EX | LOCK_NB every ~1 ms so exactly one waiter becomes leader the instant the active lock clears.
        directory, prefix = self._gc_prefix()
        token = f"{time.monotonic_ns():020x}.{os.getpid()}.{threading.get_ident()}.{os.urandom(4).hex()}"
        stage_path = os.path.join(directory, f"{prefix}{token}.stage.tmp")
        req_path = os.path.join(directory, f"{prefix}{token}.req.tmp")
        done_path = os.path.join(directory, f"{prefix}{token}.done.tmp")
        try:
            self._write_gc_request(stage_path, req_path, entries, check_derivations)
            self._touch_gc_pending()
        except OSError:
            # Staging failed (e.g. read-only dir): fall back to ordinary blocking append lock.
            with self._append_lock() as (blk_fd, blk_index):
                phys_index = getattr(blk_index, "physical", blk_index)
                return self._execute_group_locked(blk_fd, phys_index, entries, check_derivations, sweep_peers=False)

        wait_start = time.perf_counter()
        delay = 0.0005
        fd = None
        try:
            while True:
                done_result = self._consume_gc_done(done_path)
                if done_result is not None:
                    _record_publish_time("lock_wait_seconds", time.perf_counter() - wait_start)
                    return self._apply_gc_done(index, done_result)
                if index.append_lock.acquire(blocking=False):
                    try:
                        done_result = self._consume_gc_done(done_path)
                        if done_result is not None:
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
                                    return self._apply_gc_done(index, done_result, fd=fd)
                                try:
                                    os.unlink(req_path)
                                except FileNotFoundError:
                                    pass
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

    def put_once(self, key, payload, *, nthreads=None):
        """Bind ``key`` to a JSON-compatible payload, exactly once; return the bound payload.

        The check and the append are atomic across threads, processes and nodes. An existing record must equal
        ``payload`` as canonical JSON, else CheckpointMismatch.
        """
        expected = canonical_json(payload)
        with self.encode(payload, nthreads=nthreads) as encoded, self._append_lock() as (fd, index):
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
        os.makedirs(directory, exist_ok=True)
        temporary = os.path.join(
            directory, f".{os.path.basename(self.path)}.{os.getpid()}.{threading.get_ident()}.{os.urandom(4).hex()}.tmp"
        )
        fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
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

        Payload durability precedes the header inside the lock, and header durability
        (``_sync``) completes before ``flock`` and ``append_lock`` are released so no
        other node can observe an unsynced header or overwrite its bytes.
        Duplicate publications also sync if needed before returning.
        """
        index = _index(self.path)
        if os.path.exists(self.path):
            with index.lock:
                if not index.verified:
                    index.reset(None)
                self._refresh(index)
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

    def _append_records(self, fd, index, items, nthreads, clevel) -> tuple[RecordInfo, ...]:
        if not items:
            return ()
        prepared: list[tuple[bytes, Any]] = []
        for key, payload in items:
            key_bytes = str(key).encode()
            if not key_bytes or len(key_bytes) > _MAX_KEY_BYTES:
                raise ValueError(f"invalid checkpoint record key: {key!r}")
            prepared.append((key_bytes, payload))
        nthreads = codec.cpu_threads(self.nthreads if nthreads is None else nthreads)
        clevel = self.clevel if clevel is None else int(clevel)
        # Fixed before anything is written: once the validating header is written, a reader thread of this
        # process may index complete records and advance the index.
        offset, seq = index.end, index.next_seq
        if len(prepared) == 1:
            key_bytes, payload = prepared[0]
            with open(fd, "r+b", closefd=False) as handle:
                payload_offset = offset + _RECORD.size + len(key_bytes) + _U32.size
                handle.seek(offset)
                handle.write(bytes(payload_offset - offset))
                if isinstance(payload, Encoded):
                    payload.spool.seek(0)
                    shutil.copyfileobj(payload.spool, handle, _COPY_BYTES)
                    metadata_offset = payload_offset + payload.metadata_offset
                    n_buffers, decoded = payload.n_buffers, payload.decoded
                else:
                    metadata_offset, n_buffers, decoded = codec.encode(handle, payload, nthreads, clevel)
                stored = handle.tell() - payload_offset
                written = time.time()
                identity = os.urandom(16)
                header = (
                    _RECORD.pack(
                        _RECORD_MAGIC,
                        seq,
                        written,
                        stored,
                        decoded,
                        metadata_offset - payload_offset,
                        n_buffers,
                        identity,
                        len(key_bytes),
                    )
                    + key_bytes
                )
                header_crc = zlib.crc32(header)
                end = payload_offset + stored + _TRAILER.size + _U32.size
                trailer = _TRAILER.pack(_TRAILER_MAGIC, seq, end - offset, header_crc)
                handle.write(trailer + _U32.pack(zlib.crc32(trailer)))
                handle.flush()
                _fsync(fd)  # the payload and trailer are durable before the header can validate them
                handle.seek(offset)
                handle.write(header + _U32.pack(header_crc))
                handle.flush()
            self._sync(fd, index, end)
            info = RecordInfo(
                key=key_bytes.decode(),
                seq=seq,
                offset=offset,
                stored_bytes=stored,
                decoded_bytes=decoded,
                written_utc=written,
                identity=identity.hex(),
                payload_offset=payload_offset,
                metadata_offset=metadata_offset - payload_offset,
                n_buffers=n_buffers,
            )
            st = os.fstat(fd)
            with index.lock:
                index.records[info.key] = info
                index.next_seq = seq + 1
                index.end = end
                index.stat_size = max(st.st_size, end)
                index.ctime_ns = st.st_ctime_ns
                index.mtime_ns = st.st_mtime_ns
            return (info,)

        count = len(prepared)
        if count > 0xFFFFFFFF:
            raise ValueError(f"checkpoint batch exceeds maximum item count ({count})")
        batch_offset = offset
        base_seq = seq
        batch_payload_start = batch_offset + _BATCH_HEADER_SIZE
        written = time.time()
        toc_parts: list[bytes] = []
        infos: list[RecordInfo] = []
        with open(fd, "r+b", closefd=False) as handle:
            # Phase 1: write a 52-byte zero batch header, all M item payloads, the CRC-checked TOC,
            # and the trailer; make them durable before writing the single validating batch header.
            handle.seek(batch_offset)
            handle.write(bytes(_BATCH_HEADER_SIZE))
            for i, (key_bytes, payload) in enumerate(prepared):
                item_payload_offset = handle.tell()
                rel_payload_offset = item_payload_offset - batch_payload_start
                if isinstance(payload, Encoded):
                    payload.spool.seek(0)
                    shutil.copyfileobj(payload.spool, handle, _COPY_BYTES)
                    item_metadata_offset = payload.metadata_offset
                    n_buffers, decoded = payload.n_buffers, payload.decoded
                else:
                    abs_meta_offset, n_buffers, decoded = codec.encode(handle, payload, nthreads, clevel)
                    item_metadata_offset = abs_meta_offset - item_payload_offset
                stored = handle.tell() - item_payload_offset
                identity = os.urandom(16)
                toc_parts.append(
                    _BATCH_ITEM.pack(
                        rel_payload_offset,
                        stored,
                        decoded,
                        item_metadata_offset,
                        n_buffers,
                        identity,
                        len(key_bytes),
                    )
                    + key_bytes
                )
                infos.append(
                    RecordInfo(
                        key=key_bytes.decode(),
                        seq=base_seq + i,
                        offset=batch_offset,
                        stored_bytes=stored,
                        decoded_bytes=decoded,
                        written_utc=written,
                        identity=identity.hex(),
                        payload_offset=item_payload_offset,
                        metadata_offset=item_metadata_offset,
                        n_buffers=n_buffers,
                    )
                )
            toc_offset = handle.tell() - batch_payload_start
            toc_bytes = b"".join(toc_parts)
            toc_crc = zlib.crc32(toc_bytes)
            handle.write(toc_bytes)
            stored_total = handle.tell() - batch_payload_start
            batch_header = _BATCH.pack(_BATCH_MAGIC, base_seq, written, stored_total, toc_offset, count, toc_crc)
            header_crc = zlib.crc32(batch_header)
            end = batch_payload_start + stored_total + _TRAILER.size + _U32.size
            last_seq = base_seq + count - 1
            trailer = _TRAILER.pack(_TRAILER_MAGIC, last_seq, end - batch_offset, header_crc)
            handle.write(trailer + _U32.pack(zlib.crc32(trailer)))
            handle.flush()
            _fsync(fd)  # all payloads, TOC and trailer are durable before the single batch header validates them
            # Phase 2: write the single 52-byte validating batch header + CRC.
            handle.seek(batch_offset)
            handle.write(batch_header + _U32.pack(header_crc))
            handle.flush()
        # Make the validating batch header durable under append_lock + flock BEFORE mutating the in-process index.
        self._sync(fd, index, end)
        infos_tuple = tuple(infos)
        st = os.fstat(fd)
        # Absolute, not incremental: a reader thread of this process may have indexed the batch
        # already (its scan holds only index.lock).
        with index.lock:
            for info in infos_tuple:
                index.records[info.key] = info
            index.next_seq = base_seq + count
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
