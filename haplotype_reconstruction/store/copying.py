"""Copy chosen committed records of one checkpoint container into a new container.

A container is append-only, so an earlier state of a run cannot be recovered in place. A copy writes a new file that
holds only the chosen records: the same keys, payload bytes, record identities and written times, in the same order,
renumbered from 1. The source is only read, and superseded versions of a record are left behind.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import ExitStack
import errno
import os
from pathlib import Path
import zlib

from .container import (
    _RECORD,
    _RECORD_MAGIC,
    _TRAILER,
    _TRAILER_MAGIC,
    _TRAILER_SIZE,
    _U32,
    CheckpointFile,
    RecordInfo,
    _crc32_combine,
    _file_header,
)
from .protocol import _ensure_directory

__all__ = ["verified_records", "copied_bytes", "copy_records"]

_CHUNK = 4 << 20


def _write_all(fd: int, data: bytes | memoryview) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        written += os.write(fd, view[written:])


def _copy_range(src_fd: int, dst_fd: int, src_offset: int, length: int, buffer: memoryview) -> bool:
    """Copy ``length`` bytes from ``src_fd`` at ``src_offset`` to ``dst_fd`` using copy_file_range when available."""
    copy_fn = getattr(os, "copy_file_range", None)
    remaining = length
    pos = src_offset
    if copy_fn is not None:
        while remaining > 0:
            try:
                copied = copy_fn(src_fd, dst_fd, remaining, offset_src=pos)
            except OSError:
                break
            if copied == 0:
                return False
            pos += copied
            remaining -= copied
        if remaining == 0:
            return True
    while remaining > 0:
        count = os.preadv(src_fd, [buffer[: min(remaining, len(buffer))]], pos)
        if count == 0:
            return False
        _write_all(dst_fd, buffer[:count])
        pos += count
        remaining -= count
    return True


def _single_frame_trailer(src_fd: int, info: RecordInfo) -> tuple[int, int, int] | None:
    """If ``info`` lives in an intact single-record frame on disk, return ``(frame_end, header_crc, record_crc)``."""
    magic = os.pread(src_fd, len(_RECORD_MAGIC), info.offset)
    if magic != _RECORD_MAGIC:
        return None
    trailer_offset = info.payload_offset + info.stored_bytes
    trailer = os.pread(src_fd, _TRAILER_SIZE, trailer_offset)
    if len(trailer) != _TRAILER_SIZE:
        return None
    t_magic, t_seq, t_len, t_hcrc, t_rcrc = _TRAILER.unpack(trailer[: _TRAILER.size])
    frame_end = trailer_offset + _TRAILER_SIZE
    if (
        (t_magic, t_seq, t_len) != (_TRAILER_MAGIC, info.seq, frame_end - info.offset)
        or zlib.crc32(trailer[: _TRAILER.size]) != _U32.unpack(trailer[_TRAILER.size :])[0]
    ):
        return None
    return frame_end, t_hcrc, t_rcrc


def verified_records(source: CheckpointFile) -> tuple[RecordInfo, ...]:
    """The live records of ``source`` in commit order, after a complete CRC-checked scan of the file."""
    if not source.exists():
        return ()
    source._verify_all_records()
    return tuple(sorted(source._records().values(), key=lambda info: info.seq))


def copied_bytes(records: Iterable[RecordInfo]) -> int:
    """The file bytes ``copy_records`` writes for ``records``, without the container's own header."""
    frame = _RECORD.size + _U32.size + _TRAILER_SIZE
    return sum(frame + len(info.key.encode()) + info.stored_bytes for info in records)


def copy_records(source: CheckpointFile, records: Iterable[RecordInfo], path: str | os.PathLike) -> None:
    """Write ``records`` of ``source`` (``verified_records``, in order) to a new container at ``path`` and sync it.

    Every record becomes one single-record frame, whether it was committed alone or in a batch. The new container has
    its own file identity. ``path`` must not exist.

    Fast path (F225): verified single-record frames avoid re-hashing payloads in Python. Contiguous runs whose
    sequence numbers already match are copied verbatim in kernel space via ``os.copy_file_range``; renumbered
    single-record frames update the whole-record CRC32 in O(1) via GF(2) prefix recombination and copy the
    payload in kernel space. Batch-frame records stream through Python CRC32 as before.
    """
    path = Path(path)
    _ensure_directory(path.parent)
    chosen = tuple(records)
    buffer = memoryview(bytearray(_CHUNK)) if chosen else memoryview(b"")
    created = False
    try:
        with ExitStack() as stack:
            reader = stack.enter_context(open(source.path, "rb", buffering=0)) if chosen else None
            writer = stack.enter_context(open(path, "xb", buffering=0))
            created = True
            dst_fd = writer.fileno()
            _write_all(dst_fd, _file_header(source.kind, source.name, os.urandom(16)))
            src_fd = reader.fileno() if reader is not None else -1
            n = len(chosen)
            idx = 0
            while idx < n:
                seq = idx + 1
                info = chosen[idx]
                frame = _single_frame_trailer(src_fd, info)
                # Fast path A: contiguous run of single-record frames with unchanged sequence numbers -> verbatim copy.
                if frame is not None and info.seq == seq and not isinstance(info._written, str):
                    run_start = info.offset
                    run_end = frame[0]
                    next_idx = idx + 1
                    while next_idx < n:
                        nxt = chosen[next_idx]
                        if nxt.seq != next_idx + 1 or nxt.offset != run_end or isinstance(nxt._written, str):
                            break
                        nxt_frame = _single_frame_trailer(src_fd, nxt)
                        if nxt_frame is None:
                            break
                        run_end = nxt_frame[0]
                        next_idx += 1
                    if not _copy_range(src_fd, dst_fd, run_start, run_end - run_start, buffer):
                        raise ValueError(f"{source.path}: record {info.key!r} ends before its recorded length")
                    idx = next_idx
                    continue
                key = info.key.encode()
                header = (
                    _RECORD.pack(
                        _RECORD_MAGIC, seq, info.written_timestamp, info.stored_bytes, info.decoded_bytes,
                        info.metadata_offset, info.n_buffers, bytes.fromhex(info.identity), len(key),
                    )
                    + key
                )
                header_crc = zlib.crc32(header)
                crc_bytes = _U32.pack(header_crc)
                _write_all(dst_fd, header + crc_bytes)
                new_hdr_full_crc = zlib.crc32(crc_bytes, header_crc)
                # Fast path B: renumbered single-record frame -> O(1) GF(2) CRC32 swap + kernel-space payload copy.
                if frame is not None:
                    _, old_header_crc, old_record_crc = frame
                    if info.stored_bytes == 0:
                        crc = new_hdr_full_crc
                    else:
                        old_hdr_full_crc = zlib.crc32(_U32.pack(old_header_crc), old_header_crc)
                        crc = _crc32_combine(old_hdr_full_crc ^ new_hdr_full_crc, old_record_crc, info.stored_bytes)
                        if not _copy_range(src_fd, dst_fd, info.payload_offset, info.stored_bytes, buffer):
                            raise ValueError(f"{source.path}: record {info.key!r} ends before its recorded length")
                else:
                    crc = new_hdr_full_crc
                    offset, left = info.payload_offset, info.stored_bytes
                    while left:
                        count = os.preadv(src_fd, [buffer[: min(left, _CHUNK)]], offset)
                        if count == 0:
                            raise ValueError(f"{source.path}: record {info.key!r} ends before its recorded length")
                        crc = zlib.crc32(buffer[:count], crc)
                        _write_all(dst_fd, buffer[:count])
                        offset, left = offset + count, left - count
                length = len(header) + _U32.size + info.stored_bytes + _TRAILER_SIZE
                trailer = _TRAILER.pack(_TRAILER_MAGIC, seq, length, header_crc, crc)
                _write_all(dst_fd, trailer + _U32.pack(zlib.crc32(trailer)))
                idx += 1
            os.fsync(dst_fd)
    except BaseException:
        if created:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        try:
            os.fsync(dir_fd)
        except OSError as error:
            if error.errno not in (errno.EINVAL, errno.EROFS):
                raise
    finally:
        os.close(dir_fd)
