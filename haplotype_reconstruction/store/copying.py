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
    _file_header,
)
from .protocol import _ensure_directory

__all__ = ["verified_records", "copied_bytes", "copy_records"]

_CHUNK = 4 << 20


def verified_records(source: CheckpointFile) -> tuple[RecordInfo, ...]:
    """The live records of ``source`` in commit order, after a complete CRC-checked scan of the file."""
    if not source.exists():
        return ()
    source._ensure_verified()
    return tuple(sorted(source._records().values(), key=lambda info: info.seq))


def copied_bytes(records: Iterable[RecordInfo]) -> int:
    """The file bytes ``copy_records`` writes for ``records``, without the container's own header."""
    frame = _RECORD.size + _U32.size + _TRAILER_SIZE
    return sum(frame + len(info.key.encode()) + info.stored_bytes for info in records)


def copy_records(source: CheckpointFile, records: Iterable[RecordInfo], path: str | os.PathLike) -> None:
    """Write ``records`` of ``source`` (``verified_records``, in order) to a new container at ``path`` and sync it.

    Every record becomes one single-record frame, whether it was committed alone or in a batch. The new container has
    its own file identity. ``path`` must not exist.
    """
    path = Path(path)
    _ensure_directory(path.parent)
    chosen = tuple(records)
    buffer = memoryview(bytearray(_CHUNK)) if chosen else memoryview(b"")
    created = False
    try:
        with ExitStack() as stack:
            reader = stack.enter_context(open(source.path, "rb", buffering=0)) if chosen else None
            writer = stack.enter_context(open(path, "xb"))
            created = True
            writer.write(_file_header(source.kind, source.name, os.urandom(16)))
            for seq, info in enumerate(chosen, start=1):
                assert reader is not None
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
                writer.write(header + crc_bytes)
                crc = zlib.crc32(crc_bytes, header_crc)
                offset, left = info.payload_offset, info.stored_bytes
                while left:
                    count = os.preadv(reader.fileno(), [buffer[: min(left, _CHUNK)]], offset)
                    if count == 0:
                        raise ValueError(f"{source.path}: record {info.key!r} ends before its recorded length")
                    crc = zlib.crc32(buffer[:count], crc)
                    writer.write(buffer[:count])
                    offset, left = offset + count, left - count
                length = len(header) + _U32.size + info.stored_bytes + _TRAILER_SIZE
                trailer = _TRAILER.pack(_TRAILER_MAGIC, seq, length, header_crc, crc)
                writer.write(trailer + _U32.pack(zlib.crc32(trailer)))
            writer.flush()
            os.fsync(writer.fileno())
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
