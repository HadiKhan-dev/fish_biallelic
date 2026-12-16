"""Optional container-header snapshots for status, never scientific resume authority.

Stage publication writes these disposable indexes once, after checked completion.
Status can load them and scan only subsequent appends. Missing, partial or stale
snapshots fall back to the ordinary header scanner. Status itself writes nothing.
"""

from __future__ import annotations

import json
import logging
import os
import zlib
from pathlib import Path

from ..core.files import atomic_path
from .container import (
    _RECORD,
    _TRAILER,
    _TRAILER_MAGIC,
    _U32,
    CheckpointFile,
    CheckpointMismatch,
    RecordInfo,
    _index,
    _parse_file_header,
    _parse_record,
    _Window,
)

_LOG = logging.getLogger(__name__)


def snapshot_path(file: CheckpointFile) -> Path:
    """A disposable index beside its container, inside the checkpoint root."""
    return Path(file.path + ".index.json")


def save_index(file: CheckpointFile) -> None:
    """Snapshot already indexed headers at a publication boundary, not per task.

    Concurrent publications may replace a newer snapshot with an older prefix;
    either remains correct because status scans any appended tail. Cache I/O
    failure cannot invalidate a scientific publication.
    """
    index = _index(file.path)
    try:
        with index.lock:
            file._refresh(index)
            if index.header is None:
                return
            document = dict(
                schema=1,
                header=index.header,
                end=index.end,
                next_seq=index.next_seq,
                records=[info._to_row() for info in index.records.values()],
            )
        with atomic_path(snapshot_path(file)) as temporary:
            temporary.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    except OSError as error:
        _LOG.warning("Could not cache status index for %s: %s", file.label, error)


def load_index(file: CheckpointFile) -> None:
    """Prime only status's process-local index; verify container identity, header and boundary.

    Checkpoint containers commit append-only prefixes and give each newly created
    file a unique header identity. A copied prefix can reuse its snapshot; replacing
    or truncating a container invalidates it. Entries loaded from a disposable
    snapshot are marked ``verified = False`` so append and scientific resume paths
    always discard them and scan the container from byte 0.
    """
    index = _index(file.path)
    with index.lock:
        if index.header is not None:
            return  # Already scanned in this process.
        try:
            document = json.loads(snapshot_path(file).read_text())
            if not isinstance(document, dict) or document["schema"] != 1:
                return
            end = document["end"]
            next_seq = document["next_seq"]
            raw_records = document["records"]
            if (
                type(end) is not int
                or type(next_seq) is not int
                or next_seq < 1
                or not isinstance(raw_records, list)
            ):
                return
            with open(file.path, "rb") as handle:
                fd = handle.fileno()
                status = os.fstat(fd)
                window = _Window(fd, status.st_size)
                header, header_end = _parse_file_header(window, file.path)
                if header != document["header"] or not (header_end <= end <= status.st_size):
                    return
                records: dict[str, RecordInfo] = {}
                seen_seqs: set[int] = set()
                for row in raw_records:
                    info = RecordInfo(*row)
                    if (
                        not isinstance(info.key, str)
                        or not info.key
                        or info.key in records
                        or type(info.seq) is not int
                        or not (1 <= info.seq < next_seq)
                        or info.seq in seen_seqs
                        or type(info.offset) is not int
                        or type(info.payload_offset) is not int
                        or type(info.stored_bytes) is not int
                        or type(info.decoded_bytes) is not int
                        or type(info.metadata_offset) is not int
                        or type(info.n_buffers) is not int
                        or not isinstance(info._written, str)
                        or not isinstance(info.identity, str)
                        or not (header_end <= info.offset < info.payload_offset <= info.payload_end <= end)
                        or info.stored_bytes < 0
                        or info.decoded_bytes < 0
                        or not (0 <= info.metadata_offset <= info.stored_bytes)
                        or info.n_buffers < 0
                    ):
                        return
                    seen_seqs.add(info.seq)
                    records[info.key] = info
                if end == header_end:
                    if next_seq != 1 or records:
                        return
                else:
                    trailer_size = _TRAILER.size + _U32.size
                    if end - header_end <= _RECORD.size + _U32.size + trailer_size:
                        return
                    tail = window.read(end - trailer_size, trailer_size)
                    if tail is None or len(tail) != trailer_size:
                        return
                    end_magic, end_seq, rec_length, _expected_crc, _record_crc = _TRAILER.unpack(tail[: -_U32.size])
                    if (
                        end_magic != _TRAILER_MAGIC
                        or end_seq != next_seq - 1
                        or zlib.crc32(tail[: -_U32.size]) != _U32.unpack(tail[-_U32.size :])[0]
                        or end - rec_length < header_end
                    ):
                        return
                    parsed = _parse_record(window, end - rec_length, next_seq - 1, file.path)
                    if parsed is None:
                        return
                    last_info, parsed_end = parsed
                    if parsed_end != end or records.get(last_info.key) != last_info:
                        return
        except (OSError, ValueError, KeyError, TypeError, CheckpointMismatch):
            return  # The cache is optional; the normal scanner reports container errors.
        # Validate expected container kind/name BEFORE mutating the process-global index.
        file._check_header_values(header)
        index.reset((status.st_dev, status.st_ino))
        index.header = header
        index.end = end
        index.next_seq = next_seq
        index.records = records
        index.stat_size = status.st_size
        index.ctime_ns = status.st_ctime_ns
        index.mtime_ns = status.st_mtime_ns
        index.verified = False


def completed_stages(file: CheckpointFile) -> list[str]:
    """Read completion certificates from one append-only header snapshot, without writing status."""
    # mark_complete validates the derivations before appending its certificate.
    # In an append-only container, referenced records at or before that sequence
    # are the same committed versions it checked. A later replacement invalidates
    # this status certificate conservatively; scientific resume still checks the
    # independently expected derivations. Snapshot once and reuse one open handle.
    index = file._records()
    certificates = [(key, info) for key, info in sorted(index.items()) if key.startswith("complete/")]
    if not certificates:
        return []
    complete = []
    with open(file.path, "rb") as handle:
        for key, info in certificates:
            hint = file._decode(handle, info, 1, items=("records",), metadata_only=True)
            records = hint.get("records", {})
            if records and all(name in index and index[name].seq <= info.seq for name in records):
                complete.append(key)
    return complete
