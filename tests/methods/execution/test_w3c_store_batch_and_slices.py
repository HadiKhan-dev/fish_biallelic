"""Wave 3C regression tests: batched store publish, WindowArray sparse gather & selection IPC trim.

Covers:
- B-037: CheckpointFile.put_many() & protocol.publish_many() batch records under one _append_lock,
         one flock(LOCK_EX), and one durable header _sync() with atomic post-sync index mutation,
         preserving Wave 1 B-007/B-008 crash safety and _torn() recoverability; selection _run_blocks
         batches memo+block publishes per chunk.
- B-244: WindowArray.gather() coalesces nearby column runs without allocating/reading whole-chromosome
         spans on sparse queries, handles duplicate/unsorted/negative columns accurately, and
         ArrayReader._chunk strictly enforces 1-thread decoding (borrow=False).
- B-010: Selection IPC trim via _BlockEvidence projection, provably unused incumbent release/panel
         pruning, index-only chunk/gather return modes, and report-field stripping on context proposals
         after durable persistence.
"""

from __future__ import annotations

import fcntl
import os
import pickle
import threading
import tracemalloc
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.selection import (
    ContextProposal,
    PathRelease,
)
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.selection import rounds
from haplotype_reconstruction.science.selection.parameters import SelectionParameters
from haplotype_reconstruction.science.selection.rounds import BlockTask
from haplotype_reconstruction.stages.selection import tasks as selection_tasks
from haplotype_reconstruction.stages.selection.records import SelectionRecords
from haplotype_reconstruction.store import codec, container, slices, status_index
from haplotype_reconstruction.store.container import (
    CheckpointFile,
    CheckpointMismatch,
    _index,
    capture_publish_timing,
    forget_index,
)
from haplotype_reconstruction.store.namespace import StoreLocation
from haplotype_reconstruction.store.protocol import ClaimBusy, claim, publish_many, resume
from haplotype_reconstruction.store.store import CheckpointStore

pytestmark = pytest.mark.method_unit("eng-14")


def _ckpt(tmp_path: Path, name: str = "c1") -> CheckpointFile:
    return CheckpointFile(tmp_path / f"{name}.ckpt", kind="contig", name=name)


# ---------------------------------------------------------------------------
# B-037: CheckpointFile.put_many() & protocol.publish_many()
# ---------------------------------------------------------------------------


def test_b037_put_many_single_flock_single_sync_and_wave1_invariants(tmp_path, monkeypatch):
    file = _ckpt(tmp_path)
    file.put("seed", {"v": 0})

    lock_ex_calls = 0
    fsync_calls = 0
    sync_observations: list[dict[str, Any]] = []

    real_flock = fcntl.flock
    real_fsync = container._fsync
    real_sync = CheckpointFile._sync

    # Count only this thread's calls: a background thread left by an earlier test in the same xdist worker (e.g. the
    # memory governor's shared-ledger flock) must not inflate the publish path's lock and fsync counts.
    caller = threading.get_ident()

    def spy_flock(fd, op):
        nonlocal lock_ex_calls
        if threading.get_ident() == caller and (op & fcntl.LOCK_EX) == fcntl.LOCK_EX and not (op & fcntl.LOCK_NB):
            lock_ex_calls += 1
        return real_flock(fd, op)

    def spy_fsync(fd):
        nonlocal fsync_calls
        if threading.get_ident() == caller:
            fsync_calls += 1
        return real_fsync(fd)

    def spy_sync(self, fd, index, end):
        probe = os.open(self.path, os.O_RDWR)
        try:
            try:
                real_flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                flock_held = False
                real_flock(probe, fcntl.LOCK_UN)
            except BlockingIOError:
                flock_held = True
        finally:
            os.close(probe)
        sync_observations.append(
            dict(
                flock_held=flock_held,
                append_lock_held=index.append_lock.locked(),
                present_keys=[k for k in batch_keys if k in index.records],
                index_end=index.end,
                target_end=end,
            )
        )
        return real_sync(self, fd, index, end)

    monkeypatch.setattr(fcntl, "flock", spy_flock)
    monkeypatch.setattr(container, "_fsync", spy_fsync)
    monkeypatch.setattr(CheckpointFile, "_sync", spy_sync)

    batch_keys = [f"k{i}" for i in range(8)]
    items = [(f"k{i}", {"i": i, "arr": np.arange(i + 3, dtype=np.int32)}) for i in range(8)]
    with capture_publish_timing() as timing:
        infos = file.put_many(items)

    # 8 records written under 1 flock(LOCK_EX), 1 _sync(), and 1 total _fsync() (Format-2 single-write).
    assert len(infos) == 8
    assert lock_ex_calls == 1
    assert len(sync_observations) == 1
    assert fsync_calls == 1
    assert timing.fsync_seconds > 0.0
    assert timing.lock_wait_seconds >= 0.0

    # Wave 1 B-007 invariants held inside _sync(): flock + append_lock held, index NOT mutated yet.
    seen = sync_observations[0]
    assert seen["flock_held"] is True
    assert seen["append_lock_held"] is True
    assert seen["present_keys"] == []
    assert seen["index_end"] < seen["target_end"]

    # After put_many returns: sequential seqs, atomic index update, flock released.
    idx = _index(file.path)
    assert [info.seq for info in infos] == list(range(2, 10))
    assert idx.end == seen["target_end"]
    assert idx.durable_end >= seen["target_end"]
    for key, info in zip(batch_keys, infos, strict=True):
        assert idx.records[key] == info

    probe = os.open(file.path, os.O_RDWR)
    try:
        real_flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        real_flock(probe, fcntl.LOCK_UN)
    finally:
        os.close(probe)

    # Fresh scan from disk matches every stored payload.
    forget_index(file.path)
    assert file.keys() == tuple(sorted(["seed", *batch_keys]))
    for i in range(8):
        got = file.get(f"k{i}")
        assert got["i"] == i
        np.testing.assert_array_equal(got["arr"], np.arange(i + 3, dtype=np.int32))  # exact: stored and read back

    # Empty put_many is a no-op (0 locks, 0 fsyncs).
    lock_ex_calls = fsync_calls = 0
    assert file.put_many([]) == ()
    assert lock_ex_calls == 0 and fsync_calls == 0

    # Duplicate key inside one put_many: latest supersedes earlier, consecutive seqs.
    dup_infos = file.put_many([("dup", {"v": 1}), ("dup", {"v": 2})])
    assert dup_infos[1].seq == dup_infos[0].seq + 1
    assert file.get("dup") == {"v": 2}

    # Invalid key fails upfront before writing anything.
    size_before = file.size()
    with pytest.raises(ValueError, match="invalid checkpoint record key"):
        file.put_many([("valid_key", 1), ("", 2)])
    assert file.size() == size_before
    assert not file.has("valid_key")

    # Single-item put and put_many write Format-2 _RECORD_MAGIC; multi-item writes _BATCH_MAGIC.
    off_single_put = file.size()
    info_sp = file.put("single_put", {"s": 1})
    off_single_many = file.size()
    (info_sm,) = file.put_many([("single_many", {"s": 2})])
    off_multi = file.size()
    infos_m = file.put_many([("multi_a", {"m": 1}), ("multi_b", {"m": 2})])
    raw = Path(file.path).read_bytes()
    assert raw[off_single_put : off_single_put + 8] == container._RECORD_MAGIC
    assert raw[off_single_many : off_single_many + 8] == container._RECORD_MAGIC
    assert raw[off_multi : off_multi + 8] == container._BATCH_MAGIC
    assert info_sp.offset == off_single_put and info_sm.offset == off_single_many
    assert infos_m[0].offset == off_multi and infos_m[1].offset == off_multi

    # status_index save/load works when container ends on a _BATCH_MAGIC record, and scans mixed records cleanly.
    status_index.save_index(file)
    forget_index(file.path)
    status_index.load_index(file)
    loaded_idx = _index(file.path)
    assert loaded_idx.header is not None
    assert loaded_idx.verified is False
    assert loaded_idx.end == file.size()
    assert loaded_idx.records["multi_b"] == infos_m[1]
    assert file.get("multi_a") == {"m": 1}
    assert file.get("multi_b") == {"m": 2}
    # Subsequent single append after batch record (with unverified snapshot discarded) scans mixed layout cleanly.
    info_tail = file.put("tail_single", {"t": 3})
    assert info_tail.seq == infos_m[1].seq + 1
    forget_index(file.path)
    assert file.get("seed") == {"v": 0}
    assert file.get("single_put") == {"s": 1}
    assert file.get("single_many") == {"s": 2}
    assert file.get("multi_a") == {"m": 1}
    assert file.get("multi_b") == {"m": 2}
    assert file.get("tail_single") == {"t": 3}


def test_b037_put_many_header_fsync_failure_does_not_poison_index(tmp_path, monkeypatch):
    file = _ckpt(tmp_path)
    file.put("k0", {"v": 0})
    idx = _index(file.path)
    end_before, seq_before, durable_before = idx.end, idx.next_seq, idx.durable_end

    real_fsync = container._fsync
    calls = 0

    def fail_on_header_fsync(fd):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("simulated batch header fsync failure")
        return real_fsync(fd)

    monkeypatch.setattr(container, "_fsync", fail_on_header_fsync)
    with pytest.raises(OSError, match="simulated batch header fsync failure"):
        file.put_many([("k1", {"v": 1}), ("k2", {"v": 2}), ("k3", {"v": 3})])

    assert calls == 1
    for key in ("k1", "k2", "k3"):
        assert key not in idx.records
    assert idx.end == end_before
    assert idx.next_seq == seq_before
    assert idx.durable_end == durable_before


def test_b037_batch_torn_tail_recovery_all_prefixes_phase1_and_truncated_eof(tmp_path, monkeypatch):
    src = _ckpt(tmp_path, "src")
    src.put("base", {"b": 0})
    base_size = src.size()
    infos = src.put_many(
        [
            ("r0_batch", {"x": np.arange(40, dtype=np.int32)}),
            ("r1_batch", {"y": np.arange(50, dtype=np.int32)}),
            ("r2_batch", {"z": np.arange(60, dtype=np.int32)}),
        ]
    )
    raw = Path(src.path).read_bytes()
    batch_bytes = raw[base_size:]
    hdr_size = container._BATCH_HEADER_SIZE
    assert hdr_size == 52
    assert batch_bytes[:8] == container._BATCH_MAGIC
    assert all(info.offset == base_size for info in infos)

    # 1. All-zero tail recovers cleanly; Format-1-style zeroed header followed by non-zero payload is refused.
    p = tmp_path / "all_zeros.ckpt"
    p.write_bytes(raw[:base_size] + bytes(19))
    f = CheckpointFile(p, kind="contig", name="src")
    forget_index(f.path)
    assert f.keys() == ("base",)
    with pytest.warns(RuntimeWarning, match="discarded an incomplete record"):
        added = f.put("after", {"tag": "all_zeros"})
    assert added.offset == base_size
    assert f.keys() == ("after", "base")

    for tag, suffix in (
        ("zero_hdr_full", bytes(hdr_size) + batch_bytes[hdr_size:]),
        ("zero_hdr_mid_payload", bytes(hdr_size) + batch_bytes[hdr_size : hdr_size + 37]),
    ):
        p = tmp_path / f"{tag}.ckpt"
        p.write_bytes(raw[:base_size] + suffix)
        f = CheckpointFile(p, kind="contig", name="src")
        forget_index(f.path)
        assert f.keys() == ("base",)
        with pytest.raises(ValueError, match="refusing to truncate"):
            f.put("after", {"tag": tag})

    # 2. Valid header with missing/zero trailer at EOF recovers cleanly (real fdatasync).
    trailer_size = container._TRAILER.size + container._U32.size
    for tag, suffix in (
        ("valid_hdr_missing_trailer", batch_bytes[: hdr_size + 12]),
        ("valid_hdr_zero_trailer", batch_bytes[:-trailer_size] + bytes(trailer_size)),
    ):
        p = tmp_path / f"{tag}.ckpt"
        p.write_bytes(raw[:base_size] + suffix)
        f = CheckpointFile(p, kind="contig", name="src")
        forget_index(f.path)
        assert f.keys() == ("base",)
        with pytest.warns(RuntimeWarning, match="discarded an incomplete record"):
            added = f.put("after", {"tag": tag})
        assert added.offset == base_size
        assert f.keys() == ("after", "base")

    # 3. Truncation at EVERY single byte offset k = 1..len(batch_bytes)-1 cleanly discards only the torn tail.
    p_trunc = tmp_path / "batch_trunc_all.ckpt"
    monkeypatch.setattr(container, "_fsync", lambda _fd: None)
    for k in range(1, len(batch_bytes)):
        p_trunc.write_bytes(raw[:base_size] + batch_bytes[:k])
        f = CheckpointFile(p_trunc, kind="contig", name="src")
        forget_index(f.path)
        assert f.keys() == ("base",)
        with pytest.warns(RuntimeWarning, match="discarded an incomplete record"):
            added = f.put("after", {"trunc": k})
        assert added.offset == base_size
        assert f.keys() == ("after", "base")


def test_b037_batch_committed_corruption_still_refused(tmp_path):
    src = _ckpt(tmp_path, "src")
    src.put("base", 0)
    base_size = src.size()
    infos = src.put_many([("r0", {"a": 1}), ("r1", {"b": 2})])
    batch_end = src.size()
    raw_one = Path(src.path).read_bytes()
    assert infos[0].offset == base_size

    # 1. Flipped byte inside committed batch header (magic, seq, stored_total, toc_offset, count, toc_crc)
    #    with intact header_crc must be REFUSED (never truncated).
    for byte_pos in (0, 8, 16, 24, 32, 40, 44):
        corrupt = bytearray(raw_one)
        corrupt[base_size + byte_pos] ^= 0x01
        bad = tmp_path / f"corrupt_hdr_{byte_pos}.ckpt"
        bad.write_bytes(bytes(corrupt))
        f = CheckpointFile(bad, kind="contig", name="src")
        forget_index(f.path)
        with pytest.raises(ValueError, match="refusing to truncate"):
            f.put("next", 3)

    # 2. Corrupted byte inside committed batch TOC must be REFUSED on both scan and append, and _torn is False.
    _magic, _seq, _written, stored_total, toc_offset, _count, _toc_crc = container._BATCH.unpack_from(
        raw_one, base_size
    )
    toc_abs = base_size + container._BATCH_HEADER_SIZE + toc_offset
    assert toc_abs < base_size + container._BATCH_HEADER_SIZE + stored_total
    corrupt_toc = bytearray(raw_one)
    corrupt_toc[toc_abs + 1] ^= 0xFF
    bad_toc = tmp_path / "corrupt_toc.ckpt"
    bad_toc.write_bytes(bytes(corrupt_toc))
    f_toc = CheckpointFile(bad_toc, kind="contig", name="src")
    forget_index(f_toc.path)
    with open(bad_toc, "rb") as fh:
        assert container._torn(fh.fileno(), base_size, len(corrupt_toc), infos[0].seq) is False
    with pytest.raises(ValueError, match="corrupt batch TOC"):
        f_toc.keys()
    with pytest.raises(ValueError, match="corrupt batch TOC"):
        f_toc.put("next", 3)

    # 3. Corrupted header byte (including zeroed CRC) before a subsequent valid record must be REFUSED.
    src.put("after_valid", {"c": 3})
    raw_two = Path(src.path).read_bytes()
    assert len(raw_two) > batch_end
    for zero_crc in (False, True):
        corrupt_mid = bytearray(raw_two)
        if zero_crc:
            corrupt_mid[base_size + container._BATCH.size : base_size + container._BATCH_HEADER_SIZE] = bytes(4)
        else:
            corrupt_mid[base_size + 40] ^= 0x01
        bad_mid = tmp_path / f"corrupt_mid_{zero_crc}.ckpt"
        bad_mid.write_bytes(bytes(corrupt_mid))
        f_mid = CheckpointFile(bad_mid, kind="contig", name="src")
        forget_index(f_mid.path)
        with pytest.raises(ValueError, match="refusing to truncate"):
            f_mid.put("next", 4)

    # 4. Flipped header_crc byte (48..51, to a non-zero corrupted value) and flipped trailer byte
    #    on a committed batch at EOF must be REFUSED (_torn is False, put raises ValueError).
    for byte_pos in (48, 49, 50, 51):
        corrupt_crc = bytearray(raw_one)
        orig = corrupt_crc[base_size + byte_pos]
        corrupt_crc[base_size + byte_pos] = orig ^ (0x01 if (orig ^ 0x01) != 0 else 0x02)
        bad_crc = tmp_path / f"corrupt_hcrc_{byte_pos}.ckpt"
        bad_crc.write_bytes(bytes(corrupt_crc))
        f_crc = CheckpointFile(bad_crc, kind="contig", name="src")
        forget_index(f_crc.path)
        with open(bad_crc, "rb") as fh:
            assert container._torn(fh.fileno(), base_size, len(corrupt_crc), infos[0].seq) is False
        with pytest.raises(ValueError, match="refusing to truncate"):
            f_crc.put("next", 5)

    trailer_size = container._TRAILER.size + container._U32.size
    for tail_off in (0, 8, 16, 24, trailer_size - 1):
        corrupt_tr = bytearray(raw_one)
        corrupt_tr[len(raw_one) - trailer_size + tail_off] ^= 0x01
        bad_tr = tmp_path / f"corrupt_trailer_{tail_off}.ckpt"
        bad_tr.write_bytes(bytes(corrupt_tr))
        f_tr = CheckpointFile(bad_tr, kind="contig", name="src")
        forget_index(f_tr.path)
        with open(bad_tr, "rb") as fh:
            assert container._torn(fh.fileno(), base_size, len(corrupt_tr), infos[0].seq) is False
        with pytest.raises(ValueError, match="refusing to truncate"):
            f_tr.put("next", 6)


def test_b037_single_record_zeroed_prefix_refused_and_phase2_k0_4_recovers(tmp_path):
    """Zeroing bytes 0..51 or 4..51 of a committed single record at EOF must be refused,
    while genuine Phase-2 single-record torn writes (k=0..4) still recover cleanly."""
    src = _ckpt(tmp_path, "single_src")
    src.put("base", {"b": 0})
    base_size = src.size()
    info = src.put("target_single", {"arr": np.arange(80, dtype=np.int64)})
    raw = Path(src.path).read_bytes()
    rec_bytes = raw[base_size:]
    header_size = info.payload_offset - info.offset
    assert info.offset == base_size
    assert header_size > container._RECORD.size > container._BATCH_HEADER_SIZE == 52

    # 1. Committed single record at EOF with bytes 0..51 zeroed (bytes 52..end intact) -> refused.
    zero_0_51 = bytearray(raw)
    zero_0_51[base_size : base_size + 52] = bytes(52)
    p0 = tmp_path / "single_zero_0_51.ckpt"
    p0.write_bytes(bytes(zero_0_51))
    f0 = CheckpointFile(p0, kind="contig", name="single_src")
    forget_index(f0.path)
    with open(p0, "rb") as fh:
        assert container._torn(fh.fileno(), base_size, len(zero_0_51), info.seq) is False
    with pytest.raises(ValueError, match="refusing to truncate"):
        f0.put("after", {"v": 1})

    # 2. Committed single record at EOF with bytes 4..51 zeroed (bytes 0..3 = b"HRCK", 52..end intact) -> refused.
    zero_4_51 = bytearray(raw)
    assert bytes(zero_4_51[base_size : base_size + 4]) == b"HRCK"
    zero_4_51[base_size + 4 : base_size + 52] = bytes(48)
    p4 = tmp_path / "single_zero_4_51.ckpt"
    p4.write_bytes(bytes(zero_4_51))
    f4 = CheckpointFile(p4, kind="contig", name="single_src")
    forget_index(f4.path)
    with open(p4, "rb") as fh:
        assert container._torn(fh.fileno(), base_size, len(zero_4_51), info.seq) is False
    with pytest.raises(ValueError, match="refusing to truncate"):
        f4.put("after", {"v": 2})

    # Also verify seq=1 committed single record (first record in file) with bytes 0..51 / 4..51 zeroed.
    first_src = _ckpt(tmp_path, "first_single")
    first_info = first_src.put("only_one", {"arr": np.arange(80, dtype=np.int64)})
    first_raw = Path(first_src.path).read_bytes()
    first_off = first_info.offset
    for start_zero in (0, 4):
        bad_first = bytearray(first_raw)
        bad_first[first_off + start_zero : first_off + 52] = bytes(52 - start_zero)
        pf = tmp_path / f"first_zero_{start_zero}_51.ckpt"
        pf.write_bytes(bytes(bad_first))
        ff = CheckpointFile(pf, kind="contig", name="first_single")
        forget_index(ff.path)
        with open(pf, "rb") as fh:
            assert container._torn(fh.fileno(), first_off, len(bad_first), first_info.seq) is False
            assert container._torn(fh.fileno(), first_off, len(bad_first), None) is False
        with pytest.raises(ValueError, match="refusing to truncate"):
            ff.put("after", {"v": 3})

    # 3. Format-2 never overwrites a pre-zeroed header slot: partial header over zeros with intact payload/trailer
    #    is refused, while truncated magic prefixes k=1..4 recover cleanly.
    for k in range(5):
        bad_rec = rec_bytes[:k] + bytes(header_size - k) + rec_bytes[header_size:]
        pk = tmp_path / f"single_zero_hdr_k{k}.ckpt"
        pk.write_bytes(raw[:base_size] + bad_rec)
        fk = CheckpointFile(pk, kind="contig", name="single_src")
        forget_index(fk.path)
        with open(pk, "rb") as fh:
            assert container._torn(fh.fileno(), base_size, base_size + len(bad_rec), info.seq) is False
        with pytest.raises(ValueError, match="refusing to truncate"):
            fk.put("after", {"k": k})


def test_b037_parse_batch_rejects_malformed_header_and_non_contiguous_toc(tmp_path):
    """_parse_batch rejects count < 2, toc_offset > stored_total, and overlapping/out-of-order/gapped TOC offsets."""

    def _build_raw_batch(
        seq: int,
        payload_bytes: bytes,
        toc_entries: list[tuple[int, int, int, int, int, bytes, bytes]],
        *,
        count_override: int | None = None,
        toc_offset_override: int | None = None,
    ) -> bytes:
        toc_bytes = b"".join(
            container._BATCH_ITEM.pack(rel, stored, dec, meta_off, nbuf, ident, len(key_b)) + key_b
            for rel, stored, dec, meta_off, nbuf, ident, key_b in toc_entries
        )
        toc_crc = zlib.crc32(toc_bytes)
        toc_offset = len(payload_bytes) if toc_offset_override is None else toc_offset_override
        stored_total = len(payload_bytes) + len(toc_bytes)
        count = len(toc_entries) if count_override is None else count_override
        batch_header = container._BATCH.pack(
            container._BATCH_MAGIC, seq, 1700000000.0, stored_total, toc_offset, count, toc_crc
        )
        header_crc = zlib.crc32(batch_header)
        body = batch_header + container._U32.pack(header_crc) + payload_bytes + toc_bytes
        rec_len = container._BATCH_HEADER_SIZE + stored_total + container._TRAILER.size + container._U32.size
        last_seq = seq + count - 1
        trailer = container._TRAILER.pack(container._TRAILER_MAGIC, last_seq, rec_len, header_crc, zlib.crc32(body))
        return body + trailer + container._U32.pack(zlib.crc32(trailer))

    def _run_parse(name: str, blob: bytes, expected_seq: int):
        p = tmp_path / f"{name}.bin"
        p.write_bytes(blob)
        with open(p, "rb") as fh:
            win = container._Window(fh.fileno(), len(blob))
            return container._parse_batch(win, 0, expected_seq, str(p))

    id0, id1 = b"\x01" * 16, b"\x02" * 16

    # Control: valid contiguous 2-item batch parses cleanly.
    valid_blob = _build_raw_batch(
        1,
        b"aaaaabbbbb",
        [(0, 5, 5, 0, 0, id0, b"k0"), (5, 5, 5, 0, 0, id1, b"k1")],
    )
    parsed = _run_parse("valid", valid_blob, 1)
    assert parsed is not None
    infos, end = parsed
    assert len(infos) == 2 and end == len(valid_blob)
    assert [info.key for info in infos] == ["k0", "k1"]

    # 1. count < 2 (count=1 and count=0).
    for bad_count, seq, entries in (
        (1, 1, [(0, 5, 5, 0, 0, id0, b"k0")]),
        (0, 2, []),
    ):
        blob = _build_raw_batch(seq, b"aaaaa", entries, count_override=bad_count)
        with pytest.raises(ValueError, match="invalid batch header"):
            _run_parse(f"bad_count_{bad_count}", blob, seq)

    # 2. toc_offset > stored_total.
    entries_ok = [(0, 5, 5, 0, 0, id0, b"k0"), (5, 5, 5, 0, 0, id1, b"k1")]
    toc_size = sum(container._BATCH_ITEM.size + len(e[6]) for e in entries_ok)
    bad_toc_off = _build_raw_batch(1, b"aaaaabbbbb", entries_ok, toc_offset_override=10 + toc_size + 1)
    with pytest.raises(ValueError, match="invalid batch header"):
        _run_parse("bad_toc_off", bad_toc_off, 1)

    # 3. Overlapping, out-of-order, and gapped (leading / mid / trailing) rel_payload_offset.
    bad_layouts = (
        ("overlap", b"a" * 10, [(0, 6, 6, 0, 0, id0, b"k0"), (4, 6, 6, 0, 0, id1, b"k1")]),
        ("out_of_order", b"a" * 10, [(5, 5, 5, 0, 0, id0, b"k0"), (0, 5, 5, 0, 0, id1, b"k1")]),
        ("leading_gap", b"a" * 12, [(2, 5, 5, 0, 0, id0, b"k0"), (7, 5, 5, 0, 0, id1, b"k1")]),
        ("mid_gap", b"a" * 12, [(0, 5, 5, 0, 0, id0, b"k0"), (7, 5, 5, 0, 0, id1, b"k1")]),
        ("trailing_gap", b"a" * 12, [(0, 5, 5, 0, 0, id0, b"k0"), (5, 5, 5, 0, 0, id1, b"k1")]),
    )
    for tag, payload_b, entries in bad_layouts:
        blob = _build_raw_batch(1, payload_b, entries)
        with pytest.raises(ValueError, match="corrupt checkpoint container"):
            _run_parse(tag, blob, 1)


def test_b037_publish_many_idempotence_conflict_atomicity_and_namespaced(tmp_path, monkeypatch):
    file = _ckpt(tmp_path)
    lock_ex_calls = 0
    fsync_calls = 0
    real_flock = fcntl.flock
    real_fsync = container._fsync

    # Count only this thread's calls: a background thread left by an earlier test in the same xdist worker (e.g. the
    # memory governor's shared-ledger flock) must not inflate the publish path's lock and fsync counts.
    caller = threading.get_ident()

    def spy_flock(fd, op):
        nonlocal lock_ex_calls
        if threading.get_ident() == caller and (op & fcntl.LOCK_EX) == fcntl.LOCK_EX and not (op & fcntl.LOCK_NB):
            lock_ex_calls += 1
        return real_flock(fd, op)

    def spy_fsync(fd):
        nonlocal fsync_calls
        if threading.get_ident() == caller:
            fsync_calls += 1
        return real_fsync(fd)

    monkeypatch.setattr(fcntl, "flock", spy_flock)
    monkeypatch.setattr(container, "_fsync", spy_fsync)

    recs = [(f"rec/{i}", f"{i:064x}", {"i": i, "v": np.arange(i + 2, dtype=np.int32)}) for i in range(6)]
    # First batch creates container (1 fsync in _create) + 1 flock + 1 fsync for all 6 records (Format-2).
    first = publish_many(file, recs)
    assert len(first) == 6
    assert lock_ex_calls == 1
    assert fsync_calls == 2  # 1 container _create + 1 single-write batch _sync

    # Re-publishing exact duplicates appends zero bytes and returns identical RecordInfos.
    size_after_first = file.size()
    lock_ex_calls = fsync_calls = 0
    second = publish_many(file, recs)
    assert second == first
    assert file.size() == size_after_first
    assert lock_ex_calls == 1
    assert fsync_calls == 0  # durable_end already covers index.end

    # Mixed batch: 2 existing matching + 2 new + 1 intra-batch duplicate -> appends only the 2 new records.
    lock_ex_calls = fsync_calls = 0
    mixed = [
        recs[0],
        ("rec/new0", "a" * 64, {"x": 10}),
        recs[3],
        ("rec/new0", "a" * 64, {"x": 10}),
        ("rec/new1", "b" * 64, {"x": 20}),
    ]
    got = publish_many(file, mixed)
    assert len(got) == 5
    assert got[0] == first[0]
    assert got[2] == first[3]
    assert got[1] == got[3]
    assert got[4].seq == got[1].seq + 1
    assert lock_ex_calls == 1
    assert fsync_calls == 1

    # Atomic conflict against disk: new key BEFORE conflicting existing key MUST NOT be written.
    size_before_conflict = file.size()
    with pytest.raises(CheckpointMismatch):
        publish_many(
            file,
            [
                ("rec/unwritten", "c" * 64, {"x": 1}),
                ("rec/0", "f" * 64, {"i": 999}),  # conflicts with existing rec/0 derivation
            ],
        )
    assert file.size() == size_before_conflict
    assert not file.has("rec/unwritten")

    # Intra-batch conflict: same key with two different derivations raises before touching file.
    with pytest.raises(CheckpointMismatch):
        publish_many(file, [("rec/clash", "1" * 64, 1), ("rec/clash", "2" * 64, 2)])
    assert file.size() == size_before_conflict

    # NamespacedFile compatibility without modifying store/namespace.py.
    loc = StoreLocation(
        root=str(tmp_path / "ns_run"),
        namespace="alt",
        keys=("scoped_k",),
        manifest_fields={},
        prefixes=("selection",),
    )
    ns_store = CheckpointStore(loc)
    ns_file = ns_store.contig("c1")
    ns_infos = publish_many(
        ns_file,
        [
            ("selection/memo/c1:000000/initial", "1" * 64, {"m": 1}),
            ("selection/block/c1:000000/initial", "2" * 64, {"b": 2}),
            ("shared/key", "3" * 64, {"s": 3}),
        ],
    )
    assert ns_infos[0].key == "analysis/alt/selection/memo/c1:000000/initial"
    assert ns_infos[1].key == "analysis/alt/selection/block/c1:000000/initial"
    assert ns_infos[2].key == "shared/key"
    assert resume(ns_file, "selection/block/c1:000000/initial", "2" * 64).payload == {"b": 2}
    assert resume(ns_file, "shared/key", "3" * 64).payload == {"s": 3}
    # Second put_many directly on NamespacedFile.
    pm = ns_file.put_many([("scoped_k", {"ok": True}), ("plain_k", {"ok": 2})])
    assert pm[0].key == "analysis/alt/scoped_k"
    assert pm[1].key == "plain_k"
    assert ns_file.get("scoped_k") == {"ok": True}
    assert ns_file.get("plain_k") == {"ok": 2}


# ---------------------------------------------------------------------------
# B-244: WindowArray.gather sparse run-coalescing & ArrayReader._chunk borrow=False
# ---------------------------------------------------------------------------


def test_b244_window_gather_duplicates_unsorted_negative_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(codec, "_CHUNK_BYTES", 4096)
    monkeypatch.setattr(codec, "_DIRECT_BUFFER_BYTES", 1024)
    rng = np.random.default_rng(44301)
    gl = rng.normal(size=(12, 80, 3)).astype(np.float32)
    counts = rng.integers(0, 50, size=(12, 80)).astype(np.int32)
    file = _ckpt(tmp_path, "win_dup")
    file.put("ev", {"gl": gl, "counts": counts})

    column_cases = [
        np.array([5, 5, 7], dtype=np.int64),  # classic right - left == len(columns) duplicate trap!
        np.array([9, 9, 9, 9], dtype=np.int64),
        np.array([79, 0, 42, 0, 79, 5, 4, 3], dtype=np.int64),
        np.array([-1, 0, -2, -1, 10], dtype=np.int64),
        np.array([7, 6, 5, 6], dtype=np.int64),
        slice(4, 19),
        np.array([], dtype=np.int64),
    ]
    with file.open_arrays("ev", ("gl", "counts")) as reader:
        for cols in column_cases:
            for name, arr in (("gl", gl), ("counts", counts)):
                got = reader[name].gather(slice(2, 10), cols)
                expected = arr[2:10][:, cols]
                assert got.dtype == expected.dtype and got.shape == expected.shape
                assert got.flags.c_contiguous and got.flags.owndata
                np.testing.assert_array_equal(got, expected)  # exact stored bytes
        # Empty sample slice still validates column bounds (including negative normalization).
        empty_rows = reader["counts"].gather(slice(5, 5), np.array([0, 79], dtype=np.int64))
        assert empty_rows.shape == (0, 2) and empty_rows.flags.owndata
        empty_neg = reader["counts"].gather(slice(0, 0), np.array([-1], dtype=np.int64))
        assert empty_neg.shape == (0, 1) and empty_neg.flags.owndata
        with pytest.raises(IndexError):
            reader["counts"].gather(slice(0, 0), np.array([999], dtype=np.int64))
        # Validation errors.
        with pytest.raises(IndexError):
            reader["counts"].gather(slice(0, 2), np.array([0, 80], dtype=np.int64))
        with pytest.raises(IndexError):
            reader["counts"].gather(slice(0, 2), np.array([-81], dtype=np.int64))
        with pytest.raises(ValueError, match="1D column"):
            reader["counts"].gather(slice(0, 2), np.zeros((2, 2), dtype=np.int64))


def test_b244_sparse_gather_skips_intervening_chunks_and_bounds_scratch_ram(tmp_path, monkeypatch):
    chunk_bytes = 64 << 10
    monkeypatch.setattr(codec, "_CHUNK_BYTES", chunk_bytes)
    monkeypatch.setattr(codec, "_DIRECT_BUFFER_BYTES", 16 << 10)
    monkeypatch.setattr(slices, "CACHE_BYTES", 4 * chunk_bytes)

    rng = np.random.default_rng(44302)
    n_samples, n_sites = 4, 200_000  # row = 1.6 MiB, total = 6.4 MiB (~100 physical chunks)
    counts = rng.integers(0, 100, size=(n_samples, n_sites, 2), dtype=np.int32)
    file = _ckpt(tmp_path, "sparse")
    file.put("ev", {"counts": counts})

    # Two pilot blocks at opposite ends of the chromosome (50 sites spanning 199,970 columns = ~1.6 MiB).
    pilot_cols = np.concatenate([np.arange(10, 30, dtype=np.int64), np.arange(199_950, 199_980, dtype=np.int64)])
    touched_chunks: list[tuple[int, int]] = []
    real_chunk = slices.ArrayReader._chunk

    def spy_chunk(self, group, index):
        touched_chunks.append((group, index))
        return real_chunk(self, group, index)

    monkeypatch.setattr(slices.ArrayReader, "_chunk", spy_chunk)

    with file.open_arrays("ev", ("counts",)) as reader:
        total_chunks = len(reader.groups[reader["counts"].group][0])
        assert total_chunks >= 90

        # Warm first so tracemalloc measures only the gather's scratch/result allocation cleanly.
        got = reader["counts"].gather(slice(0, n_samples), pilot_cols)
        np.testing.assert_array_equal(got, counts[:, pilot_cols])
        distinct_chunks = len(set(touched_chunks))
        # At most 2 chunks per sample row (beginning + end) instead of all ~100 chunks!
        assert distinct_chunks <= 2 * n_samples
        assert distinct_chunks * 10 < total_chunks

        # Measure peak memory of sparse gather with cache warm (no whole-chromosome 1.6 MiB scratch!).
        # Re-open with larger cache so cached chunks stay resident and we isolate gather's own allocation.
        monkeypatch.setattr(slices, "CACHE_BYTES", 16 * chunk_bytes)
        _ = reader["counts"].gather(slice(0, n_samples), pilot_cols)
        tracemalloc.start()
        try:
            got2 = reader["counts"].gather(slice(0, n_samples), pilot_cols)
            _cur, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        np.testing.assert_array_equal(got2, counts[:, pilot_cols])
        # Result itself is 4 * 50 * 8 = 1,600 B; old code allocated a 1.6 MiB scratch buffer!
        assert peak < 64 << 10

        # Periodic sparse query where every adjacent gap < 4 KiB (200 * 8 = 1,600 B) spanning 800 KiB:
        # coalesced non-contiguous runs must stay bounded by _MAX_COALESCED_RUN_BYTES (256 KiB).
        periodic = np.arange(0, 100_000, 200, dtype=np.int64)
        runs = slices._coalesce_column_runs(periodic, 8)
        assert len(runs) >= 3
        assert all((r - l) * 8 <= slices._MAX_COALESCED_RUN_BYTES for l, r, _, _, rel in runs if rel is not None)
        got_periodic = reader["counts"].gather(slice(1, 3), periodic)
        np.testing.assert_array_equal(got_periodic, counts[1:3][:, periodic])


def test_b244_array_reader_chunk_passes_borrow_false_under_idle_cpus(tmp_path, monkeypatch):
    monkeypatch.setattr(codec, "_CHUNK_BYTES", 2 << 20)
    monkeypatch.setattr(codec, "_DIRECT_BUFFER_BYTES", 1 << 20)
    monkeypatch.setattr(codec, "idle_cpus", lambda: 32)

    # > 2 MiB array so _codec_threads(1, raw_size, borrow=True) would have borrowed up to 2 threads!
    arr = np.arange(600_000, dtype=np.int32).reshape(60, 10_000)
    file = _ckpt(tmp_path, "borrow")
    file.put("ev", {"arr": arr})

    seen_calls: list[tuple[str, int, bool, int]] = []
    real_decompress = codec._decompress_into

    def spy_decompress(blob, destination, nthreads, context, *, borrow=True):
        effective = codec._codec_threads(nthreads, memoryview(destination).nbytes, borrow=borrow)
        seen_calls.append((context, nthreads, borrow, effective))
        return real_decompress(blob, destination, nthreads, context, borrow=borrow)

    monkeypatch.setattr(codec, "_decompress_into", spy_decompress)
    with file.open_arrays("ev", ("arr",)) as reader:
        got = reader["arr"].gather(slice(0, 5), np.arange(0, 100, dtype=np.int64))
    np.testing.assert_array_equal(got, arr[:5, :100])
    window_calls = [entry for entry in seen_calls if entry[0] == "window chunk"]
    assert window_calls
    assert all(nthreads == 1 and borrow is False and effective == 1 for _, nthreads, borrow, effective in window_calls)


# ---------------------------------------------------------------------------
# B-037 + B-010: Selection chunk publish batching & IPC trim
# ---------------------------------------------------------------------------


def _selection_fixture(n_samples: int = 4, n_blocks: int = 4, sites_per_block: int = 5):
    total_sites = n_blocks * sites_per_block
    positions = np.arange(1, total_sites + 1, dtype=np.int64) * 100
    gl = np.broadcast_to(np.array([0.92, 0.06, 0.02], dtype=np.float64), (n_samples, total_sites, 3)).copy()
    # Make a couple of polymorphic sites per block so blocks are non-trivial.
    for b in range(n_blocks):
        lo = b * sites_per_block
        gl[: n_samples // 2, lo + 1] = [0.02, 0.06, 0.92]
        gl[n_samples // 2 :, lo + 2] = [0.04, 0.92, 0.04]
    observed = np.ones((n_samples, total_sites), dtype=bool)
    loo = np.broadcast_to(np.array([0.45, 0.45], dtype=np.float32), (n_samples, total_sites, 2)).copy()
    cohort = np.broadcast_to(np.array([0.45, 0.10, 0.45], dtype=np.float64), (total_sites, 3)).copy()
    evidence = ContigEvidence(
        payload_identity="p" * 64,
        contig="c1",
        sample_ids=tuple(f"s{i}" for i in range(n_samples)),
        positions=positions,
        counts=None,
        likelihoods=gl,
        observed=observed,
        discovery_sites=np.ones(total_sites, dtype=bool),
        founder_excluded=np.zeros(n_samples, dtype=bool),
        site_information=np.full(total_sites, 0.25, dtype=np.float64),
        cohort_frequencies=cohort,
        loo_frequencies=loo,
    )
    tasks: list[BlockTask] = []
    for b in range(n_blocks):
        lo = b * sites_per_block
        hi = lo + sites_per_block
        tasks.append(
            BlockTask(
                index=b,
                block=b,
                site_start=lo,
                positions=positions[lo:hi],
                kept=np.ones(sites_per_block, dtype=bool),
                columns=np.arange(lo, hi, dtype=np.int64),
                intervals=np.full(sites_per_block - 1, 0.005, dtype=np.float64),
                latent=np.array([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]], dtype=np.int64),
                proposals=(),
                founders=None,
                witness=None,
                incumbent=None,
                incumbent_release=None,
                memo=None,
                keep_memo=True,
                label=f"c1/initial/i{b}",
            )
        )
    settings = (SelectionParameters(), DiscoveryParameters(), 3.0, 0.01)
    return evidence, tuple(tasks), settings


def test_b037_b010_selection_chunk_batching_equivalence_claim_busy_and_ipc_trim(tmp_path, monkeypatch):
    evidence, blocks, settings = _selection_fixture(n_samples=4, n_blocks=4, sites_per_block=5)

    # 1. Baseline: full mode without store (pure in-memory scientific reference).
    ref_expansion = selection_tasks.round_expansion(
        blocks, settings, evidence, outlier_rate=0.0, contig="c1", round_name="initial", max_threads=1
    )
    ref_results = [task.function(*task.args, **task.kwargs) for task in ref_expansion.subtasks]
    ref_selected = selection_tasks._gather_round(None, tuple(range(4)), (), ref_results, return_mode="full")
    full_reply_bytes = sum(len(pickle.dumps(r)) for r in ref_results)

    # 2. Recorded production mode (return_mode="none") + batched publish_many counting container flocks & fsyncs.
    file = _ckpt(tmp_path, "sel_batch")
    file.put("seed", {"ok": True})  # pre-create container so we count selection publishes only
    scope = SelectionRecords(file, "c1", "initial", "round-id-1")

    expansion = selection_tasks.round_expansion(
        blocks,
        settings,
        evidence,
        outlier_rate=0.0,
        scope=scope,
        contig="c1",
        round_name="initial",
        max_threads=1,
        retain_memos=False,
        return_mode="none",
    )
    assert len(expansion.subtasks) >= 1
    # Verify _BlockEvidence projection strips unused ContigEvidence fields from task args.
    for task in expansion.subtasks:
        task_ev = task.args[2]
        assert isinstance(task_ev, selection_tasks._BlockEvidence)
        assert not hasattr(task_ev, "positions")
        assert not hasattr(task_ev, "site_information")
        assert not hasattr(task_ev, "cohort_frequencies")
        assert not hasattr(task_ev, "sample_ids")

    # Count container-file flocks & fsyncs when running all 4 blocks in one chunk via _run_blocks.
    container_ino = os.stat(file.path).st_ino
    container_flocks = 0
    container_fsyncs = 0
    real_flock = fcntl.flock
    real_fsync = container._fsync

    def spy_flock(fd, op):
        nonlocal container_flocks
        if (op & fcntl.LOCK_EX) == fcntl.LOCK_EX and not (op & fcntl.LOCK_NB):
            if os.fstat(fd).st_ino == container_ino:
                container_flocks += 1
        return real_flock(fd, op)

    def spy_fsync(fd):
        nonlocal container_fsyncs
        if os.fstat(fd).st_ino == container_ino:
            container_fsyncs += 1
        return real_fsync(fd)

    monkeypatch.setattr(fcntl, "flock", spy_flock)
    monkeypatch.setattr(container, "_fsync", spy_fsync)

    block_ev = selection_tasks._BlockEvidence(
        evidence.likelihoods, evidence.observed, evidence.loo_frequencies, False
    )
    chunk_reply = selection_tasks._run_blocks(
        blocks,
        settings,
        block_ev,
        scope,
        outlier_rate=0.0,
        reverse=False,
        retain_memos=False,
        return_records=False,
    )
    # 4 blocks x (memo + block) = 8 records published with 1 flock and 1 fsync (Format-2 single-write).
    assert container_flocks == 1
    assert container_fsyncs == 1
    assert chunk_reply == (0, 1, 2, 3)
    assert len(pickle.dumps(chunk_reply)) * 20 < full_reply_bytes
    assert not list(tmp_path.glob("*.claim"))

    # Complete round via _gather_round(return_mode="none") -> returns () and persists identical records.
    gathered = selection_tasks._gather_round(scope, (0, 1, 2, 3), (), (chunk_reply,), return_mode="none")
    assert gathered == ()
    loaded = scope.load_selections(memos=True)
    assert len(loaded) == len(ref_selected) == 4
    for actual, expected in zip(loaded, ref_selected, strict=True):
        assert actual.index == expected.index
        np.testing.assert_array_equal(actual.panel.calls, expected.panel.calls)
        # Same deterministic computation (rtol=1e-9, atol=1e-10 per AGENTS.md §2.6).
        np.testing.assert_allclose(actual.panel.alt_probability, expected.panel.alt_probability, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(actual.panel.support, expected.panel.support, rtol=1e-9, atol=1e-10)
        np.testing.assert_array_equal(actual.panel.unknown_slots, expected.panel.unknown_slots)
        np.testing.assert_array_equal(actual.outcome.fit.panel, expected.outcome.fit.panel)
        np.testing.assert_allclose(actual.outcome.fit.frequencies, expected.outcome.fit.frequencies, rtol=1e-9, atol=1e-10)
        assert actual.memo is not None and set(actual.memo.fits) == set(expected.memo.fits)

    # 3. Partial resume in return_mode="none" uses metadata-only batch check & schedules only pending blocks.
    file_resume = _ckpt(tmp_path, "sel_resume")
    scope_resume = SelectionRecords(file_resume, "c1", "initial", "round-id-2")
    scope_resume.save_block(ref_selected[0])
    resume_exp = selection_tasks.round_expansion(
        blocks,
        settings,
        evidence,
        outlier_rate=0.0,
        scope=scope_resume,
        contig="c1",
        round_name="initial",
        max_threads=1,
        retain_memos=False,
        return_mode="none",
    )
    assert resume_exp.gather.args[2] == (0,)  # saved holds int index only, NOT BlockSelection!
    scheduled_indices = sorted(b.index for task in resume_exp.subtasks for b in task.args[0])
    assert scheduled_indices == [1, 2, 3]

    # 4. ClaimBusy preserves partial chunk progress (flushes unblocked blocks in 1 batch before raising ClaimBusy).
    file_busy = _ckpt(tmp_path, "sel_busy")
    scope_busy = SelectionRecords(file_busy, "c1", "initial", "round-id-3")
    with claim(scope_busy.file, scope_busy.key("block", 1), scope_busy.derivation("block", 1), blocking=False) as needed:
        assert needed is True
        with pytest.raises(ClaimBusy):
            selection_tasks._run_blocks(
                blocks,
                settings,
                block_ev,
                scope_busy,
                outlier_rate=0.0,
                reverse=False,
                retain_memos=False,
                return_records=False,
            )
    # Blocks 0, 2, 3 were published despite block 1 being busy.
    assert scope_busy.load_block(0, memos=False) is not None
    assert scope_busy.load_block(1, memos=False) is None
    assert scope_busy.load_block(2, memos=False) is not None
    assert scope_busy.load_block(3, memos=False) is not None
    # Retry publishes block 1 and returns all 4 indices without recomputing 0, 2, 3.
    retry_reply = selection_tasks._run_blocks(
        blocks,
        settings,
        block_ev,
        scope_busy,
        outlier_rate=0.0,
        reverse=False,
        retain_memos=False,
        return_records=False,
    )
    assert retry_reply == (0, 1, 2, 3)
    assert scope_busy.load_block(1, memos=False) is not None

    # 5. _PUBLISH_BATCH_MAX mid-chunk flush works cleanly across multiple batches.
    monkeypatch.setattr(selection_tasks, "_PUBLISH_BATCH_MAX", 2)
    file_cap = _ckpt(tmp_path, "sel_cap")
    scope_cap = SelectionRecords(file_cap, "c1", "initial", "round-id-4")
    cap_reply = selection_tasks._run_blocks(
        blocks,
        settings,
        block_ev,
        scope_cap,
        outlier_rate=0.0,
        reverse=False,
        retain_memos=False,
        return_records=False,
    )
    assert cap_reply == (0, 1, 2, 3)
    assert not list(tmp_path.glob("*sel_cap*.claim"))
    assert all(scope_cap.load_block(i, memos=True) is not None for i in range(4))


def test_b010_trim_block_task_and_context_proposal_return_trim(tmp_path):
    evidence, blocks, settings = _selection_fixture(n_samples=4, n_blocks=2, sites_per_block=5)
    b0 = blocks[0]
    sel0 = rounds.select_block(
        b0,
        evidence.likelihoods[:, b0.columns],
        evidence.observed[:, b0.columns],
        settings,
        reverse=False,
        cohort=evidence.loo_frequencies[:, b0.columns].astype(np.float64),
    )

    # Case A: witness is None, context_cells == 0, incumbent_withheld_by_ties == 0 -> drop incumbent_panel, keep release.
    t_no_ties = BlockTask(
        **{
            **b0.__dict__,
            "incumbent": sel0.outcome,
            "incumbent_release": sel0.release,
            "incumbent_panel": sel0.panel,
            "incumbent_withheld_by_ties": 0,
            "witness": None,
        }
    )
    trimmed_a = selection_tasks._trim_block_task(t_no_ties)
    assert trimmed_a.incumbent_release is sel0.release
    assert trimmed_a.incumbent_panel is None

    # Case B: witness is not None -> drop incumbent_release, but KEEP incumbent_panel when withheld_by_ties > 0.
    t_witness = BlockTask(
        **{
            **t_no_ties.__dict__,
            "witness": np.ones((2, 5), dtype=bool),
            "incumbent_withheld_by_ties": 1,
        }
    )
    trimmed_b = selection_tasks._trim_block_task(t_witness)
    assert trimmed_b.incumbent_release is None
    assert trimmed_b.incumbent_panel is sel0.panel
    t_witness_no_ties = BlockTask(**{**t_witness.__dict__, "incumbent_withheld_by_ties": 0})
    trimmed_b0 = selection_tasks._trim_block_task(t_witness_no_ties)
    assert trimmed_b0.incumbent_release is None
    assert trimmed_b0.incumbent_panel is None

    # Case C: context_cells > 0 on incumbent_release -> drop incumbent_release, KEEP incumbent_panel if withheld_by_ties > 0.
    rel_ctx = PathRelease(
        calls=sel0.release.calls,
        probability=sel0.release.probability,
        supporters=sel0.release.supporters,
        unknown_copy_fraction=sel0.release.unknown_copy_fraction,
        has_depth=sel0.release.has_depth,
        unknown_slots=sel0.release.unknown_slots,
        unknown_mass=sel0.release.unknown_mass,
        context_cells=3,
    )
    t_ctx_rel = BlockTask(**{**t_no_ties.__dict__, "incumbent_release": rel_ctx, "incumbent_withheld_by_ties": 1})
    trimmed_c = selection_tasks._trim_block_task(t_ctx_rel)
    assert trimmed_c.incumbent_release is None
    assert trimmed_c.incumbent_panel is sel0.panel
    t_ctx_rel_no_ties = BlockTask(**{**t_ctx_rel.__dict__, "incumbent_withheld_by_ties": 0})
    trimmed_c0 = selection_tasks._trim_block_task(t_ctx_rel_no_ties)
    assert trimmed_c0.incumbent_release is None
    assert trimmed_c0.incumbent_panel is None

    # Case D: witness is None, context_cells == 0, incumbent_withheld_by_ties > 0 -> KEEP both!
    t_keep = BlockTask(**{**t_no_ties.__dict__, "incumbent_withheld_by_ties": 1})
    trimmed_d = selection_tasks._trim_block_task(t_keep)
    assert trimmed_d.incumbent_release is sel0.release
    assert trimmed_d.incumbent_panel is sel0.panel

    # Context proposal trim_return: full report arrays persisted on disk, stripped from returned IPC tuple.
    file = _ckpt(tmp_path, "ctx_trim")
    scope = SelectionRecords(file, "c1", "l1", "ctx-round-1")
    panel0 = sel0.panel
    prop = ContextProposal(
        block=panel0.block,
        covered=True,
        calls=panel0.calls,
        posterior_alt=np.full(panel0.calls.shape, 0.9, dtype=np.float64),
        support=np.full(panel0.calls.shape, 3.0, dtype=np.float64),
        unknown_slots=np.array([0.125, 0.875, 1.5, 2.0], dtype=np.float64),
        multiplicity=np.ones(panel0.calls.shape[0], dtype=np.int64),
        witnessed=np.ones(panel0.calls.shape, dtype=bool),
    )
    report = {
        "half_band_sites": 0,
        "support_band_sites": 0,
        "cube_sites": 0,
        "core_cube_sites": 0,
        "core_ball_sites": 0,
        "bp_nonconverged": 0,
        "ascent_backstop_hits": 0,
        "recentre_backstop_hits": 0,
        "complement_mode_sites": 0,
        "multimodal_abstained": 0,
        "guard_withheld": 0,
    }
    spec = SimpleNamespace(index=0, members=(0,))
    finished = [(0, [prop], 0, 0, panel0.sites, panel0.founders, report)]
    trimmed_props, _summary = selection_tasks._gather_context(
        (panel0,), (spec,), 0, finished, scope, trim_return=True
    )
    assert trimmed_props[0].posterior_alt is None
    assert trimmed_props[0].support is None
    assert trimmed_props[0].unknown_slots is None
    np.testing.assert_array_equal(trimmed_props[0].calls, prop.calls)
    np.testing.assert_array_equal(trimmed_props[0].founders, prop.founders)
    np.testing.assert_array_equal(trimmed_props[0].founder_witness, prop.founder_witness)

    # On disk, the persisted proposals record MUST retain full posterior_alt, support, unknown_slots!
    persisted = scope.load_proposals()
    assert persisted is not None and len(persisted) == 1
    assert persisted[0].posterior_alt is not None and persisted[0].support is not None
    np.testing.assert_allclose(persisted[0].posterior_alt, prop.posterior_alt, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(persisted[0].support, prop.support, rtol=1e-9, atol=1e-10)
    # Exact by construction, the posterior means are stored and read back.
    np.testing.assert_array_equal(persisted[0].unknown_slots, prop.unknown_slots)


def test_448_selection_byte_flush_preserves_memo_and_block(tmp_path, monkeypatch):
    evidence, blocks, settings = _selection_fixture(n_samples=4, n_blocks=3, sites_per_block=5)
    file = _ckpt(tmp_path, "byte_limit")
    scope = SelectionRecords(file, "c1", "initial", "byte-limit")
    block_ev = selection_tasks._BlockEvidence(
        evidence.likelihoods, evidence.observed, evidence.loo_frequencies, False
    )
    monkeypatch.setattr(selection_tasks, "_PUBLISH_BYTES", 1)
    reply = selection_tasks._run_blocks(
        blocks, settings, block_ev, scope, outlier_rate=0.0, reverse=False, retain_memos=False, return_records=False
    )
    assert reply == (0, 1, 2)
    # Records from one frame share an offset. The small byte allowance forces three distinct frames.
    offsets = [file.info(scope.key("block", i)).offset for i in reply]
    assert len(set(offsets)) == 3
    assert [file.info(scope.key("memo", i)).offset for i in reply] == offsets
    assert all(scope.load_block(i, memos=True).memo is not None for i in reply)
