"""Wave 1A regression tests: store crash safety, multi-node concurrency, perf, and contract invariants.

Covers:
- B-007: _append / _append_lock hold append_lock + flock through _sync() and mutate index only after durable sync
- B-008: _torn() recovers partial record-header crash prefixes (k=1..31 and up to header_size-1) while refusing
         real corruption; _Window.read loops on short os.pread
- B-100: codec.write_payload unique host+pid+tid+nonce temp files with O_CREAT|O_EXCL retry; protocol.claim
         avoids unlinking live claim targets, re-stats on acquisition, and defeats lagging st_size via data reads
- B-101: status_index.load_index validates header/kind/name/bounds/boundary before populating _INDEXES and
         never allows unverified snapshots to poison append or scientific resume
- B-104: eliminate redundant metadata unpickles and duplicate file opens across decode_items,
         publication_metadata, open_windows, read_output, and completed_stages
- B-105: decode_items compares selected bytes against unpadded group payload bytes (detach=False on full select)
- B-102: observation_counts() handles PairArray(..., kind="counts") on both axis=0 and axis=1 without double-counting
- B-103: PreparedChromosome.schema == 9 and FounderRefit.schema == 7 round-trips
- B-246: bare tuple/list annotations in contracts/payload.py and FitSummary.work_counters default_factory
- B-247: SummaryMapping dataclass types and None fields preserved by freeze_record_arrays and payload._readonly
- B-294: ComponentPainting.published_view() None guards for published_member_ids and paths
"""

from __future__ import annotations

import builtins
import fcntl
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from haplotype_reconstruction.contracts.assembly import (
    ComponentRefinement,
    CountDecisionRecord,
    CountPass,
    FitAcceptanceTotals,
    FitSummary,
    FitWorkCounters,
)
from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods
from haplotype_reconstruction.contracts.observations import observation_counts, pair_views, slice_observed
from haplotype_reconstruction.contracts.painting import (
    ComponentPainting,
    PaintingBins,
    PaintingStates,
    PaintingTransitions,
    TrackStatus,
)
from haplotype_reconstruction.contracts.payload import _readonly, from_payload, to_payload
from haplotype_reconstruction.contracts.pedigree import (
    EligibilityRecord,
    PreparedChromosome,
    SummaryMapping,
)
from haplotype_reconstruction.contracts.refit import ComponentRefit, FounderRefit
from haplotype_reconstruction.contracts.roles import freeze_record_arrays, record_field
from haplotype_reconstruction.core.errors import InputError, InvariantError
from haplotype_reconstruction.store import codec, container, protocol, status_index
from haplotype_reconstruction.store.container import (
    CheckpointFile,
    CheckpointMismatch,
    _index,
    _Window,
    forget_index,
)
from haplotype_reconstruction.store.protocol import (
    ClaimBusy,
    claim,
    is_complete,
    mark_complete,
    open_windows,
    publication_metadata,
    publish,
    publish_output,
    read_output,
    resume,
)

pytestmark = pytest.mark.method_unit("eng-14")


def _ckpt(tmp_path: Path, name: str = "c1") -> CheckpointFile:
    return CheckpointFile(tmp_path / f"{name}.ckpt", kind="contig", name=name)


# ---------------------------------------------------------------------------
# B-007: _append / _append_lock hold append_lock + flock through _sync()
#        and mutate in-process index only after durable header sync succeeds
# ---------------------------------------------------------------------------


def test_b007_flock_and_append_lock_held_inside_sync_before_index_mutation(tmp_path, monkeypatch):
    file = _ckpt(tmp_path)
    file.put("seed", {"v": 0})

    observations: list[dict[str, Any]] = []
    original_sync = CheckpointFile._sync

    def spy_sync(self, fd, index, end):
        # Verify flock is actively held by testing non-blocking LOCK_EX on an independent fd.
        probe = os.open(self.path, os.O_RDWR)
        try:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                flock_held = False
                fcntl.flock(probe, fcntl.LOCK_UN)
            except BlockingIOError:
                flock_held = True
        finally:
            os.close(probe)

        observations.append(
            dict(
                flock_held=flock_held,
                append_lock_held=index.append_lock.locked(),
                has_new_key="k1" in index.records,
                index_end=index.end,
                target_end=end,
            )
        )
        return original_sync(self, fd, index, end)

    monkeypatch.setattr(CheckpointFile, "_sync", spy_sync)
    info = file.put("k1", {"v": 1})

    assert len(observations) == 1
    seen = observations[0]
    assert seen["flock_held"] is True
    assert seen["append_lock_held"] is True
    assert seen["has_new_key"] is False
    assert seen["index_end"] < seen["target_end"]

    # After put() returns, index is updated and flock is released.
    idx = _index(file.path)
    assert idx.records["k1"] == info
    assert idx.end == seen["target_end"]
    assert idx.durable_end >= seen["target_end"]
    probe = os.open(file.path, os.O_RDWR)
    try:
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(probe, fcntl.LOCK_UN)
    finally:
        os.close(probe)


def test_b007_header_fsync_failure_does_not_poison_index(tmp_path, monkeypatch):
    file = _ckpt(tmp_path)
    file.put("k0", {"v": 0})
    idx = _index(file.path)
    end_before = idx.end
    seq_before = idx.next_seq
    durable_before = idx.durable_end

    real_fsync = container._fsync
    calls = 0

    def fail_on_header_fsync(fd):
        nonlocal calls
        calls += 1
        if calls == 1:  # Format-2 performs a single fdatasync per append inside _sync()
            raise OSError("simulated header fsync failure")
        return real_fsync(fd)

    monkeypatch.setattr(container, "_fsync", fail_on_header_fsync)
    with pytest.raises(OSError, match="simulated header fsync failure"):
        file.put("k1", {"v": 1})

    assert calls == 1
    assert "k1" not in idx.records
    assert idx.end == end_before
    assert idx.next_seq == seq_before
    assert idx.durable_end == durable_before


# ---------------------------------------------------------------------------
# B-008: _torn() partial record-header crash prefixes (k=1..31 and up to
#        header_size-1) + short os.pread loop in _Window.read
# ---------------------------------------------------------------------------


def _sample_record_bytes(tmp_path: Path) -> tuple[bytes, bytes, int]:
    """Return (base_container_bytes, second_record_bytes, second_record_header_size)."""
    src = _ckpt(tmp_path, "src")
    src.put("base", {"x": np.arange(8, dtype=np.int32)})
    base_size = src.size()
    info = src.put("target_record", {"arr": np.arange(200, dtype=np.int64)})
    raw = Path(src.path).read_bytes()
    header_size = info.payload_offset - info.offset
    assert info.offset == base_size
    assert header_size > container._RECORD.size
    return raw[:base_size], raw[base_size:], header_size


@pytest.mark.parametrize("k", [*range(1, 32), 32, 73, 74, 80])
def test_b008_torn_truncated_partial_header_at_eof_recovers(tmp_path, k):
    base_bytes, rec_bytes, header_size = _sample_record_bytes(tmp_path)
    if k >= header_size:
        k = header_size - 1
    path = tmp_path / f"trunc_{k}.ckpt"
    path.write_bytes(base_bytes + rec_bytes[:k])

    file = CheckpointFile(path, kind="contig", name="src")
    forget_index(file.path)
    assert file.keys() == ("base",)
    with pytest.warns(RuntimeWarning, match="discarded an incomplete record"):
        added = file.put("after", {"k": k})
    assert added.offset == len(base_bytes)
    assert file.keys() == ("after", "base")
    assert file.get("after") == {"k": k}


def test_b008_torn_truncated_every_byte_offset_and_zero_header_refused(tmp_path, monkeypatch):
    """Format-2 recovers truncation at every byte offset 1..len(rec)-1 and rejects mid-header zeroing / payload bitflips."""
    base_bytes, rec_bytes, header_size = _sample_record_bytes(tmp_path)
    path = tmp_path / "trunc_all.ckpt"
    monkeypatch.setattr(container, "_fsync", lambda _fd: None)
    for k in range(1, len(rec_bytes)):
        path.write_bytes(base_bytes + rec_bytes[:k])
        file = CheckpointFile(path, kind="contig", name="src")
        forget_index(file.path)
        assert file.keys() == ("base",)
        with pytest.warns(RuntimeWarning, match="discarded an incomplete record"):
            added = file.put("after", {"k": k})
        assert added.offset == len(base_bytes)
        assert file.keys() == ("after", "base")

    # Format-2 never pre-zeroes a header before payload+trailer, so a zeroed header slot with durable trailer is refused.
    for k in (0, 1, 8, header_size - 1):
        corrupt_rec = rec_bytes[:k] + bytes(header_size - k) + rec_bytes[header_size:]
        path.write_bytes(base_bytes + corrupt_rec)
        file = CheckpointFile(path, kind="contig", name="src")
        forget_index(file.path)
        with pytest.raises(ValueError, match="refusing to truncate"):
            file.put("after", {"k": k})


def test_b008_real_corruption_still_refused(tmp_path):
    base_bytes, rec_bytes, _header_size = _sample_record_bytes(tmp_path)

    # 1. Random non-magic garbage shorter than _RECORD.size at EOF must still be refused.
    garbage_path = tmp_path / "garbage.ckpt"
    garbage_path.write_bytes(base_bytes + b"CORRUPT!")
    file_garbage = CheckpointFile(garbage_path, kind="contig", name="src")
    forget_index(file_garbage.path)
    with pytest.raises(ValueError, match="refusing to truncate"):
        file_garbage.put("next", 1)

    # 2. Committed record with corrupted key_length (huge) and intact EOF trailer must be refused.
    corrupt_rec = bytearray(rec_bytes)
    struct.pack_into("<H", corrupt_rec, container._RECORD.size - 2, 0xFFFF)
    corrupt_path = tmp_path / "corrupt_keylen.ckpt"
    corrupt_path.write_bytes(base_bytes + bytes(corrupt_rec))
    file_corrupt = CheckpointFile(corrupt_path, kind="contig", name="src")
    forget_index(file_corrupt.path)
    with pytest.raises(ValueError, match="refusing to truncate"):
        file_corrupt.put("next", 1)

    # 3. Committed record with corrupted key_length followed by a second committed record must be refused
    #    (never silently truncate rec1 + valid rec2).
    two_path = tmp_path / "two_src.ckpt"
    two_file = CheckpointFile(two_path, kind="contig", name="src")
    two_file.put("base", {"ok": True})
    off1 = two_path.stat().st_size
    two_file.put("rec1", {"a": 1})
    off2 = two_path.stat().st_size
    two_file.put("rec2", {"b": 2})
    raw_two = bytearray(two_path.read_bytes())
    struct.pack_into("<H", raw_two, off1 + container._RECORD.size - 2, 0xFFFF)
    assert off2 > off1
    corrupt_mid = tmp_path / "corrupt_mid.ckpt"
    corrupt_mid.write_bytes(bytes(raw_two))
    file_mid = CheckpointFile(corrupt_mid, kind="contig", name="src")
    forget_index(file_mid.path)
    with pytest.raises(ValueError, match="refusing to truncate"):
        file_mid.put("next", 1)

    # 4. Committed last record with stored_bytes corrupted by -8 or -12 (shifting header_size into
    #    little-endian zero padding of payload) must be refused and never truncated.
    for delta in (8, 12):
        bad_stored = bytearray(rec_bytes)
        orig_stored = struct.unpack_from("<Q", bad_stored, 24)[0]
        if orig_stored > delta:
            struct.pack_into("<Q", bad_stored, 24, orig_stored - delta)
            p_stored = tmp_path / f"corrupt_stored_{delta}.ckpt"
            p_stored.write_bytes(base_bytes + bytes(bad_stored))
            f_stored = CheckpointFile(p_stored, kind="contig", name="src")
            forget_index(f_stored.path)
            with pytest.raises(ValueError, match="refusing to truncate"):
                f_stored.put("next", 1)


def test_b008_window_read_loops_on_short_pread(tmp_path, monkeypatch):
    file = _ckpt(tmp_path)
    expected = {"a": np.arange(32, dtype=np.int32), "b": "hello"}
    file.put("first", expected)
    file.put("second", {"n": 42})
    forget_index(file.path)

    real_pread = os.pread
    short_calls = 0

    def short_pread(fd, count, offset):
        nonlocal short_calls
        short_calls += 1
        return real_pread(fd, min(count, 7), offset)

    monkeypatch.setattr(os, "pread", short_pread)
    assert file.keys() == ("first", "second")
    assert short_calls > 10
    np.testing.assert_array_equal(file.get("first")["a"], expected["a"])
    assert file.get("second") == {"n": 42}

    # Direct _Window edge cases: zero-length read and true EOF short read.
    with open(file.path, "rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        win = _Window(handle.fileno(), size + 20)
        assert win.read(0, 0) == b""
        assert win.read(size - 3, 10) is None  # hits true EOF after 3 bytes


# ---------------------------------------------------------------------------
# B-100: multi-node write_payload unique temp + O_CREAT|O_EXCL retry;
#        protocol.claim inode-safe unlink, re-stat retry, lagging st_size
# ---------------------------------------------------------------------------


def test_b100_write_payload_uses_exclusive_unique_tmp_and_retries_collision(tmp_path, monkeypatch):
    target = tmp_path / f"state{codec.PAYLOAD_SUFFIX}"
    nonces = iter([b"\x11" * 8, b"\x22" * 8])
    monkeypatch.setattr(os, "urandom", lambda n: next(nonces) if n == 8 else b"\x00" * n)

    # Pre-create the first colliding temp path as if another node owns it.
    host = codec._host_tag()
    colliding = tmp_path / f"{target.name}.{host}.{os.getpid()}.{codec.threading.get_ident()}.{'11' * 8}.tmp"
    colliding.write_bytes(b"owned-by-other-node")

    opened_flags: list[int] = []
    real_open = os.open

    def spy_open(path, flags, mode=0o777, *args, **kwargs):
        if str(path).endswith(".tmp"):
            opened_flags.append(flags)
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy_open)
    codec.write_payload(target, {"x": np.arange(5, dtype=np.int32)})

    assert codec.read_payload(target)["x"].tolist() == [0, 1, 2, 3, 4]
    assert len(opened_flags) == 2
    assert all((f & (os.O_CREAT | os.O_EXCL)) == (os.O_CREAT | os.O_EXCL) for f in opened_flags)
    # Other node's colliding temp file was NEVER overwritten or unlinked.
    assert colliding.read_bytes() == b"owned-by-other-node"


def test_b100_claim_does_not_unlink_replaced_live_claim_target(tmp_path):
    file = _ckpt(tmp_path)
    digest = "a" * 64
    path = Path(file.path)
    lock_path = path.with_name(f".{path.name}.{protocol.json_digest('unit')}.claim")

    with claim(file, "unit", digest) as needed:
        assert needed is True
        # Simulate the lock path being replaced by a new live claim inode held by competitor B.
        lock_path.unlink()
        competitor = lock_path.open("a+b")
        fcntl.flock(competitor.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        competitor_ino = os.fstat(competitor.fileno()).st_ino
        publish(file, "unit", digest, {"done": 1})

    try:
        # Holder A's cleanup MUST NOT unlink competitor B's live claim inode!
        assert lock_path.exists()
        assert os.stat(lock_path).st_ino == competitor_ino
    finally:
        fcntl.flock(competitor.fileno(), fcntl.LOCK_UN)
        competitor.close()


def test_b100_claim_restats_unlinked_inode_and_defeats_lagging_st_size(tmp_path, monkeypatch):
    file = _ckpt(tmp_path)
    digest = "c" * 64
    publish(file, "unit", digest, {"v": 99})
    forget_index(file.path)

    # Simulate a parallel filesystem where stat/fstat on file.path lags at st_size=0
    # while os.pread still reads the full committed data.
    real_stat = os.stat
    real_fstat = os.fstat
    target_ino = real_stat(file.path).st_ino

    class _LaggingStat:
        def __init__(self, st):
            self._st = st
            self.st_size = 0

        def __getattr__(self, name):
            return getattr(self._st, name)

    def lagging_stat(p, *args, **kwargs):
        st = real_stat(p, *args, **kwargs)
        if os.path.abspath(os.fspath(p)) == file.path:
            return _LaggingStat(st)
        return st

    def lagging_fstat(fd):
        st = real_fstat(fd)
        if st.st_ino == target_ino:
            return _LaggingStat(st)
        return st

    monkeypatch.setattr(os, "stat", lagging_stat)
    monkeypatch.setattr(os, "fstat", lagging_fstat)

    # Without _refresh_reads(), blocking claim would see st_size=0 and yield needed=True!
    with claim(file, "unit", digest, blocking=True) as needed:
        assert needed is False


def test_b100_claim_retries_when_lock_inode_unlinked_during_acquire(tmp_path, monkeypatch):
    file = _ckpt(tmp_path)
    digest = "d" * 64
    path = Path(file.path)
    lock_path = path.with_name(f".{path.name}.{protocol.json_digest('unit')}.claim")

    real_flock = fcntl.flock
    injected = False

    def race_flock(fd, op):
        nonlocal injected
        real_flock(fd, op)
        if not injected and (op & fcntl.LOCK_EX):
            injected = True
            # Winner unlinks the old lock inode right as waiter wakes up, and record is not yet published.
            lock_path.unlink(missing_ok=True)

    monkeypatch.setattr(fcntl, "flock", race_flock)
    with claim(file, "unit", digest, blocking=True) as needed:
        assert needed is True
        # Non-blocking competitor must see ClaimBusy on the live re-acquired inode.
        with pytest.raises(ClaimBusy):
            with claim(file, "unit", digest, blocking=False):
                pass
        publish(file, "unit", digest, {"ok": True})

    assert injected is True
    assert not lock_path.exists()


# ---------------------------------------------------------------------------
# B-101: status_index.load_index validates before populating _INDEXES and
#        never poisons append or scientific resume
# ---------------------------------------------------------------------------


def test_b101_load_index_validates_header_before_mutating_indexes(tmp_path):
    file = _ckpt(tmp_path, "c1")
    publish(file, "p", "a" * 64, {"v": 1})
    status_index.save_index(file)
    forget_index(file.path)

    wrong = CheckpointFile(file.path, kind="contig", name="wrong_name")
    with pytest.raises(ValueError, match="holds checkpoint"):
        status_index.load_index(wrong)

    # Process-global index MUST remain unmutated after header mismatch!
    idx = _index(file.path)
    assert idx.header is None
    assert idx.end == 0
    assert idx.records == {}


def test_b101_tampered_status_index_rejected_and_never_poisons_resume_or_append(tmp_path):
    file = _ckpt(tmp_path, "c1")
    id_a = "a" * 64
    id_b = "b" * 64
    publish(file, "rec_a", id_a, {"val": 10})
    publish(file, "rec_b", id_b, {"val": 20})
    status_index.save_index(file)
    snap = status_index.snapshot_path(file)
    good_doc = json.loads(snap.read_text())

    # 1. Tampered `end` (mid-record) is rejected without populating _INDEXES.
    bad_end = dict(good_doc, end=good_doc["end"] - 5)
    snap.write_text(json.dumps(bad_end))
    forget_index(file.path)
    status_index.load_index(file)
    assert _index(file.path).header is None

    # 2. Tampered `next_seq` is rejected without populating _INDEXES.
    bad_seq = dict(good_doc, next_seq=good_doc["next_seq"] + 10)
    snap.write_text(json.dumps(bad_seq))
    forget_index(file.path)
    status_index.load_index(file)
    assert _index(file.path).header is None

    # 3. Even if an earlier record inside .index.json is poisoned while the boundary record at `end`
    #    still matches, load_index marks index.verified=False so resume AND append discard it and rescan.
    poisoned_records = [row for row in good_doc["records"] if row[0] == "rec_b"]
    # Inject a bogus ghost key pointing at rec_b's bytes with seq=1.
    fake_row = list(poisoned_records[0])
    fake_row[0] = "ghost_key"
    fake_row[1] = 1
    poisoned_doc = dict(good_doc, records=[fake_row, poisoned_records[0]])
    snap.write_text(json.dumps(poisoned_doc))
    forget_index(file.path)

    status_index.load_index(file)
    assert _index(file.path).verified is False

    # Scientific resume discards unverified snapshot and finds real rec_a (not ghost_key).
    assert resume(file, "ghost_key", id_b) is None
    assert _index(file.path).verified is True
    loaded_a = resume(file, "rec_a", id_a)
    assert loaded_a is not None and loaded_a.payload == {"val": 10}

    # Re-prime poisoned snapshot, then verify append (_append_lock) also discards it and scans cleanly.
    forget_index(file.path)
    status_index.load_index(file)
    assert _index(file.path).verified is False
    info_c = file.put("rec_c", {"val": 30})
    assert _index(file.path).verified is True
    assert info_c.seq == 3
    assert file.keys() == ("rec_a", "rec_b", "rec_c")


# ---------------------------------------------------------------------------
# B-104 & B-105: detach=False on full-select decode (64B padding) and
#                eliminate redundant unpickles / duplicate file opens
# ---------------------------------------------------------------------------


def test_b105_full_select_does_not_force_detach_due_to_alignment_padding(tmp_path, monkeypatch):
    file = _ckpt(tmp_path)
    # Three small arrays with byte sizes 20, 28, 12 (not divisible by 64).
    # Unpadded sum = 60 B, 64-byte padded group total = 64 + 64 + 12 = 140 B.
    a = np.arange(5, dtype=np.int32)
    b = np.arange(7, dtype=np.int32)
    c = np.arange(3, dtype=np.int32)
    file.put("packed", {"a": a, "b": b, "c": c, "tag": "ok"})

    alloc_sizes: list[int] = []
    real_aligned = codec._aligned_buffer

    def spy_aligned(nbytes):
        alloc_sizes.append(nbytes)
        return real_aligned(nbytes)

    monkeypatch.setattr(codec, "_aligned_buffer", spy_aligned)

    # Full selection of every buffer in the packed group: detach MUST be False (1 allocation for backing only).
    full = file.get("packed", items=("a", "b", "c", "tag"))
    assert len(alloc_sizes) == 1
    np.testing.assert_array_equal(full["a"], a)
    np.testing.assert_array_equal(full["b"], b)
    np.testing.assert_array_equal(full["c"], c)
    assert full["tag"] == "ok"

    # Partial selection of 1 of 3 buffers: detach MUST be True (1 for backing + 1 detached copy).
    alloc_sizes.clear()
    partial = file.get("packed", items=("a",))
    assert len(alloc_sizes) == 2
    assert alloc_sizes[1] == a.nbytes
    np.testing.assert_array_equal(partial["a"], a)


def test_b104_single_unpickle_and_single_open_across_protocol_and_status(tmp_path, monkeypatch):
    file = _ckpt(tmp_path)
    digest = "e" * 64
    counts = np.arange(48, dtype=np.int32).reshape(6, 8)
    publish(file, "obs", digest, {"schema": 1, "label": "c1", "counts": counts})
    publish_output(file, "sel", digest, {"chosen": [1, 2, 3]})
    mark_complete(file, "s1", {"obs": digest})
    mark_complete(file, "s2", {"obs": digest})
    mark_complete(file, "s3", {"obs": digest})
    # Ensure index is warm so we count record-read opens only.
    _ = file._records()

    unpickles = 0
    opens = 0
    real_unpickle = codec._unpickle
    real_open = builtins.open

    def spy_unpickle(metadata, buffers):
        nonlocal unpickles
        unpickles += 1
        return real_unpickle(metadata, buffers)

    def spy_open(path, *args, **kwargs):
        nonlocal opens
        if isinstance(path, (str, os.PathLike)) and os.path.abspath(os.fspath(path)) == file.path:
            opens += 1
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(codec, "_unpickle", spy_unpickle)
    monkeypatch.setattr(builtins, "open", spy_open)

    # 1. is_complete (non-array items): 1 open, 1 unpickle (not 2!).
    unpickles = opens = 0
    assert is_complete(file, {"obs": digest}) is True
    assert opens == 1 and unpickles == 1

    # 2. publication_metadata: 1 open, 1 unpickle (was 2 opens, 2 unpickles).
    unpickles = opens = 0
    meta = publication_metadata(file, "obs", ("schema", "label"))
    assert meta is not None and meta.recorded_derivation == digest and meta.fields == {"schema": 1, "label": "c1"}
    assert opens == 1 and unpickles == 1

    # 3. open_windows: 1 open, 1 unpickle (was 2 opens, 3 unpickles), plus mismatch refused before decoding.
    unpickles = opens = 0
    with open_windows(file, "obs", digest, ("counts",)) as windows:
        assert windows is not None
        got = windows["counts"].gather(slice(0, 6), np.arange(8, dtype=np.int64))
        np.testing.assert_array_equal(got, counts)
    assert opens == 1 and unpickles == 1

    unpickles = opens = 0
    with pytest.raises(CheckpointMismatch):
        with open_windows(file, "obs", "f" * 64, ("counts",)):
            pass
    assert opens == 1 and unpickles == 1

    # 4. read_output: 1 open, 1 unpickle (was 2 opens, 4 unpickles).
    unpickles = opens = 0
    out_rec = read_output(file, "sel", identity=lambda p: digest if p == {"chosen": [1, 2, 3]} else "bad")
    assert out_rec is not None and out_rec.payload == {"chosen": [1, 2, 3]}
    assert opens == 1 and unpickles == 1

    # 5. completed_stages across 3 certificates: 1 open total, 3 unpickles (was 3 opens, 6 unpickles).
    unpickles = opens = 0
    done = status_index.completed_stages(file)
    assert done == ["complete/s1", "complete/s2", "complete/s3"]
    assert opens == 1 and unpickles == 3


# ---------------------------------------------------------------------------
# B-102: observation_counts() on PairArray(..., kind="counts")
# ---------------------------------------------------------------------------


def test_b102_observation_counts_on_counts_pair_array_matches_observed_both_axes():
    # 3 samples x 5 sites: mix of missing (0,0), hom-REF (5,0), hom-ALT (0,3), and het (4,2).
    # Sample 0 and 1 are coded (width=1), sample 2 is dense fallback (width=0).
    counts = np.array(
        [
            [[0, 0], [5, 0], [0, 3], [4, 2], [1, 1]],  # observed: [F, T, T, T, T] -> 4 sites (2 hets)
            [[2, 3], [0, 0], [0, 0], [6, 0], [0, 2]],  # observed: [T, F, F, T, T] -> 3 sites (1 het)
            [[0, 1], [3, 4], [0, 0], [2, 2], [0, 0]],  # observed: [T, T, F, T, F] -> 3 sites (2 hets)
        ],
        dtype=np.int32,
    )
    # Build dictionary for coded samples 0 and 1.
    pairs_list = []
    offsets = [0]
    codes8 = np.zeros((2, 5), dtype=np.uint8)
    for s in range(2):
        uniq, inv = np.unique(counts[s], axis=0, return_inverse=True)
        pairs_list.append(uniq.astype(np.int32))
        offsets.append(offsets[-1] + len(uniq))
        codes8[s] = inv.astype(np.uint8)
    offsets.append(offsets[-1])  # sample 2 is dense fallback
    pairs = np.vstack(pairs_list)
    values = np.full((len(pairs), 3), 1.0 / 3.0, dtype=np.float64)
    dense = np.full((1, 5, 3), 1.0 / 3.0, dtype=np.float64)

    coded = CodedLikelihoods(
        sites=5,
        widths=np.array([1, 1, 0], dtype=np.uint8),
        rows=np.array([0, 1, 0], dtype=np.int64),
        offsets=np.array(offsets, dtype=np.int64),
        pairs=pairs,
        values=values,
        codes8=codes8,
        codes16=np.zeros((0, 5), dtype=np.uint16),
        codes32=np.zeros((0, 5), dtype=np.uint32),
        dense=dense,
    )
    counts_view, obs_view = pair_views(coded, counts)

    expected_axis1 = np.array([4, 3, 3], dtype=np.int64)
    expected_axis0 = np.array([2, 2, 1, 3, 2], dtype=np.int64)

    np.testing.assert_array_equal(observation_counts(obs_view, axis=1), expected_axis1)
    np.testing.assert_array_equal(observation_counts(counts_view, axis=1), expected_axis1)
    np.testing.assert_array_equal(observation_counts(counts_view, axis=1, rows=(1, 3)), expected_axis1[1:3])

    np.testing.assert_array_equal(observation_counts(obs_view, axis=0), expected_axis0)
    np.testing.assert_array_equal(observation_counts(counts_view, axis=0), expected_axis0)

    # Site-sliced views and dense 3D ndarray also agree on both axes.
    sliced_counts = slice_observed(counts_view, 1, 4)
    sliced_obs = slice_observed(obs_view, 1, 4)
    np.testing.assert_array_equal(observation_counts(sliced_counts, axis=1), observation_counts(sliced_obs, axis=1))
    np.testing.assert_array_equal(observation_counts(sliced_counts, axis=0), observation_counts(sliced_obs, axis=0))
    np.testing.assert_array_equal(observation_counts(counts, axis=1), expected_axis1)
    np.testing.assert_array_equal(observation_counts(counts, axis=0), expected_axis0)


# ---------------------------------------------------------------------------
# B-103: PreparedChromosome schema=9 & FounderRefit schema=7 round-trips
# ---------------------------------------------------------------------------


def test_b103_prepared_chromosome_and_founder_refit_schema_sync():
    from haplotype_reconstruction.stages.pedigree.prepare import PreparedAdapter
    from haplotype_reconstruction.stages.refit import records as refit_records

    # PreparedChromosome schema synchronized to 10 (lean 4.43 schema).
    assert PreparedChromosome.schema == 10 == PreparedAdapter.schema
    chrom = PreparedChromosome(
        contig="chr1",
        component_count=0,
        components=(),
        omitted_reason="no_observed_nonuniform_component_evidence",
        configured_morgans=1.25,
    )
    assert chrom.schema == 10
    raw_chrom = to_payload(chrom)
    assert raw_chrom["schema"] == 10
    assert from_payload(PreparedChromosome, raw_chrom) == chrom
    with pytest.raises(InputError, match="schema 8"):
        from_payload(PreparedChromosome, {**raw_chrom, "schema": 8})

    adapter_p = PreparedAdapter()
    assert adapter_p.decode(adapter_p.encode(chrom)) == chrom

    # FounderRefit schema synchronized to 7.
    assert FounderRefit.schema == 7 == refit_records.SCHEMA
    comp = ComponentRefit(
        released=np.array([[0, 1], [1, 0]], dtype=np.int8),
        inference=np.array([[0, 1], [1, 0]], dtype=np.int8),
        changed_rows=np.array([], dtype=np.int64),
        changed_sites=np.array([], dtype=np.int64),
        gain_nats=np.array([], dtype=np.float64),
        filled=np.array([], dtype=np.bool_),
    )
    rf = FounderRefit(contig="chr1", sample_ids=("s0", "s1"), components=(comp,), excluded_samples=())
    assert rf.schema == 7
    raw_rf = to_payload(rf)
    assert raw_rf["schema"] == 7
    restored_rf = from_payload(FounderRefit, raw_rf)
    assert restored_rf.schema == 7 and restored_rf.contig == "chr1"
    with pytest.raises(InputError, match="schema 2"):
        from_payload(FounderRefit, {**raw_rf, "schema": 2})

    adapter_r = refit_records.Adapter()
    encoded_r = adapter_r.encode(rf)
    assert encoded_r["schema"] == 7 and encoded_r["refit"]["schema"] == 7
    decoded_r = adapter_r.decode(encoded_r)
    assert decoded_r.schema == 7


# ---------------------------------------------------------------------------
# B-246: bare tuple annotations in payload.py + FitSummary.work_counters default
# ---------------------------------------------------------------------------


def test_b246_bare_tuple_annotations_and_fit_summary_work_counters_roundtrip():
    accepted = FitAcceptanceTotals(
        fine=0, coarse=0, exchange=0, bridge=0, escape=0, long=0,
        fine_gain=0.0, coarse_gain=0.0, exchange_gain=0.0, bridge_gain=0.0, escape_gain=0.0, long_gain=0.0,
        long_offers=0, escape_offers=0, escape_windows=0, escape_beam_cut=0, escape_beam_binding=0,
        long_windows=0, long_beam_cut=0, long_beam_binding=0, long_candidates=0,
        evaluated=0, false_positive=0, guard_rejected=0, guard_shared_tests=0, guard_relaxed=0,
        guard_shared_switches=0.0, guard_traced_blocks=0, changed_blocks=0, content_rounds=0,
        round_cap=0, stale_evaluated=0, exchange_cap=0, lex_items=0, lex_abort=0,
    )
    summary = FitSummary(
        label="k4", founders=4, F0=-10.0, F=-9.0, converged=True, sweeps=2, first="fwd",
        F_fwd=-9.0, F_rev=-9.0, max_frontier=8, frontier_fallbacks=0, accepted=accepted, max_deviation=0.0,
    )
    assert isinstance(summary.work_counters, FitWorkCounters)
    assert summary.work_counters.windows == 0
    assert from_payload(FitSummary, to_payload(summary)) == summary

    # CountDecisionRecord / CountPass / ComponentRefinement contain bare `tuple` and `tuple | None` fields.
    decision = CountDecisionRecord(
        kind="add", round="r1", founders=4, skipped_by_bound=False, accept_larger=True, ambiguous=False,
        candidate_F=(1.0, 2.0), shadow_alternatives=("alt1",), alternatives=(("k4", -9.0),),
    )
    restored_decision = from_payload(CountDecisionRecord, to_payload(decision))
    assert restored_decision.candidate_F == (1.0, 2.0)
    assert restored_decision.shadow_alternatives == ("alt1",)
    assert isinstance(restored_decision.alternatives, tuple)

    cpass = CountPass(
        rows=np.zeros((2, 3), dtype=np.int64),
        scores=np.zeros(4, dtype=np.float64),
        F=-5.0, founders_before=2, fits=(summary,), decisions=(decision,),
        final_fit="k4", weak_junctions=(), ambiguous=False, best_f_replacement=None,
        live_alternatives=("a",), count_continuations=("c",),
    )
    restored_pass = from_payload(CountPass, to_payload(cpass))
    assert restored_pass.live_alternatives == ("a",)
    assert restored_pass.count_continuations == ("c",)
    assert restored_pass.fits == (summary,)

    ref = ComponentRefinement(
        component=0, start=0, stop=3, changed=True, reason="improved", founders_before=2, founders=4,
        decisions=(decision,), fits=(summary,), alternatives=("x",), count_continuations=("y",),
    )
    restored_ref = from_payload(ComponentRefinement, to_payload(ref))
    assert restored_ref.alternatives == ("x",)
    assert restored_ref.count_continuations == ("y",)

    @dataclass(frozen=True)
    class _BareContainers:
        t: tuple = record_field("state", dtype="tuple")
        l: list = record_field("state", dtype="list")

    sample = _BareContainers(t=(1, "two"), l=[3, "four"])
    assert from_payload(_BareContainers, to_payload(sample)) == sample


# ---------------------------------------------------------------------------
# B-247: SummaryMapping dataclass preservation in freeze_record_arrays & _readonly
# ---------------------------------------------------------------------------


def test_b247_summary_mapping_preserved_by_freeze_and_readonly():
    @dataclass(frozen=True)
    class _OptionalSummary(SummaryMapping):
        status: str = record_field("report", dtype="str")
        details: list[dict[str, str]] | None = record_field("report", dtype="list[dict[str, str]] | None", default=None)

    @dataclass(frozen=True)
    class _ArraySummary(SummaryMapping):
        values: np.ndarray = record_field("state", axes=("A",), dtype="float64")
        count: int = record_field("state", dtype="int")

    @dataclass(frozen=True)
    class _Wrapper:
        optional: _OptionalSummary = record_field("state", dtype="_OptionalSummary")
        eligibility: EligibilityRecord = record_field("state", dtype="EligibilityRecord")
        arr_summary: _ArraySummary = record_field("state", dtype="_ArraySummary")
        nested: dict[str, _OptionalSummary] = record_field("state", dtype="dict")

        def __post_init__(self) -> None:
            freeze_record_arrays(self)

    opt = _OptionalSummary(status="ok", details=None)
    elig = EligibilityRecord(
        policy="every_sequenced_sample", sample_count=4, eligible_child_count=2, candidate_parent_sample_count=4,
        minimum_parent_candidates_per_target=3, maximum_parent_candidates_per_target=3,
        minimum_parent_pairs_per_target=3, maximum_parent_pairs_per_target=3,
        individual_parentage_ground_truth=False, sample_metadata=False, parent_slot_basis="unordered",
    )
    raw_values = np.array([1.0, 2.0], dtype=np.float64)
    arr_sum = _ArraySummary(values=raw_values, count=5)

    # SummaryMapping.__post_init__ freezes arrays without mutating caller's buffer.
    assert raw_values.flags.writeable is True
    assert arr_sum.values.flags.writeable is False

    wrapped = _Wrapper(optional=opt, eligibility=elig, arr_summary=arr_sum, nested={"e": opt})
    assert isinstance(wrapped.optional, _OptionalSummary)
    assert wrapped.optional.details is None
    assert "details" not in wrapped.optional  # SummaryMapping omits None from Mapping view
    assert isinstance(wrapped.eligibility, EligibilityRecord)
    assert isinstance(wrapped.arr_summary, _ArraySummary)
    assert wrapped.arr_summary.values.flags.writeable is False
    assert isinstance(wrapped.nested["e"], _OptionalSummary)
    assert wrapped.nested["e"].details is None

    # payload._readonly preserves SummaryMapping types & None fields too.
    ro_opt = _readonly(opt)
    assert isinstance(ro_opt, _OptionalSummary) and ro_opt.details is None
    ro_arr = _readonly(arr_sum)
    assert isinstance(ro_arr, _ArraySummary) and ro_arr.values.flags.writeable is False
    assert from_payload(_OptionalSummary, to_payload(wrapped.optional)) == opt
    assert from_payload(EligibilityRecord, to_payload(wrapped.eligibility)) == elig


# ---------------------------------------------------------------------------
# B-294: ComponentPainting.published_view() None guards
# ---------------------------------------------------------------------------


def _minimal_component_painting(
    *,
    published_status: np.ndarray | None,
    published_member_ids: np.ndarray | None,
    paths: np.ndarray | None,
) -> ComponentPainting:
    n, b, c = 2, 2, 2
    states = PaintingStates(
        site_indices=np.array([0, 1], dtype=np.int64),
        positions=np.array([100, 200], dtype=np.int64),
        named_alleles=np.array([[0, 1], [1, 0]], dtype=np.int8),
        classes=((0,), (1,)),
        background_frequency=np.array([0.5, 0.5], dtype=np.float64),
    )
    bins = PaintingBins(
        starts=np.array([0, 1], dtype=np.int64),
        stops=np.array([1, 2], dtype=np.int64),
        centers=np.array([100.0, 200.0], dtype=np.float64),
        edges=np.array([100, 150, 201], dtype=np.int64),
        window_index=np.array([0, 0], dtype=np.int64),
    )
    transitions = PaintingTransitions(
        n_states=c + 1,
        reset=np.array([0.01], dtype=np.float64),
        destination=np.array([0.45, 0.45, 0.1], dtype=np.float64),
    )
    return ComponentPainting(
        states=states,
        bins=bins,
        transitions=transitions,
        local_keys=np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32),
        eligible=np.ones(n, dtype=np.bool_),
        labels=np.zeros((n, 2, b), dtype=np.int32),
        classes=np.zeros((n, 2, b), dtype=np.int32),
        status=np.full((n, 2, b), int(TrackStatus.SINGLETON_NAMED), dtype=np.uint8),
        direct=np.ones((n, 2, b), dtype=np.bool_),
        member_ids=np.zeros((n, 2, b), dtype=np.int32),
        member_sets=((), (0,), (0, 1)),
        switch_counts=np.zeros(n, dtype=np.int64),
        published_status=published_status,
        published_member_ids=published_member_ids,
        paths=paths,
    )


def test_b294_published_view_guards_missing_member_ids_and_paths():
    n, b = 2, 2
    pub_status_stage1 = np.full((n, 2, b), int(TrackStatus.SINGLETON_NAMED), dtype=np.uint8)
    pub_status_local = pub_status_stage1.copy()
    pub_status_local[0, 0, 1] = int(TrackStatus.LOCAL_ALLELE_EQUIVALENCE)
    pub_ids = np.zeros((n, 2, b), dtype=np.int32)

    # 1. Missing published_member_ids when published_status is set raises InvariantError (no 0-D object array).
    comp_no_ids = _minimal_component_painting(
        published_status=pub_status_stage1, published_member_ids=None, paths=np.zeros((n, 2, b), dtype=np.int8)
    )
    with pytest.raises(InvariantError, match="published_member_ids"):
        comp_no_ids.published_view()

    # 2. LOCAL_ALLELE_EQUIVALENCE track with paths=None raises InvariantError cleanly.
    comp_no_paths_local = _minimal_component_painting(
        published_status=pub_status_local, published_member_ids=pub_ids, paths=None
    )
    with pytest.raises(InvariantError, match="paths"):
        comp_no_paths_local.published_view()

    # 3. Stage-1 only published_status with paths=None and valid published_member_ids succeeds cleanly.
    comp_no_paths_stage1 = _minimal_component_painting(
        published_status=pub_status_stage1, published_member_ids=pub_ids, paths=None
    )
    view = comp_no_paths_stage1.published_view()
    assert view.published_status is None and view.published_member_ids is None
    np.testing.assert_array_equal(view.member_ids, pub_ids)
