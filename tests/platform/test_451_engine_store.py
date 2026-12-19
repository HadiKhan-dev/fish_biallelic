"""Regression tests for v4.51.0 BugHunt-07 fixes (BH07-01 through BH07-08)."""

from __future__ import annotations

import gc
import json
import os
import signal
import threading
import time
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.engine import memory, records as run_records, runtime, scheduler, workers
from haplotype_reconstruction.engine.graph import ResourceRequest, Task, TaskKey
from haplotype_reconstruction.store.container import CheckpointFile, RecordInfo, _index
from haplotype_reconstruction.store.copying import copy_records


# ---------------------------------------------------------------------------
# BH07-01: Watchdog abrupt-failure recording & RunRecorder._abrupt
# ---------------------------------------------------------------------------


def test_bh07_01_abrupt_flag_blocks_publish_and_finish_and_records_without_active(tmp_path, monkeypatch):
    rec = run_records.RunRecorder(tmp_path, "run", tmp_path / "run.log")
    # Simulate _ACTIVE already cleared by coordinator unwind before abrupt write.
    monkeypatch.setattr(run_records, "_ACTIVE", None)

    run_records.record_abrupt_failure("memory stall test", record=rec)
    assert rec._abrupt is True
    assert rec._finished is True
    doc = json.loads(rec.path.read_text())
    assert doc["state"] == "failed"
    assert doc["error"] == "memory stall test"

    # Subsequent forced publish() and finish() must never overwrite the abrupt failure record.
    rec.data["state"] = "running"
    rec.publish(force=True)
    rec.finish(RuntimeError("BrokenProcessPool: -15"))
    doc_after = json.loads(rec.path.read_text())
    assert doc_after["state"] == "failed"
    assert doc_after["error"] == "memory stall test"


def test_bh07_01_in_flight_publish_aborts_before_replace_when_abrupt_set(tmp_path, monkeypatch):
    rec = run_records.RunRecorder(tmp_path, "run", tmp_path / "run.log")
    # Trigger _abrupt mid-publish (while inside memory.memory_statistics, before staged replace).
    def flip_abrupt():
        rec._abrupt = True
        return {}

    monkeypatch.setattr(memory, "memory_statistics", flip_abrupt)
    rec.data["state"] = "should_not_appear"
    rec._dirty = True
    rec.publish(force=True)
    doc = json.loads(rec.path.read_text())
    assert doc["state"] == "running"


def test_bh07_01_watchdog_fail_persists_before_signals_and_tolerates_oserror(tmp_path, monkeypatch):
    rec = run_records.RunRecorder(tmp_path, "run", tmp_path / "run.log")
    monkeypatch.setattr(run_records, "_ACTIVE", rec)

    events: list[tuple[str, object]] = []
    real_abrupt = run_records.record_abrupt_failure

    def spy_abrupt(message: str, *, record=None):
        events.append(("abrupt", record is rec))
        real_abrupt(message, record=record)

    def fake_kill(pid: int, signum: int):
        events.append(("kill", pid, signum))
        if pid == 999901:
            raise PermissionError("simulated EPERM")

    monkeypatch.setattr(run_records, "record_abrupt_failure", spy_abrupt)
    monkeypatch.setattr(memory, "process_alive", lambda pid, started: True)
    monkeypatch.setattr(os, "kill", fake_kill)
    monkeypatch.setattr(time, "sleep", lambda _s: events.append(("sleep", _s)))
    monkeypatch.setattr(os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))

    class _FakeGovernor:
        _ledger = SimpleNamespace(
            path=tmp_path / "ledger.shm",
            h=np.zeros(len(memory._FIELDS), dtype=np.int64),
            l={"name": []},
            t_id=np.zeros(0, dtype=np.int64),
            w_id=np.zeros(0, dtype=np.int64),
            map=None,
            _layout=(0, 0, 0, 0, 0),
        )

    monkeypatch.setattr(threading.Thread, "start", lambda self: None)
    wd = memory.LedgerWatchdog(_FakeGovernor(), diagnostic_directory=tmp_path)
    procs = {
        (os.getpid(), 1): {"pid": os.getpid(), "started": 1, "rss": 0, "cpu_seconds": 0.0},
        (999901, 2): {"pid": 999901, "started": 2, "rss": 0, "cpu_seconds": 0.0},
        (999902, 3): {"pid": 999902, "started": 3, "rss": 0, "cpu_seconds": 0.0},
    }
    with pytest.raises(SystemExit) as exc:
        wd._fail(1920.0, 0.0, [], procs)
    assert exc.value.code == 1
    assert events[0] == ("abrupt", True)
    # Both targets receive SIGTERM and SIGKILL even though pid 999901 raises PermissionError.
    killed_999902 = [e for e in events if e[0] == "kill" and e[1] == 999902]
    assert [e[2] for e in killed_999902] == [signal.SIGTERM, signal.SIGKILL]
    doc = json.loads(rec.path.read_text())
    assert doc["state"] == "failed" and "32.00 minutes" in doc["error"]


# ---------------------------------------------------------------------------
# BH07-02: cgroupns=private CPU quota detection
# ---------------------------------------------------------------------------


def test_bh07_02_automatic_cpus_cgroupns_private_v2_and_v1(tmp_path, monkeypatch):
    pid = str(os.getpid())
    # Cgroup v2: host subtree mnt_root = /system.slice/docker-123.scope, mountpoint = cg_root,
    # /proc/self/cgroup virtualized to 0::/sub.
    cg_v2 = tmp_path / "cg2"
    (cg_v2 / "sub").mkdir(parents=True)
    (cg_v2 / "cpu.max").write_text("400000 100000\n")  # 4 CPUs at namespace root
    (cg_v2 / "sub" / "cpu.max").write_text("max 100000\n")
    (cg_v2 / "sub" / "cgroup.procs").write_text(f"12345\n{pid}\n")

    unrelated_v2 = tmp_path / "other_cg2"
    (unrelated_v2 / "sub").mkdir(parents=True)
    (unrelated_v2 / "sub" / "cpu.max").write_text("100000 100000\n")  # 1 CPU, NOT our pid
    (unrelated_v2 / "sub" / "cgroup.procs").write_text("999999\n")

    real_read_text = Path.read_text

    def fake_read_text(self: Path, *args, **kwargs):
        if str(self) == "/proc/self/cgroup":
            return "0::/sub\n"
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(runtime, "affinity_cpus", lambda: 64)
    monkeypatch.setattr(Path, "read_text", fake_read_text)
    monkeypatch.setattr(
        runtime,
        "_cpu_mounts",
        lambda legacy: (
            []
            if legacy
            else [
                (PurePosixPath("/system.slice/other.scope"), unrelated_v2),
                (PurePosixPath("/system.slice/docker-123.scope"), cg_v2),
            ]
        ),
    )
    assert runtime.automatic_cpus() == 4

    # Cgroup v1: /proc/self/cgroup has 5:cpu,cpuacct:/, mountinfo has host subtree mnt_root.
    cg_v1 = tmp_path / "cg1"
    cg_v1.mkdir()
    (cg_v1 / "cpu.cfs_quota_us").write_text("300000\n")  # 3 CPUs
    (cg_v1 / "cpu.cfs_period_us").write_text("100000\n")
    (cg_v1 / "cgroup.procs").write_text(f"{pid}\n")

    def fake_read_text_v1(self: Path, *args, **kwargs):
        if str(self) == "/proc/self/cgroup":
            return "5:cpu,cpuacct:/\n"
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text_v1)
    monkeypatch.setattr(
        runtime,
        "_cpu_mounts",
        lambda legacy: [(PurePosixPath("/kubepods.slice/pod1"), cg_v1)] if legacy else [],
    )
    assert runtime.automatic_cpus() == 3


# ---------------------------------------------------------------------------
# BH07-03: Group-commit liveness lock, file_identity, unlink before .done.tmp
# ---------------------------------------------------------------------------


def test_bh07_03_gc_discards_dead_and_mismatched_requests_and_unlinks_before_done(tmp_path, monkeypatch):
    ckpt = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    ckpt.put("k_live", {"v": 1})
    idx = _index(ckpt.path)
    with idx.lock:
        current_fid = idx.header["identity"]

    gc_dir, prefix = ckpt._gc_prefix()
    os.makedirs(gc_dir, exist_ok=True)

    # 1. Dead requester: stage request and immediately close its LOCK_SH fd (simulating SIGKILL).
    dead_stage = os.path.join(gc_dir, f"{prefix}0001.dead.stage.tmp")
    dead_req = os.path.join(gc_dir, f"{prefix}0001.dead.req.tmp")
    with ckpt.encode({"v": "stale_dead"}) as enc:
        fd_dead = ckpt._write_gc_request(dead_stage, dead_req, (("k_live", "k_live", None, enc),), False, current_fid)
    os.close(fd_dead)  # release LOCK_SH -> dead

    # 2. Live requester with mismatched file_identity (container recreated).
    wrong_stage = os.path.join(gc_dir, f"{prefix}0002.wrong.stage.tmp")
    wrong_req = os.path.join(gc_dir, f"{prefix}0002.wrong.req.tmp")
    with ckpt.encode({"v": "wrong_fid"}) as enc:
        fd_wrong = ckpt._write_gc_request(
            wrong_stage, wrong_req, (("k_wrong", "k_wrong", None, enc),), False, "0" * 32
        )

    # 3. Valid live requester holding LOCK_SH with matching file_identity.
    live_stage = os.path.join(gc_dir, f"{prefix}0003.live.stage.tmp")
    live_req = os.path.join(gc_dir, f"{prefix}0003.live.req.tmp")
    live_done = os.path.join(gc_dir, f"{prefix}0003.live.done.tmp")
    with ckpt.encode({"v": "from_peer"}) as enc:
        fd_live = ckpt._write_gc_request(
            live_stage, live_req, (("k_peer", "k_peer", None, enc),), False, current_fid
        )

    req_existed_at_done: list[bool] = []
    real_write_done = CheckpointFile._write_gc_done

    def spy_write_done(reply_path: str, done_path: str, status: str, payload):
        req_path = done_path[: -len(".done.tmp")] + ".req.tmp"
        req_existed_at_done.append(os.path.exists(req_path))
        return real_write_done(reply_path, done_path, status, payload)

    monkeypatch.setattr(CheckpointFile, "_write_gc_done", staticmethod(spy_write_done))
    try:
        ckpt._touch_gc_pending()
        ckpt.put("k_leader", {"v": "leader"})
    finally:
        os.close(fd_wrong)
        os.close(fd_live)

    # Dead and mismatched requests were discarded and never committed.
    assert ckpt.get("k_live") == {"v": 1}
    assert not ckpt.has("k_wrong")
    assert not os.path.exists(dead_req)
    assert not os.path.exists(wrong_req)
    # Valid live peer was committed, and its .req.tmp was unlinked BEFORE .done.tmp was written.
    assert ckpt.get("k_peer") == {"v": "from_peer"}
    assert os.path.exists(live_done)
    assert req_existed_at_done == [False]
    os.unlink(live_done)


# ---------------------------------------------------------------------------
# BH07-04: _release_all_shared & _announce_shared BrokenPipeError resilience
# ---------------------------------------------------------------------------


def test_bh07_04_release_all_shared_survives_broken_pipe_and_backing_error(monkeypatch):
    released: list[str] = []

    class _DeadChannel:
        def send(self, _msg):
            raise BrokenPipeError("coordinator gone")

    class _FakeBacking:
        def __init__(self, name: str, *, fail: bool = False):
            self.name = name
            self.fail = fail

        def release(self):
            released.append(self.name)
            if self.fail:
                raise RuntimeError("backing error")
            workers._announce_shared("shared-", (self.name,))

    monkeypatch.setattr(workers, "_OWNER_CHANNEL", _DeadChannel())
    monkeypatch.setattr(
        workers,
        "_SHARED_OWNED",
        {
            ("a", "1"): [_FakeBacking("seg1"), _FakeBacking("seg2", fail=True), _FakeBacking("seg3")],
            ("b", "2"): [_FakeBacking("seg4")],
        },
    )
    workers._release_all_shared()
    assert set(released) == {"seg1", "seg2", "seg3", "seg4"}
    assert workers._SHARED_OWNED == {}
    assert workers._OWNER_CHANNEL is None


# ---------------------------------------------------------------------------
# BH07-05: store/copying.py str _written + unlink partial on failure
# ---------------------------------------------------------------------------


def test_bh07_05_copy_records_accepts_str_written_and_cleans_partial_on_error(tmp_path):
    src = CheckpointFile(tmp_path / "src.ckpt", kind="contig", name="c1")
    info = src.put("a", {"x": np.arange(8, dtype=np.int64)})
    # Construct a RecordInfo whose _written is an ISO-8601 string (as returned by status_index / group commit).
    str_info = RecordInfo(
        key=info.key,
        seq=info.seq,
        offset=info.offset,
        stored_bytes=info.stored_bytes,
        decoded_bytes=info.decoded_bytes,
        written_utc=info.written_utc,
        identity=info.identity,
        payload_offset=info.payload_offset,
        metadata_offset=info.metadata_offset,
        n_buffers=info.n_buffers,
    )
    assert isinstance(str_info._written, str)
    dst_path = tmp_path / "nested" / "dst.ckpt"
    copy_records(src, [str_info], dst_path)
    dst = CheckpointFile(dst_path, kind="contig", name="c1")
    assert np.array_equal(dst.get("a")["x"], np.arange(8, dtype=np.int64))
    # Timestamp round-trips within 1 ms against the ISO-8601 string timestamp.
    assert abs(dst.info("a").written_timestamp - str_info.written_timestamp) < 1e-3

    # Truncated source raises ValueError and must not leave a partial destination container on disk.
    bad_info = RecordInfo(
        key=info.key,
        seq=info.seq,
        offset=info.offset,
        stored_bytes=info.stored_bytes + 4096,
        decoded_bytes=info.decoded_bytes,
        written_utc=info.written_utc,
        identity=info.identity,
        payload_offset=info.payload_offset,
        metadata_offset=info.metadata_offset,
        n_buffers=info.n_buffers,
    )
    bad_dst = tmp_path / "partial_fail.ckpt"
    with pytest.raises(ValueError, match="ends before its recorded length"):
        copy_records(src, [bad_info], bad_dst)
    assert not bad_dst.exists()


# ---------------------------------------------------------------------------
# BH07-06: _ArrayTransport LIFO weakref order & in-segments verification
# ---------------------------------------------------------------------------


def test_bh07_06_array_transport_source_hold_lifo_and_stale_segment_guard(monkeypatch):
    monkeypatch.setattr(workers, "TRANSPORT_SHARE_BYTES", 4096)
    transport = workers._ArrayTransport()
    try:
        raw = bytes(np.zeros(8192, dtype=np.uint8))
        arr = np.frombuffer(raw, dtype=np.uint8)
        ref = transport.reference(arr)
        assert ref is not None
        seg_name = ref[1].name
        assert seg_name in transport.segments
        assert len(transport.sources) == 1

        # Simulate stale self.sources entry whose segment was already unlinked from self.segments.
        key = next(iter(transport.sources))
        seg = transport.segments.pop(seg_name)
        if seg.handle is not None:
            seg.handle.close()
            seg.handle.unlink()
        arr2 = np.frombuffer(raw, dtype=np.uint8)
        ref2 = transport.reference(arr2)
        assert ref2 is not None
        assert ref2[1].name != seg_name
        assert ref2[1].name in transport.segments

        # Release arr and arr2 and force GC: _source_dropped runs before _released cleanly, leaving no stale entries.
        del arr, arr2, ref, ref2
        gc.collect()
        assert key not in transport.sources
        assert transport.segments == {}
    finally:
        transport.close()


# ---------------------------------------------------------------------------
# BH07-07: Incremental _active_pinned avoids O(C^2) affinities scans
# ---------------------------------------------------------------------------


def test_bh07_07_scheduler_tracks_active_pinned_incrementally():
    n_contigs = 200
    tasks = tuple(
        Task(TaskKey("painting", "contig", f"c{i}"), int, (i,), affinity=f"c{i}", resources=ResourceRequest(1, 1))
        for i in range(n_contigs)
    )
    run = scheduler._GraphRun(
        tasks, 1, True, None, None, None, (), None, None, None, None, (), (), True, None, False
    )
    assert run.prepare() is True
    # Create a lightweight fake WorkerGroup with static affinities for all 200 contigs.
    fake_handles = [SimpleNamespace(idle=True) for _ in range(4)]
    fake_group = SimpleNamespace(
        affinities={f"c{i}": i % 4 for i in range(n_contigs)},
        handles=fake_handles,
    )
    run.group = fake_group
    run._sync_pinned_state()
    assert len(run._active_pinned) == n_contigs

    # Complete 198 contigs; only the 2 remaining pending contigs stay in _active_pinned.
    for i in range(n_contigs - 2):
        key = TaskKey("painting", "contig", f"c{i}")
        run._remove_pending(key)
    assert run._active_pinned == {"c198", "c199"}
    # _sync_pinned_state is an O(1) no-op when lengths match.
    before_set = run._active_pinned
    run._sync_pinned_state()
    assert run._active_pinned is before_set

    # Moving c198 from pending to running keeps it active; unmarking running deactivates it.
    k198 = TaskKey("painting", "contig", "c198")
    run._mark_running(k198, 2)
    run._remove_pending(k198)
    assert "c198" in run._active_pinned
    run._unmark_running(k198)
    assert run._active_pinned == {"c199"}


# ---------------------------------------------------------------------------
# BH07-08: LedgerWatchdog split timestamps (stall_started, sample_at, phase_deadline)
# ---------------------------------------------------------------------------


def test_bh07_08_watchdog_reports_full_stall_duration_and_respawn_cpu_window(tmp_path, monkeypatch):
    # Case 1: stall triggers recovery grace, then fails -> _fail receives stall_seconds + recovery_grace.
    now_box = [1000.0]
    header = np.zeros(len(memory._FIELDS), dtype=np.int64)
    header[memory._WAITING] = 1
    failed_calls: list[tuple[float, float]] = []

    class _FakeGov:
        def __init__(self, h):
            self._ledger = SimpleNamespace(_closed=False, h=h)

        def _diagnostic_io_total(self):
            return 0

    monkeypatch.setattr(threading.Thread, "start", lambda self: None)
    gov = _FakeGov(header)
    wd = memory.LedgerWatchdog(gov, stall_seconds=100.0, poll_seconds=2.0, diagnostic_directory=tmp_path)

    # Mock monotonic clock advancing: t=1000 (init), t=1105 (triggers recovery, deadline=1109), t=1120 (fails).
    ticks = iter([1000.0, 1105.0, 1120.0])

    def fake_monotonic():
        val = next(ticks, 1120.0)
        now_box[0] = val
        return val

    def fake_fail(elapsed, cores, cpu, processes):
        failed_calls.append((elapsed, cores))
        wd.stop.set()

    monkeypatch.setattr(time, "monotonic", fake_monotonic)
    monkeypatch.setattr(wd.stop, "wait", lambda _t: wd.stop.is_set())
    monkeypatch.setattr(
        memory,
        "process_tree",
        lambda _pid: {(os.getpid() + 1, 1): {"pid": os.getpid() + 1, "started": 1, "cpu_seconds": 0.0, "io_bytes": 0}},
    )
    monkeypatch.setattr(wd, "_fail", fake_fail)
    monkeypatch.setattr(os, "_exit", lambda _code: None)

    wd._run()
    assert len(failed_calls) == 1
    # Full stall duration = 1120.0 - 1000.0 = 120.0 s (not 15.0 s recovery grace alone).
    assert failed_calls[0][0] == pytest.approx(120.0, rel=1e-9, abs=1e-9)  # exact synthetic monotonic delta

    # Case 2: worker respawns mid-recovery (t=1107) and accrues 1 CPU-second over next 2s (t=1109 -> 0.5 cores >= 0.05).
    # sample_at must advance to 1107 so window_cores = 1 / 2 = 0.5 (resets stall instead of false-failing!).
    header2 = np.zeros(len(memory._FIELDS), dtype=np.int64)
    header2[memory._WAITING] = 1
    gov2 = _FakeGov(header2)
    wd2 = memory.LedgerWatchdog(gov2, stall_seconds=100.0, poll_seconds=2.0, diagnostic_directory=tmp_path)
    failed2: list[tuple[float, float]] = []

    polls = iter([
        (1000.0, {(10, 1): {"pid": 10, "started": 1, "cpu_seconds": 0.0, "io_bytes": 0}}),
        (1105.0, {(10, 1): {"pid": 10, "started": 1, "cpu_seconds": 0.0, "io_bytes": 0}}),  # enters recovery (deadline 1109)
        (1107.0, {(11, 2): {"pid": 11, "started": 2, "cpu_seconds": 0.0, "io_bytes": 0}}),  # respawned worker -> sample_at=1107
        (1110.0, {(11, 2): {"pid": 11, "started": 2, "cpu_seconds": 1.0, "io_bytes": 0}}),  # 1s / 3s = 0.33 cores -> alive!
    ])
    current_procs = [None]

    def fake_wait2(_timeout):
        try:
            t, p = next(polls)
            now_box[0] = t
            current_procs[0] = p
            return False
        except StopIteration:
            wd2.stop.set()
            return True

    monkeypatch.setattr(time, "monotonic", lambda: now_box[0])
    monkeypatch.setattr(wd2.stop, "wait", fake_wait2)
    monkeypatch.setattr(memory, "process_tree", lambda _pid: current_procs[0])
    monkeypatch.setattr(wd2, "_fail", lambda e, c, *_: failed2.append((e, c)))

    wd2._run()
    assert failed2 == []
