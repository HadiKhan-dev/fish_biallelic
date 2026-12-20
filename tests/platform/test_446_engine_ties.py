"""Regression tests for v4.46.0 A38-B09 engine/ and core/ties.py consolidations and invariants."""

from __future__ import annotations

import json
import mmap
import multiprocessing as mp
import pickle
import threading
import time
from concurrent.futures import CancelledError
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.payload import from_payload, to_payload
from haplotype_reconstruction.core import concurrency, ties
from haplotype_reconstruction.core.errors import InvariantError, SettingsError
from haplotype_reconstruction.core.immutable import declare_immutable
from haplotype_reconstruction.engine import (
    cpu,
    kernels,
    lanes,
    memory,
    records,
    runtime,
    scheduler,
    threadmaps,
    workers,
)
from haplotype_reconstruction.engine.cooperation import Deferred
from haplotype_reconstruction.engine.graph import Expansion, RecordKey, ResourceRequest, Task, TaskKey
from haplotype_reconstruction.store import codec
from tests.methods.execution._worker_tasks import echo


def _top_level_noop(x: int = 0) -> int:
    return x


def _other_top_level_noop(x: int = 0) -> int:
    return x + 1


# ---------------------------------------------------------------------------
# core/ties.py: TieCounter, SharedCounter, tie_classes, relevant_boundaries
# ---------------------------------------------------------------------------


def test_tie_counter_mutable_storage_isolation_atomicity_and_payload():
    counter = ties.TieCounter()
    counter.add_counts("beta", 2, 1, 0, 3)
    counter.add_counts("alpha", 1, 0, 1, 0)
    counter.add_counts("beta", 4, 2, 1, 0)

    # record() returns frozen kind-sorted TieCounts; counts_state() preserves insertion order with TieCount values.
    snap = counter.record()
    assert [e.kind for e in snap.entries] == ["alpha", "beta"]
    assert snap.entries == (
        ties.TieCount("alpha", 1, 0, 1, 0),
        ties.TieCount("beta", 6, 3, 1, 3),
    )
    state = counter.counts_state()
    assert list(state.keys()) == ["beta", "alpha"]
    assert all(isinstance(v, ties.TieCount) for v in state.values())

    # Atomic int conversion: bad trailing field must not mutate existing row or insert a new key.
    with pytest.raises(ValueError):
        counter.add_counts("beta", 10, 10, 10, "not-an-int")
    with pytest.raises(ValueError):
        counter.add_counts("gamma", 1, 0, 0, "bad")
    assert counter.record() == snap
    assert "gamma" not in counter.counts_state()

    # Subsequent mutations do not alter prior snapshots; restore_counts isolates from caller dict/mutations.
    counter.note("alpha", inside_tie=True, boundary=2)
    assert snap.entries[0].decisions == 1
    assert state["alpha"].decisions == 1

    restored = ties.TieCounter()
    restored.restore_counts(state)
    restored.add_counts("beta", 1, 0, 0, 0)
    assert state["beta"].decisions == 6
    assert restored.record().entries[1].decisions == 7

    # Pickle and contracts payload round-trip remain intact.
    unpickled = pickle.loads(pickle.dumps(counter))
    assert unpickled.record() == counter.record()
    encoded = to_payload(snap)
    assert from_payload(ties.TieCounts, encoded) == snap
    census_rec = ties.TieCensus("nll", "b0/swap", (1.0, 1.5))
    assert from_payload(ties.TieCensus, to_payload(census_rec)) == census_rec


def test_shared_counter_concurrent_updates_and_bidirectional_merge():
    a = ties.SharedCounter()
    b = ties.SharedCounter()
    barrier = threading.Barrier(4)

    def bump(target: ties.SharedCounter, kind: str, n: int) -> None:
        barrier.wait()
        for _ in range(n):
            target.add_counts(kind, 1, 1, 0, 0)

    threads = [
        threading.Thread(target=bump, args=(a, "k1", 500)),
        threading.Thread(target=bump, args=(a, "k2", 500)),
        threading.Thread(target=bump, args=(b, "k1", 400)),
        threading.Thread(target=bump, args=(b, "k3", 300)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert a.record().entries == (ties.TieCount("k1", 500, 500, 0, 0), ties.TieCount("k2", 500, 500, 0, 0))
    assert b.record().entries == (ties.TieCount("k1", 400, 400, 0, 0), ties.TieCount("k3", 300, 300, 0, 0))

    # Bidirectional concurrent merges must not deadlock (snapshot taken outside destination lock).
    merge_barrier = threading.Barrier(2)
    t_ab = threading.Thread(target=lambda: (merge_barrier.wait(), a.merge(b)))
    t_ba = threading.Thread(target=lambda: (merge_barrier.wait(), b.merge(a)))
    t_ab.start()
    t_ba.start()
    t_ab.join(timeout=5.0)
    t_ba.join(timeout=5.0)
    assert not t_ab.is_alive() and not t_ba.is_alive()

    # Deterministic merge of disjoint snapshots yields exact summed counts.
    merged = ties.SharedCounter()
    src = ties.TieCounter()
    src.add_counts("k1", 3, 1, 2, 4)
    src.add_counts("k2", 5, 0, 0, 1)
    merged.merge(src)
    merged.merge(src)
    assert merged.record().entries == (ties.TieCount("k1", 6, 2, 4, 8), ties.TieCount("k2", 10, 0, 0, 2))


def test_ties_fast_paths_boundaries_and_public_api():
    # Singleton fast path: wide_classes == 0, order exact, secondary float rejected.
    tc_single = ties.tie_classes([30.0, 10.0, 20.0], 0.5, content=["c", "a", "b"], secondary=[3, 1, 2])
    assert tc_single.order.tolist() == [1, 2, 0]
    assert tc_single.wide_classes == 0
    with pytest.raises(TypeError, match="floats"):
        ties.tie_classes([10.0, 20.0], 0.5, secondary=[1.0, 2.0])

    # Tied class respects secondary, reverse=True, fixed-budget truncate, and leader-anchored balls (span <= q).
    tc_fwd = ties.tie_classes([1.0, 1.1, 1.2], 0.5, content=["b", "a", "c"], secondary=[1, 1, 0], reverse=False)
    tc_rev = ties.tie_classes([1.0, 1.1, 1.2], 0.5, content=["b", "a", "c"], secondary=[1, 1, 0], reverse=True)
    assert tc_fwd.order.tolist() == [2, 1, 0]
    assert tc_rev.order.tolist() == [2, 0, 1]
    assert ties.truncate(["x", "y", "z"], tc_fwd, limit=1, cap=2) == ["z"]  # fixed-budget limit retention

    tc_balls = ties.tie_classes([0.0, 0.9, 1.8, 2.7, 3.6, 4.5], 1.0, content=["f", "e", "d", "c", "b", "a"])
    assert tc_balls.wide_classes == 0 and not tc_balls.wide
    assert tc_balls.classes.tolist() == [0, 0, 1, 1, 2, 2]
    assert tc_balls.order.tolist() == [1, 0, 3, 2, 5, 4]

    # relevant_boundaries out-of-range cut returns 0 before inspecting values.
    vals = np.array([0.0, 0.99, 1.01, 2.0])
    tc = ties.tie_classes(vals, 1.0, motion=0.01)
    assert ties.relevant_boundaries(vals, tc, 1.0, 0.01, descending=False, cut=0) == 0
    assert ties.relevant_boundaries(vals, tc, 1.0, 0.01, descending=False, cut=-3) == 0
    assert ties.relevant_boundaries(vals, tc, 1.0, 0.01, descending=False, cut=len(vals)) == 0
    assert ties.relevant_boundaries(vals, tc, 1.0, 0.01, descending=False, cut=len(vals) + 5) == 0
    # cut=1 focuses on class 0 ([0.0, 0.99]): both intra-class gap 0.99 and exit leader gap 1.01 lie in [0.90, 1.10].
    assert ties.relevant_boundaries(vals, tc, 1.0, 0.01, descending=False, cut=1) == 2

    # Public API symbols remain exported and callable.
    for symbol in ("GL_NOISE", "class_winner", "threshold_band", "census_key", "TieSettings", "fixed_policy"):
        assert symbol in ties.__all__ and hasattr(ties, symbol)
    assert ties.fixed_policy("demo", 0.25, reverse=True).quantum(100.0) == 0.25  # exact fixed quantum


# ---------------------------------------------------------------------------
# engine/lanes.py, cpu.py, threadmaps.py
# ---------------------------------------------------------------------------


def test_lanes_dead_announce_removed_and_try_lock_order_and_release():
    assert not hasattr(lanes.LaneAuthority, "announce")
    assert not hasattr(lanes.LaneAuthority, "_announce")

    ctx = mp.get_context("fork")
    auth = lanes.LaneAuthority(ctx, cores=8, lanes=2, processes=4, chains=())
    group = auth.groups[0]

    # When state.lock is held from another thread, _try_lock(0) returns False and releases group.admission!
    held = threading.Event()
    release = threading.Event()

    def hold_state_lock():
        auth.state.lock.acquire()
        held.set()
        release.wait(timeout=5.0)
        auth.state.lock.release()

    t = threading.Thread(target=hold_state_lock, daemon=True)
    t.start()
    try:
        assert held.wait(timeout=2.0)
        with auth._try_lock(0) as locked:
            assert locked is False
        # Verify group.admission was NOT left locked by _try_lock(0).
        probe_ok = []

        def probe():
            got = group.admission.acquire(False)
            probe_ok.append(got)
            if got:
                group.admission.release()

        pt = threading.Thread(target=probe)
        pt.start()
        pt.join(timeout=2.0)
        assert probe_ok == [True]
    finally:
        release.set()
        t.join(timeout=2.0)

    # Uncontended _try_lock succeeds and releases both locks cleanly.
    with auth._try_lock(0) as locked:
        assert locked is True
    assert auth.acquire("c0", minimum=2) == 0
    assert auth.state.available(0) == 8


def test_cpu_helpers_set_total_locked_shares_spread_and_hooks():
    ctx = mp.get_context("fork")
    counters = cpu.PoolCounters(ctx, total=4, processes=2)
    with counters.admission:
        counters._set_total_locked(4)
        assert cpu.read_counter(counters.total) == 4
        counters._set_total_locked(6)
        assert cpu.read_counter(counters.total) == 6

    # Waiter wakes when shrink tightens effective reservation (reserved > threads // 2).
    woke = threading.Event()
    counters.reserved.value = 3

    def waiter():
        with counters.admission:
            if counters.admission.wait(timeout=2.0):
                woke.set()

    wt = threading.Thread(target=waiter, daemon=True)
    wt.start()
    time.sleep(0.02)
    with counters.admission:
        counters._set_total_locked(4)  # 3 > 4 // 2 -> notify_all
    wt.join(timeout=2.0)
    assert woke.is_set()

    # LeaseState.shares honors explicit sub-budget for equal and proportional modes.
    eq = cpu.LeaseState(ctx, workers=3, budget=12)
    assert eq.shares([0, 1], budget=5) == [3, 2]
    prop = cpu.LeaseState(ctx, workers=3, budget=12, task_weights=[10.0, 1.0, 1.0], straggler_ratio=2.0)
    prop.weights[0], prop.weights[1] = 10.0, 0.0
    # remaining=12, spare=6-2=4 -> entitled[0] = 1 + int(4 * 10 / 12) = 4, leaving 2 for index 1.
    assert prop.shares([0, 1], budget=6) == [4, 2]

    # _spread handles positive and all-zero weights deterministically.
    assert cpu._spread(5, [0.0, 0.0, 0.0]) == [2, 2, 1]
    assert cpu._spread(5, [1.0, 3.0]) == [1, 4]

    # SlotBudget.threads() delegates to allowance(0) and _clamp_claim handles give_back=False & hold.
    slots = cpu.ThreadSlots(2, cpu.FixedBudget(4))
    slots.publish()
    assert slots.admit(0)
    sb = cpu.SlotBudget(slots, 0)
    assert sb.threads() == sb.allowance(0) == 4
    assert cpu._clamp_claim(1, mine=3, free=4, give_back=False, hold=0) == (3, 3)
    assert cpu._clamp_claim(1, mine=3, free=4, give_back=True, hold=2) == (1, 2)

    cpu.install_runtime_hooks()
    assert codec.idle_cpus is cpu.idle_lane_cpus
    assert concurrency.ordered_map is cpu._ordered_reads
    assert concurrency.allowance is cpu._live_allowance


def test_one_thread_map_restores_budget_on_exception_and_cancelled():
    class _SpyBudget(cpu.CpuBudget):
        live = True

        def __init__(self, *, cancel_on_restore: bool = False):
            self.calls = 0
            self.cancel = cancel_on_restore

        def threads(self) -> int:
            self.calls += 1
            if self.cancel and self.calls >= 2:
                raise CancelledError("stopped")
            return 2

    spy = _SpyBudget()
    with cpu.budget_context(spy):
        with pytest.raises(RuntimeError, match="boom"):
            threadmaps.one_thread_map(spy, lambda _: (_ for _ in ()).throw(RuntimeError("boom")), [1], "err")
    assert spy.calls >= 2

    spy_cancel = _SpyBudget(cancel_on_restore=True)
    with cpu.budget_context(spy_cancel):
        assert threadmaps.one_thread_map(spy_cancel, lambda x: x + 1, [10], "ok") == [11]


# ---------------------------------------------------------------------------
# engine/records.py, kernels.py, runtime.py, memory.py
# ---------------------------------------------------------------------------


def test_records_schema_guard_and_single_pass_task_finished(tmp_path):
    log = tmp_path / "run.log"
    rec = records.RunRecorder(tmp_path, "test", log)
    k1 = TaskKey("s", "u1", "c1", "r0")
    k2 = TaskKey("s", "u2", "c1", "r0")
    k3 = TaskKey("s", "u3", "c1", "r0")
    k4 = TaskKey("s", "u4", "c1", "r0")
    out_rec = RecordKey("c1", "product")

    t1 = Task(k1, _top_level_noop, outputs=(out_rec,), resources=ResourceRequest(1, 4, 100, 50))
    r1 = workers.WorkerReply(k1, "ok", 1.0, 2.0, 2048, (), threads=(1, 4), thread_seconds=((1, 0.25), (4, 0.75)))
    rec.task_finished(t1, r1)
    rec.task_finished(Task(k2, _top_level_noop), workers.WorkerReply(k2, Deferred("busy"), 0.1, 0.0, None, ()))
    exp = Expansion(subtasks=(), gather=Task(k3, _top_level_noop))
    rec.task_finished(Task(k3, _top_level_noop), workers.WorkerReply(k3, exp, 0.2, 0.1, None, ()))
    rec.task_failed(k4, ValueError("bad"))
    rec.finish()

    doc = json.loads(rec.path.read_text())
    rows = records.record_tasks(rec.path, doc)
    assert len(rows) == 4
    assert rows[0]["key"] == {"stage": "s", "unit": "u1", "scope": "c1", "round": "r0"}
    assert rows[0]["outputs"] == [{"container": "c1", "key": "product"}]
    assert rows[0]["threads_one_seconds"] == pytest.approx(0.25, rel=1e-9, abs=1e-10)
    assert rows[0]["threads_mean"] == pytest.approx(3.25, rel=1e-9, abs=1e-10)
    assert rows[1]["threads_mean"] is None and rows[1]["threads_one_seconds"] is None

    summary = records.task_summaries(doc)["s"]
    assert (summary["tasks"], summary["completed"], summary["deferred"], summary["expanded"], summary["failures"]) == (
        4,
        1,
        1,
        1,
        1,
    )

    bad_doc = dict(doc, schema="run-record-v999")
    with pytest.raises(Exception):
        records.task_summaries(bad_doc)
    with pytest.raises(Exception):
        records.record_tasks(rec.path, bad_doc)


def test_kernels_runtime_and_memory_helpers(tmp_path):
    assert kernels._cache_function_base("mod.fn-12.py313.nbi") == "mod.fn-12.py313"
    assert kernels._cache_function_base("mod.fn-12.py313.1.nbc") == "mod.fn-12.py313"
    assert kernels._cache_function_base("mod.fn-12.py313.lock") is None

    pkg_mods = kernels._package_modules()
    kernels._require_package_modules(("engine.workers", "haplotype_reconstruction.core.ties"), pkg_mods)
    with pytest.raises(ValueError, match="no source module"):
        kernels._require_package_modules(("engine.does_not_exist_446",), pkg_mods)

    env = runtime._worker_env_updates(3)
    assert env["NUMBA_NUM_THREADS"] == "3" and env["OMP_NUM_THREADS"] == "1"
    assert "NUMBA_NUM_THREADS" not in runtime._worker_env_updates(None)

    def _local():
        pass

    assert runtime._is_importable(_top_level_noop) is True
    assert runtime._is_importable(_local) is False
    assert runtime._is_importable(SimpleNamespace(__module__="__main__", __qualname__="f")) is False

    err = ValueError("boom")
    err.publish_lock_wait_seconds = 1.25  # type: ignore[attr-defined]
    err.publish_fsync_seconds = 0.5  # type: ignore[attr-defined]
    fb = runtime._fallback_failure(err, err, trace="TB")
    assert "ValueError: boom" in str(fb) and "TB" in str(fb)
    assert fb.publish_lock_wait_seconds == 1.25 and fb.publish_fsync_seconds == 0.5  # type: ignore[attr-defined]
    assert isinstance(pickle.loads(pickle.dumps(fb)), RuntimeError)

    # _proc_io_bytes and _Ledger._alloc_slot growth.
    io_file = tmp_path / "io"
    io_file.write_text("rchar: 1\nread_bytes: 120\nwrite_bytes: 80\n")
    assert memory._proc_io_bytes(str(io_file)) == 200
    assert memory._proc_io_bytes(str(tmp_path / "missing")) == 0
    bad_io = tmp_path / "bad_io"
    bad_io.write_text("garbage\n")
    assert memory._proc_io_bytes(str(bad_io)) == 0

    ledger = memory._Ledger(tmp_path / "ledger", create=True)
    try:
        with ledger.locked():
            initial = len(ledger.t_id)
            ledger.t_id[:] = np.arange(1, initial + 1, dtype=np.int64)
            ledger.t_id[5] = 0
            assert ledger._alloc_slot("tokens") == 5
            ledger.t_id[5] = 99
            grown_slot = ledger._alloc_slot("tokens")
            assert grown_slot == initial and len(ledger.t_id) == 2 * initial
    finally:
        ledger.close()


# ---------------------------------------------------------------------------
# engine/scheduler.py
# ---------------------------------------------------------------------------


def test_scheduler_refactored_helpers_and_atomic_expansion_writers(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "configure_worker", lambda _c: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=4))
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: 4)
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (10, 1000, 990))

    ctx = mp.get_context("fork")
    counters = cpu.PoolCounters(ctx, total=16, processes=4)
    counters.reserved.value = 1
    counters.runtime_cpus.value = 12  # min(12, 8) - 1 = 7 > effective_reserved(1)
    assert scheduler._lane_reserved(counters, 16) == 7
    counters.runtime_cpus.value = 0
    assert scheduler._lane_reserved(counters, 16) == 1

    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    try:
        k_a = TaskKey("s", "a", "c0")
        k_b = TaskKey("s", "b", "c0")
        k_c = TaskKey("s", "c", "c0")
        k_c2 = TaskKey("s", "c2", "c0")
        t_a = Task(k_a, _top_level_noop, resources=ResourceRequest(1, 2, cost=5.0))
        t_b = Task(k_b, _top_level_noop, resources=ResourceRequest(1, 2, cost=0.0))
        t_c = Task(k_c, _other_top_level_noop, resources=ResourceRequest(1, 2, cost=0.0))
        t_c2 = Task(k_c2, _other_top_level_noop, resources=ResourceRequest(1, 2, cost=0.0))
        run = scheduler._GraphRun(
            tasks=(t_a, t_b, t_c, t_c2),
            cores=4,
            in_process=True,
            max_workers=1,
            initial_results=None,
            priorities=None,
            serial_order=(),
            contig_lanes=None,
            recycle_bytes=None,
            governor=gov,
            on_task=None,
            preload=(),
            chains=(),
            dynamic=True,
            _session=None,
            retain_intermediates=False,
        )
        assert run.prepare()
        assert run._task_kind(t_c) in run._zero_cost_kinds
        ready = run.ready_tasks()
        assert ready == [k_a, k_b, k_c, k_c2]

        # Incremental deduplication on <= 16 fresh items preserves exact sorted list.
        run._newly_ready.extend([k_b, k_b, k_c])
        assert run.ready_tasks() == [k_a, k_b, k_c, k_c2]

        # Completing k_c updates learned cost for _other_top_level_noop (cost==0) with k_c2 still ready -> resort!
        tok_c = gov.request(label="c", outer=True)
        assert tok_c.poll()
        run.pending.remove(k_c)
        run._ready_set.discard(k_c)
        run._ready_compact = True
        run.running[k_c] = 0
        run.requests[k_c] = tok_c
        reply_c = workers.WorkerReply(k_c, 1, 2.0, 4.0, 1024, (), thread_seconds=((2, 2.0),))
        run.completed(0, reply_c)
        assert run._ready_needs_resort is True
        assert run._learned_cpu[run._task_kind(t_c)] == (4.0, 2.0, 1024, 4.0, 1)

        # Atomic accept_expansion validation: conflicting output on 2nd child must not mutate writers and releases token.
        tok_exp = gov.request(label="exp", outer=True)
        assert tok_exp.poll()
        existing_out = RecordKey("c0", "taken")
        new_out = RecordKey("c0", "fresh")
        run.writers[existing_out] = k_c
        bad_exp = Expansion(
            subtasks=(
                Task(TaskKey("s", "sub1", "c0"), echo, (1,), outputs=(new_out,)),
                Task(TaskKey("s", "sub2", "c0"), echo, (2,), outputs=(existing_out,)),
            ),
            gather=Task(TaskKey("s", "g", "c0"), echo, (3,)),
        )
        with pytest.raises(SettingsError, match="conflicts with writer"):
            run.accept_expansion(t_a, workers.WorkerReply(k_a, bad_exp, 0.1, 0.1, 0, ()), 0, tok_exp)
        assert tok_exp.closed is True
        assert new_out not in run.writers
    finally:
        for tok in list(run.requests.values()):
            tok.release()
        gov.close()


# ---------------------------------------------------------------------------
# engine/workers.py
# ---------------------------------------------------------------------------


def test_workers_readonly_base_proc_maps_identity_and_record_shared(tmp_path, monkeypatch):
    # _readonly_base / _read_only_mapping / _fixed matrix.
    writable = np.zeros(8, dtype=np.int64)
    assert workers._readonly_base(writable) is None
    assert not workers._fixed(writable) and not workers._read_only_mapping(writable)

    struct_ro = np.zeros(2, dtype=np.dtype([("x", "<i4")]))
    struct_ro.flags.writeable = False
    assert workers._readonly_base(struct_ro) is None

    ro_plain = np.zeros(8, dtype=np.int64)
    ro_plain.flags.writeable = False
    assert workers._readonly_base(ro_plain) is ro_plain
    assert not workers._fixed(ro_plain) and not workers._read_only_mapping(ro_plain)

    imm = declare_immutable(np.arange(8, dtype=np.int64))
    assert workers._fixed(imm) and not workers._read_only_mapping(imm)

    from_bytes = np.frombuffer(b"\x00" * 16, dtype=np.int64)
    assert workers._fixed(from_bytes) and not workers._read_only_mapping(from_bytes)

    ba = bytearray(16)
    from_ba = np.frombuffer(ba, dtype=np.int64)
    from_ba.flags.writeable = False
    assert not workers._fixed(from_ba)

    blob = tmp_path / "m.bin"
    blob.write_bytes(b"\x01" * 4096)
    with blob.open("rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            mv = np.ndarray((16,), dtype=np.int64, buffer=mm)
            mv.flags.writeable = False
            assert workers._read_only_mapping(mv) is True
            assert workers._fixed(mv) is False
            empty_mv = np.ndarray((0,), dtype=np.int64, buffer=mm)
            empty_mv.flags.writeable = False
            assert workers._read_only_mapping(empty_mv) is False
            del mv, empty_mv
        finally:
            mm.close()

    # _ProcMaps caches on first read.
    parse_calls = 0
    monkeypatch.setattr(workers, "_parse_proc_maps", lambda: (parse_calls_inc(), None)[1])

    def parse_calls_inc():
        nonlocal parse_calls
        parse_calls += 1

    pm = workers._ProcMaps()
    assert pm.read() is None and pm.read() is None and parse_calls == 1

    # _claim_identity checks affinity & uniqueness.
    prev = workers._ACTIVE_AFFINITY
    workers._ACTIVE_AFFINITY = None
    try:
        with pytest.raises(InvariantError, match="requires task affinity"):
            workers._claim_identity({}, "k", "retained state")
        workers._ACTIVE_AFFINITY = "aff"
        assert workers._claim_identity({}, "k", "retained state") == ("aff", "k")
        with pytest.raises(InvariantError, match="already exists"):
            workers._claim_identity({("aff", "k"): 1}, "k", "retained state")
    finally:
        workers._ACTIVE_AFFINITY = prev

    # _rebound_pid handles C and F contiguous views; _WorkerHandle.idle; _record_shared drops empty sets.
    ref = workers.SharedArrayRef("seg", (2, 3), "<i8")
    c_arr = np.zeros((3, 2), dtype=np.int64)
    f_arr = np.asfortranarray(np.zeros((2, 3), dtype=np.int64))
    assert workers._rebound_pid(ref, c_arr) == ("shared-array", workers.SharedArrayRef("seg", (3, 2), "<i8"), False)
    assert workers._rebound_pid(ref, f_arr) == ("shared-array", workers.SharedArrayRef("seg", (3, 2), "<i8"), True)

    h = workers._WorkerHandle(None, None, None, busy=None, ready=False)
    assert not h.idle
    h.ready = True
    assert h.idle
    h.busy = TaskKey("s", "u")
    assert not h.idle

    grp = object.__new__(workers.WorkerGroup)
    grp.shared = {}
    grp._record_shared(0, "shared-", ("nonexistent",))
    assert grp.shared == {}
    grp._record_shared(0, "shared+", ("a", "b"))
    grp._record_shared(0, "shared-", ("a",))
    assert grp.shared == {0: {"b"}}
    grp._record_shared(0, "shared-", ("b",))
    assert grp.shared == {}
