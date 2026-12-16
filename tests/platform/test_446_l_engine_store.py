"""Regression and scaling tests for v4.46.0 engine/, store/, and core/random.py fixes.

Covers L-01, L-02 (store/slices.py), L-04, L-05, L-06, L-07, L-17, L-18, L-19, L-20,
L-21, L-22, L-23, L-40, K-04, R-17, W-05, W-06, and SL-10 (core/random.py:128).
"""

from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
import pickle
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.core import random as core_random
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.engine import (
    cpu,
    lanes,
    memory,
    records,
    runtime,
    scheduler,
    threadmaps,
    workers,
)
from haplotype_reconstruction.engine.graph import (
    RELEASED_RESULT,
    Expansion,
    PackedCall,
    ResourceRequest,
    ResultRef,
    Task,
    TaskKey,
    resolve_results,
    run_graph,
)
from haplotype_reconstruction.store import codec, slices
from haplotype_reconstruction.store.container import CONTAINER_VERSION, CheckpointFile
from haplotype_reconstruction.store.protocol import open_windows, publish
from tests.methods.execution._worker_tasks import echo


def _kind_a(x: int) -> int:
    return x


def _kind_b(x: int) -> int:
    return x + 1


def _make_run(
    tasks: tuple[Task, ...],
    gov: memory.MemoryGovernor,
    *,
    cores: int = 4,
    in_process: bool = False,
    max_workers: int | None = 4,
    contig_lanes: int | None = None,
    chains: tuple[lanes.ChainPlan, ...] = (),
    priorities: dict[TaskKey, float] | None = None,
    serial_order: tuple[str, ...] = (),
) -> scheduler._GraphRun:
    return scheduler._GraphRun(
        tasks=tasks,
        cores=cores,
        in_process=in_process,
        max_workers=max_workers,
        initial_results=None,
        priorities=priorities,
        serial_order=serial_order,
        contig_lanes=contig_lanes,
        recycle_bytes=None,
        governor=gov,
        on_task=None,
        preload=(),
        chains=chains,
        dynamic=True,
        _session=None,
        retain_intermediates=False,
    )


def _patch_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cores: int = 4, pressure=(10, 1000, 990)) -> None:
    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=cores))
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: cores)
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    if callable(pressure):
        monkeypatch.setattr(memory, "memory_pressure", pressure)
    else:
        monkeypatch.setattr(memory, "memory_pressure", lambda: pressure)


# ---------------------------------------------------------------------------
# L-04 / L-05 / L-06 / L-07 / L-01 / L-17: scheduler.py
# ---------------------------------------------------------------------------


def test_scheduler_2000_mixed_cost_tasks_linearithmic_and_exact(tmp_path, monkeypatch):
    """T=2,000 mixed zero-cost (2 kinds) and explicit-cost tasks complete cleanly without O(T^2) blowup."""
    _patch_env(monkeypatch, tmp_path, cores=2)
    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    try:
        n = 2000
        tasks = []
        for i in range(n):
            k = TaskKey("selection", f"blocks:{i:06d}", "c1")
            if i % 3 == 0:
                tasks.append(Task(k, _kind_a, (i,), resources=ResourceRequest(1, 1, cost=0.0)))
            elif i % 3 == 1:
                tasks.append(Task(k, _kind_b, (i,), resources=ResourceRequest(1, 1, cost=0.0)))
            else:
                tasks.append(Task(k, _kind_a, (i,), resources=ResourceRequest(1, 1, cost=float(n - i))))
        t0 = time.perf_counter()
        out = run_graph(tuple(tasks), cores=2, in_process=True, governor=gov)
        elapsed = time.perf_counter() - t0
        assert len(out) == n
        # Integer results match input/increment exactly by construction.
        assert out[TaskKey("selection", "blocks:000000", "c1")] == 0
        assert out[TaskKey("selection", "blocks:000001", "c1")] == 2
        assert out[TaskKey("selection", "blocks:001999", "c1")] == 2000
        assert elapsed < 4.0, f"T={n} in-process run took {elapsed:.3f}s"
        # L-07: all 2,000 selection.blocks:NNNNNN tasks collapse into one normalized memory label.
        labels = set(gov.statistics()["labels"])
        assert labels == {"selection.blocks"}, f"unexpected unnormalized labels: {sorted(labels)[:10]}"
    finally:
        gov.close()


def test_memory_label_normalization_o1_cardinality():
    assert scheduler._memory_label(TaskKey("selection", "blocks:000123", "c1")) == "selection.blocks"
    assert scheduler._memory_label(TaskKey("selection", "refit:000999.gather", "c1")) == "selection.refit"
    assert scheduler._memory_label(TaskKey("selection", "refit:42.gather.gather", "c1")) == "selection.refit"
    assert scheduler._memory_label(TaskKey("simulation", "reads.0", "c1")) == "simulation.reads"
    assert scheduler._memory_label(TaskKey("discover", "0001", "c1")) == "discover.task"


def test_scheduler_ram_refusal_under_pressure_creates_o1_waiter_and_wakes(tmp_path, monkeypatch):
    """L-01: under >= 90% RAM, 1,000 ready tasks enqueue O(1) waiter instead of O(R_q), and wake on release."""
    live_box = [950]
    _patch_env(monkeypatch, tmp_path, cores=8, pressure=lambda: (live_box[0], 1000, 1000 - live_box[0]))
    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    prev_gov = memory.current_governor()
    try:
        n = 1000
        tasks = tuple(
            Task(TaskKey("discover", f"b:{i:04d}", "c0"), echo, (i,), resources=ResourceRequest(1, 1, 10))
            for i in range(n)
        )
        run = _make_run(tasks, gov, cores=8, max_workers=4, contig_lanes=2)
        assert run.prepare()
        ctx = mp.get_context("fork")
        auth = lanes.LaneAuthority(ctx, cores=8, lanes=2, processes=4, chains=())
        handles = [workers._WorkerHandle(SimpleNamespace(pid=i + 1, exitcode=None), None, 1, ready=True) for i in range(4)]
        run.group = SimpleNamespace(
            authority=auth,
            handles=handles,
            affinities={},
            free_worker=lambda aff, res=(), own=(): next((i for i, h in enumerate(handles) if h.idle), None),
            pin=lambda aff, w: None,
            claim=lambda w, k: setattr(handles[w], "busy", k),
            send=lambda *a, **kw: None,
            release_idle=lambda: None,
        )
        k0 = tasks[0].key
        tok0 = gov.request(label="discover.b", queued=True, outer=True, working_set_bytes=10)
        assert tok0.poll(fresh=True)
        gov.start(tok0.id)
        run._remove_pending(k0)
        run._ready_set.discard(k0)
        run.running[k0] = 0
        run.requests[k0] = tok0
        handles[0].busy = k0

        t0 = time.perf_counter()
        for _ in range(10):
            run.refresh_lanes()
            dispatched, _ = run.dispatch_pass()
            assert not dispatched
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.0, f"10 pressure dispatch passes over {n} tasks took {elapsed:.3f}s"
        assert len(run._memory_blocked) == 1
        assert int(np.count_nonzero(gov._ledger.w_id)) == 1
        assert int(gov._ledger.h[memory._WAITING]) == 1

        # Releasing the running token and dropping pressure clears the gate and wakes the blocked task.
        tok0.release()
        run.running.pop(k0)
        handles[0].busy = None
        live_box[0] = 100
        run.refresh_lanes()
        assert run._memory_blocked == set()
        assert not run._memory_gate_blocked
        dispatched, _ = run.dispatch_pass()
        assert dispatched
        assert gov.statistics()["waits"] >= 1
    finally:
        for tok in list(run.requests.values()):
            tok.release()
        run.progress.close()
        memory.set_governor(prev_gov)
        gov.close()


def test_scheduler_accept_expansion_cycles_and_release_consumed_refcounts(tmp_path, monkeypatch):
    """L-17: incremental cycle detection catches cycles (including via suspended parents) and refcounts preserve live refs."""
    _patch_env(monkeypatch, tmp_path, cores=2)
    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    prev_gov = memory.current_governor()
    try:
        k_p = TaskKey("t", "parent", "c1")
        k_d = TaskKey("t", "down", "c1")
        t_p = Task(k_p, echo, (1,))
        t_d = Task(k_d, echo, (ResultRef(k_p),), depends_on=(k_p,))
        run = _make_run((t_p, t_d), gov, cores=2, in_process=True)
        assert run.prepare()
        run._sync_ready()
        run._remove_pending(k_p)
        run._untrack_ready(k_p)
        run.running[k_p] = 0
        tok = gov.request(label="t.parent", queued=True, outer=True)
        assert tok.poll(fresh=True)
        run.requests[k_p] = tok

        # Valid expansion of k_p -> (c1, c2) -> gather where c2 references c1.
        k_c1 = TaskKey("t", "c1", "c1")
        k_c2 = TaskKey("t", "c2", "c1")
        k_g = TaskKey("t", "parent.gather", "c1")
        t_c1 = Task(k_c1, echo, (10,))
        t_c2 = Task(k_c2, echo, (ResultRef(k_c1),), depends_on=(k_c1,))
        t_g = Task(k_g, echo, (ResultRef(k_c2),), depends_on=(k_c1, k_c2))
        run.running.pop(k_p)
        run.accept_expansion(t_p, workers.WorkerReply(k_p, Expansion((t_c1, t_c2), t_g), 0.01, 0.01, 0, ()), 0, tok)
        assert run._ref_counts[k_c1] == 1
        assert run._ref_counts[k_c2] == 1

        # Expanding unfinished c1 with a child depending on k_d (which depends on suspended k_p) creates a cycle -> rejected.
        tok_c1 = gov.request(label="t.c", queued=True, outer=True)
        assert tok_c1.poll(fresh=True)
        bad_child = Task(TaskKey("t", "bad", "c1"), echo, (ResultRef(k_d),), depends_on=(k_d,))
        bad_gather = Task(TaskKey("t", "bad.gather", "c1"), echo, (), depends_on=(bad_child.key,))
        with pytest.raises(SettingsError, match="cycle"):
            run.accept_expansion(
                t_c1,
                workers.WorkerReply(k_c1, Expansion((bad_child,), bad_gather), 0.01, 0.01, 0, ()),
                0,
                tok_c1,
            )

        # Calling release_consumed while c2 is still pending/running preserves c1.
        run.results[k_c1] = 10
        run.release_consumed((k_c1,), t_c1)
        assert run.results[k_c1] == 10

        # Dropping c2's refs allows release_consumed to replace k_c1 with RELEASED_RESULT.
        run._drop_task_refs(k_c2)
        run.release_consumed((k_c1,), t_c1)
        assert run.results[k_c1] is RELEASED_RESULT
        assert k_c1 not in run._ref_counts
    finally:
        for tok in list(run.requests.values()):
            tok.release()
        run.progress.close()
        memory.set_governor(prev_gov)
        gov.close()


# ---------------------------------------------------------------------------
# L-19 / L-20 / K-04 / W-06: cpu.py, lanes.py, threadmaps.py
# ---------------------------------------------------------------------------


def test_lane_authority_parity_cursor_and_g192_scaling():
    """L-19: floor_shares matches naive fixed point, reconcile uses chain cursor, and G=192 refresh is fast."""

    def naive_equal(budget: int, floors: list[int], *, min_one: bool) -> list[int]:
        n = len(floors)
        fixed = [False] * n
        shares = [0] * n
        left = budget
        while True:
            rest = [i for i in range(n) if not fixed[i]]
            if not rest:
                break
            changed = False
            for rank, i in enumerate(rest):
                sh = (1 if min_one else 0) if left <= 0 else left // len(rest) + (1 if rank < left % len(rest) else 0)
                if min_one and sh < 1:
                    sh = 1
                if floors[i] > sh:
                    shares[i] = floors[i]
                    fixed[i] = True
                    left -= floors[i]
                    changed = True
                    break
            if not changed:
                for rank, i in enumerate(rest):
                    sh = (
                        (1 if min_one else 0)
                        if left <= 0
                        else left // len(rest) + (1 if rank < left % len(rest) else 0)
                    )
                    shares[i] = 1 if (min_one and sh < 1) else sh
                break
        return shares

    rng = random.Random(446)
    for _ in range(500):
        n = rng.randint(1, 20)
        floors = [rng.randint(0, 8) for _ in range(n)]
        budget = rng.randint(0, sum(floors) + 30)
        assert cpu._equal_with_floors(budget, floors, min_one=False) == naive_equal(budget, floors, min_one=False)
        floors1 = [max(1, f) for f in floors]
        assert cpu._equal_with_floors(budget, floors1, min_one=True) == naive_equal(budget, floors1, min_one=True)

    # partition_chains heap parity vs naive O(C * W).
    weights = [rng.uniform(0.1, 100.0) for _ in range(100)]
    w_count = 7
    loads = [0.0] * w_count
    naive_parts: list[list[int]] = [[] for _ in range(w_count)]
    for idx in sorted(range(len(weights)), key=lambda i: (-weights[i], i)):
        best = min(range(w_count), key=lambda w: (loads[w], len(naive_parts[w]), w))
        naive_parts[best].append(idx)
        loads[best] += weights[idx]
    assert lanes.partition_chains(weights, w_count) == tuple(tuple(p) for p in naive_parts)

    # Chain cursor never re-checks already-completed prefix elements in reconcile().
    chain_tasks = tuple(TaskKey("s", f"t{i}", "c0") for i in range(200))
    chain = lanes.ChainPlan("c0", 10.0, chain_tasks)
    ctx = mp.get_context("fork")
    auth = lanes.LaneAuthority(ctx, cores=16, lanes=4, processes=4, chains=(chain,))
    done_set: set[TaskKey] = set()
    lookups: list[TaskKey] = []

    class _CountingDone:
        def __contains__(self, item: object) -> bool:
            assert isinstance(item, TaskKey)
            lookups.append(item)
            return item in done_set

    counting = _CountingDone()
    for i in range(200):
        done_set.add(chain_tasks[i])
        auth.reconcile({"c0"}, counting, ready=("c0",), running=(), refresh=False)
    assert "c0" in auth.finished
    assert len(lookups) <= 405, f"reconcile rescanned prefix: {len(lookups)} lookups for 200 tasks"
    # Subsequent reconciles skip finished chain completely.
    before = len(lookups)
    auth.reconcile(set(), counting, ready=(), running=(), refresh=False)
    assert len(lookups) == before

    # G=192 refresh scaling.
    auth_big = lanes.LaneAuthority(ctx, cores=384, lanes=192, processes=192, chains=())
    for i in range(192):
        auth_big.acquire(f"c{i}", minimum=1)
    t0 = time.perf_counter()
    for _ in range(20):
        auth_big.refresh()
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"LaneAuthority.refresh() at G=192 x20 took {elapsed:.3f}s"


def test_thread_slots_and_drive_slots_throttled_publish(tmp_path, monkeypatch):
    """L-20 / K-04 / W-06: ThreadSlots tracks total_claimed in O(log W_slot) and _drive_slots throttles publish()."""
    slots = cpu.ThreadSlots(4, cpu.FixedBudget(4))
    assert slots.publish() == 4
    assert slots.admit(0)
    assert slots.admit(1)
    assert slots.total_claimed == 2
    slots.finish(0)
    assert slots.total_claimed == 1
    assert slots.admit(2)
    assert slots.total_claimed == 2
    slots.finish(1)
    slots.finish(2)
    assert slots.total_claimed == 0

    # Unchanged _drive_slots wait does not spam publish() at 40 Hz.
    _patch_env(monkeypatch, tmp_path, cores=1)
    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    try:
        gate = threading.Event()
        publish_calls: list[int] = []
        budget = cpu.FixedBudget(1)

        class _CountingSlots(cpu.ThreadSlots):
            def publish(self) -> int:
                publish_calls.append(1)
                return super().publish()

        def _reserve(_idx: int):
            return gov.request(label="t.inner", queued=True)

        def _execute(idx: int, req) -> int:
            try:
                if idx == 0:
                    gate.wait(timeout=0.15)
                return idx * 2
            finally:
                s.finish(idx)
                req.release()

        s = _CountingSlots(1, budget)
        res = dict(threadmaps._drive_slots(s, [0, 1, 2], {}, _reserve, _execute, gov))
        assert res == {0: 0, 1: 2, 2: 4}
        assert len(publish_calls) <= 10, f"redundant publish() calls during idle wait: {len(publish_calls)}"
    finally:
        gov.close()


# ---------------------------------------------------------------------------
# L-21: graph.py resolve_results memoization
# ---------------------------------------------------------------------------


def test_resolve_results_diamond_dag_depth_40_and_released():
    """L-21: shared diamond DAG of depth 40 resolves in linear time, not 2^40, and rejects RELEASED_RESULT."""
    leaf_key = TaskKey("s", "leaf", "c1")
    node: object = ResultRef(leaf_key)
    for _ in range(40):
        node = (node, node)
    t0 = time.perf_counter()
    resolved = resolve_results(node, {leaf_key: 42})
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05, f"diamond DAG resolve took {elapsed * 1000:.2f} ms"
    cur = resolved
    for _ in range(40):
        assert isinstance(cur, tuple) and len(cur) == 2 and cur[0] is cur[1]
        cur = cur[0]
    assert cur == 42

    with pytest.raises(SettingsError):
        resolve_results(node, {leaf_key: RELEASED_RESULT})


# ---------------------------------------------------------------------------
# R-17 / L-07: memory.py _slots & records.py RunRecorder
# ---------------------------------------------------------------------------


def test_memory_attached_worker_slots_do_not_leak(tmp_path, monkeypatch):
    """R-17: attached MemoryGovernor.start() on coordinator tokens never grows worker._slots."""
    _patch_env(monkeypatch, tmp_path, cores=2)
    coord = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    worker_gov = memory.MemoryGovernor.attach(coord.handle)
    try:
        for i in range(500):
            tok = coord.request(label="discover.b", queued=True, outer=True)
            assert tok.poll(fresh=True)
            worker_gov.start(tok.id)
            tok.release(10)
        assert len(worker_gov._slots) == 0
        assert len(coord._slots) == 0
    finally:
        worker_gov.close()
        coord.close()


def test_run_recorder_skips_unchanged_publish_and_writes_compact_json(tmp_path, monkeypatch):
    """L-07: non-forced publish() is a no-op when not dirty, and writes compact JSON when dirty."""
    rec = records.RunRecorder(tmp_path, "test", tmp_path / "run.log")
    try:
        rec.PUBLISH_SECONDS = 0.0
        writes = 0
        orig_atomic = records.atomic_path

        def _counting_atomic(path):
            nonlocal writes
            writes += 1
            return orig_atomic(path)

        monkeypatch.setattr(records, "atomic_path", _counting_atomic)
        # Clean state -> publish(force=False) skips rewrite.
        rec.publish(force=False)
        assert writes == 0
        # Duplicate identical identity does not flip dirty flag.
        rec.published({"k1": "id1"})
        rec.publish(force=False)
        assert writes == 1
        text = rec.path.read_text()
        assert "\n  " not in text  # compact JSON when force=False
        assert json.loads(text)["published_identities"] == {"k1": "id1"}
        rec.published({"k1": "id1"})
        rec.publish(force=False)
        assert writes == 1
    finally:
        rec._cancel_timer()


# ---------------------------------------------------------------------------
# L-18 / L-40 / R-17: workers.py
# ---------------------------------------------------------------------------


def test_workers_shared_unclosed_shared_arrays_and_group_sentinel(tmp_path, monkeypatch):
    """L-18: _SHARED_UNCLOSED drains on weakref death; _shared_arrays skips shared subgraphs; receive collapses holds."""
    closed: list[str] = []

    class _FakeHandle:
        def __init__(self, tag: str):
            self.tag = tag

        def close(self) -> None:
            closed.append(self.tag)

    arr = np.zeros(8, dtype=np.int64)
    before_count = len(workers._SHARED_UNCLOSED)
    workers._track_shared_handle(_FakeHandle("h1"), arr)
    assert len(workers._SHARED_UNCLOSED) == before_count + 1
    del arr
    gc.collect()
    workers._drain_shared_closes()
    assert "h1" in closed
    assert len(workers._SHARED_UNCLOSED) == before_count

    # _shared_arrays with 500 subtasks sharing one container of 200 large arrays.
    big_arrays = [np.zeros(workers.SHARED_CHILD_ARRAY_BYTES, dtype=np.uint8) for _ in range(200)]
    shared_box = {"arrs": tuple(big_arrays)}
    unique_arr = np.zeros(workers.SHARED_CHILD_ARRAY_BYTES, dtype=np.uint8)
    tasks = tuple(
        Task(TaskKey("s", f"t{i}", "c1"), echo, (shared_box, unique_arr if i == 0 else None))
        for i in range(500)
    )
    t0 = time.perf_counter()
    shared_ids = workers._shared_arrays(tasks)
    elapsed = time.perf_counter() - t0
    assert shared_ids == frozenset(id(a) for a in big_arrays)
    assert id(unique_arr) not in shared_ids
    assert elapsed < 0.2, f"_shared_arrays took {elapsed:.3f}s"

    # _ArrayTransport.receive collapses M_sub x S_seg holds into 1 sentinel holder per segment.
    transport = workers._ArrayTransport()
    try:
        names = tuple(f"seg_{i}" for i in range(10))
        subtasks = tuple(
            Task(TaskKey("s", f"sub{i}", "c1"), workers._call_packed, (PackedCall(b"", names, ()),))
            for i in range(50)
        )
        gather = Task(TaskKey("s", "g", "c1"), workers._call_packed, (PackedCall(b"", names, ()),))
        reply = workers.WorkerReply(TaskKey("s", "p", "c1"), Expansion(subtasks, gather), 0.0, 0.0, 0, ())
        packed_reply = workers._PackedReply(pickle.dumps(reply, protocol=pickle.HIGHEST_PROTOCOL))
        adopted: set[str] = set()
        loaded = transport.receive(packed_reply, adopted=adopted)
        assert adopted == set(names)
        assert all(len(transport.segments[name].holders) == 1 for name in names)
        del loaded
        gc.collect()
        assert all(name not in transport.segments for name in names)
    finally:
        transport.close()

    # _ArrayTransport.reference checks self.sources before reading /proc/self/maps.
    parse_calls = 0
    orig_parse = workers._parse_proc_maps

    def _counting_parse():
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse()

    monkeypatch.setattr(workers, "_parse_proc_maps", _counting_parse)
    transport2 = workers._ArrayTransport()
    try:
        raw = bytes(range(256)) * 16
        view = np.frombuffer(raw, dtype=np.uint8)
        proc_maps = workers._ProcMaps()
        ref1 = transport2.reference(view, maps=proc_maps)
        assert ref1 is not None
        first_parses = parse_calls
        ref2 = transport2.reference(view, maps=workers._ProcMaps())
        assert ref2 is not None
        assert parse_calls == first_parses  # cache hit skipped _parse_proc_maps entirely
    finally:
        transport2.close()


# ---------------------------------------------------------------------------
# L-22: runtime.py task_boundary O(1) cache
# ---------------------------------------------------------------------------


def test_runtime_task_boundary_skips_redundant_checks(tmp_path, monkeypatch):
    """L-22: unchanged task_boundary() skips declarations() sorting and enable_caches()."""
    import numba

    cache_dir = tmp_path / "nbcache"
    cache_dir.mkdir()
    prev_dir = getattr(numba.config, "CACHE_DIR", "")
    prev_enabled = core_kernels._CACHES_ENABLED
    prev_enabled_dir = core_kernels._ENABLED_CACHE_DIR
    monkeypatch.setattr(runtime, "_RUN", None)
    monkeypatch.setattr(runtime, "_CACHED_BOUNDARY", None)
    try:
        numba.config.CACHE_DIR = str(cache_dir)
        core_kernels.enable_caches()

        decl_calls = 0
        orig_decls = core_kernels.declarations

        def _counting_decls():
            nonlocal decl_calls
            decl_calls += 1
            return orig_decls()

        enable_calls = 0
        orig_enable = core_kernels.enable_caches

        def _counting_enable():
            nonlocal enable_calls
            enable_calls += 1
            return orig_enable()

        monkeypatch.setattr(core_kernels, "declarations", _counting_decls)
        monkeypatch.setattr(core_kernels, "enable_caches", _counting_enable)

        runtime.task_boundary()
        first_decl, first_enable = decl_calls, enable_calls
        for _ in range(50):
            runtime.task_boundary()
        assert decl_calls == first_decl
        assert enable_calls == first_enable

        # Changing CACHE_DIR invalidates the cached boundary.
        cache_dir2 = tmp_path / "nbcache2"
        cache_dir2.mkdir()
        numba.config.CACHE_DIR = str(cache_dir2)
        runtime.task_boundary()
        assert enable_calls == first_enable + 1
    finally:
        numba.config.CACHE_DIR = prev_dir
        core_kernels._CACHES_ENABLED = prev_enabled
        core_kernels._ENABLED_CACHE_DIR = prev_enabled_dir
        runtime._CACHED_BOUNDARY = None


# ---------------------------------------------------------------------------
# L-23: store/container.py fork-prefix index retention & Format-2 safety
# ---------------------------------------------------------------------------


def test_container_fork_retains_verified_prefix_and_catches_truncation_and_bitflip(tmp_path):
    """L-23: forked child skips re-CRCing committed prefix, rescans tail/truncation/replacement, keeps Format-2 safety."""
    ckpt = tmp_path / "fork.ckpt"
    code = f"""
import os, struct, zlib
from pathlib import Path
from haplotype_reconstruction.store import container

path = Path({str(ckpt)!r})
cf = container.CheckpointFile(path, name="c1", kind="contig")
assert container.CONTAINER_VERSION == 2
cf.put("r1", {{"v": b"A" * 4096}})
assert cf.get("r1")["v"] == b"A" * 4096
prefix_end = container._index(os.path.abspath(path)).end

# Append a second record before forking via a separate handle so tail scan can be checked,
# wait: fork first, then append in parent? Wait: check child does 0 pread < prefix_end!
r_fd, w_fd = os.pipe()
pid = os.fork()
if pid == 0:
    os.close(r_fd)
    # Append r2 in child is not needed; verify r1 read does 0 scans of < prefix_end.
    scan_starts = []
    orig_scan = container._scan
    def wrap_scan(index, fd, size, p):
        scan_starts.append((index.end, size))
        return orig_scan(index, fd, size, p)
    container._scan = wrap_scan
    assert cf.get("r1")["v"] == b"A" * 4096
    assert scan_starts == [], f"unexpected rescan on unchanged fork prefix: {{scan_starts}}"
    # Verify lock is fresh (not held) and durable_end was reset to 0.
    idx = container._index(os.path.abspath(path))
    assert idx.durable_end == 0
    os.write(w_fd, b"OK")
    os.close(w_fd)
    os._exit(0)
os.close(w_fd)
msg = os.read(r_fd, 64)
os.close(r_fd)
_, status = os.waitpid(pid, 0)
assert status == 0 and msg == b"OK", f"child1 failed: status={{status}} msg={{msg!r}}"

# Now append r2 in parent, wait — test direct _forget_indexes after appending on disk via another file:
container._forget_indexes()
scan_starts = []
orig_scan = container._scan
def wrap_scan(index, fd, size, p):
    scan_starts.append((index.end, size))
    return orig_scan(index, fd, size, p)
container._scan = wrap_scan
# Append r2 in a new subprocess so parent's retained prefix_end is strictly < new size.
cf2_data = path.read_bytes()
container._scan = orig_scan
cf.put("r2", {{"v": b"B" * 4096}})
full_data = path.read_bytes()
# Reset file to prefix, rebuild index, simulate fork, then write full_data to same path via open r+b.
container.forget_index(path)
path.write_bytes(cf2_data)
assert cf.get("r1")["v"] == b"A" * 4096
container._forget_indexes()
with open(path, "ab") as fh:
    fh.write(full_data[len(cf2_data):])
container._scan = wrap_scan
assert cf.get("r2")["v"] == b"B" * 4096
assert scan_starts == [(prefix_end, len(full_data))], f"expected incremental tail scan from {{prefix_end}}, got {{scan_starts}}"
container._scan = orig_scan

# Truncation below indexed_end after fork triggers full rescan from 0.
container._forget_indexes()
with open(path, "r+b") as fh:
    fh.truncate(prefix_end // 2)
container._scan = wrap_scan
scan_starts.clear()
assert not cf.has("r1")
assert scan_starts and scan_starts[0][0] == 0, f"expected rescan from 0 after truncation, got {{scan_starts}}"
container._scan = orig_scan

# Replacement with a new container (new file_identity) resets index after fork.
path.unlink()
container.forget_index(path)
cf.put("r1", {{"v": b"X" * 128}})
container._forget_indexes()
other = path.with_name("other.ckpt")
container.CheckpointFile(other, name="c1", kind="contig").put("r1", {{"v": b"Y" * 128}})
path.write_bytes(other.read_bytes())  # preserve inode, swap file_identity
assert cf.get("r1")["v"] == b"Y" * 128

# Format-2 bitflip in payload is still caught on fresh open.
raw = bytearray(path.read_bytes())
raw[-40] ^= 0x01
bad = path.with_name("bad.ckpt")
bad.write_bytes(bytes(raw))
try:
    container.CheckpointFile(bad, name="c1", kind="contig").get("r1")
except Exception:
    pass
else:
    raise AssertionError("Format-2 payload bitflip was not detected")
print("FORK_ALL_OK")
"""
    env = dict(os.environ, PYTHONPATH=str(Path.cwd()), NUMBA_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, "-P", "-c", code], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0 and "FORK_ALL_OK" in proc.stdout, (
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert CONTAINER_VERSION == 2


# ---------------------------------------------------------------------------
# L-02: store/slices.py cached-chunk-first gather & gather_many
# ---------------------------------------------------------------------------


def test_slices_gather_cached_chunk_first_and_gather_many(tmp_path, monkeypatch):
    """L-02: _sample_ranges cuts chunk misses vs naive LRU order; gather_many reads in one pass with owndata=True."""
    monkeypatch.setattr(codec, "_CHUNK_BYTES", 256)
    monkeypatch.setattr(slices, "CACHE_BYTES", 512)  # holds 2 of 4 chunks (64 bytes/row * 16 rows = 1024 bytes)
    arr = np.arange(16 * 16, dtype=np.int32).reshape(16, 16)
    cf = CheckpointFile(tmp_path / "win.ckpt", name="c1", kind="contig")
    digest = "b" * 64
    publish(cf, "obs", digest, {"counts": arr})

    with open_windows(cf, "obs", digest, ("counts",)) as wins:
        w = wins["counts"]
        reader = w.reader
        misses = 0
        orig_decompress = codec._decompress_into

        def _count_decompress(*args, **kwargs):
            nonlocal misses
            misses += 1
            return orig_decompress(*args, **kwargs)

        monkeypatch.setattr(codec, "_decompress_into", _count_decompress)
        # 4 sequential sweeps across all 16 rows with 4 chunks and a 2-chunk LRU cache:
        # naive forward order hits 0% (16 misses); cached-chunk-first reuses 2 resident chunks per sweep (10 misses).
        for col in range(0, 16, 4):
            got = w.gather(slice(0, 16), slice(col, col + 4))
            assert_array_equal(got, arr[:, col : col + 4])  # exact integer stored/read-back equality
        assert reader.cache_bytes <= slices.CACHE_BYTES
        assert misses <= 10, f"expected cached-chunk-first to beat naive 16-miss LRU, got {misses}"

        # gather_many matches individual gathers and every returned array owns its storage.
        groups = [slice(0, 4), np.array([15, 2, 2, 7], dtype=np.int64), slice(8, 12)]
        many = w.gather_many(slice(2, 10), groups)
        assert len(many) == 3
        for part, grp in zip(many, groups, strict=True):
            assert part.flags.c_contiguous and part.flags.owndata
            assert_array_equal(part, arr[2:10][:, grp])  # exact integer stored/read-back equality


# ---------------------------------------------------------------------------
# SL-10: core/random.py:128 O(1) spawn_key bit-identity
# ---------------------------------------------------------------------------


def test_random_founders_stream_bit_identical_to_spawn():
    """SL-10: SeedSequence(..., spawn_key=(index,)) is bit-identical to spawn(index + 1)[index] for index=0..200."""
    for seed, indices in ((42, range(201)), (0, (0, 1, 17, 200)), (2**63 - 1, (0, 5, 63, 200))):
        for index in indices:
            got_rng = core_random.stream("simulation.founders", seed=seed, index=index)
            ref_seq = np.random.SeedSequence([seed, 2_000_000]).spawn(index + 1)[index]
            ref_rng = np.random.default_rng(ref_seq)
            # Exact integer bit-identity holds by NumPy SeedSequence.spawn_key construction.
            assert_array_equal(
                got_rng.integers(0, 2**63, size=8, dtype=np.int64),
                ref_rng.integers(0, 2**63, size=8, dtype=np.int64),
            )
    with pytest.raises((TypeError, AttributeError)):
        core_random.stream("simulation.founders", seed=42, index=1.9)  # type: ignore[arg-type]


def test_adv_engine_ws_trie_exact_and_resolve_results_id_reuse_and_packed_call_holders():
    """Regression tests for ADV-ENGINE P0 #1 (_group_holders), P1 #6 (_WsTrie), and P1 #8 (resolve_results)."""
    import random
    from collections.abc import Mapping

    from haplotype_reconstruction.engine.graph import resolve_results
    from haplotype_reconstruction.engine.scheduler import _WsTrie

    # P1 #6: _WsTrie exact parity against dict reference on random adds/removes including 1-byte neighbors & _WS_MAX.
    rng = random.Random(123)
    trie = _WsTrie()
    ref: dict[int, list[int]] = {}
    pool = [1, 2, 3, (1 << 30) - 1, 1 << 30, (1 << 30) + 1, (1 << 30) + 2, (1 << 62) - 1] + [
        rng.randint(1, 1 << 50) for _ in range(80)
    ]
    live: list[tuple[int, int]] = []
    for _ in range(400):
        if live and rng.random() < 0.45:
            idx = rng.randrange(len(live))
            ws, dem = live.pop(idx)
            trie.add(ws, -1, -dem)
            ref[ws][0] -= 1
            ref[ws][1] -= dem
            if ref[ws][0] == 0:
                del ref[ws]
        else:
            ws = rng.choice(pool)
            dem = rng.randint(1, 32)
            live.append((ws, dem))
            trie.add(ws, 1, dem)
            pair = ref.setdefault(ws, [0, 0])
            pair[0] += 1
            pair[1] += dem
        assert bool(trie) == bool(ref)
        assert trie.max_key() == (max(ref) if ref else 0)
        for hr in (0, 1, 1 << 30, (1 << 30) + 1, rng.choice(pool), (1 << 62)):
            want_c = sum(v[0] for k, v in ref.items() if k >= hr)
            want_d = sum(v[1] for k, v in ref.items() if k >= hr)
            assert trie.sum_ge(hr) == (want_c, want_d)

    # P1 #8: resolve_results keeps source alive (no id() reuse on ephemeral Mapping values) & avoids aliasing lists.
    class EphemeralMap(Mapping):
        def __iter__(self):
            return iter(("a", "b", "c", "d"))

        def __len__(self):
            return 4

        def __getitem__(self, k):
            return [k, 1, 2]

    out_map = resolve_results(EphemeralMap(), {})
    assert out_map == {"a": ["a", 1, 2], "b": ["b", 1, 2], "c": ["c", 1, 2], "d": ["d", 1, 2]}
    shared_list = [1, 2]
    pair_out = resolve_results((shared_list, shared_list), {})
    assert pair_out[0] == [1, 2] and pair_out[1] == [1, 2] and pair_out[0] is not pair_out[1]

    # P0 #1: _ArrayTransport._group_holders keys by id(ref), so equal distinct PackedCalls never collide.
    import gc

    from haplotype_reconstruction.engine.graph import Expansion, PackedCall, Task, TaskKey
    from haplotype_reconstruction.engine.workers import _ArrayTransport, _PackedReply

    transport = _ArrayTransport()
    released: list[str] = []
    held_objs: dict[str, list[weakref.ref]] = {"s1": [], "s2": []}

    import weakref

    def fake_hold(name, owner):
        def _cb(_r, n=name):
            released.append(n)

        held_objs[name].append(weakref.ref(owner, _cb))

    transport.hold = fake_hold  # type: ignore[method-assign]
    p1 = PackedCall(b"x", ("s1", "s2"), (), ())
    p2 = PackedCall(b"x", ("s1", "s2"), (), ())
    assert p1 == p2 and p1 is not p2
    t1 = Task(TaskKey("s", "1"), int, (p1,))
    t2 = Task(TaskKey("s", "2"), int, (p2,))
    tg = Task(TaskKey("s", "g"), int, ())
    holder = [Expansion((t1, t2), tg)]

    class _FakeReply(_PackedReply):
        def load(self, _tr, *, adopted=None):  # type: ignore[override]
            return type("R", (), {"value": holder[0]})()

    reply = _PackedReply.__new__(_FakeReply)
    transport.receive(reply)
    holder[0] = Expansion((t2,), tg)
    del reply, _FakeReply, p1, t1
    gc.collect()
    assert released == []  # p2 is still alive -> segments MUST stay held!
    holder.clear()
    del p2, t2, tg
    gc.collect()
    assert sorted(released) == ["s1", "s2"]
