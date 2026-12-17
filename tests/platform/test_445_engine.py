"""Regression tests for v4.45.0 engine fixes, RAM/PSS accounting, speedups and startup cache invalidation."""

from __future__ import annotations

import atexit
import gc
import io
import json
import mmap
import multiprocessing as mp
import os
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.core.immutable import declare_immutable
from haplotype_reconstruction.engine import (
    cpu,
    graph,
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
from haplotype_reconstruction.engine.graph import (
    Expansion,
    ResourceRequest,
    ResultRef,
    Task,
    TaskKey,
    dependency_order,
    resolve_results,
)
from haplotype_reconstruction.engine.lanes import LaneAuthority
from haplotype_reconstruction.engine.workers import (
    WorkerGroup,
    WorkerReply,
    _ArrayTransport,
    _WorkerHandle,
)
from tests.methods.execution._builders import fresh_python, result_of
from tests.methods.execution._worker_tasks import echo

# ---------------------------------------------------------------------------
# Module-level worker helpers for forkserver subprocess tests
# ---------------------------------------------------------------------------

_LEAKED_BUFFER: list[np.ndarray] = []


def _return_large_transient(nbytes: int) -> tuple[int, np.ndarray]:
    """Allocate and return a large read-only array without retaining it in worker globals."""
    arr = np.full(nbytes // 8, 7, dtype=np.int64)
    arr.flags.writeable = False
    return os.getpid(), arr


def _leak_large_global(nbytes: int) -> int:
    """Intentionally retain a large private array in a worker global to trigger genuine recycling."""
    arr = np.ones(nbytes // 8, dtype=np.int64)
    _LEAKED_BUFFER.append(arr)
    return os.getpid()


def _raise_unpicklable_error() -> None:
    """Raise a dynamically-created local exception class that pickle cannot serialize."""

    class _LocalUnpicklableError(ValueError):
        pass

    raise _LocalUnpicklableError("root-cause-unpicklable-445")


def _defer_once_and_read(marker_path: str, upstream_value: int) -> object:
    """Defer on first attempt while reading an upstream sibling result, then return it on retry."""
    marker = Path(marker_path)
    if not marker.exists():
        marker.write_text("deferred\n")
        return Deferred("retry-after-sibling-gather")
    return int(upstream_value) + 100


def _expand_sibling_and_consumer(marker_path: str) -> Expansion:
    """Expand an inner sub-expansion whose gather runs while a sibling consumer is running and defers."""
    k_leaf = TaskKey("t", "leaf", "c1")
    k_inner = TaskKey("t", "inner", "c1")
    k_consumer = TaskKey("t", "consumer", "c1")
    k_root_gather = TaskKey("t", "root_gather", "c1")
    return Expansion(
        subtasks=(
            Task(k_leaf, echo, (42,)),
            Task(k_inner, _inner_expand, (ResultRef(k_leaf),), depends_on=(k_leaf,)),
            Task(k_consumer, _defer_once_and_read, (marker_path, ResultRef(k_leaf)), depends_on=(k_leaf,)),
        ),
        gather=Task(
            k_root_gather,
            _pair_tuple,
            (ResultRef(k_inner), ResultRef(k_consumer)),
            depends_on=(k_inner, k_consumer),
        ),
    )


def _inner_expand(val: int) -> Expansion:
    k_sub = TaskKey("t", "inner_sub", "c1")
    k_g = TaskKey("t", "inner_gather", "c1")
    return Expansion(
        subtasks=(Task(k_sub, echo, (val + 1,)),),
        gather=Task(k_g, echo, (ResultRef(k_sub),), depends_on=(k_sub,)),
    )


def _pair_tuple(a, b):
    return (a, b)


def _hold_shared_child(q, ev, shared_ref):
    h, view = workers.attach_shared_array(shared_ref)
    _ = int(view[::512].sum())
    q.put(os.getpid())
    ev.wait(timeout=15.0)
    del view
    h.close()


# ---------------------------------------------------------------------------
# A03: Lanes, CPU authority, ThreadMaps, Graph & Scheduler
# ---------------------------------------------------------------------------


def test_a03_01_floor_rollback_livelock_persists_pending_floor(tmp_path, monkeypatch):
    """Pending floor reservations survive across passes so a min_cores=6 task overlaps instead of starving."""
    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=8))
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: 8)
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (10, 1000, 990))

    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    try:
        ctx = mp.get_context("fork")
        authority = LaneAuthority(ctx, cores=8, lanes=2, processes=4, chains=())
        k0 = TaskKey("s", "t0", "c0")
        k1 = TaskKey("s", "t1", "c1")
        t0 = Task(k0, echo, (1,), affinity="c0", resources=ResourceRequest(1, 8))
        t1 = Task(k1, echo, (2,), affinity="c1", resources=ResourceRequest(6, 8))
        run = scheduler._GraphRun(
            tasks=(t0, t1),
            cores=8,
            in_process=False,
            max_workers=4,
            initial_results=None,
            priorities=None,
            serial_order=(),
            contig_lanes=2,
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
        fake_handles = [_WorkerHandle(SimpleNamespace(pid=i + 1, exitcode=None), None, 1, ready=True) for i in range(4)]
        run.group = SimpleNamespace(
            authority=authority,
            handles=fake_handles,
            affinities={"c0": 0},
            free_worker=lambda aff, res=(), own=(): next(
                (i for i, h in enumerate(fake_handles) if h.ready and h.busy is None), None
            ),
            pin=lambda aff, w: None,
            claim=lambda w, k: setattr(fake_handles[w], "busy", k),
            send=lambda *a, **kw: None,
            release_idle=lambda: None,
        )
        # Simulate c0 running on lane 0 holding 6 CPUs while c1 (min_cores=6) awaits shrink.
        lane0 = authority.acquire("c0", minimum=1)
        assert lane0 == 0
        authority.state.claims[0] = 6
        authority.state.held[0] = 6
        authority.groups[0].claimed.get_obj().value = 6
        authority.groups[0].active.get_obj().value = 1
        authority.groups[0].total.get_obj().value = 6
        fake_handles[0].busy = k0
        run.pending.remove(k0)
        run.running[k0] = 0
        run.assigned_lanes[k0] = 0
        run._queue_dirty = True

        ready = run.ready_tasks()
        assert ready == [k1]
        run.refresh_lanes(ready)
        assert run._pending_floors.get("c1") == 6
        assert int(authority.state.floors[authority.owners["c1"]]) == 6

        # Even if dispatch_pass cannot immediately admit k1 (c0 still holds 6 CPUs), the floor stays at 6!
        dispatched, _ = run.dispatch_pass(ready)
        assert not dispatched
        assert int(authority.state.floors[authority.owners["c1"]]) == 6

        # Once c0 shrinks to 2 held CPUs, c1 immediately acquires 6 CPUs and dispatches alongside c0!
        authority.state.held[0] = 2
        authority.groups[0].claimed.get_obj().value = 2
        run.refresh_lanes(ready)
        dispatched, _ = run.dispatch_pass(ready)
        assert dispatched
        assert k1 in run.running
        assert int(authority.state.claims[authority.owners["c1"]]) >= 6
    finally:
        for tok in run.requests.values():
            tok.release()
        gov.close()


def test_a03_02_lane_lease_and_acquire_no_double_count():
    """LaneLease._grow_locked and LaneAuthority.acquire never double-count held > claims."""
    ctx = mp.get_context("fork")
    authority = LaneAuthority(ctx, cores=8, lanes=2, processes=4, chains=())
    lane0 = authority.acquire("c0", minimum=2)
    lane1 = authority.acquire("c1", minimum=2)
    assert (lane0, lane1) == (0, 1)
    # Simulate lane 0 shrunk claim to 2 while workers still hold 5 CPUs; free = 8 - (5 + 2) = 1.
    with authority.state.lock:
        authority.state.claims[0] = 2
        authority.state.held[0] = 5
        authority.state.claims[1] = 2
        authority.state.held[1] = 2
        assert authority.state.free() == 1
        # Max available to lane 0 is max(2, 5) + 1 = 6, NEVER 2 + 5 + 1 = 8!
        claimed, total = authority.seats[0]._grow_locked(5)
        assert total <= 6
        assert claimed <= 6
        assert int(authority.state.claims[0]) + int(authority.state.claims[1]) <= 8

    # Lane 1 requesting minimum=4 while lane 0 actively holds 5 CPUs (only 2 + 1 = 3 available) must NOT succeed.
    authority.groups[0].claimed.get_obj().value = 5
    authority.groups[0].active.get_obj().value = 1
    with authority.state.lock:
        authority.state.claims[0] = 2
        authority.state.held[0] = 5
        authority.state.claims[1] = 2
        authority.state.held[1] = 2
    assert authority.acquire("c1", minimum=4) is None


def test_a03_03_release_consumed_preserves_running_refs_on_deferred_retry(tmp_path):
    """release_consumed preserves results referenced by still-running tasks that later defer and retry."""
    marker = tmp_path / "defer.flag"
    code = f"""
        import json
        from haplotype_reconstruction.engine import scheduler
        from haplotype_reconstruction.engine.graph import Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.runtime import start
        from tests.platform.test_445_engine import _expand_sibling_and_consumer

        scheduler.POLL_SECONDS = 0.01
        start(2)
        root = TaskKey("t", "root", "c1")
        result = run_graph([Task(root, _expand_sibling_and_consumer, ({str(marker)!r},))], cores=2, in_process=False)
        print("RESULT " + json.dumps(list(result[root])))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=20))
    assert out == [43, 142]


def test_a03_04_capped_threads_task_budget_and_one_thread_map_fast_path():
    """capped_threads handles TaskBudget and one_thread_map releases excess CPUs for 1-item lists."""
    ctx = mp.get_context("fork")
    counters = cpu.PoolCounters(ctx, total=4, processes=2)
    seat = cpu.PoolSeat(counters)
    seat.begin_task(1)
    cpu.set_pool_seat(seat)
    try:
        budget = cpu.TaskBudget(cpu.PoolShareBudget(), 1, 4)
        assert budget.threads() == 4
        assert cpu.read_counter(counters.claimed) == 4
        with cpu.budget_context(budget):
            assert cpu.capped_threads(budget, 1) == 1
            assert cpu.read_counter(counters.claimed) == 1
            assert budget.threads() == 4
            assert cpu.read_counter(counters.claimed) == 4

            # Single-item one_thread_map runs on caller thread with claim narrowed to 1, then restores.
            caller_tid = threading.get_ident()
            observed: list[tuple[int, int]] = []

            def single_work(x: int) -> int:
                observed.append((threading.get_ident(), cpu.read_counter(counters.claimed)))
                return x * 3

            assert threadmaps.one_thread_map(budget, single_work, [7], "single") == [21]
            assert observed == [(caller_tid, 1)]
            assert cpu.read_counter(counters.claimed) == 4
            assert threadmaps.one_thread_map(budget, single_work, [], "empty") == []
    finally:
        seat.end_task()
        cpu.set_pool_seat(None)


def test_a03_05_count_arrivals_bounded_by_lane_allowance(tmp_path, monkeypatch):
    """count_arrivals does not count queued tasks on an already-full lane into arriving()."""
    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=4))
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: 4)
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (10, 1000, 990))

    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    try:
        ctx = mp.get_context("fork")
        authority = LaneAuthority(ctx, cores=4, lanes=2, processes=4, chains=())
        tasks = [
            Task(TaskKey("s", f"b{i}", "c0"), echo, (i,), affinity="c0", resources=ResourceRequest(1, 2))
            for i in range(6)
        ]
        run = scheduler._GraphRun(
            tasks=tuple(tasks),
            cores=4,
            in_process=False,
            max_workers=4,
            initial_results=None,
            priorities=None,
            serial_order=(),
            contig_lanes=2,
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
        lane0 = authority.acquire("c0", minimum=2)
        authority.groups[lane0].total.get_obj().value = 2
        authority.state.floors[lane0] = 2
        fake_handles = [
            _WorkerHandle(
                SimpleNamespace(pid=i + 1, exitcode=None), None, 1, busy=tasks[i].key if i < 2 else None, ready=True
            )
            for i in range(4)
        ]
        run.group = SimpleNamespace(authority=authority, handles=fake_handles, affinities={})
        # Lane 0 already has load == 2 == lane_total; remaining 4 ready tasks must NOT inflate arriving().
        run.count_arrivals(
            ready=[t.key for t in tasks[2:]],
            sends=[],
            refused=set(),
            running_cores=2,
            lane_load={lane0: 2},
        )
        assert authority.groups[lane0].arriving() == 0
        assert run.expected == {}
    finally:
        gov.close()


def test_a03_06_clamped_reserved_does_not_deadlock_begin_task():
    """Shrinking lane total while a straggler reserved CPUs clamps effective_reserved and wakes waiters."""
    ctx = mp.get_context("fork")
    counters = cpu.PoolCounters(ctx, total=16, processes=4)
    seat1 = cpu.PoolSeat(counters)
    seat_other = cpu.PoolSeat(counters)
    seat2 = cpu.PoolSeat(counters)
    seat1.begin_task(1)
    # Occupy remaining 15 CPUs so seat1.widen(6) cannot grab free CPUs and must reserve 5 CPUs.
    seat_other.begin_task(15)
    seat1.widen(6)
    assert seat1.reserved == 5
    seat_other.end_task()
    # Shrink lane total from 16 to 4 while seat1 still holds reserved=5.
    counters.set_total(4)
    assert counters.effective_reserved() == 2
    assert seat1.widen(6) == 2

    # Second task with min_cores=1 must enter begin_task immediately without deadlocking!
    entered = threading.Event()

    def run_second():
        seat2.begin_task(1)
        entered.set()
        seat2.end_task()

    worker_thread = threading.Thread(target=run_second, daemon=True)
    worker_thread.start()
    try:
        assert entered.wait(timeout=2.0), "begin_task deadlocked on stale reservation after total shrink"
    finally:
        seat1.end_task()
        worker_thread.join(timeout=2.0)


def test_a03_07_15_16_startup_gate_and_dead_cpu_apis_retired():
    """Legacy startup-gate mp.Values and dead phase()/wants attributes are retired; mixed batches borrow freely."""
    ctx = mp.get_context("fork")
    counters = cpu.PoolCounters(ctx, total=4, processes=2)
    for retired_attr in ("started", "participants", "generation", "task_count"):
        assert not hasattr(counters, retired_attr)
    assert not hasattr(cpu.CpuBudget, "phase")
    assert not hasattr(cpu.ThreadSlots(2, cpu.FixedBudget(2)), "wants")

    # A single min_cores=1 task immediately borrows all 4 CPUs with zero startup-gate stall.
    seat = cpu.PoolSeat(counters)
    seat.begin_task(1)
    try:
        assert seat.share(4) == 4
    finally:
        seat.end_task()


def test_a03_08_pool_share_budget_current_live_and_picklable():
    """PoolShareBudget.current() reflects live seat.claimed and pickles that live allowance."""
    import pickle

    ctx = mp.get_context("fork")
    counters = cpu.PoolCounters(ctx, total=4, processes=2)
    seat = cpu.PoolSeat(counters)
    budget = cpu.PoolShareBudget()
    assert budget.current() == 1
    seat.begin_task(1)
    cpu.set_pool_seat(seat)
    try:
        assert seat.share(4) == 4
        assert budget.current() == 4
        # Pickling freezes the live allowance (4, not stale 1!).
        assert pickle.loads(pickle.dumps(budget)).threads() == 4
    finally:
        seat.end_task()
        cpu.set_pool_seat(None)


def test_a03_09_thread_team_cap_with_default_and_no_exception_masking(monkeypatch):
    """thread_team(cap=2, default=4) respects cap and finally: never masks a body exception."""
    recorded: list[int] = []
    monkeypatch.setattr(cpu, "_set_team", lambda n: (recorded.append(int(n)), int(n))[1])

    with cpu.thread_team(cap=2, default=4) as active:
        assert active == 2
    assert recorded[0] == 2

    class _FailingBudget(cpu.CpuBudget):
        def __init__(self) -> None:
            self.calls = 0

        def threads(self) -> int:
            self.calls += 1
            if self.calls == 1:
                return 2
            raise cpu.CancelledError("cancelled")

        def current(self) -> int:
            return 2

    failing = _FailingBudget()
    with cpu.budget_context(failing):
        with pytest.raises(ValueError, match="body-error-preserved"):
            with cpu.thread_team(2):
                raise ValueError("body-error-preserved")
    # finally: must NOT call failing.threads() again!
    assert failing.calls == 0


def test_a03_10_priorities_copied_and_inherited_by_expansions(tmp_path, monkeypatch):
    """Caller priorities dict is copied, affinity-free tasks keep priority, and expanded children inherit it."""
    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=2))
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: 2)
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (10, 1000, 990))

    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    try:
        k_high = TaskKey("s", "high", "c0")
        k_low = TaskKey("s", "low", "c1")
        caller_prio = {k_high: 50.0, k_low: 1.0}
        run = scheduler._GraphRun(
            tasks=(Task(k_low, echo, (1,)), Task(k_high, echo, (2,))),
            cores=2,
            in_process=True,
            max_workers=1,
            initial_results=None,
            priorities=caller_prio,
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
        assert run.ready_tasks()[0] == k_high
        # Mutating caller dict afterwards does not affect scheduler.
        caller_prio[k_low] = 999.0
        assert run.priorities[k_low] == 1.0
    finally:
        gov.close()


def test_a03_11_graph_and_lanes_edge_cases():
    """minimum_teams skips width=1; dependency_order rejects NaN/inf cost; _references handles cycles; NamedTuple preserved."""
    # Task 0 has width=1 and non-critical cost > allowance (15 > 12.5); old code broke early before teaming Task 1!
    costs = [15.0, 10.0, *([1.0] * 75)]
    widths = [1, 4, *([1] * 75)]
    teams = lanes.minimum_teams(costs=costs, widths=widths, cores=4)
    assert teams[0] == 1 and teams[1] == 2

    # dependency_order rejects NaN / inf cost.
    for bad_cost in (float("nan"), float("inf"), -1.0):
        with pytest.raises(SettingsError, match="nonnegative"):
            dependency_order([Task(TaskKey("s", "u"), echo, (1,), resources=ResourceRequest(1, 1, cost=bad_cost))])

    # _references handles cyclic list without RecursionError.
    k = TaskKey("s", "x")
    cyclic: list[object] = [ResultRef(k)]
    cyclic.append(cyclic)
    assert tuple(graph._references(cyclic)) == (k,)

    # resolve_results preserves NamedTuple subclass.
    class _Pair(NamedTuple):
        first: int
        second: str

    resolved = resolve_results(_Pair(ResultRef(k), "ok"), {k: 99})
    assert isinstance(resolved, _Pair)
    assert resolved == _Pair(99, "ok")


def test_a03_12_kahn_ready_tasks_3000_blocks_fast_and_exact(tmp_path, monkeypatch):
    """Kahn + incremental ready queue preserves exact order and runs 3,000 blocks well under 0.5 s."""
    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=4))
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: 4)
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (10, 1000, 990))

    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    try:
        n = 3000
        tasks = []
        for i in range(n):
            k = TaskKey("discover", f"b{i:04d}", "c1")
            deps = (TaskKey("discover", f"b{i - 1:04d}", "c1"),) if i > 0 and i % 10 != 0 else ()
            tasks.append(Task(k, echo, (i,), depends_on=deps, resources=ResourceRequest(1, 1, cost=float(n - i))))
        run = scheduler._GraphRun(
            tasks=tuple(tasks),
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
        t0 = time.perf_counter()
        completed_count = 0
        while run.pending:
            ready = run.ready_tasks()
            assert ready
            head = ready[0]
            # Verify every dependency of head is satisfied.
            assert all(dep in run.results for dep in run.indexed[head].depends_on)
            run.pending.remove(head)
            run._ready_set.discard(head)
            run._ready_sorted.pop(0)
            run._ready_order_keys.pop(0)
            run.results[head] = completed_count
            run._unlock_result(head)
            completed_count += 1
        elapsed = time.perf_counter() - t0
        assert completed_count == n
        assert elapsed < 0.5, f"Kahn ready_tasks took {elapsed:.3f}s for {n} tasks"
    finally:
        gov.close()


def test_a03_13_elastic_lane_expansion_for_narrow_tasks(tmp_path, monkeypatch):
    """Elastic lane cap expands >2 lanes for narrow tasks while respecting explicit contig_lanes and serial_order."""
    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=16))
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: 16)
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (100, 10000, 9900))

    gov = memory.MemoryGovernor.create(memory_limit=10000, diagnostic_directory=tmp_path)
    try:
        tasks = tuple(
            Task(TaskKey("evidence", "scan", f"c{i}"), echo, (i,), affinity=f"c{i}", resources=ResourceRequest(1, 1))
            for i in range(8)
        )
        # Default (contig_lanes=None): expands beyond 2 lanes for narrow max_cores=1 tasks.
        run_auto = scheduler._GraphRun(
            tasks=tasks,
            cores=16,
            in_process=False,
            max_workers=8,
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
        assert run_auto.prepare()
        assert run_auto._max_lanes >= 8
        ready = run_auto.ready_tasks()
        assert run_auto._effective_lane_cap(ready, set()) >= 8

        # Explicit contig_lanes=2 stays strictly capped at 2.
        run_fixed = scheduler._GraphRun(
            tasks=tasks,
            cores=16,
            in_process=False,
            max_workers=8,
            initial_results=None,
            priorities=None,
            serial_order=(),
            contig_lanes=2,
            recycle_bytes=None,
            governor=gov,
            on_task=None,
            preload=(),
            chains=(),
            dynamic=True,
            _session=None,
            retain_intermediates=False,
        )
        assert run_fixed.prepare()
        assert run_fixed._max_lanes == 2
        assert run_fixed._effective_lane_cap(run_fixed.ready_tasks(), set()) == 2

        # serial_order stays strictly at 1.
        run_serial = scheduler._GraphRun(
            tasks=tasks,
            cores=16,
            in_process=False,
            max_workers=8,
            initial_results=None,
            priorities=None,
            serial_order=("c0", "c1"),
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
        assert run_serial.prepare()
        assert run_serial._effective_lane_cap(run_serial.ready_tasks(), set()) == 1
    finally:
        gov.close()


def test_a03_14_thread_slots_work_conserving_and_fast_wakeup():
    """ThreadSlots borrows idle peer capacity and wakes waiters via event when a peer finishes."""
    slots = cpu.ThreadSlots(workers=2, budget=cpu.FixedBudget(4))
    slots.publish()
    assert slots.admit(0)
    assert slots.admit(1)
    # Task 1 declares it only needs 1 CPU via claim(1), so task 0 borrows the remaining 3 CPUs!
    b0 = cpu.SlotBudget(slots, 0)
    b1 = cpu.SlotBudget(slots, 1)
    assert b1.claim(1) == 1
    assert b0.threads() == 3
    slots.event.clear()
    slots.finish(1)
    assert slots.event.is_set()
    assert b0.threads() == 4


# ---------------------------------------------------------------------------
# A04 & A36: PSS Memory, Structured Dtypes, Cache, Workers, Watchdog, Startup, Records
# ---------------------------------------------------------------------------


def test_a04_01_process_tree_rss_uses_pss_no_shm_overcount(tmp_path, monkeypatch):
    """_process_tree_rss_bytes sums PSS from smaps_rollup so shared /dev/shm pages are not multiplied N-fold."""
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    seg_bytes = 24 << 20
    handle, ref, arr = workers.empty_shared_array((seg_bytes // 8,), np.int64)
    arr[:] = 1
    children = []
    ctx = mp.get_context("spawn")
    ready_q: mp.Queue = ctx.Queue()
    stop_ev = ctx.Event()

    try:
        for _ in range(3):
            p = ctx.Process(target=_hold_shared_child, args=(ready_q, stop_ev, ref))
            p.start()
            children.append(p)
        for _ in range(3):
            ready_q.get(timeout=15.0)

        gov = memory.MemoryGovernor.create(diagnostic_directory=tmp_path)
        prev = memory.current_governor()
        memory.set_governor(gov)
        try:
            pss_total = runtime._process_tree_rss_bytes()
            # Compare against naive VmRSS sum across the same 4 processes.
            page = os.sysconf("SC_PAGE_SIZE")
            pids = [os.getpid(), *(p.pid for p in children)]
            rss_sum = sum(int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * page for pid in pids)
            assert pss_total is not None
            # 4 processes sharing 24 MiB: naive VmRSS counts 4x24=96 MiB, PSS counts ~1x24 MiB -> >40 MiB lower!
            assert rss_sum - pss_total > 40 << 20, f"expected PSS ({pss_total}) << VmRSS sum ({rss_sum})"
        finally:
            memory.set_governor(prev)
            gov.close()

        # Verify fallback to statm VmRSS when smaps_rollup raises OSError.
        real_open = open

        def _deny_smaps(path, *args, **kwargs):
            if str(path).endswith("/smaps_rollup"):
                raise PermissionError("simulated")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr("builtins.open", _deny_smaps)
        fallback = runtime._process_pss_bytes(os.getpid(), os.sysconf("SC_PAGE_SIZE"))
        assert fallback is not None and fallback > 0
    finally:
        stop_ev.set()
        for p in children:
            p.join(timeout=5.0)
        del arr
        workers.close_shared_memory([handle], unlink=True)


def test_a04_02_structured_dtype_rejected_instead_of_void_corruption():
    """Structured dtypes raise TypeError in shared-memory APIs instead of silently corrupting to |V<n>."""
    dt = np.dtype([("a", "<i4"), ("b", "<f8")])
    arr = np.zeros(4, dtype=dt)
    with pytest.raises(TypeError, match="structured|non-plain"):
        workers.empty_shared_array((4,), dt)
    with pytest.raises(TypeError, match="structured|non-plain"):
        workers._shareable(arr)

    prev = workers._ACTIVE_AFFINITY
    workers._ACTIVE_AFFINITY = "aff-test"
    try:
        with pytest.raises(TypeError, match="structured|non-plain"):
            workers.share_value(arr, "bad-struct")
        with pytest.raises(TypeError, match="structured|non-plain"):
            workers.share_output((4,), dt, "bad-struct-out")
        # Ragged tuple of 1-D structured arrays falls back cleanly to ("value", ...) preserving exact dtype!
        ragged = (arr.copy(), arr[:2].copy())
        sv = workers.share_value(ragged, "ragged-struct")
        try:
            got = workers.call_shared(sv, lambda x: x)
            assert len(got) == 2 and got[0].dtype == dt and got[1].dtype == dt
        finally:
            workers.release_shared_value(sv)
    finally:
        workers._ACTIVE_AFFINITY = prev


def test_a04_03_cache_directory_prevents_double_nesting_and_live_prune(tmp_path):
    """Passing a stale nested <base>/<host>/<old_key> as base neither double-nests nor prunes the live cache."""
    import re
    import socket

    host = re.sub(r"[^A-Za-z0-9_.-]", "_", socket.gethostname())
    old_key = "0123456789abcdef01234567"
    cur_key = "fedcba9876543210fedcba98"
    stale_dir = tmp_path / host / old_key
    stale_dir.mkdir(parents=True)
    (stale_dir / "old.nbc").write_bytes(b"old")
    (tmp_path / host / ".lock").write_text("")

    resolved = kernels.cache_directory(cur_key, base=stale_dir)
    assert resolved == (tmp_path / host / cur_key)
    assert resolved.parent == (tmp_path / host)
    # Passing the live resolved directory itself again stays idempotent and keeps its files intact!
    (resolved / "live.nbc").write_bytes(b"live")
    resolved_again = kernels.cache_directory(cur_key, base=resolved)
    assert resolved_again == resolved
    assert (resolved / "live.nbc").read_bytes() == b"live"


def test_a04_04_13_worker_group_close_second_sigint_and_nonzero_exit(monkeypatch):
    """Second KeyboardInterrupt during WorkerGroup.close kills workers and unlinks /dev/shm; nonzero exit fails."""
    killed: list[int] = []
    closed_conns: list[str] = []
    unlinked: list[str] = []

    class _InterruptingProc:
        def __init__(self, pid: int, exitcode: int | None):
            self.pid = pid
            self.exitcode = exitcode
            self._joined_once = False

        def terminate(self):
            pass

        def kill(self):
            killed.append(self.pid)
            self.exitcode = -9

        def join(self, timeout=None):
            if not self._joined_once:
                self._joined_once = True
                raise KeyboardInterrupt("second-sigint")

    class _FakeConn:
        def __init__(self, name: str):
            self.name = name

        def send(self, msg):
            pass

        def poll(self, timeout=0):
            return False

        def close(self):
            closed_conns.append(self.name)

    monkeypatch.setattr(memory, "process_alive", lambda pid, started: pid not in killed)
    monkeypatch.setattr(workers, "_unlink_name", lambda name: unlinked.append(name))

    group = object.__new__(WorkerGroup)
    group.closed = False
    group.authority = SimpleNamespace(groups=())
    group.handles = [_WorkerHandle(_InterruptingProc(501, None), _FakeConn("c0"), started=1)]
    group.retiring = []
    group.shared = {0: {"hr-seg-orphan"}}
    group.traffic = {}
    group.transport = _ArrayTransport()
    group._prefixes = workers.tempfile.TemporaryDirectory()

    with pytest.raises(KeyboardInterrupt, match="second-sigint"):
        group.close(abort=True)
    assert killed == [501]
    assert closed_conns == ["c0"]
    assert unlinked == ["hr-seg-orphan"]
    assert group.transport.closed

    # A04-13: non-zero exitcode on an active worker during clean close(abort=False) raises RuntimeError.
    class _CrashedProc:
        pid = 602
        exitcode = 139

        def join(self, timeout=None):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(memory, "process_alive", lambda pid, started: False)
    group2 = object.__new__(WorkerGroup)
    group2.closed = False
    group2.authority = SimpleNamespace(groups=())
    group2.handles = [_WorkerHandle(_CrashedProc(), _FakeConn("c1"), started=1)]
    group2.retiring = []
    group2.shared = {}
    group2.traffic = {}
    group2.transport = _ArrayTransport()
    group2._prefixes = workers.tempfile.TemporaryDirectory()

    with pytest.raises(RuntimeError, match="worker 602 exited with status 139"):
        group2.close(abort=False)


def test_a04_05_unpicklable_exception_preserved_in_worker_and_isolated(tmp_path):
    """Unpicklable exceptions preserve class name & message in both _graph_worker and runtime.isolated()."""
    code = """
        import json
        from haplotype_reconstruction.engine.graph import Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.runtime import isolated, start
        from tests.platform.test_445_engine import _raise_unpicklable_error

        start(1)
        out = {}
        try:
            run_graph([Task(TaskKey("e", "u"), _raise_unpicklable_error)], cores=1, in_process=False)
        except Exception as exc:
            out["worker_type"] = type(exc).__name__
            out["worker_msg"] = str(exc)
        try:
            isolated(_raise_unpicklable_error)
        except Exception as exc:
            out["isolated_type"] = type(exc).__name__
            out["isolated_msg"] = str(exc)
        print("RESULT " + json.dumps(out))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=20))
    assert out["worker_type"] == "RuntimeError"
    assert "_LocalUnpicklableError" in out["worker_msg"]
    assert "root-cause-unpicklable-445" in out["worker_msg"]
    assert out["isolated_type"] == "RuntimeError"
    assert "_LocalUnpicklableError" in out["isolated_msg"]
    assert "root-cause-unpicklable-445" in out["isolated_msg"]


def test_a04_06_10_ledger_watchdog_fail_survives_bad_label_and_kills_descendants(tmp_path, monkeypatch):
    """LedgerWatchdog._fail never crashes with IndexError on OOB label and always signals verified descendants."""
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (10, 1000, 990))

    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    try:
        tok = gov.request(label="ok", outer=True)
        assert tok.poll()
        # Corrupt the token's label index beyond ledger.l bounds.
        gov._ledger.t_label[tok._slot] = 9999
        killed: list[tuple[int, int]] = []
        exited: list[int] = []
        monkeypatch.setattr(memory, "process_alive", lambda pid, started: True)
        monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append((pid, sig)))
        monkeypatch.setattr(os, "_exit", lambda code: exited.append(code))
        monkeypatch.setattr(time, "sleep", lambda _s: None)

        wd = object.__new__(memory.LedgerWatchdog)
        wd.governor = gov
        wd.pid = os.getpid()
        wd.diagnostic_directory = tmp_path
        fake_desc = (999999, 12345)
        processes = {
            (wd.pid, 1): {"pid": wd.pid, "started": 1, "parent": 0, "name": "coord", "state": "S", "cpu_seconds": 0.0},
            fake_desc: {
                "pid": fake_desc[0],
                "started": fake_desc[1],
                "parent": wd.pid,
                "name": "worker",
                "state": "S",
                "cpu_seconds": 0.0,
            },
        }
        # Must NOT raise IndexError, must write snapshot with fallback label, and must signal fake_desc!
        wd._fail(elapsed=120.0, cores=0.0, cpu=[], processes=processes)
        assert (fake_desc[0], signal.SIGTERM) in killed
        assert (fake_desc[0], signal.SIGKILL) in killed
        assert exited == [1]
        snaps = list(tmp_path.glob("memory-stall-*.json"))
        assert len(snaps) == 1
        snap_doc = json.loads(snaps[0].read_text())
        assert any(row["label"] == "label#9999" for row in snap_doc["tokens"])
        tok.release()
    finally:
        gov.close()


def test_a04_07_memory_governor_close_zero_fd_mmap_atexit_leaks(tmp_path, monkeypatch):
    """Repeated MemoryGovernor create()+close() leaks 0 FDs, 0 mmaps, 0 atexit hooks; dead admit/note removed."""
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (10, 1000, 990))

    assert not hasattr(memory, "admit")
    assert not hasattr(memory.MemoryGovernor, "note")

    def open_fds() -> int:
        return len(os.listdir("/proc/self/fd"))

    # Warm up one cycle so any one-time imports/resources settle.
    g0 = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    g0.close()
    gc.collect()
    fds_before = open_fds()
    atexit_before = atexit._ncallbacks()

    for _ in range(15):
        g = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
        tok = g.request(label="loop", outer=True)
        assert tok.poll()
        tok.release()
        g.close()
        assert g._ledger._closed
        assert g._ledger.map is None
        assert g._ledger.header_map is None
    gc.collect()
    assert open_fds() <= fds_before + 1
    assert atexit._ncallbacks() == atexit_before


def test_a04_08_startup_stat_cache_avoids_ast_walk_and_invalidates_on_py_edit(tmp_path, monkeypatch):
    """Package identity avoids AST parsing and immediately invalidates on .py/.toml edit, add, or delete."""
    import ast

    pkg = tmp_path / "fake_pkg"
    (pkg / "sub").mkdir(parents=True)
    mod_a = pkg / "__init__.py"
    mod_b = pkg / "sub" / "calc.py"
    cfg = pkg / "preset.toml"
    mod_a.write_text("X = 1\n")
    mod_b.write_text("def f():\n    return 1111\n")
    cfg.write_text("k = 1\n")

    # Verify zero AST parsing during _package_source_digest and _package_modules!
    ast_calls = 0
    real_parse = ast.parse

    def _count_ast(*args, **kwargs):
        nonlocal ast_calls
        ast_calls += 1
        return real_parse(*args, **kwargs)

    monkeypatch.setattr(ast, "parse", _count_ast)

    d1 = kernels._package_source_digest(pkg)
    m1 = kernels._package_modules(pkg)
    assert ast_calls == 0
    assert m1 == frozenset({"fake_pkg", "fake_pkg.sub.calc"})
    # Repeated call hits cache identically.
    assert kernels._package_source_digest(pkg) == d1
    assert kernels._package_modules(pkg) == m1
    assert ast_calls == 0

    # 1. Rapid same-length edit of a .py file MUST immediately invalidate digest!
    mod_b.write_text("def f():\n    return 2222\n")
    d2 = kernels._package_source_digest(pkg)
    assert d2 != d1, "same-length rapid edit of .py file failed to invalidate startup digest"

    # 2. Editing a .toml file MUST immediately invalidate digest!
    cfg.write_text("k = 2\n")
    d3 = kernels._package_source_digest(pkg)
    assert d3 != d2, "edit of .toml file failed to invalidate startup digest"

    # 3. Adding a new .py module MUST invalidate both digest and module set!
    mod_c = pkg / "sub" / "extra.py"
    mod_c.write_text("Y = 3\n")
    d4 = kernels._package_source_digest(pkg)
    m4 = kernels._package_modules(pkg)
    assert d4 != d3
    assert "fake_pkg.sub.extra" in m4

    # 4. Deleting a .py module MUST invalidate both digest and module set!
    mod_c.unlink()
    d5 = kernels._package_source_digest(pkg)
    m5 = kernels._package_modules(pkg)
    assert d5 != d4
    assert "fake_pkg.sub.extra" not in m5


def test_a04_14_failed_start_does_not_mutate_numba_cache_dir(tmp_path):
    """Failed runtime.start() against a mismatched running forkserver does not mutate NUMBA_CACHE_DIR."""
    code = f"""
        import json, os
        import numba
        from haplotype_reconstruction.engine import runtime
        from haplotype_reconstruction.core.errors import SettingsError

        runtime.start(1, cache_directory={str(tmp_path / "cache_a")!r})
        runtime.start_forkserver()
        env_before = os.environ.get("NUMBA_CACHE_DIR")
        cfg_before = numba.config.CACHE_DIR
        raised = False
        try:
            runtime.start(2, cache_directory={str(tmp_path / "cache_b")!r})
        except SettingsError:
            raised = True
        print("RESULT " + json.dumps({{
            "raised": raised,
            "env_same": os.environ.get("NUMBA_CACHE_DIR") == env_before,
            "cfg_same": numba.config.CACHE_DIR == cfg_before,
            "cache_b_exists": os.path.exists({str(tmp_path / "cache_b")!r}),
        }}))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=25))
    assert out == {"raised": True, "env_same": True, "cfg_same": True, "cache_b_exists": False}


def test_a04_09_a36_07_large_transient_reply_does_not_false_recycle(tmp_path):
    """Packing & dropping reply/task before RecyclingPolicy.eligible stops false recycling on large replies."""
    code = """
        import json
        from haplotype_reconstruction.engine import memory
        from haplotype_reconstruction.engine.graph import Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.runtime import start
        from tests.platform.test_445_engine import _leak_large_global, _return_large_transient

        # Isolate from unrelated host memory pressure so only worker recycling policy triggers retirement.
        memory.memory_pressure = lambda: (100 << 20, 10 << 30, 9 << 30)
        start(1)
        # 24 MiB threshold, 40 MiB transient reply with affinity="c1" (checked on EVERY task!):
        # worker must NOT falsely recycle on t1..t3, and MUST recycle on t4 when 40 MiB is leaked!
        t1 = TaskKey("rec", "t1", "c1")
        t2 = TaskKey("rec", "t2", "c1")
        t3 = TaskKey("rec", "t3", "c1")
        t4 = TaskKey("rec", "t4", "c1")
        t5 = TaskKey("rec", "t5", "c1")
        retired = []
        def on_task(task, reply):
            retired.append((task.key.unit, reply.retire))
        res = run_graph(
            [
                Task(t1, _return_large_transient, (40 << 20,), affinity="c1"),
                Task(t2, _return_large_transient, (40 << 20,), affinity="c1", depends_on=(t1,)),
                Task(t3, _return_large_transient, (40 << 20,), affinity="c1", depends_on=(t2,)),
                # Now genuinely leak 40 MiB into worker global: MUST retire!
                Task(t4, _leak_large_global, (40 << 20,), affinity="c1", depends_on=(t3,)),
                Task(t5, _return_large_transient, (1 << 20,), affinity="c1", depends_on=(t4,)),
            ],
            cores=1,
            in_process=False,
            recycle_bytes=24 << 20,
            on_task=on_task,
        )
        pids = [res[t1][0], res[t2][0], res[t3][0], res[t4], res[t5][0]]
        print("RESULT " + json.dumps({"pids": pids, "retired": retired}))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=30))
    pids = out["pids"]
    retired = dict(out["retired"])
    # t1..t3 returned 40 MiB transiently -> same worker PID, zero false retirement!
    assert pids[0] == pids[1] == pids[2] == pids[3], f"false worker recycle on transient reply: {out}"
    assert not retired["t1"] and not retired["t2"] and not retired["t3"]
    # t4 actually leaked 40 MiB into global -> retired, so t5 ran on a brand-new worker PID!
    assert retired["t4"] is True
    assert pids[4] != pids[3]


def test_a04_11_12_18_19_transport_fd_dedup_shared_cleanup_and_policy(tmp_path, monkeypatch):
    """1 FD per mmap'd file across 20 arrays; WorkerGroup.shared clears adopted names; policy skips GC; shared=shared."""
    # A04-11: 20 read-only arrays from 1 mmap'd file -> 1 _FilePin FD!
    blob = tmp_path / "arrays.bin"
    chunk = 4096
    blob.write_bytes(bytes(range(256)) * (20 * chunk // 256))
    transport = _ArrayTransport()
    with blob.open("rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            arrays = []
            for i in range(20):
                arr = np.ndarray((chunk // 8,), dtype=np.int64, buffer=mm, offset=i * chunk)
                arr.flags.writeable = False
                arrays.append(arr)
            fds_before = len(os.listdir("/proc/self/fd"))
            maps = workers._parse_proc_maps()
            refs = [transport.reference(arr, maps=maps) for arr in arrays]
            assert all(r is not None for r in refs)
            assert len(transport.file_pins) == 1
            assert len(transport.segments) == 1
            assert len(os.listdir("/proc/self/fd")) <= fds_before + 1
            arrays.clear()
        finally:
            transport.close()
            mm.close()

    # A04-18: RecyclingPolicy.eligible(affinity=True) skips release_memory when below threshold.
    gc_calls = 0

    def _count_release():
        nonlocal gc_calls
        gc_calls += 1

    monkeypatch.setattr(workers, "release_memory", _count_release)
    monkeypatch.setattr(workers, "_private_bytes", lambda: 100 << 20)
    policy = workers.RecyclingPolicy(threshold=64 << 20)
    assert not policy.eligible(affinity=True, retained=False, now=1.0)
    assert gc_calls == 1  # baseline initialization only
    assert not policy.eligible(affinity=True, retained=False, now=2.0)
    assert not policy.eligible(affinity=True, retained=False, now=3.0)
    assert gc_calls == 1  # ZERO extra release_memory() calls while below threshold!

    # A04-19: outer _ReplyPickler receives shared=shared so an unpacked _ByValue child shares the segment.
    shared_arr = declare_immutable(np.arange(32768, dtype=np.int64))  # 256 KiB (> 64 KiB, < 8 MiB)
    writable_big = np.zeros(workers.TRANSPORT_SHARE_BYTES // 8, dtype=np.int64)  # triggers _ByValue in child 2!
    c1 = Task(TaskKey("p", "c1"), echo, (shared_arr,))
    c2 = Task(TaskKey("p", "c2"), echo, (shared_arr, writable_big))
    g = Task(TaskKey("p", "g"), echo, (1,))
    reply = WorkerReply(TaskKey("p", "root"), Expansion((c1, c2), g), 0.1, 0.1, 0, ())
    transport2 = _ArrayTransport()
    try:
        packed = workers._pack_reply(reply)
        adopted: set[str] = set()
        loaded = transport2.receive(packed, adopted=adopted)
        assert len(adopted) == 1  # shared_arr copied ONCE into 1 segment and shared with unpacked c2!
        assert loaded.value.subtasks[1].args[0].shape == shared_arr.shape
        np.testing.assert_array_equal(loaded.value.subtasks[1].args[0], shared_arr)

        # A04-12: WorkerGroup.receive() removes adopted reply segment names from group.shared[index].
        parent_conn, child_conn = mp.get_context("fork").Pipe()
        try:
            k_seg = TaskKey("p", "seg")
            big = declare_immutable(np.arange(workers.TRANSPORT_SHARE_BYTES // 8, dtype=np.int64))
            packed_reply = workers._pack_reply(WorkerReply(k_seg, big, 0.01, 0.01, 0, ()))
            # Extract the created segment name via a tiny test receiver or inspect transport segments.
            grp = object.__new__(WorkerGroup)
            grp.handles = [_WorkerHandle(SimpleNamespace(pid=1, exitcode=None), parent_conn, 1, busy=k_seg, ready=True)]
            grp.retiring = []
            grp.shared = {}
            grp.traffic = {}
            grp.failed_task = None
            grp.transport = _ArrayTransport()
            # Simulate worker announcing the segment before sending result.
            seg_names: set[str] = set()
            # Peek by decoding into grp.transport through grp.receive()!
            child_conn.send(("result", (packed_reply, False)))
            replies = grp.receive(timeout=1.0)
            assert len(replies) == 1
            seg_names = set(grp.transport.segments)
            assert len(seg_names) == 1
            # Now run a second round with pre-populated shared+ matching the reply segment name:
            big2 = declare_immutable(np.arange(workers.TRANSPORT_SHARE_BYTES // 8, dtype=np.int64))
            announced: list[tuple[str, tuple[str, ...]]] = []
            prev_ch = workers._OWNER_CHANNEL
            workers._OWNER_CHANNEL = SimpleNamespace(send=announced.append)
            try:
                packed_reply2 = workers._pack_reply(WorkerReply(k_seg, big2, 0.01, 0.01, 0, ()))
            finally:
                workers._OWNER_CHANNEL = prev_ch
            assert announced and announced[0][0] == "shared+"
            for msg in announced:
                child_conn.send(msg)
            grp.handles[0].busy = k_seg
            child_conn.send(("result", (packed_reply2, False)))
            replies2 = grp.receive(timeout=1.0)
            assert len(replies2) == 1
            assert 0 not in grp.shared or not grp.shared[0]
            grp.transport.close()
        finally:
            parent_conn.close()
            child_conn.close()
    finally:
        transport2.close()


def test_a04_15_16_17_21_24_records_race_tee_coercion_and_dead_timers(tmp_path, monkeypatch):
    """RunRecorder finish race, TeeOutput int/writelines, zero-wall guard, np.int64 coercion, lazy memory_statistics."""
    # A04-24: dead stage timers removed.
    assert not hasattr(records, "RunRecord")
    assert not hasattr(records.RunRecorder, "stage")
    assert not hasattr(records.RunRecorder, "snapshot")

    # A04-16: TeeOutput.write returns int and writelines writes to both original and log.
    log_path = tmp_path / "tee.log"
    buf = io.StringIO()
    tee = records.TeeOutput(log_path, buf)
    try:
        n = tee.write("hello\n")
        assert n == 6
        tee.writelines(["a\n", "b\n"])
        tee.flush()
    finally:
        tee.close()
    assert buf.getvalue() == "hello\na\nb\n"
    assert log_path.read_text() == "hello\na\nb\n"

    # A04-17: memory_statistics is NOT called inside task_finished (only on publish/finish).
    stats_calls = 0

    def _counting_stats():
        nonlocal stats_calls
        stats_calls += 1
        return {"live_bytes": 1}

    monkeypatch.setattr(memory, "memory_statistics", _counting_stats)
    rec = records.RunRecorder(tmp_path, "run", log_path)
    stats_after_init = stats_calls
    task = Task(
        TaskKey("s", "u", "c1"),
        echo,
        (1,),
        resources=ResourceRequest(1, 2, working_set_bytes=np.int64(1024), scratch_bytes=np.int64(512)),
    )
    # A04-21: np.int64 / np.float64 and wall==0 with wait>0 across 10 tasks must NOT crash!
    for _ in range(10):
        reply = WorkerReply(
            task.key,
            1,
            wall_seconds=np.float64(0.0),
            cpu_seconds=np.float64(0.0),
            peak_bytes=np.int64(4096),
            resident_affinities=(),
            threads=(np.int64(1), np.int64(2)),
            publish_lock_wait_seconds=np.float64(1.0),
            publish_fsync_seconds=np.float64(0.1),
            thread_seconds=((np.int64(1), np.float64(0.0)),),
        )
        rec.task_finished(task, reply)
    # None of the 10 throttled task_finished() calls invoked memory_statistics().
    assert stats_calls == stats_after_init

    # A04-15: finish() cancels timer and prevents _publish_due from overwriting or re-arming.
    stale_timer = rec._timer
    rec.finish()
    assert rec._finished is True
    assert rec._timer is None
    if stale_timer is not None:
        rec._publish_due(stale_timer)
    rec.publish()  # non-forced publish after finish is a no-op
    assert rec._timer is None
    doc = json.loads(rec.path.read_text())
    assert doc["state"] == "complete"
    assert doc["task_count"] == 10


def test_a36_06_memory_governor_decaying_soft_reservation_paces_burst(tmp_path, monkeypatch):
    """Decaying soft reservations pace simultaneous outer working_set_bytes bursts while keeping progress rule."""
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (100, 1000, 900))

    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    tokens = []
    try:
        # soft = 750; live = 100; 8 simultaneous requests of 250 bytes each (total 2000 > 1000 limit!).
        # Without soft reservation all 8 admitted in <1 ms; with soft reservation only <=3 admit immediately!
        for i in range(8):
            tok = gov.request(label=f"burst_{i}", outer=True, working_set_bytes=250)
            tokens.append(tok)
        granted_immediately = [tok.poll() for tok in tokens]
        assert sum(granted_immediately) <= 3, f"burst was not paced: {granted_immediately}"
        assert sum(granted_immediately) >= 2
        assert gov.statistics()["reserved_bytes"] > 0

        # Once active tokens release, reserved_bytes drops to 0 and subsequent requests admit!
        for tok in tokens:
            tok.release()
        tokens.clear()
        assert gov.statistics()["reserved_bytes"] == 0

        # Progress rule: a single outer request larger than limit STILL admits when nothing is running!
        huge = gov.request(label="huge_solo", outer=True, working_set_bytes=5000)
        tokens.append(huge)
        assert huge.poll()
        assert gov.statistics()["forced"] == 1
    finally:
        for tok in tokens:
            tok.release()
        gov.close()


def test_adv1_p1_effective_lane_cap_no_double_count_and_acquiring_lend_idle(tmp_path, monkeypatch):
    """ADV-1 P1 #1/#2: _effective_lane_cap never double-counts self.lanes; lend_idle releases acquiring
    lanes (claims=0, lent=-1) and refresh_lanes excludes memory-blocked tasks & caps new owners to lane_cap."""
    from unittest.mock import MagicMock

    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "start", lambda *a, **kw: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: None)
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: 64)
    prev_gov = memory.current_governor()
    try:
        def _cap(cores: int, limit_gib: int, n_ready: int, mem_gib: int, width: int, n_active: int):
            tasks = [
                Task(
                    TaskKey("t", "contig", f"c{i}"),
                    echo,
                    (i,),
                    affinity=f"c{i}",
                    resources=ResourceRequest(1, width, int(mem_gib * (1 << 30))),
                )
                for i in range(n_ready)
            ]
            gov = MagicMock()
            gov.under_pressure.return_value = False
            gov.pressure_sample.return_value = (0, int(limit_gib * (1 << 30)))
            run = scheduler._GraphRun(
                tasks=tasks,
                cores=cores,
                in_process=True,
                max_workers=cores,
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
            run.prepare()
            ready = [t.key for t in tasks[n_active:]]
            active = {f"c{i}" for i in range(n_active)}
            for i in range(n_active):
                run.running[tasks[i].key] = 0
            return run.lanes, run._effective_lane_cap(ready, active)

        # 64c (lanes=4), 16G limit (12G cap), 8x5G w=4 -> only 2 fit, so cap stays at base 4 (never 6).
        assert _cap(64, 16, 8, 5, 4, 0) == (4, 4)
        # 32c (lanes=2), 10 ready w=8 -> at most 4 fit in 32c whether 0 or 1 active (never 6 or 5).
        assert _cap(32, 64, 10, 0, 8, 0) == (2, 4)
        assert _cap(32, 64, 10, 0, 8, 1) == (2, 4)

        # Wide CPU-bound (util >= 0.5) or memory-heavy (>= 8 GiB) stage stays at declared width (no feedback spiral),
        # while a genuinely low-utilization wide stage (e.g. phase, util < 0.5 and < 8 GiB) still widens lanes.
        gov = MagicMock()
        gov.under_pressure.return_value = False
        gov.pressure_sample.return_value = (0, 128 << 30)
        wide_tasks = tuple(
            Task(TaskKey("painting", "contig", f"c{i}"), echo, (i,), affinity=f"c{i}", resources=ResourceRequest(1, 32))
            for i in range(4)
        )
        run_w = scheduler._GraphRun(
            tasks=wide_tasks, cores=32, in_process=True, max_workers=8, initial_results=None,
            priorities=None, serial_order=(), contig_lanes=None, recycle_bytes=None, governor=gov,
            on_task=None, preload=(), chains=(), dynamic=True, _session=None, retain_intermediates=False,
        )
        run_w.prepare()
        kind = run_w._task_kind(wide_tasks[0])
        # CPU-bound on 6 granted threads (util = 4.8 / 6 = 0.80 >= 0.5) -> keep declared 32, lanes stay 2.
        run_w._learned_cpu[kind] = (480.0, 100.0, 2 << 30, 600.0, 1)
        assert run_w._effective_width(wide_tasks[0]) == 32
        assert run_w._effective_lane_cap([t.key for t in wide_tasks[1:]], {"c0"}) == 2
        # Memory-heavy (>= 8 GiB) -> keep declared 32 even with util < 0.5.
        run_w._learned_cpu[kind] = (200.0, 100.0, 10 << 30, 1600.0, 1)
        assert run_w._effective_width(wide_tasks[0]) == 32
        # Low-util (0.25) and light (3 GiB) -> shrinks to ceil(400/100) = 4, allowing > 2 lanes.
        run_w._learned_cpu[kind] = (400.0, 100.0, 3 << 30, 1600.0, 1)
        run_w.running[wide_tasks[0].key] = 0
        assert run_w._effective_width(wide_tasks[0]) == 4
        assert run_w._effective_lane_cap([t.key for t in wide_tasks[1:]], {"c0"}) == 4

        # P1 #2a: LaneAuthority.lend_idle clears acquiring lanes (claims==0, lent==-1) so running c0 gets 32/32 cores.
        ctx = mp.get_context("fork")
        auth = LaneAuthority(ctx, cores=32, lanes=16, processes=16, chains=())
        owners = [f"c{i}" for i in range(16)]
        auth.reconcile(set(owners), set(), ready=dict.fromkeys(owners), running={"c0"})
        auth.limit({o: 32 for o in owners})
        assert auth.acquire("c0", minimum=1) is not None
        auth.refresh()
        for o in owners[1:]:
            auth.lend_idle(o)
        auth.refresh()
        idx0 = auth.owners["c0"]
        assert int(auth.state.claims[idx0]) == 32
        assert int(auth.groups[idx0].total.value) == 32
        assert all(int(auth.state.lent[auth.owners[o]]) == 0 for o in owners[1:])

        # Re-becoming ready re-arms acquiring state so c1 can cleanly acquire CPUs from c0.
        auth.reconcile({"c0", "c1"}, set(), ready={"c0": None, "c1": None}, running={"c0"})
        assert int(auth.state.lent[auth.owners["c1"]]) == -1
        assert auth.acquire("c1", minimum=4) is not None
        assert int(auth.state.claims[auth.owners["c1"]]) >= 4

        # P1 #2b: refresh_lanes excludes _memory_blocked tasks and caps newly announced owners to lane_cap.
        tasks = [
            Task(TaskKey("t", "contig", f"c{i}"), echo, (i,), affinity=f"c{i}", resources=ResourceRequest(1, 16))
            for i in range(8)
        ]
        gov_p = MagicMock()
        gov_p.under_pressure.return_value = True
        gov_p._released.return_value = 0
        gov_p.pressure_sample.return_value = (14 << 30, 16 << 30)
        run = scheduler._GraphRun(
            tasks=tasks,
            cores=32,
            in_process=False,
            max_workers=8,
            initial_results=None,
            priorities=None,
            serial_order=(),
            contig_lanes=2,
            recycle_bytes=None,
            governor=gov_p,
            on_task=None,
            preload=(),
            chains=(),
            dynamic=True,
            _session=None,
            retain_intermediates=False,
        )
        run.prepare()
        auth2 = LaneAuthority(ctx, cores=32, lanes=8, processes=8, chains=())
        assert auth2.acquire("c0", minimum=1) == 0
        fake_handles = [_WorkerHandle(SimpleNamespace(pid=i + 1, exitcode=None), None, 1, ready=True) for i in range(8)]
        run.group = SimpleNamespace(authority=auth2, handles=fake_handles, affinities={})
        run.pending.remove(tasks[0].key)
        run.running[tasks[0].key] = 0
        run.assigned_lanes[tasks[0].key] = 0
        run._memory_blocked.add(tasks[1].key)
        run._queue_dirty = True
        ready = run.ready_tasks()
        run.refresh_lanes(ready)
        # lane_cap == 2 (under_pressure), c0 active -> budget for at most 1 new owner, skipping memory-blocked c1 -> c2 only!
        assert set(auth2.owners) == {"c0", "c2"}
    finally:
        memory.set_governor(prev_gov)


def test_t2_2_scheduler_working_set_refusal_no_lane_thrash_or_cap_bypass(tmp_path, monkeypatch):
    """T2-2: When working_set_bytes refuses tasks while governor.under_pressure() is False,
    refresh_lanes does not wipe _memory_blocked every tick, and dispatch_pass checks memory before
    authority.acquire() while capping probed non-active owners to lane_cap (no 8/32 <-> 27/32 thrash)."""
    from unittest.mock import MagicMock

    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "start", lambda *a, **kw: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: None)
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: 32)
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")

    limit = 10 << 30  # 10 GiB limit -> soft=9 GiB (under_pressure False at 6.5 GiB)
    gov = memory.MemoryGovernor.create(limit, diagnostic_directory=tmp_path)
    prev_gov = memory.current_governor()
    try:
        with gov._ledger.locked() as h:
            h[memory._LIVE_BYTES] = int(6.5 * (1 << 30))
        gov._sample_pressure = lambda: None
        assert gov.under_pressure() is False

        tok0 = gov.request(label="c0", queued=False, outer=True, working_set_bytes=0)
        assert tok0.poll(fresh=True) is True

        tasks = tuple(
            Task(
                TaskKey("t", "contig", f"c{i}"),
                echo,
                (i,),
                affinity=f"c{i}",
                resources=ResourceRequest(1, 8, 4 << 30),
            )
            for i in range(6)
        )
        run = scheduler._GraphRun(
            tasks=tasks,
            cores=32,
            in_process=False,
            max_workers=8,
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
        ctx = mp.get_context("fork")
        auth = LaneAuthority(ctx, cores=32, lanes=16, processes=8, chains=())
        fake_handles = [_WorkerHandle(SimpleNamespace(pid=i + 1, exitcode=None), None, 1, ready=True) for i in range(8)]
        run.group = SimpleNamespace(
            authority=auth,
            handles=fake_handles,
            affinities={},
            free_worker=lambda aff, res=(), own=(): 1,
            pin=lambda aff, w: None,
            claim=lambda w, k: setattr(fake_handles[w], "busy", k),
            send=lambda *a, **kw: None,
            release_idle=lambda: None,
        )
        k0 = tasks[0].key
        run.pending.remove(k0)
        run._ready_set.discard(k0)
        run._ready_compact = True
        run.running[k0] = 0
        run.requests[k0] = tok0
        fake_handles[0].busy = k0
        l0 = auth.acquire("c0", minimum=1)
        assert l0 is not None
        run.assigned_lanes[k0] = l0
        auth.groups[l0].claimed.get_obj().value = 1
        auth.groups[l0].active.get_obj().value = 1
        auth.refresh()

        for tick in range(4):
            ready = run.ready_tasks()
            run.refresh_lanes(ready)
            # _memory_blocked persists across ticks while live RSS and released count are unchanged.
            assert len(run._memory_blocked) == tick
            assert int(auth.state.claims[l0]) == 32
            dispatched, _ = run.dispatch_pass(ready)
            assert not dispatched
            assert len(run._memory_blocked) == tick + 1
            assert int(auth.state.claims[l0]) == 32
            assert len(auth.owners) == 1

        # Releasing tok0 increments _released() and clears _memory_blocked immediately on the next refresh.
        tok0.release()
        run.running.pop(k0)
        run.refresh_lanes(run.ready_tasks())
        assert run._memory_blocked == set()

        # Opaque refusal (live + ws < limit, e.g. decaying active reservation) also caps probed owners to lane_cap
        # and avoids acquire() on memory-refused tasks so running c0 keeps 32/32 cores after dispatch.
        gov_m = MagicMock()
        gov_m.under_pressure.return_value = False
        gov_m.pressure_sample.return_value = (10 << 30, 100 << 30)
        gov_m._released.return_value = 0
        tok_refused = MagicMock()
        tok_refused.granted = False
        tok_refused.poll.return_value = False
        gov_m.request.return_value = tok_refused
        tasks2 = tuple(
            Task(
                TaskKey("t", "contig", f"c{i}"),
                echo,
                (i,),
                affinity=f"c{i}",
                resources=ResourceRequest(1, 8, 40 << 30),
            )
            for i in range(6)
        )
        run2 = scheduler._GraphRun(
            tasks=tasks2,
            cores=32,
            in_process=False,
            max_workers=8,
            initial_results=None,
            priorities=None,
            serial_order=(),
            contig_lanes=None,
            recycle_bytes=None,
            governor=gov_m,
            on_task=None,
            preload=(),
            chains=(),
            dynamic=True,
            _session=None,
            retain_intermediates=False,
        )
        assert run2.prepare()
        auth2 = LaneAuthority(ctx, cores=32, lanes=16, processes=8, chains=())
        fake_handles2 = [
            _WorkerHandle(SimpleNamespace(pid=i + 1, exitcode=None), None, 1, ready=True) for i in range(8)
        ]
        run2.group = SimpleNamespace(
            authority=auth2,
            handles=fake_handles2,
            affinities={},
            free_worker=lambda aff, res=(), own=(): 1,
            pin=lambda aff, w: None,
            claim=lambda w, k: setattr(fake_handles2[w], "busy", k),
            send=lambda *a, **kw: None,
            release_idle=lambda: None,
        )
        k20 = tasks2[0].key
        run2.pending.remove(k20)
        run2._ready_set.discard(k20)
        run2._ready_compact = True
        run2.running[k20] = 0
        fake_handles2[0].busy = k20
        l20 = auth2.acquire("c0", minimum=1)
        assert l20 is not None
        run2.assigned_lanes[k20] = l20
        auth2.groups[l20].claimed.get_obj().value = 1
        auth2.groups[l20].active.get_obj().value = 1
        auth2.refresh()

        for tick in range(3):
            ready2 = run2.ready_tasks()
            run2.refresh_lanes(ready2)
            assert len(run2._memory_blocked) == tick
            run2.dispatch_pass(ready2)
            assert len(run2._memory_blocked) == tick + 1
            assert int(auth2.state.claims[l20]) == 32
            assert len(auth2.owners) <= 2
    finally:
        for tok in run.requests.values():
            tok.release()
        memory.set_governor(prev_gov)
        gov.close()
