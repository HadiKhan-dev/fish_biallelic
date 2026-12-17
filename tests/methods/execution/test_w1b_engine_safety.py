"""Regression tests for Wave 1B engine, scheduler, lane, memory, kernel and watchdog safety fixes."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from haplotype_reconstruction.contracts.contigs import AnalysisContigs
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.engine import kernels, memory, runtime, scheduler, threadmaps, workers
from haplotype_reconstruction.engine.cpu import FixedBudget, LaneLease, LeaseState
from haplotype_reconstruction.engine.graph import Expansion, RecordKey, ResourceRequest, ResultRef, Task, TaskKey
from haplotype_reconstruction.engine.lanes import ChainPlan, LaneAuthority
from haplotype_reconstruction.engine.workers import WorkerGroup, WorkerReply, _ArrayTransport, _WorkerHandle
from haplotype_reconstruction.stages.graph import _needs_kernel_warmup, build_graph, workflow_cut
from haplotype_reconstruction.store.namespace import StoreLocation
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.execution._builders import fresh_python, policy_environment, result_of
from tests.methods.execution._worker_tasks import echo


# Module-level task helpers importable by forkserver workers without modifying _worker_tasks.py.
def _logged_sleep_echo(log_path: str, label: str, seconds: float, value: object) -> object:
    if seconds > 0:
        time.sleep(seconds)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(f"{label}\n")
    return value


def _expand_logged(log_path: str, prefix: str, affinity: str) -> Expansion:
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(f"{prefix}:expand\n")
    children = tuple(
        Task(
            TaskKey("demo", f"{prefix}.child{i}", affinity),
            _logged_sleep_echo,
            args=(log_path, f"{prefix}:child{i}", 0.04, i),
            resources=ResourceRequest(1, 1),
        )
        for i in range(2)
    )
    gather = Task(
        TaskKey("demo", f"{prefix}.gather", affinity),
        _logged_gather,
        args=(log_path, f"{prefix}:gather", tuple(ResultRef(child.key) for child in children)),
        affinity=affinity,
        resources=ResourceRequest(1, 1),
    )
    return Expansion(children, gather)


def _logged_gather(log_path: str, label: str, values: tuple[int, ...]) -> int:
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(f"{label}\n")
    return sum(values)


def _sum_values(values: tuple[int, ...]) -> int:
    return sum(values)


def _expand_in_memory(prefix: str, affinity: str) -> Expansion:
    children = tuple(
        Task(
            TaskKey("obs", f"{prefix}.child{i}", affinity),
            echo,
            args=(i + 1,),
            resources=ResourceRequest(1, 1),
        )
        for i in range(2)
    )
    gather = Task(
        TaskKey("obs", f"{prefix}.gather", affinity),
        _sum_values,
        args=(tuple(ResultRef(child.key) for child in children),),
        affinity=affinity,
        resources=ResourceRequest(1, 1),
    )
    return Expansion(children, gather)


def _collect_pedigree_like(scale_val: str, preps: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    return (scale_val, preps)


def _expand_pedigree_like(max_cores: int) -> Expansion:
    """Mirror ``stages/pedigree/tasks.py``: ``owner=None`` parent expanding into ``scale[None]`` +
    contig-affinity ``prepare`` children + ``gather[None]``."""
    scale = Task(
        TaskKey("pedigree", "precheck"),
        echo,
        args=("scale-ok",),
        resources=ResourceRequest(1, max_cores),
    )
    prep_c1 = Task(
        TaskKey("pedigree", "prepare", "c1"),
        echo,
        args=("c1-prep",),
        affinity="c1",
        resources=ResourceRequest(1, max_cores),
    )
    prep_c2 = Task(
        TaskKey("pedigree", "prepare", "c2"),
        echo,
        args=("c2-prep",),
        affinity="c2",
        resources=ResourceRequest(1, max_cores),
    )
    gather = Task(
        TaskKey("pedigree", "decision"),
        _collect_pedigree_like,
        args=(ResultRef(scale.key), (ResultRef(prep_c1.key), ResultRef(prep_c2.key))),
        depends_on=(prep_c1.key, prep_c2.key, scale.key),
        resources=ResourceRequest(1, max_cores),
    )
    return Expansion((scale, prep_c1, prep_c2), gather)


def _expand_waiting_on_unowned(dep_key: TaskKey, affinity: str) -> Expansion:
    """Non-None expansion whose child depends on an external ``owner=None`` task."""
    child = Task(
        TaskKey("obs", f"{affinity}.child", affinity),
        echo,
        args=(ResultRef(dep_key),),
        affinity=affinity,
        depends_on=(dep_key,),
        resources=ResourceRequest(1, 1),
    )
    gather = Task(
        TaskKey("obs", f"{affinity}.gather", affinity),
        echo,
        args=(ResultRef(child.key),),
        affinity=affinity,
        resources=ResourceRequest(1, 1),
    )
    return Expansion((child,), gather)


def _stage_stub(root: object) -> None:
    return None


_stage_stub.__module__ = "haplotype_reconstruction.stages.pedigree.tasks"


# ---------------------------------------------------------------------------
# B-009: Scheduler deadlock on memory refusal with pending sends on same lane
# ---------------------------------------------------------------------------


def test_b009_lend_idle_refuses_to_slash_lane_with_arriving_sends():
    ctx = mp.get_context("fork")
    authority = LaneAuthority(ctx, cores=8, lanes=1, processes=2, chains=())
    lane = authority.acquire("c1", minimum=4)
    assert lane == 0
    group = authority.groups[0]
    assert authority.state.claims[0] >= 4
    assert group.total.value >= 4

    # Simulate an admitted multi-core task counted as arriving before worker enters begin_task.
    group.dispatch_contender()
    authority.lend_idle("c1")
    assert authority.state.lent[0] == 0
    assert authority.state.claims[0] >= 4
    assert authority.state.floors[0] == 4
    assert group.total.value >= 4

    # Once the lane truly has nothing arriving, claimed or active, lend_idle lends cleanly.
    group.withdraw_contender()
    authority.lend_idle("c1")
    assert authority.state.lent[0] == 1
    assert authority.state.claims[0] == 1
    assert group.total.value == 1


def test_b009_memory_pacing_sibling_refusal_does_not_deadlock_multicore_task(tmp_path):
    if runtime.affinity_cpus() < 3:
        pytest.skip("requires at least 3 affinity CPUs to admit min_cores=2 + sibling in one pass")
    code = """
        import json
        from haplotype_reconstruction.engine import memory
        from haplotype_reconstruction.engine.graph import ResourceRequest, Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.lanes import ChainPlan
        from haplotype_reconstruction.engine.runtime import start
        from tests.methods.execution._worker_tasks import sleep_and_value

        start(3)
        # High soft memory pressure (99/100 -> ~3.5s spacing): first outer task is admitted and
        # updates _OUTER_START_NS; sibling in the same dispatch_pass is reliably refused by spacing
        # even under heavy xdist load (and then force-admitted as soon as heavy finishes).
        memory.memory_pressure = lambda: (99, 100, 1)
        gov = memory.MemoryGovernor.create(memory_limit=100, diagnostic_directory=".")
        try:
            heavy_key = TaskKey("b009", "heavy", "c1")
            sibling_key = TaskKey("b009", "sibling", "c1")
            tasks = (
                Task(heavy_key, sleep_and_value, (0.05, "heavy-ok"), affinity="c1", resources=ResourceRequest(2, 2)),
                Task(sibling_key, sleep_and_value, (0.01, "sibling-ok"), resources=ResourceRequest(1, 1)),
            )
            chains = (ChainPlan("c1", 10.0, (heavy_key, sibling_key)),)
            results = run_graph(
                tasks,
                cores=3,
                max_workers=2,
                contig_lanes=1,
                in_process=False,
                chains=chains,
                priorities={heavy_key: 10.0, sibling_key: 1.0},
                governor=gov,
            )
            stats = gov.statistics()
            print(
                "RESULT "
                + json.dumps(
                    {
                        "heavy": results[heavy_key][1],
                        "sibling": results[sibling_key][1],
                        "waits": stats["waits"],
                    }
                )
            )
        finally:
            gov.close()
    """
    out = result_of(fresh_python(code, tmp_path, env=policy_environment(tmp_path, threads=3), timeout=15))
    assert out["heavy"] == "heavy-ok"
    assert out["sibling"] == "sibling-ok"
    assert out["waits"] >= 1  # sibling genuinely hit memory pacing in the same dispatch pass


# ---------------------------------------------------------------------------
# B-095: LedgerWatchdog ignores coordinator log writes in io_progress
# ---------------------------------------------------------------------------


def test_b095_watchdog_fires_despite_coordinator_log_io(tmp_path):
    code = """
        import os, time
        from pathlib import Path
        from haplotype_reconstruction.engine import memory

        memory._directory = Path.cwd
        memory._SEGMENT_DIRECTORY = Path.cwd() / "test-segments"
        memory.memory_pressure = lambda: (100, 100, 0)
        owner_pid = os.getpid()
        started = memory.process_start_ticks(owner_pid) or 1
        tick = [0]

        def fake_tree(root):
            # Simulate coordinator [progress] log writes growing owner io_bytes on every poll.
            tick[0] += 1
            return {
                (owner_pid, started): dict(
                    pid=owner_pid,
                    started=started,
                    parent=os.getppid(),
                    name="python",
                    state="S",
                    cpu_seconds=0.0,
                    io_bytes=tick[0] * 4096,
                )
            }

        memory.process_tree = fake_tree
        governor = memory.MemoryGovernor.create(diagnostic_directory=Path.cwd())
        first = governor.request(label="stalled-worker", queued=True)
        pending = governor.request(label="blocked-request", queued=True)
        assert first.poll() and not pending.poll()
        monitor = memory.LedgerWatchdog(governor, stall_seconds=0.15, poll_seconds=0.02)
        try:
            limit = time.monotonic() + 4.0
            while time.monotonic() < limit and not governor.recovery_requested():
                time.sleep(0.01)
            assert time.monotonic() < limit
            print("RECOVERY_REQUESTED", flush=True)
            while time.monotonic() < limit:
                time.sleep(0.01)
        finally:
            monitor.close()
            pending.release()
            first.release()
            governor.close()
        raise RuntimeError("watchdog failed to stop stalled run with coordinator log I/O")
    """
    finished = fresh_python(code, tmp_path, timeout=8, check=False)
    assert finished.returncode == 1
    assert "RECOVERY_REQUESTED" in finished.stdout
    receipts = sorted(tmp_path.glob("memory-stall-*.json"))
    assert len(receipts) == 1


def test_b095_watchdog_still_respects_worker_io_and_tracks_inprocess_progress_io(tmp_path, monkeypatch):
    # Worker process I/O growth must still reset the stall window.
    code = """
        import json, os, time
        from pathlib import Path
        from haplotype_reconstruction.engine import memory

        memory._directory = Path.cwd
        memory._SEGMENT_DIRECTORY = Path.cwd() / "test-segments"
        memory.memory_pressure = lambda: (100, 100, 0)
        owner_pid = os.getpid()
        started = memory.process_start_ticks(owner_pid) or 1
        tick = [0]

        def fake_tree(root):
            tick[0] += 1
            return {
                (owner_pid, started): dict(
                    pid=owner_pid, started=started, parent=os.getppid(),
                    name="python", state="S", cpu_seconds=0.0, io_bytes=0,
                ),
                (owner_pid + 100000, 1): dict(
                    pid=owner_pid + 100000, started=1, parent=owner_pid,
                    name="worker", state="D", cpu_seconds=0.0, io_bytes=tick[0] * 4096,
                ),
            }

        memory.process_tree = fake_tree
        governor = memory.MemoryGovernor.create(diagnostic_directory=Path.cwd())
        first = governor.request(label="io-worker", queued=True)
        pending = governor.request(label="waiting-task", queued=True)
        assert first.poll() and not pending.poll()
        monitor = memory.LedgerWatchdog(governor, stall_seconds=0.12, poll_seconds=0.02)
        try:
            time.sleep(0.45)
            recovered = governor.recovery_requested()
        finally:
            monitor.close()
            pending.release()
            first.release()
            governor.close()
        print("RESULT " + json.dumps({"recovered": recovered}))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=8))
    assert out == {"recovered": False}

    # In-process _GraphProgress._emit records diagnostic I/O when tasks_executing() is True.
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (50, 100, 50))
    gov = memory.MemoryGovernor.create(diagnostic_directory=tmp_path)
    try:
        io_counter = iter([1000, 5096])
        monkeypatch.setattr(scheduler, "_self_io_bytes", lambda: next(io_counter))
        key = TaskKey("demo", "t1", "c1")
        task = Task(key, echo, (1,))
        progress = scheduler._GraphProgress((), {key: 0}, {}, 2, gov)
        progress.enabled = True
        progress.add([task])
        progress.cpu_slots = lambda: 1
        with memory.executing_work():
            progress.emit(periodic=True)
        assert gov._diagnostic_io_total() == 4096
        progress.close()
    finally:
        gov.close()


# ---------------------------------------------------------------------------
# B-096: Cumulative lane floors and explicit floor reservation in _balance
# ---------------------------------------------------------------------------


def test_b096_lane_balance_reserves_committed_floors_without_starvation():
    ctx = mp.get_context("fork")

    # 2 lanes on 16 cores: lane 0 has committed straggler floor 12, lane 1 holds 8 (using 4).
    state = LeaseState(ctx, workers=2, budget=16)
    state.claims[0], state.claims[1] = 8, 8
    state.floors[0], state.floors[1] = 12, 1
    lane0, lane1 = LaneLease(state, 0), LaneLease(state, 1)
    assert lane1.grow(floor=4) == (8, 4)
    assert state.claims[1] == 4 and state.free() == 4
    assert lane0.grow(floor=8) == (8, 12)
    assert state.claims[0] == 12 and state.claims[1] == 4

    # 3 lanes on 12 cores: lane 0 floor 8, lane 1 claims 4, lane 2 acquiring -> shares [8, 2, 2].
    state3 = LeaseState(ctx, workers=3, budget=12)
    state3.claims[0], state3.claims[1], state3.claims[2] = 8, 4, 0
    state3.lent[2] = -1
    state3.floors[0], state3.floors[1], state3.floors[2] = 8, 0, 0
    l1, l2 = LaneLease(state3, 1), LaneLease(state3, 2)
    assert l1.grow(floor=2) == (4, 2)
    assert l2.grow(starting=True) == (0, 2)
    assert list(state3.claims) == [8, 2, 2]

    # Floors below equal share retain equal split.
    state_eq = LeaseState(ctx, workers=2, budget=12)
    state_eq.claims[0], state_eq.claims[1] = 6, 6
    state_eq.floors[0], state_eq.floors[1] = 4, 2
    assert LaneLease(state_eq, 0).grow(floor=4) == (6, 6)
    assert LaneLease(state_eq, 1).grow(floor=2) == (6, 6)

    # Proportional straggler weights + committed floor conserve total budget.
    state_p = LeaseState(ctx, workers=3, budget=16, task_weights=[10.0, 80.0, 10.0], straggler_ratio=2.0)
    state_p.claims[0], state_p.claims[1], state_p.claims[2] = 10, 4, 2
    state_p.weights[0], state_p.weights[1], state_p.weights[2] = 0.0, 80.0, 0.0
    state_p.floors[0], state_p.floors[1], state_p.floors[2] = 10, 0, 0
    share0, short0, _ = LaneLease(state_p, 0)._balance()
    share1, _, _ = LaneLease(state_p, 1)._balance()
    share2, _, _ = LaneLease(state_p, 2)._balance()
    assert (share0, share1, share2) == (10, 4, 2) and short0 == 0


def test_b096_cumulative_acquire_and_peer_rebalance():
    ctx = mp.get_context("fork")
    authority = LaneAuthority(ctx, cores=12, lanes=2, processes=4, chains=())
    assert authority.acquire("c1", minimum=4) == 0
    assert authority.acquire("c2", minimum=2) == 1
    assert authority.state.floors[0] == 4
    assert authority.state.floors[1] == 2

    # Lane 0 admits a second 4-core task (cumulative minimum=8) while lane 1 is holding only 2 CPUs.
    assert authority.acquire("c1", minimum=8) == 0
    assert authority.state.floors[0] == 8
    assert authority.state.claims[0] >= 8
    assert authority.state.claims[0] + authority.state.claims[1] <= 12

    # Rollback on refusal restores only the running floor without zeroing it.
    authority.set_floor("c1", 4)
    assert authority.state.floors[0] == 4


# ---------------------------------------------------------------------------
# B-097: --serial / max_contigs across expanding stages and owner ranking
# ---------------------------------------------------------------------------


def test_b097_serial_expanding_stage_keeps_contigs_strictly_serial(tmp_path):
    log_file = tmp_path / "order.log"
    code = f"""
        import json
        from haplotype_reconstruction.engine.graph import Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.runtime import start
        from tests.methods.execution.test_w1b_engine_safety import _expand_logged, _logged_sleep_echo

        start(2)
        log_path = {str(log_file)!r}
        k_c2 = TaskKey("disc", "run", "c2")
        k_c1 = TaskKey("disc", "run", "c1")
        tasks = (
            Task(k_c1, _logged_sleep_echo, (log_path, "c1:task", 0.0, 1), affinity="c1"),
            Task(k_c2, _expand_logged, (log_path, "c2", "c2"), affinity="c2"),
        )
        results = run_graph(tasks, cores=2, in_process=False, serial_order=("c2", "c1"))
        print("RESULT " + json.dumps({{"c2": results[k_c2], "c1": results[k_c1]}}))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=20))
    assert out == {"c2": 1, "c1": 1}
    events = log_file.read_text().splitlines()
    assert events.index("c2:gather") < events.index("c1:task"), events
    assert all(events.index(f"c2:child{i}") < events.index("c1:task") for i in range(2)), events


def test_b097_prepare_sets_single_lane_and_task_order_uses_owners(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=1))
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (50, 100, 50))
    gov = memory.MemoryGovernor.create(diagnostic_directory=tmp_path)
    try:
        k_c2 = TaskKey("disc", "u", "c2")
        k_c1 = TaskKey("disc", "u", "c1")
        tasks = (Task(k_c1, echo, (1,)), Task(k_c2, echo, (2,)))
        chains = (ChainPlan("c2", 1.0, (k_c2,)), ChainPlan("c1", 10.0, (k_c1,)))
        run = scheduler._GraphRun(
            tasks=tasks,
            cores=1,
            in_process=True,
            max_workers=None,
            initial_results=None,
            priorities=None,
            serial_order=("c2", "c1"),
            contig_lanes=4,
            recycle_bytes=None,
            governor=gov,
            on_task=None,
            preload=(),
            chains=chains,
            dynamic=True,
            _session=None,
            retain_intermediates=False,
        )
        assert run.prepare() is True
        try:
            assert run.lanes == 1
            # Unpinned tasks inherit rank from self.owners (chain owner), so c2 precedes c1 despite higher c1 weight.
            assert run.task_order(k_c2) < run.task_order(k_c1)
        finally:
            run.progress.close()
            if run.injected_governor:
                memory.set_governor(run.previous_governor)
    finally:
        gov.close()


# ---------------------------------------------------------------------------
# B-239: _needs_kernel_warmup accepts StoreLocation
# ---------------------------------------------------------------------------


def test_b239_needs_kernel_warmup_accepts_store_location(tmp_path):
    location = StoreLocation(
        root=str(tmp_path),
        namespace="excl_c3",
        keys=("pedigree",),
        manifest_fields={"excluded_contigs": ["c3"]},
        prefixes=("complete",),
    )
    pedigree_task = Task(
        TaskKey("pedigree", "run"),
        _stage_stub,
        args=(location,),
        outputs=(RecordKey("run", "pedigree"),),
    )
    discovery_task = Task(
        TaskKey("discovery", "contig", "c1"),
        _stage_stub,
        args=(location,),
    )

    assert _needs_kernel_warmup(pedigree_task) is True
    assert _needs_kernel_warmup(discovery_task) is True

    # Publishing into the un-namespaced root must not satisfy the namespaced StoreLocation.
    plain_store = CheckpointStore(tmp_path)
    plain_store.run.put("pedigree", {"plain": True})
    assert _needs_kernel_warmup(pedigree_task) is True

    # Publishing through CheckpointStore(location) satisfies the namespaced warmup check.
    ns_store = CheckpointStore(location)
    ns_store.run.put("pedigree", {"namespaced": True})
    ns_store.contig("c1").put("complete/discovery", {"done": True})
    assert _needs_kernel_warmup(pedigree_task) is False
    assert _needs_kernel_warmup(discovery_task) is False


# ---------------------------------------------------------------------------
# B-240: _publish lists per-function cache files inside exclusive lock
# ---------------------------------------------------------------------------


def test_b240_publish_lists_function_members_inside_exclusive_lock(tmp_path, monkeypatch):
    from haplotype_reconstruction.core import kernels as core_kernels

    cache_dir = tmp_path / "numba_cache"
    store_dir = tmp_path / "store"
    sub = cache_dir / "mod"
    sub.mkdir(parents=True)
    (sub / "fn.nbi").write_bytes(b"index-v1")
    (sub / "fn.1.nbc").write_bytes(b"code-1")

    real_lock = core_kernels._compile_lock
    injected = [False]

    @contextmanager
    def racing_lock(path):
        with real_lock(path):
            # Simulate a concurrent process completing a second overload after pre-lock _listing().
            if str(path).endswith("fn.nbi.lock") and not injected[0]:
                injected[0] = True
                (sub / "fn.2.nbc").write_bytes(b"code-2")
                (sub / "fn.nbi").write_bytes(b"index-v2")
            yield

    monkeypatch.setattr(core_kernels, "_compile_lock", racing_lock)
    state = kernels.CacheState(
        cache_directory=cache_dir, store=store_dir, key="k-b240", baseline={}, published=False, stale=False,
    )
    kernels._publish(state)
    snapshot = store_dir / "k-b240" / kernels._SNAPSHOT
    assert snapshot.exists()
    with tarfile.open(snapshot, "r") as archive:
        assert sorted(archive.getnames()) == ["mod/fn.1.nbc", "mod/fn.2.nbc", "mod/fn.nbi"]
        index_file = archive.extractfile("mod/fn.nbi")
        assert index_file is not None and index_file.read() == b"index-v2"


# ---------------------------------------------------------------------------
# B-241: memory_pressure non-cgroup fallback sums process-tree RSS
# ---------------------------------------------------------------------------


def test_b241_memory_pressure_fallback_sums_process_tree_rss(tmp_path, monkeypatch):
    orig_read_text = Path.read_text

    def fake_read_text(self, *args, **kwargs):
        if str(self) == "/proc/self/cgroup":
            return ""
        if str(self) == "/proc/meminfo":
            return "MemTotal:       134217728 kB\nMemAvailable:   104857600 kB\n"
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "16384")  # 16 GiB

    self_rss = runtime.resident_bytes()
    assert self_rss > 0
    sample = runtime.memory_pressure()
    assert sample is not None
    used, cap, available = sample
    assert cap == 16 << 30
    assert used > 0 and used >= self_rss // 2
    assert available == max(0, cap - used)

    # Spawning a child that touches private memory increases _process_tree_rss_bytes.
    before = runtime._process_tree_rss_bytes(os.getpid())
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; buf = bytearray(12 << 20); buf[::4096] = b'x' * (len(buf)//4096); print('READY', flush=True); time.sleep(10)"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None and child.stdout.readline().strip() == "READY"
        after = runtime._process_tree_rss_bytes(os.getpid())
        assert after > before + (4 << 20)
    finally:
        child.terminate()
        child.wait(timeout=5)

    # Governor reflects nonzero live_bytes even when MemAvailable >= memory_limit.
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", runtime.memory_pressure)
    gov = memory.MemoryGovernor.create(memory_limit=8 << 30, diagnostic_directory=tmp_path)
    try:
        live, limit = gov.pressure_sample()
        assert limit == 8 << 30
        assert live > 0 and live >= self_rss // 2
    finally:
        gov.close()


# ---------------------------------------------------------------------------
# B-242: LaneAuthority.reconcile evicts idle lower-priority owners
# ---------------------------------------------------------------------------


def test_b242_reconcile_evicts_idle_lower_priority_owner_only():
    ctx = mp.get_context("fork")
    authority = LaneAuthority(ctx, cores=4, lanes=1, processes=2, chains=())
    assert authority.acquire("c1", minimum=1) == 0
    assert authority.owners == {"c1": 0}

    # Higher-priority run-level barrier (None) evicts idle c1 when lanes are full.
    authority.reconcile({"c1", None}, set(), ready=[None, "c1"])
    assert authority.owners == {None: 0}

    # A busy owner (claimed > 0) must not be evicted even by higher-priority ready work.
    authority.groups[0].claimed.get_obj().value = 1
    authority.reconcile({"c1", None}, set(), ready=["c1", None])
    assert authority.owners == {None: 0}
    authority.groups[0].claimed.get_obj().value = 0

    # An owner listed in running is also protected from eviction.
    authority.reconcile({"c1", None}, set(), ready=["c1", None], running={None})
    assert authority.owners == {None: 0}

    # Once idle and not running, c1 evicts None cleanly.
    authority.reconcile({"c1", None}, set(), ready=["c1", None], running=set())
    assert authority.owners == {"c1": 0}


def test_b242_scheduler_runs_higher_priority_barrier_before_lower_priority_contig_task(tmp_path):
    log_file = tmp_path / "barrier.log"
    code = f"""
        import json
        from haplotype_reconstruction.engine.graph import Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.runtime import start
        from tests.methods.execution._worker_tasks import record_order

        start(2)
        log_path = {str(log_file)!r}
        t1 = TaskKey("ev", "t1", "c1")
        t2 = TaskKey("disc", "t2", "c1")
        barrier = TaskKey("relatedness", "run")
        tasks = (
            Task(t1, record_order, (log_path, "c1:t1", 1), affinity="c1"),
            Task(t2, record_order, (log_path, "c1:t2", 2), affinity="c1", depends_on=(t1,)),
            Task(barrier, record_order, (log_path, "run:barrier", 3), depends_on=(t1,)),
        )
        results = run_graph(
            tasks,
            cores=2,
            max_workers=1,
            contig_lanes=1,
            in_process=False,
            priorities={{t1: 1.0, t2: 1.0, barrier: 100.0}},
        )
        print("RESULT " + json.dumps({{"done": len(results)}}))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=20))
    assert out == {"done": 3}
    assert log_file.read_text().splitlines() == ["c1:t1", "run:barrier", "c1:t2"]


# ---------------------------------------------------------------------------
# B-243: _set_team clamps to NUMBA_NUM_THREADS
# ---------------------------------------------------------------------------


def test_b243_thread_team_clamps_to_numba_num_threads(tmp_path):
    code = """
        import json
        import numba
        from haplotype_reconstruction.engine.cpu import authority_threads, spare_threads, thread_team

        with thread_team(8) as t_direct:
            direct_active = int(numba.get_num_threads())
        with thread_team(spare_threads(8)) as t_spare:
            spare_active = int(numba.get_num_threads())
        with thread_team(authority_threads(8)) as t_auth:
            auth_active = int(numba.get_num_threads())
        after = int(numba.get_num_threads())
        print("RESULT " + json.dumps({
            "t_direct": t_direct,
            "direct_active": direct_active,
            "t_spare": t_spare,
            "spare_active": spare_active,
            "t_auth": t_auth,
            "auth_active": auth_active,
            "after": after,
        }))
    """
    out = result_of(fresh_python(code, tmp_path, env=policy_environment(tmp_path, threads=2), timeout=20))
    assert out["t_direct"] == out["direct_active"] == 2
    assert out["t_spare"] == out["spare_active"] == 2
    assert out["t_auth"] == out["auth_active"] == 2
    assert 1 <= out["after"] <= 2


# ---------------------------------------------------------------------------
# B-244: one_thread_map presence failure & isolated() second interrupt PGID cleanup
# ---------------------------------------------------------------------------


def test_b244_one_thread_map_fails_fast_when_presence_raises(monkeypatch):
    class FailingGovernor:
        @contextmanager
        def suspended(self):
            yield

        def presence(self, label, depth, parent=0):
            raise RuntimeError("presence boom")

    monkeypatch.setattr(threadmaps, "memory_governor", lambda: FailingGovernor())
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="presence boom"):
        threadmaps.one_thread_map(FixedBudget(2), lambda x: x, [1, 2, 3], "b244")
    assert time.monotonic() - started < 2.0


def test_b244_isolated_kills_pgid_on_second_interrupt_during_grace_wait(monkeypatch):
    sent_signals: list[int] = []
    killed_pgids: list[tuple[int, int]] = []
    wait_calls = [0]

    class FakePopen:
        pid = 424242

        def poll(self):
            return None

        def send_signal(self, signum):
            sent_signals.append(signum)

        def wait(self, timeout=None):
            wait_calls[0] += 1
            if wait_calls[0] in (1, 2):
                raise KeyboardInterrupt("second interrupt during grace wait")
            return -signal.SIGKILL

    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *args, **kwargs: FakePopen())
    monkeypatch.setattr(runtime.os, "killpg", lambda pgid, sig: killed_pgids.append((pgid, sig)))

    with pytest.raises(KeyboardInterrupt):
        runtime.isolated(echo, 1, cores=1)

    assert sent_signals == [signal.SIGTERM]
    assert killed_pgids == [(424242, signal.SIGKILL)]


# ---------------------------------------------------------------------------
# B-245: WorkerGroup.receive drains all immediately ready pipe messages
# ---------------------------------------------------------------------------


def test_b245_worker_group_receive_drains_all_ready_messages():
    parent, child = mp.Pipe()
    try:
        key = TaskKey("b245", "drain", "c1")
        fake_proc = SimpleNamespace(pid=99999, exitcode=None)
        handle = _WorkerHandle(process=fake_proc, connection=parent, started=1, busy=key, ready=True)

        group = object.__new__(WorkerGroup)
        group.handles = [handle]
        group.retiring = []
        group.failed_task = None
        group.shared = {}
        group.released = []
        group.transport = _ArrayTransport()
        group.traffic = {}

        # Queue multiple control messages followed by the task reply before a single receive().
        child.send(("shared+", ("seg-a",)))
        child.send(("shared+", ("seg-b",)))
        child.send(("shared-", ("seg-a",)))
        child.send(("result", WorkerReply(key, 42, 0.01, 0.01, 0, ())))

        replies = group.receive(timeout=0.5)
        assert len(replies) == 1
        assert replies[0][0] == 0 and replies[0][1].value == 42
        assert group.shared[0] == {"seg-b"}
        assert handle.busy is None
    finally:
        parent.close()
        child.close()


# ---------------------------------------------------------------------------
# B-293 & B-300: workflow_cut validation/exclusions and cleanup narrowing
# ---------------------------------------------------------------------------


def test_b293_workflow_cut_validates_stop_after_before_max_contigs_and_handles_excluded_contigs():
    analysis = AnalysisContigs(("c1", "c2", "c3"), excluded=("c3",))
    graph = build_graph(("c1", "c2", "c3"), analysis=analysis)

    # Invalid stop_after must be rejected even when max_contigs is also supplied.
    with pytest.raises(SettingsError, match="unsupported stop point"):
        workflow_cut(graph, "run", max_contigs=1, stop_after="bogus")

    # Explicit phase or recombination on an excluded contig raises SettingsError.
    with pytest.raises(SettingsError, match="excluded from the final analysis"):
        workflow_cut(graph, "phase", contig="c3")
    with pytest.raises(SettingsError, match="excluded from the final analysis"):
        workflow_cut(graph, "recombination", contig="c3")
    with pytest.raises(SettingsError, match="excluded from the final analysis"):
        workflow_cut(graph, "recombination", contigs=("c1", "c3"))

    # Whole-run recombination still succeeds and selects only included contigs.
    recomb = workflow_cut(graph, "recombination")
    assert {k.scope for k in recomb.nodes} == {"c1", "c2"}


def test_b300_worker_group_abort_terminates_retiring_and_narrowed_cleanup(tmp_path, monkeypatch):
    terminated: list[int] = []
    closed_conns: list[str] = []

    class FakeProc:
        def __init__(self, pid):
            self.pid = pid
            self.exitcode = 0

        def terminate(self):
            terminated.append(self.pid)

        def kill(self):
            pass

        def join(self, timeout=None):
            pass

    class FakeConn:
        def __init__(self, name):
            self.name = name

        def poll(self, timeout=0):
            return False

        def close(self):
            closed_conns.append(self.name)

    monkeypatch.setattr(memory, "process_alive", lambda pid, started: True)

    group = object.__new__(WorkerGroup)
    group.closed = False
    group.authority = SimpleNamespace(groups=())
    group.handles = [_WorkerHandle(FakeProc(101), FakeConn("active"), started=1)]
    group.retiring = [(_WorkerHandle(FakeProc(202), FakeConn("retiring"), started=1), time.monotonic() + 60.0)]
    group.shared = {}
    group.traffic = {}
    group.transport = _ArrayTransport()
    group._prefixes = tempfile.TemporaryDirectory(dir=tmp_path)
    prefix_dir = Path(group._prefixes.name)
    (prefix_dir / "worker-prefix").write_bytes(b"verified")

    group.close(abort=True)
    assert not prefix_dir.exists()
    assert terminated == [101, 202]
    assert closed_conns == ["active", "retiring"]

    # close_shared_memory handles narrowed close/unlink errors cleanly.
    class FlakyHandle:
        def close(self):
            raise BufferError("view alive")

        def unlink(self):
            raise FileNotFoundError("already unlinked")

    workers.close_shared_memory([FlakyHandle()], unlink=True)

    # _cached_overloads ignores corrupt .nbi files via narrowed exceptions.
    cache_dir = tmp_path / "corrupt_cache"
    pkg_dir = next(iter(kernels._module_packages()))
    sub = cache_dir / pkg_dir
    sub.mkdir(parents=True)
    (sub / f"mod.fn-10{kernels._INDEX_SUFFIX}").write_bytes(b"not-a-pickle")
    assert kernels._cached_overloads(cache_dir) == {}


# ---------------------------------------------------------------------------
# Admission-aligned lane refresh and Expansion lane-yield regressions
# ---------------------------------------------------------------------------


class _InMemoryWorkerGroup:
    """Minimal deterministic WorkerGroup double for zero-subprocess scheduler unit tests."""

    def __init__(
        self,
        authority: LaneAuthority,
        gov: memory.MemoryGovernor,
        *,
        count: int = 1,
        hold_once: tuple[TaskKey, ...] = (),
    ):
        self.authority = authority
        self.gov = gov
        self.handles = [
            _WorkerHandle(
                process=SimpleNamespace(pid=index + 1, exitcode=None),
                connection=None,
                started=1,
                busy=None,
                ready=True,
            )
            for index in range(count)
        ]
        self.affinities: dict[str, int] = {}
        self.released: list[tuple[int, frozenset[str]]] = []
        self.failed_task: TaskKey | None = None
        self._hold_once: set[TaskKey] = set(hold_once)
        self._replies: list[tuple[int, WorkerReply]] = []
        self._held: list[tuple[int, int, int, WorkerReply]] = []

    def release_idle(self) -> None:
        pass

    def free_worker(self, affinity, reserved, own) -> int | None:
        if affinity in self.affinities:
            index = self.affinities[affinity]
            return index if self.handles[index].ready and self.handles[index].busy is None else None
        mine = other = None
        for index, handle in enumerate(self.handles):
            if handle.ready and handle.busy is None:
                if index not in reserved:
                    return index
                if index in own:
                    mine = index if mine is None else mine
                elif other is None:
                    other = index
        return mine if mine is not None else other

    def pin(self, affinity, worker: int) -> None:
        if affinity is not None:
            self.affinities.setdefault(affinity, worker)

    def claim(self, worker: int, key: TaskKey) -> None:
        self.handles[worker].busy = key

    def send(self, worker: int, action: Task, token_held: tuple[int, int], *, lane: int = 0) -> None:
        # Mirror PoolSeat.begin_task() consuming the arriving contender counted by count_arrivals().
        self.authority.groups[lane].withdraw_contender()
        self.gov.start(token_held[0])
        value = action.function(*action.args, **action.kwargs)
        reply = WorkerReply(action.key, value, 0.001, 0.001, 0, ())
        if action.key in self._hold_once:
            self._hold_once.remove(action.key)
            group = self.authority.groups[lane]
            min_cores = action.resources.min_cores
            group.claimed.get_obj().value += min_cores
            group.active.get_obj().value += 1
            self._held.append((worker, lane, min_cores, reply))
        else:
            self._replies.append((worker, reply))

    def receive(self, timeout: float = 0.0) -> list[tuple[int, WorkerReply]]:
        if self._replies:
            replies = list(self._replies)
            self._replies.clear()
            for worker, _ in replies:
                self.handles[worker].busy = None
            return replies
        if self._held:
            replies = []
            for worker, lane, min_cores, reply in self._held:
                group = self.authority.groups[lane]
                group.claimed.get_obj().value -= min_cores
                group.active.get_obj().value -= 1
                self.handles[worker].busy = None
                replies.append((worker, reply))
            self._held.clear()
            return replies
        return []

    def reclaim_attachments(self) -> None:
        pass

    def close(self, abort: bool = False) -> None:
        pass


def test_lanes1_expansion_refresh_lanes_does_not_evict_open_expansion_owner(tmp_path, monkeypatch):
    """With ``contig_lanes=1`` and multiple contigs, an open ``Expansion`` on contig 1 must keep its lane
    across ``refresh_lanes`` while contig 2 has higher-priority ready tasks (preventing AB-BA deadlock)."""
    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=1))
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: 1)
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (50, 100, 50))

    gov = memory.MemoryGovernor.create(diagnostic_directory=tmp_path)
    try:
        ctx = mp.get_context("fork")
        authority = LaneAuthority(ctx, cores=1, lanes=1, processes=1, chains=())

        k_c1 = TaskKey("obs", "contig", "c1")
        k_c2 = TaskKey("obs", "contig", "c2")
        k_c3 = TaskKey("obs", "contig", "c3")
        tasks = (
            Task(k_c1, _expand_in_memory, ("c1", "c1"), affinity="c1", resources=ResourceRequest(1, 1)),
            Task(k_c2, echo, ("c2-ok",), affinity="c2", resources=ResourceRequest(1, 1)),
            Task(k_c3, echo, ("c3-ok",), affinity="c3", resources=ResourceRequest(1, 1)),
        )
        # c1 runs first (20.0); c2 (10.0) and c3 (5.0) outrank c1's gather (default priority 0.0) at depth 0.
        priorities = {k_c1: 20.0, k_c2: 10.0, k_c3: 5.0}
        run = scheduler._GraphRun(
            tasks=tasks,
            cores=1,
            in_process=False,
            max_workers=1,
            initial_results=None,
            priorities=priorities,
            serial_order=(),
            contig_lanes=1,
            recycle_bytes=None,
            governor=gov,
            on_task=None,
            preload=(),
            chains=(),
            dynamic=True,
            _session=None,
            retain_intermediates=False,
        )
        assert run.prepare() is True
        assert run.lanes == 1
        fake_group = _InMemoryWorkerGroup(authority, gov, count=1)
        run.group = fake_group
        run.progress.start(fake_group, lambda: 0)

        saw_children_protected = False
        saw_gather_behind_c2 = False
        executed_order: list[str] = []
        passes = 0
        try:
            while run.pending or run.running or run.expansions:
                passes += 1
                assert passes <= 16, f"scheduler failed to make progress (owners={authority.owners})"
                ready = run.ready_tasks() if (run._queue_dirty or run.deferred or not run.running) else run._cached_ready

                if k_c1 in run.expansions and not run.running and not run.gathers:
                    # With children ready behind higher-priority c2, refresh_lanes must keep c1's lane.
                    run.refresh_lanes([k_c2, ready[0]])
                    assert authority.owners == {"c1": 0}
                    # When c1 has no ready or running tasks, its idle lane is released rather than pinned,
                    # while c2 remains blocked by the lane cap and cannot steal lane 0.
                    run.refresh_lanes([k_c2])
                    assert authority.owners == {}
                    # Once c1 has a ready child again, it immediately reclaims lane 0 ahead of c2.
                    run.refresh_lanes([k_c2, ready[0]])
                    assert authority.owners == {"c1": 0}
                    saw_children_protected = True

                if any(key in run.gathers for key in ready):
                    # Both c2 and c3 sort ahead of c1's depth-0 gather (priority 0.0), which previously
                    # caused refresh_lanes to evict c1 while dispatch_pass still blocked c2 on expansions.
                    assert ready[0] == k_c2 and any(key in run.gathers for key in ready[1:]), ready
                    saw_gather_behind_c2 = True

                run.refresh_lanes(ready)
                if k_c1 in run.expansions:
                    assert authority.owners == {"c1": 0}, f"open expansion owner evicted: {authority.owners}"

                dispatched, ready = run.dispatch_pass(ready)
                assert dispatched or run.running, (
                    f"AB-BA deadlock on pass {passes}: ready={ready}, owners={authority.owners}"
                )
                executed_order.extend(key.scope for key in run.running)
                run.receive(ready, dispatched)
        finally:
            run.progress.close()
            for token in (*run.requests.values(), *run.residents.values()):
                token.release()
            if run.injected_governor:
                memory.set_governor(run.previous_governor)

        assert saw_children_protected
        assert saw_gather_behind_c2
        assert run.results[k_c1] == 3
        assert run.results[k_c2] == "c2-ok"
        assert run.results[k_c3] == "c3-ok"
        # Contig 1's entire expansion (parent + 2 children + gather) completes before c2 and c3 run.
        assert executed_order == ["c1", "c1", "c1", "c1", "c2", "c3"]
    finally:
        gov.close()


def test_unowned_pedigree_like_expansion_releases_lane_at_lanes1_and_lanes2(tmp_path, monkeypatch):
    """An ``owner=None`` parent expanding into ``(scale[None], prepare_c1[c1], prepare_c2[c2])`` +
    ``gather[None]`` (mirroring ``stages/pedigree/tasks.py``) must release ``None``'s lane immediately once
    ``scale`` completes: no deadlock at ``lanes=1``, and zero lane/CPU leak at ``lanes=2``."""
    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (50, 100, 50))

    k_pedigree = TaskKey("pedigree", "run")
    k_scale = TaskKey("pedigree", "precheck")
    k_prep_c1 = TaskKey("pedigree", "prepare", "c1")
    k_prep_c2 = TaskKey("pedigree", "prepare", "c2")
    k_decision = TaskKey("pedigree", "decision")

    # (1) lanes=1: None releases lane 0 after scale completes so c1 then c2 run, then gather reclaims lane 0.
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=1))
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: 1)
    gov1 = memory.MemoryGovernor.create(diagnostic_directory=tmp_path)
    try:
        ctx = mp.get_context("fork")
        authority1 = LaneAuthority(ctx, cores=1, lanes=1, processes=1, chains=())
        run1 = scheduler._GraphRun(
            tasks=(Task(k_pedigree, _expand_pedigree_like, (1,), resources=ResourceRequest(1, 1)),),
            cores=1,
            in_process=False,
            max_workers=1,
            initial_results=None,
            priorities=None,
            serial_order=(),
            contig_lanes=1,
            recycle_bytes=None,
            governor=gov1,
            on_task=None,
            preload=(),
            chains=(),
            dynamic=True,
            _session=None,
            retain_intermediates=False,
        )
        assert run1.prepare() is True
        assert run1.lanes == 1
        group1 = _InMemoryWorkerGroup(authority1, gov1, count=1)
        run1.group = group1
        run1.progress.start(group1, lambda: 0)

        order1: list[TaskKey] = []
        released_after_scale = False
        reclaimed_for_gather = False
        passes = 0
        try:
            while run1.pending or run1.running or run1.expansions:
                passes += 1
                assert passes <= 12, f"pedigree lanes=1 deadlocked (owners={authority1.owners})"
                ready = (
                    run1.ready_tasks()
                    if (run1._queue_dirty or run1.deferred or not run1.running)
                    else run1._cached_ready
                )
                run1.refresh_lanes(ready)
                if k_scale in run1.results and k_prep_c1 in ready:
                    assert authority1.owners == {"c1": 0}, f"None held lane 0 after scale: {authority1.owners}"
                    released_after_scale = True
                if k_decision in ready:
                    assert authority1.owners == {None: 0}, f"gather did not reclaim lane 0: {authority1.owners}"
                    reclaimed_for_gather = True
                dispatched, ready = run1.dispatch_pass(ready)
                assert dispatched or run1.running, (
                    f"pedigree lanes=1 stalled on pass {passes}: ready={ready}, owners={authority1.owners}"
                )
                order1.extend(run1.running)
                run1.receive(ready, dispatched)
        finally:
            run1.progress.close()
            for token in (*run1.requests.values(), *run1.residents.values()):
                token.release()
            if run1.injected_governor:
                memory.set_governor(run1.previous_governor)

        assert released_after_scale and reclaimed_for_gather
        assert order1 == [k_pedigree, k_scale, k_prep_c1, k_prep_c2, k_decision]
        assert run1.results[k_pedigree] == ("scale-ok", ("c1-prep", "c2-prep"))
    finally:
        gov1.close()

    # (2) lanes=2 (cores=4): scale finishes while prepare_c1 is still running on lane 1; None must release
    # lane 0 immediately so c1 and c2 occupy both lanes concurrently with all 4 CPUs (zero lane/CPU leak).
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=4))
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: 4)
    gov2 = memory.MemoryGovernor.create(diagnostic_directory=tmp_path)
    try:
        ctx = mp.get_context("fork")
        authority2 = LaneAuthority(ctx, cores=4, lanes=2, processes=2, chains=())
        run2 = scheduler._GraphRun(
            tasks=(Task(k_pedigree, _expand_pedigree_like, (4,), resources=ResourceRequest(1, 4)),),
            cores=4,
            in_process=False,
            max_workers=2,
            initial_results=None,
            priorities=None,
            serial_order=(),
            contig_lanes=2,
            recycle_bytes=None,
            governor=gov2,
            on_task=None,
            preload=(),
            chains=(),
            dynamic=True,
            _session=None,
            retain_intermediates=False,
        )
        assert run2.prepare() is True
        assert run2.lanes == 2
        group2 = _InMemoryWorkerGroup(authority2, gov2, count=2, hold_once=(k_prep_c1,))
        run2.group = group2
        run2.progress.start(group2, lambda: 0)

        saw_dual_prepare = False
        saw_solo_widen = False
        saw_gather_full_node = False
        passes = 0
        try:
            while run2.pending or run2.running or run2.expansions:
                passes += 1
                assert passes <= 12, f"pedigree lanes=2 failed to progress (owners={authority2.owners})"
                ready = (
                    run2.ready_tasks()
                    if (run2._queue_dirty or run2.deferred or not run2.running)
                    else run2._cached_ready
                )
                run2.refresh_lanes(ready)
                if k_scale in run2.results and k_prep_c1 in run2.running and k_prep_c2 in ready:
                    assert None not in authority2.owners, f"None leaked a lane after scale: {authority2.owners}"
                    assert set(authority2.owners) == {"c1", "c2"}, authority2.owners
                if k_scale in run2.results and k_prep_c2 in run2.results and k_prep_c1 in run2.running:
                    assert authority2.owners == {"c1": 1}, authority2.owners
                    assert authority2.state.claims[1] == 4
                    saw_solo_widen = True
                dispatched, ready = run2.dispatch_pass(ready)
                assert dispatched or run2.running, (
                    f"pedigree lanes=2 stalled on pass {passes}: ready={ready}, owners={authority2.owners}"
                )
                if {k_prep_c1, k_prep_c2} <= run2.running.keys():
                    assert None not in authority2.owners
                    assert set(authority2.owners) == {"c1", "c2"}
                    assert sorted(authority2.state.claims) == [2, 2]
                    saw_dual_prepare = True
                if k_decision in run2.running:
                    assert authority2.owners == {None: 0}
                    assert authority2.state.claims[0] == 4
                    saw_gather_full_node = True
                run2.receive(ready, dispatched)
        finally:
            run2.progress.close()
            for token in (*run2.requests.values(), *run2.residents.values()):
                token.release()
            if run2.injected_governor:
                memory.set_governor(run2.previous_governor)

        assert saw_dual_prepare and saw_solo_widen and saw_gather_full_node
        assert run2.results[k_pedigree] == ("scale-ok", ("c1-prep", "c2-prep"))
    finally:
        gov2.close()


def test_lanes1_idle_expansion_waiting_on_unowned_task_yields_to_unowned_not_peer_contig(tmp_path, monkeypatch):
    """At ``lanes=1``, when open expansion ``c1`` has no ready child because it depends on ready ``owner=None``
    task ``X`` (and higher-priority ``c2`` is also ready), ``c1`` must yield lane 0 to ``X`` (not ``c2``),
    withdraw any stale expected contender on ``c1``, and finish ``c1``'s child + gather before ``c2`` runs."""
    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=1))
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: 1)
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (50, 100, 50))

    gov = memory.MemoryGovernor.create(diagnostic_directory=tmp_path)
    try:
        ctx = mp.get_context("fork")
        authority = LaneAuthority(ctx, cores=1, lanes=1, processes=1, chains=())

        k_c1 = TaskKey("obs", "expand", "c1")
        k_c2 = TaskKey("obs", "work", "c2")
        k_x = TaskKey("obs", "shared")
        k_c1_child = TaskKey("obs", "c1.child", "c1")
        k_c1_gather = TaskKey("obs", "c1.gather", "c1")
        tasks = (
            Task(k_c1, _expand_waiting_on_unowned, (k_x, "c1"), affinity="c1", resources=ResourceRequest(1, 1)),
            Task(k_c2, echo, ("c2-ok",), affinity="c2", resources=ResourceRequest(1, 1)),
            Task(k_x, echo, ("from-X",), resources=ResourceRequest(1, 1)),
        )
        # c1 runs first (30.0); c2 (20.0) outranks both X (10.0) and c1's depth-0 gather (0.0).
        priorities = {k_c1: 30.0, k_c2: 20.0, k_x: 10.0}
        run = scheduler._GraphRun(
            tasks=tasks,
            cores=1,
            in_process=False,
            max_workers=1,
            initial_results=None,
            priorities=priorities,
            serial_order=(),
            contig_lanes=1,
            recycle_bytes=None,
            governor=gov,
            on_task=None,
            preload=(),
            chains=(),
            dynamic=True,
            _session=None,
            retain_intermediates=False,
        )
        assert run.prepare() is True
        assert run.lanes == 1
        fake_group = _InMemoryWorkerGroup(authority, gov, count=1)
        run.group = fake_group
        run.progress.start(fake_group, lambda: 0)

        executed_order: list[TaskKey] = []
        yielded_to_x = False
        passes = 0
        try:
            while run.pending or run.running or run.expansions:
                passes += 1
                assert passes <= 12, f"scheduler failed to make progress (owners={authority.owners})"
                ready = (
                    run.ready_tasks() if (run._queue_dirty or run.deferred or not run.running) else run._cached_ready
                )

                if k_c1 in run.expansions and k_x in ready:
                    # Both c2 (higher priority) and X (owner=None) are ready; c1's child is blocked on X.
                    assert ready == [k_c2, k_x], ready
                    # Inject a stale expected contender on c1's idle lane to prove refresh_lanes withdraws
                    # self.expected using active_running only (not open expansions).
                    authority.groups[0].dispatch_contender()
                    run.expected[k_c1_child] = 0
                    run.refresh_lanes(ready)
                    assert run.expected == {}
                    assert authority.groups[0].arriving() == 0
                    assert authority.owners == {None: 0}, f"c1 did not yield lane 0 to X: {authority.owners}"
                    yielded_to_x = True
                else:
                    run.refresh_lanes(ready)

                dispatched, ready = run.dispatch_pass(ready)
                assert dispatched or run.running, (
                    f"deadlock on pass {passes}: ready={ready}, owners={authority.owners}"
                )
                executed_order.extend(run.running)
                run.receive(ready, dispatched)
        finally:
            run.progress.close()
            for token in (*run.requests.values(), *run.residents.values()):
                token.release()
            if run.injected_governor:
                memory.set_governor(run.previous_governor)

        assert yielded_to_x
        assert executed_order == [k_c1, k_x, k_c1_child, k_c1_gather, k_c2]
        assert run.results[k_c1] == "from-X"
        assert run.results[k_c2] == "c2-ok"
    finally:
        gov.close()
