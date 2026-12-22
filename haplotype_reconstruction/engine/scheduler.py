"""Execute dependency graphs, expansions and bounded affinity sessions.

Solo widening lets the only runnable task use the node's free CPUs up to
its declared maximum. Ready peers enter the lane accounting before it
rebalances, and live teams return their loans at work boundaries.
"""

from __future__ import annotations

import bisect
import contextlib
import heapq
import logging
import math
import re
import signal
import threading
import time
from collections import deque
from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from ..core.errors import InvariantError, ResourceError, SettingsError
from .cooperation import HEARTBEAT_SECONDS, POLL_SECONDS, Deferred
from .cpu import CPU_POLL_SECONDS, FixedBudget, read_counter
from .graph import (
    RELEASED_RESULT,
    Expansion,
    PackedCall,
    ResultRef,
    Task,
    TaskKey,
    _readonly,
    _references,
    cyclic_keys,
    dependency_order,
    resolve_results,
)
from .lanes import CONTIG_LANE_CORES, ChainPlan
from .memory import (
    GIB,
    POLL_SECONDS as MEMORY_POLL_SECONDS,
    WAKE_SECONDS,
    AdmissionToken,
    MemoryGovernor,
    _self_io_bytes,
    current_governor,
    memory_governor,
    set_governor,
    tasks_executing,
)
from .runtime import (
    RunInterrupted,
    _is_importable,
    affinity_cpus,
    configure_worker,
    current_settings,
    signal_boundary,
    start,
)

if TYPE_CHECKING:
    from .workers import WorkerGroup

_LOG = logging.getLogger(__name__)
_LABEL_DIGITS_RE = re.compile(r"[0-9]+")
_WS_BITS = 62
_WS_MAX = (1 << _WS_BITS) - 1


class _WsTrie:
    """Exact 62-bit binary trie mapping positive working_set_bytes to (count, demand) in O(1) time."""

    __slots__ = ("root",)

    def __init__(self) -> None:
        self.root: list[Any] = [None, None, 0, 0]

    def __bool__(self) -> bool:
        return self.root[2] > 0

    def add(self, ws: int, d_cnt: int, d_dem: int) -> None:
        key = _WS_MAX if ws > _WS_MAX else ws
        node = self.root
        node[2] += d_cnt
        node[3] += d_dem
        for shift in range(_WS_BITS - 1, -1, -1):
            bit = (key >> shift) & 1
            child = node[bit]
            if child is None:
                if d_cnt <= 0:
                    return
                child = [None, None, 0, 0]
                node[bit] = child
            child[2] += d_cnt
            child[3] += d_dem
            if child[2] <= 0:
                node[bit] = None
                return
            node = child

    def max_key(self) -> int:
        node = self.root
        if node[2] <= 0:
            return 0
        key = 0
        for shift in range(_WS_BITS - 1, -1, -1):
            right = node[1]
            if right is not None and right[2] > 0:
                key |= 1 << shift
                node = right
            else:
                left = node[0]
                if left is None or left[2] <= 0:
                    break
                node = left
        return key

    def sum_ge(self, headroom: int) -> tuple[int, int]:
        node = self.root
        if node[2] <= 0:
            return 0, 0
        if headroom <= 0:
            return node[2], node[3]
        if headroom > _WS_MAX:
            return 0, 0
        cnt = 0
        dem = 0
        for shift in range(_WS_BITS - 1, -1, -1):
            if (headroom >> shift) & 1:
                node = node[1]
            else:
                right = node[1]
                if right is not None and right[2] > 0:
                    cnt += right[2]
                    dem += right[3]
                node = node[0]
            if node is None or node[2] <= 0:
                return cnt, dem
        return cnt + node[2], dem + node[3]


class _DequeList(deque):
    """Deque supporting list-style ``pop(0)`` in O(1) for direct external callers/tests."""

    __slots__ = ("_on_pop",)

    def __init__(self, iterable: Any = (), *, on_pop: Callable[[Any], None] | None = None):
        super().__init__(iterable)
        self._on_pop = on_pop

    def pop(self, index: int = -1) -> Any:
        if index == 0:
            item = self.popleft()
        elif index == -1 or index == len(self) - 1:
            item = super().pop()
        else:
            item = self[index]
            del self[index]
        if self._on_pop is not None:
            self._on_pop(item)
        return item


class _CombinedContains:
    """Zero-copy union view supporting membership checks without copying O(T) key sets."""

    __slots__ = ("_left", "_right")

    def __init__(self, left: Container[Any], right: Container[Any]):
        self._left = left
        self._right = right

    def __contains__(self, item: object) -> bool:
        return item in self._left or item in self._right


def _memory_label(key: TaskKey) -> str:
    """Normalize a task key to an O(1)-cardinality memory-governor label (no per-chunk numeric IDs)."""
    unit = str(key.unit)
    while unit.endswith(".gather"):
        unit = unit[:-7]
    unit = unit.split(":", 1)[0]
    unit = _LABEL_DIGITS_RE.sub("", unit).strip("._-") or "task"
    return f"{key.stage}.{unit}"


def _resolved_task(task: Task, results: Mapping[TaskKey, Any]) -> Task:
    if len(task.args) == 1 and type(task.args[0]) is PackedCall:
        # Packed by the worker that expanded it: its references were recorded there; their values go beside it.
        packed = task.args[0]
        return (
            replace(task, args=(packed, tuple(resolve_results(ResultRef(key), results) for key in packed.refs)))
            if packed.refs
            else task
        )
    return replace(task, args=resolve_results(task.args, results), kwargs=resolve_results(task.kwargs, results))


def _lane_reserved(counters: Any, lane_total: int) -> int:
    """CPUs reserved for runtime-straggler teams in a lane (bounded by half the lane total)."""
    rt_cpus = counters.runtime_cpus.value
    return max(counters.effective_reserved(), min(rt_cpus, lane_total // 2) - 1 if rt_cpus > 0 else 0)


def _precompleted() -> None:
    """Validation-only node representing an identity-checked published prerequisite."""


class TaskSession:
    """Keep affinity state across bounded graph batches under one engine authority.

    The caller owns each returned result mapping and may discard it before the next
    batch. The session retains only workers, admission tokens and completed chain
    keys; it never accumulates result arrays. Dependencies across batches must be
    passed explicitly as initial_results or as resident handles in task arguments.
    Closing the context releases every retained state, including after failure.
    Sessions belong at the coordinator boundary; executing tasks return Expansion.
    """

    def __init__(
        self,
        cores: int,
        *,
        max_workers: int | None = None,
        in_process: bool = False,
        contig_lanes: int | None = None,
        recycle_bytes: int | None = None,
        governor: MemoryGovernor | None = None,
        preload: Sequence[str] = (),
        chains: Sequence[ChainPlan] = (),
        dynamic: bool = True,
    ):
        self.cores, self.max_workers, self.in_process = cores, max_workers, in_process
        self.contig_lanes, self.recycle_bytes = contig_lanes, recycle_bytes
        self.preload, self.chains, self.dynamic = tuple(preload), tuple(chains), dynamic
        self.governor = governor
        self.group: WorkerGroup | None = None
        self.residents: dict[tuple[int, str], AdmissionToken] = {}
        self.chain_keys = {key for chain in chains for key in chain.tasks}
        self.completed: set[TaskKey] = set()
        self.active = self.running = self.closed = False

    def __enter__(self) -> TaskSession:
        if self.active or self.closed:
            raise SettingsError("task session cannot be reopened")
        self.active = True
        return self

    def run(
        self,
        tasks: Sequence[Task],
        *,
        initial_results: Mapping[TaskKey, Any] | None = None,
        priorities: Mapping[TaskKey, float] | None = None,
        serial_order: Sequence[str] = (),
        on_task: Callable[[Task, Any], None] | None = None,
        retain_intermediates: bool = False,
    ) -> dict[TaskKey, Any]:
        """Run one bounded batch; no implicit results survive from earlier batches."""
        if not self.active or self.closed or self.running:
            raise SettingsError("task session must be open and idle")
        self.running = True
        try:
            return run_graph(
                tasks,
                cores=self.cores,
                max_workers=self.max_workers,
                in_process=self.in_process,
                contig_lanes=self.contig_lanes,
                recycle_bytes=self.recycle_bytes,
                preload=self.preload,
                chains=self.chains,
                dynamic=self.dynamic,
                governor=self.governor,
                initial_results=initial_results,
                priorities=priorities,
                serial_order=serial_order,
                on_task=on_task,
                retain_intermediates=retain_intermediates,
                _session=self,
            )
        except BaseException:
            self.close(abort=True)
            raise
        finally:
            self.running = False

    def close(self, *, abort: bool = False) -> None:
        """Reap this session's workers and release its resident tokens exactly once."""
        if self.closed:
            return
        self.closed, self.active = True, False
        if self.group is not None:
            self.group.close(abort=abort)
        for token in self.residents.values():
            token.release()
        self.residents.clear()
        if self.in_process:
            from .workers import release_local_state

            release_local_state()

    def __exit__(self, kind: Any, error: Any, traceback: Any) -> None:
        self.close(abort=error is not None)


class _GraphProgress:
    """Low-volume observation of existing accounting, never a scheduling input.

    Counts are executor calls (including expansion and gather calls). Totals grow
    as expansions reveal work. CPU slots are claims, not an OS utilisation sample;
    memory is the governor's existing sampled live value. The timer also covers a
    long in-process call, where the coordinator cannot poll.
    """

    INTERVAL_SECONDS = 600.0

    def __init__(self, tasks, running, expansions, cores, governor):
        self.enabled = _LOG.isEnabledFor(logging.INFO)
        self.running, self.expansions = running, expansions
        self.cores, self.governor, self.group = cores, governor, None
        self.rows: dict[tuple[str, str], list[int]] = {}
        self.candidates: set[tuple[str, str]] = set()
        self.lock = threading.RLock()
        self.closed = False
        self.timer: threading.Timer | None = None
        self.last_heartbeat = time.monotonic()
        self.add(tasks)

    def add(self, tasks):
        if not self.enabled:
            return
        with self.lock:
            for task in tasks:
                key = (task.key.stage, task.key.scope)
                self.rows.setdefault(key, [0, 0])[1] += 1

    def finished(self, key):
        if not self.enabled:
            return
        with self.lock:
            stage = (key.stage, key.scope)
            # A call this observer was never shown still counts; progress must never fail a run.
            row = self.rows.setdefault(stage, [0, 0])
            row[0] += 1
            row[1] = max(row[1], row[0])
            if row[0] == row[1]:
                self.candidates.add(stage)

    def start(self, group, cpu_slots):
        self.group = group
        self.cpu_slots = cpu_slots
        if self.enabled:
            self._arm()

    def _arm(self):
        self.timer = threading.Timer(self.INTERVAL_SECONDS, self._tick)
        self.timer.daemon = True
        self.timer.start()

    def _tick(self):
        with self.lock:
            if self.closed:
                return
            self.emit(periodic=True)
            self._arm()

    def heartbeat(self):
        """Observe a wholly deferred frontier; retries do not reset its cadence."""
        if not self.enabled:
            return
        with self.lock:
            now = time.monotonic()
            if not self.closed and now - self.last_heartbeat >= HEARTBEAT_SECONDS:
                self.emit(periodic=True)
                self.last_heartbeat = now

    def emit(self, *, periodic=False):
        if not self.enabled:
            return
        try:
            self._emit(periodic)
        except Exception:  # a progress line is diagnostics: it must never fail or stall a run
            _LOG.debug("progress line failed", exc_info=True)

    def _emit(self, periodic):
        with self.lock:
            if self.closed or (not periodic and not self.candidates):
                return
            suspended = {(key.stage, key.scope) for key in self.expansions.copy()}
            done = {key for key in self.candidates - suspended if self.rows[key][0] == self.rows[key][1]}
            if not periodic and not done:
                return
            running = tuple(self.running.copy())
            parts = [
                f"{stage} {scope} {self.rows[stage, scope][0]}/{self.rows[stage, scope][1]} done"
                for stage, scope in sorted(done)
            ]
            if periodic:
                stages: dict[str, list[int]] = {}
                for (stage, _), (completed, total) in self.rows.items():
                    row = stages.setdefault(stage, [0, 0])
                    row[0] += completed
                    row[1] += total
                parts.extend(
                    f"{stage} {completed}/{total} known ({sum(k.stage == stage for k in running)} running)"
                    for stage, (completed, total) in sorted(stages.items())
                    if completed < total
                )
            self.candidates.difference_update(done)
            if not parts:
                return
            cpu = (
                sum(c.claimed.get_obj().value for c in self.group.authority.groups)
                if self.group is not None
                else self.cpu_slots()
            )
            # Aligned reads of the existing sample; no process traversal, new
            # sample, admission lock, task-log read or CPU rebalance.
            live, limit = self.governor.pressure_sample()
            track = tasks_executing()
            before = _self_io_bytes() if track else 0
            _LOG.info(
                "[progress] %s; running %d tasks; CPU %d/%d slots claimed; memory %.2f/%.2f GiB",
                "; ".join(parts),
                len(running),
                cpu,
                self.cores,
                live / GIB,
                limit / GIB,
            )
            if track:
                self.governor._record_diagnostic_io(_self_io_bytes() - before)

    def close(self):
        with self.lock:
            self.closed = True
            if self.timer is not None:
                self.timer.cancel()


def run_graph(
    tasks: Sequence[Task],
    *,
    cores: int = 1,
    in_process: bool = True,
    max_workers: int | None = None,
    initial_results: Mapping[TaskKey, Any] | None = None,
    priorities: Mapping[TaskKey, float] | None = None,
    serial_order: Sequence[str] = (),
    contig_lanes: int | None = None,
    recycle_bytes: int | None = None,
    governor: MemoryGovernor | None = None,
    on_task: Callable[[Task, Any], None] | None = None,
    preload: Sequence[str] = (),
    chains: Sequence[ChainPlan] = (),
    dynamic: bool = True,
    _session: TaskSession | None = None,
    retain_intermediates: bool = False,
) -> dict[TaskKey, Any]:
    """Execute static and expanded tasks under one pressure/CPU authority."""
    return _GraphRun(
        tasks,
        cores=cores,
        in_process=in_process,
        max_workers=max_workers,
        initial_results=initial_results,
        priorities=priorities,
        serial_order=serial_order,
        contig_lanes=contig_lanes,
        recycle_bytes=recycle_bytes,
        governor=governor,
        on_task=on_task,
        preload=preload,
        chains=chains,
        dynamic=dynamic,
        _session=_session,
        retain_intermediates=retain_intermediates,
    ).run()


@dataclass
class _GraphRun:
    """One graph authority and the state shared by its dispatch steps."""

    tasks: Sequence[Task]
    cores: int
    in_process: bool
    max_workers: int | None
    initial_results: Mapping[TaskKey, Any] | None
    priorities: Mapping[TaskKey, float] | None
    serial_order: Sequence[str]
    contig_lanes: int | None
    recycle_bytes: int | None
    governor: MemoryGovernor | None
    on_task: Callable[[Task, Any], None] | None
    preload: Sequence[str]
    chains: Sequence[ChainPlan]
    dynamic: bool
    _session: TaskSession | None
    retain_intermediates: bool

    def prepare(self):
        """Validate the initial graph and establish this run's state."""
        # A failed in-process task can leave a native child thread unwinding. Python
        # cannot interrupt that call; refuse a second authority until it has exited.
        if tasks_executing():
            raise SettingsError(
                "an executing task must return Expansion; nested or overlapping graph executors are not allowed"
            )
        self.deferred: dict[TaskKey, float] = {}
        self.tasks = tuple(self.tasks)
        self.results = dict(self.initial_results or {})
        if set(self.results) & {task.key for task in self.tasks}:
            raise SettingsError("initial results and scheduled task keys overlap")
        self.public_keys = set(self.results) | {task.key for task in self.tasks}
        self.original_order = dependency_order((*self.tasks, *(Task(key, _precompleted) for key in self.results)))
        if self.cores < 1 or self.cores > affinity_cpus():
            raise ResourceError(f"requested {self.cores} CPUs; available affinity is {affinity_cpus()}")
        if self.max_workers is not None and self.max_workers < 1:
            raise SettingsError("max_workers must be positive")
        for task in self.tasks:
            if task.resources.min_cores > self.cores:
                raise ResourceError(f"{task.key}: CPU minimum exceeds allocation")
        if not self.tasks:
            return False
        configure_worker(self.cores)
        settings = current_settings()
        if settings is None:
            start(self.cores, preload=self.preload)
        elif settings.cores < self.cores:
            raise ResourceError("runtime CPU ceiling is smaller than this graph")

        self.previous_governor = current_governor()
        self.injected_governor = self.governor is not None
        if self.injected_governor:
            set_governor(self.governor)
        self.governor = memory_governor()
        if self._session is not None:
            self._session.governor = self.governor
        self.count = min(self.cores, self.max_workers or self.cores)
        if self.contig_lanes is not None and self.contig_lanes < 1:
            raise SettingsError("contig_lanes must be positive")
        self.lanes = (
            1
            if self.serial_order
            else max(
                1,
                min(
                    self.count,
                    max(1, self.cores // CONTIG_LANE_CORES) if self.contig_lanes is None else self.contig_lanes,
                ),
            )
        )
        # Elastic lane pool ceiling when contig_lanes is automatic ("auto") and dynamic: allows narrow/I/O-bound
        # stages to open additional lanes without starving cores while heavy/expanding stages stay at self.lanes.
        self._max_lanes = (
            self.lanes
            if (self.serial_order or self.contig_lanes is not None or not self.dynamic)
            else min(self.count, max(self.lanes, min(16, self.count)))
        )
        self.indexed = {task.key: task for task in self.tasks}
        self.writers = {output: task.key for task in self.tasks for output in task.outputs}
        self.pending = set(self.indexed)
        self.requests: dict[TaskKey, AdmissionToken] = {}
        self._pending_waiters: set[TaskKey] = set()
        self._requests_tracked: int = 0
        self.gathers: dict[TaskKey, tuple[TaskKey, int]] = {}
        self.expansions: dict[TaskKey, tuple[tuple[TaskKey, ...], Task, int]] = {}
        self.parents: dict[TaskKey, TaskKey] = {}
        self.depths = {key: 0 for key in self.indexed}
        self.running: dict[TaskKey, int] = {}
        # A task's lane owner is its affinity, else the contig chain it belongs to (ENG-23 chains name every discovery,
        # selection, assembly, painting and refit task of a contig): affinity-free block tasks share their contig's lane,
        # weight and straggler floor without being pinned to one worker. Distinct contig owners keep unrelated
        # block tasks from sharing a single lane.
        self.chain_owners = {key: chain.affinity for chain in self.chains for key in chain.tasks}
        self.owners: dict[TaskKey, str | None] = {
            key: task.affinity if task.affinity is not None else self.chain_owners.get(key)
            for key, task in self.indexed.items()
        }
        self.assigned_lanes: dict[TaskKey, int] = {}
        self.expected: dict[TaskKey, int] = {}  # unsent ready tasks counted as arriving for the free workers, by lane
        self.residents: dict[tuple[int, str], AdmissionToken] = {} if self._session is None else self._session.residents
        self.rank: dict[str | None, int] = {scope: index for index, scope in enumerate(self.serial_order)}
        self.costs: dict[str | None, float] = {chain.affinity: chain.weight for chain in self.chains}
        self.priorities = (
            {key: self.costs.get(self.owners[key], 0.0) for key in self.indexed}
            if self.priorities is None
            else dict(self.priorities)
        )
        self.group: WorkerGroup | None = None if self._session is None else self._session.group
        self.stopped = False
        self.learned_cost: dict[tuple[str, str, str], tuple[float, int]] = {}
        self._learned_cpu: dict[tuple[str, str, str], tuple[float, float, int, float, int]] = {}
        self._zero_cost_kinds: set[tuple[str, str, str]] = set()
        self._pending_floors: dict[str | None, int] = {}
        self._memory_blocked: set[TaskKey] = set()
        self._blocked_in_bucket: dict[tuple[Any, ...], int] = {}
        self._blocked_in_owner: dict[str | None, int] = {}
        self._blocked_synced_len: int = 0
        self._blocked_version: int = 0
        self._waiter_version: int = 0
        self._bypass_index_cache: Any = None
        self._blocked_owner_cache: tuple[bool, int, int, dict[str | None, list[int]]] | None = None
        self._memory_released_seen: int = self.governor._released()
        self._memory_blocked_at: float = 0.0
        self._memory_blocked_live: int = 0
        self._memory_gate_blocked: bool = False
        self._memory_gate_depth: int = -1
        self._memory_gate_tid: int = 0
        # Event-driven Kahn dependency tracking + per-bucket min-heaps grouped by cost_kind.
        self._remaining_deps: dict[TaskKey, int] = {}
        self._dependents: dict[TaskKey, list[TaskKey]] = {}
        self._expansion_remaining: dict[TaskKey, int] = {}
        self._child_expansion: dict[TaskKey, TaskKey] = {}
        self._waiting_gather_dependents: dict[TaskKey, set[TaskKey]] = {}
        self._waiting_gather_parent: dict[TaskKey, TaskKey] = {}
        self._ref_counts: dict[TaskKey, int] = {}
        self._task_refs: dict[TaskKey, tuple[TaskKey, ...]] = {}
        self._owner_pending_count: dict[str | None, int] = {}
        for key in self.pending:
            owner = self.owners[key]
            self._owner_pending_count[owner] = self._owner_pending_count.get(owner, 0) + 1
        self._pending_tracked: int = len(self.pending)
        self._owner_running_count: dict[str | None, int] = {}
        self._running_tracked: int = 0
        self._active_pinned: set[str] = set()
        self._worker_pinned_active: dict[int, set[str]] = {}
        self._pinned_buckets: set[tuple[Any, ...]] = set()
        self._pinned_group: Any = None
        self._affinities_tracked: int = -1
        self._worker_residents: dict[int, set[str]] = {}
        for worker_idx, aff in self.residents:
            self._worker_residents.setdefault(worker_idx, set()).add(aff)
        self._residents_tracked: int = len(self.residents)
        self._ready_set: set[TaskKey] = set()
        self._ready_in_heap: set[TaskKey] = set()
        self._ready_key_bucket: dict[TaskKey, tuple[Any, ...]] = {}
        self._ready_buckets: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
        self._bucket_count: dict[tuple[Any, ...], int] = {}
        self._bucket_ws_heap: dict[tuple[Any, ...], list[tuple[int, TaskKey]]] = {}
        self._bucket_top: dict[tuple[Any, ...], TaskKey] = {}
        self._bucket_ver: dict[tuple[Any, ...], int] = {}
        self._bucket_ver_seq: int = 0
        self._owner_buckets: dict[str | None, set[tuple[Any, ...]]] = {}
        self._gather_buckets: set[tuple[Any, ...]] = set()
        self._kind_heaps: dict[Any, list[tuple[Any, ...]]] = {}
        self._ready_zero_counts: dict[tuple[str, str, str], int] = {}
        self._owner_ready_count: dict[str | None, int] = {}
        self._owner_ready_demand: dict[str | None, int] = {}
        self._owner_ready_gather_count: dict[str | None, int] = {}
        self._owner_ready_ws: dict[str | None, _WsTrie] = {}
        self._owner_ready_ws_total: dict[str | None, list[int]] = {}
        self._deferred_heap: list[tuple[float, TaskKey]] = []
        self._deferred_logged: set[TaskKey] = set()
        self._internal_pop: bool = False
        self._ready_sorted: _DequeList = _DequeList(on_pop=self._on_ready_sorted_pop)
        self._ready_order_keys: _DequeList = _DequeList()
        self._ready_sorted_valid: bool = False
        self._sorted_pending: list[TaskKey] = []
        self._newly_ready: list[TaskKey] = []
        self._ready_needs_resort: bool = False
        self._ready_compact: bool = False
        self._lanes_dirty: bool = True
        self._last_lanes_sig: tuple[Any, ...] | None = None
        self._last_lane_cap: int = self.lanes
        self._results_seen: set[TaskKey] = set(self.results)
        for task in self.tasks:
            self._register_task_deps(task)
        self._queue_dirty = True
        self._cached_ready: list[TaskKey] = []

        self.progress = _GraphProgress(self.tasks, self.running, self.expansions, self.cores, self.governor)

        return True

    def cancel(self):
        self.stopped = True

    def _task_kind(self, task: Task) -> tuple[str, str, str]:
        return (task.key.stage, task.function.__module__, task.function.__qualname__)

    def _effective_width(self, task: Task) -> int:
        declared = min(self.cores, max(1, int(task.resources.max_cores)))
        stats = self._learned_cpu.get(self._task_kind(task))
        if stats is not None:
            sum_cpu, sum_wall, max_peak, sum_granted, samples = stats
            if samples >= 1 and sum_wall >= 0.05:
                # Never treat a wide, CPU-bound or memory-heavy stage as narrow just because a smaller
                # lane grant or headroom clamp reduced cpu/wall (avoids opening extra lanes in a feedback
                # spiral that starves painting/repaint of threads and read-state batch RAM).
                if declared >= CONTIG_LANE_CORES and (
                    (sum_granted > 0.0 and sum_cpu / sum_granted >= 0.5)
                    or max_peak >= (8 << 30)
                ):
                    return declared
                return min(declared, max(1, math.ceil(sum_cpu / sum_wall)))
        return declared

    def _learned_peak_bytes(self, task: Task) -> int:
        stats = self._learned_cpu.get(self._task_kind(task))
        return 0 if stats is None else stats[2]

    def _effective_lane_cap(self, ready: Sequence[TaskKey], active_affinities: set[str | None]) -> int:
        if self.serial_order:
            return 1
        if (
            self._max_lanes <= self.lanes
            or self.expansions
            or self.governor.under_pressure()
        ):
            return self.lanes
        fitted = len(active_affinities)
        if fitted >= self._max_lanes:
            return self._max_lanes
        active_eff = sum(self._effective_width(self.indexed[k]) for k in self.running)
        live, limit = self.governor.pressure_sample()
        mem_cap = int(0.75 * limit) if limit > 0 else 0
        seen_owners: set[str | None] = set(active_affinities)
        for k in ready:
            if k in self._memory_blocked:
                continue
            owner = self.owners[k]
            if owner is None or owner in seen_owners:
                continue
            seen_owners.add(owner)
            task = self.indexed[k]
            width = self._effective_width(task)
            est_mem = max(int(task.resources.working_set_bytes), self._learned_peak_bytes(task))
            if (
                width < CONTIG_LANE_CORES
                and active_eff + width <= self.cores
                and (mem_cap <= 0 or live + est_mem < mem_cap)
            ):
                active_eff += width
                live += est_mem
                fitted += 1
                if fitted >= self._max_lanes:
                    break
        return min(self._max_lanes, max(self.lanes, fitted))

    def _active_affinities(self) -> set[str | None]:
        return {owner for k in (*self.running, *self.expansions) if (owner := self.owners.get(k)) is not None}

    def _prune_residents(self, worker: int, retained: Container[str], *, record: bool = True) -> None:
        if len(self.residents) != self._residents_tracked:
            self._worker_residents.clear()
            for w_idx, aff in self.residents:
                self._worker_residents.setdefault(w_idx, set()).add(aff)
            self._residents_tracked = len(self.residents)
        held = self._worker_residents.get(worker)
        if not held:
            return
        for aff in tuple(held):
            if aff not in retained:
                resident = self.residents.pop((worker, aff), None)
                if resident is not None:
                    resident.release(record=record)
                    self._residents_tracked -= 1
                held.discard(aff)
        if not held:
            self._worker_residents.pop(worker, None)

    def _settle_token(self, task: Task, worker: int, token: AdmissionToken, reply: Any) -> None:
        assert self.governor is not None
        if (
            task.affinity is not None
            and task.affinity in reply.resident_affinities
            and (worker, task.affinity) not in self.residents
        ):
            self.governor.rest(token.id)
            self.residents[worker, task.affinity] = token
            self._worker_residents.setdefault(worker, set()).add(task.affinity)
            self._residents_tracked += 1
        else:
            token.release(reply.peak_bytes)

    def _set_request(self, key: TaskKey, token: AdmissionToken) -> None:
        self.requests[key] = token
        if key in self.pending and key not in self.gathers:
            self._pending_waiters.add(key)
        else:
            self._pending_waiters.discard(key)
        self._requests_tracked = len(self.requests)
        self._waiter_version += 1

    def _pop_request(self, key: TaskKey) -> AdmissionToken | None:
        token = self.requests.pop(key, None)
        self._pending_waiters.discard(key)
        self._requests_tracked = len(self.requests)
        self._waiter_version += 1
        return token

    def _sync_pending_waiters(self) -> set[TaskKey]:
        if len(self.requests) != self._requests_tracked:
            pending = self.pending
            gathers = self.gathers
            self._pending_waiters = {k for k in self.requests if k in pending and k not in gathers}
            self._requests_tracked = len(self.requests)
            self._waiter_version += 1
        return self._pending_waiters

    def _ensure_blocked_counts(self) -> None:
        blocked = self._memory_blocked
        if len(blocked) == self._blocked_synced_len:
            return
        in_bucket: dict[tuple[Any, ...], int] = {}
        in_owner: dict[str | None, int] = {}
        in_heap = self._ready_in_heap
        key_bucket = self._ready_key_bucket
        for bk in blocked:
            if bk in in_heap:
                bkey = key_bucket[bk]
                in_bucket[bkey] = in_bucket.get(bkey, 0) + 1
                owner = bkey[0]
                in_owner[owner] = in_owner.get(owner, 0) + 1
        self._blocked_in_bucket = in_bucket
        self._blocked_in_owner = in_owner
        self._blocked_synced_len = len(blocked)
        self._blocked_version += 1
        self._waiter_version += 1

    def _clear_memory_blocked(self) -> None:
        if not self._memory_blocked and self._blocked_synced_len == 0:
            return
        self._memory_blocked.clear()
        self._blocked_in_bucket.clear()
        self._blocked_in_owner.clear()
        self._blocked_synced_len = 0
        self._blocked_version += 1
        self._waiter_version += 1

    def _add_memory_blocked(self, key: TaskKey) -> None:
        if key in self._memory_blocked:
            return
        self._ensure_blocked_counts()
        self._memory_blocked.add(key)
        self._blocked_synced_len = len(self._memory_blocked)
        if key in self._ready_in_heap:
            bkey = self._ready_key_bucket[key]
            self._blocked_in_bucket[bkey] = self._blocked_in_bucket.get(bkey, 0) + 1
            owner = bkey[0]
            self._blocked_in_owner[owner] = self._blocked_in_owner.get(owner, 0) + 1
        self._blocked_version += 1
        self._waiter_version += 1

    def _discard_memory_blocked(self, key: TaskKey) -> None:
        if key not in self._memory_blocked:
            return
        self._ensure_blocked_counts()
        self._memory_blocked.discard(key)
        self._blocked_synced_len = len(self._memory_blocked)
        if key in self._ready_in_heap:
            bkey = self._ready_key_bucket[key]
            rem_b = self._blocked_in_bucket.get(bkey, 0) - 1
            if rem_b <= 0:
                self._blocked_in_bucket.pop(bkey, None)
            else:
                self._blocked_in_bucket[bkey] = rem_b
            owner = bkey[0]
            rem_o = self._blocked_in_owner.get(owner, 0) - 1
            if rem_o <= 0:
                self._blocked_in_owner.pop(owner, None)
            else:
                self._blocked_in_owner[owner] = rem_o
        self._blocked_version += 1
        self._waiter_version += 1

    def _bucket_all_blocked(self, bkey: tuple[Any, ...]) -> bool:
        return bool(self._memory_blocked) and self._blocked_in_bucket.get(bkey, 0) >= self._bucket_count.get(bkey, 0)

    def _bucket_min_ws(self, bkey: tuple[Any, ...]) -> int | None:
        if bkey[5]:
            return 0
        ws_heap = self._bucket_ws_heap.get(bkey)
        if not ws_heap:
            return None
        in_heap = self._ready_in_heap
        key_bucket = self._ready_key_bucket
        while ws_heap and (ws_heap[0][1] not in in_heap or key_bucket.get(ws_heap[0][1]) != bkey):
            heapq.heappop(ws_heap)
        return ws_heap[0][0] if ws_heap else None

    def _bucket_ws_excluded(self, bkey: tuple[Any, ...], headroom: int) -> bool:
        if bkey[2] or bkey[5]:
            return False
        if headroom <= 0:
            return True
        min_ws = self._bucket_min_ws(bkey)
        return min_ws is None or min_ws >= headroom

    def _has_bypass_waiter(
        self,
        depth: int,
        cut_tid: int,
        pool: set[TaskKey],
        *,
        bucket: tuple[Any, ...] | None = None,
        exclude: TaskKey | None = None,
        require_in_heap: bool = True,
        skip_pinned_affs: Container[str] | None = None,
        skip_owners: Container[str | None] | None = None,
        skip_keys: Container[TaskKey] | None = None,
    ) -> bool:
        if not pool:
            return False
        requests = self.requests
        pending = self.pending
        gathers = self.gathers
        in_heap = self._ready_in_heap
        key_bucket = self._ready_key_bucket
        depths = self.depths
        blocked = self._memory_blocked if self.running else ()
        indexed = self.indexed
        owners = self.owners
        # For large waiter pools, cache a compact sorted summary keyed by pool/block state so repeated
        # dispatch/refusal checks resolve in O(1) instead of rescanning up to O(W) waiters (F235).
        if len(pool) >= 64:
            sig = (
                id(pool),
                len(pool),
                len(blocked),
                getattr(self, "_blocked_version", 0),
                getattr(self, "_waiter_version", 0),
                len(requests),
                len(pending),
                len(gathers),
                bool(self.running),
                len(in_heap),
            )
            cache = getattr(self, "_bypass_index_cache", None)
            if cache is None or cache[0] != sig:
                stale_keys: list[TaskKey] = []
                active_entries: list[tuple[int, int, TaskKey, int, bool, Any, Any, Any]] = []
                by_bucket: dict[tuple[Any, ...], list[tuple[int, int, TaskKey, int, bool, Any, Any, Any]]] = {}
                has_granted = False
                min_tid = 0
                for k2 in pool:
                    tk = requests.get(k2)
                    if tk is None or k2 not in pending or k2 in gathers:
                        stale_keys.append(k2)
                        continue
                    granted = bool(tk.granted)
                    if not granted and blocked and k2 in blocked:
                        continue
                    tid = int(getattr(tk, "id", 0) or 0)
                    if not granted and tid <= 0:
                        continue
                    if granted:
                        has_granted = True
                    elif min_tid == 0 or tid < min_tid:
                        min_tid = tid
                    in_h = k2 in in_heap
                    b2 = key_bucket.get(k2)
                    entry = (
                        0 if granted else 1,
                        tid,
                        k2,
                        depths.get(k2, 0),
                        in_h,
                        owners.get(k2),
                        indexed[k2].affinity,
                        b2,
                    )
                    active_entries.append(entry)
                    if b2 is not None:
                        by_bucket.setdefault(b2, []).append(entry)
                if stale_keys:
                    pool.difference_update(stale_keys)
                    sig = (
                        id(pool),
                        len(pool),
                        len(blocked),
                        getattr(self, "_blocked_version", 0),
                        getattr(self, "_waiter_version", 0),
                        len(requests),
                        len(pending),
                        len(gathers),
                        bool(self.running),
                        len(in_heap),
                    )
                active_entries.sort(key=lambda item: (item[0], item[1]))
                for blist in by_bucket.values():
                    blist.sort(key=lambda item: (item[0], item[1]))
                cache = (sig, has_granted, min_tid, active_entries, by_bucket)
                self._bypass_index_cache = cache
            _, has_granted, min_tid, active_entries, by_bucket = cache
            if not active_entries:
                return False
            if not has_granted and (cut_tid <= 0 or min_tid == 0 or cut_tid <= min_tid):
                return False
            scan = by_bucket.get(bucket, ()) if bucket is not None else active_entries
            for rank, tid, k2, d2, in_h, own2, aff2, _b2 in scan:
                if rank == 1 and (cut_tid <= 0 or tid >= cut_tid):
                    return False
                if k2 == exclude:
                    continue
                if require_in_heap and not in_h:
                    continue
                if d2 > depth:
                    continue
                if skip_owners is not None and own2 in skip_owners:
                    continue
                if skip_pinned_affs is not None and aff2 is not None and aff2 in skip_pinned_affs:
                    continue
                if skip_keys is not None and k2 in skip_keys:
                    continue
                return True
            return False
        stale: list[TaskKey] | None = None
        found = False
        for k2 in pool:
            if k2 == exclude:
                continue
            tk = requests.get(k2)
            if tk is None or k2 not in pending or k2 in gathers:
                if stale is None:
                    stale = [k2]
                else:
                    stale.append(k2)
                continue
            if require_in_heap and k2 not in in_heap:
                continue
            if bucket is not None and key_bucket.get(k2) != bucket:
                continue
            if skip_owners is not None and owners.get(k2) in skip_owners:
                continue
            if skip_pinned_affs is not None:
                aff = indexed[k2].affinity
                if aff is not None and aff in skip_pinned_affs:
                    continue
            if skip_keys is not None and k2 in skip_keys:
                continue
            if not tk.granted and blocked and k2 in blocked:
                continue
            if depths.get(k2, 0) > depth:
                continue
            if tk.granted or (cut_tid > 0 and 0 < int(getattr(tk, "id", 0) or 0) < cut_tid):
                found = True
                break
        if stale:
            pool.difference_update(stale)
        return found

    def _return_token(
        self, key: TaskKey, token: AdmissionToken, *, was_gather_borrowed: bool, was_granted: bool
    ) -> None:
        assert self.governor is not None
        if was_gather_borrowed:
            self._pop_request(key)
            self.governor.suspend(token.id)
            self._set_request(self.gathers[key][0], token)
        elif not was_granted:
            self._pop_request(key)
            token.release(record=False)

    def _drop_task_args(self, key: TaskKey, task: Task) -> None:
        if task.args or task.kwargs:
            self.indexed[key] = replace(task, args=(), kwargs={})

    def _add_pending(self, key: TaskKey) -> None:
        if key in self.pending:
            return
        self.pending.add(key)
        if key in self.requests and key not in self.gathers:
            self._pending_waiters.add(key)
        self._waiter_version += 1
        owner = self.owners[key]
        count = self._owner_pending_count.get(owner, 0) + 1
        self._owner_pending_count[owner] = count
        self._pending_tracked += 1
        if count == 1:
            self._activate_pinned(owner)

    def _remove_pending(self, key: TaskKey) -> None:
        if key not in self.pending:
            return
        self.pending.remove(key)
        self._pending_waiters.discard(key)
        self._waiter_version += 1
        self._dec_pending_owner(key)

    def _dec_pending_owner(self, key: TaskKey) -> None:
        owner = self.owners.get(key)
        rem = self._owner_pending_count.get(owner, 0) - 1
        if rem <= 0:
            self._owner_pending_count.pop(owner, None)
            self._deactivate_pinned_if_idle(owner)
        else:
            self._owner_pending_count[owner] = rem
        self._pending_tracked -= 1

    def _ensure_pending_counts(self) -> bool:
        if len(self.pending) == self._pending_tracked:
            return False
        counts: dict[str | None, int] = {}
        for key in self.pending:
            owner = self.owners[key]
            counts[owner] = counts.get(owner, 0) + 1
        self._owner_pending_count = counts
        self._pending_tracked = len(self.pending)
        self._pinned_group = None
        return True

    def _activate_pinned(self, owner: str | None) -> None:
        if owner is None or self.group is None:
            return
        worker = self.group.affinities.get(owner)
        if worker is None:
            return
        self._active_pinned.add(owner)
        self._worker_pinned_active.setdefault(worker, set()).add(owner)

    def _deactivate_pinned_if_idle(self, owner: str | None) -> None:
        if owner is None or owner not in self._active_pinned:
            return
        if self._owner_pending_count.get(owner, 0) > 0 or self._owner_running_count.get(owner, 0) > 0:
            return
        self._active_pinned.discard(owner)
        if self.group is not None:
            worker = self.group.affinities.get(owner)
            if worker is not None:
                workers_set = self._worker_pinned_active.get(worker)
                if workers_set is not None:
                    workers_set.discard(owner)
                    if not workers_set:
                        del self._worker_pinned_active[worker]

    def _mark_running(self, key: TaskKey, worker: int) -> None:
        already = key in self.running
        self.running[key] = worker
        if not already:
            owner = self.owners[key]
            count = self._owner_running_count.get(owner, 0) + 1
            self._owner_running_count[owner] = count
            self._running_tracked += 1
            if count == 1:
                self._activate_pinned(owner)

    def _unmark_running(self, key: TaskKey) -> None:
        if self.running.pop(key, None) is None:
            return
        owner = self.owners.get(key)
        rem = self._owner_running_count.get(owner, 0) - 1
        if rem <= 0:
            self._owner_running_count.pop(owner, None)
            self._deactivate_pinned_if_idle(owner)
        else:
            self._owner_running_count[owner] = rem
        self._running_tracked -= 1

    def _on_pin(self, affinity: str | None, worker: int) -> None:
        if affinity is None or self.group is None:
            return
        self._affinities_tracked = len(self.group.affinities)
        if self._owner_pending_count.get(affinity, 0) > 0 or self._owner_running_count.get(affinity, 0) > 0:
            self._activate_pinned(affinity)
        for bkey in self._owner_buckets.get(affinity, ()):
            if bkey[1]:
                self._pinned_buckets.add(bkey)

    def _sync_pinned_state(self) -> None:
        pending_rebuilt = self._ensure_pending_counts()
        if self.group is None:
            return
        affinities = self.group.affinities
        if (
            self.group is self._pinned_group
            and len(affinities) == self._affinities_tracked
            and len(self.running) == self._running_tracked
            and not pending_rebuilt
        ):
            return
        running_counts: dict[str | None, int] = {}
        for key in self.running:
            owner = self.owners[key]
            running_counts[owner] = running_counts.get(owner, 0) + 1
        self._owner_running_count = running_counts
        self._running_tracked = len(self.running)
        active_pinned: set[str] = set()
        worker_pinned: dict[int, set[str]] = {}
        pending_counts = self._owner_pending_count
        for chain, worker in affinities.items():
            if pending_counts.get(chain, 0) > 0 or running_counts.get(chain, 0) > 0:
                active_pinned.add(chain)
                worker_pinned.setdefault(worker, set()).add(chain)
        self._active_pinned = active_pinned
        self._worker_pinned_active = worker_pinned
        pinned_buckets: set[tuple[Any, ...]] = set()
        if len(active_pinned) <= len(self._ready_buckets):
            for aff in active_pinned:
                for bkey in self._owner_buckets.get(aff, ()):
                    if bkey[1]:
                        pinned_buckets.add(bkey)
        else:
            for bkey in self._ready_buckets:
                if bkey[1] and bkey[0] in affinities:
                    pinned_buckets.add(bkey)
        self._pinned_buckets = pinned_buckets
        self._pinned_group = self.group
        self._affinities_tracked = len(affinities)

    def _on_ready_sorted_pop(self, key: TaskKey) -> None:
        if self._internal_pop:
            return
        if key not in self.pending:
            self._dec_pending_owner(key)
        self._untrack_ready(key)

    def _add_task_refs(self, task: Task) -> None:
        if self.retain_intermediates:
            return
        refs = tuple({ref for ref in _references((task.args, task.kwargs)) if ref not in self.public_keys})
        if refs:
            self._task_refs[task.key] = refs
            for ref in refs:
                self._ref_counts[ref] = self._ref_counts.get(ref, 0) + 1

    def _drop_task_refs(self, key: TaskKey) -> None:
        refs = self._task_refs.pop(key, None)
        if refs is None:
            return
        for ref in refs:
            rem = self._ref_counts.get(ref, 0) - 1
            if rem <= 0:
                self._ref_counts.pop(ref, None)
            else:
                self._ref_counts[ref] = rem

    def _set_ready_pairs(self, pairs: list[tuple[tuple[Any, ...], TaskKey]]) -> None:
        pairs.sort()
        self._ready_order_keys = _DequeList(pair[0] for pair in pairs)
        self._ready_sorted = _DequeList((pair[1] for pair in pairs), on_pop=self._on_ready_sorted_pop)

    def _bucket_entry(self, key: TaskKey, task: Task, cost_kind: Any) -> tuple[Any, ...]:
        depth = self.depths.get(key, 0)
        prio = self.priorities.get(key, 0.0)
        gprio = self.priorities.get(self.gathers[key][0], 0.0) if key in self.gathers else 0.0
        if cost_kind is None:
            return (-depth, -prio, -gprio, -task.resources.cost, key)
        return (-depth, -prio, -gprio, key)

    def _kind_entry(self, key: TaskKey, bkey: tuple[Any, ...], ver: int) -> tuple[Any, ...]:
        task = self.indexed[key]
        owner = bkey[0]
        rank = self.rank.get(owner, len(self.rank))
        depth = self.depths.get(key, 0)
        prio = self.priorities.get(key, 0.0)
        gprio = self.priorities.get(self.gathers[key][0], 0.0) if bkey[2] else 0.0
        if bkey[3] is None:
            return (-depth, rank, -prio, -gprio, -task.resources.cost, key, bkey, ver)
        return (-depth, rank, -prio, -gprio, key, bkey, ver)

    def _peek_bucket_entry(
        self, bkey: tuple[Any, ...], dirty: set[tuple[Any, ...]] | None = None
    ) -> tuple[Any, ...] | None:
        heap = self._ready_buckets.get(bkey)
        if not heap:
            return None
        in_heap = self._ready_in_heap
        popped = False
        while heap and heap[0][-1] not in in_heap:
            heapq.heappop(heap)
            popped = True
        if popped and dirty is not None:
            dirty.add(bkey)
        return heap[0] if heap else None

    def _refresh_bucket_head(self, bkey: tuple[Any, ...]) -> None:
        heap = self._ready_buckets.get(bkey)
        in_heap = self._ready_in_heap
        while heap and heap[0][-1] not in in_heap:
            heapq.heappop(heap)
        if not heap:
            self._ready_buckets.pop(bkey, None)
            self._bucket_count.pop(bkey, None)
            self._bucket_ws_heap.pop(bkey, None)
            self._bucket_top.pop(bkey, None)
            self._bucket_ver.pop(bkey, None)
            owner_set = self._owner_buckets.get(bkey[0])
            if owner_set is not None:
                owner_set.discard(bkey)
                if not owner_set:
                    del self._owner_buckets[bkey[0]]
            if bkey[2]:
                self._gather_buckets.discard(bkey)
            if bkey[1]:
                self._pinned_buckets.discard(bkey)
            return
        top_key = heap[0][-1]
        if self._bucket_top.get(bkey) == top_key:
            return
        self._bucket_top[bkey] = top_key
        self._bucket_ver_seq += 1
        ver = self._bucket_ver_seq
        self._bucket_ver[bkey] = ver
        ck = bkey[3]
        heapq.heappush(self._kind_heaps.setdefault(ck, []), self._kind_entry(top_key, bkey, ver))

    def _track_ready(self, key: TaskKey) -> bool:
        if key in self._ready_in_heap or key not in self.pending:
            return False
        task = self.indexed[key]
        if task.working_set_probe is not None:
            estimate = max(task.resources.working_set_bytes, task.working_set_probe())
            task = self.indexed[key] = replace(
                task, resources=replace(task.resources, working_set_bytes=estimate), working_set_probe=None
            )
        owner = self.owners[key]
        is_gather = key in self.gathers
        cost_kind = self._task_kind(task) if task.resources.cost == 0.0 else None
        ws = max(0, int(task.resources.working_set_bytes))
        ws_bin = 0 if ws <= 0 else min(_WS_BITS, ws.bit_length())
        bkey = (owner, task.affinity is not None, is_gather, cost_kind, task.resources.min_cores, ws <= 0, ws_bin)
        self._ready_in_heap.add(key)
        self._waiter_version += 1
        self._ready_key_bucket[key] = bkey
        self._bucket_count[bkey] = self._bucket_count.get(bkey, 0) + 1
        if ws > 0:
            heapq.heappush(self._bucket_ws_heap.setdefault(bkey, []), (ws, key))
        if (
            self._memory_blocked
            and key in self._memory_blocked
            and self._blocked_synced_len == len(self._memory_blocked)
        ):
            self._blocked_in_bucket[bkey] = self._blocked_in_bucket.get(bkey, 0) + 1
            self._blocked_in_owner[owner] = self._blocked_in_owner.get(owner, 0) + 1
            self._blocked_version += 1
        self._lanes_dirty = True
        if cost_kind is not None:
            self._ready_zero_counts[cost_kind] = self._ready_zero_counts.get(cost_kind, 0) + 1
        max_c = int(task.resources.max_cores)
        self._owner_ready_count[owner] = self._owner_ready_count.get(owner, 0) + 1
        self._owner_ready_demand[owner] = self._owner_ready_demand.get(owner, 0) + max_c
        if is_gather:
            self._owner_ready_gather_count[owner] = self._owner_ready_gather_count.get(owner, 0) + 1
        elif ws > 0:
            ws_trie = self._owner_ready_ws.get(owner)
            if ws_trie is None:
                ws_trie = _WsTrie()
                self._owner_ready_ws[owner] = ws_trie
            ws_trie.add(ws, 1, max_c)
            tot = self._owner_ready_ws_total.get(owner)
            if tot is None:
                self._owner_ready_ws_total[owner] = [1, max_c]
            else:
                tot[0] += 1
                tot[1] += max_c
        heap = self._ready_buckets.get(bkey)
        if heap is None:
            heap = self._ready_buckets[bkey] = []
            self._owner_buckets.setdefault(owner, set()).add(bkey)
            if is_gather:
                self._gather_buckets.add(bkey)
            if bkey[1] and self.group is not None and owner in self.group.affinities:
                self._pinned_buckets.add(bkey)
        heapq.heappush(heap, self._bucket_entry(key, task, cost_kind))
        defer = getattr(self, "_iter_defer_refresh", None)
        if defer is not None:
            defer.add(bkey)
        else:
            self._refresh_bucket_head(bkey)
        return True

    def _untrack_ready(self, key: TaskKey) -> bool:
        if key not in self._ready_in_heap:
            return False
        self._ready_in_heap.remove(key)
        self._waiter_version += 1
        bkey = self._ready_key_bucket.pop(key)
        owner, _, is_gather, cost_kind, _, _, _ = bkey
        rem_bc = self._bucket_count.get(bkey, 0) - 1
        if rem_bc <= 0:
            self._bucket_count.pop(bkey, None)
            self._bucket_ws_heap.pop(bkey, None)
        else:
            self._bucket_count[bkey] = rem_bc
        if (
            self._memory_blocked
            and key in self._memory_blocked
            and self._blocked_synced_len == len(self._memory_blocked)
        ):
            rem_bb = self._blocked_in_bucket.get(bkey, 0) - 1
            if rem_bb <= 0:
                self._blocked_in_bucket.pop(bkey, None)
            else:
                self._blocked_in_bucket[bkey] = rem_bb
            rem_bo = self._blocked_in_owner.get(owner, 0) - 1
            if rem_bo <= 0:
                self._blocked_in_owner.pop(owner, None)
            else:
                self._blocked_in_owner[owner] = rem_bo
            self._blocked_version += 1
        self._lanes_dirty = True
        if cost_kind is not None:
            rem_z = self._ready_zero_counts.get(cost_kind, 0) - 1
            if rem_z <= 0:
                self._ready_zero_counts.pop(cost_kind, None)
            else:
                self._ready_zero_counts[cost_kind] = rem_z
        task = self.indexed[key]
        max_c = int(task.resources.max_cores)
        rem_c = self._owner_ready_count.get(owner, 0) - 1
        if rem_c <= 0:
            self._owner_ready_count.pop(owner, None)
            self._owner_ready_demand.pop(owner, None)
        else:
            self._owner_ready_count[owner] = rem_c
            self._owner_ready_demand[owner] = self._owner_ready_demand.get(owner, 0) - max_c
        if is_gather:
            rem_g = self._owner_ready_gather_count.get(owner, 0) - 1
            if rem_g <= 0:
                self._owner_ready_gather_count.pop(owner, None)
            else:
                self._owner_ready_gather_count[owner] = rem_g
        else:
            ws = max(0, int(task.resources.working_set_bytes))
            if ws > 0:
                ws_trie = self._owner_ready_ws.get(owner)
                if ws_trie is not None:
                    ws_trie.add(ws, -1, -max_c)
                    if not ws_trie:
                        del self._owner_ready_ws[owner]
                tot = self._owner_ready_ws_total.get(owner)
                if tot is not None:
                    tot[0] -= 1
                    tot[1] -= max_c
                    if tot[0] <= 0:
                        del self._owner_ready_ws_total[owner]
        defer = getattr(self, "_iter_defer_refresh", None)
        if defer is not None:
            defer.add(bkey)
        elif self._bucket_top.get(bkey) == key:
            self._refresh_bucket_head(bkey)
        return True

    def _sync_ready(self, *, unlock: bool = True) -> bool:
        """Synchronize unlocked results, due deferred tasks, external pending removals, and ``_newly_ready``."""
        changed = False
        if unlock and len(self.results) > len(self._results_seen):
            for key in tuple(self.results.keys() - self._results_seen):
                self._unlock_result(key)
        if self.deferred and len(self._deferred_heap) < len(self.deferred):
            self._deferred_heap = [(wake_at, key) for key, wake_at in self.deferred.items()]
            heapq.heapify(self._deferred_heap)
        if self._deferred_heap:
            now = time.monotonic()
            while self._deferred_heap and self._deferred_heap[0][0] <= now:
                wake_at, key = heapq.heappop(self._deferred_heap)
                if self.deferred.get(key) != wake_at:
                    continue
                self.deferred.pop(key, None)
                if key in self.pending and key not in self._ready_in_heap:
                    if self._track_ready(key):
                        changed = True
                        if self._ready_sorted_valid:
                            self._sorted_pending.append(key)
        pending_mismatch = self._ensure_pending_counts()
        if pending_mismatch or (self._ready_compact and not self._ready_sorted_valid):
            stale = [key for key in self._ready_in_heap if key not in self.pending]
            for key in stale:
                self._untrack_ready(key)
                self._ready_set.discard(key)
                self._pending_waiters.discard(key)
                changed = True
            if self._ready_sorted_valid and stale:
                self._ready_compact = True
            elif not self._ready_sorted_valid:
                self._ready_compact = False
        if self._newly_ready:
            now = time.monotonic() if self.deferred else 0.0
            for key in self._newly_ready:
                if key not in self.pending or key in self._ready_in_heap:
                    continue
                if self.deferred and self.deferred.get(key, 0.0) > now:
                    continue
                if self._track_ready(key):
                    changed = True
                    if self._ready_sorted_valid:
                        self._sorted_pending.append(key)
            self._newly_ready.clear()
        return changed

    def _iter_ready_ordered(
        self,
        *,
        initial_buckets: Any = (),
        skip_owners: Container[str | None] | None = None,
        skip_buckets: Container[tuple[Any, ...]] | None = None,
        skip_gathers: bool = False,
        skip_pinned_owners: Container[str | None] | None = None,
        pull_global: bool = True,
        stop_global: Callable[[], bool] | None = None,
        added_buckets: list[tuple[Any, ...]] | None = None,
    ):
        """Yield ``(key, bkey)`` in exact ``task_order`` across ``initial_buckets`` and/or ``_kind_heaps``."""
        cand: list[tuple[tuple[Any, ...], int, tuple[Any, ...], Any]] = []
        saved_bucket: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
        saved_kind: dict[Any, list[tuple[Any, ...]]] = {}
        seen_buckets: set[tuple[Any, ...]] = set()
        dirty: set[tuple[Any, ...]] = set()
        prev_defer = getattr(self, "_iter_defer_refresh", None)
        self._iter_defer_refresh = dirty

        def _push_bucket(bkey: tuple[Any, ...]) -> None:
            if bkey in seen_buckets:
                return
            if skip_gathers and bkey[2]:
                return
            if skip_pinned_owners is not None and bkey[1] and bkey[0] in skip_pinned_owners:
                return
            if (skip_buckets is not None and bkey in skip_buckets) or (
                skip_owners is not None and bkey[0] in skip_owners
            ):
                return
            top = self._peek_bucket_entry(bkey, dirty)
            if top is None:
                return
            seen_buckets.add(bkey)
            heapq.heappush(cand, (self.task_order(top[-1]), 0, bkey, None))

        def _push_kind(ck: Any) -> None:
            if stop_global is not None and stop_global():
                return
            kheap = self._kind_heaps.get(ck)
            if not kheap:
                return
            bver = self._bucket_ver
            while kheap:
                raw = kheap[0]
                bkey, ver = raw[-2], raw[-1]
                heapq.heappop(kheap)
                if bver.get(bkey) != ver:
                    continue
                saved_kind.setdefault(ck, []).append(raw)
                if bkey in seen_buckets or (skip_gathers and bkey[2]):
                    continue
                if skip_pinned_owners is not None and bkey[1] and bkey[0] in skip_pinned_owners:
                    continue
                if (skip_buckets is not None and bkey in skip_buckets) or (
                    skip_owners is not None and bkey[0] in skip_owners
                ):
                    continue
                top = self._peek_bucket_entry(bkey, dirty)
                if top is None:
                    dirty.add(bkey)
                    continue
                seen_buckets.add(bkey)
                heapq.heappush(cand, (self.task_order(top[-1]), 1, bkey, ck))
                return

        try:
            for bkey in initial_buckets:
                _push_bucket(bkey)
            if pull_global and (stop_global is None or not stop_global()):
                for ck in list(self._kind_heaps):
                    _push_kind(ck)
            while cand:
                if added_buckets:
                    while added_buckets:
                        _push_bucket(added_buckets.pop())
                _, src, bkey, ck = heapq.heappop(cand)
                if (skip_buckets is not None and bkey in skip_buckets) or (
                    skip_owners is not None and bkey[0] in skip_owners
                ):
                    if src == 1:
                        _push_kind(ck)
                    continue
                if skip_pinned_owners is not None and bkey[1] and bkey[0] in skip_pinned_owners:
                    if src == 1:
                        _push_kind(ck)
                    continue
                top = self._peek_bucket_entry(bkey, dirty)
                if top is None:
                    if src == 1:
                        _push_kind(ck)
                    continue
                key = top[-1]
                yield key, bkey
                if added_buckets:
                    while added_buckets:
                        _push_bucket(added_buckets.pop())
                if src == 1:
                    _push_kind(ck)
                heap = self._ready_buckets.get(bkey)
                if heap and heap[0] is top:
                    heapq.heappop(heap)
                    if key in self._ready_in_heap:
                        saved_bucket.setdefault(bkey, []).append(top)
                    else:
                        dirty.add(bkey)
                if (skip_buckets is not None and bkey in skip_buckets) or (
                    skip_owners is not None and bkey[0] in skip_owners
                ):
                    continue
                nxt = self._peek_bucket_entry(bkey, dirty)
                if nxt is not None:
                    heapq.heappush(cand, (self.task_order(nxt[-1]), 0, bkey, None))
        finally:
            self._iter_defer_refresh = prev_defer
            for bkey, entries in saved_bucket.items():
                heap = self._ready_buckets.get(bkey)
                if heap is None:
                    heap = self._ready_buckets[bkey] = []
                for entry in entries:
                    if entry[-1] in self._ready_in_heap:
                        heapq.heappush(heap, entry)
                    else:
                        dirty.add(bkey)
            for bkey in tuple(dirty):
                if prev_defer is not None:
                    prev_defer.add(bkey)
                else:
                    self._refresh_bucket_head(bkey)
            bver = self._bucket_ver
            for ck, raws in saved_kind.items():
                kheap = self._kind_heaps.get(ck)
                if kheap is None:
                    kheap = self._kind_heaps[ck] = []
                for raw in raws:
                    if bver.get(raw[-2]) == raw[-1]:
                        heapq.heappush(kheap, raw)
                if not kheap:
                    self._kind_heaps.pop(ck, None)

    def _register_task_deps(self, task: Task) -> None:
        if task.resources.cost == 0.0:
            self._zero_cost_kinds.add(self._task_kind(task))
        unfinished = [dep for dep in dict.fromkeys(task.depends_on) if dep not in self.results]
        if not unfinished:
            self._ready_set.add(task.key)
            self._newly_ready.append(task.key)
        else:
            self._remaining_deps[task.key] = len(unfinished)
            for dep in unfinished:
                self._dependents.setdefault(dep, []).append(task.key)

    def _activate_gather(self, parent: TaskKey) -> None:
        _, gather, worker = self.expansions[parent]
        if gather.key not in self.indexed:
            if self._waiting_gather_parent.pop(gather.key, None) is not None:
                for dep in gather.depends_on:
                    waiters = self._waiting_gather_dependents.get(dep)
                    if waiters is not None:
                        waiters.discard(gather.key)
                        if not waiters:
                            del self._waiting_gather_dependents[dep]
            self.indexed[gather.key] = gather
            self.owners[gather.key] = self.owners[parent]
            self._add_pending(gather.key)
            self.depths[gather.key] = self.depths[parent]
            self.gathers[gather.key] = (parent, worker)
            self._pending_waiters.discard(gather.key)
            self._waiter_version += 1
            self._register_task_deps(gather)

    def _unlock_result(self, key: TaskKey) -> None:
        if key in self._results_seen:
            return
        self._results_seen.add(key)
        self._waiting_gather_dependents.pop(key, None)
        for dependent in self._dependents.pop(key, ()):
            remaining = self._remaining_deps.get(dependent)
            if remaining is None:
                continue
            remaining -= 1
            if remaining <= 0:
                del self._remaining_deps[dependent]
                if dependent in self.pending:
                    self._ready_set.add(dependent)
                    self._newly_ready.append(dependent)
            else:
                self._remaining_deps[dependent] = remaining
        parent = self._child_expansion.pop(key, None)
        if parent is not None and parent in self._expansion_remaining:
            self._expansion_remaining[parent] -= 1
            if self._expansion_remaining[parent] <= 0:
                del self._expansion_remaining[parent]
                if parent in self.expansions:
                    self._activate_gather(parent)

    def task_order(self, key: TaskKey):
        task = self.indexed[key]
        measured, count_cost = self.learned_cost.get(self._task_kind(task), (0.0, 0))
        cost = task.resources.cost or (measured / count_cost if count_cost else 0.0)
        gather_priority = self.priorities.get(self.gathers[key][0], 0.0) if key in self.gathers else 0.0
        return (
            -self.depths.get(key, 0),
            self.rank.get(self.owners.get(key, task.affinity), len(self.rank)),
            -self.priorities.get(key, 0.0),
            -gather_priority,
            -cost,
            key,
        )

    def completed(self, worker: int, reply: Any):
        assert self.governor is not None
        self._queue_dirty = True
        self._lanes_dirty = True
        for message in reply.diagnostics:
            _LOG.info("%s", message)
        task = self.indexed[reply.key]
        kind = self._task_kind(task)
        seconds, samples = self.learned_cost.get(kind, (0.0, 0))
        self.learned_cost[kind] = (seconds + reply.wall_seconds, samples + 1)
        self._untrack_ready(reply.key)
        if self._newly_ready or len(self.pending) != self._pending_tracked or self._ready_compact:
            self._sync_ready(unlock=False)
        if not self._ready_needs_resort and kind in self._zero_cost_kinds and len(self._ready_in_heap) > 1:
            # Re-sort only when ready tasks include a cost==0 task whose learned cost just changed
            # alongside at least one task of a different kind or explicit cost (O(1) via counters).
            same = self._ready_zero_counts.get(kind, 0)
            if 0 < same < len(self._ready_in_heap):
                self._ready_needs_resort = True
                self._ready_sorted_valid = False
                self._ready_compact = False
        token = self._pop_request(reply.key)
        assert token is not None
        self._unmark_running(reply.key)
        self.assigned_lanes.pop(reply.key, None)
        self._prune_residents(worker, reply.resident_affinities)
        if isinstance(reply.value, Deferred):
            if reply.key in self.gathers:
                parent = self.gathers[reply.key][0]
                self.governor.suspend(token.id)
                self._set_request(parent, token)
            else:
                self._settle_token(task, worker, token, reply)
            if self.on_task is not None:
                self.on_task(task, reply)
            if reply.key not in self._deferred_logged:
                _LOG.info("[cooperate] waiting: %s", reply.value.reason)
                self._deferred_logged.add(reply.key)
            wake_at = time.monotonic() + POLL_SECONDS
            self.deferred[reply.key] = wake_at
            heapq.heappush(self._deferred_heap, (wake_at, reply.key))
            self._add_pending(reply.key)
            self._ready_set.add(reply.key)
            return
        self.deferred.pop(reply.key, None)
        self._deferred_logged.discard(reply.key)
        if isinstance(reply.value, Expansion):
            self.accept_expansion(task, reply, worker, token)
            if self.on_task is not None:
                self.on_task(task, reply)
            return
        if reply.wall_seconds > 0.0:
            sum_cpu, sum_wall, max_peak, sum_granted, n_samples = self._learned_cpu.get(kind, (0.0, 0.0, 0, 0.0, 0))
            peak = 0 if reply.peak_bytes is None else max(0, int(reply.peak_bytes))
            granted = sum(int(c) * float(dt) for c, dt in reply.thread_seconds)
            self._learned_cpu[kind] = (
                sum_cpu + max(0.0, float(reply.cpu_seconds)),
                sum_wall + float(reply.wall_seconds),
                max(max_peak, peak),
                sum_granted + max(0.0, granted),
                n_samples + 1,
            )
        self.results[reply.key] = _readonly(reply.value)
        self._unlock_result(reply.key)
        self._drop_task_refs(reply.key)
        finished = reply.key
        while finished in self.gathers:
            parent, _ = self.gathers.pop(finished)
            self._waiter_version += 1
            self.results[parent] = reply.value
            self._unlock_result(parent)
            children, continuation, _ = self.expansions.pop(parent)
            self._expansion_remaining.pop(parent, None)
            if not self.retain_intermediates:
                self.release_consumed(children, continuation)
            finished = parent
        self._settle_token(task, worker, token, reply)
        if self.on_task is not None:
            self.on_task(task, reply)
        self.progress.finished(reply.key)
        self.progress.emit()
        # Completed tasks need only their result; an expansion's parent completes through its gather.
        # Drop arguments so each round's evidence and shared-memory backing can be released.
        self._drop_task_args(reply.key, task)

    def _reaches_target(self, sources: set[TaskKey], target: TaskKey) -> bool:
        """Return whether any node in ``sources`` reaches ``target`` along unfinished dependency edges."""
        if not sources:
            return False
        if target in sources:
            return True
        results = self.results
        expansions = self.expansions
        indexed = self.indexed
        dependents = self._dependents
        gathers = self.gathers
        wg_deps = self._waiting_gather_dependents
        wg_parent = self._waiting_gather_parent
        fwd = set(sources)
        bwd = {target}
        seen_f = set(fwd)
        seen_b = {target}
        while fwd and bwd:
            if len(fwd) <= len(bwd):
                nxt: set[TaskKey] = set()
                for node in fwd:
                    if node in expansions:
                        out: Any = (expansions[node][1].key,)
                    elif node in indexed:
                        out = indexed[node].depends_on
                    elif node in wg_parent:
                        out = expansions[wg_parent[node]][1].depends_on
                    else:
                        continue
                    for dep in out:
                        if dep in results or dep in seen_f:
                            continue
                        if dep in seen_b:
                            return True
                        seen_f.add(dep)
                        nxt.add(dep)
                fwd = nxt
            else:
                nxt = set()
                for node in bwd:
                    for inc in dependents.get(node, ()):
                        if inc in results or inc in seen_b:
                            continue
                        if inc in seen_f:
                            return True
                        seen_b.add(inc)
                        nxt.add(inc)
                    for inc in wg_deps.get(node, ()):
                        if inc in results or inc in seen_b:
                            continue
                        if inc in seen_f:
                            return True
                        seen_b.add(inc)
                        nxt.add(inc)
                    g_info = gathers.get(node)
                    if g_info is not None:
                        inc = g_info[0]
                        if inc not in results and inc not in seen_b:
                            if inc in seen_f:
                                return True
                            seen_b.add(inc)
                            nxt.add(inc)
                    parent_inc = wg_parent.get(node)
                    if parent_inc is not None and parent_inc not in results and parent_inc not in seen_b:
                        if parent_inc in seen_f:
                            return True
                        seen_b.add(parent_inc)
                        nxt.add(parent_inc)
                bwd = nxt
        return False

    def accept_expansion(self, task, reply, worker, token):
        """Validate and publish one expansion before exposing its children."""
        expansion = reply.value
        child_keys = tuple(child.key for child in expansion.subtasks)
        try:
            child_key_set = set(child_keys)
            if len(child_key_set) != len(child_keys) or any(
                key in self.indexed or key in self.results for key in child_key_set
            ):
                raise SettingsError("expansion task keys must be new and unique")
            gather = expansion.gather
            if gather.key == task.key:
                gather = replace(gather, key=replace(task.key, unit=task.key.unit + ".gather"))
            if gather.key in self.indexed or gather.key in self.results or gather.key in child_key_set:
                raise SettingsError("expansion gather key must be unique (or the parent key)")
            if gather.affinity is None:
                gather = replace(gather, affinity=task.affinity)
            elif gather.affinity != task.affinity:
                raise SettingsError("expansion gather must use its parent's affinity")
            gather = replace(gather, depends_on=tuple(dict.fromkeys((*gather.depends_on, *child_keys))))
            new = (*expansion.subtasks, gather)
            new_keys = child_key_set | {gather.key}
            for child in new:
                for dep in child.depends_on:
                    if dep == task.key or (dep not in new_keys and dep not in self.results and dep not in self.indexed):
                        raise SettingsError("expanded child depends on an unfinished parent or unknown task")
                if child.resources.min_cores > self.cores:
                    raise ResourceError("expanded task CPU minimum exceeds allocation")
            # Validate acyclicity inside ``new`` first. Because the existing unfinished graph is acyclic and
            # every new task is reachable from ``task.key`` through ``gather.key``, a cycle through the wider
            # graph exists iff some unfinished standing dependency reaches ``task.key`` along existing edges.
            standing = {
                dependency: Task(dependency, _precompleted)
                for child in new
                for dependency in child.depends_on
                if dependency not in new_keys
            }
            dependency_order((*new, *standing.values()))
            standing_unfinished = {dep for dep in standing if dep not in self.results}
            if self._reaches_target(standing_unfinished, task.key):
                depends = {key: self.indexed[key].depends_on for key in (*self.pending, *self.running)}
                for parent, (_, continuation, _) in self.expansions.items():
                    depends[parent] = (continuation.key,)
                    depends[continuation.key] = continuation.depends_on
                depends[task.key] = (gather.key,)
                depends.update((child.key, child.depends_on) for child in new)
                cycle = cyclic_keys(depends)
                if cycle:
                    raise SettingsError(f"task graph contains a dependency cycle: {cycle}")
            writer_updates: dict[Any, TaskKey] = {}
            for child in new:
                for output in child.outputs:
                    previous = writer_updates.get(output, self.writers.get(output))
                    if previous is not None and not (child.key == gather.key and previous == task.key):
                        raise SettingsError(f"{output}: expanded task conflicts with writer {previous}")
                    writer_updates[output] = child.key
        except BaseException:
            token.release()
            raise
        self.writers.update(writer_updates)
        self.governor.suspend(token.id)
        self._set_request(task.key, token)
        self.expansions[task.key] = (child_keys, gather, worker)
        for child in new:
            self._add_task_refs(child)
        self._drop_task_refs(task.key)
        parent_priority = self.priorities.get(task.key, 0.0)
        for child in expansion.subtasks:
            self.indexed[child.key] = child
            self.owners[child.key] = child.affinity if child.affinity is not None else self.owners[task.key]
            self.priorities.setdefault(child.key, parent_priority)
            self._add_pending(child.key)
            self.parents[child.key] = task.key
            self.depths[child.key] = self.depths[task.key] + 1
            self._child_expansion[child.key] = task.key
            self._register_task_deps(child)
        if child_keys:
            self._expansion_remaining[task.key] = len(child_keys)
            self._waiting_gather_parent[gather.key] = task.key
            for dep in gather.depends_on:
                if dep not in self.results:
                    self._waiting_gather_dependents.setdefault(dep, set()).add(gather.key)
        else:
            self._activate_gather(task.key)
        self._lanes_dirty = True
        self.progress.add(new)
        self.progress.finished(reply.key)
        self.progress.emit()
        # Its gather completes it; its arguments (a round's evidence, a session) are never needed again.
        self._drop_task_args(task.key, task)

    def release_consumed(self, children, continuation):
        """Release expansion-local values once their gather has consumed them."""
        # Every child is consumed by this gather. Preserve any values another already-declared
        # task still reads (pending, running or waiting gather), tracked via ``_ref_counts``.
        ref_counts = self._ref_counts
        public = self.public_keys
        for key in (*children, continuation.key):
            if key not in public and not ref_counts.get(key, 0):
                self.results[key] = RELEASED_RESULT

    def start_workers(self):
        from .workers import WorkerGroup

        self.group = (
            None
            if self.in_process
            else self.group
            or WorkerGroup(
                self.cores,
                self.count,
                lanes=self._max_lanes,
                chains=self.chains,
                recycle_bytes=self.recycle_bytes,
                static_affinities=()
                if self.dynamic
                else tuple(
                    (owner, self.costs.get(owner, 1.0))
                    for owner in dict.fromkeys(task.affinity for task in self.tasks)
                    if owner is not None
                ),
            )
        )
        if self._session is not None:
            self._session.group = self.group
        self._sync_pinned_state()
        # The observer keeps accounting maps, not the graph run and its results.
        cores, indexed, running = self.cores, self.indexed, self.running
        self.progress.start(
            self.group,
            lambda: sum(min(cores, indexed[key].resources.max_cores) for key in running.copy()),
        )

    def ready_tasks(self):
        self._sync_ready()
        if not self._ready_sorted_valid or self._ready_needs_resort:
            if self._ready_needs_resort:
                self._ready_set &= self.pending
            self._set_ready_pairs([(self.task_order(key), key) for key in self._ready_in_heap])
            self._sorted_pending.clear()
            self._ready_sorted_valid = True
            self._ready_needs_resort = False
            self._ready_compact = False
        else:
            # Drop any leading tasks removed directly from self.pending (O(1) per head pop via deque).
            self._internal_pop = True
            try:
                while self._ready_sorted and self._ready_sorted[0] not in self.pending:
                    popped = self._ready_sorted.popleft()
                    self._ready_order_keys.popleft()
                    self._ready_set.discard(popped)
                    self._untrack_ready(popped)
            finally:
                self._internal_pop = False
            if self._ready_compact or len(self._ready_sorted) > len(self._ready_in_heap):
                kept_orders: _DequeList = _DequeList()
                kept_keys: _DequeList = _DequeList(on_pop=self._on_ready_sorted_pop)
                in_heap = self._ready_in_heap
                for order_key, key in zip(self._ready_order_keys, self._ready_sorted, strict=True):
                    if key in self.pending and key in in_heap:
                        kept_orders.append(order_key)
                        kept_keys.append(key)
                    elif key not in self.pending:
                        self._ready_set.discard(key)
                        self._untrack_ready(key)
                self._ready_order_keys = kept_orders
                self._ready_sorted = kept_keys
                self._ready_compact = False
            if self._sorted_pending:
                fresh = [key for key in dict.fromkeys(self._sorted_pending) if key in self._ready_in_heap]
                self._sorted_pending.clear()
                if fresh:
                    if not self._ready_sorted:
                        self._set_ready_pairs([(self.task_order(key), key) for key in fresh])
                    elif len(fresh) <= 16:
                        orders = self._ready_order_keys
                        keys = self._ready_sorted
                        for key in fresh:
                            order_key = self.task_order(key)
                            if order_key < orders[0]:
                                orders.appendleft(order_key)
                                keys.appendleft(key)
                            elif order_key > orders[-1]:
                                orders.append(order_key)
                                keys.append(key)
                            else:
                                pos = bisect.bisect_left(orders, order_key)
                                if pos < len(keys) and keys[pos] == key:
                                    continue
                                orders.insert(pos, order_key)
                                keys.insert(pos, key)
                    else:
                        existing = set(self._ready_sorted)
                        pairs = list(zip(self._ready_order_keys, self._ready_sorted, strict=True))
                        pairs.extend((self.task_order(key), key) for key in fresh if key not in existing)
                        self._set_ready_pairs(pairs)
        eligible = self._ready_sorted
        if self.deferred:
            now = time.monotonic()
            ready = [key for key in eligible if self.deferred.get(key, 0.0) <= now]
            has_any_deferred = any(key in self.pending for key in self.deferred)
        else:
            ready = list(eligible)
            has_any_deferred = False
        if not eligible and not has_any_deferred and not self.running:
            raise InvariantError("graph has unfinished work but no executable dependency")
        self._cached_ready = ready
        self._queue_dirty = False
        return ready

    def _can_acquire_lane(
        self,
        key: TaskKey,
        owner: str | None,
        needed_floor: int,
        lane_load: Mapping[int, int],
    ) -> bool:
        """Non-mutating lane/CPU feasibility check before memory admission so refused tasks never register
        lanes or claim CPUs."""
        assert self.group is not None
        authority = self.group.authority
        existing = authority.owners.get(owner)
        if existing is None and len(authority.owners) >= len(authority.groups):
            return False
        if not authority.state.lock.acquire(False):
            return True
        try:
            if existing is not None:
                claim = int(authority.state.claims[existing])
                if claim >= needed_floor:
                    if key not in self.gathers:
                        counters = authority.groups[existing]
                        lent_claim = claim if authority.state.lent[existing] == 0 else 0
                        lane_total = max(1, read_counter(counters.total), lent_claim)
                        min_cores = self.indexed[key].resources.min_cores
                        if lane_load.get(existing, 0) + _lane_reserved(counters, lane_total) + min_cores > lane_total:
                            return False
                    return True
            # CPUs committed to peer lanes (actively held by workers or protected by a running/pending floor)
            # cannot be reclaimed by acquire(); the remainder is potentially available after refresh().
            peer_committed = sum(
                max(read_counter(authority.groups[i].claimed), int(authority.state.floors[i]))
                for i in authority.owners.values()
                if i != existing
            )
            return authority.state.budget - peer_committed >= needed_floor
        finally:
            authority.state.lock.release()

    def _effective_lane_cap_fast(
        self, active_affinities: set[str | None], live_now: int, limit_now: int, pressure_now: bool
    ) -> int:
        if self.serial_order:
            return 1
        if self._max_lanes <= self.lanes or self.expansions or pressure_now:
            return self.lanes
        fitted = len(active_affinities)
        if fitted >= self._max_lanes:
            return self._max_lanes
        active_eff = sum(self._effective_width(self.indexed[k]) for k in self.running)
        live = live_now
        mem_cap = int(0.75 * limit_now) if limit_now > 0 else 0
        seen_owners: set[str | None] = set(active_affinities)
        seen_owners.add(None)
        blocked = self._memory_blocked
        if blocked:
            self._ensure_blocked_counts()
        skip_b: set[tuple[Any, ...]] = set()
        for k, bkey in self._iter_ready_ordered(skip_owners=seen_owners, skip_buckets=skip_b):
            if k in blocked:
                owner = bkey[0]
                if self._blocked_in_owner.get(owner, 0) >= self._owner_ready_count.get(owner, 0):
                    seen_owners.add(owner)
                elif self._bucket_all_blocked(bkey):
                    skip_b.add(bkey)
                continue
            owner = self.owners[k]
            if owner is None or owner in seen_owners:
                continue
            seen_owners.add(owner)
            task = self.indexed[k]
            width = self._effective_width(task)
            est_mem = max(int(task.resources.working_set_bytes), self._learned_peak_bytes(task))
            if (
                width < CONTIG_LANE_CORES
                and active_eff + width <= self.cores
                and (mem_cap <= 0 or live + est_mem < mem_cap)
            ):
                active_eff += width
                live += est_mem
                fitted += 1
                if fitted >= self._max_lanes:
                    break
        return min(self._max_lanes, max(self.lanes, fitted))

    def _ws_excluded(self, key: TaskKey, headroom: int) -> bool:
        if key in self.gathers:
            return False
        ws = max(0, int(self.indexed[key].resources.working_set_bytes))
        return ws > 0 and ws >= headroom

    def _owner_eligible_stats(
        self,
        owner: str | None,
        filter_ws: bool,
        headroom: int,
        blocked_by_owner: Mapping[str | None, tuple[int, int]],
    ) -> tuple[int, int]:
        cnt = self._owner_ready_count.get(owner, 0)
        if cnt <= 0:
            return 0, 0
        dem = self._owner_ready_demand.get(owner, 0)
        if filter_ws:
            if headroom <= 0:
                tot = self._owner_ready_ws_total.get(owner)
                if tot is not None:
                    cnt -= tot[0]
                    dem -= tot[1]
            else:
                ws_trie = self._owner_ready_ws.get(owner)
                if ws_trie is not None:
                    ex_cnt, ex_dem = ws_trie.sum_ge(headroom)
                    cnt -= ex_cnt
                    dem -= ex_dem
        b_pair = blocked_by_owner.get(owner)
        if b_pair is not None:
            cnt -= b_pair[0]
            dem -= b_pair[1]
        return max(0, cnt), max(0, dem)

    def refresh_lanes(self, ready: Sequence[TaskKey] | None = None):
        if self.group is None:
            return
        authority = self.group.authority
        released_now = self.governor._released()
        live_now, limit_now = self.governor.pressure_sample()
        if self._memory_blocked or self._memory_gate_blocked:
            now = time.monotonic()
            blocked_at = getattr(self, "_memory_blocked_at", 0.0)
            blocked_live = getattr(self, "_memory_blocked_live", 0)
            if (
                released_now != self._memory_released_seen
                or not self.running
                or (blocked_live > 0 and live_now < blocked_live)
                or (blocked_at > 0.0 and now - blocked_at >= MEMORY_POLL_SECONDS)
            ):
                self._clear_memory_blocked()
                self._memory_gate_blocked = False
                self._memory_gate_depth = -1
                self._memory_gate_tid = 0
                self._memory_released_seen = released_now
                self._memory_blocked_at = 0.0
                self._memory_blocked_live = 0
                self._lanes_dirty = True
        else:
            self._memory_released_seen = released_now
        pressure_now = bool(self.governor.under_pressure())
        if ready is None:
            self._sync_ready()
            sig = (
                live_now,
                limit_now,
                pressure_now,
                len(self._memory_blocked),
                self._memory_gate_blocked,
                tuple(h.idle for h in self.group.handles),
                frozenset(self.expected.items()),
            )
            if not self._lanes_dirty and sig == self._last_lanes_sig:
                authority.refresh()
                return
            self._last_lanes_sig = sig
        else:
            self._last_lanes_sig = None

        active_running = {self.owners[k] for k in self.running}
        active_affinities = self._active_affinities()
        filter_ws = bool(self.running and limit_now > 0)
        headroom = limit_now - live_now
        blocked = self._memory_blocked

        running_floors: dict[str | None, int] = {}
        for k in self.running:
            owner = self.owners[k]
            running_floors[owner] = min(self.cores, running_floors.get(owner, 0) + self.indexed[k].resources.min_cores)
        demand: dict[str | None, int] = {}
        for k in self.running:
            owner = self.owners[k]
            demand[owner] = min(self.cores, demand.get(owner, 0) + self.indexed[k].resources.max_cores)

        if ready is None:
            lane_cap = self._effective_lane_cap_fast(active_affinities, live_now, limit_now, pressure_now)
            self._last_lane_cap = lane_cap
            new_owner_budget = max(0, lane_cap - len(active_affinities))
            blocked_by_owner: dict[str | None, list[int]] = {}
            if blocked:
                self._ensure_blocked_counts()
                cache_entry = self._blocked_owner_cache
                if (
                    cache_entry is not None
                    and cache_entry[0] == filter_ws
                    and cache_entry[1] == headroom
                    and cache_entry[2] == self._blocked_version
                ):
                    blocked_by_owner = cache_entry[3]
                else:
                    in_heap = self._ready_in_heap
                    for bk in blocked:
                        if bk not in in_heap or (filter_ws and self._ws_excluded(bk, headroom)):
                            continue
                        bo = self.owners[bk]
                        bp = blocked_by_owner.get(bo)
                        mc = int(self.indexed[bk].resources.max_cores)
                        if bp is None:
                            blocked_by_owner[bo] = [1, mc]
                        else:
                            bp[0] += 1
                            bp[1] += mc
                    self._blocked_owner_cache = (filter_ws, headroom, self._blocked_version, blocked_by_owner)
            new_owners_order: list[str | None] = []
            new_owners: set[str | None] = set()
            other_owners_order: list[str | None] = []
            saw_none = False
            skip_new: set[str | None] = set(active_affinities)
            if new_owner_budget > 0:
                skip_b_new: set[tuple[Any, ...]] = set()
                for k, bkey in self._iter_ready_ordered(skip_owners=skip_new, skip_buckets=skip_b_new):
                    if k in blocked or (filter_ws and not bkey[2] and not bkey[5] and self._ws_excluded(k, headroom)):
                        owner = bkey[0]
                        if self._owner_eligible_stats(owner, filter_ws, headroom, blocked_by_owner)[0] <= 0:
                            skip_new.add(owner)
                        elif (blocked and self._bucket_all_blocked(bkey)) or (
                            filter_ws and self._bucket_ws_excluded(bkey, headroom)
                        ):
                            skip_b_new.add(bkey)
                        continue
                    owner = bkey[0]
                    if owner is None:
                        if not saw_none:
                            saw_none = True
                            other_owners_order.append(None)
                        skip_new.add(None)
                    else:
                        new_owners.add(owner)
                        new_owners_order.append(owner)
                        other_owners_order.append(owner)
                        skip_new.add(owner)
                        if len(new_owners) >= new_owner_budget:
                            break
            if not saw_none:
                n_cnt, _ = self._owner_eligible_stats(None, filter_ws, headroom, blocked_by_owner)
                if n_cnt > 0:
                    other_owners_order.append(None)
            allowed_owners = active_affinities | new_owners | {None}
            waiting: dict[str | None, int] = {}
            eligible_owners: set[str | None] = set()
            for owner in allowed_owners:
                cnt, dem = self._owner_eligible_stats(owner, filter_ws, headroom, blocked_by_owner)
                if cnt > 0:
                    eligible_owners.add(owner)
                    waiting[owner] = cnt
                    demand[owner] = min(self.cores, demand.get(owner, 0) + dem)
            gather_owners: list[str | None] = []
            if self._gather_buckets:
                seen_g: set[str | None] = set()
                g_buckets = [
                    b
                    for b in self._gather_buckets
                    if b[0] in eligible_owners and not (blocked and self._bucket_all_blocked(b))
                ]
                for k, bkey in self._iter_ready_ordered(
                    initial_buckets=g_buckets, skip_owners=seen_g, pull_global=False
                ):
                    if k in blocked:
                        continue
                    seen_g.add(bkey[0])
                    gather_owners.append(bkey[0])
            active_owners_order: list[str | None] = []
            active_elig = active_affinities & eligible_owners
            if active_elig:
                seen_a: set[str | None] = set()
                a_buckets = [
                    b
                    for o in active_elig
                    for b in self._owner_buckets.get(o, ())
                    if not (blocked and self._bucket_all_blocked(b))
                    and not (filter_ws and self._bucket_ws_excluded(b, headroom))
                ]
                for k, bkey in self._iter_ready_ordered(
                    initial_buckets=a_buckets, skip_owners=seen_a, pull_global=False
                ):
                    if k in blocked or (filter_ws and not bkey[2] and not bkey[5] and self._ws_excluded(k, headroom)):
                        continue
                    seen_a.add(bkey[0])
                    active_owners_order.append(bkey[0])
            all_owners_order: list[str | None] = []
            if eligible_owners:
                # Merge active_elig with other_owners_order (already ordered); only active_owners_order + other_owners_order
                # can introduce new keys after gather_owners and active_owners_order in dict.fromkeys.
                all_owners_order = [o for o in other_owners_order if o in eligible_owners]
            ready_owners = dict.fromkeys((*gather_owners, *active_owners_order, *all_owners_order))
            dispatchable: list[TaskKey] | None = None
        else:
            lane_cap = self._effective_lane_cap(ready, active_affinities)
            self._last_lane_cap = lane_cap
            new_owner_budget = max(0, lane_cap - len(active_affinities))
            new_owners = set()
            dispatchable = []
            gathers_ready: list[TaskKey] = []
            gather_owners = []
            active_owners_order = []
            disp_owners: list[str | None] = []
            seen_g = set()
            seen_a = set()
            seen_d: set[str | None] = set()
            waiting = {}
            for k in ready:
                if k in blocked or (filter_ws and self._ws_excluded(k, headroom)):
                    continue
                owner = self.owners[k]
                if owner is None or owner in active_affinities or owner in new_owners:
                    pass
                elif len(new_owners) < new_owner_budget:
                    new_owners.add(owner)
                else:
                    continue
                dispatchable.append(k)
                waiting[owner] = waiting.get(owner, 0) + 1
                demand[owner] = min(self.cores, demand.get(owner, 0) + self.indexed[k].resources.max_cores)
                if k in self.gathers:
                    gathers_ready.append(k)
                    if owner not in seen_g:
                        seen_g.add(owner)
                        gather_owners.append(owner)
                if owner in active_affinities and owner not in seen_a:
                    seen_a.add(owner)
                    active_owners_order.append(owner)
                if owner not in seen_d:
                    seen_d.add(owner)
                    disp_owners.append(owner)
            ready_owners = dict.fromkeys((*gather_owners, *active_owners_order, *disp_owners))

        # Withdraw unsent expected contenders on lanes with no running tasks so idle
        # lanes can be evicted cleanly when higher-priority work awaits a lane.
        for key, lane in tuple(self.expected.items()):
            if self.owners[key] not in active_running:
                authority.groups[lane].withdraw_contender()
                del self.expected[key]
        ok_f1 = authority.set_floors(running_floors)
        running_owners = active_running | (active_affinities & ready_owners.keys())
        needed = ready_owners.keys() | running_owners
        done: Container[TaskKey] = (
            self.results.keys() if self._session is None else _CombinedContains(self.results, self._session.completed)
        )
        ok_rec = authority.reconcile(needed, done, ready=ready_owners, running=running_owners, refresh=False)
        # Demand uses declared widths of dispatchable ready and running tasks, allowing a task that started
        # narrow to grow as peers release CPUs at their boundaries. Inner maps re-read the share.
        # Existing claims and holds protect in-flight work.
        ok_lim = authority.limit(demand)
        # Persist pending floor reservations for ready tasks awaiting CPU shrink across passes
        # (eliminates floor-rollback livelock when min_cores > cores // lanes or load + min_cores > share).
        floors = dict(running_floors)
        total_floors = sum(floors.get(owner, 0) for owner in authority.owners)
        pending_floors: dict[str | None, int] = {}
        reserved_owners: set[str | None] = set()
        if dispatchable is None:
            cand_owners = set(ready_owners) & set(authority.owners)
            if cand_owners and total_floors < self.cores:
                skip_f = set(reserved_owners)
                skip_bg: set[tuple[Any, ...]] = set()
                g_buckets = [
                    b
                    for b in self._gather_buckets
                    if b[0] in cand_owners
                    and not (blocked and self._bucket_all_blocked(b))
                    and (nf := min(self.cores, b[4])) > (cf := floors.get(b[0], 0))
                    and total_floors - cf + nf <= self.cores
                ]
                for k, bkey in self._iter_ready_ordered(
                    initial_buckets=g_buckets, skip_owners=skip_f, skip_buckets=skip_bg, pull_global=False
                ):
                    owner = bkey[0]
                    needed_floor = min(self.cores, bkey[4])
                    current_floor = floors.get(owner, 0)
                    if needed_floor <= current_floor or total_floors - current_floor + needed_floor > self.cores:
                        skip_bg.add(bkey)
                        continue
                    if k in blocked:
                        continue
                    if not self.group.handles[self.gathers[k][1]].idle:
                        continue
                    floors[owner] = needed_floor
                    pending_floors[owner] = needed_floor
                    total_floors = total_floors - current_floor + needed_floor
                    reserved_owners.add(owner)
                    skip_f.add(owner)
                    if total_floors >= self.cores:
                        break
                rem_owners = cand_owners - reserved_owners
                if rem_owners and total_floors < self.cores:
                    busy_pinned = {
                        o
                        for o in rem_owners
                        if o is not None
                        and (w_idx := self.group.affinities.get(o)) is not None
                        and not self.group.handles[w_idx].idle
                    }
                    f_buckets = []
                    for o in rem_owners:
                        cf = floors.get(o, 0)
                        rf = running_floors.get(o, 0)
                        for b in self._owner_buckets.get(o, ()):
                            if not b[2] and b[1] and o in busy_pinned:
                                continue
                            if blocked and self._bucket_all_blocked(b):
                                continue
                            if filter_ws and self._bucket_ws_excluded(b, headroom):
                                continue
                            nf = min(self.cores, b[4]) if b[2] else min(self.cores, rf + b[4])
                            if nf > cf and total_floors - cf + nf <= self.cores:
                                f_buckets.append(b)
                    skip_f = set(reserved_owners)
                    skip_bf: set[tuple[Any, ...]] = set()
                    for k, bkey in self._iter_ready_ordered(
                        initial_buckets=f_buckets, skip_owners=skip_f, skip_buckets=skip_bf, pull_global=False
                    ):
                        owner = bkey[0]
                        needed_floor = (
                            min(self.cores, bkey[4])
                            if bkey[2]
                            else min(self.cores, running_floors.get(owner, 0) + bkey[4])
                        )
                        current_floor = floors.get(owner, 0)
                        if needed_floor <= current_floor or total_floors - current_floor + needed_floor > self.cores:
                            skip_bf.add(bkey)
                            continue
                        if k in blocked or (
                            filter_ws and not bkey[2] and not bkey[5] and self._ws_excluded(k, headroom)
                        ):
                            continue
                        if bkey[2] and not self.group.handles[self.gathers[k][1]].idle:
                            continue
                        floors[owner] = needed_floor
                        pending_floors[owner] = needed_floor
                        total_floors = total_floors - current_floor + needed_floor
                        reserved_owners.add(owner)
                        skip_f.add(owner)
                        if total_floors >= self.cores:
                            break
        else:
            for k in (*gathers_ready, *dispatchable):
                owner = self.owners[k]
                if owner in reserved_owners or owner not in authority.owners or k in blocked:
                    continue
                task = self.indexed[k]
                if k in self.gathers:
                    if not self.group.handles[self.gathers[k][1]].idle:
                        continue
                    needed_floor = min(self.cores, task.resources.min_cores)
                else:
                    if task.affinity in self.group.affinities and not self.group.handles[self.group.affinities[task.affinity]].idle:
                        continue
                    needed_floor = min(self.cores, running_floors.get(owner, 0) + task.resources.min_cores)
                current_floor = floors.get(owner, 0)
                if needed_floor > current_floor and total_floors - current_floor + needed_floor <= self.cores:
                    floors[owner] = needed_floor
                    pending_floors[owner] = needed_floor
                    total_floors = total_floors - current_floor + needed_floor
                    reserved_owners.add(owner)
        self._pending_floors = pending_floors
        ok_f2 = authority.set_floors(floors)
        # Ready tasks per lane not yet started: while a lane has some, its long units may widen at runtime
        # (PoolSeat.runtime_team); the counts are a hint, refreshed every pass.
        for owner, index in authority.owners.items():
            authority.groups[index].pending.value = waiting.get(owner, 0)
        authority.refresh()  # every lane's total, once per pass
        if ready is None:
            has_unowned_waiting = any(o not in authority.owners for o in ready_owners) and any(
                o not in running_owners for o in authority.owners
            )
            if (
                ok_f1 is not False
                and ok_rec is not False
                and ok_lim is not False
                and ok_f2 is not False
                and not has_unowned_waiting
            ):
                self._lanes_dirty = False

    def dispatch_pass(self, ready: Sequence[TaskKey] | None = None):
        """Admit ready tasks in order, then send the pass's counted arrivals."""
        from .workers import perform_task

        self._bypass_index_cache = None
        under_pressure_now = bool(self.governor.under_pressure())
        recovery_now = bool(self.governor.recovery_requested())
        if self.group is not None and (under_pressure_now or recovery_now):
            if recovery_now:
                self.group.release_idle()
            elif hasattr(self.group, "trim_idle"):
                hard_fn = getattr(self.governor, "hard_pressure", None)
                self.group.trim_idle(hard=bool(hard_fn()) if callable(hard_fn) else False, keep_warm=1 if self.pending else 0)
            else:
                self.group.release_idle()
        if self._memory_gate_blocked and (
            not self.running
            or (getattr(self, "_memory_gate_under_pressure", True) and not under_pressure_now)
            or self.governor._released() != self._memory_released_seen
        ):
            self._memory_gate_blocked = False
            self._memory_gate_depth = -1
            self._memory_gate_tid = 0
            self._memory_gate_under_pressure = True
        use_buckets = ready is None
        if use_buckets:
            self._sync_ready()
        idle = None if self.group is None else sum(1 for h in self.group.handles if h.idle)
        running_cores = sum(self.indexed[k].resources.min_cores for k in self.running)
        lane_load: dict[int, int] = {}
        for k in self.running:
            if k in self.assigned_lanes:
                held = self.assigned_lanes[k]
                lane_load[held] = lane_load.get(held, 0) + self.indexed[k].resources.min_cores
        if use_buckets and self.group is not None and (idle is not None and idle <= 0 or running_cores >= self.cores):
            if self.expected or any(h.busy is None for h in self.group.handles):
                self.count_arrivals(None, [], set(), running_cores, lane_load)
            return False, bool(self._ready_in_heap)

        active_affinities = self._active_affinities()
        if use_buckets:
            if self.group is not None and not self._lanes_dirty:
                lane_cap = self._last_lane_cap
            else:
                live_now, limit_now = self.governor.pressure_sample()
                lane_cap = self._effective_lane_cap_fast(active_affinities, live_now, limit_now, under_pressure_now)
        else:
            assert ready is not None
            lane_cap = self._effective_lane_cap(ready, active_affinities)
        dispatched = False
        # Per owner, the smallest CPU minimum its lane could not start this pass: its later ready tasks
        # needing as many are skipped at once (a full lane stays full until the next pass's replies).
        full: dict[str | None, int] = {}
        # Prioritise gathers and pinned tasks, whose single eligible worker could otherwise keep
        # taking unpinned blocks and delay the contig's continuation. Reserve no worker until
        # its lane admits the task, preserving progress for other work in that lane.
        reserved: set[int] = set()
        if self.group is not None:
            # Workers a chain with tasks still to run or a pending gather will need take other tasks last
            # (free_worker); a chain with nothing left frees its worker like any other.
            self._sync_pinned_state()
            reserved = {
                *self._worker_pinned_active,
                *(worker for _, _, worker in self.expansions.values()),
            }
            if not use_buckets and (self.gathers or self.group.affinities):
                assert ready is not None
                pinned = [k for k in ready if k in self.gathers or self.indexed[k].affinity in self.group.affinities]
                if pinned:
                    chosen = set(pinned)
                    ready = pinned + [k for k in ready if k not in chosen]
        sends: list[tuple[TaskKey, int, Task, tuple[int, int] | tuple[int, int, int], int]] = []
        refused: set[TaskKey] = set()  # held back by memory this pass
        refused_owners: set[str | None] = set()
        probed_new_owners: set[str | None] = set()
        # Per-depth minimum refused working_set_bytes and oldest refusing waiter token id (0 = unknown/no tid).
        refused_by_depth: dict[int, tuple[int, int]] = (
            {self._memory_gate_depth: (0, self._memory_gate_tid)}
            if (self._memory_gate_blocked and self.running and self._memory_gate_depth >= 0)
            else {}
        )
        memory_blocked_changed = False
        authority_changed = False
        action: Any = None
        if self._memory_blocked:
            self._ensure_blocked_counts()
        pass_waiters = self._sync_pending_waiters()
        tried_in_pass: set[TaskKey] = set()
        pinned_buckets = set(self._pinned_buckets) if self.group is not None else set()
        pinned_affs = {bkey[0] for bkey in pinned_buckets}

        def _depth_cutoff(depth: int) -> tuple[int, int] | None:
            best_ws = -1
            best_tid = 0
            for d, (d_ws, d_tid) in refused_by_depth.items():
                if d >= depth and (best_ws < 0 or d_ws < best_ws or (d_ws == best_ws and (best_tid == 0 or 0 < d_tid < best_tid))):
                    best_ws = d_ws
                    best_tid = d_tid
            return None if best_ws < 0 else (best_ws, best_tid)

        def _skip_cutoff_tid(depth: int, cut_ws: int, cut_tid: int) -> int:
            eff = cut_tid
            for d, (d_ws, d_tid) in refused_by_depth.items():
                if d < depth and d_ws < cut_ws and d_tid > eff:
                    eff = d_tid
            return eff

        def _try_candidate(
            key: TaskKey,
            bkey: tuple[Any, ...] | None,
            *,
            in_phase1: bool,
            skip_buckets: set[tuple[Any, ...]] | None = None,
            skip_owners: set[str | None] | None = None,
            added_buckets: list[tuple[Any, ...]] | None = None,
        ) -> str:
            nonlocal dispatched, running_cores, idle, memory_blocked_changed, authority_changed, action
            if idle is not None and idle <= 0:
                return "stop_all"  # every worker is busy: nothing more can start this pass
            tried_in_pass.add(key)
            p1_pinned = pinned_affs if (in_phase1 and self.group is not None) else None
            if key in self._memory_blocked and self.running:
                refused.add(key)
                if in_phase1:
                    depth = self.depths.get(key, 0)
                    cut = _depth_cutoff(depth)
                    if cut is not None and cut[0] == 0:
                        existing_tok = self.requests.get(key)
                        if existing_tok is None or (
                            not existing_tok.granted and not (cut[1] > 0 and 0 < existing_tok.id < cut[1])
                        ):
                            if not self._has_bypass_waiter(
                                depth,
                                cut[1],
                                pass_waiters,
                                exclude=key,
                                require_in_heap=use_buckets,
                                skip_pinned_affs=p1_pinned,
                                skip_owners=skip_owners,
                                skip_keys=tried_in_pass,
                            ):
                                return "stop_all"
                if skip_buckets is not None and bkey is not None and self._bucket_all_blocked(bkey):
                    skip_buckets.add(bkey)
                return "next"
            task = self.indexed[key]
            owner = self.owners[key]
            is_gather = key in self.gathers
            if not is_gather:
                depth = self.depths.get(key, 0)
                ws = max(0, int(task.resources.working_set_bytes))
                cut = _depth_cutoff(depth) if (self.running and refused_by_depth) else None
                if cut is not None and ws >= cut[0]:
                    existing_tok = self.requests.get(key)
                    if existing_tok is None or (
                        not existing_tok.granted and not (cut[1] > 0 and 0 < existing_tok.id < cut[1])
                    ):
                        if cut[0] == 0:
                            if in_phase1 and not self._has_bypass_waiter(
                                depth,
                                cut[1],
                                pass_waiters,
                                exclude=key,
                                require_in_heap=use_buckets,
                                skip_pinned_affs=p1_pinned,
                                skip_owners=skip_owners,
                                skip_keys=tried_in_pass,
                            ):
                                return "stop_all"
                            if (
                                skip_buckets is not None
                                and bkey is not None
                                and not self._has_bypass_waiter(
                                    depth,
                                    cut[1],
                                    pass_waiters,
                                    bucket=bkey,
                                    exclude=key,
                                    require_in_heap=use_buckets,
                                    skip_pinned_affs=p1_pinned,
                                    skip_keys=tried_in_pass,
                                )
                            ):
                                skip_buckets.add(bkey)
                        elif (
                            skip_buckets is not None
                            and bkey is not None
                            and self._bucket_ws_excluded(bkey, cut[0])
                            and not self._has_bypass_waiter(
                                depth,
                                _skip_cutoff_tid(depth, cut[0], cut[1]),
                                pass_waiters,
                                bucket=bkey,
                                exclude=key,
                                require_in_heap=use_buckets,
                                skip_pinned_affs=p1_pinned,
                                skip_keys=tried_in_pass,
                            )
                        ):
                            skip_buckets.add(bkey)
                        return "next"
                if task.resources.min_cores >= full.get(owner, self.cores + 1):
                    if skip_buckets is not None and bkey is not None:
                        skip_buckets.add(bkey)
                    return "next"
            affinity = task.affinity
            if owner is not None and owner not in active_affinities:
                if owner not in probed_new_owners and len(active_affinities) + len(probed_new_owners) >= lane_cap:
                    if skip_owners is not None:
                        skip_owners.add(owner)
                    return "next"
            if running_cores + task.resources.min_cores > self.cores:
                if skip_buckets is not None and bkey is not None:
                    skip_buckets.add(bkey)
                return "next"
            if self.group is not None:
                if is_gather:
                    worker = self.gathers[key][1]
                    if not self.group.handles[worker].idle:
                        return "next"
                else:
                    aff_worker = None if owner is None else self.group.affinities.get(owner)
                    expanding = self.parents.get(key)
                    exp_worker = self.expansions[expanding][2] if expanding in self.expansions else None
                    if aff_worker is None and exp_worker is None:
                        own: Container[int] = ()
                    elif exp_worker is None or aff_worker == exp_worker:
                        own = (aff_worker,) if aff_worker is not None else ()
                    elif aff_worker is None:
                        own = (exp_worker,)
                    else:
                        own = (aff_worker, exp_worker)
                    available_worker = self.group.free_worker(affinity, reserved, own)
                    if available_worker is None:
                        if skip_buckets is not None and bkey is not None and affinity in self.group.affinities:
                            skip_buckets.add(bkey)
                        return "next"
                    worker = available_worker
                if not _is_importable(task.function):
                    raise SettingsError(f"{key}: process tasks must be importable module-level functions")
            else:
                worker = 0
            needed_floor = 0
            if self.group is not None:
                existing = self.group.authority.owners.get(owner)
                current_load = 0 if existing is None else lane_load.get(existing, 0)
                needed_floor = task.resources.min_cores if is_gather else current_load + task.resources.min_cores
                if not self._can_acquire_lane(key, owner, needed_floor, lane_load):
                    if not is_gather:
                        full[owner] = min(full.get(owner, self.cores + 1), task.resources.min_cores)
                        if skip_buckets is not None and bkey is not None:
                            skip_buckets.add(bkey)
                    return "next"
            token = self.requests.get(key)
            was_gather_borrowed = False
            was_granted = False if token is None else bool(token.granted)
            ws = max(0, int(task.resources.working_set_bytes))
            if is_gather and token is None:
                parent = self.gathers[key][0]
                token = self._pop_request(parent)
                assert token is not None
                self._set_request(key, token)
                self.governor.queue(token.id)
                was_gather_borrowed = True
                was_granted = bool(token.granted)
            elif token is None:
                parent_key = self.parents.get(key)
                parent_token = None if parent_key is None else self.requests.get(parent_key)
                token = self.governor.request(
                    label=_memory_label(key),
                    queued=True,
                    outer=True,
                    parent=0 if parent_token is None else parent_token.id,
                    depth=self.depths[key],
                    working_set_bytes=ws,
                )
                self._set_request(key, token)
            released_before = self.governor._released()
            if not token.poll(fresh=True):
                refused.add(key)
                self._add_memory_blocked(key)
                memory_blocked_changed = True
                if getattr(self, "_memory_blocked_at", 0.0) <= 0.0:
                    self._memory_blocked_at = time.monotonic()
                live_refused = self.governor.pressure_sample()[0]
                prev_live = getattr(self, "_memory_blocked_live", 0)
                self._memory_blocked_live = live_refused if prev_live <= 0 else min(prev_live, live_refused)
                if owner is not None and owner not in active_affinities:
                    if owner not in probed_new_owners and added_buckets is not None:
                        added_buckets.extend(self._owner_buckets.get(owner, ()))
                    probed_new_owners.add(owner)
                if self.group is not None:
                    refused_owners.add(owner)
                if not is_gather and self.running:
                    depth = self.depths[key]
                    r_hr = int(getattr(token, "_refused_headroom", -1))
                    if under_pressure_now or r_hr == 0:
                        r_ws = 0
                    elif r_hr > 0:
                        r_ws = min(ws, r_hr)
                    else:
                        r_ws = ws
                    r_tid = int(getattr(token, "id", 0) or 0)
                    prev = refused_by_depth.get(depth)
                    if prev is None or r_ws < prev[0] or (r_ws == prev[0] and r_tid > 0 and (prev[1] == 0 or r_tid < prev[1])):
                        refused_by_depth[depth] = (r_ws, r_tid)
                    if r_ws == 0:
                        if not self._memory_gate_blocked:
                            self._memory_released_seen = released_before
                        self._memory_gate_blocked = True
                        self._memory_gate_under_pressure = bool(under_pressure_now)
                        if depth > self._memory_gate_depth:
                            self._memory_gate_depth = depth
                            self._memory_gate_tid = r_tid
                        elif depth == self._memory_gate_depth and r_tid > 0 and (
                            self._memory_gate_tid == 0 or r_tid < self._memory_gate_tid
                        ):
                            self._memory_gate_tid = r_tid
                        if in_phase1 and not self._has_bypass_waiter(
                            depth,
                            r_tid,
                            pass_waiters,
                            exclude=key,
                            require_in_heap=use_buckets,
                            skip_pinned_affs=p1_pinned,
                            skip_owners=skip_owners,
                            skip_keys=tried_in_pass,
                        ):
                            return "stop_all"
                    elif (
                        skip_buckets is not None
                        and bkey is not None
                        and self._bucket_ws_excluded(bkey, r_ws)
                        and not self._has_bypass_waiter(
                            depth,
                            _skip_cutoff_tid(depth, r_ws, r_tid),
                            pass_waiters,
                            bucket=bkey,
                            exclude=key,
                            require_in_heap=use_buckets,
                            skip_pinned_affs=p1_pinned,
                            skip_keys=tried_in_pass,
                        )
                    ):
                        skip_buckets.add(bkey)
                return "next"
            self._waiter_version += 1
            if self.group is not None:
                was_owned = owner in self.group.authority.owners
                lane = self.group.authority.acquire(owner, minimum=needed_floor)
                if (not was_owned and owner in self.group.authority.owners) or lane is None:
                    authority_changed = True
                if lane is None:
                    self._return_token(key, token, was_gather_borrowed=was_gather_borrowed, was_granted=was_granted)
                    if not is_gather:
                        full[owner] = min(full.get(owner, self.cores + 1), task.resources.min_cores)
                        if skip_buckets is not None and bkey is not None:
                            skip_buckets.add(bkey)
                    return "next"
                counters = self.group.authority.groups[lane]
                # Hand a lane no more tasks than its CPUs admit (accounting for non-reclaimable runtime-straggler
                # reservations): the rest would wait in begin_task on their workers, starving other lanes.
                lane_total = max(1, read_counter(counters.total))
                load = lane_load.get(lane, 0) + _lane_reserved(counters, lane_total) + task.resources.min_cores
                if not is_gather and load > lane_total:
                    self._return_token(key, token, was_gather_borrowed=was_gather_borrowed, was_granted=was_granted)
                    keep_floor = max(lane_load.get(lane, 0), self._pending_floors.get(owner, 0))
                    self.group.authority.set_floor(owner, keep_floor)
                    authority_changed = True
                    full[owner] = min(full.get(owner, self.cores + 1), task.resources.min_cores)
                    if skip_buckets is not None and bkey is not None:
                        skip_buckets.add(bkey)
                    return "next"
                self.assigned_lanes[key] = lane
            if key in self._memory_blocked:
                self._discard_memory_blocked(key)
                memory_blocked_changed = True
            action = _resolved_task(task, self.results)
            self._remove_pending(key)
            self._ready_set.discard(key)
            self._untrack_ready(key)
            if self._ready_sorted_valid:
                if self._ready_sorted and self._ready_sorted[0] == key:
                    self._internal_pop = True
                    try:
                        self._ready_sorted.popleft()
                        self._ready_order_keys.popleft()
                    finally:
                        self._internal_pop = False
                elif use_buckets:
                    self._ready_sorted_valid = False
                    self._ready_compact = False
                else:
                    self._ready_compact = True
            self._mark_running(key, worker)
            running_cores += task.resources.min_cores
            if idle is not None:
                idle -= 1
            if key in self.assigned_lanes:
                held = self.assigned_lanes[key]
                lane_load[held] = lane_load.get(held, 0) + task.resources.min_cores
                if self.group is not None and is_gather:
                    self.group.authority.set_floor(owner, min(self.cores, lane_load[held]))
            if owner is not None:
                if owner not in active_affinities and added_buckets is not None:
                    added_buckets.extend(self._owner_buckets.get(owner, ()))
                active_affinities.add(owner)
                probed_new_owners.discard(owner)
            dispatched = True
            if self.group is None:
                self.completed(worker, perform_task(action, token.held, FixedBudget(self.cores)))
                return "stop_all"
            was_pinned = affinity is not None and affinity in self.group.affinities
            self.group.pin(affinity, worker)
            if affinity is not None and not was_pinned:
                self._on_pin(affinity, worker)
            self.group.claim(worker, key)
            sends.append((key, worker, action, token.held, self.assigned_lanes[key]))
            if running_cores >= self.cores:
                return "stop_all"
            return "next"

        if use_buckets:
            stopped = False
            if self.group is not None and (self._gather_buckets or pinned_buckets):
                p0_buckets: set[tuple[Any, ...]] = set(self._gather_buckets) | pinned_buckets
                if p0_buckets:
                    skip_b0: set[tuple[Any, ...]] = set()
                    skip_o0: set[str | None] = set()
                    for key, bkey in self._iter_ready_ordered(
                        initial_buckets=p0_buckets, skip_buckets=skip_b0, skip_owners=skip_o0, pull_global=False
                    ):
                        if _try_candidate(key, bkey, in_phase1=False, skip_buckets=skip_b0, skip_owners=skip_o0) == "stop_all":
                            stopped = True
                            break
            if not stopped:
                skip_b1: set[tuple[Any, ...]] = set()
                skip_o1: set[str | None] = set()
                added_b1: list[tuple[Any, ...]] = []
                if self.group is not None:
                    init_b1: list[tuple[Any, ...]] = []
                    for owner in (*active_affinities, None):
                        init_b1.extend(self._owner_buckets.get(owner, ()))
                    gen = self._iter_ready_ordered(
                        initial_buckets=init_b1,
                        skip_buckets=skip_b1,
                        skip_owners=skip_o1,
                        skip_gathers=True,
                        skip_pinned_owners=pinned_affs,
                        pull_global=True,
                        stop_global=lambda: len(active_affinities) + len(probed_new_owners) >= lane_cap,
                        added_buckets=added_b1,
                    )
                else:
                    gen = self._iter_ready_ordered(
                        skip_buckets=skip_b1,
                        skip_owners=skip_o1,
                        pull_global=True,
                    )
                with contextlib.closing(gen):
                    for key, bkey in gen:
                        if (
                            _try_candidate(
                                key,
                                bkey,
                                in_phase1=True,
                                skip_buckets=skip_b1,
                                skip_owners=skip_o1,
                                added_buckets=added_b1,
                            )
                            == "stop_all"
                        ):
                            break
        else:
            assert ready is not None
            has_phase0 = self.group is not None and bool(self.gathers or self.group.affinities)
            pinned_set = self.group.affinities if self.group is not None else ()
            for key in ready:
                in_p1 = not (has_phase0 and (key in self.gathers or self.indexed[key].affinity in pinned_set))
                if _try_candidate(key, None, in_phase1=in_p1) == "stop_all":
                    break

        mem_refused = dict(refused_by_depth) if (self.running and refused_by_depth) else None
        if self.group is not None:
            if any(v[0] == 0 for v in refused_by_depth.values()) and self.running:
                running_owners_now = {self.owners[k] for k in self.running}
                for lo in self.group.authority.owners:
                    if lo not in running_owners_now and (not use_buckets or self._owner_ready_count.get(lo, 0) > 0):
                        refused_owners.add(lo)
            self.count_arrivals(
                None if use_buckets else ready,
                sends,
                refused,
                running_cores,
                lane_load,
                memory_refused=mem_refused,
            )
            for _, worker, send_action, token_held, lane in sends:
                self.group.send(worker, send_action, token_held, lane=lane)
            if refused_owners:
                running_owners = {self.owners[k] for k in self.running}
                lent_any = False
                for refused_owner in refused_owners:
                    if refused_owner not in running_owners:
                        self.group.authority.lend_idle(refused_owner, refresh=False)
                        lent_any = True
                if lent_any:
                    self.group.authority.refresh()
                    authority_changed = True
            if sends:
                # The resolved gather carries all child values. Once sent,
                # the transport's in-flight holds protect the segments;
                # keeping this local action retained the entire last wave.
                sends.clear()
            action = None
        if dispatched:
            self._queue_dirty = True
            self._lanes_dirty = True
        elif memory_blocked_changed or refused or refused_owners or authority_changed:
            self._lanes_dirty = True
        return dispatched, (bool(self._ready_in_heap) if use_buckets else ready)

    def count_arrivals(
        self,
        ready,
        sends,
        refused,
        running_cores,
        lane_load,
        *,
        memory_refused: tuple[int, int] | Mapping[int, tuple[int, int]] | None = None,
    ):
        # Tasks on their way count as arriving in their lanes before any of this pass's tasks is sent: the
        # pass's sends, and as many further ready tasks as there are workers this pass left free (idle, or
        # still starting) AND fit within both global cores and their lane's CPU allowance. Bounding per-lane
        # arrivals prevents queued tasks on a full lane from inflating arriving(), slashing fair share and
        # blocking work-conserving borrowing.
        self._bypass_index_cache = None
        counted = {key: lane for key, *_, lane in sends}
        free_list = [i for i, handle in enumerate(self.group.handles) if handle.busy is None]
        free_set = set(free_list)
        free_pos = 0
        committed = running_cores  # the minima of running tasks, this pass's sends included
        lane_committed = dict(lane_load)
        lane_budgets: dict[int, int] = {}
        lane_full: dict[int, int] = {}
        prospective: dict[Any, int] = {}  # unpinned affinity -> the worker its first counted task takes
        authority = self.group.authority
        affinities = self.group.affinities
        ref_map: Mapping[int, tuple[int, int]] | None
        if memory_refused is None:
            ref_map = None
        elif isinstance(memory_refused, Mapping):
            ref_map = memory_refused
        else:
            ref_map = {memory_refused[0]: (memory_refused[1], 0)}

        if self._memory_blocked and self.running:
            self._ensure_blocked_counts()
        arrival_waiters = self._sync_pending_waiters() if ref_map is not None else set()
        arrival_skip: set[TaskKey] = set(refused)
        refused_in_bucket: dict[tuple[Any, ...], int] | None = None
        if ready is None and refused:
            refused_in_bucket = {}
            key_bucket = self._ready_key_bucket
            for rk in refused:
                rb = key_bucket.get(rk)
                if rb is not None:
                    refused_in_bucket[rb] = refused_in_bucket.get(rb, 0) + 1

        def _consider(key: TaskKey, bkey: tuple[Any, ...] | None, skip_buckets: set[tuple[Any, ...]] | None) -> bool:
            nonlocal committed, free_pos
            if not free_set or committed >= self.cores:
                return False
            arrival_skip.add(key)
            lane = authority.owners.get(self.owners[key])
            if key in counted or key in self.gathers or lane is None:
                return True
            if key in refused or (self.running and key in self._memory_blocked):
                if skip_buckets is not None and bkey is not None and (
                    (self.running and self._bucket_all_blocked(bkey))
                    or (refused_in_bucket is not None and refused_in_bucket.get(bkey, 0) >= self._bucket_count.get(bkey, 0))
                ):
                    skip_buckets.add(bkey)
                return True
            if ref_map is not None:
                depth = self.depths.get(key, 0)
                cut_ws = -1
                cut_tid = 0
                for d, (d_ws, d_tid) in ref_map.items():
                    if d >= depth and (cut_ws < 0 or d_ws < cut_ws or (d_ws == cut_ws and (cut_tid == 0 or 0 < d_tid < cut_tid))):
                        cut_ws = d_ws
                        cut_tid = d_tid
                if cut_ws >= 0:
                    existing_tok = self.requests.get(key)
                    if existing_tok is None or (
                        not existing_tok.granted and not (cut_tid > 0 and 0 < existing_tok.id < cut_tid)
                    ):
                        if cut_ws == 0:
                            if bkey is not None and not self._has_bypass_waiter(
                                depth,
                                cut_tid,
                                arrival_waiters,
                                exclude=key,
                                require_in_heap=True,
                                skip_keys=arrival_skip,
                            ):
                                return False
                            if (
                                skip_buckets is not None
                                and bkey is not None
                                and not self._has_bypass_waiter(
                                    depth,
                                    cut_tid,
                                    arrival_waiters,
                                    bucket=bkey,
                                    exclude=key,
                                    require_in_heap=True,
                                    skip_keys=arrival_skip,
                                )
                            ):
                                skip_buckets.add(bkey)
                            return True
                        if max(0, int(self.indexed[key].resources.working_set_bytes)) >= cut_ws:
                            if skip_buckets is not None and bkey is not None and self._bucket_ws_excluded(bkey, cut_ws):
                                eff_tid = cut_tid
                                for d, (d_ws, d_tid) in ref_map.items():
                                    if d < depth and d_ws < cut_ws and d_tid > eff_tid:
                                        eff_tid = d_tid
                                if not self._has_bypass_waiter(
                                    depth,
                                    eff_tid,
                                    arrival_waiters,
                                    bucket=bkey,
                                    exclude=key,
                                    require_in_heap=True,
                                    skip_keys=arrival_skip,
                                ):
                                    skip_buckets.add(bkey)
                            return True
            candidate = self.indexed[key]
            min_c = candidate.resources.min_cores
            if min_c >= lane_full.get(lane, self.cores + 1) or committed + min_c > self.cores:
                if skip_buckets is not None and bkey is not None:
                    skip_buckets.add(bkey)
                return True
            avail_budget = lane_budgets.get(lane)
            if avail_budget is None:
                counters = authority.groups[lane]
                lane_total = max(1, read_counter(counters.total))
                lane_budget = max(lane_total, int(authority.state.floors[lane]))
                avail_budget = lane_budget - _lane_reserved(counters, lane_total)
                lane_budgets[lane] = avail_budget
            if lane_committed.get(lane, 0) + min_c > avail_budget:
                lane_full[lane] = min(lane_full.get(lane, self.cores + 1), min_c)
                if skip_buckets is not None and bkey is not None:
                    skip_buckets.add(bkey)
                return True
            aff = candidate.affinity
            seat = None if aff is None else affinities.get(aff)
            if seat is None:
                if aff is not None and aff in prospective:
                    if skip_buckets is not None and bkey is not None:
                        skip_buckets.add(bkey)
                    return True
                while free_list[free_pos] not in free_set:
                    free_pos += 1
                seat = free_list[free_pos]
                free_pos += 1
                if aff is not None:
                    prospective[aff] = seat
            elif seat not in free_set:
                if skip_buckets is not None and bkey is not None:
                    skip_buckets.add(bkey)
                return True
            free_set.discard(seat)
            committed += min_c
            lane_committed[lane] = lane_committed.get(lane, 0) + min_c
            counted[key] = lane
            return True

        if free_set and committed < self.cores:
            if ready is None:
                init_a = [
                    b
                    for owner in authority.owners
                    for b in self._owner_buckets.get(owner, ())
                    if not b[2]
                ]
                skip_a: set[tuple[Any, ...]] = set()
                for key, bkey in self._iter_ready_ordered(
                    initial_buckets=init_a, skip_buckets=skip_a, pull_global=False
                ):
                    if not _consider(key, bkey, skip_a):
                        break
            else:
                for key in ready:
                    if not _consider(key, None, None):
                        break
        for key, lane in self.expected.items():
            if counted.get(key) != lane:
                authority.groups[lane].withdraw_contender()
        for key, lane in counted.items():
            if self.expected.get(key) != lane:
                authority.groups[lane].dispatch_contender()
        sent = {key for key, *_ in sends}
        self.expected = {key: lane for key, lane in counted.items() if key not in sent}

    def _next_deferred_wake(self) -> float:
        while self._deferred_heap:
            wake_at, key = self._deferred_heap[0]
            if self.deferred.get(key) == wake_at and key in self.pending:
                return wake_at
            heapq.heappop(self._deferred_heap)
        return min(self.deferred.values())

    def receive(self, ready, dispatched):
        timeout = CPU_POLL_SECONDS
        if self.deferred and not ready and not self.running:
            self.progress.heartbeat()
            timeout = max(CPU_POLL_SECONDS, self._next_deferred_wake() - time.monotonic())
        if self.group is not None:
            for worker, reply in self.group.receive(timeout=0.0 if dispatched else timeout):
                self.completed(worker, reply)
            for worker, released_affinities in self.group.released:
                self._prune_residents(worker, released_affinities, record=False)
            self.group.released.clear()
            self.group.reclaim_attachments()
        elif not dispatched:
            if not ready and not self.running and not self.deferred:
                raise InvariantError("graph has pending work but no executable dependency")
            time.sleep(timeout if self.deferred else WAKE_SECONDS)

    def run(self):
        if not self.prepare():
            return self.results
        try:
            with signal_boundary(self.cancel):
                self.start_workers()
                while self.pending or self.running or self.expansions:
                    if self.stopped:
                        raise RunInterrupted(signal.SIGINT)
                    self._sync_ready()
                    if not self._ready_in_heap and not self.running and not any(k in self.pending for k in self.deferred):
                        raise InvariantError("graph has unfinished work but no executable dependency")
                    self.refresh_lanes()
                    dispatched, has_ready = self.dispatch_pass()
                    self.receive(has_ready, dispatched)
                if self._session is not None:
                    self._session.completed.update(self.results.keys() & self._session.chain_keys)
                    if self.group is not None:
                        self.group.authority.reconcile(set(), self._session.completed)
        except BaseException as error:
            from .records import record_task_failure

            try:
                failed = self.group.failed_task if self.group is not None else next(iter(self.running), None)
                if failed is not None and not isinstance(error, (KeyboardInterrupt, SystemExit)):
                    record_task_failure(failed, error)
            except Exception:  # attribution is bookkeeping: it must never replace the run's own error
                _LOG.debug("could not attribute the failed task", exc_info=True)
            if self._session is not None:
                self._session.close(abort=True)
            elif self.group is not None:
                self.group.close(abort=True)
            raise
        finally:
            self.progress.close()
            retained = self.residents.values() if self._session is None else ()
            for token in (*self.requests.values(), *retained):
                token.release()
            if self.group is not None and self._session is None:
                self.group.close()
            if self.in_process and self._session is None:
                from .workers import release_local_state

                release_local_state()
            if self.injected_governor:
                set_governor(self.previous_governor)
        # The original order already contains every public key, including precompleted inputs.
        if not self.retain_intermediates:
            return {key: self.results[key] for key in self.original_order if key in self.results}
        order = (*self.original_order, *sorted(self.results.keys() - set(self.original_order)))
        return {key: self.results[key] for key in order if key in self.results}
