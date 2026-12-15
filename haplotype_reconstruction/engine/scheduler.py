"""Execute dependency graphs, expansions and bounded affinity sessions.

Solo widening lets the only runnable task use the node's free CPUs up to
its declared maximum. Ready peers enter the lane accounting before it
rebalances, and live teams return their loans at work boundaries.
"""

from __future__ import annotations

import bisect
import logging
import math
import signal
import threading
import time
from collections.abc import Callable, Mapping, Sequence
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
from .runtime import RunInterrupted, affinity_cpus, configure_worker, current_settings, signal_boundary, start

if TYPE_CHECKING:
    from .workers import WorkerGroup

_LOG = logging.getLogger(__name__)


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
        self._pending_floors: dict[str | None, int] = {}
        self._memory_blocked: set[TaskKey] = set()
        self._memory_released_seen: int = self.governor._released()
        self._memory_blocked_at: float = 0.0
        self._memory_blocked_live: int = 0
        # Event-driven Kahn dependency tracking + incrementally maintained sorted ready queue.
        self._remaining_deps: dict[TaskKey, int] = {}
        self._dependents: dict[TaskKey, list[TaskKey]] = {}
        self._expansion_remaining: dict[TaskKey, int] = {}
        self._child_expansion: dict[TaskKey, TaskKey] = {}
        self._ready_set: set[TaskKey] = set()
        self._ready_sorted: list[TaskKey] = []
        self._ready_order_keys: list[tuple[Any, ...]] = []
        self._newly_ready: list[TaskKey] = []
        self._ready_needs_resort: bool = False
        self._ready_compact: bool = False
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

    def _register_task_deps(self, task: Task) -> None:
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
            self.indexed[gather.key] = gather
            self.owners[gather.key] = self.owners[parent]
            self.pending.add(gather.key)
            self.depths[gather.key] = self.depths[parent]
            self.gathers[gather.key] = (parent, worker)
            self._register_task_deps(gather)

    def _unlock_result(self, key: TaskKey) -> None:
        if key in self._results_seen:
            return
        self._results_seen.add(key)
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
        measured, count_cost = self.learned_cost.get(
            (key.stage, task.function.__module__, task.function.__qualname__), (0.0, 0)
        )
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
        for message in reply.diagnostics:
            _LOG.info("%s", message)
        task = self.indexed[reply.key]
        kind = (task.key.stage, task.function.__module__, task.function.__qualname__)
        seconds, samples = self.learned_cost.get(kind, (0.0, 0))
        self.learned_cost[kind] = (seconds + reply.wall_seconds, samples + 1)
        if not self._ready_needs_resort and len(self._ready_set) > 1:
            # Re-sort only when ready tasks include a cost==0 task whose learned cost just changed
            # alongside at least one task of a different kind or explicit cost.
            has_zero_same = False
            has_other = False
            for rk in self._ready_set:
                rt = self.indexed[rk]
                if rt.resources.cost == 0.0 and self._task_kind(rt) == kind:
                    has_zero_same = True
                else:
                    has_other = True
                if has_zero_same and has_other:
                    self._ready_needs_resort = True
                    break
        token = self.requests.pop(reply.key)
        self.running.pop(reply.key, None)
        self.assigned_lanes.pop(reply.key, None)
        for identity, resident in tuple(self.residents.items()):
            if identity[0] == worker and identity[1] not in reply.resident_affinities:
                resident.release()
                del self.residents[identity]
        if isinstance(reply.value, Deferred):
            if reply.key in self.gathers:
                parent = self.gathers[reply.key][0]
                self.governor.suspend(token.id)
                self.requests[parent] = token
            elif (
                task.affinity is not None
                and task.affinity in reply.resident_affinities
                and (worker, task.affinity) not in self.residents
            ):
                self.governor.rest(token.id)
                self.residents[worker, task.affinity] = token
            else:
                token.release(reply.peak_bytes)
            if self.on_task is not None:
                self.on_task(task, reply)
            if reply.key not in self.deferred:
                _LOG.info("[cooperate] waiting: %s", reply.value.reason)
            self.deferred[reply.key] = time.monotonic() + POLL_SECONDS
            self.pending.add(reply.key)
            if reply.key not in self._ready_set:
                self._ready_set.add(reply.key)
                self._newly_ready.append(reply.key)
            return
        self.deferred.pop(reply.key, None)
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
        finished = reply.key
        while finished in self.gathers:
            parent, _ = self.gathers.pop(finished)
            self.results[parent] = reply.value
            self._unlock_result(parent)
            children, continuation, _ = self.expansions.pop(parent)
            self._expansion_remaining.pop(parent, None)
            if not self.retain_intermediates:
                self.release_consumed(children, continuation)
            finished = parent
        if (
            task.affinity is not None
            and task.affinity in reply.resident_affinities
            and (worker, task.affinity) not in self.residents
        ):
            self.governor.rest(token.id)
            self.residents[worker, task.affinity] = token
        else:
            token.release(reply.peak_bytes)
        if self.on_task is not None:
            self.on_task(task, reply)
        self.progress.finished(reply.key)
        self.progress.emit()
        # Completed tasks need only their result; an expansion's parent completes through its gather.
        # Drop arguments so each round's evidence and shared-memory backing can be released.
        if task.args or task.kwargs:
            self.indexed[reply.key] = replace(task, args=(), kwargs={})

    def accept_expansion(self, task, reply, worker, token):
        """Validate and publish one expansion before exposing its children."""
        expansion = reply.value
        child_keys = tuple(child.key for child in expansion.subtasks)
        if len(set(child_keys)) != len(child_keys) or set(child_keys) & (self.indexed.keys() | self.results.keys()):
            token.release()
            raise SettingsError("expansion task keys must be new and unique")
        gather = expansion.gather
        if gather.key == task.key:
            gather = replace(gather, key=replace(task.key, unit=task.key.unit + ".gather"))
        if gather.key in self.indexed or gather.key in self.results or gather.key in child_keys:
            token.release()
            raise SettingsError("expansion gather key must be unique (or the parent key)")
        if gather.affinity is None:
            gather = replace(gather, affinity=task.affinity)
        elif gather.affinity != task.affinity:
            token.release()
            raise SettingsError("expansion gather must use its parent's affinity")
        gather = replace(gather, depends_on=tuple(dict.fromkeys((*gather.depends_on, *child_keys))))
        available = {*self.results, *self.indexed, *child_keys, gather.key} - {task.key}
        for child in (*expansion.subtasks, gather):
            if set(child.depends_on) - available:
                token.release()
                raise SettingsError("expanded child depends on an unfinished parent or unknown task")
            if child.resources.min_cores > self.cores:
                token.release()
                raise ResourceError("expanded task CPU minimum exceeds allocation")
        new = (*expansion.subtasks, gather)
        # The new tasks' own checks (CPU ranges, references, writers, cycles among them), with finished stand-ins
        # for the existing tasks they depend on; then cycles through the unfinished graph. A suspended parent
        # is completed by its gather, not a resolved leaf: earlier expansions keep that dependency, so cycles
        # through them cannot disappear behind placeholders. Finished tasks depend on nothing.
        new_keys = {child.key for child in new}
        standing = {
            dependency: Task(dependency, _precompleted)
            for child in new
            for dependency in child.depends_on
            if dependency not in new_keys
        }
        depends = {key: self.indexed[key].depends_on for key in (*self.pending, *self.running)}
        for parent, (_, continuation, _) in self.expansions.items():
            depends[parent] = (continuation.key,)
            depends[continuation.key] = continuation.depends_on
        depends[task.key] = (gather.key,)
        depends.update((child.key, child.depends_on) for child in new)
        try:
            dependency_order((*new, *standing.values()))
            cycle = cyclic_keys(depends)
            if cycle:
                raise SettingsError(f"task graph contains a dependency cycle: {cycle}")
        except BaseException:
            token.release()
            raise
        for child in new:
            for output in child.outputs:
                previous = self.writers.get(output)
                if previous is not None and not (child.key == gather.key and previous == task.key):
                    token.release()
                    raise SettingsError(f"{output}: expanded task conflicts with writer {previous}")
                self.writers[output] = child.key
        self.governor.suspend(token.id)
        self.requests[task.key] = token
        self.expansions[task.key] = (child_keys, gather, worker)
        parent_priority = self.priorities.get(task.key, 0.0)
        for child in expansion.subtasks:
            self.indexed[child.key] = child
            self.owners[child.key] = child.affinity if child.affinity is not None else self.owners[task.key]
            self.priorities.setdefault(child.key, parent_priority)
            self.pending.add(child.key)
            self.parents[child.key] = task.key
            self.depths[child.key] = self.depths[task.key] + 1
            self._child_expansion[child.key] = task.key
            self._register_task_deps(child)
        if child_keys:
            self._expansion_remaining[task.key] = len(child_keys)
        else:
            self._activate_gather(task.key)
        self.progress.add((*expansion.subtasks, gather))
        self.progress.finished(reply.key)
        self.progress.emit()
        # Its gather completes it; its arguments (a round's evidence, a session) are never needed again.
        if task.args or task.kwargs:
            self.indexed[task.key] = replace(task, args=(), kwargs={})
        return

    def release_consumed(self, children, continuation):
        """Release expansion-local values once their gather has consumed them."""
        # Every child is consumed by this gather. Preserve any values
        # another already-declared task still reads (pending or running: a running
        # task may defer and re-dispatch later). Child task keys are private to
        # Expansion; normal caller-supplied results stay public.
        candidates = {*children, continuation.key} - self.public_keys
        referenced = set()
        for key in (*self.pending, *self.running):
            referenced.update(_references((self.indexed[key].args, self.indexed[key].kwargs)))
        for _, waiting_gather, _ in self.expansions.values():
            referenced.update(_references((waiting_gather.args, waiting_gather.kwargs)))
        for key in candidates - referenced:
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
        # The observer keeps accounting maps, not the graph run and its results.
        cores, indexed, running = self.cores, self.indexed, self.running
        self.progress.start(
            self.group,
            lambda: sum(min(cores, indexed[key].resources.max_cores) for key in running.copy()),
        )

    def ready_tasks(self):
        # Catch up any results inserted directly outside completed() (e.g. direct unit benchmarks).
        if len(self.results) > len(self._results_seen):
            for key in tuple(self.results.keys() - self._results_seen):
                self._unlock_result(key)
        # Drop any leading tasks removed directly from self.pending (O(1) per head pop).
        while self._ready_sorted and self._ready_sorted[0] not in self.pending:
            popped = self._ready_sorted.pop(0)
            self._ready_order_keys.pop(0)
            self._ready_set.discard(popped)
        if self._ready_needs_resort:
            self._ready_set &= self.pending
            pairs = sorted((self.task_order(key), key) for key in self._ready_set)
            self._ready_order_keys = [pair[0] for pair in pairs]
            self._ready_sorted = [pair[1] for pair in pairs]
            self._newly_ready.clear()
            self._ready_needs_resort = False
            self._ready_compact = False
        else:
            if self._ready_compact or len(self._ready_sorted) > len(self._ready_set):
                kept_orders: list[tuple[Any, ...]] = []
                kept_keys: list[TaskKey] = []
                for order_key, key in zip(self._ready_order_keys, self._ready_sorted, strict=True):
                    if key in self.pending:
                        kept_orders.append(order_key)
                        kept_keys.append(key)
                    else:
                        self._ready_set.discard(key)
                self._ready_order_keys = kept_orders
                self._ready_sorted = kept_keys
                self._ready_compact = False
            if self._newly_ready:
                existing = set(self._ready_sorted)
                fresh = [key for key in dict.fromkeys(self._newly_ready) if key in self.pending and key not in existing]
                self._newly_ready.clear()
                if fresh:
                    if not self._ready_sorted:
                        pairs = sorted((self.task_order(key), key) for key in fresh)
                        self._ready_order_keys = [pair[0] for pair in pairs]
                        self._ready_sorted = [pair[1] for pair in pairs]
                    elif len(fresh) <= 16:
                        for key in fresh:
                            order_key = self.task_order(key)
                            pos = bisect.bisect_left(self._ready_order_keys, order_key)
                            self._ready_order_keys.insert(pos, order_key)
                            self._ready_sorted.insert(pos, key)
                    else:
                        pairs = [(order_key, key) for order_key, key in zip(self._ready_order_keys, self._ready_sorted, strict=True)]
                        pairs.extend((self.task_order(key), key) for key in fresh)
                        pairs.sort()
                        self._ready_order_keys = [pair[0] for pair in pairs]
                        self._ready_sorted = [pair[1] for pair in pairs]
        eligible = self._ready_sorted
        if self.deferred:
            now = time.monotonic()
            ready = [key for key in eligible if self.deferred.get(key, 0.0) <= now]
        else:
            ready = list(eligible)
        if not eligible and not self.running:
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
                        rt_cpus = counters.runtime_cpus.value
                        lane_reserved = max(
                            counters.effective_reserved(),
                            min(rt_cpus, lane_total // 2) - 1 if rt_cpus > 0 else 0,
                        )
                        min_cores = self.indexed[key].resources.min_cores
                        if lane_load.get(existing, 0) + lane_reserved + min_cores > lane_total:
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

    def refresh_lanes(self, ready):
        if self.group is not None:
            released_now = self.governor._released()
            live_now, limit_now = self.governor.pressure_sample()
            if self._memory_blocked:
                now = time.monotonic()
                blocked_at = getattr(self, "_memory_blocked_at", 0.0)
                blocked_live = getattr(self, "_memory_blocked_live", 0)
                if (
                    released_now != self._memory_released_seen
                    or not self.running
                    or (blocked_live > 0 and live_now < blocked_live)
                    or (blocked_at > 0.0 and now - blocked_at >= MEMORY_POLL_SECONDS)
                ):
                    self._memory_blocked.clear()
                    self._memory_released_seen = released_now
                    self._memory_blocked_at = 0.0
                    self._memory_blocked_live = 0
            else:
                self._memory_released_seen = released_now
            active_running = {self.owners[k] for k in self.running}
            active_affinities = {
                *(self.owners[k] for k in self.running if self.owners.get(k) is not None),
                *(self.owners[k] for k in self.expansions if self.owners.get(k) is not None),
            }
            lane_cap = self._effective_lane_cap(ready, active_affinities)
            new_owner_budget = max(0, lane_cap - len(active_affinities))
            new_owners: set[str | None] = set()
            dispatchable: list[TaskKey] = []
            for k in ready:
                if k in self._memory_blocked:
                    continue
                if self.running and limit_now > 0 and k not in self.gathers:
                    ws = max(0, int(self.indexed[k].resources.working_set_bytes))
                    if ws > 0 and live_now + min(ws, limit_now) >= limit_now:
                        continue
                owner = self.owners[k]
                if owner is None or owner in active_affinities or owner in new_owners:
                    dispatchable.append(k)
                elif len(new_owners) < new_owner_budget:
                    new_owners.add(owner)
                    dispatchable.append(k)
            gathers_ready = [k for k in dispatchable if k in self.gathers]
            active_ready = [k for k in dispatchable if self.owners[k] in active_affinities]
            ready_owners = dict.fromkeys(self.owners[k] for k in (*gathers_ready, *active_ready, *dispatchable))
            # Withdraw unsent expected contenders on lanes with no running tasks so idle
            # lanes can be evicted cleanly when higher-priority work awaits a lane.
            for key, lane in tuple(self.expected.items()):
                if self.owners[key] not in active_running:
                    self.group.authority.groups[lane].withdraw_contender()
                    del self.expected[key]
            running_floors: dict[str | None, int] = {}
            for k in self.running:
                owner = self.owners[k]
                running_floors[owner] = min(self.cores, running_floors.get(owner, 0) + self.indexed[k].resources.min_cores)
            self.group.authority.set_floors(running_floors)
            running_owners = active_running | (active_affinities & ready_owners.keys())
            needed = ready_owners.keys() | running_owners
            done = self.results.keys() if self._session is None else self.results.keys() | self._session.completed
            self.group.authority.reconcile(needed, done, ready=ready_owners, running=running_owners)
            # Demand uses declared widths of dispatchable ready and running tasks, allowing a task that started
            # narrow to grow as peers release CPUs at their boundaries. Inner maps re-read the share.
            # Existing claims and holds protect in-flight work.
            demand: dict[str | None, int] = {}
            for k in (*dispatchable, *self.running):
                owner = self.owners[k]
                demand[owner] = min(self.cores, demand.get(owner, 0) + self.indexed[k].resources.max_cores)
            self.group.authority.limit(demand)
            # Persist pending floor reservations for ready tasks awaiting CPU shrink across passes
            # (eliminates floor-rollback livelock when min_cores > cores // lanes or load + min_cores > share).
            floors = dict(running_floors)
            total_floors = sum(floors.get(owner, 0) for owner in self.group.authority.owners)
            pending_floors: dict[str | None, int] = {}
            reserved_owners: set[str | None] = set()
            for k in (*gathers_ready, *dispatchable):
                owner = self.owners[k]
                if owner in reserved_owners or owner not in self.group.authority.owners or k in self._memory_blocked:
                    continue
                task = self.indexed[k]
                if k in self.gathers:
                    handle = self.group.handles[self.gathers[k][1]]
                    if not handle.ready or handle.busy is not None:
                        continue
                    needed_floor = min(self.cores, task.resources.min_cores)
                else:
                    if task.affinity in self.group.affinities:
                        handle = self.group.handles[self.group.affinities[task.affinity]]
                        if not handle.ready or handle.busy is not None:
                            continue
                    needed_floor = min(self.cores, running_floors.get(owner, 0) + task.resources.min_cores)
                current_floor = floors.get(owner, 0)
                if needed_floor > current_floor and total_floors - current_floor + needed_floor <= self.cores:
                    floors[owner] = needed_floor
                    pending_floors[owner] = needed_floor
                    total_floors = total_floors - current_floor + needed_floor
                    reserved_owners.add(owner)
            self._pending_floors = pending_floors
            self.group.authority.set_floors(floors)
            # Ready tasks per lane not yet started: while a lane has some, its long units may widen at runtime
            # (PoolSeat.runtime_team); the counts are a hint, refreshed every pass.
            waiting: dict[str | None, int] = {}
            for k in dispatchable:
                waiting[self.owners[k]] = waiting.get(self.owners[k], 0) + 1
            for owner, index in self.group.authority.owners.items():
                self.group.authority.groups[index].pending.value = waiting.get(owner, 0)
            self.group.authority.refresh()  # every lane's total, once per pass

    def dispatch_pass(self, ready):
        """Admit ready tasks in order, then send the pass's counted arrivals."""
        from .workers import perform_task

        if self.group is not None and (self.governor.under_pressure() or self.governor.recovery_requested()):
            self.group.release_idle()
        active_affinities = {
            *(self.owners[k] for k in self.running if self.owners.get(k) is not None),
            *(self.owners[k] for k in self.expansions if self.owners.get(k) is not None),
        }
        lane_cap = self._effective_lane_cap(ready, active_affinities)
        dispatched = False
        running_cores = sum(self.indexed[k].resources.min_cores for k in self.running)
        idle = None if self.group is None else sum(1 for h in self.group.handles if h.ready and h.busy is None)
        lane_load: dict[int, int] = {}
        for k in self.running:
            if k in self.assigned_lanes:
                held = self.assigned_lanes[k]
                lane_load[held] = lane_load.get(held, 0) + self.indexed[k].resources.min_cores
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
            active = {self.owners[k] for k in self.pending} | {self.owners[k] for k in self.running}
            reserved = {
                *(worker for chain, worker in self.group.affinities.items() if chain in active),
                *(worker for _, _, worker in self.expansions.values()),
            }
            if self.gathers or self.group.affinities:
                pinned = [k for k in ready if k in self.gathers or self.indexed[k].affinity in self.group.affinities]
                if pinned:
                    chosen = set(pinned)
                    ready = pinned + [k for k in ready if k not in chosen]
        sends: list[tuple[TaskKey, int, Task, tuple[int, int], int]] = []
        refused: set[TaskKey] = set()  # held back by memory this pass
        refused_owners: set[str | None] = set()
        probed_new_owners: set[str | None] = set()
        for key in ready:
            if idle is not None and idle <= 0:
                break  # every worker is busy: nothing more can start this pass
            if key in self._memory_blocked and self.running:
                refused.add(key)
                continue
            task = self.indexed[key]
            owner = self.owners[key]
            if key not in self.gathers and task.resources.min_cores >= full.get(owner, self.cores + 1):
                continue
            affinity = task.affinity
            if owner is not None and owner not in active_affinities:
                if owner not in probed_new_owners and len(active_affinities) + len(probed_new_owners) >= lane_cap:
                    continue
            if running_cores + task.resources.min_cores > self.cores:
                continue
            if self.group is not None:
                if key in self.gathers:
                    worker = self.gathers[key][1]
                    handle = self.group.handles[worker]
                    if not handle.ready or handle.busy is not None:
                        continue
                else:
                    expanding = self.parents.get(key)
                    own = {
                        index
                        for index in (
                            None if owner is None else self.group.affinities.get(owner),
                            self.expansions[expanding][2] if expanding in self.expansions else None,
                        )
                        if index is not None
                    }
                    available_worker = self.group.free_worker(affinity, reserved, own)
                    if available_worker is None:
                        continue
                    worker = available_worker
                if task.function.__module__ == "__main__" or "<locals>" in task.function.__qualname__:
                    raise SettingsError(f"{key}: process tasks must be importable module-level functions")
            else:
                worker = 0
            needed_floor = 0
            if self.group is not None:
                existing = self.group.authority.owners.get(owner)
                current_load = 0 if existing is None else lane_load.get(existing, 0)
                needed_floor = task.resources.min_cores if key in self.gathers else current_load + task.resources.min_cores
                if not self._can_acquire_lane(key, owner, needed_floor, lane_load):
                    if key not in self.gathers:
                        full[owner] = min(full.get(owner, self.cores + 1), task.resources.min_cores)
                    continue
            token = self.requests.get(key)
            was_gather_borrowed = False
            was_granted = False if token is None else bool(token.granted)
            if key in self.gathers and token is None:
                parent = self.gathers[key][0]
                token = self.requests.pop(parent)
                self.requests[key] = token
                self.governor.queue(token.id)
                was_gather_borrowed = True
                was_granted = bool(token.granted)
            elif token is None:
                parent_key = self.parents.get(key)
                parent_token = None if parent_key is None else self.requests.get(parent_key)
                token = self.governor.request(
                    label=f"{key.stage}.{key.unit}",
                    queued=True,
                    outer=True,
                    parent=0 if parent_token is None else parent_token.id,
                    depth=self.depths[key],
                    working_set_bytes=max(0, int(task.resources.working_set_bytes)),
                )
                self.requests[key] = token
            if not token.poll(fresh=True):
                refused.add(key)
                self._memory_blocked.add(key)
                if getattr(self, "_memory_blocked_at", 0.0) <= 0.0:
                    self._memory_blocked_at = time.monotonic()
                live_refused = self.governor.pressure_sample()[0]
                prev_live = getattr(self, "_memory_blocked_live", 0)
                self._memory_blocked_live = live_refused if prev_live <= 0 else min(prev_live, live_refused)
                if owner is not None and owner not in active_affinities:
                    probed_new_owners.add(owner)
                if self.group is not None:
                    refused_owners.add(owner)
                continue
            if self.group is not None:
                lane = self.group.authority.acquire(owner, minimum=needed_floor)
                if lane is None:
                    if was_gather_borrowed:
                        self.requests.pop(key, None)
                        self.governor.suspend(token.id)
                        self.requests[self.gathers[key][0]] = token
                    elif not was_granted:
                        self.requests.pop(key, None)
                        token.release(record=False)
                    if key not in self.gathers:
                        full[owner] = min(full.get(owner, self.cores + 1), task.resources.min_cores)
                    continue
                counters = self.group.authority.groups[lane]
                # Hand a lane no more tasks than its CPUs admit (accounting for non-reclaimable runtime-straggler
                # reservations): the rest would wait in begin_task on their workers, starving other lanes.
                lane_total = max(1, read_counter(counters.total))
                lane_reserved = max(
                    counters.effective_reserved(),
                    min(counters.runtime_cpus.value, lane_total // 2) - 1 if counters.runtime_cpus.value > 0 else 0,
                )
                load = lane_load.get(lane, 0) + lane_reserved + task.resources.min_cores
                if key not in self.gathers and load > lane_total:
                    if was_gather_borrowed:
                        self.requests.pop(key, None)
                        self.governor.suspend(token.id)
                        self.requests[self.gathers[key][0]] = token
                    elif not was_granted:
                        self.requests.pop(key, None)
                        token.release(record=False)
                    keep_floor = max(lane_load.get(lane, 0), self._pending_floors.get(owner, 0))
                    self.group.authority.set_floor(owner, keep_floor)
                    full[owner] = min(full.get(owner, self.cores + 1), task.resources.min_cores)
                    continue
                self.assigned_lanes[key] = lane
            self._memory_blocked.discard(key)
            action = _resolved_task(task, self.results)
            self.pending.remove(key)
            self._ready_set.discard(key)
            if self._ready_sorted and self._ready_sorted[0] == key:
                self._ready_sorted.pop(0)
                self._ready_order_keys.pop(0)
            else:
                self._ready_compact = True
            self.running[key] = worker
            running_cores += task.resources.min_cores
            if idle is not None:
                idle -= 1
            if key in self.assigned_lanes:
                held = self.assigned_lanes[key]
                lane_load[held] = lane_load.get(held, 0) + task.resources.min_cores
                if self.group is not None and key in self.gathers:
                    self.group.authority.set_floor(owner, min(self.cores, lane_load[held]))
            if owner is not None:
                active_affinities.add(owner)
                probed_new_owners.discard(owner)
            dispatched = True
            if self.group is None:
                self.completed(worker, perform_task(action, token.held, FixedBudget(self.cores)))
                break
            self.group.pin(affinity, worker)
            self.group.claim(worker, key)
            sends.append((key, worker, action, token.held, self.assigned_lanes[key]))
        if self.group is not None:
            self.count_arrivals(ready, sends, refused, running_cores, lane_load)
            for _, worker, action, token_held, lane in sends:
                self.group.send(worker, action, token_held, lane=lane)
            if refused_owners:
                running_owners = {self.owners[k] for k in self.running}
                for refused_owner in refused_owners:
                    if refused_owner not in running_owners:
                        self.group.authority.lend_idle(refused_owner)
            if sends:
                # The resolved gather carries all child values. Once sent,
                # the transport's in-flight holds protect the segments;
                # keeping this local action retained the entire last wave.
                sends.clear()
                del action
        if dispatched:
            self._queue_dirty = True
        return dispatched, ready

    def count_arrivals(self, ready, sends, refused, running_cores, lane_load):
        # Tasks on their way count as arriving in their lanes before any of this pass's tasks is sent: the
        # pass's sends, and as many further ready tasks as there are workers this pass left free (idle, or
        # still starting) AND fit within both global cores and their lane's CPU allowance. Bounding per-lane
        # arrivals prevents queued tasks on a full lane from inflating arriving(), slashing fair share and
        # blocking work-conserving borrowing.
        counted = {key: lane for key, *_, lane in sends}
        free = {i for i, handle in enumerate(self.group.handles) if handle.busy is None}
        committed = running_cores  # the minima of running tasks, this pass's sends included
        lane_committed = dict(lane_load)
        prospective: dict[Any, int] = {}  # unpinned affinity -> the worker its first counted task takes
        for key in ready:
            if not free:
                break
            lane = self.group.authority.owners.get(self.owners[key])
            if key in counted or key in self.gathers or key in refused or lane is None:
                continue
            candidate = self.indexed[key]
            if committed + candidate.resources.min_cores > self.cores:
                continue
            counters = self.group.authority.groups[lane]
            lane_total = max(1, read_counter(counters.total))
            lane_reserved = max(
                counters.effective_reserved(),
                min(counters.runtime_cpus.value, lane_total // 2) - 1 if counters.runtime_cpus.value > 0 else 0,
            )
            lane_budget = max(lane_total, int(self.group.authority.state.floors[lane]))
            if lane_committed.get(lane, 0) + lane_reserved + candidate.resources.min_cores > lane_budget:
                continue
            seat = None if candidate.affinity is None else self.group.affinities.get(candidate.affinity)
            if seat is None:
                if candidate.affinity is not None and candidate.affinity in prospective:
                    continue
                seat = min(free)
                if candidate.affinity is not None:
                    prospective[candidate.affinity] = seat
            elif seat not in free:
                continue
            free.discard(seat)
            committed += candidate.resources.min_cores
            lane_committed[lane] = lane_committed.get(lane, 0) + candidate.resources.min_cores
            counted[key] = lane
        for key, lane in self.expected.items():
            if counted.get(key) != lane:
                self.group.authority.groups[lane].withdraw_contender()
        for key, lane in counted.items():
            if self.expected.get(key) != lane:
                self.group.authority.groups[lane].dispatch_contender()
        sent = {key for key, *_ in sends}
        self.expected = {key: lane for key, lane in counted.items() if key not in sent}

    def receive(self, ready, dispatched):
        timeout = CPU_POLL_SECONDS
        if self.deferred and not ready and not self.running:
            self.progress.heartbeat()
            timeout = max(CPU_POLL_SECONDS, min(self.deferred.values()) - time.monotonic())
        if self.group is not None:
            for worker, reply in self.group.receive(timeout=0.0 if dispatched else timeout):
                self.completed(worker, reply)
            for worker, released_affinities in self.group.released:
                for identity, resident in tuple(self.residents.items()):
                    if identity[0] == worker and identity[1] not in released_affinities:
                        resident.release(record=False)
                        del self.residents[identity]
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
                    ready = (
                        self.ready_tasks()
                        if (self._queue_dirty or self.deferred or not self.running)
                        else self._cached_ready
                    )
                    self.refresh_lanes(ready)
                    dispatched, ready = self.dispatch_pass(ready)
                    self.receive(ready, dispatched)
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
        order = (*self.original_order, *sorted(self.results.keys() - set(self.original_order)))
        return {
            key: self.results[key]
            for key in order
            if key in self.results and (self.retain_intermediates or key in self.public_keys)
        }
