"""Node-local CPU and memory admission shared by cooperating callers on Linux."""

import math
import os
import re
import resource
import shutil
import sys
from collections import OrderedDict, deque
from concurrent.futures import CancelledError, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from itertools import count
from numbers import Integral, Real
from operator import length_hint
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from threading import Condition, get_native_id
from time import monotonic, thread_time


# Cleanup has its own bound, independent of a possibly exhausted work deadline.
_SHUTDOWN_S = 2.


class LargerDraw(MemoryError):
    """The realized chromosome needs a higher reservation before retry."""


def _map_ranges(kernel, count, threads, work, *, pool=None):
    """Run independent slices within a caller's existing thread grant.

    The caller owns one slice. Dispatch the first cold call alone, so
    workers never have to coordinate compilation. Reuse an outer pool
    over dependent waves and collect all results before advancing.
    """
    width = min(count, threads)
    if width <= 1:
        return (work(0, count),)

    def lane(i):
        return work(i * count // width, (i + 1) * count // width)

    with ThreadPoolExecutor(width-1) if pool is None else nullcontext(pool) as workers:
        cold = not kernel.signatures
        if cold:
            first = lane(0)
        others = [workers.submit(lane, i) for i in range(1, width)]
        if not cold:
            first = lane(0)
        return first, *(job.result() for job in others)


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def resolve_cpus(request=None) -> int:
    """Explicit CPUs must fit affinity. Auto also honors fractional ancestor quotas."""
    available = len(os.sched_getaffinity(0))
    if request is not None and request != "auto":
        cpus = _positive("cpus", request)
        if cpus > available:
            raise ValueError("CPU grant exceeds process affinity")
        return cpus
    for directory, legacy in _controllers("cpu"):
        try:
            if legacy:
                quota = int((directory / "cpu.cfs_quota_us").read_text())
                period = int((directory / "cpu.cfs_period_us").read_text())
            else:
                quota, period = map(int, (directory / "cpu.max").read_text().split())
        except (OSError, ValueError):
            # Controllers may be disabled or unlimited ("max") at the leaf.
            continue
        if quota > 0 and period > 0:
            available = min(available, -(-quota // period))
    return available


def parse_memory(value) -> int:
    """Positive bytes, or a decimal size with binary K/M/G/T units, rounded down."""
    if isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:([kmgt])(?:i?b)?|b)?\s*", value.lower())
        if match:
            shift = {"k": 10, "m": 20, "g": 30, "t": 40}.get(match[2], 0)
            value = int(Fraction(match[1]) * (1 << shift))
    return _positive("memory_limit", value)


def resolve_memory(request=None) -> int:
    """Total byte ceiling. Check live headroom separately when admitting work."""
    capacity = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    limits = [limit for _, limit in _limits()]
    if limits:
        capacity = min(capacity, min(limits))
    else:
        # Some jobs expose the allocation only through Slurm, in MiB.
        def count(name):
            raw = os.environ.get(name, "")
            return int(raw) if raw.isdecimal() else 0

        cpus = count("SLURM_CPUS_ON_NODE") or count("SLURM_CPUS_PER_TASK") or len(os.sched_getaffinity(0))
        mib = count("SLURM_MEM_PER_NODE") or count("SLURM_MEM_PER_CPU") * cpus
        if mib:
            capacity = min(capacity, mib << 20)
    if request is not None and request != "auto":
        capacity = min(capacity, parse_memory(request))
    if capacity <= 0:
        raise MemoryError("no memory available in the process grant")
    return capacity


def _controllers(controller):
    """Walk visible v1 and v2 ancestors, including subtree mounts."""
    try:
        groups = Path("/proc/self/cgroup").read_text().splitlines()
        mounts = Path("/proc/self/mountinfo").read_text(errors="surrogateescape").splitlines()
    except OSError:
        return
    paths = {}
    for line in groups:
        _, controllers, name = line.split(":", 2)
        if not controllers or controller in controllers.split(","):
            paths["cgroup" if controllers else "cgroup2"] = Path(name)
    for record in mounts:
        fields, fs = record.split(" - ", 1)
        kind, _, options = fs.split()[:3]
        if kind not in paths or kind == "cgroup" and controller not in options.split(","):
            continue
        root, mount = (Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), s)) for s in fields.split()[3:5])
        member = paths[kind]
        if ".." in member.parts:
            continue
        if member.is_relative_to(root):
            directory = mount / member.relative_to(root)
        else:
            # A private namespace may report membership relative to its mount.
            directory = mount / member.relative_to("/")
            try:
                processes = (directory / "cgroup.procs").read_text().splitlines()
            except OSError:
                continue
            if str(os.getpid()) not in processes:
                continue
        while True:
            yield directory, kind == "cgroup"
            if directory == mount:
                break
            directory = directory.parent


def _limits():
    """Pair each finite byte ceiling with the usage of that same group."""
    for directory, legacy in _controllers("memory"):
        file = directory / ("memory.limit_in_bytes" if legacy else "memory.max")
        try:
            limit = int(file.read_text())
        except (OSError, ValueError):
            continue
        # Legacy 'unlimited' is LONG_MAX rounded down to a whole page.
        if legacy and limit == (1 << 63) - os.sysconf("SC_PAGE_SIZE"):
            continue
        yield directory / ("memory.usage_in_bytes" if legacy else "memory.current"), limit


def _reclaimable(usage):
    # Exclude dirty and in-flight writes from the inactive file estimate.
    prefix = "total_" if usage.name == "memory.usage_in_bytes" else ""
    try:
        stat = dict(line.split() for line in usage.with_name("memory.stat").read_text().splitlines())
    except OSError:
        return 0
    if not prefix:
        return max(0, int(stat.get("inactive_file", 0)) - int(stat.get("file_dirty", 0))
                   - int(stat.get("file_writeback", 0)))
    return max(0, int(stat.get("total_inactive_file", 0)) - int(stat.get("total_dirty", 0))
               - int(stat.get("total_writeback", 0)))


def _headroom(limits):
    with open("/proc/meminfo") as info:
        for line in info:
            if line.startswith("MemAvailable:"):
                free = int(line.split()[1]) * 1024
                break
        else:
            raise OSError("cannot measure available physical memory")
    for usage, limit in limits:
        used = int(usage.read_text())
        if limit - used < free:
            free = min(free, limit - max(0, used - _reclaimable(usage)))
    return max(0, free)


def _process_bytes(pid):
    """Proportional resident bytes count forked and mapped pages once across sharers."""
    try:
        with open(f"/proc/{pid}/smaps_rollup") as info:
            for line in info:
                if line.startswith("Pss:"):
                    return int(line.split()[1]) << 10
    except OSError:
        pass
    # A restricted kernel can expose RSS only. It can count shared pages twice.
    with open(f"/proc/{pid}/statm") as info:
        return int(info.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _tree_bytes():
    """Follow each thread's children, including forkservers, without scanning other jobs."""
    root = os.getpid()
    remaining = [root]
    seen = set()
    total = 0
    while remaining:
        pid = remaining.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            total += _process_bytes(pid)
            with os.scandir(f"/proc/{pid}/task") as threads:
                for thread in threads:
                    try:
                        with open(f"{thread.path}/children") as children:
                            remaining.extend(map(int, children.read().split()))
                    except FileNotFoundError:
                        continue  # The thread exited after enumeration.
        except (FileNotFoundError, ProcessLookupError):
            if pid == root:
                raise
    return total


def _stat_cpu_ticks(stat_path):
    """Return utime + stime clock ticks from a Linux /proc stat file."""
    raw = Path(stat_path).read_text()
    fields = raw.rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])


def _worker_cpu_ticks(exclude_tids=()):
    """Sum CPU ticks across active worker threads and child processes."""
    root = os.getpid()
    excluded = set(exclude_tids)
    remaining = [root]
    seen = set()
    total = 0
    while remaining:
        pid = remaining.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            if pid != root:
                total += _stat_cpu_ticks(f"/proc/{pid}/stat")
            with os.scandir(f"/proc/{pid}/task") as threads:
                for thread in threads:
                    if pid == root:
                        try:
                            tid = int(thread.name)
                        except ValueError:
                            continue
                        if tid not in excluded:
                            try:
                                total += _stat_cpu_ticks(f"{thread.path}/stat")
                            except (OSError, ValueError, IndexError):
                                pass
                    try:
                        with open(f"{thread.path}/children") as children:
                            remaining.extend(map(int, children.read().split()))
                    except FileNotFoundError:
                        continue
        except (FileNotFoundError, ProcessLookupError, OSError, ValueError, IndexError):
            continue
    return total


@dataclass(frozen=True)
class Usage:
    """Outstanding CPU slots, planned bytes, possible spikes and last measured headroom."""

    cpus: int
    reserved_bytes: int
    active_bytes: int
    headroom_bytes: int


class NodeBudget:
    """Share one grant between cooperating calls in threads of this Python process.

    memory_bytes includes resident_bytes, a joint reserve for caller-owned
    memory, conversions, shared buffers, retained results and runtime overhead.
    Uncommitted portions of this reserve count against measured headroom.
    Set pending_bytes to a tighter bound when part is already resident.
    available_bytes() can further cap the space left for active batches.
    For a whole-run grant, monitor_processes additionally charges the
    measured process tree against memory_bytes. Exclude already resident
    pages from pending_bytes. Leave monitoring off for transient-only limits.
    """

    def __init__(self, cpus, memory_bytes, *, resident_bytes, pending_bytes=None, available_bytes=None,
                 monitor_processes=False, scratch=None, stall_timeout_s=None):
        self.scratch = Path("/dev/shm") if scratch is None else Path(scratch).expanduser().resolve()
        self._auto_scratch = scratch is None
        if scratch is not None and (not self.scratch.is_dir() or not os.access(self.scratch, os.W_OK | os.X_OK)):
            raise ValueError(f"need a writable scratch directory: {self.scratch}")
        if stall_timeout_s is not None:
            if (isinstance(stall_timeout_s, bool) or not isinstance(stall_timeout_s, Real)
                    or not 0 < stall_timeout_s < math.inf):
                raise ValueError("stall_timeout_s must be positive and finite")
            stall_timeout_s = float(stall_timeout_s)
        self.cpus = resolve_cpus(cpus)
        self.memory_bytes = _positive("memory_bytes", memory_bytes)
        if isinstance(resident_bytes, bool) or not isinstance(resident_bytes, Integral) or resident_bytes < 0:
            raise ValueError("resident_bytes must be a nonnegative integer")
        self.resident_bytes = int(resident_bytes)
        if pending_bytes is None:
            pending_bytes = self.resident_bytes
        if (not isinstance(pending_bytes, Integral) or isinstance(pending_bytes, bool)
                or not 0 <= pending_bytes <= self.resident_bytes):
            raise ValueError("pending_bytes must lie between zero and resident_bytes")
        self._pending = int(pending_bytes)
        self._application = False
        self.capacity = self.memory_bytes - self.resident_bytes
        if self.capacity <= 0:
            raise MemoryError("no space after reserving resident memory")
        self._limits = tuple(_limits())
        self._probe = available_bytes
        self._monitor_processes = monitor_processes
        self.process_bytes = self.scratch_bytes = self.monitor_samples = 0
        self._transfers = {}
        self.monitor_cpu_seconds = self._next_sample = 0.
        self._headroom = 0
        self._resident_floor = self._resident_active = self._returned = 0
        self._empty = self._after_drain = 0
        self._change = Condition()
        self._order = count()
        self._calls = set()
        self._failed = False
        self._evictors = {}
        self._evictor_ids = count()
        self.evicted_bytes = 0
        self.eviction_calls = 0
        self._stall_timeout_s = stall_timeout_s
        self._last_progress = monotonic()
        self._progress_count = 0
        self._last_cpu_ticks = None
        self._waiting_tids = set()

    @classmethod
    def application(cls, cpus=None, memory_limit=None, *, scratch=None, stall_timeout_s=None):
        """One managed command, including its interpreter, JIT and HTSlib.

        Measured Linux headroom excludes resident pages. Only charge the
        part of the runtime reserve which has not yet been allocated.
        """
        # A second command in this interpreter can inherit a much
        # larger resident runtime. Admission cannot wait for its own
        # baseline to drain. Children remain dynamic pressure.
        reserve = max(384 << 20, _process_bytes(os.getpid()))
        budget = cls(cpus, resolve_memory(memory_limit), resident_bytes=reserve,
                     monitor_processes=True, scratch=scratch, stall_timeout_s=stall_timeout_s)
        budget._application = True
        return budget

    def snapshot(self):
        """Return totals for admitted work, including unconsumed results."""
        with self._change:
            return Usage(int(sum(c.cpus for c in self._calls)),
                         int(self.resident_bytes + sum(c.held for c in self._calls)),
                         int(sum(c.active for c in self._calls)), int(self._headroom))

    def register_evictor(self, callback):
        """Register an optional reloadable idle-cache eviction callback.

        The callback takes no arguments and returns reclaimed bytes (int >= 0).
        Returns a token that may be passed to unregister_evictor().
        """
        if not callable(callback):
            raise TypeError("evictor callback must be callable")
        with self._change:
            token = next(self._evictor_ids)
            self._evictors[token] = callback
            return token

    def unregister_evictor(self, token):
        """Remove a previously registered evictor callback (idempotent)."""
        with self._change:
            self._evictors.pop(token, None)

    def evict_caches(self):
        """Invoke registered reloadable cache evictors under memory pressure."""
        with self._change:
            if not self._evictors:
                return 0
            callbacks = tuple(self._evictors.values())
        freed = 0
        for callback in callbacks:
            amount = callback()
            if amount:
                freed += max(0, int(amount))
        with self._change:
            self.eviction_calls += 1
            if freed:
                self.evicted_bytes += freed
                self._next_sample = 0.
                self._touch_progress_locked()
                self._change.notify_all()
        return freed

    def _touch_progress_locked(self):
        self._last_progress = monotonic()
        self._progress_count += 1
        self._last_cpu_ticks = None

    def record_progress(self):
        """Record a worker progress heartbeat for stall monitoring."""
        with self._change:
            self._touch_progress_locked()
            return self._progress_count

    def progress_snapshot(self):
        """Return (progress_count, seconds_since_last_progress)."""
        with self._change:
            return self._progress_count, max(0., monotonic() - self._last_progress)

    @contextmanager
    def mapped_files(self, directory=None, *, reserve=0, maximum=None):
        """Grant a scratch directory and its byte ceiling before a transfer.

        Fixed transfers request their exact size. A chromosome team
        can use any amount from its largest job to its working limit.
        Outstanding claims include blocks not written yet. Check those
        first, so writes during the free-space sample are conservative.
        """
        with ExitStack() as stack:
            with self._change:
                # An explicit path is binding. With automatic scratch
                # keep the same mapped workers on a small /dev/shm by
                # considering the system temporary volume as well.
                if directory is not None:
                    directory = Path(directory)
                roots = [directory if directory is not None else self.scratch]
                if self._auto_scratch and directory is None:
                    roots.append(Path(gettempdir()))
                admitted = False
                for root in roots:
                    if not os.access(root, os.W_OK | os.X_OK):
                        continue
                    amount = reserve if maximum is None else maximum
                    if amount:
                        device = root.stat().st_dev
                        pending = sum(max(0, size - self._allocated(path))
                                      for path, size in self._transfers.items()
                                      if size and path.stat().st_dev == device)
                        amount = min(amount, shutil.disk_usage(root).free - pending)
                    if amount >= reserve:
                        admitted = True
                        break
                if admitted:
                    if directory is None:
                        directory = Path(stack.enter_context(TemporaryDirectory(dir=root)))
                    self._transfers[directory] = amount
                    self._next_sample = 0.
            try:
                yield (directory, amount) if admitted else None
            finally:
                if admitted:
                    with self._change:
                        del self._transfers[directory]
                        self._next_sample = 0.
                        if not self._transfers:
                            self.scratch_bytes = 0
                        self._change.notify_all()

    @staticmethod
    def _allocated(directory):
        total = 0
        with os.scandir(directory) as files:
            for file in files:
                try:
                    total += 512 * file.stat().st_blocks
                except FileNotFoundError:
                    pass  # The owner completed the transfer during the scan.
        return total

    def _return_memory(self, active, parked=0):
        """Retire overlap under the grant lock, including exceptional exits.

        A just-released buffer can stay in the allocator or a traceback.
        Its measured pages cannot cover another claim. A buffer that came
        and went between samples can also explain a later increase in PSS.
        """
        if self._monitor_processes:
            spent = min(active, self._resident_active)
            self._resident_active -= spent
            self._returned += active - spent + parked

    def _measure(self):
        free = _headroom(self._limits)
        unloaded = not any(c.held for c in self._calls)
        if self._monitor_processes:
            # Sample on admission, serialized by the grant. Avoid an expensive
            # page walk per batch. Reserve spikes immediately between samples.
            if monotonic() >= self._next_sample:
                start = thread_time()
                if self._application:
                    # JIT can grow the parent even with an index parked.
                    # Exclude every outstanding allocation, including any
                    # attributed to child processes, before crediting growth.
                    runtime = _process_bytes(os.getpid()) - sum(c.held for c in self._calls)
                    pending = max(0, self.resident_bytes - runtime)
                    self._pending = pending if unloaded else min(self._pending, pending)
                measured = _tree_bytes()
                increase = max(0, measured - self.process_bytes - self._returned)
                self._returned = 0
                self.process_bytes = measured
                # The tree and Linux headroom already include touched
                # workspace. Bound this overlap by the live claim and
                # the growth beyond the unreserved footprint. Leave all
                # parked data and scratch outside the credit. A new peak
                # in the runtime floor persists until the grant drains.
                held = sum(c.held for c in self._calls)
                parked = sum(c.parked for c in self._calls)
                background = max(self.resident_bytes - self._pending, self.process_bytes - held)
                self._resident_floor = background if unloaded else max(background, self._resident_floor)
                # Unchanged resident pages never regain expired credit.
                visible = max(0, measured - self._resident_floor - parked)
                self._resident_active = min(visible, self._resident_active + increase)
                self.scratch_bytes = sum(self._allocated(d) for d in self._transfers)
                cost = thread_time() - start
                self.monitor_cpu_seconds += cost
                self.monitor_samples += 1
                # Up to four checks/s, at most ~5% of one CPU on large trees.
                self._next_sample = monotonic() + max(.25, 19 * cost)
            # Admission subtracts every active reservation exactly once.
            # Credit only the part observed in this same memory sample.
            free = min(free, self.memory_bytes - self.process_bytes - self.scratch_bytes)
            free += self._resident_active
        free -= self._pending
        # Linux already counts our active and parked pages. An older
        # request might fit after those allocations drain. Use the last
        # unloaded measurement for priority only, never for admission.
        if unloaded:
            self._empty = free
        self._after_drain = max(free, self._empty)
        if self._probe is not None:
            ceiling = int(self._probe())
            free = min(free, ceiling)
            self._after_drain = min(self._after_drain, ceiling)
        starting = sum(c.starting for c in self._calls)
        self._headroom = max(0, free - starting)
        self._after_drain = max(0, self._after_drain - starting)
        return self._headroom


class _Slots:
    def pause(self, deadline):
        return max(0., min(.1, self.timeout/4, deadline-monotonic()))

    def drain(self, futures, error=None):
        """Keep the reader and its leases until running siblings have exited.

        A capacity replan needs every reply. On failure or early close,
        cancel unstarted work and keep the original exception.
        """
        pending = [f for f in futures if not f.done() and not (error is not None and f.cancel())]
        if pending and wait(pending, timeout=self.timeout if error is None else _SHUTDOWN_S).not_done:
            message = "worker still active, discard this process"
            if error is None:
                failure = TimeoutError(message)
                self.abandon(failure)
                raise failure
            error.add_note(message)
            self.abandon(error)


class _RemoteSlots(_Slots):
    """The worker requests phases. Only the owner admits CPUs and memory."""

    def __init__(self, pipe, maximum, timeout, room):
        self.pipe, self.maximum, self.timeout = pipe, maximum, timeout
        self.limit, self.held = room, 0

    def room_after_drain(self):
        self.pipe.send("room")
        return self.pipe.recv()

    def progress(self):
        self.pipe.send("progress")

    def abandon(self, error):
        self.pipe.send(error)

    @contextmanager
    def setup(self, width=1, *, workspace=0, extra_slot_bytes=0):
        self.pipe.send((width, workspace, extra_slot_bytes))
        slots = self.pipe.recv()
        try:
            yield slots
        finally:
            self.pipe.send(None)

    def expand(self, width, extra_slot_bytes):
        return self.setup(width, workspace=None, extra_slot_bytes=extra_slot_bytes)


def _work_in_process(pipe, parameters, fn, args):
    with pipe:
        pipe.send(os.getpid())
        return fn(_RemoteSlots(pipe, *parameters), *args)


def _delegate(pool, owner, client, fn, *args):
    """Lend a process this client's grant without replicating the ledger.

    Each request enters an ordinary setup or expansion on the owning
    thread. Leases span the whole calculation and ordered reduction.
    A failed process wakes the owner via its future. Unwinding closes
    nested leases before the enclosing workload retires.
    """
    from multiprocessing import Pipe

    def receive():
        until = monotonic() + client.timeout
        while not job.done():
            if parent.poll(client.pause(until)):
                return parent.recv()
            if monotonic() >= until:
                raise TimeoutError("worker made no progress")
        job.result()
        return None

    def serve():
        while (request := receive()) is not None:
            if request == "room":
                parent.send(client.room_after_drain())
            elif request == "progress":
                client.progress()
            elif isinstance(request, BaseException):
                # The failing child still owns work. Unwind the process
                # team with the same error as in the thread executor.
                raise request
            else:
                width, workspace, scratch = request
                lease = (client.expand(width, scratch) if workspace is None else
                         client.setup(width, workspace=workspace, extra_slot_bytes=scratch))
                with lease as slots:
                    parent.send(slots)
                    serve()

    parameters = client.maximum, client.timeout, client.limit - client.held
    parent, remote = Pipe()
    with parent, remote:
        with client.setup():
            job = pool.submit(_work_in_process, remote, parameters, fn, args)
            owner.worker_ready(receive())
        serve()
        return job.result()


def _format_packet(encode, item):
    return os.getpid(), encode(item)


@contextmanager
def _formatters(client, width, scratch, *, shared=None):
    """Borrow report workers only under the current chromosome's grant.

    A delegated fit returns its process before publishing. The shared
    pool therefore always has a runnable worker, even if every other
    process is still fitting. Never nest a second process team.
    """
    import multiprocessing as mp
    from functools import partial

    with ExitStack() as life:
        owner = client
        width = min(client.maximum, width)
        if shared is not None:
            pool, owner, lanes = shared
            width = min(width, lanes)
            if width >= 2 and client.reserve(scratch):
                life.callback(client.retired, scratch)
            else:
                width = 0
        elif width >= 2:
            runtime = 192 << 20
            with client.file_capacity() as free:
                width = min(width, max(0, free-10)//2)
                while width >= 2 and not client.reserve_pool(width, runtime, 0, shared=scratch):
                    width //= 2
            if width >= 2:
                life.callback(client.retire_pool, width*runtime + scratch)
                pool = life.enter_context(_workers(client, ProcessPoolExecutor(
                    width, mp_context=mp.get_context("forkserver"), initializer=os.sched_setaffinity,
                    initargs=(0, os.sched_getaffinity(0)))))
        client.clear_request()
        if width < 2:
            yield None
            return

        def distribute(encode, items):
            work = partial(_format_packet, encode)
            for pid, text in _ordered(pool, client, work, items, scratch, owner_bytes=scratch, window=width):
                owner.worker_ready(pid)
                yield text

        yield distribute


_active_tile = ContextVar("active_tile")


class _Replies:
    """Observe failures on completion and optionally deliver in input order.

    A submitted task that already owns a slot has a private clock. Only
    that task can move its deadline. An outer queue of chromosomes also
    includes work awaiting admission, supervised by the node's progress.
    """

    def __init__(self, client, *, timed=False, name="ordered"):
        self.client, self.timed, self.name = client, timed, name
        self.changed = Condition()
        self.live = OrderedDict()
        self.done = deque()
        self.ready = set()
        self.expired = self.pulse = self.stopped = False
        self.failure = None

    def submit(self, pool, work, *items, tiled=False, report=False):
        key = object()
        with self.changed:
            if self.timed:
                self._delay()
                self.live[key] = monotonic() + self.client.timeout

        def advance():
            with self.changed:
                if self.stopped:
                    raise CancelledError()
                now = monotonic()
                if now >= self.live[key]:
                    raise TimeoutError(f"{self.name} task made no progress")
                self.live[key] = now + self.client.timeout
                self.live.move_to_end(key)
                # Coalesce tile progress. Only the owner writes to a
                # delegated process's pipe or takes the node lock.
                self.pulse = True
                if report:
                    self.changed.notify()

        def complete(future):
            with self.changed:
                if self.timed and monotonic() >= self.live.pop(key):
                    self.expired = True
                if self.failure is None and not future.cancelled() and future.exception() is not None:
                    self.failure = future
                self.done.append(future)
                self.changed.notify()

        if tiled:
            future = pool.submit(_run_tile, advance, work, *items)
        elif report:
            future = pool.submit(work, *items, advance)
        else:
            future = pool.submit(work, *items)
        future.add_done_callback(complete)
        return future

    def _delay(self, *, ready=False):
        # A cached head, a stream of solver ticks or a new submission
        # cannot conceal a completed error or a silent active sibling.
        if self.failure is not None:
            self.failure.result()
        if self.timed:
            until = next(iter(self.live.values()), math.inf)
        else:
            until = self.client.node._last_progress + self.client.timeout
        delay = self.client.pause(until)
        if self.expired or (not delay and (self.timed or not self.done and not ready)):
            raise TimeoutError(f"{self.name} task made no progress")
        return delay

    def receive(self):
        while True:
            with self.changed:
                delay = self._delay()
                if self.done:
                    return self.done.popleft()
                if not self.pulse:
                    self.changed.wait(delay)
                    continue
                self.pulse = False
            self.client.progress()

    def result(self, head):
        while head not in self.ready:
            finished = self.receive()
            self.ready.add(finished)
        with self.changed:
            self._delay(ready=True)
            self.ready.remove(head)
        return head.result()

    def drain(self, pending, error):
        # Stop just this wave before waiting for cooperating siblings.
        # Closing an iterator must not cancel the enclosing chromosome.
        with self.changed:
            self.stopped = True
        self.client.drain(pending, error)


def _run_tile(advance, work, item):
    token = _active_tile.set(advance)
    try:
        return work(item)
    finally:
        _active_tile.reset(token)


def _within(work, items, *, scratch):
    """Subdivide within a reserved worker without re-entering its pool."""
    advance = _active_tile.get()
    for item in items:
        yield work(item)
        advance()


_within.workers = 1


def _ordered(pool, client, work, items, scratch, *, owner_bytes=None, window=None, tiled=False):
    """Charge a slot before advancing inputs and through ordered reduction.

    An existing owner lends its first slot to the team. While every slot
    is busy the caller can only wait. Completing any job frees its slot
    for reduction and preparing the next input, including rate contrasts.
    """
    owner = owner_bytes is not None
    scratch = int(scratch)
    room = owner_bytes if owner else client.limit - client.held
    if scratch > room:
        raise MemoryError(f"need {scratch} bytes for one task, have {room}")
    jobs, pending = iter(items), deque()
    width = client.maximum if window is None else min(window, client.maximum)
    deadline = monotonic() + client.timeout
    borrowed = 0
    exhausted = False
    replies = _Replies(client, timed=True)
    try:
        while not exhausted or pending:
            client.check()
            while not exhausted and len(pending) < width:
                borrow = not owner or bool(pending)
                count = 1
                if borrow:
                    # A single live headroom check can price several equal
                    # workspaces. Never rely on the hint for correctness.
                    offer = min(width-len(pending), max(1, length_hint(jobs)))
                    count = client.take(scratch, width=offer)
                    if not count:
                        break
                    borrowed += count
                for i in range(count):
                    task = next(jobs, None)
                    if task is None:
                        if borrow:
                            spare = count-i
                            client.release(spare*scratch, slots=spare)
                            borrowed -= spare
                        exhausted = True
                        break
                    future = replies.submit(pool, work, task, tiled=tiled)
                    pending.append(future)
                    del task, future
            if pending:
                client.clear_request()
                yield replies.result(pending[0])
                pending.popleft()
                if borrowed:
                    client.release(scratch)
                    borrowed -= 1
                else:
                    client.progress()
                deadline = monotonic() + client.timeout
            elif not exhausted:
                client.wait_for_slot(deadline)
    except BaseException as error:
        client.clear_request()
        replies.drain(pending, error)
        raise
    finally:
        for _ in range(borrowed):
            client.release(scratch)


@contextmanager
def _workers(client, pool):
    """Join an executor or a group of pinned executors before returning the grant."""
    pools = pool if isinstance(pool, list) else [pool]
    try:
        yield pool
        if len(pools) > 1:
            # Each one has already delivered its last packet. Serial joins
            # took 0.4 s at 76 readers. Charge the simultaneous exits.
            with client.setup(len(pools), retiring=True) as slots, ThreadPoolExecutor(slots) as team:
                list(team.map(ProcessPoolExecutor.shutdown, pools))
        else:
            pools[0].shutdown()
    except BaseException as error:
        # The standard context waits for every running task even after
        # timeout. Stop only our workers and share one shutdown deadline.
        workers = []
        for executor in pools:
            if isinstance(executor, ProcessPoolExecutor):
                if executor._processes is None:  # Already joined.
                    continue
                workers.extend(executor._processes.values())
                manager = executor._executor_manager_thread
                writer = executor._result_queue._writer
                executor.kill_workers()
                # A killed child can leave a partial frame. The parent's
                # unused writer would keep recv() alive at interpreter exit.
                writer.close()
                if manager is not None:
                    workers.append(manager)
            else:
                client.fail(error)
                workers.extend(executor._threads)
                executor.shutdown(wait=False, cancel_futures=True)
        deadline = monotonic() + _SHUTDOWN_S
        for worker in workers:
            worker.join(max(0., deadline - monotonic()))
        if any(worker.is_alive() for worker in workers):
            client.abandon()
            error.add_note("worker still active, discard this process")
        raise


# A nested calculation may borrow different slots under the same
# initialization lock. An unrelated thread sharing the node cannot
# prolong that lock's deadline.
_owner = ContextVar("haploom_owner", default=None)


@contextmanager
def _workload(budget, cpus, limit, timeout_s, *, cancelled=None, group=None, independent=False):
    if not isinstance(timeout_s, Real) or isinstance(timeout_s, bool) or not 0 < timeout_s < math.inf:
        raise ValueError("timeout_s must be positive and finite")
    if budget is None:
        budget = NodeBudget(cpus, limit, resident_bytes=0)
    if group is not None:
        # The group owner keeps its data and any process pool parked
        # until the children return. A peer can eventually free memory,
        # but waiting for this parent can never enlarge a child's grant.
        with budget._change:
            limit = min(limit, group.limit - group.parked)
    client = _Client(budget, min(budget.cpus, resolve_cpus(cpus)), min(limit, budget.capacity),
                     float(timeout_s), cancelled)
    parent = _owner.get()
    if parent is not None and parent.node is budget:
        client.pulse = parent.pulse
    with budget._change:
        client.group = group
        # A synchronous caller or delivery callback can be waiting for
        # the current job. Only independent numerical batches can offer
        # the next admission a share of the memory they will release.
        caller = group or parent
        client.origin = caller.origin if caller is not None and caller.node is budget else id(client)
        client.independent = independent
        budget._calls.add(client)
    token = _owner.set(client)
    try:
        yield client
    finally:
        _owner.reset(token)
        with budget._change:
            budget._return_memory(client.active, client.parked)
            budget._calls.remove(client)
            budget._change.notify_all()


class _Client(_Slots):
    """One producer. Its reservations include inactive simulation processes."""

    def __init__(self, node, maximum, limit, timeout, cancelled):
        self.node, self.maximum, self.limit, self.timeout = node, maximum, limit, timeout
        self.cancelled = cancelled
        self.pulse = None
        self.extending = False
        self.cpus = self.held = self.parked = self.active = self.starting = self.workspace = 0
        self.waiting = self.short = self.needs_space = False
        self.writers = None
        self.turn = math.inf
        self.demand = None

    def progress(self):
        self.node.record_progress()
        if self.pulse is not None:
            self.pulse()

    def fail(self, error):
        """Keep the first failure for all participants in just this invocation."""
        if self.cancelled is not None:
            with self.node._change:
                if not self.cancelled.done():
                    self.cancelled.set_exception(error)
                self.node._change.notify_all()

    def check(self):
        # A different chromosome can unwind first. It must report the
        # original exception, including its type and the failing path.
        if self.cancelled is not None and self.cancelled.done():
            self.cancelled.result()

    def pause(self, deadline):
        """Bound the time until we can observe cancellation or a new heartbeat."""
        self.check()
        return super().pause(deadline)

    def result(self, future, *, progress=None):
        deadline = monotonic() + self.timeout
        while not future.done():
            if progress is not None and progress():
                deadline = monotonic() + self.timeout
            delay = self.pause(deadline)
            if not delay:
                raise TimeoutError("worker made no progress")
            try:
                return future.result(timeout=delay)
            except TimeoutError:
                continue  # A timeout from the work itself is re-raised below.
        return future.result()

    def clear_request(self):
        """Stop competing for an extra slot after fixing a team's width."""
        with self.node._change:
            self.waiting = self.short = self.needs_space = False
            self.turn = math.inf
            self.demand = None
            self.node._change.notify_all()

    def _fits(self, headroom, capacity):
        if self.demand is None:
            return self.waiting
        spike, extra = self.demand
        return spike <= headroom and extra <= min(capacity, self.limit-self.held)

    def _before_turn(self, other, headroom, capacity):
        """Number of equal slots the requester can take before I go first."""
        if self is other:
            return math.inf
        # Allow the owner of a parked product to take a slot to drain it.
        if self.needs_space and other.parked and not other.cpus:
            return math.inf
        if not self._fits(headroom, capacity):
            return math.inf
        # Prefer the smaller team. Its earlier request wins at equal size.
        return max(0, self.cpus - other.cpus + int(self.turn >= other.turn))

    def _take_once(self, size=0, *, reuse=False, choose=None, local=None, retiring=False, optional=0, park=None,
                   width=1, peak=0):
        node = self.node
        with node._change:
            self.check()
            if node._failed:
                raise RuntimeError("worker shutdown failed, discard this process")
            used = node.snapshot()
            self.short = self.needs_space = False
            need = size if choose is None else choose.minimum
            # A retained product must leave room for its largest step.
            # Carry that requirement in its queue entry as well as its
            # admission test, even if a peer parks between two polls.
            floor = min(self.limit, park + peak) if peak else 0
            self.demand = (0 if retiring else max(1, need), 0 if reuse else max(need, floor))
            # Prefer the smaller waiting team. At equal widths, let a
            # waiting caller go first even when one CPU is shared.
            if self.turn == math.inf:
                self.turn = next(node._order)
            if park is None:
                width = min(width, self.maximum-self.cpus)
                if width <= 0 or used.cpus >= node.cpus:
                    self.waiting = True
                    return None, False
            # A parked process keeps its planned bytes. Charge only its
            # possible new spike on reuse. Preparation needs positive
            # headroom after the joint reserve for all pending conversions.
            headroom = node._measure()
            free = headroom - used.active_bytes
            spare = node.memory_bytes - used.reserved_bytes
            # Neither parked inputs nor a fit's workspace is returned
            # when sample batches drain. A feasible waiter still goes first.
            fixed = sum(c.workspace for c in node._calls)
            capacity = self.room_after_drain()
            after_drain = capacity - fixed
            # At most the outstanding work can return. Under new
            # pressure an idle measurement from before the first fit
            # must not keep a chain of blocked peers ahead of its owner.
            # The measurement has already credited resident active
            # pages. Only unsampled, transient memory can return more.
            transient = used.active_bytes - fixed
            uncredited = max(0, used.active_bytes - node._resident_active)
            live = min(node._after_drain, headroom + min(transient, uncredited)) - fixed
            turn = min(c._before_turn(self, live, after_drain) for c in node._calls)
            # Extending the result of an admitted job takes no new
            # CPU. Waiting for a peer here can strand the current slot.
            # Setup reservations still queue and all bytes still count.
            extending = self.cpus and park == size
            self.waiting = turn == 0 and not extending
            if self.waiting:
                return None, False
            room = free if reuse else min(free, self.limit - self.held, spare)
            if local is not None:
                room = min(room, local - self.active)
            if choose is None:
                # Joining finished workers returns their parked memory.
                # Their CPU turns must not depend on that memory being free.
                fits = room >= size and free > 0 and floor <= capacity
                job = True if fits or (retiring and size == 0) else None
            else:
                job = choose.take(room)
                if job is not None:
                    size = job[-1]
            self.short = job is None
            if self.short:
                # A peer can give back parked memory. Do not ask it to
                # retire workers for a limit private to this call.
                need = size if choose is None else choose.minimum
                spike = max(1, need)
                if (local is None or local >= need + self.active) and (reuse or need <= self.limit-self.held):
                    self.demand = spike, 0 if reuse else max(need, floor)
                    self.needs_space = floor > capacity or headroom < spike or (not reuse and spare < need)
                else:
                    self.demand = None
                return None, bool(node._evictors)
            # A reusable buffer can take only slack in this same grant.
            # It must never strand a fit waiting for its mandatory data.
            if optional:
                size += min(optional, max(0, (room - size)//2))
            self.turn = math.inf
            self.demand = None
            if park is None:
                # An expansion starts all identical workspaces together.
                # One fresh headroom sample under this lock covers the team.
                slots = 1
                if width > 1:
                    slots = min(width, turn, node.cpus-used.cpus)
                    if size:
                        slots = min(slots, room // size)
                    job = slots
                    size *= slots
                self.cpus += slots
                self.active += size
                if not reuse:
                    self.held += size
            else:
                # The work unit must still fit after parking. Its bytes
                # are an admission test only, charged when it starts.
                self.parked += park
                self.held += park
            node._touch_progress_locked()
            return job, False

    def take(self, size=0, *, reuse=False, choose=None, local=None, retiring=False, optional=0, park=None,
             width=1, peak=0):
        """Admit a batch, expand a uniform team, or park retained bytes."""
        job, try_evict = self._take_once(size, reuse=reuse, choose=choose, local=local,
                                         retiring=retiring, optional=optional, park=park, width=width, peak=peak)
        if job is None and try_evict and self.node.evict_caches() > 0:
            job, _ = self._take_once(size, reuse=reuse, choose=choose, local=local,
                                     retiring=retiring, optional=optional, park=park, width=width, peak=peak)
        return job

    def has_waiter(self):
        """Could a waiting client run if this team returned its helpers?"""
        with self.node._change:
            peers = [c for c in self.node._calls if c is not self]
            blocked = [c for c in peers if c.waiting or c.short]
            if not blocked:
                return False
            # Count parked interpreters and the actual working bytes of
            # all other tasks, even those owned by the waiting caller.
            capacity = self.node.capacity - self.parked - self.workspace - sum(c.held for c in peers)
            headroom = self.node._measure() - self.workspace - sum(c.active for c in peers)
            return any(c._fits(headroom, capacity) for c in blocked)

    def _extra(self, width, size, *, retiring=False):
        """Non-queuing probe. Leave a concurrent producer's turn intact."""
        if width <= 0:
            return 0
        saved = self.turn, self.demand, self.waiting, self.short, self.needs_space
        try:
            self.turn = math.inf  # The loan is younger than every queued request.
            job, _ = self._take_once(size, width=width, retiring=retiring)
            return int(job or 0)
        finally:
            self.turn, self.demand, self.waiting, self.short, self.needs_space = saved

    def borrow_idle(self, size, width=1):
        """Lend available slots without displacing a feasible waiter."""
        with self.node._change:
            return 0 if self.has_waiter() else self._extra(width, size)

    def release(self, size, *, keep=False, reused=False, slots=1):
        """Return slots and their combined bytes, optionally retaining a parked reservation."""
        with self.node._change:
            self.cpus -= slots
            self.active -= size
            self.node._return_memory(size)
            if not reused:
                if keep:
                    self.parked += size
                else:
                    self.held -= size
            self.node._touch_progress_locked()
            self.node._change.notify_all()
        if self.pulse is not None:
            self.pulse()

    def reserve(self, size, workspace=0, *, peak=0):
        """Leave space for the next work unit and any larger data-dependent peak.

        The peak bounds contention with other parked products. Actual
        assignments still have to pass live memory and CPU checks.
        """
        return self.take(size + workspace, park=size, peak=peak) is not None

    def extend_result(self, size):
        """Grow an admitted result after its borrowed workspace drains.

        Other running computations can release transient buffers. Never
        wait for an equally blocked publisher or for our own workspace.
        """
        deadline = monotonic() + self.timeout
        with self.node._change:
            self.extending = True
        try:
            while True:
                with self.node._change:
                    peers = any(c is not self and c.active and not c.extending for c in self.node._calls)
                    can_wait = peers and size <= self.limit-self.held
                    if not can_wait:
                        # A terminal refusal must use current residency,
                        # not a sample taken before the last lane drained.
                        self.node._next_sample = 0.
                if self.reserve(size):
                    return
                if not can_wait:
                    raise MemoryError(f"need {size} more bytes to retain the result")
                self.wait_for_slot(deadline)
        finally:
            with self.node._change:
                self.extending = False
                self.clear_request()

    @contextmanager
    def file_capacity(self, *, writers=None):
        """Size and open a group of handles atomically across cooperating callers."""
        with self.node._change:
            limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
            # Callers use integer division to count workers and writers.
            # Preserve writer registration when the OS has no lower cap.
            if limit == resource.RLIM_INFINITY:
                limit = sys.maxsize
            # A forkserver worker retains two parent handles after startup.
            # Outstanding launches need those even if all CPU slots are busy.
            pending = sum(c.starting // c.worker_bytes for c in self.node._calls if c.starting)
            # Keep room for the launch socket, temporary pipe ends, tracking,
            # HTS headers and the short-lived handles used to commit a file.
            free = max(0, limit - len(os.listdir("/proc/self/fd")) - 2 * pending - 16)
            if writers is not None:
                # A concurrent publisher can drain. A surrounding map
                # reservation alone cannot return any file descriptors.
                if not free and not any(c is not self and c.writers for c in self.node._calls):
                    raise OSError("insufficient open file capacity for observation writer")
                # The owning ExitStack clears the live mapping on close.
                # Seeing capacity or waiting on a peer owns no handles.
                self.writers = writers
            yield free

    @contextmanager
    def pool_capacity(self, maximum, worker_bytes, workspace, *, extra=0, minimum=0, descriptors):
        """Size and reserve a lazy team and leave room for productive work.

        A busy neighbour may temporarily hold most of the budget in
        parallel jobs. Do not size a whole stage on that one snapshot.
        Queue the affordable share of the next wave, under the normal
        turn rules. Neither fixed inputs nor core workspace will drain
        between batches. Never wait for them to fund optional workers.
        The caller owns the reservation until the interpreters exit.
        """
        node = self.node
        fixed, handles = descriptors
        cost = worker_bytes + extra
        start = workspace - extra
        deadline = monotonic() + self.timeout
        while maximum >= 2:
            with self.file_capacity() as free:
                cap = min(node.cpus, maximum, (free-fixed)//handles)
                if cap < 2:
                    break
                used = node.snapshot()
                unused = min(node.memory_bytes-used.reserved_bytes, node._measure()-used.active_bytes)
                remaining = deadline-monotonic()
                origins = set()
                returning = 0
                if remaining > 0. and not self.cpus:
                    for peer in node._calls:
                        if not peer.independent or peer.origin == self.origin or not peer.cpus:
                            continue
                        # Reused rows occupy a parked buffer. Their active
                        # spike can end without freeing any reserved bytes.
                        wave = min(peer.active, peer.held-peer.parked)-peer.workspace
                        if wave > 0:
                            returning += wave
                            origins.add(peer.origin)

                def slots(room):
                    free_bytes = min(self.limit-self.held, room)
                    return min(cap, (free_bytes-minimum)//worker_bytes, (free_bytes-start)//cost)

                live = slots(unused)
                possible = slots(unused+returning)
                if possible < 2:
                    break
                count = int(max(live, 2, possible//(1+len(origins))))
                if self.reserve_pool(count, worker_bytes, max(minimum, start+count*extra)):
                    yield count
                    return
                if not returning or (self.short and count <= live):
                    break
                # No CPU or lock is held during the wait. At the deadline
                # only the live offer is eligible. A missed opportunity to
                # use extra interpreters must not time out the calculation.
                node._change.wait(remaining)
        self.clear_request()
        yield 0

    def reserve_pool(self, count, worker_bytes, workspace, *, shared=0):
        """Keep interpreters charged until exit, including lazy startup.

        Reserve the team only if one work unit would still fit. Otherwise
        parked workers from competing calls can strand all the memory.
        """
        with self.node._change:
            if self.cpus and self.has_waiter():
                return False
            held = count * worker_bytes
            # An optional team must never call user eviction hooks while
            # holding the descriptor and admission lock. Size to live room.
            admitted, _ = self._take_once(held + shared + workspace, park=held + shared)
            if admitted is None:
                return False
            self.starting = held
            self.worker_bytes = worker_bytes
            self.started = set()
            return True

    def retire_pool(self, size):
        """Return the whole interpreter lease, including workers never launched."""
        with self.node._change:
            self.starting = 0
            self.retired(size)

    def worker_ready(self, pid):
        """After a worker replies, Linux headroom already counts its resident pages."""
        with self.node._change:
            if pid not in self.started:
                self.started.add(pid)
                self.starting -= self.worker_bytes

    def room_after_drain(self):
        """Capacity above all parked data once current worker buffers retire."""
        with self.node._change:
            return self.node.capacity - sum(c.parked for c in self.node._calls)

    @contextmanager
    def prepared(self, workspace, load):
        """Hold metadata only if at least one mandatory job can drain it.

        The first load reports the retained size and the largest next
        request. If competing parents already occupy that space, close
        this input before re-admitting it with the now known requirement.
        Only metadata is reloaded. A fit never starts before admission.
        """
        charge = workspace
        while True:
            held = 0
            try:
                with ExitStack() as lifetime:
                    with self.setup(workspace=charge, retain=charge):
                        value, fixed, needed = load(lifetime)
                    self.retired(charge-fixed)
                    held = fixed
                    if not fixed or fixed+needed <= charge or self.fits_after_drain(needed):
                        yield value
                        return
                    # The second acquisition prices at least one child,
                    # then releases its working bytes for ordinary loans.
                    charge = fixed+needed
                    del value
            finally:
                if held:
                    self.retired(held)

    def fits_after_drain(self, size):
        """Can a retained input make progress once active work finishes?"""
        with self.node._change:
            if size > self.room_after_drain():
                return False
            # A just-loaded input can also strand its peer under a live
            # physical limit, even when the configured grant is generous.
            self.node._next_sample = 0.
            if size <= self.node._measure():
                return True
            try_evict = bool(self.node._evictors)
        if try_evict and self.node.evict_caches() > 0:
            with self.node._change:
                if size > self.room_after_drain():
                    return False
                self.node._next_sample = 0.
                return size <= self.node._measure()
        return False

    def should_retire(self):
        """Another call needs static space currently held by this pool."""
        with self.node._change:
            return any(c is not self and c.needs_space and not c.cpus for c in self.node._calls)

    def retired(self, size):
        with self.node._change:
            self.held -= size
            self.parked -= size
            self.node._return_memory(0, size)
            for client in self.node._calls:
                if client.needs_space:
                    client.needs_space = False
                    client.waiting = True
            self.node._touch_progress_locked()
            self.node._change.notify_all()

    def wait_for_slot(self, deadline):
        # A queued chromosome has no work of its own yet. Peer progress
        # renews admission only, never a running task's private deadline.
        self.wait(max(deadline, self.node._last_progress + self.timeout))

    def wait(self, deadline):
        self.check()
        now = monotonic()
        remaining = deadline - now
        if remaining <= 0:
            raise TimeoutError("insufficient CPU or memory for the next batch")
        node = self.node
        stall = node._stall_timeout_s
        if stall is None:
            with node._change:
                node._change.wait(min(0.01, remaining))
            return
        tid = get_native_id()
        with node._change:
            node._waiting_tids.add(tid)
            need_baseline = node._last_cpu_ticks is None
            check_stall = (not need_baseline) and (now - node._last_progress >= stall)
            exclude = frozenset(node._waiting_tids) if (need_baseline or check_stall) else ()
        try:
            ticks = _worker_cpu_ticks(exclude) if (need_baseline or check_stall) else None
            with node._change:
                if need_baseline and node._last_cpu_ticks is None:
                    node._last_cpu_ticks = ticks
                elif check_stall and monotonic() - node._last_progress >= stall:
                    if ticks is not None and node._last_cpu_ticks is not None and ticks > node._last_cpu_ticks:
                        node._last_cpu_ticks = ticks
                        node._last_progress = monotonic()
                    else:
                        raise TimeoutError("worker progress stalled while waiting for CPU or memory")
                rem = deadline - monotonic()
                if rem <= 0:
                    raise TimeoutError("insufficient CPU or memory for the next batch")
                node._change.wait(min(0.01, rem))
        finally:
            with node._change:
                node._waiting_tids.discard(tid)

    @contextmanager
    def setup(self, width=1, *, workspace=0, retain=0, extra_slot_bytes=0, retiring=False, optional=0):
        """Charge the first slot and optional worker buffers, then park retained input."""
        deadline = monotonic() + self.timeout
        if workspace + self.held > self.limit:
            raise MemoryError(f"need {workspace} bytes for setup in addition to held reservations")
        before = self.held
        while not self.take(workspace, retiring=retiring, optional=optional):
            self.wait_for_slot(deadline)
        workspace = self.held - before
        with self.node._change:
            self.workspace += workspace
        saved = 0
        try:
            with self.expand(width, extra_slot_bytes, retiring=retiring) as slots:
                yield slots
            # Only a completed setup can leave a retained input behind.
            saved = retain
        finally:
            with self.node._change:
                self.workspace -= workspace
                self.release(workspace, keep=bool(saved))
                if saved:
                    self.retired(workspace - saved)

    @contextmanager
    def expand(self, width, extra_slot_bytes, *, retiring=False):
        """Borrow available slots for independent work under an existing lease."""
        with self.node._change:
            limit = width - 1
            if self.group is not None:
                # Callers awaiting their first reservation own no work.
                jobs = 1 + sum(c is not self and c.group is self.group and bool(c.parked or c.cpus)
                               for c in self.node._calls)
                limit = min(limit, (self.maximum+jobs-1)//jobs - self.cpus)
            extra = self._extra(limit, extra_slot_bytes, retiring=retiring)
        try:
            yield 1 + extra
        finally:
            if extra:
                self.release(extra * extra_slot_bytes, slots=extra)

    def abandon(self, error=None):
        with self.node._change:
            if error is not None and not isinstance(error, GeneratorExit):
                self.fail(error)
            self.node._failed = True
            self.node._change.notify_all()
