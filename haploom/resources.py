"""Node-local CPU and memory admission shared by cooperating callers on Linux."""

import math
import os
import re
import resource
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from itertools import count
from numbers import Integral, Real
from pathlib import Path
from threading import Condition, get_native_id
from time import monotonic, thread_time


class LargerDraw(MemoryError):
    """The realized chromosome needs a higher reservation before retry."""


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
        self._transfers = set()
        self.monitor_cpu_seconds = self._next_sample = 0.
        self._headroom = 0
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
        reserve = 384 << 20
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
    def mapped_files(self, directory):
        """Register an owned flat working directory until all mappings finish.

        Include allocated blocks in a monitored process grant, even when
        a worker has unmapped the last view. Resident mappings can overlap
        sampled PSS. This deliberately bounds the extra charge from above.
        """
        with self._change:
            self._transfers.add(directory)
            self._next_sample = 0.
        try:
            yield
        finally:
            with self._change:
                self._transfers.remove(directory)
                self._next_sample = 0.
                if not self._transfers:
                    self.scratch_bytes = 0
                self._change.notify_all()

    def _allocated(self):
        total = 0
        for directory in self._transfers:
            with os.scandir(directory) as files:
                for file in files:
                    try:
                        total += 512 * file.stat().st_blocks
                    except FileNotFoundError:
                        pass  # The owner completed the transfer during the scan.
        return total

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
                self.process_bytes = _tree_bytes()
                self.scratch_bytes = self._allocated()
                cost = thread_time() - start
                self.monitor_cpu_seconds += cost
                self.monitor_samples += 1
                # Up to four checks/s, at most ~5% of one CPU on large trees.
                self._next_sample = monotonic() + max(.25, 19 * cost)
            free = min(free, self.memory_bytes - self.process_bytes - self.scratch_bytes)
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
        self._headroom = max(0, free - sum(c.starting for c in self._calls))
        return self._headroom


def _ordered(pool, client, work, items, scratch, *, owner_bytes=None):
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
    deadline = monotonic() + client.timeout
    exhausted = False
    while not exhausted or pending:
        while not exhausted and len(pending) < client.maximum:
            borrow = not owner or bool(pending)
            if borrow and not client.take(scratch):
                break
            task = next(jobs, None)
            if task is None:
                if borrow:
                    client.release(scratch)
                exhausted = True
                break
            pending.append((pool.submit(work, task), monotonic() + client.timeout))
            del task
        if pending:
            client.clear_request()
            future, until = pending.popleft()
            yield future.result(timeout=max(0., until-monotonic()))
            del future
            if pending or not owner:
                client.release(scratch)
            else:
                # An unassisted owner keeps its lease. Count completed
                # work even without the progress recorded by a release.
                client.node.record_progress()
            deadline = monotonic() + client.timeout
        elif not exhausted:
            client.wait(deadline)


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
    except BaseException:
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
                workers.extend(executor._threads)
                executor.shutdown(wait=False, cancel_futures=True)
        deadline = monotonic() + min(2., client.timeout)
        for worker in workers:
            worker.join(max(0., deadline - monotonic()))
        if any(worker.is_alive() for worker in workers):
            client.abandon()
            raise TimeoutError("worker still active, discard this process") from None
        raise


@contextmanager
def _workload(budget, cpus, limit, timeout_s):
    if not isinstance(timeout_s, Real) or isinstance(timeout_s, bool) or not 0 < timeout_s < math.inf:
        raise ValueError("timeout_s must be positive and finite")
    if budget is None:
        budget = NodeBudget(cpus, limit, resident_bytes=0)
    client = _Client(budget, min(budget.cpus, resolve_cpus(cpus)), min(limit, budget.capacity), float(timeout_s))
    with budget._change:
        budget._calls.add(client)
    try:
        yield client
    finally:
        with budget._change:
            budget._calls.remove(client)
            budget._change.notify_all()


class _Client:
    """One producer. Its reservations include inactive simulation processes."""

    def __init__(self, node, maximum, limit, timeout):
        self.node, self.maximum, self.limit, self.timeout = node, maximum, limit, timeout
        self.cpus = self.held = self.parked = self.active = self.starting = 0
        self.waiting = self.short = self.needs_space = self.publishing = False
        self.turn = math.inf
        self.demand = None

    def clear_request(self):
        """Stop competing for an extra slot after fixing a team's width."""
        with self.node._change:
            self.waiting = self.short = self.needs_space = False
            self.turn = math.inf
            self.demand = None
            self.node._change.notify_all()

    def _precedes(self, other, headroom, capacity):
        if (self.cpus, self.turn) >= (other.cpus, other.turn):
            return False
        # A parked chromosome may hold exactly the space I need. Allow
        # its owner a slot to drain it before prioritizing my request.
        if self.needs_space and other.parked and not other.cpus:
            return False
        if self.waiting:
            return True
        # A stopped caller may need multiple outstanding batches to
        # drain. Do not reserve for work ruled out by external pressure.
        if self.cpus or self.demand is None:
            return False
        spike, extra = self.demand
        return spike <= headroom and extra <= capacity

    def _take_once(self, size=0, *, reuse=False, choose=None, local=None, retiring=False, optional=0):
        node = self.node
        with node._change:
            if node._failed:
                raise RuntimeError("worker shutdown failed, discard this process")
            used = node.snapshot()
            self.short = self.needs_space = False
            self.demand = None
            # Prefer the smaller waiting team. At equal widths, let a
            # waiting caller go first even when one CPU is shared.
            if self.turn == math.inf:
                self.turn = next(node._order)
            if used.cpus >= node.cpus:
                self.waiting = True
                return None, False
            # A parked process keeps its planned bytes. Charge only its
            # possible new spike on reuse. Preparation needs positive
            # headroom after the joint reserve for all pending conversions.
            headroom = node._measure()
            free = headroom - used.active_bytes
            spare = node.memory_bytes - used.reserved_bytes
            # Waiting for all ordinary batches to drain cannot release
            # a parked chromosome, even while a reader reuses its scratch.
            after_drain = self.room_after_drain()
            self.waiting = any(c._precedes(self, node._after_drain, after_drain) for c in node._calls)
            if self.waiting:
                return None, False
            room = free if reuse else min(free, self.limit - self.held, spare)
            if local is not None:
                room = min(room, local - self.active)
            if choose is None:
                # Joining finished workers returns their parked memory.
                # Their CPU turns must not depend on that memory being free.
                job = True if (room >= size and free > 0) or (retiring and size == 0) else None
            else:
                job = choose.take(room)
                if job is not None:
                    size = job[-1]
            self.short = job is None
            if self.short:
                # A peer can give back parked memory. Do not ask it to
                # retire workers for a limit private to this call.
                need = size if choose is None else choose.minimum
                spike = max(1, need)  # Setup needs positive room even with zero extra planned bytes.
                if (local is None or local >= need) and spike <= node._after_drain:
                    self.demand = spike, 0 if reuse else need
                    self.needs_space = headroom < spike or (not reuse and spare < need)
                return None, bool(node._evictors)
            # A reusable buffer can take only slack in this same grant.
            # It must never strand a fit waiting for its mandatory data.
            if optional:
                size += min(optional, max(0, (room - size)//2))
            self.turn = math.inf
            self.cpus += 1
            self.active += size
            if not reuse:
                self.held += size
            node._touch_progress_locked()
            return job, False

    def take(self, size=0, *, reuse=False, choose=None, local=None, retiring=False, optional=0):
        """Admit one batch without blocking a producer that must collect replies."""
        job, try_evict = self._take_once(size, reuse=reuse, choose=choose, local=local,
                                         retiring=retiring, optional=optional)
        if job is None and try_evict and self.node.evict_caches() > 0:
            job, _ = self._take_once(size, reuse=reuse, choose=choose, local=local,
                                     retiring=retiring, optional=optional)
        return job

    def release(self, size, *, keep=False, reused=False):
        """End a spike. Keep a new reservation parked or return a reused slot unchanged."""
        with self.node._change:
            self.cpus -= 1
            self.active -= size
            if not reused:
                if keep:
                    self.parked += size
                else:
                    self.held -= size
            self.node._touch_progress_locked()
            self.node._change.notify_all()

    def reserve(self, size, workspace=0, *, peak=0):
        """Leave space for the next work unit and any larger data-dependent peak.

        The peak bounds contention with other parked products. Actual
        assignments still have to pass live memory and CPU checks.
        """
        with self.node._change:
            if peak and self.room_after_drain() < min(self.limit, size + peak):
                return False
            if not self.take(size + workspace):
                return False
            # Workspace is an admission check only. Retiring it as real
            # parked memory would incorrectly give peers a waiting turn.
            self.active -= workspace
            self.held -= workspace
            self.release(size, keep=True)
            return True

    @contextmanager
    def file_capacity(self, *, writer=False):
        """Size and open a group of handles atomically across cooperating callers."""
        with self.node._change:
            limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
            if limit == resource.RLIM_INFINITY:
                yield math.inf
                return
            # A forkserver worker retains two parent handles after startup.
            # Outstanding launches need those even if all CPU slots are busy.
            pending = sum(c.starting // c.worker_bytes for c in self.node._calls if c.starting)
            # Keep room for the launch socket, temporary pipe ends, tracking,
            # HTS headers and the short-lived handles used to commit a file.
            free = max(0, limit - len(os.listdir("/proc/self/fd")) - 2 * pending - 16)
            if writer:
                # A concurrent publisher can drain. A surrounding map
                # reservation alone cannot return any file descriptors.
                if not free and not any(c is not self and c.publishing for c in self.node._calls):
                    raise OSError("insufficient open file capacity for observation writer")
                self.publishing = True
            yield free

    def reserve_pool(self, count, worker_bytes, workspace):
        """Keep interpreters charged until exit, including lazy startup.

        Reserve the team only if one work unit would still fit. Otherwise
        parked workers from competing calls can strand all the memory.
        """
        with self.node._change:
            held = count * worker_bytes
            if not self.reserve(held, workspace):
                return False
            self.starting = held
            self.worker_bytes = worker_bytes
            self.started = set()
            return True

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
            for client in self.node._calls:
                if client.needs_space:
                    client.needs_space = False
                    client.waiting = True
            self.node._touch_progress_locked()
            self.node._change.notify_all()

    def wait(self, deadline):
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
            self.wait(deadline)
        workspace = self.held - before
        try:
            with self.expand(width, extra_slot_bytes, retiring=retiring) as slots:
                yield slots
        finally:
            self.release(workspace, keep=bool(retain))
            if retain:
                self.retired(workspace - retain)

    @contextmanager
    def expand(self, width, extra_slot_bytes, *, retiring=False):
        """Borrow available slots for independent work under an existing lease."""
        slots = 1
        try:
            while slots < min(width, self.maximum) and self.take(extra_slot_bytes, retiring=retiring):
                slots += 1
            self.clear_request()
            yield slots
        finally:
            for _ in range(slots - 1):
                self.release(extra_slot_bytes)

    def abandon(self):
        with self.node._change:
            self.node._failed = True
            self.node._change.notify_all()
