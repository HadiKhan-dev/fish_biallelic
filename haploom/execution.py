"""Shared, bounded execution of independent conditional ancestry calculations."""

from collections import OrderedDict, deque
from heapq import heappop, heappush
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic

from .ancestry import _inputs, _native, _solve, _workspace
from .kernels import prepare
from .resources import _positive, _workload


def _worker(jobs, replies, stop_work):
    while (job := jobs.get()) is not None:
        if stop_work.is_set():
            return
        key, inputs, first, stop = job
        try:
            # Transfer sole ownership to the caller. A local result held
            # across the next get() would escape workspace accounting.
            replies.put((key, _solve(inputs, first, stop)))
        except BaseException as error:
            stop_work.set()
            replies.put((key, error))
            return


def _ranges(first, end, batch):
    """Partition the full batches in one unpublished interval."""
    for start in range(first, end, batch):
        yield start, start + batch


class _Batches:
    """A cursor per unfinished range and one heap entry per blocked byte size."""

    def __init__(self, ready):
        self.ready = ready
        self.blocked = {}
        self.sizes = []

    def __bool__(self):
        return bool(self.ready or self.sizes)

    @property
    def minimum(self):
        """Lower bound until every cursor has had its first size check."""
        return 0 if self.ready else self.sizes[0]

    def take(self, room):
        if self.sizes and self.sizes[0] <= room:
            need = self.sizes[0]
            bucket = self.blocked[need]
            name, inputs, ranges, first, stop = bucket.popleft()
            if not bucket:
                del self.blocked[need]
                heappop(self.sizes)
        else:
            # Check each new batch at most once before setting it aside.
            # A single small chromosome may be the only one that fits.
            while self.ready:
                name, inputs, ranges, first, stop = self.ready.popleft()
                need = _workspace(inputs, stop - first)
                if need <= room:
                    break
                if need not in self.blocked:
                    heappush(self.sizes, need)
                    self.blocked[need] = deque()
                self.blocked[need].append((name, inputs, ranges, first, stop))
            else:
                return None
        following = next(ranges, None)
        if following is not None:
            self.ready.append((name, inputs, ranges, *following))
        return name, inputs, first, stop, need


def _dispatch(ready, emit, client, available, jobs, replies, workers, stop_work, group_bytes, claims):
    cpus, timeout = client.maximum, client.timeout
    emitted = 0
    pending = OrderedDict()
    deferred = deque()
    blocked = None
    while ready or pending or deferred:
        while deferred and deferred[0][0] <= monotonic():
            ready.ready.append(deferred.popleft()[1])
        expired = pending and monotonic() >= next(iter(pending.values()))[0]
        if ready and len(pending) < cpus and not expired and not stop_work.is_set():
            job = None
            local = None if available is None else int(available())
            while ready and len(pending) < cpus and not stop_work.is_set():
                job = client.take(choose=ready, local=local)
                if job is None:
                    break
                name, inputs, first, stop, need = job
                if claims is not None:
                    # Admission comes first. Never pin a sample while
                    # waiting for RAM, or do I/O under the budget lock.
                    retry = claims.take(name, first, stop)
                    if retry is not None:
                        client.release(need)
                        fragments, busy = retry
                        for left, right in fragments:
                            ready.ready.append((name, inputs, iter(()), left, right))
                        if busy is None:
                            blocked = None  # Verified a peer's publication.
                        else:
                            deferred.append((monotonic() + 0.05, (name, inputs, iter(()), *busy)))
                        continue
                blocked = None
                if cpus == 1:
                    emit({(name, first): _solve(inputs, first, stop)})
                    client.release(need)
                    emitted += stop - first
                    break
                if len(workers) == len(pending):
                    worker = Thread(target=_worker, args=(jobs, replies, stop_work), daemon=True)
                    worker.start()
                    workers.append(worker)
                key = name, first
                pending[key] = monotonic() + timeout, need
                jobs.put((key, inputs, first, stop))
            # A rejected claim is not a completed inline job. Even when
            # scanning the conflicts took longer than the retry interval,
            # pass through the no-progress deadline before retrying them.
            if cpus == 1 and job is not None and ready:
                continue

        if not pending:
            if not ready and not deferred:
                break
            if blocked is None:
                blocked = monotonic() + timeout
            if deferred and monotonic() >= blocked:
                raise TimeoutError("still waiting for cooperative ancestry batches")
            client.wait(blocked)
            continue

        # Watch the oldest outstanding submission even if siblings keep
        # finishing. Recheck capacity while there are unused CPUs.
        oldest = next(iter(pending))
        left = pending[oldest][0] - monotonic()
        wait = min(left, 0.01) if (ready or deferred) and len(pending) < cpus else left
        try:
            key, answer = replies.get(timeout=max(0.0, wait))
        except Empty:
            if monotonic() >= pending[oldest][0]:
                raise TimeoutError(f"no reply for ancestry batch {oldest}") from None
            continue
        # Deliver replies that are already waiting together. A disk writer
        # can then share syncs without holding back ready work or reserving
        # any additional results. Release all charges after consumption.
        group = {}
        remaining = group_bytes
        try:
            while True:
                if isinstance(answer, BaseException):
                    raise answer
                group[key] = answer
                emitted += len(answer.log_likelihood)
                remaining -= pending[key][1]
                if remaining <= 0 or replies.empty():
                    break
                key, answer = replies.get_nowait()
            emit(group)
            completed = tuple(group)
        finally:
            # Break any exception traceback cycle before retry.
            del answer
            group.clear()
        for key in completed:
            client.release(pending.pop(key)[1])
    return emitted


def paint_chromosomes(chromosomes, *, emit, cpus, batch_size, workspace_bytes, available_bytes=None,
                      timeout_s, budget=None):
    """Deliver whole-chromosome ancestry in consecutive sample batches.

    Supply a mapping from chromosome names to paint keyword mappings
    without threads. Keep inputs unchanged. The caller receives
    emit(name, first, ancestry) in completion order, with zero-based first
    and at most batch_size samples. Return the total emitted sample count.

    Use cpus within affinity. One CPU runs inline. workspace_bytes covers
    active result and scratch arrays. available_bytes() returns current
    spare bytes after other uses and a safety margin. Budget input
    conversion, library state and caller-retained products separately.
    Pass the same NodeBudget to coordinate with simultaneous workloads.
    The per-call limits can only narrow that shared grant.

    Invalid data or grants raise ValueError, oversized work MemoryError.
    Worker or callback failures propagate. timeout_s bounds waiting for
    memory, replies and shutdown, excluding synchronous caller code.
    A timed-out native thread cannot be interrupted. See docs/haploom.md.
    """
    def deliver(group):
        for (name, first), result in group.items():
            emit(name, first, result)

    return _run(chromosomes, deliver, cpus, batch_size, workspace_bytes, available_bytes, timeout_s, budget)


def _run(chromosomes, emit, cpus, batch_size, workspace_bytes, available_bytes, timeout_s, budget,
         missing=None, claims=None):
    """Schedule whole inputs or the remaining sample intervals supplied by a writer."""
    batch = _positive("batch_size", batch_size)
    limit = _positive("workspace_bytes", workspace_bytes)
    with _workload(budget, cpus, limit, timeout_s) as client:
        ready = _prepare(chromosomes, batch, client, missing)
        group_bytes = 0 if missing is None else client.limit // client.maximum
        return _deliver(ready, emit, client, available_bytes, group_bytes, claims)


def _prepare(chromosomes, batch, client, missing):
    prepared = {}
    with client.setup():
        for name, options in chromosomes.items():
            try:
                prepared[name] = _inputs(**options)
            except (OverflowError, TypeError) as exc:
                raise ValueError(f"invalid paint arguments for {name}") from exc
    gaps = None
    if missing is not None:
        # Only the independent file checks can use more than one CPU here.
        with client.setup(len(prepared)) as slots:
            gaps = missing(prepared, slots)
    ready = deque()
    for name, inputs in prepared.items():
        work = [(0, len(inputs[1]))] if gaps is None else gaps[name]
        for first, end in work:
            if _workspace(inputs, min(batch, end - first)) > client.limit:
                raise MemoryError(f"ancestry batch for {name} exceeds workspace_bytes")
            # Expose a short tail separately so it can proceed even when
            # every full batch on the same chromosome is memory-blocked.
            last = end - (end - first) % batch
            if first < last:
                ranges = _ranges(first, last, batch)
                ready.append((name, inputs, ranges, *next(ranges)))
            if last < end:
                ready.append((name, inputs, iter(()), last, end))
    if any(_native(item[1]) for item in ready):
        prepare("painting", client.node, cpus=client.maximum, timeout_s=client.timeout)
    return ready


def _deliver(ready, emit, client, available, group_bytes, claims):
    jobs, replies = SimpleQueue(), SimpleQueue()
    workers, stop_work = [], Event()
    try:
        return _dispatch(_Batches(ready), emit, client, available, jobs, replies, workers, stop_work,
                         group_bytes, claims)
    finally:
        stop_work.set()
        for _ in workers:
            jobs.put(None)
        deadline = monotonic() + client.timeout
        for worker in workers:
            worker.join(max(0.0, deadline - monotonic()))
        if any(worker.is_alive() for worker in workers):
            client.abandon()
            raise TimeoutError("ancestry worker still active, discard this process")
        # A second error can point from a queued traceback back to this
        # queue. The workers have stopped, so it is safe to drain it.
        while not replies.empty():
            replies.get_nowait()
