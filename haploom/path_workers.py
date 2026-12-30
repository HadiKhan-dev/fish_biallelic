"""Run disjoint chromosome joins on the same node grant.

A parent owns a mesh and at least one sample lane. All workers read the
same prepared arrays. The coordinator owns RAM, deadlines, lane grants
and publication. A single remaining join uses the existing sample pool.
"""

import mmap
import multiprocessing as mp
import os
import pickle
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import numpy as np

from . import kernels
from .resources import _workers


def _inputs(level):
    """Export one component, preserving every gap between its selected markers."""
    first, stop = level.blocks[0].start, level.blocks[-1].stop

    def trim(block):
        r = block.selected
        selected = SimpleNamespace(
            calls=r.calls, alt_probability=r.alt_probability, row_orientation=r.row_orientation,
            orientation_groups=r.orientation_groups, failure_probability=r.failure_probability,
            calibrated_alt_probability=r.calibrated_alt_probability,
            consensus_alt_probability=getattr(r, "consensus_alt_probability", None),
            witness=getattr(r, "witness", None))
        return replace(block, start=block.start-first, stop=block.stop-first,
                       indices=block.indices-first, initial=None, selected=selected)

    # Only novelty and signed revisions address the observation axis
    # in a sibling. They read these four calibrated channels. Paths and
    # return values already use component coordinates. The writer keeps
    # the original absolute indices and physical map.
    data = SimpleNamespace(**{key: getattr(level.data, key)[:, first:stop]
                              for key in ("log_ratio", "background", "heterozygote_skew", "persistence")})
    grid = replace(level.grid, map_work=map)
    _ = grid.log_floor
    return replace(level, data=data, grid=grid, blocks=tuple(map(trim, level.blocks)), work=map)


def _buffers(level):
    """Keep array buffers separate from the small plain Python description."""
    spans, views = [], []
    size = 0

    def place(view):
        nonlocal size
        offset = (size + 63) & -64
        size = offset + view.nbytes
        spans.append((offset, size))
        views.append(view)

    # Slicing across sample rows gives strided arrays. Ordinary pickle
    # would copy these into every worker's header. Reserve the actual
    # row bytes and write them straight into the same shared mapping.
    level = _inputs(level)
    columns = vars(level.data)
    layout = {key: (x.shape, x.dtype, x.flags.writeable) for key, x in columns.items()}
    header = pickle.dumps(replace(level, data=layout), protocol=5, buffer_callback=lambda b: place(b.raw()))
    for x in columns.values():
        place(x)
    return views, spans, header, size


def _start(path, length, counter, spare, cpus, timeout):
    global _level, _progress, _spare, _timeout
    if os.sched_getaffinity(0) != cpus:
        os.sched_setaffinity(0, cpus)
    kernels.seed_cache("assembly")
    with path.open("rb") as f:
        f.seek(length)
        header, offsets = pickle.load(f)
        view = memoryview(mmap.mmap(f.fileno(), length, access=mmap.ACCESS_COPY))
    # Private mappings preserve each array's original Numba mutability.
    # A worker and its one input level have the same lifetime.
    buffers = (view[i:j] for i, j in offsets)
    level = pickle.loads(header, buffers=buffers)
    data = {}
    for key, (shape, dtype, writable) in level.data.items():
        data[key] = np.ndarray(shape, dtype, buffer=next(buffers))
        data[key].flags.writeable = writable
    _level = replace(level, data=SimpleNamespace(**data))
    _progress = counter
    _spare = spare
    _timeout = timeout


def _merge(index, bounds, maximum):
    # The first lane always belongs to the running parent. Additional
    # slots are drawn only from the current controller reservation.
    slot = 2*index
    count = len(_progress)//3
    lanes = 1

    def record_size(cells):
        _progress[2*count+index] = cells

    def samples(fn, items):
        # Return a loan only after the preceding map completely drained.
        # A delayed worker can still use its old share, so acquire every
        # additional lane explicitly, without waiting on a sibling.
        nonlocal lanes
        target = _progress[slot]
        while lanes > target:
            _spare.release()
            lanes -= 1
        while lanes < target and _spare.acquire(False):
            lanes += 1
        pending = deque()
        tasks = iter(items)
        end = object()
        done = False
        while pending or not done:
            if lanes == 1:
                item = next(tasks, end)
                if item is end:
                    return
                yield fn(item)
            else:
                while not done and len(pending) < lanes:
                    item = next(tasks, end)
                    if item is end:
                        done = True
                    else:
                        pending.append(pool.submit(fn, item))
                if not pending:
                    return
                yield pending.popleft().result(timeout=_timeout)
            _progress[slot+1] += 1

    samples.workers = maximum
    samples.record_size = record_size
    try:
        with ThreadPoolExecutor(maximum) as pool:
            return os.getpid(), replace(_level, work=samples)(bounds)
    finally:
        for _ in range(lanes-1):
            _spare.release()


def _map(pool, client, tasks, counter, seats, lanes, spare):
    """Lend returned slots to surviving parents without an extra CPU authority."""
    answers = [None]*len(tasks)
    next_job = iter(enumerate(tasks))
    pending = {}
    seen, deadline = [0]*len(tasks), [0.]*len(tasks)

    owners = seats

    def refill():
        nonlocal owners
        for _ in range(seats-len(pending)):
            client.check()
            entry = next(next_job, None)
            if entry is None:
                break
            index, pair = entry
            counter[2*index] = 1
            deadline[index] = monotonic()+client.timeout
            pending[pool.submit(_merge, index, pair, client.maximum)] = index
        # A completed job releases its borrowed sample lanes itself.
        # Release its owner seat only if there is no successor.
        for _ in range(owners-len(pending)):
            spare.release()
        owners = len(pending)
        if not owners:
            return
        # Never delay a parent awaiting another nomination. Share
        # equally until all running proposals have reported their size.
        active = list(pending.values())
        work = [counter[2*len(tasks)+i] for i in active]
        if not all(work):
            work = [1]*owners
        extra, total = lanes-owners, sum(work)
        grant = [1+extra*w//total for w in work]
        order = sorted(range(owners), key=lambda j: -(extra*work[j] % total))
        for j in order[:lanes-sum(grant)]:
            grant[j] += 1
        for i, width in zip(active, grant):
            counter[2*i] = width

    refill()
    while pending:
        ready, _ = wait(pending, timeout=client.pause(min(deadline[i] for i in pending.values())),
                        return_when=FIRST_COMPLETED)
        client.check()
        now = monotonic()
        for f in ready:
            i = pending.pop(f)
            pid, answers[i] = f.result()
            client.worker_ready(pid)
        for i in pending.values():
            value = counter[2*i+1]
            if value != seen[i]:
                seen[i], deadline[i] = value, now+client.timeout
                client.node.record_progress()
            elif now > deadline[i]:
                raise TimeoutError(f"block {i} made no progress")
        refill()
    return answers


def parents(level, items, client, scratch, mesh):
    """Select a schedule before the first join. No fit is replayed on failure."""
    node = client.node
    # A forkserver startup must have useful work (as for local fitting).
    # Account for 65 workers peaking at 14.7 GiB on the large L1 replay,
    # plus Python descriptors and the shared buffers themselves.
    width = min(len(items), client.maximum, len(level.axis)*len(level.grid.pair)//6000)
    if width < 2 or not os.access(node.scratch, os.W_OK | os.X_OK):
        return None
    views, spans, header, size = _buffers(level)
    packed = size + len(header) + len(spans)*64 + (1 << 20)
    base = (256 << 20) + (16 << 10)*len(level.blocks) + len(header)
    with client.file_capacity() as free:
        # Reserve the pending forkserver descriptors before another
        # team can size itself against the same free handles.
        width = min(width, (free-12)//2, (client.limit-client.held-packed)//base)
        if width < 2 or not client.reserve_pool(width, base, scratch+mesh, shared=packed):
            client.clear_request()
            return None
    try:
        with client.expand(width, scratch+mesh) as seats:
            if seats < 2:
                return None
            with (client.expand(client.maximum-seats+1, scratch) as extra,
                  TemporaryDirectory(dir=node.scratch) as tmp,
                  node.mapped_files(Path(tmp), reserve=packed) as admitted):
                if not admitted:
                    return None
                path = Path(tmp)/"level"
                with path.open("xb") as f:
                    for (offset, _), view in zip(spans, views, strict=True):
                        client.check()
                        f.seek(offset)
                        if memoryview(view).c_contiguous:
                            f.write(view)
                        else:
                            for row in view:
                                f.write(row)
                    f.seek(size)
                    pickle.dump((header, spans), f, protocol=5)
                context = mp.get_context("forkserver")
                progress = context.RawArray("q", 3*len(items))
                spare = context.Semaphore(extra-1)
                args = path, size, progress, spare, os.sched_getaffinity(0), client.timeout
                pool = ProcessPoolExecutor(seats, mp_context=context, initializer=_start, initargs=args)
                with _workers(client, pool):
                    return _map(pool, client, items, progress, seats, seats+extra-1, spare)
    finally:
        client.starting = 0
        client.retired(width*base + packed)
