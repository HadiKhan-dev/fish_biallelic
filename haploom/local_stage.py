"""Bind trained QC, family estimates and local panels under one node budget."""

import multiprocessing as mp
import os
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cached_property, partial
from operator import call
from queue import Empty, SimpleQueue
from time import monotonic, sleep

import numpy as np

from . import local, local_store, quality_stage, records, runs
from .kernels import prepare, seed_cache
from .local_blocks import partition, project
from .local_copy import _BATCH, copy_workspace
from .observation_law import estimate_outliers
from .quality import resident
from .quality_store import read_assessment
from .resources import NodeBudget, _ordered, _workers, _workload

_SCIENCE = ("local", "local_blocks", "local_copy", "local_sweep", "local_search", "local_release",
            "local_stage", "observation_law", "ancestry")
_MODULES = _SCIENCE + ("local_store",)
_REPORT = ("local_store", "quality_report")


# The 96-sample uneven replay needed 63.8 s in nested threads, 33.7 s
# when batching directly and 15.4 s using a warm process team. Startup
# cost 1.7 s, 16 CPU s and ~130 MiB per worker. Budget the interpreter
# and cached libraries, leaving the active block's workspace separate.
_INTERPRETER = 192 << 20


def _start_worker(directory, affinity):
    if os.sched_getaffinity(0) != affinity:
        os.sched_setaffinity(0, affinity)
    seed_cache(local.kernel_tasks(), directory=directory)


def _perform(fn, args):
    # A request for a wider reservation is a completed worker reply.
    # Real errors propagate through the executor with their traceback.
    try:
        return os.getpid(), fn(*args)
    except local.LargerPanel as need:
        return os.getpid(), need


def _submit(pool, team, fn, *args):
    # The projecting thread already owns one CPU and the transferred
    # arrays. Lend that CPU to the child until it returns the small fit.
    pid, fit = pool.submit(_perform, fn, args).result(timeout=team.timeout)
    team.worker_ready(pid)
    if isinstance(fit, local.LargerPanel):
        raise fit
    return fit


# Wide blocks spend >95% of wall time inside nogil Numba loops and expose
# multiple _BATCH sample slices. Keep them in-process so _samples can
# dynamically borrow idle CPUs rather than stranding a heavy straggler on
# one core inside a child process.
_INPROC_CELLS = 32768


def _dispatch(pool, team, fn, data, *args):
    # Compare useful sample lanes with existing CPU claims, including
    # our own. Sharing the parent helps a sparse tail (two 400 × 32
    # blocks on eight slots took 1.31 s vs 6.41 s in two children) and
    # avoids stranding wide blocks on one core. Narrow blocks still use
    # separate interpreters at high occupancy.
    busy = team.node.snapshot().cpus
    batches = (len(data.depth) + _BATCH - 1) // _BATCH
    if (batches >= 2 and data.depth.size >= _INPROC_CELLS) or min(batches, team.node.cpus - busy + 1) >= busy:
        return fn(data, *args)
    packet = replace(data, block=replace(data.block, map_work=map))
    return _submit(pool, team, fn, packet, *args)


@contextmanager
def _operators(budget, timeout_s, directory, cells, workspace, *, dispatch=_dispatch, max_jobs=None):
    """Only move work across processes when there is time and RAM to repay it.

    The pilot measured one interpreter startup per ~6,000 active cells.
    Shorter tasks keep the native sample slices in the calling process.
    Both schedules invoke the very same three numerical operations.
    """
    width = min(budget.cpus, cells // 6000, (budget.capacity - workspace) // _INTERPRETER)
    if max_jobs is not None:
        width = min(width, max_jobs)
    with _workload(budget, budget.cpus, budget.capacity, timeout_s) as team:
        with team.file_capacity() as free:
            # Three executor pipes and the first tracker and forkserver.
            # Keep one stream and reader free during lazy child startup.
            width = min(width, max(0, free - 8 - 2)//2)
            admitted = width >= 2 and team.reserve_pool(width, _INTERPRETER, workspace)
        if admitted:
            try:
                with _workers(team, ProcessPoolExecutor(
                        width, mp_context=mp.get_context("forkserver"), initializer=_start_worker,
                        initargs=(directory, os.sched_getaffinity(0)))) as pool:
                    yield partial(dispatch, pool, team)
            finally:
                team.starting = 0
                team.retired(width * _INTERPRETER)
            return
    # A rejected reservation can still own a turn in the admission queue.
    # Leave the optional workload before borrowing the caller's own CPU.
    yield call


def _largest_first(items, size):
    """Stable order by projected sites or decoded bytes.

    Group equal sizes once. Sorting d distinct nonnegative integers
    costs O(d log d), absorbed by their sum of at least d(d-1)/2.
    """
    groups = {}
    for item in items:
        groups.setdefault(size(item), []).append(item)
    for cost in sorted(groups, reverse=True):
        yield from groups[cost]


def _drain(client, futures):
    """Keep shared inputs and reservations until submitted workers return."""
    if wait(futures, timeout=client.timeout).not_done:
        client.abandon()
        raise TimeoutError("worker still active, discard this process")


_block = ContextVar("active_block", default=None)


def _advance(client):
    """A completed sample wave renews its own block's deadline only."""
    active = _block.get()
    if active is not None:
        deadlines, i = active
        deadlines[i] = monotonic() + client.timeout
        client.node.record_progress()


def _ordered_blocks(pool, client, space, work, items, *, width):
    """Lend the owner's slot to a worker and refill on any completion.

    The owner's peak-width grant guarantees prefix progress. Other
    workers borrow only their own projected width until they finish.
    The chromosome already holds space for retained outputs.
    """
    n = len(items)
    large = deque(_largest_first(range(n), lambda i: width(items[i])))
    original = iter(range(n))
    pending, borrowed = {}, {}
    done = SimpleQueue()
    first = 0
    owner = True

    deadlines = {}

    def run(i):
        with _block.set((deadlines, i)):
            return work(items[i])

    def earliest():
        # Only live jobs own timers. Finished jobs may still wait behind
        # an earlier reply for ordered publication.
        now = monotonic()
        until = now + client.timeout
        for i, due in deadlines.items():
            if due <= now:
                if i in pending and not pending[i].done():
                    raise TimeoutError(f"block {i} made no progress")
            else:
                until = min(until, due)
        return until

    def submit(i):
        deadlines[i] = monotonic() + client.timeout
        pending[i] = pool.submit(run, i)
        pending[i].add_done_callback(lambda task: done.put((i, task)))

    try:
        # Lend the owner's slot to the first missing block. As long as
        # work remains, also admit wide blocks when a peer frees capacity.
        for _ in range(n):
            if owner and first + len(pending) < n:
                submit(next(i for i in original if i >= first and i not in pending))
            while first + len(pending) < n and len(borrowed)+1 < client.maximum and done.empty():
                while large[0] < first or large[0] in pending:
                    large.popleft()
                i = large[0]
                charge, _ = space(width(items[i]))
                if client.take(charge):
                    borrowed[i] = charge
                    submit(i)
                else:
                    client.wait(earliest())
            client.clear_request()
            while True:
                try:
                    i, finished = done.get(timeout=max(0., earliest() - monotonic()))
                    break
                except Empty:
                    # A running block can have completed a sample wave
                    # during this wait. Check each deadline again.
                    continue
            del deadlines[i]
            # Errors must surface even when an earlier block still runs.
            finished.result()
            owner = i not in borrowed
            if not owner:
                client.release(borrowed.pop(i))
            while first in pending and pending[first].done():
                yield pending.pop(first).result()
                first += 1
    except BaseException as need:
        client.clear_request()
        _drain(client, pending.values())
        for charge in borrowed.values():
            client.release(charge)
        if not isinstance(need, local.LargerPanel):
            raise
        requested = need.args[0]
        for child in pending.values():
            try:
                child.result()
            except local.LargerPanel as more:
                requested = max(requested, more.args[0])
        raise local.LargerPanel(requested) from None


def _batch(fn, starts):
    for start in starts:
        fn(start)


def _samples(client, pool, scratch, fn, starts):
    """Use the calling block's slot first. Sample tasks write disjoint slices.

    Borrow extra slots for this pass only. A static round-robin split keeps
    the order of the later reduction and avoids scheduling every short
    Markov chain separately. Several blocks can share the same worker pool.
    """
    with client.expand(len(starts), scratch) as count:
        children = []
        try:
            for i in range(1, count):
                children.append(pool.submit(_batch, fn, starts[i::count]))
            _batch(fn, starts[::count])
            for child in children:
                child.result(timeout=client.timeout)
        except BaseException:
            _drain(client, children)
            raise
    if len(starts):
        _advance(client)
    return ()


def _projection(fit, reader, gaps, start, stop, sample_jobs, rows):
    at, delta = project(gaps, fit.discovery, start, stop)
    tile = fit.gather(reader, at, ordered=True)
    observed = tile.observed & (fit.clean[:, None] > 0.)
    block = local.LocalBlock(tile.founder, tile.background, observed, delta, sample_jobs, rows,
                             tile.heterozygote_skew)
    depth = tile.ad.sum(axis=2, dtype=np.int64)
    return at, local._projected(block, depth, fit.positions_bp[tile.original], tile.coding < 0, fit.sharing)


@dataclass(frozen=True)
class _Plan:
    base: int
    index: int
    spans: tuple
    widths: tuple
    midpoints: tuple

    @property
    def peak(self):
        return max(self.widths, default=0)

    @cached_property
    def sites(self):
        return sum(self.widths)


def _evidence(row, working):
    _, _, key, folder = row
    fit = read_assessment(folder / "assessment", key)
    gaps = fit.intervals_morgans
    if working is not None:
        gaps = working.project(fit.contig, fit.positions_bp[fit.kept]).intervals_morgans
    return fit, gaps


@contextmanager
def _plans(client, state, paths, working=None):
    """Count projected markers, not raw record spans, for the next grants."""
    n = len(state["samples"])
    with client.setup():
        sizes = {c: records.index_plan(path[0]) for c, path in paths.items()}
        cost = {c: size + resident(n, m, state["bounds"][c]) + 100*m
                for c, (size, _, m) in sizes.items()}

    def layout(c):
        fit, gaps = _evidence(paths[c], working)
        spans = partition(gaps, fit.discovery, fit.information)
        bp = fit.positions_bp[fit.kept] if working is None else None
        widths, mids = local._layout(spans, fit.discovery, bp)
        return _Plan(cost[c], sizes[c][0], spans, widths, mids)

    scratch = max(cost.values())
    reserve = sum(1024+128*m for _, _, m in sizes.values())
    with client.setup(workspace=scratch+reserve, retain=reserve), _workers(
            client, ThreadPoolExecutor(client.maximum)) as team:
        layouts = _ordered(team, client, layout, paths, scratch, owner_bytes=scratch)
        plans = dict(zip(paths, layouts, strict=True))
    retained = min(reserve, sum(1024+256*len(p.spans) for p in plans.values()))
    client.retired(reserve - retained)
    try:
        yield plans
    finally:
        client.retired(retained)


def _read(row, plan, handles, working=None):
    fit, gaps = _evidence(row, working)
    reader = handles.enter_context(records.observation_reader(*row[:2], index_bytes=plan.index))
    return fit, reader, gaps, plan.spans


# A 30-row optimum needed 31 rows while testing a neighbouring count.
# Start at the next power of two. Reserving the theoretical 2N upfront
# would make even small true dictionaries infeasible for large N.
_INITIAL_ROWS = 32


def _sized(fit, *args):
    """Enlarge the reservation before computing a new count.

    The search reports the first panel that would exceed reserved space.
    Only such a request restarts admission. Preserve the committed prefix,
    never truncate inference, and let genuine memory failures propagate.
    """
    room = _INITIAL_ROWS
    while True:
        try:
            return fit(*args, rows=room)
        except local.LargerPanel as need:
            room = max(2*room, need.args[0])


def _space(samples, width, rows=_INITIAL_ROWS):
    k = min(2*samples, rows)
    scratch = copy_workspace(width, k)
    # Allow two detailed sweeps alongside the training archive. The held
    # sweep adds four log likelihoods per row, marker and sample batch.
    # The reservation width also covers intermediate search candidates.
    # Signed contrasts, observed-edge indexing, folds and orientation
    # add 160 bytes per cell. Ordered emissions and packing add 128.
    # A growing dictionary keeps six values and one site index per
    # observed cell plus one end offset per sample. Pair flow and the
    # active differences fit within the 192-byte squared-row allowance.
    cells = samples*(1080 + 160 + 128 + 56 + 96*k) + 192*k*k + local.ARCHIVE_BYTES*rows**2
    # Transfer only the weights and lag axis. Two transport copies of at
    # most 256 doubles per row (25 bp then quarter octaves to int64 bp).
    curve = 2*8*256*(samples+1)
    work = (4 << 20) + 2*scratch + width*cells + curve + 8*samples
    return work, scratch


def _team_space(cpus, n, width, rows):
    # Eight useful sample slots needed 1.18 s on the dense control.
    # Two idle interpreters left just one slot for 5.39 s.
    # Offer processes only the space left after productive sample work.
    work, scratch = _space(n, width, rows)
    slots = min(cpus, (n+_BATCH-1)//_BATCH)
    return work + max(0, slots-1)*scratch


@contextmanager
def _jobs(client, shared, samples, width, rows=_INITIAL_ROWS, *, block_pool=None, sample_pool=None):
    space = partial(_space, samples, rows=rows)
    workspace, scratch = space(width)
    # Keep sample_pool strictly disjoint from block_pool (outer -> block -> sample DAG)
    # so block tasks running in block_pool can never self-deadlock on nested _samples waits.
    sample_ctx = (
        nullcontext(sample_pool)
        if sample_pool is not None
        else _workers(client, ThreadPoolExecutor(max(1, client.maximum), thread_name_prefix="local-sample"))
    )
    block_ctx = (
        nullcontext(block_pool)
        if block_pool is not None
        else _workers(client, ThreadPoolExecutor(max(1, client.maximum), thread_name_prefix="local-block"))
    )
    with client.setup(workspace=shared + workspace), sample_ctx as extra, block_ctx as pool:
        yield partial(_ordered_blocks, pool, client, space, width=lambda _: width), partial(
            _samples, client, extra, scratch)


def strict_pilot(client, state, paths, directory, checkpoint, key):
    """Choose blocks under configured distances before opening AD readers."""
    paths = {c: paths[c] for c in state["included"]}
    with _plans(client, state, paths) as plans:
        selected = local._pilot_selection({c: p.midpoints for c, p in plans.items()})
        work = [(c, i) for c, indices in selected.items() for i in indices]
        estimate, prior = _sized(_pilot, client, paths, plans, work, directory,
                                 checkpoint, key, len(state["samples"]))
    return estimate, selected, prior


def _pilot(client, paths, plans, work, directory, checkpoint, key, n, *, rows):
    used = list(dict.fromkeys(c for c, _ in work))
    width = max((plans[c].widths[i] for c, i in work), default=0)
    # 31 points per sample-block plus space for the mixture scan.
    scores = 640*n*len(work) + (4 << 20)
    scratch = _space(n, width, rows)[0]
    sample_batches = (n + _BATCH - 1) // _BATCH
    cells = n * sum(plans[c].widths[i] for c, i in work
                    if sample_batches < 2 or n * plans[c].widths[i] < _INPROC_CELLS)
    # Consecutive blocks from one chromosome share an index. Limit each
    # window to the live CPU, memory and descriptor capacity. Selecting a
    # pilot on fragmented references must not open a file per contig.
    batches, active, peak = [], {}, 0
    size = scores + scratch
    for c in used:
        charge = plans[c].base
        if active and (len(active) >= client.maximum or size+charge > client.limit-client.held):
            batches.append(active)
            active, size = {}, scores + scratch
        active[c] = plans[c]
        size += charge
        peak = max(peak, size)
    if active:
        batches.append(active)

    def pilot_one(job):
        c, i = job
        fit, reader, gaps, spans = sources[c]
        _, data = _projection(fit, reader, gaps, *spans[i], samples, rows)
        return execute(local._strict_fit, data)

    shared = max(scores, peak - scratch)
    needed = shared + _team_space(client.maximum, n, width, rows)
    with _operators(client.node, client.timeout, directory, cells, needed) as execute, _jobs(
            client, shared, n, width, rows=rows) as (blocks, samples), local_store.pilot_progress(
            checkpoint, key, work) as stream:
        prior = pos = len(stream.scores)
        for batch in batches:
            while pos < len(work) and work[pos][0] in batch:
                with ExitStack() as handles:
                    sources = {}
                    start = pos
                    with client.file_capacity() as free:
                        if free < 1:
                            raise OSError("insufficient open file capacity for discovery")
                        while pos < len(work):
                            c = work[pos][0]
                            if c not in sources:
                                if c not in batch or len(sources) >= free:
                                    break
                                sources[c] = _read(paths[c], batch[c], handles)
                            pos += 1
                    for part in blocks(pilot_one, work[start:pos], width=lambda job: plans[job[0]].widths[job[1]]):
                        stream.append(part)
                    sources.clear()
        estimate = estimate_outliers(p for p in stream.scores if p is not None)
        return estimate, prior


def _path(home, state, name):
    return home / "discovery" / runs._product(home, state, name)[0].stem


def _key(state, name, family):
    revision = state["code"].get("discovery", state.get("pending_discovery"))
    return runs._key([family, name, revision])


def _render(folder, key, result, counts):
    folder.mkdir(parents=True, exist_ok=True)
    return quality_stage._tables(folder, key, lambda tmp: local_store.write_tables(tmp, result, counts=counts),
                                 modules=_REPORT)


def _retained(shared, n, m, rows, blocks=1):
    # Each of the two passes retains a depth flag and unexplained count
    # per sample and at most 2N+1 double scores per block. These depend
    # on exposure, never on the number of named founder rows.
    records = 2*blocks*(2*n + 8*(2*n+1))
    archive = m*(2048 + 2*local.ARCHIVE_BYTES*rows**2)
    return shared + (4 << 20) + records + archive


def _footprint(plan, samples, rows, decoded):
    retained = _retained(plan.base, samples, plan.sites, rows, len(plan.spans))
    return max(retained, plan.base + decoded)


def _calculate(client, name, path, working, outlier, product, key, publish, plan, execute, n, *, rows,
               block_pool=None, sample_pool=None):
    prior = local_store.progress_info(product, key)
    shared = _footprint(plan, n, rows, _decoded_space(prior))
    with _jobs(client, shared, n, plan.peak, rows, block_pool=block_pool,
               sample_pool=sample_pool) as (blocks, samples), ExitStack() as handles:
        fit, reader, gaps, spans = _read(path, plan, handles, working)

        def load(i):
            return _projection(fit, reader, gaps, *spans[i], samples, rows)

        with local_store.panel_progress(product, key, spans) as progress:
            prior = len(progress.initial), len(progress.selected)
            ordered = partial(blocks, width=plan.widths.__getitem__)
            result = local._contig(spans, load, outlier, None, ordered, progress, execute)
            progress.finish(result)
        return publish(result, prior)


def _workspace(path, key):
    info = local_store.progress_info(path, key)
    if not info.bytes:
        raise ValueError("local discovery product is missing")
    return _decoded_space(info)


def _decoded_space(info):
    return (4 << 20) + 2*info.arrays + (64 << 10)*info.blocks


@contextmanager
def _saved(client, path, key):
    with client.setup():
        space = _workspace(path, key)
    with client.setup(workspace=space):
        with client.expand(client.maximum, 2 << 20) as slots:
            result = local_store.read_panels(path, key, threads=slots)
        yield result


def _publish(home, state, names, target, *, budget, timeout_s, note=None, lanes=None):
    """Reopen the shared working rate once, then issue per-chromosome jobs."""
    from .family_stage import _inputs
    from .family_stage import _saved as saved_family

    with saved_family(home, budget, timeout_s, state=state) as (fit, family):
        rate = fit.rate
    del fit
    settings, _, paths, _ = _inputs(home, state, None)
    stage = "discovery"
    reading = note is None
    if not reading:
        state["code"].setdefault(stage, runs._code(_MODULES))

    n = len(state["samples"])

    def product(c):
        return _path(home, state, c) / "panels"

    def one(c, execute, rows, block_pool, sample_pool, *, wait_started=None):
        key = _key(state, c, family)
        path = product(c)
        folder = target / path.parent.name
        if folder.is_symlink():
            raise ValueError("unexpected local report link")
        lock = folder if reading else path.parent
        lock.mkdir(parents=True, exist_ok=True)
        with runs._exclusive(lock):
            lock_wait = 0.0 if wait_started is None else monotonic() - wait_started
            with _workload(budget, budget.cpus, budget.capacity, timeout_s) as client:
                start = monotonic()
                reuse = reading or local_store.progress_info(path, key).complete

                def publish(panels, prior=None):
                    if prior is None:
                        prior = len(panels.blocks), len(panels.blocks)
                    counts = local_store.ambiguity_counts(panels)
                    rendered = _render(folder, key, panels, counts)
                    if note is not None:
                        note.event(stage, contig=c, state="reused" if reuse else "complete",
                                   lock_wait_seconds=lock_wait, wall_seconds=monotonic()-start,
                                   identity=key, rendered=rendered, blocks=len(panels.blocks),
                                   initial_reused=prior[0], selected_reused=prior[1])
                    return dict(blocks=len(panels.blocks), mass=panels.mass,
                                exposure=panels.exposure, reused=reuse,
                                initial_reused=prior[0], selected_reused=prior[1],
                                rendered=rendered, output=str(folder)), counts

                if reuse:
                    with _saved(client, path, key) as result:
                        return publish(result)
                return _calculate(client, c, paths[c], working, family[1], path, key,
                                  publish, plans[c], execute, n, rows=rows,
                                  block_pool=block_pool, sample_pool=sample_pool)

    results, plans, decoded = {}, {}, {}

    def batch(*, rows):
        # Size optional interpreters around this round's actual peak. An
        # expansion releases the whole team before re-admission, and only
        # unfinished chromosomes need another turn.
        remaining = [c for c in names if c not in results]
        order = list(_largest_first((c for c in remaining if c in plans), lambda c: plans[c].sites))
        order.extend(_largest_first((c for c in remaining if c not in plans), decoded.__getitem__))
        sample_batches = (n + _BATCH - 1) // _BATCH
        cells = peak = 0
        for c in order:
            space = decoded[c]
            if c in plans:
                plan = plans[c]
                cells += n * sum(w for w in plan.widths if sample_batches < 2 or n * w < _INPROC_CELLS)
                space = _footprint(plan, n, rows, space) + _team_space(budget.cpus, n, plan.peak, rows)
            peak = max(peak, space)
        larger = 0
        with _operators(budget, timeout_s, directory, cells, peak) as execute, _workload(
                budget, 1, budget.capacity, timeout_s) as client, ExitStack() as tasks:
            # Per chromosome: reader, checkpoint, lock and seven report files.
            with client.file_capacity() as free:
                width = max(1, min(len(order), lanes or budget.cpus, max(1, free//10)))
            # Strict 3-level DAG: contig pool -> block pool -> sample pool (O(C + P) threads, 0 deadlocks).
            sample_pool = tasks.enter_context(_workers(
                client, ThreadPoolExecutor(max(1, budget.cpus), thread_name_prefix="local-sample")))
            block_pool = tasks.enter_context(_workers(
                client, ThreadPoolExecutor(max(1, budget.cpus), thread_name_prefix="local-block")))
            pool = tasks.enter_context(_workers(
                client, ThreadPoolExecutor(width, thread_name_prefix="local-contig")))
            todo = deque(order)
            deferred = deque()
            first_blocked = {}
            inflight = {}
            wait_deadline = monotonic() + timeout_s
            made_progress = False
            while todo or deferred or inflight:
                while not larger and todo and len(inflight) < width:
                    c = todo.popleft()
                    fut = pool.submit(one, c, execute, rows, block_pool, sample_pool,
                                      wait_started=first_blocked.get(c))
                    inflight[fut] = c
                if not inflight:
                    if larger or not deferred:
                        break
                    now = monotonic()
                    if now >= wait_deadline:
                        stuck = deferred[0]
                        lock_dir = (target / product(stuck).parent.name) if reading else product(stuck).parent
                        raise TimeoutError(f"another writer still owns {lock_dir}")
                    if not made_progress:
                        sleep(min(0.05, wait_deadline - now))
                    made_progress = False
                    todo.extend(deferred)
                    deferred.clear()
                    continue
                poll_timeout = 0.05 if (not larger and deferred and len(inflight) < width) else None
                done, _ = wait(inflight, timeout=poll_timeout, return_when=FIRST_COMPLETED)
                if not done:
                    if not larger and deferred and len(inflight) < width:
                        todo.extend(deferred)
                        deferred.clear()
                    continue
                for fut in done:
                    c = inflight.pop(fut)
                    try:
                        results[c] = fut.result()
                        made_progress = True
                        wait_deadline = monotonic() + timeout_s
                    except BlockingIOError:
                        first_blocked.setdefault(c, monotonic())
                        deferred.append(c)
                    except local.LargerPanel as need:
                        larger = max(larger, need.args[0])
        if larger:
            raise local.LargerPanel(larger)

    directory = None
    with ExitStack() as stack:
        if not reading:
            runs._record_code(home, stage, state["code"][stage], timeout_s, writers=stack)
        owner = stack.enter_context(_workload(budget, budget.cpus, budget.capacity, timeout_s))
        with owner.setup():
            for c in names:
                info = local_store.progress_info(product(c))
                decoded[c] = _decoded_space(info)
                if not reading and not info.complete:
                    plans[c] = paths[c]
        if plans:
            tasks = (*local.kernel_tasks(), "read-emissions")
            if runs._map_settings(settings)[0]:
                tasks += ("map",)
            directory = prepare(tasks, budget, timeout_s=timeout_s)["directory"]
            # Parse the shared knot file once, including the common
            # adoption decision. Only interval projection is local.
            with owner.setup():
                retained, loading = runs._map_bytes(settings)
            with owner.setup(workspace=loading, retain=retained):
                working = rate.working_map(runs._map(settings))
            plans = stack.enter_context(_plans(owner, state, plans, working))
        _sized(batch)
        blocks = sum(summary["blocks"] for summary, _ in results.values())
        with owner.setup(workspace=96*blocks + 8192*len(names)):
            ambiguity = local_store.ambiguity_summary(results[c][1] for c in names)
    return {c: results[c][0] for c in names}, ambiguity


@contextmanager
def panels(directory, contig, *, budget=None, timeout_s=600):
    """Reopen one checked local dictionary with its ordered candidate sets."""
    from .family_stage import _saved as saved_family

    home = runs._location(directory)
    state = runs._state(home)
    runs._named([contig], state["contigs"], "contigs")
    runs._validate_code(state, state["reuse"], "discovery")
    node = budget or NodeBudget.application(1)
    with saved_family(home, node, timeout_s, state=state) as (fit, family):
        key = _key(state, contig, family)
    del fit
    with _workload(node, node.cpus, node.capacity, timeout_s) as client:
        with _saved(client, _path(home, state, contig) / "panels", key) as result:
            yield result
