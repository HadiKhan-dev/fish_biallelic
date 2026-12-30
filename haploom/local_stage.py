"""Bind trained QC, family estimates and local panels under one node budget."""

import multiprocessing as mp
import os
from bisect import bisect_right
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cached_property, partial
from operator import call, index
from queue import Empty, SimpleQueue
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np

from . import local, local_store, quality_stage, records, runs
from .evidence import _TileReads
from .kernels import prepare, seed_cache
from .local_blocks import partition, project
from .local_copy import _BATCH, copy_workspace
from .quality import resident
from .quality_store import read_assessment
from .read_overlap import cell_depth
from .resources import NodeBudget, _ordered, _workers, _workload
from .scenario import discovery_morgans, discovery_target

_SCIENCE = ("local", "local_blocks", "local_copy", "local_sweep", "local_search", "local_release",
            "local_stage", "observation_law", "ancestry", "read_overlap")
_MODULES = _SCIENCE + ("local_store",)
_REPORT = ("local_store", "quality_report")


# The 96-sample uneven replay needed 63.8 s in nested threads, 33.7 s
# when batching directly and 15.4 s using a warm process team. Startup
# cost 1.7 s, 16 CPU s and ~130 MiB per worker. Budget the interpreter
# and cached libraries, leaving the active block's workspace separate.
_INTERPRETER = 192 << 20


# A 30-row optimum needed 31 rows while testing a neighbouring count.
# Start at the next power of two. Reserving the theoretical 2N upfront
# would make even small true dictionaries infeasible for large N.
_INITIAL_ROWS = 32


def _start_worker(directory, affinity, progress, helpers):
    global _progress, _helpers
    _progress, _helpers = progress, helpers
    if os.sched_getaffinity(0) != affinity:
        os.sched_setaffinity(0, affinity)
    seed_cache((*local.kernel_tasks(), "read-emissions"), directory=directory)


def _perform(fn, args):
    # A request for a wider reservation is a completed worker reply.
    # Real errors propagate through the executor with their traceback.
    try:
        return os.getpid(), fn(*args)
    except local.LargerPanel as need:
        return os.getpid(), need


def _worker_block(data, slot, batches, operation, args):
    # A lazy pool, local to one reply. The calling process already
    # owns one slot. Every thread uses a single nogil numerical batch.
    with ThreadPoolExecutor(max(1, batches-1)) as pool:
        work = partial(_samples, None, pool, 0, slot=slot)
        return operation(replace(data, map_work=work), *args)


def _submit(pool, team, fn, *args, slot=None, batches=1, scratch=0):
    # The projecting thread already owns one CPU and the transferred
    # arrays. Lend that CPU to the child until it returns the small fit.
    if slot is not None:
        seen = team.progress[slot]
        team.helpers[slot] = 0

    def advanced():
        nonlocal seen
        now = team.progress[slot]
        if now == seen:
            return False
        seen = now
        # One new lane per heartbeat, only while this block is doing
        # sample work. The parent owns each loan through the reply. A
        # child reading an earlier count simply uses fewer helpers.
        if team.helpers[slot] < batches-1 and team.borrow_idle(scratch):
            team.helpers[slot] += 1
        _advance(team)
        return True

    future = pool.submit(_perform, fn, args)
    try:
        pid, fit = team.result(future, progress=advanced if slot is not None else None)
    finally:
        # A timed-out child may still own the counter until pool shutdown.
        if slot is not None and future.done():
            for _ in range(team.helpers[slot]):
                team.release(scratch)
            team.slots.append(slot)
    team.worker_ready(pid)
    if isinstance(fit, local.LargerPanel):
        raise fit
    return fit


def _dispatch(pool, team, fn, data, *args):
    # An admitted worker can borrow sample lanes during the calculation.
    # Early CPU counts do not tell us how many other blocks will need
    # an interpreter, especially when their input tiles are still loading.
    shape = data.reads.ad.shape[:2] if isinstance(data, _BlockReads) else data.observed.shape
    try:
        slot = team.slots.pop()
    except IndexError:
        return fn(data, *args)  # Do not queue a live CPU behind a busy child.
    packet = replace(data, map_work=map)  # Do not serialize the parent thread pool.
    if isinstance(data, _BlockReads):
        packet = replace(packet, reads=data.reads.compact())
    batches = min(team.maximum, (shape[0]+_BATCH-1)//_BATCH)
    scratch = _space(*shape, rows=team.rows)[1]
    return _submit(pool, team, _worker_block, packet, slot, batches, fn, args,
                   slot=slot, batches=batches, scratch=scratch)


def _processes(cpus, samples, widths):
    """Compare interpreter startup with the work sharing one interpreter."""
    jobs = len(widths)
    batches = jobs * ((samples + _BATCH - 1) // _BATCH)
    # Cost of scheduling sample batches grows with the number of
    # contenders for the interpreter. The 512 batch × contender
    # threshold balances 4–32 core trials overall. Short queues on
    # 4–8 cores can still lose time to interpreter startup.
    # At 64 samples two 96-site jobs took 1.25 s directly vs 3.34 s
    # pooled. At 2,500 samples six 64-site jobs took 86.6 vs 17.2 s.
    if batches * min(batches, cpus) < 512:
        return 0
    cells = samples * sum(map(int, widths))
    return min(jobs, cpus, cells // 6000)


@contextmanager
def _operators(budget, timeout_s, directory, samples, widths, workspace, *, rows=_INITIAL_ROWS, cancelled=None):
    """Only move work across processes when there is time and RAM to repay it.

    The pilot measured one interpreter startup per ~6,000 active cells.
    Shorter tasks keep the native sample slices in the calling process.
    Both schedules invoke the very same three numerical operations.
    """
    width = _processes(budget.cpus, samples, widths)
    # The guaranteed workspace already includes one full block. Each
    # additional interpreter needs somewhere to run a typical job.
    typical = _space(samples, int(np.median(widths)), rows)[0] if width >= 2 else 0
    with _workload(budget, budget.cpus, budget.capacity, timeout_s, cancelled=cancelled) as team:
        with team.file_capacity() as free:
            # Three executor pipes and the first tracker and forkserver.
            # Keep one stream and reader free during lazy child startup.
            # Marker and memory bounds may be NumPy integers. RawArray
            # treats a non-Python integer as a sequence of initial values.
            room = team.room_after_drain() - workspace
            width = index(min(width, max(0, free - 8 - 2)//2, (room+typical)//(_INTERPRETER+typical)))
            while width >= 2:
                if team.reserve_pool(width, _INTERPRETER, workspace+(width-1)*typical):
                    break
                if not team.short:
                    width = 0
                    break
                width //= 2
            admitted = width >= 2
        if admitted:
            try:
                context = mp.get_context("forkserver")
                team.rows = rows
                # Each additional live chromosome replaces one block
                # with a chromosome archive plus that owner's first block.
                # Preserve workspace for the other admitted workers. The
                # controller still grants every actual CPU and byte claim.
                room = team.room_after_drain() - width*typical
                overhead = workspace-typical
                team.lanes = max(1, room//overhead) if overhead > 0 else budget.cpus
                team.slots = deque(range(width))
                team.progress = context.RawArray("q", width)
                team.helpers = context.RawArray("i", width)
                with _workers(team, ProcessPoolExecutor(
                        width, mp_context=context, initializer=_start_worker,
                        initargs=(directory, os.sched_getaffinity(0), team.progress, team.helpers))) as pool:
                    yield partial(_dispatch, pool, team)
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


_block = ContextVar("active_block", default=None)


def _advance(client):
    """A completed sample wave renews its own block's deadline only."""
    active = _block.get()
    if active is not None:
        deadlines, i = active
        deadlines[i] = monotonic() + client.timeout
        client.node.record_progress()


class _Widths:
    """Select an unstarted block under the controller's live byte allowance.

    An owner's first unclaimed ordinal and the largest affordable width
    both take the oldest member of their bucket. Each ordinal is scanned
    at most once and there are at most MAX_SITES+1 local widths.
    """

    def __init__(self, sizes):
        self.sizes = sizes
        self.groups = {}
        for i, size in enumerate(sizes):
            self.groups.setdefault(size, deque()).append(i)
        self.keys = sorted(self.groups)
        self.next = 0

    @property
    def minimum(self):
        return self.keys[0]

    def _pop(self, size):
        bucket = self.groups[size]
        i = bucket.popleft()
        self.sizes[i] = None
        if not bucket:
            del self.groups[size]
            self.keys.remove(size)
        return i, size

    def first(self):
        while self.sizes[self.next] is None:
            self.next += 1
        return self._pop(self.sizes[self.next])[0]

    def take(self, room):
        at = bisect_right(self.keys, room)
        if at:
            return self._pop(self.keys[at-1])


def _ordered_blocks(pool, client, space, work, items, *, width, commit=None):
    """Admit the largest block that fits alongside the owner's first task.

    Commit replies immediately on the single publishing thread. Other
    users of this mapper consume values in their original input order.
    The owner retains the buffers for all published block results.
    """
    costs = {}
    sizes = []
    for item in items:
        n = width(item)
        if n not in costs:
            costs[n] = space(n)[0]
        sizes.append(costs[n])
    ready = _Widths(sizes)
    pending, borrowed, deadlines = {}, {}, {}
    done, failed = SimpleQueue(), Event()
    replies = {}
    first = 0
    owner = True

    def run(i):
        with _block.set((deadlines, i)):
            return work(items[i])

    def earliest():
        now = monotonic()
        until = now + client.timeout
        for i, due in deadlines.items():
            if due <= now:
                if not pending[i].done():
                    raise TimeoutError(f"block {i} made no progress")
            else:
                until = min(until, due)
        return until

    def submit(i):
        deadlines[i] = monotonic() + client.timeout
        pending[i] = pool.submit(run, i)

        def completed(future):
            if future.cancelled() or future.exception() is not None:
                failed.set()
            done.put(i)

        pending[i].add_done_callback(completed)

    def publish(i, reply):
        if commit is None:
            replies[i] = reply
        else:
            commit((items[i], reply))

    requested = 0
    try:
        for _ in range(len(items)):
            client.check()
            if owner and ready.keys and not failed.is_set():
                submit(ready.first())
                owner = False
            # Refill free slots even with a publication backlog. Completed
            # replies retain their own CPU and memory until committed.
            while ready.keys and len(borrowed)+1 < client.maximum and not failed.is_set():
                choice = client.take(choose=ready)
                if choice is None:
                    if not done.empty():
                        break
                    client.wait(earliest())
                else:
                    i, borrowed[i] = choice
                    submit(i)
            client.clear_request()
            while True:
                try:
                    i = done.get(timeout=client.pause(earliest()))
                    break
                except Empty:
                    continue
            del deadlines[i]
            # A larger panel stops admissions. Keep consuming completed
            # work under the same renewable deadlines, including several
            # concurrent growth requests. Committed siblings survive.
            try:
                reply = pending.pop(i).result()
            except local.LargerPanel as need:
                requested = max(requested, need.args[0])
            else:
                if not requested or commit is not None:
                    publish(i, reply)
                del reply
            if i in borrowed:
                client.release(borrowed.pop(i))
            else:
                owner = True
            if requested:
                if not pending:
                    break
                continue
            while first in replies:
                yield replies.pop(first)
                first += 1
    except BaseException as error:
        client.clear_request()
        client.fail(error)
        client.drain(pending.values(), error)
        raise
    finally:
        for charge in borrowed.values():
            client.release(charge)
    if requested:
        raise local.LargerPanel(requested)


def _batch(client, fn, starts, slot=None):
    for start in starts:
        if client is not None:
            client.check()
        fn(start)
        if slot is not None:
            _progress[slot] += 1  # Only the owner writes this counter.
        elif client is not None:
            _advance(client)


def _samples(client, pool, scratch, fn, starts, *, slot=None):
    """Take disjoint slices. The block's own slot always works.

    A local caller can borrow per sweep. A separate process reads
    the parent's grant at each sweep boundary and joins its threads
    before replying. The controller supervises the entire process.
    """
    grant = (client.expand(len(starts), scratch) if client is not None else
             nullcontext(max(1, min(len(starts), 1 + _helpers[slot]))))
    with grant as count:
        children = []
        try:
            for i in range(1, count):
                children.append(pool.submit(_batch, client, fn, starts[i::count]))
            _batch(client, fn, starts[::count], slot)
            for child in children:
                if client is None:
                    child.result()
                else:
                    client.result(child)
        except BaseException as error:
            if client is not None:
                client.drain(children, error)
            raise
    return ()


@dataclass(frozen=True)
class _BlockReads:
    """One scheduled block. Never send a reader or a chromosome-wide fit."""

    reads: _TileReads
    gaps: np.ndarray
    bp: np.ndarray
    sharing: SimpleNamespace | None
    map_work: Callable
    rows: int | None

    def project(self):
        tile = self.reads.emit(ordered=True)
        observed = tile.observed & (self.reads.clean[:, None] > 0.)
        block = local.LocalBlock(tile.founder, tile.background, observed, self.gaps, self.map_work,
                                 self.rows, tile.heterozygote_skew)
        return local._projected(block, cell_depth(tile.ad), self.bp, tile.coding < 0, self.sharing)


def _block_reads(fit, reader, gaps, start, stop, sample_jobs, rows):
    at, delta = project(gaps, fit.discovery, start, stop)
    original = fit.kept[at]
    reads = fit._read(reader, original)
    curve = fit.sharing
    if curve is not None:
        curve = SimpleNamespace(upper_bp=curve.upper_bp, weights=curve.weights, reach_bp=curve.reach_bp)
    return at, _BlockReads(reads, delta, fit.positions_bp[original], curve, sample_jobs, rows)


def _projection(fit, reader, gaps, start, stop, sample_jobs, rows):
    """Direct numerical callers consume the same block without dispatch."""
    at, data = _block_reads(fit, reader, gaps, start, stop, sample_jobs, rows)
    return at, data.project()


def _fit_block(data, operation, *args):
    # The block owner also computes its likelihoods and sample backgrounds.
    # On 128 CPUs this removed 5.6 s of contention from a 92.4 s fit.
    return operation(data.project(), *args)


def _on_counts(execute, operation, data, *args):
    return execute(_fit_block, data, operation, *args)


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


def _working_map(owner, rate, settings):
    """Use the staged distances until an actual fallback-rate change.

    QC already summed the original map between retained sites. Rebuilding
    the same sums on a different grid would discard exact training fits.
    Discovery and assembly consume this same map decision.
    """
    if rate.decision == "kept":
        return None
    with owner.setup():
        retained, loading = runs._map_bytes(settings)
    with owner.setup(workspace=loading, retain=retained):
        return rate.working_map(runs._map(settings))


def _evidence(row, working):
    _, _, key, folder = row
    fit = read_assessment(folder / "assessment", key)
    gaps = fit.intervals_morgans
    if working is not None:
        gaps = working.project(fit.contig, fit.positions_bp[fit.kept]).intervals_morgans
    return fit, gaps


@contextmanager
def _plans(client, state, paths, target_cm, working=None):
    """Count projected markers, not raw record spans, for the next grants."""
    n = len(state["samples"])
    with client.setup():
        sizes = {c: records.index_plan(path[0]) for c, path in paths.items()}
        cost = {c: size + resident(n, m, state["bounds"][c]) + 100*m
                for c, (size, _, m) in sizes.items()}

    def layout(c):
        fit, gaps = _evidence(paths[c], working)
        spans = partition(gaps, fit.discovery, fit.information, target_morgans=discovery_morgans(target_cm))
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
    # A lane runs a sweep or one nomination at a time. The latter
    # stores five doubles per library plus the split or residual fields.
    scratch = max(copy_workspace(width, k), 40*samples + 64*width + 16*k)
    # Allow two detailed sweeps alongside the training archive. The held
    # sweep adds four log likelihoods per row, marker and sample batch.
    # The reservation width also covers intermediate search candidates.
    # Signed contrasts, observed-edge indexing, folds and orientation
    # add 160 bytes per cell. Ordered emissions and packing add 128.
    # A growing dictionary keeps six values and one site index per
    # observed cell plus one end offset per sample. Pair flow and the
    # active differences fit within the 192-byte squared-row allowance.
    # The independent training words may be in transit alongside a
    # release. Allow an extra copy at each end of the worker pipe.
    # Retain seven clipped likelihoods and five double-precision
    # contrasts per cell through all split nominations.
    cells = samples*(1080 + 160 + 128 + 56 + 96 + 96*k) + 192*k*k + 3*local.ARCHIVE_BYTES*rows**2
    # Transfer only the weights and lag axis. Two transport copies of at
    # most 256 doubles per row (25 bp then quarter octaves to int64 bp).
    curve = 2*8*256*(samples+1)
    # One fit can retain its frequency-independent ordered pair products.
    # No matrix survives into the next candidate, even at a tied count.
    prefixes = ((samples+_BATCH-1)//_BATCH)*(8*_BATCH*(k+1)**2 + 1)
    work = (4 << 20) + 2*scratch + width*cells + curve + 8*samples + prefixes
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
    enlargement = None
    with client.setup(workspace=shared + workspace), sample_ctx as extra, block_ctx as pool:
        try:
            yield partial(_ordered_blocks, pool, client, space, width=lambda _: width), partial(
                _samples, client, extra, scratch)
        except local.LargerPanel as need:
            # Replanning is a normal exit after all workers have drained.
            enlargement = need
    if enlargement is not None:
        raise enlargement


def strict_pilot(client, state, paths, directory, checkpoint, key, target_cm):
    """Choose blocks under configured distances before opening AD readers."""
    paths = {c: paths[c] for c in state["included"]}
    with _plans(client, state, paths, target_cm) as plans:
        selected = local._pilot_selection({c: p.midpoints for c, p in plans.items()})
        work = [(c, i) for c, indices in selected.items() for i in indices]
        estimate, prior = _sized(_pilot, client, paths, plans, work, directory,
                                 checkpoint, key, len(state["samples"]))
    return estimate, selected, prior


def _pilot_block(data):
    fold = local._Validation(data)
    score = local._strict_fit(fold)
    # An unscorable pilot never fitted a dictionary. Discovery can still
    # use those observations, via the same training calculation.
    proposals = fold.nominations() if score is not None and score.observed else None
    return score, proposals


def _pilot(client, paths, plans, work, directory, checkpoint, key, n, *, rows):
    used = list(dict.fromkeys(c for c, _ in work))
    widths = [plans[c].widths[i] for c, i in work]
    width = max(widths, default=0)
    # 31 points per sample-block plus space for the mixture scan.
    scores = 640*n*len(work) + (4 << 20)
    scratch = _space(n, width, rows)[0]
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
        at, data = _block_reads(fit, reader, gaps, *spans[i], samples, rows)
        score, result = _on_counts(execute, _pilot_block, data)
        return score, None if result is None else (c, at, data.gaps, result)

    shared = max(scores, peak - scratch)
    needed = shared + _team_space(client.maximum, n, width, rows)
    with _operators(client.node, client.timeout, directory, n, widths, needed,
                    rows=rows, cancelled=client.cancelled) as execute, _jobs(
            client, shared, n, width, rows=rows) as (blocks, samples), local_store.pilot_progress(
            checkpoint, key, work) as stream:
        prior = len(stream.scores)
        remaining = [job for job in work if job not in stream.scores]
        pos = 0
        for batch in batches:
            while pos < len(remaining) and remaining[pos][0] in batch:
                with ExitStack() as handles:
                    sources = {}
                    start = pos
                    with client.file_capacity() as free:
                        if free < 1:
                            raise OSError("insufficient open file capacity for discovery")
                        while pos < len(remaining):
                            c = remaining[pos][0]
                            if c not in sources:
                                if c not in batch or len(sources) >= free:
                                    break
                                sources[c] = _read(paths[c], batch[c], handles)
                            pos += 1
                    for _ in blocks(pilot_one, remaining[start:pos], commit=stream.append,
                                    width=lambda job: plans[job[0]].widths[job[1]]):
                        pass
                    sources.clear()
        estimate = local.estimate_outliers(stream.scores[job] for job in work if stream.scores[job] is not None)
        return estimate, prior


def _path(home, state, name):
    return home / "discovery" / runs._product(home, state, name)[0].stem


def _key(state, name, family):
    revision = state["code"].get("discovery", state.get("pending_discovery"))
    return runs._key([family, name, revision])


def _render(folder, key, result, counts, distribute=None):
    folder.mkdir(parents=True, exist_ok=True)
    render = lambda tmp: local_store.write_tables(tmp, result, counts=counts, distribute=distribute)
    return quality_stage._tables(folder, key, render, modules=_REPORT)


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
               block_pool=None, sample_pool=None, previous=None):
    prior = local_store.progress_info(product, key)
    shared = _footprint(plan, n, rows, _decoded_space(prior))
    with _jobs(client, shared, n, plan.peak, rows, block_pool=block_pool,
               sample_pool=sample_pool) as (blocks, samples), ExitStack() as handles:
        fit, reader, gaps, spans = _read(path, plan, handles, working)

        def load(i):
            return _block_reads(fit, reader, gaps, *spans[i], samples, rows)

        with local_store.panel_progress(product, key, spans) as progress:
            prior = len(progress.initial), len(progress.selected)
            ordered = partial(blocks, width=plan.widths.__getitem__)
            lookup = partial(previous, name) if previous is not None else None
            result = local._contig(spans, load, outlier, None, ordered, progress,
                                   partial(_on_counts, execute), lookup)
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
    from .family_stage import _inputs, _revision
    from .family_stage import _saved as saved_family

    with saved_family(home, budget, timeout_s, state=state) as (fit, family):
        rate = fit.rate
    del fit
    settings, _, paths, _ = _inputs(home, state, None)
    target_cm = discovery_target(settings)
    stage = "discovery"
    cancelled = Future()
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
            with _workload(budget, budget.cpus, budget.capacity, timeout_s, cancelled=cancelled) as client:
                start = monotonic()
                reuse = reading or local_store.progress_info(path, key).complete

                def publish(panels, prior=None):
                    if prior is None:
                        prior = len(panels.blocks), len(panels.blocks)
                    counts = local_store.ambiguity_counts(panels)
                    distribute = None
                    if not reuse and execute is not call:
                        # The caller still holds its largest block's workspace.
                        # Each formatter borrows its own, through ordered write.
                        scratch = _space(n, plans[c].peak, rows)[0]

                        def distribute(fn, items):
                            submit = partial(_submit, *execute.args, fn)
                            return _ordered(block_pool, client, submit, items, scratch, owner_bytes=scratch)

                    rendered = _render(folder, key, panels, counts, distribute)
                    if note is not None:
                        note.event(stage, contig=c, state="reused" if reuse else "complete",
                                   lock_wait_seconds=lock_wait, wall_seconds=monotonic()-start,
                                   identity=key, rendered=rendered, blocks=len(panels.blocks),
                                   initial_reused=prior[0], selected_reused=prior[1])
                    return dict(blocks=len(panels.blocks), target_cm=target_cm, mass=panels.mass,
                                exposure=panels.exposure, reused=reuse,
                                initial_reused=prior[0], selected_reused=prior[1],
                                rendered=rendered, output=str(folder)), counts

                if reuse:
                    with _saved(client, path, key) as result:
                        return publish(result)
                return _calculate(client, c, paths[c], working, family[1], path, key,
                                  publish, plans[c], execute, n, rows=rows,
                                  block_pool=block_pool, sample_pool=sample_pool, previous=previous)

    results, plans, decoded = {}, {}, {}

    def batch(*, rows):
        # Size optional interpreters around this round's actual peak. An
        # expansion releases the whole team before re-admission, and only
        # unfinished chromosomes need another turn.
        remaining = [c for c in names if c not in results]
        order = list(_largest_first((c for c in remaining if c in plans), lambda c: plans[c].sites))
        order.extend(_largest_first((c for c in remaining if c not in plans), decoded.__getitem__))
        widths, peak = [], 0
        for c in order:
            space = decoded[c]
            if c in plans:
                plan = plans[c]
                widths.extend(plan.widths)
                space = _footprint(plan, n, rows, space) + _team_space(budget.cpus, n, plan.peak, rows)
            peak = max(peak, space)
        larger = 0
        with _operators(budget, timeout_s, directory, n, widths, peak, rows=rows, cancelled=cancelled) as execute, _workload(
                budget, 1, budget.capacity, timeout_s, cancelled=cancelled) as client, ExitStack() as tasks:
            # Per chromosome: reader, checkpoint, lock and seven report files.
            with client.file_capacity() as free:
                room = budget.cpus if execute is call else execute.args[1].lanes
                width = max(1, min(len(order), room, lanes or budget.cpus, max(1, free//10)))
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

    directory = previous = None
    with ExitStack() as stack:
        if not reading:
            runs._record_code(home, stage, state["code"][stage], timeout_s, writers=stack)
        owner = stack.enter_context(_workload(budget, budget.cpus, budget.capacity, timeout_s, cancelled=cancelled))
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
            working = _working_map(owner, rate, settings)
            # Explicit reuse of an older family fit retains its outlier
            # estimate. Its local training results belong to the old fitter.
            if family[2] is not None and state["code"]["relatedness"] == _revision():
                # The automatic pilot binds the included chromosomes.
                # Its bounded frame index is shared by all readers.
                with owner.setup(workspace=2 << 20, retain=1 << 20):
                    previous = stack.enter_context(local_store.pilot_folds(
                        home / "relatedness" / "pilot", (family[0], None, family[2])))
            plans = stack.enter_context(_plans(owner, state, plans, target_cm, working))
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
