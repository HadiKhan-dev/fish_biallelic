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
from operator import call
from queue import Empty, SimpleQueue
from threading import BoundedSemaphore, Event
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np

from . import local, local_store, quality_stage, records, runs
from ._arrays import largest_first as _largest_first
from .evidence import _TileReads
from .kernels import prepare, seed_cache
from .local_blocks import partition, project
from .local_copy import _BATCH, copy_workspace
from .local_search import phase_workspace
from .quality import resident
from .quality_store import read_assessment
from .read_overlap import cell_depth
from .resources import NodeBudget, _formatters, _ordered, _workers, _workload
from .scenario import discovery_morgans, discovery_target

_SCIENCE = ("local", "local_blocks", "local_copy", "local_sweep", "local_search", "local_release",
            "local_stage", "observation_law", "ancestry", "read_overlap", "read_dependence", "dosages",
            "library_overlap")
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
# The live pair matrix and the retained hypotheses grow independently.
# Price one smaller doubling step for the first wave of discovery work.
_BLOCK_ROOM = local.PanelRoom(_INITIAL_ROWS//2, _INITIAL_ROWS)


def _start_worker(directory, affinity, progress, helpers, demand, guard):
    global _progress, _helpers, _demand, _guard
    _progress, _helpers, _demand, _guard = progress, helpers, demand, guard
    if os.sched_getaffinity(0) != affinity:
        os.sched_setaffinity(0, affinity)
    seed_cache((*local.kernel_tasks(), "read-emissions"), directory=directory)


def _perform(fn, args):
    # A request for a wider reservation is a completed worker reply.
    # Real errors propagate through the executor with their traceback.
    try:
        return os.getpid(), fn(*args)
    except local.LargerPanel as need:
        return os.getpid(), need.required


def _worker_block(data, slot, batches, maximum, operation, args):
    # A lazy pool, local to one reply. The calling process already
    # owns one slot. Every thread uses a single nogil numerical batch.
    with ThreadPoolExecutor(max(1, maximum-1)) as pool:
        work = partial(_samples, None, pool, 0, slot=slot, batches=batches)
        return operation(replace(data, map_work=work), *args)


def _submit(pool, team, fn, *args, block=False):
    """Lend the caller's slot only to an available process.

    Both block fitting and report encoding must claim a worker before
    entering its queue. Otherwise the caller uses its own CPU directly.
    """
    try:
        slot = team.slots.pop()
    except IndexError:
        return fn(*args)

    if block:
        data, *other = args
        shape = data.reads.ad.shape[:2] if isinstance(data, _BlockReads) else data.observed.shape
        packet = replace(data, map_work=map)  # Do not send a thread pool.
        if isinstance(data, _BlockReads):
            packet = replace(packet, reads=data.reads.compact())
        # Ordinary sweeps can use at most one lane per sample vector.
        # Each wider operation advertises its own remaining work.
        batches = min(team.maximum, (shape[0]+_BATCH-1)//_BATCH)
        team.widths[slot] = batches-1
        scratch = _space(*shape, rows=team.rows)[1]
        fn, args = _worker_block, (packet, slot, batches, team.maximum, fn, other)
        seen = team.progress[slot]
        loan = team.helpers[slot] = team.borrow_idle(scratch, batches-1)

    def advanced():
        nonlocal seen, loan
        # The first width is only a hint. A wave may finish while we
        # ask the controller. Recheck both counters before publishing,
        # never holding the handoff lock during admission or release.
        recall = loan and team.has_waiter()
        wanted = min(team.maximum-1, team.widths[slot])
        extra = team.borrow_idle(scratch, wanted-loan) if not recall and loan < wanted else 0
        unused = extra
        if team.guard.acquire(False):
            try:
                current = team.helpers[slot]
                if loan and current == 0:
                    unused += loan
                    loan = 0
                elif current > 0 and recall:
                    team.helpers[slot] = -1
                elif current >= 0 and extra and loan + extra <= team.widths[slot]:
                    loan += extra
                    team.helpers[slot] = loan
                    unused = 0
            finally:
                team.guard.release()
        if unused:
            team.release(unused * scratch, slots=unused)
        # A request for more lanes does not count as progress.
        now = team.progress[slot]
        if now == seen:
            return False
        seen = now
        _advance()
        return True

    future = None
    try:
        future = pool.submit(_perform, fn, args)
        pid, fit = team.result(future, progress=advanced if block else None)
    finally:
        # A timed-out child may still own the counter until pool shutdown.
        if future is None or future.done():
            if block and loan:
                team.release(loan * scratch, slots=loan)
            team.slots.append(slot)
    team.worker_ready(pid)
    if isinstance(fit, local.PanelRoom):
        raise fit.request()
    return fit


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
def _fit_pool(client, executor):
    """A size request leaves only after the block queue has drained.

    Close these workers normally before the owner requests more room.
    Other exceptions must still take the failure teardown path.
    """
    enlargement = None
    with _workers(client, executor) as pool:
        try:
            yield pool
        except local.LargerPanel as need:
            enlargement = need.required
    if enlargement is not None:
        raise enlargement.request()


@contextmanager
def _operators(budget, timeout_s, directory, samples, widths, workspace, *, rows=_INITIAL_ROWS, cancelled=None,
               owner=None):
    """Only move work across processes when there is time and RAM to repay it.

    The pilot measured one interpreter startup per ~6,000 active cells.
    Shorter tasks keep the native sample slices in the calling process.
    Both schedules invoke the very same three numerical operations.
    """
    width = _processes(budget.cpus, samples, widths)
    # The guaranteed workspace already includes one full block. Each
    # additional interpreter needs somewhere to run a typical job.
    typical = _space(samples, int(np.median(widths)), rows)[0] if width >= 2 else 0
    with _workload(budget, budget.cpus, budget.capacity, timeout_s, cancelled=cancelled,
                   group=owner, independent=True) as team:
        # Three executor pipes, tracker, forkserver and one live reader.
        with team.pool_capacity(width, _INTERPRETER, workspace, extra=typical, descriptors=(10, 2)) as grant:
            width = grant
        if width:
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
                # Bound extra block admissions across chromosomes. An extra
                # block can use one of these interpreters. More would
                # crowd the caller and starve the native sample lanes.
                team.extra_blocks = BoundedSemaphore(width)
                team.progress = context.RawArray("q", width)
                team.helpers = context.RawArray("i", width)
                team.widths = context.RawArray("i", width)
                team.guard = context.Lock()
                with _fit_pool(team, ProcessPoolExecutor(
                        width, mp_context=context, initializer=_start_worker,
                        initargs=(directory, os.sched_getaffinity(0), team.progress,
                                  team.helpers, team.widths, team.guard))) as pool:
                    yield partial(_submit, pool, team, block=True)
            finally:
                team.retire_pool(width * _INTERPRETER)
            return
    # A rejected reservation can still own a turn in the admission queue.
    # Leave the optional workload before borrowing the caller's own CPU.
    yield call


_block = ContextVar("active_block", default=None)


def _advance():
    """A completed sample wave renews its own block's deadline only."""
    active = _block.get()
    if active is not None:
        deadlines, i, owner = active
        deadlines[i] = monotonic() + owner.timeout
        owner.progress()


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


def _ordered_blocks(pool, client, space, work, items, *, width, commit=None, coalesce=None, execute=call):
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
    extras = None if execute is call else execute.args[1].extra_blocks
    pending, borrowed, deadlines = {}, {}, {}
    done, failed = SimpleQueue(), Event()
    replies = {}
    first = 0
    owner = True

    def run(i):
        token = _block.set((deadlines, i, client))
        try:
            return work(items[i])
        finally:
            _block.reset(token)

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

    def release(charge):
        client.release(charge)
        if extras is not None:
            extras.release()

    def publish(i, reply):
        if commit is None:
            replies[i] = reply
        else:
            commit((items[i], reply))

    requested = None
    try:
        while ready.keys or pending:
            client.check()
            if owner and ready.keys and not failed.is_set():
                submit(ready.first())
                owner = False
            # Refill free slots even with a publication backlog. Completed
            # replies retain their own CPU and memory until committed.
            while ready.keys and len(borrowed)+1 < client.maximum and not failed.is_set():
                # Never queue for an interpreter. The owner can
                # always make progress using its own charged slot.
                if extras is not None and not extras.acquire(False):
                    break
                choice = None
                try:
                    choice = client.take(choose=ready)
                finally:
                    if choice is None and extras is not None:
                        extras.release()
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
            # Never wait to fill a batch. Commit all currently ready
            # siblings in one transaction on this owner, then let
            # their worker grants return together.
            completed = [i]
            if coalesce is not None:
                completed.extend(done.get_nowait() for _ in range(done.qsize()))
            with coalesce() if coalesce is not None else nullcontext():
                for i in completed:
                    del deadlines[i]
                    # A larger panel stops admissions. Keep consuming completed
                    # work under the same renewable deadlines, including several
                    # concurrent growth requests. Committed siblings survive.
                    try:
                        reply = pending.pop(i).result()
                    except local.LargerPanel as need:
                        requested = need.required.merged(requested)
                    else:
                        if not requested or commit is not None:
                            publish(i, reply)
                        del reply
            for i in completed:
                if i in borrowed:
                    release(borrowed.pop(i))
                else:
                    owner = True
                    client.progress()
            if requested:
                if not pending:
                    break
                continue
            while first in replies:
                yield replies.pop(first)
                first += 1
    except BaseException as error:
        client.clear_request()
        if not isinstance(error, GeneratorExit):
            client.fail(error)
        client.drain(pending.values(), error)
        raise
    finally:
        for charge in borrowed.values():
            release(charge)
    if requested:
        raise requested.request()


def _batch(client, fn, starts, slot=None):
    for start in starts:
        if client is not None:
            client.check()
        fn(start)
        if slot is not None:
            _progress[slot] += 1  # Only the owner writes this counter.
        elif client is not None:
            _advance()


def _samples(client, pool, scratch, fn, starts, *, slot=None, batches=None):
    """Run disjoint inputs under the owner's grant.

    A local owner can borrow directly. The remote owner reports
    wider jobs in waves so the parent can lend or recall helpers
    during a single large set of pairs. It never waits for a loan.
    """
    price = getattr(fn, "scratch", scratch)
    first = 0
    while first < len(starts):
        end = len(starts)
        if client is None:
            with _guard:
                _demand[slot] = end-first-1
                lanes = _helpers[slot]
                if lanes < 0:
                    lanes = _helpers[slot] = 0
            # Revisit capacity at least once per sample sweep, or
            # after each wider grant has consumed one job per lane.
            end = min(end, first + max(batches, lanes+1))
            grant = nullcontext(min(end-first, lanes+1))
        else:
            grant = client.expand(end-first, price)
        with grant as count:
            children = []
            try:
                for i in range(1, count):
                    children.append(pool.submit(_batch, client, fn, starts[first+i:end:count]))
                _batch(client, fn, starts[first:end:count], slot)
                for child in children:
                    if client is None:
                        child.result()
                    else:
                        client.result(child)
            except BaseException as error:
                if client is None:
                    # The worker closes the pool before replying.
                    for child in children:
                        child.cancel()
                else:
                    client.drain(children, error)
                raise
        first = end
        if client is None:
            # Only this child can acknowledge the release. No helper
            # is live here. A subsequent map can ask for more again.
            needed = len(starts)-end-1 if end < len(starts) else batches-1
            with _guard:
                _demand[slot] = needed
                if _helpers[slot] < 0 or _helpers[slot] > max(needed, batches-1):
                    _helpers[slot] = 0
    return ()


@dataclass(frozen=True)
class _BlockReads:
    """One scheduled block. Never send a reader or a chromosome-wide fit."""

    reads: _TileReads
    gaps: np.ndarray
    bp: np.ndarray
    sharing: SimpleNamespace | None
    map_work: Callable
    rows: local.PanelRoom | int | None

    def project(self):
        tile, basis = self.reads.project(ordered=True)
        observed = tile.observed & (self.reads.clean[:, None] > 0.)
        room = local.PanelRoom.limits(self.rows)
        block = local.LocalBlock(tile.founder, tile.background, observed, self.gaps, self.map_work,
                                 room.rows, tile.heterozygote_skew, archive_room=room.archive,
                                 precision=self.reads.precision)
        projected = local._projected(block, cell_depth(tile.ad), self.bp, tile.coding < 0, self.sharing)
        return replace(projected, measurement=basis)


def _block_reads(fit, reader, gaps, start, stop, sample_jobs, rows):
    at, delta = project(gaps, fit.discovery, start, stop)
    original = fit.kept[at]
    reads = fit._read(reader, original)
    curve = fit.sharing
    if curve is not None:
        curve = SimpleNamespace(upper_bp=curve.upper_bp, weights=curve.weights, reach_bp=curve.reach_bp,
                                dispersion=getattr(curve, "dispersion", None))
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


def _map_space(rate, settings):
    return (0, 0) if rate is None else runs._map_bytes(settings)


def _working_map(rate, settings):
    """Discovery and assembly share one decision on changing uncovered distances."""
    return None if rate is None else runs._map(settings, working_rate=rate)


def _evidence(row, working):
    _, _, key, folder = row
    fit = read_assessment(folder / "assessment", key)
    gaps = fit.intervals_morgans
    # A rate update acts only on uncovered sequence between retained
    # markers. With no such intervals the staged projection is final.
    if working is not None and fit.fallback_bp.any():
        gaps = working.project(fit.contig, fit.positions_bp[fit.kept]).intervals_morgans
    return fit, gaps


def _plans(client, state, paths, target_cm, price, *, settings=None, rate=None, pilot=None):
    """Price the actual marker layout and its continuation under one lease."""
    n = len(state["samples"])
    with client.setup():
        sizes = {c: records.index_plan(path[0]) for c, path in paths.items()}
        cost = {c: size + resident(n, m, state["bounds"][c]) + 100*m
                for c, (size, _, m) in sizes.items()}
        mapped, loading = _map_space(rate, settings)
    scratch = max(cost.values(), default=0)
    reserve = sum(1024+128*m for _, _, m in sizes.values())
    index = (1 << 20) if pilot is not None else 0

    def load(handles):
        working = _working_map(rate, settings)

        def layout(c):
            fit, gaps = _evidence(paths[c], working)
            spans = partition(gaps, fit.discovery, fit.information, target_morgans=discovery_morgans(target_cm))
            bp = fit.positions_bp[fit.kept] if working is None else None
            widths, mids = local._layout(spans, fit.discovery, bp)
            # _evidence retains the original interval array precisely
            # when this chromosome needs no projection at the new rate.
            return _Plan(cost[c], sizes[c][0], spans, widths, mids), gaps is fit.intervals_morgans

        plans, unchanged = {}, set()
        with _workers(client, ThreadPoolExecutor(client.maximum)) as team:
            layouts = _ordered(team, client, layout, paths, scratch, owner_bytes=scratch)
            for name, (plan, original) in zip(paths, layouts, strict=True):
                plans[name] = plan
                if original:
                    unchanged.add(name)
        previous = None
        if pilot is not None:
            previous = handles.enter_context(local_store.pilot_folds(*pilot, unchanged=unchanged))
        retained = mapped + index + min(reserve, sum(1024+256*len(p.spans) for p in plans.values()))
        request, needed = price(plans, previous, client.limit-retained)
        return (plans, working, previous, request), retained, needed

    return client.prepared(max(loading, mapped + max(2*index, index+reserve+scratch)), load)


def _read(row, plan, handles, working=None):
    fit, gaps = _evidence(row, working)
    reader = handles.enter_context(records.observation_reader(*row[:2], index_bytes=plan.index))
    return fit, reader, gaps, plan.spans


def _sized(fit, *args, required=None, initial=None):
    """Enlarge the reservation before computing a new count.

    The search reports the first panel that would exceed reserved space.
    Only such a request restarts admission. Preserve the committed prefix,
    never truncate inference, and let genuine memory failures propagate.
    """
    room = initial if initial is not None else local.PanelRoom.limits(_INITIAL_ROWS)
    if required is not None and not room.covers(*required):
        room = room.merged(required)
    while True:
        try:
            return fit(*args, rows=room)
        except local.LargerPanel as need:
            # A large set of small alternatives needs storage only.
            # Do not multiply K² copying scratch for every sample lane.
            rows, archive = room
            required = need.required
            if required.rows > rows:
                rows = max(2*rows, required.rows)
            if required.archive > archive:
                archive = max(required.archive, local.archive_rows(2*local.ARCHIVE_BYTES*archive**2, 1))
            room = local.PanelRoom(rows, max(rows, archive))


def _space(samples, width, rows=_INITIAL_ROWS):
    room = local.PanelRoom.limits(rows)
    k = min(2*samples, room.rows)
    # A helper works on a sample vector, one phase pair or one
    # nomination at a time. A remote loan covers any of these jobs.
    # One pair can index both sides of each lag bin. Beyond those
    # ranges it needs one int32 prefix per cell and three sample vectors.
    loss = 4*samples*(width+7) + width*(2*256*12+64) + (64 << 10)
    scratch = max(copy_workspace(width, k), phase_workspace(samples, width, k), loss)
    # The edit cache stores three planes per founder. The replacement
    # scan can hold the mate increments, candidate values and suffixes
    # alongside it. Two more planes cover matrix expressions and the
    # batch sums. The separated release uses one bit plane and up to two
    # depth planes, independently of the number of tied alternatives.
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
    # Effective depth weights and both margins for each cohort, plus one
    # retained fraction and one weighted contrast per library, marker and candidate.
    # Twelve joint bit channels plus their log-mass construction buffers.
    # The shared loss comparison packs one additional founder plane
    # and the weights, their transpose and the temporary active mask.
    cells = samples*(1080 + 160 + 128 + 56 + 96 + 80 + 17 + 72*k) + 192*k*k + 160*k + 3*room.retained_site()
    # Two transport copies of the curve and one transposed table.
    # At most 256 lags (25 bp then quarter octaves to int64 bp).
    curve = 2*8*(256*(samples+1) + samples) + 8*256*samples
    # One fit can retain its frequency-independent ordered pair products.
    # Phase comparisons share the folded pair masses, the five
    # exclusion statistics per partner, and a marker contact table.
    # The bounded sample batches fit in the site allowance.
    prefixes = ((samples+_BATCH-1)//_BATCH)*(8*_BATCH*(k+1)**2 + 1)
    phase = 8*samples*((k+1)*(k+6) + width)
    work = (4 << 20) + 2*scratch + width*cells + curve + 8*samples + max(prefixes, phase)
    return work, scratch


def _block_room(rows, samples, widths, cpus, room, shared):
    """Prepay the next doubling only if it fits across a full wave.

    Keep the largest resident input alongside one private worker
    and its widest block per active slot. Under a
    24 GiB shared grant the smaller reservation halved elapsed time.
    With ample space, avoid making wide searches repeat their first
    nominations. Actual admissions still charge every concurrent buffer.
    """
    larger = rows.merged(local.PanelRoom.limits(_INITIAL_ROWS))
    lanes = min(cpus, len(widths))
    peak = _space(samples, max(widths, default=0), larger)[0]
    # Even an empty selection opens its chromosome owner in _jobs.
    work = shared(larger) + max(1, lanes)*peak + lanes*_INTERPRETER
    return larger if work <= room else rows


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
        else _fit_pool(client, ThreadPoolExecutor(max(1, client.maximum), thread_name_prefix="local-sample"))
    )
    block_ctx = (
        nullcontext(block_pool)
        if block_pool is not None
        else _fit_pool(client, ThreadPoolExecutor(max(1, client.maximum), thread_name_prefix="local-block"))
    )
    with client.setup(workspace=shared + workspace), sample_ctx as extra, block_ctx as pool:
        yield partial(_ordered_blocks, pool, client, space, width=lambda _: width), partial(
            _samples, client, extra, scratch)


def strict_pilot(client, state, paths, directory, checkpoint, key, target_cm):
    """Choose blocks under configured distances before opening AD readers."""
    paths = {c: paths[c] for c in state["included"]}
    n = len(state["samples"])

    def run(*, rows):
        def price(plans, previous, room):
            selected = local._pilot_selection({c: p.midpoints for c, p in plans.items()})
            work = [(c, i) for c, indices in selected.items() for i in indices]
            widths = [plans[c].widths[i] for c, i in work]
            width = max(widths, default=0)
            # 31 points per sample-block plus space for the mixture scan.
            scores = 640*n*len(work) + (4 << 20)
            # At least one complete input has to fit beside the score
            # table. Other contigs can be opened in later groups.
            fixed = scores + max((plans[c].base for c in selected), default=0)
            available = _block_room(rows, n, widths, client.maximum, room, lambda _: fixed)
            scratch = _space(n, width, available)[0]
            # A window owns one index per chromosome. Bound the number
            # of open files and the joint working set independently.
            batches, active, size, peak = [], {}, scores, scores
            for c in dict.fromkeys(c for c, _ in work):
                charge = plans[c].base
                if active and (len(active) >= client.maximum or size+charge+scratch > room):
                    batches.append(active)
                    active, size = {}, scores
                active[c] = plans[c]
                size += charge
                peak = max(peak, size)
            if active:
                batches.append(active)
            return (available, selected, work, widths, width, batches, peak), peak+scratch

        with _plans(client, state, paths, target_cm, price) as (_, _, _, inputs):
            available, selected, *args = inputs
            estimate, prior = _pilot(client, paths, directory, checkpoint, key, n, *args, rows=available)
            return estimate, selected, prior

    return _sized(run, initial=_BLOCK_ROOM)


def _pilot_block(data):
    fold = local._Validation(data)
    score = local._strict_fit(fold)
    # An unscorable pilot never fitted a dictionary. Discovery can still
    # use those observations, via the same training calculation.
    proposals = fold.nominations() if score is not None and score.observed else None
    return score, proposals


def _pilot(client, paths, directory, checkpoint, key, n, work, widths, width, batches, shared, *, rows):
    def pilot_one(job):
        c, i = job
        fit, reader, gaps, spans = sources[c]
        at, data = _block_reads(fit, reader, gaps, *spans[i], samples, rows)
        score, result = _on_counts(execute, _pilot_block, data)
        return score, None if result is None else (c, at, data.gaps, result)

    needed = shared + _team_space(client.maximum, n, width, rows)
    with _operators(client.node, client.timeout, directory, n, widths, needed,
                    rows=rows, cancelled=client.cancelled, owner=client) as execute, _jobs(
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
                    for _ in blocks(pilot_one, remaining[start:pos], execute=execute, commit=stream.append,
                                    coalesce=stream.batch, width=lambda job: batch[job[0]].widths[job[1]]):
                        pass
                    sources.clear()
        scores = (stream.scores[job] for job in work if stream.scores[job] is not None)
        estimate = local.estimate_outliers(scores, map_work=samples)
        return estimate, prior


def _path(home, state, name):
    return home / "discovery" / runs._product(home, state, name)[0].stem


def _key(state, name, family):
    revision = state["code"].get("discovery", state.get("pending_discovery"))
    return runs._key([family, name, revision])


def _render(folder, key, result, counts, distribute=None, *, client=None, workers=0):
    folder.mkdir(parents=True, exist_ok=True)
    def render(tmp):
        # A fresh parallel fit already has a process team. On reopen,
        # create formatters only if an output actually needs repair.
        if distribute is not None or workers < 2:
            return local_store.write_tables(tmp, result, counts=counts, distribute=distribute)
        width, scratch = local_store.format_space(result)
        with _formatters(client, min(width, workers), scratch) as render_jobs:
            return local_store.write_tables(tmp, result, counts=counts, distribute=render_jobs)

    return quality_stage._tables(folder, key, render, modules=_REPORT)


def _retained(shared, n, m, rows, blocks=1):
    # The by-count array ends at the largest fitted panel. Keep the
    # exposure-dependent sample flags separate from that live width.
    room = local.PanelRoom.limits(rows)
    records = 2*blocks*(2*n + 8*(min(2*n, room.rows)+1))
    archive = m*(2048 + 2*room.retained_site())
    return shared + (4 << 20) + records + archive


def _footprint(plan, samples, rows, decoded):
    retained = _retained(plan.base, samples, plan.sites, rows, len(plan.spans))
    return max(retained, plan.base + decoded)


def _calculate(client, name, path, working, outlier, product, key, publish, plan, execute, n, *, rows,
               block_pool=None, sample_pool=None, previous=None, prior):
    shared = _footprint(plan, n, rows, _decoded_space(prior))
    with _jobs(client, shared, n, plan.peak, rows, block_pool=block_pool,
               sample_pool=sample_pool) as (blocks, samples), ExitStack() as handles:
        fit, reader, gaps, spans = _read(path, plan, handles, working)

        def load(i):
            return _block_reads(fit, reader, gaps, *spans[i], samples, rows)

        with local_store.panel_progress(product, key, spans) as progress:
            prior = len(progress.initial), len(progress.selected)
            ordered = partial(blocks, width=plan.widths.__getitem__, coalesce=progress.batch, execute=execute)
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


def _publish(home, state, names, target, *, budget, timeout_s, note=None, lanes=None, linkage=None):
    """Share the checked cohort decision with every selected chromosome."""
    from .family_stage import _linkage, _revision

    settings, paths, family, rate = _linkage(home, state, budget, timeout_s, linkage)
    target_cm = discovery_target(settings)
    stage = "discovery"
    cancelled = Future()
    reading = note is None
    if not reading:
        state["code"].setdefault(stage, runs._code(_MODULES))

    n = len(state["samples"])

    def product(c):
        return _path(home, state, c) / "panels"

    def one(c, execute, rows, block_pool, sample_pool, width, plans, working, previous, *, wait_started=None):
        key = _key(state, c, family)
        path = product(c)
        folder = target / path.parent.name
        if folder.is_symlink():
            raise ValueError("unexpected local report link")
        lock = folder if reading else path.parent
        lock.mkdir(parents=True, exist_ok=True)
        parent = owner if execute is call else execute.args[1]
        with _workload(budget, budget.cpus, budget.capacity, timeout_s, cancelled=cancelled,
                       group=parent, independent=True) as client:
            with runs._exclusive(lock, client=client):
                lock_wait = 0.0 if wait_started is None else monotonic() - wait_started[0]
                start = monotonic()
                prior = local_store.progress_info(path, key)
                # A peer can commit between admission and this claim.
                # Reprice a larger decoder with the optional team out
                # of the way, before opening a single reader or fit.
                if _decoded_space(prior) > decoded[c]:
                    return None
                reuse = reading or prior.complete

                def publish(panels, prior=None):
                    if prior is None:
                        prior = len(panels.blocks), len(panels.blocks)
                    counts = local_store.ambiguity_counts(panels)
                    with ExitStack() as publishing:
                        distribute = None
                        workers = budget.cpus//width
                        if execute is not call:
                            # Reuse the same interpreters for fresh and
                            # resumed results. A resumed fit holds only
                            # its archive, not the old block workspace.
                            workers = 0
                            workspace = 0 if reuse else _space(n, plans[c].peak, rows)[0]
                            _, scratch = local_store.format_space(panels)
                            if scratch > workspace and client.reserve(scratch):
                                publishing.callback(client.retired, scratch)
                                workspace = scratch
                            client.clear_request()
                            if scratch <= workspace:
                                def distribute(fn, items):
                                    submit = partial(_submit, *execute.args, fn)
                                    return _ordered(block_pool, client, submit, items, scratch, owner_bytes=workspace)
                        rendered = _render(folder, key, panels, counts, distribute,
                                           client=client, workers=workers)
                    if note is not None:
                        note.event(stage, contig=c, state="reused" if reuse else "complete",
                                   lock_wait_seconds=lock_wait, wall_seconds=monotonic()-start,
                                   identity=key, rendered=rendered, blocks=len(panels.blocks),
                                   initial_reused=prior[0], selected_reused=prior[1])
                    spans = [b.span_cm for b in panels.blocks if b.span_cm is not None]
                    return dict(blocks=len(panels.blocks), target_cm=target_cm, mass=panels.mass,
                                mean_span_cm=sum(spans)/len(spans) if spans else None,
                                max_span_cm=max(spans, default=None),
                                exposure=panels.exposure, reused=reuse,
                                initial_reused=prior[0], selected_reused=prior[1],
                                rendered=rendered, output=str(folder)), counts

                if reuse:
                    with _saved(client, path, key) as result:
                        return publish(result)
                return _calculate(client, c, paths[c], working, family[1], path, key,
                                  publish, plans[c], execute, n, rows=rows,
                                  block_pool=block_pool, sample_pool=sample_pool, previous=previous, prior=prior)

    results, decoded = {}, {}

    def batch(*, rows):
        # Price the largest mandatory block separately from the full
        # sample team. Only the latter controls optional interpreters.
        remaining = [c for c in names if c not in results]
        while remaining:
            remaining = plan_remaining(remaining, rows)

    def plan_remaining(remaining, rows):
        nonlocal directory
        pending = {}
        with owner.setup():
            for c in remaining:
                info = local_store.progress_info(product(c))
                decoded[c] = _decoded_space(info)
                if not reading and not info.complete:
                    pending[c] = paths[c]
        if pending and directory is None:
            tasks = (*local.kernel_tasks(), "read-emissions")
            if runs._map_settings(settings)[0]:
                tasks += ("map",)
            directory = prepare(tasks, budget, timeout_s=timeout_s)["directory"]

        def price(plans, previous, room):
            widths = [w for plan in plans.values() for w in plan.widths]

            def shared(proposed):
                return max((_footprint(plan, n, proposed, decoded[c]) for c, plan in plans.items()), default=0)

            minimum = rows
            if previous is not None and previous.required and not minimum.covers(*previous.required):
                minimum = minimum.merged(previous.required)
            available = _block_room(minimum, n, widths, budget.cpus, room, shared)
            mandatory = peak = 0
            for c in remaining:
                space = unit = decoded[c]
                if c in plans:
                    plan = plans[c]
                    fixed = _footprint(plan, n, available, space)
                    unit = fixed + _space(n, plan.peak, available)[0]
                    space = fixed + _team_space(budget.cpus, n, plan.peak, available)
                mandatory = max(mandatory, unit)
                peak = max(peak, space)
            return (available, widths, peak), mandatory

        with _plans(owner, state, pending, target_cm, price, settings=settings, rate=rate if pending else None,
                    pilot=pilot if pending else None) as inputs:
            plans, working, previous, (available, widths, peak) = inputs
            return dispatch(remaining, plans, working, previous, available, widths, peak)

    def dispatch(remaining, plans, working, previous, rows, widths, peak):
        order = list(_largest_first((c for c in remaining if c in plans), lambda c: plans[c].sites))
        order.extend(_largest_first((c for c in remaining if c not in plans), decoded.__getitem__))
        larger, repriced = None, []
        with (_operators(budget, timeout_s, directory, n, widths, peak, rows=rows, cancelled=cancelled,
                         owner=owner) as execute,
              _workload(budget, 1, budget.capacity, timeout_s, cancelled=cancelled, group=owner) as client,
              ExitStack() as tasks):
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
            waiting = {}
            inflight = {}
            made_progress = False
            while todo or deferred or inflight:
                while not larger and todo and len(inflight) < width:
                    c = todo.popleft()
                    fut = pool.submit(one, c, execute, rows, block_pool, sample_pool, width, plans, working, previous,
                                      wait_started=waiting.get(c))
                    inflight[fut] = c
                if not inflight:
                    if larger or not deferred:
                        break
                    if not made_progress:
                        sleep(min(.05, timeout_s/4))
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
                        ready = fut.result()
                        if ready is None:
                            repriced.append(c)
                        else:
                            results[c] = ready
                        made_progress = True
                    except runs._WriterBusy as peer:
                        peer.defer(waiting, c, timeout_s)
                        deferred.append(c)
                    except local.LargerPanel as need:
                        larger = need.required.merged(larger)
        if larger:
            raise larger.request()
        return repriced

    directory = pilot = None
    with ExitStack() as stack:
        if not reading:
            runs._record_code(home, stage, state["code"][stage], timeout_s, writers=stack)
        owner = stack.enter_context(_workload(budget, budget.cpus, budget.capacity, timeout_s, cancelled=cancelled))
        # The automatic pilot binds the included chromosomes.
        if not reading and family[2] is not None and state["code"]["relatedness"] == _revision():
            pilot = home / "relatedness" / "pilot", (family[0], None, family[2])
        _sized(batch, initial=_BLOCK_ROOM)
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
