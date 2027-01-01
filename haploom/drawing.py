"""Bounded chromosome and read generation sharing Haploom's node budget."""

import multiprocessing as mp
import os
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from pathlib import Path
from time import monotonic

import numpy as np

from . import draw_workers
from ._arrays import largest_first
from .resources import LargerDraw, _headroom, _limits, _positive, _workers, _workload
from .sites import _SCALES_BP, _SIGMAS
from .structure import _settings
from .truth import _CODEC_BYTES, compression_lanes


def _tail(mean):
    """Workspace for a count with variance at most its mean, as for per_mb."""
    return int(mean + 8 * np.sqrt(mean) + 32) if mean else 0


def _mutation_limit(plan, sites):
    # Inheritance correlates relatives. Bound each transmitted copy by
    # the union over its ancestral meioses, including hidden people.
    expected = sites * min(1., plan.generations * plan.mutation_rate)
    return 2 * len(plan.offspring) * min(sites, _tail(expected))


def _order_boundaries(plan, contig):
    """Account for physical order and unlinked switches even on flat maps."""
    options = plan.structures[contig]
    enabled, params = _settings(options)
    if not enabled:
        return 0
    if options["variants"]:
        return sum(3 if v["kind"] == "moved" else 2 for v in options["variants"]
                   if v["kind"] not in ("duplication", "deletion"))
    rate = params["misorder_rate_per_mb"] + params["small_inversion_rate_per_mb"]
    return 3 * _tail(params["inversion_rate"] + rate * plan.extents[contig] / 1e6)


def _genealogy_limit(plan, contig):
    """Plan cut and path intervals, whose count need not follow marker count."""
    if plan.source["kind"] == "file":
        return 0
    pops = plan.source["populations"].values()
    sources = len(plan.populations)
    # Even before the last split there are at most H+1 ancestral lines.
    # After it the expected tree length is at most 4 Ne times harmonic H.
    age = max(p.get("split_generations") or 0 for p in pops)
    root_size = next(p["size"] for p in pops if not p.get("parent"))
    tree = (sources + 1) * age + 4 * root_size * (1 + np.log(sources))
    # Cuts are correlated. Allow extra capacity and check realized growth
    # inside the walk, without truncating the genealogy.
    span = plan.spans[contig]
    cuts = int(3 * tree * span) + _tail(2 * len(plan.founders) * plan.stock_age * span)
    return 64 + cuts + _order_boundaries(plan, contig)


def _space(plan, contig, length, *, collapsed=0):
    """Return planned live chromosome and extra concurrent read-row costs in bytes.

    A chromosome stays charged through synchronous delivery. Space includes
    the material, diploids, optional injected alleles and losses, AD, worker
    transfers and one ready reader. Linear scratch allowances include typed
    array temporaries on both sides of a conversion. These are estimates for
    admission, not limits on a random number of tree changes or crossovers.
    """
    n, m = len(plan.observed), len(plan.reads.rows)
    sources, people = len(plan.populations), len(plan.individuals)
    # Two int32 AD channels, two biological alleles, presence, duplicate
    # bases, mutation/injection flags and a possible donor copy of the input.
    # A file panel may hold two 64-bit masses plus comparison scratch.
    # Account for that peak without keeping it alive during readout.
    template = plan.template_bytes.get(contig, 0)
    # Two int64 endpoints per site per reusable long-read window.
    bounds = 16*len(plan.reads.shared_radii)
    shared = length * (max(template, 8 * n + 12 * m + 4 * sources) + 96 + bounds)
    # The generating axis can be much denser than the sampled markers.
    # Its int64 knots, intervals, float64 output and long-double scan
    # buffers coexist during construction before either read path starts.
    curve = plan.genetic_map._curves.get(contig)
    if curve is not None:
        shared += 64 * (len(curve.knots) + 2)
    # Inputs and compact paths for the private pedigree, including labels,
    # two parental tracks, event arrays and array/list object overheads.
    paths = 4096 * (people + plan.stock_size) + 1024 * sources
    paths += int(128 * (people + plan.stock_size) * (plan.stock_age + plan.generations) * plan.spans[contig])
    paths += 16 * _mutation_limit(plan, length)  # retained and packed int64 marker IDs
    # Tree intervals, split indices and the competing exponential clocks.
    profile = (192 + sources) * _genealogy_limit(plan, contig)
    bp = plan.extents[contig]
    if plan.sites.get("profile") == "cascade":
        sigmas = plan.sites.get("sigmas", _SIGMAS)
        width = next((w for w, s in zip(_SCALES_BP, sigmas, strict=True) if s), None)
        cells = 1 + (bp // width if width else 0)
        fraction = float(plan.sites.get("masked_fraction", .1))
        masks = _tail(-np.log1p(-fraction) * bp / float(plan.sites.get("masked_mean_bp", 6000)))
        profile += 128 * (cells + 2 * masks)
    options = plan.structures[contig]
    active, p = _settings(options)
    if active:
        candidates = p["inversion_rate"] + bp / 1e6 * sum(v for k, v in p.items() if k.endswith("_per_mb"))
        variants = len(options["variants"]) or _tail(candidates)
        paths += variants * (512 + 4 * sources + 2 * n)
        # Up to two gametes per person, both source and founder paths,
        # switch coordinates, then the packed arrays for truth.
        paths += 160 * (people + plan.stock_size) * _order_boundaries(plan, contig)
        count = _tail(bp * p["collapsed_fraction"] / p["collapsed_mean_bp"])
        collapsed = max(collapsed, count)
        paths += collapsed * (160 + 2 * sources + m)
    # Window lookups, incidence, genotype, count, rate and random scratch.
    scratch = 512 * length + 32 * collapsed + (2 << 20)
    if plan.reads.model.exogenous_read_share:
        scratch += 12 << 20  # clipped fragment tile plus Poisson quantile scratch
    return shared + paths + profile + scratch, scratch


def _reservation(plan, name):
    length = plan.markers[name]
    if "per_mb" in plan.sites:
        # A finite clock gives a sum of Bernoulli draws. Its variance is
        # bounded by the mean. Allow for upper-tail sites and their share of
        # additional spurious sites. Recheck actual allocation before dense rows.
        scale = float(1 - plan.sites.get("spurious_fraction", 0))
        length = min(plan.lengths[name], int(length + (8 * np.sqrt(length * scale) + 32) / scale))
    return _space(plan, name, length)


def _contig_order(plan, names):
    """Order pending contigs descending by marker count, preserving configured order on ties."""
    return largest_first(names, plan.markers.__getitem__)


def _draw_rows(state, first, end):
    # Accumulate in int64. The published AD axis has the BCF int32 range.
    ad = state.observations.ad
    buffer = np.empty(ad.shape[1:], np.int64)
    for row in range(first, end):
        state.reads.row(row, buffer)
        if buffer.size and buffer.max() > np.iinfo(np.int32).max:
            raise ValueError("generated allele depth exceeds the int32 observation range")
        ad[row] = buffer


@dataclass
class _Active:
    state: object
    held: int
    scratch: int
    start: int = 0
    inflight: int = 0
    pieces: int = 0


@dataclass
class _Progress:
    """One writer per chromosome. Only completed biological units renew its wait."""

    counts: object
    index: int
    seen: int = 0

    def __call__(self):
        self.counts[self.index] += 1

    def advanced(self):
        current = self.counts[self.index]
        changed = current != self.seen
        self.seen = current
        return changed


def _body_parts(samples, sites, maximum):
    cells = samples*sites
    return min(maximum, sites, cells >> 20) if cells >= 4 << 20 else 0


def _schedule(client, plan, todo, pool, emit, directory=None, parts=None, counters=None):
    """Share spare slots across every ready sample range and chromosome."""
    ready, pending = deque(), {}
    in_use = {}
    n = len(plan.samples)
    submitted = preparing = 0
    if counters is None:
        counts = [0]*len(plan.contigs)
        counters = [_Progress(counts, i) for i in range(len(counts))]
    progress = dict(zip(plan.contigs, counters, strict=True))
    retries, extra_slots = {}, {}
    waiting_since = monotonic()
    while todo or pending or ready:
        now = monotonic()
        for work, (name, size, reuse, phase, due) in pending.items():
            if phase == "prepare" and progress[name].advanced():
                pending[work] = name, size, reuse, phase, now + client.timeout
                client.progress()
            elif now >= due and not work.done():
                raise TimeoutError(f"simulator exceeded the current task deadline during {phase} of {name}")
        # Count preparing and ready chromosomes together. Leave one reader's
        # reserved workspace, so it can drain without another allocation.
        while client.cpus < client.maximum:
            item = None
            if todo and len(in_use) + preparing < client.maximum:
                name = todo[0]
                held, scratch = _reservation(plan, name)
                if directory is not None:
                    held *= 2  # producer and its brief copy to mapped buffers
                held = retries.get(name, held)
                if held > client.limit:
                    raise MemoryError(f"{name} requires an estimated {held} bytes before generation")
                if client.take(held):
                    todo.popleft()
                    if directory is None:
                        job = pool.submit(plan._prepare, name, held, progress=progress[name])
                    else:
                        path = directory / str(submitted)
                        # One additional lane per ~16M cells up to the
                        # measured four-lane team, leaving a slot for each
                        # waiting producer. Projection shares the input,
                        # output and the reserved temporary array space.
                        lanes = 1
                        cells = n * plan.markers[name]
                        available = client.maximum - client.cpus - len(todo)
                        while lanes <= min(3, cells >> 24, available) and client.borrow_idle(0):
                            lanes += 1
                        job = pool.submit(draw_workers.prepare, path, name, held // 2, lanes)
                        extra_slots[job] = lanes - 1, 0
                    submitted += 1
                    preparing += 1
                    item = (job, name, held, False, "prepare")
            if item is None and ready:
                name = ready[0]
                block = in_use[name]
                reuse = block.inflight == 0
                if client.take(block.scratch, reuse=reuse):
                    start = block.start
                    ready.popleft()
                    if block.pieces:
                        phase = "encode"
                        block.start += 1
                        job = pool.submit(draw_workers.encode, block.state, int(parts[name].name), start, block.pieces)
                    else:
                        # Divide the team's read batches among the active
                        # contigs. One long contig can use the entire team.
                        phase = "read"
                        # Bound each job to about 2 MiB of AD or one row.
                        # A long contig can then absorb idle CPUs even
                        # after shorter ones have finished reading.
                        sites = len(block.state.observations.positions_bp) if directory is None else block.state.sites
                        minimum = max(1, n // (16 * client.maximum))
                        target = min(n * len(in_use) // (4 * client.maximum), (1 << 18) // max(1, sites))
                        batch = max(minimum, target)  # O(team size) packet decodes per contig
                        block.start = min(n, start + batch)
                        work = _draw_rows if directory is None else draw_workers.draw
                        job = pool.submit(work, block.state, start, block.start)
                    if block.start < (block.pieces or n):
                        ready.append(name)
                    block.inflight += 1
                    item = (job, name, block.scratch, reuse, phase)
            if item is None:
                break
            job, *record = item
            pending[job] = (*record, monotonic() + client.timeout)
            del item, job

        if not pending:
            client.wait(waiting_since + client.timeout)
            continue
        deadline = min(task[-1] for task in pending.values())
        delay = max(0., deadline - monotonic())
        if preparing:
            delay = min(delay, .5, client.timeout/4)
        # A peer can return slots or finish its turn before any of our
        # futures finish. Recheck only when a waiting job could use one.
        if client.cpus < client.maximum and (ready or todo and len(in_use) + preparing < client.maximum):
            delay = min(.01, delay)
        done, _ = wait(pending, timeout=delay, return_when=FIRST_COMPLETED)
        if not done:
            continue  # Each preparation renews only its own deadline.
        for future in done:
            name, size, reuse, phase, _ = pending.pop(future)
            result = None
            if phase == "prepare":
                preparing -= 1
            helpers, space = extra_slots.pop(future, (0, 0))
            if helpers:
                client.release(helpers*space, slots=helpers)
            try:
                result = future.result()
            except LargerDraw:
                # Restart from the same scientific streams. Every retry
                # doubles the reservation up to the available grant.
                limit = client.limit - (client.maximum * client.worker_bytes if directory is not None else 0)
                if phase != "prepare" or size >= limit:
                    raise
                client.release(size)
                retries[name] = min(limit, 2 * size)
                todo.appendleft(name)
                continue
            if directory is not None and phase in ("prepare", "read"):
                client.worker_ready(result.pid if phase == "prepare" else result)
            if phase == "prepare":
                state = result
                sites = len(state.observations.positions_bp) if directory is None else state.sites
                collapsed = state.collapsed_count if directory is None else state.collapsed
                block = _Active(state, size, _space(plan, name, sites, collapsed=collapsed)[1])
                in_use[name] = block
                ready.appendleft(name)
                client.release(size, keep=True)
                if directory is not None:
                    # The producing process returned only a descriptor.
                    # Retain the mapped state and one reader's scratch, but
                    # release the temporary copy charged for preparation.
                    client.retired(size // 2)
                    block.held -= size // 2
                del state
            else:
                block = in_use[name]
                if phase != "save":
                    block.inflight -= 1
                if block.start == (block.pieces or n) and not block.inflight:
                    if parts is not None and phase == "read":
                        # With millions of AD cells, writing one body per
                        # chromosome left most of a node idle for seconds.
                        # Keep short saves together. For longer saves aim
                        # for ~2 MiB of ordinary byte-depth data per job.
                        cells = n * block.state.sites
                        block.pieces = _body_parts(n, block.state.sites, client.maximum)
                        if block.pieces:
                            block.start = 0
                            block.inflight = 1  # the independent truth writer
                            block.scratch = 4 << 20  # 1 MiB tile, copy and compression buffers
                            ready.append(name)
                        helpers = 0
                        if block.pieces:
                            available = compression_lanes(cells)
                            while helpers < available and client.borrow_idle(_CODEC_BYTES):
                                helpers += 1
                        save = pool.submit(draw_workers.save, block.state, parts[name], block.pieces, helpers)
                        extra_slots[save] = helpers, _CODEC_BYTES
                        step = "encode" if block.pieces else "save"
                        pending[save] = (name, size, reuse, step, monotonic() + client.timeout)
                        continue
                    if phase == "encode":
                        job = pool.submit(draw_workers.commit, block.state, name, parts[name], block.pieces)
                        pending[job] = (name, size, reuse, "save", monotonic() + client.timeout)
                        continue
                    if phase == "save":
                        emit(name)
                    elif directory is None:
                        emit(name, *block.state.finish())
                    else:
                        emit(name, *block.state.finish(plan))
                    del in_use[name]
                    client.retired(block.held)
                client.release(size, reused=reuse)
            del block
        # Completed futures and their state must not outlive the reservation.
        del done, future, result
        waiting_since = monotonic()


def _distributed(plan, names, client, emit, parts, cache_directory):
    """Use processes when there is enough work and RAM to recover startup.

    Python effects in mixed libraries limited a 4–8 thread team to 1.5
    busy cores. For a short draw the measured ~1 s forkserver startup can
    exceed computation. The cost proxy counts each person as 1024 simple
    site operations, to include stream and crossover preparation.
    """
    work = len(plan.samples) * sum(plan.markers[c] + 1024 for c in names)
    if work < 1_000_000:
        return False
    costs = [_reservation(plan, name) for name in names]
    largest = 2 * max(full for full, _ in costs)
    # The pilot worker reached 170 MiB including libraries. Keep loaded
    # interpreters charged until termination, including while parked.
    maps = plan.genetic_map.storage_bytes
    positions = plan.sites.get("positions", ())
    listed = positions.nbytes if isinstance(positions, np.ndarray) else 48*len(positions or ())
    stock = sum(s.parents.nbytes for s in plan.stocks.stocks) if plan.stocks else 0
    # The warm interpreter, family and axis metadata stay resident.
    # Charge both the serialized and numerical forms of the map,
    # marker list and private pedigree at worker startup.
    interpreter = ((192 << 20) + 2*(maps + stock + listed) + 512*len(plan.populations)
                   + 2048*(len(plan.individuals) + len(plan.contigs)))
    # One prepared chromosome already feeds a team. Its charge includes
    # the first reader. Further readers need only their row scratch.
    # Preparation holds a second copy briefly, independently of reads.
    n = len(plan.samples)
    useful = max(n, 1)*len(names)
    if parts:
        useful = sum(max(n, 1+_body_parts(n, plan.markers[name], client.maximum)) for name in names)
    full = largest//2
    scratch = max(row for _, row in costs)
    maximum = min(client.maximum, useful, (client.limit-largest)//interpreter,
                  (client.limit-full+scratch)//(interpreter+scratch))
    if len(costs) > 1:
        # Overlap production of the next chromosome with reading the
        # current one. A second stage can at best double throughput,
        # so do not give up more than half the readers to achieve it.
        from heapq import nlargest

        second = nlargest(2, (held for held, _ in costs))[1]
        concurrent = (client.limit-largest-second)//interpreter
        if concurrent >= 2 and 2*concurrent >= maximum:
            maximum = min(maximum, concurrent)
    if maximum < 2:
        return False
    with client.node.mapped_files(reserve=largest, maximum=client.limit-maximum*interpreter) as grant:
        if grant is None:
            import warnings
            warnings.warn(f"cannot reserve {largest} scratch bytes for simulation, using threads", stacklevel=2)
            return False
        tmp, shared = grant
        maximum = min(maximum, 1+(shared-full)//scratch)
        with client.pool_capacity(maximum, interpreter, full, extra=scratch, minimum=largest,
                                  descriptors=(10, 2)) as width:
            if not width:
                return False
        held = width * interpreter
        try:
            # Mapped state stays under the shared scratch grant. Write the
            # truth and BCF parts on the destination filesystem, preserving
            # one publication owner and avoiding an extra truth copy.
            client.maximum = width
            client.limit = held + shared
            context = mp.get_context("forkserver")
            counts = context.RawArray("q", len(plan.contigs))
            counters = [_Progress(counts, i) for i in range(len(counts))]
            stage = TemporaryDirectory(dir=parts[names[0]].parent) if parts else nullcontext()
            with stage as output:
                args = plan, os.sched_getaffinity(0), cache_directory, counters, Path(output) if output else None
                with _workers(client, ProcessPoolExecutor(
                        width, mp_context=context, initializer=draw_workers.start, initargs=args)) as pool:
                    _schedule(client, plan, deque(names), pool, emit, tmp, parts, counters)
        finally:
            client.retire_pool(held)
    return True


def draw_contigs(plan, *, emit, cpus=1, memory_bytes=None, budget=None, contigs=None, timeout_s=600, _parts=None):
    """Deliver each requested contig exactly once in completion order.

    The callback owns one synchronous delivery. Account separately for
    retained arrays, shared inputs and interpreter and compiler overhead.
    The memory grant is for transient simulation work. A shared NodeBudget
    takes precedence over a larger call grant.
    """
    names = tuple(plan.contigs if contigs is None else contigs)
    if len(set(names)) != len(names) or set(names) - set(plan.contigs):
        raise ValueError("request distinct contigs from this experiment")
    ordered = _contig_order(plan, names)
    if memory_bytes is None:
        memory_bytes = budget.capacity if budget is not None else _headroom(tuple(_limits()))
    limit = _positive("memory_bytes", memory_bytes)
    with _workload(budget, cpus, limit, timeout_s) as client:
        if not ordered:
            return 0
        from .kernels import prepare, simulation_tasks

        report = prepare(simulation_tasks(plan, names), client.node, cpus=client.maximum,
                         memory_bytes=client.limit, timeout_s=client.timeout)
        if not _distributed(plan, ordered, client, emit, _parts, report["directory"]):
            with _workers(client, ThreadPoolExecutor(client.maximum, thread_name_prefix="simulation")) as pool:
                _schedule(client, plan, deque(ordered), pool, emit)
    return len(names)
