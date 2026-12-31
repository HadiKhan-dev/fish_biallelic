"""Bounded independent draws of one cross design. See docs/haploom.md."""

import multiprocessing as mp
import os
import pickle
import traceback
from dataclasses import dataclass
from itertools import chain, islice
from multiprocessing.connection import wait
from numbers import Integral
from time import monotonic

import numpy as np

from .cohorts import _plan
from .drawing import _draw_rows, _reservation
from .experiment import Experiment
from .kernels import _small_control, control_tasks, prepare, seed_cache, simulation_tasks
from .resources import LargerDraw, _positive, _workload
from .simulation import simulate_cross


def _draw_bytes(design):
    """Returned numerical arrays alone, before the first crossover."""
    f, length = len(design["founders"]), len(design["positions_bp"])
    if design.get("cohorts") is None:
        n, children = len(design["observed"]), len(design["offspring"])
    else:
        plan = _plan(design["founders"], design["cohorts"], design.get("offspring"), design.get("observed"))
        n, children = plan.observed, plan.children
    width = np.min_scalar_type(-2 * f).itemsize
    paths = 2 * (1 + width) * (f + children) * length
    return paths + 16 * n * length + 8 * (2 * length - 1) + 2 * children + np.dtype(np.intp).itemsize * n


def _batches(replicates, size):
    ids = iter(replicates)
    while batch := tuple(islice(ids, size)):
        if any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0 for i in batch):
            raise ValueError("replicate IDs must be nonnegative integers")
        yield tuple(map(int, batch))


@dataclass(frozen=True)
class _ExperimentSpec:
    """Only the inputs travel to workers. The supplied family belongs to its original ID."""

    options: dict
    contigs: tuple[str, ...]
    seed: int
    worker_bytes: int


def _contig(plan, name, worker_bytes, analyze, score):
    # The replicate already holds a CPU and the peak chromosome reservation.
    # Recheck the estimate because an explicit donor can become unobserved.
    size, _ = _reservation(plan, name)
    if size > worker_bytes:
        raise MemoryError(f"{name} needs an estimated {size} bytes in this replicate")
    try:
        state = plan._prepare(name, worker_bytes)
    except LargerDraw as error:
        # This draw already has the caller's entire per-worker allowance.
        error.add_note(f"replicate {plan.replicate}, {name} exceeded worker_bytes={worker_bytes}. "
                       "Increase the grant and repeat unreported IDs with the same seed.")
        raise
    _draw_rows(state, 0, len(plan.samples))
    obs, truth = state.finish()
    summary = score(analyze(obs), truth)
    # Even a one-element view can pin a whole chromosome. Detach it before
    # the next draw, including for inline delivery without an IPC transfer.
    return pickle.loads(pickle.dumps(summary, protocol=5))


def _one(design, replicate, analyze, score):
    if isinstance(design, _ExperimentSpec):
        plan = Experiment(design.options, contigs=design.contigs, replicate=replicate, realized_seed=design.seed)
        return {name: _contig(plan, name, design.worker_bytes, analyze, score) for name in plan.contigs}
    # Drop both dense records before beginning another replicate.
    obs, truth = simulate_cross(**design, replicate=replicate, threads=1)
    return score(analyze(obs), truth)


def _share(design, context):
    """Copy each contiguous NumPy buffer once for all worker processes."""
    buffers = []
    metadata = pickle.dumps(design, protocol=5, buffer_callback=buffers.append)
    shared = []
    for buffer in buffers:
        source = buffer.raw()
        area = context.RawArray("B", len(source))
        memoryview(area).cast("B")[:] = source
        shared.append(area)
    return metadata, shared


def _worker(channel, shared, analyze, score, affinity):
    with channel:
        # An older forkserver may have inherited a different CPU set.
        if affinity is not None and os.sched_getaffinity(0) != affinity:
            os.sched_setaffinity(0, affinity)
            if os.sched_getaffinity(0) != affinity:
                raise RuntimeError("worker could not adopt the caller's CPU affinity")
        metadata, arrays = shared
        buffers = (memoryview(a).cast("B").toreadonly() for a in arrays)
        design, tasks, directory = pickle.loads(metadata, buffers=buffers)
        seed_cache(tasks, directory=directory)
        while batch := channel.recv():
            try:
                summaries = []
                for i in batch:
                    # Detach even a small view of a large array now. Any
                    # serialization error belongs to this specific draw.
                    summaries.append(pickle.dumps(_one(design, i, analyze, score), protocol=5))
            except Exception:
                channel.send((i, traceback.format_exc()))
                return
            channel.send((None, summaries))
            del summaries


def _receive(ready, active, emit):
    # Check the entire ready set before releasing more work.
    replies = []
    for channel in ready:
        ids, _, _ = active[channel]
        try:
            failed, result = channel.recv()
        except EOFError as exc:
            raise RuntimeError(f"worker exited during batch starting at {ids[0]}") from exc
        if failed is not None:
            raise RuntimeError(f"replicate {failed} failed\n{result}")
        replies.append((ids, result))
    for ids, summaries in replies:
        for i, packet in zip(ids, summaries, strict=True):
            emit(i, pickle.loads(packet))
    return sum(len(ids) for ids, _ in replies)


def _parallel(batches, design, analyze, score, emit, client, slots, worker_bytes):
    # Each child retains one memory reservation until shutdown. An idle
    # child can resume using its own reservation after a fresh pressure check.
    context = mp.get_context("forkserver")
    with client.setup():
        shared = _share(design, context)
    affinity = os.sched_getaffinity(0)
    workers, idle, active = {}, [], {}
    timeout = client.timeout
    emitted = 0

    def start():
        parent, child = context.Pipe()
        try:
            with child:
                process = context.Process(target=_worker, args=(child, shared, analyze, score, affinity))
                process.start()
        except BaseException:
            parent.close()
            raise
        workers[parent] = process
        return parent

    def join(channel, deadline):
        process = workers[channel]
        process.join(max(0.0, deadline - monotonic()))
        if process.exitcode is None:
            raise TimeoutError("worker did not shut down")
        if process.exitcode:
            raise RuntimeError(f"worker exited with status {process.exitcode}")
        del workers[channel]
        process.close()
        client.retired(worker_bytes)

    def retire():
        channel = idle.pop()
        channel.send(())
        channel.close()
        join(channel, monotonic() + timeout)

    try:
        batch = None
        blocked = None
        while active or idle or batch != ():
            # Release a parked interpreter if a peer needs its memory.
            if idle and client.should_retire():
                retire()
            while len(active) < slots:
                if batch is None:
                    batch = next(batches, ())
                reuse = bool(idle)
                if not batch or not client.take(worker_bytes, reuse=reuse):
                    break
                channel = idle.pop() if idle else start()
                active[channel] = batch, monotonic() + timeout, reuse
                channel.send(batch)
                batch = blocked = None

            if batch == () and idle:
                # No further request will use a completed process. Let
                # other callers reclaim it even during a long final draw.
                for channel in idle:
                    channel.send(())
                    channel.close()
                deadline = monotonic() + timeout
                for channel in idle:
                    join(channel, deadline)
                idle.clear()

            if not active:
                if not batch:
                    break
                # Retry reuse after delivery before acting on low headroom.
                # Otherwise a one-worker limit would respawn every batch.
                if idle and client.short:
                    retire()
                    continue
                if blocked is None:
                    blocked = monotonic() + timeout
                client.wait(blocked)
                continue

            # Never let repeated completions hide an unresponsive process.
            oldest = next(iter(active))
            ids, deadline, _ = active[oldest]
            remaining = max(0.0, deadline - monotonic())
            ready = wait(active, timeout=min(0.01, remaining) if batch else remaining)
            if oldest not in ready and monotonic() >= deadline:
                raise TimeoutError(f"no reply for batch starting at replicate {ids[0]}")
            if ready:
                emitted += _receive(ready, active, emit)
                for channel in ready:
                    _, _, reused = active.pop(channel)
                    idle.append(channel)
                    client.release(worker_bytes, keep=True, reused=reused)

    except BaseException as error:
        # Keep the original failure. Give the whole group one bounded
        # shutdown interval even when a worker has stopped responding.
        for process in workers.values():
            if process.is_alive():
                try:
                    process.kill()
                except OSError as exc:
                    error.add_note(f"could not stop worker {process.pid}: {exc}")
        deadline = monotonic() + timeout
        for process in workers.values():
            if process.exitcode is None:
                process.join(max(0.0, deadline - monotonic()))
            if process.exitcode is None:
                client.abandon()
                error.add_note(f"worker {process.pid} still present after shutdown timeout")
        raise
    finally:
        for channel in workers:
            channel.close()
        for process in workers.values():
            if process.exitcode is not None:
                process.close()
    return emitted


def run_replicates(design, replicates, *, analyze, score, emit, cpus, memory_bytes, worker_bytes,
                   timeout_s, batch_size=1, budget=None):
    """Analyze independent draws and call emit(replicate, summary) in the caller.

    Supply simulate_cross keywords except replicate and threads, or an
    Experiment whose realized seed and ordered design will be reused.
    Every ID requests one draw, even if repeated. analyze gets only
    Observations. score receives its answer and the corresponding truth,
    returning a compact, picklable summary. An explicit cross uses CrossTruth.
    An Experiment draws a fresh family per ID and scores each chromosome
    against SimulationTruth, emitting one {contig: summary} dictionary.
    Delivery order is unspecified. Return the number of successful emissions.

    Grant one CPU and worker_bytes of the available memory_bytes per slot.
    Include runtime, inputs, scratch, variable events and batched summaries
    in this estimate. For Experiment include the new plan and the largest
    chromosome, as each worker streams one chromosome at a time. A draw
    that exceeds the full per-worker allowance interrupts delivery. To
    resume, increase worker_bytes and submit only IDs still to emit. One slot
    runs inline. Multiple slots use forkserver workers. timeout_s bounds
    waiting for silent batches and worker
    shutdown, excluding setup and time in caller or transfer code.
    A shared NodeBudget limits this call and any simultaneous painting.
    Its resident reserve covers the caller and shared design copies.
    """
    native = isinstance(design, Experiment)
    if not native and ("replicate" in design or "threads" in design):
        raise ValueError("use the ID stream and CPU grant instead of replicate and threads")
    batch_size = _positive("batch_size", batch_size)
    limit = _positive("memory_bytes", memory_bytes)
    worker_bytes = _positive("worker_bytes", worker_bytes)
    with _workload(budget, cpus, limit, timeout_s) as client:
        if native:
            with client.setup():
                minimum = max(_reservation(design, name)[0] for name in design.contigs)
        elif design.get("cohorts") is None:
            minimum = _draw_bytes(design)
        else:
            # Check sizes and library declarations under the shared CPU grant.
            with client.setup():
                minimum = _draw_bytes(design)
        if worker_bytes < minimum:
            if native:
                raise MemoryError(f"worker_bytes must cover the largest estimated chromosome ({minimum} bytes)")
            raise MemoryError("worker_bytes cannot hold even the fixed draw arrays")
        slots = min(client.maximum, client.limit // worker_bytes)
        if not slots:
            raise MemoryError("no worker fits the memory grant")
        batches = _batches(replicates, batch_size)
        first = next(batches, ())
        if not first:
            return 0
        batches = chain((first,), batches)
        # Tiny explicit controls use no native calls. Their first request
        # must hold the slot through the draw, including its result delivery.
        if not native and design.get("cohorts") is None and _small_control(design, len(design["offspring"])):
            tasks = ()
        else:
            with client.setup():
                tasks = simulation_tasks(design, replicates=True) if native else control_tasks(design)
        report = prepare(tasks, client.node, cpus=client.maximum, memory_bytes=client.limit, timeout_s=client.timeout)
        if native:
            design = _ExperimentSpec(design.options, design.contigs, design.seed, worker_bytes)
        if slots > 1:
            packet = design, tasks, report.get("directory")
            return _parallel(batches, packet, analyze, score, emit, client, slots, worker_bytes)

        # One slot can run inline without another interpreter or any transfer.
        emitted = 0
        for batch in batches:
            deadline = monotonic() + client.timeout
            while not client.take(worker_bytes):
                client.wait(deadline)
            for i in batch:
                emit(i, _one(design, i, analyze, score))
                emitted += 1
            client.release(worker_bytes)
        return emitted
