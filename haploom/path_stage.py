"""Admit assembly on the actual discovery, working-map and observation products.

Each active chromosome owns one budget slot and a single checkpoint writer.
The sample map lends that slot to its first job and borrows additional slots
from the same node only for the current operation. Simultaneous chromosomes
share sample and block pools. A blocked publisher holds no slots while waiting.
"""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from functools import partial
from time import monotonic, sleep

import numpy as np

from . import chromosome, family_stage, kernels, local, local_stage, local_store, path_store, quality, records, runs
from .resources import _ordered, _workers, _workload


def _founder_view(fit, reader, width, jobs):
    """Read every retained site once, including non-discovery sites for refit."""
    n, length = len(fit.samples), len(fit.kept)
    log_gl = np.empty((n, length, 3))
    background = np.empty_like(log_gl)
    observed = np.empty((n, length), bool)
    depth = np.empty((n, length), np.int64)
    skew = np.empty((n, length))
    swapped = np.empty(length, bool)
    active = fit.clean[:, None] > 0.

    def fill(start):
        stop = min(length, start + width)
        tile = fit.tile(reader, start, stop, ordered=True)
        skew[:, start:stop] = tile.heterozygote_skew
        swapped[start:stop] = tile.coding < 0
        log_gl[:, start:stop] = tile.founder
        background[:, start:stop] = tile.background
        observed[:, start:stop] = tile.observed & active
        tile.ad.sum(axis=2, dtype=np.int64, out=depth[:, start:stop])

    for _ in jobs(fill, range(0, length, width)):
        pass
    return log_gl, background, observed, depth, skew, swapped


@contextmanager
def _inputs(client, row, working, panels_path, local_key, n, span, prior, rows, feedback):
    """Size the component calculation using the actual panel cardinalities.

    A compact panel can correspond to a large diploid grid. Keep the first
    decode only when this chromosome can still finish after peers drain.
    Otherwise release it and admit the entire calculation atomically.
    A pressure retry rereads the small fit, never observations or inference.
    """
    with client.setup():
        index, samples, length = records.index_plan(row[0])
        if samples != n:
            raise ValueError("missing or incompatible assembly observations")
        base = (index + quality.resident(n, length, span) + 100*length +
                local_stage._workspace(panels_path, local_key))

    def load():
        fit, gaps = local_stage._evidence(row, working)
        with client.expand(client.maximum, 2 << 20) as threads:
            panels = local_store.read_panels(panels_path, local_key, threads=threads)
        return fit, gaps, panels

    with client.setup(workspace=base, retain=base):
        loaded = load()
        size = len(loaded[0].kept)
        widest = max((len(b.selected.calls) for b in loaded[2].blocks
                      if b.selected is not None), default=0)
        # Leave space for an extra path before a wider nomination needs
        # to return the grant and request a larger reservation.
        rows = max(rows, widest+1)
        shared, scratch, longest = chromosome.workspace(
            loaded[2], n, size, loaded[1], row_room=rows if feedback else None, path_room=rows)
        # The owner's slot can host an ordinary assembly task or a
        # local fit. One sample lane is already in that fit's workspace.
        selection = local_stage._space(n, longest, rows) if longest else (0, 0)
        # Two dosage triples, signed contrast, mask and depth per cell.
        # The assembly plan separately charges prepared views and outputs.
        fixed = 65*n*size + 9*size + (2 << 20) + prior.decoded_bytes
        width = quality._width(n, client.limit - base - fixed)
        tile = (2 << 20) + 384*n*min(width, size)
        work = fixed + max(tile, shared + max(scratch, selection[0]))

    held = base
    if not client.fits_after_drain(work):
        del loaded
        client.retired(base)
        held = 0
    try:
        with client.setup(workspace=work + base - held):
            if not held:
                loaded = load()
            yield (*loaded, index, width, tile, scratch, rows, selection)
    finally:
        if held:
            client.retired(held)


def _summary(result, reused, prior):
    return dict(reused=reused, components=len(result.components), segments=len(result.segments),
                sites=sum(len(c.indices) for c in result.components), components_reused=prior)


def _fit(client, teams, progress, row, working, local_input, span, n, outlier, options, *, rows):
    """One fully charged attempt. Only the outer writer survives a replan."""
    rounds = options["feedback_rounds"]
    prior = progress.snapshot
    with _inputs(client, row, working, *local_input, n, span, prior, rows, rounds) as loaded:
        fit, gaps, panels, index, width, tile, scratch, room, (_, inner) = loaded
        samples, blocks = teams

        def jobs(size):
            return partial(_ordered, samples, client, scratch=size, owner_bytes=size)

        selection_maps = None
        if blocks is not None:
            selection_maps = (
                partial(local_stage._ordered_blocks, blocks, client, partial(local_stage._space, n, rows=room),
                        width=lambda item: len(item[1].indices)),
                partial(local_stage._samples, client, samples, inner))

        with records.observation_reader(*row[:2], index_bytes=index) as reader:
            gl, q, seen, depth, skew, swapped = _founder_view(fit, reader, width, jobs(tile))
        try:
            result = chromosome.assemble(
                gl, q, seen, fit.positions_bp[fit.kept], gaps, panels, depth=depth, outlier=outlier,
                heterozygote_skew=skew, swapped=swapped,
                sharing=fit.sharing if options["read_classes"] > 1 else None,
                feedback_rounds=rounds, map_work=jobs(scratch), progress=progress, row_room=room,
                selection_maps=selection_maps)
        except local.LargerPanel:
            # Reselection reports demand after draining its ordered map.
            # Keep new commits, but release every decoded array before
            # _sized asks the controller for the next reservation.
            progress.reload()
            raise
        progress.finish(result)
        return _summary(result, False, prior.components)


def _assemble(client, teams, job, row, working, local_input, span, n, outlier, options):
    path, key = job
    with ExitStack() as handles:
        with client.setup():
            # The writer takes a nonblocking lock. Only a successful claim
            # permits a panel decode. The progress reader is lazy until the
            # reservation includes its recovered components.
            prior = path_store.info(path, key)
            if not prior.complete:
                try:
                    progress = handles.enter_context(path_store.writing(path, key))
                except BlockingIOError:
                    return None
                # A concurrent publisher may have finished before acquisition.
                prior = progress.snapshot
        if prior.complete:
            # The same index and array reservation applies to a partial prefix.
            decoded = prior.decoded_bytes + (2 << 20)
            with client.setup(client.maximum, workspace=decoded,
                              extra_slot_bytes=2 << 20) as threads:
                return _summary(path_store.read(path, key, threads=threads), True, prior.components)

        return local_stage._sized(_fit, client, teams, progress, row, working, local_input,
                                  span, n, outlier, options)


def _collect(pool, work, names, timeout, budget):
    """A writer collision defers only its chromosome, including on one lane."""
    active = {pool.submit(work, name): name for name in names}
    blocked, deadlines, results = [], {}, {}
    while active or blocked:
        pause = .05 if blocked else timeout
        if active:
            done, _ = wait(active, timeout=pause, return_when=FIRST_COMPLETED)
            if not done and budget.progress_snapshot()[1] >= timeout:
                raise TimeoutError("assembly worker made no progress")
        else:
            sleep(min(pause, timeout))
            done = ()
        now = monotonic()
        for name in blocked:
            if now >= deadlines[name]:
                raise TimeoutError(f"another writer still owns assembly for {name!r}")
            active[pool.submit(work, name)] = name
        blocked.clear()
        for future in done:
            name = active.pop(future)
            summary = future.result()
            if summary is None:
                deadlines.setdefault(name, now + timeout)
                blocked.append(name)
            else:
                results[name] = summary
    return results


def publish(home, state, names, *, budget, options, timeout_s=600, note=None, lanes=None):
    """Fit or reopen the named chromosomes, returning summaries in caller order.

    The run owner checks code and options and publishes reports. The family
    record supplies the adopted rate and the outlier probability. The same
    identity selects the stored local dictionaries and the assembly records.
    """
    if not names:
        return {}
    with family_stage._saved(home, budget, timeout_s, state=state) as (fit, family):
        rate = fit.rate
    del fit
    with _workload(budget, budget.cpus, budget.capacity, timeout_s) as owner:
        with owner.setup():
            settings, _, paths, _ = family_stage._inputs(home, state, None)
            jobs = {c: (path_store.path(home, state, c), path_store.key(state, c, family, options))
                    for c in names}
            local_input = {c: (local_stage._path(home, state, c) / "panels",
                               local_stage._key(state, c, family)) for c in names}
            order = list(local_stage._largest_first(names, lambda c: state["bounds"][c]))
            pending = any(not path_store.committed(*job) for job in jobs.values())
            with owner.file_capacity() as free:
                # Directory lock, component file, input stream and one
                # transient metadata reader for each active chromosome.
                if free < 4:
                    raise OSError("insufficient open file capacity for assembly")
                width = min(len(names), lanes or budget.cpus, budget.cpus, free // 4)
        working = None
        if pending:
            tasks = (*chromosome.kernel_tasks(), "read-emissions", "dosage-frequencies")
            if options["feedback_rounds"]:
                tasks += local.kernel_tasks()
            if runs._map_settings(settings)[0]:
                tasks += ("map",)
            kernels.prepare(tasks, budget, timeout_s=timeout_s)
            with owner.setup():
                retained, loading = runs._map_bytes(settings)
            with owner.setup(workspace=loading, retain=retained):
                working = rate.working_map(runs._map(settings))

        def one(name):
            start = monotonic()
            with _workload(budget, budget.cpus, budget.capacity-owner.held, timeout_s) as client:
                result = _assemble(client, teams, jobs[name], paths[name], working, local_input[name],
                                   state["bounds"][name], len(state["samples"]), family[1], options)
            if note is not None and result is not None:
                note.event("assembly", contig=name, state="reused" if result["reused"] else "complete",
                           wall_seconds=monotonic()-start, identity=jobs[name][1], **result)
            return result

        with ExitStack() as stack:
            def pool(name, slots):
                return stack.enter_context(_workers(owner, ThreadPoolExecutor(slots, thread_name_prefix=name)))

            # Never let block owners wait on their own executor. Work
            # flows from contigs to blocks to disjoint sample slices.
            nested = pending and options["feedback_rounds"] and budget.cpus > 1
            teams = pool("path-sample", budget.cpus), pool("path-block", budget.cpus) if nested else None
            results = _collect(pool("path-contig", width), one, order, timeout_s, budget)
    return {c: results[c] for c in names}
