"""Admit assembly on the actual discovery, working-map and observation products.

Each active chromosome owns one budget slot and a single checkpoint writer.
The sample map lends that slot to its first job and borrows additional slots
from the same node only for the current operation. Simultaneous chromosomes
share sample and block pools. A blocked publisher holds no slots while waiting.
"""

from bisect import bisect_right
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from itertools import batched
from operator import length_hint
from queue import Empty, SimpleQueue
from time import monotonic

import numpy as np

from . import chromosome, family_stage, kernels, local, local_stage, local_store, path_store, quality, records, runs
from .read_overlap import cell_depth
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
        depth[:, start:stop] = cell_depth(tile.ad)

    for _ in jobs(fill, range(0, length, width)):
        pass
    return log_gl, background, observed, depth, skew, swapped


@contextmanager
def _inputs(client, row, working, panels_path, local_key, n, span, progress, rows, feedback, mesh, jobs):
    """Size the component calculation using the actual panel cardinalities.

    A compact panel can correspond to a large diploid grid. Keep the first
    decode only when this chromosome can still finish after peers drain.
    Otherwise release it and admit the entire calculation atomically.
    A pressure retry rereads the small fit, never observations or inference.
    """
    from . import path_mesh

    with client.setup():
        index, samples, length = records.index_plan(row[0])
        if samples != n:
            raise ValueError("missing or incompatible assembly observations")
        # At most one int64 bin start per site. Array headers, the final
        # stop and map entries fit the existing 64 KiB per local block.
        base = (index + quality.resident(n, length, span) + 100*length +
                local_stage._workspace(panels_path, local_key) + 8*length)

    lane = 2 << 20

    def load():
        fit, gaps = local_stage._evidence(row, working)
        with client.expand(client.maximum, lane) as threads:
            panels = local_store.read_panels(panels_path, local_key, threads=threads)
        cuts = chromosome.partition(panels, gaps, map_work=jobs(lane))
        return fit, gaps, panels, cuts

    # Decode and partition in succession. On a pressure reload the
    # already admitted observation tile also covers this first lane.
    with client.setup(workspace=base + lane, retain=base):
        loaded = load()
        size = len(loaded[0].kept)
        count = len(loaded[2].blocks)
        widest = max((len(b.selected.calls) for b in loaded[2].blocks
                      if b.selected is not None), default=0)
        # Size the owner together with its first sample or block lane.
        fixed = 65*n*size + 9*size + (2 << 20) + progress.snapshot.decoded_bytes + progress.buffer
        width = quality._width(n, client.limit - base - fixed)
        tile = (2 << 20) + 384*n*min(width, size)

        def estimate(room):
            shared, scratch, longest, reuse = chromosome.workspace(
                loaded[2], n, size, loaded[1], row_room=room if feedback else None, path_room=room.rows,
                partitioning=loaded[3])
            selection = local_stage._space(n, longest, room) if longest else (0, 0)
            active = shared + max(scratch, selection[0])
            work = max(tile, active + max(0, mesh-reuse))
            return fixed + work, scratch, selection, reuse + work - active

        # Grow stored candidates independently of the active pair
        # grid. Both costs are monotone. Keep all required slots and
        # admit only the optional growth that fits beside the data.
        request = local.PanelRoom.limits(rows)
        live = max(widest+1, progress.required.rows)
        archive = max(live, progress.required.archive)

        def capacity(extra):
            return local.PanelRoom(max(live, min(request.rows, live+extra)),
                                   max(archive, min(request.archive, archive+extra)))

        slack = max(0, request.rows-live, request.archive-archive)
        room = capacity(slack)
        work, scratch, selection, available = estimate(room)
        if work + base > client.limit and slack:
            extra = bisect_right(range(1, slack+1), client.limit-base,
                                 key=lambda k: estimate(capacity(k))[0])
            room = capacity(extra)
            work, scratch, selection, available = estimate(room)

    held = base
    if not client.fits_after_drain(work):
        del loaded
        client.retired(base)
        held = 0
    try:
        # The opening quota and one extra growth rung can use slack.
        # Only an actual measured demand is mandatory on readmission.
        target = max(2*mesh, path_mesh.initial(n, count, room.rows))
        request = work + base - held
        before = client.held
        with client.setup(workspace=request, optional=max(0, target-available)):
            limit = min(target, available + client.held-before-request)
            if not held:
                loaded = load()
            yield (*loaded, index, width, tile, scratch, room, selection, max(mesh, limit))
    finally:
        if held:
            client.retired(held)


def _summary(result, reused, prior):
    return dict(reused=reused, components=len(result.components), segments=len(result.segments),
                sites=sum(len(c.indices) for c in result.components), components_reused=prior)


def _assist(samples, client, scratch, running, fn, items):
    """A running sibling lends its own slot and can borrow idle sample lanes.

    Charge before materializing a wave. Preserve input order and discard
    its outputs before advancing the source of the next wave.
    """
    # Only the scheduling share changes when peers start or finish.
    # A serial pass still reports each completed wave to the caller.
    share = -(-client.maximum // len(running))
    width = min(length_hint(items, share), share)
    borrow = samples is not None and width > 1 and client.cpus < client.maximum
    lease = client.expand(width, scratch) if borrow else nullcontext(1)
    with lease as lanes:
        for group in batched(items, lanes):
            client.check()
            pending = []
            try:
                for j in range(1, len(group)):
                    pending.append(samples.submit(fn, group[j]))
                yield fn(group[0])
                yield from (client.result(future) for future in pending)
            except BaseException as error:
                client.drain(pending, error)
                raise
            del pending, group
            local_stage._advance()


def _batches(samples, blocks, client, scratch, limit):
    """Disjoint parents can submit sample work only to an independent pool."""
    cost = scratch + limit
    owners = blocks if blocks is not None else samples
    running = set()

    def outer(fn, items):
        from . import path_hierarchy, path_workers

        if isinstance(fn, path_hierarchy.Level):
            results = path_workers.parents(fn, items, client, scratch, limit)
            if results is not None:
                return results

        def merge(item):
            key = object()
            running.add(key)
            try:
                return fn(item)
            finally:
                running.remove(key)

        # Parent outputs live in the shared reservation. A finished
        # sibling can release its slot before an earlier one returns.
        return local_stage._ordered_blocks(owners, client, lambda size: (size, 0),
                                           merge, items, width=lambda item: cost)

    outer.workers = client.maximum
    extra = samples if blocks is not None else None
    outer.samples = partial(_assist, extra, client, scratch, running)
    outer.samples.workers = client.maximum if extra is not None else 1
    return outer


@contextmanager
def selection_team(client, teams, selection, blocks, n, rows):
    """Use the charged block slots through all live rounds in a component.

    One block lends its turn to a local interpreter or uses the shared
    sample lanes in its own process. The same local release receives the
    same observations and starts in either placement.
    """
    samples, pool = teams
    owner, inner = selection
    widths = [len(b.indices) for b in blocks]
    with local_stage._operators(client.node, client.timeout, None, n, widths, owner,
                                rows=rows, cancelled=client.cancelled) as execute:
        select = partial(local_stage._ordered_blocks, pool, client, partial(local_stage._space, n, rows=rows),
                         width=lambda item: len(item[1].indices), execute=execute)
        sample = partial(local_stage._samples, client, samples, inner)
        yield select, sample, execute


def _fit(client, teams, progress, row, working, local_input, span, n, outlier, options, *, rows, mesh=0):
    """One fully charged attempt. Only the outer writer survives a replan."""
    rounds = options["feedback_rounds"]
    prior = progress.snapshot
    samples, blocks = teams

    def jobs(size):
        work = partial(_ordered, samples, client, scratch=size, owner_bytes=size)
        # An upper bound for splitting work. _ordered admits each
        # extra worker under the same live CPU and memory grant.
        work.workers = client.maximum
        return work

    with _inputs(client, row, working, *local_input, n, span, progress, rows, rounds, mesh, jobs) as loaded:
        fit, gaps, panels, cuts, index, width, tile, scratch, room, selection, limit = loaded
        progress.mesh_limit = limit
        selection_maps = partial(selection_team, client, teams, selection) if blocks is not None else None

        # A disjoint span owns one mesh and one slot. Its inner
        # work can borrow sample slots on the independent pool.
        work = jobs(scratch)
        work.batches = _batches(samples, blocks, client, scratch, limit)
        with records.observation_reader(*row[:2], index_bytes=index) as reader:
            gl, q, seen, depth, skew, swapped = _founder_view(fit, reader, width, jobs(tile))
        try:
            result = chromosome.assemble(
                gl, q, seen, fit.positions_bp[fit.kept], gaps, panels, depth=depth, outlier=outlier,
                heterozygote_skew=skew, swapped=swapped, precision=fit.precision,
                sharing=fit.sharing if options["read_classes"] > 1 else None,
                feedback_rounds=rounds, map_work=work, progress=progress, row_room=room,
                selection_maps=selection_maps, partitioning=cuts)
        except local.LargerPanel as need:
            # Local selection and parent joins drain the entire mapped
            # level first. Preserve one writer and release the attempt
            # before _sized asks the controller for a larger reservation.
            progress.required = need.required.merged(progress.required)
            progress.reload()
            raise
        client.check()
        progress.finish(result)
        return dict(_summary(result, False, prior.components), **progress.stats)


def _assemble(client, teams, job, row, working, local_input, span, n, outlier, options, progress_minutes=5):
    path, key = job
    with ExitStack() as handles:
        with client.setup():
            # The writer takes a nonblocking lock. Only a successful claim
            # permits a panel decode. The progress reader is lazy until the
            # reservation includes its recovered components.
            prior = path_store.info(path, key)
            if not prior.complete:
                progress = handles.enter_context(
                    path_store.writing(path, key, progress_minutes=progress_minutes, client=client))
                # A concurrent publisher may have finished before acquisition.
                prior = progress.snapshot
        if prior.complete:
            # The same index and array reservation applies to a partial prefix.
            decoded = prior.decoded_bytes + (2 << 20)
            with client.setup(client.maximum, workspace=decoded,
                              extra_slot_bytes=2 << 20) as threads:
                return _summary(path_store.read(path, key, threads=threads), True, prior.components)

        from .path_mesh import LargerMesh

        mesh = 0
        while True:
            try:
                return local_stage._sized(partial(_fit, mesh=mesh), client, teams, progress,
                                          row, working, local_input, span, n, outlier, options)
            except LargerMesh as need:
                # Keep the writer and all committed islands. Growing a
                # proposal pool does not enlarge the physical row axis.
                mesh = need.args[0]
                progress.reload()


def _collect(pool, work, names, timeout, budget):
    """Consume each completion once and defer only a contested writer."""
    done, blocked, results, waiting = SimpleQueue(), deque(), {}, {}

    def submit(name):
        def completed(job):
            done.put((name, job))
        pool.submit(work, name).add_done_callback(completed)

    for name in names:
        submit(name)
    remaining = len(names)
    while remaining:
        pause = timeout
        if blocked:
            due, name = blocked[0]
            now = monotonic()
            if now >= due:
                blocked.popleft()
                submit(name)
                continue
            pause = due - now
        try:
            name, job = done.get(timeout=pause)
        except Empty:
            if remaining > len(blocked) and budget.progress_snapshot()[1] >= timeout:
                raise TimeoutError("assembly worker made no progress")
            continue
        try:
            results[name] = job.result()
        except runs._WriterBusy as peer:
            peer.defer(waiting, name, timeout)
            # Equal spacing keeps the retry queue ordered. Completion
            # of unrelated contigs must not trigger extra lock probes.
            blocked.append((monotonic() + min(.05, timeout/4), name))
        else:
            remaining -= 1
    return results


def publish(home, state, names, *, budget, options, timeout_s=600, note=None, lanes=None, progress_minutes=5,
            linkage=None):
    """Fit or reopen the named chromosomes, returning summaries in caller order.

    The run owner checks code and options and publishes reports. The family
    record supplies the adopted rate and the outlier probability. The same
    identity selects the stored local dictionaries and the assembly records.
    """
    if not names:
        return {}
    settings, paths, family, rate = family_stage._linkage(home, state, budget, timeout_s, linkage)
    with _workload(budget, budget.cpus, budget.capacity, timeout_s, cancelled=Future()) as owner:
        with owner.setup():
            jobs = {c: (path_store.path(home, state, c), path_store.key(state, c, family, options))
                    for c in names}
            local_input = {c: (local_stage._path(home, state, c) / "panels",
                               local_stage._key(state, c, family)) for c in names}
            order = list(local_stage._largest_first(names, lambda c: state["bounds"][c]))
            pending = any(not path_store.committed(*job) for job in jobs.values())
            with owner.file_capacity() as free:
                # Writer claim, component file, input stream and one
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
                resident, loading = local_stage._map_space(rate, settings)
            with owner.setup(workspace=loading, retain=resident):
                working = local_stage._working_map(rate, settings)

        def one(name):
            start = monotonic()
            with _workload(budget, budget.cpus, budget.capacity, timeout_s,
                           cancelled=owner.cancelled, group=owner) as client:
                result = _assemble(client, teams, jobs[name], paths[name], working, local_input[name],
                                   state["bounds"][name], len(state["samples"]), family[1], options, progress_minutes)
            if note is not None:
                note.event("assembly", contig=name, state="reused" if result["reused"] else "complete",
                           wall_seconds=monotonic()-start, identity=jobs[name][1], **result)
            return result

        with ExitStack() as stack:
            def pool(name, slots):
                return stack.enter_context(_workers(owner, ThreadPoolExecutor(slots, thread_name_prefix=name)))

            # Never let block owners wait on their own executor. Work
            # flows from contigs to blocks to disjoint sample slices.
            nested = pending and budget.cpus > 1
            teams = pool("path-sample", budget.cpus), pool("path-block", budget.cpus) if nested else None
            results = _collect(pool("path-contig", width), one, order, timeout_s, budget)
    return {c: results[c] for c in names}
