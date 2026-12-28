"""Recoverable admission of indexed public observations.

HTSlib accesses only the public VCF/BCF and the analyst's genetic map. Each
process owns one indexed reader. Bound a reply by markers even on a dense
plateau. Regions divide physical coordinates, so a duplicate position is
resolved by just one reader. The owner joins consecutive map intervals
and writes already compressed chunks in source order.
"""

import multiprocessing as mp
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from time import monotonic, sleep

from .kernels import prepare, seed_cache, variant_tasks
from .records import estimated_index_bytes, observation_reader, observation_writer, pack_block, publication_bytes
from .resources import _workers, _workload
from .variant_input import indexed_layout
from .variants import Exclusions, _blocks, _check_end, _csi, _open, _window

_READER_BYTES = 4 << 20  # About one second of serial input before process startup pays.


class _Reader:
    def __init__(self, path, genetic_map, width):
        self.stack = ExitStack()
        self.source = self.stack.enter_context(_open(path, indexed=True))
        self.samples = tuple(self.source.samples)
        self.genetic_map = genetic_map
        self.width = width
        self.blocks = None

    def read(self, name, first, end):
        """Retain one live cursor for the region until its last reply."""
        if self.blocks is None:
            self.counts = Exclusions()
            rows = _window(self.source, name, first, end)
            self.blocks = _blocks(name, rows, self.samples, self.genetic_map, self.width, drops=self.counts)
        block = next(self.blocks, None)
        packet = pack_block(block) if block is not None else None
        drops = self.counts.not_snp, self.counts.multiallelic, self.counts.duplicate
        self.counts.not_snp = self.counts.multiallelic = self.counts.duplicate = 0
        if _through(packet, self.width, end) == end:
            self.blocks = None
        return packet, drops

    def close(self):
        self.blocks = None
        self.stack.close()


def _through(packet, width, end):
    # A full reply may leave an unread suffix. A short or empty one
    # includes all excluded starts through the physical interval end.
    if packet is not None and packet.sites == width:
        return packet.last_bp
    return end


def _start(path, genetic_map, width, affinity, tasks, directory):
    global _local
    os.sched_setaffinity(0, affinity)
    seed_cache(tasks, directory=directory)
    _local = _Reader(path, genetic_map, width)


def _fetch(*args):
    return os.getpid(), _local.read(*args)


def _pieces(contigs, lengths, weights, total, anchors, parts, active):
    for name, left in contigs:
        end = lengths[name]
        # A spanning record can intersect every region. Bound seeks
        # independently of the number of packets, including on resume.
        desired = (weights.get(name, 0) * parts + total - 1) // total
        count = max(1, min(end, active * int(end).bit_length(), desired))
        # Interpolate between landmarks. Empty bins, outliers or a short
        # header can change balance but never remove a start from the scan.
        points = [0, *anchors.get(name, ()), end]
        for i in range(1, count + 1):
            a, remainder = divmod((len(points) - 1) * i, count)
            stop = points[a]
            if remainder:
                stop += (points[a + 1] - stop) * remainder // count
            if left <= stop:
                yield name, left, stop, stop == end
                left = stop + 1


def _packets(readers, ranges, width, client, transient):
    """Each slot owns one ordered region, one open cursor and one pending reply."""
    def submit(reader, job):
        return reader.submit(_fetch, *job[:3]) if len(readers) > 1 else None

    ranges = iter(ranges)
    next_job = next(ranges, None)
    free, pending = deque(readers), deque()
    deadline = monotonic() + client.timeout
    while next_job or pending:
        while next_job and free and client.take(transient):
            reader = free.popleft()
            future = submit(reader, next_job)
            pending.append((reader, next_job, future, monotonic() + client.timeout))
            next_job = next(ranges, None)
        if not pending:
            client.wait(deadline)
            continue
        reader, (name, begin, end, last), future, until = pending.popleft()
        if future is None:
            packet, dropped = reader.read(name, begin, end)
        else:
            pid, (packet, dropped) = future.result(timeout=max(0, until - monotonic()))
            client.worker_ready(pid)
        through = _through(packet, width, end)
        yield name, packet, dropped, through, last and through == end
        del packet, future
        deadline = monotonic() + client.timeout
        if through < end:
            # Keep the existing reservation and the original iterator.
            job = name, through + 1, end, last
            pending.appendleft((reader, job, submit(reader, job), deadline))
        else:
            client.release(transient)
            free.append(reader)


def _deliver(source, ranges, width, client, transient, writers, previous, genetic_map,
             samples, interval, progress):
    checkpoint = monotonic()
    new = {}
    with closing(_packets(source, ranges, width, client, transient)) as data:
        for name, packet, dropped, through, last in data:
            writer = writers[name]
            writer.scanned(through, dropped)
            new.setdefault(name, 0)
            if packet is not None:
                bridge = None
                if previous[name] is not None and packet.previous_bp is None:
                    gaps = genetic_map.project(name, [previous[name], packet.first_bp])
                    bridge = gaps.intervals_morgans[0], gaps.fallback_bp[0]
                now = monotonic()
                commit = not last and now - checkpoint >= interval
                writer.append_packed(packet, commit=commit, bridge=bridge)
                previous[name] = packet.last_bp
                new[name] += packet.sites
                if commit:
                    checkpoint = now
                    progress(name, writer.committed, False)
                del packet
            if last:
                writer.finish(contig=name, samples=samples)
                progress(name, writer.sites, True)
                checkpoint = monotonic()
    return new


def _completed_products(products):
    """Identify contigs whose observation checkpoints are already complete."""
    done = set()
    for name, (product, identity) in products.items():
        if not product.is_file():
            continue
        try:
            with observation_reader(product, identity, partial=True, metadata_only=True) as reader:
                if reader.complete:
                    done.add(name)
        except (OSError, ValueError):
            pass
    return done


def _product_order(products, *, weights=None, lengths=None, saved=None):
    """Order pending products fresh-first, descending by estimated work, stably."""
    if weights is None and lengths is None and saved is None:
        return tuple(products)
    w = weights or {}
    ln = lengths or {}
    done = saved or set()
    return tuple(sorted(
        products,
        key=lambda name: (name in done, -w.get(name, 0), -ln.get(name, 0)),
    ))


def _groups(products, lanes, samples, client, transient, *, weights=None, lengths=None, saved=None):
    """Limit open indexes and skip live writers without blocking other work."""
    with client.setup():
        scratch = publication_bytes(samples)
        largest = max(estimated_index_bytes(p) for p, _ in products.values())
    # Keep one writer and one packet viable before parking a larger
    # team. If a peer commits during admission, only its index needs a
    # new preflight. Never read a growing index under a stale reservation.
    deadline = monotonic() + client.timeout
    remaining = deque(_product_order(products, weights=weights, lengths=lengths, saved=saved))
    width = parked = 0
    while remaining:
        if not parked:
            per_file = scratch + largest
            available = client.limit - client.held - transient
            if per_file > available:
                raise MemoryError(f"need {per_file + transient} bytes for writer, index and one packet")
            width = min(lanes, len(remaining), available // per_file)
            while not client.reserve(per_file * width, transient):
                if width > 1:
                    width //= 2
                else:
                    client.wait(deadline)
            parked = per_file * width
        writers = {}
        grew = False
        with ExitStack() as stack:
            with client.setup(), client.file_capacity(writer=True) as free:
                for _ in range(len(remaining)):
                    if len(writers) == min(width, free):
                        break
                    name = remaining.popleft()
                    path, identity = products[name]
                    try:
                        writers[name] = stack.enter_context(
                            observation_writer(path, identity, index_bytes=largest))
                    except BlockingIOError:
                        remaining.append(name)
                    except MemoryError:
                        current = estimated_index_bytes(path)
                        if current <= largest:
                            raise
                        largest, grew = current, True
                        remaining.appendleft(name)
                        break
            if writers:
                yield writers
                deadline = monotonic() + client.timeout
            elif monotonic() >= deadline:
                raise TimeoutError(f"waiting for observation publishers on {list(remaining)}")
            elif not grew:
                sleep(.05)
        writers.clear()
        if grew:
            client.retired(parked)
            parked = 0


def _packet(samples, mib):
    # HTS scratch, input, converted arrays, compressed reply and serialized copies.
    stride = 8 * len(samples) + 64
    width = max(1, min(16384, (mib << 20) // stride))
    return width, (16 << 20) + 6 * width * stride


def first_reader_bytes(products, samples):
    """Leave a writer and its smallest packet runnable when parking the map."""
    index = max(estimated_index_bytes(p) for p, _ in products.values())
    return publication_bytes(samples) + index + _packet(samples, 4)[1]


def _readers(stack, client, path, genetic_map, lengths, samples, width, transient, size):
    with client.setup():
        tasks = variant_tasks(path, mapped=bool(genetic_map._curves))
    report = prepare(tasks, client.node, memory_bytes=client.limit, timeout_s=client.timeout)
    with client.setup():
        maps = genetic_map.storage_bytes
        worker = (192 << 20) + 2 * maps + 512 * (len(samples) + len(lengths))
    # A 269k-site, 224-sample scan occupied 1.26 of four threads versus
    # 3.35 processes. A cold process team cost about one second.
    active = min(client.maximum, size // _READER_BYTES, (client.limit - client.held) // (worker + transient))
    # Each pinned executor opens three pipes and subsequently retains
    # two more handles for its child. Allow another two for the first
    # forkserver and tracker so the next writer group can still open.
    with client.file_capacity() as free:
        active = min(8 * active, max(0, free - 2)) // 8
        # At the same cuts, 8 MiB packets avoided the remaining continuation
        # waits. Widen only when every reader and its reply fit together.
        wide, cost = _packet(samples, 8)
        if active > 1 and wide > width and client.reserve_pool(active, worker, active * cost):
            width, transient = wide, cost
        else:
            while active > 1 and not client.reserve_pool(active, worker, transient):
                active //= 2
        if active > 1:
            # Pin each cursor to its own process. Every lane still draws
            # its CPU, interpreter and packet from the one caller budget.
            args = path, genetic_map, width, os.sched_getaffinity(0), tasks, report["directory"]
            context = mp.get_context("forkserver")
            readers = [ProcessPoolExecutor(1, mp_context=context, initializer=_start, initargs=args)
                       for _ in range(active)]
            return stack.enter_context(_workers(client, readers)), active, width, transient
    client.clear_request()
    with client.setup():
        return [stack.enter_context(closing(_Reader(path, genetic_map, width)))], 1, width, transient


def materialize(path, genetic_map, products, lengths, samples, budget, *, progress, progress_minutes=5,
                timeout_s=600, lanes=None, resident_bytes=0):
    """Recover missing suffixes for a mapping of name to (checkpoint, input ID).

    The caller binds the public files, working map and code version. The
    initialized reader, pool and length census are shared by all writer
    groups, even with one open chromosome. A verified resume with nothing
    to compute never opens an indexed reader or warms a kernel.
    """
    if not products:
        return {}
    width, transient = _packet(samples, 4)
    source, written = None, {}
    limit = budget.capacity - resident_bytes
    with _workload(budget, budget.cpus, limit, timeout_s) as client, ExitStack() as stack:
        with client.setup():
            _check_end(path)
            size = path.stat().st_size
            saved = _completed_products(products)
            # Three cuts per two compressed MiB. Finer cuts reread
            # prefixes of dense HTS bins. A lone reader and direct
            # TBI access need only the initial physical endpoints.
            slots = min(client.maximum, size // _READER_BYTES)
            parts = max(4, 4 * slots, (3 * size) >> 21)
            weights, anchors = lengths, {}
            layout_loaded = False
            if len(saved) < len(products) and slots > 1 and _csi(path):
                cuts = min(parts, slots * int(max(lengths.values())).bit_length())
                weights, anchors = indexed_layout(path, lengths, size, cuts)
                layout_loaded = True
            total = max(1, sum(weights.values()))
            selected = sum(weights.get(name, 0) for name in products)

        groups = _groups(products, lanes or budget.cpus, samples, client, transient,
                         weights=weights, lengths=lengths, saved=saved)
        with closing(groups):
            for writers in groups:
                previous, todo = {}, []
                with client.setup():
                    for name, writer in writers.items():
                        previous[name] = writer.resume()
                        if writer.complete or writer.scanned_bp >= lengths[name]:
                            writer.finish(contig=name, samples=samples)
                            progress(name, writer.sites, True)
                        else:
                            todo.append((name, writer.scanned_bp + 1))
                    del writer
                if not todo:
                    continue
                if source is None:
                    if not layout_loaded and slots > 1 and _csi(path):
                        with client.setup():
                            cuts = min(parts, slots * int(max(lengths.values())).bit_length())
                            weights, anchors = indexed_layout(path, lengths, size, cuts)
                            total = max(1, sum(weights.values()))
                            selected = sum(weights.get(name, 0) for name in products)
                            layout_loaded = True
                    source, active, width, transient = _readers(
                        stack, client, path, genetic_map, lengths, samples, width, transient, size * selected // total)
                todo.sort(key=lambda item: (-weights.get(item[0], 0), -lengths[item[0]]))
                ranges = _pieces(todo, lengths, weights, total, anchors, parts, active)
                written.update(_deliver(source, ranges, width, client, transient, writers, previous,
                                        genetic_map, samples, progress_minutes * 60, progress))
    return {name: written[name] for name in products if name in written}
