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

from ._arrays import largest_first
from .kernels import prepare, seed_cache, variant_tasks
from .records import _team, estimated_index_bytes, observation_reader, observation_writer, pack_block, publication_bytes
from .resources import _Replies, _workers, _workload
from .variant_input import indexed_layout
from .variants import Exclusions, _blocks, _check_end, _csi, _open, _window

_READER_BYTES = 4 << 20  # About one second of serial input before process startup pays.


class _Reader:
    def __init__(self, path, genetic_map, width, ahead=0):
        self.stack = ExitStack()
        self.source = self.stack.enter_context(_open(path, indexed=True))
        self.samples = tuple(self.source.samples)
        self.genetic_map = genetic_map
        self.width = width
        self.ahead = ahead
        self.blocks = self.cursor = self.head = self.continuation = None

    def _starts(self, name, first, end):
        """Use one physical cursor across adjacent checkpoint intervals.

        Seek only on a discontinuity. One lookahead record belongs
        to the next region, including in the exclusion counts.
        """
        if self.continuation != (name, first):
            self.cursor = _window(self.source, name, first, None)
            self.head = next(self.cursor, None)
        while self.head is not None and self.head.start < end:
            yield self.head
            self.head = next(self.cursor, None)
        self.continuation = name, end + 1

    def read(self, name, first, end):
        """Retain one live cursor for the region until its last reply."""
        if self.blocks is None:
            self.counts = Exclusions()
            rows = self._starts(name, first, end)
            self.blocks = _blocks(name, rows, self.samples, self.genetic_map, self.width, drops=self.counts)
        block = next(self.blocks, None)
        packet = pack_block(block) if block is not None else None
        drops = self.counts.not_snp, self.counts.multiallelic, self.counts.duplicate
        self.counts.not_snp = self.counts.multiallelic = self.counts.duplicate = 0
        if _through(packet, self.width, end) == end:
            self.blocks = None
        return packet, drops

    def batch(self, name, first, end):
        """Read ahead on this cursor within one decoded packet's extra space."""
        room = self.ahead
        packets = []
        while True:
            packet, dropped = self.read(name, first, end)
            through = _through(packet, self.width, end)
            packets.append((packet, dropped, through))
            if through == end:
                break
            # The existing reservation covers the final packet. Only
            # completed packets before it use the read-ahead allowance.
            room -= packet.nbytes + 128 * (len(packet.chunks)+1) + 8 * len(self.samples)
            if room <= 0:
                break
            first = through + 1
        return packets

    def close(self):
        self.blocks = self.cursor = self.head = None
        self.stack.close()


def _through(packet, width, end):
    # A full reply may leave an unread suffix. A short or empty one
    # includes all excluded starts through the physical interval end.
    if packet is not None and packet.sites == width:
        return packet.last_bp
    return end


def _start(path, genetic_map, width, ahead, affinity, tasks, directory):
    global _local
    os.sched_setaffinity(0, affinity)
    seed_cache(tasks, directory=directory)
    _local = _Reader(path, genetic_map, width, ahead)


def _fetch(*args):
    return os.getpid(), _local.batch(*args)


def _layout(path, lengths, products, maximum, width):
    """Size ranges for both compressed input and decoded replies.

    CSI supplies record counts as well as physical landmarks. A sparse
    library can compress into few bytes while still taking many packets.
    Aim for one reply per range at the smaller of the two packet sizes.
    Allow enough readers to serve those ranges under the seek bound.
    """
    size = path.stat().st_size
    slots = min(maximum, size // _READER_BYTES)
    # Three cuts per two compressed MiB covered ordinary inputs without
    # excessive rereads of dense HTS bins.
    parts = max(4, 4 * slots, (3 * size) >> 21)
    weights, anchors, counts = lengths, {}, {}
    if maximum > 1 and _csi(path):
        cuts = min(parts, max(1, slots) * int(max(lengths.values())).bit_length())
        weights, anchors, counts = indexed_layout(path, lengths, size, cuts)
        # Virtual offsets jump at BGZF boundaries. A final tiny contig
        # can look larger than every earlier one in the same compressed
        # block. Use actual record counts for relative work when present.
        weights = counts or weights
    total = max(1, sum(weights.values()))
    selected = sum(weights.get(name, 0) for name in products)
    readers = size * selected // total // _READER_BYTES
    ranges = {}
    for name in products:
        packed = (weights.get(name, 0) * parts + total - 1) // total
        decoded = (counts.get(name, 0) + width - 1) // width
        ranges[name] = max(1, packed, decoded)
        bound = int(lengths[name]).bit_length()
        readers = max(readers, (decoded + bound - 1) // bound)
    return ranges, anchors, readers


def _pieces(contigs, lengths, ranges, anchors, active):
    for name, left in contigs:
        end = lengths[name]
        # A spanning record can intersect every region. Bound seeks
        # independently of the number of packets, including on resume.
        count = min(end, active * int(end).bit_length(), ranges[name])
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
    replies = _Replies(client, timed=True)

    def submit(reader, job):
        return replies.submit(reader, _fetch, *job[:3]) if len(readers) > 1 else None

    ranges = iter(ranges)
    next_job = next(ranges, None)
    free, pending = deque(readers), deque()
    deadline = monotonic() + client.timeout
    try:
        while next_job or pending:
            while next_job and free and client.take(transient):
                reader = free.popleft()
                future = submit(reader, next_job)
                pending.append((reader, next_job, future))
                next_job = next(ranges, None)
            if not pending:
                client.wait_for_slot(deadline)
                continue
            client.clear_request()
            reader, (name, begin, end, last), future = pending[0]
            if future is None:
                packets = reader.batch(name, begin, end)
            else:
                pid, packets = replies.result(future)
                client.worker_ready(pid)
            for packet, dropped, through in packets:
                yield name, packet, dropped, through, last and through == end
            del packet, packets, future
            deadline = monotonic() + client.timeout
            if through < end:
                # Keep the existing reservation and the original iterator.
                job = name, through + 1, end, last
                client.progress()
                pending[0] = reader, job, submit(reader, job)
            else:
                pending.popleft()
                client.release(transient)
                free.append(reader)
    except BaseException as error:
        client.clear_request()
        replies.drain((future for _, _, future in pending if future is not None), error)
        held = len(readers) - len(free)
        if held:
            client.release(held * transient, slots=held)
        raise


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
    return largest_first(products, lambda name: name not in done,
                         lambda name: w.get(name, 0), lambda name: ln.get(name, 0))


def _groups(products, lanes, samples, client, reader_plan, *, weights=None, lengths=None, saved=None):
    """Limit open indexes and skip live writers without blocking other work."""
    with client.setup():
        scratch = publication_bytes(samples)
        largest = max(estimated_index_bytes(p) for p, _ in products.values())
    # Keep one writer and one packet viable before parking a larger
    # team. If a peer commits during admission, only its index needs a
    # new preflight. Never read a growing index under a stale reservation.
    deadline = monotonic() + client.timeout
    remaining = deque(_product_order(products, weights=weights, lengths=lengths, saved=saved))
    stamps = {}
    while remaining:
        # Reader setup can enlarge its packet. Re-price every new group
        # after opening those readers or seeing a larger checkpoint index.
        minimum, requested, price = reader_plan()
        per_file = scratch + largest
        room = client.limit - client.held
        if per_file + minimum > room:
            raise MemoryError(f"need {per_file + minimum} bytes for writer, index and one packet")
        # A single writer can already take a whole team of independent
        # ranges. Leave room for those lanes before opening more files.
        lanes_ready = min(requested, (room - per_file) // price)
        target = lanes_ready * price if lanes_ready > 1 else minimum
        width = min(lanes, len(remaining), (room - target) // per_file)
        while not client.reserve(per_file * width, minimum):
            if width > 1:
                width //= 2
            else:
                client.wait_for_slot(deadline)
        writers = {}
        grew = False
        with ExitStack() as stack:
            stack.callback(client.retired, per_file * width)
            stack.callback(writers.clear)
            with client.setup(), client.file_capacity(writers=writers) as free:
                for _ in range(len(remaining)):
                    if len(writers) == min(width, free):
                        break
                    name = remaining.popleft()
                    path, identity = products[name]
                    try:
                        writers[name] = stack.enter_context(
                            observation_writer(path, identity, index_bytes=largest))
                    except BlockingIOError:
                        # The observation file is itself the writer's
                        # lock. Committed packets renew the peer wait.
                        stamp = os.stat(path).st_mtime_ns
                        if stamp != stamps.get(name):
                            stamps[name] = stamp
                            deadline = monotonic() + client.timeout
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
                sleep(min(.05, client.timeout/4))


def _packet(samples, mib):
    # HTS scratch, input, converted arrays, compressed reply and serialized copies.
    stride = 8 * len(samples) + 64
    width = max(1, min(16384, (mib << 20) // stride))
    return width, (16 << 20) + 6 * width * stride


def first_reader_bytes(products, samples):
    """Leave a writer and its smallest packet runnable when parking the map."""
    index = max(estimated_index_bytes(p) for p, _ in products.values())
    return publication_bytes(samples) + index + _packet(samples, 4)[1]


def _buffered(genetic_map, lengths, samples):
    """Price one pinned cursor together with its complete in-flight reply."""
    worker = (192 << 20) + 2 * genetic_map.storage_bytes + 512 * (len(samples) + len(lengths))
    width, cost = _packet(samples, 8)
    ahead = width * (8 * len(samples) + 64)
    # The same extra packet can be in the worker, pipe and parent.
    return worker, width, ahead, cost + 3 * ahead


def _readers(stack, client, path, genetic_map, width, transient, requested, buffered):
    with client.setup():
        tasks = variant_tasks(path, mapped=bool(genetic_map._curves))
    report = prepare(tasks, client.node, memory_bytes=client.limit, timeout_s=client.timeout)
    worker, wide, ahead, cost = buffered
    # Do not park idle interpreters at the expense of their packets.
    # Every reader may own a continuation at the same time.
    maximum = min(client.maximum, requested)
    # Eight file descriptors per executor plus forkserver and tracker.
    with client.pool_capacity(maximum, worker, cost, extra=cost, descriptors=(2, 8)) as active:
        if active:
            stack.callback(client.retire_pool, active*worker)
            width, transient = wide, cost
            # Pin each cursor to its own process. Every lane still draws
            # its CPU, interpreter and packet from the one caller budget.
            args = path, genetic_map, width, ahead, os.sched_getaffinity(0), tasks, report["directory"]
            context = mp.get_context("forkserver")
            # Own each executor as soon as its pipes exist. A later
            # constructor can fail before the first request is sent.
            readers = stack.enter_context(_workers(client, []))
            for _ in range(active):
                readers.append(ProcessPoolExecutor(1, mp_context=context, initializer=_start, initargs=args))
            return readers, active, width, transient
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
            saved = _completed_products(products)
            # The map footprint is fixed even on a many-group replay.
            buffered = _buffered(genetic_map, lengths, samples)
            plan = None
            if len(saved) < len(products):
                plan = _layout(path, lengths, products, client.maximum, width)

        def reader_plan():
            if source is not None:
                return transient, len(source), transient
            worker, _, _, cost = buffered
            return transient, min(client.maximum, plan[2]) if plan else 1, worker + cost

        groups = _groups(products, lanes or budget.cpus, samples, client, reader_plan,
                         weights=plan[0] if plan else None, lengths=lengths, saved=saved)
        with closing(groups):
            for writers in groups:
                previous, todo = {}, []
                # Shared ordered verification can use the whole available
                # grant on the last prefix. No extra slots for fresh files.
                lanes_needed = client.maximum if any(w.committed for w in writers.values()) else 1
                with (client.setup(), client.expand(lanes_needed, 2 << 20) as slots,
                      _team(slots) as distribute):
                    for name, writer in writers.items():
                        previous[name] = writer.resume(distribute=distribute)
                        if writer.complete or writer.scanned_bp >= lengths[name]:
                            writer.finish(contig=name, samples=samples)
                            progress(name, writer.sites, True)
                        else:
                            todo.append((name, writer.scanned_bp + 1))
                    del writer
                if not todo:
                    continue
                if source is None:
                    if plan is None:
                        with client.setup():
                            plan = _layout(path, lengths, products, client.maximum, width)
                    counts, anchors, requested = plan
                    source, active, width, transient = _readers(
                        stack, client, path, genetic_map, width, transient, requested, buffered)
                # Already in product priority order. A deferred writer
                # yields its place to the next available chromosome.
                ranges = _pieces(todo, lengths, counts, anchors, active)
                written.update(_deliver(source, ranges, width, client, transient, writers, previous,
                                        genetic_map, samples, progress_minutes * 60, progress))
    return {name: written[name] for name in products if name in written}
