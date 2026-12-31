"""Ephemeral, node-local transfer of one prepared simulated chromosome.

Only this process and its own forkserver children use these files. The
public package and its checkpoints do not contain any Python pickle.
"""

import io
import mmap
import os
import pickle
from array import array
from dataclasses import dataclass
from pathlib import Path


def start(plan, cpus, cache_directory, counters, output):
    from .kernels import seed_cache, simulation_tasks

    # A long-lived forkserver may predate the current CPU affinity.
    if os.sched_getaffinity(0) != cpus:
        os.sched_setaffinity(0, cpus)
    seed_cache(simulation_tasks(plan), directory=cache_directory)
    global _plan, _progress, _output
    _plan, _output = plan, output
    _progress = dict(zip(plan.contigs, counters, strict=True))


class _Write(pickle.Pickler):
    def persistent_id(self, obj):
        # Ship the experiment once per worker, not once per chromosome.
        if obj is _plan:
            return "plan"
        return None


@dataclass
class Prepared:
    path: Path
    sites: int
    offsets: int
    metadata: int
    pid: int
    collapsed: int

    def load(self, plan, *, complete):
        """Each process maps the same buffers. Only disjoint output rows change."""
        from .experiment import _Prepared

        with self.path.open("r+b") as file:
            area = mmap.mmap(file.fileno(), 0)
        view = memoryview(area)
        spans = view[self.offsets:self.metadata].cast("Q")
        buffers = (view[spans[i]:spans[i + 1]] for i in range(0, len(spans), 2))
        area.seek(self.metadata)
        reader = pickle.Unpickler(area, buffers=buffers)
        reader.persistent_load = lambda _: plan
        observations, reads = reader.load()
        # Descent and founder paths are only needed for delivery. The
        # observed genotypes are already present in the reader buffers.
        panel, lineage = reader.load() if complete else (None, None)
        return _Prepared(observations, reads, panel, lineage)

    def finish(self, plan, *, bind=True):
        state = self.load(plan, complete=True)
        # The mapping remains valid through its last returned array.
        self.path.unlink()
        return state.finish(bind=bind)


def prepare(path, name, held, lanes):
    """Write array buffers once. The output AD and miss mask start empty."""
    state = _plan._prepare(name, held, lanes=lanes, progress=_progress[name])
    pending = state.observations.ad, state.reads.truth.missed
    indexed = array("Q")
    with path.open("xb") as file:
        def store(buffer):
            raw = buffer.raw()
            start = (file.tell() + 7) & -8
            stop = start + raw.nbytes
            indexed.extend((start, stop))
            file.seek(start)
            if any(raw.obj is output for output in pending):
                # Allocate before writing through mmap, so lack of space
                # raises OSError here instead of a fatal SIGBUS in a worker.
                if raw.nbytes:
                    try:
                        os.posix_fallocate(file.fileno(), start, raw.nbytes)
                    except OSError as exc:
                        raise OSError(exc.errno, f"cannot reserve {raw.nbytes} bytes for mapped scratch", path) from exc
                file.seek(stop)
            else:
                file.write(raw)

        header = io.BytesIO()
        encoder = _Write(header, protocol=5, buffer_callback=store)
        encoder.dump((state.observations, state.reads))
        encoder.dump((state.panel, state.lineage))
        offsets = file.tell()
        indexed.tofile(file)
        metadata = file.tell()
        file.write(header.getbuffer())
    return Prepared(path, len(state.observations.positions_bp), offsets, metadata, os.getpid(), state.collapsed_count)


def draw(packet, first, end):
    from .drawing import _draw_rows

    _draw_rows(packet.load(_plan, complete=False), first, end)
    return os.getpid()


def save(packet, part, pieces, helpers):
    """Write private truth alongside the BCF chunks, or both for a short draw."""
    from .simulator import _save
    from .truth import write_truth

    # A package binds AD through its persisted file, so the in-memory
    # digest would only add another pass over the entire count array.
    if pieces:
        _, truth = packet.load(_plan, complete=True).finish(bind=False)
        write_truth(_output / (packet.path.name + ".npz"), _plan, truth, helpers=helpers)
    else:
        _save(part, _plan, *packet.finish(_plan, bind=False))


def encode(packet, rid, i, pieces):
    """Compress an ordered interval of the chromosome on this node."""
    from .observations import write_part
    from .simulation import Observations

    whole = packet.load(_plan, complete=False).observations
    interval = slice(i * packet.sites // pieces, (i + 1) * packet.sites // pieces)
    block = Observations(whole.contig, whole.samples, whole.positions_bp[interval], whole.ad[:, interval])
    write_part(_output / f"{packet.path.name}.{i}", whole.samples, rid, _plan.lengths[whole.contig],
               block, first=interval.start)


def commit(packet, name, part, pieces):
    """Publish after all pieces succeeded. The caller still owns the grant."""
    from .observations import _append_bodies
    from .simulator import _checkpoint

    packet.path.unlink()
    private = _output / (packet.path.name + ".npz")
    bodies = [_output / f"{packet.path.name}.{i}" for i in range(pieces)]
    with _checkpoint(part, name, packet.sites) as stage:
        private.replace(stage / "truth.npz")
        _append_bodies(stage / "ad.bgz", bodies)
    for path in bodies:
        path.unlink()
