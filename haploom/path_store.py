"""One committed chromosome prefix. Every island carries a complete joint fit."""

import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

from . import chromosome, local_stage, local_store, records, runs
from .quality_store import _metadata

_VERSION = b"HLPTH005"


def path(home, state, contig):
    return Path(home) / "assembly" / runs._product(home, state, contig)[0].stem / "assembled"


def key(state, contig, family, options):
    revision = state["code"].get("assembly", state.get("pending_assembly"))
    return runs._key([local_stage._key(state, contig, family), revision, sorted(options.items())])


@dataclass(frozen=True)
class Progress:
    key: str | None = None
    complete: bool = False
    components: int = 0
    bytes: int = 0
    arrays: int = 0
    table_bytes: int = 0

    @property
    def index_bytes(self):
        """Room for descriptor and flag reads without any matrix decode.

        The index contains tagged JSON lists of pairs, including a row
        tuple per disputed junction. Their parsed objects can coexist
        with the decoded trace. Reserve 32 bytes per encoded byte (the
        30-founder, 10,006-interval replay needed 14), plus fixed views.
        """
        return 32*self.table_bytes + (self.components << 16)

    @property
    def decoded_bytes(self):
        return self.arrays + self.index_bytes


def _snapshot(file, expected):
    frames = list(records._frames(file, _VERSION))
    if not frames:
        return Progress(), ()
    size, last = frames[-1]
    if size > os.fstat(file.fileno()).st_size:
        raise ValueError("short assembly checkpoint")
    saved = json.loads(records._checked(file.fileno(), frames[0][1]))
    if expected is not None and expected != saved:
        raise ValueError("assembly checkpoint belongs to a different fit")
    # An additional commit after the last component also distinguishes
    # an accepted empty chromosome from a run interrupted at startup.
    complete, arrays, tables = False, 0, 0
    if len(frames) > 1:
        arrays, tables, body = local_store._index(file, last)
        complete = body is None
    length = len(frames)-1-int(complete)
    return Progress(saved, complete, length, size, arrays, tables), frames[1:length+1]


def info(path, key=None):
    try:
        with Path(path).open("rb", buffering=0) as file:
            return _snapshot(file, key)[0]
    except FileNotFoundError:
        return Progress()


def committed(path, key):
    return info(path, key).complete


def _indices(file, entries):
    for _, summary in entries:
        yield local_store._index(file, summary)[2]


def _selection(block, original, leader, saved):
    release = local_store._release(saved)
    scored = chromosome._representative(release, leader)
    return chromosome._resolve(block, original, release, scored, chromosome._latent(release, scored))


def _components(file, entries, distribute):
    for entry in _indices(file, entries):
        component = chromosome.Component(*local_store._decode(file, entry, distribute))
        rows = tuple(_selection(*row) for row in component.reselections)
        yield replace(component, reselections=rows,
                      alternatives=tuple(chromosome.Alternative(*a) for a in component.alternatives))


def read(path, key=None, *, threads=1):
    with Path(path).open("rb", buffering=0) as file, records._team(threads) as distribute:
        snapshot, entries = _snapshot(file, key)
        if not snapshot.complete:
            raise ValueError("incomplete assembly checkpoint")
        return chromosome.release(tuple(_components(file, entries, distribute)))


class _Writer:
    def __init__(self, file, snapshot, entries, distribute):
        self.file = file
        self.snapshot = snapshot
        self.entries = entries
        self.distribute = distribute

    def reload(self):
        """Recover the completed prefix while retaining the same writer claim."""
        self.snapshot, self.entries = _snapshot(self.file, self.snapshot.key)
        self.file.seek(self.snapshot.bytes)
        self.__dict__.pop("components", None)

    @cached_property
    def components(self):
        return tuple(_components(self.file, self.entries, self.distribute))

    def append(self, component):
        # Store the local evidence once. The scored projection is determined
        # by the selected leader, even when its row order and count differ.
        rows = tuple((r.block, r.original, r.leader, r.release) for r in component.reselections)
        meta = _metadata(replace(component, reselections=rows), writing=True)
        arrays = self.snapshot.arrays + local_store._array_bytes(meta)
        start = records._begin(self.file, _VERSION)
        record = records._store(meta, self.file, self.distribute)
        # Keep the same index codec as the local panels. The commit
        # only points to that index, so discovering a partial prefix
        # never expands its last history before the RAM reservation.
        table = json.dumps([arrays, record], separators=(",", ":"), allow_nan=False).encode()
        pointer = records._put(self.file, (table, records.crc32(table)))
        tables = self.snapshot.table_bytes + len(table)
        records._publish(self.file, start, [arrays, tables, pointer])
        self.snapshot = Progress(self.snapshot.key, False, self.snapshot.components+1, self.file.tell(),
                                 arrays, tables)

    def finish(self, assembly):
        if self.snapshot.complete or len(assembly.components) != self.snapshot.components:
            raise ValueError("assembly and committed components differ")
        start = records._begin(self.file, _VERSION)
        records._publish(self.file, start, [self.snapshot.arrays, self.snapshot.table_bytes, None])
        self.snapshot = replace(self.snapshot, complete=True, bytes=self.file.tell())


@contextmanager
def writing(path, key, *, threads=1):
    """Acquire the publication claim before inspecting the recoverable prefix."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with local_stage._try_exclusive(path.parent), records._team(threads) as distribute:
        with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT, 0o666), "r+b") as file:
            snapshot, entries = _snapshot(file, key)
            file.seek(snapshot.bytes)
            if not snapshot.complete and os.fstat(file.fileno()).st_size > snapshot.bytes:
                file.truncate()  # Only bytes following the interrupted write's last commit.
            if not snapshot.bytes:
                start = records._begin(file, _VERSION)
                records._publish(file, start, key)
                records._sync_parent(path)
                snapshot = Progress(key, bytes=file.tell())
            yield _Writer(file, snapshot, entries, distribute)


def verify(path, key, *, threads=1):
    """Read every committed island, including a prefix copied during a run."""
    with Path(path).open("rb", buffering=0) as file, records._team(threads) as distribute:
        snapshot, entries = _snapshot(file, key)
        for component in _components(file, entries, distribute):
            del component
    return snapshot


def flags(path, key):
    """Read the identity annotations without loading chromosome matrices."""
    from dataclasses import fields

    names = [f.name for f in fields(chromosome.Component)]
    with Path(path).open("rb", buffering=0) as file:
        snapshot, entries = _snapshot(file, key)
        if not snapshot.complete:
            raise ValueError("incomplete assembly checkpoint")
        result = []
        for i, entry in enumerate(_indices(file, entries)):
            _, index = local_store._index(file, entry)
            values = index["tuple"][names.index("identity_flags")]
            result.extend((i, *item) for item in records._load(values, file.fileno(), map))
        return tuple(result)
