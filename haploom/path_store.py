"""One committed chromosome prefix. Every island carries a complete joint fit."""

import json
import os
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import chain
from pathlib import Path
from time import monotonic

from . import chromosome, local_stage, local_store, records, runs
from .local import LargerPanel, PanelRoom
from .local_release import _archive_room
from .path_hierarchy import Child, Continuation
from .path_mesh import LargerMesh
from .path_search import FirstStart, Panel
from .quality_store import _metadata

_VERSION = b"HLPTH006"


def path(home, state, contig):
    return Path(home) / "assembly" / runs._product(home, state, contig)[0].stem / "assembled"


def key(state, contig, family, options):
    revision = state["code"].get("assembly", state.get("pending_assembly"))
    return runs._key([local_stage._key(state, contig, family), revision, sorted(options.items())])


def require_panels(home, state, contig, family, *, complete=None):
    """Even a committed prefix can index unchanged rows of the final dictionary.

    Status and copy must use their captured parent cut. A later calibration
    cannot authorize an earlier prefix. Other readers check the bound index.
    """
    if complete is None:
        path = local_stage._path(home, state, contig) / "panels"
        complete = local_store.progress_info(path, local_stage._key(state, contig, family)).complete
    if not complete:
        raise ValueError(f"assembly requires complete local panels for {contig!r}")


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


def _slots(path):
    return path.with_name(path.name + ".progress"), path.with_name(path.name + ".previous")


def pending(path):
    """Size just the descriptors of the two replaceable generations."""
    result = {}
    for slot in _slots(path):
        try:
            with slot.open("rb") as file:
                stat = os.fstat(file.fileno())
                try:
                    frame = next(records._frames(file, records._PAYLOAD), None)
                except ValueError:
                    frame = None  # Report damage under the writer claim.
                table = frame[1][1] if frame and frame[0] == stat.st_size else 0
                result[slot] = stat.st_ino, stat.st_size, 32*table
        except FileNotFoundError:
            continue
    return result


def _pending_index(file, snapshot, *, verify=False):
    """Matching fit and next component. A copy checks chunks without expanding arrays."""
    fd = file.fileno()

    def check(entry):
        if "array" in entry:
            for chunk in entry["array"][-1]:
                records._checked(fd, chunk)
        return entry

    header, body = records._payload_index(file, visit=check if verify else None)["tuple"]
    key, component, room = records._load(header, fd, map)
    if key != snapshot.key or component != snapshot.components:
        raise ValueError("assembly progress belongs to a different fit or component")
    return room, body


def _start_record(start):
    """Preserve path identity used to recognize an already offered rival.

    Keep a shared fit once, including its sample likelihood vector. Distinct
    fits can also share words. Equal arrays from independent fits stay distinct.
    """
    fits, paths = {}, {}

    def number(table, value):
        return table.setdefault(id(value), (len(table), value))[0]

    def group(rows):
        return tuple(number(fits, p) for p in rows)

    settled, polished, groups = group(start.settled), group(start.polished), tuple(map(group, start.groups))
    panels = [replace(p, paths=number(paths, p.paths)) for _, p in fits.values()]
    retained = tuple(number(paths, p) for p in start.retained)
    words = [p for _, p in paths.values()]
    return (start.history, retained, settled, polished, groups, panels, words), max(p.shape[1] for p in words)


def _start(record):
    history, retained, settled, polished, groups, rows, words = record
    panels = [Panel(words[i], *values) for i, *values in rows]

    def group(ids):
        return tuple(panels[i] for i in ids)

    return FirstStart(history, tuple(words[i] for i in retained), group(settled), group(polished),
                      tuple(map(group, groups)))


def _saved_rows(rounds, search):
    """Size restored arrays independently of slack in the old grant.

    The admission plan charges the source blocks and progress descriptors
    separately. Retained ties can occupy more than the displayed width.
    """
    needed = archive = 0
    for _, changes in rounds:
        for row in changes.values():
            needed = max(needed, len(row.calls))
            if row.search.candidates:
                archive = max(archive, _archive_room(row.search, row.calls.shape[1]))
                needed = max(needed, max(len(c.panel) for c in row.search.candidates))
    if isinstance(search, Continuation):
        for child in chain(search.children, (c for c, _, _ in search.completed)):
            needed = max(needed, len(child.frequency), *(p.shape[1] for p in child.family))
        # Each L1 archive fits two rosters (nominal and proxy), even
        # when a narrower upper level has replaced those children.
        saved = (entry for _, _, entry in search.completed if entry is not None)
        for _, words in chain(search.earlier, saved):
            needed = max(needed, (words.shape[1]+1)//2)
    elif search is not None:
        winner, _, rivals = search
        needed = max(needed, len(winner.frequency),
                     max((len(r.frequency) for r in rivals), default=0))
    return needed, archive


class _Writer:
    def __init__(self, file, snapshot, entries, distribute, path, minutes):
        self.path = path
        self.pending = pending(path)
        self.interval = 60*minutes
        self.last = monotonic()
        self.latest_valid = False
        self.stats = dict(feedback_reused=0, levels_reused=0, root_start_reused=0,
                          panels_reused=0, progress_bytes_written=0)
        self.file = file
        self.snapshot = snapshot
        self.entries = entries
        self.distribute = distribute
        self.deferred = None
        self.required = PanelRoom(0, 0)  # Live only. Each saved generation carries its own needs.

    def reload(self):
        """Recover the completed prefix while retaining the same writer claim."""
        self._flush()
        self.snapshot, self.entries = _snapshot(self.file, self.snapshot.key)
        self.file.seek(self.snapshot.bytes)
        self.__dict__.pop("components", None)
        self.pending = pending(self.path)
        self.latest_valid = False

    @property
    def buffer(self):
        return sum(size for _, _, size in self.pending.values())

    def resume(self, room):
        """Reopen after admission. Both rounds of local arrays and the
        retained panel search already fit in chromosome.workspace.
        """
        for slot in self.pending:
            try:
                with slot.open("rb") as file:
                    (rows, archive), body = _pending_index(file, self.snapshot)
                    if room is not None:
                        admitted = PanelRoom.limits(room)
                        if not admitted.covers(rows, archive):
                            raise LargerPanel(rows, archive=archive)
                    raw = records._load(body, file.fileno(), self.distribute)
            except ValueError as error:
                warnings.warn(f"Ignoring unusable assembly progress at {slot} ({error})")
                continue
            rounds, search = _metadata(raw, writing=False)
            rounds = [(row, {i: local_store._release(r) for i, r in delta.items()})
                      for row, delta in rounds]
            if isinstance(search, dict):
                search["children"] = [Child(*row) for row in search["children"]]
                search["completed"] = tuple((Child(*child), row, saved)
                                            for child, row, saved in search["completed"])
                if search["root"] is not None:
                    search["root"] = _start(search["root"])
                    self.stats["root_start_reused"] = 1
                search = Continuation(**search)
                self.stats["levels_reused"] = len(search.events)
            elif search is not None:
                winner, events, rivals = search
                search = Panel(*winner), events, [Panel(*r) for r in rivals]
            self.latest_valid = slot == _slots(self.path)[0]
            self.stats.update(resumed_component=self.snapshot.components,
                              feedback_reused=len(rounds), panels_reused=int(isinstance(search, tuple)))
            return rounds, search
        if self.pending:
            warnings.warn(f"Restarting assembly component {self.snapshot.components} at {self.path}")
        return [], None

    @contextmanager
    def levels(self, rounds, resume):
        """Use the clock normally. Before readmission, release no unsaved level."""
        try:
            yield dict(resume=resume, checkpoint=lambda state: self.save(rounds, state))
        except (LargerPanel, LargerMesh):
            self._flush()
            raise

    def _flush(self):
        if self.deferred is not None:
            self._publish(*self.deferred)

    def save(self, rounds, search):
        # A new checkpoint supersedes the previous one. A memory replan
        # must preserve the latest complete round or level even before
        # the normal publication interval.
        if monotonic()-self.last < self.interval:
            self.deferred = rounds, search
            return False
        self._publish(rounds, search)
        return True

    def _publish(self, rounds, search):
        latest, previous = _slots(self.path)
        # On recovery from the previous generation, never rotate a damaged
        # latest file onto the sole usable copy.
        rows, archive = _saved_rows(rounds, search)
        # A named level record distinguishes a continuation from the
        # complete (winner, events, rivals) tuple in the same two slots.
        if isinstance(search, Continuation):
            search = vars(search).copy()
            if search["root"] is not None:
                search["root"], width = _start_record(search["root"])
                rows = max(rows, width)
        key = self.snapshot.key, self.snapshot.components, (rows, archive)
        value = key, _metadata((rounds, search), writing=True)
        self.stats["progress_bytes_written"] += records.write_payload(
            latest, value, backup=previous if self.latest_valid else None)
        self.deferred = None
        self.latest_valid = True
        self.last = monotonic()

    def _retire(self):
        self.deferred = None
        if self.latest_valid or self.pending:
            for slot in _slots(self.path):
                slot.unlink(missing_ok=True)
            self.pending.clear()
            self.latest_valid = False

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
        self._retire()
        self.last = monotonic()

    def finish(self, assembly):
        if self.snapshot.complete or len(assembly.components) != self.snapshot.components:
            raise ValueError("assembly and committed components differ")
        start = records._begin(self.file, _VERSION)
        records._publish(self.file, start, [self.snapshot.arrays, self.snapshot.table_bytes, None])
        self.snapshot = replace(self.snapshot, complete=True, bytes=self.file.tell())
        self._retire()


@contextmanager
def writing(path, key, *, threads=1, progress_minutes=5, client=None):
    """Acquire the publication claim before inspecting the recoverable prefix."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with runs._exclusive(path.parent, client=client), records._team(threads) as distribute:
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
            yield _Writer(file, snapshot, entries, distribute, path, progress_minutes)


def verify(path, key, *, threads=1, provisional=None):
    """Read every committed island, including a prefix copied during a run."""
    with Path(path).open("rb", buffering=0) as file, records._team(threads) as distribute:
        snapshot, entries = _snapshot(file, key)
        for component in _components(file, entries, distribute):
            del component
    for source, (inode, length, _) in (provisional or {}).items():
        dest = path.with_name(source.name)
        if not runs._copy_bytes(source, dest, length, inode=inode):
            continue  # A live writer advanced beyond the requested cut.
        try:
            with dest.open("rb") as file:
                _pending_index(file, snapshot, verify=True)
        except ValueError as error:
            warnings.warn(f"Skipping unusable assembly progress at {source} ({error})")
            dest.unlink()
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
