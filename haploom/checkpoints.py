"""Incremental storage for conditional ancestry on a supplied panel."""

import fcntl
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from struct import Struct
from time import monotonic, sleep
from zlib import crc32

import numpy as np

from .ancestry import Ancestry
from .execution import _run
from .locking import _claim, _lock

# This version binds the file layout AND the conditional calculation.
# Bump it when either changes. All stored numerics are little-endian.
_VERSION = b"HPAINT01"
_HEADER = Struct("<8s32s32sQQQQ")
_ENTRY = Struct("<QI")  # sample count and CRC of the four result buffers
_CRC = Struct("<I")
_START = Struct("<Q")
_HEAD = _HEADER.size + _CRC.size
_SLOT = _ENTRY.size + _CRC.size
_FREE, _DONE = b"\x5a", b"\xa5"
# An interior slot is a hint only. A durable range always requires the
# publication byte and checked descriptor at its start, including on retry.
_INTERIOR = Struct("<8sQ")
_LOCK = Struct("@hhqqi4x")  # Linux LP64 struct flock


def _path(directory, name):
    if not isinstance(name, str) or not name:
        raise ValueError("supply nonempty chromosome names")
    key = sha256(name.encode("utf-8")).hexdigest()
    return Path(directory) / (key + ".paint")


def _identity(options, inputs):
    # Bind original binary64 inputs before platform-dependent log and
    # exponential operations. Shapes and name are in the checked header.
    panel, data, _, _, _, query, _ = inputs
    digest = sha256()
    for a, dtype in ((panel, "i1"), (data, "<f8"), (options["weights"], "<f8"),
                     (options["intervals_morgans"], "<f8"),
                     (options["rate_per_morgan"], "<f8"), (query, "<i8")):
        digest.update(np.ascontiguousarray(a, dtype=dtype))
    return digest.digest()


def _write(file, data):
    view = memoryview(data).cast("B")
    while view:
        n = file.write(view)
        if not n:
            raise OSError("short checkpoint write")
        view = view[n:]


def _read(file, data):
    view = memoryview(data).cast("B")
    while view:
        n = file.readinto(view)
        if not n:
            raise ValueError("truncated ancestry checkpoint")
        view = view[n:]


def _check(record, seed=0):
    data, code = record[:-4], record[-4:]
    if crc32(data, seed) != _CRC.unpack(code)[0]:
        raise ValueError("damaged ancestry checkpoint metadata")
    return data


@dataclass(frozen=True)
class _Layout:
    n: int
    length: int
    k: int
    queries: int

    def offset(self, sample):
        size = 8 * (4 * self.length + self.queries * self.k**2)
        return _HEAD + (1 + _SLOT) * self.n + sample * size

    def allocate(self, n):
        shapes = ((n,), (n, self.length, 3), (n, self.length - 1), (n, self.queries, self.k, self.k))
        return Ancestry(*(np.empty(shape, dtype="<f8") for shape in shapes))


def _create(path, header, n, timeout):
    # A stopped initialization can leave only a provisional prefix. The
    # writer owns this staging name until publication in the same directory.
    start = header + _CRC.pack(crc32(header)) + _FREE * n + bytes(_SLOT * n)
    stage = path.with_suffix(".initializing")
    with stage.open("a+b") as file:
        deadline = monotonic() + timeout
        while True:
            try:
                _lock(file)
                break
            except BlockingIOError:
                if monotonic() >= deadline:
                    raise TimeoutError(f"ancestry initialization still active for {path}") from None
                sleep(0.01)
        # A peer may have renamed this very inode while we waited or
        # published the product just before we opened the staging name.
        try:
            path.stat()
        except FileNotFoundError:
            pass
        else:
            return False
        file.seek(0)
        prefix = file.read(len(start) + 1)
        if not start.startswith(prefix):
            raise ValueError("conflicting unfinished ancestry header")
        _write(file, memoryview(start)[len(prefix):])
        file.flush()
        os.fsync(file.fileno())
        stage.rename(path)
        return True


def _index(file, path, expected=None):
    header = bytearray(_HEAD)
    _read(file, header)
    raw = _check(header)
    version, key, _, *dims = _HEADER.unpack(raw)
    if version != _VERSION or key != bytes.fromhex(path.stem) or expected is not None and raw != expected:
        raise ValueError("incompatible ancestry checkpoint or changed inputs")
    layout = _Layout(*dims)
    return layout, _runs(file, layout, 0, layout.n)


def _runs(file, layout, start, stop):
    """Published runs touching [start, stop), including a crossing left edge."""
    # Snapshot publication bytes first. Concurrent later publications
    # write only to uncommitted regions invisible to this reader. Check
    # length afterwards since a newly seen marker may extend the file.
    n = stop - start
    flags, table = bytearray(n), bytearray(n * _SLOT)
    file.seek(_HEAD + start)
    _read(file, flags)
    base = _HEAD + layout.n
    file.seek(base + start * _SLOT)
    _read(file, table)
    # Our plan can predate a competing batch covering the start. Never
    # scan back to row zero. Ignore a stale link left by an interrupted
    # publication unless its head really commits this row.
    previous = None
    if start and flags[0] == _FREE[0]:
        tag, head = _INTERIOR.unpack_from(table)
        if tag == _VERSION and head < start:
            file.seek(_HEAD + head)
            if file.read(1) == _DONE:
                file.seek(base + head * _SLOT)
                raw = bytearray(_SLOT)
                _read(file, raw)
                previous = head, raw
    size = os.fstat(file.fileno()).st_size
    if not layout.offset(0) <= size <= layout.offset(layout.n):
        raise ValueError("invalid ancestry checkpoint length")
    markers = np.frombuffer(flags, dtype=np.uint8)
    if not np.all((markers == _FREE[0]) | (markers == _DONE[0])):
        raise ValueError("damaged ancestry publication marker")
    runs = []
    end = 0

    def entries():
        if previous is not None:
            yield previous
        for i in np.flatnonzero(markers == _DONE[0]):
            index = int(i)
            yield start + index, table[index * _SLOT:(index + 1) * _SLOT]

    for first, raw in entries():
        count, crc = _ENTRY.unpack(_check(raw, crc32(_START.pack(first))))
        if first < end or not 0 < count <= layout.n - first or layout.offset(first + count) > size:
            raise ValueError("invalid or truncated ancestry batch")
        end = first + count
        if end > start:
            runs.append((first, end, crc))
    return runs


def _verify(file, layout, runs):
    # A new grant can be smaller than an earlier saved batch. Recheck
    # committed bytes once per restart with bounded transfer scratch.
    scratch = memoryview(bytearray(min(1 << 20, layout.offset(layout.n) - layout.offset(0))))
    for first, end, expected in runs:
        file.seek(layout.offset(first))
        left = layout.offset(end) - layout.offset(first)
        code = 0
        while left:
            part = scratch[:left]
            _read(file, part)
            code = crc32(part, code)
            left -= len(part)
        if code != expected:
            raise ValueError("damaged ancestry batch")


def _publish(path, layout, batches):
    with path.open("r+b", buffering=0) as file:
        for first, result in batches:
            file.seek(layout.offset(first))
            code = 0
            for array in vars(result).values():
                if array.size:
                    _write(file, array)
                    code = crc32(array, code)
            count = len(result.log_likelihood)
            record = _ENTRY.pack(count, code)
            file.seek(_HEAD + layout.n + first * _SLOT)
            head = record + _CRC.pack(crc32(record, crc32(_START.pack(first))))
            _write(file, head + _INTERIOR.pack(_VERSION, first) * (count - 1))
        os.fdatasync(file.fileno())
        # Every marked range is individually recoverable even if the
        # writer stops between two markers in the same group.
        for first, _ in batches:
            file.seek(_HEAD + first)
            _write(file, _DONE)
        os.fdatasync(file.fileno())


def _missing(start, stop, runs):
    for first, end, _ in runs:
        if first > start:
            yield start, first
        start = end
    if start < stop:
        yield start, stop


class _Claims:
    """One open description per admitted range until publication or failure."""

    def __init__(self, products):
        self.products = products
        self.held = {}
        self.verified = set()

    def take(self, name, first, stop):
        """Keep the claim or return (ready fragments, busy fragment or None)."""
        path, layout = self.products[name]
        file = path.open("r+b", buffering=0)
        key = name, first
        try:
            # Process-scoped locks would disappear when any reader closes
            # this file. OFD locks also distinguish callers in one process.
            request = _LOCK.pack(fcntl.F_WRLCK, os.SEEK_SET, first, stop - first, 0)
            try:
                fcntl.fcntl(file, fcntl.F_OFD_SETLK, request)
            except BlockingIOError:
                # A peer's batch may cover only the middle. Requeue the
                # sides now, and always re-lock before using any fragment.
                conflict = fcntl.fcntl(file, fcntl.F_OFD_GETLK, request)
                kind, _, start, length, _ = _LOCK.unpack(conflict)
                if kind == fcntl.F_UNLCK:
                    return [], (first, stop)
                left, right = max(start, first), min(start + length, stop)
                sides = [(a, b) for a, b in ((first, left), (right, stop)) if a < b]
                return sides, (left, right)

            # Another invocation may already have finished since planning.
            # Check just the locked window. A wide peer batch intersecting
            # several windows has its payload checked only once.
            runs = _runs(file, layout, first, stop)
            if runs:
                new = [run for run in runs if (name, run[0]) not in self.verified]
                if new:
                    _verify(file, layout, new)
                    os.fdatasync(file.fileno())
                    self.verified.update((name, run[0]) for run in new)
                return list(_missing(first, stop, runs)), None
            self.held[key] = file
        finally:
            if key not in self.held:
                file.close()

    def release(self, key):
        self.held.pop(key).close()

    def close(self):
        for file in self.held.values():
            file.close()


def paint_to_directory(chromosomes, directory, *, cpus, batch_size, workspace_bytes, available_bytes=None,
                       timeout_s, budget=None, cooperative=False):
    """Publish only missing sample ranges and return new row counts by chromosome.

    Supply paint_chromosomes inputs and grants. Give this run its own
    directory on a little-endian POSIX host with working flock and sync.
    By default a competing writer raises BlockingIOError. Set cooperative
    on all writers to divide even one chromosome on 64-bit Linux storage
    with coherent OFD range locks. Each invocation admits work against its
    own grant, or a shared NodeBudget within one process. Keep grants on
    the same node within its allocation. A writer without other work
    waits up to timeout_s for progress without taking over a live claim.
    Successful calls cover all requested samples and count only rows this
    invocation published. Incompatible or damaged products raise ValueError.
    Completed ranges survive later failures.
    """
    if not np.little_endian:
        raise ValueError("writing ancestry checkpoints requires a little-endian host")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    products, counts = {}, {}
    claims = _Claims(products) if cooperative else None

    def prepare(item):
        name, inputs = item
        path = _path(root, name)
        rows, data = inputs[:2]
        dims = (len(data), *rows.shape, inputs[-1])
        identity = _identity(chromosomes[name], inputs)
        header = _HEADER.pack(_VERSION, bytes.fromhex(path.stem), identity, *dims)
        # Only a missing file permits creation. A failed stat can also
        # mean a temporary filesystem error on an existing product.
        try:
            existing = path.open("r+b", buffering=0)
        except FileNotFoundError:
            if _create(path, header, len(data), timeout_s):
                return name, path, _Layout(*dims), [(0, len(data))]
            existing = path.open("r+b", buffering=0)
        with existing as file:
            layout, runs = _index(file, path, header)
            _verify(file, layout, runs)
            # An earlier writer might have exited just after setting
            # the last marker but before its second sync returned.
            os.fdatasync(file.fileno())
        return name, path, layout, list(_missing(0, layout.n, runs))

    def plan(prepared, slots):
        # Bind inputs and check independent files before starting any
        # numerical workers. Cooperative claims recheck only their range.
        if not prepared:
            return {}
        gaps = {}
        with ThreadPoolExecutor(slots) as pool:
            for name, path, layout, missing in pool.map(prepare, prepared.items()):
                products[name] = path, layout
                counts[name] = 0
                gaps[name] = missing
        os.fsync(directory_fd)
        return gaps

    def save(group):
        batches = {}
        for (name, first), result in group.items():
            batches.setdefault(name, []).append((first, result))
        for name, rows in batches.items():
            _publish(*products[name], rows)
            counts[name] += sum(len(result.log_likelihood) for _, result in rows)
            if claims is not None:
                for first, _ in rows:
                    claims.release((name, first))

    with _claim(root) as marker:
        _lock(marker, shared=cooperative)
        # Only fsync uses the directory itself. Keep the file claim
        # until every sample range is released, including on failure.
        directory_fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
        try:
            _run(chromosomes, save, cpus, batch_size, workspace_bytes, available_bytes, timeout_s, budget, plan, claims)
            return counts
        finally:
            os.close(directory_fd)
            if claims is not None:
                claims.close()


def painting_status(directory, name):
    """Snapshot structurally published rows as a fresh boolean vector without reading payloads."""
    path = _path(directory, name)
    with path.open("rb", buffering=0) as file:
        layout, runs = _index(file, path)
    status = np.zeros(layout.n, dtype=bool)
    for first, end, _ in runs:
        status[first:end] = True
    return status


def read_painting(directory, name, *, partial=False):
    """Yield (zero-based first sample, Ancestry) in row order for a snapshot.

    Incomplete products raise ValueError before delivery unless partial
    is true. Check each batch before yielding it. Exhaust to check all.
    """
    path = _path(directory, name)
    with path.open("rb", buffering=0) as file:
        layout, runs = _index(file, path)
        if not partial and any(_missing(0, layout.n, runs)):
            raise ValueError("incomplete ancestry checkpoint")
        for first, end, expected in runs:
            file.seek(layout.offset(first))
            result = layout.allocate(end - first)
            code = 0
            for array in vars(result).values():
                if array.size:
                    _read(file, array)
                    code = crc32(array, code)
            if code != expected:
                raise ValueError("damaged ancestry batch")
            del array
            yield first, result
            del result
