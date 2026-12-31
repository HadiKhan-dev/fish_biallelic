"""Checked observation windows and portable, typed checkpoint files.

A group is a header, independent Zstandard chunks and an index. Write
the group once, sync it, then publish one byte. The owner holds flock for
the entire stream. A reader walks the committed headers once and uses
positional reads, so later appends never change its snapshot. Requires
coherent POSIX locks and sync. No dependency on the source or on pickle.
"""

import fcntl
import json
import os
from bisect import bisect_right
from compression import zstd
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import batched
from math import prod
from operator import index
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory
from zlib import crc32

import numpy as np

from ._arrays import DENSE_DEPTH
from .resources import resolve_cpus

_OBS, _PAYLOAD = b"HLOBS004", b"HLDAT001"
_PENDING, _DONE = b"\x5a", b"\xa5"
_HEADER = Struct("<QQI")  # index offset and length, index CRC
# Observation headers additionally describe the optional axes JSON (length,
# CRC, sample count), cumulative site count, chromosome completion,
# inclusive scan end in bp, cumulative exclusions and deep AD cells,
# and end of atomic batch.
_OBS_HEADER = Struct("<QQIQIQQ?5Q?")
_STOP = Struct("<q")
_ENTRY = Struct("<qII")  # compressed chunk offset, byte length and CRC
_GROUP = 256 << 10  # cap the writer's index buffer, or one larger tile
_CRC = Struct("<I")

# One AD chunk is at most 512 KiB. Keep the marker axis separate so
# reading coordinates or the map never needs to decode sample data.
_ROWS, _COLS = 128, 512
_CHUNK = _ROWS * _COLS * 2 * 4
_AXIS = np.dtype([("positions_bp", "<i8"), ("ref", "S1"), ("alt", "S1"),
                  ("intervals_morgans", "<f8"), ("fallback_bp", "<i8")])
_GAPS = ("intervals_morgans", "fallback_bp")


@contextmanager
def _team(threads):
    """The calling thread processes one chunk in each ordered batch."""
    n = resolve_cpus(threads)
    if n == 1:
        yield map
        return

    with ThreadPoolExecutor(n - 1) as pool:
        def distribute(function, items):
            for batch in batched(items, n, strict=False):
                futures = [pool.submit(function, item) for item in batch[1:]]
                try:
                    yield function(batch[0])
                    for future in futures:
                        yield future.result()
                except BaseException:
                    # A shared team may outlive this file descriptor.
                    # Never allow an old read or write on a reused fd.
                    wait(futures)
                    raise

        yield distribute


def _encode(array):
    data = zstd.compress(np.ascontiguousarray(array), level=1)
    return data, crc32(data)


def _checked(fd, entry):
    offset, size, code = entry
    data = os.pread(fd, size, offset)
    if len(data) != size or crc32(data) != code:
        raise ValueError("damaged checkpoint data")
    return data


def _put(file, packet):
    data, code = packet
    start = file.tell()
    file.write(data)
    return start, len(data), code


def _begin(file, version):
    start = file.tell()
    file.write(version + _PENDING)
    header = _OBS_HEADER if version == _OBS else _HEADER
    file.seek(header.size + _CRC.size, os.SEEK_CUR)
    return start


def _seal(file, start, header, first, commit):
    """Only the first flag exposes the whole batch, after its data sync."""
    end = file.tell()
    flag = start + len(_OBS)
    file.seek(flag)
    file.write(_PENDING if start == first else _DONE)
    file.write(header + _CRC.pack(crc32(header)))
    file.seek(end)
    if commit:
        _commit_frames(file, first)


def _commit_frames(file, first):
    """Expose the ordered group only after every frame is durable."""
    end = file.tell()
    file.flush()
    os.fdatasync(file.fileno())
    file.seek(first + len(_OBS))
    file.write(_DONE)
    file.flush()
    os.fdatasync(file.fileno())
    file.seek(end)


def _publish(file, start, metadata, *, first=None):
    table = json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode()
    header = _HEADER.pack(file.tell(), len(table), crc32(table))
    file.write(table)
    _seal(file, start, header, start if first is None else first, first is None)


def _frames(file, version):
    """Walk only fixed-size headers. No array, index or axis reads."""
    fd = file.fileno()
    header = _OBS_HEADER if version == _OBS else _HEADER
    prefix = len(version) + 1 + header.size + _CRC.size
    offset = 0
    inside_batch = False
    while True:
        raw = os.pread(fd, prefix, offset)
        if not raw or len(raw) <= len(version) and version.startswith(raw):
            break
        if not raw.startswith(version):
            raise ValueError("incompatible checkpoint version")
        flag = raw[len(version):len(version) + 1]
        if flag == _PENDING:
            break
        head = raw[len(version) + 1:-4]
        if len(raw) != prefix or flag != _DONE or crc32(head) != _CRC.unpack(raw[-4:])[0]:
            raise ValueError("damaged checkpoint header")
        entry = header.unpack(head)
        # A bounded index may roll over before the last tile of a scan.
        # Its intermediate cursor cannot be used to resume a truncated file.
        inside_batch = version == _OBS and not entry[-1]
        offset = entry[0] + entry[1] + (entry[3] if version == _OBS else 0)
        yield offset, entry
    if inside_batch:
        raise ValueError("truncated observation batch")


def _index_cost(frame):
    # Packed index plus its transient concatenation, a NumPy view per
    # group, and parsing space for escaped identifiers and Python strings.
    return 2 * frame[1] + 512 + 12 * frame[3] + 128 * frame[5] + (16384 if frame[3] else 0)


def observation_plan(path):
    """Index bytes, samples, sites and sparse AD bound, from fixed headers only."""
    size = samples = retained = deep = 0
    try:
        with Path(path).open("rb") as file:
            for _, frame in _frames(file, _OBS):
                size += _index_cost(frame)
                samples += frame[5]
                retained, deep = frame[6], frame[-2]  # Both cumulative.
    except FileNotFoundError:
        pass
    return size, samples, retained, deep


def index_plan(path):
    """Return index bytes, sample count and committed sites from fixed headers."""
    return observation_plan(path)[:3]


def estimated_index_bytes(path):
    """Plan an observation reader or resume from fixed headers only.

    An absent file or an uncommitted first group costs zero. Pass this
    estimate as index_bytes after admission to check for a growing file.
    """
    return index_plan(path)[0]


def publication_bytes(samples):
    """Additional writer scratch for bounded index groups and sample IDs."""
    entries = 1 + (len(samples) + _ROWS - 1) // _ROWS
    packed = max(_GROUP, _STOP.size + entries * _ENTRY.size)
    # Include bytearray growth, buffered I/O, the sample lookup set and
    # simultaneous JSON strings and bytes, including Unicode escapes.
    return 2 * packed + (64 << 10) + 256 * len(samples) + 32 * sum(map(len, samples))


def _sync_parent(path):
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@dataclass(frozen=True)
class PackedBlock:
    """One bounded worker result. nbytes counts compressed chunk bytes."""

    contig: str
    samples: tuple[str, ...]
    sites: int
    previous_bp: int | None
    first_bp: int
    last_bp: int
    chunks: tuple
    deep: tuple[int, ...]

    @property
    def nbytes(self):
        return sum(len(data) for data, _ in self.chunks)


def _tiles(axis, ad):
    for col in range(0, len(axis), _COLS):
        yield axis[col:col + _COLS]
        for row in range(0, len(ad), _ROWS):
            yield ad[row:row + _ROWS, col:col + _COLS]


def _pack_axis(block):
    bp, ad = block.positions_bp, block.ad
    n = len(bp)
    start = int(block.previous_bp is None)
    if (not n or bp.dtype != np.int64 or bp.shape != (n,) or len(block.ref) != n or len(block.alt) != n
            or ad.dtype != np.int32 or ad.shape != (len(block.samples), n, 2)
            or block.intervals_morgans.dtype != np.float64 or block.fallback_bp.dtype != np.int64
            or any(getattr(block, key).shape != (n - start,) for key in _GAPS)):
        raise ValueError("expected a nonempty VariantBlock with matching axes and dtypes")
    axis = np.empty(n, dtype=_AXIS)
    axis["positions_bp"] = bp
    for name in ("ref", "alt"):
        axis[name] = np.frombuffer(getattr(block, name).encode("ascii"), dtype="S1")
    for name in _GAPS:
        axis[name][0] = 0  # no gap before the first marker of a chromosome
        axis[name][start:] = getattr(block, name)
    return axis


def _deep(ad):
    # Both signed int32 counts can be maximal. Avoid adding them in int32.
    ref, alt = ad[..., 0], ad[..., 1]
    return int(np.count_nonzero((ref >= 0) & (alt >= 0) & (ref > DENSE_DEPTH - alt)))


def _pack(block, distribute):
    def encode(tile):
        # Axis and count tiles are already independent bounded jobs.
        return _encode(tile), _deep(tile) if tile.ndim == 3 else 0

    axis = _pack_axis(block)
    bp = block.positions_bp
    chunks, deep = zip(*distribute(encode, _tiles(axis, block.ad)), strict=True)
    return PackedBlock(block.contig, tuple(block.samples), len(bp), block.previous_bp, int(bp[0]), int(bp[-1]),
                       chunks, deep)


def pack_block(block, *, threads=1) -> PackedBlock:
    """Compress a bounded VariantBlock for ordered handoff from an admitted worker."""
    with _team(threads) as distribute:
        return _pack(block, distribute)


def _indices(selection, length, shift=0):
    if selection is None:
        return range(shift, shift + length)
    if isinstance(selection, slice):
        start, stop, step = selection.indices(length)
        if step == 1:
            return range(start + shift, stop + shift)
        return np.arange(start + shift, stop + shift, step, dtype=np.intp)
    a = np.asarray(selection)
    if a.ndim != 1 or a.size and (a.dtype.kind not in "iu" or a.min() < -length or a.max() >= length):
        raise IndexError("expected a vector of in-range integer indices")
    a = a.astype(np.intp, copy=True)
    a[a < 0] += length
    return a + shift


def _pieces(indices, stops):
    """Yield tile, local indices and destinations. Only row stops have a fixed stride."""
    if not len(indices):
        return
    width = stops.step if isinstance(stops, range) else None
    if isinstance(indices, range):
        left = indices.start
        i = left // width if width is not None else bisect_right(stops, left)
        while left < indices.stop:
            base = stops[i - 1] if i else 0
            right = min(stops[i], indices.stop)
            yield i, slice(left - base, right - base), slice(left - indices.start, right - indices.start)
            left = right
            i += 1
    else:
        # Stable integer radix sort groups each tile's destinations together.
        order = np.argsort(indices, kind="stable")
        start = 0
        if width is not None:
            # Fixed sample batches take one linear pass, even for a permutation
            # hitting every batch. The last batch can be shorter than width.
            batches, local = np.divmod(indices[order], width)
            ends = np.flatnonzero(batches[1:] != batches[:-1]) + 1
            for stop in np.append(ends, len(order)):
                yield int(batches[start]), local[start:stop], order[start:stop]
                start = stop
            return
        values = indices[order]
        while start < len(order):
            i = bisect_right(stops, values[start])
            stop = values.searchsorted(stops[i])
            base = stops[i - 1] if i else 0
            yield i, values[start:stop] - base, order[start:stop]
            start = stop


def _outer(rows, cols):
    if isinstance(rows, np.ndarray) and isinstance(cols, np.ndarray):
        rows = rows[:, None]
    return rows, cols


def _bounded(src, dst, width):
    # Repeated indices can make a gather much larger than its source chunk.
    if isinstance(src, slice) or len(src) <= width:
        yield src, dst
    else:
        for i in range(0, len(src), width):
            yield src[i:i + width], dst[i:i + width]


class ObservationReader:
    """Immutable snapshot. Returned arrays own their values and survive close.

    scanned_bp is the inclusive physical end, possibly beyond the last SNP.
    dropped counts non-SNPs, multiallelic records and duplicate SNP copies.
    """

    def __init__(self, file, input_id, distribute, index_bytes, metadata_only=False):
        self._file, self._map = file, distribute
        self.input_id = input_id
        self.contig = self.samples = None
        self.complete = False
        self.sites = self.committed_bytes = self.index_bytes = 0
        self.scanned_bp = self.deep_cells = 0
        self.dropped = (0, 0, 0)
        self._stops, self._chunks = [], None if metadata_only else []
        fd = file.fileno()
        groups = []
        for end, frame in _frames(file, _OBS):
            if self.complete:
                raise ValueError("unexpected records after completed chromosome")
            self.index_bytes += _index_cost(frame)
            if index_bytes is not None and self.index_bytes > index_bytes:
                raise MemoryError("observation index exceeds reserved bytes")
            offset, length, _, size, code, count, self.sites, self.complete, self.scanned_bp = frame[:9]
            self.dropped, self.deep_cells = frame[9:-2], frame[-2]
            if not self.committed_bytes:
                saved, self.contig, samples = json.loads(_checked(fd, (offset + length, size, code)))
                if input_id is not None and input_id != saved:
                    raise ValueError("observation input identity mismatch")
                if len(samples) != count:
                    raise ValueError("damaged observation axes")
                self.input_id = saved
                self.samples = tuple(samples)
                # Same layout as _STOP followed by _ENTRY for markers
                # and for each AD row batch. No Python object per entry.
                parts = 1 + (count + _ROWS - 1) // _ROWS
                chunk = np.dtype([("offset", "<i8"), ("bytes", "<u4"), ("crc", "<u4")])
                dtype = np.dtype([("stop", "<i8"), ("chunks", chunk, (parts,))])
            if length and not metadata_only:
                groups.append(np.frombuffer(_checked(fd, frame[:3]), dtype))
            self.committed_bytes = end
        if self.committed_bytes > os.fstat(fd).st_size:
            raise ValueError("truncated observation checkpoint")
        if groups:
            table = groups[0] if len(groups) == 1 else np.concatenate(groups)
            self._stops, self._chunks = table["stop"], table["chunks"]

    def _data(self):
        if self._chunks is None:
            raise ValueError("closed or metadata-only observation reader")
        return self._chunks

    @property
    def tile_count(self):
        """Number of stored site tiles, in marker order."""
        return len(self._data())

    def tile(self, i):
        """Read one aligned site tile and stream its read-only AD sample batches.

        Return the first site index, a structured marker vector and a one-pass
        iterator. Each marker carries its preceding gap. Omit the first gap
        when the site index is zero, as that marker has no predecessor.
        Consume the iterator within the reader context.
        """
        fd = self._file.fileno()
        parts = self._data()[i]
        markers = np.frombuffer(zstd.decompress(_checked(fd, parts[0])), _AXIS)
        # An unfinished iterator must not retain views into the packed index.
        depths = (np.frombuffer(zstd.decompress(_checked(fd, self._data()[i, j])), "<i4").reshape(-1, len(markers), 2)
                  for j in range(1, len(parts)))
        return self._stops[i] - len(markers), markers, depths

    def verify(self, *, tile=None, distribute=None):
        """Check the requested payloads and return the last verified marker bp, if any."""
        fd = self._file.fileno()
        chunks = self._data()
        groups = chunks if tile is None else (chunks[tile],)
        if not len(groups):
            return None
        # Only the last group supplies the bridge to the next marker.
        # Group consecutive checks in a task, retaining one blob at a time.
        endpoint = groups[-1][0][0]

        def check(entries):
            last = None
            for entry in entries:
                payload = _checked(fd, entry)
                if entry[0] == endpoint:
                    axis = np.frombuffer(zstd.decompress(payload), _AXIS)
                    last = int(axis[-1]["positions_bp"])
            return last

        dispatch = self._map if distribute is None else distribute
        entries = (e for group in groups for e in group)
        bp = None
        for last in dispatch(check, batched(entries, 16)):
            if last is not None:
                bp = last
        return bp

    def read(self, name, *, samples=None, sites=None, out=None):
        """Read a VariantBlock field. AD axes are sample, site, REF/ALT.

        Other fields are vectors, with S1 bases and L−1 gaps in Morgans
        or fallback bp. Slices or integer vectors select each axis
        independently, preserving repeats, negatives and order. Supply
        a writable matching array to avoid allocating the result.
        """
        fd = self._file.fileno()
        chunks = self._data()
        shift = int(name in _GAPS)
        cols = _indices(sites, max(0, self.sites - shift), shift)
        if name == "ad":
            n = len(self.samples)
            rows = _indices(samples, n)
            row_stops = range(_ROWS, n + _ROWS, _ROWS)
            pieces = list(_pieces(rows, row_stops))
            shape, dtype = (len(rows), len(cols), 2), np.dtype("<i4")
        else:
            if samples is not None:
                raise ValueError("only AD has a sample axis")
            shape, dtype = (len(cols),), _AXIS[name]
        if out is None:
            result = np.empty(shape, dtype=dtype)
        elif (not isinstance(out, np.ndarray) or out.dtype != dtype or out.shape != shape
              or not out.flags.writeable or not (out.flags.c_contiguous or out.flags.f_contiguous)):
            raise ValueError("expected a contiguous writable output with matching dtype and shape")
        else:
            result = out

        def tasks():
            for i, local, dest in _pieces(cols, self._stops):
                if name == "ad":
                    for j, src, dst in pieces:
                        yield i, j + 1, local, dest, src, dst
                else:
                    yield i, 0, local, dest, None, None

        def copy(task):
            i, slot, local, dest, src, dst = task
            raw = zstd.decompress(_checked(fd, chunks[i][slot]))
            if slot:
                width = self._stops[i] - (self._stops[i - 1] if i else 0)
                data = np.frombuffer(raw, dtype=dtype).reshape(-1, width, 2)
                for a, b in _bounded(src, dst, _ROWS):
                    for x, y in _bounded(local, dest, _COLS):
                        result[_outer(b, y)] = data[_outer(a, x)]
            else:
                data = np.frombuffer(raw, dtype=_AXIS)[name]
                for x, y in _bounded(local, dest, _COLS):
                    result[y] = data[x]

        for _ in self._map(copy, tasks()):
            pass
        if out is None:
            result.flags.writeable = False
        return result

    def block(self, start, stop):
        """Rebuild [start, stop) in source order, including the previous gap."""
        from .variants import VariantBlock

        start, stop = index(start), index(stop)
        if not 0 <= start <= stop <= self.sites:
            raise IndexError("site window outside committed chromosome")
        left = max(0, start - 1)
        bp = self.read("positions_bp", sites=slice(left, stop))
        previous = int(bp[0]) if start else None
        bases = (self.read(key, sites=slice(start, stop)).tobytes().decode("ascii") for key in ("ref", "alt"))
        return VariantBlock(self.contig, self.samples, bp[start - left:], *bases,
                            self.read("ad", sites=slice(start, stop)), previous,
                            *(self.read(key, sites=slice(left, max(left, stop - 1))) for key in _GAPS))


class IncompleteObservation(ValueError):
    """The requested commitment boundary has not been published yet."""


@contextmanager
def observation_reader(path, input_id=None, *, partial=False, threads=1, index_bytes=None, metadata_only=False):
    """Use partial=True for a committed prefix, metadata_only=True for status.

    A metadata-only reader checks the axes and fixed headers without
    materializing the chunk directory. For array access reserve
    estimated_index_bytes(path) first and supply it as index_bytes.
    """
    with Path(path).open("rb") as file, _team(threads) as distribute:
        reader = ObservationReader(file, input_id, distribute, index_bytes, metadata_only)
        try:
            if not reader.committed_bytes or not partial and not reader.complete:
                raise IncompleteObservation("incomplete observation checkpoint")
            yield reader
        finally:
            # The caller can retain the reader after returning its index grant.
            reader._stops = reader._chunks = None


class ObservationWriter:
    """One ordered stream. Replay the source from its first marker on restart."""

    def __init__(self, path, file, input_id, distribute, index_bytes):
        self._path, self._file, self._map = path, file, distribute
        self._old = old = ObservationReader(file, input_id, distribute, index_bytes)
        self._header = None
        self._tiles = bytearray()
        self._first = self._start = None
        self._previous = None
        self._finished = False
        self.sites = 0
        self.committed = old.sites
        self._deep_cells = old.deep_cells
        self.complete = old.complete
        self.scanned_bp, self.dropped = old.scanned_bp, old.dropped
        file.seek(old.committed_bytes)
        if os.fstat(file.fileno()).st_size > old.committed_bytes:
            file.truncate()  # Only the uncommitted tail, under exclusive ownership.

    def _bind(self, contig, samples):
        old = self._old
        if old.contig is None:
            if (not contig or not samples or len(set(samples)) != len(samples)
                    or not all(isinstance(s, str) and s for s in samples)):
                raise ValueError("expected a chromosome and ordered unique sample IDs")
            old.contig, old.samples = contig, samples
            self._header = (old.input_id, contig, samples)
        elif (contig, samples) != (old.contig, old.samples):
            raise ValueError("observation axes mismatch")

    def _begin(self):
        if self._start is None:
            self._start = _begin(self._file, _OBS)
            if self._first is None:
                self._first = self._start

    def _commit(self, complete, *, publish=True):
        # A large uncommitted batch can span multiple bounded index
        # groups. Only its first flag is visible before the final sync.
        self._begin()
        axes = b"" if self._header is None else json.dumps(self._header, separators=(",", ":")).encode()
        head = _OBS_HEADER.pack(self._file.tell(), len(self._tiles), crc32(self._tiles), len(axes), crc32(axes),
                                len(self._old.samples) if axes else 0, self.sites, complete,
                                self.scanned_bp, *self.dropped, self._deep_cells, publish)
        self._file.write(self._tiles)
        self._file.write(axes)
        _seal(self._file, self._start, head, self._first, publish)
        self._start = self._header = None
        self._tiles.clear()
        if publish:
            if self._first == 0:
                _sync_parent(self._path)
            self._first = None
            self.committed = self.sites
            self.complete = complete

    def resume(self, *, distribute=None):
        """Verify a saved prefix and return its last retained bp or None for map joining.

        Call before the first append, only with an identity fully binding the
        inputs. Resume the physical scan at scanned_bp + 1, even for no SNPs.
        """
        if self.sites or self._finished:
            raise ValueError("resume before appending observations")
        self._previous = self._old.verify(distribute=distribute)
        self.sites = self.committed
        return self._previous

    def scanned(self, through_bp, dropped):
        """Stage one new physical interval before its append, even if it has no SNPs.

        Supply the inclusive end and this interval's (not_snp, multiallelic,
        duplicate) counts. Only the next committed append or finish publishes
        the cumulative totals and cursor, together with the retained markers.
        """
        if self.complete or self.sites < self.committed:
            raise ValueError("expected a new interval after the resumed prefix")
        through_bp = index(through_bp)
        counts = tuple(map(index, dropped))
        if through_bp < self.scanned_bp or min(counts) < 0:
            raise ValueError("expected ordered scan intervals and nonnegative exclusions")
        self.dropped = tuple(a + b for a, b in zip(self.dropped, counts, strict=True))
        self.scanned_bp = through_bp

    def append(self, block, *, commit=True):
        """Store a VariantBlock. Pass commit=False to group with the next commit or finish."""
        self.append_packed(_pack(block, self._map), commit=commit)

    def append_packed(self, packet, *, commit=True, bridge=None):
        """Store a worker's packed block without decoding new depths.

        For independently projected pieces whose previous_bp is None,
        supply the joining (interval_morgans, fallback_bp) after the first.
        """
        if self._finished:
            raise ValueError("observation writer already finished")
        self._bind(packet.contig, packet.samples)
        prior = self._previous
        if bridge is None:
            if prior != packet.previous_bp:
                raise ValueError("observation stream missing its preceding marker")
        elif prior is None or packet.previous_bp is not None:
            raise ValueError("unexpected observation bridge")
        if prior is not None and packet.first_bp <= prior:
            raise ValueError("observation blocks out of order")
        if self.complete and self.sites + packet.sites > self.committed:
            raise ValueError("more sites than completed observation checkpoint")
        size = 1 + (len(packet.samples) + _ROWS - 1) // _ROWS
        for i, chunks in enumerate(batched(packet.chunks, size, strict=True)):
            width = min(_COLS, packet.sites - i * _COLS)
            if not i and bridge is not None:
                axis = np.frombuffer(zstd.decompress(chunks[0][0]), dtype=_AXIS).copy()
                axis["intervals_morgans"][0], axis["fallback_bp"][0] = bridge
                chunks = (_encode(axis), *chunks[1:])
            overlap = min(width, max(self._old.sites - self.sites, 0))
            if overlap > 0:
                chunks, deep = self._replay(chunks, width, overlap)
            else:
                deep = sum(packet.deep[i * size:(i + 1) * size])
            if overlap < width:
                if self._tiles and len(self._tiles) + _STOP.size + size * _ENTRY.size > _GROUP:
                    self._commit(False, publish=False)
                self._begin()
                self._deep_cells += deep
                self._tiles.extend(_STOP.pack(self.sites + width))
                for pair in chunks:
                    self._tiles.extend(_ENTRY.pack(*_put(self._file, pair)))
            self.sites += width
        self._previous = packet.last_bp
        # A direct append has no separate scan information. Replaying a saved
        # marker prefix must never move the physical cursor backwards.
        self.scanned_bp = max(self.scanned_bp, packet.last_bp)
        if commit and self._start is not None:
            self._commit(False)

    def _replay(self, chunks, width, overlap):
        """Compare the old prefix even when source and saved tile boundaries differ."""
        old = self._old.block(self.sites, self.sites + overlap)
        expected = _pack_axis(old)
        rest = []
        deep = 0
        for slot, (data, _) in enumerate(chunks):
            raw = zstd.decompress(data)
            if not slot:
                values = np.frombuffer(raw, _AXIS)
                same = np.array_equal(values[:overlap], expected)
                tail = values[overlap:]
            else:
                row = (slot - 1) * _ROWS
                values = np.frombuffer(raw, "<i4").reshape(-1, width, 2)
                same = np.array_equal(values[:, :overlap], old.ad[row:row + _ROWS])
                tail = values[:, overlap:]
                deep += _deep(tail)
            if not same:
                raise ValueError("changed data in committed observation prefix")
            if overlap < width:
                rest.append(_encode(tail))
        return rest, deep

    def finish(self, *, contig=None, samples=None):
        """Seal all groups. For an empty chromosome supply both axes explicitly."""
        if self._finished:
            return
        if contig is not None or samples is not None or not self.sites and not self.complete:
            self._bind(contig, tuple(samples) if samples is not None else ())
        if self.sites < self.committed:
            raise ValueError("fewer sites than committed observation prefix")
        if not self.complete:
            self._commit(True)
        self._finished = True


@contextmanager
def observation_writer(path, input_id, *, threads=1, index_bytes=None):
    """Claim a single chromosome. A competing writer raises BlockingIOError.

    Supply the same input identity on restart. Explicitly finish after the
    final block. A run must also pass the source reader's EOF checks before
    using the products of that stream. The caller reserves threads including
    the calling thread, input and packed blocks, and codec scratch. Also
    reserve estimated_index_bytes(path) and publication_bytes(samples).
    Pass only the former value as index_bytes.
    """
    if not isinstance(input_id, str) or not input_id:
        raise ValueError("expected a nonempty observation input identity")
    path = Path(path)
    with _team(threads) as distribute, os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT, 0o666), "r+b") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield ObservationWriter(path, file, input_id, distribute, index_bytes)


def _store(value, file, distribute):
    """Tag containers so dictionaries need no reserved keys."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.fields or not value.dtype.itemsize:
            raise TypeError("expected a fixed-width plain array")
        order = "F" if value.flags.f_contiguous and not value.flags.c_contiguous else "C"
        # ravel() on a strided input would materialize a second full array.
        flat = value.ravel(order=order) if value.flags.forc else value.flat
        step = max(1, _CHUNK // value.itemsize)
        chunks = (flat[i:i + step].view(np.uint8) for i in range(0, value.size, step))
        entries = [_put(file, data) for data in distribute(_encode, chunks)]
        return {"array": [value.dtype.str, value.shape, order, value.flags.writeable, entries]}
    if isinstance(value, dict):
        return {"dict": [[_store(k, file, distribute), _store(v, file, distribute)] for k, v in value.items()]}
    if isinstance(value, (tuple, list)):
        return {"tuple" if isinstance(value, tuple) else "list": [_store(v, file, distribute) for v in value]}
    return value


def _load(value, fd, distribute):
    if not isinstance(value, dict):
        return value
    if "array" in value:
        dtype, shape, order, writable, entries = value["array"]
        a = np.empty(shape, dtype=dtype, order=order)
        raw = memoryview(a.ravel(order=order).view(np.uint8))
        stride = max(1, _CHUNK // a.itemsize) * a.itemsize

        def copy(item):
            i, entry = item
            raw[i * stride:(i + 1) * stride] = zstd.decompress(_checked(fd, entry))

        for _ in distribute(copy, enumerate(entries)):
            pass
        a.flags.writeable = writable
        return a
    if "dict" in value:
        return {_load(k, fd, distribute): _load(v, fd, distribute) for k, v in value["dict"]}
    if "tuple" in value:
        return tuple(_load(v, fd, distribute) for v in value["tuple"])
    return [_load(v, fd, distribute) for v in value["list"]]


def write_payload(path, value, *, backup=None, threads=1) -> int:
    """Atomically replace a standalone typed payload. Return exact bytes on disk.

    Supply nested dicts, lists, tuples, finite JSON scalars and fixed-width
    plain ndarrays. Preserve C/F order and read-only flags. Strided views
    become contiguous. A supplied backup receives the previous generation
    on the same filesystem. Use one owner per destination.
    """
    path = Path(path)
    if backup is not None and path.resolve() == Path(backup).resolve():
        raise ValueError("choose a distinct backup path")
    with TemporaryDirectory(dir=path.parent) as directory, _team(threads) as distribute:
        staged = Path(directory) / "new"
        with staged.open("xb") as file:
            start = _begin(file, _PAYLOAD)
            _publish(file, start, _store(value, file, distribute))
            size = file.tell()
        if backup is not None and path.exists():
            previous = Path(directory) / "old"
            os.link(path, previous)
            os.replace(previous, backup)
            _sync_parent(Path(backup))
        os.replace(staged, path)
        _sync_parent(path)
        return size


def _payload_index(file, *, visit=None):
    record = next(_frames(file, _PAYLOAD), None)
    if record is None or record[0] != os.fstat(file.fileno()).st_size:
        raise ValueError("incomplete standalone checkpoint")
    return json.loads(_checked(file.fileno(), record[1]), object_hook=visit)


def payload_info(path):
    """Key, stored bytes and array bytes, inspected on the same opened file.

    The array count excludes Python object overhead and reader workspace.
    """
    total = 0

    def count(entry):
        nonlocal total
        if "array" in entry:
            dtype, shape, *_ = entry["array"]
            total += np.dtype(dtype).itemsize * prod(shape)
        return entry

    # A copy can hold a replaceable snapshot open through transfer.
    with (nullcontext(path) if hasattr(path, "fileno") else Path(path).open("rb")) as file:
        key, _ = _payload_index(file, visit=count)["tuple"]
        return _load(key, file.fileno(), map), os.fstat(file.fileno()).st_size, total


def read_payload(path, *, threads=1):
    """Decode a standalone payload under the current thread grant."""
    with Path(path).open("rb") as file, _team(threads) as distribute:
        return _load(_payload_index(file), file.fileno(), distribute)
