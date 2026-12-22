"""Payload encoding: pickle protocol 5 with array buffers in checked Blosc2-ZSTD chunks.

A payload is the protocol-5 pickle of any object, its numeric ndarray buffers written out of band:

    buffer groups   per group: buffer count, (size, read-only flag) per buffer, chunk count, then chunks;
                    small buffers are packed into groups of <= 128 MiB at 64-byte alignment, buffers of
                    >= 16 MiB form a group of their own; chunks hold <= 1 GiB of raw bytes
    metadata        the pickle stream: raw size, chunk count, chunks
    chunk           raw size, compressed size, CRC32 of the compressed bytes, Blosc2 frame

Decoding reads every buffer group into one aligned allocation and unpickles the metadata against views of it
(zero copy); `decode_items` decodes only the groups that selected entries of a dict payload use. Large payloads
overlap chunk reads, CRCs and (de)compression on a rolling pipeline of at most 1 GiB in flight, with ordered
writes; the CPU budget is the caller's ``nthreads`` (bounded by affinity).

Standalone payload files (`write_payload` / `read_payload`) hold transient state (work states, batch transport):
a small header, then one payload; they are replaced atomically and durably.
"""

from __future__ import annotations

import ctypes
import io
import math
import os
import pickle
import socket
import struct
import sys
import tempfile
import threading
import zlib
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from threading import RLock

import numpy as np

# ZSTD level 1 with per-buffer dtype itemsize shuffle: 3.7x-20.6x faster encoding than level 5
# with hardcoded typesize=8 across real evidence/painting/selection arrays for ~5% disk delta,
# while staying 100% decode-compatible with existing checkpoints (Blosc2 records typesize per chunk).
CLEVEL = 1

FAST_CLEVEL = 1


PAYLOAD_SUFFIX = ".p5.b2"

_MAGIC = b"BHDB2P52"
_HEADER = struct.Struct("<8sQQ")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_BUFFER_DESC = struct.Struct("<QB")
_CHUNK_DESC = struct.Struct("<QQI")
_BUFFER_ALIGNMENT = 64
_DIRECT_BUFFER_BYTES = 256 << 10
_GROUP_BYTES = 256 << 10
_PIPELINE_BYTES = 16 << 20
_CHUNK_BYTES = 1 << 30
_METADATA_SPOOL_BYTES = 64 << 20

# Multi-thread chunk pipelines in one process run one at a time (each uses the CPUs its caller holds).
_PARALLEL_READ_LOCK = RLock()
_BLOSC_LOCK = threading.Lock()
_BLOSC = None
_BLOSC_SLICE_FNS = None  # False when unavailable, else (getitem_fn, metainfo_fn)


def _blosc():
    """Blosc2, imported at the I/O boundary (compression libraries initialise process settings), with its process-wide
    GIL release enabled at first use. Blosc2 makes a private context per call, allowing independent
    record decodes in one process to overlap. The process-wide flag remains enabled because scoped
    restoration would race between overlapping callers."""
    global _BLOSC
    if _BLOSC is None:
        with _BLOSC_LOCK:
            if _BLOSC is None:
                import blosc2

                blosc2.set_releasegil(True)
                _BLOSC = blosc2
    return _BLOSC


def cpu_threads(nthreads) -> int:
    """A positive thread count bounded by CPU affinity; re-read live task budgets at each codec call."""
    if nthreads == 1:
        return 1
    if hasattr(nthreads, "threads"):
        nthreads = nthreads.threads()
    n = int(nthreads)
    if n <= 1:
        return 1
    return min(n, _affinity_cpus())


def thread_setting(nthreads):
    """A store's thread setting: a live CPU budget as it is (re-read at each encode/decode), else a count."""
    return nthreads if hasattr(nthreads, "threads") else max(1, int(nthreads))


def _buffer_layout(sizes):
    offsets = []
    end = 0
    for size in sizes:
        start = (end + _BUFFER_ALIGNMENT - 1) & -_BUFFER_ALIGNMENT
        if start > sys.maxsize - size:
            raise OverflowError("checkpoint buffer group is too large")
        offsets.append(start)
        end = start + size
    return offsets, end


def _aligned_buffer(nbytes):
    storage = np.empty(nbytes + _BUFFER_ALIGNMENT - 1, dtype=np.uint8)
    offset = (-storage.ctypes.data) % _BUFFER_ALIGNMENT
    return storage[offset : offset + nbytes]


# Raw bytes per Blosc thread; thread count affects execution cost, not decoded values.
# Blosc starts its threads per call: a store opened with a whole node's 112 threads spent ~8 ms per call on a small
# record (a selection round's 1,647 panel reads: 14.2 s, against 2.0 s on one thread).
_CODEC_BYTES_PER_THREAD = 1 << 20


# CPUs the calling task may borrow for a large Blosc call. The engine installs its idle-lane count
# (engine.cpu.idle_lane_cpus) at the runtime boundary; the store layer never imports the engine. Borrowing
# allows a serial task to use idle CPUs while decoding a large record.
idle_cpus = lambda: 0  # noqa: E731


def _codec_threads(nthreads, raw_bytes, *, borrow=True):
    """Threads for one Blosc call on ``raw_bytes``: the caller's count plus any idle CPUs it may borrow, at most one
    per _CODEC_BYTES_PER_THREAD."""
    limit = int(raw_bytes) // _CODEC_BYTES_PER_THREAD
    requested = int(nthreads)
    if borrow and limit > requested:
        requested += idle_cpus()
    return max(1, min(requested, limit))


def _compress(raw, nthreads, clevel, *, borrow=True, typesize=1):
    # Use the array's element itemsize (1, 2, 4 or 8 bytes) when divisible by chunk length so
    # Blosc2 byte-shuffle aligns with the true dtype (and avoids Blosc2 4.5.1's odd-length bug).
    # Metadata streams and mixed-dtype packed groups pass typesize=1.
    blosc2 = _blosc()

    size = memoryview(raw).nbytes
    ts = typesize if typesize in (1, 2, 4, 8) and size % typesize == 0 else 1
    return blosc2.compress2(
        raw,
        cparams=blosc2.CParams(
            nthreads=_codec_threads(nthreads, size, borrow=borrow),
            clevel=clevel,
            codec=blosc2.Codec.ZSTD,
            typesize=ts,
        ),
    )


_DPARAMS_CACHE: dict[int, dict[str, int]] = {}


def _decompress_into(blob, destination, nthreads, context, *, borrow=True):
    blosc2 = _blosc()

    try:
        raw_size, compressed_size, _block_size = blosc2.get_cbuffer_sizes(blob)
    except Exception as error:
        raise ValueError(f"corrupt checkpoint: invalid {context} header") from error
    destination_size = memoryview(destination).nbytes
    if raw_size != destination_size or compressed_size != len(blob):
        raise ValueError(
            f"corrupt checkpoint: {context} size mismatch "
            f"(frame raw/compressed={destination_size}/{len(blob)}, "
            f"Blosc raw/compressed={raw_size}/{compressed_size})"
        )
    nt = _codec_threads(nthreads, destination_size, borrow=borrow)
    dparams = _DPARAMS_CACHE.get(nt)
    if dparams is None:
        dparams = {"nthreads": nt}
        _DPARAMS_CACHE[nt] = dparams
    try:
        blosc2.decompress2(
            blob,
            dst=destination,
            dparams=dparams,
        )
    except Exception as error:
        raise ValueError(f"corrupt checkpoint: cannot decompress {context}") from error


def _blosc_slice_fns():
    """Return ``(blosc2_getitem, blosc1_cbuffer_metainfo)`` C callables or ``False`` if unavailable."""
    global _BLOSC_SLICE_FNS
    if _BLOSC_SLICE_FNS is None:
        with _BLOSC_LOCK:
            if _BLOSC_SLICE_FNS is None:
                try:
                    _blosc()
                    import blosc2.blosc2_ext as ext

                    lib = ctypes.CDLL(ext.__file__)
                    getitem = lib.blosc2_getitem
                    getitem.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_int32,
                        ctypes.c_int32,
                        ctypes.c_int32,
                        ctypes.c_void_p,
                        ctypes.c_int32,
                    ]
                    getitem.restype = ctypes.c_int32
                    metainfo = lib.blosc1_cbuffer_metainfo
                    metainfo.argtypes = [
                        ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_size_t),
                        ctypes.POINTER(ctypes.c_int),
                    ]
                    metainfo.restype = None
                    _BLOSC_SLICE_FNS = (getitem, metainfo)
                except Exception:
                    _BLOSC_SLICE_FNS = False
    return _BLOSC_SLICE_FNS


def _has_decompress_slice() -> bool:
    return bool(_blosc_slice_fns())


def _decompress_slice(blob, byte_offset: int, byte_length: int, destination, context: str) -> None:
    """Decompress only the Blosc2 blocks overlapping ``[byte_offset, byte_offset + byte_length)`` into ``destination``."""
    if byte_length == 0:
        return
    fns = _blosc_slice_fns()
    blosc2 = _blosc()
    try:
        raw_size, compressed_size, _block_size = blosc2.get_cbuffer_sizes(blob)
    except Exception as error:
        raise ValueError(f"corrupt checkpoint: invalid {context} header") from error
    if compressed_size != len(blob) or byte_offset < 0 or byte_offset + byte_length > raw_size:
        raise ValueError(f"corrupt checkpoint: {context} slice out of bounds")
    if not fns or raw_size >= (1 << 31):
        full = np.empty(raw_size, dtype=np.uint8)
        _decompress_into(blob, full, 1, context, borrow=False)
        memoryview(destination).cast("B")[:byte_length] = full[byte_offset : byte_offset + byte_length]
        return
    getitem, metainfo = fns
    src_arr = np.frombuffer(blob, dtype=np.uint8)
    ts_c = ctypes.c_size_t(0)
    flags_c = ctypes.c_int(0)
    metainfo(src_arr.ctypes.data, ctypes.byref(ts_c), ctypes.byref(flags_c))
    ts = int(ts_c.value)
    if ts <= 0 or raw_size % ts != 0:
        full = np.empty(raw_size, dtype=np.uint8)
        _decompress_into(blob, full, 1, context, borrow=False)
        memoryview(destination).cast("B")[:byte_length] = full[byte_offset : byte_offset + byte_length]
        return
    item_start = byte_offset // ts
    item_end = (byte_offset + byte_length + ts - 1) // ts
    nitems = item_end - item_start
    span_bytes = nitems * ts
    if byte_offset % ts == 0 and byte_length % ts == 0:
        dst_arr = np.frombuffer(destination, dtype=np.uint8)
        if dst_arr.nbytes >= byte_length and dst_arr.flags.c_contiguous and dst_arr.flags.writeable:
            rc = getitem(src_arr.ctypes.data, compressed_size, item_start, nitems, dst_arr.ctypes.data, byte_length)
            if rc != byte_length:
                raise ValueError(f"corrupt checkpoint: cannot decompress {context} slice (rc={rc})")
            return
    tmp = np.empty(span_bytes, dtype=np.uint8)
    rc = getitem(src_arr.ctypes.data, compressed_size, item_start, nitems, tmp.ctypes.data, span_bytes)
    if rc != span_bytes:
        raise ValueError(f"corrupt checkpoint: cannot decompress {context} slice (rc={rc})")
    lead = byte_offset - item_start * ts
    memoryview(destination).cast("B")[:byte_length] = tmp[lead : lead + byte_length]


def _transpose_tiled(src_c: np.ndarray, dst_c: np.ndarray) -> None:
    """Cache-blocked 3-stage L1 tiled transpose from C-order ``(R, C)`` to C-order ``(C, R)``."""
    rows, cols = src_c.shape
    block = 128 if src_c.dtype.itemsize <= 4 else 64
    s_buf = np.empty((block, block), dtype=src_c.dtype)
    t_buf = np.empty((block, block), dtype=src_c.dtype)
    for r in range(0, rows, block):
        r1 = min(r + block, rows)
        rb = r1 - r
        xr = src_c[r:r1]
        for c in range(0, cols, block):
            c1 = min(c + block, cols)
            cb = c1 - c
            s = s_buf[:rb, :cb]
            t = t_buf[:cb, :rb]
            s[:] = xr[:, c:c1]
            t[:] = s.T
            dst_c[c:c1, r:r1] = t


def _copy_into(target: np.ndarray, source: np.ndarray) -> None:
    """Copy ``source`` into ``target``, avoiding power-of-2 cache-set thrashing on large 2D C<->F copies."""
    if source.ndim == 2 and source.nbytes >= (256 << 10) and source.dtype == target.dtype:
        if source.flags.c_contiguous and target.flags.f_contiguous:
            _transpose_tiled(source, target.T)
            return
        if source.flags.f_contiguous and target.flags.c_contiguous:
            _transpose_tiled(source.T, target)
            return
    np.copyto(target, source, casting="no")


class _ArrayPickler(pickle.Pickler):
    """Use NumPy's protocol-5 buffer reduction for exact numeric ndarrays (made contiguous if needed)."""

    def reducer_override(self, obj):
        if (
            type(obj) is np.ndarray
            and not obj.dtype.hasobject
            and not (obj.flags.c_contiguous or obj.flags.f_contiguous)
        ):
            # A previous large materialised copy may still back asynchronous chunks. Drain it before allocating
            # another; small grouped arrays keep their normal packing and do not force serialisation.
            if obj.nbytes >= max(_DIRECT_BUFFER_BYTES, _PIPELINE_BYTES):
                writer = getattr(self, "_buffer_writer", None)
                if writer is not None and writer.pipeline is not None:
                    writer.pipeline.finish()
            contiguous = np.ascontiguousarray(obj)
            if not obj.flags.writeable:
                contiguous.flags.writeable = False
            return contiguous.__reduce_ex__(5)
        return NotImplemented


class _ChunkPipeline:
    """Rolling CPU/byte credits for checkpoint chunks.

    One caller CPU handles parsing or pickle/packing/ordered writes; the remaining CPUs belong to Blosc tasks.
    Reservations cover compressed input for reads and raw plus worst-case compressed output for writes. One
    oversized chunk is allowed only alone; a producer may additionally hold one packing group.
    """

    def __init__(self, nthreads, *, ordered):
        self.cpus = max(1, nthreads - 1)
        self.free_cpus = self.cpus
        self.ordered = ordered
        self.entries = deque()
        self.queued = deque()
        self.active = {}
        self.bytes = 0
        self.started = False
        self.pool = None
        _PARALLEL_READ_LOCK.acquire()

    def add(self, function, args, weight, consume):
        while (self.entries if self.ordered else (self.queued or self.active)) and self.bytes + weight > _CHUNK_BYTES:
            self._progress()
        entry = dict(function=function, args=args, weight=weight, consume=consume, future=None, done=False)
        if self.ordered:
            self.entries.append(entry)
        self.queued.append(entry)
        self.bytes += weight
        if self.started:
            self._retire_ready()
            self._launch()
        elif len(self.queued) >= self.cpus or self.bytes >= _CHUNK_BYTES:
            self.started = True
            self._launch()

    def _launch(self):
        count = min(self.free_cpus, len(self.queued))
        if not count:
            return
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=self.cpus)
        # Divide the single idle-CPU borrow across all concurrent chunk workers rather than letting
        # each worker independently add the full idle_cpus() inside _codec_threads.
        slot_floor, slot_rem = divmod(self.free_cpus, count)
        in_flight = sum(blosc_t for _, _, blosc_t in self.active.values())
        avail_blosc = max(count, self.cpus + max(0, int(idle_cpus())) - in_flight)
        blosc_floor, blosc_rem = divmod(avail_blosc, count)
        for index in range(count):
            entry = self.queued.popleft()
            slot_threads = slot_floor + (index < slot_rem)
            blosc_threads = blosc_floor + (index < blosc_rem)
            future = self.pool.submit(entry["function"], *entry["args"], nthreads=blosc_threads, borrow=False)
            entry["future"] = future
            self.active[future] = (entry, slot_threads, blosc_threads)
            self.free_cpus -= slot_threads

    def _consume(self, entry):
        entry["consume"](entry["future"].result())
        self.bytes -= entry["weight"]

    def _retire_ready(self):
        for future in tuple(self.active):
            if not future.done():
                continue
            entry, slot_threads, _blosc_threads = self.active.pop(future)
            self.free_cpus += slot_threads
            # Surface a failed chunk promptly even if ordered writes still wait on an earlier chunk; the record
            # is never completed.
            future.result()
            entry["done"] = True
            if not self.ordered:
                self._consume(entry)
        if self.ordered:
            while self.entries and self.entries[0]["done"]:
                self._consume(self.entries.popleft())

    def _progress(self):
        self.started = True
        self._retire_ready()
        self._launch()
        if self.active:
            wait(tuple(self.active), return_when=FIRST_COMPLETED)
            self._retire_ready()
            self._launch()

    def finish(self):
        while self.entries or self.queued or self.active:
            self._progress()

    def close(self):
        try:
            if self.pool is not None:
                self.pool.shutdown(wait=True, cancel_futures=True)
            self.active.clear()
            self.entries.clear()
            self.queued.clear()
        finally:
            _PARALLEL_READ_LOCK.release()


def _compress_checked(raw, clevel, typesize, nthreads, *, borrow=True):
    compressed = _compress(raw, nthreads, clevel, borrow=borrow, typesize=typesize)
    return raw.nbytes, compressed, zlib.crc32(compressed)


class _BufferWriter:
    """protocol-5 buffer callback: groups buffers and writes their checked chunks in order."""

    def __init__(self, handle, nthreads, clevel):
        self.handle = handle
        self.nthreads = nthreads
        self.clevel = clevel
        self.pending = []
        self.pending_bytes = 0
        self.n_buffers = 0
        self.decoded_bytes = 0
        self.prefix = bytearray()
        self.pipeline = None
        self.owners = {}

    def __call__(self, pickle_buffer):
        raw = pickle_buffer.raw()
        mv = memoryview(pickle_buffer)
        try:
            itemsize = mv.itemsize
        finally:
            mv.release()
        typesize = itemsize if itemsize in (1, 2, 4, 8) else 1
        nbytes = raw.nbytes
        self.n_buffers += 1
        if nbytes >= _DIRECT_BUFFER_BYTES:
            self.flush()
            self._write_group([(raw, raw.readonly, pickle_buffer, typesize)])
        else:
            aligned_start = (self.pending_bytes + _BUFFER_ALIGNMENT - 1) & -_BUFFER_ALIGNMENT
            next_bytes = aligned_start + nbytes
            if self.pending and next_bytes > _GROUP_BYTES:
                self.flush()
                next_bytes = nbytes
            self.pending.append((raw, raw.readonly, pickle_buffer, typesize))
            self.pending_bytes = next_bytes
        return None

    def _release(self, key):
        for raw, _readonly, pickle_buffer, _typesize in self.owners.pop(key, ()):
            raw.release()
            pickle_buffer.release()

    def flush(self):
        if self.pending:
            pending, self.pending = self.pending, []
            self.pending_bytes = 0
            self._write_group(pending)

    def _chunk(self, raw, release=None, *, typesize=1):
        blosc2 = _blosc()

        prefix, self.prefix = self.prefix, bytearray()

        def consume(result):
            raw_size, compressed, checksum = result
            self.handle.write(prefix)
            self.handle.write(_CHUNK_DESC.pack(raw_size, len(compressed), checksum))
            self.handle.write(compressed)
            from .mapped import discard_pages

            discard_pages(raw)
            raw.release()
            if release is not None:
                self._release(release)

        if self.nthreads > 1 and (self.pipeline is not None or raw.nbytes >= max(_DIRECT_BUFFER_BYTES, _PIPELINE_BYTES)):
            if self.pipeline is None:
                self.pipeline = _ChunkPipeline(self.nthreads, ordered=True)
            # Blosc output is bounded by raw bytes plus its small frame overhead.
            self.pipeline.add(
                _compress_checked, (raw, self.clevel, typesize), 2 * raw.nbytes + blosc2.MAX_OVERHEAD, consume
            )
        else:
            consume(_compress_checked(raw, self.clevel, typesize, self.nthreads))

    def _write_group(self, buffers):
        key = id(buffers)
        self.owners[key] = buffers
        offsets, total = _buffer_layout(raw.nbytes for raw, _, _, _ in buffers)
        self.decoded_bytes += total
        self.prefix += _U32.pack(len(buffers))
        for raw, readonly, _, _ in buffers:
            self.prefix += _BUFFER_DESC.pack(raw.nbytes, int(readonly))
        if total == 0:
            self.prefix += _U32.pack(0)
            self._release(key)
            return
        if len(buffers) == 1:
            raw, _readonly, _pb, typesize = buffers[0]
            self.prefix += _U32.pack((total + _CHUNK_BYTES - 1) // _CHUNK_BYTES)
            for start in range(0, total, _CHUNK_BYTES):
                stop = min(total, start + _CHUNK_BYTES)
                self._chunk(raw[start:stop], key if stop == total else None, typesize=typesize)
            return
        packed = bytearray(total)
        destination = memoryview(packed)
        nonzero_ts = set()
        for (raw, _readonly, _, typesize), offset in zip(buffers, offsets, strict=False):
            destination[offset : offset + raw.nbytes] = raw
            if raw.nbytes:
                nonzero_ts.add(typesize)
        group_ts = next(iter(nonzero_ts)) if len(nonzero_ts) == 1 else 1
        # Asynchronous compression reads the packed copy, so source views can be released.
        # Direct buffers retain their owners until done.
        self._release(key)
        self.prefix += _U32.pack(1)
        self._chunk(destination, typesize=group_ts)

    def finish(self):
        self.flush()
        if self.pipeline is not None:
            self.pipeline.finish()
        self.handle.write(self.prefix)
        self.prefix.clear()

    def close(self):
        try:
            if self.pipeline is not None:
                self.pipeline.close()
        finally:
            for key in tuple(self.owners):
                self._release(key)
            for raw, _, buffer, _ in self.pending:
                raw.release()
                buffer.release()
            self.pending.clear()


def _write_metadata(handle, metadata, metadata_size, nthreads, clevel):
    n_chunks = (metadata_size + _GROUP_BYTES - 1) // _GROUP_BYTES if metadata_size else 0
    handle.write(_U64.pack(metadata_size))
    handle.write(_U32.pack(n_chunks))
    metadata.seek(0)
    remaining = metadata_size
    while remaining:
        raw = metadata.read(min(_GROUP_BYTES, remaining))
        if not raw:
            raise OSError("failed to read spooled checkpoint metadata")
        compressed = _compress(raw, nthreads, clevel, typesize=1)
        handle.write(_CHUNK_DESC.pack(len(raw), len(compressed), zlib.crc32(compressed)))
        handle.write(compressed)
        remaining -= len(raw)


def encode(handle, obj, nthreads, clevel):
    """Write obj's payload at the handle's position.

    Returns the metadata's absolute offset, the buffer count and the decoded bytes (padded array-buffer groups
    plus raw pickle metadata).
    """
    with tempfile.SpooledTemporaryFile(max_size=_METADATA_SPOOL_BYTES, mode="w+b") as metadata:
        buffer_writer = _BufferWriter(handle, nthreads, clevel)
        try:
            pickler = _ArrayPickler(metadata, protocol=5, buffer_callback=buffer_writer)
            pickler._buffer_writer = buffer_writer
            pickler.dump(obj)
            metadata_size = metadata.tell()
            buffer_writer.finish()
            metadata_offset = handle.tell()
            _write_metadata(handle, metadata, metadata_size, nthreads, clevel)
        finally:
            buffer_writer.close()
    return metadata_offset, buffer_writer.n_buffers, buffer_writer.decoded_bytes + metadata_size


def _host_tag() -> str:
    return socket.gethostname().split(".")[0].replace(os.sep, "_")[:48] or "host"


def _create_unique(base_path):
    """Create a unique sibling temporary file with O_CREAT | O_EXCL, retrying on collision or missing parent.

    Retried on FileNotFoundError: concurrent scratch cleanup can remove an empty parent between its creation
    and the open. Retried on FileExistsError with a fresh nonce so multi-node writers never collide.
    """
    base = os.fspath(base_path)
    host = _host_tag()
    pid = os.getpid()
    tid = threading.get_ident()
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
    for _collision in range(16):
        tmp = f"{base}.{host}.{pid}.{tid}.{os.urandom(8).hex()}.tmp"
        for attempt in range(3):
            try:
                fd = os.open(tmp, flags, 0o666)
                try:
                    return tmp, os.fdopen(fd, "w+b")
                except BaseException:
                    os.close(fd)
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                    raise
            except FileNotFoundError:
                parent = os.path.dirname(tmp)
                if not parent or attempt == 2:
                    raise
                try:
                    os.makedirs(parent, exist_ok=True)
                except FileNotFoundError:
                    pass
            except FileExistsError:
                break
    raise FileExistsError(f"could not create a unique temporary file for {base}")


def write_payload(path, obj, *, nthreads=1, clevel=CLEVEL, backup=None) -> int:
    """Write a standalone payload file atomically and durably; return its size in bytes.

    When ``backup`` is given and ``path`` already exists, rotate ``path`` to ``backup`` right before
    promoting the new file so the prior valid generation survives corruption or truncation of ``path``.
    """
    nthreads = cpu_threads(nthreads)
    tmp, handle = _create_unique(path)
    try:
        with handle:
            handle.write(_HEADER.pack(_MAGIC, 0, 0))
            metadata_offset, n_buffers, _decoded = encode(handle, obj, nthreads, clevel)
            end = handle.tell()
            handle.seek(0)
            handle.write(_HEADER.pack(_MAGIC, metadata_offset, n_buffers))
            handle.flush()
            os.fsync(handle.fileno())
        if backup is not None:
            try:
                os.replace(path, backup)
            except FileNotFoundError:
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return end


def _read_exact(handle, size, context):
    data = handle.read(size)
    if len(data) != size:
        raise ValueError(f"corrupt checkpoint: truncated {context}")
    return data


def _read_chunk_at(fd, payload_offset, compressed_size, checksum, destination, context, nthreads, *, borrow=True):
    """Read and check one independent chunk without changing the parser's offset."""
    compressed = bytearray(compressed_size)
    view = memoryview(compressed)
    offset = 0
    while offset < compressed_size:
        count = os.preadv(fd, [view[offset:]], payload_offset + offset)
        if count == 0:
            raise ValueError(f"corrupt checkpoint: truncated {context} payload")
        offset += count
    if zlib.crc32(compressed) != checksum:
        raise ValueError(f"corrupt checkpoint: {context} checksum mismatch")
    _decompress_into(compressed, destination, nthreads, context, borrow=borrow)


class _ChunkReader:
    """Rolling checked reads into disjoint final buffers, capped at 1 GiB of input in flight."""

    def __init__(self, handle, nthreads):
        self.fd = handle.fileno()
        self.pipeline = _ChunkPipeline(nthreads, ordered=False)

    @property
    def has_pending(self) -> bool:
        return bool(self.pipeline.queued or self.pipeline.active)

    def add(self, payload_offset, compressed_size, checksum, destination, context, on_done=None):
        self.pipeline.add(
            _read_chunk_at,
            (self.fd, payload_offset, compressed_size, checksum, destination, context),
            compressed_size,
            (lambda _result: None) if on_done is None else on_done,
        )

    def progress(self):
        self.pipeline._progress()

    def flush(self):
        self.pipeline.finish()

    def close(self):
        self.pipeline.close()


def _chunk_layout(handle, raw_total, n_chunks, limit, context):
    """Parse a chunk list at the handle; return [(raw, compressed, crc, payload offset)], handle after it."""
    if raw_total == 0:
        if n_chunks != 0:
            raise ValueError(f"corrupt checkpoint: nonempty {context} chunk list")
        return []
    if n_chunks == 0:
        raise ValueError(f"corrupt checkpoint: missing {context} chunks")
    chunks = []
    raw_seen = 0
    for _index in range(n_chunks):
        raw_size, compressed_size, checksum = _CHUNK_DESC.unpack(
            _read_exact(handle, _CHUNK_DESC.size, f"{context} chunk header")
        )
        if raw_size == 0 or raw_size > _CHUNK_BYTES:
            raise ValueError(f"corrupt checkpoint: invalid {context} chunk size")
        if raw_seen + raw_size > raw_total:
            raise ValueError(f"corrupt checkpoint: oversized {context} chunks")
        payload_offset = handle.tell()
        if compressed_size > limit - payload_offset:
            raise ValueError(f"corrupt checkpoint: truncated {context} chunk")
        chunks.append((raw_size, compressed_size, checksum, payload_offset))
        handle.seek(compressed_size, os.SEEK_CUR)
        raw_seen += raw_size
    if raw_seen != raw_total:
        raise ValueError(f"corrupt checkpoint: incomplete {context} chunks")
    return chunks


def _read_chunk(handle, chunk, destination, nthreads, context):
    """Read, check and decompress one chunk into ``destination`` (sequential path)."""
    _raw_size, compressed_size, checksum, payload_offset = chunk
    handle.seek(payload_offset)
    compressed = _read_exact(handle, compressed_size, f"{context} payload")
    if zlib.crc32(compressed) != checksum:
        raise ValueError(f"corrupt checkpoint: {context} checksum mismatch")
    _decompress_into(compressed, destination, nthreads, context)


def _read_chunks(handle, raw_total, n_chunks, limit, nthreads, context, reader=None, out=None, *, on_done=None):
    """Decode a chunk list into one aligned buffer (through ``reader``'s pipeline when given).

    When ``on_done`` is supplied alongside ``reader``, ``on_done(backing)`` runs on the caller thread
    as soon as the group's final chunk completes so callers can detach and drop ``backing`` immediately.
    """
    chunks = _chunk_layout(handle, raw_total, n_chunks, limit, context)
    if not chunks:
        backing = bytearray()
        if reader is not None and on_done is not None:
            on_done(backing)
        return backing
    backing = _aligned_buffer(raw_total) if out is None else out
    destination = memoryview(backing)
    remaining = [len(chunks)] if (reader is not None and on_done is not None) else None
    raw_offset = 0
    for index, chunk in enumerate(chunks):
        raw_size, compressed_size, checksum, payload_offset = chunk
        target = destination[raw_offset : raw_offset + raw_size]
        if reader is not None:
            if remaining is not None:

                def _done(_result, _rem=remaining, _buf=backing, _cb=on_done):
                    _rem[0] -= 1
                    if _rem[0] == 0:
                        _cb(_buf)

            else:
                _done = None
            reader.add(payload_offset, compressed_size, checksum, target, f"{context} chunk {index}", on_done=_done)
        else:
            _read_chunk(handle, chunk, target, nthreads, f"{context} chunk {index}")
        raw_offset += raw_size
    handle.seek(chunks[-1][3] + chunks[-1][1])
    return backing


def _read_chunks_to_file(handle, raw_total, n_chunks, limit, nthreads, context, destination):
    """Decode a chunk list sequentially into a file object (the metadata spool)."""
    chunks = _chunk_layout(handle, raw_total, n_chunks, limit, context)
    end = handle.tell()
    for index, chunk in enumerate(chunks):
        raw = bytearray(chunk[0])
        _read_chunk(handle, chunk, raw, nthreads, f"{context} chunk {index}")
        destination.write(raw)
    handle.seek(end)


def _spool_metadata(handle, end, nthreads, metadata):
    """Decode the payload's pickle metadata (at the handle) into ``metadata``."""
    (metadata_size,) = _U64.unpack(_read_exact(handle, _U64.size, "metadata size"))
    (n_chunks,) = _U32.unpack(_read_exact(handle, _U32.size, "metadata chunk count"))
    if metadata_size > sys.maxsize:
        raise ValueError("corrupt checkpoint: metadata is too large")
    _read_chunks_to_file(handle, metadata_size, n_chunks, end, nthreads, "metadata", metadata)
    if handle.tell() != end:
        raise ValueError("corrupt checkpoint: trailing data")
    metadata.seek(0)


@contextmanager
def _open_metadata(handle, end, nthreads):
    """Decode the payload's pickle metadata into an in-memory BytesIO (common single-chunk case) or spooled file."""
    (metadata_size,) = _U64.unpack(_read_exact(handle, _U64.size, "metadata size"))
    (n_chunks,) = _U32.unpack(_read_exact(handle, _U32.size, "metadata chunk count"))
    if metadata_size > sys.maxsize:
        raise ValueError("corrupt checkpoint: metadata is too large")
    if n_chunks == 1 and 0 < metadata_size <= _METADATA_SPOOL_BYTES:
        raw_size, compressed_size, checksum = _CHUNK_DESC.unpack(
            _read_exact(handle, _CHUNK_DESC.size, "metadata chunk header")
        )
        if raw_size == 0 or raw_size > _CHUNK_BYTES:
            raise ValueError("corrupt checkpoint: invalid metadata chunk size")
        if raw_size != metadata_size:
            raise ValueError(
                "corrupt checkpoint: oversized metadata chunks"
                if raw_size > metadata_size
                else "corrupt checkpoint: incomplete metadata chunks"
            )
        if compressed_size > end - handle.tell():
            raise ValueError("corrupt checkpoint: truncated metadata chunk")
        compressed = _read_exact(handle, compressed_size, "metadata chunk 0 payload")
        if handle.tell() != end:
            raise ValueError("corrupt checkpoint: trailing data")
        if zlib.crc32(compressed) != checksum:
            raise ValueError("corrupt checkpoint: metadata chunk 0 checksum mismatch")
        raw = bytearray(raw_size)
        _decompress_into(compressed, raw, nthreads, "metadata chunk 0")
        yield io.BytesIO(raw)
        return
    with tempfile.SpooledTemporaryFile(max_size=_METADATA_SPOOL_BYTES, mode="w+b") as metadata:
        _read_chunks_to_file(handle, metadata_size, n_chunks, end, nthreads, "metadata", metadata)
        if handle.tell() != end:
            raise ValueError("corrupt checkpoint: trailing data")
        metadata.seek(0)
        yield metadata


class _BufRef:
    """Zero-allocation placeholder for an out-of-band NumPy array during metadata/partial unpickling."""

    __slots__ = ("index", "dtype", "shape", "order", "readonly")

    def __init__(self, index: int, dtype: np.dtype, shape: tuple[int, ...], order: str, readonly: bool):
        self.index = index
        self.dtype = dtype
        self.shape = shape
        self.order = order
        self.readonly = readonly

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("len() of unsized object")
        return self.shape[0]


class _PlaceholderArray(np.ndarray):
    """Zero-stride ndarray placeholder (O(itemsize) bytes) for unselected custom __reduce__ fallbacks."""

    def __new__(cls, index: int, dtype: np.dtype, shape: tuple[int, ...], order: str, readonly: bool):
        dt = np.dtype(dtype)
        itemsize = max(1, dt.itemsize)
        backing = bytes(itemsize) if readonly else bytearray(itemsize)
        obj = np.ndarray.__new__(cls, shape, dtype=dt, buffer=backing, strides=(0,) * len(shape))
        obj.index = index
        obj.order = order
        obj.readonly = readonly
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.index = getattr(obj, "index", -1)
        self.order = getattr(obj, "order", "C")
        self.readonly = getattr(obj, "readonly", True)


class _MetadataArraySentinel:
    """Singleton placeholder for out-of-band arrays during metadata-only selective reads."""

    __slots__ = ()


_METADATA_ARRAY_SENTINEL = _MetadataArraySentinel()
_PLACEHOLDER_TYPES = (_BufRef, _PlaceholderArray, _MetadataArraySentinel)
_REAL_FROMBUFFER = None


def _get_numpy_frombuffer():
    global _REAL_FROMBUFFER
    if _REAL_FROMBUFFER is None:
        try:
            from numpy._core.numeric import _frombuffer
        except ImportError:
            from numpy.core.numeric import _frombuffer
        _REAL_FROMBUFFER = _frombuffer
    return _REAL_FROMBUFFER


def _skip_frombuffer(_buf, _dtype, _shape, _order):
    return _METADATA_ARRAY_SENTINEL


class _MetadataOnlyUnpickler(pickle.Unpickler):
    """Fast metadata-only unpickler replacing every out-of-band array with a shared sentinel."""

    def __init__(self, file, expected_buffers: int):
        super().__init__(file, buffers=[b""] * expected_buffers)

    def find_class(self, module: str, name: str):
        if name == "_frombuffer" and module in ("numpy._core.numeric", "numpy.core.numeric"):
            return _skip_frombuffer
        return super().find_class(module, name)


class _MetadataOnlyBuffers:
    """Marker passed to ``_unpickle`` to select the zero-allocation metadata-only unpickler."""

    __slots__ = ("count",)

    def __init__(self, count: int) -> None:
        self.count = count


class _PlaceholderBuffers:
    """Zero-byte sentinels for unrequested buffers paired with optional decoded real buffers."""

    __slots__ = ("sentinels", "id_to_index", "real", "use_ndarray")

    def __init__(self, count: int, real: dict[int, object] | None = None, *, use_ndarray: bool = False):
        self.sentinels = [bytearray() for _ in range(count)]
        self.id_to_index = {id(s): i for i, s in enumerate(self.sentinels)}
        self.real = {} if real is None else real
        self.use_ndarray = bool(use_ndarray)

    def buffers_list(self) -> list:
        if not self.real:
            return self.sentinels
        return [self.real.get(i, s) for i, s in enumerate(self.sentinels)]


class _SelectiveUnpickler(pickle.Unpickler):
    """Unpickler returning _BufRef (or zero-stride _PlaceholderArray fallback) for sentinel buffers
    and real ndarrays for decoded buffers."""

    def __init__(self, file, placeholders: _PlaceholderBuffers):
        self._id_to_index = placeholders.id_to_index
        self._use_ndarray = placeholders.use_ndarray
        self._frombuffer_fn = None
        super().__init__(file, buffers=placeholders.buffers_list())

    def find_class(self, module: str, name: str):
        if name == "_frombuffer" and module in ("numpy._core.numeric", "numpy.core.numeric"):
            fn = self._frombuffer_fn
            if fn is None:
                real_frombuffer = _get_numpy_frombuffer()
                id_map = self._id_to_index
                use_ndarray = self._use_ndarray

                def _frombuffer_or_ref(buf, dtype, shape, order):
                    obj = buf.obj if type(buf) is memoryview else buf
                    index = id_map.get(id(obj))
                    if index is not None:
                        ro = type(buf) is memoryview and buf.readonly
                        shape_t = (shape,) if type(shape) is int else tuple(shape)
                        dt = dtype if type(dtype) is np.dtype else np.dtype(dtype)
                        if use_ndarray:
                            return _PlaceholderArray(index, dt, shape_t, order, ro)
                        return _BufRef(index, dt, shape_t, order, ro)
                    return real_frombuffer(buf, dtype, shape, order)

                self._frombuffer_fn = fn = _frombuffer_or_ref
            return fn
        return super().find_class(module, name)


def _unpickle(metadata, buffers):
    metadata.seek(0)
    try:
        if isinstance(buffers, _MetadataOnlyBuffers):
            try:
                return _MetadataOnlyUnpickler(metadata, buffers.count).load()
            except (TypeError, AttributeError):
                placeholders = _PlaceholderBuffers(buffers.count, use_ndarray=True)
                metadata.seek(0)
                return _SelectiveUnpickler(metadata, placeholders).load()
        if isinstance(buffers, _PlaceholderBuffers):
            try:
                return _SelectiveUnpickler(metadata, buffers).load()
            except (TypeError, AttributeError):
                if buffers.use_ndarray:
                    raise
                buffers.use_ndarray = True
                metadata.seek(0)
                return _SelectiveUnpickler(metadata, buffers).load()
        return pickle.Unpickler(metadata, buffers=buffers).load()
    except (EOFError, pickle.UnpicklingError) as error:
        raise ValueError("corrupt checkpoint: invalid pickle metadata") from error


def _buffer_group_headers(handle, metadata_offset, expected_buffers):
    """Yield (descriptors, offsets, total, chunk count) per group; the consumer advances over each chunk list."""
    buffer_count = 0
    while handle.tell() < metadata_offset:
        if metadata_offset - handle.tell() < _U32.size:
            raise ValueError("corrupt checkpoint: truncated buffer group")
        (n_group_buffers,) = _U32.unpack(_read_exact(handle, _U32.size, "buffer group count"))
        if n_group_buffers == 0 or n_group_buffers > expected_buffers - buffer_count:
            raise ValueError("corrupt checkpoint: invalid buffer group count")
        # A group's descriptors are contiguous: one read for all of them (a read per descriptor dominated loading
        # records made of many small arrays), within the payload's buffer section.
        if n_group_buffers * _BUFFER_DESC.size > metadata_offset - handle.tell():
            raise ValueError("corrupt checkpoint: truncated buffer descriptor")
        packed = _read_exact(handle, n_group_buffers * _BUFFER_DESC.size, "buffer descriptors")
        descriptors = []
        for size, readonly in _BUFFER_DESC.iter_unpack(packed):
            if readonly not in (0, 1):
                raise ValueError("corrupt checkpoint: invalid buffer descriptor")
            descriptors.append((size, bool(readonly)))
        try:
            offsets, total = _buffer_layout(size for size, _readonly in descriptors)
        except OverflowError as error:
            raise ValueError("corrupt checkpoint: invalid buffer descriptor") from error
        (n_chunks,) = _U32.unpack(_read_exact(handle, _U32.size, "buffer chunk count"))
        buffer_count += n_group_buffers
        yield descriptors, offsets, total, n_chunks
    if handle.tell() != metadata_offset or buffer_count != expected_buffers:
        raise ValueError("corrupt checkpoint: buffer count or boundary mismatch")


def _read_buffer_groups(handle, metadata_offset, expected_buffers, nthreads, buffers, reader):
    for descriptors, offsets, total, n_chunks in _buffer_group_headers(handle, metadata_offset, expected_buffers):
        backing = _read_chunks(handle, total, n_chunks, metadata_offset, nthreads, "buffer group", reader)
        group_view = memoryview(backing)
        for (size, readonly), offset in zip(descriptors, offsets, strict=False):
            view = group_view[offset : offset + size]
            buffers.append(view.toreadonly() if readonly else view)


def decode(handle, start, end, metadata_offset, expected_buffers, nthreads):
    """Decode the payload in [start, end) with checked chunks.

    ``nthreads`` is the total loading CPU budget: large payloads overlap independent chunk reads, CRCs and
    decompression across buffer groups. Metadata is spooled (bounded memory) and unpickled only after its
    chunks are verified.
    """
    nthreads = cpu_threads(nthreads)
    handle.seek(start)
    reader = (
        _ChunkReader(handle, nthreads)
        if nthreads > 1 and end - start >= max(_DIRECT_BUFFER_BYTES, _PIPELINE_BYTES)
        else None
    )
    buffers = []
    try:
        _read_buffer_groups(handle, metadata_offset, expected_buffers, nthreads, buffers, reader)
        if reader is not None:
            reader.flush()
    finally:
        if reader is not None:
            reader.close()
    with _open_metadata(handle, end, nthreads) as metadata:
        return _unpickle(metadata, buffers)


def _plain_arrays(value):
    """The arrays (or pass-1 placeholders) inside plain data (arrays, dicts, lists, tuples, scalars, strings)."""
    if isinstance(value, _PLACEHOLDER_TYPES):
        return [value]
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        return [value]
    if isinstance(value, dict):
        return [array for item in value.values() for array in _plain_arrays(item)]
    if isinstance(value, (list, tuple)):
        return [array for item in value for array in _plain_arrays(item)]
    if value is None or isinstance(value, (str, bytes, int, float, complex, np.generic)):
        return []
    raise TypeError(f"selective reads select plain data, not {type(value).__name__}")


def _select_path(payload, path, context):
    """Descend plain dictionary metadata without touching any array buffer."""
    for key in path:
        if type(payload) is not dict:
            raise TypeError(f"{context}: selection path requires plain dictionaries")
        payload = payload[key]
    return payload


def item_shapes(
    handle,
    end,
    metadata_offset,
    expected_buffers,
    keys,
    nthreads,
    context,
    *,
    path=(),
    check=None,
) -> dict[str, tuple[int, ...]]:
    """Return ``{key: shape}`` for selected entries without scanning or decoding any buffer group."""
    nthreads = cpu_threads(nthreads)
    handle.seek(metadata_offset)
    with _open_metadata(handle, end, nthreads) as metadata:
        record = _unpickle(metadata, _PlaceholderBuffers(expected_buffers))
        if check is not None:
            check(record)
        payload = _select_path(record, path, context)
        if not isinstance(payload, dict):
            raise TypeError(f"{context}: selective reads need a dict payload")
        shapes: dict[str, tuple[int, ...]] = {}
        for key in keys:
            if key not in payload:
                continue
            value = payload[key]
            if isinstance(value, (*_PLACEHOLDER_TYPES, np.ndarray)):
                shapes[key] = tuple(int(dim) for dim in value.shape)
            elif isinstance(value, (list, tuple)):
                shapes[key] = (len(value),)
            else:
                raise TypeError(f"{context}: item {key!r} has no array shape ({type(value).__name__})")
        return shapes


def decode_items(
    handle,
    start,
    end,
    metadata_offset,
    expected_buffers,
    keys,
    nthreads,
    context,
    *,
    out=None,
    path=(),
    metadata_only=False,
    check=None,
):
    """Selected entries of a dict payload, decoding only their arrays.

    ``check``, when given, receives the whole top-level record (arrays as zero-allocation placeholders)
    from the first metadata pass, before any buffer group header is scanned or decompressed: a publication
    envelope is checked on the same decode that selects its payload fields instead of a decode of its own.

    ``path`` descends plain-dict keys before selection; an empty path preserves the
    top-level projection behavior. A missing path key raises KeyError; non-dicts raise TypeError.

    Entries must be plain data. The metadata is sought directly and unpickled against zero-byte
    sentinels (zero VmSize spike) to find which buffers the selected arrays use; if no arrays are
    selected (or ``metadata_only=True``), buffer groups are never touched. Otherwise only the needed
    buffer groups are read, checked and decoded (with ``_ChunkReader`` parallelism for multi-group
    large reads), and the metadata is unpickled once more with only those decoded buffers. Missing keys
    are omitted. ``out`` maps selected array keys to writable contiguous ndarrays of matching shape
    and dtype. Returned entries are the caller's arrays.
    """
    out = {} if out is None else out
    nthreads = cpu_threads(nthreads)
    handle.seek(metadata_offset)
    with _open_metadata(handle, end, nthreads) as metadata:

        def selected(buffers, first=False):
            record = _unpickle(metadata, buffers)
            if first and check is not None:
                check(record)
            payload = _select_path(record, path, context)
            if not isinstance(payload, dict):
                raise TypeError(f"{context}: selective reads need a dict payload")
            return {key: payload[key] for key in keys if key in payload}

        if metadata_only:
            items = selected(_MetadataOnlyBuffers(expected_buffers), first=True)
            if out or _plain_arrays(items):
                raise TypeError(f"{context}: status metadata cannot contain arrays or output buffers")
            return items

        placeholders = _PlaceholderBuffers(expected_buffers)
        items = selected(placeholders, first=True)
        selected_arrays = _plain_arrays(items)
        if not out and not selected_arrays:
            return items

        ref_counts: dict[int, int] = {}
        for array in selected_arrays:
            if isinstance(array, _PLACEHOLDER_TYPES):
                ref_counts[array.index] = ref_counts.get(array.index, 0) + 1

        out_refs: dict[int, list[str]] = {}
        destinations: dict[int, memoryview] = {}
        for key, target in out.items():
            source = items[key]
            if (
                not isinstance(source, (_BufRef, np.ndarray))
                or not isinstance(target, np.ndarray)
                or target.shape != source.shape
                or target.dtype != source.dtype
                or not target.flags.writeable
                or not (target.flags.c_contiguous or target.flags.f_contiguous)
            ):
                raise ValueError(f"{context}: out[{key!r}] must be a writable contiguous array of matching shape/dtype")
            if isinstance(source, _PLACEHOLDER_TYPES) and source.nbytes:
                out_refs.setdefault(source.index, []).append(key)
                order_matches = target.flags.f_contiguous if source.order == "F" else target.flags.c_contiguous
                if order_matches and source.index not in destinations:
                    destinations[source.index] = memoryview(target.ravel(order="K")).cast("B")

        # Only decode/copy directly into a caller's ``out`` buffer when that buffer index is exclusively
        # referenced by that single ``out`` key (no aliasing with other keys).
        for idx, out_keys in out_refs.items():
            if len(out_keys) > 1 or ref_counts.get(idx, 0) != 1:
                destinations.pop(idx, None)

        real_buffers: dict[int, object] = {}
        needed: set[int] = set()
        for array in selected_arrays:
            if isinstance(array, _PLACEHOLDER_TYPES):
                if array.nbytes:
                    needed.add(array.index)
                else:
                    real_buffers[array.index] = memoryview(b"" if array.readonly else bytearray())

        if needed:
            handle.seek(start)
            needed_groups = []
            max_needed = max(needed)
            first = 0
            for descriptors, offsets, total, n_chunks in _buffer_group_headers(
                handle, metadata_offset, expected_buffers
            ):
                indices = range(first, first + len(descriptors))
                first += len(descriptors)
                chunk_list = handle.tell()
                _chunk_layout(handle, total, n_chunks, metadata_offset, "buffer group")
                if not needed.isdisjoint(indices):
                    needed_groups.append((indices, descriptors, offsets, total, n_chunks, chunk_list))
                if first > max_needed:
                    break

            def _extract_group(indices, descriptors, offsets, buf, *, detach):
                backing = memoryview(buf)
                for index, (size, readonly), offset in zip(indices, descriptors, offsets, strict=False):
                    if index not in needed:
                        continue
                    if len(descriptors) > 1 and index in destinations:
                        dest = destinations[index]
                        dest[:] = backing[offset : offset + size]
                        view = dest
                    elif detach:
                        copy = _aligned_buffer(size)
                        view = memoryview(copy)
                        view[:] = backing[offset : offset + size]
                    else:
                        view = backing[offset : offset + size]
                    real_buffers[index] = view.toreadonly() if readonly else view

            needed_bytes = sum(total for _i, _d, _o, total, _nc, _cl in needed_groups)
            use_reader = (
                nthreads > 1
                and needed_bytes >= max(_DIRECT_BUFFER_BYTES, _PIPELINE_BYTES)
                and (len(needed_groups) > 1 or any(nc > 1 for _i, _d, _o, _t, nc, _cl in needed_groups))
            )
            reader = _ChunkReader(handle, nthreads) if use_reader else None
            in_flight_transient = 0
            transient_limit = max(1, 2 * max(_GROUP_BYTES, _PIPELINE_BYTES))
            try:
                for indices, descriptors, offsets, total, n_chunks, chunk_list in needed_groups:
                    # Detach selected buffers from a multi-buffer packed group immediately after the group finishes
                    # so reading one small item from each of many packed groups never retains all group backings.
                    # Compare against unpadded payload bytes so 64-byte alignment padding never forces a copy
                    # when every buffer in the group is selected; skip intermediate copy for matching ``out=`` targets.
                    group_bytes = sum(size for size, _readonly in descriptors)
                    selected_bytes = sum(
                        size for index, (size, _readonly) in zip(indices, descriptors, strict=False) if index in needed
                    )
                    if (
                        len(descriptors) > 1
                        and n_chunks == 1
                        and total >= (1 << 20)
                        and selected_bytes * 2 < total
                        and _has_decompress_slice()
                    ):
                        # Legacy large packed group: verify the compressed chunk once and decompress
                        # only the Blosc2 blocks covering requested buffers (avoids 128 MiB amplification,
                        # both single-threaded and multi-threaded).
                        handle.seek(chunk_list)
                        chunks = _chunk_layout(handle, total, n_chunks, metadata_offset, "buffer group")
                        _raw_size, compressed_size, checksum, payload_offset = chunks[0]
                        handle.seek(payload_offset)
                        compressed = _read_exact(handle, compressed_size, "buffer group chunk 0 payload")
                        if zlib.crc32(compressed) != checksum:
                            raise ValueError("corrupt checkpoint: buffer group chunk 0 checksum mismatch")
                        for index, (size, readonly), offset in zip(indices, descriptors, offsets, strict=False):
                            if index not in needed:
                                continue
                            if index in destinations:
                                dest = destinations[index]
                                _decompress_slice(compressed, offset, size, dest, "buffer group chunk 0")
                                view = dest
                            else:
                                copy = _aligned_buffer(size)
                                _decompress_slice(compressed, offset, size, copy, "buffer group chunk 0")
                                view = memoryview(copy)
                            real_buffers[index] = view.toreadonly() if readonly else view
                        continue
                    detach = len(descriptors) > 1 and selected_bytes < group_bytes
                    has_packed_dest = len(descriptors) > 1 and any(
                        index in destinations for index in indices if index in needed
                    )
                    transient = total if (detach or has_packed_dest) else 0
                    if reader is not None and transient:
                        while (
                            reader.has_pending
                            and in_flight_transient > 0
                            and in_flight_transient + transient > transient_limit
                        ):
                            reader.progress()
                        in_flight_transient += transient
                    handle.seek(chunk_list)
                    destination = destinations.get(indices.start) if len(descriptors) == 1 else None
                    if reader is not None:

                        def _finish(
                            buf,
                            *,
                            _indices=indices,
                            _descriptors=descriptors,
                            _offsets=offsets,
                            _detach=detach,
                            _transient=transient,
                        ):
                            nonlocal in_flight_transient
                            try:
                                _extract_group(_indices, _descriptors, _offsets, buf, detach=_detach)
                            finally:
                                in_flight_transient -= _transient

                        buf = _read_chunks(
                            handle,
                            total,
                            n_chunks,
                            metadata_offset,
                            nthreads,
                            "buffer group",
                            reader=reader,
                            out=destination,
                            on_done=_finish,
                        )
                        del buf
                    else:
                        buf = _read_chunks(
                            handle,
                            total,
                            n_chunks,
                            metadata_offset,
                            nthreads,
                            "buffer group",
                            reader=None,
                            out=destination,
                        )
                        _extract_group(indices, descriptors, offsets, buf, detach=detach)
                        del buf
                if reader is not None:
                    reader.flush()
            finally:
                if reader is not None:
                    reader.close()

        result = selected(
            _PlaceholderBuffers(expected_buffers, real=real_buffers, use_ndarray=placeholders.use_ndarray)
        )
        for key, target in out.items():
            if not np.shares_memory(result[key], target):
                _copy_into(target, result[key])
            result[key] = target
        return result


def _read_header(handle, path):
    handle.seek(0, os.SEEK_END)
    file_size = handle.tell()
    handle.seek(0)
    if file_size < _HEADER.size + _U64.size + _U32.size:
        raise ValueError(f"{path}: corrupt checkpoint (truncated header)")
    magic, metadata_offset, expected_buffers = _HEADER.unpack(_read_exact(handle, _HEADER.size, "header"))
    if magic != _MAGIC:
        raise ValueError(f"{path}: not a payload file (bad magic)")
    if not (_HEADER.size <= metadata_offset <= file_size):
        raise ValueError(f"{path}: corrupt checkpoint (bad metadata offset)")
    return file_size, metadata_offset, expected_buffers


def read_payload(path, *, nthreads=1):
    """Read a standalone payload file written by :func:`write_payload`."""
    with open(path, "rb") as handle:
        file_size, metadata_offset, expected_buffers = _read_header(handle, path)
        return decode(handle, _HEADER.size, file_size, metadata_offset, expected_buffers, nthreads)


def _affinity_cpus() -> int:
    """CPUs this process may run on (its affinity mask; the node's count only where no mask exists)."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    return max(1, int(count))


__all__ = [
    "cpu_threads",
    "thread_setting",
    "encode",
    "write_payload",
    "decode",
    "decode_items",
    "read_payload",
    "CLEVEL",
    "FAST_CLEVEL",
    "PAYLOAD_SUFFIX",
]
