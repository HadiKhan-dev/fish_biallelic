"""Keep shared arrays and resident state in bounded, fail-fast forkserver workers.

Owns transport, shared-array lifetimes and the two native recycling cadences.
Scheduling/admission belongs to scheduler; science never opens a pool.
Graph tasks also own eager kernel compilation. Methods: ENG-21, ENG-22 and ENG-24 in
docs/methods/execution.md. Constants use bytes and seconds as named.
"""

from __future__ import annotations

import atexit
import bisect
import functools
import gc
import io
import logging
import math
import mmap
import multiprocessing as mp
import os
import pickle
import re
import sys
import tempfile
import threading
import time
import traceback
import weakref
import zlib
from collections import deque
from collections.abc import Callable, Container, Mapping
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import count
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any, TypeVar, cast

import numba
import numpy as np

from ..core.errors import InvariantError, SettingsError
from ..core.immutable import declared_immutable
from ..core.kernels import kernel
from . import runtime as bootstrap
from .cpu import (
    CpuBudget,
    PoolCounters,
    PoolShareBudget,
    budget_context,
    thread_team,
)
from .graph import Expansion, PackedCall, ResultRef, Task, TaskKey, _field_names, _readonly
from .memory import (
    adopted,
    malloc_trim,
    memory_governor,
    release_memory,
    task_peak_bytes,
    task_peak_start,
)

_LOG = logging.getLogger(__name__)
_DIGITS_RE = re.compile(r"[0-9]+")
__all__ = [
    "SharedArrayRef",
    "MappedArrayRef",
    "new_segment",
    "empty_shared_array",
    "attach_shared_array",
    "close_shared_memory",
    "main_module_guard",
    "recycle_threshold",
    "ResidentRef",
    "WorkerReply",
    "retain",
    "release_resident",
    "resident_value",
    "resident_or_load",
    "release_resident_namespace",
    "SharedValue",
    "share_value",
    "call_shared",
    "release_shared_value",
    "share_output",
    "release_output",
    "current_affinity",
    "owned_shared_ref",
    "RecyclingPolicy",
    "WorkerGroup",
]

COPY_CHUNK_BYTES = 1 << 20  # ENG-24: copy partitions of 1 MiB.
_PARALLEL_COPY_BYTES = 4 << 20


@dataclass(frozen=True)
class SharedArrayRef:
    """What a worker needs to attach a shared array: segment name, shape and dtype (string)."""

    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class MappedArrayRef:
    """Read-only file bytes pinned by the publishing process until the last consumer.

    The proc-fd path remains open even after the source mapping closes or its file
    is unlinked. Shape/order are view metadata; no scientific array is copied.
    """

    name: str
    offset: int
    shape: tuple[int, ...]
    dtype: str


class _FilePin:
    """One independent read-only descriptor for an existing mapped backing."""

    def __init__(self, fd: int):
        self.fd = fd
        self.name = f"/proc/{os.getpid()}/fd/{fd}"

    def close(self) -> None:
        os.close(self.fd)


def _plain_dtype(dtype: np.dtype) -> bool:
    """Whether ``dtype.str``, which a SharedArrayRef carries, names ``dtype`` exactly (no objects, fields, subarrays or
    metadata)."""
    if dtype.hasobject or dtype.fields is not None or dtype.subdtype is not None or dtype.metadata is not None:
        return False
    return np.dtype(dtype.str) == dtype


def _require_plain_dtype(dtype: np.dtype, *, context: str = "shared memory") -> None:
    if dtype.hasobject:
        raise TypeError(f"object arrays cannot be transported by {context}")
    if not _plain_dtype(dtype):
        raise TypeError(f"structured or non-plain dtype {dtype!r} cannot be transported by {context}")


def _readonly_base(array: np.ndarray) -> Any:
    """Return the terminal read-only base (bytes, mmap, or base ndarray), or None if writable or non-plain."""
    if not _plain_dtype(array.dtype):
        return None
    item: Any = array
    while isinstance(item, np.ndarray):
        if item.flags.writeable:
            return None
        if item.base is None:
            return item
        item = item.base
    return item.obj if isinstance(item, memoryview) else item


def _read_only_mapping(array: np.ndarray) -> bool:
    """Cheap candidate check; actual mapping permissions are checked before reuse."""
    return bool(array.nbytes) and isinstance(_readonly_base(array), mmap.mmap)


class _ProcMaps:
    """Lazy per-operation snapshot of ``/proc/self/maps`` with O(log VMA) interval lookup."""

    __slots__ = ("entries", "starts", "loaded")

    def __init__(self) -> None:
        self.entries: list[tuple[int, int, str, int, int, int, str]] | None = None
        self.starts: list[int] | None = None
        self.loaded = False

    def read(self) -> list[tuple[int, int, str, int, int, int, str]] | None:
        if not self.loaded:
            self.entries = _parse_proc_maps()
            self.starts = [entry[0] for entry in self.entries] if self.entries else None
            self.loaded = True
        return self.entries

    def find(self, address: int, end: int) -> tuple[int, int, str, int, int, int, str] | None:
        entries = self.read()
        starts = self.starts
        if not entries or starts is None:
            return None
        pos = bisect.bisect_right(starts, address) - 1
        if pos >= 0:
            entry = entries[pos]
            if entry[0] <= address and end <= entry[1]:
                return entry
        return None


def _parse_proc_maps() -> list[tuple[int, int, str, int, int, int, str]] | None:
    """Parse /proc/self/maps once into (first, last, permissions, offset, device, inode, path) tuples."""
    try:
        lines = Path("/proc/self/maps").read_text().splitlines()
    except OSError:
        return None
    entries: list[tuple[int, int, str, int, int, int, str]] = []
    for line in lines:
        parts = line.split(None, 5)
        if len(parts) != 6:
            continue
        span, permissions, offset, device, inode_text, path = parts
        inode = int(inode_text)
        if not inode:
            continue
        first_s, last_s = span.split("-")
        major_s, minor_s = device.split(":")
        entries.append(
            (
                int(first_s, 16),
                int(last_s, 16),
                permissions,
                int(offset, 16),
                os.makedev(int(major_s, 16), int(minor_s, 16)),
                inode,
                path,
            )
        )
    if len(entries) > 1 and any(entries[i][0] < entries[i - 1][0] for i in range(1, len(entries))):
        entries.sort(key=lambda entry: entry[0])
    return entries


def _mapped_source(
    array: np.ndarray, *, maps: _ProcMaps | list[tuple[int, int, str, int, int, int, str]] | None = None
) -> tuple[int, int, int, str] | None:
    """Device, inode, byte offset and path of a contiguous immutable file region.

    A private copy-on-write mapping may differ from the file and must be copied.
    Writable file maps are also copied. Read-only views of engine/shared tmpfs
    inputs follow SharedValue's immutable-input lifetime contract.
    """
    if not _read_only_mapping(array):
        return None
    address = int(array.__array_interface__["data"][0])
    end = address + array.nbytes
    if isinstance(maps, _ProcMaps):
        match = maps.find(address, end)
    else:
        entries = _parse_proc_maps() if maps is None else maps
        match = None
        if entries:
            pos = bisect.bisect_right(entries, address, key=lambda entry: entry[0]) - 1
            if pos >= 0 and entries[pos][0] <= address and end <= entries[pos][1]:
                match = entries[pos]
    if match is None:
        return None
    first, _last, permissions, offset, device, inode, path = match
    shared_tmpfs = path.startswith("/dev/shm/") and permissions.endswith("s")
    if "w" in permissions and not shared_tmpfs:
        return None
    return device, inode, offset + address - first, path


def _pin_file(source: tuple[int, int, int, str]) -> _FilePin | None:
    """Pin the exact inode when reopenable; otherwise leave the snapshot-copy route."""
    device, inode, _, path = source
    paths = [path] if not path.endswith(" (deleted)") else []
    try:
        paths.extend(str(entry) for entry in Path("/proc/self/fd").iterdir())
    except OSError:
        return None
    for candidate in paths:
        try:
            stat = os.stat(candidate)
            if (stat.st_dev, stat.st_ino) != (device, inode):
                continue  # do not open unrelated pipes/sockets while finding the mapping
            fd = os.open(candidate, os.O_RDONLY)
        except OSError:
            continue
        stat = os.fstat(fd)
        if (stat.st_dev, stat.st_ino) == (device, inode):
            return _FilePin(fd)
        os.close(fd)
    return None  # anonymous mappings and deleted trackfd=False maps have no reopenable fd


def _ref_nbytes(reference: SharedArrayRef | MappedArrayRef) -> int:
    return math.prod(reference.shape) * np.dtype(reference.dtype).itemsize


def _attach_array(reference: SharedArrayRef | MappedArrayRef) -> tuple[Any, np.ndarray]:
    if isinstance(reference, SharedArrayRef):
        return attach_shared_array(reference, track=False)
    fd = os.open(reference.name, os.O_RDONLY)
    try:
        start = reference.offset - reference.offset % mmap.ALLOCATIONGRANULARITY
        delta = reference.offset - start
        handle = mmap.mmap(fd, _ref_nbytes(reference) + delta, access=mmap.ACCESS_READ, offset=start)
    finally:
        os.close(fd)
    try:
        return handle, np.ndarray(reference.shape, dtype=reference.dtype, buffer=handle, offset=delta)
    except BaseException:
        handle.close()
        raise


def _array_reference(reference: SharedArrayRef | MappedArrayRef, array: np.ndarray):
    """Another shape/dtype over the same contiguous bytes (Fortran already transposed)."""
    if isinstance(reference, MappedArrayRef):
        return MappedArrayRef(reference.name, reference.offset, tuple(array.shape), array.dtype.str)
    return SharedArrayRef(reference.name, tuple(array.shape), array.dtype.str)


def new_segment(size: int, *, name: str | None = None, track: bool = True) -> SharedMemory:
    """A new segment of ``size`` bytes (at least one) named after the run (see the module docstring), or ``name``
    (FileExistsError if it exists). ``track=False`` leaves it out of this process's resource tracker: a segment a
    worker creates for its coordinator to adopt."""
    from .memory import mark_in_use, segment_name

    for _ in range(1 if name is not None else 64):
        try:
            # Python 3.13+ lets the creator control resource-tracker ownership.
            handle = SharedMemory(name=name or segment_name(), create=True, size=max(int(size), 1), track=track)
        except FileExistsError:
            if name is not None:
                raise
            continue
        mark_in_use(getattr(handle, "_fd", -1))
        return handle
    raise FileExistsError("no free shared-memory segment name")


@kernel(overloads="u8[1]:?, u8[1]", cache=True, parallel=True, nogil=True)
def _copy_shared_bytes(source, destination):
    chunk = COPY_CHUNK_BYTES
    for part in numba.prange((source.size + chunk - 1) // chunk):
        start = part * chunk
        stop = min(source.size, start + chunk)
        destination[start:stop] = source[start:stop]


def _shareable(array) -> np.ndarray:
    contiguous = np.ascontiguousarray(array)
    _require_plain_dtype(contiguous.dtype)
    return contiguous


def _fill_shared(
    contiguous: np.ndarray, handle: SharedMemory, copy_threads: int, *, capped: bool = True
) -> SharedArrayRef:
    """Copy into an allocated segment (create_shared_array's second half); the caller owns failure cleanup.
    ``capped=False``: ``copy_threads`` already accounts for the CPUs the caller may use (a reply copy borrowing its
    lane's idle CPUs), so it is not capped at the task's claim again."""
    threads = int(copy_threads)
    if threads > 1 and contiguous.nbytes >= _PARALLEL_COPY_BYTES:
        from .cpu import authority_threads, thread_team

        with thread_team(authority_threads(threads) if capped else threads):
            _copy_shared_bytes(
                np.frombuffer(memoryview(contiguous), dtype=np.uint8),
                np.frombuffer(cast(memoryview, handle.buf), dtype=np.uint8, count=contiguous.nbytes),
            )
    else:
        np.copyto(np.ndarray(contiguous.shape, dtype=contiguous.dtype, buffer=handle.buf), contiguous)
    return SharedArrayRef(handle.name, tuple(contiguous.shape), contiguous.dtype.str)


def empty_shared_array(shape, dtype) -> tuple[SharedMemory, SharedArrayRef, np.ndarray]:
    """A new uninitialised segment for an array of ``shape`` and ``dtype``: (handle, reference, writable view).

    The caller fills it (e.g. in one parallel scan), passes ``reference`` to pools (``shared={"name": reference}``:
    attached, not copied). The allocation contributes to measured memory pressure.
    At the end the caller drops the view, closes and unlinks the segment
    (close_shared_memory([handle], unlink=True)).
    """
    dtype = np.dtype(dtype)
    _require_plain_dtype(dtype)
    shape = tuple(int(extent) for extent in shape)
    handle = new_segment(math.prod(shape) * dtype.itemsize)
    try:
        return (
            handle,
            SharedArrayRef(handle.name, shape, dtype.str),
            np.ndarray(shape, dtype=dtype, buffer=handle.buf),
        )
    except BaseException:
        close_shared_memory([handle], unlink=True)
        raise


def attach_shared_array(ref: SharedArrayRef, *, track: bool = False) -> tuple[SharedMemory, np.ndarray]:
    """Attach to a segment created by create_shared_array; return (handle, array view).

    Defaults ``track=False`` because attachers do not own segment unlinking (Python 3.13+
    otherwise registers attached segments with the attacher's resource tracker).
    """
    from .memory import mark_in_use

    dtype = np.dtype(ref.dtype)
    handle = SharedMemory(name=ref.name, create=False, track=track)
    mark_in_use(getattr(handle, "_fd", -1))
    try:
        buffer = handle.buf
        assert buffer is not None
        if math.prod(ref.shape) * dtype.itemsize > len(buffer):
            raise ValueError("shared-array reference describes more bytes than the segment")
        return (handle, np.ndarray(ref.shape, dtype=dtype, buffer=handle.buf))
    except BaseException:
        handle.close()
        raise


def close_shared_memory(handles, *, unlink: bool = False) -> None:
    """Close handles, optionally unlinking their segments (best effort)."""
    for handle in handles:
        try:
            handle.close()
        except (OSError, BufferError, ValueError):
            pass
        if unlink:
            try:
                handle.unlink()
            except OSError:
                pass


RECYCLE_MIN_BYTES = 256 << 20
RECYCLE_MAX_BYTES = 1 << 30
# Give a worker time to release native resources before its coordinator escalates.
# runtime.COORDINATOR_GRACE_SECONDS also covers the coordinator's bounded reaping.
GROUP_TERMINATE_GRACE_SECONDS = 10.0
# A retiring worker has delivered its result; the coordinator waits this long for its exit
# inline, then replaces it at once and checks the exit later. Tearing down a worker that held tens
# of GiB can take longer than a second, which is not a failure.
RETIRE_JOIN_SECONDS = 1.0
# Liveness bound on a retired worker's exit: still alive after this long counts as hung.
RETIRE_EXIT_SECONDS = 300.0
RECYCLE_CHECK_SECONDS = 0.2
_GUARD_LOCK = threading.RLock()
_GUARD_DEPTH = 0
_GUARD_SAVED = None
# A forkserver listens on <multiprocessing's temporary directory>/sock-<12 hex digits>, and a socket path holds at
# most 107 bytes on Linux (103 on macOS and the BSDs). CPython 3.14 moves that directory off a long TMPDIR to /tmp,
# but sizes the socket name as 8 characters. Account for the full socket path to prevent
# an AF_UNIX path-length failure when creating a pool.
_SOCKET_NAME_BYTES = len("/sock-") + 12
_SOCKET_PATH_LIMIT = 107 if sys.platform.startswith("linux") else 103
_SYSTEM_TEMPORARY_DIRECTORIES = ("/tmp", "/var/tmp", "/usr/tmp")


def _short_socket_directory() -> None:
    """Keep multiprocessing's per-process temporary directory, which holds only its sockets, short enough for a
    forkserver's listener: when TMPDIR is too long, that one directory moves to the system temporary directory. TMPDIR
    and every other temporary file stay where the user put them."""
    if os.name == "nt":
        return
    import shutil
    import tempfile
    from multiprocessing import process, util

    config = cast(Any, process.current_process())._config  # where multiprocessing.util.get_temp_dir() keeps it
    directory = config.get("tempdir") or os.path.join(tempfile.gettempdir(), "pymp-XXXXXXXX")
    if len(os.fsencode(directory)) + _SOCKET_NAME_BYTES <= _SOCKET_PATH_LIMIT:
        return
    base = next((d for d in _SYSTEM_TEMPORARY_DIRECTORIES if os.access(d, os.W_OK | os.X_OK)), None)
    if base is None:
        raise SettingsError(
            f"TMPDIR {tempfile.gettempdir()} is too long for worker sockets and no system temporary directory "
            "(/tmp) is writable: set TMPDIR to a shorter path"
        )
    directory = tempfile.mkdtemp(prefix="pymp-", dir=base)
    util.Finalize(None, shutil.rmtree, args=(directory,), kwargs={"ignore_errors": True}, exitpriority=-100)
    config["tempdir"] = directory


@contextmanager
def main_module_guard():
    """Prevent new workers from re-executing the caller's entry script while processes start.

    A started worker imports the parent's __main__ by path unless __main__ has neither __file__ nor __spec__; a
    script without an ``if __name__ == "__main__"`` guard would then run again in every worker. Thread-safe and
    reentrant (pool handler threads start replacement workers concurrently); the values are restored when the
    last holder leaves.
    """
    global _GUARD_DEPTH, _GUARD_SAVED
    with _GUARD_LOCK:
        if _GUARD_DEPTH == 0:
            # Every engine process start passes here: its forkserver's socket path must fit (_short_socket_directory).
            _short_socket_directory()
            main_module = sys.modules.get("__main__")
            _GUARD_SAVED = (main_module, getattr(main_module, "__file__", None), getattr(main_module, "__spec__", None))
            if main_module is not None:
                if hasattr(main_module, "__file__"):
                    del main_module.__file__
                main_module.__spec__ = None
        _GUARD_DEPTH += 1
    try:
        yield
    finally:
        with _GUARD_LOCK:
            _GUARD_DEPTH -= 1
            if _GUARD_DEPTH == 0:
                main_module, saved_file, saved_spec = _GUARD_SAVED
                if main_module is not None:
                    if saved_file is not None:
                        main_module.__file__ = saved_file
                    main_module.__spec__ = saved_spec
                _GUARD_SAVED = None


def _private_bytes() -> int | None:
    """This process's private resident memory (USS: Private_Clean + Private_Dirty of /proc/self/smaps_rollup)."""
    try:
        total = 0
        with open("/proc/self/smaps_rollup", "rb") as handle:
            for line in handle:
                if line.startswith((b"Private_Clean:", b"Private_Dirty:")):
                    total += int(line.split()[1]) << 10
        return total
    except (OSError, ValueError, IndexError):
        return None


def recycle_threshold(processes: int, recycle_bytes: int | None = None) -> int:
    """The private-memory growth after which a worker is replaced: ``recycle_bytes`` if given (0: never), else a
    quarter of a worker's share of the run's memory limit within RECYCLE_MIN_BYTES..RECYCLE_MAX_BYTES."""
    if recycle_bytes is None:
        recycle_bytes = min(
            RECYCLE_MAX_BYTES, max(RECYCLE_MIN_BYTES, memory_governor().limit // (4 * max(1, int(processes))))
        )
    return max(0, int(recycle_bytes))


@dataclass(frozen=True)
class ResidentRef:
    """A borrowed reference resolved only by the worker holding its affinity."""

    affinity: str
    key: str


@dataclass(frozen=True)
class WorkerReply:
    """One completed action plus its resource accounting and retirement notice."""

    key: TaskKey
    value: Any
    wall_seconds: float
    cpu_seconds: float
    peak_bytes: int | None
    resident_affinities: tuple[str, ...]
    retire: bool = False
    threads: tuple[int, int] = (1, 1)  # CPUs the task held at its start and at most while it ran
    diagnostics: tuple[str, ...] = ()
    publish_lock_wait_seconds: float = 0.0
    publish_fsync_seconds: float = 0.0
    thread_seconds: tuple[tuple[int, float], ...] = ()  # seconds at each claimed CPU count


_RESIDENT: dict[tuple[str, str], Any] = {}
_RESIDENT_COUNTS: dict[str, int] = {}
_RESIDENT_TRACKED = 0
_RESIDENT_AFFINITIES_CACHE: tuple[str, ...] | None = ()
_RELOADABLE: set[tuple[str, str]] = set()  # Cache entries only; explicit ResidentRefs stay pinned.
_ACTIVE_AFFINITY: str | None = None


def _resident_put(identity: tuple[str, str], value: Any) -> None:
    global _RESIDENT_TRACKED, _RESIDENT_AFFINITIES_CACHE
    is_new = identity not in _RESIDENT
    _RESIDENT[identity] = value
    if is_new:
        _RESIDENT_TRACKED += 1
        affinity = identity[0]
        prev = _RESIDENT_COUNTS.get(affinity, 0)
        _RESIDENT_COUNTS[affinity] = prev + 1
        if prev == 0:
            _RESIDENT_AFFINITIES_CACHE = None


def _resident_remove(identity: tuple[str, str]) -> bool:
    global _RESIDENT_TRACKED, _RESIDENT_AFFINITIES_CACHE
    if identity not in _RESIDENT:
        return False
    del _RESIDENT[identity]
    _RESIDENT_TRACKED -= 1
    affinity = identity[0]
    remaining = _RESIDENT_COUNTS.get(affinity, 1) - 1
    if remaining <= 0:
        _RESIDENT_COUNTS.pop(affinity, None)
        _RESIDENT_AFFINITIES_CACHE = None
    else:
        _RESIDENT_COUNTS[affinity] = remaining
    return True


def _claim_identity(table: dict[tuple[str, str], Any], key: str, kind: str) -> tuple[str, str]:
    if _ACTIVE_AFFINITY is None:
        raise InvariantError(f"{kind} requires task affinity")
    identity = (_ACTIVE_AFFINITY, key)
    if identity in table:
        raise InvariantError(f"{kind} key already exists: {identity}")
    return identity


def _resident_affinities() -> tuple[str, ...]:
    global _RESIDENT_TRACKED, _RESIDENT_AFFINITIES_CACHE
    if _RESIDENT_TRACKED != len(_RESIDENT):
        _RESIDENT_COUNTS.clear()
        for affinity, _ in _RESIDENT:
            _RESIDENT_COUNTS[affinity] = _RESIDENT_COUNTS.get(affinity, 0) + 1
        _RESIDENT_TRACKED = len(_RESIDENT)
        _RESIDENT_AFFINITIES_CACHE = None
    if _RESIDENT_AFFINITIES_CACHE is None:
        _RESIDENT_AFFINITIES_CACHE = tuple(sorted(_RESIDENT_COUNTS))
    return _RESIDENT_AFFINITIES_CACHE


def retain(value: Any, key: str) -> ResidentRef:
    """Retain a large value without serializing it back to the scheduler.

    Called by an affinity action. Consecutive actions receive the same object;
    explicit release is required before its worker may recycle.
    """
    identity = _claim_identity(_RESIDENT, key, "retained state")
    _resident_put(identity, value)
    return ResidentRef(*identity)


def release_resident(reference: ResidentRef) -> None:
    """Release one retained value at its declared last consumer."""
    if reference.affinity != _ACTIVE_AFFINITY:
        raise InvariantError("resident state may only be released by its affinity")
    identity = (reference.affinity, reference.key)
    if not _resident_remove(identity):
        raise KeyError(identity)
    _RELOADABLE.discard(identity)


def resident_value(reference: ResidentRef) -> Any:
    """Borrow state within its lifetime; returning this value copies across workers."""
    try:
        return _RESIDENT[reference.affinity, reference.key]
    except KeyError as error:
        raise InvariantError(f"resident reference is absent or released: {reference}") from error


_Loaded = TypeVar("_Loaded")


def resident_or_load(key: str, load: Callable[[], _Loaded]) -> _Loaded:
    """The value an earlier action of the running affinity retained under ``key``, else ``load()``, retained for the
    affinity's later actions until released (release_resident_namespace) or until the graph ends.

    ``key`` names what determines the value, such as the store record identities it is decoded from, so a retained
    value equals a fresh load and a worker without it (another worker, a resumed run) simply loads it again. Every
    later action receives the same object: values are immutable (frozen records, tuples, read-only arrays). Outside
    an affinity action the value is only loaded."""
    if _ACTIVE_AFFINITY is None:
        return load()
    identity = (_ACTIVE_AFFINITY, key)
    if identity not in _RESIDENT:
        _resident_put(identity, load())
        _RELOADABLE.add(identity)
    return _RESIDENT[identity]


def release_resident_namespace(namespace: str) -> None:
    """Release the running affinity's values retained under ``namespace/...`` keys, at their declared last consumer
    (values never loaded on this worker have nothing to release)."""
    if _ACTIVE_AFFINITY is None:
        return
    prefix = namespace + "/"
    for identity in [item for item in _RESIDENT if item[0] == _ACTIVE_AFFINITY and item[1].startswith(prefix)]:
        _resident_remove(identity)
        _RELOADABLE.discard(identity)


def _release_idle_cache() -> int:
    """Drop only reloadable state, at an idle task boundary; live continuations stay.

    A cache loader is identity-keyed and recreates the same immutable value. A
    continuation may still refer to that value; Python then keeps it alive until
    the continuation finishes. Attached segments close only after their last view.
    """
    count = 0
    for identity in _RELOADABLE:
        if _resident_remove(identity):
            count += 1
    _RELOADABLE.clear()
    release_memory()
    _drain_shared_closes()
    _retry_reply_closes()
    return count


@dataclass(frozen=True)
class SharedValue:
    """A read-only value over copied or pinned immutable backing (ENG-24 transport).

    The independent subtasks of that action's Expansion receive this small reference instead of the
    arrays and attach them without copying (call_shared). The owner releases the segments at its
    declared last consumer, normally the Expansion's gather on the same affinity (release_shared_value).
    ``plan`` mirrors the value: dataclasses, C- or Fortran-ordered arrays, tuples of 1-D arrays of one
    dtype, and plain picklable leaves.
    """

    affinity: str
    key: str
    plan: Any
    arrays: tuple[tuple[str, SharedArrayRef | MappedArrayRef], ...]


class _SharedBacking:
    """A copied segment or pinned file shared by independent SharedValue lifetimes."""

    def __init__(self, key: tuple | None, handle: SharedMemory | _FilePin):
        self.key, self.handle, self.users = key, handle, 0
        # Weak source views validate address reuse without retaining the private twin.
        self.sources: dict[int, weakref.ref] = {}

    def release(self) -> None:
        self.users -= 1
        if self.users:
            return
        if self.key is not None and _SHARED_BACKINGS.get(self.key) is self:
            del _SHARED_BACKINGS[self.key]
        if isinstance(self.handle, SharedMemory):
            try:
                self.handle.unlink()
            except OSError:
                pass
            _close_or_defer_handle(self.handle)
            _announce_shared("shared-", (self.handle.name,))
        else:
            self.handle.close()


_SHARED_BACKINGS: dict[tuple, _SharedBacking] = {}
_SHARED_OWNED: dict[tuple[str, str], list[_SharedBacking]] = {}
_SHARED_UNCLOSED: dict[int, tuple[SharedMemory | mmap.mmap, weakref.ref]] = {}
_SHARED_READY_CLOSE: deque[SharedMemory | mmap.mmap] = deque()
_SHARED_CLOSE_LOCK = threading.RLock()
_SHARED_HANDLE_IDS = count()
# A graph worker's connection to its coordinator (None elsewhere). Each owned segment's name is announced on it as
# soon as the segment is allocated (before it is filled), and its release afterwards, so the coordinator unlinks
# whatever remains when it aborts or closes the group, even if this worker is terminated or killed mid-copy.
_OWNER_CHANNEL: Any = None


def _announce_shared(kind: str, names: tuple[str, ...]) -> None:
    """Tell the coordinator that this worker now owns ("shared+") or has released ("shared-") ``names``."""
    global _OWNER_CHANNEL
    channel = _OWNER_CHANNEL
    if channel is not None and names:
        try:
            channel.send((kind, names))
        except (OSError, EOFError):
            _OWNER_CHANNEL = None


def _share_plan(value: Any, name: str, arrays: dict[str, np.ndarray]) -> Any:
    from dataclasses import fields, is_dataclass

    if isinstance(value, np.ndarray):
        _require_plain_dtype(value.dtype, context=f"shared memory ({name})")
        if value.flags.c_contiguous:
            arrays[name] = value
            return ("array", name, "C")
        if value.flags.f_contiguous:
            arrays[name] = value.T  # C-contiguous view; the attached array is transposed back (same strides)
            return ("array", name, "F")
        raise InvariantError(f"{name}: a shared array must be C- or Fortran-contiguous")
    if is_dataclass(value) and not isinstance(value, type):
        return (
            "dataclass",
            type(value),
            tuple((f.name, _share_plan(getattr(value, f.name), f"{name}.{f.name}", arrays)) for f in fields(value)),
        )
    if (
        isinstance(value, tuple)
        and value
        and all(isinstance(part, np.ndarray) and part.ndim == 1 for part in value)
        and len({part.dtype for part in value}) == 1
        and _plain_dtype(value[0].dtype)
    ):
        lengths = np.asarray([len(part) for part in value], dtype=np.int64)
        arrays[name + "/offsets"] = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
        arrays[name + "/values"] = np.concatenate(value)
        return ("ragged", name)
    return ("value", value)


def _shared_build(plan: Any, attached: dict[str, np.ndarray]) -> Any:
    kind = plan[0]
    if kind == "array":
        array = attached[plan[1]]
        return array.T if plan[2] == "F" else array
    if kind == "dataclass":
        return plan[1](**{name: _shared_build(entry, attached) for name, entry in plan[2]})
    if kind == "ragged":
        offsets, values = attached[plan[1] + "/offsets"], attached[plan[1] + "/values"]
        return tuple(values[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1))
    return plan[1]


def share_value(value: Any, key: str, *, copy_threads: int = 1) -> SharedValue:
    """Publish arrays once per immutable backing; the affinity owns independent lifetime holds.

    Exact transport: every array keeps its values, shape, dtype and memory order. Any failure after
    allocation releases every acquired hold. Private mutable inputs are copied;
    read-only mapped/shared inputs borrow their pinned backing and must remain immutable
    until their last SharedValue releases it. Private copy-on-write data is copied.
    """
    identity = _claim_identity(_SHARED_OWNED, key, "shared value")
    arrays: dict[str, np.ndarray] = {}
    plan = _share_plan(value, key, arrays)
    # Ownership is registered (and announced to a coordinator) at each allocation, before the copy into it:
    # a worker stopped mid-construction leaves no segment its coordinator does not know about.
    handles: list[_SharedBacking] = []
    _SHARED_OWNED[identity] = handles
    references = []
    copied: dict[tuple[int, int], SharedArrayRef | MappedArrayRef] = {}
    reference: SharedArrayRef | MappedArrayRef
    pinned: set[_SharedBacking] = set()
    proc_maps = _ProcMaps()
    try:
        for name, array in arrays.items():
            descriptor = (array.__array_interface__["data"][0], array.nbytes)
            if descriptor in copied:
                references.append((name, _array_reference(copied[descriptor], array)))
                continue
            source = _mapped_source(array, maps=proc_maps) if _read_only_mapping(array) else None
            cache_key = (
                ("file", *source[:2]) if source is not None else (("copy", *descriptor) if _fixed(array) else None)
            )
            backing = _SHARED_BACKINGS.get(cache_key) if cache_key is not None else None
            if (
                backing is not None
                and source is None
                and not any(ref() is not None for ref in backing.sources.values())
            ):
                backing = None  # the old address can now belong to different bytes
            if backing is None:
                file = _pin_file(source) if source is not None else None
                if source is not None and file is None:
                    source, cache_key = None, None
                if source is not None:
                    backing = _SharedBacking(cache_key, cast(_FilePin, file))
                else:
                    contiguous = _shareable(array)
                    handle = new_segment(contiguous.nbytes)
                    _announce_shared("shared+", (handle.name,))
                    try:
                        _fill_shared(contiguous, handle, copy_threads)
                    except BaseException:
                        close_shared_memory([handle], unlink=True)
                        _announce_shared("shared-", (handle.name,))
                        raise
                    backing = _SharedBacking(cache_key, handle)
                if cache_key is not None:
                    _SHARED_BACKINGS[cache_key] = backing
            if backing not in pinned:
                backing.users += 1
                pinned.add(backing)
                handles.append(backing)
            if source is not None:
                reference = MappedArrayRef(backing.handle.name, source[2], tuple(array.shape), array.dtype.str)
            else:
                arr_id = id(array)
                existing_ref = backing.sources.get(arr_id)
                if existing_ref is None or existing_ref() is not array:
                    sources_map = backing.sources

                    def _drop_source(ref: weakref.ref, sources: dict[int, weakref.ref] = sources_map, key: int = arr_id) -> None:
                        if sources.get(key) is ref:
                            sources.pop(key, None)

                    backing.sources[arr_id] = weakref.ref(array, _drop_source)
                reference = SharedArrayRef(backing.handle.name, tuple(array.shape), array.dtype.str)
            copied[descriptor] = reference
            references.append((name, reference))
    except BaseException:
        _SHARED_OWNED.pop(identity, None)
        for backing in handles:
            try:
                backing.release()
            except Exception:
                pass
        raise
    return SharedValue(identity[0], identity[1], plan, tuple(references))


def _track_shared_handle(handle: SharedMemory | mmap.mmap, array: np.ndarray) -> None:
    """Record an attached mapping and queue it for closing when ``array`` (and all its views) dies."""
    token = next(_SHARED_HANDLE_IDS)

    def _on_dead(_ref: weakref.ref, key: int = token) -> None:
        with _SHARED_CLOSE_LOCK:
            entry = _SHARED_UNCLOSED.pop(key, None)
            if entry is not None:
                _SHARED_READY_CLOSE.append(entry[0])

    ref = weakref.ref(array, _on_dead)
    with _SHARED_CLOSE_LOCK:
        _SHARED_UNCLOSED[token] = (handle, ref)


def _close_or_defer_shared(handle: Any) -> None:
    """Close a shared-memory attachment, deferring it for retry if an exported buffer view still pins it."""
    try:
        handle.close()
    except BufferError:
        with _SHARED_CLOSE_LOCK:
            _SHARED_READY_CLOSE.append(handle)


def _drain_shared_closes() -> None:
    """Close every tracked mapping whose attached array has already been finalized."""
    with _SHARED_CLOSE_LOCK:
        if not _SHARED_READY_CLOSE:
            return
        pending = list(_SHARED_READY_CLOSE)
        _SHARED_READY_CLOSE.clear()
    retry = []
    for handle in pending:
        try:
            handle.close()
        except BufferError:
            retry.append(handle)
    if retry:
        with _SHARED_CLOSE_LOCK:
            _SHARED_READY_CLOSE.extendleft(reversed(retry))


def _close_unreferenced(entries: list[tuple[Any, Any]]) -> list[tuple[Any, Any]]:
    """Unmap attachments whose attached array no longer exists; return the others, to be retried later.

    NumPy keeps no buffer export on a shared segment (closing one under a live array would leave that
    array pointing at unmapped memory), so liveness is read from a weak reference to the attached array:
    every view of it, however derived, keeps it alive.
    """
    kept = []
    for handle, alive in entries:
        if alive() is not None:
            kept.append((handle, alive))
        else:
            _close_or_defer_shared(handle)
    return kept


def call_shared(reference: SharedValue, function: Any, *args: Any, **kwargs: Any) -> Any:
    """Call ``function(value, *args, **kwargs)`` on the attached read-only value of a SharedValue.

    The segments are attached without copying for this call only and unmapped afterwards once no
    array refers to them (otherwise at a later call or at process exit). The result must not refer to
    the shared arrays.
    """
    _drain_shared_closes()
    entries: list[tuple[Any, Any]] = []
    try:
        attached, unique = {}, {}
        for name, array_reference in reference.arrays:
            if array_reference not in unique:
                handle, array = _attach_array(array_reference)
                array.flags.writeable = False
                entries.append((handle, weakref.ref(array)))
                unique[array_reference] = array
                del array
            attached[name] = unique[array_reference]
        value = _shared_build(reference.plan, attached)
        del attached, unique
        try:
            return function(value, *args, **kwargs)
        finally:
            del value
    finally:
        for handle, alive in _close_unreferenced(entries):
            arr = alive()
            if arr is None:
                _close_or_defer_shared(handle)
            else:
                _track_shared_handle(handle, arr)


def release_shared_value(reference: SharedValue) -> None:
    """Close and unlink a SharedValue's segments; only its owning affinity may release it."""
    if reference.affinity != _ACTIVE_AFFINITY:
        raise InvariantError("a shared value may only be released by its affinity")
    handles = _SHARED_OWNED.pop((reference.affinity, reference.key))
    for backing in handles:
        backing.release()


_OWNED_ARRAY_REFS: dict[int, tuple[weakref.ref, SharedArrayRef, tuple[str, str], int]] = {}


def current_affinity() -> str | None:
    """The running task's affinity key, or None outside an affinity task."""
    return _ACTIVE_AFFINITY


def _register_array_ref(table: dict[int, tuple], array: np.ndarray, reference: Any, owner: Any) -> None:
    key = id(array)

    def forget(ref: weakref.ref, key: int = key) -> None:
        entry = table.get(key)
        if entry is not None and entry[0] is ref:
            table.pop(key, None)

    table[key] = (weakref.ref(array, forget), reference, owner, int(array.__array_interface__["data"][0]))


def _register_owned_array(array: np.ndarray, reference: SharedArrayRef, identity: tuple[str, str]) -> None:
    _register_array_ref(_OWNED_ARRAY_REFS, array, reference, identity)


def owned_shared_ref(array: np.ndarray) -> SharedArrayRef | None:
    """The live SharedArrayRef backing ``array`` if created by ``share_output`` on this worker, else None."""
    if not isinstance(array, np.ndarray) or not array.flags.c_contiguous or not _plain_dtype(array.dtype):
        return None
    address = int(array.__array_interface__["data"][0])
    item: Any = array
    while isinstance(item, np.ndarray):
        entry = _OWNED_ARRAY_REFS.get(id(item))
        if entry is not None and entry[0]() is item and entry[2] in _SHARED_OWNED:
            reference = entry[1]
            if address == entry[3] and array.nbytes == _ref_nbytes(reference):
                if tuple(array.shape) == reference.shape and array.dtype.str == reference.dtype:
                    return reference
                return SharedArrayRef(reference.name, tuple(array.shape), array.dtype.str)
        item = item.base
    return None


def share_output(shape, dtype, key: str) -> tuple[SharedArrayRef, np.ndarray]:
    """A writable shared array owned by the calling task's affinity like a SharedValue: subtasks attach
    its reference (attach_shared_array) and each fills its own part; ``release_output(key)`` unlinks it after its last
    use. Until then it is one of the affinity's owned segments, so the engine's failure paths unlink it as they unlink
    shared values (a failed task's holds, an aborted in-process graph, the coordinator's announced names, exit).
    Returns (reference, the owner's writable view)."""
    identity = _claim_identity(_SHARED_OWNED, key, "shared output")
    handle, reference, view = empty_shared_array(shape, dtype)
    backing = _SharedBacking(None, handle)
    backing.users = 1
    _SHARED_OWNED[identity] = [backing]
    _announce_shared("shared+", (handle.name,))
    _register_owned_array(view, reference, identity)
    return reference, view


def release_output(key: str, *, missing_ok: bool = False) -> None:
    """Unlink the calling affinity's shared output ``key`` (drop the views of it first)."""
    if missing_ok and (_ACTIVE_AFFINITY is None or (_ACTIVE_AFFINITY, key) not in _SHARED_OWNED):
        return
    release_shared_value(SharedValue(_ACTIVE_AFFINITY, key, None, ()))


def _release_all_shared() -> None:
    """Unlink every segment this process still owns (process exit or an aborted in-process graph)."""
    while _SHARED_OWNED:
        _, handles = _SHARED_OWNED.popitem()
        for backing in handles:
            try:
                backing.release()
            except Exception:
                pass


atexit.register(_release_all_shared)


@dataclass
class RecyclingPolicy:
    """ENG-21/22: pool chunk and affinity task have distinct check cadences."""

    threshold: int
    baseline: int | None = None
    checked_at: float = 0.0

    def eligible(self, *, affinity: bool, retained: bool, now: float | None = None) -> bool:
        if retained or self.threshold <= 0:
            return False
        now = time.monotonic() if now is None else now
        if not affinity and self.baseline is not None and now - self.checked_at < RECYCLE_CHECK_SECONDS:
            return False
        if self.baseline is None:
            (release_memory if affinity else malloc_trim)()
        self.checked_at = now
        private = _private_bytes()
        if private is None:
            return False
        if self.baseline is None:
            self.baseline = private
            return False
        if private - self.baseline <= self.threshold:
            return False
        (release_memory if affinity else malloc_trim)()
        private = _private_bytes()
        return private is not None and private - self.baseline > self.threshold


def _task_peak_threads() -> int:
    """The most CPUs this process's running task has held (its pool seat), 1 outside a pool."""
    from . import cpu

    seat = cpu.pool_seat()
    return 1 if seat is None else max(1, int(seat.peak))


def perform_task(
    task: Task, token: tuple[int, int] | tuple[int, int, int], budget: CpuBudget, *, keep_gathers: bool = False
) -> WorkerReply:
    global _ACTIVE_AFFINITY
    from ..store.protocol import ClaimBusy
    from .cooperation import Deferred
    from .runtime import task_boundary

    task_boundary()
    governor = memory_governor()
    governor.start(token[0], slot=token[2] if len(token) >= 3 else -1)
    _ACTIVE_AFFINITY = task.affinity
    start, cpu, peak = (time.perf_counter(), time.process_time(), task_peak_start())
    try:
        args, kwargs = (task.args, dict(task.kwargs))
        from .cpu import TaskBudget, executing_task
        from .records import ThreadUsage

        usage = ThreadUsage(task.resources.min_cores, start=start)
        budget = TaskBudget(budget, task.resources.min_cores, task.resources.max_cores, observe=usage.observe)
        team = budget.threads()
        if task.thread_argument is not None:
            kwargs[task.thread_argument] = team
        _readonly((args, kwargs))
        from ..store.container import capture_publish_timing
        from .records import capture_diagnostics

        try:
            with (
                capture_diagnostics() as diagnostics,
                capture_publish_timing() as publish_timing,
                executing_task(task.key),
                adopted(token),
                # Restore the outer mask after the finished task's budget unbinds.
                thread_team(team),
                budget_context(budget),
            ):
                value = _readonly(task.function(*args, **kwargs))
                if keep_gathers and task.affinity is not None and isinstance(value, Expansion):
                    subtasks = tuple(
                        _kept_task(child, task.affinity) if child.affinity == task.affinity else child
                        for child in value.subtasks
                    )
                    gather = (
                        _kept_task(value.gather, task.affinity)
                        if value.gather.affinity in (None, task.affinity)
                        else value.gather
                    )
                    value = replace(value, subtasks=subtasks, gather=gather)
        except ClaimBusy as error:
            value = Deferred(str(error))
        except bootstrap.RunInterrupted:
            raise
        except BaseException as error:
            # The existing exception transport retains observed I/O times even when no reply is produced.
            failure = bootstrap.task_failure(error)
            failure.publish_lock_wait_seconds = publish_timing.lock_wait_seconds
            failure.publish_fsync_seconds = publish_timing.fsync_seconds
            raise failure from error
        stop = time.perf_counter()
        return WorkerReply(
            task.key,
            value,
            stop - start,
            time.process_time() - cpu,
            task_peak_bytes(peak),
            _resident_affinities(),
            diagnostics=tuple(diagnostics),
            publish_lock_wait_seconds=publish_timing.lock_wait_seconds,
            publish_fsync_seconds=publish_timing.fsync_seconds,
            threads=(int(team), max(int(team), _task_peak_threads())),
            thread_seconds=usage.finish(stop),
        )
    finally:
        _ACTIVE_AFFINITY = None


def _round_label(key: Any) -> int:
    """A process-independent label of a task's round (stage, scope, round and its unit name without numbers): runtime
    widening compares a unit's wall only with finished units of the same label."""
    name = f"{key.stage}|{key.scope}|{key.round}|{_DIGITS_RE.sub('', str(key.unit))}"
    return zlib.crc32(name.encode()) & 0x7FFFFFFF


def _graph_worker(
    connection: Any, settings: Any, groups: tuple[PoolCounters, ...], threshold: int, prefix_directory: str
) -> None:
    """Persistent forkserver child; failure is sent once, never respawned in a loop.

    Owned shared values are unlinked whenever this loop ends (multiprocessing children skip atexit); a worker
    that is terminated instead leaves them to its coordinator, which knows their names (_announce_shared).
    """
    global _OWNER_CHANNEL

    from . import cpu
    from .cooperation import Deferred, watch_coordinator

    watch_coordinator()  # Before bootstrap, unpacking, CPU admission or a scientific call can block.
    from ..store.container import share_verified_prefixes

    share_verified_prefixes(prefix_directory)
    _OWNER_CHANNEL = connection
    try:
        with bootstrap.signal_boundary(lambda: None):
            bootstrap.apply_worker_settings(settings)
            seats = [cpu.PoolSeat(counters) for counters in groups]
            policy = RecyclingPolicy(threshold)
            connection.send(("ready", os.getpid()))
            while True:
                message = connection.recv()
                if message is None:
                    return
                if message == "trim-idle":
                    _release_idle_cache()
                    affinities = _resident_affinities()
                    connection.send(("idle-released", (affinities, False)))
                    continue
                if message == "release-idle":
                    _release_idle_cache()
                    affinities = _resident_affinities()
                    retire = not (_RESIDENT or _SHARED_OWNED)
                    connection.send(("idle-released", (affinities, retire)))
                    if retire:
                        return
                    continue
                task, token, lane = message
                if isinstance(task, _PackedTask):
                    task = task.load()
                seat = seats[lane]
                cpu.set_pool_seat(seat)
                seat.begin_task(
                    task.resources.min_cores, width=task.resources.width, label=_round_label(task.key), dispatched=True
                )
                # Failed native descendants cannot be interrupted by Python unwind.
                # The graph aborts and reaps this worker; keep its seat until then.
                reply = perform_task(task, token, PoolShareBudget(), keep_gathers=True)
                is_affinity = task.affinity is not None
                is_deferred = isinstance(reply.value, Deferred)
                # Pack the reply while the task holds its CPUs, using its team plus idle lane CPUs.
                # Expanding chain steps return large child arrays; parallel copying keeps their
                # shared-memory transfer from holding up the contig.
                team = cpu.authority_threads(_task_peak_threads())
                packed = _pack_reply(
                    reply, copy_threads=team + cpu.idle_lane_cpus(), affinity=task.affinity
                )
                _LIVE_TRANSPORT_SEGMENTS.clear()
                seat.end_task(sample=not is_deferred)
                # Drop transient reply/task objects and unreferenced mappings BEFORE checking
                # worker USS for retirement so large returned arrays do not cause false recycling.
                del reply, task, token, message
                _TASK_ATTACHED.clear()
                _drain_shared_closes()
                _retry_reply_closes()
                retire = policy.eligible(affinity=is_affinity, retained=bool(_RESIDENT or _SHARED_OWNED))
                connection.send(("result", (packed, retire)))
                del packed
                if retire:
                    return
    except BaseException as error:
        # A failed task fails its graph: release this worker's shared values before reporting.
        _LIVE_TRANSPORT_SEGMENTS.clear()
        _release_all_shared()
        trace = traceback.format_exc()
        try:
            connection.send(("error", (error, trace)))
        except BaseException:
            # Unpicklable exceptions must not collapse into silent EOF / BrokenProcessPool.
            try:
                connection.send(("error", (bootstrap._fallback_failure(error, error), trace)))
            except BaseException:
                pass
    finally:
        _LIVE_TRANSPORT_SEGMENTS.clear()
        _OWNER_CHANNEL = None
        try:
            _release_all_shared()
        finally:
            connection.close()


# Task transport, coordinator to graph worker. A task's large immutable arrays travel through shared memory: each
# distinct array is copied once into a segment the coordinator owns, and every task that carries it sends a small
# reference that the worker attaches without copying. Only arrays whose data provably can no longer change are shared
# (_fixed: read-only views of immutable bytes, as every array a worker sends back arrives, or of an owner its producer
# declared immutable at birth, core.immutable), with an exact dtype; other arrays travel by value.
# The transport never changes a caller's array. Tasks receive read-only arguments (_perform freezes them),
# so a shared view preserves their access semantics while avoiding O(tasks x bytes) coordinator pickling.
TRANSPORT_SHARE_BYTES = 8 << 20


def _fixed(array: np.ndarray) -> bool:
    """Whether ``array`` may be shared by identity: its data provably can no longer change (it and every array it
    views are read-only, down to immutable ``bytes`` or an owner declared immutable at birth) and ``dtype.str``, which
    a SharedArrayRef carries, names its dtype exactly (no fields, subarrays or metadata). Read-only flags alone prove
    nothing: a view made before a freeze stays writable, and a read-only memoryview of a bytearray changes with it."""
    base = _readonly_base(array)
    if base is None:
        return False
    return declared_immutable(base) if isinstance(base, np.ndarray) else type(base) is bytes


# Arrays attached from a transport segment in this process: id -> (weak reference, reference, owner, byte address at
# attachment). Sending one
# again passes the same reference on without a copy, in either direction, while its segment is known to live: in the
# coordinator, ``owner`` is the transport that holds the segment (and must still be open); in a worker it is the task
# number during which the array was attached (its coordinator keeps that task's segments until the reply is in).
_ATTACHED: dict[int, tuple[weakref.ref, tuple, Any, int]] = {}
_TASK_NUMBER = 0  # in a graph worker, the number of the task it is running
# In a graph worker, the current task's attachments by reference (weak: a finished task's arrays are not kept).
_TASK_ATTACHED: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
# In a graph worker, transport segment names kept alive by the coordinator for the currently executing kept task
# (PackedCall.names): arrays attached from those segments remain eligible for zero-copy pass-through across levels.
_LIVE_TRANSPORT_SEGMENTS: set[str] = set()


def _attach(reference: SharedArrayRef | MappedArrayRef, transposed: bool, owner: Any) -> np.ndarray:
    """Attach a transport segment read-only, register the array for pass-through and return it."""
    _drain_shared_closes()
    handle, array = _attach_array(reference)
    array.flags.writeable = False
    _track_shared_handle(handle, array)  # unmapped once no array refers to it
    result = array.T if transposed else array
    _register_attached(array, _pid(reference, False), owner)
    if result is not array:
        _register_attached(result, _pid(reference, transposed), owner)
    if isinstance(owner, _ArrayTransport):
        # Every derived view keeps this actual base alive, including Fortran
        # views whose .base skips the originally returned transposed object.
        owner.hold(reference.name, array)
    return result


def _register_attached(array: np.ndarray, reference: tuple, owner: Any) -> None:
    _register_array_ref(_ATTACHED, array, reference, owner)


def _pid(reference: SharedArrayRef | MappedArrayRef, transposed: bool) -> tuple:
    return ("shared-array", reference, transposed)


def _rebound_pid(reference: SharedArrayRef | MappedArrayRef, array: np.ndarray) -> tuple:
    transposed = not array.flags.c_contiguous
    return _pid(_array_reference(reference, array.T if transposed else array), transposed)


def _passed_through(array: np.ndarray, owner: Any) -> tuple | None:
    """The reference ``array`` was attached from, if it may be passed on: attached in this coordinator's transport
    (``owner``, still open) or, in a worker (``owner`` None), during the current task or held alive by the
    currently executing kept continuation."""
    if not _plain_dtype(array.dtype) or not (array.flags.c_contiguous or array.flags.f_contiguous):
        return None
    address = int(array.__array_interface__["data"][0])
    item: Any = array
    while isinstance(item, np.ndarray):
        entry = _ATTACHED.get(id(item))
        if entry is not None and entry[0]() is item:
            reference = entry[1][1]
            live = (
                (entry[2] == _TASK_NUMBER or reference.name in _LIVE_TRANSPORT_SEGMENTS)
                if owner is None
                else entry[2] is owner and not owner.closed
            )
            if live and address == entry[3] and array.nbytes == _ref_nbytes(reference):
                return _rebound_pid(reference, array)
        item = item.base
    return None


@dataclass(frozen=True)
class _PackedTask:
    """A task pickled by the coordinator with its large arrays replaced by shared-memory references."""

    payload: bytes

    def load(self) -> Task:
        global _TASK_NUMBER
        _TASK_NUMBER += 1
        _TASK_ATTACHED.clear()
        _LIVE_TRANSPORT_SEGMENTS.clear()
        return cast(Task, _TransportUnpickler(io.BytesIO(self.payload), _TASK_NUMBER).load())


@dataclass(frozen=True)
class _PackedReply:
    """A worker's reply pickled with its large arrays as shared-memory references (_ReplyPickler)."""

    payload: bytes

    def load(self, transport: _ArrayTransport, *, adopted: set[str] | None = None) -> WorkerReply:
        return cast(WorkerReply, _TransportUnpickler(io.BytesIO(self.payload), transport, adopted=adopted).load())


class _TransportPickler(ForkingPickler):
    def __init__(self, file: Any, transport: _ArrayTransport):
        super().__init__(file, pickle.HIGHEST_PROTOCOL)
        self.transport = transport
        self.names: set[str] = set()
        # The arrays (and mutable-snapshot hold sentinels) referenced, alive until pack() has recorded their flight:
        # a reducer may build temporary arrays or evict an earlier snapshot before then.
        self.kept: list[Any] = []
        self._maps = _ProcMaps()

    def reducer_override(self, obj: Any) -> Any:
        # reducer_override, unlike persistent_id, is not called for atoms, strings or builtin containers: pickling
        # an object-heavy task costs about a third less (persistent_id ran Python code for every int and float).
        if isinstance(obj, np.ndarray) and obj.nbytes >= TRANSPORT_SHARE_BYTES:
            reference = _passed_through(obj, self.transport)
            if reference is None:
                is_mapped = _read_only_mapping(obj)
                if is_mapped or _fixed(obj):
                    reference = self.transport.reference(obj, maps=self._maps if is_mapped else None)
                else:
                    reference = self.transport.reference_mutable(obj, kept=self.kept)
            if reference is not None:
                self.names.add(reference[1].name)
                self.kept.append(obj)
                return _shared_array, reference
            self.transport.by_value(obj)
        return NotImplemented


class _ByValue(Exception):
    """A packed child would carry a large array by value (_packed_child then leaves the child unpacked)."""


class _ReplyPickler(ForkingPickler):
    """A graph worker's reply: arrays attached during this task pass their references back; any other large,
    contiguous, read-only array of a plain dtype is copied once into a new segment, which the coordinator adopts.
    The copy is taken while the reply is pickled, exactly as pickling by value would take it, and it arrives
    read-only as a read-only array sent by value would (results and arguments are read-only throughout, _readonly),
    so unlike the coordinator's identity cache (_fixed) it needs no proof that the array cannot change later. Each new
    segment's name is announced to the coordinator before the segment exists, so an abort unlinks it whatever
    happens. Every other array travels by value; in a packed child (``child``) a large one raises _ByValue instead,
    since each child is pickled on its own and would carry its own copy."""

    def __init__(
        self,
        file: Any,
        made: dict[tuple, tuple] | None = None,
        kept: list[np.ndarray] | None = None,
        *,
        child: bool = False,
        shared: frozenset[int] = frozenset(),
        copy_threads: int = 1,
    ):
        super().__init__(file, pickle.HIGHEST_PROTOCOL)
        self.copy_threads = copy_threads  # threads that copy a large array into its reply segment
        # Shared by every pickler of one reply, so an array its children all carry is copied into one segment.
        self.made: dict[tuple, tuple] = {} if made is None else made
        self.kept: list[np.ndarray] = [] if kept is None else kept  # the arrays keyed in ``made`` stay alive
        self.references: list[tuple] = []
        self.child = child
        self.shared = shared  # ids of smaller arrays that several packed calls of this reply carry (_shared_arrays)
        self.refs: dict[TaskKey, int] = {}  # a packed call's result references, by first appearance

    def reducer_override(self, obj: Any) -> Any:
        if self.child and type(obj) is ResultRef:
            self.refs.setdefault(obj.task, len(self.refs))
            return NotImplemented
        if isinstance(obj, np.ndarray) and (obj.nbytes >= TRANSPORT_SHARE_BYTES or id(obj) in self.shared):
            reference = _passed_through(obj, None)
            if (
                reference is None
                and not obj.flags.writeable
                and _plain_dtype(obj.dtype)
                and (obj.flags.c_contiguous or obj.flags.f_contiguous)
            ):
                span = (int(obj.__array_interface__["data"][0]), obj.nbytes)
                reference = self.made.get(span)
                if reference is None:
                    reference = self.made[span] = _reply_segment(obj, self.copy_threads)
                    # Retain the source for this whole reply, including all packed
                    # children: its address cannot be reused for unrelated bytes.
                    self.kept.append(obj)
                reference = _rebound_pid(reference[1], obj)
            if reference is None:
                if self.child:
                    raise _ByValue
                return NotImplemented
            self.references.append(reference)
            return _shared_array, reference
        return NotImplemented


# Reply segments whose mapping could not be closed yet (a view of it was still alive), closed at a later reply.
_REPLY_UNCLOSED: list[SharedMemory] = []


def _close_reply_handle(handle: SharedMemory) -> bool:
    try:
        handle.close()
        return True
    except BufferError:
        return False


def _close_or_defer_handle(handle: SharedMemory) -> None:
    if not _close_reply_handle(handle):
        gc.collect()
        if not _close_reply_handle(handle):
            _REPLY_UNCLOSED.append(handle)


def _retry_reply_closes() -> None:
    """Close unreferenced reply mappings before a new reply, after each send and at idle boundaries,
    so a worker needs no further large reply to release its mappings."""
    _REPLY_UNCLOSED[:] = [handle for handle in _REPLY_UNCLOSED if not _close_reply_handle(handle)]


def _reply_segment(array: np.ndarray, copy_threads: int = 1) -> tuple:
    """Copy ``array`` into a new segment for the coordinator to adopt, with ``copy_threads`` threads when it is large;
    If live views prevent closing the mapping, collect them and retry; retain any still-open mapping
    for a later retry. The coordinator adopts the segment by name independently of this handle's lifetime."""
    from .memory import segment_name

    _retry_reply_closes()
    transposed = not array.flags.c_contiguous
    for _ in range(64):
        name = segment_name()
        _announce_shared("shared+", (name,))
        try:
            handle = new_segment(array.nbytes, name=name, track=False)
        except FileExistsError:
            _announce_shared("shared-", (name,))
            continue
        try:
            return _pid(_fill_shared(array.T if transposed else array, handle, copy_threads, capped=False), transposed)
        finally:
            _close_or_defer_handle(handle)
    raise FileExistsError("no free shared-memory segment name")


def _packed_call_of(task: Task) -> PackedCall | None:
    if task.function is _call_packed and task.args and isinstance(task.args[0], PackedCall):
        return task.args[0]
    return None


def _discard_segments(names: tuple[str, ...]) -> None:
    for name in names:
        _unlink_name(name)
    if names:
        _announce_shared("shared-", names)


def _pack_reply(reply: WorkerReply, *, copy_threads: int = 1, affinity: str | None = None) -> _PackedReply:
    made: dict[tuple, tuple] = {}
    kept: list[np.ndarray] = []
    used: set[str] = set()
    shared: frozenset[int] = frozenset()
    try:
        if isinstance(reply.value, Expansion):
            expansion = reply.value
            shared = _shared_arrays((*expansion.subtasks, expansion.gather))
            children = tuple(_packed_child(task, made, kept, shared, copy_threads) for task in expansion.subtasks)
            gather = _packed_child(expansion.gather, made, kept, shared, copy_threads)
            for task in (*children, gather):
                packed_call = _packed_call_of(task)
                if packed_call is not None:
                    used.update(packed_call.names)
            used_made = {span: ref for span, ref in made.items() if ref[1].name in used} if (made and used) else {}
            if used_made:
                children = tuple(_attach_made_for_kept(task, used_made, affinity) for task in children)
                gather = _attach_made_for_kept(gather, used_made, affinity)
            reply = replace(reply, value=replace(expansion, subtasks=children, gather=gather))
        buffer = io.BytesIO()
        pickler = _ReplyPickler(buffer, made, kept, shared=shared, copy_threads=copy_threads)
        pickler.dump(reply)
        used.update(reference[1].name for reference in pickler.references)
    except BaseException:
        _discard_segments(tuple(reference[1].name for reference in made.values()))
        raise
    _discard_segments(tuple(reference[1].name for reference in made.values() if reference[1].name not in used))
    return _PackedReply(buffer.getvalue())


_KEPT_NUMBERS = count()
_PRIMITIVE_TYPES = (str, bytes, int, float, complex, bool, type(None), np.generic)


def _extend_transport_children(item: Any, pending: list[Any]) -> None:
    if isinstance(item, functools.partial):
        pending.append(item.args)
        if item.keywords:
            pending.append(item.keywords)
        return
    field_names = _field_names(item)
    if field_names is not None:
        pending.extend(getattr(item, name) for name in field_names)
    elif isinstance(item, (list, tuple, set, frozenset)):
        pending.extend(item)
    elif isinstance(item, Mapping):
        pending.extend(item.values())


def _walk_transport_items(roots: tuple[Any, ...]):
    """Yield every non-object ndarray and PackedCall reachable from ``roots`` once per identity."""
    seen: set[int] = set()
    pending: list[Any] = list(roots)
    while pending:
        item = pending.pop()
        if isinstance(item, _PRIMITIVE_TYPES):
            continue
        item_id = id(item)
        if item_id in seen:
            continue
        seen.add(item_id)
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                pending.extend(item.flat)
            else:
                yield item
            continue
        if isinstance(item, PackedCall):
            yield item
            continue
        _extend_transport_children(item, pending)


def _kept_refs_and_names(root: Any) -> tuple[tuple[TaskKey, ...], tuple[str, ...]]:
    """Collect ResultRef keys (first-appearance order) and live transport segment names reachable from
    a kept continuation's arguments so the coordinator keeps those segments alive across hand-offs."""
    from .graph import _references

    refs = tuple(dict.fromkeys(_references(root)))
    names: set[str] = set()
    for item in _walk_transport_items((root,)):
        if isinstance(item, PackedCall):
            names.update(item.names)
        else:
            reference = _passed_through(item, None)
            if reference is not None:
                names.add(reference[1].name)
    return refs, tuple(sorted(names))


def _attach_made_for_kept(task: Task, made: dict[tuple, tuple], affinity: str | None) -> Task:
    """Bind immutable arrays in a kept continuation to reply segments just created for sibling subtasks,
    so later levels expanded by that continuation pass the existing /dev/shm segments through without re-copying."""
    packed = _packed_call_of(task)
    if packed is None or packed.kept is None:
        return task
    owner_affinity = task.affinity if task.affinity is not None else affinity
    if owner_affinity is None:
        return task
    entry = _RESIDENT.get((owner_affinity, packed.kept))
    if entry is None:
        return task
    _, args, kwargs = entry
    extra: set[str] = set()
    for item in _walk_transport_items((args, kwargs)):
        if isinstance(item, np.ndarray) and _fixed(item) and (item.flags.c_contiguous or item.flags.f_contiguous):
            span = (int(item.__array_interface__["data"][0]), item.nbytes)
            reference = made.get(span)
            if reference is not None:
                _register_attached(item, _rebound_pid(reference[1], item), _TASK_NUMBER)
                extra.add(reference[1].name)
    if not extra:
        return task
    names = tuple(sorted(set(packed.names) | extra))
    return replace(task, args=(replace(packed, names=names),))


def _kept_task(task: Task, affinity: str) -> Task:
    """An affinity task's same-affinity expansion subtask or gather, kept in this worker (``_RESIDENT``)
    rather than pickled.

    A same-affinity subtask or gather runs on this pinned worker; its arguments are the chain's
    continuation state (selected panels, prepared panels, evidence views, assembly session), tens to
    hundreds of megabytes that the coordinator never reads. Kept here, the coordinator carries only
    the result references (``refs``) and live transport segment names (``names``) so ``_passed_through``
    stays intact across levels, and the worker cannot retire while it holds one."""
    if task.function is _call_packed or not bootstrap._is_importable(task.function):
        return task
    kwargs = dict(task.kwargs)
    refs, names = _kept_refs_and_names((task.args, kwargs))
    name = f"continuation/{next(_KEPT_NUMBERS)}"
    _resident_put((affinity, name), (task.function, task.args, kwargs))
    return replace(task, function=_call_packed, args=(PackedCall(b"", names, refs, kept=name),), kwargs={})


SHARED_CHILD_ARRAY_BYTES = 64 << 10  # smaller arrays several packed calls carry are copied into each


def _shared_arrays(tasks: tuple[Task, ...]) -> frozenset[int]:
    """Ids of the arrays of at least SHARED_CHILD_ARRAY_BYTES that two or more of ``tasks`` carry (through tuples,
    lists, mappings, sets, partials, dataclasses and object arrays): each packed call is pickled on its own, so such
    an array would otherwise be copied into every call that carries it (16 calls sharing 1 MiB made a 16 MiB reply)."""
    if len(tasks) < 2:
        return frozenset()
    owner: dict[int, int] = {}  # id -> first task index, or -2 once reached by >= 2 distinct tasks
    shared: set[int] = set()
    for number, task in enumerate(tasks):
        pending: list[Any] = [task.args, task.kwargs]
        while pending:
            item = pending.pop()
            if isinstance(item, _PRIMITIVE_TYPES) or isinstance(item, PackedCall):
                continue
            item_id = id(item)
            prev = owner.get(item_id)
            if prev == -2 or prev == number:
                continue
            if prev is None:
                owner[item_id] = number
                is_second = False
            else:
                owner[item_id] = -2
                is_second = True
            if isinstance(item, np.ndarray):
                if item.dtype.hasobject:
                    pending.extend(item.flat)
                elif is_second and item.nbytes >= SHARED_CHILD_ARRAY_BYTES:
                    shared.add(item_id)
                continue
            _extend_transport_children(item, pending)
    return frozenset(shared)


def _packed_child(
    task: Task,
    made: dict[tuple, tuple],
    kept: list[np.ndarray],
    shared: frozenset[int] = frozenset(),
    copy_threads: int = 1,
) -> Task:
    """An expansion child or gather with its call pickled here once (_call_packed unpacks it in the worker that runs
    it and resolves its result references there, with the coordinator's own resolver). A task that would carry a
    large array by value stays as it is (the main reply carries such an array once for every child)."""
    if task.function is _call_packed:
        return task
    buffer = io.BytesIO()
    pickler = _ReplyPickler(buffer, made, kept, child=True, shared=shared, copy_threads=copy_threads)
    try:
        pickler.dump((task.function, task.args, dict(task.kwargs)))
    except _ByValue:
        return task
    names = tuple(sorted({reference[1].name for reference in pickler.references}))
    packed = PackedCall(buffer.getvalue(), names, tuple(pickler.refs))  # dict order: by index
    return replace(task, function=_call_packed, args=(packed,), kwargs={})


def _call_packed(packed: PackedCall, values: tuple = (), /, **extra: Any) -> Any:
    """Run a child's call packed by its expanding worker: ``values`` are the results its references name (in
    ``packed.refs`` order, sent by the coordinator), substituted with the coordinator's own resolver
    (graph.resolve_results: same traversal, rebuilt containers and dataclasses, literal mapping keys), and
    ``extra`` the engine's per-run arguments (its thread team)."""
    from .graph import resolve_results

    kept_key = None
    if packed.kept is None:
        function, args, kwargs = _TransportUnpickler(io.BytesIO(packed.payload), _TASK_NUMBER).load()
    else:
        try:
            if _ACTIVE_AFFINITY is None:
                raise KeyError(packed.kept)
            kept_key = (_ACTIVE_AFFINITY, packed.kept)
            function, args, kwargs = _RESIDENT[kept_key]
        except KeyError as error:
            raise InvariantError(f"kept continuation {packed.kept} is not on this worker") from error
        if packed.names:
            _LIVE_TRANSPORT_SEGMENTS.update(packed.names)
    # Always, as the coordinator resolved every task (references or not): it rebuilds tuples, lists and mappings.
    results = dict(zip(packed.refs, values, strict=True))
    args, kwargs = resolve_results(args, results), resolve_results(kwargs, results)
    args, kwargs = _readonly((args, dict(kwargs, **extra)))
    from ..store.protocol import ClaimBusy
    from .cooperation import Deferred

    try:
        value = function(*args, **kwargs)
    except ClaimBusy:
        raise  # Retry the same kept continuation with the same original references.
    else:
        if kept_key is not None and not isinstance(value, Deferred):
            _resident_remove(kept_key)
        return value


def _shared_array(kind: str, reference: SharedArrayRef | MappedArrayRef, transposed: bool) -> np.ndarray:
    """A transport reference in a pickle: only _TransportUnpickler loads one (its find_class binds this name to the
    payload's own loader); any other unpickler reaching it is outside the transport."""
    raise pickle.UnpicklingError("a task-transport array reference can only be loaded by the task transport")


class _TransportUnpickler(pickle.Unpickler):
    """Attaches each shared-memory reference once per payload (a repeated array stays one object) and registers it
    for pass-through; in the coordinator (``owner`` a transport) the attached array also holds its segment."""

    def __init__(self, file: Any, owner: Any, *, adopted: set[str] | None = None):
        super().__init__(file)
        self.owner = owner
        self.adopted = adopted
        # In a worker, every payload of the current task shares one memo (its message and its packed call: an
        # array both carried and referenced stays one object, as when the coordinator pickled the whole task).
        self.attached: Any = _TASK_ATTACHED if type(owner) is int and owner == _TASK_NUMBER else {}

    def load(self) -> Any:
        """Load one complete payload and release its temporary object graph now.

        The pickle memo contains our bound shared-array loader, which points back
        to this unpickler. Without clearing it, that cycle also keeps every decoded
        array alive until cyclic GC, despite the transport's weak lifetime holds.
        """
        try:
            return super().load()
        finally:
            self.memo.clear()

    def find_class(self, module: str, name: str) -> Any:
        if module == __name__ and name == "_shared_array":
            return self._shared_array
        return super().find_class(module, name)

    def _shared_array(self, kind: str, reference: SharedArrayRef | MappedArrayRef, transposed: bool) -> np.ndarray:
        if kind != "shared-array":
            raise pickle.UnpicklingError(f"unknown task transport reference {kind!r}")
        if self.adopted is not None:
            self.adopted.add(reference.name)
        key = (reference, transposed)
        if key in self.attached:
            return self.attached[key]
        result = _attach(reference, transposed, self.owner)
        self.attached[key] = result
        return result


class _Segment:
    """One transport segment in the coordinator: its handle (None when adopted from a worker), the arrays here that
    refer to it (sources or attached views) and the tasks in flight that carry it."""

    __slots__ = ("file_key", "flight", "handle", "holders")

    def __init__(self, handle: SharedMemory | _FilePin | None, *, file_key: tuple[int, int] | None = None):
        self.handle = handle
        self.file_key = file_key
        self.holders: dict[int, weakref.ref] = {}  # by the reference's id (arrays are not hashable)
        self.flight = 0


class _HoldSentinel:
    """Shared weakrefable hold token collapsing M_sub x S_seg expansion holds into O(M_sub + S_seg)."""

    __slots__ = ("__weakref__",)


_LIBC_MEMCMP = None
_MUTABLE_SNAPSHOT_LIMIT = 512 << 20


def _buffers_equal(contiguous: np.ndarray, buf: Any, nbytes: int) -> bool:
    """Exact byte equality between a C-contiguous ndarray and a SharedMemory buffer via C memcmp (F233)."""
    global _LIBC_MEMCMP
    if _LIBC_MEMCMP is None:
        try:
            import ctypes

            fn = ctypes.CDLL(None).memcmp
            fn.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
            fn.restype = ctypes.c_int
            _LIBC_MEMCMP = fn
        except Exception:
            _LIBC_MEMCMP = False
    if _LIBC_MEMCMP:
        import ctypes

        src_ptr = int(contiguous.__array_interface__["data"][0])
        dst_ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        return _LIBC_MEMCMP(src_ptr, dst_ptr, nbytes) == 0
    with memoryview(contiguous).cast("B") as cur_view, memoryview(buf)[:nbytes] as seg_view:
        return cur_view == seg_view


class _ArrayTransport:
    """The coordinator's shared copies of large immutable task arrays (TRANSPORT_SHARE_BYTES, _fixed).

    A segment is either created here (compatible contiguous source views reuse
    that backing) or adopted from a worker's reply. It lives while an array here refers to it (a
    source, or an array attached from it) or a task in flight carries it, and is unlinked when neither remains, so
    each round's inputs leave memory with the round. A segment created here is registered before it is filled, so
    close() unlinks it whatever interrupts the copy.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.closed = False
        self.sources: dict[tuple, tuple[dict[int, weakref.ref], tuple]] = {}
        self.segments: dict[str, _Segment] = {}
        self.file_pins: dict[tuple[int, int], str] = {}  # (dev, ino) -> active _FilePin segment name
        self.filling: dict[str, SharedMemory | None] = {}  # by name, from before its creation until its entry
        self.in_flight: dict[int, set[str]] = {}
        self.copied: dict[tuple, list[int]] = {}  # large arrays sent by value: (shape, dtype) -> [tasks, bytes]
        self._group_holders: dict[int, weakref.ref] = {}
        # Bounded content-verified snapshots of large writable contiguous plain-dtype arrays (F233).
        # key -> (source_weakref, handle, seg_name, pid, sentinel, nbytes); byte-verified via C memcmp on reuse.
        self._mutable_snapshots: dict[tuple, tuple[weakref.ref, SharedMemory, str, tuple, _HoldSentinel, int]] = {}
        self._mutable_snapshot_bytes = 0

    def pack(self, index: int, task: Task) -> _PackedTask:
        buffer = io.BytesIO()
        pickler = _TransportPickler(buffer, self)
        pickler.dump(task)
        with self.lock:
            for arg in task.args:
                if isinstance(arg, PackedCall):
                    for name in arg.names:
                        if name in self.segments:
                            pickler.names.add(name)
            for name in pickler.names:
                self.segments[name].flight += 1
            self.in_flight[index] = pickler.names
        return _PackedTask(buffer.getvalue())

    def receive(self, reply: Any, *, adopted: set[str] | None = None) -> Any:
        """A worker's reply, its shared-memory references attached and held here; an expansion's packed children
        hold the segments their calls refer to until the children finish (their arguments are then dropped)."""
        if not isinstance(reply, _PackedReply):
            return reply
        reply = reply.load(self, adopted=adopted)
        if isinstance(reply.value, Expansion):
            groups: dict[tuple[str, ...], list[PackedCall]] = {}
            for child in (*reply.value.subtasks, reply.value.gather):
                for packed in child.args:
                    if isinstance(packed, PackedCall) and packed.names:
                        groups.setdefault(packed.names, []).append(packed)
            with self.lock:
                for names_tuple, packed_list in groups.items():
                    if adopted is not None:
                        adopted.update(names_tuple)
                    if len(names_tuple) > 1 and len(packed_list) > 1:
                        sentinel = _HoldSentinel()
                        for name in names_tuple:
                            self.hold(name, sentinel)
                        box: list[_HoldSentinel | None] = [sentinel]
                        remaining = [len(packed_list)]
                        holders = self._group_holders
                        lock = self.lock

                        def _drop_member(
                            ref: weakref.ref,
                            rem: list[int] = remaining,
                            holder_box: list[_HoldSentinel | None] = box,
                            registry: dict[int, weakref.ref] = holders,
                            guard: threading.RLock = lock,
                        ) -> None:
                            release_sentinel = None
                            with guard:
                                registry.pop(id(ref), None)
                                rem[0] -= 1
                                if rem[0] == 0:
                                    release_sentinel = holder_box[0]
                                    holder_box[0] = None
                            del release_sentinel

                        for packed in packed_list:
                            ref = weakref.ref(packed, _drop_member)
                            holders[id(ref)] = ref
                        del sentinel
                    else:
                        for packed in packed_list:
                            for name in names_tuple:
                                self.hold(name, packed)
        return reply

    def done(self, index: int) -> None:
        with self.lock:
            for name in self.in_flight.pop(index, ()):
                segment = self.segments.get(name)
                if segment is not None:
                    segment.flight -= 1
                    self._release_if_unused(name)

    def by_value(self, array: np.ndarray) -> None:
        """Count a large array that travels by value (writable, viewing writable data, strided or with an inexact
        dtype): close() logs them, so producers that should publish immutable arrays can be found."""
        with self.lock:
            entry = self.copied.setdefault((array.shape, array.dtype.str), [0, 0])
            entry[0] += 1
            entry[1] += array.nbytes

    def hold(self, name: str, array: Any) -> None:
        """``array`` (here: an attached array, or a packed call that refers to the segment) refers to segment
        ``name``: adopt it if a worker created it, and keep it while ``array`` lives."""
        with self.lock:
            segment = self.segments.get(name)
            if segment is None:
                segment = self.segments[name] = _Segment(None)
            holder = weakref.ref(array, functools.partial(self._released, name))
            segment.holders[id(holder)] = holder

    def reference(
        self, array: np.ndarray, *, maps: _ProcMaps | list[tuple[int, int, str, int, int, int, str]] | None = None
    ) -> tuple | None:
        if not (array.flags.c_contiguous or array.flags.f_contiguous):
            return None
        key = (int(array.__array_interface__["data"][0]), array.nbytes)
        with self.lock:
            entry = self.sources.get(key)
            transposed = not array.flags.c_contiguous
            contiguous = array.T if transposed else array
            if entry is not None:
                if entry[1][1].name in self.segments:
                    reference = _array_reference(entry[1][1], contiguous)
                    self._source_hold(key, entry[0], array, reference.name)
                    return _pid(reference, transposed)
                self.sources.pop(key, None)
            source = _mapped_source(array, maps=maps)
            if source is None and not _fixed(array):
                return None
            file_key: tuple[int, int] | None = None
            if source is not None:
                file_key = (source[0], source[1])
                existing_name = self.file_pins.get(file_key)
                if existing_name is not None and existing_name in self.segments:
                    reference = MappedArrayRef(existing_name, source[2], tuple(contiguous.shape), array.dtype.str)
                    return self._bind_source(key, array, reference, existing_name, transposed)
            handle = self._new_segment(array.nbytes) if source is None else _pin_file(source)
            if handle is None:
                return None  # the ordinary by-value route still supports non-reopenable mappings
            try:
                if source is None:
                    reference = _fill_shared(contiguous, cast(SharedMemory, handle), 1)
                else:
                    reference = MappedArrayRef(handle.name, source[2], tuple(contiguous.shape), array.dtype.str)
                self.segments[handle.name] = _Segment(handle, file_key=file_key)
                if file_key is not None:
                    self.file_pins[file_key] = handle.name
                pid = self._bind_source(key, array, reference, handle.name, transposed)
            except BaseException:
                self.sources.pop(key, None)
                self.segments.pop(handle.name, None)
                if file_key is not None and self.file_pins.get(file_key) == handle.name:
                    del self.file_pins[file_key]
                _unlink_segment(handle.name, handle)
                raise
            finally:
                self.filling.pop(handle.name, None)
            return pid

    def _drop_mutable_key(self, key: tuple, expected_name: str | None = None) -> None:
        release_sentinel = None
        with self.lock:
            entry = self._mutable_snapshots.get(key)
            if entry is None or (expected_name is not None and entry[2] != expected_name):
                return
            self._mutable_snapshots.pop(key, None)
            self._mutable_snapshot_bytes = max(0, self._mutable_snapshot_bytes - entry[5])
            release_sentinel = entry[4]
        del release_sentinel

    def reference_mutable(self, array: np.ndarray, *, kept: list[Any] | None = None) -> tuple | None:
        """Share a content-verified read-only snapshot of a large writable contiguous plain-dtype array (F233).

        Each snapshot copies the array's current bytes into /dev/shm once and is reused for subsequent
        tasks only after exact C-level byte comparison against the cached segment succeeds; any mutation
        in the coordinator creates a fresh segment without disturbing in-flight tasks.
        """
        if (
            self.closed
            or not _plain_dtype(array.dtype)
            or not (array.flags.c_contiguous or array.flags.f_contiguous)
            or array.nbytes > _MUTABLE_SNAPSHOT_LIMIT
        ):
            return None
        transposed = not array.flags.c_contiguous
        contiguous = array.T if transposed else array
        key = (int(array.__array_interface__["data"][0]), array.nbytes, tuple(contiguous.shape), array.dtype.str)
        drop_old = None
        with self.lock:
            if self.closed:
                return None
            entry = self._mutable_snapshots.get(key)
            if entry is not None:
                src_ref, handle, seg_name, pid, sentinel, nbytes = entry
                if src_ref() is not None and seg_name in self.segments and handle.buf is not None:
                    matches = _buffers_equal(contiguous, handle.buf, nbytes)
                    if matches:
                        # Refresh LRU order by re-inserting at dict tail.
                        self._mutable_snapshots.pop(key, None)
                        self._mutable_snapshots[key] = entry
                        if kept is not None:
                            kept.append(sentinel)
                        return _pid(pid[1], transposed)
                self._mutable_snapshots.pop(key, None)
                self._mutable_snapshot_bytes = max(0, self._mutable_snapshot_bytes - nbytes)
                drop_old = sentinel
        del drop_old
        try:
            with self.lock:
                if self.closed:
                    return None
                handle = self._new_segment(array.nbytes)
        except OSError:
            return None
        try:
            reference = _fill_shared(contiguous, handle, 1)
            pid = _pid(reference, transposed)
            sentinel = _HoldSentinel()
            evicted: list[_HoldSentinel] = []
            with self.lock:
                if self.closed:
                    _unlink_segment(handle.name, handle)
                    return None
                prev_entry = self._mutable_snapshots.pop(key, None)
                if prev_entry is not None:
                    self._mutable_snapshot_bytes = max(0, self._mutable_snapshot_bytes - prev_entry[5])
                    evicted.append(prev_entry[4])
                self.segments[handle.name] = _Segment(handle)
                self.hold(handle.name, sentinel)
                if kept is not None:
                    kept.append(sentinel)
                while self._mutable_snapshots and self._mutable_snapshot_bytes + array.nbytes > _MUTABLE_SNAPSHOT_LIMIT:
                    old_key, old_entry = next(iter(self._mutable_snapshots.items()))
                    self._mutable_snapshots.pop(old_key, None)
                    self._mutable_snapshot_bytes = max(0, self._mutable_snapshot_bytes - old_entry[5])
                    evicted.append(old_entry[4])
                src_ref = weakref.ref(array, functools.partial(self._drop_mutable_key, key, handle.name))
                self._mutable_snapshots[key] = (src_ref, handle, handle.name, pid, sentinel, array.nbytes)
                self._mutable_snapshot_bytes += array.nbytes
            del evicted
            return pid
        except BaseException:
            with self.lock:
                self.segments.pop(handle.name, None)
            _unlink_segment(handle.name, handle)
            raise
        finally:
            with self.lock:
                self.filling.pop(handle.name, None)

    def _bind_source(
        self, key: tuple, array: np.ndarray, reference: SharedArrayRef | MappedArrayRef, name: str, transposed: bool
    ) -> tuple:
        pid = _pid(reference, transposed)
        sources: dict[int, weakref.ref] = {}
        self.sources[key] = (sources, pid)
        self._source_hold(key, sources, array, name)
        return pid

    def _source_hold(self, key: tuple, sources: dict, array: np.ndarray, name: str) -> None:
        if id(array) in sources:
            return
        # Register the segment holder first so LIFO weakref teardown fires _source_dropped
        # and clears self.sources[key] before _released unlinks the segment.
        self.hold(name, array)
        sources[id(array)] = weakref.ref(array, functools.partial(self._source_dropped, key, id(array)))

    def _new_segment(self, size: int) -> SharedMemory:
        """A new segment, its name recorded before it exists: whatever interrupts its creation, close() unlinks it."""
        from .memory import segment_name

        for _ in range(64):
            name = segment_name()
            self.filling[name] = None
            try:
                handle = new_segment(size, name=name)
            except FileExistsError:
                del self.filling[name]
                continue
            self.filling[name] = handle
            return handle
        raise FileExistsError("no free shared-memory segment name")

    def _source_dropped(self, key: tuple, identity: int, _: Any) -> None:
        with self.lock:
            entry = self.sources.get(key)
            if entry is not None:
                entry[0].pop(identity, None)
                if not entry[0]:
                    del self.sources[key]

    def _released(self, name: str, holder: weakref.ref) -> None:
        with self.lock:
            segment = self.segments.get(name)
            if segment is not None:
                segment.holders.pop(id(holder), None)
                self._release_if_unused(name)

    def _release_if_unused(self, name: str) -> None:
        segment = self.segments[name]
        if segment.holders or segment.flight > 0:
            return
        del self.segments[name]
        if segment.file_key is not None and self.file_pins.get(segment.file_key) == name:
            del self.file_pins[segment.file_key]
        _unlink_segment(name, segment.handle)

    def close(self) -> None:
        with self.lock:
            self.closed = True
            segments = list(self.segments.items())
            handles = [handle for handle in self.filling.values() if handle is not None]
            unopened = [name for name, handle in self.filling.items() if handle is None]
            copied = sorted(self.copied.items(), key=lambda item: -item[1][1])
            self.sources.clear()
            self.segments.clear()
            self.file_pins.clear()
            self.filling.clear()
            self.in_flight.clear()
            self.copied.clear()
            self._group_holders.clear()
            self._mutable_snapshots.clear()
            self._mutable_snapshot_bytes = 0
        for name, segment in segments:
            _unlink_segment(name, segment.handle)
        close_shared_memory(handles, unlink=True)
        for name in unopened:  # interrupted between its name and its handle: unlink it if it was created
            _unlink_segment(name, None)
        if copied:
            gib = 1 << 30
            largest = "; ".join(f"{shape} {dtype} x{tasks}" for (shape, dtype), (tasks, _) in copied[:3])
            _LOG.info(
                f"[transport] {sum(tasks for _, (tasks, _) in copied)} large task arrays "
                f"({sum(size for _, (_, size) in copied) / gib:.2f} GiB) travelled by value: {largest}"
            )


def _unlink_segment(name: str, handle: SharedMemory | _FilePin | None) -> None:
    """Close and unlink a transport segment by handle, or by name when it was adopted (best effort)."""
    if handle is None:
        _unlink_name(name)
        return
    if isinstance(handle, _FilePin):
        handle.close()
    else:
        close_shared_memory([handle], unlink=True)


def _unlink_name(name: str) -> None:
    """Unlink a shared-memory name without mapping it (best effort): a segment interrupted between its creation and
    its sizing is empty, and mapping it fails."""
    try:
        import _posixshmem
    except ImportError:  # no POSIX shared memory: only a mapped handle unlinks
        try:
            close_shared_memory([SharedMemory(name=name, create=False, track=False)], unlink=True)
        except (OSError, ValueError):
            pass
        return
    try:
        _posixshmem.shm_unlink(name if name.startswith("/") else "/" + name)
    except OSError:
        pass


@dataclass
class _WorkerHandle:
    process: Any
    connection: Any
    started: int | None
    busy: TaskKey | None = None
    ready: bool = False
    announced: bool = False
    idle_trimmed: bool = False
    idle_released: bool = False

    @property
    def idle(self) -> bool:
        return self.ready and self.busy is None


class WorkerGroup:
    """A bounded graph's transport; scheduler owns all admission and dependencies.

    Every wait observes process liveness, including clean exits. Only an explicit
    completed-result retirement announcement permits replacement. Retained state
    pins affinity to a worker and is never transferred or recycled.
    """

    def __init__(
        self,
        cores: int,
        processes: int,
        *,
        lanes: int = 1,
        chains=(),
        recycle_bytes: int | None = None,
        static_affinities=(),
    ):
        self.context = mp.get_context("forkserver")
        from .lanes import LaneAuthority

        self.authority = LaneAuthority(self.context, cores, lanes, processes, chains)
        from ..store.container import _active_prefix_dir, share_verified_prefixes

        self.settings = bootstrap.worker_settings()
        self.threshold = recycle_threshold(processes, recycle_bytes)
        self._prefixes = tempfile.TemporaryDirectory(prefix="hr-verified-")
        self._previous_prefix_dir = _active_prefix_dir()
        share_verified_prefixes(self._prefixes.name)
        self.handles: list[_WorkerHandle] = []
        # Replaced workers whose announced exit is still in progress, with the monotonic deadline for it.
        self.retiring: list[tuple[_WorkerHandle, float]] = []
        self.failed_task: TaskKey | None = None  # attributed only while receive processes this worker
        # Each worker's announced shared-value segments, unlinked by close() whatever became of the worker.
        self.shared: dict[int, set[str]] = {}
        self.released: list[tuple[int, tuple[str, ...]]] = []
        self.transport = _ArrayTransport()
        # Coordinator traffic by (direction, stage): [messages, payload bytes, pickling or unpickling seconds, pipe
        # receive seconds], logged when the group closes (where the coordinator's time goes).
        self.traffic: dict[tuple[str, str], list[float]] = {}
        self.affinities: dict[str, int] = {}
        if static_affinities:
            from .lanes import partition_chains

            partitions = partition_chains([weight for _, weight in static_affinities], min(lanes, processes))
            self.affinities.update(
                (static_affinities[task][0], worker) for worker, tasks in enumerate(partitions) for task in tasks
            )
        self.closed = False
        try:
            for index in range(processes):
                self._spawn(index)
        except BaseException:
            self.close(abort=True)
            raise

    def _spawn(self, index: int) -> None:
        from .memory import process_start_ticks

        parent, child = self.context.Pipe()
        process = self.context.Process(
            target=_graph_worker, args=(child, self.settings, self.authority.groups, self.threshold, self._prefixes.name)
        )
        process.daemon = False
        try:
            with main_module_guard():
                process.start()
        except BaseException:
            parent.close()
            child.close()
            raise
        child.close()
        assert process.pid is not None
        handle = _WorkerHandle(process, parent, process_start_ticks(process.pid))
        if index == len(self.handles):
            self.handles.append(handle)
        else:
            self.handles[index] = handle

    def free_worker(self, affinity: str | None, reserved: Container[int] = (), own: Container[int] = ()) -> int | None:
        """An idle worker for a task of ``affinity``: its pinned worker, else the first idle one outside
        ``reserved`` (the workers a pinned chain or a pending gather will need), then one reserved for the task's own
        chain or gather (``own``: what waits there waits for this task anyway), and another chain's only when no
        other is idle. Giving the chain's worker other work can delay its next step. A
        new affinity is pinned to it only when a task is sent (pin), not when admission may still refuse the task."""
        if affinity in self.affinities:
            index = self.affinities[affinity]
            return index if self.handles[index].idle else None
        mine = other = None
        for index, handle in enumerate(self.handles):
            if handle.idle:
                if index not in reserved:
                    return index
                if index in own:
                    mine = index if mine is None else mine
                elif other is None:
                    other = index
        return mine if mine is not None else other

    def pin(self, affinity: str | None, index: int) -> None:
        """Pin ``affinity`` to worker ``index`` as its task is sent (its later tasks run there)."""
        if affinity is not None:
            self.affinities.setdefault(affinity, index)

    def claim(self, index: int, key: TaskKey) -> None:
        """Take idle worker ``index`` for ``key``, which send() then transmits: a pass decides all its tasks before
        sending any (free_worker no longer offers a claimed worker)."""
        handle = self.handles[index]
        if not handle.idle:
            raise InvariantError("worker already has a task or has not initialized")
        handle.busy = key

    def send(
        self, index: int, task: Task, token: tuple[int, int] | tuple[int, int, int], *, lane: int = 0
    ) -> None:
        handle = self.handles[index]
        if handle.busy != task.key:
            raise InvariantError("a task is sent only to the worker claimed for it")
        began = time.perf_counter()
        packed = self.transport.pack(index, task)
        self._count("task", task.key.stage, len(packed.payload), time.perf_counter() - began, 0.0)
        handle.connection.send((packed, token, lane))

    def reclaim_attachments(self) -> None:
        """Unmap dead coordinator views after consuming a reply, not at a future attach.

        Unlinking a segment frees its name; the pages stay charged until the final
        mapping closes. Live arrays are protected by the weak-view lifetime check.
        """
        _drain_shared_closes()

    def release_idle(self) -> None:
        """Pressure recovery: release reloadable caches and native heaps on idle workers.

        One request per task boundary, so permanent pressure cannot cause a respawn
        loop or fake watchdog progress. Workers holding explicit state trim but do
        not retire. A maintenance worker is unavailable until its acknowledgement.
        """
        for handle in self.handles:
            if handle.idle and not handle.idle_released:
                handle.ready = False
                handle.idle_trimmed = True
                handle.idle_released = True
                handle.connection.send("release-idle")

    def trim_idle(self, *, hard: bool = False, keep_warm: int = 1) -> None:
        """Hysteresis pressure recovery: soft-trim warmed idle workers before retiring surplus workers (F234).

        Avoids killing and respawning a warmed worker (and reloading its Numba kernels) between consecutive
        tasks while still releasing Python/glibc heap caches via ``trim-idle``. Under hard pressure, surplus
        idle workers beyond ``keep_warm`` still retire via ``release-idle``.
        """
        idle_indexed = [(idx, handle) for idx, handle in enumerate(self.handles) if handle.idle]
        if not idle_indexed:
            return
        keep = max(0, int(keep_warm))
        # Prefer keeping idle workers that already hold affinities or have not yet been retired/trimmed.
        retire_set: set[int] = set()
        if hard and len(idle_indexed) > keep:
            affinity_workers = set(self.affinities.values())
            ordered = sorted(
                idle_indexed,
                key=lambda item: (item[0] in affinity_workers, not item[1].idle_released, not item[1].idle_trimmed),
            )
            for _idx, handle in ordered[: len(idle_indexed) - keep]:
                retire_set.add(id(handle))
        for _idx, handle in idle_indexed:
            if id(handle) in retire_set:
                if handle.idle_released:
                    continue
                handle.ready = False
                handle.idle_trimmed = True
                handle.idle_released = True
                handle.connection.send("release-idle")
            else:
                if handle.idle_trimmed or handle.idle_released:
                    continue
                handle.ready = False
                handle.idle_trimmed = True
                handle.connection.send("trim-idle")

    def _retired(self, index: int, *, idle: bool = False) -> None:
        """Replace a worker that announced its retirement. A retiring worker owns no shared values or resident
        state. Its exit is checked now, or later by _reap_retiring when teardown takes longer."""
        self._reap_retiring()
        handle = self.handles[index]
        handle.announced = True
        handle.process.join(timeout=RETIRE_JOIN_SECONDS)
        status = handle.process.exitcode
        if status is None:
            self.retiring.append((handle, time.monotonic() + RETIRE_EXIT_SECONDS))
        elif status != 0:
            raise RuntimeError(f"retired worker {handle.process.pid} exited with status {status}")
        else:
            handle.connection.close()
        cap = max(1, len(self.handles))
        while len(self.retiring) > cap:
            oldest, deadline = self.retiring[0]
            remaining = max(0.0, deadline - time.monotonic())
            wait_for = min(RETIRE_JOIN_SECONDS, remaining)
            started_wait = time.monotonic()
            if oldest.process.exitcode is None and wait_for > 0.0:
                oldest.process.join(timeout=wait_for)
            self._reap_retiring()
            if (
                self.retiring
                and self.retiring[0][0] is oldest
                and oldest.process.exitcode is None
                and time.monotonic() <= deadline
                and time.monotonic() - started_wait < wait_for * 0.5
            ):
                break
        self.shared.pop(index, None)
        self._spawn(index)
        self.handles[index].idle_trimmed = idle
        self.handles[index].idle_released = idle

    def _reap_retiring(self) -> None:
        """Check replaced workers' exits: a non-zero status, or no exit within RETIRE_EXIT_SECONDS, fails the graph."""
        if not self.retiring:
            return
        now = time.monotonic()
        still = []
        for handle, deadline in self.retiring:
            status = handle.process.exitcode
            if status is None:
                if now > deadline:
                    raise RuntimeError(
                        f"retired worker {handle.process.pid} did not exit within {RETIRE_EXIT_SECONDS:.0f} s"
                    )
                still.append((handle, deadline))
            elif status != 0:
                raise RuntimeError(f"retired worker {handle.process.pid} exited with status {status}")
            else:
                handle.process.join(timeout=0.0)
                handle.connection.close()
        self.retiring = still

    def _count(self, direction: str, stage: str, size: int, seconds: float, receiving: float) -> None:
        row = self.traffic.get((direction, stage))
        if row is None:
            row = self.traffic[direction, stage] = [0, 0, 0.0, 0.0]
        row[0] += 1
        row[1] += size
        row[2] += seconds
        row[3] += receiving

    def receive(self, timeout: float = 0.2) -> list[tuple[int, WorkerReply]]:
        self._reap_retiring()
        deadline = time.monotonic() + max(0.0, timeout)
        replies: list[tuple[int, WorkerReply]] = []
        woke = False
        first_wait = True
        while True:
            remaining = max(0.0, timeout) if first_wait else max(0.0, deadline - time.monotonic())
            first_wait = False
            ready = wait([h.connection for h in self.handles], remaining)
            ready_set = {id(conn) for conn in ready}
            saw_message = False
            for index in range(len(self.handles)):
                handle = self.handles[index]
                is_ready = id(handle.connection) in ready_set
                pending = is_ready
                while is_ready and (pending or handle.connection.poll(0)):
                    pending = False
                    saw_message = True
                    self.failed_task = handle.busy
                    began = time.perf_counter()
                    try:
                        kind, value = handle.connection.recv()
                    except (EOFError, OSError) as error:
                        # Pipe EOF can precede the forkserver's exit-status notification.
                        # Bound this diagnostic wait even if the worker only closed its pipe.
                        handle.process.join(timeout=0.2)
                        status = handle.process.exitcode
                        raise BrokenProcessPool(
                            f"worker {handle.process.pid} exited unexpectedly with status "
                            f"{status if status is not None else 'unknown'}"
                        ) from error
                    if kind == "ready":
                        handle.ready = True
                        woke = True
                    elif kind in ("shared+", "shared-"):
                        self._record_shared(index, kind, value)
                    elif kind == "error":
                        task_error, trace = value
                        if hasattr(task_error, "add_note"):
                            task_error.add_note(trace)
                        raise bootstrap.task_failure(task_error)
                    elif kind == "idle-released":
                        affinities, retire = value
                        handle.ready = True
                        self.released.append((index, affinities))
                        woke = True
                        if retire:
                            self._retired(index, idle=True)
                            break
                    elif kind == "result":
                        received = time.perf_counter()
                        if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], bool):
                            raw_reply, retire_override = value
                        else:
                            raw_reply, retire_override = value, None
                        size = len(raw_reply.payload) if isinstance(raw_reply, _PackedReply) else 0
                        adopted_names: set[str] = set()
                        value = self.transport.receive(raw_reply, adopted=adopted_names)
                        if retire_override is not None and value.retire != retire_override:
                            value = replace(value, retire=retire_override)
                        if adopted_names:
                            self._record_shared(index, "shared-", tuple(adopted_names))
                        self._count("reply", value.key.stage, size, time.perf_counter() - received, received - began)
                        if value.key != handle.busy:
                            raise InvariantError("worker replied for a different task")
                        handle.busy = None
                        handle.idle_trimmed = False
                        handle.idle_released = False
                        self.transport.done(index)
                        replies.append((index, value))
                        woke = True
                        if value.retire:
                            if value.resident_affinities:
                                raise InvariantError("worker attempted to recycle live resident state")
                            self._retired(index)
                            break
                    else:
                        raise InvariantError(f"unknown worker message: {kind}")
                current = self.handles[index]
                self.failed_task = current.busy
                if current.process.exitcode is not None and (not current.announced):
                    if current.connection.poll():
                        woke = True
                        continue
                    raise BrokenProcessPool(
                        f"worker {current.process.pid} exited unexpectedly with status {current.process.exitcode}"
                    )
            if woke or not saw_message or time.monotonic() >= deadline:
                break
        self.failed_task = None
        return replies

    @staticmethod
    def _force_kill(handles: tuple[_WorkerHandle, ...], process_alive: Callable[[int, int], bool]) -> int:
        forced = 0
        for handle in handles:
            if handle.started is not None and process_alive(handle.process.pid, handle.started):
                try:
                    handle.process.kill()
                except (ProcessLookupError, OSError):
                    pass
                forced += 1
            try:
                handle.process.join(timeout=1.0)
            except BaseException:
                pass
        return forced

    def close(self, *, abort: bool = False) -> None:
        if self.closed:
            return
        self.closed = True
        for group in self.authority.groups:
            if hasattr(group, "close"):
                group.close()
            else:
                group.closed.get_obj().value = 1
        from .memory import process_alive

        retiring = [handle for handle, _ in self.retiring]
        self.retiring = []
        all_handles = (*self.handles, *retiring)
        forced = 0
        try:
            try:
                if not abort:
                    for handle in self.handles:
                        try:
                            handle.connection.send(None)
                        except (BrokenPipeError, OSError):
                            pass
                for handle in all_handles:
                    process = handle.process
                    if abort and handle.started is not None and process_alive(process.pid, handle.started):
                        try:
                            process.terminate()
                        except (ProcessLookupError, OSError):
                            pass
                deadline = time.monotonic() + GROUP_TERMINATE_GRACE_SECONDS
                for handle in all_handles:
                    handle.process.join(timeout=max(0.0, deadline - time.monotonic()))
            except BaseException:
                # A second interrupt during graceful shutdown immediately escalates to SIGKILL
                # before unwinding so workers and /dev/shm segments are never leaked.
                self._force_kill(all_handles, process_alive)
                raise
            forced = self._force_kill(all_handles, process_alive)
        finally:
            try:
                for index, handle in enumerate(self.handles):
                    self._drain_shared(index, handle)
                for handle in all_handles:
                    try:
                        handle.connection.close()
                    except OSError:
                        pass
                self._unlink_shared()
            finally:
                from ..store.container import share_verified_prefixes

                self.transport.close()
                if hasattr(self, "_previous_prefix_dir"):
                    share_verified_prefixes(self._previous_prefix_dir)
                self._prefixes.cleanup()
        if forced:
            _LOG.warning(
                "%d worker(s) did not stop within %.0f s and were killed; the resource tracker reclaims "
                "anything they still owned",
                forced,
                GROUP_TERMINATE_GRACE_SECONDS,
            )
        if self.traffic:
            rows = sorted(self.traffic.items(), key=lambda item: -(item[1][2] + item[1][3]))
            _LOG.info(
                "[transport] coordinator traffic (messages, MiB, pickle s, receive s): "
                + "; ".join(
                    f"{direction} {stage} {int(n)} {size / (1 << 20):.0f} {pickled:.1f} {receiving:.1f}"
                    for (direction, stage), (n, size, pickled, receiving) in rows[:12]
                )
            )
        # Any worker (active or retiring) that crashed or hung during clean shutdown still fails the graph.
        failed = [handle for handle in all_handles if handle.process.exitcode != 0]
        if failed and not abort:
            handle = failed[0]
            raise RuntimeError(f"worker {handle.process.pid} exited with status {handle.process.exitcode}")

    def _drain_shared(self, index: int, handle: _WorkerHandle) -> None:
        """Read announcements still queued from a stopped worker (other messages no longer matter)."""
        try:
            while handle.connection.poll(0):
                kind, value = handle.connection.recv()
                if kind in ("shared+", "shared-"):
                    self._record_shared(index, kind, value)
        except (EOFError, OSError, pickle.UnpicklingError, ValueError, TypeError, AttributeError, ImportError):
            pass

    def _record_shared(self, index: int, kind: str, names: tuple[str, ...]) -> None:
        if kind == "shared+":
            self.shared.setdefault(index, set()).update(names)
            return
        owned = self.shared.get(index)
        if owned is not None:
            owned.difference_update(names)
            if not owned:
                self.shared.pop(index, None)

    def _unlink_shared(self) -> None:
        """Unlink every announced segment that still exists (the workers have stopped; best effort)."""
        names = sorted({name for announced in self.shared.values() for name in announced})
        self.shared.clear()
        for name in names:
            _unlink_name(name)

    def __enter__(self) -> WorkerGroup:
        return self

    def __exit__(self, kind: Any, value: Any, traceback: Any) -> None:
        self.close(abort=kind is not None)


def release_local_state() -> None:
    """Release resident values and shared backing when an in-process graph closes."""
    global _RESIDENT_TRACKED, _RESIDENT_AFFINITIES_CACHE
    _RESIDENT.clear()
    _RESIDENT_COUNTS.clear()
    _RESIDENT_TRACKED = 0
    _RESIDENT_AFFINITIES_CACHE = ()
    _LIVE_TRANSPORT_SEGMENTS.clear()
    _OWNED_ARRAY_REFS.clear()
    _release_all_shared()
