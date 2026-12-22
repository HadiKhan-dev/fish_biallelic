"""Own measured-pressure admission, ledger lifetimes and the stall watchdog."""

from __future__ import annotations

import atexit
import ctypes
import fcntl
import gc
import json
import logging
import mmap
import os
import signal
import struct
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import ResourceError
from .runtime import memory_pressure

_LOG = logging.getLogger(__name__)


MEMORY_SOFT_FRACTION = 0.9
MEMORY_HARD_FRACTION = 1.0
MEMORY_SAMPLE_SECONDS = 0.5
RESERVATION_DECAY_SECONDS = 5.0
MEMORY_STALL_MINUTES = 30.0
MEMORY_STALL_POLL_SECONDS = 60.0
MEMORY_STALL_CPU_CORES = 0.05
GIB = 1 << 30
POLL_SECONDS = 0.5
WAKE_SECONDS = 0.02
PURGE_SECONDS = 2.0
LOG_SECONDS = 30.0
TOKENS = 4096
WAITERS = 4096
LABELS = 256
_MAGIC = 20338011472743741  # b"\x00HAPMEM="
RUNNING, SUSPENDED, WAITING, QUEUED, RESIDENT = (1, 2, 3, 4, 5)
_FIELDS = (
    "magic",
    "limit",
    "configured",
    "start_available",
    "next_id",
    "waiting",
    "peak_used",
    "requests",
    "waits",
    "wait_ns",
    "forced",
    "purged",
    "released",
    "purge_ns",
    "live_bytes",
    "sample_ns",
    "starts",
    "outer_start_ns",
    "token_capacity",
    "waiter_capacity",
    "label_capacity",
    "tokens_at",
    "waiters_at",
    "labels_at",
    "recovery_request_ns",
)
(
    _MAGIC_AT,
    _LIMIT,
    _CONFIGURED,
    _START,
    _NEXT_ID,
    _WAITING,
    _PEAK_USED,
    _REQUESTS,
    _WAITS,
    _WAIT_NS,
    _FORCED,
    _PURGED,
    _RELEASED,
    _PURGE_NS,
    _LIVE_BYTES,
    _SAMPLE_NS,
    _STARTS,
    _OUTER_START_NS,
    _TOKEN_CAPACITY,
    _WAITER_CAPACITY,
    _LABEL_CAPACITY,
    _TOKEN_OFFSET,
    _WAITER_OFFSET,
    _LABEL_OFFSET,
    _RECOVERY_REQUEST_NS,
) = range(len(_FIELDS))
_HEADER_SLOTS = 40
# Private header slots beyond _FIELDS (zero-initialized on create; omitted from statistics()/diagnostic header dicts).
(
    _T_FREE_HEAD,
    _W_FREE_HEAD,
    _T_HIGH,
    _W_HIGH,
    _LABEL_NEXT,
    _ACTIVE_RESERVED,
    _ACTIVE_RUN_QUEUED,
    _W_HEAD_SLOT,
    _RES_HEAD,
    _SAMPLER_PID,
    _SAMPLER_STARTED,
    _SAMPLER_NS,
) = range(25, 37)
_FREE_MARK = -1
_LAYOUT_SLOTS = [_TOKEN_CAPACITY, _WAITER_CAPACITY, _LABEL_CAPACITY, _TOKEN_OFFSET, _WAITER_OFFSET, _LABEL_OFFSET]
_TOKEN = np.dtype(
    [
        ("id", "<i8"),
        ("pid", "<i8"),
        ("started", "<i8"),
        ("granted", "<i8"),
        ("state", "<i8"),
        ("label", "<i8"),
        ("reserved", "<i8"),
        ("res_prev", "<i8"),
        ("res_next", "<i8"),
    ]
)
_WAITER = np.dtype(
    [
        ("id", "<i8"),
        ("pid", "<i8"),
        ("started", "<i8"),
        ("since", "<i8"),
        ("depth", "<i8"),
        ("label", "<i8"),
        ("polled", "<i8"),
    ]
)
_LABEL = np.dtype(
    [
        ("name", "S56"),
        ("tasks", "<i8"),
        ("measured", "<i8"),
        ("measured_sum", "<f8"),
        ("measured_max", "<i8"),
        ("waits", "<i8"),
        ("wait_ns", "<i8"),
        ("forced", "<i8"),
        ("live_peak", "<i8"),
    ]
)
_TOKENS_AT = 8 * _HEADER_SLOTS
_WAITERS_AT = _TOKENS_AT + TOKENS * _TOKEN.itemsize
_LABELS_AT = _WAITERS_AT + WAITERS * _WAITER.itemsize
_SIZE = _LABELS_AT + LABELS * _LABEL.itemsize
_PREFIX = "haplotypes-memory-"
SEGMENT_PREFIX = "haplotypes-shm-"
_SEGMENT_DIRECTORY = Path("/dev/shm")
_NS_PER_SECOND = 1_000_000_000
_SAMPLE_NS_INTERVAL = int(MEMORY_SAMPLE_SECONDS * _NS_PER_SECOND)
_RESERVATION_DECAY_NS = int(RESERVATION_DECAY_SECONDS * _NS_PER_SECOND)
_LIBC: ctypes.CDLL | None
try:
    _LIBC = ctypes.CDLL("libc.so.6")
except (OSError, AttributeError):
    _LIBC = None


def malloc_trim() -> None:
    """Ask glibc to return free heap pages to the operating system (no-op without glibc).

    glibc keeps freed heap pages in its arenas; after a phase that freed large temporaries, trimming hands them
    back so the next phase's peak (and the node's view of this process) does not include them.
    """
    if _LIBC is not None:
        _LIBC.malloc_trim(0)


def release_memory() -> None:
    """Collect unreachable Python cycles, then trim the heap (executors call it after every task)."""
    gc.collect()
    malloc_trim()


def _status_bytes(field: str) -> int | None:
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith(field):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def task_peak_start() -> int | None:
    """Start measuring a task's peak: reset this process's peak RSS to its current RSS and return that RSS
    (None where Linux's clear_refs is unavailable). Meaningful only while the process runs one task at a time."""
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as handle:
            handle.write("5")
    except OSError:
        return None
    return _status_bytes("VmRSS:")


def task_peak_bytes(start: int | None) -> int | None:
    """Peak RSS above the task's starting RSS since `task_peak_start` (shared pages it touched included)."""
    if start is None:
        return None
    peak = _status_bytes("VmHWM:")
    return None if peak is None else max(0, peak - start)


def process_start_ticks(pid: int) -> int | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        return int(text.rpartition(")")[2].split()[19])
    except (OSError, ValueError, IndexError):
        return None


_IDENTITY: tuple[int, int] | None = None


def _identity() -> tuple[int, int]:
    global _IDENTITY
    pid = os.getpid()
    if _IDENTITY is None or _IDENTITY[0] != pid:
        _IDENTITY = (pid, process_start_ticks(pid) or 0)
    return _IDENTITY


def process_alive(pid: int, started: int) -> bool:
    ticks = process_start_ticks(pid)
    return ticks is not None and (started == 0 or ticks == started)


class _Context(threading.local):
    def __init__(self):
        self.held = []
        self.suspended = 0


_CONTEXT = _Context()


def held_context() -> tuple[int, int] | None:
    """The calling thread's innermost admission token as (token id, depth), or None: what its sub-work inherits."""
    held = _CONTEXT.held
    return (held[-1][0], held[-1][1]) if held else None


def depth_below(held: tuple[int, int] | tuple[int, int, int] | None) -> int:
    """The depth of requests made under ``held`` (1 at the top level)."""
    return 1 if held is None else int(held[1]) + 1


def _executing_ids() -> list[int]:
    return [entry[0] for entry in _CONTEXT.held if entry[2] and entry[0]]


@contextmanager
def adopted(held: tuple[int, int] | tuple[int, int, int] | None, *, executing: bool = True):
    """Run the block under a admission token made elsewhere: a pool task under the token its parent reserved for
    it (``executing``: this thread does that work, so it marks the token while it waits), or a helper thread
    under its parent's innermost admission token (``executing=False``: depth only)."""
    if held is None:
        yield
        return
    entry = [int(held[0]), int(held[1]), bool(executing)]
    _CONTEXT.held.append(entry)
    try:
        yield
    finally:
        _CONTEXT.held.remove(entry)


def _directory() -> Path:
    shm = Path("/dev/shm")
    return shm if shm.is_dir() and os.access(shm, os.W_OK) else Path(tempfile.gettempdir())


_LINUX = sys.platform.startswith("linux")
_F_OFD_GETLK = getattr(fcntl, "F_OFD_GETLK", 36 if _LINUX else None)
_F_OFD_SETLK = getattr(fcntl, "F_OFD_SETLK", 37 if _LINUX else None)
_FLOCK_STRUCT = "hhqqi4x"


def mark_in_use(fd: int) -> None:
    """Mark the file open on ``fd`` as in use by this process for as long as ``fd`` stays open."""
    if _F_OFD_SETLK is not None and fd >= 0:
        try:
            fcntl.fcntl(fd, _F_OFD_SETLK, struct.pack(_FLOCK_STRUCT, fcntl.F_RDLCK, os.SEEK_SET, 0, 1, 0))
        except OSError:
            pass


def _in_use(path: str) -> bool:
    """Whether some process marks the file as in use (True when that cannot be told)."""
    if _F_OFD_GETLK is None:
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return True
    try:
        probe = fcntl.fcntl(fd, _F_OFD_GETLK, struct.pack(_FLOCK_STRUCT, fcntl.F_WRLCK, os.SEEK_SET, 0, 1, 0))
        return struct.unpack(_FLOCK_STRUCT, probe)[0] != fcntl.F_UNLCK
    except OSError:
        return True
    finally:
        os.close(fd)


def _named_process(name: str, prefix: str) -> tuple[int, int] | None:
    """(pid, start time) named by a ledger or segment name ``prefix + "<pid>-<started>-<random>"``."""
    try:
        pid, started = (int(part) for part in name[len(prefix) :].split("-")[:2])
    except ValueError:
        return None
    return (pid, started)


def _remove_stale(directory: Path, prefix: str) -> tuple[int, int]:
    """Delete this user's files ``<prefix><uid>-<pid>-<started>-...`` in ``directory`` that no process marks as in use
    and whose named process no longer exists (the ledger or shared segments of a run killed before it removed them):
    (files, bytes freed)."""
    prefix = f"{prefix}{os.getuid()}-"
    removed = freed = 0
    try:
        entries = [entry for entry in os.scandir(directory) if entry.name.startswith(prefix)]
    except OSError:
        return (0, 0)
    for entry in entries:
        owner = _named_process(entry.name, prefix)
        if owner is None or process_alive(*owner) or _in_use(entry.path):
            continue
        try:
            size = entry.stat(follow_symlinks=False).st_blocks * 512
            os.unlink(entry.path)
        except OSError:
            continue
        removed, freed = (removed + 1, freed + size)
    return (removed, freed)


_STALE_SEGMENTS = (0, 0)


class _Ledger:
    """The mapped ledger file: header, admission tokens (tokens), queued requests (waiters), per-label statistics.
    Fields are exposed as views (``t_*`` tokens, ``w_*`` waiters, ``l_*`` labels) so access stays cheap."""

    # Views rebound by _refresh through the structured table field names.
    t_id: np.ndarray
    t_pid: np.ndarray
    t_started: np.ndarray
    t_granted: np.ndarray
    t_state: np.ndarray
    t_label: np.ndarray
    t_reserved: np.ndarray
    t_res_prev: np.ndarray
    t_res_next: np.ndarray
    w_id: np.ndarray
    w_pid: np.ndarray
    w_started: np.ndarray
    w_since: np.ndarray
    w_depth: np.ndarray
    w_label: np.ndarray
    w_polled: np.ndarray

    def __init__(self, path: Path, *, create: bool):
        self.path = Path(path)
        self.pid = os.getpid()
        self._closed = False
        self.map: mmap.mmap | None = None
        flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0)
        self.fd = os.open(self.path, flags, 384)
        mark_in_use(self.fd)
        self.thread_lock = threading.Lock()
        self._close_lock = threading.Lock()
        try:
            if create:
                os.ftruncate(self.fd, _SIZE)
            elif os.fstat(self.fd).st_size < 8 * _HEADER_SLOTS:
                raise RuntimeError(f"{self.path} is not a memory ledger of this package version")
            # The header never moves. Tables grow by appending a doubled copy under
            # flock; slot numbers stay stable in every process. Old ndarray views
            # keep their old mapping alive until the reader lets them go.
            self.header_map = mmap.mmap(self.fd, 8 * _HEADER_SLOTS, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            self.h = np.ndarray((_HEADER_SLOTS,), dtype="<i8", buffer=self.header_map)
            if create:
                self.h[_LAYOUT_SLOTS] = (TOKENS, WAITERS, LABELS, _TOKENS_AT, _WAITERS_AT, _LABELS_AT)
            elif int(self.h[_MAGIC_AT]) != _MAGIC:
                raise RuntimeError(f"{self.path} is not a memory ledger of this package version")
            self._layout = ()
            with self.locked():
                pass
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Drop ndarray views and close mmap mappings and file descriptor (idempotent)."""
        with self.thread_lock, self._close_lock:
            if self._closed:
                return
            self._closed = True
            for prefix, dtype in (("t", _TOKEN), ("w", _WAITER)):
                for name in dtype.names or ():
                    if hasattr(self, f"{prefix}_{name}"):
                        delattr(self, f"{prefix}_{name}")
            for attr in ("tokens", "waiters", "labels", "l", "h"):
                if hasattr(self, attr):
                    delattr(self, attr)
            for attr in ("map", "header_map"):
                mapping = getattr(self, attr, None)
                if mapping is not None:
                    try:
                        mapping.close()
                    except (OSError, BufferError, ValueError):
                        pass
                    setattr(self, attr, None)
            if self.fd >= 0:
                try:
                    os.close(self.fd)
                except OSError:
                    pass
                self.fd = -1

    def _refresh(self):
        """Reattach tables after another process grew one; caller holds flock."""
        layout = tuple(int(self.h[i]) for i in _LAYOUT_SLOTS)
        if layout == self._layout:
            return
        nt, nw, nl, at, aw, al = layout
        self.map = mmap.mmap(self.fd, 0, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self.tokens = np.ndarray((nt,), dtype=_TOKEN, buffer=self.map, offset=at)
        self.waiters = np.ndarray((nw,), dtype=_WAITER, buffer=self.map, offset=aw)
        self.labels = np.ndarray((nl,), dtype=_LABEL, buffer=self.map, offset=al)
        for prefix, table in (("t", self.tokens), ("w", self.waiters)):
            for name in table.dtype.names:
                setattr(self, f"{prefix}_{name}", table[name])
        self.l = {name: self.labels[name] for name in _LABEL.names}
        self._layout = layout

    def _alloc_slot(self, table: str) -> int:
        """Return an empty slot index in ``table``, doubling it if full; caller holds flock."""
        if table == "waiters":
            ids, links, prevs, marks, head_i, high_i = (
                self.w_id,
                self.w_label,
                self.w_pid,
                self.w_started,
                _W_FREE_HEAD,
                _W_HIGH,
            )
        else:
            ids, links, prevs, marks, head_i, high_i = (
                self.t_id,
                self.t_label,
                self.t_pid,
                self.t_started,
                _T_FREE_HEAD,
                _T_HIGH,
            )
        cap = len(ids)
        head = int(self.h[head_i])
        while head:
            slot = head - 1
            if 0 <= slot < cap:
                if int(ids[slot]) != 0 or int(marks[slot]) != _FREE_MARK:
                    self.h[head_i] = 0
                    break
                nxt = int(links[slot])
                if 1 <= nxt <= cap and nxt != head and int(ids[nxt - 1]) == 0 and int(marks[nxt - 1]) == _FREE_MARK:
                    self.h[head_i] = nxt
                    prevs[nxt - 1] = 0
                else:
                    self.h[head_i] = 0
                links[slot] = 0
                prevs[slot] = 0
                marks[slot] = 0
                if slot + 1 > int(self.h[high_i]):
                    self.h[high_i] = slot + 1
                return slot
            else:
                self.h[head_i] = 0
                break
        high = int(self.h[high_i])
        if 0 <= high < cap and ids[high] == 0:
            self.h[high_i] = high + 1
            return high
        # Repair free list in one bounded pass over ids[:limit] so invalidated heads never force repeated O(cap) scans (F232).
        # If ids[high] != 0 (e.g. a caller populated slots beyond the tracked high watermark), scan the full capacity.
        limit = cap if (0 <= high < cap and ids[high] != 0) else min(cap, high)
        holes = np.flatnonzero(ids[:limit] == 0) if limit > 0 else np.empty(0, dtype=np.int64)
        if holes.size > 0:
            slot = int(holes[0])
            links[slot] = 0
            prevs[slot] = 0
            marks[slot] = 0
            if holes.size > 1:
                relink = holes[1:257]
                prev_one = 0
                first_one = int(relink[0]) + 1
                for idx_pos in range(len(relink)):
                    s_cur = int(relink[idx_pos])
                    s_nxt = int(relink[idx_pos + 1]) + 1 if idx_pos + 1 < len(relink) else 0
                    prevs[s_cur] = prev_one
                    links[s_cur] = s_nxt
                    marks[s_cur] = _FREE_MARK
                    prev_one = s_cur + 1
                self.h[head_i] = first_one
            if slot + 1 > high:
                self.h[high_i] = slot + 1
            return slot
        slot = cap
        self.grow(table)
        if slot + 1 > high:
            self.h[high_i] = slot + 1
        return slot

    def _free_slot(self, table: str, slot: int) -> None:
        """Clear a live slot, trimming the high watermark or pushing onto the doubly-linked free list; caller holds flock."""
        if table == "waiters":
            ids, links, prevs, marks, head_i, high_i = (
                self.w_id,
                self.w_label,
                self.w_pid,
                self.w_started,
                _W_FREE_HEAD,
                _W_HIGH,
            )
            if int(self.h[_W_HEAD_SLOT]) == slot + 1:
                self.h[_W_HEAD_SLOT] = 0
        else:
            ids, links, prevs, marks, head_i, high_i = (
                self.t_id,
                self.t_label,
                self.t_pid,
                self.t_started,
                _T_FREE_HEAD,
                _T_HIGH,
            )
        if int(ids[slot]) == 0:
            return
        cap = len(ids)
        ids[slot] = 0
        prevs[slot] = 0
        links[slot] = 0
        marks[slot] = 0
        high = min(cap, int(self.h[high_i]))
        if slot + 1 >= high:
            while high > 0 and ids[high - 1] == 0:
                high -= 1
                if int(marks[high]) == _FREE_MARK:
                    prev_i = int(prevs[high])
                    next_i = int(links[high])
                    valid_prev = 1 <= prev_i <= cap and int(ids[prev_i - 1]) == 0 and int(marks[prev_i - 1]) == _FREE_MARK
                    valid_next = 1 <= next_i <= cap and int(ids[next_i - 1]) == 0 and int(marks[next_i - 1]) == _FREE_MARK
                    if valid_prev:
                        links[prev_i - 1] = next_i if valid_next else 0
                    elif int(self.h[head_i]) == high + 1:
                        self.h[head_i] = next_i if valid_next else 0
                    if valid_next:
                        prevs[next_i - 1] = prev_i if valid_prev else 0
                    prevs[high] = 0
                    links[high] = 0
                    marks[high] = 0
            self.h[high_i] = high
            if high == 0:
                self.h[head_i] = 0
            return
        old_head = int(self.h[head_i])
        if not (1 <= old_head <= cap and int(ids[old_head - 1]) == 0 and int(marks[old_head - 1]) == _FREE_MARK):
            old_head = 0
        links[slot] = old_head
        prevs[slot] = 0
        marks[slot] = _FREE_MARK
        if old_head:
            prevs[old_head - 1] = slot + 1
        self.h[head_i] = slot + 1

    def _link_reserved(self, slot: int) -> None:
        """Insert a live reserved token slot into the intrusive reserved list; caller holds flock."""
        old = int(self.h[_RES_HEAD])
        self.t_res_prev[slot] = 0
        self.t_res_next[slot] = old
        if old:
            self.t_res_prev[old - 1] = slot + 1
        self.h[_RES_HEAD] = slot + 1

    def _unlink_reserved(self, slot: int) -> None:
        """Remove a token slot from the intrusive reserved list in O(1); caller holds flock."""
        prev_i = int(self.t_res_prev[slot])
        next_i = int(self.t_res_next[slot])
        if prev_i:
            self.t_res_next[prev_i - 1] = next_i
        elif int(self.h[_RES_HEAD]) == slot + 1:
            self.h[_RES_HEAD] = next_i
        if next_i:
            self.t_res_prev[next_i - 1] = prev_i
        self.t_res_prev[slot] = 0
        self.t_res_next[slot] = 0

    def grow(self, table: str) -> None:
        """Append a doubled table, preserving every index. Call with the ledger locked.

        Capacities are initial sizes, never execution limits. Growth metadata is
        published only after the copy; attached processes refresh on their next lock.
        """
        cap, offset, values = {
            "tokens": (_TOKEN_CAPACITY, _TOKEN_OFFSET, self.tokens),
            "waiters": (_WAITER_CAPACITY, _WAITER_OFFSET, self.waiters),
            "labels": (_LABEL_CAPACITY, _LABEL_OFFSET, self.labels),
        }[table]
        start = os.fstat(self.fd).st_size
        count = 2 * len(values)
        os.ftruncate(self.fd, start + count * values.dtype.itemsize)
        mapped = mmap.mmap(self.fd, 0, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        try:
            grown = np.ndarray((count,), dtype=values.dtype, buffer=mapped, offset=start)
            grown[: len(values)] = values
            del grown
        finally:
            mapped.close()
        self.h[cap], self.h[offset] = count, start
        self._refresh()

    @contextmanager
    def locked(self):
        """Exclusive access across processes (flock, released by the kernel if a holder dies) and threads."""
        with self.thread_lock:
            if self._closed:
                raise RuntimeError("memory ledger is closed")
            if self.pid != os.getpid():
                old_fd = self.fd
                self.fd = os.open(self.path, os.O_RDWR)
                mark_in_use(self.fd)
                self.pid = os.getpid()
                if old_fd >= 0:
                    try:
                        os.close(old_fd)
                    except OSError:
                        pass
            fcntl.flock(self.fd, fcntl.LOCK_EX)
            try:
                self._refresh()
                yield self.h
            finally:
                fcntl.flock(self.fd, fcntl.LOCK_UN)


def _read_header(ledger: Any, *indices: int) -> tuple[int, ...] | None:
    """Read aligned header slots without blocking on flock while synchronising against ``_Ledger.close()``."""
    lock = getattr(ledger, "_close_lock", None)
    if lock is None:
        if getattr(ledger, "_closed", False):
            return None
        header = getattr(ledger, "h", None)
        return None if header is None else tuple(int(header[i]) for i in indices)
    with lock:
        if ledger._closed:
            return None
        return tuple(int(ledger.h[i]) for i in indices)


def _write_header(ledger: Any, index: int, value: int) -> bool:
    """Write one aligned header slot without blocking on flock while synchronising against ``_Ledger.close()``."""
    lock = getattr(ledger, "_close_lock", None)
    if lock is None:
        if getattr(ledger, "_closed", False):
            return False
        header = getattr(ledger, "h", None)
        if header is None:
            return False
        header[index] = value
        return True
    with lock:
        if ledger._closed:
            return False
        ledger.h[index] = value
        return True


class AdmissionToken:
    """An admission/progress token carrying optional working-set soft reservation metadata."""

    __slots__ = (
        "governor",
        "label",
        "depth",
        "id",
        "granted",
        "waited",
        "closed",
        "queued",
        "parent",
        "outer",
        "working_set_bytes",
        "_waiter",
        "_slot",
        "_label",
        "_logged",
        "_refused_headroom",
    )

    def __init__(
        self,
        governor: MemoryGovernor,
        label: str,
        depth: int,
        *,
        queued: bool = False,
        parent: int = 0,
        outer: bool = False,
        working_set_bytes: int = 0,
    ):
        self.governor = governor
        self.parent = int(parent or 0)
        self.outer = bool(outer) or not self.parent
        self.queued = bool(queued)
        self.label, self.depth = (label, int(depth))
        self.working_set_bytes = max(0, int(working_set_bytes))
        self.id = 0
        self.granted = self.waited = self.closed = self._logged = False
        self._waiter = self._slot = self._label = self._refused_headroom = -1

    @property
    def held(self) -> tuple[int, int, int]:
        """(token id, depth, slot): what work done under this admission token inherits (`adopted`)."""
        return (self.id, self.depth, self._slot)

    def poll(self, *, fresh: bool = False) -> bool:
        """Try to be admitted now (never blocks); True once granted. The first failed call queues the request."""
        if self.granted:
            return True
        if self.closed:
            raise RuntimeError("a released admission token cannot be granted")
        return self.governor._admit(self, fresh)

    def wait(self, cancel: threading.Event | None = None) -> bool:
        """Block until granted (True), or until ``cancel`` is set (False: the request is withdrawn)."""
        if self.poll():
            return True
        governor = self.governor
        waiting_ids = _executing_ids()
        governor._set_states(waiting_ids, WAITING)
        delay = 0.005
        released = governor._released()
        due = time.monotonic() + delay
        try:
            while True:
                pause = min(WAKE_SECONDS, max(0.0, due - time.monotonic()))
                if cancel is not None:
                    if cancel.wait(pause):
                        self.release()
                        return False
                else:
                    time.sleep(pause)
                current = governor._released()
                if current == released and time.monotonic() < due:
                    continue
                released = current
                if self.poll(fresh=True):
                    return True
                delay = min(2.0 * delay, POLL_SECONDS)
                due = time.monotonic() + delay
        except BaseException:
            self.release()
            raise
        finally:
            governor._set_states(waiting_ids, RUNNING)

    def release(self, measured: int | None = None, *, record: bool = True) -> None:
        """Release a progress token or withdraw its queued request, waking waiters."""
        if self.closed:
            return
        self.closed = True
        if self._slot >= 0 or self._waiter >= 0:
            self.governor._release(self, measured, record)

    def __repr__(self) -> str:
        state = "released" if self.closed else "granted" if self.granted else "queued"
        return f"AdmissionToken({self.label!r}, depth={self.depth}, {state})"


def _gib(value) -> str:
    return f"{value / GIB:.2f} GiB"


class MemoryGovernor:
    """The run's memory admission control (see the module docstring). Use `memory_governor()` to get it."""

    def __init__(self, ledger: _Ledger, *, owner: bool):
        self._ledger = ledger
        self._owner = owner
        self._cached_limit = int(ledger.h[_LIMIT])
        self._labels: dict[str, int] = {}
        self._slots: dict[int, int] = {}
        self._foreign_slots: dict[int, int] = {}
        self._last_slot: tuple[int, int] = (0, -1)
        self._purged_at = 0.0
        self._logged: dict[str, float] = {}
        self._sample_lock = threading.Lock()
        self._sample_stop = threading.Event()
        self._sampler: threading.Thread | None = None
        self._watchdog: LedgerWatchdog | None = None
        self._recovery_seen = 0
        self._diagnostic_io_bytes = 0
        self._diag_io_lock = threading.Lock()

    def _record_diagnostic_io(self, nbytes: int) -> None:
        """Exclude the coordinator's own progress/pacing log writes from in-process stall I/O."""
        if nbytes > 0:
            with self._diag_io_lock:
                self._diagnostic_io_bytes += int(nbytes)

    def _diagnostic_io_total(self) -> int:
        with self._diag_io_lock:
            return self._diagnostic_io_bytes

    @classmethod
    def create(cls, memory_limit: int | None = None, *, diagnostic_directory=None) -> MemoryGovernor:
        """New run ledger: job memory capacity, capped by ``memory_limit`` when supplied."""
        global _STALE_SEGMENTS
        directory = _directory()
        _remove_stale(directory, _PREFIX)
        if _SEGMENT_DIRECTORY.is_dir():
            _STALE_SEGMENTS = _remove_stale(_SEGMENT_DIRECTORY, SEGMENT_PREFIX)
        pid, started = _identity()
        path = directory / f"{_PREFIX}{os.getuid()}-{pid}-{started}-{uuid.uuid4().hex[:8]}"
        ledger = _Ledger(path, create=True)
        sample = memory_pressure()
        used, node_limit, available = (0, 1 << 62, -1) if sample is None else sample
        limit = node_limit if memory_limit is None else min(node_limit, max(1, int(memory_limit)))
        if sample is not None:
            used = max(used, limit - available)
            available = max(0, min(available, limit - used))
        with ledger.locked() as h:
            h[_MAGIC_AT] = _MAGIC
            h[_LIMIT] = limit
            h[_CONFIGURED] = -1 if memory_limit is None else int(memory_limit)
            h[_START] = available
            h[_LIVE_BYTES] = h[_PEAK_USED] = used
            h[_SAMPLE_NS] = time.monotonic_ns()
        governor = cls(ledger, owner=True)
        governor._sampler = threading.Thread(target=governor._sample_loop, name="memory-pressure", daemon=True)
        governor._sampler.start()
        governor._watchdog = LedgerWatchdog(governor, diagnostic_directory=diagnostic_directory)
        atexit.register(governor.close)
        return governor

    @classmethod
    def attach(cls, handle: str) -> MemoryGovernor:
        """The ledger created by an ancestor process (`handle`)."""
        ledger = _Ledger(Path(handle), create=False)
        if int(ledger.h[_MAGIC_AT]) != _MAGIC:
            ledger.close()
            raise RuntimeError(f"{handle} is not a memory ledger")
        return cls(ledger, owner=False)

    @property
    def handle(self) -> str:
        """What a child process needs to attach (the ledger's path)."""
        return str(self._ledger.path)

    @property
    def owner(self) -> tuple[int, int]:
        """(pid, start time) of the process that created the ledger (the run's driver)."""
        return _named_process(self._ledger.path.name, f"{_PREFIX}{os.getuid()}-") or _identity()

    def close(self) -> None:
        """Release mappings and descriptors; the owner also unlinks the ledger file."""
        global _GOVERNOR
        atexit.unregister(self.close)
        if _GOVERNOR is self:
            with _GOVERNOR_LOCK:
                if _GOVERNOR is self:
                    _GOVERNOR = None
        if self._owner and self.owner[0] == os.getpid():
            if self._watchdog is not None:
                self._watchdog.close()
            self._owner = False
            self._sample_stop.set()
            if self._sampler is not None:
                self._sampler.join(timeout=2 * MEMORY_SAMPLE_SECONDS)
            for path in (self._ledger.path, f"{self._ledger.path}.read_headroom"):
                try:
                    os.unlink(path)
                except OSError:
                    pass
        # Finish publishing or releasing a scan claimed through this mapping before detaching.
        with self._sample_lock:
            self._ledger.close()

    @property
    def limit(self) -> int:
        """Capacity against which measured working-set pressure is compared."""
        values = _read_header(self._ledger, _LIMIT)
        return self._cached_limit if values is None else values[0]

    def describe(self) -> str:
        values = _read_header(self._ledger, _LIMIT, _LIVE_BYTES)
        if values is None:
            return f"memory limit {_gib(self._cached_limit)} (closed)"
        return f"memory limit {_gib(values[0])}; measured pressure {_gib(values[1])}"

    def request(
        self,
        *,
        label: str = "task",
        depth: int | None = None,
        queued: bool = False,
        parent: int | None = None,
        outer: bool = False,
        working_set_bytes: int = 0,
    ) -> AdmissionToken:
        """Create a progress request; measured pressure plus decaying soft reservations gate outer work."""
        held = held_context()
        return AdmissionToken(
            self,
            label,
            depth_below(held) if depth is None else depth,
            queued=queued,
            parent=(held[0] if held else 0) if parent is None else parent,
            outer=outer,
            working_set_bytes=working_set_bytes,
        )

    def presence(
        self, label: str, depth: int, parent: int | None = None, *, queued: bool = False, outer: bool = False
    ) -> AdmissionToken:
        token = self.request(label=label, depth=depth, parent=parent, queued=queued, outer=outer)
        if not queued:
            token.wait()
        return token

    def start(self, token: int, *, slot: int = -1) -> None:
        """Mark an admitted task RUNNING only when it actually begins (never while it waits for a CPU slot)."""
        if token:
            with self._ledger.locked() as h:
                resolved = self._slot(token, hint=slot)
                if resolved >= 0 and self._ledger.t_state[resolved] == QUEUED:
                    self._ledger.t_state[resolved] = RUNNING
                    # CPU and transport waits can outlast the entire allocation burst.
                    self._ledger.t_granted[resolved] = time.monotonic_ns()
                    h[_STARTS] += 1

    def suspend(self, token: int) -> None:
        """Keep an expanding parent's admission while its children execute."""
        self._set_states([token], SUSPENDED)

    def queue(self, token: int) -> None:
        """Make a suspended parent's admission eligible for its gather."""
        self._set_states([token], QUEUED)

    def rest(self, token: int) -> None:
        """A token now holds resident memory only (retained state between calls), not running work."""
        if token:
            self._set_states([token], RESIDENT)

    @contextmanager
    def suspended(self):
        """The calling thread waits for its own sub-tasks during the block: its admission tokens count as held by a
        waiting holder (the progress rule), and are marked running again afterwards."""
        context = _CONTEXT
        ids = _executing_ids() if context.suspended == 0 else []
        context.suspended += 1
        if ids:
            self._set_states(ids, SUSPENDED)
        try:
            yield
        finally:
            context.suspended -= 1
            if ids:
                self._set_states(ids, RUNNING)

    def _released(self) -> int:
        """How many releases the ledger has seen (read without flock: aligned 8-byte load, close-safe)."""
        values = _read_header(self._ledger, _RELEASED)
        return 0 if values is None else values[0]

    def _sample_loop(self):
        while not self._sample_stop.wait(MEMORY_SAMPLE_SECONDS):
            self._sample_pressure()

    def _sample_pressure(self) -> None:
        """One shared working-set sample at most every 0.5 s; observations are not task progress."""
        ledger = self._ledger
        values = _read_header(ledger, _SAMPLE_NS, _SAMPLER_NS)
        now = time.monotonic_ns()
        if values is None or now - max(values) < _SAMPLE_NS_INTERVAL:
            return
        if not self._sample_lock.acquire(blocking=False):
            return
        try:
            # Claim once across processes. Admissions keep using the last completed
            # sample and soft reservations during the potentially slow PSS walk.
            with ledger.locked() as h:
                if now - int(h[_SAMPLE_NS]) < _SAMPLE_NS_INTERVAL:
                    return
                pid = int(h[_SAMPLER_PID])
                if pid and process_alive(pid, int(h[_SAMPLER_STARTED])):
                    return
                h[_SAMPLER_PID], h[_SAMPLER_STARTED] = _identity()
                h[_SAMPLER_NS] = now
            sample = None
            try:
                sample = memory_pressure()
            finally:
                with ledger.locked() as h:
                    if int(h[_SAMPLER_NS]) == now:
                        h[_SAMPLER_PID] = h[_SAMPLER_NS] = 0
                        if sample is not None:
                            self._publish_pressure(h, sample)
        except RuntimeError:
            if ledger._closed:
                return
            raise
        finally:
            self._sample_lock.release()

    def _publish_pressure(self, h: np.ndarray, sample: tuple[int, int, int]) -> None:
        """Publish one completed sample with the admission ledger locked."""
        ledger = self._ledger
        used, _, available = sample
        limit = int(h[_LIMIT])
        used = max(used, limit - available)
        h[_LIVE_BYTES] = used
        h[_PEAK_USED] = max(int(h[_PEAK_USED]), used)
        hi = min(len(ledger.t_id), int(h[_T_HIGH]))
        if hi > 0:
            for label in np.unique(ledger.t_label[:hi][ledger.t_id[:hi] != 0]):
                ledger.l["live_peak"][label] = max(int(ledger.l["live_peak"][label]), used)
        h[_SAMPLE_NS] = time.monotonic_ns()

    def _label_index(self, label: str) -> int:
        index = self._labels.get(label)
        if index is not None:
            return index
        name = label.encode("utf-8", "replace")[: _LABEL["name"].itemsize]
        ledger = self._ledger
        with ledger.locked() as h:
            names = ledger.l["name"]
            used = min(len(names), int(h[_LABEL_NEXT]))
            found = np.flatnonzero(names[:used] == name) if used > 0 else np.empty(0, dtype=np.int64)
            if found.size:
                index = int(found[0])
            else:
                index = used
                if index >= len(names):
                    ledger.grow("labels")
                ledger.l["name"][index] = name
                h[_LABEL_NEXT] = index + 1
        self._labels[label] = index
        return index

    def _slot(self, token: int, *, hint: int = -1) -> int:
        """The slot of a live token (-1 if it is gone); call with the ledger locked.

        Only tokens created by this governor instance are kept in ``_slots`` (inserted in ``_admit`` and popped in
        ``_release``); foreign tokens (e.g. coordinator tokens started by a worker) carry their slot hint in
        ``AdmissionToken.held`` for O(1) lookup without growing worker ``_slots`` (falling back to a scan only if
        no hint was supplied or it no longer matches).
        """
        ledger = self._ledger
        t_id = ledger.t_id
        if 0 <= hint < len(t_id) and t_id[hint] == token:
            return hint
        slot = self._slots.get(token, -1)
        if 0 <= slot < len(t_id) and t_id[slot] == token:
            return slot
        if slot >= 0:
            self._slots.pop(token, None)
        last_token, last_slot = self._last_slot
        if last_token == token and 0 <= last_slot < len(t_id) and t_id[last_slot] == token:
            return last_slot
        fslot = self._foreign_slots.get(token, -1)
        if 0 <= fslot < len(t_id) and t_id[fslot] == token:
            self._last_slot = (token, fslot)
            return fslot
        if fslot >= 0:
            self._foreign_slots.pop(token, None)
        hi = min(len(t_id), int(ledger.h[_T_HIGH]))
        found = np.flatnonzero(t_id[:hi] == token) if hi > 0 else np.empty(0, dtype=np.int64)
        slot = int(found[0]) if found.size else -1
        if slot >= 0:
            self._last_slot = (token, slot)
            if len(self._foreign_slots) >= 4096:
                self._foreign_slots.clear()
            self._foreign_slots[token] = slot
        elif last_token == token:
            self._last_slot = (0, -1)
        return slot

    def _active_reserved_bytes(self, now_ns: int) -> int:
        """Sum of decaying soft working-set reservations of live RUNNING/QUEUED outer tasks; caller holds lock."""
        ledger = self._ledger
        h = ledger.h
        if int(h[_ACTIVE_RESERVED]) <= 0:
            return 0
        cur = int(h[_RES_HEAD])
        if not cur:
            return 0
        t_id = ledger.t_id
        t_reserved = ledger.t_reserved
        t_state = ledger.t_state
        t_granted = ledger.t_granted
        t_next = ledger.t_res_next
        decay = float(_RESERVATION_DECAY_NS)
        total = 0.0
        while cur:
            slot = cur - 1
            nxt = int(t_next[slot])
            if t_id[slot] == 0:
                ledger._unlink_reserved(slot)
                cur = nxt
                continue
            res = int(t_reserved[slot])
            age = 0 if t_state[slot] == QUEUED else now_ns - int(t_granted[slot])
            if res <= 0 or age >= _RESERVATION_DECAY_NS:
                if res > 0:
                    t_reserved[slot] = 0
                    h[_ACTIVE_RESERVED] = max(0, int(h[_ACTIVE_RESERVED]) - 1)
                ledger._unlink_reserved(slot)
                cur = nxt
                continue
            state = int(t_state[slot])
            if state == RUNNING or state == QUEUED:
                if age < 0:
                    age = 0
                total += res * (1.0 - age / decay)
            cur = nxt
        return int(total)

    def _admit(self, request: AdmissionToken, fresh: bool) -> bool:
        """Measured working-set pressure plus decaying soft reservations pace outer starts; nested work continues."""
        self._sample_pressure()
        if fresh:
            self._purge()
        ledger = self._ledger
        if request._label < 0:
            request._label = self._label_index(request.label)
        now = time.monotonic_ns()
        forced = False
        with ledger.locked() as h:
            limit, used = (int(h[_LIMIT]), int(h[_LIVE_BYTES]))
            soft = int(MEMORY_SOFT_FRACTION * limit)
            req_reserved = min(request.working_set_bytes, limit) if request.outer and request.working_set_bytes > 0 else 0
            active_reserved = self._active_reserved_bytes(now) if request.outer else 0
            projected = used + active_reserved + req_reserved
            # Unrestricted below soft pressure (including decaying in-flight working-set reservations so simultaneous
            # outer bursts cannot overshoot node RAM before the 0.5 s sampler observes allocations), then continuously
            # increase spacing between outer starts as projected headroom vanishes.
            pressure = max(0.0, (projected - soft) / max(1, limit - soft))
            interval = int(_SAMPLE_NS_INTERVAL * pressure / max(0.001, 1.0 - pressure))
            fits = not request.outer or (
                projected < limit and (projected <= soft or now - int(h[_OUTER_START_NS]) >= interval)
            )
            if fits and (not request.outer or projected < soft or (not h[_WAITING])):
                admit = True
                since = int(ledger.w_since[request._waiter]) if request._waiter >= 0 else now
            else:
                if request._waiter < 0:
                    slot = ledger._alloc_slot("waiters")
                    request.id = int(h[_NEXT_ID]) + 1
                    h[_NEXT_ID] = request.id
                    pid, started = _identity()
                    (
                        ledger.w_id[slot],
                        ledger.w_pid[slot],
                        ledger.w_started[slot],
                        ledger.w_since[slot],
                        ledger.w_depth[slot],
                        ledger.w_label[slot],
                    ) = (request.id, pid, started, now, request.depth, request._label)
                    request._waiter = slot
                    h[_WAITING] += 1
                my_slot = request._waiter
                my_id = request.id
                my_depth = request.depth
                ledger.w_polled[my_slot] = now
                # Only recent contenders can hold the head: a graph request whose
                # affinity/CPU seat is no longer available must not deadlock peers.
                if int(h[_WAITING]) <= 1:
                    h[_W_HEAD_SLOT] = my_slot + 1
                    is_head = True
                else:
                    cutoff = now - int(2 * POLL_SECONDS * _NS_PER_SECOND)
                    head_s = int(h[_W_HEAD_SLOT]) - 1
                    if (
                        0 <= head_s < len(ledger.w_id)
                        and int(ledger.w_id[head_s]) != 0
                        and int(ledger.w_polled[head_s]) >= cutoff
                    ):
                        if head_s == my_slot:
                            is_head = True
                        else:
                            hd = int(ledger.w_depth[head_s])
                            hid = int(ledger.w_id[head_s])
                            if my_depth > hd or (my_depth == hd and my_id < hid):
                                h[_W_HEAD_SLOT] = my_slot + 1
                                is_head = True
                            else:
                                is_head = False
                    else:
                        whi = min(len(ledger.w_id), int(h[_W_HIGH]))
                        w_id = ledger.w_id[:whi]
                        w_polled = ledger.w_polled[:whi]
                        w_depth = ledger.w_depth[:whi]
                        fresh_slots = np.flatnonzero((w_id != 0) & (w_polled >= cutoff))
                        if fresh_slots.size == 0:
                            h[_W_HEAD_SLOT] = my_slot + 1
                            is_head = True
                        else:
                            fd = w_depth[fresh_slots]
                            max_d = int(fd.max())
                            at_max = fresh_slots[fd == max_d]
                            best_s = int(at_max[int(w_id[at_max].argmin())])
                            h[_W_HEAD_SLOT] = best_s + 1
                            is_head = best_s == my_slot
                admit = fits and (not request.outer or is_head)
                if not admit and is_head and int(h[_ACTIVE_RUN_QUEUED]) <= 0:
                    admit = forced = True
                since = int(ledger.w_since[my_slot])
                if not admit:
                    request.waited = True
                    request._refused_headroom = max(0, soft - used - active_reserved) if request.outer else -1
            if admit:
                request._refused_headroom = -1
                if request._waiter >= 0:
                    if ledger.w_id[request._waiter] == request.id:
                        ledger._free_slot("waiters", request._waiter)
                        h[_WAITING] -= 1
                    request._waiter = -1
                if not request.id:
                    request.id = int(h[_NEXT_ID]) + 1
                    h[_NEXT_ID] = request.id
                slot = ledger._alloc_slot("tokens")
                pid, started = _identity()
                (
                    ledger.t_id[slot],
                    ledger.t_pid[slot],
                    ledger.t_started[slot],
                    ledger.t_granted[slot],
                    ledger.t_state[slot],
                    ledger.t_label[slot],
                    ledger.t_reserved[slot],
                    ledger.t_res_prev[slot],
                    ledger.t_res_next[slot],
                ) = (
                    request.id,
                    pid,
                    started,
                    now,
                    QUEUED if request.queued else RUNNING,
                    request._label,
                    req_reserved,
                    0,
                    0,
                )
                h[_ACTIVE_RUN_QUEUED] += 1
                if req_reserved > 0:
                    h[_ACTIVE_RESERVED] += 1
                    ledger._link_reserved(slot)
                self._slots[request.id] = request._slot = slot
                request.granted = True
                if request.outer:
                    h[_OUTER_START_NS] = time.monotonic_ns()
                h[_REQUESTS] += 1
                if not request.queued:
                    h[_STARTS] += 1
                labels = ledger.l
                labels["live_peak"][request._label] = max(int(labels["live_peak"][request._label]), used)
                if request.waited:
                    h[_WAITS] += 1
                    h[_WAIT_NS] += now - since
                    labels["waits"][request._label] += 1
                    labels["wait_ns"][request._label] += now - since
                if forced:
                    h[_FORCED] += 1
                    labels["forced"][request._label] += 1
            waiting_count = int(h[_WAITING])
        if admit:
            if forced and self._first_in_a_while(("progress", request.label)):
                _LOG.info(f"[memory] progress {request.label}: no running task; live {_gib(used)} of {_gib(limit)}")
            return True
        if not request._logged:
            request._logged = True
            self._log_wait(request, limit, used, waiting_count)
        return False

    def recovery_requested(self) -> bool:
        """Consume a watchdog recovery request on the executor's own thread."""
        values = _read_header(self._ledger, _RECOVERY_REQUEST_NS)
        if values is None:
            return False
        requested = values[0]
        changed = requested > self._recovery_seen
        self._recovery_seen = requested
        return changed

    def under_pressure(self) -> bool:
        """Idle caches may be released near the measured limit, never from estimates."""
        values = _read_header(self._ledger, _LIVE_BYTES, _LIMIT)
        if values is None:
            return False
        return values[0] > MEMORY_SOFT_FRACTION * values[1]

    def hard_pressure(self) -> bool:
        """Whether measured working set has reached hard pressure (>= MEMORY_HARD_FRACTION * limit)."""
        values = _read_header(self._ledger, _LIVE_BYTES, _LIMIT)
        if values is None:
            return False
        return values[0] >= MEMORY_HARD_FRACTION * values[1]

    def _first_in_a_while(self, key) -> bool:
        """Whether this process last logged ``key`` more than LOG_SECONDS ago (then it logs it now)."""
        now = time.monotonic()
        if now - self._logged.get(key, -LOG_SECONDS) < LOG_SECONDS:
            return False
        self._logged[key] = now
        return True

    def _log_wait(self, request, limit, live, waiting):
        if not self._first_in_a_while(("wait", request.label)):
            return
        track = tasks_executing()
        before = _self_io_bytes() if track else 0
        _LOG.info(
            f"[memory] pacing {request.label}: live {_gib(live)} of {_gib(limit)}, "
            f"{('hard pressure' if live >= MEMORY_HARD_FRACTION * limit else 'spacing outer starts')}; "
            f"{waiting} waiting"
        )
        if track:
            self._record_diagnostic_io(_self_io_bytes() - before)

    def _release(self, request: AdmissionToken, measured, record: bool) -> None:
        ledger = self._ledger
        with ledger.locked() as h:
            if request._waiter >= 0:
                if ledger.w_id[request._waiter] == request.id:
                    ledger._free_slot("waiters", request._waiter)
                    h[_WAITING] -= 1
                    h[_RELEASED] += 1
                request._waiter = -1
                return
            slot = request._slot
            request._slot = -1
            self._slots.pop(request.id, None)
            if ledger.t_id[slot] != request.id:
                return
            if int(ledger.t_state[slot]) in (RUNNING, QUEUED):
                h[_ACTIVE_RUN_QUEUED] = max(0, int(h[_ACTIVE_RUN_QUEUED]) - 1)
            if int(ledger.t_reserved[slot]) > 0:
                ledger.t_reserved[slot] = 0
                h[_ACTIVE_RESERVED] = max(0, int(h[_ACTIVE_RESERVED]) - 1)
                ledger._unlink_reserved(slot)
            ledger._free_slot("tokens", slot)
            h[_RELEASED] += 1
            if record:
                self._record(request._label, measured)

    def _record(self, index: int, measured: int | None) -> None:
        labels = self._ledger.l
        labels["tasks"][index] += 1
        if measured is not None:
            labels["measured"][index] += 1
            labels["measured_sum"][index] += measured
            labels["measured_max"][index] = max(int(labels["measured_max"][index]), measured)

    def _set_states(self, ids, state: int) -> None:
        """Mark actual executing/waiting state; samples and burst expiry never count as task progress."""
        if not ids:
            return
        ledger = self._ledger
        is_active = state in (RUNNING, QUEUED)
        with ledger.locked() as h:
            for token in ids:
                slot = self._slot(token)
                if slot >= 0:
                    was_active = int(ledger.t_state[slot]) in (RUNNING, QUEUED)
                    ledger.t_state[slot] = state
                    if is_active != was_active:
                        h[_ACTIVE_RUN_QUEUED] = max(0, int(h[_ACTIVE_RUN_QUEUED]) + (1 if is_active else -1))

    def _purge(self) -> None:
        """Release admission tokens and withdraw requests of processes that no longer exist."""
        now = time.monotonic()
        if now - self._purged_at < PURGE_SECONDS:
            return
        self._purged_at = now
        ledger = self._ledger
        holders: set[tuple[int, int]] = set()
        with ledger.locked() as h:
            if time.monotonic_ns() - int(h[_PURGE_NS]) < int(PURGE_SECONDS * _NS_PER_SECOND):
                return
            h[_PURGE_NS] = time.monotonic_ns()
            thi = min(len(ledger.t_id), int(h[_T_HIGH]))
            whi = min(len(ledger.w_id), int(h[_W_HIGH]))
            for ids, pids, starts, hi in (
                (ledger.t_id, ledger.t_pid, ledger.t_started, thi),
                (ledger.w_id, ledger.w_pid, ledger.w_started, whi),
            ):
                if hi <= 0:
                    continue
                used = np.flatnonzero(ids[:hi])
                holders.update(zip(pids[used].tolist(), starts[used].tolist(), strict=False))
        dead = {holder for holder in holders if not process_alive(*holder)}
        if not dead:
            return
        released = []
        with ledger.locked() as h:
            thi = min(len(ledger.t_id), int(h[_T_HIGH]))
            for slot in np.flatnonzero(ledger.t_id[:thi]) if thi > 0 else ():
                if (int(ledger.t_pid[slot]), int(ledger.t_started[slot])) in dead:
                    slot_i = int(slot)
                    released.append((int(ledger.t_pid[slot_i]), self._label_name(int(ledger.t_label[slot_i]))))
                    if int(ledger.t_state[slot_i]) in (RUNNING, QUEUED):
                        h[_ACTIVE_RUN_QUEUED] = max(0, int(h[_ACTIVE_RUN_QUEUED]) - 1)
                    if int(ledger.t_reserved[slot_i]) > 0:
                        ledger.t_reserved[slot_i] = 0
                        h[_ACTIVE_RESERVED] = max(0, int(h[_ACTIVE_RESERVED]) - 1)
                        ledger._unlink_reserved(slot_i)
                    ledger._free_slot("tokens", slot_i)
            whi = min(len(ledger.w_id), int(h[_W_HIGH]))
            for slot in np.flatnonzero(ledger.w_id[:whi]) if whi > 0 else ():
                if (int(ledger.w_pid[slot]), int(ledger.w_started[slot])) in dead:
                    ledger._free_slot("waiters", int(slot))
                    h[_WAITING] -= 1
            h[_PURGED] += len(released)
            h[_RELEASED] += 1
        for pid, label in released:
            _LOG.info(f"[memory] released {label} held by exited process {pid}")

    def _label_name(self, index: int) -> str:
        return bytes(self._ledger.l["name"][index]).decode("utf-8", "replace")

    def statistics(self) -> dict:
        ledger = self._ledger
        with ledger.locked() as h:
            header = {name: int(h[i]) for i, name in enumerate(_FIELDS)}
            rows = ledger.labels[ledger.l["name"] != b""].copy()
            reserved_bytes = self._active_reserved_bytes(time.monotonic_ns())
        labels = {}
        for row in rows:
            measured = int(row["measured"])
            labels[bytes(row["name"]).decode("utf-8", "replace")] = dict(
                tasks=int(row["tasks"]),
                measured_tasks=measured,
                measured_mean_bytes=float(row["measured_sum"]) / measured if measured else None,
                measured_max_bytes=int(row["measured_max"]) if measured else None,
                waits=int(row["waits"]),
                wait_seconds=int(row["wait_ns"]) / _NS_PER_SECOND,
                forced=int(row["forced"]),
                peak_live_use_bytes=int(row["live_peak"]),
            )
        return dict(
            limit_bytes=header["limit"],
            configured_bytes=None if header["configured"] < 0 else header["configured"],
            available_at_start_bytes=None if header["start_available"] < 0 else header["start_available"],
            peak_live_use_bytes=header["peak_used"],
            live_bytes=header["live_bytes"],
            reserved_bytes=reserved_bytes,
            sample_ns=header["sample_ns"],
            outer_start_ns=header["outer_start_ns"],
            starts=header["starts"],
            waiting=header["waiting"],
            admissions=header["requests"],
            waits=header["waits"],
            wait_seconds=header["wait_ns"] / _NS_PER_SECOND,
            forced=header["forced"],
            purged=header["purged"],
            labels=labels,
            soft_fraction=MEMORY_SOFT_FRACTION,
            hard_fraction=MEMORY_HARD_FRACTION,
        )

    def pressure_sample(self) -> tuple[int, int]:
        """Observe live and limit bytes without sampling or acquiring flock."""
        values = _read_header(self._ledger, _LIVE_BYTES, _LIMIT)
        return (0, self._cached_limit) if values is None else (values[0], values[1])

    def summary_lines(self) -> list[str]:
        data = self.statistics()
        return [
            f"[memory] {self.describe()}; {data['admissions']} admissions, "
            f"{data['waits']} waits, {data['forced']} forced grants"
        ]


_GOVERNOR: MemoryGovernor | None = None
_GOVERNOR_LOCK = threading.Lock()


_TASK_OWNERS: dict[int, int] = {}
_TASK_OWNERS_LOCK = threading.RLock()


def tasks_executing() -> bool:
    """Whether any thread still executes a graph task or its nested work."""
    with _TASK_OWNERS_LOCK:
        return bool(_TASK_OWNERS)


@contextmanager
def executing_work():
    """Keep native descendants visible until their executing thread unwinds."""
    ident = threading.get_ident()
    with _TASK_OWNERS_LOCK:
        _TASK_OWNERS[ident] = _TASK_OWNERS.get(ident, 0) + 1
    try:
        yield
    finally:
        with _TASK_OWNERS_LOCK:
            _TASK_OWNERS[ident] -= 1
            if not _TASK_OWNERS[ident]:
                del _TASK_OWNERS[ident]


def current_governor() -> MemoryGovernor | None:
    """Observe the attached governor without creating an authority."""
    return _GOVERNOR


def set_governor(governor: MemoryGovernor | None) -> None:
    """Bind the authority used by this process's task and record boundaries."""
    global _GOVERNOR
    _GOVERNOR = governor


def memory_governor() -> MemoryGovernor:
    """The run's governor: created by `engine.runtime.start` (or attached from the parent process); outside a
    run, a governor for this process tree is created on first use (limit from the memory available then)."""
    global _GOVERNOR
    governor = _GOVERNOR
    if governor is None:
        with _GOVERNOR_LOCK:
            if _GOVERNOR is None:
                _GOVERNOR = MemoryGovernor.create()
            governor = _GOVERNOR
    return governor


def start_governor(memory_limit: int | None = None, *, diagnostic_directory=None) -> MemoryGovernor:
    """A new governor for this process tree (run start), replacing any earlier one of this process."""
    global _GOVERNOR
    governor = MemoryGovernor.create(memory_limit, diagnostic_directory=diagnostic_directory)
    with _GOVERNOR_LOCK:
        previous, _GOVERNOR = (_GOVERNOR, governor)
    if previous is not None:
        previous.close()
    return governor


def governor_handle() -> str:
    """What pools and executors pass to their workers (creating this process tree's governor if needed)."""
    return memory_governor().handle


def attach_governor(handle: str | None) -> None:
    """Attach the one run authority; an invalid handle fails initialization."""
    global _GOVERNOR
    if handle is None:
        return
    try:
        governor = MemoryGovernor.attach(handle)
    except (OSError, RuntimeError, ValueError) as error:
        raise ResourceError(f"cannot attach the run memory authority: {error}") from error
    with _GOVERNOR_LOCK:
        _GOVERNOR = governor


def segment_name() -> str:
    """A new name for a shared-memory segment of this run (SEGMENT_PREFIX, named after the run's driver; outside a
    run, after this process)."""
    governor = _GOVERNOR
    pid, started = governor.owner if governor is not None else _identity()
    return f"{SEGMENT_PREFIX}{os.getuid()}-{pid}-{started}-{uuid.uuid4().hex[:12]}"


def memory_statistics() -> dict | None:
    """The run's pacing statistics, or None if this process has no governor."""
    return None if _GOVERNOR is None else _GOVERNOR.statistics()


def _proc_io_bytes(path: str) -> int:
    try:
        io = dict(line.split(": ", 1) for line in Path(path).read_text().splitlines())
        return int(io["read_bytes"]) + int(io["write_bytes"])
    except (OSError, ValueError, KeyError):
        return 0


def _self_io_bytes() -> int:
    """This process's cumulative Linux read_bytes + write_bytes (0 where /proc/self/io is unavailable)."""
    return _proc_io_bytes("/proc/self/io")


def process_tree(root: int) -> dict:
    """Read this run's process tree, including children created by non-main threads.

    Keys include Linux start ticks, so PID reuse cannot confuse CPU differences or shutdown.
    An unreadable live process invalidates the sample instead of implying zero CPU.
    """
    pending, found, seen = ([root], {}, set())
    ticks = os.sysconf("SC_CLK_TCK")
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            text = Path(f"/proc/{pid}/stat").read_text()
            fields = text.rpartition(")")[2].split()
            row = dict(
                pid=pid,
                started=int(fields[19]),
                parent=int(fields[1]),
                name=text.partition("(")[2].rpartition(")")[0],
                state=fields[0],
                cpu_seconds=(int(fields[11]) + int(fields[12])) / ticks,
                io_bytes=_proc_io_bytes(f"/proc/{pid}/io"),
            )
            found[pid, row["started"]] = row
            for task in Path(f"/proc/{pid}/task").iterdir():
                try:
                    pending.extend(map(int, (task / "children").read_text().split()))
                except FileNotFoundError:
                    continue
        except (FileNotFoundError, ProcessLookupError):
            continue
    return found


class LedgerWatchdog:
    """One daemon in the ledger owner; attachers never create a monitor.

    The optional shorter intervals are for bounded runtime checks. No scientific option,
    environment variable, worker, or additional CPU budget is introduced.
    """

    def __init__(self, governor, *, stall_seconds=None, poll_seconds=None, diagnostic_directory=None):
        self.governor = governor
        self.pid = os.getpid()
        self.stall_seconds = 60 * MEMORY_STALL_MINUTES if stall_seconds is None else stall_seconds
        self.poll_seconds = MEMORY_STALL_POLL_SECONDS if poll_seconds is None else poll_seconds
        self.diagnostic_directory = (
            Path(diagnostic_directory) if diagnostic_directory is not None else Path(governor.handle).parent
        )
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="memory-ledger-watchdog", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if os.getpid() == self.pid and threading.current_thread() is not self.thread:
            self.thread.join(timeout=1.0)

    def _run(self):
        progress_indices = (_REQUESTS, _RELEASED, _STARTS)
        recovery_grace = min(self.stall_seconds, max(2.0 * self.poll_seconds, min(0.1, 0.5 * self.stall_seconds)))
        baseline = None
        while not self.stop.wait(self.poll_seconds):
            ledger = self.governor._ledger
            snapshot = _read_header(ledger, *progress_indices, _WAITING)
            if snapshot is None:
                return
            counters = snapshot[:3]
            waiting = snapshot[3]
            if waiting <= 0:
                baseline = None
                continue
            try:
                processes = process_tree(self.pid)
            except (OSError, ValueError, IndexError):
                baseline = None
                continue
            now = time.monotonic()
            diag_io = self.governor._diagnostic_io_total()
            if not processes or baseline is None or counters != baseline[0]:
                # baseline = (counters, stall_started, sample_at, phase_deadline, processes, recovery_sent, diag_io)
                baseline = (counters, now, now, now + self.stall_seconds, processes, False, diag_io)
                continue
            prev_counters, stall_started, sample_at, phase_deadline, prev_processes, recovery_sent, prev_diag_io = (
                baseline
            )
            if processes.keys() != prev_processes.keys():
                # Keep stall_started, recovery_sent and phase_deadline if a replacement worker spawned during
                # recovery without any task/ledger progress (prevents resetting into a stall loop), while
                # advancing sample_at to match the fresh processes snapshot so window_cores is not undercounted.
                if recovery_sent:
                    baseline = (counters, stall_started, now, phase_deadline, processes, True, diag_io)
                else:
                    baseline = (counters, now, now, now + self.stall_seconds, processes, False, diag_io)
                continue
            if now < phase_deadline:
                continue
            sample_elapsed = max(now - sample_at, 1e-9)
            cpu = []
            for key, row in processes.items():
                seconds = max(0.0, row["cpu_seconds"] - prev_processes[key]["cpu_seconds"])
                cpu.append(dict(row, window_cpu_seconds=seconds, window_cores=seconds / sample_elapsed))
            # The owner polls admissions and emits periodic [progress] logs even when no
            # worker can make progress. Its CPU and I/O count only while it is itself
            # executing an in-process task (excluding its own diagnostic log writes).
            # Worker CPU and I/O still protect slow serial/fractional-core/I/O-bound work.
            in_process_active = tasks_executing()
            cores = sum(
                row["window_cores"]
                for key, row in zip(processes, cpu, strict=True)
                if key[0] != self.pid or in_process_active
            )
            diag_delta = max(0, diag_io - prev_diag_io)
            io_progress = any(
                (row.get("io_bytes", 0) - prev_processes[key].get("io_bytes", 0))
                > (diag_delta if key[0] == self.pid else 0)
                for key, row in processes.items()
                if key[0] != self.pid or in_process_active
            )
            if cores >= MEMORY_STALL_CPU_CORES or io_progress:
                baseline = (counters, now, now, now + self.stall_seconds, processes, False, diag_io)
                continue
            recheck = _read_header(ledger, *progress_indices, _WAITING)
            if recheck is None:
                return
            if recheck[:3] != counters or recheck[3] <= 0 or self.stop.is_set():
                baseline = None
                continue
            if not recovery_sent:
                # Ask the executor to drain idle caches before diagnosing a hang.
                # This aligned write cannot wait on a possibly stuck ledger flock.
                if not _write_header(ledger, _RECOVERY_REQUEST_NS, time.monotonic_ns()):
                    return
                baseline = (counters, stall_started, now, now + recovery_grace, processes, True, diag_io)
                continue
            try:
                self._fail(now - stall_started, cores, cpu, processes)
            finally:
                os._exit(1)

    def _fail(self, elapsed, cores, cpu, processes):
        """Write the snapshot, then stop only verified descendants and the run owner.

        Do not unwind pool/ledger finalizers: they may need the very lock that stopped the run.
        Existing checkpoints are untouched. In-flight units remain incomplete and can be resumed.
        """
        def write_stderr(text: str) -> None:
            try:
                os.write(2, text.encode())
            except OSError:
                pass

        error = "Memory ledger stalled; the run was stopped. Checkpoints are kept for resume."
        try:
            ledger = self.governor._ledger
            states = {1: "RUNNING", 2: "SUSPENDED", 3: "WAITING", 4: "QUEUED", 5: "RESIDENT"}
            labels = [bytes(value).decode("utf-8", "replace") for value in ledger.l["name"]]

            def records(dtype, count, offset):
                if ledger.map is None or offset + count * dtype.itemsize > len(ledger.map):
                    return []
                rows = np.ndarray((count,), dtype=dtype, buffer=ledger.map, offset=offset).copy()
                result = []
                for row in rows[rows["id"] != 0]:
                    entry = {name: int(row[name]) for name in dtype.names if name not in ("res_prev", "res_next")}
                    idx = entry["label"]
                    entry["label_index"] = idx
                    entry["label"] = labels[idx] if 0 <= idx < len(labels) else f"label#{idx}"
                    if "state" in entry:
                        entry["state_code"] = entry["state"]
                        entry["state"] = states.get(entry["state"], "unknown")
                    result.append(entry)
                return result

            error = (
                f"Memory ledger stalled: no grants, starts or releases for {elapsed / 60:.2f} minutes; "
                f"process tree used {cores:.3f} CPU cores. Failing the run; checkpoints are kept for resume."
            )
            report = dict(
                error=error,
                owner_pid=self.pid,
                ledger=str(ledger.path),
                snapshot="lock-free diagnostic; concurrent fields may be sampled at different instants",
                elapsed_seconds=elapsed,
                cpu_cores=cores,
                processes=cpu,
                header=(
                    {}
                    if (hdr := _read_header(ledger, *range(len(_FIELDS)))) is None
                    else {name: hdr[i] for i, name in enumerate(_FIELDS)}
                ),
                tokens=records(_TOKEN, len(ledger.t_id), ledger._layout[3]),
                waiters=records(_WAITER, len(ledger.w_id), ledger._layout[4]),
            )
            path = self.diagnostic_directory / f"memory-stall-{self.pid}-{time.time_ns()}.json"
            data = json.dumps(report, indent=2) + "\n"
            try:
                path.write_text(data)
            except OSError as exc:
                error += f" Diagnostic file unavailable: {exc}."
            write_stderr(error + f"\nMemory-stall diagnostic: {path}\n" + data)
        except Exception as diag_error:
            write_stderr(
                f"Memory ledger stalled; diagnostic dump failed ({type(diag_error).__name__}: {diag_error})\n"
            )
        record = None
        try:
            from .records import _active, record_abrupt_failure

            record = _active()
            if record is not None:
                record._abrupt = True
                record._finished = True
            # Persist the stall failure before signalling workers so an unwinding coordinator cannot
            # clear _ACTIVE, overwrite the record in finish(), or exit during the SIGTERM grace period.
            record_abrupt_failure(error, record=record)
        except Exception as record_error:
            write_stderr(f"Run record not updated ({type(record_error).__name__}: {record_error})\n")
        targets = [row for key, row in processes.items() if key[0] != self.pid]
        write_stderr(
            "Memory-stall shutdown of verified run descendants: " + json.dumps([row["pid"] for row in targets]) + "\n"
        )
        for signum in (signal.SIGTERM, signal.SIGKILL):
            for row in reversed(targets):
                if process_alive(row["pid"], row["started"]):
                    try:
                        os.kill(row["pid"], signum)
                    except OSError:
                        pass
            if signum == signal.SIGTERM:
                time.sleep(1.0)
        os._exit(1)
