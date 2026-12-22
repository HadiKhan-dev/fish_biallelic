"""Shared memory estimates and reservations for reference calibration and painting."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
import threading
import uuid

import numpy as np

from ...engine.cpu import thread_budget
from ...engine.memory import MEMORY_SOFT_FRACTION, current_governor, process_alive
from ...engine.runtime import affinity_cpus, current_settings, memory_pressure
from ...science.painting.parameters import READ_STATE_BATCH_BYTES, READ_STATE_CACHE_BYTES, READ_TABLE_CACHE_BYTES
from ...science.painting.states import PaintingStates


def _decoder_bytes(states: PaintingStates, n_bins: int) -> int:
    """Per-sample working bytes of the scalar chain's estimation and decoding."""
    n_track = states.n_states + int(np.sum(states.anchored))
    return max(
        1, 40 * n_track * n_track * n_bins + 16 * states.n_states * states.n_states * n_bins + 24 * states.n_sites
    )


_HEADROOM_LOCK = threading.Lock()
_LOCAL_RESERVATIONS: dict[str, dict[str, int]] = {}
try:
    _PAGE_SIZE = int(os.sysconf("SC_PAGE_SIZE"))
except (AttributeError, ValueError, OSError):
    _PAGE_SIZE = 4096


def _process_rss_bytes(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/statm", encoding="ascii") as handle:
            parts = handle.read().split()
            return int(parts[1]) * _PAGE_SIZE if len(parts) > 1 else 0
    except (OSError, ValueError, IndexError):
        return 0


def _headroom_ledger_path() -> str | None:
    governor = current_governor()
    handle = getattr(governor, "handle", None) if governor is not None else None
    return f"{handle}.read_headroom" if handle else None


@contextmanager
def _locked_headroom_state():
    """Serialize read-headroom planning and reservation across threads and worker processes."""
    with _HEADROOM_LOCK:
        path = _headroom_ledger_path()
        if path is None:
            entries = dict(_LOCAL_RESERVATIONS)

            def commit_local(updated: dict[str, dict[str, int]]) -> None:
                _LOCAL_RESERVATIONS.clear()
                _LOCAL_RESERVATIONS.update(updated)

            yield entries, commit_local
            return
        fd = None
        locked = False
        try:
            fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
            os.lseek(fd, 0, os.SEEK_SET)
            chunks = []
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
            raw = b"".join(chunks)
            try:
                loaded = json.loads(raw.decode("utf-8")) if raw else {}
                entries = loaded if isinstance(loaded, dict) else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                entries = {}
        except OSError:
            if fd is not None:
                try:
                    if locked:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                finally:
                    os.close(fd)
            entries = dict(_LOCAL_RESERVATIONS)

            def commit_fallback(updated: dict[str, dict[str, int]]) -> None:
                _LOCAL_RESERVATIONS.clear()
                _LOCAL_RESERVATIONS.update(updated)

            yield entries, commit_fallback
            return
        except BaseException:
            if fd is not None:
                try:
                    if locked:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                finally:
                    os.close(fd)
            raise
        try:
            def commit_file(updated: dict[str, dict[str, int]]) -> None:
                payload = json.dumps(updated, separators=(",", ":")).encode("utf-8")
                os.lseek(fd, 0, os.SEEK_SET)
                os.ftruncate(fd, 0)
                view = memoryview(payload)
                while view:
                    written = os.write(fd, view)
                    if written <= 0:
                        raise OSError("short write to read-headroom ledger")
                    view = view[written:]

            yield entries, commit_file
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def _prune_and_summarize(
    entries: dict[str, dict[str, int]], exclude_token: str | None = None
) -> tuple[dict[str, dict[str, int]], int, int, int, bool]:
    """Prune exited PIDs and summarize other active tasks' unmaterialized bytes, total bytes and CPU shares."""
    live: dict[str, dict[str, int]] = {}
    pruned = False
    by_pid: dict[int, list[dict[str, int]]] = {}
    other_cores = 0
    for token, info in entries.items():
        if not isinstance(info, dict):
            pruned = True
            continue
        pid = int(info.get("pid", 0))
        started = int(info.get("started", 0))
        if pid <= 0 or not process_alive(pid, started):
            pruned = True
            continue
        live[token] = info
        if token == exclude_token:
            continue
        by_pid.setdefault(pid, []).append(info)
        other_cores += max(0, int(info.get("cores", 0)))
    pending = 0
    reserved_total = 0
    for pid, group in by_pid.items():
        reserved = sum(max(0, int(item.get("bytes", 0))) for item in group)
        reserved_total += reserved
        baseline = min(max(0, int(item.get("rss", 0))) for item in group)
        current_rss = _process_rss_bytes(pid)
        materialized = max(0, current_rss - baseline) if current_rss > 0 and baseline > 0 else 0
        pending += max(0, reserved - materialized)
    return live, pending, reserved_total, other_cores, pruned


def _compute_headroom(requested: int, pending: int, reserved_total: int, other_cores: int) -> tuple[int, int]:
    """Return (available_headroom_bytes, granted_cores) after accounting for concurrent reservations."""
    pressure = memory_pressure()
    governor = current_governor()
    budget = thread_budget()
    affinity = max(1, int(affinity_cpus()))
    # A23-B2 / A36-10: inside a configured run, divide headroom by configured cores (not full host affinity).
    settings = current_settings()
    if settings is not None and getattr(settings, "cores", None):
        affinity = min(affinity, max(1, int(settings.cores)))
    granted = requested if budget is None else budget.threads()
    my_cores = max(1, min(int(granted), affinity))
    if pressure is None:
        if governor is None:
            # A23-B2: reserve room for both the read-state/table caches and the active batch workspace
            # so pressure-less environments never collapse headroom to 0 when parts >= READ_STATE_CACHE_BYTES.
            fallback = READ_STATE_CACHE_BYTES + READ_STATE_BATCH_BYTES + READ_TABLE_CACHE_BYTES
            return max(0, fallback - reserved_total), my_cores
        used, limit = governor.pressure_sample()
        available = limit - used
    else:
        used, limit, available = pressure
        if governor is not None:
            limit = min(limit, governor.limit)
        # The governor's effective use (MemoryGovernor._sample_pressure): memory_pressure reports no working set
        # without a memory cgroup, where what the host lacks against the limit is the use to keep the reserve from.
        used = max(used, limit - available)
    raw_headroom = min(available, int(MEMORY_SOFT_FRACTION * limit) - used)
    net_headroom = max(0, raw_headroom - pending)
    denom = max(my_cores, affinity - other_cores)
    return max(0, net_headroom * my_cores // denom), my_cores


def _read_headroom(requested: int, *, exclude: str | None = None) -> int:
    """The part of live job headroom available to this task's current CPU share, net of concurrent reservations."""
    with _locked_headroom_state() as (entries, commit):
        live, pending, reserved_total, other_cores, pruned = _prune_and_summarize(entries, exclude_token=exclude)
        if pruned:
            commit(live)
        headroom, _ = _compute_headroom(requested, pending, reserved_total, other_cores)
        return headroom


class _HeadroomLease:
    """Active read-state memory reservation released when a component finishes."""

    def __init__(self) -> None:
        self.token = uuid.uuid4().hex
        self.active = False

    def release(self) -> None:
        if not self.active:
            return
        try:
            with _locked_headroom_state() as (entries, commit):
                live, _, _, _, pruned = _prune_and_summarize(entries)
                removed = live.pop(self.token, None) is not None
                if removed or pruned:
                    commit(live)
        except OSError:
            pass
        finally:
            self.active = False
