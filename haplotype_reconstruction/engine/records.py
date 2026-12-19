"""Record invocation provenance, task resources and failure state atomically.

RunRecorder owns the atomic JSON writer and append-only JSONL task log; TeeOutput
mirrors stdout to the run log. Neither elapsed time, diagnostics nor output paths
enter scientific identities.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import IO, Any

from ..core.digest import jsonable
from ..core.files import atomic_path
from ..core.release import writer_release
from ..store.releases import require_current_release, unsupported_release
from .runtime import affinity_cpus

_LOG = logging.getLogger(__name__)
_SCHEMA = "run-record-v5"
__all__ = [
    "source_record",
    "environment_record",
    "RunRecorder",
    "record_run",
    "record_diagnostic",
    "TeeOutput",
    "run_log",
]

DEPENDENCIES = (
    "numpy",
    "numba",
    "llvmlite",
    "scipy",
    "pandas",
    "cyvcf2",
    "blosc2",
    "matplotlib",
    "networkx",
    "tqdm",
    "openpyxl",
)
_ACTIVE = None
_DIAGNOSTIC_LOCAL = threading.local()


@contextmanager
def capture_diagnostics():
    """Collect a task's small human summaries for its coordinator's run log (thread-local)."""
    previous = getattr(_DIAGNOSTIC_LOCAL, "capture", None)
    messages: list[str] = []
    _DIAGNOSTIC_LOCAL.capture = (os.getpid(), messages)
    try:
        yield messages
    finally:
        _DIAGNOSTIC_LOCAL.capture = previous


def record_diagnostic(message: str) -> None:
    """Emit a stage summary here, or return it with a worker's existing reply."""
    capture = getattr(_DIAGNOSTIC_LOCAL, "capture", None)
    if capture is not None and capture[0] == os.getpid():
        capture[1].append(message)
        return
    _LOG.info("%s", message)


def _git_commit(directory: Path) -> str | None:
    """The checked-out commit of the work tree containing ``directory`` (read from .git, no subprocess)."""
    for parent in (directory, *directory.parents):
        git = parent / ".git"
        if git.is_file():
            text = git.read_text().strip()
            if not text.startswith("gitdir:"):
                return None
            git = (parent / text.split(":", 1)[1].strip()).resolve()
        if not git.is_dir():
            continue
        try:
            head = (git / "HEAD").read_text().strip()
            if not head.startswith("ref:"):
                return head
            reference = head.split(":", 1)[1].strip()
            common = git
            if (git / "commondir").is_file():
                common = (git / (git / "commondir").read_text().strip()).resolve()
            for base in (git, common):
                if (base / reference).is_file():
                    return (base / reference).read_text().strip()
            packed = common / "packed-refs"
            if packed.is_file():
                for line in packed.read_text().splitlines():
                    if line.endswith(" " + reference):
                        return line.split()[0]
        except OSError:
            pass
        return None
    return None


def source_record() -> dict:
    from ..store.identity import PACKAGE_ROOT, source_digest

    return dict(package=str(PACKAGE_ROOT), package_sha256=source_digest(), git_commit=_git_commit(PACKAGE_ROOT.parent))


def environment_record() -> dict:
    versions: dict[str, str | None] = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return dict(
        python=platform.python_version(), platform=platform.platform(), executable=sys.executable, packages=versions
    )


class ThreadUsage:
    """Integrate a task's claimed CPUs between its existing allowance boundaries.

    Claims include CPUs retained by running children. This measures allocation,
    like threads_start/threads_peak, rather than native threads doing useful work.
    The histogram is bounded by the task's CPU ceiling, regardless of its duration.
    """

    def __init__(self, threads: int, *, start: float) -> None:
        self.threads = threads
        self.changed = start
        self.seconds: dict[int, float] = {}
        self.lock = threading.Lock()

    def observe(self, threads: int) -> None:
        with self.lock:
            if threads != self.threads:
                self._close(time.perf_counter())
                self.threads = threads

    def _close(self, now: float) -> None:
        self.seconds[self.threads] = self.seconds.get(self.threads, 0.0) + now - self.changed
        self.changed = now

    def finish(self, stop: float) -> tuple[tuple[int, float], ...]:
        with self.lock:
            self._close(stop)
            return tuple(sorted(self.seconds.items()))


def task_log_path(record: Path) -> Path:
    """The append-only task log beside a run record."""
    return record.with_suffix(".tasks.jsonl")


def _require_schema(data: dict, source: Any) -> dict:
    require_current_release(data, source)
    if data.get("schema") != _SCHEMA:
        raise unsupported_release(source, data.get("release"))
    return data


def _task_key_dict(key: Any) -> dict[str, str]:
    return {"stage": key.stage, "unit": key.unit, "scope": key.scope, "round": key.round}


def record_tasks(record: Path, data: dict | None = None) -> list[dict]:
    """Read detailed tasks from this release's retained JSONL log.

    A partly written final line from a running or interrupted invocation is skipped.
    Status uses task_summaries instead and never opens this log.
    """
    data = _require_schema(json.loads(record.read_text()) if data is None else data, record)
    try:
        lines = task_log_path(record).read_text().splitlines()
    except FileNotFoundError:
        return []  # A current invocation creates its task log only on its first task.
    rows = []
    for number, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if number != len(lines) - 1:
                raise
    return rows


def _add_task_summary(summaries: dict, entry: dict) -> None:
    """Per-stage attempt resources, with successful calls and deferrals counted separately."""
    row = summaries.setdefault(
        entry["key"]["stage"],
        dict(tasks=0, wall_seconds=0.0, cpu_seconds=0.0, publish_lock_wait_seconds=0.0,
             publish_fsync_seconds=0.0, peak_bytes=None, threads_start=0, threads_peak=0,
             failures=0, deferred=0, completed=0, expanded=0),
    )
    row["tasks"] += 1
    state = entry.get("state")
    row["failures" if state == "failed" else state if state in ("deferred", "expanded") else "completed"] += 1
    for name in ("wall_seconds", "cpu_seconds", "publish_lock_wait_seconds", "publish_fsync_seconds"):
        value = entry.get(name)
        if value is not None:
            row[name] += value
    for name in ("peak_bytes", "threads_start", "threads_peak"):
        value = entry.get(name)
        if value is not None:
            row[name] = value if row[name] is None else max(row[name], value)


def task_summaries(data: dict) -> dict[str, dict]:
    """Read this release's bounded per-stage aggregates without opening task detail."""
    return _require_schema(data, "invocation record")["task_summaries"]


class _AbruptAbort(Exception):
    """Internal signal to abort an in-flight atomic_path write when abrupt failure takes over."""


class RunRecorder:
    """The run record of one invocation (see the module docstring).

    Task detail stays in the append-only ``*.tasks.jsonl`` log after completion.
    The main record retains only per-stage resource aggregates and is rewritten at
    most every ``PUBLISH_SECONDS`` (a timer writes the last change of a burst).
    Both accumulation and task-log append cost a constant amount per task; status
    never reads the task log.
    """

    PUBLISH_SECONDS = 5.0
    PUBLISH_WAIT_WINDOW = 32  # most recent task attempts per contig
    PUBLISH_WAIT_MIN_TASKS = 8  # avoid warning on a single short task

    def __init__(
        self, output, command: str, log, *, config: dict | None = None, checkpoints=None, source_descriptor: Any = None
    ):
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
        self.path = Path(output) / "run_records" / f"{stamp}_{os.getpid()}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tasks_path = task_log_path(self.path)
        self._tasks_log: IO[str] | None = None
        self._published_at: float | None = None
        self._dirty = True
        self._timer: threading.Timer | None = None
        self._finished = False
        self._abrupt = False
        self.pid, self.start = (os.getpid(), time.monotonic())
        self.lock = threading.RLock()
        self.checkpoints = None if checkpoints is None else str(checkpoints)
        self._clean_stop = False
        self._publish_windows: dict[str, deque[tuple[float, float]]] = {}
        self._publish_warned: set[str] = set()
        self.data = dict(
            schema=_SCHEMA,
            release=writer_release(),
            command=command,
            state="running",
            started_utc=datetime.now(UTC).isoformat(),
            pid=self.pid,
            host=platform.node(),
            log=str(log),
            argv=sys.argv,
            cpu_affinity=affinity_cpus(),
            config=jsonable(config or {}),
            source_descriptor=jsonable(source_descriptor),
            source=source_record(),
            environment=environment_record(),
        )
        from ..store.protocol import NumericalPolicy

        self.data["numerical_policy"] = jsonable(NumericalPolicy.current())
        self.data["task_count"] = 0
        self.data["task_summaries"] = {}
        self.data["published_identities"] = {}
        from .memory import current_governor

        governor = current_governor()

        if governor is not None:
            _LOG.info(f"[memory] {governor.describe()}")
        self.publish(force=True)

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def publish(self, *, force: bool = False):
        """Rewrite the main record: at once when forced, otherwise at most every PUBLISH_SECONDS."""
        with self.lock:
            if self._abrupt:
                return
            if self._finished and not force:
                return
            if not force and not self._dirty and self._published_at is not None:
                return
            now = time.monotonic()
            wait = 0.0 if force or self._published_at is None else self._published_at + self.PUBLISH_SECONDS - now
            if wait > 0:
                if self._timer is None:
                    self._timer = threading.Timer(wait, self._publish_due)
                    self._timer.args = (self._timer,)
                    self._timer.daemon = True
                    self._timer.start()
                return
            self._cancel_timer()
            if not self._finished:
                from .memory import memory_statistics

                stats = memory_statistics()
                if stats is not None:
                    self.data["memory"] = stats
            self.data["updated_utc"] = datetime.now(UTC).isoformat()
            self.data["wall_seconds"] = now - self.start
            document = dict(self.data, task_log=self.tasks_path.name)
            encoded = json.dumps(document, indent=2) if force else json.dumps(document, separators=(",", ":"))
            try:
                with atomic_path(self.path) as temporary:
                    temporary.write_text(encoded + "\n")
                    if self._abrupt:
                        raise _AbruptAbort
            except _AbruptAbort:
                return
            self._published_at = now
            self._dirty = False

    def _publish_due(self, timer: threading.Timer) -> None:
        with self.lock:
            if self._timer is not timer or self._finished or self._abrupt:
                return  # cancelled or finished while it waited for the lock
            self._timer = None
            self.publish()

    def clean_stop(self) -> None:
        """Mark a successful workflow stop; record_run finalizes it exactly once."""
        self._clean_stop = True

    def finish(self, error=None, *, clean_stop: bool = False):
        from .runtime import RunInterrupted

        with self.lock:
            self._finished = True
            self._cancel_timer()
            if self._abrupt:
                if self._tasks_log is not None:
                    self._tasks_log.close()
                    self._tasks_log = None
                return
            if isinstance(error, (KeyboardInterrupt, RunInterrupted)):
                self.data["state"] = "interrupted"
            elif error is not None:
                self.data["state"] = "failed"
            else:
                self.data["state"] = "clean_stop" if clean_stop else "complete"
            self.data["finished_utc"] = datetime.now(UTC).isoformat()
            if error is not None:
                self.data["error"] = f"{type(error).__name__}: {error}"
            self._record_memory()
            if self._tasks_log is not None:
                self._tasks_log.close()
                self._tasks_log = None
            self.publish(force=True)

    def task_finished(self, task, reply) -> None:
        """Scheduler attempt callback, including deferrals; appends one resource-bearing task-log line.

        ``finished_seconds`` is when the coordinator received the reply, in seconds since the run started; with
        ``wall_seconds`` it places the task on the run's timeline (where wall time goes, stage by stage)."""
        from .cooperation import Deferred
        from .graph import Expansion

        with self.lock:
            thread_seconds: list[tuple[int, float]] = []
            observed = weighted = one_seconds = 0.0
            for threads, seconds in reply.thread_seconds:
                t, s = int(threads), float(seconds)
                thread_seconds.append((t, s))
                observed += s
                weighted += t * s
                if t == 1:
                    one_seconds = s
            entry = dict(
                key=_task_key_dict(task.key),
                state=(
                    "deferred" if isinstance(reply.value, Deferred)
                    else "expanded" if isinstance(reply.value, Expansion) else "complete"
                ),
                finished_seconds=round(time.monotonic() - self.start, 3),
                wall_seconds=float(reply.wall_seconds),
                cpu_seconds=float(reply.cpu_seconds),
                publish_lock_wait_seconds=float(reply.publish_lock_wait_seconds),
                publish_fsync_seconds=float(reply.publish_fsync_seconds),
                threads_start=int(reply.threads[0]),
                threads_peak=int(reply.threads[1]),
                thread_seconds=thread_seconds,
                threads_mean=weighted / observed if observed else None,
                threads_one_seconds=one_seconds if observed else None,
                peak_bytes=None if reply.peak_bytes is None else int(reply.peak_bytes),
                working_set_bytes=int(task.resources.working_set_bytes),
                scratch_bytes=int(task.resources.scratch_bytes),
                outputs=[{"container": key.container, "key": key.key} for key in task.outputs],
                retired=bool(reply.retire),
            )
            self._append_task(entry)
            self._publish_progress(task.key.scope, entry)
        self.publish()

    def _publish_progress(self, contig: str, entry: dict) -> None:
        """Warn once per invocation/contig when recent task attempts mostly waited to publish."""
        if contig == "run" or contig in self._publish_warned:
            return
        window = self._publish_windows.setdefault(contig, deque(maxlen=self.PUBLISH_WAIT_WINDOW))
        window.append((entry["wall_seconds"], entry["publish_lock_wait_seconds"]))
        wall, wait = map(sum, zip(*window, strict=True))
        if len(window) >= self.PUBLISH_WAIT_MIN_TASKS and wall > 0.0 and wait > 0.5 * wall:
            self._publish_warned.add(contig)
            del self._publish_windows[contig]
            _LOG.warning(
                "[progress] %s: checkpoint publish lock wait %.1fs / %.1fs task wall time "
                "(%.0f%% over %d tasks); checkpoint storage is limiting throughput",
                contig, wait, wall, 100 * wait / wall, len(window),
            )

    def _append_task(self, entry: dict) -> None:
        if self._tasks_log is None:
            self._tasks_log = self.tasks_path.open("a", buffering=1)
        self._tasks_log.write(json.dumps(entry, separators=(",", ":")) + "\n")
        self.data["task_count"] += 1
        _add_task_summary(self.data["task_summaries"], entry)
        self._dirty = True

    def task_failed(self, key, error: BaseException) -> None:
        """Record an attributed scheduler failure; no resource measurement is invented."""
        lock_wait = getattr(error, "publish_lock_wait_seconds", None)
        fsync = getattr(error, "publish_fsync_seconds", None)
        with self.lock:
            self._append_task(dict(
                key=_task_key_dict(key), state="failed", error=f"{type(error).__name__}: {error}",
                publish_lock_wait_seconds=None if lock_wait is None else float(lock_wait),
                publish_fsync_seconds=None if fsync is None else float(fsync),
            ))
        self.publish()

    def published(self, identities: dict[str, str]) -> None:
        with self.lock:
            target = self.data["published_identities"]
            if any(target.get(key) != value for key, value in identities.items()):
                target.update(identities)
                self._dirty = True
            else:
                return
        self.publish()

    def _record_memory(self):
        """The memory governor's pacing statistics (engine.scheduler), also printed to the log."""
        from .memory import current_governor

        governor = current_governor()

        if governor is None:
            return
        self.data["memory"] = governor.statistics()
        for line in governor.summary_lines():
            _LOG.info(line)


@contextmanager
def record_run(
    output, command: str, log, *, config: dict | None = None, checkpoints=None, source_descriptor: Any = None
):
    """Make a RunRecord the active record of this process for the duration of a command."""
    global _ACTIVE
    previous = _ACTIVE
    record = RunRecorder(
        output, command, log, config=config, checkpoints=checkpoints, source_descriptor=source_descriptor
    )
    _ACTIVE = record
    from .runtime import signal_boundary

    try:
        with signal_boundary(lambda: None):
            yield record
    except BaseException as error:
        record.finish(error)
        raise
    else:
        record.finish(clean_stop=record._clean_stop)
    finally:
        _ACTIVE = previous


def _active():
    record = _ACTIVE
    return record if record is not None and record.pid == os.getpid() else None


def record_abrupt_failure(message: str, *, record: RunRecorder | None = None) -> None:
    """Mark this process's run record failed just before a hard exit, with bounded lock wait.

    ``finish`` waits unboundedly on the record lock and the memory ledger, which a stalled run may never release.
    Setting ``_abrupt`` turns away any in-flight or later publication (including ``finish``); acquiring ``record.lock``
    with a short timeout lets any non-stuck in-flight publication settle before rewriting the last published document.
    """
    if record is None:
        record = _active()
    if record is None or record.pid != os.getpid():
        return
    record._abrupt = True
    record._finished = True
    acquired = record.lock.acquire(timeout=0.2)
    try:
        timer = record._timer
        if timer is not None:
            timer.cancel()
            if acquired:
                record._timer = None
        document = json.loads(record.path.read_text())
        now = datetime.now(UTC).isoformat()
        document.update(
            state="failed", error=message, finished_utc=now, updated_utc=now, wall_seconds=time.monotonic() - record.start
        )
        with atomic_path(record.path) as temporary:
            temporary.write_text(json.dumps(document, indent=2) + "\n")
    finally:
        if acquired:
            record.lock.release()


def record_task_failure(key, error: BaseException) -> None:
    """Attach a known failed task to the coordinator's operational record."""
    record = _active()
    if record is not None:
        record.task_failed(key, error)


class TeeOutput:
    """Mirror writes to the original stream and a line-buffered log, proxying other stream attributes."""

    def __init__(self, log_path, original):
        object.__setattr__(self, "_log_file", open(log_path, "a", buffering=1))
        object.__setattr__(self, "_original", original)

    def write(self, message):
        written = self._original.write(message)
        try:
            self._log_file.write(message)
        except (ValueError, OSError):
            pass
        return len(message) if written is None else written

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        self._original.flush()
        try:
            self._log_file.flush()
        except (ValueError, OSError):
            pass

    def close(self):
        self._log_file.close()

    def __getattr__(self, name):
        return getattr(self._original, name)


@contextmanager
def run_log(log_path):
    """Mirror stdout into ``log_path`` (appending) and restore it on exit, also on failure."""
    original = sys.stdout
    stream = TeeOutput(log_path, original)
    sys.stdout = stream
    logger = logging.getLogger("haplotype_reconstruction.engine")
    handler = logging.StreamHandler(stream)
    previous_level, previous_propagation = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(previous_level)
        logger.propagate = previous_propagation
        sys.stdout = original
        stream.flush()
        stream.close()
