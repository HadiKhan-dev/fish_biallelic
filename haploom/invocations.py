"""Operational history in the output directory, independent of scientific records."""

import json
import os
import platform
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, process_time, thread_time
from uuid import uuid4

from .resources import _process_bytes

_HEARTBEAT = 600  # seconds between automatic progress records
_SAMPLE = 1  # minimum seconds between observations of a live process tree


def latest(root) -> dict | None:
    """Read only the most recently published summary, even during another attempt."""
    try:
        return json.loads((Path(root) / "logs" / "latest.json").read_bytes())
    except FileNotFoundError:
        return None


def _utc():
    return datetime.now(UTC).isoformat()


def _tree():
    """CPU of descendants and sampled resident bytes of the whole process tree.

    Each live parent holds the ticks of children it has already waited for.
    Read it before enumerating its live children. A concurrent exit can lose
    ticks for one sample. A later sample recovers them from the parent.
    """
    root = os.getpid()
    ticks = memory = 0
    pending, seen = [root], set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        directory = Path(f"/proc/{pid}")
        try:
            fields = (directory / "stat").read_bytes().rsplit(b")", 1)[1].split()
            # Include utime and stime only for descendants, cutime and cstime for all.
            ticks += sum(map(int, fields[13 if pid == root else 11:15]))
            memory += _process_bytes(pid)
            for children in (directory / "task").glob("*/children"):
                try:
                    pending.extend(map(int, children.read_bytes().split()))
                except (FileNotFoundError, ProcessLookupError):
                    pass  # A worker thread finished.
        except (FileNotFoundError, ProcessLookupError):
            if pid == root:
                raise
    return ticks / os.sysconf("SC_CLK_TCK"), memory


class _Attempt:
    def __init__(self, stream, command, budget):
        self.stream, self.budget = stream, budget
        self.file = Path(stream.name)
        self.lock = Lock()
        self.stop = Event()
        self.start, self.cpu = monotonic(), process_time()
        self.probe_cpu, self.probes = budget.monitor_cpu_seconds, budget.monitor_samples
        self.children = None
        self.usage = dict(sampled_peak_bytes=0, sampled_peak_claims=0, sampler_cpu_seconds=0.)
        self._sample()
        self.summary = dict(
            format=1, attempt=self.file.stem, command=command, log=self.file.name, host=platform.node(),
            pid=os.getpid(), started=_utc(), state="running", events=0, stages={}, usage=self.usage, error=None,
            grant=dict(cpus=budget.cpus, memory_bytes=budget.memory_bytes, resident_bytes=budget.resident_bytes,
                       affinity=len(os.sched_getaffinity(0))),
        )
        self.result = {}
        self.state = "complete"
        self.observer_error = None
        self.next_update = self.start

    def _append(self, kind, **fields):
        row = dict(kind=kind, elapsed_seconds=monotonic() - self.start, **fields)
        self.stream.write(json.dumps(row, default=str, allow_nan=False, separators=(",", ":")) + "\n")

    def _sample(self, reading=None):
        if reading is None:
            reading = thread_time(), _tree()
        began, (children, memory) = reading
        claims = self.budget.snapshot()
        wall = monotonic() - self.start
        own = process_time() - self.cpu
        if self.children is None:
            self.children = children
        other = max(0., children - self.children)
        if self.budget.monitor_samples > self.probes:
            memory = max(memory, self.budget.process_bytes)
        self.usage.update(
            wall_seconds=wall, process_cpu_seconds=own, descendant_cpu_seconds=other,
            busy_cores=(own + other) / wall, claimed_cpus=claims.cpus, reserved_bytes=claims.reserved_bytes,
            sampled_peak_claims=max(self.usage["sampled_peak_claims"], claims.cpus),
            sampled_peak_bytes=max(self.usage["sampled_peak_bytes"], memory),
            monitor_cpu_seconds=self.budget.monitor_cpu_seconds - self.probe_cpu,
            monitor_samples=self.budget.monitor_samples - self.probes,
        )
        cost = thread_time() - began
        self.usage["sampler_cpu_seconds"] += cost
        return cost

    def _publish(self, kind=None, **details):
        versions = {"python": platform.python_version()}
        for name in ("haploom", "numpy", "scipy", "numba", "llvmlite", "cyvcf2", "blosc2"):
            if name in sys.modules:
                versions[name] = getattr(sys.modules[name], "__version__", "development")
        self.summary.update(versions=versions, updated=_utc())
        if kind is not None:
            self._append(kind, **details, **self.summary)
        # Concurrent commands have independent logs. Rename only a complete
        # summary, using an attempt-specific sibling on the same filesystem.
        temp = self.file.with_suffix(".tmp")
        temp.write_text(json.dumps(self.summary, allow_nan=False), encoding="utf-8")
        os.replace(temp, self.file.with_name("latest.json"))
        self.next_update = monotonic() + 5

    def event(self, stage, **fields):
        """Append one task or publication. Keep contig-specific detail in the log."""
        with self.lock:
            self._append("event", stage=stage, **fields)
            self.summary["events"] += 1
            row = self.summary["stages"].setdefault(stage, dict(events=0, states={}))
            row["events"] += 1
            state = fields.get("state", "complete")
            row["states"][state] = row["states"].get(state, 0) + 1
            for key in ("wall_seconds", "cpu_seconds", "lock_wait_seconds", "fsync_seconds"):
                if fields.get(key) is not None:
                    row[key] = row.get(key, 0.) + fields[key]
            for key in ("peak_bytes", "scratch_bytes", "threads"):
                if fields.get(key) is not None:
                    row[key] = max(row.get(key, 0), fields[key])
            if row["events"] == 1 or monotonic() >= self.next_update:
                self._publish()

    def finish(self, state, **fields):
        """Declare a successful outcome. An exception before context exit takes precedence."""
        if state not in ("complete", "stopped"):
            raise ValueError("expected complete or stopped")
        self.state, self.result = state, fields

    def observe(self, profile):
        heartbeat = self.start + _HEARTBEAT
        delay = _SAMPLE
        try:
            while not self.stop.wait(delay):
                # Reading a large process tree can be slow. No report
                # lock or publication stream is needed for that walk.
                reading = thread_time(), _tree()
                with self.lock:
                    if self.stop.is_set():
                        return
                    # Bound monitoring to about 2% of one CPU on large process trees.
                    delay = max(_SAMPLE, 49 * self._sample(reading))
                    if monotonic() >= heartbeat:
                        self._publish("heartbeat")
                        heartbeat = monotonic() + _HEARTBEAT
                    elif profile:
                        self._append("sample", usage=self.usage)
        except Exception as error:
            self.observer_error = error

    def close(self, observer, failure):
        self.stop.set()
        observer.join(timeout=5)
        if observer.is_alive():
            if self.lock.locked():
                # A writer still using the log cannot be detached safely.
                raise TimeoutError("invocation log publication did not finish")
            self.observer_error = TimeoutError("slow monitor, retained the last complete sample")
        else:
            try:
                self._sample()
            except Exception as error:
                self.observer_error = error
        if failure is not None:
            self.state = "interrupted" if isinstance(failure, (KeyboardInterrupt, InterruptedError)) else "failed"
            self.summary["error"] = f"{type(failure).__name__}: {failure}"[:1024]
            self.result = {}
        if self.observer_error is not None:
            self.summary["monitor_warning"] = str(self.observer_error)[:1024]
        self.summary.update(state=self.state, finished=_utc())
        self._publish("finish", result=self.result)


@contextmanager
def invocation(root, command, budget, *, options=None):
    """Log one command under root/logs and always propagate command errors.

    Pass effective settings and source identities in options. One process
    and all its descendants are measured together, including concurrent
    in-process work. Peak values are sampled. A hard kill can leave the
    last published state running. No record asserts continued liveness.
    """
    directory = Path(root) / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid4().hex}.jsonl"
    with path.open("x", encoding="utf-8", buffering=1) as stream:
        note = _Attempt(stream, command, budget)
        policy = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
                  "NUMBA_THREADING_LAYER", "NUMBA_DISABLE_INTEL_SVML", "OMP_WAIT_POLICY")
        note._publish("start", options=options, numerical={k: os.environ[k] for k in policy if k in os.environ})
        profile = isinstance(options, dict) and options.get("profile")
        observer = Thread(target=note.observe, args=(profile,), daemon=True)
        observer.start()
        try:
            yield note
        except BaseException as error:
            try:
                note.close(observer, error)
            except Exception as secondary:
                error.add_note(f"could not finish invocation record: {secondary}")
            raise
        else:
            note.close(observer, None)
