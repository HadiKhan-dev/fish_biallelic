"""Lightweight per-test wall/CPU timing plugin for `tests/run_suite.py`.

Active only when `HR_SUITE_TIMING_DIR` is set. Each test process writes one JSONL file containing session start/end
and per-test wall and CPU seconds (process self + reaped descendants via os.times()).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

_DIR = os.environ.get("HR_SUITE_TIMING_DIR")
_WORKER = os.environ.get("PYTEST_XDIST_WORKER", "main")
_outcomes: dict[str, str] = {}
_handle = None


def _proc_cpu() -> float:
    t = os.times()
    return float(t.user + t.system + t.children_user + t.children_system)


def _write(row: dict) -> None:
    global _handle
    if not _DIR:
        return
    if _handle is None:
        os.makedirs(_DIR, exist_ok=True)
        _handle = open(os.path.join(_DIR, f"{_WORKER}_{os.getpid()}.jsonl"), "a", buffering=1)
    _handle.write(json.dumps(row) + "\n")


def pytest_sessionstart(session):
    _write(dict(kind="session_start", worker=_WORKER, t=time.time(), host=os.uname().nodename,
                affinity=len(os.sched_getaffinity(0))))


def pytest_sessionfinish(session, exitstatus):
    global _handle
    _write(dict(kind="session_finish", worker=_WORKER, t=time.time(), exitstatus=int(exitstatus),
                cpu_total=_proc_cpu()))
    if _handle is not None:
        _handle.close()
        _handle = None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    t0, c0 = time.time(), _proc_cpu()
    yield
    t1, c1 = time.time(), _proc_cpu()
    _write(dict(kind="test", nodeid=item.nodeid, worker=_WORKER, t0=t0, t1=t1, wall=t1 - t0,
                cpu=max(0.0, c1 - c0), outcome=_outcomes.pop(item.nodeid, "unknown")))


_RANK = {"passed": 0, "skipped": 1, "failed": 2}


def pytest_runtest_logreport(report):
    previous = _outcomes.get(report.nodeid, "passed")
    _outcomes[report.nodeid] = report.outcome if _RANK.get(report.outcome, 2) > _RANK[previous] else previous


def summarize(timing_dir: Path, cores: int, wall_seconds: float) -> dict:
    """Aggregate worker JSONL files into a summary dict (total tests, CPU, core use, slowest tests)."""
    tests = []
    worker_cpu = 0.0
    worker_count = 0
    main_cpu = 0.0
    main_count = 0
    for path in sorted(timing_dir.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("kind") == "test":
                tests.append(row)
            elif row.get("kind") == "session_finish":
                if row.get("worker") == "main":
                    main_cpu += float(row.get("cpu_total", 0.0))
                    main_count += 1
                else:
                    worker_cpu += float(row.get("cpu_total", 0.0))
                    worker_count += 1
    if worker_count == 0 and main_count > 0:
        # In-process (-n 0) runs execute tests inside the "main" process without xdist workers.
        worker_cpu = main_cpu
        worker_count = main_count
    test_cpu = sum(float(r.get("cpu", 0.0)) for r in tests)
    # Process-total CPU across xdist workers captures import/collection/setup as well as tests; fall back to test_cpu.
    total_cpu = max(worker_cpu, test_cpu)
    core_use = total_cpu / max(1e-6, wall_seconds * max(1, cores))
    slow = sorted(tests, key=lambda r: -float(r.get("wall", 0.0)))
    over_2s = [r for r in slow if float(r.get("wall", 0.0)) > 2.0]
    return dict(
        tests=len(tests),
        workers=worker_count,
        wall_seconds=wall_seconds,
        test_cpu_seconds=test_cpu,
        worker_cpu_seconds=worker_cpu,
        core_use=core_use,
        over_2s=len(over_2s),
        slowest=[(r["nodeid"], round(float(r["wall"]), 3), round(float(r["cpu"]), 3)) for r in slow[:15]],
    )
