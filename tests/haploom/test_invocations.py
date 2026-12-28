"""Compact status, independent attempts and measured execution receipts."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

import pytest

from haploom import invocations
from haploom.invocations import invocation, latest
from haploom.resources import NodeBudget, _workload


def _budget():
    return NodeBudget(1, 2 << 30, resident_bytes=128 << 20, pending_bytes=0, monitor_processes=True)


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_stopped_receipt_is_bounded_without_detail_or_source(tmp_path):
    assert latest(tmp_path) is None
    assert not list(tmp_path.iterdir())
    source = tmp_path / "input.bcf"
    options = dict(source=source, contigs=list(range(500)))
    budget = _budget()
    with invocation(tmp_path, "evidence", budget, options=options) as note:
        assert latest(tmp_path)["state"] == "running"
        for i in range(500):
            note.event("evidence", state="published", contig=f"x-{i}", sites=i + 1,
                       identity=f"input-{i}", cpu_seconds=0.2, threads=1)
        note.event("evidence", state="deferred", contig="y", lock_wait_seconds=0.1)
        note.finish("stopped", reason="subset")
    summary = latest(tmp_path)
    assert summary["state"] == "stopped" and summary["events"] == 501
    assert summary["command"] == "evidence" and summary["grant"]["cpus"] == 1
    assert summary["versions"]["python"] and summary["host"]
    assert summary["started"] <= summary["updated"] and summary["finished"] <= summary["updated"]
    stage = summary["stages"]["evidence"]
    assert stage["events"] == 501 and stage["states"] == {"published": 500, "deferred": 1}
    # Repeated binary sums can round, but a missing event changes a tenth of a second or more.
    assert (stage["cpu_seconds"], stage["lock_wait_seconds"]) == pytest.approx((100, .1), rel=1e-9, abs=1e-10)
    assert stage["threads"] == 1
    assert len(json.dumps(summary)) < 4096
    log = tmp_path / "logs" / summary["log"]
    rows = _rows(log)
    assert len(rows) == 503 and rows[0]["kind"] == "start"
    assert rows[0]["options"]["source"] == str(source) and rows[0]["options"]["contigs"] == options["contigs"]
    assert rows[500]["identity"] == "input-499" and rows[500]["sites"] == 500
    assert rows[-1]["result"] == {"reason": "subset"}
    # A portable status copy has only the summary. All fields are stored and read back unchanged.
    view = tmp_path / "status-only" / "logs"
    view.mkdir(parents=True)
    (view / "latest.json").write_bytes((tmp_path / "logs" / "latest.json").read_bytes())
    assert latest(view.parent) == summary


@pytest.mark.parametrize("failure,state", [(OSError("write"), "failed"), (KeyboardInterrupt(), "interrupted")])
def test_exception_takes_precedence_and_propagates(tmp_path, failure, state):
    budget = _budget()
    with pytest.raises(type(failure)) as caught:
        with invocation(tmp_path, "run", budget) as note:
            note.finish("complete", contigs=["a"])
            raise failure
    assert caught.value is failure
    data = latest(tmp_path)
    assert data["state"] == state and type(failure).__name__ in data["error"]
    row = _rows(tmp_path / "logs" / data["log"])[-1]
    assert row["state"] == state and row["result"] == {}
    with invocation(tmp_path, "resume", budget):
        pass
    assert latest(tmp_path)["state"] == "complete"
    assert len(list((tmp_path / "logs").glob("*.jsonl"))) == 2


def test_concurrent_attempts_keep_separate_logs_and_publish_whole_summaries(tmp_path):
    both = Barrier(2, timeout=5)
    budget = _budget()

    def run(name):
        with invocation(tmp_path, name, budget) as note:
            both.wait()
            note.event("read", contig=name)
            assert latest(tmp_path)["command"] in ("x", "y")
            both.wait()
        return name

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(run, ["x", "y"], timeout=10)) == ["x", "y"]
    logs = list((tmp_path / "logs").glob("*.jsonl"))
    assert len(logs) == 2 and latest(tmp_path)["state"] == "complete"
    for log in logs:
        start, event, finish = _rows(log)
        assert start["attempt"] == finish["attempt"] == log.stem
        assert start["command"] == event["contig"] == finish["command"]


def test_idle_heartbeat_and_live_claim_do_not_invent_cpu_time(tmp_path, monkeypatch):
    monkeypatch.setattr(invocations, "_SAMPLE", .01)
    monkeypatch.setattr(invocations, "_HEARTBEAT", .05)
    write = invocations._Attempt._append
    seen = Event()

    def record(self, kind, **fields):
        write(self, kind, **fields)
        if kind == "heartbeat" and fields["usage"]["claimed_cpus"] == 1:
            seen.set()

    monkeypatch.setattr(invocations._Attempt, "_append", record)
    budget = _budget()
    with invocation(tmp_path, "run", budget, options={"profile": True}):
        with _workload(budget, 1, budget.capacity, 5) as client, client.setup():
            assert seen.wait(5)
            example = Path(__file__).resolve().parents[2] / "docs/examples/transmission.json"
            subprocess.run([sys.executable, "-m", "haploom", "transmission", example],
                           check=True, capture_output=True, timeout=10)
    summary = latest(tmp_path)
    rows = _rows(tmp_path / "logs" / summary["log"])
    assert "heartbeat" in {r["kind"] for r in rows}
    assert summary["events"] == 0
    usage = summary["usage"]
    assert usage["claimed_cpus"] == 0 and usage["sampled_peak_claims"] == 1
    assert usage["monitor_samples"] >= 1 and usage["sampled_peak_bytes"] > 0
    assert usage["descendant_cpu_seconds"] > 0 and usage["process_cpu_seconds"] > 0
    assert usage["sampler_cpu_seconds"] > 0 and usage["monitor_cpu_seconds"] > 0
    # Only final arithmetic can round. Claimed slots must never contribute here.
    cpu = usage["process_cpu_seconds"] + usage["descendant_cpu_seconds"]
    assert usage["busy_cores"] * usage["wall_seconds"] == pytest.approx(cpu, rel=1e-9, abs=1e-10)
