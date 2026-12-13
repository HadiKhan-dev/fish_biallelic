"""Small task graphs, admission and invocation receipts through production boundaries."""

import json
import sys
import threading
from pathlib import Path

import pytest

from haplotype_reconstruction.engine import memory, records
from haplotype_reconstruction.engine.cooperation import Deferred
from haplotype_reconstruction.engine.graph import Expansion, RecordKey, ResourceRequest, Task, TaskKey
from haplotype_reconstruction.engine.workers import WorkerReply
from tests.methods.execution._builders import fresh_python, result_of
from tests.methods.execution._worker_tasks import echo


def defer_once(path):
    """A synthetic cooperative task with a single unavailable attempt."""
    marker = Path(path)
    if not marker.exists():
        marker.write_text("deferred\n")
        return Deferred("waiting for the output claim")
    records.record_diagnostic("fixture checkpoint claimed")
    return 21


def test_scheduler_retries_a_deferred_task_before_releasing_its_dependent(tmp_path):
    code = """
        import json
        from haplotype_reconstruction.engine import scheduler
        from haplotype_reconstruction.engine.graph import ResultRef, Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.runtime import start
        from haplotype_reconstruction.engine.cooperation import Deferred
        from tests.methods.execution._worker_tasks import add
        from tests.platform.test_runtime_lifecycle import defer_once

        # Exercise the same retry path without waiting for the production poll interval.
        scheduler.POLL_SECONDS = 0.01
        start(1)
        first = TaskKey("fixture", "first")
        after = TaskKey("fixture", "after")
        tasks = [
            Task(after, add, (ResultRef(first), 13), depends_on=(first,)),
            Task(first, defer_once, ("deferred.txt",)),
        ]
        attempts = []
        def completed(task, reply):
            state = "deferred" if isinstance(reply.value, Deferred) else reply.value
            attempts.append((task.key.unit, state, list(reply.diagnostics)))
        result = run_graph(tasks, cores=1, in_process=False, on_task=completed)
        print("RESULT " + json.dumps({"summed": result[after], "attempts": attempts}))
    """
    result = result_of(fresh_python(code, tmp_path, timeout=15))
    assert result == {
        "summed": 34,
        "attempts": [["first", "deferred", []], ["first", 21, ["fixture checkpoint claimed"]], ["after", 34, []]],
    }


def test_nested_admission_can_finish_at_hard_pressure_and_cancellation_withdraws_the_outer_wait(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (100, 100, 0))
    governor = memory.MemoryGovernor.create(memory_limit=90, diagnostic_directory=tmp_path)
    outer = governor.request(label="running parent", outer=True)
    queued = governor.request(label="cancelled outer work", queued=True, outer=True)
    try:
        assert outer.poll() and not queued.poll()
        assert governor.under_pressure()
        halt = threading.Event()
        halt.set()
        assert not queued.wait(cancel=halt) and queued.closed
        assert governor.statistics()["waiting"] == 0
        with memory.adopted(outer.held):
            nested = governor.request(label="nested cleanup")
            assert nested.parent == outer.id and nested.depth == outer.depth + 1
            assert nested.poll()
            nested.release(measured=1024)
        outer.release(measured=2048)
        peer = memory.MemoryGovernor.attach(governor.handle)
        assert peer.limit == 90 and peer.owner == governor.owner
        stats = peer.statistics()
        assert stats["starts"] == stats["admissions"] == 2 and stats["forced"] == 1
        assert stats["labels"]["nested cleanup"]["measured_max_bytes"] == 1024
        assert stats["labels"]["running parent"]["measured_max_bytes"] == 2048
        assert not stats["labels"]["cancelled outer work"]["measured_tasks"]
    finally:
        queued.release()
        outer.release()
        governor.close()
    assert not Path(governor.handle).exists()


def task_reply(task, value, duration, *, thread_usage=((1, 1.0), (2, 1.0)), wait=0.0):
    return WorkerReply(
        task.key,
        value,
        duration,
        duration,
        1024,
        (),
        threads=(1, 2),
        thread_seconds=thread_usage,
        publish_lock_wait_seconds=wait,
    )


def test_invocation_records_nested_stage_stack_products_and_each_task_attempt(tmp_path, caplog):
    target = tmp_path / "invocation.log"
    task = Task(
        TaskKey("fixture", "parent", "c1"),
        echo,
        (1,),
        resources=ResourceRequest(1, 2, working_set_bytes=128, scratch_bytes=64),
        outputs=(RecordKey("c1", "fixture/target"),),
    )
    child = Task(TaskKey("fixture", "child", "c1"), echo, (1,))
    with records.record_run(tmp_path, "run", target) as run:
        with run.stage("outer", None):
            with run.stage("inner", "c1"):
                assert run.current_contig() == "c1"
                run.publish(force=True)
                view = json.loads(run.path.read_text())
                assert [stage["stage"] for stage in view["active_stages"]] == ["outer", "inner"]
                run.task_finished(task, task_reply(task, Deferred("write claim"), 2.0, thread_usage=()))
                run.task_finished(task, task_reply(task, Expansion((child,), task), 4.0))
                for _ in range(10):
                    run.task_finished(child, task_reply(child, 1, 2.0, wait=2.0))
            assert run.current_contig() is None
            product = {"rows": [9]}
            run.add_product("synthetic", "c1", product)
            product["rows"].append(13)
            run.published({"c1:primary": "a" * 64})
        run.clean_stop()

    loaded = json.loads(run.path.read_text())
    from haplotype_reconstruction.core.release import writer_release

    assert loaded["release"] == writer_release()
    assert loaded["state"] == "clean_stop" and loaded["active_stages"] == []
    assert run.snapshot().document()["state"] == "clean_stop"
    assert loaded["products"] == {"synthetic": {"c1": {"rows": [9]}}}
    assert loaded["published_identities"] == {"c1:primary": "a" * 64}
    inner, outer = loaded["stages"]
    assert (inner["stage"], outer["stage"]) == ("inner", "outer")
    assert outer["inclusive_seconds"] >= inner["inclusive_seconds"] > 0
    assert outer["inclusive_seconds"] == pytest.approx(
        outer["exclusive_seconds"] + inner["inclusive_seconds"], abs=1e-8, rel=0.0
    )  # Same measured intervals accumulated as float64.
    assert sum("checkpoint storage is limiting throughput" in event.message for event in caplog.records) == 1

    data = records.task_summaries(loaded)["fixture"]
    assert loaded["task_count"] == data["tasks"] == 12
    assert (data["completed"], data["deferred"], data["expanded"], data["failures"]) == (10, 1, 1, 0)
    # Durations are literal dyadic values, stored and summed without rounding.
    assert data["wall_seconds"] == 26.0 and data["publish_lock_wait_seconds"] == 20.0
    first, second, *_ = records.record_tasks(run.path)
    assert first["threads_mean"] is None and first["outputs"] == [{"container": "c1", "key": "fixture/target"}]
    assert second["threads_mean"] == 1.5 and second["working_set_bytes"] == 128

    # Compatible earlier release (4.15) is still readable; incompatible release labels are refused.
    import re

    from haplotype_reconstruction.store.container import CheckpointMismatch

    assert records.task_summaries(dict(loaded, release="4.15"))["fixture"]["completed"] == 10
    escaped = re.escape(writer_release())
    for bad in ("4.14.9", "99.0.0"):
        with pytest.raises(CheckpointMismatch, match=rf"re-run with {escaped}"):
            records.task_summaries(dict(loaded, release=bad))


@pytest.mark.parametrize(
    ("error", "state"),
    [
        (RuntimeError("fixture stopped"), "failed"),
        (KeyboardInterrupt("fixture signal"), "interrupted"),
    ],
)
def test_invocation_failure_and_interrupt_keep_task_and_stage_records(tmp_path, error, state):
    key = TaskKey("fixture", "stopped", "c1")
    with pytest.raises(type(error), match="fixture"):
        with records.record_run(tmp_path, "run", tmp_path / "log") as run:
            with run.stage("step", "c1"):
                records.record_task_failure(key, error)
                raise error
    data = json.loads(run.path.read_text())
    assert data["state"] == state and data["stages"][0]["state"] == state
    assert data["error"] == f"{type(error).__name__}: {error}"
    assert records.task_summaries(data)["fixture"]["failures"] == 1
    (failed,) = records.record_tasks(run.path)
    assert failed["state"] == "failed" and "wall_seconds" not in failed
    with run.tasks_path.open("a") as detail:
        detail.write('{"key":')
    assert records.record_tasks(run.path) == [failed]
    with run.tasks_path.open("a") as detail:
        detail.write("\n{}\n")
    with pytest.raises(json.JSONDecodeError):
        records.record_tasks(run.path)


def test_run_log_mirrors_output_and_restores_stdout_after_an_error(tmp_path, capsys):
    path = tmp_path / "run.log"
    original = sys.stdout
    with pytest.raises(ValueError, match="fixture"):
        with records.run_log(path) as log:
            assert sys.stdout is log
            sys.stdout.write("published rows\n")
            records.record_diagnostic("completed one contig")
            raise ValueError("fixture")
    assert sys.stdout is original
    assert capsys.readouterr().out.splitlines() == ["published rows", "completed one contig"]
    assert path.read_text().splitlines() == ["published rows", "completed one contig"]
