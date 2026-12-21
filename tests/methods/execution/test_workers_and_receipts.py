"""Process graph, cache, and run-record behaviour through the engine entry points."""

import json
import os
from pathlib import Path

import pytest

from haplotype_reconstruction.engine import kernels, memory, records
from haplotype_reconstruction.engine.graph import Task, TaskKey
from haplotype_reconstruction.engine.lanes import minimum_teams, partition_chains
from haplotype_reconstruction.engine.workers import WorkerReply
from tests.methods.execution._builders import fresh_python, result_of
from tests.methods.execution._worker_tasks import echo


@pytest.mark.method_unit("eng-21")
@pytest.mark.parametrize(("target", "message"), [
    ("exception", "planted task failure"),
    ("exit", "exited unexpectedly"),
])
def test_process_failures_propagate_and_preserve_a_finished_checkpoint(tmp_path, target, message):
    code = """
        import sys
        from haplotype_reconstruction.engine.graph import Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.runtime import start
        from tests.methods.execution._worker_tasks import abort_process, fail_with, write_checkpoint_record

        start(2)
        done, broken = TaskKey("fixture", "completed"), TaskKey("fixture", "failed")
        first = Task(done, write_checkpoint_record, ("fixture.ckpt", "prior-output", {"count": 4}))
        function, value = (abort_process, 0) if sys.argv[1] == "exit" else (fail_with, "planted task failure")
        second = Task(broken, function, (value,), depends_on=(done,))
        run_graph((second, first), cores=2, in_process=False)
    """
    finished = fresh_python(code, tmp_path, target, timeout=15, check=False)
    assert finished.returncode != 0
    assert message in finished.stderr, finished.stderr

    from haplotype_reconstruction.store.container import CheckpointFile

    file = CheckpointFile(tmp_path / "fixture.ckpt", name="c1", kind="contig")
    assert file.get("prior-output") == {"count": 4}


@pytest.mark.method_unit("eng-22")
@pytest.mark.parametrize("dynamic", [False, True])
def test_chromosome_lanes_keep_their_own_resident_caches_and_keyed_outputs(tmp_path, dynamic):
    code = """
        import json
        import sys
        from haplotype_reconstruction.engine.graph import Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.lanes import ChainPlan
        from haplotype_reconstruction.engine.runtime import start
        from tests.methods.execution._worker_tasks import load_cached, load_cached_concurrently

        # This tests cache retention with two simultaneous workers. The memory
        # governor counts the entire Slurm job, including other pytest workers.
        # Use the actual allocation here. A separate test covers memory pressure.
        start(2)
        tasks, chains = [], []
        for order, contig in enumerate(("c1", "c2"), start=1):
            first, second = TaskKey("demo", "initial", contig), TaskKey("demo", "next", contig)
            other = "c2" if contig == "c1" else "c1"
            tasks.extend((Task(first, load_cached_concurrently, (contig + ":read", contig, other), affinity=contig),
                          Task(second, load_cached, (contig + ":read", "would-reload"), affinity=contig,
                               depends_on=(first,))))
            chains.append(ChainPlan(contig, order, (first, second)))
        results = run_graph(tuple(reversed(tasks)), chains=chains, cores=2, in_process=False,
                            contig_lanes=2, max_workers=2, dynamic=sys.argv[1] == "dynamic")
        print("RESULT " + json.dumps({key.scope + ":" + key.unit: value for key, value in results.items()}))
    """
    mode = "dynamic" if dynamic else "static"
    tested = result_of(fresh_python(code, tmp_path, mode, timeout=20))
    for contig in ("c1", "c2"):
        pid, cached = tested[f"{contig}:initial"]
        assert cached == [pid, contig]
        assert tested[f"{contig}:next"] == [pid, cached]
    assert tested["c1:initial"][0] != tested["c2:initial"][0]


@pytest.mark.method_unit("eng-23")
def test_contig_weights_protect_a_critical_unit_within_its_useful_width_and_lane_budget():
    assert partition_chains([8, 3, 3, 2, 2], 2) == ((0, 4), (1, 2, 3))
    # Costs 40 and 20 are critical on eight CPUs and at least twice the upper median.
    assert minimum_teams([40, 20, 5, 5, 5, 5, 5], [32, 3, 20, 20, 20, 20, 20], 8) == (4, 3, 1, 1, 1, 1, 1)
    assert minimum_teams([40, 4, 4], [32, 8, 8], 40) == (16, 1, 1)
    assert minimum_teams([40, 4, 4], [1, 8, 8], 40) == (1, 1, 1)


@pytest.mark.method_unit("eng-24")
def test_expanded_workers_read_one_immutable_bundle_and_the_gather_releases_it(tmp_path):
    code = """
        import json
        import numpy as np
        from haplotype_reconstruction.core.immutable import declare_immutable
        from haplotype_reconstruction.engine.graph import Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.runtime import start
        from tests.methods.execution._worker_tasks import expand_with_shared_value

        start(2)
        array = declare_immutable(np.asfortranarray(np.arange(8192, dtype=np.int32).reshape(128, 64)))
        key = TaskKey("fixture", "shared", "c1")
        result = run_graph((Task(key, expand_with_shared_value, (array, "fixture", 2, "c1"), affinity="c1"),),
                           cores=2, in_process=False)
        print("RESULT " + json.dumps(result[key]))
    """
    results = result_of(fresh_python(code, tmp_path, timeout=20))
    assert len(results) == 2
    for view in results:
        assert view["shape"] == [128, 64]
        assert view["dtype"] == "<i4"
        assert not view["writeable"] and not view["mutated"]
        assert view["f_contiguous"]
        assert view["sum"] == 8192 * 8191 // 2  # Integer sum is represented exactly.


@pytest.mark.method_unit("eng-25")
def test_pressure_waits_for_queued_work_but_admits_a_drain_with_only_resident_state(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (100, 100, 0))
    governor = memory.MemoryGovernor.create(diagnostic_directory=tmp_path)
    first = governor.request(label="first", queued=True, outer=True)
    second = governor.request(label="second", queued=True, outer=True)
    try:
        assert first.poll()
        assert not second.poll()
        assert governor.statistics()["waiting"] == 1
        governor.start(first.id)
        assert not second.poll()
        governor.rest(first.id)
        assert second.poll()
        stats = governor.statistics()
        assert stats["admissions"] == stats["forced"] == 2 and stats["waiting"] == 0
    finally:
        second.release()
        first.release()
        governor.close()
    assert not Path(governor.handle).exists()


@pytest.mark.method_unit("eng-26")
def test_watchdog_requests_recovery_before_failing_a_stalled_admission(tmp_path):
    code = """
        import time
        from pathlib import Path
        from haplotype_reconstruction.engine import memory

        memory._directory = Path.cwd
        memory._SEGMENT_DIRECTORY = Path.cwd() / "test-segments"
        memory.memory_pressure = lambda: (100, 100, 0)
        governor = memory.MemoryGovernor.create(diagnostic_directory=Path.cwd())
        first = governor.request(label="stalled-worker", queued=True)
        pending = governor.request(label="blocked-request", queued=True)
        assert first.poll() and not pending.poll()
        monitor = memory.LedgerWatchdog(governor, stall_seconds=0.2, poll_seconds=0.02)
        try:
            limit = time.monotonic() + 4
            while time.monotonic() < limit and not governor.recovery_requested():
                time.sleep(0.01)
            assert time.monotonic() < limit
            print("RECOVERY_REQUESTED", flush=True)
            while time.monotonic() < limit:
                time.sleep(0.01)
        finally:
            monitor.close()
            pending.release()
            first.release()
            governor.close()
        raise RuntimeError("watchdog failed to stop the isolated run")
    """
    finished = fresh_python(code, tmp_path, timeout=7, check=False)
    assert finished.returncode == 1
    assert "RECOVERY_REQUESTED" in finished.stdout
    receipt, = sorted(tmp_path.glob("memory-stall-*.json"))
    report = json.loads(receipt.read_text())
    assert [task["label"] for task in report["tokens"]] == ["stalled-worker"]
    assert [task["label"] for task in report["waiters"]] == ["blocked-request"]


@pytest.mark.method_unit("eng-27")
def test_kernel_namespace_separates_codegen_targets_and_plans_only_missing_overloads(tmp_path, monkeypatch):
    from haplotype_reconstruction.evaluation.metrics import _sample_phase
    from haplotype_reconstruction.science.recombination.map import add_interval

    roots = ("haplotype_reconstruction.evaluation.metrics",)
    key = kernels.cache_key(roots)
    monkeypatch.setenv("NUMBA_NUM_THREADS", "2")
    assert kernels.cache_key(roots) == key
    monkeypatch.setenv("NUMBA_CPU_NAME", "generic" if os.environ.get("NUMBA_CPU_NAME") != "generic" else "native")
    assert kernels.cache_key(roots) != key
    cache = kernels.cache_directory(key, base=tmp_path)
    assert kernels.cache_directory(key, base=tmp_path) == cache
    function = ("haplotype_reconstruction.evaluation.metrics", "_sample_phase")
    unused = ("haplotype_reconstruction.science.recombination.map", "add_interval")
    phase_signatures = set(_sample_phase.kernel_declaration.overloads)
    missing = set(sorted(phase_signatures, key=str)[:2])
    required = {function: phase_signatures, unused: set(add_interval.kernel_declaration.overloads)}
    plan = kernels.CacheState(key, cache, None, required=required, missing={function: missing})
    tasks = kernels.compile_tasks(plan)
    assert len(tasks) == len({task.key for task in tasks}) == 2
    assert {task.args[0] for task in tasks} == {function}
    assert all(task.resources.min_cores == task.resources.max_cores == 1 for task in tasks)


@pytest.mark.method_unit("eng-27")
def test_package_cache_key_matches_suite_and_tracks_package_and_codegen_env(tmp_path, monkeypatch):
    from tests.support.kernel_cache import suite_cache_key

    key = kernels.package_cache_key()
    assert key == kernels.package_cache_key()
    assert key == suite_cache_key()
    monkeypatch.setenv("NUMBA_NUM_THREADS", "7")
    monkeypatch.setenv("NUMBA_THREADING_LAYER", "tbb")
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "ignored"))
    assert kernels.package_cache_key() == key
    assert suite_cache_key() == key

    # Synthetic package tree: changes to .py or .toml or codegen NUMBA_* env vars must invalidate the key.
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("VALUE = 1\n")
    (pkg / "preset.toml").write_text("x = 1\n")
    base = kernels.package_cache_key(package_root=pkg)
    assert base == kernels.package_cache_key(package_root=pkg)

    (pkg / "__init__.py").write_text("VALUE = 2\n")
    after_py = kernels.package_cache_key(package_root=pkg)
    assert after_py != base

    (pkg / "preset.toml").write_text("x = 2\n")
    after_toml = kernels.package_cache_key(package_root=pkg)
    assert after_toml != after_py

    orig_cpu_name = os.environ.get("NUMBA_CPU_NAME")
    monkeypatch.setenv("NUMBA_CPU_NAME", "generic" if orig_cpu_name != "generic" else "native")
    after_cpu = kernels.package_cache_key(package_root=pkg)
    assert after_cpu != after_toml

    # MINOR #8: __pycache__ entries and non-file paths matching *.py/*.toml are ignored.
    pycache = pkg / "__pycache__"
    pycache.mkdir()
    (pycache / "shadow.py").write_text("X = 99\n")
    (pkg / "dir.toml").mkdir()
    assert kernels.package_cache_key(package_root=pkg) == after_cpu
    if orig_cpu_name is None:
        monkeypatch.delenv("NUMBA_CPU_NAME", raising=False)
    else:
        monkeypatch.setenv("NUMBA_CPU_NAME", orig_cpu_name)
    assert kernels.package_cache_key(package_root=pkg) == after_toml


@pytest.mark.method_unit("eng-27")
def test_cache_directory_is_idempotent_and_plan_warm_up_ignores_foreign_manifest_entries(tmp_path):
    """MAJOR #3 & MAJOR #4 regressions: cache_directory(key, base=cache_directory(key, ...)) does not
    double-nest <host>/<key>, and plan_warm_up filters shared manifest.pkl to imported declarations."""
    key = kernels.package_cache_key()
    first = kernels.cache_directory(key, base=tmp_path / "kernels")
    second = kernels.cache_directory(key, base=first)
    assert second == first

    code = """
        import json, pickle
        from pathlib import Path
        from numba.core.serialize import dumps
        from haplotype_reconstruction.engine import kernels
        from haplotype_reconstruction.evaluation import metrics

        root = Path.cwd()
        cache_dir = root / "cache"
        store_dir = root / "store"
        key = kernels.package_cache_key()
        (store_dir / key).mkdir(parents=True, exist_ok=True)
        own = (metrics.__name__, "_sample_phase")
        foreign = ("haplotype_reconstruction.science.foreign_stage", "_foreign_kernel")
        own_sigs = tuple(metrics._sample_phase.kernel_declaration.overloads)[:1]
        manifest = dict(
            overloads={own: own_sigs, foreign: own_sigs},
            seconds={own: 0.5, foreign: 9.9},
        )
        (store_dir / key / kernels._MANIFEST).write_bytes(dumps(manifest))
        state = kernels.plan_warm_up((metrics.__name__,), {}, cache=cache_dir, store=store_dir, key=key)
        print("RESULT " + json.dumps({
            "own_in_union": own in state.union,
            "foreign_in_union": foreign in state.union,
            "foreign_in_missing": foreign in state.missing,
        }))
    """
    outcome = result_of(fresh_python(code, tmp_path, timeout=20))
    assert outcome == {"own_in_union": True, "foreign_in_union": False, "foreign_in_missing": False}


@pytest.mark.method_unit("eng-28")
def test_kernel_catalogue_round_trips_the_declared_overloads(tmp_path):
    code = """
        import json
        from haplotype_reconstruction.core.kernels import declarations, manifest, requests_from_manifest
        from haplotype_reconstruction.engine.kernels import check_closure
        from haplotype_reconstruction.store.identity import code_dependency_identity
        from haplotype_reconstruction.evaluation import metrics

        roots = (metrics.__name__,)
        check_closure(roots, code_dependency_identity(roots, pinned=False))
        requests, seconds = requests_from_manifest(manifest())
        expected = {(d.module, d.function): set(d.overloads) for d in declarations()}
        print("RESULT " + json.dumps({"matches": requests == expected, "measured": sum(seconds.values()),
                                      "sample_phase": len(requests[(metrics.__name__, "_sample_phase")])}))
    """
    outcome = result_of(fresh_python(code, tmp_path, timeout=10))
    assert outcome == {"matches": True, "measured": 0, "sample_phase": 16}


@pytest.mark.method_unit("eng-30")
def test_invocation_receipt_preserves_claim_durations_and_stage_summary_without_task_log(tmp_path):
    run = records.RunRecorder(tmp_path, "status", tmp_path / "log.txt")
    key = TaskKey("demo", "bounded")
    task = Task(key, echo, (1,))
    reply = WorkerReply(key, 1, 4.0, 7.0, 256, (), threads=(1, 4), thread_seconds=((1, 1.0), (4, 3.0)))
    run.task_finished(task, reply)
    run.finish()
    completed, = records.record_tasks(run.path)
    # These dyadic durations and their weighted average are exact.
    assert completed["thread_seconds"] == [[1, 1.0], [4, 3.0]]
    assert completed["threads_one_seconds"] == 1.0
    assert completed["threads_mean"] == 3.25
    run.tasks_path.unlink()
    stage = records.task_summaries(json.loads(run.path.read_text()))["demo"]
    assert stage["completed"] == 1 and stage["threads_peak"] == 4
    assert stage["cpu_seconds"] == 7.0
