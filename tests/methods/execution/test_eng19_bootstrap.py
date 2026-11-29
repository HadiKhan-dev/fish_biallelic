"""eng-19: process bootstrap and numerical-library set-up.

Spec (docs/methods/execution.md#eng-19, engine/runtime.py, engine/kernels.py): validate affinity and
establish numerical-library policy before starting the forkserver; preload the declared import closure
before workers begin, initialise their threading runtime safely and enforce declared signatures; one
application boundary owns these process-wide effects, and importing science must perform none.
"""

from __future__ import annotations

import pytest

from tests.methods.execution._builders import fresh_python, policy_environment, result_of

pytestmark = pytest.mark.method_unit("eng-19")


def test_importing_science_performs_no_runtime_bootstrap(tmp_path):
    code = """
        import json, os, sys
        from pathlib import Path
        cache_dir = Path(os.environ["NUMBA_CACHE_DIR"])
        import haplotype_reconstruction.core.kernels
        import haplotype_reconstruction.core.ties
        import haplotype_reconstruction.science.evidence.likelihoods
        from haplotype_reconstruction.engine.memory import current_governor
        from haplotype_reconstruction.engine.runtime import current_settings
        import multiprocessing.forkserver
        out = {
            "settings": current_settings() is None,
            "governor": current_governor() is None,
            "cache_created": cache_dir.exists(),
            "forkserver_started": multiprocessing.forkserver._forkserver._forkserver_pid is not None,
        }
        print("RESULT " + json.dumps(out))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=60))
    assert out == {
        "settings": True,
        "governor": True,
        "cache_created": False,
        "forkserver_started": False,
    }


def test_configure_worker_refuses_incompatible_pre_imported_numba(tmp_path):
    # Threading layer 'workqueue' is incompatible with 'omp'.
    code_layer = """
        import json, numba
        from haplotype_reconstruction.core.errors import SettingsError
        from haplotype_reconstruction.engine.runtime import configure_worker
        try:
            configure_worker(1)
            outcome = "accepted"
        except SettingsError as error:
            outcome = str(error)
        print("RESULT " + json.dumps(outcome))
    """
    env_layer = policy_environment(tmp_path, threads=2, NUMBA_THREADING_LAYER="workqueue")
    assert "omp" in result_of(fresh_python(code_layer, tmp_path, env=env_layer, timeout=60))

    # Requesting more threads than the already-initialised Numba pool raises ResourceError.
    code_threads = """
        import json, numba
        from haplotype_reconstruction.core.errors import ResourceError
        from haplotype_reconstruction.engine.runtime import configure_worker
        try:
            configure_worker(4)
            outcome = "accepted"
        except ResourceError as error:
            outcome = str(error)
        print("RESULT " + json.dumps(outcome))
    """
    env_threads = policy_environment(tmp_path, threads=2)
    assert "threads" in result_of(fresh_python(code_threads, tmp_path, env=env_threads, timeout=60))


def test_runtime_start_bounds_forkserver_and_worker_hooks(tmp_path):
    code = """
        import json
        from haplotype_reconstruction.core import concurrency
        from haplotype_reconstruction.core.errors import ResourceError, SettingsError
        from haplotype_reconstruction.engine.graph import Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.runtime import (
            affinity_cpus,
            current_settings,
            start,
            start_forkserver,
            warm_kernels,
        )
        from tests.methods.execution._worker_tasks import report_runtime_info

        out = {}
        # Before start(): start_forkserver and warm_kernels refuse.
        for label, fn in (("forkserver", start_forkserver), ("warm", warm_kernels)):
            try:
                fn()
                out[label + "_before"] = "accepted"
            except SettingsError:
                out[label + "_before"] = "SettingsError"

        # Invalid cores refused before bootstrap.
        for label, bad in (("zero", 0), ("above", affinity_cpus() + 1)):
            try:
                start(bad)
                out[label] = "accepted"
            except ResourceError:
                out[label] = "ResourceError"

        cores = min(2, affinity_cpus())
        settings = start(
            cores,
            preload=("tests.methods.execution._worker_tasks",),
            worker_hooks=(("tests.methods.execution._worker_tasks:worker_hook_record", ("boot-ok",)),),
        )
        out["settings_active"] = current_settings() == settings
        out["hooks_installed"] = concurrency.ordered_map is not None and concurrency.allowance is not None

        start_forkserver()
        # Re-starting with identical settings succeeds; different settings are refused once forkserver lives.
        start(
            cores,
            preload=("tests.methods.execution._worker_tasks",),
            worker_hooks=(("tests.methods.execution._worker_tasks:worker_hook_record", ("boot-ok",)),),
        )
        out["same_restart"] = True
        try:
            start(cores, profile=True, preload=("tests.methods.execution._worker_tasks",))
            out["diff_restart"] = "accepted"
        except SettingsError:
            out["diff_restart"] = "SettingsError"

        key = TaskKey("boot", "inspect", "run")
        result = run_graph([Task(key, report_runtime_info)], cores=cores, in_process=False)
        out["worker"] = result[key]
        print("RESULT " + json.dumps(out))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=60))
    assert out["forkserver_before"] == "SettingsError"
    assert out["warm_before"] == "SettingsError"
    assert out["zero"] == "ResourceError"
    assert out["above"] == "ResourceError"
    assert out["settings_active"] is True
    assert out["hooks_installed"] is True
    assert out["same_restart"] is True
    assert out["diff_restart"] == "SettingsError"
    worker = out["worker"]
    assert worker["omp"] == "1" and worker["openblas"] == "1" and worker["mkl"] == "1"
    assert worker["svml_disabled"] is True
    assert worker["threading_layer"] == "omp"
    assert worker["numba_threads"] == 1
    assert "boot-ok" in worker["hooks"]


@pytest.mark.parametrize("case", ["validation", "return", "policy", "failure"])
def test_isolated_runs_importable_entry_under_clean_policy_and_rejects_bad_calls(tmp_path, case):
    code = f"""
        import json
        from haplotype_reconstruction.core.errors import ResourceError, SettingsError
        from haplotype_reconstruction.engine.runtime import affinity_cpus, isolated
        from tests.methods.execution._worker_tasks import (
            isolated_raise,
            isolated_return,
            report_runtime_info,
        )

        case = {case!r}
        out = {{}}

        def local_fn():
            return 1

        if case == "validation":
            try:
                isolated(local_fn)
                out["local"] = "accepted"
            except SettingsError:
                out["local"] = "SettingsError"
            try:
                isolated(isolated_return, 3, cores=affinity_cpus() + 1)
                out["over_cores"] = "accepted"
            except ResourceError:
                out["over_cores"] = "ResourceError"
        elif case == "return":
            out["value"] = isolated(isolated_return, 7, scale=3, cores=1)
        elif case == "policy":
            out = isolated(report_runtime_info, cores=min(2, affinity_cpus()))
        else:
            try:
                isolated(isolated_raise, "child-boom", cores=1)
                out["error"] = "none"
            except ValueError as err:
                out["error"] = str(err)

        print("RESULT " + json.dumps(out))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=60))
    if case == "validation":
        assert out == {"local": "SettingsError", "over_cores": "ResourceError"}
    elif case == "return":
        assert out == {"value": 21}
    elif case == "policy":
        assert out["svml_disabled"] is True
        assert out["omp"] == "1"
        assert out["threading_layer"] == "omp"
    else:
        assert out == {"error": "child-boom"}


def test_signal_boundary_restores_handlers_and_run_interrupted_codes():
    import signal

    from haplotype_reconstruction.engine.runtime import RunInterrupted, signal_boundary

    before_int = signal.getsignal(signal.SIGINT)
    before_term = signal.getsignal(signal.SIGTERM)
    with signal_boundary(lambda: None):
        assert signal.getsignal(signal.SIGINT) is not before_int
        assert signal.getsignal(signal.SIGTERM) is not before_term
    assert signal.getsignal(signal.SIGINT) is before_int
    assert signal.getsignal(signal.SIGTERM) is before_term

    interrupted = RunInterrupted(signal.SIGTERM)
    assert interrupted.code == 130
    assert str(interrupted) == "SIGTERM"


def test_kernel_cache_publish_archives_under_global_lock(tmp_path):
    """R1 regression: engine.kernels._publish must import global_compiler_lock and write a valid tar archive."""
    import tarfile

    from haplotype_reconstruction.engine import kernels as engine_kernels

    cache_dir = tmp_path / "numba_cache"
    store_dir = tmp_path / "store"
    sub = cache_dir / "mod"
    sub.mkdir(parents=True)
    (sub / "fn.nbi").write_bytes(b"index-bytes")
    (sub / "fn.1.nbc").write_bytes(b"code-bytes")
    state = engine_kernels.CacheState(
        cache_directory=cache_dir, store=store_dir, key="k1", baseline={}, published=False, stale=False,
    )
    engine_kernels._publish(state)
    snapshot = store_dir / "k1" / engine_kernels._SNAPSHOT
    assert snapshot.exists()
    with tarfile.open(snapshot, "r") as archive:
        assert sorted(archive.getnames()) == ["mod/fn.1.nbc", "mod/fn.nbi"]


def test_read_chain_fused_kernel_compiles_only_declared_overloads():
    """R2 regression: compiling _read_chain_kernel must not create undeclared overloads on _transposed_parts_fused."""
    from haplotype_reconstruction.science.painting import read_chain

    for sig in read_chain._OVERLOADS["_read_chain_kernel"]:
        read_chain._read_chain_kernel.compile(sig)
    declared = set(read_chain._OVERLOADS["_transposed_parts_fused"])
    compiled = set(read_chain._transposed_parts_fused.signatures)
    extra = compiled - declared
    assert not extra, f"Undeclared _transposed_parts_fused overloads compiled: {extra}"
