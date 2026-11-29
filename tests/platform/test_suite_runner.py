"""Suite selection and shared-run ownership at the runner boundary."""

import pytest

from support import kernel_cache, runs
from tests import run_suite


@pytest.mark.parametrize(
    ("arguments", "builds", "selection"),
    [
        ([], True, ["tests"]),
        (["--fast", "-q"], False, [*run_suite.FAST_PATHS, "-q"]),
        (["./tests/methods", "-q"], False, ["./tests/methods", "-q"]),
        (["./tests/pipeline", "-q"], True, ["./tests/pipeline", "-q"]),
        (["--collect-only"], False, ["--collect-only"]),
    ],
)
def test_runner_selects_tests_and_builds_only_for_a_full_or_pipeline_run(
    arguments, builds, selection, monkeypatch, tmp_path,
):
    observed = []
    monkeypatch.setattr(run_suite, "build_runs", lambda cores: observed.append(("build", cores)))
    monkeypatch.setattr(kernel_cache, "apply_numerical_env", lambda: None)
    monkeypatch.setattr(kernel_cache, "cache_dir_for_host", lambda: tmp_path)

    def pytest_call(command, *, cwd, env):
        observed.append(("pytest", command[-len(selection):]))
        assert cwd == run_suite.ROOT
        return 0

    monkeypatch.setattr(run_suite.subprocess, "call", pytest_call)
    assert run_suite.main(["--cores", "1", "--no-warm", "--timing-dir", str(tmp_path), *arguments]) == 0
    assert observed == ([("build", 1)] if builds else []) + [("pytest", selection)]


@pytest.mark.parametrize("argument", ["--build-only", "tests/pipeline"])
def test_fast_rejects_requests_for_shared_simulations(argument, capsys):
    with pytest.raises(SystemExit) as exc:
        run_suite.main(["--fast", argument])
    assert exc.value.code == 2
    assert "--fast" in capsys.readouterr().err


def test_pipeline_fixture_lookup_requires_a_completed_build(tmp_path, monkeypatch):
    destination = tmp_path / "simulated-run"
    monkeypatch.setattr(runs, "location", lambda name: destination)
    with pytest.raises(FileNotFoundError, match=r"python tests/run_suite\.py"):
        runs.require("core")
    assert not destination.exists()
    destination.mkdir()
    (destination / "BUILT.json").write_text("{}")
    assert runs.require("core") == destination
