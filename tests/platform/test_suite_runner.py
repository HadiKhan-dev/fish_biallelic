"""Suite selection, shared-run ownership, CPU bounds, fail-fast cancellation, and truth-floor checks."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from support import designs, kernel_cache, runs, swap
from tests import run_suite
from tests.pipeline import test_truth


def _pid_dead(pid: int, timeout: float = 2.0) -> bool:
    """Wait briefly for the OS/subreaper to reap `pid`; return True once `os.kill(pid, 0)` raises ProcessLookupError."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        time.sleep(0.02)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _parse_flag(arguments, flag: str) -> str | None:
    items = [str(item) for item in arguments]
    if flag not in items:
        return None
    return items[items.index(flag) + 1]


def _assert_scatter_barriers(events: list[tuple[str, str | None, float, float]]) -> None:
    """Verify all 9 scatter stages obey strict run-wide barriers."""
    stages = [
        ("init", 1),
        ("evidence", 3),
        ("relatedness", 1),
        ("reconstruct", 3),
        ("calibrate", 1),
        ("reconstruct", 3),
        ("pedigree", 1),
        ("phase", 3),
        ("report", 1),
    ]
    assert len(events) == sum(count for _, count in stages)
    grouped: list[list[tuple[str, str | None, float, float]]] = []
    idx = 0
    for expected_cmd, count in stages:
        chunk = events[idx : idx + count]
        assert [cmd for cmd, _, _, _ in chunk] == [expected_cmd] * count
        grouped.append(chunk)
        idx += count
    for earlier, later in zip(grouped, grouped[1:]):
        assert max(end for _, _, _, end in earlier) <= min(start for _, _, start, _ in later)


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


@pytest.mark.parametrize("suite_cores", [1, 2, 4, 8, 12, 16, 32])
def test_build_runs_respects_cpu_grant_ceiling_and_scatter_barriers(suite_cores, monkeypatch, tmp_path):
    cache_dir = tmp_path / f"cache-{suite_cores}"
    scratch_dir = tmp_path / f"scratch-{suite_cores}"
    scratch_dir.mkdir()
    monkeypatch.setattr(runs, "CACHE", cache_dir)
    monkeypatch.setattr(runs, "code_digest", lambda: "testcode")
    monkeypatch.setattr(runs, "scratch", lambda: scratch_dir)

    def fake_config(self, directory: Path) -> Path:
        path = directory / "simulation.toml"
        path.write_text(f"# {self.name}\n")
        return path

    monkeypatch.setattr(designs.Design, "config", fake_config)
    monkeypatch.setattr(swap, "swap_bcf", lambda src, dst: dst.parent.mkdir(parents=True, exist_ok=True))

    lock = threading.Lock()
    active_cores = 0
    peak_cores = 0
    observed_grants: list[int] = []
    scatter_events: list[tuple[str, str | None, float, float]] = []

    def fake_cli(arguments, *, log, cwd, timeout, cancel=None):
        nonlocal active_cores, peak_cores
        share = int(_parse_flag(arguments, "--cores") or "1")
        cmd = str(arguments[0])
        contig = _parse_flag(arguments, "--contig")
        is_scatter = Path(cwd).name.startswith("equiv_scatter-")
        with lock:
            active_cores += share
            peak_cores = max(peak_cores, active_cores)
            observed_grants.append(share)
            t0 = time.perf_counter()
        time.sleep(0.002)
        with lock:
            t1 = time.perf_counter()
            if is_scatter:
                scatter_events.append((cmd, contig, t0, t1))
            active_cores -= share
        return t1 - t0

    monkeypatch.setattr(runs, "cli", fake_cli)

    if suite_cores == 1:
        with pytest.raises(ValueError, match="at least two cores"):
            run_suite.build_runs(1)
        names = [name for name in designs.DESIGNS if designs.DESIGNS[name].steps != "cores2"]
    else:
        names = list(designs.DESIGNS)

    rows = run_suite.build_runs(suite_cores, names=names)
    assert len(rows) == len(names)
    assert active_cores == 0
    assert peak_cores <= suite_cores
    assert all(grant >= 1 for grant in observed_grants)

    # Verify equiv_scatter barriers and deterministic BUILT.json ordering.
    _assert_scatter_barriers(scatter_events)
    scatter_built = json.loads((runs.location("equiv_scatter", "testcode") / "BUILT.json").read_text())
    assert [step["command"] for step in scatter_built["steps"]] == [
        "init",
        "evidence:chr1", "evidence:chr2", "evidence:chr3",
        "relatedness",
        "reconstruct:chr1", "reconstruct:chr2", "reconstruct:chr3",
        "calibrate",
        "reconstruct:chr1", "reconstruct:chr2", "reconstruct:chr3",
        "pedigree",
        "phase:chr1", "phase:chr2", "phase:chr3",
        "report",
    ]
    swap_built = json.loads((runs.location("swap", "testcode") / "BUILT.json").read_text())
    assert [step["command"] for step in swap_built["steps"]] == [
        "observations", "swap_bcf", "run:orig", "run:swap",
    ]


@pytest.mark.parametrize("cores", [1, 2, 3, 4, 5, 6])
def test_equiv_scatter_cpu_ceiling_and_legacy_cli_mock(cores, monkeypatch, tmp_path):
    design = designs.DESIGNS["equiv_scatter"]
    work = tmp_path / f"scatter-{cores}"
    work.mkdir()
    scratch_dir = tmp_path / "scratch"
    scratch_dir.mkdir()
    monkeypatch.setattr(designs.Design, "config", lambda self, directory: directory / "simulation.toml")

    lock = threading.Lock()
    active_cores = 0
    peak_cores = 0
    per_contig_grants: list[int] = []
    events: list[tuple[str, str | None, float, float]] = []

    # Intentionally omit `cancel` to confirm legacy mocks without a `cancel` parameter continue to work.
    def legacy_cli(arguments, *, log, cwd, timeout):
        nonlocal active_cores, peak_cores
        share = int(_parse_flag(arguments, "--cores") or "1")
        cmd = str(arguments[0])
        contig = _parse_flag(arguments, "--contig")
        with lock:
            active_cores += share
            peak_cores = max(peak_cores, active_cores)
            if contig is not None:
                per_contig_grants.append(share)
            t0 = time.perf_counter()
        time.sleep(0.005)
        with lock:
            t1 = time.perf_counter()
            events.append((cmd, contig, t0, t1))
            active_cores -= share
        return t1 - t0

    monkeypatch.setattr(runs, "cli", legacy_cli)
    steps = design.build(work, cores=cores, scratch=scratch_dir)

    assert active_cores == 0
    assert peak_cores <= cores
    assert all(grant >= 1 for grant in per_contig_grants)
    _assert_scatter_barriers(events)
    assert [step["command"] for step in steps] == [
        "init",
        "evidence:chr1", "evidence:chr2", "evidence:chr3",
        "relatedness",
        "reconstruct:chr1", "reconstruct:chr2", "reconstruct:chr3",
        "calibrate",
        "reconstruct:chr1", "reconstruct:chr2", "reconstruct:chr3",
        "pedigree",
        "phase:chr1", "phase:chr2", "phase:chr3",
        "report",
    ]


def test_build_runs_batch_fail_fast_terminates_sibling_and_grandchild(monkeypatch, tmp_path, capsys):
    cache_dir = tmp_path / "cache"
    scratch_dir = tmp_path / "scratch"
    scratch_dir.mkdir()
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    monkeypatch.setattr(runs, "CACHE", cache_dir)
    monkeypatch.setattr(runs, "code_digest", lambda: "failfastcode")
    monkeypatch.setattr(runs, "scratch", lambda: scratch_dir)

    slow_child_pid_file = marker_dir / "slow_child.pid"
    slow_grand_pid_file = marker_dir / "slow_grand.pid"
    slow_ready_file = marker_dir / "slow.ready"
    never_started_file = marker_dir / "never_started.flag"

    helper_script = tmp_path / "helper_cli.py"
    helper_script.write_text(
        "import os, pathlib, subprocess, sys, time\n"
        "mode = sys.argv[1]\n"
        f"m = pathlib.Path({str(marker_dir)!r})\n"
        "if mode == 'slow_grandchild':\n"
        "    (m / 'slow_child.pid').write_text(str(os.getpid()))\n"
        "    grand = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "    (m / 'slow_grand.pid').write_text(str(grand.pid))\n"
        "    (m / 'slow.ready').write_text('ready')\n"
        "    print('slow started', flush=True)\n"
        "    grand.wait()\n"
        "elif mode == 'fail_fast':\n"
        "    deadline = time.monotonic() + 3.0\n"
        "    while not (m / 'slow.ready').exists() and time.monotonic() < deadline:\n"
        "        time.sleep(0.02)\n"
        "    print('failing now', flush=True)\n"
        "    sys.exit(2)\n"
        "elif mode == 'never_started':\n"
        "    (m / 'never_started.flag').write_text('ran')\n"
        "    sys.exit(0)\n"
    )

    monkeypatch.setattr(runs, "_cli_command", lambda arguments: [sys.executable, str(helper_script), str(arguments[0])])

    class FakeDesign:
        def __init__(self, name: str, cost: float):
            self.name = name
            self.cost = cost
            self.steps = "run"

        def spec(self) -> dict:
            return {"name": self.name, "cost": self.cost}

        def build(self, directory: Path, *, cores: int, scratch: Path, cancel=None) -> list:
            seconds = runs.cli(
                (self.name, "--cores", cores),
                log=directory / "build.log",
                cwd=directory,
                timeout=30,
                cancel=cancel,
            )
            return [dict(command=self.name, seconds=seconds)]

    fake_designs = {
        "fail_fast": FakeDesign("fail_fast", cost=3.0),
        "slow_grandchild": FakeDesign("slow_grandchild", cost=2.0),
        "never_started": FakeDesign("never_started", cost=1.0),
    }
    monkeypatch.setattr(designs, "DESIGNS", fake_designs)

    t0 = time.monotonic()
    with pytest.raises(SystemExit) as exc:
        run_suite.build_runs(2, names=["fail_fast", "slow_grandchild", "never_started"])
    elapsed = time.monotonic() - t0

    assert elapsed < 5.0
    message = str(exc.value)
    assert message.startswith("shared run builds failed:\nfail_fast:")
    out = capsys.readouterr().out
    assert "[suite] BUILD FAILED fail_fast:" in out
    assert "[suite] BUILD CANCELLED slow_grandchild:" in out
    assert not never_started_file.exists()

    assert slow_ready_file.exists()
    child_pid = int(slow_child_pid_file.read_text())
    grand_pid = int(slow_grand_pid_file.read_text())
    assert _pid_dead(child_pid)
    assert _pid_dead(grand_pid)

    partials = list(cache_dir.glob("*.partial-*"))
    by_prefix = {p.name.split("-")[0]: p for p in partials}
    assert "failed" in (by_prefix["fail_fast"] / "FAILED").read_text()
    assert "cancelled" in (by_prefix["slow_grandchild"] / "FAILED").read_text()
    assert "slow started" in (by_prefix["slow_grandchild"] / "build.log").read_text()
    assert "never_started" not in by_prefix


def test_cli_cancel_escalates_to_sigkill_for_sigterm_ignoring_group(monkeypatch, tmp_path):
    child_pid_file = tmp_path / "child.pid"
    grand_pid_file = tmp_path / "grand.pid"
    ready_file = tmp_path / "ready"

    script = tmp_path / "ignore_term.py"
    script.write_text(
        "import os, pathlib, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid()))\n"
        "grand = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'])\n"
        f"pathlib.Path({str(grand_pid_file)!r}).write_text(str(grand.pid))\n"
        f"pathlib.Path({str(ready_file)!r}).write_text('ready')\n"
        "grand.wait()\n"
    )
    monkeypatch.setattr(runs, "_cli_command", lambda arguments: [sys.executable, str(script)])

    scope = runs.CancelScope(grace_seconds=0.2)

    def trigger_cancel():
        deadline = time.monotonic() + 3.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        scope.cancel()

    canceller = threading.Thread(target=trigger_cancel)
    canceller.start()
    t0 = time.monotonic()
    with pytest.raises(runs.BuildCancelled):
        runs.cli(("ignore-term",), log=tmp_path / "run.log", cwd=tmp_path, timeout=30, cancel=scope)
    elapsed = time.monotonic() - t0
    canceller.join(timeout=2.0)

    assert elapsed < 3.0
    assert _pid_dead(int(child_pid_file.read_text()))
    assert _pid_dead(int(grand_pid_file.read_text()))


def test_default_grace_exceeds_coordinator_grace_and_worker_cancels_immediately(monkeypatch):
    from haplotype_reconstruction.engine.runtime import COORDINATOR_GRACE_SECONDS

    scope = runs.CancelScope()
    assert scope.grace_seconds == 25.0  # exact literal default
    assert scope.grace_seconds > COORDINATOR_GRACE_SECONDS

    # _build_one cancels scope inside the worker before returning on non-BuildCancelled failure.
    def failing_build(name, cores, code, *, cancel=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(runs, "build", failing_build)
    with pytest.raises(RuntimeError, match="boom"):
        run_suite._build_one("core", 1, "code", scope)
    assert scope.cancelled

    # BuildCancelled itself does not trigger scope cancellation.
    other = runs.CancelScope()

    def cancelled_build(name, cores, code, *, cancel=None):
        raise runs.BuildCancelled("already cancelled")

    monkeypatch.setattr(runs, "build", cancelled_build)
    with pytest.raises(runs.BuildCancelled):
        run_suite._build_one("core", 1, "code", other)
    assert not other.cancelled


def test_scatter_contig_fail_fast_kills_sibling_and_skips_queued_contigs(monkeypatch, tmp_path):
    design = designs.DESIGNS["equiv_scatter"]
    work = tmp_path / "scatter"
    work.mkdir()
    scratch_dir = tmp_path / "scratch"
    scratch_dir.mkdir()
    markers = tmp_path / "markers"
    markers.mkdir()
    monkeypatch.setattr(designs.Design, "config", lambda self, directory: directory / "simulation.toml")

    script = tmp_path / "scatter_cli.py"
    script.write_text(
        "import os, pathlib, subprocess, sys, time\n"
        "cmd = sys.argv[1]\n"
        "contig = sys.argv[sys.argv.index('--contig') + 1] if '--contig' in sys.argv else ''\n"
        f"m = pathlib.Path({str(markers)!r})\n"
        "if cmd == 'init':\n"
        "    sys.exit(0)\n"
        "if cmd == 'evidence' and contig == 'chr2':\n"
        "    (m / 'chr2_child.pid').write_text(str(os.getpid()))\n"
        "    grand = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "    (m / 'chr2_grand.pid').write_text(str(grand.pid))\n"
        "    (m / 'chr2.ready').write_text('ready')\n"
        "    grand.wait()\n"
        "if cmd == 'evidence' and contig == 'chr1':\n"
        "    deadline = time.monotonic() + 3.0\n"
        "    while not (m / 'chr2.ready').exists() and time.monotonic() < deadline:\n"
        "        time.sleep(0.02)\n"
        "    sys.exit(3)\n"
        "(m / f'unexpected_{cmd}_{contig}').write_text('ran')\n"
        "sys.exit(0)\n"
    )
    monkeypatch.setattr(runs, "_cli_command", lambda arguments: [sys.executable, str(script), *map(str, arguments)])

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="chr1"):
        design.build(work, cores=2, scratch=scratch_dir)
    elapsed = time.monotonic() - t0

    assert elapsed < 5.0
    assert (markers / "chr2.ready").exists()
    assert _pid_dead(int((markers / "chr2_child.pid").read_text()))
    assert _pid_dead(int((markers / "chr2_grand.pid").read_text()))
    assert not list(markers.glob("unexpected_*"))


def test_swap_twin_fail_fast_terminates_peer_twin(monkeypatch, tmp_path):
    design = designs.DESIGNS["swap"]
    work = tmp_path / "swap"
    work.mkdir()
    scratch_dir = tmp_path / "scratch"
    scratch_dir.mkdir()
    markers = tmp_path / "markers"
    markers.mkdir()
    monkeypatch.setattr(designs.Design, "config", lambda self, directory: directory / "simulation.toml")
    monkeypatch.setattr(swap, "swap_bcf", lambda src, dst: dst.parent.mkdir(parents=True, exist_ok=True))

    script = tmp_path / "swap_cli.py"
    script.write_text(
        "import os, pathlib, subprocess, sys, time\n"
        "cmd = sys.argv[1]\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--output') + 1]).name if '--output' in sys.argv else ''\n"
        f"m = pathlib.Path({str(markers)!r})\n"
        "if cmd == 'observations':\n"
        "    sys.exit(0)\n"
        "if out == 'swap':\n"
        "    (m / 'swap_child.pid').write_text(str(os.getpid()))\n"
        "    grand = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "    (m / 'swap_grand.pid').write_text(str(grand.pid))\n"
        "    (m / 'swap.ready').write_text('ready')\n"
        "    grand.wait()\n"
        "if out == 'orig':\n"
        "    deadline = time.monotonic() + 3.0\n"
        "    while not (m / 'swap.ready').exists() and time.monotonic() < deadline:\n"
        "        time.sleep(0.02)\n"
        "    sys.exit(4)\n"
    )
    monkeypatch.setattr(runs, "_cli_command", lambda arguments: [sys.executable, str(script), *map(str, arguments)])

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="orig"):
        design.build(work, cores=2, scratch=scratch_dir)
    elapsed = time.monotonic() - t0

    assert elapsed < 5.0
    assert (markers / "swap.ready").exists()
    assert _pid_dead(int((markers / "swap_child.pid").read_text()))
    assert _pid_dead(int((markers / "swap_grand.pid").read_text()))


def _synthetic_truth_summary(
    *,
    called_fraction: float,
    genotype_error: float,
    founder_error: float,
    phased_share: float,
    correct_edges: int,
    true_edges: int,
    extra_edges: int = 0,
    one_observed_parent: int = 0,
    founder_called_error: float | None = None,
    correct_parent_states: int = 70,
    exact_configurations: int = 70,
    samples: int = 80,
    partial_answers: int = 0,
    called_crossovers: int = 90,
    hit_crossovers: int = 88,
    exposed_crossovers: int = 100,
) -> dict:
    total_alleles = 200_000
    called_alleles = int(round(total_alleles * called_fraction))
    called_genotypes = called_alleles // 2
    genotype_errors = int(round(called_genotypes * genotype_error))
    truth_alleles = 10_000
    called_err_rate = founder_error if founder_called_error is None else founder_called_error
    two_observed = (true_edges - one_observed_parent) // 2
    return {
        "totals": {
            "total_alleles": total_alleles,
            "called_alleles": called_alleles,
            "called_genotypes": called_genotypes,
            "genotype_errors": genotype_errors,
            "phased_share": phased_share,
            "switch_errors": 2,
            "phased_true_heterozygotes": 100_000,
        },
        "founders": [
            {
                "stage": "founder_refit",
                "truth_alleles": truth_alleles,
                "called_allele_errors": int(round(truth_alleles * called_err_rate)),
                "truth_to_panel_errors_missing": int(round(truth_alleles * founder_error)),
            }
        ],
        "pedigree": {
            "extra_edges": extra_edges,
            "correct_edges": correct_edges,
            "missing_edges": true_edges - correct_edges,
            "true_edges": true_edges,
            "correct_parent_states": correct_parent_states,
            "exact_configurations": exact_configurations,
            "correct_set_answers": correct_parent_states - exact_configurations,
            "correct_partial_answers": partial_answers,
            "unresolved": samples - correct_parent_states - partial_answers,
            "expected_states": {
                "zero_observed_parents": samples - one_observed_parent - two_observed,
                "one_observed_parent": one_observed_parent,
                "two_observed_parents": two_observed,
            },
        },
        "chromosomes": [
            {
                "called_crossovers_on_correct_edges": called_crossovers,
                "reported_intervals_containing_true_crossover": hit_crossovers,
                "true_crossovers_in_inferred_exposure": exposed_crossovers,
            }
        ],
    }


def test_truth_summary_helper_accepts_perfect_structure_and_rejects_regressions():
    floors = {row[0]: row[1:] for row in test_truth.TRUTH_FLOORS}

    # Perfect 40/40 structure recall (missing_edges == 0, extra_edges == 0) must pass.
    perfect_structure = _synthetic_truth_summary(
        called_fraction=0.97,
        genotype_error=0.00003,
        founder_error=0.0005,
        phased_share=0.94,
        correct_edges=40,
        true_edges=40,
        samples=52,
        extra_edges=0,
        one_observed_parent=12,
        correct_parent_states=36,
        exact_configurations=36,
    )
    test_truth.check_truth_summary(perfect_structure, "structure", *floors["structure"])

    # Correct partial anchors contribute to coverage without resolving the sampled count.
    mixed = _synthetic_truth_summary(
        called_fraction=0.97,
        genotype_error=0.00003,
        founder_error=0.0005,
        phased_share=0.94,
        correct_edges=32,
        true_edges=40,
        samples=52,
        one_observed_parent=12,
        correct_parent_states=28,
        exact_configurations=26,
        partial_answers=8,
    )
    test_truth.check_truth_summary(mixed, "structure", *floors["structure"])
    for change in (
        {"correct_set_answers": 1},
        {"correct_partial_answers": 7},
        {"correct_parent_states": 29},
        {"unresolved": 18, "correct_partial_answers": 6},
        {"exact_configurations": 25, "correct_set_answers": 3},
    ):
        weaker = {**mixed, "pedigree": {**mixed["pedigree"], **change}}
        with pytest.raises(AssertionError):
            test_truth.check_truth_summary(weaker, "structure", *floors["structure"])

    # Structure state/configuration collapse fails even when edge count clears its floor.
    weak_structure_states = _synthetic_truth_summary(
        called_fraction=0.97,
        genotype_error=0.00003,
        founder_error=0.0005,
        phased_share=0.94,
        correct_edges=32,
        true_edges=40,
        samples=52,
        extra_edges=0,
        one_observed_parent=12,
        correct_parent_states=20,
        exact_configurations=18,
    )
    with pytest.raises(AssertionError):
        test_truth.check_truth_summary(weak_structure_states, "structure", *floors["structure"])

    # Any false positive parent edge fails.
    fp_structure = _synthetic_truth_summary(
        called_fraction=0.97,
        genotype_error=0.00003,
        founder_error=0.0005,
        phased_share=0.94,
        correct_edges=40,
        true_edges=40,
        samples=52,
        extra_edges=1,
        one_observed_parent=12,
        correct_parent_states=34,
        exact_configurations=33,
    )
    with pytest.raises(AssertionError):
        test_truth.check_truth_summary(fp_structure, "structure", *floors["structure"])

    # Healthy lowdepth passes; coverage collapse or phase collapse fails.
    healthy_lowdepth = _synthetic_truth_summary(
        called_fraction=0.86,
        genotype_error=0.00012,
        founder_error=0.012,
        founder_called_error=0.002,
        phased_share=0.94,
        correct_edges=115,
        true_edges=120,
    )
    test_truth.check_truth_summary(healthy_lowdepth, "lowdepth", *floors["lowdepth"])

    lowdepth_call_collapse = _synthetic_truth_summary(
        called_fraction=0.50,
        genotype_error=0.00012,
        founder_error=0.012,
        founder_called_error=0.002,
        phased_share=0.94,
        correct_edges=115,
        true_edges=120,
    )
    with pytest.raises(AssertionError):
        test_truth.check_truth_summary(lowdepth_call_collapse, "lowdepth", *floors["lowdepth"])

    lowdepth_phase_collapse = _synthetic_truth_summary(
        called_fraction=0.86,
        genotype_error=0.00012,
        founder_error=0.012,
        founder_called_error=0.002,
        phased_share=0.60,
        correct_edges=115,
        true_edges=120,
    )
    with pytest.raises(AssertionError):
        test_truth.check_truth_summary(lowdepth_phase_collapse, "lowdepth", *floors["lowdepth"])

    # Recombination floors reject weak interval recall (<0.80) or hit rate (<0.96).
    weak_xo = _synthetic_truth_summary(
        called_fraction=0.97,
        genotype_error=0.00005,
        founder_error=0.0003,
        phased_share=0.98,
        correct_edges=120,
        true_edges=120,
        called_crossovers=70,
        hit_crossovers=69,
        exposed_crossovers=100,
    )
    with pytest.raises(AssertionError):
        test_truth.check_truth_summary(weak_xo, "core", *floors["core"])

    inaccurate_xo = _synthetic_truth_summary(
        called_fraction=0.97,
        genotype_error=0.00005,
        founder_error=0.0003,
        phased_share=0.98,
        correct_edges=120,
        true_edges=120,
        called_crossovers=90,
        hit_crossovers=84,
        exposed_crossovers=100,
    )
    with pytest.raises(AssertionError):
        test_truth.check_truth_summary(inaccurate_xo, "core", *floors["core"])
