"""Shared small inputs for the execution, storage and interface method tests (docs/methods/execution.md).

``fresh_python`` runs a snippet in a new interpreter under the package's numerical policy. The engine runtime
(``engine.runtime.start``), worker pools and ``configure_worker`` change process-wide state (forkserver preload,
Numba thread pool, environment) and refuse a test worker whose Numba was imported with one thread or SVML enabled
(the suite runner sets NUMBA_NUM_THREADS=1), so every test that needs them runs in its own interpreter, bounded by a
timeout, in its own process group that the helper stops on expiry (AGENTS 7.2: only processes this test started).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULT = "RESULT "


def policy_environment(tmp_path: Path, *, threads: int = 2, **extra: str) -> dict[str, str]:
    """The environment of a fresh interpreter under the run's numerical policy, with a private kernel cache."""
    env = dict(os.environ)
    env.update(
        PYTHONPATH=str(ROOT),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS=str(threads),
        NUMBA_DISABLE_INTEL_SVML="1",
        NUMBA_THREADING_LAYER="omp",
        # A private cache: a test never prunes or seeds the host's shared kernel caches (engine.kernels._prune).
        NUMBA_CACHE_DIR=str(Path(tmp_path) / "numba-cache"),
        TMPDIR=str(_temporary(tmp_path)),
    )
    env.update(extra)
    return env


def _temporary(tmp_path: Path) -> Path:
    path = Path(tmp_path) / "tmp"
    path.mkdir(parents=True, exist_ok=True)
    return path


def fresh_python(
    code: str,
    tmp_path: Path,
    *args: str,
    timeout: float = 60.0,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    """Run ``code`` with ``python -P -c`` in a new session; kill that session's group on timeout.

    ``check``: a non-zero exit raises AssertionError carrying the tail of stderr. The snippet reports structured
    results by printing one line ``RESULT <json>`` (read with ``result_of``).
    """
    environment = policy_environment(tmp_path) if env is None else env
    process = subprocess.Popen(
        [sys.executable, "-P", "-c", textwrap.dedent(code), *map(str, args)],
        cwd=str(tmp_path),
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # The group is the one this call created (start_new_session): the child and the workers it started.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        raise AssertionError(f"fresh interpreter exceeded {timeout} s (a hang):\n{stderr[-4000:]}") from None
    completed = subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
    if check and process.returncode != 0:
        raise AssertionError(f"fresh interpreter exited {process.returncode}:\n{stdout[-2000:]}\n{stderr[-4000:]}")
    return completed


def result_of(completed: subprocess.CompletedProcess):
    """The last ``RESULT <json>`` line a fresh interpreter printed."""
    lines = [line for line in completed.stdout.splitlines() if line.startswith(RESULT)]
    assert lines, f"no RESULT line in output:\n{completed.stdout[-2000:]}\n{completed.stderr[-2000:]}"
    return json.loads(lines[-1][len(RESULT) :])


def minimal_settings_text(tmp_path: Path, *, contigs=("c1", "c2"), extra: str = "") -> str:
    """A version-4 VCF configuration naming a VCF that need not exist (loading does not open inputs)."""
    names = ", ".join(f'"{c}"' for c in contigs)
    return textwrap.dedent(
        f"""
        version = 4
        [input]
        kind = "vcf"
        vcf = "{Path(tmp_path) / 'cohort.vcf.gz'}"
        contigs = [{names}]
        [execution]
        cores = 1
        """
    ) + textwrap.dedent(extra)
