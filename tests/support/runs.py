"""The suite's shared simulated runs: built once per code version through the real command line, then read by many
tests.

A run is identified by its design (``designs.DESIGNS``) and the package's code: the key hashes every ``.py`` source of
the package, the design and the Python version, so any code change rebuilds and an unchanged tree reuses. Runs live
under ``HR_SUITE_RUNS`` (default ``~/.cache/haplotype-reconstruction/suite-runs``); each is built in a private
partial directory and renamed into place when complete, so a reader never sees half a run. ``tests/run_suite.py``
builds every needed run concurrently before the tests. Pipeline fixtures call ``require`` to open completed builds.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "haplotype_reconstruction"
CACHE = Path(os.environ.get("HR_SUITE_RUNS") or Path.home() / ".cache/haplotype-reconstruction/suite-runs")
# Threads are the package's to set inside a run (engine/runtime.py); the one-thread limits of test workers must not
# leak into the builds.
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def code_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(PACKAGE.rglob("*.py")) + sorted(PACKAGE.rglob("*.toml")):
        digest.update(path.relative_to(PACKAGE).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def run_key(name: str, code: str | None = None) -> str:
    from .designs import DESIGNS

    spec = json.dumps(DESIGNS[name].spec(), sort_keys=True)
    digest = hashlib.sha256(f"{code or code_digest()}\0{spec}\0{sys.version}".encode()).hexdigest()
    return f"{name}-{digest[:16]}"


def location(name: str, code: str | None = None) -> Path:
    return CACHE / run_key(name, code)


def scratch() -> Path:
    """Node-local kernel cache and mapped scratch shared by every build on this host (the package keys it by code
    and host itself)."""
    base = Path("/local") if os.access("/local", os.W_OK) else Path(os.environ.get("TMPDIR", "/tmp"))
    path = base / f"hr-suite-scratch-{os.getuid()}"
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def cli(arguments, *, log, cwd, timeout):
    """One `haplotypes` command in a child process; its output goes to `log`; non-zero exit raises at once."""
    env = {key: value for key, value in os.environ.items() if key not in _THREAD_VARIABLES}
    env.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-P", "-m", "haplotype_reconstruction", *map(str, arguments)]
    start = time.time()
    with open(log, "a") as handle:
        handle.write(f"$ {' '.join(command[3:])}\n")
        handle.flush()
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=60)
            raise RuntimeError(f"`{' '.join(command[3:])}` exceeded {timeout} s; log {log}") from None
    if code != 0:
        raise RuntimeError(f"`{' '.join(command[3:])}` exited {code}; log {log}")
    return time.time() - start


def build(name: str, cores: int, code: str | None = None) -> Path:
    """Build run `name` with `cores` CPUs into its cache location (atomically); return it. Reuses a complete run."""
    from .designs import DESIGNS

    final = location(name, code)
    if (final / "BUILT.json").exists():
        return final
    CACHE.mkdir(parents=True, exist_ok=True)
    partial = CACHE / f"{final.name}.partial-{os.uname().nodename}-{os.getpid()}"
    partial.mkdir()
    started = time.time()
    try:
        steps = DESIGNS[name].build(partial, cores=cores, scratch=scratch())
    except BaseException:
        (partial / "FAILED").write_text(f"build of {name} failed at {time.ctime()}\n")
        raise
    record = dict(name=name, key=final.name, cores=cores, host=os.uname().nodename, started=started,
                  seconds=time.time() - started, steps=steps)
    (partial / "BUILT.json").write_text(json.dumps(record, indent=1))
    try:
        partial.rename(final)
    except OSError:
        if not (final / "BUILT.json").exists():  # another builder finished first: theirs is equivalent
            raise
        shutil.rmtree(partial, ignore_errors=True)
    return final


def require(name: str) -> Path:
    """Open the completed simulation for this code. Only the runner builds simulations."""
    final = location(name)
    if not (final / "BUILT.json").exists():
        raise FileNotFoundError(f"shared simulation {name!r} is missing at {final}. Run python tests/run_suite.py.")
    return final
