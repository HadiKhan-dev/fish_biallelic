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
import tempfile
import threading
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "haplotype_reconstruction"
CACHE = Path(os.environ.get("HR_SUITE_RUNS") or Path.home() / ".cache/haplotype-reconstruction/suite-runs")
# Threads are the package's to set inside a run (engine/runtime.py); the one-thread limits of test workers must not
# leak into the builds.
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
_DIGEST_PACKAGES = ("numpy", "numba", "llvmlite", "scipy", "cyvcf2", "blosc2", "hdbscan")
_OPERATIONAL_NUMBA_VARS = frozenset({"NUMBA_CACHE_DIR", "NUMBA_NUM_THREADS", "NUMBA_THREADING_LAYER"})


# Exceeds engine.runtime.COORDINATOR_GRACE_SECONDS (20 s) so an isolated coordinator session finishes
# terminating its worker pool on SIGTERM before SIGKILL fallback; normal fast SIGTERM exits return immediately.
DEFAULT_GRACE_SECONDS = 25.0


class BuildCancelled(RuntimeError):
    """Raised when a build or child CLI command is stopped because a peer build failed."""


class CancelScope:
    """Cooperative cancellation flag with optional parent propagation and termination grace period."""

    def __init__(self, parent: CancelScope | None = None, grace_seconds: float = DEFAULT_GRACE_SECONDS):
        self._parent = parent
        self.grace_seconds = float(grace_seconds)
        self._event = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set() or (self._parent is not None and self._parent.cancelled)

    def cancel(self) -> None:
        self._event.set()


def code_digest() -> str:
    digest = hashlib.sha256()
    for pattern in ("*.py", "*.toml", "*.csv", "*.npz"):
        for path in sorted(PACKAGE.rglob(pattern), key=lambda item: item.relative_to(PACKAGE).as_posix()):
            rel = path.relative_to(PACKAGE)
            if not path.is_file() or "__pycache__" in rel.parts:
                continue
            digest.update(rel.as_posix().encode("utf-8", "surrogateescape") + b"\0" + path.read_bytes() + b"\0")
    support_dir = Path(__file__).resolve().parent
    for helper_name in ("designs.py", "swap.py"):
        helper = support_dir / helper_name
        if helper.is_file():
            digest.update(f"tests/support/{helper_name}".encode() + b"\0" + helper.read_bytes() + b"\0")
    for pkg in _DIGEST_PACKAGES:
        try:
            ver = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            ver = "missing"
        digest.update(f"pkg:{pkg}={ver}".encode("utf-8", "surrogateescape") + b"\0")
    for name in sorted(os.environ):
        if name.startswith("NUMBA_") and name not in _OPERATIONAL_NUMBA_VARS:
            digest.update(f"env:{name}={os.environ[name]}".encode("utf-8", "surrogateescape") + b"\0")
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


def _cli_command(arguments) -> list[str]:
    return [sys.executable, "-P", "-m", "haplotype_reconstruction", *map(str, arguments)]


def _terminate_group(process: subprocess.Popen, *, grace: float) -> None:
    """Terminate `process` and its own session/process group (started with `start_new_session=True`).

    Called only by the owning thread while `process.poll() is None` so `process.pid` cannot have been reaped and
    reused by the OS.
    """
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=max(0.0, float(grace)))
        return
    except subprocess.TimeoutExpired:
        pass
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


def cli(arguments, *, log, cwd, timeout, cancel: CancelScope | None = None):
    """One `haplotypes` command in a child process; its output goes to `log`; non-zero exit raises at once."""
    label = " ".join(["haplotype_reconstruction", *map(str, arguments)])
    if cancel is not None and cancel.cancelled:
        raise BuildCancelled(f"`{label}` cancelled before start; log {log}")
    env = {key: value for key, value in os.environ.items() if key not in _THREAD_VARIABLES}
    env.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    command = _cli_command(arguments)
    start = time.time()
    deadline = time.monotonic() + float(timeout)
    grace = DEFAULT_GRACE_SECONDS if cancel is None else cancel.grace_seconds
    with open(log, "a") as handle:
        handle.write(f"$ {label}\n")
        handle.flush()
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            while True:
                if cancel is not None and cancel.cancelled:
                    _terminate_group(process, grace=grace)
                    handle.write(f"[cancelled] {label}\n")
                    handle.flush()
                    raise BuildCancelled(f"`{label}` cancelled; log {log}")
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    _terminate_group(process, grace=grace)
                    raise RuntimeError(f"`{label}` exceeded {timeout} s; log {log}") from None
                try:
                    code = process.wait(timeout=min(0.05, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            if process.poll() is None:
                _terminate_group(process, grace=grace)
            raise
    if code != 0:
        raise RuntimeError(f"`{label}` exited {code}; log {log}")
    return time.time() - start


def build(name: str, cores: int, code: str | None = None, *, cancel: CancelScope | None = None) -> Path:
    """Build run `name` with `cores` CPUs into its cache location (atomically); return it. Reuses a complete run."""
    from .designs import DESIGNS

    final = location(name, code)
    if (final / "BUILT.json").exists():
        return final
    if cancel is not None and cancel.cancelled:
        raise BuildCancelled(f"build of {name} cancelled before start")
    CACHE.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=f"{final.name}.partial-{os.uname().nodename}-{os.getpid()}-", dir=CACHE))
    started = time.time()
    try:
        steps = DESIGNS[name].build(partial, cores=cores, scratch=scratch(), cancel=cancel)
    except BuildCancelled:
        (partial / "FAILED").write_text(f"build of {name} cancelled at {time.ctime()}\n")
        raise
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
