"""Per-host shared Numba kernel cache for test workers.

`tests/run_suite.py` calls `prepare(cores)` once before starting pytest-xdist workers:
1. Chooses a host- and code-keyed directory under `runs.scratch() / "kernels"` (node-local `/local` when writable).
2. Imports every package module that declares `@kernel(cache=True)` and finds which declared overloads are missing
   from the host cache.
3. Compiles missing overloads in parallel across `cores` spawned worker processes using the package's compile task.
4. Exports `HR_SUITE_KERNEL_CACHE` so every xdist worker loads compiled machine code directly from disk instead of
   recompiling per worker.
"""

from __future__ import annotations

import fcntl
import heapq
import importlib
import multiprocessing
import os
import re
import shutil
import socket
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "haplotype_reconstruction"
# Matches haplotype_reconstruction.engine.kernels.KERNEL_CACHE_BYTES (2 GiB per host root).
KERNEL_CACHE_BYTES = 2 << 30
# Lock file descriptors held shared (LOCK_SH) by this process until exit: lock path -> fd.
_IN_USE: dict[str, int] = {}


def apply_numerical_env() -> None:
    """Apply the package's numerical policy before Numba is imported."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["NUMBA_DISABLE_INTEL_SVML"] = "1"
    os.environ["NUMBA_THREADING_LAYER"] = "omp"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"


def suite_cache_key() -> str:
    """Stable key for this package tree, Python/NumPy/Numba stack, numerical env, and host CPU."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from haplotype_reconstruction.engine.kernels import package_cache_key

    return package_cache_key()


def _hold(lock: Path) -> None:
    """Hold a shared advisory lock on ``lock`` for this process's lifetime and touch its mtime.

    Uses the same ``<host_root>/<key>.lock`` convention as ``engine.kernels._hold`` so concurrent
    suite runs and CLI builds never prune an active kernel cache directory.
    """
    key = str(lock)
    if key not in _IN_USE:
        descriptor = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH)
        except OSError:  # filesystem without locks: cache still works; _prune keeps locked/unsupported dirs
            pass
        _IN_USE[key] = descriptor
        try:
            os.utime(lock)
        except OSError:
            pass


def _cache_bytes(directory: Path) -> int:
    total = 0
    for parent, _, names in os.walk(directory):
        for name in names:
            try:
                total += os.lstat(os.path.join(parent, name)).st_size
            except FileNotFoundError:
                pass
    return total


def _prune(root: Path, keep: str, *, max_bytes: int = KERNEL_CACHE_BYTES) -> int:
    """Remove least-recently-used idle host caches under ``root`` until total size fits ``max_bytes``.

    Acquires ``LOCK_EX | LOCK_NB`` on each candidate's ``<name>.lock`` before ``shutil.rmtree`` so
    an active cache held by any process (``LOCK_SH`` via ``_hold`` or ``engine.kernels._hold``) is
    never deleted. Lock files stay in place so concurrent processes always agree on the lock inode.
    """
    if not root.is_dir():
        return 0
    sizes = {
        entry.name: _cache_bytes(Path(entry.path))
        for entry in os.scandir(root)
        if entry.is_dir(follow_symlinks=False)
    }
    total = sum(sizes.values())
    if total <= max_bytes:
        return 0

    def last_use(name: str) -> float:
        try:
            return os.stat(root / f"{name}.lock").st_mtime
        except FileNotFoundError:
            return 0.0

    removed = 0
    for name in sorted((name for name in sizes if name != keep), key=last_use):
        if total <= max_bytes:
            break
        descriptor = os.open(root / f"{name}.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:  # active in another process or filesystem without flock: keep it
            os.close(descriptor)
            continue
        try:
            shutil.rmtree(root / name, ignore_errors=True)
            total -= sizes[name]
            removed += 1
        finally:
            os.close(descriptor)  # releases LOCK_EX
    return removed


def cache_dir_for_host(key: str | None = None, *, base: Path | None = None, prune: bool = True) -> Path:
    """Return (and create) the per-host cache directory for ``key``, holding its shared lock and pruning idle caches."""
    from .runs import scratch

    host = re.sub(r"[^A-Za-z0-9_.-]", "_", socket.gethostname())
    resolved_key = key or suite_cache_key()
    root = (scratch() / "kernels" if base is None else Path(base)) / host
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    _hold(root / f"{resolved_key}.lock")
    directory = root / resolved_key
    directory.mkdir(mode=0o700, exist_ok=True)
    if prune:
        try:
            _prune(root, resolved_key)
        except OSError:  # pruning only bounds storage
            pass
    return directory


def kernel_modules() -> list[str]:
    """Every module under haplotype_reconstruction that declares at least one `@kernel(`."""
    modules = []
    for path in sorted(PACKAGE.rglob("*.py")):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "@kernel(" in text:
            modules.append(path.relative_to(ROOT).with_suffix("").as_posix().replace("/", "."))
    return modules


def _compile_worker(key: tuple[str, str], signature: bytes) -> tuple[int, float]:
    """Compile one declared overload using the same failure checks as package warm-up."""
    import numba

    from haplotype_reconstruction.engine.kernels import compile_kernel

    # A cached parallel callee needs its OpenMP symbols even if this overload is serial.
    # The package's graph workers initialize this same runtime at startup.
    numba.set_num_threads(1)
    importlib.import_module(key[0])
    started = time.perf_counter()
    _, compiled, _ = compile_kernel(key, signature, signature)
    return compiled, time.perf_counter() - started


def prepare(cores: int) -> tuple[Path, dict[str, Any]]:
    """Warm all declared cacheable overloads on this host using up to `cores` worker processes."""
    apply_numerical_env()
    started = time.perf_counter()
    directory = cache_dir_for_host()
    os.environ["NUMBA_CACHE_DIR"] = str(directory)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import numba
    from numba.core.registry import cpu_target
    from numba.core.serialize import dumps
    from haplotype_reconstruction.core.kernels import declarations
    from haplotype_reconstruction.engine.kernels import _cached_overloads, estimate_compile_plan

    numba.config.CACHE_DIR = str(directory)
    for mod in kernel_modules():
        importlib.import_module(mod)

    target = cpu_target.target_context.codegen().magic_tuple()
    present = _cached_overloads(directory, target)

    # Split missing overloads into individual tasks scheduled bottom-up by upward LPT priority.
    all_entries = declarations()
    total_declared = 0
    already_cached = 0
    missing_by_key: dict[tuple[str, str], list[bytes]] = {}
    for entry in all_entries:
        if not entry.cache or not entry.overloads:
            continue
        key = (entry.module, entry.function)
        sigs = set(entry.overloads)
        total_declared += len(sigs)
        missing = sorted(sigs - present.get(key, set()), key=str)
        already_cached += len(sigs) - len(missing)
        if missing:
            missing_by_key[key] = [dumps((sig,)) for sig in missing]

    total_tasks = sum(len(items) for items in missing_by_key.values())
    compiled = 0
    slowest: list[tuple[float, str]] = []
    if total_tasks:
        deps_all, upward_priority, _ = estimate_compile_plan(all_entries)
        active_keys = set(missing_by_key)
        missing_deps = {k: 0 for k in active_keys}
        parents: dict[tuple[str, str], list[tuple[str, str]]] = {k: [] for k in active_keys}
        for k in active_keys:
            for dep in deps_all.get(k, ()):
                if dep in active_keys:
                    missing_deps[k] += 1
                    parents[dep].append(k)
        for k in parents:
            parents[k].sort()

        remaining_overloads = {k: len(items) for k, items in missing_by_key.items()}
        ready: list[tuple[float, tuple[str, str], int, bytes]] = []
        unpushed = set(active_keys)

        def push_key(k: tuple[str, str]) -> None:
            prio = -upward_priority.get(k, 0.0)
            for idx, sig in enumerate(missing_by_key[k]):
                heapq.heappush(ready, (prio, k, idx, sig))

        for k in sorted(active_keys):
            if missing_deps[k] == 0:
                push_key(k)
                unpushed.remove(k)

        workers = max(1, min(int(cores), total_tasks))
        ctx = multiprocessing.get_context("spawn")
        timings: list[tuple[float, str]] = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            in_flight: dict[Future[tuple[int, float]], tuple[str, str]] = {}
            while ready or in_flight or unpushed:
                if not ready and not in_flight and unpushed:
                    for k in sorted(unpushed):
                        push_key(k)
                    unpushed.clear()
                while ready and len(in_flight) < workers:
                    _, k, _, sig = heapq.heappop(ready)
                    in_flight[pool.submit(_compile_worker, k, sig)] = k
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in done:
                    k = in_flight.pop(future)
                    n_comp, dt = future.result()
                    compiled += n_comp
                    if n_comp:
                        timings.append((dt, f"{k[0].removeprefix('haplotype_reconstruction.')}:{k[1]}"))
                    remaining_overloads[k] -= 1
                    if remaining_overloads[k] == 0:
                        for parent in parents[k]:
                            missing_deps[parent] -= 1
                            if missing_deps[parent] == 0 and parent in unpushed:
                                push_key(parent)
                                unpushed.remove(parent)
        timings.sort(key=lambda item: (-item[0], item[1]))
        slowest = [(round(dt, 2), label) for dt, label in timings[:10]]

    if compiled:
        try:
            _prune(directory.parent, directory.name)
        except OSError:  # pruning only bounds storage
            pass

    elapsed = time.perf_counter() - started
    stats = dict(
        cache_dir=str(directory),
        declared=total_declared,
        cached=already_cached,
        compiled=compiled,
        seconds=elapsed,
        slowest=slowest,
    )
    return directory, stats


_GUARDS_INSTALLED = False


def activate_in_worker(*, eager: bool = False) -> None:
    """Install cache guards/locks once and enable disk caches on all `@kernel(cache=True)` dispatchers.

    When ``eager=True`` (used in ``tests/conftest.py:pytest_configure`` when ``HR_SUITE_KERNEL_CACHE``
    is set), imports ``haplotype_reconstruction.core.kernels`` immediately and arms sticky
    ``enable_caches(cache_dir)`` before any session fixture or test imports kernel modules.
    """
    global _GUARDS_INSTALLED
    suite_cache = os.environ.get("HR_SUITE_KERNEL_CACHE")
    cache_dir = suite_cache or os.environ.get("NUMBA_CACHE_DIR")
    if not cache_dir:
        return
    if suite_cache:
        cache_path = Path(suite_cache)
        if cache_path.parent.is_dir():
            try:
                _hold(cache_path.parent / f"{cache_path.name}.lock")
            except OSError:
                pass
    if not eager and "numba" not in sys.modules and "haplotype_reconstruction.core.kernels" not in sys.modules:
        return
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import numba
    from haplotype_reconstruction.core.kernels import enable_caches
    from haplotype_reconstruction.engine.kernels import (
        install_cache_path_check_once,
        install_compile_lock,
        install_signature_guard,
    )

    if getattr(numba.config, "CACHE_DIR", None) != cache_dir:
        numba.config.CACHE_DIR = cache_dir
    if not _GUARDS_INSTALLED:
        numba.set_num_threads(1)
        install_signature_guard()
        install_compile_lock()
        install_cache_path_check_once()
        _GUARDS_INSTALLED = True
    enable_caches(cache_dir)
