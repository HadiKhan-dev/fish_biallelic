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

import hashlib
import importlib
import multiprocessing
import os
import re
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "haplotype_reconstruction"


def apply_numerical_env() -> None:
    """Apply the package's numerical policy before Numba is imported."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["NUMBA_DISABLE_INTEL_SVML"] = "1"
    os.environ["NUMBA_THREADING_LAYER"] = "omp"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"


def _host_cpu_model() -> str:
    try:
        from haplotype_reconstruction.engine.kernels import _host_cpu_model as pkg_cpu

        return pkg_cpu()
    except Exception:
        return os.uname().machine


def suite_cache_key() -> str:
    """Stable key for this package tree, Python/NumPy/Numba stack, numerical env, and host CPU."""
    from .runs import code_digest

    digest = hashlib.sha256()

    def add(*values):
        for value in values:
            digest.update(str(value).encode("utf-8", "surrogateescape") + b"\0")

    add(str(PACKAGE.resolve()), code_digest(), sys.version, sys.implementation.cache_tag, getattr(sys, "abiflags", ""))
    for name in ("numpy", "numba", "llvmlite"):
        add(name, metadata.version(name))
    for name in sorted(os.environ):
        if name.startswith("NUMBA_") and name not in {"NUMBA_CACHE_DIR", "NUMBA_NUM_THREADS", "NUMBA_THREADING_LAYER"}:
            add(name, os.environ[name])
    add(_host_cpu_model())
    return digest.hexdigest()[:24]


def cache_dir_for_host(key: str | None = None) -> Path:
    """Return (and create) the per-host cache directory for `key`."""
    from .runs import scratch

    host = re.sub(r"[^A-Za-z0-9_.-]", "_", socket.gethostname())
    resolved_key = key or suite_cache_key()
    directory = scratch() / "kernels" / host / resolved_key
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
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


def _compile_worker(key: tuple[str, str], signature: bytes) -> int:
    """Compile one declared overload using the same failure checks as package warm-up."""
    import numba

    from haplotype_reconstruction.engine.kernels import compile_kernel

    # A cached parallel callee needs its OpenMP symbols even if this overload is serial.
    # The package's graph workers initialize this same runtime at startup.
    numba.set_num_threads(1)
    importlib.import_module(key[0])
    _, compiled, _ = compile_kernel(key, signature, signature)
    return compiled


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
    from haplotype_reconstruction.engine.kernels import _cached_overloads

    numba.config.CACHE_DIR = str(directory)
    for mod in kernel_modules():
        importlib.import_module(mod)

    target = cpu_target.target_context.codegen().magic_tuple()
    present = _cached_overloads(directory, target)

    # Split missing overloads into individual tasks to distribute expensive compiles across workers.
    total_declared = 0
    already_cached = 0
    tasks = []
    for entry in declarations():
        if not entry.cache or not entry.overloads:
            continue
        key = (entry.module, entry.function)
        sigs = set(entry.overloads)
        total_declared += len(sigs)
        missing = sorted(sigs - present.get(key, set()), key=str)
        already_cached += len(sigs) - len(missing)
        for sig in missing:
            tasks.append((key, dumps((sig,))))

    compiled = 0
    if tasks:
        workers = max(1, min(int(cores), len(tasks)))
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = [pool.submit(_compile_worker, key, sig) for key, sig in tasks]
            for future in as_completed(futures):
                compiled += future.result()

    elapsed = time.perf_counter() - started
    stats = dict(
        cache_dir=str(directory),
        declared=total_declared,
        cached=already_cached,
        compiled=compiled,
        seconds=elapsed,
    )
    return directory, stats


_GUARDS_INSTALLED = False


def activate_in_worker() -> None:
    """Install cache guards/locks once and enable disk caches on all imported `@kernel(cache=True)` dispatchers."""
    global _GUARDS_INSTALLED
    cache_dir = os.environ.get("HR_SUITE_KERNEL_CACHE") or os.environ.get("NUMBA_CACHE_DIR")
    if not cache_dir:
        return
    if "numba" not in sys.modules and "haplotype_reconstruction.core.kernels" not in sys.modules:
        return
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
    enable_caches()
