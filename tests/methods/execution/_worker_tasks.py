"""Importable module-level task functions and hooks for process-pool and isolated tests.

Forkserver workers and ``engine.runtime.isolated`` refuse ``__main__`` and local callables (AGENTS 4.5,
``engine/scheduler.py``). Keeping test tasks in this plain module avoids polluting ``_builders.py`` with numerical
imports and defines no ``@kernel(cache=True)`` declarations (so ``engine.kernels.check_closure`` stays clean).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from haplotype_reconstruction.engine import workers
from haplotype_reconstruction.engine.graph import Expansion, ResourceRequest, ResultRef, Task, TaskKey

_HOOK_MARKERS: list[str] = []


def worker_hook_record(marker: str) -> None:
    """Worker hook registered via ``runtime.start(..., worker_hooks=...)``."""
    _HOOK_MARKERS.append(str(marker))


def report_runtime_info() -> dict[str, Any]:
    """Inspect numerical policy and worker hooks inside a forkserver worker or isolated process."""
    import numba

    try:
        layer = numba.threading_layer()
    except ValueError:
        layer = numba.config.THREADING_LAYER
    return {
        "pid": os.getpid(),
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "openblas": os.environ.get("OPENBLAS_NUM_THREADS"),
        "mkl": os.environ.get("MKL_NUM_THREADS"),
        "svml_disabled": bool(numba.config.DISABLE_INTEL_SVML),
        "threading_layer": layer,
        "numba_max_threads": int(numba.config.NUMBA_NUM_THREADS),
        "numba_threads": int(numba.get_num_threads()),
        "cache_dir": str(getattr(numba.config, "CACHE_DIR", "")),
        "hooks": list(_HOOK_MARKERS),
    }


def echo(value: Any) -> Any:
    return value


def add(a: int, b: int) -> int:
    return a + b


def sleep_and_value(seconds: float, value: Any) -> tuple[int, Any]:
    time.sleep(seconds)
    return (os.getpid(), value)


def record_order(log_path: str, label: str, value: Any) -> Any:
    """Append ``label`` to ``log_path`` and return ``value`` (for deterministic single-worker order checks)."""
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(f"{label}\n")
    return value


def fail_with(message: str) -> None:
    raise ValueError(message)


def abort_process(code: int) -> None:
    os._exit(int(code))


def write_checkpoint_record(path: str, key: str, value: Any) -> str:
    """Publish a real checkpoint record from inside a graph task."""
    from haplotype_reconstruction.store.container import CheckpointFile

    CheckpointFile(Path(path), kind="contig", name="c1").put(key, value)
    return key


def load_cached_concurrently(key: str, marker: str, other: str) -> tuple[int, tuple[int, str]]:
    """Both lanes must be active to require distinct workers, even on a cold forkserver."""
    Path(marker + ".ready").touch()
    deadline = time.monotonic() + 10.0
    while not Path(other + ".ready").is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"the other contig {other} never started")
        time.sleep(0.005)
    return load_cached(key, marker)


def load_cached(key: str, marker: str) -> tuple[int, tuple[int, str]]:
    value = workers.resident_or_load(key, lambda: (os.getpid(), marker))
    return (os.getpid(), value)


def _inspect_shared_array(array: np.ndarray) -> dict[str, Any]:
    mutated = False
    try:
        array.flat[0] = 0
        mutated = True
    except ValueError:
        mutated = False
    return {
        "shape": list(array.shape),
        "dtype": array.dtype.str,
        "writeable": bool(array.flags.writeable),
        "c_contiguous": bool(array.flags.c_contiguous),
        "f_contiguous": bool(array.flags.f_contiguous),
        "mutated": mutated,
        "sum": float(array.sum()),
    }


def read_shared_value(reference: workers.SharedValue) -> dict[str, Any]:
    return workers.call_shared(reference, _inspect_shared_array)


def release_shared_and_collect(reference: workers.SharedValue, results: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    workers.release_shared_value(reference)
    return list(results)


def expand_with_shared_value(array: np.ndarray, key: str, count: int, affinity: str) -> Expansion:
    reference = workers.share_value(array, key)
    children = tuple(
        Task(
            TaskKey("shared", f"{key}.r{i}", affinity),
            read_shared_value,
            args=(reference,),
            resources=ResourceRequest(1, 1),
        )
        for i in range(count)
    )
    gather = Task(
        TaskKey("shared", f"{key}.gather", affinity),
        release_shared_and_collect,
        args=(reference, tuple(ResultRef(child.key) for child in children)),
        affinity=affinity,
        resources=ResourceRequest(1, 1),
    )
    return Expansion(children, gather)


def isolated_return(x: int, *, scale: int = 2) -> int:
    return x * scale


def isolated_raise(message: str) -> None:
    raise ValueError(message)
