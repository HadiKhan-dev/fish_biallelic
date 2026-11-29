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

from haplotype_reconstruction.core.immutable import declare_immutable
from haplotype_reconstruction.engine import cpu, workers
from haplotype_reconstruction.engine.graph import Expansion, ResourceRequest, ResultRef, Task, TaskKey

_HOOK_MARKERS: list[str] = []
_HELD_BUFFERS: list[bytearray] = []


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


def pid_and_value(value: Any) -> tuple[int, Any]:
    return (os.getpid(), value)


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


def report_thread_arg(*, threads: int = 0) -> dict[str, int]:
    return {
        "arg": int(threads),
        "budget": int(cpu.current_budget().threads()),
        "claim": int(cpu.claim_threads()),
    }


def expand_sum(prefix: str, values: tuple[int, ...], *, affinity: str | None = None) -> Expansion:
    """Expand into child echo tasks and a gather that sums their ResultRefs."""
    children = tuple(
        Task(
            TaskKey("demo", f"{prefix}.c{i}", affinity or "run"),
            echo,
            args=(v,),
            resources=ResourceRequest(1, 1),
        )
        for i, v in enumerate(values)
    )
    gather = Task(
        TaskKey("demo", f"{prefix}.gather", affinity or "run"),
        sum_values,
        args=(tuple(ResultRef(child.key) for child in children),),
        affinity=affinity,
        resources=ResourceRequest(1, 1),
    )
    return Expansion(children, gather)


def sum_values(values: tuple[int, ...]) -> int:
    return sum(values)


def expand_kept_gather(tag: str, values: tuple[int, ...], affinity: str) -> Expansion:
    """Affinity task returning an Expansion whose gather carries local state and reads child ResultRefs."""
    state = {"tag": tag, "origin_pid": os.getpid()}
    children = tuple(
        Task(
            TaskKey("kept", f"{tag}.c{i}", affinity),
            echo,
            args=(v,),
            resources=ResourceRequest(1, 1),
        )
        for i, v in enumerate(values)
    )
    gather = Task(
        TaskKey("kept", f"{tag}.gather", affinity),
        finish_kept_gather,
        args=(state, tuple(ResultRef(child.key) for child in children)),
        affinity=affinity,
        resources=ResourceRequest(1, 1),
    )
    return Expansion(children, gather)


def finish_kept_gather(state: dict[str, Any], values: tuple[int, ...]) -> dict[str, Any]:
    return {
        "tag": state["tag"],
        "origin_pid": state["origin_pid"],
        "gather_pid": os.getpid(),
        "total": sum(values),
    }


def bad_expansion_duplicate_child() -> Expansion:
    key = TaskKey("bad", "dup", "run")
    child = Task(key, echo, args=(1,))
    gather = Task(TaskKey("bad", "g", "run"), echo, args=(0,))
    return Expansion((child, child), gather)


def bad_expansion_wrong_affinity() -> Expansion:
    child = Task(TaskKey("bad", "c", "c1"), echo, args=(1,))
    gather = Task(TaskKey("bad", "g", "c1"), echo, args=(0,), affinity="c2")
    return Expansion((child,), gather)


def retain_state(key: str, payload: Any) -> tuple[int, workers.ResidentRef]:
    ref = workers.retain(payload, key)
    return (os.getpid(), ref)


def read_retained(ref: workers.ResidentRef, *, release: bool = False) -> tuple[int, Any]:
    value = workers.resident_value(ref)
    if release:
        workers.release_resident(ref)
    return (os.getpid(), value)


def read_retained_expect_missing(ref: workers.ResidentRef) -> tuple[int, str]:
    try:
        workers.resident_value(ref)
        return (os.getpid(), "present")
    except Exception as error:
        return (os.getpid(), type(error).__name__)


def load_cached(key: str, marker: str) -> tuple[int, tuple[int, str]]:
    value = workers.resident_or_load(key, lambda: (os.getpid(), marker))
    return (os.getpid(), value)


def release_cached_namespace(namespace: str) -> int:
    workers.release_resident_namespace(namespace)
    return os.getpid()


def grow_private_and_return(nbytes: int, value: Any) -> tuple[int, Any]:
    """Allocate and touch private memory so RecyclingPolicy sees private RSS growth."""
    buf = bytearray(nbytes)
    for offset in range(0, nbytes, 4096):
        buf[offset] = 1
    _HELD_BUFFERS.append(buf)
    return (os.getpid(), value)


def check_readonly_input(array: np.ndarray) -> dict[str, Any]:
    """Verify a transported array arrives read-only with exact contents."""
    mutated = False
    try:
        array[0] = 0
        mutated = True
    except ValueError:
        mutated = False
    return {
        "pid": os.getpid(),
        "shape": list(array.shape),
        "dtype": array.dtype.str,
        "writeable": bool(array.flags.writeable),
        "mutated": mutated,
        "sum": float(array.sum()),
        "first": int(array.flat[0]),
        "last": int(array.flat[-1]),
    }


def make_large_reply(n_elements: int) -> np.ndarray:
    """Build and freeze a large immutable float64 array for worker -> coordinator reply transport."""
    array = np.arange(n_elements, dtype=np.float64)
    return declare_immutable(array)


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


def fill_shared_output_slice(reference: workers.SharedArrayRef, start: int, stop: int, fill_value: int) -> int:
    handle, array = workers.attach_shared_array(reference, track=False)
    try:
        array[start:stop] = fill_value
    finally:
        del array
        handle.close()
    return stop - start


def finish_shared_output(key: str, reference: workers.SharedArrayRef, counts: tuple[int, ...]) -> dict[str, Any]:
    handle, array = workers.attach_shared_array(reference, track=False)
    try:
        copied = array.copy()
    finally:
        del array
        handle.close()
    workers.release_output(key)
    return {"counts": list(counts), "values": copied.tolist()}


def expand_shared_output(length: int, key: str, affinity: str) -> Expansion:
    reference, view = workers.share_output((length,), np.int32, key)
    del view
    mid = length // 2
    children = (
        Task(TaskKey("out", f"{key}.p0", affinity), fill_shared_output_slice, args=(reference, 0, mid, 7)),
        Task(TaskKey("out", f"{key}.p1", affinity), fill_shared_output_slice, args=(reference, mid, length, 13)),
    )
    gather = Task(
        TaskKey("out", f"{key}.gather", affinity),
        finish_shared_output,
        args=(key, reference, tuple(ResultRef(c.key) for c in children)),
        affinity=affinity,
    )
    return Expansion(children, gather)


def isolated_return(x: int, *, scale: int = 2) -> int:
    return x * scale


def isolated_raise(message: str) -> None:
    raise ValueError(message)


def raise_claim_busy(reason: str) -> None:
    from haplotype_reconstruction.store.protocol import ClaimBusy

    raise ClaimBusy(reason)


def audit_hook_install(log_dir: str) -> None:
    """Explicit developer compile-audit hook installed via ``worker_hooks`` (ENG-28)."""
    from numba.core.dispatcher import Dispatcher

    original = Dispatcher.compile
    if getattr(original, "_test_audit_installed", False):
        return

    def audited(self, sig):
        result = original(self, sig)
        decl = getattr(self, "kernel_declaration", None)
        if decl is not None:
            declared = set(decl.overloads)
            actual = tuple(result.signature.args)
            if actual not in declared:
                path = Path(log_dir) / f"audit.{os.getpid()}.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as handle:
                    handle.write(f"{decl.module}.{decl.function}:{actual}\n")
        return result

    audited._test_audit_installed = True  # type: ignore[attr-defined]
    Dispatcher.compile = audited  # type: ignore[method-assign]
