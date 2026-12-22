"""Apply numerical policy only at an explicit application or worker boundary.

The isolated entry starts a clean Python interpreter before unpickling user tasks.
Forkserver preload names and hooks are caller-supplied; no stage names occur here.
Memory observations support process bootstrap and pressure admission (ENG-19/25).
"""

from __future__ import annotations

import base64
import importlib
import logging
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, cast

from ..core.errors import ResourceError, SettingsError

__all__ = [
    "affinity_cpus",
    "automatic_cpus",
    "configure_worker",
    "start",
    "start_run",
    "RunSettings",
    "WorkerSettings",
    "worker_settings",
    "current_settings",
    "apply_worker_settings",
    "isolated",
    "warm_kernels",
    "kernel_run",
    "start_forkserver",
    "signal_boundary",
    "RunInterrupted",
    "resident_bytes",
    "memory_pressure",
    "profiling",
    "task_boundary",
]
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
BASE_PRELOAD = ("numpy", "numba", "scipy")
THREADING_LAYER = "omp"


def _worker_env_updates(max_threads: int | None) -> dict[str, str]:
    updates = {name: "1" for name in _THREAD_VARIABLES}
    updates.update(NUMBA_DISABLE_INTEL_SVML="1", NUMBA_THREADING_LAYER=THREADING_LAYER, OMP_WAIT_POLICY="PASSIVE")
    if max_threads is not None:
        updates["NUMBA_NUM_THREADS"] = str(max_threads)
    return updates


def _is_importable(function: Any) -> bool:
    return (
        getattr(function, "__module__", None) != "__main__"
        and "<locals>" not in getattr(function, "__qualname__", "")
    )


def _fallback_failure(error: BaseException, source: BaseException, *, trace: str | None = None) -> RuntimeError:
    """Build a picklable RuntimeError preserving publish timing attributes when an exception cannot be pickled."""
    message = f"{type(error).__name__}: {error}"
    fallback = RuntimeError(f"{message}\n{trace}" if trace is not None else message)
    for attr in ("publish_lock_wait_seconds", "publish_fsync_seconds"):
        value = getattr(source, attr, None)
        if value is not None:
            setattr(fallback, attr, value)
    return fallback


def affinity_cpus() -> int:
    """Return the process's available CPUs from affinity, then the OS CPU count."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    return max(1, int(count))


def _cgroup_mounts(controller: str, legacy: bool) -> Iterator[tuple[PurePosixPath, Path]]:
    """Cgroup hierarchy roots and their visible mount points for ``controller``, including subtree mounts."""
    try:
        entries = Path("/proc/self/mountinfo").read_text(errors="surrogateescape").splitlines()
    except OSError:
        entries = []
    found = False
    for entry in entries:
        before, _, after = entry.partition(" - ")
        fields, fs = before.split(), after.split()
        if len(fields) < 5 or len(fs) < 3:
            continue
        if legacy:
            if fs[0] != "cgroup" or controller not in fs[2].split(","):
                continue
        elif fs[0] != "cgroup2":
            continue
        # The kernel escapes whitespace and backslashes in mountinfo path fields.
        root, point = (
            f.replace(r"\040", " ").replace(r"\011", "\t").replace(r"\012", "\n").replace(r"\134", "\\")
            for f in fields[3:5]
        )
        yield PurePosixPath(root), Path(point)
        found = True
    if not found:
        if legacy:
            names = ("cpu", "cpu,cpuacct", "cpuacct,cpu") if controller == "cpu" else (controller,)
        else:
            names = ("",)
        for name in names:
            yield PurePosixPath("/"), Path("/sys/fs/cgroup") / name


def _cpu_mounts(legacy: bool) -> Iterator[tuple[PurePosixPath, Path]]:
    """CPU hierarchy roots and their visible mount points, including subtree mounts."""
    yield from _cgroup_mounts("cpu", legacy)


def _memory_mounts(legacy: bool) -> Iterator[tuple[PurePosixPath, Path]]:
    """Memory hierarchy roots and their visible mount points, including subtree mounts."""
    yield from _cgroup_mounts("memory", legacy)


def _cgroup_directories(
    path: PurePosixPath, mounts: list[tuple[PurePosixPath, Path]], pid: str
) -> Iterator[tuple[Path, Path]]:
    """Yield ``(leaf_directory, mount_point)`` pairs for ``path``, including private cgroupns fallback."""
    matched = False
    for root, point in mounts:
        if not path.is_relative_to(root):
            continue
        matched = True
        yield point / path.relative_to(root), point
    if not matched and path.is_absolute():
        # Inside a private cgroup namespace (CLONE_NEWCGROUP), /proc/self/cgroup is virtualized
        # relative to the namespace root while mountinfo reports the host subtree as mnt_root.
        # Probe candidate subtree mounts and confirm our PID sits in cgroup.procs (when readable)
        # so unrelated visible mounts on a host are not applied.
        relative = path.relative_to("/")
        for root, point in mounts:
            if root == PurePosixPath("/"):
                continue
            directory = point / relative
            if not directory.is_dir():
                continue
            try:
                procs = (directory / "cgroup.procs").read_text().split()
            except FileNotFoundError:
                continue
            except OSError:
                pass
            else:
                if pid not in procs:
                    continue
            yield directory, point


def _walk_cpu_quota(directory: Path, point: Path, legacy: bool, available: int) -> int:
    while True:
        try:
            if legacy:
                quota = int((directory / "cpu.cfs_quota_us").read_text())
                period = int((directory / "cpu.cfs_period_us").read_text())
            else:
                quota, period = map(int, (directory / "cpu.max").read_text().split())
            if quota > 0 and period > 0:
                available = min(available, (quota + period - 1) // period)
        except (OSError, ValueError):
            # An unlimited ("max") or unreadable leaf can still have a bounded parent.
            pass
        if directory == point or directory.parent == directory:
            break
        directory = directory.parent
    return available


def automatic_cpus() -> int:
    """Size automatic runs to affinity and the tightest visible CPU bandwidth quota.

    A fractional CPU can run concurrently for part of a period, so round up to
    use that capacity. Explicit requests remain constrained only by affinity.
    """
    available = affinity_cpus()
    try:
        entries = Path("/proc/self/cgroup").read_text(errors="surrogateescape").splitlines()
    except OSError:
        return available
    pid = str(os.getpid())
    for entry in entries:
        fields = entry.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, group = fields
        legacy = "cpu" in controllers.split(",")
        if controllers and not legacy:
            continue
        path = PurePosixPath(group)
        if ".." in path.parts:
            continue
        mounts = list(_cpu_mounts(legacy))
        for directory, point in _cgroup_directories(path, mounts, pid):
            available = _walk_cpu_quota(directory, point, legacy, available)
    return available


def configure_worker(max_threads: int) -> None:
    """Set the numerical policy before a fresh worker imports task modules.

    If Numba was already initialized, refuse incompatible settings rather than
    silently changing numerical execution. The caller owns its cache directory.
    """
    from threadpoolctl import threadpool_info

    for library in threadpool_info():
        if library["user_api"] == "blas" and library["num_threads"] != 1:
            raise SettingsError(f"{library['internal_api']} has {library['num_threads']} BLAS threads; expected 1")
    numba = sys.modules.get("numba")
    if numba is not None:
        if not numba.config.DISABLE_INTEL_SVML:
            raise SettingsError("Numba SVML is enabled; the numerical policy requires scalar libm")
        try:
            layer = numba.threading_layer()
        except ValueError:
            layer = numba.config.THREADING_LAYER
        if layer not in ("omp", "default"):
            raise SettingsError(f"Numba threading layer {layer!r}; expected 'omp'")
        if max_threads > numba.config.NUMBA_NUM_THREADS:
            raise ResourceError(f"Numba pool has {numba.config.NUMBA_NUM_THREADS} threads; task needs {max_threads}")
    os.environ.update(_worker_env_updates(None if numba is not None else max_threads))
    if numba is not None:
        numba.config.THREADING_LAYER = THREADING_LAYER


def _inactive_file_bytes(directory: Path, version1: bool) -> int:
    """Reclaimable inactive file cache charged to a cgroup (hierarchical total in v1)."""
    key = "total_inactive_file" if version1 else "inactive_file"
    try:
        for line in (directory / "memory.stat").read_text().splitlines():
            name, _, value = line.partition(" ")
            if name == key:
                return int(value)
    except (OSError, ValueError):
        pass
    return 0


# Bounded statm-gated PSS cache: pid -> (statm_rss_bytes, statm_shared_bytes, monotonic_s, pss_bytes).
# Avoids walking kernel page tables (/proc/<pid>/smaps_rollup) on every 0.5s sample for unchanged workers (F227).
_PSS_CACHE: dict[int, tuple[int, int, float, int]] = {}
_PSS_CACHE_TTL_SECONDS = 5.0
_PSS_CACHE_MIN_DELTA_BYTES = 4 << 20


def _read_statm_bytes(pid: int, page_size: int) -> tuple[int, int] | None:
    try:
        with open(f"/proc/{pid}/statm", "rb") as handle:
            parts = handle.readline().split()
        if len(parts) >= 3:
            return int(parts[1]) * page_size, int(parts[2]) * page_size
        if len(parts) >= 2:
            return int(parts[1]) * page_size, 0
    except (OSError, ValueError, IndexError):
        return None
    return None


def _read_smaps_pss_bytes(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/smaps_rollup", "rb") as handle:
            for line in handle:
                if line.startswith(b"Pss:"):
                    return int(line.split()[1]) << 10
    except (OSError, ValueError, IndexError):
        pass
    return None


def _process_pss_bytes(pid: int, page_size: int, *, now: float | None = None) -> int | None:
    """Proportional Set Size (PSS) in bytes from /proc/<pid>/smaps_rollup (statm-gated cache), fallback VmRSS."""
    statm = _read_statm_bytes(pid, page_size)
    if statm is not None:
        rss, shared = statm
        ts = time.monotonic() if now is None else now
        cached = _PSS_CACHE.get(pid)
        if cached is not None:
            prev_rss, prev_shared, prev_ts, prev_pss = cached
            tol = max(_PSS_CACHE_MIN_DELTA_BYTES, prev_rss >> 5)
            if (
                ts - prev_ts < _PSS_CACHE_TTL_SECONDS
                and abs(rss - prev_rss) <= tol
                and abs(shared - prev_shared) <= tol
            ):
                return max(0, prev_pss + (rss - prev_rss))
        pss = _read_smaps_pss_bytes(pid)
        if pss is not None:
            _PSS_CACHE[pid] = (rss, shared, ts, pss)
            return pss
        return rss
    return _read_smaps_pss_bytes(pid)


def resident_bytes() -> int:
    """This process's current proportional resident set size in bytes (0 where /proc is unavailable)."""
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError):
        return 0
    return _process_pss_bytes(os.getpid(), page_size) or 0


def _process_tree_rss_bytes(root: int | None = None) -> int:
    """Sum Proportional Set Size (PSS, fallback VmRSS) in bytes across this run's process tree from /proc."""
    if root is None:
        root = os.getpid()
        from .memory import current_governor, process_alive

        governor = current_governor()
        if governor is not None and not governor._owner:
            owner_pid, owner_started = governor.owner
            if process_alive(owner_pid, owner_started):
                root = owner_pid
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError):
        return 0
    now = time.monotonic()
    pending, seen, total = [root], set(), 0
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        used = _process_pss_bytes(pid, page_size, now=now)
        if used is None:
            _PSS_CACHE.pop(pid, None)
            continue
        total += used
        try:
            with os.scandir(f"/proc/{pid}/task") as entries:
                for entry in entries:
                    try:
                        with open(f"/proc/{pid}/task/{entry.name}/children", "rb") as ch:
                            raw = ch.read()
                        if raw:
                            pending.extend(map(int, raw.split()))
                    except (OSError, ValueError):
                        continue
        except OSError:
            continue
    if len(_PSS_CACHE) > 256:
        for stale_pid in list(_PSS_CACHE):
            if stale_pid not in seen:
                cached_pss = _PSS_CACHE.get(stale_pid)
                if cached_pss is not None and now - cached_pss[2] >= _PSS_CACHE_TTL_SECONDS:
                    _PSS_CACHE.pop(stale_pid, None)
    return total


def _walk_memory_pressure(
    directory: Path, point: Path, version1: bool, groups: list[tuple[bool, int, int]]
) -> None:
    while True:
        try:
            cap = int((directory / ("memory.limit_in_bytes" if version1 else "memory.max")).read_text())
            used = int((directory / ("memory.usage_in_bytes" if version1 else "memory.current")).read_text())
            if 0 < cap < 1 << 60:
                used = max(0, used - _inactive_file_bytes(directory, version1))
                groups.append((directory.name.startswith("job_"), cap, used))
        except (OSError, ValueError):
            pass
        if directory == point or directory.parent == directory:
            break
        directory = directory.parent


def _slurm_memory_cap_bytes() -> int | None:
    """Slurm job memory allocation cap in bytes from SLURM_MEM_PER_NODE or SLURM_MEM_PER_CPU."""
    slurm_node = os.environ.get("SLURM_MEM_PER_NODE", "")
    if slurm_node.isdigit() and int(slurm_node) > 0:
        return int(slurm_node) << 20
    slurm_cpu = os.environ.get("SLURM_MEM_PER_CPU", "")
    if slurm_cpu.isdigit() and int(slurm_cpu) > 0:
        cpus = None
        for raw in (os.environ.get("SLURM_CPUS_ON_NODE", ""), os.environ.get("SLURM_CPUS_PER_TASK", "")):
            if raw.isdigit() and int(raw) > 0:
                cpus = int(raw)
                break
        if cpus is None:
            cpus = affinity_cpus()
        return (int(slurm_cpu) * cpus) << 20
    return None


def memory_pressure() -> tuple[int, int, int] | None:
    """(working set, capacity, available bytes) for this job, with MemAvailable fallback.

    Prefer the enclosing Slurm job cgroup (including all steps), then the tightest bounded cgroup. Inactive file
    cache is reclaimable and excluded, in both v1 and v2. Physical node availability remains an independent
    bound when another job consumes memory. A configured lower run limit is applied by the governor.
    """
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                info[key] = int(value.split()[0]) * 1024
                if len(info) == 2:
                    break
    except (OSError, ValueError, IndexError):
        pass
    groups: list[tuple[bool, int, int]] = []
    try:
        entries = Path("/proc/self/cgroup").read_text(errors="surrogateescape").splitlines()
    except OSError:
        entries = []
    pid = str(os.getpid())
    for entry in entries:
        fields = entry.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, relative = fields
        v1 = "memory" in controllers.split(",")
        if not v1 and controllers:
            continue
        path = PurePosixPath(relative)
        if ".." in path.parts:
            continue
        mounts = list(_memory_mounts(v1))
        for directory, point in _cgroup_directories(path, mounts, pid):
            _walk_memory_pressure(directory, point, v1, groups)
    if groups:
        jobs = [g for g in groups if g[0]]
        _, cap, used = min(jobs or groups, key=lambda g: g[1])
        available = min((c - u for _, c, u in groups))
        available = min(available, info.get("MemAvailable", cap))
        return (used, cap, max(0, available))
    if "MemTotal" in info and "MemAvailable" in info:
        cap, available = (info["MemTotal"], info["MemAvailable"])
        slurm_cap = _slurm_memory_cap_bytes()
        if slurm_cap is not None:
            cap = min(cap, slurm_cap)
        used = _process_tree_rss_bytes()
        available = max(0, min(available, cap - used))
        return (used, cap, available)
    return None


@dataclass(frozen=True)
class RunSettings:
    """Picklable operational settings, fixed before a runtime starts its workers."""

    cores: int
    profile: bool = False
    preload: tuple[str, ...] = ()
    worker_hooks: tuple[tuple[str, tuple[Any, ...]], ...] = ()
    cache_directory: str | None = None
    code_roots: tuple[str, ...] = ()
    closure_modules: tuple[str, ...] = ()
    # Minimum seconds between two snapshots of one long unit's partial progress (store.progress; 0: every boundary;
    # None: store.progress.PROGRESS_SECONDS).
    progress_seconds: float | None = None
    cache_key: str | None = None


@dataclass(frozen=True)
class WorkerSettings:
    run: RunSettings
    governor_handle: str


_RUN: RunSettings | None = None
_BOOTSTRAP_DIRECTORY: tempfile.TemporaryDirectory | None = None
_CHECKED_DECLARATIONS: tuple[Any, ...] | None = None
_CACHED_BOUNDARY: tuple[Any, ...] | None = None


class _VersionedDict(dict):
    """Dict tracking mutations via a monotonic version counter for O(1) task_boundary checks."""

    __slots__ = ("version",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.version = 0

    def __setitem__(self, key: Any, value: Any) -> None:
        self.version += 1
        super().__setitem__(key, value)

    def __delitem__(self, key: Any) -> None:
        self.version += 1
        super().__delitem__(key)

    def pop(self, *args: Any) -> Any:
        self.version += 1
        return super().pop(*args)

    def popitem(self) -> Any:
        self.version += 1
        return super().popitem()

    def clear(self) -> None:
        self.version += 1
        super().clear()

    def update(self, *args: Any, **kwargs: Any) -> None:
        self.version += 1
        super().update(*args, **kwargs)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if key not in self:
            self.version += 1
        return super().setdefault(key, default)

    def __ior__(self, other: Any) -> _VersionedDict:
        self.version += 1
        return super().__ior__(other)


def _declaration_state(ck: Any) -> tuple[Any, int]:
    with ck._CACHE_STATE_LOCK:
        table = ck._DECLARATIONS
        if not isinstance(table, _VersionedDict):
            table = _VersionedDict(table)
            ck._DECLARATIONS = table
        return table, table.version


def current_settings() -> RunSettings | None:
    """Observe this process's configured runtime without starting one."""
    return _RUN


def progress_seconds() -> float:
    """This run's interval between snapshots of a long unit's progress (store.progress; its default outside a runtime
    or when the run sets none)."""
    if _RUN is not None and _RUN.progress_seconds is not None:
        return _RUN.progress_seconds
    from ..store.progress import PROGRESS_SECONDS

    return PROGRESS_SECONDS


def _hooks(settings: RunSettings) -> None:
    for name, arguments in settings.worker_hooks:
        module, separator, function = name.partition(":")
        if not separator or not module or (not function) or ("." in function):
            raise SettingsError(f"worker hook must be module:function: {name!r}")
        getattr(importlib.import_module(module), function)(*arguments)


def _preload(settings: RunSettings, *, hooks: bool) -> None:
    from ..store.identity import fix_installed_sources

    fix_installed_sources()  # forkserver and workers: the code imported under this runtime, for their lifetime
    if settings.cache_directory is not None:
        os.environ["NUMBA_CACHE_DIR"] = settings.cache_directory
    configure_worker(settings.cores)
    for module in settings.preload:
        importlib.import_module(module)
    if settings.cache_directory is not None:
        import numba

        cast(Any, numba.config).CACHE_DIR = settings.cache_directory
    from .kernels import _activate_caches

    _check_declarations(settings)
    _activate_caches()
    if hooks:
        _hooks(settings)


def _forkserver_boundary(encoded: str) -> None:
    """Called by the explicit generated preload entry, never by package import."""
    global _RUN
    _RUN = pickle.loads(base64.b64decode(encoded))
    _preload(_RUN, hooks=True)


def start(
    cores: int,
    *,
    preload: Sequence[str] = (),
    profile: bool = False,
    memory_limit: int | None = None,
    memory_diagnostics: str | Path | None = None,
    worker_hooks: Sequence[tuple[str, tuple[Any, ...]]] = (),
    cache_directory: str | Path | None = None,
    progress_seconds: float | None = None,
) -> RunSettings:
    """Configure one invocation before it imports task roots or starts pools.

    The small generated preload entry is an application bootstrap, created here,
    outside the package. It runs the closure check and test hooks in the actual
    forkserver after its preloads. Worker initializers repeat these boundaries.
    """
    global _RUN, _BOOTSTRAP_DIRECTORY
    if not 1 <= cores <= affinity_cpus():
        raise ResourceError(f"cores {cores} exceed affinity {affinity_cpus()}")
    configure_worker(cores)
    roots = tuple(dict.fromkeys(preload))
    package_roots = tuple(
        dict.fromkeys(
            (
                "haplotype_reconstruction.engine.workers",
                *(name for name in roots if name.startswith("haplotype_reconstruction.")),
            )
        )
    )
    from ..store.identity import PACKAGE_ROOT, fix_installed_sources
    from .kernels import _package_modules, _require_package_modules, package_cache_key
    from .kernels import cache_directory as make_cache_directory

    # From here this process runs one code snapshot (its forkserver keeps the modules imported now).
    # Because kernel caches are keyed by package_cache_key() (the entire package tree), every module
    # under PACKAGE_ROOT is covered by construction without AST-parsing 400+ files at startup.
    fix_installed_sources()
    package_modules = _package_modules(PACKAGE_ROOT) if package_roots else frozenset()
    if package_roots:
        _require_package_modules(package_roots, package_modules)
    closure_modules = tuple(sorted(package_modules))
    key = package_cache_key() if package_roots else None
    if cache_directory is None and _RUN is not None and _RUN.cache_directory is not None:
        cache_directory = _RUN.cache_directory
    resolved_cache = None if cache_directory is None else str(Path(cache_directory).resolve())

    import multiprocessing.forkserver

    server = multiprocessing.forkserver._forkserver
    base_preload = tuple(dict.fromkeys((*BASE_PRELOAD, "haplotype_reconstruction.engine.workers", *roots)))
    candidate = RunSettings(
        cores,
        profile,
        base_preload,
        tuple(worker_hooks),
        resolved_cache,
        package_roots,
        closure_modules,
        None if progress_seconds is None else float(progress_seconds),
        key,
    )
    if cast(Any, server)._forkserver_pid is not None:
        # Validate against the live forkserver BEFORE mutating NUMBA_CACHE_DIR, importing modules, or enabling caches.
        matches = False
        if _RUN is not None:
            same_core = (
                replace(_RUN, preload=(), cache_key=None) == replace(candidate, preload=(), cache_key=None)
                and set(candidate.preload) <= set(_RUN.preload)
            )
            if same_core:
                from ..core.kernels import declarations

                declared = tuple(dict.fromkeys(entry.module for entry in declarations()))
                expected = replace(candidate, preload=tuple(dict.fromkeys((*candidate.preload, *declared))))
                matches = replace(expected, cache_key=_RUN.cache_key) == _RUN
        if not matches:
            raise SettingsError("forkserver already started with different settings; use isolated execution")

    if resolved_cache is None and package_roots:
        assert key is not None
        base = os.environ.get("NUMBA_CACHE_DIR")
        try:
            cache_directory = make_cache_directory(key, base=base)
        except OSError as error:
            # Keep an explicit failed namespace: cache failures may cost compile
            # time, never abort scientific work or select a source-tree cache.
            cache_directory = error.filename or str(Path(base or tempfile.gettempdir()) / "unavailable-cache" / key)
            logging.getLogger(__name__).warning("kernel cache unavailable; compiling lazily: %s", error)
        resolved_cache = str(Path(cache_directory).resolve())
    if resolved_cache is not None:
        try:
            Path(resolved_cache).mkdir(parents=True, exist_ok=True)
        except OSError as error:
            logging.getLogger(__name__).warning("kernel cache unavailable; compiling lazily: %s", error)
        os.environ["NUMBA_CACHE_DIR"] = resolved_cache
    settings = replace(candidate, cache_directory=resolved_cache)
    _preload(settings, hooks=False)
    from ..core.kernels import declarations

    # Caller imports may execute lazy branches absent from a fresh preload import.
    # Carry those already checked declarations into the worker's registry; do not
    # discover new science modules or enlarge the keyed dependency closure.
    declared_modules = tuple(dict.fromkeys(entry.module for entry in declarations()))
    settings = replace(settings, preload=tuple(dict.fromkeys((*settings.preload, *declared_modules))))
    if cast(Any, server)._forkserver_pid is not None and _RUN != settings:
        raise SettingsError("forkserver already started with different settings; use isolated execution")
    if _BOOTSTRAP_DIRECTORY is None:
        _BOOTSTRAP_DIRECTORY = tempfile.TemporaryDirectory(prefix="haplotypes-runtime-")
    directory = Path(_BOOTSTRAP_DIRECTORY.name)
    encoded = base64.b64encode(pickle.dumps(settings)).decode("ascii")
    import hashlib

    name = "haplotypes_runtime_" + hashlib.sha256(encoded.encode()).hexdigest()[:16]
    (directory / (name + ".py")).write_text(
        "from haplotype_reconstruction.engine.runtime import _forkserver_boundary\n"
        + f"_forkserver_boundary({encoded!r})\n"
    )
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    multiprocessing.set_forkserver_preload([*BASE_PRELOAD, name])
    _RUN = settings
    from .cpu import install_runtime_hooks
    from .memory import start_governor

    install_runtime_hooks()
    start_governor(memory_limit, diagnostic_directory=memory_diagnostics)
    return settings


def start_forkserver() -> None:
    """Launch this runtime's forkserver now: it imports the run's preload modules and prepares its kernel caches (tens
    of seconds on a cold filesystem) in its own process while the caller plans its graph, instead of when the graph
    spawns its first worker. The runtime's settings must be final: a later start with other settings is refused
    while the forkserver lives."""
    if _RUN is None:
        raise SettingsError("start the runtime before its forkserver")
    import multiprocessing.forkserver

    from .workers import main_module_guard

    with main_module_guard():  # the socket directory and the parent's __main__, as for every engine process start
        multiprocessing.forkserver.ensure_running()


def start_run(cores: int, **options: Any) -> RunSettings:
    """The explicit run boundary used by the graph and kernel warm-up caller."""
    return start(cores, **options)


def worker_settings() -> WorkerSettings:
    from .memory import governor_handle

    settings = _RUN
    if settings is None:
        settings = RunSettings(int(os.environ.get("NUMBA_NUM_THREADS", "1")))
    return WorkerSettings(settings, governor_handle())


def apply_worker_settings(settings: WorkerSettings) -> None:
    global _RUN
    inherited = _RUN == settings.run
    _RUN = settings.run
    if not inherited:
        _preload(_RUN, hooks=True)
    else:
        _check_declarations(_RUN)
    from .cpu import install_runtime_hooks
    from .memory import attach_governor

    install_runtime_hooks()
    attach_governor(settings.governor_handle)
    import numba

    _unnamed_numba_init_lock()
    numba.set_num_threads(1)


def _unnamed_numba_init_lock() -> None:
    """Give Numba's threading-backend initialisation lock an unnamed semaphore before the layer starts.

    Numba creates that lock lazily (numba.np.ufunc.parallel._set_init_process_lock) from the default start method's
    context. Under forkserver that semaphore is named and tracked, so a worker killed inside a
    native call can leave it behind. A lock from the fork context is unlinked as it is made and serves the same purpose inside this process. Numba versions
    without this module attribute are left alone."""
    import multiprocessing

    from numba.np.ufunc import parallel

    if getattr(parallel, "_backend_init_process_lock", 0) is None:
        parallel._backend_init_process_lock = multiprocessing.get_context("fork").RLock()


def _check_declarations(settings: RunSettings, *, _state: tuple[Any, int] | None = None) -> None:
    """Recheck newly imported/replaced declarations against the immutable run closure.

    Task unpickling may import another kernel. Unchanged declarations were checked
    at preload; parsing every source file again per task changes no evidence.
    The application must not edit its running code snapshot.
    """
    global _CHECKED_DECLARATIONS
    if _state is None:
        from ..core import kernels as ck

        _state = _declaration_state(ck)
    table, version = _state
    checked = _CHECKED_DECLARATIONS
    if (
        checked is not None
        and checked[2] is table
        and checked[3] == version
        and (checked[0] is settings.code_roots or checked[0] == settings.code_roots)
        and (checked[1] is settings.closure_modules or checked[1] == settings.closure_modules)
    ):
        return
    if settings.code_roots:
        from .kernels import check_closure

        check_closure(settings.code_roots, settings.closure_modules)
    _CHECKED_DECLARATIONS = (settings.code_roots, settings.closure_modules, table, version)


def task_boundary() -> None:
    """Check declarations discovered while unpickling, then enable their caches."""
    global _CACHED_BOUNDARY
    import numba

    from ..core import kernels as ck

    state = _declaration_state(ck)
    if _RUN is not None:
        _check_declarations(_RUN, _state=state)
    target = getattr(numba.config, "CACHE_DIR", "") or ""
    cached = _CACHED_BOUNDARY
    with ck._CACHE_STATE_LOCK:
        caches_enabled = ck._CACHES_ENABLED
        enabled_dir = ck._ENABLED_CACHE_DIR
        n_dispatchers = len(ck._CACHED_DISPATCHERS)
    if (
        caches_enabled
        and enabled_dir == target
        and cached is not None
        and cached[0] is state[0]
        and cached[1] == state[1]
        and cached[2] == target
        and cached[3] == n_dispatchers
    ):
        return
    failures = ck.enable_caches()
    with ck._CACHE_STATE_LOCK:
        if not failures and ck._CACHES_ENABLED and ck._ENABLED_CACHE_DIR == target:
            _CACHED_BOUNDARY = (state[0], state[1], target, len(ck._CACHED_DISPATCHERS))
        else:
            _CACHED_BOUNDARY = None


def warm_kernels(requests: Any = None, *, store: str | Path | None = None, defer: bool = False) -> Any:
    """Warm the caller-declared closure before task execution; return the kernel CacheState.

    start must have configured and preloaded the complete invocation. The caller
    publishes this disposable state in finally, or uses kernel_run below. With ``defer``
    nothing is compiled here: the caller runs the plan's compilations as graph tasks
    (kernels.compile_tasks) and folds their results in (kernels.record_compiled).
    """
    if _RUN is None:
        raise SettingsError("start the runtime before warming kernels")
    from .kernels import package_cache_key, plan_warm_up, warm_up

    assert _RUN.cache_directory is not None
    cache = Path(_RUN.cache_directory)
    key = _RUN.cache_key or package_cache_key()
    seeds = None if store is None else Path(store)
    requests = {} if requests is None else requests
    closure = _RUN.closure_modules or None
    if defer:
        return plan_warm_up(_RUN.code_roots, requests, cache=cache, store=seeds, key=key, key_closure=closure)
    return warm_up(_RUN.code_roots, requests, _RUN.cores, cache=cache, store=seeds, key=key, key_closure=closure)


@contextmanager
def kernel_run(requests: Any = None, *, store: str | Path | None = None, defer: bool = False) -> Iterator[Any]:
    """Warm first (or, with ``defer``, plan: see warm_kernels) and publish learned signatures even if scientific tasks
    fail."""
    from .kernels import publish

    state = None
    with signal_boundary(lambda: None):
        try:
            state = warm_kernels(requests, store=store, defer=defer)
            yield state
        finally:
            publish(state)


def profiling() -> bool:
    return _RUN is not None and _RUN.profile


class RunInterrupted(SystemExit):
    """A coordinator received a termination request; committed products remain resumable."""

    def __init__(self, signum: int):
        self.signum = signum
        super().__init__(130)

    def __str__(self) -> str:
        return signal.Signals(self.signum).name


@contextmanager
def signal_boundary(cancel: Callable[[], None]) -> Iterator[None]:
    """Stop scheduling and unwind verified-worker cleanup on SIGINT or SIGTERM."""
    import threading

    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(signum: int, frame: Any) -> None:
        cancel()
        raise RunInterrupted(signum)

    saved = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for signum, handler in saved.items():
            signal.signal(signum, handler)


def task_failure(error: BaseException) -> Exception:
    """A task cannot stop its coordinator, including by exiting with status zero."""
    if isinstance(error, Exception):
        return error
    return RuntimeError(f"task aborted with {type(error).__name__}: {error}")


# After forwarding a termination request, the parent waits this long for the isolated coordinator before
# killing its process group. It must exceed the coordinator's own bounded cleanup (terminated workers get
# workers.TERMINATE_GRACE_SECONDS, then a forced kill and join, then pool and transport close): a group kill
# during that cleanup leaves the coordinator's named semaphores to the resource tracker. It stays inside a
# batch system's usual SIGTERM-to-SIGKILL window (30 s by default in Slurm).
COORDINATOR_GRACE_SECONDS = 20.0


def isolated(
    function: Callable[..., Any], *args: Any, cores: int = 1, preload: Sequence[str] = (), **kwargs: Any
) -> Any:
    """Call an importable entry in a clean numerical interpreter, returning its value.

    Trusted pickle carries arguments only after the child has set its environment.
    Stdout/stderr remain attached to the invocation (including its run-log tee).
    Parent interruption terminates and reaps this exact process group.
    """
    if not _is_importable(function):
        raise SettingsError("isolated entry must be a module-level importable function")
    if not 1 <= cores <= affinity_cpus():
        raise ResourceError(f"cores {cores} exceed affinity {affinity_cpus()}")
    environment = {**os.environ, **_worker_env_updates(cores)}
    with tempfile.TemporaryDirectory(prefix="haplotypes-isolated-") as directory:
        request, result = (Path(directory) / "request.pkl", Path(directory) / "result.pkl")
        request.write_bytes(pickle.dumps((pickle.dumps((function, args, kwargs)), cores, tuple(preload))))
        # The child imports from the parent's module search path, as multiprocessing's forkserver does: with a bare
        # -c its working directory came first, so a run started in a source checkout's root imported that checkout's
        # package instead of the parent's, giving the child a different source identity.
        search = Path(directory) / "path.pkl"
        search.write_bytes(pickle.dumps(list(sys.path)))
        program = (
            "import pickle, sys; sys.path[:] = pickle.loads(open(sys.argv[3], 'rb').read()); "
            "from haplotype_reconstruction.engine.runtime import _isolated_entry; _isolated_entry()"
        )
        process = subprocess.Popen(
            [sys.executable, "-P", "-c", program, str(request), str(result), str(search)],
            env=environment,
            start_new_session=True,
        )
        try:
            with signal_boundary(lambda: None):
                code = process.wait()
        except BaseException:
            # Let the coordinator unwind pools and unlink their semaphores first. Signalling its whole
            # session also kills the forkserver/resource tracker before owners can release their resources.
            if process.poll() is None:
                try:
                    process.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                with signal_boundary(lambda: None):
                    process.wait(timeout=COORDINATOR_GRACE_SECONDS)
            except BaseException:
                # Timeout or a second interrupt during the grace wait: force-stop the child process group.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5.0)
                except BaseException:
                    pass
            raise
        if result.exists():
            kind, value = pickle.loads(result.read_bytes())
            if kind == "error":
                raise task_failure(value)
            if kind != "result":
                raise RuntimeError(f"unknown isolated runtime reply: {kind}")
            if code == 0:
                return value
        if code:
            if code in (130, -signal.SIGTERM, -signal.SIGINT):
                raise RunInterrupted(signal.SIGTERM if code == -signal.SIGTERM else signal.SIGINT)
            raise RuntimeError(f"isolated runtime {process.pid} exited with status {code}")
        raise RuntimeError(f"isolated runtime {process.pid} exited without a successful result")


def _isolated_entry() -> None:
    request, result = map(Path, sys.argv[1:3])
    try:
        payload, cores, preload = pickle.loads(request.read_bytes())
        start(cores, preload=preload)
        function, args, kwargs = pickle.loads(payload)
        task_boundary()
        value = function(*args, **kwargs)
    except (KeyboardInterrupt, RunInterrupted):
        raise SystemExit(130) from None
    except BaseException as error:
        failure = task_failure(error)
        try:
            payload = pickle.dumps(("error", failure))
        except Exception:
            payload = pickle.dumps(("error", _fallback_failure(error, failure, trace=traceback.format_exc())))
        result.write_bytes(payload)
        raise failure from error
    result.write_bytes(pickle.dumps(("result", value)))
