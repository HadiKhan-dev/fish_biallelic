"""Keep compiled kernels disposable, keyed by their full code closure and target.

The caller supplies roots and applies numerical settings before importing Numba.
This module never discovers scientific stages or imports them. The caller preloads
its roots before warm_up; every executing process activates declared caches only
at that explicit boundary. Persistent cache failures cost compilation time, never
scientific results. ENG-19/27 describe the learned manifest and signature guard.
"""

from __future__ import annotations

import errno
import fcntl
import functools
import hashlib
import io
import json
import logging
import os
import pickle
import re
import shutil
import socket
import stat
import sys
import tarfile
import tempfile
import time
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from importlib import metadata
from pathlib import Path
from typing import Any, cast

from ..core.errors import InvariantError
from ..store.identity import PACKAGE_ROOT, CodeIdentity, code_dependency_identity

def install_signature_guard() -> None:
    """core.kernels.install_signature_guard, imported when called. Importing this module must not import Numba: its
    callers compute cache_key here, then set NUMBA_CACHE_DIR before Numba is imported (warm_up, persistent_caches)."""
    from ..core.kernels import install_signature_guard as install

    install()


def install_compile_lock() -> None:
    """core.kernels.install_compile_lock, imported when called (see install_signature_guard)."""
    from ..core.kernels import install_compile_lock as install

    install()


def _activate_caches():
    """Install kernel cache guards/locks and enable declared caches at an explicit runtime boundary."""
    from ..core.kernels import enable_caches

    install_signature_guard()
    install_compile_lock()
    install_cache_path_check_once()
    return enable_caches()


# ENG-19/27: operational kernel-cache storage limits, in bytes.
KEEP_KEYS = 6
KERNEL_SCRATCH = Path("/dev/shm")
KERNEL_SCRATCH_FREE_BYTES = 4 << 30
# The init, evidence, relatedness and reconstruct keys occupied 282 MiB on one host in the 27 Nov 2026 fixture.
# The budget leaves room for additional stages and code versions. When a cache is opened, prune idle keys
# toward this per-host, per-root budget.
KERNEL_CACHE_BYTES = 2 << 30
_CACHE_MARKER = ".haplotype-reconstruction-kernel-cache"
_SNAPSHOT = "cache.tar"
_SNAPSHOT_INDEX = "cache.listing.json"
_MANIFEST = "manifest.pkl"
_PACKAGE = "haplotype_reconstruction"
_INDEX_SUFFIX = f".py{sys.version_info[0]}{sys.version_info[1]}{getattr(sys, 'abiflags', '')}.nbi"
_LOG = logging.getLogger(__name__)


@functools.cache
def _host_cpu_model() -> str:
    """CPU vendor, model and instruction-set flags (Linux), else the platform name."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
            first = handle.read(1 << 16).split("\n\n", 1)[0]
    except OSError:
        import platform

        return f"{platform.machine()} {platform.processor()}"
    fields = {
        name.strip(): value.strip()
        for name, value in (line.split(":", 1) for line in first.splitlines() if ":" in line)
    }
    return " | ".join(fields.get(name, "") for name in ("vendor_id", "model name", "flags"))


@functools.cache
def _codegen_versions() -> tuple[tuple[str, str], ...]:
    return tuple((name, metadata.version(name)) for name in ("numpy", "numba", "llvmlite"))


def _kernel_scratch() -> Path:
    """Node-local storage for the automatic kernel cache: Slurm job scratch, memory scratch with
    KERNEL_SCRATCH_FREE_BYTES free, else temporary storage."""
    job = os.environ.get("SLURM_TMPDIR") if os.environ.get("SLURM_JOB_ID") else None
    if job:
        return Path(job)
    try:
        if os.access(KERNEL_SCRATCH, os.W_OK) and shutil.disk_usage(KERNEL_SCRATCH).free >= KERNEL_SCRATCH_FREE_BYTES:
            return KERNEL_SCRATCH
    except OSError:
        pass
    return Path(tempfile.gettempdir())


def _own_directory(path: Path) -> Path:
    """Create or adopt this user's mode-0700 directory in shared scratch (/dev/shm, /tmp). Its name is predictable and
    its kernels are loaded as code, so a directory another user created there, or a link, is refused. The error names
    a path that cannot be created (runtime.start keeps it as the failed namespace: kernels compile without a disk
    cache), never the refused directory."""
    path.mkdir(mode=0o700, exist_ok=True)
    status = os.lstat(path)
    if not stat.S_ISDIR(status.st_mode) or status.st_uid != os.getuid():
        unusable = os.path.join(os.devnull, path.name)
        raise PermissionError(errno.EACCES, f"{path} is not this user's own directory", unusable)
    if stat.S_IMODE(status.st_mode) != 0o700:
        os.chmod(path, 0o700)
    return path


# This process's use locks of host kernel caches: lock path -> descriptor, held (shared) until the process exits.
_IN_USE: dict[str, int] = {}


def _hold(lock: Path) -> None:
    """Mark a host cache key in use by this process for its lifetime (a shared lock), and record now as its last use.
    Waits while another process removes that key (_prune), so the caller then finds its directory absent, not
    half-removed."""
    if str(lock) not in _IN_USE:
        descriptor = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH)
        except OSError:  # a filesystem without locks: the cache still works; _prune cannot remove keys there
            pass
        _IN_USE[str(lock)] = descriptor
    os.utime(lock)


def _cache_bytes(directory: Path) -> int:
    total = 0
    for parent, _, names in os.walk(directory):
        for name in names:
            try:
                total += os.lstat(os.path.join(parent, name)).st_size
            except FileNotFoundError:
                pass
    return total


def _prune(root: Path, keep: str) -> None:
    """Remove this host's least recently used kernel caches until those left fit KERNEL_CACHE_BYTES. A key in use by
    any process (its shared lock, _hold) is never removed; ``keep`` is this process's key. Lock files stay: removing
    one could give two processes different locks for one key."""
    sizes = {
        entry.name: _cache_bytes(Path(entry.path))
        for entry in os.scandir(root)
        if entry.is_dir(follow_symlinks=False) and (Path(entry.path) / _CACHE_MARKER).is_file()
    }
    total = sum(sizes.values())
    if total <= KERNEL_CACHE_BYTES:
        return

    def last_use(name: str) -> float:
        try:
            return os.stat(root / f"{name}.lock").st_mtime
        except FileNotFoundError:
            return 0.0

    for name in sorted((name for name in sizes if name != keep), key=last_use):
        if total <= KERNEL_CACHE_BYTES:
            return
        descriptor = os.open(root / f"{name}.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:  # in use (or a filesystem without locks): kept
            os.close(descriptor)
            continue
        try:
            # Another pruner may have removed the original directory while we waited.
            if (root / name / _CACHE_MARKER).is_file():
                shutil.rmtree(root / name, ignore_errors=True)
                total -= sizes[name]
        finally:
            os.close(descriptor)  # releases the exclusive lock


_RACY_STAT_NS = 2_000_000_000  # 2 s guard against same-tick equal-length edits on 1 s-granularity filesystems (Lustre/NFS)
_PACKAGE_DIGEST_CACHE: dict[Path, tuple[tuple, str]] = {}
_FIXED_PACKAGE_DIGEST: dict[Path, str] = {}
_PACKAGE_MODULES_CACHE: dict[Path, tuple[tuple, frozenset[str]]] = {}
_FIXED_PACKAGE_MODULES: dict[Path, frozenset[str]] = {}


def _codegen_key(root: Path, code_digest_hex: str) -> str:
    digest = hashlib.sha256()

    def add(*values):
        for value in values:
            digest.update(str(value).encode("utf-8", "surrogateescape") + b"\0")

    add(str(root), sys.version, sys.implementation.cache_tag, getattr(sys, "abiflags", ""))
    for name, version in _codegen_versions():
        add(name, version)
    for name in sorted(os.environ):
        if name.startswith("NUMBA_") and name not in {"NUMBA_CACHE_DIR", "NUMBA_NUM_THREADS", "NUMBA_THREADING_LAYER"}:
            add(name, os.environ[name])
    add(_host_cpu_model(), code_digest_hex)
    return digest.hexdigest()[:24]


def _walk_package_files(
    root: Path, *, include_toml: bool = True
) -> tuple[list[tuple[str, Path, os.stat_result]], list[tuple[str, Path, os.stat_result]]]:
    py_files: list[tuple[str, Path, os.stat_result]] = []
    toml_files: list[tuple[str, Path, os.stat_result]] = []
    root_str = str(root)
    for current, subdirectories, files in os.walk(root_str):
        subdirectories[:] = [name for name in subdirectories if name != "__pycache__"]
        rel_dir = os.path.relpath(current, root_str)
        prefix = "" if rel_dir == "." else rel_dir.replace(os.sep, "/") + "/"
        for name in files:
            is_py = name.endswith(".py")
            is_toml = include_toml and not is_py and name.endswith(".toml")
            if not (is_py or is_toml):
                continue
            full = os.path.join(current, name)
            try:
                status = os.stat(full)
            except OSError:
                continue
            if not stat.S_ISREG(status.st_mode):
                continue
            entry = (prefix + name, Path(full), status)
            if is_py:
                py_files.append(entry)
            else:
                toml_files.append(entry)
    py_files.sort(key=lambda item: item[0])
    toml_files.sort(key=lambda item: item[0])
    return py_files, toml_files


def _package_modules(package_root: Path = PACKAGE_ROOT) -> frozenset[str]:
    """All dotted Python module names under ``package_root`` without AST-parsing any file."""
    from ..store import identity

    root = Path(package_root).resolve()
    fixed = identity._SOURCES_FIXED and root == PACKAGE_ROOT.resolve()
    if fixed and root in _FIXED_PACKAGE_MODULES:
        return _FIXED_PACKAGE_MODULES[root]
    py_files, _ = _walk_package_files(root, include_toml=False)
    sig = tuple((rel, st.st_ino) for rel, _, st in py_files)
    cached = _PACKAGE_MODULES_CACHE.get(root)
    if cached is not None and cached[0] == sig:
        modules = cached[1]
    else:
        pkg = root.name
        found: set[str] = set()
        for rel, _, _ in py_files:
            parts = rel[:-3].split("/")
            if parts[-1] == "__init__":
                parts.pop()
            found.add(".".join([pkg, *parts]) if parts else pkg)
        modules = frozenset(found)
        _PACKAGE_MODULES_CACHE[root] = (sig, modules)
    if fixed:
        _FIXED_PACKAGE_MODULES[root] = modules
    return modules


def _package_source_digest(root: Path) -> str:
    """Stat-keyed SHA-256 of every ``*.py`` then ``*.toml`` under ``root`` (racy-file safe)."""
    from ..store import identity

    fixed = identity._SOURCES_FIXED and root == PACKAGE_ROOT.resolve()
    if fixed and root in _FIXED_PACKAGE_DIGEST:
        return _FIXED_PACKAGE_DIGEST[root]
    py_files, toml_files = _walk_package_files(root, include_toml=True)
    ordered = [*py_files, *toml_files]
    now_ns = time.time_ns()
    racy = any(st.st_mtime_ns > now_ns or (now_ns - st.st_mtime_ns) < _RACY_STAT_NS for _, _, st in ordered)
    stat_sig = tuple((rel, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) for rel, _, st in ordered)
    if not racy:
        cached = _PACKAGE_DIGEST_CACHE.get(root)
        if cached is not None and cached[0] == stat_sig:
            if fixed:
                _FIXED_PACKAGE_DIGEST[root] = cached[1]
            return cached[1]
    installed = (
        identity._installed_sources()
        if fixed and identity._installed_sources.cache_info().currsize > 0
        else None
    )
    to_read: list[Path] = []
    for _, path, _ in ordered:
        if installed is None or path not in installed:
            to_read.append(path)
    if len(to_read) >= 16:
        with ThreadPoolExecutor(max_workers=min(32, len(to_read))) as pool:
            loaded = dict(zip(to_read, pool.map(Path.read_bytes, to_read), strict=True))
    else:
        loaded = {path: path.read_bytes() for path in to_read}
    code_digest = hashlib.sha256()
    for rel, path, _ in ordered:
        data = installed[path] if installed is not None and path in installed else loaded[path]
        code_digest.update(rel.encode("utf-8", "surrogateescape") + b"\0" + data + b"\0")
    hex_digest = code_digest.hexdigest()
    if not racy:
        _PACKAGE_DIGEST_CACHE[root] = (stat_sig, hex_digest)
    if fixed:
        _FIXED_PACKAGE_DIGEST[root] = hex_digest
    return hex_digest


def cache_key(roots: Iterable[str], *, package_root: Path = PACKAGE_ROOT) -> str:
    """Hash source closure, its location and every code-generation input; no writes.

    Call once in the parent after applying numerical policy. Workers inherit its
    key and directory, rather than choosing scratch or recalculating the key.
    Missing roots raise ValueError. Thread counts/layer/cache path are operational
    and do not affect this key; every other NUMBA_* setting does.
    """
    code = code_dependency_identity(roots, package_root=package_root, pinned=False)
    return _codegen_key(Path(package_root).resolve(), code.digest)


def package_cache_key(*, package_root: Path = PACKAGE_ROOT) -> str:
    """Hash the full package source tree, its location and every code-generation input; no writes.

    Every CLI subcommand and the test suite share this single host cache key so compiled Numba
    kernels live in one per-host directory per code version and CPU target instead of per
    subcommand import closure. Thread counts/layer/cache path are operational and do not affect
    this key; every other NUMBA_* setting does.
    """
    root = Path(package_root).resolve()
    return _codegen_key(root, _package_source_digest(root))


def cache_directory(key: str, base: str | Path | None = None, *, prune: bool = True) -> Path:
    """This host's shared kernel cache for ``key`` (package source tree and CPU target: package_cache_key,
    or a closure key from cache_key), created at the explicit runtime boundary and kept for later invocations
    on this host.

    The cache is ``<base>/<host>/<key>`` under an explicit base (``[execution] scratch``/kernels or NUMBA_CACHE_DIR),
    else under this user's mode-0700 directory in Slurm job scratch, memory scratch or temporary storage, tried in that
    order. If ``base`` is already ``.../<host>/<key>`` (or a sibling host key ``.../<host>/<old_key>``), its host
    root is reused without double-nesting. Every invocation on this host with the same key reuses it, concurrent ones
    included: install_compile_lock compiles each overload in one process and serializes each function's index saves,
    install_signature_guard makes a wrong index entry a miss, and other code or another CPU target has another key,
    hence another directory. This process holds the key's use lock for its lifetime; least recently used idle keys
    beyond KERNEL_CACHE_BYTES are removed (_prune). Workers reuse the returned path supplied by their parent.
    Filesystem errors propagate so the boundary can fall back to lazy, uncached compilation.
    """
    host = re.sub(r"[^A-Za-z0-9_.-]", "_", socket.gethostname())
    if base is None:
        root = _own_directory(_kernel_scratch() / f"haplotype-reconstruction-numba-{os.getuid()}") / host
    else:
        base_path = Path(base)
        if base_path.parent.name == host and (
            base_path.name == key
            or (base_path.parent / f"{base_path.name}.lock").exists()
            or bool(re.fullmatch(r"[0-9a-f]{24}", base_path.name))
        ):
            root = base_path.parent
        else:
            root = base_path / host
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    _hold(root / f"{key}.lock")
    directory = root / key
    try:
        directory.mkdir(mode=0o700)
    except FileExistsError:
        if not directory.is_dir() or directory.is_symlink():
            raise
    else:
        # Only claim directories we created. A cache base may also hold other applications'
        # files, even an older key-shaped directory with a lock of its own.
        (directory / _CACHE_MARKER).touch(exist_ok=False)
    if prune:
        try:
            _prune(root, key)
        except OSError as error:  # pruning only bounds storage
            _LOG.warning("could not prune kernel caches in %s: %s", root, error)
    return directory


def _require_package_modules(roots: Iterable[str], package_modules: Iterable[str]) -> None:
    """Verify every named root resolves to a module under ``PACKAGE_ROOT``."""
    prefix = PACKAGE_ROOT.name + "."
    for name in roots:
        qualified = name if name == PACKAGE_ROOT.name or name.startswith(prefix) else prefix + name
        if qualified not in package_modules:
            raise ValueError(f"no source module {qualified}")


def check_closure(roots: Iterable[str], key_closure: CodeIdentity | Iterable[str]) -> None:
    """Refuse cacheable declarations that the selected key does not cover.

    No science module is imported here. The caller already imported its roots.
    Non-cacheable declarations are exempt, including test audit controls.
    """
    from ..core.kernels import declarations

    modules = set(key_closure.modules if isinstance(key_closure, CodeIdentity) else key_closure)
    roots = tuple(roots)
    if roots:
        pkg_modules = _package_modules(PACKAGE_ROOT)
        if pkg_modules <= modules:
            _require_package_modules(roots, pkg_modules)
        elif not set(code_dependency_identity(roots, pinned=False).modules) <= modules:
            raise InvariantError("kernel roots exceed the cache key's dependency closure")
    missing = sorted({entry.module for entry in declarations() if entry.cache and entry.module not in modules})
    if missing:
        raise InvariantError("cacheable kernels outside the keyed closure: " + ", ".join(missing))


def store_directory() -> Path | None:
    """The persistent store, or None without a home or XDG cache directory."""
    base: str | Path | None = os.environ.get("XDG_CACHE_HOME")
    if not base:
        try:
            base = Path.home() / ".cache"
        except RuntimeError:
            return None
    return Path(base) / "haplotype-reconstruction" / "numba"


def _listing(directory) -> dict:
    """{relative path: (bytes, mtime ns)} of the Numba cache files in ``directory``."""
    files = {}
    for parent, _, names in os.walk(directory):
        for name in names:
            if name.endswith((".nbi", ".nbc")):
                path = os.path.join(parent, name)
                try:
                    status = os.stat(path)
                except FileNotFoundError:
                    continue
                files[os.path.relpath(path, directory)] = (status.st_size, status.st_mtime_ns)
    return files


def _write_atomically(path: Path, payload: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _cache_function_base(name: str) -> str | None:
    """Return the shared function stem of a Numba ``.nbi`` or ``.nbc`` filename, else None."""
    if name.endswith(".nbi"):
        return name[:-4]
    if name.endswith(".nbc"):
        return name[:-4].rpartition(".")[0]
    return None


def _seed(cache_directory: Path, snapshot: Path) -> int:
    """Install the snapshot's functions that the host cache lacks; return the files written.

    A function's index (``.nbi``) and data files (``.nbc``, named after the index) are installed together and
    only when no local index exists, data files first, each by an atomic rename: a reader never meets a partial
    entry, and a local index is never mixed with another one's data files. Concurrent invocations share the host
    cache, so each function is installed under its index lock (install_compile_lock's save lock): no save interleaves.
    """
    from numba.core.compiler_lock import global_compiler_lock
    from ..core.kernels import _compile_lock

    try:
        os.utime(snapshot)  # most recently used, for pruning
    except OSError:
        pass
    functions: dict[tuple[str, str], list[tarfile.TarInfo]] = {}
    with tarfile.open(snapshot, mode="r:") as archive:
        for member in archive.getmembers():
            member_path = Path(member.name)
            parts = member_path.parts
            if (
                not member.isfile()
                or member_path.is_absolute()
                or len(parts) != 2
                or ".." in parts
                or parts[0] in ("", ".")
            ):
                continue
            base = _cache_function_base(parts[1])
            if base is None:
                continue
            functions.setdefault((parts[0], base), []).append(member)
        written = 0
        for (directory, base), members in functions.items():
            target = cache_directory / directory
            index = target / f"{base}.nbi"
            if index.exists():
                continue
            target.mkdir(parents=True, exist_ok=True)
            with global_compiler_lock, _compile_lock(f"{index}.lock"):
                if index.exists():  # saved meanwhile by another process
                    continue
                for member in sorted(members, key=lambda item: Path(item.name).name.endswith(".nbi")):
                    extracted = archive.extractfile(member)
                    assert extracted is not None
                    with extracted:
                        _write_atomically(target / Path(member.name).name, extracted.read())
                    written += 1
    return written


def _module_packages() -> dict:
    """Numba cache subdirectory -> dotted package, for this package's directories.

    Numba files a kernel under ``<directory name>_<sha1 of its absolute directory>``
    (numba.core.caching._CacheLocator.get_suitable_cache_subpath).
    """
    root = str(PACKAGE_ROOT)
    packages = {}
    for directory, subdirectories, _ in os.walk(root):
        subdirectories[:] = [name for name in subdirectories if name != "__pycache__"]
        relative = os.path.relpath(directory, root)
        dotted = _PACKAGE if relative == "." else f"{_PACKAGE}.{relative.replace(os.sep, '.')}"
        name = os.path.basename(directory) + "_" + hashlib.sha1(directory.encode()).hexdigest()
        packages[name] = dotted
    return packages


def _cached_overloads(cache_directory: Path, target=None) -> dict:
    """{(module, function): signatures} of this package's kernels in a cache directory.

    Index files are named ``<module>.<qualified name>-<line>.pyXY.nbi`` and hold the Numba version, then
    (source stamp, {(signature, target, code hashes): data file}). ``target`` keeps only overloads compiled for
    that code-generation target (Numba's magic tuple). Functions without an importable name are skipped.
    """
    import numba

    packages = _module_packages()
    overloads: dict[tuple[str, str], set] = {}
    for subdirectory in os.listdir(cache_directory):
        package = packages.get(subdirectory)
        if package is None:
            continue
        for name in os.listdir(cache_directory / subdirectory):
            if not name.endswith(_INDEX_SUFFIX):
                continue
            stem, _, line = name[: -len(_INDEX_SUFFIX)].rpartition("-")
            module, _, function = stem.partition(".")
            if not function or not line.isdigit() or "locals" in function.split("."):
                continue
            module = package if module == "__init__" else f"{package}.{module}"
            try:
                with open(cache_directory / subdirectory / name, "rb") as handle:
                    if pickle.load(handle) != numba.__version__:
                        continue
                    _, index = pickle.loads(handle.read())
            except (
                OSError,
                EOFError,
                pickle.UnpicklingError,
                ValueError,
                TypeError,
                AttributeError,
                ImportError,
                KeyError,
                IndexError,
            ):
                continue  # Numba would not use an index it cannot read either
            signatures = {key[0] for key in index if target is None or key[1] == target}
            if signatures:
                overloads.setdefault((module, function), set()).update(signatures)
    return overloads


def _read_manifest(store: Path):
    try:
        with open(store / _MANIFEST, "rb") as handle:
            manifest = pickle.load(handle)
        return dict(manifest["overloads"]), dict(manifest["seconds"])
    except FileNotFoundError:
        return {}, {}
    except Exception as error:
        _LOG.warning("kernel learned manifest unreadable (%s); ignored", type(error).__name__)
        return {}, {}


def install_cache_path_check_once() -> None:
    """Check each kernel cache directory once per process.

    Numba checks a function's cache directory (it creates it and writes a test file there) whenever it creates that
    function's cache, and enable_caches creates one per declared kernel: about 600 round trips to the filesystem, twice
    before a run's first task (in the coordinator and in the forkserver), 12 s each where the cache is on a network
    filesystem. A directory that passed stays writable for the process, so later calls (every save) only check that it
    still exists and run the full check again, recreating it, if it was removed; one that failed is checked again, so
    Numba still falls back to its next cache location."""
    from numba.core import caching

    ensure = caching._CacheLocator.ensure_cache_path
    if getattr(ensure, "once", False):
        return
    checked: set[str] = set()

    def ensure_once(self):
        path = self.get_cache_path()
        if path not in checked or not os.path.isdir(path):
            ensure(self)
            checked.add(path)

    cast(Any, ensure_once).once = True
    cast(Any, caching._CacheLocator).ensure_cache_path = ensure_once


@dataclass
class CacheState:
    """One run's disposable cache publication and warm-up accounting."""

    key: str
    cache_directory: Path
    store: Path | None
    baseline: dict = field(default_factory=dict)
    published: bool = False
    stale: bool = False
    seconds: dict = field(default_factory=dict)
    requested: int = 0
    compiled: int = 0
    skipped: int = 0
    verified: int = 0
    seeded: int = 0
    # The plan (plan_warm_up): per function, its union of declared and learned overloads, its declared ones, and the
    # overloads the cache does not hold yet.
    union: dict = field(default_factory=dict)
    required: dict = field(default_factory=dict)
    missing: dict = field(default_factory=dict)


def compile_kernel(name: tuple[str, str], signatures: bytes, declared: bytes) -> tuple[tuple[str, str], int, float]:
    """Graph task: compile one imported dispatcher's missing overloads; declared failures are invariants."""
    from ..core.kernels import declarations

    dispatcher = next(
        (entry.dispatcher for entry in declarations() if (entry.module, entry.function) == name), None
    )
    sigs, required = pickle.loads(signatures), pickle.loads(declared)
    _activate_caches()
    started = time.perf_counter()
    compiled = 0
    if dispatcher is None:
        if required:
            raise InvariantError(f"declared kernel is missing: {name}")
        return name, 0, time.perf_counter() - started
    for signature in sigs:
        try:
            dispatcher.compile(signature)
            compiled += 1
        except Exception as error:
            if signature in required:
                raise InvariantError(f"declared kernel {name} overload {signature} failed: {error}") from error
    return name, compiled, time.perf_counter() - started


def estimate_compile_plan(
    entries: Iterable[Any],
) -> tuple[dict[tuple[str, str], set[tuple[str, str]]], dict[tuple[str, str], float], dict[tuple[str, str], int]]:
    """Estimate a bottom-up compile DAG, upward LPT priority, and topological depth for ``entries``.

    Inspects each kernel's ``py_func.__code__`` (including nested code objects) and ``__globals__`` /
    ``__closure__`` for referenced ``@kernel`` dispatchers (directly or via module attributes under
    ``_PACKAGE``), propagating transitively through ``overloads=()`` or non-cacheable helpers. Any
    cycle is broken deterministically via sorted iterative DFS back-edge removal. Does not import Numba.
    """
    from types import CodeType, ModuleType

    all_entries = tuple(entries)
    by_key: dict[tuple[str, str], Any] = {}
    cacheable: set[tuple[str, str]] = set()
    for entry in all_entries:
        key = (entry.module, entry.function)
        by_key[key] = entry
        if entry.cache and entry.overloads:
            cacheable.add(key)

    if not cacheable:
        return {}, {}, {}

    pkg_prefix = f"{_PACKAGE}."
    direct: dict[tuple[str, str], set[tuple[str, str]]] = {}
    raw_weight: dict[tuple[str, str], float] = {}

    for key, entry in by_key.items():
        dispatcher = entry.dispatcher
        py_func = getattr(dispatcher, "py_func", None)
        code = getattr(py_func, "__code__", None) if py_func is not None else None
        opts = getattr(dispatcher, "targetoptions", None)
        is_parallel = bool(opts.get("parallel", False)) if isinstance(opts, Mapping) else False
        raw_weight[key] = float(len(code.co_code)) * (4.0 if is_parallel else 1.0) if code is not None else 0.0
        callees: set[tuple[str, str]] = set()
        if code is not None:
            names: set[str] = set()
            stack = [code]
            while stack:
                cur = stack.pop()
                names.update(cur.co_names)
                for const in cur.co_consts:
                    if isinstance(const, CodeType):
                        stack.append(const)
            ns = getattr(py_func, "__globals__", None)
            modules: list[ModuleType] = []
            if isinstance(ns, Mapping):
                for name in names:
                    obj = ns.get(name)
                    if obj is None:
                        continue
                    decl = getattr(obj, "kernel_declaration", None)
                    if decl is not None:
                        ckey = (decl.module, decl.function)
                        if ckey != key and ckey in by_key:
                            callees.add(ckey)
                    elif isinstance(obj, ModuleType) and getattr(obj, "__name__", "").startswith(pkg_prefix):
                        modules.append(obj)
            for mod in modules:
                mod_ns = mod.__dict__
                for name in names:
                    obj = mod_ns.get(name)
                    if obj is None:
                        continue
                    decl = getattr(obj, "kernel_declaration", None)
                    if decl is not None:
                        ckey = (decl.module, decl.function)
                        if ckey != key and ckey in by_key:
                            callees.add(ckey)
            closure = getattr(py_func, "__closure__", None)
            if closure:
                for cell in closure:
                    try:
                        obj = cell.cell_contents
                    except ValueError:
                        continue
                    decl = getattr(obj, "kernel_declaration", None)
                    if decl is not None:
                        ckey = (decl.module, decl.function)
                        if ckey != key and ckey in by_key:
                            callees.add(ckey)
        direct[key] = callees

    # Propagate transitively through overloads=() / non-cacheable helpers to direct cacheable callees.
    deps: dict[tuple[str, str], set[tuple[str, str]]] = {}
    self_weight: dict[tuple[str, str], float] = {}
    for key in cacheable:
        cdeps: set[tuple[str, str]] = set()
        seen_helpers: set[tuple[str, str]] = set()
        work = list(direct.get(key, ()))
        while work:
            cur = work.pop()
            if cur == key:
                continue
            if cur in cacheable:
                cdeps.add(cur)
            elif cur not in seen_helpers:
                seen_helpers.add(cur)
                work.extend(direct.get(cur, ()))
        deps[key] = cdeps
        helper_weight = sum(raw_weight.get(h, 0.0) for h in seen_helpers)
        max_arity = max((len(sig) for sig in by_key[key].overloads), default=0)
        self_weight[key] = raw_weight[key] + helper_weight + 2.0 * float(max_arity)

    # Break any cycle deterministically via sorted iterative DFS back-edge removal.
    visit_state: dict[tuple[str, str], int] = {}
    back_edges: list[tuple[tuple[str, str], tuple[str, str]]] = []
    sorted_keys = sorted(cacheable)
    for start in sorted_keys:
        if visit_state.get(start, 0) != 0:
            continue
        visit_state[start] = 1
        dfs_stack = [(start, iter(sorted(deps[start])))]
        while dfs_stack:
            node, it = dfs_stack[-1]
            nxt = next(it, None)
            if nxt is None:
                visit_state[node] = 2
                dfs_stack.pop()
                continue
            st = visit_state.get(nxt, 0)
            if st == 1:
                back_edges.append((node, nxt))
            elif st == 0:
                visit_state[nxt] = 1
                dfs_stack.append((nxt, iter(sorted(deps[nxt]))))
    for src, dst in back_edges:
        deps[src].discard(dst)

    # Topological order (leaves first) via Kahn's algorithm, then depth and upward priority.
    parents: dict[tuple[str, str], list[tuple[str, str]]] = {key: [] for key in sorted_keys}
    in_deg: dict[tuple[str, str], int] = {}
    for key in sorted_keys:
        in_deg[key] = len(deps[key])
        for dep in deps[key]:
            parents[dep].append(key)
    for key in sorted_keys:
        parents[key].sort()

    ready = [key for key in sorted_keys if in_deg[key] == 0]
    topo: list[tuple[str, str]] = []
    topo_depth: dict[tuple[str, str], int] = {}
    head = 0
    while head < len(ready):
        node = ready[head]
        head += 1
        topo.append(node)
        cdeps = deps[node]
        topo_depth[node] = 0 if not cdeps else 1 + max(topo_depth[d] for d in cdeps)
        for parent in parents[node]:
            in_deg[parent] -= 1
            if in_deg[parent] == 0:
                ready.append(parent)

    upward_priority: dict[tuple[str, str], float] = {}
    for node in reversed(topo):
        upward_priority[node] = min(
            1.0e100, self_weight[node] + sum(upward_priority[parent] for parent in parents[node])
        )
    return deps, upward_priority, topo_depth


def _compile_requests(state: CacheState, requests: Mapping, cores: int) -> tuple[int, dict]:
    """Run the same overload tasks as deferred warm-up in a fresh worker group."""
    from ..core.kernels import declarations
    from .graph import run_graph

    tasks = compile_tasks(replace(state, missing=requests))
    if tasks:
        _, upward_priority, topo_depth = estimate_compile_plan(declarations())
        tasks = sorted(
            tasks,
            key=lambda task: (
                topo_depth.get(task.args[0], 0),
                -state.seconds.get(task.args[0], 0.0),
                -upward_priority.get(task.args[0], 0.0),
                -len(requests[task.args[0]]),
                task.args[0],
            ),
        )
    count, timings = 0, {}
    if tasks:
        values = run_graph(
            tasks, cores=cores, max_workers=max(1, min(cores, len(tasks))), in_process=False,
            priorities={task.key: float(len(tasks) - index) for index, task in enumerate(tasks)},
        )
        for name, compiled, elapsed in values.values():
            count += compiled
            timings[name] = timings.get(name, 0.0) + elapsed
    return count, timings


def plan_warm_up(
    roots: Iterable[str],
    requests: Mapping,
    *,
    cache: Path | None = None,
    store: Path | None = None,
    key: str | None = None,
    key_closure: CodeIdentity | Iterable[str] | None = None,
) -> CacheState:
    """Seed the cache and find what warm-up must compile: per function, the union of declared and learned overloads
    and those the cache lacks (``state.missing``). Compiles nothing.

    The caller preloads roots and sets NUMBA_CACHE_DIR before importing Numba. Store I/O failures only log; a cache
    that cannot be prepared leaves an empty plan (dispatch stays lazy)."""
    from numba.core.registry import cpu_target

    from ..core.kernels import declarations

    roots = tuple(roots)
    closure = code_dependency_identity(roots, pinned=False) if key_closure is None else key_closure
    check_closure(roots, closure)
    failures = _activate_caches()
    if failures:
        _LOG.warning("some kernel caches unavailable; dispatch remains lazy: %s", failures)
    directory = Path(os.environ["NUMBA_CACHE_DIR"]) if cache is None else Path(cache)
    storage = store_directory() if store is None else Path(store)
    state = CacheState(directory.name if key is None else key, directory, storage)
    snapshot = None if storage is None else storage / state.key / _SNAPSHOT
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if snapshot is not None and snapshot.is_file():
            state.seeded = _seed(directory, snapshot)
            state.published = True
        state.baseline = _listing(directory)
    except (OSError, tarfile.TarError) as error:
        _LOG.warning("kernel snapshot unavailable; using lazy compilation: %s", error)
        return state
    # Snapshot this invocation's declarations before unpickling learned signatures: unpickling may import
    # modules defining custom types that this invocation's workers never import. Because commands share
    # package_cache_key(), filter learned overloads to cacheable declarations so foreign stages and
    # non-cacheable helpers (cache=False, or empty overloads=(), which never write standalone .nbi/.nbc
    # files) never enter disk-cache miss detection or trigger unnecessary cache.tar rewrites.
    all_declarations = declarations()
    cacheable = {(d.module, d.function): set(d.overloads) for d in all_declarations if d.cache and d.overloads}
    excluded = {(d.module, d.function) for d in all_declarations if not d.cache or not d.overloads}
    learned, state.seconds = ({}, {}) if storage is None else _read_manifest(storage / state.key)
    # Never omit an imported cacheable declaration with overloads just because a caller supplied a partial request set.
    state.required = {name: set(sigs) for name, sigs in cacheable.items()}
    state.union = {name: set(sigs) for name, sigs in learned.items() if name in cacheable and sigs}
    for source in (requests, state.required):
        for name, signatures in source.items():
            if name in excluded or not signatures:
                continue
            state.union.setdefault(name, set()).update(signatures)
    target = cpu_target.target_context.codegen().magic_tuple()
    present = _cached_overloads(directory, target)
    missing = {name: set(sigs) - present.get(name, set()) for name, sigs in state.union.items()}
    state.missing = {name: sigs for name, sigs in missing.items() if sigs}
    state.requested = sum(map(len, state.missing.values()))
    return state


def warm_up(
    roots: Iterable[str],
    requests: Mapping,
    cores: int,
    *,
    cache: Path | None = None,
    store: Path | None = None,
    key: str | None = None,
    key_closure: CodeIdentity | Iterable[str] | None = None,
) -> CacheState:
    """Seed and warm declarations plus learned signatures before scientific pools.

    The caller preloads roots and sets NUMBA_CACHE_DIR before importing Numba.
    One graph task per overload compiles the missing set; a second graph with
    fresh workers verifies the newly compiled overloads after a cold compile.
    Learned failures are counted/skipped; declared overload failures raise
    InvariantError. Store I/O failures only log. Call publish(state) in a
    finally block, including after scientific failure.
    """
    state = plan_warm_up(roots, requests, cache=cache, store=store, key=key, key_closure=key_closure)
    state.compiled, timings = _compile_requests(state, state.missing, cores)
    state.seconds.update(timings)
    total = sum(map(len, state.union.values()))
    state.verified = total
    if state.requested:
        # The first graph has closed its workers. Verify the newly compiled
        # overloads in fresh processes without re-verifying already-cached entries.
        verified_missing, _ = _compile_requests(state, state.missing, cores)
        state.verified = total - state.requested + verified_missing
    state.stale = state.compiled < state.requested or state.verified < total
    state.skipped = total - state.verified
    return state


def kernel_task_key(name: tuple[str, str], overload: int = 0):
    """The graph key of the compile task of function ``name``'s ``overload``-th missing overload (compile_tasks)."""
    from .graph import TaskKey

    return TaskKey("kernels", "compile", "run", f"{name[0]}:{name[1]}#{overload}")


def restrict_warmup(state: CacheState, modules: set[str]) -> None:
    """Keep only the scheduled warm-up misses. Other overloads can still compile and be learned lazily."""
    for name in tuple(state.missing):
        if name[0] not in modules:
            missing = state.missing.pop(name)
            state.union[name].difference_update(missing)
            state.requested -= len(missing)


def compile_tasks(state: CacheState) -> tuple:
    """The plan's compilations as graph tasks, one per missing overload, for a caller that runs them beside its
    stages instead of before them (interface.run). The caller attaches each consumer's missing compile keys as
    dependencies before admitting that stage; unrelated work can proceed. Overload locks still protect shared
    callees and lazy callers, and index locks every save (install_compile_lock). There is no verify pass on this
    route. One task per missing overload allows a function's overloads to compile in parallel."""
    from numba.core.serialize import dumps

    from .graph import ResourceRequest, Task

    return tuple(
        Task(
            kernel_task_key(name, index),
            compile_kernel,
            args=(name, dumps((signature,)), dumps(set(state.required.get(name, ())) & {signature})),
            resources=ResourceRequest(1, 1),
        )
        for name, signatures in sorted(state.missing.items())
        for index, signature in enumerate(sorted(signatures, key=str))
    )


def record_compiled(state: CacheState, values: Mapping) -> None:
    """Fold compile_tasks' results into the warm-up accounting before publication (seconds: per function, summed
    over its overloads' tasks)."""
    for name, signatures in state.missing.items():
        seconds = 0.0
        for index in range(len(signatures)):
            value = values.get(kernel_task_key(name, index))
            if value is not None:
                _, compiled, elapsed = value
                state.compiled += compiled
                seconds += elapsed
        if seconds:
            state.seconds[name] = seconds
    state.verified = sum(map(len, state.union.values())) - (state.requested - state.compiled)
    state.stale = state.compiled < state.requested
    state.skipped = state.requested - state.compiled


def publish(state: CacheState | None) -> None:
    """Publish cache and learned overloads atomically; cache-store failures only log."""
    if state is None or state.store is None:
        return
    try:
        _publish(state)
    except Exception as error:
        _LOG.warning("could not publish kernel cache to %s (%s: %s)", state.store, type(error).__name__, error)


def _read_snapshot_listing(
    snapshot: Path, index_path: Path
) -> tuple[int, int, int | None, dict[str, tuple[int, int]]] | None:
    """Return ``(size, mtime_ns, ino, {relpath: (size, mtime_ns)})`` for ``snapshot`` if it still matches stat()."""
    try:
        st = snapshot.stat()
        meta = json.loads(index_path.read_bytes().decode())
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(meta, dict):
        return None
    if meta.get("size") != st.st_size or meta.get("mtime_ns") != st.st_mtime_ns:
        return None
    saved_ino = meta.get("ino")
    if saved_ino is not None and saved_ino != st.st_ino:
        return None
    raw_files = meta.get("files")
    if not isinstance(raw_files, list):
        return None
    try:
        listing = {str(name): (int(sz), int(mt)) for name, sz, mt in raw_files}
    except (ValueError, TypeError):
        return None
    return st.st_size, st.st_mtime_ns, (int(saved_ino) if saved_ino is not None else None), listing


def _copy_fd_range(src_fd: int, dst_fd: int, offset: int, length: int) -> None:
    """Copy ``length`` bytes from ``src_fd`` at ``offset`` into ``dst_fd`` using copy_file_range when available."""
    remaining = length
    pos = offset
    copy_range = getattr(os, "copy_file_range", None)
    if copy_range is not None:
        while remaining > 0:
            try:
                copied = copy_range(src_fd, dst_fd, remaining, offset_src=pos)
            except OSError:
                break
            if copied == 0:
                raise OSError("unexpected EOF copying kernel snapshot")
            pos += copied
            remaining -= copied
        if remaining == 0:
            return
    while remaining > 0:
        chunk = os.pread(src_fd, min(1 << 20, remaining), pos)
        if not chunk:
            raise OSError("unexpected EOF copying kernel snapshot")
        view = memoryview(chunk)
        written = 0
        while written < len(view):
            written += os.write(dst_fd, view[written:])
        pos += len(chunk)
        remaining -= len(chunk)


def _publish(state: CacheState) -> None:
    from numba.core.serialize import dumps

    cache_directory, store, key = state.cache_directory, state.store, state.key
    assert store is not None
    files = _listing(cache_directory)
    changed = bool(files) and not (state.published and files == state.baseline)
    if not (changed or state.stale):
        return
    directory = store / key
    snapshot = directory / _SNAPSHOT
    index_path = directory / _SNAPSHOT_INDEX
    manifest_path = directory / _MANIFEST
    saved_meta = _read_snapshot_listing(snapshot, index_path) if changed else None
    saved_listing = saved_meta[3] if saved_meta is not None else None
    if changed and saved_listing is not None and saved_listing == files:
        # Existing published archive already holds the exact cache listing; skip full 254 MB rewrite (F229).
        changed = False
        if not state.stale and manifest_path.exists():
            return
    store.mkdir(parents=True, exist_ok=True)
    if changed:
        directory.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{_SNAPSHOT}.", suffix=".tmp", dir=directory)
        temporary = Path(tmp_name)
        functions: dict[tuple[str, str], list[str]] = {}
        others: list[str] = []
        for name in sorted(files):
            parts = Path(name).parts
            base = _cache_function_base(parts[1]) if len(parts) == 2 else None
            if base is not None:
                functions.setdefault((parts[0], base), []).append(parts[1])
            else:
                others.append(name)
        changed_funcs: set[tuple[str, str]] | None = None
        if saved_listing is not None and snapshot.exists():
            changed_funcs = set()
            for (subdir, base), listed_names in functions.items():
                if any(saved_listing.get(f"{subdir}/{fname}") != files.get(f"{subdir}/{fname}") for fname in listed_names):
                    changed_funcs.add((subdir, base))
            # Also detect removed members belonging to any remaining function.
            for prev_name in saved_listing:
                if prev_name not in files:
                    parts = Path(prev_name).parts
                    base = _cache_function_base(parts[1]) if len(parts) == 2 else None
                    if base is not None and (parts[0], base) in functions:
                        changed_funcs.add((parts[0], base))
        incremental = (
            saved_meta is not None
            and changed_funcs is not None
            and len(functions) > 0
            and len(changed_funcs) * 2 < len(functions)
            and all(saved_listing.get(name) == files.get(name) for name in others)
        )
        try:
            import numba
            from numba.core.compiler_lock import global_compiler_lock
            from ..core.kernels import _compile_lock

            def add_bytes(archive: tarfile.TarFile, member_name: str, data: bytes) -> None:
                info = tarfile.TarInfo(name=member_name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))

            def add_file(archive: tarfile.TarFile, member_name: str, source_path: Path) -> None:
                st = source_path.stat()
                info = tarfile.TarInfo(name=member_name)
                info.size = st.st_size
                with source_path.open("rb") as src_handle:
                    archive.addfile(info, src_handle)

            archived_members: set[str] = set()
            with os.fdopen(fd, "wb") as raw:
                preserved_members: set[str] = set()
                if incremental:
                    assert saved_meta is not None and changed_funcs is not None
                    saved_size, saved_mtime_ns, saved_ino, _ = saved_meta
                    src_fd: int | None = None
                    try:
                        # Open snapshot once by fd and verify fstat matches saved_meta to prevent TOCTOU (HIGH-9).
                        src_fd = os.open(snapshot, os.O_RDONLY)
                        src_st = os.fstat(src_fd)
                        if (
                            src_st.st_size != saved_size
                            or src_st.st_mtime_ns != saved_mtime_ns
                            or (saved_ino is not None and src_st.st_ino != saved_ino)
                        ):
                            incremental = False
                        else:
                            dup_fd = os.dup(src_fd)
                            try:
                                old_fh = os.fdopen(dup_fd, "rb")
                            except BaseException:
                                os.close(dup_fd)
                                raise
                            with old_fh, tarfile.open(fileobj=old_fh, mode="r:") as old_archive:
                                members = old_archive.getmembers()
                            old_names = {member.name for member in members}
                            # Repack any function missing a listed file from the old archive (prevents permanent omission).
                            for (subdir, base), listed_names in functions.items():
                                if (subdir, base) not in changed_funcs and not all(
                                    f"{subdir}/{fname}" in old_names for fname in listed_names
                                ):
                                    changed_funcs.add((subdir, base))
                            spans: list[tuple[int, int]] = []
                            for member in members:
                                mname = member.name
                                if mname not in files:
                                    continue
                                parts = Path(mname).parts
                                base = _cache_function_base(parts[1]) if len(parts) == 2 else None
                                if base is not None and (parts[0], base) in changed_funcs:
                                    continue
                                end_off = member.offset_data + ((member.size + 511) & ~511)
                                if spans and spans[-1][1] == member.offset:
                                    spans[-1] = (spans[-1][0], end_off)
                                else:
                                    spans.append((member.offset, end_off))
                                preserved_members.add(mname)
                            raw.flush()
                            dst_fd = raw.fileno()
                            for start_off, end_off in spans:
                                _copy_fd_range(src_fd, dst_fd, start_off, end_off - start_off)
                            raw.seek(0, os.SEEK_END)
                            archived_members.update(preserved_members)
                    except (OSError, tarfile.TarError):
                        raw.seek(0)
                        raw.truncate(0)
                        preserved_members.clear()
                        archived_members.clear()
                        incremental = False
                    finally:
                        if src_fd is not None:
                            os.close(src_fd)
                with tarfile.open(fileobj=raw, mode="w", copybufsize=1 << 20) as archive:
                    funcs_to_pack = sorted(changed_funcs) if incremental and changed_funcs is not None else sorted(functions)
                    for subdir, base in funcs_to_pack:
                        listed_names = functions[(subdir, base)]
                        subdir_path = cache_directory / subdir
                        index_name = f"{base}.nbi"
                        index = subdir_path / index_name
                        with global_compiler_lock, _compile_lock(f"{index}.lock"):
                            try:
                                index_bytes = index.read_bytes()
                            except FileNotFoundError:
                                continue
                            names_set = {index_name}
                            parsed = False
                            try:
                                # Read this function's .nbi inside its exclusive lock so a concurrent compile
                                # cannot leave the archived index referencing an omitted .nbc without rescanning
                                # the entire cache subdirectory per function.
                                buf = io.BytesIO(index_bytes)
                                if pickle.load(buf) == numba.__version__:
                                    _, idx_map = pickle.loads(buf.read())
                                    if isinstance(idx_map, dict):
                                        names_set.update(v for v in idx_map.values() if isinstance(v, str))
                                        parsed = True
                            except Exception:
                                pass
                            extra_names: set[str] = set()
                            if parsed:
                                extra_names = set(listed_names) - names_set
                            else:
                                names_set.update(
                                    entry.name
                                    for entry in os.scandir(subdir_path)
                                    if entry.is_file() and _cache_function_base(entry.name) == base
                                )
                            planned: list[tuple[str, bytes | Path]] = []
                            try:
                                for fname in sorted(names_set | extra_names):
                                    member = f"{subdir}/{fname}"
                                    if fname == index_name:
                                        planned.append((member, index_bytes))
                                    elif fname in extra_names:
                                        src = subdir_path / fname
                                        if src.exists():
                                            planned.append((member, src))
                                    else:
                                        src = subdir_path / fname
                                        if not src.exists():
                                            raise FileNotFoundError(src)
                                        planned.append((member, src))
                            except FileNotFoundError:
                                continue
                            for member, item in planned:
                                if isinstance(item, bytes):
                                    add_bytes(archive, member, item)
                                    archived_members.add(member)
                                else:
                                    try:
                                        add_file(archive, member, item)
                                        archived_members.add(member)
                                    except FileNotFoundError:
                                        continue
                    for name in others:
                        if name in preserved_members:
                            continue
                        try:
                            add_file(archive, name, cache_directory / name)
                            archived_members.add(name)
                        except FileNotFoundError:
                            continue
                raw.flush()
                snap_st = os.fstat(raw.fileno())
            os.replace(temporary, snapshot)
            try:
                _write_atomically(
                    index_path,
                    json.dumps(
                        {
                            "size": snap_st.st_size,
                            "mtime_ns": snap_st.st_mtime_ns,
                            "ino": snap_st.st_ino,
                            "files": [
                                [n, sz, mt] for n, (sz, mt) in sorted(files.items()) if n in archived_members
                            ],
                        },
                        separators=(",", ":"),
                    ).encode(),
                )
            except OSError:
                pass
        finally:
            temporary.unlink(missing_ok=True)
    overloads = _cached_overloads(cache_directory)
    directory.mkdir(parents=True, exist_ok=True)
    _write_atomically(
        manifest_path,
        dumps(
            dict(
                overloads={name: tuple(sigs) for name, sigs in overloads.items()},
                seconds={name: value for name, value in state.seconds.items() if name in overloads},
            )
        ),
    )
    recent = []
    for path in store.glob(f"*/{_SNAPSHOT}"):
        try:
            recent.append((path.stat().st_mtime, path.parent))
        except FileNotFoundError:
            pass
    for _, stale in sorted(recent, reverse=True)[KEEP_KEYS:]:
        shutil.rmtree(stale, ignore_errors=True)
