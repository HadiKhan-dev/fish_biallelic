"""Declare Numba overloads without forcing signatures or changing lazy dispatch.

A declaration records exact Numba argument types, including layout, read-only arrays,
literals and optionals. The signature codec stores exact Numba types.
Runtime code explicitly requests warm-up; importing a declaration compiles
nothing and creates no files. The only registry is this small kernel inventory.
"""

from __future__ import annotations

import base64
import fcntl
import functools
import hashlib
import itertools
import os
import pickle
import re
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

import numba
from numba import types as _nt
from numba.core.serialize import dumps

# Numba names a parallel loop's native function after hash(parfor), the loop's IR object (numba's IR objects hash by
# id(), i.e. by address), followed by the mangled argument types: "__numba_parfor_gufunc_0x<address>...". Worker
# processes started alike allocate alike, so two different kernels with the same argument types compiled in two
# workers can receive the same symbol. A process that later loads both from the kernel cache links both callers to
# one of the two loops and silently runs the wrong code. Each process therefore
# hashes parfors with its own random salt and numba's per-process parfor counter: names differ between processes,
# and within a process a reused address no longer repeats a name. Parfor equality and identity semantics are
# unchanged (distinct parfors keep distinct hashes); no computed value depends on the name.
_PARFOR_SALT = [int.from_bytes(os.urandom(8), "little")]


def _new_parfor_salt() -> None:
    _PARFOR_SALT[0] = int.from_bytes(os.urandom(8), "little")


def _salted_parfor_hash(parfor: Any) -> int:
    return hash((_PARFOR_SALT[0], id(parfor), getattr(parfor, "id", -1)))


def _unique_parfor_symbols() -> None:
    """Install the salted parfor hash (above) once; forked children (fork and forkserver workers) draw a new salt."""
    from numba.parfors.parfor import Parfor

    if Parfor.__hash__ is not _salted_parfor_hash:
        Parfor.__hash__ = _salted_parfor_hash
        os.register_at_fork(after_in_child=_new_parfor_salt)


_unique_parfor_symbols()


# Numba also tags the native symbol of every compiled function with a per-process counter
# (numba.core.bytecode.FunctionIdentity._unique_ids, the "[abi:v<N>]" part of the name). Functions made by one
# factory share a qualified name and differ only in that tag: numba's own sort implementations are such closures
# (numba.misc.quicksort.make_quicksort_impl: one run_quicksort, make_res, partition per kind, comparison and argsort
# flag). Worker processes forked alike start from the same counter value, so the argsort implementation compiled in
# one worker and the value-sort implementation compiled in another can receive the same symbol for the same array
# type. Both are stored in the kernel cache; a process that loads both links both callers to one of them: np.argsort
# then returns sorted values read as indices (a crash), or np.sort returns a permutation read as values (silently
# wrong numbers). Each process therefore starts the counter at its own random 56-bit offset, redrawn after a fork:
# the tags of two processes never meet, and within a process they stay unique and increasing as before. No computed
# value depends on a symbol name.
def _new_function_ids() -> None:
    from numba.core.bytecode import FunctionIdentity

    FunctionIdentity._unique_ids = itertools.count(1 + int.from_bytes(os.urandom(7), "little"))


def _unique_function_symbols() -> None:
    """Start numba's function-identity counter at a per-process random offset (above), also in forked children."""
    _new_function_ids()
    os.register_at_fork(after_in_child=_new_function_ids)


_unique_function_symbols()

__all__ = [
    "KernelDeclaration",
    "SAMPLES_PER_THREAD",
    "bounded_team",
    "sample_team",
    "sigs",
    "overload_table",
    "ro_view",
    "kernel",
    "install_signature_guard",
    "install_compile_lock",
    "enable_caches",
    "declarations",
    "encode_signature",
    "decode_signature",
    "manifest",
    "requests_from_manifest",
]

_SCALARS: dict[str, Any] = {
    "b": _nt.boolean,
    "bool": _nt.boolean,
    "i8": _nt.int8,
    "i16": _nt.int16,
    "i32": _nt.int32,
    "i64": _nt.int64,
    "u8": _nt.uint8,
    "u16": _nt.uint16,
    "u32": _nt.uint32,
    "u64": _nt.uint64,
    "f32": _nt.float32,
    "f64": _nt.float64,
    "none": _nt.none,
    "rng": _nt.NumPyRandomGeneratorType("NumPyRandomGeneratorType"),
}

_ARRAY_RE = re.compile(
    r"^(b|bool|i8|i16|i32|i64|u8|u16|u32|u64|f32|f64)\[(\d+)\]((?::(?:ro|rw|C|A|F|\?))*)$"
)
_MATCHING = {")": "(", "]": "["}


def _split_top(text: str, sep: str) -> list[str]:
    """Split ``text`` on ``sep`` outside balanced parentheses and brackets."""
    parts: list[str] = []
    stack: list[str] = []
    start = 0
    for idx, ch in enumerate(text):
        if ch in "([":
            stack.append(ch)
        elif ch in ")]":
            if not stack or stack[-1] != _MATCHING[ch]:
                raise ValueError(f"unbalanced delimiter in signature {text!r}")
            stack.pop()
        elif ch == sep and not stack:
            parts.append(text[start:idx])
            start = idx + 1
    if stack:
        raise ValueError(f"unbalanced delimiter in signature {text!r}")
    parts.append(text[start:])
    return parts


def _wrapped_call(text: str, prefix: str) -> str | None:
    """Return the inner argument text when ``text`` is a single ``prefix...)`` call."""
    if not (text.startswith(prefix) and text.endswith(")")):
        return None
    depth = 0
    for idx in range(len(prefix) - 1, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[len(prefix) : -1] if idx == len(text) - 1 else None
    return None


def _parse_literal_value(raw: str) -> Any:
    s = raw.strip()
    if not s:
        raise ValueError("empty literal value")
    if s == "True":
        return True
    if s == "False":
        return False
    if s == "None":
        return None
    try:
        return int(s)
    except ValueError:
        return float(s)


def _expand_atom(expr: str, aliases: Mapping[str, tuple[Any, ...]]) -> tuple[Any, ...]:
    s = expr.strip()
    if not s:
        raise ValueError("empty type expression")
    if "|" in s:
        alts = _split_top(s, "|")
        if len(alts) > 1:
            out: list[Any] = []
            for alt in alts:
                out.extend(_expand_atom(alt, aliases))
            return tuple(dict.fromkeys(out))
    if s in aliases:
        return aliases[s]
    if s in _SCALARS:
        return (_SCALARS[s],)
    match = _ARRAY_RE.match(s)
    if match:
        dtype = _SCALARS[match.group(1)]
        ndim = int(match.group(2))
        layout = "C"
        ro_choices: tuple[bool, ...] = (False,)
        for mod in (p for p in match.group(3).split(":") if p):
            if mod in ("C", "A", "F"):
                layout = mod
            elif mod == "ro":
                ro_choices = (True,)
            elif mod == "rw":
                ro_choices = (False,)
            elif mod == "?":
                ro_choices = (False, True)
        return tuple(_nt.Array(dtype, ndim, layout, readonly=ro, aligned=True) for ro in ro_choices)
    if (inner := _wrapped_call(s, "lit(")) is not None:
        return (_nt.literal(_parse_literal_value(inner)),)
    if (inner := _wrapped_call(s, "omit(")) is not None:
        return (_nt.Omitted(_parse_literal_value(inner)),)
    if (inner := _wrapped_call(s, "list(")) is not None:
        return tuple(_nt.ListType(item) for item in _expand_atom(inner, aliases))
    if (inner := _wrapped_call(s, "opt(")) is not None:
        return tuple(_nt.Optional(item) for item in _expand_atom(inner, aliases))
    if (inner := _wrapped_call(s, "uni(")) is not None:
        args = _split_top(inner, ",")
        if len(args) != 2:
            raise ValueError(f"uni() expects 2 args: {s!r}")
        count = int(args[1].strip())
        if count < 0:
            raise ValueError(f"uni() count must be non-negative: {s!r}")
        return tuple(_nt.UniTuple(item, count) for item in _expand_atom(args[0], aliases))
    if (inner := _wrapped_call(s, "(")) is not None:
        stripped = inner.strip()
        if not stripped:
            return (_nt.Tuple(()),)
        return tuple(_nt.Tuple(combo) for combo in _expand_arg_list(stripped, aliases))
    raise ValueError(f"unknown Numba type expression: {s!r}")


def _expand_arg_list(spec: str, aliases: Mapping[str, tuple[Any, ...]]) -> tuple[tuple[Any, ...], ...]:
    """Expand a comma-separated DSL argument list into exact Numba signature tuples."""
    s = spec.strip()
    if not s:
        return ((),)
    raw_items = [p.strip() for p in _split_top(s, ",")]
    if raw_items and raw_items[-1] == "":
        raw_items.pop()
    slots: list[tuple[Any, ...]] = []
    for item in raw_items:
        if "*" in item:
            parts = _split_top(item, "*")
            if len(parts) > 2:
                raise ValueError(f"invalid repeat expression: {item!r}")
            if len(parts) == 2:
                raw_count = parts[1].strip()
                if not raw_count.isdigit() or int(raw_count) < 1:
                    raise ValueError(f"repeat count must be a positive integer: {item!r}")
                expanded = _expand_atom(parts[0], aliases)
                slots.extend([expanded] * int(raw_count))
                continue
        slots.append(_expand_atom(item, aliases))
    return tuple(itertools.product(*slots))


def _resolve_aliases(aliases: Mapping[str, Any] | None) -> dict[str, tuple[Any, ...]]:
    """Resolve DSL aliases in declaration order (later aliases may reference earlier ones)."""
    if not aliases:
        return {}
    resolved: dict[str, tuple[Any, ...]] = {}
    for name, val in aliases.items():
        if isinstance(val, str):
            resolved[name] = _expand_atom(val, resolved)
        elif isinstance(val, (tuple, list)):
            out: list[Any] = []
            for item in val:
                if isinstance(item, str):
                    out.extend(_expand_atom(item, resolved))
                else:
                    out.append(item)
            resolved[name] = tuple(dict.fromkeys(out))
        else:
            resolved[name] = (val,)
    return resolved


@functools.cache
def _cached_sigs_no_ns(spec: str) -> tuple[tuple[Any, ...], ...]:
    return tuple(dict.fromkeys(_expand_arg_list(spec, {})))


def sigs(*specs: str | tuple[Any, ...], **aliases: Any) -> tuple[tuple[Any, ...], ...]:
    """Expand compact signature strings or raw Numba type tuples into deduplicated overload tuples."""
    resolved = _resolve_aliases(aliases) if aliases else None
    out: list[tuple[Any, ...]] = []
    for spec in specs:
        if isinstance(spec, str):
            if resolved is None:
                out.extend(_cached_sigs_no_ns(spec))
            else:
                out.extend(_expand_arg_list(spec, resolved))
        else:
            out.append(tuple(spec))
    return tuple(dict.fromkeys(out))


def overload_table(
    entries: Mapping[str, str | Iterable[str | tuple[Any, ...]]],
    **aliases: Any,
) -> dict[str, tuple[tuple[Any, ...], ...]]:
    """Build a module's ``{name: overloads}`` dict once using shared DSL aliases."""
    resolved = _resolve_aliases(aliases)
    out: dict[str, tuple[tuple[Any, ...], ...]] = {}
    for key, spec in entries.items():
        specs = (spec,) if isinstance(spec, str) else tuple(spec)
        expanded: list[tuple[Any, ...]] = []
        for item in specs:
            if isinstance(item, str):
                expanded.extend(_expand_arg_list(item, resolved) if resolved else _cached_sigs_no_ns(item))
            else:
                expanded.append(tuple(item))
        out[key] = tuple(dict.fromkeys(expanded))
    return out


@dataclass(frozen=True)
class KernelDeclaration:
    """One importable dispatcher and its intended argument-type tuples."""

    module: str
    function: str
    overloads: tuple[tuple[Any, ...], ...]
    dispatcher: Any
    cache: bool = False


_CACHE_STATE_LOCK = threading.RLock()
_DECLARATIONS: dict[tuple[str, str], KernelDeclaration] = {}
_CACHED_DISPATCHERS: set[Any] = set()
_UNSET = object()
_CACHES_ENABLED: bool = False
_ENABLED_CACHE_DIR: str | None = None


def _activate_dispatcher_cache(dispatcher: Any) -> bool:
    with _CACHE_STATE_LOCK:
        if dispatcher in _CACHED_DISPATCHERS:
            return True
        if _ENABLED_CACHE_DIR:
            numba.config.CACHE_DIR = _ENABLED_CACHE_DIR
        try:
            dispatcher.enable_caching()
        except (OSError, RuntimeError):
            return False
        _CACHED_DISPATCHERS.add(dispatcher)
        return True


def ro_view(array: Any) -> Any:
    """Return a zero-copy read-only view of ``array`` (or ``array`` unchanged if already read-only).

    Used at Python-to-Numba boundaries so kernels compile a single ``:ro`` overload instead of a
    Cartesian product of ``:rw`` and ``:ro`` variants without copying data or mutating caller flags.
    """
    if getattr(getattr(array, "flags", None), "writeable", False):
        view = array.view()
        view.flags.writeable = False
        return view
    return array


def kernel(*, overloads: str | Iterable[str | tuple[Any, ...]], **options: Any) -> Callable:
    """Decorate a function with lazy njit and record its intended overloads.

    ``overloads`` accepts a compact DSL string, or an iterable of DSL strings and/or
    argument-type tuples, never explicit return signatures.
    Exact duplicate overload tuples are deduplicated while preserving declaration order.
    Compilation options go unchanged to njit except cache=True, which is activated
    explicitly by enable_caches at runtime (and automatically for lazily imported
    modules once enable_caches has been activated). Fastmath is refused because the run's
    numerical policy excludes it. No compilation happens here, and actual dispatch
    stays open to additional signatures so the audit can find missing declarations.
    """
    if isinstance(overloads, str):
        signatures = sigs(overloads)
    else:
        expanded: list[tuple[Any, ...]] = []
        for signature in overloads:
            if isinstance(signature, str):
                expanded.extend(sigs(signature))
            else:
                expanded.append(tuple(signature))
        signatures = tuple(dict.fromkeys(expanded))
    cache = bool(options.pop("cache", False))
    if options.get("fastmath", False):
        raise ValueError("kernel numerical policy requires fastmath=False")

    def decorate(function: Callable) -> Any:
        # Numba's cache=True decorator creates its directory immediately, even
        # without a compilation. Defer that filesystem effect to the runtime.
        dispatcher = numba.njit(cache=False, **options)(function)
        key = function.__module__, function.__qualname__
        declaration = KernelDeclaration(*key, signatures, dispatcher, cache)
        dispatcher.kernel_declaration = declaration
        with _CACHE_STATE_LOCK:
            _DECLARATIONS[key] = declaration
            if cache and _CACHES_ENABLED:
                _activate_dispatcher_cache(dispatcher)
        return dispatcher

    return decorate


@contextmanager
def bounded_team(items: int) -> Iterator[None]:
    """Run the enclosed parallel kernels on at most ``items`` threads of the calling thread's current team, then
    restore the team. A parallel region wakes and joins every thread of its team, tens of microseconds of CPU each,
    whether or not the thread has a work item; a kernel with fewer items than threads should wake only its items."""
    previous = numba.get_num_threads()
    bounded = max(1, min(previous, int(items)))
    if bounded == previous:
        yield  # already within the bound (always on one thread): no team change to make or undo
        return
    numba.set_num_threads(bounded)
    try:
        yield
    finally:
        numba.set_num_threads(previous)


# The minimum grain of a kernel parallel over samples, when the work per sample is unknown: the team is sized so that
# each thread would take at least this many samples (the static OpenMP schedule gives each thread one contiguous
# slice). A slice of fewer samples of short work costs less than waking and joining its thread, tens of microseconds
# of CPU per parallel region (over a hundred on nodes held at base clock). Sample order and values never depend on
# the team.
SAMPLES_PER_THREAD = 8

# The grain above stands in for a work floor. When the caller supplies a scheduling estimate of one sample's work
# (site-diplotype cells: sites x K^2 for a component's messages), the grain is the samples that carry
# THREAD_WORK_FLOOR cells, g = min(SAMPLES_PER_THREAD, max(1, ceil(THREAD_WORK_FLOOR / work))), and a kernel's team
# is max(1, min(share, samples // g)); a limited share can still give a thread more samples than g: a 40-sample component of 300,000 sites and
# 6 founders can wake 40 threads instead of 5, and one of 2,000 sites (72,000 cells per sample) 10 instead of 5. On
# 8 CPUs that 2,000-site component runs 1.4x faster at 4 samples per thread than at 8 with the same CPU time, and
# spends 4% more CPU at 1. Threads change scheduling only; sample order and values never depend on them.
THREAD_WORK_FLOOR = 250_000


def samples_per_thread(work_per_sample: int = 0) -> int:
    """Samples one thread needs: SAMPLES_PER_THREAD, or fewer when each carries ``work_per_sample`` cells (> 0)."""
    if work_per_sample <= 0:
        return SAMPLES_PER_THREAD
    return min(SAMPLES_PER_THREAD, max(1, -(-THREAD_WORK_FLOOR // int(work_per_sample))))


def sample_team(samples: int, share: int, work_per_sample: int = 0) -> int:
    """Threads for parallel regions over ``samples`` samples within a share of ``share`` CPUs: at most one thread per
    samples_per_thread(work_per_sample) samples, never fewer than one."""
    return max(1, min(int(share), int(samples) // samples_per_thread(work_per_sample)))


def _writable_directory(directory: str) -> bool:
    """Whether ``directory`` exists or can be created, and can be written (as Numba's own cache locator requires)."""
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError:
        return False
    return os.access(directory, os.W_OK | os.X_OK)


# Compile locks this process holds: lock path -> [descriptor, depth]. Touched only under Numba's global compiler lock,
# which serializes this process's compilations (the index save lock is taken inside it too).
_COMPILE_LOCKS: dict[str, list[int]] = {}
# Functions (cache index paths) with an overload this process is compiling under its overload lock -> depth.
_COMPILING: dict[str, int] = {}


@contextmanager
def _compile_lock(path: str):
    """Hold ``path``'s exclusive file lock, re-entrantly within this process (a recursive kernel compiles itself)."""
    held = _COMPILE_LOCKS.get(path)
    if held is not None:
        held[1] += 1
        try:
            yield
        finally:
            held[1] -= 1
        return
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        descriptor = None
    if descriptor is not None:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
        except OSError:  # a filesystem without locks
            os.close(descriptor)
            descriptor = None
        except BaseException:
            os.close(descriptor)
            raise
    if descriptor is None:
        yield
        return
    _COMPILE_LOCKS[path] = [descriptor, 1]
    try:
        yield
    finally:
        del _COMPILE_LOCKS[path]
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def install_signature_guard() -> None:
    """Use a cached Numba kernel only when it was compiled for the requested argument types.

    Numba trusts its cache index. Processes that save different overloads of one function at the same time (or
    external callers writing to a shared cache) can leave an index entry naming another overload's data file or a
    truncated cache file, causing loading to return the wrong kernel (triggering TypingError on callees such as
    apply_bridge) or crash on unpickling. Such entries are treated as cache misses and compiled again.
    """
    from numba.core import caching, sigutils

    load = caching.Cache._load_overload
    if getattr(load, "checks_signature", False):
        return

    def load_checked(self, sig, target_context):
        try:
            data = load(self, sig, target_context)
        except (OSError, EOFError, pickle.UnpicklingError, ValueError, KeyError):
            return None
        signature = getattr(data, "signature", None)
        if signature is not None and tuple(signature.args) != tuple(sigutils.normalize_signature(sig)[0]):
            return None
        return data

    cast(Any, load_checked).checks_signature = True
    cast(Any, caching.Cache)._load_overload = load_checked


def install_compile_lock() -> None:
    """Compile each cached kernel overload once per cache, in whichever process needs it first; save atomically.

    Numba checks a function's disk cache, then compiles and saves on a miss. Processes that missed one overload at
    the same time each compiled it, and Numba's stock IndexDataCacheFile.save writes the index (.nbi) before its
    data file (.nbc), exposing a torn-index window to concurrent unlocked readers. Here:

    * a process holds an overload's lock file (beside its function's cache index) from its cache check to its save:
      another process needing that overload meanwhile waits, then loads what the first saved. Overloads of one
      function compile in parallel;
    * every save of a function's index and data files holds the function's index lock, writes the data file (.nbc)
      BEFORE updating the index (.nbi), and allocates a fresh data file if a torn index shared a data name across
      multiple keys.
    """
    from numba.core import caching, sigutils
    from numba.core.compiler_lock import global_compiler_lock
    from numba.core.dispatcher import Dispatcher

    compile_fn = Dispatcher.compile
    if getattr(compile_fn, "locks_cache", False):
        return

    def compile_once(self, sig):
        index = getattr(getattr(getattr(self, "_cache", None), "_cache_file", None), "_index_path", None)
        if index is None:  # no disk cache: nothing is shared with other processes
            return compile_fn(self, sig)
        with global_compiler_lock:
            args, _ = sigutils.normalize_signature(sig)
            if tuple(args) in self.overloads or index in _COMPILING:
                return compile_fn(self, sig)
            digest = hashlib.sha256(str(tuple(args)).encode("utf-8", "surrogateescape")).hexdigest()[:16]
            with _compile_lock(f"{index}.{digest}.lock"):
                _COMPILING[index] = _COMPILING.get(index, 0) + 1
                try:
                    return compile_fn(self, sig)
                finally:
                    _COMPILING[index] -= 1
                    if not _COMPILING[index]:
                        del _COMPILING[index]

    def save_locked(self, key, data):
        with global_compiler_lock, _compile_lock(self._index_path + ".lock"):
            try:
                overloads = self._load_index()
            except (OSError, EOFError, pickle.UnpicklingError, ValueError):
                overloads = {}
            data_name = overloads.get(key)
            shared = data_name is not None and sum(1 for v in overloads.values() if v == data_name) > 1
            if data_name is None or shared:
                existing = set(overloads.values())
                for i in itertools.count(1):
                    data_name = self._data_name(i)
                    if data_name not in existing:
                        break
                overloads[key] = data_name
                self._save_data(data_name, data)
                self._save_index(overloads)
            else:
                self._save_data(data_name, data)

    cast(Any, compile_once).locks_cache = True
    cast(Any, Dispatcher).compile = compile_once
    cast(Any, caching.IndexDataCacheFile).save = save_locked


def enable_caches(directory: str | os.PathLike[str] | None | object = _UNSET) -> tuple[str, ...]:
    """Activate requested disk caches explicitly, after runtime chooses its namespace.

    The engine calls this before warm-up or task execution, after importing kernels.
    Once activated, the enabled cache directory is sticky: any ``@kernel(cache=True)``
    module imported lazily later inherits the active cache directory upon registration.
    Pass an explicit ``directory`` to set or switch the sticky cache directory, omit it
    to use the current ``numba.config.CACHE_DIR``, or pass ``None`` to clear the sticky
    state. No compilation is forced. Always installs the signature guard and
    per-overload/index compile locks before enabling disk caches so direct callers
    (including tests and replay tools) never race on a shared Numba cache. Unavailable
    disk caches leave dispatch lazy and return their names for the runtime diagnostic;
    other kernels can still use their caches. A configured cache directory
    (NUMBA_CACHE_DIR) that cannot be created or written leaves every kernel lazy: Numba
    would otherwise fall back to a cache beside the source, inside the installed package.
    """
    global _CACHES_ENABLED, _ENABLED_CACHE_DIR

    with _CACHE_STATE_LOCK:
        if directory is None:
            from numba.core.caching import NullCache

            for dispatcher in tuple(_CACHED_DISPATCHERS):
                dispatcher._cache = NullCache()
            _CACHES_ENABLED = False
            _ENABLED_CACHE_DIR = None
            _CACHED_DISPATCHERS.clear()
            numba.config.CACHE_DIR = ""
            return ()

        if directory is _UNSET:
            target = getattr(numba.config, "CACHE_DIR", "") or ""
        else:
            target = os.fspath(cast(str | os.PathLike[str], directory))

        if target and not _writable_directory(target):
            switching = _CACHES_ENABLED and target != _ENABLED_CACHE_DIR
            return tuple(
                f"{entry.module}.{entry.function}"
                for entry in declarations()
                if entry.cache and (switching or entry.dispatcher not in _CACHED_DISPATCHERS)
            )

        if directory is not _UNSET:
            numba.config.CACHE_DIR = target
        if _CACHES_ENABLED and target != _ENABLED_CACHE_DIR:
            _CACHED_DISPATCHERS.clear()

        install_signature_guard()
        install_compile_lock()
        _CACHES_ENABLED = True
        _ENABLED_CACHE_DIR = target

        failures = []
        for declaration in declarations():
            if declaration.cache and declaration.dispatcher not in _CACHED_DISPATCHERS:
                if not _activate_dispatcher_cache(declaration.dispatcher):
                    failures.append(f"{declaration.module}.{declaration.function}")
        return tuple(failures)


def declarations() -> tuple[KernelDeclaration, ...]:
    """Return the currently imported declarations in module/function order."""
    with _CACHE_STATE_LOCK:
        return tuple(_DECLARATIONS[key] for key in sorted(_DECLARATIONS))


def encode_signature(signature: tuple[Any, ...]) -> dict[str, str]:
    """Encode exact trusted Numba types using the original base85 pickle format."""
    return {"text": str(signature), "pickle": base64.b85encode(dumps(signature)).decode("ascii")}


def decode_signature(encoded: dict[str, str]) -> tuple[Any, ...]:
    """Decode a trusted signature produced by the kernel manifest codec."""
    return pickle.loads(base64.b85decode(encoded["pickle"]))


def manifest() -> dict:
    """Describe imported kernels in the original format-1 release manifest shape."""
    entries = [
        dict(
            module=entry.module,
            function=entry.function,
            signatures=[encode_signature(s) for s in sorted(entry.overloads, key=str)],
            seconds=0.0,
        )
        for entry in declarations()
    ]
    return dict(format=1, numba_version=numba.__version__, overloads=entries)


def requests_from_manifest(data: dict) -> tuple[dict, dict]:
    """Decode a trusted format-1 manifest; incompatible declarations raise instead of disappearing.

    The engine decides how to report an incompatible toolchain; this codec raises
    decoding errors without choosing a reporting policy.
    """
    if data["format"] != 1:
        raise ValueError("unknown release manifest format")
    overloads: dict[tuple[str, str], set[tuple[Any, ...]]] = {}
    seconds: dict[tuple[str, str], float] = {}
    for entry in data["overloads"]:
        key = entry["module"], entry["function"]
        overloads.setdefault(key, set()).update(decode_signature(s) for s in entry["signatures"])
        seconds[key] = entry.get("seconds", 0.0)
    return overloads, seconds
