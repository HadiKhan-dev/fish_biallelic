"""Bind stored results to their static code dependency closure and canonical inputs.

Canonical value digests live in core.digest (ENG-06). Source walking encodes
relative paths, NUL separators and source bytes. Code identities follow local
imports, including package initializers; callers seed the graph with stage adapters,
input construction and decoding modules as well as science. No module is imported
while computing a closure. Once a process has fixed its installed sources (the engine runtime
does when it starts), each installed closure is hashed once. Standalone readers reuse a closure while the
installed source files match. Other roots are read afresh on each call.
"""

from __future__ import annotations

import ast
import contextvars
import functools
import hashlib
import os
import threading
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..core.digest import array_digest, canonical_json, json_digest, jsonable

__all__ = [
    "PACKAGE_ROOT",
    "PACKAGED_ASSET_DIRECTORY",
    "PACKAGED_ASSET_NAMES",
    "PACKAGED_ASSETS",
    "CodeIdentity",
    "canonical_json",
    "jsonable",
    "json_digest",
    "array_digest",
    "add_sources",
    "add_packaged_assets",
    "fix_installed_sources",
    "dependency_closure",
    "code_dependency_identity",
    "code_identity",
    "source_digest",
    "package_sources",
    "root_stage",
    "pin_generation",
    "pin_stage_sources",
    "pinned_stages",
    "pinned_assets",
]

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PACKAGED_ASSET_DIRECTORY = Path("science") / "pedigree" / "budget"
PACKAGED_ASSET_NAMES: tuple[str, ...] = (
    "combined.csv",
    "directional.npz",
    "edge.npz",
    "h_models.npz",
    "j_pair.npz",
    "joint.npz",
    "nnone.csv",
    "npair.csv",
    "nsingle.csv",
    "other.csv",
    "partial.csv",
    "set.csv",
    "sib.npz",
    "sibship.csv",
    "transmit.npz",
)
PACKAGED_ASSETS: tuple[Path, ...] = tuple(PACKAGED_ASSET_DIRECTORY / name for name in PACKAGED_ASSET_NAMES)


@dataclass(frozen=True)
class CodeIdentity:
    """The digest and inspectable module closure that produced a result."""

    digest: str
    modules: tuple[str, ...]


def add_sources(digest, directory: Path, root: Path | None = None) -> None:
    """Feed sorted source paths and bytes to a hasher as relative path, NUL separator and source bytes."""
    base = PACKAGE_ROOT if root is None else Path(root)
    for current, subdirectories, files in os.walk(directory):
        subdirectories[:] = sorted(name for name in subdirectories if name != "__pycache__")
        for name in sorted(files):
            if name.endswith(".py"):
                path = os.path.join(current, name)
                digest.update(str(os.path.relpath(path, base)).encode("utf-8", "surrogateescape") + b"\0")
                with open(path, "rb") as handle:
                    digest.update(handle.read())


def _packaged_asset_paths(root: Path) -> list[Path]:
    return [path for rel in PACKAGED_ASSETS if (path := root / rel).is_file()]


def add_packaged_assets(digest, root: Path | None = None) -> None:
    """Feed the packaged pedigree model assets under ``root`` (when present) in sorted order."""
    base = PACKAGE_ROOT if root is None else Path(root)
    for rel in PACKAGED_ASSETS:
        path = base / rel
        if path.is_file():
            digest.update(rel.as_posix().encode("utf-8", "surrogateescape") + b"\0")
            digest.update(path.read_bytes())


def _read_sources(root: Path) -> dict[Path, bytes]:
    """Read source files under ``root`` concurrently into one snapshot. Closure traversal then uses memory
    lookups, avoiding per-module filesystem round trips on shared storage."""
    from concurrent.futures import ThreadPoolExecutor

    paths = []
    for directory, subdirectories, files in os.walk(root):
        subdirectories[:] = [name for name in subdirectories if name != "__pycache__"]
        paths.extend(Path(directory) / name for name in files if name.endswith(".py"))
    with ThreadPoolExecutor(max_workers=min(32, max(1, len(paths)))) as pool:
        return dict(zip(paths, pool.map(Path.read_bytes, paths), strict=True))


@functools.cache
def _installed_sources() -> dict[Path, bytes]:
    """The installed package's sources, read once: only used while they are fixed (a run's processes,
    fix_installed_sources), so the bytes are the ones a closure would read."""
    return _read_sources(PACKAGE_ROOT)


# A closure call's own snapshot of its root (root, sources) outside fixed installed sources: read at the call, so
# sources edited between calls (a notebook, a fixture tree) are seen, and consistent within the call.
_CALL_SOURCES: contextvars.ContextVar[tuple[Path, dict[Path, bytes]] | None] = contextvars.ContextVar(
    "identity_sources", default=None
)


# Source snapshots pinned for named stages by a run's explicit record-reuse override (pin_stage_sources), by path
# under the installed package: the code closures of those stages' roots are hashed from the snapshot instead of the
# installed sources, so records that the snapshot's code published keep their identities when the stage's code has
# been edited since. Empty unless a run installs it. Which stage a root set belongs to: root_stage.
_PINNED: dict[str, dict[Path, bytes]] = {}
_PIN_GENERATION = 0  # raised whenever the pins change (pin_generation)
_PINNED_CALL: contextvars.ContextVar[dict[Path, bytes] | None] = contextvars.ContextVar(
    "identity_pinned", default=None
)


def package_sources(package_root: Path | None = None) -> dict[str, bytes]:
    """Every source file and packaged model asset of the package by its path relative to the package
    (what pin_stage_sources takes)."""
    root = PACKAGE_ROOT if package_root is None else Path(package_root)
    files = _read_sources(root)
    for path in _packaged_asset_paths(root):
        files[path] = path.read_bytes()
    return {path.relative_to(root).as_posix(): data for path, data in sorted(files.items())}


def root_stage(modules: Iterable[str]) -> str | None:
    """The stage a set of code roots belongs to: the package under ``stages`` of its first root there, otherwise the
    package under ``science`` of its first root there ("discovery", "pedigree", "inputs", ...); None for roots in
    neither. Roots may be fully qualified or relative to the package."""
    science = None
    for name in modules:
        parts = name.split(".")
        if parts[0] == PACKAGE_ROOT.name:
            parts = parts[1:]
        if len(parts) > 1 and parts[0] == "stages":
            return parts[1]
        if len(parts) > 1 and parts[0] == "science" and science is None:
            science = parts[1]
    return science


def pin_stage_sources(pins: Mapping[str, Mapping[str, bytes]]) -> None:
    """Hash the code closures of the named stages' roots from the given snapshots (package_sources of the code whose
    records are to be reused) in this process, replacing any earlier pins. An empty mapping removes them."""
    global _PIN_GENERATION
    new = {
        stage: {PACKAGE_ROOT / relative: bytes(data) for relative, data in sources.items()}
        for stage, sources in pins.items()
    }
    if new == _PINNED:
        return
    _PINNED.clear()
    _PINNED.update(new)
    _pinned_identity.cache_clear()
    _PIN_GENERATION += 1


def pin_generation() -> int:
    """A number that changes whenever this process's pins change: per-process caches of values derived from record
    identities (stages.painting.records.bound_upstream, the pedigree's derived readers) include it in their keys, so
    a later command of the same process with another record-reuse state derives them again."""
    return _PIN_GENERATION


def pinned_stages() -> tuple[str, ...]:
    """The stages whose code identities this process takes from pinned snapshots."""
    return tuple(sorted(_PINNED))


def pinned_assets(stage: str) -> dict[str, bytes] | None:
    """Return pinned packaged model asset bytes by filename for ``stage`` if archived in its snapshot."""
    pinned = _PINNED.get(stage)
    if pinned is None:
        return None
    prefix = PACKAGE_ROOT / PACKAGED_ASSET_DIRECTORY
    found = {name: pinned[prefix / name] for name in PACKAGED_ASSET_NAMES if (prefix / name) in pinned}
    return found if found else None


def _snapshot(root: Path) -> dict[Path, bytes] | None:
    pinned = _PINNED_CALL.get()
    if pinned is not None and root == PACKAGE_ROOT:
        return pinned
    if _SOURCES_FIXED and root == PACKAGE_ROOT:
        return _installed_sources()
    current = _CALL_SOURCES.get()
    return current[1] if current is not None and current[0] == root else None


@contextmanager
def _call_snapshot(root: Path) -> Iterator[None]:
    """Hold one snapshot of ``root`` for this closure call (and the calls it makes) unless one already applies."""
    if _snapshot(root) is not None:
        yield
        return
    token = _CALL_SOURCES.set((root, _read_sources(root)))
    try:
        yield
    finally:
        _CALL_SOURCES.reset(token)


def _module_path(module: str, root: Path) -> Path | None:
    parts = module.split(".")
    if parts[0] != root.name:
        return None
    stem = root.joinpath(*parts[1:])
    sources = _snapshot(root)
    if sources is not None:
        for candidate in (stem.with_suffix(".py"), stem / "__init__.py"):
            if candidate in sources:
                return candidate
        return None
    if stem.with_suffix(".py").is_file():
        return stem.with_suffix(".py")
    if (stem / "__init__.py").is_file():
        return stem / "__init__.py"
    return None


def _source_bytes(path: Path, root: Path) -> bytes:
    sources = _snapshot(root)
    return sources[path] if sources is not None else path.read_bytes()


def _resolve_relative(name: str, package: str) -> str:
    """Resolve a literal relative import without importing modules or a loader."""
    level = len(name) - len(name.lstrip("."))
    if not level:
        return name
    parts = package.split(".")
    if level > len(parts):
        raise ImportError("relative import beyond top-level package")
    return ".".join(parts[: len(parts) - level + 1] + ([name[level:]] if name[level:] else []))


def _is_type_checking(test: ast.expr) -> bool:
    """``TYPE_CHECKING`` or ``typing.TYPE_CHECKING`` (false whenever the code runs)."""
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


_CONTINUATION_WORDS = frozenset(("elif", "else", "except", "finally"))
_COMPOUND_STMTS = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.With,
    ast.AsyncWith,
    ast.For,
    ast.AsyncFor,
    ast.While,
)
_TRY_STMTS = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


def _parse_import_prefix(text: str, filename: str) -> ast.Module | None:
    """Parse the smallest valid top-level prefix guaranteed to contain every import / import_module in ``text``.

    Returns ``None`` when ASCII ``text`` contains no ``"import"`` substring at all (neither ``import``/``from``
    statements nor ``*import_module`` calls can appear). For non-ASCII text, parses the full source to avoid
    any NFKC identifier edge case. If a candidate prefix cuts inside a multiline string, parenthesised
    expression or dangling decorator, ``ast.parse`` raises ``SyntaxError`` and we fall back to full ``text``.
    """
    if not text.isascii():
        return ast.parse(text, filename=filename)
    idx = text.rfind("import")
    if idx < 0:
        return None
    eol = text.find("\n", idx)
    if eol != -1 and eol + 1 < len(text):
        pos = eol + 1
        n = len(text)
        prev_line = text[text.rfind("\n", 0, idx) + 1 : eol]
        cut = -1
        while pos < n:
            nl = text.find("\n", pos)
            if nl == -1:
                nl = n
            line = text[pos:nl]
            if (
                line
                and line[0] not in (" ", "\t", "#", ")", "]", "}", "\r")
                and not prev_line.rstrip("\r").endswith("\\")
                and not line.startswith(('"""', "'''"))
            ):
                head = line.split(None, 1)[0].rstrip(":(")
                if head not in _CONTINUATION_WORDS:
                    cut = pos
                    break
            prev_line = line
            pos = nl + 1
        if cut > 0:
            try:
                return ast.parse(text[:cut], filename=filename)
            except SyntaxError:
                pass
    return ast.parse(text, filename=filename)


@functools.cache
def _import_records(text: str, restricted: bool, filename: str) -> tuple[tuple, ...]:
    """The import statements and literal import_module calls of one source text.

    A pure function of the text (parsing dominated every closure: recomputed for every result reader). Keyed by
    content, so an edited source is parsed again. ``restricted`` skips function bodies (the root initializer's lazy
    exports). The bodies of ``if TYPE_CHECKING:`` blocks are never followed.

    Uses prefix truncation past the last ``"import"`` occurrence (falling back to full parse on SyntaxError) and
    statement-only AST traversal whenever ``"import_module"`` is absent (A32-16).
    """
    tree = _parse_import_prefix(text, filename)
    if tree is None:
        return ()
    records: list[tuple] = []
    if not text.isascii() or "import_module" in text:
        todo: list[ast.AST] = [tree]
        while todo:
            node = todo.pop()
            if restricted and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.If) and _is_type_checking(node.test):
                # Imports for type checkers only: the body never executes, so it cannot change what a stage computes.
                todo.extend(node.orelse)
                continue
            if isinstance(node, ast.Import):
                records.append(("import", tuple(alias.name for alias in node.names)))
            elif isinstance(node, ast.ImportFrom):
                records.append(("from", node.module or "", node.level, tuple(alias.name for alias in node.names)))
            elif isinstance(node, ast.Call) and (
                (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
                or (isinstance(node.func, ast.Name) and node.func.id == "import_module")
            ):
                name_node = node.args[0] if node.args else None
                package_node = node.args[1] if len(node.args) >= 2 else None
                for kw in node.keywords:
                    if kw.arg == "name":
                        name_node = kw.value
                    elif kw.arg == "package":
                        package_node = kw.value
                if isinstance(name_node, ast.Constant) and isinstance(name_node.value, str):
                    pkg_val = (
                        package_node.value
                        if isinstance(package_node, ast.Constant) and isinstance(package_node.value, str)
                        else None
                    )
                    records.append(("call", name_node.value, pkg_val))
            todo.extend(ast.iter_child_nodes(node))
        return tuple(records)

    # Statement-only walk: ast.Import and ast.ImportFrom can only appear in statement suites.
    todo_stmts: list[ast.stmt] = list(tree.body)
    while todo_stmts:
        stmt = todo_stmts.pop()
        if restricted and isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(stmt, ast.Import):
            records.append(("import", tuple(alias.name for alias in stmt.names)))
        elif isinstance(stmt, ast.ImportFrom):
            records.append(("from", stmt.module or "", stmt.level, tuple(alias.name for alias in stmt.names)))
        elif isinstance(stmt, ast.If):
            if _is_type_checking(stmt.test):
                # Imports for type checkers only: the body never executes, so it cannot change what a stage computes.
                todo_stmts.extend(stmt.orelse)
            else:
                todo_stmts.extend(stmt.body)
                todo_stmts.extend(stmt.orelse)
        elif isinstance(stmt, _COMPOUND_STMTS):
            todo_stmts.extend(stmt.body)
            orelse = getattr(stmt, "orelse", None)
            if orelse:
                todo_stmts.extend(orelse)
        elif isinstance(stmt, _TRY_STMTS):
            todo_stmts.extend(stmt.body)
            todo_stmts.extend(stmt.orelse)
            todo_stmts.extend(stmt.finalbody)
            for handler in stmt.handlers:
                todo_stmts.extend(handler.body)
        elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            for case in stmt.cases:
                todo_stmts.extend(case.body)
    return tuple(records)


def dependency_closure(modules: Iterable[str], *, package_root: Path = PACKAGE_ROOT) -> tuple[str, ...]:
    """Return the sorted local import closure, without executing package code.

    Roots may be fully qualified or relative to the package. Explicit package roots
    include their source modules. Static imports in all
    branches count, except those of ``if TYPE_CHECKING:`` blocks, which never execute.
    Literal import_module calls count; dynamically selected modules
    must be supplied as roots by the stage. Unknown roots raise ValueError.

    The root initializer is always hashed. When reached only as an ancestor, its
    lazy public-export function bodies are not executed by importing a stage and
    are not followed. Otherwise every scientific key would include interface.run
    and every unrelated stage. The release label lives in the root
    initializer's lazy _version import, outside scientific closures. An explicit root import or root request follows
    those bodies normally. All non-root modules retain full static traversal.
    """
    root = Path(package_root)
    with _call_snapshot(root):
        return _dependency_closure(tuple(modules), root)


def _dependency_closure(modules: tuple[str, ...], root: Path) -> tuple[str, ...]:
    pending = {
        name if name.startswith(root.name + ".") or name == root.name else f"{root.name}.{name}" for name in modules
    }
    for name in pending:
        if _module_path(name, root) is None:
            raise ValueError(f"no source module {name}")
    # A package root denotes its code, not just its often-empty initializer.
    for name in tuple(pending):
        path = cast(Path, _module_path(name, root))
        if path.name == "__init__.py":
            sources = _snapshot(root)
            members = (
                sorted(p for p in sources if p.suffix == ".py" and p.is_relative_to(path.parent))
                if sources is not None
                else path.parent.rglob("*.py")
            )
            for source in members:
                parts = list(source.relative_to(root).with_suffix("").parts)
                if parts[-1] == "__init__":
                    parts.pop()
                pending.add(".".join([root.name, *parts]))
    root_exports = root.name in pending
    found = set()
    paths: dict[str, Path | None] = {}

    def path_of(name: str) -> Path | None:
        # The tree does not change during one closure; each name is resolved once per call.
        if name not in paths:
            paths[name] = _module_path(name, root)
        return paths[name]

    while pending:
        module = pending.pop()
        if module in found:
            continue
        candidate = path_of(module)
        if candidate is None:
            continue
        path = candidate
        found.add(module)
        parts = module.split(".")
        pending.update(".".join(parts[:i]) for i in range(1, len(parts)))
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        # Only root export bodies are exempt: ordinary lazy science imports
        # still belong to the calling stage's transitive source identity.
        restricted = module == root.name and not root_exports
        for kind, *data in _import_records(_source_bytes(path, root).decode(), restricted, str(path)):
            aliases: tuple[str, ...] = ()
            if kind == "import":
                names = list(data[0])
            elif kind == "from":
                stem, level, aliases = data
                if level:
                    stem = _resolve_relative("." * level + stem, package)
                names = [stem] + [f"{stem}.{alias}" for alias in aliases if alias != "*"]
            else:
                name = data[0]
                call_package = data[1] if len(data) > 1 and data[1] is not None else package
                names = [_resolve_relative(name, call_package) if name.startswith(".") else name]
            root_attribute = root.name in names and not (
                kind == "from" and all(path_of(f"{root.name}.{alias}") is not None for alias in aliases)
            )
            if root_attribute and not root_exports:
                root_exports = True
                found.discard(root.name)
            pending.update(name for name in names if name not in found and path_of(name) is not None)
    return tuple(sorted(found))


# Whether this process's installed sources are fixed for its lifetime (fix_installed_sources).
_SOURCES_FIXED = False


def fix_installed_sources() -> None:
    """Declare the installed package's sources fixed for the rest of this process's life.

    The engine runtime calls this when it starts, and its forkserver and workers when they set up: from then on the
    process (and the workers it forks) run the code imported under one runtime until it exits, and editing that
    running snapshot is unsupported (runtime._check_declarations). Installed closures are then hashed once."""
    global _SOURCES_FIXED
    _SOURCES_FIXED = True


def code_dependency_identity(
    modules: Iterable[str], *, package_root: Path = PACKAGE_ROOT, pinned: bool = True
) -> CodeIdentity:
    """Hash a complete static dependency closure, retaining its module list for review.

    ``pinned``: whether a run's record-reuse pins apply (pin_stage_sources). They are for record derivations only: a
    caller that needs the identity of the code this process executes (the compiled-kernel cache key, the kernel
    closure checks) passes ``pinned=False``.

    In a process with fixed installed sources (a run's coordinator, forkserver and workers), a closure of the
    installed package is hashed once: every derivation of every stage task reads its code identity, and parsing and
    hashing a closure's sources each time dominated planning steps and readers. Elsewhere (a reader or notebook with
    no runtime), reuse the closure for the same source snapshot. Other package roots, such as fixture trees,
    are read afresh on every call."""
    root = Path(package_root)
    modules = tuple(modules)
    if pinned and root == PACKAGE_ROOT and _PINNED:
        stage = root_stage(modules)
        if stage in _PINNED:
            return _pinned_identity(cast(str, stage), frozenset(modules))
    if root == PACKAGE_ROOT and _SOURCES_FIXED:
        return _installed_identity(frozenset(modules))
    if root == PACKAGE_ROOT:
        return _editable_identity(frozenset(modules))
    return _hashed_closure(modules, root)


def _package_stat_signature(root: Path) -> dict[Path, tuple[int, int, int, int, int]]:
    """Collect (dev, ino, size, mtime_ns, ctime_ns) for every .py file under ``root`` without reading contents."""
    result: dict[Path, tuple[int, int, int, int, int]] = {}
    stack = [os.fspath(root)]
    while stack:
        current = stack.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                name = entry.name
                if entry.is_dir(follow_symlinks=False):
                    if name != "__pycache__":
                        stack.append(entry.path)
                elif name.endswith(".py"):
                    st = entry.stat(follow_symlinks=True)
                    result[Path(entry.path)] = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return result


# Keep one stat-validated editable package snapshot, shared by all of its cached root sets.
_EDITABLE_LOCK = threading.Lock()
_EDITABLE: (
    tuple[dict[Path, tuple[int, int, int, int, int]], dict[Path, bytes], dict[frozenset[str], CodeIdentity]] | None
) = None


def _editable_identity(modules: frozenset[str]) -> CodeIdentity:
    global _EDITABLE
    stat_sig = _package_stat_signature(PACKAGE_ROOT)
    with _EDITABLE_LOCK:
        snapshot = _EDITABLE
        if snapshot is not None and snapshot[0] == stat_sig:
            sources, identities = snapshot[1], snapshot[2]
            if modules in identities:
                return identities[modules]
        else:
            old_sig = snapshot[0] if snapshot is not None else {}
            old_sources = snapshot[1] if snapshot is not None else {}
            changed = [path for path, sig in stat_sig.items() if old_sig.get(path) != sig]
            if not old_sources:
                sources = _read_sources(PACKAGE_ROOT)
            else:
                sources = {path: old_sources[path] for path in stat_sig if path in old_sources and old_sig.get(path) == stat_sig[path]}
                for path in changed:
                    sources[path] = path.read_bytes()
            identities = {}
            _EDITABLE = (stat_sig, sources, identities)
    token = _CALL_SOURCES.set((PACKAGE_ROOT, sources))
    try:
        computed = _hashed_snapshot(tuple(modules), PACKAGE_ROOT)
    finally:
        _CALL_SOURCES.reset(token)
    with _EDITABLE_LOCK:
        identities[modules] = computed
    return computed


@functools.cache
def _pinned_identity(stage: str, modules: frozenset[str]) -> CodeIdentity:
    token = _PINNED_CALL.set(_PINNED[stage])
    try:
        return _hashed_snapshot(tuple(modules), PACKAGE_ROOT)
    finally:
        _PINNED_CALL.reset(token)


@functools.cache
def _installed_identity(modules: frozenset[str]) -> CodeIdentity:
    return _hashed_closure(modules, PACKAGE_ROOT)


def _hashed_closure(modules: Iterable[str], root: Path) -> CodeIdentity:
    with _call_snapshot(root):
        return _hashed_snapshot(tuple(modules), root)


def _hashed_snapshot(modules: tuple[str, ...], root: Path) -> CodeIdentity:
    closure = dependency_closure(modules, package_root=root)
    digest = hashlib.sha256()
    for module in closure:
        path = cast(Path, _module_path(module, root))
        digest.update(str(path.relative_to(root)).encode("utf-8", "surrogateescape") + b"\0")
        digest.update(_source_bytes(path, root))
    return CodeIdentity(digest.hexdigest(), closure)


def code_identity(*modules: str, package_root: Path = PACKAGE_ROOT) -> str:
    """Return the dependency-closure digest for explicit stage/input/codec roots."""
    return code_dependency_identity(modules, package_root=package_root).digest


def source_digest() -> str:
    """Hash the whole package (Python sources and packaged model assets) for run provenance."""
    digest = hashlib.sha256()
    add_sources(digest, PACKAGE_ROOT, PACKAGE_ROOT)
    add_packaged_assets(digest, PACKAGE_ROOT)
    return digest.hexdigest()
