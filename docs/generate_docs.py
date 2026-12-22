#!/usr/bin/env python3
"""Regenerate all committed code-derived documentation references atomically."""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
for directory in (ROOT, DOCS):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import generate_conventions  # noqa: E402
import generate_environment  # noqa: E402
import generate_outputs  # noqa: E402
import generate_records  # noqa: E402
import generate_references  # noqa: E402

from haplotype_reconstruction.core.files import atomic_path  # noqa: E402


_KERNEL_TABLE_MEM_CACHE: dict[str, str] = {}
_KERNEL_TABLE_CACHE_LIMIT = 16


def _kernel_table_cache_dir() -> Path | None:
    """Return a private 0o700 per-user directory for kernel-table cache entries, or None if unavailable."""
    uid = os.getuid() if hasattr(os, "getuid") else 0
    cache_dir = Path(tempfile.gettempdir()) / f"hr-kernel-table-{uid}"
    try:
        cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = os.lstat(cache_dir)
        if not stat.S_ISDIR(st.st_mode):
            return None
        if hasattr(os, "getuid") and st.st_uid != uid:
            return None
        if stat.S_IMODE(st.st_mode) != 0o700:
            os.chmod(cache_dir, 0o700)
        return cache_dir
    except OSError:
        return None


def _prune_kernel_table_cache(cache_dir: Path, keep_name: str, limit: int = _KERNEL_TABLE_CACHE_LIMIT) -> None:
    """Keep ``keep_name`` plus the newest cached markdown tables up to ``limit`` files."""
    try:
        entries: list[tuple[int, str, str]] = []
        with os.scandir(cache_dir) as it:
            for entry in it:
                if not entry.name.endswith(".md"):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    entries.append((st.st_mtime_ns, entry.name, entry.path))
        if len(entries) <= limit:
            return
        entries.sort(key=lambda item: (item[1] == keep_name, item[0]), reverse=True)
        for _mtime, _name, path in entries[limit:]:
            try:
                os.unlink(path)
            except OSError:
                pass
    except OSError:
        pass


def _kernel_sources_fingerprint() -> str:
    """Fast stat-based fingerprint of all package Python sources and the kernel table generator (F253)."""
    digest = hashlib.sha256()
    digest.update(str(ROOT).encode("utf-8"))
    digest.update(sys.executable.encode("utf-8"))
    gen_script = ROOT / "tools" / "generate_kernel_table.py"
    try:
        st = gen_script.stat()
        digest.update(f"\0tool:{st.st_size}:{st.st_mtime_ns}".encode("ascii"))
    except OSError:
        return ""
    pkg_dir = ROOT / "haplotype_reconstruction"
    entries: list[tuple[str, int, int]] = []
    for dirpath, dirnames, filenames in os.walk(pkg_dir):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        rel_dir = os.path.relpath(dirpath, pkg_dir)
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            full = os.path.join(dirpath, fname)
            try:
                st = os.stat(full)
            except OSError:
                continue
            entries.append((os.path.join(rel_dir, fname), st.st_size, st.st_mtime_ns))
    for rel, size, mtime in entries:
        digest.update(f"\0{rel}:{size}:{mtime}".encode("utf-8", errors="surrogateescape"))
    return digest.hexdigest()


def kernel_table() -> str:
    """The declared-kernel reference across every auto-discovered @kernel module, rendered in a fresh interpreter.

    A fresh process discovers and imports only the package's declared @kernel modules, so the table
    never omits newly added kernels or lists unrelated imports from other generators. Results are
    cached by a stat fingerprint of all package Python files and the generator tool so unchanged
    trees avoid repeating the full AST scan and 130-module import (F253).
    """
    fp = _kernel_sources_fingerprint()
    cache_dir: Path | None = None
    cache_name = f"{fp[:24]}.md" if fp else ""
    if fp:
        cached = _KERNEL_TABLE_MEM_CACHE.get(fp)
        if cached is not None:
            return cached
        cache_dir = _kernel_table_cache_dir()
        if cache_dir is not None:
            cache_path = cache_dir / cache_name
            try:
                if cache_path.is_file():
                    text = cache_path.read_text(encoding="utf-8")
                    _KERNEL_TABLE_MEM_CACHE[fp] = text
                    return text
            except OSError:
                pass
    command = [sys.executable, str(ROOT / "tools/generate_kernel_table.py"), "--discover", "--stdout"]
    environment = dict(os.environ, PYTHONPATH=str(ROOT))
    rendered = subprocess.run(command, cwd=ROOT, env=environment, check=True, capture_output=True, text=True).stdout
    if fp:
        _KERNEL_TABLE_MEM_CACHE[fp] = rendered
        if cache_dir is not None:
            cache_path = cache_dir / cache_name
            try:
                with atomic_path(cache_path) as temporary:
                    temporary.write_text(rendered, encoding="utf-8")
                _prune_kernel_table_cache(cache_dir, cache_name)
            except OSError:
                pass
    return rendered


def generated() -> dict[str, str]:
    pages = {f"docs/reference/{name}": value for name, value in generate_references.generated().items()}
    for module in (generate_conventions, generate_environment, generate_outputs, generate_records):
        pages[module.TARGET.relative_to(ROOT).as_posix()] = module.render()
    pages["docs/developer/kernels.md"] = kernel_table()
    return pages


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on stale references without changing them.")
    args = parser.parse_args(argv)
    stale = []
    for name, content in generated().items():
        path = ROOT / name
        if args.check:
            if not path.exists() or path.read_text() != content:
                stale.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with atomic_path(path) as temporary:
                temporary.write_text(content)
    if stale:
        sys.stdout.write("Stale references: " + ", ".join(stale) + "\n")
    return int(bool(stale))


if __name__ == "__main__":
    raise SystemExit(main())
