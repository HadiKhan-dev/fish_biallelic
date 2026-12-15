"""Packaging, dependency, portability and lazy-import checks for the installable package."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "haplotype_reconstruction"

# Known stdlib + package-name-to-import-name normalisations.
_DIST_TO_IMPORT = {
    "scikit-learn": "sklearn",
}
_SITE_RE = re.compile(r"/(?:rds|home)/|\bhpc-work\b|\bcsd3\b", re.IGNORECASE)


def _declared_dependencies() -> set[str]:
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    deps = set()
    for spec in meta["project"]["dependencies"]:
        dist = re.split(r"[<>=!~;\s\[]", spec.strip(), maxsplit=1)[0].lower()
        deps.add(_DIST_TO_IMPORT.get(dist, dist.replace("-", "_")))
    return deps


def _imported_third_party_modules() -> set[str]:
    stdlib = set(sys.stdlib_module_names) | {"__future__", "haplotype_reconstruction"}
    found: set[str] = set()
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top not in stdlib:
                        found.add(top)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                if top not in stdlib:
                    found.add(top)
    return found


def test_pyproject_and_manifest_exclude_tests_and_match_version():
    import haplotype_reconstruction

    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert meta["project"]["version"] == haplotype_reconstruction.__version__
    assert meta["project"]["scripts"]["haplotypes"] == "haplotype_reconstruction.interface.cli:main"
    assert (PACKAGE / "__main__.py").is_file()
    find_cfg = meta["tool"]["setuptools"]["packages"]["find"]
    assert find_cfg["include"] == ["haplotype_reconstruction*"]
    manifest = (ROOT / "MANIFEST.in").read_text().splitlines()
    assert any(line.strip() == "prune tests" for line in manifest), "MANIFEST.in must prune tests"


def test_runtime_imports_match_declared_dependencies():
    declared = _declared_dependencies()
    imported = _imported_third_party_modules()
    # llvmlite is Numba's native backend (explicitly pinned in pyproject.toml).
    extra_imports = sorted(imported - declared)
    unused_declared = sorted(declared - imported - {"llvmlite"})
    assert not extra_imports, f"undeclared runtime imports: {extra_imports}"
    assert not unused_declared, f"declared dependencies never imported: {unused_declared}"
    # v4.45.0 retired hdbscan: discovery builds its MST in-package (science/discovery, Prim).
    assert "hdbscan" not in imported


def test_package_files_contain_no_site_specific_paths():
    hits = []
    for path in sorted(PACKAGE.rglob("*")):
        if path.suffix not in {".py", ".toml"} or not path.is_file():
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _SITE_RE.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()[:80]}")
    assert not hits, "site-specific paths in package:\n" + "\n".join(hits[:10])


def _clean_env(tmp_path: Path) -> dict[str, str]:
    env = {
        "PYTHONPATH": str(ROOT),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return env


def test_top_level_import_is_lazy_and_has_no_side_effects(tmp_path):
    script = (
        "import os, sys; "
        "before = dict(os.environ); "
        "import haplotype_reconstruction as hr; "
        "loaded = sorted({'numpy', 'numba', 'scipy', 'pandas'} & set(sys.modules)); "
        "assert not loaded, f'eagerly imported: {loaded}'; "
        "assert dict(os.environ) == before, 'import mutated os.environ'; "
        "assert isinstance(hr.__version__, str) and hr.__version__"
    )
    res = subprocess.run(
        [sys.executable, "-P", "-c", script],
        cwd=tmp_path, env=_clean_env(tmp_path), capture_output=True, text=True, timeout=60,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert list(tmp_path.iterdir()) == []


def test_cli_version_is_lazy(tmp_path):
    import haplotype_reconstruction

    script = (
        "import sys; "
        "from haplotype_reconstruction.interface import cli; "
        "loaded = sorted({'numpy', 'numba', 'scipy', 'pandas'} & set(sys.modules)); "
        "assert not loaded, f'cli import loaded science stack: {loaded}'; "
        "cli.main(['--version'])"
    )
    res = subprocess.run(
        [sys.executable, "-P", "-c", script],
        cwd=tmp_path, env=_clean_env(tmp_path), capture_output=True, text=True, timeout=60,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert res.stdout.strip() == f"haplotypes {haplotype_reconstruction.__version__}"


def test_cli_refuses_unsupported_platform_before_loading_science(tmp_path):
    script = (
        "import platform, sys; "
        "platform.system = lambda: 'Darwin'; "
        "from haplotype_reconstruction.interface import cli; "
        "rc = cli.main(['run', 'missing.toml']); "
        "loaded = sorted({'numpy', 'numba', 'scipy'} & set(sys.modules)); "
        "assert not loaded, f'loaded science stack before platform check: {loaded}'; "
        "sys.exit(rc)"
    )
    res = subprocess.run(
        [sys.executable, "-P", "-c", script],
        cwd=tmp_path, env=_clean_env(tmp_path), capture_output=True, text=True, timeout=60,
    )
    assert res.returncode != 0
    assert "Linux x86_64" in res.stderr
