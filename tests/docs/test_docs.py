"""The documentation matches the code: tools/check_docs.py split into parallel checks so xdist spreads the work.

Covers every check of `tools/check_docs.py`:
1. All Markdown pages (links, anchors, TOML blocks against settings schema, CLI commands, cited parameter constants,
   no site-specific paths, no historical phrasing outside CHANGELOG.md).
2. Generated references equal what `docs/generate_docs.py` produces now.
3. Environment variable reads, package docstring doc-links, published outputs dictionary, and Snakefile workflow commands.
Warnings fail every check, matching `tools/check_docs.py`'s exit semantics.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _doc_env(tmp_path: Path) -> dict[str, str]:
    env = {"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path), "HOME": str(tmp_path)}
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
    ):
        env[name] = "1"
    for name in ("NUMBA_CACHE_DIR", "NUMBA_DISABLE_INTEL_SVML", "NUMBA_THREADING_LAYER", "OMP_WAIT_POLICY"):
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def _run_checker(tmp_path: Path, body: str) -> None:
    script = (
        "import sys\n"
        "sys.path.insert(0, 'tools')\n"
        "import check_docs as cd\n"
        "checker = cd.Checker(draft=False)\n"
        f"{body}\n"
        "problems = [f'warning: {w}' for w in checker.warnings] + [f'error: {e}' for e in checker.errors]\n"
        "print('\\n'.join(problems))\n"
        "sys.exit(1 if problems else 0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-P", "-c", script],
        cwd=ROOT, capture_output=True, text=True, timeout=300, env=_doc_env(tmp_path),
    )
    assert result.returncode == 0, (result.stdout[-6000:] + result.stderr[-6000:])


def test_docs_pages_pass(tmp_path):
    _run_checker(
        tmp_path,
        "for p in cd.default_pages():\n"
        "    checker.check_page(cd.Page(p, str(p.relative_to(cd.SOURCE)), p.read_text().splitlines()))",
    )


def test_docs_generated_references_are_current(tmp_path):
    _run_checker(tmp_path, "checker.check_generated()")


def test_docs_environment_outputs_links_and_workflow_pass(tmp_path):
    _run_checker(
        tmp_path,
        "checker.check_environment(); checker.check_docstring_links(); "
        "checker.check_outputs(); checker.check_workflow_commands()",
    )
