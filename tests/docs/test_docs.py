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


def _run_script(tmp_path: Path, script: str) -> None:
    result = subprocess.run(
        [sys.executable, "-P", "-c", script],
        cwd=ROOT, capture_output=True, text=True, timeout=300, env=_doc_env(tmp_path),
    )
    assert result.returncode == 0, (result.stdout[-6000:] + result.stderr[-6000:])


def test_output_column_descriptions_keep_continuation_lines(tmp_path):
    """A column description that spans several docstring lines reaches the output-columns page whole."""
    _run_script(
        tmp_path,
        "import sys\n"
        "sys.path.insert(0, 'docs')\n"
        "import generate_outputs as go\n"
        "doc = '''Columns of a table.\n"
        "\n"
        "    First: one line (cM).\n"
        "    Second: a description that starts here\n"
        "        and continues on a deeper line (cM/Mb).\n"
        "    Third: after a continuation.\n"
        "\n"
        "    Not a column description\n"
        "    '''\n"
        "expected = {\n"
        "    'First': 'one line (cM).',\n"
        "    'Second': 'a description that starts here and continues on a deeper line (cM/Mb).',\n"
        "    'Third': 'after a continuation.',\n"
        "}\n"
        "found = go.field_meanings(doc)\n"
        "assert found == expected, found\n",
    )


def test_conventions_page_lists_every_keyed_simulation_stream(tmp_path):
    """The conventions page names the simulation streams whose name is hashed into their key, and only those."""
    _run_script(
        tmp_path,
        "import sys\n"
        "sys.path.insert(0, 'docs')\n"
        "import generate_conventions as gc\n"
        "from haplotype_reconstruction.core.random import STREAMS\n"
        "from haplotype_reconstruction.simulation import parameters, structure\n"
        "expected = [\n"
        "    'simulation.artefact.sample', 'simulation.artefact.sites', 'simulation.profile',\n"
        "    'simulation.sample_depth', 'simulation.site_balance', 'simulation.sites', 'simulation.source',\n"
        "    'simulation.stock', 'simulation.stock.gamete', 'simulation.sv', 'simulation.sv.collapsed',\n"
        "    'simulation.sv.gamete', 'simulation.sv.reads',\n"
        "]\n"
        "found = gc.keyed_streams()\n"
        "assert found == expected, found\n"
        "assert not set(found) & set(STREAMS)\n"
        "assert set(structure.STREAMS) <= set(found)\n"
        "assert {parameters.ARTEFACT_SITE_STREAM, parameters.ARTEFACT_SAMPLE_STREAM} <= set(found)\n"
        "page = gc.render()\n"
        "missing = [name for name in (*STREAMS, *found) if f'| `{name}` |' not in page]\n"
        "assert not missing, missing\n",
    )


def test_parameter_comments_and_provenance_belong_to_their_own_constants():
    import runpy

    generator = runpy.run_path(str(ROOT / "docs" / "generate_references.py"))
    rows = {(r["module"], r["owner"], r["name"]): r["provenance"] for r in generator["parameter_catalog"]()}
    simulation = {k: v for (m, owner, k), v in rows.items() if m == "simulation.parameters" and not owner}
    assert "trios miss 0.04-0.11%" in simulation["ARTEFACT_HOM_ALT_MISS_FACTOR"]
    assert "trios miss" not in simulation["BALANCE_WITH_READS"]
    assert simulation["BALANCE_WITH_READS"].startswith("Reads carry their own allele balance")
    assert "MAPQ" in simulation["REFERENCE_BIAS"]
    assert "MAPQ" not in simulation["REFERENCE_BIAS_WINDOW_BP"]
    assert "half-width" in simulation["REFERENCE_BIAS_WINDOW_BP"]
    assert "2^-300" in rows["science.selection.parameters", "", "CHAIN_LOW"]
    assert "128" in rows["science.assembly.refinement.parameters", "", "SEEDED_SEARCH_MAX_SEEDS"]
    assert not any(key[-1] == "PARAMETER_PROVENANCE" for key in rows)
