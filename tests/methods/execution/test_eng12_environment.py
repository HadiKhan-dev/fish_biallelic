"""eng-12 (accretion): environment switches are kept at the runtime boundary.

Spec (docs/methods/execution.md#eng-12, accretion register): environment access stays at the application/runtime
boundary and every variable actually read is documented (docs/reference/environment.md); tie reversal and census
are explicit settings, never hidden state; the fixed numerical policy is established before numerical runtimes
start; unsupported historical names confer no behaviour; ambient NUMBA_* code-generation inputs key the kernel
cache (thread count, threading layer and cache path excepted) but are not part of the numerical policy.
"""

import ast
import re

import pytest

from tests.methods.execution._builders import ROOT, fresh_python, result_of

pytestmark = pytest.mark.method_unit("eng-12")

PACKAGE = ROOT / "haplotype_reconstruction"


def _environment_uses():
    """(relative path, line, literal name or None, kind) for every os.environ / getenv use in the package."""
    uses = []
    for path in sorted(PACKAGE.rglob("*.py")):
        source = path.read_text()
        if not any(name in source for name in ("environ", "getenv", "putenv")):
            continue
        tree = ast.parse(source)
        relative = path.relative_to(PACKAGE).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "environ":
                uses.append((relative, node.lineno, None, "environ"))
            elif isinstance(node, ast.Call) and ast.unparse(node.func) in ("os.getenv", "getenv", "os.putenv"):
                argument = node.args[0] if node.args else None
                name = argument.value if isinstance(argument, ast.Constant) else None
                uses.append((relative, node.lineno, name, "getenv"))
            if isinstance(node, ast.Subscript) and ast.unparse(node.value) == "os.environ":
                name = node.slice.value if isinstance(node.slice, ast.Constant) else None
                kind = "read" if isinstance(node.ctx, ast.Load) else "write"
                uses.append((relative, node.lineno, name, kind))
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "os.environ.get" and node.args:
                argument = node.args[0]
                uses.append((relative, node.lineno, argument.value if isinstance(argument, ast.Constant) else None, "read"))
    return uses


def _documented_reads():
    text = (ROOT / "docs" / "reference" / "environment.md").read_text()
    section = text.split("## Environment reads", 1)[1].split("\n## ", 1)[0]
    return set(re.findall(r"^\| `([A-Z0-9_*]+)` \|", section, flags=re.MULTILINE))


def test_only_the_runtime_touches_the_environment():
    outside = sorted({(path, line) for path, line, _, _ in _environment_uses() if not path.startswith("engine/")})
    assert outside == []


def test_every_literal_read_is_documented():
    documented = _documented_reads()
    assert {"NUMBA_CACHE_DIR", "NUMBA_NUM_THREADS", "SLURM_JOB_ID"} <= documented
    undocumented = sorted(
        {
            (path, name)
            for path, _, name, kind in _environment_uses()
            if kind in ("read", "getenv") and name is not None and name not in documented
            and not (name.startswith("NUMBA_") and "NUMBA_*" in documented)
        }
    )
    assert undocumented == []


def test_indirect_reads_are_the_documented_numba_family_only():
    # A non-literal read (a loop over os.environ) is the kernel cache key's NUMBA_* family, in engine/kernels.py.
    indirect = {path for path, _, name, kind in _environment_uses() if kind == "read" and name is None}
    assert indirect <= {"engine/kernels.py"}


def test_tie_conventions_are_explicit_command_line_settings():
    from haplotype_reconstruction.interface.cli import build_parser

    args = build_parser().parse_args(["run", "c.toml", "--tie-reverse", "--tie-keep", "a", "b"])
    assert args.tie_reverse is True and tuple(args.tie_keep) == ("a", "b")
    defaults = build_parser().parse_args(["run", "c.toml"])
    assert defaults.tie_reverse is False and tuple(defaults.tie_keep) == () and defaults.tie_census is None


def test_cache_key_follows_numba_code_generation_inputs_only(tmp_path, monkeypatch):
    from haplotype_reconstruction.engine.kernels import cache_key

    root = tmp_path / "pkgk"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text("VALUE = 1\n")
    for name in [n for n in __import__("os").environ if n.startswith("NUMBA_")]:
        monkeypatch.delenv(name)
    base = cache_key(["pkgk.m"], package_root=root)
    for name, value in (("NUMBA_NUM_THREADS", "7"), ("NUMBA_THREADING_LAYER", "tbb"), ("NUMBA_CACHE_DIR", "/x")):
        monkeypatch.setenv(name, value)
        assert cache_key(["pkgk.m"], package_root=root) == base, name
    monkeypatch.setenv("NUMBA_OPT", "1")
    assert cache_key(["pkgk.m"], package_root=root) != base
    monkeypatch.delenv("NUMBA_OPT")
    (root / "m.py").write_text("VALUE = 2\n")
    assert cache_key(["pkgk.m"], package_root=root) != base  # the code closure keys it too


def test_numerical_policy_is_refused_after_an_incompatible_numba_start(tmp_path):
    # SVML enabled before the boundary: the runtime refuses rather than silently changing numerics.
    code = """
        import json
        import numba
        from haplotype_reconstruction.core.errors import SettingsError
        from haplotype_reconstruction.engine.runtime import configure_worker
        try:
            configure_worker(1)
            outcome = "accepted"
        except SettingsError as error:
            outcome = str(error)
        print("RESULT " + json.dumps(outcome))
    """
    from tests.methods.execution._builders import policy_environment

    env = policy_environment(tmp_path, NUMBA_DISABLE_INTEL_SVML="0")
    assert "SVML" in result_of(fresh_python(code, tmp_path, env=env, timeout=60))


def test_policy_boundary_fixes_thread_limits_before_numerical_imports(tmp_path):
    code = """
        import json, os, sys
        from haplotype_reconstruction.engine.runtime import configure_worker
        assert "numba" not in sys.modules
        configure_worker(3)
        names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "NUMBA_DISABLE_INTEL_SVML", "NUMBA_THREADING_LAYER", "NUMBA_NUM_THREADS")
        values = {name: os.environ.get(name) for name in names}
        import numba
        values["pool"] = numba.config.NUMBA_NUM_THREADS
        values["svml_disabled"] = bool(numba.config.DISABLE_INTEL_SVML)
        print("RESULT " + json.dumps(values))
    """
    from tests.methods.execution._builders import policy_environment

    env = policy_environment(tmp_path)
    for name in ("NUMBA_NUM_THREADS", "NUMBA_DISABLE_INTEL_SVML", "OMP_NUM_THREADS"):
        env.pop(name)
    values = result_of(fresh_python(code, tmp_path, env=env, timeout=60))
    assert all(values[name] == "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                                                "NUMBA_DISABLE_INTEL_SVML"))
    assert values["NUMBA_THREADING_LAYER"] == "omp" and values["NUMBA_NUM_THREADS"] == "3"
    assert values["pool"] == 3 and values["svml_disabled"] is True
