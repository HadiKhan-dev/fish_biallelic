"""Traceability meta-tests:
1. Every documented method unit `(page, unit_id)` in `docs/methods/index.md` is checked by at least one test in that
   page's folder, and every claimed unit id is documented on that page.
2. Every CLI subcommand in `interface/cli.py` is claimed by a test (`pytest.mark.cli_command`).
3. Every top-level TOML section in `interface/settings/schema.py` is claimed by a test (`pytest.mark.settings_section`).

4. Every D-numbered section in the output dictionary is claimed by a test (`pytest.mark.output_product`).

All claims are read statically from AST (no heavy imports), so this module costs well under a second.
"""

import ast
import dataclasses
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"

# Map method-test subfolder -> docs/methods/<page>.md stem.
FOLDER_TO_PAGE = {
    "assembly_u": "assembly",
    "assembly_aj": "assembly",
    "pedigree_pd": "pedigree",
    "pedigree_ps": "pedigree",
}


def documented_units() -> dict[str, set[str]]:
    """Return `{page: {unit_id, ...}}` from `docs/methods/index.md`."""
    text = (ROOT / "docs/methods/index.md").read_text()
    by_page: dict[str, set[str]] = {}
    for page, uid in re.findall(r"\]\(([a-z_]+)\.md#([a-z0-9_-]+)\)", text):
        by_page.setdefault(page, set()).add(uid)
    return by_page


def _walk_marker_args(marker_name: str):
    """Yield `(rel_path, value)` for every string argument to `pytest.mark.<marker_name>(...)`."""
    for path in sorted(TESTS.rglob("test_*.py")):
        rel = path.relative_to(TESTS).as_posix()
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == marker_name:
                for argument in node.args:
                    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                        yield rel, argument.value


def claimed_units_by_page() -> dict[tuple[str, str], list[str]]:
    """Return `{(page, unit_id): [rel_path, ...]}` derived from each method test's folder."""
    claims: dict[tuple[str, str], list[str]] = {}
    for rel, unit in _walk_marker_args("method_unit"):
        parts = rel.split("/")
        if len(parts) >= 3 and parts[0] == "methods":
            page = FOLDER_TO_PAGE.get(parts[1], parts[1])
        else:
            page = "*"
        claims.setdefault((page, unit), []).append(rel)
    return claims


def test_index_lists_units():
    # The index has 383 (page, unit) pairs; a parse that finds few means the link format changed.
    total = sum(len(uids) for uids in documented_units().values())
    assert total > 350


def test_every_numbered_method_anchor_is_indexed():
    docs_by_page = documented_units()
    anchor_re = re.compile(r'<a\s+(?:id|name)="([^"]+)"')
    uid_re = re.compile(r"[a-z]+-?[0-9]+[a-z]?")
    missing = []
    for path in sorted((ROOT / "docs/methods").glob("*.md")):
        if path.name == "index.md":
            continue
        page = path.stem
        indexed = docs_by_page.get(page, set())
        in_fence = False
        for line in path.read_text().splitlines():
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for anchor in anchor_re.findall(line):
                if uid_re.fullmatch(anchor) and anchor not in indexed:
                    missing.append(f"{page}:{anchor}")
    assert not missing, (
        f"{len(missing)} numbered method anchors missing from docs/methods/index.md: {', '.join(missing)}"
    )


def test_every_documented_unit_has_a_test():
    docs = {(page, uid) for page, uids in documented_units().items() for uid in uids}
    claims = claimed_units_by_page()
    wildcard_units = {uid for page, uid in claims if page == "*"}
    missing = sorted(
        f"{page}:{uid}"
        for page, uid in docs
        if (page, uid) not in claims and uid not in wildcard_units
    )
    assert not missing, f"{len(missing)} documented units have no test: {', '.join(missing[:30])}"


def test_every_claimed_unit_is_documented():
    docs_by_page = documented_units()
    all_uids = {uid for uids in docs_by_page.values() for uid in uids}
    unknown = {}
    for (page, uid), paths in claimed_units_by_page().items():
        valid = uid in all_uids if page == "*" else uid in docs_by_page.get(page, set())
        if not valid:
            unknown[f"{page}:{uid}"] = paths
    assert not unknown, f"tests claim undocumented units: {unknown}"


def test_every_cli_command_has_a_test():
    from haplotype_reconstruction.interface.cli import build_parser

    parser = build_parser()
    sub = next(a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict))
    commands = set(sub.choices.keys())
    claimed = {name for _, name in _walk_marker_args("cli_command")}
    missing = sorted(commands - claimed)
    assert not missing, f"CLI commands without cli_command test claim: {', '.join(missing)}"


def test_every_settings_section_has_a_test():
    from haplotype_reconstruction.interface.settings.schema import Settings

    sections = {f.name for f in dataclasses.fields(Settings)}
    claimed = {name for _, name in _walk_marker_args("settings_section")}
    missing = sorted(sections - claimed)
    assert not missing, f"Settings sections without settings_section test claim: {', '.join(missing)}"


def test_output_dictionary_claims_are_complete_and_current():
    outputs = (ROOT / "docs/user/outputs.md").read_text()
    sections = {section.lower() for section in re.findall(r"^## (D[0-9]+):", outputs, re.MULTILINE)}
    claimed = {section for _, section in _walk_marker_args("output_product")}
    assert sections
    assert sections == claimed, f"missing {sorted(sections - claimed)}, unknown {sorted(claimed - sections)}"
