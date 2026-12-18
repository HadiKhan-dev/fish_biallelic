#!/usr/bin/env python3
"""Generate report column dictionaries from the writers' named schema constants."""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from haplotype_reconstruction.core.columns import column_name  # noqa: E402
from haplotype_reconstruction.core.files import atomic_path  # noqa: E402

REPORTS = ROOT / "haplotype_reconstruction/outputs/reports"
TARGET = ROOT / "docs/reference/output-columns.md"

FILES = {
    "relatedness.FAMILY_COLUMNS": "relatedness/families.csv",
    "relatedness.HALF_SIB_COLUMNS": "relatedness/half_sib_links.csv",
    "evidence.SAMPLE_COLUMNS": "quality/samples.csv",
    "evidence.SEGMENT_COLUMNS": "quality/segments.csv",
    "quality.FLAGGED_COLUMNS": "quality/flagged_libraries.csv",
    "quality.CONTAMINATION_COLUMNS": "quality/contamination.csv",
    "painting.FOUNDER_SUPPORT_COLUMNS": "painting/founder_support.csv",
    "painting.FOUNDER_SUPPORT_WINDOW_COLUMNS": "painting/founder_support_windows.csv",
    "painting.ASSEMBLY_SEARCH_PREFIX_COLUMNS": "painting/assembly_search.csv (prefix)",
    "painting.SEARCH_ITEM_COLUMNS": "painting/assembly_search_items.csv",
    "painting.SHADOW_ALTERNATIVE_COLUMNS": "painting/assembly_search_shadow_alternatives.csv",
    "painting.FOUNDER_COUNT_COLUMNS": "painting/founder_counts.csv",
    "painting.SAMPLE_SWITCH_COLUMNS": "painting/sample_switches.csv",
    "painting.SEGMENT_COLUMNS": "painting/sample_segments.csv",
    "painting.CONTINUITY_COLUMNS": "painting/label_continuity.csv",
    "painting.MODEL_COLUMNS": "painting/painting_model.csv",
    "painting.CALIBRATION_DIVISOR_COLUMNS": "painting/calibration_divisor.csv",
    "pair_sharing.PAIR_SHARING_COLUMNS": "painting/pair_sharing.csv",
    "pair_sharing.CHROMOSOME_COLUMNS": "painting/pair_sharing_chromosomes.csv",
    "tables.TRUTH_PEDIGREE_COLUMNS": "simulation/truth_pedigree.csv",
    "tables.REFIT_EXCLUDED_COLUMNS": "founder_refit/excluded_samples.csv",
    "tables.REFIT_SUMMARY_COLUMNS": "founder_refit/summary.csv",
    "tables.SITE_MISS_COLUMNS": "founder_refit/site_miss.csv",
    "tables.SITE_MISS_FIT_COLUMNS": "founder_refit/site_miss_fit.csv",
    "tables.PHASE_SUMMARY_COLUMNS": "family_phase/summary.csv",
    "recombination.SPAN_COLUMNS": "recombination/coverage.csv",
    "recombination.CROSSOVER_COLUMNS": "recombination/crossovers.csv",
    "recombination.JUNCTION_MEMBER_COLUMNS": "recombination/junction_members.csv",
    "recombination.JUNCTION_COLUMNS": "recombination/junctions.csv",
    "recombination.MAP_COLUMNS": "recombination/map.csv",
    "recombination.MEIOSIS_COLUMNS": "recombination/meioses.csv",
    "recombination.SUMMARY_COLUMNS": "recombination/summary.csv",
    "ties.DECISION_COLUMNS": "ties/decisions.csv",
}


_ENTRY = re.compile(r"^(\s+)(\w+):\s*(.*)$")


def field_meanings(doc: str) -> dict[str, str]:
    """Column descriptions of a schema docstring.

    An entry is an indented ``Name: text`` line. Lines that follow it with a deeper indentation continue its text and
    are joined to it with single spaces, so a description may span several lines. A blank line, or a line that is
    neither an entry nor a continuation, ends the entry.
    """
    meanings: dict[str, str] = {}
    name, indent = None, 0
    for line in doc.splitlines():
        if not line.strip():
            name = None
            continue
        depth = len(line) - len(line.lstrip())
        if name is not None and depth > indent:
            meanings[name] = f"{meanings[name]} {line.strip()}".strip()
            continue
        match = _ENTRY.match(line)
        if match:
            name, indent = match.group(2), depth
            meanings[name] = match.group(3).strip()
        else:
            name = None
    return meanings


def columns():
    for path in sorted(REPORTS.glob("*.py")):
        body = ast.parse(path.read_text()).body
        for index, node in enumerate(body):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if not isinstance(target, ast.Name) or "COLUMNS" not in target.id:
                continue
            try:
                names = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            if not isinstance(names, tuple) or not all(isinstance(name, str) for name in names):
                continue
            if target.id == "BACKSTOP_COLUMNS":
                continue
            doc = ""
            if (
                index + 1 < len(body)
                and isinstance(body[index + 1], ast.Expr)
                and isinstance(body[index + 1].value, ast.Constant)
            ):
                doc = str(body[index + 1].value.value)
            meanings = field_meanings(doc)
            normalized_names = [column_name(name) for name in names]
            normalized_meanings = {column_name(name): meaning for name, meaning in meanings.items()}
            if path.stem in ("painting", "evidence", "recombination") and "contig" not in normalized_names:
                normalized_names = ["contig", *normalized_names]
                normalized_meanings["contig"] = "contig identifier (text)."
            yield (path, target.id, normalized_names, normalized_meanings)


def render() -> str:
    out = [
        "# Published report columns",
        "",
        (
            "Generated by `python docs/generate_outputs.py` from named column constants and their field "
            "descriptions. The [output dictionary](../user/outputs.md) defines row order, missing "
            "values, optional files and empty tables. Lists here give the nonempty base schema in "
            "order; the pedigree variations below are part of the file contract."
        ),
        "",
    ]
    out += [
        "Budgeted pedigree tables append `regime`. The assessment table identifies the selected statement "
        "and its estimated error. The edge table includes supported parents with unresolved total count.",
        "",
    ]
    for path, constant, names, meanings in columns():
        key = path.stem + "." + constant
        if path.stem == "pedigree":
            stem = "cell_items" if constant == "CELL_ITEM_COLUMNS" else constant.removesuffix("_COLUMNS").lower()
            title = f"pedigree/{stem}.csv"
            if constant == "PARENT_SLOT_COLUMNS":
                title = constant.lower().replace("_", " ")
        else:
            title = FILES.get(key, key)
        out += [
            f"## {title}",
            "",
            f"Source: [`{constant}`](../../{path.relative_to(ROOT).as_posix()}).",
            "",
            "| Position | Column | Meaning and unit |",
            "|---|---|---|",
        ]
        for position, name in enumerate(names, 1):
            meaning = meanings.get(name)
            if meaning is None:
                raise ValueError(f"{key}: {name} has no documented meaning")
            out.append(f"| {position} | `{name}` | {meaning.replace('|', '&#124;')} |")
        if path.stem == "pedigree" and constant in (
            "RELATIONSHIPS_COLUMNS",
            "PARTIAL_RELATIONSHIPS_COLUMNS",
            "COMPLETE_RELATIONSHIPS_COLUMNS",
            "CANDIDATE_SETS_COLUMNS",
        ):
            out += [
                "",
                (
                    "`parent_slot_basis` is inserted immediately after `parent2` when the typed view carries slot "
                    "assignment: `unordered`, `single` or `none`. The slots do not imply sex."
                ),
            ]
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = render()
    if args.check:
        stale = not TARGET.exists() or TARGET.read_text() != text
        if stale:
            sys.stdout.write("Stale docs/reference/output-columns.md\n")
        return int(stale)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(TARGET) as tmp:
        tmp.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
