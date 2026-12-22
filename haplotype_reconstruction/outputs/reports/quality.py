"""OUTPUT/quality/samples.csv, segments.csv and flagged_libraries.csv: the per-contig sample quality exclusion.

The rows are the evidence stage's (evidence.reports.sample_table / segment_table): per sample the contamination
statistics and whether its reads were kept out of founder construction on this contig, and the inherited-segment
regions shared by pairs of samples. Nothing is written for a contig on which the sample QC did not run.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...results.reader import Results

from .tables import contig_part, reuse_names, table_filename, write_contig_tables


def _fmt_finite(value: object, spec: str) -> str:
    number = float(value)
    return "" if not math.isfinite(number) else format(number, spec)


def contig_quality(
    output: str | Path,
    results: Results,
    contig: str,
    sample_ids: Sequence[str] | None = None,
    input_ids: Sequence[str] | None = None,
    *,
    reuse: Collection[str] = frozenset(),
):
    """Collect one contig's recorded QC tables; absent QC contributes no rows or files."""
    reused = reuse_names(reuse, "quality")
    need_samples = "samples.csv" not in reused
    need_segments = "segments.csv" not in reused
    if not need_samples and not need_segments:
        return contig, {}

    import pandas as pd

    from ...contracts.samples import input_rows
    from . import evidence as evidence_reports

    report = results.evidence_summary(contig)
    if report is None:
        return contig, {}
    sample_ids = tuple(map(str, results.manifest["sample_ids"] if sample_ids is None else sample_ids))
    if input_ids is None:
        input_ids = results.input_sample_ids
    frames = {}
    for suffix, table, needed in (
        ("samples", evidence_reports.sample_table, need_samples),
        ("segments", evidence_reports.segment_table, need_segments),
    ):
        value = table(report, sample_ids)
        if value is None:
            break
        if not needed:
            continue
        header, rows = value
        if suffix == "samples":
            order = input_rows(sample_ids, input_ids)
            if order is not None and len(rows) == len(sample_ids):
                rows = [rows[index] for index in order]
        frames[suffix] = pd.DataFrame(rows, columns=header)
    return contig_part(output, "quality", contig, frames)


FLAGGED_COLUMNS = (
    "sample",
    "contigs_flagged",
    "contigs_assessed",
    "max_foreign_fraction",
    "at_ceiling",
)
"""Columns of OUTPUT/quality/flagged_libraries.csv, one row per library flagged on at least one contig.

    sample: sample identifier (text).
    contigs_flagged: contigs on which the sample QC flagged the library (count).
    contigs_assessed: contigs on which the sample QC ran for the library (count).
    max_foreign_fraction: largest fitted foreign-allele amplitude (foreign_fraction of quality/samples.csv, not a
        share of foreign reads) over the flagged contigs (1).
    at_ceiling: 1 when that amplitude sits at the model ceiling, so the true amplitude is at least it (1).

A sample QC flag keeps the library out of founder construction. The separate contamination
decision governs likelihood correction in the reference decode, pedigree preparation and family phase.
"""


def _finite_numeric(series):
    import pandas as pd

    values = pd.to_numeric(series, errors="coerce")
    return values.map(math.isfinite)


def flagged_libraries(samples, *, input_ids: Sequence[str] | None = None):
    """Rows of flagged_libraries.csv from the concatenated samples table (a DataFrame), or None when nothing is
    flagged."""
    import pandas as pd

    if samples is None or samples.empty or "flagged" not in samples:
        return None
    flags = samples.assign(flagged=samples["flagged"].astype(str) == "1")
    hit = flags[flags["flagged"]]
    if hit.empty:
        return None
    assessed_mask = flags["flagged"].copy()
    if "lrt" in flags:
        assessed_mask |= _finite_numeric(flags["lrt"])
    elif "foreign_fraction" in flags:
        assessed_mask |= _finite_numeric(flags["foreign_fraction"])
    assessed_counts = flags.loc[assessed_mask].groupby("sample", sort=False).size().to_dict()

    grouped = {str(name): group for name, group in hit.groupby("sample", sort=False)}
    if input_ids is not None:
        rank = {str(name): idx for idx, name in enumerate(input_ids)}
        ordered_names = sorted(grouped, key=lambda name: (rank.get(name, len(rank)), name))
    else:
        ordered_names = list(grouped)

    rows = []
    for name in ordered_names:
        group = grouped[name]
        assessed = int(assessed_counts.get(name, len(group)))
        fractions = pd.to_numeric(group["foreign_fraction"], errors="coerce")
        valid = fractions[fractions.map(math.isfinite)]
        if valid.empty:
            max_fraction = "NA"
            ceiling = "NA"
        else:
            top_val = float(valid.max())
            max_fraction = f"{top_val:.4f}"
            if "foreign_fraction_at_ceiling" in group:
                tied_rows = group.loc[valid.index[valid == top_val], "foreign_fraction_at_ceiling"]
                raw_vals = [
                    str(v) for v in tied_rows.tolist() if not pd.isna(v) and str(v) not in ("", "NA")
                ]
                if not raw_vals:
                    ceiling = "NA"
                elif "1" in raw_vals:
                    ceiling = "1"
                else:
                    ceiling = raw_vals[0]
            else:
                ceiling = "NA"
        rows.append([str(name), str(len(group)), str(assessed), max_fraction, ceiling])
    return rows


def _parse_finite(text: str) -> float | None:
    if not text or text == "NA":
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _flagged_libraries_from_csv(path: Path, *, input_ids: Sequence[str] | None = None):
    """Stream ``samples.csv`` into the same rows as :func:`flagged_libraries` in O(N) memory."""
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if not header or "flagged" not in header:
            return None
        columns = {name: idx for idx, name in enumerate(header)}
        i_flagged = columns["flagged"]
        i_sample = columns.get("sample")
        i_lrt = columns.get("lrt")
        i_ff = columns.get("foreign_fraction")
        i_ceil = columns.get("foreign_fraction_at_ceiling")
        i_assess = i_lrt if i_lrt is not None else i_ff

        assessed_counts: dict[str, int] = {}
        flagged_counts: dict[str, int] = {}
        max_frac: dict[str, float | None] = {}
        ceiling_at_max: dict[str, str | None] = {}

        for row in reader:
            if not row:
                continue
            is_flagged = i_flagged < len(row) and row[i_flagged] == "1"
            if is_flagged:
                if i_sample is None:
                    raise KeyError("sample")
                if i_ff is None:
                    raise KeyError("foreign_fraction")
                name = row[i_sample] if i_sample < len(row) else ""
                assessed_counts[name] = assessed_counts.get(name, 0) + 1
                prev_count = flagged_counts.get(name)
                if prev_count is None:
                    flagged_counts[name] = 1
                    max_frac[name] = None
                    ceiling_at_max[name] = None
                else:
                    flagged_counts[name] = prev_count + 1
                frac = _parse_finite(row[i_ff] if i_ff < len(row) else "")
                if frac is not None:
                    raw_ceil = row[i_ceil] if (i_ceil is not None and i_ceil < len(row)) else ""
                    ceil_val = None if raw_ceil in ("", "NA") else raw_ceil
                    prev_max = max_frac[name]
                    if prev_max is None or frac > prev_max:
                        max_frac[name] = frac
                        ceiling_at_max[name] = ceil_val
                    elif frac == prev_max and ceil_val is not None:
                        if ceil_val == "1":
                            ceiling_at_max[name] = "1"
                        elif ceiling_at_max[name] is None:
                            ceiling_at_max[name] = ceil_val
            elif i_sample is not None and i_assess is not None and i_assess < len(row):
                if _parse_finite(row[i_assess]) is not None:
                    name = row[i_sample] if i_sample < len(row) else ""
                    assessed_counts[name] = assessed_counts.get(name, 0) + 1

    if not flagged_counts:
        return None
    if input_ids is not None:
        rank = {str(name): idx for idx, name in enumerate(input_ids)}
        ordered_names = sorted(flagged_counts, key=lambda name: (rank.get(name, len(rank)), name))
    else:
        ordered_names = list(flagged_counts)
    rows = []
    for name in ordered_names:
        count = flagged_counts[name]
        assessed = assessed_counts.get(name, count)
        top_val = max_frac[name]
        if top_val is None:
            max_fraction = "NA"
            ceiling = "NA"
        else:
            max_fraction = f"{top_val:.4f}"
            ceil_val = ceiling_at_max[name]
            ceiling = "NA" if ceil_val is None else ceil_val
        rows.append([str(name), str(count), str(assessed), max_fraction, ceiling])
    return rows


def write_quality(
    output,
    parts,
    *,
    input_ids: Sequence[str] | None = None,
    reuse: Collection[str] = frozenset(),
) -> list[Path]:
    """Publish QC CSVs once, with contigs in configured order, and the per-library flag summary."""
    from .tables import write_rows

    reused = reuse_names(reuse, "quality")
    table_names = tuple(
        name for name in ("samples", "segments") if table_filename(name) in reused or any(name in p for _, p in parts)
    )
    paths = write_contig_tables(output, "quality", parts, reuse=reuse, table_names=table_names or None)
    samples_path = next((Path(path) for path in paths if Path(path).name == "samples.csv"), None)
    if samples_path is not None and samples_path.exists():
        target = samples_path.with_name("flagged_libraries.csv")
        if "flagged_libraries.csv" in reused and target.is_file():
            paths = [*paths, target]
        else:
            rows = _flagged_libraries_from_csv(samples_path, input_ids=input_ids)
            if rows:
                write_rows(target, [dict(zip(FLAGGED_COLUMNS, row, strict=True)) for row in rows], columns=FLAGGED_COLUMNS)
                paths = [*paths, target]
    return paths


CONTAMINATION_COLUMNS = (
    "sample",
    "alpha",
    "own_error",
    "alpha_lower_bound",
    "z",
    "corrected",
    "donor",
    "correction_alpha",
    "donor_residual",
    "tier",
)
"""Columns of OUTPUT/quality/contamination.csv, one row per library (4.22 QC A).

    sample: sample identifier (text).
    alpha: estimated read fraction of foreign DNA under the cohort-frequency law (1).
    own_error: the library's own read error fitted with alpha (1).
    alpha_lower_bound: 1 when a corrected library has no named donor and own_error is 2 % or more: foreign reads may
        have been absorbed as error, so alpha may understate the contamination (the library is marked interpret_with_care) (1).
    z: robust z of alpha over the cohort (1).
    corrected: 1 when the contamination correction has positive weight from the reference decode onward.
    donor: sequenced library with largest accepted donor weight, empty when none (text).
    correction_alpha: mean foreign fraction of the donor and population models before likelihood attenuation (1).
    donor_residual: same-homozygote residual of the named donor or the strongest rejected candidate (1).
    tier: clean, corrected, or interpret_with_care (corrected above the care line, or alpha a lower bound) (text).
"""


def contamination_tiers(decision) -> dict[str, str]:
    """Map each sample identifier to its contamination tier without formatting float report columns."""
    sample_ids = decision["sample_ids"]
    flagged = decision["flagged"]
    care = decision["interpret_with_care"]
    return {
        str(name): ("interpret_with_care" if bool(care[i]) else "corrected" if bool(flagged[i]) else "clean")
        for i, name in enumerate(sample_ids)
    }


def contamination_rows(decision) -> list[list[str]]:
    """Rows of contamination.csv from the run's decision (results.Results.contamination)."""
    sample_ids = [str(s) for s in decision["sample_ids"]]
    donor = [int(x) for x in decision["donor"]]
    rows = []
    for i, name in enumerate(sample_ids):
        flagged = bool(decision["flagged"][i])
        has_donor = flagged and donor[i] >= 0
        alpha = float(decision["correction_alpha"][i])
        care = bool(decision["interpret_with_care"][i])
        bound = bool(decision["alpha_lower_bound"][i]) if "alpha_lower_bound" in decision else False
        rows.append([
            name,
            _fmt_finite(decision["alpha"][i], ".5f"),
            _fmt_finite(decision["error"][i], ".2e"),
            "1" if bound else "0",
            _fmt_finite(decision["z"][i], ".2f"),
            "1" if flagged else "0",
            sample_ids[donor[i]] if has_donor else "",
            _fmt_finite(alpha, ".5f") if flagged else "",
            _fmt_finite(decision["residual"][i], ".4f"),
            "interpret_with_care" if care else "corrected" if flagged else "clean",
        ])
    return rows


def write_contamination(output, results) -> list[Path]:
    """Publish quality/contamination.csv in input sample order (nothing before the decision exists)."""
    from .tables import write_rows

    decision = results.contamination()
    if decision is None:
        return []
    target = Path(output) / "quality" / "contamination.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = contamination_rows(decision)
    input_ids = getattr(results, "input_sample_ids", None)
    if input_ids is not None:
        rank = {str(name): index for index, name in enumerate(input_ids)}
        rows.sort(key=lambda row: rank.get(row[0], len(rank)))
    write_rows(
        target,
        [dict(zip(CONTAMINATION_COLUMNS, row, strict=True)) for row in rows],
        columns=CONTAMINATION_COLUMNS,
    )
    return [target]
