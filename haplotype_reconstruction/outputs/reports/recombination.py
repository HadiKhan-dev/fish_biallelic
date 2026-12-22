"""Run-level recombination CSVs and maps.pdf from checked per-contig products.

Tables retain each contig's recorded bin/edge/call/locus order. Coverage is the
single callable-span representation: consecutive released markers in a followed
stretch. Figures retain the conditional rates and effective-meiosis staircase.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
import csv
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ...contracts.recombination import Recombination, RecombinationMap
    from ...results.reader import Results

import numpy as np

from ...core.errors import InvariantError
from ...core.files import atomic_path
from .tables import contig_part, record_mapping, reuse_names, table_filename, write_contig_tables

RECOMBINATION_TABLES = ("map", "crossovers", "meioses", "coverage", "junctions", "junction_members", "summary")

SPAN_COLUMNS = ("parent", "child", "parent_slot", "left_bp", "right_bp", "component_id")
"""Columns in published order.

    parent: sequenced parent identifier (text).
    child: child identifier (text).
    parent_slot: parental transmission slot, 0 or 1 (1).
    left_bp: left coordinate of this map bin, span or crossover interval; see the table definition (bp).
    right_bp: right coordinate of this map bin, span or crossover interval; see the table definition (bp).
    component_id: zero-based component index (1).
"""
CROSSOVER_COLUMNS = (
    "parent",
    "child",
    "parent_slot",
    "left_bp",
    "right_bp",
    "left_origin_probability",
    "right_origin_probability",
    "joint_endpoint_probability_lower_bound",
    "component_id",
    "reported_left_bp",
    "reported_right_bp",
    "in_reversed_segment",
)
"""Columns in published order.

    parent: sequenced parent identifier (text).
    child: child identifier (text).
    parent_slot: parental transmission slot, 0 or 1 (1).
    left_bp: left coordinate of this map bin, span or crossover interval; see the table definition (bp).
    right_bp: right coordinate of this map bin, span or crossover interval; see the table definition (bp).
    left_origin_probability: left origin probability (1).
    right_origin_probability: right origin probability (1).
    joint_endpoint_probability_lower_bound: max(0, left_origin_probability + right_origin_probability - 1) (1).
    component_id: zero-based component index (1).
    reported_left_bp: reported crossover interval left edge including the preceding chain bin (bp).
    reported_right_bp: reported crossover interval right edge including the following chain bin (bp).
    in_reversed_segment: in reversed segment (1).
"""


def map_table(curve: RecombinationMap) -> dict:
    """Columns of map.csv from a RecombinationMap."""
    bins = np.asarray(curve.edges_bp)
    table = {"left_bp": bins[:-1], "right_bp": bins[1:]}
    table.update(
        {
            field.name: getattr(curve, field.name)
            for field in fields(curve)
            if field.name not in ("edges_bp", "cumulative_observed_cM")
        }
    )
    table["cumulative_observed_cM_at_right"] = np.asarray(curve.cumulative_observed_cM)[1:]
    return table


def meiosis_tables(product: Recombination) -> tuple[list, list, list]:
    """(crossovers, coverage, meioses) rows of one chromosome's RecombinationProduct."""
    names = product.sample_ids
    crossovers: list[dict] = []
    coverage: list[dict] = []
    meioses: list[dict] = []
    for edge, (parent, child, slot) in enumerate(
        zip(product.edge_parent.tolist(), product.edge_child.tolist(), product.edge_slot.tolist(), strict=False)
    ):
        labels = {"parent": names[parent], "child": names[child], "parent_slot": int(slot)}
        calls = product.edge_crossovers(edge)
        first = product.crossover_offsets[edge]
        for index, (left, right, left_support, right_support, component) in enumerate(calls.tolist()):
            reported_left, reported_right = product.reported_intervals[first + index].tolist()
            crossovers.append(
                {
                    **labels,
                    "left_bp": float(left),
                    "right_bp": float(right),
                    "left_origin_probability": left_support,
                    "right_origin_probability": right_support,
                    "joint_endpoint_probability_lower_bound": max(0.0, left_support + right_support - 1),
                    "component_id": int(component),
                    "reported_left_bp": int(reported_left),
                    "reported_right_bp": int(reported_right),
                    "in_reversed_segment": bool(product.in_reversed_segment[first + index]),
                }
            )
        for left, right, component in product.edge_callable_spans(edge).tolist():
            coverage.append({**labels, "left_bp": float(left), "right_bp": float(right), "component_id": int(component)})
        counts = product.marker_counts[edge]
        meioses.append(
            {
                **labels,
                "released_chain_bins": int(counts[0]),
                "followed_chain_bins": int(counts[1]),
                "unresolved_chain_bins": int(counts[2]),
                "called_crossovers": len(calls),
                "expected_crossovers": float(product.expected_crossovers[edge].sum()),
                "exposure_meiosis_bp": float(product.exposure[edge].sum()),
            }
        )
    return crossovers, coverage, meioses


def map_figure(contig: str, curve: RecombinationMap):
    """One chromosome's unchanged rate/exposure figure, for a page of maps.pdf."""
    from matplotlib.figure import Figure

    bins = np.asarray(curve.edges_bp)
    figure = Figure(figsize=(9, 6))
    axes = figure.subplots(2, 1, sharex=True)
    if len(bins) >= 2:
        centres = (bins[:-1] + bins[1:]) / 2e6
        axes[0].plot(centres, curve.rate_cM_per_Mb, color="#24557b", label="Expected (called endpoints)")
        axes[0].plot(
            centres, curve.called_rate_cM_per_Mb, color="#777777", linestyle="--", label="High-confidence calls"
        )
        axes[0].legend()
        axes[1].stairs(curve.effective_meioses, bins / 1e6, color="#3d7e55")
    else:
        axes[0].text(0.5, 0.5, "No recombination bins", ha="center", va="center", transform=axes[0].transAxes)
        axes[1].text(0.5, 0.5, "No recombination bins", ha="center", va="center", transform=axes[1].transAxes)
    axes[0].set_ylabel("Conditional rate (cM/Mb)")
    axes[1].set_ylabel("Effective meioses")
    axes[1].set_xlabel("Position (Mb)")
    axes[0].set_title(f"{contig}: missing-aware recombination and exposure")
    figure.tight_layout()
    return figure


def contig_recombination(
    output: str | Path,
    results: Results,
    contig: str,
    *,
    elapsed_seconds: float | None = None,
    reuse: Collection[str] = frozenset(),
    recombination_identity: str | None = None,
):
    """Collect one checked chromosome's cells in parallel with the other chromosomes."""
    reused = reuse_names(reuse, "recombination")
    missing_tables = frozenset(name for name in RECOMBINATION_TABLES if table_filename(name) not in reused)
    need_pdf = "maps.pdf" not in reused
    if not missing_tables and not need_pdf:
        return (contig, {}), None

    need_map = ("map" in missing_tables) or need_pdf
    need_meioses = bool(missing_tables & {"crossovers", "meioses", "coverage"})
    need_junctions = bool(missing_tables & {"junctions", "junction_members"})
    need_summary = "summary" in missing_tables

    if hasattr(results, "_recombination_report_fields") and (
        recombination_identity is not None or not (need_map and need_meioses and need_junctions and need_summary)
    ):
        product = results._recombination_report_fields(
            contig,
            identity=recombination_identity,
            need_map=need_map,
            need_meioses=need_meioses,
            need_junctions=need_junctions,
            need_summary=need_summary,
        )
    else:
        product = results.recombination(contig)
    if product is None:
        raise InvariantError(f"{contig}: recombination report requires a published recombination product")

    curve = product.map if need_pdf else None
    if not missing_tables:
        return (contig, {}), curve

    import pandas as pd

    frames: dict[str, Any] = {}
    if "map" in missing_tables:
        frames["map"] = pd.DataFrame(map_table(product.map))
    if need_meioses:
        crossovers, coverage, meioses = meiosis_tables(product)
        if "crossovers" in missing_tables:
            frames["crossovers"] = pd.DataFrame(crossovers, columns=CROSSOVER_COLUMNS)
        if "meioses" in missing_tables:
            frames["meioses"] = pd.DataFrame(meioses, columns=MEIOSIS_COLUMNS)
        if "coverage" in missing_tables:
            frames["coverage"] = pd.DataFrame(coverage, columns=SPAN_COLUMNS)
    if need_junctions:
        junctions, members = junction_tables(product.junctions)
        if "junctions" in missing_tables:
            frames["junctions"] = pd.DataFrame(junctions, columns=JUNCTION_COLUMNS)
        if "junction_members" in missing_tables:
            frames["junction_members"] = pd.DataFrame(members, columns=JUNCTION_MEMBER_COLUMNS)
    if need_summary:
        frames["summary"] = pd.DataFrame([{**record_mapping(product.summary), "elapsed_seconds": elapsed_seconds}])
    return contig_part(output, "recombination", contig, frames), curve


def _patch_summary_elapsed(summary_path: Path, elapsed_seconds: Mapping[str, float]) -> None:
    """Attach run-level elapsed_seconds into the concatenated 1-row-per-contig recombination summary CSV."""
    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) <= 1:
        return
    header = rows[0]
    try:
        contig_idx = header.index("contig")
        elapsed_idx = header.index("elapsed_seconds")
    except ValueError:
        return
    for row in rows[1:]:
        if contig_idx < len(row) and elapsed_idx < len(row):
            contig = row[contig_idx]
            if contig in elapsed_seconds:
                value = elapsed_seconds[contig]
                row[elapsed_idx] = "" if value is None else str(float(value))
    with atomic_path(summary_path) as temporary, temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerows(rows)


def write_recombination(
    output,
    parts,
    *,
    elapsed_seconds: Mapping[str, float] | None = None,
    reuse: Collection[str] = frozenset(),
) -> list[Path]:
    """Publish seven run-level CSVs and one PDF page per contig, in configured order."""
    if not parts:
        return []
    reused = reuse_names(reuse, "recombination")
    written = write_contig_tables(
        output,
        "recombination",
        [part for part, _ in parts],
        reuse=reuse,
        table_names=RECOMBINATION_TABLES,
    )
    if elapsed_seconds and "summary.csv" not in reused:
        summary_path = Path(output) / "recombination" / "summary.csv"
        if summary_path in written and summary_path.is_file():
            _patch_summary_elapsed(summary_path, elapsed_seconds)
    path = Path(output) / "recombination" / "maps.pdf"
    if "maps.pdf" in reused:
        written.append(path)
    else:
        from matplotlib.backends.backend_pdf import PdfPages

        with atomic_path(path) as temporary:
            with PdfPages(temporary, metadata={"CreationDate": None}) as pages:
                for (contig, _), curve in parts:
                    pages.savefig(map_figure(contig, curve), dpi=150)
        written.append(path)
    return written


JUNCTION_COLUMNS = (
    "contig",
    "locus",
    "left_bp",
    "right_bp",
    "calls_left_bp",
    "calls_right_bp",
    "calls",
    "parents_with_calls",
    "odd_meioses",
    "decidable_meioses",
    "switch_fraction",
    "flip_adjusted_switch_fraction",
    "hotspot_ceiling",
    "mixed_parents",
    "all_or_none_parents",
    "parents",
    "children",
    "mixing_log_lr",
    "paired_locus",
    "paired_odd_meioses",
    "pairing_log_lr",
    "pairing_tests",
    "junction_log_lr",
    "flagged",
    "interpretation",
    "nearest_supplied_breakpoint",
    "breakpoint_distance_bp",
    "pairing_search",
)
"""Columns in published order.

    contig: contig identifier (text).
    locus: locus (1).
    left_bp: left coordinate of this map bin, span or crossover interval; see the table definition (bp).
    right_bp: right coordinate of this map bin, span or crossover interval; see the table definition (bp).
    calls_left_bp: calls left bp (bp).
    calls_right_bp: calls right bp (bp).
    calls: calls (1).
    parents_with_calls: parents with calls (1).
    odd_meioses: odd meioses (1).
    decidable_meioses: decidable meioses (1).
    switch_fraction: switch fraction (1).
    flip_adjusted_switch_fraction: flip adjusted switch fraction (1).
    hotspot_ceiling: hotspot ceiling (1).
    mixed_parents: mixed parents (1).
    all_or_none_parents: all or none parents (1).
    parents: number of parent text entries in junction_members (count).
    children: number of child text entries in junction_members (count).
    mixing_log_lr: mixing log lr (nats).
    paired_locus: paired locus (1).
    paired_odd_meioses: paired odd meioses (1).
    pairing_log_lr: pairing log lr (nats).
    pairing_tests: all possible locus pairs used for the multiplicity correction (1).
    pairing_search: full, capped, omitted or inactive for this locus (text).
    junction_log_lr: junction log lr (nats).
    flagged: flagged (1).
    interpretation: interpretation (1).
    nearest_supplied_breakpoint: nearest supplied breakpoint (1).
    breakpoint_distance_bp: breakpoint distance bp (bp).
"""


# Published table schemas, including contigs that contribute no rows.
# Header spelling is normalized by the shared CSV writer.
MAP_COLUMNS = (
    "left_bp",
    "right_bp",
    "crossover_count",
    "exposure_meiosis_bp",
    "expected_crossovers",
    "called_exposure_meiosis_bp",
    "called_rate_cM_per_Mb",
    "covered_bp",
    "effective_meioses",
    "rate_cM_per_Mb",
    "cM_on_covered_bp",
    "cumulative_observed_cM_at_right",
)
"""Columns in published order.

    left_bp: left coordinate of this map bin, span or crossover interval; see the table definition (bp).
    right_bp: right coordinate of this map bin, span or crossover interval; see the table definition (bp).
    crossover_count: called crossovers in the bin; a call whose interval spans several bins is divided among them in
        proportion to the interval's genetic length on the working map, or to its physical length where the map
        gives the interval no genetic length (count).
    exposure_meiosis_bp: followed sequence in the bin, summed over meioses: the bases between consecutive released
        markers of one followed stretch, counted once for each meiosis that follows them (meiosis bp).
    expected_crossovers: expected crossovers in the bin, given the called parity of each marker interval and the
        working map's genetic length of that interval (count).
    called_exposure_meiosis_bp: sequence of the callable spans (coverage.csv) in the bin, summed over meioses
        (meiosis bp).
    called_rate_cM_per_Mb: crossover_count x 1e8 / called_exposure_meiosis_bp, the rate from called crossovers alone;
        an even number of crossovers between two markers is not counted; empty without exposure (cM/Mb).
    covered_bp: sequence of the bin covered by the callable span of at least one meiosis (bp).
    effective_meioses: exposure_meiosis_bp / covered_bp, the mean number of meioses that observe a covered base
        (count).
    rate_cM_per_Mb: expected_crossovers x 1e8 / exposure_meiosis_bp. It is conditional on the working map (the
        supplied map, or the fallback rate where there is none), which sets the expected count of each marker
        interval; empty without exposure (cM/Mb).
    cM_on_covered_bp: rate_cM_per_Mb x covered_bp / 1e6, the genetic length of the bin's covered sequence (cM).
    cumulative_observed_cM_at_right: cM_on_covered_bp summed from the contig's first bin through this one; sequence
        without coverage adds nothing (cM).
"""

MEIOSIS_COLUMNS = (
    "parent",
    "child",
    "parent_slot",
    "released_chain_bins",
    "followed_chain_bins",
    "unresolved_chain_bins",
    "called_crossovers",
    "expected_crossovers",
    "exposure_meiosis_bp",
)
"""Columns in published order.

    parent: sequenced parent identifier (text).
    child: child identifier (text).
    parent_slot: parental transmission slot, 0 or 1 (1).
    released_chain_bins: released chain bins (1).
    followed_chain_bins: followed chain bins (1).
    unresolved_chain_bins: unresolved chain bins (1).
    called_crossovers: called crossovers (1).
    expected_crossovers: expected crossovers (1).
    exposure_meiosis_bp: informative transmission exposure (meiosis bp).
"""

SUMMARY_COLUMNS = (
    "contig",
    "meioses",
    "observable_meioses",
    "crossovers",
    "expected_crossovers",
    "unresolved_bins",
    "exposure_meiosis_bp",
    "covered_bp",
    "cumulative_observed_cM",
    "uncovered_bins",
    "order_breakpoints",
    "order_breakpoint_masked_sites",
    "junction_loci",
    "junction_loci_flagged",
    "family_phase_converged",
    "elapsed_seconds",
)
"""Columns in published order.

    contig: contig identifier (text).
    meioses: parent-to-child transmissions of the pedigree followed on the contig (count).
    observable_meioses: meioses with at least one callable span (count).
    crossovers: called crossovers, the number of the contig's rows in crossovers.csv (count).
    expected_crossovers: expected crossovers summed over the map bins (count).
    unresolved_bins: chain bins inside followed stretches that have no released homologue (count).
    exposure_meiosis_bp: followed sequence summed over meioses (meiosis bp).
    covered_bp: sequence covered by the callable span of at least one meiosis (bp).
    cumulative_observed_cM: genetic length of the covered sequence, the last cumulative value of map.csv (cM).
    uncovered_bins: map bins without exposure (count).
    order_breakpoints: supplied order breakpoints and reversed segments applied to the contig (count).
    order_breakpoint_masked_sites: sites masked around those breakpoints (count).
    junction_loci: reference-order junction loci reported for the contig (count).
    junction_loci_flagged: junction loci that are flagged (count).
    family_phase_converged: whether family phase converged on the contig (bool).
    elapsed_seconds: recorded runtime, empty when the run record does not supply it (s).
"""


JUNCTION_MEMBER_COLUMNS = ("contig", "locus", "column", "item", "value")
"""Columns in published order.

    contig: contig identifier (text).
    locus: parent junction locus key (text).
    column: parents or children, the original junction-table column (text).
    item: zero-based position in the recorded member sequence (1).
    value: original parent k/n entry or child identifier, including any literal semicolon (text).
"""


def junction_tables(loci):
    """Separate the two cohort-sized text lists; retain their exact order and text."""
    rows, members = [], []
    for locus in loci:
        row = record_mapping(locus)
        for column in ("parents", "children"):
            values = row[column]
            row[column] = len(values)
            members.extend(
                dict(contig=row["contig"], locus=row["locus"], column=column, item=i, value=value)
                for i, value in enumerate(values)
            )
        rows.append(row)
    return rows, members
