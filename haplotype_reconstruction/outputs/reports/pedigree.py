"""Render typed pedigree views as published CSVs and summaries.

Owns OU15/PD25 names, tuple text, column order and missing-value text inference.
All selected rows, probabilities, and support sets are pedigree values.
Method: docs/methods/pedigree.md.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

from ...contracts import pedigree as records
from ...core.files import atomic_path
from .tables import record_mapping, write_frame, write_json

__all__ = ["render", "write_pedigree", "COLUMNS"]

# Fixed published table schemas; report construction never reads expected data.
COLUMNS = {
    "budget_assessment": [
        "Sample", "Assertion", "ReleaseErrorBudget", "EstimatedError",
        "PairRisk", "ZeroRisk", "SingleRisk", "PartialRisk", "SetSize", "SetRisk",
    ],
    "undirected_pairs": ["SampleA", "SampleB", "Relationship", "Direction"],
    "second_parent_sets": ["Sample", "Anchor", "Candidate", "SetSize", "SetRisk"],
    "relationships": [
        "Sample",
        "Parent1",
        "Parent2",
        "ParentState",
        "ObservedParentCount",
        "InferenceStatus",
        "ReleaseEvidence",
        "RelationshipBasis",
    ],
    "partial_relationships": [
        "Sample",
        "Parent1",
        "Parent2",
        "ParentState",
        "ObservedParentCount",
        "InferenceStatus",
        "Parent1Supported",
        "Parent2Supported",
        "ExactConfigurationResolved",
        "ObservedParentCountMinimum",
        "ObservedParentCountMaximum",
        "ReleaseEvidence",
        "RelationshipBasis",
    ],
    "complete_relationships": ["Sample", "Parent1", "Parent2", "ParentState", "ObservedParentCount", "InferenceStatus"],
    "candidate_sets": [
        "Sample",
        "ParentState",
        "ObservedParentCount",
        "Parent1",
        "Parent2",
        "Parent1Candidates",
        "Parent2Candidates",
        "ConfigurationCandidates",
        "ExactConfigurationResolved",
        "InferenceStatus",
        "Parent1Supported",
        "Parent2Supported",
        "ObservedParentCountMinimum",
        "ObservedParentCountMaximum",
        "FinalStateCall",
        "ReleaseEvidence",
    ],
    "parent_state_calls": [
        "Sample",
        "SelectedParentState",
        "LocalWinnerParentState",
        "ObservedParentCount",
        "LocalObservedParentCount",
        "InferenceStatus",
        "DAGDisplaced",
        "GraphConflict",
        "OrderRestricted",
        "GraphDirectionResolvedAlternative",
        "SelectedParentRoleProbability",
        "ReleasedStateCall",
        "FinalStateCall",
        "ReleaseEvidence",
    ],
    "search_diagnostics": [
        "Sample",
        "EligibleParents",
        "ScoredM2Pairs",
        "M2PanelParents",
        "ScreenBoundaryRank",
        "ScreenBoundaryGap",
        "OmittedParentCount",
        "StrongestOmittedParent",
        "Parent1ScreenRank",
        "Parent2ScreenRank",
        "SelectedParentAtScreenBoundary",
        "M2PanelCapped",
    ],
    "chromosome_summary": [
        "Contig", "ComponentCount", "ScoredComponentCount", "InformativeMarkers", "OmittedReason", "ConfiguredMorgans",
    ],
}


# Empty row-dict frames have no header. Fixed-column frames retain their full header.
EMPTY_COLUMNS = {
    "relationships": (),
    "partial_relationships": (),
    "complete_relationships": (),
    "candidate_sets": (),
    "search_diagnostics": (),
    "chromosome_summary": (),
}


def snake(name):
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)).lower()


REFERENCE_FIELDS = {"Sample", "Parent1", "Parent2", "StrongestOmittedParent"}
STATE_FIELDS = {"ParentState", "SelectedParentState", "LocalWinnerParentState"}
SET_FIELDS = {"Parent1Candidates", "Parent2Candidates"}


def _value(column, value, names, table):
    # Absent search ranks are None before pandas infers the column dtype.
    if column in {"Parent1ScreenRank", "Parent2ScreenRank"}:
        return None if value is None or np.isnan(value) else int(value)
    if column == "ScreenBoundaryRank":
        return int(value)
    if column in REFERENCE_FIELDS:
        return None if value is None or value < 0 else names[int(value)]
    if column in STATE_FIELDS:
        if value < 0:
            return "unresolved" if column == "ParentState" else None
        return records.STATE_NAMES[int(value)]
    if column in SET_FIELDS:
        return tuple(names[i] for i in value)
    if column == "ConfigurationCandidates":
        return tuple(tuple(names[i] for i in configuration) for configuration in value)
    return value


def _set_rows(values, names, input_ids):
    """Order the at most N groups before streaming up to N² possible second parents."""
    if input_ids is not None and len(values) > 1:
        rank = {str(name): i for i, name in enumerate(input_ids)}
        values = sorted(values, key=lambda g: rank.get(str(names[g.sample]), len(rank)))
    for g in values:
        for j in g.candidates:
            yield names[g.sample], names[g.anchor], names[j], len(g.candidates), g.set_risk


def render(
    product: records.PedigreeViews,
    names: Sequence[str],
    *,
    painted_junctions_per_morgan: np.ndarray | None = None,
    contamination: Mapping[str, str] | None = None,
    skip_collections: bool = False,
    reuse: frozenset[str] = frozenset(),
    input_ids: Sequence[str] | None = None,
) -> dict[str, pd.DataFrame | None]:
    """Render numeric rows and text only; never choose or recompute a scientific value."""
    del painted_junctions_per_morgan
    result: dict[str, pd.DataFrame | None] = {}
    for table, fixed_columns in COLUMNS.items():
        if table in ("budget_assessment", "second_parent_sets", "undirected_pairs") and not product.budget_assessment:
            continue
        if f"{table}.csv" in reuse and (table not in COLLECTION_COLUMNS or "cell_items.csv" in reuse):
            continue
        values = getattr(product, table)
        columns = list(fixed_columns)
        if table in EMPTY_COLUMNS and not values:
            result[table] = pd.DataFrame(columns=list(EMPTY_COLUMNS[table]))
            continue
        if table == "undirected_pairs":
            # This table has no child axis. Use the same ordering convention on both endpoints.
            pairs = [(names[g.sample_a], names[g.sample_b]) for g in values]
            if input_ids is not None and pairs:
                rank = {name: i for i, name in enumerate(input_ids)}
                pairs = [(a, b) if rank[a] < rank[b] else (b, a) for a, b in pairs]
                pairs.sort(key=lambda pair: (rank[pair[0]], rank[pair[1]]))
            result[table] = pd.DataFrame(
                [(a, b, "parent_child", "unresolved") for a, b in pairs], columns=columns
            )
            continue
        if table == "second_parent_sets":
            result[table] = pd.DataFrame(_set_rows(values, names, input_ids), columns=columns)
            continue
        oriented = table in (
            "relationships",
            "partial_relationships",
            "complete_relationships",
            "candidate_sets",
        )
        if oriented and values and values[0].parent_slot_basis is not None:
            columns.insert(columns.index("Parent2") + 1, "ParentSlotBasis")
        skipped = frozenset(COLLECTION_COLUMNS.get(table, ())) if skip_collections else frozenset()
        col_specs = [(c, snake(c), c in skipped) for c in columns]
        result[table] = pd.DataFrame(
            [{c: (0 if is_skip else _value(c, getattr(v, attr), names, table)) for c, attr, is_skip in col_specs}
             for v in values],
            columns=columns,
        )
        if oriented and "ParentSlotBasis" in columns:
            # Swapped names and bases use explicit object dtype.
            result[table]["ParentSlotBasis"] = pd.Series([v.parent_slot_basis for v in values], dtype=object)
    if contamination is not None:
        for name in _RELATIONSHIP_TABLES:
            frame = result.get(name)
            if frame is not None and len(frame.columns) > 0:
                frame["ContaminationTier"] = _contamination_tiers(frame, contamination)
    if product.regime != "standard":
        for frame in result.values():
            if frame is not None and len(frame.columns) > 0:
                frame["Regime"] = product.regime
    return result


_TIER_ORDER = {"clean": 0, "corrected": 1, "interpret_with_care": 2}
_RELATIONSHIP_TABLES = ("relationships", "partial_relationships", "complete_relationships")


def _contamination_tiers(frame, tiers: Mapping[str, str]):
    """Each row's worst contamination tier among the sample and its called parents (4.22 QC A)."""
    def worst(row):
        names = [row.get(c) for c in ("Sample", "Parent1", "Parent2")]
        found = [tiers.get(str(n), "clean") for n in names if isinstance(n, str) and n]
        return max(found or ["clean"], key=_TIER_ORDER.__getitem__)

    return [worst(row) for row in frame.to_dict("records")]


def write_pedigree(
    output: str | Path,
    product: records.Pedigree,
    input_ids: Sequence[str] | None = None,
    *,
    map_work=None,
    reuse: frozenset[str] = frozenset(),
    contamination: Mapping[str, str] | None = None,
) -> list[Path]:
    """Write every published table of ``product.views`` and the run summary; returns the paths written.
    ``input_ids``: the run's input sample order (the store manifest's, evidence.sample_order.store_input_order);
    per-sample tables list their rows in it (the records keep the canonical order). ``contamination``: each sample's
    contamination tier (quality/contamination.csv); the relationship tables mark every call by the worst tier among
    the sample and its called parents (4.22 QC A)."""
    from .tables import frame_in_input_order

    streamed = frozenset({"second_parent_sets.csv"}) if product.views.budget_assessment else frozenset()
    frames = render(
        product.views, product.sample_ids, contamination=contamination, skip_collections=True, input_ids=input_ids,
        reuse=reuse | streamed,
    )
    directory = Path(output) / "pedigree"
    items_path = directory / "cell_items.csv"
    items_path.parent.mkdir(parents=True, exist_ok=True)
    if "cell_items.csv" in reuse:
        # Only the counts are needed in a missing table. Its variable-length
        # cells already have a separately published side table.
        for table, columns in COLLECTION_COLUMNS.items():
            frame = frames.get(table)
            if frame is not None and not frame.empty:
                rows = getattr(product.views, table)
                for column in columns:
                    attr = snake(column)
                    frame[column] = [len(getattr(row, attr)) for row in rows]
    else:
        with atomic_path(items_path) as temporary, temporary.open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(CELL_ITEM_COLUMNS)
            # Render the identical leading fields once per collection. JSON payloads
            # are ASCII strings or lists of strings. Only [] needs no CSV quoting.
            buffer = io.StringIO(newline="")
            prefix_writer = csv.writer(buffer, lineterminator="\n")
            for prefix, values in _collection_groups(frames, product.views, product.sample_ids, input_ids):
                buffer.seek(0)
                buffer.truncate()
                prefix_writer.writerow(prefix)
                stem = buffer.getvalue()[:-1] + ","
                for ordinal, value in enumerate(values):
                    cell = value if value == "[]" else '"' + value.replace('"', '""') + '"'
                    handle.write(f"{stem}{ordinal},{cell}\n")

    def write_table(name):
        if f"{name}.csv" in reuse:
            return directory / f"{name}.csv"
        if name == "second_parent_sets":
            from .tables import write_text_table

            rows = _set_rows(product.views.second_parent_sets, product.sample_ids, input_ids)
            columns = COLUMNS[name]
            if product.views.regime != "standard":
                columns = [*columns, "Regime"]
                rows = ((*row, product.views.regime) for row in rows)
            return write_text_table(directory / f"{name}.csv", columns, rows)
        frame = frames[name]
        if name != "undirected_pairs":
            frame = frame_in_input_order(frame, input_ids)
        return write_frame(directory / f"{name}.csv", frame)

    names = [
        field.name for field in fields(product.views)
        if field.name in COLUMNS and (frames.get(field.name) is not None or f"{field.name}.csv" in reuse | streamed)
    ]
    written = list(map(write_table, names)) if map_work is None else map_work(write_table, names)
    written.append(items_path)
    if "summary.json" in reuse:
        return [*written, directory / "summary.json"]
    written.append(
        write_json(
            directory / "summary.json",
            dict(
                regime=product.regime,
                **({"release": {
                    "error_budget": product.views.budget_assessment[0].release_error_budget,
                    "second_parent_sets": len(product.second_parent_sets),
                    "undirected_pairs": len(product.undirected_pairs),
                    "interpretation": (
                        "Model estimate of the error for the released statement. Calibration depends on the simulated "
                        "crosses and observations. A partial statement names one parent with total count 1 to 2. "
                        "The set score can only be discounted by sensitivity to hidden relatives. A named child can "
                        "soften the penalty without any independence assumption. The empirical curve yields an error "
                        "allowance, not an individual posterior. A second_set statement confirms two observed parents. "
                        "Only the anchor is individually "
                        "identified. The other belongs to the reported set. Its risk covers the whole statement. "
                        "An unresolved count makes no count claim. An undirected pair reports a parent-child "
                        "relationship without selecting a parent. It contributes no phase edge. "
                        "Length and map diagnostics do not decide release. "
                        "Risk columns are model allowances, including one for unavailable candidates. They are "
                        "not normalized probabilities. Competing kinship paths can increase risk or withdraw a "
                        "dependent answer whose supporting edge lost its direction. A small risk alone is insufficient."
                    ),
                }} if product.views.budget_assessment else {}),
                informative_contigs=list(product.informative_contigs),
                omitted=dict(product.omitted),
                reach=record_mapping(product.reach),
                eligibility=record_mapping(product.eligibility),
            ),
        )
    )
    return written


# Published report column schemas.
SECOND_PARENT_SETS_COLUMNS = ("Sample", "Anchor", "Candidate", "SetSize", "SetRisk")
"""One row per candidate in a calibrated second-parent set, in canonical sample order within each set.

    Sample: sample receiving the joint answer (text).
    Anchor: individually supported observed parent (text).
    Candidate: possible other observed parent, one of the mutually exclusive alternatives (text).
    SetSize: total number of alternatives for this sample (count).
    SetRisk: model allowance on the entire assertion, the same on every member row (fraction).
"""

BUDGET_ASSESSMENT_COLUMNS = (
    "Sample", "Assertion", "ReleaseErrorBudget", "EstimatedError",
    "PairRisk", "ZeroRisk", "SingleRisk", "PartialRisk", "SetSize", "SetRisk",
)
"""Columns in published order.

    Sample: sample identifier (text).
    Assertion: pair, zero, single, partial, second_set or unresolved (text).
    ReleaseErrorBudget: maximum allowed model estimate for an issued statement (fraction).
    EstimatedError: model estimate for the issued statement, blank for unresolved (fraction).
    PairRisk: model allowance for the two-parent statement, one for unavailable (fraction).
    ZeroRisk: model allowance for the absence statement, one for unavailable (fraction).
    SingleRisk: model allowance for one named parent with no second observed parent, one for unavailable (fraction).
    PartialRisk: model allowance for a supported individual without an exact count, one for unavailable (fraction).
    SetSize: number of alternatives for the second parent in a second_set answer and zero otherwise (count).
    SetRisk: error allowance on the joint second_set answer, empty otherwise (fraction).
"""

RELATIONSHIPS_COLUMNS = (
    "Sample",
    "Parent1",
    "Parent2",
    "ParentState",
    "ObservedParentCount",
    "InferenceStatus",
    "ReleaseEvidence",
    "RelationshipBasis",
    "ContaminationTier",
)
"""Columns in published order.

    Sample: sample identifier (text).
    Parent1: first parent identifier, blank if this view releases no identity for that slot (text).
    Parent2: second parent identifier, blank if this view releases no identity for that slot (text).
    ParentState: released M0/M1/M2 state label (text).
    ObservedParentCount: released sequenced-parent count; unresolved values remain NaN (1).
    InferenceStatus: inference status (1).
    ReleaseEvidence: release evidence (1).
    RelationshipBasis: prepared_paintings for the observed-parent decision (text).
    ContaminationTier: worst contamination tier among the sample and its called parents: clean, corrected or
        interpret_with_care, as in quality/contamination.csv (text).
"""

PARTIAL_RELATIONSHIPS_COLUMNS = (
    "Sample",
    "Parent1",
    "Parent2",
    "ParentState",
    "ObservedParentCount",
    "InferenceStatus",
    "Parent1Supported",
    "Parent2Supported",
    "ExactConfigurationResolved",
    "ObservedParentCountMinimum",
    "ObservedParentCountMaximum",
    "ReleaseEvidence",
    "RelationshipBasis",
    "ContaminationTier",
)
"""Columns in published order.

    Sample: sample identifier (text).
    Parent1: first parent identifier, blank if this view releases no identity for that slot (text).
    Parent2: second parent identifier, blank if this view releases no identity for that slot (text).
    ParentState: released M0/M1/M2 state label (text).
    ObservedParentCount: released sequenced-parent count; unresolved values remain NaN (1).
    InferenceStatus: inference status (1).
    Parent1Supported: parent1 supported (1).
    Parent2Supported: parent2 supported (1).
    ExactConfigurationResolved: exact configuration resolved (1).
    ObservedParentCountMinimum: observed parent count minimum (1).
    ObservedParentCountMaximum: observed parent count maximum (1).
    ReleaseEvidence: release evidence (1).
    RelationshipBasis: prepared_paintings for the observed-parent decision (text).
    ContaminationTier: worst contamination tier among the sample and its called parents: clean, corrected or
        interpret_with_care, as in quality/contamination.csv (text).
"""

COMPLETE_RELATIONSHIPS_COLUMNS = (
    "Sample",
    "Parent1",
    "Parent2",
    "ParentState",
    "ObservedParentCount",
    "InferenceStatus",
    "ContaminationTier",
)
"""Columns in published order.

    Sample: sample identifier (text).
    Parent1: first parent identifier, blank if this view releases no identity for that slot (text).
    Parent2: second parent identifier, blank if this view releases no identity for that slot (text).
    ParentState: released M0/M1/M2 state label (text).
    ObservedParentCount: released sequenced-parent count; unresolved values remain NaN (1).
    InferenceStatus: inference status (1).
    ContaminationTier: worst contamination tier among the sample and its called parents: clean, corrected or
        interpret_with_care, as in quality/contamination.csv (text).
"""

CANDIDATE_SETS_COLUMNS = (
    "Sample",
    "ParentState",
    "ObservedParentCount",
    "Parent1",
    "Parent2",
    "Parent1Candidates",
    "Parent2Candidates",
    "ConfigurationCandidates",
    "ExactConfigurationResolved",
    "InferenceStatus",
    "Parent1Supported",
    "Parent2Supported",
    "ObservedParentCountMinimum",
    "ObservedParentCountMaximum",
    "FinalStateCall",
    "ReleaseEvidence",
)
"""Columns in published order.

    Sample: sample identifier (text).
    ParentState: released M0/M1/M2 state label (text).
    ObservedParentCount: released sequenced-parent count; unresolved values remain NaN (1).
    Parent1: first parent identifier, blank if this view releases no identity for that slot (text).
    Parent2: second parent identifier, blank if this view releases no identity for that slot (text).
    Parent1Candidates: number of ordered items in pedigree/cell_items.csv (count).
    Parent2Candidates: number of ordered items in pedigree/cell_items.csv (count).
    ConfigurationCandidates: number of ordered items in pedigree/cell_items.csv (count).
    ExactConfigurationResolved: exact configuration resolved (1).
    InferenceStatus: inference status (1).
    Parent1Supported: parent1 supported (1).
    Parent2Supported: parent2 supported (1).
    ObservedParentCountMinimum: observed parent count minimum (1).
    ObservedParentCountMaximum: observed parent count maximum (1).
    FinalStateCall: final state call (1).
    ReleaseEvidence: release evidence (1).
"""

PARENT_STATE_CALLS_COLUMNS = (
    "Sample",
    "SelectedParentState",
    "LocalWinnerParentState",
    "ObservedParentCount",
    "LocalObservedParentCount",
    "InferenceStatus",
    "DAGDisplaced",
    "GraphConflict",
    "OrderRestricted",
    "GraphDirectionResolvedAlternative",
    "SelectedParentRoleProbability",
    "ReleasedStateCall",
    "FinalStateCall",
    "ReleaseEvidence",
)
"""Columns in published order.

    Sample: sample identifier (text).
    SelectedParentState: selected M0/M1/M2 state label (text).
    LocalWinnerParentState: local winning M0/M1/M2 state label (text).
    ObservedParentCount: released sequenced-parent count; unresolved values remain NaN (1).
    LocalObservedParentCount: local observed parent count (1).
    InferenceStatus: inference status (1).
    DAGDisplaced: dag displaced (1).
    GraphConflict: graph conflict (1).
    OrderRestricted: the joint read restricted this child to the consensus birth order (1).
    GraphDirectionResolvedAlternative: graph direction resolved alternative (1).
    SelectedParentRoleProbability: selected parent role probability (1).
    ReleasedStateCall: released state call (1).
    FinalStateCall: final state call (1).
    ReleaseEvidence: release evidence (1).
"""

SEARCH_DIAGNOSTICS_COLUMNS = (
    "Sample",
    "EligibleParents",
    "ScoredM2Pairs",
    "M2PanelParents",
    "ScreenBoundaryRank",
    "ScreenBoundaryGap",
    "OmittedParentCount",
    "StrongestOmittedParent",
    "Parent1ScreenRank",
    "Parent2ScreenRank",
    "SelectedParentAtScreenBoundary",
    "M2PanelCapped",
)
"""Columns in published order.

    Sample: sample identifier (text).
    EligibleParents: eligible parents (1).
    ScoredM2Pairs: scored m2 pairs (1).
    M2PanelParents: m2 panel parents (1).
    ScreenBoundaryRank: screen boundary rank (1).
    ScreenBoundaryGap: screen boundary gap (nats).
    OmittedParentCount: omitted parent count (1).
    StrongestOmittedParent: strongest omitted parent (1).
    Parent1ScreenRank: parent1 screen rank (1).
    Parent2ScreenRank: parent2 screen rank (1).
    SelectedParentAtScreenBoundary: selected parent at screen boundary (1).
    M2PanelCapped: the number of donors overlapping the child exceeded the parent panel cap (1).
"""

CHROMOSOME_SUMMARY_COLUMNS = (
    "Contig", "ComponentCount", "ScoredComponentCount", "InformativeMarkers", "OmittedReason", "ConfiguredMorgans",
)
"""Columns in published order.

    Contig: contig identifier (text).
    ComponentCount: component count (1).
    ScoredComponentCount: scored component count (1).
    InformativeMarkers: informative markers (1).
    OmittedReason: omitted reason (1).
    ConfiguredMorgans: working-map length of [0, the contig's last evidence position], fixed before any genotype is
        read; a description of the contig, not a weight in the budgeted decision (Morgans).
"""

PARENT_SLOT_COLUMNS = ("ParentSlotBasis",)
"""Columns in published order.

    ParentSlotBasis: recorded unordered-parent orientation basis; no sex inference (text).
"""

# Keep render()'s record-facing view intact; only publication separates cohort-sized candidate sets.
COLLECTION_COLUMNS = {
    "candidate_sets": ("Parent1Candidates", "Parent2Candidates", "ConfigurationCandidates"),
}

CELL_ITEM_COLUMNS = ("source_table", "sample", "parent", "child", "column", "item", "value")
"""Columns in published order.

    source_table: parent pedigree table basename, without .csv (text).
    sample: parent row's sample key (text).
    parent: unused legacy parent key, empty (text).
    child: unused legacy child key, empty (text).
    column: original collection column in snake_case (text).
    item: zero-based item position in the original collection (1).
    value: JSON string or parent-configuration list of at most two sample names (text).
"""


def _json_values(values, quoted, configurations):
    for item in values:
        if not configurations:
            yield quoted[item]
        elif len(item) == 2:
            yield "[" + quoted[item[0]] + ", " + quoted[item[1]] + "]"
        else:
            yield "[" + ", ".join(quoted[i] for i in item) + "]"


def _collection_groups(frames, views, names, input_ids=None):
    """Stream candidate and configuration rows, replacing collections by their counts in place."""
    from ...core.columns import column_name

    for table, columns in COLLECTION_COLUMNS.items():
        frame = frames.get(table)
        if frame is None or frame.empty:
            continue
        rows = getattr(views, table)
        samples = frame["Sample"].tolist()
        order = list(range(len(rows)))
        if input_ids is not None:
            position = {name: index for index, name in enumerate(input_ids)}
            default_pos = len(position)
            order.sort(key=lambda i: position.get(samples[i], default_pos))
        # Candidates repeat across children and their configurations. Encode each sample
        # string once. Configuration arrays retain the default JSON comma-space separator.
        quoted = tuple(map(json.dumps, names))
        for column in columns:
            attr = snake(column)
            col_out = column_name(column)
            configurations = column == "ConfigurationCandidates"
            counts = [0] * len(rows)
            for index in order:
                values = getattr(rows[index], attr)
                counts[index] = len(values)
                if len(values):
                    prefix = (table, samples[index], None, None, col_out)
                    yield prefix, _json_values(values, quoted, configurations)
            frame[column] = counts


def separate_collections(frames, views, names, input_ids=None):
    """Replace cohort-sized cells by counts and return their ordered lossless items.

    Tuple cells use one JSON value per tuple element. Empty collections have count zero and no child rows.
    """
    return [
        dict(zip(CELL_ITEM_COLUMNS, (*prefix, ordinal, cell), strict=True))
        for prefix, values in _collection_groups(frames, views, names, input_ids)
        for ordinal, cell in enumerate(values)
    ]
