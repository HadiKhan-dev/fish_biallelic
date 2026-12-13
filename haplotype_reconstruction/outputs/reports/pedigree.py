"""Render typed pedigree views as published CSVs and summaries.

Owns OU15/PD25 names, tuple text, column order and missing-value text inference.
All selected rows, probabilities, guard transformations and support sets are pedigree
values. Method: docs/methods/pedigree.md.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

from ...contracts import pedigree as records
from .tables import record_mapping, write_frame, write_json, write_rows

__all__ = ["render", "write_pedigree", "COLUMNS"]

# Fixed published table schemas; report construction never reads expected data.
COLUMNS = {
    "budget_assessment": [
        "Sample", "Assertion", "ReleaseErrorBudget", "EstimatedError",
        "PairRisk", "ZeroRisk", "SingleRisk", "PartialRisk", "SetSize", "SetRisk",
    ],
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
    "diagnostics": [
        "Sample",
        "StructureChildEvaluable",
        "StructureSelectedRowExposureTestable",
        "StructureSelectedRowCXCompatible",
        "StructureParent1Coverage",
        "StructureParent2Coverage",
        "StructurePairExplainability",
        "StructureParent1DirectionProbability",
        "StructureParent2DirectionProbability",
        "BestM1Parent",
        "BestM1ConditionalIdentityMargin",
        "BestM2Parent1",
        "BestM2Parent2",
        "BestM2ConditionalIdentityMargin",
        "LocalParent1",
        "LocalParent2",
        "EligibleChild",
        "EligibleParentCount",
        "EligibleParentPairCount",
        "CompleteParent1",
        "CompleteParent2",
        "SelectedParentState",
        "LocalWinnerParentState",
        "ObservedParentCount",
        "LocalObservedParentCount",
        "Identifiable",
        "DAGDisplaced",
        "GraphConflict",
        "OrderRestricted",
        "GraphDirectionResolvedAlternative",
        "LocalParentRoleProbability",
        "SelectedParentRoleProbability",
        "RawAncestryJunctionCount",
        "CallableAncestryHaplotypeBinCount",
        "PaintedJunctionsPerMorgan",
        "AdjustedAncestryJunctionBurden",
        "AncestryPaintingCallabilityFraction",
        "InformativeUnitCount",
        "InformativeMorgans",
        "LocalStateBootstrapFraction",
        "LocalConfigurationBootstrapFraction",
        "GraphConfigurationBootstrapFraction",
        "SelectedGraphConfigurationBootstrapFraction",
        "SelectedGraphParent1BootstrapFraction",
        "SelectedGraphParent2BootstrapFraction",
        "Parent1BootstrapFraction",
        "Parent2BootstrapFraction",
        "LocalStateLOBOFraction",
        "LocalConfigurationLOBOFraction",
        "GraphConfigurationLOBOFraction",
        "SelectedGraphConfigurationLOBOFraction",
        "SelectedGraphParent1LOBOFraction",
        "SelectedGraphParent2LOBOFraction",
        "Parent1LOBOFraction",
        "Parent2LOBOFraction",
        "StateWinnerMargin",
        "ConditionalIdentityMargin",
        "UnconstrainedWinnerMargin",
        "SelectedAggregateUtility",
        "SelectedMinusUnconstrainedBest",
        "StateLogEvidence0",
        "StateLogEvidence1",
        "StateLogEvidence2",
        "StateSupport0",
        "StateSupport1",
        "StateSupport2",
        "ScoredCandidateCount2",
        "M2CandidateScreenIncomplete",
        "InferenceStatus",
        "ReleasedStateCall",
        "ReleasedExactConfiguration",
        "ReleasedExactPair",
        "ReleasedParent1",
        "ReleasedParent2",
        "ConfigurationSupportSet",
        "Parent1CandidateSet",
        "Parent2CandidateSet",
        "EvidenceConfigurationSet",
        "FinalStateCall",
        "ReleaseEvidence",
    ],
    "call_explanations": [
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
        "LocalWinnerParentState",
        "SelectedParentState",
        "LocalParent1",
        "LocalParent2",
        "GraphConflict",
        "StateWinnerMargin",
        "ConditionalIdentityMargin",
        "LocalStateBootstrapFraction",
        "LocalStateLOBOFraction",
        "EligibleM2Pairs",
        "ScoredM2Pairs",
        "IncompleteM2Search",
        "GraphChangedLocalConfiguration",
        "Interpretation",
        "FinalStateCall",
        "ReleaseEvidence",
    ],
    "alternative_explanations": [
        "Sample",
        "ParentState",
        "Parent1",
        "Parent2",
        "LocalWinner",
        "GraphWinner",
        "WithinStateRank",
        "GeneticLogEvidence",
        "StructuralStateLogEvidence",
        "StructuralIdentityEligible",
        "DirectionLogContribution",
        "BirthOrderLogContribution",
        "AdjustedStateLogEvidence",
        "AdjustedIdentityLogEvidence",
        "ParentStateLogPrior",
        "LogEligibleIdentityMultiplicity",
        "MarginalStateLogEvidence",
        "GraphDecisionUtility",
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
    "exclusion_evidence": ["Sample", "CandidateParent", "LogE", "ObservedSites"],
    "exclusion_diagnostics": [
        "Sample",
        "EligibleCandidates",
        "CompatibleCandidates",
        "SupportedReverseCandidates",
        "RemainingCandidates",
        "WeakestExclusionLogE",
        "ThresholdLogE",
        "CompleteCandidateEvidence",
        "Released",
        "ReleaseConditionalOnSupportedDirections",
    ],
    "evidence_summary": ["Contig", "InformativeMarkers", "MeanMinimumAncestryJunctions", "MeanCallableHaplotypeBins"],
    "chromosome_summary": ["Contig", "ComponentCount", "ScoredComponentCount", "InformativeMarkers", "OmittedReason",
                           "ConfiguredMorgans"],
    "block_summary": ["Contig", "Block", "Component", "FirstBin", "LastBin", "NominalIndex", "WorkingMorgans", "Bins",
                      "InformativeMarkers"],
    "relative_contrasts": [
        "Sample",
        "CandidateParent",
        "Views",
        "ProxyModel",
        "M1MinusSecondDegreeProxyNats",
        "M1MinusFullSibProxyNats",
        "UsableChromosomes",
        "NegativeChromosomesSecondDegree",
        "NegativeChromosomesFullSib",
        "MinChromosomeContrastSecondDegree",
    ],
    "sibling_guard": [
        "Parent",
        "Child",
        "Witnesses",
        "SetAside",
        "Against",
        "Supporting",
        "PairScore",
        "FamilyScore",
        "Score",
        "Call",
        "EvidenceCall",
        "WithdrawalIteration",
        "WithholdingBasis",
        "TransmissionCall",
        "TransmissionWitnesses",
        "TransmissionSegments",
        "TransmissionScore",
        "TransmissionAlternative",
    ],
}


# Empty row-dict frames have no header. Fixed-column frames retain their full header.
EMPTY_COLUMNS = {
    "relationships": ("ReleaseEvidence", "RelationshipBasis"),
    "partial_relationships": ("RelationshipBasis",),
    "complete_relationships": (),
    "candidate_sets": ("FinalStateCall", "ReleaseEvidence"),
    "diagnostics": ("PaintedJunctionsPerMorgan", "FinalStateCall", "ReleaseEvidence"),
    "call_explanations": ("FinalStateCall", "ReleaseEvidence"),
    "alternative_explanations": (),
    "search_diagnostics": (),
    "chromosome_summary": (),
}


def snake(name):
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)).lower()


REFERENCE_FIELDS = {
    "Sample",
    "Parent1",
    "Parent2",
    "CandidateParent",
    "BestM1Parent",
    "BestM2Parent1",
    "BestM2Parent2",
    "LocalParent1",
    "LocalParent2",
    "CompleteParent1",
    "CompleteParent2",
    "StrongestOmittedParent",
    "Parent",
    "Child",
}
STATE_FIELDS = {"ParentState", "SelectedParentState", "LocalWinnerParentState"}
SET_FIELDS = {
    "Parent1Candidates",
    "Parent2Candidates",
    "CompatibleCandidates",
    "SupportedReverseCandidates",
    "RemainingCandidates",
}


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
        return f"M{value}" if table == "alternative_explanations" else records.STATE_NAMES[int(value)]
    if column in SET_FIELDS:
        return tuple(names[i] for i in value)
    if column == "ConfigurationCandidates":
        return tuple(tuple(names[i] for i in configuration) for configuration in value)
    if column in {"Parent1CandidateSet", "Parent2CandidateSet"}:
        return "{" + ",".join(str(names[i]) for i in value) + "}"
    if column == "EvidenceConfigurationSet":
        return ";".join("+".join(str(names[i]) for i in configuration) for configuration in value)
    if column == "ConfigurationSupportSet":
        return ";".join(
            f"{records.STATE_NAMES[v.state]}:"
            + ("+".join(str(names[i]) for i in v.parents) if v.parents else "external+external")
            + f":{v.probability:.3f}"
            for v in value
        )
    if column == "DroppedMembers":
        return ";".join(f"{names[i]}:{reason}" for i, reason in value)
    return value


def _count_row(value, names):
    row = dict(
        Sample=names[value.child],
        EligibleCandidates=value.eligible_candidates,
        CompatibleCandidates=tuple(names[i] for i in value.compatible),
        SupportedReverseCandidates=tuple(names[i] for i in value.reverse),
        RemainingCandidates=tuple(names[i] for i in value.remaining),
        WeakestExclusionLogE=value.weakest_log_e,
        ThresholdLogE=value.threshold_log_e,
        CompleteCandidateEvidence=value.complete_evidence,
        Released=value.released,
        ReleaseConditionalOnSupportedDirections=value.uses_supported_directions,
    )
    if value.weakest_exact is not None:
        row.update(
            WeakestExclusionLogELower=value.weakest_lower,
            WeakestExclusionLogEUpper=value.weakest_upper,
            WeakestExclusionLogEExact=value.weakest_exact,
        )
    return row


def _exclusion_frame(view: records.ExclusionEvidenceView, names: Sequence[str], intervals: bool) -> pd.DataFrame:
    """The exclusion evidence table, column by column from its columnar view (same columns and dtypes as row-wise:
    names as text, LogE and the interval floats as float64, ObservedSites int64, flags bool)."""
    table = "exclusion_evidence"
    columns: dict[str, object] = dict(
        Sample=[_value("Sample", i, names, table) for i in view.sample.tolist()],
        CandidateParent=[_value("CandidateParent", i, names, table) for i in view.candidate_parent.tolist()],
        LogE=np.asarray(view.log_e, dtype=np.float64),
        ObservedSites=np.asarray(view.observed_sites, dtype=np.int64),
    )
    if view.certifiable is not None:
        columns["Certifiable"] = np.asarray(view.certifiable, dtype=np.bool_)
    if intervals:
        columns.update(
            LogELower=np.asarray(view.log_e_lower, dtype=np.float64),
            LogEUpper=np.asarray(view.log_e_upper, dtype=np.float64),
            LogEExact=np.asarray(view.log_e_exact, dtype=np.bool_),
        )
    return pd.DataFrame(columns)


def render(
    product: records.PedigreeViews, names: Sequence[str], *, painted_junctions_per_morgan: np.ndarray | None = None
) -> dict[str, pd.DataFrame | None]:
    """Render numeric rows and text only; never choose or recompute a scientific value."""
    result = {}
    for table, fixed_columns in COLUMNS.items():
        if table in ("budget_assessment", "second_parent_sets") and not product.budget_assessment:
            continue
        if table == "block_summary" and product.regime == "standard" and not product.block_summary:
            continue  # supplied unit scores without pieces (every stacked run lists its pieces)
        values = getattr(product, table)
        columns = list(fixed_columns)
        if table in EMPTY_COLUMNS and not values:
            result[table] = pd.DataFrame(columns=list(EMPTY_COLUMNS[table]))
            continue
        if table == "second_parent_sets":
            # The same joint risk repeats on each member row. Each candidate is an alternative to the others.
            result[table] = pd.DataFrame(
                [(names[g.sample], names[g.anchor], names[j], len(g.candidates), g.set_risk)
                 for g in values for j in g.candidates], columns=columns
            )
            continue
        if table == "relative_contrasts":
            if values is None:
                result[table] = None
                continue
            result[table] = pd.DataFrame(
                [
                    dict(
                        Sample=names[int(c)],
                        CandidateParent=names[int(p)],
                        Views=";".join(values.views[i]),
                        ProxyModel="relative-proxy-v1",
                        M1MinusSecondDegreeProxyNats=values.second_degree[i],
                        M1MinusFullSibProxyNats=values.full_sib[i],
                        UsableChromosomes=int(values.usable_chromosomes[i]),
                        NegativeChromosomesSecondDegree=int(values.negative_second[i]),
                        NegativeChromosomesFullSib=int(values.negative_full[i]),
                        MinChromosomeContrastSecondDegree=values.minimum_second[i],
                    )
                    for i, (c, p) in enumerate(values.pairs)
                ],
                columns=columns,
            )
            continue
        if table == "sibling_guard":
            if values is None:
                result[table] = None
                continue
            guard = values
            values = guard.rows
        if table == "exclusion_evidence":
            result[table] = _exclusion_frame(values, names, product.exclusion_intervals)
            continue
        if table == "exclusion_diagnostics":
            if product.exclusion_intervals:
                columns += ["WeakestExclusionLogELower", "WeakestExclusionLogEUpper", "WeakestExclusionLogEExact"]
            result[table] = pd.DataFrame([_count_row(v, names) for v in values], columns=columns)
            continue
        oriented = table in (
            "relationships",
            "partial_relationships",
            "complete_relationships",
            "candidate_sets",
        )
        if oriented and values and values[0].parent_slot_basis is not None:
            columns.insert(columns.index("Parent2") + 1, "ParentSlotBasis")
        result[table] = pd.DataFrame(
            [{c: _value(c, getattr(v, snake(c)), names, table) for c in columns
              if c != "PaintedJunctionsPerMorgan"} for v in values], columns=columns
        )
        if table == "diagnostics" and painted_junctions_per_morgan is not None:
            result[table]["PaintedJunctionsPerMorgan"] = [painted_junctions_per_morgan[v.sample] for v in values]
        if oriented:
            for slot, column in enumerate(("Parent1", "Parent2")):
                if any(v.parents_before_guard is not None and v.parents_before_guard[slot] >= 0 for v in values):
                    result[table][column] = pd.Series(result[table][column].tolist(), dtype="str")
        if oriented and "ParentSlotBasis" in columns:
            # Swapped names and bases use explicit object dtype.
            result[table]["ParentSlotBasis"] = pd.Series([v.parent_slot_basis for v in values], dtype=object)
        if table == "sibling_guard":
            if not values:
                # Assign empty lists after constructing the frame to preserve column dtypes.
                for column in ("WithdrawalIteration", "WithholdingBasis", "TransmissionWitnesses",
                               "TransmissionSegments", "TransmissionScore"):
                    result[table][column] = np.empty(0, dtype=np.float64)
            result[table].attrs.update(
                cleaning_iterations=guard.cleaning_iterations,
                cleaning_converged=guard.cleaning_converged,
                cleaning_iteration_bound=guard.cleaning_iteration_bound,
            )
    if product.regime != "standard":
        for frame in result.values():
            if frame is not None:
                frame["Regime"] = product.regime
    return result


# Summary insertion order: chromosome details precede the released count.
# Record field layout is a storage contract, separate from JSON key order.
EXCLUSION_SUMMARY_FIELDS = (
    "model",
    "alpha",
    "unresolved_rate_samples",
    "conditional_on_supported_edge_directions",
    "candidate_dyads",
    "contigs",
    "status",
    "chromosomes",
    "score_note",
    "released",
)


_PAINTED_JUNCTION_DEFINITION = (
    "Minimum painted founder switches summed over scored chromosomes, divided by twice the callable painted "
    "working-map length: sum(junctions) / (2 * sum(working_morgans * callable_bins / (2 * total_bins))) "
    "(zero per contig/unit when total_bins is zero). "
    "Junctions per homologue per Morgan of the configured map; NaN at zero denominator. "
    "Reported only, never used in a gate or decision; scales inversely with configured map length."
)


def _painted_junction_rates(scores: records.GenomeScores) -> np.ndarray:
    """Report-only switches per homologue per Morgan of callable painting on the working map, per contig from the
    pieces (a unit may straddle contigs)."""
    if getattr(scores, "contig_working_morgans", None) is not None:
        assert scores.contig_callable_bins is not None and scores.contig_total_bins is not None
        length = np.asarray(scores.contig_working_morgans, dtype=np.float64)
        callable_bins = np.asarray(scores.contig_callable_bins, dtype=np.float64)
        bins = np.asarray(scores.contig_total_bins, dtype=np.float64)
    else:
        length = np.asarray(scores.working_morgans, dtype=np.float64)
        callable_bins = np.asarray(scores.callable_bins, dtype=np.float64)
        bins = np.asarray(scores.total_bins, dtype=np.float64)
    numerator = length[:, None] * callable_bins
    denominator = 2.0 * bins[:, None]
    callable_morgans = np.sum(
        np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=np.float64), where=denominator > 0.0),
        axis=0,
    )
    return np.divide(
        scores.junctions.sum(axis=0), 2.0 * callable_morgans,
        out=np.full(len(scores.sample_ids), np.nan), where=callable_morgans > 0,
    )


def _painted_junction_summary(rates: np.ndarray) -> dict[str, float | str]:
    available = rates[~np.isnan(rates)]
    return dict(
        median=float(np.median(available)) if len(available) else float("nan"),
        minimum=float(np.min(available)) if len(available) else float("nan"),
        maximum=float(np.max(available)) if len(available) else float("nan"),
        definition=_PAINTED_JUNCTION_DEFINITION,
    )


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
    output: str | Path, product: records.Pedigree, input_ids: Sequence[str] | None = None, *, map_work=None,
    contamination: Mapping[str, str] | None = None,
) -> list[Path]:
    """Write every table of ``product.views``, the run summary; returns the paths written.
    ``input_ids``: the run's input sample order (the store manifest's, evidence.sample_order.store_input_order);
    per-sample tables list their rows in it (the records keep the canonical order). ``contamination``: each sample's
    contamination tier (quality/contamination.csv); the relationship tables mark every call by the worst tier among
    the sample and its called parents (4.22 QC A)."""
    from .tables import frame_in_input_order

    rates = (np.full(len(product.sample_ids), np.nan) if product.retained is None
             else _painted_junction_rates(product.retained.decision.scores))
    frames = render(product.views, product.sample_ids, painted_junctions_per_morgan=rates)
    if contamination is not None:
        for name in _RELATIONSHIP_TABLES:
            if frames.get(name) is not None:
                frames[name]["ContaminationTier"] = _contamination_tiers(frames[name], contamination)
    exclusion = record_mapping(product.exclusion)
    certifiable = product.views.exclusion_evidence.certifiable
    if certifiable is not None and not np.all(certifiable):
        exclusion["score_note"] = "working score: cannot certify under detected read sharing."
    directory = Path(output) / "pedigree"
    items = separate_collections(frames, product.views, product.sample_ids, input_ids)

    def write_table(name):
        return write_frame(directory / f"{name}.csv", frame_in_input_order(frames[name], input_ids))

    names = [field.name for field in fields(product.views) if field.name in frames and frames[field.name] is not None]
    written = list(map(write_table, names)) if map_work is None else map_work(write_table, names)
    written.append(write_rows(directory / "cell_items.csv", items, columns=CELL_ITEM_COLUMNS))
    written.append(
        write_json(
            directory / "summary.json",
            dict(
                regime=product.regime,
                **({"release": {
                    "error_budget": product.views.budget_assessment[0].release_error_budget,
                    "second_parent_sets": len(product.second_parent_sets),
                    "interpretation": (
                        "Model estimate of the error for the released statement. Calibration depends on the simulated "
                        "crosses and observations. A partial statement names one parent with total count 1 to 2. "
                        "The set score can only be discounted by sensitivity to hidden relatives. A named child can "
                        "soften the penalty without any independence assumption. The empirical curve yields an error "
                        "allowance, not an individual posterior. A second_set statement confirms two observed parents. "
                        "Only the anchor is individually "
                        "identified. The other belongs to the reported set. Its risk covers the whole statement. "
                        "An unresolved statement makes no claim. Length and map diagnostics do not decide release. "
                        "Risk columns are model allowances, including one for unavailable candidates. They are "
                        "not normalized probabilities. Competing kinship paths can increase risk or withdraw a "
                        "dependent answer whose supporting edge lost its direction. A small risk alone is insufficient."
                    ),
                }} if product.views.budget_assessment else {}),
                informative_contigs=list(product.informative_contigs),
                omitted=dict(product.omitted),
                reach=record_mapping(product.reach),
                birth_order=record_mapping(product.birth_order),
                exclusion={name: exclusion[name] for name in EXCLUSION_SUMMARY_FIELDS if name in exclusion},
                eligibility=record_mapping(product.eligibility),
                sibling_guard=record_mapping(product.guard_summary),
                painted_junctions_per_morgan=_painted_junction_summary(rates),
                material=None if product.material is None else record_mapping(product.material),
                map_scale=None if product.map_scale is None else record_mapping(product.map_scale),
                label_allowances=(None if product.label_allowances is None
                                  else record_mapping(product.label_allowances)),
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

# Row-dict tables use a headerless empty constructor; these constants do not
# impose columns on those tables. Scientific values remain upstream contract fields.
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
        interpret_with_care (quality/contamination.csv; 4.22) (text).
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
        interpret_with_care (quality/contamination.csv; 4.22) (text).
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
        interpret_with_care (quality/contamination.csv; 4.22) (text).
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

DIAGNOSTICS_COLUMNS = (
    "Sample",
    "StructureChildEvaluable",
    "StructureSelectedRowExposureTestable",
    "StructureSelectedRowCXCompatible",
    "StructureParent1Coverage",
    "StructureParent2Coverage",
    "StructurePairExplainability",
    "StructureParent1DirectionProbability",
    "StructureParent2DirectionProbability",
    "BestM1Parent",
    "BestM1ConditionalIdentityMargin",
    "BestM2Parent1",
    "BestM2Parent2",
    "BestM2ConditionalIdentityMargin",
    "LocalParent1",
    "LocalParent2",
    "EligibleChild",
    "EligibleParentCount",
    "EligibleParentPairCount",
    "CompleteParent1",
    "CompleteParent2",
    "SelectedParentState",
    "LocalWinnerParentState",
    "ObservedParentCount",
    "LocalObservedParentCount",
    "Identifiable",
    "DAGDisplaced",
    "GraphConflict",
    "OrderRestricted",
    "GraphDirectionResolvedAlternative",
    "LocalParentRoleProbability",
    "SelectedParentRoleProbability",
    "RawAncestryJunctionCount",
    "CallableAncestryHaplotypeBinCount",
    "PaintedJunctionsPerMorgan",
    "AdjustedAncestryJunctionBurden",
    "AncestryPaintingCallabilityFraction",
    "InformativeUnitCount",
    "InformativeMorgans",
    "LocalStateBootstrapFraction",
    "LocalConfigurationBootstrapFraction",
    "GraphConfigurationBootstrapFraction",
    "SelectedGraphConfigurationBootstrapFraction",
    "SelectedGraphParent1BootstrapFraction",
    "SelectedGraphParent2BootstrapFraction",
    "Parent1BootstrapFraction",
    "Parent2BootstrapFraction",
    "LocalStateLOBOFraction",
    "LocalConfigurationLOBOFraction",
    "GraphConfigurationLOBOFraction",
    "SelectedGraphConfigurationLOBOFraction",
    "SelectedGraphParent1LOBOFraction",
    "SelectedGraphParent2LOBOFraction",
    "Parent1LOBOFraction",
    "Parent2LOBOFraction",
    "StateWinnerMargin",
    "ConditionalIdentityMargin",
    "UnconstrainedWinnerMargin",
    "SelectedAggregateUtility",
    "SelectedMinusUnconstrainedBest",
    "StateLogEvidence0",
    "StateLogEvidence1",
    "StateLogEvidence2",
    "StateSupport0",
    "StateSupport1",
    "StateSupport2",
    "ScoredCandidateCount2",
    "M2CandidateScreenIncomplete",
    "InferenceStatus",
    "ReleasedStateCall",
    "ReleasedExactConfiguration",
    "ReleasedExactPair",
    "ReleasedParent1",
    "ReleasedParent2",
    "ConfigurationSupportSet",
    "Parent1CandidateSet",
    "Parent2CandidateSet",
    "EvidenceConfigurationSet",
    "FinalStateCall",
    "ReleaseEvidence",
)
"""Columns in published order.

    Sample: sample identifier (text).
    StructureChildEvaluable: structure child evaluable (1).
    StructureSelectedRowExposureTestable: structure selected row exposure testable (1).
    StructureSelectedRowCXCompatible: structure selected row cx compatible (1).
    StructureParent1Coverage: structure parent1 coverage (1).
    StructureParent2Coverage: structure parent2 coverage (1).
    StructurePairExplainability: structure pair explainability (1).
    StructureParent1DirectionProbability: structure parent1 direction probability (1).
    StructureParent2DirectionProbability: structure parent2 direction probability (1).
    BestM1Parent: best m1 parent (1).
    BestM1ConditionalIdentityMargin: best m1 conditional identity margin (nats).
    BestM2Parent1: best m2 parent1 (1).
    BestM2Parent2: best m2 parent2 (1).
    BestM2ConditionalIdentityMargin: best m2 conditional identity margin (nats).
    LocalParent1: local parent1 (1).
    LocalParent2: local parent2 (1).
    EligibleChild: eligible child (1).
    EligibleParentCount: eligible parent count (1).
    EligibleParentPairCount: eligible parent pair count (1).
    CompleteParent1: complete parent1 (1).
    CompleteParent2: complete parent2 (1).
    SelectedParentState: selected M0/M1/M2 state label (text).
    LocalWinnerParentState: local winning M0/M1/M2 state label (text).
    ObservedParentCount: released sequenced-parent count; unresolved values remain NaN (1).
    LocalObservedParentCount: local observed parent count (1).
    Identifiable: identifiable (1).
    DAGDisplaced: dag displaced (1).
    GraphConflict: graph conflict (1).
    OrderRestricted: the joint read restricted this child to the consensus birth order (1).
    GraphDirectionResolvedAlternative: graph direction resolved alternative (1).
    LocalParentRoleProbability: local parent role probability (1).
    SelectedParentRoleProbability: selected parent role probability (1).
    RawAncestryJunctionCount: raw ancestry junction count (1).
    CallableAncestryHaplotypeBinCount: callable bin count of the repaint's evidence-level release, not published (1).
        Callable bins: the repaint's evidence-level release (minimum_release_posterior), not the published
        painting's.
    PaintedJunctionsPerMorgan: painted founder switches per homologue per Morgan, evidence-level release (1/Morgan).
        Minimum painted founder switches per homologue per Morgan of callable painting on the configured working map
        (callable: the repaint's evidence-level release); missing for zero callable map length; reported only, never
        used in a decision.
    AdjustedAncestryJunctionBurden: adjusted ancestry junction burden (1).
    AncestryPaintingCallabilityFraction: callable fraction of the repaint's evidence-level release, not published (1).
        Callable bins: the repaint's evidence-level release (minimum_release_posterior), not the published
        painting's.
    InformativeUnitCount: material units (1-Morgan units of the working map) on which the child's own evidence picks a
        unique parent count (1).
    InformativeMorgans: working Morgans of those units; reported only (Morgans).
    LocalStateBootstrapFraction: local state bootstrap fraction (1).
    LocalConfigurationBootstrapFraction: local configuration bootstrap fraction (1).
    GraphConfigurationBootstrapFraction: graph configuration bootstrap fraction (1).
    SelectedGraphConfigurationBootstrapFraction: selected graph configuration bootstrap fraction (1).
    SelectedGraphParent1BootstrapFraction: selected graph parent1 bootstrap fraction (1).
    SelectedGraphParent2BootstrapFraction: selected graph parent2 bootstrap fraction (1).
    Parent1BootstrapFraction: parent1 bootstrap fraction (1).
    Parent2BootstrapFraction: parent2 bootstrap fraction (1).
    LocalStateLOBOFraction: local state leave-one-unit-out (LOBO) fraction (1).
    LocalConfigurationLOBOFraction: local configuration leave-one-unit-out (LOBO) fraction (1).
    GraphConfigurationLOBOFraction: graph configuration leave-one-unit-out (LOBO) fraction (1).
    SelectedGraphConfigurationLOBOFraction: selected graph configuration leave-one-unit-out (LOBO) fraction (1).
    SelectedGraphParent1LOBOFraction: selected graph parent1 leave-one-unit-out (LOBO) fraction (1).
    SelectedGraphParent2LOBOFraction: selected graph parent2 leave-one-unit-out (LOBO) fraction (1).
    Parent1LOBOFraction: parent1 leave-one-unit-out (LOBO) fraction (1).
    Parent2LOBOFraction: parent2 leave-one-unit-out (LOBO) fraction (1).
    StateWinnerMargin: state winner margin (nats).
    ConditionalIdentityMargin: conditional identity margin (nats).
    UnconstrainedWinnerMargin: unconstrained winner margin (nats).
    SelectedAggregateUtility: selected aggregate utility (nats).
    SelectedMinusUnconstrainedBest: selected minus unconstrained best (1).
    StateLogEvidence0: state log evidence0 (nats).
    StateLogEvidence1: state log evidence1 (nats).
    StateLogEvidence2: state log evidence2 (nats).
    StateSupport0: state support0 (1).
    StateSupport1: state support1 (1).
    StateSupport2: state support2 (1).
    ScoredCandidateCount2: scored candidate count2 (1).
    M2CandidateScreenIncomplete: m2 candidate screen incomplete (1).
    InferenceStatus: inference status (1).
    ReleasedStateCall: released state call (1).
    ReleasedExactConfiguration: released exact configuration (1).
    ReleasedExactPair: released exact pair (1).
    ReleasedParent1: released parent1 (1).
    ReleasedParent2: released parent2 (1).
    ConfigurationSupportSet: number of ordered items in pedigree/cell_items.csv (count).
    Parent1CandidateSet: number of ordered items in pedigree/cell_items.csv (count).
    Parent2CandidateSet: number of ordered items in pedigree/cell_items.csv (count).
    EvidenceConfigurationSet: number of ordered items in pedigree/cell_items.csv (count).
    FinalStateCall: final state call (1).
    ReleaseEvidence: release evidence (1).
"""

CALL_EXPLANATIONS_COLUMNS = (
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
    "LocalWinnerParentState",
    "SelectedParentState",
    "LocalParent1",
    "LocalParent2",
    "GraphConflict",
    "StateWinnerMargin",
    "ConditionalIdentityMargin",
    "LocalStateBootstrapFraction",
    "LocalStateLOBOFraction",
    "EligibleM2Pairs",
    "ScoredM2Pairs",
    "IncompleteM2Search",
    "GraphChangedLocalConfiguration",
    "Interpretation",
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
    LocalWinnerParentState: local winning M0/M1/M2 state label (text).
    SelectedParentState: selected M0/M1/M2 state label (text).
    LocalParent1: local parent1 (1).
    LocalParent2: local parent2 (1).
    GraphConflict: graph conflict (1).
    StateWinnerMargin: state winner margin (nats).
    ConditionalIdentityMargin: conditional identity margin (nats).
    LocalStateBootstrapFraction: local state bootstrap fraction (1).
    LocalStateLOBOFraction: local state leave-one-unit-out (LOBO) fraction (1).
    EligibleM2Pairs: eligible m2 pairs (1).
    ScoredM2Pairs: scored m2 pairs (1).
    IncompleteM2Search: incomplete m2 search (1).
    GraphChangedLocalConfiguration: graph changed local configuration (1).
    Interpretation: interpretation (1).
    FinalStateCall: final state call (1).
    ReleaseEvidence: release evidence (1).
"""

ALTERNATIVE_EXPLANATIONS_COLUMNS = (
    "Sample",
    "ParentState",
    "Parent1",
    "Parent2",
    "LocalWinner",
    "GraphWinner",
    "WithinStateRank",
    "GeneticLogEvidence",
    "StructuralStateLogEvidence",
    "StructuralIdentityEligible",
    "DirectionLogContribution",
    "BirthOrderLogContribution",
    "AdjustedStateLogEvidence",
    "AdjustedIdentityLogEvidence",
    "ParentStateLogPrior",
    "LogEligibleIdentityMultiplicity",
    "MarginalStateLogEvidence",
    "GraphDecisionUtility",
)
"""Columns in published order.

    Sample: sample identifier (text).
    ParentState: released M0/M1/M2 state label (text).
    Parent1: first parent identifier, blank if this view releases no identity for that slot (text).
    Parent2: second parent identifier, blank if this view releases no identity for that slot (text).
    LocalWinner: local winner (1).
    GraphWinner: graph winner (1).
    WithinStateRank: within state rank (1).
    GeneticLogEvidence: genetic log evidence (nats).
    StructuralStateLogEvidence: structural state log evidence (nats).
    StructuralIdentityEligible: structural identity eligible (1).
    DirectionLogContribution: direction log contribution (nats).
    BirthOrderLogContribution: log P_hat + log multiplicity - input weight; includes normalizer, multiplicity (nats).
    AdjustedStateLogEvidence: adjusted state log evidence (nats).
    AdjustedIdentityLogEvidence: adjusted identity log evidence (nats).
    ParentStateLogPrior: parent state log prior (nats).
    LogEligibleIdentityMultiplicity: log eligible identity multiplicity (nats).
    MarginalStateLogEvidence: marginal state log evidence (nats).
    GraphDecisionUtility: graph decision utility (nats).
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
    M2PanelCapped: the child's admitted M2 pairs exceeded the per-child cap, so its panel is incomplete (1).
"""

EXCLUSION_EVIDENCE_COLUMNS = ("Sample", "CandidateParent", "LogE", "ObservedSites", "Certifiable")
"""Columns in published order.

    Sample: sample identifier (text).
    CandidateParent: candidate parent (1).
    LogE: scalar exclusion log score (nats).
    ObservedSites: observed sites (1).
    Certifiable: whether the score can certify exclusion (1).
"""

EXCLUSION_DIAGNOSTICS_COLUMNS = (
    "Sample",
    "EligibleCandidates",
    "CompatibleCandidates",
    "SupportedReverseCandidates",
    "RemainingCandidates",
    "WeakestExclusionLogE",
    "ThresholdLogE",
    "CompleteCandidateEvidence",
    "Released",
    "ReleaseConditionalOnSupportedDirections",
)
"""Columns in published order.

    Sample: sample identifier (text).
    EligibleCandidates: eligible candidates (count).
    CompatibleCandidates: number of ordered items in pedigree/cell_items.csv (count).
    SupportedReverseCandidates: number of ordered items in pedigree/cell_items.csv (count).
    RemainingCandidates: number of ordered items in pedigree/cell_items.csv (count).
    WeakestExclusionLogE: weakest exclusion log-evidence used for the released count (nats).
    ThresholdLogE: required exclusion log-evidence threshold (nats).
    CompleteCandidateEvidence: complete candidate evidence (1).
    Released: released (1).
    ReleaseConditionalOnSupportedDirections: release conditional on supported directions (1).
"""

EVIDENCE_SUMMARY_COLUMNS = ("Contig", "InformativeMarkers", "MeanMinimumAncestryJunctions", "MeanCallableHaplotypeBins")
"""Columns in published order.

    Contig: contig identifier (text).
    InformativeMarkers: informative markers (1).
    MeanMinimumAncestryJunctions: mean minimum ancestry junctions, repaint's evidence-level release (painting bins).
    MeanCallableHaplotypeBins: mean callable haplotype bins (1).
"""

CHROMOSOME_SUMMARY_COLUMNS = (
    "Contig", "ComponentCount", "ScoredComponentCount", "InformativeMarkers", "OmittedReason", "ConfiguredMorgans"
)
"""Columns in published order.

    Contig: contig identifier (text).
    ComponentCount: component count (1).
    ScoredComponentCount: scored component count (1).
    InformativeMarkers: informative markers (1).
    OmittedReason: omitted reason (1).
    ConfiguredMorgans: configured working-map Morgans of [0, the contig's last evidence position]: its fixed weight in
        the Mendelian exclusion e-value (Morgans).
"""

RELATIVE_CONTRASTS_COLUMNS = (
    "Sample",
    "CandidateParent",
    "Views",
    "ProxyModel",
    "M1MinusSecondDegreeProxyNats",
    "M1MinusFullSibProxyNats",
    "UsableChromosomes",
    "NegativeChromosomesSecondDegree",
    "NegativeChromosomesFullSib",
    "MinChromosomeContrastSecondDegree",
)
"""Columns in published order.

    Sample: sample identifier (text).
    CandidateParent: candidate parent (1).
    Views: views (1).
    ProxyModel: proxy model (1).
    M1MinusSecondDegreeProxyNats: m1 minus second degree proxy nats (nats).
    M1MinusFullSibProxyNats: m1 minus full sib proxy nats (nats).
    UsableChromosomes: usable chromosomes (1).
    NegativeChromosomesSecondDegree: negative chromosomes second degree (1).
    NegativeChromosomesFullSib: negative chromosomes full sib (1).
    MinChromosomeContrastSecondDegree: min chromosome contrast second degree (1).
"""

SIBLING_GUARD_COLUMNS = (
    "Parent",
    "Child",
    "Witnesses",
    "SetAside",
    "Against",
    "Supporting",
    "PairScore",
    "FamilyScore",
    "Score",
    "Call",
    "EvidenceCall",
    "WithdrawalIteration",
    "WithholdingBasis",
    "TransmissionCall",
    "TransmissionWitnesses",
    "TransmissionSegments",
    "TransmissionScore",
    "TransmissionAlternative",
)
"""Columns in published order.

    Parent: proposed sequenced parent identifier (text).
    Child: child identifier (text).
    Witnesses: final family members after linked cleaning, excluding child and proposed parent (count).
    SetAside: witnesses at their prior-odds price under both hypotheses (count).
    Against: witnesses contributing less than minus one nat (count).
    Supporting: witnesses contributing more than one nat (count).
    PairScore: feasible minus best four-process pair log likelihood (nats).
    FamilyScore: sum of priced witness contributions (nats).
    Score: pair plus family score Lambda (nats).
    Call: withheld, kept or untested; withdrawals are irreversible (text).
    EvidenceCall: call under final retained-edge premises (text).
    WithdrawalIteration: first withdrawal pass, zero when retained (count).
    WithholdingBasis: pair, family, transmission (PD29) or none; first-withdrawal basis is retained (text).
    TransmissionCall: PD29 family transmission vote on guard-retained edges: kept, withheld or untested (fewer than
        two witnesses); empty on edges the relationship guard withheld (text).
    TransmissionWitnesses: witnesses retained for the PD29 test, after its cap (count).
    TransmissionSegments: scored 1-Morgan component segments (count).
    TransmissionScore: PD29 robust statistic, sum of capped segment log odds of PAR against the alternative; empty
        when untested (nats).
    TransmissionAlternative: REL (one more full sib) or UNR (not in the family), the better alternative (text).
"""

EXCLUSION_INTERVAL_COLUMNS = ("LogELower", "LogEUpper", "LogEExact")
"""Columns in published order.

    LogELower: lower exclusion log-evidence bound (nats).
    LogEUpper: upper exclusion log-evidence bound (nats).
    LogEExact: whether exclusion log-evidence is exact (1).
"""

COUNT_INTERVAL_COLUMNS = ("WeakestExclusionLogELower", "WeakestExclusionLogEUpper", "WeakestExclusionLogEExact")
"""Columns in published order.

    WeakestExclusionLogELower: weakest exclusion log e lower (nats).
    WeakestExclusionLogEUpper: weakest exclusion log e upper (nats).
    WeakestExclusionLogEExact: weakest exclusion log e exact (1).
"""

PARENT_SLOT_COLUMNS = ("ParentSlotBasis",)
"""Columns in published order.

    ParentSlotBasis: recorded unordered-parent orientation basis; no sex inference (text).
"""


# These sets grow with the cohort, including under diffuse support. Probability
# coverage is not a cardinality bound. Keep render()'s record-facing view intact;
# only publication separates the cells.
COLLECTION_COLUMNS = {
    "candidate_sets": ("Parent1Candidates", "Parent2Candidates", "ConfigurationCandidates"),
    "call_explanations": ("Parent1Candidates", "Parent2Candidates", "ConfigurationCandidates"),
    "diagnostics": (
        "ConfigurationSupportSet",
        "Parent1CandidateSet",
        "Parent2CandidateSet",
        "EvidenceConfigurationSet",
    ),
    "exclusion_diagnostics": ("CompatibleCandidates", "SupportedReverseCandidates", "RemainingCandidates"),
    "sibling_guard": (),
}

CELL_ITEM_COLUMNS = ("source_table", "sample", "parent", "child", "column", "item", "value")
"""Columns in published order.

    source_table: parent pedigree table basename, without .csv (text).
    sample: parent row's sample key; empty for sibling_guard (text).
    parent: sibling_guard parent key; empty for per-sample tables (text).
    child: sibling_guard child key; empty for per-sample tables (text).
    column: original collection column in snake_case (text).
    item: zero-based item position in the original collection (1).
    value: JSON string or parent-configuration list of at most two sample names (text).
"""


def separate_collections(frames, views, names, input_ids=None):
    """Replace cohort-sized cells by counts and return their ordered lossless items.

    Tuple cells use one JSON value per tuple element. The custom brace/semicolon
    cells use their original formatted item text, preserving rounding and names.
    Empty collections have count zero and no child rows.
    """
    from ...core.columns import column_name

    items = []
    exclusion_fields = {
        "CompatibleCandidates": "compatible",
        "SupportedReverseCandidates": "reverse",
        "RemainingCandidates": "remaining",
    }
    for table, columns in COLLECTION_COLUMNS.items():
        frame = frames[table]
        if frame is None or frame.empty:
            continue
        rows = getattr(views, table)
        if table == "sibling_guard":
            rows = rows.rows
        order = list(range(len(rows)))
        if input_ids is not None and table != "sibling_guard":
            position = {name: index for index, name in enumerate(input_ids)}
            order.sort(key=lambda i: position.get(frame.iloc[i]["Sample"], len(position)))
        for column in columns:
            counts = [0] * len(rows)
            for index in order:
                row = rows[index]
                field = exclusion_fields.get(column, snake(column))
                value = getattr(row, field)
                if column in SET_FIELDS or column == "ConfigurationCandidates":
                    values = _value(column, value, names, table)
                elif column in {"Parent1CandidateSet", "Parent2CandidateSet"}:
                    values = tuple(str(names[i]) for i in value)
                else:
                    # Each item has at most two parent names (support/configuration)
                    # or one sample/reason pair (the sibling guard).
                    values = tuple(_value(column, (item,), names, table) for item in value)
                counts[index] = len(values)
                keys = (
                    dict(sample=None, parent=frame.iloc[index]["Parent"], child=frame.iloc[index]["Child"])
                    if table == "sibling_guard"
                    else dict(sample=frame.iloc[index]["Sample"], parent=None, child=None)
                )
                for ordinal, item in enumerate(values):
                    items.append(
                        dict(
                            source_table=table,
                            **keys,
                            column=column_name(column),
                            item=ordinal,
                            value=json.dumps(item, sort_keys=True),
                        )
                    )
            frame[column] = counts
    return items


BLOCK_SUMMARY_COLUMNS = (
    "Contig", "Block", "Component", "FirstBin", "LastBin", "NominalIndex", "WorkingMorgans", "Bins",
    "InformativeMarkers",
)
"""Low-material block table, in decision order.

    Contig: original informative chromosome identifier (text).
    Block: zero-based block on the decision axis (1).
    Component: original painting component index (1).
    FirstBin: first bin in the original component, zero-based inclusive (1).
    LastBin: last bin in the original component, zero-based inclusive (1).
    NominalIndex: occupied one-Morgan grid index in its component (1).
    WorkingMorgans: configured map length assigned to the block, including its entering boundary (Morgans).
    Bins: scored painting bins in the block (1).
    InformativeMarkers: selected markers in the block (1).
"""
