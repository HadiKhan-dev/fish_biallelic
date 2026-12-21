"""Evaluate a simulation run's products against its known truth (`haplotypes evaluate RUN`).

Truth is used only here, after inference; nothing is fed back. Every product is read through its stage's records
API. Outputs, RUN/evaluation/:

  summary.json             seed, samples, pedigree counts, per-chromosome, phase-group and founder rows, totals, notes
  chromosomes.csv          per chromosome: genotype and released-phase counts (family phase, all samples) and map
                           (recombination) counts
  phase_groups.csv         per chromosome and parent group (all, parents0/1/2: released pedigree edges into the
                           sample): genotype and released-phase counts (evaluation.metrics)
  founders.csv             per chromosome and founder stage: panel-vs-truth counts
  founder_components.csv   per component (or block) of every founder stage
  founder_matches.csv      the one-to-one row-to-founder matches behind founder_components

``plan_evaluation`` declares per-contig tasks, ``collect`` combines their results, and
``write_evaluation(D, ...)`` publishes these files to D. Reading the run does not modify it.

Founder stages (pipeline order, the stage vocabulary): discovery blocks, the three local-selection rounds, the
final assembly's levels 1-4, founder refinement (the final assembly product), painting (relabelled panels) and
founder refit. ``available`` evaluates the latest founder product of each contig plus whatever downstream
products exist; ``all`` every founder product present; explicit stages require their products.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts.pedigree import ParentEdges, PedigreeCalls, SecondParentSet, UndirectedParentChild
from ..contracts.recombination import Recombination
from ..core.errors import InputError
from ..core.files import atomic_path
from ..core.positions import insertion_indices
from ..results.panels import EVALUATION_STAGES, FOUNDER_STAGES, StagePanel
from ..simulation.truth import ContigTruth, PedigreeTable, TruthCrossovers
from .metrics import SAMPLE_COLUMNS
from .parameters import PHASE_METRIC
from .tasks import ChromosomeEvaluation, ChromosomeInput, EvaluationReader, EvaluationTask, MetricRow, PhaseArrays

# Released-phase counts (evaluation.metrics): summed over samples per chromosome (all samples) and
# per parent group; the N50 columns and phased_share are derived from them.
PHASE_COLUMNS = SAMPLE_COLUMNS

# Parent groups: the number of released pedigree edges into the sample, 0, 1 or 2.
PARENT_GROUPS = ("parents0", "parents1", "parents2")

# Reported-interval map columns, written after every earlier column.
REPORTED_INTERVAL_COLUMNS = (
    "reported_intervals_containing_true_crossover",
    "reported_interval_hit_rate",
    "called_interval_median_width_bp",
    "reported_interval_median_width_bp",
)
PARENT_STATES = ("zero_observed_parents", "one_observed_parent", "two_observed_parents")
INTERPRETATION = (
    "Truth is used only for evaluation. Founder labels match over whole components, "
    "not marker-wise; nearest-row errors and one-to-one completeness are separate. "
    "Represented ancestry means present in a sampled homologue, not independently identifiable. "
    "Phase is scored per sample and released phase set (a component split at the sample's released phase "
    "breaks) over correctly called true heterozygotes released phased; genotype errors are counted "
    "separately, never as phase errors. Map truth uses correct edges "
    "within inferred observable spans. Unexecuted stages are not evaluated. "
    "identity_set_ columns use set-valued labels on fixed 100-truth-marker windows: with at least 16 calls "
    "and best errors <= max(1, floor(0.05 * calls)), the set contains every cross-founder haplotype less than "
    "2 mismatches above the best. Set size median counts labelled cells only. Continuity is correct when "
    "consecutive labelled windows have intersecting sets; direct windows are adjacent, gap windows are not. "
    "Set coverage pairs are consecutive windows with median sampled copy count >= 1 for that founder, "
    "at most 3 windows apart; coverage requires one row containing it at both ends and in every labelled "
    "window between. The released identity columns are unchanged."
)
# Appended to the interpretation only when site QC removed sites, so reports of runs without QC read as before.
SITE_QC_INTERPRETATION = (
    " Site QC removed sites (site_qc_removed_sites, per chromosome and summed in totals). Sample allele, "
    "genotype and phase metrics use the kept sites only. Founder completeness uses every truth marker, "
    "including removed sites as missing. Founder identity windows use the full truth grid."
)
SEGMENT_INTERPRETATION = (
    "set_aligned_errors are sites on a set's minority orientation, switch_errors orientation changes "
    "between consecutive scored sites of a set, long_switches orientation changes between consecutive "
    "orientation runs of >= 20 scored sites. segment_allele_errors "
    "label founder rows segment-wise (a label switch costs 20 mismatches); "
    "chimeric_segment_charges = called_allele_errors - segment_allele_errors. "
    "Component-wise founder counts can fall when a component is cut (labels re-match on each piece); "
    "split_charged_segment_cost charges each component boundary as one label switch per row and never falls. "
    "called_interval_hit_rate is the fraction of called crossover intervals on correct "
    "edges that contain a true crossover. reported_interval_hit_rate applies the same "
    "rule to the bin-honest reported intervals (reported_left_bp, reported_right_bp]; "
    "the median widths (right - left) of both kinds of interval give its context."
)
# Per-task allowance of the chromosome estimate besides the decoded records: decode buffers and the kernels a
# worker loads in its first task. Calibrated on std_n80 a1: measured peak per chromosome at most 0.34 GiB for
# estimates of 0.40-0.45 GiB.


def pedigree_counts(
    sample_ids: Sequence[str], calls: PedigreeCalls, truth: PedigreeTable, names: Sequence[str], *,
    edges: ParentEdges, second_parent_sets: Sequence[SecondParentSet] = (),
    undirected_pairs: Sequence[UndirectedParentChild] = (),
) -> MetricRow:
    """Released pedigree calls vs the true pedigree of the analysed samples.

    ``sample_ids``/``calls``: the released ``Pedigree`` product's sample axis and ``PedigreeCalls``
    (state -1 unresolved, parents -1 none);
    ``truth``: the simulation manifest's PedigreeTable of the analysed samples (parents outside the analysed
    samples are not observable edges); ``names``: the analysed sample axis. The calls' axis may be any order of
    ``names`` (records hold the run's canonical sample order); edges are matched by sample name. Every
    analysed sample is an inference target (no metadata eligibility), so every sample is counted.
    Count every released edge, including marginal edges reaching phase. Only a resolved observed count
    earns state credit. A set can resolve the count but does not earn exact-configuration credit. Its
    joint assertion succeeds only with two observed parents, the named anchor and the other parent in the set.
    """
    sample_ids = tuple(map(str, sample_ids))
    if len(set(sample_ids)) != len(sample_ids) or set(sample_ids) != set(names) or len(sample_ids) != len(names):
        raise InputError("inferred and true sample axes differ")
    true_parents = {
        sample: (first, second)
        for sample, first, second in zip(truth.samples, truth.parent1, truth.parent2, strict=False)
    }
    known = set(names)
    if tuple(edges.sample_ids) != sample_ids:
        raise InputError("pedigree edges and calls differ in sample order")
    n_samples = len(sample_ids)
    parent_sets = [set() for _ in sample_ids]
    for parent, child in zip(edges.parents, edges.children, strict=True):
        parent_idx, child_idx = int(parent), int(child)
        if not (0 <= parent_idx < n_samples and 0 <= child_idx < n_samples):
            raise InputError(f"pedigree edge index out of range: parent={parent_idx}, child={child_idx}")
        parent_sets[child_idx].add(sample_ids[parent_idx])
    # Unoriented relationships earn no credit for direction or sampled count.
    correct_undirected = 0
    for pair in undirected_pairs:
        a, b = sample_ids[pair.sample_a], sample_ids[pair.sample_b]
        correct_undirected += int(a in true_parents[b] or b in true_parents[a])
    issued = dict.fromkeys(PARENT_STATES, 0)
    correct = dict.fromkeys(PARENT_STATES, 0)
    partial = correct_partial = unresolved = 0
    groups: dict[str, SecondParentSet] = {}
    for group in second_parent_sets:
        sample_idx = int(group.sample)
        if not 0 <= sample_idx < n_samples:
            raise InputError(f"second-parent set sample index out of range: {group.sample}")
        name = sample_ids[sample_idx]
        if name in groups:
            raise InputError(f"duplicate second-parent set for sample {name}")
        anchor_idx = int(group.anchor)
        if not 0 <= anchor_idx < n_samples:
            raise InputError(f"second-parent set anchor index out of range for sample {name}: {group.anchor}")
        if any(not 0 <= int(j) < n_samples for j in group.candidates):
            raise InputError(f"second-parent set candidate index out of range for sample {name}")
        groups[name] = group
    set_count = set_anchor = comparable = set_correct = set_candidates = 0
    exact = correct_states = true_edges = inferred_edges = shared_edges = 0
    expected_states = {state: 0 for state in PARENT_STATES}
    for index, (sample, state, actual) in enumerate(zip(sample_ids, calls.state, parent_sets, strict=True)):
        expected = set(true_parents[sample]) & known
        called_state = PARENT_STATES[state] if state >= 0 else None
        expected_state = PARENT_STATES[len(expected)]
        expected_states[expected_state] += 1
        if called_state is not None:
            if sample in groups:
                raise InputError(f"sample {sample} cannot have both a resolved exact call and a second-parent set")
            issued[called_state] += 1
            correct[called_state] += int(expected == actual and called_state == expected_state)
        elif sample in groups:
            group = groups[sample]
            anchor = sample_ids[group.anchor]
            if actual != {anchor}:
                raise InputError(
                    f"second-parent set for sample {sample} requires released edges equal to its anchor {anchor}"
                )
            bounds = (int(edges.observed_parent_minimum[index]), int(edges.observed_parent_maximum[index]))
            if bounds != (2, 2):
                raise InputError(
                    f"second-parent set for sample {sample} requires observed parent count bounds (2, 2), got {bounds}"
                )
            candidates = {sample_ids[j] for j in group.candidates}
            both_present = len(expected) == 2
            anchor_correct = anchor in expected
            set_count += int(both_present)
            set_anchor += int(anchor_correct)
            comparable += int(both_present and anchor_correct)
            set_correct += int(both_present and anchor_correct and (expected - {anchor}) <= candidates)
            set_candidates += len(candidates)
            correct_states += int(both_present)
        elif actual:
            if int(edges.observed_parent_minimum[index]) == 2:
                raise InputError("the two-parent count requires its joint set in the evaluation")
            partial += 1
            correct_partial += int(actual <= expected)
        else:
            if int(edges.observed_parent_minimum[index]) == 2:
                raise InputError(f"sample {sample} has observed_parent_minimum == 2 with no released edges")
            unresolved += 1
        exact += int(expected == actual and called_state == expected_state)
        correct_states += int(called_state == expected_state)
        true_edges += len(expected)
        inferred_edges += len(actual)
        shared_edges += len(expected & actual)
    result: MetricRow = dict(
        undirected_pairs=len(undirected_pairs),
        correct_undirected_pairs=correct_undirected,
        issued_configurations=issued,
        exact_by_state=correct,
        second_set_answers=len(groups),
        correct_set_counts=set_count,
        correct_set_anchors=set_anchor,
        set_complement_trials=comparable,
        correct_set_answers=set_correct,
        set_candidates=set_candidates,
        partial_answers=partial,
        correct_partial_answers=correct_partial,
        unresolved=unresolved,
        exact_configurations=exact,
        correct_parent_states=correct_states,
        expected_states=expected_states,
        true_edges=true_edges,
        correct_edges=shared_edges,
        extra_edges=inferred_edges - shared_edges,
        missing_edges=true_edges - shared_edges,
    )
    return result


def map_counts(
    product: Recombination,
    events: dict[tuple[str, str], np.ndarray],
    names: Sequence[str],
    switches: dict[tuple[str, str], np.ndarray] | None = None,
) -> MetricRow:
    """Recombination calls of one chromosome vs the true crossovers of its meioses.

    ``product``: recombination.records RecombinationProduct; ``events``: {(parent, child): sorted true crossover
    positions (bp)}. Only edges of the true pedigree count; an interval (left, right] localizes a true crossover
    when it contains one. Edge indices refer to the product's own sample axis (any order of ``names``).
    ``switches`` (simulated structure only): {(parent, child): reference-axis switch points}; adds the count of called
    intervals that contain no true crossover but a switch made by a rearrangement (an inversion's or misordered
    segment's breakpoints), which reference coordinates show as transmission changes.
    """
    if getattr(product, "sample_ids", None) is not None:
        if set(map(str, product.sample_ids)) != set(names):
            raise InputError("recombination and true sample axes differ")
        names = tuple(map(str, product.sample_ids))
    true_observed = unmatched = 0
    expected = exposure = 0.0
    called = called_hits = reported_hits = breakpoint_hits = 0
    called_widths, reported_widths = [], []
    for edge, (parent, child) in enumerate(zip(product.edge_parent, product.edge_child, strict=False)):
        raw = events.get((names[int(parent)], names[int(child)]))
        if raw is None:
            unmatched += 1
            continue
        for span in product.edge_callable_spans(edge):
            left, right = span[:2]
            true_observed += int(np.searchsorted(raw, right, side="right") - np.searchsorted(raw, left, side="right"))
        expected += float(product.expected_crossovers[edge].sum())
        exposure += float(product.exposure[edge].sum())
        reported = product.edge_reported_intervals(edge)
        for index, interval in enumerate(product.edge_crossovers(edge)):
            left, right = interval[:2]
            called += 1
            hit = int(np.searchsorted(raw, right, side="right") > np.searchsorted(raw, left, side="right"))
            called_hits += hit
            if switches is not None and not hit:
                apparent = switches.get((names[int(parent)], names[int(child)]), np.empty(0))
                breakpoint_hits += int(
                    np.searchsorted(apparent, right, side="right") > np.searchsorted(apparent, left, side="right")
                )
            called_widths.append(float(right - left))
            # Same rule on the reported interval (low, high]: a change placed at a
            # painting-bin edge can lie anywhere in the bins around that edge.
            low, high = reported[index]
            reported_hits += int(np.searchsorted(raw, high, side="right") > np.searchsorted(raw, low, side="right"))
            reported_widths.append(float(high - low))
    extra = {} if switches is None else dict(called_intervals_at_rearrangement_switch=breakpoint_hits)
    return dict(
        **extra,
        true_crossovers_in_inferred_exposure=true_observed,
        expected_crossovers_on_correct_edges=expected,
        correct_edge_exposure_meiosis_bp=exposure,
        inferred_edges_absent_from_truth=unmatched,
        called_crossovers_on_correct_edges=called,
        called_intervals_containing_true_crossover=called_hits,
        called_interval_hit_rate=called_hits / called if called else None,
        reported_intervals_containing_true_crossover=reported_hits,
        reported_interval_hit_rate=reported_hits / called if called else None,
        called_interval_median_width_bp=float(np.median(called_widths)) if called_widths else None,
        reported_interval_median_width_bp=(float(np.median(reported_widths)) if reported_widths else None),
    )


def true_switch_events(crossovers: TruthCrossovers, structure) -> dict[tuple[str, str], np.ndarray]:
    """{(parent, child): reference-axis switch points} of one chromosome's gametes (simulated structure only)."""
    offsets = np.asarray(structure.switch_offsets)
    positions = np.asarray(structure.switch_positions)
    return {
        (parent, child): positions[offsets[gamete] : offsets[gamete + 1]]
        for gamete, (parent, child) in enumerate(zip(crossovers.parent, crossovers.child, strict=False))
    }


def true_crossover_events(crossovers: TruthCrossovers) -> dict[tuple[str, str], np.ndarray]:
    """{(parent, child): true crossover positions} of one chromosome's gametes (TruthCrossovers)."""
    offsets = np.asarray(crossovers.offsets)
    positions = np.asarray(crossovers.positions)
    return {
        (parent, child): positions[offsets[gamete] : offsets[gamete + 1]]
        for gamete, (parent, child) in enumerate(zip(crossovers.parent, crossovers.child, strict=False))
    }


def _phase_shares(row: dict) -> None:
    """Add phased_share (scored sites / correctly called true heterozygotes) to a row of PHASE_COLUMNS."""
    row["phased_share"] = (
        row["phased_true_heterozygotes"] / row["correct_true_heterozygotes"]
        if row.get("correct_true_heterozygotes")
        else None
    )


def _write_table(destination: Path, filename: str, rows) -> None:
    import pandas as pd

    from ..core.columns import column_name

    with atomic_path(destination / filename) as temporary:
        pd.DataFrame(rows).rename(columns=column_name).to_csv(temporary, index=False)


def new_report(
    seed: int, names: Sequence[str], requested: Sequence[str], checkpoint_root: str | Path
) -> dict[str, Any]:
    """The summary skeleton (keys in their published order)."""
    return dict(
        seed=seed,
        samples=len(names),
        pedigree=None,
        chromosomes=[],
        phase_groups=[],
        founders=[],
        requested_stages=list(requested),
        checkpoint_root=str(Path(checkpoint_root).resolve()),
        phase_set_metric=PHASE_METRIC,
        skipped=[],
    )


def collect(report: dict, results) -> tuple[list, list]:
    """Add the chromosomes' rows (evaluate_chromosome results, contig order) to ``report`` and complete it with
    totals and notes; returns (component rows, match rows)."""
    component_rows, matching_rows = [], []
    for row, founders, component_part, matching_part, phase_groups, skipped in results:
        report["chromosomes"].append(row)
        report["phase_groups"].extend(phase_groups)
        report["founders"].extend(founders)
        report["skipped"].extend(skipped)
        component_rows.extend(component_part)
        matching_rows.extend(matching_part)
    from .metrics import n50

    # Phase-set N50s (bp) per chromosome and group, then genome-wide per group; the spans themselves are not kept.
    spans: dict[str, dict[str, list[int]]] = {}
    totals: dict[str, Any] = {}
    chrom_by_contig: dict[str, dict[str, Any]] = {}
    for chrom_row in report["chromosomes"]:
        chrom_by_contig.setdefault(chrom_row["contig"], chrom_row)
    for group_row in report["phase_groups"]:
        group = group_row["parent_group"]
        part = spans.setdefault(group, dict(scored=[], released=[]))
        total = totals.setdefault(group, dict(samples=group_row["samples"], **{key: 0 for key in PHASE_COLUMNS}))
        for key in PHASE_COLUMNS:
            total[key] += group_row[key]
        _phase_shares(group_row)
        for key, name in (("phase_set_spans_bp", "scored"), ("released_phase_set_spans_bp", "released")):
            values = group_row.pop(key)
            group_row[key.replace("_spans_bp", "_n50_bp")] = n50(values)
            part[name].extend(values)
        if group == "all":
            row = chrom_by_contig[group_row["contig"]]
            row["phase_set_n50_bp"] = group_row["phase_set_n50_bp"]
            row["released_phase_set_n50_bp"] = group_row["released_phase_set_n50_bp"]
    for group, total in totals.items():
        _phase_shares(total)
        total["phase_set_n50_bp"] = n50(spans[group]["scored"])
        total["released_phase_set_n50_bp"] = n50(spans[group]["released"])
    report["phase_totals"] = totals
    report["totals"] = {
        key: sum(row.get(key, 0) for row in report["chromosomes"])
        for key in ("total_alleles", "called_alleles", *PHASE_COLUMNS)
    }
    removed = sum(row.get("site_qc_removed_sites", 0) for row in report["chromosomes"])
    if removed:
        # Site QC ran on the simulation: the totals' denominators are the kept sites only (SITE_QC_INTERPRETATION).
        report["totals"]["site_qc_removed_sites"] = removed
    absent = sum(row.get("structurally_absent_cells", 0) for row in report["chromosomes"])
    if absent:
        report["totals"]["structurally_absent_cells"] = absent
    _phase_shares(report["totals"])
    report["totals"]["phase_set_n50_bp"] = totals.get("all", {}).get("phase_set_n50_bp", 0)
    report["totals"]["released_phase_set_n50_bp"] = totals.get("all", {}).get("released_phase_set_n50_bp", 0)
    report["interpretation"] = INTERPRETATION + (SITE_QC_INTERPRETATION if removed else "")
    report["segment_and_long_range_interpretation"] = SEGMENT_INTERPRETATION
    return component_rows, matching_rows


def write_evaluation(
    destination: str | Path,
    report: dict[str, Any],
    component_rows: Sequence[MetricRow],
    matching_rows: Sequence[MetricRow],
) -> None:
    """Write summary.json and the five tables atomically into ``destination``."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with atomic_path(destination / "summary.json") as temporary:
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    chromosome_rows = [
        {key: value for key, value in row.items() if key != "qc_removed_positions"}
        for row in report["chromosomes"]
    ]
    for filename, rows in (
        ("chromosomes.csv", chromosome_rows),
        ("phase_groups.csv", report["phase_groups"]),
        ("founders.csv", report["founders"]),
        ("founder_components.csv", component_rows),
        ("founder_matches.csv", matching_rows),
    ):
        _write_table(destination, filename, rows)


def phase_scores(
    product: PhaseArrays, truth: ContigTruth, names: Sequence[str], parent_counts: np.ndarray | None, *, contig: str
) -> tuple[MetricRow, list[MetricRow]]:
    """One chromosome's released family phase scored against the truth (evaluation.metrics).

    ``truth``: the contig's simulation truth (alleles int8 [N, L, 2] in ``names`` order, positions); ``parent_counts``:
    parent_counts_of (None: only the all-sample group). Returns (chromosome columns, one row per parent group with the
    sample count and PHASE_COLUMNS, plus the groups' scored and released set spans under ``phase_set_spans_bp`` and
    ``released_phase_set_spans_bp`` for collect)."""
    from .metrics import SAMPLE_COLUMNS, released_phase_counts

    sample_ids = tuple(map(str, product["sample_ids"]))
    if len(set(sample_ids)) != len(sample_ids) or sorted(sample_ids) != sorted(names):
        raise InputError(f"{contig}: family-phase and true sample axes differ")
    # Records hold the run's canonical sample order: restore the truth's row order.
    index = {name: row for row, name in enumerate(sample_ids)}
    order = np.asarray([index[name] for name in names], dtype=np.int64)
    calls = np.asarray(product["calls"])
    true_alleles = np.asarray(truth.alleles, dtype=np.int8)
    positions = np.asarray(truth.positions)
    final_positions = np.asarray(product["positions"])
    if len(final_positions) > 1 and not bool(np.all(final_positions[1:] > final_positions[:-1])):
        raise InputError(f"{contig}: final positions must be strictly increasing")
    removed_sites = 0
    truth_columns = None
    if len(final_positions) < len(positions):
        # Site QC ran on the simulation ([quality] site_filter on): phase is released on the kept sites only, so the
        # truth is scored on that subset and the removed sites are counted, never scored as uncalled.
        kept = np.minimum(insertion_indices(positions, final_positions), len(positions) - 1)
        if not np.array_equal(positions[kept], final_positions):
            raise InputError(f"{contig}: final positions are not a subset of the truth positions")
        removed_sites = len(positions) - len(final_positions)
        truth_columns = kept
        positions = positions[kept]
    expected_shape = (true_alleles.shape[0], len(positions), 2)
    if true_alleles.ndim != 3 or true_alleles.shape[2] != 2 or expected_shape != calls.shape:
        raise InputError(f"{contig}: incompatible true/final allele axes")
    if not np.array_equal(final_positions, positions):
        raise InputError(f"{contig}: final positions differ from truth")
    absent_intervals = None
    if truth.structure is not None:
        # A haplotype inside a deletion it carries has no allele there: such cells are scored as uncalled,
        # while truth-free released phase sets and spans continue to read the unmodified released calls.
        del_starts, del_ends, del_carries = truth.structure.deletion_intervals(positions)
        if len(del_starts):
            absent_intervals = (del_starts, del_ends, del_carries)
    undetermined = product.get("frame_undetermined")
    undetermined_bit = None if undetermined is not None and np.asarray(undetermined).dtype == np.bool_ else 2
    breaks, offsets = product.get("phase_breaks"), product.get("phase_break_offsets")
    sample_breaks = (
        None
        if breaks is None or offsets is None
        else [np.asarray(breaks)[offsets[i] : offsets[i + 1]] for i in range(len(names))]
    )
    counts, spans, released, called_alleles, raw_absent_cells = released_phase_counts(
        calls,
        true_alleles,
        np.asarray(product["component_ids"]),
        undetermined,
        positions,
        sample_breaks,
        sample_order=order,
        undetermined_bit=undetermined_bit,
        truth_columns=truth_columns,
        absent_intervals=absent_intervals,
        return_allele_counts=True,
    )
    total_alleles = int(calls.size)
    absent_cells: int | None = raw_absent_cells if truth.structure is not None else None
    columns: MetricRow = dict(total_alleles=total_alleles, called_alleles=called_alleles)
    if removed_sites:
        columns["site_qc_removed_sites"] = removed_sites
    if absent_cells is not None:
        columns["structurally_absent_cells"] = absent_cells
    columns["called_fraction"] = called_alleles / total_alleles if calls.size else None
    del calls, true_alleles
    members = {"all": np.ones(len(names), dtype=bool)}
    if parent_counts is not None:
        members.update((group, np.asarray(parent_counts) == count) for count, group in enumerate(PARENT_GROUPS))
    groups: list[MetricRow] = []
    for group, mask in members.items():
        totals = counts[mask].sum(axis=0) if mask.any() else np.zeros(len(SAMPLE_COLUMNS), dtype=np.int64)
        row: MetricRow = dict(
            contig=contig,
            parent_group=group,
            samples=int(mask.sum()),
            **dict(zip(SAMPLE_COLUMNS, map(int, totals), strict=False)),
        )
        chosen = np.flatnonzero(mask).tolist()
        row["phase_set_spans_bp"] = [int(v) for i in chosen for v in spans[i]]
        row["released_phase_set_spans_bp"] = [int(v) for i in chosen for v in released[i]]
        groups.append(row)
    columns.update((key, groups[0][key]) for key in PHASE_COLUMNS)
    return columns, groups


def identity_flags(panels: Sequence[StagePanel]) -> dict[int, dict[int, np.ndarray]] | None:
    """Derive bp flags from the original row paths, including founder_refit panels."""
    from ..contracts.panels import partner_changes

    result = {}
    has_paths = False
    for component, panel in enumerate(panels):
        if panel.rows is None or panel.atomic_offsets is None:
            continue
        has_paths = True
        offsets, positions = np.asarray(panel.atomic_offsets), np.asarray(panel.positions)
        rows: dict[int, list[int]] = {}
        for flag in partner_changes(panel.rows):
            rows.setdefault(flag.row, []).append(int(positions[offsets[flag.block]]))
        result[component] = {row: np.asarray(sorted(marks), dtype=np.int64) for row, marks in rows.items()}
    return result if has_paths else None


@dataclass(frozen=True)
class _PreparedFounderTruth:
    """Precomputed founder truth tables shared across all founder stages of one contig."""

    positions: np.ndarray
    founder_truth: np.ndarray
    founder_truth_t: np.ndarray
    represented: np.ndarray
    counts: Any
    grid: dict[str, np.ndarray]
    identity_truth: Any
    diversity: MetricRow


def prepare_founder_truth(truth: ContigTruth) -> _PreparedFounderTruth:
    """Precompute founder truth tables once per contig for reuse across all evaluated founder stages."""
    from .identity import copy_counts, identity_window_diversity, prepare_identity_truth

    positions = np.asarray(truth.positions)
    founder_truth = np.asarray(truth.founder_haplotypes, dtype=np.int8)
    founder_absent = None if truth.structure is None else truth.structure.founder_absent(positions)
    # A founder haplotype's alleles inside a deletion it carries were never sequenced anywhere:
    # copy_counts zeroes them directly and represented = counts > 0 stays consistent with strata.
    counts = copy_counts(truth.painting, positions, len(founder_truth), absent=founder_absent)
    represented = counts > 0
    grid = {"haplotypes": founder_truth, "positions": positions}
    return _PreparedFounderTruth(
        positions=positions,
        founder_truth=founder_truth,
        founder_truth_t=np.ascontiguousarray(founder_truth.T, dtype=np.int8),
        represented=represented,
        counts=counts,
        grid=grid,
        identity_truth=prepare_identity_truth(grid, counts),
        diversity=identity_window_diversity(truth, founder_truth),
    )


def score_founder_stage(
    stage: str, stage_panels: Sequence[StagePanel], *, contig: str, prepared_truth: _PreparedFounderTruth
) -> tuple[MetricRow, list[MetricRow], list[MetricRow]]:
    """Score one founder stage using precomputed contig truth tables and one shared mismatch pass."""
    from .founders import evaluate_founders, panel_columns
    from .identity import evaluate_identity_stage, stratum_counts

    panels = [(panel.positions, panel.calls) for panel in stage_panels]
    columns = panel_columns(panels, prepared_truth.positions)
    summary, components, matches = evaluate_founders(
        panels,
        prepared_truth.positions,
        prepared_truth.founder_truth,
        prepared_truth.represented,
        contig=contig,
        stage=stage,
        truth_t=prepared_truth.founder_truth_t,
        columns=columns,
    )
    strata = stratum_counts(panels, matches, prepared_truth.grid, prepared_truth.counts, columns=columns)
    for name, values in strata.items():
        summary.update({f"{name}_copy_{key}": value for key, value in values.items()})
    id_counts, id_set_counts = evaluate_identity_stage(
        panels, prepared_truth.identity_truth, identity_flags(stage_panels), columns=columns
    )
    summary.update({f"identity_{key}": value for key, value in id_counts.items()})
    summary.update({f"identity_set_{key}": value for key, value in id_set_counts.items()})
    summary.update(prepared_truth.diversity)
    return summary, components, matches


def _score_founder_stages(
    contig: str,
    truth: ContigTruth,
    stages: Sequence[str],
    load_panels,
) -> tuple[list[MetricRow], list[MetricRow], list[MetricRow]]:
    """Score founder stages one at a time, releasing each stage's panels immediately after scoring."""
    founders: list[MetricRow] = []
    component_rows: list[MetricRow] = []
    matching_rows: list[MetricRow] = []
    if not stages:
        return founders, component_rows, matching_rows
    prepared_truth = prepare_founder_truth(truth)
    for stage in stages:
        stage_panels = load_panels(stage)
        summary, components, matches = score_founder_stage(
            stage, stage_panels, contig=contig, prepared_truth=prepared_truth
        )
        del stage_panels
        founders.append(summary)
        component_rows.extend(components)
        matching_rows.extend(matches)
    return founders, component_rows, matching_rows


def _score_recombination(
    recombination: Recombination,
    truth: ContigTruth,
    names: Sequence[str],
    *,
    filter_children: set[str] | None = None,
) -> tuple[MetricRow, MetricRow]:
    """Score one contig's recombination map, returning (map_metrics, reported_interval_metrics)."""
    events = true_crossover_events(truth.crossovers)
    switches = None if truth.structure is None else true_switch_events(truth.crossovers, truth.structure)
    if filter_children is not None:
        events = {key: val for key, val in events.items() if key[1] in filter_children}
        if switches is not None:
            switches = {key: val for key, val in switches.items() if key[1] in filter_children}
    map_metrics = map_counts(recombination, events, names, switches)
    reported = {key: map_metrics.pop(key) for key in REPORTED_INTERVAL_COLUMNS}
    return map_metrics, reported


def _score_contig_products(
    contig: str,
    truth: ContigTruth,
    names: Sequence[str],
    requested: Sequence[str],
    founder_stages: Sequence[str],
    *,
    load_panels,
    load_phase,
    load_recombination,
    parent_counts: np.ndarray | None = None,
) -> ChromosomeEvaluation:
    """Shared per-contig orchestration for both preloaded ChromosomeInput and streaming EvaluationTask."""
    from .tasks import ChromosomeEvaluation

    automatic = tuple(requested) in (("available",), ("all",))
    if tuple(truth.sample_ids) != tuple(names):
        raise InputError(f"{contig}: simulation truth sample axis differs")
    founders, component_rows, matching_rows = _score_founder_stages(contig, truth, founder_stages, load_panels)
    row: MetricRow = dict(contig=contig, sites=len(truth.positions))
    phase_groups: list[MetricRow] = []
    skipped: list[str] = []
    reported: MetricRow = {}
    if automatic or "family_phase" in requested:
        phase = load_phase()
        if phase is not None:
            columns, phase_groups = phase_scores(phase, truth, names, parent_counts, contig=contig)
            del phase
            row.update(columns)
            _phase_shares(row)
        elif not automatic:
            raise InputError(f"{contig}: no completed family phase")
        else:
            skipped.append(f"{contig}/family_phase")
    if automatic or "recombination" in requested:
        recombination = load_recombination()
        if recombination is not None:
            map_metrics, reported = _score_recombination(recombination, truth, names)
            del recombination
            row.update(map_metrics)
        elif not automatic:
            raise InputError(f"{contig}: no completed recombination map")
        else:
            skipped.append(f"{contig}/recombination")
    row.update(reported)
    return ChromosomeEvaluation(row, founders, component_rows, matching_rows, phase_groups, skipped)


def evaluate_chromosome(
    inputs: ChromosomeInput, names: Sequence[str], requested: Sequence[str], *, parent_counts: np.ndarray | None = None
) -> ChromosomeEvaluation:
    """Score selected original-axis products of one contig and return sparse typed rows.

    No I/O, clock, logging or thread-state changes occur here. All inputs are borrowed;
    output row dictionaries are new. Invalid sample/position axes raise InputError.
    """
    return _score_contig_products(
        inputs.contig,
        inputs.truth,
        names,
        requested,
        tuple(inputs.founders),
        load_panels=lambda stage: inputs.founders[stage],
        load_phase=lambda: inputs.phase,
        load_recombination=lambda: inputs.recombination,
        parent_counts=parent_counts,
    )


def parent_counts_of(edges: ParentEdges | None, names: Sequence[str]) -> np.ndarray | None:
    """Count released pedigree edges per requested sample, not truth parents or cohorts."""
    if edges is None:
        return None
    sample_ids = tuple(map(str, edges.sample_ids))
    if sorted(sample_ids) != sorted(names):
        raise InputError("pedigree and true sample axes differ")
    counts = np.bincount(np.asarray(edges.children, dtype=np.int64), minlength=len(sample_ids))
    by_name = dict(zip(sample_ids, counts.tolist(), strict=False))
    return np.asarray([by_name[name] for name in names], dtype=np.int64)


def plan_evaluation(
    reader: EvaluationReader, *, stages: Sequence[str] = ("available",), contigs: Sequence[str] | None = None
) -> tuple[dict[str, Any], tuple[EvaluationTask, ...]]:
    """Validate every requested product before returning ordered chromosome tasks."""
    from ..simulation.truth import COMPLETE
    from .tasks import EvaluationTask

    manifest = reader.simulation_manifest()
    if manifest is None:
        raise InputError(f"{reader.root}: no simulation manifest")
    if manifest.state != COMPLETE:
        raise InputError("evaluation requires complete simulated truth")
    if manifest.observed is None:
        raise InputError("complete simulation manifest has no observed pedigree")
    names, requested = tuple(manifest.sample_ids), tuple(stages)
    if not requested or set(requested) - set((*EVALUATION_STAGES, "available", "all")):
        raise InputError("unrecognized evaluation stages")
    if len(set(requested)) != len(requested):
        raise InputError("evaluation stages must be unique")
    automatic = requested in (("available",), ("all",))
    if not automatic and {"all", "available"} & set(requested):
        raise InputError("all/available cannot be mixed with explicit stages")
    selected = tuple(reader.contigs)
    if contigs is not None:
        contig_set = set(contigs)
        if len(contig_set) != len(contigs) or contig_set - set(selected):
            raise InputError("evaluation contigs must be unique names in this simulation")
        selected = tuple(c for c in selected if c in contig_set)
    report = new_report(manifest.seed, names, requested, reader.checkpoints)
    need_pedigree = automatic or "pedigree" in requested or "family_phase" in requested
    pedigree = reader.pedigree() if need_pedigree else None
    if automatic or "pedigree" in requested:
        if pedigree is not None:
            report["pedigree"] = pedigree_counts(
                pedigree.sample_ids, pedigree.calls, manifest.observed, names,
                edges=pedigree.edges, second_parent_sets=pedigree.second_parent_sets,
                undirected_pairs=pedigree.undirected_pairs,
            )
        elif not automatic:
            raise InputError("no completed genome-wide pedigree")
    parent_counts = parent_counts_of(None if pedigree is None else pedigree.edges, names)
    explicit_founders = () if automatic else tuple(stage for stage in requested if stage in FOUNDER_STAGES)
    explicit_downstream = () if automatic else tuple(stage for stage in ("family_phase", "recombination") if stage in requested)
    tasks = []
    for contig in selected:
        if requested == ("available",):
            latest = next((stage for stage in reversed(FOUNDER_STAGES) if reader.stage_present(contig, stage)), None)
            chosen: tuple[str, ...] = () if latest is None else (latest,)
        elif requested == ("all",):
            chosen = tuple(stage for stage in FOUNDER_STAGES if reader.stage_present(contig, stage))
        else:
            for stage in explicit_founders:
                if not reader.stage_present(contig, stage):
                    raise InputError(f"{contig}: no completed {stage} product")
            for stage in explicit_downstream:
                if not reader.stage_present(contig, stage):
                    raise InputError(f"{contig}: no completed {stage} product")
            chosen = explicit_founders
        tasks.append(EvaluationTask(contig, names, chosen, requested, parent_counts))
    return report, tuple(tasks)
