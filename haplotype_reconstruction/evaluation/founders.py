"""Truth-only founder evaluation with fixed component-wide label matching.

Nearest-founder error counts assess precision of all called reconstructed rows.
One-to-one matching additionally exposes duplicated/missing founders. Its objective
counts mismatches AND unknown alleles; a missing row costs the entire component.
Neither metric rematches founder labels at individual markers. A separate
segment-wise score does (at a fixed switch cost), splitting nearest-founder
errors into wrong alleles and charges for chimeric row segments.

Splitting and relabelling. Rows carry no identity across a component boundary, so every
component-wise count (nearest-founder, one-to-one, truth-to-panel, segment-wise, strata) can fall when a component is
cut without changing an allele: each piece re-matches its labels. ``split_charged_segment_cost`` cannot: it is the
segment-wise cost (mismatches + SEGMENT_SWITCH_COST per label switch) plus SEGMENT_SWITCH_COST for every row of every
component after the chromosome's first, i.e. a component boundary is charged as one label switch per row. A cut never
lowers it (it rises by at most SEGMENT_SWITCH_COST per row, and is unchanged where every row already switches founder).
A pure row permutation changes no count: exact ties of the one-to-one assignment are broken by row content.

A founder panel is (positions int64 [L_c], calls int8 [K_c, L_c]) with calls -1 (no call), 0 (REF) or 1 (ALT);
its founder labels are the row indices 0..K_c-1. Counts are integers reduced in a fixed order (per row, then
per component), so results do not depend on the thread count.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
from numba import prange, types
from numba.typed import List
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from ..core.errors import InputError
from ..core.kernels import kernel

# Segment-wise row labels: a label switch costs as much as this many allele
# mismatches, so a row that copies another founder for a segment is charged
# the switch rather than every differing site of that segment.
from .parameters import SEGMENT_SWITCH_COST

# Bound temporary counting storage while exposing long panels to site-level
# parallelism. Small panels share a single batch launch across components.
from .parameters import SITE_TILE as _SITE_TILE

# Columns summed over a stage's components into its per-chromosome row.
_SUMMED = (
    "called_alleles",
    "missing_alleles",
    "called_allele_errors",
    "one_to_one_called_allele_errors",
    "matched_called_alleles",
    "unmatched_founder_rows",
    "unmatched_truth_founders",
    "unmatched_called_alleles",
    "truth_to_panel_errors_missing",
    "represented_matched_called_alleles",
    "represented_matched_called_errors",
    "absent_matched_called_alleles",
    "absent_matched_called_errors",
    "represented_truth_to_panel_errors_missing",
    "absent_truth_to_panel_errors_missing",
)


@kernel(
    overloads=((types.int64[::1], types.int64[::1], types.int64[::1], types.int64, types.int64),),
    parallel=True,
    cache=True,
    nogil=True,
)
def _ancestry_mask(events, counts, offsets, founder_count, sites):
    result = np.empty((founder_count, sites), dtype=np.bool_)
    tiles = (sites + _SITE_TILE - 1) // _SITE_TILE
    for task in prange(founder_count * tiles):
        founder, tile = task // tiles, task % tiles
        left, right = tile * _SITE_TILE, min(sites, (tile + 1) * _SITE_TILE)
        first, last = offsets[founder], offsets[founder + 1]
        cursor = first + np.searchsorted(events[first:last], left, side="right")
        active = counts[cursor - 1] if cursor > first else 0
        for site in range(left, right):
            while cursor < last and events[cursor] <= site:
                active = counts[cursor]
                cursor += 1
            result[founder, site] = active > 0
    return result


def represented_ancestry(painting, positions, founder_count: int) -> np.ndarray:
    """bool [F, L]: founder f is present in a sampled homologue at marker l.

    Painting bounds are half-open marker-index intervals, including the terminal
    marker through end=len(positions). Presence is independent of identifiability.
    """
    positions = np.asarray(positions)
    starts = np.asarray(painting.start, dtype=np.int64)
    ends = np.asarray(painting.end, dtype=np.int64)
    endpoints: list[list[int]] = [[] for _ in range(founder_count)]
    changes: list[list[int]] = [[] for _ in range(founder_count)]
    for left, right, first_hap, second_hap in zip(
        starts.tolist(),
        ends.tolist(),
        np.asarray(painting.hap1).tolist(),
        np.asarray(painting.hap2).tolist(),
        strict=True,
    ):
        for founder in {first_hap, second_hap}:
            if 0 <= founder < founder_count:
                endpoints[founder].extend((left, right))
                changes[founder].extend((1, -1))
    offsets = np.zeros(founder_count + 1, dtype=np.int64)
    event_parts, count_parts = [], []
    for founder in range(founder_count):
        event = np.asarray(endpoints[founder], dtype=np.int64)
        change = np.asarray(changes[founder], dtype=np.int64)
        order = np.argsort(event, kind="stable")
        event_parts.append(event[order])
        count_parts.append(np.cumsum(change[order]))
        offsets[founder + 1] = offsets[founder] + len(event)
    events = np.concatenate(event_parts) if event_parts else np.empty(0, dtype=np.int64)
    counts = np.concatenate(count_parts) if count_parts else np.empty(0, dtype=np.int64)
    return _ancestry_mask(events, counts, offsets, founder_count, len(positions))


@kernel(
    overloads=tuple(
        (
            types.ListType(types.Array(types.int8, 2, "C", readonly=panel_readonly)),
            types.ListType(types.int64[::1]),
            types.Array(types.int8, 2, "C", readonly=truth_readonly),
            types.boolean[:, ::1],
            types.int64[:, ::1],
        )
        for panel_readonly in (False, True)
        for truth_readonly in (False, True)
    ),
    parallel=True,
    cache=True,
    nogil=True,
)
def _count_tiles(panels, indices, truth, represented, tasks):
    # Columns: called errors, represented called, represented errors,
    # represented missing. Absent counts follow by exact integer subtraction.
    parts = np.zeros((len(tasks), len(truth), 4), dtype=np.int64)
    missing = np.zeros(len(tasks), dtype=np.int64)
    for task in prange(len(tasks)):
        component, row, left, right = tasks[task]
        calls, index = panels[component], indices[component]
        unknown = 0
        for site in range(left, right):
            unknown += calls[row, site] < 0
        missing[task] = unknown
        for founder in range(len(truth)):
            errors = rep_called = rep_errors = rep_missing = 0
            for site in range(left, right):
                actual_site = index[site]
                call = calls[row, site]
                active = represented[founder, actual_site]
                if call >= 0:
                    error = call != truth[founder, actual_site]
                    errors += error
                    rep_called += active
                    rep_errors += active and error
                else:
                    rep_missing += active
            parts[task, founder, 0] = errors
            parts[task, founder, 1] = rep_called
            parts[task, founder, 2] = rep_errors
            parts[task, founder, 3] = rep_missing
    return parts, missing


@kernel(
    overloads=((types.int64[:, :, ::1], types.int64[::1], types.int64[::1]),), parallel=True, cache=True, nogil=True
)
def _reduce_tiles(parts, missing_parts, row_offsets):
    counts = np.zeros((len(row_offsets) - 1, parts.shape[1], 4), dtype=np.int64)
    missing = np.zeros(len(row_offsets) - 1, dtype=np.int64)
    for row in prange(len(missing)):
        for task in range(row_offsets[row], row_offsets[row + 1]):
            missing[row] += missing_parts[task]
            for founder in range(parts.shape[1]):
                for column in range(4):
                    counts[row, founder, column] += parts[task, founder, column]
    return counts, missing


@kernel(overloads=((types.ListType(types.int64[::1]), types.boolean[:, ::1]),), parallel=True, cache=True, nogil=True)
def _represented_counts(indices, represented):
    counts = np.zeros((len(indices), len(represented)), dtype=np.int64)
    for task in prange(len(indices) * len(represented)):
        component, founder = task // len(represented), task % len(represented)
        total = 0
        for site in indices[component]:
            total += represented[founder, site]
        counts[component, founder] = total
    return counts


@kernel(
    overloads=tuple(
        (
            types.ListType(types.Array(types.int8, 2, "C", readonly=panel_readonly)),
            types.ListType(types.int64[::1]),
            types.Array(types.int8, 2, "C", readonly=truth_readonly),
            types.int64[:, ::1],
            types.float64,
        )
        for panel_readonly in (False, True)
        for truth_readonly in (False, True)
    ),
    parallel=True,
    cache=True,
    nogil=True,
)
def _segment_rows(panels, indices, truth, tasks, switch_cost):
    """Per row, the Viterbi truth-founder path minimising mismatches + cost x switches.

    Returns mismatches and label switches along that path using O(F) forward-only DP
    (carrying mismatch and switch counts directly on each founder state instead of
    an O(sites * F) backpointer table). Ties keep the current label, then the lowest
    founder index. An infinite cost reproduces the whole-component nearest-founder
    error count.
    """
    result = np.zeros((len(tasks), 2), dtype=np.int64)
    founders = truth.shape[0]
    for task in prange(len(tasks)):
        component, row = tasks[task]
        calls, index = panels[component], indices[component]
        sites = calls.shape[1]
        if sites == 0 or founders == 0:
            continue
        cost = np.zeros(founders, dtype=np.float64)
        following = np.empty(founders, dtype=np.float64)
        err = np.zeros(founders, dtype=np.int64)
        next_err = np.empty(founders, dtype=np.int64)
        sw = np.zeros(founders, dtype=np.int64)
        next_sw = np.empty(founders, dtype=np.int64)
        for site in range(sites):
            best = 0
            for founder in range(1, founders):
                if cost[founder] < cost[best]:
                    best = founder
            call = calls[row, site]
            idx_site = index[site]
            best_cost = cost[best]
            best_err = err[best]
            best_sw = sw[best]
            move = best_cost + switch_cost
            for founder in range(founders):
                mismatch = 1 if (call >= 0 and call != truth[founder, idx_site]) else 0
                if move < cost[founder]:
                    following[founder] = move + mismatch
                    next_err[founder] = best_err + mismatch
                    next_sw[founder] = best_sw + (1 if (site > 0 and best != founder) else 0)
                else:
                    following[founder] = cost[founder] + mismatch
                    next_err[founder] = err[founder] + mismatch
                    next_sw[founder] = sw[founder]
            for founder in range(founders):
                cost[founder] = following[founder]
                err[founder] = next_err[founder]
                sw[founder] = next_sw[founder]
        founder = 0
        for other in range(1, founders):
            if cost[other] < cost[founder]:
                founder = other
        result[task, 0] = err[founder]
        result[task, 1] = sw[founder]
    return result


def _segment_panels(panels, indices, truth, switch_cost=SEGMENT_SWITCH_COST):
    """Segment-wise (mismatches, label switches) summed per component."""
    if not panels:
        return np.zeros((0, 2), dtype=np.int64)
    packed_panels, packed_indices, tasks, owners = List(), List(), [], []
    for component, (calls, index) in enumerate(zip(panels, indices, strict=False)):
        packed_panels.append(np.ascontiguousarray(calls, dtype=np.int8))
        packed_indices.append(np.ascontiguousarray(index, dtype=np.int64))
        tasks.extend((component, row) for row in range(len(calls)))
        owners.extend([component] * len(calls))
    rows = _segment_rows(
        packed_panels,
        packed_indices,
        np.ascontiguousarray(truth, dtype=np.int8),
        np.asarray(tasks, dtype=np.int64).reshape(-1, 2),
        float(switch_cost),
    )
    totals = np.zeros((len(panels), 2), dtype=np.int64)
    np.add.at(totals, np.asarray(owners, dtype=np.int64), rows)
    return totals


def _count_panels(panels, indices, truth, represented):
    if not panels:
        return [], [], []
    packed_panels, packed_indices = List(), List()
    tasks, row_offsets, component_offsets = [], [0], [0]
    for component, (calls, index) in enumerate(zip(panels, indices, strict=False)):
        packed_panels.append(np.ascontiguousarray(calls, dtype=np.int8))
        packed_indices.append(np.ascontiguousarray(index, dtype=np.int64))
        for row in range(len(calls)):
            tasks.extend(
                (component, row, left, min(calls.shape[1], left + _SITE_TILE))
                for left in range(0, calls.shape[1], _SITE_TILE)
            )
            row_offsets.append(len(tasks))
        component_offsets.append(component_offsets[-1] + len(calls))
    parts, missing_parts = _count_tiles(
        packed_panels, packed_indices, truth, represented, np.asarray(tasks, dtype=np.int64).reshape(-1, 4)
    )
    counts, missing = _reduce_tiles(parts, missing_parts, np.asarray(row_offsets, dtype=np.int64))
    rep_counts = _represented_counts(packed_indices, represented)
    return (
        [counts[left:right] for left, right in zip(component_offsets[:-1], component_offsets[1:], strict=False)],
        [missing[left:right] for left, right in zip(component_offsets[:-1], component_offsets[1:], strict=False)],
        rep_counts,
    )


def _content_order(calls) -> np.ndarray:
    """Row indices sorted by row content (the calls' bytes): a canonical order, independent of the row labels."""
    return np.asarray(sorted(range(len(calls)), key=lambda row: calls[row].tobytes()), dtype=np.int64)


def _compare_counts(counts, missing, represented_counts, sites, order=None):
    k, f = counts.shape[:2]
    errors = counts[:, :, 0]
    called = sites - missing
    # solve on the rows in content order (``order``), so that exact ties of the assignment are broken
    # by content, never by row label; matches are then listed in the requested row order.
    order = np.arange(k) if order is None else np.asarray(order, dtype=np.int64)
    predicted, actual = linear_sum_assignment((errors + missing[:, None])[order])
    predicted = order[predicted]
    by_row = np.argsort(predicted, kind="stable")
    predicted, actual = predicted[by_row], actual[by_row]
    nearest = np.argmin(errors, axis=1) if k else np.empty(0, dtype=int)
    result = dict(
        founder_rows=k,
        truth_founders=f,
        markers=sites,
        called_alleles=int(called.sum()),
        missing_alleles=int(missing.sum()),
        called_allele_errors=int(errors[np.arange(k), nearest].sum()),
        one_to_one_called_allele_errors=int(errors[predicted, actual].sum()),
        matched_called_alleles=int(called[predicted].sum()),
        unmatched_founder_rows=k - len(predicted),
        unmatched_truth_founders=f - len(actual),
        unmatched_called_alleles=int(called.sum() - called[predicted].sum()),
        truth_alleles=f * sites,
        truth_to_panel_errors_missing=int(
            errors[predicted, actual].sum() + missing[predicted].sum() + (f - len(actual)) * sites
        ),
    )
    result["represented_truth_alleles"] = int(represented_counts.sum())
    result["absent_truth_alleles"] = f * sites - result["represented_truth_alleles"]
    rep_called = int(counts[predicted, actual, 1].sum())
    rep_errors = int(counts[predicted, actual, 2].sum())
    rep_missing = int(counts[predicted, actual, 3].sum() + represented_counts.sum() - represented_counts[actual].sum())
    for label, called_count, error_count, missing_count in (
        ("represented", rep_called, rep_errors, rep_missing),
        (
            "absent",
            result["matched_called_alleles"] - rep_called,
            result["one_to_one_called_allele_errors"] - rep_errors,
            int(missing[predicted].sum() + (f - len(actual)) * sites) - rep_missing,
        ),
    ):
        result[f"{label}_matched_called_alleles"] = called_count
        result[f"{label}_matched_called_errors"] = error_count
        result[f"{label}_truth_to_panel_errors_missing"] = error_count + missing_count
    matches = [
        dict(
            predicted_row=int(row),
            truth_founder=int(founder),
            called_alleles=int(called[row]),
            errors=int(errors[row, founder]),
            missing=int(missing[row]),
        )
        for row, founder in zip(predicted, actual, strict=False)
    ]
    return result, matches


def evaluate_founders(
    panels: Sequence[tuple[np.ndarray, np.ndarray]],
    positions: NDArray[np.int64],
    truth: NDArray[np.int8],
    represented: NDArray[np.bool_],
    *,
    contig: str,
    stage: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare one stage's founder panels of a chromosome with the true founder haplotypes.

    ``panels``: (positions int64 [L_c], calls int8 [K_c, L_c]) per component/block in the stage's order;
    ``positions``: the chromosome's simulated sites; ``truth``: int8 [F, L] complete 0/1 founder haplotypes;
    ``represented``: bool [F, L] (represented_ancestry). Every truth marker counts, including markers outside
    reconstructed spans. Returns (chromosome summary row, component rows, one-to-one match rows); founder keys are
    the row indices.
    """
    positions, truth = np.asarray(positions), np.asarray(truth)
    covered = np.zeros(len(positions), dtype=bool)
    rows: list[dict[str, Any]] = []
    matches: list[dict[str, Any]] = []
    calls_list, indices, spans = [], [], []
    if len(truth) == 0:
        raise InputError("founder truth must not be empty")
    if truth.size and (cast(Callable[[], np.int8], truth.min)() < 0 or cast(Callable[[], np.int8], truth.max)() > 1):
        raise InputError("require -1/0/1 calls and complete 0/1 founder truth")
    if represented.shape != truth.shape:
        raise InputError("ancestry representation mask has the wrong axes")
    for sites, calls in panels:
        sites = np.asarray(sites, dtype=np.int64)
        calls = np.asarray(calls, dtype=np.int8)
        if calls.ndim != 2 or calls.shape[1] != len(sites) or (calls.size and (calls.min() < -1 or calls.max() > 1)):
            raise InputError(f"{contig}/{stage}: founder call and position axes are inconsistent")
        if len(sites) == 0:
            continue
        index = np.searchsorted(positions, sites)
        if np.any(index >= len(positions)) or not np.array_equal(positions[index], sites):
            raise InputError(f"{contig}: founder truth and reconstruction positions differ")
        if np.any(covered[index]):
            raise InputError("evaluated founder components must not overlap")
        covered[index] = True
        calls_list.append(calls)
        indices.append(index)
        spans.append((int(sites[0]), int(sites[-1]), len(sites)))
    counts, missing, rep_counts = _count_panels(calls_list, indices, truth, represented)
    segments = _segment_panels(calls_list, indices, truth)
    for component, (first, last, component_sites) in enumerate(spans):
        metrics, component_matches = _compare_counts(
            counts[component],
            missing[component],
            rep_counts[component],
            component_sites,
            order=_content_order(calls_list[component]),
        )
        # Split nearest-founder errors into wrong alleles under segment-wise
        # labels and the remainder charged for chimeric row segments.
        segment_errors, segment_switches = map(int, segments[component])
        # the segment-wise cost, with one label switch per row charged at every component start after the
        # chromosome's first (module docstring).
        switches = segment_switches + (len(calls_list[component]) if component else 0)
        rows.append(
            dict(
                contig=contig,
                stage=stage,
                component=component,
                first_position=first,
                last_position=last,
                **metrics,
                segment_allele_errors=segment_errors,
                segment_label_switches=segment_switches,
                chimeric_segment_charges=metrics["called_allele_errors"] - segment_errors,
                split_charged_segment_cost=segment_errors + int(SEGMENT_SWITCH_COST * switches),
            )
        )
        matches.extend(
            dict(contig=contig, stage=stage, component=component, founder_key=str(match["predicted_row"]), **match)
            for match in component_matches
        )
    summary = dict(
        contig=contig,
        stage=stage,
        components=len(rows),
        markers=len(positions),
        reconstructed_markers=int(covered.sum()),
        uncovered_markers=int((~covered).sum()),
        min_founder_rows=min((r["founder_rows"] for r in rows), default=0),
        max_founder_rows=max((r["founder_rows"] for r in rows), default=0),
        truth_founders=len(truth),
        truth_alleles=int(truth.size),
        represented_truth_alleles=int(represented.sum()),
        absent_truth_alleles=int((~represented).sum()),
        **{key: sum(row[key] for row in rows) for key in _SUMMED},
    )
    summary["truth_to_panel_errors_missing"] += len(truth) * int((~covered).sum())
    summary["represented_truth_to_panel_errors_missing"] += int(represented[:, ~covered].sum())
    summary["absent_truth_to_panel_errors_missing"] += int((~represented[:, ~covered]).sum())
    summary["called_errors_per_million"] = (
        1e6 * summary["called_allele_errors"] / summary["called_alleles"] if summary["called_alleles"] else None
    )
    summary["one_to_one_errors_per_million"] = (
        1e6 * summary["one_to_one_called_allele_errors"] / summary["matched_called_alleles"]
        if summary["matched_called_alleles"]
        else None
    )
    for key in (
        "segment_allele_errors",
        "segment_label_switches",
        "chimeric_segment_charges",
        "split_charged_segment_cost",
    ):
        summary[key] = sum(row[key] for row in rows)
    return summary, rows, matches
