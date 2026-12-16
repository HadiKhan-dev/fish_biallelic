"""Release founder intervals and calls from evaluated assembly alternatives.

Owns carrier masking, continuity cuts, ambiguity masks and identity flag mapping.
Does not read records, clocks or formatting options. Evaluated source-row paths
are the only evidence for cuts and content withholding (U16).
Method: docs/methods/assembly.md#u16.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cache
from heapq import heappop, heappush
from operator import itemgetter
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from haplotype_reconstruction.contracts.assembly import (
    FounderIdentityFlag,
    FounderRelease,
    ReleaseAxes,
    ReleaseFamily,
    ReleaseSegment,
)
from haplotype_reconstruction.contracts.panels import FounderComponent, partner_changes
from haplotype_reconstruction.contracts.roles import freeze_value
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.shared.alleles import complement_calls


# Release contract statuses, recorded independently of tuning parameters.
COUNT_UNVERIFIED = "count_unverified"
UNRESOLVED_SEARCH = "unresolved_search"
RECORDED = "recorded"
UNRESOLVED_JOINT_BUDGET = "unresolved_joint_budget"
UNRESOLVED_BRANCH_BUDGET = "unresolved_branch_budget"
UNRESOLVED_REPLAY_BUDGET = "unresolved_replay_budget"

# Release-family contract strings; preserve their spelling in recorded payloads.
ALLELE_CONTENT_AMBIGUITY = "allele_content_ambiguity"
CONTINUATION_NOT_PERFORMED = "continuation_not_performed"
CONTINUATION_UNVERIFIED = "continuation_unverified"
CONTINUITY_AMBIGUITY = "continuity_ambiguity"
COUNT_PRIOR_CORRESPONDENCE_UNVERIFIED = "count_prior_correspondence_unverified"
EQUAL_F = "equal_F"
EVALUATED_OVERFLOW_CONTENT_AMBIGUITY = "evaluated_overflow_content_ambiguity"
EVALUATED_OVERFLOW_CONTINUITY_AMBIGUITY = "evaluated_overflow_continuity_ambiguity"
EVALUATED_PREPARED_ROW_MULTIPLICITY = "evaluated_prepared_row_multiplicity"
EVALUATED_PRIOR_TIE = "evaluated_prior_tie"
EXACT_ANCHORS_WITH_UNMATCHED_MULTIPLICITY_FALLBACK = "exact_anchors_with_unmatched_multiplicity_fallback"
EXACT_COMMON_PATH_ANCHOR = "exact_common_path_anchor"
FINAL_CORRESPONDENCE_NOT_ESTABLISHED = "final_correspondence_not_established"
MINIMUM_SWITCH_PRIOR_UNVERIFIED = "minimum_switch_prior_unverified"
OBSERVED_CONTENT_MEET_WITH_UNMAPPED_RESIDUAL = "observed_content_meet_with_unmapped_residual"
OBSERVED_SOURCE_CONTENT_MEET = "observed_source_content_meet"
PREPARED_ALLELES_UNAVAILABLE = "prepared_alleles_unavailable"
SMALLER_K = "smaller_k"
SOURCE_CONTINUITY_DISAGREEMENT = "source_continuity_disagreement"
SOURCE_LOCAL_CONTENT_DISAGREEMENT = "source_local_content_disagreement"
UNIQUE_EVALUATED_PRIOR_WINNER = "unique_evaluated_prior_winner"
UNPERFORMED_COUNT_VERIFICATION = "unperformed_count_verification"
UNRESOLVED_FINAL_CORRESPONDENCE = "unresolved_final_correspondence"


def _same_multiset(values) -> bool:
    first = sorted(values[0])
    return all(sorted(rows) == first for rows in values[1:])


def _scan_cuts(panels, start, stop, reverse=False):
    """Greedy maximal common intervals, with exact incremental path codes (O(B A K log K))."""
    codes = [[0] * len(panel) for panel in panels]
    cuts = []
    previous = None
    for block in range(stop - 1, start - 1, -1) if reverse else range(start, stop):
        mapping = {}
        extended = []
        for panel, row_codes in zip(panels, codes, strict=False):
            extended.append(
                [
                    mapping.setdefault((code, int(row)), len(mapping))
                    for code, row in zip(row_codes, panel[:, block], strict=False)
                ]
            )
        if previous is not None and not _same_multiset(extended):
            cuts.append(block + 1 if reverse else block)
            # Every single-block multiset agrees in this run; reset after the cut.
            mapping = {}
            extended = [[mapping.setdefault(int(row), len(mapping)) for row in panel[:, block]] for panel in panels]
        codes = extended
        previous = block
    return sorted(cuts)


def continuity(panels):
    """(cuts, uncertainty block-boundary intervals, local-content-ambiguous blocks).

    Cuts are relative to the source span. Content-disagreeing blocks are isolated; other
    intervals agree up to a single whole-row permutation, including duplicate rows.
    """
    panels = tuple(np.asarray(panel, dtype=np.int32) for panel in panels)
    if not panels:
        return (), (), ()
    blocks = panels[0].shape[1]
    bad = [block for block in range(blocks) if not _same_multiset([panel[:, block].tolist() for panel in panels])]
    cuts = {edge for block in bad for edge in (block, block + 1) if 0 < edge < blocks}
    intervals = []
    start = 0
    for stop in [*bad, blocks]:
        if stop > start:
            left = _scan_cuts(panels, start, stop)
            right = _scan_cuts(panels, start, stop, reverse=True)
            cuts.update(left)
            cuts.update(right)
            # Both greedy scans give minimum-cardinality partitions of hereditary
            # common intervals; pair corresponding extremal boundaries.
            intervals.extend((min(a, b), max(a, b)) for a, b in zip(left, right, strict=False))
        start = stop + 1
    return tuple(sorted(cuts)), tuple(intervals), tuple(bad)


def _continuation_record(family, common, lo, hi, panel, positions, offsets, final_mismatch):
    """Observed source-family differences, distinct from unverified final correspondence.

    Prepared-row paths share the assembly's atomic catalogue. Their local multisets
    and continuity intervals describe the evaluated source choices, not final allele
    errors. Never infer a final row mapping from an approximate alignment.
    """
    start = int(family["start"])
    values = [np.asarray(value, dtype=np.int32) for value in family.get("panels", ())]
    canonical = sorted(tuple(sorted(tuple(map(int, row)) for row in value)) for value in values)
    observed = []

    def interval(a, b, kind, boundary=False):
        first, last = int(offsets[a - panel.start]), int(offsets[b - panel.start])
        if boundary:
            first, last = max(0, first - 1), min(len(positions) - 1, last)
        else:
            last = max(first, last - 1)
        return dict(
            kind=kind,
            block_start=int(a),
            block_stop=int(b),
            uncertainty_interval=[int(positions[first]), int(positions[last])],
        )

    if values:
        clipped = [value[:, lo - start : hi - start] for value in values]
        _, boundaries, bad = continuity(clipped)
        for a, b in boundaries:
            observed.append(interval(lo + a, lo + b, SOURCE_CONTINUITY_DISAGREEMENT, True))
        # Adjacent content-disagreeing blocks describe one observed source interval.
        runs = []
        for block in bad:
            if runs and block == runs[-1][1]:
                runs[-1][1] += 1
            else:
                runs.append([block, block + 1])
        observed.extend(interval(lo + a, lo + b, SOURCE_LOCAL_CONTENT_DISAGREEMENT) for a, b in runs)
    observed.sort(key=lambda value: (value["block_start"], value["block_stop"], value["kind"]))
    source_status = family.get("status")
    cause = (
        FINAL_CORRESPONDENCE_NOT_ESTABLISHED
        if final_mismatch
        else family.get("cause") or family.get("reason") or CONTINUATION_NOT_PERFORMED
    )
    return dict(
        common,
        status=CONTINUATION_UNVERIFIED,
        unresolved_search=True,
        cause=cause,
        source_status=source_status,
        source_reason=family.get("source_reason", family.get("reason")),
        source_fit=family.get("source_fit"),
        block_start=int(lo),
        block_stop=int(hi),
        uncertainty_interval=interval(lo, hi, "scope")["uncertainty_interval"],
        scope=dict(
            source_level=family.get("source_level"),
            source_start=int(family["start"]),
            source_stop=int(family["stop"]),
            source_decision=family.get("source_decision"),
        ),
        **(
            {
                "window_domains": family["window_domains"],
                "domain_basis": family.get("domain_basis"),
                "window_domains_scope": family.get("window_domains_scope"),
            }
            if "window_domains" in family
            else {}
        ),
        evaluated_source_panels=canonical,
        evaluated_source_founder_counts=[len(value) for value in canonical],
        local_disagreement_intervals=observed,
        disagreement_basis="evaluated source prepared-row paths; final correspondence unverified",
    )


def budget_overflow(family):
    """Only evaluated biological families stopped by a joint/search budget qualify."""
    if family.get(COUNT_UNVERIFIED) or family.get("status") == COUNT_UNVERIFIED:
        return False
    reasons = {family.get(key) for key in ("reason", "status", "cause", "source_reason")}
    return bool(reasons & {UNRESOLVED_JOINT_BUDGET, UNRESOLVED_BRANCH_BUDGET, UNRESOLVED_REPLAY_BUDGET})


def _overflow_prior_family(family):
    """The complete evaluated class in which a convention may choose a representative.

    A unique smaller-count or exact-switch prior winner cannot flip. Missing switch
    evidence is not an invitation to invent that prior or withhold its competitors.
    All original alternatives remain in the surrounding continuation sidecar.
    """
    panels = tuple(family.get("panels", ()))
    prior = str(family.get("representative_prior", "")).lower()
    indices = list(range(len(panels)))
    if indices and SMALLER_K in prior:
        minimum = min(len(panels[index]) for index in indices)
        indices = [index for index in indices if len(panels[index]) == minimum]
    diagnostic = dict(
        prior=family.get("representative_prior"), evaluated_panels=len(panels), eligible_panels=len(indices)
    )
    if len(indices) <= 1:
        return (), dict(diagnostic, status=UNIQUE_EVALUATED_PRIOR_WINNER)
    if len({len(panels[index]) for index in indices}) != 1:
        return (), dict(diagnostic, status=COUNT_PRIOR_CORRESPONDENCE_UNVERIFIED)
    if "switch" in prior:
        switches = family.get("minimum_switches")
        if switches is None or len(switches) != len(panels) or any(switches[i] is None for i in indices):
            return (), dict(diagnostic, status=MINIMUM_SWITCH_PRIOR_UNVERIFIED)
        minimum = min(int(switches[index]) for index in indices)
        indices = [index for index in indices if int(switches[index]) == minimum]
        diagnostic.update(eligible_panels=len(indices), exact_minimum_switches=minimum)
    if len(indices) <= 1:
        return (), dict(diagnostic, status=UNIQUE_EVALUATED_PRIOR_WINNER)
    return tuple(panels[index] for index in indices), dict(diagnostic, status=EVALUATED_PRIOR_TIE)


def _overflow_content(family, lo, hi, panel, prepared_alleles, nominal_component):
    """Observed local-content meet, with exact prepared-row provenance.

    Equal path anchors outside content-disagreeing blocks separate independent source
    founders when possible. If a later path no longer has such an anchor, all source
    groups containing its exact local prepared ID remain possible. Their union is
    deliberately conservative; it is not an inferred final row correspondence.
    Newly introduced local IDs have no evaluated source correspondence and stay flagged.
    """
    start = int(family["start"])
    eligible, prior = _overflow_prior_family(family)
    diagnostic = dict(
        status=OBSERVED_SOURCE_CONTENT_MEET,
        prior_evaluation=prior,
        basis="exact immutable prepared-row IDs; agreeing source-path anchors when available",
        residual_scope="unperformed continuations outside observed local disagreements remain unverified",
        local_groups=[],
        unmapped_local_ids=[],
    )
    if prepared_alleles is None:
        diagnostic["status"] = PREPARED_ALLELES_UNAVAILABLE
        return (), diagnostic
    if len(eligible) < 2:
        diagnostic["status"] = prior["status"]
        return (), diagnostic
    width = hi - lo
    clip_lo, clip_hi = lo - start, hi - start
    canonical = sorted(tuple(sorted(map(tuple, np.asarray(value, dtype=np.int32).tolist()))) for value in eligible)
    n_paths = len(canonical)
    clipped_rows = [tuple(row[clip_lo:clip_hi] for row in value) for value in canonical]
    paths = tuple(np.asarray(value, dtype=np.int32).reshape(len(value), width) for value in clipped_rows)
    source_cuts, intervals, bad = continuity(paths)
    nominal_paths = np.asarray(nominal_component.rows, dtype=np.int32)[:, lo - panel.start : hi - panel.start]
    final_key = tuple(sorted(map(tuple, nominal_paths.tolist())))
    full_span = clip_lo == 0 and (not canonical[0] or clip_hi == len(canonical[0][0]))
    direct = any((value if full_span else tuple(sorted(value))) == final_key for value in clipped_rows)
    # A whole-row permutation gives an exact final correspondence for continuity.
    # Without it, local ID content remains measurable but long-range rows do not.
    diagnostic["continuity_cuts"] = [lo + cut for cut in source_cuts] if direct else []
    diagnostic["continuity_intervals"] = [[lo + a, lo + b] for a, b in intervals] if direct else []
    if not bad:
        return (), diagnostic
    bad_set = set(bad)
    anchors = [block for block in range(width) if block not in bad_set]
    groups: dict[tuple[int, ...], dict[int, list[tuple[int, ...]]]] = {}
    if anchors:
        for index, value in enumerate(clipped_rows):
            for row in value:
                key = tuple(row[block] for block in anchors)
                groups.setdefault(key, {}).setdefault(index, []).append(row)
    else:
        empty_group = {index: list(value) for index, value in enumerate(clipped_rows) if value}
        if empty_group:
            groups[()] = empty_group
    # Hoist anchor ordering, integer group index, and multiplicity slots once outside the bad-block loop.
    ordered_groups = []
    anchor_to_gidx: dict[tuple[int, ...], int] = {}
    for g_idx, (anchor, by_panel) in enumerate(sorted(groups.items())):
        anchor_to_gidx[anchor] = g_idx
        per_panel = list(by_panel.items())
        if len(per_panel) < n_paths:
            missing = True
        else:
            first_len = len(per_panel[0][1])
            missing = any(len(rows) != first_len for _, rows in per_panel[1:])
        ordered_groups.append((list(anchor), per_panel, missing, [None]))
    n_groups = len(ordered_groups)
    nominal_rows = np.asarray(panel.rows, dtype=np.int32)[:, lo - panel.start : hi - panel.start].tolist()
    nominal_gidx = [
        anchor_to_gidx.get(tuple(row[block] for block in anchors) if anchors else (), -1)
        for row in nominal_rows
    ]
    updates = []
    unmapped: set[tuple[int, int]] = set()
    for local in bad:
        block = lo + local
        alleles = np.asarray(prepared_alleles[block], dtype=np.int8)
        n_sites = alleles.shape[1]
        all_true = np.ones(n_sites, dtype=bool)
        observed_ids: set[int] = set()
        anchor_ids: list[set[int]] = []
        variant_by_anchor: list[tuple[set[int], np.ndarray] | None] = [None] * n_groups
        by_id: dict[int, np.ndarray | list[np.ndarray]] = {}
        for g_idx, (anchor_list, per_panel, missing, mult_slot) in enumerate(ordered_groups):
            first_cnt: dict[int, int] = {}
            seen_panels: dict[int, int] = {}
            varying: set[int] = set()
            for _, rows in per_panel:
                if len(rows) == 1:
                    rid = rows[0][local]
                    prev = first_cnt.get(rid)
                    if prev is None:
                        first_cnt[rid] = 1
                        seen_panels[rid] = 1
                    else:
                        seen_panels[rid] += 1
                        if prev != 1:
                            varying.add(rid)
                else:
                    for rid, cnt in Counter(r[local] for r in rows).items():
                        prev = first_cnt.get(rid)
                        if prev is None:
                            first_cnt[rid] = cnt
                            seen_panels[rid] = 1
                        else:
                            seen_panels[rid] += 1
                            if cnt != prev:
                                varying.add(rid)
            group_rids = set(seen_panels)
            anchor_ids.append(group_rids)
            observed_ids.update(group_rids)
            ids = sorted(rid for rid, seen in seen_panels.items() if seen < n_paths or rid in varying)
            if not ids:
                continue
            # A missing member is observed biological count/content ambiguity,
            # not a missing computation. Equal-size groups compare actual alleles.
            if missing:
                disagree = all_true
                n_disagree = n_sites
            else:
                data = alleles[ids]
                disagree = np.any(data != data[0], axis=0)
                n_disagree = int(np.count_nonzero(disagree))
            variant_by_anchor[g_idx] = (set(ids), disagree)
            for rid in ids:
                cur = by_id.get(rid)
                if cur is all_true:
                    continue
                if disagree is all_true:
                    by_id[rid] = all_true
                elif cur is None:
                    by_id[rid] = [disagree]
                else:
                    cur.append(disagree)
            mult = mult_slot[0]
            if mult is None:
                if not missing:
                    mult = [len(per_panel[0][1])] * n_paths
                else:
                    mult = [0] * n_paths
                    for idx, rows in per_panel:
                        mult[idx] = len(rows)
                mult_slot[0] = mult
            diagnostic["local_groups"].append(
                dict(
                    block=block,
                    source_anchor=anchor_list,
                    varying_prepared_ids=ids,
                    source_multiplicities=mult,
                    evaluated_absence=missing,
                    disagreeing_sites=n_disagree,
                )
            )
        merged_by_id: dict[int, np.ndarray] = {}
        mask = np.zeros((len(nominal_rows), n_sites), dtype=bool)
        for row_idx, (path_row, g_idx) in enumerate(zip(nominal_rows, nominal_gidx, strict=True)):
            identity = path_row[local]
            if identity not in observed_ids:
                unmapped.add((block, identity))
                continue
            # An exact source anchor that contains this ID establishes its own
            # group, even when that group is invariant and another group is not.
            if g_idx >= 0 and identity in anchor_ids[g_idx]:
                entry = variant_by_anchor[g_idx]
                if entry is not None and identity in entry[0]:
                    mask[row_idx] |= entry[1]
                continue
            merged = merged_by_id.get(identity)
            if merged is None:
                raw = by_id.get(identity)
                if raw is None:
                    continue
                if raw is all_true:
                    merged = all_true
                elif len(raw) == 1:
                    merged = raw[0]
                else:
                    merged = np.logical_or.reduce(raw)
                merged_by_id[identity] = merged
            mask[row_idx] |= merged
        if np.any(mask):
            updates.append((block, mask))
    diagnostic["unmapped_local_ids"] = [
        dict(block=block, prepared_id=identity) for block, identity in sorted(unmapped)
    ]
    if diagnostic["unmapped_local_ids"]:
        diagnostic["status"] = OBSERVED_CONTENT_MEET_WITH_UNMAPPED_RESIDUAL
    return tuple(updates), diagnostic


def _terminal_anchor_masks(paths, panel, lo, hi, bad, prepared_alleles):
    """Exact same-count terminal correspondence, or the existing conservative fallback.

    Removing all locally disputed blocks leaves invariant source path anchors. Every
    anchor must identify exactly one row in every evaluated panel, and the anchor sets
    must agree. This is an equality proof, not a distance or assignment optimization.
    Displayed rows are located by their own exact anchors and immutable local IDs;
    painting relabelling that destroys this correspondence keeps the fallback mask.
    """
    if prepared_alleles is None or not bad or len({len(path) for path in paths}) != 1:
        return {}
    bad_set = set(bad)
    good = [block for block in range(hi - lo) if block not in bad_set]
    if not good:
        return {}
    n_rows = len(paths[0])
    aligned_rows: list[list[np.ndarray]] = [[row] for row in paths[0]]
    anchor_id: dict[tuple[int, ...], int] = {}
    for idx, row in enumerate(paths[0]):
        anchor = tuple(map(int, row[good]))
        if anchor in anchor_id:
            return {}
        anchor_id[anchor] = idx
    for path_num, path in enumerate(paths[1:], start=1):
        for row in path:
            idx = anchor_id.get(tuple(map(int, row[good])))
            if idx is None or len(aligned_rows[idx]) != path_num:
                return {}
            aligned_rows[idx].append(row)
    aligned_tuples = [tuple(group) for group in aligned_rows]
    displayed = np.asarray(panel.rows)[:, lo - panel.start : hi - panel.start]
    displayed_rows = [
        aligned_tuples[idx] if n_rows and (idx := anchor_id.get(tuple(map(int, row[good])))) is not None else None
        for row in displayed
    ]
    result = {}
    for local in bad:
        alleles = np.asarray(prepared_alleles[lo + local], dtype=np.int8)
        matched = np.zeros(len(displayed), dtype=bool)
        mask = np.zeros((len(displayed), alleles.shape[1]), dtype=bool)
        for index, (row, aligned) in enumerate(zip(displayed, displayed_rows, strict=True)):
            if aligned is None:
                continue
            identities = [int(src[local]) for src in aligned]
            if int(row[local]) not in identities:
                continue
            data = alleles[identities]
            matched[index] = True
            # LOCAL1 requires every evaluated alternative to supply the retained
            # allele. Even unanimous source missingness cannot justify a refit fill.
            mask[index] = np.any(data < 0, axis=0) | np.any(data != data[0], axis=0)
        result[local] = (matched, mask)
    return result


def _terminal_shared_rows(paths, panel, lo, hi):
    """Unique full paths shared by every unequal-count terminal member (LOCAL2).

    The caller supplies the entire evaluated source span, never a clipped fragment.
    Exact immutable prepared-row sequences establish partial correspondence even
    when other paths have different local multiplicities. Duplicates do not qualify.
    """
    counts = [Counter(tuple(map(int, row)) for row in path) for path in paths]
    shared = {row for row, count in counts[0].items() if count == 1 and all(other[row] == 1 for other in counts[1:])}
    displayed = np.asarray(panel.rows)[:, lo - panel.start : hi - panel.start]
    return np.asarray([tuple(map(int, row)) in shared for row in displayed], dtype=bool)


def _sweep_overlaps(spans, entries, *, include_empty_points: bool = False):
    """Return entries overlapping each ``(start, stop)`` span in original entry order."""
    n_spans = len(spans)
    if n_spans == 0 or not entries:
        return [[] for _ in range(n_spans)]
    nonempty = []
    points = []
    for order_idx, a, b, payload in entries:
        if a < b:
            nonempty.append((a, b, order_idx, payload))
        elif include_empty_points and a == b:
            points.append((a, order_idx, payload))
    nonempty.sort(key=lambda item: (item[0], item[2]))
    if points:
        points.sort(key=lambda item: (item[0], item[1]))
    span_order = sorted(range(n_spans), key=lambda i: (spans[i][0], spans[i][1], i))
    results: list[list[Any]] = [[] for _ in range(n_spans)]
    active: list[tuple[int, int, Any]] = []
    cursor = 0
    pt_cursor = 0
    n_nonempty = len(nonempty)
    n_points = len(points)
    for s_idx in span_order:
        start, stop = spans[s_idx]
        if start >= stop:
            continue
        while active and active[0][0] <= start:
            heappop(active)
        while cursor < n_nonempty and nonempty[cursor][0] < start:
            _, b, order_idx, payload = nonempty[cursor]
            cursor += 1
            if b > start:
                heappush(active, (b, order_idx, payload))
        hits = [(order_idx, payload) for _, order_idx, payload in active]
        j = cursor
        while j < n_nonempty and nonempty[j][0] < stop:
            hits.append((nonempty[j][2], nonempty[j][3]))
            j += 1
        if points:
            while pt_cursor < n_points and points[pt_cursor][0] < start:
                pt_cursor += 1
            pj = pt_cursor
            while pj < n_points and points[pj][0] <= stop:
                hits.append((points[pj][1], points[pj][2]))
                pj += 1
        if len(hits) > 1:
            hits.sort(key=itemgetter(0))
        results[s_idx] = [payload for _, payload in hits]
    return results


def _sort_continuation(continuation: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort continuation records by scalar keys first, calling ``repr`` on panels only for ties."""
    if len(continuation) <= 1:
        return continuation
    keyed = [
        (
            (
                entry["source_start"],
                entry["source_stop"],
                str(entry["source_level"]),
                str(entry["source_decision"]),
                entry["cause"],
                str(entry["source_fit"]),
                str(entry["representative_prior"]),
            ),
            idx,
            entry,
        )
        for idx, entry in enumerate(continuation)
    ]
    keyed.sort(key=lambda item: (item[0], item[1]))
    run_start = 0
    n_items = len(keyed)
    while run_start < n_items:
        base_key = keyed[run_start][0]
        run_end = run_start + 1
        while run_end < n_items and keyed[run_end][0] == base_key:
            run_end += 1
        if run_end - run_start > 1:
            keyed[run_start:run_end] = sorted(
                keyed[run_start:run_end],
                key=lambda item: (repr(item[2]["evaluated_source_panels"]), item[1]),
            )
        run_start = run_end
    return [item[2] for item in keyed]


def release_founders(
    component_panels: Sequence[ReleaseAxes],
    panels: Sequence[tuple[NDArray[np.int64], NDArray[np.int8]]],
    alternatives: Sequence[ReleaseFamily | Mapping[str, Any]],
    *,
    unobserved_masks: Sequence[NDArray[np.bool_]] | None = None,
    nominal_components: Sequence[FounderComponent] | None = None,
    source_components: Sequence[FounderComponent | None] | None = None,
    source_rows: Sequence[NDArray[np.int32] | None] | None = None,
    source_origin: Sequence[NDArray[np.int32] | None] | None = None,
    prepared_alleles: Sequence[NDArray[np.int8]] | None = None,
    identity_paths: Sequence[tuple[int, NDArray[np.int64], NDArray[np.int64], NDArray[np.int32]]] = (),
    refit_ambiguous_alleles: int = 0,
    search_alleles_reversed: bool = False,
) -> FounderRelease:
    """Slice already carrier-masked painted/refit panels at final assembly ambiguity.

    ``component_panels`` supplies painted rows and atomic offsets; ``panels`` supplies the
    same axes after existing export masks. Withheld counts use the original carrier masks.
    The returned segment metadata includes rows on which r5 filling must remain disabled.
    After a tail exchange, ``source_components`` and ``source_rows`` supply the entry assembly
    and displayed paths for family decisions. ``source_origin[k, b]`` for that component
    gives the source displayed row carried by final displayed row k in block b.
    """
    metadata: list[dict[str, Any]]
    paths: tuple[np.ndarray, ...] | np.ndarray
    released, counts, metadata = [], [], []
    ambiguity_table: list[Mapping[str, Any]] = []
    continuation_table: list[Mapping[str, Any]] = []
    count_table: list[Mapping[str, Any]] = []
    freeze_seen: dict[int, tuple[Any, Any]] = {}
    total_breaks = total_hidden = 0
    unverified_sources = set()
    alternatives = tuple(f if isinstance(f, ReleaseFamily) else ReleaseFamily.from_mapping(f) for f in alternatives)
    n_components = min(len(component_panels), len(panels))
    comp_alts = _sweep_overlaps(
        [(int(component_panels[i].start), int(component_panels[i].stop)) for i in range(n_components)],
        [(i, int(f["start"]), int(f["stop"]), (i, f)) for i, f in enumerate(alternatives)],
    )
    for source, (panel, (positions, calls)) in enumerate(zip(component_panels, panels, strict=False)):
        positions, calls = np.asarray(positions), np.asarray(calls)
        offsets = np.append(np.asarray(panel.atomic_offsets, dtype=np.int64), len(positions))
        cuts = {panel.start, panel.stop}
        hidden = np.zeros(calls.shape, dtype=bool)
        details: list[dict[str, Any]]
        details, verification, continuation = [], [], []
        # r5 rows are disabled where a local row's content/correspondence was withheld.
        blocked = np.zeros((len(calls), panel.stop - panel.start), dtype=bool)
        nominal_component = panel if nominal_components is None else nominal_components[source]
        if source_components is not None and (entry_component := source_components[source]) is not None:
            nominal_component = entry_component
        displayed = None if source_rows is None else source_rows[source]
        family_panel = panel if displayed is None else replace(panel, rows=displayed)
        for family_index, family in comp_alts[source]:
            source_start, source_stop = int(family["start"]), int(family["stop"])
            lo, hi = max(panel.start, source_start), min(panel.stop, source_stop)
            if family.get(COUNT_UNVERIFIED, False) or family.get("status") == COUNT_UNVERIFIED:
                a, b = offsets[lo - panel.start], offsets[hi - panel.start]
                capped = family.get("combinations_capped")
                if capped is None and isinstance(family.get("shadow"), Mapping):
                    capped = family["shadow"].get("combinations_capped")
                entry = dict(
                    status=COUNT_UNVERIFIED,
                    cause=family.get("cause", UNPERFORMED_COUNT_VERIFICATION),
                    source_level=family.get("source_level"),
                    source_decision=family.get("source_decision"),
                    source_start=source_start,
                    source_stop=source_stop,
                    block_start=int(lo),
                    block_stop=int(hi),
                    scope=family.get("scope"),
                    domain_size=family.get("domain_size"),
                    evaluated=family.get("evaluated"),
                    uncertainty_interval=[int(positions[a]), int(positions[b - 1])],
                )
                if capped is not None:
                    entry["combinations_capped"] = bool(capped)
                verification.append(entry)
                continue
            unknown = bool(family.get("unresolved_search", False))
            final_mismatch = False
            if not unknown and family.get("panels"):
                final_rows = np.asarray(nominal_component.rows, dtype=np.int32)[:, lo - panel.start : hi - panel.start]
                final_key = sorted(row.tobytes() for row in final_rows)
                final_mismatch = not any(
                    final_key
                    == sorted(
                        row.tobytes()
                        for row in np.asarray(value, dtype=np.int32)[:, lo - source_start : hi - source_start]
                    )
                    for value in family["panels"]
                )
                unknown = final_mismatch
            common = dict(
                reason=family["reason"],
                source_level=family.get("source_level"),
                source_decision=family.get("source_decision"),
                source_start=source_start,
                source_stop=source_stop,
                alternative_count=len(family.get("panels", ())),
                representative_prior=family.get("representative_prior"),
                unresolved_search=unknown,
                status=(
                    UNRESOLVED_FINAL_CORRESPONDENCE
                    if final_mismatch
                    else family.get("status", UNRESOLVED_SEARCH if unknown else EQUAL_F)
                ),
            )

            def annotate(
                a,
                b,
                kind,
                *,
                boundary=False,
                offsets=offsets,
                panel=panel,
                positions=positions,
                details=details,
                common=common,
            ):
                # Boundary coordinates bracket all possible cuts using observed SNPs.
                first = offsets[max(0, a - panel.start)]
                last = offsets[min(panel.stop, b) - panel.start]
                if boundary:
                    first = max(0, first - 1)
                    last = min(len(positions) - 1, last)
                else:
                    last = max(first, last - 1)
                details.append(
                    dict(
                        common,
                        kind=kind,
                        block_start=int(a),
                        block_stop=int(b),
                        uncertainty_interval=[int(positions[first]), int(positions[last])],
                    )
                )

            if unknown or not family.get("panels"):
                unverified_sources.add(family_index)
                source_record = _continuation_record(family, common, lo, hi, panel, positions, offsets, final_mismatch)
                if budget_overflow(family):
                    updates, observation = _overflow_content(
                        family,
                        lo,
                        hi,
                        family_panel,
                        prepared_alleles,
                        nominal_component,
                    )
                    source_record["overflow_release"] = observation
                    cuts.update(observation.get("continuity_cuts", ()))
                    for a, b in observation.get("continuity_intervals", ()):
                        annotate(a, b, EVALUATED_OVERFLOW_CONTINUITY_AMBIGUITY, boundary=True)
                    for block, mask in updates:
                        a, b = offsets[block - panel.start : block - panel.start + 2]
                        hidden[:, a:b] |= mask
                        blocked[:, block - panel.start] |= np.any(mask, axis=1)
                        cuts.update((block, block + 1))
                        annotate(block, block + 1, EVALUATED_OVERFLOW_CONTENT_AMBIGUITY)
                continuation.append(source_record)
                continue
            paths = tuple(
                np.asarray(value, dtype=np.int32)[:, lo - source_start : hi - source_start]
                for value in family["panels"]
            )
            family_cuts, intervals, bad = continuity(paths)
            exact_masks = _terminal_anchor_masks(paths, family_panel, lo, hi, bad, prepared_alleles)
            shared_rows = None
            if (
                prepared_alleles is not None
                and len({len(path) for path in paths}) > 1
                and lo == source_start
                and hi == source_stop
            ):
                shared_rows = _terminal_shared_rows(paths, family_panel, lo, hi)
            cuts.update(lo + cut for cut in family_cuts)
            for a, b in intervals:
                annotate(lo + a, lo + b, CONTINUITY_AMBIGUITY, boundary=True)
            for local in bad:
                block = lo + local
                cuts.update((block, block + 1))
                memberships = [Counter(path[:, local].tolist()) for path in paths]
                nominal = np.asarray(family_panel.rows)[:, block - panel.start]
                # Varying multiplicity leaves duplicate ownership undetermined in
                # every representative, including one with only the minimum count.
                # Conditioning this test on the nominal count is asymmetric.
                unmatched = np.asarray([len({m[int(row)] for m in memberships}) > 1 for row in nominal], dtype=bool)
                a, b = offsets[block - panel.start : block - panel.start + 2]
                mask = np.broadcast_to(unmatched[:, None], (len(unmatched), b - a)).copy()
                matched, exact = exact_masks.get(local, (None, None))
                if matched is not None:
                    mask[matched] = exact[matched]
                if shared_rows is not None:
                    # Family-local protection precedes the union: no independent
                    # family, carrier mask or r5 veto can be cleared. Missing source
                    # alleles still cannot authorize a downstream refit fill.
                    source_calls = np.asarray(cast(Sequence[NDArray[np.int8]], prepared_alleles)[block], dtype=np.int8)
                    mask[shared_rows] = source_calls[nominal[shared_rows]] < 0
                blocked[:, block - panel.start] |= np.any(mask, axis=1)
                hidden[:, a:b] |= mask
                annotate(block, block + 1, ALLELE_CONTENT_AMBIGUITY)
                details[-1]["allele_mask_basis"] = (
                    EXACT_COMMON_PATH_ANCHOR
                    if matched is not None and np.all(matched)
                    else EXACT_ANCHORS_WITH_UNMATCHED_MULTIPLICITY_FALLBACK
                    if matched is not None and np.any(matched)
                    else EVALUATED_PREPARED_ROW_MULTIPLICITY
                )
        carried = None if source_origin is None else source_origin[source]
        if carried is not None:
            # Each block gathers from its own source slice, before final segment ordering.
            for block, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
                hidden[:, a:b] = hidden[carried[:, block], a:b]
            blocked = np.take_along_axis(blocked, carried, axis=0)
        details.sort(
            key=lambda entry: (
                entry["uncertainty_interval"],
                entry["kind"],
                entry["source_start"],
                entry["source_stop"],
                str(entry["source_level"]),
                entry["reason"],
                entry["status"],
                str(entry["representative_prior"]),
                entry["alternative_count"],
                str(entry["source_decision"]),
            )
        )
        verification.sort(
            key=lambda entry: (
                entry["source_start"],
                entry["source_stop"],
                str(entry["source_level"]),
                str(entry["source_decision"]),
                entry["cause"],
                str(entry["scope"]),
                str(entry["domain_size"]),
                bool(entry.get("combinations_capped", False)),
                str(entry["evaluated"]),
            )
        )
        continuation = _sort_continuation(continuation)
        amb_base = len(ambiguity_table)
        ambiguity_table.extend(freeze_value(entry, seen=freeze_seen) for entry in details)
        cont_base = len(continuation_table)
        continuation_table.extend(freeze_value(entry, seen=freeze_seen) for entry in continuation)
        cnt_base = len(count_table)
        count_table.extend(freeze_value(entry, seen=freeze_seen) for entry in verification)
        ordered = sorted(cuts)
        seg_spans = list(zip(ordered[:-1], ordered[1:], strict=False))
        seg_detail_idx = _sweep_overlaps(
            seg_spans,
            [(i, entry["block_start"], entry["block_stop"], amb_base + i) for i, entry in enumerate(details)],
            include_empty_points=True,
        )
        seg_cont_idx = _sweep_overlaps(
            seg_spans,
            [(i, entry["block_start"], entry["block_stop"], cont_base + i) for i, entry in enumerate(continuation)],
        )
        seg_cnt_idx = _sweep_overlaps(
            seg_spans,
            [(i, entry["block_start"], entry["block_stop"], cnt_base + i) for i, entry in enumerate(verification)],
        )
        total_breaks += len(ordered) - 2
        for segment, (start, stop) in enumerate(seg_spans):
            a, b = offsets[start - panel.start], offsets[stop - panel.start]
            segment_calls = calls[:, a:b]
            mask = hidden[:, a:b]
            newly_hidden = int(np.count_nonzero(mask & (segment_calls >= 0)))
            total_hidden += newly_hidden
            if np.any(mask):
                segment_calls = segment_calls.copy()
                segment_calls[mask] = -1
            unobserved = 0 if unobserved_masks is None else int(np.count_nonzero(unobserved_masks[source][:, a:b]))
            # A demonstrated content-ambiguous block is a separate segment. Never
            # impute r5 calls into a row whose evaluated local content was withheld.
            no_fill = np.any(blocked[:, start - panel.start : stop - panel.start], axis=1)
            row_order = list(range(len(calls)))
            if len(ordered) > 2 or np.any(mask):
                paths = np.asarray(panel.rows)[:, start - panel.start : stop - panel.start]
                # Name segments by released content in the contig's canonical
                # coding so REF/ALT exchange preserves the displayed row map.
                key_calls = complement_calls(segment_calls) if search_alleles_reversed else segment_calls
                row_order.sort(
                    key=lambda row: (key_calls[row].tobytes(), bool(no_fill[row]), tuple(paths[row].tolist()))
                )
                segment_calls = segment_calls[row_order]
                no_fill = no_fill[row_order]
            released.append((positions[a:b], segment_calls))
            counts.append(unobserved)
            amb_idx = tuple(seg_detail_idx[segment])
            cont_idx = tuple(seg_cont_idx[segment])
            cnt_idx = tuple(seg_cnt_idx[segment])
            metadata.append(
                dict(
                    source_component=source,
                    segment_index=segment,
                    block_start=int(start),
                    block_stop=int(stop),
                    source_founder_rows=tuple(row_order),
                    ambiguity=tuple(ambiguity_table[i] for i in amb_idx),
                    continuation_unverified=tuple(continuation_table[i] for i in cont_idx),
                    count_unverified=tuple(count_table[i] for i in cnt_idx),
                    withheld_ambiguous_alleles=newly_hidden,
                    r5_withheld_rows=tuple(np.flatnonzero(no_fill).tolist()),
                    ambiguity_indices=amb_idx,
                    continuation_unverified_indices=cont_idx,
                    count_unverified_indices=cnt_idx,
                )
            )
    segments = tuple(
        ReleaseSegment._from_frozen(
            positions=position,
            calls=call,
            first_position=int(position[0]),
            last_position=int(position[-1]),
            markers=len(position),
            called_alleles=int(np.count_nonzero(call >= 0)),
            missing_alleles=int(np.count_nonzero(call < 0)),
            withheld_unobserved_alleles=count,
            **meta,
        )
        for (position, call), count, meta in zip(released, counts, metadata, strict=False)
    )
    carrier_counts = tuple(
        0 if unobserved_masks is None else int(np.count_nonzero(unobserved_masks[index]))
        for index in range(len(component_panels))
    )
    return FounderRelease(
        segments=segments,
        carrier_withheld_by_component=carrier_counts,
        unobserved_founder_alleles=sum(carrier_counts),
        founder_continuity_breaks=total_breaks,
        assembly_ambiguous_alleles=total_hidden,
        assembly_ambiguity_metadata=RECORDED,
        assembly_continuation_unverified_records=len(unverified_sources),
        assembly_count_unverified_records=sum(
            bool(f.get(COUNT_UNVERIFIED, False) or f.get("status") == COUNT_UNVERIFIED) for f in alternatives
        ),
        identity_flags=identity_flags(identity_paths, segments),
        refit_ambiguous_alleles=int(refit_ambiguous_alleles),
        work_counters=dict(
            components=len(component_panels),
            families=len(alternatives),
            segments=len(released),
            continuity_breaks=total_breaks,
            withheld_alleles=total_hidden,
        ),
        ambiguity_records=tuple(ambiguity_table),
        continuation_unverified_records=tuple(continuation_table),
        count_unverified_records=tuple(count_table),
    )


def withhold_unobserved(
    panels: Sequence[tuple[NDArray[np.int64], NDArray[np.int8]]],
    carrier_seen: Sequence[NDArray[np.bool_]],
) -> tuple[tuple[tuple[NDArray[np.int64], NDArray[np.int8]], ...], tuple[int, ...], tuple[NDArray[np.bool_], ...]]:
    """Withhold founder calls at sites with no aligned carrier-observation evidence.

    panels contain (int64 positions[L], int8 calls[K,L]); carrier_seen contains
    bool[K,L] with the same component order. Return panels, counts and original
    hidden masks. A missing call never increases the withholding count. Inputs
    are not changed; only affected call arrays are copied.
    """
    if len(panels) != len(carrier_seen):
        raise InvariantError("founder panels and carrier masks differ")
    result, withheld, masks = [], [], []
    for (positions, calls), seen in zip(panels, carrier_seen, strict=False):
        positions = np.asarray(positions, dtype=np.int64)
        calls = np.asarray(calls, dtype=np.int8)
        seen = np.asarray(seen, dtype=bool)
        if calls.shape != seen.shape:
            raise InvariantError("founder calls and carrier mask axes differ")
        hidden = (calls >= 0) & ~seen
        withheld.append(int(np.count_nonzero(hidden)))
        masks.append(hidden)
        if withheld[-1]:
            calls = calls.copy()
            calls[hidden] = -1
        result.append((positions, calls))
    return tuple(result), tuple(withheld), tuple(masks)


def identity_flags(identity_paths, segments=None) -> tuple[FounderIdentityFlag, ...]:
    """Map duplicate-partner changes through released segment row permutations.

    Paths are (first global block, positions, local atomic offsets, source rows).
    Left/right partners retain their source enumeration. Missing right owners
    skip a flag; a missing left owner falls back to the right owner.
    A segment with an incomplete source row permutation is an invariant error.
    """
    by_source: dict[int, list[tuple[int, int, int, tuple[int, ...]]]] = {}
    if segments is not None:
        for index, seg in enumerate(segments):
            by_source.setdefault(seg.source_component, []).append(
                (index, seg.block_start, seg.block_stop, tuple(seg.source_founder_rows))
            )
    output = []
    for source, (first_block, positions, offsets, rows) in enumerate(identity_paths):
        positions = np.asarray(positions, dtype=np.int64)
        offsets = np.asarray(offsets, dtype=np.int64)
        if segments is None:
            owners = [(source, first_block, first_block + len(offsets), tuple(range(len(rows))))]
        else:
            owners = by_source.get(source, [])
        ordered_owners = (
            owners
            if all(
                owners[i][1] < owners[i][2] and (i + 1 == len(owners) or owners[i][2] <= owners[i + 1][1])
                for i in range(len(owners))
            )
            else None
        )
        if ordered_owners is None:
            candidate = sorted((item for item in owners if item[1] < item[2]), key=lambda item: (item[1], item[0]))
            if all(candidate[i][2] <= candidate[i + 1][1] for i in range(len(candidate) - 1)):
                ordered_owners = candidate
        if ordered_owners is not None:
            owner_starts = [item[1] for item in ordered_owners]

            @cache
            def owner(block, *, owners=ordered_owners, starts=owner_starts, first_block=first_block):
                target = first_block + block
                pos = bisect_right(starts, target) - 1
                if pos >= 0 and target < owners[pos][2]:
                    return owners[pos]
                return None
        else:

            @cache
            def owner(block, *, owners=owners, first_block=first_block):
                target = first_block + block
                return next((item for item in owners if item[1] <= target < item[2]), None)

        @cache
        def columns(item, *, rows=rows):
            order = list(item[3])
            if sorted(order) != list(range(len(rows))):
                raise InvariantError("release segment does not contain every source founder row once")
            return {row: column for column, row in enumerate(order)}

        for flag in partner_changes(rows):
            right_owner = owner(flag.block)
            if right_owner is None:
                continue
            right = columns(right_owner)
            at_break = first_block + flag.block == right_owner[1]
            left_owner = (owner(flag.block - 1) if at_break else right_owner) or right_owner
            left = columns(left_owner)
            output.append(
                FounderIdentityFlag(
                    export_component=right_owner[0],
                    founder_row=right[flag.row],
                    source_component=source,
                    source_row=flag.row,
                    block=first_block + flag.block,
                    left_position=int(positions[offsets[flag.block] - 1]),
                    right_position=int(positions[offsets[flag.block]]),
                    left_local_row=flag.left_local_row,
                    right_local_row=flag.right_local_row,
                    left_partner_component=left_owner[0],
                    left_partners=tuple(left[row] for row in flag.left_partners),
                    right_partners=tuple(right[row] for row in flag.right_partners),
                    at_release_break=bool(at_break),
                )
            )
    return tuple(output)
