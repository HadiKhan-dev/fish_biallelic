"""Map one calibrated assertion per sample to exact calls, marginal edges and their report rows.

A pair, zero or singleton resolves a configuration. A calibrated second-parent set resolves the count
while leaving the second identity uncertain. A supported individual
parent with no absence claim reaches family phase with bounds 1 to 2. Names and
the number of observed markers only determine the order of an already selected pair.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from ...contracts import pedigree as records
from ...core.errors import InputError
from ..shared.material import haldane_coordinates
from ..shared.parameters import RELEASE_ERROR
from . import slots
from .junctions import local_evidence
from .prepare import SELECTOR_SWITCH_FLOOR

# Model columns, followed by abstention (-1).
_ASSERTIONS = ("pair", "zero", "single", "partial", "unresolved")
_STATES = (records.M2, records.M0, records.M1, records.UNRESOLVED, records.UNRESOLVED)


def released_order(
    observed_counts: np.ndarray,
    sample_ids: Sequence[str],
    parent_arrays: Iterable[np.ndarray],
    *,
    reverse: bool = False,
) -> slots.ParentOrientation:
    """Order released parent pairs by observed counts, with name as the final convention."""
    pairs = set()
    for parents in parent_arrays:
        for first, second in np.asarray(parents, dtype=np.int64).tolist():
            if first >= 0 and second >= 0:
                pairs.add((first, second))
    ranks = (
        slots.canonical_ranks(observed_counts, sample_ids, pairs)
        if pairs
        else np.arange(len(sample_ids), dtype=np.int64)
    )
    return slots.ParentOrientation(ranks, reverse=reverse)


def interval_lengths(prepared, material):
    """Working distance to the next bin, zero at each component boundary."""
    spans = []
    for component in prepared.components:
        if len(component.bin_sizes):
            switch = component.selector_switch_probability
            # The selector's numerical floor supplies no genetic information.
            observed = np.where(switch > SELECTOR_SWITCH_FLOOR, switch, 0.0)
            positions = haldane_coordinates(observed, material.switch_clip)
            spans.append(np.append(np.diff(positions), 0.0))
    return spans


def class_data(prepared):
    """Keep component-local trajectory indices alongside graded evidence on those same rows."""
    pieces = []
    for component in prepared.components:
        raw = np.ascontiguousarray(component.state_classes, dtype=np.int16)
        bins = len(component.bin_sizes)
        if not bins:
            continue
        if raw.ndim != 3 or raw.shape[1:] != (bins, 2):
            raise InputError("prepared state_classes shape does not match component bins and diploid tracks")
        if raw.size and (raw.min() < -1 or raw.max() >= component.named_alleles.shape[0]):
            raise InputError("prepared state_classes contains a class label outside named_alleles")
        conflict, support = local_evidence(component.named_alleles, component.bin_sizes)
        pieces.append((raw, conflict, support))
    return pieces


def collect(prepared, n):
    """Flatten per-bin tables without padding smaller components to the largest founder count."""
    flat = [piece for contig in prepared for piece in contig]
    if not flat:
        evidence = (np.zeros(1, np.int64), np.empty(0, np.int64), np.empty(0), np.empty(0))
        return np.empty((n, 0, 2), np.int16), np.empty(0, np.int64), 0, evidence
    if any(raw.shape[0] != n for raw, _, _ in flat):
        raise InputError("prepared label sample axis differs from the pedigree")
    raw = np.concatenate([r for r, _, _ in flat], axis=1)
    sizes = np.array([r.shape[1] for r, _, _ in flat], dtype=np.int64)
    widths = np.repeat(np.array([u.shape[1] for _, u, _ in flat], dtype=np.int64), sizes)
    offsets = np.empty(len(widths) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(widths * widths, out=offsets[1:])
    conflict = np.concatenate([u.ravel() for _, u, _ in flat])
    support = np.concatenate([q.ravel() for _, _, q in flat])
    return raw, sizes, sum(bool(v) for v in prepared), (offsets, widths, conflict, support)


def _calls(ids, observed_counts, claims, reverse):
    ids = tuple(ids)
    n = len(ids)
    kind = np.asarray(claims.kind)
    if kind.ndim != 1 or len(kind) != n:
        raise InputError("pedigree assertions and sample axis disagree")
    if kind.dtype.kind not in "iu" or np.any((kind < -1) | (kind > 3)):
        raise InputError("pedigree assertion kinds must lie in {-1, 0, 1, 2, 3}")
    kind = kind.astype(np.int64, copy=False)
    second_set = np.asarray(claims.second_set, dtype=np.bool_)
    set_risk = np.asarray(claims.set_risk, dtype=np.float64)
    if second_set.shape != (n, n) or set_risk.shape != (n,):
        raise InputError("second-parent set axes differ from the pedigree")
    risks = np.asarray(claims.risks, dtype=np.float64)
    if risks.shape != (n, 4):
        raise InputError("pedigree assertion risks differ from the sample axis")
    raw_edges = np.asarray(claims.edges)
    if raw_edges.shape != (n, 2) or raw_edges.dtype.kind not in "iu":
        raise InputError("pedigree assertion edges differ from the sample axis")
    parents = raw_edges.astype(np.int64, copy=False)
    if np.any((parents != records.NO_PARENT) & ((parents < 0) | (parents >= n))):
        raise InputError("pedigree assertion edge names an invalid parent")
    has_set = np.any(second_set, axis=1)
    if np.any(has_set & (kind != 3)):
        raise InputError("a second-parent set must accompany one individually supported parent")
    state = np.asarray(_STATES, dtype=np.int8)[kind]
    order = released_order(observed_counts, ids, [parents], reverse=reverse)
    parents, _, bases = order.orient(parents)
    for i in np.flatnonzero(has_set):
        idx = int(i)
        members = np.flatnonzero(second_set[idx])
        anchor = int(parents[idx, 0])
        risk_val = float(set_risk[idx])
        if (
            len(members) < 2
            or anchor < 0
            or anchor >= n
            or anchor == idx
            or int(parents[idx, 1]) != records.NO_PARENT
            or bool(second_set[idx, idx])
            or bool(second_set[idx, anchor])
            or not np.isfinite(risk_val)
            or not (0.0 <= risk_val <= RELEASE_ERROR)
        ):
            raise InputError("second-parent set violates anchor, membership or risk invariants")
    for i in range(n):
        k = int(kind[i])
        p0, p1 = int(parents[i, 0]), int(parents[i, 1])
        if p0 == i or p1 == i:
            raise InputError("pedigree assertion edge cannot name the sample as its own parent")
        named_count = int(p0 >= 0) + int(p1 >= 0)
        expected_count = 2 if k == 0 else (1 if k in (2, 3) else 0)
        if named_count != expected_count or (named_count == 2 and p0 == p1):
            raise InputError("pedigree assertion edges disagree with assertion kind")
    status = ["unresolved" if s < 0 else f"released_{records.STATE_NAMES[s]}" for s in state]
    for pair in claims.undirected_pairs:
        for member in pair:
            if kind[member] < 0:
                status[member] = "parent_child_direction_unresolved"
    exact = np.where(state[:, None] >= 0, parents, records.NO_PARENT)
    calls = records.PedigreeCalls(state, exact, tuple(status))
    children, slots = np.nonzero(parents >= 0)
    edges = records.ParentEdges(
        ids,
        parents[children, slots],
        children.astype(np.int64),
        slots.astype(np.int64),
        np.where(has_set, 2, np.sum(parents >= 0, axis=1, dtype=np.int64)),
        np.where(state < 0, 2, state).astype(np.int64),
    )
    return calls, edges, parents, bases


def _views(summary, claims, calls, edges, parents, bases, searched):
    relationships, partial, candidates, states, search, assessments = [], [], [], [], [], []
    second_sets = []
    nan = float("nan")
    eligible = len(calls.state) - 1
    counts = getattr(claims, "search_counts", None) if searched else None
    for i, raw_kind in enumerate(claims.kind):
        kind = int(raw_kind)
        exact_state = int(calls.state[i])
        exact = exact_state >= 0
        a, b = map(int, parents[i])
        lo, hi = int(edges.observed_parent_minimum[i]), int(edges.observed_parent_maximum[i])
        resolved_count = lo == hi
        state = lo if resolved_count else records.UNRESOLVED
        count = float(state) if resolved_count else nan
        members = tuple(map(int, np.flatnonzero(claims.second_set[i]))) if kind == 3 else ()
        assertion = "second_set" if members else _ASSERTIONS[kind]
        set_risk = float(claims.set_risk[i]) if members else None
        selected_risk = float(claims.risks[i, kind]) if kind >= 0 else None
        status = "supported_parent_count_unresolved" if kind == 3 else calls.status[i]
        if members:
            status = "supported_second_parent_set"
            selected_risk = set_risk
            second_sets.append(records.SecondParentSet(i, a, members, set_risk))
        evidence = "calibrated_" + assertion if kind >= 0 else "withheld"
        basis = "prepared_paintings"
        relationships.append(
            records.RelationshipView(
                i,
                *map(int, calls.parents[i]),
                exact_state,
                count if exact else nan,
                calls.status[i],
                evidence if exact else "withheld",
                bases[i] if exact else "none",
                relationship_basis=basis,
            )
        )
        partial.append(
            records.PartialRelationshipView(
                i,
                a,
                b,
                state,
                count,
                status,
                a >= 0,
                b >= 0,
                exact,
                lo,
                hi,
                evidence,
                bases[i],
                relationship_basis=basis,
            )
        )
        named = tuple(parent for parent in (a, b) if parent >= 0)
        configurations = (named,) if exact else tuple((a, member) for member in members)
        candidates.append(
            records.CandidateView(
                i,
                state,
                count,
                a,
                b,
                named[:1],
                members or named[1:],
                configurations,
                exact,
                status,
                a >= 0,
                b >= 0,
                lo,
                hi,
                resolved_count,
                evidence,
                bases[i],
            )
        )
        states.append(
            records.ParentStateView(
                i,
                state,
                records.UNRESOLVED,
                count,
                nan,
                status,
                False,
                False,
                False,
                False,
                nan,
                resolved_count,
                resolved_count,
                evidence,
            )
        )
        panel, scored, capped = (0, 0, 0) if counts is None else map(int, counts[i])
        search.append(
            records.SearchDiagnosticView(
                i, eligible, scored, panel, -1, nan, eligible - panel, -1, nan, nan, False, bool(capped)
            )
        )
        assessments.append(
            records.BudgetAssessment(
                i, assertion, RELEASE_ERROR, selected_risk, *map(float, claims.risks[i]), len(members), set_risk
            )
        )
    return records.PedigreeViews(
        tuple(relationships),
        tuple(partial),
        tuple(relationships),
        tuple(candidates),
        tuple(states),
        tuple(search),
        tuple(summary),
        regime="budget",
        budget_assessment=tuple(assessments),
        undirected_pairs=tuple(records.UndirectedParentChild(*pair) for pair in claims.undirected_pairs),
        second_parent_sets=tuple(second_sets),
    )


def _unrestricted_eligibility_summary(sample_ids: Sequence[str]) -> records.EligibilityRecord:
    """Compute ``ParentEligibility.unrestricted(sample_ids).summary()`` without an N x N mask."""
    samples = tuple(str(value) for value in sample_ids)
    if len(samples) != len(set(samples)):
        raise InputError("sample IDs must be unique")
    n = len(samples)
    per_target = n - 1 if n > 0 else 0
    pairs_per_target = per_target * (per_target - 1) // 2
    return records.EligibilityRecord(
        policy=records.POLICY,
        sample_count=n,
        eligible_child_count=n,
        candidate_parent_sample_count=n if n > 1 else 0,
        minimum_parent_candidates_per_target=per_target,
        maximum_parent_candidates_per_target=per_target,
        minimum_parent_pairs_per_target=pairs_per_target,
        maximum_parent_pairs_per_target=pairs_per_target,
        individual_parentage_ground_truth=False,
        sample_metadata=False,
        parent_slot_basis=(
            "unordered: canonical order by observed sites per contig, then sample name; "
            "no sex is recorded or inferred"
        ),
    )


def assemble(ids, summary, axis, parameters, claims, observed_counts, *, bins=None):
    """Assemble the released graph. Transmission support uses within-component genetic distance."""
    ids = tuple(ids)
    calls, edges, parents, bases = _calls(ids, observed_counts, claims, parameters.reverse_conventions)
    informative = tuple(row.contig for row in summary if row.omitted_reason is None)
    claim_bins = getattr(claims, "bins", None) if bins is None else bins
    has_bins = (
        any(
            row.scored_component_count > 0 and row.informative_markers > 0
            for row in summary
            if row.omitted_reason is None
        )
        if claim_bins is None
        else int(claim_bins) > 0
    )
    searched = bool(informative) and has_bins and len(ids) >= 4
    views = _views(summary, claims, calls, edges, parents, bases, searched)
    reach = records.MaterialReach(
        axis.morgans,
        axis.units,
        "budget",
        searched,
        parameters.material.unit_morgans,
        None,
        None,
        f"Pedigree release uses estimated error ≤ {RELEASE_ERROR:g} per statement. "
        f"Informative length {axis.morgans:.3g} M. Transmission rankings use callable intervals.",
    )
    return records.Pedigree(
        ids,
        tuple(row.contig for row in summary),
        informative,
        {row.contig: row.omitted_reason for row in summary if row.omitted_reason is not None},
        calls,
        edges,
        calls,
        reach,
        _unrestricted_eligibility_summary(ids),
        views=views,
        reports_complete=True,
        regime="budget",
    )
