"""Painting-verified full-sib witness discovery for PD29 family transmission.

When pre-painting relatedness fragments a full-sib family so that a retained post-PD28 edge
``(p -> c)`` has fewer than ``FamilyTransmissionParameters.minimum_witnesses`` relatedness-derived
witnesses, this module discovers painting-verified full-sib witnesses for ``c`` using only the
existing PD28 pair and trio relationship HMMs and the existing release log-odds threshold
``RelationshipParameters.withholding_score`` (``RELEASE_LOG_ODDS``):

1. Pair screen (zero new constants): over all non-self, non-adjacent samples ``w != c`` (neither
   retained parent nor retained child of ``c``) without a conflicting retained parent (carrying no
   retained parent outside ``c``'s retained parents and the tested parent), keep ``w`` iff the
   contig-summed PD28 pair log likelihoods ``(FEASIBLE, FS, D2, NEVER)`` satisfy:
   - ``FEASIBLE < max(FS, D2, NEVER) - withholding_score`` (excludes parent-offspring / identicals);
   - ``FS > NEVER + withholding_score`` (excludes unrelateds);
   - ``FS > D2`` (MAP prefers full-sib over 2nd-degree).
   To bound trio scoring on large fragmented families without adding parameters, pair-screened
   candidates per child are ranked by descending pair full-sib margin ``FS - max(D2, NEVER)`` and
   capped at ``max(sibship_check_partners, maximum_witnesses)`` before trio verification.
2. Trio verification (zero new constants): over the eligible pool combining capped pair-screened
   candidates and surviving relatedness witnesses of ``c`` (excluding conflicting-parent samples
   before any trio check), score unordered trios ``(c, w1, w2)`` with the existing PD28 trio HMM
   (reusing already-scored dyads and trios from the guard's relationship evidence). Keep ``w`` iff:
   - at least one partner ``w2 != w`` in the eligible pool has signed trio margin
     ``FEASIBLE - max(FS, D2, NEVER) > withholding_score``; and
   - across the surviving verified witnesses ``o != w``, the median clipped trio evidence
     ``FEASIBLE - max(FEASIBLE, FS, D2, NEVER) >= -withholding_score`` (removing unchecked false
     relatedness fragments such as a double grandparent or half-sib paired with ``c``).
   Require at least ``max(2, minimum_witnesses)`` surviving witnesses.

Strictly metadata-free (no cohort, sex or generation labels), 0/1 REF/ALT swap equivariant,
O(1) per painting bin (independent of founder count K), and invariant to parent slot order.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ...contracts.pedigree import (
    GuardRecord,
    GuardRelatedness,
    ParentEdges,
    RelationshipEvidence,
    RelationshipRequest,
)
from ...core.errors import InputError
from ...core.ties import conv_key
from . import family_transmission, relationship
from .parameters import PedigreeParameters

__all__ = [
    "PairDiscoveryPlan",
    "TrioDiscoveryPlan",
    "is_full_sib_pair",
    "plan_pair_screen",
    "plan_trio_verification",
    "select_witnesses",
]


@dataclass(frozen=True)
class PairDiscoveryPlan:
    """Frozen dyad query and edge context for PD29 painting-verified witness discovery."""

    sample_ids: tuple[str, ...]
    contigs: tuple[str, ...]
    needing_edges: tuple[tuple[int, int], ...]
    need_children: tuple[int, ...]
    candidates_by_child: Mapping[int, tuple[int, ...]]
    existing_by_child: Mapping[int, tuple[int, ...]]
    parents_of: Mapping[int, frozenset[int]]
    adjacent: Mapping[int, frozenset[int]]
    missing_request: RelationshipRequest


@dataclass(frozen=True)
class TrioDiscoveryPlan:
    """Frozen trio query after the PD28 pair screen for PD29 witness discovery."""

    sample_ids: tuple[str, ...]
    contigs: tuple[str, ...]
    needing_edges: tuple[tuple[int, int], ...]
    pool_by_child: Mapping[int, tuple[int, ...]]
    parents_of: Mapping[int, frozenset[int]]
    adjacent: Mapping[int, frozenset[int]]
    missing_request: RelationshipRequest


def _summed_likelihoods(
    request: RelationshipRequest,
    records: Sequence[RelationshipEvidence],
) -> tuple[dict[tuple[int, int], np.ndarray], dict[tuple[int, int, int], np.ndarray]]:
    """Sum 4-process dyad and trio log likelihoods over contigs in configured order."""
    n_dyads, n_trios = len(request.dyads), len(request.trios)
    if n_dyads == 0 and n_trios == 0:
        return {}, {}
    if len(records) != len(request.contigs):
        raise InputError("relationship evidence must cover configured contigs in order")
    pair = np.zeros((n_dyads, 4), dtype=np.float64)
    trio = np.zeros((n_trios, 4), dtype=np.float64)
    for contig, record in zip(request.contigs, records, strict=True):
        if (
            record.contig != contig
            or record.sample_ids != request.sample_ids
            or not np.array_equal(record.dyads, request.dyads)
            or not np.array_equal(record.trios, request.trios)
        ):
            raise InputError("relationship evidence differs from its frozen request")
        pair += record.pair_log_likelihoods
        trio += record.trio_log_likelihoods
    pair_map = {tuple(row): pair[i] for i, row in enumerate(request.dyads.tolist())}
    trio_map = {tuple(row): trio[i] for i, row in enumerate(request.trios.tolist())}
    return pair_map, trio_map


def is_full_sib_pair(log_likelihoods: np.ndarray, threshold: float) -> bool:
    """Zero-new-constant full-sib pair screen on contig-summed PD28 pair log likelihoods.

    Columns of ``log_likelihoods`` are ``(FEASIBLE, FS, D2, NEVER)``. A dyad passes iff:
    - non-FEASIBLE by ``threshold``: ``FEASIBLE < max(FS, D2, NEVER) - threshold``;
    - clearly related by ``threshold``: ``FS > NEVER + threshold``;
    - full-sib strictly preferred over 2nd-degree (MAP): ``FS > D2``.
    """
    feas = float(log_likelihoods[0])
    fs = float(log_likelihoods[1])
    d2 = float(log_likelihoods[2])
    never = float(log_likelihoods[3])
    if any(math.isnan(value) for value in (feas, fs, d2, never)):
        return False
    if not (math.isfinite(feas) and math.isfinite(fs)):
        return False
    best_other = max(fs, d2, never)
    return (feas < best_other - threshold) and (fs > never + threshold) and (fs > d2)


def plan_pair_screen(
    sample_ids: tuple[str, ...],
    contigs: tuple[str, ...],
    before: ParentEdges,
    guard_record: GuardRecord,
    relatedness: GuardRelatedness,
    relationship_request: RelationshipRequest,
    relationship_records: Sequence[RelationshipEvidence],
    parameters: PedigreeParameters,
) -> PairDiscoveryPlan | None:
    """Plan the PD28 pair screen for retained post-guard edges with fewer than ``minimum_witnesses``
    relatedness-derived witnesses; returns ``None`` when no edge needs witness discovery or no
    child has enough unlinked candidates to form a trio."""
    ft = parameters.family_transmission
    _, parents_of, adjacent, keep_by_edge, _ = family_transmission.relatedness_witnesses(
        before, guard_record, relatedness, relationship_request, relationship_records, parameters
    )
    needing_edges = tuple(
        sorted(
            (edge for edge, keep in keep_by_edge.items() if len(keep) < ft.minimum_witnesses),
            key=lambda edge: (edge[1], edge[0]),
        )
    )
    if not needing_edges:
        return None

    n_samples = len(sample_ids)
    min_pool = max(2, int(ft.minimum_witnesses))
    need_children_raw = sorted({c for _, c in needing_edges})
    candidates_by_child: dict[int, tuple[int, ...]] = {}
    existing_by_child: dict[int, tuple[int, ...]] = {}
    need_children: list[int] = []
    all_dyads: set[tuple[int, int]] = set()

    for c in need_children_raw:
        c_adj = adjacent.get(c, set())
        allowed_parents = parents_of.get(c, set()) | {p for p, ch in needing_edges if ch == c}
        cands = tuple(
            w
            for w in range(n_samples)
            if w != c and w not in c_adj and not (parents_of.get(w, set()) - allowed_parents)
        )
        existing = tuple(
            sorted(
                {
                    int(w)
                    for p, child in needing_edges
                    if child == c
                    for w in keep_by_edge[(p, child)]
                    if int(w) != c and int(w) not in c_adj
                }
            )
        )
        if len(set(cands) | set(existing)) < min_pool or not cands:
            continue
        need_children.append(c)
        candidates_by_child[c] = cands
        existing_by_child[c] = existing
        for w in cands:
            all_dyads.add((c, w) if c < w else (w, c))

    if not need_children:
        return None

    existing_dyads = {tuple(row) for row in relationship_request.dyads.tolist()}
    missing_dyads = sorted(d for d in all_dyads if d not in existing_dyads)
    missing_request = RelationshipRequest(
        tuple(sample_ids),
        tuple(contigs),
        np.asarray(missing_dyads, dtype=np.int64).reshape(-1, 2),
        np.zeros((0, 3), dtype=np.int64),
        pair_error=relationship_request.pair_error,
        label_mismatch=relationship_request.label_mismatch,
    )
    kept_children = set(need_children)
    active_edges = tuple(edge for edge in needing_edges if edge[1] in kept_children)
    return PairDiscoveryPlan(
        tuple(sample_ids),
        tuple(contigs),
        active_edges,
        tuple(need_children),
        candidates_by_child,
        existing_by_child,
        {k: frozenset(v) for k, v in parents_of.items()},
        {k: frozenset(v) for k, v in adjacent.items()},
        missing_request,
    )


def _pair_margin_sort_key(log_likelihoods: np.ndarray, sample: int, *, reverse: bool) -> tuple[float, object]:
    """Rank pair-screened candidates by descending FS dominance over max(D2, NEVER), then convention tie-break."""
    margin = float(log_likelihoods[1]) - max(float(log_likelihoods[2]), float(log_likelihoods[3]))
    primary = -round(margin, 9) if math.isfinite(margin) else -math.inf
    return (primary, conv_key(sample, reverse=reverse))


def plan_trio_verification(
    pair_plan: PairDiscoveryPlan,
    relationship_request: RelationshipRequest,
    relationship_records: Sequence[RelationshipEvidence],
    extra_pair_records: Sequence[RelationshipEvidence],
    parameters: PedigreeParameters,
) -> TrioDiscoveryPlan | None:
    """Apply the zero-new-constant full-sib pair screen and build the missing PD28 trio request;
    returns ``None`` when no child has pair-screened candidates able to form a trio.

    To avoid cubic trio blow-up on large fragmented families while introducing zero new constants,
    pair-screened candidates per child are ranked by descending pair full-sib margin
    ``FS - max(D2, NEVER)`` and capped at ``max(sibship_check_partners, maximum_witnesses)``
    before unioning with surviving relatedness witnesses."""
    base_pairs, _ = _summed_likelihoods(relationship_request, relationship_records)
    extra_pairs, _ = _summed_likelihoods(pair_plan.missing_request, extra_pair_records)
    pair_ll = {**base_pairs, **extra_pairs}

    threshold = float(parameters.relationship.withholding_score)
    min_pool = max(2, int(parameters.family_transmission.minimum_witnesses))
    candidate_cap = max(
        int(parameters.relationship.sibship_check_partners),
        int(parameters.family_transmission.maximum_witnesses),
    )
    reverse = parameters.reverse_conventions
    pool_by_child: dict[int, tuple[int, ...]] = {}
    all_trios: set[tuple[int, int, int]] = set()

    for c in pair_plan.need_children:
        good = [
            w
            for w in pair_plan.candidates_by_child[c]
            if is_full_sib_pair(pair_ll[(c, w) if c < w else (w, c)], threshold)
        ]
        if not good:
            continue
        if len(good) > candidate_cap:
            good.sort(key=lambda w: _pair_margin_sort_key(pair_ll[(c, w) if c < w else (w, c)], w, reverse=reverse))
            good = good[:candidate_cap]
        pool = tuple(sorted(set(good) | set(pair_plan.existing_by_child.get(c, ()))))
        if len(pool) < min_pool:
            continue
        pool_by_child[c] = pool
        for idx, w1 in enumerate(pool):
            for w2 in pool[idx + 1 :]:
                all_trios.add(tuple(sorted((c, w1, w2))))

    if not pool_by_child:
        return None

    existing_trios = {tuple(row) for row in relationship_request.trios.tolist()}
    missing_trios = sorted(t for t in all_trios if t not in existing_trios)
    missing_request = RelationshipRequest(
        pair_plan.sample_ids,
        pair_plan.contigs,
        np.zeros((0, 2), dtype=np.int64),
        np.asarray(missing_trios, dtype=np.int64).reshape(-1, 3),
        pair_error=relationship_request.pair_error,
        label_mismatch=relationship_request.label_mismatch,
    )
    active_edges = tuple(edge for edge in pair_plan.needing_edges if edge[1] in pool_by_child)
    return TrioDiscoveryPlan(
        pair_plan.sample_ids,
        pair_plan.contigs,
        active_edges,
        pool_by_child,
        pair_plan.parents_of,
        pair_plan.adjacent,
        missing_request,
    )


def select_witnesses(
    trio_plan: TrioDiscoveryPlan,
    relationship_request: RelationshipRequest,
    relationship_records: Sequence[RelationshipEvidence],
    extra_trio_records: Sequence[RelationshipEvidence],
    parameters: PedigreeParameters,
) -> dict[tuple[int, int], tuple[int, ...]] | None:
    """Verify candidate witnesses with the PD28 trio HMM and return ``{(parent, child): witnesses}``
    for every augmented edge reaching ``max(2, minimum_witnesses)`` eligible witnesses (or ``None`` if none)."""
    _, base_trios = _summed_likelihoods(relationship_request, relationship_records)
    _, extra_trios = _summed_likelihoods(trio_plan.missing_request, extra_trio_records)
    trio_ll = {**base_trios, **extra_trios}

    signed_trio = {key: float(relationship.signed_evidence(value)) for key, value in trio_ll.items()}
    clipped_trio = {key: float(relationship.evidence(value)) for key, value in trio_ll.items()}

    threshold = float(parameters.relationship.withholding_score)
    min_witnesses = max(2, int(parameters.family_transmission.minimum_witnesses))
    reverse = parameters.reverse_conventions
    out: dict[tuple[int, int], tuple[int, ...]] = {}

    for p, c in trio_plan.needing_edges:
        c_adj = trio_plan.adjacent.get(c, frozenset())
        c_parents = trio_plan.parents_of.get(c, frozenset())
        # Exclude self, adjacent samples, and witnesses carrying a conflicting retained parent BEFORE
        # trio verification and median checks so conflicting-parent samples cannot verify or bias witnesses.
        edge_pool = [
            w
            for w in trio_plan.pool_by_child.get(c, ())
            if w != c
            and w != p
            and w not in c_adj
            and not (trio_plan.parents_of.get(w, frozenset()) - {p} - c_parents)
        ]
        if len(edge_pool) < min_witnesses:
            continue

        # Step 1: require at least one positive trio partner exceeding RELEASE_LOG_ODDS.
        verified = [
            w
            for w in edge_pool
            if any(
                w2 != w and signed_trio[tuple(sorted((c, w, w2)))] > threshold
                for w2 in edge_pool
            )
        ]

        # Step 2: median trio consistency check across the surviving verified witnesses (zero new constants),
        # removing any outlier or false relatedness fragment whose median clipped trio margin falls below -threshold.
        while len(verified) >= 2:
            surviving = []
            for w in verified:
                others = [o for o in verified if o != w]
                if not any(signed_trio[tuple(sorted((c, w, o)))] > threshold for o in others):
                    continue
                if float(np.median([clipped_trio[tuple(sorted((c, w, o)))] for o in others])) < -threshold:
                    continue
                surviving.append(w)
            if len(surviving) == len(verified):
                break
            verified = surviving

        if len(verified) < min_witnesses:
            continue

        # Order by data-derived trio support (independent of sample names and 0/1 swap), then convention tie-break.
        # family_transmission.request stably sorts by observed-site counts per contig first, preserving this order on ties.
        content = {
            w: tuple(sorted(-round(signed_trio[tuple(sorted((c, w, o)))], 9) for o in verified if o != w))
            for w in verified
        }
        verified.sort(key=lambda w: (content[w], conv_key(w, reverse=reverse)))
        out[(p, c)] = tuple(verified)

    return out or None
