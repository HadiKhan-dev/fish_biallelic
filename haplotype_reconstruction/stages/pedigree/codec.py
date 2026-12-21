"""Publish complete pedigree records as plain stored-field dictionaries and lists.

The record codec owns recursive field/schema/type validation. This pedigree adapter owns only
whole-product completeness of schema-17 products: composed reports and views, a search row for
every sample and a summary for every configured chromosome. A cold reader never repairs reports
or reruns science.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Mapping
from typing import Any

import numpy as np

from ...contracts import pedigree as records
from ...contracts.payload import from_payload, to_payload
from ...contracts.roles import require_schema
from ...core.errors import InputError

__all__ = ["PedigreeAdapter"]

def _contains_sorted(values: tuple[int, ...], target: int) -> bool:
    pos = bisect_left(values, target)
    return pos < len(values) and values[pos] == target


_ASSERTION_BOUNDS: dict[str, tuple[int, int, int]] = {
    "pair": (2, 2, 2),
    "zero": (0, 0, 0),
    "single": (1, 1, 1),
    "partial": (1, 1, 2),
    "second_set": (1, 2, 2),
    "unresolved": (0, 0, 2),
}


class PedigreeAdapter:
    """Lossless schema-17 fields (observed-parent budget assessment), decoded
    to read-only arrays by the shared record codec."""

    schema = 17

    def encode(self, product: records.Pedigree) -> Mapping[str, Any]:
        require_schema({"schema": product.schema}, self.schema)
        _complete(product)
        return to_payload(product)

    def decode(self, payload: Mapping[str, Any]) -> records.Pedigree:
        require_schema(payload, self.schema)
        product = from_payload(records.Pedigree, payload)
        _complete(product)
        return product


def _complete(product: records.Pedigree) -> None:
    """Refuse an incomplete product: a reader never repairs absent report/scientific state."""
    if not product.reports_complete:
        raise InputError("pedigree report inputs are incomplete; finish report composition before publication")
    rows = product.views
    if product.regime != "budget" or rows.regime != product.regime:
        raise InputError("pedigree requires a budget assessment")
    if tuple(row.contig for row in rows.chromosome_summary) != product.contigs:
        raise InputError("pedigree views lack configured chromosome summaries")
    samples = tuple(range(len(product.sample_ids)))
    for table in (
        rows.relationships,
        rows.partial_relationships,
        rows.complete_relationships,
        rows.candidate_sets,
        rows.parent_state_calls,
        rows.search_diagnostics,
        rows.budget_assessment,
    ):
        if tuple(row.sample for row in table) != samples:
            raise InputError("pedigree view rows differ from the bound sample order")
    n = len(samples)
    edges = product.edges
    if edges.sample_ids != product.sample_ids:
        raise InputError("pedigree edge sample axis disagrees with product sample_ids")
    parents, children, slots = edges.parents, edges.children, edges.slots
    lo, hi = edges.observed_parent_minimum, edges.observed_parent_maximum
    if parents.ndim != 1 or children.shape != parents.shape or slots.shape != parents.shape:
        raise InputError("pedigree edge arrays must be matching vectors")
    if lo.shape != (n,) or hi.shape != (n,):
        raise InputError("pedigree observed parent count bounds differ from the sample axis")
    if any(arr.dtype.kind not in "iu" for arr in (parents, children, slots, lo, hi)):
        raise InputError("pedigree edge indices and count bounds must be integers")
    if np.any(lo < 0) or np.any(lo > hi) or np.any(hi > 2):
        raise InputError("pedigree observed parent count bounds must satisfy 0 <= min <= max <= 2")
    if len(parents):
        if np.any((parents < 0) | (parents >= n) | (children < 0) | (children >= n)):
            raise InputError("pedigree edge index is outside the sample axis")
        if np.any((slots < 0) | (slots > 1)):
            raise InputError("pedigree edge slot must be 0 or 1")
        if np.any(parents == children):
            raise InputError("pedigree edges cannot contain self-edges")
        keys = 2 * children.astype(np.int64) + slots.astype(np.int64)
        if np.any(np.diff(keys) <= 0):
            raise InputError("pedigree edges must have unique slots in child/slot order")
    edge_parents = np.full((n, 2), records.NO_PARENT, dtype=np.int64)
    if len(parents):
        edge_parents[children, slots] = parents
    if np.any((edge_parents[:, 1] >= 0) & (edge_parents[:, 0] < 0)):
        raise InputError("pedigree edge slot 1 requires slot 0")
    if np.any((edge_parents[:, 0] >= 0) & (edge_parents[:, 0] == edge_parents[:, 1])):
        raise InputError("pedigree child cannot name the same parent twice")
    indegree = np.bincount(children, minlength=n)
    outgoing: list[list[int]] = [[] for _ in range(n)]
    for parent, child in zip(parents.tolist(), children.tolist(), strict=True):
        outgoing[parent].append(child)
    ready = [idx for idx in range(n) if indegree[idx] == 0]
    visited = 0
    while ready:
        parent = ready.pop()
        visited += 1
        for child in outgoing[parent]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if visited != n:
        raise InputError("pedigree edges must form a directed acyclic graph")

    named = np.bincount(children, minlength=n)
    set_rows = tuple(r.sample for r in rows.budget_assessment if r.assertion == "second_set")
    if set_rows != tuple(s.sample for s in product.second_parent_sets):
        raise InputError("pedigree set assertions lack their candidate rows")
    previous = (-1, -1)
    for pair in product.undirected_pairs:
        a, b = pair.sample_a, pair.sample_b
        # At least one end has no incoming edge. Both must have room for an
        # additional parent, so reports cannot indirectly settle the direction.
        if not (0 <= a < b < n and previous < (a, b)):
            raise InputError("undirected parent-child pairs require unique canonical sample indices")
        if lo[a] + lo[b] > 1 or hi[a] != 2 or hi[b] != 2 or edge_parents[a, 0] == b or edge_parents[b, 0] == a:
            raise InputError("undirected parent-child pair conflicts with a released count or edge")
        previous = (a, b)
    has_set = np.zeros(n, dtype=bool)
    descendants_cache: dict[int, int] = {}

    def _descendants_mask(root: int) -> int:
        cached = descendants_cache.get(root)
        if cached is not None:
            return cached
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if node in descendants_cache:
                continue
            if not expanded:
                children_of = outgoing[node]
                if not children_of:
                    descendants_cache[node] = 0
                    continue
                stack.append((node, True))
                for child in children_of:
                    if child not in descendants_cache:
                        stack.append((child, False))
            else:
                mask = 0
                for child in outgoing[node]:
                    mask |= (1 << child) | descendants_cache[child]
                descendants_cache[node] = mask
        return descendants_cache[root]

    for group in product.second_parent_sets:
        i, a, candidates = group.sample, group.anchor, group.candidates
        has_set[i] = True
        candidate, partial = rows.candidate_sets[i], rows.partial_relationships[i]
        risk = rows.budget_assessment[i]
        strictly_sorted = (
            isinstance(candidates, tuple)
            and len(candidates) >= 2
            and all(candidates[k] < candidates[k + 1] for k in range(len(candidates) - 1))
        )
        # A set certifies the count and a single named person. Never publish its members as phase links.
        if (
            not strictly_sorted
            or not (0 <= a < n)
            or a == i
            or candidates[0] < 0
            or candidates[-1] >= n
            or _contains_sorted(candidates, a)
            or _contains_sorted(candidates, i)
            or named[i] != 1
            or int(edge_parents[i, 0]) != a
            or int(edge_parents[i, 1]) != records.NO_PARENT
            or partial.parent1 != a
            or partial.parent2 != records.NO_PARENT
            or candidate.parent2_candidates != candidates
            or candidate.configuration_candidates != tuple((a, c) for c in candidates)
            or candidate.exact_configuration_resolved
            or partial.exact_configuration_resolved
            or risk.set_size != len(candidates)
            or risk.set_risk != group.set_risk
            or risk.estimated_error != group.set_risk
            or not math.isfinite(group.set_risk)
            or not math.isfinite(risk.release_error_budget)
            or not 0.0 <= group.set_risk <= risk.release_error_budget
        ):
            raise InputError("pedigree joint assertion disagrees with its anchor, candidate set or risk")
        if outgoing[i]:
            reached = _descendants_mask(i).to_bytes((n + 7) >> 3, "little")
            if any((reached[c >> 3] >> (c & 7)) & 1 for c in candidates):
                raise InputError("pedigree second-parent set contains a descendant of the child")
    if not np.array_equal(lo, named + has_set):
        raise InputError("pedigree counts disagree with named edges and set assertions")
    if np.any(has_set & (hi != 2)):
        raise InputError("a second-parent set requires exactly two observed parents")
    for i, assessment in enumerate(rows.budget_assessment):
        if assessment.assertion not in _ASSERTION_BOUNDS:
            raise InputError(f"pedigree budget assessment has invalid assertion {assessment.assertion!r}")
        if not math.isfinite(assessment.release_error_budget) or not (0.0 <= assessment.release_error_budget <= 1.0):
            raise InputError("pedigree budget assessment has an invalid release error budget")
        if (int(named[i]), int(lo[i]), int(hi[i])) != _ASSERTION_BOUNDS[assessment.assertion]:
            raise InputError("pedigree budget assessment assertion disagrees with published edge count bounds")
        if assessment.assertion != "second_set":
            if assessment.set_size != 0 or assessment.set_risk is not None:
                raise InputError("non-set pedigree budget assessment must have set_size == 0 and set_risk is None")
            if assessment.assertion == "unresolved":
                if assessment.estimated_error is not None:
                    raise InputError("unresolved pedigree budget assessment must have estimated_error is None")
            elif (
                assessment.estimated_error is None
                or not math.isfinite(assessment.estimated_error)
                or not (0.0 <= assessment.estimated_error <= assessment.release_error_budget)
            ):
                raise InputError("released pedigree budget assessment error exceeds its release error budget")
    expected_state = np.where((lo == hi) & ~has_set, lo, records.UNRESOLVED)
    if product.calls.state.shape != (n,) or not np.array_equal(product.calls.state, expected_state):
        raise InputError("pedigree exact configurations disagree with the published count bounds")
    expected_parents = np.where(product.calls.state[:, None] >= 0, edge_parents, records.NO_PARENT)
    if (
        product.calls.parents.shape != (n, 2)
        or len(product.calls.status) != n
        or not np.array_equal(product.calls.parents, expected_parents)
    ):
        raise InputError("pedigree calls.parents disagrees with edges and calls.state")
    if (
        not np.array_equal(product.complete.state, product.calls.state)
        or not np.array_equal(product.complete.parents, product.calls.parents)
        or product.complete.status != product.calls.status
    ):
        raise InputError("pedigree complete calls disagree with calls")
