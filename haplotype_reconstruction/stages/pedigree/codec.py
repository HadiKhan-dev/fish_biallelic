"""Publish complete pedigree records as plain stored-field dictionaries and lists.

The record codec owns recursive field/schema/type validation. This pedigree adapter owns only
whole-product completeness of schema-15 products: composed reports and views, a search row for
every sample and a summary for every configured chromosome. A cold reader never repairs reports
or reruns science.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ...contracts import pedigree as records
from ...contracts.payload import from_payload, to_payload
from ...contracts.roles import require_schema
from ...core.errors import InputError

__all__ = ["PedigreeAdapter"]


class PedigreeAdapter:
    """Lossless schema-15 fields (observed-parent budget assessment), decoded
    to read-only arrays by the shared record codec."""

    schema = 15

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
        raise InputError("pedigree report inputs are incomplete; finish PE2/PE3 report composition before publication")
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
    edges = product.edges
    lo, hi = edges.observed_parent_minimum, edges.observed_parent_maximum
    named = np.bincount(edges.children, minlength=len(samples))
    set_rows = tuple(r.sample for r in rows.budget_assessment if r.assertion == "second_set")
    if set_rows != tuple(s.sample for s in product.second_parent_sets):
        raise InputError("pedigree set assertions lack their candidate rows")
    has_set = np.zeros(len(samples), dtype=bool)
    first = np.full(len(samples), records.NO_PARENT, dtype=np.int64)
    first[edges.children[edges.slots == 0]] = edges.parents[edges.slots == 0]
    for group in product.second_parent_sets:
        i, a, candidates = group.sample, group.anchor, group.candidates
        has_set[i] = True
        candidate, partial = rows.candidate_sets[i], rows.partial_relationships[i]
        risk = rows.budget_assessment[i]
        # A set certifies the count and a single named person. Never publish its members as phase links.
        if (
            not candidates
            or a in candidates
            or i in candidates
            or tuple(sorted(set(candidates))) != candidates
            or min(candidates) < 0
            or max(candidates) >= len(samples)
            or named[i] != 1
            or first[i] != a
            or partial.parent1 != a
            or partial.parent2 != records.NO_PARENT
            or candidate.parent2_candidates != candidates
            or candidate.configuration_candidates != tuple((a, c) for c in candidates)
            or candidate.exact_configuration_resolved
            or partial.exact_configuration_resolved
            or risk.set_size != len(candidates)
            or risk.set_risk != group.set_risk
            or risk.estimated_error != group.set_risk
            or not 0 <= group.set_risk <= risk.release_error_budget
        ):
            raise InputError("pedigree joint assertion disagrees with its anchor, candidate set or risk")
    if edges.sample_ids != product.sample_ids or not np.array_equal(lo, named + has_set):
        raise InputError("pedigree counts disagree with named edges and set assertions")
    if np.any(has_set & (hi != 2)):
        raise InputError("a second-parent set requires exactly two observed parents")
    if not np.array_equal(product.calls.state, np.where((lo == hi) & ~has_set, lo, records.UNRESOLVED)):
        raise InputError("pedigree exact configurations disagree with the published count bounds")
