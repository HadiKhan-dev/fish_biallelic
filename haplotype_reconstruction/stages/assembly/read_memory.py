"""Open the read chain of the scoring view's read-sharing correction for one assembly role.

Owns: the contig's three-class read chain for the correction (the painting's read-state builder fitted from the
evidence records with the run's detection threshold, as the tail exchange opens it; no calibration product, so
every role before the calibration barrier can read it), the objective-site mask of the role's prepared panels and
the role's report line. Science applies the correction (science.assembly.evidence); nothing here changes a
likelihood. The identity of what the chain reads is stages.assembly.tail_exchange.source_identity, bound into
every role's assembly identity (stages.assembly.records.expected).
Method: docs/methods/assembly.md#read-sharing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.engine.records import record_diagnostic
from haplotype_reconstruction.science.assembly.evidence import READ_CLASSES, ReadMemory
from haplotype_reconstruction.science.painting.parameters import PaintingParameters

from .tail_exchange import TailExchangeSource, open_builder

__all__ = ["objective_sites", "open_read_memory"]


def objective_sites(prepared: Sequence[PreparedPanel], sites: int) -> np.ndarray:
    """bool[sites]: the contig sites the assembly objectives read, in their own expression: kept sites of a PREPARED
    panel at which some row's reading is called (``kept & any(inference >= 0)``: the join's usable sites,
    science.assembly.join.emissions.binned_emissions, and the refinement objective's sites,
    ComponentWorkspace.kept). It reads the prepared panels' ``inference``, never the released calls, so it stays
    the objectives' own site set whatever the reading of the prepared panels is."""
    mask = np.zeros(int(sites), dtype=np.bool_)
    for panel in prepared:
        start = int(panel.site_start)
        kept = np.asarray(panel.kept, dtype=np.bool_)
        mask[start : start + len(kept)] = kept & np.any(np.asarray(panel.inference) >= 0, axis=0)
    return mask


def open_read_memory(
    root: str, contig: str, painting: PaintingParameters, prepared: Sequence[PreparedPanel], sites: int, *,
    evidence=None, label: str = "",
) -> ReadMemory:
    """The role's ReadMemory: the objective sites of its ``prepared`` panels (the panels the role's joins and
    refinement read: science.assembly.prepared.prepare_panels of its selected panels) and the three-class chain's
    operators and marginal class laws of sample batches at every contig site for the bidirectional read-sharing
    correction. ``painting``: the run's painting parameters (their read-state settings; the chain carries own classes
    only, as the tail exchange's). ``evidence``: the contig's evidence when the caller holds it. ``label``: the role's
    name in the report line."""
    source = TailExchangeSource(
        root, contig, replace(painting, read_classes=READ_CLASSES, foreign_read_share=0.0), 1.0
    )
    builder = open_builder(source, evidence=evidence)[0]
    columns = np.arange(int(sites), dtype=np.int64)
    objective = objective_sites(prepared, sites)

    def operators(first: int, stop: int):
        return builder.site_operators(columns, slice(int(first), int(stop)), laws=True)

    def report(counts: dict) -> None:
        corrected = int(counts["corrected"])
        record_diagnostic(
            f"{contig}: assembly{label} read-sharing correction: {int(objective.sum())} of {int(sites)} objective "
            f"sites; {int(counts['deep'])} of {int(counts['samples'])} samples bypass the read state; "
            f"{corrected} of {int(counts['eligible'])} sample-sites adjacent to another objective site corrected, mean "
            f"stay probability {counts['stay'] / corrected if corrected else 0.0:.3f}"
        )

    return ReadMemory(objective, operators, report)
