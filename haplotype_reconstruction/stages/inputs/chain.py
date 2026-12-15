"""Retain identity-bound selection and assembly inputs on their contig worker."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ...core.errors import SettingsError

_CHAIN_INPUTS = "chain-inputs"


def _chain_input(key: str, load: Callable[[], Any]) -> Any:
    from ...engine.workers import resident_or_load

    return resident_or_load(f"{_CHAIN_INPUTS}/{key}", load)


def _chain_evidence(reader, store, contig: str, *, include_source: bool = True) -> tuple[Any, Any, Any, Any]:
    """Cache count-free evidence; defer assembly arrays to their consumer."""
    from ...contracts.evidence import ContigEvidence
    from ..evidence import records as evidence_records

    request = evidence_records.result_reader(store, reader.manifest, product="evidence", contig=contig)
    if request is None:
        raise SettingsError(f"{contig}: selection and assembly need complete evidence")

    def load() -> tuple[Any, Any]:
        evidence = reader.read(request, contig)
        if not isinstance(evidence, ContigEvidence):
            raise SettingsError(f"{contig}: selection and assembly need complete evidence")
        return evidence, evidence.founder_view()

    items = ",".join(getattr(request, "items", None) or ())
    evidence, founder = _chain_input(f"evidence/{request.identity}/{items}", load)
    if not include_source:
        return request, evidence, founder, None
    from ...science.assembly.evidence import AssemblyEvidenceSource
    from ..observation import records as observation_records

    source = AssemblyEvidenceSource(
        founder.positions,
        founder.likelihoods,
        founder.observed,
        founder.discovery_sites,
        request.identity,
        loo=evidence.loo_frequencies,
        outlier_rate=observation_records.outlier_rate_blocks(reader, store),
        allele_misread=observation_records.allele_misread(),
    )
    return request, evidence, founder, source
