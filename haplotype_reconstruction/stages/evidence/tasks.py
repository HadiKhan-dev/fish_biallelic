"""Bind source content and execute the per-contig evidence transition (EC11/25).

Owns payload caching, task resources and publication; all calculations live in
science/evidence. Simulation identity is design plus realised seed, with no VCF
payload. Method: docs/methods/evidence.md#stage.4.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from ...contracts.source import ContigReads
from ...core.concurrency import threaded_each
from ...engine.cpu import CpuBudget, budget_context, thread_team
from ...science.evidence.parameters import EvidenceParameters
from ...science.evidence.run import prepare_contig
from ...store.protocol import NumericalPolicy, bind_payload_identity, cached_payload_identity, payload_identity
from ...store.store import CheckpointStore
from ..framework import RecordKey, ResourceRequest, Task
from ..inputs.sources import CanonicalOrderSource
from . import records

__all__ = ["run_contig", "task"]


def _search_alleles_reversed_resolved(ref: Iterable[str], alt: Iterable[str]) -> bool | None:
    """Return the canonical REF/ALT orientation if resolved by symmetric outer pairs, else None."""
    ref_list = ref if isinstance(ref, Sequence) else list(ref)
    alt_list = alt if isinstance(alt, Sequence) else list(alt)
    if len(ref_list) != len(alt_list):
        raise ValueError("ref and alt must have equal length")
    n = len(ref_list)
    for i in range((n + 1) // 2):
        j = n - 1 - i
        a1, b1 = ref_list[i].upper(), alt_list[i].upper()
        a2, b2 = ref_list[j].upper(), alt_list[j].upper()
        ok1 = a1 != b1
        ok2 = (j != i) and (a2 != b2)
        if not ok1 and not ok2:
            continue
        if ok1 and not ok2:
            return a1 > b1
        if ok2 and not ok1:
            return a2 > b2
        key1 = (a1, b1) if a1 < b1 else (b1, a1)
        key2 = (a2, b2) if a2 < b2 else (b2, a2)
        if key1 != key2:
            return (a1 > b1) if key1 < key2 else (a2 > b2)
        bit1, bit2 = a1 > b1, a2 > b2
        if bit1 == bit2:
            return bit1
    return None


def _search_alleles_reversed(ref: Iterable[str], alt: Iterable[str]) -> bool:
    """Choose a canonical allele frame that toggles under global REF/ALT exchange and stays invariant under
    chromosome mirroring (reversing site order). Inspects symmetric outer pairs (i, n - 1 - i) and selects the
    smaller unordered nucleotide pair key (swap-invariant); balanced opposing pairs skip inward."""
    resolved = _search_alleles_reversed_resolved(ref, alt)
    return False if resolved is None else resolved


def run_contig(
    root: str | Path, source: CanonicalOrderSource, contig: str, parameters: EvidenceParameters, *, team: int = 1
) -> str:
    """Prepare/publish one contig, or resume an identical derivation without loading its arrays.

    The source is already canonical and init has bound simulation seeds. A changed
    consumed payload refuses resume. Only this contig's capability is writable.
    """
    store = CheckpointStore(root, nthreads=team)
    file = store.scatter_view(contig).contig
    decoded: list[tuple[ContigReads, bool]] = []

    def read_vcf() -> str:
        reads, payload = source.read_with_payload(contig, team)
        decoded.append((reads, _search_alleles_reversed(payload.ref, payload.alt)))
        return payload_identity(payload)
    if source.kind == "vcf":
        consumed = cached_payload_identity(file, source.path, read_vcf)
    else:
        consumed = bind_payload_identity(file, source.payload_identity(contig))
    from ...contracts.payload import to_payload

    manifest = dict(
        contigs=(contig,), sample_ids=source.sample_ids(), parameters={"evidence": to_payload(parameters)},
        ties={"reverse": source.reverse}, numerical_policy=to_payload(NumericalPolicy.current()),
    )
    derivation = records.expected(store, manifest, product="evidence", contig=contig).identity
    if records.complete(file, derivation):
        return derivation
    if source.kind == "vcf":
        if not decoded:
            bind_payload_identity(file, read_vcf())
        reads, reversed_alleles = decoded.pop()
    else:
        reads = source.reads(contig, team)
        end_pos = reads.positions[[0, -1]] if len(reads.positions) > 1 else reads.positions[:1]
        ref, alt, _ = source.site_alleles(contig, end_pos)
        resolved = _search_alleles_reversed_resolved(ref, alt)
        if resolved is None and len(reads.positions) > 2:
            full_ref, full_alt, _ = source.site_alleles(contig, reads.positions)
            reversed_alleles = _search_alleles_reversed(full_ref, full_alt)
        else:
            reversed_alleles = False if resolved is None else resolved
    n_samples = reads.n_samples

    def cohort_windows(function, windows):
        # The 116-library TroMau contigs used 85% of two seats in the
        # archived exact LOO replay. Wider leases stall on tile gathering.
        if n_samples <= 128 and len(windows) <= 84:
            with thread_team(cap=2) as width, budget_context(CpuBudget.fixed(width)):
                return threaded_each(function, windows)
        return threaded_each(function, windows)

    with thread_team(default=team):
        prepared = prepare_contig(
            reads, parameters, team, map_work=threaded_each, map_cohort=cohort_windows,
            reverse=source.reverse, search_alleles_reversed=reversed_alleles,
        )
    # Pair-backed output no longer owns coded raw count rows. Release the input
    # before publication; dense fallback rows remain alive through prepared.
    del reads
    records.write_read_sharing(file, prepared.read_sharing, derivation)
    records.write(file, prepared, derivation, payload_identity=consumed)
    return derivation


# Evidence contig work (VCF decode, site QC, read calibration, LOO frequencies, site info) saturates at ~2-4 threads;
# right-sizing max_cores lets the scheduler open more contig lanes on wide nodes (A35-06).
_EVIDENCE_MAX_CORES = 4


def task(key, context) -> Task:
    """Declare one production evidence contig with a right-sized core lease."""
    from ...core.errors import SettingsError

    if context.source is None:
        raise SettingsError("evidence requires a checked observation source")
    return Task(key, run_contig,
                args=(context.root, context.source, key.scope, context.resolved.parameters.evidence),
                outputs=(RecordKey(key.scope, records.EVIDENCE),),
                resources=ResourceRequest(min_cores=1, max_cores=min(max(1, int(context.cores)), _EVIDENCE_MAX_CORES)),
                affinity=key.scope, thread_argument="team")
