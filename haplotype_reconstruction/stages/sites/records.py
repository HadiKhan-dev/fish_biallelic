"""Decode ReleasedSites and derive checked read requests without running a stage.

Owns the schema-one sites codec and expected derivation calculation. Publication
and source verification remain in sites; results may depend only on this adapter.
Method: docs/methods/export.md#sites.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ...contracts.release import ReleasedSites
from ...core.errors import InvariantError
from ..record_support import DataclassAdapter, RecordReader, dataclass_reader, stage_derivation

if TYPE_CHECKING:
    from ...store.store import CheckpointStore


@dataclass(frozen=True)
class SitesAdapter(DataclassAdapter[ReleasedSites]):
    """Schema-one storage codec for the option-free ReleasedSites publication."""

    record_type: type[ReleasedSites] = ReleasedSites
    schema: int = 1


def derivation(evidence_identity: str, payload_identity: str, *, synthetic: bool = False) -> str:
    """Bind upstream evidence, consumed observations and source/stage code, without export options."""
    # A07-10: real VCF sites depend on inputs.vcf, not inputs.sources (keeping 13 simulation.* mods out).
    source_root = "stages.inputs.sources" if synthetic else "stages.inputs.vcf"
    roots = ("stages.sites.tasks", source_root, "stages.inputs.vcf_alleles")
    return stage_derivation(
        roots,
        {"synthetic": synthetic},
        {"evidence": evidence_identity, "payload": payload_identity},
        schema=1,
    ).identity


def SitesReader(identity: str, key: str = "sites", schema: int = 1) -> RecordReader[ReleasedSites]:
    """Results read request computed from verified upstream derivations, never the sites envelope."""
    return dataclass_reader(ReleasedSites, identity, key, schema=schema)


def expected(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str,
    evidence_identity: str | None = None,
    payload_identity: str | None = None,
) -> RecordReader[ReleasedSites]:
    """Recompute the sites request from evidence and the immutable source binding.

    Composition may pass checked upstream identities explicitly. Otherwise EV3's
    result_reader supplies its expected evidence derivation; the input binding is
    the immutable source record made at evidence construction, never this product.
    """
    if product != "sites":
        raise InvariantError(f"unsupported sites reader product {product!r}")
    if evidence_identity is None:
        from ..evidence import records

        request = records.result_reader(store, manifest, product="evidence", contig=contig)
        if request is None:
            raise InvariantError(f"{contig}: released sites require published evidence")
        evidence_identity = request.identity
    if payload_identity is None:
        from ...store.protocol import bound_payload_identity

        payload_identity = bound_payload_identity(store.contig(contig))
    source = manifest.get("source", {})
    synthetic = source.get("kind") == "simulation"
    return SitesReader(derivation(evidence_identity, payload_identity, synthetic=synthetic))


def result_reader(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str,
    evidence_identity: str | None = None,
    payload_identity: str | None = None,
) -> RecordReader[ReleasedSites]:
    """Expose the same expected sites request to read-only consumers."""
    return expected(
        store,
        manifest,
        product=product,
        contig=contig,
        evidence_identity=evidence_identity,
        payload_identity=payload_identity,
    )
