"""Own the founder-release codec and its independently bound input identities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from ...contracts.assembly import FounderRelease
from ...contracts.payload import from_payload
from ...core.errors import InputError, InvariantError
from ...store.protocol import NumericalPolicy, read_items
from ...store.store import CheckpointStore
from ..inputs.protocol import cached_bound_payload_identity
from ..record_support import (
    RecordReader,
    dataclass_reader,
    manifest_policy_and_ties,
    result_reader_if_present,
    stage_derivation,
    validated_contig,
)

RELEASE = "release"
SCHEMA = 1
_CODE_ROOTS = ("haplotype_reconstruction.stages.release.compute",)


@dataclass(frozen=True)
class _ReleaseReader(RecordReader[FounderRelease]):
    """Release reader carrying the already-bound upstream requests from ``expected()`` (A07-10)."""

    upstream_requests: Mapping[str, Any] | None = None


def derivation(
    upstream: Mapping[str, str], *, reverse: bool = False, numerical_policy: NumericalPolicy | None = None
) -> str:
    """Bind all four upstream derivations and the common evidence payload identity."""
    required = {"assembly", "painting", "refit", "evidence", "payload"}
    if set(upstream) != required:
        raise InvariantError(f"release identity needs {sorted(required)}")
    return stage_derivation(_CODE_ROOTS, {}, upstream, policy=numerical_policy, reverse=reverse).identity


def Reader(identity: str, key: str = RELEASE, schema: int = SCHEMA) -> RecordReader[FounderRelease]:
    """A founder release under the stage's expected derivation."""
    return dataclass_reader(FounderRelease, identity, key, schema=schema)


def expected_with_requests(
    store: CheckpointStore, manifest: Mapping[str, Any], *, product: str, contig: str
) -> tuple[RecordReader[FounderRelease], dict[str, Any]]:
    """Bind the checked assembly, painting, refit and evidence once and return both reader and upstream requests."""
    from ..assembly import records as assembly_records
    from ..evidence import records as evidence_records
    from ..painting import records as painting_records
    from ..refit import records as refit_records

    if product != "release":
        raise InputError("release reader requires a bound contig")
    contig = validated_contig(manifest, contig, "release")
    file = store.contig(contig)
    requests = dict(
        assembly=assembly_records.result_reader(store, manifest, product="assembly", contig=contig),
        painting=painting_records.result_reader(
            store, manifest, product="painting", contig=contig, panels=False, emissions=False
        ),
        refit=refit_records.result_reader(store, manifest, product="refit", contig=contig, panels=False),
        evidence=evidence_records.result_reader(store, manifest, product="evidence", contig=contig),
    )
    upstream = {}
    for name, request in requests.items():
        if request is None or read_items(file, request.key, request.identity, ("schema",)) is None:
            raise InputError("release upstream publication is incomplete")
        upstream[name] = request.identity
    upstream["payload"] = cached_bound_payload_identity(file)
    policy, ties = manifest_policy_and_ties(manifest)
    identity = derivation(upstream, reverse=ties.reverse, numerical_policy=policy)
    reader = _ReleaseReader(
        identity,
        RELEASE,
        lambda payload: from_payload(FounderRelease, payload),
        schema=SCHEMA,
        upstream_requests=MappingProxyType(requests),
    )
    return reader, requests


def expected(
    store: CheckpointStore, manifest: Mapping[str, Any], *, product: str, contig: str
) -> RecordReader[FounderRelease]:
    """Bind the checked assembly, painting, refit and evidence in one place."""
    return expected_with_requests(store, manifest, product=product, contig=contig)[0]


def result_reader(
    store: CheckpointStore, manifest: Mapping[str, Any], *, product: str, contig: str | None = None
) -> RecordReader[FounderRelease] | None:
    """Read the same expected request when the release commit exists."""
    if contig is None:
        return None
    return result_reader_if_present(
        store.contig(contig),
        RELEASE,
        lambda: expected(store, manifest, product=product, contig=contig),
    )
