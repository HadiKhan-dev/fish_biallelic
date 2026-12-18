"""Identity and reader for compact pedigree inputs from the corrected reference decode."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ...contracts.payload import from_payload
from ...contracts.pedigree import ReferenceProjection
from ...core.errors import InputError, InvariantError
from ...store.protocol import NumericalPolicy, read_items
from ...store.store import CheckpointStore
from ..record_support import DerivationCache, has_contig, stage_derivation, stamp_contigs, stamp_scope, validated_contig
from . import records

REFIT_REFERENCE = "painting/refit_reference"
SCHEMA = ReferenceProjection.schema


@dataclass(frozen=True)
class Reader:
    identity: str
    product: str
    key: str = REFIT_REFERENCE
    schema: int = SCHEMA

    def decode(self, payload: Mapping[str, Any]) -> ReferenceProjection:
        return from_payload(ReferenceProjection, payload)


_EXPECTED: DerivationCache[Reader] = DerivationCache()
_RUN_KEYS = ("observation", "relatedness/families", "painting/calibration")
_CONTIG_KEYS = ("input/payload", "evidence", "assembly/final", "painting")

__all__ = ["REFIT_REFERENCE", "SCHEMA", "derivation", "expected", "result_reader"]


def derivation(
    painting_identity: str,
    refit_identity: str,
    contamination_identity: str,
    *,
    markers_per_bin: int,
    numerical_policy: NumericalPolicy | None = None,
) -> str:
    """Bind the fine painting, refit, contamination decision and selected-marker support rule."""
    return stage_derivation(
        ("stages.painting.repaint",),
        dict(product=REFIT_REFERENCE, markers_per_bin=markers_per_bin),
        dict(painting=painting_identity, refit=refit_identity, contamination=contamination_identity),
        policy=numerical_policy,
    ).identity


def _derive_expected(
    store: CheckpointStore, manifest: Mapping[str, Any], *, product: str, contig: str | None = None
) -> Reader:
    from ..refit import records as refit_records
    from . import contamination_records

    with stamp_scope():
        painting = records.expected(store, manifest, product="painting", contig=contig)
        refit = refit_records.expected(store, manifest, product="refit", contig=contig)
        if painting is None or refit is None:
            raise InvariantError("the reference projection requires the painting and the founder refit")
        contamination = contamination_records.expected(store, manifest, product="contamination")
    identity = derivation(
        painting.identity,
        refit.identity,
        contamination.identity,
        markers_per_bin=manifest["parameters"]["pedigree"]["preparation"]["markers_per_bin"],
        numerical_policy=NumericalPolicy(**manifest["numerical_policy"]),
    )
    return Reader(identity, product, key=REFIT_REFERENCE)


def expected(
    store: CheckpointStore, manifest: Mapping[str, Any], *, product: str, contig: str | None = None
) -> Reader:
    """Rebuild the identity from the checked painting and refit requests; never read it from this
    product's own envelope."""
    if product != "refit_reference":
        raise InputError(f"unsupported reference projection reader product {product!r}")
    from ..relatedness.working_map import infers_rate

    bound_contig = contig if has_contig(manifest, contig) else None
    stamped = stamp_contigs(manifest, include_excluded=infers_rate(manifest))
    found = _EXPECTED.get_or_compute(
        store,
        manifest,
        (product, contig),
        lambda: _derive_expected(store, manifest, product=product, contig=contig),
        contig=bound_contig,
        contigs=stamped,
        run_keys=_RUN_KEYS,
        contig_keys=_CONTIG_KEYS,
    )
    assert found is not None
    return found


def result_reader(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
) -> Reader | None:
    """Request the reference-grid trajectory labels for the pedigree, when published."""
    if product != "refit_reference":
        raise InputError(f"unsupported reference projection product {product!r}")
    contig = validated_contig(manifest, contig, "reference projection")
    file = store.contig(contig)
    if not file.has(REFIT_REFERENCE):
        return None
    request = expected(store, manifest, product=product, contig=contig)
    if read_items(file, REFIT_REFERENCE, request.identity, ("schema",)) is None:
        return None
    return request
