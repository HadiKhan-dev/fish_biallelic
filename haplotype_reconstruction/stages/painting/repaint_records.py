"""Lightweight record keys, derivation and reader for the reference-grid repaint (A27-16).

Separated from ``stages.painting.repaint`` so downstream record readers (such as ``stages.pedigree.prepare``)
can bind and read ``painting/refit_reference`` without pulling ``stages.painting.{compute,tasks,read_state}``
into their import graph or code-dependency closure.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...contracts.roles import require_schema
from ...core.errors import InputError, InvariantError
from ...store.protocol import NumericalPolicy, read_items, resume
from ...store.store import CheckpointStore
from ..record_support import DerivationCache, has_contig, stage_derivation, stamp_contigs, stamp_scope, validated_contig
from . import records

REFIT_REFERENCE = "painting/refit_reference"
SCHEMA = records.SCHEMA
_EXPECTED: DerivationCache[records.Reader] = DerivationCache()
_RUN_KEYS = ("observation", "relatedness/families", "painting/calibration")
_CONTIG_KEYS = ("input/payload", "evidence", "assembly/final", "painting")

__all__ = ["REFIT_REFERENCE", "SCHEMA", "derivation", "expected", "result_reader"]


def derivation(
    painting_identity: str,
    refit_identity: str,
    contamination_identity: str,
    *,
    numerical_policy: NumericalPolicy | None = None,
) -> str:
    """The reference-grid repaint's identity: the fine painting's, the founder refit's and the run's
    contamination decision (4.22 QC A: flagged libraries are decoded on corrected likelihoods)."""
    return stage_derivation(
        ("stages.painting.repaint",),
        dict(product=REFIT_REFERENCE),
        dict(painting=painting_identity, refit=refit_identity, contamination=contamination_identity),
        policy=numerical_policy,
    ).identity


def _derive_expected(
    store: CheckpointStore, manifest: Mapping[str, Any], *, product: str, contig: str | None = None
) -> records.Reader:
    from ..refit import records as refit_records
    from . import contamination_records

    with stamp_scope():
        painting = records.expected(store, manifest, product="painting", contig=contig)
        refit = refit_records.expected(store, manifest, product="refit", contig=contig)
        if painting is None or refit is None:
            raise InvariantError("the refit painting requires the painting and the founder refit")
        contamination = contamination_records.expected(store, manifest, product="contamination")
    identity = derivation(
        painting.identity,
        refit.identity,
        contamination.identity,
        numerical_policy=NumericalPolicy(**manifest["numerical_policy"]),
    )
    return records.Reader(identity, product, key=REFIT_REFERENCE)


def expected(
    store: CheckpointStore, manifest: Mapping[str, Any], *, product: str, contig: str | None = None
) -> records.Reader:
    """Rebuild the identity from the checked painting and refit requests; never read it from this
    product's own envelope."""
    if product != "refit_reference":
        raise InputError(f"unsupported refit painting reader product {product!r}")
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
    panels: bool = True,
    emissions: bool = True,
    genotypes: bool = True,
) -> records.Reader | None:
    """The published second painting's request (None before it exists). It carries no founder panels: they are the
    founder refit's (stages.refit.records)."""
    del panels
    if product != "refit_reference":
        raise InputError(f"unsupported refit painting reader product {product!r}")
    contig = validated_contig(manifest, contig, "refit painting")
    file = store.contig(contig)
    if not file.has(REFIT_REFERENCE):
        return None
    request = expected(store, manifest, product=product, contig=contig)
    if read_items(file, REFIT_REFERENCE, request.identity, ("schema",)) is None:
        return None
    packed = None
    if emissions:
        cache = resume(file, REFIT_REFERENCE + "/cache", request.identity)
        if cache is not None:
            require_schema(cache.payload, SCHEMA)
            packed = tuple(cache.payload["packed_emissions"])
    return records.Reader(request.identity, product, None, packed, key=REFIT_REFERENCE, genotypes=genotypes)
