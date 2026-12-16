"""Records of the per-library contamination stages (4.22 QC A): keys, identities, the reader and the run's decision.

stages.painting.contamination owns the actions (the contig's cells, the run's decision, corrected evidence for the
consumers); this module is what the results layer and the consumers' identities read. Cells bind the painting's and
the evidence's published identities; the decision binds every analysed contig's cells.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...core.errors import InputError, InvariantError
from ...science.painting.parameters import (
    CONTAMINATION_ALPHA_FLOOR,
    CONTAMINATION_CARE_ALPHA,
    CONTAMINATION_DONOR_RESIDUAL,
    CONTAMINATION_Z_FLOOR,
)
from ...store.container import CheckpointFile
from ...store.protocol import NumericalPolicy, resume
from ...store.store import CheckpointStore
from ..record_support import (
    DerivationCache,
    RecordReader,
    dict_reader,
    has_contig,
    included_contigs,
    result_reader_if_present,
    scoped_map,
    stage_derivation,
    stamp_contigs,
    stamp_scope,
    validated_contig,
)

CELLS = "painting/contamination_cells"
CONTAMINATION = "painting/contamination"
SCHEMA = 2  # 2 (4.36): cells carry the soft sites; painted genotypes from the label pair posterior
_CODE = ("science.painting.contamination", "stages.painting.contamination", "stages.painting.contamination_records")

__all__ = [
    "CELLS",
    "CONTAMINATION",
    "SCHEMA",
    "Reader",
    "cells_derivation",
    "decision",
    "derivation",
    "expected",
    "progress",
    "result_reader",
]


def _settings() -> dict[str, float]:
    return dict(
        alpha_floor=CONTAMINATION_ALPHA_FLOOR,
        z_floor=CONTAMINATION_Z_FLOOR,
        donor_residual=CONTAMINATION_DONOR_RESIDUAL,
        care_alpha=CONTAMINATION_CARE_ALPHA,
    )


def cells_derivation(
    painting_identity: str, evidence_identity: str, *, numerical_policy: NumericalPolicy | None = None
) -> str:
    """A contig's contamination cells: the painting's and the evidence's identities."""
    return stage_derivation(
        _CODE,
        dict(product=CELLS, settings=_settings()),
        dict(painting=painting_identity, evidence=evidence_identity),
        policy=numerical_policy,
    ).identity


def derivation(cells: Mapping[str, str], *, numerical_policy: NumericalPolicy | None = None) -> str:
    """The run's contamination decision: every analysed contig's cells identity."""
    return stage_derivation(
        _CODE,
        dict(product=CONTAMINATION, settings=_settings()),
        cells,
        policy=numerical_policy,
    ).identity


def Reader(identity: str, product: str, key: str, schema: int = SCHEMA) -> RecordReader[dict[str, Any]]:
    """A checked request for one contamination product (stages.inputs.protocol.ProductReader)."""
    del product
    return dict_reader(identity, key, schema=schema, drop_schema=True)


_EXPECTED: DerivationCache[RecordReader[dict[str, Any]]] = DerivationCache()
_RUN_KEYS = ("observation", "relatedness/families", "painting/calibration")
_CONTIG_KEYS = ("input/payload", "evidence", "assembly/final", "painting")


def expected(
    store: CheckpointStore, manifest: Mapping[str, Any], *, product: str, contig: str | None = None
) -> RecordReader[dict[str, Any]]:
    """Rebuild the identity from the checked published painting and evidence requests (cells) or every analysed
    contig's cells (the decision); never read it from the product's own envelope."""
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


def _derive_expected(
    store: CheckpointStore, manifest: Mapping[str, Any], *, product: str, contig: str | None = None
) -> RecordReader[dict[str, Any]]:
    """expected, derived afresh."""
    from ..evidence import records as evidence_records
    from . import records as painting_records

    policy = NumericalPolicy(**manifest["numerical_policy"])
    if product == "cells":
        contig = validated_contig(manifest, contig, "contamination")
        with stamp_scope():
            painting = painting_records.result_reader(
                store, manifest, product="painting", contig=contig, panels=False, emissions=False
            )
            evidence = evidence_records.result_reader(store, manifest, product="evidence", contig=contig)
        if painting is None or evidence is None:
            raise InvariantError(f"{contig}: contamination cells require the published painting and evidence")
        return Reader(cells_derivation(painting.identity, evidence.identity, numerical_policy=policy), product, CELLS)
    if product == "contamination":
        contigs = included_contigs(manifest)
        with stamp_scope():
            identities = scoped_map(lambda c: expected(store, manifest, product="cells", contig=c).identity, contigs)
        return Reader(
            derivation(dict(zip(contigs, identities, strict=True)), numerical_policy=policy),
            product,
            CONTAMINATION,
        )
    raise InputError(f"unsupported contamination product {product!r}")


def result_reader(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    **options: Any,
) -> RecordReader[dict[str, Any]] | None:
    """The published product's request, None before it exists."""
    del options
    if product not in ("cells", "contamination"):
        raise InputError(f"unsupported contamination product {product!r}")
    if product == "cells":
        contig = validated_contig(manifest, contig, "contamination")
    file = store.run if product == "contamination" else store.contig(contig)
    key = CONTAMINATION if product == "contamination" else CELLS
    return result_reader_if_present(
        file,
        key,
        lambda: expected(store, manifest, product=product, contig=contig),
        verify_identity=True,
    )


def progress(file: CheckpointFile) -> dict[str, Any]:
    """Status rows: whether the contig's cells are published."""
    return {"cells": bool(file.has(CELLS))}


def decision(store: CheckpointStore, manifest: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """The run's published decision and its identity (consumers bind the identity)."""
    request = expected(store, manifest, product="contamination")
    saved = resume(store.run, CONTAMINATION, request.identity)
    if saved is None:
        raise InvariantError("the run's contamination decision is not published")
    return request.identity, request.decode(saved.payload)
