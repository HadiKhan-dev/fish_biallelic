"""Publish painting and its optional packed-emission and read-depth caches independently.

Reads verify caller-supplied derivations. Four load routes independently select
reconstructed panels and emissions. Full posteriors are never stored: the product keeps the decoded pair path and
the top faithful pair masses (contracts.painting.ComponentPainting).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from ...contracts.assembly import AssemblyProduct, JoinSummaryView
from ...contracts.painting import (
    PAINTING_SCHEMA,
    PAINTING_SUMMARY_SCHEMA,
    LabelContinuity,
    Painting,
    PaintingSummary,
    painting_from_payload,
    painting_to_payload,
)
from ...contracts.panels import FounderComponent, PreparedPanel
from ...contracts.payload import from_payload, to_payload
from ...contracts.roles import require_schema
from ...core.errors import InputError, InvariantError
from ...core.ties import TieSettings
from ...science.painting.parameters import PaintingParameters
from ...store.container import CheckpointFile
from ...store.protocol import NumericalPolicy, bound_payload_identity, publish, read_items, resume
from ...store.store import CheckpointStore
from ..record_support import (
    DerivationCache,
    TieSource,
    has_contig,
    manifest_policy_and_ties,
    record_progress,
    stage_derivation,
    stamp_contigs,
    stamp_scope,
    validated_contig,
)

__all__ = [
    "PAINTING",
    "SUMMARY",
    "CACHE",
    "DIAGNOSTICS",
    "IDENTITY",
    "SCHEMA",
    "Adapter",
    "write",
    "load",
]
PAINTING = "painting"
SUMMARY = "painting/summary"
CACHE = "painting/cache"
# Raw per-contig ceiling for the adaptive depth widths. The admission estimate
# includes a gathered batch and a codec buffer alongside the retained arrays.
OFFSET_CACHE_BYTES = 32 << 20
OFFSET_WORKING_SET_BYTES = 3 * OFFSET_CACHE_BYTES
DIAGNOSTICS = "painting/diagnostics"
IDENTITY = "identity/painting"
SCHEMA = PAINTING_SCHEMA  # the painting product's payload version (contracts.painting)
Assembly = tuple[tuple[PreparedPanel, ...], tuple[FounderComponent, ...]]
# A23-S3: root on tasks/records rather than the whole science.painting package so unrelated
# calibration/contamination/observation_fit modules do not enter painting's code-dependency closure.
_CODE_ROOTS = ("stages.painting.tasks", "stages.painting.records")


def derivation(
    parameters: PaintingParameters,
    *,
    contig: str,
    sample_ids: tuple[str, ...],
    assembly_identity: str,
    evidence_identity: str,
    payload_identity: str,
    map_identity: str,
    calibration_identity: str,
    ties: TieSettings = TieSettings(),
    numerical_policy: NumericalPolicy | None = None,
) -> str:
    """Bind scientific inputs and convention; exclude cache, batches and thread counts."""
    return stage_derivation(
        _CODE_ROOTS,
        dict(parameters=parameters, contig=contig, sample_ids=sample_ids),
        dict(
            assembly_final=assembly_identity,
            evidence=evidence_identity,
            payload=payload_identity,
            map=map_identity,
            calibration=calibration_identity,
        ),
        policy=numerical_policy,
        reverse=ties.reverse,
        keep=ties.keep,
    ).identity


def progress(file: CheckpointFile) -> dict[str, Any]:
    """Report durable publication from the container index without decoding arrays.

    This is work status only; the result reader checks schema and compatibility
    with the independently bound request before exposing scientific products.
    """
    return record_progress(file, PAINTING)


class Adapter:
    """Product codec; cache buffers have their own publication and lifetime."""

    schema = SCHEMA

    def encode(self, product: Painting) -> dict[str, Any]:
        payload = painting_to_payload(product)
        payload.pop("packed_emissions")
        return payload

    def decode(self, payload: Mapping[str, Any], *, assembly: Assembly | None = None) -> Painting:
        return painting_from_payload(payload, assembly=assembly)


def write(
    file: CheckpointFile,
    identity: str,
    painting: Painting,
    summary: PaintingSummary,
    *,
    evidence_identity: str | None = None,
    key: str = PAINTING,
    offset_support: dict[tuple[int, int], np.ndarray] | None = None,
) -> None:
    """Publish cache and summary first, scientific product last as the commit record."""
    cache: dict[str, Any] = {
        "schema": SCHEMA, "packed_emissions": [component.packed_emissions for component in painting.components]
    }
    if offset_support:
        cache["offset_support"] = offset_support
    publish(file, key + "/cache", identity, cache)
    publish(file, key + "/summary", identity, to_payload(summary))
    publish(file, "identity/" + key, identity, {"schema": SCHEMA, "identity": identity, "evidence_identity": evidence_identity})
    publish(file, key, identity, Adapter().encode(painting))


def offset_support(file: CheckpointFile, identity: str) -> dict[tuple[int, int], np.ndarray]:
    """Recover optional depth widths under the fine painting's independently checked identity."""
    cache = read_items(file, CACHE, identity, ("schema", "offset_support"))
    if cache is None:
        return {}
    require_schema(cache.payload, SCHEMA)
    spans = cache.payload.get("offset_support", {})
    for widths in spans.values():
        widths.flags.writeable = False
    return spans


def load(
    file: CheckpointFile, identity: str, *, assembly: Assembly | None = None, emissions: bool = True,
    genotypes: bool = True, key: str = PAINTING,
) -> Painting | None:
    """Read a matching product; assembly reconstructs panels, emissions adds the cache."""
    names: tuple[str, ...] = (
        "schema", "contig", "sample_ids", "parameters", "components", "label_continuity",
        *(("genotype_laws",) if genotypes else ()),
        "robustness_epsilon", "allele_misread", "emission_divisor", "path_divisor",
    )
    record = read_items(file, key, identity, names + (("rows",) if assembly is not None else ()))
    if record is None:
        return None
    payload = dict(record.payload)
    if emissions:
        cache = read_items(file, key + "/cache", identity, ("schema", "packed_emissions"))
        if cache is not None:
            require_schema(cache.payload, SCHEMA)
            payload["packed_emissions"] = cache.payload["packed_emissions"]
    return Adapter().decode(payload, assembly=assembly)


@dataclass(frozen=True)
class PaintingReport:
    """Read-only report inputs, including each recorded final/feedback search once."""

    painting: Painting
    positions: np.ndarray
    observed: np.ndarray
    searches: tuple[tuple[int, int, int, JoinSummaryView], ...]
    feedback_searches: tuple[tuple[int, int, int, JoinSummaryView], ...]


@dataclass(frozen=True)
class Reader:
    """Results request with identity derived independently from the bound manifest."""

    identity: str
    product: str
    assembly: Assembly | None = None
    packed_emissions: tuple[np.ndarray | None, ...] | None = None
    positions: np.ndarray | None = None
    observed: np.ndarray | None = None
    searches: tuple[tuple[int, int, int, JoinSummaryView], ...] = ()
    feedback_searches: tuple[tuple[int, int, int, JoinSummaryView], ...] = ()
    key: str = PAINTING
    schema: int = SCHEMA
    genotypes: bool = True

    @property
    def items(self) -> tuple[str, ...] | None:
        if self.product == "summary":
            return None
        if self.product == "tie_sources":
            return ("schema", "label_continuity")
        names: tuple[str, ...] = (
            "schema", "contig", "sample_ids", "parameters", "components", "label_continuity",
            *(("genotype_laws",) if self.genotypes else ()),
            "robustness_epsilon", "allele_misread", "emission_divisor", "path_divisor",
        )
        return names + (("rows",) if self.assembly is not None else ())

    def decode(self, payload: Mapping[str, Any]) -> Painting | PaintingSummary | PaintingReport | tuple[TieSource, ...]:
        if self.product == "summary":
            return from_payload(PaintingSummary, payload)
        if self.product == "tie_sources":
            require_schema(payload, self.schema)
            continuity = tuple(from_payload(LabelContinuity, item) for item in payload["label_continuity"])
            return (TieSource("painting", tuple(outcome.tie_events for outcome in continuity)),)
        data = dict(payload)
        if self.packed_emissions is not None:
            data["packed_emissions"] = self.packed_emissions
        painting = painting_from_payload(data, assembly=self.assembly)
        if self.product == "painting_report":
            if self.positions is None or self.observed is None:
                raise InvariantError("painting report requires checked evidence arrays")
            return PaintingReport(painting, self.positions, self.observed, self.searches, self.feedback_searches)
        return painting


_UPSTREAM: DerivationCache[tuple[str, str, str, str, str]] = DerivationCache(require_fixed=False)
_EXPECTED: DerivationCache[Reader] = DerivationCache()
_UPSTREAM_RUN_KEYS = ("observation", "relatedness/families")
_UPSTREAM_CONTIG_KEYS = ("input/payload", "evidence", "assembly/final")
_EXPECTED_RUN_KEYS = ("observation", "relatedness/families", "painting/calibration")


def bound_upstream(
    store: CheckpointStore, manifest: Mapping[str, Any], contig: str
) -> tuple[str, str, str, str, str] | None:
    """(assembly key, assembly identity, evidence key, evidence identity, working-map identity) of one contig, from
    its checked final-assembly and evidence readers; None while either is unpublished (never remembered)."""
    from ..assembly import records as assembly_records
    from ..evidence import records as evidence_records
    from ..relatedness.working_map import infers_rate, map_identity

    bound_contig = contig if has_contig(manifest, contig) else None
    # Assembly binds sibling observation/read-memory inputs; under adopt, map_identity also binds excluded contigs (T2-09).
    siblings = stamp_contigs(manifest, include_excluded=infers_rate(manifest))

    def _compute() -> tuple[str, str, str, str, str] | None:
        with stamp_scope():
            assembled = assembly_records.result_reader(store, manifest, product="assembly", contig=contig)
            evidence = evidence_records.result_reader(store, manifest, product="evidence", contig=contig)
            if assembled is None or evidence is None:
                return None
            return (
                assembled.key,
                assembled.identity,
                evidence.key,
                evidence.identity,
                map_identity(store, manifest, contig),
            )

    return _UPSTREAM.get_or_compute(
        store,
        manifest,
        (contig,),
        _compute,
        contig=bound_contig,
        contigs=siblings,
        run_keys=_UPSTREAM_RUN_KEYS,
        contig_keys=_UPSTREAM_CONTIG_KEYS,
    )


def expected(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    calibration_identity: str | None = None,
) -> Reader | None:
    """Rebuild painting identity from checked assembly/evidence requests and run settings.

    Never read an expected identity from this product's own envelope. Physical
    cache presence is independent of the scientific identity and its schema. Derived once per process and run
    folder (_EXPECTED). Pass ``calibration_identity`` when the caller has already verified the run's published
    calibration record to avoid re-deriving calibration during painting tasks.
    """
    from ..relatedness.working_map import infers_rate

    bound_contig = contig if has_contig(manifest, contig) else None
    siblings = stamp_contigs(manifest, include_excluded=infers_rate(manifest))
    scope = (contig, product) if calibration_identity is None else (contig, product, calibration_identity)
    if calibration_identity is None:
        compute = lambda: _derive_expected(store, manifest, product=product, contig=contig)
    else:
        compute = lambda: _derive_expected(
            store, manifest, product=product, contig=contig, calibration_identity=calibration_identity
        )
    return _EXPECTED.get_or_compute(
        store,
        manifest,
        scope,
        compute,
        contig=bound_contig,
        contigs=siblings,
        run_keys=_EXPECTED_RUN_KEYS,
        contig_keys=_UPSTREAM_CONTIG_KEYS,
    )


def _derive_expected(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    calibration_identity: str | None = None,
) -> Reader | None:
    """expected, derived afresh."""
    contig = validated_contig(manifest, contig, "painting")
    if product not in ("painting", "reference", "summary", "tie_sources", "painting_report"):
        raise InputError(f"unsupported painting reader product {product!r}")
    file = store.contig(contig)
    with stamp_scope():
        bound = bound_upstream(store, manifest, contig)
        if bound is None:
            raise InvariantError("painting requires published assembly and evidence")
        assembly_key, assembly_identity, evidence_key, evidence_identity, working_map = bound
        # Identity checks read headers only; the assembly payload is decoded only when panels are wanted.
        checked_assembly = read_items(file, assembly_key, assembly_identity, ("schema",))
        checked_evidence = read_items(file, evidence_key, evidence_identity, ("schema",))
        if checked_assembly is None or checked_evidence is None:
            raise InvariantError("painting upstream publication is incomplete")
        parameters = from_payload(PaintingParameters, manifest["parameters"]["painting"])
        policy, ties = manifest_policy_and_ties(manifest)
        if calibration_identity is None:
            from . import calibration_records

            calibrated = calibration_records.result_reader(store, manifest)
            if calibrated is None:
                raise InvariantError("painting requires run calibration; run haplotypes calibrate after all assemblies")
            calibration_identity = calibrated.identity
        expected_identity = derivation(
            parameters,
            contig=contig,
            sample_ids=tuple(manifest["sample_ids"]),
            assembly_identity=assembly_identity,
            evidence_identity=evidence_identity,
            payload_identity=bound_payload_identity(file),
            map_identity=working_map,
            calibration_identity=calibration_identity,
            ties=ties,
            numerical_policy=policy,
        )
    key = SUMMARY if product == "summary" else PAINTING
    return Reader(
        expected_identity,
        product,
        key=key,
        schema=PAINTING_SUMMARY_SCHEMA if product == "summary" else PAINTING_SCHEMA,
    )


def result_reader(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    panels: bool = True,
    emissions: bool = True,
    genotypes: bool = True,
) -> Reader | None:
    """Attach requested panel/cache views to the shared expected publication."""
    from ..assembly import records as assembly_records
    from ..evidence import records as evidence_records

    contig = validated_contig(manifest, contig, "painting")
    if product not in ("painting", "reference", "summary", "tie_sources", "painting_report"):
        raise InputError(f"unsupported painting reader product {product!r}")
    file = store.contig(contig)
    if not file.has(PAINTING):
        return None
    request = expected(store, manifest, product=product, contig=contig)
    expected_identity = request.identity
    if read_items(file, request.key, expected_identity, ("schema",)) is None:
        return None
    if product == "summary":
        return request
    assembly = None
    if (panels and product in ("painting", "reference")) or product == "painting_report":
        # expected checked the assembly and evidence headers; their readers are needed only for these views
        assembled = assembly_records.result_reader(store, manifest, product="assembly", contig=contig)
        assembly_record = resume(file, assembled.key, assembled.identity)
        if assembly_record is None:
            raise InvariantError("painting upstream publication is incomplete")
        value = cast(AssemblyProduct, assembled.decode(assembly_record.payload))
        assembly = (tuple(value.prepared), tuple(value.components))
    packed = None
    if emissions and product in ("painting", "reference"):
        cache = read_items(file, request.key + "/cache", expected_identity, ("schema", "packed_emissions"))
        if cache is not None:
            require_schema(cache.payload, SCHEMA)
            packed = tuple(cache.payload["packed_emissions"])
    if product == "painting_report":
        evidence = evidence_records.result_reader(store, manifest, product="evidence", contig=contig)
        arrays = evidence_records.load_arrays(file, ("positions", "observed"), expected_identity=evidence.identity)
        arrays["observed"].flags.writeable = False
        histories: list[tuple[tuple[int, int, int, JoinSummaryView], ...]] = []
        for round_name in (None, "l1", "l2"):
            request = assembly_records.result_reader(
                store, manifest, product="join_searches", contig=contig, round_name=round_name
            )
            if request is None:
                if round_name is None:
                    raise InvariantError("painting report requires final assembly search history")
                histories.append(())
                continue
            request = cast(assembly_records.JoinSearchReader, request)
            saved = read_items(file, request.key, request.identity, request.items)
            if saved is None:
                raise InvariantError("painting report search history is incomplete")
            histories.append(cast(tuple[tuple[int, int, int, JoinSummaryView], ...], request.decode(saved.payload)))
        return Reader(
            expected_identity,
            product,
            assembly,
            positions=arrays["positions"],
            observed=arrays["observed"],
            searches=histories[0],
            feedback_searches=histories[1] + histories[2],
            genotypes=genotypes,
        )
    return Reader(expected_identity, product, assembly, packed, key=request.key, genotypes=genotypes)


__all__ += ["Reader", "TieSource", "PaintingReport", "result_reader"]


def require_evidence_binding(file: CheckpointFile, identity: str, evidence_identity: str) -> None:
    """Reject a painting made from another evidence product before conditional refit."""
    binding = resume(file, IDENTITY, identity)
    if binding is None or binding.payload.get("evidence_identity") != evidence_identity:
        raise InvariantError("painting is not bound to the current evidence identity")


__all__ += ["require_evidence_binding"]


__all__ += ["progress"]
