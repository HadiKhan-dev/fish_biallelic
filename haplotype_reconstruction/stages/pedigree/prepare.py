"""Prepare and publish one contig's lean pedigree inputs (schema 10).

The task borrows painting/evidence, owns its result, and publishes only a complete
schema-10 product (painted state classes, bin sizes, founder alleles, and layout metadata).
Identities bind source derivations and numerical policy. Worker counts do not enter that identity.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

from ...contracts.evidence import ContigEvidence
from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.painting import Painting
from ...contracts.payload import from_payload, to_payload
from ...contracts.pedigree import ChromosomeSummaryView, PreparedChromosome, PreparedComponent
from ...contracts.roles import require_schema
from ...core.errors import InputError
from ...engine.cpu import claim_threads, thread_team
from ...science.pedigree import prepare as science
from ...science.pedigree.parameters import PreparationParameters
from ...science.pedigree.regimes import Layout
from ...store.container import CheckpointFile
from ...store.protocol import NumericalPolicy, claim, read_items, resume
from ...store.store import CheckpointStore
from ..framework import load_product, publish_product
from ..record_support import stage_derivation
from ..relatedness.working_map import map_identity

if TYPE_CHECKING:
    from ...science.pedigree.parameters import PedigreeParameters

KEY = "pedigree/prepared"


class PreparedAdapter:
    """Schema-10 lean prepared components with the contig's compact layout header.

    Decodes both schema-10 payloads and legacy schema-9 payloads (ignoring dropped source/read fields).
    """

    schema = 10
    read_schemas: tuple[int, ...] = (10, 9)

    def encode(self, value: PreparedChromosome) -> Mapping[str, Any]:
        payload = to_payload(value)
        payload["schema"] = self.schema
        return {**payload, "layout": [
            dict(selector=c.selector_switch_probability, fallback=c.selector_fallback_bp, bins=c.n_bins,
                 markers=c.informative_markers)
            for c in value.components]}

    def decode(self, payload: Mapping[str, Any]) -> PreparedChromosome:
        version = require_schema(payload, self.read_schemas)
        names = {f.name for f in fields(PreparedChromosome)}
        data = {k: v for k, v in payload.items() if k in names}
        if version == 9 and isinstance(data.get("components"), (list, tuple)):
            comp_names = {f.name for f in fields(PreparedComponent)}
            data["components"] = [
                {k: v for k, v in comp.items() if k in comp_names} if isinstance(comp, Mapping) else comp
                for comp in data["components"]
            ]
        data["schema"] = PreparedChromosome.schema
        return from_payload(PreparedChromosome, data)


# Prepared header items the material axis and the chromosome summary read (no component arrays).
LAYOUT_ITEMS = ("schema", "contig", "component_count", "omitted_reason", "layout", "configured_morgans")


def layout_summary(header: Mapping[str, Any]) -> tuple[Layout, ChromosomeSummaryView]:
    """Prepared header to the material axis and the original chromosome report summary; no block arrays."""
    parts = header["layout"]
    return (Layout(header["contig"], tuple(p["selector"] for p in parts), tuple(p.get("fallback") for p in parts)),
            ChromosomeSummaryView(header["contig"], header["component_count"], len(parts),
                                  sum(p["markers"] for p in parts), header["omitted_reason"],
                                  float(header["configured_morgans"])))


def derivation(
    parameters: PreparationParameters,
    upstream: Mapping[str, str],
    *,
    reverse: bool = False,
    numerical_policy: NumericalPolicy | None = None,
) -> str:
    """Bind painting, evidence and genetic-map identities in their configured order."""
    if set(upstream) != {"painting", "evidence", "genetic_map"}:
        raise InputError("prepared identity needs painting, evidence and genetic_map derivations")
    return stage_derivation(
        (__name__,),
        dict(preparation=parameters),
        upstream,
        policy=numerical_policy,
        reverse=reverse,
    ).identity


def run(
    painting: Painting,
    evidence: ContigEvidence,
    chromosome_map: ChromosomeGeneticMap,
    parameters: PreparationParameters,
    *,
    threads: int = 1,
    file: CheckpointFile | None = None,
    identity: str | None = None,
    _check_existing: bool = True,
) -> PreparedChromosome:
    """Return the lean prepared contig, reusing only a matching published identity."""
    if (file is None) != (identity is None):
        raise InputError("publication requires both file and identity")
    adapter = PreparedAdapter()
    if file is not None and _check_existing:
        assert identity is not None
        previous = load_product(file, KEY, identity, adapter)
        if previous is not None:
            return previous
    with thread_team(default=threads):
        product = science.prepare_chromosome(painting, evidence, chromosome_map, parameters, claim_threads)
    if file is not None:
        assert identity is not None
        publish_product(file, KEY, identity, product, adapter)
    return product


@dataclass(frozen=True)
class PreparedReference:
    """Small prepared completion; graph results never retain its component arrays."""

    contig: str
    identity: str
    omitted_reason: str | None


def _read_request(file: CheckpointFile, request: Any) -> Any:
    """Decode an upstream through its owner's independently derived reader contract."""
    if request is None:
        raise InputError(f"missing pedigree prerequisite in {file.label}")
    items = getattr(request, "items", None)
    value = (
        resume(file, request.key, request.identity)
        if items is None
        else read_items(file, request.key, request.identity, tuple(dict.fromkeys(("schema", *items))))
    )
    if value is None:
        raise InputError(f"missing pedigree prerequisite {file.label}:{request.key}")
    require_schema(value.payload, request.schema)
    return request.decode(value.payload)


def prepare_stored(
    root: str,
    manifest: Mapping[str, Any],
    chromosome_map: ChromosomeGeneticMap,
    parameters: PedigreeParameters,
    numerical_policy: NumericalPolicy,
    *,
    threads: int = 1,
) -> PreparedReference:
    """Load checked contig inputs, publish lean schema-10 preparation and return only its small cause."""
    from ..evidence import records as evidence_records
    from ..painting import repaint_records as painting_records  # the painting the pedigree reads (4.21 P)

    store = CheckpointStore(root, nthreads=threads)
    contig = chromosome_map.contig
    file = store.contig(contig)
    painted = painting_records.result_reader(
        store, manifest, product="refit_reference", contig=contig, panels=False, emissions=False,
    )
    observed = evidence_records.result_reader(store, manifest, product="evidence", contig=contig)
    if painted is None or observed is None:
        raise InputError(f"pedigree requires painting and evidence for {contig}")
    identity = derivation(
        parameters.preparation,
        dict(painting=painted.identity, evidence=observed.identity, genetic_map=map_identity(store, manifest, contig)),
        reverse=parameters.reverse_conventions,
        numerical_policy=numerical_policy,
    )
    cached = read_items(file, KEY, identity, ("schema", "contig", "omitted_reason"))
    if cached is not None:
        require_schema(cached.payload, PreparedAdapter.read_schemas)
        if cached.payload["contig"] != contig:
            raise InputError("prepared contig differs from its configured axis")
        return PreparedReference(contig, identity, cached.payload["omitted_reason"])
    with claim(file, KEY, identity) as needed:
        if not needed:
            cached = read_items(file, KEY, identity, ("schema", "contig", "omitted_reason"))
            if cached is None:
                raise InputError(f"missing prepared pedigree contig {contig}")
            require_schema(cached.payload, PreparedAdapter.read_schemas)
            if cached.payload["contig"] != contig:
                raise InputError("prepared contig differs from its configured axis")
            return PreparedReference(contig, identity, cached.payload["omitted_reason"])
        painting = _read_request(file, painted)
        evidence = _read_request(file, observed)
        if painting.sample_ids != tuple(manifest["sample_ids"]) or evidence.sample_ids != painting.sample_ids:
            raise InputError("pedigree preparation sample axes differ")
        # 4.22 QC A: flagged libraries read on contamination-corrected likelihoods. The prepared identity already
        # binds the run's contamination decision through the painting it reads (the repaint's identity includes it).
        from ..painting import contamination as contamination_stage

        evidence, corrected_rows = contamination_stage.corrected_evidence_with_rows(
            store, manifest, contig, evidence, evidence_identity=observed.identity
        )
        # 4.34 / 4.38: the observation law from the refit on (gated conversion/misfit overrides + allele-loss channel)
        from ..refit import records as refit_records

        evidence = refit_records.missed_evidence(store, manifest, contig, evidence, corrected_rows=corrected_rows)
        product = run(
            painting,
            evidence,
            chromosome_map,
            parameters.preparation,
            threads=threads,
            file=file,
            identity=identity,
            _check_existing=False,
        )
        return PreparedReference(contig, identity, product.omitted_reason)


def prepared_reference(store, contig, parameters, policy, causes) -> PreparedReference:
    """Check the publication needed by a scatter gather."""
    painting, evidence, working_map = causes
    identity = derivation(parameters.preparation, dict(painting=painting, evidence=evidence, genetic_map=working_map),
                          reverse=parameters.reverse_conventions, numerical_policy=policy)
    saved = read_items(store.contig(contig), KEY, identity, ("schema", "contig", "omitted_reason"))
    if saved is None:
        raise InputError(f"{contig}: publish pedigree --stage prepare before the gather")
    require_schema(saved.payload, PreparedAdapter.read_schemas)
    if saved.payload["contig"] != contig:
        raise InputError("prepared contig differs from its configured axis")
    return PreparedReference(contig, identity, saved.payload["omitted_reason"])


def _required_prepared(store: CheckpointStore, reference: PreparedReference) -> PreparedChromosome:
    value = load_product(store.contig(reference.contig), KEY, reference.identity, PreparedAdapter())
    if value is None:
        raise InputError(f"missing prepared pedigree contig {reference.contig}")
    return value
