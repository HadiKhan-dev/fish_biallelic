"""Bind the decision to prepared panels, observations, calibration assets and the reported map diagnostic."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from ...contracts.contigs import AnalysisContigs
from ...contracts.map_scale import MapScaleEstimate
from ...contracts.payload import from_payload
from ...contracts.pedigree import ChromosomeSummaryView, ParentEligibility, Pedigree
from ...contracts.roles import require_schema
from ...core.concurrency import threaded_each
from ...core.digest import json_digest
from ...core.errors import InputError, InvariantError
from ...core.ties import TieCounts
from ...science.pedigree.parameters import PedigreeParameters
from ...science.pedigree.regimes import MaterialAxis, axis
from ...science.shared.parameters import RELEASE_ERROR
from ...store.container import CheckpointFile
from ...store.identity import CodeIdentity, code_dependency_identity, pin_generation
from ...store.protocol import Derivation, NumericalPolicy, read_items
from ...store.store import CheckpointStore
from ..evidence import records as evidence_records
from ..painting import repaint as painting_records  # the painting the pedigree reads (4.21 P)
from . import map_scale, model_data, prepare
from .codec import PedigreeAdapter

PRODUCT = "pedigree"
PREPARED = prepare.KEY
ANALYSIS_KEYS = (PRODUCT, PREPARED, map_scale.KEY, map_scale.INPUTS, map_scale.PAIRS, map_scale.FRAMES)


def fitted_assets() -> str:
    """The code closure hashes Python source. Include the fitted arrays and risk curves separately."""
    directory = model_data.DIRECTORY
    files = sorted(p for p in directory.iterdir() if p.suffix in (".npz", ".csv"))
    if not files:
        raise InputError("missing fitted pedigree model data")
    return json_digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


@dataclass(frozen=True)
class PedigreeDependencies:
    """Named derivations on the configured contig axis."""

    eligibility: str
    prepared: tuple[tuple[str, str], ...]
    evidence: tuple[tuple[str, str], ...]
    map_scale: str
    fitted_assets: str


def expected(
    parameters: PedigreeParameters,
    sample_ids: tuple[str, ...],
    contigs: tuple[str, ...],
    informative_contigs: tuple[str, ...],
    inputs: PedigreeDependencies,
    *,
    numerical_policy: NumericalPolicy | None = None,
    code: CodeIdentity | None = None,
) -> str:
    """The writer and independent readers derive the same schema-15 product without refitting."""
    upstream = {
        "eligibility": inputs.eligibility,
        map_scale.KEY: inputs.map_scale,
        "fitted_assets": inputs.fitted_assets,
    }
    for prefix, entries in ((PREPARED, inputs.prepared), ("evidence", inputs.evidence)):
        if tuple(name for name, _ in entries) != contigs:
            raise InputError(f"pedigree {prefix} identities do not follow their contig axis")
        upstream.update({prefix + "/" + name: identity for name, identity in entries})
    if not all(upstream.values()):
        raise InputError("pedigree derivation identities must be nonempty")
    closure = code or code_dependency_identity(
        (
            "stages.pedigree.decision",
            "stages.pedigree.codec",
            "stages.pedigree.records",
            "science.pedigree.budget_release",
            "science.pedigree.budget",
        )
    )
    return Derivation(
        closure,
        dict(
            pedigree=parameters,
            sample_ids=sample_ids,
            configured_contigs=contigs,
            informative_contigs=informative_contigs,
            product_schema=PedigreeAdapter.schema,
            release_error=RELEASE_ERROR,
        ),
        numerical_policy or NumericalPolicy.current(),
        upstream,
        parameters.reverse_conventions,
    ).identity


@dataclass(frozen=True)
class BoundInputs:
    """Small checked descriptors; no prepared components or chromosome score arrays."""

    parameters: PedigreeParameters
    policy: NumericalPolicy
    sample_ids: tuple[str, ...]
    contigs: tuple[str, ...]
    eligibility: ParentEligibility
    summary: tuple[ChromosomeSummaryView, ...]
    dependencies: PedigreeDependencies
    axis: MaterialAxis
    map_scale: MapScaleEstimate

    @property
    def identity(self) -> str:
        return expected(
            self.parameters,
            self.sample_ids,
            self.contigs,
            self.informative_contigs,
            self.dependencies,
            numerical_policy=self.policy,
        )

    @property
    def informative_contigs(self) -> tuple[str, ...]:
        return tuple(row.contig for row in self.summary if row.omitted_reason is None)


def _header(
    file: CheckpointFile,
    key: str,
    identity: str,
    names: tuple[str, ...] = (),
    *,
    schemas: int | tuple[int, ...] = 1,
) -> Mapping[str, Any]:
    """Check identity before decoding even a scalar header."""
    found = read_items(file, key, identity, ("schema", *names))
    if found is None:
        raise InvariantError(f"pedigree requires complete upstream {file.label}:{key}")
    require_schema(found.payload, schemas)
    return found.payload


def run_parameters(manifest: Mapping[str, Any]) -> PedigreeParameters:
    """The bound run's pedigree parameters: the manifest's, with the run's tie convention (``reverse_conventions``
    from the manifest's ties; the parameters payload keeps the configured value). Every producer and cold reader of a
    pedigree identity (records, the map-scale record, the run-log reports) reads its parameters here, so that they
    agree under reversed ties."""
    return replace(
        from_payload(PedigreeParameters, manifest["parameters"]["pedigree"]),
        reverse_conventions=bool(manifest["ties"]["reverse"]),
    )


def bound_inputs(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    causes: tuple[dict[str, tuple[str, str, str]], str] | None = None,
) -> BoundInputs:
    """Check all independent inputs to the prepared-panel decision, without loading full components."""
    parameters = run_parameters(manifest)
    policy = NumericalPolicy(**manifest["numerical_policy"])
    sample_ids = tuple(manifest["sample_ids"])
    contigs = AnalysisContigs.from_manifest(manifest).included
    eligibility = ParentEligibility.unrestricted(sample_ids)
    contig_inputs, _ = map_scale.contig_causes(store, manifest) if causes is None else causes

    def bind(c: str) -> tuple[str, Mapping[str, Any]]:
        file = store.contig(c)
        painting, evidence, working_map = contig_inputs[c]
        _header(file, evidence_records.EVIDENCE, evidence, schemas=evidence_records.SCHEMA)
        _header(file, painting_records.REFIT_REFERENCE, painting, schemas=painting_records.SCHEMA)
        prepared_identity = prepare.derivation(
            parameters.preparation,
            dict(painting=painting, evidence=evidence, genetic_map=working_map),
            reverse=parameters.reverse_conventions,
            numerical_policy=policy,
        )
        header = _header(
            file, PREPARED, prepared_identity, prepare.LAYOUT_ITEMS[1:], schemas=prepare.PreparedAdapter.schema
        )
        if header["contig"] != c:
            raise InputError("prepared header contig differs from its configured axis")
        return prepared_identity, header

    # each contig's upstream chain (evidence, painting and through it assembly, selection and discovery
    # readers: header reads and decodes) is independent of the others; contig after contig, this binding took most of
    # an export check and of the run's completion step (chr3's export manifest check: 55 s on one CPU).
    bound = threaded_each(bind, contigs)
    prepared_ids = [(c, prepared) for c, (prepared, _) in zip(contigs, bound, strict=True)]
    evidence_ids = [(c, evidence) for c, (_, evidence, _) in contig_inputs.items()]
    prepared_headers = [header for _, header in bound]
    layouts, summary = [], []
    for header in prepared_headers:
        layout, row = prepare.layout_summary(header)
        summary.append(row)
        if header["omitted_reason"] is None:
            layouts.append(layout)
    scale_identity = map_scale.expected(store, manifest, parameters, policy, contig_inputs=contig_inputs)
    estimate = map_scale.load(store, scale_identity)
    dependencies = PedigreeDependencies(
        eligibility.identity(), tuple(prepared_ids), tuple(evidence_ids), scale_identity, fitted_assets()
    )
    return BoundInputs(
        parameters,
        policy,
        sample_ids,
        contigs,
        eligibility,
        tuple(summary),
        dependencies,
        axis(tuple(layouts), parameters.material),
        estimate,
    )


@dataclass(frozen=True)
class Reader:
    """Results reader; no scientific producer runs while decoding a complete product."""

    identity: str
    product: str = "pedigree"
    key: str = PRODUCT
    schema: int = PedigreeAdapter.schema

    def decode(self, payload: Mapping[str, Any]) -> Pedigree | TieCounts:
        result = PedigreeAdapter().decode(payload)
        if self.product != "pedigree_ties":
            return result
        return TieCounts(()) if result.retained is None else result.retained.decision.tie_events


# Pedigree readers this process derived, by run container (path, inode), manifest digest, product and record-reuse
# pin generation (store.identity.pin_generation: the code identities the derivation binds). A derivation
# checks every contig's evidence, painting, preparation and map diagnostics (bound_inputs), and every phase,
# recombination and export read of each contig needs it: re-deriving it per read made a report over eight contigs
# read for minutes. Those records are immutable once the pedigree is published, so one derivation per run serves the
# process; the product's own identity is still checked at every read.
_DERIVED: dict[tuple[str, int, str, str, int, str], Reader] = {}


def result_reader(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    causes=None,
) -> Reader | None:
    """Validate the independent causes before requesting the immutable product."""
    if product not in ("pedigree", "pedigree_ties") or contig is not None:
        raise InputError("invalid pedigree reader request")
    if not store.run.has(PRODUCT):
        return None
    derived = (
        store.run.path,
        os.stat(store.run.path).st_ino,
        json_digest(manifest),
        product,
        pin_generation(),
        fitted_assets(),
    )
    reader = _DERIVED.get(derived)
    if reader is None:
        bound = bound_inputs(store, manifest, causes=causes)
        reader = _DERIVED[derived] = Reader(bound.identity, product)
    return reader


def published_identity(store: CheckpointStore, manifest: Mapping[str, Any], *, causes=None) -> str | None:
    """Return the current product's identity without decoding scores or the released product."""
    reader = result_reader(store, manifest, product="pedigree", causes=causes)
    if reader is None:
        return None
    _header(store.run, reader.key, reader.identity, schemas=reader.schema)
    return reader.identity
