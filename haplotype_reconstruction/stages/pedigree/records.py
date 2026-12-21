"""Bind the decision to prepared panels, observations and calibration assets."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

from ...contracts.payload import from_payload
from ...contracts.pedigree import ChromosomeSummaryView, ParentEligibility, Pedigree
from ...contracts.roles import require_schema
from ...core.concurrency import threaded_each
from ...core.digest import json_digest, jsonable
from ...core.errors import InputError, InvariantError
from ...core.ties import TieCounts
from ...science.pedigree.material_parameters import MaterialParameters
from ...science.pedigree.parameters import PedigreeParameters, PreparationParameters
from ...science.pedigree.regimes import MaterialAxis, axis
from ...science.shared.parameters import RELEASE_ERROR
from ...store import identity as source_identity
from ...store.identity import CodeIdentity, code_dependency_identity, pin_generation
from ...store.protocol import NumericalPolicy, read_items
from ...store.store import CheckpointStore
from ..evidence import records as evidence_records
from ..inputs.protocol import analysis_contigs, cached_bound_payload_identity
from ..painting import repaint_records as painting_records
from ..record_support import (
    DerivationCache,
    manifest_policy_and_ties,
    require_header,
    scoped_map,
    stage_derivation,
    stamp_scope,
)
from ..relatedness.working_map import map_identity
from . import model_data, prepare
from .codec import PedigreeAdapter

PRODUCT = "pedigree"
PREPARED = prepare.KEY
ANALYSIS_KEYS = (PRODUCT, PREPARED)


_FITTED_ASSETS_FIXED: dict[tuple[Path, int], str] = {}


def _asset_digest(assets: Mapping[str, bytes]) -> str:
    return json_digest({name: hashlib.sha256(assets[name]).hexdigest() for name in model_data.REQUIRED_ASSETS})


def fitted_assets(folder: Path | None = None) -> str:
    """The code closure hashes Python source. Include the fitted arrays and risk curves separately."""
    if folder is not None:
        return _asset_digest(model_data.read_asset_bytes(folder))
    use_fixed_cache = source_identity._SOURCES_FIXED and model_data.DIRECTORY == model_data._DEFAULT_DIRECTORY
    if use_fixed_cache:
        key = (source_identity.PACKAGE_ROOT, pin_generation())
        cached = _FITTED_ASSETS_FIXED.get(key)
        if cached is not None:
            return cached
    pinned = source_identity.pinned_assets("pedigree")
    if pinned is not None:
        missing = [name for name in model_data.REQUIRED_ASSETS if name not in pinned]
        if missing:
            raise InputError(f"missing pinned fitted pedigree model data: {', '.join(missing)}")
        digest = _asset_digest(pinned)
    else:
        digest = _asset_digest(model_data.read_asset_bytes())
    if use_fixed_cache:
        _FITTED_ASSETS_FIXED[(source_identity.PACKAGE_ROOT, pin_generation())] = digest
    return digest


def contig_causes(store: CheckpointStore, manifest: Mapping[str, Any]) -> dict[str, tuple[str, str, str]]:
    """Bind projection, evidence and map headers in O(C) even under editable sources (_SOURCES_FIXED=False)."""
    from ...science.painting.parameters import PaintingParameters
    from ..painting import calibration_records, contamination_records
    from ..painting import records as painting_state_records
    from ..refit import records as refit_records

    contigs = analysis_contigs(manifest).included
    if not contigs:
        return {}
    # Contamination and run calibration bind every analysed contig. Bind both reductions once, outside
    # the contig map, and compute shared refit miss_fit + priors derivations in O(C) instead of
    # re-deriving calibration / painting / refit quadratically inside each contig (A27-04, ACT-46).
    contamination = contamination_records.expected(store, manifest, product="contamination").identity
    for contig in contigs:
        if not store.contig(contig).has(painting_records.REFIT_REFERENCE):
            raise InputError(f"the pedigree requires a reference projection for {contig}")
    calibrated = calibration_records.result_reader(store, manifest)
    if calibrated is None:
        raise InvariantError("painting requires run calibration; run haplotypes calibrate after all assemblies")
    refit_params, refit_ties, refit_policy = refit_records._settings(manifest)
    painting_params = from_payload(PaintingParameters, manifest["parameters"]["painting"])
    policy, painting_ties = manifest_policy_and_ties(manifest)
    sample_ids = tuple(manifest["sample_ids"])
    calibration_id = calibrated.identity

    def _per_contig_upstream(contig: str) -> tuple[str, str, str, tuple[str, str, str], str]:
        file = store.contig(contig)
        bound = painting_state_records.bound_upstream(store, manifest, contig)
        if bound is None:
            raise InvariantError("painting requires published assembly and evidence")
        assembly_key, assembly_identity, evidence_key, evidence_identity, working_map = bound
        if (
            read_items(file, assembly_key, assembly_identity, ("schema",)) is None
            or read_items(file, evidence_key, evidence_identity, ("schema",)) is None
        ):
            raise InvariantError("painting upstream publication is incomplete")
        payload_id = cached_bound_payload_identity(file)
        painting_id = painting_state_records.derivation(
            painting_params,
            contig=contig,
            sample_ids=sample_ids,
            assembly_identity=assembly_identity,
            evidence_identity=evidence_identity,
            payload_identity=payload_id,
            map_identity=working_map,
            calibration_identity=calibration_id,
            ties=painting_ties,
            numerical_policy=policy,
        )
        if (
            not file.has(painting_state_records.PAINTING)
            or read_items(file, painting_state_records.PAINTING, painting_id, ("schema",)) is None
        ):
            raise InvariantError("refit requires published painting and evidence")
        painting_state_records.require_evidence_binding(file, painting_id, evidence_identity)
        return painting_id, evidence_identity, working_map, (painting_id, evidence_identity, payload_id), contig

    with stamp_scope():
        per_contig = scoped_map(_per_contig_upstream, contigs)
    miss_profiles = {
        c: refit_records.derivation(
            refit_params,
            contig=c,
            sample_ids=sample_ids,
            painting_identity=up[0],
            evidence_identity=up[1],
            payload_identity=up[2],
            ties=refit_ties,
            numerical_policy=refit_policy,
            product="miss_profile",
        )
        for _ref_id, _obs_id, _wmap, up, c in per_contig
    }
    miss_id = refit_records.miss_derivation(
        refit_params, miss_profiles, ties=refit_ties, numerical_policy=refit_policy
    )
    histograms = {
        c: refit_records.derivation(
            refit_params,
            contig=c,
            sample_ids=sample_ids,
            painting_identity=up[0],
            evidence_identity=up[1],
            payload_identity=up[2],
            ties=refit_ties,
            numerical_policy=refit_policy,
            miss_identity=miss_id,
            product="histogram",
        )
        for _ref_id, _obs_id, _wmap, up, c in per_contig
    }
    priors_id = refit_records.priors_derivation(
        refit_params, histograms, ties=refit_ties, numerical_policy=refit_policy
    )
    out: dict[str, tuple[str, str, str]] = {}
    for ref_id, obs_id, wmap, up, c in per_contig:
        refit_id = refit_records.derivation(
            refit_params,
            contig=c,
            sample_ids=sample_ids,
            painting_identity=up[0],
            evidence_identity=up[1],
            payload_identity=up[2],
            ties=refit_ties,
            numerical_policy=refit_policy,
            priors_identity=priors_id,
            miss_identity=miss_id,
            contamination_identity=contamination,
            product="refit",
        )
        painted = painting_records.derivation(
            ref_id,
            refit_id,
            contamination,
            markers_per_bin=manifest["parameters"]["pedigree"]["preparation"]["markers_per_bin"],
            numerical_policy=policy,
        )
        out[c] = (painted, obs_id, wmap)
    return out


def contig_cause(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    contig: str,
    *,
    contamination: str,
) -> tuple[str, str, str]:
    from ..painting import records as painting_state_records
    from ..refit import records as refit_records

    if not store.contig(contig).has(painting_records.REFIT_REFERENCE):
        raise InputError(f"the pedigree requires a reference projection for {contig}")
    reference = painting_state_records.expected(store, manifest, product="reference", contig=contig)
    refit = refit_records.expected(store, manifest, product="refit", contig=contig)
    observed = evidence_records.result_reader(store, manifest, product="evidence", contig=contig)
    if reference is None or refit is None or observed is None:
        raise InputError(f"the pedigree requires painting, refit and evidence for {contig}")
    painted = painting_records.derivation(
        reference.identity,
        refit.identity,
        contamination,
        markers_per_bin=manifest["parameters"]["pedigree"]["preparation"]["markers_per_bin"],
        numerical_policy=NumericalPolicy(**manifest["numerical_policy"]),
    )
    return painted, observed.identity, map_identity(store, manifest, contig)


@dataclass(frozen=True)
class PedigreeDependencies:
    """Named derivations on the configured contig axis."""

    eligibility: str
    prepared: tuple[tuple[str, str], ...]
    evidence: tuple[tuple[str, str], ...]
    fitted_assets: str


_DECISION_CODE_MODULES: tuple[str, ...] = (
    "stages.pedigree.decision",
    "stages.pedigree.codec",
    "stages.pedigree.records",
    "science.pedigree.budget_release",
    "science.pedigree.budget",
)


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
    """The writer and independent readers derive the same schema-17 product without refitting."""
    upstream = {
        "eligibility": inputs.eligibility,
        "fitted_assets": inputs.fitted_assets,
    }
    for prefix, entries in ((PREPARED, inputs.prepared), ("evidence", inputs.evidence)):
        if tuple(name for name, _ in entries) != contigs:
            raise InputError(f"pedigree {prefix} identities do not follow their contig axis")
        upstream.update({prefix + "/" + name: identity for name, identity in entries})
    if not all(upstream.values()):
        raise InputError("pedigree derivation identities must be nonempty")
    closure = code or code_dependency_identity(_DECISION_CODE_MODULES)
    return stage_derivation(
        _DECISION_CODE_MODULES,
        dict(
            pedigree=dict(
                preparation=parameters.preparation,
                material=parameters.material,
                reverse_conventions=parameters.reverse_conventions,
            ),
            sample_ids=sample_ids,
            configured_contigs=contigs,
            informative_contigs=informative_contigs,
            product_schema=PedigreeAdapter.schema,
            release_error=RELEASE_ERROR,
        ),
        upstream,
        policy=numerical_policy,
        reverse=parameters.reverse_conventions,
        code=closure,
    ).identity


@dataclass(frozen=True)
class BoundInputs:
    """Small checked descriptors; no prepared components or large label arrays."""

    parameters: PedigreeParameters
    policy: NumericalPolicy
    sample_ids: tuple[str, ...]
    contigs: tuple[str, ...]
    eligibility: ParentEligibility
    summary: tuple[ChromosomeSummaryView, ...]
    dependencies: PedigreeDependencies
    axis: MaterialAxis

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


_PEDIGREE_PARAM_FIELDS = frozenset(f.name for f in fields(PedigreeParameters))
_MATERIAL_PARAM_FIELDS = frozenset(f.name for f in fields(MaterialParameters))
_PREP_PARAM_FIELDS = frozenset(f.name for f in fields(PreparationParameters))


def run_parameters(manifest: Mapping[str, Any]) -> PedigreeParameters:
    """The bound run's pedigree parameters: the manifest's, with the run's tie convention (``reverse_conventions``
    from the manifest's ties; the parameters payload keeps the configured value). Every producer and cold reader of a
    pedigree identity reads its parameters here, so that they agree under reversed ties."""
    raw = manifest["parameters"]["pedigree"]
    if isinstance(raw, Mapping):
        filtered = {k: v for k, v in raw.items() if k in _PEDIGREE_PARAM_FIELDS}
        if isinstance(filtered.get("material"), Mapping):
            filtered["material"] = {
                k: v for k, v in filtered["material"].items() if k in _MATERIAL_PARAM_FIELDS
            }
        if isinstance(filtered.get("preparation"), Mapping):
            filtered["preparation"] = {
                k: v for k, v in filtered["preparation"].items() if k in _PREP_PARAM_FIELDS
            }
        raw = filtered
    return replace(
        from_payload(PedigreeParameters, raw),
        reverse_conventions=bool(manifest["ties"]["reverse"]),
    )


def bound_inputs(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    causes: dict[str, tuple[str, str, str]] | None = None,
) -> BoundInputs:
    """Check all independent inputs to the prepared-panel decision, without loading full components."""
    parameters = run_parameters(manifest)
    policy = NumericalPolicy(**manifest["numerical_policy"])
    sample_ids = tuple(manifest["sample_ids"])
    contigs = analysis_contigs(manifest).included
    eligibility = ParentEligibility.unrestricted(sample_ids)
    contig_inputs = contig_causes(store, manifest) if causes is None else causes

    def bind(c: str) -> tuple[str, Mapping[str, Any]]:
        file = store.contig(c)
        painting, evidence, working_map = contig_inputs[c]
        require_header(file, evidence_records.EVIDENCE, evidence, schemas=evidence_records.SCHEMA, context="pedigree")
        require_header(
            file, painting_records.REFIT_REFERENCE, painting, schemas=painting_records.SCHEMA, context="pedigree"
        )
        prepared_identity = prepare.derivation(
            parameters.preparation,
            dict(painting=painting, evidence=evidence, genetic_map=working_map),
            reverse=parameters.reverse_conventions,
            numerical_policy=policy,
        )
        header = require_header(
            file,
            PREPARED,
            prepared_identity,
            prepare.LAYOUT_ITEMS[1:],
            schemas=prepare.PreparedAdapter.read_schemas,
            context="pedigree",
        )
        if header["contig"] != c:
            raise InputError("prepared header contig differs from its configured axis")
        return prepared_identity, header

    # each contig's upstream chain (evidence, painting and through it assembly, selection and discovery
    # readers: header reads and decodes) is independent of the others; contig after contig, this binding took most of
    # an export check and of the run's completion step (chr3's export manifest check: 55 s on one CPU).
    bound = threaded_each(bind, contigs)
    prepared_ids = [(c, prepared) for c, (prepared, _) in zip(contigs, bound, strict=True)]
    evidence_ids = [(c, contig_inputs[c][1]) for c in contigs]
    prepared_headers = [header for _, header in bound]
    layouts, summary = [], []
    for header in prepared_headers:
        layout, row = prepare.layout_summary(header)
        summary.append(row)
        if header["omitted_reason"] is None:
            layouts.append(layout)
    dependencies = PedigreeDependencies(
        eligibility.identity(), tuple(prepared_ids), tuple(evidence_ids), fitted_assets()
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
    )


@dataclass(frozen=True)
class Reader:
    """Results reader; no scientific producer runs while decoding a complete product."""

    identity: str
    product: str = "pedigree"
    key: str = PRODUCT
    schema: int = PedigreeAdapter.schema

    @property
    def items(self) -> tuple[str, ...] | None:
        if self.product == "pedigree_ties":
            return ("schema",)
        return None

    def decode(self, payload: Mapping[str, Any]) -> Pedigree | TieCounts:
        if self.product == "pedigree_ties":
            require_schema(payload, self.schema)
            return TieCounts(())
        return PedigreeAdapter().decode(payload)


# Pedigree readers this process derived when installed sources are fixed, keyed by store binding
# (root/run realpaths, store.location, run & contig (st_dev, st_ino, st_size, st_mtime_ns), pin generation),
# manifest digest, product, caller causes digest, fitted assets digest and code digest.
# Under editable sources (_SOURCES_FIXED=False), derivations are always computed fresh so edits never serve stale reads.
_DERIVED: DerivationCache[Reader] = DerivationCache(require_fixed=True)


def result_reader(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    causes: Any = None,
) -> Reader | None:
    """Validate the independent causes before requesting the immutable product."""
    if product not in ("pedigree", "pedigree_ties") or contig is not None:
        raise InputError("invalid pedigree reader request")
    if not store.run.has(PRODUCT):
        return None
    if not source_identity._SOURCES_FIXED:
        return Reader(bound_inputs(store, manifest, causes=causes).identity, product)
    from ..relatedness.working_map import infers_rate

    contigs = analysis_contigs(manifest).included
    stamp_contigs = tuple(manifest.get("contigs", contigs)) if infers_rate(manifest) else contigs
    code = code_dependency_identity(_DECISION_CODE_MODULES)
    causes_key = None if causes is None else json_digest(jsonable(causes))
    return _DERIVED.get_or_compute(
        store,
        manifest,
        (product,),
        lambda: Reader(bound_inputs(store, manifest, causes=causes).identity, product),
        contigs=stamp_contigs,
        extra=(causes_key, fitted_assets(), code.digest),
    )


def published_identity(store: CheckpointStore, manifest: Mapping[str, Any], *, causes: Any = None) -> str | None:
    """Return the current product's identity without decoding the released product."""
    reader = result_reader(store, manifest, product="pedigree", causes=causes)
    if reader is None:
        return None
    require_header(store.run, reader.key, reader.identity, schemas=reader.schema, context="pedigree")
    return reader.identity
