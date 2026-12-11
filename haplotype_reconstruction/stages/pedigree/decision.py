"""Compose pedigree decision, exclusion and relative-evidence tasks, then publish once.

Owns PD27's engine/storage boundary. Science run.py owns the ordered transitions;
this adapter never renders tables or repairs a partial cached product.
Method: docs/methods/pedigree.md#products-and-published-tables.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping
from copy import copy
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ...contracts.evidence import ContigEvidence
from ...contracts.pedigree import (
    ChromosomeScores,
    ChromosomeSummaryView,
    Decision,
    ExclusionEvidence,
    ExclusionRequest,
    GenomeScores,
    GuardRelatedness,
    Pedigree,
    PedigreeReportInputs,
    PreparedChromosome,
    RelationshipChance,
    RelationshipEvidence,
    RelationshipRequest,
    ReleasedDecision,
    SearchDiagnosticView,
    TransmissionEvidence,
    TransmissionRequest,
)
from ...core.concurrency import threaded_each
from ...core.errors import InputError, InvariantError
from ...engine.cpu import TASK_THREADS
from ...engine.records import record_diagnostic
from ...engine.workers import ResidentRef, release_resident, release_shared_value, resident_value, retain
from ...science.pedigree import guard, material_veto, not_assessable, panel, regimes, resampling, stacking
from ...science.pedigree import run as science
from ...science.pedigree import witness_discovery
from ...science.pedigree.decision import FullSelection
from ...science.pedigree.exclusion_parameters import ExclusionParameters
from ...science.pedigree.parameters import PedigreeParameters
from ...science.pedigree.resampling import FitResult
from ...store.container import CheckpointFile
from ...store.namespace import StoreLocation
from ...store.protocol import NumericalPolicy, claim
from ...store.store import CheckpointStore
from ..evidence import records as evidence_records
from ..framework import (
    Expansion,
    RecordKey,
    ResourceRequest,
    ResultRef,
    Task,
    TaskKey,
    load_product,
    publish_product,
)
from ..relatedness import families_records
from . import exclusion, execution, family_transmission, prepare, relationship, relatives, scores
from .codec import PedigreeAdapter
from .records import (
    FLOORED_SCORES,
    PREPARED,
    PRODUCT,
    REQUEST,
    BoundInputs,
    PedigreeDependencies,
    RequestAdapter,
    bound_inputs,
    expected,
    request_dependencies,
    published_identity,
)

__all__ = [
    "DecisionStageInputs",
    "StoredPrepared",
    "StoredEvidence",
    "task_stored",
    "run",
    "run_stored",
    "resume",
    "product_receipt",
    "precheck",
]
precheck = science.precheck
_AFFINITY = "pedigree/decision"
# Sample ranges per contig for the observed totals (execution grain only: exact integer totals of disjoint samples).
OBSERVED_COUNT_RANGES = 8


def product_receipt(identity: str) -> dict[RecordKey, str]:
    """The stored route's reply: the published product's record key and identity.

    The product itself (with its retained decision, 5.8 GB pickled at N = 2,503)
    stays in the store; consumers read the published record, never a reply copy.
    """
    return {RecordKey("run", PRODUCT): identity}


@dataclass(frozen=True)
class StoredPrepared:
    """Small descriptor loaded only by its contig report task."""

    file: CheckpointFile
    identity: str
    summary: ChromosomeSummaryView

    @property
    def contig(self) -> str:
        return self.summary.contig


@dataclass(frozen=True)
class StoredEvidence:
    """Checked evidence descriptor; no genotype buffer crosses the decision task. ``correction``: (root, manifest)
    for the run's contamination decision (4.22 QC A), applied where the evidence is read; None reads it as stored."""

    file: CheckpointFile
    identity: str
    correction: tuple[str | StoreLocation, Mapping[str, Any]] | None = None


@dataclass(frozen=True)
class DecisionStageInputs:
    """Already prepared/scored pedigree preparation–pedigree scoring inputs in their declared axes.

    Evidence is consumed only by the independent pedigree screening exclusion tasks. Observed
    counts are streamed from those masks by the caller, one configured contig at
    a time. No raw genotype or painting computation occurs in this stage.
    """

    genome: GenomeScores
    contigs: tuple[str, ...]
    prepared: tuple[PreparedChromosome | StoredPrepared, ...]
    relatedness: GuardRelatedness
    observed_counts: np.ndarray
    evidence: Mapping[str, ContigEvidence | StoredEvidence]
    identities: PedigreeDependencies
    omitted: dict[str, str]
    material: Any = None  # MaterialChoice of regimes.material_choice (reported in the product)
    map_scale: Any = None  # MapScaleEstimate (reported in the product)


def _dependencies(
    inputs: DecisionStageInputs,
    request: ExclusionRequest,
    parameters: PedigreeParameters,
    policy: NumericalPolicy | None,
) -> PedigreeDependencies:
    if request.contigs != inputs.contigs:
        raise InputError("exclusion request differs from configured contigs")
    return request_dependencies(inputs.identities, request, parameters, policy)


def _identity(
    inputs: DecisionStageInputs,
    request: ExclusionRequest,
    parameters: PedigreeParameters,
    policy: NumericalPolicy | None,
) -> str:
    return expected(
        parameters,
        inputs.genome.sample_ids,
        inputs.contigs,
        inputs.genome.informative_contigs,
        _dependencies(inputs, request, parameters, policy),
        numerical_policy=policy,
    )


def _request_identity(
    inputs: DecisionStageInputs,
    parameters: PedigreeParameters,
    policy: NumericalPolicy | None,
) -> str:
    return expected(
        parameters,
        inputs.genome.sample_ids,
        inputs.contigs,
        inputs.genome.informative_contigs,
        replace(inputs.identities, exclusion=(), relationship=()),
        numerical_policy=policy,
    )


def resume(
    file: CheckpointFile,
    inputs: DecisionStageInputs,
    parameters: PedigreeParameters,
    *,
    numerical_policy: NumericalPolicy | None = None,
) -> Pedigree | None:
    """Validate a whole cached product without refitting or recomputing report values.

    The cached ordered dyad request supplies the derived exclusion dependency;
    every cause of that request (code, parameters, scores, families and axes) is
    independently bound in the expected derivation. A changed cause refuses reuse.
    """
    found = _resumed(file, inputs, parameters, numerical_policy)
    return None if found is None else found[1]


def _resumed(
    file: CheckpointFile,
    inputs: DecisionStageInputs,
    parameters: PedigreeParameters,
    numerical_policy: NumericalPolicy | None,
) -> tuple[str, Pedigree] | None:
    if not file.has(PRODUCT):
        return None
    classification = _classification(inputs, parameters)
    if classification.name == "not_assessable":
        dependencies = replace(inputs.identities, panel="", relatedness_families="", floored_scores=(),
                               regime=classification.name)
        identity = expected(parameters, inputs.genome.sample_ids, inputs.contigs,
            tuple(p.contig for p in inputs.prepared if _summary(p).omitted_reason is None), dependencies,
            numerical_policy=numerical_policy)
        cached = load_product(file, PRODUCT, identity, PedigreeAdapter())
        return None if cached is None else (identity, cached)
    inputs = replace(inputs, identities=replace(inputs.identities, regime=classification.name))
    request_id = _request_identity(inputs, parameters, numerical_policy)
    request = load_product(file, REQUEST, request_id, RequestAdapter())
    if request is None:
        raise InvariantError("pedigree publication lacks its independently bound exclusion request")
    identity = _identity(inputs, request, parameters, numerical_policy)
    cached = load_product(file, PRODUCT, identity, PedigreeAdapter())
    return None if cached is None else (identity, cached)


def _classification(inputs: DecisionStageInputs, parameters: PedigreeParameters) -> regimes.Regime:
    """The branch from the genome's material U (the stacking read it from the same prepared layouts as the
    barrier and the bound-input reader, regimes.axis)."""
    genome = inputs.genome
    return regimes.classify(genome.regime_basis_morgans, len(genome.contigs), parameters)


def finish_not_assessable(
    sample_ids: tuple[str, ...], contigs: tuple[str, ...], summary: tuple[ChromosomeSummaryView, ...],
    classification: regimes.Regime, parameters: PedigreeParameters, identities: PedigreeDependencies,
    *, file: CheckpointFile | None = None, numerical_policy: NumericalPolicy | None = None, receipt: bool = False,
    material: Any = None, map_scale: Any = None,
) -> Pedigree | dict[RecordKey, str]:
    identity = expected(parameters, sample_ids, contigs,
                        tuple(s.contig for s in summary if s.omitted_reason is None), identities,
                        numerical_policy=numerical_policy)
    adapter = PedigreeAdapter()
    if material is not None:
        # The not-assessable product releases nothing: identical to the working map alone when that is not
        # assessable either; otherwise the working map's releases are not computed (no scoring runs).
        material = material_veto.report(material, material_veto.Comparison(0, 0, 0, 0)
                                        if material.working_regime == "not_assessable" else material_veto.NOT_COMPUTED)
    cached = load_product(file, PRODUCT, identity, adapter) if file is not None else None
    product = cached if cached is not None else adapter.decode(adapter.encode(replace(
        not_assessable.product(sample_ids, contigs, summary, classification.reach, parameters),
        material=material, map_scale=map_scale)))
    if file is not None and cached is None:
        publish_product(file, PRODUCT, identity, product, adapter)
    return _reply(identity, product, receipt)


def run(
    inputs: DecisionStageInputs,
    parameters: PedigreeParameters,
    *,
    workers: int = 1,
    file: CheckpointFile | None = None,
    contig_files: Mapping[str, CheckpointFile] | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
    veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
) -> Pedigree | dict[RecordKey, str] | Expansion | material_veto.VetoSet:
    """Resume or fit once, then expose independent per-contig exclusion work.

    With ``receipt`` (the stored route) the final reply is the published record's
    key and identity rather than the product; it requires the run ``file``. ``veto_only``: the chain of the both-maps
    veto regime, which stops at its released calls (material_veto.VetoSet) and publishes nothing; ``veto``: those
    calls, which the applied regime's release must also contain.
    """
    if veto_only and (file is not None or receipt):
        raise InvariantError("the veto regime's chain publishes nothing")
    precheck(len(inputs.genome.sample_ids), basis="configured")
    if tuple(p.contig for p in inputs.prepared) != inputs.contigs:
        raise InputError("prepared inputs do not follow configured contig order")
    if receipt and file is None:
        raise InvariantError("a pedigree receipt names a published record; the run file is required")
    if file is not None:
        found = _resumed(file, inputs, parameters, numerical_policy)
        if found is not None:
            return _reply(found[0], found[1], receipt)
    classification = _classification(inputs, parameters)
    if veto_only and classification.name == "not_assessable":
        raise InvariantError("a veto regime is assessable by construction")
    if classification is not None and classification.name == "not_assessable":
        return finish_not_assessable(inputs.genome.sample_ids, inputs.contigs,
            tuple(_summary(p) for p in inputs.prepared), classification, parameters,
            replace(inputs.identities, panel="", relatedness_families="", floored_scores=(),
                    regime=classification.name),
            file=file, numerical_policy=numerical_policy, receipt=receipt, material=inputs.material,
            map_scale=inputs.map_scale)
    if classification.name != inputs.genome.regime:
        raise InputError("unit scores' regime differs from their material")
    inputs = replace(inputs, identities=replace(inputs.identities, regime=classification.name))
    # The fit inputs (the direction model's neutral fit included) come first; the decision's full-data fit and the
    # resampled fits each read only those inputs, so they run side by side below.
    start = science.start_inputs(inputs.genome, parameters)
    if isinstance(start, Pedigree):
        raise InputError("score block axis differs from its prepared layout")
    options: dict[str, Any] = dict(
        file=file, contig_files=contig_files, numerical_policy=numerical_policy, receipt=receipt,
        veto_only=veto_only, veto=veto,
    )
    planned = resampling.plan(start.inputs, parameters, workers)
    if planned.worker_count == 1:
        state = science.full_fit_state(start, science.full_selection(start.inputs, parameters))
        results = (resampling.evaluate_task(state.inputs, task) for task in planned.tasks)
        decided = science.complete_decision(state, resampling.combine(state.inputs, planned, results), parameters)
        return _requested(inputs, parameters, decided, workers=workers, **options)
    shared, subtasks = execution.fit_subtasks(start.inputs, planned, "pedigree", copy_threads=workers)
    full = execution.full_fit_subtask(shared, parameters, "pedigree")
    retained = retain((inputs, parameters, start, planned, shared), "fit")
    gather = Task(
        TaskKey("pedigree", "resampled"),
        _resampled_retained,
        args=(retained, ResultRef(full.key), tuple(ResultRef(t.key) for t in subtasks)),
        kwargs=options,
        depends_on=(full.key, *(t.key for t in subtasks)),
        affinity=_AFFINITY,
        resources=ResourceRequest(max_cores=workers),
        thread_argument="workers",
    )
    return Expansion((full, *subtasks), gather)


def _resampled_retained(
    reference: ResidentRef,
    chosen: FullSelection,
    fitted: tuple[tuple[FitResult, ...], ...],
    *,
    workers: int = 1,
    file: CheckpointFile | None = None,
    contig_files: Mapping[str, CheckpointFile] | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
    veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
) -> Expansion:
    """Join the full-data fit to its inputs, reduce the resampling subtasks' results in the plan's order on the
    affinity worker, then request exclusion."""
    # The ordered gather depends on the submitted fit results. It took 0.14 s on famhs and 0.25 s on TroMau.
    inputs, parameters, start, planned, shared = resident_value(reference)
    try:
        release_shared_value(shared)
        state = science.full_fit_state(start, chosen)
        decided = science.complete_decision(
            state,
            resampling.combine(state.inputs, planned, (result for batch in fitted for result in batch)),
            parameters,
        )
    finally:
        release_resident(reference)
    return _requested(
        inputs,
        parameters,
        decided,
        workers=workers,
        file=file,
        contig_files=contig_files,
        numerical_policy=numerical_policy,
        receipt=receipt,
        veto_only=veto_only,
        veto=veto,
    )


def _requested(
    inputs: DecisionStageInputs,
    parameters: PedigreeParameters,
    decided: Decision,
    *,
    workers: int = 1,
    file: CheckpointFile | None = None,
    contig_files: Mapping[str, CheckpointFile] | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
    veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
) -> Expansion:
    """Freeze the exclusion request, then expose independent per-contig exclusion work."""
    request = science.exclusion_request(decided, inputs.contigs, inputs.relatedness, parameters,
                                        tuple(_summary(p).configured_morgans for p in inputs.prepared))
    identities = _dependencies(inputs, request, parameters, numerical_policy)
    if file is not None:
        publish_product(
            file, REQUEST, _request_identity(inputs, parameters, numerical_policy), request, RequestAdapter()
        )
    # Count and relationship evidence already fan out over contigs. Their request needs the completed
    # decision, and the ordered release waits for the resulting parts. In the matched 76-core replay,
    # the two release gathers together took 0.05 s on famhs and 0.06 s on TroMau.
    parts = tuple(
        _exclusion_task(
            c,
            inputs.evidence[c],
            request.dyads,
            parameters.exclusion,
            log_weight,
            len(inputs.genome.sample_ids),
            cores=workers,
            file=None if contig_files is None else contig_files[c],
            identity=None if contig_files is None else dict(identities.exclusion)[c],
            sample_rates=inputs.identities.sample_rates, allele_misread=inputs.identities.allele_misread,
            sample_rate_profile=inputs.identities.sample_rate_profile, rate_at_top=inputs.identities.exclusion_rate_at_top,
            sharing=inputs.identities.exclusion_sharing,
        )
        for c, log_weight in science.exclusion_contigs(request)
    )
    relationship_parts = (
        tuple(
            _relationship_task(
                p,
                parameters,
                request.relationship,
                index,
                cores=workers,
                file=None if contig_files is None else contig_files[p.contig],
                identity=None if contig_files is None else dict(identities.relationship)[p.contig],
            )
            for index, p in enumerate(inputs.prepared)
        )
        if len(request.relationship.dyads)
        else ()
    )
    parts = parts + relationship_parts
    retained = retain((inputs, parameters, decided, request), "decision")
    gather = Task(
        TaskKey("pedigree", "release"),
        _release_retained,
        args=(retained, tuple(ResultRef(t.key) for t in parts)),
        kwargs=dict(file=file, numerical_policy=numerical_policy, receipt=receipt, veto_only=veto_only, veto=veto),
        depends_on=tuple(t.key for t in parts),
        affinity=_AFFINITY,
        resources=ResourceRequest(max_cores=workers),
        thread_argument="workers",
    )
    return Expansion(parts, gather)


def _release_retained(
    reference: ResidentRef,
    evidence: tuple[ExclusionEvidence | RelationshipEvidence, ...],
    *,
    workers: int = 1,
    file: CheckpointFile | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
    veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
) -> Expansion | material_veto.VetoSet:
    """Borrow the original large input/decision bundle on its affinity worker."""
    inputs, parameters, decided, request = resident_value(reference)
    try:
        return _release(
            inputs,
            parameters,
            decided,
            request,
            evidence,
            workers=workers,
            file=file,
            numerical_policy=numerical_policy,
            receipt=receipt,
            veto_only=veto_only,
            veto=veto,
        )
    finally:
        release_resident(reference)


def _release(
    inputs: DecisionStageInputs,
    parameters: PedigreeParameters,
    decided: Decision,
    request: ExclusionRequest,
    evidence: tuple[ExclusionEvidence | RelationshipEvidence, ...],
    *,
    workers: int = 1,
    file: CheckpointFile | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
    veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
) -> Expansion | material_veto.VetoSet:
    """After the guard's fixed point, discover painting-verified full-sib witnesses for any retained edge
    with fewer than ``minimum_witnesses`` relatedness witnesses, then freeze and score the PD29 family
    transmission request per contig and release. Skips witness discovery with zero overhead when every
    retained edge already has enough relatedness witnesses. On the both-maps route each regime's chain runs
    this step, so witness discovery and family transmission act in both the veto and applied regimes."""
    count_parts = len(science.exclusion_contigs(request))
    relationship_evidence = tuple(x for x in evidence[count_parts:] if isinstance(x, RelationshipEvidence))
    effective_parameters = regimes.effective(parameters, decided.scores.regime)
    preliminary_guard = guard.fixed_point(
        request.before_edges, inputs.relatedness, request.relationship, relationship_evidence, effective_parameters
    )
    pair_plan = witness_discovery.plan_pair_screen(
        decided.scores.sample_ids,
        request.contigs,
        request.before_edges,
        preliminary_guard,
        inputs.relatedness,
        request.relationship,
        relationship_evidence,
        effective_parameters,
    )
    kwargs = dict(
        workers=workers,
        file=file,
        numerical_policy=numerical_policy,
        receipt=receipt,
        veto_only=veto_only,
        veto=veto,
    )
    if pair_plan is None:
        return _dispatch_transmission(inputs, parameters, decided, request, evidence, None, **kwargs)
    if not len(pair_plan.missing_request.dyads):
        return _witness_pairs_gathered(inputs, parameters, decided, request, evidence, pair_plan, (), **kwargs)
    chances_by_contig = {record.contig: record.components for record in relationship_evidence}
    parts = tuple(
        _witness_relationship_task(
            p,
            parameters,
            pair_plan.missing_request,
            index,
            unit="witness_pairs",
            cores=workers,
            chances=chances_by_contig.get(p.contig),
        )
        for index, p in enumerate(inputs.prepared)
    )
    retained = retain((inputs, parameters, decided, request, evidence, pair_plan), "witness_pairs")
    gather = Task(
        TaskKey("pedigree", "witness_pairs_gather"),
        _witness_pairs_retained,
        args=(retained, tuple(ResultRef(t.key) for t in parts)),
        kwargs=dict(file=file, numerical_policy=numerical_policy, receipt=receipt, veto_only=veto_only, veto=veto),
        depends_on=tuple(t.key for t in parts),
        affinity=_AFFINITY,
        resources=ResourceRequest(max_cores=workers),
        thread_argument="workers",
    )
    return Expansion(parts, gather)


def _witness_pairs_retained(
    reference: ResidentRef,
    extra_pair_evidence: tuple[RelationshipEvidence, ...],
    *,
    workers: int = 1,
    file: CheckpointFile | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
    veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
) -> Expansion | material_veto.VetoSet:
    """Borrow the retained decision bundle after per-contig witness pair scoring."""
    inputs, parameters, decided, request, evidence, pair_plan = resident_value(reference)
    try:
        return _witness_pairs_gathered(
            inputs,
            parameters,
            decided,
            request,
            evidence,
            pair_plan,
            tuple(extra_pair_evidence),
            workers=workers,
            file=file,
            numerical_policy=numerical_policy,
            receipt=receipt,
            veto_only=veto_only,
            veto=veto,
        )
    finally:
        release_resident(reference)


def _witness_pairs_gathered(
    inputs: DecisionStageInputs,
    parameters: PedigreeParameters,
    decided: Decision,
    request: ExclusionRequest,
    evidence: tuple[ExclusionEvidence | RelationshipEvidence, ...],
    pair_plan: witness_discovery.PairDiscoveryPlan,
    extra_pair_evidence: tuple[RelationshipEvidence, ...],
    *,
    workers: int = 1,
    file: CheckpointFile | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
    veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
) -> Expansion | material_veto.VetoSet:
    """Screen candidate dyads and dispatch per-contig PD28 trio verification for passing candidates."""
    count_parts = len(science.exclusion_contigs(request))
    relationship_evidence = tuple(x for x in evidence[count_parts:] if isinstance(x, RelationshipEvidence))
    effective_parameters = regimes.effective(parameters, decided.scores.regime)
    trio_plan = witness_discovery.plan_trio_verification(
        pair_plan,
        request.relationship,
        relationship_evidence,
        extra_pair_evidence,
        effective_parameters,
    )
    kwargs = dict(
        workers=workers,
        file=file,
        numerical_policy=numerical_policy,
        receipt=receipt,
        veto_only=veto_only,
        veto=veto,
    )
    if trio_plan is None:
        return _dispatch_transmission(inputs, parameters, decided, request, evidence, None, **kwargs)
    if not len(trio_plan.missing_request.trios):
        return _witness_trios_gathered(inputs, parameters, decided, request, evidence, trio_plan, (), **kwargs)
    chances_by_contig = {record.contig: record.components for record in relationship_evidence}
    parts = tuple(
        _witness_relationship_task(
            p,
            parameters,
            trio_plan.missing_request,
            index,
            unit="witness_trios",
            cores=workers,
            chances=chances_by_contig.get(p.contig),
        )
        for index, p in enumerate(inputs.prepared)
    )
    retained = retain((inputs, parameters, decided, request, evidence, trio_plan), "witness_trios")
    gather = Task(
        TaskKey("pedigree", "witness_trios_gather"),
        _witness_trios_retained,
        args=(retained, tuple(ResultRef(t.key) for t in parts)),
        kwargs=dict(file=file, numerical_policy=numerical_policy, receipt=receipt, veto_only=veto_only, veto=veto),
        depends_on=tuple(t.key for t in parts),
        affinity=_AFFINITY,
        resources=ResourceRequest(max_cores=workers),
        thread_argument="workers",
    )
    return Expansion(parts, gather)


def _witness_trios_retained(
    reference: ResidentRef,
    extra_trio_evidence: tuple[RelationshipEvidence, ...],
    *,
    workers: int = 1,
    file: CheckpointFile | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
    veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
) -> Expansion | material_veto.VetoSet:
    """Borrow the retained decision bundle after per-contig witness trio verification."""
    inputs, parameters, decided, request, evidence, trio_plan = resident_value(reference)
    try:
        return _witness_trios_gathered(
            inputs,
            parameters,
            decided,
            request,
            evidence,
            trio_plan,
            tuple(extra_trio_evidence),
            workers=workers,
            file=file,
            numerical_policy=numerical_policy,
            receipt=receipt,
            veto_only=veto_only,
            veto=veto,
        )
    finally:
        release_resident(reference)


def _witness_trios_gathered(
    inputs: DecisionStageInputs,
    parameters: PedigreeParameters,
    decided: Decision,
    request: ExclusionRequest,
    evidence: tuple[ExclusionEvidence | RelationshipEvidence, ...],
    trio_plan: witness_discovery.TrioDiscoveryPlan,
    extra_trio_evidence: tuple[RelationshipEvidence, ...],
    *,
    workers: int = 1,
    file: CheckpointFile | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
    veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
) -> Expansion | material_veto.VetoSet:
    """Select verified witnesses from combined trio evidence, then freeze and dispatch PD29."""
    count_parts = len(science.exclusion_contigs(request))
    relationship_evidence = tuple(x for x in evidence[count_parts:] if isinstance(x, RelationshipEvidence))
    effective_parameters = regimes.effective(parameters, decided.scores.regime)
    extra_witnesses = witness_discovery.select_witnesses(
        trio_plan,
        request.relationship,
        relationship_evidence,
        extra_trio_evidence,
        effective_parameters,
    )
    return _dispatch_transmission(
        inputs,
        parameters,
        decided,
        request,
        evidence,
        extra_witnesses,
        workers=workers,
        file=file,
        numerical_policy=numerical_policy,
        receipt=receipt,
        veto_only=veto_only,
        veto=veto,
    )


def _dispatch_transmission(
    inputs: DecisionStageInputs,
    parameters: PedigreeParameters,
    decided: Decision,
    request: ExclusionRequest,
    evidence: tuple[ExclusionEvidence | RelationshipEvidence, ...],
    extra_witnesses: Mapping[tuple[int, int], tuple[int, ...]] | None,
    *,
    workers: int = 1,
    file: CheckpointFile | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
    veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
) -> Expansion | material_veto.VetoSet:
    """Freeze the PD29 family transmission request (with any discovered witnesses) and score per contig."""
    count_parts = len(science.exclusion_contigs(request))
    relationship_evidence = tuple(x for x in evidence[count_parts:] if isinstance(x, RelationshipEvidence))
    transmitted, _ = science.transmission_request(
        decided,
        request,
        inputs.relatedness,
        inputs.observed_counts,
        parameters,
        relationship_evidence=relationship_evidence,
        extra_witnesses=extra_witnesses,
    )
    kwargs = dict(
        workers=workers,
        file=file,
        numerical_policy=numerical_policy,
        receipt=receipt,
        veto_only=veto_only,
        veto=veto,
    )
    if not len(transmitted.parents):
        return _release_final(
            inputs, parameters, decided, request, evidence, (), extra_witnesses=extra_witnesses, **kwargs
        )
    parts = tuple(_transmission_task(p, parameters, transmitted, cores=workers) for p in inputs.prepared)
    retained = retain((inputs, parameters, decided, request, evidence, extra_witnesses), "transmission")
    gather = Task(
        TaskKey("pedigree", "release_transmitted"),
        _release_transmitted,
        args=(retained, tuple(ResultRef(t.key) for t in parts)),
        kwargs=dict(file=file, numerical_policy=numerical_policy, receipt=receipt, veto_only=veto_only, veto=veto),
        depends_on=tuple(t.key for t in parts),
        affinity=_AFFINITY,
        resources=ResourceRequest(max_cores=workers),
        thread_argument="workers",
    )
    return Expansion(parts, gather)


def _release_transmitted(
    reference: ResidentRef,
    transmission_evidence: tuple[TransmissionEvidence, ...],
    *,
    workers: int = 1,
    file: CheckpointFile | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
    veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
) -> Expansion | material_veto.VetoSet:
    """Borrow the retained decision bundle again with the per-contig family transmission evidence."""
    inputs, parameters, decided, request, evidence, extra_witnesses = resident_value(reference)
    try:
        return _release_final(
            inputs,
            parameters,
            decided,
            request,
            evidence,
            tuple(transmission_evidence),
            extra_witnesses=extra_witnesses,
            workers=workers,
            file=file,
            numerical_policy=numerical_policy,
            receipt=receipt,
            veto_only=veto_only,
            veto=veto,
        )
    finally:
        release_resident(reference)


def _release_final(
    inputs: DecisionStageInputs,
    parameters: PedigreeParameters,
    decided: Decision,
    request: ExclusionRequest,
    evidence: tuple[ExclusionEvidence | RelationshipEvidence, ...],
    transmission_evidence: tuple[TransmissionEvidence, ...],
    *,
    extra_witnesses: Mapping[tuple[int, int], tuple[int, ...]] | None = None,
    workers: int = 1,
    file: CheckpointFile | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
    veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
) -> Expansion | material_veto.VetoSet:
    count_parts = len(science.exclusion_contigs(request))
    count_evidence = tuple(x for x in evidence[:count_parts] if isinstance(x, ExclusionEvidence))
    relationship_evidence = tuple(x for x in evidence[count_parts:] if isinstance(x, RelationshipEvidence))
    if len(count_evidence) != count_parts or len(relationship_evidence) != len(evidence) - count_parts:
        raise InvariantError("decision task evidence kinds differ from the frozen requests")
    released = science.release_decision(
        decided,
        request,
        count_evidence,
        inputs.relatedness,
        inputs.observed_counts,
        parameters,
        relationship_evidence=relationship_evidence,
        transmission_evidence=transmission_evidence,
        unresolved_rate_samples=sum(inputs.identities.exclusion_rate_at_top),
        extra_witnesses=extra_witnesses,
    )
    if veto_only:
        return material_veto.veto_set(released, inputs.genome.regime)
    outcome, before = None, released
    if veto is not None and veto.role == "veto":
        released, outcome = material_veto.apply(released, veto)
    comparison = _working_comparison(inputs, before, released, veto)
    search = panel.search_diagnostics(
        decided.scores.panel,
        decided.eligibility,
        released.pre_guard_calls.parents,
        reverse=parameters.reverse_conventions,
    )
    if not isinstance(search, tuple) or not all(isinstance(row, SearchDiagnosticView) for row in search):
        raise InvariantError("PE2 search_diagnostics must return typed SearchDiagnosticView rows")
    wanted = science.relative_request(released)
    parts = (
        tuple(
            _relative_task(p, parameters, wanted.pairs, cores=workers)
            for p in inputs.prepared
            if _summary(p).scored_component_count
        )
        if len(wanted.pairs)
        else ()
    )
    retained = retain((inputs, parameters, released, search, outcome, comparison), "release")
    gather = Task(
        TaskKey("pedigree", "publish"),
        _publish_retained,
        args=(retained, tuple(ResultRef(t.key) for t in parts)),
        kwargs=dict(file=file, numerical_policy=numerical_policy, receipt=receipt),
        depends_on=tuple(t.key for t in parts),
        affinity=_AFFINITY,
    )
    return Expansion(parts, gather)


def _working_comparison(
    inputs: DecisionStageInputs,
    before: ReleasedDecision,
    released: ReleasedDecision,
    given: material_veto.VetoSet | None,
) -> material_veto.Comparison | None:
    """What the product withholds and adds relative to the working map alone (MaterialChoice.withheld_calls): the
    working map's release is the reference chain's, the veto chain's when the veto regime is the working map's, the
    applied chain's before the veto when the applied regime is the working map's, and nothing when the working map
    is not assessable."""
    material = inputs.material
    if material is None:
        return None
    regime = inputs.genome.regime
    if given is not None and (given.role == "reference" or given.regime == material.working_regime):
        working = given
    elif material.working_regime == regime:
        working = material_veto.veto_set(before, regime)
    elif material.working_regime == "not_assessable":
        working = material_veto.empty_set(len(before.calls.state), "not_assessable")
    else:
        raise InvariantError("the working map's release is not available for the material report")
    return material_veto.compare(working, material_veto.veto_set(released, regime))


def _publish_retained(
    reference: ResidentRef,
    contrasts: tuple[relatives.ContigContrasts, ...],
    *,
    file: CheckpointFile | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
) -> Pedigree | dict[RecordKey, str]:
    """Release the affinity's retained decision state after its last consumer."""
    inputs, parameters, released, search, outcome, comparison = resident_value(reference)
    try:
        return _publish(
            inputs,
            parameters,
            released,
            search,
            contrasts,
            outcome,
            comparison,
            file=file,
            numerical_policy=numerical_policy,
            receipt=receipt,
        )
    finally:
        release_resident(reference)


def _publish(
    inputs: DecisionStageInputs,
    parameters: PedigreeParameters,
    released: ReleasedDecision,
    search: tuple[SearchDiagnosticView, ...],
    contrasts: tuple[relatives.ContigContrasts, ...],
    outcome: material_veto.VetoOutcome | None = None,
    comparison: material_veto.Comparison | None = None,
    *,
    file: CheckpointFile | None = None,
    numerical_policy: NumericalPolicy | None = None,
    receipt: bool = False,
) -> Pedigree | dict[RecordKey, str]:
    wanted = science.relative_request(released)
    reports = PedigreeReportInputs(
        search, tuple(_summary(p) for p in inputs.prepared), relatives.aggregate(wanted.pairs, wanted.views, contrasts)
    )
    product = science.assemble(released, inputs.omitted, parameters, reports, veto_outcome=outcome).pedigree
    material = inputs.material
    if material is not None and comparison is not None:
        material = material_veto.report(material, comparison, outcome)
    product = replace(product, material=material, map_scale=inputs.map_scale)
    adapter = PedigreeAdapter()
    # Freeze/validate through the identical publication boundary even without a store.
    product = adapter.decode(adapter.encode(product))
    if file is not None:
        identity = _identity(inputs, released.request, parameters, numerical_policy)
        with claim(file, PRODUCT, identity) as needed:
            if needed:
                publish_product(file, PRODUCT, identity, product, adapter)
            else:
                cached = load_product(file, PRODUCT, identity, adapter)
                if cached is None:
                    raise InvariantError("claimed complete pedigree disappeared")
                return _reply(identity, cached, receipt)
        return _reply(identity, product, receipt)
    return product


def _reply(identity: str, product: Pedigree, receipt: bool) -> Pedigree | dict[RecordKey, str]:
    return product_receipt(identity) if receipt else product




def _summary(value: PreparedChromosome | StoredPrepared) -> ChromosomeSummaryView:
    return value.summary if isinstance(value, StoredPrepared) else scores.chromosome_summary((value,))[0]


def _exclusion_task(
    contig: str,
    evidence: ContigEvidence | StoredEvidence,
    dyads: np.ndarray,
    parameters: ExclusionParameters,
    log_weight: float,
    sample_count: int,
    *,
    cores: int,
    file: CheckpointFile | None,
    identity: str | None,
    sample_rates: tuple[float, ...] = (),
    sample_rate_profile: tuple[tuple[float, float], ...] = (),
    allele_misread: float = 0.0,
    rate_at_top: tuple[bool, ...] = (),
    sharing: tuple[bool, ...] = (),
) -> Task:
    if not isinstance(evidence, StoredEvidence):
        return exclusion.task(
            contig,
            evidence,
            dyads,
            parameters,
            log_weight,
            sample_count,
            cores=cores,
            file=file,
            identity=identity,
            sample_rates=sample_rates, sample_rate_profile=sample_rate_profile, allele_misread=allele_misread,
            rate_at_top=rate_at_top,
            sharing=sharing,
        )
    return Task(
        TaskKey("pedigree", "exclusion", contig),
        exclusion.run_stored,
        args=(contig, evidence.file, evidence.identity, dyads, parameters, log_weight, sample_count),
        kwargs=dict(file=file, identity=identity, sample_rates=tuple(sample_rates), sample_rate_profile=sample_rate_profile,
                    allele_misread=allele_misread, rate_at_top=tuple(rate_at_top), sharing=sharing, correction=evidence.correction),
        inputs=(RecordKey(contig, "evidence"),),
        outputs=(RecordKey(contig, exclusion.KEY),),
        resources=ResourceRequest(max_cores=cores),
        affinity=contig,
        thread_argument="threads",
    )


def _relationship_stored(
    reference: StoredPrepared,
    parameters: PedigreeParameters,
    request: RelationshipRequest,
    contig_index: int,
    *,
    threads: int = 1,
    file: CheckpointFile | None = None,
    identity: str | None = None,
) -> RelationshipEvidence:
    # Check the owned publication before loading the large preparation on resume.
    if file is not None:
        assert identity is not None
        previous = load_product(file, relationship.KEY, identity, relationship.RelationshipAdapter())
        if previous is not None:
            return previous
    # Relationship likelihoods cover complete ordered bin sequences and start from a shared set of
    # seeded references per component. Contigs already run independently. Summed task wall was 2.2 s
    # on famhs (12.5 CPU s) and 2.7 s on TroMau (14.9 CPU s) in the rebind replay.
    prepared = load_product(reference.file, PREPARED, reference.identity, prepare.PreparedAdapter())
    if prepared is None:
        raise InvariantError("relationship evidence requires complete prepared inputs")
    return relationship.run(prepared, parameters, request, contig_index, threads=threads, file=file, identity=identity)


def _relationship_task(
    prepared: PreparedChromosome | StoredPrepared,
    parameters: PedigreeParameters,
    request: RelationshipRequest,
    contig_index: int,
    *,
    cores: int,
    file: CheckpointFile | None,
    identity: str | None,
) -> Task:
    if not isinstance(prepared, StoredPrepared):
        return relationship.task(prepared, parameters, request, contig_index, cores=cores, file=file, identity=identity)
    return Task(
        TaskKey("pedigree", "relationship", prepared.contig),
        _relationship_stored,
        args=(prepared, parameters, request, contig_index),
        kwargs=dict(file=file, identity=identity),
        inputs=(RecordKey(prepared.contig, PREPARED),),
        outputs=(RecordKey(prepared.contig, relationship.KEY),),
        affinity=prepared.contig,
        resources=ResourceRequest(max_cores=cores),
        thread_argument="threads",
    )


def _witness_relationship_stored(
    reference: StoredPrepared,
    parameters: PedigreeParameters,
    request: RelationshipRequest,
    contig_index: int,
    *,
    threads: int = 1,
    chances: tuple[RelationshipChance, ...] | None = None,
) -> RelationshipEvidence:
    if reference.summary.scored_component_count == 0:
        return RelationshipEvidence(
            reference.contig,
            request.sample_ids,
            request.dyads,
            request.trios,
            np.zeros((len(request.dyads), 4), dtype=np.float64),
            np.zeros((len(request.trios), 4), dtype=np.float64),
            (),
        )
    prepared = load_product(reference.file, PREPARED, reference.identity, prepare.PreparedAdapter())
    if prepared is None:
        raise InvariantError("relationship evidence requires complete prepared inputs")
    return relationship.run(prepared, parameters, request, contig_index, threads=threads, chances=chances)


def _witness_relationship_task(
    prepared: PreparedChromosome | StoredPrepared,
    parameters: PedigreeParameters,
    request: RelationshipRequest,
    contig_index: int,
    *,
    unit: str,
    cores: int,
    chances: tuple[RelationshipChance, ...] | None = None,
) -> Task:
    if not isinstance(prepared, StoredPrepared):
        return Task(
            TaskKey("pedigree", unit, prepared.contig),
            relationship.run,
            args=(prepared, parameters, request, contig_index),
            kwargs=dict(chances=chances),
            affinity=prepared.contig,
            resources=ResourceRequest(max_cores=cores),
            thread_argument="threads",
        )
    return Task(
        TaskKey("pedigree", unit, prepared.contig),
        _witness_relationship_stored,
        args=(prepared, parameters, request, contig_index),
        kwargs=dict(chances=chances),
        inputs=(RecordKey(prepared.contig, PREPARED),),
        affinity=prepared.contig,
        resources=ResourceRequest(max_cores=cores),
        thread_argument="threads",
    )


def _transmission_stored(
    reference: StoredPrepared,
    parameters: PedigreeParameters,
    request: TransmissionRequest,
    *,
    threads: int = 1,
) -> TransmissionEvidence:
    prepared = load_product(reference.file, PREPARED, reference.identity, prepare.PreparedAdapter())
    if prepared is None:
        raise InvariantError("family transmission requires complete prepared inputs")
    return family_transmission.run(prepared, parameters, request, threads=threads)


def _transmission_task(
    prepared: PreparedChromosome | StoredPrepared,
    parameters: PedigreeParameters,
    request: TransmissionRequest,
    *,
    cores: int,
) -> Task:
    if not isinstance(prepared, StoredPrepared):
        return family_transmission.task(prepared, parameters, request, cores=cores)
    return Task(
        TaskKey("pedigree", "family_transmission", prepared.contig),
        _transmission_stored,
        args=(prepared, parameters, request),
        inputs=(RecordKey(prepared.contig, PREPARED),),
        resources=ResourceRequest(max_cores=cores, width=cores),
        thread_argument="threads",
    )


def _relative_stored(
    reference: StoredPrepared,
    parameters: PedigreeParameters,
    pairs: np.ndarray,
    *,
    threads: int = 1,
) -> relatives.ContigContrasts:
    # At 19 threads the warm famhs chr19 proxies use .89, while resident setup takes .37 wall / 1.2 CPU s.
    # Extra independent child ranges repeat decoding and setup: one/two/four per contig took 15.1/16.7/21.6 s
    # on famhs and 5.9/6.4/7.1 s on longbc. Std, tl and TroMau repeated that pattern: one/two/four
    # took 8.63/10.04/11.66, 9.58/10.29/13.53 and 17.09/21.94/26.24 s. TroMau's 16-thread cap used
    # .807 in 17.61 s, versus .757 in 16.17 s on the dynamic grant. Repeated warm std timings on the
    # final records gave 8.41 s median dynamic and 8.53 s with a 24-thread cap. Keep the faster schedule.
    wall, cpu = time.perf_counter(), time.process_time()
    file = copy(reference.file)
    file.nthreads = TASK_THREADS
    prepared = load_product(file, PREPARED, reference.identity, prepare.PreparedAdapter())
    if prepared is None:
        raise InvariantError("relative report requires complete prepared inputs")
    read_wall, read_cpu = time.perf_counter(), time.process_time()
    value = relatives.run(prepared, parameters, pairs, threads=threads, reverse=parameters.reverse_conventions)
    record_diagnostic(f"relatives {reference.contig}: prepared read {read_wall-wall:.3f} wall s, "
                      f"{read_cpu-cpu:.3f} CPU s; contrasts {time.perf_counter()-read_wall:.3f} wall s, "
                      f"{time.process_time()-read_cpu:.3f} CPU s")
    return value


def _relative_task(
    prepared: PreparedChromosome | StoredPrepared,
    parameters: PedigreeParameters,
    pairs: np.ndarray,
    *,
    cores: int,
) -> Task:
    if not isinstance(prepared, StoredPrepared):
        return relatives.task(prepared, parameters, pairs, cores=cores, reverse=parameters.reverse_conventions)
    # The chains of a pair advance in marker order. Restricting the three longbc contigs to 16 threads
    # reached .83 use but raised elapsed time from 5.92 to 9.40 s. Let each contig use its live share.
    return Task(
        TaskKey("pedigree", "relatives", prepared.contig),
        _relative_stored,
        args=(prepared, parameters, pairs),
        inputs=(RecordKey(prepared.contig, PREPARED),),
        resources=ResourceRequest(max_cores=cores),
        thread_argument="threads",
    )


def run_stored(
    root: str | StoreLocation, manifest: Mapping[str, Any] | None = None, *, workers: int = 1, veto_only: bool = False,
    veto: material_veto.VetoSet | None = None,
    bound: BoundInputs | None = None,
) -> dict[RecordKey, str] | Expansion | material_veto.VetoSet:
    """Read one chromosome at a time; retain only scores and immutable descriptors.

    Fit work shares the one assembled genome bundle. Exclusion and relatives load
    their own per-contig records. Resume validates the
    whole published product before loading scoring arrays or observed masks. The
    reply is the published product's receipt (``product_receipt``), never the product.
    On the both-maps route with a veto regime, the veto regime's chain runs first (``veto_only``: it replies with
    its released calls and publishes nothing), then the applied regime's chain with ``veto``.
    """
    store = CheckpointStore(root, nthreads=workers)
    store.check_layout()
    manifest = store.manifest("run") if manifest is None else manifest
    if manifest is None:
        raise InputError("pedigree requires the bound run manifest")
    precheck(len(manifest["sample_ids"]), basis="configured")
    if not veto_only and veto is None:
        identity = published_identity(store, manifest)
        if identity is not None:
            return product_receipt(identity)
    bound = bound_inputs(store, manifest) if bound is None else bound
    parameters = bound.parameters
    if veto is not None and not bound.dependencies.veto:
        veto = replace(veto, role="reference")  # the working regime's release, only counted
    if (bound.dependencies.veto or bound.dependencies.reference) and veto is None and not veto_only:
        first = Task(
            TaskKey("pedigree", "decision.veto"),
            _veto_call,
            args=(run_stored, root, manifest),
            kwargs=dict(veto_only=True, bound=bound),
            affinity=_AFFINITY,
            resources=ResourceRequest(max_cores=workers),
            thread_argument="workers",
        )
        then = Task(
            TaskKey("pedigree", "decision.vetoed"),
            run_stored,
            args=(root, manifest),
            kwargs=dict(veto=ResultRef(first.key), bound=bound),
            depends_on=(first.key,),
            resources=ResourceRequest(max_cores=workers),
            thread_argument="workers",
        )
        return Expansion((first,), then)
    if bound.dependencies.regime == "not_assessable":
        if veto_only:
            raise InvariantError("a not-assessable run has no veto regime")
        completed_receipt = finish_not_assessable(bound.sample_ids, bound.contigs, bound.summary, bound.classification,
            parameters, bound.dependencies, file=store.run, numerical_policy=bound.policy, receipt=True,
            material=bound.material, map_scale=bound.map_scale)
        assert isinstance(completed_receipt, dict)
        return completed_receipt
    precheck(len(bound.sample_ids), basis="informative")

    def chromosome_scores() -> Iterator[ChromosomeScores]:
        for c, identity in bound.dependencies.floored_scores:
            value = load_product(store.contig(c), FLOORED_SCORES, identity, scores.ScoresAdapter())
            if value is None:
                raise InvariantError("pedigree requires complete floored chromosome scores")
            yield value
            del value

    assert bound.panel is not None
    genome = stacking.stack(bound.sample_ids, bound.panel, chromosome_scores(), bound.eligibility, parameters,
                            axis=bound.axis, summary=bound.summary,
                            regime_morgans=bound.veto_morgans if veto_only else bound.regime_morgans)
    second = bound.dependencies.veto or bound.dependencies.reference  # the veto or the reference chain's regime
    expected_regime = second if veto_only else bound.dependencies.regime
    if genome.regime != expected_regime:
        raise InvariantError("stacked material differs from the prepared layouts' regime")
    family = families_records.load(store.run, bound.dependencies.relatedness_families)
    if family is None or family.sample_ids != bound.sample_ids:
        raise InputError("relatedness/families sample axis differs from the pedigree")
    relatedness = GuardRelatedness(bound.sample_ids, family.family, family.member_support, int(family.support_units))
    samples = len(bound.sample_ids)
    observed_counts = np.empty((len(bound.contigs), samples), dtype=np.int64)
    # Split each contig's exact counts into OBSERVED_COUNT_RANGES sample ranges, each on its own
    # reader, so independent ranges can decode concurrently even on the largest contig.
    edges = [round(samples * r / OBSERVED_COUNT_RANGES) for r in range(OBSERVED_COUNT_RANGES + 1)]
    units = [
        (k, contig, identity, first, stop)
        for k, (contig, identity) in enumerate(bound.dependencies.evidence)
        for first, stop in zip(edges[:-1], edges[1:], strict=True)
        if stop > first
    ]

    # Each range uses TASK_THREADS (one CPU inside the map), allowing independent decodes
    # to overlap without sharing the codec pipeline lock.
    readers = CheckpointStore(root, nthreads=TASK_THREADS)

    def count(unit: tuple[int, str, str, int, int]) -> np.ndarray:
        _, contig, identity, first, stop = unit
        file = readers.contig(contig)
        return evidence_records.load_observed_counts(file, expected_identity=identity, rows=(first, stop))

    for (k, _, _, first, stop), counts in zip(units, threaded_each(count, units), strict=True):
        if counts.shape != (stop - first,):
            raise InputError("observed-count sample axis differs from the pedigree")
        observed_counts[k, first:stop] = counts
    prepared = tuple(
        StoredPrepared(store.contig(c), identity, summary)
        for (c, identity), summary in zip(bound.dependencies.prepared, bound.summary, strict=True)
    )
    evidence = {c: StoredEvidence(store.contig(c), identity, (root, manifest))
                for c, identity in bound.dependencies.evidence}
    inputs = DecisionStageInputs(
        genome,
        bound.contigs,
        prepared,
        relatedness,
        observed_counts,
        evidence,
        replace(bound.dependencies, regime=expected_regime) if veto_only else bound.dependencies,
        {row.contig: row.omitted_reason for row in bound.summary if row.omitted_reason is not None},
        material=bound.material,
        map_scale=bound.map_scale,
    )
    if veto_only:
        return run(inputs, parameters, workers=workers, numerical_policy=bound.policy, veto_only=True)
    reply = run(
        inputs,
        parameters,
        workers=workers,
        file=store.run,
        contig_files={c: store.contig(c) for c in bound.contigs},
        numerical_policy=bound.policy,
        receipt=True,
        veto=veto,
    )
    # The receipt route replies with a receipt or an expansion, never the product.
    assert not isinstance(reply, Pedigree)
    return reply


# The veto regime's chain reuses the decision's task factories; its tasks carry this round so that their keys stay
# distinct from the applied regime's chain, which runs after it in the same graph.
_VETO_ROUND = "veto"


def _veto_key(key: TaskKey) -> TaskKey:
    return TaskKey(key.stage, key.unit, key.scope, f"{key.round}.{_VETO_ROUND}" if key.round else _VETO_ROUND)


def _veto_refs(value: Any) -> Any:
    if isinstance(value, ResultRef):
        return ResultRef(_veto_key(value.task))
    if isinstance(value, tuple):
        return tuple(_veto_refs(item) for item in value)
    if isinstance(value, list):
        return [_veto_refs(item) for item in value]
    if isinstance(value, dict):
        return {name: _veto_refs(item) for name, item in value.items()}
    return value


def _veto_task(task: Task) -> Task:
    """The same action under a veto-round key; references, dependencies and later expansions follow."""
    return replace(task, key=_veto_key(task.key), function=_veto_call, args=(task.function, *_veto_refs(task.args)),
                   kwargs=_veto_refs(dict(task.kwargs)), depends_on=tuple(_veto_key(k) for k in task.depends_on),
                   outputs=())


def _veto_call(function: Any, *args: Any, **kwargs: Any) -> Any:
    """Run one action of the veto regime's chain, keeping any expansion it returns in the veto round."""
    value = function(*args, **kwargs)
    if isinstance(value, Expansion):
        return Expansion(tuple(_veto_task(task) for task in value.subtasks), _veto_task(value.gather))
    return value


def _stored_result(published: dict[RecordKey, str]) -> dict[RecordKey, str]:
    """Return the completed affinity branch's receipt to an outer barrier without retaining it."""
    return published


def _stored_dispatch(root: str, manifest: Mapping[str, Any] | None, cores: int) -> Expansion:
    """Start a resident decision branch from an arbitrary upstream barrier.

    An expansion gather inherits its parent's affinity. The score barrier has no
    resident state, so the large decision must be a child task with its own
    affinity, followed by a small result gather on the outer barrier.
    """
    fit = Task(
        TaskKey("pedigree", "decision.fit"),
        run_stored,
        args=(root, manifest),
        affinity=_AFFINITY,
        resources=ResourceRequest(max_cores=cores),
        thread_argument="workers",
    )
    gather = Task(
        TaskKey("pedigree", "decision.result"),
        _stored_result,
        args=(ResultRef(fit.key),),
        depends_on=(fit.key,),
    )
    return Expansion((fit,), gather)


def task_stored(
    root: str,
    manifest: Mapping[str, Any] | None = None,
    *,
    cores: int = 1,
    depends_on: tuple[TaskKey, ...] = (),
) -> Task:
    """Join any pedigree preparation–pedigree scoring score barrier; construction performs no I/O.

    The dispatch itself retains no arrays and inherits any outer affinity. Its
    decision child establishes the affinity required for the retained fit and
    release bundles. This same route serves standalone stored-input replay.
    """
    return Task(
        TaskKey("pedigree", "decision"),
        _stored_dispatch,
        args=(root, manifest, cores),
        depends_on=depends_on,
        outputs=(RecordKey("run", PRODUCT),),
    )
