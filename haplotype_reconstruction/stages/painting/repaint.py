"""The reference painting decoded again on the founder refit's founders: the painting the pedigree reads.

Owns stage "repaint": its record key, identity, reader and contig action. Order of the run:
painting -> founder refit -> repaint -> pedigree. The refit keeps the ORIGINAL painting as its input and never reads
this product; nothing here feeds back upstream.

The decode is the reference painting's (stages.painting.tasks) with one input replaced: the founder panels are the
refit's (the fine painting's panels with the refit's allele changes). Parameters, evidence, working map and run
calibration are those of the first painting. The fine painting's label-continuity outcome is passed without row maps,
because the refit's panels already carry them. A selected allele change triggers new held-out redraw and
foreign-arrival predictions on that contig for the read-state repaint.

The record identity binds the reference painting's identity (hence the final assembly, the evidence and its payload,
the working map, the run calibration, the painting parameters and the fine painting) and the refit's identity.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from ...contracts.evidence import ContigEvidence
from ...contracts.painting import Painting
from ...contracts.roles import require_schema
from ...core.errors import InputError, InvariantError
from ...core.ties import TieSettings
from ...science.painting.calibration import reference_fold
from ...science.painting.diagnostics import summarise
from ...science.painting.donor_law import reference_donor_law
from ...science.painting.parameters import LABEL_ERROR_CORRELATION
from ...science.shared.cohort import PaintingCohort
from ...store.identity import code_dependency_identity
from ...store.protocol import Derivation, NumericalPolicy, claim, mark_complete, resume
from ...store.store import CheckpointStore
from ..framework import RecordKey, ResourceRequest, Task
from . import records
from .calibration_tasks import gather_reference_predictions
from .compute import paint_chromosome
from .read_state import stage_builder
from .tasks import WindowEvidence, _at_batch_boundary, _Progress, read_evidence, windowed_emissions

if TYPE_CHECKING:
    from ...contracts.genetic_map import GeneticMapSet
    from ..configure import ResolvedConfiguration
    from ..context import StageRun

REFIT_REFERENCE = "painting/refit_reference"
SCHEMA = records.SCHEMA

__all__ = ["REFIT_REFERENCE", "SCHEMA", "derivation", "expected", "result_reader", "run", "task"]


def derivation(reference_identity: str, refit_identity: str, contamination_identity: str, *,
               numerical_policy: NumericalPolicy | None = None) -> str:
    """The second reference decode's identity: the reference painting's, the founder refit's and the run's
    contamination decision (4.22 QC A: flagged libraries are decoded on corrected likelihoods)."""
    return Derivation(
        code_dependency_identity(("stages.painting.repaint",)),
        dict(product=REFIT_REFERENCE), numerical_policy or NumericalPolicy.current(),
        dict(reference=reference_identity, refit=refit_identity, contamination=contamination_identity),
    ).identity


def expected(
    store: CheckpointStore, manifest: Mapping[str, Any], *, product: str, contig: str | None = None
) -> records.Reader:
    """Rebuild the identity from the checked reference painting and refit requests; never read it from this
    product's own envelope."""
    from ..refit import records as refit_records
    from . import contamination_records

    if product != "refit_reference":
        raise InputError(f"unsupported refit painting reader product {product!r}")
    reference = records.expected(store, manifest, product="reference", contig=contig)
    refit = refit_records.expected(store, manifest, product="refit", contig=contig)
    if reference is None or refit is None:
        raise InvariantError("the refit painting requires the reference painting and the founder refit")
    contamination = contamination_records.expected(store, manifest, product="contamination")
    identity = derivation(
        reference.identity, refit.identity, contamination.identity,
        numerical_policy=NumericalPolicy(**manifest["numerical_policy"]),
    )
    return records.Reader(identity, product, key=REFIT_REFERENCE)


def result_reader(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    panels: bool = True,
    emissions: bool = True,
) -> records.Reader | None:
    """The published second painting's request (None before it exists). It carries no founder panels: they are the
    founder refit's (stages.refit.records)."""
    del panels
    file = store.contig(contig)
    if not file.has(REFIT_REFERENCE):
        return None
    request = expected(store, manifest, product=product, contig=contig)
    packed = None
    if emissions:
        cache = resume(file, REFIT_REFERENCE + "/cache", request.identity)
        if cache is not None:
            require_schema(cache.payload, SCHEMA)
            packed = tuple(cache.payload["packed_emissions"])
    return records.Reader(request.identity, product, None, packed, key=REFIT_REFERENCE)


def _inference_changed(original, refitted, label_maps):
    """Detect even a removed allele, comparing each changed cell in the fine painting's label order."""
    for panel, component, maps in zip(original, refitted, label_maps, strict=True):
        kept = panel.kept[component.changed_sites]
        rows = component.changed_rows[kept]
        columns = component.changed_sites[kept]
        if maps is None:
            before = panel.inference[rows, columns]
        else:
            spans = np.searchsorted(panel.atomic_offsets, columns, side="right") - 1
            before = panel.inference[maps[spans, rows], columns]
        if np.any(before != component.inference[rows, columns]):
            return True
    return False


def _refit_laws(panels, source, config, genetic_map, calibration, reverse, *, batch_samples: int = 1):
    """Cross-fit both reference laws from one posterior on the refitted labels and alleles.

    Reuse the run's scalar reference-fit settings. Held-out folds run concurrently on the
    task's live CPU budget, scaling sample batches and Numba threads to each fold's share.
    """
    from ...engine.cpu import current_budget

    folds = config.observation_fit_folds
    budget = current_budget()
    serial_fallback = not budget.live and budget.threads() <= 1

    def predict(fold, share):
        fold_batch = max(1, int(batch_samples)) if serial_fallback else max(1, int(share.threads()))
        builder = partial(
            _at_batch_boundary,
            partial(windowed_emissions, sample_tile=fold_batch, cohort=source.loo_frequencies),
            fold_batch,
        )
        sites, own, donor = reference_fold(
            panels, source, config, genetic_map, calibration["reference_epsilon"],
            fold=fold, folds=folds, batch_samples=fold_batch, reverse=reverse, emission_builder=builder,
            divisor=calibration["confidence_divisor"],
        )
        return dict(sites=sites, own=own, donor_columns=donor["columns"],
                    donor_states=donor["states"], donor_occupancy=donor["occupancy"])

    parts: list[Any] = [None] * folds
    for index, value in budget.concurrent(
        [lambda share, fold=fold: predict(fold, share) for fold in range(folds)],
        label="repaint reference laws",
    ):
        parts[index] = value
    predictions, donor = gather_reference_predictions(parts, source.contig)
    return (
        PaintingCohort(source.loo_frequencies, (predictions,)),
        reference_donor_law(panels, donor["donor_columns"], donor["donor_states"], donor["donor_occupancy"]),
    )


def run(
    root: str,
    contig: str,
    resolved: ResolvedConfiguration,
    maps: GeneticMapSet,
    ties: TieSettings,
    *,
    team: int = 1,
    cores: int = 1,
) -> dict[RecordKey, str]:
    """Paint the contig again, at the reference grid, on the founder refit's founders."""
    from ...store.protocol import bound_payload_identity
    from ..evidence import records as evidence_records
    from ..inputs.products import required_product, task_inputs
    from ..refit import records as refit_records
    from ..relatedness.working_map import working_maps
    from . import calibration_records

    reader, store = task_inputs(root)
    file = store.contig(contig)
    identity = expected(store, reader.manifest, product="refit_reference", contig=contig).identity
    refit_request = reader.request(refit_records, "refit", contig, panels=False)
    reader.require_receipt(refit_request, contig)
    complete = {name: identity for name in (REFIT_REFERENCE, REFIT_REFERENCE + "/summary", "identity/" + REFIT_REFERENCE)}
    with claim(file, REFIT_REFERENCE, identity, blocking=False) as needed:
        if needed:
            refit = required_product(reader, refit_records, "refit", contig)
            fine = records.expected(store, reader.manifest, product="painting", contig=contig)
            painted = records.load(file, fine.identity, emissions=False)
            if painted is None:
                raise InvariantError("the refit painting requires the contig's painting")
            evidence_identity = evidence_records.expected(
                store, reader.manifest, product="evidence", contig=contig
            ).identity
            payload_identity = bound_payload_identity(file)
            calibration = required_product(reader, calibration_records, "calibration", None)
            from .read_state import effective_painting

            base = effective_painting(resolved.parameters.painting, calibration)
            parameters = replace(base, snps_per_bin=base.reference_snps_per_bin)
            genetic_map = working_maps(store, reader.manifest, maps).for_contig(contig)
            continuity = tuple(replace(outcome, accepted=False, row_maps=None) for outcome in painted.label_continuity)
            panels = refit.panels
            foreign_share = parameters.sample_read_shares or (parameters.foreign_read_share,)
            label_maps = None
            batch = max(1, team, cores)
            read_setup = (
                calibration_records.read_setup(store, reader.manifest, contig) if parameters.read_classes > 1 else None
            )
            donor_law = None
            refit_cohort = None
            if parameters.read_classes > 1 and any(foreign_share):
                from ...contracts.panels import materialise
                from ..assembly import records as assembly_records

                assembled = required_product(reader, assembly_records, "assembly", contig)
                original = materialise(assembled.components, assembled.prepared)
                label_maps = tuple(outcome.row_maps if outcome.accepted else None for outcome in painted.label_continuity)
                if _inference_changed(original, refit.components, label_maps):
                    del original, assembled
                    # Fit both laws on the refit palette using the original raw evidence and reference-fit settings.
                    # QC A may replace individual likelihood rows for the repaint itself.
                    with read_evidence(file, evidence_identity) as source:
                        likelihoods = evidence_records.load_likelihoods(file, expected_identity=evidence_identity)
                        observed = evidence_records.load_observed(file, expected_identity=evidence_identity,
                                                                  likelihoods=likelihoods)
                        refit_cohort, donor_law = _refit_laws(
                            panels, replace(source, likelihoods=likelihoods, observed=observed),
                            resolved.parameters.painting, genetic_map, calibration, ties.reverse,
                            batch_samples=batch,
                        )
                        del likelihoods, observed
                    label_maps = None  # the new reference folds already use the refit label order
                else:
                    donor_law = calibration_records.reference_donor_law(store, reader.manifest, contig, original)
                    del original, assembled

            def compute(source: ContigEvidence | WindowEvidence, corrected_rows: tuple[int, ...] = ()) -> Painting:
                if source.payload_identity != payload_identity:
                    raise InvariantError("refit painting evidence payload binding differs")
                cohort = refit_cohort
                if cohort is None:
                    cohort = calibration_records.reference_law(store, reader.manifest, contig, source.loo_frequencies)
                else:
                    cohort = replace(cohort, evidence=source.loo_frequencies)
                return paint_chromosome(
                    panels, source, parameters, genetic_map,
                    batch_samples=batch, reverse=ties.reverse,
                    # the painting's read state (read_classes > 1) as in stages.painting.tasks: the pedigree reads this
                    # painting, so it carries the same emission model as the run's fine and reference paintings
                    emission_builder=stage_builder(
                        partial(
                            _at_batch_boundary,
                            partial(windowed_emissions, sample_tile=batch, cohort=cohort,
                                    allele_misread=calibration["allele_misread"]),
                            batch,
                        ),
                        file, evidence_identity, cohort, calibration["confidence_correlation"],
                        parameters, unit_batches=True, label_correlation=LABEL_ERROR_CORRELATION, read_setup=read_setup,
                        corrected_rows=corrected_rows, allele_misread=calibration["allele_misread"],
                        donor_weights=donor_law,
                    ),
                    progress=_Progress(file, identity), label_continuity=continuity, label_maps=label_maps,
                    label_errors=True,  # as the reference painting: the pedigree's painting carries the label errors
                    robustness_epsilon=calibration["robustness_epsilon"], allele_misread=calibration["allele_misread"],
                    site_correlation=calibration["path_correlation"],
                    confidence_correlation=calibration["confidence_correlation"],
                )

            from . import contamination as contamination_stage

            _, decided = contamination_stage.decision(store, reader.manifest)
            if np.any(decided["flagged"]):
                # 4.22 QC A: the flagged libraries' rows corrected; a dense projection replaces the windows
                # (the uncorrected projection is not kept alive beside the corrected one during the decode). The
                # corrected rows carry no uniform foreign class (stage_builder): their likelihoods hold QC A's model
                source, corrected_rows = contamination_stage.corrected_evidence_with_rows(
                    store, reader.manifest, contig, evidence_records.load_dense(file, expected_identity=evidence_identity),
                    evidence_identity=evidence_identity)
                result = compute(source, corrected_rows)
                del source
            else:
                with read_evidence(file, evidence_identity) as source:
                    result = compute(source)
            records.write(file, identity, result, summarise(result), evidence_identity=evidence_identity,
                          key=REFIT_REFERENCE)
    mark_complete(file, "repaint", complete)
    return {RecordKey(contig, name): identity for name in complete}


def task(key, context: StageRun) -> Task:
    """Declare the second reference decode of one contig."""
    names = (REFIT_REFERENCE, REFIT_REFERENCE + "/summary", "identity/" + REFIT_REFERENCE)
    # Saved repaints check headers independently on one worker per contig.
    # A new decode still uses the scheduler's full available team.
    existing = CheckpointStore(context.root).contig(key.scope).has(REFIT_REFERENCE)
    return Task(
        key, run, (context.root, key.scope, context.resolved, context.maps, context.ties),
        kwargs={"cores": context.cores},
        outputs=tuple(RecordKey(key.scope, name) for name in names),
        resources=ResourceRequest(1, 1 if existing else context.cores), thread_argument="team",
    )
