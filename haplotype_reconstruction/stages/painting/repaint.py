"""Reference-grid painting decoded on the founder refit's founders: the painting the pedigree reads.

Owns stage "repaint": its record key, identity, reader and contig action. Order of the run:
painting -> founder refit -> repaint -> pedigree. The refit keeps the ORIGINAL painting as its input and never reads
this product; nothing here feeds back upstream.

The decode runs on the reference-window grid (``reference_grid=True``) using the founder refit's panels (the fine
painting's panels with the refit's allele changes). Parameters, evidence, working map and run calibration are those of
the first painting. The fine painting's label-continuity outcome is passed without row maps, because the refit's panels
already carry them, and the redraw law stays the calibration's reference law.

Record keys/identities/readers live in ``stages.painting.repaint_records`` (A27-16) and are re-exported here for
backward compatibility.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from ...contracts.evidence import ContigEvidence
from ...contracts.painting import Painting
from ...core.errors import InvariantError
from ...core.ties import TieSettings
from ...science.painting.diagnostics import summarise
from ...store.protocol import claim, mark_complete
from ..framework import RecordKey, ResourceRequest, Task, has_matching_record
from . import records
from .compute import paint_chromosome
from .evidence_windows import WindowEvidence, _Progress, read_evidence
from .repaint_records import REFIT_REFERENCE, SCHEMA, derivation, expected, result_reader
from .tasks import build_emission_builder

if TYPE_CHECKING:
    from ...contracts.genetic_map import GeneticMapSet
    from ..configure import ResolvedConfiguration
    from ..context import StageRun

__all__ = ["REFIT_REFERENCE", "SCHEMA", "derivation", "expected", "result_reader", "run", "task"]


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
    from ..discovery import records as discovery_records
    from ..evidence import records as evidence_records
    from ..inputs.products import required_product, task_inputs
    from ..refit import records as refit_records
    from ..relatedness.working_map import working_maps
    from . import calibration_records
    from . import contamination as contamination_stage
    from .read_state import effective_painting

    reader, store = task_inputs(root)
    file = store.contig(contig)
    identity = expected(store, reader.manifest, product="refit_reference", contig=contig).identity
    refit_request = reader.request(refit_records, "refit", contig, panels=False)
    reader.require_receipt(refit_request, contig)
    complete = {
        name: identity for name in (REFIT_REFERENCE, REFIT_REFERENCE + "/summary", "identity/" + REFIT_REFERENCE)
    }
    progress = _Progress(file, identity, tag="repaint")
    with claim(file, REFIT_REFERENCE, identity, blocking=False) as needed:
        if needed:
            del cores
            refit = required_product(reader, refit_records, "refit", contig)
            fine = records.expected(store, reader.manifest, product="painting", contig=contig)
            # A23-P3: skip loading genotype_laws (~200-500 MiB) — missed_evidence never reads them.
            painted = records.load(file, fine.identity, emissions=False, genotypes=False)
            if painted is None:
                raise InvariantError("the refit painting requires the contig's painting")
            evidence_identity = evidence_records.expected(
                store, reader.manifest, product="evidence", contig=contig
            ).identity
            payload_identity = bound_payload_identity(file)
            calibration = required_product(reader, calibration_records, "calibration", None)
            base = effective_painting(resolved.parameters.painting, calibration)
            parameters = replace(base, reference_grid=True)
            genetic_map = working_maps(store, reader.manifest, maps).for_contig(contig)
            continuity = tuple(replace(outcome, accepted=False, row_maps=None) for outcome in painted.label_continuity)
            panels = refit.panels
            del refit
            # A36-10: size batches to granted team (not cores) to save 6-17 GiB/contig on concurrent lanes.
            batch = max(1, team)
            read_setup = (
                calibration_records.read_setup(store, reader.manifest, contig) if parameters.read_classes > 1 else None
            )
            copy_mass = discovery_records.copy_mass(store, reader.manifest, contig).mass

            def compute(source: ContigEvidence | WindowEvidence, corrected_rows: tuple[int, ...] = ()) -> Painting:
                nonlocal painted
                if source.payload_identity != payload_identity:
                    raise InvariantError("refit painting evidence payload binding differs")
                # 4.34 / 4.38: every GL the decode gathers passes gated conversion/misfit overrides and the
                # allele-loss channel (respecting QC-A corrected_rows)
                source = refit_records.missed_evidence(
                    store, reader.manifest, contig, source, corrected_rows=corrected_rows, painting=painted,
                )
                # A23-P3: release fine painting immediately after missed_evidence before paint_chromosome().
                painted = None
                # The redraw law is the run's reference law (the one foreign entry is unlabelled, so no law depends
                # on the refit's label order).
                cohort = calibration_records.reference_law(store, reader.manifest, contig, source.loo_frequencies)
                return paint_chromosome(
                    panels,
                    source,
                    parameters,
                    genetic_map,
                    batch_samples=batch,
                    reverse=ties.reverse,
                    # A23-S1: shared contig emission-builder wiring with fine painting.
                    emission_builder=build_emission_builder(
                        file,
                        evidence_identity,
                        cohort,
                        calibration["confidence_correlation"],
                        parameters,
                        batch=batch,
                        allele_misread=calibration["allele_misread"],
                        read_setup=read_setup,
                        corrected_rows=corrected_rows,
                        fixed_error=resolved.parameters.evidence.read_model.fixed_error,
                        label_correlation=None,
                    ),
                    progress=progress,
                    label_continuity=continuity,
                    label_errors=False,  # superseded by pair_masses since 4.36 (4.44 N-paint A9)
                    robustness_epsilon=calibration["robustness_epsilon"],
                    allele_misread=calibration["allele_misread"],
                    site_correlation=calibration["path_correlation"],
                    confidence_correlation=calibration["confidence_correlation"],
                    copy_mass=copy_mass,
                )

            _, decided = contamination_stage.decision(store, reader.manifest)
            if np.any(decided["flagged"]):
                source, corrected_rows = contamination_stage.corrected_evidence_with_rows(
                    store,
                    reader.manifest,
                    contig,
                    evidence_records.load(file, expected_identity=evidence_identity),
                    evidence_identity=evidence_identity,
                )
                result = compute(source, corrected_rows)
                del source
            else:
                with read_evidence(file, evidence_identity) as source:
                    result = compute(source)
            records.write(
                file,
                identity,
                result,
                summarise(result),
                evidence_identity=evidence_identity,
                key=REFIT_REFERENCE,
            )
    mark_complete(file, "repaint", complete)
    # A35-09: remove the ephemeral sibling .repaint.partial container once final publication succeeds.
    progress.remove()
    return {RecordKey(contig, name): identity for name in complete}


def task(key: Any, context: StageRun) -> Task:
    """Declare the second reference decode of one contig."""
    names = (REFIT_REFERENCE, REFIT_REFERENCE + "/summary", "identity/" + REFIT_REFERENCE)
    existing = has_matching_record(
        context,
        key.scope,
        REFIT_REFERENCE,
        names,
        lambda store, manifest: expected(store, manifest, product="refit_reference", contig=key.scope),
    )
    max_cores = 1 if existing else context.cores
    return Task(
        key,
        run,
        (context.root, key.scope, context.resolved, context.maps, context.ties),
        kwargs={"cores": max_cores},
        outputs=tuple(RecordKey(key.scope, name) for name in names),
        resources=ResourceRequest(1, max_cores),
        thread_argument="team",
    )
