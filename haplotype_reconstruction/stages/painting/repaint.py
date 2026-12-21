"""Reference-grid pedigree evidence on the refitted founder panel.

Fit the projected read model on the corrected observations with the fine
painting's label order fixed. Publish only the reference inputs needed for
pedigree preparation. Phase and refit continue to read the fine painting.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ...contracts.evidence import ContigEvidence
from ...contracts.payload import to_payload
from ...contracts.pedigree import ReferenceProjection
from ...core.errors import InvariantError
from ...core.ties import TieSettings
from ...engine.cpu import thread_team
from ...science.painting.read_inputs import ReadEmissionBuilder
from ...science.pedigree.prepare import ReferenceSupport
from ...science.pedigree.reference import for_pedigree
from ...store.protocol import bound_payload_identity, claim, mark_complete, publish
from ..framework import RecordKey, ResourceRequest, Task, has_matching_record, record_keys
from ..record_support import stamp_scope
from . import records
from .compute import paint_chromosome
from .evidence_windows import WindowEvidence, _Progress, read_evidence
from .repaint_records import REFIT_REFERENCE, SCHEMA, derivation, expected, result_reader
from .tasks import build_emission_builder, evidence_cache_working_set_bytes, load_calibration_scalars

if TYPE_CHECKING:
    from ...contracts.genetic_map import GeneticMapSet
    from ...store.namespace import StoreLocation
    from ..configure import ResolvedConfiguration
    from ..context import StageRun

__all__ = ["REFIT_REFERENCE", "SCHEMA", "derivation", "expected", "result_reader", "run", "task"]
_OUTPUTS = (REFIT_REFERENCE,)


def run(
    root: str,
    contig: str,
    resolved: ResolvedConfiguration,
    maps: GeneticMapSet,
    ties: TieSettings,
    *,
    team: int = 1,
) -> dict[RecordKey, str]:
    """Decode refitted classes with the same calibrated filter as fine painting."""
    from ..discovery import records as discovery_records
    from ..evidence import records as evidence_records
    from ..inputs.products import task_inputs
    from ..refit import records as refit_records
    from ..relatedness.working_map import working_map
    from . import calibration_records, contamination
    from .read_state import effective_painting

    reader, store = task_inputs(root)
    file = store.contig(contig)
    with stamp_scope():
        identity = expected(store, reader.manifest, product="refit_reference", contig=contig).identity
        refit_request = reader.request(refit_records, "refit", contig, panels=False)
        reader.require_receipt(refit_request, contig)
    progress = _Progress(file, identity, tag="repaint")

    def build() -> ReferenceProjection:
        with stamp_scope():
            _, decision = contamination.decision(store, reader.manifest)
            flagged = np.asarray(decision["flagged"], dtype=np.bool_)
            if decision.get("flag_weight") is not None:
                flagged = flagged | (np.asarray(decision["flag_weight"], dtype=np.float64) > 0.0)
            donor = bool(np.any(np.asarray(decision["donor"])[flagged] >= 0))
            # SiteMiss stores ordinary, two conversion directions, then misfit
            # weights. Only the misfit redraw needs the fine dosage distribution
            # of the other samples. Named donor correction needs it independently.
            site = refit_records.site_miss(store, reader.manifest, contig)
            misfit = site is not None and site.has_classes and bool(
                np.any(site.class_weights[:, 1 + 2 * len(site.conversion_grid):] > 0.0)
            )
            fine_request = reader.request(
                records, "painting", contig, panels=True, emissions=False, genotypes=donor or misfit,
            )
            fine = reader.require(fine_request, contig)
            fine_identity = fine_request.identity
            del fine_request
            if fine.contig != contig or fine.sample_ids != tuple(reader.manifest["sample_ids"]):
                raise InvariantError("reference decode requires matching fine painting sample and contig axes")
            panels = reader.require(replace(refit_request, painting=fine), contig).panels
            # The adapter attaches the final painted rows. Applying their permutation
            # a second time here would exchange the wrong founder trajectories.
            continuity = tuple(replace(outcome, accepted=False, row_maps=None) for outcome in fine.label_continuity)
            evidence_id = evidence_records.expected(store, reader.manifest, product="evidence", contig=contig).identity
            payload_id = bound_payload_identity(file)
            _, calibration = load_calibration_scalars(
                reader, store, read_classes=resolved.parameters.painting.read_classes
            )
            parameters = replace(effective_painting(resolved.parameters.painting, calibration), reference_grid=True)
            genetic_map = working_map(store, reader.manifest, maps, contig)
            read_setup = (
                calibration_records.read_setup(store, reader.manifest, contig) if parameters.read_classes > 1 else None
            )
            copy_mass = discovery_records.copy_mass(store, reader.manifest, contig).mass

        def decode(source: ContigEvidence | WindowEvidence, corrected_rows: tuple[int, ...] = ()) -> ReferenceProjection:
            nonlocal fine
            if source.payload_identity != payload_id or source.sample_ids != fine.sample_ids or source.contig != contig:
                raise InvariantError("refit painting evidence payload or sample axis differs")
            cw = getattr(source.likelihoods, "contamination_weights", None)
            source = refit_records.missed_evidence(
                store, reader.manifest, contig, source,
                corrected_rows=corrected_rows, contamination_weights=cw, painting=fine,
            )
            fine = None
            cohort = calibration_records.reference_law(store, reader.manifest, contig, source.loo_frequencies)
            batch = max(1, team)
            preparation = resolved.parameters.pedigree.preparation
            support = ReferenceSupport(preparation.markers_per_bin)
            builder = build_emission_builder(
                file, evidence_id, cohort, calibration["confidence_correlation"], parameters,
                batch=batch, allele_misread=calibration["allele_misread"], read_setup=read_setup,
                corrected_rows=corrected_rows, observe_reference=support.observe,
                contamination_weights=getattr(source.likelihoods, "contamination_weights", None),
                fixed_error=resolved.parameters.evidence.read_model.fixed_error,
                label_correlation=None, resident=source if isinstance(source, ContigEvidence) else None,
            )
            if isinstance(builder, ReadEmissionBuilder) and builder.adaptive_offsets:
                builder.offset_support = records.offset_support(file, fine_identity)
            painted = paint_chromosome(
                panels, source, parameters, genetic_map,
                batch_samples=batch, follow_task=True, reverse=ties.reverse,
                emission_builder=builder,
                progress=progress, label_continuity=continuity, label_errors=False, reference_only=True,
                robustness_epsilon=calibration["robustness_epsilon"], allele_misread=calibration["allele_misread"],
                site_correlation=calibration["path_correlation"],
                confidence_correlation=calibration["confidence_correlation"], copy_mass=copy_mass,
            )
            return for_pedigree(painted, source, genetic_map, preparation, support=support)

        if np.any(flagged):
            source, corrected_rows = contamination.corrected_evidence_with_rows(
                store, reader.manifest, contig,
                evidence_records.load(file, counts=parameters.read_classes > 1, expected_identity=evidence_id),
                evidence_identity=evidence_id, painting=fine,
            )
            return decode(source, corrected_rows)
        with read_evidence(file, evidence_id, coordinates=True) as source:
            return decode(source)

    with thread_team(default=team):
        with claim(file, REFIT_REFERENCE, identity, blocking=False) as needed:
            if needed:
                publish(file, REFIT_REFERENCE, identity, to_payload(build()))
                progress.remove()
    mark_complete(file, "repaint", {REFIT_REFERENCE: identity})
    if progress._owned and Path(progress.file.path).exists():
        progress.remove()
    return {RecordKey(contig, REFIT_REFERENCE): identity}


def _probe_repaint_working_set_bytes(
    root: str | StoreLocation,
    contig: str,
    manifest: Mapping[str, Any] | None,
    fallback_samples: int,
    read_classes: int,
) -> int:
    """Re-estimate fine/reference working-set bytes using picklable primitives once upstream checkpoints exist."""
    from types import SimpleNamespace

    from ...store.store import CheckpointStore
    from ..refit.records import FOUNDER_REFIT

    store = CheckpointStore(root)
    file = store.contig(contig)
    # A fresh graph binds tasks before these records exist. Match the pedigree
    # preparation floor of 2 MiB per sample for tracks and per-bin posteriors.
    if manifest is None:
        try:
            manifest = store.manifest("run")
        except Exception:
            manifest = None
    samples = manifest.get("sample_ids", ()) if isinstance(manifest, Mapping) else ()
    n_samples = len(samples) or int(fallback_samples)
    keys = ("assembly/completion", "assembly/final", records.PAINTING, FOUNDER_REFIT)
    sizes = (file.info(key) for key in keys)
    upstream = sum(int(info.decoded_bytes) for info in sizes if info is not None)
    probe_ctx = SimpleNamespace(
        root=root,
        resolved=SimpleNamespace(parameters=SimpleNamespace(painting=SimpleNamespace(read_classes=read_classes))),
    )
    cache = evidence_cache_working_set_bytes(probe_ctx, contig, existing=False)  # type: ignore[arg-type]
    return max(64 << 20, n_samples * (2 << 20), upstream) + cache


def _repaint_probe_args(context: StageRun) -> tuple[int, int]:
    fallback_samples = len(getattr(context.resolved, "sample_ids", ()))
    parameters = getattr(getattr(context, "resolved", None), "parameters", None)
    painting = getattr(parameters, "painting", None)
    read_classes = int(getattr(painting, "read_classes", 1))
    return fallback_samples, read_classes


def _working_set_bytes(context: StageRun, contig: str) -> int:
    """Reserve the fine/reference inputs and evidence cache before the pilot's dynamic memory lease."""
    fallback_samples, read_classes = _repaint_probe_args(context)
    return _probe_repaint_working_set_bytes(context.root, contig, context.manifest, fallback_samples, read_classes)


def task(key: Any, context: StageRun) -> Task:
    """Declare a resumable reference-grid decode under the current contig CPU grant."""
    existing = has_matching_record(
        context, key.scope, REFIT_REFERENCE, _OUTPUTS,
        lambda store, manifest: expected(store, manifest, product="refit_reference", contig=key.scope),
    )
    max_cores = 1 if existing else max(1, int(context.cores))
    fallback_samples, read_classes = _repaint_probe_args(context)
    return Task(
        key, run, (context.root, key.scope, context.resolved, context.maps, context.ties),
        outputs=record_keys(key.scope, _OUTPUTS),
        resources=ResourceRequest(
            1,
            max_cores,
            working_set_bytes=0
            if existing
            else _probe_repaint_working_set_bytes(
                context.root, key.scope, context.manifest, fallback_samples, read_classes
            ),
        ),
        working_set_probe=None
        if existing
        else partial(
            _probe_repaint_working_set_bytes,
            context.root,
            key.scope,
            context.manifest,
            fallback_samples,
            read_classes,
        ),
        thread_argument="team",
    )
