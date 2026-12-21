"""Run one contig's painting, with sequential components and whole-bin windows.

The engine owns the team and scheduling. Storage windows and cache sizes affect
cost only; evidence includes every sample. A completed product resumes as a unit;
partial model, continuity and sample-block publications resume within the stage.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

from ...contracts.evidence import ContigEvidence
from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.painting import Painting
from ...contracts.panels import materialise_released
from ...contracts.payload import to_payload
from ...core.errors import InvariantError, SettingsError
from ...core.ties import TieCensus, TieSettings
from ...science.painting.diagnostics import ModelTrajectory, PaintingDiagnostics, summarise
from ...science.painting.fidelity import ChainModel
from ...science.painting.parameters import EMISSION_CACHE_MAX_BYTES, PaintingParameters
from ...science.painting.read_inputs import ReadEmissionBuilder
from ...store.container import CheckpointFile
from ...store.protocol import mark_complete, publish
from ..context import StageRun
from ..framework import (
    RecordKey,
    ResourceRequest,
    Task,
    claim_or_load,
    has_matching_record,
    read_matching_header,
    record_keys,
)
from ..inputs.products import required_product, task_inputs
from ..record_support import stamp_scope
from . import records
from .compute import paint_chromosome
from .evidence_windows import (
    WindowEvidence,
    _at_batch_boundary,
    _Progress,
    read_evidence,
    windowed_emissions,
)
from .read_state import stage_builder

if TYPE_CHECKING:
    import numpy as np

    from ...contracts.genetic_map import GeneticMapSet
    from ..configure import ResolvedConfiguration

_DEFAULT_TIES = TieSettings()
_OUTPUTS = (records.PAINTING, records.SUMMARY, records.IDENTITY)
_CALIBRATION_SCALAR_FIELDS = (
    "robustness_epsilon",
    "allele_misread",
    "path_correlation",
    "confidence_correlation",
)

__all__ = [
    "WindowEvidence",
    "windowed_emissions",
    "read_evidence",
    "load_calibration_scalars",
    "build_emission_builder",
    "run_contig",
    "task",
]


def load_calibration_scalars(reader: Any, store: Any, *, read_classes: int) -> tuple[Any, Mapping[str, Any]]:
    """Read only the scalar calibration fields painting needs (without decoding sample_rates/divisor_contigs)."""
    from . import calibration_records

    request = reader.request(calibration_records, "calibration", None)
    if request is None:
        raise SettingsError("None: required publication is missing")
    fields = _CALIBRATION_SCALAR_FIELDS + (("read_detection",) if read_classes > 1 else ())
    payload = read_matching_header(store.run, request.key, request.identity, fields, schemas=request.schema)
    if payload is None:
        raise SettingsError("None: required publication is missing")
    return request, payload


def build_emission_builder(
    file: CheckpointFile,
    evidence_identity: str,
    cohort: Any,
    confidence_correlation: float | None,
    parameters: PaintingParameters,
    *,
    batch: int,
    allele_misread: float = 0.0,
    read_setup: Any = None,
    corrected_rows: tuple[int, ...] = (),
    contamination_weights: np.ndarray | None = None,
    fixed_error: float | None = None,
    label_correlation: float | None = None,
    resident: ContigEvidence | None = None,
    observe_reference: Callable | None = None,
) -> Callable[..., Any]:
    """Build read inputs for either painting grid. The component supplies its pilot map and initial copying mass."""
    base = partial(
        _at_batch_boundary,
        partial(windowed_emissions, sample_tile=batch, cohort=cohort, allele_misread=allele_misread,
                observe_reference=observe_reference),
        batch,
    )
    return stage_builder(
        base,
        file,
        evidence_identity,
        cohort,
        confidence_correlation,
        parameters,
        unit_batches=True,
        label_correlation=label_correlation,
        read_setup=read_setup,
        corrected_rows=corrected_rows,
        contamination_weights=contamination_weights,
        allele_misread=allele_misread,
        fixed_error=fixed_error,
        resident=(resident.counts, resident.positions) if resident is not None and resident.counts is not None else None,
    )


def run_contig(
    file: CheckpointFile,
    expected: str,
    assembly: records.Assembly,
    genetic_map: ChromosomeGeneticMap,
    parameters: PaintingParameters,
    *,
    evidence_identity: str,
    payload_identity: str,
    robustness_epsilon: float,
    allele_misread: float = 0.0,
    site_correlation: float,
    confidence_correlation: float | None = None,
    evidence: ContigEvidence | None = None,
    ties: TieSettings = _DEFAULT_TIES,
    threads: int = 1,
    max_threads: int | None = None,
    batch_samples: int | None = None,
    emission_cache_bytes: int = EMISSION_CACHE_MAX_BYTES,
    census: bool = False,
    read_setup: Any = None,
    reference_law: Callable | None = None,
    copy_mass: float,
    fixed_error: float | None = None,
) -> Painting:
    """Resume or execute model -> continuity -> decode -> release; publish product last. ``reference_law`` maps the
    evidence law to the redraw law the painting's emissions read. ``copy_mass``: the contig's estimate of the
    unexplained copy's mass (stages.discovery.records.copy_mass)."""
    del max_threads
    complete = {name: expected for name in _OUTPUTS}
    progress = _Progress(file, expected, tag="painting")

    def emission_builder(source: ContigEvidence | WindowEvidence, batch: int) -> Callable[..., Any]:
        cohort = source.loo_frequencies if reference_law is None else reference_law(source.loo_frequencies)
        return build_emission_builder(
            file, evidence_identity, cohort, confidence_correlation, parameters,
            batch=batch, allele_misread=allele_misread, read_setup=read_setup, fixed_error=fixed_error,
            contamination_weights=getattr(source.likelihoods, "contamination_weights", None),
            resident=source if isinstance(source, ContigEvidence) else None,
        )

    def _finish() -> None:
        mark_complete(file, "painting", complete)
        # A35-09: remove the ephemeral sibling .partial progress container once final publication succeeds.
        if progress._owned and os.path.exists(progress.file.path):
            progress.remove()

    def _load() -> Painting:
        result = records.load(file, expected, assembly=assembly)
        if result is None:
            raise InvariantError("painting claim completed without product")
        _finish()
        return result

    def _compute() -> Painting:
        trajectories: list[ModelTrajectory] = []
        events: list[TieCensus] = []
        offset_support: dict[tuple[int, int], np.ndarray] = {}

        def census_sink(event: TieCensus) -> None:
            if census:
                events.append(event)
            if ties.census is not None:
                ties.census(event)

        def model_sink(component: int, model: ChainModel | None) -> None:
            trajectories.append(ModelTrajectory(component, () if model is None else model.trajectory))

        def compute(source: ContigEvidence | WindowEvidence) -> Painting:
            if source.payload_identity != payload_identity:
                raise InvariantError("painting evidence payload binding differs")
            # A36-10: size batches to the granted thread team (not max_threads/cores) so 2+ concurrent
            # contig lanes do not double per-contig batch RAM (+6-17 GiB/contig) for zero speedup.
            batch = max(1, threads if batch_samples is None else batch_samples)
            builder = emission_builder(source, batch)
            if isinstance(builder, ReadEmissionBuilder) and builder.adaptive_offsets:
                builder.offset_support = offset_support
                builder.offset_cache_bytes = records.OFFSET_CACHE_BYTES
            return paint_chromosome(
                materialise_released(assembly[1], assembly[0]),
                source, parameters, genetic_map,
                batch_samples=batch, follow_task=batch_samples is None,
                reverse=ties.reverse, emission_cache_bytes=emission_cache_bytes,
                model_sink=model_sink, census_sink=census_sink if census or ties.census is not None else None,
                emission_builder=builder, progress=progress,
                robustness_epsilon=robustness_epsilon, allele_misread=allele_misread,
                site_correlation=site_correlation, confidence_correlation=confidence_correlation,
                copy_mass=copy_mass,
            )

        wall, cpu = time.perf_counter(), time.process_time()
        if evidence is None:
            with read_evidence(file, evidence_identity) as source:
                result = compute(source)
        else:
            result = compute(evidence)
        diagnostics = to_payload(PaintingDiagnostics(trajectories=tuple(trajectories), census=tuple(events)))
        diagnostics.update(wall_seconds=time.perf_counter() - wall, cpu_seconds=time.process_time() - cpu)
        publish(file, records.DIAGNOSTICS, expected, diagnostics)
        records.write(file, expected, result, summarise(result), evidence_identity=evidence_identity,
                      offset_support=offset_support)
        _finish()
        return result

    return claim_or_load(file, records.PAINTING, expected, load=_load, compute=_compute)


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
    """Bind assembly's checked final assembly to painting's window-capable contig action."""
    from ...store.protocol import bound_payload_identity
    from ..assembly import records as assembly_records
    from ..discovery import records as discovery_records
    from ..evidence import records as evidence_records
    from ..relatedness.working_map import working_map
    from . import calibration_records
    from .read_state import effective_painting

    reader, store = task_inputs(root)
    with stamp_scope():
        assembly = required_product(reader, assembly_records, "assembly", contig)
        evidence_id = evidence_records.expected(store, reader.manifest, product="evidence", contig=contig).identity
        file = store.contig(contig)
        payload = bound_payload_identity(file)
        cal_request, calibration = load_calibration_scalars(
            reader, store, read_classes=resolved.parameters.painting.read_classes
        )
        expected = records.expected(
            store, reader.manifest, product="painting", contig=contig, calibration_identity=cal_request.identity
        ).identity
        # The painting carries the calibrated route so its consumers take the same route.
        parameters = effective_painting(resolved.parameters.painting, calibration)
        read_setup = (
            calibration_records.read_setup(store, reader.manifest, contig) if parameters.read_classes > 1 else None
        )
        genetic_map = working_map(store, reader.manifest, maps, contig)
        copy_mass = discovery_records.copy_mass(store, reader.manifest, contig).mass
    run_contig(
        file,
        expected,
        (assembly.prepared, assembly.components),
        genetic_map,
        parameters,
        evidence_identity=evidence_id,
        payload_identity=payload,
        robustness_epsilon=calibration["robustness_epsilon"],
        allele_misread=calibration["allele_misread"],
        site_correlation=calibration["path_correlation"],
        confidence_correlation=calibration["confidence_correlation"],
        ties=ties,
        threads=team,
        max_threads=cores,
        census=ties.census is not None,
        read_setup=read_setup,
        reference_law=lambda evidence: calibration_records.reference_law(store, reader.manifest, contig, evidence),
        copy_mass=copy_mass,
        fixed_error=resolved.parameters.evidence.read_model.fixed_error,
    )
    return {RecordKey(contig, key): expected for key in _OUTPUTS}


# Paired read_evidence opens GL_WINDOWS (6 arrays) + observed_dense = up to 7 distinct ArrayReader groups.
_EVIDENCE_WINDOW_GROUPS = 7


def evidence_cache_working_set_bytes(context: StageRun, contig: str, *, existing: bool) -> int:
    """Reserve evidence readers and optional depth support for painting and repaint."""
    if existing:
        return 0
    from ...store import slices as store_slices
    from ...store.store import CheckpointStore

    ceiling = min(_EVIDENCE_WINDOW_GROUPS, int(store_slices._MAX_CACHE_GROUPS)) * int(store_slices.CACHE_BYTES)
    parameters = getattr(getattr(context, "resolved", None), "parameters", None)
    painting = getattr(parameters, "painting", None)
    offsets = records.OFFSET_WORKING_SET_BYTES if getattr(painting, "read_classes", 1) > 1 else 0
    root = getattr(context, "root", None)
    if root is not None and os.path.isdir(root):
        info = CheckpointStore(root).contig(contig).info("evidence")
        if info is not None and int(info.decoded_bytes) > 0:
            # Disjoint spans store at most one byte per sample-site cell. Even the
            # most compact evidence representation stores at least one code per cell.
            decoded = int(info.decoded_bytes)
            return min(ceiling, decoded) + min(3 * decoded, offsets)
    return ceiling + offsets


def task(key: Any, context: StageRun) -> Task:
    """Declare painting's production window-capable contig action."""
    existing = has_matching_record(
        context, key.scope, records.PAINTING, _OUTPUTS,
        lambda store, manifest: records.expected(store, manifest, product="painting", contig=key.scope),
    )
    max_cores = 1 if existing else max(1, int(context.cores))
    return Task(
        key, run, (context.root, key.scope, context.resolved, context.maps, context.ties),
        kwargs={"cores": max_cores}, outputs=record_keys(key.scope, _OUTPUTS),
        resources=ResourceRequest(
            1, max_cores, working_set_bytes=evidence_cache_working_set_bytes(context, key.scope, existing=existing)
        ),
        thread_argument="team",
    )
