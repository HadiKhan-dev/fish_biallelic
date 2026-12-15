"""Run one contig's painting, with sequential components and whole-bin windows.

The engine owns the team and scheduling. Storage windows and cache sizes affect
cost only; evidence includes every sample. A completed product resumes as a unit;
partial model, continuity and sample-block publications resume within the stage.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

from ...contracts.evidence import ContigEvidence
from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.painting import Painting
from ...contracts.panels import materialise_released
from ...contracts.payload import to_payload
from ...core.errors import InvariantError
from ...core.ties import TieCensus, TieSettings
from ...science.painting.diagnostics import ModelTrajectory, PaintingDiagnostics, summarise
from ...science.painting.fidelity import ChainModel
from ...science.painting.parameters import EMISSION_CACHE_MAX_BYTES, PaintingParameters
from ...store.container import CheckpointFile
from ...store.protocol import claim, mark_complete, publish
from ..context import StageRun
from ..framework import RecordKey, ResourceRequest, Task, has_matching_record
from ..inputs.products import required_product, task_inputs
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
    from ...contracts.genetic_map import GeneticMapSet
    from ..configure import ResolvedConfiguration

_DEFAULT_TIES = TieSettings()

__all__ = [
    "WindowEvidence",
    "windowed_emissions",
    "read_evidence",
    "build_emission_builder",
    "run_contig",
    "task",
]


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
    fixed_error: float | None = None,
    label_correlation: float | None = None,
) -> Callable[..., Any]:
    """Shared contig emission-builder wiring used by both fine painting and reference-grid repaint (A23-S1)."""
    base = partial(
        _at_batch_boundary,
        partial(windowed_emissions, sample_tile=batch, cohort=cohort, allele_misread=allele_misread),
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
        allele_misread=allele_misread,
        fixed_error=fixed_error,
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
    complete = {records.PAINTING: expected, records.SUMMARY: expected, records.IDENTITY: expected}
    progress = _Progress(file, expected, tag="painting")

    def emission_builder(source: ContigEvidence | WindowEvidence, batch: int) -> Callable[..., Any]:
        cohort = source.loo_frequencies if reference_law is None else reference_law(source.loo_frequencies)
        return build_emission_builder(
            file,
            evidence_identity,
            cohort,
            confidence_correlation,
            parameters,
            batch=batch,
            allele_misread=allele_misread,
            read_setup=read_setup,
            fixed_error=fixed_error,
        )

    with claim(file, records.PAINTING, expected, blocking=False) as needed:
        if not needed:
            result = records.load(file, expected, assembly=assembly)
            if result is None:
                raise InvariantError("painting claim completed without product")
        else:
            trajectories: list[ModelTrajectory] = []
            events: list[TieCensus] = []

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
                return paint_chromosome(
                    materialise_released(assembly[1], assembly[0]),
                    source,
                    parameters,
                    genetic_map,
                    batch_samples=batch,
                    reverse=ties.reverse,
                    emission_cache_bytes=emission_cache_bytes,
                    model_sink=model_sink,
                    census_sink=census_sink if census or ties.census is not None else None,
                    emission_builder=emission_builder(source, batch),
                    progress=progress,
                    robustness_epsilon=robustness_epsilon,
                    allele_misread=allele_misread,
                    site_correlation=site_correlation,
                    confidence_correlation=confidence_correlation,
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
            records.write(file, expected, result, summarise(result), evidence_identity=evidence_identity)
        mark_complete(file, "painting", complete)
        # A35-09: remove the ephemeral sibling .partial progress container once final publication succeeds.
        progress.remove()
        return result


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
    from ..relatedness.working_map import working_maps
    from . import calibration_records
    from .read_state import effective_painting

    reader, store = task_inputs(root)
    assembly = required_product(reader, assembly_records, "assembly", contig)
    evidence_id = evidence_records.expected(store, reader.manifest, product="evidence", contig=contig).identity
    file = store.contig(contig)
    payload = bound_payload_identity(file)
    calibration = required_product(reader, calibration_records, "calibration", None)
    expected = records.expected(store, reader.manifest, product="painting", contig=contig).identity
    # The painting carries the calibrated route so its consumers take the same route.
    parameters = effective_painting(resolved.parameters.painting, calibration)
    read_setup = calibration_records.read_setup(store, reader.manifest, contig) if parameters.read_classes > 1 else None
    run_contig(
        file,
        expected,
        (assembly.prepared, assembly.components),
        working_maps(store, reader.manifest, maps).for_contig(contig),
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
        copy_mass=discovery_records.copy_mass(store, reader.manifest, contig).mass,
        fixed_error=resolved.parameters.evidence.read_model.fixed_error,
    )
    return {
        RecordKey(contig, key): expected
        for key in (records.PAINTING, records.SUMMARY, records.IDENTITY)
    }


def task(key: Any, context: StageRun) -> Task:
    """Declare painting's production window-capable contig action."""
    outputs = (records.PAINTING, records.SUMMARY, records.IDENTITY)
    existing = has_matching_record(
        context,
        key.scope,
        records.PAINTING,
        outputs,
        lambda store, manifest: records.expected(store, manifest, product="painting", contig=key.scope),
    )
    max_cores = 1 if existing else context.cores
    return Task(
        key,
        run,
        (context.root, key.scope, context.resolved, context.maps, context.ties),
        kwargs={"cores": max_cores},
        outputs=tuple(RecordKey(key.scope, name) for name in outputs),
        resources=ResourceRequest(1, max_cores),
        thread_argument="team",
    )
