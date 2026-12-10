"""Score requested exclusion dyads once per configured contig (PS20–PS22).

Request order is authoritative: target prefix and guard-only suffix are retained.
Each contig's fixed weight in the genome e-value (DESIGN_417 D9: its configured working-map Morgans over the
run's) is passed to its certificate and bound in its identity, including when only one contig is executed in a
stage cut. Empty requests and contigs without material schedule no task.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from typing import Any

import numpy as np

from ...contracts.evidence import ContigEvidence
from ...contracts.likelihoods import gather_likelihoods
from ...contracts.observations import dense_observed
from ...contracts.payload import from_payload, to_payload
from ...contracts.pedigree import ExclusionEvidence
from ...contracts.roles import require_schema
from ...core.concurrency import threaded_each
from ...core.digest import array_digest
from ...core.errors import InputError, InvariantError
from ...engine.cpu import claim_threads, thread_team
from ...science.pedigree import exclusion_bound
from ...science.pedigree.exclusion_parameters import ExclusionParameters
from ...store.container import CheckpointFile
from ...store.identity import code_dependency_identity
from ...store.namespace import StoreLocation
from ...store.protocol import Derivation, NumericalPolicy
from ..evidence import records as evidence_records
from ..framework import RecordKey, ResourceRequest, Task, TaskKey, load_product, publish_product
from ..painting import read_library_records

KEY = "pedigree/exclusion"


def sharing_samples(store, manifest, evidence_ids, read_libraries) -> tuple[bool, ...]:
    """Samples in any fitted library on the analysed contigs, using painting's published leaves."""
    by_contig = {}
    for row in read_libraries:
        by_contig.setdefault(row["contig"], []).append(row)
    sample_count = len(manifest["sample_ids"])
    mixed = []
    for contig, identity in evidence_ids:
        rows = by_contig.get(contig, ())
        fitted = [row["status"] == "fitted" for row in rows]
        if fitted and all(fitted):
            return (True,) * sample_count
        if any(fitted):
            mixed.append((contig, identity, sorted(rows, key=lambda row: row["library"])))
    if not mixed:
        return ()

    parameters = read_library_records.read_state_parameters(manifest)

    def recover(item):
        contig, identity, rows = item
        arrays = evidence_records.load_arrays(store.contig(contig), ("counts", "positions"),
                                             expected_identity=identity)
        groups = read_library_records.published_groups(
            arrays["counts"].sum(axis=2, dtype=np.float64), arrays["positions"],
            [row["samples"] for row in rows], parameters,
        )
        return [sample for row, group in zip(rows, groups, strict=True)
                if row["status"] == "fitted" for sample in group]

    sharing = np.zeros(sample_count, dtype=np.bool_)
    for samples in threaded_each(recover, mixed):
        sharing[samples] = True
    return tuple(sharing.tolist())


class ExclusionAdapter:
    """Persist the scalar endpoints, contig weight and dyad certification eligibility."""

    schema = 4

    def encode(self, value: ExclusionEvidence) -> Mapping[str, Any]:
        if value.log_e_upper is None or value.certifiable is None:
            raise InvariantError("exclusion publication requires upper endpoints and certification eligibility")
        return {"schema": self.schema, **to_payload(value)}

    def decode(self, payload: Mapping[str, Any]) -> ExclusionEvidence:
        require_schema(payload, self.schema)
        names = {f.name for f in fields(ExclusionEvidence)}
        result = from_payload(ExclusionEvidence, {k: v for k, v in payload.items() if k != "schema" or k in names})
        if result.log_e_upper is None or result.certifiable is None:
            raise InvariantError("exclusion record lacks upper endpoints or certification eligibility")
        return result


def derivation(
    parameters: ExclusionParameters,
    evidence_identity: str,
    dyads: np.ndarray,
    sample_ids: tuple[str, ...],
    configured_contigs: tuple[str, ...],
    log_weight: float,
    *,
    numerical_policy: NumericalPolicy | None = None,
    sample_rates: tuple[float, ...] = (),
    sample_rate_profile: tuple[tuple[float, float], ...] = (),
    allele_misread: float = 0.0,
    rate_at_top: tuple[bool, ...] = (),
    sharing: tuple[bool, ...] = (),
    contamination: str = "",
    prepared: str = "",
) -> str:
    """Bind full evidence, ordered dyads, the configured contig axis, this contig's log weight, the samples, their
    per-sample outlier rates and likelihood ranges (4.22 A11), the samples with high or unresolved rates, the samples in fitted sharing libraries (both withhold certification) and the run's
    contamination decision (4.22 QC A: flagged libraries are read on corrected likelihoods)."""
    return Derivation(
        code_dependency_identity((__name__,)),
        dict(exclusion=parameters, model=exclusion_bound.MODEL, samples=sample_ids, contigs=configured_contigs,
             log_weight=float(log_weight), allele_misread=allele_misread, sample_rates=tuple(float(x) for x in sample_rates),
             sample_rate_profile=sample_rate_profile, rate_at_top=tuple(bool(x) for x in rate_at_top), sharing=sharing),
        numerical_policy or NumericalPolicy.current(),
        dict(evidence=evidence_identity, dyads=array_digest(dyads), contamination=contamination, prepared=prepared),
    ).identity


def run(
    contig: str,
    evidence: ContigEvidence,
    dyads: np.ndarray,
    parameters: ExclusionParameters,
    log_weight: float,
    sample_count: int,
    *,
    threads: int = 1,
    file: CheckpointFile | None = None,
    identity: str | None = None,
    sample_rates: tuple[float, ...] = (),
    sample_rate_profile: tuple[tuple[float, float], ...] = (),
    allele_misread: float = 0.0,
    rate_at_top: tuple[bool, ...] = (),
    sharing: tuple[bool, ...] = (),
    cohort=None,
) -> ExclusionEvidence:
    """Return scalar scores and certification eligibility in request order. ``sample_rates``: every sample's outlier
    rate (4.22 A11). Eligible dyads use ``sample_rate_profile`` for the score. The flags in ``rate_at_top`` and
    ``sharing`` retain a working score and withhold certification."""
    if (file is None) != (identity is None):
        raise InputError("publication requires both file and identity")
    if len(sample_rates) != sample_count:
        raise InputError("exclusion requires one outlier rate per sample")
    from ...science.shared.cohort import PaintingCohort, gather_laws
    from ...science.shared.observation import background_likelihoods

    cohort = evidence.loo_frequencies if cohort is None else cohort
    rows = np.ascontiguousarray(dyads, dtype=np.int64)
    if rows.ndim != 2 or rows.shape[1] != 2:
        raise InputError("exclusion dyads must have shape [D,2]")
    adapter = ExclusionAdapter()
    if file is not None:
        assert identity is not None
        previous = load_product(file, KEY, identity, adapter)
        if previous is not None:
            return previous
    certifiable = np.ones(len(rows), dtype=np.bool_)
    for flags in (sharing, rate_at_top):  # a fitted sharing library or an unresolved (top-of-grid) rate: withheld
        if flags:
            flagged = np.asarray(flags, dtype=np.bool_)
            certifiable &= ~(flagged[rows[:, 0]] | flagged[rows[:, 1]])
    predictions = None
    if isinstance(cohort, PaintingCohort):
        if sample_count > 2 and cohort.predictions:
            columns = np.full(evidence.n_sites, -1, dtype=np.int64)
            start = 0
            for piece in cohort.predictions:
                stop = start + len(piece.sites)
                columns[piece.sites] = np.arange(start, stop)
                start = stop
            if len(cohort.predictions) == 1:
                (piece,) = cohort.predictions
                own, sums = piece.own, piece.sums
            else:
                own = np.concatenate([piece.own for piece in cohort.predictions], axis=1)
                sums = np.concatenate([piece.sums for piece in cohort.predictions], axis=0)
            predictions = (columns, np.require(own, dtype=np.float32, requirements=("C", "W")),
                           np.require(sums, dtype=np.float64, requirements=("C", "W")))
        cohort = cohort.evidence
    with thread_team(default=threads):
        gl = gather_likelihoods(evidence.likelihoods, slice(None))
        columns = np.arange(evidence.n_sites, dtype=np.int64)
        background = np.empty(gl.shape[:2], dtype=np.float64)
        def project(start):
            stop = min(start + 4096, evidence.n_sites)
            background[:, start:stop] = background_likelihoods(
                gl[:, start:stop], gather_laws(cohort, columns[start:stop]),
            )

        threaded_each(project, range(0, evidence.n_sites, 4096))
        product, _ = exclusion_bound.score_contig(
            contig,
            gl,
            dense_observed(evidence.observed),
            evidence.positions,
            rows,
            parameters,
            log_weight,
            sample_count,
            claim_threads,  # the science's kernel boundaries re-read this task's share
            background=background,
            sample_rates=np.asarray(sample_rates, dtype=np.float64), allele_misread=allele_misread,
            sample_rate_profile=sample_rate_profile, certifiable=certifiable, painting_predictions=predictions,
        )
    if file is not None:
        assert identity is not None
        publish_product(file, KEY, identity, product, adapter)
    return adapter.decode(adapter.encode(product))


def run_stored(
    contig: str, source: CheckpointFile, evidence_identity: str, dyads: np.ndarray,
    parameters: ExclusionParameters, log_weight: float, sample_count: int, *,
    threads: int = 1, file: CheckpointFile | None = None, identity: str | None = None,
    sample_rates: tuple[float, ...] = (),
    sample_rate_profile: tuple[tuple[float, float], ...] = (),
    allele_misread: float = 0.0, rate_at_top: tuple[bool, ...] = (), sharing: tuple[bool, ...] = (),
    correction: tuple[str | StoreLocation, Mapping[str, Any]] | None = None,
) -> ExclusionEvidence:
    """Read the scalar likelihoods and observations for the requested contig; ``correction`` (root, manifest): the
    flagged libraries read on contamination-corrected likelihoods (4.22 QC A)."""
    if (file is None) != (identity is None):
        raise InputError("publication requires both file and identity")
    if file is not None and identity is not None:
        previous = load_product(file, KEY, identity, ExclusionAdapter())
        if previous is not None:
            return previous
    evidence = evidence_records.load_dense(source, expected_identity=evidence_identity)
    cohort = None
    if correction is not None:
        from ...science.shared.cohort import painting_cohort
        from ...store.store import CheckpointStore
        from ..painting import contamination as contamination_stage
        from ..painting import records as painting_records, repaint

        root, manifest = correction
        store = CheckpointStore(root)
        evidence, corrected_rows = contamination_stage.corrected_evidence_with_rows(
            store, manifest, contig, evidence, evidence_identity=evidence_identity
        )
        request = repaint.result_reader(store, manifest, product="refit_reference", contig=contig, emissions=False)
        if request is not None:
            painting = painting_records.load(source, request.identity, emissions=False, key=request.key)
            cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
        # 4.34 / 4.38: the observation law from the refit on (gated conversion/misfit overrides + allele-loss channel)
        from ..refit import records as refit_records

        evidence = refit_records.missed_evidence(store, manifest, contig, evidence, corrected_rows=corrected_rows)
    return run(contig, evidence, dyads, parameters, log_weight, sample_count, threads=threads, file=file,
               identity=identity, sample_rates=sample_rates, sample_rate_profile=sample_rate_profile,
               allele_misread=allele_misread, rate_at_top=rate_at_top, sharing=sharing, cohort=cohort)


def task(
    contig: str,
    evidence: ContigEvidence,
    dyads: np.ndarray,
    parameters: ExclusionParameters,
    log_weight: float,
    sample_count: int,
    *,
    file: CheckpointFile | None = None,
    identity: str | None = None,
    cores: int = 1,
    depends_on: tuple[TaskKey, ...] = (),
    sample_rates: tuple[float, ...] = (),
    sample_rate_profile: tuple[tuple[float, float], ...] = (),
    allele_misread: float = 0.0,
    rate_at_top: tuple[bool, ...] = (),
    sharing: tuple[bool, ...] = (),
) -> Task:
    """Declare a requested contig; callers omit this task when D is zero."""
    if not len(dyads):
        raise InputError("an empty exclusion request schedules no contig task")
    return Task(
        TaskKey("pedigree", "exclusion", contig),
        run,
        args=(contig, evidence, dyads, parameters, log_weight, sample_count),
        kwargs=dict(file=file, identity=identity, sample_rates=tuple(sample_rates), sample_rate_profile=sample_rate_profile,
                    allele_misread=allele_misread, rate_at_top=tuple(rate_at_top), sharing=sharing),
        depends_on=depends_on,
        inputs=(RecordKey(contig, "evidence"),),
        outputs=(RecordKey(contig, KEY),),
        resources=ResourceRequest(max_cores=cores),
        affinity=contig,
        thread_argument="threads",
    )
