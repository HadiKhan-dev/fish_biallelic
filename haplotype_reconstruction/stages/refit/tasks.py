"""Execute independent contig refits and publish complete identity-bound products.

The engine owns the team; science sees immutable painting and founder-view evidence.
The per-site driver preserves sample order and its three scientific sweeps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..configure import ResolvedConfiguration

from dataclasses import replace
import time

import numpy as np

from ...contracts.evidence import ContigEvidence
from ...contracts.painting import Painting
from ...contracts.refit import FounderRefit
from ...contracts.roles import require_schema
from ...core.errors import InvariantError
from ...core.ties import TieSettings
from ...science.refit.parameters import RefitParameters
from ...science.refit.refit import AcceptancePriors
from ...science.refit.run import chromosome_histogram, refit_chromosome, run_priors, summary
from ...store.container import CheckpointFile
from ...store.protocol import claim, mark_complete, publish, read_items
from ...store.store import CheckpointStore
from ..framework import RecordKey, ResourceRequest, Task
from . import records

_DEFAULT_TIES = TieSettings()

__all__ = ["run_contig", "task", "histogram_task", "priors_task", "miss_profile_task", "miss_fit_task"]


def run_contig(
    file: CheckpointFile,
    expected: str,
    painting: Painting,
    evidence: ContigEvidence,
    parameters: RefitParameters,
    *,
    payload_identity: str,
    painting_identity: str | None = None,
    evidence_identity: str | None = None,
    ties: TieSettings = _DEFAULT_TIES,
    threads: int = 1,
    priors: AcceptancePriors | None = None,
    emission_cohort=None,
    site_miss=None,
    read_model=None,
    corrected_rows: tuple[int, ...] = (),
) -> FounderRefit:
    """Resume or refit; reject mismatched payload/sample axes before any science. ``priors``: the run's class
    priors (record founder_refit/priors); None only for a one-contig call outside the graph. ``emission_cohort``:
    the redraw law of the painting's emissions (the calibration's reference law), read by the held-out carrier
    weights (FR08). ``site_miss``: the contig's site allele-loss rates (record founder_refit/miss_fit, FR09; None: m = 0
    everywhere). ``read_model`` and ``corrected_rows`` supply the deployed library read model and QC-A flagged sample
    indices for the per-founder read-yield channel (FR10); when ``read_model`` or ``evidence.counts`` is None, FR10 is
    skipped cleanly."""
    if painting_identity is not None or evidence_identity is not None:
        if painting_identity is None or evidence_identity is None:
            raise InvariantError("refit needs both painting and evidence source identities")
        from ..painting.records import require_evidence_binding

        require_evidence_binding(file, painting_identity, evidence_identity)
    if evidence.payload_identity != payload_identity:
        raise InvariantError("refit evidence payload binding differs")
    if painting.contig != evidence.contig or painting.sample_ids != tuple(evidence.sample_ids):
        raise InvariantError("refit painting/evidence contig or sample axes differ")
    with claim(file, records.FOUNDER_REFIT, expected, blocking=False) as needed:
        if not needed:
            result = records.load(file, expected, painting=painting)
            if result is None:
                raise InvariantError("completed refit claim has no product")
        else:
            wall, cpu = time.perf_counter(), time.process_time()
            result = refit_chromosome(
                painting,
                evidence,
                parameters,
                reverse=ties.reverse,
                priors=priors,
                emission_cohort=emission_cohort,
                site_miss=site_miss,
                read_model=read_model,
                corrected_rows=corrected_rows,
            )
            publish(
                file,
                "founder_refit/diagnostics",
                expected,
                dict(
                    schema=1,
                    wall_seconds=time.perf_counter() - wall,
                    cpu_seconds=time.process_time() - cpu,
                    threads=threads,
                ),
            )
            records.write(file, expected, result, summary(result))
        mark_complete(
            file,
            "founder_refit",
            {records.FOUNDER_REFIT: expected, records.SUMMARY: expected, records.IDENTITY: expected},
        )
        return result


from ..inputs.products import task_inputs, required_product
from ..context import StageRun


def run(
    root: str, contig: str, resolved: ResolvedConfiguration, ties: TieSettings, *, team: int = 1
) -> str:
    """Pass the checked immutable painting and evidence to founder refit's one contig action."""
    from ..painting import records as painting_records
    from ..refit.tasks import run_contig
    from ..refit import records

    from ...store.protocol import resume

    reader, store = task_inputs(root)
    file = store.contig(contig)
    expected = records.expected(store, reader.manifest, product="refit", contig=contig).identity
    request = records.expected(store, reader.manifest, product="priors")
    saved = resume(store.run, request.key, request.identity)
    if saved is None:
        raise InvariantError("founder refit requires the run's class priors")
    existing = read_items(file, records.FOUNDER_REFIT, expected, ("schema",))
    if existing is not None:
        require_schema(existing.payload, records.SCHEMA)
        mark_complete(file, "founder_refit", {name: expected for name in (
            records.FOUNDER_REFIT, records.SUMMARY, records.IDENTITY
        )})
        return expected
    painting = required_product(reader, painting_records, "painting", contig)
    from ..evidence import records as evidence_records
    from ..painting import calibration_records, contamination_records

    evidence_request = reader.request(evidence_records, "evidence", contig)
    reader.require_receipt(evidence_request, contig)
    evidence = evidence_records.load(file, counts=True, expected_identity=evidence_request.identity)
    read_model = _read_model(reader, reader.manifest, contig, len(evidence.sample_ids))
    _, contamination = contamination_records.decision(store, reader.manifest)
    corrected_rows = tuple(int(i) for i in np.flatnonzero(np.asarray(contamination["flagged"], dtype=bool)))

    site = records.site_miss(store, reader.manifest, contig)
    overrides = records.site_class_overrides(
        store, reader.manifest, contig, evidence, site, painting=painting, read_model=read_model,
    )
    if overrides is not None:
        site = replace(site, override_sites=overrides[0], override_gl=overrides[1])

    run_contig(
        file,
        expected,
        painting,
        evidence,
        resolved.parameters.founder_refit,
        payload_identity=evidence.payload_identity,
        ties=ties,
        threads=team,
        priors=_decode_priors(saved.payload),
        # the painting's emissions read the calibration's held-out redraw law (painting.tasks.run)
        emission_cohort=calibration_records.reference_law(store, reader.manifest, contig, evidence.loo_frequencies),
        site_miss=site,
        read_model=read_model,
        corrected_rows=corrected_rows,
    )
    return expected


def _encode_priors(priors: AcceptancePriors) -> dict:
    return dict(schema=records.SCHEMA, classes=tuple(int(c) for c in priors.classes), cells=priors.cells,
                positive=priors.positive, coefficient=priors.coefficient, penalty=priors.penalty, bound=priors.bound,
                floor=float(priors.floor))


def _decode_priors(payload) -> AcceptancePriors:
    return AcceptancePriors(
        tuple(int(c) for c in payload["classes"]), np.asarray(payload["cells"]), np.asarray(payload["positive"]),
        np.asarray(payload["coefficient"]), np.asarray(payload["penalty"]), np.asarray(payload["bound"]),
        float(payload["floor"]),
    )


def histogram_run(root: str, contig: str, resolved: ResolvedConfiguration, *, team: int = 1) -> str:
    """Pass 1 of the refit (ADVICE2 12.2): the contig's start-state gain histogram by carrier class."""
    from ..painting import records as painting_records

    reader, store = task_inputs(root)
    request = records.expected(store, reader.manifest, product="histogram", contig=contig)
    file = store.contig(contig)
    with claim(file, request.key, request.identity, blocking=False) as needed:
        if needed:
            from ..evidence import records as evidence_records
            from ..painting import calibration_records

            painting = required_product(reader, painting_records, "painting", contig)
            evidence_request = reader.request(evidence_records, "evidence", contig)
            reader.require_receipt(evidence_request, contig)
            evidence = evidence_records.load(file, counts=False, expected_identity=evidence_request.identity)
            # the carrier masses read the painting's emission law (the calibration's held-out redraw law), as the refit
            cohort = calibration_records.reference_law(store, reader.manifest, contig, evidence.loo_frequencies)
            site = records.site_miss(store, reader.manifest, contig)
            overrides = records.site_class_overrides(store, reader.manifest, contig, evidence, site, painting=painting)
            if overrides is not None:
                site = replace(site, override_sites=overrides[0], override_gl=overrides[1])
            histogram = chromosome_histogram(painting, evidence, resolved.parameters.founder_refit,
                                             site, emission_cohort=cohort)
            publish(file, request.key, request.identity, dict(schema=records.SCHEMA, histogram=histogram))
    return request.identity


_PROFILE_FIELDS = ("sites", "cells", "ordinary", "alt_loss", "ref_loss", "ref_to_alt", "alt_to_ref", "misfit",
                   "alt_deficit", "ref_deficit", "loss_grid", "conversion_grid", "misfit_grid", "balance_grid")


def _read_model(reader, manifest, contig, n_samples):
    """The contig's deployed library read model (the one its genotype likelihoods were made with)."""
    from ...science.evidence.read_model.fit import fixed_model
    from ..evidence import records as evidence_records

    decisions = required_product(reader, evidence_records, "summary", contig).read_model
    if decisions.applied:
        return decisions.candidates[decisions.selected]
    return fixed_model(manifest["parameters"]["evidence"]["read_model"]["fixed_error"], n_samples)


def miss_profile_run(root: str, contig: str, resolved: ResolvedConfiguration, *, team: int = 1) -> str:
    """The contig's site allele-loss profile (science.refit.miss.site_profiles) after its painting: the sites' class
    profiles on read counts with the refit's posterior carriers, each cell weighted by its held-out pair mass
    (science.refit.miss.posterior_carriers)."""
    from ...science.refit.miss import CountLaw, posterior_carriers, site_profiles
    from ..evidence import records as evidence_records
    from ..painting import calibration_records
    from ..painting import records as painting_records

    reader, store = task_inputs(root)
    manifest = reader.manifest
    request = records.expected(store, manifest, product="miss_profile", contig=contig)
    file = store.contig(contig)
    with claim(file, request.key, request.identity, blocking=False) as needed:
        if needed:
            painting = required_product(reader, painting_records, "painting", contig)
            evidence_request = reader.request(evidence_records, "evidence", contig)
            reader.require_receipt(evidence_request, contig)
            # the profiles score read counts (the genotype likelihoods have no conversion term)
            evidence = evidence_records.load(file, counts=True, expected_identity=evidence_request.identity)
            model = _read_model(reader, manifest, contig, len(evidence.sample_ids))
            error, heterozygote = model.error_and_heterozygote()
            wall, cpu = time.perf_counter(), time.process_time()
            # the carrier masses read the painting's emission law (the calibration's held-out redraw law), as the refit
            carriers = posterior_carriers(painting, evidence, calibration_records.reference_law(
                store, manifest, contig, evidence.loo_frequencies))
            inverse = model.heterozygote_inverse_concentration
            law = CountLaw(painting, evidence, error, heterozygote, inverse, None, None)
            profiles = site_profiles(painting, carriers, evidence, error, heterozygote, inverse, law=law)
            publish(file, request.key, request.identity, dict(
                schema=records.SCHEMA, positions=np.asarray(evidence.positions, dtype=np.int64)[profiles.sites],
                **{name: getattr(profiles, name) for name in _PROFILE_FIELDS},
                wall_seconds=time.perf_counter() - wall, cpu_seconds=time.process_time() - cpu, threads=team,
            ))
    return request.identity


def miss_fit_run(root: str, resolved: ResolvedConfiguration, *, team: int = 1) -> str:
    """The run's site allele-loss fit (science.refit.miss): every analysed contig's profile, the site mixture over both
    allele directions (its class and component shares), and each contig's hard sites with their signed rates and
    normalized loss weights."""
    from ...contracts.contigs import AnalysisContigs
    from ...science.refit.miss import CLASSES, SiteProfiles, fit_site_classes, gated_site_classes, site_rates
    from ...science.shared.parameters import HOMOZYGOTE_MISS_FACTOR
    from ...store.protocol import resume

    reader, store = task_inputs(root)
    manifest = reader.manifest
    request = records.expected(store, manifest, product="miss_fit")
    with claim(store.run, request.key, request.identity, blocking=False) as needed:
        if needed:
            contigs = AnalysisContigs.from_manifest(manifest).included
            profiles, positions = [], []
            for c in contigs:
                part = records.expected(store, manifest, product="miss_profile", contig=c)
                saved = resume(store.contig(c), part.key, part.identity)
                if saved is None:
                    raise InvariantError(f"the site allele-loss fit requires every analysed contig's profile ({c})")
                payload = saved.payload
                profiles.append(SiteProfiles(*(np.asarray(payload[name]) for name in _PROFILE_FIELDS)))
                positions.append(np.asarray(payload["positions"], dtype=np.int64))
            fit, weights = fit_site_classes(profiles)
            rates = {}
            for c, profile, weight, where in zip(contigs, profiles, weights, positions, strict=True):
                sites, values = site_rates(profile, weight)
                keep = np.isin(profile.sites, sites)
                # the hard sites' normalized loss weight in their direction (signed rate > 0: ALT loss)
                held = np.where(values > 0.0, weight[keep, 0], weight[keep, 1])
                class_sites, class_weights = gated_site_classes(profile, fit)
                rates[c] = dict(
                    sites=sites, rates=values, positions=where[keep], weight=held,
                    class_sites=class_sites, class_weights=class_weights,
                )
            grids = {name: getattr(profiles[0], name) if profiles else np.zeros(0)
                     for name in ("loss_grid", "conversion_grid", "misfit_grid", "balance_grid")}
            publish(store.run, request.key, request.identity, dict(
                schema=records.SCHEMA, homozygote_factor=float(HOMOZYGOTE_MISS_FACTOR), classes=CLASSES, **grids,
                hard_rate=fit.hard_rate, shares=tuple(fit.shares), log_likelihood=fit.log_likelihood,
                eligible_sites=fit.eligible_sites, hard_sites=fit.hard_sites, class_sites=tuple(fit.class_sites),
                direction_sites=tuple(fit.direction_sites), iterations=fit.iterations, kkt_gap=fit.kkt_gap,
                capped=fit.capped,
                component_shares=tuple(fit.component_shares), contigs=rates,
            ))
    return request.identity


def priors_run(root: str, resolved: ResolvedConfiguration, *, team: int = 1) -> str:
    """The run's class priors (N0run, frozen by gate G7', ADVICE2 16.2): every analysed contig's histogram summed
    (exact integer counts, any order) and pooled run-wide by the 4,096-cell rule."""
    from ...contracts.contigs import AnalysisContigs
    from ...store.protocol import resume

    reader, store = task_inputs(root)
    manifest = reader.manifest
    request = records.expected(store, manifest, product="priors")
    with claim(store.run, request.key, request.identity, blocking=False) as needed:
        if needed:
            histograms = []
            for c in AnalysisContigs.from_manifest(manifest).included:
                part = records.expected(store, manifest, product="histogram", contig=c)
                saved = resume(store.contig(c), part.key, part.identity)
                if saved is None:
                    raise InvariantError(f"refit priors require every analysed contig's histogram ({c})")
                histograms.append(np.asarray(saved.payload["histogram"]))
            publish(store.run, request.key, request.identity, _encode_priors(run_priors(histograms)))
    return request.identity


def _has_matching_refit(context: StageRun, contig: str, names: tuple[str, ...]) -> bool:
    """True only when ``contig`` already holds FOUNDER_REFIT records matching the expected derivation identity."""
    from ...core.errors import InputError
    from ...store.container import CheckpointMismatch
    from ...store.protocol import is_complete

    store = CheckpointStore(context.root)
    file = store.contig(contig)
    if not file.has(records.FOUNDER_REFIT):
        return False
    manifest = context.manifest
    if manifest is None:
        try:
            manifest = task_inputs(context.root)[0].manifest
        except Exception:
            return False
    try:
        identity = records.expected(store, manifest, product="refit", contig=contig).identity
        return is_complete(file, {name: identity for name in names})
    except (CheckpointMismatch, InputError, InvariantError, KeyError, FileNotFoundError):
        return False


def task(key, context: StageRun) -> Task:
    """Declare the production founder-refit action and its published record spellings (the histogram and priors
    stages of the same module dispatch on the key's stage)."""
    if key.stage == "refit_histogram":
        return histogram_task(key, context)
    if key.stage == "refit_priors":
        return priors_task(key, context)
    if key.stage == "miss_profile":
        return miss_profile_task(key, context)
    if key.stage == "miss_fit":
        return miss_fit_task(key, context)
    names = (records.FOUNDER_REFIT, records.SUMMARY, records.IDENTITY)
    # Checking a published refit under the current derivation uses only record headers.
    # Independent contigs can check them on separate workers while fresh or stale refits retain their teams.
    existing = _has_matching_refit(context, key.scope, names)
    return Task(
        key, run, (context.root, key.scope, context.resolved, context.ties),
        outputs=tuple(RecordKey(key.scope, name) for name in names),
        resources=ResourceRequest(1, 1 if existing else context.cores), thread_argument="team",
    )


def histogram_task(key, context: StageRun) -> Task:
    """A contig's refit histogram (pass 1)."""
    return Task(
        key, histogram_run, (context.root, key.scope, context.resolved),
        outputs=(RecordKey(key.scope, records.HISTOGRAM),),
        resources=ResourceRequest(1, context.cores), thread_argument="team",
    )


def priors_task(key, context: StageRun) -> Task:
    """The run's refit class priors."""
    return Task(
        key, priors_run, (context.root, context.resolved),
        outputs=(RecordKey("run", records.PRIORS),),
        resources=ResourceRequest(1, 1), thread_argument="team",
    )


def miss_profile_task(key, context: StageRun) -> Task:
    """A contig's site allele-loss profile (after its painting)."""
    return Task(
        key, miss_profile_run, (context.root, key.scope, context.resolved),
        outputs=(RecordKey(key.scope, records.MISS_PROFILE),),
        resources=ResourceRequest(1, context.cores), thread_argument="team",
    )


def miss_fit_task(key, context: StageRun) -> Task:
    """The run's site allele-loss fit (read by the refit and every later stage)."""
    return Task(
        key, miss_fit_run, (context.root, context.resolved),
        outputs=(RecordKey("run", records.MISS_FIT),),
        resources=ResourceRequest(1, context.cores), thread_argument="team",
    )
