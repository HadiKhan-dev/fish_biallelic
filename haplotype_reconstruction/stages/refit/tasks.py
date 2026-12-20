"""Execute independent contig refits and publish complete identity-bound products.

The engine owns the team; science sees immutable painting and founder-view evidence.
The per-site driver preserves sample order and its three scientific sweeps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..configure import ResolvedConfiguration

from dataclasses import replace
from itertools import batched
import time

import numpy as np

from ...contracts.evidence import ContigEvidence
from ...contracts.painting import Painting
from ...contracts.refit import FounderRefit
from ...core.concurrency import threaded_each
from ...core.errors import InvariantError
from ...core.ties import TieSettings
from ...science.refit.parameters import RefitParameters
from ...science.refit.refit import AcceptancePriors
from ...science.refit.run import chromosome_histogram, refit_chromosome, run_priors, summary
from ...store.container import CheckpointFile
from ...store.protocol import mark_complete, publish, publish_many
from ..context import StageRun
from ..framework import (
    RecordKey, ResourceRequest, Task,
    claim_and_publish, claim_or_load, contig_cores, read_matching_header, record_keys, require_record,
)
from ..inputs.products import required_product, task_inputs
from ..record_support import included_contigs, scoped_map, stamp_scope
from . import records

_DEFAULT_TIES = TieSettings()
_OUTPUTS = (records.FOUNDER_REFIT, records.SUMMARY, records.IDENTITY)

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
    contamination_weights: np.ndarray | None = None,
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
    complete = {name: expected for name in _OUTPUTS}

    def _load() -> FounderRefit:
        result = records.load(file, expected, painting=painting)
        if result is None:
            raise InvariantError("completed refit claim has no product")
        mark_complete(file, "founder_refit", complete)
        return result

    def _compute() -> FounderRefit:
        wall, cpu = time.perf_counter(), time.process_time()
        result = refit_chromosome(
            painting, evidence, parameters,
            reverse=ties.reverse, priors=priors, emission_cohort=emission_cohort,
            site_miss=site_miss, read_model=read_model, corrected_rows=corrected_rows,
            contamination_weights=contamination_weights,
        )
        publish(
            file, "founder_refit/diagnostics", expected,
            dict(schema=1, wall_seconds=time.perf_counter() - wall, cpu_seconds=time.process_time() - cpu, threads=threads),
        )
        records.write(file, expected, result, summary(result))
        mark_complete(file, "founder_refit", complete)
        return result

    return claim_or_load(file, records.FOUNDER_REFIT, expected, load=_load, compute=_compute)


def _load_contig_inputs(reader, store, contig: str, *, counts: bool):
    from ..evidence import records as evidence_records
    from ..painting import records as painting_records

    painting = required_product(reader, painting_records, "painting", contig)
    evidence_request = reader.request(evidence_records, "evidence", contig)
    reader.require_receipt(evidence_request, contig)
    evidence = evidence_records.load(store.contig(contig), counts=counts, expected_identity=evidence_request.identity)
    return painting, evidence


def _site_miss_with_overrides(store, manifest, contig: str, evidence, painting, *, read_model=None):
    site = records.site_miss(store, manifest, contig)
    overrides = records.site_class_overrides(
        store, manifest, contig, evidence, site, painting=painting, read_model=read_model,
    )
    return replace(site, override_sites=overrides[0], override_gl=overrides[1]) if overrides is not None else site


def run(
    root: str, contig: str, resolved: ResolvedConfiguration, ties: TieSettings, *, team: int = 1
) -> str:
    """Pass the checked immutable painting and evidence to founder refit's one contig action."""
    reader, store = task_inputs(root)
    manifest = reader.manifest
    file = store.contig(contig)
    expected = records.expected(store, manifest, product="refit", contig=contig).identity
    request = records.expected(store, manifest, product="priors")
    priors_payload = require_record(
        store.run, request.key, request.identity, error="founder refit requires the run's class priors"
    )
    if read_matching_header(file, records.FOUNDER_REFIT, expected, schemas=records.SCHEMA) is not None:
        mark_complete(file, "founder_refit", {name: expected for name in _OUTPUTS})
        return expected
    from ..painting import calibration_records, contamination_records

    painting, evidence = _load_contig_inputs(reader, store, contig, counts=True)
    read_model = records.deployed_read_model(store, manifest, contig, len(evidence.sample_ids))
    _, contamination = contamination_records.decision(store, manifest)
    corrected_rows = tuple(int(i) for i in np.flatnonzero(np.asarray(contamination["flagged"], dtype=bool)))
    contamination_weights = contamination.get("flag_weight")
    site = _site_miss_with_overrides(store, manifest, contig, evidence, painting, read_model=read_model)
    run_contig(
        file, expected, painting, evidence, resolved.parameters.founder_refit,
        payload_identity=evidence.payload_identity, ties=ties, threads=team,
        priors=_decode_priors(priors_payload),
        # the painting's emissions read the calibration's held-out redraw law (painting.tasks.run)
        emission_cohort=calibration_records.reference_law(store, manifest, contig, evidence.loo_frequencies),
        site_miss=site, read_model=read_model, corrected_rows=corrected_rows,
        contamination_weights=contamination_weights,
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
    reader, store = task_inputs(root)
    manifest = reader.manifest
    request = records.expected(store, manifest, product="histogram", contig=contig)

    def _build() -> dict:
        from ..painting import calibration_records

        painting, evidence = _load_contig_inputs(reader, store, contig, counts=False)
        # the carrier masses read the painting's emission law (the calibration's held-out redraw law), as the refit
        cohort = calibration_records.reference_law(store, manifest, contig, evidence.loo_frequencies)
        site = _site_miss_with_overrides(store, manifest, contig, evidence, painting)
        histogram = chromosome_histogram(painting, evidence, resolved.parameters.founder_refit, site, emission_cohort=cohort)
        return dict(schema=records.SCHEMA, histogram=histogram)

    return claim_and_publish(store.contig(contig), request.key, request.identity, _build)


_PROFILE_FIELDS = ("sites", "cells", "ordinary", "alt_loss", "ref_loss", "ref_to_alt", "alt_to_ref", "misfit",
                   "alt_deficit", "ref_deficit", "loss_grid", "conversion_grid", "misfit_grid", "balance_grid")


def miss_profile_run(root: str, contig: str, resolved: ResolvedConfiguration, *, team: int = 1) -> str:
    """The contig's site allele-loss profile (science.refit.miss.site_profiles) after its painting: the sites' class
    profiles on read counts with the refit's posterior carriers, each cell weighted by its held-out pair mass
    (science.refit.miss.posterior_carriers)."""
    reader, store = task_inputs(root)
    manifest = reader.manifest
    request = records.expected(store, manifest, product="miss_profile", contig=contig)

    def _build() -> dict:
        from ...science.refit.miss import CountLaw, iter_posterior_carriers, site_profiles
        from ..painting import calibration_records

        # the profiles score read counts (the genotype likelihoods have no conversion term)
        painting, evidence = _load_contig_inputs(reader, store, contig, counts=True)
        model = records.deployed_read_model(store, manifest, contig, len(evidence.sample_ids))
        error, heterozygote = model.error_and_heterozygote()
        wall, cpu = time.perf_counter(), time.process_time()
        # the carrier masses read the painting's emission law (the calibration's held-out redraw law), as the refit;
        # stream per component in bounded chunks so full [N, S] carrier arrays are never retained
        carriers = iter_posterior_carriers(painting, evidence, calibration_records.reference_law(
            store, manifest, contig, evidence.loo_frequencies))
        inverse = model.heterozygote_inverse_concentration
        law = CountLaw(painting, evidence, error, heterozygote, inverse, None, None)
        profiles = site_profiles(painting, carriers, evidence, error, heterozygote, inverse, law=law)
        return dict(
            schema=records.SCHEMA, positions=np.asarray(evidence.positions, dtype=np.int64)[profiles.sites],
            **{name: getattr(profiles, name) for name in _PROFILE_FIELDS},
            wall_seconds=time.perf_counter() - wall, cpu_seconds=time.process_time() - cpu, threads=team,
        )

    return claim_and_publish(store.contig(contig), request.key, request.identity, _build)


def _load_analysed_part(store, manifest, product: str, contig: str, error_prefix: str):
    part = records.expected(store, manifest, product=product, contig=contig)
    return require_record(store.contig(contig), part.key, part.identity, error=f"{error_prefix} ({contig})")


def _write_miss_fit(file: CheckpointFile, key: str, identity: str, built: tuple[dict, dict]) -> None:
    """Publish non-empty per-contig ``miss_fit`` shards in batches, then the summary header last (ACT-61)."""
    summary_payload, rates = built
    nonempty = summary_payload["nonempty_contigs"]
    for batch in batched(nonempty, 64, strict=False):
        publish_many(
            file,
            [(records.miss_fit_contig_key(c), identity, dict(schema=records.SCHEMA, **rates[c])) for c in batch],
        )
    publish(file, key, identity, summary_payload)


def miss_fit_run(root: str, resolved: ResolvedConfiguration, *, team: int = 1) -> str:
    """The run's site allele-loss fit (science.refit.miss): every analysed contig's profile, the site mixture over both
    allele directions (its class and component shares), and each contig's hard sites with their signed rates and
    normalized loss weights."""
    reader, store = task_inputs(root)
    manifest = reader.manifest
    with stamp_scope():
        request = records.expected(store, manifest, product="miss_fit")

    def _build() -> tuple[dict, dict]:
        from ...science.refit.miss import CLASSES, SiteProfiles, fit_site_classes, gated_site_classes, site_rates
        from ...science.shared.parameters import HOMOZYGOTE_MISS_FACTOR

        contigs = included_contigs(manifest)

        # A35-11: parallelize per-contig miss_profile loading and post-processing while preserving contig order.
        def _load_profile(c: str):
            payload = _load_analysed_part(
                store, manifest, "miss_profile", c, "the site allele-loss fit requires every analysed contig's profile"
            )
            return (
                SiteProfiles(*(np.asarray(payload[name]) for name in _PROFILE_FIELDS)),
                np.asarray(payload["positions"], dtype=np.int64),
            )

        with stamp_scope():
            loaded = scoped_map(_load_profile, contigs)
        profiles = [item[0] for item in loaded]
        positions = [item[1] for item in loaded]
        fit, weights = fit_site_classes(profiles)

        def _contig_rates(args):
            c, profile, weight, where = args
            sites, values = site_rates(profile, weight, fit.component_shares)
            keep = np.isin(profile.sites, sites)
            # the hard sites' normalized loss weight in their direction (signed rate > 0: ALT loss)
            held = np.where(values > 0.0, weight[keep, 0], weight[keep, 1])
            class_sites, class_weights = gated_site_classes(profile, fit)
            return c, dict(
                sites=sites, rates=values, positions=where[keep], weight=held,
                class_sites=class_sites, class_weights=class_weights,
            )

        rates = dict(threaded_each(_contig_rates, zip(contigs, profiles, weights, positions, strict=True)))
        grids = {name: getattr(profiles[0], name) if profiles else np.zeros(0)
                 for name in ("loss_grid", "conversion_grid", "misfit_grid", "balance_grid")}
        nonempty = tuple(c for c in contigs if len(rates[c]["sites"]) or len(rates[c]["class_sites"]))
        summary_payload = dict(
            schema=records.SCHEMA, homozygote_factor=float(HOMOZYGOTE_MISS_FACTOR), classes=CLASSES, **grids,
            hard_rate=fit.hard_rate, shares=tuple(fit.shares), log_likelihood=fit.log_likelihood,
            eligible_sites=fit.eligible_sites, hard_sites=fit.hard_sites, class_sites=tuple(fit.class_sites),
            direction_sites=tuple(fit.direction_sites), iterations=fit.iterations, kkt_gap=fit.kkt_gap,
            capped=fit.capped, component_shares=tuple(fit.component_shares),
            contigs_split=True, contig_order=contigs, nonempty_contigs=nonempty,
        )
        return summary_payload, rates

    return claim_and_publish(store.run, request.key, request.identity, _build, writer=_write_miss_fit)


def priors_run(root: str, resolved: ResolvedConfiguration, *, team: int = 1) -> str:
    """The run's class priors (N0run, frozen by gate G7', ADVICE2 16.2): every analysed contig's histogram summed
    (exact integer counts, any order) and pooled run-wide by the 4,096-cell rule."""
    reader, store = task_inputs(root)
    manifest = reader.manifest
    with stamp_scope():
        request = records.expected(store, manifest, product="priors")

    def _build() -> dict:
        contigs = included_contigs(manifest)
        with stamp_scope():
            histograms = scoped_map(
                lambda c: np.asarray(_load_analysed_part(
                    store, manifest, "histogram", c, "refit priors require every analysed contig's histogram"
                )["histogram"]),
                contigs,
            )
        return _encode_priors(run_priors(histograms))

    return claim_and_publish(store.run, request.key, request.identity, _build)


def task(key, context: StageRun) -> Task:
    """Declare the production founder-refit action and its published record spellings (the histogram and priors
    stages of the same module dispatch on the key's stage)."""
    dispatch = {
        "refit_histogram": histogram_task,
        "refit_priors": priors_task,
        "miss_profile": miss_profile_task,
        "miss_fit": miss_fit_task,
    }
    if key.stage in dispatch:
        return dispatch[key.stage](key, context)
    # Checking a published refit under the current derivation uses only record headers.
    # Independent contigs can check them on separate workers while fresh or stale refits retain their teams.
    max_cores = contig_cores(
        context, key.scope, records.FOUNDER_REFIT, _OUTPUTS,
        lambda store, manifest: records.expected(store, manifest, product="refit", contig=key.scope),
    )
    return Task(
        key, run, (context.root, key.scope, context.resolved, context.ties),
        outputs=record_keys(key.scope, _OUTPUTS), resources=ResourceRequest(1, max_cores), thread_argument="team",
    )


def histogram_task(key, context: StageRun) -> Task:
    """A contig's refit histogram (pass 1)."""
    # A35-06: histogram is I/O-heavy with a lightweight scan; cap max_cores to overlap sibling contigs cleanly.
    max_cores = contig_cores(
        context, key.scope, records.HISTOGRAM, (records.HISTOGRAM,),
        lambda store, manifest: records.expected(store, manifest, product="histogram", contig=key.scope),
        cap=8,
    )
    return Task(
        key, histogram_run, (context.root, key.scope, context.resolved),
        outputs=(RecordKey(key.scope, records.HISTOGRAM),),
        resources=ResourceRequest(1, max_cores), thread_argument="team",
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
    max_cores = contig_cores(
        context, key.scope, records.MISS_PROFILE, (records.MISS_PROFILE,),
        lambda store, manifest: records.expected(store, manifest, product="miss_profile", contig=key.scope),
    )
    return Task(
        key, miss_profile_run, (context.root, key.scope, context.resolved),
        outputs=(RecordKey(key.scope, records.MISS_PROFILE),),
        resources=ResourceRequest(1, max_cores), thread_argument="team",
    )


def miss_fit_task(key, context: StageRun) -> Task:
    """The run's site allele-loss fit (read by the refit and every later stage)."""
    # A35-06: cap miss_fit to a bounded elastic team matching parallel contig loading + chunked BLAS Hessian.
    return Task(
        key, miss_fit_run, (context.root, context.resolved),
        outputs=(RecordKey("run", records.MISS_FIT),),
        resources=ResourceRequest(1, max(1, min(context.cores, 16))), thread_argument="team",
    )
