"""CPU-budgeted per-contig fits and durable calibration reductions."""

from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from itertools import batched
from math import fsum
from time import perf_counter, process_time

import numpy as np

from ...contracts.contigs import AnalysisContigs
from ...contracts.panels import materialise
from ...core.concurrency import threaded_each
from ...core.digest import array_digest, json_digest
from ...core.errors import InvariantError, SettingsError
from ...engine.cpu import CpuBudget, budget_context, thread_team
from ...engine.records import record_diagnostic
from ...science.painting import calibration as science
from ...science.painting import observation_fit, read_calibration
from ...science.shared.cohort import GenotypePredictions
from ...store.protocol import claim, publish, read_items, resume
from ..framework import ALL_CORES, Expansion, RecordKey, ResourceRequest, ResultRef, Task, TaskKey
from ..inputs.products import required_product, task_inputs
from . import calibration_records as records

PRODUCTS = dict(
    calibration_read_setup="read_setup",
    calibration_reference="reference",
    calibration_outlier="outlier",
    calibration_share="share",
    calibration_divisor="divisor",
    calibration_divisor_fit="divisor_fit",
    calibration="calibration",
)
# Share tasks take the CPUs the run has free (an elastic range, like every stage: never a fixed cap). Each
# (window, sample batch) item runs on one thread, and the engine's thread map grows a contig's team into the CPUs
# that finished contigs release (science.painting.share_estimator.score_contig). The former fixed cap of four CPUs
# (one saved chr8 shard took 27 s with four or 19 workers) held a four-contig design's share stage to 16 CPUs of a
# 112-CPU node; within a task the site passes run at 0.80-0.87 core use on 28 CPUs (4.25 phase 2 profile, 28 Nov).
READ_SHARE_CORES = ALL_CORES
READ_SHARE_SAMPLE_BATCH = 19
# Without the read state, one task fits a fold's candidate divisors in sequence on one fold view
# (science.painting.calibration.divisor_scores): the contig's evidence is read, its weight-one emissions are built
# and its hidden cells are gathered once and served to every candidate, with the same values as a fit per candidate.
# A task per (fold, candidate) held its own copy of that view: the 81 one-CPU fits of an 80-sample, three-contig
# design grew 3.2 to 4.5 GB each, started in one dispatch wave at 73 of 250 GB and took the job over its memory
# (4.24 paper longbc, 27 Nov). The fold's kernels run over an eight-sample batch on eight CPUs, so a node holds at
# most cores / 8 fold views at once.
DIVISOR_FOLD_CORES = 8


def _fit(root, contig, resolved, maps, cores, function, *, read_state=None, foreign_read_share=0.0,
         allele_misread=0.0, reference_background=False, **options):
    """Return a fit's value and elapsed seconds on the final assembly and evidence windows.

    ``cores`` sets the requested sample batch. The scheduler controls the kernel team. When read-state
    detection is present, the builder computes its matrices at each candidate's confidence strength.
    """
    from ..assembly import records as assembly_records
    from ..evidence import records as evidence_records
    from ..relatedness.working_map import working_maps
    from .tasks import read_evidence, windowed_emissions, _at_batch_boundary

    began = perf_counter()
    reader, store = task_inputs(root)
    manifest = reader.manifest
    assembled = required_product(reader, assembly_records, "assembly", contig)
    ev = evidence_records.expected(store, manifest, product="evidence", contig=contig)
    batch = max(1, cores)
    painting = resolved.parameters.painting
    file = store.contig(contig)
    panels = materialise(assembled.components, assembled.prepared)
    donor_law = None
    with read_evidence(file, ev.identity) as source:
        if reference_background:
            source = replace(source, loo_frequencies=records.reference_law(store, manifest, contig, source.loo_frequencies))
            if read_state is not None:
                # The foreign class's donor law, from the reference folds' posteriors (one law with the redraw B).
                donor_law = records.reference_donor_law(store, manifest, contig, panels)
        # All fold passes reuse one compact resident evidence view.
        likelihoods = evidence_records.load_likelihoods(file, expected_identity=ev.identity)
        observed = evidence_records.load_observed(file, expected_identity=ev.identity, likelihoods=likelihoods)
        source = replace(source, likelihoods=likelihoods, observed=observed)
        builder = partial(
            _at_batch_boundary,
            partial(windowed_emissions, sample_tile=batch, cohort=source.loo_frequencies, allele_misread=allele_misread),
            batch,
        )
        if read_state is not None:
            from .read_state import stage_builder, with_detection

            painting = replace(painting, foreign_read_share=foreign_read_share)
            setup = records.read_setup(store, manifest, contig)
            if setup is None:
                raise InvariantError(f"{contig}: read-aware calibration requires the library setup receipt")
            builder = stage_builder(
                builder, store.contig(contig), ev.identity, source.loo_frequencies, None,
                with_detection(painting, read_state), unit_batches=True, read_setup=setup,
                allele_misread=allele_misread, donor_weights=donor_law,
            )
        from ...science.painting import share_site_error

        if function is share_site_error.prepare_round:
            # QC A uses first-paint genotypes, after share calibration. The native
            # share fit uses the evidence founder mask and the builder's corrected rows.
            fields = read_items(file, "evidence", ev.identity, ("founder_excluded",)).payload
            options["eligible"] = ~np.asarray(fields["founder_excluded"], dtype=bool)
        if function in (science.divisor_unit, science.divisor_scores):
            options["allele_misread"] = allele_misread
        value = function(
            panels,
            source,
            painting,
            working_maps(store, manifest, maps).for_contig(contig),
            batch_samples=batch,
            emission_builder=builder,
            **options,
        )
    return value, perf_counter() - began


def fit_share(root, contig, resolved, maps, **options):
    from ...science.painting import share_estimator, share_site_error

    # A window worker batches read-table setup independently of its one-thread kernel team.
    if "share" in options:
        function = share_site_error.prepare_round
    elif "site_payload" in options:
        function = share_site_error.score_round
    else:
        return _fit(root, contig, resolved, maps, READ_SHARE_SAMPLE_BATCH, share_estimator.score_contig,
                    map_windows=threaded_each, reference_background=True, **options)
    return _fit(root, contig, resolved, maps, READ_SHARE_SAMPLE_BATCH, function,
                map_work=threaded_each, reference_background=True, **options)


def divisor_fit(root, contig, resolved, maps, ties, epsilon, fold, divisor, *, allele_misread=0.0, cores=1):
    """One fold and candidate divisor of a contig: (row, seconds), row = (divisor, fold, predictive log density,
    observed cells, path score)."""
    (predictive, cells, path), seconds = _fit(
        root, contig, resolved, maps, cores, science.divisor_unit,
        epsilon=epsilon, fold=fold, divisor=divisor, reverse=ties.reverse, allele_misread=allele_misread,
    )
    return (float(divisor), int(fold), predictive, cells, path), seconds


def divisor_plan(root, resolved, maps):
    """Plan scalar divisor fits at the observation pilot, before the reference laws and joint fit."""
    from ..observation import records as observation_records
    from .read_state import READ_STATE_ON

    reader, store = task_inputs(root)
    manifest = reader.manifest
    config = resolved.parameters.painting
    included = resolved.analysis.included
    read = _read_route(store, manifest, config, included) == READ_STATE_ON
    pilot = observation_records.outlier_rate_blocks(reader, store)
    material = dict.fromkeys(included)
    grid = () if read else tuple(sorted(set(config.divisor_grid)))
    if len(grid) == 1:
        grid = ()
    return pilot, read, material, grid


def divisor_fit_plan(plan, resolved):
    """The scalar divisor scatter units (none with the read state, whose strengths are fixed)."""
    _, read, material, grid = plan
    folds = range(resolved.parameters.painting.calibration_folds)
    return dict(
        read_state=read,
        fits=[
            dict(contig=contig, fold=fold, divisor=divisor, cores=1)
            for contig in material
            for fold in folds
            for divisor in grid
        ],
    )


def publish_divisor_fits(root, contig, resolved, maps, ties, epsilon, allele_misread, fold, grid, *, team=1):
    """Publish one receipt per candidate of the route without the read state."""
    reader, store = task_inputs(root)
    file = store.contig(contig)
    requests = {
        value: records.expected(store, reader.manifest, product="divisor_fit", contig=contig, fold=fold, divisor=value)
        for value in grid
    }
    with ExitStack() as locks:
        pending = tuple(value for value, request in requests.items()
                        if locks.enter_context(claim(file, request.key, request.identity, blocking=False)))
        if pending:
            if len(pending) == 1:
                value = pending[0]
                (_, _, density, cells, path), seconds = divisor_fit(
                    root, contig, resolved, maps, ties, epsilon, fold, value, allele_misread=allele_misread, cores=team,
                )
                fits = [(value, dict(density=density, cells=cells, path=path))]
            else:
                scores, seconds = _fit(
                    root, contig, resolved, maps, team, science.divisor_scores,
                    epsilon=epsilon, reverse=ties.reverse, grid=pending, folds=(fold,), allele_misread=allele_misread,
                )
                fits = [(value, dict(density=density, cells=cells, path=path))
                        for value, _, density, cells, path in scores]
            for value, payload in fits:
                request = requests[value]
                publish(file, request.key, request.identity, dict(schema=1, **payload, seconds=seconds / len(fits)))
    return {RecordKey(contig, request.key): request.identity for request in requests.values()}


def gather_divisor(root, contig, grid, folds):
    """Read the checked fold/candidate receipts and publish the existing per-contig divisor payload."""
    reader, store = task_inputs(root)
    manifest = reader.manifest
    file = store.contig(contig)
    request = records.expected(store, manifest, product="divisor", contig=contig)
    with claim(file, request.key, request.identity, blocking=False) as needed:
        if needed:
            began = perf_counter()
            rows, times = [], []
            for value in grid:
                for fold in folds:
                    fit = records.expected(
                        store, manifest, product="divisor_fit", contig=contig, fold=fold, divisor=value,
                    )
                    saved = resume(file, fit.key, fit.identity)
                    if saved is None:
                        raise SettingsError(f"{contig}: divisor fit missing for --fold {fold} --divisor {value}")
                    payload = saved.payload
                    rows.append((value, fold, payload["density"], payload["cells"], payload["path"]))
                    times.append(payload["seconds"])
            payload = dict(schema=1, contig=contig, rows=tuple(rows), skipped=not grid,
                           seconds=fsum(times) if grid else perf_counter() - began)
            publish(file, request.key, request.identity, payload)
    return request.identity


def _divisor_task(key, root, resolved, maps, ties, pilot, fold, grid, cores=1):
    # One candidate (a step command's --divisor) is a single-threaded unit; a fold's candidates share one fold view
    # on DIVISOR_FOLD_CORES CPUs (its sample batch), or on ``cores`` when that is fewer.
    width = 1 if len(grid) == 1 else max(1, min(int(cores), DIVISOR_FOLD_CORES))
    return Task(
        key, publish_divisor_fits,
        (root, key.scope, resolved, maps, ties, pilot, 0.0, fold, grid),
        outputs=tuple(RecordKey(key.scope, records.fit_key(fold, value)) for value in grid),
        resources=ResourceRequest(width, width),
        thread_argument="team",
    )


def run_divisor(root, contig, resolved, maps, ties, *, cores=1, gather_only=False):
    reader, store = task_inputs(root)
    request = records.expected(store, reader.manifest, product="divisor", contig=contig)
    if resume(store.contig(contig), request.key, request.identity) is not None:
        return request.identity
    pilot, _, material, grid = divisor_plan(root, resolved, maps)
    folds = range(resolved.parameters.painting.calibration_folds)
    grid = grid if contig in material else ()
    gather_args = (root, contig, grid, folds)
    if gather_only or not grid:
        return gather_divisor(*gather_args)
    # Read setup determines the route before the engine admits these independent folds. Each fold fits every
    # candidate on one shared fold view (DIVISOR_FOLD_CORES), and on a run with fewer than eight
    # CPUs per fold (a 12-CPU contig step) the contig's folds share its CPUs equally instead of running in turn.
    share = max(1, int(cores) // len(folds))
    tasks = tuple(
        _divisor_task(
            TaskKey("calibration_divisor_fit", "contig", contig, records.fit_round(fold)),
            root, resolved, maps, ties, pilot, fold, grid, share,
        )
        for fold in folds
    )
    gather = Task(TaskKey("calibration_divisor", "gather", contig), gather_divisor, gather_args)
    return Expansion(tasks, gather)


def _read_sharing(store, manifest, contig):
    """The contig's libraries and candidate library splits with their read-sharing decisions at the run's
    family-wise z* (stages.painting.read_state.contig_read_libraries: dict(libraries, splits)), None without the
    read state (read_classes = 1): the contig's
    part of the run's read-state route, kept on its robustness record (the run's first per-contig calibration step,
    before any read-aware fit)."""
    from ...contracts.payload import from_payload
    from ...science.painting.parameters import PaintingParameters
    from ..evidence import records as evidence_records
    from .read_state import contig_read_libraries, run_detection, with_detection

    config = from_payload(PaintingParameters, manifest["parameters"]["painting"])
    if config.read_classes == 1:
        return dict(read_libraries=None, read_sharing=None, read_setup=None)
    ev = evidence_records.expected(store, manifest, product="evidence", contig=contig)
    detection = run_detection(store, manifest, config.read_state)
    libraries, splits, setup = contig_read_libraries(store.contig(contig), ev.identity, with_detection(config, detection))
    return dict(read_libraries=dict(libraries=libraries, splits=splits),
                read_sharing=any(row["status"] == "fitted" for row in libraries), read_setup=setup)


def _read_route(store, manifest, config, contigs):
    from .read_state import read_state_route

    sharing = threaded_each(
        lambda c: _stored(store, manifest, "read_setup", c, fields=("read_sharing",))["read_sharing"], contigs,
    )
    return read_state_route(config, sharing)


def _strengths(config, read, contigs):
    """Pool the scalar held-out scores and select the two strengths with the existing tie rule."""
    if read:
        return read_calibration.confidence_divisor(config), read_calibration.path_divisor(config), ()
    grid = sorted(set(config.divisor_grid))
    if len(grid) == 1:
        return float(grid[0]), float(grid[0]), ()
    pooled = tuple(
        (
            float(d),
            fsum(row[2] for v in contigs for row in v["rows"] if row[0] == d),
            sum(row[3] for v in contigs for row in v["rows"] if row[0] == d),
            fsum(row[4] for v in contigs for row in v["rows"] if row[0] == d),
        )
        for d in grid
    )
    confidence = min(pooled, key=lambda x: (-x[1], x[0]))[0]
    path = min(pooled, key=lambda x: (-x[3], x[0]))[0]
    return confidence, path, pooled


def _reference_fold(root, contig, resolved, maps, ties, fold, divisor, *, team=1):
    from ..observation import records as observation_records

    reader, store = task_inputs(root)
    manifest = reader.manifest
    file = store.contig(contig)
    request = records.expected(store, manifest, product="reference_fold", contig=contig, fold=fold)
    with claim(file, request.key, request.identity, blocking=False) as needed:
        if needed:
            cpu = process_time()
            epsilon = observation_records.outlier_rate_blocks(reader, store)
            (sites, own, donor), seconds = _fit(
                root, contig, resolved, maps, team, science.reference_fold, epsilon=epsilon,
                fold=fold, folds=resolved.parameters.painting.observation_fit_folds, reverse=ties.reverse,
                divisor=divisor,
            )
            publish(file, request.key, request.identity, dict(
                schema=1, sites=sites, own=own, donor_columns=donor["columns"], donor_states=donor["states"],
                donor_occupancy=donor["occupancy"], seconds=seconds, cpu_seconds=process_time() - cpu,
            ))
    return request.identity


def _stored(store, manifest, product, contig=None, *, fold=None, fields=None):
    request = records.expected(store, manifest, product=product, contig=contig, fold=fold)
    file = store.run if contig is None else store.contig(contig)
    saved = resume(file, request.key, request.identity) if fields is None else read_items(
        file, request.key, request.identity, fields,
    )
    if saved is None:
        raise InvariantError(f"calibration prerequisite missing: {product}/{contig}")
    return saved.payload


def gather_reference_predictions(parts, contig):
    """Gather the dosage and donor-label predictions of disjoint reference folds."""
    columns = np.concatenate([part["sites"] for part in parts])
    order = np.argsort(columns, kind="stable")
    sites = columns[order]
    if np.any(sites[1:] == sites[:-1]):
        raise InvariantError(f"{contig}: a selected site was predicted twice")
    own = np.ascontiguousarray(np.concatenate([part["own"] for part in parts], axis=1)[:, order])
    sums = own.sum(axis=0, dtype=np.float64)
    # The donor law's segments (science.painting.donor_law): each fold's hidden runs, merged in contig order.
    starts = np.concatenate([part["donor_columns"] for part in parts])
    segment_order = np.argsort(starts, kind="stable")
    width = max(part["donor_occupancy"].shape[2] for part in parts)
    occupancy = np.zeros((own.shape[0], len(starts), width))
    at = 0
    for part in parts:
        block = part["donor_occupancy"]
        occupancy[:, at:at + block.shape[1], :block.shape[2]] = block
        at += block.shape[1]
    donor = dict(donor_columns=starts[segment_order],
                 donor_states=np.concatenate([part["donor_states"] for part in parts])[segment_order],
                 donor_occupancy=np.ascontiguousarray(occupancy[:, segment_order]))
    if np.any(donor["donor_columns"][1:] == donor["donor_columns"][:-1]):
        raise InvariantError(f"{contig}: two donor segments start at one site")
    return GenotypePredictions(sites, own, sums), donor


def _gather_reference(root, contig, folds, *, team=1):
    from ..evidence import records as evidence_records

    reader, store = task_inputs(root)
    manifest = reader.manifest
    file = store.contig(contig)
    request = records.expected(store, manifest, product="reference", contig=contig)
    with claim(file, request.key, request.identity, blocking=False) as needed:
        if needed:
            wall, cpu = perf_counter(), process_time()
            parts = [_stored(store, manifest, "reference_fold", contig, fold=fold) for fold in folds]
            predictions, donor = gather_reference_predictions(parts, contig)
            sites, own, sums = predictions.sites, predictions.own, predictions.sums
            fold_seconds = tuple((float(part["seconds"]), float(part["cpu_seconds"])) for part in parts)
            del parts
            evidence_id = evidence_records.expected(store, manifest, product="evidence", contig=contig).identity
            gl = evidence_records.load_likelihoods(file, expected_identity=evidence_id)
            observed = evidence_records.load_observed(file, expected_identity=evidence_id, likelihoods=gl)
            cells = observation_fit.collect_cells(gl, observed, sites, own, sums, team)
            publish(file, request.key, request.identity, dict(
                schema=1, sites=sites, own=own, sums=sums, **donor, coefficients=cells.coefficients, offsets=cells.offsets,
                markers=cells.markers, fold_seconds=fold_seconds, seconds=perf_counter() - wall,
                cpu_seconds=process_time() - cpu,
            ))
    return request.identity


def _reference_expansion(root, contig, resolved, maps, ties, cores):
    reader, store = task_inputs(root)
    request = records.expected(store, reader.manifest, product="reference", contig=contig)
    if read_items(store.contig(contig), request.key, request.identity, ("schema",)) is not None:
        return request.identity
    from .read_state import READ_STATE_ON

    manifest = reader.manifest
    config = resolved.parameters.painting
    contigs = tuple(AnalysisContigs.from_manifest(manifest).included)
    read = _read_route(store, manifest, config, contigs) == READ_STATE_ON
    scores = () if read else [_stored(store, manifest, "divisor", c) for c in contigs]
    divisor, _, _ = _strengths(config, read, scores)
    folds = range(config.observation_fit_folds)
    team = min(DIVISOR_FOLD_CORES, max(1, cores // len(folds)))
    # Real TroMau's folds have serial model and relabelling steps. Give small
    # cohorts one seat per fold and use independent folds to fill the node.
    # Larger views keep the existing lease to bound their concurrent memory.
    fold_team = 1 if len(manifest["sample_ids"]) <= 128 else team
    tasks = tuple(Task(
        TaskKey("calibration_reference", "fold", contig, str(fold)), _reference_fold,
        (root, contig, resolved, maps, ties, fold, divisor), resources=ResourceRequest(fold_team, fold_team),
        thread_argument="team", outputs=(RecordKey(contig, records.reference_fold_key(fold)),),
    ) for fold in folds)
    gather = Task(
        TaskKey("calibration_reference", "gather", contig), _gather_reference, (root, contig, folds),
        depends_on=tuple(task.key for task in tasks), resources=ResourceRequest(team, team), thread_argument="team",
    )
    return Expansion(tasks, gather)


def _pooled_cells(store, manifest, contigs):
    """Load each coefficient shard once and group it into disjoint sample spans."""
    headers = threaded_each(
        lambda c: _stored(store, manifest, "reference", c, fields=("offsets", "fold_seconds", "seconds", "cpu_seconds")),
        contigs,
    )
    shard_counts = [np.diff(row["offsets"]) for row in headers]
    counts = np.sum(shard_counts, axis=0, dtype=np.int64)
    offsets = np.r_[0, counts.cumsum()]
    cursor = offsets[:-1].copy()
    coefficients = np.empty((offsets[-1], 4), dtype=np.float64)
    markers = np.empty(offsets[-1], dtype=np.int32)

    def load(contig):
        return _stored(store, manifest, "reference", contig, fields=("coefficients", "markers"))

    def scatter(part):
        shard, local_offsets, starts, origin = part
        for start, lo, hi in zip(starts, local_offsets[:-1], local_offsets[1:], strict=True):
            stop = start + hi - lo
            coefficients[start:stop] = shard["coefficients"][lo:hi]
            markers[start:stop] = shard["markers"][lo:hi] + origin

    origin = 0
    width = observation_fit.SANDWICH_WINDOWS[-1]
    # Overlap I/O and copying for ordinary chromosomes without multiplying
    # the temporary working set for large coefficient shards.
    largest = max((int(row["offsets"][-1]) for row in headers), default=0)
    cell_bytes = coefficients.itemsize * coefficients.shape[1] + markers.itemsize
    batch_size = 4 if largest * cell_bytes <= (1 << 30) else 1
    for batch in batched(zip(contigs, headers, shard_counts, strict=True), batch_size):
        shards = threaded_each(load, (c for c, _, _ in batch))
        parts = []
        for shard, (_, header, lengths) in zip(shards, batch, strict=True):
            local_offsets = header["offsets"]
            parts.append((shard, local_offsets, cursor.copy(), origin))
            cursor += lengths
            # Each sample ends at its largest marker. Align both widths so
            # that neither interval can cross a chromosome boundary.
            last = local_offsets[1:][lengths > 0] - 1
            if len(last):
                origin += width * (int(shard["markers"][last].max()) // width + 1)
        threaded_each(scatter, parts)
        del shards, parts, shard
    return observation_fit.Cells(coefficients, offsets, markers), headers


def _timed_observation_start(cells, start, observed):
    wall, cpu = perf_counter(), process_time()
    theta, diagnostics = observation_fit._fit_start(cells, start, observed)
    diagnostics.update(seconds=perf_counter() - wall, cpu_seconds=process_time() - cpu)
    return theta, diagnostics


def share_profile(shards, n_samples):
    from ...science.painting import share_estimator

    return share_estimator.pool_profiles([shard["rows"] for shard in shards if shard["supported"]], n_samples)


def _share_payload(shards, read, n_samples, *, profile=None):
    from ...science.painting import share_libraries

    reports = {}
    active = any(shard["supported"] for shard in shards)
    if read:
        if profile is None:
            profile = share_profile(shards, n_samples)
        support = np.zeros(n_samples, dtype=np.int64)
        for shard in shards:
            if shard["supported"]:
                support += shard["sample_windows"]
        reports = share_libraries.library_profiles(profile, support, map_work=threaded_each)
    else:
        profile = dict(estimate=0.0)
    identified = active and max(profile["pooled"]) > min(profile["pooled"])
    return dict(
        schema=1, **profile, **reports, mode="estimated" if identified else "unavailable",
        contigs=tuple(dict(contig=v["contig"], windows=v["windows"], supported=v["supported"],
                           library_window_widths=v.get("library_window_widths", ()), seconds=v["seconds"])
                      for v in shards),
    )


def _rate_identity(payload):
    return None if payload is None else tuple(
        array_digest(payload[name]) for name in ("position", "direction", "rate")
    )


def _prepare_share_sites(root, contig, resolved, maps, outlier, baseline, previous, number, previous_site, errors):
    """Checkpoint one contig's short-read site fit and sample-addressable count cells."""
    reader, store = task_inputs(root)
    request = records.expected(store, reader.manifest, product="share", contig=contig)
    key = request.key + f"/site-error/{number}/counts"
    identity = json_digest((request.identity, number, previous, _rate_identity(previous_site), array_digest(errors)))
    file = store.contig(contig)
    with claim(file, key, identity, blocking=False) as needed:
        if needed:
            cpu = process_time()
            (site_error, cells, anchors), seconds = fit_share(
                root, contig, resolved, maps, read_state=outlier["read_detection"],
                epsilon=outlier["robustness_epsilon"], allele_misread=outlier["allele_misread"],
                baseline=baseline, share=previous[1],
                previous_site_payload=previous_site, short_errors=errors,
            )
            fields = dict(contig=contig, key=key, identity=identity, site_error=site_error, anchors=anchors,
                          samples=tuple(cells), seconds=seconds, cpu_seconds=process_time() - cpu)
            publish(file, key, identity, dict(fields, **{f"sample_{i}": block for i, block in cells.items()}))
        else:
            meta = ("contig", "key", "identity", "site_error", "anchors", "samples", "seconds", "cpu_seconds")
            fields = read_items(file, key, identity, meta).payload
    return fields


def _fit_share_count(root, sample, shards, config, previous_error, previous_share):
    from ...science.painting import share_site_error

    _, store = task_inputs(root)
    key = f"sample_{sample}"
    blocks = []
    for shard in shards:
        if sample in shard["samples"]:
            record = read_items(store.contig(shard["contig"]), shard["key"], shard["identity"], (key,))
            if record is None:
                raise InvariantError(f"{shard['contig']}: missing short-read count cells for sample {sample}")
            blocks.append(record.payload[key])
        else:
            blocks.append(np.empty((0, 8)))
    cpu, began = process_time(), perf_counter()
    count = share_site_error.fit_count(
        blocks, [shard["anchors"][sample] for shard in shards], previous_error, previous_share, config,
    )
    return sample, count, perf_counter() - began, process_time() - cpu


def _score_share_pass(root, contig, resolved, maps, outlier, baseline, number, pass_id, requested, site, errors):
    from ...engine.workers import release_resident_namespace, resident_or_load
    from ...science.painting import share_estimator, share_site_error

    reader, store = task_inputs(root)
    request = records.expected(store, reader.manifest, product="share", contig=contig)
    namespace = f"short-read-share/{request.identity}"
    key = request.key + f"/site-error/{number}{pass_id}"
    identity = json_digest((site["identity"], pass_id, array_digest(errors),
                            None if requested is None else array_digest(requested)))
    profile_shares = None if requested is None else np.where(
        requested, np.asarray(share_estimator.candidates())[:, None], np.nan,
    )
    file = store.contig(contig)

    def retain_parts(part, build):
        return resident_or_load(f"{namespace}/{part}", build)

    try:
        with claim(file, key, identity, blocking=False) as needed:
            if not needed:
                return resume(file, key, identity).payload
            cpu = process_time()
            # A sparse round's request names few libraries: build only their read parts instead of retaining every
            # row's for later passes.
            sparse = requested is not None and (requested.any(axis=0).sum()
                                                <= max(1, share_site_error.SPARSE_LIBRARY_FRACTION
                                                       * requested.shape[1]))
            score, seconds = fit_share(
                root, contig, resolved, maps, read_state=outlier["read_detection"],
                epsilon=outlier["robustness_epsilon"], allele_misread=outlier["allele_misread"],
                baseline=baseline, short_errors=errors,
                profile_shares=profile_shares, site_payload=site["site_error"],
                retain_parts=None if sparse else retain_parts,
            )
            payload = dict(score, schema=1, contig=contig, seconds=seconds, cpu_seconds=process_time() - cpu,
                           short_errors=errors)
            publish(file, key, identity, payload)
        return payload
    finally:
        if requested is None:
            release_resident_namespace(namespace)


def _share_round(root, resolved, maps, outlier, baselines, previous, number, seconds, peaks,
                 previous_sites=None, errors=None, *, brackets=True, timings=(), carried=None):
    """Scatter contig slabs and held-path counts at the entering errors and shares."""
    stage = "calibration_share"
    errors = np.full(len(previous[1]), np.nan) if errors is None else errors
    previous_sites = previous_sites or {}
    tasks = tuple(
        Task(TaskKey(stage, "prepare-site-error", shard["contig"], str(number)), _prepare_share_sites,
             (root, shard["contig"], resolved, maps, outlier, shard, previous, number,
              previous_sites.get(shard["contig"]), errors),
             resources=ResourceRequest(1, READ_SHARE_CORES))
        for shard in baselines if shard.get("short_read_support", False)
    )
    gather = Task(
        TaskKey(stage, "gather-site-counts", "run", str(number)), _share_counts,
        (root, resolved, maps, outlier, baselines, previous, number, seconds, peaks, errors, brackets, timings,
         tuple(ResultRef(task.key) for task in tasks)), kwargs=dict(carried=carried),
    )
    return Expansion(tasks, gather)


def _share_counts(root, resolved, maps, outlier, baselines, previous, number, seconds, peaks,
                  errors, brackets, timings, shards, *, carried=None):
    config = resolved.parameters.painting
    samples = sorted({sample for shard in shards for sample in shard["samples"]})
    stage = "calibration_share"
    tasks = tuple(
        Task(TaskKey(stage, "fit-share-count", str(sample), str(number)), _fit_share_count,
             (root, sample, shards, config, errors[sample], previous[1][sample]))
        for sample in samples
    )
    gather = Task(
        TaskKey(stage, "gather-share-count", "run", str(number)), _gather_share_count,
        (root, resolved, maps, outlier, baselines, previous, number, seconds, peaks, brackets, timings, shards,
         tuple(ResultRef(task.key) for task in tasks)), kwargs=dict(carried=carried),
    )
    return Expansion(tasks, gather) if tasks else _gather_share_count(*gather.args, **gather.kwargs)


def _gather_share_count(root, resolved, maps, outlier, baselines, previous, number, seconds, peaks,
                        brackets, timings, sites, counts, *, carried=None):
    from ...science.painting import share_estimator, share_libraries

    n_samples = len(previous[1])
    fits = {sample: fit for sample, fit, _, _ in counts}
    errors = np.array([fits[i]["own_error"] if i in fits else np.nan for i in range(n_samples)])
    requested = share_libraries.bracket_mask(peaks, n_samples, share_estimator.SHARE_GRID) if brackets else None
    timing = dict(number=number, site_cpu_seconds=fsum(site["cpu_seconds"] for site in sites),
                  count_cpu_seconds=fsum(cpu for _, _, _, cpu in counts), score_cpu_seconds=0.0,
                  score_passes=0, evaluated_knots=0, sparse_libraries=0)
    seconds += fsum(site["seconds"] for site in sites) + fsum(wall for _, _, wall, _ in counts)
    tested, accumulated = None, {}
    if carried is not None:
        # A sparse round (share_site_error.SPARSE_LIBRARY_FRACTION): every site and count was refitted above, but P9
        # rescores only the unsettled libraries; the others keep the previous round's rows and tested knots.
        rows, carried_tested, moving = carried
        moving = np.asarray(moving, dtype=bool)
        full_grid = np.ones((2 * len(share_estimator.SHARE_GRID) - 1, n_samples), dtype=bool)
        requested = (full_grid if requested is None else requested) & moving[None, :]
        tested = np.asarray(carried_tested, dtype=bool) & ~moving[None, :]
        accumulated = dict(rows)
        timing["sparse_libraries"] = int(moving.sum())
        return _share_pass(root, resolved, maps, outlier, baselines, previous, number, seconds,
                           0, requested, tested, sites, errors, fits, accumulated, brackets, (*timings, timing),
                           stale=~moving)
    return _share_pass(root, resolved, maps, outlier, baselines, previous, number, seconds,
                       0, requested, tested, sites, errors, fits, accumulated, brackets, (*timings, timing))


def _share_pass(root, resolved, maps, outlier, baselines, previous, number, seconds,
                pass_number, requested, tested, sites, errors, fits, accumulated, brackets, timings, *,
                stale=None, refreshing=False):
    """Scatter requested P9 knots over the short-regime contigs at fixed count and site fits. ``stale`` (sparse rounds)
    marks the libraries whose rows were carried from an earlier fit; ``refreshing`` marks a sparse round's full
    rescoring pass."""
    stage = "calibration_share"
    pass_id = f"/local/{pass_number}" if requested is not None else ""
    by_contig = {site["contig"]: site for site in sites}
    tasks = tuple(
        Task(TaskKey(stage, "fit-site-error", shard["contig"], f"{number}{pass_id}"), _score_share_pass,
             (root, shard["contig"], resolved, maps, outlier, shard, number, pass_id,
              requested, by_contig[shard["contig"]], errors),
             resources=ResourceRequest(1, READ_SHARE_CORES), affinity=shard["contig"])
        for shard in baselines if shard["contig"] in by_contig
    )
    gather = Task(
        TaskKey(stage, "gather-site-error", "run", f"{number}{pass_id}"), _gather_share_pass,
        (root, resolved, maps, outlier, baselines, previous, number, seconds,
         pass_number, requested, tested, sites, errors, fits, accumulated, brackets, timings,
         tuple(ResultRef(task.key) for task in tasks)), kwargs=dict(stale=stale, refreshing=refreshing),
    )
    return Expansion(tasks, gather)


def _selection_identity(sites):
    """Digest of one round's selected sites: each contig's selected positions and directions."""
    return json_digest(tuple((site["contig"], array_digest(np.asarray(site["site_error"]["position"])),
                              array_digest(np.asarray(site["site_error"]["direction"]))) for site in sites))


def _merge_share_knots(old, new, requested):
    """Accumulate knots and update window support only for rows scored in this pass."""
    counts = np.where(requested[0], new["sample_windows"], old["sample_windows"])
    return dict(new, rows=np.where(requested, new["rows"], old["rows"]),
                sample_windows=tuple(map(int, counts)), supported=int(counts.sum()))


def _gather_share_pass(root, resolved, maps, outlier, baselines, previous, number, seconds,
                       pass_number, requested, tested, sites, errors, fits, accumulated, brackets, timings, results, *,
                       stale=None, refreshing=False):
    from ...science.painting import share_estimator, share_libraries, share_site_error

    began = perf_counter()
    config = resolved.parameters.painting
    n_samples = len(previous[1])
    seconds += fsum(result["seconds"] for result in results)
    timing = dict(timings[-1])
    timing["score_cpu_seconds"] += fsum(result["cpu_seconds"] for result in results)
    timing["score_passes"] += 1
    timing["evaluated_knots"] += (len(share_estimator.candidates()) * n_samples if requested is None
                                  else int(requested.sum()))
    timings = (*timings[:-1], timing)
    latest = {result["contig"]: result for result in results}
    if requested is not None:
        for contig, old in accumulated.items():
            latest[contig] = _merge_share_knots(old, latest[contig], requested)
        tested = requested if tested is None else tested | requested

    shards = [latest.get(shard["contig"], shard) for shard in baselines]
    profile = share_profile(shards, n_samples)
    mask = np.ones(np.shape(profile["samples"]), dtype=bool) if requested is None else tested
    current, se, peaks, missing = share_libraries.bracket_gather(shards, profile, mask, map_work=threaded_each)
    if requested is None and tested is not None:
        local_shards = [accumulated.get(shard["contig"], shard) for shard in baselines]
        local_profile = share_profile(local_shards, n_samples)
        local, local_se, _, more = share_libraries.bracket_gather(
            local_shards, local_profile, tested, map_work=threaded_each,
        )
        if more.any() or local is None:
            raise InvariantError("terminal share scoring started with an incomplete local bracket")
        tested_delta = np.max(np.abs(np.asarray(profile["samples"])[tested]
                                     - np.asarray(local_profile["samples"])[tested]), initial=0.0)
        delta = share_site_error.changes(local, current)
        timing.update(terminal_bracket_profile_delta=float(tested_delta), terminal_bracket_share_delta=delta,
                      terminal_bracket_se_delta=float(np.max(np.abs(se - local_se), initial=0.0)))
    seconds += perf_counter() - began
    if missing.any():
        missing[0] = missing.any(axis=0)    # Evaluate zero only for samples that need more knots.
        if stale is not None:
            # A carried column that needs any new knot is rescored whole at the current fit, so that no library's
            # profile (or its delete-contig replicates) mixes rows of two fits.
            touched = stale & missing.any(axis=0)
            if touched.any():
                missing[:, touched] |= tested[:, touched]
                stale = stale & ~touched
        return _share_pass(root, resolved, maps, outlier, baselines, previous, number, seconds,
                           pass_number + 1, missing, tested, sites, errors, fits, latest, brackets, timings,
                           stale=stale, refreshing=refreshing)

    fraction = config.share_site_error_jackknife_fraction
    within_tolerance = share_site_error.settled(previous, current, se, fraction)
    selection = _selection_identity(sites)
    sparse = bool(timing["sparse_libraries"])
    # The inputs the next round reads (share_site_error.recurs). Rates and own errors are kept on the latest rows only.
    timing.update(share_within_tolerance=within_tolerance, selection=selection,
                  shares=(float(current[0]), tuple(map(float, current[1]))),
                  rates=np.concatenate([np.asarray(site["site_error"]["rate"], dtype=np.float64) for site in sites]
                                       or [np.zeros(0)]),
                  errors=np.asarray(errors, dtype=np.float64))
    keep = 2 * share_site_error.CYCLE_MAX_PERIOD
    timings = (*({k: v for k, v in row.items() if k not in ("rates", "errors")} for row in timings[:-keep]),
               *timings[-keep:])
    # The stopping test (share_site_error.fixed_point): the same sites as the round before, settled shares and an
    # unchanged training set; the rates and own errors are not tested. (Two settled rounds in a row ran converged runs
    # to the cap: the round that first settles usually follows one that still admitted a site.) Only a full round,
    # whose site fit entered with fresh shares for every library, can stop.
    fixed = len(timings) >= 2 and share_site_error.fixed_point(
        previous, current, se, fraction, timings[-2]["selection"] == selection)
    converged = fixed and not sparse
    # A cycle (share_site_error.cycle_period): every input the next round reads recurs at floating-point precision over
    # two laps of full rounds, so the run stops and publishes this round. A suspected recurrence (any round type) makes
    # the next 2p rounds full, so that the laps can be checked on fresh shares, but only while those rounds fit under the
    # full-round cap; otherwise the rounds are scheduled as without the suspicion.
    period = 0 if fixed else share_site_error.cycle_period(timings)
    suspected = 0 if fixed or period else share_site_error.suspected_period(timings)
    full_rounds = sum(1 for row in timings if not row["sparse_libraries"])
    if suspected and full_rounds + 2 * suspected <= config.share_site_error_rounds:
        timing["verify_until"] = number + 2 * suspected
    verifying = any(row.get("verify_until", 0) > number for row in timings)
    sparse_rounds = len(timings) - full_rounds
    moving = share_site_error.unsettled(previous, current, se, fraction)
    # Sparse rounds only while a full round remains under the cap to verify their outcome, and never straight after a
    # refresh: its recomputed decision hands over to a full round.
    next_sparse = (not fixed and not refreshing and not verifying
                   and 0 < moving.sum() <= max(1, share_site_error.SPARSE_LIBRARY_FRACTION * len(moving))
                   and sparse_rounds < share_site_error.SPARSE_ROUND_LIMIT
                   and full_rounds < config.share_site_error_rounds)
    if sparse and not next_sparse and not refreshing and stale is not None and stale.any():
        # A full round follows, whatever the reason (settled, a changed selection with no library moving, too many
        # moving, the sparse allowance spent): rescore every carried column at this round's site state first, so that
        # round's site fit enters with fresh shares for every library. The decision is then recomputed on fresh shares.
        refresh = np.zeros_like(tested)
        refresh[:, stale] = tested[:, stale]
        refresh[0, stale] = True
        timing["refreshed"] = True
        return _share_pass(root, resolved, maps, outlier, baselines, previous, number, seconds,
                           pass_number + 1, refresh, tested, sites, errors, fits, latest, brackets, timings,
                           stale=None, refreshing=True)
    if not converged and not period:
        carried = None
        if next_sparse:
            rows_tested = tested if tested is not None else np.ones(np.shape(profile["samples"]), dtype=bool)
            carried = (latest, rows_tested, moving)
        if full_rounds < config.share_site_error_rounds:
            return _share_round(root, resolved, maps, outlier, baselines, current, number + 1, seconds, peaks,
                                {site["contig"]: site["site_error"] for site in sites}, errors,
                                brackets=brackets, timings=timings, carried=carried)
    if requested is not None:
        return _share_pass(root, resolved, maps, outlier, baselines, previous, number, seconds,
                           pass_number + 1, None, tested, sites, errors, fits, latest, brackets, timings)

    changes = share_site_error.changes(previous, current)
    if period:
        record_diagnostic(f"WARNING share site-error fit repeats a {period}-round cycle after {number} rounds (two "
                          f"laps of full rounds read the same sites, shares, rates and own errors to floating-point "
                          f"precision; pooled update {changes[0]:.3g}, largest library update {changes[1]:.3g}); "
                          "keeping the last round")
    elif not converged:
        record_diagnostic(f"WARNING share site-error fit reached {number} rounds "
                          f"(pooled update {changes[0]:.3g}, largest library update {changes[1]:.3g}); "
                          "keeping the last round")
    reader, store = task_inputs(root)
    request = records.expected(store, reader.manifest, product="share")
    with claim(store.run, request.key, request.identity, blocking=False) as needed:
        if needed:
            payload = _share_payload(shards, True, n_samples, profile=profile)
            payload.update(
                seconds=seconds, site_error_rounds=number, site_error_converged=converged,
                site_error_cycle_period=period, site_error_share_changes=changes,
                site_error_share_jackknife_se=tuple(map(float, se)),
                site_error=tuple(dict(contig=site["contig"], **site["site_error"]) for site in sites),
                short_read_count_fits=tuple(fits.get(i) for i in range(n_samples)),
                short_read_round_costs=tuple({k: v for k, v in row.items() if k not in ("rates", "errors")}
                                             for row in timings),
            )
            publish(store.run, request.key, request.identity, payload)
    return request.identity


def run(root, product, contig, resolved, maps, ties, *, cores=1):
    reader, store = task_inputs(root)
    manifest = reader.manifest
    file = store.run if contig is None else store.contig(contig)
    config = resolved.parameters.painting

    if product == "reference":
        return _reference_expansion(root, contig, resolved, maps, ties, cores)
    request = records.expected(store, manifest, product=product, contig=contig)
    with claim(file, request.key, request.identity, blocking=False) as needed:
        if needed:
            began = perf_counter()
            analysed = tuple(AnalysisContigs.from_manifest(manifest).included)

            def get(which, c=None):
                q = records.expected(store, manifest, product=which, contig=c)
                saved = resume(store.run if c is None else store.contig(c), q.key, q.identity)
                if saved is None:
                    raise RuntimeError(f"calibration prerequisite missing: {which}/{c}")
                return saved.payload

            if product == "read_setup":
                payload = dict(schema=1, **_read_sharing(store, manifest, contig))
            elif product == "outlier":
                from ..observation import records as observation_records

                small_cohort = len(manifest["sample_ids"]) <= 128
                # Pooling has at most four resident contig readers. With 116
                # libraries, 24 fit threads used 86% of their lease and 268 CPU s
                # versus 66% and 378 CPU s at 76 threads on the same node.
                with thread_team(cap=4 if small_cohort else None) as width, budget_context(CpuBudget.fixed(width)):
                    setups = dict(zip(analysed, threaded_each(lambda c: get("read_setup", c), analysed), strict=True))
                    pilot = observation_records.outlier_rate_blocks(reader, store)
                    cells, references = _pooled_cells(store, manifest, analysed)
                with thread_team(cap=24 if small_cohort else None):
                    fitted = observation_fit.fit(cells, pilot, start_fit=_timed_observation_start)
                rates = fitted.pop("sample_rates")
                rates = () if rates is None else tuple(map(float, rates))
                epsilon = fitted.pop("epsilon")
                # the run's read-state route (owner, 18 Nov): with no library of the run sharing reads, the read
                # model's exact limit is one read class, and the run takes the route without read state throughout
                from .read_state import read_state_route

                read_state = read_state_route(config, [setups[c].get("read_sharing") for c in analysed])
                from .read_state import run_detection

                # the family-wise detection the contigs' read_sharing used (alpha, tests M, z*): recorded for the run
                detection = run_detection(store, manifest, config.read_state) if config.read_classes > 1 else None
                libraries, splits, warnings = [], [], []
                if detection is not None:
                    from .read_state import detection_margins

                    # each library's largest excess / SE and each candidate split's contrast against z* (signed
                    # margins); a warning line for any decision within a factor of two of z*
                    found = [(c, setups[c].get("read_libraries") or {}) for c in analysed]
                    libraries, splits, warnings = detection_margins(
                        [(c, v.get("libraries"), v.get("splits")) for c, v in found], detection, read_state,
                        config.read_state.library_survival_tolerance)
                    for line in warnings:
                        record_diagnostic("WARNING " + line)
                payload = dict(
                    schema=1, robustness_epsilon=epsilon, **fitted, reference_epsilon=pilot,
                    reference_folds={c: {k: v for k, v in header.items() if k != "offsets"}
                                     for c, header in zip(analysed, references, strict=True)},
                    read_state=read_state, read_detection=detection, read_libraries=tuple(libraries),
                    read_splits=tuple(splits), read_warnings=tuple(warnings),
                    sample_rates=rates, sample_rate_at_top=tuple(
                        high >= config.exclusion_epsilon_flag for _, high in fitted["sample_rate_profile"]
                    ),
                    seconds=perf_counter() - began,
                )
            elif product == "share":
                from ...science.painting import share_libraries

                outlier = get("outlier")
                read = outlier["read_state"] == "on"
                n_samples = len(manifest["sample_ids"])
                if contig is not None:
                    if read:
                        scored, _ = fit_share(
                            root, contig, resolved, maps,
                            read_state=outlier["read_detection"], epsilon=outlier["robustness_epsilon"],
                            allele_misread=outlier["allele_misread"],
                        )
                    else:
                        scored = dict(windows=0, rows=(), supported=0)
                    payload = dict(schema=1, contig=contig, **scored, seconds=perf_counter() - began)
                else:
                    shards = threaded_each(lambda c: get("share", c), analysed)
                    if read and any(shard.get("short_read_support", False) for shard in shards):
                        profile = share_profile(shards, n_samples)
                        full = np.ones(np.shape(profile["samples"]), dtype=bool)
                        previous, _, peaks, _ = share_libraries.bracket_gather(
                            shards, profile, full, map_work=threaded_each,
                        )
                        return _share_round(root, resolved, maps, outlier, shards, previous, 1,
                                            perf_counter() - began, peaks)
                    payload = _share_payload(shards, read, n_samples)
                    payload.update(site_error_rounds=0, seconds=perf_counter() - began)
            else:
                outlier = get("outlier")
                auto = resolved.parameters.estimate_foreign_read_share
                share = get("share") if auto and config.read_classes > 1 else dict(
                    estimate=config.foreign_read_share, mode="unavailable" if auto else "declared",
                )
                contigs = [get("divisor", c) for c in analysed]
                read = outlier.get("read_state", "on") == "on" and config.read_classes > 1
                divisor, path, pooled = _strengths(config, read, contigs)
                payload = dict(
                    schema=1,
                    robustness_epsilon=outlier["robustness_epsilon"],
                    allele_misread=outlier["allele_misread"],
                    foreign_read_share=share.get("operational_share", share["estimate"]),
                    sample_read_shares=tuple(row["operational_share"] for row in share.get("libraries", ())),
                    foreign_read_share_profile={k: v for k, v in share.items() if k not in ("schema", "site_error")},
                    read_state=outlier.get("read_state", "on"),
                    read_detection=outlier.get("read_detection"),
                    read_libraries=tuple(outlier.get("read_libraries", ())),
                    read_splits=tuple(outlier.get("read_splits", ())),
                    read_warnings=tuple(outlier.get("read_warnings", ())),
                    allele_misread_se=outlier["allele_misread_se"],
                    eps_d_correlation=outlier["eps_d_correlation"],
                    sandwich=outlier["sandwich"],
                    starts=outlier["starts"],
                    starts_agreement=outlier["starts_agreement"],
                    observed_cells=outlier["observed_cells"],
                    unresolved=outlier["unresolved"],
                    sample_rate_unresolved=outlier["sample_rate_unresolved"],
                    allele_misread_at_bound=outlier["allele_misread_at_bound"],
                    epsilon_at_bound=outlier["epsilon_at_bound"],
                    # Nominal independent-cell likelihood limits. Shared reads can severely reduce coverage.
                    boundary_profile=outlier["boundary_profile"],
                    sample_rate_profile=outlier["sample_rate_profile"],
                    reference_epsilon=outlier["reference_epsilon"],
                    reference_folds=outlier["reference_folds"],
                    sample_ids=tuple(manifest["sample_ids"]),
                    sample_rates=tuple(outlier.get("sample_rates", ())),
                    sample_rate_at_top=tuple(outlier.get("sample_rate_at_top", ())),
                    confidence_divisor=divisor,
                    path_divisor=path,
                    confidence_correlation=science.correlation(divisor, config.reference_snps_per_bin),
                    path_correlation=science.correlation(path, config.reference_snps_per_bin),
                    divisor_pooled=pooled,
                    divisor_contigs=contigs,
                    seconds=perf_counter() - began,
                )
            publish(file, request.key, request.identity, payload)
    return request.identity


def task(key, context, *, gather_only=False):
    product = PRODUCTS[key.stage]
    contig = None if key.scope == "run" else key.scope
    config = context.resolved.parameters.painting
    if product == "divisor_fit":
        pilot, _, material, grid = divisor_plan(context.root, context.resolved, context.maps)
        fold_text, _, value = key.round.partition("-")
        fold = int(fold_text)
        if not 0 <= fold < config.calibration_folds:
            raise SettingsError(f"--fold must be between 0 and {config.calibration_folds - 1}")
        if contig not in material or not grid:
            raise SettingsError(f"{contig}: no divisor fits on the recorded calibration route")
        if value:
            divisor = float(value)
            if divisor not in grid:
                raise SettingsError(f"--divisor {divisor} is outside the active grid {grid}")
            grid = (divisor,)
        return _divisor_task(
            key, context.root, context.resolved, context.maps, context.ties, pilot, fold, grid, context.cores,
        )
    outputs = (RecordKey(key.scope, records.KEYS[product]),)
    if product == "divisor":
        return Task(
            key, run_divisor, (context.root, contig, context.resolved, context.maps, context.ties),
            kwargs=dict(cores=context.cores, gather_only=gather_only), outputs=outputs,
        )
    threads = READ_SHARE_CORES if product == "share" and contig is not None else 1
    if product == "outlier":
        threads = context.cores
    return Task(
        key,
        run,
        (context.root, product, contig, context.resolved, context.maps, context.ties),
        kwargs=dict(cores=context.cores),
        outputs=outputs,
        resources=ResourceRequest(1, max(1, min(context.cores, threads))),
    )
