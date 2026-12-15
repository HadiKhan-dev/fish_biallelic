"""CPU-budgeted per-contig fits and durable calibration reductions."""

from contextlib import ExitStack
from functools import partial
from itertools import batched
from math import fsum
from time import perf_counter, process_time

import numpy as np

from ...contracts.contigs import AnalysisContigs
from ...contracts.panels import materialise_released
from ...core.concurrency import threaded_each
from ...core.errors import InvariantError, SettingsError
from ...engine.cpu import CpuBudget, budget_context, thread_team
from ...engine.memory import MEMORY_SOFT_FRACTION, current_governor
from ...engine.records import record_diagnostic
from ...engine.runtime import memory_pressure
from ...science.painting import calibration as science
from ...science.painting import observation_fit
from ...science.shared.cohort import GenotypePredictions
from ...store.protocol import claim, publish, read_items, resume
from ..framework import Expansion, RecordKey, ResourceRequest, Task, TaskKey
from ..inputs.products import required_product, task_inputs
from . import calibration_records as records

PRODUCTS = dict(
    calibration_read_setup="read_setup",
    calibration_reference="reference",
    calibration_outlier="outlier",
    calibration_divisor="divisor",
    calibration_divisor_fit="divisor_fit",
    calibration="calibration",
)
# Without the read state, one task fits a fold's candidate divisors in sequence on one fold view
# (science.painting.calibration.divisor_scores): the contig's evidence is read, its weight-one emissions are built
# and its hidden cells are gathered once and served to every candidate, with the same values as a fit per candidate.
# A task per (fold, candidate) held its own copy of that view: the 81 one-CPU fits of an 80-sample, three-contig
# design grew 3.2 to 4.5 GB each, started in one dispatch wave at 73 of 250 GB and took the job over its memory
# (4.24 paper longbc, 27 Nov). The fold's kernels run over an eight-sample batch on eight CPUs, so a node holds at
# most cores / 8 fold views at once.
DIVISOR_FOLD_CORES = 8


def _fit(root, contig, resolved, maps, cores, function, *, allele_misread=0.0, **options):
    """Return a fit's value and elapsed seconds on the final assembly and evidence windows (the scalar emissions:
    the divisor grid runs only without the read state, and the reference folds predict held-out genotypes).

    ``cores`` sets the requested sample batch. The scheduler controls the kernel team.
    """
    from ...contracts.roles import require_schema
    from ..assembly import records as assembly_records
    from ..discovery import records as discovery_records
    from ..evidence import records as evidence_records
    from ..relatedness.working_map import working_maps
    from .evidence_windows import WindowEvidence, _at_batch_boundary, windowed_emissions

    began = perf_counter()
    reader, store = task_inputs(root)
    manifest = reader.manifest
    assembled = required_product(reader, assembly_records, "assembly", contig)
    ev = evidence_records.expected(store, manifest, product="evidence", contig=contig)
    batch = max(1, cores)
    painting = resolved.parameters.painting
    file = store.contig(contig)
    panels = materialise_released(assembled.components, assembled.prepared)
    # A23-S3: read compact header + resident likelihoods/observed directly without opening unused WindowArrays.
    found = read_items(
        file, "evidence", ev.identity, ("schema", "contig", "sample_ids", "payload_identity", "loo_frequencies")
    )
    if found is None:
        raise InvariantError("painting calibration requires the evidence record")
    payload = found.payload
    require_schema(payload, evidence_records.SCHEMA)
    likelihoods = evidence_records.load_likelihoods(file, expected_identity=ev.identity)
    observed = evidence_records.load_observed(file, expected_identity=ev.identity, likelihoods=likelihoods)
    source = WindowEvidence(
        payload["contig"],
        tuple(payload["sample_ids"]),
        likelihoods,
        observed,
        payload["payload_identity"],
        np.asarray(payload["loo_frequencies"], dtype=np.float32),
    )
    builder = partial(
        _at_batch_boundary,
        partial(windowed_emissions, sample_tile=batch, cohort=source.loo_frequencies, allele_misread=allele_misread),
        batch,
    )
    if function in (science.divisor_unit, science.divisor_scores):
        options["allele_misread"] = allele_misread
    if function is science.reference_fold:
        sharing = evidence_records.load_read_sharing(file, ev.identity)
        options["read_sharing_reach_bp"] = 0 if sharing is None else int(sharing.consumer_curve()[2])
    # Initial BACKGROUND mass for per-component MAP-EM refinement in every model fit: discovery's contig
    # unexplained-copy estimate (matching painting).
    options["copy_mass"] = discovery_records.copy_mass(store, manifest, contig).mass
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
    from .read_state import READ_STATE_ON, read_state_route

    reader, store = task_inputs(root)
    config = resolved.parameters.painting
    included = resolved.analysis.included
    read = read_state_route(config) == READ_STATE_ON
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


def _strengths(config, read, contigs):
    """Pool the scalar held-out scores and select the two strengths with the existing tie rule."""
    if read:
        return float(config.confidence_divisor), float(config.path_divisor), ()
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
            (sites, own), seconds = _fit(
                root, contig, resolved, maps, team, science.reference_fold, epsilon=epsilon,
                fold=fold, folds=resolved.parameters.painting.observation_fit_folds, reverse=ties.reverse,
                divisor=divisor,
            )
            publish(file, request.key, request.identity, dict(
                schema=1, sites=sites, own=own, seconds=seconds, cpu_seconds=process_time() - cpu,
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
    """Gather the dosage predictions of disjoint reference folds."""
    columns = np.concatenate([part["sites"] for part in parts])
    order = np.argsort(columns, kind="stable")
    sites = columns[order]
    if np.any(sites[1:] == sites[:-1]):
        raise InvariantError(f"{contig}: a selected site was predicted twice")
    own = np.ascontiguousarray(np.concatenate([part["own"] for part in parts], axis=1)[:, order])
    sums = own.sum(axis=0, dtype=np.float64)
    return GenotypePredictions(sites, own, sums)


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
            predictions = gather_reference_predictions(parts, contig)
            sites, own, sums = predictions.sites, predictions.own, predictions.sums
            fold_seconds = tuple((float(part["seconds"]), float(part["cpu_seconds"])) for part in parts)
            del parts
            evidence_id = evidence_records.expected(store, manifest, product="evidence", contig=contig).identity
            gl = evidence_records.load_likelihoods(file, expected_identity=evidence_id)
            observed = evidence_records.load_observed(file, expected_identity=evidence_id, likelihoods=gl)
            # A23-P5: omit redundant 193.5 MB/chr int64 positions array; _pooled_cells reconstructs positions
            # directly from compact int32 markers + evidence/positions.
            cells = observation_fit.collect_cells(gl, observed, sites, own, sums, team, positions=None)
            publish(file, request.key, request.identity, dict(
                schema=1, sites=sites, own=own, sums=sums, coefficients=cells.coefficients, offsets=cells.offsets,
                markers=cells.markers, fold_seconds=fold_seconds,
                seconds=perf_counter() - wall, cpu_seconds=process_time() - cpu,
            ))
    return request.identity


def _reference_expansion(root, contig, resolved, maps, ties, cores):
    reader, store = task_inputs(root)
    request = records.expected(store, reader.manifest, product="reference", contig=contig)
    if read_items(store.contig(contig), request.key, request.identity, ("schema",)) is not None:
        return request.identity
    from .read_state import READ_STATE_ON, read_state_route

    manifest = reader.manifest
    config = resolved.parameters.painting
    contigs = tuple(AnalysisContigs.from_manifest(manifest).included)
    read = read_state_route(config) == READ_STATE_ON
    scores = () if read else [_stored(store, manifest, "divisor", c) for c in contigs]
    divisor, _, _ = _strengths(config, read, scores)
    folds = range(config.observation_fit_folds)
    team = min(DIVISOR_FOLD_CORES, max(1, cores // len(folds)))
    # A23-P6 / A35-06: size fold_team to fill the node when total (contigs * folds) < cores instead of pinning 1t.
    small_team = max(1, min(DIVISOR_FOLD_CORES, cores // max(1, len(contigs) * len(folds))))
    fold_team = small_team if len(manifest["sample_ids"]) <= 128 else team
    tasks = tuple(Task(
        TaskKey("calibration_reference", "fold", contig, str(fold)), _reference_fold,
        (root, contig, resolved, maps, ties, fold, divisor), resources=ResourceRequest(fold_team, fold_team),
        thread_argument="team", outputs=(RecordKey(contig, records.reference_fold_key(fold)),),
    ) for fold in folds)
    # A23-P6: gather is mostly I/O + single-contig collect_cells; keep ResourceRequest elastic instead of fixed (team, team).
    gather_cap = max(1, min(4, team))
    gather = Task(
        TaskKey("calibration_reference", "gather", contig), _gather_reference, (root, contig, folds),
        depends_on=tuple(task.key for task in tasks), resources=ResourceRequest(1, gather_cap), thread_argument="team",
    )
    return Expansion(tasks, gather)


OUTLIER_STREAM_THRESHOLD_BYTES = 2 << 30


def _pooled_cells(store, manifest, contigs, *, stream_threshold_bytes: int = OUTLIER_STREAM_THRESHOLD_BYTES):
    """Load each coefficient shard once and group it into disjoint sample spans, or stream per contig above threshold."""
    headers = threaded_each(
        lambda c: _stored(store, manifest, "reference", c, fields=("offsets", "fold_seconds", "seconds", "cpu_seconds")),
        contigs,
    )
    shard_counts = [np.diff(row["offsets"]) for row in headers]
    counts = np.sum(shard_counts, axis=0, dtype=np.int64)
    offsets = np.r_[0, counts.cumsum()]
    fine_width = observation_fit.SANDWICH_WINDOWS_BP[0]
    coarse_width = observation_fit.SANDWICH_WINDOWS_BP[-1]
    ratio = coarse_width // fine_width
    int32_max = int(np.iinfo(np.int32).max)

    def load_coefficients(contig):
        shard = _stored(store, manifest, "reference", contig, fields=("coefficients",))
        return np.asarray(shard["coefficients"], dtype=np.float64)

    def load(contig):
        if store is not None:
            from ..evidence import records as evidence_records

            shard = _stored(store, manifest, "reference", contig, fields=("coefficients", "markers"))
            ev = evidence_records.expected(store, manifest, product="evidence", contig=contig)
            ev_pos = evidence_records.load_arrays(
                store.contig(contig), ("positions",), expected_identity=ev.identity
            )["positions"]
            return dict(coefficients=shard["coefficients"], markers=shard["markers"], evidence_positions=ev_pos)
        return _stored(store, manifest, "reference", contig, fields=("coefficients", "positions"))

    # A36-11: above stream_threshold_bytes on multi-contig runs, stream per-contig sufficient statistics
    # instead of concurrently materialising float64[M, 4] + int32[M] (~67 GiB at N=300). When the caller
    # leaves the default threshold, scale it up to 40% of live available RAM so moderate WGS cohorts
    # (e.g. bc8 ~6-8 GiB, TroMau ~10-15 GiB) stay resident instead of re-decompressing shards every
    # L-BFGS-B iteration (~19x faster) while large N=300 cohorts still stream cleanly.
    total_cells = int(offsets[-1])
    pooled_bytes = total_cells * (4 * np.dtype(np.float64).itemsize + np.dtype(np.int32).itemsize)
    threshold = int(stream_threshold_bytes)
    if threshold == OUTLIER_STREAM_THRESHOLD_BYTES:
        pressure = memory_pressure()
        governor = current_governor()
        avail = 0
        if pressure is not None:
            used, limit, available = pressure
            if governor is not None:
                limit = min(limit, governor.limit)
            avail = max(0, min(available, int(MEMORY_SOFT_FRACTION * limit) - max(used, limit - available)))
        elif governor is not None:
            used, limit = governor.pressure_sample()
            avail = max(0, int(MEMORY_SOFT_FRACTION * limit) - used)
        if avail > 0:
            threshold = max(threshold, int(0.4 * avail))
    if len(contigs) > 1 and total_cells > 0 and pooled_bytes > threshold:
        active = [
            (contig, np.asarray(header["offsets"], dtype=np.int64))
            for contig, header in zip(contigs, headers, strict=True)
            if int(header["offsets"][-1]) > int(header["offsets"][0])
        ]

        def _stream_coeffs(idx: int):
            contig, local_offsets = active[idx]
            return load_coefficients(contig), local_offsets

        def _stream_blocks(idx: int):
            contig, local_offsets = active[idx]
            shard = load(contig)
            coeffs = np.asarray(shard["coefficients"], dtype=np.float64)
            lo_all, hi_all = int(local_offsets[0]), int(local_offsets[-1])
            if "positions" in shard:
                active_pos = np.asarray(shard["positions"][lo_all:hi_all], dtype=np.int64)
                full_pos = np.asarray(shard["positions"], dtype=np.int64)
                ev_pos = None
                shard_markers = None
            else:
                ev_pos = np.asarray(shard["evidence_positions"], dtype=np.int64)
                shard_markers = shard["markers"]
                active_pos = ev_pos[shard_markers[lo_all:hi_all]]
                full_pos = None
            pos_min, pos_max = int(active_pos.min()), int(active_pos.max())
            n_slots = ratio * ((pos_max - pos_min) // coarse_width + 1)
            if n_slots - 1 > int32_max:
                raise OverflowError(
                    f"calibration fine_blocks index {n_slots - 1} exceeds int32 maximum {int32_max}"
                )
            fb = np.empty(len(coeffs), dtype=np.int32)
            for lo, hi in zip(local_offsets[:-1], local_offsets[1:], strict=True):
                if hi <= lo:
                    continue
                pos_slice = ev_pos[shard_markers[lo:hi]] if ev_pos is not None else full_pos[lo:hi]
                fb_slice, _ = observation_fit.symmetric_fine_blocks(
                    pos_slice, pos_min, pos_max, fine_width, coarse_width
                )
                fb[lo:hi] = fb_slice
            return coeffs, local_offsets, fb, n_slots

        return (
            observation_fit.StreamedCells(
                offsets=offsets,
                n_contigs=len(active),
                load_coefficients=_stream_coeffs,
                load_blocks=_stream_blocks,
            ),
            headers,
        )

    cursor = offsets[:-1].copy()
    coefficients = np.empty((offsets[-1], 4), dtype=np.float64)
    fine_blocks = np.empty(offsets[-1], dtype=np.int32)

    def scatter(part):
        shard, local_offsets, starts, fine_origin, pos_min, pos_max = part
        shard_coeffs = shard["coefficients"]
        ev_pos = shard.get("evidence_positions")
        if ev_pos is not None:
            ev_pos = np.asarray(ev_pos, dtype=np.int64)
            shard_markers = shard["markers"]
        else:
            shard_pos = shard["positions"]
        for start, lo, hi in zip(starts, local_offsets[:-1], local_offsets[1:], strict=True):
            if hi <= lo:
                continue
            stop = start + hi - lo
            coefficients[start:stop] = shard_coeffs[lo:hi]
            if ev_pos is not None:
                pos_slice = ev_pos[shard_markers[lo:hi]]
            else:
                pos_slice = np.asarray(shard_pos[lo:hi], dtype=np.int64)
            # A37-11: mirror-symmetric centered fine blocks per contig (coarse-aligned so no block crosses contigs).
            fb_slice, _ = observation_fit.symmetric_fine_blocks(pos_slice, pos_min, pos_max, fine_width, coarse_width)
            fine_blocks[start:stop] = fb_slice + fine_origin

    fine_origin = 0
    # A36-11: lower batch_size cutoff from 1 GiB to 256 MiB so large shards (e.g. 740 MiB/chr on bc8) stream 1
    # contig at a time instead of holding 4x = 3.7 GiB transient shards simultaneously.
    largest = max((int(row["offsets"][-1]) for row in headers), default=0)
    cell_bytes = coefficients.itemsize * coefficients.shape[1] + (
        np.dtype(np.int32).itemsize if store is not None else np.dtype(np.int64).itemsize
    )
    batch_size = 4 if largest * cell_bytes <= (256 << 20) else 1
    for batch in batched(zip(contigs, headers, shard_counts, strict=True), batch_size):
        shards = [load(batch[0][0])] if len(batch) == 1 else threaded_each(load, (c for c, _, _ in batch))
        parts = []
        for shard, (_, header, lengths) in zip(shards, batch, strict=True):
            local_offsets = header["offsets"]
            lo_all = int(local_offsets[0])
            hi_all = int(local_offsets[-1])
            if hi_all > lo_all:
                if "positions" in shard:
                    active_pos = shard["positions"][lo_all:hi_all]
                else:
                    ev_pos = np.asarray(shard["evidence_positions"], dtype=np.int64)
                    active_pos = ev_pos[shard["markers"][lo_all:hi_all]]
                pos_min = int(active_pos.min())
                pos_max = int(active_pos.max())
                span_bp = pos_max - pos_min
                # Align each contig to the coarse physical sandwich width so no block crosses a contig boundary.
                next_origin = fine_origin + ratio * (span_bp // coarse_width + 1)
                if next_origin - 1 > int32_max:
                    raise OverflowError(
                        f"pooled calibration fine_blocks index {next_origin - 1} exceeds int32 maximum {int32_max}"
                    )
                parts.append((shard, local_offsets, cursor.copy(), fine_origin, pos_min, pos_max))
                fine_origin = next_origin
            cursor += lengths
        if len(parts) == 1:
            scatter(parts[0])
        elif parts:
            threaded_each(scatter, parts)
        del shards, parts, shard
    return observation_fit.Cells(coefficients, offsets, fine_blocks=fine_blocks), headers


def _timed_observation_start(cells, start, observed):
    wall, cpu = perf_counter(), process_time()
    theta, diagnostics = observation_fit._fit_start(cells, start, observed)
    diagnostics.update(seconds=perf_counter() - wall, cpu_seconds=process_time() - cpu)
    return theta, diagnostics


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
                return _stored(store, manifest, which, c)

            if product == "read_setup":
                payload = dict(schema=1, **_read_sharing(store, manifest, contig))
            elif product == "outlier":
                from ..observation import records as observation_records

                small_cohort = len(manifest["sample_ids"]) <= 128
                # Pooling has at most four resident contig readers. With 116
                # libraries, 24 fit threads used 86% of their lease and 268 CPU s
                # versus 66% and 378 CPU s at 76 threads on the same node.
                with thread_team(cap=4 if small_cohort else None) as width, budget_context(CpuBudget.fixed(width)):
                    setups = (
                        dict(zip(analysed, threaded_each(lambda c: get("read_setup", c), analysed), strict=True))
                        if config.read_classes > 1
                        else {}
                    )
                    pilot = observation_records.outlier_rate_blocks(reader, store)
                    cells, references = _pooled_cells(store, manifest, analysed)
                with thread_team(cap=24 if small_cohort else None):
                    fitted = observation_fit.fit(cells, pilot, start_fit=_timed_observation_start)
                del cells
                rates = fitted.pop("sample_rates")
                rates = () if rates is None else tuple(map(float, rates))
                epsilon = fitted.pop("epsilon")
                # the run's read-state route follows read_classes alone (owner, 29 Nov): a run whose libraries show
                # no read sharing is the zero-survival case of the same chain, not a route without read state
                from .read_state import read_state_route

                read_state = read_state_route(config)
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
            else:
                outlier = get("outlier")
                contigs = [get("divisor", c) for c in analysed]
                read = outlier.get("read_state", "on") == "on" and config.read_classes > 1
                divisor, path, pooled = _strengths(config, read, contigs)
                payload = dict(
                    schema=1,
                    robustness_epsilon=outlier["robustness_epsilon"],
                    allele_misread=outlier["allele_misread"],
                    # declared, never estimated: one share for every library ([painting] foreign_read_share)
                    foreign_read_share=float(config.foreign_read_share),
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
                    confidence_correlation=science.correlation(divisor),
                    path_correlation=science.correlation(path),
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
    threads = context.cores if product == "outlier" else (min(context.cores, 4) if product == "read_setup" else 1)
    return Task(
        key,
        run,
        (context.root, product, contig, context.resolved, context.maps, context.ties),
        kwargs=dict(cores=context.cores),
        outputs=outputs,
        resources=ResourceRequest(1, max(1, min(context.cores, threads))),
    )
