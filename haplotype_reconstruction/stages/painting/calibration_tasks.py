"""CPU-budgeted per-contig fits and durable calibration reductions."""

from collections import OrderedDict
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from itertools import batched
from math import fsum
import os
import threading
from time import perf_counter, process_time

import numpy as np

from ...contracts.panels import materialise_released
from ...core.concurrency import threaded_each
from ...core.errors import InvariantError, SettingsError
from ...engine.cpu import CpuBudget, budget_context, thread_team
from ...engine.memory import MEMORY_SOFT_FRACTION, current_governor
from ...engine.records import record_diagnostic
from ...engine.runtime import memory_pressure
from ...science.painting import calibration as science
from ...science.painting import observation_fit
from ...science.painting.parameters import READ_STATE_BATCH_BYTES
from ...science.shared.cohort import GenotypePredictions
from ...store.container import CheckpointFile
from ...store.protocol import claim, publish, read_items, resume
from ..framework import (
    Expansion, RecordKey, ResourceRequest, Task, TaskKey,
    claim_and_publish, claim_or_load, gather_expansion, read_matching_header, record_keys, require_record,
)
from ..inputs.products import required_product, task_inputs
from ..record_support import included_contigs, path_dev_ino, scoped_map, stamp_scope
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


def _reference_batch_limit(states, bins, requested):
    """Keep the sample tiles stable across EM iterations, within this worker's share of memory."""
    from .headroom import _decoder_bytes, _read_headroom

    available = min(READ_STATE_BATCH_BYTES, _read_headroom(requested))
    return max(1, min(requested, available // _decoder_bytes(states, bins.n_bins)))


def _fit(root, contig, resolved, maps, cores, function, *, allele_misread=0.0, **options):
    """Return a fit's value and elapsed seconds on the final assembly and evidence windows (the scalar emissions:
    the divisor grid runs only without the read state, and the reference folds predict held-out genotypes).

    ``cores`` sets the requested sample batch. The scheduler controls the kernel team.
    """
    from ..assembly import records as assembly_records
    from ..discovery import records as discovery_records
    from ..evidence import records as evidence_records
    from ..relatedness.working_map import working_map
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
    payload = read_matching_header(
        file, "evidence", ev.identity, ("contig", "sample_ids", "payload_identity", "loo_frequencies"),
        schemas=evidence_records.SCHEMA,
    )
    if payload is None:
        raise InvariantError("painting calibration requires the evidence record")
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
    builder = partial(windowed_emissions, sample_tile=batch, cohort=source.loo_frequencies, allele_misread=allele_misread)
    if function in (science.divisor_unit, science.divisor_scores):
        options["allele_misread"] = allele_misread
        builder = partial(_at_batch_boundary, builder, batch)
    if function is science.reference_fold:
        from ...engine.cpu import claim_threads

        # Claim outside the emissions cache so that later iterations can also use freed CPUs.
        options["batch_limit"] = _reference_batch_limit
        options["before_batch"] = lambda width: claim_threads(max_threads=width)
        sharing = evidence_records.load_read_sharing(file, ev.identity)
        options["read_sharing_reach_bp"] = 0 if sharing is None else int(sharing.consumer_curve()[2])
    # Initial BACKGROUND mass for per-component MAP-EM refinement in every model fit: discovery's contig
    # unexplained-copy estimate (matching painting).
    options["copy_mass"] = discovery_records.copy_mass(store, manifest, contig).mass
    value = function(
        panels,
        source,
        painting,
        working_map(store, manifest, maps, contig),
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

    def _build():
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
        return dict(schema=1, contig=contig, rows=tuple(rows), skipped=not grid,
                    seconds=fsum(times) if grid else perf_counter() - began)

    return claim_and_publish(file, request.key, request.identity, _build)


def _divisor_task(key, root, resolved, maps, ties, pilot, fold, grid, cores=1):
    # One candidate (a step command's --divisor) is a single-threaded unit; a fold's candidates share one fold view
    # on DIVISOR_FOLD_CORES CPUs (its sample batch), or on ``cores`` when that is fewer.
    width = 1 if len(grid) == 1 else max(1, min(int(cores), DIVISOR_FOLD_CORES))
    return Task(
        key, publish_divisor_fits,
        (root, key.scope, resolved, maps, ties, pilot, 0.0, fold, grid),
        outputs=record_keys(key.scope, [records.fit_key(fold, value) for value in grid]),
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


_DIVISOR_POOLED_LOCK = threading.Lock()
_DIVISOR_POOLED_CACHE: OrderedDict[tuple, tuple[float, float, tuple]] = OrderedDict()
_DIVISOR_POOLED_MAX = 32


def _strengths(config, read, contigs):
    """Pool the scalar held-out scores and select continuous strengths in log-divisor space (D08-05)."""
    if read:
        return float(config.confidence_divisor), float(config.path_divisor), ()
    grid = sorted(set(config.divisor_grid))
    if len(grid) == 1:
        return float(grid[0]), float(grid[0]), ()
    densities = {d: [] for d in grid}
    paths = {d: [] for d in grid}
    cells = {d: 0 for d in grid}
    for v in contigs:
        for row in v["rows"]:
            d = row[0]
            if d in cells:
                densities[d].append(row[2])
                cells[d] += row[3]
                paths[d].append(row[4])
    pooled = tuple((float(d), fsum(densities[d]), cells[d], fsum(paths[d])) for d in grid)
    if all(row[2] == 0 for row in pooled):
        return float(grid[0]), float(grid[0]), pooled
    confidence = science.smooth_divisor(grid, [row[1] for row in pooled])
    path = science.smooth_divisor(grid, [row[3] for row in pooled])
    return confidence, path, pooled


def _load_or_publish_divisor_strengths(store, manifest, config, contigs):
    """Pool scalar divisor records once into ``store.run`` so C reference expansions avoid C^2 reads (ACT-45)."""
    grid = sorted(set(config.divisor_grid))
    if len(grid) == 1:
        return float(grid[0]), float(grid[0]), ()
    run_file = getattr(store, "run", None)
    if not isinstance(run_file, CheckpointFile):
        with stamp_scope():
            scores = scoped_map(lambda c: _stored(store, manifest, "divisor", c), contigs)
        return _strengths(config, False, scores)
    pooled_id = records.divisor_pooled_identity(store, manifest)
    key = records.divisor_pooled_key(pooled_id)
    run_path = getattr(run_file, "path", None)
    dev_ino = None if run_path is None else path_dev_ino(run_path)
    cache_key = (
        None
        if dev_ino is None
        else (os.path.realpath(str(run_path)), dev_ino, getattr(run_file, "prefix", None), pooled_id)
    )
    if cache_key is not None:
        with _DIVISOR_POOLED_LOCK:
            hit = _DIVISOR_POOLED_CACHE.get(cache_key)
            if hit is not None:
                _DIVISOR_POOLED_CACHE.move_to_end(cache_key)
                return hit

    def _decode():
        payload = require_record(run_file, key, pooled_id, error=f"calibration prerequisite missing: {key}")
        return (
            float(payload["confidence"]),
            float(payload["path"]),
            tuple(tuple(row) for row in payload["pooled"]),
        )

    def _compute():
        with stamp_scope():
            scores = scoped_map(lambda c: _stored(store, manifest, "divisor", c), contigs)
        confidence, path_val, pooled = _strengths(config, False, scores)
        publish(run_file, key, pooled_id, dict(schema=1, confidence=confidence, path=path_val, pooled=pooled))
        return confidence, path_val, pooled

    try:
        result = claim_or_load(run_file, key, pooled_id, load=_decode, compute=_compute, blocking=True)
    except (OSError, PermissionError):
        with stamp_scope():
            scores = scoped_map(lambda c: _stored(store, manifest, "divisor", c), contigs)
        return _strengths(config, False, scores)
    dev_ino_after = None if run_path is None else path_dev_ino(run_path)
    if dev_ino_after is not None:
        store_key = (os.path.realpath(str(run_path)), dev_ino_after, getattr(run_file, "prefix", None), pooled_id)
        with _DIVISOR_POOLED_LOCK:
            _DIVISOR_POOLED_CACHE[store_key] = result
            _DIVISOR_POOLED_CACHE.move_to_end(store_key)
            while len(_DIVISOR_POOLED_CACHE) > _DIVISOR_POOLED_MAX:
                _DIVISOR_POOLED_CACHE.popitem(last=False)
    return result


def _reference_fold(root, contig, resolved, maps, ties, fold, divisor, *, capacity):
    from ..observation import records as observation_records

    reader, store = task_inputs(root)
    manifest = reader.manifest
    file = store.contig(contig)
    request = records.expected(store, manifest, product="reference_fold", contig=contig, fold=fold)

    def _build():
        cpu = process_time()
        epsilon = observation_records.outlier_rate_blocks(reader, store)
        (sites, own), seconds = _fit(
            root, contig, resolved, maps, capacity, science.reference_fold, epsilon=epsilon,
            fold=fold, folds=resolved.parameters.painting.observation_fit_folds, reverse=ties.reverse,
            divisor=divisor,
        )
        return dict(schema=1, sites=sites, own=own, seconds=seconds, cpu_seconds=process_time() - cpu)

    return claim_and_publish(file, request.key, request.identity, _build)


def _stored(store, manifest, product, contig=None, *, fold=None, fields=None):
    request = records.expected(store, manifest, product=product, contig=contig, fold=fold)
    file = store.run if contig is None else store.contig(contig)
    error = f"calibration prerequisite missing: {product}/{contig}"
    if fields is None:
        return require_record(file, request.key, request.identity, error=error)
    saved = read_items(file, request.key, request.identity, fields)
    if saved is None:
        raise InvariantError(error)
    return saved.payload


_DEFAULT_STORED = _stored


_REFERENCE_CELL_BYTES = 4 * np.dtype(np.float64).itemsize + np.dtype(np.int32).itemsize
_HEADER_FIELDS = ("offsets", "fold_seconds", "seconds", "cpu_seconds")


def gather_reference_predictions(parts, contig, *, release: bool = False):
    """Gather the dosage predictions of disjoint reference folds without a 2x concatenate copy (R-06).

    When ``release=True`` and ``parts`` is a mutable sequence of dicts, each fold's ``own`` reference is dropped
    immediately after scattering into the merged ``own`` array.
    """
    columns = np.concatenate([part["sites"] for part in parts])
    order = np.argsort(columns, kind="stable")
    sites = columns[order]
    if np.any(sites[1:] == sites[:-1]):
        raise InvariantError(f"{contig}: a selected site was predicted twice")
    first_own = parts[0]["own"]
    own_dtype = np.result_type(*(part["own"].dtype for part in parts))
    own = np.empty((first_own.shape[0], len(sites), *first_own.shape[2:]), dtype=own_dtype)
    del first_own
    if len(sites):
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(len(order), dtype=order.dtype)
        cursor = 0
        for idx in range(len(parts)):
            part = parts[idx]
            part_own = part["own"]
            width = part_own.shape[1]
            if width:
                own[:, inv_order[cursor : cursor + width]] = part_own
                cursor += width
            del part_own
            if release and isinstance(parts, list):
                if isinstance(part, dict):
                    part.pop("own", None)
                parts[idx] = None
    elif release and isinstance(parts, list):
        for idx in range(len(parts)):
            part = parts[idx]
            if isinstance(part, dict):
                part.pop("own", None)
            parts[idx] = None
    sums = own.sum(axis=0, dtype=np.float64)
    return GenotypePredictions(sites, own, sums)


def _gather_reference_predictions_streaming(store, manifest, contig, folds):
    """Load fold sites/metadata first, then scatter each fold's ``own`` one fold at a time (1.33x vs 2x peak RAM)."""
    headers = [
        _stored(store, manifest, "reference_fold", contig, fold=fold, fields=("sites", "seconds", "cpu_seconds"))
        for fold in folds
    ]
    fold_seconds = tuple((float(hdr["seconds"]), float(hdr["cpu_seconds"])) for hdr in headers)
    columns = np.concatenate([hdr["sites"] for hdr in headers])
    widths = [len(hdr["sites"]) for hdr in headers]
    del headers
    order = np.argsort(columns, kind="stable")
    sites = columns[order]
    del columns
    if np.any(sites[1:] == sites[:-1]):
        raise InvariantError(f"{contig}: a selected site was predicted twice")
    inv_order = None
    if len(sites):
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(len(order), dtype=order.dtype)
    del order
    own = None
    cursor = 0
    for fold, width in zip(folds, widths, strict=True):
        if width == 0 and own is not None:
            continue
        payload = _stored(store, manifest, "reference_fold", contig, fold=fold, fields=("own",))
        part_own = payload["own"]
        del payload
        if own is None:
            own = np.empty((part_own.shape[0], len(sites), *part_own.shape[2:]), dtype=part_own.dtype)
        elif part_own.dtype != own.dtype:
            merged_dtype = np.result_type(own.dtype, part_own.dtype)
            if merged_dtype != own.dtype:
                own = own.astype(merged_dtype, copy=False)
        if width:
            assert inv_order is not None
            own[:, inv_order[cursor : cursor + width]] = part_own
            cursor += width
        del part_own
    assert own is not None
    sums = own.sum(axis=0, dtype=np.float64)
    return sites, own, sums, fold_seconds


def _gather_reference(root, contig, folds, *, team=1, chunk_bytes=None):
    from ..evidence import records as evidence_records

    reader, store = task_inputs(root)
    manifest = reader.manifest
    file = store.contig(contig)
    request = records.expected(store, manifest, product="reference", contig=contig)
    limit = records.REFERENCE_SHARD_BYTES if chunk_bytes is None else max(1, int(chunk_bytes))

    with claim(file, request.key, request.identity) as needed:
        if not needed:
            return request.identity
        wall, cpu = perf_counter(), process_time()
        sites, own, sums, fold_seconds = _gather_reference_predictions_streaming(store, manifest, contig, folds)
        evidence_id = evidence_records.expected(store, manifest, product="evidence", contig=contig).identity
        gl = evidence_records.load_likelihoods(file, expected_identity=evidence_id)
        observed = evidence_records.load_observed(file, expected_identity=evidence_id, likelihoods=gl)
        n_samples = int(own.shape[0])
        est_bytes = n_samples * int(len(sites)) * _REFERENCE_CELL_BYTES
        # A23-P5: omit redundant 193.5 MB/chr int64 positions array; _pooled_cells reconstructs positions
        # directly from compact int32 markers + evidence/positions.
        # Keep small/normal runs inline monolithic (<= 128 MiB); shard huge contigs into bounded sample slabs.
        if est_bytes <= limit:
            cells = observation_fit.collect_cells(gl, observed, sites, own, sums, team, positions=None)
            publish(
                file,
                request.key,
                request.identity,
                dict(
                    schema=1, sites=sites, own=own, sums=sums, coefficients=cells.coefficients, offsets=cells.offsets,
                    markers=cells.markers, fold_seconds=fold_seconds,
                    seconds=perf_counter() - wall, cpu_seconds=process_time() - cpu,
                ),
            )
            return request.identity

        global_offsets = np.zeros(n_samples + 1, dtype=np.int64)
        total = 0
        shard_rows: list[tuple[int, int]] = []
        min_marker: int | None = None
        max_marker: int | None = None
        for r0, r1, slab in observation_fit.iter_cell_chunks(
            gl, observed, sites, own, sums, team, positions=None, include_markers=True, chunk_bytes=limit,
        ):
            global_offsets[r0 + 1 : r1 + 1] = total + slab.offsets[1:]
            total = int(global_offsets[r1])
            m_slab = len(slab.coefficients)
            if r0 == 0 and r1 == n_samples and m_slab * _REFERENCE_CELL_BYTES <= limit:
                publish(
                    file,
                    request.key,
                    request.identity,
                    dict(
                        schema=1, sites=sites, own=own, sums=sums, coefficients=slab.coefficients, offsets=slab.offsets,
                        markers=slab.markers, fold_seconds=fold_seconds,
                        seconds=perf_counter() - wall, cpu_seconds=process_time() - cpu,
                    ),
                )
                return request.identity
            if m_slab == 0:
                del slab
                continue
            assert slab.markers is not None
            slab_min = int(slab.markers.min())
            slab_max = int(slab.markers.max())
            min_marker = slab_min if min_marker is None else min(min_marker, slab_min)
            max_marker = slab_max if max_marker is None else max(max_marker, slab_max)
            publish(
                file,
                records.reference_shard_key(r0, r1, key=request.key),
                request.identity,
                dict(
                    schema=1,
                    row_start=int(r0),
                    row_stop=int(r1),
                    offsets=slab.offsets,
                    coefficients=slab.coefficients,
                    markers=slab.markers,
                ),
            )
            shard_rows.append((int(r0), int(r1)))
            del slab

        if total == 0:
            publish(
                file,
                request.key,
                request.identity,
                dict(
                    schema=1, sites=sites, own=own, sums=sums,
                    coefficients=np.empty((0, 4), dtype=np.float64),
                    offsets=global_offsets,
                    markers=np.empty(0, dtype=np.int32),
                    fold_seconds=fold_seconds,
                    seconds=perf_counter() - wall, cpu_seconds=process_time() - cpu,
                ),
            )
            return request.identity

        publish(
            file,
            request.key,
            request.identity,
            dict(
                schema=1,
                sites=sites,
                own=own,
                sums=sums,
                offsets=global_offsets,
                sharded=True,
                shard_count=len(shard_rows),
                shard_rows=tuple(shard_rows),
                total_cells=int(total),
                min_marker=min_marker,
                max_marker=max_marker,
                fold_seconds=fold_seconds,
                seconds=perf_counter() - wall,
                cpu_seconds=process_time() - cpu,
            ),
        )
    return request.identity


def _reference_expansion(root, contig, resolved, maps, ties, cores):
    reader, store = task_inputs(root)
    manifest = reader.manifest
    with stamp_scope():
        request = records.expected(store, manifest, product="reference", contig=contig)
        if read_items(store.contig(contig), request.key, request.identity, ("schema",)) is not None:
            return request.identity
        from .read_state import READ_STATE_ON, read_state_route

        config = resolved.parameters.painting
        contigs = included_contigs(manifest)
        read = read_state_route(config) == READ_STATE_ON
        if read:
            divisor, _, _ = _strengths(config, True, ())
        else:
            divisor, _, _ = _load_or_publish_divisor_strengths(store, manifest, config, contigs)
    folds = range(config.observation_fit_folds)
    team = min(DIVISOR_FOLD_CORES, max(1, cores // len(folds)))
    # Keep the old admission floor to bound concurrent fold views. A remaining fold may grow to one CPU per sample.
    small_team = max(1, min(DIVISOR_FOLD_CORES, cores // max(1, len(contigs) * len(folds))))
    samples = len(manifest["sample_ids"])
    capacity = max(1, min(cores, samples))
    fold_team = min(capacity, small_team if samples <= 128 else team)
    tasks = tuple(Task(
        TaskKey("calibration_reference", "fold", contig, str(fold)), _reference_fold,
        (root, contig, resolved, maps, ties, fold, divisor), kwargs={"capacity": capacity},
        resources=ResourceRequest(fold_team, capacity, width=capacity),
        outputs=(RecordKey(contig, records.reference_fold_key(fold)),),
    ) for fold in folds)
    # A23-P6: gather is mostly I/O + single-contig collect_cells; keep ResourceRequest elastic instead of fixed (team, team).
    gather_cap = max(1, min(4, team))
    return gather_expansion(
        tasks, TaskKey("calibration_reference", "gather", contig), _gather_reference, (root, contig, folds),
        resources=ResourceRequest(1, gather_cap), thread_argument="team",
    )


OUTLIER_STREAM_THRESHOLD_BYTES = 2 << 30


@dataclass(frozen=True)
class _ShardedStreamedCells(observation_fit.StreamedCells):
    """StreamedCells subclass streaming sample-slab shards in a single pass per contig for sharded contigs."""

    shards_factory: Callable = lambda: iter(())
    block_shards_factory: Callable = lambda: iter(())

    def iter_shards(self):
        return self.shards_factory()

    def iter_block_shards(self):
        return self.block_shards_factory()


def _pooled_cells(store, manifest, contigs, *, stream_threshold_bytes: int = OUTLIER_STREAM_THRESHOLD_BYTES):
    """Load each coefficient shard once and group it into disjoint sample spans, or stream per contig above threshold."""
    direct = store is not None and _stored is _DEFAULT_STORED
    evidence_records = None
    ref_requests: dict[str, object] = {}
    ev_identities: dict[str, str] = {}
    contig_files: dict[str, object] = {}
    ref_meta: dict[str, dict] = {}
    if direct:
        from ..evidence import records as evidence_records

        # Hoist expected() lookups once per contig outside streaming callbacks (ACT-45 / AUD-74).
        with stamp_scope():
            for c in contigs:
                ref_requests[c] = records.expected(store, manifest, product="reference", contig=c)
                ev_identities[c] = evidence_records.expected(store, manifest, product="evidence", contig=c).identity
                contig_files[c] = store.contig(c)

        def _read_ref(contig: str, fields: tuple[str, ...]):
            req = ref_requests[contig]
            saved = read_items(contig_files[contig], req.key, req.identity, fields)
            if saved is None:
                raise InvariantError(f"calibration prerequisite missing: reference/{contig}")
            return saved.payload

        raw_headers = threaded_each(
            lambda c: _read_ref(c, (*_HEADER_FIELDS, *records.REFERENCE_META_FIELDS)),
            contigs,
        )
        ref_meta = dict(zip(contigs, raw_headers, strict=True))
        # Strip internal sharding keys so downstream reference_folds records stay byte-identical.
        headers = [{k: row[k] for k in _HEADER_FIELDS if k in row} for row in raw_headers]
    else:
        headers = threaded_each(
            lambda c: _stored(store, manifest, "reference", c, fields=_HEADER_FIELDS),
            contigs,
        )

    def _is_sharded(contig: str) -> bool:
        return direct and records.is_sharded_reference(ref_meta[contig])

    def _sharded_pos_bounds(contig: str, ev_pos: np.ndarray) -> tuple[int, int]:
        hdr = ref_meta[contig]
        min_m = hdr.get("min_marker")
        max_m = hdr.get("max_marker")
        if min_m is not None and max_m is not None:
            return int(ev_pos[int(min_m)]), int(ev_pos[int(max_m)])
        req = ref_requests[contig]
        lo_m: int | None = None
        hi_m: int | None = None
        for _, _, _, slab in records.iter_reference_shards(
            contig_files[contig], req.key, req.identity, fields=("markers",), header=hdr,
        ):
            markers = slab["markers"]
            if len(markers):
                s_lo, s_hi = int(markers.min()), int(markers.max())
                lo_m = s_lo if lo_m is None else min(lo_m, s_lo)
                hi_m = s_hi if hi_m is None else max(hi_m, s_hi)
        assert lo_m is not None and hi_m is not None
        return int(ev_pos[lo_m]), int(ev_pos[hi_m])

    shard_counts = [np.diff(row["offsets"]) for row in headers]
    counts = np.sum(shard_counts, axis=0, dtype=np.int64)
    offsets = np.r_[0, counts.cumsum()]
    fine_width = observation_fit.SANDWICH_WINDOWS_BP[0]
    coarse_width = observation_fit.SANDWICH_WINDOWS_BP[-1]
    ratio = coarse_width // fine_width
    int32_max = int(np.iinfo(np.int32).max)

    def load_coefficients(contig):
        if _is_sharded(contig):
            req = ref_requests[contig]
            loaded = records.load_reference_cells(contig_files[contig], req.key, req.identity, fields=("coefficients",))
            if loaded is None:
                raise InvariantError(f"calibration prerequisite missing: reference/{contig}")
            return np.asarray(loaded["coefficients"], dtype=np.float64)
        shard = (
            _read_ref(contig, ("coefficients",))
            if direct
            else _stored(store, manifest, "reference", contig, fields=("coefficients",))
        )
        return np.asarray(shard["coefficients"], dtype=np.float64)

    def load(contig):
        if direct:
            assert evidence_records is not None
            if _is_sharded(contig):
                req = ref_requests[contig]
                shard = records.load_reference_cells(
                    contig_files[contig], req.key, req.identity, fields=("coefficients", "markers"),
                )
                if shard is None:
                    raise InvariantError(f"calibration prerequisite missing: reference/{contig}")
            else:
                shard = _read_ref(contig, ("coefficients", "markers"))
            ev_pos = evidence_records.load_arrays(
                contig_files[contig], ("positions",), expected_identity=ev_identities[contig]
            )["positions"]
            return dict(coefficients=shard["coefficients"], markers=shard["markers"], evidence_positions=ev_pos)
        if store is not None:
            from ..evidence import records as ev_mod

            shard = _stored(store, manifest, "reference", contig, fields=("coefficients", "markers"))
            ev = ev_mod.expected(store, manifest, product="evidence", contig=contig)
            ev_pos = ev_mod.load_arrays(
                store.contig(contig), ("positions",), expected_identity=ev.identity
            )["positions"]
            return dict(coefficients=shard["coefficients"], markers=shard["markers"], evidence_positions=ev_pos)
        return _stored(store, manifest, "reference", contig, fields=("coefficients", "positions"))

    # A36-11: above stream_threshold_bytes (including single-contig runs), stream sufficient statistics
    # instead of concurrently materialising float64[M, 4] + int32[M] (~67 GiB at N=300). When the caller
    # leaves the default threshold, scale it up to 40% of live available RAM so moderate WGS cohorts
    # (e.g. bc8 ~6-8 GiB, TroMau ~10-15 GiB) stay resident instead of re-decompressing shards every
    # L-BFGS-B iteration (~19x faster) while large cohorts still stream cleanly.
    total_cells = int(offsets[-1])
    pooled_bytes = total_cells * _REFERENCE_CELL_BYTES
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
    if contigs and total_cells > 0 and pooled_bytes > threshold:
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
                pos_min, pos_max = int(active_pos.min()), int(active_pos.max())
                full_pos = np.asarray(shard["positions"], dtype=np.int64)
                ev_pos = None
                shard_markers = None
            else:
                ev_pos = np.asarray(shard["evidence_positions"], dtype=np.int64)
                shard_markers = shard["markers"]
                active_markers = shard_markers[lo_all:hi_all]
                pos_min = int(ev_pos[int(active_markers.min())])
                pos_max = int(ev_pos[int(active_markers.max())])
                full_pos = None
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

        if any(_is_sharded(contig) for contig, _ in active):
            def _iter_shards():
                for contig, local_offsets in active:
                    if not _is_sharded(contig):
                        yield load_coefficients(contig), local_offsets
                        continue
                    req = ref_requests[contig]
                    hdr = ref_meta[contig]
                    n_samples = len(local_offsets) - 1
                    for r0, r1, slab_offsets, slab in records.iter_reference_shards(
                        contig_files[contig], req.key, req.identity, fields=("coefficients",), header=hdr,
                    ):
                        full_offsets = np.empty(n_samples + 1, dtype=np.int64)
                        full_offsets[: r0 + 1] = 0
                        full_offsets[r0 : r1 + 1] = slab_offsets
                        full_offsets[r1 + 1 :] = slab_offsets[-1]
                        yield np.asarray(slab["coefficients"], dtype=np.float64), full_offsets

            def _iter_block_shards():
                for idx, (contig, local_offsets) in enumerate(active):
                    if not _is_sharded(contig):
                        yield (*_stream_blocks(idx), idx)
                        continue
                    assert evidence_records is not None
                    req = ref_requests[contig]
                    hdr = ref_meta[contig]
                    ev_pos = np.asarray(
                        evidence_records.load_arrays(
                            contig_files[contig], ("positions",), expected_identity=ev_identities[contig],
                        )["positions"],
                        dtype=np.int64,
                    )
                    pos_min, pos_max = _sharded_pos_bounds(contig, ev_pos)
                    n_slots = ratio * ((pos_max - pos_min) // coarse_width + 1)
                    if n_slots - 1 > int32_max:
                        raise OverflowError(
                            f"calibration fine_blocks index {n_slots - 1} exceeds int32 maximum {int32_max}"
                        )
                    n_samples = len(local_offsets) - 1
                    # Read each sample-slab shard once against the contig's n_slots; sampling_uncertainty sums
                    # consecutive shards sharing contig token ``idx`` (O(N L) time, O(shard_bytes + n_slots) RAM).
                    for r0, r1, slab_offsets, slab in records.iter_reference_shards(
                        contig_files[contig], req.key, req.identity,
                        fields=("coefficients", "markers"), header=hdr,
                    ):
                        s_coeffs = np.asarray(slab["coefficients"], dtype=np.float64)
                        s_markers = slab["markers"]
                        s_fb = np.empty(len(s_coeffs), dtype=np.int32)
                        for lo, hi in zip(slab_offsets[:-1], slab_offsets[1:], strict=True):
                            if hi <= lo:
                                continue
                            fb_slice, _ = observation_fit.symmetric_fine_blocks(
                                ev_pos[s_markers[lo:hi]], pos_min, pos_max, fine_width, coarse_width,
                            )
                            s_fb[lo:hi] = fb_slice
                        del slab, s_markers
                        full_offsets = np.empty(n_samples + 1, dtype=np.int64)
                        full_offsets[: r0 + 1] = 0
                        full_offsets[r0 : r1 + 1] = slab_offsets
                        full_offsets[r1 + 1 :] = slab_offsets[-1]
                        yield s_coeffs, full_offsets, s_fb, n_slots, idx
                    del ev_pos

            return (
                _ShardedStreamedCells(
                    offsets=offsets,
                    n_contigs=len(active),
                    load_coefficients=_stream_coeffs,
                    load_blocks=_stream_blocks,
                    shards_factory=_iter_shards,
                    block_shards_factory=_iter_block_shards,
                ),
                headers,
            )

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
    has_sharded = any(_is_sharded(c) for c in contigs)
    batch_size = 1 if has_sharded else (4 if largest * cell_bytes <= (256 << 20) else 1)
    for batch in batched(zip(contigs, headers, shard_counts, strict=True), batch_size):
        if len(batch) == 1 and _is_sharded(batch[0][0]):
            contig, header, lengths = batch[0]
            local_offsets = header["offsets"]
            if int(local_offsets[-1]) > int(local_offsets[0]):
                assert evidence_records is not None
                ev_pos = np.asarray(
                    evidence_records.load_arrays(
                        contig_files[contig], ("positions",), expected_identity=ev_identities[contig],
                    )["positions"],
                    dtype=np.int64,
                )
                pos_min, pos_max = _sharded_pos_bounds(contig, ev_pos)
                next_origin = fine_origin + ratio * ((pos_max - pos_min) // coarse_width + 1)
                if next_origin - 1 > int32_max:
                    raise OverflowError(
                        f"pooled calibration fine_blocks index {next_origin - 1} exceeds int32 maximum {int32_max}"
                    )
                req = ref_requests[contig]
                for r0, _, slab_offsets, slab in records.iter_reference_shards(
                    contig_files[contig], req.key, req.identity,
                    fields=("coefficients", "markers"), header=ref_meta[contig],
                ):
                    s_coeffs = slab["coefficients"]
                    s_markers = slab["markers"]
                    for loc, (lo, hi) in enumerate(zip(slab_offsets[:-1], slab_offsets[1:], strict=True)):
                        if hi <= lo:
                            continue
                        start = int(cursor[r0 + loc])
                        stop = start + hi - lo
                        coefficients[start:stop] = s_coeffs[lo:hi]
                        fb_slice, _ = observation_fit.symmetric_fine_blocks(
                            ev_pos[s_markers[lo:hi]], pos_min, pos_max, fine_width, coarse_width,
                        )
                        fine_blocks[start:stop] = fb_slice + fine_origin
                    del slab, s_coeffs, s_markers
                fine_origin = next_origin
            cursor += lengths
            continue
        shards = [load(batch[0][0])] if len(batch) == 1 else threaded_each(load, (c for c, _, _ in batch))
        parts = []
        for shard, (_, header, lengths) in zip(shards, batch, strict=True):
            local_offsets = header["offsets"]
            lo_all = int(local_offsets[0])
            hi_all = int(local_offsets[-1])
            if hi_all > lo_all:
                if "positions" in shard:
                    active_pos = shard["positions"][lo_all:hi_all]
                    pos_min = int(active_pos.min())
                    pos_max = int(active_pos.max())
                else:
                    ev_pos = np.asarray(shard["evidence_positions"], dtype=np.int64)
                    active_markers = shard["markers"][lo_all:hi_all]
                    pos_min = int(ev_pos[int(active_markers.min())])
                    pos_max = int(ev_pos[int(active_markers.max())])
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

    def _build():
        began = perf_counter()
        analysed = included_contigs(manifest)

        def get(which, c=None):
            return _stored(store, manifest, which, c)

        if product == "read_setup":
            return dict(schema=1, **_read_sharing(store, manifest, contig))
        if product == "outlier":
            from ..observation import records as observation_records
            from .read_state import read_state_route, run_detection

            small_cohort = len(manifest["sample_ids"]) <= 128
            # Pooling has at most four resident contig readers. With 116
            # libraries, 24 fit threads used 86% of their lease and 268 CPU s
            # versus 66% and 378 CPU s at 76 threads on the same node.
            with stamp_scope():
                with thread_team(cap=4 if small_cohort else None) as width, budget_context(CpuBudget.fixed(width)):
                    setups = (
                        dict(zip(analysed, scoped_map(lambda c: get("read_setup", c), analysed), strict=True))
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
            read_state = read_state_route(config)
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
            return dict(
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
        with stamp_scope():
            outlier = get("outlier")
            contigs = scoped_map(lambda c: get("divisor", c), analysed)
        read = outlier.get("read_state", "on") == "on" and config.read_classes > 1
        divisor, path, pooled = _strengths(config, read, contigs)
        copied = {
            k: outlier[k] for k in (
                "robustness_epsilon", "allele_misread", "allele_misread_se", "eps_d_correlation",
                "sandwich", "starts", "starts_agreement", "observed_cells", "unresolved",
                "sample_rate_unresolved", "allele_misread_at_bound", "epsilon_at_bound",
                "boundary_profile", "sample_rate_profile", "reference_epsilon", "reference_folds",
            )
        }
        return dict(
            schema=1,
            **copied,
            # declared, never estimated: one share for every library ([painting] foreign_read_share)
            foreign_read_share=float(config.foreign_read_share),
            read_state=outlier.get("read_state", "on"),
            read_detection=outlier.get("read_detection"),
            read_libraries=tuple(outlier.get("read_libraries", ())),
            read_splits=tuple(outlier.get("read_splits", ())),
            read_warnings=tuple(outlier.get("read_warnings", ())),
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

    return claim_and_publish(file, request.key, request.identity, _build)


def _barrier_run(root, name, resolved):
    """Publish a tiny run-scoped calibration barrier record (ACT-60) and warm shared run-level helpers once."""
    reader, store = task_inputs(root)
    manifest = reader.manifest
    with stamp_scope():
        identity = records.barrier_identity(store, manifest, name)
        key = records.barrier_key(name)
        analysed = included_contigs(manifest)
        config = resolved.parameters.painting

        def _build():
            if name == "assemblies" and config.read_classes > 1:
                from .read_state import run_detection

                run_detection(store, manifest, config.read_state)
            elif name == "divisors" and config.read_classes == 1:
                _load_or_publish_divisor_strengths(store, manifest, config, analysed)
            return dict(schema=1, barrier=name, contigs=analysed)

        return claim_and_publish(store.run, key, identity, _build)


def _barrier_task(key, context):
    return Task(
        key,
        _barrier_run,
        (context.root, key.round, context.resolved),
        outputs=(RecordKey("run", records.barrier_key(key.round)),),
        resources=ResourceRequest(1, 1),
    )


def task(key, context, *, gather_only=False):
    if key.unit == "barrier":
        return _barrier_task(key, context)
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
