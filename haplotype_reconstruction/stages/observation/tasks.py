"""The run's observation pilot (records module docstring): per analysed contig, independent strict fits of its pilot
blocks and a gather that publishes the contig's record; then the run-level product (the outlier rate).

Every fit is its own task: a discovery block search at the strict outlier rate that grows into the CPUs its finished
siblings leave, as discovery's blocks do.
"""

from __future__ import annotations

import heapq
import math
import os
from contextlib import ExitStack
from dataclasses import replace
from math import fsum
from time import perf_counter

import numpy as np

from ...contracts.likelihoods import slice_likelihoods
from ...contracts.observations import PairArray
from ...contracts.roles import require_schema
from ...core.errors import InvariantError
from ...science.discovery.blocks import partition_blocks
from ...science.discovery.run import BlockEvidence, block_bin_reset, block_intervals
from ...science.observation.estimate import rate_grid, smooth_one_rate, two_level_rate
from ...science.observation.pilot import pilot_block_indices
from ...science.observation.run import pilot_fit
from ...store import slices as store_slices
from ...store.protocol import publish, read_items, resume
from ..framework import (
    RecordKey, ResourceRequest, ResultRef, Task, TaskKey,
    claim_and_publish, claim_or_load, discovery_block_bytes, gather_expansion, require_record,
)
# Retain required_product export as a monkeypatch seam for tests asserting no full ContigEvidence decode.
from ..inputs.products import required_product as required_product
from ..inputs.products import task_inputs
from ..record_support import included_contigs, scoped_callable, stamp_scope
from . import records

STAGES = ("observation_counts", "observation_fits", "observation")
# Worker working-set baselines for the memory governor (A36-16, ADV47-10-01); scheduling only, never limits science.
# _pilot_blocks_from_windows clamps its strictly sequential ArrayReader to store.slices.CACHE_BYTES (1 GiB).
_PILOT_TASK_BASE_BYTES = 256 << 20
_PILOT_EXPAND_BYTES = _PILOT_TASK_BASE_BYTES + int(store_slices.CACHE_BYTES)


def _clamp_window_readers(windows: dict, cache_bytes: int) -> None:
    """Bound every ArrayReader backing ``windows`` before the first gather (sequential sweep)."""
    seen: set[int] = set()
    for win in windows.values():
        reader = getattr(win, "reader", None)
        if reader is None:
            reader = getattr(getattr(win, "source", None), "reader", None)
        if isinstance(reader, store_slices.ArrayReader) and id(reader) not in seen:
            seen.add(id(reader))
            reader.set_cache_bytes(cache_bytes)


def _pilot_expand_bytes(context, contig: str | None) -> int:
    """Estimate observation_fits expansion working set (base + clamped sequential ArrayReader cache)."""
    cache = int(store_slices.CACHE_BYTES)
    root = getattr(context, "root", None)
    if contig is not None and root is not None and os.path.isdir(root):
        from ...store.store import CheckpointStore

        info = CheckpointStore(root).contig(contig).info("evidence")
        if info is not None and int(info.decoded_bytes) > 0:
            return _PILOT_TASK_BASE_BYTES + min(cache, int(info.decoded_bytes))
    return _PILOT_TASK_BASE_BYTES + cache


def _pilot_task_bytes(block: BlockEvidence, parameters, *, founders: int = 32, threads: int = 1) -> int:
    """Report a strict pilot fit's working-set estimate (discovery search + unit decode); never limits science."""
    from ...science.discovery.fixed_k.workspace import search_bytes
    from ...science.discovery.parameters import PROBABILITY_BAND

    n, sites = block.likelihoods.shape[:2]
    kept = int(np.count_nonzero(block.kept))
    return discovery_block_bytes(
        n,
        sites,
        kept,
        parameters,
        search_workspace_bytes=search_bytes(
            n, kept, founders, parameters.model.pattern_chunk_sites, threads=max(1, int(threads))
        ),
        probability_band=PROBABILITY_BAND,
        founders=founders,
        base_bytes=_PILOT_TASK_BASE_BYTES,
    )


def _pilot_blocks_from_windows(
    file,
    ev_identity: str,
    sample_ids: tuple[str, ...],
    positions: np.ndarray,
    discovery_sites: np.ndarray,
    founder_excluded: np.ndarray,
    search_alleles_reversed: bool,
    block_spans: np.ndarray,
    chosen: np.ndarray,
    founder_weights: np.ndarray | None = None,
) -> list[tuple[int, BlockEvidence]]:
    """Materialise ONLY the chosen pilot block spans via bounded WindowArray gathers (no full-contig decode)."""
    from ...contracts.likelihoods import founder_likelihoods
    from ..evidence import records as evidence_records

    if not len(chosen):
        return []
    has_excluded = bool(np.any(founder_excluded))

    def extract(windows: dict) -> list[tuple[int, BlockEvidence]]:
        lh_win = windows["likelihoods"]
        obs_win = windows["observed"]
        loo_win = windows.get("loo_frequencies")
        chosen_list = [int(index) for index in chosen]
        spans = [(int(block_spans[idx, 0]), int(block_spans[idx, 1])) for idx in chosen_list]
        order = sorted(range(len(chosen_list)), key=lambda i: (spans[i][0], spans[i][1]))
        disjoint = all(s <= e for s, e in spans) and all(
            spans[order[k]][1] <= spans[order[k + 1]][0] for k in range(len(order) - 1)
        )
        if disjoint:
            rel_ranges: list[tuple[int, int]] = [(0, 0)] * len(chosen_list)
            parts: list[np.ndarray] = []
            cursor = 0
            for i in order:
                s, e = spans[i]
                parts.append(np.arange(s, e, dtype=np.int64))
                rel_ranges[i] = (cursor, cursor + (e - s))
                cursor += e - s
            all_cols = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
            inv_ranges: list[np.ndarray] | None = None
        else:
            raw_parts = [np.arange(s, e, dtype=np.int64) for s, e in spans]
            raw_cols = np.concatenate(raw_parts) if raw_parts else np.empty(0, dtype=np.int64)
            all_cols, inverse = np.unique(raw_cols, return_inverse=True)
            rel_ranges = []
            inv_ranges = []
            cursor = 0
            for s, e in spans:
                length = max(0, e - s)
                inv_ranges.append(inverse[cursor : cursor + length])
                cursor += length

        coded_lh = isinstance(lh_win, evidence_records.LikelihoodWindows)
        if coded_lh:
            # Read the shared per-sample (pairs, values) dictionaries once across all pilot blocks (L-02 / R-09).
            all_lh = lh_win.resident_columns(all_cols)
        else:
            all_lh = lh_win.gather(slice(None), all_cols)
            all_lh.flags.writeable = False

        paired_obs = isinstance(obs_win, evidence_records.PairWindows)
        if paired_obs:
            all_obs = obs_win.resident_columns(all_cols, all_lh)
        else:
            all_obs = obs_win.gather(slice(None), all_cols)
            if has_excluded:
                all_obs = np.array(all_obs, copy=True)
                all_obs[founder_excluded] = False
            all_obs.flags.writeable = False

        if loo_win is not None:
            all_cohort = loo_win.gather(slice(None), all_cols)
            all_cohort.flags.writeable = False
        else:
            all_cohort = None

        out: list[tuple[int, BlockEvidence]] = []
        for i, idx in enumerate(chosen_list):
            start, stop = spans[i]
            sel: slice | np.ndarray = slice(*rel_ranges[i]) if inv_ranges is None else inv_ranges[i]
            if coded_lh:
                if inv_ranges is None:
                    block_lh = all_lh.slice_sites(rel_ranges[i][0], rel_ranges[i][1])
                else:
                    block_lh = replace(
                        all_lh,
                        sites=len(sel),
                        codes8=np.ascontiguousarray(all_lh.codes8[:, sel]),
                        codes16=np.ascontiguousarray(all_lh.codes16[:, sel]),
                        codes32=np.ascontiguousarray(all_lh.codes32[:, sel]),
                        dense=np.ascontiguousarray(all_lh.dense[:, sel]),
                    )
            else:
                block_lh = all_lh[:, sel]
                if not block_lh.flags.c_contiguous:
                    block_lh = np.ascontiguousarray(block_lh)
                block_lh.flags.writeable = False
            if paired_obs:
                block_obs = PairArray(
                    block_lh,
                    np.ascontiguousarray(all_obs.dense[:, sel]),
                    all_obs.kind,
                    excluded=founder_excluded if has_excluded else None,
                )
            else:
                block_obs = all_obs[:, sel]
                if not block_obs.flags.c_contiguous:
                    block_obs = np.ascontiguousarray(block_obs)
                block_obs.flags.writeable = False
            if all_cohort is not None:
                block_cohort = all_cohort[:, sel]
                if not block_cohort.flags.c_contiguous:
                    block_cohort = np.ascontiguousarray(block_cohort)
                block_cohort.flags.writeable = False
            else:
                block_cohort = None
            pos_slice = np.ascontiguousarray(positions[start:stop], dtype=np.int64)
            pos_slice.flags.writeable = False
            kept_slice = np.ascontiguousarray(discovery_sites[start:stop], dtype=np.bool_)
            kept_slice.flags.writeable = False
            out.append(
                (
                    idx,
                    BlockEvidence(
                        block=idx,
                        site_start=start,
                        positions=pos_slice,
                        kept=kept_slice,
                        likelihoods=slice_likelihoods(founder_likelihoods(block_lh, founder_weights), 0, stop - start),
                        observed=block_obs,
                        sample_ids=sample_ids,
                        search_alleles_reversed=search_alleles_reversed,
                        cohort=block_cohort,
                    ),
                )
            )
        return out

    with ExitStack() as stack:
        try:
            windows = stack.enter_context(
                evidence_records.open_arrays(
                    file, ("likelihoods", "observed", "loo_frequencies"), expected_identity=ev_identity
                )
            )
        except (KeyError, TypeError):
            windows = stack.enter_context(
                evidence_records.open_arrays(file, ("likelihoods", "observed"), expected_identity=ev_identity)
            )
        # Strictly sequential scan across likelihoods/observed/loo_frequencies: clamp reader cache to CACHE_BYTES.
        _clamp_window_readers(windows, int(store_slices.CACHE_BYTES))
        return extract(windows)


def _contig_block_spans(store, manifest, contig: str, discovery, genetic_map) -> np.ndarray:
    """Partition one contig's discovery blocks on ``genetic_map`` using selective evidence reads (no GL I/O)."""
    from ..evidence import records as evidence_records

    request = evidence_records.expected(store, manifest, product="evidence", contig=contig)
    if request is None:
        raise InvariantError(f"{contig}: expected evidence derivation is unavailable")
    saved = read_items(
        store.contig(contig),
        evidence_records.EVIDENCE,
        request.identity,
        ("schema", "positions", "discovery_sites", "site_information"),
    )
    if saved is None:
        raise InvariantError(f"{contig}: expected evidence record is missing")
    require_schema(saved.payload, evidence_records.SCHEMA)
    return partition_blocks(
        saved.payload["positions"],
        genetic_map,
        saved.payload["site_information"],
        saved.payload["discovery_sites"],
        discovery.blocks,
    )


def pilot_counts(store, manifest, observation, maps, *, discovery=None, map_work=map) -> dict[str, int]:
    """Allocate configured-map blocks proportionally, respecting contig minima if the run cap permits."""
    if discovery is None:
        discovery, _ = records.parameters(manifest)
    contigs = included_contigs(manifest)

    def _one_contig(c: str) -> tuple[str, int]:
        return c, int(_contig_block_spans(store, manifest, c, discovery, maps.for_contig(c)).shape[0])

    with stamp_scope():
        blocks = dict(map_work(scoped_callable(_one_contig), contigs))
    total = max(sum(blocks.values()), 1)
    counts = {}
    for c, n in blocks.items():
        share = n / total
        wanted = max(
            int(observation.minimum_contig_blocks),
            math.ceil(observation.pilot_share * n),
            math.ceil(observation.minimum_run_blocks * share),
        )
        ceiling = max(int(observation.minimum_contig_blocks), math.ceil(observation.maximum_run_blocks * share))
        counts[c] = min(n, wanted, ceiling)
    return _limit_counts(counts, blocks, observation.minimum_contig_blocks, observation.maximum_run_blocks)


def _limit_counts(counts, blocks, minimum, maximum):
    """Reconcile integer round-up with the global budget by proportional largest remainder."""
    if sum(counts.values()) <= maximum:
        return counts
    base = {c: min(n, minimum) for c, n in blocks.items()}
    if sum(base.values()) > maximum:
        # Even the minimum is infeasible. Share the budget over those minimum requests.
        counts = base
        base = dict.fromkeys(blocks, 0)
    extra = {c: counts[c] - base[c] for c in blocks}
    total = sum(extra.values())
    budget = maximum - sum(base.values())
    part = {c: divmod(n * budget, total) for c, n in extra.items()}
    result = {c: base[c] + part[c][0] for c in blocks}
    remaining = maximum - sum(result.values())
    for c in heapq.nsmallest(remaining, blocks, key=lambda c: (-part[c][1], c)):
        result[c] += 1
    return result


def _load_or_publish_counts(store, manifest, observation, maps, *, discovery=None, team: int = 1) -> dict[str, int]:
    """Read the run's published pilot block counts (``observation/counts``), computing and publishing them once
    if absent (one selective pass across every analysed contig's configured map)."""
    request = records.expected(store, manifest, product="counts")

    def _decode() -> dict[str, int]:
        payload = require_record(
            store.run, request.key, request.identity, error=f"observation prerequisite missing: {request.key}"
        )
        return {str(c): int(n) for c, n in request.decode(payload)["counts"].items()}

    def _compute() -> dict[str, int]:
        began = perf_counter()
        use_threads = max(1, int(team))
        if use_threads > 1:
            from ...core.concurrency import threaded_each
            from ...engine.cpu import thread_team

            with thread_team(default=use_threads):
                counts = pilot_counts(store, manifest, observation, maps, discovery=discovery, map_work=threaded_each)
        else:
            counts = pilot_counts(store, manifest, observation, maps, discovery=discovery)
        payload = dict(
            schema=records.SCHEMA,
            counts={str(c): int(n) for c, n in counts.items()},
            seconds=perf_counter() - began,
        )
        publish(store.run, request.key, request.identity, payload)
        return counts

    return claim_or_load(store.run, request.key, request.identity, load=_decode, compute=_compute, blocking=True)


def publish_counts(root, maps, *, team: int = 1):
    """Compute and publish the run's shared pilot block counts (``observation/counts``) once across all analysed
    contigs on their configured maps."""
    reader, store = task_inputs(root)
    manifest = reader.manifest
    discovery, observation = records.parameters(manifest)
    _load_or_publish_counts(store, manifest, observation, maps, discovery=discovery, team=team)
    return records.expected(store, manifest, product="counts").identity


def pilot_task(
    root,
    contig,
    block,
    bin_reset,
    intervals,
    *,
    reverse=None,
    keep=None,
    threads=1,
    discovery=None,
    observation=None,
):
    """One strict pilot fit (science.observation.run.pilot_fit) of one block: (fit, seconds). ``bin_reset``: the
    block's reset probability between discovery's switching bins on the configured map; ``intervals``: Morgans
    between its discovery sites on that map."""
    from ...core.concurrency import threaded_each
    from ...engine.cpu import share_reader

    began = perf_counter()
    if discovery is None or observation is None or reverse is None or keep is None:
        reader, _store = task_inputs(root)
        manifest = reader.manifest
        if discovery is None or observation is None:
            loaded_discovery, loaded_observation = records.parameters(manifest)
            if discovery is None:
                discovery = loaded_discovery
            if observation is None:
                observation = loaded_observation
        manifest_ties = manifest.get("ties", {})
        if reverse is None:
            reverse = bool(manifest_ties.get("reverse", False))
        if keep is None:
            keep = tuple(manifest_ties.get("keep", ()))
    fit = pilot_fit(
        block,
        discovery,
        observation,
        bin_reset=float(bin_reset),
        intervals=intervals,
        reverse=bool(reverse),
        keep=tuple(keep),
        threads=share_reader(),
        map_work=threaded_each,
    )
    return fit, perf_counter() - began


def publish_fits(root, contig, fits):
    """Publish a contig's strict fits: the summed rate-grid log likelihood of their known-state cells, the cell count,
    the units of the two-level diagnostic and the fitted blocks (ascending)."""
    reader, store = task_inputs(root)
    request = records.expected(store, reader.manifest, product="fits", contig=contig)
    file = store.contig(contig)

    def _build():
        _, observation = records.parameters(reader.manifest)
        grid = rate_grid(observation.grid_low, observation.grid_high, observation.grid_points)
        done = sorted((fit for fit, _ in fits), key=lambda fit: int(fit.block))
        total = np.zeros(len(grid))
        for fit in done:
            total += fit.grid
        return dict(
            schema=records.SCHEMA, contig=contig, blocks=tuple(int(fit.block) for fit in done),
            grid_total=total, cells=int(sum(int(fit.cells) for fit in done)),
            unit_cells=sum(fit.unit_cells for fit in done),
            units=np.ascontiguousarray(np.concatenate([np.zeros((0, len(grid)))] + [fit.units for fit in done])),
            seconds=fsum(s for _, s in fits),
        )

    return claim_and_publish(file, request.key, request.identity, _build)


def _pilots(store, manifest):
    with stamp_scope():
        ids = records.identities(store, manifest)
        fits_key = records.key("fits")
        out = []
        for c in included_contigs(manifest):
            identity = ids.get(("fits", c))
            if identity is None:
                raise InvariantError(f"no observation derivation for fits/{c}")
            out.append(
                require_record(store.contig(c), fits_key, identity, error=f"observation prerequisite missing: fits/{c}")
            )
        return out


def publish_observation(root, *, team: int = 1):
    """The run's observation product (docs/methods/observation.md, ob01): the one-rate maximum likelihood over every
    known-state cell of the strict fits (the grid maximum refined between its neighbours, ADVICE2 14.1 item 12), at
    least 0.5 / cells (a numerical regulariser); the strict rate when the fits decode no cell. Published with it: the
    raw grid maximum, whether it sits on the grid's lower bound (a legitimate near-zero) or its upper bound (censored:
    the rate is at least that), and the two-level fit as a diagnostic (ADVICE2 section 8)."""
    began = perf_counter()
    reader, store = task_inputs(root)
    manifest = reader.manifest
    request = records.expected(store, manifest)

    def _build():
        _, observation = records.parameters(manifest)
        grid = rate_grid(observation.grid_low, observation.grid_high, observation.grid_points)
        strict = float(observation.strict_outlier_rate)
        pilots = _pilots(store, manifest)
        cells = int(sum(int(p["cells"]) for p in pilots))
        payload = dict(
            schema=records.SCHEMA, allele_misread=observation.allele_misread, cells=cells, grid=tuple(map(float, grid)),
            blocks={p["contig"]: tuple(p["blocks"]) for p in pilots},
        )
        if cells == 0:
            payload.update(outlier_rate_blocks=strict, estimated=False, raw_rate=strict, rate_at_floor=False,
                           rate_censored=False, two_level=None)
        else:
            total = np.zeros(len(grid))
            for p in pilots:
                total += np.asarray(p["grid_total"])
            best = int(np.argmax(total))
            refined_one, _ = smooth_one_rate(grid, total)
            units = np.concatenate([np.asarray(p["units"]).reshape(-1, len(grid)) for p in pilots])
            unit_cells = sum(int(p["unit_cells"]) for p in pilots)
            use_threads = max(1, int(team))
            if use_threads > 1:
                from ...engine.cpu import thread_team

                with thread_team(default=use_threads):
                    two = two_level_rate(units, unit_cells, grid, fallback=refined_one)
            else:
                two = two_level_rate(units, unit_cells, grid, fallback=refined_one)
            payload.update(
                outlier_rate_blocks=max(refined_one, min(0.5 / cells, float(grid[-1]))),
                estimated=True,
                raw_rate=float(refined_one), rate_at_floor=bool(best == 0),
                rate_censored=bool(best == len(grid) - 1),
                two_level=dict(
                    rate=two.outlier_rate, unexplained_rate=two.unexplained_rate,
                    unexplained_share=two.unexplained_share, gain=two.gain, units=two.units,
                    cells=two.cells, floor=two.floor,
                ),
            )
        payload["seconds"] = perf_counter() - began
        return payload

    return claim_and_publish(store.run, request.key, request.identity, _build)


def run(root, product, contig, resolved, maps, ties, *, team=1, cores=1):
    from ..evidence import records as evidence_records

    if product == "counts":
        return publish_counts(root, maps, team=team)
    if product == "observation":
        return publish_observation(root, team=team)
    reader, store = task_inputs(root)
    manifest = reader.manifest
    with stamp_scope():
        request = records.expected(store, manifest, product="fits", contig=contig)
        if resume(store.contig(contig), request.key, request.identity) is not None:
            return request.identity
        discovery, observation = records.parameters(manifest)
        count = _load_or_publish_counts(store, manifest, observation, maps, discovery=discovery)[contig]
        # The pilot runs before relatedness: it partitions blocks and prices switches between bins on the configured map
        # (with no map file, the fallback rate), whose digests its identities bind (records._identities). Discovery itself
        # reads the working map after relatedness.
        genetic_map = maps.for_contig(contig)
        ev_request = reader.request(evidence_records, "evidence", contig)
        reader.require_receipt(ev_request, contig)
    file = store.contig(contig)
    meta = evidence_records.load_arrays(
        file,
        ("positions", "discovery_sites", "founder_excluded", "founder_weights", "site_information"),
        expected_identity=ev_request.identity,
    )
    search_alleles_reversed = evidence_records.load_search_alleles_reversed(
        file, expected_identity=ev_request.identity
    )
    positions = np.asarray(meta["positions"], dtype=np.int64)
    discovery_sites = np.asarray(meta["discovery_sites"], dtype=np.bool_)
    founder_excluded = np.asarray(meta["founder_excluded"], dtype=np.bool_)
    site_information = np.asarray(meta["site_information"], dtype=np.float64)
    sample_ids = tuple(map(str, manifest["sample_ids"]))
    block_spans = partition_blocks(
        positions,
        genetic_map,
        site_information,
        discovery_sites,
        discovery.blocks,
    )
    midpoints_bp = np.array(
        [(int(positions[lo]) + int(positions[hi - 1])) // 2 for lo, hi in block_spans],
        dtype=np.int64,
    )
    chosen = pilot_block_indices(contig, len(block_spans), count, midpoints_bp=midpoints_bp)
    pilot_blocks = _pilot_blocks_from_windows(
        file,
        ev_request.identity,
        sample_ids,
        positions,
        discovery_sites,
        founder_excluded,
        search_alleles_reversed,
        block_spans,
        chosen,
        founder_weights=meta["founder_weights"],
    )
    planned_threads = max(1, int(cores))
    tasks = tuple(
        Task(
            TaskKey("observation_fits", "fit", contig, f"{int(index):06d}"),
            pilot_task,
            (root, contig, block, block_bin_reset(block, discovery, genetic_map), block_intervals(block, genetic_map)),
            kwargs=dict(
                reverse=bool(ties.reverse),
                keep=tuple(ties.keep),
                discovery=discovery,
                observation=observation,
            ),
            resources=ResourceRequest(
                1,
                planned_threads,
                _pilot_task_bytes(block, discovery, threads=planned_threads),
            ),
            thread_argument="threads",
        )
        for index, block in pilot_blocks
    )
    return gather_expansion(
        tasks,
        TaskKey("observation_fits", "gather", contig),
        publish_fits,
        (root, contig, tuple(ResultRef(task.key) for task in tasks)),
        resources=ResourceRequest(1, 1),
    )


def task(key, context):
    product = {
        "observation_counts": "counts",
        "observation_fits": "fits",
        "observation": "observation",
    }[key.stage]
    contig = None if key.scope == "run" else key.scope
    working = _pilot_expand_bytes(context, contig) if product == "fits" else 0
    if product == "counts":
        n_contigs = max(1, len(included_contigs(context.manifest))) if context.manifest else 1
        max_cores = min(max(1, int(context.cores)), n_contigs)
    elif product == "observation":
        if context.manifest and "parameters" in context.manifest:
            _, obs_params = records.parameters(context.manifest)
            grid_points = int(obs_params.grid_points)
        else:
            grid_points = 41
        n_pairs = max(1, grid_points * (grid_points - 1) // 2)
        max_cores = min(max(1, int(context.cores)), n_pairs)
    else:
        max_cores = 1
    return Task(
        key,
        run,
        (context.root, product, contig, context.resolved, context.maps, context.ties),
        kwargs=dict(cores=context.cores),
        outputs=(RecordKey(key.scope, records.key(product)),),
        resources=ResourceRequest(1, max_cores, working),
        thread_argument="team",
    )
