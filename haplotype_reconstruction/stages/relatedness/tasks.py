"""Declare the production relatedness gather."""

from __future__ import annotations

from functools import partial
from typing import Any

from ...science.relatedness import parameters as _rel_params
from ..context import StageRun
from ..framework import RecordKey, ResourceRequest, Task

_WORKER_BASE_BYTES = 256 << 20
# Per-(sample, site) footprint after streaming combine_with_sources, lazy 2-source views (I47-12c), and
# bounded-chunk 1-source gain screens (I47-13e):
# Base 1-source FamilyTerms: child (72) + log_posterior (24) + scaled (12) + observed (1) = 109 B/cell.
# 1-source small dense (A, Y, m, y <= ANCESTRY_CHUNK_BYTES): base (109) + screen caches (64 + 44) = ~217 B/cell.
# 1-source chunked: base (109) + slot posterior (12) = ~121 B/cell + ANCESTRY_CHUNK_BYTES (128 MiB) scratch.
# 2-source small dense (packed-55 child <= ANCESTRY_CHILD_CACHE_BYTES): packed-55 ancestry_child (440)
#   + ancestry_posterior (80) + base (109) = ~629 B/cell (matches combine_with_sources eager threshold).
# 2-source lazy (I47-12c): LazyAncestryChild states (24) + base (109) = ~133 B/cell + 256 MiB scratch
#   (128 MiB site-chunk buffers + 128 MiB class-table batch scratch).
_ONE_SOURCE_CELL_BYTES = 224
_ONE_SOURCE_CHUNKED_CELL_BYTES = 128
_ONE_SOURCE_SCREEN_BYTES = 64
_TWO_SOURCE_DENSE_CELL_BYTES = 640
_TWO_SOURCE_CELL_BYTES = 136
_TWO_SOURCE_PACKED_CHILD_BYTES = 55 * 8  # ancestry.PACKED_PAIR_COUNT (55) float64 entries per cell
_TWO_SOURCE_SCRATCH_BYTES = 256 << 20
_DEFAULT_EST_SITES_PER_CONTIG = 4000


def _working_set_bytes(context: StageRun) -> int:
    """Calibrated working-set byte estimate for relatedness.run (A36-14)."""
    resolved = context.resolved
    n_samples = len(getattr(resolved, "sample_ids", ()))
    n_contigs = len(getattr(resolved, "contigs", ()))
    params = getattr(getattr(resolved, "parameters", None), "relatedness", None)
    if n_samples == 0 or n_contigs == 0:
        return _WORKER_BASE_BYTES
    max_per_contig = int(getattr(params, "max_contig_sites", _DEFAULT_EST_SITES_PER_CONTIG))
    est_sites = n_contigs * min(max_per_contig, _DEFAULT_EST_SITES_PER_CONTIG)
    cells = n_samples * est_sites
    if int(getattr(params, "source_populations", 1)) >= 2:
        if cells * _TWO_SOURCE_PACKED_CHILD_BYTES <= int(_rel_params.ANCESTRY_CHILD_CACHE_BYTES):
            return _WORKER_BASE_BYTES + cells * _TWO_SOURCE_DENSE_CELL_BYTES
        return _WORKER_BASE_BYTES + cells * _TWO_SOURCE_CELL_BYTES + _TWO_SOURCE_SCRATCH_BYTES
    chunk_bytes = int(_rel_params.ANCESTRY_CHUNK_BYTES)
    if cells * _ONE_SOURCE_SCREEN_BYTES <= chunk_bytes:
        return _WORKER_BASE_BYTES + cells * _ONE_SOURCE_CELL_BYTES
    return _WORKER_BASE_BYTES + cells * _ONE_SOURCE_CHUNKED_CELL_BYTES + chunk_bytes


def _ready_bytes(root, contigs, samples: int, model_bytes: int) -> int:
    """Price the family fit and the two-contig evidence prefetch as separate peaks."""
    from ...store.store import CheckpointStore

    # Three dense 8-byte pair tables plus their initial snapshots. Allow also the
    # packed pair screen, active offers and temporary pair indices.
    pairs = (2 * 3 * 8 + 32) * samples * samples
    store = CheckpointStore(root)
    previous = peak = 0
    for contig in contigs:
        info = store.contig(contig).info("evidence")
        current = 0 if info is None else int(info.decoded_bytes)
        peak = max(peak, previous + current)
        previous = current
    return model_bytes + max(pairs, peak)


def task(key: Any, context: StageRun) -> Task:
    """Declare the families task with the unchanged live team argument."""
    from .families_task import run_stage

    model_bytes = _working_set_bytes(context)
    return Task(
        key, run_stage,
        args=(context.root, context.resolved, context.maps),
        kwargs={"reverse": bool(context.manifest["ties"]["reverse"]), "scratch": context.scratch},
        inputs=(
            *(RecordKey(c, "evidence") for c in context.resolved.contigs),
            RecordKey("run", "observation"),
        ),
        outputs=(RecordKey("run", "relatedness/families"),),
        resources=ResourceRequest(
            min_cores=1, max_cores=context.cores, working_set_bytes=model_bytes,
        ),
        working_set_probe=partial(
            _ready_bytes, context.root, context.resolved.contigs, len(getattr(context.resolved, "sample_ids", ())), model_bytes
        ),
        thread_argument="team",
    )
