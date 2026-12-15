"""Declare the production relatedness gather."""

from __future__ import annotations

from typing import Any

from ..context import StageRun
from ..framework import RecordKey, ResourceRequest, Task

_WORKER_BASE_BYTES = 256 << 20
# Per-(sample, site) footprint after streaming combine_with_sources + packed-55 ancestry_child:
# 1-source: child (72) + log_posterior (24) + scaled (12) + observed (1) + screen buffers (~108) = ~217 B/cell.
# 2-source: packed-55 ancestry_child (440) + ancestry_posterior (80) + child (72) + log_posterior (24)
#   + scaled (12) + observed (1) = ~629 B/cell.
_ONE_SOURCE_CELL_BYTES = 224
_TWO_SOURCE_CELL_BYTES = 640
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
    cell_bytes = (
        _TWO_SOURCE_CELL_BYTES if int(getattr(params, "source_populations", 1)) >= 2 else _ONE_SOURCE_CELL_BYTES
    )
    return _WORKER_BASE_BYTES + n_samples * est_sites * cell_bytes


def task(key: Any, context: StageRun) -> Task:
    """Declare the families task with the unchanged live team argument."""
    from .families_task import run_stage

    return Task(
        key, run_stage,
        args=(context.root, context.resolved, context.maps),
        kwargs={"reverse": bool(context.manifest["ties"]["reverse"])},
        inputs=(
            *(RecordKey(c, "evidence") for c in context.resolved.contigs),
            RecordKey("run", "observation"),
        ),
        outputs=(RecordKey("run", "relatedness/families"),),
        resources=ResourceRequest(
            min_cores=1, max_cores=context.cores, working_set_bytes=_working_set_bytes(context),
        ),
        thread_argument="team",
    )
