"""Declare independent discovery blocks and publish complete results by derivation.

A block is done exactly when its scientific record exists under the expected
identity, including an explicit uninformative result. Plan and completion records
are checked consequences, never shortcuts around missing blocks. Timings and
resource models live here; scientific functions receive explicit settings only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...contracts.genetic_map import GeneticMapSet
    from ..configure import ResolvedConfiguration

import os
import time
from collections.abc import Sequence
from dataclasses import asdict, replace

import numpy as np

from ...contracts.discovery import DiscoveryBlockResult, DiscoveryPlan
from ...core.concurrency import threaded_each
from ...core.errors import InvariantError
from ...core.ties import TieSettings
from ...science.discovery.diagnostics import BlockDiagnostics, DiagnosticOptions
from ...science.discovery.fixed_k.workspace import search_bytes
from ...science.discovery.parameters import PROBABILITY_BAND, DiscoveryParameters
from ...science.discovery.release import DiscoveredBlock
from ...science.discovery.run import BlockEvidence, discover_block
from ...store.container import CheckpointFile
from ...store.protocol import mark_complete, publish, publish_many, resume
from ..context import StageRun
from ..framework import (
    ALL_CORES, ClaimedBatch, Expansion, RecordKey, ResourceRequest, Task, TaskKey,
    claim_with_progress, discovery_block_bytes, record_keys, require_record, unit_progress,
)
from ..inputs.products import required_product, task_inputs
from .records import PLAN, BlockAdapter, PlanAdapter, block_key, diagnostic_key

__all__ = [
    "discovery_tasks",
    "execute_block",
    "execute_block_batch",
    "publish_plan",
    "complete_contig",
    "complete_contig_receipt",
    "block_task_bytes",
]

# Realistic worker baseline in bytes for the discovery working-set estimate (A36-16); execution only.
_TASK_BASE_BYTES = 256 << 20
_DEFAULT_TIES = TieSettings()
_DEFAULT_DIAGNOSTICS = DiagnosticOptions()


def block_task_bytes(
    evidence: BlockEvidence,
    parameters: DiscoveryParameters,
    *,
    founders: int = 32,
    threads: int = 1,
) -> int:
    """Report the working-set estimate as a function of K and planned threads; never limit science."""
    n, sites = evidence.likelihoods.shape[:2]
    kept = int(np.count_nonzero(evidence.kept))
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
        base_bytes=_TASK_BASE_BYTES,
    )


def _chunk_bytes(chunk, parameters, founders: int, threads: int) -> int:
    """Peak of the active search plus the full-span arrays awaiting batch publication.

    Padding is unbounded by the discovery-site cap. Each finished block retains
    calls (int8), probabilities (float64), support (int32), positions and a kept mask.
    The active block already includes its own release in block_task_bytes.
    """
    peak = pending = 0
    for block in chunk:
        peak = max(peak, pending + block_task_bytes(block, parameters, founders=founders, threads=threads))
        pending += (13 * founders + 9) * len(block.positions)
    return peak


def publish_plan(file: CheckpointFile, identity: str, block_spans: np.ndarray) -> int:
    """Publish or check the ordered working-map block spans before any block task executes."""
    spans = np.asarray(block_spans, dtype=np.int64).reshape(-1, 2)
    blocks = int(len(spans))
    adapter = PlanAdapter()
    existing = resume(file, PLAN, identity)
    if existing is not None:
        plan = adapter.decode(existing.payload)
        if plan.blocks != blocks or not np.array_equal(plan.block_spans, spans):
            raise InvariantError("discovery plan block spans differ from partitioned blocks")
        return blocks
    publish(file, PLAN, identity, adapter.encode(DiscoveryPlan(blocks=blocks, block_spans=spans)))
    return blocks


def _block_team(threads: int):
    """Refresh the task's live share inside an engine worker, else use the explicit thread count."""
    from ...engine.cpu import pool_seat, share_reader, thread_budget

    return share_reader() if (thread_budget() is not None or pool_seat() is not None) else max(1, int(threads))


def _discover_block_entries(
    evidence: BlockEvidence,
    key: str,
    identity: str,
    parameters: DiscoveryParameters,
    adapter: BlockAdapter,
    *,
    outlier_rate: float,
    bin_reset: float,
    intervals: np.ndarray | None,
    allele_misread: float,
    ties: TieSettings,
    diagnostics: DiagnosticOptions,
    team,
    progress,
) -> tuple[DiscoveredBlock | None, tuple[tuple[str, str, object], tuple[str, str, object]]]:
    collector = BlockDiagnostics(diagnostics)
    wall, cpu = time.perf_counter(), time.process_time()
    result = discover_block(
        evidence,
        parameters,
        outlier_rate=outlier_rate,
        bin_reset=bin_reset,
        intervals=intervals,
        allele_misread=allele_misread,
        reverse=ties.reverse,
        keep=ties.keep,
        diagnostics=collector,
        threads=team,
        map_work=threaded_each,
        progress=progress,
    )
    measured = replace(
        collector.snapshot(), wall_seconds=time.perf_counter() - wall, cpu_seconds=time.process_time() - cpu
    )
    block_record = adapter.encode(
        DiscoveryBlockResult(
            block=evidence.block,
            kind="uninformative" if result is None else "discovered",
            result=result,
        )
    )
    return result, (
        (diagnostic_key(evidence.block), identity, {"schema": 1, **asdict(measured)}),
        (key, identity, block_record),
    )


def execute_block(
    file: CheckpointFile,
    identity: str,
    evidence: BlockEvidence,
    parameters: DiscoveryParameters,
    *,
    outlier_rate: float,
    bin_reset: float,
    intervals: np.ndarray | None = None,
    allele_misread: float = 0.0,
    ties: TieSettings = _DEFAULT_TIES,
    diagnostics: DiagnosticOptions = _DEFAULT_DIAGNOSTICS,
    threads: int = 1,
    return_result: bool = True,
) -> DiscoveredBlock | None:
    """Resume or compute one block; publish diagnostics before the complete scientific record.
    ``bin_reset``: the block's reset probability between switching bins on the working map
    (science.discovery.run.block_bin_reset); ``intervals``: Morgans between its adjacent discovery sites
    (science.discovery.run.block_intervals), the panel score's copying model."""
    key = block_key(evidence.block)
    adapter = BlockAdapter()
    staged: list[tuple[tuple[str, str, object], tuple[str, str, object]]] = []

    def _load() -> DiscoveredBlock | None:
        payload = require_record(file, key, identity, error="completed discovery claim has no record")
        return adapter.decode(payload).result if return_result else None

    def _compute(progress) -> DiscoveredBlock | None:
        result, entries = _discover_block_entries(
            evidence, key, identity, parameters, adapter,
            outlier_rate=outlier_rate, bin_reset=bin_reset, intervals=intervals,
            allele_misread=allele_misread, ties=ties, diagnostics=diagnostics,
            team=_block_team(threads), progress=progress,
        )
        staged.append(entries)
        return result if return_result else None

    return claim_with_progress(
        file, key, identity, load=_load, compute=_compute, save=lambda _: publish_many(file, staged.pop())
    )


_BATCH_FLUSH_SECONDS = 10.0


def execute_block_batch(
    file: CheckpointFile,
    identities: Sequence[str],
    evidences: Sequence[BlockEvidence],
    parameters: DiscoveryParameters,
    *,
    outlier_rate: float,
    bin_resets: Sequence[float],
    intervals: Sequence[np.ndarray],
    allele_misread: float = 0.0,
    ties: TieSettings = _DEFAULT_TIES,
    diagnostics: DiagnosticOptions = _DEFAULT_DIAGNOSTICS,
    threads: int = 1,
    return_results: bool = True,
) -> tuple[DiscoveredBlock | None, ...]:
    """Resume or compute a chunk of blocks, batching fast publishes while preserving completed work on interrupt.

    Fast chunks flush all new diagnostic + block records in one atomic ``publish_many`` call (M-P05).
    Long-running chunks flush periodically (every ``_BATCH_FLUSH_SECONDS``) and any interruption or error
    flushes already-completed blocks before unwinding so resume never discards completed work (F208).
    """
    adapter = BlockAdapter()
    results: list[DiscoveredBlock | None] = []
    team = _block_team(threads)
    with ClaimedBatch(file) as batch:
        last_flush = time.monotonic()
        try:
            for identity, evidence, br, iv in zip(identities, evidences, bin_resets, intervals, strict=True):
                key = block_key(evidence.block)
                with batch.acquire(key, identity) as needed:
                    if needed is None:
                        continue
                    if not needed:
                        if return_results:
                            payload = require_record(file, key, identity, error="completed discovery claim has no record")
                            results.append(adapter.decode(payload).result)
                        continue
                    progress = unit_progress(file, key, identity)
                    result, entries = _discover_block_entries(
                        evidence, key, identity, parameters, adapter,
                        outlier_rate=outlier_rate, bin_reset=float(br), intervals=iv,
                        allele_misread=allele_misread, ties=ties, diagnostics=diagnostics,
                        team=team, progress=progress,
                    )
                    batch.stage(entries, progress=progress)
                    if return_results:
                        results.append(result)
                    now = time.monotonic()
                    if now - last_flush >= _BATCH_FLUSH_SECONDS:
                        batch.flush()
                        last_flush = now
        except BaseException:
            try:
                batch.flush()
            except Exception:
                pass
            raise
    batch.raise_if_busy()
    return tuple(results) if return_results else ()


def complete_contig(file: CheckpointFile, identities: dict[str, str]) -> None:
    """Derive contig completion from the plan and every per-block scientific record."""
    mark_complete(file, "discovery", identities)


def complete_contig_receipt(file: CheckpointFile, contig: str, identities: dict[str, str]) -> dict[RecordKey, str]:
    """complete_contig, replying with the records it checked: mark_complete has verified every
    record's envelope against ``identities``, so the run's completion step takes the receipt instead of deriving and
    checking the whole block domain again in the coordinator (one contig at a time, after the graph)."""
    complete_contig(file, identities)
    return {RecordKey(contig, key): identity for key, identity in identities.items()}


def discovery_tasks(
    contig: str,
    blocks: Sequence[BlockEvidence],
    parameters: DiscoveryParameters,
    *,
    file: CheckpointFile,
    identities: dict[str, str],
    outlier_rate: float,
    bin_resets: Sequence[float],
    intervals: Sequence[np.ndarray],
    allele_misread: float = 0.0,
    ties: TieSettings = _DEFAULT_TIES,
    diagnostics: DiagnosticOptions = _DEFAULT_DIAGNOSTICS,
    dependencies: tuple[TaskKey, ...] = (),
    max_cores: int = ALL_CORES,
    estimated_founders: int = 32,
) -> tuple[Task, ...]:
    """Declare plan, independent blocks and final completion for one evidence contig.

    Blocks must cover its complete contiguous index domain in order, including
    uninformative blocks. Upstream evidence identity and policy are supplied by
    orchestration; task execution and completion order cannot change derivation.
    ``bin_resets``: one reset probability per block (science.discovery.run.block_bin_reset on the working map).
    ``intervals``: one float64[L_b - 1] per block, Morgans between its discovery sites (block_intervals).
    """
    if tuple(block.block for block in blocks) != tuple(range(len(blocks))):
        raise InvariantError("discovery tasks require the complete ordered block domain")
    if max_cores < 1:
        raise InvariantError("discovery max_cores must be positive")
    if len(bin_resets) != len(blocks) or len(intervals) != len(blocks):
        raise InvariantError("discovery tasks require one bin reset and one interval array per block")
    plan_spans = np.array(
        [(int(block.site_start), int(block.site_start) + len(block.positions)) for block in blocks],
        dtype=np.int64,
    ).reshape(-1, 2)
    plan_identity = identities[PLAN]
    plan_key = TaskKey("discovery", "plan", contig)
    tasks = [
        Task(
            plan_key,
            publish_plan,
            (file, plan_identity, plan_spans),
            depends_on=dependencies,
            inputs=(RecordKey(contig, "evidence"),),
            outputs=(RecordKey(contig, PLAN),),
            affinity=contig,
        )
    ]
    block_tasks = []
    planned_threads = (os.cpu_count() or 1) if max_cores >= ALL_CORES else max_cores
    n_blocks = len(blocks)
    chunk_size = (
        min(8, max(1, n_blocks // (2 * max(1, planned_threads))))
        if n_blocks > max(16, 4 * max(1, planned_threads))
        else 1
    )
    shared_kwargs = dict(ties=ties, diagnostics=diagnostics, outlier_rate=outlier_rate, allele_misread=allele_misread)
    block_inputs = record_keys(contig, ("evidence", PLAN))
    for start in range(0, n_blocks, chunk_size):
        chunk = tuple(blocks[start : start + chunk_size])
        single = chunk_size == 1
        unit = str(chunk[0].block) if single else f"{chunk[0].block}-{chunk[-1].block}"
        key = TaskKey("discovery", "block", contig, unit)
        block_tasks.append(key)
        if single:
            block = chunk[0]
            fn, args = execute_block, (file, identities[block_key(block.block)], block, parameters)
            extra = dict(bin_reset=float(bin_resets[block.block]), intervals=intervals[block.block], return_result=False)
        else:
            fn = execute_block_batch
            args = (file, tuple(identities[block_key(b.block)] for b in chunk), chunk, parameters)
            extra = dict(
                bin_resets=tuple(float(bin_resets[b.block]) for b in chunk),
                intervals=tuple(intervals[b.block] for b in chunk),
                return_results=False,
            )
        outputs = record_keys(contig, [name for b in chunk for name in (block_key(b.block), diagnostic_key(b.block))])
        tasks.append(
            Task(
                key, fn, args, kwargs={**shared_kwargs, **extra}, depends_on=(plan_key,),
                inputs=block_inputs, outputs=outputs,
                resources=ResourceRequest(
                    1, max_cores,
                    _chunk_bytes(chunk, parameters, estimated_founders, planned_threads),
                    cost=float(sum(max(1, int(np.count_nonzero(b.kept))) for b in chunk)),
                    width=max(1, int(planned_threads)),
                ),
                affinity=None, thread_argument="threads",
            )
        )
    tasks.append(
        Task(
            TaskKey("discovery", "complete", contig),
            complete_contig_receipt,
            (file, contig, dict(identities)),
            depends_on=tuple(block_tasks) or (plan_key,),
            inputs=record_keys(contig, tuple(identities)),
            affinity=contig,
        )
    )
    return tuple(tasks)


def run(
    root: str, contig: str, resolved: ResolvedConfiguration, maps: GeneticMapSet, ties: TieSettings, *, cores: int = 1
) -> Expansion:
    """Expand a contig into discovery's plan, independent block tasks and checked gather."""
    from ...science.discovery.blocks import partition_blocks
    from ...science.discovery.run import bin_reset, block_evidence
    from ..evidence import records
    from ..relatedness.working_map import working_maps
    from . import records as discovery_records

    reader, store = task_inputs(root)
    # A contig with a checked plan and every block published under the expected identities needs only
    # its completion step. Expanding it would schedule one resume task per block, decoding stored results
    # only to return them. No completion marker substitutes for the envelope checks.
    done = discovery_records.result_reader(store, reader.manifest, product="discovery", contig=contig)
    if done is not None:
        identities = dict(done.identities)
        return Expansion(
            (),
            Task(
                TaskKey("discovery", "complete", contig),
                complete_contig_receipt,
                (store.contig(contig), contig, identities),
                inputs=record_keys(contig, tuple(identities)),
                affinity=contig,
            ),
        )
    # The working map (the configured one, or with an adopted rate the relatedness estimate as fallback rate)
    # partitions discovery blocks (H1/H2) and prices switches between HMM bins (H3); discovery's identities bind it.
    genetic_map = working_maps(store, reader.manifest, maps).for_contig(contig)
    evidence = required_product(reader, records, "evidence", contig)
    founder = evidence.founder_view()
    block_spans = partition_blocks(
        founder.positions,
        genetic_map,
        founder.site_information,
        founder.discovery_sites,
        resolved.parameters.discovery.blocks,
    )
    blocks = tuple(
        block_evidence(founder, index, span=(int(start), int(stop)))
        for index, (start, stop) in enumerate(block_spans)
    )
    # Compute cumulative Morgans once across all discovery sites instead of twice per block.
    contig_morgans = np.asarray(genetic_map.cumulative_morgans(founder.positions), dtype=np.float64)
    discovery_mask = np.asarray(founder.discovery_sites, dtype=np.bool_)
    block_morgans = tuple(
        contig_morgans[int(start) : int(stop)][discovery_mask[int(start) : int(stop)]]
        for start, stop in block_spans
    )
    from ..observation import records as observation_records

    observed = observation_records.load(store, reader.manifest)
    tasks = discovery_tasks(
        contig,
        blocks,
        resolved.parameters.discovery,
        outlier_rate=float(observed["outlier_rate_blocks"]), allele_misread=float(observed["allele_misread"]),
        bin_resets=tuple(bin_reset(m, resolved.parameters.discovery) for m in block_morgans),
        intervals=tuple(np.ascontiguousarray(np.diff(m), dtype=np.float64) for m in block_morgans),
        file=store.contig(contig),
        identities=discovery_records.expected(
            store, reader.manifest, product="discovery", contig=contig, blocks=len(block_spans)
        ).identities,
        ties=ties,
        max_cores=cores,
    )
    return Expansion(tasks[:-1], tasks[-1])


def task(key, context: StageRun) -> Task:
    """Declare discovery's production contig entry and its expanding block graph."""
    return Task(
        key, run,
        (context.root, key.scope, context.resolved, context.maps, context.ties),
        kwargs={"cores": context.cores},
        inputs=(RecordKey(key.scope, "evidence"),),
        resources=ResourceRequest(1, context.cores),
    )
