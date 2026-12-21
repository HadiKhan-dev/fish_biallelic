"""Declare selection block/context tasks and resume the initial, l1 and l2 rounds.

Owns LS23-LS31 orchestration: evidence slices, explicit CPU teams, independent
work units, deterministic gathers, publication and the context-assembly boundary.
Science never schedules or reads records. The engine owns admission and memory;
working-set estimates below are declarations, never private scientific budgets.
Method: docs/methods/local_selection.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..configure import ResolvedConfiguration
    from ...contracts.genetic_map import GeneticMapSet
    from ...core.ties import TieSettings

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Any, Protocol, cast

import numpy as np

from ...contracts.assembly import AssemblyProduct
from ...contracts.discovery import DiscoveredBlock, UnexplainedCopyEstimate
from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.likelihoods import CodedLikelihoods, gather_likelihoods
from ...contracts.observations import PairArray, dense_observed
from ...contracts.panels import ComponentPanel, LocalPanel, materialise_released
from ...contracts.payload import to_payload
from ...contracts.selection import ContextProposal, RefitSummary
from ...core.errors import InvariantError, SettingsError
from ...core.positions import coordinate_order
from ...core.sizes import shallow_bytes
from ...core.ties import TieCount, TieCounts
from ...engine.cpu import share_reader, thread_team
from ...engine.lanes import CONTIG_LANE_CORES, minimum_teams
from ...science.assembly.run import AssemblyResult
from ...science.discovery.parameters import DiscoveryParameters
from ...science.selection.context_refit import (
    ContextRefitTask,
    RefitFinished,
    finish_component,
    refit_component,
    refit_task_bytes,
    refit_tasks,
)
from ...science.selection.diagnostics import CensusSink
from ...science.selection.parameters import (
    CHUNK_BLOCKS,
    CHUNK_FLOOR,
    CHUNK_TASKS_PER_CPU,
    CHUNK_WAVES,
    L2_CHUNK_BLOCKS,
    L2_MIN_CHUNK_BLOCKS,
    L2_TASKS_PER_CPU,
    LANE_MIN_WIDTH,
    LANE_WIDTH,
    REFIT_BATCH_MAX,
    SHARE_REREAD_SECONDS,
    SMALL_COHORT_CHUNK_BLOCKS,
    SMALL_COHORT_TASKS_PER_CPU,
    TASK_WORKSPACE_BASE_BYTES,
    SelectionParameters,
)
from ...science.selection.rounds import BlockSelection, BlockTask, block_task_bytes, near_taper_key, select_task
from ...science.selection.run import initial_tasks, round_names, round_tasks
from ...science.shared.observation import background_likelihoods, mix_likelihoods
from ...store.mapped import scratch_arrays
from ...store.progress import UnitProgress
from ...store.protocol import ClaimBusy, publish_many, read_items
from ...store.store import CheckpointStore
from ..context import StageRun
from ..framework import (
    ClaimedBatch, Expansion, RecordKey, ResourceRequest, ResultRef, Task, TaskKey,
    claim_or_load, claim_with_progress, gather_expansion, receipt_if_present, record_keys, require_receipt, unit_progress,
)
from ..inputs.chain import _chain_evidence, _chain_input
from ..inputs.products import task_inputs
from .records import (
    SCHEMA as SELECTION_SCHEMA,
    SelectionRecords,
    encode_outcome,
    encode_panel,
    encode_release,
)

__all__ = [
    "round_expansion",
    "context_expansion",
    "SelectionSession",
    "selection_round_task",
]


# (selection parameters, discovery parameters, the copying rate per Morgan, the contig's estimate of the unexplained
# copy's mass: contracts.discovery.UnexplainedCopyEstimate, from the contig's discovered blocks)
BlockSettings = tuple[SelectionParameters, DiscoveryParameters, float, float]


class FounderEvidence(Protocol):
    """Immutable contig founder-view evidence, shared by rounds and context assembly."""

    positions: np.ndarray
    likelihoods: np.ndarray | CodedLikelihoods
    observed: np.ndarray | PairArray
    loo_frequencies: np.ndarray


@dataclass(frozen=True)
class _BlockEvidence:
    """Minimal immutable evidence projection needed by `_run_block` / `select_task`."""

    likelihoods: np.ndarray | CodedLikelihoods
    observed: np.ndarray | PairArray
    loo_frequencies: np.ndarray | None
    search_alleles_reversed: bool = False


# Bound concurrent claim descriptors independently of the staged payload size.
_PUBLISH_BATCH_MAX = 64
# Largest decoded l1 batch on the eight 4.47 simulation arms was 1.04 MiB.
# Allow room for Python containers, then publish before starting another block.
_PUBLISH_BYTES = 16 << 20


def _publication_bytes(payload) -> int:
    """Retained plain publication objects. Count shared buffers conservatively at each reference."""
    size = shallow_bytes(payload)
    if isinstance(payload, np.ndarray):
        return size if payload.flags.owndata else size + payload.nbytes
    if isinstance(payload, dict):
        return size + sum(shallow_bytes(key) + _publication_bytes(value) for key, value in payload.items())
    if isinstance(payload, (tuple, list)):
        return size + sum(_publication_bytes(value) for value in payload)
    return size


def _trim_block_task(block: BlockTask, *, keep_witnessed_release: bool = False) -> BlockTask:
    """Drop provably unreachable incumbent release/panel payloads before shipping a chunk over IPC.

    When ``keep_witnessed_release=True`` (used by ``round_expansion``), a direct incumbent release
    (``context_cells == 0``) is retained even when ``block.witness`` is present so ``select_block``
    can reuse the O(N*L*K^2) release statistics and apply O(K*L) context-witness rescue directly."""
    drop_release = block.incumbent_release is not None and (
        getattr(block.incumbent_release, "context_cells", 0) != 0
        or (not keep_witnessed_release and block.witness is not None)
    )
    drop_panel = (
        block.incumbent_panel is not None and not block.incumbent_withheld_by_ties
        and near_taper_key(block.incumbent) is None
    )
    if not drop_release and not drop_panel:
        return block
    return replace(
        block,
        incumbent_release=None if drop_release else block.incumbent_release,
        incumbent_panel=None if drop_panel else block.incumbent_panel,
    )


def _block_publish_records(scope: SelectionRecords, selection: BlockSelection) -> list[tuple[str, str, Any]]:
    """Ordered (memo-before-block) publication entries matching `SelectionRecords.save_block`."""
    index = selection.index
    entries: list[tuple[str, str, Any]] = []
    if scope.round_name != scope.final_round:
        if selection.memo is None:
            raise InvariantError(f"selection {scope.contig}/{scope.round_name}/{index} has no required memo")
        entries.append((scope.key("memo", index), scope.derivation("memo", index), to_payload(selection.memo)))
    payload = dict(
        schema=SELECTION_SCHEMA,
        index=index,
        panel=encode_panel(selection.panel),
        outcome=encode_outcome(selection.outcome),
        release=encode_release(selection.release),
        summary=to_payload(selection.summary),
    )
    entries.append((scope.key("block", index), scope.derivation("block", index), payload))
    return entries


def _compute_block(
    block: BlockTask,
    settings: BlockSettings,
    evidence: FounderEvidence | _BlockEvidence,
    *,
    outlier_rate: float,
    allele_misread: float = 0.0,
    reverse: bool,
    census_sink: CensusSink | None = None,
    threads: int = 1,
    memo_scope: SelectionRecords | None = None,
    memo_reader: Any = None,
    progress: UnitProgress | None = None,
) -> BlockSelection:
    # Recorded graph rounds carry only the previous outcomes/releases. Load the prior block's memo
    # lazily at its consumer (via a shared batch reader when chunked) so unchanged l2 blocks skip
    # reading and decoding memo/l1 altogether.
    load_memo = (
        (lambda idx=block.index: memo_scope.load_memo(idx, reader=memo_reader))
        if (memo_scope is not None and block.memo is None)
        else None
    )
    with thread_team(default=threads):
        return select_task(
            block,
            evidence.likelihoods,
            evidence.observed,
            settings,
            cohort=evidence.loo_frequencies,
            outlier_rate=outlier_rate,
            allele_misread=allele_misread,
            reverse=reverse,
            search_alleles_reversed=getattr(evidence, "search_alleles_reversed", False),
            census_sink=census_sink,
            threads=share_reader(SHARE_REREAD_SECONDS),
            progress=progress,
            load_memo=load_memo,
        )


def _run_block(
    block: BlockTask,
    settings: BlockSettings,
    evidence: FounderEvidence | _BlockEvidence,
    scope: SelectionRecords | None,
    *,
    outlier_rate: float,
    allele_misread: float = 0.0,
    reverse: bool,
    census_sink: CensusSink | None = None,
    threads: int = 1,
    memo_scope: SelectionRecords | None = None,
    retain_memo: bool = True,
) -> BlockSelection:
    """Execute one block with its allocated team; publish memo before block in one batch when recording."""
    if scope is None:
        return _compute_block(
            block,
            settings,
            evidence,
            outlier_rate=outlier_rate,
            allele_misread=allele_misread,
            reverse=reverse,
            census_sink=census_sink,
            threads=threads,
            memo_scope=memo_scope,
        )
    key, identity = scope.key("block", block.index), scope.derivation("block", block.index)

    def _load() -> BlockSelection:
        saved = scope.load_block(block.index, memos=retain_memo)
        assert saved is not None
        return saved

    def _compute(progress: UnitProgress) -> BlockSelection:
        return _compute_block(
            block, settings, evidence, outlier_rate=outlier_rate, allele_misread=allele_misread,
            reverse=reverse, census_sink=census_sink, threads=threads, memo_scope=memo_scope, progress=progress,
        )

    def _save(result: BlockSelection) -> None:
        if isinstance(scope, SelectionRecords):
            publish_many(scope.file, _block_publish_records(scope, result))
        else:
            scope.save_block(result)

    result = claim_with_progress(scope.file, key, identity, load=_load, compute=_compute, save=_save)
    # Publication retains the complete memo for resume and the next round.
    # The gather needs the outcome/release, and can drop the memo immediately.
    return result if retain_memo else replace(result, memo=None)


def _run_blocks(
    blocks: tuple[BlockTask, ...],
    settings: BlockSettings,
    evidence: FounderEvidence | _BlockEvidence,
    scope: SelectionRecords | None,
    *,
    outlier_rate: float,
    allele_misread: float = 0.0,
    reverse: bool,
    census_sink: CensusSink | None = None,
    threads: int = 1,
    memo_scope: SelectionRecords | None = None,
    retain_memos: bool = True,
    return_records: bool = True,
) -> tuple[BlockSelection, ...] | tuple[int, ...]:
    """Several blocks of one round in one engine task, in turn; each claims its own record and re-reads
    the task's CPU share. Publish the chunk together unless retained bytes or claim count
    require an earlier flush. One block and its memo always publish in the same batch."""
    from ...engine.cpu import current_budget, pool_seat, thread_budget

    live_budget = thread_budget() is not None or pool_seat() is not None
    if scope is None or not isinstance(scope, SelectionRecords):
        results = []
        busy = None
        for block in blocks:
            try:
                result = _run_block(
                    block,
                    settings,
                    evidence,
                    scope,
                    outlier_rate=outlier_rate,
                    allele_misread=allele_misread,
                    reverse=reverse,
                    census_sink=census_sink,
                    threads=max(1, int(current_budget().threads())) if live_budget else max(1, int(threads)),
                    memo_scope=memo_scope,
                    retain_memo=retain_memos,
                )
            except ClaimBusy as error:
                busy = error
            else:
                results.append(result if return_records else result.index)
        if busy is not None:
            raise busy
        return tuple(results)

    results_batched: list[Any] = []
    pending_bytes = 0
    with ClaimedBatch(scope.file, max_pending=_PUBLISH_BATCH_MAX) as batch:
        with ExitStack() as memo_stack:
            memo_reader = None
            if isinstance(memo_scope, SelectionRecords):
                keys = tuple(memo_scope.key("memo", block.index) for block in blocks if block.memo is None)
                memo_reader = memo_stack.enter_context(memo_scope.file.batch(keys=keys))
            for block in blocks:
                team = max(1, int(current_budget().threads())) if live_budget else max(1, int(threads))
                key, identity = scope.key("block", block.index), scope.derivation("block", block.index)
                with batch.acquire(key, identity) as needed:
                    if needed is None:
                        continue
                    if not needed:
                        if return_records:
                            saved = scope.load_block(block.index, memos=retain_memos)
                            assert saved is not None
                            results_batched.append(saved)
                        else:
                            results_batched.append(block.index)
                        continue
                    progress = unit_progress(scope.file, key, identity)
                    result = _compute_block(
                        block, settings, evidence, outlier_rate=outlier_rate, allele_misread=allele_misread,
                        reverse=reverse, census_sink=census_sink, threads=team,
                        memo_scope=memo_scope, memo_reader=memo_reader, progress=progress,
                    )
                    entries = _block_publish_records(scope, result)
                    batch.stage(entries, progress=progress)
                    if not return_records and len(blocks) > 1:
                        pending_bytes += _publication_bytes(entries)
                        if pending_bytes >= _PUBLISH_BYTES:
                            batch.flush()
                            pending_bytes = 0
                    del entries
                    results_batched.append(
                        (result if retain_memos else replace(result, memo=None)) if return_records else block.index
                    )
                    del result
    batch.raise_if_busy()
    return tuple(results_batched)


def _block_saved_in_batch(scope: SelectionRecords, index: int, reader: Any) -> bool:
    """Check whether ``index`` has matching persisted block (and required memo) without decoding arrays."""
    block_rec = read_items(
        scope.file, scope.key("block", index), scope.derivation("block", index), ("schema",), reader=reader
    )
    if block_rec is None:
        return False
    if block_rec.payload.get("schema") != SELECTION_SCHEMA:
        raise InvariantError(f"selection block schema {block_rec.payload.get('schema')} != {SELECTION_SCHEMA}")
    if scope.round_name != scope.final_round:
        memo_rec = read_items(
            scope.file, scope.key("memo", index), scope.derivation("memo", index), ("schema",), reader=reader
        )
        if memo_rec is None:
            return False
    return True


def _gather_round(
    scope: SelectionRecords | None,
    indices: tuple[int, ...],
    saved: Sequence[BlockSelection | int],
    completed: Sequence[BlockSelection | int | tuple[BlockSelection | int, ...]],
    *,
    return_mode: str = "full",
) -> tuple[BlockSelection, ...] | tuple[int, ...]:
    finished = [item for result in completed for item in (result if isinstance(result, tuple) else (result,))]
    if return_mode != "full":
        seen = {item if isinstance(item, int) else item.index for item in (*saved, *finished)}
        if seen != set(indices):
            raise InvariantError(f"selection gather got {sorted(seen)}, expected {indices}")
        if scope is not None:
            scope.complete(indices)
        return () if return_mode == "none" else indices
    values = {cast(BlockSelection, item).index: cast(BlockSelection, item) for item in (*saved, *finished)}
    if set(values) != set(indices):
        raise InvariantError(f"selection gather got {sorted(values)}, expected {indices}")
    if scope is not None:
        scope.complete(indices)
    return tuple(values[index] for index in indices)


def _heaviest_first(units, costs):
    """Stable fixed-width integer passes give descending cost then increasing index in linear work."""
    indices = np.fromiter((unit.index for unit in units), dtype=np.int64, count=len(units))
    by_index = coordinate_order(indices)
    ranked = coordinate_order(-np.asarray(costs, dtype=np.int64)[by_index])
    return [units[i] for i in by_index[ranked]]


def _chunk_bytes(chunk, samples, prior_bytes, return_records):
    """Charge current scratch plus retained publications and lazy input memo growth."""
    peaks = [block_task_bytes(b, samples) + 2 * prior_bytes.get(b.index, 0) for b in chunk]
    if return_records:
        # Direct callers retain every result, even after an early flush.
        return sum(peaks) - (len(peaks) - 1) * TASK_WORKSPACE_BASE_BYTES
    return max(peaks) + (_PUBLISH_BYTES if len(peaks) > 1 else 0)


def round_expansion(
    blocks: Sequence[BlockTask],
    settings: BlockSettings,
    evidence: FounderEvidence,
    *,
    outlier_rate: float,
    allele_misread: float = 0.0,
    scope: SelectionRecords | None = None,
    contig: str = "fixture",
    round_name: str = "initial",
    reverse: bool = False,
    census_sink: CensusSink | None = None,
    max_threads: int = 1,
    memo_scope: SelectionRecords | None = None,
    retain_memos: bool = True,
    return_mode: str = "full",
) -> Expansion:
    """Declare only missing block tasks and a gather, in deterministic scientific order.

    This is the graph entry for an expanding selection round. It performs no fitting.
    Complete blocks resume from their persisted records. Recorded graph rounds
    load the previous memo only at its block consumer and omit it from gathered
    results; direct callers retain the historical in-memory memo route by default.
    When ``scope`` is provided and ``return_mode`` is ``"indices"`` or ``"none"``,
    chunk tasks persist their full records in one batch and return only block indices
    over worker IPC instead of full ``BlockSelection`` objects.
    Tasks declare working sets; the scheduler owns concurrency and CPU allocation.
    """
    if return_mode not in ("full", "indices", "none"):
        raise ValueError(f"unsupported selection return_mode {return_mode!r}")
    if scope is None:
        effective_mode = "full"
    else:
        effective_mode = return_mode
    saved: list[Any] = []
    pending: list[BlockTask] = []
    if scope is None:
        pending.extend(blocks)
    elif effective_mode != "full" and isinstance(scope, SelectionRecords):
        if hasattr(scope.file, "_ensure_verified"):
            scope.file._ensure_verified()
        with scope.file.batch() as reader:
            for block in blocks:
                if _block_saved_in_batch(scope, block.index, reader):
                    saved.append(block.index)
                else:
                    pending.append(block)
    elif isinstance(scope, SelectionRecords):
        with scope.file.batch() as reader:
            for block in blocks:
                prior = scope.load_block(block.index, memos=retain_memos, reader=reader)
                if prior is not None:
                    saved.append(prior)
                    continue
                pending.append(block)
    else:
        for block in blocks:
            prior = scope.load_block(block.index, memos=retain_memos)
            if prior is not None:
                saved.append(prior)
                continue
            pending.append(block)

    def cost(block: BlockTask) -> int:
        size = max(
            [
                len(block.latent),
                *(len(p) for p in block.proposals),
                *(len(p) for p in block.alternatives),
                0 if block.incumbent is None else len(block.incumbent.fit.panel),
            ]
        )
        return len(block.columns) * (size + 1) ** 2

    # Heaviest first. Cost-guided chunks scaled to contig-lane concurrency (CONTIG_LANE_CORES)
    # amortise coordinator turnaround and checkpoint publish lock/fsync overhead. In context-reuse
    # rounds (l2), 4-16-block publish chunks eliminate singleton lock storms; non-critical teamed
    # blocks (lane_team >= 2) group by matching team instead of breaking chunking into singletons.
    pending = _heaviest_first(pending, [cost(block) for block in pending])
    costs = [cost(block) for block in pending]
    prior_bytes = {}
    if isinstance(memo_scope, SelectionRecords):
        keys = {b.index: memo_scope.key("memo", b.index) for b in pending if b.memo is None}
        with memo_scope.file.batch(keys=keys.values()) as reader:
            prior_bytes = {i: info.decoded_bytes for i, key in keys.items() if (info := reader.info(key)) is not None}
    threads = max(1, int(max_threads))
    lane_cores = min(threads, CONTIG_LANE_CORES)
    observed_rows = evidence.observed.shape[0]
    small_cohort = observed_rows <= LANE_WIDTH
    # Context-reuse rounds are the context rounds after the first (l2 for the default context_levels); chunking only.
    is_reuse_round = round_name not in round_names(settings[0].context_levels)[:2]
    tasks_per_cpu = (
        L2_TASKS_PER_CPU
        if is_reuse_round
        else (SMALL_COHORT_TASKS_PER_CPU if small_cohort else CHUNK_TASKS_PER_CPU)
    )
    target_chunk_blocks = L2_CHUNK_BLOCKS if is_reuse_round else CHUNK_BLOCKS
    chunk_blocks = (
        L2_CHUNK_BLOCKS
        if is_reuse_round
        else (SMALL_COHORT_CHUNK_BLOCKS if small_cohort else max(CHUNK_BLOCKS * 2, 16))
    )
    count = min(len(pending), max(-(-len(pending) // target_chunk_blocks), tasks_per_cpu * lane_cores))
    average = sum(costs) / count if costs else 0.0
    total_cost = float(sum(costs))
    remaining = total_cost
    lane_team = -(-observed_rows // LANE_WIDTH)
    teams = minimum_teams(costs, [lane_team] * len(pending), lane_cores)
    chunks: list[list[BlockTask]] = []
    weights: list[float] = []
    chunk_teams: list[int] = []
    chunk_critical: list[bool] = []
    target = average
    for block, weight, team in zip(pending, costs, teams, strict=True):
        is_critical = (weight * lane_cores >= total_cost) and (team > 1)
        eff_team = team if (not is_reuse_round or is_critical) else 1
        can_group = (
            bool(chunks)
            and not is_critical
            and not chunk_critical[-1]
            and eff_team == chunk_teams[-1]
            and len(chunks[-1]) < chunk_blocks
            and (
                weights[-1] + weight <= target
                or (is_reuse_round and len(chunks[-1]) < L2_MIN_CHUNK_BLOCKS and weights[-1] + weight <= average)
            )
        )
        if can_group:
            chunks[-1].append(block)
            weights[-1] += weight
        else:
            target = max(average / CHUNK_FLOOR, min(average, remaining / (CHUNK_WAVES * lane_cores)))
            chunks.append([block])
            weights.append(float(weight))
            chunk_teams.append(eff_team)
            chunk_critical.append(is_critical)
        remaining -= weight
    tasks = []
    block_threads = (
        min(max_threads, max(1, -(-observed_rows // LANE_MIN_WIDTH))) if small_cohort else max_threads
    )
    block_evidence = _BlockEvidence(
        evidence.likelihoods,
        evidence.observed,
        evidence.loo_frequencies,
        getattr(evidence, "search_alleles_reversed", False),
    )
    return_records = effective_mode == "full"
    for chunk, weight, team in zip(chunks, weights, chunk_teams, strict=True):
        outputs: tuple[RecordKey, ...] = ()
        if scope is not None:
            for block in chunk:
                outputs += (RecordKey(contig, scope.key("block", block.index)),)
                if block.keep_memo:
                    outputs += (RecordKey(contig, scope.key("memo", block.index)),)
        trimmed_chunk = tuple(_trim_block_task(b, keep_witnessed_release=True) for b in chunk)
        tasks.append(
            Task(
                TaskKey("selection", f"blocks:{chunk[0].index:06d}", contig, round_name),
                _run_blocks,
                args=(trimmed_chunk, settings, block_evidence, scope),
                kwargs=dict(
                    outlier_rate=outlier_rate,
                    allele_misread=allele_misread,
                    reverse=reverse,
                    census_sink=census_sink,
                    memo_scope=memo_scope,
                    retain_memos=retain_memos,
                    return_records=return_records,
                ),
                # Small-cohort chunks may grow within their useful-width cap. At larger sample counts singleton chunks
                # may grow to the allocation and grouped chunks to their lane team, one thread per 64-sample lane
                # block (each block re-reads its team). A straggler's chunk starts on its minimum team; any chunk that
                # runs long beside waiting peers widens to its lane team at runtime (engine.cpu runtime widening).
                resources=ResourceRequest(
                    team,
                    max(team, block_threads if small_cohort or len(chunk) == 1 else min(lane_team, block_threads)),
                    _chunk_bytes(chunk, observed_rows, prior_bytes, return_records),
                    cost=weight,
                    width=1 if small_cohort else lane_team,
                ),
                outputs=outputs,
                thread_argument="threads",
            )
        )
    indices = tuple(block.index for block in blocks)
    return gather_expansion(
        tasks,
        TaskKey("selection", "selected", contig, round_name),
        _gather_round,
        args=(scope, indices, tuple(saved), tuple(ResultRef(task.key) for task in tasks)),
        kwargs=dict(return_mode=effective_mode),
        affinity=contig,
        outputs=() if scope is None else (RecordKey(contig, scope.key("selected")),),
    )


def _trim_refit_finished(result: RefitFinished) -> RefitFinished:
    """Drop unread diagnostic arrays from refit proposals before disk persistence or worker IPC (A13-S1)."""
    index, proposals, changes, fills, sites, founders, report = result
    trimmed = [
        p if (p.posterior_alt is None and p.support is None and p.unknown_slots is None)
        else replace(p, posterior_alt=None, support=None, unknown_slots=None)
        for p in proposals
    ]
    return (index, trimmed, changes, fills, sites, founders, report)


def _shares_likelihood_memory(gl: np.ndarray, likelihoods: Any) -> bool:
    """True when ``gl`` may alias ``likelihoods`` or a backing array inside a ``LikelihoodView`` wrapper."""
    seen: set[int] = set()
    cur: Any = likelihoods
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, np.ndarray):
            return bool(np.shares_memory(gl, cur))
        override_gl = getattr(cur, "override_gl", None)
        if isinstance(override_gl, np.ndarray) and np.shares_memory(gl, override_gl):
            return True
        if isinstance(cur, CodedLikelihoods) or type(cur).__name__ in ("LikelihoodWindows", "LikelihoodSlice"):
            return False
        if hasattr(cur, "source"):
            cur = cur.source
            continue
        if hasattr(cur, "base"):
            cur = cur.base
            continue
        return True
    return False


# Limit the simultaneous redraw background and mixed GL arrays during context preparation.
_REFIT_MIX_CHUNK_BYTES = 4 << 20


def _refit_input_bytes(samples: int, sites: int) -> int:
    """Peak while gathering dense GLs or converting the float32 cohort law, then mixing in chunks."""
    cells = max(0, int(samples)) * max(0, int(sites))
    return max(48 * cells, 40 * cells + min(_REFIT_MIX_CHUNK_BYTES, 32 * cells))


def _mix_refit_gl_in_place(
    gl: np.ndarray,
    law: np.ndarray,
    outlier_rate: float,
    allele_misread: float,
    *,
    reverse_alleles: bool,
    chunk_bytes: int = _REFIT_MIX_CHUNK_BYTES,
) -> None:
    """Compute background, optionally swap REF/ALT homozygotes, and mix ``gl`` in place in bounded chunks."""
    if not 0.0 <= float(outlier_rate) < 1.0:
        raise ValueError(f"an outlier rate is in [0, 1): {outlier_rate}")
    n_samples, n_sites, _ = gl.shape
    if n_samples == 0 or n_sites == 0:
        return
    if float(outlier_rate) == 0.0 and float(allele_misread) == 0.0:
        if reverse_alleles:
            tmp = np.empty(n_sites, dtype=gl.dtype)
            for s_idx in range(n_samples):
                np.copyto(tmp, gl[s_idx, :, 0])
                gl[s_idx, :, 0] = gl[s_idx, :, 2]
                gl[s_idx, :, 2] = tmp
        return
    budget = max(32, int(chunk_bytes))
    row_bytes = n_sites * 32  # bg float64 (8 B) + mixed float64[3] (24 B)
    row_step = max(1, min(n_samples, budget // row_bytes))
    site_step = n_sites if row_bytes <= budget else max(1, budget // (32 * row_step))
    for r0 in range(0, n_samples, row_step):
        r1 = min(n_samples, r0 + row_step)
        for c0 in range(0, n_sites, site_step):
            c1 = min(n_sites, c0 + site_step)
            gl_sub = gl[r0:r1, c0:c1]
            bg_sub = background_likelihoods(gl_sub, law[r0:r1, c0:c1])
            if reverse_alleles:
                for s_idx in range(r1 - r0):
                    tmp = gl_sub[s_idx, :, 0].copy()
                    gl_sub[s_idx, :, 0] = gl_sub[s_idx, :, 2]
                    gl_sub[s_idx, :, 2] = tmp
            gl[r0:r1, c0:c1] = mix_likelihoods(gl_sub, bg_sub, outlier_rate, allele_misread)
            del bg_sub


def _run_refit(
    task: ContextRefitTask,
    likelihoods: np.ndarray | CodedLikelihoods,
    observed: np.ndarray,
    cohort: np.ndarray,
    *,
    outlier_rate: float,
    allele_misread: float = 0.0,
    reverse: bool,
    census_sink: CensusSink | None = None,
    threads: int = 1,
    scope: SelectionRecords | None = None,
    trim: bool = False,
    scratch: str | None = None,
) -> RefitFinished:
    """Gather one component's private evidence and finish it on its allocated team."""
    if scope is not None:
        def _load() -> RefitFinished:
            saved = scope.load_refit(task.index)
            assert saved is not None
            return _trim_refit_finished(saved) if trim else saved

        return claim_or_load(
            scope.file, scope.key("refit", task.index), scope.derivation("refit", task.index),
            load=_load,
            compute=lambda: _run_refit(
                task, likelihoods, observed, cohort, outlier_rate=outlier_rate, allele_misread=allele_misread,
                reverse=reverse, census_sink=census_sink, threads=threads, trim=trim, scratch=scratch,
            ),
            save=scope.save_refit,
        )
    # The component's mixed likelihoods (the run's outlier rate against the cohort law, science.shared.observation).
    # Mix in place in bounded chunks so gl, background, and new_gl (float64[N, L_c, 3]) are never all live at once.
    gl = gather_likelihoods(likelihoods, task.columns)
    if (
        gl.dtype != np.float64
        or not gl.flags.c_contiguous
        or not gl.flags.writeable
        or not gl.flags.owndata
        or _shares_likelihood_memory(gl, likelihoods)
    ):
        gl = np.array(gl, dtype=np.float64, copy=True, order="C")
    # Advanced column indexing is site-major. Gather in sample order once for the background kernel and
    # cohort_law(copy=False) so the refit does not retain a second full cohort law.
    law = np.ascontiguousarray(cohort[:, task.columns], dtype=np.float64)
    _mix_refit_gl_in_place(gl, law, outlier_rate, allele_misread, reverse_alleles=bool(task.search_alleles_reversed))
    if task.search_alleles_reversed:
        # Private gather. Reverse the two homozygote shares with at most one sample's scratch.
        for row in law:
            row[:] = row[:, ::-1]
    seen = np.ascontiguousarray(observed[:, task.columns])
    with thread_team(default=threads):
        output = refit_component(
            task.h,
            gl,
            seen,
            task.starts,
            task.stops,
            task.intervals_morgans,
            task.rate,
            task.config,
            task.unknown_mass,
            census_key=None if task.census_key is None else f"{task.census_key}/c{task.index}",
            cohort=law,
            reverse=reverse,
            census_sink=census_sink,
            claim_threads=share_reader(SHARE_REREAD_SECONDS),  # re-read the share between kernels (refits start together, one per CPU)
            site_morgans=task.site_morgans,
            scratch=scratch_arrays(scratch),
        )
    finished = finish_component(task, output, seen)
    return _trim_refit_finished(finished) if trim else finished


def _refit_publish_entry(scope: SelectionRecords, result: RefitFinished) -> tuple[str, str, dict[str, Any]]:
    """Build one refit publication entry matching `SelectionRecords.save_refit` (trimmed of unread arrays, A13-S1)."""
    index, proposals, changes, fills, sites, founders, report = _trim_refit_finished(result)
    payload = dict(
        schema=SELECTION_SCHEMA,
        index=index,
        proposals=[to_payload(item) for item in proposals],
        counts=(changes, fills, sites, founders),
        report=report,
    )
    return scope.key("refit", index), scope.derivation("refit", index), payload


def _run_refits(
    tasks: tuple[ContextRefitTask, ...],
    likelihoods: np.ndarray | CodedLikelihoods,
    observed: np.ndarray,
    cohort: np.ndarray,
    *,
    outlier_rate: float,
    allele_misread: float = 0.0,
    reverse: bool,
    census_sink: CensusSink | None = None,
    threads: int = 1,
    scope: SelectionRecords | None = None,
    trim: bool = False,
    scratch: str | None = None,
) -> list[RefitFinished]:
    """Run a batch of small context-refit components and publish all computed results in one `publish_many`."""
    if scope is None or not isinstance(scope, SelectionRecords):
        return [
            _run_refit(
                task,
                likelihoods,
                observed,
                cohort,
                outlier_rate=outlier_rate,
                allele_misread=allele_misread,
                reverse=reverse,
                census_sink=census_sink,
                threads=threads,
                scope=scope,
                trim=trim,
                scratch=scratch,
            )
            for task in tasks
        ]
    results: list[RefitFinished] = []
    with ClaimedBatch(scope.file) as batch:
        with scope.file.batch(keys=tuple(scope.key("refit", t.index) for t in tasks)) as reader:
            for task in tasks:
                with batch.acquire(scope.key("refit", task.index), scope.derivation("refit", task.index)) as needed:
                    if needed is None:
                        continue
                    if not needed:
                        saved = scope.load_refit(task.index, reader=reader) or scope.load_refit(task.index)
                        assert saved is not None
                        results.append(_trim_refit_finished(saved) if trim else saved)
                        continue
                    res = _run_refit(
                        task, likelihoods, observed, cohort, outlier_rate=outlier_rate, allele_misread=allele_misread,
                        reverse=reverse, census_sink=census_sink, threads=threads, trim=trim, scratch=scratch,
                    )
                    batch.stage((_refit_publish_entry(scope, res),))
                    results.append(res)
    batch.raise_if_busy()
    return results


def _gather_context(
    panels: Sequence[LocalPanel],
    tasks: Sequence[ContextRefitTask],
    skipped: int,
    results: Sequence[RefitFinished | list[RefitFinished]],
    scope: SelectionRecords | None,
    *,
    trim_return: bool = False,
) -> tuple[tuple[ContextProposal, ...], RefitSummary]:
    proposals = [ContextProposal(block=panel.block, covered=False, calls=panel.calls) for panel in panels]
    names = (
        "cube_sites",
        "core_cube_sites",
        "core_ball_sites",
        "bp_nonconverged",
        "ascent_backstop_hits",
        "recentre_backstop_hits",
        "complement_mode_sites",
        "multimodal_abstained",
        "guard_withheld",
    )
    gap_names = (
        "gap_refit_unmasked_cells",
        "gap_refit_unmasked_blocks",
        "gap_refit_nondrop_passed_cells",
        "gap_refit_nondrop_passed_blocks",
        "gap_refit_recovered_cells",
        "gap_refit_recovered_blocks",
        "gap_refit_called_alleles",
    )
    totals = dict.fromkeys((*names, *gap_names), 0)
    changes = fills = sites = half = support = max_founders = 0
    specs = {task.index: task for task in tasks}
    flat_results: list[RefitFinished] = []
    for item in results:
        if isinstance(item, list):
            flat_results.extend(item)
        else:
            flat_results.append(item)
    for index, finished, changed, filled, length, founders, report in flat_results:
        changes += changed
        fills += filled
        sites += length
        half += cast(int, report["half_band_sites"])
        support += cast(int, report["support_band_sites"])
        max_founders = max(max_founders, founders)
        for key in names:
            totals[key] += int(cast(int, report[key]))
        for key in gap_names:
            if key in report:
                totals[key] += int(cast(int, report[key]))
        for member, proposal in zip(specs[index].members, finished, strict=True):
            proposals[member] = proposal
    ties = {
        "ls.refit.half.band": dict(decisions=sites, inside_tie=half, wide=0, boundary=0),
        "ls.refit.support.band": dict(decisions=sites, inside_tie=support, wide=0, boundary=0),
    }
    summary = RefitSummary(
        len(tasks),
        skipped,
        changes,
        fills,
        tuple(totals.items()),
        max_founders,
        TieCounts(tuple(TieCount(kind, **value) for kind, value in sorted(ties.items()))),
    )
    if scope is not None:
        scope.save_proposals(proposals, summary)
    if trim_return:
        # Report-only arrays are already persisted in proposals; downstream round_tasks reads only
        # covered, calls, multiplicity and witnessed.
        return (
            tuple(replace(p, posterior_alt=None, support=None, unknown_slots=None) for p in proposals),
            summary,
        )
    return tuple(proposals), summary


def context_expansion(
    panels: Sequence[LocalPanel],
    components: Sequence[ComponentPanel],
    evidence: FounderEvidence,
    genetic_map: ChromosomeGeneticMap,
    parameters: SelectionParameters,
    *,
    unknown_mass: float,
    outlier_rate: float,
    allele_misread: float = 0.0,
    scope: SelectionRecords | None = None,
    contig: str = "fixture",
    round_name: str = "l1",
    reverse: bool = False,
    census_sink: CensusSink | None = None,
    max_threads: int = 1,
    trim_return: bool = False,
    scratch: str | None = None,
) -> Expansion:
    """Declare independent refit components after making the kept-site mask once.

    Inputs are already materialised assembly ComponentPanels. The observed mask is a
    private copy; every member panel's kept mask is applied.
    Partial component coverage is counted by pure refit_tasks, never completed here.
    When many small components exist (typical in l1), small components are grouped into
    batched refit tasks publishing via one ``publish_many`` to avoid publish lock storms.
    """
    masked_panels = [panel for panel in panels if not bool(np.all(panel.kept))]
    if isinstance(evidence.observed, np.ndarray):
        # Reuse an immutable ndarray directly when every panel keeps all sites (refit_tasks/_run_refit never mutate it).
        observed = (
            evidence.observed
            if (not masked_panels and not evidence.observed.flags.writeable)
            else np.array(evidence.observed, copy=True)
        )
    else:
        observed = dense_observed(evidence.observed)
    for panel in masked_panels:
        observed[:, panel.site_start : panel.site_start + panel.sites] &= panel.kept
    specs, skipped = refit_tasks(
        panels,
        components,
        observed,
        evidence.positions,
        genetic_map,
        parameters,
        unknown_mass=unknown_mass,
        census_key=f"{contig}/{round_name}/refit",
        search_alleles_reversed=getattr(evidence, "search_alleles_reversed", False),
    )
    lane_cores = min(max(1, int(max_threads)), CONTIG_LANE_CORES)
    # Compute the sub-bin geometry once for both group weights and memory admission.
    layouts = {spec.index: spec.cavity_layout() for spec in specs}
    groups: list[list[ContextRefitTask]]
    if len(specs) <= 2 * lane_cores:
        groups = [[spec] for spec in specs]
    else:
        def refit_cost(spec: ContextRefitTask) -> int:
            s = len(spec.h) + 1
            return (len(spec.columns) + layouts[spec.index][0]) * s * s

        ordered_specs = _heaviest_first(specs, [refit_cost(spec) for spec in specs])
        spec_costs = [refit_cost(spec) for spec in ordered_specs]
        target_groups = max(1, 2 * lane_cores)
        avg_cost = sum(spec_costs) / target_groups
        groups = []
        group_weights: list[float] = []
        for spec, weight in zip(ordered_specs, spec_costs, strict=True):
            if (
                groups
                and len(groups[-1]) < REFIT_BATCH_MAX
                and group_weights[-1] + weight <= avg_cost
            ):
                groups[-1].append(spec)
                group_weights[-1] += weight
            else:
                groups.append([spec])
                group_weights.append(weight)
    shared_kwargs = dict(
        outlier_rate=outlier_rate, allele_misread=allele_misread, reverse=reverse,
        census_sink=census_sink, scope=scope, trim=trim_return, scratch=scratch,
    )
    task_list: list[Task] = []
    for group in groups:
        single = len(group) == 1
        batch_specs = tuple(group)
        fn = _run_refit if single else _run_refits
        first_arg: Any = batch_specs[0] if single else batch_specs
        outputs = () if scope is None else record_keys(contig, [scope.key("refit", spec.index) for spec in batch_specs])
        working = max(
            max(
                _refit_input_bytes(observed.shape[0], len(spec.columns)),
                refit_task_bytes(
                    observed.shape[0], len(spec.columns), layouts[spec.index][0], len(spec.h), max_threads,
                    zero_distances=layouts[spec.index][1],
                ),
            )
            for spec in batch_specs
        )
        task_list.append(
            Task(
                TaskKey("selection", f"refit:{batch_specs[0].index:06d}", contig, round_name),
                fn, args=(first_arg, evidence.likelihoods, observed, evidence.loo_frequencies),
                kwargs=shared_kwargs, outputs=outputs,
                resources=ResourceRequest(1, max_threads, working), thread_argument="threads",
            )
        )
    return gather_expansion(
        task_list,
        TaskKey("selection", "proposals", contig, round_name),
        _gather_context,
        args=(panels, specs, skipped, tuple(ResultRef(task.key) for task in task_list), scope),
        kwargs=dict(trim_return=trim_return),
        affinity=contig,
        outputs=() if scope is None else (RecordKey(contig, scope.key("proposals")),),
    )


@dataclass(frozen=True)
class SelectionSession:
    """An explicit contig capability; inputs load lazily after checking all three rounds."""

    store: CheckpointStore
    contig: str
    parameters: SelectionParameters
    discovery_parameters: DiscoveryParameters
    genetic_map: ChromosomeGeneticMap
    upstream: dict[str, str]
    load_inputs: Callable[
        [], tuple[Sequence[DiscoveredBlock | None], FounderEvidence]
    ]
    manifest: dict
    outlier_rate: float
    allele_misread: float
    reverse: bool = False
    max_threads: int = 1
    census_sink: CensusSink | None = None
    scratch: str | None = None  # the run's scratch base for oversized arrays


@dataclass(frozen=True)
class RoundState:
    """Inputs shared by the round continuations; no order depends on task completion."""

    session: SelectionSession
    scopes: tuple[SelectionRecords, ...]
    initial: tuple[BlockTask, ...]
    evidence: FounderEvidence
    index: int
    previous: tuple[BlockSelection, ...] | None
    selected_calls: tuple[tuple[np.ndarray, ...], ...]
    unknown_mass: float  # the contig's estimate of the unexplained copy's mass (UnexplainedCopyEstimate.of(discovered))
    return_panels: bool = True


def _scopes(session: SelectionSession) -> tuple[SelectionRecords, ...]:
    from .records import expected

    return expected(session.store, session.manifest, product="selected", contig=session.contig,
                    upstream=session.upstream).scopes


def _selected_calls(
    earlier: Sequence[SelectionRecords], previous: tuple[BlockSelection, ...] | None
) -> tuple[tuple[np.ndarray, ...], ...]:
    """Each earlier round's selected calls in round order. The last earlier round's panels are those of its loaded
    selections (``previous``, the same stored panels), so they are not read a second time."""
    calls = [tuple(panel.calls for panel in scope.load_panels()) for scope in earlier[:-1]]
    if earlier:
        assert previous is not None
        calls.append(tuple(item.panel.calls for item in previous))
    return tuple(calls)


def _chain_expansion(
    expansion: Expansion, unit: str, contig: str, round_name: str, fn: Callable[..., Any], leading: Any
) -> Expansion:
    gather = Task(
        TaskKey("selection", unit, contig, round_name),
        fn, args=(leading, ResultRef(expansion.gather.key)), depends_on=(expansion.gather.key,), affinity=contig,
    )
    return Expansion((*expansion.subtasks, expansion.gather), gather)


def _expand_refit(state: RoundState, assembled: AssemblyResult | AssemblyProduct) -> Expansion:
    session, scope = state.session, state.scopes[state.index]
    assert state.previous is not None
    panels = tuple(item.panel for item in state.previous)
    expansion = context_expansion(
        panels,
        # the context refit reads the assembled founders' released calls, as local selection released them
        materialise_released(assembled.components, assembled.prepared),
        state.evidence,
        session.genetic_map,
        session.parameters,
        unknown_mass=state.unknown_mass,
        outlier_rate=session.outlier_rate, allele_misread=session.allele_misread,
        scope=scope,
        contig=session.contig,
        round_name=scope.round_name,
        reverse=session.reverse,
        census_sink=session.census_sink,
        max_threads=session.max_threads,
        scratch=session.scratch,
        trim_return=True,
    )
    return _chain_expansion(expansion, "context_ready", session.contig, scope.round_name, _after_refit, state)


def _after_refit(state: RoundState, result: tuple[tuple[ContextProposal, ...], RefitSummary]) -> Expansion:
    return _expand_blocks(state, result[0])


def _expand_blocks(state: RoundState, proposals: Sequence[ContextProposal] | None) -> Expansion:
    session, scope = state.session, state.scopes[state.index]
    blocks = round_tasks(
        state.initial,
        state.index,
        state.previous,
        state.selected_calls,
        proposals,
        label=session.contig,
        context_levels=session.parameters.context_levels,
    )
    settings = (
        session.parameters, session.discovery_parameters, session.parameters.model.redraw_rate_per_morgan,
        state.unknown_mass,
    )
    expansion = round_expansion(
        blocks,
        settings,
        state.evidence,
        outlier_rate=session.outlier_rate, allele_misread=session.allele_misread,
        scope=scope,
        contig=session.contig,
        round_name=scope.round_name,
        reverse=session.reverse,
        census_sink=session.census_sink,
        max_threads=session.max_threads,
        memo_scope=None if state.index == 0 else state.scopes[state.index - 1],
        retain_memos=False,
        return_mode="indices" if state.return_panels else "none",
    )
    if not state.return_panels:
        return expansion
    return _chain_expansion(expansion, "round_ready", session.contig, scope.round_name, _after_round, scope)


def _after_round(scope: SelectionRecords, _indices: tuple[int, ...]) -> tuple[LocalPanel, ...]:
    return scope.load_panels()


def _enter_round(
    session: SelectionSession,
    round_name: str,
    load_context: Callable[[], AssemblyResult | AssemblyProduct] | None,
    *,
    return_panels: bool = True,
) -> tuple[LocalPanel, ...] | Expansion:
    scopes = _scopes(session)
    rounds = round_names(session.parameters.context_levels)
    index = rounds.index(round_name)
    scope = scopes[index]
    if scope.selected() is not None:
        return scope.load_panels() if return_panels else ()
    # Each earlier round's completion is verified here, once; the loads below then check only the records they read.
    if any(earlier.selected() is None for earlier in scopes[:index]):
        raise InvariantError(f"selection {round_name} requires all preceding selected rounds")
    proposals = None if index == 0 else scope.load_proposals()
    discovered, evidence = session.load_inputs()
    previous = None if index == 0 else scopes[index - 1].load_selections(memos=False)
    state = RoundState(
        session,
        scopes,
        initial_tasks(discovered, session.genetic_map, label=session.contig),
        evidence,
        index,
        previous,
        _selected_calls(scopes[:index], previous),
        # The unexplained copy's mass every round reads: the contig's estimate from its discovered blocks.
        UnexplainedCopyEstimate.of(discovered).mass,
        return_panels=return_panels,
    )
    if index == 0:
        return _expand_blocks(state, None)
    if proposals is not None:
        return _expand_blocks(state, proposals)
    if load_context is None:
        raise InvariantError(f"selection {round_name} requires its published context assembly")
    return _expand_refit(state, load_context())


def selection_round_task(
    session: SelectionSession,
    round_name: str,
    *,
    load_context: Callable[[], AssemblyResult | AssemblyProduct] | None = None,
    key: TaskKey | None = None,
    depends_on: Sequence[TaskKey] = (),
    return_panels: bool = True,
) -> Task:
    """graph/workflow action for exactly one of initial, l1 and l2.

    The caller's context.l1/context.l2 assembly node publishes the matching assembly
    product first. Its importable, picklable load_context callable verifies that
    product's independently derived identity and returns AssemblyProduct (or the
    equivalent AssemblyResult from an executed assembly task). This
    action refits that context and selects only the named round; it never starts
    another assembly or selection round. Complete rounds read panels lazily.
    """
    rounds = round_names(session.parameters.context_levels)
    if round_name not in rounds:
        raise InvariantError(f"unsupported selection round {round_name!r}")
    return Task(
        key or TaskKey("selection", "round", session.contig, round_name),
        _enter_round,
        args=(session, round_name, load_context),
        kwargs=dict(return_panels=return_panels),
        depends_on=tuple(depends_on),
        affinity=session.contig,
        resources=ResourceRequest(1, 1),
    )


@dataclass(frozen=True)
class SelectionInputs:
    """Picklable capability loading checked discovery and evidence only when a round needs them."""

    root: str
    contig: str

    def __call__(self) -> Any:
        from ..discovery import records as discovery_records

        reader, store = task_inputs(self.root)
        request = discovery_records.result_reader(
            store, reader.manifest, product="discovery", contig=self.contig
        )
        if request is None:
            raise SettingsError(f"{self.contig}: required discovery publication is missing")
        discovered = _chain_input(f"discovery/{request.identity}", lambda: reader.require(request, self.contig))
        _, _, founder, _view = _chain_evidence(reader, store, self.contig, include_source=False)
        return discovered, founder


@dataclass(frozen=True)
class SelectionContext:
    """Read the already published context assembly without creating a second assembly task."""

    root: str
    contig: str
    round_name: str

    def __call__(self) -> Any:
        from ..assembly import records

        reader, store = task_inputs(self.root)
        request = records.result_reader(
            store,
            reader.manifest,
            product="assembly",
            contig=self.contig,
            round_name=self.round_name,
        )
        context = None if request is None else reader.read(request, self.contig)
        if context is None:
            raise SettingsError(f"{self.contig}: selection needs published context {self.round_name}")
        return context


def _selected_result(root, contig, round_name):
    """Return the checked selected publication after its round expansion."""
    from . import records

    reader, _store = task_inputs(root)
    request = reader.request(records, "selected", contig, stage="local_selection_" + round_name)
    return require_receipt(reader, request, contig)


def run(
    root: str,
    contig: str,
    round_name: str,
    resolved: ResolvedConfiguration,
    maps: GeneticMapSet,
    ties: TieSettings,
    *,
    cores: int = 1,
    scratch: str | None = None,
) -> Expansion | dict[RecordKey, str]:
    """Expand precisely one selection round, consuming the preceding context assembly."""
    from ..discovery import records as discovery_records
    from ..evidence import records as evidence_records
    from ..observation import records as observation_records
    from ..relatedness.working_map import working_maps
    from . import records as selection_records

    reader, store = task_inputs(root)
    # A round whose completion is published under the identities this run derives (each promised block,
    # memo and proposal record checked against its identity) is not expanded: its selected-record receipt is the
    # gather's. Expanding would decode every panel before the gather checks that same record.
    done = selection_records.result_reader(
        store, reader.manifest, product="selected", contig=contig, stage="local_selection_" + round_name
    )
    if done is not None and done.scopes[done.round_index].selected(verify=True) is not None:
        receipt = receipt_if_present(reader, done, contig)
        if receipt is not None:
            return receipt
    upstream = {}
    for name, adapter in (("evidence", evidence_records), ("discovery", discovery_records)):
        request = reader.request(adapter, name, contig)
        reader.require_receipt(request, contig)
        upstream[name] = request.identity
    session = SelectionSession(
        store,
        contig,
        resolved.parameters.local_selection,
        resolved.parameters.discovery,
        working_maps(store, reader.manifest, maps).for_contig(contig),
        upstream,
        SelectionInputs(root, contig),
        reverse=ties.reverse,
        census_sink=ties.census,
        max_threads=cores,
        manifest=reader.manifest,
        outlier_rate=observation_records.outlier_rate_blocks(reader, store),
        allele_misread=observation_records.allele_misread(),
        scratch=scratch,
    )
    child = selection_round_task(
        session,
        round_name,
        load_context=None if round_name == "initial" else SelectionContext(root, contig, round_name),
        key=TaskKey("selection", "select", contig, round_name),
        return_panels=False,
    )
    return gather_expansion(
        (child,), TaskKey("selection", "published", contig, round_name), _selected_result,
        (root, contig, round_name), affinity=contig,
    )


def task(key, context: StageRun) -> Task:
    """Declare exactly one production selection round."""
    return Task(
        key, run,
        (context.root, key.scope, key.round, context.resolved, context.maps, context.ties),
        kwargs={"cores": context.cores, "scratch": context.scratch}, resources=ResourceRequest(1, context.cores),
    )
