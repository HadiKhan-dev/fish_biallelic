"""The linker: dense haploid founder transitions between the input components of one joined batch.

For every gap g = 1 .. G (G = n - 1, or the beam's maximum gap), the batch's blocks split into g independent
residue-class chains (blocks i, i + g, i + 2g, ...). Each chain is a hidden Markov model of a sample's ordered
founder pair: within a block the normal/error-tract scan (``linker.scan``), between consecutive blocks of the
chain both homologues move independently through one haploid transition matrix T_i (K_i x K_{i+g}). EM fits
every T_i of the gap from the posterior homologue edge counts (``linker.kernels``) with pseudocounts, a log
floor and a robust uniform mixture. The default takes full M-steps; configured damping uses a decaying rate.
Each gap is its own EM; all gaps of a batch share the blocks' emissions and cached zero-prior scans.

Inputs are the batch's input components (their linking proxies: at most ``LinkerParameters.max_sites`` sites per
component) and the informative samples' neutral float32 genotype likelihoods. A block's emission sites are its
proxy sites that are kept and called by at least one founder in the pre-fill calls; unknown alleles are
integrated predictively (``linker.emissions``).


Owns the linker em boundary (AJ07). Must not read files, clocks or
environment, allocate execution resources or publish diagnostics.
Method: docs/methods/assembly.md#linker.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Protocol, TypeVar

import numpy as np

from haplotype_reconstruction.contracts.assembly import JoinInputs
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.roles import record_field
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.science.shared.emissions import GENOTYPE_CODES, PREDICTIVE_CODES
from ..prepared import ASSEMBLY_CODES, scoring_alleles

if TYPE_CHECKING:
    from ..parameters import LinkerParameters
from .emissions import log_emissions, pair_codes
from .kernels import edge_log_counts, entrywise_log, propagate_pair_priors, regularised_symmetric
from .proxies import proxy_indices
from .scan import BlockScans

T = TypeVar("T")


class OrderedMap(Protocol):
    """Caller-owned ordered map; task inputs and results remain in fixed index order."""

    def __call__(self, function: Callable[[T], object], items: Sequence[T]) -> Sequence: ...


class RunTasks(Protocol):
    """Caller executes tasks on child thread teams and returns submission-order results."""

    def __call__(self, tasks: Sequence[Callable[[LinkerWorkspace], T]], workspace: LinkerWorkspace) -> Sequence[T]: ...


@dataclass(frozen=True)
class LinkerWorkspace:
    """Explicit execution hooks and diagnostic sink; default tasks run sequentially.

    A stage may supply an ordered map for block emissions and a task runner that
    enters each child thread team. lane_threads only returns the current team's
    lane-round width. Science never sets a Numba team or reserves resources.
    """

    map_tasks: OrderedMap | None = None
    run_tasks: RunTasks | None = None
    lane_threads: Callable[[], int] | None = None
    census: Callable[[ties.TieCensus], None] | None = None


def _run_tasks(tasks, workspace):
    return (
        tuple(task(workspace) for task in tasks)
        if workspace.run_tasks is None
        else workspace.run_tasks(tasks, workspace)
    )


@dataclass(frozen=True)
class LinkerConvergence:
    """Undamped residual at the final tested T. Convergence returns M(T), a failed cap returns T."""

    gap: int = record_field("state", dtype="int64")
    iterations: int = record_field("state", dtype="int64")
    max_iterations: int = record_field("state", dtype="int64")
    iteration_cap_reached: bool = record_field("state", dtype="bool")
    cap_hit: bool = record_field("state", dtype="bool")
    converged: bool = record_field("state", dtype="bool")
    stop_rule: str = record_field("state", dtype="str")
    tolerance: float = record_field("state", dtype="float64")
    last_damped_change: float | None = record_field("state", dtype="float64 | None")
    undamped_residual: float = record_field("state", dtype="float64")
    edge_residuals: tuple[float, ...] = record_field("state", dtype="tuple[float64,...]")
    residual_evaluations: int = record_field("state", dtype="int64")


@dataclass(frozen=True)
class Transitions:
    """The fitted forward transitions of one batch: what the endpoint beam reads.

    founders: int64[n] K_j, the founders of each of the batch's n input blocks.
    log_forward: for each fitted gap g = 1 .. G (index g - 1), for each block i = 0 .. n - 1 - g, the float64
        matrix [K_i, K_{i+g}] of log S(u, v), where S(u, v) = sqrt(P_fwd(v | u) * P_bwd(u | v)) is the
        orientation-symmetric transition weight in (0, 1] (regularised_symmetric: reversing the chromosome
        transposes each matrix; rows need not sum to 1). Every entry is finite because the uniform mixture
        keeps weights strictly positive. Keep float64 precision through the endpoint beam's score accumulation.
    diagnostics: one plain convergence record per fitted gap, in gap order. The hierarchy persists these as
        linker_em search events; old records without the events have unmeasured convergence, not zero residual.
    """

    founders: np.ndarray = record_field("state", axes=("n",), dtype="int64")
    log_forward: tuple[tuple[np.ndarray, ...], ...] = record_field(
        "state", units="nats", dtype="tuple[tuple[float64[K_i,K_j],...],...]"
    )
    diagnostics: tuple[LinkerConvergence, ...] = record_field("state", dtype="tuple[LinkerConvergence,...]", default=())

    @property
    def blocks(self) -> int:
        """n, the batch's input blocks."""
        return int(len(self.founders))

    @property
    def gaps(self) -> int:
        """G, the largest fitted gap."""
        return len(self.log_forward)

    def matrix(self, past: int, current: int) -> np.ndarray | None:
        """The log transition matrix from block ``past`` to block ``current`` > past, or None when their gap was
        not fitted."""
        gap = current - past
        if 1 <= gap <= len(self.log_forward):
            return self.log_forward[gap - 1][past]
        return None


@dataclass(frozen=True)
class _BlockData:
    """One block's linker inputs: log emissions float32[S, E, 3|7|52] at its E emission sites, pair codes
    uint8[E, K * K], the sites' positions int64[E], founders K."""

    log_emissions: np.ndarray
    codes: np.ndarray
    positions: np.ndarray
    founders: int


def _block_data(
    inputs: JoinInputs,
    genetic_map: ChromosomeGeneticMap | None,
    config: LinkerParameters,
    index: int,
) -> _BlockData:
    """Emission data of block ``index``: proxy sites kept and called by some founder (pre-fill calls)."""
    block = inputs.blocks[index]
    graded = scoring_alleles(block)
    proxy = proxy_indices(
        np.where(graded > 1, graded >= 5, graded).astype(np.int8),
        block.kept,
        config.max_sites,
        positions=block.positions,
        genetic_map=genetic_map,
        endpoint_anchors=config.endpoint_anchors,
        coldspot_cap=config.coldspot_cap,
    )
    called = graded[:, proxy] >= 0
    sites = proxy[block.kept[proxy] & np.any(called, axis=0)]
    alleles = np.ascontiguousarray(graded[:, sites])
    # The prepared-panel row each founder copies at each emission site (copies of one row share an allele).
    spans = np.searchsorted(block.atomic_offsets, sites, side="right") - 1
    source_rows = np.ascontiguousarray(block.rows[:, spans])
    codes = pair_codes(alleles, source_rows)
    classes = GENOTYPE_CODES if np.all(alleles >= 0) else PREDICTIVE_CODES
    if np.any(alleles > 1):
        classes = ASSEMBLY_CODES
    # the centred view without the read-sharing correction (the linker's model was not tested on the corrected view)
    likelihoods = inputs.linker_gl(index, sites)
    return _BlockData(
        log_emissions(likelihoods, classes),
        codes,
        np.ascontiguousarray(block.positions[sites], dtype=np.int64),
        int(block.founders),
    )


def _block_scans(
    data: _BlockData, genetic_map: ChromosomeGeneticMap, config: LinkerParameters, workspace: LinkerWorkspace
) -> BlockScans:
    morgans = np.ascontiguousarray(
        genetic_map.interval_morgans(data.positions[:-1], data.positions[1:]), dtype=np.float64
    )
    return BlockScans(
        data.log_emissions,
        data.codes,
        data.positions,
        data.founders,
        genetic_map.fallback_rate_per_bp,
        morgans,
        config.error_fraction,
        config.error_tract_bp,
    )


def _messages(scans, founders, log_forward, gap, workspace: LinkerWorkspace, active_chains: Sequence[int] | None = None):
    """Forward scores S[i] (i < n - gap) and backward scores R[i] (i >= gap) of the gap's chains under the
    current log transitions; terminal messages the M-step does not read are not computed. Every residue-class
    chain (min(gap, n - gap) forward and backward chains) reads only the fixed transitions and runs concurrently
    on shares of the budget (one thread runs them in order); concurrent scans re-read their share between blocks
    and rounds of lane blocks, so chains still running take up the threads of those that finished."""
    n = len(scans)
    chains = min(gap, n - gap)
    residues = tuple(range(chains)) if active_chains is None else tuple(active_chains)
    n_act = len(residues)
    if n_act == 0:
        return [None] * n, [None] * n

    def forward_chain(residue: int, child: LinkerWorkspace):
        out = []
        prev = None
        for i in range(residue, n - gap, gap):
            priors = None
            if prev is not None:
                if child.lane_threads is not None:
                    child.lane_threads()
                priors = propagate_pair_priors(prev, np.ascontiguousarray(log_forward[i - gap]))
            prev = scans[i].scan(priors, threads=child.lane_threads)
            out.append((i, prev))
        return out

    def backward_chain(offset: int, child: LinkerWorkspace):
        out = []
        prev = None
        for i in range(n - 1 - offset, gap - 1, -gap):
            priors = None
            if prev is not None:
                if child.lane_threads is not None:
                    child.lane_threads()
                # The transpose for the contraction, NOT a reverse conditional.
                priors = propagate_pair_priors(prev, np.ascontiguousarray(log_forward[i].T))
            prev = scans[i].scan(priors, backward=True, threads=child.lane_threads)
            out.append((i, prev))
        return out

    offsets = tuple((n - 1) - (r + ((n - 1 - r) // gap) * gap) for r in residues)
    tasks = (
        *(partial(forward_chain, r) for r in residues),
        *(partial(backward_chain, off) for off in offsets),
    )
    results = _run_tasks(tasks, workspace)
    forward_scores = [None] * n
    backward_scores = [None] * n
    for chain_out in results[:n_act]:
        for i, score in chain_out:
            forward_scores[i] = score
    for chain_out in results[n_act:]:
        for i, score in chain_out:
            backward_scores[i] = score
    return forward_scores, backward_scores


def _m_step(
    forward_scores,
    backward_scores,
    log_forward,
    gap,
    config,
    workspace: LinkerWorkspace | None = None,
    active_edges: Sequence[int] | None = None,
):
    """Undamped regularised forward transitions from posterior homologue edge counts.

    This is the fixed-point map M(T). Damping belongs to the iteration, not its convergence residual.
    Edges are independent and run concurrently through ``workspace.run_tasks`` when available, preserving
    exact edge order ``0 .. n - 1 - gap``.
    """
    log_pseudo = math.log(config.pseudo_count) if config.pseudo_count > 0.0 else -math.inf
    ws = LinkerWorkspace() if workspace is None else workspace
    edge_indices = tuple(range(len(log_forward))) if active_edges is None else tuple(active_edges)

    def edge_target(index: int, child: LinkerWorkspace) -> np.ndarray:
        if child.lane_threads is not None:
            child.lane_threads()
        log_counts = edge_log_counts(
            np.ascontiguousarray(forward_scores[index]),
            np.ascontiguousarray(backward_scores[index + gap]),
            np.ascontiguousarray(log_forward[index]),
        )
        return regularised_symmetric(log_counts, log_pseudo, config.min_log_probability, config.uniform_mix)

    if len(edge_indices) <= 1 or ws.run_tasks is None:
        return [edge_target(i, ws) for i in edge_indices]
    return list(_run_tasks(tuple(partial(edge_target, i) for i in edge_indices), ws))


def _largest_change(old, new):
    """Largest absolute change over the entries of corresponding tables (all finite: order-free)."""
    change = 0.0
    for before, after in zip(old, new, strict=False):
        if after.size:
            value = float(np.max(np.abs(after - before)))
            if value > change:
                change = value
    return change


# Tight convergence tolerance ceiling (D05-19): prevents a >= 0.001 finite jump when the
# undamped EM residual crosses LinkerParameters.min_change, while returning target = M(T) on convergence.
_SMOOTH_RESIDUAL_TOL = 1e-6


def _fit_gap_with_history(scans, founders, gap, config: LinkerParameters, workspace: LinkerWorkspace):
    """Fit one gap and return ``(forward, diagnostic, residual_tail)`` without touching external census sinks.

    When ``learning_rate_decay == 1.0`` and ``eff_tol > 0``, each decoupled residue-class chain follows its exact
    undamped EM trajectory independently and stops updating once its own chain residual drops to ``<= eff_tol``.
    Single-edge chains (``len(chain_edges[r]) == 1``, e.g. all ``gap >= ceil(n / 2)``) cache their constant
    zero-prior boundary messages once so EM iterations skip redundant ``_messages`` calls.
    """
    n = len(scans)
    n_edges = n - gap
    forward = [
        np.full((founders[i], founders[i + gap]), 1.0 / math.sqrt(founders[i] * founders[i + gap]))
        for i in range(n_edges)
    ]
    eff_tol = min(float(config.min_change), _SMOOTH_RESIDUAL_TOL) if config.min_change > 0.0 else 0.0
    decoupled = eff_tol > 0.0 and float(config.learning_rate_decay) == 1.0
    chains = min(gap, n_edges)
    chain_edges = tuple(tuple(range(r, n_edges, gap)) for r in range(chains))
    chain_done = [False] * chains
    const_fwd: dict[int, np.ndarray] = {}
    const_bwd: dict[int, np.ndarray] = {}

    residuals = [0.0] * n_edges
    residual_history = []
    last_change = None
    converged = n_edges == 0
    residual = 0.0
    updates = 0
    for updates in range(config.max_iterations + 1):
        active_chains = [r for r in range(chains) if not chain_done[r]] if decoupled else list(range(chains))
        if not active_chains:
            converged = True
            break
        active_edges = [e for r in active_chains for e in chain_edges[r]]
        log_forward: list[np.ndarray | None] = [None] * n_edges
        for e in active_edges:
            log_forward[e] = entrywise_log(forward[e])
        msg_chains = [r for r in active_chains if len(chain_edges[r]) >= 2 or chain_edges[r][0] not in const_fwd]
        if msg_chains:
            forward_scores, backward_scores = _messages(
                scans, founders, log_forward, gap, workspace, active_chains=msg_chains
            )
            for r in msg_chains:
                if len(chain_edges[r]) == 1:
                    e = chain_edges[r][0]
                    const_fwd[e] = forward_scores[e]
                    const_bwd[e] = backward_scores[e + gap]
        else:
            forward_scores = [None] * n
            backward_scores = [None] * n
        for r in active_chains:
            if len(chain_edges[r]) == 1:
                e = chain_edges[r][0]
                forward_scores[e] = const_fwd[e]
                backward_scores[e + gap] = const_bwd[e]
        active_targets = _m_step(
            forward_scores, backward_scores, log_forward, gap, config, workspace, active_edges=active_edges
        )
        target_by_edge = dict(zip(active_edges, active_targets, strict=True))
        for r in active_chains:
            c_res = 0.0
            for e in chain_edges[r]:
                er = _largest_change((forward[e],), (target_by_edge[e],))
                residuals[e] = er
                if er > c_res:
                    c_res = er
            if decoupled and c_res <= eff_tol:
                chain_done[r] = True
                for e in chain_edges[r]:
                    forward[e] = target_by_edge[e]
        residual = max(residuals, default=0.0)
        residual_history.append(residual)
        converged = residual <= eff_tol
        if converged:
            if not decoupled:
                # Return target = M(T) on convergence so crossing eff_tol never jumps backwards to T (D05-19).
                forward = [target_by_edge[e] for e in range(n_edges)]
            break
        if updates == config.max_iterations:
            break
        if decoupled:
            step_change = 0.0
            for r in active_chains:
                if chain_done[r]:
                    continue
                for e in chain_edges[r]:
                    nxt = target_by_edge[e]
                    ch = _largest_change((forward[e],), (nxt,))
                    if ch > step_change:
                        step_change = ch
                    forward[e] = nxt
            last_change = step_change
        else:
            learning_rate = max(config.learning_rate_decay**updates, config.minimum_learning_rate)
            new_forward = [
                (1.0 - learning_rate) * forward[e] + learning_rate * target_by_edge[e] for e in range(n_edges)
            ]
            last_change = _largest_change(forward, new_forward)
            forward = new_forward
    diagnostic = LinkerConvergence(
        gap=int(gap),
        iterations=updates,
        max_iterations=int(config.max_iterations),
        iteration_cap_reached=updates == config.max_iterations,
        cap_hit=not converged,
        converged=converged,
        stop_rule="undamped_forward_residual",
        tolerance=float(eff_tol),
        last_damped_change=last_change,
        undamped_residual=residual,
        edge_residuals=tuple(residuals),
        residual_evaluations=len(residual_history),
    )
    return forward, diagnostic, tuple(residual_history[-2:])


def fit_transitions(
    inputs: JoinInputs,
    genetic_map: ChromosomeGeneticMap,
    *,
    max_gap: int | None,
    config: LinkerParameters,
    workspace: LinkerWorkspace | None = None,
    label: str | None = None,
    block_cache: dict[tuple[int, str], tuple[_BlockData, BlockScans]] | None = None,
    block_keys: Sequence[str] | None = None,
) -> Transitions:
    """Fit all requested forward transitions from immutable float32 batch evidence.

    max_gap=None fits every gap; otherwise fit through min(n-1,max_gap). Blocks
    must have at least one usable emission site. Returned log matrices are float64
    and diagnostics describe the last tested T, before any final M(T) step. The stage
    supplies optional task hooks; their results must retain submission order.
    """
    workspace = LinkerWorkspace() if workspace is None else workspace
    n = len(inputs.blocks)
    last_gap = n - 1 if max_gap is None else min(n - 1, int(max_gap))
    founders = [int(block.founders) for block in inputs.blocks]
    if block_cache is not None and block_keys is not None:
        cached_scans: list[BlockScans | None] = [None] * n
        missing: list[int] = []
        for idx in range(n):
            hit = block_cache.get((idx, block_keys[idx]))
            if hit is not None:
                cached_scans[idx] = hit[1]
            else:
                missing.append(idx)
        if missing:
            operation = partial(_block_data, inputs, genetic_map, config)
            miss_blocks = tuple(
                map(operation, missing) if workspace.map_tasks is None else workspace.map_tasks(operation, tuple(missing))
            )
            miss_scans = tuple(
                _run_tasks(tuple(partial(_block_scans, data, genetic_map, config) for data in miss_blocks), workspace)
            )
            for idx, data, sc in zip(missing, miss_blocks, miss_scans, strict=True):
                block_cache[(idx, block_keys[idx])] = (data, sc)
                cached_scans[idx] = sc
        scans = tuple(cached_scans)
    else:
        operation = partial(_block_data, inputs, genetic_map, config)
        blocks = tuple(
            map(operation, range(n)) if workspace.map_tasks is None else workspace.map_tasks(operation, tuple(range(n)))
        )
        scans = tuple(_run_tasks(tuple(partial(_block_scans, data, genetic_map, config) for data in blocks), workspace))
    fits = tuple(partial(_fit_gap_with_history, scans, founders, gap, config) for gap in range(1, last_gap + 1))
    fitted = _run_tasks(fits, workspace)
    # Emit gap census records deterministically in ascending gap order after concurrent fits complete.
    if label is not None and workspace.census is not None:
        for gap, (_, diagnostic, tail) in enumerate(fitted, start=1):
            ties.census(
                "assembly.linker_em_stop",
                f"{label}/g{gap}",
                [value - diagnostic.tolerance for value in tail],
                sink=workspace.census,
            )
    return Transitions(
        founders=np.asarray(founders, dtype=np.int64),
        log_forward=tuple(
            tuple(np.ascontiguousarray(entrywise_log(table), dtype=np.float64) for table in forward)
            for forward, diagnostic, _ in fitted
        ),
        diagnostics=tuple(diagnostic for forward, diagnostic, _ in fitted),
    )


__all__ = ["fit_transitions", "Transitions", "LinkerConvergence", "LinkerWorkspace"]
