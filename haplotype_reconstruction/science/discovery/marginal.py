"""The marginal likelihood of a fitted panel: the score that chooses a block's founder count.

Owns: the panel score (PanelScore, score_solutions) and its workspace.
Must not: select panels (search.py does), read storage, the environment or a clock, or log.
Method: docs/methods/discovery.md, unit di10.

The probability of the block's data under the panel, the copying model of the pipeline (science.shared.copying_model:
each homologue copies a founder row or the unexplained copy, redraws at the copying rate per Morgan of the working
map, emissions from the cells' genotype likelihoods, the unexplained copy's alleles from the cohort law), summed over
every copying path, times the prior of the panel:

    log_score = log p(G | H, f) + log P(K) - C(H)

* log p(G | H, f): the forward log likelihood of the samples with depth; f, the founders' copy frequencies, is the
  local selection's estimate (selection.fit: one extra count spread uniformly over the founders, the posterior mean
  under Dirichlet(1/K)) from the solution's (site-weighted RLE when switching) copy counts, (c_k + 1/K) / (C + 1);
* log P(K) = -log K - log(K + 1), a proper prior over K >= 1 (it telescopes to 1);
* C(H): the code of the rows as an unordered set drawn from the cohort law (science.shared.misfit.set_code: each
  allele -log f or -log(1 - f), minus log K!), f the block's cohort ALT frequencies over every sample row (the vector
  local selection's objective reads). An allele no assigned sample observes is priced at the cohort's more frequent
  allele: the MAP-allele convention of 4.30, the same in discovery, the bank and the path objective (the likelihood
  reads the fitted allele there).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from haplotype_reconstruction.contracts.roles import record_field
from haplotype_reconstruction.core import concurrency
from haplotype_reconstruction.core.concurrency import ThreadSource, thread_count
from haplotype_reconstruction.core.kernels import kernel

from ..shared.copying import typical_bin_gap
from ..shared.copying_model import PreparedBlock, log_likelihood
from ..shared.parameters import COPYING_RATE
from .fixed_k.assign import pair_indices
from .fixed_k.workspace import bin_layout
from .panel import BinAssignments, FixedKSolution, carrier_observation_weight, restricted, solution_tie_mask

__all__ = [
    "PanelScore",
    "ScoreWorkspace",
    "copy_frequencies",
    "score_solutions",
    "smooth_set_code",
    "uniform_intervals",
]


def smooth_set_code(
    rows: np.ndarray,
    frequency: np.ndarray,
    obs_weight: np.ndarray | None = None,
) -> float:
    """Continuous carrier-support-weighted set code length (nats) of binary rows under cohort ``frequency`` (D04-13).

    Interpolates each cell ``(f, l)`` smoothly via C^1 cubic smoothstep over ``obs_weight[f, l] in [0, 1]``
    from the cohort major-allele price ``-log max(f_l, 1 - f_l)`` (at ``w == 0``, matching ``undetermined=True``)
    to the fitted allele price (at ``w >= 1``, matching ``undetermined=False``), minus ``log(K!)``.
    Strictly 0/1 REF/ALT swap invariant, row-permutation invariant, and chromosome-mirror invariant.
    """
    arr = np.asarray(rows)
    k = int(arr.shape[0])
    if k == 0:
        return 0.0
    freq = np.asarray(frequency, dtype=np.float64)
    log_alt = np.log(freq)
    log_ref = np.log1p(-freq)
    c_fit = -np.where(arr == 1, log_alt[None, :], log_ref[None, :])
    c_maj = -np.maximum(log_alt, log_ref)[None, :]
    uncalled = arr < 0
    if obs_weight is None:
        cost = np.where(uncalled, c_maj, c_fit)
    else:
        u = np.clip(np.asarray(obs_weight, dtype=np.float64), 0.0, 1.0)
        alpha = u * u * (3.0 - 2.0 * u)
        cost = np.where(uncalled, c_maj, c_maj + alpha * (c_fit - c_maj))
    return float(math.fsum(cost.sum(axis=1).tolist()) - math.lgamma(k + 1))


def uniform_intervals(sites: int, bin_reset: float, snps_per_bin: int) -> np.ndarray:
    """float64[L - 1]: evenly spaced sites whose bin gap gives ``bin_reset`` (a block without map coordinates)."""
    sites = int(sites)
    if sites < 2:
        return np.zeros(0, dtype=np.float64)
    width, _ = bin_layout(sites, int(snps_per_bin))
    gap = typical_bin_gap([np.arange(sites, dtype=np.float64)], width)
    distance = -math.log1p(-min(float(bin_reset), 1.0 - 1e-15)) / (COPYING_RATE * gap)
    return np.full(sites - 1, distance, dtype=np.float64)


class ScoreWorkspace:
    """The block's copying model over the samples with depth."""

    def __init__(
        self,
        likelihood: np.ndarray,
        observed: np.ndarray,
        intervals: np.ndarray,
        unknown_mass: float,
        *,
        cohort: np.ndarray | None = None,
        site_frequency: np.ndarray | None = None,
        threads: ThreadSource = 1,
        map_work=map,
    ) -> None:
        self.threads = threads
        self.map_work = map_work
        self.observed = np.ascontiguousarray(observed, dtype=np.bool_)
        self.prepared = PreparedBlock(
            np.ascontiguousarray(likelihood, dtype=np.float64),
            self.observed,
            np.ascontiguousarray(intervals, dtype=np.float64),
            COPYING_RATE,
            float(unknown_mass),
            cohort=cohort,
            threads=threads,
        )
        self.site_frequency = (
            self.prepared.site_frequency if site_frequency is None else np.asarray(site_frequency, dtype=np.float64)
        )


@dataclass(frozen=True)
class PanelScore:
    """The marginal-likelihood score of one solution (``solution`` keeps every sample).

    log_score = log_likelihood + log_k_prior + log_set_code (in that order).
    """

    solution: FixedKSolution = record_field("state", dtype="FixedKSolution")
    log_likelihood: float = record_field("state", dtype="float64", units="nats")
    log_k_prior: float = record_field("state", dtype="float64", units="nats")
    log_set_code: float = record_field("state", dtype="float64", units="nats")
    log_score: float = record_field("state", dtype="float64", units="nats")

    @property
    def k(self) -> int:
        return self.solution.k


@kernel(
    overloads=(
        "i64, i64[1]:ro*2, i32[1]:ro*3, i16[1]:ro*2, i64[1]:ro, i32[1]:ro, i64[1]:ro*2"
    ),
    cache=True, nogil=True,
)
def _copy_frequencies_binned(
    k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, tie_offsets, tie_states, first, second
):
    """Site-weighted fractional founder copy counts across RLE segments."""
    counts = np.zeros(k, dtype=np.float64)
    n = len(seg_offsets) - 1
    n_pairs = len(first)
    total_sites = float(bin_stops[-1]) if len(bin_stops) > 0 else 1.0
    if total_sites <= 0.0:
        total_sites = 1.0
    for s in range(n):
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            w_frac = float(bin_stops[seg_bstop[seg] - 1] - bin_starts[seg_bstart[seg]]) / total_sites
            t0 = tie_offsets[seg]
            t1 = tie_offsets[seg + 1]
            if t1 == t0:
                a = int(seg_a[seg])
                b = int(seg_b[seg])
                if a < k:
                    counts[a] += w_frac
                if b < k:
                    counts[b] += w_frac
            else:
                share = w_frac / float(t1 - t0)
                for ti in range(t0, t1):
                    st = tie_states[ti]
                    if st < n_pairs:
                        counts[first[st]] += share
                        counts[second[st]] += share
                    elif st < n_pairs + k:
                        counts[st - n_pairs] += share
    return (counts + 1.0 / k) / (counts.sum() + 1.0)


def copy_frequencies(
    assignments: np.ndarray, k: int, *, bin_assignments: BinAssignments | None = None
) -> np.ndarray:
    """float64[K]: (c_k + 1/K) / (C + 1), the founders' copy frequencies.

    When ``bin_assignments`` is supplied, counts each founder's copy share site-weighted across
    per-bin RLE segments (uniform over tied states when tied); otherwise counts from the whole-block
    ``assignments`` int[N, 2] summary.
    """
    if bin_assignments is not None:
        rle = bin_assignments
        first, second = pair_indices(k)
        return _copy_frequencies_binned(
            int(k),
            rle.bin_starts,
            rle.bin_stops,
            rle.seg_offsets,
            rle.seg_bstart,
            rle.seg_bstop,
            rle.seg_a,
            rle.seg_b,
            rle.tie_offsets,
            rle.tie_states,
            first,
            second,
        )
    values = np.asarray(assignments, dtype=np.int64).ravel()
    counts = np.bincount(values[(values >= 0) & (values < k)], minlength=k).astype(np.float64)
    return (counts + 1.0 / k) / (counts.sum() + 1.0)


def _ll_cache_key(rows: np.ndarray, freqs: np.ndarray) -> bytes:
    """Exact 20-byte BLAKE2b content key matching selection.search.content_key(panel, frequency)."""
    digest = hashlib.blake2b(digest_size=20)
    for array in (rows, freqs):
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(memoryview(value).cast("B"))
    return digest.digest()


def score_solutions(
    workspace: ScoreWorkspace,
    solutions: Sequence[FixedKSolution],
    active: np.ndarray,
    tie_masks: Sequence[np.ndarray] | None = None,
    *,
    ll_cache: dict[bytes, float] | None = None,
) -> tuple[PanelScore, ...]:
    """Scores of solutions of the block (``active``: bool[N] samples with depth; the workspace holds exactly those
    samples). ``tie_masks`` optionally supplies the uint8[N, states] tied-state masks that decide which alleles an
    assigned sample observes (default: the solution's bin-aware RLE assignments when present, else tie mask).
    When ``ll_cache`` is supplied (keyed by exact (rows, freqs) content digest), reuses and populates exact
    forward log-likelihoods without mutating the dict from worker threads."""
    if not solutions:
        return ()
    samples = None if bool(np.all(active)) else np.flatnonzero(active)
    new_ll: list[tuple[bytes, float] | None] | None = [None] * len(solutions) if ll_cache is not None else None

    def score_one(index):
        solution = solutions[index]
        scored = solution if samples is None else restricted(solution, samples)
        k = solution.k
        rows = np.ascontiguousarray(solution.haplotypes, dtype=np.int64)
        if tie_masks is None and scored.bin_assignments is not None:
            freqs = copy_frequencies(scored.assignments, k, bin_assignments=scored.bin_assignments)
            obs_weight = carrier_observation_weight(
                scored.assignments, workspace.observed, k, bin_assignments=scored.bin_assignments
            )
        else:
            if tie_masks is None:
                mask = solution_tie_mask(scored)
            else:
                mask = tie_masks[index] if samples is None else tie_masks[index][samples]
                mask = np.ascontiguousarray(mask, dtype=np.uint8)
            freqs = copy_frequencies(scored.assignments, k)
            obs_weight = carrier_observation_weight(scored.assignments, workspace.observed, k, tie_mask=mask)
        if ll_cache is not None:
            lk = _ll_cache_key(rows, freqs)
            cached = ll_cache.get(lk)
            if cached is not None:
                likelihood = float(cached)
            else:
                likelihood = log_likelihood(rows, freqs, workspace.prepared)
                assert new_ll is not None
                new_ll[index] = (lk, float(likelihood))
        else:
            likelihood = log_likelihood(rows, freqs, workspace.prepared)
        log_k_prior = -math.log(k) - math.log(k + 1)
        log_set_code = -smooth_set_code(solution.haplotypes, workspace.site_frequency, obs_weight)
        return PanelScore(
            solution=solution,
            log_likelihood=likelihood,
            log_k_prior=log_k_prior,
            log_set_code=log_set_code,
            log_score=likelihood + log_k_prior + log_set_code,
        )

    n_threads = thread_count(workspace.threads)
    map_is_parallel = (
        len(solutions) > 1
        and n_threads > 1
        and workspace.map_work is not map
        and not (workspace.map_work is concurrency.threaded_each and concurrency.ordered_map is None)
    )
    if map_is_parallel:
        # Each parallel map_work item runs on 1 thread; pre-materialise the 1-thread lane layout on
        # the calling thread before fan-out so concurrent score_one calls read immutable arrays.
        previous_threads = workspace.prepared._threads
        workspace.prepared._threads = 1
        workspace.prepared.lane_emissions()
        try:
            results = tuple(workspace.map_work(score_one, range(len(solutions))))
        finally:
            workspace.prepared._threads = previous_threads
    else:
        workspace.prepared._threads = workspace.threads
        results = tuple(map(score_one, range(len(solutions))))
    if ll_cache is not None and new_ll is not None:
        for item in new_ll:
            if item is not None:
                ll_cache[item[0]] = item[1]
    return results
