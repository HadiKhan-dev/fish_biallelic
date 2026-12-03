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
  under Dirichlet(1/K)) from the solution's copy counts, (c_k + 1/K) / (C + 1);
* log P(K) = -log K - log(K + 1), a proper prior over K >= 1 (it telescopes to 1);
* C(H): the code of the rows as an unordered set drawn from the cohort law (science.shared.misfit.set_code: each
  allele -log f or -log(1 - f), minus log K!), f the block's cohort ALT frequencies over every sample row (the vector
  local selection's objective reads). An allele no assigned sample observes is priced at the cohort's more frequent
  allele: the MAP-allele convention of 4.30, the same in discovery, the bank and the path objective (the likelihood
  reads the fitted allele there).
A founder therefore pays for its alleles once, by their code under the cohort law, and earns the likelihood it adds
over every sample; the dependence on sample size is the marginal likelihood's own. The forward sum marginalises the
copying paths given the fitted panel and frequencies.

Known-truth check (lab431, E2): on the discovery blocks of 13 simulated designs, re-ranking the counts the 4.30
search represented, this criterion's optimum matched the true founder count at least as often as the 4.30 score, with
a lower or equal mean error, on 12 of the 13 designs (f3c: 61 % against 63 % exact, mean error 0.41 against 0.39).
No alternative led overall: a held-out predictive with a standard-error test (z = 1) led on bc8 and k16b, the same
criterion on the max-path likelihood on k16b and sr003, the likelihood alone on k24 (where every criterion
under-counts: the search reaches the true count in a fifth of the blocks). The release benchmark carries the check of
the whole search, the bank and the downstream stages.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from haplotype_reconstruction.contracts.roles import record_field
from haplotype_reconstruction.core.concurrency import ThreadSource, thread_count

from ..shared.copying import typical_bin_gap
from ..shared.copying_model import PreparedBlock, log_likelihood
from ..shared.misfit import set_code
from ..shared.parameters import COPYING_RATE
from .fixed_k.workspace import bin_layout
from .panel import FixedKSolution, restricted, solution_tie_mask, unknown_alleles

__all__ = ["PanelScore", "ScoreWorkspace", "copy_frequencies", "score_solutions", "uniform_intervals"]


def uniform_intervals(sites: int, bin_reset: float, snps_per_bin: int) -> np.ndarray:
    """float64[L - 1]: evenly spaced sites whose bin gap gives ``bin_reset`` (a block without map coordinates). The
    fixed-K model lays its bins out with fixed_k.workspace.bin_layout and prices a change by the median gap between
    bin centres (run.bin_reset, shared.copying.typical_bin_gap); with g that gap in site intervals, each interval is
    -log(1 - bin_reset) / (COPYING_RATE x g) Morgans, so the copying model's reset between bin centres is bin_reset."""
    sites = int(sites)
    if sites < 2:
        return np.zeros(0, dtype=np.float64)
    width, _ = bin_layout(sites, int(snps_per_bin))
    gap = typical_bin_gap([np.arange(sites, dtype=np.float64)], width)
    distance = -math.log1p(-min(float(bin_reset), 1.0 - 1e-15)) / (COPYING_RATE * gap)
    return np.full(sites - 1, distance, dtype=np.float64)


class ScoreWorkspace:
    """The block's copying model over the samples with depth (``likelihood`` float64[N, L, 3], ``observed`` bool[N, L],
    ``cohort`` float64[N, L, 2] homozygote shares, ``intervals`` float64[L - 1] Morgans between adjacent sites).
    ``site_frequency`` float64[L]: the founder code's cohort ALT frequencies, the mean over every sample row of the
    block (science.shared.misfit.site_frequency), the vector local selection's objective reads; default: over the
    rows given here."""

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
            threads=1,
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


def copy_frequencies(assignments: np.ndarray, k: int) -> np.ndarray:
    """float64[K]: (c_k + 1/K) / (C + 1), the founders' copy frequencies from the copy counts c_k of ``assignments``
    int[N, 2] (K = the unexplained copy, not counted) with one extra count spread uniformly, local selection's
    frequency law (science.selection.fit)."""
    values = np.asarray(assignments, dtype=np.int64).ravel()
    counts = np.bincount(values[(values >= 0) & (values < k)], minlength=k).astype(np.float64)
    return (counts + 1.0 / k) / (counts.sum() + 1.0)


def score_solutions(
    workspace: ScoreWorkspace,
    solutions: Sequence[FixedKSolution],
    active: np.ndarray,
    tie_masks: Sequence[np.ndarray] | None = None,
) -> tuple[PanelScore, ...]:
    """Scores of solutions of the block (``active``: bool[N] samples with depth; the workspace holds exactly those
    samples). ``tie_masks`` optionally supplies the uint8[N, states] tied-state masks that decide which alleles an
    assigned sample observes (default: the solution's own)."""
    if not solutions:
        return ()
    samples = None if bool(np.all(active)) else np.flatnonzero(active)

    def score_one(index):
        solution = solutions[index]
        scored = solution if samples is None else restricted(solution, samples)
        if tie_masks is None:
            mask = solution_tie_mask(scored)
        else:
            mask = tie_masks[index] if samples is None else tie_masks[index][samples]
            mask = np.ascontiguousarray(mask, dtype=np.uint8)
        k = solution.k
        rows = np.ascontiguousarray(solution.haplotypes, dtype=np.int64)
        likelihood = log_likelihood(rows, copy_frequencies(scored.assignments, k), workspace.prepared)
        undetermined = unknown_alleles(scored.assignments, workspace.observed, k, tie_mask=mask)
        log_k_prior = -math.log(k) - math.log(k + 1)
        log_set_code = -set_code(solution.haplotypes, workspace.site_frequency, undetermined)
        return PanelScore(
            solution=solution,
            log_likelihood=likelihood,
            log_k_prior=log_k_prior,
            log_set_code=log_set_code,
            log_score=likelihood + log_k_prior + log_set_code,
        )

    # Independent candidates run on the supplied ordered map, one native thread each; a lone candidate runs here.
    mapper = workspace.map_work if len(solutions) > 1 and thread_count(workspace.threads) > 1 else map
    return tuple(mapper(score_one, range(len(solutions))))
