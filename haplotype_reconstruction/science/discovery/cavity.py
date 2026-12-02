"""The regularised fixed-assignment leave-one-sample-out cavity score of a panel.

Owns: the cavity score of a solution (PanelScore, score_solutions) and its workspace.
Must not: select panels (search.py does), read storage, the environment or a clock, or log.
Method: docs/methods/discovery.md, unit di10.
Identity: the endpoint classes, floor-then-log order and the sample-order reduction below are carried exactly.

For a complete panel H with assignments A (from the full data), each sample is held out in
turn: its uniformly weighted tied-state counts are deleted from the Dirichlet state prior (concentration alpha over the
row-pair, row-unknown and unknown-unknown states, prior base masses from
``CavityScoreParameters``) and all its weighted likelihood terms are removed from the founder-allele Markov
random field; all distinct mean-field endpoints tied under the best converged training ELBO
predict the held-out sample's genotype likelihood under every state. These likelihoods are
averaged before the floor and logarithm; founder marginals are never averaged. Exact-distinct
endpoints connected within the mean-field convergence tolerance form one equivalence
class. Classes have equal weight, with a uniform likelihood average inside each class. The
sample's cavity log predictive is log sum over states of prior x predictive. The panel's score
is the sum over samples plus the telescoping K prior -log K - log(K + 1) plus minus the code
length log C(2^L, K) of an unordered set of K distinct binary rows. Missing cells are neutral
(the evidence there is exactly 1/3 for every state, a constant that cancels across K).

Scores are uncalibrated pseudo-scores: the panel and A were selected from the full data.

Endpoint eligibility uses the single-site ``nll`` ELBO tie quantum of the solution's block scale divided by the
block's site count (``FixedKSolution.quanta``; floors for solutions without quanta); the cavity logit's symmetry
zero-clamp is the ``nll`` noise floor. Endpoint weights depend only on training evidence, never on the held-out sample.
"""

from __future__ import annotations

import math
import os as _os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from haplotype_reconstruction.contracts.roles import record_field
from haplotype_reconstruction.core.concurrency import ThreadSource, thread_count
from haplotype_reconstruction.core.ties import BlockQuanta, tie_quantum

from .cavity_kernels import (
    _build_evidence_emission_cache_kernel,
    _floor_log_likelihood_kernel,
    _score_mode_cavity_kernel,
)
from .panel import FixedKSolution, restricted, solution_tie_mask, state_layout, unknown_alleles
from ..shared.misfit import cohort_law, set_code, site_frequency
from .parameters import CavityScoreParameters

__all__ = ["CavityWorkspace", "PanelScore", "score_solutions", "shared_likelihood_triples"]


def shared_likelihood_triples(likelihood: np.ndarray) -> np.ndarray:
    """bool[N, L]: the (sample, site) likelihood triple equals another sample's at that site
    (only such cells can join an exact held-out group)."""
    order = np.lexsort((likelihood[:, :, 2], likelihood[:, :, 1], likelihood[:, :, 0]), axis=0)
    ordered = np.take_along_axis(likelihood, order[:, :, None], axis=0)
    equal_to_next = np.all(ordered[1:] == ordered[:-1], axis=2)
    shared_in_order = np.zeros(order.shape, dtype=np.bool_)
    shared_in_order[1:] |= equal_to_next
    shared_in_order[:-1] |= equal_to_next
    shared = np.empty_like(shared_in_order)
    np.put_along_axis(shared, order, shared_in_order, axis=0)
    return shared


def _state_geometry(k: int, config: CavityScoreParameters) -> tuple[np.ndarray, ...]:
    """(kind, first, second, prior base) of the states: row pairs (kind 0, row-major), row with
    an unknown copy (kind 1), two unknown copies (kind 2); prior base normalised to one."""
    kind, first, second = state_layout(k)
    n_rr = k * (k + 1) // 2
    n_states = len(kind)
    # Independent copies, each unexplained with mass w (CavityScoreParameters.unknown_copy_mass): one unexplained copy
    # with probability 2 w (1 - w), two with w^2.
    w = float(config.unknown_copy_mass)
    omega = 1.0 - (1.0 - w) ** 2
    delta = w * w / omega
    base = np.empty(n_states, dtype=np.float64)
    base[:n_rr] = (1.0 - omega) * np.where(first[:n_rr] == second[:n_rr], 1.0, 2.0) / float(k * k)
    base[n_rr : n_rr + k] = omega * (1.0 - delta) / k
    base[-1] = omega * delta
    base /= np.sum(base)
    return tuple(np.ascontiguousarray(value) for value in (kind, first, second, base))


class CavityWorkspace:
    """Evidence inputs for the samples with depth, and caller-owned team/map policies.

    ``map_work`` is ordered and gives each concurrent candidate one native thread.
    ``threads`` refreshes the caller's live team before a scoring batch.
    """

    def __init__(
        self,
        likelihood: np.ndarray,
        config: CavityScoreParameters,
        *,
        cohort: np.ndarray | None = None,
        observed: np.ndarray | None = None,
        threads: ThreadSource = 1,
        map_work=map,
    ) -> None:
        """``cohort``: float[N, L, 2] the cells' cohort homozygote shares, the unexplained copy's law
        (science.shared.misfit); None = the uniform allele law."""
        self.config = config
        self.threads = threads
        self.map_work = map_work
        self.likelihood = np.ascontiguousarray(likelihood, dtype=np.float64)
        floor = float(config.likelihood_floor)
        self.log_likelihood = _floor_log_likelihood_kernel(self.likelihood, floor)
        law = cohort_law(cohort, self.likelihood.shape[:2])
        self.rw_log_likelihood, self.ww_log_emission = _build_evidence_emission_cache_kernel(self.likelihood, law, floor)
        # The founder prior reads the same law as the unexplained copy: a row is a haplotype drawn from the cohort.
        self.site_frequency = site_frequency(law)
        # bool[N, L] the cells with reads (which alleles of a row its carriers determine); None = every cell.
        self.observed = None if observed is None else np.ascontiguousarray(observed, dtype=np.bool_)
        self.shared_triple = shared_likelihood_triples(self.likelihood)
        self._geometry: dict[int, tuple] = {}

    def geometry(self, k: int) -> tuple[np.ndarray, ...]:
        value = self._geometry.get(k)
        if value is None:
            value = self._geometry[k] = _state_geometry(k, self.config)
        return value


@dataclass(frozen=True)
class PanelScore:
    """The cavity score of one solution (``solution`` keeps every sample).

    log_score = cavity_log_predictive + log_k_prior + log_set_code (in that order);
    mean_field_failures: held-out site solves whose starts all failed to converge.
    """

    solution: FixedKSolution = record_field("state", dtype="FixedKSolution")
    cavity_log_predictive: float = record_field("state", dtype="float64", units="nats")
    log_k_prior: float = record_field("state", dtype="float64", units="nats")
    log_set_code: float = record_field("state", dtype="float64", units="nats")
    log_score: float = record_field("state", dtype="float64", units="nats")
    mean_field_failures: int = record_field("state", dtype="int64")

    @property
    def k(self) -> int:
        return self.solution.k


def _elbo_tie(solution: FixedKSolution, n_sites: int) -> float:
    """The single-site start-choice tie quantum of a solution's held-out solves."""
    quanta = solution.quanta if solution.quanta is not None else BlockQuanta.floors()
    return tie_quantum(quanta.scale / max(int(n_sites), 1), "nll")


def _logit_tie() -> float:
    """The single-site, single-founder symmetry zero-clamp at the ``nll`` noise floor."""
    return BlockQuanta.floors().nll


def score_solutions(
    workspace: CavityWorkspace,
    solutions: Sequence[FixedKSolution],
    active: np.ndarray,
    tie_masks: Sequence[np.ndarray] | None = None,
) -> tuple[PanelScore, ...]:
    """Cavity scores of solutions of the block (``active``: bool[N] samples with depth; the
    workspace holds exactly those samples). By default the solution carries its tied A-step states.
    ``tie_masks`` optionally supplies those uint8[N, states] masks explicitly. Each member of a
    sample's winning tied category contributes 1/|T| to both the state prior and founder field."""
    if not solutions:
        return ()
    config = workspace.config
    all_active = bool(np.all(active))
    samples = None if all_active else np.flatnonzero(active)
    n_sites = workspace.likelihood.shape[1]
    prepared = []
    for index, solution in enumerate(solutions):
        scored = solution if samples is None else restricted(solution, samples)
        kind, first, second, base = workspace.geometry(solution.k)
        if tie_masks is None:
            mask = solution_tie_mask(scored)
        else:
            mask = tie_masks[index] if samples is None else tie_masks[index][samples]
            mask = np.ascontiguousarray(mask, dtype=np.uint8)
        prepared.append((solution, scored, kind, first, second, base, mask))

    def score_one(arguments):
        solution, scored, kind, first, second, base, mask = arguments
        sample_scores, failures = _score_mode_cavity_kernel(
            workspace.likelihood,
            workspace.log_likelihood,
            workspace.rw_log_likelihood,
            workspace.ww_log_emission,
            np.ascontiguousarray(scored.haplotypes, dtype=np.int64),
            np.ascontiguousarray(scored.assignments, dtype=np.int64),
            kind,
            first,
            second,
            base,
            float(config.state_concentration),
            int(config.mean_field_max_iterations),
            float(config.mean_field_tolerance),
            float(config.likelihood_floor),
            workspace.shared_triple,
            float(_elbo_tie(solution, n_sites)),
            False,
            mask,
            float(config.mean_field_tolerance),
            float(_logit_tie()),
        )
        total = math.fsum(float(value) for value in sample_scores)
        k = solution.k
        log_k_prior = -math.log(k) - math.log(k + 1)
        undetermined = (
            None
            if workspace.observed is None
            else unknown_alleles(scored.assignments, workspace.observed, k, tie_mask=mask)
        )
        log_set_code = -set_code(solution.haplotypes, workspace.site_frequency, undetermined)
        return PanelScore(
            solution=solution,
            cavity_log_predictive=total,
            log_k_prior=log_k_prior,
            log_set_code=log_set_code,
            log_score=total + log_k_prior + log_set_code,
            mean_field_failures=int(failures),
        )

    # Preparation and geometry-cache writes finish before independent candidates run.
    # The supplied ordered map owns the live CPU share and gives each item one native thread.
    # A lone candidate retains the caller's internally parallel site/sample kernels.
    team = thread_count(workspace.threads)
    mapper = workspace.map_work if len(prepared) > 1 and team > 1 else map
    return tuple(mapper(score_one, prepared))
