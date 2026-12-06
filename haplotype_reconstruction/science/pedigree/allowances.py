"""The run's own label allowances (release 4.35).

Two consumers price a wrong painted label of a linked parent-offspring pair, and each gets the rate of the event it
prices, estimated once per run from the pairs the decision's neutral fit links as parent and offspring (the fit
without any direction evidence: before every release decision, and independent of both allowances):

* the direction kernel (``transmission``) and the family transmission vote's per-label floor: the kernel's own
  mismatch allowance m on the linked pairs. Every contig stores its transmission blocks at the values of
  ``DIRECTION_MISMATCH_GRID``; the estimate is the grid value with the largest profile log likelihood, each pair
  scored in both orientations and counted in its better one (no orientation is known yet), plus the log of the
  prior below. The parabola through the three grid values around the maximum is recorded as the grid's refinement
  check;
* the relationship model's isolated error of a PAIR unit: (x + 1/2) / (sum(1 - q) + 1 / (2 d)), x the linked pairs'
  bins where the two released pairs share no local class, q the cohort chance of a shared class at the bin (so
  1 - q is the chance that a wrong label shows), d the declared value.

The prior. Each estimate is the posterior mode of its rate under the prior m^(1/2) exp(-m / (2 d)), d the declared
value of that rate: the half count of the Jeffreys (continuity) term of a rate estimated from a count, with the
prior exposure 1 / (2 d) that puts the prior's mode at the declared value. No constant is added: a run with little
linked material stays at the declared value (exposure tending to zero gives d exactly), a run whose pairs show no
event in exposure E gets 1 / (2 E + 1 / d), never below what its material can resolve, and with the exposures of
real runs (1e5 to 1e6 bins) the prior moves an estimate by less than 0.5 %. For the pair unit the mode is the
closed form above; for the kernel's mismatch the log prior (1/2) log m - m / (2 d) is added to the profile.

Both count equalities of bin-local painted classes, which exchanging the REF and ALT labels does not change. The
relationship model's trio units keep its declared isolated error and its declared failure process: full-sib trios fail
at 0.04 to 26 times the pair rate between designs, and no label-free choice of trios gives a robust estimate (lab435
D5). A run whose neutral fit links no pair with known bins has nothing to estimate from and keeps the declared values
(DirectionParameters.mismatch_probability, RelationshipParameters.isolated_error); it has no edge to orient or test.

Method: docs/methods/pedigree.md#label-allowances
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ...contracts.pedigree import GenomeScores, LabelAllowances
from .numerical_parameters import DIRECTION_MISMATCH_GRID
from .parameters import PedigreeParameters

__all__ = ["estimate", "apply"]


def _grid_index(value: float) -> int:
    """The grid value nearest to ``value`` in log space."""
    grid = np.log(np.asarray(DIRECTION_MISMATCH_GRID, dtype=np.float64))
    return int(np.argmin(np.abs(grid - math.log(value))))


def estimate(
    forward: np.ndarray,
    reverse: np.ndarray,
    incompatible: float,
    chance_exposure: float,
    pair_bins: float,
    declared_mismatch: float,
    declared_pair_error: float,
) -> tuple[LabelAllowances, int]:
    """(the allowances, the index of the mismatch on the grid).

    ``forward`` / ``reverse`` float64 [P, G]: each linked pair's transmission log likelihood, summed over the run,
    in its two orientations at every grid value; ``incompatible``, ``chance_exposure``, ``pair_bins``: the linked
    pairs' x, sum(1 - q) and known bins. Pairs with a non-finite value at any grid value are left out of the
    profile (an impossible schedule says nothing about the allowance). The recorded profile is the likelihood's,
    relative to its value at the estimate; ``resolution_floor`` 1 / (2 n) is reported (the smallest rate the
    pairs' n known bins could resolve by themselves), not applied: the prior does that work."""
    grid = np.asarray(DIRECTION_MISMATCH_GRID, dtype=np.float64)
    forward = np.asarray(forward, dtype=np.float64).reshape(-1, len(grid))
    reverse = np.asarray(reverse, dtype=np.float64).reshape(-1, len(grid))
    better = np.maximum(forward, reverse)
    usable = np.isfinite(better).all(axis=1)
    pairs = int(len(better))
    if not usable.any() or pair_bins <= 0.0 or chance_exposure <= 0.0:
        index = _grid_index(declared_mismatch)
        return LabelAllowances(
            mismatch=float(grid[index]), pair_error=float(declared_pair_error), estimated=False, linked_pairs=pairs,
            pair_bins=float(pair_bins), incompatible_bins=float(incompatible), chance_exposure=float(chance_exposure),
            mismatch_grid=tuple(float(g) for g in grid), profile_log_likelihood=tuple(0.0 for _ in grid),
            refined_mismatch=float(grid[index]), resolution_floor=float("nan"),
        ), index
    profile = better[usable].sum(axis=0)
    # The posterior mode under the prior m^(1/2) exp(-m / (2 d)) centred on the declared value d (module docstring).
    posterior = profile + 0.5 * np.log(grid) - grid / (2.0 * float(declared_mismatch))
    index = int(np.argmax(posterior))
    refined = float(grid[index])
    if 0 < index < len(grid) - 1:
        # the parabola through the three values around the maximum, in log m (the refinement check of the grid)
        x = np.log(grid[index - 1:index + 2])
        y = posterior[index - 1:index + 2] - posterior[index]
        denominator = (x[0] - x[1]) * (x[0] - x[2]) * (x[1] - x[2])
        a = (x[2] * (y[1] - y[0]) + x[1] * (y[0] - y[2]) + x[0] * (y[2] - y[1])) / denominator
        b = (x[2] ** 2 * (y[0] - y[1]) + x[1] ** 2 * (y[2] - y[0]) + x[0] ** 2 * (y[1] - y[2])) / denominator
        if a < 0.0:
            refined = float(math.exp(min(max(-b / (2.0 * a), x[0]), x[2])))
    pair_error = min(0.5, (float(incompatible) + 0.5) / (float(chance_exposure) + 0.5 / float(declared_pair_error)))
    return LabelAllowances(
        mismatch=float(grid[index]), pair_error=float(pair_error), estimated=True, linked_pairs=pairs,
        pair_bins=float(pair_bins), incompatible_bins=float(incompatible), chance_exposure=float(chance_exposure),
        mismatch_grid=tuple(float(g) for g in grid),
        profile_log_likelihood=tuple(float(v) for v in profile - profile[index]),
        refined_mismatch=refined, resolution_floor=0.5 / float(pair_bins),
    ), index


def apply(scores: GenomeScores, forward: np.ndarray, reverse: np.ndarray, reference: np.ndarray,
          config: PedigreeParameters) -> GenomeScores:
    """The scores with the run's allowances and the transmission blocks at the estimated mismatch.

    ``forward`` / ``reverse`` int64 [U]: the columns of each unordered dyad's two orientations on the scores' dyad
    axis (orientation._unordered_dyads); ``reference`` int64 [P]: the linked pairs on that unordered axis. Scores
    without the grid (fixtures) are returned unchanged: their consumers read the declared values. The grid and the
    pair counts are dropped from the result: only the selected blocks travel on."""
    if scores.transmission_grid is None:
        return scores
    grid = np.asarray(scores.transmission_grid, dtype=np.float64)                # [H, D, G]
    if grid.shape[2] != len(DIRECTION_MISMATCH_GRID):
        raise ValueError("transmission grid differs from the mismatch grid")
    reference = np.asarray(reference, dtype=np.int64)
    first, second = np.asarray(forward, dtype=np.int64)[reference], np.asarray(reverse, dtype=np.int64)[reference]
    totals = grid.sum(axis=0)                                                    # [D, G]

    def linked_sum(values: np.ndarray | None) -> float:
        # a pair's counts are the same in both orientations: the forward column is read
        return 0.0 if values is None or not len(first) else float(np.asarray(values).sum(axis=0)[first].sum())

    found, index = estimate(
        totals[first], totals[second], linked_sum(scores.pair_incompatible),
        linked_sum(scores.pair_chance_exposure), linked_sum(scores.pair_bins),
        config.direction.mismatch_probability, config.relationship.isolated_error,
    )
    return replace(
        scores, transmission_log_likelihood=np.ascontiguousarray(grid[:, :, index]), transmission_grid=None,
        pair_incompatible=None, pair_chance_exposure=None, pair_bins=None, label_allowances=found,
    )
