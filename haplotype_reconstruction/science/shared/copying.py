"""The founder-copying process shared by every stage that prices an ancestry switch.

Owns the one transition model and its rate; must not choose maps, bins or search limits.
Method: docs/methods/genetic_map.md#cp01.

A homologue copies one of K founders. Across a gap of d Morgans on the working map it resets with
probability rho = 1 - exp(-r d) and then copies a founder drawn uniformly (the one it held included),
so the transition is T = (1 - rho) I + rho / K. Relative to staying, a change of founder costs

    c(rho, K) = log(1 - rho (1 - 1/K)) - log(rho / K)   nats, >= 0.

r (COPYING_RATE) is the rate of resets per Morgan per homologue, one declared number for the run
(science/shared/parameters.py). Stages before the painting read the declared value; the painting
estimates its own rate of changes per component.

Per homologue and per gap: the refinement objective charges c on each sample's own gaps; local selection
redraws at rate r on the gaps between a block's sites, from fitted founder frequencies with an unknown
mass; the painting starts its own estimate of the rate of changes at the same number. Binned objectives
(discovery's fixed-K cost, the join, the refinement proposal surrogate) take one scalar per unit, a path
strength (PATH_DIVISOR in discovery, science.assembly.parameters.ASSEMBLY_PATH_DIVISOR in the join and the
surrogate) x c at the typical gap between their bins, and charge it once per change of a sample's
unordered pair whether one homologue changes or both. Every one of these is an approximation of the
uniform-reset model in its own way; the methods page (docs/methods/genetic_map.md#cp01) and the
parameters module say how each was tested.
"""

from __future__ import annotations

import math

import numpy as np

from haplotype_reconstruction.science.shared.parameters import COPYING_RATE, PATH_DIVISOR, RESET_PROBABILITY_FLOOR

__all__ = [
    "COPYING_RATE",
    "PATH_DIVISOR",
    "RESET_PROBABILITY_FLOOR",
    "bin_gap_morgans",
    "bin_switch_cost",
    "reset_probability",
    "switch_cost",
    "typical_bin_gap",
]

# Values and their provenance: science/shared/parameters.py.


def reset_probability(morgans: float, rate: float = COPYING_RATE) -> float:
    """rho = 1 - exp(-rate x Morgans), at least RESET_PROBABILITY_FLOOR."""
    return max(-math.expm1(-float(rate) * max(float(morgans), 0.0)), RESET_PROBABILITY_FLOOR)


def switch_cost(rho: float, founders: int) -> float:
    """c(rho, K): nats one homologue pays to change founder rather than stay (0 with one founder)."""
    k = int(founders)
    if k <= 1:
        return 0.0
    rho = min(max(float(rho), RESET_PROBABILITY_FLOOR), 1.0)
    # log((1 - rho + rho / K) / (rho / K)) in the form that is exactly 0 at rho = 1 and never negative.
    return math.log1p(k * (1.0 - rho) / rho)


def _bin_centres(blocks, sites_per_bin: int):
    """(centres, first, last, sites): the middle site's coordinate of every bin of a unit whose bins hold
    ``sites_per_bin`` sites and start anew in every block (a block's last bin may be shorter), with the unit's
    first and last coordinates and its number of sites. blocks: one ascending array per block, in genomic order."""
    size = max(int(sites_per_bin), 1)
    centres, first, last, sites = [], None, None, 0
    for block in blocks:
        block = np.asarray(block)
        if not len(block):
            continue
        first = block[0] if first is None else first
        last, sites = block[-1], sites + len(block)
        starts = np.arange(0, len(block), size)
        centres.append(block[(starts + np.minimum(starts + size, len(block)) - 1) // 2])
    return (np.concatenate(centres) if centres else np.zeros(0)), first, last, sites


def typical_bin_gap(blocks, sites_per_bin: int) -> float:
    """Median map distance (Morgans) between the centres of adjacent bins of a unit.

    blocks: one float64[L_b] array of ascending map coordinates (Morgans, a common origin) per block of the unit, in
    genomic order. Bins hold ``sites_per_bin`` sites and start anew in every block, as the binned objectives lay
    them out (a block's last bin may be shorter); a bin's centre is its middle site. A unit with a single bin has no
    change between bins to price and returns its whole span; fewer than two sites give 0.
    """
    centres, first, last, sites = _bin_centres(blocks, sites_per_bin)
    if sites < 2:
        return 0.0
    if len(centres) < 2:
        return float(last - first)
    return float(np.median(np.diff(np.asarray(centres, dtype=np.float64))))


def bin_gap_morgans(blocks, sites_per_bin: int, genetic_map) -> float:
    """typical_bin_gap of a unit given each block's site positions (int64[L_b] ascending, bp) and the contig's
    ChromosomeGeneticMap. Only the bin centres are mapped: O(bins) map look-ups after an O(blocks) pass."""
    centres, first, last, sites = _bin_centres(blocks, sites_per_bin)
    if sites < 2:
        return 0.0
    if len(centres) < 2:
        return float(genetic_map.interval_morgans(int(first), int(last)))
    return float(np.median(np.diff(genetic_map.cumulative_morgans(np.asarray(centres, dtype=np.int64)))))


def bin_switch_cost(blocks, sites_per_bin: int, founders: int, genetic_map, rate: float = COPYING_RATE) -> float:
    """c(rho, K) across the typical gap between adjacent bins of a unit (bin_gap_morgans): the scalar a binned
    objective charges per change."""
    return switch_cost(reset_probability(bin_gap_morgans(blocks, sites_per_bin, genetic_map), rate), founders)
