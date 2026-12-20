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

Per homologue and per edge: the refinement objective and ``WindowBeam`` charge exact per-site / per-edge
hazards on each sample's own gaps; local selection redraws at rate r on the per-site Morgan intervals of a
block, from fitted founder frequencies with an unknown mass; the assembly linker evolves both homologues via
exact ``T ⊗ T`` across each emission-site Morgan gap; the painting starts its own estimate of the rate of
changes at the same number. Binned objectives also price per-edge Morgan intervals in discovery
(``science.discovery.blocks.edge_penalties``: ``PATH_DIVISOR`` x c on each adjacent bin-centre gap, 1x for a
1-homologue switch and 2x for a 2-homologue switch) and the join
(``science.assembly.join.emissions.base_switch_penalties``: assembly path strength x c on each adjacent
bin-centre gap, scaled by the continuous Morgan batch-length factor, charged once for each homologue that changes).
The sole remaining production binned kernel using one scalar median-gap penalty per component is the
refinement proposal surrogate (``ComponentWorkspace.penalty``), which ranks candidate offers only before
exact site-level acceptance. The methods page (docs/methods/genetic_map.md#cp01) and the parameters module
document the provenance and falsification checks for each.
"""

from __future__ import annotations

import math

import numpy as np

from haplotype_reconstruction.science.shared.parameters import COPYING_RATE, PATH_DIVISOR, RESET_PROBABILITY_FLOOR

__all__ = [
    "COPYING_RATE",
    "PATH_DIVISOR",
    "RESET_PROBABILITY_FLOOR",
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
    them out (a block's last bin may be shorter); a bin's centre is its middle site. A unit with a single bin returns
    its whole span; a single block with one full bin plus a partial second bin smoothly blends from whole span toward
    the two-bin centre gap by the tail bin's fill fraction so +1 site across ``sites_per_bin`` never jumps (D03-63).
    Fewer than two sites give 0.
    """
    size = max(int(sites_per_bin), 1)
    centres, first, last, sites = _bin_centres(blocks, size)
    if sites < 2:
        return 0.0
    if len(centres) < 2:
        return float(last - first)
    gap = float(np.median(np.diff(np.asarray(centres, dtype=np.float64))))
    if len(centres) == 2 and sites < 2 * size:
        nonempty = [np.asarray(b) for b in blocks if len(b)]
        if len(nonempty) == 1:
            tail_fill = float(sites - size) / float(size)
            return (1.0 - tail_fill) * float(last - first) + tail_fill * gap
    return gap
