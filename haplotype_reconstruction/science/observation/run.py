"""The pilot's strict fit of one block (ADVICE2 sections 1 and 8): the real discovery block search
(science.discovery.run.discover_block) at the strict outlier rate, all cells; its decoded known-state cells give the
unit log likelihoods on the rate grid (the one-rate estimate sums them; the two-level fit is a diagnostic). The rate is
estimated only from strict fits and never fed back into them (ADVICE2 section 8, addendum). Fits of different blocks
are independent.

Method: docs/methods/observation.md.
"""

from __future__ import annotations

import math

from dataclasses import dataclass

import numpy as np

from ...contracts.likelihoods import gather_likelihoods
from ...contracts.observations import gather_observed
from ...core.concurrency import ThreadSource
from ..discovery.api import BlockEvidence, discover_block
from ..discovery.parameters import DiscoveryParameters
from .estimate import rate_grid
from .parameters import ObservationParameters
from ..shared.misfit import cohort_law, start_copy_mass
from ..shared.copying import switch_cost
from ..shared.observation import background_likelihoods
from .pilot import decode_units

__all__ = ["PilotFit", "pilot_fit"]


@dataclass(frozen=True)
class PilotFit:
    """One strict pilot fit of one block: ``units`` float64[M, G] (the unit log likelihoods of the samples with enough
    cells, for the two-level diagnostic), ``grid`` float64[G] (the log likelihood of every known-state cell of the block
    on the rate grid), ``cells`` and ``rows`` (the fitted panel's rows; 0: no panel)."""

    block: int
    units: np.ndarray
    grid: np.ndarray
    cells: int
    rows: int = 0
    unit_cells: int = 0  # known-state cells in retained units only


def pilot_fit(
    evidence: BlockEvidence,
    discovery: DiscoveryParameters,
    observation: ObservationParameters,
    *,
    bin_reset: float,
    intervals: np.ndarray | None = None,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
    threads: ThreadSource = 1,
    map_work=map,
) -> PilotFit:
    """The strict fit of one block at ``observation.strict_outlier_rate``, decoded under discovery's binned switching
    model (science.observation.pilot.decode_units). ``bin_reset``: the block's reset probability between discovery's
    switching bins (science.discovery.run.block_bin_reset): the fit charges discovery's cost at it, the decode the
    copying cost without the path divisor. ``intervals``: Morgans between the block's discovery sites
    (science.discovery.run.block_intervals), the panel score's copying model."""
    grid = rate_grid(observation.grid_low, observation.grid_high, observation.grid_points)
    empty = PilotFit(evidence.block, np.zeros((0, len(grid))), np.zeros(len(grid)), 0)
    if not evidence.informative or evidence.cohort is None:
        return empty
    rate = float(observation.strict_outlier_rate)
    fitted = discover_block(
        evidence,
        discovery,
        outlier_rate=rate,
        bin_reset=bin_reset,
        intervals=intervals,
        allele_misread=observation.allele_misread,
        reverse=reverse,
        keep=keep,
        threads=threads,
        map_work=map_work,
    )
    rows = 0 if fitted is None else int(fitted.latent.shape[0])
    if rows == 0:
        return empty
    kept_idx = np.flatnonzero(evidence.kept)
    observed = gather_observed(evidence.observed, kept_idx)
    likelihoods = gather_likelihoods(evidence.likelihoods, kept_idx)
    cohort_kept = cohort_law(
        np.ascontiguousarray(evidence.cohort[:, kept_idx], dtype=np.float64),
        likelihoods.shape[:2],
        copy=False,
    )
    mass = start_copy_mass(likelihoods.shape[0])  # the mass the fit started from (discovery's start, 1 / (2N))
    panel = np.asarray(fitted.latent, np.int8)
    if fitted.latent_unknown is not None:
        # A binary optimisation placeholder without carrier evidence is not an observed allele.
        panel = np.where(fitted.latent_unknown, np.int8(-1), panel)
    units, cells = decode_units(
        likelihoods,
        background_likelihoods(likelihoods, cohort_kept),
        observed,
        panel,
        snps_per_bin=discovery.model.pattern_chunk_sites,
        # the unexplained copy's law: the cells' leave-one-out cohort genotype shares (science.shared.misfit)
        cohort=cohort_kept,
        # the unknown copy's prior odds against one of the fitted rows (no path divisor: the decode charges the
        # copying process's own costs), paid at the first bin for each unknown copy and at a change for each new one;
        # at the mass the fit started from, 1 / (2N) (the pilot runs before any contig's estimate exists); not clipped,
        # as FixedKWorkspace.unknown_entry (a credit only with 2N or more fitted rows)
        unknown_entry=math.log((1.0 - mass) / (rows * mass)),
        # The decode estimates a rate, it does not choose between panels: it charges the copying process's cost of a
        # change itself (a copy choosing among the fitted rows and the unknown copy), without the path divisor of
        # discovery's fit. When ``intervals`` is supplied, decode_units uses Option 4B Morgan HMM bins and exact
        # per-edge copying costs (edge_penalties / PATH_DIVISOR); otherwise it falls back to scalar switch_cost at
        # bin_reset. At the fit's cost the decode absorbs fewer discordant cells in a change of state and the
        # estimate about doubles, away from the painting calibration's later estimates on known-truth designs
        # (lab429, release 4.29).
        switch_penalty=switch_cost(bin_reset, rows + 1),
        intervals=intervals,
        max_bin_morgans=discovery.model.max_bin_morgans,
        decode_rate=rate,
        allele_misread=observation.allele_misread,
        grid=grid,
    )
    thr = float(observation.unit_cell_threshold(int(likelihoods.shape[1])))
    # Smooth C^1 unit retention ramp across [0.8 * thr, thr] eliminating the hard cell-count cliff (D03-47).
    lo_thr = 0.8 * thr
    span_thr = max(thr - lo_thr, 1.0)
    u_thr = np.clip((cells.astype(np.float64) - lo_thr) / span_thr, 0.0, 1.0)
    unit_w = np.where(cells > lo_thr, u_thr * u_thr * (3.0 - 2.0 * u_thr), 0.0)
    keep = unit_w > 0.0
    weighted_units = units[keep] * unit_w[keep, None]
    weighted_cells = int(round(float(np.sum(cells[keep] * unit_w[keep]))))
    return PilotFit(evidence.block, weighted_units, units.sum(axis=0), int(cells.sum()), rows, weighted_cells)
