"""Scientific settings of the run's observation pilot (science.observation): which blocks are fitted, the start of
the strict fits' rate and the estimator's grid.

Method: docs/methods/observation.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ...core.errors import SettingsError


@dataclass(frozen=True)
class ObservationParameters:
    """The pilot that estimates the run's genotype outlier rate before discovery.

    allele_misread: fixed pre-calibration probability in the retained branch. The painting calibration estimates it.
    pilot_share: the share of each analysed contig's blocks fitted by the pilot (chosen by a hash of the contig and
        block index, so the choice is reproducible and independent of run order).
    minimum_contig_blocks, minimum_run_blocks, maximum_run_blocks: bounds on the pilot's blocks (every block when a
        contig or run has fewer).
    strict_outlier_rate: the outlier rate of the pilot's strict fits, from which the run's rate is estimated (the
        numerical lower bound: a fit at a tolerant rate leaves its own discordance in the cells and reads it back;
        the estimate is never fed into the fits that make it; ADVICE2 section 8, addendum of 16 November 2026).
    minimum_unit_cells: ceiling of the adaptive per-block observed-cell threshold for a (sample, block) unit to enter
        the two-level diagnostic; a block with ``L_b`` discovery sites requires
        ``min(minimum_unit_cells, max(minimum_unit_cells_floor, L_b // 2))`` observed cells of known founder states.
    minimum_unit_cells_floor: hard lower bound of that adaptive per-block threshold so sparse discovery blocks (e.g.
        ~42-site information-floored blocks) retain unit survival while still excluding tiny fragments.
    grid_points, grid_low, grid_high: the log grid of outlier rates on which unit likelihoods are evaluated.
    """

    allele_misread: float = field(
        default=0.0,
        metadata={"units": "probability", "provenance": "Zero before the painting calibration. The held-out joint estimator supplies the downstream rate."},
    )
    pilot_share: float = field(
        default=0.01,
        metadata={"units": "share of blocks", "provenance": "About 1 % of every analysed contig's blocks."},
    )
    minimum_contig_blocks: int = field(
        default=4, metadata={"units": "blocks", "provenance": "At least 4 pilot blocks per analysed contig."}
    )
    minimum_run_blocks: int = field(
        default=256,
        metadata={
            "units": "blocks",
            "provenance": (
                "At least 256 pilot blocks per run where it has them (ADVICE2 section 8, note of 09:12; sized for the "
                "removed scale test and kept for the rate: its strict fits are a small share of discovery's cost)."
            ),
        },
    )
    maximum_run_blocks: int = field(
        default=512, metadata={"units": "blocks", "provenance": "At most 512 pilot blocks per run (cost bound)."}
    )
    strict_outlier_rate: float = field(
        default=1e-6,
        metadata={"units": "probability", "provenance": "Strict fits (ADVICE2 section 8, addendum: M17, M18)."},
    )
    minimum_unit_cells: int = field(
        default=50,
        metadata={
            "units": "cells",
            "provenance": (
                "Upper cap of the adaptive per-block unit cell threshold min(minimum_unit_cells, "
                "max(minimum_unit_cells_floor, block_sites // 2)); active on blocks with >= 100 discovery sites."
            ),
        },
    )
    minimum_unit_cells_floor: int = field(
        default=16,
        metadata={
            "units": "cells",
            "provenance": (
                "Lower bound of the adaptive per-block unit cell threshold for sparse H2 discovery blocks "
                "(release 4.40 Wave 0A Catch #2; restores unit survival on ~42-site information-floored blocks)."
            ),
        },
    )
    grid_points: int = field(
        default=31, metadata={"units": "points", "provenance": "31 log-spaced rates from grid_low to grid_high."}
    )
    grid_low: float = field(default=1e-7, metadata={"units": "probability", "provenance": "Lowest rate of the grid."})
    grid_high: float = field(default=0.3, metadata={"units": "probability", "provenance": "Highest rate of the grid."})

    def unit_cell_threshold(self, block_sites: int) -> int:
        """Adaptive minimum known-state observed cells for one block with ``block_sites`` discovery sites."""
        return min(int(self.minimum_unit_cells), max(int(self.minimum_unit_cells_floor), int(block_sites) // 2))

    def __post_init__(self) -> None:
        if not 0.0 <= self.allele_misread < 0.5:
            raise SettingsError("allele_misread must be finite and in [0, 0.5)")
        if int(self.minimum_unit_cells) < 1:
            raise SettingsError("minimum_unit_cells must be >= 1")
        if int(self.minimum_unit_cells_floor) < 1:
            raise SettingsError("minimum_unit_cells_floor must be >= 1")


__all__ = ["ObservationParameters"]
