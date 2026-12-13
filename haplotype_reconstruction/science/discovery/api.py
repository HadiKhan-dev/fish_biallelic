"""Expose the discovery science that local selection and the observation pilot reuse.

Owns only the declared selection-to-discovery and observation-to-discovery boundaries.
Method: docs/methods/discovery.md. The fitter retains ordered
workspace history; the panel score and allele release read the final membership.
This module must not schedule work, read records or introduce a second implementation.
"""

from ...core.ties import BlockQuanta
from .blocks import chunk_layout, edge_penalties, hmm_bin_layout, partition_blocks, site_information
from .fixed_k.fit import fit_panels, prepare_workspace
from .fixed_k.workspace import bin_layout, search_bytes
from .marginal import ScoreWorkspace, score_solutions, uniform_intervals
from .panel import (
    BinAssignments,
    FixedKSolution,
    deduplicate,
    log_haplotype_set_count,
    panel_key,
    solution_tie_mask,
    unique_rows,
)
from .parameters import BlockPartitionParameters, DiscoveryParameters
from .release import align_tied_rows, release_alleles
from .run import BlockEvidence, bin_reset, block_bin_reset, block_intervals, discover_block

__all__ = [
    "bin_reset",
    "block_bin_reset",
    "block_intervals",
    "prepare_workspace",
    "fit_panels",
    "search_bytes",
    "ScoreWorkspace",
    "uniform_intervals",
    "score_solutions",
    "align_tied_rows",
    "release_alleles",
    "deduplicate",
    "panel_key",
    "solution_tie_mask",
    "unique_rows",
    "log_haplotype_set_count",
    "FixedKSolution",
    "BinAssignments",
    "BlockQuanta",
    "BlockPartitionParameters",
    "DiscoveryParameters",
    "bin_layout",
    "BlockEvidence",
    "discover_block",
    "site_information",
    "partition_blocks",
    "hmm_bin_layout",
    "chunk_layout",
    "edge_penalties",
]
