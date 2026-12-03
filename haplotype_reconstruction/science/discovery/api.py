"""Expose the discovery science that local selection and the observation pilot reuse.

Owns only the declared selection-to-discovery and observation-to-discovery boundaries.
Method: docs/methods/discovery.md. The fitter retains ordered
workspace history; the panel score and allele release read the final membership.
This module must not schedule work, read records or introduce a second implementation.
"""

from ...core.ties import BlockQuanta
from .marginal import ScoreWorkspace, score_solutions, uniform_intervals
from .fixed_k.fit import fit_panels, prepare_workspace
from .fixed_k.workspace import bin_layout, search_bytes
from .panel import FixedKSolution, deduplicate, log_haplotype_set_count, panel_key, solution_tie_mask, unique_rows
from .parameters import DiscoveryParameters
from .release import release_alleles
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
    "release_alleles",
    "deduplicate",
    "panel_key",
    "solution_tie_mask",
    "unique_rows",
    "log_haplotype_set_count",
    "FixedKSolution",
    "BlockQuanta",
    "DiscoveryParameters",
    "bin_layout",
    "BlockEvidence",
    "discover_block",
]
