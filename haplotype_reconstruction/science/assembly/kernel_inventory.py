"""Register assembly's lazy numerical entry points before engine warm-up.

Imports create kernel declarations only: no compilation, cache directories or
scientific work. The stage preload and ordinary application use this same static
closure, so a bounded replay does not silently omit join or polish kernels.
The engine owns parallel compilation, cache publication and admission.
"""

from ..shared import calibration
from . import alternatives, evidence, exchange, orders, pairs, prepared, site_viterbi
from .alleles import cavity, gap_refit, polynomials, site_posterior
from .count_rule import criterion, founder_gate, interval
from .hierarchy import batch as hierarchy_batch
from .hierarchy import batches as hierarchy_batches
from .join import beam as join_beam
from .join import certify, emissions, objective, pair_segments, proposals, splice
from .linker import emissions as linker_emissions
from .linker import kernels as linker_kernels
from .linker import proxies as linker_proxies
from .linker import scan as linker_scan
from .refinement import (
    acceptance,
    beam,
    checkpoints,
    component_workspace,
    count,
    gains,
    guard,
    messages,
    polish_cache,
    seeded_search,
    window,
)
from .refinement import objective as refinement_objective
from .refinement import proposals as refinement_proposals

# The module objects make the imported registration closure explicit and keep
# static code identities and runtime preload inventories on the same boundary.
MODULES = (
    alternatives,
    evidence,
    orders,
    pairs,
    prepared,
    site_viterbi,
    exchange,
    cavity,
    gap_refit,
    polynomials,
    site_posterior,
    criterion,
    founder_gate,
    interval,
    hierarchy_batch,
    hierarchy_batches,
    join_beam,
    certify,
    emissions,
    objective,
    pair_segments,
    proposals,
    splice,
    linker_emissions,
    linker_kernels,
    linker_proxies,
    linker_scan,
    acceptance,
    beam,
    checkpoints,
    component_workspace,
    count,
    gains,
    guard,
    messages,
    refinement_objective,
    polish_cache,
    refinement_proposals,
    seeded_search,
    window,
    calibration,
)

__all__ = ["MODULES"]
