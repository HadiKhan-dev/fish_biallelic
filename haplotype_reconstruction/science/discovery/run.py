"""Build one discovery block from its founder-view evidence in memory."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ...contracts.evidence import ContigEvidence
from ...contracts.likelihoods import LikelihoodSlice, gather_likelihoods, slice_likelihoods
from ...contracts.observations import PairArray, gather_observed, slice_observed
from ...contracts.roles import record_field
from ...core.concurrency import ThreadSource
from ...core.errors import InvariantError
from ...core.progress import Progress
from ..shared.copying import reset_probability, typical_bin_gap
from ..shared.observation import background_likelihoods, mix_likelihoods
from ...core.ties import inverse_permutation, run_sample_order
from .diagnostics import BlockDiagnostics
from .panel import FixedKSolution, restricted
from .presentation import block_presentation
from .parameters import DiscoveryParameters
from .release import DiscoveredBlock, materialise
from .fixed_k.workspace import bin_layout
from .search import BlockSearch, _search


@dataclass(frozen=True)
class BlockEvidence:
    """The founder-view evidence of one discovery block.

    block, site_start: block index and its first contig site; positions: int64[L];
    kept: bool[L] discovery sites; likelihoods: float64[N, L, 3] normalised GLs (zero depth
    exactly 1/3); observed: bool[N, L] positive depth (False for excluded samples);
    cohort: float32[N, L, 2] the cells' leave-one-out cohort homozygote shares (q0, q2)
    (science.shared.cohort), used by the outlier and unexplained-copy laws, or None.
    sample_ids: the samples' names: the search runs in the run's canonical
    sample order (core.ties.run_sample_order), so its result does not depend on the input order.
    None means the evidence is already in canonical order.
    search_alleles_reversed: the contig's supplied allele coding (stages.evidence); discovery uses it only at a site
    where no cell distinguishes the two alleles, every other site being coded by the block's own evidence
    (presentation.block_presentation).
    """

    block: int = record_field("obs", axes=(), units="block", dtype="int")
    site_start: int = record_field("obs", axes=(), units="site", dtype="int")
    positions: np.ndarray = record_field("obs", axes=("L",), units="bp", dtype="int64")
    kept: np.ndarray = record_field("obs", axes=("L",), units="flag", dtype="bool")
    likelihoods: np.ndarray | LikelihoodSlice = record_field(
        "evidence", axes=("N", "L", "3"), units="probability", dtype="float64"
    )
    observed: np.ndarray | PairArray = record_field("obs", axes=("N", "L"), units="flag", dtype="bool")
    sample_ids: tuple[str, ...] | None = record_field(
        "obs", axes=("N",), units="identity", dtype="tuple[str]|None", default=None
    )
    cohort: np.ndarray | None = record_field(
        "state", axes=("N", "L", "2"), units="probability", dtype="float32", default=None
    )

    search_alleles_reversed: bool = record_field("obs", units="1", dtype="bool", default=False)

    @property
    def informative(self) -> bool:
        """At least one discovery site is observed in at least one sample."""
        return bool(self.kept.any() and self.observed[:, self.kept].any())


def block_evidence(
    evidence: ContigEvidence, block: int, span: tuple[int, int] | slice
) -> BlockEvidence:
    """Views (no copies) of ``evidence`` (a founder-view ``ContigEvidence``) on one block span ``(start, stop)``."""
    if isinstance(span, slice):
        start, stop, step = span.indices(evidence.n_sites)
        if step != 1:
            raise ValueError(f"block_evidence span slice must have step 1; got {span}")
    else:
        start, stop = (int(value) for value in span)
    return BlockEvidence(
        block=int(block),
        site_start=start,
        positions=evidence.positions[start:stop],
        kept=evidence.discovery_sites[start:stop],
        likelihoods=slice_likelihoods(evidence.likelihoods, start, stop),
        observed=slice_observed(evidence.observed, start, stop),
        sample_ids=tuple(evidence.sample_ids),
        search_alleles_reversed=evidence.search_alleles_reversed,
        cohort=None if evidence.loo_frequencies is None else evidence.loo_frequencies[:, start:stop],
    )


def _sample_subset(solution: FixedKSolution, index: np.ndarray) -> FixedKSolution:
    """Permute per-sample state back to input order while preserving the fitted NLL."""
    return replace(restricted(solution, index), nll=solution.nll)


def bin_reset(morgans, config: DiscoveryParameters) -> float:
    """The copying process's reset probability between adjacent switching bins of one block (docs/methods/
    genetic_map.md#cp01): rho = 1 - exp(-COPYING_RATE x d), d the median map distance between the centres of adjacent
    bins, in the bins the fixed-K model uses (fixed_k.workspace.bin_layout).

    morgans: float64[L] ascending map coordinates (Morgans, any origin) of the block's discovery sites."""
    width, _ = bin_layout(len(morgans), int(config.model.pattern_chunk_sites))
    return reset_probability(typical_bin_gap([morgans], width))


def block_bin_reset(evidence: BlockEvidence, config: DiscoveryParameters, genetic_map) -> float:
    """bin_reset of one block's discovery sites on the contig's working map (a ChromosomeGeneticMap)."""
    sites = np.asarray(evidence.positions, dtype=np.int64)[np.asarray(evidence.kept, dtype=np.bool_)]
    return bin_reset(genetic_map.cumulative_morgans(sites), config)


def block_intervals(evidence: BlockEvidence, genetic_map) -> np.ndarray:
    """float64[L - 1]: the working map's distances (Morgans) between adjacent discovery sites of one block, the
    copying model's redraw intervals for the panel score (marginal.py)."""
    sites = np.asarray(evidence.positions, dtype=np.int64)[np.asarray(evidence.kept, dtype=np.bool_)]
    return np.ascontiguousarray(np.diff(genetic_map.cumulative_morgans(sites)), dtype=np.float64)


def _sanitise_observed(likelihoods: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Treat observed cells with zero-sum, negative, or non-finite GLs as unobserved (A39-06)."""
    obs = np.ascontiguousarray(observed, dtype=np.bool_)
    gl = np.array(likelihoods, dtype=np.float64, order="C", copy=True)
    valid = np.isfinite(gl).all(axis=2) & (gl.min(axis=2) >= 0.0) & (gl.sum(axis=2) > 0.0)
    if (obs & ~valid).any():
        obs = np.ascontiguousarray(obs & valid, dtype=np.bool_)
    gl[~obs] = 1.0 / 3.0
    return gl, obs


def search_block(
    likelihoods: np.ndarray,
    observed: np.ndarray,
    config: DiscoveryParameters,
    *,
    bin_reset: float,
    intervals: np.ndarray | None = None,
    cohort: np.ndarray | None = None,
    sample_ids: tuple[str, ...] | None = None,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
    diagnostics: BlockDiagnostics | None = None,
    threads: ThreadSource = 1,
    map_work=map,
    progress: Progress | None = None,
) -> BlockSearch:
    """Search neutralised float64[N,L,3] evidence in the explicit canonical sample order.
    ``cohort``: float[N, L, 2] the cells' leave-one-out cohort homozygote shares in the likelihoods' allele frame, the
    unexplained copy's law (science.shared.misfit); None = the uniform allele law.

    Input arrays are unchanged. Per-sample solution fields return in input order;
    NLL retains the canonical-order calculation. Mismatched sample names are an
    invariant failure. Convention changes content ordering, never usage schedules.
    ``bin_reset``: the copying process's reset probability between adjacent switching bins (block_bin_reset).
    ``intervals``: float64[L - 1] Morgans between adjacent sites, the panel score's copying model (block_intervals;
    None: evenly spaced at the bin gap).
    """
    likelihood, observed = _sanitise_observed(likelihoods, observed)
    order = None
    if sample_ids is not None:
        if len(sample_ids) != likelihood.shape[0]:
            raise InvariantError("sample_ids must name every sample of the block")
        order = run_sample_order(sample_ids, reverse=reverse)
        if np.array_equal(order, np.arange(len(order))):
            order = None
    if order is not None:
        likelihood = np.ascontiguousarray(likelihood[order])
        observed = np.ascontiguousarray(observed[order])
        cohort = None if cohort is None else np.ascontiguousarray(np.asarray(cohort)[order])
    result = _search(
        likelihood,
        observed,
        config,
        bin_reset=bin_reset,
        intervals=intervals,
        cohort=cohort,
        reverse=reverse,
        keep=keep,
        diagnostics=diagnostics,
        threads=threads,
        map_work=map_work,
        progress=progress,
    )
    if order is None or result.selected is None:
        return result
    inverse = inverse_permutation(order)
    return BlockSearch(
        selected=_sample_subset(result.selected, inverse),
        summary=result.summary,
        alternatives=tuple(_sample_subset(panel, inverse) for panel in result.alternatives),
    )


def discover_block(
    evidence: BlockEvidence,
    config: DiscoveryParameters,
    *,
    outlier_rate: float,
    bin_reset: float,
    intervals: np.ndarray | None = None,
    allele_misread: float = 0.0,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
    diagnostics: BlockDiagnostics | None = None,
    threads: ThreadSource = 1,
    map_work=map,
    progress: Progress | None = None,
) -> DiscoveredBlock | None:
    """Search one founder-view block and release alleles; None means uninformative.

    The input is unchanged. Returned arrays belong to this result. Configuration,
    thread team and convention are explicit; no resources or clocks are consulted.
    The block is searched and released on its canonical presentation (presentation.py) and returned in the input's
    allele coding and site order: exchanging REF and ALT at any subset of sites complements the returned alleles at
    those sites, mirroring the block (sites, and ``intervals``, reversed) mirrors them, and neither changes the
    founder count, the founder row order, the paths or the ambiguity flags.
    ``map_work`` is ordered, with one native thread per concurrently scored candidate. ``progress``: the block's
    partial-progress capability (core.progress): its search snapshots its state at expansion boundaries
    (search.SearchState.run) and a resumed block continues from the saved one.
    ``outlier_rate``: the run's genotype outlier rate before the calibration barrier (``outlier_rate_blocks``); the
    search and the release score every genotype law against the block's mixed likelihoods (science.shared.observation),
    so a discordant cell costs at most about -log(eps B). 0 scores the likelihoods themselves. The likelihoods are
    read at face value (no evidence scale: the owner's decision of 16 November 2026, docs/methods/observation.md).
    ``bin_reset``: the copying process's reset probability between adjacent switching bins of this block
    (block_bin_reset); a sample's change of diploid state between bins costs the copying process's cost at it.
    ``intervals``: float64[L - 1] Morgans between the block's adjacent discovery sites (block_intervals), the panel
    score's copying model; None: evenly spaced at the bin gap.
    """
    kept = np.asarray(evidence.kept, dtype=np.bool_)
    if not kept.any():
        return None
    kept_idx = np.flatnonzero(kept)
    observed_kept = gather_observed(evidence.observed, kept_idx)
    if not observed_kept.any():
        return None
    likelihoods_kept = gather_likelihoods(evidence.likelihoods, kept_idx)
    likelihoods_kept, observed_kept = _sanitise_observed(likelihoods_kept, observed_kept)
    if not observed_kept.any():
        return None
    cohort_kept = None if evidence.cohort is None else np.ascontiguousarray(evidence.cohort[:, kept_idx], dtype=np.float64)
    # The search and the release run on the block's canonical presentation (presentation.py): every site coded with
    # its cohort-major allele as 0 and the sites read in the canonical direction, so no key, order, seed family or
    # default of the search reads which allele the input calls REF or in which direction the contig is written.
    # The presentation is taken from the likelihoods at face value and applied before the outlier mixing: every
    # labelling and direction of the same evidence then gives the search bit-identical arrays.
    presentation = block_presentation(
        likelihoods_kept,
        observed_kept,
        sample_ids=evidence.sample_ids,
        supplied_exchange=evidence.search_alleles_reversed,
        intervals=intervals,
        cohort=cohort_kept,
        reverse=reverse,
        keep=keep,
    )
    likelihoods_kept, observed_kept, cohort_kept, intervals = presentation.present(
        likelihoods_kept, observed_kept, cohort_kept, intervals
    )
    if outlier_rate > 0.0 or allele_misread > 0.0:
        if cohort_kept is None:
            raise InvariantError("a block scored with outliers needs its sites' cohort genotype frequencies")
        likelihoods_kept = mix_likelihoods(
            likelihoods_kept,
            background_likelihoods(likelihoods_kept, cohort_kept),
            outlier_rate,
            allele_misread,
        )
    result = search_block(
        likelihoods_kept,
        observed_kept,
        config,
        bin_reset=bin_reset,
        intervals=intervals,
        cohort=cohort_kept,
        sample_ids=evidence.sample_ids,
        reverse=reverse,
        keep=keep,
        diagnostics=diagnostics,
        threads=threads,
        map_work=map_work,
        progress=progress,
    )
    product = materialise(
        evidence.block,
        evidence.site_start,
        presentation.sites(evidence.positions),
        presentation.sites(kept),
        likelihoods_kept,
        observed_kept,
        result,
        config,
        diagnostics,
        cohort_kept,
        kept_only=True,
    )
    return presentation.restore(product, evidence.positions, kept)


__all__ = [
    "BlockEvidence", "bin_reset", "block_bin_reset", "block_evidence", "block_intervals", "discover_block", "search_block"
]
