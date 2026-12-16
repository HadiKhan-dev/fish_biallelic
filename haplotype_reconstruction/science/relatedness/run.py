"""Build bound-order family terms and fit the full-sib partition.

Owns family entries. No storage or runtime policy.
Method: docs/methods/relatedness.md.
The site axis and every reduction follow the supplied contig order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.likelihoods import CodedLikelihoods, gather_likelihoods
from ...contracts.observations import PairArray
from ...contracts.relatedness import RelatednessFamilies, SourceStructure
from ...core.concurrency import ThreadSource
from ...core.errors import InputError
from ..shared.material import partition_coordinates
from ..shared.observation import background_likelihoods, mix_likelihoods
from ..shared.symmetry import ceil_snap as _ceil_snap
from ..shared.symmetry import symmetric_stride
from . import parameters as _rel_params
from .ancestry import (
    CONFIGURATIONS,
    PACKED_PAIR_COUNT,
    CompositionAccumulator,
    LazyAncestryChild,
    LazyAncestryPosterior,
    apply_contig_into,
    apply_sources,
    class_shares,
    fit_sources,
    source_warnings,
)
from .family_kernels import spaced_sites_kernel
from .parameters import FamilyParameters
from .search import FamilyFit, fit
from .terms import family_terms, scaled_likelihoods

_DEFAULT_FAMILY = FamilyParameters()

__all__ = [
    "ContigTerms",
    "FamilyTerms",
    "spaced_sites",
    "symmetric_stride",
    "cap_coldspot_plateaus",
    "select_family_sites",
    "contig_terms",
    "concatenate_terms",
    "combine_with_sources",
    "with_sources",
    "fit_families",
    "RelatednessFamilies",
    "publish_families",
]


class Evidence(Protocol):
    """The observed evidence fields consumed by the family model."""

    @property
    def sample_ids(self) -> tuple[str, ...]: ...

    @property
    def positions(self) -> np.ndarray: ...

    @property
    def likelihoods(self) -> np.ndarray | CodedLikelihoods: ...

    @property
    def observed(self) -> np.ndarray | PairArray: ...

    @property
    def cohort_frequencies(self) -> np.ndarray | None: ...

    @property
    def loo_frequencies(self) -> Any: ...

    @property
    def read_sharing_range(self) -> int: ...

    @property
    def read_sharing_status(self) -> str: ...

    @property
    def read_sharing_reach(self) -> int: ...


@dataclass(frozen=True)
class ContigTerms:
    """One contig's float64 child/parent terms and its family sites' working-map coordinates (Morgans,
    nondecreasing: the configured map, or the configured rate where it applies); the family sites' bp positions
    (float64[M]), float32 scaled genotype likelihoods (unobserved cells 1) and observation mask feed the rate
    estimate (rl20)."""

    child: np.ndarray
    log_prior: np.ndarray
    log_posterior: np.ndarray
    coordinates: np.ndarray
    positions: np.ndarray | None = None
    scaled: np.ndarray | None = None
    observed: np.ndarray | None = None
    # rl21, two source populations only (ancestry.apply_sources): the classes' log genotype laws [K, M, 3], their
    # log laws over the parental configurations [K, M, G], the child terms over configuration pairs [N, M, G x G]
    # and each sample's log configuration posterior [N, M, G]
    class_prior: np.ndarray | None = None
    ancestry_prior: np.ndarray | None = None
    ancestry_child: np.ndarray | LazyAncestryChild | None = None
    ancestry_posterior: np.ndarray | LazyAncestryPosterior | None = None
    ancestry_emission: np.ndarray | None = None  # [N, M, 3]: each ancestry state's probability of the reads
    # B3's record (ADVICE2 17.3): the evidence's read-sharing status and the reach (bp) of the curve its consumers read
    read_sharing_status: str = ""
    read_sharing_reach_bp: int = 0


@dataclass(frozen=True)
class FamilyTerms:
    """Family input arrays on the bound concatenated site axis; all inputs read-only. ``ranges``: the support
    units' site ranges, ``weights`` their working Morgans (DESIGN_417 D5). Positions (bp), float32 scaled
    likelihoods and the observation mask serve only the rate estimate (rl20). ``class_prior`` (rl21, two source
    populations only): the ancestry classes' log genotype laws float64 [K, M, 3]; ``ancestry_prior`` [K, M, G],
    ``ancestry_child`` [N, M, G x G] and ``ancestry_posterior`` [N, M, G] are the family fit's terms over the
    parental configurations (ancestry.CONFIGURATIONS), and ``log_posterior`` is the genotype marginal of the
    configuration posterior. ``child`` stays the genotype-level child terms (the rate estimate reads them)."""

    sample_ids: tuple[str, ...]
    contigs: tuple[str, ...]
    child: np.ndarray
    log_prior: np.ndarray
    log_posterior: np.ndarray
    ranges: tuple[tuple[int, int], ...]
    chromosome_sites: tuple[int, ...]
    weights: tuple[float, ...] = ()
    positions: np.ndarray | None = None
    scaled: np.ndarray | None = None
    observed: np.ndarray | None = None
    class_prior: np.ndarray | None = None
    ancestry_prior: np.ndarray | None = None
    ancestry_child: np.ndarray | LazyAncestryChild | None = None
    ancestry_posterior: np.ndarray | LazyAncestryPosterior | None = None
    # rl21: (log-likelihood ratios [1 + U, N, T, T] of each sample's ancestry along the map under parents of
    # transmitted shares (a, b) against its own chain, over the genome (row 0) and each support unit; the classes'
    # share index [K]; the samples' [N]): ancestry.composition
    ancestry_composition: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


def spaced_sites(sites: np.ndarray, positions: np.ndarray, reach_bp: int) -> np.ndarray:
    """``sites`` (ascending indices) thinned to pairwise distance >= ``reach_bp`` by chromosome-mirror-symmetric
    two-sided inward peeling inside each ``>= reach_bp``-separated cluster."""
    n = len(sites)
    if reach_bp <= 0 or n < 2:
        return sites
    sites_ro = np.ascontiguousarray(sites, dtype=np.int64)
    if sites_ro.flags.writeable:
        sites_ro = sites_ro.view()
        sites_ro.setflags(write=False)
    pos_ro = np.ascontiguousarray(positions[sites_ro], dtype=np.int64)
    if pos_ro.flags.writeable:
        pos_ro = pos_ro.view()
        pos_ro.setflags(write=False)
    return spaced_sites_kernel(sites_ro, pos_ro, int(reach_bp))


def cap_coldspot_plateaus(sites: np.ndarray, coordinates: np.ndarray, cap: int) -> np.ndarray:
    """Cap every contiguous zero-Morgan plateau (``ΔM == 0``, length >= 2) in ``coordinates`` to at most ``cap`` sites symmetrically."""
    n = len(sites)
    if n < 2 or (cap > 0 and n <= cap):
        return sites
    diffs = np.diff(coordinates)
    if np.all(diffs > 0.0):
        return sites
    breaks = np.flatnonzero(diffs > 0.0) + 1
    starts = np.concatenate(([0], breaks))
    stops = np.concatenate((breaks, [n]))
    lengths = stops - starts
    oversized = np.flatnonzero((lengths >= 2) & (lengths > cap))
    if len(oversized) == 0:
        return sites
    chunks: list[np.ndarray] = []
    cursor = 0
    for idx in oversized.tolist():
        s = int(starts[idx])
        e = int(stops[idx])
        if s > cursor:
            chunks.append(sites[cursor:s])
        if cap > 0:
            chunks.append(symmetric_stride(sites[s:e], cap))
        cursor = e
    if cursor < n:
        chunks.append(sites[cursor:n])
    return np.concatenate(chunks) if chunks else sites[:0]


def select_family_sites(
    keep: np.ndarray,
    positions: np.ndarray,
    genetic_map: ChromosomeGeneticMap,
    read_sharing_range: int,
    parameters: FamilyParameters = _DEFAULT_FAMILY,
) -> np.ndarray:
    """Select independent, map-budgeted family sites on one contig (rl03, B3).

    1. Physical independence first: enforce ``read_sharing_range`` across all gate-passing sites.
    2. Contiguous ``ΔM = 0`` plateau cap: on a contig with a supplied genetic map (``genetic_map.has_map``), cap
       every contiguous zero-Morgan plateau within the map's knot span ``[knots[0], knots[-1]]`` to at most
       ``coldspot_plateau_cap`` symmetrically spaced sites (unmapped zero-rate fallback tails are not map-file
       coldspots).
    3. Target budget: ``M_target = min(max_contig_sites, max(coldspot_plateau_cap, ceil(sites_per_morgan * L_M),
       map_free_floor))``, where ``L_M = genetic_map.interval_morgans(p_first, p_last)`` and ``map_free_floor =
       ceil(fallback_bp / map_free_bp_step)`` over the physical span measured by the fallback rate (all of a map-free
       contig, any tail outside a partial map's knots, and 0 inside a map's knots), snapping sub-``1e-12`` floating
       overshoot before ``ceil`` for exact chromosome-mirror symmetry.
    4. Symmetric thinning: keep all surviving sites when ``E <= M_target``, else thin via ``symmetric_stride``.
    """
    candidates = np.flatnonzero(keep)
    if len(candidates) == 0:
        return candidates
    indep = spaced_sites(candidates, positions, int(read_sharing_range))
    if len(indep) == 0:
        return indep
    cap = int(parameters.coldspot_plateau_cap)
    if genetic_map.has_map and len(indep) >= 2 and (cap <= 0 or len(indep) > cap):
        pos_indep = np.asarray(positions[indep], dtype=np.float64)
        knots = genetic_map.positions_bp
        lo = int(np.searchsorted(pos_indep, knots[0], side="left"))
        hi = int(np.searchsorted(pos_indep, knots[-1], side="right"))
        if hi - lo >= 2 and (cap <= 0 or (hi - lo) > cap):
            mid_coords = np.asarray(genetic_map.cumulative_morgans(pos_indep[lo:hi]), dtype=np.float64).reshape(-1)
            capped_mid = cap_coldspot_plateaus(indep[lo:hi], mid_coords, cap)
            if len(capped_mid) != hi - lo:
                if lo == 0 and hi == len(indep):
                    indep = capped_mid
                else:
                    indep = np.concatenate((indep[:lo], capped_mid, indep[hi:]))
        if len(indep) == 0:
            return indep
    if len(indep) >= 2:
        first_bp = float(positions[indep[0]])
        last_bp = float(positions[indep[-1]])
        span_morgans = float(genetic_map.interval_morgans(first_bp, last_bp))
        fallback_bp = float(genetic_map.fallback_bp(first_bp, last_bp))
    else:
        span_morgans = 0.0
        fallback_bp = 0.0
    m_morgan = _ceil_snap(float(parameters.sites_per_morgan) * span_morgans) if span_morgans > 0.0 else 0
    m_mapfree = (
        _ceil_snap(fallback_bp / float(parameters.map_free_bp_step))
        if (fallback_bp > 0.0 and parameters.map_free_bp_step > 0.0)
        else 0
    )
    target = min(int(parameters.max_contig_sites), max(cap, m_morgan, m_mapfree))
    if len(indep) <= target:
        return indep
    # Snap odd proper target on even-length indep to even so symmetric_stride is exact under mirroring (A10-B11).
    if len(indep) % 2 == 0 and target % 2 == 1 and target >= 2:
        target -= 1
    return symmetric_stride(indep, target)


def contig_terms(
    evidence: Evidence,
    genetic_map: ChromosomeGeneticMap,
    family_parameters: FamilyParameters,
    *,
    outlier_rate: float,
    allele_misread: float = 0.0,
) -> ContigTerms:
    """Return C[N,M,9], logpi[M,3], logpost[N,M,3] and the family sites' working-map coordinates; mutate nothing.

    The model's allele-1 frequency is that of its cohort genotype frequencies q in the contig's search coding,
    p = q1 / 2 + q2: the EM's pseudo-counts keep it inside (0, 1), so no clip is needed. A latent parent's genotype
    prior stays Hardy-Weinberg at p (a genetic prior, distinct from the observation model's outlier law q, which has no
    Hardy-Weinberg assumption). The family sites' likelihoods
    are the mixed likelihoods of the observation model at ``outlier_rate`` (the run's rate before the calibration
    barrier, science.shared.observation): every transmission law of a child term scores (1 - eps) P + eps B."""
    gl, observed, positions = evidence.likelihoods, evidence.observed, evidence.positions
    if not len(positions):
        n = len(evidence.sample_ids)
        return ContigTerms(
            np.empty((n, 0, 9)), np.empty((0, 3)), np.empty((n, 0, 3)), np.empty(0), np.empty(0),
            np.empty((n, 0, 3), dtype=np.float32), np.empty((n, 0), dtype=np.bool_),
        )
    cohort = evidence.cohort_frequencies
    if cohort is None or evidence.loo_frequencies is None:
        raise InputError("relatedness needs the evidence's cohort genotype frequencies")
    # Use the contig's canonical nucleotide coding before ranking child terms
    # and drawing any two-source frequency starts. The REF/ALT swap changes
    # the input channel order and this reflection together.
    reflect = getattr(evidence, "search_alleles_reversed", False)
    if reflect:
        cohort = cohort[:, ::-1]
    p = 0.5 * cohort[:, 1] + cohort[:, 2]
    keep = (np.minimum(p, 1 - p) >= family_parameters.minor_allele_frequency) & (
        observed.mean(axis=0) >= family_parameters.minimum_observed
    )
    # B3 site selection (rl03): enforce the resolved read-sharing range across all gate-passing sites first, cap
    # contiguous zero-Morgan plateaus on mapped contigs, then apply the Morgan / map-free symmetric thinning budget.
    # An unresolved range arrives as 0 so spacing is a no-op and the symmetric budget acts alone.
    sites = select_family_sites(keep, positions, genetic_map, int(evidence.read_sharing_range), family_parameters)
    site_likelihoods = gather_likelihoods(gl, sites)
    background = background_likelihoods(site_likelihoods, evidence.loo_frequencies[:, sites])
    if reflect:
        site_likelihoods = site_likelihoods[..., ::-1]
    site_likelihoods = mix_likelihoods(site_likelihoods, background, outlier_rate, allele_misread)
    site_observed = np.asarray(observed[:, sites], dtype=np.bool_)
    child, prior, post = family_terms(site_likelihoods, site_observed, p[sites], family_parameters)
    site_positions = np.asarray(positions[sites], dtype=np.float64)
    coordinates = np.asarray(genetic_map.cumulative_morgans(site_positions), dtype=np.float64).reshape(-1)
    scaled = scaled_likelihoods(site_likelihoods, site_observed, family_parameters).astype(np.float32)
    return ContigTerms(child, prior, post, coordinates, site_positions, scaled, site_observed,
                       read_sharing_status=str(evidence.read_sharing_status),
                       read_sharing_reach_bp=int(evidence.read_sharing_reach))


def support_axis(
    terms: tuple[ContigTerms, ...], unit_morgans: float, tail_morgans: float
) -> tuple[tuple[tuple[int, int], ...], tuple[float, ...]]:
    """Support units of the pooled family-site axis (DESIGN_417 D5, RELCAL 1.1): each contig's first family site at
    the running offset (no gap between contigs, configured order), partitioned symmetrically across ``unit_count``
    equal-length buckets via ``partition_coordinates`` (``split_symmetric_distances``; a final piece shorter than
    ``tail_morgans`` joins the one before it); empty buckets omitted. Returns each unit's site range on the
    concatenated axis and its telescoping midpoint-cut working Morgans (bounded by midpoints between adjacent
    occupied units and the axis endpoints); a degenerate axis of 0 Morgans is one unit of weight 1."""
    parts, offset = [], 0.0
    for value in terms:
        if not len(value.coordinates):
            continue
        parts.append(offset + (value.coordinates - value.coordinates[0]))
        offset += float(value.coordinates[-1] - value.coordinates[0])
    if not parts:
        return (), ()
    coordinates = np.concatenate(parts)
    _, units = partition_coordinates(coordinates, unit_morgans, tail_morgans)
    ranges = tuple((first, stop) for first, stop, _, _ in units)
    weights = tuple(morgans for _, _, morgans, _ in units)
    if sum(weights) <= 0:
        return ((0, len(coordinates)),), (1.0,)
    return ranges, weights


def concatenate_terms(
    sample_ids: tuple[str, ...], contigs: tuple[str, ...], terms,
    parameters: FamilyParameters = _DEFAULT_FAMILY, sources=None, *, consume: bool = False,
) -> FamilyTerms:
    """Concatenate float64 family terms in supplied contig order with the pooled Morgan-weighted support units.

    Preallocates each combined buffer once and copies contig-by-contig; when ``consume=True`` (and ``terms`` is a
    mutable list), releases each contig's ``ContigTerms`` immediately after copying to avoid holding both per-contig
    and concatenated copies simultaneously.
    """
    if len(contigs) != len(terms):
        raise InputError("relatedness contigs and term batches must have equal lengths")
    if not terms:
        raise InputError("relatedness requires at least one bound contig")
    chromosome_sites = tuple(int(value.child.shape[1]) for value in terms)
    total_sites = sum(chromosome_sites)
    n_samples = int(terms[0].child.shape[0])
    ranges, weights = support_axis(terms, parameters.support_unit_morgans, parameters.support_tail_morgans)
    rated = all(t.positions is not None and t.scaled is not None and t.observed is not None for t in terms)
    classed = all(t.class_prior is not None for t in terms)
    has_emission = classed and all(t.ancestry_emission is not None for t in terms)

    child = np.empty((n_samples, total_sites, terms[0].child.shape[2]), dtype=terms[0].child.dtype)
    log_prior = np.empty((total_sites, terms[0].log_prior.shape[1]), dtype=terms[0].log_prior.dtype)
    log_posterior = np.empty(
        (n_samples, total_sites, terms[0].log_posterior.shape[2]), dtype=terms[0].log_posterior.dtype
    )
    positions = np.empty(total_sites, dtype=terms[0].positions.dtype) if rated else None
    scaled = (
        np.empty((n_samples, total_sites, terms[0].scaled.shape[2]), dtype=terms[0].scaled.dtype)
        if rated
        else None
    )
    observed = np.empty((n_samples, total_sites), dtype=terms[0].observed.dtype) if rated else None

    lazy_child = classed and all(getattr(t.ancestry_child, "is_lazy_ancestry", False) for t in terms)
    lazy_post = classed and all(getattr(t.ancestry_posterior, "is_lazy_ancestry", False) for t in terms)
    ancestry_states = None
    conf_diag = None
    lazy_scaled = None
    lazy_observed = None
    if classed:
        n_classes = int(terms[0].class_prior.shape[0])
        n_configs = int(terms[0].ancestry_prior.shape[2])
        child_width = int(terms[0].ancestry_child.shape[2])
        class_prior = np.empty((n_classes, total_sites, 3), dtype=terms[0].class_prior.dtype)
        ancestry_prior = np.empty((n_classes, total_sites, n_configs), dtype=terms[0].ancestry_prior.dtype)
        if lazy_child or lazy_post:
            ancestry_states = np.empty((n_samples, total_sites, 3), dtype=np.float64)
            if not rated:
                ref_lazy = terms[0].ancestry_child if lazy_child else terms[0].ancestry_posterior
                lazy_scaled = np.empty((n_samples, total_sites, 3), dtype=ref_lazy.scaled.dtype)
                if lazy_child:
                    lazy_observed = np.empty((n_samples, total_sites), dtype=np.bool_)
        ancestry_child = (
            None if lazy_child else np.empty((n_samples, total_sites, child_width), dtype=terms[0].ancestry_child.dtype)
        )
        if lazy_post:
            conf_diag = np.empty((total_sites, n_configs), dtype=np.float64)
            ancestry_posterior = None
        else:
            ancestry_posterior = np.empty(
                (n_samples, total_sites, n_configs), dtype=terms[0].ancestry_posterior.dtype
            )
    else:
        class_prior = ancestry_prior = ancestry_child = ancestry_posterior = None

    comp_acc = None
    if has_emission:
        if sources is None:
            raise InputError("terms with ancestry classes need their fitted source model")
        comp_acc = CompositionAccumulator(
            n_samples, [(0, total_sites), *ranges], sources.sample_shares, sources.shares,
            sources.classes, float(parameters.source_switch_rate),
        )

    child_meta = (
        (float(terms[0].ancestry_child.error), float(terms[0].ancestry_child.floor), bool(terms[0].ancestry_child.packed))
        if lazy_child
        else None
    )
    post_floor = float(terms[0].ancestry_posterior.floor) if lazy_post else None

    lo = 0
    for idx in range(len(terms)):
        t = terms[idx]
        m = chromosome_sites[idx]
        hi = lo + m
        if m:
            child[:, lo:hi] = t.child
            log_prior[lo:hi] = t.log_prior
            log_posterior[:, lo:hi] = t.log_posterior
            if rated:
                positions[lo:hi] = t.positions
                scaled[:, lo:hi] = t.scaled
                observed[:, lo:hi] = t.observed
            if classed:
                class_prior[:, lo:hi] = t.class_prior
                ancestry_prior[:, lo:hi] = t.ancestry_prior
                if lazy_child:
                    assert ancestry_states is not None
                    ancestry_states[:, lo:hi] = t.ancestry_child.states
                    if not rated:
                        assert lazy_scaled is not None and lazy_observed is not None
                        lazy_scaled[:, lo:hi] = t.ancestry_child.scaled
                        lazy_observed[:, lo:hi] = t.ancestry_child.observed
                else:
                    assert ancestry_child is not None
                    ancestry_child[:, lo:hi] = t.ancestry_child
                if lazy_post:
                    assert ancestry_states is not None and conf_diag is not None
                    if not lazy_child:
                        ancestry_states[:, lo:hi] = t.ancestry_posterior.states
                        if not rated:
                            assert lazy_scaled is not None
                            lazy_scaled[:, lo:hi] = t.ancestry_posterior.scaled
                    conf_diag[lo:hi] = t.ancestry_posterior.conf_diag
                else:
                    assert ancestry_posterior is not None
                    ancestry_posterior[:, lo:hi] = t.ancestry_posterior
            if comp_acc is not None:
                comp_acc.add_contig(lo, np.ascontiguousarray(t.ancestry_emission, dtype=np.float64), t.coordinates)
        lo = hi
        if consume and isinstance(terms, list):
            terms[idx] = None

    if lazy_child:
        assert ancestry_states is not None and child_meta is not None
        sc_ref = scaled if rated else lazy_scaled
        ob_ref = observed if rated else lazy_observed
        assert sc_ref is not None and ob_ref is not None
        ancestry_child = LazyAncestryChild(sc_ref, ancestry_states, ob_ref, child_meta[0], child_meta[1], packed=child_meta[2])
    if lazy_post:
        assert ancestry_states is not None and conf_diag is not None and post_floor is not None
        sc_ref = scaled if rated else lazy_scaled
        assert sc_ref is not None
        ancestry_posterior = LazyAncestryPosterior(sc_ref, ancestry_states, conf_diag, post_floor)

    ancestry_comp = None if comp_acc is None else comp_acc.finalize()

    return FamilyTerms(
        sample_ids,
        contigs,
        child,
        log_prior,
        log_posterior,
        tuple(ranges),
        chromosome_sites,
        tuple(weights),
        # None: terms built for the family fit alone (no rate estimate)
        positions,
        scaled,
        observed,
        class_prior,
        ancestry_prior,
        ancestry_child,
        ancestry_posterior,
        ancestry_comp,
    )


def combine_with_sources(
    sample_ids: tuple[str, ...],
    contigs: tuple[str, ...],
    terms,
    parameters: FamilyParameters = _DEFAULT_FAMILY,
    *,
    consume: bool = False,
    packed: bool = True,
):
    """Build combined ``FamilyTerms`` and optional ``SourceModel`` without per-contig two-source duplication.

    With ``source_populations < 2`` this calls ``concatenate_terms(..., consume=consume)`` and returns ``None`` for
    the model. With ``source_populations >= 2`` it fits the source model on the compact per-contig scaled likelihoods,
    concatenates the 1-source arrays while incrementally freeing each contig when ``consume=True``, then populates the
    two-source buffers (with packed 55-entry symmetric ``ancestry_child`` by default) contig-by-contig directly into
    the combined arrays, avoiding allocating per-contig ``ancestry_child`` or doubling memory during concatenation.
    """
    if len(contigs) != len(terms):
        raise InputError("relatedness contigs and term batches must have equal lengths")
    if not terms:
        raise InputError("relatedness requires at least one bound contig")
    if parameters.source_populations < 2 or terms[0].child.shape[0] < 2:
        return concatenate_terms(sample_ids, contigs, terms, parameters, consume=consume), None
    if any(t.scaled is None or t.observed is None for t in terms):
        raise InputError("two source populations need the terms' scaled likelihoods and observation masks")

    model = fit_sources(terms, parameters)
    coords_per_contig = tuple(np.ascontiguousarray(t.coordinates, dtype=np.float64) for t in terms)
    chromosome_sites = tuple(int(t.child.shape[1]) for t in terms)
    total_sites = sum(chromosome_sites)
    n_samples = int(terms[0].child.shape[0])
    ranges, weights = support_axis(terms, parameters.support_unit_morgans, parameters.support_tail_morgans)

    child = np.empty((n_samples, total_sites, terms[0].child.shape[2]), dtype=terms[0].child.dtype)
    log_prior = np.empty((total_sites, terms[0].log_prior.shape[1]), dtype=terms[0].log_prior.dtype)
    log_posterior = np.empty((n_samples, total_sites, terms[0].log_posterior.shape[2]), dtype=np.float64)
    has_positions = all(t.positions is not None for t in terms)
    positions = np.empty(total_sites, dtype=terms[0].positions.dtype) if has_positions else None
    scaled = np.empty((n_samples, total_sites, terms[0].scaled.shape[2]), dtype=terms[0].scaled.dtype)
    observed = np.empty((n_samples, total_sites), dtype=np.bool_)

    lo = 0
    for idx in range(len(terms)):
        t = terms[idx]
        m = chromosome_sites[idx]
        hi = lo + m
        if m:
            child[:, lo:hi] = t.child
            log_prior[lo:hi] = t.log_prior
            log_posterior[:, lo:hi] = t.log_posterior
            if has_positions:
                positions[lo:hi] = t.positions
            scaled[:, lo:hi] = t.scaled
            observed[:, lo:hi] = t.observed
        lo = hi
        if consume and isinstance(terms, list):
            terms[idx] = None

    mix = class_shares(model.shares, model.classes)
    sample_shares = np.ascontiguousarray(model.sample_shares, dtype=np.float64)
    n_classes = len(mix)
    n_configs = len(CONFIGURATIONS)
    child_width = PACKED_PAIR_COUNT if packed else n_configs * n_configs

    class_prior = np.empty((n_classes, total_sites, 3), dtype=np.float64)
    ancestry_prior = np.empty((n_classes, total_sites, n_configs), dtype=np.float64)
    use_lazy = n_samples * total_sites * child_width * 8 > int(_rel_params.ANCESTRY_CHILD_CACHE_BYTES)
    if use_lazy:
        # Store only leave-one-out local states (24 B/cell) + conf_diag (80 B/site) and materialize packed/unpacked
        # ancestry_child (440–800 B/cell) and ancestry_posterior (80 B/cell) on demand in bounded site chunks.
        ancestry_states = np.empty((n_samples, total_sites, 3), dtype=np.float64)
        conf_diag = np.empty((total_sites, n_configs), dtype=np.float64)
        ancestry_child_buf = None
        ancestry_posterior_buf = None
    else:
        ancestry_states = None
        conf_diag = None
        ancestry_child_buf = np.empty((n_samples, total_sites, child_width), dtype=np.float64)
        ancestry_posterior_buf = np.empty((n_samples, total_sites, n_configs), dtype=np.float64)
    comp_acc = CompositionAccumulator(
        n_samples, [(0, total_sites), *ranges], sample_shares, model.shares,
        model.classes, float(parameters.source_switch_rate),
    )

    lo = 0
    for m, coords_c, freq_c in zip(chromosome_sites, coords_per_contig, model.frequencies, strict=True):
        hi = lo + m
        if m:
            apply_contig_into(
                scaled[:, lo:hi],
                observed[:, lo:hi],
                coords_c,
                freq_c,
                sample_shares,
                mix,
                parameters,
                lo=lo,
                log_posterior=log_posterior,
                class_prior=class_prior,
                ancestry_prior=ancestry_prior,
                ancestry_child=ancestry_child_buf,
                ancestry_posterior=ancestry_posterior_buf,
                ancestry_states=ancestry_states,
                conf_diag=conf_diag,
                composition_state=comp_acc,
                packed=packed,
            )
        lo = hi

    ancestry_comp = comp_acc.finalize()
    del comp_acc
    if use_lazy:
        assert ancestry_states is not None and conf_diag is not None
        ancestry_child: np.ndarray | LazyAncestryChild = LazyAncestryChild(
            scaled, ancestry_states, observed,
            float(parameters.source_state_error), float(parameters.term_floor), packed=packed,
        )
        ancestry_posterior: np.ndarray | LazyAncestryPosterior = LazyAncestryPosterior(
            scaled, ancestry_states, conf_diag, float(parameters.term_floor),
        )
    else:
        assert ancestry_child_buf is not None and ancestry_posterior_buf is not None
        ancestry_child = ancestry_child_buf
        ancestry_posterior = ancestry_posterior_buf

    return FamilyTerms(
        sample_ids,
        contigs,
        child,
        log_prior,
        log_posterior,
        tuple(ranges),
        chromosome_sites,
        tuple(weights),
        positions,
        scaled,
        observed,
        class_prior,
        ancestry_prior,
        ancestry_child,
        ancestry_posterior,
        ancestry_comp,
    ), model


def fit_families(
    terms: FamilyTerms, parameters: FamilyParameters = _DEFAULT_FAMILY, *, threads: ThreadSource = 1,
    sources=None,
) -> RelatednessFamilies:
    """Fit both bounded searches from input terms; no report selection or input mutation. ``threads`` is a
    fixed count or caller-owned live source, read at every batch/search/sweep boundary.
    A live source may refresh the ambient kernel team; values never depend on its size. ``sources``: the fitted
    ancestry model (ancestry.SourceModel) of terms that carry class laws (rl21), recorded with the families."""
    classed = terms.ancestry_prior is not None
    fitted = fit(
        terms.ancestry_child if classed else terms.child,
        terms.log_prior,
        terms.ancestry_posterior if classed else terms.log_posterior,
        terms.ranges,
        terms.weights,
        max_sweeps=parameters.max_sweeps,
        parameters=parameters,
        threads=threads,
        class_prior=terms.ancestry_prior,
        composition=terms.ancestry_composition,
    )

    return publish_families(terms, fitted, sources, parameters)


def with_sources(terms: tuple[ContigTerms, ...], parameters: FamilyParameters = _DEFAULT_FAMILY):
    """(terms, model): with ``source_populations`` = 2, the contigs' terms with the ancestry classes' laws and the
    class-aware sequenced-parent posteriors, and the fitted model (rl21); with 1, the terms themselves and None (no
    fit runs)."""
    if parameters.source_populations < 2 or not terms or terms[0].child.shape[0] < 2:
        return terms, None
    if any(t.scaled is None or t.observed is None for t in terms):
        raise InputError("two source populations need the terms' scaled likelihoods and observation masks")
    model = fit_sources(terms, parameters)
    return apply_sources(terms, model, parameters), model


def _counting_sort_pairs(links: np.ndarray, n_keys: int) -> np.ndarray:
    """Stable two-pass counting sort of int64 [H, 2] pairs with entries in ``[0, n_keys)`` in O(n_keys + H)."""
    n_links = len(links)
    if n_links <= 1:
        return np.arange(n_links, dtype=np.int64)
    buckets1: list[list[int]] = [[] for _ in range(n_keys)]
    for i, v in enumerate(links[:, 1].tolist()):
        buckets1[v].append(i)
    col0 = links[:, 0].tolist()
    buckets0: list[list[int]] = [[] for _ in range(n_keys)]
    for bucket in buckets1:
        for i in bucket:
            buckets0[col0[i]].append(i)
    buckets1.clear()
    return np.asarray([i for bucket in buckets0 for i in bucket], dtype=np.int64)


def publish_families(
    terms: FamilyTerms, fitted: FamilyFit, sources=None, parameters: FamilyParameters = _DEFAULT_FAMILY
) -> RelatednessFamilies:
    """L6: remap family rows and the complete aligned half-sib table at publication only."""
    order = np.asarray(sorted(range(len(fitted.members)), key=lambda f: int(fitted.members[f][0])), dtype=np.int64)
    remap = np.empty(len(order), dtype=np.int64)
    remap[order] = np.arange(len(order), dtype=np.int64)
    family = np.full(len(terms.sample_ids), -1, dtype=np.int64)
    for old, members in enumerate(fitted.members):
        family[members] = remap[old]
    links = np.sort(remap[fitted.half_sib], axis=1)
    rows = _counting_sort_pairs(links, len(order))
    return RelatednessFamilies(
        sample_ids=terms.sample_ids,
        contigs=terms.contigs,
        family=family,
        parents=fitted.parents[order],
        member_support=fitted.member_support,
        parent_support=fitted.parent_support[order],
        half_sib=links[rows],
        half_sib_gain=fitted.half_sib_gain[rows],
        converged=fitted.converged,
        search=fitted.search,
        sweeps=fitted.sweeps,
        loglik=fitted.loglik,
        search_margin=fitted.search_margin,
        family_sites=terms.child.shape[1],
        chromosome_sites=terms.chromosome_sites,
        support_units=len(terms.ranges),
        sources=None if sources is None else _source_structure(sources, fitted, order, parameters),
    )


def _source_structure(model, fitted: FamilyFit, order: np.ndarray, parameters: FamilyParameters) -> SourceStructure:
    """The ancestry model's record: sample shares, the fitted families' slot classes in published family order."""
    frequencies = np.concatenate(model.frequencies, axis=1)
    difference = np.abs(frequencies[0] - frequencies[1])
    differentiated = difference > parameters.source_differentiation
    strong = float(np.mean(difference > parameters.source_strong_differentiation)) if difference.size else 0.0
    return SourceStructure(
        populations=2,
        shares=tuple(float(s) for s in model.shares),
        classes=np.asarray(model.classes, dtype=np.int64),
        sample_shares=np.asarray(model.sample_shares, dtype=np.float64),
        slot_class=np.asarray(fitted.slot_class, dtype=np.int64)[order],
        slot_class_probability=np.asarray(fitted.slot_class_probability, dtype=np.float64)[order],
        differentiated_fraction=float(np.mean(differentiated)) if differentiated.size else 0.0,
        fit_sites=int(model.fit_sites),
        loglik=float(model.loglik),
        start_spread=float(max(model.start_logliks) - min(model.start_logliks)),
        iterations=int(model.iterations),
        strong_fraction=strong,
        depth=float(model.depth),
        warnings=source_warnings(strong, float(model.depth), parameters),
    )
