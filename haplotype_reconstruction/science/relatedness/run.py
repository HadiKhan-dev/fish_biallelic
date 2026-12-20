"""Build bound-order family terms and fit the full-sib partition.

Owns family entries. No storage or runtime policy.
Method: docs/methods/relatedness.md.
The site axis and every reduction follow the supplied contig order.
"""

from __future__ import annotations

import math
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
from ..shared.symmetry import split_center_anchored, symmetric_stride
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
    two-sided inward peeling between sparse physical anchors and independent gaps."""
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
    return spaced_sites_kernel(sites_ro, pos_ro, int(reach_bp), int(positions[0]), int(positions[-1]))


def _thin_cell_mirror(chunk: np.ndarray, quota: int, side: int) -> np.ndarray:
    """Thin one coordinate cell to ``quota`` sites with exact chromosome-mirror symmetry (D03-29).

    ``side < 0`` uses left-biased ``symmetric_stride``; ``side > 0`` uses the exact right-biased mirror;
    ``side == 0`` snaps an odd proper quota >= 3 on an even-length center cell to even so mirroring is exact.
    """
    n = len(chunk)
    if quota <= 0:
        return chunk[:0]
    if n <= quota:
        return chunk
    if side > 0:
        return symmetric_stride(chunk[::-1], quota)[::-1]
    if side == 0 and n % 2 == 0 and quota % 2 == 1 and quota >= 2:
        quota -= 1
    return symmetric_stride(chunk, quota)


def cap_coldspot_plateaus(
    sites: np.ndarray,
    coordinates: np.ndarray,
    cap: int,
    *,
    bin_morgans: float | None = None,
) -> np.ndarray:
    """Cap over-dense genetic-map cells of width ``bin_morgans`` to at most ``cap`` sites symmetrically (D03-29).

    Replaces the exact ``ΔM == 0`` plateau cliff with center-anchored fixed-width Morgan cells of width
    ``bin_morgans`` (default ``max(1, cap) / sites_per_morgan`` = 0.008 M): zero-Morgan and near-zero-Morgan
    coldspots (``ΔM = 0`` vs ``ΔM = 1e-16``) are capped identically without a discontinuous jump at ``ΔM == 0``.
    When ``cap <= 0``, excludes only runs of coincident genetic positions, up to coordinate roundoff.
    """
    n = len(sites)
    if n < 2 or (cap > 0 and n <= cap):
        return sites
    coords = np.asarray(coordinates, dtype=np.float64)
    c0, c1 = float(coords[0]), float(coords[-1])
    span = c1 - c0
    if cap <= 0:
        flat = np.diff(coords) <= 1e-13 * max(1.0, abs(c0), abs(c1), span)
        return sites[~(np.r_[False, flat] | np.r_[flat, False])]
    width = (
        float(bin_morgans)
        if bin_morgans is not None
        else max(1e-9, float(max(1, int(cap))) / float(_DEFAULT_FAMILY.sites_per_morgan))
    )
    if span <= 0.0:
        return _thin_cell_mirror(sites, int(cap), 0)
    scale = max(1.0, span, abs(c0), abs(c1))
    d_left = coords - c0
    d_right = c1 - coords
    buckets = split_center_anchored(0, n, d_left, d_right, span, width, scale)
    chunks: list[np.ndarray] = []
    mid_tol = max(1e-11 * span, 1e-13 * scale)
    for s, e in buckets:
        length = e - s
        if length <= cap:
            chunks.append(sites[s:e])
            continue
        cell_mid_diff = 0.5 * (float(d_left[s] + d_left[e - 1]) - float(d_right[s] + d_right[e - 1]))
        side = -1 if cell_mid_diff < -mid_tol else (1 if cell_mid_diff > mid_tol else 0)
        chunks.append(_thin_cell_mirror(sites[s:e], int(cap), side))
    return np.concatenate(chunks) if chunks else sites[:0]


def _effective_target_coordinates(
    positions: np.ndarray,
    genetic_map: ChromosomeGeneticMap,
    parameters: FamilyParameters,
) -> np.ndarray:
    """Continuous nondecreasing effective target-site coordinates ``u(pos)`` (in target-site units, D03-29).

    Inside map knots (when ``genetic_map.has_map``): ``du = sites_per_morgan * dM``.
    Outside map knots (or on map-free contigs): ``du = max(sites_per_morgan * fallback_rate, 1 / map_free_bp_step) * d_bp``.
    Unifies genetic-map density, coldspot capping, and the map-free physical floor without any regime cliff
    and preserves exact chromosome-mirror symmetry.
    """
    pos = np.asarray(positions, dtype=np.float64)
    n = len(pos)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    spm = max(0.0, float(parameters.sites_per_morgan))
    fb_rate = max(0.0, float(genetic_map.fallback_rate_per_bp))
    bp_step = float(parameters.map_free_bp_step)
    fb_density = max(spm * fb_rate, (1.0 / bp_step) if bp_step > 0.0 else 0.0)
    if not genetic_map.has_map:
        return (pos - pos[0]) * fb_density
    knots = np.asarray(genetic_map.positions_bp, dtype=np.float64)
    k0, k1 = float(knots[0]), float(knots[-1])
    cum_m = np.asarray(genetic_map.cumulative_morgans(pos), dtype=np.float64).reshape(-1)
    # Build exact cumulative increments so mapped interior and unmapped tails combine symmetrically.
    m_k0 = float(genetic_map.cumulative_morgans(k0))
    m_k1 = float(genetic_map.cumulative_morgans(k1))
    u = np.empty(n, dtype=np.float64)
    left = pos < k0
    right = pos > k1
    mid = ~(left | right)
    if np.any(left):
        u[left] = (pos[left] - k0) * fb_density
    if np.any(mid):
        u[mid] = (cum_m[mid] - m_k0) * spm
    if np.any(right):
        u[right] = (m_k1 - m_k0) * spm + (pos[right] - k1) * fb_density
    return u - u[0]


def select_family_sites(
    keep: np.ndarray,
    positions: np.ndarray,
    genetic_map: ChromosomeGeneticMap,
    read_sharing_range: int,
    parameters: FamilyParameters = _DEFAULT_FAMILY,
) -> np.ndarray:
    """Select independent, coordinate-anchored family sites on one contig (rl03, B3, D03-28, D03-29).

    1. Physical independence first: enforce ``read_sharing_range`` via symmetric thinning between
       fixed physical anchors (``spaced_sites``).
    2. Unified coordinate-anchored budgeting: map surviving sites onto the continuous effective target axis
       ``u(pos)`` (``sites_per_morgan * M`` inside map knots; ``max(sites_per_morgan * fallback_rate,
       1 / map_free_bp_step) * bp`` on unmapped contigs/tails), partition ``u`` onto a center-anchored
       fixed-width grid of cell width ``W_u = eff_cap * scale`` (default ``16`` target sites = ``0.008 M``
       mapped or ``160 kb`` map-free), and cap each cell locally to its quota (``eff_cap`` for full interior
       cells, proportional ``outer_cap`` for outer partial cells). Eliminates the exact ``ΔM == 0`` coldspot
       cliff. On a fixed contig axis an eligibility change affects only local budgets.
       Sparse cells leave their unused quota unassigned. Changing the axis itself moves the grid.
    """
    candidates = np.flatnonzero(keep)
    if len(candidates) == 0:
        return candidates
    indep = spaced_sites(candidates, positions, int(read_sharing_range))
    if len(indep) == 0:
        return indep
    max_sites = int(parameters.max_contig_sites)
    if max_sites <= 0:
        return indep[:0]
    cap = int(parameters.coldspot_plateau_cap)
    if len(indep) == 1:
        return indep
    pos_indep = np.asarray(positions[indep], dtype=np.float64)
    if cap <= 0 and genetic_map.has_map:
        knots = genetic_map.positions_bp
        lo = int(np.searchsorted(pos_indep, knots[0], side="left"))
        hi = int(np.searchsorted(pos_indep, knots[-1], side="right"))
        if hi - lo >= 2:
            mid_coords = np.asarray(genetic_map.cumulative_morgans(pos_indep[lo:hi]), dtype=np.float64).reshape(-1)
            capped_mid = cap_coldspot_plateaus(indep[lo:hi], mid_coords, 0)
            if len(capped_mid) != hi - lo:
                indep = np.concatenate((indep[:lo], capped_mid, indep[hi:]))
                if len(indep) <= 1:
                    return indep
                pos_indep = np.asarray(positions[indep], dtype=np.float64)
    # The data axis includes filtered sites. Losing an endpoint to a
    # quality gate must not move every budget cell along the chromosome.
    axis = _effective_target_coordinates(np.r_[positions[0], pos_indep, positions[-1]], genetic_map, parameters)
    u = axis[1:-1]
    u_tot = float(axis[-1])
    eff_cap = max(1, min(cap if cap > 0 else 16, max_sites))
    if max_sites == 1:
        return symmetric_stride(indep, 1)
    if u_tot <= 0.0:
        target = min(max_sites, eff_cap)
        return _thin_cell_mirror(indep, target, 0)
    # Smooth scale factor >= 1.0 so total retained count never exceeds max_contig_sites.
    scale_u = 1.0
    if u_tot + 2.0 > float(max_sites):
        scale_u = (u_tot + 2.0) / float(max_sites)
    cell_width = float(eff_cap) * scale_u
    coord_scale = max(1.0, u_tot)
    d_left = u
    d_right = u_tot - u
    buckets = split_center_anchored(0, len(indep), d_left, d_right, u_tot, cell_width, coord_scale)
    # Compute symmetric outer partial-cell quota when span exceeds one central cell.
    n_half_cells = max(0, int(math.floor(0.5 * u_tot / cell_width + 0.5 - 1e-11)))
    if n_half_cells >= 1:
        w_outer = max(0.0, 0.5 * u_tot - (float(n_half_cells) - 0.5) * cell_width)
        outer_cap = max(1, min(eff_cap, int(math.floor(float(eff_cap) * (w_outer / cell_width) + 0.5))))
    else:
        outer_cap = eff_cap
    mid_tol = max(1e-11 * u_tot, 1e-13 * coord_scale)
    # Identify cell grid indices so outermost partial cells use outer_cap and interior cells use eff_cap.
    chunks: list[np.ndarray] = []
    for s, e in buckets:
        cell_mid_diff = 0.5 * (float(d_left[s] + d_left[e - 1]) - float(d_right[s] + d_right[e - 1]))
        side = -1 if cell_mid_diff < -mid_tol else (1 if cell_mid_diff > mid_tol else 0)
        dist_mid = 0.5 * abs(cell_mid_diff)
        cell_mag = int(math.floor(dist_mid / cell_width + 0.5 - 1e-11)) if n_half_cells >= 1 else 0
        quota = outer_cap if (n_half_cells >= 1 and cell_mag >= n_half_cells) else eff_cap
        chunks.append(_thin_cell_mirror(indep[s:e], quota, side))
    selected = np.concatenate(chunks) if chunks else indep[:0]
    if len(selected) > max_sites:
        selected = _thin_cell_mirror(selected, max_sites, 0)
    return selected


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
    the running offset (no gap between contigs, configured order), partitioned by ``partition_coordinates``
    onto a centred grid. Each end shorter than ``tail_morgans`` joins the adjacent unit. Empty cells are omitted. Returns each unit's site range on the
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
