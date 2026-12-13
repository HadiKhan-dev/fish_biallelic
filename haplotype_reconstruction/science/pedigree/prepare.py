"""Painting + raw evidence -> lean pedigree preparation of one chromosome (PreparedChromosome, schema 10).

Per painted component with observed non-uniform selected-marker evidence: at most ``markers_per_bin`` evenly spaced
selected markers per painting bin with founder ``named_alleles`` and ``bin_sizes``, the released painted
``state_classes``, and the meiotic switch probability and fallback-rate bp per bin boundary. Also retains
``path_correlation`` and ``scalar_emissions`` for the painting-based map-scale diagnostic.

Method: docs/methods/pedigree.md#preparation-markers-and-source-factors
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from haplotype_reconstruction.science.painting.parameters import NOMINAL_WINDOW_SITES, PaintingParameters

from ...contracts.evidence import ContigEvidence
from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.likelihoods import gather_likelihoods
from ...contracts.painting import ComponentPainting, Painting, TrackStatus
from ...contracts.pedigree import PreparedChromosome, PreparedComponent
from ...core.errors import InputError
from ..painting import api as painting_hmm
from ..shared.cohort import gather_laws, painting_cohort
from ..shared.observation import background_likelihoods, mix_likelihoods
from ..shared.recombination import haldane_fraction
from .numerical_parameters import SELECTOR_SWITCH_FLOOR
from .scoring_parameters import PreparationParameters

# Painting tracks whose class is not an anchored founder identity (painting TrackStatus values).
_BACKGROUND_STATUS = TrackStatus.BACKGROUND
_UNANCHORED_STATUS = TrackStatus.UNANCHORED_TRAJECTORY
OMITTED = "no_observed_nonuniform_component_evidence"


def selected_markers(
    positions: np.ndarray, bin_edges: np.ndarray, markers_per_bin: int
) -> tuple[np.ndarray, np.ndarray]:
    """(indices into ``positions`` of the selected markers, bin-major; markers per bin [B]).

    A bin with more than ``markers_per_bin`` painting sites keeps an exact integer
    endpoint-anchored, mirror-symmetric stride across ``[first, last - 1]`` (and the
    midpoint ``first + (count - 1) // 2`` when ``markers_per_bin == 1``).
    """
    n_bins = len(bin_edges) - 1
    chosen = []
    counts = np.zeros(n_bins, dtype=np.int64)
    for block in range(n_bins):
        if markers_per_bin < 1:
            continue
        first = int(np.searchsorted(positions, bin_edges[block]))
        last = int(np.searchsorted(positions, bin_edges[block + 1]))
        count = last - first
        if count < 1:
            continue
        if count <= markers_per_bin:
            indices = np.arange(first, last, dtype=np.int64)
        elif markers_per_bin == 1:
            indices = np.array([first + (count - 1) // 2], dtype=np.int64)
        else:
            d = markers_per_bin - 1
            span = count - 1
            offsets = np.empty(markers_per_bin, dtype=np.int64)
            for slot in range(markers_per_bin):
                num = 2 * slot * span
                offsets[slot] = (num + d) // (2 * d) if 2 * slot <= d else (num + d - 1) // (2 * d)
            indices = first + offsets
        counts[block] = len(indices)
        chosen.append(indices)
    return (np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)), counts


def _evidence_sites(evidence_positions: np.ndarray, positions: np.ndarray, *, contig: str = "unknown") -> np.ndarray:
    indices = np.searchsorted(evidence_positions, positions)
    present = indices < len(evidence_positions)
    if len(evidence_positions):
        present &= evidence_positions[np.minimum(indices, len(evidence_positions) - 1)] == positions
    if not np.all(present):
        missing = int(positions[np.flatnonzero(~present)[0]])
        raise InputError(f"painted sites are missing from the evidence record; contig={contig}, position={missing}")
    return indices.astype(np.int64)


def path_correlation(painting: Painting) -> float:
    """r of the painting's PATH strength, (path_divisor - 1) / (NOMINAL_WINDOW_SITES - 1), the strength at which the
    pedigree map-scale diagnostic reads the painting's evidence (painting.calibration.correlation)."""
    return (float(painting.path_divisor) - 1.0) / (NOMINAL_WINDOW_SITES - 1)


def scalar_emissions(
    likelihoods,
    observed,
    sites: np.ndarray,
    samples: slice,
    alt_probability: np.ndarray,
    background_frequency: np.ndarray,
    bin_starts: np.ndarray,
    bin_stops: np.ndarray,
    config: PaintingParameters,
    *,
    cohort: np.ndarray,
    robustness_epsilon: float,
    allele_misread: float = 0.0,
    site_correlation: float,
    parts=None,
    columns=None,
    window_index: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tempered scalar label emissions of one sample batch (painting.emissions.EmissionBuilder; ``cohort`` float64
    [L, 3] bound by the caller): binned log emissions of the mixed window divided by the reference window's design
    effect at ``site_correlation``, with the observed flags and informative sites. Used by the map-scale read builder."""
    if parts is not None or columns is not None:
        raise InputError("the pedigree's source emissions take whole bins of contig columns")
    values, seen = painting_hmm.gather_sites(likelihoods, observed, sites, samples)
    values = painting_hmm.mix_window(values, background_likelihoods(values, gather_laws(cohort, sites, samples)),
                                     robustness_epsilon, allele_misread)
    emissions = painting_hmm.binned_emissions(
        values, seen, alt_probability, background_frequency, bin_starts, bin_stops, log_floor=config.emission_log_floor
    )
    w_idx = (
        np.arange(len(bin_starts), dtype=np.int64)
        if window_index is None
        else np.asarray(window_index, dtype=np.int64)
    )
    emissions /= painting_hmm.design_effect(values, seen, bin_starts, site_correlation, w_idx)[:, None, :]
    return emissions, seen, painting_hmm.informative_sites(values, seen)


def released_state_classes(painted: ComponentPainting) -> np.ndarray:
    """int16 [N, B, 2]: released painted classes (-1 where a track is not released, BACKGROUND or unanchored)."""
    unknown = (painted.status == _BACKGROUND_STATUS) | (painted.status == _UNANCHORED_STATUS)
    released = np.where(unknown, -1, painted.classes).astype(np.int64)
    return np.ascontiguousarray(np.transpose(released, (0, 2, 1)).astype(np.int16))


def _prepare_component(
    painted: ComponentPainting,
    evidence: ContigEvidence,
    robustness_epsilon: float,
    chromosome_map: ChromosomeGeneticMap,
    config: PreparationParameters,
    claim_threads: Callable[[], None],
    *,
    contig: str = "unknown",
    cohort,
    allele_misread: float = 0.0,
) -> PreparedComponent | None:
    """One component's lean pedigree inputs, or None without observed non-uniform selected evidence."""
    states, bins = painted.states, painted.bins
    sites = _evidence_sites(evidence.positions, states.positions, contig=contig)
    chosen, bin_sizes = selected_markers(states.positions, bins.edges, config.markers_per_bin)
    if not len(chosen):
        return None
    marker_sites = sites[chosen]
    claim_threads()
    raw_gl = gather_likelihoods(evidence.likelihoods, marker_sites)
    gl = mix_likelihoods(
        raw_gl, background_likelihoods(raw_gl, gather_laws(cohort, marker_sites)), robustness_epsilon, allele_misread,
    )
    has_evidence = bool(np.any((gl[..., 0] != gl[..., 1]) | (gl[..., 1] != gl[..., 2])))
    del raw_gl, gl
    if not has_evidence:
        return None
    # One meiosis's Haldane recombination fraction between adjacent bin centres, kept within [floor, 1/2].
    theta = np.clip(
        haldane_fraction(chromosome_map.interval_morgans(bins.centers[:-1], bins.centers[1:])),
        SELECTOR_SWITCH_FLOOR,
        0.5,
    )
    named_alleles = np.ascontiguousarray(states.named_alleles[:, chosen])
    state_classes = released_state_classes(painted)
    return PreparedComponent(
        named_alleles=named_alleles,
        bin_sizes=bin_sizes,
        selector_switch_probability=np.ascontiguousarray(theta),
        state_classes=state_classes,
        selector_fallback_bp=np.ascontiguousarray(
            chromosome_map.fallback_bp(bins.centers[:-1], bins.centers[1:]), dtype=np.float64
        ),
    )


def prepare_chromosome(
    painting: Painting,
    evidence: ContigEvidence,
    chromosome_map: ChromosomeGeneticMap,
    config: PreparationParameters,
    claim_threads: Callable[[], None] = lambda: None,
) -> PreparedChromosome:
    """Lean prepared components (schema 10) of one contig from its painting and evidence, plus configured_morgans."""
    configured = configured_morgans(chromosome_map, evidence.positions)
    cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
    prepared = []
    for painted in painting.components:
        if painted.states.n_sites == 0 or painted.bins.n_bins == 0:
            continue
        claim_threads()
        component = _prepare_component(
            painted,
            evidence,
            painting.robustness_epsilon,
            chromosome_map,
            config,
            claim_threads,
            contig=painting.contig,
            cohort=cohort,
            allele_misread=painting.allele_misread,
        )
        if component is not None:
            prepared.append(component)
    return PreparedChromosome(
        painting.contig,
        len(painting.components),
        tuple(prepared),
        None if prepared else OMITTED,
        configured,
        search_alleles_reversed=evidence.search_alleles_reversed,
    )


def configured_morgans(chromosome_map: ChromosomeGeneticMap, positions: np.ndarray) -> float:
    """Working-map Morgans of [0, L] for a contig whose last evidence position is L (0 without evidence):
    m(L) - m(0), m = ChromosomeGeneticMap.cumulative_morgans (DESIGN_417 rev 4, S10)."""
    if not len(positions):
        return 0.0
    last = float(np.max(positions))
    return float(chromosome_map.cumulative_morgans(last) - chromosome_map.cumulative_morgans(0.0))
