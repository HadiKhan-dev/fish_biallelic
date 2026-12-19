"""Reference projection and corrected evidence -> lean pedigree preparation (PreparedChromosome, schema 10).

Per painted component with observed non-uniform selected-marker evidence: at most ``markers_per_bin`` evenly spaced
selected markers per painting bin with founder ``named_alleles`` and ``bin_sizes``, the released painted
``state_classes``, and the meiotic switch probability and fallback-rate bp per bin boundary.

Method: docs/methods/pedigree.md#preparation-markers-and-source-factors
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from ...contracts.evidence import ContigEvidence
from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.likelihoods import gather_likelihoods
from ...contracts.observations import gather_observed
from ...contracts.painting import ComponentPainting, Painting, TrackStatus
from ...contracts.pedigree import PreparedChromosome, PreparedComponent, ReferenceComponent, ReferenceProjection
from ...core.errors import InputError
from ...core.positions import insertion_indices
from ..painting.parameters import INFORMATIVE_SPREAD
from ..shared.observation import mix_likelihoods
from ..shared.recombination import haldane_fraction
from .parameters import PreparationParameters

# Painting tracks whose class is not an anchored whole-path founder identity (painting TrackStatus values).
_BACKGROUND_STATUS = TrackStatus.BACKGROUND
_UNANCHORED_STATUS = TrackStatus.UNANCHORED_TRAJECTORY
_LOCAL_ALLELE_EQUIVALENCE_STATUS = TrackStatus.LOCAL_ALLELE_EQUIVALENCE
SELECTOR_SWITCH_FLOOR = 1e-15
_EVIDENCE_CHECK_CHUNK = 256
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
    bin_offsets = insertion_indices(positions, bin_edges)
    for block in range(n_bins):
        if markers_per_bin < 1:
            continue
        first, last = int(bin_offsets[block]), int(bin_offsets[block + 1])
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
    indices = insertion_indices(evidence_positions, positions)
    present = indices < len(evidence_positions)
    if len(evidence_positions):
        present &= evidence_positions[np.minimum(indices, len(evidence_positions) - 1)] == positions
    if not np.all(present):
        missing = int(positions[np.flatnonzero(~present)[0]])
        raise InputError(f"painted sites are missing from the evidence record; contig={contig}, position={missing}")
    return indices.astype(np.int64)


def released_state_classes(painted: ComponentPainting) -> np.ndarray:
    """int16 [N, B, 2]: released anchored whole-path painted classes (-1 where a track is not released,
    BACKGROUND, unanchored, or stage-2 LOCAL_ALLELE_EQUIVALENCE carrying a bin-local IBS key)."""
    unknown = (
        (painted.status == _BACKGROUND_STATUS)
        | (painted.status == _UNANCHORED_STATUS)
        | (painted.status == _LOCAL_ALLELE_EQUIVALENCE_STATUS)
    )
    released = np.where(unknown, -1, painted.classes).astype(np.int64)
    return np.ascontiguousarray(np.transpose(released, (0, 2, 1)).astype(np.int16))


class ReferenceEvidence(Protocol):
    """Resident or windowed observations on the full evidence axis."""

    positions: np.ndarray
    likelihoods: object
    observed: object
    loo_frequencies: np.ndarray
    search_alleles_reversed: bool


def _supported_markers(
    painted: ComponentPainting,
    evidence: ReferenceEvidence,
    config: PreparationParameters,
    robustness_epsilon: float,
    allele_misread: float,
    cohort=None,
    contig: str = "unknown",
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the complete selection iff any selected, observed cell has nonuniform evidence.

    Read at most one chunk at a time. The cohort redraw adds the same term to each
    genotype after misread, so its contribution cancels identically in the mixed GL spread
    (``(1 - eps) * ptp(K_d L)``), avoiding redundant ``gather_laws`` and ``background_likelihoods``.
    """
    eps = float(robustness_epsilon)
    if not 0.0 <= eps < 1.0:
        raise ValueError(f"an outlier rate is in [0, 1): {robustness_epsilon}")
    misread = float(allele_misread)
    states = painted.states
    sites = _evidence_sites(evidence.positions, states.positions, contig=contig)
    chosen, sizes = selected_markers(states.positions, painted.bins.edges, config.markers_per_bin)
    keep = 1.0 - eps
    for lo in range(0, len(chosen), _EVIDENCE_CHECK_CHUNK):
        sub = sites[chosen[lo : lo + _EVIDENCE_CHECK_CHUNK]]
        raw_gl = gather_likelihoods(evidence.likelihoods, sub)
        if misread == 0.0:
            spread = keep * np.ptp(raw_gl, axis=-1)
        else:
            gl = mix_likelihoods(raw_gl, np.zeros(raw_gl.shape[:2], dtype=np.float64), eps, misread)
            spread = np.ptp(gl, axis=-1)
        seen = gather_observed(evidence.observed, sub)
        if np.any(seen & (spread > INFORMATIVE_SPREAD)):
            return chosen, sizes
    return np.empty(0, dtype=np.int64), np.zeros_like(sizes)


def selected_component(
    painted: ComponentPainting, evidence: ReferenceEvidence, config: PreparationParameters,
    robustness_epsilon: float, allele_misread: float, cohort=None, contig: str = "unknown",
) -> ReferenceComponent:
    """Project once onto the selected markers, preserving reference centers and class order."""
    if len(painted.bins.centers):
        chosen, sizes = _supported_markers(
            painted, evidence, config, robustness_epsilon, allele_misread, cohort, contig,
        )
    else:
        chosen = sizes = np.empty(0, dtype=np.int64)
    return ReferenceComponent(
        centers=painted.bins.centers,
        named_alleles=np.ascontiguousarray(painted.states.named_alleles[:, chosen]),
        bin_sizes=sizes,
        state_classes=released_state_classes(painted),
    )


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
    claim_threads()
    component = selected_component(painted, evidence, config, robustness_epsilon, allele_misread, cohort, contig)
    return _apply_map(component, chromosome_map)


def _apply_map(component: ReferenceComponent, chromosome_map: ChromosomeGeneticMap) -> PreparedComponent | None:
    if component.named_alleles.shape[1] == 0:
        return None
    centers = component.centers
    # One meiosis's Haldane recombination fraction between adjacent bin centres, kept within [floor, 1/2].
    theta = np.clip(
        haldane_fraction(chromosome_map.interval_morgans(centers[:-1], centers[1:])),
        SELECTOR_SWITCH_FLOOR,
        0.5,
    )
    return PreparedComponent(
        named_alleles=component.named_alleles,
        bin_sizes=component.bin_sizes,
        selector_switch_probability=np.ascontiguousarray(theta),
        state_classes=component.state_classes,
        selector_fallback_bp=np.ascontiguousarray(
            chromosome_map.fallback_bp(centers[:-1], centers[1:]), dtype=np.float64
        ),
    )


def prepare_chromosome(
    painting: ReferenceProjection | Painting,
    evidence: ContigEvidence | None,
    chromosome_map: ChromosomeGeneticMap,
    config: PreparationParameters,
    claim_threads: Callable[[], None] = lambda: None,
) -> PreparedChromosome:
    """Lean prepared components (schema 10) of one contig from its painting and evidence, plus configured_morgans."""
    if isinstance(painting, ReferenceProjection):
        if painting.markers_per_bin != config.markers_per_bin:
            raise InputError("pedigree marker selection differs from the reference decode")
        configured = painting.configured_morgans
        reversed_alleles = painting.search_alleles_reversed
        cohort = None
    else:
        assert evidence is not None
        configured = configured_morgans(chromosome_map, evidence.positions)
        reversed_alleles = evidence.search_alleles_reversed
        cohort = None
    prepared = []
    for painted in painting.components:
        claim_threads()
        if isinstance(painted, ReferenceComponent):
            component = _apply_map(painted, chromosome_map)
        else:
            component = _prepare_component(
                painted, evidence, painting.robustness_epsilon, chromosome_map, config, claim_threads,
                contig=painting.contig, cohort=cohort, allele_misread=painting.allele_misread,
            )
        if component is not None:
            prepared.append(component)
    return PreparedChromosome(
        painting.contig,
        len(painting.components),
        tuple(prepared),
        None if prepared else OMITTED,
        configured,
        search_alleles_reversed=reversed_alleles,
    )


def configured_morgans(chromosome_map: ChromosomeGeneticMap, positions: np.ndarray) -> float:
    """Working-map Morgans of [0, L] for a contig whose last evidence position is L (0 without evidence):
    m(L) - m(0), m = ChromosomeGeneticMap.cumulative_morgans (DESIGN_417 rev 4, S10)."""
    if not len(positions):
        return 0.0
    last = float(np.max(positions))
    return float(chromosome_map.cumulative_morgans(last) - chromosome_map.cumulative_morgans(0.0))
