"""Reference projection and corrected evidence -> lean pedigree preparation (PreparedChromosome, schema 10).

Per painted component with observed non-uniform selected-marker evidence: at most ``markers_per_bin`` evenly spaced
selected markers per painting bin with founder ``named_alleles`` and ``bin_sizes``, the released painted
``state_classes``, and the meiotic switch probability and fallback-rate bp per bin boundary.

Method: docs/methods/pedigree.md#preparation-markers-and-source-factors
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numba import get_num_threads, prange

from ...contracts.evidence import ContigEvidence
from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.likelihoods import CodedLikelihoods, coded_arguments, gather_likelihoods, readonly
from ...contracts.observations import PairArray, gather_observed
from ...contracts.painting import ComponentPainting, Painting, TrackStatus
from ...contracts.pedigree import PreparedChromosome, PreparedComponent, ReferenceComponent, ReferenceProjection
from ...core.errors import InputError
from ...core.kernels import bounded_team, kernel, ro_view
from ...core.positions import insertion_indices
from ..painting.parameters import INFORMATIVE_SPREAD
from ..shared.observation import misread_unordered
from ..shared.recombination import haldane_fraction
from .parameters import PreparationParameters

# Painting tracks whose class is not an anchored whole-path founder identity (painting TrackStatus values).
_BACKGROUND_STATUS = TrackStatus.BACKGROUND
_UNANCHORED_STATUS = TrackStatus.UNANCHORED_TRAJECTORY
_LOCAL_ALLELE_EQUIVALENCE_STATUS = TrackStatus.LOCAL_ALLELE_EQUIVALENCE
SELECTOR_SWITCH_FLOOR = 1e-15
_EVIDENCE_CHECK_CHUNK = 256
# At most 1.5 MiB of gathered float64 GL triples. Read long columns for sample-major window sources.
_EVIDENCE_TILE_CELLS = 1 << 16
OMITTED = "no_observed_nonuniform_component_evidence"


def selected_markers(
    positions: np.ndarray, bin_edges: np.ndarray, markers_per_bin: int
) -> tuple[np.ndarray, np.ndarray]:
    """(indices into ``positions`` of the selected markers, bin-major; markers per bin [B]).

    A bin with more than ``markers_per_bin`` painting sites keeps an exact integer
    endpoint-anchored, mirror-symmetric stride across ``[first, last - 1]`` (and the
    midpoint ``first + (count - 1) // 2`` when ``markers_per_bin == 1``).
    """
    return _select_offsets(insertion_indices(positions, bin_edges), markers_per_bin)


def _select_offsets(bin_offsets: np.ndarray, markers_per_bin: int) -> tuple[np.ndarray, np.ndarray]:
    n_bins = len(bin_offsets) - 1
    chosen = []
    counts = np.zeros(n_bins, dtype=np.int64)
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


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _informative(a, b, c, keep, misread):
    # Preserve the order of the original spread comparison on either side of misread == 0.
    if misread == 0.0:
        return keep * (max(a, b, c) - min(a, b, c)) > INFORMATIVE_SPREAD
    a, b, c = misread_unordered(a, b, c, misread)
    a, b, c = keep * a, keep * b, keep * c
    return max(a, b, c) - min(a, b, c) > INFORMATIVE_SPREAD


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _dense_row(gl, observed, columns, row, keep, misread):
    for col in columns:
        if observed[row, col] and _informative(
            gl[row, col, 0], gl[row, col, 1], gl[row, col, 2], keep, misread
        ):
            return True
    return False


@kernel(overloads="f64[3]:ro, b[2]:ro, i64[1]:ro, f64*2, i64", cache=True, parallel=True, nogil=True)
def _has_support(gl, observed, columns, keep, misread, workers):
    """Test observed selected cells in sample-major order, without a dense gather or spread tensor."""
    hits = 0
    for lane in prange(workers):
        found = False
        for row in range(lane * len(gl) // workers, (lane + 1) * len(gl) // workers):
            if _dense_row(gl, observed, columns, row, keep, misread):
                found = True
                break
        hits += int(found)
    return hits > 0


@kernel(
    overloads=(
        "u8[1]:ro, i64[1]:ro*2, f64[2]:ro, u8[2]:ro, u16[2]:ro, u32[2]:ro, i32[2]:ro, "
        "f64[3]:ro, b[2]:ro, i64[1]:ro, f64*2, i64"
    ),
    cache=True, parallel=True, nogil=True,
)
def _coded_support(
    widths, rows, offsets, values, c8, c16, c32, pairs, dense, observed, columns, keep, misread, workers,
):
    """Evaluate each sampled code against its exact count pair and GL without expanding a row."""
    hits = 0
    for lane in prange(workers):
        supported = False
        for sample in range(lane * len(widths) // workers, (lane + 1) * len(widths) // workers):
            row = rows[sample]
            width = widths[sample]
            if width == 0:
                supported = _dense_row(dense, observed, columns, row, keep, misread)
            else:
                supported = False
                previous = -1
                for col in columns:
                    if width == 1:
                        code = np.int64(c8[row, col])
                    elif width == 2:
                        code = np.int64(c16[row, col])
                    else:
                        code = np.int64(c32[row, col])
                    if code == previous:
                        continue
                    previous = code
                    j = offsets[sample] + code
                    if (pairs[j, 0] != 0 or pairs[j, 1] != 0) and _informative(
                        values[j, 0], values[j, 1], values[j, 2], keep, misread
                    ):
                        supported = True
                        break
            if supported:
                break
        hits += int(supported)
    return hits > 0


def _observed_spread(gl, observed, columns, keep, misread):
    with bounded_team(gl.shape[0]):
        return _has_support(ro_view(gl), ro_view(observed), ro_view(columns), keep, misread, get_num_threads())


@dataclass
class _Selection:
    chosen: np.ndarray
    sizes: np.ndarray
    offsets: np.ndarray
    prefix: np.ndarray
    supported: bool = False


class ReferenceSupport:
    """One corrected reference decode's selection and evidence witnesses, never checkpointed.

    The refitted reference grid is fixed for the fit and decode of each disjoint component.
    All batches see the same selected sites in that component. One informative cell suffices.
    In its absence a negative result requires every sample in every bin. Restored batches
    may leave gaps, in which case preparation reads the evidence directly.
    """

    def __init__(self, markers_per_bin: int):
        self.markers_per_bin = markers_per_bin
        self.components: dict[tuple[int, int, int], _Selection] = {}

    def observe(self, gl, seen, sites, starts, stops, lo, hi, first_sample, epsilon, misread):
        # sites is in contig coordinates even when the emission builder holds a resident copy.
        key = (int(sites[0]), int(sites[-1]), len(sites))
        part = self.components.get(key)
        if part is None:
            chosen, sizes = _select_offsets(np.r_[starts, stops[-1]], self.markers_per_bin)
            part = _Selection(chosen, sizes, np.r_[0, np.cumsum(sizes)], np.zeros_like(sizes))
            self.components[key] = part
        if part.supported:
            return
        prefix = part.prefix[lo:hi]
        stop = first_sample + len(gl)
        if np.all(prefix >= stop):
            return
        columns = part.chosen[part.offsets[lo]:part.offsets[hi]] - starts[lo]
        part.supported = _observed_spread(gl, seen, columns, 1.0 - epsilon, misread)
        if not part.supported:
            # A later range cannot fill a missing earlier batch. Never count a repeated fit twice.
            np.maximum(prefix, stop, out=prefix, where=prefix >= first_sample)


def _read_support(evidence, columns, keep, misread):
    """Fallback for direct callers and interrupted reference decodes."""
    gl, seen = evidence.likelihoods, evidence.observed
    if (isinstance(gl, np.ndarray) and isinstance(seen, np.ndarray)
            and gl.flags.c_contiguous and seen.flags.c_contiguous
            and gl.dtype == np.float64 and seen.dtype == np.bool_):
        # Keep the cheap first-chunk witness. A sparse remainder walks each row once.
        if _observed_spread(gl, seen, columns[:_EVIDENCE_CHECK_CHUNK], keep, misread):
            return True
        return len(columns) > _EVIDENCE_CHECK_CHUNK and _observed_spread(
            gl, seen, columns[_EVIDENCE_CHECK_CHUNK:], keep, misread
        )
    # Only the matching unmasked count dictionary supplies exact observation flags.
    # Corrected views and windows must perform their own gather below.
    if (isinstance(gl, CodedLikelihoods) and isinstance(seen, PairArray)
            and seen.source is gl and seen.kind == "observed" and seen.excluded is None
            and seen.start == 0 and seen.shape == gl.shape[:2]):
        args = (*coded_arguments(gl, "values"), readonly(gl.pairs, np.int32),
                readonly(gl.dense, np.float64), readonly(seen.dense, np.bool_))
        with bounded_team(gl.shape[0]):
            if _coded_support(*args, ro_view(columns[:_EVIDENCE_CHECK_CHUNK]), keep, misread, get_num_threads()):
                return True
            return len(columns) > _EVIDENCE_CHECK_CHUNK and _coded_support(
                *args, ro_view(columns[_EVIDENCE_CHECK_CHUNK:]), keep, misread, get_num_threads()
            )
    # A short-circuit between bounded tiles also avoids cycling a window reader through
    # all sample rows once per 256 sites. Skip GL decoding on entirely unobserved tiles.
    rows = max(1, _EVIDENCE_TILE_CELLS // max(1, len(columns)))
    for first in range(0, gl.shape[0], rows):
        samples = slice(first, min(first + rows, gl.shape[0]))
        for left in range(0, len(columns), _EVIDENCE_TILE_CELLS):
            sub = columns[left:left + _EVIDENCE_TILE_CELLS]
            observed = gather_observed(seen, sub, samples)
            if np.any(observed):
                values = gather_likelihoods(gl, sub, samples)
                if _observed_spread(values, observed, np.arange(len(sub), dtype=np.int64), keep, misread):
                    return True
    return False


def _supported_markers(
    painted: ComponentPainting,
    evidence: ReferenceEvidence,
    config: PreparationParameters,
    robustness_epsilon: float,
    allele_misread: float,
    cohort=None,
    contig: str = "unknown",
    support: ReferenceSupport | None = None,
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
    part = None
    if support is not None and len(sites):
        part = support.components.get((int(sites[0]), int(sites[-1]), len(sites)))
    if part is not None:
        chosen, sizes = part.chosen, part.sizes
        if part.supported:
            return chosen, sizes
        if np.all(part.prefix == evidence.likelihoods.shape[0]):
            return np.empty(0, dtype=np.int64), np.zeros_like(sizes)
    else:
        chosen, sizes = selected_markers(states.positions, painted.bins.edges, config.markers_per_bin)
    if len(chosen) and _read_support(evidence, sites[chosen], 1.0 - eps, misread):
        return chosen, sizes
    return np.empty(0, dtype=np.int64), np.zeros_like(sizes)


def selected_component(
    painted: ComponentPainting, evidence: ReferenceEvidence, config: PreparationParameters,
    robustness_epsilon: float, allele_misread: float, cohort=None, contig: str = "unknown",
    support: ReferenceSupport | None = None,
) -> ReferenceComponent:
    """Project once onto the selected markers, preserving reference centers and class order."""
    if len(painted.bins.centers):
        chosen, sizes = _supported_markers(
            painted, evidence, config, robustness_epsilon, allele_misread, cohort, contig, support,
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
