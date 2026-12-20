"""Plain-payload recombination calls and reports, conditional on fixed phase chains.

Products store these typed fields via the shared payload codec. Crossovers and
exposure keep their working-value meanings,
not posterior means. Elapsed time belongs in run records, outside this product.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .roles import freeze_record_arrays, record_field, schema_field


@dataclass(frozen=True)
class RecombinationMap:
    """Per map bin (edges_bp float64 [B+1]): crossover_count (called events, spread over their intervals),
    exposure_meiosis_bp (observable meiosis-bp), expected_crossovers (given the marker intervals' switch
    probabilities), called_exposure_meiosis_bp,
    called_rate_cM_per_Mb, covered_bp (union of observable sequence), effective_meioses, rate_cM_per_Mb,
    cM_on_covered_bp; cumulative_observed_cM float64 [B+1] (cumulative over covered sequence; gaps omitted)."""

    edges_bp: NDArray[np.float64] = record_field("report", units="bp")
    crossover_count: NDArray[np.float64] = record_field("report", units="count")
    exposure_meiosis_bp: NDArray[np.float64] = record_field("report", units="meiosis-bp")
    expected_crossovers: NDArray[np.float64] = record_field("report", units="count")
    called_exposure_meiosis_bp: NDArray[np.float64] = record_field("report", units="meiosis-bp")
    called_rate_cM_per_Mb: NDArray[np.float64] = record_field("report", units="cM/Mb")
    covered_bp: NDArray[np.float64] = record_field("report", units="bp")
    effective_meioses: NDArray[np.float64] = record_field("report", units="count")
    rate_cM_per_Mb: NDArray[np.float64] = record_field("report", units="cM/Mb")
    cM_on_covered_bp: NDArray[np.float64] = record_field("report", units="cM")
    cumulative_observed_cM: NDArray[np.float64] = record_field("report", units="cM")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class JunctionLocus:
    """One row of the junction table (a locus of overlapping reported call intervals)."""

    contig: str = record_field("report")
    locus: str = record_field("report")
    left_bp: int = record_field("report", units="bp")
    right_bp: int = record_field("report", units="bp")
    calls_left_bp: int = record_field("report", units="bp")
    calls_right_bp: int = record_field("report", units="bp")
    calls: int = record_field("report")
    parents_with_calls: int = record_field("report")
    odd_meioses: int = record_field("report")
    decidable_meioses: int = record_field("report")
    switch_fraction: float = record_field("report")
    flip_adjusted_switch_fraction: float = record_field("report")
    hotspot_ceiling: float = record_field("report")
    mixed_parents: int = record_field("report")
    all_or_none_parents: int = record_field("report")
    parents: tuple[str, ...] = record_field("report")
    children: tuple[str, ...] = record_field("report")
    mixing_log_lr: float = record_field("report", units="nats")
    paired_locus: str = record_field("call")
    paired_odd_meioses: int = record_field("report")
    pairing_log_lr: float = record_field("report", units="nats")
    pairing_tests: int = record_field("report")
    junction_log_lr: float = record_field("report", units="nats")
    flagged: bool = record_field("call")
    interpretation: str = record_field("call")
    nearest_supplied_breakpoint: str = record_field("report")
    breakpoint_distance_bp: float = record_field("report", units="bp")
    pairing_search: str = record_field("report", default="inactive")


@dataclass(frozen=True)
class AppliedBreakpoints:
    """Supplied order breakpoints of the contig: breakpoints int64 (k, 2) and reversed segments int64 (j, 2)
    (1-based inclusive bp), their reasons, masked sites, and the assembly component of every decoded segment."""

    breakpoints: NDArray[np.int64] = record_field("obs", units="bp")
    reversed_segments: NDArray[np.int64] = record_field("obs", units="bp")
    reasons: tuple[str, ...] = record_field("obs")
    masked_sites: int = record_field("report", units="site")
    segment_components: NDArray[np.int32] = record_field("state")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class RecombinationSummary:
    """One row of the recombination summary table."""

    contig: str = record_field("report")
    meioses: int = record_field("report")
    observable_meioses: int = record_field("report")
    crossovers: int = record_field("report")
    expected_crossovers: float = record_field("report")
    unresolved_bins: int = record_field("report")
    exposure_meiosis_bp: float = record_field("report", units="meiosis-bp")
    covered_bp: float = record_field("report", units="bp")
    cumulative_observed_cM: float = record_field("report", units="cM")
    uncovered_bins: int = record_field("report")
    order_breakpoints: int = record_field("report")
    order_breakpoint_masked_sites: int = record_field("report")
    junction_loci: int = record_field("report")
    junction_loci_flagged: int = record_field("report")
    family_phase_converged: bool = record_field("state")


@dataclass(frozen=True)
class Recombination:
    """Recombination of one chromosome, conditional on family phase's meiosis chains and the fixed pedigree.

    edge_parent/edge_child/edge_slot int64 [E]; per-edge tables packed with offsets int64 [E+1]:
    crossovers float64 [n, 5] (left bp, right bp, released-homologue support left/right, assembly component: changes
    of parental homologue between the centres of consecutive released chain bins; even crossovers within one
    interval are not identifiable) with reported_intervals int64 [n, 2] (both bins, inclusive bp) and
    in_reversed_segment bool [n]; callable_spans float64 [m, 3] (the followed
    stretches between released chain bins, as (left bp, right bp, component)); marker_counts int64 [E, 3] (released
    chain bins, bins of followed stretches, of them without a released homologue); expected_crossovers / exposure
    float64 [E, 1] canonical per-edge sums when ``n_map_bins > 0`` (or [E, 0] when ``n_map_bins == 0``; ``map`` and
    ``summary`` retain exact full-bin totals, and matrix chunking in ``science.recombination.follow`` is an internal
    execution detail; working expected crossovers: Haldane interpolations conditional on the called endpoint states of
    the released chain bins, not posterior means; followed meiosis-bp).
    """

    schema: int = schema_field(2)
    contig: str = record_field("obs")
    sample_ids: tuple[str, ...] = record_field("obs")
    edge_parent: NDArray[np.int64] = record_field("call")
    edge_child: NDArray[np.int64] = record_field("call")
    edge_slot: NDArray[np.int64] = record_field("call")
    crossover_offsets: NDArray[np.int64] = record_field("call")
    crossovers: NDArray[np.float64] = record_field("call", units="bp,bp,probability,probability,index")
    reported_intervals: NDArray[np.int64] = record_field("call", units="bp")
    in_reversed_segment: NDArray[np.bool_] = record_field("call")
    callable_offsets: NDArray[np.int64] = record_field("call")
    callable_spans: NDArray[np.float64] = record_field("call", units="bp,bp,index")
    marker_counts: NDArray[np.int64] = record_field("report")
    expected_crossovers: NDArray[np.float64] = record_field("report")
    exposure: NDArray[np.float64] = record_field("report", units="meiosis-bp")
    map: RecombinationMap = record_field("report")
    junctions: tuple[JunctionLocus, ...] = record_field("report")
    order_breakpoints: AppliedBreakpoints | None = record_field("state")
    summary: RecombinationSummary = record_field("report")

    def edge_crossovers(self, edge: int) -> NDArray[np.float64]:
        return self.crossovers[self.crossover_offsets[edge] : self.crossover_offsets[edge + 1]]

    def edge_reported_intervals(self, edge: int) -> NDArray[np.int64]:
        return self.reported_intervals[self.crossover_offsets[edge] : self.crossover_offsets[edge + 1]]

    def edge_callable_spans(self, edge: int) -> NDArray[np.float64]:
        return self.callable_spans[self.callable_offsets[edge] : self.callable_offsets[edge + 1]]

    def __post_init__(self) -> None:
        freeze_record_arrays(self)
