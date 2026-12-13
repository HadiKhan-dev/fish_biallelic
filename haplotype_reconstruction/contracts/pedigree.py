"""Carry decision inputs and released pedigree calls across the fit-to-release seam.

Owns the pedigree decision records (PD01-PD27). No storage access or scoring is performed.
Method: docs/methods/pedigree.md#products-and-published-tables. Inputs are borrowed read-only; results own their arrays.
Ordered axes and roles are field metadata.
Stage decoding freezes arrays; scientific entry points never mutate borrowed inputs.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import Field, dataclass, fields
from typing import Any, ClassVar

import numpy as np

from ..core.errors import InputError
from ..core.ties import TieCounts
from .map_scale import MapScaleEstimate, MaterialChoice
from .roles import freeze_record_arrays, record_field, schema_field

M0, M1, M2 = 0, 1, 2
UNRESOLVED = NO_PARENT = -1
STATE_NAMES = ("zero_observed_parents", "one_observed_parent", "two_observed_parents")


@dataclass(frozen=True)
class CandidatePanel:
    """Genome-wide fixed M2 panel.

    trios:         int64 [T, 3] rows (child, first, second), first < second, sorted by child then pair;
                   the canonical retained pairs from the bounded genome-wide selective search.
    screen_scores: float64 [N, N] robust screen utility [child, parent]; -inf off the eligible edges.
    capped_children: the children whose admitted pairs exceeded PanelParameters.max_pairs_per_child (ascending); their
                   panel rows are the best pairs by bound gap, whole tie classes kept.
    """

    trios: np.ndarray = record_field("state", axes=("T", "3"), units="1", dtype="int64")
    screen_scores: np.ndarray = record_field("report", axes=("N", "N"), units="1", dtype="float64")
    capped_children: tuple[int, ...] = record_field("report", axes=("C",), units="1", dtype="int64", default=())
    schema: int = schema_field(1)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class LabelAllowances:
    """The run's own allowances for a wrong painted label, estimated once at the decision's start from the pairs its
    neutral fit links as parent and offspring, before any release decision (science.pedigree.allowances; 4.35).

    mismatch: the direction kernel's per-bin mismatch allowance and the family transmission vote's per-label floor
        delta: the kernel's own value on the linked pairs, on the stored grid (the posterior mode under the prior
        centred on the declared value, science.pedigree.allowances).
    pair_error: the relationship model's isolated error of a PAIR unit: (incompatible_bins + 1/2) /
        (chance_exposure + 1 / (2 d)), d the declared isolated error (the same prior).
    estimated: False when the run links no pair with known bins; both values are then the declared ones.
    linked_pairs, pair_bins, incompatible_bins, chance_exposure: the linked pairs, their bins with both released
        pairs known, those where the two share no local class (x), and the sum of 1 - q over the known bins.
    mismatch_grid, profile_log_likelihood: the grid and the linked pairs' profile log likelihood on it (each pair
        in its better orientation), relative to its maximum.
    refined_mismatch: the optimum of the parabola through the three grid values around the maximum (the grid's
        refinement check; equal to mismatch at an end of the grid).
    resolution_floor: 1 / (2 pair_bins), below which the linked pairs alone cannot resolve an allowance (half an
        event); reported, not applied: the prior keeps an unresolved estimate at the declared value."""

    mismatch: float = record_field("state", units="probability", dtype="float")
    pair_error: float = record_field("state", units="probability", dtype="float")
    estimated: bool = record_field("state", dtype="bool")
    linked_pairs: int = record_field("report", dtype="int")
    pair_bins: float = record_field("report", units="painting bins", dtype="float")
    incompatible_bins: float = record_field("report", units="painting bins", dtype="float")
    chance_exposure: float = record_field("report", units="painting bins", dtype="float")
    mismatch_grid: tuple[float, ...] = record_field("report", units="probability", dtype="tuple[float, ...]")
    profile_log_likelihood: tuple[float, ...] = record_field("report", units="nats", dtype="tuple[float, ...]")
    refined_mismatch: float = record_field("report", units="probability", dtype="float")
    resolution_floor: float = record_field("report", units="probability", dtype="float")


@dataclass(frozen=True)
class GenomeScores:
    """Decision input: the run's material units, summed from every informative contig's pieces (not a record).

    contigs: one name per material unit (H rows, "unit:<k>"); real_contigs: the informative contigs (C) in
    configured order. Each unit is consecutive working-map material of about 1 Morgan (MaterialParameters) and may
    straddle components and contigs; every array below carries the leading unit axis H.
    edges:   int64 [E, 2] the eligible (child, parent) edges, child-major with parents ascending
             (np.argwhere(eligibility.parents)). one, edge_matched and edge_exposed are float64 [H, E] on this
             axis.
    zero float64 [H, N]; two, pair_explained, pair_exposed float64 [H, T] (panel rows); total_bins float64 [H]
    (trapezoidal Morgan-weighted nominal painting bins conserving L / nominal_morgans, with genome-wide zero-span
    uniform fallback);
    informative_markers int64 [H]; junctions / callable_bins float64 [H, N]; junction_dyads int64 [D, 2] and
    transmission_log_likelihood float64 [H, D] in nats (sums of the pieces' per-bin increments);
    working_morgans float64 [H]: each unit's working length (Morgans of the configured working map: sum of
    -0.5 ln(1 - 2 theta) over its selector boundaries); it sets the unit's direction failure probability
    (orientation.unit_failure) and is reported.
    material_morgans: U, the working Morgans of the informative components.
    regime: "standard" or "low_material" (material.classify of regime_basis_morgans).
    regime_morgans: the Morgans the regime reads when the material choice applies the estimated map's regime
        (regimes.material_choice); NaN: U itself.
    pieces / piece_contig / piece_unit: every contig-component piece of the units (report and audit only).
    contig_*: per informative contig sums of the pieces (reports: evidence summary, painted junction rates).
    """

    sample_ids: tuple[str, ...] = record_field("obs", axes=(), units="1", dtype="tuple[str, ...]")
    contigs: tuple[str, ...] = record_field("obs", axes=(), units="1", dtype="tuple[str, ...]")
    panel: CandidatePanel = record_field("evidence", axes=(), units="1", dtype="CandidatePanel")
    edges: np.ndarray = record_field("evidence", axes=("E", "2"), units="1", dtype="int64")
    zero: np.ndarray = record_field("evidence", axes=("H", "N"), units="nats", dtype="float64")
    one: np.ndarray = record_field("evidence", axes=("H", "E"), units="nats", dtype="float64")
    two: np.ndarray = record_field("evidence", axes=("H", "T"), units="nats", dtype="float64")
    edge_matched: np.ndarray = record_field("evidence", axes=("H", "E"), units="painting bins", dtype="float64")
    edge_exposed: np.ndarray = record_field("evidence", axes=("H", "E"), units="painting bins", dtype="float64")
    pair_explained: np.ndarray = record_field("evidence", axes=("H", "T"), units="painting bins", dtype="float64")
    pair_exposed: np.ndarray = record_field("evidence", axes=("H", "T"), units="painting bins", dtype="float64")
    total_bins: np.ndarray = record_field("evidence", axes=("H",), units="painting bins", dtype="float64")
    junctions: np.ndarray = record_field("evidence", axes=("H", "N"), units="painting bins", dtype="float64")
    callable_bins: np.ndarray = record_field("evidence", axes=("H", "N"), units="painting bins", dtype="float64")
    informative_markers: np.ndarray = record_field("obs", axes=("H",), units="1", dtype="int64")
    junction_dyads: np.ndarray = record_field("evidence", axes=("D", "2"), units="1", dtype="int64")
    transmission_log_likelihood: np.ndarray = record_field("evidence", axes=("H", "D"), units="nats", dtype="float64")

    working_morgans: np.ndarray = record_field(
        "evidence", axes=("H",), units="Morgans", dtype="float64", kw_only=True
    )
    material_morgans: float = record_field("state", units="Morgans", dtype="float", kw_only=True)

    regime: str = record_field("state", dtype="str", default="standard", kw_only=True)
    regime_morgans: float = record_field("state", units="Morgans", dtype="float", default=float("nan"), kw_only=True)

    real_contigs: tuple[str, ...] = record_field("obs", dtype="tuple[str, ...]", default=(), kw_only=True)
    pieces: tuple[MapBlock, ...] = record_field("obs", dtype="tuple[MapBlock, ...]", default=(), kw_only=True)
    piece_contig: np.ndarray | None = record_field("obs", axes=("P",), dtype="int64", default=None, kw_only=True)
    piece_unit: np.ndarray | None = record_field("obs", axes=("P",), dtype="int64", default=None, kw_only=True)
    piece_bins: np.ndarray | None = record_field("obs", axes=("P",), dtype="int64", default=None, kw_only=True)
    piece_markers: np.ndarray | None = record_field("obs", axes=("P",), dtype="int64", default=None, kw_only=True)
    contig_junctions: np.ndarray | None = record_field(
        "report", axes=("C", "N"), dtype="float64", default=None, kw_only=True)
    contig_callable_bins: np.ndarray | None = record_field(
        "report", axes=("C", "N"), dtype="float64", default=None, kw_only=True)
    contig_total_bins: np.ndarray | None = record_field(
        "report", axes=("C",), dtype="float64", default=None, kw_only=True)
    contig_working_morgans: np.ndarray | None = record_field(
        "report", axes=("C",), units="Morgans", dtype="float64", default=None, kw_only=True)
    contig_markers: np.ndarray | None = record_field("report", axes=("C",), dtype="int64", default=None, kw_only=True)

    chromosome_summary: tuple[ChromosomeSummaryView, ...] = record_field(
        "obs", dtype="tuple[ChromosomeSummaryView, ...]", default=(), kw_only=True
    )
    # 4.35: the inputs of the run's own label allowances (science.pedigree.allowances), summed over units like every
    # piece field. transmission_grid float64 [H, D, G]: transmission_log_likelihood at each value of the mismatch
    # grid (numerical_parameters.DIRECTION_MISMATCH_GRID); pair_incompatible / pair_chance_exposure / pair_bins
    # float64 [H, D]: per dyad the bins where both released pairs are known and share no local class, the sum of
    # 1 - q over the bins where both are known (q the cohort chance of a shared class), and those bins' number.
    # None in fixtures without them and after the decision's start, which keeps only the selected blocks.
    transmission_grid: np.ndarray | None = record_field(
        "evidence", axes=("H", "D", "G"), units="nats", dtype="float64", default=None, kw_only=True)
    pair_incompatible: np.ndarray | None = record_field(
        "evidence", axes=("H", "D"), units="painting bins", dtype="float64", default=None, kw_only=True)
    pair_chance_exposure: np.ndarray | None = record_field(
        "evidence", axes=("H", "D"), units="painting bins", dtype="float64", default=None, kw_only=True)
    pair_bins: np.ndarray | None = record_field(
        "evidence", axes=("H", "D"), units="painting bins", dtype="float64", default=None, kw_only=True)
    # the allowances in force (None: fixtures without the grid; every consumer then reads its declared value)
    label_allowances: LabelAllowances | None = record_field(
        "state", dtype="LabelAllowances | None", default=None, kw_only=True)

    @property
    def regime_basis_morgans(self) -> float:
        """The Morgans the regime reads: regime_morgans when set, else U."""
        return float(self.material_morgans if np.isnan(self.regime_morgans) else self.regime_morgans)

    @property
    def informative_contigs(self) -> tuple[str, ...]:
        return self.real_contigs or self.contigs

    def edge_starts(self) -> np.ndarray:
        """int64 [N + 1]: child c's eligible edges are edges[starts[c]:starts[c + 1]] (parents ascending)."""
        return np.searchsorted(self.edges[:, 0], np.arange(len(self.sample_ids) + 1)).astype(np.int64)


@dataclass(frozen=True)
class PedigreeCalls:
    """One relationship view over the run's samples.

    state:   int8 [N] observed-parent count 0/1/2, or UNRESOLVED (-1).
    parents: int64 [N, 2] parent sample indices, NO_PARENT (-1) for an empty or unresolved slot;
             parent order is arbitrary (sample-array order of the configuration).
    status:  inference status per sample (e.g. "released_one_observed_parent").
    """

    state: np.ndarray = record_field("call", axes=("N",), units="1", dtype="int8")
    parents: np.ndarray = record_field("call", axes=("N", "2"), units="1", dtype="int64")
    status: tuple[str, ...] = record_field("call", axes=(), units="1", dtype="tuple[str, ...]")


@dataclass(frozen=True)
class ParentEdges:
    """Supported released parent -> child edges: the pedigree input of family phase and recombination.

    parents, children, slots: int64 [E]; ``slots`` is 0 for the child's Parent1 column, 1 for Parent2.
    Edges are ordered by child, then slot. An edge does not establish whether the child's other
    parent was sampled; unreleased candidates never appear.
    observed_parent_minimum / observed_parent_maximum: int64 [N] bounds of each sample's
    observed-parent count. A resolved count can exceed the number of named links when the second parent
    is identified only as a member of a set. Only the named links contribute to the phase identity.
    """

    sample_ids: tuple[str, ...] = record_field("obs", axes=(), units="1", dtype="tuple[str, ...]")
    parents: np.ndarray = record_field("call", axes=("Q",), units="1", dtype="int64")
    children: np.ndarray = record_field("call", axes=("Q",), units="1", dtype="int64")
    slots: np.ndarray = record_field("call", axes=("Q",), units="1", dtype="int64")
    observed_parent_minimum: np.ndarray = record_field("call", axes=("N",), units="1", dtype="int64")
    observed_parent_maximum: np.ndarray = record_field("call", axes=("N",), units="1", dtype="int64")

    @property
    def identity(self) -> str:
        """SHA-256 of the sample axis and the edge list (what conditioning depends on)."""
        digest = hashlib.sha256(json.dumps(list(self.sample_ids)).encode())
        for array in (self.parents, self.children, self.slots):
            digest.update(np.ascontiguousarray(array, dtype=np.int64).tobytes())
        return digest.hexdigest()


@dataclass(frozen=True)
class MaterialReach:
    """Informative working length and nominal units. No length cut values under budgeted release."""

    informative_morgans: float = record_field("obs", axes=(), units="Morgans", dtype="float")
    informative_units: int = record_field("obs", axes=(), units="1", dtype="int")
    regime: str = record_field("report", axes=(), units="1", dtype="str")
    assessable: bool = record_field("report", axes=(), units="1", dtype="bool")
    unit_morgans: float = record_field("report", axes=(), units="Morgans", dtype="float")
    assessable_morgans: float | None = record_field("report", axes=(), units="Morgans", dtype="float | None")
    standard_morgans: float | None = record_field("report", axes=(), units="Morgans", dtype="float | None")
    statement: str = record_field("report", axes=(), units="1", dtype="str")


@dataclass(frozen=True)
class Alternatives:
    """M0/M1/M2 configuration rows (A rows) grouped by child.

    rows:            int64 [A, 3] (child, parent, parent); NO_PARENT in empty slots. Per child: the M0
                     row, M1 rows (parents ascending), then M2 rows (panel order).
    states:          int8 [A] observed-parent count of each row.
    child_rows:      per sample, int64 row indices (empty for samples that are not targets).
    m0_row:          int64 [A] row index of the same child's M0 row.
    panel_row:       int64 [A] index of an M2 row in the panel trios, -1 for M0/M1 rows.
    log_likelihoods: float64 [C, A] per-chromosome composite log likelihood of each row.
    full_counts:     int64 [N, 3] eligible universe size per state (identity-prior denominator).
    scored_counts:   int64 [N, 3] rows actually scored per state (M2 is screened).
    """

    rows: np.ndarray = record_field("state", axes=("A", "3"), units="1", dtype="int64")
    states: np.ndarray = record_field("state", axes=("A",), units="1", dtype="int8")
    child_rows: tuple[np.ndarray, ...] = record_field("state", axes=("N", "A_child"), units="1", dtype="int64")
    m0_row: np.ndarray = record_field("state", axes=("A",), units="1", dtype="int64")
    panel_row: np.ndarray = record_field("state", axes=("A",), units="1", dtype="int64")
    log_likelihoods: np.ndarray = record_field("state", axes=("C", "A"), units="nats", dtype="float64")
    full_counts: np.ndarray = record_field("state", axes=("N", "3"), units="1", dtype="int64")
    scored_counts: np.ndarray = record_field("state", axes=("N", "3"), units="1", dtype="int64")

    @property
    def n_samples(self) -> int:
        return len(self.child_rows)

@dataclass(frozen=True)
class JunctionEvidence:
    """Per-unit painted junction data of the material units (weight independent).

    junctions:     float64 [H, N] minimum founder switches of each painting.
    callable_bins: float64 [H, N] observed haplotype-bin labels behind them.
    total_bins:    float64 [H] painting bins (two haplotypes each).
    pair_child, pair_parent: int64 [U] the unordered dyads with both directions oriented, as (larger index,
                   smaller index) like the old [child, parent] (parent < child) triangle.
    pair_log_odds: float64 [H, U] per-unit log odds of pair_parent -> pair_child against the reverse, each unit
                   mixed with its own painting-failure probability (orientation.unit_failure, DESIGN_417 D8);
                   ``compared`` bool [H, U] marks entries with evidence. Computed once; resamples only reweight
                   it. Stored per dyad, not as [H, N, N] triangles.
    window:        int64 [H] the direction window of each unit (consecutive windows of
                   DirectionParameters.window_morgans of the unit axis), or None when the window cap is off;
                   window_cap: the cap (nats) on each window's summed log odds.
    reliability:   the run's share of decisive unit contrasts that come from the transmitting meiosis (rho; 1 states
                   every decisive contrast informative); coin_share: the run's share of linked pairs whose units are
                   fair coins (eta). Both are posterior means of the run's own linked pairs
                   (orientation.direction_model), estimated once on the full data; reference_pairs and
                   reference_units count the pairs and compared units they rest on. pair_failure: the pair-level
                   failure probability of the family term (DirectionParameters.pair_failure_probability), which the
                   coin mixture of a fit needs.
    pair_log_cosh: float64 [H, U] log cosh(pair_log_odds / 2), zero where not compared: with pair_log_odds it gives
                   each weighted fit the two orientations' log likelihoods against a coin. Derived (not stored).
    """

    junctions: np.ndarray = record_field("evidence", axes=("H", "N"), units="painting bins", dtype="float64")
    callable_bins: np.ndarray = record_field("evidence", axes=("H", "N"), units="painting bins", dtype="float64")
    total_bins: np.ndarray = record_field("evidence", axes=("H",), units="painting bins", dtype="float64")
    pair_child: np.ndarray = record_field("evidence", axes=("U",), units="1", dtype="int64")
    pair_parent: np.ndarray = record_field("evidence", axes=("U",), units="1", dtype="int64")
    pair_log_odds: np.ndarray = record_field("evidence", axes=("H", "U"), units="nats", dtype="float64")
    compared: np.ndarray = record_field("evidence", axes=("H", "U"), units="1", dtype="bool")
    window: np.ndarray | None = record_field("evidence", axes=("H",), units="1", dtype="int64", default=None)
    window_cap: float = record_field("evidence", units="nats", dtype="float", default=float("inf"))
    reliability: float = record_field("state", units="probability", dtype="float", default=1.0)
    coin_share: float = record_field("state", units="probability", dtype="float", default=0.0)
    pair_failure: float = record_field("state", units="probability", dtype="float", default=0.0)
    reference_pairs: int = record_field("evidence", units="1", dtype="int", default=0)
    reference_units: int = record_field("evidence", units="1", dtype="int", default=0)
    pair_log_cosh: np.ndarray | None = record_field(
        "evidence", axes=("H", "U"), units="nats", dtype="float64", stored=False, default=None
    )


@dataclass(frozen=True)
class Orientation:
    """Direction evidence of one (re)weighted fit.

    order_probability: float64 [N, N] [child, parent] paired junction-density contrast in [0, 1]
                       (0.5 = no information); orders the graph search, reported, never scored.
    log_odds:          float64 [N, N] [child, parent] weighted sum of the chromosome log odds of
                       parent -> child against child -> parent (antisymmetric); score evidence.
    adjusted_burden:   float64 [N] weighted junctions / callability fraction (report).
    callability:       float64 [N] weighted callable bins / (2 x weighted total bins) (report).
    """

    order_probability: np.ndarray = record_field("state", axes=("N", "N"), units="1", dtype="float64")
    log_odds: np.ndarray = record_field("state", axes=("N", "N"), units="nats", dtype="float64")
    adjusted_burden: np.ndarray = record_field("state", axes=("N",), units="1", dtype="float64")
    callability: np.ndarray = record_field("state", axes=("N",), units="1", dtype="float64")


@dataclass(frozen=True)
class ExposureEvidence:
    """Posterior-expected exposure of every eligible edge and panel pair, per material unit.

    edge_exposed: float64 [H, E] on the eligible edges (GenomeScores.edges); pair_exposed: float64 [H, T];
    total_bins: float64 [H].
    edge_present / pair_present: uint64 [W, E] / [W, T] packed per-unit flags of
    exposure > 0 and >= the minimum bins (W = ceil(H / 64)); a fit counts the distinct exposed units it holds
    (each unit counts one, DESIGN_417 D2).
    row_edges: int64 [A, 2] edge-axis positions of each configuration row's (child, parent) edges, one per
    parent slot; -1 for an empty slot.
    """

    edge_exposed: np.ndarray = record_field("evidence", axes=("H", "E"), units="painting bins", dtype="float64")
    pair_exposed: np.ndarray = record_field("evidence", axes=("H", "T"), units="painting bins", dtype="float64")
    total_bins: np.ndarray = record_field("evidence", axes=("H",), units="painting bins", dtype="float64")
    edge_present: np.ndarray = record_field("evidence", axes=("ceil(H/64)", "E"), units="1", dtype="uint64")
    pair_present: np.ndarray = record_field("evidence", axes=("ceil(H/64)", "T"), units="1", dtype="uint64")
    row_edges: np.ndarray = record_field("evidence", axes=("A", "2"), units="1", dtype="int64")


@dataclass(frozen=True)
class OmissionTotals:
    """One set of full-data unit totals for linear leave-one-unit-out (LOBO) aggregation; edge_units /
    pair_units count the exposed units."""
    genetic: np.ndarray = record_field("evidence", axes=("A",), units="nats", dtype="float64")
    edge_exposed: np.ndarray = record_field("evidence", axes=("E",), dtype="float64")
    pair_exposed: np.ndarray = record_field("evidence", axes=("T",), dtype="float64")
    total_bins: float = record_field("evidence", dtype="float")
    edge_units: np.ndarray = record_field("evidence", axes=("E",), dtype="float64")
    pair_units: np.ndarray = record_field("evidence", axes=("T",), dtype="float64")
    junctions: np.ndarray = record_field("evidence", axes=("N",), dtype="float64")
    callable_bins: np.ndarray = record_field("evidence", axes=("N",), dtype="float64")
    pair_log_odds: np.ndarray = record_field("evidence", axes=("U",), dtype="float64")
    order_statistics: np.ndarray = record_field("evidence", axes=("N", "N", "4"), dtype="float64")
    pair_log_cosh: np.ndarray | None = record_field(
        "evidence", axes=("U",), units="nats", dtype="float64", stored=False, default=None
    )


@dataclass(frozen=True)
class DecisionInputs:
    """What every weighted fit reads; shared read-only with resampling workers."""

    alternatives: Alternatives = record_field("evidence", axes=(), units="1", dtype="Alternatives")
    exposure: ExposureEvidence = record_field("evidence", axes=(), units="1", dtype="ExposureEvidence")
    junctions: JunctionEvidence = record_field("evidence", axes=(), units="1", dtype="JunctionEvidence")
    regime: str = record_field("state", dtype="str", default="standard")
    omission_totals: OmissionTotals | None = record_field("evidence", dtype="OmissionTotals | None", default=None)
    # sample indices in sorted-identifier order: the birth-order chain draws its permutations over them
    # (order.chain_draws)
    sample_order: np.ndarray = record_field("state", axes=("N",), units="1", dtype="int64", kw_only=True)


@dataclass(frozen=True)
class Selection:
    """Decisions of one fit over the N samples (A configuration rows).

    state_log_evidence, state_scores (+ log prior), state_support (softmax): float64 [N, 3].
    decision_scores: float64 [A] state score + identity score - the state's best identity score.
    priors: float64 [N, 3] fixed state priors used.
    local_state int8 [N], local_row int64 [N]: marginal winners (UNRESOLVED / -1 = none).
    graph_row int64 [N]: the joint (acyclic) read (-1 = none); order_restricted bool [N]: children on a cycle of the
    local choices, whose joint read is restricted to the consensus birth order; direction_resolved bool [N];
    role_probability float64 [N] (NaN without a graph row).
    state_margin, identity_margin float64 [N] (identity NaN unless the state was resolved).
    unresolved_reason: per sample None or the reason no local configuration was chosen.
    """

    state_log_evidence: np.ndarray = record_field("state", axes=("N", "3"), units="nats", dtype="float64")
    state_scores: np.ndarray = record_field("state", axes=("N", "3"), units="nats", dtype="float64")
    state_support: np.ndarray = record_field("state", axes=("N", "3"), units="1", dtype="float64")
    decision_scores: np.ndarray = record_field("state", axes=("A",), units="nats", dtype="float64")
    priors: np.ndarray = record_field("state", axes=("N", "3"), units="1", dtype="float64")
    local_state: np.ndarray = record_field("state", axes=("N",), units="1", dtype="int8")
    local_row: np.ndarray = record_field("state", axes=("N",), units="1", dtype="int64")
    graph_row: np.ndarray = record_field("state", axes=("N",), units="1", dtype="int64")
    order_restricted: np.ndarray = record_field("state", axes=("N",), units="1", dtype="bool")
    direction_resolved: np.ndarray = record_field("state", axes=("N",), units="1", dtype="bool")
    role_probability: np.ndarray = record_field("state", axes=("N",), units="1", dtype="float64")
    state_margin: np.ndarray = record_field("state", axes=("N",), units="nats", dtype="float64")
    identity_margin: np.ndarray = record_field("state", axes=("N",), units="nats", dtype="float64")
    unresolved_reason: tuple[str | None, ...] = record_field(
        "state", axes=(), units="1", dtype="tuple[str | None, ...]"
    )


@dataclass(frozen=True)
class EdgeCounts:
    """Integer counts per (child, parent) edge named by some configuration row, read as ``counts[child, parent]``
    (0 for an edge no row names). keys int64 [E] sorted child * N + parent; values int64 [E] (one value per edge)."""

    keys: np.ndarray = record_field("call", axes=("Q",), units="1", dtype="int64")
    values: np.ndarray = record_field("call", axes=("Q",), units="1", dtype="int64")
    samples: int = record_field("call", axes=(), units="1", dtype="int")

    def __getitem__(self, edge: tuple[int, int]) -> int:
        child, parent = edge
        key = int(child) * self.samples + int(parent)
        index = int(np.searchsorted(self.keys, key))
        return int(self.values[index]) if index < len(self.keys) and self.keys[index] == key else 0


@dataclass(frozen=True)
class SupportCounts:
    """Integer counts over resampled fits.

    local_configuration / graph_configuration int64 [A]: fits whose local / graph row is the row.
    local_state int64 [N, 3]: fits calling each marginal state.
    local_parent / graph_parent EdgeCounts: fits whose local / graph row names [child, parent].
    fits: number of fits (the denominator).
    """

    local_configuration: np.ndarray = record_field("call", axes=("A",), units="1", dtype="int64")
    graph_configuration: np.ndarray = record_field("call", axes=("A",), units="1", dtype="int64")
    local_state: np.ndarray = record_field("call", axes=("N", "3"), units="1", dtype="int64")
    local_parent: EdgeCounts = record_field("call", axes=(), units="1", dtype="EdgeCounts")
    graph_parent: EdgeCounts = record_field("call", axes=(), units="1", dtype="EdgeCounts")
    fits: int = record_field("call", axes=(), units="1", dtype="int")

    @classmethod
    def zeros(cls, n_alternatives: int, n_samples: int, edges: np.ndarray) -> SupportCounts:
        return cls(
            np.zeros(n_alternatives, np.int64),
            np.zeros(n_alternatives, np.int64),
            np.zeros((n_samples, 3), np.int64),
            EdgeCounts(edges, np.zeros(len(edges), np.int64), n_samples),
            EdgeCounts(edges, np.zeros(len(edges), np.int64), n_samples),
            0,
        )

    def fraction(self, count: int) -> float:
        """count / fits; 0 without fits."""
        return float(count / self.fits) if self.fits > 0 else 0.0


@dataclass(frozen=True)
class Resampling:
    bootstrap: SupportCounts = record_field("call", axes=(), units="1", dtype="SupportCounts")
    loco: SupportCounts = record_field("call", axes=(), units="1", dtype="SupportCounts")
    multiplicities: np.ndarray = record_field("call", axes=("R", "C"), units="1", dtype="float64")
    worker_count: int = record_field("diagnostic", axes=(), units="1", dtype="int")
    # resampled fits (counted with their draws) whose local choices formed a cycle: the joint read restricted the
    # children on cycles to the fit's consensus birth order
    bootstrap_order_restricted: int = record_field("diagnostic", dtype="int", default=0, kw_only=True)
    loco_order_restricted: int = record_field("diagnostic", dtype="int", default=0, kw_only=True)


@dataclass(frozen=True)
class ChildEvidence:
    """Per-child quantities the release rules read (N samples; NaN where undefined).

    local_parents / graph_parents: int64 [N, 2] parents of the local / graph row (NO_PARENT).
    graph_state: int8 [N]; graph_conflict: bool [N] (the joint read's row differs from the local row).
    informative_units: float64 [N] map units of the chromosomes whose own evidence picks a unique state.
    state_bootstrap / state_loco: support of the local state.
    configuration_*: support of the local row as local / graph configuration.
    parent_bootstrap / parent_loco: float64 [N, 2] local-parent support per slot.
    graph_parent_bootstrap / graph_parent_loco: float64 [N, 2] graph-parent support per slot.
    graph_configuration_bootstrap / _loco: support of the graph row as graph configuration.
    orientation_resolved: bool [N, 2] per local parent slot (True for empty slots).
    """

    local_parents: np.ndarray = record_field("state", axes=("N", "2"), units="1", dtype="int64")
    graph_parents: np.ndarray = record_field("state", axes=("N", "2"), units="1", dtype="int64")
    graph_state: np.ndarray = record_field("state", axes=("N",), units="1", dtype="int8")
    graph_conflict: np.ndarray = record_field("state", axes=("N",), units="1", dtype="bool")
    informative_units: np.ndarray = record_field("state", axes=("N",), units="1", dtype="float64")
    state_bootstrap: np.ndarray = record_field("state", axes=("N",), units="1", dtype="float64")
    state_loco: np.ndarray = record_field("state", axes=("N",), units="1", dtype="float64")
    configuration_bootstrap: np.ndarray = record_field("state", axes=("N",), units="1", dtype="float64")
    configuration_loco: np.ndarray = record_field("state", axes=("N",), units="1", dtype="float64")
    configuration_graph_bootstrap: np.ndarray = record_field("state", axes=("N",), units="1", dtype="float64")
    configuration_graph_loco: np.ndarray = record_field("state", axes=("N",), units="1", dtype="float64")
    parent_bootstrap: np.ndarray = record_field("state", axes=("N", "2"), units="1", dtype="float64")
    parent_loco: np.ndarray = record_field("state", axes=("N", "2"), units="1", dtype="float64")
    graph_parent_bootstrap: np.ndarray = record_field("state", axes=("N", "2"), units="1", dtype="float64")
    graph_parent_loco: np.ndarray = record_field("state", axes=("N", "2"), units="1", dtype="float64")
    graph_configuration_bootstrap: np.ndarray = record_field("state", axes=("N",), units="1", dtype="float64")
    graph_configuration_loco: np.ndarray = record_field("state", axes=("N",), units="1", dtype="float64")
    orientation_resolved: np.ndarray = record_field("state", axes=("N", "2"), units="1", dtype="bool")


@dataclass(frozen=True)
class ConfigurationCalls:
    """Exact configurations for the released pedigree or the complete DAG view.

    Both views carry the state int8 [N] (UNRESOLVED), row int64 [N] (-1 if identity is unresolved)
    and status tuple[str]. Released calls also carry state_pass, identity_pass and orientation_withheld
    bool [N] and parent_flags bool [N, 2] for resampling stability and orientation of each local parent slot.
    """

    state: np.ndarray = record_field("call", axes=("N",), units="1", dtype="int8")
    row: np.ndarray = record_field("call", axes=("N",), units="1", dtype="int64")
    status: tuple[str, ...] = record_field("call", axes=(), units="1", dtype="tuple[str, ...]")
    state_pass: np.ndarray | None = record_field("call", axes=("N",), units="1", dtype="bool", default=None)
    identity_pass: np.ndarray | None = record_field("call", axes=("N",), units="1", dtype="bool", default=None)
    orientation_withheld: np.ndarray | None = record_field("call", axes=("N",), units="1", dtype="bool", default=None)
    parent_flags: np.ndarray | None = record_field("call", axes=("N", "2"), units="1", dtype="bool", default=None)


@dataclass(frozen=True)
class PartialEdges:
    """Edge-level pedigree release.

    parents int64 [N, 2] released or exact-configuration parents per slot (NO_PARENT otherwise);
    supported bool [N, 2]; exact bool [N] (exact configuration released); count_minimum /
    count_maximum int64 [N] observed-parent count bounds; state int8 [N] (from the exact view);
    status tuple[str]; release_evidence tuple[str] ("unit_resampling" or, after the
    full-marker release, "mendelian_exclusion_and_supported_direction").
    """

    parents: np.ndarray = record_field("call", axes=("N", "2"), units="1", dtype="int64")
    supported: np.ndarray = record_field("call", axes=("N", "2"), units="1", dtype="bool")
    exact: np.ndarray = record_field("call", axes=("N",), units="1", dtype="bool")
    count_minimum: np.ndarray = record_field("call", axes=("N",), units="1", dtype="int64")
    count_maximum: np.ndarray = record_field("call", axes=("N",), units="1", dtype="int64")
    state: np.ndarray = record_field("call", axes=("N",), units="1", dtype="int8")
    status: tuple[str, ...] = record_field("call", axes=(), units="1", dtype="tuple[str, ...]")
    release_evidence: tuple[str, ...] = record_field("call", axes=(), units="1", dtype="tuple[str, ...]")


@dataclass(frozen=True)
class CandidateSets:
    """Released candidate sets: parents [N, 2] (supported singletons), side candidates and the
    configuration candidates (tuples of sample indices), exact flags and statuses."""

    parents: np.ndarray = record_field("report", axes=("N", "2"), units="1", dtype="int64")
    side_candidates: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = record_field(
        "report", axes=(), units="1", dtype="tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]"
    )
    configurations: tuple[tuple[tuple[int, ...], ...], ...] = record_field(
        "report", axes=(), units="1", dtype="tuple[tuple[tuple[int, ...], ...], ...]"
    )
    exact: np.ndarray = record_field("report", axes=("N",), units="1", dtype="bool")
    status: tuple[str, ...] = record_field("report", axes=(), units="1", dtype="tuple[str, ...]")


@dataclass(frozen=True)
class CountDiagnostic:
    """One target child's count evidence, using sample indices instead of report labels."""

    child: int = record_field("state", dtype="int")
    eligible_candidates: int = record_field("state", units="count", dtype="int")
    compatible: tuple[int, ...] = record_field("state", dtype="tuple[int, ...]")
    reverse: tuple[int, ...] = record_field("state", dtype="tuple[int, ...]")
    remaining: tuple[int, ...] = record_field("state", dtype="tuple[int, ...]")
    weakest_log_e: float = record_field("report", units="nats", dtype="float")
    threshold_log_e: float = record_field("state", units="nats", dtype="float")
    complete_evidence: bool = record_field("state", dtype="bool")
    released: bool = record_field("call", dtype="bool")
    uses_supported_directions: bool = record_field("state", dtype="bool")
    weakest_lower: float | None = record_field("report", units="nats", dtype="float | None", default=None)
    weakest_upper: float | None = record_field("report", units="nats", dtype="float | None", default=None)
    weakest_exact: bool | None = record_field("report", dtype="bool | None", default=None)


@dataclass(frozen=True)
class CountRelease:
    """Result of the full-marker release.

    calls / partial: the final released views (released children: row = the complete graph row,
    status "fixed_genome_directed_exclusion", release evidence
    "mendelian_exclusion_and_supported_direction"); released bool [N]; kept: per child the
    remaining candidate (0 or 1 sample index). ``records``: one typed record per target child.
    dyads / log_e / observed_sites: the evidence used (possibly empty).
    """

    calls: ConfigurationCalls = record_field("call", axes=(), units="1", dtype="ConfigurationCalls")
    partial: PartialEdges = record_field("call", axes=(), units="1", dtype="PartialEdges")
    released: np.ndarray = record_field("call", axes=("N",), units="1", dtype="bool")
    kept: tuple[tuple[int, ...], ...] = record_field("call", axes=(), units="1", dtype="tuple[tuple[int, ...], ...]")
    records: tuple[CountDiagnostic, ...] = record_field("state", dtype="tuple[CountDiagnostic, ...]")
    dyads: np.ndarray = record_field("call", axes=("D", "2"), units="1", dtype="int64")
    log_e: np.ndarray = record_field("call", axes=("D",), units="nats", dtype="float64")
    observed_sites: np.ndarray = record_field("obs", axes=("D",), units="1", dtype="int64")
    log_e_upper: np.ndarray | None = record_field("call", axes=("D",), units="nats", dtype="float64", default=None)
    certifiable: np.ndarray | None = record_field("call", axes=("D",), dtype="bool", default=None)


@dataclass(frozen=True)
class Decision:
    """Everything the release, exclusion and report steps read.

    scores: genome-floor transformed chromosome scores; inputs: the fit inputs;
    full / orientation / adjusted (state, identity scores) / trace: the
    full-data fit and its per-row terms.
    informative: int64 [N] material units whose own evidence picks a unique state; informative_units: float64 [N]
    the same count (read by the release rules: each unit counts one); informative_morgans: float64 [N] those units'
    working Morgans (reported).
    """

    scores: GenomeScores = record_field("state", axes=(), units="1", dtype="GenomeScores")
    eligibility: ParentEligibility = record_field("state", axes=(), units="1", dtype="ParentEligibility")
    inputs: DecisionInputs = record_field("state", axes=(), units="1", dtype="DecisionInputs")
    full: Selection = record_field("state", axes=(), units="1", dtype="Selection")
    orientation: Orientation = record_field("state", axes=(), units="1", dtype="Orientation")
    adjusted: tuple[np.ndarray, np.ndarray] = record_field(
        "state", axes=("score_kind", "A"), units="nats", dtype="float64"
    )
    trace: DecisionTrace = record_field("state", dtype="DecisionTrace")
    resampling: Resampling = record_field("state", axes=(), units="1", dtype="Resampling")
    informative: np.ndarray = record_field("state", axes=("N",), units="1", dtype="int64")
    evidence: ChildEvidence = record_field("state", axes=(), units="1", dtype="ChildEvidence")
    calls: ConfigurationCalls = record_field("state", axes=(), units="1", dtype="ConfigurationCalls")
    complete: ConfigurationCalls = record_field("state", axes=(), units="1", dtype="ConfigurationCalls")
    partial: PartialEdges = record_field("state", axes=(), units="1", dtype="PartialEdges")
    candidates: CandidateSets = record_field("state", axes=(), units="1", dtype="CandidateSets")
    reach: MaterialReach = record_field("state", axes=(), units="1", dtype="MaterialReach")
    birth_order: BirthOrderRecord = record_field("state", axes=(), units="1", dtype="BirthOrderRecord")
    tie_events: TieCounts = record_field("diagnostic", dtype="TieCounts")
    informative_units: np.ndarray = record_field("state", axes=("N",), units="units", dtype="float64")
    informative_morgans: np.ndarray = record_field("report", axes=("N",), units="Morgans", dtype="float64")

    @property
    def alternatives(self) -> Alternatives:
        return self.inputs.alternatives


@dataclass(frozen=True)
class EdgeFamily:
    """The members of one released edge's test (sample indices): ``supported`` = c's whole relatedness family
    without c and p; ``dropped`` = (member, reason) pairs; ``tested`` = the remaining members."""

    parent: int = record_field("state", axes=(), units="1", dtype="int")
    child: int = record_field("state", axes=(), units="1", dtype="int")
    supported: tuple[int, ...] = record_field("state", axes=(), units="1", dtype="tuple[int, ...]")
    dropped: tuple[tuple[int, str], ...] = record_field(
        "state", axes=(), units="1", dtype="tuple[tuple[int, str], ...]"
    )
    tested: tuple[int, ...] = record_field("state", axes=(), units="1", dtype="tuple[int, ...]")

    ring: tuple[int, ...] = record_field("state", units="1", dtype="tuple[int, ...]", default=())


@dataclass(frozen=True)
class GuardVote:
    """One edge's final relationship evidence and irreversible withdrawal (PD23)."""

    family: EdgeFamily = record_field("state", dtype="EdgeFamily")
    set_aside: int = record_field("state", units="count", dtype="int")
    against: int = record_field("state", units="count", dtype="int")
    supporting: int = record_field("state", units="count", dtype="int")
    pair_score: float = record_field("evidence", units="nats", dtype="float64")
    family_score: float = record_field("evidence", units="nats", dtype="float64")
    score: float = record_field("evidence", units="nats", dtype="float64")
    relationship_basis: str = record_field("call", dtype="str")
    call: str = record_field("call", dtype="str")
    evidence_call: str = record_field("call", dtype="str")
    withdrawal_iteration: int = record_field("state", dtype="int")
    withholding_basis: str = record_field("state", dtype="str")
    # PD29 family transmission vote on edges the relationship guard retained ("" on edges it withheld): witnesses
    # retained for the test, scored 1-Morgan segments, the robust statistic and the alternative it was taken against.
    transmission_call: str = record_field("call", dtype="str", default="", kw_only=True)
    transmission_witnesses: int = record_field("state", units="count", dtype="int", default=0, kw_only=True)
    transmission_segments: int = record_field("state", units="count", dtype="int", default=0, kw_only=True)
    transmission_score: float = record_field("evidence", units="nats", dtype="float64", default=0.0, kw_only=True)
    transmission_alternative: str = record_field("state", dtype="str", default="", kw_only=True)


@dataclass(frozen=True)
class SibshipPrior:
    """PD23: the run's empirical-Bayes full-sib share of the guard's witnesses, a non-decreasing step function of
    support (science.pedigree.sibship). Blocks in increasing support; block k holds the checked witness pairs with
    support in [support_lower[k], support_upper[k]] and applies from support_lower[k] up to the next block's lower end
    (the first block also below it). No block (no nonzero signed family check in the run): a witness of support s
    (the relatedness stage's share of its ``support_units`` support units on which the family is the best placement)
    has the rule-of-succession share (s U + 1) / (U + 2), U = support_units."""

    support_lower: np.ndarray = record_field("evidence", axes=("K",), units="share", dtype="float64")
    support_upper: np.ndarray = record_field("evidence", axes=("K",), units="share", dtype="float64")
    pairs: np.ndarray = record_field("evidence", axes=("K",), units="count", dtype="int64")
    passes: np.ndarray = record_field("evidence", axes=("K",), units="count", dtype="float64")
    probability: np.ndarray = record_field("evidence", axes=("K",), units="probability", dtype="float64")
    support_units: int = record_field("evidence", axes=(), units="count", dtype="int")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class GuardRecord:
    """Final sibling-guard votes, in the input edge order, and the witness prior of the final pass; no report
    tables."""

    votes: tuple[GuardVote, ...] = record_field("state", axes=(), units="1", dtype="tuple[GuardVote, ...]")
    cleaning_iterations: int = record_field("state", axes=(), units="1", dtype="int")
    cleaning_converged: bool = record_field("state", axes=(), units="1", dtype="bool")
    cleaning_iteration_bound: int = record_field("state", axes=(), units="1", dtype="int")
    sibship: SibshipPrior = record_field("evidence", axes=(), units="1", dtype="SibshipPrior")

    @property
    def withheld(self) -> frozenset[tuple[int, int]]:
        return frozenset((v.family.parent, v.family.child) for v in self.votes if v.call == "withheld")


@dataclass(frozen=True)
class Pedigree:
    """Atomic schema-15 pedigree. Calls resolve entire configurations. Edges include confirmed individuals
    and the bounds on the observed count. Set assertions are accessible as ``second_parent_sets``."""

    sample_ids: tuple[str, ...] = record_field("obs", axes=(), units="1", dtype="tuple[str, ...]")
    contigs: tuple[str, ...] = record_field("obs", axes=(), units="1", dtype="tuple[str, ...]")
    informative_contigs: tuple[str, ...] = record_field("obs", axes=(), units="1", dtype="tuple[str, ...]")
    omitted: dict[str, str] = record_field("call", axes=(), units="1", dtype="dict[str, str]")
    calls: PedigreeCalls = record_field("call", axes=(), units="1", dtype="PedigreeCalls")
    edges: ParentEdges = record_field("call", axes=(), units="1", dtype="ParentEdges")
    complete: PedigreeCalls = record_field("call", axes=(), units="1", dtype="PedigreeCalls")
    reach: MaterialReach = record_field("report", axes=(), units="1", dtype="MaterialReach")
    eligibility: EligibilityRecord = record_field("state", axes=(), units="1", dtype="EligibilityRecord")
    panel: CandidatePanel | None = record_field("state", axes=(), units="1", dtype="CandidatePanel | None")
    support: SupportRecord | None = record_field("call", axes=(), units="1", dtype="SupportRecord | None")
    sibling_guard: GuardRecord | None = record_field("call", axes=(), units="1", dtype="GuardRecord | None")
    views: PedigreeViews = record_field("report", dtype="PedigreeViews", kw_only=True)
    birth_order: BirthOrderRecord | None = record_field("state", dtype="BirthOrderRecord | None", kw_only=True)
    guard_summary: GuardSummary | None = record_field("report", dtype="GuardSummary | None", kw_only=True)
    exclusion: ExclusionSummary = record_field("state", dtype="ExclusionSummary", kw_only=True)
    retained: PedigreeRetained | None = record_field("state", dtype="PedigreeRetained | None", kw_only=True)
    reports_complete: bool = record_field("diagnostic", dtype="bool", kw_only=True)
    regime: str = record_field("state", dtype="str", default="standard", kw_only=True)
    material: MaterialChoice | None = record_field("report", dtype="MaterialChoice | None", default=None, kw_only=True)
    map_scale: MapScaleEstimate | None = record_field(
        "report", dtype="MapScaleEstimate | None", default=None, kw_only=True
    )
    # 4.35: the run's own label allowances (None: a run that scored no grid, or a not-assessable run)
    label_allowances: LabelAllowances | None = record_field(
        "report", dtype="LabelAllowances | None", default=None, kw_only=True
    )
    schema: int = schema_field(15)

    @property
    def second_parent_sets(self) -> tuple[SecondParentSet, ...]:
        """Joint assertions with indices on sample_ids. These alternatives are never extra phase links."""
        return self.views.second_parent_sets


@dataclass(frozen=True)
class PedigreeResult:
    """Released science plus explicit pre-guard state used by report projections."""

    pedigree: Pedigree = record_field("state", axes=(), units="1", dtype="Pedigree")
    decision: Decision = record_field("state", axes=(), units="1", dtype="Decision")
    count_release: CountRelease = record_field("state", axes=(), units="1", dtype="CountRelease")
    orientation_ranks: np.ndarray = record_field("state", axes=("N",), units="1", dtype="int64")
    exclusion_summary: ExclusionSummary = record_field("state", axes=(), units="1", dtype="ExclusionSummary")


POLICY = "every_sequenced_sample"


@dataclass(frozen=True)
class ParentEligibility:
    """The candidate universe over the ordered sample axis (never parentage truth).

    sample_ids: ordered sample IDs, identical to the run's sample axis (N).
    children:   bool [N]; samples whose observed parents are inferred (every sample).
    parents:    bool [N, N]; [child, parent] admissible M1 edges (every pair of distinct samples).
    """

    sample_ids: tuple[str, ...] = record_field("obs", axes=(), units="1", dtype="tuple[str, ...]")
    children: np.ndarray = record_field("state", axes=("N",), units="1", dtype="bool")
    parents: np.ndarray = record_field("state", axes=("N", "N"), units="1", dtype="bool")

    @classmethod
    def unrestricted(cls, sample_ids: Sequence[str]) -> ParentEligibility:
        """Every sample is a target and every other sample a candidate."""
        samples = tuple(str(value) for value in sample_ids)
        if len(samples) != len(set(samples)):
            raise InputError("sample IDs must be unique")
        n = len(samples)
        children = np.ones(n, dtype=np.bool_)
        parents = ~np.eye(n, dtype=np.bool_)
        children.setflags(write=False)
        parents.setflags(write=False)
        return cls(samples, children, parents)

    # ---------------------------------------------------------------- queries
    def pair_allowed(self, child: int, first: int, second: int) -> bool:
        """Exact M2 membership of one unordered pair."""
        return first != second and bool(self.parents[child, first] and self.parents[child, second])

    def pair_mask(self, child: int | np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """Vectorised ``pair_allowed``."""
        return (first != second) & self.parents[child, first] & self.parents[child, second]

    def parent_counts(self) -> np.ndarray:
        """int64 [N]: eligible M1 candidates per sample."""
        return np.count_nonzero(self.parents, axis=1).astype(np.int64)

    def pair_counts(self) -> np.ndarray:
        """int64 [N]: size of each sample's unordered M2 universe (the identity-prior denominator)."""
        counts = self.parent_counts()
        return counts * (counts - 1) // 2

    def identity(self) -> str:
        """SHA-256 of the universe and its masks (a cache identity, not an integrity check)."""
        fields = {"sample_ids": list(self.sample_ids), "policy": POLICY}
        digest = hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode())
        for name, array in (("children", self.children), ("parents", self.parents)):
            digest.update(name.encode())
            digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
            digest.update(array.tobytes())
        return digest.hexdigest()

    def summary(self) -> EligibilityRecord:
        """Small JSON-safe counts for the product and reports."""
        targets = np.flatnonzero(self.children)
        parent_counts = self.parent_counts()[targets]
        pair_counts = self.pair_counts()[targets]
        return EligibilityRecord(
            policy=POLICY,
            sample_count=len(self.sample_ids),
            eligible_child_count=int(len(targets)),
            candidate_parent_sample_count=int(np.count_nonzero(np.any(self.parents, axis=0))),
            minimum_parent_candidates_per_target=int(parent_counts.min()) if len(targets) else 0,
            maximum_parent_candidates_per_target=int(parent_counts.max(initial=0)),
            minimum_parent_pairs_per_target=int(pair_counts.min()) if len(targets) else 0,
            maximum_parent_pairs_per_target=int(pair_counts.max(initial=0)),
            individual_parentage_ground_truth=False,
            sample_metadata=False,
            parent_slot_basis=(
                "unordered: canonical order by observed sites per contig, then sample name; "
                "no sex is recorded or inferred"
            ),
        )


class SummaryMapping(Mapping[str, object]):
    """Named dataclass fields exposed to existing table renderers; absent optional fields stay absent."""

    # Dataclass subclasses supply the schema; the mixin is not itself a product record.
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    def __getitem__(self, key: str) -> object:
        if key not in {f.name for f in fields(self)} or getattr(self, key) is None:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return (f.name for f in fields(self) if getattr(self, f.name) is not None)

    def __len__(self) -> int:
        return sum(getattr(self, f.name) is not None for f in fields(self))


@dataclass(frozen=True)
class BirthOrderRecord(SummaryMapping):
    """The birth-order layer's sampler settings, the full fit's chain diagnostics and the joint read's use
    (PD08/PD13/PD16): burn-in and kept sweeps of the full fit and of every resampled fit; the full fit's children whose
    weight reference was raised (a row more than max_weight_span above the child's best always-allowed row) and its
    guarded exact recomputes; resampled fits (counted with their draws) whose local choices formed a cycle, restricted
    to the fit's consensus birth order."""

    burn_in_sweeps: int = record_field("state", axes=(), units="1", dtype="int")
    full_sweeps: int = record_field("state", axes=(), units="1", dtype="int")
    resampled_sweeps: int = record_field("state", axes=(), units="1", dtype="int")
    full_order_restricted: int = record_field("state", axes=(), units="1", dtype="int")
    bootstrap_order_restricted: int = record_field("state", axes=(), units="1", dtype="int")
    loco_order_restricted: int = record_field("state", axes=(), units="1", dtype="int")
    full_raised_references: int = record_field("diagnostic", axes=(), units="1", dtype="int")
    full_guarded_recomputes: int = record_field("diagnostic", axes=(), units="1", dtype="int")


@dataclass(frozen=True)
class EligibilityRecord(SummaryMapping):
    """The unrestricted candidate universe, explicitly disavowing metadata or truth (PD01)."""

    policy: str = record_field("state", axes=(), units="1", dtype="str")
    sample_count: int = record_field("state", axes=(), units="1", dtype="int")
    eligible_child_count: int = record_field("state", axes=(), units="1", dtype="int")
    candidate_parent_sample_count: int = record_field("state", axes=(), units="1", dtype="int")
    minimum_parent_candidates_per_target: int = record_field("state", axes=(), units="1", dtype="int")
    maximum_parent_candidates_per_target: int = record_field("state", axes=(), units="1", dtype="int")
    minimum_parent_pairs_per_target: int = record_field("state", axes=(), units="1", dtype="int")
    maximum_parent_pairs_per_target: int = record_field("state", axes=(), units="1", dtype="int")
    individual_parentage_ground_truth: bool = record_field("state", axes=(), units="1", dtype="bool")
    sample_metadata: bool = record_field("state", axes=(), units="1", dtype="bool")
    parent_slot_basis: str = record_field("state", axes=(), units="1", dtype="str")


@dataclass(frozen=True)
class ExclusionSummary(SummaryMapping):
    """The count evidence's model and scoring coverage (PD22); no scoring implementation."""

    model: str = record_field("report", axes=(), units="1", dtype="str")
    alpha: float = record_field("report", axes=(), units="1", dtype="float")
    unresolved_rate_samples: int = record_field("report", axes=(), units="1", dtype="int")
    conditional_on_supported_edge_directions: bool = record_field("report", axes=(), units="1", dtype="bool")
    candidate_dyads: int = record_field("report", axes=(), units="1", dtype="int")
    contigs: int = record_field("obs", axes=(), units="1", dtype="int")
    status: str = record_field("report", axes=(), units="1", dtype="str")
    released: int = record_field("report", axes=(), units="1", dtype="int")
    chromosomes: list[dict[str, str | int | float]] | None = record_field(
        "report", axes=(), units="1", dtype="list[dict[str, str | int | float]] | None", default=None
    )


@dataclass(frozen=True)
class RelativeContrasts:
    """Report-only relative proxies; arrays own their storage, ordered by query pair Q (PD26)."""

    pairs: np.ndarray = record_field("report", axes=("Q", "2"), dtype="int64")
    views: tuple[tuple[str, ...], ...] = record_field("report", axes=("Q",), dtype="tuple[str]")
    second_degree: np.ndarray = record_field("report", axes=("Q",), units="nats", dtype="float64")
    full_sib: np.ndarray = record_field("report", axes=("Q",), units="nats", dtype="float64")
    usable_chromosomes: np.ndarray = record_field("report", axes=("Q",), dtype="int64")
    negative_second: np.ndarray = record_field("report", axes=("Q",), dtype="int64")
    negative_full: np.ndarray = record_field("report", axes=("Q",), dtype="int64")
    minimum_second: np.ndarray = record_field("report", axes=("Q",), units="nats", dtype="float64")


@dataclass(frozen=True)
class DecisionTrace(SummaryMapping):
    """Full-fit factors and the birth-order layer (PD05/PD06/PD08)."""

    genetic: np.ndarray = record_field("state", axes=("A",), units="nats", dtype="float64")
    structural_state: np.ndarray = record_field("state", axes=("A",), units="nats", dtype="float64")
    structural_identity: np.ndarray = record_field("state", axes=("A",), units="nats", dtype="float64")
    testable: np.ndarray = record_field("state", axes=("A",), dtype="bool")
    direction: np.ndarray = record_field("state", axes=("A",), units="nats", dtype="float64")
    birth_order: np.ndarray = record_field("state", axes=("A",), units="nats", dtype="float64")
    orientation_log_odds: np.ndarray = record_field("state", axes=("N", "N"), units="nats", dtype="float64")
    birth_order_sweeps: int = record_field("state", dtype="int")


@dataclass(frozen=True)
class ConfigurationSupport:
    """One selected support-set entry; formatting and sample names belong to OU2."""

    state: int = record_field("report", dtype="int8")
    parents: tuple[int, ...] = record_field("report", dtype="tuple[int, ...]")
    probability: float = record_field("report", dtype="float64")


@dataclass(frozen=True)
class RelationshipView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report", units="1", dtype="int")
    parent1: int = record_field("report", units="1", dtype="int")
    parent2: int = record_field("report", units="1", dtype="int")
    parent_state: int = record_field("report", units="1", dtype="int")
    observed_parent_count: float = record_field("report", units="1", dtype="float64")
    inference_status: str = record_field("report", units="1", dtype="str")
    release_evidence: str | None = record_field("report", dtype="str | None", default=None)
    parent_slot_basis: str | None = record_field("report", dtype="str | None", default=None)
    parents_before_guard: tuple[int, int] | None = record_field("report", dtype="tuple[int, int] | None", default=None)

    relationship_basis: str = record_field("report", dtype="str", default="")


@dataclass(frozen=True)
class PartialRelationshipView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report", units="1", dtype="int")
    parent1: int = record_field("report", units="1", dtype="int")
    parent2: int = record_field("report", units="1", dtype="int")
    parent_state: int = record_field("report", units="1", dtype="int")
    observed_parent_count: float = record_field("report", units="1", dtype="float64")
    inference_status: str = record_field("report", units="1", dtype="str")
    parent1_supported: bool = record_field("report", units="1", dtype="bool")
    parent2_supported: bool = record_field("report", units="1", dtype="bool")
    exact_configuration_resolved: bool = record_field("report", units="1", dtype="bool")
    observed_parent_count_minimum: int = record_field("report", units="1", dtype="int")
    observed_parent_count_maximum: int = record_field("report", units="1", dtype="int")
    release_evidence: str | None = record_field("report", dtype="str | None", default=None)
    parent_slot_basis: str | None = record_field("report", dtype="str | None", default=None)
    parents_before_guard: tuple[int, int] | None = record_field("report", dtype="tuple[int, int] | None", default=None)

    relationship_basis: str = record_field("report", dtype="str", default="")


@dataclass(frozen=True)
class CandidateView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report", units="1", dtype="int")
    parent_state: int = record_field("report", units="1", dtype="int")
    observed_parent_count: float = record_field("report", units="1", dtype="float64")
    parent1: int = record_field("report", units="1", dtype="int")
    parent2: int = record_field("report", units="1", dtype="int")
    parent1_candidates: tuple[int, ...] = record_field("report", units="1", dtype="tuple[int, ...]")
    parent2_candidates: tuple[int, ...] = record_field("report", units="1", dtype="tuple[int, ...]")
    configuration_candidates: tuple[tuple[int, ...], ...] = record_field(
        "report", units="1", dtype="tuple[tuple[int, ...], ...]"
    )
    exact_configuration_resolved: bool = record_field("report", units="1", dtype="bool")
    inference_status: str = record_field("report", units="1", dtype="str")
    parent1_supported: bool = record_field("report", units="1", dtype="bool")
    parent2_supported: bool = record_field("report", units="1", dtype="bool")
    observed_parent_count_minimum: int = record_field("report", units="1", dtype="int")
    observed_parent_count_maximum: int = record_field("report", units="1", dtype="int")
    final_state_call: bool = record_field("report", dtype="bool", default=False)
    release_evidence: str = record_field("report", dtype="str", default="")
    parent_slot_basis: str | None = record_field("report", dtype="str | None", default=None)
    parents_before_guard: tuple[int, int] | None = record_field("report", dtype="tuple[int, int] | None", default=None)


@dataclass(frozen=True)
class DiagnosticView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report", units="1", dtype="int")
    structure_child_evaluable: bool = record_field("report", units="1", dtype="bool")
    structure_selected_row_exposure_testable: bool = record_field("report", units="1", dtype="bool")
    structure_selected_row_cx_compatible: bool = record_field("report", units="1", dtype="bool")
    structure_parent1_coverage: float = record_field("report", units="1", dtype="float64")
    structure_parent2_coverage: float = record_field("report", units="1", dtype="float64")
    structure_pair_explainability: float = record_field("report", units="1", dtype="float64")
    structure_parent1_direction_probability: float = record_field("report", units="1", dtype="float64")
    structure_parent2_direction_probability: float = record_field("report", units="1", dtype="float64")
    best_m1_parent: int = record_field("report", units="1", dtype="int")
    best_m1_conditional_identity_margin: float = record_field("report", units="nats", dtype="float64")
    best_m2_parent1: int = record_field("report", units="1", dtype="int")
    best_m2_parent2: int = record_field("report", units="1", dtype="int")
    best_m2_conditional_identity_margin: float = record_field("report", units="nats", dtype="float64")
    local_parent1: int = record_field("report", units="1", dtype="int")
    local_parent2: int = record_field("report", units="1", dtype="int")
    eligible_child: bool = record_field("report", units="1", dtype="bool")
    eligible_parent_count: int = record_field("report", units="1", dtype="int")
    eligible_parent_pair_count: int = record_field("report", units="1", dtype="int")
    complete_parent1: int = record_field("report", units="1", dtype="int")
    complete_parent2: int = record_field("report", units="1", dtype="int")
    selected_parent_state: int = record_field("report", units="1", dtype="int")
    local_winner_parent_state: int = record_field("report", units="1", dtype="int")
    observed_parent_count: float = record_field("report", units="1", dtype="float64")
    local_observed_parent_count: float = record_field("report", units="1", dtype="float64")
    identifiable: bool = record_field("report", units="1", dtype="bool")
    dag_displaced: bool = record_field("report", units="1", dtype="bool")
    graph_conflict: bool = record_field("report", units="1", dtype="bool")
    order_restricted: bool = record_field("report", units="1", dtype="bool")
    graph_direction_resolved_alternative: bool = record_field("report", units="1", dtype="bool")
    local_parent_role_probability: float = record_field("report", units="1", dtype="float64")
    selected_parent_role_probability: float = record_field("report", units="1", dtype="float64")
    raw_ancestry_junction_count: float = record_field("report", units="1", dtype="float64")
    callable_ancestry_haplotype_bin_count: float = record_field("report", units="1", dtype="float64")
    adjusted_ancestry_junction_burden: float = record_field("report", units="1", dtype="float64")
    ancestry_painting_callability_fraction: float = record_field("report", units="1", dtype="float64")
    informative_unit_count: int = record_field("report", units="1", dtype="int")
    informative_morgans: float = record_field("report", units="Morgans", dtype="float64")
    local_state_bootstrap_fraction: float = record_field("report", units="1", dtype="float64")
    local_configuration_bootstrap_fraction: float = record_field("report", units="1", dtype="float64")
    graph_configuration_bootstrap_fraction: float = record_field("report", units="1", dtype="float64")
    selected_graph_configuration_bootstrap_fraction: float = record_field("report", units="1", dtype="float64")
    selected_graph_parent1_bootstrap_fraction: float = record_field("report", units="1", dtype="float64")
    selected_graph_parent2_bootstrap_fraction: float = record_field("report", units="1", dtype="float64")
    parent1_bootstrap_fraction: float = record_field("report", units="1", dtype="float64")
    parent2_bootstrap_fraction: float = record_field("report", units="1", dtype="float64")
    local_state_lobo_fraction: float = record_field("report", units="1", dtype="float64")
    local_configuration_lobo_fraction: float = record_field("report", units="1", dtype="float64")
    graph_configuration_lobo_fraction: float = record_field("report", units="1", dtype="float64")
    selected_graph_configuration_lobo_fraction: float = record_field("report", units="1", dtype="float64")
    selected_graph_parent1_lobo_fraction: float = record_field("report", units="1", dtype="float64")
    selected_graph_parent2_lobo_fraction: float = record_field("report", units="1", dtype="float64")
    parent1_lobo_fraction: float = record_field("report", units="1", dtype="float64")
    parent2_lobo_fraction: float = record_field("report", units="1", dtype="float64")
    state_winner_margin: float = record_field("report", units="nats", dtype="float64")
    conditional_identity_margin: float = record_field("report", units="nats", dtype="float64")
    unconstrained_winner_margin: float = record_field("report", units="nats", dtype="float64")
    selected_aggregate_utility: float = record_field("report", units="nats", dtype="float64")
    selected_minus_unconstrained_best: float = record_field("report", units="1", dtype="float64")
    state_log_evidence0: float = record_field("report", units="nats", dtype="float64")
    state_log_evidence1: float = record_field("report", units="nats", dtype="float64")
    state_log_evidence2: float = record_field("report", units="nats", dtype="float64")
    state_support0: float = record_field("report", units="1", dtype="float64")
    state_support1: float = record_field("report", units="1", dtype="float64")
    state_support2: float = record_field("report", units="1", dtype="float64")
    scored_candidate_count2: int = record_field("report", units="1", dtype="int")
    m2_candidate_screen_incomplete: bool = record_field("report", units="1", dtype="bool")
    inference_status: str = record_field("report", units="1", dtype="str")
    released_state_call: bool = record_field("report", units="1", dtype="bool")
    released_exact_configuration: bool = record_field("report", units="1", dtype="bool")
    released_exact_pair: bool = record_field("report", units="1", dtype="bool")
    released_parent1: bool = record_field("report", units="1", dtype="bool")
    released_parent2: bool = record_field("report", units="1", dtype="bool")
    configuration_support_set: tuple[ConfigurationSupport, ...] = record_field(
        "report", units="1", dtype="tuple[ConfigurationSupport, ...]"
    )
    parent1_candidate_set: tuple[int, ...] = record_field("report", units="1", dtype="tuple[int, ...]")
    parent2_candidate_set: tuple[int, ...] = record_field("report", units="1", dtype="tuple[int, ...]")
    evidence_configuration_set: tuple[tuple[int, ...], ...] = record_field(
        "report", units="1", dtype="tuple[tuple[int, ...], ...]"
    )
    final_state_call: bool = record_field("report", dtype="bool", default=False)
    release_evidence: str = record_field("report", dtype="str", default="")


@dataclass(frozen=True)
class ParentStateView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report", units="1", dtype="int")
    selected_parent_state: int = record_field("report", units="1", dtype="int")
    local_winner_parent_state: int = record_field("report", units="1", dtype="int")
    observed_parent_count: float = record_field("report", units="1", dtype="float64")
    local_observed_parent_count: float = record_field("report", units="1", dtype="float64")
    inference_status: str = record_field("report", units="1", dtype="str")
    dag_displaced: bool = record_field("report", units="1", dtype="bool")
    graph_conflict: bool = record_field("report", units="1", dtype="bool")
    order_restricted: bool = record_field("report", units="1", dtype="bool")
    graph_direction_resolved_alternative: bool = record_field("report", units="1", dtype="bool")
    selected_parent_role_probability: float = record_field("report", units="1", dtype="float64")
    released_state_call: bool = record_field("report", units="1", dtype="bool")
    final_state_call: bool = record_field("report", units="1", dtype="bool")
    release_evidence: str = record_field("report", units="1", dtype="str")


@dataclass(frozen=True)
class CallExplanationView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report", units="1", dtype="int")
    parent_state: int = record_field("report", units="1", dtype="int")
    observed_parent_count: float = record_field("report", units="1", dtype="float64")
    parent1: int = record_field("report", units="1", dtype="int")
    parent2: int = record_field("report", units="1", dtype="int")
    parent1_candidates: tuple[int, ...] = record_field("report", units="1", dtype="tuple[int, ...]")
    parent2_candidates: tuple[int, ...] = record_field("report", units="1", dtype="tuple[int, ...]")
    configuration_candidates: tuple[tuple[int, ...], ...] = record_field(
        "report", units="1", dtype="tuple[tuple[int, ...], ...]"
    )
    exact_configuration_resolved: bool = record_field("report", units="1", dtype="bool")
    inference_status: str = record_field("report", units="1", dtype="str")
    parent1_supported: bool = record_field("report", units="1", dtype="bool")
    parent2_supported: bool = record_field("report", units="1", dtype="bool")
    observed_parent_count_minimum: int = record_field("report", units="1", dtype="int")
    observed_parent_count_maximum: int = record_field("report", units="1", dtype="int")
    local_winner_parent_state: int = record_field("report", units="1", dtype="int")
    selected_parent_state: int = record_field("report", units="1", dtype="int")
    local_parent1: int = record_field("report", units="1", dtype="int")
    local_parent2: int = record_field("report", units="1", dtype="int")
    graph_conflict: bool = record_field("report", units="1", dtype="bool")
    state_winner_margin: float = record_field("report", units="nats", dtype="float64")
    conditional_identity_margin: float = record_field("report", units="nats", dtype="float64")
    local_state_bootstrap_fraction: float = record_field("report", units="1", dtype="float64")
    local_state_lobo_fraction: float = record_field("report", units="1", dtype="float64")
    eligible_m2_pairs: int = record_field("report", units="1", dtype="int")
    scored_m2_pairs: int = record_field("report", units="1", dtype="int")
    incomplete_m2_search: bool = record_field("report", units="1", dtype="bool")
    graph_changed_local_configuration: bool = record_field("report", units="1", dtype="bool")
    interpretation: str = record_field("report", units="1", dtype="str")
    final_state_call: bool = record_field("report", dtype="bool", default=False)
    release_evidence: str = record_field("report", dtype="str", default="")


@dataclass(frozen=True)
class AlternativeExplanationView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report", units="1", dtype="int")
    parent_state: int = record_field("report", units="1", dtype="int")
    parent1: int = record_field("report", units="1", dtype="int")
    parent2: int = record_field("report", units="1", dtype="int")
    local_winner: bool = record_field("report", units="1", dtype="bool")
    graph_winner: bool = record_field("report", units="1", dtype="bool")
    within_state_rank: int | None = record_field("report", units="1", dtype="int | None")
    genetic_log_evidence: float = record_field("report", units="nats", dtype="float64")
    structural_state_log_evidence: float = record_field("report", units="nats", dtype="float64")
    structural_identity_eligible: bool = record_field("report", units="1", dtype="bool")
    direction_log_contribution: float = record_field("report", units="nats", dtype="float64")
    birth_order_log_contribution: float = record_field("report", units="nats", dtype="float64")
    adjusted_state_log_evidence: float = record_field("report", units="nats", dtype="float64")
    adjusted_identity_log_evidence: float = record_field("report", units="nats", dtype="float64")
    parent_state_log_prior: float = record_field("report", units="nats", dtype="float64")
    log_eligible_identity_multiplicity: float = record_field("report", units="nats", dtype="float64")
    marginal_state_log_evidence: float = record_field("report", units="nats", dtype="float64")
    graph_decision_utility: float = record_field("report", units="nats", dtype="float64")


@dataclass(frozen=True)
class SearchDiagnosticView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report", units="1", dtype="int")
    eligible_parents: int = record_field("report", units="1", dtype="int")
    scored_m2_pairs: int = record_field("report", units="1", dtype="int")
    m2_panel_parents: int = record_field("report", units="1", dtype="int")
    screen_boundary_rank: int = record_field("report", units="1", dtype="int")
    screen_boundary_gap: float = record_field("report", units="nats", dtype="float64")
    omitted_parent_count: int = record_field("report", units="1", dtype="int")
    strongest_omitted_parent: int = record_field("report", units="1", dtype="int")
    parent1_screen_rank: float = record_field("report", units="1", dtype="float64")
    parent2_screen_rank: float = record_field("report", units="1", dtype="float64")
    selected_parent_at_screen_boundary: bool = record_field("report", units="1", dtype="bool")
    m2_panel_capped: bool = record_field("report", units="1", dtype="bool", default=False)


@dataclass(frozen=True)
class EvidenceSummaryView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    contig: str = record_field("report", units="1", dtype="str")
    informative_markers: int = record_field("report", units="1", dtype="int")
    mean_minimum_ancestry_junctions: float = record_field("report", units="painting bins", dtype="float64")
    mean_callable_haplotype_bins: float = record_field("report", units="1", dtype="float64")


@dataclass(frozen=True)
class ChromosomeSummaryView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    contig: str = record_field("report", units="1", dtype="str")
    component_count: int = record_field("report", units="1", dtype="int")
    scored_component_count: int = record_field("report", units="1", dtype="int")
    informative_markers: int = record_field("report", units="1", dtype="int")
    omitted_reason: str | None = record_field("report", units="1", dtype="str | None")
    # Working-map Morgans of [1, the contig's last evidence position] (the configured map, or its rate): the
    # contig's fixed material in the exclusion weights (DESIGN_417 D9) and the report.
    configured_morgans: float = record_field("report", units="Morgans", dtype="float", default=float("nan"))


@dataclass(frozen=True)
class ExclusionEvidenceView:
    """Numeric PD25 exclusion evidence, one entry per screened dyad D in construction order; arrays own their storage.

    sample / candidate_parent index the product sample axis. With exclusion intervals (PedigreeViews.
    exclusion_intervals), log_e is the exact value where the interval is a point and NaN otherwise, and
    log_e_lower / log_e_upper / log_e_exact hold the interval; without them those three are None and log_e is exact.
    One record per view rather than one object per dyad: N = 2,500 screens about 4 million dyads.
    """

    sample: np.ndarray = record_field("report", axes=("D",), units="1", dtype="int64")
    candidate_parent: np.ndarray = record_field("report", axes=("D",), units="1", dtype="int64")
    log_e: np.ndarray = record_field("report", axes=("D",), units="nats", dtype="float64")
    observed_sites: np.ndarray = record_field("report", axes=("D",), units="1", dtype="int64")
    log_e_lower: np.ndarray | None = record_field("report", axes=("D",), units="nats", dtype="float64", default=None)
    log_e_upper: np.ndarray | None = record_field("report", axes=("D",), units="nats", dtype="float64", default=None)
    log_e_exact: np.ndarray | None = record_field("report", axes=("D",), dtype="bool", default=None)
    certifiable: np.ndarray | None = record_field("report", axes=("D",), dtype="bool", default=None)

    def __len__(self) -> int:
        return len(self.sample)


@dataclass(frozen=True)
class BlockSummaryView:
    """One contig-component piece of a material unit, in genome order; ``block`` is its unit (decision row); bin
    endpoints are inclusive; ``nominal_index`` is the piece's whole-Morgan grid index on the genome axis."""
    contig: str = record_field("report", dtype="str")
    block: int = record_field("report", dtype="int")
    component: int = record_field("report", dtype="int")
    first_bin: int = record_field("report", dtype="int")
    last_bin: int = record_field("report", dtype="int")
    nominal_index: int = record_field("report", dtype="int")
    working_morgans: float = record_field("report", units="Morgans", dtype="float")
    bins: int = record_field("report", dtype="int")
    informative_markers: int = record_field("report", dtype="int")


@dataclass(frozen=True)
class SecondParentSet:
    """Two parents are sampled. One is anchor and the other belongs to candidates, in canonical sample order.

    Risk applies to this whole statement. No individual candidate inherits that confidence.
    """

    sample: int = record_field("call", dtype="int")
    anchor: int = record_field("call", dtype="int")
    candidates: tuple[int, ...] = record_field("call", dtype="tuple[int, ...]")
    set_risk: float = record_field("call", dtype="float64")


@dataclass(frozen=True)
class BudgetAssessment:
    """One statement per sample. The risk is model-estimated, and missing when no statement is made."""

    sample: int = record_field("report", dtype="int")
    assertion: str = record_field("report", dtype="str")
    release_error_budget: float = record_field("report", dtype="float64")
    estimated_error: float | None = record_field("report", dtype="float | None")
    pair_risk: float = record_field("report", dtype="float64")
    zero_risk: float = record_field("report", dtype="float64")
    single_risk: float = record_field("report", dtype="float64")
    partial_risk: float = record_field("report", dtype="float64")
    set_size: int = record_field("report", dtype="int")
    set_risk: float | None = record_field("report", dtype="float | None")


@dataclass(frozen=True)
class PedigreeViews:
    """All PD25 views before rendering; no DataFrames, names or formatted support sets.

    Rows preserve baseline construction order. Relative/guard inputs are absent only
    before their explicit composition step, never repaired by the product reader.
    """

    relationships: tuple[RelationshipView, ...] = record_field(
        "report", axes=(), dtype="tuple[RelationshipView, ...]"
    )
    partial_relationships: tuple[PartialRelationshipView, ...] = record_field(
        "report", axes=(), dtype="tuple[PartialRelationshipView, ...]"
    )
    complete_relationships: tuple[RelationshipView, ...] = record_field(
        "report", axes=(), dtype="tuple[RelationshipView, ...]"
    )
    candidate_sets: tuple[CandidateView, ...] = record_field(
        "report", axes=(), dtype="tuple[CandidateView, ...]"
    )
    parent_state_calls: tuple[ParentStateView, ...] = record_field(
        "report", axes=(), dtype="tuple[ParentStateView, ...]"
    )
    diagnostics: tuple[DiagnosticView, ...] = record_field("report", axes=(), dtype="tuple[DiagnosticView, ...]")
    call_explanations: tuple[CallExplanationView, ...] = record_field(
        "report", axes=(), dtype="tuple[CallExplanationView, ...]"
    )
    alternative_explanations: tuple[AlternativeExplanationView, ...] = record_field(
        "report", axes=(), dtype="tuple[AlternativeExplanationView, ...]"
    )
    search_diagnostics: tuple[SearchDiagnosticView, ...] = record_field(
        "report", axes=(), dtype="tuple[SearchDiagnosticView, ...]"
    )
    exclusion_evidence: ExclusionEvidenceView = record_field("report", axes=(), dtype="ExclusionEvidenceView")
    exclusion_diagnostics: tuple[CountDiagnostic, ...] = record_field(
        "report", axes=(), dtype="tuple[CountDiagnostic, ...]"
    )
    evidence_summary: tuple[EvidenceSummaryView, ...] = record_field(
        "report", axes=(), dtype="tuple[EvidenceSummaryView, ...]"
    )
    chromosome_summary: tuple[ChromosomeSummaryView, ...] = record_field(
        "report", axes=(), dtype="tuple[ChromosomeSummaryView, ...]"
    )
    relative_contrasts: RelativeContrasts | None = record_field("report", axes=(), dtype="RelativeContrasts | None")
    sibling_guard: GuardView | None = record_field("report", dtype="GuardView | None")
    exclusion_intervals: bool = record_field("report", dtype="bool", default=False)
    regime: str = record_field("report", dtype="str", default="standard")
    second_parent_sets: tuple[SecondParentSet, ...] = record_field(
        "call", dtype="tuple[SecondParentSet, ...]", default=(), kw_only=True
    )
    budget_assessment: tuple[BudgetAssessment, ...] = record_field(
        "report", dtype="tuple[BudgetAssessment, ...]", default=(), kw_only=True
    )
    block_summary: tuple[BlockSummaryView, ...] = record_field(
        "report", dtype="tuple[BlockSummaryView, ...]", default=()
    )


@dataclass(frozen=True)
class GuardViewRow:
    """Final PD23 relationship evidence, in original edge order."""

    parent: int = record_field("report", dtype="int64")
    child: int = record_field("report", dtype="int64")
    witnesses: int = record_field("report", dtype="int64")
    set_aside: int = record_field("report", dtype="int64")
    against: int = record_field("report", dtype="int64")
    supporting: int = record_field("report", dtype="int64")
    pair_score: float = record_field("report", units="nats", dtype="float64")
    family_score: float = record_field("report", units="nats", dtype="float64")
    score: float = record_field("report", units="nats", dtype="float64")
    call: str = record_field("report", dtype="str")
    evidence_call: str = record_field("report", dtype="str")
    withdrawal_iteration: int = record_field("report", dtype="int64")
    withholding_basis: str = record_field("report", dtype="str")
    relationship_basis: str = record_field("report", dtype="str")
    transmission_call: str = record_field("report", dtype="str", default="")
    transmission_witnesses: int = record_field("report", dtype="int64", default=0)
    transmission_segments: int = record_field("report", dtype="int64", default=0)
    transmission_score: float = record_field("report", units="nats", dtype="float64", default=float("nan"))
    transmission_alternative: str = record_field("report", dtype="str", default="")


@dataclass(frozen=True)
class GuardView:
    """Final guard rows and the convergence receipt; no reconstruction of unreported membership."""

    rows: tuple[GuardViewRow, ...] = record_field("report", dtype="tuple[GuardViewRow, ...]")
    cleaning_iterations: int = record_field("diagnostic", dtype="int64")
    cleaning_converged: bool = record_field("diagnostic", dtype="bool")
    cleaning_iteration_bound: int = record_field("diagnostic", dtype="int64")


@dataclass(frozen=True)
class PedigreeRetained:
    """Lossless state of the composed decision; borrowed arrays share the codec's array objects.

    Retains every PedigreeResult field not already published directly on Pedigree.
    These fields are never recomputed to repair a resumed product.
    """

    decision: Decision = record_field("state", dtype="Decision")
    count_release: CountRelease = record_field("state", dtype="CountRelease")
    orientation_ranks: np.ndarray = record_field("state", axes=("N",), dtype="int64")
    exclusion_request: ExclusionRequest = record_field("state", dtype="ExclusionRequest")


@dataclass(frozen=True)
class RelationshipRequest:
    """All unordered dyads/trios any guard iteration can need, frozen once."""

    sample_ids: tuple[str, ...] = record_field("obs", dtype="tuple[str, ...]")
    contigs: tuple[str, ...] = record_field("obs", dtype="tuple[str, ...]")
    dyads: np.ndarray = record_field("state", axes=("D", "2"), dtype="int64")
    trios: np.ndarray = record_field("state", axes=("T", "3"), dtype="int64")
    # 4.35: the run's label allowances the request was frozen with (LabelAllowances): pair_error is the isolated
    # error of the PAIR units (the trio units keep RelationshipParameters.isolated_error), label_mismatch the family
    # transmission vote's delta. None: the declared values (fixtures; a run that links no pair).
    pair_error: float | None = record_field("state", units="probability", dtype="float | None", default=None,
                                            kw_only=True)
    label_mismatch: float | None = record_field("state", units="probability", dtype="float | None", default=None,
                                                kw_only=True)

    def __post_init__(self) -> None:
        for rows, width in ((self.dyads, 2), (self.trios, 3)):
            if rows.ndim != 2 or rows.shape[1] != width or rows.dtype != np.int64:
                raise InputError("relationship request has invalid sequence axes")
            if len(rows) and (
                np.any(rows < 0) or np.any(rows >= len(self.sample_ids)) or np.any(np.diff(rows, axis=1) <= 0)
            ):
                raise InputError("relationship request requires distinct sorted sample indices")
            if len(set(map(tuple, rows.tolist()))) != len(rows):
                raise InputError("relationship request contains duplicate sequences")
        freeze_record_arrays(self)


@dataclass(frozen=True)
class ExclusionRequest:
    """Count-only exclusion query and the independently scored relationship request."""

    sample_ids: tuple[str, ...] = record_field("obs", dtype="tuple[str, ...]")
    contigs: tuple[str, ...] = record_field("obs", dtype="tuple[str, ...]")
    dyads: np.ndarray = record_field("state", axes=("D", "2"), dtype="int64")
    target_count: int = record_field("state", dtype="int64")
    before_edges: ParentEdges = record_field("state", dtype="ParentEdges")
    relationship: RelationshipRequest = record_field("state", dtype="RelationshipRequest")
    # log w_k of each configured contig in the genome exclusion e-value (DESIGN_417 D9; -inf: no material, no task).
    log_weights: tuple[float, ...] = record_field("state", dtype="tuple[float, ...]", default=(), kw_only=True)

    @property
    def dyad_digest(self) -> str:
        """Bind the ordered dyads and sample axis; distinct from the product derivation."""
        digest = hashlib.sha256(json.dumps(list(self.sample_ids)).encode())
        digest.update(np.ascontiguousarray(self.dyads, dtype=np.int64).tobytes())
        return digest.hexdigest()


@dataclass(frozen=True)
class PedigreePrecheck:
    """The sample requirement (N >= 3); material is stated by MaterialReach, never by a count of contigs."""

    samples: int = record_field("obs", dtype="int64")
    basis: str = record_field("diagnostic", dtype="str")


# Lean pedigree preparation records (schema 10) and report/publication boundary.


@dataclass(frozen=True)
class PreparedComponent:
    """One painting component prepared for observed-parent pedigree inference (schema 10).

    named_alleles:     int8 [S-1, M] founder trajectory classes at the selected markers, -1 = no call.
    bin_sizes:         int64 [B] selected markers per painting bin (>= 1), markers bin-major.
    selector_switch_probability: float64 [B-1] meiotic switch probability per boundary (pedigree map); its
                       per-bin Haldane coordinates are the component's material (DESIGN_417 D1).
    state_classes:     int16 [N, B, 2] painting MAP state class per sample, bin and track; -1 = unknown
                       (abstention, BACKGROUND or unanchored trajectory).
    selector_fallback_bp: float64 [B-1] the part of each boundary's bin-centre interval (bp) that the working map
                       measures at its fallback rate (all of it on a map-free contig, the stretches beyond a map
                       file's knots otherwise).
    """

    named_alleles: np.ndarray = record_field("state", axes=("S-1", "M"), units="1", dtype="int8")
    bin_sizes: np.ndarray = record_field("state", axes=("B",), units="1", dtype="int64")
    selector_switch_probability: np.ndarray = record_field("state", axes=("B-1",), units="1", dtype="float64")
    state_classes: np.ndarray = record_field("state", axes=("N", "B", "2"), units="1", dtype="int16")
    selector_fallback_bp: np.ndarray | None = record_field(
        "state", axes=("B-1",), units="bp", dtype="float64", default=None, kw_only=True
    )

    @property
    def n_states(self) -> int:
        return int(self.named_alleles.shape[0]) + 1

    @property
    def n_bins(self) -> int:
        return int(self.bin_sizes.shape[0])

    @property
    def informative_markers(self) -> int:
        return int(self.named_alleles.shape[1])

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class PreparedChromosome:
    """Prepared components of one contig (record ``pedigree/prepared``, schema 10).

    component_count: painting components on the contig; ``components`` keeps only components with
    observed non-uniform evidence at a selected marker, in painting order. ``omitted_reason`` is
    "no_observed_nonuniform_component_evidence" when none remains, else None. ``configured_morgans``: the
    configured working map (the map, or the configured rate where it applies) over [0, the contig's last
    evidence position], fixed before any genotype is read.
    """

    contig: str = record_field("state", axes=(), units="1", dtype="str")
    component_count: int = record_field("state", axes=(), units="1", dtype="int64")
    components: tuple[PreparedComponent, ...] = record_field(
        "state", axes=("components",), units="1", dtype="tuple[PreparedComponent, ...]"
    )
    omitted_reason: str | None = record_field("state", axes=(), units="1", dtype="str | None", default=None)
    configured_morgans: float = record_field("state", axes=(), units="Morgans", dtype="float64", default=float("nan"))
    search_alleles_reversed: bool = record_field("obs", axes=(), units="1", dtype="bool", default=False, kw_only=True)

    @property
    def informative_markers(self) -> int:
        return sum(component.informative_markers for component in self.components)

    schema: int = schema_field(10)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class MapBlock:
    """One piece: original component, half-open bin span, working length (Morgans), nominal grid index (the
    whole-Morgan index of its bins on the genome axis)."""
    component: int = record_field("obs", dtype="int")
    first_bin: int = record_field("obs", dtype="int")
    stop_bin: int = record_field("obs", dtype="int")
    working_morgans: float = record_field("report", units="Morgans", dtype="float")
    nominal_index: int = record_field("obs", dtype="int")


@dataclass(frozen=True)
class GuardSummary:
    """Family-exclusion summary computed before publication."""

    model: str = record_field("report", dtype="str")
    edges: int = record_field("report", dtype="int64")
    tested: int = record_field("report", dtype="int64")
    withheld: int = record_field("call", dtype="int64")
    cleaning_iterations: int = record_field("diagnostic", dtype="int64")
    cleaning_converged: bool = record_field("diagnostic", dtype="bool")
    cleaning_iteration_bound: int = record_field("diagnostic", dtype="int64")
    prior_veto_abstentions: int = record_field("report", dtype="int64")
    # PD23: the run's witness full-sib share by support block (support range, checked pairs, expected passes, share)
    sibship: SibshipPrior = record_field("report", dtype="SibshipPrior")


@dataclass(frozen=True)
class SupportFractions:
    """Count/fits on the exact axes of the paired SupportCounts; zero when fits is zero."""

    local_configuration: np.ndarray = record_field("call", axes=("A",), dtype="float64")
    graph_configuration: np.ndarray = record_field("call", axes=("A",), dtype="float64")
    local_state: np.ndarray = record_field("call", axes=("N", "3"), dtype="float64")
    local_parent: np.ndarray = record_field("call", axes=("Q",), dtype="float64")
    graph_parent: np.ndarray = record_field("call", axes=("Q",), dtype="float64")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class SupportRecord:
    """Both raw support counts and exact fractions, without recomputation on resume.

    Parent fraction axes are the corresponding counts' sorted child*N+parent keys.
    The bootstrap multiplicity matrix preserves the actual PCG64 draw stream.
    """

    bootstrap: SupportCounts = record_field("call", dtype="SupportCounts")
    loco: SupportCounts = record_field("call", dtype="SupportCounts")
    multiplicities: np.ndarray = record_field("call", axes=("R", "C"), dtype="float64")
    worker_count: int = record_field("diagnostic", dtype="int")
    bootstrap_order_restricted: int = record_field("diagnostic", dtype="int", default=0, kw_only=True)
    loco_order_restricted: int = record_field("diagnostic", dtype="int", default=0, kw_only=True)
    bootstrap_fractions: SupportFractions = record_field("call", dtype="SupportFractions")
    loco_fractions: SupportFractions = record_field("call", dtype="SupportFractions")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)
