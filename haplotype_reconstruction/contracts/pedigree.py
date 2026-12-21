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
from typing import Any, ClassVar, overload

import numpy as np

from ..core.errors import InputError
from .roles import freeze_record_arrays, record_field, schema_field

M0, M1, M2 = 0, 1, 2
UNRESOLVED = NO_PARENT = -1
STATE_NAMES = ("zero_observed_parents", "one_observed_parent", "two_observed_parents")


@dataclass(frozen=True)
class PedigreeCalls:
    """One relationship view over the run's samples.

    state:   int8 [N] observed-parent count 0/1/2, or UNRESOLVED (-1).
    parents: int64 [N, 2] parent sample indices, NO_PARENT (-1) for an empty or unresolved slot.
             The slot order is a canonical label (science.pedigree.slots): of two observed parents the one with
             more observed sites comes first, compared contig by contig in configured order, and the sample name
             decides only between identical count vectors; a single observed parent is in slot 0. A slot carries
             no biological role (neither maternal nor paternal).
    status:  inference status per sample (e.g. "released_one_observed_parent").
    """

    state: np.ndarray = record_field("call")
    parents: np.ndarray = record_field("call")
    status: tuple[str, ...] = record_field("call")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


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

    sample_ids: tuple[str, ...] = record_field("obs")
    parents: np.ndarray = record_field("call")
    children: np.ndarray = record_field("call")
    slots: np.ndarray = record_field("call")
    observed_parent_minimum: np.ndarray = record_field("call")
    observed_parent_maximum: np.ndarray = record_field("call")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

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

    informative_morgans: float = record_field("obs", units="Morgans")
    informative_units: int = record_field("obs")
    regime: str = record_field("report")
    assessable: bool = record_field("report")
    unit_morgans: float = record_field("report", units="Morgans")
    assessable_morgans: float | None = record_field("report", units="Morgans")
    standard_morgans: float | None = record_field("report", units="Morgans")
    statement: str = record_field("report")


@dataclass(frozen=True)
class Pedigree:
    """Atomic schema-17 pedigree. Calls resolve entire configurations. Edges include confirmed individuals
    and the bounds on the observed count. Set assertions are accessible as ``second_parent_sets``."""

    sample_ids: tuple[str, ...] = record_field("obs")
    contigs: tuple[str, ...] = record_field("obs")
    informative_contigs: tuple[str, ...] = record_field("obs")
    omitted: dict[str, str] = record_field("call")
    calls: PedigreeCalls = record_field("call")
    edges: ParentEdges = record_field("call")
    complete: PedigreeCalls = record_field("call")
    reach: MaterialReach = record_field("report")
    eligibility: EligibilityRecord = record_field("state")
    views: PedigreeViews = record_field("report", kw_only=True)
    reports_complete: bool = record_field("diagnostic", kw_only=True)
    regime: str = record_field("state", default="standard", kw_only=True)
    schema: int = schema_field(17)

    @property
    def undirected_pairs(self) -> tuple[UndirectedParentChild, ...]:
        """Supported parent-child relationships with neither direction established."""
        return self.views.undirected_pairs

    @property
    def second_parent_sets(self) -> tuple[SecondParentSet, ...]:
        """Joint assertions with indices on sample_ids. These alternatives are never extra phase links."""
        return self.views.second_parent_sets


POLICY = "every_sequenced_sample"


_UNSET: Any = object()


class _LazyParents:
    """Non-data descriptor exposing ``ParentEligibility.parents`` outside ``fields(ParentEligibility)``.

    Generic dataclass walkers (``freeze_record_arrays``, ``asdict``, ``repr``, ``replace``) inspect
    ``_parents`` instead of ``parents`` and therefore never trigger O(N^2) mask materialisation on
    unrestricted eligibility, while ``object.__getattribute__(elig, "parents")`` still observes ``None``
    until explicitly materialised.
    """

    @overload
    def __get__(self, obj: None, owner: type) -> _LazyParents: ...

    @overload
    def __get__(self, obj: ParentEligibility, owner: type) -> np.ndarray: ...

    def __get__(self, obj: ParentEligibility | None, owner: type | None = None) -> Any:
        if obj is None:
            return self
        return obj._materialize_parents()


@dataclass(frozen=True, init=False)
class ParentEligibility:
    """The candidate universe over the ordered sample axis (never parentage truth).

    sample_ids: ordered sample IDs, identical to the run's sample axis (N).
    children:   bool [N]; samples whose observed parents are inferred (every sample).
    parents:    bool [N, N]; [child, parent] admissible M1 edges (every pair of distinct samples),
                backed by ``_parents`` so unrestricted eligibility stays O(N) until ``.parents`` is read.
    """

    sample_ids: tuple[str, ...] = record_field("obs")
    children: np.ndarray = record_field("state")
    _parents: np.ndarray | None = record_field("state", default=None, repr=False)
    _unrestricted: bool = record_field("state", default=False, init=False, repr=False, compare=False, stored=False)

    parents = _LazyParents()

    def __init__(
        self,
        sample_ids: tuple[str, ...],
        children: np.ndarray,
        parents: np.ndarray | None = _UNSET,
        *,
        _parents: np.ndarray | None = None,
    ) -> None:
        raw_parents = _parents if parents is _UNSET else parents
        object.__setattr__(self, "sample_ids", sample_ids)
        object.__setattr__(self, "children", children)
        object.__setattr__(self, "_parents", raw_parents)
        object.__setattr__(self, "_unrestricted", raw_parents is None)
        freeze_record_arrays(self)
        object.__setattr__(self, "parents", object.__getattribute__(self, "_parents"))

    def _materialize_parents(self) -> np.ndarray:
        value = object.__getattribute__(self, "_parents")
        if value is None and object.__getattribute__(self, "_unrestricted"):
            n = len(object.__getattribute__(self, "sample_ids"))
            value = ~np.eye(n, dtype=np.bool_)
            value.setflags(write=False)
            object.__setattr__(self, "_parents", value)
            object.__setattr__(self, "parents", value)
        assert value is not None
        return value

    def __getattribute__(self, name: str) -> Any:
        if name == "parents":
            return object.__getattribute__(self, "_materialize_parents")()
        return object.__getattribute__(self, name)

    @classmethod
    def unrestricted(cls, sample_ids: Sequence[str]) -> ParentEligibility:
        """Every sample is a target and every other sample a candidate (lazy N x N mask, N-09)."""
        samples = tuple(str(value) for value in sample_ids)
        if len(samples) != len(set(samples)):
            raise InputError("sample IDs must be unique")
        n = len(samples)
        children = np.ones(n, dtype=np.bool_)
        children.setflags(write=False)
        obj = object.__new__(cls)
        object.__setattr__(obj, "sample_ids", samples)
        object.__setattr__(obj, "children", children)
        object.__setattr__(obj, "_parents", None)
        object.__setattr__(obj, "_unrestricted", True)
        object.__setattr__(obj, "parents", None)
        return obj

    # ---------------------------------------------------------------- queries
    def pair_allowed(self, child: int, first: int, second: int) -> bool:
        """Exact M2 membership of one unordered pair."""
        n = len(self.sample_ids)
        c = child + n if child < 0 else child
        f = first + n if first < 0 else first
        s = second + n if second < 0 else second
        if not (0 <= c < n and 0 <= f < n and 0 <= s < n):
            raise IndexError("eligibility index out of bounds")
        if object.__getattribute__(self, "_unrestricted"):
            return bool(f != s and c != f and c != s)
        return bool(f != s and self.parents[c, f] and self.parents[c, s])

    def pair_mask(self, child: int | np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """Vectorised ``pair_allowed``."""
        n = len(self.sample_ids)
        c_arr = np.asarray(child)
        f_arr = np.asarray(first)
        s_arr = np.asarray(second)
        c_norm = np.where(c_arr < 0, c_arr + n, c_arr)
        f_norm = np.where(f_arr < 0, f_arr + n, f_arr)
        s_norm = np.where(s_arr < 0, s_arr + n, s_arr)
        for arr in (c_norm, f_norm, s_norm):
            if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= n):
                raise IndexError("eligibility index out of bounds")
        if object.__getattribute__(self, "_unrestricted"):
            return (f_norm != s_norm) & (c_norm != f_norm) & (c_norm != s_norm)
        return (f_norm != s_norm) & self.parents[c_norm, f_norm] & self.parents[c_norm, s_norm]

    def parent_counts(self) -> np.ndarray:
        """int64 [N]: eligible M1 candidates per sample."""
        if object.__getattribute__(self, "_unrestricted"):
            n = len(self.sample_ids)
            return np.full(n, max(0, n - 1), dtype=np.int64)
        return np.count_nonzero(self.parents, axis=1).astype(np.int64)

    def pair_counts(self) -> np.ndarray:
        """int64 [N]: size of each sample's unordered M2 universe (the identity-prior denominator)."""
        counts = self.parent_counts()
        return counts * (counts - 1) // 2

    def identity(self) -> str:
        """SHA-256 of the universe and its masks (a cache identity, not an integrity check)."""
        fields_doc = {"sample_ids": list(self.sample_ids), "policy": POLICY}
        digest = hashlib.sha256(json.dumps(fields_doc, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"children")
        digest.update(np.asarray(self.children.shape, dtype=np.int64).tobytes())
        digest.update(self.children.tobytes())
        digest.update(b"parents")
        if object.__getattribute__(self, "_unrestricted") and object.__getattribute__(self, "_parents") is None:
            n = len(self.sample_ids)
            digest.update(np.asarray((n, n), dtype=np.int64).tobytes())
            if n:
                chunk_rows = max(1, (1 << 20) // n)
                for r0 in range(0, n, chunk_rows):
                    r1 = min(n, r0 + chunk_rows)
                    block = np.ones((r1 - r0, n), dtype=np.bool_)
                    block[np.arange(r1 - r0), np.arange(r0, r1)] = False
                    digest.update(block.tobytes())
            return digest.hexdigest()
        parents = self.parents
        digest.update(np.asarray(parents.shape, dtype=np.int64).tobytes())
        digest.update(parents.tobytes())
        return digest.hexdigest()

    def summary(self) -> EligibilityRecord:
        """Small JSON-safe counts for the product and reports."""
        if object.__getattribute__(self, "_unrestricted"):
            n = len(self.sample_ids)
            eligible = int(np.count_nonzero(self.children))
            parent_c = max(0, n - 1) if eligible else 0
            pair_c = parent_c * (parent_c - 1) // 2
            return EligibilityRecord(
                policy=POLICY,
                sample_count=n,
                eligible_child_count=eligible,
                candidate_parent_sample_count=n if n >= 2 else 0,
                minimum_parent_candidates_per_target=parent_c,
                maximum_parent_candidates_per_target=parent_c,
                minimum_parent_pairs_per_target=pair_c,
                maximum_parent_pairs_per_target=pair_c,
                individual_parentage_ground_truth=False,
                sample_metadata=False,
                parent_slot_basis=(
                    "unordered: canonical order by observed sites per contig, then sample name; "
                    "no sex is recorded or inferred"
                ),
            )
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
class EligibilityRecord(SummaryMapping):
    """The unrestricted candidate universe, explicitly disavowing metadata or truth (PD01)."""

    policy: str = record_field("state")
    sample_count: int = record_field("state")
    eligible_child_count: int = record_field("state")
    candidate_parent_sample_count: int = record_field("state")
    minimum_parent_candidates_per_target: int = record_field("state")
    maximum_parent_candidates_per_target: int = record_field("state")
    minimum_parent_pairs_per_target: int = record_field("state")
    maximum_parent_pairs_per_target: int = record_field("state")
    individual_parentage_ground_truth: bool = record_field("state")
    sample_metadata: bool = record_field("state")
    parent_slot_basis: str = record_field("state")


@dataclass(frozen=True)
class RelationshipView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report")
    parent1: int = record_field("report")
    parent2: int = record_field("report")
    parent_state: int = record_field("report")
    observed_parent_count: float = record_field("report")
    inference_status: str = record_field("report")
    release_evidence: str | None = record_field("report", default=None)
    parent_slot_basis: str | None = record_field("report", default=None)
    parents_before_guard: tuple[int, int] | None = record_field("report", default=None)
    relationship_basis: str = record_field("report", default="")


@dataclass(frozen=True)
class PartialRelationshipView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report")
    parent1: int = record_field("report")
    parent2: int = record_field("report")
    parent_state: int = record_field("report")
    observed_parent_count: float = record_field("report")
    inference_status: str = record_field("report")
    parent1_supported: bool = record_field("report")
    parent2_supported: bool = record_field("report")
    exact_configuration_resolved: bool = record_field("report")
    observed_parent_count_minimum: int = record_field("report")
    observed_parent_count_maximum: int = record_field("report")
    release_evidence: str | None = record_field("report", default=None)
    parent_slot_basis: str | None = record_field("report", default=None)
    parents_before_guard: tuple[int, int] | None = record_field("report", default=None)
    relationship_basis: str = record_field("report", default="")


@dataclass(frozen=True)
class CandidateView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report")
    parent_state: int = record_field("report")
    observed_parent_count: float = record_field("report")
    parent1: int = record_field("report")
    parent2: int = record_field("report")
    parent1_candidates: tuple[int, ...] = record_field("report")
    parent2_candidates: tuple[int, ...] = record_field("report")
    configuration_candidates: tuple[tuple[int, ...], ...] = record_field("report")
    exact_configuration_resolved: bool = record_field("report")
    inference_status: str = record_field("report")
    parent1_supported: bool = record_field("report")
    parent2_supported: bool = record_field("report")
    observed_parent_count_minimum: int = record_field("report")
    observed_parent_count_maximum: int = record_field("report")
    final_state_call: bool = record_field("report", default=False)
    release_evidence: str = record_field("report", default="")
    parent_slot_basis: str | None = record_field("report", default=None)
    parents_before_guard: tuple[int, int] | None = record_field("report", default=None)


@dataclass(frozen=True)
class ParentStateView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report")
    selected_parent_state: int = record_field("report")
    local_winner_parent_state: int = record_field("report")
    observed_parent_count: float = record_field("report")
    local_observed_parent_count: float = record_field("report")
    inference_status: str = record_field("report")
    dag_displaced: bool = record_field("report")
    graph_conflict: bool = record_field("report")
    order_restricted: bool = record_field("report")
    graph_direction_resolved_alternative: bool = record_field("report")
    selected_parent_role_probability: float = record_field("report")
    released_state_call: bool = record_field("report")
    final_state_call: bool = record_field("report")
    release_evidence: str = record_field("report")


@dataclass(frozen=True)
class SearchDiagnosticView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    sample: int = record_field("report")
    eligible_parents: int = record_field("report")
    scored_m2_pairs: int = record_field("report")
    m2_panel_parents: int = record_field("report")
    screen_boundary_rank: int = record_field("report")
    screen_boundary_gap: float = record_field("report", units="nats")
    omitted_parent_count: int = record_field("report")
    strongest_omitted_parent: int = record_field("report")
    parent1_screen_rank: float = record_field("report")
    parent2_screen_rank: float = record_field("report")
    selected_parent_at_screen_boundary: bool = record_field("report")
    m2_panel_capped: bool = record_field("report", default=False)


@dataclass(frozen=True)
class ChromosomeSummaryView:
    """Numeric PD25 row; sample/parent integers index the product sample axis (-1 missing)."""

    contig: str = record_field("report")
    component_count: int = record_field("report")
    scored_component_count: int = record_field("report")
    informative_markers: int = record_field("report")
    omitted_reason: str | None = record_field("report")
    configured_morgans: float = record_field("report", units="Morgans", default=float("nan"))


@dataclass(frozen=True)
class UndirectedParentChild:
    """A direct parent-child pair. Canonical sample order conveys no direction."""

    sample_a: int = record_field("call")
    sample_b: int = record_field("call")


@dataclass(frozen=True)
class SecondParentSet:
    """Two parents are sampled. One is anchor and the other belongs to candidates, in canonical sample order.

    Risk applies to this whole statement. No individual candidate inherits that confidence.
    """

    sample: int = record_field("call")
    anchor: int = record_field("call")
    candidates: tuple[int, ...] = record_field("call")
    set_risk: float = record_field("call")


@dataclass(frozen=True)
class BudgetAssessment:
    """One statement per sample. The risk is model-estimated, and missing when no statement is made."""

    sample: int = record_field("report")
    assertion: str = record_field("report")
    release_error_budget: float = record_field("report")
    estimated_error: float | None = record_field("report")
    pair_risk: float = record_field("report")
    zero_risk: float = record_field("report")
    single_risk: float = record_field("report")
    partial_risk: float = record_field("report")
    set_size: int = record_field("report")
    set_risk: float | None = record_field("report")


@dataclass(frozen=True)
class PedigreeViews:
    """All PD25 views before rendering; no DataFrames, names or formatted support sets.

    Rows preserve baseline construction order.
    """

    relationships: tuple[RelationshipView, ...] = record_field("report")
    partial_relationships: tuple[PartialRelationshipView, ...] = record_field("report")
    complete_relationships: tuple[RelationshipView, ...] = record_field("report")
    candidate_sets: tuple[CandidateView, ...] = record_field("report")
    parent_state_calls: tuple[ParentStateView, ...] = record_field("report")
    search_diagnostics: tuple[SearchDiagnosticView, ...] = record_field("report")
    chromosome_summary: tuple[ChromosomeSummaryView, ...] = record_field("report")
    regime: str = record_field("report", default="standard")
    undirected_pairs: tuple[UndirectedParentChild, ...] = record_field("call", default=(), kw_only=True)
    second_parent_sets: tuple[SecondParentSet, ...] = record_field("call", default=(), kw_only=True)
    budget_assessment: tuple[BudgetAssessment, ...] = record_field("report", default=(), kw_only=True)


@dataclass(frozen=True)
class PedigreePrecheck:
    """The sample requirement (N >= 3); material is stated by MaterialReach, never by a count of contigs."""

    samples: int = record_field("obs")
    basis: str = record_field("diagnostic")


# Lean pedigree preparation records (schema 10) and report/publication boundary.


@dataclass(frozen=True)
class ReferenceComponent:
    """Selected refitted alleles and evidence-level calls in the reference grid.

    state_classes is int16 [N, B, 2] in decoded track order. Each known class
    indexes a named_alleles row. Unsupported trajectories carry -1.
    Empty marker columns mean no observed nonuniform selected evidence.
    """

    centers: np.ndarray = record_field("state", axes=("bins",), units="bp")
    named_alleles: np.ndarray = record_field("state", axes=("classes", "markers"))
    bin_sizes: np.ndarray = record_field("state", axes=("bins",), units="markers")
    state_classes: np.ndarray = record_field("call", axes=("samples", "bins", "tracks"))

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class ReferenceProjection:
    """Reference-grid inputs to pedigree preparation for one contig, in fine painting sample order."""

    schema: int = schema_field(1)
    contig: str = record_field("obs")
    sample_ids: tuple[str, ...] = record_field("obs")
    components: tuple[ReferenceComponent, ...] = record_field("state")
    markers_per_bin: int = record_field("state", units="markers")
    configured_morgans: float = record_field("state", units="Morgans")
    search_alleles_reversed: bool = record_field("state")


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

    named_alleles: np.ndarray = record_field("state")
    bin_sizes: np.ndarray = record_field("state")
    selector_switch_probability: np.ndarray = record_field("state")
    state_classes: np.ndarray = record_field("state")
    selector_fallback_bp: np.ndarray | None = record_field("state", units="bp", default=None, kw_only=True)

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

    contig: str = record_field("state")
    component_count: int = record_field("state")
    components: tuple[PreparedComponent, ...] = record_field("state")
    omitted_reason: str | None = record_field("state", default=None)
    configured_morgans: float = record_field("state", units="Morgans", default=float("nan"))
    search_alleles_reversed: bool = record_field("obs", default=False, kw_only=True)

    @property
    def informative_markers(self) -> int:
        return sum(component.informative_markers for component in self.components)

    schema: int = schema_field(10)
