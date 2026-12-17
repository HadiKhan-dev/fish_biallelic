"""Describe immutable assembly hierarchy, release and refinement boundaries.

Owns refinement inputs, moves and results (RS01–RS12; required RC02/RC04–RC08).
Must not choose storage, run kernels, read checkpoints or select a founder count.
Method: docs/methods/founder_refinement.md#fixed-k-search.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import MISSING, dataclass, fields, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from ..core.errors import InputError
from ..core.ties import TieCensus, TieCounts
from .genetic_map import ChromosomeGeneticMap
from .panels import ComponentPanel, FounderComponent, PreparedPanel
from .roles import freeze_record_arrays, freeze_value, record_field, require_schema, schema_field

if TYPE_CHECKING:
    from ..science.assembly.count_rule.parameters import CountRuleParameters
    from ..science.assembly.parameters import JoinParameters, LinkerParameters

__all__ = ["AcceptanceCounters"]


class RefinementCounterAccess:
    """Read-only named access for incremental callers of typed numerical records.

    Fields remain explicitly declared and role-bearing. This is not an open
    dictionary; unknown names raise KeyError and no caller can add a field.
    """

    def __getitem__(self, name: str) -> Any:
        try:
            return getattr(self, name)
        except AttributeError as error:
            raise KeyError(name) from error

    def get(self, name: str, default: Any = None) -> Any:
        return getattr(self, name, default)

    def keys(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(cast(Any, self)))


@dataclass(frozen=True)
class AcceptanceCounters(RefinementCounterAccess):
    """All acceptance counters; gain and saved switch-cost sums are measured in nats."""

    fine: int = record_field("state")
    coarse: int = record_field("state")
    exchange: int = record_field("state")
    fine_gain: float = record_field("state", units="nats")
    coarse_gain: float = record_field("state", units="nats")
    exchange_gain: float = record_field("state", units="nats")
    evaluated: int = record_field("state")
    false_positive: int = record_field("state")
    guard_rejected: int = record_field("state")
    guard_shared_tests: int = record_field("state")
    guard_relaxed: int = record_field("state")
    guard_shared_switches: float = record_field("state", units="nats")
    guard_traced_blocks: int = record_field("state")
    chain_blocks: int = record_field("state")
    ahead_blocks: int = record_field("state")
    changed_blocks: int = record_field("state")
    exchange_tie: int = record_field("state")
    content_tie: int = record_field("state")
    tie_wide: int = record_field("state")
    content_rounds: int = record_field("state")
    round_cap: int = record_field("state")
    stale_evaluated: int = record_field("state")
    exchange_cap: int = record_field("state")
    lex_items: int = record_field("state")
    lex_abort: int = record_field("state")

    bridge: int = record_field("state")
    bridge_gain: float = record_field("state", units="nats")
    escape: int = record_field("state")
    escape_gain: float = record_field("state", units="nats")
    escape_offers: int = record_field("state")
    escape_windows: int = record_field("state")
    escape_beam_cut: int = record_field("state")
    escape_beam_binding: int = record_field("state")
    long: int = record_field("state")
    long_gain: float = record_field("state", units="nats")
    long_offers: int = record_field("state")
    long_windows: int = record_field("state")
    long_beam_cut: int = record_field("state")
    long_beam_binding: int = record_field("state")
    long_candidates: int = record_field("state")


# Bound identity of windowed refinement work.
@dataclass(frozen=True, order=True)
class WindowOrdinal:
    """Bind a template to deterministic driver order before any cost scheduling.

    Fit is the driver invocation ordinal; direction is forward 0/reverse 1;
    sweep is the search sweep; template is its original fine-then-coarse index.
    Convention remains on the request/domain and never changes these ordinals.
    """

    fit: int = record_field("state")
    direction: int = record_field("state")
    sweep: int = record_field("state")
    template: int = record_field("state")


@dataclass(frozen=True)
class WindowWorkCounters(RefinementCounterAccess):
    """Logical-prefix native work totals; units are expanded Python-integer charges."""

    window_work_limits: int = record_field("state")
    window_work_calls: int = record_field("state")
    window_work_units: int = record_field("state")
    window_work_retries: int = record_field("state")
    window_work_discarded_focals: int = record_field("state")


@dataclass(frozen=True)
class WindowWorkShape:
    """Dimensions defining the native per-template computational budget."""

    samples: int = record_field("state")
    units: int = record_field("state")
    bins: int = record_field("state")
    founders: int = record_field("state")
    alphabet: int = record_field("state")
    height: int = record_field("state")


@dataclass(frozen=True)
class WindowAccount(RefinementCounterAccess):
    """One terminal cumulative account, shared across all focals and retries.

    Expanded work equals raw units times work_quantum. Phase arrays retain all
    sixteen native debit phases. No physical scheduling order enters an account.
    """

    status: int = record_field("state")
    work_limit: bool = record_field("state")
    work_phase: int = record_field("state")
    work_retries: int = record_field("state")
    work_discarded: int = record_field("state")
    account_scope: str = record_field("state")
    work_budget: int = record_field("state")
    work_used: int = record_field("state")
    phase_work: tuple[int, ...] = record_field("state")
    work_quantum: int = record_field("state")
    work_used_units: int = record_field("state")
    phase_work_units: tuple[int, ...] = record_field("state")
    work_coefficient: int = record_field("state")
    work_shape: WindowWorkShape = record_field("state")


@dataclass(frozen=True)
class WindowRangeAlphabet:
    """A fine window's complete prepared-row range per unit."""

    encoding: str = record_field("state")
    sizes: tuple[int, ...] = record_field("state")


@dataclass(frozen=True)
class WindowPathAlphabet:
    """A coarse window's complete ordered prepared-row path alphabet per unit."""

    encoding: str = record_field("state")
    paths: tuple[tuple[tuple[int, ...], ...], ...] = record_field("state")


@dataclass(frozen=True)
class WindowDomain(RefinementCounterAccess):
    """Whole unfinished conditional domain; never an evaluated biological family."""

    kind: str = record_field("state")
    block_start: int = record_field("state", units="block")
    block_stop: int = record_field("state", units="block")
    source_component_start: int = record_field("state", units="block")
    source_component_stop: int = record_field("state", units="block")
    source_panel: tuple[tuple[int, ...], ...] = record_field("state")
    focals: tuple[int, ...] = record_field("state")
    unit_spans: tuple[tuple[int, int], ...] = record_field("state", units="block")
    alphabet: WindowRangeAlphabet | WindowPathAlphabet = record_field("state")
    paths_per_focal: int = record_field("state")
    convention_reversed: bool = record_field("state")
    complete_conditional_domain: bool = record_field("state")
    evaluated: bool = record_field("state")
    meaning: str = record_field("state")
    account: WindowAccount = record_field("state")


__all__ += [
    "WindowWorkCounters",
    "WindowOrdinal",
    "WindowWorkShape",
    "WindowAccount",
    "WindowDomain",
    "WindowRangeAlphabet",
    "WindowPathAlphabet",
]

# ---------------------------------------------------------------------------
# Assembly hierarchy and founder release.


@dataclass(frozen=True)
class JoinSettings:
    """All scientific settings of one batch, including the explicit tie convention.

    The map covers the task's absolute genomic positions. L1 ignores the horizon
    controls; later levels use them. The three nested records are the owning science parameter types, shared
    directly with each join consumer. ``corrected``: the batch's evidence carries the read-sharing correction
    (AssemblyEvidence.corrected); it decides the path strength of the join's penalty
    (science.assembly.parameters.path_strength).
    """

    __payload_view__: ClassVar[bool] = True

    linker: LinkerParameters = record_field("state")
    join: JoinParameters = record_field("state")
    count_rule: CountRuleParameters = record_field("state")
    recombination_tolerance: float = record_field("state")
    level_one: bool = record_field("state")
    genetic_map: ChromosomeGeneticMap = record_field("state")
    reverse: bool = record_field("state", default=False, kw_only=True)
    tie_keep: tuple[str, ...] = record_field("state", default=(), kw_only=True)
    corrected: bool = record_field("state", default=False, kw_only=True)
    census: Callable[[TieCensus], None] | None = record_field("diagnostic", default=None, kw_only=True, stored=False)


@dataclass(frozen=True)
class JoinInputs:
    """Materialised blocks and float32 evidence on one common join domain.

    blocks are in genomic order; gl[S,L,3] reads pre-fill inference, never released
    fills. offsets[n+1] delimit concatenated blocks. samples[S] are the selected
    sample indices on the enclosing evidence axis, ascending. Arrays are borrowed
    read-only; block_gl returns a view and nothing is mutated.
    """

    blocks: tuple[ComponentPanel, ...] = record_field("state")
    gl: NDArray[np.float32] = record_field("evidence")
    offsets: NDArray[np.int64] = record_field("state", units="site")
    samples: NDArray[np.int64] = record_field("state")
    cohort: NDArray[np.float64] | None = record_field("state", units="probability", default=None, kw_only=True)
    """The sites' cohort genotype frequencies in gl's column order (ContigEvidence.cohort_frequencies)."""
    plain: NDArray[np.float32] | NDArray[np.float64] | None = record_field("evidence", default=None, kw_only=True)
    """The contig's centred view without the read-sharing correction (AssemblyEvidence.neutral, borrowed), when gl
    carries the correction: the linker reads it at ``samples`` and ``columns``. None: the linker reads gl."""
    columns: NDArray[np.int64] | None = record_field("state", units="site", default=None, kw_only=True)
    """Contig site index of each column of gl (with ``plain``)."""

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    def linker_gl(self, index: int, sites: NDArray[np.int64]) -> NDArray[np.float32]:
        """float32[S, len(sites), 3]: the linker's evidence at the local ``sites`` of input component ``index``:
        the uncorrected centred view (``plain``) when gl carries the read-sharing correction, else gl."""
        columns = self.offsets[index] + np.asarray(sites, dtype=np.int64)
        if self.plain is None or self.columns is None:
            return np.ascontiguousarray(self.gl[:, columns])
        rows = np.asarray(self.samples, dtype=np.int64)
        return np.ascontiguousarray(self.plain[np.ix_(rows, self.columns[columns])], dtype=np.float32)

    def block_gl(self, index: int) -> NDArray[np.float32]:
        """Return the S by L_index by 3 evidence view for one input component."""
        return self.gl[:, self.offsets[index] : self.offsets[index + 1]]

    @property
    def sample_count(self) -> int:
        """Number of informative samples in the common likelihood population."""
        return int(self.gl.shape[0])


@dataclass(frozen=True)
class ReleaseFamily:
    """One evaluated biological family or an unverified continuation (U13/U16).

    panels are prepared-row matrices on [start,stop). Nested values, replay_panels,
    cycle_excluded_panels, selected_panel, source_choices, shadow and switch keys
    retain the producer's coordinates: join-local paths for joins; prepared-row
    paths for refinement. Re-basing the family never re-bases that provenance.

    The sparse payload view retains metadata, including explicit None.
    This is a value record, not a Mapping subclass: its scientific values field
    must not shadow Mapping.values(), which orchestration traversals call.
    This is needed because absence and None differ for fallback status/provenance
    reads. _present preserves sparse source-field presence across typed payload round trips. Unknown
    payload fields are rejected. Arrays and nested source metadata are borrowed
    read-only; dataclasses.replace is the update operation.
    """

    start: int = record_field("state", units="block")
    stop: int = record_field("state", units="block")
    panels: tuple[NDArray[np.int32], ...] = record_field("call")
    reason: str = record_field("state")
    status: str = record_field("state")
    unresolved_search: bool = record_field("state")
    source_decision: str | None = record_field("state", default=None)
    objective: str | None = record_field("state", default=None)
    values: Any = record_field("state", default=None)
    minimum_switches: Any = record_field("state", default=None)
    representative_prior: str | None = record_field("state", default=None)
    replay_panels: Any = record_field("state", default=None)
    cycle_excluded_panels: Any = record_field("state", default=None)
    selected_panel: Any = record_field("state", default=None)
    source_passes: Any = record_field("state", default=None)
    enumeration_scope: Any = record_field("state", default=None)
    source_replay_complete: bool | None = record_field("state", default=None)
    source_search_certified: bool | None = record_field("state", default=None)
    source_choices: Any = record_field("state", default=None)
    shadow: Any = record_field("state", default=None)
    shadow_alternatives: Any = record_field("state", default=None)
    count_unverified: bool | None = record_field("diagnostic", default=None)
    cause: str | None = record_field("state", default=None)
    domain_size: int | None = record_field("state", default=None)
    combinations_capped: bool | None = record_field("diagnostic", default=None)
    evaluated: int | None = record_field("state", default=None)
    scope: Any = record_field("state", default=None)
    source_count_key: Any = record_field("state", default=None)
    source_count_kind: str | None = record_field("state", default=None)
    source_count_round: int | None = record_field("state", default=None)
    source_role: str | None = record_field("state", default=None)
    source_fit: Any = record_field("state", default=None)
    source_reason: str | None = record_field("state", default=None)
    scores: Any = record_field("state", default=None)
    branch: str | None = record_field("state", default=None)
    input_families: Any = record_field("state", default=None)
    joint_combinations: int | None = record_field("state", default=None)
    lost_usable_sites: int | None = record_field("state", default=None)
    usable_site_reference: str | None = record_field("state", default=None)
    source_level: int | None = record_field("state", default=None)
    window_domains: Any = record_field("state", default=None)
    window_domains_scope: Any = record_field("state", default=None)
    domain_basis: Any = record_field("state", default=None)
    _present: tuple[str, ...] = record_field("state", default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    def _present_keys(self) -> tuple[str, ...]:
        return self._present or tuple(
            item.name
            for item in _RELEASE_FAMILY_FIELDS
            if item.default is MISSING or getattr(self, item.name) is not None
        )

    def _has_key(self, key: str) -> bool:
        if self._present:
            return key in self._present
        item = _RELEASE_FAMILY_FIELD_MAP.get(key)
        return item is not None and (item.default is MISSING or getattr(self, key) is not None)

    def __iter__(self) -> Iterator[str]:
        return iter(self._present_keys())

    def __len__(self) -> int:
        return len(self._present_keys())

    def __getitem__(self, key: str) -> Any:
        if not self._has_key(key):
            raise KeyError(key)
        return getattr(self, key)

    def keys(self) -> tuple[str, ...]:
        """Sparse payload names; values remains the scientific objective field."""
        return self._present_keys()

    def items(self) -> tuple[tuple[str, Any], ...]:
        return tuple((key, getattr(self, key)) for key in self._present_keys())

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key) if self._has_key(key) else default

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | ReleaseFamily) -> ReleaseFamily:
        """Decode known sparse source fields; reject unrecognised provenance."""
        unknown = set(value) - _RELEASE_FAMILY_NAMES
        if unknown:
            raise ValueError(f"ReleaseFamily has unknown fields: {sorted(unknown)}")
        required: dict[str, Any] = dict(panels=(), reason="", status="", unresolved_search=False)
        required.update(value)
        return cls(**required, _present=tuple(value))

    def updated(self, **values: Any) -> ReleaseFamily:
        """Return an updated family, preserving source field order and presence."""
        data = dict(self)
        data.update(values)
        return self.from_mapping(data)

    @property
    def kind(self) -> Literal["biological", "unverified", "diagnostic"]:
        """Classify by the published status; count-proof diagnostics are separate."""
        return release_family_kind(self.status)


_RELEASE_FAMILY_FIELDS = tuple(item for item in fields(ReleaseFamily) if not item.name.startswith("_"))
_RELEASE_FAMILY_FIELD_MAP = {item.name: item for item in _RELEASE_FAMILY_FIELDS}
_RELEASE_FAMILY_NAMES = frozenset(_RELEASE_FAMILY_FIELD_MAP)


def release_family_kind(status: str) -> Literal["biological", "unverified", "diagnostic"]:
    """Return a family's comparison kind from its declared status."""
    if status == "count_unverified":
        return "diagnostic"
    if status.startswith("unresolved") or status == "continuation_unverified":
        return "unverified"
    return "biological"


def strip_prepared_for_join(prepared: tuple[PreparedPanel, ...]) -> tuple[PreparedPanel, ...]:
    """Return prepared panels with unused ``alt_probability`` and ``support`` (~88% of panel bytes)
    replaced by zero-width float64 arrays for join IPC transport.

    Join search, linker EM, count rule and founder gate never read ``alt_probability`` or ``support``,
    while ``materialise`` slices row axes safely on zero-width (R, 0) arrays. Completion records and
    final exchange panels retain the full arrays on the contig worker.
    """
    empty_by_rows: dict[int, NDArray[np.float64]] = {}
    stripped = []
    for panel in prepared:
        if panel.alt_probability.shape[1] == 0 and panel.support.shape[1] == 0:
            stripped.append(panel)
            continue
        rows = panel.rows
        blank = empty_by_rows.get(rows)
        if blank is None:
            blank = np.empty((rows, 0), dtype=np.float64)
            blank.flags.writeable = False
            empty_by_rows[rows] = blank
        stripped.append(replace(panel, alt_probability=blank, support=blank))
    return tuple(stripped)


@dataclass(frozen=True)
class JoinTask:
    """One batch over relative prepared-panel ranges and a shared sample domain.

    Samples index the enclosing scoring array. Persisted identity normalises
    samples and site_start to a batch-local axis and binds its evidence content.
    Common masks apply even for a single configuration and branch overflow.
    """

    index: int = record_field("diagnostic")
    components: tuple[FounderComponent, ...] = record_field("state")
    prepared: tuple[PreparedPanel, ...] = record_field("state")
    samples: NDArray[np.int64] = record_field("state")
    settings: JoinSettings = record_field("state")
    branches: tuple[tuple[FounderComponent, ...], ...] = record_field("state", default=())
    branch_sources: tuple[ReleaseFamily, ...] = record_field("state", default=())
    common_mask_lost: int = record_field("state", default=0)
    common_usable: tuple[NDArray[np.bool_], ...] = record_field("state", default=())
    common_usable_lost: int = record_field("state", default=0)
    overflow: bool = record_field("state", default=False)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    def stripped_for_transport(self) -> JoinTask:
        """Return a JoinTask with unused prepared ``alt_probability``/``support`` stripped for IPC."""
        stripped = strip_prepared_for_join(self.prepared)
        if all(a is b for a, b in zip(stripped, self.prepared, strict=True)):
            return self
        return replace(self, prepared=stripped)


class JoinSummaryView(Protocol):
    """Diagnostic/steering fields consumed when complete branch results combine (read-only: JoinSummary is frozen).

    ``tie_events``: a fresh search's TieCounter record (TieCounts); a decoded summary's plain mapping.
    """

    @property
    def work_counters(self) -> Mapping[str, int]: ...
    @property
    def total_full_scores(self) -> int: ...
    @property
    def count_exact_scores(self) -> int: ...
    @property
    def count_exact_sample_scores(self) -> int: ...
    @property
    def events(self) -> tuple[Mapping[str, Any], ...]: ...
    @property
    def tie_events(self) -> TieCounts | Mapping[str, Any]: ...

    def record(self) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class JoinRecord:
    """A completed batch's prepared-row paths and ordered release families."""

    __payload_custom_decode__: ClassVar[bool] = True

    index: int = record_field("diagnostic")
    rows: NDArray[np.int32] = record_field("state")
    log_likelihood: float = record_field("state", units="nats")
    summary: JoinSummaryView | None = record_field("state")
    seconds: float = record_field("diagnostic", units="s", default=0.0)
    release_alternatives: tuple[ReleaseFamily, ...] = record_field("state", default=())
    minimum_switches: int | None = record_field("state", default=None)
    shadow: Mapping[str, Any] | None = record_field("state", default=None)
    schema: int = schema_field(1)

    def __post_init__(self) -> None:
        rows = self.rows.view()
        rows.flags.writeable = False
        object.__setattr__(self, "rows", rows)


@dataclass(frozen=True)
class LevelRecord:
    """One level's plan and pre-refinement stop decision, in batch order (U02/U15)."""

    __payload_custom_decode__: ClassVar[bool] = True

    level: int = record_field("state")
    batch_size: int = record_field("state")
    components_before: int = record_field("state")
    components_after: int = record_field("state")
    stop_reason: str | None = record_field("state")
    plan: tuple[tuple[int, int, str | None], ...] = record_field("state")
    joins: tuple[JoinSummaryView, ...] = record_field("state")
    log_likelihoods: tuple[float, ...] = record_field("state", units="nats")
    reused_joins: int = record_field("diagnostic")
    boundary_joint: tuple[int, ...] = record_field("state")
    refinement: Mapping[str, Any] | None = record_field("state", default=None)
    elapsed_seconds: float = record_field("diagnostic", units="s", default=0.0)
    refinement_elapsed_seconds: float | None = record_field("diagnostic", units="s", default=None)
    shadows: tuple[Mapping[str, Any], ...] = record_field("diagnostic", default=())
    schema: int = schema_field(1)


@dataclass(frozen=True)
class ReleaseAxes:
    """Prepared block range, row paths and atomic offsets of one refit component."""

    start: int = record_field("state", units="block")
    stop: int = record_field("state", units="block")
    rows: NDArray[np.int32] = record_field("state")
    atomic_offsets: NDArray[np.int64] = record_field("state", units="site")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class ReleaseSegment:
    """One released interval, including its source row order and withholding counts."""

    positions: NDArray[np.int64] = record_field("obs", units="bp")
    calls: NDArray[np.int8] = record_field("call")
    source_component: int = record_field("call")
    segment_index: int = record_field("call")
    block_start: int = record_field("call", units="block")
    block_stop: int = record_field("call", units="block")
    source_founder_rows: tuple[int, ...] = record_field("call")
    ambiguity: tuple[Mapping[str, Any], ...] = record_field("call")
    continuation_unverified: tuple[Mapping[str, Any], ...] = record_field("call")
    count_unverified: tuple[Mapping[str, Any], ...] = record_field("diagnostic")
    withheld_ambiguous_alleles: int = record_field("call")
    r5_withheld_rows: tuple[int, ...] = record_field("call")
    first_position: int = record_field("report", units="bp")
    last_position: int = record_field("report", units="bp")
    markers: int = record_field("report")
    called_alleles: int = record_field("report")
    missing_alleles: int = record_field("report")
    withheld_unobserved_alleles: int = record_field("report")
    ambiguity_indices: tuple[int, ...] = record_field("call", default=())
    continuation_unverified_indices: tuple[int, ...] = record_field("call", default=())
    count_unverified_indices: tuple[int, ...] = record_field("diagnostic", default=())

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    @classmethod
    def _from_frozen(cls, **kwargs: Any) -> ReleaseSegment:
        """Construct a segment whose metadata tuples already share frozen contig-level records."""
        seg = object.__new__(cls)
        set_ = object.__setattr__
        pos = kwargs["positions"]
        if isinstance(pos, np.ndarray) and pos.flags.writeable:
            pos = pos.view()
            pos.flags.writeable = False
            kwargs["positions"] = pos
        calls = kwargs["calls"]
        if isinstance(calls, np.ndarray) and calls.flags.writeable:
            calls = calls.view()
            calls.flags.writeable = False
            kwargs["calls"] = calls
        for name, value in kwargs.items():
            set_(seg, name, value)
        return seg


@dataclass(frozen=True)
class FounderIdentityFlag:
    """Diagnostic local duplicate-partner change, remapped to release segments.

    block is global; positions use the source component's local atomic offsets.
    left_partners preserve source-row enumeration, renamed through
    left_partner_component; right_partners through export_component.
    """

    export_component: int = record_field("report")
    founder_row: int = record_field("report")
    source_component: int = record_field("report")
    source_row: int = record_field("report")
    block: int = record_field("report", units="block")
    left_position: int = record_field("report", units="bp")
    right_position: int = record_field("report", units="bp")
    left_local_row: int = record_field("report")
    right_local_row: int = record_field("report")
    left_partner_component: int = record_field("report")
    left_partners: tuple[int, ...] = record_field("report")
    right_partners: tuple[int, ...] = record_field("report")
    at_release_break: bool = record_field("report")
    reason: str = record_field("report", default="local_duplicate_partner_change")
    method: str = record_field("report", default="duplicate-partner-v1")
    status: str = record_field("report", default="diagnostic_only")


_RELEASE_RECORD_CHANNELS = ("ambiguity", "continuation_unverified", "count_unverified")
_RELEASE_SEGMENT_REQUIRED = frozenset(
    (
        "positions",
        "calls",
        "source_component",
        "segment_index",
        "block_start",
        "block_stop",
        "source_founder_rows",
        "ambiguity",
        "continuation_unverified",
        "count_unverified",
        "withheld_ambiguous_alleles",
        "r5_withheld_rows",
        "first_position",
        "last_position",
        "markers",
        "called_alleles",
        "missing_alleles",
        "withheld_unobserved_alleles",
    )
)
_RELEASE_SEGMENT_OPTIONAL = frozenset(f"{name}_indices" for name in _RELEASE_RECORD_CHANNELS)
_RELEASE_REQUIRED = frozenset(
    (
        "schema",
        "segments",
        "carrier_withheld_by_component",
        "unobserved_founder_alleles",
        "founder_continuity_breaks",
        "assembly_ambiguous_alleles",
        "assembly_ambiguity_metadata",
        "assembly_continuation_unverified_records",
        "assembly_count_unverified_records",
        "identity_flags",
        "refit_ambiguous_alleles",
        "work_counters",
        "status",
    )
)
_RELEASE_OPTIONAL = frozenset(f"{name}_records" for name in _RELEASE_RECORD_CHANNELS)


def compact_overflow_release(overflow: Mapping[str, Any]) -> dict[str, Any]:
    """Hoist repeated ``source_anchor`` and ``source_multiplicities`` vectors out of ``local_groups``."""
    groups = overflow.get("local_groups")
    if not isinstance(groups, (list, tuple)) or not groups:
        return dict(overflow)
    anchors: list[list[int]] = []
    anchor_by_id: dict[int, tuple[Any, int]] = {}
    anchor_by_val: dict[tuple[int, ...], int] = {}
    existing_anchors = overflow.get("source_anchors")
    if existing_anchors is not None:
        if not isinstance(existing_anchors, (list, tuple)):
            raise InputError("overflow_release anchor/multiplicity tables must be sequences")
        for raw_a in existing_anchors:
            val_a = tuple(int(x) for x in raw_a)
            idx_a = len(anchors)
            anchors.append(list(val_a))
            anchor_by_val.setdefault(val_a, idx_a)
            anchor_by_id[id(raw_a)] = (raw_a, idx_a)
    mults: list[list[int]] = []
    mult_by_id: dict[int, tuple[Any, int]] = {}
    mult_by_val: dict[tuple[int, ...], int] = {}
    existing_mults = overflow.get("source_multiplicities_table")
    if existing_mults is not None:
        if not isinstance(existing_mults, (list, tuple)):
            raise InputError("overflow_release anchor/multiplicity tables must be sequences")
        for raw_m0 in existing_mults:
            val_m0 = tuple(int(x) for x in raw_m0)
            idx_m0 = len(mults)
            mults.append(list(val_m0))
            mult_by_val.setdefault(val_m0, idx_m0)
            mult_by_id[id(raw_m0)] = (raw_m0, idx_m0)
    compacted_groups: list[dict[str, Any]] = []
    extracted_anchor = False
    extracted_mult = False
    for entry in groups:
        if not isinstance(entry, Mapping):
            compacted_groups.append(entry)
            continue
        item = dict(entry)
        if "source_anchor" in item:
            raw = item.pop("source_anchor")
            cached = anchor_by_id.get(id(raw))
            if cached is not None and cached[0] is raw:
                idx = cached[1]
            else:
                val = tuple(int(x) for x in raw)
                idx = anchor_by_val.get(val)
                if idx is None:
                    idx = len(anchors)
                    anchors.append(list(val))
                    anchor_by_val[val] = idx
                anchor_by_id[id(raw)] = (raw, idx)
            item["source_anchor_index"] = idx
            extracted_anchor = True
        if "source_multiplicities" in item:
            raw_m = item.pop("source_multiplicities")
            cached_m = mult_by_id.get(id(raw_m))
            if cached_m is not None and cached_m[0] is raw_m:
                midx = cached_m[1]
            else:
                val_m = tuple(int(x) for x in raw_m)
                midx = mult_by_val.get(val_m)
                if midx is None:
                    midx = len(mults)
                    mults.append(list(val_m))
                    mult_by_val[val_m] = midx
                mult_by_id[id(raw_m)] = (raw_m, midx)
            item["source_multiplicities_index"] = midx
            extracted_mult = True
        compacted_groups.append(item)
    out = dict(overflow)
    out["local_groups"] = compacted_groups
    if extracted_anchor:
        out["source_anchors"] = anchors
    if extracted_mult:
        out["source_multiplicities_table"] = mults
    return out


def compact_continuation_record(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """Compact an inline ``overflow_release`` inside one continuation-unverified record without mutating input."""
    overflow = record.get("overflow_release")
    if isinstance(overflow, Mapping) and overflow.get("local_groups"):
        return {**record, "overflow_release": compact_overflow_release(overflow)}
    return record


def _expand_continuation_record(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """Restore shared immutable ``source_anchor``/``source_multiplicities`` tuples on a decoded record."""
    from .payload import _FrozenDict

    overflow = record.get("overflow_release")
    if not isinstance(overflow, Mapping):
        return record
    has_anchors = "source_anchors" in overflow
    has_mults = "source_multiplicities_table" in overflow
    if not has_anchors and not has_mults:
        return record
    anchors = overflow.get("source_anchors", ())
    mults = overflow.get("source_multiplicities_table", ())
    if not isinstance(anchors, tuple) or not isinstance(mults, tuple):
        raise InputError("overflow_release anchor/multiplicity tables must be sequences")
    groups = overflow.get("local_groups", ())
    if not isinstance(groups, tuple):
        raise InputError("overflow_release local_groups must be a sequence")
    expanded_groups = []
    n_anchors = len(anchors)
    n_mults = len(mults)
    for entry in groups:
        if not isinstance(entry, Mapping):
            expanded_groups.append(entry)
            continue
        item = dict(entry)
        if "source_anchor_index" in item:
            idx = item.pop("source_anchor_index")
            if type(idx) is not int or not 0 <= idx < n_anchors:
                raise InputError(f"overflow_release source_anchor_index {idx!r} out of range")
            item["source_anchor"] = anchors[idx]
        if "source_multiplicities_index" in item:
            midx = item.pop("source_multiplicities_index")
            if type(midx) is not int or not 0 <= midx < n_mults:
                raise InputError(f"overflow_release source_multiplicities_index {midx!r} out of range")
            item["source_multiplicities"] = mults[midx]
        expanded_groups.append(_FrozenDict(item))
    expanded_overflow = {
        k: v for k, v in overflow.items() if k not in ("source_anchors", "source_multiplicities_table")
    }
    expanded_overflow["local_groups"] = tuple(expanded_groups)
    out = dict(record)
    out["overflow_release"] = _FrozenDict(expanded_overflow)
    return _FrozenDict(out)


def _records_equal(left: Any, right: Any) -> bool:
    if left is right:
        return True
    from .payload import _stored_equal

    return _stored_equal(left, right)


def _validate_channel_indices(
    indices: Any,
    table: tuple[Mapping[str, Any], ...],
    inline: tuple[Mapping[str, Any], ...],
    name: str,
) -> tuple[int, ...]:
    if not isinstance(indices, (list, tuple)):
        raise InputError(f"ReleaseSegment.{name}_indices needs a sequence payload")
    if not indices:
        return ()
    n_tab = len(table)
    checked: list[int] = []
    all_int = True
    for i in indices:
        if type(i) is int:
            idx = i
        elif isinstance(i, (int, np.integer)) and not isinstance(i, bool):
            idx = int(i)
            all_int = False
        else:
            raise InputError(f"ReleaseSegment.{name}_indices index {i!r} out of range [0, {n_tab})")
        if not 0 <= idx < n_tab:
            raise InputError(f"ReleaseSegment.{name}_indices index {i!r} out of range [0, {n_tab})")
        checked.append(idx)
    if inline and (
        len(inline) != len(checked)
        or any(not _records_equal(rec, table[idx]) for rec, idx in zip(inline, checked, strict=True))
    ):
        raise InputError(
            f"ReleaseSegment.{name} disagrees with ReleaseSegment.{name}_indices and FounderRelease.{name}_records"
        )
    return indices if (all_int and isinstance(indices, tuple)) else tuple(checked)


def collect_release_tables(
    release: FounderRelease,
) -> tuple[dict[str, tuple[Mapping[str, Any], ...]], dict[str, list[tuple[int, ...]]]]:
    """Return deduplicated contig-level tables and per-segment index tuples for all three release channels."""
    segments = release.segments
    tables: dict[str, tuple[Mapping[str, Any], ...]] = {}
    seg_indices: dict[str, list[tuple[int, ...]]] = {}
    for name in _RELEASE_RECORD_CHANNELS:
        table = getattr(release, f"{name}_records")
        idx_attr = f"{name}_indices"
        checked_per_seg: list[tuple[int, ...]] = []
        all_indexed = True
        any_inline = False
        for seg in segments:
            inline = getattr(seg, name)
            checked = _validate_channel_indices(getattr(seg, idx_attr), table, inline, name)
            checked_per_seg.append(checked)
            if inline:
                any_inline = True
                if not checked:
                    all_indexed = False
        if not table and not any_inline:
            tables[name] = ()
            seg_indices[name] = checked_per_seg
            continue
        if table and all_indexed:
            tables[name] = table
            seg_indices[name] = checked_per_seg
            continue
        items = list(table)
        by_id: dict[int, tuple[Mapping[str, Any], int]] = {id(rec): (rec, i) for i, rec in enumerate(items)}
        per_seg: list[tuple[int, ...]] = []
        for seg, checked in zip(segments, checked_per_seg, strict=True):
            inline = getattr(seg, name)
            if not inline or checked:
                per_seg.append(checked)
                continue
            idxs: list[int] = []
            for rec in inline:
                cached = by_id.get(id(rec))
                if cached is not None and cached[0] is rec:
                    idxs.append(cached[1])
                else:
                    idx = len(items)
                    items.append(rec)
                    by_id[id(rec)] = (rec, idx)
                    idxs.append(idx)
            per_seg.append(tuple(idxs))
        tables[name] = tuple(items)
        seg_indices[name] = per_seg
    return tables, seg_indices


def _decode_index_tuple(raw: Any, limit: int, label: str) -> tuple[int, ...]:
    if not isinstance(raw, (list, tuple)):
        raise InputError(f"ReleaseSegment.{label} needs a sequence payload")
    out: list[int] = []
    for item in raw:
        if type(item) is not int or not 0 <= item < limit:
            raise InputError(f"ReleaseSegment.{label} index {item!r} out of range [0, {limit})")
        out.append(item)
    return tuple(out)


def _decode_record_table(raw: Any, label: str, seen: dict[int, tuple[Any, Any]]) -> tuple[Mapping[str, Any], ...]:
    from .payload import _freeze_immutable

    if not isinstance(raw, (list, tuple)):
        raise InputError(f"FounderRelease.{label} needs a sequence payload")
    out: list[Mapping[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping) or not all(isinstance(k, str) for k in item):
            raise InputError(f"FounderRelease.{label} entries need string-keyed mappings")
        out.append(_freeze_immutable(item, _seen=seen))
    return tuple(out)


@dataclass(frozen=True)
class FounderRelease:
    """Option-free contig release published by release[c], formatted by outputs.

    Calls include carrier and assembly masks. Identity flags are already renamed;
    outputs computes no science. Work counters are diagnostic; timers belong to
    stage run records. Input arrays are borrowed read-only and never modified.
    Repeated ambiguity/verification records are hoisted to contig-level tables
    referenced by each segment's ``*_indices`` while segment attributes expose
    shared read-only references for backwards compatibility.
    """

    segments: tuple[ReleaseSegment, ...] = record_field("call")
    carrier_withheld_by_component: tuple[int, ...] = record_field("report")
    unobserved_founder_alleles: int = record_field("report")
    founder_continuity_breaks: int = record_field("call")
    assembly_ambiguous_alleles: int = record_field("call")
    assembly_ambiguity_metadata: str = record_field("call")
    assembly_continuation_unverified_records: int = record_field("call")
    assembly_count_unverified_records: int = record_field("diagnostic")
    identity_flags: tuple[FounderIdentityFlag, ...] = record_field("report", default=())
    refit_ambiguous_alleles: int = record_field("report", default=0)
    work_counters: Mapping[str, int] = record_field("diagnostic", default_factory=dict)
    status: str = record_field("call", default="recorded")
    ambiguity_records: tuple[Mapping[str, Any], ...] = record_field("call", default=())
    continuation_unverified_records: tuple[Mapping[str, Any], ...] = record_field("call", default=())
    count_unverified_records: tuple[Mapping[str, Any], ...] = record_field("diagnostic", default=())
    schema: int = schema_field(1)

    def __post_init__(self) -> None:
        # Freeze contig-level record tables, validate all segment index refs, and hydrate index-only segments.
        raw_tables = (self.ambiguity_records, self.continuation_unverified_records, self.count_unverified_records)
        seen: dict[int, tuple[Any, Any]] | None = None
        tables: list[tuple[Mapping[str, Any], ...]] = []
        for name, table in zip(_RELEASE_RECORD_CHANNELS, raw_tables, strict=True):
            if table:
                if seen is None:
                    seen = {}
                frozen_table = freeze_value(table, seen=seen)
                if frozen_table is not table:
                    object.__setattr__(self, f"{name}_records", frozen_table)
                    table = frozen_table
            tables.append(table)
        if not self.segments:
            return
        hydrated: list[ReleaseSegment] | None = None
        for s_idx, seg in enumerate(self.segments):
            updates: dict[str, Any] = {}
            for name, table in zip(_RELEASE_RECORD_CHANNELS, tables, strict=True):
                indices = getattr(seg, f"{name}_indices")
                inline = getattr(seg, name)
                checked = _validate_channel_indices(indices, table, inline, name)
                if checked and not inline:
                    updates[name] = tuple(table[i] for i in checked)
            if updates:
                if hydrated is None:
                    hydrated = list(self.segments)
                data = {f.name: getattr(seg, f.name) for f in fields(ReleaseSegment)}
                data.update(updates)
                hydrated[s_idx] = ReleaseSegment._from_frozen(**data)
        if hydrated is not None:
            object.__setattr__(self, "segments", tuple(hydrated))

    def __payload_encode__(self) -> dict[str, Any]:
        from .payload import _encode, to_payload

        tables, seg_indices = collect_release_tables(self)
        cont_table = [compact_continuation_record(rec) for rec in tables["continuation_unverified"]]
        encoded_segments = [
            {
                "positions": seg.positions,
                "calls": seg.calls,
                "source_component": int(seg.source_component),
                "segment_index": int(seg.segment_index),
                "block_start": int(seg.block_start),
                "block_stop": int(seg.block_stop),
                "source_founder_rows": [int(x) for x in seg.source_founder_rows],
                "ambiguity": [],
                "continuation_unverified": [],
                "count_unverified": [],
                "withheld_ambiguous_alleles": int(seg.withheld_ambiguous_alleles),
                "r5_withheld_rows": [int(x) for x in seg.r5_withheld_rows],
                "first_position": int(seg.first_position),
                "last_position": int(seg.last_position),
                "markers": int(seg.markers),
                "called_alleles": int(seg.called_alleles),
                "missing_alleles": int(seg.missing_alleles),
                "withheld_unobserved_alleles": int(seg.withheld_unobserved_alleles),
                "ambiguity_indices": [int(x) for x in ai],
                "continuation_unverified_indices": [int(x) for x in ci],
                "count_unverified_indices": [int(x) for x in ki],
            }
            for seg, ai, ci, ki in zip(
                self.segments,
                seg_indices["ambiguity"],
                seg_indices["continuation_unverified"],
                seg_indices["count_unverified"],
                strict=True,
            )
        ]
        return {
            "schema": self.schema,
            "segments": encoded_segments,
            "carrier_withheld_by_component": _encode(self.carrier_withheld_by_component),
            "unobserved_founder_alleles": _encode(self.unobserved_founder_alleles),
            "founder_continuity_breaks": _encode(self.founder_continuity_breaks),
            "assembly_ambiguous_alleles": _encode(self.assembly_ambiguous_alleles),
            "assembly_ambiguity_metadata": _encode(self.assembly_ambiguity_metadata),
            "assembly_continuation_unverified_records": _encode(self.assembly_continuation_unverified_records),
            "assembly_count_unverified_records": _encode(self.assembly_count_unverified_records),
            "identity_flags": [to_payload(flag) for flag in self.identity_flags],
            "refit_ambiguous_alleles": _encode(self.refit_ambiguous_alleles),
            "work_counters": _encode(self.work_counters),
            "status": _encode(self.status),
            "ambiguity_records": [_encode(rec) for rec in tables["ambiguity"]],
            "continuation_unverified_records": [_encode(rec) for rec in cont_table],
            "count_unverified_records": [_encode(rec) for rec in tables["count_unverified"]],
        }

    @classmethod
    def __payload_decode__(
        cls, raw_payload: Mapping[str, Any], *, derived: Mapping[str, Any] | None = None
    ) -> FounderRelease:
        from .payload import _FrozenDict, _from_payload_layout, _readonly, from_payload

        if derived:
            raise InputError(f"FounderRelease unknown derived fields {sorted(derived)}")
        if not isinstance(raw_payload, Mapping):
            raise InputError("FounderRelease needs a mapping")
        require_schema(raw_payload, 1)
        keys = set(raw_payload.keys())
        missing = _RELEASE_REQUIRED - keys
        unknown = keys - (_RELEASE_REQUIRED | _RELEASE_OPTIONAL)
        if missing or unknown:
            raise InputError(f"FounderRelease payload fields: missing {sorted(missing)}, unknown {sorted(unknown)}")
        seen: dict[int, tuple[Any, Any]] = {}
        amb_table = _decode_record_table(raw_payload.get("ambiguity_records", ()), "ambiguity_records", seen)
        raw_cont = _decode_record_table(
            raw_payload.get("continuation_unverified_records", ()), "continuation_unverified_records", seen
        )
        cont_table = tuple(_expand_continuation_record(rec) for rec in raw_cont)
        cnt_table = _decode_record_table(raw_payload.get("count_unverified_records", ()), "count_unverified_records", seen)
        tables_by_name = {
            "ambiguity": amb_table,
            "continuation_unverified": cont_table,
            "count_unverified": cnt_table,
        }
        raw_segments = raw_payload["segments"]
        if not isinstance(raw_segments, (list, tuple)):
            raise InputError("FounderRelease.segments needs a sequence payload")
        _, _, _, seg_init, _, _ = _from_payload_layout(ReleaseSegment)
        seg_decoders = dict(seg_init)
        segments: list[ReleaseSegment] = []
        for raw_seg in raw_segments:
            if not isinstance(raw_seg, Mapping):
                raise InputError("ReleaseSegment needs a mapping")
            s_keys = set(raw_seg.keys())
            s_missing = _RELEASE_SEGMENT_REQUIRED - s_keys
            s_unknown = s_keys - (_RELEASE_SEGMENT_REQUIRED | _RELEASE_SEGMENT_OPTIONAL)
            if s_missing or s_unknown:
                raise InputError(
                    f"ReleaseSegment payload fields: missing {sorted(s_missing)}, unknown {sorted(s_unknown)}"
                )
            seg_vals: dict[str, Any] = {}
            for fname in (
                "positions",
                "calls",
                "source_component",
                "segment_index",
                "block_start",
                "block_stop",
                "source_founder_rows",
                "withheld_ambiguous_alleles",
                "r5_withheld_rows",
                "first_position",
                "last_position",
                "markers",
                "called_alleles",
                "missing_alleles",
                "withheld_unobserved_alleles",
            ):
                seg_vals[fname] = seg_decoders[fname](raw_seg[fname])
            for name in _RELEASE_RECORD_CHANNELS:
                table = tables_by_name[name]
                raw_inline = raw_seg[name]
                raw_idxs = raw_seg.get(f"{name}_indices")
                if raw_idxs is not None:
                    idxs = _decode_index_tuple(raw_idxs, len(table), f"{name}_indices")
                else:
                    idxs = ()
                if not isinstance(raw_inline, (list, tuple)):
                    raise InputError(f"ReleaseSegment.{name} needs a sequence payload")
                if raw_inline:
                    decoded_inline = _decode_record_table(raw_inline, name, seen)
                    if name == "continuation_unverified":
                        decoded_inline = tuple(_expand_continuation_record(rec) for rec in decoded_inline)
                    if idxs:
                        _validate_channel_indices(idxs, table, decoded_inline, name)
                    seg_vals[name] = decoded_inline
                    seg_vals[f"{name}_indices"] = idxs
                elif idxs:
                    seg_vals[name] = tuple(table[i] for i in idxs)
                    seg_vals[f"{name}_indices"] = idxs
                else:
                    seg_vals[name] = ()
                    seg_vals[f"{name}_indices"] = ()
            segments.append(ReleaseSegment._from_frozen(**seg_vals))
        _, _, _, rel_init, _, _ = _from_payload_layout(cls)
        rel_decoders = dict(rel_init)
        raw_flags = raw_payload["identity_flags"]
        if not isinstance(raw_flags, (list, tuple)):
            raise InputError("FounderRelease.identity_flags needs a sequence payload")
        raw_wc = raw_payload["work_counters"]
        if not isinstance(raw_wc, Mapping) or not all(isinstance(k, str) and type(v) is int for k, v in raw_wc.items()):
            raise InputError("FounderRelease.work_counters needs a string-to-int mapping")
        return cls(
            segments=tuple(segments),
            carrier_withheld_by_component=rel_decoders["carrier_withheld_by_component"](
                raw_payload["carrier_withheld_by_component"]
            ),
            unobserved_founder_alleles=rel_decoders["unobserved_founder_alleles"](
                raw_payload["unobserved_founder_alleles"]
            ),
            founder_continuity_breaks=rel_decoders["founder_continuity_breaks"](raw_payload["founder_continuity_breaks"]),
            assembly_ambiguous_alleles=rel_decoders["assembly_ambiguous_alleles"](
                raw_payload["assembly_ambiguous_alleles"]
            ),
            assembly_ambiguity_metadata=rel_decoders["assembly_ambiguity_metadata"](
                raw_payload["assembly_ambiguity_metadata"]
            ),
            assembly_continuation_unverified_records=rel_decoders["assembly_continuation_unverified_records"](
                raw_payload["assembly_continuation_unverified_records"]
            ),
            assembly_count_unverified_records=rel_decoders["assembly_count_unverified_records"](
                raw_payload["assembly_count_unverified_records"]
            ),
            identity_flags=tuple(from_payload(FounderIdentityFlag, flag) for flag in raw_flags),
            refit_ambiguous_alleles=rel_decoders["refit_ambiguous_alleles"](raw_payload["refit_ambiguous_alleles"]),
            work_counters=_FrozenDict(raw_wc) if not isinstance(raw_wc, _FrozenDict) else _readonly(raw_wc),
            status=rel_decoders["status"](raw_payload["status"]),
            ambiguity_records=amb_table,
            continuation_unverified_records=cont_table,
            count_unverified_records=cnt_table,
            schema=1,
        )


__all__ += [
    "JoinSettings",
    "JoinInputs",
    "ReleaseFamily",
    "release_family_kind",
    "strip_prepared_for_join",
    "JoinTask",
    "JoinRecord",
    "LevelRecord",
    "ReleaseAxes",
    "ReleaseSegment",
    "FounderIdentityFlag",
    "FounderRelease",
]


# Publication products. Prepared panels are hoisted to completion for final products.
@dataclass(frozen=True)
class CompletionProduct:
    """Immutable prepared alphabet and typed completion summary payload."""

    prepared: tuple[PreparedPanel, ...] = record_field("call")
    summary: Mapping[str, Any] = record_field("report")
    schema: int = schema_field(1)


@dataclass(frozen=True)
class JoinedLevel:
    """Checkpoint after every batch has been published and composed in range order."""

    components: tuple[FounderComponent, ...] = record_field("state")
    record: LevelRecord = record_field("state")
    release_alternatives: tuple[ReleaseFamily, ...] = record_field("state")
    schema: int = schema_field(1)


@dataclass(frozen=True)
class RefinedLevel:
    """Refined components and families after one final-role hierarchy level."""

    components: tuple[FounderComponent, ...] = record_field("state")
    summary: Mapping[str, Any] = record_field("report")
    release_alternatives: tuple[ReleaseFamily, ...] = record_field("state")
    schema: int = schema_field(1)


@dataclass(frozen=True)
class AssemblyProduct:
    """Complete assembly; prepared alphabet is supplied from the completion record."""

    components: tuple[FounderComponent, ...] = record_field("call")
    levels: tuple[LevelRecord, ...] = record_field("report")
    release_alternatives: tuple[ReleaseFamily, ...] = record_field("call")
    prepared: tuple[PreparedPanel, ...] = record_field("call", stored=False, default=())
    # The exchange record of the final product (stages.assembly.exchange.encode_exchange plus its report), None
    # when the product has none. ``prepared`` already carries its rows; the record is what the final product's
    # publication stores beside the completion's panels, so a decoded product can be encoded again.
    exchange: Mapping[str, Any] | None = record_field("call", stored=False, default=None)
    schema: int = schema_field(1)


__all__ += ["CompletionProduct", "JoinedLevel", "RefinedLevel", "AssemblyProduct"]


# Fixed-K refinement records use component-local prepared-row coordinates.
@dataclass(frozen=True)
class WeakJunction:
    """Native fit weak-junction record; persisted name best_gain is preserved."""

    first: int = record_field("report", units="block")
    last: int = record_field("report", units="block")
    pair: tuple[int, int] = record_field("report")
    best_gain: float = record_field("report", units="nats")


@dataclass(frozen=True)
class FitAcceptanceTotals(RefinementCounterAccess):
    """Complete native fixed-K diagnostic state; no open-ended keys."""

    fine: int = record_field("state")
    coarse: int = record_field("state")
    exchange: int = record_field("state")
    bridge: int = record_field("state")
    escape: int = record_field("state")
    long: int = record_field("state")
    fine_gain: float = record_field("state", units="nats")
    coarse_gain: float = record_field("state", units="nats")
    exchange_gain: float = record_field("state", units="nats")
    bridge_gain: float = record_field("state", units="nats")
    escape_gain: float = record_field("state", units="nats")
    long_gain: float = record_field("state", units="nats")
    long_offers: int = record_field("state")
    escape_offers: int = record_field("state")
    escape_windows: int = record_field("state")
    escape_beam_cut: int = record_field("state")
    escape_beam_binding: int = record_field("state")
    long_windows: int = record_field("state")
    long_beam_cut: int = record_field("state")
    long_beam_binding: int = record_field("state")
    long_candidates: int = record_field("state")
    evaluated: int = record_field("state")
    false_positive: int = record_field("state")
    guard_rejected: int = record_field("state")
    guard_shared_tests: int = record_field("state")
    guard_relaxed: int = record_field("state")
    guard_shared_switches: float = record_field("state", units="nats")
    guard_traced_blocks: int = record_field("state")
    changed_blocks: int = record_field("state")
    content_rounds: int = record_field("state")
    round_cap: int = record_field("state")
    stale_evaluated: int = record_field("state")
    exchange_cap: int = record_field("state")
    lex_items: int = record_field("state")
    lex_abort: int = record_field("state")


@dataclass(frozen=True)
class FitWorkCounters(RefinementCounterAccess):
    """Complete native fixed-K diagnostic state; no open-ended keys."""

    windows: int = record_field("state", default=0)
    templates_solved: int = record_field("state", default=0)
    templates_reused: int = record_field("state", default=0)
    dp: int = record_field("state", default=0)
    fixing_dps: int = record_field("state", default=0)
    beam_truncations: int = record_field("state", default=0)
    beam_fallbacks: int = record_field("state", default=0)
    guard_shared_tests: int = record_field("state", default=0)
    guard_traced_blocks: int = record_field("state", default=0)
    content_rounds: int = record_field("state", default=0)
    round_cap: int = record_field("state", default=0)
    stale_evaluated: int = record_field("state", default=0)
    exchange_cap: int = record_field("state", default=0)
    escape_windows: int = record_field("state", default=0)
    escape_beam_cut: int = record_field("state", default=0)
    escape_beam_binding: int = record_field("state", default=0)
    long_windows: int = record_field("state", default=0)
    long_beam_cut: int = record_field("state", default=0)
    long_beam_binding: int = record_field("state", default=0)
    long_candidates: int = record_field("state", default=0)
    lex_items: int = record_field("state", default=0)
    lex_abort: int = record_field("state", default=0)


@dataclass(frozen=True)
class FitSummary:
    """One converged fixed-K fit (the better of its forward-first and reverse-first searches)."""

    label: str = record_field("state")
    founders: int = record_field("call")
    F0: float = record_field("state", units="nats")
    F: float = record_field("state", units="nats")
    converged: bool = record_field("call")
    sweeps: int = record_field("state")
    first: str = record_field("state")
    F_fwd: float = record_field("state", units="nats")
    F_rev: float | None = record_field("state", units="nats")
    max_frontier: int = record_field("state")
    frontier_fallbacks: int = record_field("state")
    accepted: FitAcceptanceTotals = record_field("state")
    max_deviation: float = record_field("state", units="nats")
    tied_panels: tuple[tuple[tuple[int, ...], ...], ...] = record_field("state", default=())
    tied_scores: tuple[float, ...] = record_field("state", units="nats", default=())
    tied_switches: tuple[int, ...] = record_field("state", units="switch", default=())
    minimum_switches: int | None = record_field("state", default=None)
    work_counters: FitWorkCounters = record_field("state", default_factory=FitWorkCounters)


@dataclass(frozen=True)
class Fit:
    """A converged fit: its panel (int64 K x B prepared-row indices), summary and weak junctions."""

    rows: NDArray[np.int64] = record_field("call", storage_dtype=np.int32)
    summary: FitSummary = record_field("state")
    weak_junctions: tuple[WeakJunction, ...] = record_field("state")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class CountDecisionRecord:
    """One count round of a component's count pass."""

    kind: str = record_field("state")
    round: str = record_field("state")
    founders: int = record_field("call")
    skipped_by_bound: bool = record_field("state")
    accept_larger: bool = record_field("call")
    ambiguous: bool = record_field("call")
    bound: str | None = record_field("state", default=None)
    optimistic_score: float | None = record_field("state", units="nats", default=None)
    per_sample_gain_bound: float | None = record_field("state", units="nats", default=None)
    per_sample_gain_bound_sample: int | None = record_field("state", default=None)
    band_bound: float | None = record_field("state", units="nats", default=None)
    margin: float | None = record_field("state", units="nats", default=None)
    band: tuple[float, float] | None = record_field("state", units="nats", default=None)
    refitted: tuple[int, ...] = record_field("state", default=())
    candidate_F: tuple | None = record_field("state", default=None)
    selected: int | None = record_field("state", default=None)
    selected_F: float | None = record_field("state", units="nats", default=None)
    runner_up_margin: float | None = record_field("state", units="nats", default=None)
    criterion: dict[str, Any] | None = record_field("state", default=None)
    without_sequence: tuple[int, ...] = record_field("state", default=())
    shadow_cells: int = record_field("state", default=0)
    shadow_alternatives: tuple = record_field("state", default=())
    count_unverified: tuple = record_field("diagnostic", default=())
    hidden_sequence_failures: tuple | None = record_field("state", default=None)
    larger_fit: str | None = record_field("state", default=None)
    smaller_fit: str | None = record_field("state", default=None)
    tied_candidates: tuple = record_field("state", default=())
    competitive_fits: tuple[str, ...] = record_field("state", default=())
    fit_family_evaluations: tuple = record_field("state", default=())
    selected_refit_panel: tuple = record_field("state", default=())
    tie_decisions: tuple | None = record_field("state", default=None)
    tie_decisions_agree: bool | None = record_field("state", default=None)
    ambiguous_k: bool = record_field("state", default=False)
    alternatives: tuple = record_field("state", default=())
    unresolved_panels: tuple = record_field("state", default=())
    prior: str | None = record_field("call", default=None)
    continuation_key: str | None = record_field("state", default=None)
    continuation_replayed: bool = record_field("state", default=False)
    schema: int = schema_field(3)


@dataclass(frozen=True)
class BestFReplacement:
    """The count pass returned to a K it had held with a better converged panel."""

    from_fit: str = record_field("state")
    to_fit: str = record_field("state")
    gain: float = record_field("state", units="nats")
    recorded: tuple[Mapping[str, Any], ...] = record_field("state")
    deletion_vs_best_smaller: dict[str, Any] | None = record_field("state")
    # Comparison of a previously computed larger fit; also used by deletion-only passes.
    addition_vs_best_larger: dict[str, Any] | None = record_field("state")
    own_deletion_test: dict[str, Any] | None = record_field("state")
    fails_own_deletion_test: bool | None = record_field("state")
    ambiguous: bool = record_field("call")


@dataclass(frozen=True)
class CountPass:
    """Result of count_pass: the decided panel and the pass's record."""

    rows: NDArray[np.int64] = record_field("call", storage_dtype=np.int32)
    scores: NDArray[np.float64] = record_field("state", units="nats")
    F: float = record_field("state", units="nats")
    founders_before: int = record_field("state")
    fits: tuple[FitSummary, ...] = record_field("state")
    decisions: tuple[CountDecisionRecord, ...] = record_field("state")
    final_fit: str = record_field("call")
    weak_junctions: tuple[WeakJunction, ...] = record_field("state")
    ambiguous: bool = record_field("call")
    best_f_replacement: BestFReplacement | None = record_field("state")
    live_alternatives: tuple = record_field("state", default=())
    unresolved_alternatives: tuple = record_field("state", default=())
    continuation_families: tuple = record_field("state", default=())
    count_unverified: tuple = record_field("diagnostic", default=())
    branch_evaluations: int = record_field("state", default=1)
    branch_reused_fits: int = record_field("state", default=0)
    branch_status: str = record_field("call", default="none")
    selected_branch: str | None = record_field("call", default=None)
    input_F0: float | None = record_field("state", units="nats", default=None)
    count_continuations: tuple = record_field("state", default=())
    count_branch_evaluations: int = record_field("state", default=0)
    branch_replays: int = record_field("state", default=0)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class ComponentRefinement:
    """One component's refinement at one level (the content of its component record)."""

    component: int = record_field("state")
    start: int = record_field("state")
    stop: int = record_field("state")
    changed: bool = record_field("call")
    reason: str | None = record_field("call")
    founders_before: int = record_field("state")
    founders: int = record_field("call")
    F0: float | None = record_field("state", units="nats", default=None)
    F: float | None = record_field("state", units="nats", default=None)
    changed_local_rows: int | None = record_field("state", default=None)
    bin_size: int | None = record_field("state", default=None)
    coarse_units: int | None = record_field("state", default=None)
    path_code: float | None = record_field("state", units="nats", default=None)
    decisions: tuple[CountDecisionRecord, ...] = record_field("state", default=())
    fits: tuple[FitSummary, ...] = record_field("state", default=())
    ambiguous: bool = record_field("call", default=False)
    final_fit: str | None = record_field("call", default=None)
    best_f_replacement: BestFReplacement | None = record_field("state", default=None)
    weak_label_junctions: tuple[WeakJunction, ...] = record_field("state", default=())
    elapsed_seconds: float = record_field("diagnostic", units="seconds", default=0.0)
    tie_events: dict[str, Any] = record_field("state", default_factory=dict)
    alternatives: tuple = record_field("state", default=())
    release_alternatives: tuple = record_field("state", default=())
    input_alternatives: tuple = record_field("state", default=())
    branch_evaluations: int = record_field("state", default=1)
    branch_reused_fits: int = record_field("state", default=0)
    branch_status: str = record_field("call", default="none")
    selected_branch: str | None = record_field("call", default=None)
    count_continuations: tuple = record_field("state", default=())
    count_branch_evaluations: int = record_field("state", default=0)
    branch_replays: int = record_field("state", default=0)
    work_counters: dict[str, Any] = record_field("state", default_factory=dict)
    polish: dict[str, Any] = record_field("state", default_factory=dict)

    window_stop: WindowStop | None = record_field("report", default=None)


@dataclass(frozen=True)
class LevelSummary:
    """Census of one refinement level (its level record; logged as one line, LevelSummary.line)."""

    level: int = record_field("state")
    min_sites_per_bin: int = record_field("state")
    elapsed_seconds: float = record_field("diagnostic", units="seconds")
    components: int = record_field("state")
    fits: int = record_field("state")
    nonconverged_fits: int = record_field("state")
    max_sweeps: int = record_field("state")
    mean_sweeps: float = record_field("state")
    max_frontier: int = record_field("state")
    frontier_fallbacks: int = record_field("state")
    best_f_replacements: int = record_field("state")
    weak_label_junctions: int = record_field("state")
    deletions_without_sequence: int = record_field("state")
    decided_by_sequence_part: int = record_field("state")
    hidden_sequence_failures: int | None = record_field("state")
    ambiguous_count_calls: tuple[Mapping[str, Any], ...] = record_field("state")
    work_counters: dict[str, Any] = record_field("state", default_factory=dict)

    def line(self) -> str:
        """The level's census log line (backstops, cycles and ambiguity are never silent)."""
        hidden = self.hidden_sequence_failures
        return (
            f"  [founder refinement L{self.level}] converged search: {self.fits} fits, "
            f"{self.nonconverged_fits} at the sweep limit, max sweeps {self.max_sweeps}, "
            f"max window frontier {self.max_frontier} ({self.frontier_fallbacks} frontier-cap "
            f"fallbacks), ambiguous count "
            f"calls {len(self.ambiguous_count_calls)}, best-F panel replacements "
            f"{self.best_f_replacements}, weak label junctions {self.weak_label_junctions}, "
            f"deletions without sequence {self.deletions_without_sequence}, decided by the "
            f"sequence part {self.decided_by_sequence_part}, kept founders failing the "
            f"sequence test {hidden if hidden is not None else 'not evaluated'}"
        )


__all__ += [
    "WeakJunction",
    "FitSummary",
    "Fit",
    "CountDecisionRecord",
    "BestFReplacement",
    "CountPass",
    "ComponentRefinement",
    "LevelSummary",
]


# Logical-prefix search records.
@dataclass(frozen=True)
class FitOrdinalBinding:
    ordinal: int = record_field("state")
    label: str = record_field("state")
    input_panel: tuple[tuple[int, ...], ...] = record_field("state")
    kind: str = record_field("state")
    branch: str | None = record_field("state")


@dataclass(frozen=True)
class LogicalWindowReceipt:
    ordinal: WindowOrdinal = record_field("state")
    account: WindowAccount | None = record_field("state")
    reused: bool = record_field("state")


@dataclass(frozen=True)
class PhysicalWindowWork:
    window_work_limits: int = record_field("diagnostic")
    window_work_calls: int = record_field("diagnostic")
    window_work_units: int = record_field("diagnostic")
    window_work_retries: int = record_field("diagnostic")
    window_work_discarded_focals: int = record_field("diagnostic")


@dataclass(frozen=True)
class WindowStop:
    first: WindowOrdinal = record_field("state")
    fits: tuple[FitOrdinalBinding, ...] = record_field("state")
    prefix: tuple[LogicalWindowReceipt, ...] = record_field("state")
    work: WindowWorkCounters = record_field("state")
    domain: WindowDomain = record_field("report")
    physical_work: PhysicalWindowWork = record_field("diagnostic")


__all__ += ["FitOrdinalBinding", "LogicalWindowReceipt", "PhysicalWindowWork", "WindowStop"]


__all__ += ["FitAcceptanceTotals", "FitWorkCounters"]


# Refinement sweep history.
@dataclass(frozen=True)
class SweepHistory(AcceptanceCounters):
    """One completed native sweep, with flat counter names retained by its codec.

    Proposal records retain their sparse native polish subrecords; ordinary and
    polish sweeps never manufacture each other's absent keys. Timings are diagnostic.
    """

    sweep: int = record_field("state")
    reverse: bool = record_field("state")
    F: float = record_field("state", units="nats")
    dF: float = record_field("state", units="nats")
    dF_accounted: float = record_field("state", units="nats")
    deviation: float = record_field("state", units="nats")
    accepted: int = record_field("state")
    proposals: Mapping[str, Any] = record_field("state")


__all__ += ["SweepHistory"]
