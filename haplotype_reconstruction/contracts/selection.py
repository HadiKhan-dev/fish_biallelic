"""Typed local-selection boundaries with explicit array meanings.

Fits retain int64 panels; released local calls are int8. Scientific backstops and
selection termination remain state. Context proposal views repeat multiplicity
explicitly; no likelihood, search, storage or orchestration lives here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..core.ties import TieCounts
from .panels import LocalPanel
from .roles import freeze_record_arrays, record_field, schema_field

__all__ = [
    "PathFit",
    "RoundTrace",
    "SearchOutcome",
    "PathRelease",
    "BankSummary",
    "ContextProposal",
    "RefitSummary",
    "PackedPanel",
    "PackedFit",
    "SelectionMemo",
    "MemoHits",
    "SelectionSummary",
    "BlockSelection",
]


@dataclass(frozen=True)
class PathFit:
    """A fitted (panel, frequencies) of a block.

    panel: int64[K, L] binary rows in the canonical search allele frame (lexicographic order,
    reversed when ``search_alleles_reversed=True`` so REF/ALT row identity stays equivariant);
    frequencies: float64[K]
    (sum 1). allele_probability: float64[K, L] probability of ALT per founder allele (the exact
    one-bit conditional posterior); occupancy: float64[K, L] expected copies per site (both are
    None while a fit is restored from a memo). log_likelihood, objective (log_likelihood +
    regularizer): nats. converged: ended at a conditional fixed point; termination:
    "conditional_fixed_point", "row_collision_requires_outer_selection", "update_backstop", or
    "tied_flips" / "tied_exact_flips": the best moves tied and led to different panels,
    so the ascent stopped (keep-current; converged is True). termination always describes the trajectory.
    selected: "endpoint" (the trajectory's last state) or "trajectory_best" (an earlier state that the
    caller's selection objective prefers by more than the decision tolerance; it is then refitted in its
    frequencies at the fixed panel and is NOT a conditional fixed point: converged is False).
    selected_update: the GEM update after which the selected state was reached (-1: the start).
    endpoint_selection, selected_selection: the selection objective of the endpoint and of the returned
    state (None without a selection objective).
    context_snaps: one-bit flips of a context round's fit taken by the selection objective
    after the GEM (``_context_snaps``); a fit with snaps is not a conditional fixed point (converged False).
    snap_ties: the snap steps decided inside a tie class (by content).
    """

    panel: NDArray[np.int64] = record_field("state", storage_dtype=np.int8)
    frequencies: NDArray[np.float64] = record_field("state", units="probability")
    allele_probability: NDArray[np.float64] | None = record_field("state", units="probability")
    occupancy: NDArray[np.float64] | None = record_field("state", units="copies")
    log_likelihood: float = record_field("state", units="nats")
    objective: float = record_field("state", units="nats")
    converged: bool = record_field("state")
    termination: str = record_field("state")
    selected: str = record_field("state", default="endpoint")
    selected_update: int = record_field("state", default=-1)
    endpoint_selection: float | None = record_field("state", units="nats", default=None)
    selected_selection: float | None = record_field("state", units="nats", default=None)
    context_snaps: int = record_field("state", default=0)
    snap_ties: int = record_field("state", default=0)

    @property
    def update_backstop(self) -> bool:
        return self.termination == "update_backstop"

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class RoundTrace:
    """One search round: proposals per kind, refits, K before and of the best refit, its gain,
    kind and rank within its kind."""

    proposals: tuple[tuple[str, int], ...] = record_field("state")
    refits: int = record_field("state")
    old_k: int = record_field("state")
    best_k: int = record_field("state")
    gain: float = record_field("state", units="nats")
    kind: str = record_field("state")
    winner_rank: int = record_field("state")


@dataclass(frozen=True)
class SearchOutcome:
    """A block search's result: the fit, its selection objective, rounds, how it started
    ("start", "incumbent" or "reused"), the round backstop, the context founders and free rows,
    the reuse key of its inputs and work counts. ``start_was_incumbent_panel``: the start's fit
    reached the incumbent's panel, from which the search then continued."""

    schema: int = schema_field(1)
    fit: PathFit = record_field("state")
    selection_objective: float = record_field("state", units="nats")
    trace: tuple[RoundTrace, ...] = record_field("state")
    search_start: str = record_field("state")
    round_backstop: bool = record_field("state")
    context_founders: int | None = record_field("state")
    free_rows: int = record_field("state")
    input_key: str = record_field("state")
    work: tuple[tuple[str, int], ...] = record_field("diagnostic")
    start_was_incumbent_panel: bool = record_field("state", default=False)


@dataclass(frozen=True)
class PathRelease:
    """calls int8[K, L_kept] (-1 withheld); probability float64[K, L_kept] of the current
    allele; supporters int64[K, L_kept] favourable carriers by count; unknown_copy_fraction:
    posterior unknown-state occupancy over all copies (report); has_depth bool[N];
    unknown_slots int8[N]; unknown_mass float; favourable_band_cells: observed carrier cells whose
    gain lies inside the favourable band (diagnostic, defaults to zero). direct_support
    is the maximum of tapered count and favourable mass for context rescue."""

    calls: NDArray[np.int8] = record_field("call")
    probability: NDArray[np.float64] = record_field("state", units="probability")
    supporters: NDArray[np.int64] = record_field("state", units="count", storage_dtype=np.int32)
    unknown_copy_fraction: float = record_field("report", units="probability")
    has_depth: NDArray[np.bool_] = record_field("state")
    unknown_slots: NDArray[np.int8] = record_field("state", units="copies")
    unknown_mass: float = record_field("state")
    favourable_band_cells: int = record_field("diagnostic", default=0)
    context_cells: int = record_field("state", default=0)
    direct_support: NDArray[np.float64] | None = record_field("state", units="expected count", default=None)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class BankSummary:
    """bank_rows: distinct candidate rows; fitted_starts / scored: novel starts fitted and
    panels admitted; selected_k: the selected K (marginal-likelihood winner); rounds: neighbourhood
    rounds; budget_bound: a reported backstop was hit (start, score or round backstop). selected_tied:
    members of the final selection tie set (all join the bank); starts: distinct path-search starts (the
    cavity-best tie set over all sources). Both default to 1."""

    bank_rows: int = record_field("state")
    fitted_starts: int = record_field("state")
    scored: int = record_field("state")
    selected_k: int = record_field("state")
    rounds: int = record_field("state")
    budget_bound: bool = record_field("state")
    selected_tied: int = record_field("state", default=1)
    starts: int = record_field("state", default=1)


@dataclass(frozen=True)
class ContextProposal:
    """One block's proposal of a context round.

    covered: a context component covered the block; then ``calls`` are the distinct local rows
    of the component's refitted founders (canonical search-frame lexicographic order, reversed
    when ``search_alleles_reversed=True``; -1 uncalled), ``multiplicity``
    the number of the component's assembled founders carrying each, ``posterior_alt``/``support``
    the refit's ALT posterior and carrier support, ``unknown_slots`` the posterior mean number of background
    copies per sample (2 without depth), ``witnessed`` where the refit itself released
    the call (site posterior and carrier support passed; not a completion-filled fallback;
    None when unavailable). Otherwise ``calls`` are the block's current selected calls
    and the other fields None.
    """

    block: int = record_field("state")
    covered: bool = record_field("state")
    calls: NDArray[np.int8] = record_field("state")
    posterior_alt: NDArray[np.float64] | None = record_field("report", units="probability", default=None)
    support: NDArray[np.float64] | None = record_field("report", units="expected count", default=None)
    unknown_slots: NDArray[np.float64] | None = record_field("report", units="expected copies", default=None)
    multiplicity: NDArray[np.int64] | None = record_field("state", units="count", default=None)
    witnessed: NDArray[np.bool_] | None = record_field("state", default=None)

    @property
    def founders(self) -> NDArray[np.int8] | None:
        """The assembled founders of the covering component expanded by multiplicity.

        ``ContextFounders`` deduplicates identical local rows and called masks into a single
        claimer (while unioning witness masks across all merged rows); the proposal panel itself
        keeps the distinct full-block rows."""
        if not self.covered:
            return None
        if self.multiplicity is None:
            return self.calls
        return np.repeat(self.calls, np.asarray(self.multiplicity, dtype=np.int64), axis=0)

    @property
    def founder_witness(self) -> NDArray[np.bool_] | None:
        """``witnessed`` aligned with ``founders`` (one row per assembled founder); None when absent."""
        if not self.covered or self.witnessed is None:
            return None
        if self.multiplicity is None:
            return self.witnessed
        return np.repeat(self.witnessed, np.asarray(self.multiplicity, dtype=np.int64), axis=0)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class RefitSummary:
    """components refitted, components skipped (block coverage incomplete), released alleles
    that changed a published call, alleles newly called, site-posterior totals, the largest number of
    distinct refitted founder rows in one component (not the dictionary code's claiming slots);
    tie_events (core.ties TieCounter record; one decision per refitted site): sites
    with a band decision of the release ("ls.refit.half.band": a carrier probability within the
    band of an exact 1/2; "ls.refit.support.band": a founder's support mass within the band of the
    threshold, its count below it)."""

    components: int = record_field("report")
    skipped: int = record_field("report")
    allele_changes: int = record_field("report")
    filled_alleles: int = record_field("report")
    site_posterior: tuple[tuple[str, int], ...] = record_field("report")
    max_founders: int = record_field("report")
    tie_events: TieCounts | None = record_field("diagnostic", default=None)


@dataclass(frozen=True)
class PackedPanel:
    """Exact bit-packed panel rows and the unpadded site count."""

    sites: int = record_field("state", units="site")
    rows: NDArray[np.uint8] = record_field("state", units="packed bits")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class PackedFit:
    """Memo fit: panel=(site count, packbits rows); posteriors are recomputed."""

    panel: PackedPanel = record_field("state")
    frequencies: NDArray[np.float64] = record_field("state", units="probability")
    log_likelihood: float = record_field("state", units="nats")
    objective: float = record_field("state", units="nats")
    converged: bool = record_field("state")
    termination: str = record_field("state")
    selected: str = record_field("state", default="endpoint")
    selected_update: int = record_field("state", default=-1)
    endpoint_selection: float | None = record_field("state", units="nats", default=None)
    selected_selection: float | None = record_field("state", units="nats", default=None)
    context_snaps: int = record_field("state", default=0)
    snap_ties: int = record_field("state", default=0)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class SelectionMemo:
    """Cross-round state. Keys are lowercase hex of exact content-key bytes.

    Fits keep packed rows, scores are likelihoods, bounds retain proposal order.
    Round initial/l1 only; memo omission in l2 is an explicit storage choice.
    """

    schema: int = schema_field(1)
    fits: Mapping[str, PackedFit] = record_field("state", default_factory=dict)
    scores: Mapping[str, float] = record_field("state", units="nats", default_factory=dict)
    bounds: Mapping[str, tuple[float, ...]] = record_field("state", units="nats", default_factory=dict)


@dataclass(frozen=True)
class MemoHits:
    """Reported deterministic memo hits; no scientific choice reads these counts."""

    fits: int = record_field("diagnostic", units="count", default=0)
    scores: int = record_field("diagnostic", units="count", default=0)
    bounds: int = record_field("diagnostic", units="count", default=0)
    completed: int = record_field("diagnostic", units="count", default=0)


@dataclass(frozen=True)
class SelectionSummary:
    """Typed block outcome; seconds live in run records, scientific fallbacks remain state."""

    incumbent_retained: bool = record_field("state")
    release_reused: bool = record_field("diagnostic")
    bank: BankSummary | None = record_field("state")
    attempted_objective: float = record_field("state", units="nats")
    selection_objective: float = record_field("state", units="nats")
    search_start: str = record_field("state")
    search_rounds: int = record_field("state", units="count")
    start_was_incumbent_panel: bool = record_field("state")
    incumbent_margin: float | None = record_field("state", units="nats")
    round_backstop: bool = record_field("state")
    update_backstop: bool = record_field("state")
    trajectory_best: bool = record_field("state")
    context_snaps: int = record_field("state", units="count")
    context_founders: int | None = record_field("state", units="count")
    free_rows: int = record_field("state", units="count")
    starts: int = record_field("state", units="count")
    searched_starts: int = record_field("state", units="count")
    tied_alternatives: int = record_field("state", units="count")
    withheld_by_ties: int = record_field("state", units="count")
    context_witnessed: int = record_field("state", units="count")
    cut_overflow: int = record_field("state", units="count")
    tie_events: TieCounts = record_field("diagnostic", default_factory=lambda: TieCounts(()))
    memo_hits: MemoHits = record_field("diagnostic", default_factory=MemoHits)


@dataclass(frozen=True)
class BlockSelection:
    """One block outcome with immutable selected panel, release and optional next-round memo."""

    schema: int = schema_field(1)
    index: int = record_field("state", units="block")
    panel: LocalPanel = record_field("call")
    outcome: SearchOutcome = record_field("state")
    release: PathRelease = record_field("call")
    memo: SelectionMemo | None = record_field("state")
    summary: SelectionSummary = record_field("report")
