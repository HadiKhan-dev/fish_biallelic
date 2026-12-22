"""Adaptive reversible block search with whole tied-class decisions.

Owns: the complete search state (SearchState) and its results (BlockSearch, SearchSummary, Omission), the per-K
archive, the score refresh with its exact-score backstop, selection of the winning panel set (select_scores), the
expansion loop and the search status; natural_k_ceiling.
Must not: read storage, the environment or a clock, log, choose routes or own an executor; the block runner
(run.py) and the stage layer do that. Diagnostics go only to the BlockDiagnostics the caller passes.
Method: docs/methods/discovery.md, units di21-di25.
Identity: archive and parent classes cut whole at ``beam_width`` (straddling through twice it); refresh visits K in
(|K - preferred K|, K) order, counts only cache misses and keeps the previous complete scored class when a new one
cannot fit; first-scored PanelScore objects are kept and the archive's fitted-key memory is permanent; ordinary moves
precede residual births, replacements come only after no improvement, the frozen K + 1 bridge family precedes its
K + 2 children; ``exact_score_backstop`` and ``expansion_backstop`` (K-scaled) and ``max_replacement_children`` are
budgets tested at class boundaries.

Every member of each K's leading NLL class is scored (marginal.py; memoized by panel key). The
best score class, then the smaller-K prior, chooses a complete alternative set. Byte order
only labels its representative. Each expansion freezes a complete unexpanded NLL class,
merges all peers' neighbours before reselecting, and tests budgets at class boundaries.
Computational omissions are recorded separately from complete fitted alternatives.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict, cast

import numpy as np

from haplotype_reconstruction.contracts.roles import record_field
from haplotype_reconstruction.core.concurrency import ThreadSource
from haplotype_reconstruction.core.progress import Progress
from haplotype_reconstruction.core.ties import (
    NOISE_MOTION,
    BlockQuanta,
    TieCounter,
    block_scale,
    fixed_policy,
    improves,
    tie_classes,
)

from .marginal import PanelScore, ScoreWorkspace, score_solutions, uniform_intervals

_DEFAULT_SCORE_SOLUTIONS = score_solutions
from .diagnostics import BlockDiagnostics
from .fixed_k.fit import prepare_workspace
from .fixed_k.workspace import FixedKWorkspace
from .moves import (
    DataBirths,
    GrowthInputs,
    MaximumCuts,
    SoftBirths,
    data_births,
    growth_inputs,
    initial_solutions,
    ordinary_moves,
    ordinary_moves_batch,
    replacements,
    soft_births,
)

_DEFAULT_ORDINARY_MOVES = ordinary_moves
from .panel import (
    FixedKSolution,
    archive_unknown_alleles,
    deduplicate,
    known_content_key,
    solution_tie_mask,
    whole_class_cut,
)
from ..shared.misfit import cohort_law, site_frequency, start_copy_mass
from .parameters import (
    DiscoveryParameters,
    SearchParameters,
)
from .residual_births import ResidualInputs
from .shadows import _score_key_digest, merge_dropout_shadows, shadow_drop_candidates

if TYPE_CHECKING:
    from collections.abc import Sequence

    from haplotype_reconstruction.core.ties import TieClasses

# Relative K of the moves a search step generates (death, same-K, birth, bridge).
_MOVE_OFFSETS = (-1, 0, 1, 2)

# Bounded LRU limits for SearchState caches (<= 64 MiB total, <= 2,048 entries each).
SEARCH_CACHE_MAX_ENTRIES = 2048
SEARCH_SCORE_CACHE_BYTES = 32 * 1024 * 1024
SEARCH_SOFT_CACHE_BYTES = 16 * 1024 * 1024
SEARCH_DATA_BIRTH_CACHE_BYTES = 16 * 1024 * 1024

__all__ = ["SearchState", "SearchSummary", "BlockSearch", "natural_k_ceiling", "select_scores"]


def _arr_bytes(obj: Any) -> int:
    return int(obj.nbytes) if obj is not None and hasattr(obj, "nbytes") else 0


def _solution_bytes(sol: Any) -> int:
    if sol is None:
        return 0
    total = (
        _arr_bytes(getattr(sol, "haplotypes", None))
        + _arr_bytes(getattr(sol, "assignments", None))
        + _arr_bytes(getattr(sol, "per_sample_cost", None))
        + _arr_bytes(getattr(sol, "unknown_slots", None))
        + _arr_bytes(getattr(sol, "tie_offsets", None))
        + _arr_bytes(getattr(sol, "tie_states", None))
        + len(getattr(sol, "key", b""))
        + 256
    )
    rle = getattr(sol, "bin_assignments", None)
    if rle is not None:
        total += (
            _arr_bytes(getattr(rle, "bin_starts", None))
            + _arr_bytes(getattr(rle, "bin_stops", None))
            + _arr_bytes(getattr(rle, "seg_offsets", None))
            + _arr_bytes(getattr(rle, "seg_bstart", None))
            + _arr_bytes(getattr(rle, "seg_bstop", None))
            + _arr_bytes(getattr(rle, "seg_a", None))
            + _arr_bytes(getattr(rle, "seg_b", None))
            + _arr_bytes(getattr(rle, "seg_cat", None))
            + _arr_bytes(getattr(rle, "tie_offsets", None))
            + _arr_bytes(getattr(rle, "tie_states", None))
            + _arr_bytes(getattr(rle, "unknown_float", None))
            + 256
        )
    return total


def _panel_score_bytes(key: Any, score: Any) -> int:
    return (len(key) if isinstance(key, (bytes, bytearray)) else 64) + _solution_bytes(getattr(score, "solution", None)) + 128


def _births_bytes(key: Any, outcome: Any) -> int:
    k_len = len(key) if isinstance(key, (bytes, bytearray)) else 64
    children = getattr(outcome, "children", ()) or ()
    omissions = getattr(outcome, "omissions", ()) or ()
    return k_len + sum(_solution_bytes(child) for child in children) + 256 * len(omissions) + 256


class _BoundedLRUCache(OrderedDict):
    """Entry- and byte-bounded LRU OrderedDict; ``get()`` refreshes recency, ``[]`` stays iteration-safe."""

    def __init__(self, max_entries: int, max_bytes: int, sizer: Callable[[Any, Any], int], items=()):
        self.max_entries = max(0, int(max_entries))
        self.max_bytes = max(0, int(max_bytes))
        self._sizer = sizer
        self._sizes: dict[Any, int] = {}
        self.nbytes = 0
        super().__init__()
        if items:
            pairs = items.items() if hasattr(items, "items") else items
            for key, value in pairs:
                self[key] = value

    def get(self, key: Any, default: Any = None) -> Any:
        if key in self:
            self.move_to_end(key)
            return super().__getitem__(key)
        return default

    def __setitem__(self, key: Any, value: Any) -> None:
        size = int(self._sizer(key, value))
        if self.max_entries <= 0 or self.max_bytes <= 0 or size > self.max_bytes:
            if key in self:
                del self[key]
            return
        old = self._sizes.get(key, 0)
        super().__setitem__(key, value)
        self.move_to_end(key)
        self._sizes[key] = size
        self.nbytes += size - old
        while len(self) > self.max_entries or self.nbytes > self.max_bytes:
            self.popitem(last=False)

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(key)
        self.nbytes -= self._sizes.pop(key, 0)

    def pop(self, key: Any, *args: Any) -> Any:
        existed = key in self
        val = super().pop(key, *args)
        if existed:
            self.nbytes -= self._sizes.pop(key, 0)
        return val

    def popitem(self, last: bool = True):
        key, val = super().popitem(last=last)
        self.nbytes -= self._sizes.pop(key, 0)
        return key, val

    def clear(self) -> None:
        super().clear()
        self._sizes.clear()
        self.nbytes = 0

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if key in self:
            return self.get(key)
        self[key] = default
        return default

    def update(self, *args: Any, **kwargs: Any) -> None:
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def copy(self) -> _BoundedLRUCache:
        return _BoundedLRUCache(self.max_entries, self.max_bytes, self._sizer, list(self.items()))

    def __reduce__(self):
        return (_BoundedLRUCache, (self.max_entries, self.max_bytes, self._sizer, list(self.items())))


class Omission(TypedDict):
    """A whole-class budget decision, in production order."""

    kind: str
    cause: str
    count: int
    scope: str
    count_kind: str


def contextual_omissions(items, k, phase):
    """Copy geometry omission scopes; never mutate cached generator receipts."""
    return [
        dict(item, scope=f"{item['scope']}; generating K={k} phase={phase}")
        if "landmark" in item["cause"] or "residual_group" in item["cause"]
        else item
        for item in items
    ]


@dataclass(frozen=True)
class SearchSummary:
    """Scientific search counts, status and selected-set decisions, plus diagnostics.

    k_values: int16[R] represented K values, ascending; k_log_scores: float64[R] the panel
        log score (forward marginal log likelihood under the copying model + telescoping K prior
        + unordered set code) of each K's completely scored leading NLL class. Selection uses score
        classes and smaller K.
    natural_k_ceiling: identifiability ceiling min(2 N_active, 2^L).
    expansions, data_starts, exact_scores, exact_score_cache_hits: work counts.
    residual_calls, residual_rows: soft-residual birth calls and the novel rows they emitted.
    limits: omitted tied-class/component causes, in first-occurrence order. Ranked truncations are
        excluded.
    heuristic_gauge_cuts: some expanded panel had K > 1, so its gauge rewires came from the
        heuristic cut search (reported here, not as a limit).
    stop_reason: "generated_neighbourhood_local_optimum", "incumbent_neighbourhood_search_limited"
        or "expansion_backstop".
    certified: the selected panel's generated, fixed-row-screened neighbourhood was completely
        generated and scored without improvement (a local certificate, not a global one).
        Deliberate ranked screen exclusions are outside that neighbourhood.
    Optional recorded diagnostics (defaults permit records that omit them):
    tie_quantum: the block's ``nll`` tie quantum (selection and archive orders).
    ambiguous: the winning score class after the wide-class rule and smaller-K prior has alternatives.
    tied_alternatives: the number of other members of that complete fitted set.
    score_margin: the selected score minus the best other represented K's score (inf if none).
    tie_events: core.ties.TieCounter record {kind: {decisions, inside_tie, wide, boundary}}.
    search_incomplete: a tied class was omitted or canonically truncated, or a whole candidate component was omitted.
    omissions: dictionaries with kind, cause, count, scope and count_kind (exact or lower_bound).
        kind is tie_class_at_budget, tie_class_truncated (gauge cuts cut canonically at their budget),
        backstop (a changed leading class left unscored at the exact-score backstop: a search limit), or
        ranked_truncation. Ordinary lower-ranked truncations are recorded but do not set search_incomplete
        or limits.
    unresolved: no scored incumbent exists; release an empty panel only in this case.
    archive_max_k: largest K ever added to the archive, even if subsequently pruned.
    shadow_merged: True when the single-block dropout-null shadow screen merged one or more rows from the
        pre-merge winning panel set (leaving ``certified=False``).
    shadow_merge_delta_nats: signed marginal log-score change (post-merge minus pre-merge, in nats) when
        ``shadow_merged`` is True; 0.0 otherwise.
    """

    k_values: np.ndarray = record_field("state", axes=("R",), dtype="int16")
    k_log_scores: np.ndarray = record_field("state", axes=("R",), dtype="float64", units="nats")
    natural_k_ceiling: int = record_field("state", dtype="int")
    expansions: int = record_field("state", dtype="int")
    data_starts: int = record_field("state", dtype="int")
    exact_scores: int = record_field("state", dtype="int")
    exact_score_cache_hits: int = record_field("state", dtype="int")
    residual_calls: int = record_field("state", dtype="int")
    residual_rows: int = record_field("state", dtype="int")
    limits: tuple[str, ...] = record_field("state", dtype="tuple[str, ...]")
    heuristic_gauge_cuts: bool = record_field("state", dtype="bool")
    stop_reason: str = record_field("state", dtype="str")
    certified: bool = record_field("state", dtype="bool")
    tie_quantum: float = record_field("state", dtype="float64", units="nats", default=0.0)
    ambiguous: bool = record_field("call", dtype="bool", default=False)
    tied_alternatives: int = record_field("call", dtype="int", default=0)
    score_margin: float = record_field("state", dtype="float64", units="nats", default=math.inf)
    tie_events: dict = record_field("diagnostic", dtype="TieCounts", default_factory=dict)
    search_incomplete: bool = record_field("state", dtype="bool", default=False)
    omissions: tuple = record_field("state", dtype="tuple[Omission,...]", default=())
    unresolved: bool = record_field("call", dtype="bool", default=False)
    # None means not measured in older records, not zero work/failures.
    archive_max_k: int | None = record_field("state", dtype="int | None", default=None)
    shadow_merged: bool = record_field("state", dtype="bool", default=False)
    shadow_merge_delta_nats: float = record_field("state", dtype="float64", units="nats", default=0.0)


@dataclass(frozen=True)
class BlockSearch:
    """Selected fitted alternative set and summary; selected=None means no scored incumbent.

    Alternatives contain the other winning score-class members after the smaller-K prior.
    The representative is a label for this complete set, never a search decision.
    """

    selected: FixedKSolution | None = record_field("state", dtype="FixedKSolution | None")
    summary: SearchSummary = record_field("state", dtype="SearchSummary")
    alternatives: tuple[FixedKSolution, ...] = record_field("state", dtype="tuple[FixedKSolution, ...]", default=())


def natural_k_ceiling(n_samples: int, n_sites: int) -> int:
    """The largest identifiable K: 2 copies per sample with depth, at most 2^L rows."""
    sample_ceiling = 2 * int(n_samples)
    if n_sites < sample_ceiling.bit_length():
        return min(sample_ceiling, 1 << int(n_sites))
    return sample_ceiling


def select_scores(
    values: Sequence[PanelScore],
    quantum: float,
    content: Callable[[FixedKSolution], bytes],
    *,
    reverse: bool,
) -> tuple[PanelScore, TieClasses]:
    """(representative, TieClasses): score classes, wide-class rule, then smaller K.

    ``values``: the scored panels; their ``log_score`` (nats) is ranked descending in tie classes of the fixed
    ``quantum`` (policy ``discovery.selection``, motion of kind ``nll``), then fewer founders (``k``), then
    ``content(solution)`` labels members. Returns the first panel in decision order and the TieClasses over
    ``values``. Content labels the representative only; SearchState.winning_scores retains every equally ranked panel.
    Mutates nothing; an empty ``values`` raises IndexError (no winner).
    """
    if not values:
        raise IndexError("select_scores requires at least one PanelScore")
    if not any(math.isfinite(score.log_score) for score in values):
        raise ValueError("select_scores received no finite panel log_score")
    classes = tie_classes(
        [score.log_score for score in values],
        fixed_policy("discovery.selection", quantum, reverse=reverse).quantum(),
        content=[content(score.solution) for score in values],
        secondary=[(score.k,) for score in values],
        descending=True,
        motion=NOISE_MOTION["nll"],
        reverse=reverse,
    )
    return values[classes.winner], classes


class _Archive:
    """Per K the retained panels in decision order: tie classes of NLL (kind ``nll``), the content
    key inside a class labels members. Each add
    receives a complete proposal round. The retained list combines previous members and the new
    arrivals before a whole-class cut at ``width``; a straddling hard-bound class is omitted whole."""

    def __init__(
        self, width: int, quanta: BlockQuanta, content, counter: TieCounter, observed=None, *, reverse: bool = False
    ):
        self.reverse = reverse
        self.width = int(width)
        self.quantum = float(quanta.nll)
        self.content = content
        self.counter = counter
        self.observed = observed
        self.fitted: dict[bytes, float] = {}
        self.beams: dict[int, list] = {}
        self.beam_classes: dict[int, list] = {}
        self.omissions: list[Omission] = []
        self.science: dict[bytes, bytes] = {}
        self.tied_science_keys = 0
        self.heavy_science_skipped = False
        self.max_k = 0

    def known_key(self, solution) -> bytes:
        """The panel's science (rows with alleles no assigned carrier observes masked).

        Uses bounded-cost ``archive_unknown_alleles`` (D04-19) so every panel—including heavily
        tied high-K panels—deduplicates cleanly in O(N * B_hmm * K + N * L * K) without any
        permanent latch or namespace split.
        """
        key = self.science.get(solution.key)
        if key is None:
            if self.observed is None or solution.assignments is None:
                key = solution.key
            else:
                key = known_content_key(
                    solution.haplotypes,
                    archive_unknown_alleles(
                        solution.assignments,
                        self.observed,
                        solution.k,
                        tie_mask=None if solution.bin_assignments is not None else solution_tie_mask(solution),
                        bin_assignments=solution.bin_assignments,
                    ),
                )
            self.science[solution.key] = key
        return key

    @staticmethod
    def _is_heavily_tied(solution) -> bool:
        rle = solution.bin_assignments
        return rle is not None and solution.k > 1 and len(rle.tie_states) > 4 * solution.k * max(1, int(rle.n_samples))

    def _prefers(self, candidate, incumbent) -> bool:
        if candidate.nll < incumbent.nll - self.quantum:
            return True
        if incumbent.nll < candidate.nll - self.quantum:
            return False
        return (candidate.key > incumbent.key) if self.reverse else (candidate.key < incumbent.key)

    def add(self, solutions) -> None:
        touched: dict[int, None] = {}
        by_science_cache: dict[int, dict[bytes, FixedKSolution]] = {}
        ordered_in = sorted(solutions, key=lambda panel: (panel.key, panel.nll))
        for solution in ordered_in:
            previous = self.fitted.get(solution.key)
            if previous is not None and not solution.nll < previous - self.quantum:
                continue
            self.fitted[solution.key] = solution.nll
            self.max_k = max(self.max_k, solution.k)
            panels = self.beams.setdefault(solution.k, [])
            by_science = by_science_cache.get(solution.k)
            if by_science is None:
                by_science = {}
                kept_panels: list | None = None
                for idx, entry in enumerate(panels):
                    sci_key = self.known_key(entry)
                    prev_entry = by_science.get(sci_key)
                    if prev_entry is None:
                        by_science[sci_key] = entry
                        if kept_panels is not None:
                            kept_panels.append(entry)
                    else:
                        if kept_panels is None:
                            kept_panels = list(panels[:idx])
                        if self._prefers(entry, prev_entry):
                            kept_panels = [p for p in kept_panels if p is not prev_entry]
                            kept_panels.append(entry)
                            by_science[sci_key] = entry
                        touched[solution.k] = None
                if kept_panels is not None:
                    panels[:] = kept_panels
                by_science_cache[solution.k] = by_science
            if previous is not None:
                panels[:] = [entry for entry in panels if entry.key != solution.key]
                old_science = self.science.pop(solution.key, None)
                if old_science is not None:
                    prev_entry = by_science.get(old_science)
                    if prev_entry is not None and prev_entry.key == solution.key:
                        del by_science[old_science]
                touched[solution.k] = None
            # Panels that differ only at alleles no assigned carrier observes are the same science: one archive
            # entry, the lower NLL beyond the quantum, else the canonical (smaller) key -- a label.
            was_cached = solution.key in self.science
            science = self.known_key(solution)
            if self._is_heavily_tied(solution) and not was_cached:
                self.tied_science_keys += 1
            twin = by_science.get(science)
            if twin is not None:
                if self._prefers(solution, twin):
                    panels[:] = [entry for entry in panels if entry is not twin]
                else:
                    continue
            panels.append(solution)
            by_science[science] = solution
            touched[solution.k] = None
        for k in touched:
            ordered, classes = self._ordered(self.beams[k])
            kept, _ = whole_class_cut(
                ordered,
                classes,
                self.width,
                cast(list[dict], self.omissions),
                cause="archive",
                scope=f"K={k} archive NLL classes",
            )
            self.beams[k] = kept
            self.beam_classes[k] = classes[: len(kept)]

    def _ordered(self, panels):
        """(panels in decision order, their NLL tie-class ids)."""
        if len(panels) == 1:
            return panels, [0]
        classes = tie_classes(
            [panel.nll for panel in panels],
            fixed_policy("discovery.archive", self.quantum, reverse=self.reverse).quantum(),
            content=[self.content(panel) for panel in panels],
            motion=NOISE_MOTION["nll"],
            reverse=self.reverse,
        )
        ordered = [panels[index] for index in classes.order]
        cut_inside = (
            len(ordered) > self.width
            and classes.classes[classes.order[self.width - 1]] == classes.classes[classes.order[self.width]]
        )
        self.counter.add("discovery.archive", classes, decided_inside=bool(classes.tied_winner or cut_inside))
        return ordered, [int(classes.classes[index]) for index in classes.order]

    def first_class(self, k: int) -> list:
        """The retained panels of K in the first NLL class, in decision order."""
        panels = list(self.beams.get(k, ()))
        if len(panels) <= 1:
            return panels
        classes = self.beam_classes.get(k)
        if classes is not None and len(classes) == len(panels):
            first_cls = classes[0]
            return [panel for panel, cls in zip(panels, classes, strict=True) if cls == first_cls]
        tie = tie_classes(
            [panel.nll for panel in panels],
            fixed_policy("discovery.archive", self.quantum, reverse=self.reverse).quantum(),
            content=[self.content(panel) for panel in panels],
            reverse=self.reverse,
        )
        return [panels[int(index)] for index in tie.order if tie.classes[int(index)] == 0]


# SearchState attributes a progress snapshot does not hold (SearchState.snapshot): the block's inputs, settings and
# derived constants, callbacks and the thread source, the progress capability, the archive (saved by its own
# fields below) and the evidence-only workspaces (fixed-K tables and fit memos, growth inputs, residual clustering
# memos, cutting rules, score tables), which a construction from the same inputs rebuilds.
_UNSAVED = frozenset(
    {
        "reverse",
        "keep",
        "threads",
        "diagnostics",
        "config",
        "search",
        "likelihood",
        "observed",
        "active",
        "ceiling",
        "cohort",
        "quanta",
        "content",
        "unknown_copy_mass",
        "workspace",
        "growth",
        "residual_inputs",
        "cuts",
        "score_workspace",
        "beam_width",
        "archive",
    }
)
# _Archive constants (settings, the content-key callback, the shared tie counter, the evidence mask).
_ARCHIVE_UNSAVED = frozenset({"reverse", "width", "quantum", "content", "counter", "observed"})


class SearchState:
    """Mutable history of one block search in canonical sample order.

    The unbounded score cache and permanent fitted archive are scientific state:
    eviction changes cache-miss budgets and admissible trajectories. Arrays are
    read-only inputs; all counters, caches and phase sets belong to this search.
    """

    reverse: bool
    keep: tuple[str, ...]
    threads: ThreadSource
    diagnostics: BlockDiagnostics | None
    config: DiscoveryParameters
    search: SearchParameters
    likelihood: np.ndarray
    observed: np.ndarray
    active: np.ndarray
    ceiling: int
    quanta: BlockQuanta
    counter: TieCounter
    content: Callable[[FixedKSolution], bytes]
    workspace: FixedKWorkspace
    growth: GrowthInputs
    residual_inputs: ResidualInputs
    cuts: MaximumCuts
    score_workspace: ScoreWorkspace | None
    archive: _Archive
    beam_width: int
    exact_scores: int
    seen_scored_keys: set[bytes]
    cache_hits: int
    residual_calls: int
    residual_rows: int
    heuristic_cuts: bool
    stop_reason: str
    expansions: int
    data_starts: int

    def __init__(
        self,
        likelihood: np.ndarray,
        observed: np.ndarray,
        config: DiscoveryParameters,
        *,
        bin_reset: float,
        intervals: np.ndarray | None = None,
        cohort: np.ndarray | None = None,
        reverse: bool = False,
        keep: tuple[str, ...] = (),
        diagnostics: BlockDiagnostics | None = None,
        threads: ThreadSource = 1,
        map_work=map,
    ) -> None:
        self.reverse = reverse
        self.keep = tuple(keep)
        self.threads = threads
        self.diagnostics = diagnostics
        search = config.search
        self.config = config
        self.search = search
        raw_gl = np.asarray(likelihood, dtype=np.float64, order="C")
        raw_obs = np.asarray(observed, dtype=np.bool_, order="C")
        valid_gl = np.isfinite(raw_gl).all(axis=2) & (raw_gl.min(axis=2) >= 0.0) & (raw_gl.sum(axis=2) > 0.0)
        if (raw_obs & ~valid_gl).any():
            observed = np.ascontiguousarray(raw_obs & valid_gl, dtype=np.bool_)
            likelihood = raw_gl.copy()
            likelihood[~observed] = 1.0 / 3.0
        self.likelihood = likelihood
        self.observed = observed
        self.active = np.ascontiguousarray(observed.any(axis=1))
        self.ceiling = natural_k_ceiling(int(self.active.sum()), likelihood.shape[1])
        self.cohort = cohort_law(cohort, likelihood.shape[:2])
        self.quanta = BlockQuanta.for_scale(block_scale(likelihood, observed, self.cohort))
        self.counter = TieCounter()
        self.content = lambda solution: solution.key
        # The unexplained copy's mass: discovery runs before the contig's estimate exists and starts from 1 / (2N)
        # (science.shared.misfit.start_copy_mass; N, the block's samples).
        self.unknown_copy_mass = start_copy_mass(likelihood.shape[0])
        self.workspace = prepare_workspace(
            likelihood,
            observed,
            config.model,
            self.quanta,
            bin_reset=bin_reset,
            intervals=intervals,
            cohort=self.cohort,
            reverse=reverse,
            threads=threads,
            unknown_copy_mass=self.unknown_copy_mass,
        )
        self.growth = growth_inputs(likelihood, observed, self.counter, reverse=reverse, keep=keep)
        self.residual_inputs = ResidualInputs(
            likelihood, observed, reverse=reverse, keep=keep, diagnostics=diagnostics, workspace=self.workspace
        )
        self.cuts = MaximumCuts(search.max_cut_ties, reverse=reverse, keep=keep)
        every = bool(self.active.all())
        if self.active.any() and likelihood.shape[1] > 0:
            self.score_workspace = ScoreWorkspace(
                likelihood if every else likelihood[self.active],
                observed if every else observed[self.active],
                uniform_intervals(likelihood.shape[1], bin_reset, config.model.snps_per_bin) if intervals is None
                else intervals,
                self.unknown_copy_mass,
                cohort=self.cohort if every else self.cohort[self.active],
                site_frequency=site_frequency(self.cohort),
                threads=threads,
                map_work=map_work,
            )
        else:
            self.score_workspace = None
        width = search.beam_width
        self.archive = _Archive(width, self.quanta, self.content, self.counter, observed, reverse=reverse)
        self.beam_width = int(search.beam_width)
        self.representatives: dict[int, FixedKSolution] = {}
        self.score_cache: _BoundedLRUCache = _BoundedLRUCache(
            SEARCH_CACHE_MAX_ENTRIES, SEARCH_SCORE_CACHE_BYTES, _panel_score_bytes
        )
        self.seen_scored_keys: set[bytes] = set()
        # Compact eviction-immune scalar score map (20-byte digest -> 4 float64s, ~120 B/panel):
        # preserves exact marginal scores across score_cache LRU evictions without holding FixedKSolution arrays.
        self._scalar_scores: dict[bytes, tuple[float, float, float, float]] = {}
        self.scores: dict[int, PanelScore] = {}
        self.class_scores: dict[int, tuple[PanelScore, ...]] = {}
        self.scored_class_keys: dict[int, tuple[bytes, ...]] = {}
        self.omissions: list[Omission] = []
        self.omission_keys: set[tuple] = set()
        self.soft_cache: _BoundedLRUCache = _BoundedLRUCache(
            SEARCH_CACHE_MAX_ENTRIES, SEARCH_SOFT_CACHE_BYTES, _births_bytes
        )
        self.data_birth_cache: _BoundedLRUCache = _BoundedLRUCache(
            SEARCH_CACHE_MAX_ENTRIES, SEARCH_DATA_BIRTH_CACHE_BYTES, _births_bytes
        )
        self.limits: list[str] = []
        self.exact_scores = 0
        self.cache_hits = 0
        self.ordinary_expanded: set[bytes] = set()
        self.residual_expanded: set[bytes] = set()
        self.ordinary_complete: dict[bytes, bool] = {}
        self.residual_complete: dict[bytes, bool] = {}
        self.generated_offsets: dict[bytes, set[int]] = {}
        self.no_improvement: set[bytes] = set()
        self.residual_calls = 0
        self.residual_rows = 0
        self.heuristic_cuts = False
        self.stop_reason = ""
        self.expansions = 0
        self.data_starts = 0

    # ---------------------------------------------------------------------------------- scoring
    def omit(self, cause, count, scope, count_kind="exact", token=None, kind="tie_class_at_budget"):
        """Record a computational omission, once per complete candidate group."""
        identity = (cause, scope, token)
        if count and identity not in self.omission_keys:
            self.omission_keys.add(identity)
            self.omissions.append(dict(kind=kind, cause=cause, count=int(count), scope=scope, count_kind=count_kind))
            if kind != "ranked_truncation":
                self.limits.append(cause)

    def refresh(self, preferred_k: int) -> bool:
        """Score (marginal likelihood, marginal.py) complete leading NLL classes, nearest K first; cache by panel key.

        When the next class cannot be fully scored, retain that K's last complete scored class.
        Cached members never allow a prefix of the new class to displace the incumbent.
        """
        omitted = stopped = False
        use_scalars = score_solutions is _DEFAULT_SCORE_SOLUTIONS
        backstop = self.search.exact_score_backstop(self.archive.max_k)
        for k in sorted(self.archive.beams, key=lambda value: (abs(value - preferred_k), value)):
            group = self.archive.first_class(k)
            if not group:
                continue
            keys = tuple(sorted(panel.key for panel in group))
            if keys == self.scored_class_keys.get(k):
                continue
            group_scores: dict[bytes, PanelScore] = {}
            novel = []
            novel_keys: set[bytes] = set()
            unseen_count = 0
            for panel in group:
                if panel.key in group_scores or panel.key in novel_keys:
                    continue
                digest = _score_key_digest(panel.key)
                cached = self.score_cache.get(panel.key)
                if cached is not None:
                    group_scores[panel.key] = cached
                    self.seen_scored_keys.add(digest)
                    if digest not in self._scalar_scores:
                        self._scalar_scores[digest] = (
                            cached.log_likelihood,
                            cached.log_k_prior,
                            cached.log_set_code,
                            cached.log_score,
                        )
                else:
                    scalars = self._scalar_scores.get(digest) if use_scalars else None
                    if scalars is not None:
                        rebuilt = PanelScore(panel, scalars[0], scalars[1], scalars[2], scalars[3])
                        group_scores[panel.key] = rebuilt
                        self.score_cache[panel.key] = rebuilt
                        self.seen_scored_keys.add(digest)
                    else:
                        novel.append(panel)
                        novel_keys.add(panel.key)
                        if digest not in self.seen_scored_keys:
                            unseen_count += 1
            if unseen_count and (stopped or (self.exact_scores >= backstop and self.exact_scores > 0)):
                self.omit(
                    "exact_score_ranked_truncation",
                    unseen_count,
                    f"K={k} leading NLL class",
                    token=keys,
                    kind="backstop",
                )
                stopped = True
                continue
            if self.exact_scores + unseen_count > 2 * backstop:
                self.omit("exact_score_tie_class_at_budget", unseen_count, f"K={k} leading NLL class", token=keys)
                omitted = stopped = True
                continue
            self.cache_hits += len(group) - len(novel)
            assert self.score_workspace is not None
            scored = score_solutions(self.score_workspace, novel, self.active)
            for score in scored:
                digest = _score_key_digest(score.solution.key)
                group_scores[score.solution.key] = score
                self.score_cache[score.solution.key] = score
                self.seen_scored_keys.add(digest)
                self._scalar_scores[digest] = (
                    score.log_likelihood,
                    score.log_k_prior,
                    score.log_set_code,
                    score.log_score,
                )
            self.exact_scores += unseen_count
            values = tuple(group_scores[panel.key] for panel in group)
            finite_values = tuple(score for score in values if math.isfinite(score.log_score))
            if not finite_values:
                self.class_scores.pop(k, None)
                self.scored_class_keys.pop(k, None)
                self.representatives.pop(k, None)
                self.scores.pop(k, None)
                continue
            self.class_scores[k] = finite_values
            self.scored_class_keys[k] = keys
            representative, _ = select_scores(finite_values, self.quanta.nll, self.content, reverse=self.reverse)
            self.representatives[k] = representative.solution
            self.scores[k] = representative
        return omitted

    def winning_scores(self, values=None, classes=None):
        """The complete score class under leader-anchored score bands and the smaller-K prior (D04-04)."""
        if values is None:
            _, classes, values = self.selection()
        ordered = [values[int(index)] for index in classes.order if int(classes.classes[int(index)]) == 0]
        maximum = max(score.log_score for score in ordered)
        band = float(classes.quantum)
        if math.isfinite(maximum):
            group = [score for score in ordered if score.log_score >= maximum - band]
        else:
            group = [score for score in ordered if score.log_score == maximum]
        best_k = min(score.k for score in group)
        return tuple(score for score in group if score.k == best_k)

    def selection_value(self):
        return max(score.log_score for score in self.winning_scores())

    def selection(self):
        """(selected PanelScore, its tie classes, the scores in class-input order): score classes
        (kind ``nll``, descending), then smaller K, then the content key."""
        values = [score for k in sorted(self.class_scores) for score in self.class_scores[k]]
        winner, classes = select_scores(values, self.quanta.nll, self.content, reverse=self.reverse)
        return winner, classes, values

    def selected(self):
        return self.selection()[0]

    def margin_and_ties(self):
        """(score margin of the selected panel over the best other K, tied alternatives)."""
        best, classes, values = self.selection()
        others = [score.log_score for score in values if score.k != best.k]
        margin = self.selection_value() - max(others) if others else math.inf
        tied = len(self.winning_scores(values, classes)) - 1
        return best, margin, tied

    # ---------------------------------------------------------------------------------- moves
    def beam(self, k: int):
        """The panels of K to expand: the archive's leading whole NLL classes up to the beam width."""
        panels = list(self.archive.beams.get(k, ()))
        omissions: list[dict] = []
        kept, _ = whole_class_cut(
            panels,
            self.archive.beam_classes.get(k, list(range(len(panels)))),
            self.beam_width,
            omissions,
            cause="beam",
            scope=f"K={k} expansion NLL classes",
        )
        for item in omissions:
            self.omit(**item, token=tuple(sorted(panel.key for panel in panels[len(kept) :])))
        return kept

    def soft(self, solution) -> SoftBirths:
        if solution.k >= self.ceiling:
            return SoftBirths((), 0, 0)
        return soft_births(
            self.workspace,
            solution,
            self.likelihood,
            self.residual_inputs,
            self.config,
            self.soft_cache,
            counter=self.counter,
        )

    def start(self) -> None:
        if not self.active.any() or self.likelihood.shape[1] == 0:
            return
        data_solutions = initial_solutions(
            self.workspace,
            self.likelihood,
            self.active,
            self.config,
            counter=self.counter,
            # Omission records are the generator's omission dictionaries (the TypedDict view of them).
            omissions=self.omissions,  # type: ignore[arg-type]
            keep=self.keep,
        )
        self.omissions = contextual_omissions(self.omissions, 1, "initial")
        self.limits.extend(item["cause"] for item in self.omissions if item.get("kind") != "ranked_truncation")
        self.data_starts = len(data_solutions)
        self.archive.add(data_solutions)
        self.refresh(1)

    def parent_group(self, k, expanded):
        """The next entire unexpanded NLL class in the selected K's frozen beam."""
        panels = self.beam(k)
        if not panels:
            return ()
        beam_classes = self.archive.beam_classes.get(k)
        if beam_classes is not None and len(beam_classes) >= len(panels):
            # ``panels`` is already in decision order with non-decreasing class ids from ``_Archive._ordered``.
            index = 0
            total = len(panels)
            while index < total:
                cls = beam_classes[index]
                end = index + 1
                while end < total and beam_classes[end] == cls:
                    end += 1
                group = tuple(panels[i] for i in range(index, end) if panels[i].key not in expanded)
                if group:
                    return group
                index = end
            return ()
        classes = tie_classes(
            [panel.nll for panel in panels],
            fixed_policy("discovery.archive", self.quanta.nll, reverse=self.reverse).quantum(),
            content=[self.content(panel) for panel in panels],
            reverse=self.reverse,
        )
        for cls in sorted(set(classes.classes.tolist())):
            group = tuple(panels[int(i)] for i in classes.members(cls) if panels[int(i)].key not in expanded)
            if group:
                return group
        return ()

    def expand(self, parents, phase: str, before) -> None:
        """Generate all peers' neighbours before testing improvement or selecting a new K."""
        if isinstance(parents, FixedKSolution):
            parents = (parents,)
        config = self.config
        search = self.search
        parent_k = parents[0].k
        baseline = self.selection_value()
        generated: list[FixedKSolution] = []
        births: list[FixedKSolution] = []
        result: SoftBirths | DataBirths
        local_limits: list[str] = []
        omissions: list[dict] = []
        expanded = self.ordinary_expanded if phase == "ordinary" else self.residual_expanded
        expanded.update(parent.key for parent in parents)
        if phase == "ordinary" and len(parents) > 1 and ordinary_moves is _DEFAULT_ORDINARY_MOVES:
            batch_moves = ordinary_moves_batch(
                self.workspace,
                parents,
                self.likelihood,
                self.growth,
                self.ceiling,
                self.cuts,
                config,
                counter=self.counter,
                birth_cache=self.data_birth_cache,
            )
            for parent, moves in zip(parents, batch_moves, strict=True):
                self.heuristic_cuts |= parent.k > 1 and self.cuts.heuristic(parent.k)
                generated.extend(moves.children)
                births.extend(moves.births)
                local_limits.extend(moves.limits)
                omissions.extend(contextual_omissions(moves.omissions, parent.k, phase))
        else:
            for parent in parents:
                if phase == "ordinary":
                    moves = ordinary_moves(
                        self.workspace,
                        parent,
                        self.likelihood,
                        self.growth,
                        self.ceiling,
                        self.cuts,
                        config,
                        counter=self.counter,
                        birth_cache=self.data_birth_cache,
                    )
                    self.heuristic_cuts |= parent.k > 1 and self.cuts.heuristic(parent.k)
                    generated.extend(moves.children)
                    births.extend(moves.births)
                    local_limits.extend(moves.limits)
                    omissions.extend(contextual_omissions(moves.omissions, parent.k, phase))
                else:
                    result = self.soft(parent)
                    self.residual_calls += 1
                    self.residual_rows += result.emitted
                    generated.extend(result.children)
                    births.extend(result.children)
                    omissions.extend(contextual_omissions(result.omissions, parent.k, phase))
        before_refresh_omissions = len(self.omissions)
        self.archive.add(deduplicate(generated, reverse=self.reverse))
        self.refresh(parent_k)
        if not improves(self.selection_value(), baseline, self.quanta.improvement):
            # Pool births, excluding the whole frozen parent class before applying the replacement budget.
            children, _ = replacements(
                self.workspace,
                parents[0],
                deduplicate(births, reverse=self.reverse),
                config,
                self.search.replacement_children_limit(parent_k),
                omissions=omissions,
                peers=parents[1:],
            )
            generated.extend(children)
            self.archive.add(children)
            self.refresh(parent_k)
        if (
            phase == "residual"
            and self.scores
            and not improves(self.selection_value(), baseline, self.quanta.improvement)
            and parent_k + 2 <= self.ceiling
            and parent_k + 1 in self.class_scores
        ):
            # Freeze all data-selected tied K+1 bridge parents before adding any bridge children.
            bridge_values = self.class_scores[parent_k + 1]
            _, bridge_classes = select_scores(bridge_values, self.quanta.nll, self.content, reverse=self.reverse)
            bridges = self.winning_scores(bridge_values, bridge_classes)
            paired: list[FixedKSolution] | tuple[FixedKSolution, ...] = []
            for bridge_score in bridges:
                bridge = bridge_score.solution
                result = data_births(
                    self.workspace,
                    bridge,
                    self.growth,
                    config.model.max_iterations,
                    search,
                    counter=self.counter,
                    cache=self.data_birth_cache,
                )
                omissions.extend(contextual_omissions(result.omissions, bridge.k, "bridge"))
                cast(list[FixedKSolution], paired).extend(child for child in result.children if child.k == parent_k + 2)
                result = self.soft(bridge)
                self.residual_calls += 1
                self.residual_rows += result.emitted
                omissions.extend(contextual_omissions(result.omissions, bridge.k, "bridge"))
                cast(list[FixedKSolution], paired).extend(child for child in result.children if child.k == parent_k + 2)
            paired = deduplicate(paired, reverse=self.reverse)
            generated.extend(paired)
            self.archive.add(paired)
            self.refresh(parent_k)
        local_limits.extend(
            item["cause"]
            for item in self.omissions[before_refresh_omissions:]
            if item.get("kind") != "ranked_truncation"
        )
        self.omissions.extend(cast(list[Omission], omissions))
        local_limits.extend(item["cause"] for item in omissions if item.get("kind") != "ranked_truncation")
        complete = self.ordinary_complete if phase == "ordinary" else self.residual_complete
        no_gain = not improves(self.selection_value(), baseline, self.quanta.improvement)
        for parent in parents:
            complete[parent.key] = not local_limits
            if phase == "residual" and no_gain:
                self.no_improvement.add(parent.key)
            self.generated_offsets.setdefault(parent.key, set()).update(
                child.k - parent_k for child in generated if child.k - parent_k in _MOVE_OFFSETS
            )
        self.limits.extend(local_limits)
        self.expansions += len(parents)

    # ---------------------------------------------------------------------------------- progress
    @staticmethod
    def _clone_state_value(value: Any) -> Any:
        """Clone mutable containers in ``SearchState``/``_Archive`` without duplicating immutable solutions."""
        if isinstance(value, _BoundedLRUCache):
            return value.copy()
        if isinstance(value, TieCounter):
            from copy import deepcopy

            return deepcopy(value)
        if isinstance(value, set):
            return set(value)
        if isinstance(value, list):
            return [SearchState._clone_state_value(item) for item in value]
        if isinstance(value, dict):
            return {k: SearchState._clone_state_value(v) for k, v in value.items()}
        return value

    def snapshot(self) -> dict:
        """The search's state at an expansion boundary, for a progress snapshot (store.progress).

        Everything the rest of the search reads or reports except _UNSAVED: the archive (fitted keys, beams and
        classes, omissions, science keys), the score cache, scores, scored classes and representatives, the soft
        birth memo (a miss records tie decisions, so a refill would count them twice), the expansion sets,
        completeness and offsets, limits, omissions and every counter, and the tie counter; plus the workspace's
        fit-schedule counts and the collector's clique statistics (diagnostics). Not saved: inputs, settings,
        callbacks and the evidence-only workspaces, which a construction from the same inputs rebuilds; their fit,
        clustering and score memos are exact (a resumed block refits what they held, with equal results and no
        tie decisions; only the diagnostic fit-schedule counts then count the refits too)."""
        return dict(
            state={
                name: self._clone_state_value(value)
                for name, value in vars(self).items()
                if name not in _UNSAVED
            },
            archive={
                name: self._clone_state_value(value)
                for name, value in vars(self.archive).items()
                if name not in _ARCHIVE_UNSAVED
            },
            fit_counts=(dict(self.workspace.fit_schedule_counts), dict(self.workspace.endpoint_family_counts)),
            cliques=None if self.diagnostics is None else list(self.diagnostics.clique_statistics),
        )

    def restore(self, saved: dict) -> None:
        """Continue a snapshot on this search, freshly constructed from the same inputs (its start is not run)."""
        cache_specs = {
            "score_cache": (SEARCH_CACHE_MAX_ENTRIES, SEARCH_SCORE_CACHE_BYTES, _panel_score_bytes),
            "soft_cache": (SEARCH_CACHE_MAX_ENTRIES, SEARCH_SOFT_CACHE_BYTES, _births_bytes),
            "data_birth_cache": (SEARCH_CACHE_MAX_ENTRIES, SEARCH_DATA_BIRTH_CACHE_BYTES, _births_bytes),
        }
        for name, value in saved["state"].items():
            if name in _UNSAVED:
                continue
            if name in cache_specs:
                max_entries, max_bytes, sizer = cache_specs[name]
                value = _BoundedLRUCache(max_entries, max_bytes, sizer, dict(value))
            elif name == "seen_scored_keys":
                value = set(value)
            else:
                value = self._clone_state_value(value)
            setattr(self, name, value)
        if "seen_scored_keys" not in saved["state"]:
            self.seen_scored_keys = {_score_key_digest(key) for key in self.score_cache}
        if "_scalar_scores" not in saved["state"]:
            self._scalar_scores = {
                _score_key_digest(key): (sc.log_likelihood, sc.log_k_prior, sc.log_set_code, sc.log_score)
                for key, sc in self.score_cache.items()
            }
        for name, value in saved["archive"].items():
            if name not in _ARCHIVE_UNSAVED:
                setattr(self.archive, name, self._clone_state_value(value))
        self.archive.counter = self.counter
        schedule, families = saved["fit_counts"]
        self.workspace.fit_schedule_counts.clear()
        self.workspace.fit_schedule_counts.update(schedule)
        self.workspace.endpoint_family_counts.clear()
        self.workspace.endpoint_family_counts.update(families)
        if self.diagnostics is not None and saved["cliques"] is not None:
            self.diagnostics.clique_statistics[:] = saved["cliques"]

    def run(self, progress: Progress | None = None) -> None:
        """The search: its start, then expansions until a stop. ``progress`` (core.progress): at every expansion
        boundary the search offers its "discovery" frame (snapshot); a resumed search restores it and continues from
        that boundary, past the start and past the boundary's own snapshot."""
        saved = None if progress is None else progress.take("discovery")
        if saved is not None:
            self.restore(saved)
        else:
            self.start()
            if not self.scores:
                self.stop_reason = "no_incumbent_search_limited"
                return
        resumed = saved is not None
        search = self.search
        while True:
            if progress is not None and not resumed:
                progress.boundary("discovery", self.snapshot)
            resumed = False
            if not self.scores:
                self.stop_reason = "no_incumbent_search_limited"
                break
            before = self.selected()
            parents = self.parent_group(before.k, self.ordinary_expanded)
            phase = "ordinary"
            if not parents:
                parents = self.parent_group(before.k, self.residual_expanded)
                phase = "residual"
            if not parents:
                self.stop_reason = (
                    "generated_neighbourhood_local_optimum"
                    if not self.limits
                    else "incumbent_neighbourhood_search_limited"
                )
                break
            budget = search.expansion_backstop(self.archive.max_k)
            if (self.expansions >= budget and self.expansions > 0) or self.expansions + len(parents) > 2 * budget:
                if self.expansions >= budget and self.expansions > 0:
                    kind = "backstop"
                    cause = "expansion_ranked_truncation"
                else:
                    kind = "tie_class_at_budget"
                    cause = "expansion_tie_class_at_budget"
                self.omit(
                    cause,
                    len(parents),
                    f"K={before.k} {phase} next parent class",
                    token=tuple(sorted(parent.key for parent in parents)),
                    kind=kind,
                )
                self.stop_reason = "expansion_backstop"
                break
            self.expand(parents, phase, before)

    def certified(self, key: bytes, best_k: int, unique_limits) -> bool:
        offsets = self.generated_offsets.get(key, set())
        return bool(
            key in self.ordinary_expanded
            and key in self.residual_expanded
            and self.ordinary_complete.get(key, False)
            and self.residual_complete.get(key, False)
            and all(
                best_k + offset in self.scores
                and (
                    not (group := self.archive.first_class(best_k + offset))
                    or tuple(sorted(panel.key for panel in group)) == self.scored_class_keys.get(best_k + offset)
                )
                for offset in offsets
            )
            and key in self.no_improvement
            and not unique_limits
        )


def _search(
    likelihood: np.ndarray,
    observed: np.ndarray,
    config: DiscoveryParameters,
    *,
    bin_reset: float,
    intervals: np.ndarray | None = None,
    cohort: np.ndarray | None = None,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
    diagnostics: BlockDiagnostics | None = None,
    threads: ThreadSource = 1,
    map_work=map,
    progress: Progress | None = None,
) -> BlockSearch:
    """The search of a block whose samples are in canonical order (see search_block); ``progress``: the block's
    partial-progress capability (SearchState.run); ``bin_reset``: run.block_bin_reset; ``intervals``: float64[L - 1]
    Morgans between adjacent sites (run.block_intervals; None: evenly spaced at the bin gap)."""
    forward = SearchState(
        likelihood,
        observed,
        config,
        bin_reset=bin_reset,
        intervals=intervals,
        cohort=cohort,
        reverse=reverse,
        keep=keep,
        diagnostics=diagnostics,
        threads=threads,
        map_work=map_work,
    )
    forward.run(progress)
    omissions = [*forward.omissions, *forward.archive.omissions]
    limits = list(forward.limits)
    limits.extend(item["cause"] for item in omissions if item.get("kind") != "ranked_truncation")
    unique_limits = tuple(dict.fromkeys(limits))
    best = None
    margin, tied, certified = math.inf, 0, False
    shadow_merged = False
    shadow_merge_delta_nats = 0.0
    winners: list[PanelScore] | tuple[PanelScore, ...] = ()
    if forward.scores:
        assert forward.score_workspace is not None
        best, classes, values = forward.selection()
        winners = forward.winning_scores(values, classes)
        pre_merge_log_score = max(score.log_score for score in winners)
        others = [score.log_score for score in values if score.k != best.k]
        margin = pre_merge_log_score - max(others) if others else math.inf
        tied = len(winners) - 1
        forward.counter.add("discovery.selection", classes)
        pre_merge_k = max(score.k for score in winners)
        clean_cache: dict[bytes, bool] = {}
        shadow_omissions: list[dict] = []
        merged_winners, added_exact, added_hits, shadow_merged = merge_dropout_shadows(
            winners,
            likelihood=forward.likelihood,
            observed=forward.observed,
            active=forward.active,
            workspace=forward.workspace,
            score_workspace=forward.score_workspace,
            score_cache=forward.score_cache,
            max_iterations=config.model.max_iterations,
            quantum=forward.quanta.nll,
            content=forward.content,
            reverse=forward.reverse,
            counter=forward.counter,
            archive_scores=forward.class_scores,
            clean_cache=clean_cache,
            beam_width=forward.beam_width,
            screen_width=config.search.death_screen_width,
            exact_budget=max(24, config.search.exact_score_backstop(pre_merge_k)),
            omissions=shadow_omissions,
            seen_scored_keys=forward.seen_scored_keys,
            scalar_scores=forward._scalar_scores,
        )
        if shadow_omissions:
            omissions.extend(cast(list[Omission], shadow_omissions))
            limits.extend(item["cause"] for item in shadow_omissions if item.get("kind") != "ranked_truncation")
            unique_limits = tuple(dict.fromkeys(limits))
        forward.exact_scores += added_exact
        forward.cache_hits += added_hits
        if shadow_merged:
            winners = merged_winners
            best = winners[0]
            merged_k = best.k
            ll_screen = forward.workspace.log_probs
            for k_val in list(forward.class_scores):
                if k_val == merged_k:
                    continue
                if k_val > pre_merge_k:
                    forward.class_scores.pop(k_val, None)
                    forward.scores.pop(k_val, None)
                    forward.representatives.pop(k_val, None)
                    continue
                clean_list = []
                for sc in forward.class_scores[k_val]:
                    is_clean = clean_cache.get(sc.solution.key)
                    if is_clean is None:
                        is_clean = not shadow_drop_candidates(
                            sc.solution.haplotypes,
                            sc.solution.assignments,
                            forward.active,
                            ll_screen,
                            forward.observed,
                            bin_assignments=sc.solution.bin_assignments,
                        )
                        clean_cache[sc.solution.key] = is_clean
                    if is_clean:
                        clean_list.append(sc)
                clean_group = tuple(clean_list)
                if clean_group:
                    forward.class_scores[k_val] = clean_group
                    rep, _ = select_scores(clean_group, forward.quanta.nll, forward.content, reverse=forward.reverse)
                    forward.scores[k_val] = rep
                    forward.representatives[k_val] = rep.solution
                else:
                    forward.class_scores.pop(k_val, None)
                    forward.scores.pop(k_val, None)
                    forward.representatives.pop(k_val, None)
            forward.class_scores[merged_k] = tuple(winners)
            forward.scores[merged_k] = best
            forward.representatives[merged_k] = best.solution
            best_merged_score = max(score.log_score for score in winners)
            shadow_merge_delta_nats = float(best_merged_score - pre_merge_log_score)
            others = [
                score.log_score
                for k_val, group in forward.class_scores.items()
                if k_val != merged_k
                for score in group
            ]
            margin = best_merged_score - max(others) if others else math.inf
            tied = len(winners) - 1
        certified = (
            (not shadow_merged)
            and forward.stop_reason == "generated_neighbourhood_local_optimum"
            and all(forward.certified(score.solution.key, score.k, unique_limits) for score in winners)
        )
    k_values = np.array(sorted(forward.scores), dtype=np.int16)
    stop_reason = forward.stop_reason
    if unique_limits and stop_reason == "generated_neighbourhood_local_optimum":
        stop_reason = "incumbent_neighbourhood_search_limited"
    summary = SearchSummary(
        k_values=k_values,
        k_log_scores=np.array(
            [max(score.log_score for score in forward.class_scores[int(k)]) for k in k_values], dtype=np.float64
        ),
        natural_k_ceiling=int(forward.ceiling),
        expansions=int(forward.expansions),
        data_starts=int(forward.data_starts),
        exact_scores=int(forward.exact_scores),
        exact_score_cache_hits=int(forward.cache_hits),
        residual_calls=int(forward.residual_calls),
        residual_rows=int(forward.residual_rows),
        limits=unique_limits,
        heuristic_gauge_cuts=bool(forward.heuristic_cuts),
        stop_reason=stop_reason,
        certified=bool(certified),
        tie_quantum=float(forward.quanta.nll),
        ambiguous=bool(tied > 0),
        tied_alternatives=int(tied),
        score_margin=float(margin),
        tie_events={
            entry.kind: dict(
                decisions=entry.decisions, inside_tie=entry.inside_tie, wide=entry.wide, boundary=entry.boundary
            )
            for entry in forward.counter.record().entries
        },
        search_incomplete=any(item.get("kind") != "ranked_truncation" for item in omissions),
        omissions=tuple(omissions),
        unresolved=best is None,
        archive_max_k=int(forward.archive.max_k),
        shadow_merged=bool(shadow_merged),
        shadow_merge_delta_nats=float(shadow_merge_delta_nats),
    )
    if diagnostics is not None:
        diagnostics.capture_fit_counts(forward.workspace.fit_schedule_counts, forward.workspace.endpoint_family_counts)
    alternatives = tuple(
        score.solution for score in winners if score.solution.key != cast(PanelScore, best).solution.key
    )
    return BlockSearch(selected=None if best is None else best.solution, summary=summary, alternatives=alternatives)
