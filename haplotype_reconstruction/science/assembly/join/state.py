"""The search state consumed by the count drivers.

PanelSearch owns the arrays and
caches; the drivers mutate only the census, history, tags and family lists below.
A panel change always goes through set_panel, preserving canonical slot order.
Concurrent work returns results in input order. Scores are float64[S], and rows
are int64[K,B]. Their sample, founder and block axes are never reordered here.

Owns: the typed search-state protocol shared by count drivers.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj21.
Invariant: Panel writes pass through set_panel; census, history and tags follow the driver decision order.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar

import numpy as np

from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.ties import TieSettings

from .. import orders as tie_rules

DEFAULT_TIE_SETTINGS = TieSettings()
_SEED_SOURCE_RE = re.compile(r"/seed[0-9]+(?:/|$)")

if TYPE_CHECKING:
    from haplotype_reconstruction.core.ties import TieCounter

    from ..count_rule.geometry import RowGeometry
    from .certify import PanelForwards
    from .count_step import CountStep

Path = tuple[int, ...]
Panel = list[Path]
PanelKey = tuple[Path, ...]
T = TypeVar("T")
U = TypeVar("U")


def search_tie_policy(
    name: str, quantum_kind: Literal["join_ll", "join_ll_wide", "join_proxy"], settings: TieSettings
) -> ties.TiePolicy:
    """Use the requested join decision scale with the caller's convention reversal."""
    if quantum_kind == "join_ll":
        return ties.policy(name, kind="join_ll", reverse=settings.reverse)
    if quantum_kind == "join_ll_wide":
        return ties.policy(name, kind="join_ll_wide", reverse=settings.reverse)
    if quantum_kind == "join_proxy":
        return ties.policy(name, kind="join_proxy", reverse=settings.reverse)
    raise ValueError(f"unknown join tie scale: {quantum_kind}")


class SearchState(Protocol):
    """Mutable, task-local search state; no storage or runtime effects are required.

    CountCensus is the frozen output snapshot; count is its working accumulator.
    The lock protects family append operations during duplicate-seed refits.
    Only count_step increments count_steps. No driver writes selected or its
    score arrays directly. claim is a boundary callback, never a science choice.
    """

    selected: Panel
    baseline_scores: np.ndarray
    likelihood: float
    candidates: Panel
    born: set[Path]
    births_frozen: bool
    count_states: set[PanelKey]
    sizes: list[int]
    cleanup_steps: set[int]
    count: dict[str, Any]
    events: list[dict[str, Any]]
    refit_events: dict[str, list[dict[str, Any]]] | None
    release_families: list[dict[str, Any]]
    seed_families: dict[str, list[dict[str, Any]]]
    count_steps: int
    count_backstop: int
    sweep_backstop: int
    birth_sets: int
    forwards_kept: int
    block_offsets: np.ndarray
    tie_counter: TieCounter
    tie_settings: TieSettings
    tie_lock: Lock
    geometry: RowGeometry
    counter: CountStep
    # The batch linker's path score (None: content alone decides inside tie classes).
    linkage: Callable[[Path], float] | None

    def set_panel(self, panel: Sequence[Path], scores: np.ndarray, likelihood: float) -> None: ...
    def panel_forwards(self, panel: Sequence[Path], wanted: np.ndarray | None = None) -> PanelForwards: ...
    def certify(self, *args: Any, **kwargs: Any) -> Any: ...
    def concurrent(self, function: Callable[[T], U], items: Sequence[T]) -> list[U]: ...
    def claim(self) -> int: ...
    def prefer_panels(
        self, kind: str, panels: Sequence[Panel], scores: Sequence[float], source: str | None = None
    ) -> int: ...
    def class_order(
        self,
        kind: str,
        items: Sequence[T],
        value: Callable[[T], float],
        content: Callable[[T], Any],
        *,
        census_key: str | None = None,
        scale: float | None = None,
        quantum_kind: Literal["join_ll", "join_ll_wide", "join_proxy"] = "join_ll",
        link: Callable[[T], float | None] | None = None,
        panel: Callable[[T], Sequence[Path]] | None = None,
    ) -> Any: ...
    def class_winner(
        self,
        kind: str,
        items: Sequence[T],
        value: Callable[[T], float],
        content: Callable[[T], Any],
        *,
        census_key: str | None = None,
        scale: float | None = None,
        quantum_kind: Literal["join_ll", "join_ll_wide", "join_proxy"] = "join_ll",
        link: Callable[[T], float | None] | None = None,
        panel: Callable[[T], Sequence[Path]] | None = None,
    ) -> T | None: ...
    def panel_link(self, panel: Sequence[Path]) -> float | None: ...
    def minimum_switch_count(self, panel: Sequence[Path] | None = None) -> int: ...
    def rows(self, paths: Sequence[Path]) -> np.ndarray: ...


def seed_source_key(source: str | None) -> str | None:
    """Return the enclosing seed-refit bucket key when ``source`` belongs to a seed refit, else None."""
    if source is None or _SEED_SOURCE_RE.search(source) is None:
        return None
    return source.split("/p")[0].split("/pure")[0].split("/death")[0]


def choose_tie_order(
    kind: str,
    items: Sequence[T],
    value: Callable[[T], float],
    content: Callable[[T], Any],
    *,
    scale: float,
    tie_settings: TieSettings,
    tie_counter: Any = None,
    lock: Any = None,
    label: str | None = None,
    key: str | None = None,
    quantum_kind: Literal["join_ll", "join_ll_wide", "join_proxy"] = "join_ll",
    link: Callable[[T], float | None] | None = None,
    has_linkage: bool = False,
    panel: Callable[[T], Sequence[Path]] | None = None,
    choose_panel: Callable[..., int] | None = None,
    on_symmetric: Callable[[list[Any]], None] | None = None,
) -> tuple[list[T], Any]:
    """Order ``items`` by descending tie classes of ``value``, breaking ties by linkage, panel prior, then content."""
    ordered_items = list(items)
    values = [float(value(item)) for item in ordered_items]
    policy = search_tie_policy(kind, quantum_kind, tie_settings)
    quantum = policy.quantum(scale)
    motion = ties.motion(quantum_kind, scale)
    contents = [content(item) for item in ordered_items]
    result = ties.tie_classes(values, quantum, content=contents, descending=True, reverse=tie_settings.reverse)
    guard = nullcontext() if lock is None else lock
    with guard:
        ties.add_decision(tie_counter, kind, result, values, quantum, motion, descending=True)
        if key is not None and label is not None and ties.census_enabled(sink=tie_settings.census):
            ties.census(kind, f"{label}/{key}", [-v for v in values], sink=tie_settings.census)
    links = [link(item) for item in ordered_items] if (link is not None and has_linkage and result.tied_winner) else None
    symmetric = (
        tie_rules.symmetric_members(result, links, contents=contents, reverse=tie_settings.reverse)
        if result.tied_winner
        else []
    )
    if result.tied_winner:
        distinct_symmetric = bool(symmetric) and (
            panel is None or len({tie_rules.panel_key(panel(ordered_items[i])) for i in symmetric}) > 1
        )
        if tie_counter is not None or (distinct_symmetric and panel is None and on_symmetric is not None):
            with guard:
                if tie_counter is not None:
                    tie_counter.note(kind + ".symmetric", inside_tie=distinct_symmetric)
                if distinct_symmetric and panel is None and on_symmetric is not None:
                    on_symmetric(sorted(contents[m] for m in symmetric))
    order = tie_rules.linkage_order(result, links, contents, reverse=tie_settings.reverse)
    if symmetric and panel is not None and choose_panel is not None:
        chosen = symmetric[
            choose_panel(
                kind, [panel(ordered_items[i]) for i in symmetric], [values[i] for i in symmetric], key
            )
        ]
        order = [chosen] + [i for i in order if i != chosen]
    return [ordered_items[i] for i in order], result


__all__ = [
    "DEFAULT_TIE_SETTINGS",
    "T",
    "U",
    "choose_tie_order",
    "search_tie_policy",
    "seed_source_key",
    "SearchState",
]
