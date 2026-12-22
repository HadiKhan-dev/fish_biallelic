"""The join's founder-count step: the pipeline's count rule with the novelty condition.

The join objective is :mod:`.objective`'s (per sample, the maximum over sequences of unordered
panel-path pairs of binned emissions minus the edge's switch penalty per homologue that changes path). Same-count moves
are judged by it alone. A count move compares a larger panel X+ (K paths) with X- = X+ minus one path
f (a death of f or a birth of f) and keeps X+ iff the code test of
:func:`assembly.count_rule.criterion.decide` (C_K: the batch span's founder path code over its prepared
rows, the set and K-prior terms; t_K: the start-prior ratio) passes on

* the total per-sample gain d_s = V_s(X+) - V_s(X-), and
* its sequence part q_s = V_s(X+) - V_s(X+^sigma): X+^sigma replaces every cell (block, row) of
  f that no path of X- uses by a nearest covered row at that block. A failing total evaluates
  only the conventional incumbent. A passing total tests all equally nearest choices if they fit,
  or a bounded subset including the incumbent and marks count_unverified on overflow.

Every distance of this step (nearest rows) is measured on the blocks' pre-fill inference calls,
the calls the join's likelihood reads (:mod:`assembly.count_rule.geometry`).

Before the test, the count rule's founder gate (:mod:`assembly.count_rule.founder_gate`): X+ may be kept or added
only if the gate admits its focal path (the death tested, the birth added) against the panel's other paths over the
batch's span, given the decision's kind and its path-code threshold C_K (JoinFounderGate maps the paths to the
prepared rows they copy). A larger panel the gate does not admit is withheld; the gate is asked only when the test
would keep X+.

A path whose every cell another path uses (a pure mosaic, e.g. any recombinant of panel paths) has
q = 0: it is never added and always deleted. Switch savings never justify a path; a near-identical
row's q comes only from its few differing sites, and its code C_K must be paid by them;
q_s <= d_s for every sample (X+^sigma contains X-).

Count moves are single deaths of panel paths and single births of pool paths. A merge or rehoming
move would introduce a recombinant of the larger panel, so it is not a count move: linkage
changes are same-count moves (judged by the likelihood) and a path left without private cells is
then deleted here.

Order at a panel certified for same-count moves: (1) a path without private cells is deleted
(largest V(P minus f) first); (2) otherwise the best-F death candidate (largest V(P minus f)) is
decided; (3) otherwise the birth with the largest total gain among the pool births the rule
accepts is added. "Largest" is decided by tie classes of the join log likelihood
(ties.quantum("join_ll", |V(P)|)): within a class the path's content decides. Births are excluded by per-sample
upper bounds (two-region bounds of
:mod:`.certify`; u_s >= d_s >= q_s) through the necessary conditions of the code test,
and scored exactly best-first until the bound excludes every remaining birth. Work per step:
O(D k |pool|) bounds plus exact scores restricted to the samples a bound cannot rule out.

Owns: count candidates, shadow decisions and search-side count drivers.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj21.
Invariant: Death precedes birth; diagnostic keys are shared, revisits freeze births, and born tags follow changed paths.
"""

from __future__ import annotations

import copy
import math
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.kernels import bounded_team

from .. import orders as tie_rules
from ..count_rule import criterion as count_criterion
from ..count_rule import founder_gate as count_founder_gate
from ..count_rule import geometry as count_geometry
from ..count_rule.criterion import _test as margin_test
from ..count_rule.geometry import shadow_choices
from ..count_rule.parameters import BIRTH_SETS
from ..count_rule.shadow_family import SHADOW_PRIOR, shadow_family_decision
from ..parameters import SPARSE_RELATIVE
from .certify import (
    _BIRTH_CACHE_BYTES,
    _BIRTH_CHUNK,
    PanelForwards,
    forwards_budget_bytes,
    screen_births_gains,
    trim_forwards_cache,
)
from .diagnostics import ordered_refit_events, record_family
from .emissions import as_penalties
from .moves import improves as _improves
from .objective import column_sums, panel_scores, score_removals, score_samples, scores_and_uses, scores_and_uses_samples
from .splice import splice_totals
from .state import DEFAULT_TIE_SETTINGS, Panel, PanelKey, Path, SearchState, choose_tie_order, search_tie_policy

if TYPE_CHECKING:
    from ..count_rule.geometry import RowGeometry
    from ..count_rule.parameters import CountRuleParameters
    from .emissions import EmissionLayout

# Bytes of persistent storage the birth memo of one panel may hold, as charged (context, scored births and
# novelty flags; beyond it: recompute). Transient work (quadrature while a decision resolves, copies returned
# to the caller) and the search's own arrays are outside it.
BIRTH_MEMO_BYTES = 256 << 20
# Entry and byte caps on the shared refit_scores pure cache during duplicate-seed refits (beyond cap: recompute).
_REFIT_SCORES_MAX = 4096
_REFIT_SCORES_BYTES = 1 << 26
# O(log K) per-call refit_seeds pass cap (never expected to bind on normal batches).
_REFIT_SWEEP_BASE = 12
_REFIT_SWEEP_PER_LOG = 4
# Floor and log-slope of the O(log K) cap on distinct settled seed endpoints routed to settle():
# cap(K) = max(_SETTLE_ENDPOINT_CAP, 4 * ceil(log2(max(2, K)))) (20 at K = 30), plus full cut
# tie class up to 2 * cap(K) so worst-case settle work stays <= O(N * T * K^3 * log K) (F1 / D06-18).
_SETTLE_ENDPOINT_CAP = 6
_SETTLE_ENDPOINT_CAP_PER_LOG = 4


def _settle_endpoint_cap(panel_size: int) -> int:
    """O(log K) cap on distinct settled seed endpoints (6 floor, 4 * ceil(log2(K)) -> 20 at K = 30)."""
    return max(_SETTLE_ENDPOINT_CAP, _SETTLE_ENDPOINT_CAP_PER_LOG * math.ceil(math.log2(max(2, int(panel_size)))))
# O(log K) cap on exact-scored novel birth survivors per birth() call (when none trigger early termination).
_BIRTH_EXACT_CAP_BASE = 64
_BIRTH_EXACT_CAP_PER_LOG = 16
# Pure-mosaic births screened together (_trap_confirmed); fixed, so the work counted does not depend on the threads.
_TRAP_CHUNK = 64
# Smooth trap-activation band lower edge as a fraction of the total-test limit (D06-15).
_TRAP_SOFT_FRACTION = 0.75
# Tightened sample-skipping tolerance (D06-45) minimising the clipping seam against full scoring.
_SPARSE_SCORE_RELATIVE = min(SPARSE_RELATIVE, 1e-12)
# Upper charges (bytes) of the memo's Python objects (CPython 3.14 sizes with margin; the memory probe checks
# them against deep sizes): an object header (array, bytes, tuple, small record), one dict slot (key and value
# references, index and growth slack), one sequence item, a float, a count-rule margin test (measured 1.5-1.6 KB),
# a recorded count decision (measured 3.5 KB).
_OBJECT_BYTES = 128
_SLOT_BYTES = 128
_ITEM_BYTES = 16
_FLOAT_BYTES = 32
_MARGIN_TEST_BYTES = 2048
_DECISION_BYTES = 5120


def _test_record(test) -> dict:
    """A count_criterion.MarginTest as a plain JSON record (lists, Python numbers)."""
    record = asdict(test)
    for name in ("top_samples", "top_differences", "top_shares"):
        record[name] = list(record[name])
    return record


def _single_total(k: int, founder: int, scores: np.ndarray) -> np.ndarray:
    """Length-k totals array with only ``founder`` populated by its sample-order sum (NaN elsewhere)."""
    totals = np.full(k, np.nan, dtype=np.float64)
    totals[founder] = float(column_sums(np.ascontiguousarray(scores, dtype=np.float64)[:, None])[0])
    return totals


def _unconditionally_pure(panel, novel: np.ndarray, pure: np.ndarray) -> list[int]:
    """Indices in ``pure`` whose every cell is covered by novel (core) rows of ``panel``."""
    core = np.flatnonzero(novel)
    if not len(core):
        return []
    core_cover = count_geometry.covered_rows(np.asarray([panel[int(i)] for i in core], dtype=np.int64))
    return [int(f) for f in pure if not count_geometry.has_novelty(panel[int(f)], core_cover)]


def _safe_pure_drop_plan(
    panel, ordered: list[int], step: int, class_of: Mapping[int, int] | None = None
) -> tuple[list[int], list[int]]:
    """Select up to ``step`` rows from ``ordered`` preserving every covered cell; when ``class_of``
    is provided, stop before any still-pure multi-member tie class past ``ordered[0]`` so the next
    round's ``_order_deaths`` resolves it with ``linkage`` and ``choose_panel``. Also return valid
    prefix lengths."""
    max_drop = min(int(step), len(panel) - 1)
    if max_drop <= 0 or not ordered:
        return [], []
    blocks = len(panel[0])
    counts = [Counter(int(path[b]) for path in panel) for b in range(blocks)]
    drop: list[int] = []
    boundaries: list[int] = []
    n = len(ordered)

    def _can_drop_group(group: list[int]) -> bool:
        if len(drop) + len(group) > max_drop:
            return False
        need: list[dict[int, int]] = [{} for _ in range(blocks)]
        for f in group:
            path = panel[f]
            for b in range(blocks):
                row = int(path[b])
                nxt = need[b].get(row, 0) + 1
                if counts[b][row] - nxt < 1:
                    return False
                need[b][row] = nxt
        return True

    def _commit(group: list[int]) -> None:
        for f in group:
            fi = int(f)
            drop.append(fi)
            path = panel[fi]
            for b in range(blocks):
                counts[b][int(path[b])] -= 1
        boundaries.append(len(drop))

    i = 0
    while i < n and len(drop) < max_drop:
        if class_of is None:
            grp = [int(ordered[i])]
            i += 1
        else:
            cid = class_of[int(ordered[i])]
            j = i + 1
            while j < n and class_of[int(ordered[j])] == cid:
                j += 1
            grp = [int(x) for x in ordered[i:j]]
            i = j
        if not drop:
            # ordered[0] was already selected by choose_tie_order (including choose_panel on class 0).
            first = grp[0]
            if not _can_drop_group([first]):
                continue
            _commit([first])
            rest = grp[1:]
            if rest and len(drop) < max_drop:
                still = [f for f in rest if all(counts[b][int(panel[f][b])] >= 2 for b in range(blocks))]
                if still:
                    if (class_of is not None and len(still) >= 2) or not _can_drop_group(still):
                        break
                    _commit(still)
        else:
            still = [f for f in grp if all(counts[b][int(panel[f][b])] >= 2 for b in range(blocks))]
            if not still:
                continue
            if (class_of is not None and len(still) >= 2) or not _can_drop_group(still):
                break
            _commit(still)
    return drop, boundaries


def _safe_pure_drop_batch(
    panel, ordered: list[int], step: int, class_of: Mapping[int, int] | None = None
) -> list[int]:
    """Select up to ``step`` rows from ``ordered`` whose joint removal preserves every covered cell
    and does not split a still-pure multi-member tie class past ``ordered[0]``."""
    return _safe_pure_drop_plan(panel, ordered, step, class_of)[0]


class _PureRemovalView:
    """Lightweight exact removal-score view for pure-mosaic cleanup (D06-32).

    Provides ``scores``, ``uses``, ``removal_scores(founders)``, and ``_removal_columns(ask)`` via
    :func:`scores_and_uses` and sparse :func:`score_removals`, skipping :class:`PanelForwards`'s
    exclusion forwards and ``(S, K, K)`` pair-cover tensors. Reuses ``(scores, uses)`` with zero
    Viterbi work whenever a drop removes only paths unused by every sample's optimal Viterbi path.
    """

    __slots__ = (
        "layout",
        "rows",
        "penalty",
        "scores",
        "uses",
        "wanted",
        "_paths",
        "_path_index",
        "_all_distinct",
        "_removal",
        "_removal_known",
    )

    def __init__(
        self,
        layout: EmissionLayout,
        rows: np.ndarray,
        penalty: np.ndarray,
        scores: np.ndarray,
        uses: np.ndarray,
        paths: tuple[Path, ...],
        all_distinct: bool,
    ) -> None:
        self.layout = layout
        self.rows = rows
        self.penalty = penalty
        self.scores = scores
        self.uses = uses
        self.wanted = np.ones(rows.shape[0], dtype=np.bool_)
        self._paths = paths
        self._path_index = {p: i for i, p in enumerate(paths)} if all_distinct else {}
        self._all_distinct = all_distinct
        self._removal: np.ndarray | None = None
        self._removal_known = np.zeros(rows.shape[0], dtype=np.bool_)

    @classmethod
    def build(
        cls,
        layout: EmissionLayout,
        panel,
        rows: np.ndarray,
        penalty: np.ndarray,
        prev_view: _PureRemovalView | None = None,
    ) -> _PureRemovalView:
        rows_c = np.ascontiguousarray(rows, dtype=np.int64)
        cur_paths = tuple(map(tuple, panel))
        counts = Counter(cur_paths)
        all_distinct = len(counts) == len(cur_paths)
        if prev_view is not None and prev_view._all_distinct and all_distinct:
            cur_set = set(cur_paths)
            if cur_set.issubset(prev_view._path_index):
                dropped_idx = [i for i, p in enumerate(prev_view._paths) if p not in cur_set]
                perm = np.asarray([prev_view._path_index[p] for p in cur_paths], dtype=np.int64)
                if not dropped_idx:
                    return cls(
                        layout,
                        rows_c,
                        penalty,
                        prev_view.scores,
                        prev_view.uses[:, perm].copy(),
                        cur_paths,
                        True,
                    )
                dirty = np.flatnonzero(np.any(prev_view.uses[:, dropped_idx], axis=1)).astype(np.int64)
                if not len(dirty):
                    return cls(
                        layout,
                        rows_c,
                        penalty,
                        prev_view.scores,
                        prev_view.uses[:, perm].copy(),
                        cur_paths,
                        True,
                    )
                if len(dirty) < layout.samples:
                    new_scores = prev_view.scores.copy()
                    new_uses = prev_view.uses[:, perm].copy()
                    with bounded_team(len(dirty)):
                        d_scores, d_uses = scores_and_uses_samples(*layout.arrays(), rows_c, penalty, dirty)
                    new_scores[dirty] = d_scores
                    new_uses[dirty] = d_uses
                    return cls(layout, rows_c, penalty, new_scores, new_uses, cur_paths, True)
        scores, raw_uses = scores_and_uses(*layout.arrays(), rows_c, penalty, layout.samples)
        if all_distinct:
            uses = raw_uses
        else:
            uses = raw_uses.copy()
            for idx, path in enumerate(cur_paths):
                if counts[path] >= 2:
                    uses[:, idx] = False
        return cls(layout, rows_c, penalty, scores, uses, cur_paths, all_distinct)

    def _removal_columns(self, ask: np.ndarray) -> np.ndarray:
        samples, k = self.uses.shape
        if self._removal is None:
            self._removal = np.full((samples, k), np.nan, dtype=np.float64)
            self._removal_known = np.zeros(k, dtype=np.bool_)
        at = np.flatnonzero(ask & ~self._removal_known)
        if len(at):
            values = np.repeat(self.scores[:, None], len(at), axis=1)
            sample, column = np.nonzero(self.uses[:, at])
            if len(sample):
                with bounded_team(len(sample)):
                    values[sample, column] = score_removals(
                        *self.layout.arrays(),
                        self.rows,
                        self.penalty,
                        sample.astype(np.int64),
                        at[column].astype(np.int64),
                    )
            self._removal[:, at] = values
            self._removal_known[at] = True
        return self._removal

    def removal_scores(self, founders=None) -> np.ndarray:
        ask = np.zeros(self.uses.shape[1], dtype=np.bool_)
        ask[slice(None) if founders is None else np.asarray(founders, dtype=np.int64)] = True
        return self._removal_columns(ask)


class PendingDecision:
    """A count decision whose joint interval is evaluated only when recorded.

    Search compares the point verdict, margins and gains. Resolution uses the
    same score differences as count_criterion.decide with the shared Dirichlet
    weights and carrier-omission guard. A shadow family with opposed verdicts
    withholds the larger panel. The seed identifies the decision for reporting.
    """

    __slots__ = (
        "kind",
        "accept_larger",
        "margin",
        "total",
        "sequence",
        "cost",
        "_inputs",
        "_resolved",
        "_clear_ambiguous",
        "_force_ambiguous",
        "_gate_check",
    )

    def __init__(self, kind, accept_larger, margin, total, sequence, cost, inputs):
        self.kind = kind
        self.cost = cost
        self.accept_larger = accept_larger
        self.margin = margin
        self.total = total
        self.sequence = sequence
        self._inputs = inputs
        self._resolved = None
        self._clear_ambiguous = False
        self._force_ambiguous = False
        self._gate_check = None

    def withheld(self, *, clear_ambiguous: bool = False, force_ambiguous: bool = False) -> PendingDecision:
        """The same decision with the larger panel withheld (opposed shadow verdicts, or the founder gate)."""
        withheld = PendingDecision(self.kind, False, self.margin, self.total, self.sequence, self.cost, self._inputs)
        withheld._clear_ambiguous = bool(clear_ambiguous or self._clear_ambiguous)
        withheld._force_ambiguous = bool(force_ambiguous or self._force_ambiguous) and not withheld._clear_ambiguous
        withheld._gate_check = None if (withheld._clear_ambiguous or withheld._force_ambiguous) else self._gate_check
        if self._resolved is not None:
            if withheld._clear_ambiguous:
                withheld._resolved = replace(self._resolved, accept_larger=False, ambiguous=False)
            elif withheld._force_ambiguous:
                withheld._resolved = replace(self._resolved, accept_larger=False, ambiguous=True)
            elif self._resolved.accept_larger:
                withheld._resolved = replace(self._resolved, accept_larger=False)
            else:
                withheld._resolved = self._resolved
        return withheld

    def mark_ambiguous(self) -> PendingDecision:
        """Return a copy carrying a borderline near-threshold founder-gate ambiguity flag (D06-01)."""
        marked = PendingDecision(
            self.kind, self.accept_larger, self.margin, self.total, self.sequence, self.cost, self._inputs
        )
        marked._clear_ambiguous = False
        marked._force_ambiguous = True
        marked._gate_check = None
        if self._resolved is not None:
            marked._resolved = replace(self._resolved, ambiguous=True)
        return marked

    def with_gate_check(self, gate_check: Callable[[], tuple[bool, bool, bool]]) -> PendingDecision:
        """Attach a lazy founder-gate check invoked only if resolve() would report ambiguous=True (D06-30)."""
        checked = PendingDecision(
            self.kind, self.accept_larger, self.margin, self.total, self.sequence, self.cost, self._inputs
        )
        checked._clear_ambiguous = self._clear_ambiguous
        checked._force_ambiguous = self._force_ambiguous
        checked._gate_check = gate_check
        checked._resolved = self._resolved
        return checked

    def retained_bytes(self) -> int:
        """Upper charge of what this decision keeps: its point tests, and either its recorded decision or the
        inputs it needs to compute one (scores, shadow, stream key and shadow family; the smaller panel's scores
        are the memo context's)."""
        charge = _OBJECT_BYTES + 2 * _MARGIN_TEST_BYTES
        if self._resolved is not None:
            return charge + _DECISION_BYTES
        larger, smaller, shadow, stream, family = self._inputs
        charge += _OBJECT_BYTES + _array_bytes(shadow)
        charge += 2 * (_OBJECT_BYTES + _ITEM_BYTES * len(stream))  # the decision's and the family's stream keys
        if family is not None:
            charge += 2 * _OBJECT_BYTES + _MARGIN_TEST_BYTES
        return charge + _DECISION_BYTES  # room for the decision a later resolve records

    def resolve(self, config) -> count_criterion.CountDecision:
        if self._resolved is not None:
            return self._resolved
        larger, smaller, shadow, stream, family = self._inputs
        if family is None:
            decision = count_criterion.decide(
                larger,
                smaller,
                shadow,
                self.cost,
                kind=self.kind,
                config=config,
                seed_key=("join_count", self.kind, *stream),
            )
        else:
            decision = family.family().decide(shadow)
        if self._clear_ambiguous:
            decision = replace(decision, accept_larger=False, ambiguous=False)
        elif self._force_ambiguous:
            decision = replace(decision, accept_larger=bool(self.accept_larger and decision.accept_larger), ambiguous=True)
        else:
            if decision.accept_larger and not self.accept_larger:
                decision = replace(decision, accept_larger=False)
            if decision.ambiguous and not self.accept_larger and self._gate_check is not None:
                # Symmetrically clear ambiguity on margin <= 0 when the founder gate clearly rejects (D06-30),
                # while keeping ambiguity when the gate outcome sits inside its borderline uncertainty band (D06-01).
                admitted, clear_amb, force_amb = self._gate_check()
                if not admitted and clear_amb:
                    decision = replace(decision, accept_larger=False, ambiguous=False)
                elif force_amb:
                    decision = replace(decision, ambiguous=True)
        self._resolved = decision
        # Release the scores and shadow family once the decision is available.
        self._inputs = None
        self._gate_check = None
        return decision


class _ShadowFamily:
    """Share the total test and build the interval cache at the first resolved shadow."""

    __slots__ = ("total", "_arguments", "_family")

    def __init__(self, larger, smaller, cost, kind, config, stream):
        self.total = margin_test(larger - smaller, cost, True)
        self._arguments = (larger, smaller, cost, kind, config, stream)
        self._family = None

    def family(self) -> count_criterion.ShadowDecisionFamily:
        if self._family is None:
            larger, smaller, cost, kind, config, stream = self._arguments
            self._family = count_criterion.ShadowDecisionFamily(
                larger, smaller, cost, kind=kind, config=config, seed_key=("join_count", kind, *stream)
            )
        return self._family


def _array_bytes(array) -> int:
    """Upper charge of an array: the bytes of the buffer that owns its data (a view keeps its whole owner alive)
    and a header."""
    owner = array
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    return _OBJECT_BYTES + max(int(owner.nbytes), int(array.nbytes))


def _panel_bytes(paths) -> int:
    """Upper charge of a list or tuple of path tuples (small int entries are shared objects)."""
    return _OBJECT_BYTES + sum(_OBJECT_BYTES + _ITEM_BYTES * len(path) for path in paths)


def _details_bytes(details) -> int:
    """Upper charge of a shadow-decision details record: its dict, the nearest-row choices, the incumbent shadow
    and the per-shadow verdict and margin lists."""
    charge = _OBJECT_BYTES + _SLOT_BYTES * len(details)
    charge += _panel_bytes(details["nearest_choices"]) + _panel_bytes([details["incumbent_shadow"]])
    for name in ("verdicts", "sequence_margins", "sequence_loso_margins"):
        charge += _OBJECT_BYTES + (_ITEM_BYTES + _FLOAT_BYTES) * len(details[name])
    return charge


class JoinFounderGate:
    """The count rule's founder gate (count_rule.founder_gate) on join panels.

    A join panel is a list of paths of local rows, one per input component; ``blocks`` are the batch's materialised
    input components, whose ``rows`` (K_c x B_c prepared rows) map a path to the prepared rows it copies over the
    batch's span. ``gate(panel, founder, kind, threshold)`` asks FounderGate.admits of those rows (``founder``: the
    decided path's index in the panel; ``kind``: "addition" (a join birth) or "deletion" (a join death);
    ``threshold``: the decision's path-code threshold C_K); the alternative is the panel's other paths, the
    decision's smaller panel."""

    def __init__(self, gate, blocks, *, claim: Callable[[], int] | None = None):
        self.gate = gate
        self.sources = [np.asarray(block.rows, dtype=np.int64) for block in blocks]
        self.claim = claim

    def __call__(self, panel, founder, kind, threshold) -> bool:
        rows = np.concatenate(
            [source[[int(path[c]) for path in panel]] for c, source in enumerate(self.sources)], axis=1
        )
        decision = "join_birth" if kind == "addition" else "join_death"
        with getattr(self.gate, "_lock", nullcontext()):
            if self.claim is not None:
                self.claim()
            return self.gate.admits(rows, founder, decision, threshold)

    def gate_outcome(self, panel, founder, kind, threshold) -> tuple[bool, float, float]:
        """Return ``(admitted, margin, band)`` for smooth near-threshold gate propagation (D06-01, D06-30)."""
        rows = np.concatenate(
            [source[[int(path[c]) for path in panel]] for c, source in enumerate(self.sources)], axis=1
        )
        decision = "join_birth" if kind == "addition" else "join_death"
        with getattr(self.gate, "_lock", nullcontext()):
            if self.claim is not None:
                self.claim()
            outcome_fn = getattr(self.gate, "gate_outcome", None)
            admits_fn = getattr(self.gate, "admits", None)
            default_admits = count_founder_gate._DEFAULT_FOUNDER_GATE_ADMITS
            admits_overridden = admits_fn is not None and getattr(admits_fn, "__func__", admits_fn) is not default_admits
            if outcome_fn is not None and not admits_overridden:
                return outcome_fn(rows, founder, decision, threshold)
            admitted = bool(self.gate.admits(rows, founder, decision, threshold))
            return admitted, (math.inf if admitted else -math.inf), 0.0


def _evaluate_gate(admits_fn, panel, focal, kind, threshold) -> tuple[bool, bool, bool]:
    """Evaluate ``admits_fn`` and return ``(admitted, clear_ambiguous, force_ambiguous)``.

    Clear rejections (``margin < -band`` or plain-bool ``False``) clear ambiguity; borderline outcomes
    within ``|margin| <= band`` preserve/flag ambiguity symmetrically on both sides of the threshold
    (D06-01, D06-30).
    """
    outcome_fn = getattr(admits_fn, "gate_outcome", None)
    if outcome_fn is not None:
        admitted, g_margin, g_band = outcome_fn(panel, focal, kind, threshold)
        if not admitted:
            if g_band > 0.0 and g_margin >= -g_band:
                return False, False, True
            return False, True, False
        if g_band > 0.0 and g_margin <= g_band:
            return True, False, True
        return True, False, False
    admitted = bool(admits_fn(panel, focal, kind, threshold))
    return (True, False, False) if admitted else (False, True, False)


class CountStep:
    """One count decision at a panel certified for same-count moves (deaths first, then births).

    layout: the join's EmissionLayout; penalty: the join's switch penalty; code: the batch span's
    founder path code (count_criterion.founder_code over its prepared rows; a decision between K and K - 1
    paths reads code.at(K)); samples: S; geometry: count_geometry.RowGeometry of the batch's
    blocks; config: CountRuleParameters; score(panel) -> exact per-sample scores of a panel (the
    search's full scorer, which counts its evaluations). Panels are lists of path tuples (local
    rows per block). exact_scores / exact_sample_scores count the exact scores this step made.
    admits(panel, focal, kind, threshold): the count rule's founder gate (JoinFounderGate; None: the path-code
    test alone): a larger panel it does not admit is never kept or added, whatever its test.
    """

    def __init__(
        self,
        *,
        layout: EmissionLayout,
        penalty: np.ndarray | float,
        code: count_criterion.FounderCode,
        samples: int,
        geometry: RowGeometry,
        config: CountRuleParameters,
        score: Callable[[Panel], np.ndarray],
        tie_counter: ties.TieCounter | None = None,
        label: str | None = None,
        linkage: Callable[[Path], float] | None = None,
        choose_panel=None,
        record_count_family=None,
        tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS,
        admits: Callable[..., bool] | None = None,
    ) -> None:
        self.tie_settings = tie_settings
        self.admits = admits
        self.layout = layout
        # The batch linker's path score : the data criterion inside tie classes (None: content).
        self.linkage = linkage
        self.choose_panel = choose_panel
        self.record_count_family = record_count_family
        self.total_bins = layout.total_bins
        self.offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
        self.penalty = as_penalties(penalty, self.total_bins)
        self.code = code
        self.samples = int(samples)
        self.geometry = geometry
        self.config = config
        self.score = score
        self.exact_scores = 0
        self.exact_sample_scores = 0
        self._counts = threading.Lock()  # concurrent seed refits settle on one CountStep
        self.tie_counter = tie_counter
        self.label = label
        # Birth memo: the pure numerics of the births at one panel (its novelty tests, sparse
        # exact scores and point decisions per pool path), reused when the search decides births again at the
        # same panel with the same scores and forwards (after a pool extension and again after tier 2).
        self._memo_context = None
        # 'novelty' -> {path: novelty flag}; ('birth', path, bound bytes) -> one birth's kept entry.
        self._memo: dict[str | tuple[str, Path, bytes], Any] = {}
        self._memo_bytes = 0
        self._last_trap_seeds: list[int] | None = None

    def _choose(self, kind, items, value, content, scale, key=None, quantum_kind="join_ll", link=None, panel=None):
        """The tie-class winner of ``items`` by value(item) (descending; nats of the join log
        likelihood, quantum_kind's quantum at |scale|); inside a class link(item) (the batch linker's
        score, descending), then content(item)."""
        ordered, _ = choose_tie_order(
            kind,
            items,
            value,
            content,
            scale=scale,
            tie_settings=self.tie_settings,
            tie_counter=self.tie_counter,
            lock=self._counts,
            label=self.label,
            key=key,
            quantum_kind=quantum_kind,
            link=link,
            has_linkage=self.linkage is not None,
            panel=panel,
            choose_panel=self.choose_panel,
        )
        return ordered[0]

    def _order_deaths(self, panel, pool, totals, scale, key=None) -> tuple[list[int], ties.TieClasses]:
        """Order candidate founder indices in ``pool`` using join_ll_wide tie classes."""
        ordered, result = choose_tie_order(
            "assembly.join_death",
            pool.tolist(),
            lambda f: totals[f],
            lambda f: tie_rules.path_key(panel[f]),
            scale=scale,
            tie_settings=self.tie_settings,
            tie_counter=self.tie_counter,
            lock=self._counts,
            label=self.label,
            key=key,
            quantum_kind="join_ll_wide",
            link=lambda f: -self.linkage(panel[f]),
            has_linkage=self.linkage is not None,
            panel=lambda f: [path for i, path in enumerate(panel) if i != f],
            choose_panel=self.choose_panel,
        )
        return [int(f) for f in ordered], result

    def _choose_death(self, panel, pool, totals, scale, key=None) -> int:
        """Select the founder index to delete from ``pool`` using join_ll_wide tie classes."""
        return self._order_deaths(panel, pool, totals, scale, key)[0][0]

    def _pure_removal_totals(
        self,
        fw,
        panel,
        pure: np.ndarray,
        scores,
        prev_rem: dict[Path, np.ndarray] | None,
        *,
        need_all: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact pure-mosaic removal scores and totals, using monotonic upper-bound pruning on single-drop steps.

        On ``step >= 2`` galloping rounds (``need_all=True``) or the initial round, computes all ``pure`` columns.
        On ``step == 1`` rounds (``need_all=False``) when prior superset removal vectors ``prev_rem`` exist for
        every pure path, monotonicity ``V_s(P \\ {f}) <= min(V_s(P), V_s(P_prev \\ {f}))`` provides exact sample-order
        upper bounds: we score candidates best-upper-bound-first and stop once the top tie class and exact runner-up
        are mathematically sealed (D06-32), preserving exact 1-by-1 deletion outcomes without an approximate switch.
        """
        k = len(panel)
        pure_list = [int(f) for f in pure.tolist()]
        if (
            need_all
            or prev_rem is None
            or len(pure_list) <= 2
            or not all(tuple(panel[f]) in prev_rem for f in pure_list)
        ):
            if hasattr(fw, "_removal_columns"):
                pure_mask = np.zeros(k, dtype=np.bool_)
                pure_mask[pure] = True
                removal = fw._removal_columns(pure_mask)
            else:
                removal = fw.removal_scores(pure)
            totals = column_sums(np.ascontiguousarray(removal))
            if prev_rem is not None:
                for f in pure_list:
                    prev_rem[tuple(panel[f])] = removal[:, f].copy()
            return removal, totals

        base_arr = np.asarray(scores, dtype=np.float64)
        n_pure = len(pure_list)
        ub_mat = np.empty((len(base_arr), n_pure), dtype=np.float64)
        for j, f in enumerate(pure_list):
            prev_vec = prev_rem[tuple(panel[f])]
            ub_mat[:, j] = np.where(fw.uses[:, f], np.minimum(base_arr, prev_vec), base_arr)
        u_vals = column_sums(np.ascontiguousarray(ub_mat))
        scale = float(np.sum(base_arr))
        q_wide = float(search_tie_policy("assembly.join_death", "join_ll_wide", self.tie_settings).quantum(scale))
        q_guard = q_wide + 1e-9 * max(1.0, abs(scale))
        cand_order = sorted(
            range(n_pure),
            key=lambda j: (-float(u_vals[j]), tie_rules.path_key(panel[pure_list[j]])),
        )
        totals = np.full(k, np.nan, dtype=np.float64)
        exact_vals: list[float] = []
        scored_j: set[int] = set()
        removal = None
        for j in cand_order:
            uj = float(u_vals[j])
            if exact_vals and math.isfinite(uj):
                sv = sorted(exact_vals, reverse=True)
                c0_end = 0
                while c0_end + 1 < len(sv) and sv[c0_end] - sv[c0_end + 1] <= q_guard:
                    c0_end += 1
                c0_floor = sv[c0_end]
                best_below = sv[c0_end + 1] if c0_end + 1 < len(sv) else None
                if uj < c0_floor - q_guard and best_below is not None and uj <= best_below:
                    break
            f = pure_list[j]
            if hasattr(fw, "_removal_columns"):
                ask = np.zeros(k, dtype=np.bool_)
                ask[f] = True
                removal = fw._removal_columns(ask)
            else:
                removal = fw.removal_scores([f])
            val_f = float(column_sums(np.ascontiguousarray(removal[:, f : f + 1]))[0])
            totals[f] = val_f
            exact_vals.append(val_f)
            scored_j.add(j)
            prev_rem[tuple(panel[f])] = removal[:, f].copy()
        for j in range(n_pure):
            if j not in scored_j:
                f = pure_list[j]
                totals[f] = float(u_vals[j])
                prev_rem[tuple(panel[f])] = ub_mat[:, j].copy()
        assert removal is not None
        return removal, totals

    def _verified_pure_drop(
        self, panel, pure, ordered, tc, forwards, base, removal, totals, step: int, *, allow_approx: bool = False
    ) -> tuple[list[int], np.ndarray | None, bool]:
        """Select a pure-mosaic batch proven identical in outcome to sequential 1-by-1 deletion (D06-32).

        Verifies disjoint single-cover ownership, exact joint additivity (and no subset cover on
        uniquely owned samples), and that no remaining pure row can leapfrog a dropped row while still
        pure, binary-halving along whole tie-class boundaries on any interaction. Always verifies exact
        1-by-1 equivalence (never switches to unverified approximate batch deletion; ``allow_approx`` is
        retained only for call-signature compatibility).
        """
        _ = allow_approx
        pure_list = [int(f) for f in pure.tolist()]
        class_of = {f: int(tc.classes[i]) for i, f in enumerate(pure_list)}
        drop, boundaries = _safe_pure_drop_plan(panel, ordered, step, class_of)
        if len(drop) <= 1:
            return (drop or [ordered[0]]), None, False
        base_arr = np.asarray(base, dtype=np.float64)
        base_ll = float(np.sum(base_arr))
        tol = SPARSE_RELATIVE * (1.0 + np.abs(base_arr))
        tol_sum = float(np.sum(tol))
        blocks = len(panel[0])
        losses = np.maximum(0.0, base_arr[:, None] - removal)
        hi_idx = len(boundaries) - 1
        while hi_idx > 0:
            m = boundaries[hi_idx]
            cand = drop[:m]
            cand_set = set(cand)
            cand_scores = None
            cov_mask = forwards.uses[:, cand]
            ok = not bool(np.any(np.sum(cov_mask, axis=1) > 1))
            owner = np.full(len(base_arr), -1, dtype=np.int64)
            if ok:
                rest_panel = [path for i, path in enumerate(panel) if i not in cand_set]
                expected = base_arr.copy()
                for j, d in enumerate(cand):
                    s_d = np.flatnonzero(cov_mask[:, j])
                    if len(s_d):
                        expected[s_d] = removal[s_d, d]
                        owner[s_d] = j
                affected_s = np.flatnonzero(owner >= 0).astype(np.int64, copy=False)
                cand_scores = base_arr.copy()
                if len(affected_s):
                    with bounded_team(len(affected_s)):
                        cand_scores[affected_s] = score_samples(
                            *self.layout.arrays(), self.rows(rest_panel), self.penalty, affected_s
                        )
                if np.any(cand_scores < expected - tol):
                    ok = False
            if ok and m >= 3:
                for j, d in enumerate(cand):
                    s_d = np.flatnonzero(owner == j).astype(np.int64, copy=False)
                    if len(s_d):
                        sub_set = cand_set - {d}
                        sub_panel = [path for i, path in enumerate(panel) if i not in sub_set]
                        with bounded_team(len(s_d)):
                            keep_d = score_samples(*self.layout.arrays(), self.rows(sub_panel), self.penalty, s_d)
                        if np.any(keep_d < base_arr[s_d] - tol[s_d]):
                            ok = False
                            break
            if ok:
                assert cand_scores is not None
                cand_ll = float(np.sum(cand_scores))
                q_margin = ties.quantum("join_ll_wide", max(abs(base_ll), abs(cand_ll))) + tol_sum
                affected = np.flatnonzero(owner >= 0)
                drop_loss = np.maximum(0.0, base_arr[affected] - cand_scores[affected]) if len(affected) else None
                counts = [Counter(int(path[b]) for path in panel) for b in range(blocks)]
                promoted_at: list[dict[int, int]] = [{} for _ in range(blocks)]
                for step_j, d in enumerate(cand):
                    path = panel[d]
                    for b in range(blocks):
                        row = int(path[b])
                        counts[b][row] -= 1
                        if counts[b][row] == 1 and row not in promoted_at[b]:
                            promoted_at[b][row] = step_j
                for x in pure_list:
                    if x in cand_set:
                        continue
                    path_x = panel[x]
                    first_prom = m
                    for b in range(blocks):
                        pj = promoted_at[b].get(int(path_x[b]))
                        if pj is not None and pj < first_prom:
                            first_prom = pj
                    if first_prom == 0:
                        continue
                    ref_total = float(min(totals[d] for d in cand[: min(m, first_prom + 1)]))
                    if drop_loss is None:
                        ub = 0.0
                    elif first_prom < m:
                        sub_mask = owner[affected] < first_prom
                        sub_aff = affected[sub_mask]
                        ub = float(np.minimum(losses[sub_aff, x], drop_loss[sub_mask]).sum()) if len(sub_aff) else 0.0
                    else:
                        ub = float(np.minimum(losses[affected, x], drop_loss).sum())
                    if float(totals[x]) + ub >= ref_total - q_margin:
                        ok = False
                        break
            if ok:
                return cand, cand_scores, False
            target = m // 2
            nxt_idx = hi_idx - 1
            while nxt_idx > 0 and boundaries[nxt_idx] > target:
                nxt_idx -= 1
            hi_idx = nxt_idx
        return [drop[0]], None, False

    @staticmethod
    def rows(paths) -> np.ndarray:
        """int64[len(paths), n] local rows of a list of paths."""
        return np.asarray(paths, dtype=np.int64).reshape(len(paths), -1)

    def _counted(self, scores=0, samples=0):
        with self._counts:
            self.exact_scores += scores
            self.exact_sample_scores += samples

    def _stream(self, larger_panel) -> tuple[str, int]:
        """Diagnostic key shared by this span's decisions of a given size and their shadows."""
        return self.geometry.stream_key(), len(larger_panel)

    def _decision(self, larger, smaller, shadow, kind, seed_panel, key=None, family=None):
        """The point part of count_criterion.decide (the family's total test when given); the band waits for
        PendingDecision.resolve."""
        larger = np.asarray(larger, np.float64)
        smaller = np.asarray(smaller, np.float64)
        shadow = np.asarray(shadow, np.float64)
        cost = self.code.at(len(seed_panel))
        total = margin_test(larger - smaller, cost, True) if family is None else family.total
        sequence = margin_test(larger - shadow, cost, False)
        decision = PendingDecision(
            kind,
            bool(total.passes and sequence.passes),
            float(min(total.margin, sequence.margin)),
            total,
            sequence,
            cost,
            (larger, smaller, shadow, self._stream(seed_panel), family),
        )
        if key is not None and self.label is not None and ties.census_enabled(sink=self.tie_settings.census):
            # Valley census of the count rule's continuous thresholds (margins at 0, nats).
            with self._counts:
                ties.census(
                    "assembly.count_margin",
                    f"{self.label}/{key}",
                    [
                        decision.total.margin,
                        decision.total.loso_margin,
                        decision.sequence.margin,
                        decision.sequence.loso_margin,
                    ],
                    sink=self.tie_settings.census,
                )
        return decision

    def shadow_decision(
        self, larger_panel, smaller_panel, focal, larger, smaller, kind, key, forwards=None, cover=None
    ):
        """Evaluate a whole shadow family or retain its incumbent evaluated verdict.

        ``cover`` may reuse the unchanged smaller panel's covered rows across births.
        Computational overflow is not a competing count outcome. It records unperformed
        verification without changing the nominal test, biological ambiguity, or release.
        The smaller-K prior applies only to actually opposed evaluated verdicts.
        """
        if cover is None:
            cover = count_geometry.covered_rows(np.asarray(smaller_panel, np.int64))
        choices, lost = shadow_choices(larger_panel[focal], cover, self.geometry)
        cost = self.code.at(len(larger_panel))

        smaller_set = set(map(tuple, smaller_panel))
        smaller_arr = np.asarray(smaller, np.float64)

        def evaluate(paths, multiple):
            path_list = [tuple(path) for path in paths]
            family = (
                _ShadowFamily(
                    np.asarray(larger, np.float64),
                    smaller_arr,
                    cost,
                    kind,
                    self.config,
                    self._stream(larger_panel),
                )
                if multiple
                else None
            )
            bounds_by_path: dict[tuple[int, ...], np.ndarray] = {}
            if forwards is not None:
                unique_new = list(dict.fromkeys(p for p in path_list if p not in smaller_set))
                if unique_new:
                    n_s = max(1, len(smaller_arr))
                    chunk = max(1, min(_BIRTH_CHUNK, _BIRTH_CACHE_BYTES // (8 * n_s)))
                    for start in range(0, len(unique_new), chunk):
                        sub = unique_new[start : start + chunk]
                        mat = forwards.birth_values(self.rows(sub), self.offsets, cache=False)
                        for col_i, p_key in enumerate(sub):
                            bounds_by_path[p_key] = mat[:, col_i]
            decisions = []
            for path_key in path_list:
                if path_key in smaller_set:
                    # Duplicating an existing path in smaller_panel cannot change any pair state:
                    # V_s(smaller_panel + [path]) == V_s(smaller_panel) identically.
                    values = smaller_arr
                else:
                    panel = list(larger_panel)
                    panel[focal] = path_key
                    if forwards is None:
                        values = self.score(tie_rules.sort_panel(panel))
                    else:
                        values = self._sparse(tie_rules.sort_panel(panel), smaller, bounds_by_path[path_key])
                    self._counted(scores=1)
                decisions.append(self._decision(larger, smaller, values, kind, larger_panel, key, family))
            return decisions

        decision, details = shadow_family_decision(
            choices,
            np.asarray(larger, np.float64),
            smaller_arr,
            cost,
            self.config,
            evaluate,
            reverse=self.geometry.reverse,
        )
        details.update(
            cause="nearest_shadow_budget" if details["count_unverified"] else None,
            budget=int(self.config.shadow_combinations),
        )
        if self.admits is not None:
            admits_fn = self.admits
            threshold = decision.cost.threshold
            if decision.accept_larger or details.get("unresolved", False) or details.get("count_unverified", False):
                admitted, clear_amb, force_amb = _evaluate_gate(admits_fn, larger_panel, focal, kind, threshold)
                if not admitted:
                    # Clear gate rejection withholds and clears ambiguity/unverified flags; borderline rejection
                    # inside the gate uncertainty band withholds while preserving ambiguity (D06-01, D06-30).
                    decision = decision.withheld(clear_ambiguous=clear_amb, force_ambiguous=force_amb)
                    if clear_amb:
                        details["count_unverified"] = False
                        details["cause"] = None
                    details["unresolved"] = False
                elif force_amb:
                    decision = decision.mark_ambiguous()
            else:
                # margin <= 0: lazily evaluate the gate if resolve() reports ambiguous=True so clear gate
                # rejections clear ambiguity symmetrically on both sides of margin = 0 (D06-30).
                panel_snap = list(larger_panel)
                decision = decision.with_gate_check(
                    lambda p=panel_snap, f=focal, k_arg=kind, t=threshold, fn=admits_fn: _evaluate_gate(
                        fn, p, f, k_arg, t
                    )
                )
        return decision, lost, details

    def _record_shadow_family(self, larger_panel, smaller_panel, details, key):
        if self.record_count_family is None:
            return
        if details.get("count_unverified", False):
            self.record_count_family(
                dict(
                    panels=[],
                    reason="nearest_shadow_count",
                    source_decision=key,
                    status="count_unverified",
                    count_unverified=True,
                    unresolved_search=True,
                    cause="nearest_shadow_budget",
                    domain_size=details["combinations"],
                    combinations_capped=bool(details.get("combinations_capped", False)),
                    evaluated=details["evaluated"],
                    scope="join_count_candidate",
                    representative_prior=None,
                    shadow=details,
                )
            )
            return
        if not details["unresolved"]:
            return
        self.record_count_family(
            dict(
                panels=sorted({tie_rules.panel_key(larger_panel), tie_rules.panel_key(smaller_panel)}),
                reason="nearest_shadow_count",
                source_decision=key,
                objective="count_rule",
                representative_prior=SHADOW_PRIOR,
                status="ambiguous_k",
                unresolved_search=True,
                shadow=details,
            )
        )

    def _sparse(self, panel, base, bound):
        """Exact V_s(panel) where the bound exceeds base by more than _SPARSE_SCORE_RELATIVE; elsewhere V_s = base
        within that tolerance (D06-45)."""
        need = np.flatnonzero(bound > base + _SPARSE_SCORE_RELATIVE * (1.0 + np.abs(base)))
        values = base.copy()
        if len(need):
            with bounded_team(len(need)):
                values[need] = score_samples(
                    *self.layout.arrays(), self.rows(panel), self.penalty, need.astype(np.int64)
                )
            self._counted(samples=len(need))
        return values

    def _finalize_deletion(self, panel, rest, founder, smaller, is_pure, decision, lost, shadow_details):
        if is_pure and decision.cost.threshold > 0.0:
            # Pure mosaics have q_s == 0 identically, so every replicate has min(m_d, m_q) <= -C_K < 0
            # and ambiguous is always False. Skip the joint interval calculation.
            band = None  # The sign is known, but the joint margin can vary between draws.
            ambiguous = False
        else:
            decision = decision.resolve(self.config)
            band = list(decision.band)
            ambiguous = decision.ambiguous
        record = dict(
            kind="death",
            founder=int(founder),
            pure_mosaic=bool(is_pure),
            lost_cells=int(lost),
            panel_size=len(panel),
            deleted=not decision.accept_larger,
            margin=decision.margin,
            band=band,
            ambiguous=ambiguous,
            total=_test_record(decision.total),
            sequence=_test_record(decision.sequence),
        )
        if band is None:
            record["bootstrap_status"] = "skipped_pure_mosaic"
        if shadow_details is not None and shadow_details["combinations"] > 1:
            record["shadow"] = shadow_details
            record["shadow_ambiguous"] = shadow_details["unresolved"]
            record["count_unverified"] = shadow_details.get("count_unverified", False)
            record["ambiguous"] |= shadow_details["unresolved"]
        if decision.accept_larger:
            return record, None, None
        return record, rest, smaller

    def growth_test(self, scores, base, size: int, incumbent: int):
        """The path-code test of a settled panel of ``size`` paths against the incumbent of ``incumbent`` paths: the
        total gain must pay the code and start terms of every path it adds. The settled panel's own death test
        compares it only with its cheapest deletion, which is not the incumbent once the refit has moved other paths."""
        terms = [self.code.at(k) for k in range(incumbent + 1, size + 1)]
        cost = count_criterion.CountCost(size, sum(t.threshold for t in terms), sum(t.start for t in terms))
        return margin_test(np.asarray(scores, np.float64) - np.asarray(base, np.float64), cost, True)

    def pure_deletion_outcome(self, panel, founder, base, smaller, key=None):
        """Build the deletion outcome for a pre-selected pure-mosaic row ``founder`` without PanelForwards."""
        rest = [path for i, path in enumerate(panel) if i != founder]
        decision = self._decision(base, smaller, base, "deletion", panel, None if key is None else f"{key}/margin")
        return self._finalize_deletion(panel, rest, founder, smaller, True, decision, 0, None)

    def deletion(self, panel, forwards, base, key=None):
        """Delete a path without private cells, else test ordered death candidates until one fails (D06-19).

        Returns None (fewer than two paths) or (record, smaller panel or None when every founder
        passes, the smaller panel's per-sample scores or None). key: the decision's census key."""
        k = len(panel)
        if k < 2:
            return None
        pure = np.flatnonzero(~count_geometry.novel_paths(panel))
        if hasattr(forwards, "_removal_columns"):
            ask = np.zeros(k, dtype=np.bool_)
            if len(pure):
                ask[pure] = True
            else:
                ask[:] = True
            removal = forwards._removal_columns(ask)
        else:
            removal = forwards.removal_scores(pure if len(pure) else None)
        totals = column_sums(np.ascontiguousarray(removal))
        if len(pure):
            founder = self._choose_death(panel, pure, totals, float(np.sum(base)), key)
            rest = [path for i, path in enumerate(panel) if i != founder]
            smaller = removal[:, founder].copy()
            decision = self._decision(base, smaller, base, "deletion", panel, None if key is None else f"{key}/margin")
            return self._finalize_deletion(panel, rest, founder, smaller, True, decision, 0, None)
        ordered, _ = self._order_deaths(panel, np.arange(k), totals, float(np.sum(base)), key)
        fw = forwards if hasattr(forwards, "birth_values") else None
        first_keep = None
        uncertain_families = []
        borderline = False
        for pos, founder in enumerate(ordered):
            rest = [path for i, path in enumerate(panel) if i != founder]
            # An owned copy: the column becomes the incumbent's scores (and may be held by the birth memo); a view
            # would keep the whole samples x founders removal matrix alive.
            smaller = removal[:, founder].copy()
            # Since rest is a subset of panel, rest U {q} <= panel U {q}, so panel's
            # forwards.birth_values(q) is a sound per-sample upper bound on V_s(rest U {q}).
            cand_key = None if key is None else (f"{key}/margin" if pos == 0 else f"{key}/f{founder}/margin")
            decision, lost, shadow_details = self.shadow_decision(
                panel, rest, founder, base, smaller, "deletion", cand_key, forwards=fw
            )
            if not decision.accept_larger:
                self._record_shadow_family(panel, rest, shadow_details, key)
                return self._finalize_deletion(panel, rest, founder, smaller, False, decision, lost, shadow_details)
            if first_keep is None:
                first_keep = (rest, founder, smaller, decision, lost, shadow_details)
            # The leading deletion supplies the margin and bootstrap interval.
            # Every retained row still has its own gate and shadow search.
            borderline |= decision._force_ambiguous
            if shadow_details.get("count_unverified") or shadow_details["unresolved"]:
                uncertain_families.append((founder, shadow_details, cand_key))
        assert first_keep is not None
        rest, founder, smaller, decision, lost, shadow_details = first_keep
        for row, details, source in uncertain_families:
            other = [path for i, path in enumerate(panel) if i != row]
            self._record_shadow_family(panel, other, details, source)
        record, rest, scores = self._finalize_deletion(panel, rest, founder, smaller, False, decision, lost, shadow_details)
        if uncertain_families:
            record["count_unverified"] = any(d.get("count_unverified", False) for _, d, _ in uncertain_families)
            record["shadow_ambiguous"] = any(d["unresolved"] for _, d, _ in uncertain_families)
            record["ambiguous"] |= record["shadow_ambiguous"]
        record["ambiguous"] |= borderline
        return record, rest, scores

    def _birth_memo(self, panel, base, forwards):
        """The birth memo of this panel: a dict reused only by births at an identical panel (path order),
        per-sample scores and forwards; any other panel starts an empty one. None (recompute) while the valley
        census records per-call margins, or when the panel's context alone would exceed BIRTH_MEMO_BYTES.
        birth() runs only in the search's own thread (never in seed refits)."""
        if self.label is not None and ties.census_enabled(sink=self.tie_settings.census):
            return None
        context = (
            tuple(map(tuple, panel)),
            np.asarray(base, np.float64).tobytes(),
            forwards.rows.tobytes(),
            forwards.rows.shape,
        )
        if context != self._memo_context:
            # The context key itself (panel, score bytes and forwards' rows), the empty novelty table, and the
            # panel's score array (its owning buffer), which the kept decisions reference while the memo lives.
            charge = (
                _panel_bytes(context[0])
                + 3 * _OBJECT_BYTES
                + len(context[1])
                + len(context[2])
                + 2 * _OBJECT_BYTES
                + _array_bytes(np.asarray(base))
            )
            if charge > BIRTH_MEMO_BYTES:
                # A context larger than the cap is not kept: these births are recomputed (no memo).
                self._memo_context, self._memo, self._memo_bytes = None, {"novelty": {}}, 0
                return None
            self._memo_context = context
            self._memo = {"novelty": {}}
            self._memo_bytes = charge
        return self._memo

    def _remember(self, memo, key, value, nbytes) -> bool:
        """Keep a memo entry when everything the memo then holds is charged within BIRTH_MEMO_BYTES (beyond it,
        the caller recomputes)."""
        nbytes += _SLOT_BYTES
        if self._memo_bytes + nbytes > BIRTH_MEMO_BYTES:
            return False
        memo[key] = value
        self._memo_bytes += nbytes
        return True

    def _scored_birth(self, memo, path, larger_panel, panel, base, bound, key, forwards, cover, min_total=None):
        """(larger, decision, lost, shadow details) of one birth: _sparse then _shadow_decision, or their
        memo entry (the counters advance as the computation would advance them; values are copies).
        When ``min_total`` is given (non-census) and the exact total gain is strictly below it, skip
        ``shadow_decision`` and memo insertion and return ``(larger, None, 0, None)``."""
        entry = None if memo is None else memo.get(("birth", path, bound.tobytes()))
        if entry is not None:
            larger, decision, lost, details, scores, samples = entry
            self._counted(scores=scores, samples=samples)
            details = copy.deepcopy(details) if details is not None else dict(unresolved=False, count_unverified=False)
            return larger.copy(), decision, lost, details
        before = (self.exact_scores, self.exact_sample_scores)
        larger = self._sparse(larger_panel, base, bound)
        if min_total is not None and float((larger - base).sum()) < min_total:
            return larger, None, 0, None
        decision, lost, details = self.shadow_decision(
            larger_panel, panel, len(panel), larger, base, "addition", key, forwards=forwards, cover=cover
        )
        if memo is not None:
            counted = (self.exact_scores - before[0], self.exact_sample_scores - before[1])
            # The entry keeps the key (path and bound bytes), the scores the decision also references (the
            # caller gets a copy) and the decision: an unresolved decision's inputs stay until it is resolved,
            # then only its record (PendingDecision.resolve). birth() reads a birth's shadow details only when
            # they are unresolved or count-unverified (it then records them), otherwise only those two flags, so
            # the entry keeps a copy of the details only then.
            entry_key = ("birth", path, bound.tobytes())
            kept = copy.deepcopy(details) if details["unresolved"] or details.get("count_unverified", False) else None
            charge = (
                3 * _OBJECT_BYTES
                + _OBJECT_BYTES
                + _ITEM_BYTES * len(path)
                + len(entry_key[2])
                + _array_bytes(larger)
                + decision.retained_bytes()
                + (_details_bytes(kept) if kept is not None else 0)
            )
            if self._remember(memo, entry_key, (larger, decision, lost, kept, *counted), charge):
                return larger.copy(), decision, lost, details
        return larger, decision, lost, details

    def _trap_confirmed(self, panel, outside, trap, totals, forwards, base, cost) -> bool:
        """Smoothly screen pure-mosaic births across ``[soft_limit, limit]`` and prioritise trap-involved seeds (D06-15).

        Paths whose exact gain exceeds ``limit`` activate all ``K`` duplicate seeds (``_last_trap_seeds = None``).
        Paths in the smooth ramp ``(soft_limit, limit]`` (``soft_limit = 0.75 * limit``) continuously ramp the
        number of prioritised trap-overlapping seeds ``ceil(u * K)`` up to ``K`` so ``limit - eps`` and
        ``limit + eps`` trigger identical full-panel duplicate-seed refits with zero abrupt threshold cliff.
        """
        self._last_trap_seeds = None
        if len(trap) == 0:
            return False
        base = np.ascontiguousarray(base, dtype=np.float64)
        k = len(panel)
        cap = _BIRTH_EXACT_CAP_BASE + _BIRTH_EXACT_CAP_PER_LOG * math.ceil(math.log2(max(2, k)))
        limit = float(len(base) * cost.start + cost.threshold)
        soft_limit = _TRAP_SOFT_FRACTION * limit if limit > 0.0 else 0.0
        tolerance = _SPARSE_SCORE_RELATIVE * (1.0 + np.abs(base))
        order = trap[np.argsort(-totals[trap], kind="stable")]
        work = 0
        max_gain = 0.0
        seed_weights = np.zeros(k, dtype=np.float64)
        panel_rows = self.rows(panel)
        for start in range(0, len(order), _TRAP_CHUNK):
            if work >= cap * len(base):
                self._last_trap_seeds = None
                return True
            chunk_idx = order[start : start + _TRAP_CHUNK].tolist()
            paths = self.rows([outside[i] for i in chunk_idx])
            bounds = np.ascontiguousarray(forwards.birth_values(paths, self.offsets))
            with bounded_team(len(paths)):
                gains, scored = screen_births_gains(
                    *self.layout.arrays(),
                    forwards.rows,
                    forwards.penalty,
                    np.ascontiguousarray(paths),
                    base,
                    bounds,
                    tolerance,
                    float(soft_limit),
                    float(limit),
                )
            self._counted(samples=int(scored.sum()))
            work += int(scored.sum())
            for local_i, gain_v in enumerate(gains.tolist()):
                if gain_v > max_gain:
                    max_gain = gain_v
                if gain_v > limit:
                    self._last_trap_seeds = None
                    return True
                if gain_v > soft_limit:
                    w = gain_v - soft_limit
                    overlap = (panel_rows == paths[local_i][None, :]).sum(axis=1)
                    seed_weights += w * overlap
        if max_gain <= soft_limit:
            return False
        span = limit - soft_limit
        u = 1.0 if span <= 0.0 else min(1.0, max(0.0, (max_gain - soft_limit) / span))
        n_seeds = max(1, min(k, int(math.ceil(u * k))))
        if n_seeds >= k:
            self._last_trap_seeds = None
            return True
        rev = self.tie_settings.reverse
        ranked = sorted(
            range(k),
            key=lambda f: (-float(seed_weights[f]), ties.conv_key(tie_rules.path_key(panel[f]), reverse=rev)),
        )
        self._last_trap_seeds = sorted(ranked[:n_seeds])
        return True

    def birth(self, panel, pool, forwards, base, key=None, *, max_exact: int | None = None):
        """The pool birth of largest total gain among those the rule accepts.

        Births without a private cell are pure mosaics (never accepted) and are not scored.
        Upper bounds u_s >= d_s >= q_s (u clipped at 0) exclude a birth unless sum u - S t > C (K = the
        larger panel's size; necessary for m > 0 on d, which implies it on q). The rest are
        scored exactly in decreasing sum u until no remaining bound can beat the best
        accepted total gain; exact scores are restricted to samples whose bound exceeds V_s(P).

        Returns (record, larger panel or None, its per-sample scores or None, trap_count):
        trap_count counts the pure-mosaic pool births whose bound passes on the total gain,
        or is 0 when none of them passes exactly (_trap_confirmed). Their presence triggers duplicate seeds from every selected founder.
        """
        k = len(panel)
        rows = np.asarray(panel, dtype=np.int64)
        cover = count_geometry.covered_rows(rows)
        present = set(map(tuple, panel))
        outside = [path for path in dict.fromkeys(pool) if path not in present]
        memo = self._birth_memo(panel, base, forwards)
        novelty = {} if memo is None else memo["novelty"]
        flags = []
        for path in outside:
            found = novelty.get(path)
            if found is None:
                found = count_geometry.has_novelty(path, cover)
                # A novelty entry: one table slot and the path tuple it keeps alive (the flag is a shared bool).
                charge = _SLOT_BYTES + _OBJECT_BYTES + _ITEM_BYTES * len(path)
                if memo is not None and self._memo_bytes + charge <= BIRTH_MEMO_BYTES:
                    novelty[path] = found
                    self._memo_bytes += charge
            flags.append(found)
        is_novel = np.array(flags, dtype=bool)
        record = dict(
            kind="birth",
            panel_size=k,
            pool=len(pool),
            novel=int(is_novel.sum()),
            survivors=0,
            exact=0,
            accepted=None,
            trap_indicators=0,
            traps_confirmed=0,
        )
        if not outside:
            return record, None, None, 0
        n_out = len(outside)
        n_samples = len(base)
        base_col = base[:, None]
        chunk = max(1, min(_BIRTH_CHUNK, _BIRTH_CACHE_BYTES // (8 * max(1, n_samples))))
        totals_all = np.empty(n_out, dtype=np.float64)
        single_part = None
        for start in range(0, n_out, chunk):
            stop = min(n_out, start + chunk)
            part = forwards.birth_values(self.rows(outside[start:stop]), self.offsets)
            totals_all[start:stop] = column_sums(np.maximum(part - base_col, 0.0))
            if start == 0 and stop == n_out:
                single_part = part
        # Float slack: a bound may undershoot the exact sum over S samples by the summation-order error.
        slack = SPARSE_RELATIVE * (n_samples + float(np.abs(base).sum()))
        cost = self.code.at(k + 1)
        limit = n_samples * cost.start + cost.threshold
        soft_limit = _TRAP_SOFT_FRACTION * limit if limit > 0.0 else 0.0
        passing = totals_all - limit > -slack
        # Pure-mosaic pool births whose bound enters the smooth trap-activation band [soft_limit, limit]
        # (D06-15); record trap_indicators at limit and screen all near-limit mosaics continuously.
        trap = np.flatnonzero(passing & ~is_novel)
        near_trap = np.flatnonzero((totals_all - soft_limit > -slack) & ~is_novel)
        record["trap_indicators"] = int(len(trap))
        confirmed = self._trap_confirmed(panel, outside, near_trap, totals_all, forwards, base, cost)
        trap_count = int(len(near_trap)) if confirmed else 0
        record["traps_confirmed"] = int(bool(confirmed))
        novel_index = np.flatnonzero(is_novel)
        novel = [outside[i] for i in novel_index.tolist()]
        if not novel:
            return record, None, None, trap_count
        totals = totals_all[novel_index]
        survivors = np.flatnonzero(passing[novel_index])
        record["survivors"] = int(len(survivors))
        # Decreasing exact total, equal totals in pool order (reversed under the convention reversal).
        tie_order = -survivors if self.tie_settings.reverse else survivors
        order = survivors[np.lexsort((tie_order, -totals[survivors]))]
        # Births whose bound could chain into the best accepted tie class (up to WIDE_CLASS_QUANTA + 1 quanta
        # to preserve the width guard) plus float summation slack are scored too.
        scale = float(np.sum(base))
        reach = (ties.WIDE_CLASS_QUANTA + 1.0) * ties.quantum("join_ll", scale) + slack
        census = self.label is not None and ties.census_enabled(sink=self.tie_settings.census)
        birth_cap = (
            _BIRTH_EXACT_CAP_BASE + _BIRTH_EXACT_CAP_PER_LOG * math.ceil(math.log2(max(2, k)))
            if max_exact is None
            else max(1, int(max_exact))
        )
        best = None
        accepted = []
        unresolved_births = []
        for index in order.tolist():
            if best is not None and totals[index] < best[0] - reach:
                break
            if record["exact"] >= birth_cap:
                record["birth_cap_reached"] = True
                break
            path = novel[index]
            larger_panel = list(panel) + [path]
            bound_vec = (
                np.ascontiguousarray(single_part[:, int(novel_index[index])])
                if single_part is not None
                else np.ascontiguousarray(forwards.birth_values(self.rows([path]), self.offsets)[:, 0])
            )
            larger, decision, lost, shadow_details = self._scored_birth(
                memo,
                path,
                larger_panel,
                panel,
                base,
                bound_vec,
                None if key is None else f"{key}/add{index}/margin",
                forwards,
                cover,
                min_total=None if (best is None or census) else best[0] - reach,
            )
            record["exact"] += 1
            if decision is None:
                continue
            if shadow_details["unresolved"] or shadow_details.get("count_unverified", False):
                unresolved_births.append((float((larger - base).sum()), larger_panel, shadow_details))
            if decision.accept_larger:
                total = float((larger - base).sum())
                accepted.append((total, index, decision, larger, lost))
                if best is None or total > best[0]:
                    best = (total, index, decision, larger, lost)
        for total_gain, alternative, details in unresolved_births:
            if best is None or total_gain >= best[0] - reach:
                self._record_shadow_family(alternative, panel, details, key)
                record.setdefault("shadow_alternatives", []).append(details)
        if best is None:
            return record, None, None, trap_count
        total, index, decision, larger, lost = self._choose(
            "assembly.join_birth",
            accepted,
            lambda item: item[0],
            lambda item: tie_rules.path_key(novel[item[1]]),
            scale,
            None if key is None else f"{key}/birth",
            link=lambda item: self.linkage(novel[item[1]]),
            panel=lambda item: list(panel) + [novel[item[1]]],
        )
        decision = decision.resolve(self.config)
        record.update(
            accepted=list(novel[index]),
            lost_cells=int(lost),
            total_gain=total,
            margin=decision.margin,
            band=list(decision.band),
            ambiguous=decision.ambiguous,
            total=_test_record(decision.total),
            sequence=_test_record(decision.sequence),
        )
        return record, list(panel) + [novel[index]], larger, trap_count

    def settle(self, panel, scores, key=None, *, panel_forwards=None):
        """A refitted seed panel: delete paths without private cells (best-F first), then the
        best-F candidate must pass the death test. Returns (panel, scores, record, survives)."""
        removed = 0
        panel = list(panel)

        def _forwards(rows_panel, wanted=None):
            if panel_forwards is not None:
                return panel_forwards(rows_panel, wanted=wanted)
            return PanelForwards(self.layout, self.rows(rows_panel), self.penalty, self.total_bins, wanted=wanted)

        if len(panel) > 1:
            # Exact duplicate rows leave V_s(panel), cell cover, and every downstream deletion
            # order unchanged; collapse to one copy per distinct path without re-scoring (kept
            # outside the census gate so --tie-census stays strictly observational and O(K^3 log K)).
            unique = list(dict.fromkeys(map(tuple, panel)))
            if len(unique) < len(panel):
                removed += len(panel) - len(unique)
                panel = unique
                scores = np.asarray(scores, np.float64).copy()
        gallop_round = 0
        fail_streak = 0
        cooldown = 0
        pure_view: _PureRemovalView | None = None
        prev_rem: dict[Path, np.ndarray] = {}
        while len(panel) > 1:
            novel = count_geometry.novel_paths(panel)
            pure = np.flatnonzero(~novel)
            if not len(pure):
                break
            if len(pure) == 1:
                founder = int(pure[0])
                rest = [path for i, path in enumerate(panel) if i != founder]
                smaller = panel_scores(self.layout, self.rows(rest), self.penalty)
                self._choose_death(
                    panel,
                    pure,
                    _single_total(len(panel), founder, smaller),
                    float(np.sum(scores)),
                    None if key is None else f"{key}/pure{removed}",
                )
                scores = smaller
                panel = rest
                removed += 1
                pure_view = None
                continue
            uncond = _unconditionally_pure(panel, novel, pure)
            all_uncond = len(uncond) == len(pure) and len(panel) - len(uncond) >= 1
            if all_uncond:
                # Every pure mosaic is covered by novel (core) rows alone, so every deletion
                # order removes all of them and leaves the exact same surviving core panel.
                drop_set = set(uncond)
                panel = [path for i, path in enumerate(panel) if i not in drop_set]
                scores = panel_scores(self.layout, self.rows(panel), self.penalty)
                removed += len(uncond)
                break
            pure_view = _PureRemovalView.build(self.layout, panel, self.rows(panel), self.penalty, prev_view=pure_view)
            covered_pure = int(np.count_nonzero(np.any(pure_view.uses[:, pure], axis=0)))
            step = 1 if (covered_pure <= 2 or cooldown > 0) else (1 << gallop_round)
            removal, totals = self._pure_removal_totals(
                pure_view, panel, pure, scores, prev_rem, need_all=(step >= 2)
            )
            ordered, tc = self._order_deaths(
                panel, pure, totals, float(np.sum(scores)), None if key is None else f"{key}/pure{removed}"
            )
            joint_scores = None
            if covered_pure <= 2:
                drop = [ordered[0]]
            else:
                drop, joint_scores, _ = self._verified_pure_drop(
                    panel, pure, ordered, tc, pure_view, scores, removal, totals, step, allow_approx=False
                )
                if cooldown > 0:
                    cooldown -= 1
                    if cooldown == 0:
                        gallop_round = 1
                elif len(drop) >= step:
                    if step >= 2:
                        fail_streak = 0
                    gallop_round += 1
                elif len(drop) <= 1 and step >= 2:
                    fail_streak += 1
                    cooldown = 1 << (fail_streak - 1)
                    gallop_round = 0
                else:
                    fail_streak = 0
                    gallop_round = max(1, len(drop).bit_length() - 1)
            if len(drop) == 1:
                founder = drop[0]
                scores = removal[:, founder].copy()  # owned: a settled panel's scores outlive the removal matrix
                panel = [path for i, path in enumerate(panel) if i != founder]
                removed += 1
            else:
                drop_set = set(drop)
                panel = [path for i, path in enumerate(panel) if i not in drop_set]
                scores = (
                    panel_scores(self.layout, self.rows(panel), self.penalty) if joint_scores is None else joint_scores
                )
                removed += len(drop)
        if len(panel) < 2:
            record = dict(removed_pure=removed, decided=None)
            return panel, scores, record, True
        forwards = _forwards(panel, wanted=np.zeros(len(panel), dtype=np.bool_))
        outcome = self.deletion(panel, forwards, scores, None if key is None else f"{key}/death")
        record = dict(removed_pure=removed, decided=None if outcome is None else outcome[0])
        survives = outcome is None or outcome[1] is None
        return panel, scores, record, survives


# Relocated driver cache capacity (cost only); unified with parameters next.


def record_count_family(search: SearchState, family):
    """A count outcome left unresolved by equally near shadow rows."""
    source = family.get("source_decision")
    record_family(search, dict(stage="count_shadow_ambiguity", **family), family, source)


def _update_born_tags(born: set[Path], old_panel, new_panel, *, is_birth: bool = False) -> None:
    """Propagate cycle-guard ``born`` tags from ``old_panel`` to ``new_panel``."""
    old, new = set(old_panel), set(new_panel)
    inherited = is_birth or bool((old - new) & born)
    born.intersection_update(new)
    if inherited:
        born.update(new - old)


def apply_same_count(search: SearchState, new_panel, new_scores):
    # This is a cycle guard, not a claim about founder ancestry. Retain tags on
    # unchanged paths; if a tagged path is replaced in a multi-path edit, every new
    # path is a possible descendant. Slot correspondence is not identifiable from
    # the target panel and must not make the guard depend on its edit witness.
    _update_born_tags(search.born, search.selected, new_panel)
    search.set_panel(new_panel, new_scores, float(new_scores.sum()))


class _LayeredRefitScores:
    """Per-seed score cache view: reads a frozen pass snapshot plus seed-local writes,
    then merges into the shared dict in deterministic seed order after each concurrent round.

    For pure deterministic PanelSearch exact scores, ``get_live``/``set_live`` (guarded by
    ``search.tie_lock``) additionally share within-round exact scores across concurrent seeds
    so identical ``(P \\ {row}, added_path)`` evaluations are never repeated K times (F064)."""

    __slots__ = ("_snapshot", "local", "_live", "_live_max")

    def __init__(
        self,
        snapshot: Mapping[Any, Any],
        *,
        live: dict[Any, Any] | None = None,
        live_max: int = 0,
    ):
        self._snapshot = snapshot
        self.local: dict[Any, Any] = {}
        self._live = live
        self._live_max = int(live_max)

    def get(self, key: Any, default: Any = None) -> Any:
        if key in self.local:
            return self.local[key]
        return self._snapshot.get(key, default)

    def __setitem__(self, key: Any, value: Any) -> None:
        self.local[key] = value

    def get_live(self, key: Any, default: Any = None) -> Any:
        found = self.local.get(key)
        if found is not None:
            return found
        found = self._snapshot.get(key)
        if found is not None:
            return found
        if self._live is not None:
            found = self._live.get(key)
            if found is not None:
                return found
        return default

    def set_live(self, key: Any, value: Any) -> Any:
        if self._live is not None:
            existing = self._live.get(key)
            if existing is not None:
                self.local[key] = existing
                return existing
            if len(self._live) < self._live_max:
                self._live[key] = value
        self.local[key] = value
        return value


def refit_seeds(search: SearchState, seeds, refit_scores):
    """The duplicate-seed refits: for each seed, certified best-improvement from P plus a copy
    of the seed over the same-count moves that change the seed or its copy (both exempt from
    the novelty rule meanwhile). Returns (panel, scores, likelihood, pass records) per seed.

    The refits are independent searches, advanced together one certify pass at a time: the
    passes of one round run concurrently (each refit with a share of the threads); before
    them, the pool's birth bounds of every path set the round meets are computed once with
    all threads (they depend on the path set alone, and the refits mostly reach the same
    sets), and the caches keep all of them through the round."""
    selected = search.selected
    states = [
        [selected + [selected[seed]], search.baseline_scores, search.likelihood, frozenset((seed, len(selected))), []]
        for seed in seeds
    ]
    active = list(range(len(states)))
    candidates = search.candidates

    tie_settings = getattr(search, "tie_settings", DEFAULT_TIE_SETTINGS)
    counter = getattr(search, "counter", None)
    census_label = getattr(counter, "label", None) if hasattr(counter, "label") else getattr(search, "label", None)
    dedup_ok = not (census_label is not None and ties.census_enabled(sink=tie_settings.census))
    step = search.count_steps
    round_locals: dict[int, _LayeredRefitScores] = {}
    accepts_splice = bool(getattr(search, "_accepts_precomputed_splice", False))
    shared_splices: dict[PanelKey, tuple[PanelKey, np.ndarray]] = {}

    def _trajectory_key(index: int):
        # Two active refits have an identical future iff both their panel multiset AND their movable-slot
        # multiset (plus exact panel_ll) agree and share no path with the fixed slots (so slot-canonical
        # splice tie witnesses cannot move a duplicated path across the fixed/movable boundary).
        # Keying on panel_key alone would be unsound when two seeds share P + q with different movable slots
        # {seed_i, K} vs {seed_j, K}.
        panel = cast("Panel", states[index][0])
        slots = cast("frozenset[int]", states[index][3])
        panel_counts = Counter(map(tuple, panel))
        slot_counts = Counter(tuple(panel[s]) for s in slots)
        fixed_counts = panel_counts - slot_counts
        if set(slot_counts) & set(fixed_counts):
            return None
        return (tie_rules.panel_key(panel), tie_rules.panel_key(list(slot_counts.elements())), float(states[index][2]))

    def certify_pass(index):
        panel, _, panel_ll, slots, passes = states[index]
        if accepts_splice:
            path_set = tuple(sorted(set(map(tuple, panel))))
            pre_sp = shared_splices.get(path_set) if len(panel) == len(path_set) else None
            return search.certify(
                panel,
                candidates,
                0,
                True,
                len(candidates) + 1,
                panel_ll=panel_ll,
                slots=slots,
                refit_scores=round_locals[index],
                key=f"c{step}/seed{seeds[index]}/p{len(passes)}",
                precomputed_splice=pre_sp,
            )[:2]
        return search.certify(
            panel,
            candidates,
            0,
            True,
            len(candidates) + 1,
            panel_ll=panel_ll,
            slots=slots,
            refit_scores=round_locals[index],
            key=f"c{step}/seed{seeds[index]}/p{len(passes)}",
        )[:2]

    saved_forwards = getattr(search, "forwards_kept", 3)
    has_birth_bytes = hasattr(search, "birth_cache_bytes")
    saved_birth_bytes = getattr(search, "birth_cache_bytes", None)
    cache_lock = getattr(search, "_cache_lock", nullcontext())
    refit_limit = min(
        int(search.sweep_backstop),
        _REFIT_SWEEP_BASE + _REFIT_SWEEP_PER_LOG * math.ceil(math.log2(max(2, len(selected)))),
    )
    try:
        for pass_idx in range(refit_limit):
            if not active:
                break
            run_active = active
            aliases: dict[int, list[int]] = {}
            if dedup_ok and pass_idx >= 1 and len(active) > 1:
                groups: dict[Any, list[int]] = {}
                unique_indices: list[int] = []
                for index in active:
                    tkey = _trajectory_key(index)
                    if tkey is None:
                        unique_indices.append(index)
                    else:
                        groups.setdefault(tkey, []).append(index)
                reps = set(unique_indices)
                for group in groups.values():
                    rep = (
                        group[0]
                        if len(group) == 1
                        else min(
                            group,
                            key=lambda idx: ties.conv_key(selected[seeds[idx]], reverse=tie_settings.reverse),
                        )
                    )
                    reps.add(rep)
                    if len(group) > 1:
                        aliases[rep] = [idx for idx in group if idx != rep]
                run_active = [index for index in active if index in reps]
            # Group by canonical sorted distinct path_set (matching PanelSearch.forwards_cache) and union
            # requested unique-slot exclusions across all seeds sharing each path_set (pass 0 is a single set
            # with all-False wanted, so seeds 0..K-1 all reuse P's cached canonical PanelForwards).
            wanted_by_set: dict[PanelKey, np.ndarray] = {}
            distinct_users: dict[PanelKey, int] = {}
            for index in run_active:
                panel = cast("Panel", states[index][0])  # state rows: [panel, scores, ll, slots, passes]
                slots = cast("frozenset[int]", states[index][3])
                pkey = tuple(map(tuple, panel))
                path_set = tuple(sorted(set(pkey)))
                if len(pkey) == len(path_set):
                    distinct_users[path_set] = distinct_users.get(path_set, 0) + 1
                mask = wanted_by_set.get(path_set)
                if mask is None:
                    mask = np.zeros(len(path_set), dtype=np.bool_)
                    wanted_by_set[path_set] = mask
                counts_here = Counter(pkey)
                pos_of = {path: idx for idx, path in enumerate(path_set)}
                for slot in slots:
                    path = pkey[int(slot)]
                    if counts_here[path] == 1:
                        mask[pos_of[path]] = True
            n_samples = len(search.baseline_scores)
            birth_budget = _BIRTH_CACHE_BYTES // max(1, len(wanted_by_set))
            max_birth_entries = (birth_budget // (8 * n_samples)) if n_samples > 0 else 0
            with cache_lock:
                births_sets = getattr(search, "births_by_set", None)
                if births_sets is not None:
                    for stale in [key for key in births_sets if key not in wanted_by_set]:
                        births_sets.pop(stale, None)
                    for bcache in births_sets.values():
                        while len(bcache) > max_birth_entries:
                            bcache.pop(next(iter(bcache)))
                search.birth_sets = max(BIRTH_SETS, len(wanted_by_set))
                search.birth_cache_bytes = birth_budget
                # panel_forwards enforces the FORWARDS_KEPT full-panel byte budget alongside this entry count,
                # allowing up to len(wanted_by_set) sparse |wanted| <= 2 entries only while their total bytes fit.
                search.forwards_kept = max(saved_forwards, len(wanted_by_set))
            warm_chunk = max(1, min(_BIRTH_CHUNK, birth_budget // (8 * max(1, n_samples))))
            shared_splices = {}
            for path_set, canon_wanted in wanted_by_set.items():
                members = set(path_set)
                outside = [path for path in candidates if path not in members]
                forwards = search.panel_forwards(list(path_set), wanted=canon_wanted)
                births_cache = getattr(forwards, "births", None)
                if births_cache is not None and len(births_cache) > max_birth_entries:
                    with getattr(forwards, "_births_lock", cache_lock):
                        while len(births_cache) > max_birth_entries:
                            births_cache.pop(next(iter(births_cache)))
                if (
                    accepts_splice
                    and distinct_users.get(path_set, 0) >= 2
                    and len(path_set) >= 2
                    and getattr(search, "blocks", 0) >= 2
                    and bool(np.any(canon_wanted))
                ):
                    g_last = (
                        np.ascontiguousarray(forwards.scores, dtype=np.float64)
                        if forwards.total_bins > 0
                        else None
                    )
                    search.claim()
                    shared_splices[path_set] = (
                        path_set,
                        splice_totals(
                            search.layout,
                            search.rows(list(path_set)),
                            search.penalty,
                            g_last=g_last,
                            wanted=canon_wanted,
                        ),
                    )
                if outside:
                    outside_rows = search.rows(outside)
                    if births_cache is not None and len(outside_rows) > warm_chunk and outside_rows.ndim == 2 and outside_rows.shape[1]:
                        outside_rows = outside_rows[np.lexsort(outside_rows.T[::-1])]
                    search.claim()
                    for start in range(0, len(outside_rows), warm_chunk):
                        if births_cache is not None and len(births_cache) >= max_birth_entries:
                            break
                        forwards.birth_values(
                            outside_rows[start : start + warm_chunk],
                            search.block_offsets,
                            max_cache_bytes=birth_budget,
                        )
            moved = []
            max_refit = max(
                256, min(_REFIT_SCORES_MAX, _REFIT_SCORES_BYTES // (8 * max(1, len(search.baseline_scores))))
            )
            # Each concurrent seed reads a zero-copy read-only view of completed rounds and writes only to its
            # own local buffer, then merges into refit_scores in deterministic active-seed order (capped).
            # Pure deterministic PanelSearch scores additionally share within-round exact scores via round_live.
            snapshot = MappingProxyType(refit_scores)
            round_live: dict[Any, Any] = {}
            round_locals = {
                index: _LayeredRefitScores(snapshot, live=round_live, live_max=max_refit) for index in run_active
            }
            outcomes = search.concurrent(certify_pass, run_active)
            for index in run_active:
                for shared_key, shared_value in round_locals[index].local.items():
                    if shared_key not in refit_scores and len(refit_scores) < max_refit:
                        refit_scores[shared_key] = shared_value
            by_rep = dict(zip(run_active, outcomes, strict=False))
            for index in run_active:
                best_move, record = by_rep[index]
                pass_entry = dict(
                    accepted=record["accepted"],
                    survivors=record["survivors"],
                    exact=record["exact_scores"],
                    change=record["accepted_likelihood_change"],
                )
                if record.get("survivor_cap_reached"):
                    pass_entry["survivor_cap_reached"] = True
                state = states[index]
                cast("list[dict[str, Any]]", state[4]).append(pass_entry)
                if best_move is not None:
                    state[0], state[2], state[1] = (list(best_move[3]), best_move[4][0], best_move[4][1])
                    moved.append(index)
                for follower in aliases.get(index, ()):
                    fstate = states[follower]
                    cast("list[dict[str, Any]]", fstate[4]).append(dict(pass_entry))
                    if best_move is not None:
                        fstate[0], fstate[2], fstate[1], fstate[3] = (list(state[0]), state[2], state[1], state[3])
                        moved.append(follower)
            active = sorted(moved)
        if active:
            for index in active:
                passes = cast("list[dict[str, Any]]", states[index][4])
                if passes:
                    passes[-1]["refit_limit_reached"] = True
                else:
                    passes.append(
                        dict(accepted=None, survivors=0, exact=0, change=None, refit_limit_reached=True)
                    )
    finally:
        with cache_lock:
            search.birth_sets = BIRTH_SETS
            search.forwards_kept = saved_forwards
            if has_birth_bytes:
                search.birth_cache_bytes = saved_birth_bytes
            elif hasattr(search, "birth_cache_bytes"):
                delattr(search, "birth_cache_bytes")
            trim_forwards_cache(search, max_entries=int(saved_forwards), default_kept=3)
            births_sets = getattr(search, "births_by_set", None)
            if births_sets is not None:
                while len(births_sets) > BIRTH_SETS:
                    births_sets.pop(next(iter(births_sets)))
    return [(state[0], state[1], state[2], state[4]) for state in states]


def deaths(search: SearchState, forwards) -> bool:
    """Deaths by the count rule; True if any path died.

    Paths without sequence of their own are deleted unconditionally, one after another
    without re-certifying in between (largest V(P minus f) first); otherwise the best-F
    candidate (largest V(P minus f)) is decided by the rule, and a deletion returns the
    search to tier 1 (the next death is decided at the re-optimized panel). Deleting a
    path that a birth here added closes a count cycle and freezes births; the deletion
    stands. It is recorded as undecided when it is ambiguous (its bootstrap band contains
    zero) and the cycle began with a decided deletion (count_criterion.pre_cycle_count;
    deleting a path without sequence of its own is not a decision)."""
    count = search.count
    counter = search.counter
    changed = False
    deaths = 0
    cur_forwards = forwards
    pure_view: _PureRemovalView | None = None
    prev_rem: dict[Path, np.ndarray] = {}
    pending_drops: list[tuple[Path, np.ndarray | None]] = []
    gallop_round = 0
    fail_streak = 0
    cooldown = 0
    while True:
        panel = search.selected
        if len(panel) < 2:
            break
        key = f"c{search.count_steps}/death{deaths}"
        if pending_drops:
            path, pre_scores = pending_drops.pop(0)
            founder = panel.index(path)
            if pre_scores is not None:
                smaller = pre_scores
            elif sum(1 for row in panel if row == path) >= 2:
                smaller = np.asarray(search.baseline_scores, np.float64).copy()
            else:
                rest = [row for i, row in enumerate(panel) if i != founder]
                smaller = panel_scores(counter.layout, counter.rows(rest), counter.penalty)
            outcome = counter.pure_deletion_outcome(panel, founder, search.baseline_scores, smaller, key=key)
        else:
            novel = count_geometry.novel_paths(panel)
            pure = np.flatnonzero(~novel)
            if not len(pure):
                if cur_forwards is None or not np.all(cur_forwards.wanted):
                    cur_forwards = search.panel_forwards(panel)
                outcome = counter.deletion(panel, cur_forwards, search.baseline_scores, key=key)
            elif len(pure) == 1:
                founder = int(pure[0])
                if cur_forwards is not None and cur_forwards.wanted[founder]:
                    smaller = cur_forwards.removal_scores([founder])[:, founder].copy()
                else:
                    rest = [row for i, row in enumerate(panel) if i != founder]
                    smaller = panel_scores(counter.layout, counter.rows(rest), counter.penalty)
                counter._choose_death(
                    panel, pure, _single_total(len(panel), founder, smaller), float(np.sum(search.baseline_scores)), key
                )
                outcome = counter.pure_deletion_outcome(panel, founder, search.baseline_scores, smaller, key=key)
            else:
                if cur_forwards is not None and np.all(cur_forwards.wanted[pure]):
                    active_fw = cur_forwards
                else:
                    pure_view = _PureRemovalView.build(
                        counter.layout, panel, counter.rows(panel), counter.penalty, prev_view=pure_view
                    )
                    active_fw = pure_view
                uncond = _unconditionally_pure(panel, novel, pure)
                all_uncond = len(uncond) == len(pure) and len(panel) - len(uncond) >= 1
                disjoint_all = all_uncond and not bool(np.any(np.sum(active_fw.uses[:, pure], axis=1) > 1))
                covered_pure = int(np.count_nonzero(np.any(active_fw.uses[:, pure], axis=0)))
                step = 1 if (covered_pure <= 2 or cooldown > 0) else (1 << gallop_round)
                removal, totals = counter._pure_removal_totals(
                    active_fw,
                    panel,
                    pure,
                    search.baseline_scores,
                    prev_rem,
                    need_all=(disjoint_all or step >= 2),
                )
                ordered, tc = counter._order_deaths(panel, pure, totals, float(np.sum(search.baseline_scores)), key)
                joint_scores = None
                exact_disjoint = False
                if disjoint_all:
                    cov_mask = active_fw.uses[:, ordered]
                    if not np.any(cov_mask):
                        # No sample's optimal path uses any pure row: V_s is invariant across every
                        # subset drop, so ordered is exact and needs 0 panel_scores calls.
                        base_arr = np.asarray(search.baseline_scores, dtype=np.float64)
                        pending_drops = [(panel[f], base_arr.copy()) for f in ordered]
                        continue
                    base_arr = np.asarray(search.baseline_scores, dtype=np.float64)
                    tol = SPARSE_RELATIVE * (1.0 + np.abs(base_arr))
                    drop_set = set(ordered)
                    core_panel = [row for i, row in enumerate(panel) if i not in drop_set]
                    affected_c = np.flatnonzero(np.any(cov_mask, axis=1)).astype(np.int64, copy=False)
                    core_scores = base_arr.copy()
                    if len(affected_c):
                        with bounded_team(len(affected_c)):
                            core_scores[affected_c] = score_samples(
                                *counter.layout.arrays(), counter.rows(core_panel), counter.penalty, affected_c
                            )
                    expected = base_arr.copy()
                    for j, f in enumerate(ordered):
                        s_f = np.flatnonzero(cov_mask[:, j])
                        if len(s_f):
                            expected[s_f] = removal[s_f, f]
                    if not np.any(core_scores < expected - tol):
                        # Disjoint and additive: removal losses are invariant under every prefix,
                        # so ordered matches sequential 1-by-1 deletion with 1 sparse score_samples call total.
                        cur_sc = base_arr.copy()
                        pending_drops = []
                        for j, f in enumerate(ordered[:-1]):
                            s_f = np.flatnonzero(cov_mask[:, j])
                            if len(s_f):
                                cur_sc[s_f] = removal[s_f, f]
                            pending_drops.append((panel[f], cur_sc.copy()))
                        pending_drops.append((panel[ordered[-1]], core_scores))
                        continue
                if covered_pure <= 2:
                    drop = [ordered[0]]
                else:
                    drop, joint_scores, _ = counter._verified_pure_drop(
                        panel,
                        pure,
                        ordered,
                        tc,
                        active_fw,
                        search.baseline_scores,
                        removal,
                        totals,
                        step,
                        allow_approx=False,
                    )
                    exact_disjoint = len(drop) > 1
                    if cooldown > 0:
                        cooldown -= 1
                        if cooldown == 0:
                            gallop_round = 1
                    elif len(drop) >= step:
                        if step >= 2:
                            fail_streak = 0
                        gallop_round += 1
                    elif len(drop) <= 1 and step >= 2:
                        fail_streak += 1
                        cooldown = 1 << (fail_streak - 1)
                        gallop_round = 0
                    else:
                        fail_streak = 0
                        gallop_round = max(1, len(drop).bit_length() - 1)
                if len(drop) == 1:
                    pending_drops = [(panel[drop[0]], removal[:, drop[0]].copy())]
                elif exact_disjoint:
                    # _verified_pure_drop proved disjoint single-cover ownership and exact additivity:
                    # derive every intermediate prefix score vector in O(S) without redundant panel_scores.
                    cur_sc = np.asarray(search.baseline_scores, dtype=np.float64).copy()
                    pending_drops = []
                    for f in drop[:-1]:
                        s_f = np.flatnonzero(active_fw.uses[:, f])
                        if len(s_f):
                            cur_sc[s_f] = removal[s_f, f]
                        pending_drops.append((panel[f], cur_sc.copy()))
                    pending_drops.append((panel[drop[-1]], joint_scores))
                else:
                    pending_drops = (
                        [(panel[drop[0]], removal[:, drop[0]].copy())]
                        + [(panel[f], None) for f in drop[1:-1]]
                        + [(panel[drop[-1]], joint_scores)]
                    )
                continue
        deaths += 1
        if outcome is None:
            break
        record, rest, values = outcome
        removed = panel[record["founder"]]
        record["tagged"] = bool(removed in search.born)
        if rest is not None and record["tagged"]:
            count["cycles"] += 1
            if not record["pure_mosaic"]:
                origin = count_criterion.pre_cycle_count(search.sizes, len(panel), search.cleanup_steps)
                record["cycle_start_size"] = origin
                if origin >= len(panel) and record["ambiguous"]:
                    record["cycle_undecided"] = True
                    count["cycles_undecided"] += 1
        search.events.append(dict(stage="count_death", **record))
        if rest is None:
            break
        if removed in search.born:
            search.births_frozen = True  # count cycle: no further births here
            search.born.discard(removed)
        count["decisions"] += 1
        count["deaths"] += 1
        count["pure_mosaic_deaths"] += record["pure_mosaic"]
        count["ambiguous"] += record["ambiguous"]
        search.set_panel(rest, values, float(values.sum()))
        note_count_state(search, "death")
        search.sizes.append(len(search.selected))
        if record["pure_mosaic"]:
            search.cleanup_steps.add(len(search.sizes) - 1)
        changed = True
        if not record["pure_mosaic"]:
            break
        cur_forwards = None
    return changed


def _check_count_backstop(search: SearchState) -> bool:
    """Freeze births and seed swaps when the reported count-change backstop is reached; True if frozen."""
    count = search.count
    if not search.births_frozen and count["decisions"] + count["seed_swaps"] >= search.count_backstop:
        # Reported backstop: births and seed swaps stop (deaths still decided, panel moves continue).
        search.births_frozen = True
        count["count_backstop_reached"] = True
        search.events.append(
            dict(
                stage="count_backstop",
                changes=count["decisions"] + count["seed_swaps"],
                panel_size=len(search.selected),
            )
        )
    return bool(search.births_frozen)


def _run_seed_births(search: SearchState):
    """Run duplicate-seed refits for prioritised/all selected founders and choose the winning distinct settled panel."""
    count = search.count
    n_selected = len(search.selected)
    prioritized = getattr(search.counter, "_last_trap_seeds", None)
    if hasattr(search.counter, "_last_trap_seeds"):
        search.counter._last_trap_seeds = None
    if prioritized is not None and len(prioritized) > 0 and all(0 <= int(s) < n_selected for s in prioritized):
        chosen = [int(s) for s in prioritized]
    else:
        chosen = list(range(n_selected))

    # Every refit starts from P plus a copy, so the refits of one count step reach many of
    # the same one-path moves (above all replace(seed, c) = P + c): each is scored once
    # (its value does not depend on the refit that scored it).
    tie_settings = getattr(search, "tie_settings", DEFAULT_TIE_SETTINGS)
    has_cache = hasattr(search, "forwards_cache")
    saved_forwards = getattr(search, "forwards_kept", None)
    cache_lock = getattr(search, "_cache_lock", nullcontext())
    settle_fn = getattr(search.counter, "settle", None)
    get_pf = getattr(search, "panel_forwards", None)
    pass_pf = settle_fn is not None and get_pf is not None and getattr(settle_fn, "__func__", None) is CountStep.settle

    def _trim_before_settle(keep_panels, *, keep_selected: bool = True):
        # Restore forwards_kept and drop unneeded PanelForwards before settle() begins so
        # full-K settle exclusions stay within the FORWARDS_KEPT byte budget instead of retaining K + 1 entries.
        if not (has_cache and saved_forwards is not None):
            return
        keep_sets = {tuple(sorted(set(map(tuple, panel)))) for panel in keep_panels}
        if keep_selected:
            keep_sets.add(tuple(sorted(set(map(tuple, search.selected)))))
        with cache_lock:
            search.forwards_kept = saved_forwards
            cache = getattr(search, "forwards_cache", None)
            if cache is not None:
                for stale in [key for key in cache if key not in keep_sets]:
                    cache.pop(stale, None)
            trim_forwards_cache(search, max_entries=int(saved_forwards), default_kept=3)

    def _call_settle(panel, scores, key):
        if pass_pf:
            return settle_fn(panel, scores, key=key, panel_forwards=get_pf)
        return settle_fn(panel, scores, key=key)

    try:
        with ordered_refit_events(search, chosen):
            refits = refit_seeds(search, chosen, {})
            step = search.count_steps
            if len(chosen) > 1:
                # settle() ignores movable slots and depends only on canonical panel multiplicity and per-sample scores;
                # deduplicate, losslessly pre-prune doomed (K+1)-novel-row growth failures, and apply the O(log K)
                # settle endpoint cap independently of --tie-census so census remains strictly observational and
                # worst-case settle cost stays <= O(N * T * K^3 * log K) (F1 / D06-18).
                settle_groups: dict[tuple[PanelKey, bytes], list[int]] = {}
                for idx, (panel, scores, _, _) in enumerate(refits):
                    skey = (tie_rules.panel_key(panel), np.asarray(scores, np.float64).tobytes())
                    settle_groups.setdefault(skey, []).append(idx)
                group_list = list(settle_groups.values())
                rep_items = [
                    (group[0], False)
                    if len(group) == 1
                    else (
                        min(
                            group,
                            key=lambda idx: ties.conv_key(search.selected[chosen[idx]], reverse=tie_settings.reverse),
                        ),
                        True,
                    )
                    for group in group_list
                ]
                lls = [float(refits[rep][2]) for rep, _ in rep_items]
                pkeys = [tie_rules.panel_key(refits[rep][0]) for rep, _ in rep_items]
                n_base = len(search.baseline_scores) if hasattr(search, "baseline_scores") else 0
                slack_ll = SPARSE_RELATIVE * (float(n_base) + abs(float(getattr(search, "likelihood", 0.0))))
                growth_fn = getattr(search.counter, "growth_test", None)
                base_sc = getattr(search, "baseline_scores", None)
                real_settle = getattr(settle_fn, "__func__", None) is CountStep.settle
                pruned_growth_g: set[int] = set()
                eligible_g: list[int] = []
                for gi, (rep, _) in enumerate(rep_items):
                    if not _improves(lls[gi] + slack_ll, search.likelihood):
                        continue
                    if real_settle and growth_fn is not None and base_sc is not None:
                        uniq_p = list(dict.fromkeys(map(tuple, refits[rep][0])))
                        if (
                            len(uniq_p) > len(search.selected)
                            and len(uniq_p) >= 2
                            and bool(np.all(count_geometry.novel_paths(uniq_p)))
                            and not growth_fn(refits[rep][1], base_sc, len(uniq_p), len(search.selected)).passes
                        ):
                            pruned_growth_g.add(gi)
                            continue
                    eligible_g.append(gi)
                # Order eligible endpoints by descending pre-settle LL (an exact upper bound on
                # post-settle LL since settle() only deletes rows; D06-18) and cap at
                # cap = max(6, 4 * ceil(log2(max(2, K)))) plus the full cut tie class up to 2 * cap.
                capped_tail: list[int] = []
                if eligible_g:
                    scale_cap = max([abs(float(search.likelihood))] + [abs(lls[gi]) for gi in eligible_g])
                    q_cap = float(ties.quantum("join_ll", scale_cap))
                    tc_cap = ties.tie_classes(
                        [lls[gi] for gi in eligible_g],
                        q_cap,
                        content=[pkeys[gi] for gi in eligible_g],
                        descending=True,
                        reverse=tie_settings.reverse,
                    )
                    ordered_elig = [eligible_g[int(i)] for i in tc_cap.order]
                    ep_cap = _settle_endpoint_cap(len(search.selected))
                    if len(ordered_elig) <= ep_cap:
                        take = len(ordered_elig)
                    else:
                        take = 0
                        while take < len(ordered_elig) and take < ep_cap:
                            cut_cls = tc_cap.classes[int(tc_cap.order[take])]
                            end = take
                            while end < len(ordered_elig) and tc_cap.classes[int(tc_cap.order[end])] == cut_cls:
                                end += 1
                            if end > 2 * ep_cap:
                                take = 2 * ep_cap
                                break
                            take = end
                    ordered_g = ordered_elig[:take]
                    capped_tail = ordered_elig[take:]
                else:
                    ordered_g = []
                if saved_forwards is not None:
                    settle_batch = max(1, int(saved_forwards))
                    if has_cache and ordered_g:
                        layout = getattr(search, "layout", None)
                        n_samples = int(
                            getattr(search, "samples", getattr(layout, "samples", 0) if layout is not None else 0)
                        )
                        total_bins = int(
                            getattr(search, "total_bins", getattr(layout, "total_bins", 0) if layout is not None else 0)
                        )
                        max_k = max(len(set(map(tuple, refits[rep_items[gi][0]][0]))) for gi in ordered_g)
                        if n_samples > 0 and max_k > 0:
                            full_entry_bytes = (
                                8 * n_samples * total_bins * (max_k + 1) + n_samples * (8 + max_k * (18 + 2 * max_k))
                            )
                            budget = forwards_budget_bytes(search, default_kept=settle_batch)
                            settle_batch = min(settle_batch, max(1, budget // max(1, full_entry_bytes)))
                else:
                    settle_batch = max(1, len(ordered_g))
                best_surviving_ll: float | None = None
                result_by_g: dict[int, Any] = {}
                if not ordered_g:
                    _trim_before_settle(())
                pos = 0
                while pos < len(ordered_g):
                    batch_g: list[int] = []
                    while pos < len(ordered_g) and len(batch_g) < settle_batch:
                        gi = ordered_g[pos]
                        ll_pre = lls[gi]
                        if not _improves(ll_pre + slack_ll, search.likelihood):
                            pos = len(ordered_g)
                            break
                        if best_surviving_ll is not None:
                            scale_b = max(abs(float(search.likelihood)), abs(best_surviving_ll))
                            q_ll = float(ties.quantum("join_ll", scale_b))
                            if ll_pre < best_surviving_ll - (2.0 * q_ll + slack_ll):
                                pos = len(ordered_g)
                                break
                        batch_g.append(gi)
                        pos += 1
                    if not batch_g:
                        break
                    _trim_before_settle((refits[rep_items[gi][0]][0] for gi in batch_g), keep_selected=False)
                    batch_out = search.concurrent(
                        lambda item: _call_settle(
                            tie_rules.sort_panel(refits[item[0]][0]) if item[1] else refits[item[0]][0],
                            refits[item[0]][1],
                            f"c{step}/seed{chosen[item[0]]}",
                        ),
                        [rep_items[gi] for gi in batch_g],
                    )
                    for gi, outcome in zip(batch_g, batch_out, strict=True):
                        result_by_g[gi] = outcome
                        settled_p, settled_sc, _, surv = outcome
                        if surv and len(settled_p) >= len(search.selected):
                            s_ll = float(settled_sc.sum())
                            if _improves(s_ll, search.likelihood):
                                ok_growth = True
                                if len(settled_p) > len(search.selected):
                                    if growth_fn is not None and base_sc is not None:
                                        ok_growth = growth_fn(
                                            settled_sc, base_sc, len(settled_p), len(search.selected)
                                        ).passes
                                if ok_growth and (best_surviving_ll is None or s_ll > best_surviving_ll):
                                    best_surviving_ll = s_ll
                capped_skipped_g: set[int] = set()
                for gi in capped_tail:
                    if best_surviving_ll is not None:
                        scale_b = max(abs(float(search.likelihood)), abs(best_surviving_ll))
                        q_ll = float(ties.quantum("join_ll", scale_b))
                        if lls[gi] < best_surviving_ll - (2.0 * q_ll + slack_ll):
                            continue
                    capped_skipped_g.add(gi)
                settles: list[Any] = [None] * len(chosen)
                for gi, (group, (rep, _)) in enumerate(zip(group_list, rep_items, strict=True)):
                    outcome = result_by_g.get(gi)
                    if outcome is None:
                        if gi in capped_skipped_g:
                            skip_rec = dict(removed_pure=0, decided=None, skipped_settle_cap=True)
                        elif gi in pruned_growth_g:
                            skip_rec = dict(removed_pure=0, decided=None, pruned_by_bound=True, pruned_by_growth_bound=True)
                        else:
                            skip_rec = dict(removed_pure=0, decided=None, pruned_by_bound=True)
                        for idx in group:
                            settles[idx] = (
                                list(refits[idx][0]),
                                np.asarray(refits[idx][1], np.float64).copy(),
                                dict(skip_rec),
                                False,
                            )
                        continue
                    settled, settled_scores, settle_record, survives = outcome
                    for idx in group:
                        if idx == rep:
                            settles[idx] = outcome
                        else:
                            settles[idx] = (
                                list(settled),
                                np.asarray(settled_scores, np.float64).copy(),
                                copy.deepcopy(settle_record),
                                survives,
                            )
            else:
                _trim_before_settle(panel for panel, _, _, _ in refits)
                settles = search.concurrent(
                    lambda item: _call_settle(item[1][0], item[1][1], f"c{step}/seed{item[0]}"),
                    list(zip(chosen, refits, strict=False)),
                )
    finally:
        if has_cache and saved_forwards is not None:
            with cache_lock:
                search.forwards_kept = saved_forwards
                trim_forwards_cache(search, max_entries=int(saved_forwards), default_kept=3)
    candidates = []
    for seed, (_, _, _, used), (settled, settled_scores, settle_record, survives) in zip(
        chosen, refits, settles, strict=False
    ):
        count["seed_refits"] += 1
        settled_ll = float(settled_scores.sum())
        decided = settle_record.get("decided")
        seed_record = dict(
            kind="seed_birth",
            seed=seed,
            refit_passes=len(used),
            refit=used,
            settled_size=len(settled),
            survives=bool(survives),
            likelihood_change=settled_ll - search.likelihood,
            ambiguous=bool(decided.get("ambiguous")) if isinstance(decided, dict) else False,
            settle=settle_record,
        )
        if survives and len(settled) > len(search.selected) and _improves(settled_ll, search.likelihood):
            # A seed route that ends with more paths than the incumbent is a birth: it must pay the path code and
            # start terms of every added path against the incumbent (settle tested it only against its own deletions).
            against = search.counter.growth_test(
                settled_scores, search.baseline_scores, len(settled), len(search.selected)
            )
            seed_record["incumbent_test"] = _test_record(against)
            survives = against.passes
            seed_record["survives"] = bool(survives)
        if any(isinstance(entry, Mapping) and entry.get("survivor_cap_reached") for entry in used):
            seed_record["survivor_cap_reached"] = True
        if any(isinstance(entry, Mapping) and entry.get("refit_limit_reached") for entry in used):
            seed_record["refit_limit_reached"] = True
        search.events.append(dict(stage="count_seed", **seed_record))
        if survives and len(settled) >= len(search.selected) and _improves(settled_ll, search.likelihood):
            candidates.append((settled_ll, settled, settled_scores, seed_record, "seed"))
    if not candidates:
        return None, candidates
    # Deduplicate by canonical panel before tie-class selection so multiple seeds settling
    # to the identical panel do not record spurious assembly.join_seed(.symmetric) ties.
    by_panel: dict[PanelKey, Any] = {}
    for candidate in candidates:
        pkey = tie_rules.panel_key(candidate[1])
        prev = by_panel.get(pkey)
        if prev is None or candidate[0] > prev[0]:
            by_panel[pkey] = candidate
    distinct_candidates = list(by_panel.values())
    # The best surviving refit: tie classes of its log likelihood, the settled panel's
    # content inside a class.
    best = search.class_winner(
        "assembly.join_seed",
        distinct_candidates,
        lambda item: item[0],
        lambda item: tie_rules.panel_key(item[1]),
        census_key=f"c{step}/seed",
        link=lambda item: search.panel_link(item[1]),
        panel=lambda item: item[1],
    )
    return best, candidates


def _commit_count_move(search: SearchState, best, candidates) -> bool:
    """Apply an accepted birth or seed-swap panel change, guarding count-state revisits and born tags."""
    count = search.count
    new_ll, new_panel, new_scores, new_record, source = best
    if tie_rules.panel_key(new_panel) in search.count_states:
        # The step would return to a panel this search already held after a count change: a count
        # cycle (births, deaths and seed swaps chasing each other). Births and seed swaps stop; the panel stays.
        search.births_frozen = True
        count["state_revisits"] += 1
        search.events.append(dict(stage="count_revisit", source=source, panel_size=len(new_panel)))
        return False
    if source == "seed":
        # Equivalent settled endpoints can have different unresolved source histories.
        # Keep every accepted witness of this exact panel: selecting one seed's
        # diagnostic record must not select which ambiguity reaches release.
        selected_key = tie_rules.panel_key(new_panel)
        accepted_seeds = sorted(
            {candidate[3]["seed"] for candidate in candidates if tie_rules.panel_key(candidate[1]) == selected_key},
            key=lambda seed: (search.selected[seed], seed),
        )
        # Seed histories arrive concurrently; release them in founder-path content order.
        search.release_families.extend(
            family
            for seed in accepted_seeds
            for family in search.seed_families.get(f"c{search.count_steps}/seed{seed}", ())
        )
    is_birth = len(new_panel) > len(search.selected)
    if is_birth:
        count["decisions"] += 1
        count["births"] += 1
        count["seed_births" if source == "seed" else "pool_births"] += 1
        count["ambiguous"] += bool(new_record.get("ambiguous"))
    else:
        count["seed_swaps"] += 1
    _update_born_tags(search.born, search.selected, new_panel, is_birth=is_birth)
    search.set_panel(new_panel, new_scores, new_ll)
    sel_key = tie_rules.panel_key(search.selected)
    if sel_key not in search.count_states:
        search.count_states.add(sel_key)
        note_add = getattr(search, "_note_state_add", None)
        if note_add is not None:
            note_add("count_states", sel_key)
    if len(search.selected) != search.sizes[-1]:
        search.sizes.append(len(search.selected))
    return True


def count_step(search: SearchState, forwards, pool=None, seeds=False) -> bool:

    search.count_steps += 1
    return count_decision(search, forwards, pool, seeds)


def seed_step(search: SearchState) -> bool:
    """Duplicate-seed refit step at a certified stall whose prior birth pass observed trap indicators."""
    if _check_count_backstop(search):
        return False
    search.count_steps += 1
    best, candidates = _run_seed_births(search)
    if best is None:
        return False
    return _commit_count_move(search, best, candidates)


def count_decision(search: SearchState, forwards, pool, seeds) -> bool:
    """One count decision; True if the panel changed. pool None: deaths, then births from the
    current pool, then (seeds=True, at a certified panel) duplicate-seed births; otherwise
    births by the given (saturation) paths only."""
    count = search.count
    if pool is None:
        if deaths(search, forwards):
            return True
        pool_paths = search.candidates
    else:
        pool_paths = pool
    if _check_count_backstop(search):
        return False
    record, larger_panel, values, trap_count = search.counter.birth(
        search.selected, pool_paths, forwards, search.baseline_scores, key=f"c{search.count_steps}"
    )
    count["trap_indicators"] = max(count["trap_indicators"], record["trap_indicators"])
    count["traps_confirmed"] += record["traps_confirmed"]
    best = None if larger_panel is None else (float(values.sum()), larger_panel, values, record, "pool")
    candidates = []
    if seeds and best is None and trap_count:
        best, candidates = _run_seed_births(search)
    search.events.append(dict(stage="count_birth", **record))
    if best is None:
        return False
    return _commit_count_move(search, best, candidates)


def note_count_state(search: SearchState, source):
    """Record the panel held after a death; a death returning to a panel this search already held after
    a count change stands but stops births and seed swaps (a count cycle)."""
    key = tie_rules.panel_key(search.selected)
    if key in search.count_states and not search.births_frozen:
        search.births_frozen = True
        search.count["state_revisits"] += 1
        search.events.append(dict(stage="count_revisit", source=source, panel_size=len(search.selected)))
    if key not in search.count_states:
        search.count_states.add(key)
        note_add = getattr(search, "_note_state_add", None)
        if note_add is not None:
            note_add("count_states", key)


def final_census(search: SearchState, forwards) -> int:
    """Final paths that would fail their own death test (reported; nothing changes)."""
    selected = search.selected
    k = len(selected)
    if k < 2:
        return 0
    failing = 0
    removal = forwards.removal_scores()
    fw = forwards if hasattr(forwards, "birth_values") else None
    for founder in range(k):
        rest = [path for i, path in enumerate(selected) if i != founder]
        cover = count_geometry.covered_rows(np.asarray(rest, dtype=np.int64))
        if not count_geometry.has_novelty(selected[founder], cover):
            failing += 1
            continue
        decision, _, _ = search.counter.shadow_decision(
            selected, rest, founder, search.baseline_scores, removal[:, founder], "deletion", None, forwards=fw
        )
        failing += not decision.accept_larger
    return failing


__all__ = [
    "BIRTH_MEMO_BYTES",
    "PendingDecision",
    "JoinFounderGate",
    "CountStep",
    "record_count_family",
    "apply_same_count",
    "refit_seeds",
    "deaths",
    "count_step",
    "seed_step",
    "count_decision",
    "note_count_state",
    "final_census",
]
