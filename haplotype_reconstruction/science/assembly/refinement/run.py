"""Refine one component through count choice and optional fixed-K polish.

Inputs and capabilities are supplied by the stage;
no files, runtime configuration, clocks or live resource admission occur here.
"""

from __future__ import annotations

import os
import threading
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from haplotype_reconstruction.contracts.assembly import ComponentRefinement, LevelSummary
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import CountCall, CountStepDecision, FounderComponent, PreparedPanel
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.ties import TieCensus

from .. import orders as tie_rules
from ..count_rule import criterion as count_criterion
from ..count_rule import geometry as count_geometry
from ..count_rule.founder_gate import founder_gate
from ..count_rule.parameters import CountRuleParameters
from .capabilities import ComponentWorkspaceView, RefinementExecution, RefinementRecords
from .costs import component_store_bytes
from .count import _terminal_family, count_pass, resolve_branch_status
from .fit import SweepEngine
from .parameters import RefinementParameters
from .reductions import panel_objective
from .work_limit import WindowWorkLimit

if TYPE_CHECKING:
    from haplotype_reconstruction.contracts.assembly import WindowDomain

MacroContext = tuple[list[tuple[int, int]], list[NDArray[np.int64]]]


@dataclass(frozen=True)
class RefinementSettings:
    config: RefinementParameters
    min_sites_per_bin: int
    count_rule: CountRuleParameters
    level: int = 0
    genetic_map: ChromosomeGeneticMap | None = None
    reverse: bool = False
    census: Callable[[TieCensus], None] | None = field(
        default=None, repr=False, compare=False, metadata={"stored": False}
    )
    search_alleles_reversed: bool = False
    # The component's evidence carries the read-sharing correction (AssemblyEvidence.corrected): the path strength of
    # the proposal surrogate's penalty (science.assembly.parameters.path_strength).
    corrected: bool = False
    # True on intermediate L1 components that feed L2: preserves a panel whose every row clears the self-gate against
    # its own siblings (X+ \ {r}), preventing short-span IBD-chimera compression in refit Y from irreversibly dropping
    # a true founder before L2 sees the wider span.
    preserve_self_gate: bool = False


def _tie_record(counter):
    return {
        entry.kind: {name: getattr(entry, name) for name in ("decisions", "inside_tie", "wide", "boundary")}
        for entry in counter.record().entries
    }


def bin_floor(level: int, prepared, config: RefinementParameters) -> int:
    """Legacy integer surrogate-bin record field for level summaries and derivations.

    Under H10 Morgan block sub-binning each prepared block determines its own sub-bin count
    from its genetic span (<= surrogate_one_bin_morgans -> 1, else up to surrogate_max_bins_per_block),
    independent of site count or hierarchy level. Returns 1 as the nominal floor.
    """
    del level, prepared, config
    return 1


_MACRO_CONTEXT_CACHE_MAX = 8
_MACRO_CONTEXT_CACHE_BYTES = 64 << 20
_MACRO_CONTEXT_CACHE: OrderedDict[int, tuple[tuple[Any, ...], list[int], list[Any], int, int]] = OrderedDict()
_MACRO_CONTEXT_USED = 0
_MACRO_CONTEXT_LOCK = threading.Lock()


def clear_macro_context_cache() -> None:
    """Release all cached ``l1_context`` tuple indices and their strong references."""
    global _MACRO_CONTEXT_USED
    with _MACRO_CONTEXT_LOCK:
        _MACRO_CONTEXT_CACHE.clear()
        _MACRO_CONTEXT_USED = 0


def _reset_macro_context_after_fork() -> None:
    """Reset the cache and lock in a forked child so a lock held in the parent cannot deadlock."""
    global _MACRO_CONTEXT_LOCK, _MACRO_CONTEXT_CACHE, _MACRO_CONTEXT_USED
    _MACRO_CONTEXT_LOCK = threading.Lock()
    _MACRO_CONTEXT_CACHE = OrderedDict()
    _MACRO_CONTEXT_USED = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_macro_context_after_fork)


def _macro_context_index(l1_context: tuple[Any, ...]) -> tuple[list[int], list[Any], int]:
    """Return cached ``(starts, items, max_back)`` for an immutable ``l1_context`` tuple (GC-reuse-safe)."""
    global _MACRO_CONTEXT_USED
    key = id(l1_context)
    with _MACRO_CONTEXT_LOCK:
        cached = _MACRO_CONTEXT_CACHE.get(key)
        if cached is not None and cached[0] is l1_context:
            _MACRO_CONTEXT_CACHE.move_to_end(key)
            return cached[1], cached[2], cached[3]
    # Stable sort preserves original l1_context order within identical (start, stop) spans.
    items = sorted(l1_context, key=lambda ctx: (ctx.start, ctx.stop))
    starts = [ctx.start for ctx in items]
    max_back = max((ctx.start - ctx.stop for ctx in items if ctx.start > ctx.stop), default=0)
    nbytes = sum(int(getattr(ctx.rows, "nbytes", 0)) for ctx in l1_context) + 16 * len(l1_context)
    if nbytes <= _MACRO_CONTEXT_CACHE_BYTES:
        with _MACRO_CONTEXT_LOCK:
            prev = _MACRO_CONTEXT_CACHE.pop(key, None)
            if prev is not None:
                _MACRO_CONTEXT_USED -= prev[4]
            # Holding a strong ref to the immutable tuple prevents id() recycling while cached.
            _MACRO_CONTEXT_CACHE[key] = (l1_context, starts, items, max_back, nbytes)
            _MACRO_CONTEXT_USED += nbytes
            while _MACRO_CONTEXT_CACHE and (
                len(_MACRO_CONTEXT_CACHE) > _MACRO_CONTEXT_CACHE_MAX or _MACRO_CONTEXT_USED > _MACRO_CONTEXT_CACHE_BYTES
            ):
                _, evicted = _MACRO_CONTEXT_CACHE.popitem(last=False)
                _MACRO_CONTEXT_USED -= evicted[4]
    return starts, items, max_back


def macro_context(component, l1_context):
    """(groups, paths) of the component's L1 spans, or None: groups[u] = (first, end) component-local
    blocks of L1 span u (only fully contained spans; uncovered edges are allowed); paths[u] = the distinct L1 row
    paths on that span (stable order: refined L1 paths first). None at level 1 or when every span is one block.

    Pass an immutable ``tuple`` when querying many components against one shared context so the sorted
    start-index cache serves each lookup in ``O(log |l1| + k)`` via ``bisect``. Mutable sequences (e.g.
    ``list``, such as per-component pre-bucketed slices) are scanned linearly in ``O(|l1|)`` so in-place
    mutations are never masked by stale cache entries.
    """
    if l1_context is None:
        return None
    if isinstance(l1_context, tuple):
        if not l1_context:
            return None
        starts, items, max_back = _macro_context_index(l1_context)
        lo = bisect_left(starts, component.start)
        hi = bisect_right(starts, component.stop if max_back == 0 else component.stop + max_back)
        candidates = items[lo:hi]
    else:
        candidates = l1_context
    by_span = {}
    for context in candidates:
        if context.start < component.start or context.stop > component.stop:
            continue
        rows = by_span.setdefault((context.start - component.start, context.stop - component.start), {})
        for row in np.asarray(context.rows, np.int64):
            rows.setdefault(tuple(row.tolist()), row)
    groups = sorted(by_span)
    if not groups or all(end - start == 1 for start, end in groups):
        return None
    valid_groups = [group for group in groups if group[0] < group[1]]
    if len(valid_groups) >= 2:
        reach = valid_groups[0][1]
        for next_group in valid_groups[1:]:
            if reach < next_group[0]:
                raise InvariantError(
                    f"macro_context L1 groups have an interior gap before {next_group} (covered up to {reach})"
                )
            if next_group[1] > reach:
                reach = next_group[1]
    return groups, [np.asarray(list(by_span[group].values()), np.int64) for group in groups]


def _final_alternatives(result) -> tuple:
    """Current final-F alternatives only, never the union of historical decisions."""
    return tuple(tuple(family["panels"]) for family in result.live_alternatives)


def _release_alternatives(result, component, level):
    """Biological families and nonwithholding count-verification metadata for release."""
    return tuple(
        dict(family, start=int(component.start), stop=int(component.stop), source_level=int(level))
        for family in (*result.live_alternatives, *result.unresolved_alternatives, *result.count_unverified)
    )


def _refinement_inputs(component, incoming):
    """Whole-span terminal families can be compared on this workspace's common mask.

    A partial-span source or an uncontinued source has no justified full panel
    correspondence. Keep it explicitly unresolved while refining the representative.
    """
    nominal = tie_rules.panel_key(component.rows)
    panels = {nominal}
    retained = []
    for family in incoming:
        exact = int(family["start"]) == component.start and int(family["stop"]) == component.stop
        family_panels = {tie_rules.panel_key(np.asarray(panel)) for panel in family["panels"]}
        if exact and not family.get("unresolved_search", False) and nominal in family_panels:
            panels.update(family_panels)
        elif family.get("unresolved_search", False):
            retained.append(family)
        else:
            reason = "unresolved_component_correspondence" if exact else "unresolved_refinement_continuation"
            retained.append(dict(family, source_reason=family.get("reason"), reason=reason, unresolved_search=True))
    return tuple(sorted(panels)), tuple(retained)


def _warm_start_alternative(engine, P0, Q0, Pi, budget):
    """Transfer disjoint polished edits from P0 -> Q0 onto alternative Pi when unambiguous and non-degrading.

    Avoids re-discovering 8+ sweeps of distant chromosome-wide polish edits on 2^m Cartesian alternatives
    (A20-05): every untouched window hits WindowStore and PolishShare immediately on sweep 0 while windows
    overlapping Pi's differing loci still run full exact polish verification.
    """
    if np.array_equal(Q0, P0) or P0.shape != Pi.shape or Q0.shape != P0.shape:
        return Pi
    diff_i = np.any(Pi != P0, axis=0)
    changed_0 = np.any(Q0 != P0, axis=0)
    if not np.any(changed_0) or np.any(diff_i & changed_0):
        return Pi
    unchanged = ~diff_i
    if not np.any(unchanged):
        return Pi
    k = len(P0)
    p0_keys = [P0[r, unchanged].tobytes() for r in range(k)]
    pi_keys = [Pi[r, unchanged].tobytes() for r in range(k)]
    if len(set(p0_keys)) != k or set(p0_keys) != set(pi_keys):
        return Pi
    p0_index = {key: r for r, key in enumerate(p0_keys)}
    Qi = Pi.copy()
    for r_i, key in enumerate(pi_keys):
        Qi[r_i, changed_0] = Q0[p0_index[key], changed_0]
    Qi, _ = tie_rules.canonical_rows(Qi)
    Qi = np.ascontiguousarray(Qi, np.int64)
    if np.array_equal(Qi, Pi):
        return Pi
    f_before = panel_objective(engine.per_sample(Pi, budget))
    f_warm = panel_objective(engine.per_sample(Qi, budget))
    if f_warm >= f_before:
        return Qi
    return Pi


def _polish(engine, result, budget, *, concurrent: bool = True):
    """The polish refit (RefinementParameters.polish) of the count pass's decided
    panel and of its same-K equal-F alternatives (converge(polish=True): beam escapes and bridges at
    every ordinary fixed point). The best polished fit (tie classes of F, content order) and its
    equal-F family follow the count pass's own terminal rule (count._terminal_family). K is never
    changed. Returns (the CountPass with the polished panel, the polish fits appended to its fits; the polish
    record: the count pass's final fit and F, the polished F and gain, the polish fits' labels). The count pass's
    decisions and bands were taken on the pre-polish panel and are not re-evaluated (count_reevaluated False).

    Alternatives are not always polished as they stand: when the decided panel's polish changed it, its edits
    are first copied onto an alternative under the conditions of _warm_start_alternative, and with two or more
    alternatives under ``concurrent`` the most different one is polished alone before the others
    (docs/methods/refinement.md#rc19)."""
    panels = [np.asarray(result.rows, np.int64)]
    seen = {tie_rules.panel_key(panels[0])}
    for family in result.live_alternatives:
        for panel in family["panels"]:
            key = tie_rules.panel_key(np.asarray(panel))
            if key not in seen:
                seen.add(key)
                panels.append(np.asarray(panel, np.int64))
    labels = ["polish" if i == 0 else f"polish.alt{i}" for i in range(len(panels))]
    if len(panels) < 2:
        fits = [engine.converge(panels[0], labels[0], budget, polish=True)]
    else:
        # Polish the decided panel first on the whole budget, then transfer disjoint non-degrading
        # edits onto alternatives identically for both concurrent=False and concurrent=True before
        # binding the remaining fit ordinals to the exact panels passed into engine.converge.
        fits = [None] * len(panels)
        ord0 = engine.bind_fits(1, [(labels[0], panels[0], "polish")])[0]
        fits[0] = engine.converge(panels[0], labels[0], budget, polish=True, ordinal=ord0)
        warm_panels = list(panels)
        warm_panels[0] = fits[0].rows
        if not np.array_equal(fits[0].rows, panels[0]):
            for i in range(1, len(panels)):
                warm_panels[i] = _warm_start_alternative(engine, panels[0], fits[0].rows, panels[i], budget)
        rest_ordinals = engine.bind_fits(
            len(panels) - 1,
            [(labels[i], warm_panels[i], "polish") for i in range(1, len(panels))],
        )
        ordinals = (ord0, *rest_ordinals)
        if not concurrent:
            # Strict ordinal order so WindowWorkState records the deterministic sequential stop prefix.
            for i in range(1, len(panels)):
                fits[i] = engine.converge(warm_panels[i], labels[i], budget, polish=True, ordinal=ordinals[i])
        else:
            rest = list(range(1, len(panels)))
            if len(rest) >= 2:
                # Out-of-order farthest priming and concurrent fanout break sequential ordinal order: mark
                # speculative so a WindowWorkLimit triggers refine_component's deterministic sequential retry.
                engine.speculative = True
                # Prime the opposite side of multi-locus parent-join alternatives on the full budget
                # before fanning out the remaining alternatives concurrently, so PolishShare holds both
                # states of every differing locus and eliminates concurrent beam re-solves.
                base_cols = [frozenset(int(v) for v in warm_panels[0][:, b]) for b in range(warm_panels[0].shape[1])]
                farthest = max(
                    rest,
                    key=lambda i: (
                        sum(
                            frozenset(int(v) for v in warm_panels[i][:, b]) != base_cols[b]
                            for b in range(warm_panels[0].shape[1])
                        ),
                        int(np.count_nonzero(warm_panels[i] != warm_panels[0])),
                        -i,
                    ),
                )
                fits[farthest] = engine.converge(
                    warm_panels[farthest], labels[farthest], budget, polish=True, ordinal=ordinals[farthest]
                )
                rest = [i for i in rest if i != farthest]
            if len(rest) == 1:
                i = rest[0]
                fits[i] = engine.converge(warm_panels[i], labels[i], budget, polish=True, ordinal=ordinals[i])
            elif rest:
                engine.speculative = True
                failures: list[BaseException] = []

                def _run_polish_child(child, idx):
                    try:
                        return engine.converge(
                            warm_panels[idx], labels[idx], child, polish=True, ordinal=ordinals[idx]
                        )
                    except BaseException as error:
                        failures.append(error)
                        engine.windows.work.abort()
                        raise

                try:
                    for pos, fit in budget.concurrent(
                        [lambda child, idx=i: _run_polish_child(child, idx) for i in rest],
                        label="founder_refinement polish",
                    ):
                        fits[rest[pos]] = fit
                except WindowWorkLimit:
                    non_limit = [e for e in failures if not isinstance(e, WindowWorkLimit)]
                    if non_limit:
                        raise non_limit[0] from None
                    if failures:
                        raise failures[0] from None
                    raise
    values = [float(fit.summary.F) for fit in fits]
    contents = [tie_rules.panel_key(fit.rows) for fit in fits]
    classes = ties.fixed_policy(
        "assembly.refine.polish", tie_rules.quantum("refine_F", max(abs(v) for v in values)), reverse=engine.reverse
    ).classes(values, content=contents, descending=True)
    final = fits[classes.winner]
    chosen, scores, live = _terminal_family(engine, fits, final, engine.per_sample(final.rows, budget), budget)
    recorded = (*result.fits, *(fit.summary for fit in fits))
    unchanged = (
        tie_rules.panel_key(chosen.rows) == tie_rules.panel_key(result.rows) and live == result.live_alternatives
    )
    record = dict(
        from_fit=result.final_fit,
        F_before=float(result.F),
        F_after=float(result.F if unchanged else panel_objective(scores)),
        gain=0.0 if unchanged else panel_objective(scores) - float(result.F),
        changed=not unchanged,
        fits=tuple(fit.summary.label for fit in fits),
        starts=len(panels),
        count_reevaluated=False,
    )
    has_status = hasattr(result, "branch_status")
    branch_status = result.branch_status if has_status else None
    if has_status:
        prior_status = result.branch_status
        unresolved = getattr(result, "unresolved_alternatives", ())
        branch_status = resolve_branch_status(
            live_alternatives=live,
            unresolved_alternatives=unresolved,
            overflow=(prior_status == "unresolved_budget"),
            unresolved_continuation=(prior_status == "unresolved_count_continuation"),
            ambiguous_k=(prior_status == "ambiguous_k"),
            branched=(prior_status != "none"),
        )
    if unchanged and (not has_status or branch_status == result.branch_status):
        return replace(result, fits=recorded), record
    updates = dict(
        rows=chosen.rows,
        scores=scores,
        F=panel_objective(scores),
        fits=recorded,
        final_fit=chosen.summary.label,
        weak_junctions=chosen.weak_junctions,
        live_alternatives=live,
    )
    if has_status:
        updates["branch_status"] = branch_status
    return replace(result, **updates), record


def _attempt(engine, geometry, start_rows, cost, settings, budget, seed_key, counter, alternative_starts, **options):
    """One attempt at the component: its count pass, then its polish. Returns dict(stopped, count_stop: the
    count pass's window-work stop record or None, result, polish record, polish_stop: the polish's stop record
    or None). options: count_pass's (concurrent, gate, preserve_self_gate)."""
    try:
        result = count_pass(
            engine,
            geometry,
            start_rows,
            cost,
            settings.count_rule,
            budget,
            seed_key,
            counter=counter,
            alternative_starts=alternative_starts,
            record_hidden_failures=False,
            **options,
        )
    except WindowWorkLimit:
        if engine.speculative:
            return dict(stopped=True, count_stop=None, result=None, polish=None, polish_stop=None)
        return dict(
            stopped=True, count_stop=engine.windows.work.stop_record(), result=None, polish=None, polish_stop=None
        )
    polish: dict[str, Any] = dict(status="off")
    stop = None
    if engine.polish_enabled:
        try:
            result, record = _polish(engine, result, budget, concurrent=bool(options.get("concurrent", True)))
            polish = dict(status="done", **record)
        except WindowWorkLimit:
            # The component's window-work account ran out during the polish: the count pass's complete,
            # decided panel stands unpolished (declared policy: the polish is a separate stage after the count
            # pass, whose decisions never depend on it; RefinementParameters.window_work_coefficient).
            if not engine.speculative:
                stop = engine.windows.work.stop_record()
            polish = dict(
                status="window_work_bound", from_fit=result.final_fit, F_before=float(result.F), count_reevaluated=False
            )
    return dict(
        stopped=polish["status"] == "window_work_bound", count_stop=None, result=result, polish=polish, polish_stop=stop
    )


class _AttemptRecords:
    """A component's fit-record scope seen by one attempt (RefinementRecords).

    It lists every record the attempt saves (shared by its scoped views). hiding() returns the view of a
    sequential rerun: the records this attempt saved are neither read (the rerun computes them, as the
    sequential driver would have) nor saved again (identical content is already stored); records from an
    earlier process are read as usual."""

    def __init__(self, inner, scope="", saved=None, hidden=frozenset(), lock=None):
        self.inner, self.scope = inner, scope
        self.saved = set() if saved is None else saved
        self.hidden = hidden
        self._lock = threading.Lock() if lock is None else lock

    def load(self, name):
        return None if (self.scope, name) in self.hidden else self.inner.load(name)

    def save(self, name, payload):
        if (self.scope, name) in self.hidden:
            return None
        with self._lock:
            self.saved.add((self.scope, name))
        return self.inner.save(name, payload)

    def scoped(self, sub, *, nthreads=None):
        return _AttemptRecords(
            self.inner.scoped(sub, nthreads=nthreads), f"{self.scope}/{sub}", self.saved, self.hidden, self._lock
        )

    def hiding(self):
        with self._lock:
            snapshot = frozenset(self.saved)
        return _AttemptRecords(self.inner, self.scope, set(), snapshot)


def _count_call(refinement: ComponentRefinement) -> CountCall:
    """The component's count call (painting/founder_counts.csv) from its refinement."""
    if refinement.reason is not None:
        return CountCall(
            founders=None,
            founders_before=None,
            ambiguous=False,
            decisions=(),
            reason=refinement.reason,
        )
    return CountCall(
        founders=refinement.founders,
        founders_before=refinement.founders_before,
        ambiguous=refinement.ambiguous,
        decisions=tuple(
            CountStepDecision(
                kind=d.kind,
                founders=d.founders,
                accept_larger=d.accept_larger,
                skipped_by_bound=d.skipped_by_bound,
                margin=d.margin,
                band=d.band,
                ambiguous=d.ambiguous,
            )
            for d in refinement.decisions
        ),
        reason=None,
    )


def refine_component(
    number: int,
    component: FounderComponent,
    panels: Sequence[PreparedPanel],
    context: MacroContext | None,
    settings: RefinementSettings,
    budget: RefinementExecution,
    fit_records: RefinementRecords | None,
    incoming: Sequence[Mapping[str, Any]] = (),
    *,
    workspace: ComponentWorkspaceView | None,
) -> tuple[FounderComponent, ComponentRefinement]:
    """Refine one component (the converged fit of its incoming panel and its count pass).

    panels: its prepared panels; workspace supplies its float32 (S, L_c, 3) evidence; context: its L1
    context (macro_context); fit_records: its fit-state scope or None. Returns (refined
    FounderComponent with its count call, ComponentRefinement). The refined founders are in
    canonical order (rows sorted lexicographically)."""
    start_rows = np.asarray(component.rows, np.int64)
    founders, blocks = start_rows.shape
    if blocks < 2 or founders < 2:
        refinement = ComponentRefinement(
            component=int(number),
            start=int(component.start),
            stop=int(component.stop),
            changed=False,
            reason="single_block_or_founder",
            founders_before=int(founders),
            founders=int(founders),
            release_alternatives=tuple(incoming),
            input_alternatives=tuple(incoming),
        )
        return replace(component, count_call=_count_call(refinement)), refinement
    # Tie-class decisions of the component (fits and count pass) and its valley-census prefix.
    counter = tie_rules.SharedCounter()
    census_prefix = f"L{settings.level}/{int(component.start)}-{int(component.stop)}/K{int(founders)}"
    # The component's set-up kernels run on its whole share (also in a pool worker).
    with budget.scope(max(1, int(budget.threads()))):
        engine = SweepEngine(
            cast(ComponentWorkspaceView, workspace),
            context,
            settings.config,
            fit_records,
            f"component{number}",
            counter=counter,
            census_prefix=census_prefix,
            census=settings.census,
            source_start=component.start,
            reverse=settings.reverse,
        )
    geometry = count_geometry.RowGeometry.from_panels(panels, reverse=settings.reverse)
    # The founder path code of the component's span over its prepared rows (count_criterion.founder_code); each
    # count decision reads its K terms (FounderCode.at). S (the count tests' sample count) is the component's
    # informative samples: founder-excluded (uniform) samples and samples without evidence at a complete site score
    # exactly 0 for every panel.
    cost = count_criterion.founder_code([panel.inference.shape[0] for panel in panels])
    # The count rule's founder gate of the component's prepared panels on its evidence (count_rule.founder_gate; None
    # without a map: the path-code test alone).
    view = cast(ComponentWorkspaceView, workspace)
    gate = founder_gate(
        panels,
        settings.genetic_map,
        view.evidence,
        np.arange(int(view.offsets[-1]), dtype=np.int64),
        reset_rate=settings.config.reset_rate,
        map_probability_floor=settings.config.map_probability_floor,
        leaves=view.gate_leaves,
    )
    # Deterministic bootstrap streams per component and decision: the span's content key and sizes, never its
    # coordinates, so a chromosome read from its other end draws the same resamples.
    seed_key = [geometry.stream_key(), int(blocks), int(founders)]
    alternative_starts, retained = _refinement_inputs(component, incoming)
    window_bytes, polish_bytes = component_store_bytes(
        len(engine.windows.templates), max(len(panel) for panel in (start_rows, *alternative_starts))
    )
    with engine.component_store(window_bytes, polish_bytes):
        # Count histories run concurrently. A window-work stop's record names fit ordinals in the sequential
        # driver order, which interleaved histories do not keep: a stop after any concurrent history reruns the
        # component sequentially from a fresh account, ledger and tie counter (records this attempt saved are
        # neither read nor saved again; the stores keep their exact results), so the outcome and its stop record
        # are the sequential driver's. Diagnostic tie-census events of the abandoned attempt are discarded.
        sink, events = settings.census, []
        records = None if fit_records is None else _AttemptRecords(fit_records)
        engine.records = engine._base_records = records
        engine.census = None if sink is None else events.append
        engine.speculative = False
        attempt = _attempt(
            engine,
            geometry,
            start_rows,
            cost,
            settings,
            budget,
            seed_key,
            counter,
            alternative_starts,
            gate=gate,
            preserve_self_gate=settings.preserve_self_gate,
        )
        if attempt["stopped"] and engine.speculative:
            counter = tie_rules.SharedCounter()
            engine.restart(counter, None if records is None else records.hiding())
            engine.census = sink
            attempt = _attempt(
                engine,
                geometry,
                start_rows,
                cost,
                settings,
                budget,
                seed_key,
                counter,
                alternative_starts,
                concurrent=False,
                gate=gate,
                preserve_self_gate=settings.preserve_self_gate,
            )
        elif sink is not None:
            for event in events:
                sink(event)
    if attempt["count_stop"] is not None:
        # No interrupted direction, count fit or replay may enter a
        # scientific comparison. Preserve the complete original component/families.
        stop = attempt["count_stop"]
        domains: tuple[WindowDomain, ...] | tuple[dict[str, Any], ...]
        domains, work = (stop.domain,), stop.work
        domains = tuple(asdict(cast("WindowDomain", domain)) for domain in domains)
        work = asdict(work)
        family = dict(
            start=int(component.start),
            stop=int(component.stop),
            source_level=int(settings.level),
            source_decision="component_refinement",
            reason="window_work_bound",
            status="unperformed_window_search",
            unresolved_search=True,
            panels=(),
            window_domains=domains,
            window_domains_scope="observed work-limit witnesses; remaining component search unperformed",
            domain_basis="unevaluated single-focal search domains; not biological alternatives",
        )
        refinement = ComponentRefinement(
            component=int(number),
            start=int(component.start),
            stop=int(component.stop),
            changed=False,
            reason="window_work_bound",
            window_stop=stop,
            founders_before=int(founders),
            founders=int(founders),
            bin_size=int(cast(ComponentWorkspaceView, workspace).bin_size),
            coarse_units=engine.windows.coarse_units,
            path_code=cost.path,
            branch_evaluations=0,
            branch_status="window_work_bound",
            input_alternatives=tuple(incoming),
            release_alternatives=(*incoming, family),
            work_counters=dict(engine._work_counters, selected_count_decisions=0, selected_fits=0, **work),
        )
        return replace(component, count_call=_count_call(refinement)), refinement
    result, polish, stop = attempt["result"], attempt["polish"], attempt["polish_stop"]
    rows, _ = tie_rules.canonical_rows(np.asarray(result.rows, np.int64))
    same_shape = rows.shape == start_rows.shape
    refinement = ComponentRefinement(
        component=int(number),
        start=int(component.start),
        stop=int(component.stop),
        changed=not (same_shape and np.array_equal(rows, start_rows)),
        reason=None,
        founders_before=int(founders),
        founders=int(len(rows)),
        F0=float(cast(float, result.input_F0)),
        F=float(result.F),
        changed_local_rows=int(np.count_nonzero(rows != start_rows)) if same_shape else None,
        bin_size=int(cast(ComponentWorkspaceView, workspace).bin_size),
        coarse_units=engine.windows.coarse_units,
        path_code=cost.path,
        decisions=result.decisions,
        fits=result.fits,
        ambiguous=result.ambiguous,
        final_fit=result.final_fit,
        weak_label_junctions=result.weak_junctions,
        tie_events=_tie_record(counter),
        alternatives=_final_alternatives(result),
        release_alternatives=(*retained, *_release_alternatives(result, component, settings.level)),
        input_alternatives=tuple(incoming),
        branch_evaluations=result.branch_evaluations,
        branch_reused_fits=result.branch_reused_fits,
        branch_status=result.branch_status,
        selected_branch=result.selected_branch,
        count_continuations=result.count_continuations,
        count_branch_evaluations=result.count_branch_evaluations,
        branch_replays=result.branch_replays,
        polish=polish,
        window_stop=stop,
        work_counters=dict(
            selected_count_decisions=len(result.decisions), selected_fits=len(result.fits), **engine._work_counters
        ),
    )
    refined = replace(component, rows=np.ascontiguousarray(rows, np.int32), count_call=_count_call(refinement))
    return refined, refinement


def summarise(level, min_sites_per_bin, refinements, elapsed_seconds) -> LevelSummary:
    """The level census from its components' refinements."""
    # All components of this level have completed; release strong references to l1_context tuples (T2-64).
    clear_macro_context_cache()
    fits = nonconverged = 0
    without_sequence = sequence_rejected = weak = fallbacks = 0
    hidden: int | None = None
    unevaluated = False
    sweeps, frontiers, ambiguous = [], [], []
    for item in refinements:
        for fit in item.fits:
            fits += 1
            nonconverged += int(not fit.converged)
            sweeps.append(int(fit.sweeps))
            frontiers.append(int(fit.max_frontier))
            fallbacks += int(fit.frontier_fallbacks)
        weak += len(item.weak_label_junctions)
        for decision in item.decisions:
            without_sequence += int(bool(decision.without_sequence) and decision.kind == "deletion")
            criterion = decision.criterion or {}
            sequence_rejected += int(
                not criterion.get("accept_larger", True)
                and criterion.get("total", {}).get("passes", False)
                and not criterion.get("sequence", {}).get("passes", True)
            )
            if decision.hidden_sequence_failures is not None:
                hidden = (hidden or 0) + len(decision.hidden_sequence_failures)
            elif decision.kind == "deletion" and decision.accept_larger and not decision.skipped_by_bound:
                unevaluated = True
            if decision.ambiguous:
                ambiguous.append(
                    dict(
                        component=item.component,
                        kind=decision.kind,
                        round=decision.round,
                        margin=decision.margin,
                        band=decision.band,
                    )
                )
    return LevelSummary(
        level=int(level),
        min_sites_per_bin=int(min_sites_per_bin),
        elapsed_seconds=float(elapsed_seconds),
        components=len(refinements),
        fits=fits,
        nonconverged_fits=nonconverged,
        max_sweeps=max(sweeps or [0]),
        mean_sweeps=float(np.mean(sweeps)) if sweeps else 0.0,
        max_frontier=max(frontiers or [0]),
        frontier_fallbacks=fallbacks,
        weak_label_junctions=weak,
        deletions_without_sequence=without_sequence,
        decided_by_sequence_part=sequence_rejected,
        hidden_sequence_failures=None if unevaluated else hidden,
        ambiguous_count_calls=tuple(ambiguous),
        work_counters={
            name: sum(item.work_counters.get(name, 0) for item in refinements)
            for name in (
                "selected_count_decisions",
                "selected_fits",
                "searches",
                "windows",
                "templates_solved",
                "templates_reused",
                "dp",
                "fixing_dps",
                "guard_shared_tests",
                "guard_traced_blocks",
                "beam_truncations",
                "beam_fallbacks",
                "content_rounds",
                "round_cap",
                "stale_evaluated",
                "exchange_cap",
                "escape_windows",
                "escape_beam_cut",
                "escape_beam_binding",
                "long_windows",
                "long_beam_cut",
                "long_beam_binding",
                "long_candidates",
                "lex_items",
                "lex_abort",
            )
        },
    )
