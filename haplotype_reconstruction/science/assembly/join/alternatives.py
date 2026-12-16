"""Bounded original-input replays of encountered join choices.

A replay forces a complete prefix of serialized decision-point choices, preserving the
ordinary search's count, born-path and cycle semantics. At most four executions include
the primary run. Inner concurrent seed choices remain source ambiguity; this planner
continues observed certification neighbors, without enumerating entire plateaus or
nearest-shadow count outcomes.

A replay whose complete search state (PanelSearch.state_key) equals an earlier execution's at a sweep
boundary, both past their forced prefixes, continues exactly as that execution continued from there: the
search is deterministic and every later serialized choice takes its default. ReplayMerge stops it there and
adopts that continuation, so its records are those the full replay would have produced; only its work and tie
counters (what actually ran) and the merge diagnostics differ.

Owns: bounded original-input replay plans, their state merges and their releases.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj29.
Invariant: Replay is FIFO within MAX_BRANCHES; seed-refit choices are never independently forced; a merged
replay's records equal its full replay's.
"""

from __future__ import annotations

import dataclasses
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from haplotype_reconstruction.contracts.roles import record_field
from haplotype_reconstruction.core import ties

from .. import orders as tie_rules
from ..parameters import MAX_BRANCHES
from .state import DEFAULT_TIE_SETTINGS, seed_source_key

# Upstream cap on panels retained in any unresolved/overflow release family (O(1), matching BRANCH_LIMIT
# and strictly above MAX_BRANCHES so capped families always exceed the replay budget and report overflow).
MAX_FAMILY_PANELS = 16


def bounded_family_panels(distinct, *, cap: int = MAX_FAMILY_PANELS, required=()) -> tuple[list, bool]:
    """Return a deterministic, symmetric, ``<= cap`` subset of sorted distinct canonical panels and ``truncated``.

    Panels in ``required`` (e.g. a terminal nominal or selected representative) are retained first.
    Remaining slots are filled smallest-K first (matching the stated ``smaller_K`` prior); when a single
    K-group overflows the remaining slots ``rem``, equal palindromic prefixes and suffixes (``rem // 2`` from
    each end of the canonically sorted group, or ``grp[:1]`` when ``rem == 1``) are retained so the selected
    set is invariant under ``reverse=False``/``reverse=True`` and binary ``0/1`` lexicographic reversal.
    """
    items = list(distinct)
    limit = max(1, int(cap))
    if len(items) <= limit:
        return items, False
    req_set = set(required)
    kept = [panel for panel in items if panel in req_set][:limit]
    kept_set = set(kept)
    rem = limit - len(kept)
    if rem > 0:
        by_k: dict[int, list] = {}
        for panel in items:
            if panel not in kept_set:
                by_k.setdefault(len(panel), []).append(panel)
        for k_size in sorted(by_k):
            grp = by_k[k_size]
            if len(grp) <= rem:
                kept.extend(grp)
                rem -= len(grp)
                if rem == 0:
                    break
            elif rem == 1:
                if not kept:
                    kept.append(grp[0])
                break
            else:
                half = rem // 2
                kept.extend(grp[:half])
                kept.extend(grp[len(grp) - half :])
                break
    return sorted(kept), True


def cap_family_record(family: Mapping, *, cap: int = MAX_FAMILY_PANELS):
    """Bound an overflowing family mapping to ``<= cap`` symmetric panels using existing ReleaseFamily fields."""
    panels = family.get("panels")
    limit = max(1, int(cap))
    aux_overflow = any(
        isinstance(family.get(name), (list, tuple)) and len(family[name]) > limit
        for name in ("replay_panels", "cycle_excluded_panels")
    )
    if (not panels or len(panels) <= limit) and not aux_overflow:
        return family
    selected = family.get("selected_panel")
    required = (tie_rules.panel_key(selected),) if selected is not None else ()
    if panels and len(panels) > limit:
        keys = [tie_rules.panel_key(panel) for panel in panels]
        pos_of: dict[tuple, int] = {}
        for idx, key in enumerate(keys):
            pos_of.setdefault(key, idx)
        distinct = sorted(pos_of)
        kept_keys, truncated = bounded_family_panels(distinct, cap=limit, required=required)
        if not truncated and len(distinct) == len(panels) and not aux_overflow:
            return family
        kept_idx = [pos_of[key] for key in (kept_keys if truncated else distinct)]
        updated = dict(family)
        updated["panels"] = (
            tuple(panels[i] for i in kept_idx) if isinstance(panels, tuple) else [panels[i] for i in kept_idx]
        )
        n_orig = len(panels)
        for field_name in ("values", "minimum_switches", "source_passes"):
            seq = updated.get(field_name)
            if isinstance(seq, (list, tuple)) and len(seq) == n_orig:
                updated[field_name] = (
                    tuple(seq[i] for i in kept_idx) if isinstance(seq, tuple) else [seq[i] for i in kept_idx]
                )
    else:
        distinct = ()
        kept_idx = ()
        truncated = False
        updated = dict(family)
    for list_name in ("replay_panels", "cycle_excluded_panels"):
        seq = updated.get(list_name)
        if isinstance(seq, (list, tuple)) and len(seq) > limit:
            seq_keys = sorted({tie_rules.panel_key(panel) for panel in seq})
            capped_seq, _ = bounded_family_panels(
                seq_keys, cap=limit, required=required if list_name == "replay_panels" else ()
            )
            updated[list_name] = tuple(capped_seq) if isinstance(seq, tuple) else capped_seq
    if not truncated:
        return updated
    prev_domain = updated.get("domain_size")
    updated.update(
        status="unresolved_replay_budget",
        unresolved_search=True,
        cause="unresolved_replay_budget",
        domain_size=max(len(distinct), int(prev_domain) if prev_domain is not None else 0),
        evaluated=len(kept_idx),
        enumeration_scope="bounded_symmetric_tie_prefix",
    )
    return updated


@dataclass(frozen=True)
class PanelChoice:
    kind: str = record_field("state", axes=(), units="1", dtype="str")
    source: str | None = record_field("state", axes=(), units="1", dtype="str | None")
    panels: tuple = record_field("state", axes=(), units="1", dtype="tuple")
    selected: tuple = record_field("state", axes=(), units="1", dtype="tuple")

    @property
    def family(self):
        return self.kind, self.source, self.panels

    def record(self):
        return dict(kind=self.kind, source=self.source, panels=self.panels, selected=self.selected)


class ReplayMismatch(RuntimeError):
    """An original-input replay did not encounter its expected decision prefix."""


class ReplayChoices:
    """One execution's forced prefix and actual serial choice transcript."""

    def __init__(self, forced=()):
        self.forced = tuple(forced)
        self.observed = []
        self.excluded = []

    def choose(self, kind, source, panels, default):
        panels = tuple(sorted({tie_rules.panel_key(panel) for panel in panels}))
        default = tie_rules.panel_key(default)
        if seed_source_key(source) is not None:
            # These choices occur within independent concurrent refits; forcing an
            # execution-order prefix there would depend on thread scheduling.
            self.excluded.append(PanelChoice(kind, source, panels, default))
            return default
        at = len(self.observed)
        selected = default
        if at < len(self.forced):
            expected = self.forced[at]
            if expected.family != (kind, source, panels):
                raise ReplayMismatch(f"join replay prefix differs at {kind}:{source}")
            selected = expected.selected
        choice = PanelChoice(kind, source, panels, selected)
        self.observed.append(choice)
        return selected

    def finish(self):
        if len(self.observed) < len(self.forced):
            raise ReplayMismatch("join replay ended before its forced prefix was encountered")


@dataclass(frozen=True)
class ReplayBranch:
    outcome: object = record_field("state", axes=(), units="1", dtype="object")
    choices: tuple[PanelChoice, ...] = record_field("state", axes=(), units="1", dtype="tuple[PanelChoice, ...]")
    forced_choices: int = record_field("state", axes=(), units="1", dtype="int64")


@dataclass(frozen=True)
class ReplayResult:
    branches: tuple[ReplayBranch, ...] = record_field("state", axes=(), units="1", dtype="tuple[ReplayBranch, ...]")
    unresolved_families: tuple[dict, ...] = record_field("state", axes=(), units="1", dtype="tuple[dict, ...]")
    excluded_families: tuple[dict, ...] = record_field("state", axes=(), units="1", dtype="tuple[dict, ...]")
    complete: bool = record_field("state", axes=(), units="1", dtype="bool")
    attempted: int = record_field("state", axes=(), units="1", dtype="int64")
    failures: tuple[str, ...] = record_field("state", axes=(), units="1", dtype="tuple[str, ...]")

    def diagnostics(self):
        return dict(
            scope="encountered serialized join panel choices",
            complete=self.complete,
            attempted=self.attempted,
            completed=len(self.branches),
            failures=list(self.failures),
            unresolved_families=len(self.unresolved_families),
            excluded_seed_families=len(self.excluded_families),
        )


def _family_records(choices, status):
    distinct = {}
    seen_fast = set()
    for choice in choices:
        # ``choices`` stays live for the full loop, so identical panels tuple objects cannot alias by id.
        fast_key = (choice.kind, choice.source, id(choice.panels))
        if fast_key in seen_fast:
            continue
        seen_fast.add(fast_key)
        distinct.setdefault(choice.family, choice)
    return tuple(
        cap_family_record(
            dict(
                reason=choice.kind,
                source_decision=choice.source,
                panels=choice.panels,
                status=status,
                unresolved_search=True,
                representative_prior="smaller_K_then_exact_minimum_switches",
            )
        )
        for choice in sorted(distinct.values(), key=lambda item: (item.kind, str(item.source), item.panels))
    )


@dataclass
class ReplayLoop:
    """The state of run_bounded_replays between executions: the FIFO of prefixes still to run,
    the completed branches, excluded seed choices, failed choices and failures, the executions
    attempted, and the forced prefix of the execution in progress (None between executions). A join's progress
    snapshot (store.progress) holds it, so that a resumed join continues the execution in progress.

    ``queued`` and ``visited`` are legacy read-only compatibility fields kept solely for loading
    pre-4.46 checkpoints; :func:`run_bounded_replays` tracks prefix deduplication in a local integer
    trie seeded from ``visited``, ``branches``, and ``pending``, and does not update ``queued`` or
    ``visited``.
    """

    pending: list = dataclasses.field(default_factory=lambda: [()])
    # Legacy read-only compatibility fields (kept for checkpoint compat; not updated by run_bounded_replays).
    queued: set = dataclasses.field(default_factory=lambda: {()})
    visited: set = dataclasses.field(default_factory=set)
    branches: list = dataclasses.field(default_factory=list)
    excluded: list = dataclasses.field(default_factory=list)
    failed_choices: list = dataclasses.field(default_factory=list)
    failures: list = dataclasses.field(default_factory=list)
    attempted: int = 0
    current: tuple | None = None
    overflow_choices: list = dataclasses.field(default_factory=list)


def run_bounded_replays(run, *, max_branches=MAX_BRANCHES, loop: ReplayLoop | None = None):
    """Run ``run(ReplayChoices) -> outcome`` from original inputs for each explored prefix.

    ``run`` may reuse the first execution's immutable emission layout. It must construct
    fresh semantic search state; no mutable search object or candidate history is reused.
    Return completed outcomes without selecting among different K by raw likelihood.
    ``complete`` concerns the encountered serialized choice tree only; excluded inner
    seed families and other source ambiguities remain explicitly outside this claim.
    ``loop``: the state to continue (a resumed join's; its execution in progress runs again from a fresh choice
    plan, whose transcript the resumed search restores), else a fresh one.
    """
    if not 1 <= max_branches <= MAX_BRANCHES:
        raise ValueError(f"join replay budget must be between 1 and {MAX_BRANCHES}")

    state = ReplayLoop() if loop is None else loop
    pending = state.pending
    branches, excluded, failed_choices, failures = state.branches, state.excluded, state.failed_choices, state.failures

    # Index visited/queued prefixes by an integer trie with interned family IDs so each unique choice.panels
    # tuple is hashed at most once (avoiding O(T_ch^2 M_tie^2 K B) Python tuple rehashing), and stop building
    # prefix tuples as soon as len(branches) + len(pending) > max_branches (recording each unrun family once).
    fam_ids: dict[tuple, int] = {}
    fast_fam: dict[tuple[str, str | None, int], tuple[tuple, int]] = {}
    trie_children: dict[tuple[int, int, tuple], int] = {}
    used_panels: dict[tuple[int, int], set[tuple]] = {}
    trie_visited: set[int] = set()
    next_id = 1

    def get_fid(choice: PanelChoice) -> int:
        fast_key = (choice.kind, choice.source, id(choice.panels))
        hit = fast_fam.get(fast_key)
        if hit is not None and hit[0] is choice.panels:
            return hit[1]
        fam = choice.family
        fid = fam_ids.get(fam)
        if fid is None:
            fid = len(fam_ids)
            fam_ids[fam] = fid
        fast_fam[fast_key] = (choice.panels, fid)
        return fid

    def step_node(node: int, fid: int, selected: tuple) -> int:
        nonlocal next_id
        edge = (node, fid, selected)
        child = trie_children.get(edge)
        if child is None:
            child = next_id
            next_id += 1
            trie_children[edge] = child
        return child

    def walk_prefix(prefix: tuple[PanelChoice, ...], *, visit_all: bool = False) -> tuple[int, int, int]:
        node = 0
        parent = 0
        last_fid = -1
        if visit_all:
            trie_visited.add(0)
        for choice in prefix:
            parent = node
            last_fid = get_fid(choice)
            node = step_node(node, last_fid, choice.selected)
            if visit_all:
                trie_visited.add(node)
                used_panels.setdefault((parent, last_fid), set()).add(choice.selected)
        return node, parent, last_fid

    for prefix in state.visited:
        node, parent, last_fid = walk_prefix(prefix)
        trie_visited.add(node)
        if prefix:
            used_panels.setdefault((parent, last_fid), set()).add(prefix[-1].selected)
    for branch in branches:
        walk_prefix(branch.choices, visit_all=True)
    pending_nodes: list[int] = []
    for prefix in pending:
        node, parent, last_fid = walk_prefix(prefix)
        pending_nodes.append(node)
        if prefix:
            used_panels.setdefault((parent, last_fid), set()).add(prefix[-1].selected)
    overflow_fids = {get_fid(choice) for choice in state.overflow_choices}

    while True:
        if state.current is None:
            if not (pending and state.attempted < max_branches):
                break
            # Do not evaluate a convenient subset of a family already known not to fit.
            if branches and len(branches) + len(pending) > max_branches:
                break
            forced = pending.pop(0)
            forced_node = pending_nodes.pop(0)
            if forced_node in trie_visited:
                continue
            state.current = forced
            state.attempted += 1
        forced = state.current
        plan = ReplayChoices(forced)
        try:
            outcome = run(plan)
            plan.finish()
        except ReplayMismatch as error:
            state.current = None
            failures.append(str(error))
            failed_choices.extend(forced[-1:])
            # A changed prefix invalidates this family comparison. Preserve all
            # unrun choices, rather than trying more mismatched replays.
            break
        state.current = None
        choices = tuple(plan.observed)
        branches.append(ReplayBranch(outcome, choices, len(forced)))
        excluded.extend(plan.excluded)
        walk_prefix(choices, visit_all=True)
        node = 0
        for at, choice in enumerate(choices):
            fid = get_fid(choice)
            used = used_panels.setdefault((node, fid), set())
            if len(branches) + len(pending) > max_branches:
                if fid not in overflow_fids:
                    for panel in choice.panels:
                        if panel not in used:
                            state.overflow_choices.append(choice)
                            overflow_fids.add(fid)
                            break
            else:
                for panel in choice.panels:
                    if panel in used:
                        continue
                    if len(branches) + len(pending) > max_branches:
                        if fid not in overflow_fids:
                            state.overflow_choices.append(choice)
                            overflow_fids.add(fid)
                        break
                    alternate = PanelChoice(choice.kind, choice.source, choice.panels, panel)
                    prefix = (*choices[:at], alternate)
                    child = step_node(node, fid, panel)
                    pending.append(prefix)
                    pending_nodes.append(child)
                    used.add(panel)
            node = step_node(node, fid, choice.selected)
    attempted = state.attempted
    remaining = [prefix[-1] for prefix in pending if prefix] + state.overflow_choices + failed_choices
    return ReplayResult(
        tuple(branches),
        _family_records(remaining, "unresolved_replay_budget"),
        _family_records(excluded, "unresolved_seed_continuation"),
        not pending and not state.overflow_choices and not failures,
        attempted,
        tuple(failures),
    )


class ReplayMergeMismatch(RuntimeError):
    """Verify mode: a continuation adopted at a state coincidence differs from the full replay's."""


@dataclass(frozen=True)
class _Boundary:
    """Where one execution stood at a sweep boundary: the lengths of its append-only records (search events,
    release families, observed and excluded serialized choices) and its sweeps."""

    events: int
    families: int
    observed: int
    excluded: int
    sweeps: int


@dataclass(frozen=True)
class _Execution:
    """A completed execution: its outcome and its whole serialized choice transcript."""

    outcome: object
    observed: tuple
    excluded: tuple


# The JoinSummary fields of a merged replay by origin. continuation: the adopted execution's final values (the
# rest of the search is a function of the boundary state, which holds every counter these report); own: fixed
# at the replay's construction; concatenated: the replay's records up to the boundary, then the adopted
# execution's records after it; diagnostic: work and tie counters of what actually ran (and merge counters).
MERGED_SUMMARY_FIELDS = dict(
    continuation=(
        "final_panel_size",
        "final_likelihood",
        "sweeps",
        "tier1_sweeps",
        "sweep_backstop",
        "tier2_passes",
        "tier2_accepted",
        "saturation_steps",
        "saturation_accepted",
        "quota",
        "ladder_top",
        "quota_backstop",
        "count",
        "pool_original",
        "pool_final",
        "pool_largest",
        "certified",
        "backstop_reached",
        "pool_backstop",
    ),
    own=("initialization", "selected_initial_anchor"),
    concatenated=("events",),
    diagnostic=("total_full_scores", "count_exact_scores", "count_exact_sample_scores", "tie_events", "work_counters"),
)


class ReplayMerge:
    """Merge bounded replays into earlier executions at equal complete search states (AJ29).

    PanelSearch calls boundary(search, loop) at every sweep boundary and search_panel calls complete(search,
    outcome) when an execution ends. Boundaries are keyed only once the execution has made a serialized choice
    and consumed its forced prefix (before that it can adopt no continuation, and none of its continuations can
    be adopted: a merging replay's later choices are all defaults). A replay reaching a key that a completed
    execution held stops there: its transcript continues with that execution's later choices, its records with
    that execution's later records, its final panel, likelihood, counters and families are that execution's.
    verify: run every execution to its end and check, at complete, each coincidence's adopted continuation
    against the actual one (ReplayMergeMismatch otherwise; ``verified`` counts the checks).
    """

    def __init__(self, *, verify: bool = False) -> None:
        self.verify = verify
        self.verified = 0
        self._known: dict[bytes, tuple[int, _Boundary]] = {}
        self._executions: list[_Execution] = []
        self._search = None
        self._pending: list[tuple[bytes, _Boundary]] = []
        self._matches: list[tuple[_Boundary, int, _Boundary]] = []
        self._bound = False

    def boundary(self, search, loop):
        """The merged outcome when this boundary's state was an earlier execution's, else None (continue)."""
        plan = search.choice_plan
        if plan is None:
            return None
        if search is not self._search:
            self._search, self._pending, self._matches = search, [], []
        if len(plan.observed) < max(1, len(plan.forced)):
            return None
        key = search.state_key(loop)
        here = _Boundary(
            len(search.events), len(search.release_families), len(plan.observed), len(plan.excluded), loop.sweeps
        )
        self._pending.append((key, here))
        found = self._known.get(key)
        if found is None:
            return None
        if self.verify:
            self._matches.append((here, *found))
            return None
        index, there = found
        target = self._executions[index]
        plan.observed.extend(target.observed[there.observed :])
        plan.excluded.extend(target.excluded[there.excluded :])
        return _merged_outcome(search, target.outcome, there)

    def state(self) -> dict:
        """Everything but the live search (a join's progress snapshot): known boundaries, completed executions,
        the current execution's pending boundaries and coincidences, the verify count, and whether an execution is
        bound (rebind restores it to the resumed search)."""
        return dict(
            known=self._known,
            executions=self._executions,
            pending=self._pending,
            matches=self._matches,
            verified=self.verified,
            bound=self._search is not None,
        )

    def restore(self, state: dict) -> None:
        self._known, self._executions = dict(state["known"]), list(state["executions"])
        self._pending, self._matches = list(state["pending"]), list(state["matches"])
        self.verified = int(state["verified"])
        self._bound = bool(state["bound"])

    def rebind(self, search) -> None:
        """Bind a resumed execution's search when the snapshot's execution was bound (its pending boundaries)."""
        if self._bound:
            self._search = search
        self._bound = False

    def complete(self, search, outcome) -> None:
        """Record a finished (or merged) execution's boundaries; in verify mode check its coincidences first."""
        if search is not self._search:
            self._pending, self._matches = [], []
        plan = search.choice_plan
        execution = _Execution(outcome, tuple(plan.observed), tuple(plan.excluded))
        for here, index, there in self._matches:
            _verify_merge(execution, here, self._executions[index], there)
            self.verified += 1
        number = len(self._executions)
        self._executions.append(execution)
        for key, here in self._pending:
            self._known.setdefault(key, (number, here))
        self._search, self._pending, self._matches = None, [], []


def _merged_outcome(search, target, there):
    """The outcome of a replay that holds ``target``'s state at boundary ``there``: target's continuation after
    the replay's own records; work and tie counters of what ran, with the merge counted."""
    from .diagnostics import JoinOutcome, _plain

    summary = target.summary
    work = {name: value for name, value in summary.work_counters.items() if not name.startswith("replay_merge")}
    summary = replace(
        summary,
        initialization=tuple(search.initialization),
        selected_initial_anchor=search.selected_anchor,
        events=(*(_plain(event) for event in search.events), *summary.events[there.events :]),
        total_full_scores=search.evaluations,
        count_exact_scores=search.counter.exact_scores,
        count_exact_sample_scores=search.counter.exact_sample_scores,
        tie_events=search.tie_counter.record(),
        work_counters=dict(work, replay_merges=1, replay_merged_sweeps=summary.sweeps - there.sweeps),
    )
    return JoinOutcome(
        paths=np.array(target.paths, copy=True),
        log_likelihood=float(target.log_likelihood),
        summary=summary,
        release_alternatives=(*search.release_families, *target.release_alternatives[there.families :]),
        minimum_switches=target.minimum_switches,
    )


def _comparable(value):
    """An exactly comparable form of a record value (floats by their bits, arrays with dtype and shape)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        named = tuple((field.name, _comparable(getattr(value, field.name))) for field in dataclasses.fields(value))
        return (type(value).__name__, named)
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, _comparable(value.tolist()))
    if isinstance(value, Mapping):
        return ("map", tuple((key, _comparable(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_comparable(item) for item in value)
    if isinstance(value, (float, np.floating)):
        return ("float", float(value).hex())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def _verify_merge(execution, here, target, there):
    """The continuation ``target`` showed from ``there`` against the one ``execution`` actually ran from ``here``."""
    actual, adopted = execution.outcome, target.outcome
    pairs = dict(
        paths=(actual.paths, adopted.paths),
        log_likelihood=(actual.log_likelihood, adopted.log_likelihood),
        minimum_switches=(actual.minimum_switches, adopted.minimum_switches),
        events=(actual.summary.events[here.events :], adopted.summary.events[there.events :]),
        release_alternatives=(
            actual.release_alternatives[here.families :],
            adopted.release_alternatives[there.families :],
        ),
        choices=(execution.observed[here.observed :], target.observed[there.observed :]),
        excluded_choices=(execution.excluded[here.excluded :], target.excluded[there.excluded :]),
        **{
            f"summary.{name}": (getattr(actual.summary, name), getattr(adopted.summary, name))
            for name in MERGED_SUMMARY_FIELDS["continuation"]
        },
    )
    differ = [name for name, (a, b) in pairs.items() if _comparable(a) != _comparable(b)]
    if differ:
        raise ReplayMergeMismatch(
            f"adopted continuation differs from the full replay in {differ} (sweep {here.sweeps})"
        )


def _family_key(family):
    return (
        family.get("reason"),
        family.get("source_decision"),
        tuple(sorted({tie_rules.panel_key(panel) for panel in family.get("replay_panels", family.get("panels", ()))})),
    )


def resolve_replays(
    replay,
    minimum_switches,
    *,
    report_switches=False,
    tie_events=None,
    tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS,
):
    """Compare terminal join panels while retaining unexamined source histories.

    ``minimum_switches(paths)`` evaluates the exact prior on this join's shared layout.
    Terminal likelihoods are freshly classified on a common scale within each K; raw
    likelihood cannot choose between different counts. A complete replay consumes only
    the serialized choice families it actually continued. Candidate-internal seed
    records are promoted by PanelSearch only for the selected endpoint's complete
    class of accepted seed witnesses, so the planner's full
    excluded-seed diagnostics must not themselves become released ambiguity.
    """
    from ..alternatives import terminal_winners

    outcomes = [branch.outcome for branch in replay.branches]
    survivors = terminal_winners(outcomes, rows=lambda outcome: outcome.paths, reverse=tie_settings.reverse)
    survivor_ids = {id(outcome) for outcome in survivors}
    if len(survivors) > 1 or report_switches:
        survivors = tuple(
            replace(
                outcome,
                minimum_switches=(
                    outcome.minimum_switches
                    if outcome.minimum_switches is not None
                    else int(minimum_switches(outcome.paths))
                ),
            )
            for outcome in survivors
        )
    chosen = min(
        survivors,
        key=lambda outcome: (
            len(outcome.paths),
            outcome.minimum_switches if outcome.minimum_switches is not None else 0,
            # The remaining content order is the convention (reversed under the reversal; aj27).
            ties.conv_key(tie_rules.panel_key(outcome.paths), reverse=tie_settings.reverse),
        ),
    )

    certified = all(outcome.summary.certified for outcome in outcomes)
    consumed = {choice.family for branch in replay.branches for choice in branch.choices}
    families = []
    unverified = []
    for outcome in outcomes:
        for family in outcome.release_alternatives:
            if family.get("count_unverified") or family.get("status") == "count_unverified":
                # Computational work left undone is neither a panel choice nor
                # evidence for a count verdict. Preserve each branch's metadata
                # verbatim; never consume it using a biological-choice identity.
                unverified.append(family)
                continue
            if id(outcome) not in survivor_ids and not family.get("unresolved_search", False):
                continue
            if replay.complete and certified and _family_key(family) in consumed:
                continue
            families.append((_family_key(family), cap_family_record(family)))
    if not replay.complete:
        # Preserve the bounded domain (<= MAX_FAMILY_PANELS symmetric panels on overflow), including
        # alternatives not executed because the joint tree exceeded the bound or its forced prefix did
        # not reproduce. Deduplicate on pre-cap _family_key so selected_panel pinning (15 vs 16 panels)
        # cannot split a branch record from its matching unresolved_families entry.
        unresolved = [(_family_key(family), cap_family_record(family)) for family in replay.unresolved_families]
        budget_keys = {raw_key for raw_key, _ in unresolved}
        families = [
            (
                raw_key,
                {**family, "status": "unresolved_replay_budget"}
                if family.get("unresolved_search", False) and raw_key in budget_keys
                else family,
            )
            for raw_key, family in families
        ]
        families.extend(unresolved)
    distinct: dict[tuple, dict] = {}
    for raw_key, capped in families:
        key = (raw_key, bool(capped.get("unresolved_search", False)), capped.get("status"))
        distinct.setdefault(key, capped)
    families = [*distinct.values(), *unverified]
    if len(survivors) > 1:
        def _bounded_choice_record(choice):
            rec = choice.record()
            if len(choice.panels) > MAX_FAMILY_PANELS:
                rec["panels"] = tuple(bounded_family_panels(choice.panels, required=(choice.selected,))[0])
            return rec

        families.append(
            dict(
                reason="terminal_join_continuations",
                source_decision="join_replay",
                panels=[tie_rules.panel_key(outcome.paths) for outcome in survivors],
                objective="join_ll",
                values=[float(outcome.log_likelihood) for outcome in survivors],
                minimum_switches=[outcome.minimum_switches for outcome in survivors],
                status=(
                    "unresolved_join_continuation"
                    if not certified
                    else "ambiguous_k"
                    if len({len(outcome.paths) for outcome in survivors}) > 1
                    else "same_k_equal_LL"
                ),
                unresolved_search=not certified,
                representative_prior="smaller_K_then_exact_minimum_switches",
                source_replay_complete=replay.complete,
                source_search_certified=certified,
                source_choices=[[_bounded_choice_record(choice) for choice in branch.choices] for branch in replay.branches],
            )
        )

    diagnostic = dict(
        stage="join_replay",
        **replay.diagnostics(),
        branch_K=[len(outcome.paths) for outcome in outcomes],
        branch_LL=[float(outcome.log_likelihood) for outcome in outcomes],
        survivors=len(survivors),
        certified=certified,
        resolved=replay.complete and certified and len(survivors) == 1 and not families,
    )
    merged = [outcome.summary.work_counters.get("replay_merges", 0) for outcome in outcomes]
    if any(merged):
        # Replays that adopted an earlier execution's continuation at an equal search state (ReplayMerge).
        diagnostic.update(
            merged_branches=merged,
            merged_sweeps=[outcome.summary.work_counters.get("replay_merged_sweeps", 0) for outcome in outcomes],
        )
    # Biological census/acceptance events describe the selected complete history.
    # Work totals account for every executed history, and the replay event reports
    # branch work separately without mixing their count-state semantics.
    summary = replace(
        chosen.summary,
        total_full_scores=sum(outcome.summary.total_full_scores for outcome in outcomes),
        count_exact_scores=sum(outcome.summary.count_exact_scores for outcome in outcomes),
        count_exact_sample_scores=sum(outcome.summary.count_exact_sample_scores for outcome in outcomes),
        work_counters={
            name: sum(outcome.summary.work_counters.get(name, 0) for outcome in outcomes)
            for name in {key for outcome in outcomes for key in outcome.summary.work_counters}
        },
        tie_events=chosen.summary.tie_events if tie_events is None else tie_events,
        events=(*chosen.summary.events, diagnostic),
    )
    return replace(chosen, summary=summary, release_alternatives=tuple(families))


def observed_plateau_family(
    panel, likelihood, observed, *, linkage=None, tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS
):
    """Uncontinued equal-data neighbors actually scored at a final certification.

    This does not enumerate a plateau or assert that neighbors passed their own
    count decisions. PanelSearch applies the exact prior to the eligible choices
    and continues the selected panel before returning. Unrun choices remain source
    ambiguity until the complete bounded replay tree has evaluated them.
    """
    from haplotype_reconstruction.core import ties

    nominal = tie_rules.panel_key(panel)
    candidates = dict(observed)
    candidates[nominal] = (float(likelihood), "terminal_representative")
    if len(candidates) < 2:
        return None
    panels = sorted(candidates)
    values = [float(candidates[key][0]) for key in panels]
    scale = max(abs(value) for value in values)
    classes = ties.tie_classes(
        values,
        ties.quantum("join_ll", scale),
        motion=ties.motion("join_ll", scale),
        content=panels,
        descending=True,
        reverse=tie_settings.reverse,
    )
    links = None if linkage is None else [sum(linkage(path) for path in key) for key in panels]
    members = sorted(tie_rules.symmetric_members(classes, links, contents=panels, reverse=tie_settings.reverse))
    nom_idx = bisect_left(panels, nominal)
    if nom_idx >= len(panels) or panels[nom_idx] != nominal or nom_idx not in set(members):
        return None
    total_members = len(members)
    truncated = False
    if total_members > MAX_FAMILY_PANELS:
        member_panels = [panels[index] for index in members]
        idx_by_panel = {panels[index]: index for index in members}
        kept_panels, truncated = bounded_family_panels(member_panels, cap=MAX_FAMILY_PANELS, required=(nominal,))
        members = [idx_by_panel[panel] for panel in kept_panels]
    family = dict(
        reason="terminal_certification_plateau",
        source_decision="terminal_certification",
        panels=[panels[index] for index in members],
        objective="join_ll",
        values=[values[index] for index in members],
        source_passes=[candidates[panels[index]][1] for index in members],
        status="unresolved_replay_budget" if truncated else "unresolved_plateau_continuation",
        unresolved_search=True,
        enumeration_scope="bounded_symmetric_tie_prefix" if truncated else "exact_scored_certification_neighbours",
        representative_prior="smaller_K_then_exact_minimum_switches",
    )
    if truncated:
        family.update(cause="unresolved_replay_budget", domain_size=total_members, evaluated=len(members))
    return family


__all__ = [
    "MAX_FAMILY_PANELS",
    "MERGED_SUMMARY_FIELDS",
    "PanelChoice",
    "ReplayMerge",
    "ReplayMergeMismatch",
    "ReplayMismatch",
    "ReplayChoices",
    "ReplayBranch",
    "ReplayResult",
    "bounded_family_panels",
    "cap_family_record",
    "run_bounded_replays",
    "resolve_replays",
    "observed_plateau_family",
]
