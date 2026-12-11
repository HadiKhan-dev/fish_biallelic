"""Release rules: configuration calls, marginal parent edges and candidate sets.

The release rule calls a child's marginal parent state when enough material units carry its own unique state evidence,
the state survives the unit-bootstrap and leave-one-unit-out (LOBO) cut-offs and, for M1 and M2,
some parent of the local configuration is stable; it releases the exact
configuration when the local configuration is also the graph's choice,
is resampling-stable as local and graph configuration, each named parent is stable, and every
edge has a decisive full-data orientation (direction is always inferred). Marginal ("partial") edges are
released one by one from the same acyclic solution when the exact configuration is not. Candidate
sets report the identities carrying most of the empirical bootstrap support when identity stays unresolved.

Method: docs/methods/pedigree.md#release-rule.
"""

from __future__ import annotations

import numpy as np

from ...contracts.pedigree import (
    M1,
    M2,
    NO_PARENT,
    STATE_NAMES,
    UNRESOLVED,
    CandidateSets,
    ChildEvidence,
    ConfigurationCalls,
    PartialEdges,
)
from ...core import ties as tie_rules
from .alternatives import Alternatives, softmax_finite
from .eligibility import ParentEligibility
from .parameters import PedigreeParameters
from .resampling import Resampling
from .selection import Selection

__all__ = [
    "orientation_cutoff",
    "child_evidence",
    "release_calls",
    "complete_calls",
    "partial_edges",
    "coverage_rows",
    "support_sides",
    "candidate_sets",
]


def _row_parents(rows: np.ndarray, row: int) -> np.ndarray:
    result = np.full(2, NO_PARENT, dtype=np.int64)
    if row >= 0:
        parents = [int(parent) for parent in rows[row, 1:] if parent >= 0]
        result[: len(parents)] = parents
    return result


def orientation_cutoff(config: PedigreeParameters) -> float:
    """Minimum full-data orientation log odds of a released inferred edge."""
    probability = config.release.orientation_reversal_probability
    return float(np.log1p(-probability) - np.log(probability))


def child_evidence(
    full: Selection,
    resampling: Resampling,
    alternatives: Alternatives,
    informative: np.ndarray,
    orientation_log_odds: np.ndarray,
    config: PedigreeParameters,
) -> ChildEvidence:
    """Collect the per-child support quantities of the full fit and the resampled fits."""
    rows, states = alternatives.rows, alternatives.states
    n = alternatives.n_samples
    boot, loco = resampling.bootstrap, resampling.loco
    cutoff = orientation_cutoff(config)
    local_parents = np.full((n, 2), NO_PARENT, dtype=np.int64)
    graph_parents = np.full((n, 2), NO_PARENT, dtype=np.int64)
    graph_state = np.full(n, UNRESOLVED, dtype=np.int8)
    graph_conflict = np.zeros(n, dtype=np.bool_)
    values = {
        name: np.full(n, np.nan)
        for name in (
            "state_bootstrap",
            "state_loco",
            "configuration_bootstrap",
            "configuration_loco",
            "configuration_graph_bootstrap",
            "configuration_graph_loco",
            "graph_configuration_bootstrap",
            "graph_configuration_loco",
        )
    }
    parent_bootstrap, parent_loco, graph_parent_bootstrap, graph_parent_loco = (
        np.full((n, 2), np.nan) for _ in range(4)
    )
    oriented = np.ones((n, 2), dtype=np.bool_)
    for child in range(n):
        state, row, graph_row = int(full.local_state[child]), int(full.local_row[child]), int(full.graph_row[child])
        local_parents[child] = _row_parents(rows, row)
        graph_parents[child] = _row_parents(rows, graph_row)
        if graph_row >= 0:
            graph_state[child] = states[graph_row]
        graph_conflict[child] = bool(row >= 0 and graph_row != row)
        if state != UNRESOLVED:
            values["state_bootstrap"][child] = boot.fraction(boot.local_state[child, state])
            values["state_loco"][child] = loco.fraction(loco.local_state[child, state])
        if row >= 0:
            values["configuration_bootstrap"][child] = boot.fraction(boot.local_configuration[row])
            values["configuration_graph_bootstrap"][child] = boot.fraction(boot.graph_configuration[row])
            values["configuration_loco"][child] = loco.fraction(loco.local_configuration[row])
            values["configuration_graph_loco"][child] = loco.fraction(loco.graph_configuration[row])
        for slot, parent in enumerate(local_parents[child]):
            if parent < 0:
                continue
            parent_bootstrap[child, slot] = boot.fraction(boot.local_parent[child, parent])
            parent_loco[child, slot] = loco.fraction(loco.local_parent[child, parent])
            oriented[child, slot] = bool(orientation_log_odds[child, parent] >= cutoff)
        if graph_row >= 0:
            values["graph_configuration_bootstrap"][child] = boot.fraction(boot.graph_configuration[graph_row])
            values["graph_configuration_loco"][child] = loco.fraction(loco.graph_configuration[graph_row])
        for slot, parent in enumerate(graph_parents[child]):
            if parent >= 0:
                graph_parent_bootstrap[child, slot] = boot.fraction(boot.graph_parent[child, parent])
                graph_parent_loco[child, slot] = loco.fraction(loco.graph_parent[child, parent])
    return ChildEvidence(
        local_parents,
        graph_parents,
        graph_state,
        graph_conflict,
        informative,
        parent_bootstrap=parent_bootstrap,
        parent_loco=parent_loco,
        graph_parent_bootstrap=graph_parent_bootstrap,
        graph_parent_loco=graph_parent_loco,
        orientation_resolved=oriented,
        **values,
    )


def release_calls(
    full: Selection,
    evidence: ChildEvidence,
    eligibility: ParentEligibility,
    config: PedigreeParameters,
) -> ConfigurationCalls:
    """Release parent states and exact configurations."""
    thresholds = config.release.thresholds
    n = len(full.local_state)
    state_out = np.full(n, UNRESOLVED, dtype=np.int8)
    row_out = np.full(n, -1, dtype=np.int64)
    status: list[str] = []
    state_pass = np.zeros(n, dtype=np.bool_)
    identity_pass = np.zeros(n, dtype=np.bool_)
    withheld = np.zeros(n, dtype=np.bool_)
    flags = np.zeros((n, 2), dtype=np.bool_)
    minimum_units = config.release.minimum_informative_units
    for child in range(n):
        state, row = int(full.local_state[child]), int(full.local_row[child])
        passed = bool(
            state != UNRESOLVED
            and evidence.informative_units[child] >= minimum_units
            and evidence.state_bootstrap[child] >= thresholds.configuration_bootstrap
            and evidence.state_loco[child] >= thresholds.lobo_fraction
        )
        named = [slot for slot in range(2) if evidence.local_parents[child, slot] >= 0]
        identified = [
            bool(
                evidence.parent_bootstrap[child, slot] >= thresholds.parent_bootstrap
                and evidence.parent_loco[child, slot] >= thresholds.lobo_fraction
            )
            for slot in named
        ]
        # A count of observed parents needs an identifiable observed parent. An M1 or M2 state passes
        # only when some parent of the local configuration meets the parent cut-offs (the identity half of the
        # parent rule; orientation is not required). A count that stays stable while the winning candidate changes
        # across resamples (typically relatives of an unsampled parent) is not released.
        unidentified = bool(passed and state in (M1, M2) and not any(identified))
        passed = passed and not unidentified
        stable = [passed and value for value in identified]
        oriented = [
            stable[index] and bool(evidence.orientation_resolved[child, slot]) for index, slot in enumerate(named)
        ]
        configuration = bool(
            passed
            and row >= 0
            and int(full.graph_row[child]) == row
            and evidence.configuration_bootstrap[child] >= thresholds.configuration_bootstrap
            and evidence.configuration_graph_bootstrap[child] >= thresholds.configuration_bootstrap
            and evidence.configuration_loco[child] >= thresholds.lobo_fraction
            and evidence.configuration_graph_loco[child] >= thresholds.lobo_fraction
        )
        exact = bool(configuration and all(oriented))
        state_pass[child], identity_pass[child] = passed, exact
        withheld[child] = bool(configuration and all(stable) and not exact)
        for index, slot in enumerate(named):
            flags[child, slot] = oriented[index]
        if not eligibility.children[child]:
            status.append("excluded_by_parent_eligibility")
        elif not passed:
            status.append(
                "unresolved_no_stable_parent"
                if unidentified
                else "unresolved_below_state_support"
            )
        else:
            state_out[child] = state
            if exact:
                row_out[child] = row
                status.append(f"released_{STATE_NAMES[state]}")
            else:
                suffix = (
                    "graph_conflict"
                    if evidence.graph_conflict[child]
                    else "orientation_unresolved"
                    if withheld[child]
                    else "identity_unresolved"
                )
                status.append(f"parent_state_supported_{suffix}")
    return ConfigurationCalls(state_out, row_out, tuple(status), state_pass, identity_pass, withheld, flags)


def complete_calls(full: Selection, eligibility: ParentEligibility, alternatives: Alternatives) -> ConfigurationCalls:
    """The full-data acyclic view (not a release)."""
    n = len(full.local_state)
    state_out = np.full(n, UNRESOLVED, dtype=np.int8)
    row_out = np.full(n, -1, dtype=np.int64)
    status: list[str] = []
    for child in range(n):
        local_state, local_row = int(full.local_state[child]), int(full.local_row[child])
        graph_row = int(full.graph_row[child])
        if not eligibility.children[child]:
            status.append("excluded_by_parent_eligibility")
        elif graph_row >= 0:
            row_out[child] = graph_row
            graph_state = int(alternatives.states[graph_row])
            state_out[child] = graph_state
            status.append(
                f"selected_{STATE_NAMES[graph_state]}"
                if graph_row == local_row
                else "graph_displaced_direction_resolved_same_state_hypothesis_not_release_eligible"
                if full.direction_resolved[child]
                else "graph_displaced_hypothesis_not_release_eligible"
            )
        elif local_state != UNRESOLVED:
            state_out[child] = local_state
            status.append(full.unresolved_reason[child] or "parent_state_resolved_identity_unresolved")
        else:
            status.append(full.unresolved_reason[child] or "unresolved_parent_state")
    return ConfigurationCalls(state_out, row_out, tuple(status))


def partial_edges(
    calls: ConfigurationCalls,
    evidence: ChildEvidence,
    alternatives: Alternatives,
    config: PedigreeParameters,
) -> PartialEdges:
    """Release stable parent edges of the full-data DAG one by one where the configuration is not.

    Edges come only from children whose local configuration is the graph's (no conflict) and
    with enough informative units; a stable edge with an unresolved orientation is withheld.
    """
    thresholds = config.release.thresholds
    n = len(calls.state)
    parents = np.full((n, 2), NO_PARENT, dtype=np.int64)
    for child in range(n):
        parents[child] = _row_parents(alternatives.rows, int(calls.row[child]))
    supported = parents >= 0
    exact = np.asarray([status.startswith("released_") for status in calls.status])
    known = calls.state != UNRESOLVED
    count_minimum = np.where(known, calls.state, 0).astype(np.int64)
    count_maximum = np.where(known, calls.state, 2).astype(np.int64)
    status = list(calls.status)
    for child in range(n):
        if (
            exact[child]
            or evidence.graph_conflict[child]
            or (evidence.informative_units[child] < config.release.minimum_informative_units)
        ):
            continue
        retained = withheld = 0
        for slot in range(2):
            parent = int(evidence.local_parents[child, slot])
            if parent < 0 or parent != int(evidence.graph_parents[child, slot]):
                continue
            support = np.asarray(
                [
                    evidence.parent_bootstrap[child, slot],
                    evidence.parent_loco[child, slot],
                    evidence.graph_parent_bootstrap[child, slot],
                    evidence.graph_parent_loco[child, slot],
                ]
            )
            cutoffs = (
                thresholds.parent_bootstrap,
                thresholds.lobo_fraction,
                thresholds.parent_bootstrap,
                thresholds.lobo_fraction,
            )
            if np.all(np.isfinite(support)) and np.all(support >= cutoffs):
                if not evidence.orientation_resolved[child, slot]:
                    withheld += 1
                    continue
                parents[child, slot] = parent
                supported[child, slot] = True
                retained += 1
        if retained:
            count_minimum[child] = max(int(count_minimum[child]), retained)
            status[child] = "marginal_parent_support"
        elif withheld:
            status[child] = "marginal_parent_orientation_unresolved"
    return PartialEdges(
        parents,
        supported,
        exact,
        count_minimum,
        count_maximum,
        calls.state.copy(),
        tuple(status),
        ("unit_resampling",) * n,
    )


def coverage_rows(
    rows: np.ndarray,
    scores: np.ndarray,
    coverage: float,
    *,
    counts: np.ndarray | None = None,
    reverse: bool = False,
) -> tuple[int, ...]:
    """Fewest rows, by descending support probability (ties by row), carrying ``coverage`` mass.

    When bootstrap configuration ``counts`` are supplied and have positive total mass over ``rows``, empirical
    bootstrap frequencies define the within-state probabilities so candidate sets reflect unit-resampling
    uncertainty rather than untempered composite-likelihood softmax. Falls back to finite ``scores`` softmax
    only when ``counts`` are omitted or all zero on ``rows``.

    Probabilities in one tie class (probability quantum, ``core.ties``) are tied: they are ordered by row and a
    cut inside a class keeps the whole class (GL noise reorders near-equal probabilities)."""
    candidate_rows = np.asarray(rows, dtype=np.int64)
    if not len(candidate_rows):
        return ()
    raw_counts: np.ndarray | None = None
    total_counts = 0.0
    if counts is not None:
        raw = np.asarray(counts[candidate_rows], dtype=np.float64)
        total_counts = float(np.sum(raw))
        if total_counts > 0.0:
            raw_counts = raw
            probabilities = raw / total_counts
        else:
            probabilities = softmax_finite(scores[candidate_rows])
    else:
        probabilities = softmax_finite(scores[candidate_rows])
    positive = probabilities > 0.0
    candidate_rows = candidate_rows[positive]
    probabilities = probabilities[positive]
    if raw_counts is not None:
        raw_counts = raw_counts[positive]
    if not len(candidate_rows):
        return ()
    ranked = tie_rules.tie_classes(
        probabilities,
        tie_rules.tie_quantum(0.0, "probability"),
        content=[int(row) for row in candidate_rows],
        descending=True,
        reverse=reverse,
    )
    selected = []
    cumulative = 0.0
    cut_class = None
    for position in ranked.order:
        if cut_class is not None and ranked.classes[position] != cut_class:
            break
        selected.append(int(candidate_rows[position]))
        if raw_counts is not None:
            cumulative += float(raw_counts[position])
            reached = (cumulative / total_counts) >= coverage
        else:
            cumulative += float(probabilities[position])
            reached = cumulative >= coverage
        if cut_class is None and reached:
            cut_class = ranked.classes[position]
    return tuple(selected)


def support_sides(
    child_rows: np.ndarray,
    state: int,
    row: int,
    alternatives: Alternatives,
    decision_scores: np.ndarray,
    coverage: float,
    *,
    counts: np.ndarray | None = None,
    reverse: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """(Parent1 side, Parent2 side, configuration rows) of the evidence set of an M1/M2 state.

    M1: the parents of the covering rows. M2 (parents unordered): one row gives its two sides; if
    every covering pair shares one parent, that parent is one side (Parent1 when it is the local
    row's first parent) and the other parents form the other side; otherwise no factorisation
    (CLASS-B note: base documented conditional sides here but returned none).
    """
    if state not in (M1, M2):
        return (), (), ()
    states = alternatives.states
    support = coverage_rows(
        child_rows[states[child_rows] == state],
        decision_scores,
        coverage,
        counts=counts,
        reverse=reverse,
    )
    if not support:
        return (), (), ()
    rows = alternatives.rows
    if state == M1:
        return tuple(dict.fromkeys(int(rows[r, 1]) for r in support)), (), support
    pairs = [frozenset((int(rows[r, 1]), int(rows[r, 2]))) for r in support]
    if len(pairs) == 1:
        a, b = int(rows[support[0], 1]), int(rows[support[0], 2])
        if row >= 0 and (a == int(rows[row, 2]) or b == int(rows[row, 1])):
            a, b = b, a
        return (a,), (b,), support
    common = set(pairs[0])
    for pair in pairs[1:]:
        common.intersection_update(pair)
    if len(common) == 1:
        fixed = next(iter(common))
        variable = tuple(sorted({parent for pair in pairs for parent in pair if parent != fixed}))
        if row >= 0 and int(rows[row, 1]) == fixed:
            return (fixed,), variable, support
        return variable, (fixed,), support
    return (), (), support


def candidate_sets(
    calls: ConfigurationCalls,
    partial: PartialEdges,
    full: Selection,
    alternatives: Alternatives,
    resampling: Resampling,
    orientation_log_odds: np.ndarray,
    config: PedigreeParameters,
) -> CandidateSets:
    """Released candidate sets: supported singleton sides, side candidates, configuration sets."""
    thresholds = config.release.thresholds
    cutoff = orientation_cutoff(config)
    boot, loco = resampling.bootstrap, resampling.loco
    n = len(calls.state)
    parents = np.full((n, 2), NO_PARENT, dtype=np.int64)
    sides: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    configurations, statuses = [], []
    exact = calls.row >= 0
    for child in range(n):
        state = int(calls.state[child])
        first: tuple[int, ...]
        second: tuple[int, ...]
        configuration_rows: tuple[int, ...]
        if state == UNRESOLVED:
            first, second, configuration_rows = (), (), ()
        else:
            first, second, configuration_rows = support_sides(
                alternatives.child_rows[child],
                int(full.local_state[child]),
                int(full.local_row[child]),
                alternatives,
                full.decision_scores,
                config.release.support_set_coverage,
                counts=boot.local_configuration,
                reverse=config.reverse_conventions,
            )
        for slot, side in enumerate((first, second)):
            if len(side) != 1:
                continue
            parent = int(side[0])
            if (
                boot.fraction(boot.local_parent[child, parent]) >= thresholds.parent_bootstrap
                and loco.fraction(loco.local_parent[child, parent]) >= thresholds.lobo_fraction
                and orientation_log_odds[child, parent] >= cutoff
            ):
                parents[child, slot] = parent
        if state == UNRESOLVED:
            status = (
                calls.status[child]
                if calls.status[child] == "unresolved_no_stable_parent"
                else "unresolved_below_state_support"
            )
        elif exact[child]:
            status = "exact_configuration"
        elif np.any(parents[child] >= 0):
            status = "partial_parent_with_candidate_set"
        elif first or second or configuration_rows:
            status = "candidate_set_identity_unresolved"
        else:
            status = "parent_state_only"
        configurations.append(
            tuple(tuple(int(parent) for parent in alternatives.rows[r, 1:] if parent >= 0) for r in configuration_rows)
        )
        sides.append((tuple(first), tuple(second)))
        # Exact calls always populate their released parents even when the 95% bootstrap candidate set has >1 row.
        # Retained marginal edges replace the sides (no complete configuration is invented).
        if exact[child]:
            parents[child] = _row_parents(alternatives.rows, int(calls.row[child]))
        elif not partial.exact[child] and np.any(partial.supported[child]):
            side_list = list(sides[-1])
            for slot in range(2):
                if partial.supported[child, slot]:
                    parent = int(partial.parents[child, slot])
                    other = 1 - slot
                    if parents[child, other] == parent:
                        parents[child, other] = NO_PARENT
                    if parent in side_list[other]:
                        side_list[other] = tuple(p for p in side_list[other] if p != parent)
                    parents[child, slot] = parent
                    side_list[slot] = (parent,)
            sides[-1] = (side_list[0], side_list[1])
            status = partial.status[child]
        statuses.append(status)
    return CandidateSets(parents, tuple(sides), tuple(configurations), exact, tuple(statuses))
