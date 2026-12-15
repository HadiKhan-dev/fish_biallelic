"""Nearest-shadow family policy shared by join and refinement.

Callers supply their exact scorer and bootstrap stream. The total test is a
necessary acceptance condition, so a rejected total needs only its conventional
shadow. Computational overflow never supplies biological count evidence.
Method: docs/methods/assembly.md#aj33.
"""

from __future__ import annotations

import heapq
import itertools
import math

import numpy as np

from .criterion import passes

SHADOW_PRIOR = "smaller_k+nearest_shadow"


def _canonical_rank(indices: tuple[int, ...], radices: tuple[int, ...]) -> int:
    """Mixed-radix Cartesian index of ``indices`` in canonical ``itertools.product(*choices)`` order."""
    rank = 0
    for idx, base in zip(indices, radices, strict=True):
        rank = rank * base + idx
    return rank


def _bnb_shadow_family(
    choices,
    total_margin: float,
    budget: int,
    evaluate,
    *,
    reverse: bool,
    slot_bounds,
    base_margin: float,
):
    """Exact lossless branch-and-bound over ``choices`` using additive per-slot sequence-margin bounds.

    ``slot_bounds[i][j] = (lo, hi)`` must satisfy:
        ``base_margin + sum_i lo_i[idx_i] <= sequence_margin(path) <= base_margin + sum_i hi_i[idx_i]``
    for every path in ``itertools.product(*choices)``. Returns ``(decisions, best_decision, complete, unresolved)``.
    """
    n_slots = len(choices)
    varying = tuple(i for i, opts in enumerate(choices) if len(opts) > 1)
    m = len(varying)
    radices = tuple(len(choices[i]) for i in varying)
    fixed_lo = sum(float(slot_bounds[i][0][0]) for i in range(n_slots) if len(choices[i]) == 1)
    fixed_hi = sum(float(slot_bounds[i][0][1]) for i in range(n_slots) if len(choices[i]) == 1)
    base_lo = float(base_margin) + fixed_lo
    base_hi = float(base_margin) + fixed_hi
    varying_scale = sum(
        max(abs(float(lo)), abs(float(hi)))
        for slot in varying
        for lo, hi in slot_bounds[slot]
    )
    eps = 1e-9 * (1.0 + abs(base_lo) + abs(base_hi) + varying_scale)

    # Suffix min/max sums over varying slots for O(1) subtree [lo, hi] bounds.
    suf_lo = [0.0] * (m + 1)
    suf_hi = [0.0] * (m + 1)
    min_pick = [0] * m
    max_pick = [0] * m
    for pos in range(m - 1, -1, -1):
        slot = varying[pos]
        bnds = slot_bounds[slot]
        best_j = min(range(len(bnds)), key=lambda j: (float(bnds[j][0]), -j if reverse else j))
        top_j = max(range(len(bnds)), key=lambda j: (float(bnds[j][1]), j if reverse else -j))
        min_pick[pos] = best_j
        max_pick[pos] = top_j
        suf_lo[pos] = suf_lo[pos + 1] + float(bnds[best_j][0])
        suf_hi[pos] = suf_hi[pos + 1] + float(bnds[top_j][1])

    global_lo = base_lo + suf_lo[0]
    global_hi = base_hi + suf_hi[0]
    # Provable global sign certificates before evaluating a single extra leaf.
    can_reject_globally = global_lo - eps <= 0.0
    can_accept_globally = global_hi + eps > 0.0

    base_path = [opts[0] for opts in choices]

    def _to_path(v_idx: tuple[int, ...]) -> tuple:
        p = list(base_path)
        for slot, opt_i in zip(varying, v_idx, strict=True):
            p[slot] = choices[slot][opt_i]
        return tuple(p)

    evaluated_map: dict[tuple[int, ...], tuple[int, object]] = {}
    decisions_in_order: list = []
    has_accept = False
    has_reject = False
    best_decision = None
    best_key = None

    def _eval_leaf(v_idx: tuple[int, ...]) -> None:
        nonlocal has_accept, has_reject, best_decision, best_key
        if v_idx in evaluated_map:
            return
        path = _to_path(v_idx)
        res = evaluate([path], False)[0]
        rank = _canonical_rank(v_idx, radices)
        evaluated_map[v_idx] = (rank, res)
        decisions_in_order.append((rank, res))
        if res.accept_larger:
            has_accept = True
        else:
            has_reject = True
        tie_rank = -rank if reverse else rank
        key = (res.accept_larger, res.margin, res.sequence.loso_margin, tie_rank)
        if best_key is None or key < best_key:
            best_key = key
            best_decision = res

    def _subtree_prunable(sub_lo: float, sub_hi: float) -> bool:
        lo_s = sub_lo - eps
        hi_s = sub_hi + eps
        # Criterion (b): if unresolved is not yet proven, keep any subtree that could yield the missing sign.
        if not (has_accept and has_reject):
            if not has_reject and can_reject_globally and lo_s <= 0.0:
                return False
            if not has_accept and can_accept_globally and hi_s > 0.0:
                return False
        # Criterion (a): keep any subtree that could beat or tie best_decision.
        if best_decision is None:
            return False
        if not best_decision.accept_larger:
            if lo_s > 0.0:
                return True
            if best_decision.margin < total_margin - eps and lo_s > best_decision.margin:
                return True
            return False
        # best_decision accepts; prune only if strictly worse margin and total_margin does not clamp it.
        if best_decision.margin < total_margin - eps and lo_s > best_decision.margin:
            return True
        return False

    # Seed with conventional incumbent first (guaranteed evaluated on budget exhaustion), then
    # extremal leaves (min lower bound & max upper bound if sign can vary) for tight instant bounds.
    incumbent_idx = tuple(len(choices[slot]) - 1 if reverse else 0 for slot in varying)
    if budget >= 1:
        _eval_leaf(incumbent_idx)
    if len(evaluated_map) < budget:
        min_tup = tuple(min_pick)
        if min_tup not in evaluated_map:
            _eval_leaf(min_tup)
    if can_accept_globally and can_reject_globally and len(evaluated_map) < budget:
        max_tup = tuple(max_pick)
        if max_tup not in evaluated_map:
            _eval_leaf(max_tup)

    # Best-first branch-and-bound (deepest-first on tied lower bounds to bound heap size at O(budget * m)).
    # Tie-break prefixes symmetrically under reverse so budget exhaustion respects reversal convention.
    heap: list[tuple[float, int, tuple[int, ...], tuple[int, ...], float, float]] = []
    if not _subtree_prunable(global_lo, global_hi):
        heapq.heappush(heap, (global_lo, 0, (), (), base_lo, base_hi))

    exhausted_budget = False
    while heap:
        _, neg_depth, _, prefix, p_lo, p_hi = heapq.heappop(heap)
        depth = -neg_depth
        sub_lo = p_lo + suf_lo[depth]
        sub_hi = p_hi + suf_hi[depth]
        if _subtree_prunable(sub_lo, sub_hi):
            continue
        if depth == m:
            if prefix not in evaluated_map:
                if len(evaluated_map) >= budget:
                    exhausted_budget = True
                    break
                _eval_leaf(prefix)
            continue
        slot = varying[depth]
        bnds = slot_bounds[slot]
        for j, (lo_j, hi_j) in enumerate(bnds):
            c_lo = p_lo + float(lo_j)
            c_hi = p_hi + float(hi_j)
            c_sub_lo = c_lo + suf_lo[depth + 1]
            c_sub_hi = c_hi + suf_hi[depth + 1]
            if not _subtree_prunable(c_sub_lo, c_sub_hi):
                c_prefix = (*prefix, j)
                tie_prefix = tuple(-x for x in c_prefix) if reverse else c_prefix
                heapq.heappush(heap, (c_sub_lo, -(depth + 1), tie_prefix, c_prefix, c_lo, c_hi))

    complete = not exhausted_budget
    decisions_in_order.sort(key=lambda item: item[0])
    decisions = [res for _, res in decisions_in_order]
    unresolved = has_accept and has_reject
    return decisions, best_decision, complete, unresolved


def shadow_family_decision(
    choices,
    larger,
    smaller,
    cost,
    config,
    evaluate,
    *,
    reverse,
    decision_options=None,
    slot_bounds=None,
    base_margin: float | None = None,
):
    """Evaluate an admitted family or its conventional incumbent; reduce one rule.

    ``cost``: the decision's criterion.CountCost (the total test's code terms).

    ``evaluate(paths, multiple)`` returns decisions in Cartesian order.
    Score in canonical Cartesian order to align prefix-shared member vectors.
    Reversal changes the single incumbent and the reduction traversal: exact
    (verdict, margin, sequence LOSO margin) ties choose the last canonical member.
    When ``slot_bounds`` and ``base_margin`` are supplied, lossless branch-and-bound
    prunes provably dominated/non-sign-flipping subtrees so large ``K = 30`` families
    resolve cleanly without Cartesian blowup.
    """
    combinations = math.prod(map(len, choices))
    diff = np.asarray(larger, np.float64) - np.asarray(smaller, np.float64)
    total_passes = passes(diff, cost, True)
    budget = int(config.shadow_combinations)
    incumbent = tuple(options[-1] if reverse else options[0] for options in choices)
    if total_passes and combinations > 1 and slot_bounds is not None and base_margin is not None:
        total_margin = float(diff.sum() - len(diff) * cost.start - cost.threshold)
        decisions, decision, complete, unresolved = _bnb_shadow_family(
            choices,
            total_margin,
            budget,
            evaluate,
            reverse=reverse,
            slot_bounds=slot_bounds,
            base_margin=float(base_margin),
        )
        if decision_options is not None:
            decision_options.extend(decisions)
        assert not unresolved or not decision.accept_larger
        details = dict(
            nearest_choices=choices,
            combinations=combinations,
            evaluated=len(decisions),
            complete=complete,
            resolved_by_total=False,
            unresolved=unresolved,
            count_unverified=not complete,
            incumbent_shadow=incumbent,
            verdicts=[d.accept_larger for d in decisions],
            sequence_margins=[d.sequence.margin for d in decisions],
            sequence_loso_margins=[d.sequence.loso_margin for d in decisions],
        )
        return decision, details
    admitted = combinations <= budget
    enumerate_family = admitted and total_passes
    paths = itertools.product(*choices) if enumerate_family else [incumbent]
    decisions = evaluate(paths, enumerate_family and combinations > 1)
    if decision_options is not None:
        decision_options.extend(decisions)
    unresolved = total_passes and len({d.accept_larger for d in decisions}) > 1
    # The caller's score table follows canonical paths; reverse only the reduction.
    # A strictly smaller key always wins; the convention decides exact key ties.
    # min(..., key=(d.accept_larger, ...)) guarantees decision.accept_larger is False whenever unresolved is True.
    decision = min(
        reversed(decisions) if reverse else decisions,
        key=lambda d: (d.accept_larger, d.margin, d.sequence.loso_margin),
    )
    assert not unresolved or not decision.accept_larger
    details = dict(
        nearest_choices=choices,
        combinations=combinations,
        evaluated=len(decisions),
        complete=len(decisions) == combinations,
        resolved_by_total=not total_passes,
        unresolved=unresolved,
        count_unverified=total_passes and not admitted,
        incumbent_shadow=incumbent,
        verdicts=[d.accept_larger for d in decisions],
        sequence_margins=[d.sequence.margin for d in decisions],
        sequence_loso_margins=[d.sequence.loso_margin for d in decisions],
    )
    return decision, details
