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
# Signed-int64 ceiling on reported Cartesian domain sizes (19 digits, well below Python's
# 4,300-digit int_max_str_digits JSON limit) to avoid O((K B)^2 log K) bigint products.
MAX_COMBINATIONS = (1 << 63) - 1
# Ceiling on branch-and-bound heap pops per call so adversarial loose bounds fail safe as
# count_unverified with bounded heap RAM instead of spinning.
_MAX_BNB_EXPANSIONS = 500_000


def _bounded_combinations(choices, limit: int) -> tuple[int, bool]:
    """Return ``(min(prod(map(len, choices)), limit), overflowed)`` without building huge integers."""
    total = 1
    overflowed = False
    for opts in choices:
        count = len(opts)
        if count == 0:
            return 0, False
        if not overflowed and count > 1:
            if total > limit // count:
                overflowed = True
            else:
                total *= count
    return (limit if overflowed else total), overflowed


def _exact_sum(values: list[float]) -> float:
    """Faithfully rounded sum for finite terms; plain sum fallback if any term is non-finite or overflows."""
    if not all(math.isfinite(v) for v in values):
        return sum(values)
    try:
        return math.fsum(values)
    except OverflowError:
        return sum(values)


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
    varying = tuple(i for i, opts in enumerate(choices) if len(opts) > 1)
    m = len(varying)
    fixed_lo_terms = [float(base_margin)]
    fixed_hi_terms = [float(base_margin)]
    for i, opts in enumerate(choices):
        if len(opts) == 1:
            lo_i, hi_i = slot_bounds[i][0]
            fixed_lo_terms.append(float(lo_i))
            fixed_hi_terms.append(float(hi_i))

    ordered: list[tuple[tuple[float, float, int], ...]] = []
    lo_mins: list[float] = []
    hi_maxs: list[float] = []
    max_pick_list: list[int] = []
    varying_scale = 0.0
    for slot in varying:
        bnds = [(float(lo), float(hi)) for lo, hi in slot_bounds[slot]]
        for lo, hi in bnds:
            varying_scale += abs(lo) + abs(hi)
        lo_min = math.nan if any(math.isnan(lo) for lo, _ in bnds) else min(lo for lo, _ in bnds)
        hi_max = math.nan if any(math.isnan(hi) for _, hi in bnds) else max(hi for _, hi in bnds)
        lo_mins.append(lo_min)
        hi_maxs.append(hi_max)
        if math.isnan(hi_max):
            max_pick_list.append(len(bnds) - 1 if reverse else 0)
        else:
            max_pick_list.append(max(range(len(bnds)), key=lambda j: (bnds[j][1], j if reverse else -j)))
        # Accumulate nonnegative deltas from each slot's optimum so min_pick adds literal 0.0,
        # preventing left-to-right vs right-to-left FP drift from breaking deepest-first descent.
        ranked = [
            (
                0.0 if lo == lo_min or math.isnan(lo) or math.isnan(lo_min) else max(0.0, lo - lo_min),
                0.0 if hi == hi_max or math.isnan(hi) or math.isnan(hi_max) else max(0.0, hi_max - hi),
                j,
            )
            for j, (lo, hi) in enumerate(bnds)
        ]
        ranked.sort(key=lambda item: (item[0], -item[2] if reverse else item[2]))
        ordered.append(tuple(ranked))

    global_lo = _exact_sum(fixed_lo_terms + lo_mins)
    global_hi = _exact_sum(fixed_hi_terms + hi_maxs)
    fixed_scale = sum(abs(v) for v in fixed_lo_terms) + sum(abs(v) for v in fixed_hi_terms)
    eps = max(1e-9, (m + 4) * 1e-13) * (1.0 + fixed_scale + varying_scale)
    finite_bounds = math.isfinite(eps) and math.isfinite(global_lo) and math.isfinite(global_hi)
    # Provable global sign certificates before evaluating a single extra leaf.
    can_reject_globally = True if not finite_bounds else global_lo - eps <= 0.0
    can_accept_globally = True if not finite_bounds else global_hi + eps > 0.0

    if budget <= 0:
        return [], None, False, False

    base_path = [opts[0] for opts in choices]

    def _to_path(v_idx: tuple[int, ...]) -> tuple:
        p = list(base_path)
        for slot, opt_i in zip(varying, v_idx, strict=True):
            p[slot] = choices[slot][opt_i]
        return tuple(p)

    evaluated_leaves: set[tuple[int, ...]] = set()
    decisions_in_order: list[tuple[tuple[int, ...], object]] = []
    has_accept = False
    has_reject = False
    best_decision = None
    best_metric = None
    best_v_idx: tuple[int, ...] | None = None

    def _eval_leaf(v_idx: tuple[int, ...]) -> None:
        nonlocal has_accept, has_reject, best_decision, best_metric, best_v_idx
        if v_idx in evaluated_leaves:
            return
        res = evaluate([_to_path(v_idx)], False)[0]
        evaluated_leaves.add(v_idx)
        decisions_in_order.append((v_idx, res))
        if res.accept_larger:
            has_accept = True
        else:
            has_reject = True
        metric = (res.accept_larger, res.margin, res.sequence.loso_margin)
        if best_metric is None or metric < best_metric or (
            metric == best_metric and best_v_idx is not None and (v_idx > best_v_idx if reverse else v_idx < best_v_idx)
        ):
            best_metric = metric
            best_v_idx = v_idx
            best_decision = res

    def _subtree_prunable(sub_lo: float, sub_hi: float) -> bool:
        if not finite_bounds or math.isnan(sub_lo) or math.isnan(sub_hi):
            return False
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
            return lo_s > 0.0 or lo_s > best_decision.margin
        if best_decision.margin < total_margin - eps:
            return lo_s > best_decision.margin
        # When best_decision is clamped at total_margin (> 0), any subtree with lo_s > total_margin
        # guarantees every leaf accepts with the exact same margin == total_margin (only diagnostic
        # loso_margin can vary). Prune so clamped accepting families certify instead of exhausting budget.
        return lo_s > total_margin and lo_s > best_decision.margin

    # Seed with conventional incumbent first (guaranteed evaluated on budget exhaustion), then
    # extremal leaves (min lower bound & max upper bound if sign can vary) if not already certified.
    incumbent_idx = tuple(len(choices[slot]) - 1 if reverse else 0 for slot in varying)
    _eval_leaf(incumbent_idx)
    incumbent_decision = decisions_in_order[0][1]
    if not _subtree_prunable(global_lo, global_hi):
        if len(evaluated_leaves) < budget:
            min_tup = tuple(ordered[pos][0][2] for pos in range(m))
            if min_tup not in evaluated_leaves:
                _eval_leaf(min_tup)
        if can_accept_globally and can_reject_globally and len(evaluated_leaves) < budget:
            max_tup = tuple(max_pick_list)
            if max_tup not in evaluated_leaves:
                _eval_leaf(max_tup)

    if m == 0:
        return [res for _, res in decisions_in_order], best_decision, True, has_accept and has_reject

    def _next_unpruned(depth: int, start_rank: int, p_dlo: float, p_dhi: float) -> int:
        opts = ordered[depth]
        need_accept = not has_accept and can_accept_globally and (not finite_bounds or (global_hi - p_dhi) + eps > 0.0)
        for rank in range(start_rank, len(opts)):
            d_lo, d_hi, _ = opts[rank]
            if not _subtree_prunable(global_lo + (p_dlo + d_lo), global_hi - (p_dhi + d_hi)):
                return rank
            # ordered[depth] is sorted by nondecreasing d_lo; if sub_hi cannot rescue a child,
            # no later sibling can survive pruning either.
            if not need_accept:
                break
        return -1

    # Best-first branch-and-bound with O(1) parent-pointer nodes and lazy best-child/next-sibling
    # pushing (O(budget * m) heap nodes, deepest-first on tied delta_lo, symmetric under reverse).
    parents: list[int] = [-1]
    chosen: list[int] = [-1]
    node_dlo: list[float] = [0.0]
    node_dhi: list[float] = [0.0]
    heap: list[tuple[float, int, int, int, int, float]] = []
    seq = 0

    def _push(depth: int, parent_id: int, rank: int, p_dlo: float, p_dhi: float) -> None:
        nonlocal seq
        d_lo, d_hi, _ = ordered[depth - 1][rank]
        heapq.heappush(heap, (p_dlo + d_lo, -depth, seq, parent_id, rank, p_dhi + d_hi))
        seq += 1

    if not _subtree_prunable(global_lo, global_hi):
        first_rank = _next_unpruned(0, 0, 0.0, 0.0)
        if first_rank >= 0:
            _push(1, 0, first_rank, 0.0, 0.0)

    max_expansions = min(max(4096, (budget + 4) * (m + 1) * 4), max(4 * (m + 1), _MAX_BNB_EXPANSIONS))
    expansions = 0
    exhausted_budget = False
    while heap:
        c_dlo, neg_depth, _, parent_id, rank, c_dhi = heapq.heappop(heap)
        if _subtree_prunable(global_lo + c_dlo, global_hi):
            break
        if expansions >= max_expansions:
            exhausted_budget = True
            break
        expansions += 1
        depth = -neg_depth
        sib_rank = _next_unpruned(depth - 1, rank + 1, node_dlo[parent_id], node_dhi[parent_id])
        if sib_rank >= 0:
            _push(depth, parent_id, sib_rank, node_dlo[parent_id], node_dhi[parent_id])
        if _subtree_prunable(global_lo + c_dlo, global_hi - c_dhi):
            continue
        opt_j = ordered[depth - 1][rank][2]
        if depth == m:
            buf = [0] * m
            buf[m - 1] = opt_j
            cur = parent_id
            for pos in range(m - 2, -1, -1):
                buf[pos] = chosen[cur]
                cur = parents[cur]
            v_idx = tuple(buf)
            if v_idx not in evaluated_leaves:
                if len(evaluated_leaves) >= budget:
                    exhausted_budget = True
                    break
                _eval_leaf(v_idx)
            continue
        node_id = len(parents)
        parents.append(parent_id)
        chosen.append(opt_j)
        node_dlo.append(c_dlo)
        node_dhi.append(c_dhi)
        child_rank = _next_unpruned(depth, 0, c_dlo, c_dhi)
        if child_rank >= 0:
            _push(depth + 1, node_id, child_rank, c_dlo, c_dhi)

    complete = not exhausted_budget
    decisions_in_order.sort(key=lambda item: item[0])
    decisions = [res for _, res in decisions_in_order]
    unresolved = has_accept and has_reject
    # On budget exhaustion without proven opposed verdicts, return the conventional incumbent
    # (matching the non-B&B overflow policy) rather than a traversal-order-dependent partial leaf.
    selected = best_decision if (complete or unresolved) else incumbent_decision
    return decisions, selected, complete, unresolved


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
    budget = int(config.shadow_combinations)
    combinations, combinations_capped = _bounded_combinations(choices, max(MAX_COMBINATIONS, budget + 1))
    diff = np.asarray(larger, np.float64) - np.asarray(smaller, np.float64)
    total_passes = passes(diff, cost, True)
    incumbent = tuple(options[-1] if reverse else options[0] for options in choices)
    if total_passes and combinations > 1 and budget >= 1 and slot_bounds is not None and base_margin is not None:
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
            combinations_capped=combinations_capped,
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
        combinations_capped=combinations_capped,
        evaluated=len(decisions),
        complete=not combinations_capped and len(decisions) == combinations,
        resolved_by_total=not total_passes,
        unresolved=unresolved,
        count_unverified=total_passes and not admitted,
        incumbent_shadow=incumbent,
        verdicts=[d.accept_larger for d in decisions],
        sequence_margins=[d.sequence.margin for d in decisions],
        sequence_loso_margins=[d.sequence.loso_margin for d in decisions],
    )
    return decision, details
