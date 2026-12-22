"""Nearest-shadow family policy shared by join and refinement.

Callers supply their exact scorer and decision key. The total test is a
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
    allow_clamped_prune: bool = False,
    track_min_accept: bool = False,
    combinations: int | None = None,
):
    """Exact lossless branch-and-bound over ``choices`` using additive per-slot sequence-margin bounds.

    ``slot_bounds[i][j] = (lo, hi)`` must satisfy:
        ``base_margin + sum_i lo_i[idx_i] <= sequence_margin(path) <= base_margin + sum_i hi_i[idx_i]``
    for every path in ``itertools.product(*choices)``. Returns
    ``(decisions, best_decision, complete, unresolved, fallback_batch)``.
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
        return [], None, False, False, False

    # When the family fits within budget and every leaf is provably clamped at total_margin,
    # all leaves tie on (accept_larger=True, margin=total_margin) and compete on sequence.loso_margin
    # (and count band / ambiguity). Defer straight to batched family evaluation for exactness & speed.
    if not allow_clamped_prune and finite_bounds and (global_lo - eps) >= (total_margin - eps):
        return [], None, False, False, True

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
    best_reject = None
    best_reject_metric = None
    best_reject_v_idx: tuple[int, ...] | None = None
    best_accept = None
    best_accept_metric = None
    best_accept_v_idx: tuple[int, ...] | None = None

    def _eval_leaf(v_idx: tuple[int, ...]) -> None:
        nonlocal has_accept, has_reject, best_decision, best_metric, best_v_idx
        nonlocal best_reject, best_reject_metric, best_reject_v_idx
        nonlocal best_accept, best_accept_metric, best_accept_v_idx
        if v_idx in evaluated_leaves:
            return
        res = evaluate([_to_path(v_idx)], False)[0]
        evaluated_leaves.add(v_idx)
        decisions_in_order.append((v_idx, res))
        vm = (res.margin, res.sequence.loso_margin)
        if res.accept_larger:
            has_accept = True
            if best_accept_metric is None or vm < best_accept_metric or (
                vm == best_accept_metric
                and best_accept_v_idx is not None
                and (v_idx > best_accept_v_idx if reverse else v_idx < best_accept_v_idx)
            ):
                best_accept_metric = vm
                best_accept_v_idx = v_idx
                best_accept = res
        else:
            has_reject = True
            if best_reject_metric is None or vm < best_reject_metric or (
                vm == best_reject_metric
                and best_reject_v_idx is not None
                and (v_idx > best_reject_v_idx if reverse else v_idx < best_reject_v_idx)
            ):
                best_reject_metric = vm
                best_reject_v_idx = v_idx
                best_reject = res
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
        # 1. Keep any subtree that can produce a rejecting leaf or beat/tie best_reject.
        if can_reject_globally and lo_s <= 0.0:
            if not has_reject:
                return False
            if lo_s <= best_reject.margin:
                return False
        # 2. Keep any subtree that can produce a needed accepting leaf:
        #    - until has_accept is proven, OR
        #    - to certify exact best_accept (when all-accept or when tracking per-verdict minimizers).
        if can_accept_globally and hi_s > 0.0:
            if not has_accept:
                return False
            if (not has_reject) or track_min_accept:
                if best_accept.margin < total_margin - eps:
                    if lo_s <= best_accept.margin:
                        return False
                else:
                    # Clamped at total_margin: never prune admitted families where sequence.loso_margin
                    # breaks ties and sets decision.band / decision.ambiguous.
                    if not allow_clamped_prune:
                        return False
                    if lo_s <= total_margin or lo_s <= best_accept.margin:
                        return False
        return True

    # Seed with conventional incumbent first (guaranteed evaluated on budget exhaustion), then
    # extremal leaves (min lower bound & max upper bound if sign can vary) if not already certified.
    incumbent_idx = tuple(len(choices[slot]) - 1 if reverse else 0 for slot in varying)
    _eval_leaf(incumbent_idx)
    incumbent_decision = decisions_in_order[0][1]
    if allow_clamped_prune and m > 0 and best_accept is not None and best_accept.margin >= total_margin - eps:
        # On overflow clamped families, evaluate both canonical corners when budget allows so
        # forward and reverse conventions evaluate the same symmetric corner pair.
        other_idx = tuple(0 if reverse else len(choices[slot]) - 1 for slot in varying)
        if len(evaluated_leaves) < budget and other_idx not in evaluated_leaves:
            _eval_leaf(other_idx)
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
        return [res for _, res in decisions_in_order], best_decision, True, has_accept and has_reject, False

    def _clamped_accept_blocks_pruning() -> bool:
        return (
            not allow_clamped_prune
            and best_accept is not None
            and best_accept.margin >= total_margin - eps
            and ((not has_reject) or track_min_accept)
        )

    # If the family is admitted and already known to be all-accept clamped after seeding min_tup,
    # defer immediately to batched family evaluation instead of walking leaves one by one.
    if _clamped_accept_blocks_pruning() and not can_reject_globally and not _subtree_prunable(global_lo, global_hi):
        return [], None, False, False, True

    def _next_unpruned(depth: int, start_rank: int, p_dlo: float, p_dhi: float) -> int:
        opts = ordered[depth]
        for rank in range(start_rank, len(opts)):
            d_lo, d_hi, _ = opts[rank]
            if not _subtree_prunable(global_lo + (p_dlo + d_lo), global_hi - (p_dhi + d_hi)):
                return rank
            # ordered[depth] is sorted by nondecreasing d_lo; if even the parent's upper bound
            # global_hi - p_dhi cannot rescue this d_lo, no later sibling can survive pruning.
            if _subtree_prunable(global_lo + (p_dlo + d_lo), global_hi - p_dhi):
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

    clamp_fallback_limit = min(
        combinations if combinations is not None else budget,
        max(8, min(32, (combinations // 4) if combinations is not None else (budget // 32))),
    )
    max_expansions = min(max(4096, (budget + 4) * (m + 1) * 4), max(4 * (m + 1), _MAX_BNB_EXPANSIONS))
    expansions = 0
    exhausted_budget = False
    while heap:
        c_dlo, neg_depth, _, parent_id, rank, c_dhi = heapq.heappop(heap)
        if _subtree_prunable(global_lo + c_dlo, global_hi):
            break
        if _clamped_accept_blocks_pruning() and len(evaluated_leaves) >= clamp_fallback_limit:
            return [], None, False, False, True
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
    return decisions, selected, complete, unresolved, False


def _bounded_shadow_subset(choices, incumbent: tuple, budget: int, *, reverse: bool) -> list[tuple]:
    """Deterministic, reverse- and chromosome-mirror-symmetric subset of up to ``budget`` canonical shadow paths (m3 / D06-06).

    Avoids the ``budget -> 1`` collapse when a passing family exceeds ``budget`` without materialising
    ``itertools.product(*choices)``: admits both corners (``incumbent`` and its opposite), atomic
    slot-mirror pairs/quadruples of 1-slot perturbations from both corners, then atomic mirror-dual
    outer/inner interleaved mixed-radix orbits up to ``budget``, returned in canonical sorted order.
    Uses sparse corner-diff keys when ``n_var > 64`` so large-length domains run in
    ``O(budget * len(choices))`` time and memory.
    """
    if budget <= 1:
        return [incumbent]
    first_corner = tuple(opts[0] for opts in choices)
    last_corner = tuple(opts[-1] for opts in choices)
    varying = [i for i, opts in enumerate(choices) if len(opts) > 1]
    n_var = len(varying)
    if n_var == 0:
        return [incumbent]

    max_rank = budget * 4 + 8
    # When n_var > 64 and every varying slot has distinct endpoints, any sparse diff with <= 30 edits
    # from first_corner is strictly disjoint from any <= 30-edit diff from last_corner (triangle
    # inequality on Hamming distance >= n_var > 64), giving O(1)-size exact path keys without O(L)
    # list copies during candidate search.
    use_sparse = n_var > 64 and max_rank < (1 << 30) and all(choices[s][0] != choices[s][-1] for s in varying)

    if use_sparse:
        picked_keys: set[tuple] = {(False, ()), (True, ())}

        def _admit_key_orbit(candidates: list[tuple]) -> None:
            new_items: set[tuple] = set()
            for cand in candidates:
                if cand not in picked_keys:
                    new_items.add(cand)
            if new_items and len(picked_keys) + len(new_items) <= budget:
                picked_keys.update(new_items)

        distinct_cache: dict[int, bool] = {}

        def _opts_distinct(opts) -> bool:
            oid = id(opts)
            cached = distinct_cache.get(oid)
            if cached is not None:
                return cached
            is_dist = len(set(opts)) == len(opts)
            if len(distinct_cache) < 1024:
                distinct_cache[oid] = is_dist
            return is_dist

        for step in range((n_var + 1) // 2):
            rem_b = budget - len(picked_keys)
            if rem_b < 2:
                break
            s_l = varying[step]
            s_r = varying[n_var - 1 - step]
            pair_slots = (s_l,) if s_l == s_r else (s_l, s_r)
            opts_l = choices[s_l]
            opts_r = choices[s_r]
            n_l = len(opts_l)
            n_r = len(opts_r)
            max_opt = max(n_l, n_r)
            j_start = 1
            if rem_b < 4 and s_l != s_r and _opts_distinct(opts_l) and _opts_distinct(opts_r):
                j_start = min(n_l, n_r)
            for j in range(j_start, max_opt):
                rem_b = budget - len(picked_keys)
                if rem_b < 2:
                    break
                if rem_b < 4 and s_l != s_r and j < min(n_l, n_r) and _opts_distinct(opts_l) and _opts_distinct(opts_r):
                    break
                orbit: list[tuple] = []
                for slot in pair_slots:
                    opts = choices[slot]
                    n_opt = len(opts)
                    if j >= n_opt:
                        continue
                    v_lo = opts[j]
                    v_hi = opts[n_opt - 1 - j]
                    orbit.append((False, () if v_lo == opts[0] else ((slot, v_lo),)))
                    orbit.append((True, () if v_hi == opts[-1] else ((slot, v_hi),)))
                _admit_key_orbit(orbit)

        if len(picked_keys) < budget:
            order_lr: list[int] = []
            order_rl: list[int] = []
            for step in range(n_var // 2):
                s_l = varying[step]
                s_r = varying[n_var - 1 - step]
                order_lr.append(s_l)
                order_lr.append(s_r)
                order_rl.append(s_r)
                order_rl.append(s_l)
            if n_var % 2 == 1:
                mid = varying[n_var // 2]
                order_lr.append(mid)
                order_rl.append(mid)
            orders = (order_lr,) if order_lr == order_rl else (order_lr, order_rl)
            rank = 0
            while len(picked_keys) < budget and rank < max_rank:
                orbit = []
                exhausted = False
                for slot_order in orders:
                    rem = rank
                    edits_fwd: list[tuple[int, object]] = []
                    edits_bwd: list[tuple[int, object]] = []
                    for slot in slot_order:
                        if rem == 0:
                            break
                        opts = choices[slot]
                        base = len(opts)
                        rem, digit = divmod(rem, base)
                        if digit != 0:
                            v_f = opts[digit]
                            v_b = opts[base - 1 - digit]
                            if v_f != opts[0]:
                                edits_fwd.append((slot, v_f))
                            if v_b != opts[-1]:
                                edits_bwd.append((slot, v_b))
                    if rem > 0:
                        exhausted = True
                        break
                    edits_fwd.sort()
                    edits_bwd.sort()
                    orbit.append((False, tuple(edits_fwd)))
                    orbit.append((True, tuple(edits_bwd)))
                if exhausted:
                    break
                _admit_key_orbit(orbit)
                rank += 1

        materialized: list[tuple] = []
        for from_hi, edits in picked_keys:
            base_arr = list(last_corner if from_hi else first_corner)
            for slot, val in edits:
                base_arr[slot] = val
            materialized.append(tuple(base_arr))
        materialized.sort()
        return materialized

    picked: set[tuple] = {incumbent}
    other_corner = first_corner if reverse else last_corner
    if len(picked) < budget:
        picked.add(other_corner)

    def _admit_orbit(candidates: list[tuple]) -> None:
        new_items: set[tuple] = set()
        for cand in candidates:
            if cand not in picked:
                new_items.add(cand)
        if new_items and len(picked) + len(new_items) <= budget:
            picked.update(new_items)

    # Atomic 1-slot perturbations around both corners: pair slot k from the front with slot k from the back.
    for step in range((n_var + 1) // 2):
        rem_b = budget - len(picked)
        if rem_b <= 0 or (n_var >= 2 and rem_b < 2):
            break
        s_l = varying[step]
        s_r = varying[n_var - 1 - step]
        pair_slots = (s_l,) if s_l == s_r else (s_l, s_r)
        max_opt = max(len(choices[s]) for s in pair_slots)
        for j in range(1, max_opt):
            rem_b = budget - len(picked)
            if rem_b <= 0 or (n_var >= 2 and rem_b < 2):
                break
            orbit = []
            for slot in pair_slots:
                opts = choices[slot]
                n_opt = len(opts)
                if j >= n_opt:
                    continue
                p_lo = list(first_corner)
                p_lo[slot] = opts[j]
                orbit.append(tuple(p_lo))
                p_hi = list(last_corner)
                p_hi[slot] = opts[n_opt - 1 - j]
                orbit.append(tuple(p_hi))
            _admit_orbit(orbit)

    # Fill remaining budget with atomic 4-element mirror/reverse orbits using outer/inner interleaved
    # mixed-radix slot orders (order_lr and its exact chromosome-mirror dual order_rl).
    if len(picked) < budget:
        order_lr = []
        order_rl = []
        for step in range(n_var // 2):
            s_l = varying[step]
            s_r = varying[n_var - 1 - step]
            order_lr.append(s_l)
            order_lr.append(s_r)
            order_rl.append(s_r)
            order_rl.append(s_l)
        if n_var % 2 == 1:
            mid = varying[n_var // 2]
            order_lr.append(mid)
            order_rl.append(mid)
        orders = (order_lr,) if order_lr == order_rl else (order_lr, order_rl)
        rank = 0
        while len(picked) < budget and rank < max_rank:
            orbit = []
            exhausted = False
            for slot_order in orders:
                rem = rank
                p_fwd = list(first_corner)
                p_bwd = list(last_corner)
                for slot in slot_order:
                    if rem == 0:
                        break
                    opts = choices[slot]
                    base = len(opts)
                    rem, digit = divmod(rem, base)
                    p_fwd[slot] = opts[digit]
                    p_bwd[slot] = opts[base - 1 - digit]
                if rem > 0:
                    exhausted = True
                    break
                orbit.append(tuple(p_fwd))
                orbit.append(tuple(p_bwd))
            if exhausted:
                break
            _admit_orbit(orbit)
            rank += 1

    return sorted(picked)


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
    track_min_accept: bool = False,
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
    admitted = combinations <= budget
    if total_passes and combinations > 1 and budget >= 1 and slot_bounds is not None and base_margin is not None:
        total_margin = float(diff.sum() - len(diff) * cost.start - cost.threshold)
        decisions, decision, complete, unresolved, fallback_batch = _bnb_shadow_family(
            choices,
            total_margin,
            budget,
            evaluate,
            reverse=reverse,
            slot_bounds=slot_bounds,
            base_margin=float(base_margin),
            allow_clamped_prune=not admitted,
            track_min_accept=bool(track_min_accept or decision_options is not None),
            combinations=combinations,
        )
        if not fallback_batch:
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
    enumerate_family = admitted and total_passes
    if enumerate_family:
        paths = itertools.product(*choices)
        multiple = combinations > 1
    elif total_passes and budget >= 1 and combinations > 1:
        # Smooth bounded subset evaluation on overflow (D06-06): evaluate up to ``budget`` canonical
        # shadow paths instead of collapsing from ``budget`` down to 1; pass multiple=False so
        # refinement's scorer evaluates only the bounded subset rather than the full Cartesian product.
        paths = _bounded_shadow_subset(choices, incumbent, budget, reverse=reverse)
        multiple = False
    else:
        paths = [incumbent]
        multiple = False
    decisions = evaluate(paths, multiple)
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
