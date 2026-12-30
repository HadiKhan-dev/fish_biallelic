"""Nominate complete paths from the same prefix and suffix evidence.

At a cut replace i by i|j, by h|i, or by both. Keeping both
with j=i adds a single new chromosome. Keep the fitted transitions on either flank and compare
uniform named mass for a split or fitted mass for a replacement. This
conditional comparison ranks hypotheses for a complete stationary refit.
"""

from collections import Counter
from dataclasses import dataclass
from math import exp, log, sqrt

import numpy as np
from numba import literally, njit

from .local_sweep import _add, _log, _mul
from .path_cycle import _classes, _incident, _rank, _scores, _signature, _tile_width
from .path_search import _SCORE_TOLERANCE, _continuity, _marked_cuts, _row_code
from .path_sum import _LOG_TINY, _advance, _pack, _transfer


@dataclass(frozen=True)
class Splits:
    """Ranked (first right bin, i, j, h, gain in nats) and search losses.

    endpoints holds one-sided (cut, i, donor, prefix or suffix, gain)
    changes. omitted counts untested splits across all cuts. tied reports
    co-leaders per cut, affected identifies rows at unresolved boundaries.
    """

    ranked: tuple
    omitted: int
    tied: tuple[dict, ...]
    affected: tuple[tuple[int, int], ...]
    endpoints: tuple = ()
    ends_omitted: int = 0
    narrower: Splits | None = None


@njit
def _flanks(transfer, offsets, labels, p, left, right, b, reset):
    """Meet halfway across the edge. Two half redraws compose to reset."""
    n, m = len(left), len(p)
    lp = np.log(p)
    trial = np.full(m, log((1.-p[-1])/m))
    trial[-1] = lp[-1]
    half = reset / (1. + sqrt(1.-reset))
    front = np.empty((n, m, m))
    back = np.empty_like(front)
    linear = np.empty(n, np.bool_)
    packed = np.empty((m, m, 2))
    tmp = np.empty((m, m))
    row, col = np.empty(m), np.empty(m)
    baseline = 0.
    for s in range(n):
        x, y = front[s], back[s]
        _pack(transfer[s], offsets[b-1], labels[b-1], labels[b-1, -1]+1, packed, False)
        _transfer(left[s, b-1], packed, tmp, True, False)
        # A fitted named frequency is positive. An unused unexplained
        # state has zero weight in both trials and no conditional data.
        for a in range(m):
            for d in range(m):
                prior = lp[a] + lp[d]
                tmp[a, d] = tmp[a, d] - prior if prior > -np.inf else 0.
        _advance(tmp, lp, half, x, row, col)
        _pack(transfer[s], offsets[b], labels[b], labels[b, -1]+1, packed, False)
        _transfer(right[s, b], packed, tmp, False, False)
        _advance(tmp, lp, half, y, row, col)
        z = -np.inf
        for a in range(m):
            for d in range(m):
                z = np.logaddexp(z, x[a, d] + y[a, d] + lp[a] + lp[d])
                x[a, d] += trial[a] + trial[d]
        hx, hy = x.max(), y.max()
        # Use scaled products when every contribution stays representable.
        linear[s] = (hx-x.min()) + (hy-y.min()) <= -_LOG_TINY - 2*log(m+1)
        if linear[s]:
            z -= hx + hy
            for a in range(m):
                for d in range(m):
                    x[a, d] = exp(x[a, d] - hx)
                    y[a, d] = exp(y[a, d] - hy)
        baseline += z
    return front, back, linear, baseline


@njit
def _joint(x, y, i, u, v, scores, endpoints, weights, linear):
    """Contract both directions once for one-ended and two-ended edits.

    The proposal with one extra path has uniform named weights at the
    cut. A replacement retains the original mass of i and its partners.
    weights converts each temporary weight back to its fitted value.
    """
    linear = literally(linear)
    k = len(u)
    untouched = original = 0. if linear else -np.inf
    for t in range(k+1):
        if t == i:
            continue
        for a in range(k+1):
            if a != i:
                term = _mul(x[t, a], y[t, a], linear)
                untouched = _add(untouched, term, linear)
                ratio = _mul(weights[t], weights[a], linear)
                original = _add(original, _mul(term, ratio, linear), linear)
    for j in range(k):
        first = _mul(x[i, i], y[j, j], linear)
        second = _mul(x[j, j], y[i, i], linear)
        tail, head = _mul(first, weights[i], linear), _mul(second, weights[i], linear)
        for t in range(k+1):
            if t != i:
                a = _incident(x, y, i, j, t, linear)
                b = _incident(x, y, j, i, t, linear)
                first, second = _add(first, a, linear), _add(second, b, linear)
                tail = _add(tail, _mul(weights[t], a, linear), linear)
                head = _add(head, _mul(weights[t], b, linear), linear)
        endpoints[0, j] += _log(_add(original, _mul(weights[i], head, linear), linear), linear)
        endpoints[1, j] += _log(_add(original, _mul(weights[i], tail, linear), linear), linear)
        u[j], v[j] = _add(untouched, first, linear), second
    for j in range(k):
        for h in range(k):
            cross = _add(_mul(x[i, h], y[j, i], linear), _mul(x[h, i], y[i, j], linear), linear)
            total = _add(_add(u[j], v[h], linear), cross, linear)
            scores[j, h] += _log(total, linear)


@njit
def _leaders(scores, slot, tol, moves, rows):
    """Keep co-winners together, even when only their count and rows fit."""
    peak = scores.max()
    if peak == -np.inf:
        return peak, 0
    k = len(scores)
    if slot != k:
        rows[slot] = True
    count = 0
    for a in range(k):
        for h in range(k):
            if scores[a, h] >= peak-tol:
                rows[a] = rows[h] = True
                if count < k:
                    moves[count, 0] = a if slot == k else slot
                    moves[count, 1], moves[count, 2] = a, h
                count += 1
    return peak, count


@njit
def _splits(i, state, weights_and_logs):
    """All partners of i for one sample slice, including both endpoint rows."""
    front, back, linear, base = state
    weights, lw = weights_and_logs
    k = len(weights)-1
    u, v = np.empty(k), np.empty(k)
    result = np.full((k+2, k), -base)
    scores, endpoints = result[:k], result[k:]
    for s in range(len(front)):
        if linear[s]:
            _joint(front[s], back[s], i, u, v, scores, endpoints, weights, True)
        else:
            _joint(front[s], back[s], i, u, v, scores, endpoints, lw, False)
    return result


@njit(cache=True, nogil=True)
def _nominate(transfer, offsets, labels, p, left, right, b, reset, forward, reverse, costs, charge, tol):
    """Complete a cut before publishing any birth, replacement or split."""
    k = len(p)-1
    step = _tile_width(k)
    states = [_flanks(transfer[a:a+step], offsets, labels, p, left[a:a+step],
                      right[a:a+step], b, reset) for a in range(0, len(transfer), step)]
    births = np.full((k, k), -np.inf)
    gains, counts = np.empty(k+1), np.empty(k+1, np.int64)
    moves = np.empty((k+1, k, 3), np.int64)
    rows = np.zeros((k+1, k), np.bool_)
    weights = p*((k+1)/(1.-p[-1]))
    weights[-1] = 1.
    endpoints = np.empty((2, k, k))
    # Charge the shared transition and birth terms once, after summing
    # every observation. Only the complete scores can resolve a tie.
    lw = np.log(weights)
    for i in range(k):
        terms = _scores(states, i, _splits, (weights, lw))
        scores = terms[:k]
        for j in range(k):
            endpoints[0, i, j] = terms[k, j] + (costs[i,i] - costs[j,i]) if reverse[j,i] else -np.inf
            endpoints[1, i, j] = terms[k+1, j] + (costs[i,i] - costs[i,j]) if forward[i,j] else -np.inf
            for h in range(k):
                value = scores[j,h] + charge + costs[i,i] - costs[i,j] - costs[h,i]
                if j == i and forward[h,i] and reverse[h,i]:
                    births[i,h] = value
                scores[j,h] = value if forward[i,j] and reverse[h,i] else -np.inf
        gains[i], counts[i] = _leaders(scores, i, tol, moves[i], rows[i])
    gains[k], counts[k] = _leaders(births, k, tol, moves[k], rows[k])
    return moves, gains, counts, rows, endpoints


def _eligible(prefix, suffix, b, row):
    """Distinct fresh splices and how many begin at this cut."""
    a, d = prefix[b], suffix[b]
    k = len(a)
    occupied = np.zeros((k, k), bool)
    occupied[a, d] = True
    absent = ~occupied[a[:, None], d]

    def first(classes):
        reps = np.zeros(k, bool)
        reps[np.unique(classes, return_index=True)[1]] = True
        return reps

    forward = absent & first(d)
    reverse = absent & first(a)[:, None]
    birth = forward & reverse
    total = int(birth.sum() + forward.sum(1) @ reverse.sum(0))
    if b > 1 and total:
        # A word appears on a contiguous interval of cuts. It can be
        # made one cut earlier if its suffix has a representative matching
        # the last prefix symbol. For a split the middle i stays fixed.
        same = row[:, None] == row
        can = np.zeros_like(same)
        np.logical_or.at(can, d, same)
        earlier = can[d].T
        total -= int((birth & earlier).sum() + (forward & earlier).sum(1) @ (reverse & same).sum(0))
    return forward, reverse, total


def split_moves(grid, panel, *, messages, limit=None, next_limit=0):
    """Rank one best split per slot and one best simple addition per cut.

    Rank a repeated panel by its strongest cut. Keep at most K complete
    proposals, withholding ties that cannot fit in full. Work O(B N K³),
    private storage O(N K²) per active cut. Return only O(K²) values.
    When requested, also select the next budget from the same complete
    ranking. A tie crossing that budget can change the affected rows.
    """
    paths = panel.paths
    bins, k = paths.shape
    limit = k if limit is None else min(limit, k)
    if k < 2 or bins < 2:
        return Splits((), 0, (), ())
    prefix = _classes(paths)
    suffix = _classes(paths[::-1])[::-1]
    transfer, offsets, labels, p, reset = grid.args(paths, panel.frequency)
    stay, penalty = _continuity(grid)
    cost = np.vstack((np.zeros(k), np.cumsum(penalty[:, None]*(paths[1:] != paths[:-1]), axis=0)))
    charge = log(k+1) + stay - _row_code(grid)
    tol = _SCORE_TOLERANCE

    def probe(b):
        forward, reverse, fresh = _eligible(prefix, suffix, b, paths[b-1])
        if reset[b-1] == 1. or not forward.any():
            return b, fresh, None
        splice = (cost[b-1, :, None] + (cost[-1]-cost[b])
                  + penalty[b-1]*(paths[b-1, :, None] != paths[b]))
        result = _nominate(transfer, offsets, labels, p, messages.left, messages.right, b, reset[b-1],
                           forward, reverse, splice, charge, tol)
        return b, fresh, result

    def condense(b, result):
        moves, gains, counts, rows, endpoints = result
        # Distinct at this cut. The (K+1)th score bounds the global Kth
        # even when many cuts elsewhere produce the same proposal.
        order = np.argsort(-gains)
        over = order[np.cumsum(counts[order]) > k]
        bound = gains[over[0]] if len(over) else -np.inf
        edits = [(b, *map(int, move), float(gains[i])) for i in np.flatnonzero(gains > bound+tol)
                 for move in moves[i, :counts[i]]]
        crossing = (counts > 0) & (gains >= bound-tol) & (gains <= bound+tol)
        if counts[crossing].sum() < 2:
            crossing.fill(False)
        ties = (counts > 1) | crossing
        record = ()
        if ties.any():
            record = dict(cut=b, groups=tuple((int(i), float(gains[i]), int(counts[i]))
                                               for i in np.flatnonzero(ties)),
                          rows=tuple(map(int, np.flatnonzero(rows[crossing].any(axis=0)))))
        ends = [(b, int(i), int(j), int(side), float(endpoints[side, i, j]))
                for side, i, j in np.argwhere(endpoints > tol)]
        return edits, record, bound, ends

    ranks, replacements, tied = {}, {}, []
    tied_rows = np.zeros((k, bins), bool)
    floor = -np.inf
    following = np.full((k, k), bins, np.int64)
    # As cuts move left, only the next mismatch for each pair changes.
    total = 0
    for b, fresh, result in grid.map_work(probe, range(bins-1, 0, -1)):
        total += fresh
        row = paths[b]
        following[row[:, None] != row] = b
        if result is None:
            continue
        edits, record, bound, ends = condense(b, result)
        floor = max(floor, bound)
        if record:
            tied.append(record)
            for a in record["rows"]:
                tied_rows[a, b] = True
        for edit in ends:
            _, i, j, side, gain = edit
            # _signature removes the left source of a splice. For a
            # new prefix the removed row is the right source instead.
            edge = (i, j) if side else (j, i)
            changes = Counter(dict(_signature((edge,), b, prefix, suffix, following)))
            if not side:
                changes[bins, prefix[-1, j], 0] += 1
                changes[bins, prefix[-1, i], 0] -= 1
            key = tuple(sorted((word, n) for word, n in changes.items() if n))
            if key not in replacements or gain > replacements[key][-1]+tol:
                replacements[key] = edit
        for edit in edits:
            _, i, j, h, gain = edit
            changes = Counter(dict(_signature(((i, j), (h, i)), b, prefix, suffix, following)))
            changes[bins, prefix[-1, h], 0] += 1  # h itself remains
            key = tuple(sorted((word, n) for word, n in changes.items() if n))
            if key not in ranks or gain > ranks[key][-1]+tol:
                ranks[key] = edit

    def select(limit, narrower=None):
        affected = tied_rows.copy()
        ranked, threshold = _rank(ranks, limit, floor, tol)
        ends, cutoff = _rank(replacements, limit, -np.inf, tol)
        if len(ranked) < limit:
            for b, i, j, h, gain in ranks.values():
                if abs(gain-threshold) <= tol:
                    affected[i, b] = affected[j, b] = affected[h, b] = True
        if len(ends) < limit:
            for b, i, j, _, gain in replacements.values():
                if abs(gain-cutoff) <= tol:
                    affected[i, b] = affected[j, b] = True
        unresolved = _marked_cuts(affected)
        return Splits(ranked, total-len(ranked), tuple(tied), unresolved, ends, len(replacements)-len(ends), narrower)

    return select(limit, select(next_limit) if next_limit else None)
