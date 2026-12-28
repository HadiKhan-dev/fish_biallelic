"""Nominate shared tracts and score a fixed donor on the affected bins only."""

from math import exp, log

import numpy as np
from numba import literally, njit

from . import path_sum
from .local_sweep import _add, _log, _mul
from .path_search import _SCORE_TOLERANCE, _continuity, _signature


def _intervals(paths):
    """(recipient, donor, first, stop) in descending length, without equivalent words.

    A replaceable bin keeps another representative of the original name.
    Consider a whole replaceable stretch, a run disagreeing with one donor,
    and a constant contact set bounded by a donor on either side. For
    each ordered pair the members of each family are disjoint.
    """
    bins, k = paths.shape
    starts = [[] for _ in range(bins)]
    for i, row in enumerate(paths.T):
        same = paths == row[:, None]
        same[:, i] = False
        shared = same.any(axis=1)
        if not shared.any():
            continue
        island = np.cumsum(~shared)
        for j in range(k):
            if j == i:
                continue
            # Disagreement runs also give the trimmed edges of their
            # enclosing shared stretch, even across interior coincidences.
            edges = np.flatnonzero(np.diff(np.r_[False, shared & ~same[:, j], False]))
            first, stop = edges[::2], edges[1::2]
            for a, b in zip(first, stop, strict=True):
                starts[a].append((i, j, int(b)))
            split = np.r_[0, 1 + np.flatnonzero(np.diff(island[first])), len(first)]
            for lo, hi in zip(split[:-1], split[1:], strict=True):
                if hi - lo > 1:
                    starts[first[lo]].append((i, j, int(stop[hi - 1])))
        cuts = np.r_[0, 1 + np.flatnonzero((same[1:] != same[:-1]).any(axis=1)), bins]
        for a, b in zip(cuts[:-1], cuts[1:], strict=True):
            if shared[a]:
                adjacent = np.zeros(k, bool)
                if a:
                    adjacent |= same[a - 1]
                if b < bins:
                    adjacent |= same[b]
                for j in np.flatnonzero(adjacent & ~same[a]):
                    starts[a].append((i, int(j), int(b)))

    # After trimming, equal changed rows must have equal endpoints.
    # next_diff answers exact interval equality without hashing whole
    # words, reading their interiors again, or storing an axis of K² tables.
    next_diff = np.full((k, k), bins, np.int64)
    lengths = [[] for _ in range(bins + 1)]
    for a in range(bins - 1, -1, -1):
        next_diff[paths[a, :, None] != paths[a]] = a
        seen = {}
        for i, j, b in starts[a]:
            donors = seen.setdefault((i, b), [])
            if any(next_diff[j, t] >= b for t in donors):
                continue
            donors.append(j)
            lengths[b - a].append((i, j, a, b))
        starts[a].clear()
    return [item for group in reversed(lengths) for item in group]


def _prior(paths, cost, i, j, a, b):
    """Exact change of the interior and the two incident path-edge costs."""
    paid = np.zeros(paths.shape)
    np.cumsum(cost[:, None] * (paths[1:] != paths[:-1]), axis=0, out=paid[1:])
    gain = (paid[b - 1, i] - paid[a, i]) - (paid[b - 1, j] - paid[a, j])
    for before, after in ((a - 1, a), (b, b - 1)):
        active = (before >= 0) & (before < len(paths))
        u, v = before[active], after[active]
        old = paths[u, i[active]]
        same = (paths[v, i[active]] == old).astype(float)
        gain[active] += cost[np.minimum(u, v)] * ((paths[v, j[active]] == old) - same)
    return gain


def _frontier(priority, visits, budget):
    """Find the first unaffordable score and retain no part of its tie class."""
    # There are at most 3 B K(K-1) visits even before screening.
    prices = np.repeat(priority, visits)
    index = len(prices) - budget - 1
    prices.partition(index)
    floor = float(prices[index])
    # Close consecutive ties above the cutoff in linear work. Every
    # connected value is within M tolerance units for M proposals.
    unit = _SCORE_TOLERANCE
    size = len(priority) + 2
    bucket = np.clip((priority - floor) / unit, 0, size - 1).astype(np.int64)
    low, high = np.full(size, np.inf), np.full(size, -np.inf)
    np.minimum.at(low, bucket, priority)
    np.maximum.at(high, bucket, priority)
    gap = np.flatnonzero(low[1:] > high[:-1] + unit)
    top = high[gap[0]] if len(gap) else high[-1]
    retain = priority > top + unit
    return retain, floor, (~retain) & (priority >= floor - unit)


@njit(cache=True, nogil=True)
def _forks(order, spans, edits):
    """Consecutive equal prefixes have the same predictive matrix.

    The nearest preceding word has the longest available prefix. Save the
    message at the first traversal of each required branch. A deeper stack
    location cannot be used again after the common prefix becomes shorter.
    """
    save = np.zeros(len(edits), np.bool_)
    owner = np.empty(np.max(spans[:, 1]), np.int64)
    prev = -1
    for q in order:
        a, b, off, _ = spans[q]
        t = a
        if prev >= 0 and spans[prev, 0] == a:
            end = min(b, spans[prev, 1])
            old = spans[prev, 2]
            while t < end and (edits[off+t, 0] == edits[old+t, 0]
                               and edits[off+t, 1] == edits[old+t, 1]):
                t += 1
        if a < t < b:
            save[owner[t-1]] = True
        for z in range(t, b):
            owner[z] = off+z
        spans[q, 3] = t
        prev = q
    return save


def _schedule(paths, options, openings):
    """Represent a bin by zero, one, or two actual changes of alias.

    All sources are the incumbent. Absolute positions distinguish identical
    edits with different outside data. An empty word contributes zero.
    """
    outer = np.asarray(options, dtype=np.int64).reshape(-1, 4)
    a, b = outer[:, 2:].T
    length = b-a
    q = np.repeat(np.arange(len(a)), length)
    off = np.cumsum(length)-b
    z = np.arange(len(q))-off[q]
    # Zero is a no-op. All edited labels are named incumbent aliases.
    width = int(paths.max())+1
    edits = np.zeros((len(q), 2), np.int64)
    for col, group in enumerate((outer, openings)):
        if group is None:
            continue
        i, j, u, v = np.asarray(group, np.int64)[q].T
        y = paths[z, j]
        change = (u <= z) & (z < v) & (paths[z, i] != y)
        edits[:, col] = np.where(change, (i+1)*width+y, 0)
    edits.sort(axis=1)
    occupied = edits[:, 1] != 0
    starts = np.minimum.reduceat(np.where(occupied, z, len(paths)), a+off)
    stops = np.maximum.reduceat(np.where(occupied, z+1, 0), a+off)
    spans = np.column_stack((starts, stops, off, starts))
    # Only words with the same first change have a common left message.
    # Each family admits O(K² log K) words at any one start. Bucket by
    # position first to avoid a chromosome-length log factor at every level.
    buckets = [[] for _ in range(len(paths))]
    for i in np.flatnonzero(stops):
        buckets[starts[i]].append(i)

    def word(i):
        return edits[starts[i]+off[i]:stops[i]+off[i]].tobytes()

    order = np.array([i for group in buckets for i in sorted(group, key=word)], dtype=np.int64)
    save = _forks(order, spans, edits)
    return order, spans, edits, save, width


@njit
def _predict(n, plan, model, scratch, result, linear):
    """Predict on a common prefix once, even when it is another trial's end.

    State is ordered density relative to p⊗p. The terminal integral against
    the original normalized suffix does not modify the outgoing message.
    """
    linear = literally(linear)
    order, spans, edits, save, width = plan
    pair, offsets, original, p, lp, reset, centers, left, right, scales, ll = model
    state, flow, head, term, row, col, stack, values, tails, filled, labels = scratch
    m = len(p)
    filled.fill(False)
    previous = -1
    score = 0.
    for q in order:
        a, b, off, begin = spans[q]
        if begin == b:
            # The complete edited word equals its immediate predecessor.
            result[q] += score
            continue
        if begin > a:
            state[:] = stack[begin]
            total = values[begin]
        else:
            if a != previous:
                for i in range(m):
                    for j in range(m):
                        prior = lp[i]+lp[j]
                        x = left[n, a, i, j]-prior if np.isfinite(prior) else -np.inf
                        head[i, j] = exp(x) if linear else x
                previous = a
            state[:] = head
            total = scales[n, a-1, 0] if a else 0.
        for z in range(begin, b):
            labels[:] = original[z]
            for h in range(2):
                code = edits[off+z, h]
                if code:
                    labels[code//width-1] = code%width
            if linear and centers.size and np.isfinite(centers[n, z]):
                path_sum._apply_centered(state, pair[n], offsets[z], labels, flow, True)
                shift = centers[n, z]
            else:
                shift = path_sum._pack(pair[n], offsets[z], labels, labels[-1]+1, term, linear)
                path_sum._transfer(state, term, flow, True, linear)
            if z+1 == b:
                if not filled[z]:
                    for i in range(m):
                        for j in range(m):
                            y = right[n, z, i, j] + lp[i]+lp[j]
                            tails[z, i, j] = exp(y) if linear else y
                    filled[z] = True
                mass = 0. if linear else -np.inf
                for i in range(m):
                    for j in range(m):
                        mass = _add(mass, _mul(flow[i, j], tails[z, i, j], linear), linear)
                # The suffix starts after this bin. Its scale compensates
                # for the unit-mean density returned by path_sum.
                score = total+scales[n, z, 1]+(_log(mass, linear)+shift)-ll[n]
                result[q] += score
            if z+1 < b or save[off+z]:
                mass = path_sum._margins(flow, p, row, col, linear)
                path_sum._move(flow, row, col, mass, mass, reset[z], state, linear)
                total += _log(mass, linear)+shift
                if save[off+z]:
                    stack[z+1] = state
                    values[z+1] = total


@njit(cache=True, nogil=True)
def _branches(lo, hi, plan, pair, offsets, original, p, reset, centers, left, right, scales, ll, linear):
    bins, m = original.shape
    shape = m, m
    scratch = (np.empty(shape), np.empty(shape), np.empty(shape), np.empty((m, m, 2)),
               np.empty(m), np.empty(m), np.empty((bins, m, m)), np.empty(bins),
               np.empty((bins, m, m)), np.empty(bins, np.bool_), np.empty(m, np.int64))
    lp = np.log(p)
    model = pair, offsets, original, p if linear else lp, lp, reset, centers, left, right, scales, ll
    result = np.zeros(len(plan[1]))
    for n in range(lo, hi):
        if linear:
            _predict(n, plan, model, scratch, result, True)
        else:
            _predict(n, plan, model, scratch, result, False)
    return result


def _score(grid, panel, messages, options, visits, openings=None):
    """Share prefixes on the same immutable grid and at the same frequencies.

    Keep the complete candidate order, original admission cost and signs.
    For V admitted bin visits the plan holds O(V+B) entries. V is at most
    O(BK log K). Each sample needs O(VK²+B) work and two B×(K+1)² planes
    per active lane, covered by the existing tract workspace.
    """
    if not len(options):
        return np.empty(0)
    plan = _schedule(panel.paths, options, openings)
    raw, offsets, original, p, reset = grid.args(panel.paths, panel.frequency)
    linear = bool(p.min() > 0. and log(p.min()) >= grid.log_floor)
    raw, centers, offsets = path_sum._tables(raw, offsets, grid.basis, linear)
    n, m = len(raw), len(p)
    lanes = max(1, getattr(grid.map_work, "workers", 1))
    # Share the sample axis using the 4 MiB tile target from path_sum.
    tile = min(16, max(1, n//lanes), max(1, (1 << 18)//max(1, visits*m*m)))

    def run(lo):
        return _branches(lo, min(lo+tile, n), plan, raw, offsets, original, p, reset, centers,
                         messages.left, messages.right, messages.scales, messages.log_likelihood, linear)

    result = np.zeros(len(options))
    for part in grid.map_work(run, range(0, n, tile)):
        result += part
    return result


def scan(grid, panel, messages, *, budget=None):
    """Return interval tuples, aligned fixed-frequency gains, and search coverage.

    Supply this panel's flanks and scales (flanks=True, scales=True).
    Deduct details['visits'] from the shared search allowance. Budget
    affects nomination only. Only a complete refit can accept a panel.
    """
    paths = panel.paths
    bins, k = paths.shape
    limit = 3 * bins * k * (k - 1).bit_length()
    if budget is not None:
        limit = min(limit, max(0, int(budget)))
    options = _intervals(paths)
    i, j, a, b = np.asarray(options, dtype=np.int64).reshape(-1, 4).T
    visits = b - a
    total = int(visits.sum())
    details = dict(
        budget=limit,
        eligible=len(options),
        eligible_visits=total,
        cutoff=None,
        boundary_ties=0,
        boundary_visits=0,
        affected=(),
    )
    gains = _prior(paths, _continuity(grid)[1], i, j, a, b)
    if total > limit:
        keep = np.zeros(len(options), bool)
        if limit:
            from .path_edit import changes

            single = changes(grid, panel, messages=messages)
            # Screen by a first-order surrogate only. At each bin
            # look up the existing one-label gain for each donor.
            sums = single[np.arange(bins)[:, None, None], np.arange(k)[None, :, None], paths[:, None, :]]
            np.cumsum(sums, axis=0, out=sums)
            rank = gains + sums[b - 1, i, j] - np.where(a > 0, sums[a - 1, i, j], 0.0)
            keep, threshold, tied = _frontier(rank, visits, limit)
            details.update(cutoff=threshold, boundary_ties=int(tied.sum()), boundary_visits=int(visits[tied].sum()))
        affected = np.zeros((k, bins + 1), bool)
        affected[i[~keep], a[~keep]] = affected[i[~keep], b[~keep]] = True
        affected[:, 0] = affected[:, bins] = False
        details["affected"] = tuple(map(tuple, np.argwhere(affected).tolist()))
        options = [options[q] for q in np.flatnonzero(keep)]
        gains, visits = gains[keep], visits[keep]
    charged = int(visits.sum())
    details.update(
        tested=len(options), visits=charged, omitted=details["eligible"] - len(options), omitted_visits=total - charged
    )
    if charged:
        gains += _score(grid, panel, messages, options, charged)
    return options, gains, details


def _openings(paths, axis, options, gain):
    """Rank a donor transfer by gain per newly connected pair of sites.

    Moving j onto an already represented i lets j take another donor
    across a larger interval. For each newly free component, subtract
    the squared sizes of its former free components from its squared
    size. These ordered endpoint pairs measure search opportunity only.
    """
    from .path_cycle import _rank

    bins, k = paths.shape
    edge = np.arange(bins+1)[:, None]
    cells = edge[:-1], paths
    counts = np.zeros((bins, int(paths.max())+1), np.int64)
    np.add.at(counts, cells, 1)
    private = counts[cells] == 1
    # For a transfer [a,b), find j's nearest surviving private bins
    # strictly before a and at or after b. B closes the terminal run.
    start = np.zeros((bins+1, k), np.int64)
    start[1:] = private * edge[1:]
    np.maximum.accumulate(start, axis=0, out=start)
    stop = np.full_like(start, bins)
    stop[:-1] = np.where(private, edge[:-1], bins)
    np.minimum.accumulate(stop[::-1], axis=0, out=stop[::-1])
    terms = np.where(stop == edge, (axis[:, None]-axis[start])**2, 0)
    np.cumsum(terms, axis=0, out=terms)

    i, j, a, b = np.asarray(options).T
    lo, hi = start[a, j], stop[b, j]
    old = terms[hi, j] - np.where(lo, terms[lo-1, j], 0)
    added = (axis[hi]-axis[lo])**2 - old
    priority = np.full(len(options), -np.inf)
    np.divide(gain * float(axis[-1])**2, added, out=priority, where=added > 0)
    # Give each ordered pair its leading class before the global cap.
    peak = np.full((k, k), -np.inf)
    np.maximum.at(peak, (i, j), priority)
    leaders = np.flatnonzero((added > 0) & (priority >= peak[i, j]-_SCORE_TOLERANCE))
    choices = {q: (q, int(lo[q]), int(hi[q]), float(priority[q])) for q in leaders}
    ranked, _ = _rank(choices, 2*k.bit_length(), -np.inf, _SCORE_TOLERANCE)
    return ranked, len(choices)


def relays(grid, panel, messages, options, gain, sites, budget):
    """Simultaneous content transfer and donor replacement at fixed width.

    Use the existing single-transfer screen, including losing changes.
    Both edits read the original arrangement. Their path priors concern
    different rows, but their likelihood must be contracted jointly.
    """
    from .path_cycle import _rank

    paths = panel.paths
    k = paths.shape[1]
    record = dict(operation="donor transfers", openings=0, tested=0, visits=0, omitted=0)
    if not options:
        return [], record
    heads, eligible = _openings(paths, np.r_[grid.starts, sites], options, gain)
    record.update(openings=eligible, omitted=eligible-len(heads))
    if not heads:
        return [], record
    spans = np.array([(b-a)*(k-1) for _, a, b, _ in heads])
    if spans.sum() > budget:
        retain, floor, tied = _frontier(np.array([v[-1] for v in heads]), spans, budget)
        heads = [heads[q] for q in np.flatnonzero(retain)]
        record.update(cutoff=floor, boundary_ties=int(tied.sum()), omitted=eligible-len(heads))
    if not heads:
        return [], record

    first, second = [], []
    for q, a, b, _ in heads:
        i, j, u, v = options[q]
        for h in range(k):
            if h != j:
                first.append((i, j, u, v))
                second.append((j, h, a, b))
    visits = sum(stop-start for _, _, start, stop in second)
    scores = _score(grid, panel, messages, second, visits, first)
    cost = _continuity(grid)[1]
    for parts in (first, second):
        scores += _prior(paths, cost, *np.asarray(parts).T)
    record.update(tested=len(second), visits=visits, best=float(scores.max()))
    # Only positive joint leaders can challenge. Bound materialized
    # whole paths and leave incomplete score classes untested.
    peak = scores.reshape(len(heads), k-1).max(axis=1).repeat(k-1)
    positive = np.flatnonzero((scores > _SCORE_TOLERANCE) & (scores >= peak-_SCORE_TOLERANCE))
    ranked, _ = _rank({q: (q, float(scores[q])) for q in positive}, k, -np.inf, _SCORE_TOLERANCE)
    record["omitted"] += len(positive)-len(ranked)
    proposals = []
    for q, score in ranked:
        i, j, u, v = first[q]
        _, h, a, b = second[q]
        trial = paths.copy()
        trial[u:v, i] = paths[u:v, j]
        trial[a:b, j] = paths[a:b, h]
        if len(set(_signature(trial))) == k:
            proposals.append(("donor transfer", trial, dict(
                rows=(i, j, h), start=a, stop=b, opening=(u, v), proposed_gain=score)))
    return proposals, record


def _contacts(paths, reset):
    """Brackets between separated runs of disagreement of two founders.

    Each end run can be exchanged, in either orientation. Crossing several
    intervening matches permits the outer arm to carry missing content.
    Work O(B K² log K). Stream one pair and one reach at a time.
    """
    independent = reset == 1.
    breaks = np.r_[0, np.cumsum(independent)]
    for i, row in enumerate(paths.T):
        for j in range(i):
            same = row == paths[:, j]
            # A run spanning a full redraw can still contribute on
            # either side. End it at the cut before considering spans.
            starts = np.flatnonzero(~same & np.r_[True, same[:-1] | independent])
            stops = 1 + np.flatnonzero(~same & np.r_[same[1:] | independent, True])
            shared = np.r_[0, np.cumsum(same)]
            for distance in range(1, min(len(starts), paths.shape[1].bit_length()+1)):
                a, u = starts[:-distance], stops[:-distance]
                v, b = starts[distance:], stops[distance:]
                # An independent redraw breaks the connection.
                weight = (shared[b]-shared[a]) * (breaks[a] == breaks[b-1])
                yield i, j, a, u, v, b, weight


def _brackets(paths, reset):
    """Give long indistinguishable interiors priority without breaking a tie.

    The four reciprocal placements on a bracket cost four complete
    interval contractions. A histogram avoids allocating one entry
    per possible bin visit before the work allowance is applied.
    """
    bins, k = paths.shape
    budget = 3*bins*k*(k-1).bit_length()
    visits = np.zeros(bins+1, np.int64)
    eligible = 0
    for _, _, a, _, _, b, weight in _contacts(paths, reset):
        eligible += 4*np.count_nonzero(weight)
        np.add.at(visits, weight, 4*(b-a))
    visits[0] = 0
    total = np.cumsum(visits[::-1])
    floor = bins+1-int(np.searchsorted(total, budget, side="right"))
    retained = []
    if eligible:
        for i, j, a, u, v, b, weight in _contacts(paths, reset):
            for t in np.flatnonzero(weight >= max(1, floor)):
                for left, right in ((a[t], u[t]), (v[t], b[t])):
                    retained.extend(((i, j, a[t], b[t], left, right),
                                     (j, i, a[t], b[t], left, right)))
    return np.array(retained, np.int64).reshape(-1, 6), eligible, budget


def handover(grid, panel, history, rivals):
    """Resolve both arms of a shared tract before the final allele refit.

    Swap a run of disagreement while copying the donor back through
    an adjacent arm. Every bin in the union is scored once. Profile
    both frequencies together even if the fixed-frequency change loses.
    """
    from dataclasses import replace
    from . import path_search as search
    from .path_cycle import _rank

    paths = panel.paths
    _, k = paths.shape
    moves, eligible, budget = _brackets(paths, grid.reset)
    if not eligible:
        return panel
    record = dict(operation="shared arms", count=k, budget=budget, tested=len(moves),
                  omitted=eligible-len(moves), accepted=False)
    history.append(record)
    # Only an identified assignment can stand for the two owners.
    if not len(moves) or panel.tied_origins or any(
        len(q.frequency) == k and q.score >= panel.score-_SCORE_TOLERANCE
        and _signature(q.paths) != _signature(paths) for q in rivals[panel.first_rival:]
    ):
        record.update(omitted=eligible, tested=0)
        return panel

    i, j, a, b, c, d = moves.T
    visits = int((b-a).sum())
    base = search.fit(grid, paths)
    messages = grid.messages(base, flanks=True, scales=True)
    inner = np.column_stack((j, i, c, d))
    gain = _score(grid, base, messages, moves[:, :4], visits, inner)
    del messages
    cost = _continuity(grid)[1]
    gain += _prior(paths, cost, i, j, a, b) + _prior(paths, cost, j, i, c, d)
    peak = np.full((k, k), -np.inf)
    np.maximum.at(peak, (i, j), gain)
    leaders = np.flatnonzero(gain >= peak[i, j]-_SCORE_TOLERANCE)
    chosen, _ = _rank({q: (q, float(gain[q])) for q in leaders}, k, -np.inf, _SCORE_TOLERANCE)
    record.update(visits=visits, leaders=len(leaders), refits=0)
    record["omitted"] += len(leaders)-len(chosen)
    price = search._roster_score(grid, base)
    seen = {_signature(paths)}
    options = [(0., panel, {})]
    for q, fixed in chosen:
        h, t, lo, hi, u, v = map(int, moves[q])
        trial = paths.copy()
        trial[lo:hi, h] = paths[lo:hi, t]
        trial[u:v, t] = paths[u:v, h]
        key = _signature(trial)
        if key in seen or len(set(key)) != k:
            continue
        seen.add(key)
        other = search.fit(grid, trial, base.frequency)
        delta = search._roster_score(grid, other)-price
        options.append((delta, other, dict(rows=(h, t), transfer=(lo, hi), exchange=(u, v), fixed_gain=fixed)))
    best = max(delta for delta, _, _ in options)
    top = [(p, args) for delta, p, args in options if best-delta <= _SCORE_TOLERANCE]
    winner, detail = top[0]
    record.update(detail, gain=best, accepted=winner is not panel, tied=len(top), refits=len(options)-1)
    # Conditional gaps belong to this assignment. Carry its class
    # score unchanged and expose all tied histories to identity().
    for delta, p, _ in options:
        if p is not winner:
            rivals.append(replace(p, score=panel.score+(delta-best)))
    if winner is panel:
        return panel
    pending = set(panel.untested)
    h, t = detail["rows"]
    lo, hi = detail["transfer"]
    for row, cut in panel.untested:
        if row in (h, t) and lo <= cut <= hi:
            pending.update(((h, cut), (t, cut)))
    return replace(winner, score=panel.score, first_rival=panel.first_rival, untested=tuple(sorted(pending)))


def moves(paths, options, gain, history):
    """Select disjoint changes per recipient. Read every donor before any move.

    A fixed donor may contribute to several rows. No simultaneous proposal
    receives the sum of its component gains. The whole batch and the strongest
    isolated change compete as complete arrangements under the usual fit.
    """
    ranked = np.flatnonzero(gain > _SCORE_TOLERANCE)
    if not len(ranked):
        return
    # Positive float64 values have the same order as their unsigned bit
    # patterns. A stable integer sort avoids an extra log(length) factor.
    order = ranked[np.argsort(~gain[ranked].view(np.uint64), kind="stable")]
    occupied = np.zeros_like(paths, bool)
    multiplicity = np.zeros_like(paths, np.int64)
    trial = paths.copy()
    taken = []
    start = 0
    conflicts = set()
    while start < len(order):
        stop = start + 1
        first = gain[order[start]]
        while stop < len(order) and gain[order[stop]] >= first - _SCORE_TOLERANCE:
            stop += 1
        group = []
        for z in order[start:stop]:
            i, j, a, b = options[z]
            if not occupied[a:b, i].any():
                group.append((i, j, a, b))
        for i, _, a, b in group:
            occupied[a:b, i] = True
            multiplicity[a:b, i] += 1
        # If this class includes conflicting substitutions, reserve their
        # cells and leave their owners unchanged. Compatible ties can move.
        if len(group) > 1:
            for i, j, a, b in group:
                if (multiplicity[a:b, i] > 1).any():
                    conflicts.add((i, j, a, b))
        for i, j, a, b in group:
            if (i, j, a, b) not in conflicts:
                trial[a:b, i] = paths[a:b, j]
                taken.append((i, j, a, b))
        start = stop
    if conflicts:
        history.append(
            dict(
                operation="donor tie",
                omitted=len(conflicts),
                affected=tuple(sorted({(i, t) for i, j, a, b in conflicts for t in (a, b) if 0 < t < len(paths)})),
            )
        )
    if taken and len(set(_signature(trial))) == paths.shape[1]:
        yield "donor tracts", trial, dict(tracts=len(taken))
    if len(taken) > 1 and (len(order) == 1 or gain[order[0]] > gain[order[1]] + _SCORE_TOLERANCE):
        i, j, a, b = taken[0]
        single = paths.copy()
        single[a:b, i] = paths[a:b, j]
        if len(set(_signature(single))) == paths.shape[1]:
            yield "donor tract", single, dict(start=a, stop=b, rows=(i, j), proposed_gain=float(gain[order[0]]))
