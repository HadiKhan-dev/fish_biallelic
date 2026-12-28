"""Joint chromosome connections missed by individual transpositions.

Compare every genuine three-cycle and one larger assignment per cut.
The alternatives all use the same diploid sum. As for swaps, suffix
weights move with suffix labels. Re-evaluate with stationary frequencies
before accepting a change. A tied proposal is not a fitted alternative.
"""

from collections import Counter, deque
from dataclasses import dataclass
from heapq import nsmallest
from math import exp, log, log1p

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from .local_sweep import _add, _log, _mul
from .path_search import _SCORE_TOLERANCE, _through
from .path_sum import _LOG_TINY, _LOG_TWO, _unchanged


@dataclass(frozen=True)
class Cycles:
    """Ranked nominations, with explicit losses from compressed tie classes.

    moves yields (first right bin, old suffix labels in new order, gain
    in nats). omitted counts nonnegative triples that were not retained.
    tied describes co-winners including any omitted tied class. affected
    gives (row, first right bin) for unresolved ties. None of these counts
    estimates the probability of arrangements outside the tested set.
    """

    width: int
    ranked: tuple
    omitted: int
    tied: tuple[dict, ...]
    affected: tuple[tuple[int, int], ...]

    @property
    def moves(self):
        for cut, edges, gain in self.ranked:
            order = np.arange(self.width)
            for i, j in edges:
                order[i] = j
            yield cut, order, gain


@njit(inline="always")
def _incident(x, y, i, j, t, linear):
    """Moving label i to j affects the row and the column independently."""
    return _add(_mul(x[i, t], y[j, t], linear), _mul(x[t, i], y[t, j], linear), linear)


@njit
def _products(x, y, total, rest, linear):
    """For each directed move i→j sum both orders outside i and j.

    Keep the sum excluding its largest contributor as well. Any third
    deletion can then use a subtraction of at most half the total.
    """
    k = len(total)
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            peak = other = 0. if linear else -np.inf
            for t in range(k+1):
                if t != i and t != j:
                    term = _incident(x, y, i, j, t, linear)
                    if term > peak:
                        peak, term = term, peak
                    other = _add(other, term, linear)
            total[i, j] = _add(peak, other, linear)
            rest[i, j] = other


@njit(inline="always")
def _outside(i, j, t, x, y, total, rest, linear):
    term = _incident(x, y, i, j, t, linear)
    mass = total[i, j]
    if linear:
        return rest[i, j] if 2*term > mass else mass-term
    if mass == -np.inf or term + _LOG_TWO > mass:
        return rest[i, j]
    return mass + log1p(-exp(term - mass))


@njit(inline="always")
def _rotation(a, b, c, x, y, total, rest, neither, linear):
    """a→b→c→a. Partition ordered pairs by zero, one or both copies moved."""
    single = _outside(a, b, c, x, y, total, rest, linear)
    single = _add(single, _outside(b, c, a, x, y, total, rest, linear), linear)
    single = _add(single, _outside(c, a, b, x, y, total, rest, linear), linear)
    off = _mul(x[a, b], y[b, c], linear)
    off = _add(off, _mul(x[b, c], y[c, a], linear), linear)
    off = _add(off, _mul(x[c, a], y[a, b], linear), linear)
    off = _add(off, _mul(x[b, a], y[c, b], linear), linear)
    off = _add(off, _mul(x[c, b], y[a, c], linear), linear)
    off = _add(off, _mul(x[a, c], y[b, a], linear), linear)
    mass = _add(neither, _add(single, off, linear), linear)
    mass = _add(mass, _mul(x[a, a], y[b, b], linear), linear)
    mass = _add(mass, _mul(x[b, b], y[c, c], linear), linear)
    mass = _add(mass, _mul(x[c, c], y[a, a], linear), linear)
    return _log(mass, linear)


def _tiles(n, k):
    """About 4 MiB per slice for four float64 ordered-pair arrays."""
    step = max(1, (1 << 17) // (k+1)**2)
    return [slice(i, min(n, i+step)) for i in range(0, n, step)]


def _scores(map_work, states, height, kernel, *args):
    """One complete K×K score at a time, summed before any ranking.

    Every sample contributes once to each leading label. A later label
    can run ahead in the caller's bounded map. Neither workers nor the
    owner accumulate a cubic table of partial scores.
    """
    def score(job):
        i, state = job
        return kernel(i, state, *args)

    jobs = ((i, state) for i in range(height) for state in states)
    for j, partial in enumerate(map_work(score, jobs)):
        i, t = divmod(j, len(states))
        if t == 0:
            total = partial
        else:
            total += partial
        if t+1 == len(states):
            yield i, total


@njit(cache=True, nogil=True)
def _state(front, back, assignment):
    """A disjoint slice of the two private cut matrices. Scale once."""
    n, m, _ = front.shape
    k = m-1
    linear = np.empty(n, np.bool_)
    total = np.empty((n, k, k))
    rest = np.empty_like(total)
    base = 0.
    large = 0.
    for s in range(n):
        x, y = front[s], back[s]
        hx, hy = x.max(), y.max()
        # A permutation pairs a unit entry on either side with at least
        # the other side's minimum, exactly as for a two-row swap.
        scaled = min(hx - x.min(), hy - y.min()) <= -_LOG_TINY - 2*log(m)
        linear[s] = scaled
        if scaled:
            for i in range(m):
                for j in range(m):
                    x[i, j] = exp(x[i, j] - hx)
                    y[i, j] = exp(y[i, j] - hy)
        old = new = 0. if scaled else -np.inf
        for i in range(m):
            for j in range(m):
                old = _add(old, _mul(x[i, j], y[i, j], scaled), scaled)
                if len(assignment):
                    moved = y[assignment[i], assignment[j]]
                    new = _add(new, _mul(x[i, j], moved, scaled), scaled)
        base += _log(old, scaled)
        if len(assignment):
            large += _log(new, scaled)
        _products(x, y, total[s], rest[s], scaled)

    return front, back, total, rest, linear, base, large


@njit(cache=True, nogil=True)
def _rotations(a, state, eligible):
    """Both orientations with first moved label a, on one sample slice."""
    front, back, total, rest, linear, base, _ = state
    k = len(eligible)
    scores = np.full((k, k), -base)
    masked = np.empty((k+1, k+1))
    untouched = np.empty_like(masked)
    for s in range(len(front)):
        x, y = front[s], back[s]
        scaled = linear[s]
        # Several labels can be evaluated against the same flanks.
        # Mask the omitted row and column in private scratch only.
        masked[:] = x
        for i in range(k+1):
            masked[a, i] = masked[i, a] = 0. if scaled else -np.inf
        _unchanged(masked, y, untouched, scaled)
        for b in range(a+1, k-1):
            if not eligible[a, b]:
                continue
            for c in range(b+1, k):
                if eligible[a, c] and eligible[b, c]:
                    same = untouched[b, c]
                    scores[b, c] += _rotation(a, b, c, x, y, total[s], rest[s], same, scaled)
                    scores[c, b] += _rotation(a, c, b, x, y, total[s], rest[s], same, scaled)
    return scores


def _cut(front, back, eligible, assignment, tolerance, map_work):
    """Combine sample slices, then count every eligible three-cycle once."""
    k = len(eligible)

    def prepare(part):
        return _state(front[part], back[part], assignment)

    states = list(map_work(prepare, _tiles(len(front), k)))
    large = sum(s[-1]-s[-2] for s in states)
    winners = np.empty((k, 3), np.int64)
    gains = np.empty(k)
    # A new leader discards the previous row marks in constant time.
    # Clearing a vector at every improved triple could add a fourth loop.
    generation = 0
    marks = np.full(k, -1, np.int64)
    nominal = np.zeros(k, np.bool_)
    best = 0.
    count = seen = equal = 0
    for a, scores in _scores(map_work, states, k-2, _rotations, eligible):
        pairs = eligible & eligible[a, :, None] & eligible[a, None, :]
        pairs[:a+1, :] = pairs[:, :a+1] = False
        for b, c in np.argwhere(pairs & (scores >= -tolerance)):
            gain = scores[b, c]
            seen += 1
            if gain <= tolerance:
                equal += 1
                nominal[a] = nominal[b] = nominal[c] = True
            if gain > best + tolerance:
                count, best = 0, gain
                generation = seen
            if gain >= best - tolerance:
                marks[a] = marks[b] = marks[c] = generation
                if count < k:
                    winners[count] = a, b, c
                    gains[count] = gain
                count += 1
    return winners, gains, count, seen, marks == generation, equal, nominal, best, large


def _assignment(front, back):
    """Project the diploid criterion onto a single larger bijection.

    Condition a uniform permutation on i→j. A directed pair wholly
    outside i then has (K−1)(K−2) possible images. A pair incident to
    i has K−1. Keep the two orders apart, both for the unknown partner
    and for the other named partners. Drop row and column constants
    and linearize each sample log at its mean permutation mass. The
    whole ordered contraction still scores the resulting nomination.
    """
    k = front.shape[1]-1
    if k < 4:  # All smaller cycles are already tested exactly.
        return np.empty(0, np.int64)

    def groups(x):
        named = x[:, :k, :k].copy()
        index = np.arange(k)
        diag = named[:, index, index]
        named[:, index, index] = -np.inf
        outgoing = np.logaddexp.reduce(named, axis=2)
        incoming = np.logaddexp.reduce(named, axis=1)
        both = np.logaddexp(outgoing, incoming) - _LOG_TWO
        values = np.stack((diag, x[:, :k, k], x[:, k, :k], outgoing, incoming, both), axis=1)
        scale = np.logaddexp.reduce(values, axis=2)
        values -= np.where(np.isfinite(scale), scale, 0.)[:, :, None]
        return np.exp(values), scale

    x, left = groups(front)
    y, right = groups(back)
    # The last three summaries describe the same off-diagonal mass.
    # Count it once in the normalizer. For symmetric flanks their
    # coefficients sum to 2(K−1)/(K−2).
    weight = left + right - np.log([k, k, k, k*(k-1), k*(k-1), k*(k-1)])
    average = np.logaddexp(np.logaddexp.reduce(weight[:, :4], axis=1), front[:, k, k] + back[:, k, k])
    weight = np.exp(weight - average[:, None])
    weight[:, 3:] *= (k-1)/k
    weight[:, 5] *= 4/(k-2)
    coupling = (x * weight[:, :, None]).reshape(-1, k).T @ y.reshape(-1, k)
    row, order = linear_sum_assignment(coupling, maximize=True)
    if np.count_nonzero(row != order) < 4:
        return np.empty(0, np.int64)

    # An arbitrary optimal assignment under this projection must not
    # determine a biological move. Keep cycles composed of forced edges.
    # A zero loss round trip can replace either assigned endpoint.
    loss = coupling[row, order, None] - coupling[:, order]
    for h in range(k):
        np.minimum(loss, loss[:, h, None] + loss[h, None, :], out=loss)
    round_trip = loss + loss.T
    np.fill_diagonal(round_trip, np.inf)
    # Summation roundoff for k bounded dot products of length N, plus
    # paths with up to k edges in the assignment comparison.
    ambiguous = round_trip.min(axis=1) <= np.finfo(float).eps * len(front) * k*k
    if ambiguous.any():
        for _ in range(k):
            ambiguous |= ambiguous[order]
        order[ambiguous] = row[ambiguous]
    if np.count_nonzero(row != order) < 4:
        return np.empty(0, np.int64)
    return np.append(order, k)


def _classes(paths):
    """One exact rank per prefix and label, including the empty prefix."""
    bins, k = paths.shape
    codes = np.zeros((bins+1, k), np.int64)
    width = int(paths.max()) + 1
    for b in range(bins):
        _, codes[b+1] = np.unique(codes[b]*width + paths[b], return_inverse=True)
    return codes


def _signature(edges, cut, prefix, suffix, following):
    """Canonical multiset change without copying a chromosome per cut.

    A spliced row i|j has the longest intact prefix of any original row
    matching i up to this cut. From the first mismatch onward it matches j.
    These three codes identify its entire string, even across shared tracts.
    """
    bins = len(prefix)-1
    change = Counter()
    for i, j in edges:
        candidates = np.flatnonzero(prefix[cut] == prefix[cut, i])
        h = candidates[following[j, candidates].argmax()]
        end = following[j, h]
        change[end, prefix[end, h], suffix[end, j]] += 1
        change[bins, prefix[bins, i], 0] -= 1
    return tuple(sorted((key, value) for key, value in change.items() if value))


def _rank(candidates, limit, floor, tolerance):
    """Retain complete score classes and order each by its path signatures.

    The first excess score bounds the weakest admissible proposal.
    Never choose a subset of a tie by last-bit differences in a sum.
    """
    def value(key):
        return candidates[key][-1]

    order = nsmallest(limit+1, candidates, key=lambda key: -value(key))
    if len(order) > limit:
        floor = max(floor, value(order[limit]))
    ranked = []
    start = 0
    while start < len(order):
        peak = value(order[start])
        stop = start+1
        while stop < len(order) and value(order[stop]) >= peak-tolerance:
            stop += 1
        if value(order[stop-1]) <= floor+tolerance:
            break
        ranked.extend(candidates[key] for key in sorted(order[start:stop]))
        start = stop
    return tuple(ranked), floor


def cycles(grid, panel, *, messages):
    """Test joint permutations using existing flanks of the same candidate.

    The unknown label remains a possible partner. A triple needs three
    distinct prefixes and three distinct suffixes or it is equivalent to
    a swap or relabeling. Keep each cut's best nonnegative rotations and
    one nonredundant larger assignment. Up to K equal-best rotations fit
    per cut in the O(BK) sparse result. If the entire tie class cannot fit,
    expose it as unresolved rather than selecting by display order.

    The shared map prepares cuts, then divides additive scores within
    each cut. Work O(B N K³) plus ranking. Two private orientations per
    cut use O(B N K²) space. Only the current cut holds pair products.
    """
    paths = panel.paths
    bins, k = paths.shape
    if k < 3 or bins < 2:
        return Cycles(k, (), 0, (), ())
    if messages.left is None or messages.right is None:
        raise ValueError("joint permutations need messages with flanks=True")
    prefix = _classes(paths)
    suffix = _classes(paths[::-1])[::-1]
    tolerance = _SCORE_TOLERANCE
    # A repeated complete row carries no new assignment at equal weight.
    _, reps = np.unique(np.column_stack((prefix[-1], panel.frequency)), axis=0, return_index=True)
    representative = np.zeros(k, bool)
    representative[reps] = True

    def probe(cut):
        if grid.reset[cut-1] == 1.:
            return cut, None
        a, b = prefix[cut], suffix[cut]
        eligible = ((a[:, None] != a) & (b[:, None] != b)
                    & representative[:, None] & representative)
        t = cut-1
        labels = np.append(paths[t], grid.rows[t])
        pos = grid.offsets[t] + labels[:, None]*(grid.rows[t]+1) + labels
        front = np.ascontiguousarray(_through(messages.left[:, t], grid.transfer[:, pos]))
        back = messages.right[:, t].copy()
        order = _assignment(front, back)
        return cut, (front, back, eligible, order)

    ranks, ties, affected = {}, [], set()
    omitted = 0
    following = np.full((k, k), bins, np.int64)
    # The descending sweep needs just the next difference for each pair.
    # Drain the first map before requesting slots for the inner reduction.
    pending = deque(grid.map_work(probe, range(bins-1, 0, -1)))
    while pending:
        cut, prepared = pending.popleft()
        row = paths[cut]
        following[row[:, None] != row] = cut
        if prepared is None:
            continue
        order = prepared[-1]
        winners, gains, count, seen, active, equal, neutral, best, large = _cut(
            *prepared, tolerance, grid.map_work)
        del prepared
        keep = count if count <= k else 0
        omitted += seen - keep
        if count > 1 or equal or seen > keep:
            rows = tuple(map(int, np.flatnonzero(active)))
            nominal = tuple(map(int, np.flatnonzero(neutral)))
            ties.append(dict(cut=cut, gain=best, count=count, rows=rows, omitted=seen-keep,
                             omitted_best=count-keep, equal=equal, equal_rows=nominal))
            if count > keep:
                affected.update((i, cut) for i in rows)
            if best > tolerance:
                affected.update((i, cut) for i in nominal)

        def add(edges, gain, minimum, boundary=cut):
            sig = _signature(edges, boundary, prefix, suffix, following)
            if sum(max(0, delta) for _, delta in sig) < minimum:
                return
            if sig not in ranks or gain > ranks[sig][2] + tolerance:
                ranks[sig] = boundary, edges, float(gain)

        for t in range(keep):
            a, b, c = map(int, winners[t])
            add(((a, b), (b, c), (c, a)), gains[t], 3)
        if len(order) and large >= -tolerance:
            add(tuple((i, int(j)) for i, j in enumerate(order) if i != j), large, 4)
    ranked, floor = _rank(ranks, k, -np.inf, tolerance)
    if len(ranked) < len(ranks):
        kept = {(cut, edges) for cut, edges, _ in ranked}
        for cut, edges, gain in ranks.values():
            if (cut, edges) in kept:
                continue
            if gain <= tolerance or (len(ranked) < k and gain >= floor-tolerance):
                affected.update((i, cut) for i, _ in edges)
        omitted += len(ranks)-len(ranked)
    return Cycles(k, ranked, omitted, tuple(ties), tuple(sorted(affected)))
