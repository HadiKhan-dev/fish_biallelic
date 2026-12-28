"""Joint chromosome connections missed by individual transpositions.

Compare every genuine three-cycle and one larger assignment per cut.
The alternatives all use the same diploid sum. As for swaps, suffix
weights move with suffix labels. Re-evaluate with stationary frequencies
before accepting a change. A tied proposal is not a fitted alternative.
"""

from collections import Counter
from dataclasses import dataclass
from heapq import nsmallest
from math import exp, log, log1p

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from .local_sweep import _add, _log, _mul
from .path_search import _SCORE_TOLERANCE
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


@njit
def _tile_width(k):
    """Keep the same sample grouping on every worker grant."""
    return max(1, (1 << 17) // (k+1)**2)


@njit(inline="always")
def _scores(states, i, kernel, args):
    """Reduce one leading row in sample order before comparing any scores."""
    total = kernel(i, states[0], args)
    for j in range(1, len(states)):
        total += kernel(i, states[j], args)
    return total


@njit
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


@njit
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


@njit(cache=True, nogil=True)
def _cut(front, back, eligible, assignment, tolerance):
    """Contract a whole cut. One worker owns all its sample slices."""
    k = len(eligible)
    step = _tile_width(k)
    states = [_state(front[a:a+step], back[a:a+step], assignment)
              for a in range(0, len(front), step)]
    large = 0.
    for state in states:
        large += state[-1] - state[-2]
    winners = np.empty((k, 3), np.int64)
    gains = np.empty(k)
    # A new leader discards the previous row marks in constant time.
    # Clearing a vector at every improved triple could add a fourth loop.
    generation = 0
    marks = np.full(k, -1, np.int64)
    nominal = np.zeros(k, np.bool_)
    best = 0.
    count = seen = equal = 0
    for a in range(k-2):
        scores = _scores(states, a, _rotations, eligible)
        # The two orientations enter in the same row-major order.
        for b in range(a+1, k):
            if not eligible[a, b]:
                continue
            for c in range(a+1, k):
                if not (eligible[a, c] and eligible[b, c] and scores[b, c] >= -tolerance):
                    continue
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


@njit
def _features(x, peaks, rows):
    """Scale diagonal, two unknown arms and off-diagonal mass separately."""
    k = len(x)-1
    peaks.fill(-np.inf)
    for i in range(k):
        peaks[0] = max(peaks[0], x[i, i])
        peaks[1] = max(peaks[1], x[i, k])
        peaks[2] = max(peaks[2], x[k, i])
        for j in range(k):
            if i != j:
                peaks[3] = max(peaks[3], x[i, j])
    rows.fill(0.)
    for i in range(k):
        if peaks[0] > -np.inf:
            rows[i, 0] = exp(x[i, i]-peaks[0])
        if peaks[1] > -np.inf:
            rows[i, 1] = exp(x[i, k]-peaks[1])
        if peaks[2] > -np.inf:
            rows[i, 2] = exp(x[k, i]-peaks[2])
        if peaks[3] > -np.inf:
            for j in range(k):
                if j != i:
                    value = exp(x[i, j]-peaks[3])
                    rows[i, 3] += value
                    rows[j, 4] += value


@njit(cache=True, nogil=True)
def _prepare(transfer, offsets, paths, rows, left, right, t):
    """Join directed flanks and project the same diploid score onto one bijection.

    Under a uniform permutation a diagonal or unknown arm has K images,
    a named off-diagonal has K(K-1). Normalizing each direction and
    multiplying its mass back in cancels, so accumulate unnormalized
    outer products with one common denominator per sample. Only the
    four channel scales and the unknown pair need log-domain balancing.
    """
    n, k = len(transfer), paths.shape[1]
    front = np.empty((n, k+1, k+1))
    back = np.empty_like(front)
    coupling = np.zeros((k, k))
    x, y = np.empty((k, 5)), np.empty((k, 5))
    a, b, w = np.empty(4), np.empty(4), np.empty(4)
    labels = np.empty(k+1, np.int64)
    labels[:k] = paths[t]
    labels[k] = rows[t]
    width = rows[t]+1
    for h in range(n):
        for i, u in enumerate(labels):
            for j, v in enumerate(labels):
                f = offsets[t] + u*width+v
                r = offsets[t] + v*width+u
                front[h, i, j] = np.logaddexp(left[h,t,i,j]+transfer[h,f,0], left[h,t,j,i]+transfer[h,r,1])
                back[h, i, j] = right[h,t,i,j]
        if k < 4:
            continue
        _features(front[h], a, x)
        _features(back[h], b, y)
        unknown = front[h,k,k]+back[h,k,k]
        peak = unknown
        for c in range(4):
            peak = max(peak, a[c]+b[c])
        norm = exp(unknown-peak)
        for c in range(4):
            sx = sy = 0.
            for i in range(k):
                sx += x[i,c]
                sy += y[i,c]
            w[c] = exp(a[c]+b[c]-peak)/k
            norm += w[c]*sx*sy/(k-1 if c == 3 else 1)
        # For an assigned endpoint there are K-1 images of its
        # incident pairs and (K-1)(K-2) images of all remaining pairs.
        for i in range(k):
            for j in range(k):
                single = w[0]*x[i,0]*y[j,0] + w[1]*x[i,1]*y[j,1] + w[2]*x[i,2]*y[j,2]
                both = (x[i,3]+x[i,4])*(y[j,3]+y[j,4])/(k-2)
                pair = x[i,3]*y[j,3] + x[i,4]*y[j,4] + both
                coupling[i,j] += (single + w[3]*pair/k)/norm
    return front, back, coupling


def _assignment(coupling, samples):
    """One larger nomination, rescored by the whole ordered contraction."""
    k = len(coupling)
    if k < 4:
        return np.empty(0, np.int64)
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
    ambiguous = round_trip.min(axis=1) <= np.finfo(float).eps * samples * k*k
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

    Each independent cut costs O(N K³) work and O(N K²) private space.
    Only its compact winners and ties reach the ordered reduction.
    """
    paths = panel.paths
    bins, k = paths.shape
    if k < 3 or bins < 2:
        return Cycles(k, (), 0, (), ())
    if messages.left is None or messages.right is None:
        raise ValueError("joint permutations need messages with flanks=True")
    paths = np.ascontiguousarray(paths, np.int64)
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
        front, back, coupling = _prepare(grid.transfer, grid.offsets, paths, grid.rows,
                                         messages.left, messages.right, cut-1)
        order = _assignment(coupling, len(front))
        return cut, (order, _cut(front, back, eligible, order, tolerance))

    ranks, ties, affected = {}, [], set()
    omitted = 0
    following = np.full((k, k), bins, np.int64)
    # The descending sweep needs just the next difference for each pair.
    for cut, prepared in grid.map_work(probe, range(bins-1, 0, -1)):
        row = paths[cut]
        following[row[:, None] != row] = cut
        if prepared is None:
            continue
        order, result = prepared
        winners, gains, count, seen, active, equal, neutral, best, large = result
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
