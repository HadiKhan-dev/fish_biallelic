"""Joint chromosome connections missed by individual transpositions.

Compare every genuine three-cycle and one larger assignment per cut.
Use the same three cohort-wide junction laws as transpositions.
Only the complete stationary chromosome refit can accept a proposal.
"""

from collections import Counter
from dataclasses import dataclass
from heapq import nsmallest
from math import exp, log1p

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from .local_sweep import _add, _log, _mul
from .path_search import _SCORE_TOLERANCE, _marked_cuts
from .path_sum import (_LOG_TWO, _incident, _junction, _junction_scale, _junction_shift,
                       _leave_one_out, _midpoint, _permutation, _ratios,
                       _record_laws, _unchanged)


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


@njit
def _products(x, y, total, rest, linear):
    """For i→j sum both orders with a named partner outside i and j.

    Keep the sum excluding its largest contributor as well. Any third
    deletion can then use a subtraction of at most half the total.
    """
    k = len(total)
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            peak = other = 0. if linear else -np.inf
            for t in range(k):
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
def _leg(a, b, c, x, y, total, rest, linear):
    """Move a to b. The opposite pair comprises b and c in either order."""
    single = _outside(a, b, c, x, y, total, rest, linear)
    diagonal = _mul(x[a, a], y[b, b], linear)
    opposite = _add(_mul(x[b, c], y[c, a], linear), _mul(x[c, b], y[a, c], linear), linear)
    arm = _incident(x, y, a, b, len(total), linear)
    return a, b, single, diagonal, opposite, arm


@njit(inline="always")
def _rotation(out, root, a, b, c, x, y, total, rest, neither, arms, shift, linear):
    """Reuse each pair contraction in all three sums for a→b→c→a."""
    moves = (_leg(a, b, c, x, y, total, rest, linear),
             _leg(b, c, a, x, y, total, rest, linear),
             _leg(c, a, b, x, y, total, rest, linear))
    unknown = _mul(x[-1, -1], y[-1, -1], linear)
    _permutation(out, root, moves, neither, arms, unknown, shift, 0., linear)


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
def _state(front, back, assignment, shift, safety, root, laws):
    """A disjoint slice of the two private cut matrices. Scale once."""
    n, m, _ = front.shape
    k = m-1
    linear = np.empty(n, np.bool_)
    total = np.empty((n, k, k))
    rest = np.empty_like(total)
    base = 0.
    large = np.zeros(laws)
    ratios = np.empty((k, 2))
    for s in range(n):
        x, y = front[s], back[s]
        hx, hy = x.max(), y.max()
        scaled = _junction_scale(x, y, hx, hy, safety)
        linear[s] = scaled
        if scaled:
            for i in range(m):
                for j in range(m):
                    x[i, j] = exp(x[i, j] - hx)
                    y[i, j] = exp(y[i, j] - hy)
        old = named = arms = 0. if scaled else -np.inf
        for i in range(m):
            for j in range(m):
                old = _add(old, _mul(x[i, j], y[i, j], scaled), scaled)
        base += _log(old, scaled)
        if len(assignment):
            valid = True
            for i in range(k):
                u, v, ok = _ratios(root, i, assignment[i], scaled)
                ratios[i, 0], ratios[i, 1] = u, v
                valid = valid and ok
            left = right = arms
            for i in range(k):
                arm = _incident(x, y, i, assignment[i], k, scaled)
                arms = _add(arms, arm, scaled)
                a = b = arm
                for j in range(k):
                    term = _mul(x[i, j], y[assignment[i], assignment[j]], scaled)
                    named = _add(named, term, scaled)
                    if laws > 1:
                        a = _add(a, _mul(term, ratios[j, 0], scaled), scaled)
                        b = _add(b, _mul(term, ratios[j, 1], scaled), scaled)
                if laws > 1:
                    left = _add(left, _mul(a, ratios[i, 0], scaled), scaled)
                    right = _add(right, _mul(b, ratios[i, 1], scaled), scaled)
            unknown = _mul(x[k, k], y[k, k], scaled)
            _record_laws(large, named, arms, unknown, shift, left, right, valid, _log(old, scaled), scaled)
        _products(x, y, total[s], rest[s], scaled)

    return front, back, total, rest, linear, base, large


@njit
def _rotations(a, state, args):
    """Both orientations with first moved label a, on one sample slice."""
    front, back, total, rest, linear, base, _ = state
    eligible, shift, root, laws = args
    k = len(eligible)
    scores = np.full((k, k, laws), -base)
    masked = np.empty((k+1, k+1))
    untouched = np.empty_like(masked)
    arms, outside = np.empty(k), np.empty(k)
    for s in range(len(front)):
        x, y = front[s], back[s]
        scaled = linear[s]
        # Exclude the unknown partner from named contractions. For
        # each b a linear pass also supplies every third exclusion
        # from the arms with one unknown, without subtracting peaks.
        zero = 0. if scaled else -np.inf
        masked[:] = x
        for i in range(k+1):
            masked[a, i] = masked[i, a] = zero
        _unchanged(masked, y, untouched, scaled, True)
        for i in range(k):
            arms[i] = zero if i == a else _incident(x, y, i, i, k, scaled)
        for b in range(a+1, k-1):
            if not eligible[a, b]:
                continue
            keep = arms[b]
            arms[b] = zero
            _leave_one_out(arms, outside, scaled)
            arms[b] = keep
            for c in range(b+1, k):
                if eligible[a, c] and eligible[b, c]:
                    stay, one, z = untouched[b, c], outside[c], shift[b, c]
                    _rotation(scores[b, c], root, a, b, c, x, y, total[s], rest[s], stay, one, z, scaled)
                    _rotation(scores[c, b], root, a, c, b, x, y, total[s], rest[s], stay, one, z, scaled)
    return scores


@njit(cache=True, nogil=True)
def _cut(front, back, eligible, assignment, tolerance, p):
    """Contract a whole cut. One worker owns all its sample slices."""
    k = len(eligible)
    step = _tile_width(k)
    root, interval, safety = _junction(p)
    total = interval[0, k]
    overlap = 0.
    if len(assignment):
        for i in range(k):
            overlap += root[i]*root[assignment[i]]
    shift = _junction_shift(total, overlap)
    laws = 3
    states = [_state(front[a:a+step], back[a:a+step], assignment, shift, safety, root, laws)
              for a in range(0, len(front), step)]
    # A library may never choose its own transport. Sum all three
    # contrasts over the cohort before maximizing for each order.
    prices = np.zeros(laws)
    for state in states:
        prices += state[-1]
    large = prices.max()
    winners = np.empty((k, 3), np.int64)
    gains = np.empty(k)
    nominal = np.zeros(k, np.bool_)
    row_peak = np.full(k, -np.inf)
    best = 0.
    shifts = np.empty((k, k))
    # The maximum always advances, even within a numerical tie. Track
    # the lowest provisional winner. A rising cutoff can evict it even
    # without a full reset. Only then replay with the known final peak,
    # including overflow ties, without retaining a cubic list of scores.
    for _ in range(2):
        count = seen = equal = 0
        low = np.inf
        for a in range(k-2):
            for b in range(a+1, k-1):
                for c in range(b+1, k):
                    outside = interval[0, a]+interval[a+1, b]+interval[b+1, c]+interval[c+1, k]
                    inside = root[a]*root[b]+root[b]*root[c]+root[c]*root[a]
                    shifts[b, c] = _junction_shift(total, outside+inside)
            scores = (_scores(states, a, _rotations, (eligible, shifts, root, laws))
                      if len(states) else np.zeros((k, k, laws)))
            # The two orientations enter in the same row-major order.
            for b in range(a+1, k):
                if not eligible[a, b]:
                    continue
                for c in range(a+1, k):
                    if not (eligible[a, c] and eligible[b, c]):
                        continue
                    gain = scores[b, c].max()
                    if gain < -tolerance:
                        continue
                    seen += 1
                    if gain <= tolerance:
                        equal += 1
                        nominal[a] = nominal[b] = nominal[c] = True
                    if gain > best + tolerance:
                        count = 0
                        low = np.inf
                    best = max(best, gain)
                    if gain >= best - tolerance:
                        low = min(low, gain)
                        for row in (a, b, c):
                            row_peak[row] = max(row_peak[row], gain)
                        if count < k:
                            winners[count] = a, b, c
                            gains[count] = gain
                        count += 1
        if low >= best - tolerance:
            break
    return winners, gains, count, seen, row_peak >= best - tolerance, equal, nominal, best, large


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
def _prepare(transfer, offsets, paths, rows, left, right, t, p, reset, members):
    """Bring both ordered flanks to the midpoint before proposing an assignment.

    A pure permutation of the square-root weighted flanks projects
    their overlap. Reversal transposes the proposal matrix. The full
    contraction in _cut tests the two coherent endpoint weights and
    the normalized geometric law. The proposal matrix itself uses only
    the symmetric features of observed libraries.

    Under a uniform permutation a diagonal or unknown arm has K images,
    a named off-diagonal has K(K-1). Normalizing each direction and
    multiplying its mass back in cancels, so accumulate unnormalized
    outer products with one common denominator per sample. Only the
    four channel scales and the unknown pair need log-domain balancing.
    """
    n, k = len(members), paths.shape[1]
    front = np.empty((n, k+1, k+1))
    back = np.empty_like(front)
    coupling = np.zeros((k, k))
    x, y = np.empty((k, 5)), np.empty((k, 5))
    a, b, w = np.empty(4), np.empty(4), np.empty(4)
    labels = np.empty((2, k+1), np.int64)
    labels[:, :k] = paths[t:t+2]
    labels[:, k] = rows[t:t+2]
    width = rows[t]+1
    lp = np.log(p)
    row, col = np.empty(k+1), np.empty(k+1)
    for h, sample in enumerate(members):
        # left includes the stationary pair mass. right is a likelihood.
        # Apply adjacent bins in opposite directions before the half
        # transitions. Neither side already includes this redraw.
        for i, u in enumerate(labels[0]):
            for j, v in enumerate(labels[0]):
                f = offsets[t] + u*width+v
                r = offsets[t] + v*width+u
                prior = lp[i]+lp[j]
                joint = np.logaddexp(left[sample,t,i,j]+transfer[sample,f,0], left[sample,t,j,i]+transfer[sample,r,1])
                front[h, i, j] = joint-prior if np.isfinite(prior) else -np.inf
                g = offsets[t+1] + labels[1, i]*(rows[t+1]+1)+labels[1, j]
                back[h, i, j] = np.logaddexp(right[sample,t+1,i,j]+transfer[sample,g,0], right[sample,t+1,j,i]+transfer[sample,g,1])
        _midpoint(front[h], lp, reset, row, col, False)
        _midpoint(back[h], lp, reset, row, col, False)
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
    p = np.append((1.-grid.mass)*panel.frequency, grid.mass)
    # A repeated complete row carries no new assignment at equal weight.
    _, reps = np.unique(np.column_stack((prefix[-1], panel.frequency)), axis=0, return_index=True)
    representative = np.zeros(k, bool)
    representative[reps] = True

    members = grid.fitting_samples

    def probe(cut):
        if grid.reset[cut-1] == 1.:
            return cut, None
        a, b = prefix[cut], suffix[cut]
        eligible = ((a[:, None] != a) & (b[:, None] != b)
                    & representative[:, None] & representative)
        front, back, coupling = _prepare(grid.transfer, grid.offsets, paths, grid.rows,
                                         messages.left, messages.right, cut-1, p, grid.reset[cut-1],
                                         members)
        order = _assignment(coupling, len(front))
        return cut, (order, _cut(front, back, eligible, order, tolerance, p))

    ranks, ties = {}, []
    affected = np.zeros((k, bins), bool)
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
                affected[active, cut] = True
            if best > tolerance:
                affected[neutral, cut] = True

        def add(edges, gain, minimum, boundary=cut):
            sig = _signature(edges, boundary, prefix, suffix, following)
            if sum(max(0, delta) for _, delta in sig) < minimum:
                return
            # Rank a physical splice by its maximum over equivalent
            # cuts. The tolerance only groups distinct competitors.
            if sig not in ranks or gain > ranks[sig][2]:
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
                for i, _ in edges:
                    affected[i, cut] = True
        omitted += len(ranks)-len(ranked)
    return Cycles(k, ranked, omitted, tuple(ties), _marked_cuts(affected))
