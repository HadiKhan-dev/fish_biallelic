"""Nominate jointly disputed interior tracts for complete rescoring.

A wrong run of labels can push a carrier onto another path and back.
Each isolated replacement is then judged using neighbours that already
imply the detour. Locate returns from lost directional support and
withhold each interval as a unit. The support statistic and all conditional scores
below are proposal information only. Full stationary evidence and the
path prior decide acceptance in path_search.
"""

from math import exp, log

import numpy as np
from numba import njit

from .path_edit import _changes
from .local_release import _ROUNDING
from .path_search import _SCORE_TOLERANCE
from .path_sum import _advance, _unbind, analyze


def _prior(p):
    with np.errstate(divide="ignore"):
        lp = np.log(p)
    return lp[:, None] + lp


@njit(cache=True, nogil=True)
def _locate(transfer, gather, left, right, prior, p, distance, spans, unit):
    """Pair each exit with its strongest earlier entrance and conversely.

    Both ends need the same library. A peak may lie inside a plateau.
    Extend over contiguous bins where the exterior prediction fits worse
    than stationarity, preserving both exterior anchors. Use whole units
    (bins for path proposals, discovery blocks for allele omission).
    """
    bins, m = len(unit), len(p)
    loss = np.full((bins, 2), -np.inf)
    bad = np.empty((bins, 2), np.bool_)
    edge = np.empty((bins, 2), np.int64)
    bounds = np.zeros((bins, 2, 3), np.int64)
    pressure = np.zeros((bins, 2))
    # Each marginal and the joint can concentrate on different states.
    # Shift each reduction by its own maximum. Each positive sum then
    # includes a unit term, even across extreme log likelihood ranges.
    predicted = np.empty((m, m))
    baseline = np.empty((m, m))
    mass = np.empty((3, m))
    for lo, hi in spans:
        for b in range(lo, hi):
            peak = stationary = forward = backward = -np.inf
            for i in range(m):
                for j in range(m):
                    u = transfer[gather[b,i,j], 0]
                    v = transfer[gather[b,j,i], 1]
                    x = np.logaddexp(left[b,i,j]+u, left[b,j,i]+v)
                    y = prior[i,j] + np.logaddexp(u, v)
                    predicted[i,j] = x
                    baseline[i,j] = y
                    forward = max(forward, x)
                    stationary = max(stationary, y)
                    backward = max(backward, y+right[b,i,j])
                    value = x + right[b,i,j]
                    peak = max(peak, value)
            # One random copy. Independent of read direction, each
            # ordered state contributes half to each of its two names.
            mass.fill(0.)
            total = source = before = after = 0.
            for i in range(m):
                for j in range(m):
                    f = .5*exp(left[b,i,j])
                    r = .5*exp(right[b,i,j] + prior[i,j])
                    x, y = predicted[i,j], baseline[i,j]
                    source += exp(y-stationary)
                    before += exp(x-forward)
                    after += exp(y+right[b,i,j]-backward)
                    q = exp(x+right[b,i,j]-peak)
                    total += q
                    mass[0,i] += f
                    mass[0,j] += f
                    mass[1,i] += r
                    mass[1,j] += r
                    mass[2,i] += .5*q
                    mass[2,j] += .5*q
            entry = exit_loss = 0.
            for i in range(m-1):
                floor = max(p[i], mass[2,i]/total)
                if mass[0,i] > floor:
                    entry = max(entry, mass[0,i]*log(mass[0,i]/floor))
                if mass[1,i] > floor:
                    exit_loss = max(exit_loss, mass[1,i]*log(mass[1,i]/floor))
            bad[b,0] = (stationary-forward)+log(source/before) > _SCORE_TOLERANCE
            bad[b,1] = (stationary-backward)+log(source/after) > _SCORE_TOLERANCE
            if entry > 0.:
                loss[b,0] = log(entry)+distance[b]
            if exit_loss > 0.:
                loss[b,1] = log(exit_loss)-distance[b]

        for b in range(lo, hi):
            edge[b,0] = edge[b-1,0] if b > lo and bad[b-1,0] else unit[b]
        for b in range(hi-1, lo-1, -1):
            edge[b,1] = edge[b+1,1] if b+1 < hi and bad[b+1,1] else unit[b]+1
            if edge[b,0] <= unit[lo-1]:
                loss[b,0] = -np.inf
            if edge[b,1] > unit[hi]:
                loss[b,1] = -np.inf

        for d in range(2):
            step = 1-2*d
            start = lo if d == 0 else hi-1
            i = start
            head, first, last = -np.inf, 0, 0
            for offset in range(hi-lo):
                b = start + step*offset
                # Each head becomes eligible once its whole unit ends.
                # Extreme tied endpoints preserve competing partitions.
                while unit[i] != unit[b]:
                    x = loss[i,d]
                    if x > head+_ROUNDING:
                        first = edge[i,d]
                    if x >= head-_ROUNDING:
                        head, last = max(head,x), edge[i,d]
                    i += step
                pressure[b,d] = exp(head+loss[b,1-d])
                bounds[b,d,0] = edge[b,1-d]
                bounds[b,d,1] = first
                bounds[b,d,2] = last
    return bounds, pressure


def _offers(grid, panel, messages, unit):
    """One positive loss f log(f/max(p,q)) per flank, weighted by
    map retention between the two peaks. The loss ranks proposals only.
    """
    bins = len(unit)
    if bins < 4:
        return
    if messages is None:
        messages = grid.messages(panel, flanks=True)
    _, offsets, aliases, p, reset = grid.args(panel.paths, panel.frequency)
    prior = _prior(p)
    gather = offsets[:-1, None, None] + aliases[:, :, None]*(grid.rows+1)[:, None, None] + aliases[:, None, :]
    # A full redraw separates independent intervals. Within each interval,
    # log retention turns a product over gaps into an endpoint difference.
    boundaries = np.r_[0, np.flatnonzero(reset == 1.) + 1, bins]
    spans = [(a+1, b-1) for a, b in zip(boundaries, boundaries[1:], strict=False) if b-a >= 4]
    if not spans:
        return
    steps = np.log1p(-np.where(reset == 1., 0., reset))
    distance = np.r_[0., -np.cumsum(steps)]

    intervals = np.asarray(spans, dtype=np.int64)

    def locate(n):
        return _locate(grid.transfer[n], gather, messages.left[n], messages.right[n],
                       prior, p, distance, intervals, unit)

    yield from grid.map_work(locate, range(len(grid.pair)))


def _returns(grid, panel, messages, unit):
    pressure = np.zeros((len(grid.pair), len(unit), 2))
    bounds = np.empty((*pressure.shape, 3), np.int64)
    for n, (edges, scores) in enumerate(_offers(grid, panel, messages, unit)):
        bounds[n], pressure[n] = edges, scores
    return bounds, pressure


def brackets(grid, panel, messages, history):
    """Nominate the complete strongest class without a sample-order winner.

    K distinct words keep full comparisons cubic. Charging overlaps
    repeatedly against one grid length keeps all erased-bin work linear.
    """
    bins = len(grid.rows)
    bounds, pressure = _returns(grid, panel, messages, np.arange(bins))
    best = pressure.max(initial=0.)
    if best <= _ROUNDING:
        return ()
    floor = best-_ROUNDING*max(1.,best)
    intervals = {}
    length = 0
    for edges, scores in zip(bounds, pressure, strict=True):
        if scores.max(initial=0.) < floor:
            continue
        for b,d in np.argwhere(scores >= floor):
            end, first, last = map(int, edges[b,d])
            for edge in (first,last):
                key = (edge,end) if d == 0 else (end,edge)
                if key not in intervals:
                    length += key[1]-key[0]
                    if len(intervals) >= len(panel.frequency) or length > bins:
                        history.append(dict(operation="tract", omitted=1,
                                            reason="tied return class exceeds work allowance"))
                        return ()
                intervals[key] = max(intervals.get(key,0.), float(scores[b,d]))
    return tuple((a,b,intervals[a,b]) for a,b in sorted(intervals))


@njit(cache=True, nogil=True)
def _forced(unit, bounds, pressure):
    """Retain intervals common to every best disjoint packing.

    An omission [a,b) jumps from a-1 to b, reserving one intact block
    between runs. Skipping a block costs zero. Every offered jump spans
    its reporting bin, so bin order suffices for both dynamic programs.
    Duplicate jumps compete by maximum, including across libraries.
    """
    count = unit[-1]+1
    left = np.zeros(count+1)
    right = np.zeros(count+1)
    lo = np.full(count, count+1, np.int64)
    hi = np.zeros(count, np.int64)
    for phase in range(3):
        threshold = left[-1]-_ROUNDING*max(1., left[-1])
        for b in range(len(unit)):
            j = len(unit)-1-b if phase == 1 else b
            k = unit[j]
            if phase == 0:
                left[k+1] = max(left[k+1], left[k])
            elif phase == 1:
                right[k] = max(right[k], right[k+1])
            for n in range(len(bounds)):
                for d in range(2):
                    score = pressure[n,j,d]
                    if score <= 0.:
                        continue
                    end = bounds[n,j,d,0]
                    for edge in bounds[n,j,d,1:]:
                        a, z = (edge-1,end) if d == 0 else (end-1,edge)
                        if phase == 0:
                            left[z] = max(left[z], left[a]+score)
                        elif phase == 1:
                            right[a] = max(right[a], right[z]+score)
                        elif left[a]+score+right[z] >= threshold:
                            lo[a], hi[a] = min(lo[a],z), max(hi[a],z)
    # Every optimal path crosses cut a once. A jump is forced exactly
    # when no earlier jump crosses it and every successor agrees.
    far = 0
    spans = []
    for a in range(count):
        if left[a]+right[a+1] >= threshold:
            lo[a] = a+1
        if far <= a and lo[a] == hi[a]:
            spans.append((a+1, hi[a]))
        far = max(far, hi[a])
    return spans


def omissions(grid, panel, messages):
    """Score disjoint whole-block returns in linear time after the scan."""
    unit = np.repeat(np.arange(len(grid.spans)), np.diff(grid.spans).ravel())
    return _forced(unit, *_returns(grid, panel, messages, unit))


def _exterior_swaps(messages, start, stop, p, gap, map_work, members=None):
    """Test the two clamps around one neutral bin on the original sample team."""
    m = len(p)
    prior = _prior(p)
    left = messages.left[:, start]
    right = messages.right[:, stop-1]
    labels = np.zeros((3, m), np.int64)
    labels[0] = labels[-1] = np.arange(m)
    offsets = np.array([0, m*m, m*m+1, 2*m*m+1])
    pair = np.full((len(left), offsets[-1], 2), -np.log(2.))
    pair[:, :m*m, 1] = pair[:, -m*m:, 1] = -np.inf
    pair[:, :m*m, 0] = 0.
    np.subtract(left, prior, out=pair[:, :m*m, 0].reshape(left.shape), where=np.isfinite(prior))
    pair[:, -m*m:, 0] = right.reshape(len(left), m*m)
    # Center the junction on the physical gap. The zero edge just
    # attaches the neutral read-order average to the second clamp.
    return analyze(pair, offsets, labels, p, np.array([gap, 0.]), swaps=True,
                   swap_members=members, map_work=map_work).swaps[0]


@njit(cache=True, nogil=True)
def _erased(left, right, lp, order, edges):
    """Propagate the two clamps through the absence of observations.

    The first missing site averages the two read orders. Further
    neutral sites cannot change this symmetry. Keep the directed
    prediction at either endpoint and only propagate the flanks.
    Per-bin scales cancel in every single-edit ratio.
    """
    m = len(lp)
    head = np.empty((1, len(edges)+1, m, m))
    tail = np.empty_like(head)
    for i in range(m):
        for j in range(m):
            prior = lp[i] + lp[j]
            head[0,0,i,j] = left[i,j]-prior if np.isfinite(prior) else 0.
            tail[0,-1,i,j] = right[order[i], order[j]]
    x, y = np.empty((m, m)), np.empty((m, m))
    _unbind(head[0,0], x, False)
    _unbind(tail[0,-1], y, False)
    row, col = np.empty(m), np.empty(m)
    for b in range(len(edges)):
        _advance(x, lp, edges[b], x, row, col)
        _advance(y, lp, edges[-b-1], y, row, col)
        head[0,b+1] = x
        tail[0,-b-2] = y
    for b in range(len(edges)+1):
        for i in range(m):
            for j in range(m):
                head[0,b,i,j] += lp[i]+lp[j]
    return head, tail


def interiors(grid, paths, history):
    """Close an interruption between matching runs on two anchored paths.

    Nominate at most one donor per recipient, by shared bin count.
    The count ranks proposals only. Both ends need distinct exterior
    histories and those anchors must be in one connected component.
    """
    island = np.r_[0, np.cumsum(grid.reset == 1.)]
    for i, row in enumerate(paths.T):
        same = paths == row[:, None]
        common = same.sum(axis=0)
        start = same.argmax(axis=0)
        stop = len(row) - same[::-1].argmax(axis=0)
        interior = (start > 0) & (stop < len(row)) & (common < stop-start)
        candidates = np.flatnonzero(interior)
        candidates = candidates[island[start[candidates]-1] == island[stop[candidates]]]
        if not len(candidates):
            continue
        sizes = common[candidates]
        top = candidates[sizes == sizes.max()]
        tied = len(top) > 1
        if len(candidates) > 1:
            history.append(dict(operation="shared interval", row=i, tied=tied,
                                omitted=len(candidates)-int(not tied)))
        if tied:
            continue
        j = int(top[0])
        a, b = int(start[j]), int(stop[j])
        trial = paths.copy()
        trial[a:b, i] = paths[a:b, j]
        if (trial == trial[:, i, None]).all(axis=0).sum() == 1:
            yield trial, dict(row=i, donor=j, start=a, stop=b)


def moves(grid, panel, messages, history):
    """Offer distinct tied intervals to the same whole-panel comparison."""
    from .path_sum import _tables

    intervals = brackets(grid, panel, messages, history)
    if not intervals:
        return
    p = grid.args(panel.paths, panel.frequency)[3]
    with np.errstate(divide="ignore"):
        lp = np.log(p)
    tables = _tables(grid.transfer, grid.offsets, grid.basis, True)
    for start, stop, strength in intervals:
        yield from _move(grid, panel, messages, history, p, lp, tables, start, stop, strength)


def _move(grid, panel, messages, history, p, lp, tables, start, stop, strength):
    k = len(p)-1
    order = np.arange(k+1)
    edges = grid.reset[start:stop-1]
    # Withhold all observations in the tract. Composition of copying
    # transitions has retention equal to the product of the retentions.
    gap = -np.expm1(np.log1p(-edges).sum())
    outside = _exterior_swaps(messages, start, stop, p, gap, grid.map_work, grid.fitting_samples)
    pairs = np.triu_indices(k, 1)
    gain = outside[pairs]
    best = float(gain.max(initial=0.))
    if best > _SCORE_TOLERANCE:
        winners = np.flatnonzero(gain >= best - _SCORE_TOLERANCE)
        if len(winners) != 1:
            history.append(dict(operation="tract", omitted=len(winners), start=start, stop=stop,
                                reason="tied exterior swaps"))
            return
        i, j = pairs[0][winners[0]], pairs[1][winners[0]]
        order[i], order[j] = j, i

    paths = np.ascontiguousarray(panel.paths[start:stop], np.int64)
    rows = grid.rows[start:stop]
    offsets = grid.offsets[start:stop+1]
    shape = (len(paths), k, rows.max())
    values, shifts, cuts = tables

    def predict(n):
        # One sample per task bounds the two directional arrays by the
        # tract length. Its flanks include no observation in the target.
        sample = slice(n, n+1)
        left, right = _erased(messages.left[n, start], messages.right[n, stop-1], lp, order, edges)
        result = np.full(shape, -np.inf)
        _changes(0, len(paths), grid.transfer[sample], offsets, paths, rows,
                 left, right, result,
                 values[sample], shifts[sample, start:stop], cuts[start:stop+1])
        return result

    gains = np.zeros(shape)
    for terms in grid.map_work(predict, range(len(grid.pair))):
        gains += terms
    peak = gains.max(axis=2)
    change = (peak > _SCORE_TOLERANCE) & ((gains >= peak[:, :, None] - _SCORE_TOLERANCE).sum(axis=2) == 1)
    if not change.any():
        return  # A suffix alone was tested as an ordinary move.
    proposal = panel.paths.copy()
    proposal[stop:] = panel.paths[stop:, order[:-1]]
    proposal[start:stop][change] = gains.argmax(axis=2)[change]
    touched = change.any(axis=0) | (order[:-1] != np.arange(k))
    details = dict(start=start, stop=stop, pressure=strength, exterior_gain=best,
                   aliases=int(change.sum()), rows=tuple(map(int, np.flatnonzero(touched))))
    yield "tract", proposal, details
