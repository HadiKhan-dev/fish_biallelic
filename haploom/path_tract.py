"""Nominate one jointly disputed interior tract for complete rescoring.

A wrong run of labels can push a carrier onto another path and back.
Each isolated replacement is then judged using neighbours that already
imply the detour. Locate one interval from lost directional support and
withhold it as a unit. The support statistic and all conditional scores
below are proposal information only. Full stationary evidence and the
path prior decide acceptance in path_search.
"""

from math import exp, log

import numpy as np
from numba import njit

from .path_edit import _changes
from .path_search import _SCORE_TOLERANCE, _through
from .path_sum import _advance, _unbind, analyze


def _prior(p):
    with np.errstate(divide="ignore"):
        lp = np.log(p)
    return lp[:, None] + lp


@njit(cache=True, nogil=True)
def _locate(transfer, gather, left, right, prior, p, distance, spans):
    """Scan one person's two directional losses without materializing B pair grids."""
    m = len(p)
    posterior = np.empty((m, m))
    mass = np.empty((3, m))
    result = (0, 0, 0.)
    for lo, hi in spans:
        head, first = -np.inf, 0
        for b in range(lo, hi):
            peak = -np.inf
            for i in range(m):
                for j in range(m):
                    x = left[b,i,j] + transfer[gather[b,i,j], 0]
                    y = left[b,j,i] + transfer[gather[b,j,i], 1]
                    value = np.logaddexp(x, y) + right[b,i,j]
                    posterior[i,j] = value
                    peak = max(peak, value)
            # One random copy. Independent of read direction, each
            # ordered state contributes half to each of its two names.
            mass.fill(0.)
            total = 0.
            for i in range(m):
                for j in range(m):
                    f = .5*exp(left[b,i,j])
                    r = .5*exp(right[b,i,j] + prior[i,j])
                    q = exp(posterior[i,j] - peak)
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
            # Query before insertion so the two exterior peaks cannot
            # nominate a single bin. Strict improvement keeps the first.
            if exit_loss > 0. and head > -np.inf:
                score = exp(head + (log(exit_loss)-distance[b]))
                if score > result[2]:
                    result = (first, b+1, score)
            if entry > 0. and log(entry)+distance[b] > head:
                head, first = log(entry)+distance[b], b
    return result


def bracket(grid, panel, messages=None):
    """Return one half-open [start, stop) and pressure, or (0, 0, 0.).

    For a named copy with prediction f, smoothed mass q and prior p,
    use the positive log loss f log(f / max(p, q)). Weighting by f needs
    appreciable flank support. Measuring loss relative to the prior lets
    a rare founder's disappearance outweigh a transient dip in a common
    donor. The same sample must support both ends, possibly with different
    labels if a tail was exchanged. Multiply their peak losses by map
    retention. The peaks locate a disputed region. Its edges include
    adjacent observations that contradict the corresponding flank.
    This is a search heuristic, not switch evidence.
    """
    bins, _ = panel.paths.shape
    empty = (0, 0, 0.)
    if bins < 4:  # Two exterior anchors and at least two disputed bins.
        return empty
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
        return empty
    steps = np.log1p(-np.where(reset == 1., 0., reset))
    distance = np.r_[0., -np.cumsum(steps)]

    intervals = np.asarray(spans, dtype=np.int64)

    def locate(n):
        return _locate(grid.transfer[n], gather, messages.left[n], messages.right[n],
                       prior, p, distance, intervals), n

    (start, stop, strength), sample = max(
        grid.map_work(locate, range(len(grid.pair))), key=lambda item: item[0][2], default=(empty, None))
    if not stop:
        return empty

    # A plateau shares one smoothed state across conflicting observations,
    # so the peak loss can be inside the true tract. Include an adjacent
    # bin only if this same sample's prediction from outside fits worse
    # than a stationary pair. Keep a supporting flank on both sides.
    def conflicts(b, forward):
        transfer = grid.transfer[sample, gather[b]]
        emitted = _through(prior, transfer)
        stationary = np.logaddexp.reduce(emitted.ravel())
        conditional = (_through(messages.left[sample, b], transfer) if forward
                       else emitted + messages.right[sample, b])
        flank = np.logaddexp.reduce(conditional.ravel())
        return stationary - flank > _SCORE_TOLERANCE

    while start > 1 and reset[start-2] < 1. and conflicts(start-1, True):
        start -= 1
    while stop < bins-1 and reset[stop] < 1. and conflicts(stop, False):
        stop += 1
    return start, stop, strength


def _exterior_swaps(messages, start, stop, p, gap, map_work):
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
    return analyze(pair, offsets, labels, p, np.array([gap, 0.]), swaps=True, map_work=map_work).swaps[-1]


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
    """Yield at most one tract and suffix move. Borrow all incoming arrays."""
    start, stop, strength = bracket(grid, panel, messages)
    if not stop:
        return
    p = grid.args(panel.paths, panel.frequency)[3]
    k = len(p)-1
    order = np.arange(k+1)
    edges = grid.reset[start:stop-1]
    # Withhold all observations in the tract. Composition of copying
    # transitions has retention equal to the product of the retentions.
    gap = -np.expm1(np.log1p(-edges).sum())
    outside = _exterior_swaps(messages, start, stop, p, gap, grid.map_work)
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
    with np.errstate(divide="ignore"):
        lp = np.log(p)
    shape = (len(paths), k, rows.max())
    from .path_sum import _tables
    values, shifts, cuts = _tables(grid.transfer, grid.offsets, grid.basis, True)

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
    details = dict(start=start, stop=stop, pressure=strength, exterior_gain=best,
                   aliases=int(change.sum()), rows=tuple(map(int, np.flatnonzero(order != np.arange(k+1)))))
    yield "tract", proposal, details
