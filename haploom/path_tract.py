"""Nominate one jointly disputed interior tract for complete rescoring.

A wrong run of labels can push a carrier onto another path and back.
Each isolated replacement is then judged using neighbours that already
imply the detour. Locate one interval from lost directional support and
withhold it as a unit. The support statistic and all conditional scores
below are proposal information only. Full stationary evidence and the
path prior decide acceptance in path_search.
"""

import numpy as np

from .path_edit import _changes
from .path_search import _SCORE_TOLERANCE, _carrier, _through
from .path_sum import analyze


def _prior(p):
    with np.errstate(divide="ignore"):
        lp = np.log(p)
    return lp[:, None] + lp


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

    def locate(n):
        left, right = messages.left[n], messages.right[n]
        posterior = _through(left, grid.transfer[n, gather])
        posterior += right
        posterior -= posterior.max(axis=(1, 2), keepdims=True)
        np.exp(posterior, out=posterior)
        marginal = _carrier(posterior)
        marginal /= marginal.sum(axis=1, keepdims=True)
        floor = np.maximum(marginal, p)

        def loss(prediction):
            ratio = np.divide(prediction, floor, out=np.ones_like(floor), where=prediction > floor)
            return (prediction * np.log(ratio))[:, :-1].max(axis=1)

        with np.errstate(divide="ignore"):
            first = np.log(loss(_carrier(np.exp(left)))) + distance
            last = np.log(loss(_carrier(np.exp(right + prior)))) - distance
        best = empty
        for lo, hi in spans:
            # For a fixed right end only the strongest previous start can
            # win. Exclude a one-bin proposal already covered by changes().
            head = first[lo:hi-1]
            value = np.maximum.accumulate(head) + last[lo+1:hi]
            j = int(value.argmax())
            support = float(np.exp(value[j]))
            if support > best[2]:
                best = int(lo + head[:j+1].argmax()), int(lo + j+2), support
        return best, n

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


def _clamps(messages, start, stop, p, order, reset, samples, *, choose=False, map_work=map):
    """Use the chromosome kernel on the two exterior factors and neutral bins.

    The first observation divides out the stationary pair law already
    present in the prefix prediction. The suffix is already a likelihood.
    One shared neutral row per omitted bin avoids a second dense grid.
    """
    m = len(p)
    prior = _prior(p)
    left = messages.left[samples, start]
    right = messages.right[samples, stop-1]
    bins = len(reset)+1
    labels = np.zeros((bins, m), np.int64)
    labels[0] = labels[-1] = np.arange(m)
    widths = np.ones(bins, np.int64)
    widths[0] = widths[-1] = m*m
    offsets = np.r_[0, np.cumsum(widths)]
    # This nomination omits all target reads. No representative read
    # connects its exterior anchors. The anchors preserve their own
    # ordering, each neutral interior row averages the two orientations.
    pair = np.full((len(left), offsets[-1], 2), -np.log(2.))
    pair[:, :m*m, 1] = pair[:, -m*m:, 1] = -np.inf
    pair[:, :m*m, 0] = 0.
    np.subtract(left, prior, out=pair[:, :m*m, 0].reshape(left.shape), where=np.isfinite(prior))
    pair[:, -m*m:, 0] = right[:, order[:, None], order].reshape(len(left), m*m)
    return analyze(pair, offsets, labels, p, reset, flanks=not choose, swaps=choose, map_work=map_work)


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
    outside = _clamps(messages, start, stop, p, order, np.array([gap, 0.]), slice(None),
                      choose=True, map_work=grid.map_work)
    pairs = np.triu_indices(k, 1)
    gain = outside.swaps[-1][pairs]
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
    reset = np.r_[0., edges, 0.]
    shape = (len(paths), k, rows.max())

    def predict(n):
        # One sample per task bounds the two directional arrays by the
        # tract length. Its flanks include no observation in the target.
        sample = slice(n, n+1)
        missing = _clamps(messages, start, stop, p, order, reset, sample)
        result = np.full(shape, -np.inf)
        _changes(0, len(paths), grid.transfer[sample], offsets, paths, rows,
                 missing.left[:, 1:-1], missing.right[:, 1:-1], result)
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
