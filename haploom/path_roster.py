"""Nominate an unordered set of founder paths from a beam of intact words.

Each draw chooses uniformly from the named paths and one as-yet unnamed
path. For the latter independently marginalize a uniform label in each
child. This keeps a first candidate evaluable before its partners have
been found. The child likelihoods already marginalize unexplained mass.
This proposal never adds evidence to the full signed chromosome fit.
"""

from math import fsum, log, prod

import numpy as np

from .path_search import _SCORE_TOLERANCE


def _tiles(count, samples):
    # Two float64 column tiles occupy at most 2 MiB or one path per lane.
    width = max(1, (1 << 17) // samples)
    return (slice(a, min(count, a+width)) for a in range(0, count, width))


def _initial(likelihoods, paths):
    """Likelihood of two unnamed draws, one named draw, and two identical named draws."""
    n = len(likelihoods[0])
    base = np.ones(n)
    arm = np.ones((len(paths), n))
    diagonal = np.ones_like(arm)
    for table, codes in zip(likelihoods, paths.T, strict=True):
        single = table.mean(axis=2)
        base *= single.mean(axis=1)
        for part in _tiles(len(paths), n):
            local = codes[part]
            arm[part] *= single[:, local].T
            diagonal[part] *= table[:, local, local].T
        del single
    # Each sample's child likelihood is centered at one. Even exact
    # zeros then leave base >= product(1 / child_width²) in a batch.
    if not np.all(base > 0.):
        raise ValueError("expected centered diploid likelihoods with support for every sample")
    return base, arm, diagonal


def _column(likelihoods, paths, chosen, out):
    """P(offspring observations | path r, chosen) for each r, never all pairs."""
    out.fill(1.)
    for table, codes, label in zip(likelihoods, paths.T, chosen, strict=True):
        out *= table[:, label, codes].T


def _panel(likelihoods, paths):
    """Raw log likelihood and one posterior frequency update, conditional on named draws."""
    total, arm, column = _initial(likelihoods, paths)
    total += arm.sum(axis=0)
    for row in paths:
        _column(likelihoods, paths, row, column)
        arm += column
    total += arm.sum(axis=0)
    arm /= total
    # Jeffreys counts as in the ordinary frequency fit. The extra
    # unnamed draw is integrated here and is not a new founder.
    counts = .5 + 2.*arm.sum(axis=1)
    return float(np.log(total).sum()) - 2*len(total)*log(len(paths)+1), counts/counts.sum()


def _charges(widths, count, n):
    """Uniform local names, unordered distinct paths, telescoping count and frequency volume."""
    from scipy.special import gammaln

    sizes = np.arange(1., count+1)
    word = fsum(log(k) for k in widths)
    return (sizes*word - gammaln(sizes+1) + np.log(sizes*(sizes+1))
            + .5*(sizes-1)*log(n))


def _greedy(likelihoods, archive, costs, limit, work):
    """One column update and one scan of the archive for each admitted prefix.

    A_nr is the sum over partners of candidate r, including the unnamed
    partner. Z_n sums all ordered pairs in the current set. Adding r
    contributes exactly 2 A_nr + D_nr. No pair votes independently.
    """
    paths = archive.paths
    total, arm, diagonal = _initial(likelihoods, paths)
    n = len(total)
    gains = np.empty(len(paths))
    slopes = np.empty_like(gains)
    words = prod(t.shape[1] for t in likelihoods)
    taken = np.zeros(len(paths), bool)
    first_tie = np.full(len(paths), limit+1)
    order, values = [], []
    pending = None

    def evaluate(part):
        current = arm[part]
        increment = np.empty_like(current)
        if pending is not None:
            _column(likelihoods, paths[part], pending, increment)
            current += increment
        np.add(current, current, out=increment)
        increment += diagonal[part]
        increment /= total
        slopes[part] = increment.sum(axis=1)
        np.log1p(increment, out=increment)
        gains[part] = increment.sum(axis=1)

    reason = "archive" if limit == len(paths) else "work"
    future = np.arange(2., len(paths)+2)**2
    best = -np.inf
    for k in range(1, limit+1):
        for _ in work(evaluate, _tiles(len(paths), n)):
            pass
        # The unnamed partner integrates every possible word. Thus
        # sum_j P_rj <= words * A_nr for any added set. For u additions
        # Jensen bounds the increase before dilution by
        # N log(1 + u (words+2) max_r slopes[r] / (2N)).
        # At the following slope even the linear term of (1+u/k)^2
        # covers it. The roster charge only grows thereafter.
        if k > 1 and slopes[~taken].max() < 4.*n/(k*(words+2)):
            reason = "bound"
            break
        gains[taken] = -np.inf
        tied = np.flatnonzero(gains >= gains.max()-_SCORE_TOLERANCE)
        if len(tied) > 1:
            first_tie[tied] = np.minimum(first_tie[tied], k)
        # Archive order is decreasing beam score. It only chooses a
        # representative of a likelihood tie and never enters the sum.
        i = int(tied[0])
        taken[i] = True
        order.append(i)
        pending = paths[i]
        total += 2.*arm[i] + diagonal[i]
        value = float(np.log(total).sum()) - 2*n*log(k+1) - costs[k-1]
        values.append(value)
        best = max(best, value)
        # Each new ordered pair adds at most one per sample. Thus the
        # current deficit from perfect support cannot decrease. Jensen's
        # inequality bounds every extension, even after a losing prefix.
        if k < len(paths):
            deficit = max(0., (k+1)**2 - total.mean())
            bound = n*np.log1p(-deficit/future[k:]) - costs[k:]
            if bound.max() < best-_SCORE_TOLERANCE:
                reason = "bound"
                break
    winners = np.flatnonzero(np.asarray(values) >= best-_SCORE_TOLERANCE)
    size = int(winners[0])+1
    chosen = np.asarray(order[:size], np.int64)
    # A full set can include both members of an earlier tie. The
    # narrower order is certified only up to the first tied admission.
    prefix = min(size-1, int(first_tie.min())-1)
    first_tie[chosen] = limit+1
    ties = int((first_tie <= size).sum()) + len(winners)-1
    return chosen, values[size-1], ties, len(order), reason, prefix


def roster(likelihoods, archive, *, work=map, room=None):
    """Return proposed archive indices, starting weights and nomination diagnostics.

    Each likelihood is a symmetric nonnegative [sample,row,row] array
    with maximum one per sample. Archive paths are distinct, in beam
    order. A resource limit cannot change the selected set.
    """
    widths = [x.shape[1] for x in likelihoods]
    paths = archive.paths
    count = len(paths)
    if not count:
        raise ValueError("expected at least one path in the beam")
    costs = _charges(widths, count, len(likelihoods[0]))
    # Spend at most one expansion per available local label. A budget
    # stop is recorded as such, not a conclusion that the search closed.
    limit = min(sum(widths), count)
    chosen, value, ties, examined, reason, prefix = _greedy(likelihoods, archive, costs, limit, work)
    options = {tuple(sorted(chosen)): (value, chosen, ties, prefix)}
    # Every child can anchor a complete starting panel. Keep the first
    # beam word for each of its local names, then compare the entire set.
    for column in paths.T:
        _, first, pos = np.unique(column, return_index=True, return_inverse=True)
        cutoff = archive.scores[first[pos]]
        split = int(np.count_nonzero(archive.scores >= cutoff-_SCORE_TOLERANCE)) - len(first)
        first.sort()
        key = tuple(first)
        if key not in options:
            ll, _ = _panel(likelihoods, paths[first])
            options[key] = ll-costs[len(first)-1], first, split, 0
    peak = max(row[0] for row in options.values())
    leaders = [row for row in options.values() if row[0] >= peak-_SCORE_TOLERANCE]
    score, chosen, ties, prefix = min(leaders, key=lambda row: (len(row[1]), tuple(sorted(row[1]))))
    if room is not None and len(chosen) > room:
        from .local import LargerPanel
        raise LargerPanel(len(chosen))
    _, weights = _panel(likelihoods, paths[chosen])
    # Opposite walks can jointly retain every word even after a
    # truncated intermediate endpoint. Widening cannot add one then.
    saturated = archive.truncated and count < prod(widths)
    pressure = archive.pressure(chosen) if saturated else {}
    widen = {}
    for c in archive.cuts:
        key = c.column, c.row
        used = pressure.get(key, 0)
        if used and (c.tied or used >= c.quota or len(chosen) == count):
            widen[key] = max(widen.get(key, 0), max(2*c.quota, used))
    ties += len(leaders)-1
    if ties or (saturated and archive.ties):
        prefix = 0
    detail = dict(paths=count, examined=examined, count=len(chosen), starts=len(options), prefix=prefix,
                  score=float(score), gain=float(score-value), unique=not ties, ties=ties,
                  omitted=count-examined if reason == "work" else 0, reason=reason,
                  saturated=bool(saturated), widen=bool(widen),
                  pressure=[(a,b,n) for (a,b),n in sorted(pressure.items())],
                  overrides=[(a,b,n) for (a,b),n in sorted(widen.items())])
    return chosen, weights, detail
