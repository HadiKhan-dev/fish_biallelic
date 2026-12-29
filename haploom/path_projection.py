"""Propose a coherent reduction of an overcomplete chromosome panel.

Omit slot i on the left and j on the right. All common slots continue.
When i and j differ, continue left j into right i. This is a proposed
change of row correspondence, never a change to the map. It can rescue
private sequence split among tracks while dropping a duplicate elsewhere.

Rank omission paths by the probability of the first bin times each
subsequent bin's predictive probability given just its predecessor.
This first-order observation approximation counts no bin twice. It
discards longer dependence, including a bridge across an individual
sample's missing interval. Only the complete chromosome scorer can
compare the proposed panels, including across such intervals.
"""

from math import exp, log, log1p

import numpy as np
from numba import literally, njit

from .local_sweep import _add, _log, _mul
from .path_search import _SCORE_TOLERANCE
from .path_sum import _LOG_TINY, _leave_one_out, _pair, _sum_log, _unchanged
from .read_dependence import _view


@njit
def _omit(x, p, one, two, work, linear):
    """One free partner and two free copies after each single omission.

    one[s,i] integrates the partner of s over all labels except i.
    two[i] integrates s as well. The final slot is always unexplained.
    Input and one may share storage as each row is consumed before reuse.
    """
    linear = literally(linear)
    m = len(p)
    zero = 0. if linear else -np.inf
    for s in range(m):
        for t in range(m):
            work[t] = _mul(p[t], x[s, t], linear)
        _leave_one_out(work, one[s], linear)
    for i in range(m-1):
        for s in range(m):
            work[s] = zero if s == i else _mul(p[s], one[s, i], linear)
        two[i] = work.sum() if linear else _sum_log(work)


@njit
def _terms_for_pair(i, j, a, b, p, left, right, diagonal, common, linear):
    """Sum zero- and one-redraw terms for one possible correspondence.

    common holds the two-persistent-copy sum excluding BOTH i and j.
    Restore terms where one or both copies follow the new j -> i link.
    For a single persistent copy each side integrates its own other copy.
    """
    linear = literally(linear)
    both = diagonal[i] if i == j else common[min(i, j), max(i, j)]
    one = 0. if linear else -np.inf
    for s in range(len(p)):
        if s == i:
            continue
        t = i if s == j else s
        one = _add(one, _mul(p[s], _mul(left[s, i], right[t, j], linear), linear), linear)
        if i != j:
            term = _mul(_mul(p[s], p[j], linear), _mul(a[s, j], b[t, i], linear), linear)
            both = _add(both, term if s == j else _add(term, term, linear), linear)
    return both, one


@njit
def _edge(workspace, scores, p, rate, locked, x, y, linear):
    """With s=1-r the joint likelihood is s² C + 2sr U + r² L R.

    Divide by L for the conditional likelihood. The left shift cancels.
    Equal retained named weights keep each correspondence stationary.
    """
    linear = literally(linear)
    a, b, left, right, common, product, prev, curr, diagonal, work = workspace
    m, k = len(p), len(p)-1
    stay = 1.-rate if linear else log1p(-rate)
    draw = rate if linear else log(rate)
    first = _mul(stay, stay, linear)
    cross = _mul(_add(stay, stay, linear), draw, linear)
    last = _mul(draw, draw, linear)
    for i in range(m):
        for j in range(m):
            if linear:
                a[i, j] = exp(a[i, j]-x)
                b[i, j] = exp(b[i, j]-y)
            product[i, j] = _mul(a[i, j], b[i, j], linear)
    _omit(a, p, left, prev, work, linear)
    _omit(b, p, right, curr, work, linear)
    _omit(product, p, product, diagonal, work, linear)
    if not locked:
        for s in range(m):
            for t in range(m):
                product[s, t] = _mul(a[s, t], _mul(p[s], p[t], linear), linear)
        _unchanged(product, b, common, linear)
    for i in range(k):
        previous = _log(prev[i], linear)
        for j in range(i if locked else 0, i+1 if locked else k):
            if previous == -np.inf:
                scores[i, j] = -np.inf
                continue
            both, one = _terms_for_pair(i, j, a, b, p, left, right, diagonal, common, linear)
            linked = _add(_mul(first, both, linear), _mul(cross, one, linear), linear)
            joint = _add(linked, _mul(last, _mul(prev[i], curr[j], linear), linear), linear)
            scores[i, j] += _log(joint, linear) - previous + y


@njit(cache=True, nogil=True)
def _terms(lo, hi, u, v, rate, locked, pair, offsets, labels, lp):
    """One sample tile at a cut. Diagonal only inside a local block.

    The first bin supplies its own log probability. Following edges
    supply log P(right | left) for each nominated omission pair.
    Both numerical representations use the same edge computation.
    """
    m, k = len(lp), len(lp)-1
    scores = np.zeros((k, k))
    a, b, zero = np.empty((m, m)), np.empty((m, m)), np.zeros((m, m))
    left, right = np.empty((m, m)), np.empty((m, m))
    common, product = np.empty((m, m)), np.empty((m, m))
    prev, curr, diagonal = np.empty(k), np.empty(k), np.empty(k)
    work = np.empty(m)
    workspace = a, b, left, right, common, product, prev, curr, diagonal, work
    p = np.exp(lp)
    for n in range(lo, hi):
        _pair(pair[n], offsets[u], labels[u], labels[u, -1]+1, zero, a)
        if u == v:
            _omit(a, lp, left, prev, work, False)
            for i in range(k):
                scores[i, i] += prev[i]
            continue
        _pair(pair[n], offsets[v], labels[v], labels[v, -1]+1, zero, b)
        # The unexplained label survives every omission. Each copy
        # stays unexplained with probability at least p[-1], even at
        # a full reset. Use half the exponential range for this bound.
        x, y = a.max(), b.max()
        witness = 4*lp[-1] + (a[-1, -1]-x) + (b[-1, -1]-y)
        if witness > .5*_LOG_TINY:
            _edge(workspace, scores, p, rate, locked, x, y, True)
        else:
            _edge(workspace, scores, lp, rate, locked, 0., 0., False)
    return scores


def _trace(factors, blocks, count):
    """Nominate the best supported omission chain with fewest changes on a tie.

    Equal adjacent evidence cannot justify an extra pivot. Carry the
    chosen prefix's actual score into the next step. This secondary
    ordering applies only to search work, never to a fitted score.
    """
    score = factors[0].diagonal().copy()
    previous = []
    slots = np.arange(len(score))
    changes = np.zeros_like(slots)
    pivot = slots[:, None] != slots

    def least_change(values, steps):
        worse = values < values.max(axis=0) - _SCORE_TOLERANCE
        return np.argmin(np.where(worse, count, steps), axis=0)

    for t in range(1, len(blocks)):
        if blocks[t] == blocks[t-1]:
            score += factors[t].diagonal()
        else:
            choices = score[:, None] + factors[t]
            steps = changes[:, None] + pivot
            link = least_change(choices, steps)
            previous.append((blocks[t-1], link))
            score = choices[link, slots]
            changes = steps[link, slots]
    drop = np.full(count, least_change(score, changes))
    end = blocks[-1]
    for start, source in reversed(previous):
        drop[start:end] = source[drop[end]]
        end = start
    drop[:end] = drop[end]
    return drop


def _connect(paths, spans, drop):
    """Carry the surviving order through each pivot. Last slot is omitted."""
    order = np.arange(paths.shape[1])
    order = np.r_[order[order != drop[0]], drop[0]]
    result = np.empty_like(paths)
    for (start, stop), j in zip(spans, drop, strict=True):
        if order[-1] != j:
            t = np.flatnonzero(order == j)[0]
            order[t], order[-1] = order[-1], order[t]
        result[start:stop] = paths[start:stop, order]
    return result


def _factors(grid, paths):
    """Neighbor evidence after every directed change of omitted slot.

    Retained names share equal weight. A full fit will estimate their
    frequencies. For B bins and H local blocks this costs O(N B K² +
    N H K³) work, O(B K²) state and O(K²) scratch per worker.
    """
    bins, k = paths.shape
    if k < 2:
        raise ValueError("a reduction requires at least two named paths")
    pair, offsets = _view(grid.pair, np.float64), _view(grid.offsets, np.int64)
    labels = _view(np.column_stack((paths, grid.rows)), np.int64)
    with np.errstate(divide="ignore"):
        lp = np.log(np.r_[np.full(k, (1.-grid.mass)/(k-1)), grid.mass])
    lp = _view(lp, np.float64)

    def informative(b):
        # Unobserved and completely failed bins have zero log ratios.
        return np.any(pair[:, offsets[b]:offsets[b+1]])

    active = np.flatnonzero(list(grid.map_work(informative, range(bins))))
    if not len(active):
        return np.empty((0, k, k)), active
    blocks = np.repeat(np.arange(len(grid.spans)), np.diff(grid.spans).ravel())[active]
    # Retention over an unobserved interval is the product of retentions.
    # There is no edge before the first observation or after the last.
    rate = np.zeros(len(active))
    if len(active) > 1:
        with np.errstate(divide="ignore"):
            gaps = np.log1p(-grid.reset[active[0]:active[-1]])
        rate[1:] = -np.expm1(np.add.reduceat(gaps, active[:-1]-active[0]))

    terms = np.zeros((len(active), k, k))
    # Keep at least one edge per task on long chromosomes. Short grids
    # expose up to one task per four samples, as in the path sum.
    tile = 4*len(active)
    batches = (len(pair)+tile-1)//tile

    def run(task):
        t, part = divmod(task, batches)
        prior = max(0, t-1)
        lo = part*tile
        result = _terms(lo, min(lo+tile, len(pair)), active[prior], active[t], rate[t],
                        bool(blocks[t] == blocks[prior]), pair, offsets, labels, lp)
        return t, result

    for t, partial in grid.map_work(run, range(len(active)*batches)):
        terms[t] += partial
    return terms, blocks


def _pivots(terms, blocks, limit):
    """Best single change for each ordered pair, before fitting whole paths.

    The left and right diagonals price holding a slot out. At their
    meeting edge use the directed term once. Keep the same bin on the
    same side throughout a dictionary. Only complete score classes
    fit into the allowance for full re-evaluations.
    """
    from .path_cycle import _rank

    edges = np.flatnonzero(np.diff(blocks)) + 1
    if not len(edges):
        return ()
    diagonal = terms.diagonal(axis1=1, axis2=2)
    prefix = np.cumsum(diagonal, axis=0)
    suffix = np.vstack((np.cumsum(diagonal[::-1], axis=0)[::-1], np.zeros(terms.shape[1])))
    best = np.full(terms.shape[1:], -np.inf)
    pivot = np.zeros_like(best, dtype=np.int64)
    for t in edges:
        value = prefix[t-1, :, None] + terms[t] + suffix[t+1]
        take = value > best + _SCORE_TOLERANCE
        best[take] = value[take]
        pivot[take] = blocks[t]
    i, j = np.nonzero(pivot)
    pairs = {(a, b): (a, b, pivot[a, b], best[a, b]) for a, b in zip(i, j) if a != b}
    return _rank(pairs, limit, -np.inf, _SCORE_TOLERANCE)[0]


def _arrange(paths, spans, terms, blocks):
    if not len(blocks):
        return paths.copy()
    return _connect(paths, spans, _trace(terms, blocks, len(spans)))


def reductions(grid, panel):
    """Nominate omissions with zero, one and unrestricted changes of slot.

    These are nested restrictions of the same chain. In particular a
    single pivot preserves both arms of a rare word that direct deletion
    would lose. A full signed fit is required for every nomination.
    """
    paths = panel.paths
    k = paths.shape[1]
    for i in range(k):
        yield np.delete(paths, i, axis=1)
    terms, blocks = _factors(grid, paths)
    sequence = np.arange(len(grid.spans))
    for i, j, cut, _ in _pivots(terms, blocks, k):
        yield _connect(paths, grid.spans, np.where(sequence < cut, i, j))[:, :-1].copy()
    yield _arrange(paths, grid.spans, terms, blocks)[:, :-1].copy()


def project(grid, panel):
    """Return the unrestricted reduction and its full rearrangement."""
    terms, blocks = _factors(grid, panel.paths)
    arranged = _arrange(panel.paths, grid.spans, terms, blocks)
    return arranged[:, :-1].copy(), arranged
