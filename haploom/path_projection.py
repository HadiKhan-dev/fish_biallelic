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
from .path_search import _nominate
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
    """Optimize the first-order proposal, one omitted slot per block."""
    score = factors[0].diagonal().copy()
    previous = []
    slots = np.arange(len(score))
    # Every update depends on the preceding best prefix. Missing blocks
    # have no factor. Carry a representative through each neutral span.
    for t in range(1, len(blocks)):
        if blocks[t] == blocks[t-1]:
            score += factors[t].diagonal()
        else:
            choices = score[:, None] + factors[t]
            # Carry the chosen prefix score, including numerical ties.
            link = _nominate(choices.T)
            previous.append((blocks[t-1], link))
            score = choices[link, slots]
    drop = np.full(count, _nominate(score))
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


def project(grid, panel):
    """Return a proposed [B,K−1] reduction and its [B,K] rearrangement.

    Supply the initial panel with K≥2 and its scoring grid. The retained
    named slots share the named mass equally for this proposal. Refit
    both outputs on the full data before interpreting either. Tied
    representatives do not imply identifiable connections.

    For B bins and H local blocks the one initial challenge costs
    O(N B K² + N H K³), O(B K²) state and O(K²) per active worker.
    Independent sample tiles and edges share the grid's ordered map.
    """
    paths = np.asarray(panel.paths, dtype=np.int64)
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
        return paths[:, :-1].copy(), paths.copy()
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
    chosen = _trace(terms, blocks, len(grid.spans))
    arranged = _connect(paths, grid.spans, chosen)
    return arranged[:, :-1].copy(), arranged
