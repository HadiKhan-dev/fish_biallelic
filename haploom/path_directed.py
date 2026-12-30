"""Refresh both ordered directions in lockstep using the caller's sample lanes.

At each bin combine the conditional gains before choosing any edit, and
only then advance its state and choose an exchange. The next bin sees the
exact relabelling of that revised state. Equal named masses apply solely
to nomination. Ordinary signed whole-panel refits decide acceptance.
"""

from dataclasses import replace
from math import exp, log

import numpy as np
from numba import literally, njit

from . import path_edit, path_sum
from .local_sweep import _mul
from .path_search import _SCORE_TOLERANCE, _continuity, _signature


@njit
def _best(delta):
    """Skip a tied local class. No arbitrary label ordering breaks the tie."""
    top = delta.max()
    if top <= _SCORE_TOLERANCE:
        return -1, -1, 0
    number = 0
    a = b = -1
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            if delta[i, j] >= top - _SCORE_TOLERANCE:
                a, b = i, j
                number += 1
    return (a, b, 0) if number == 1 else (-1, -1, number)


@njit(inline="always")
def _exterior(message, tail, reverse, lp, linear):
    for i in range(len(tail)):
        for j in range(len(tail)):
            z = message[i, j]
            if reverse:
                z = z - lp[i, j] if np.isfinite(lp[i, j]) else -np.inf
            tail[i, j] = exp(z) if linear else z


@njit
def _edits(lo, hi, b, reverse, raw, centers, offsets, labels, prior, lp, exterior, live, back, pending, gain, linear):
    linear = literally(linear)
    m, width = len(labels), labels[-1] + 1
    head = np.empty((m, m))
    buffer = np.empty((width * width, 2))
    work = np.empty(m), np.empty(m), np.empty(m), np.empty((m, 4)), np.empty(4 * m + 1)
    a, c = pending
    for s in range(lo, hi):
        state, tail = live[s], back[s]
        if a >= 0:
            for u in range(m):
                state[u, a], state[u, c] = state[u, c], state[u, a]
            for u in range(m):
                state[a, u], state[c, u] = state[c, u], state[a, u]
        _exterior(exterior[s, b], tail, reverse, lp, linear)
        for i in range(m):
            for j in range(m):
                head[i, j] = _mul(state[i, j], prior[i, j], linear)
        # The stationary pair prior is invariant under exchanging the
        # two physical labels. The existing ordered edit contracts both.
        x, y = (tail, head) if reverse else (head, tail)
        cell = raw[s, offsets[b] : offsets[b + 1]]
        if linear and centers.size and np.isfinite(centers[s, b]):
            path_edit._edits(x, y, cell, labels, work, gain, True)
        elif linear:
            # The flanks are already scaled. Apply the existing
            # single-edit lower bound from the always-present unknown.
            peak = cell.max()
            bound = log(x[-1, -1]) - log(x.max()) + log(y[-1, -1]) - log(y.max()) + max(cell[-1, 0], cell[-1, 1]) - peak
            if bound > 0.5 * path_sum._LOG_TINY:
                path_edit._rescale(cell, peak, buffer)
                path_edit._edits(x, y, buffer, labels, work, gain, True)
            else:
                path_edit._edits(np.log(x), np.log(y), cell, labels, work, gain, False)
        else:
            path_edit._edits(x, y, cell, labels, work, gain, False)


@njit
def _advance(lo, hi, b, reverse, raw, centers, offsets, labels, prob, reset, live, back, gain, linear):
    linear = literally(linear)
    junction = path_sum._junction(prob)
    p = prob if linear else np.log(prob)
    m = len(p)
    pair = np.empty((m, m, 2))
    emitted, retained = np.empty((m, m)), np.empty((m, m))
    predicted = np.empty((m, m))
    # The directed sweep uses equal named probabilities. All three
    # transport laws coincide, so one strict triangle suffices.
    k = m-1
    swaps = np.zeros((k*(k-1)//2, 1))
    row, col = np.empty(m), np.empty(m)
    for s in range(lo, hi):
        cached = centers.size and np.isfinite(centers[s, b])
        path_sum._pack(raw[s], offsets[b], labels, labels[-1] + 1, pair, linear and not cached)
        if reverse:
            path_sum._transfer(live[s], pair, emitted, False, linear)
        else:
            path_sum._transfer(live[s], pair, emitted, True, linear)
        mass = path_sum._margins(emitted, p, row, col, linear)
        path_sum._move(emitted, row, col, mass, mass, reset, predicted, linear)
        if reset < 1.:
            # The opposite flank already contains the redraw. Equal
            # named probabilities commute with a complete permutation,
            # so the two half-steps can both remain on that side.
            path_sum._midpoint(emitted, p, 0., row, col, linear)
            path_sum._midpoint(back[s], p, 0., row, col, linear)
            path_sum._swap_gain(emitted, back[s], retained, swaps, linear, junction)
        back[s] = predicted
    index = 0
    for i in range(k):
        for j in range(i+1, k):
            gain[i, j] = gain[j, i] = swaps[index, 0]
            index += 1


@njit(cache=True, nogil=True)
def _tile(t, edit, lo, hi, reverse, inputs, outputs, gain):
    raw, centers, offsets, reset, prior, lp, p, linear, exterior = inputs
    live, back, pending, labels = outputs
    b = len(offsets) - 2 - t if reverse else t
    k = len(labels) - 1
    if edit:
        gain.fill(0.0)
        if linear:
            _edits(
                lo, hi, b, reverse, raw, centers, offsets, labels, prior, lp, exterior, live, back, pending, gain[:k], True
            )
        else:
            _edits(
                lo, hi, b, reverse, raw, centers, offsets, labels, prior, lp, exterior, live, back, pending, gain[:k], False
            )
    else:
        # Refresh only the direction whose chosen labels changed. The
        # old active state is intact, including the preceding exchange.
        gain[k:].fill(0.0)
        for s in range(lo, hi):
            _exterior(exterior[s, b], back[s], reverse, lp, linear)
    if t < len(reset):
        r = reset[b - 1 if reverse else b]
        if linear:
            _advance(lo, hi, b, reverse, raw, centers, offsets, labels, p, r, live, back, gain[k:], True)
        else:
            _advance(lo, hi, b, reverse, raw, centers, offsets, labels, p, r, live, back, gain[k:], False)


@njit(cache=True)
def _choose(t, edit, paths, rows, cost, totals, owners, labels, previous, pending, current, ledger):
    """One unique positive choice from the entire cohort in each direction."""
    bins, k = paths.shape
    for d in range(2):
        b = bins - 1 - t if d else t
        step = -1 if d else 1
        state = labels[d]
        who = owners[d]
        record = ledger[d, b]
        if edit:
            gain = totals[d, :, : rows[b]]
            for i in range(k):
                for v in range(rows[b]):
                    if t:
                        a = previous[d, i]
                        gain[i, v] += cost[min(b, b - step)] * (int(v == a) - int(state[i] == a))
                    if t + 1 < bins:
                        z = paths[b + step, i]
                        gain[i, v] += cost[min(b, b + step)] * (int(v == z) - int(state[i] == z))
            i, v, tie = _best(gain)
            record[6] = tie
            if i >= 0:
                record[0], record[1], record[2] = gain[i, v], who[i], v
                state[i] = v
            for i in range(k):
                current[d, b, who[i]] = state[i]
        else:
            gain = totals[d, :, :k]
            nxt = paths[b + step]
            previous[d, :] = state[:-1]
            for i in range(k):
                for j in range(k):
                    if j <= i:
                        gain[i, j] = -np.inf
                    else:
                        gain[i, j] += cost[min(b, b + step)] * (
                            int(state[i] == nxt[j])
                            + int(state[j] == nxt[i])
                            - int(state[i] == nxt[i])
                            - int(state[j] == nxt[j])
                        )
            i, j, tie = _best(gain)
            record[7] = tie
            pending[d, 0], pending[d, 1] = i, j
            if i >= 0:
                record[3], record[4], record[5] = gain[i, j], who[i], who[j]
                who[i], who[j] = who[j], who[i]
                previous[d, i], previous[d, j] = state[j], state[i]


def scan(grid, paths, prob, flanks):
    """Both directions. Independent sample tiles, fixed reduction order."""
    paths = np.ascontiguousarray(paths, np.int64)
    bins, k = paths.shape
    n, m = len(grid.transfer), k + 1
    with np.errstate(divide="ignore"):
        log_p = np.log(prob)
    lp = log_p[:, None] + log_p
    linear = bool(prob.min() > 0.0 and log_p.min() >= grid.log_floor)
    prior = prob[:, None] * prob if linear else lp
    raw, centers, offsets = path_sum._tables(grid.transfer, grid.offsets, grid.basis, linear)
    args = raw, centers, offsets, grid.reset, prior, lp, prob, linear
    fixed = (args + (flanks.right,), args + (flanks.left,))
    _, cost = _continuity(grid)
    labels, previous = np.empty((2, m), np.int64), np.empty((2, k), np.int64)
    owners, pending = np.tile(np.arange(k), (2, 1)), np.full((2, 2), -1, np.int64)
    current, ledger = np.empty((2, bins, k), np.int64), np.zeros((2, bins, 8))
    state = np.full((2, n, m, m), 1.0 if linear else 0.0)
    tail = np.empty_like(state)
    # The opposite factors have been consumed when the tile returns.
    # Reuse their space for its proposed next state. It becomes active
    # only after any changed labels are rescored by that same kernel.
    buffers = [(state[d], tail[d]) for d in range(2)]
    active = [[(pair[z], pair[1-z], pending[d], labels[d]) for d, pair in enumerate(buffers)]
              for z in range(2)]
    # Roughly 64K partner contractions per task to amortize dispatch.
    # The arithmetic and sample groupings do not depend on the grant.
    r = max(k, int(grid.rows.max()))
    tile = max(2, (1 << 16) // (m * m * (r + 1)))
    count = (n + tile - 1) // tile
    pieces = np.empty((2, count, 2*k, r))
    totals = np.empty((2, k, r))
    tasks = [(d, lo, min(lo + tile, n), pieces[d, q]) for q, lo in enumerate(range(0, n, tile)) for d in (0, 1)]

    waves = ((), tasks[0::2], tasks[1::2], tasks)

    def visit(item):
        d, lo, hi, partial = item
        _tile(t, edit, lo, hi, bool(d), fixed[d], active[t % 2][d], partial)

    for t in range(bins):
        labels[0, :-1], labels[0, -1] = paths[t], grid.rows[t]
        labels[1, :-1], labels[1, -1] = paths[bins - 1 - t], grid.rows[bins - 1 - t]
        for edit in (True, False):
            if not edit and t + 1 == bins:
                break
            # The first wave scores edits and the unchanged transition
            # together. The edit ledger marks only strictly positive
            # unique winners. Reprice their transitions before choosing.
            mask = 3 if edit else int(ledger[0, t, 0] > 0) + 2*int(ledger[1, bins-1-t, 0] > 0)
            if mask:
                for _ in grid.map_work(visit, waves[mask]):
                    pass
            section = slice(None, k) if edit else slice(k, None)
            pieces[:, :, section].sum(axis=1, out=totals)
            _choose(t, edit, paths, grid.rows, cost, totals, owners, labels, previous, pending, current, ledger)
    return tuple(zip(current, ledger, strict=True))


def moves(grid, panel, _messages, history):
    """Nominate whole coherent paths in both directions.

    At equal named masses relabelling the active state leaves its probability
    invariant. Only the live messages used to nominate changes use that law.
    The ordinary fixed and refitted scores compare all complete paths.
    """
    k = len(panel.frequency)
    seed = replace(panel, frequency=np.full(k, 1.0 / k))
    prob = grid.args(seed.paths, seed.frequency)[3]
    flanks = grid.messages(seed, flanks=True)
    candidates = scan(grid, seed.paths, prob, flanks)
    del flanks
    for rev, (paths, ledger) in enumerate(candidates):
        predicted = float(ledger[:, [0, 3]].sum())
        detail = dict(
            reverse=bool(rev),
            edits=int(np.count_nonzero(ledger[:, 0])),
            exchanges=int(np.count_nonzero(ledger[:, 3])),
            tied=int(np.count_nonzero(ledger[:, 6:])),
            proposal_gain=predicted,
        )
        distinct = len(set(_signature(paths))) == k
        history.append(dict(operation="sweep proposal", distinct=distinct, **detail))
        if distinct and predicted > _SCORE_TOLERANCE:
            yield "sweep", paths, detail
