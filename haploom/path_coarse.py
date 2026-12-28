"""Reopen an earlier sequence of local labels under the original observations.

A parent can lose a word that would require several coordinated one-bin
changes to recover. Use the archived words only as candidates. At the
current frequencies, replace the no-redraw part of each person's likelihood
through this span. Keep the incumbent mass of all other histories. This is
a nomination score. The normal parent comparison reprices every history.
"""

from math import log1p

import numpy as np
from numba import njit

from .path_cycle import _rank
from .path_data import _compose
from .path_edit import _edits
from .path_search import _SCORE_TOLERANCE, _continuity
from .path_sum import _margins, _move, _pack, _sum_log, _transfer
from .read_dependence import _view


@njit(cache=True, nogil=True)
def _gains(transfer, offsets, reset, start, words, labels, lp, left, right):
    """One person. Preserve both read orders even when ancestry stays fixed."""
    m, w = len(labels), words.shape[1]  # includes the unexplained partner
    piece = np.empty((w, w, 2))
    whole = np.empty_like(piece)
    active = np.empty((m, m, 2))
    row, col = np.empty(m), np.empty(m)
    stable, redrawn = right.copy(), np.full((m, m), -np.inf)
    stay, other = np.empty_like(left), np.empty_like(left)
    for j in range(len(words)-1, -1, -1):
        b = start+j
        width = words[j, -1]+1
        _pack(transfer, offsets[b], words[j], width, piece, False)
        if j+1 < len(words):
            _compose(piece, whole, False, False)
        piece, whole = whole, piece

        # Split the suffix into two positive terms. On this edge, a
        # new redraw can precede either kind of suffix. Without a new
        # draw only the already redrawn suffix contributes to 'other'.
        _pack(transfer, offsets[b], words[j, labels], width, active, False)
        _transfer(stable, active, stay, False, False)
        _transfer(redrawn, active, other, False, False)
        if j:
            r = reset[b-1]
            total = _margins(np.logaddexp(stay, other), lp, row, col, False)
            _move(other, row, col, total, 0., r, redrawn, False)
            stable[:] = stay + 2.*log1p(-r)

    # The prior probability of no redraw is unchanged by an edit.
    # The single-bin kernel computes the conditional log ratio for
    # this event, including two occurrences of the same named row.
    work = np.empty(m), np.empty(m), np.empty(m), np.empty((m, 4)), np.empty(4*m+1)
    gain = np.zeros((m-1, w-1))
    _edits(left, right, whole.reshape(w*w, 2), labels, work, gain, False)
    a = _sum_log((left+stay).ravel())
    b = _sum_log((left+other).ravel())
    return np.logaddexp(a+gain, b) - np.logaddexp(a, b)


def _changes(grid, panel, messages, archive):
    """Whole-span gains for disjoint candidate sets, including both edge costs."""
    paths = panel.paths
    n, k = len(grid.transfer), paths.shape[1]
    p = np.r_[(1.-grid.mass)*panel.frequency, grid.mass]
    with np.errstate(divide="ignore"):
        lp = _view(np.log(p), np.float64)
    offsets, reset = _view(grid.offsets, np.int64), _view(grid.reset, np.float64)
    _, cost = _continuity(grid)
    batch = []
    for first, earlier in archive:
        stop = first+len(earlier)
        pool = np.column_stack((paths[first:stop], earlier))
        words, ids = np.unique(pool, axis=1, return_inverse=True)
        w = words.shape[1]
        if w > 1:
            words = _view(np.column_stack((words, grid.rows[first:stop])), np.int64)
            labels = _view(np.r_[ids.ravel()[:k], w], np.int64)
            batch.append((first, stop, words, labels))

    # Each lane contracts one sample tile. A long final interval can
    # use the full grant without building a sample-by-span score table.
    lanes = getattr(grid.map_work, "workers", 1)
    step = max(1, min(n, (n*len(batch)+lanes-1)//lanes))

    def tile(job):
        index, low = job
        first, stop, words, labels = batch[index]
        gain = np.zeros((k, words.shape[1]-1))
        for i in range(low, min(low+step, n)):
            gain += _gains(_view(grid.transfer[i], np.float64), offsets, reset, first,
                           words, labels, lp, _view(messages.left[i, first], np.float64),
                           _view(messages.right[i, stop-1], np.float64))
        return index, gain

    jobs = ((i, low) for i in range(len(batch)) for low in range(0, n, step))
    totals = [np.zeros((k, w.shape[1]-1)) for _, _, w, _ in batch]
    for i, gain in grid.map_work(tile, jobs):
        totals[i] += gain
    for (first, stop, words, labels), gain in zip(batch, totals, strict=True):
        words = words[:, :-1]
        current = labels[:-1]
        internal = cost[first:stop-1] @ (words[1:] != words[:-1])
        gain += internal[current, None] - internal
        for a, b in ((first-1, first), (stop, stop-1)):
            if 0 <= a < len(paths):
                match = paths[a,:,None] == words[b-first]
                same = paths[a] == paths[b]
                gain += cost[min(a,b)] * (match.astype(float) - same[:,None])
        gain[np.arange(k), current] = 0.
        yield first, words, current, gain


def moves(grid, panel, messages, history, archive):
    """One best substitution per child span, with complete tie classes.

    Each archive entry (first_bin, words) has shape [bins in child, W].
    For disjoint spans with W = O(K), one sweep costs O(N B K² + N S K³)
    for B bins and S spans. Temporary storage is O((S + lanes) K² + B K).
    The parent retains responsibility for changes of width.
    """
    paths = panel.paths
    k = paths.shape[1]
    # A change cannot create another row identical across the whole
    # component. Locate the interval of difference once per pair.
    begin, end = np.empty((k,k), np.int64), np.empty((k,k), np.int64)
    for i in range(k):
        diff = paths != paths[:,i,None]
        begin[i] = np.argmax(diff, axis=0)
        end[i] = len(paths) - np.argmax(diff[::-1], axis=0)
    entries = {}
    for first, words, current, gain in _changes(grid, panel, messages, archive):
        stop = first+len(words)
        a, b = np.nonzero((begin >= first) & (end <= stop))
        gain[a, current[b]] = -np.inf
        peak = float(gain.max())
        if peak > _SCORE_TOLERANCE:
            for i, v in zip(*np.nonzero(gain >= peak-_SCORE_TOLERANCE)):
                key = first, int(i), int(v)
                entries[key] = first, int(i), words[:,v], float(gain[i,v])
    chosen, floor = _rank(entries, k, -np.inf, _SCORE_TOLERANCE)
    if len(chosen) < len(entries):
        affected = {(i, cut) for a, i, word, g in entries.values()
                    if len(chosen) < k and abs(g-floor) <= _SCORE_TOLERANCE
                    for cut in (a, a+len(word)) if 0 < cut < len(paths)}
        history.append(dict(operation="coarse proposals", examined=len(chosen),
                            omitted=len(entries)-len(chosen), affected=tuple(sorted(affected))))
    for a, i, word, gain in chosen:
        proposal = paths.copy()
        proposal[a:a+len(word),i] = word
        yield "coarse", proposal, dict(start=a, stop=a+len(word), rows=(i,), proposed_gain=gain)
