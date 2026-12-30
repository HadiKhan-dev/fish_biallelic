"""Reopen an earlier sequence of local labels under the original observations.

A parent can lose a word that would require several coordinated one-bin
changes to recover. Use the archived words only as candidates. At the
current frequencies, replace the no-redraw part of each person's likelihood
through this span. Keep the incumbent mass of all other histories. This is
a nomination score. The normal parent comparison reprices every history.
"""

from collections import Counter
from math import exp, log, log1p

import numpy as np
from numba import literally, njit

from .path_cycle import _rank
from .path_data import _compose
from .path_edit import _edits
from .path_levels import _FAN_IN
from .path_search import _SCORE_TOLERANCE, _continuity, _marked_cuts, _span_cuts
from .path_sum import _margins, _move, _pack, _sum_log, _transfer
from .read_dependence import _view


@njit
def _gains(transfer, offsets, reset, start, words, labels, p, left, right, linear):
    """One person. Preserve both read orders even when ancestry stays fixed."""
    linear = literally(linear)
    m, w = len(labels), words.shape[1]  # includes the unexplained partner
    piece = np.empty((w, w, 2))
    whole = np.empty_like(piece)
    active = np.empty((m, m, 2))
    row, col = np.empty(m), np.empty(m)
    stable = np.exp(right) if linear else right.copy()
    redrawn = np.full((m, m), 0. if linear else -np.inf)
    shift = survival = 0.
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
        shift += _pack(transfer, offsets[b], words[j, labels], width, active, linear)
        _transfer(stable, active, stay, False, linear)
        _transfer(redrawn, active, other, False, linear)
        if j:
            r = reset[b-1]
            survival += 2.*log1p(-r)
            # The two terms add to the ordinary suffix. Use its single
            # normalizer. Never subtract nearly equal likelihoods.
            combined = stay + other if linear else np.logaddexp(stay, other)
            total = _margins(combined, p, row, col, linear)
            _move(other, row, col, total, total if linear else 0., r, redrawn, linear)
            if linear:
                shift += log(total)
                stable[:] = stay * ((1.-r)**2 / total)
            else:
                stable[:] = stay + 2.*log1p(-r)

    # The prior probability of no redraw is unchanged by an edit.
    # The single-bin kernel computes the conditional log ratio for
    # this event, including two occurrences of the same named row.
    work = np.empty(m), np.empty(m), np.empty(m), np.empty((m, 4)), np.empty(4*m+1)
    gain = np.zeros((m-1, w-1))
    # An uninterrupted path can be tiny in an otherwise well scaled
    # suffix. Its log mass is already the denominator of the edits.
    a = _edits(left, right, whole.reshape(w*w, 2), labels, work, gain, False) + survival
    if linear:
        mass = 0.
        for i in range(m):
            for j in range(m):
                mass += exp(left[i,j])*other[i,j]
        b = log(mass) + shift
    else:
        b = _sum_log((left+other).ravel())
    return np.logaddexp(a+gain, b) - np.logaddexp(a, b)


@njit(cache=True, nogil=True)
def _tile(transfer, offsets, reset, start, words, labels, p, left, right, lo, hi, linear):
    """Contract a contiguous slice of samples under a single worker lease."""
    end = start + len(words) - 1
    total = np.zeros((len(labels)-1, words.shape[1]-1))
    for i in range(lo, hi):
        if linear:
            total += _gains(transfer[i], offsets, reset, start, words, labels, p, left[i, start], right[i, end], True)
        else:
            total += _gains(transfer[i], offsets, reset, start, words, labels, p, left[i, start], right[i, end], False)
    return total


def _changes(grid, panel, messages, archive):
    """Whole-span gains for disjoint candidate sets, including both edge costs."""
    paths = panel.paths
    n, k = len(grid.transfer), paths.shape[1]
    p = np.r_[(1.-grid.mass)*panel.frequency, grid.mass]
    # Use the same range certificate as the ordered chromosome pass.
    # On a positive edge even an unchanged copy may redraw into itself.
    # The redrawn mass therefore includes at least r*min(p) of the sum.
    # When all gaps vanish it is exactly zero.
    linear = bool(p.min() > 0. and log(p.min()) >= grid.log_floor)
    with np.errstate(divide="ignore"):
        law = _view(p if linear else np.log(p), np.float64)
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
    # Reserve several tiles per lane to balance unequal child lengths.
    tiles = 4*lanes
    step = max(1, min(n, (n*len(batch)+tiles-1)//tiles))

    def tile(job):
        index, low = job
        first, _, words, labels = batch[index]
        gain = _tile(grid.transfer, offsets, reset, first, words, labels, law,
                     messages.left, messages.right, low, min(low+step, n), linear)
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


def _alignment(current, words):
    """First prefix identifying every distinct role in use. Other roles may be absent."""
    same = np.ones((current.shape[1], words.shape[1]), bool)
    for x, y in zip(current, words, strict=True):
        same &= x[:, None] == y
        count = same.sum(axis=1)
        if not count.all():
            break
        if count.max() == 1:
            order = same.argmax(axis=1)
            if len(np.unique(order)) == len(order):
                return order
            break
    return None


def _continuations(paths, families, history):
    """A whole child alternative can require two cuts at the parent.

    Attach a roster from either end to the distinct words actually in
    use. Every use of a shared role takes its continuation together.
    A missing role needs no placement. The ordinary challenge prices
    whole offers and refits them. Bounded fan-in and O(K) child rivals
    give O(K) offers, O(B K²) labels and O(B K³) alignment work.
    """
    for first, family in families:
        stop = first + len(family[0])
        current = paths[first:stop]
        roles, uses = np.unique(current, axis=1, return_inverse=True)
        uses = uses.ravel()
        omitted = 0
        for words in family:
            mapped = False
            # A stalled terminal search can span arbitrarily many
            # disconnected children. Never pay a full fit per island.
            if len(families) <= _FAN_IN:
                for step in (1, -1):
                    order = _alignment(roles[::step], words[::step])
                    if order is None:
                        continue
                    mapped = True
                    alternative = words[:, order[uses]]
                    changed = np.flatnonzero((current != alternative).any(axis=0))
                    if changed.size:
                        proposal = paths.copy()
                        proposal[first:stop] = alternative
                        yield "child continuation", proposal, dict(child_span=(first, stop),
                                                                   rows=tuple(map(int, changed)))
            omitted += int(not mapped)
        if omitted:
            # An unchanged word shared by all rosters has no disputed link.
            copies = Counter(key for words in family for key in {row.tobytes() for row in words.T})
            rows = [i for i, row in enumerate(current.T) if 0 < copies[row.tobytes()] < len(family)]
            history.append(dict(operation="child proposals", omitted=omitted,
                                affected=tuple(_span_cuts(paths, (first, stop), rows))))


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
        affected = np.zeros((k, len(paths)+1), bool)
        if len(chosen) < k:
            for a, i, word, g in entries.values():
                if abs(g-floor) <= _SCORE_TOLERANCE:
                    affected[i, a] = affected[i, a+len(word)] = True
        affected[:, 0] = affected[:, -1] = False
        history.append(dict(operation="coarse proposals", examined=len(chosen),
                            omitted=len(entries)-len(chosen), affected=_marked_cuts(affected)))
    for a, i, word, gain in chosen:
        proposal = paths.copy()
        proposal[a:a+len(word),i] = word
        yield "coarse", proposal, dict(start=a, stop=a+len(word), rows=(i,), proposed_gain=gain)
    yield from _continuations(paths, grid.families, history)
