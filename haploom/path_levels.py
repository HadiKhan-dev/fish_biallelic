"""Plan disjoint chromosome joins. Support governs nominations, never the whole fit."""

from dataclasses import dataclass

import numpy as np

from .local_release import _ROUNDING

# Full within-batch pair mesh. Above this width retain the child rows
# and reconsider their boundaries in the next parent context.
_FAN_IN = 10


@dataclass(frozen=True)
class Boundary:
    """First right original block and bin, with counts of distinct libraries.

    adjacent uses just the two children, spanning the full connected
    interval, joint the actual batch (zero if the cut was deferred).
    """

    cut: int
    bin: int
    adjacent: int
    spanning: int
    joint: int
    reset: bool


@dataclass(frozen=True)
class Plan:
    ranges: tuple[tuple[int, int], ...]
    boundaries: tuple[Boundary, ...]
    unresolved: tuple[int, ...]
    limited: bool
    _seen: np.ndarray

    def __iter__(self):
        return iter(self.ranges)

    @property
    def done(self):
        return len(self.ranges) == len(self._seen)

    def samples(self, lo, hi):
        """Only the mesh uses this selector. One missing child need not lose a bridge."""
        needed = min(2, hi-lo)
        return np.flatnonzero(self._seen[lo:hi].sum(axis=0) >= needed)


def informative(grid):
    """Cache once per grid. One bit per original block and library.

    Local row discrimination must come from the named rows, not a
    contrast with the unexplained copy alone. A flat bin contributes
    nothing, including a constant shift of the centered likelihood.
    """
    n = len(grid.pair)
    seen = np.zeros((len(grid.spans), n), bool)

    def inspect(i):
        a, b = grid.spans[i]
        for j in range(a, b):
            lo, hi = grid.offsets[j:j+2]
            side = grid.rows[j] + 1
            # Keep the ordered channels separate. Marginalization can
            # hide a read-order contrast even when both marginals tie.
            transfer = grid.transfer[:, lo:hi].reshape(n, side, side, 2)[:, :-1, :-1]
            upper = transfer.max(axis=(1, 2))
            lower = transfer.min(axis=(1, 2))
            seen[i] |= (upper > lower+_ROUNDING).any(axis=1)

    for _ in grid.map_work(inspect, range(len(seen))):
        pass
    return seen


def _bridges(seen):
    """A sample spans precisely the cuts between its first and last evidence."""
    active = seen.any(axis=0)
    first = seen.argmax(axis=0)[active]
    last = len(seen)-1-seen[::-1].argmax(axis=0)[active]
    delta = np.bincount(first, minlength=len(seen))-np.bincount(last, minlength=len(seen))
    return np.cumsum(delta)[:-1]


def _supported(seen):
    """All interval widths for which every internal cut has a witness.

    Extend a prefix to a new endpoint iff that endpoint shares evidence
    with any child of its connected prefix. One such edge also spans
    intervening children lacking observations. Maximum distance is nine.
    """
    n = len(seen)
    legal = np.zeros((n, _FAN_IN+1), bool)
    legal[:, 1] = True
    reach = np.zeros(n, np.int8)
    edges = {}
    for d in range(1, min(n, _FAN_IN)):
        edges[d] = np.any(seen[:-d] & seen[d:], axis=1)
        ok = legal[:n-d, d+1]
        for j in range(d):
            ok |= edges[d-j][j:] & (reach[:n-d] >= j)
        reach[:n-d][ok] = d
    return legal


def _pack(lo, hi, legal, adjacent):
    """Fewest batches, then balanced sizes, then prefer the weaker cut.

    Work from both ends toward one centered interval so equal optima
    reflect exactly. For even lengths a blocked center can be empty.
    """
    size = hi-lo
    if size <= _FAN_IN:
        yield lo, hi
        return

    def side(forward):
        cost = [(0, 0, 0)]
        take = [0]
        for n in range(1, size//2+1):
            i = lo+n if forward else hi-n
            choices = []
            for width in range(1, min(n, _FAN_IN)+1):
                if legal[i-width if forward else i, width]:
                    count, area, weight = cost[n-width]
                    edge = i-width if forward else i+width
                    if n > width:
                        weight += int(adjacent[edge-1])
                    choices.append((count+1, area+width*width, weight, width))
            count, area, weight, chosen = min(choices)
            cost.append((count, area, weight))
            take.append(chosen)
        return cost, take

    left, before = side(True)
    right, after = side(False)

    # A real bridge may be off center. Compare every interval reaching
    # both halves. Prefer the stronger orientation where they differ. A
    # mirrored tie cannot select a side, so keep the best symmetric seam.
    choices = []
    half = size//2
    for i in range(max(0, size-half-_FAN_IN), half+1):
        for j in range(max(0, size-i-_FAN_IN), half+1):
            width = size-i-j
            if width and not legal[lo+i, width]:
                continue
            a, b, c = left[i]
            x, y, z = right[j]
            weight = c+z
            if i:
                weight += int(adjacent[lo+i-1])
            if j and width:
                weight += int(adjacent[hi-j-1])
            # Reserve a central slot even if the two halves cannot meet.
            rank = a+x, b+y+width*width, weight, abs(i-j), width
            choices.append((rank, i, j))
    rank, i, j = min(choices)
    if sum(key == rank for key, _, _ in choices) > 1:
        _, i, j = min(item for item in choices if item[1] == item[2])
    front = []
    t = i
    while t:
        front.append((lo+t-before[t], lo+t))
        t -= before[t]
    yield from reversed(front)
    if i+j < size:
        yield lo+i, hi-j
    while j:
        yield hi-j, hi-j+after[j]
        j -= after[j]


def batches(grid, children, level, *, information=None):
    """One planning pass, L1 from original panels. Child spans are [lo, hi).

    A full redraw or a cut with no spanning evidence separates islands.
    Recompute all weaker seams on each newly fitted span. A nonterminal
    contraction must cover at least the number of original panels in
    a balanced binary subtree of this level. This bounds work on sparse
    chains where a single growing tip could absorb one neighbor per pass.
    Always allow a whole connected island fitting in one batch to finish.
    Any unjoined seam at a fixed point remains explicitly unresolved.
    """
    if information is None:
        information = informative(grid)
    n = len(children)
    if not n:
        return Plan((), (), (), False, information[:0])
    starts = np.fromiter((v.lo for v in children), int)
    ends = np.fromiter((v.hi for v in children), int)
    intervals = np.column_stack((starts, ends)).ravel()
    seen = np.logical_or.reduceat(information[:ends[-1]], intervals[:-1], axis=0)[::2]
    bins = grid.spans[starts[1:], 0]
    # Only a complete redraw breaks continuity. A zero gap preserves it.
    breaks = np.r_[False, grid.reset >= 1.]
    reset = breaks[bins] | (ends[:-1] != starts[1:])
    adjacent = np.count_nonzero(seen[:-1] & seen[1:], axis=1)
    spanning = np.zeros(n-1, int)
    offsets = np.r_[0, np.flatnonzero(reset)+1, n]
    for a, b in zip(offsets, offsets[1:]):
        spanning[a:b-1] = _bridges(seen[a:b])
    legal = _supported(seen)
    island = np.cumsum(np.r_[False, spanning == 0])
    size = np.bincount(island)[island]
    limited = False
    possible = False
    minimum = 1 << min(level, int(len(grid.spans)).bit_length())
    for width in range(2, min(n, _FAN_IN)+1):
        small = ends[width-1:] - starts[:n-width+1] < minimum
        usable = legal[:n-width+1, width]
        usable &= island[:n-width+1] == island[width-1:]
        possible |= bool(usable.any())
        small &= size[width-1:] > _FAN_IN
        limited |= bool(np.any(small & usable))
        usable[small] = False
    offsets = np.r_[0, np.flatnonzero(spanning == 0)+1, n]
    ranges = tuple((int(i), int(j)) for a, b in zip(offsets, offsets[1:])
                   for i, j in _pack(int(a), int(b), legal, adjacent))
    joint = np.zeros(n-1, int)
    for a, b in ranges:
        if b-a > 1:
            joint[a:b-1] = _bridges(seen[a:b])
    marks = tuple(Boundary(int(i), int(b), int(a), int(s), int(j), not s)
                  for i, b, a, s, j in zip(starts[1:], bins, adjacent, spanning, joint))
    stopped = n == len(ranges)
    breaks[bins] |= (spanning == 0) | stopped
    pending = tuple(map(int, np.flatnonzero(breaks)))
    return Plan(ranges, marks, pending, limited or (stopped and possible), seen)
