"""Plan disjoint chromosome joins. Support governs nominations, never the whole fit."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from .local_release import _ROUNDING
from .read_dependence import _view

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


def sample_tiles(grid, count):
    """Expose sample slices if the available blocks cannot fill the grant."""
    n = len(grid.pair)
    lanes = getattr(grid.map_work, "workers", 1)
    step = max(1, -(-n*count // lanes))
    for i in range(count):
        for lo in range(0, n, step):
            yield i, lo, min(n, lo+step)


@njit(cache=True, nogil=True)
def _offered(transfer, offsets, rows, first, stop, lo, hi, out):
    names = np.arange(rows[first:stop].max()+1)
    lower = np.empty((4, 2))
    upper = np.empty_like(lower)
    for n in range(lo, hi):
        out[n] = False
        for b in range(first, stop):
            terms = transfer[n, offsets[b]:offsets[b+1]]
            if _changes(terms, names[:rows[b]+1], False, False, lower, upper):
                out[n] = True
                break


def informative(grid):
    """One contrast between offered named pairs suffices for the mesh."""
    transfer = _view(grid.transfer, np.float64)
    offsets = _view(grid.offsets, np.int64)
    rows = _view(grid.rows, np.int64)
    seen = np.empty((len(grid.spans), len(grid.pair)), bool)

    def inspect(task):
        i, lo, hi = task
        first, stop = grid.spans[i]
        _offered(transfer, offsets, rows, first, stop, lo, hi, seen[i])

    for _ in grid.map_work(inspect, sample_tiles(grid, len(seen))):
        pass
    return seen


@njit
def _changes(terms, names, unknown, assigned, lower, upper):
    """Check each read direction independently, stopping at the first contrast.

    The mesh compares all named pairs. For a fitted assignment compare
    only pairs related by simultaneous permutation. A heterozygote can
    distinguish different slots from equal ones without orienting either.
    Alias lookup follows the comparison of slot identities.
    """
    lower.fill(np.inf)
    upper.fill(-np.inf)
    k, width = len(names)-1, names[-1]+1
    end = k+int(unknown)
    for i in range(end):
        # An unexplained pair has no named slot to permute.
        for j in range(end-int(i == k)):
            group = 2 if i == k else 3 if j == k else int(assigned and i != j)
            index = width*names[i]+names[j]
            for channel in range(2):
                x = terms[index, channel]
                lower[group, channel] = min(lower[group, channel], x)
                upper[group, channel] = max(upper[group, channel], x)
                if upper[group, channel] > lower[group, channel]+_ROUNDING:
                    return True
    return False


@njit(cache=True, nogil=True)
def _contacts(transfer, offsets, labels, unknown, first, stop, out):
    lower = np.empty((4, 2))
    upper = np.empty_like(lower)
    for b in range(first, stop):
        names = labels[b]
        if (names[:-1] == names[0]).all():
            out[b].fill(False)
            continue
        for n in range(len(transfer)):
            terms = transfer[n, offsets[b]:offsets[b+1]]
            out[b, n] = _changes(terms, names, unknown, True, lower, upper)


def incidence(grid, paths):
    """One scan on the fitted paths, at most O(N K²) per bin.

    Full permutation symmetry suffices to exclude an observation
    from the contact graph. A remaining contact can still be invariant
    under some exchanges. The identity probes and rivals still apply.
    """
    transfer = _view(grid.transfer, np.float64)
    offsets = _view(grid.offsets, np.int64)
    labels = _view(np.column_stack((paths, grid.rows)), np.int64)
    seen = np.empty((len(paths), len(transfer)), bool)

    def inspect(i):
        first, stop = grid.spans[i]
        _contacts(transfer, offsets, labels, grid.mass > 0., first, stop, seen)

    for _ in grid.map_work(inspect, range(len(grid.spans))):
        pass
    return _seams(seen, grid.reset)


def _seams(seen, reset):
    """Which informative bins cannot have a common row assignment?

    At equal named frequencies a component of the bin-library graph
    can be permuted as a unit. Each library sees just one such component
    between full redraws. A library spanning a different component can
    therefore connect both flanks without orienting the middle.
    """
    seams = []
    bounds = np.r_[0, np.flatnonzero(reset >= 1.)+1, len(seen)]
    for lo, hi in zip(bounds, bounds[1:], strict=False):
        part = seen[lo:hi]
        remaining = part.any(axis=1)
        active = np.flatnonzero(remaining)
        root = np.full(len(part), -1)
        used = np.zeros(part.shape[1], bool)
        # The next frontier depends on the previous one. Expand each
        # bin and each library once, O(bins * libraries) including scans
        # over the masks. Empty bins have no orientation of their own.
        while remaining.any():
            seed = remaining.argmax()
            bins = np.array([seed])
            while len(bins):
                root[bins] = seed
                remaining[bins] = False
                samples = part[bins].any(axis=0) & ~used
                used |= samples
                bins = np.flatnonzero(part[:, samples].any(axis=1) & remaining)
        for j in np.flatnonzero(np.diff(root[active])):
            a, b = active[j:j+2]
            # Retain both sides of a flat stretch and the component
            # anchors. The same anchor can reappear beyond another.
            seams.append((int(lo+a+1), int(lo+b), int(lo+root[a]), int(lo+root[b])))
    return seams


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
    """Minimize batches outside the center, then imbalance and cut weight.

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
