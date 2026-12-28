"""Structured SMC′ source trees and mutations on a single chromosome.

Sample one contemporaneous leaf per source copy and one more for the
reference. A population has constant diploid effective size until its
lineages enter its parent at an absolute age in generations. No migration.
The local tree evolves in relative Morgans. A draw's entire history is
reproducible from its Generator state, independent of the ascertainment.
"""

import math
from functools import cache
from graphlib import TopologicalSorter
from numbers import Real

import numpy as np

from ._arrays import real_array
from .resources import LargerDraw


def _number(value, name):
    if not isinstance(value, Real) or isinstance(value, bool) or not 0 <= value < math.inf:
        raise ValueError(f"expected finite nonnegative {name}")
    return float(value)


def _populations(populations, leaves, reference):
    if not isinstance(populations, dict) or not populations:
        raise ValueError("supply named source populations")
    graph = TopologicalSorter()
    split, sizes, ancestors = {}, {}, {}
    for name, spec in populations.items():
        if not isinstance(name, str) or not name or not isinstance(spec, dict):
            raise ValueError("supply named populations with size and optional parent and split_generations")
        if spec.keys() - {"size", "parent", "split_generations"}:
            raise ValueError(f"unknown population setting in {name}")
        sizes[name] = _number(spec.get("size"), "population size")
        if sizes[name] <= 0:
            raise ValueError("diploid population size must be positive")
        parent = spec.get("parent")
        age = spec.get("split_generations")
        if parent is None or parent == "":
            if age is not None:
                raise ValueError("the root has no split_generations")
            graph.add(name)
            split[name] = math.inf
        else:
            if not isinstance(parent, str) or parent not in populations:
                raise ValueError("unknown population parent")
            graph.add(parent, name)
            ancestors[name] = parent
            split[name] = _number(age, "split_generations")
    if len(ancestors) != len(populations) - 1:
        raise ValueError("populations must have exactly one root")
    # Stable sort puts children before their parents at simultaneous splits.
    order = sorted(graph.static_order(), key=split.__getitem__)
    if any(split[c] > split[p] for c, p in ancestors.items()):
        raise ValueError("child split age cannot exceed its parent's split age")
    index = {p: i for i, p in enumerate(order)}
    copies = (*leaves, next(iter(populations)) if reference is None else reference)
    if len(copies) < 2 or any(not isinstance(p, str) or p not in index for p in copies):
        raise ValueError("supply at least one source copy and known leaf and reference populations")
    leaf = np.array([index[p] for p in copies], np.int64)
    return (np.array([index.get(ancestors.get(p), -1) for p in order], np.int64),
            np.array([split[p] for p in order]), np.array([sizes[p] for p in order]),
            leaf, np.bincount(leaf, minlength=len(order)))


def _initial(rng, populations):
    """Compete independent within-population Kingman clocks up to each split."""
    merger, split, size, leaf, initial = populations
    n = len(leaf)
    # One parent pointer per node. Age[-1] is the top of the root lineage.
    parent = np.full(2 * n - 1, -1, np.int64)
    age = np.zeros(2 * n)
    age[-1] = np.inf
    origin = np.empty_like(parent)
    origin[:n] = leaf
    live, group, count = np.arange(n), leaf.copy(), initial.copy()
    candidates = np.empty_like(leaf)
    t, epoch, k = 0.0, 0, n
    while k > 1:
        end, winner = split[epoch], -1
        for p in range(epoch, len(size)):
            h = count[p]
            if h >= 2:
                # h choose 2 pairs, each with hazard 1 / (2 Ne).
                when = t + rng.exponential() * (4.0 / (h * (h - 1)) * size[p])
                if when < end:
                    end, winner = when, p
        if not math.isfinite(end):
            raise ValueError("coalescence time outside finite range")
        if winner < 0:
            p = merger[epoch]
            count[p] += count[epoch]
            for j in range(k):
                if group[j] == epoch:
                    group[j] = p
            t, epoch = end, epoch + 1
            continue
        if end <= t:
            raise ValueError("coalescence interval below generation resolution")
        t = end
        h = 0
        for j in range(k):
            if group[j] == winner:
                candidates[h] = j
                h += 1
        a, b = rng.integers(0, h), rng.integers(0, h - 1)
        i, j = candidates[a], candidates[b + int(b >= a)]
        v = 2 * n - k
        parent[live[i]], parent[live[j]] = v, v
        age[v], origin[v] = t, winner
        live[i] = v
        live[j], group[j] = live[k - 1], group[k - 1]
        k -= 1
        count[winner] -= 1
    return parent, age, origin, np.arange(len(parent))


def _branch(lengths, position):
    """Inverse branch measure, including the closed upper endpoint for u=1."""
    last = -1
    for v in range(len(lengths)):
        if lengths[v] > 0:
            last = v
            if position < lengths[v]:
                return v, position
            position -= lengths[v]
    if last < 0:
        raise ValueError("mutation requested with zero separating length")
    return last, lengths[last]


def _regraft(rng, populations, tree, cut, t, counts):
    """Trace the detached lineage against the *whole* old tree, including itself."""
    merger, split, size, leaf, initial = populations
    parent, age, origin, order = tree
    # Replay births and population splits in time order to compute the
    # number of possible targets. Each merge consumes one lineage. Starting
    # at the cut, integrate this count / (2 Ne) until a unit exponential.
    counts[:] = initial
    group, epoch, i = origin[cut], 0, len(leaf)
    hazard = rng.exponential()
    while True:
        coalescence = age[order[i]] if i < len(order) else np.inf
        bound = min(split[epoch], coalescence)
        if t < bound:
            scale = (2.0 / counts[group]) * size[group]
            available = (bound - t) / scale
            if hazard < available:
                when = t + hazard * scale
                if not t < when < bound:
                    raise ValueError("reattachment interval below generation resolution")
                break
            if not math.isfinite(bound):
                raise ValueError("reattachment time outside finite range")
            hazard -= available
            t = bound
        if split[epoch] <= coalescence:
            counts[merger[epoch]] += counts[epoch]
            if group == epoch:
                group = merger[epoch]
            epoch += 1
        else:
            counts[origin[order[i]]] -= 1
            i += 1

    # Resolve the target's population at this age by a single reverse
    # sweep over splits. After the root there is still one possible target.
    rank = rng.integers(0, counts[group])
    for p in range(len(counts) - 1, -1, -1):
        counts[p] = counts[merger[p]] if p < epoch else p
    for target in range(len(parent)):
        if age[target] <= when < age[parent[target]] and counts[origin[target]] == group:
            if rank == 0:
                break
            rank -= 1
    else:
        raise RuntimeError("missing SMC′ reattachment target")
    if target == cut:
        return  # An invisible self-return is part of the SMC′ law.

    # Suppress the old binary merge, reusing its slot on the target edge.
    # Returning to the edge above that merge just changes its age.
    v = parent[cut]
    if target != v:
        for sibling in range(len(parent)):
            if parent[sibling] == v and sibling != cut:
                parent[sibling] = parent[v]
                break
        parent[v] = parent[target]
        parent[target] = v
    age[v], origin[v] = when, group
    # All other ages and their order are unchanged.
    j = len(leaf)
    while order[j] != v:
        j += 1
    while j > len(leaf) and age[order[j - 1]] > when:
        order[j] = order[j - 1]
        j -= 1
    while j + 1 < len(order) and age[order[j + 1]] < when:
        order[j] = order[j + 1]
        j += 1
    order[j] = v


def _separating(tree, lengths, carried, exclude_reference, below, mass):
    """The two sides of an eligible edge must both have carried descendants."""
    parent, _, _, order = tree
    n = len(carried)
    below[:n] = carried
    below[n:] = 0
    for v in order[:-1]:
        below[parent[v]] += below[v]
    total = below[order[-1]]
    if exclude_reference:
        v = n - 1
        while v >= 0:
            below[v] = 0
            v = parent[v]
    measure = 0.0
    for v in range(len(parent)):
        mass[v] = lengths[v] if 0 < below[v] < total else 0.0
        measure += mass[v]
    return measure


def _walk(rng, populations, length, segment_m, segment_bp, carried, site_m, site_bp, uniforms,
          columns, exclude_reference, capacity):
    record = capacity > 0
    # Every tree determines the next cut and target. Independent chromosomes
    # and replicates can run concurrently, each with a private Generator.
    tree = _initial(rng, populations)
    parent, age, _, order = tree
    n = carried.shape[1]
    counts = np.empty_like(populations[4])
    below = np.empty_like(parent)
    lengths, mass = np.empty(len(parent)), np.empty(len(parent))
    derived = np.empty((n, len(site_m)), np.int8)
    marks = np.zeros(2 * n, np.int8)  # marks[-1] stays zero above the root
    intervals = np.empty((3, len(segment_m) if record else 0))
    segment, k, used = 0, 0, 0
    x, bp = 0.0, segment_bp[0]
    while True:
        total = 0.0
        for v in range(len(parent)):
            lengths[v] = age[parent[v]] - age[v] if parent[v] >= 0 else 0.0
            total += lengths[v]
        if not 0 < total < np.inf:
            raise ValueError("tree length outside positive finite range")
        change = x + rng.exponential() / total if x < length else np.inf
        if change <= x:
            raise ValueError("SMC′ cut spacing below map coordinate resolution")
        if change >= length:
            change = np.inf  # The last tree owns every bp at the terminal coordinate.
        while True:
            end, end_bp = change, -np.inf
            if segment + 1 < len(segment_m) and segment_m[segment + 1] < change:
                end, end_bp = segment_m[segment + 1], segment_bp[segment + 1]
            start = k
            while k < len(site_m) and (site_m[k] < end or site_m[k] == end and site_bp[k] < end_bp):
                k += 1
            if record or start < k:
                measure = _separating(tree, lengths, carried[segment], exclude_reference, below, mass)
                if record:
                    if used == capacity:
                        raise LargerDraw("source genealogy exceeded the reserved interval workspace")
                    if used == intervals.shape[1]:
                        grown = np.empty((3, min(capacity, 2 * used)))
                        grown[:, :used] = intervals
                        intervals = grown
                    intervals[0, used], intervals[1, used], intervals[2, used] = x, bp, measure
                    used += 1
                for j in range(start, k):
                    pick, _ = _branch(mass, uniforms[j] * measure)
                    for v in order[:n-1:-1]:
                        marks[v] = v == pick or marks[parent[v]]
                    for v in range(n):
                        derived[v, columns[j]] = v == pick or marks[parent[v]]
            x, bp = end, end_bp
            if end == change:
                break
            segment += 1
        if not math.isfinite(change):
            break
        cut, offset = _branch(lengths, rng.random() * total)
        t = age[cut] + offset
        if t >= age[parent[cut]]:
            t = math.nextafter(age[parent[cut]], -math.inf)
        _regraft(rng, populations, tree, cut, t, counts)
    return intervals[:, :used].copy(), derived


@cache
def _kernel():
    from numba import njit
    from numba.extending import register_jitable

    for function in (_initial, _branch, _regraft, _separating):
        register_jitable(function)
    return njit(cache=True, nogil=True)(_walk)


class Genealogy:
    """A structured source with H copies plus a final reference leaf.

    Supply populations keyed by name, with size and optional parent and
    split_generations. Leaves are population names in source-copy order.
    A None reference_population uses the first declared population.
    length is the nonnegative chromosome span in Morgans.
    """

    def __init__(self, populations, leaves, reference_population, length):
        self._populations = _populations(populations, leaves, reference_population)
        self.length = _number(length, "length in Morgans")

    def _segments(self, rng, segment_m, segment_bp, carried):
        if not isinstance(rng, np.random.Generator):
            raise ValueError("supply a private NumPy Generator for the source genealogy")
        m, bp = real_array(segment_m, "segment Morgans"), real_array(segment_bp, "segment bp")
        if (m.ndim != 1 or not len(m) or bp.shape != m.shape or not np.isfinite(m).all()
                or not np.isfinite(bp).all() or m[0] != 0 or m[-1] > self.length or bp[0] < 1
                or np.any(m[1:] < m[:-1]) or np.any(bp[1:] <= bp[:-1])):
            raise ValueError("expected increasing physical segment starts with nondecreasing Morgans from zero")
        rows = np.ascontiguousarray(carried)
        if rows.dtype != bool or rows.shape != (len(m), len(self._populations[3])):
            raise ValueError("carried must be boolean [segments, source copies plus reference]")
        return m, bp, rows

    def separating(self, rng, segment_m, segment_bp, carried, *, capacity=None):
        """Return float64 starts in Morgans, physical starts and separating generations.

        Supply one left boundary (relative Morgans and bp) and boolean
        carried row per segment, starting at (0, first bp). Tree cuts
        precede finite bp at the same genetic coordinate and use -inf bp.
        The terminal point is included. Space is linear in cuts plus
        segments and leaves. Only the current tree is retained.
        """
        segments = self._segments(rng, segment_m, segment_bp, carried)
        empty = np.empty(0)
        if capacity is None:
            capacity = np.iinfo(np.int64).max
        if len(segments[0]) > capacity:
            raise LargerDraw("source segments exceed the reserved interval workspace")
        intervals, _ = _kernel()(rng, self._populations, self.length, *segments, empty, empty, empty,
                                 np.empty(0, np.int64), False, int(capacity))
        return tuple(intervals)

    def mutations(self, rng, segment_m, segment_bp, carried, site_m, site_bp, uniforms, *, exclude_reference=False):
        """Replay from an identically initialized RNG and draw one mutation per site.

        Return int8 [H+1, sites] derived states before reference orientation.
        The site arrays may contain repeats and be in any physical order.
        Branches are sampled proportional to separating lengths using the
        supplied independent uniforms in [0,1]. Exclude reference ancestry
        for copy changes. A site without an eligible branch raises ValueError.
        """
        segments = self._segments(rng, segment_m, segment_bp, carried)
        m, bp = real_array(site_m, "site Morgans"), real_array(site_bp, "site bp")
        u = real_array(uniforms, "branch uniforms")
        if (m.ndim != 1 or bp.shape != m.shape or u.shape != m.shape or not np.isfinite(bp).all()
                or not np.isfinite(m).all() or np.any(bp < segments[1][0]) or np.any(m < 0) or np.any(m > self.length)
                or not np.isfinite(u).all() or np.any(u < 0) or np.any(u > 1)):
            raise ValueError("expected site coordinates in the chromosome and matching branch uniforms in [0,1]")
        if np.any(bp[1:] < bp[:-1]):
            columns = np.argsort(bp, kind="stable")
            m, bp, u = m[columns], bp[columns], u[columns]
        else:
            columns = np.arange(len(bp))
        if np.any(m[1:] < m[:-1]):
            raise ValueError("site Morgans must be nondecreasing in physical order")
        return _kernel()(rng, self._populations, self.length, *segments, m, bp, u, columns,
                         exclude_reference, 0)[1]
