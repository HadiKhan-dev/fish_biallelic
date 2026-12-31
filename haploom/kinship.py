"""Full-sib search by conditional likelihood from family_model.

Each proposal affects at most two families. Compute offers together on
the current partition. Take disjoint gains, checking the updated graph.
Parent slots do not establish biological identity or direction.
"""

import math
from copy import copy
from dataclasses import dataclass
from functools import partial
from itertools import chain
from hashlib import blake2b

import numpy as np

from .family_model import _CLASS_BYTES, _TILE_BYTES, FamilyModel, FamilySteps, site_bytes

# Margins in nats. Numerical ties cannot determine a placement. The
# sweep limit bounds work, never the size of a family.
_TOL = 1e-6
_SWEEPS = 30


def transfer_space(samples):
    """One sweep, bounded by the size of a contraction tile."""
    return min(_TILE_BYTES, 8*samples*samples)


def batch_limit(classes, *, linked=True):
    """Keep full rows together, bounded by query descriptors and class combinations.

    Use the 2 MiB class-table budget for every population count.
    A separate row cap repeated the same member gathers at large N.
    A complete choice row can still be wider.
    """
    return _CLASS_BYTES // (8 * classes**(2 + int(linked)))


def pair_stripe(n, classes):
    """Complete rows under one tile allowance, at least one full tile side."""
    return min(n, max(math.isqrt(batch_limit(classes)), _TILE_BYTES//(10*max(1, n))))


def offer_space(n, states, classes, count=None):
    """One complete comparison job, including both contraction and row reduction.

    Two identifier axes, validity masks, class tables, offer gains and
    update indices can coexist with a single full site tile. A linked
    comparison has three class axes but always fits its smaller batch.
    """
    if n*n <= batch_limit(classes):
        return 0
    # The owner admits a full batch. Extra lanes only need the
    # chosen tile. Two offers per sample may refill a vacated family.
    limit = n*n if count is None else min(count, n*n)
    queries = max(min(limit, batch_limit(classes, linked=False)), 2*n)
    tables = 8*classes**2*max(queries, min(limit, batch_limit(classes))*classes)
    tile = max(_CLASS_BYTES, site_bytes(2*n, 2*n, n, states, classes))
    return tile + 3*tables + 320*queries + 256*n + 8192


@dataclass(frozen=True)
class FamilyFit:
    family_of: np.ndarray
    members: tuple
    parents: np.ndarray
    support: np.ndarray
    parent_support: np.ndarray
    half_sib: np.ndarray
    half_sib_gain: np.ndarray
    score: float
    search: str
    search_margin: float
    sweeps: int
    converged: bool
    disagreement: int
    slot_class: np.ndarray
    slot_class_probability: np.ndarray


def profile_key(row, flip):
    """Numerical evidence in a fixed base order, independent of sample IDs."""
    v = row.round(10) + 0.
    if flip is not None:
        v[flip] = v[flip, ::-1]
    forward = blake2b(v, digest_size=16).digest()
    reverse = blake2b(v[::-1].copy(), digest_size=16).digest()
    return round(float(np.ptp(v, axis=1).sum()), 8), min(forward, reverse), forward


def _content(loggl, allele_flip):
    """Order by informativeness then by the full nucleotide-oriented profile.

    The caller supplies the positions where REF sorts after ALT. An
    anonymous numerical array is already in its declared allele order.
    Do not infer a direction from sample frequencies. At exactly balanced
    sites that would discard which homozygotes agree across individuals.
    """
    keys, profiles = [], {}
    flip = np.zeros(loggl.shape[1], bool) if allele_flip is None else np.asarray(allele_flip, bool)
    if flip.shape != (loggl.shape[1],):
        raise ValueError("expected one allele orientation per family site")
    for i, row in enumerate(loggl):
        key = profile_key(row, flip)
        profiles.setdefault(key[-1], []).append(i)
        keys.append(key)
    order = np.array(sorted(range(len(keys)), key=keys.__getitem__, reverse=True), dtype=np.int64)
    unique = np.zeros(len(order), bool)
    for group in profiles.values():
        if len(group) == 1 and keys[group[0]][0] > 0:
            unique[group[0]] = True
    return order, unique


def _ancestors(of, parents, family):
    """Upstream samples. Each family has at most two outgoing arcs."""
    seen = set()
    stack = list(parents[family])
    while stack:
        p = stack.pop()
        if p >= 0 and p not in seen:
            seen.add(p)
            stack.extend(parents[of[p]])
    return list(seen)


@dataclass(frozen=True)
class _Change:
    gain: float
    family: int
    slots: tuple
    target: int | None = None  # None assigns a slot. -1 creates a singleton.
    sample: int = -1          # A transfer without a sample coalesces two sibships.
    keep: int = -1


def _bound(peak):
    """Inclusive lower edge of one gain tie, in nats."""
    return peak - _TOL


def _top(values):
    """Highest evidence rank within a numerical tie of the best gain."""
    return int(np.argmax(values >= _bound(values.max())))


def _ranked(proposals, position, by_gain):
    """Descending gain bands, preserving content order within each tie.

    Anchor each band at its maximum. Comparing neighbours instead would
    chain small differences into one arbitrarily wide tie.
    """
    priorities = [0 if by_gain else position[p.family] for p in proposals]
    order = sorted(range(len(proposals)), key=lambda i: (priorities[i], -proposals[i].gain))
    first = 0
    while first < len(order):
        top = order[first]
        lower = _bound(proposals[top].gain)
        end = first + 1
        while end < len(order):
            j = order[end]
            if priorities[j] != priorities[top] or proposals[j].gain < lower:
                break
            end += 1
        for i in sorted(order[first:end]):
            yield proposals[i]
        first = end


def _runs(indices):
    bounds = np.r_[0, 1 + np.flatnonzero(np.diff(indices)), len(indices)]
    return zip(bounds[:-1], bounds[1:], strict=True)


class _Partition:
    def __init__(self, model, order, unique, of, parents, *, prior=None):
        self.model, self.order, self.unique = model, order, unique
        n = self.n = model.samples
        self.penalty = math.log(max(n, 1))
        self.of, self.parents = of, parents
        self.live = np.fromiter(dict.fromkeys(of[order]), np.int64)
        self.size = np.bincount(of, minlength=n)
        # Ewens partition weights with concentration N. A new child
        # gets one seat per existing sibling, versus N for a new
        # family. Prior odds of a particular pair sharing a family
        # are 1:N. The normalizer depends only on the fixed roster.
        self.bonus = np.zeros(n+1)
        self.bonus[1:] = self.penalty
        self.bonus[2:] += np.log(np.arange(1, n)).cumsum()
        self.counts = np.r_[np.ones(n, np.int64), self.size, 0]
        groups = [[] for _ in range(n)]
        for x in order:
            groups[of[x]].append(x)
        self.groups = tuple(tuple(groups[f]) for f in self.live)
        # Offers depend on these ordered members and sampled slots.
        # Remember two negative results per family, never a pair table.
        self.keys = [(group, *parents[f]) for f, group in zip(self.live, self.groups, strict=True)]
        self.latent = (parents < 0).all(axis=1)
        self.known = np.zeros(n, bool)
        self.closed = np.zeros((n, 2), bool)
        if prior is not None:
            for f, key in zip(self.live, self.keys, strict=True):
                if key in prior:
                    self.known[f] = True
                    self.closed[f] = prior[key]
        for f, members in zip(self.live, self.groups, strict=True):
            model.set_family(f, members)
        self.position = np.empty(n, dtype=int)
        self.position[self.live] = np.arange(len(self.live))
        # At most two sampled parents per live group. Keep adjacency
        # lists, then form reachability only for the current offer tile.
        self.children = [[] for _ in range(n)]
        self.downstream = [[] for _ in range(n)]
        for f in self.live:
            for p in self.parents[f]:
                if p >= 0:
                    self.children[p].append(f)
                    self.downstream[self.of[p]].append(f)
        # A singleton with no sampled slots can only merge, already
        # tested with its half-sibling competitor. Cache no other rows
        # for that sample until it can move.
        self.mobile = (self.size > 1) | (self.parents[:, 0] >= 0)
        self.movers = order[self.mobile[of[order]]]
        self.column = np.full(n, -1, np.int64)
        self.column[self.movers] = np.arange(len(self.movers))
        self.ll = self.scores(0)

    def rejections(self):
        """Publish only after the complete offer roster has been scored."""
        return dict(zip(self.keys, self.closed[self.live], strict=True))

    def _descendants(self, rows, *, individuals=False, both=False):
        """Groups that cannot accept this sample or this entire family."""
        mask = np.zeros((len(rows), len(self.live)), bool)
        edges = self.children if individuals else self.downstream
        for out, i in zip(mask, rows, strict=True):
            visit = edges[i].copy()
            while visit:
                f = visit.pop()
                j = self.position[f]
                if not out[j]:
                    out[j] = True
                    visit.extend(self.downstream[f])
            if both:
                # A union must also exclude ancestors of the first group.
                above = _ancestors(self.of, self.parents, i)
                out[self.position[self.of[above]]] = True
        return mask

    def _schedule(self, work, cap):
        """Spend a grant on batches or on the sites within a single batch.

        A large matrix of offers is independent along both axes. Score
        whole tiles in workers, avoiding one full class table per site
        worker and one barrier per tile. A small matrix already fits a
        single batch, so its existing site workers can use the grant.
        """
        model = self.model
        lanes = getattr(model.map_jobs, "workers", 1) if work > cap else 1
        if lanes <= 1:
            return 1, lambda compute, items, count: map(partial(compute, self), items)

        # The roster and immutable site cache are shared until the
        # ordered reduction drains. Only the mapper is different.
        view = copy(self)
        view.model = copy(model)
        # A tile can cover a long genome. Stay in this worker while
        # each completed site chunk renews the tile's own deadline.
        view.model.map_jobs = getattr(model.map_jobs, "within", None)
        classes, _, states = model.laws.latent.shape

        def distribute(compute, items, count):
            scratch = offer_space(self.n, states, classes, count)
            return model._map(partial(compute, view), items, scratch)

        return lanes, distribute

    def _batches(self, rows, columns, compute):
        width = max(1, len(columns), len(self.live))
        cap = batch_limit(len(self.model.laws.latent), linked=False)
        lanes, distribute = self._schedule(len(rows)*width, cap)
        step = max(1, min(cap//width, (len(rows)+lanes-1)//lanes))
        batches = (rows[i:i+step] for i in range(0, len(rows), step))
        return distribute(compute, batches, step*width)

    def _pairs(self, live, score, *, merging=False):
        """Score each upper triangle tile once. Reduce in complete row order."""
        n = len(live)
        cap = batch_limit(len(self.model.laws.latent))
        lanes, distribute = self._schedule(n*n, cap)
        # A triangle contains about half a square. Two waves balance
        # the short diagonal and edge jobs, within the class table cap.
        side = math.isqrt(cap)
        if lanes > 1:
            side = min(side, 1 + math.isqrt((n*n-1)//(4*lanes)))

        def tiles(first, stop):
            for start in range(first, stop, side):
                rows = np.arange(start, min(stop, start+side))
                blocked = self._descendants(live[rows], both=True) if merging else None
                for j in range(start, n, side):
                    cols = np.arange(j, min(n, j+side))
                    valid = rows[:, None] < cols
                    if blocked is not None:
                        valid &= ~blocked[:, j:j+len(cols)]
                        # Only unchanged, wholly latent pairs can reuse
                        # a negative comparison from an earlier sweep.
                        target = live[cols]
                        valid &= ~(self.closed[live[rows], 0, None]
                                   & (self.known[target] & self.latent[target]))
                    r, c = np.nonzero(valid)
                    if len(r):
                        yield start+r, j+c

        def evaluate(part, task):
            i, j = task
            return i, j, score(part, live[i], live[j])

        # Finish a stripe before publishing its links. No borrowed tile
        # can hold RAM needed for the output of the preceding stripe.
        height = pair_stripe(n, len(self.model.laws.latent))
        if not height:
            return
        stripe = np.empty((height, n))
        for start in range(0, n-1, height):
            end = min(n, start+height)
            stripe.fill(-np.inf)
            for i, j, gain in distribute(evaluate, tiles(start, end), side*side):
                stripe[i-start, j] = gain
            yield live[start:end], stripe[:end-start]

    def _value(self, base, change=-1, sign=1, slots=(-1, -1), unit=0):
        """Full-data search prior. A unit vote compares likelihoods alone.

        Give the latent option and all possible sampled identities together
        equal prior mass per slot. The log N charge applies to the resulting
        family, so deleting and adding the same slot cancel exactly.
        """
        evidence = self.model.score(base, change, sign, slots, unit)
        if unit:
            return evidence
        # -1 indexes the zero adjustment. Samples have size one.
        count = self.counts[base] + sign*self.counts[change]
        return (evidence + self.bonus[count]
                - self.penalty * np.count_nonzero(np.asarray(slots) >= 0, axis=-1))

    def scores(self, unit):
        ll = np.zeros(self.n)
        f = self.live
        ll[f] = self._value(self.n + f, slots=self.parents[f], unit=unit)
        return ll

    def merges(self):
        """A latent union must beat a common-parent explanation as well."""
        live, slots, n = self.live, self.parents, self.n
        # Order the union by evidence rank, never by sample index.
        samples = np.r_[self.order[::-1], -1]
        rank = np.empty(n+1, dtype=np.int64)
        rank[samples] = np.r_[np.arange(n), -1]

        def parents(f, g):
            named = np.sort(rank[np.column_stack((slots[f], slots[g]))], axis=1)
            named[:, :-1][np.diff(named, axis=1) == 0] = -1
            named.sort(axis=1)
            return named[:, 1] < 0, samples[named[:, 3:1:-1]]

        def score(part, f, g):
            # A union must retain all distinct sequenced parents.
            valid, pair = parents(f, g)
            result = np.full(len(f), -np.inf)
            if valid.any():
                f, g, pair = f[valid], g[valid], pair[valid]
                joint = part._value(n + f, n + g, slots=pair)
                gain = joint - self.ll[f] - self.ll[g]
                latent = (pair[:, 0] < 0) & (gain > _TOL)
                if latent.any():
                    half = part.model.half(n + f[latent], n + g[latent])
                    # The partition prior enters only once. Compare
                    # data support for a union and a shared parent.
                    size = self.size[f[latent]] + self.size[g[latent]]
                    supported = joint[latent]-self.bonus[size] > half + _TOL
                    gain[latent] = np.where(supported, gain[latent], -np.inf)
                result[valid] = gain
            return result

        latent = self.latent[live]
        for block, scores in self._pairs(live, score, merging=True):
            for f, row in zip(block, scores, strict=True):
                self.closed[f, 0] = self.latent[f] and row[latent].max(initial=-np.inf) < -_TOL
                j = _top(row)
                if row[j] > _TOL:
                    _, pair = parents([f], [live[j]])
                    yield _Change(row[j], f, tuple(pair[0]), live[j])

    def assignments(self):
        """Offer an outside sample for the first free slot."""
        p = self.order[self.unique[self.order]]
        if not len(p):
            return
        open_rows = self.live[(self.parents[self.live, 1] < 0) & ~self.closed[self.live, 1]]

        def assign(part, f):
            current = self.parents[f, 0, None]
            valid = ((self.of[p] != f[:, None]) & (current != p) &
                     ~self._descendants(f)[:, self.position[self.of[p]]])
            i, j = np.nonzero(valid)
            if not len(i):
                return []
            pair = np.column_stack((p[j], current[i]))
            gain = part._value(self.n + f[i], slots=pair) - self.ll[f[i]]
            changes = []
            for x, y in _runs(i):
                k = x + _top(gain[x:y])
                # Only a family with no descendants has considered all
                # eligible samples. New ancestry can restrict that set
                # but cannot create a new candidate for the same key.
                if not self.downstream[f[i[k]]] and gain[k] < -_TOL:
                    self.closed[f[i[k]], 1] = True
                if gain[k] > _TOL:
                    changes.append(_Change(gain[k], f[i[k]], tuple(pair[k])))
            return changes

        yield from chain.from_iterable(self._batches(open_rows, p, assign))

    def _compare(self, x, unit, ll, additions=None):
        """Stay versus singleton and every legal destination for each sample."""
        g = self.live
        f = self.of[x]
        rest = self._value(self.n + f, x, -1, self.parents[f], unit)
        rest[self.size[f] == 1] = 0.
        eligible = (f[:, None] != g) & ~self._descendants(x, individuals=True)
        i, j = np.nonzero(eligible)
        joins = np.full((len(x), len(g) + 1), -np.inf)
        # A singleton without a sampled slot is already alone.
        # Include only genuinely different alternative placements.
        leave = self.mobile[f]
        if leave.any():
            joins[leave, 0] = self._value(x[leave], unit=unit)
        if len(i):
            # An offer can be legal now even if an earlier ancestry
            # constraint excluded it. Score every newly required entry.
            sample = x[i]
            joined = np.full(len(i), np.nan)
            if additions is not None:
                cached = j < len(additions)
                columns = self.column[sample[cached]]
                joined[cached] = additions[j[cached], columns]
            needed = np.isnan(joined)
            if needed.any():
                dest = g[j[needed]]
                joined[needed] = self._value(self.n + dest, sample[needed],
                                             slots=self.parents[dest], unit=unit)
                if additions is not None:
                    additions[j[cached], columns] = joined[cached]
            joins[i, j+1] = joined - ll[g[j]]
        return x, rest, joins

    def transfers(self, previous):
        """A leave can keep one parent, or jointly fill a vacated family's slot."""
        # Adding x depends on the destination members and the ordered
        # slots alone. Member order is constant across sweeps. Retain
        # one sweep of these scores, never eligibility, gains or votes.
        keys = self.keys.copy()
        # Retain candidates in evidence order within the memory grant.
        # Newly movable samples and uncached entries are evaluated by
        # the same score as the first sweep.
        width = len(self.movers)
        del keys[transfer_space(self.n)//(8*max(1, width)):]
        additions = np.full((len(keys), width), np.nan)
        if previous:
            old = next(iter(previous.values()))[0][self.movers]
            keep = old >= 0
            source = old[keep]
            for key, row in zip(keys, additions, strict=True):
                if key in previous:
                    row[keep] = previous[key][1][source]
        previous.clear()
        previous.update((key, (self.column, row)) for key, row in zip(keys, additions, strict=True))

        targets = np.r_[-1, self.live]

        def moves(part, x):
            _, rest, joins = part._compare(x, 0, self.ll, additions)
            f = self.of[x]
            parents = self.parents[f]
            multiple = self.size[f] > 1
            for k in range(len(x)):
                j = _top(joins[k])
                gain = rest[k] + joins[k, j] - self.ll[f[k]]
                if gain > _TOL:
                    if not multiple[k] and not j:
                        yield _Change(gain, f[k], (-1, -1))
                    else:
                        yield _Change(gain, f[k], tuple(parents[k]), targets[j], x[k])

            i, s = np.nonzero((parents >= 0) & multiple[:, None])
            if len(i):
                keep = parents[i, s]
                slots = np.column_stack((keep, np.full(len(i), -1)))
                gain = part._value(x[i], slots=slots) + rest[i] - self.ll[f[i]]
                for j in np.flatnonzero(gain > _TOL):
                    k = i[j]
                    yield _Change(gain[j], f[k], tuple(parents[k]), -1, x[k], keep[j])

            i = np.flatnonzero(multiple & self.unique[x] & (parents[:, 1] < 0))
            if not len(i):
                return
            pair = np.column_stack((x[i], parents[i, 0]))
            joint = part._value(self.n + f[i], x[i], -1, pair)
            # A slot must also improve the same reassignment with an
            # anonymous parent. Otherwise the ordinary move dominates.
            for j in np.flatnonzero(joint > rest[i] + _TOL):
                k = i[j]
                joins[k, 1:][self._descendants(f[k:k+1])[0]] = -np.inf
                dest = _top(joins[k])
                gain = joint[j] + joins[k, dest] - self.ll[f[k]]
                if gain > _TOL:
                    yield _Change(gain, f[k], tuple(pair[j]), targets[dest], x[k])

        def changes(part, x):
            return list(moves(part, x))

        yield from chain.from_iterable(self._batches(self.movers, self.live, changes))

    def advance(self, proposals, by_gain):
        """Resolve disjoint improvements, leaving this snapshot untouched."""
        # Both schedules see every proposal. The second prioritises the
        # family with the most informative member when moves conflict.
        of, parents = self.of.copy(), self.parents.copy()
        changed = set()
        free = np.flatnonzero(self.size == 0).tolist()
        for move in _ranked(proposals, self.position, by_gain):
            f, g, x = move.family, move.target, move.sample
            if f in changed or g in changed:
                continue
            # Simulate the entire transition, including any slot transfer.
            # A cycle must touch an edited family. No score changes until
            # the next sweep, including after a rejected move.
            trial, slots = of.copy(), parents.copy()
            if g == -1:
                g = free[-1]
                slots[g] = move.keep, -1
            slots[f] = move.slots
            affected = [f]
            if g is not None:
                if x < 0:
                    trial[of == g] = f
                    slots[g] = -1
                else:
                    trial[x] = g
                    if self.size[f] == 1:
                        slots[f] = -1
                affected.append(g)
            if any(np.any(trial[_ancestors(trial, slots, a)] == a) for a in affected):
                continue
            of, parents = trial, slots
            if move.target == -1:
                free.pop()
            changed.update(affected)
        return (of, parents) if changed else None

    def support(self, weights):
        """Fraction of genetic length with a strictly positive margin."""
        hits = np.zeros(self.n)
        named = np.zeros_like(self.parents, dtype=float)
        f, s = np.nonzero(self.parents >= 0)
        latent = self.parents[f].copy()
        latent[np.arange(len(s)), s] = -1
        for u, weight in enumerate(weights, 1):
            ll = self.scores(u)
            compare = partial(_Partition._compare, unit=u, ll=ll)
            for x, rest, alternatives in self._batches(self.order, self.live, compare):
                stay = ll[self.of[x]] - rest
                other = alternatives.max(axis=1)
                hits[x] += weight * (np.isfinite(other) & (stay > other + _TOL))
            if len(f):
                other = self._value(self.n + f, slots=latent, unit=u)
                named[f, s] += weight * (ll[f] > other + _TOL)
        mass = sum(weights) or 1.
        return hits / mass, np.where(self.parents >= 0, named / mass, np.nan)

    def links(self, reserve=None):
        """Report gains for pairs of wholly latent families after the search."""
        live = self.live[self.parents[self.live, 0] < 0]
        # Both families are already selected. Their partition terms
        # cancel between shared-parent and unrelated explanations.
        data = self.ll - self.bonus[self.size]
        links, gains = [], []

        def score(part, f, g):
            joint = part.model.half(self.n + f, self.n + g)
            return joint - data[f] - data[g]

        for block, scores in self._pairs(live, score):
            hit = scores > self.penalty + _TOL
            count = int(np.count_nonzero(hit))
            if count:
                if reserve is not None:
                    reserve(count)
                i, j = np.nonzero(hit)
                links.append(np.column_stack((block[i], live[j])))
                gains.append(scores[i, j])
                del i, j
        if not links:
            return np.empty((0, 2), int), np.empty(0)
        return np.concatenate(links), np.concatenate(gains)


def _classes(model, parents):
    """Most probable pair of classes. Two unnamed slots are unordered."""
    calls = np.full_like(parents, -1)
    probability = np.full(len(parents), np.nan)
    if len(model.laws.latent) > 1:
        for f, pair in enumerate(parents):
            prob = model.class_probabilities(model.samples + f, pair)
            if np.all(pair < 0):
                # A report asks for unordered mass even if the linkage
                # calculation cannot orient the two classes consistently.
                prob = np.triu(prob) + np.tril(prob, -1).T
            i, j = np.unravel_index(prob.argmax(), prob.shape)
            probability[f] = prob[i, j]
            # A tied maximum is compatible with several ancestry pairs.
            # A class label would then depend only on enumeration order.
            if np.count_nonzero(prob >= probability[f] * math.exp(-_TOL)) == 1:
                calls[f] = np.where(pair < 0, [i, j], -1)
    return calls, probability


def _disagreement(first, second):
    """Count pairs joined in exactly one partition using occupied cells."""
    a, b = np.bincount(first), np.bincount(second)
    _, both = np.unique(first*len(first) + second, return_counts=True)
    # Diagonal terms cancel between the two margins and the overlap.
    return (int(a @ a) + int(b @ b))//2 - int(both @ both)


def fit_families(model: FamilyModel, *, weights=None, allele_flip=None, max_sweeps=_SWEEPS,
                 reserve_links=None, measure_rate=None, progress=None) -> FamilyFit:
    """Return the higher scoring fit and leave the model on its dense family rows.

    The search compares the same partition and sampled-slot prior on every
    offer, its reversal and both schedules. Report raw log evidence separately.
    """
    n = model.samples
    progress = progress or FamilySteps()
    order, unique = _content(model.laws.child, allele_flip)
    if weights is None:
        weights = np.ones(len(model.ranges) - 1)
    if len(weights) != len(model.ranges) - 1 or max_sweeps < 1:
        raise ValueError("expected a weight per support unit and a positive sweep limit")

    # One search until two orderings of the same offers actually diverge.
    # Save only the alternative partition and resume it at the next sweep.
    prior = {}

    def run(of, parents, offset=0, *, initial=False, by_gain=True):
        nonlocal prior
        of, parents, sweep, branch = progress.values.get("sweep", (of, parents, offset, None))
        current = _Partition(model, order, unique, of, parents, prior=prior)
        previous = {}
        converged = False
        while sweep < max_sweeps:
            sweep += 1
            proposals = list(current.merges())
            if not initial:
                proposals.extend(current.assignments())
                proposals.extend(current.transfers(previous))
            # A successor created at the sweep limit has not been
            # compared. Its new keys cannot certify any losing gains.
            prior = current.rejections()
            step = current.advance(proposals, by_gain)
            if step is None:
                converged = True
                break
            if not initial and by_gain and branch is None:
                alternate = current.advance(proposals, False)
                if any(not np.array_equal(a, b) for a, b in zip(step, alternate, strict=True)):
                    branch = (*alternate, sweep)
            progress.record("sweep", (*step, sweep, branch))
            current = _Partition(model, order, unique, *step, prior=prior)
        progress.values.pop("sweep", None)
        ids = np.empty(n, dtype=np.int64)
        ids[current.live] = np.arange(len(current.live))
        outcome = math.fsum(current.ll), ids[current.of], current.parents[current.live], sweep, converged
        return outcome, branch

    slots = np.full((n, 2), -1)
    seed, _ = progress.finish("merges", run, np.arange(n), slots, initial=True)
    first, branch = progress.finish("gain", run, seed[1], slots)
    second = first if branch is None else progress.finish("content", run, *branch, by_gain=False)[0]
    choice = int(second[0] > first[0] + _TOL)
    score, of, pair, sweeps, converged = (first, second)[choice]
    slots[:len(pair)] = pair
    slots[len(pair):] = -1
    best = _Partition(model, order, unique, of, slots)
    # The published score remains conditional log likelihood in nats.
    score += best.penalty * int(np.count_nonzero(pair >= 0)) - math.fsum(best.bonus[best.size])
    changed = _disagreement(first[1], second[1])
    boundaries = np.cumsum(best.size[:len(pair)-1])
    members = tuple(np.split(np.argsort(of, kind="stable"), boundaries))
    hits, named = progress.finish("support", best.support, weights)
    classes, confidence = _classes(model, pair)
    # The map needs the selected slots, never the link report. Resolve
    # it before materializing any potentially quadratic output list.
    if measure_rate is not None:
        progress.finish("rate", measure_rate, of, pair, members)
    links, gains = best.links(reserve_links)
    return FamilyFit(of, members, pair, hits, named[:len(pair)], links, gains, score,
                     ("gain", "content")[choice], abs(first[0] - second[0]), sweeps, converged,
                     changed, classes, confidence)
