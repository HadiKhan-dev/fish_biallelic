"""Full-sib search by conditional likelihood from family_model.

Each proposal affects at most two families. Compute offers together on
the current partition. Take disjoint gains, checking the updated graph.
Parent slots do not establish biological identity or direction.
"""

import math
from dataclasses import dataclass
from hashlib import blake2b

import numpy as np

from .family_model import FamilyModel

# Margins in nats. Numerical ties cannot determine a placement. The
# sweep limit bounds work, never the size of a family.
_TOL = 1e-6
_SWEEPS = 30


def batch_limit(classes):
    """Keep full rows together, bounded by query descriptors and class combinations.

    At 320 samples and 100 sites, 1,024 queries leave almost every
    contraction with one or two tiles. Target up to 16,384 comparisons
    or 2 MiB of half-sib class terms. A complete choice row can be wider.
    """
    return min(1 << 14, (2 << 20) // (8 * classes**3))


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
        v = row.round(10) + 0.
        v[flip] = v[flip, ::-1]
        # Fingerprint rows in linear space. Reflection changes only the
        # final tie between exact mirror profiles on symmetric maps.
        forward = blake2b(v, digest_size=16).digest()
        reverse = blake2b(v[::-1].copy(), digest_size=16).digest()
        profiles.setdefault(forward, []).append(i)
        keys.append((round(float(np.ptp(v, axis=1).sum()), 8), min(forward, reverse), forward))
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
    def __init__(self, model, order, unique, of, parents):
        self.model, self.order, self.unique = model, order, unique
        n = self.n = model.samples
        self.penalty = math.log(max(n, 1))
        self.of, self.parents = of, parents
        self.live = np.fromiter(dict.fromkeys(of[order]), np.int64)
        self.size = np.bincount(of, minlength=n)
        groups = [[] for _ in range(n)]
        for x in order:
            groups[of[x]].append(x)
        self.groups = tuple(tuple(groups[f]) for f in self.live)
        for f, members in zip(self.live, self.groups, strict=True):
            model.set_family(f, members)
        self.blocked = np.zeros((n, n), bool)
        self.reaches = np.zeros_like(self.blocked)
        for f in self.live:
            upstream = _ancestors(of, parents, f)
            self.blocked[f, upstream] = True
            self.reaches[f, of[upstream]] = True
        self.ll = self.scores(0)

    def _batches(self, rows, columns):
        step = max(1, batch_limit(len(self.model.laws.latent)) // max(1, len(columns)))
        for i in range(0, len(rows), step):
            yield rows[i:i + step]

    def _value(self, base, change=-1, sign=1, slots=(-1, -1), unit=0):
        """Full-data search prior. A unit vote compares likelihoods alone.

        Give the latent option and all possible sampled identities together
        equal prior mass per slot. The log N charge applies to the resulting
        family, so deleting and adding the same slot cancel exactly.
        """
        evidence = self.model.score(base, change, sign, slots, unit)
        if unit:
            return evidence
        return evidence - self.penalty * np.count_nonzero(np.asarray(slots) >= 0, axis=-1)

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
        cursor = 0
        for block in self._batches(live, live):
            first, second = np.nonzero(np.arange(cursor, cursor + len(block))[:, None] < np.arange(len(live)))
            cursor += len(block)
            f, g = block[first], live[second]
            # A union must retain all distinct sequenced parents.
            named = np.sort(rank[np.column_stack((slots[f], slots[g]))], axis=1)
            named[:, :-1][np.diff(named, axis=1) == 0] = -1
            named.sort(axis=1)
            valid = (named[:, 1] < 0) & ~self.reaches[f, g] & ~self.reaches[g, f]
            i, f, g, pair = first[valid], f[valid], g[valid], samples[named[valid, 3:1:-1]]
            if not len(i):
                continue
            joint = self._value(n + f, n + g, slots=pair)
            gain = joint - self.ll[f] - self.ll[g]
            latent = (pair[:, 0] < 0) & (gain > _TOL)
            if latent.any():
                half = self.model.half(n + f[latent], n + g[latent])
                gain[latent] = np.where(joint[latent] > half + _TOL, gain[latent], -np.inf)
            for x, y in _runs(i):
                j = x + _top(gain[x:y])
                if gain[j] > _TOL:
                    yield _Change(gain[j], f[j], tuple(pair[j]), g[j])

    def assignments(self):
        """Offer an outside sample for the first free slot."""
        p = self.order[self.unique[self.order]]
        if not len(p):
            return
        open_rows = self.live[self.parents[self.live, 1] < 0]
        for f in self._batches(open_rows, p):
            current = self.parents[f, 0, None]
            valid = ((self.of[p] != f[:, None]) & (current != p) &
                     ~self.reaches[self.of[p], f[:, None]])
            i, j = np.nonzero(valid)
            if not len(i):
                continue
            pair = np.column_stack((p[j], current[i]))
            gain = self._value(self.n + f[i], slots=pair) - self.ll[f[i]]
            for x, y in _runs(i):
                k = x + _top(gain[x:y])
                if gain[k] > _TOL:
                    yield _Change(gain[k], f[i[k]], tuple(pair[k]))

    def comparisons(self, unit, ll, additions=None):
        """Stay versus singleton and every legal destination for each sample."""
        g = self.live
        # Before support voting a latent singleton can only merge, which
        # was already evaluated with its half-sib competitor.
        samples = self.order
        if not unit:
            home = self.of[samples]
            samples = samples[(self.size[home] > 1) | (self.parents[home, 0] >= 0)]
        for x in self._batches(samples, g):
            f = self.of[x]
            rest = self._value(self.n + f, x, -1, self.parents[f], unit)
            rest[self.size[f] == 1] = 0.
            alone = self._value(x, unit=unit)
            eligible = (f[:, None] != g) & ~self.blocked[g, x[:, None]]
            i, j = np.nonzero(eligible)
            joins = np.full((len(x), len(g) + 1), -np.inf)
            joins[:, 0] = alone
            if len(i):
                # An offer can be legal now even if an earlier ancestry
                # constraint excluded it. Score every newly required entry.
                sample = x[i]
                joined = np.full(len(i), np.nan) if additions is None else additions[j, sample]
                needed = np.isnan(joined)
                if needed.any():
                    dest = g[j[needed]]
                    joined[needed] = self._value(self.n + dest, sample[needed],
                                                 slots=self.parents[dest], unit=unit)
                    if additions is not None:
                        additions[j, sample] = joined
                joins[i, j+1] = joined - ll[g[j]]
            yield x, rest, joins

    def transfers(self, previous):
        """A leave can keep one parent, or jointly fill a vacated family's slot."""
        # Adding x depends on the destination members and the ordered
        # slots alone. Member order is constant across sweeps. Retain
        # one sweep of these scores, never eligibility, gains or votes.
        keys = [(group, *self.parents[f]) for f, group in zip(self.live, self.groups, strict=True)]
        additions = np.empty((len(keys), self.n))
        for key, row in zip(keys, additions, strict=True):
            row[:] = previous.get(key, np.nan)
        previous.clear()
        previous.update(zip(keys, additions, strict=True))

        targets = np.r_[-1, self.live]
        for x, rest, joins in self.comparisons(0, self.ll, additions):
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
                gain = self._value(x[i], slots=slots) + rest[i] - self.ll[f[i]]
                for j in np.flatnonzero(gain > _TOL):
                    k = i[j]
                    yield _Change(gain[j], f[k], tuple(parents[k]), -1, x[k], keep[j])

            i = np.flatnonzero(multiple & self.unique[x] & (parents[:, 1] < 0))
            if not len(i):
                continue
            pair = np.column_stack((x[i], parents[i, 0]))
            joint = self._value(self.n + f[i], x[i], -1, pair)
            # A slot must also improve the same reassignment with an
            # anonymous parent. Otherwise the ordinary move dominates.
            for j in np.flatnonzero(joint > rest[i] + _TOL):
                k = i[j]
                joins[k, 1:][self.reaches[self.live, f[k]]] = -np.inf
                dest = _top(joins[k])
                gain = joint[j] + joins[k, dest] - self.ll[f[k]]
                if gain > _TOL:
                    yield _Change(gain, f[k], tuple(pair[j]), targets[dest], x[k])

    def advance(self, proposals, by_gain):
        """Resolve disjoint improvements, leaving this snapshot untouched."""
        # Both schedules see every proposal. The second prioritises the
        # family with the most informative member when moves conflict.
        position = np.empty(self.n, dtype=int)
        position[self.live] = np.arange(len(self.live))
        of, parents = self.of.copy(), self.parents.copy()
        changed = set()
        free = np.flatnonzero(self.size == 0).tolist()
        for move in _ranked(proposals, position, by_gain):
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
            for x, rest, alternatives in self.comparisons(u, ll):
                stay = ll[self.of[x]] - rest
                hits[x] += weight * (stay > alternatives.max(axis=1) + _TOL)
            if len(f):
                other = self._value(self.n + f, slots=latent, unit=u)
                named[f, s] += weight * (ll[f] > other + _TOL)
        mass = sum(weights) or 1.
        return hits / mass, np.where(self.parents >= 0, named / mass, np.nan)

    def links(self):
        """Report gains for pairs of wholly latent families after the search."""
        live = self.live[self.parents[self.live, 0] < 0]
        links, gains = [], []
        for i, f in enumerate(live):
            g = live[i + 1:]
            if not len(g):
                break
            gain = self.model.half(self.n + f, self.n + g) - self.ll[f] - self.ll[g]
            hit = gain > self.penalty + _TOL
            if hit.any():
                links.append(np.column_stack((np.full(hit.sum(), f), g[hit])))
                gains.append(gain[hit])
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


def fit_families(model: FamilyModel, *, weights=None, allele_flip=None, max_sweeps=_SWEEPS) -> FamilyFit:
    """Return the higher scoring fit and leave the model on its dense family rows.

    The search compares the same log N per sampled slot objective on every
    offer, its reversal and both schedules. Report raw log evidence separately.
    """
    n = model.samples
    order, unique = _content(model.laws.child, allele_flip)
    if weights is None:
        weights = np.ones(len(model.ranges) - 1)
    if len(weights) != len(model.ranges) - 1 or max_sweeps < 1:
        raise ValueError("expected a weight per support unit and a positive sweep limit")

    # One search until two orderings of the same offers actually diverge.
    # Save only the alternative partition and resume it at the next sweep.
    def run(of, parents, offset=0, *, initial=False, by_gain=True):
        current = _Partition(model, order, unique, of, parents)
        branch = None
        sweep = offset
        previous = {}
        converged = False
        while sweep < max_sweeps:
            sweep += 1
            proposals = list(current.merges())
            if not initial:
                proposals.extend(current.assignments())
                proposals.extend(current.transfers(previous))
            step = current.advance(proposals, by_gain)
            if step is None:
                converged = True
                break
            if not initial and by_gain and branch is None:
                alternate = current.advance(proposals, False)
                if any(not np.array_equal(a, b) for a, b in zip(step, alternate, strict=True)):
                    branch = (*alternate, sweep)
            current = _Partition(model, order, unique, *step)
        ids = np.empty(n, dtype=np.int64)
        ids[current.live] = np.arange(len(current.live))
        outcome = math.fsum(current.ll), ids[current.of], current.parents[current.live], sweep, converged
        return outcome, branch

    slots = np.full((n, 2), -1)
    seed, _ = run(np.arange(n), slots, initial=True)
    first, branch = run(seed[1], slots)
    second = first if branch is None else run(*branch, by_gain=False)[0]
    choice = int(second[0] > first[0] + _TOL)
    score, of, pair, sweeps, converged = (first, second)[choice]
    slots[:len(pair)] = pair
    slots[len(pair):] = -1
    best = _Partition(model, order, unique, of, slots)
    score += best.penalty * int(np.count_nonzero(pair >= 0))
    changed = 0
    for i in range(n):
        changed += np.count_nonzero((first[1][:i] == first[1][i]) != (second[1][:i] == second[1][i]))
    members = tuple(np.flatnonzero(of == f) for f in range(len(pair)))
    hits, named = best.support(weights)
    links, gains = best.links()
    classes, confidence = _classes(model, pair)
    return FamilyFit(of, members, pair, hits, named[:len(pair)], links, gains, score,
                     ("gain", "content")[choice], abs(first[0] - second[0]), sweeps, converged,
                     changed, classes, confidence)
