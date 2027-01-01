"""Conditional composite family evidence from unborrowed dosage likelihoods.

Given the two parents' local states, independent Mendelian transmissions
make log evidence additive over members. Eliminate each private parent
first. A half-sib comparison combines two such messages before integrating
their common parent. Sampled slots use posteriors normalized by each
sample's marginal. Its own observations are scored once as a member.

The partition score conditions on nuisance estimates. It integrates the
same sampled relative independently in different family factors. A family
slot need not identify a biological parent or even its direction.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import chain

import numpy as np
from numba import njit
from scipy.special import logsumexp

from ._arrays import integer_order, readonly
from .observation_law import independent_background


@dataclass
class FamilySteps:
    """Small completed results and one resumable partition, never site messages."""

    values: dict = field(default_factory=dict)
    publish: Callable | None = None

    def record(self, name, value):
        self.values[name] = value
        if self.publish is not None:
            self.publish(name, self.values)

    def finish(self, name, calculate, *args, **options):
        if name not in self.values:
            self.record(name, calculate(*args, **options))
        return self.values[name]


@dataclass(frozen=True)
class FamilyLaws:
    """Immutable inputs to the family contraction. Float64, log units in nats.

    child[n,m,3] holds raw log likelihoods and sampled holds local inputs
    for sampled slots. latent[c,m,h] holds the log probabilities of h local
    states given each of c equally likely genome-wide classes.
    expand(child, sampled, config, lo, hi, members, slots) gathers log child
    terms in np.triu_indices(h) order and log slot posteriors for just these
    rows and sites in [lo, hi). Three states and one class suffice without
    ancestry. Two sources retain the homologue-specific allele and source.

    Optional composition[n,1+units,t,t] holds block log evidence for pairs
    of transmitted source types. Row zero scores the full span. latent_type
    [c,t] is the type indicator and log_sampled_type[n,t] holds log masses. dosage[h] maps
    states to ALT dosage. All arrays share the canonical sample/site axes.
    """

    child: np.ndarray
    latent: np.ndarray
    sampled: np.ndarray
    composition: np.ndarray | None = None
    latent_type: np.ndarray | None = None
    log_sampled_type: np.ndarray | None = None
    dosage: np.ndarray | None = None
    config: np.ndarray | None = None
    expand: Callable | None = None
    role_axis: np.ndarray | None = None


@njit(inline="always")
def segregation(x, y, z):
    """Log likelihoods with one heterozygote and a 0, 2 or 1 dosage mate."""
    half = math.log(2.)
    a = np.logaddexp(x, y) - half
    b = np.logaddexp(y, z) - half
    return a, b, np.logaddexp(a, b) - half


@njit(cache=True, nogil=True)
def _mendelian(child, sampled, prior, lo, hi, members, slots):
    """Three dosage states. A heterozygote transmits either allele equally."""
    terms = np.empty((len(members), hi-lo, 6))
    post = np.empty((len(slots), hi-lo, 3))
    for i, row in enumerate(members):
        for j in range(hi-lo):
            x, y, z = child[row, lo+j]
            a, b, h = segregation(x, y, z)
            terms[i, j, 0] = x
            terms[i, j, 1] = a
            terms[i, j, 2] = y
            terms[i, j, 3] = h
            terms[i, j, 4] = b
            terms[i, j, 5] = z
    for i, row in enumerate(slots):
        for j in range(hi-lo):
            for g in range(3):
                post[i, j, g] = sampled[row, lo+j, g] + prior[lo+j, g]
            x, y, z = post[i, j]
            denominator = np.logaddexp(np.logaddexp(x, z), y)
            for g in range(3):
                post[i, j, g] -= denominator
    return terms, post


def one_source(log_likelihood, frequency) -> FamilyLaws:
    """Independent parental alleles at the supplied site ALT frequencies.

    log_likelihood[sample,site,dosage] must be finite after the observation
    error channel. Missing cells are all zeros. Keep this array unchanged.
    The sample's own likelihood is also the input to its slot posterior.
    """
    raw = readonly(log_likelihood, float)
    p = np.asarray(frequency)
    if (raw.ndim != 3 or raw.shape[2] != 3 or p.shape != (raw.shape[1],)
            or not math.isfinite(raw.min(initial=0.)) or not math.isfinite(raw.max(initial=0.))):
        raise ValueError("expected finite log likelihoods [sample, site, 3] and one frequency per site")
    with np.errstate(divide="ignore"):
        prior = np.log(independent_background(p))
    return FamilyLaws(raw, prior[None], raw, dosage=np.arange(3), config=prior, expand=_mendelian)


@njit(cache=True, nogil=True)
def _observed(raw, lo, hi):
    """Sample ID or -1 if no cell distinguishes any pair of dosages."""
    slots = np.full(len(raw)+1, -1, np.int64)
    for row in range(len(raw)):
        for site in range(lo, hi):
            a, b, c = raw[row, site]
            if a != b or b != c:
                slots[row] = row
                break
    return slots


@njit(cache=True, nogil=True)
def _sums(values, offsets):
    """Sum log terms by member range. Empty families have zero log evidence."""
    out = np.zeros((len(offsets)-1, values.shape[1], values.shape[2]))
    for f in range(len(out)):
        for row in range(offsets[f], offsets[f+1]):
            for i in range(values.shape[1]):
                for j in range(values.shape[2]):
                    out[f, i, j] += values[row, i, j]
    return out


@njit(inline="always")
def _marginal(terms):
    peak = -math.inf
    for x in terms:
        peak = max(peak, x)
    if peak == -math.inf:
        return peak
    total = 0.
    for x in terms:
        total += math.exp(x-peak)
    return peak + math.log(total)


@njit(cache=True, nogil=True)
def _integrate_classes(table):
    if table.shape[1] == 1:
        return table[:, 0].copy()
    out = np.empty(len(table))
    for i in range(len(table)):
        out[i] = _marginal(table[i])
    return out


@njit
def _scaled_rows(sums, inverse):
    """Normalize each distinct sibship once per marker. Last row is neutral.

    A removal uses the negative log likelihood of the removed row. The
    normalization for this factor must also be computed with its sign.
    Store each log scale after the packed probabilities.
    """
    rows, length, size = sums.shape
    count = rows * (2 if inverse else 1)
    factors = np.empty((count+1, length, size+1))
    factors[count, :, :size] = 1.
    factors[count, :, size] = 0.
    for i in range(count):
        source = sums[i % rows]
        sign = 1 if i < rows else -1
        for t in range(length):
            peak = -math.inf
            for k in range(size):
                peak = max(peak, sign * source[t, k])
            for k in range(size):
                factors[i, t, k] = math.exp(sign * source[t, k]-peak)
            factors[i, t, size] = peak
    return factors


@njit(inline="always")
def _message(first, change, laws, site, parent, scaled, out, n):
    """Combine scaled family factors before eliminating the private parent."""
    k = 0
    for g in range(n):
        for h in range(g, n):
            scaled[g, h] = scaled[h, g] = first[k]*change[k]
            k += 1
    for b in range(len(out)):
        law = laws[b if parent < 0 else parent, site]
        for g in range(n):
            total = 0.
            for h in range(n):
                total += scaled[g, h]*law[h]
            out[b, g] = total


@njit(inline="always")
def _changed(keys, base, second, parent):
    """A tile's private message depends on the signed change and private slot.

    Cache only the last key for each touched family. Half-sib links
    share that message on either side of the pair.
    """
    if keys[base, 0] == second and keys[base, 1] == parent:
        return False
    keys[base, 0] = second
    keys[base, 1] = parent
    return True


@njit
def _local_scale(left, right, sign, law, other, shared, index, linked, terms, row):
    """Evaluate a lost positive dot product at its own scale.

    A high-depth sampled parent or a pure source can exclude the entire
    dominant part of a family matrix. Then its shared scale can no longer
    represent this entry. Recenter on the attainable terms in each row.
    """
    for g in range(len(row)):
        for h in range(len(row)):
            k = index[g, h]
            terms[h] = left[k] + sign*right[k] + law[h]
        row[g] = shared[g] + _marginal(terms)
        if linked:
            for h in range(len(row)):
                terms[h] = right[index[g, h]] + other[h]
            row[g] += _marginal(terms)
    return _marginal(row)


# Losing even 1,000 minimum subnormals (10^3 terms for a half link)
# changes a sum above this boundary by less than 1e-21 in relative mass.
_MIN_MASS = np.finfo(np.float64).tiny * 2.**32


@njit(cache=True, nogil=True)
def _contract(sums, laws, index, query, classes, linked):
    # Give the compiler the static size of the ordinary diploid dot
    # products. Use the same matrix operations for all state spaces.
    if len(index) == 3 and classes == 1:
        return _reduce(sums, laws, index, query, 1, linked, 3)
    return _reduce(sums, laws, index, query, classes, linked, len(index))


@njit(inline="always")
def _reduce(sums, laws, index, query, classes, linked, states):
    """One family or two with a shared slot, under each fixed class assignment.

    The private message of an absent second family is one. Integrate a
    shared parent only after both private messages reach it. Keep classes
    through site reduction, even on a short support unit.
    """
    factors = _scaled_rows(sums, np.any(query[:, 2] < 0))
    probability = np.exp(laws)
    third = classes if linked else 1
    out = np.zeros((len(query), classes, classes, third))
    product = np.empty((classes, third, classes))
    terms = np.empty(states)
    row = np.empty(states)
    scratch = np.empty(states)
    scaled = np.empty((states, states))
    keys = np.full((len(sums), 2), -2, np.int64)
    messages = np.empty((len(sums), sums.shape[1], classes, states))
    for q in range(len(query)):
        base, other, sign, u, v = query[q]
        # An absent change multiplies by one, the final row.
        second = -1 if sign == 0 else other + (len(sums) if sign < 0 else 0)
        a_count = classes if u < 0 else 1
        b_count = classes if v < 0 else 1
        first_new = _changed(keys, base, second, v)
        other_new = linked and _changed(keys, other, -1, -1)
        product.fill(1.)
        shift = 0.
        for site in range(sums.shape[1]):
            if first_new:
                _message(factors[base, site], factors[second, site], probability, site,
                         v, scaled, messages[base, site, :b_count], states)
            scale = factors[base, site, -1] + factors[second, site, -1]
            if linked:
                if other_new:
                    _message(factors[other, site], factors[-1, site], probability, site,
                             -1, scaled, messages[other, site], states)
                scale += factors[other, site, -1]
            shift += scale
            for b in range(b_count):
                for c in range(third):
                    for g in range(states):
                        row[g] = messages[base, site, b, g]
                        if linked:
                            row[g] *= messages[other, site, c, g]
                    for a in range(a_count):
                        s = a if u < 0 else u
                        total = 0.
                        for g in range(states):
                            total += probability[s, site, g]*row[g]
                        # Every class pair shares the shift. Convert its
                        # running product to logs before losing precision.
                        previous = product[b, c, a]
                        mass = previous*total
                        if mass < _MIN_MASS:
                            if total < _MIN_MASS:
                                log_mass = _local_scale(sums[base, site], sums[other, site], sign,
                                                        laws[b if v < 0 else v, site], laws[c, site],
                                                        laws[s, site], index, linked, terms, scratch) - scale
                            else:
                                log_mass = math.log(total)
                            out[q, a, b, c] += math.log(previous) + log_mass
                            mass = 1.
                        product[b, c, a] = mass
        for b in range(b_count):
            for c in range(third):
                for a in range(a_count):
                    out[q, a, b, c] += shift + math.log(product[b, c, a])
    return out


def _compact(indices, size, start=0):
    """Dense, sorted IDs in linear work per tile. Preserve the absent slot -1.

    Clearing a roster-sized lookup at every pair tile adds an extra
    sample axis. Radix order only the requested rows, including repeats.
    """
    flat = indices.ravel()
    if not len(flat):
        return flat
    order = integer_order(flat)
    ids = flat[order]
    if ids[0] < -1 or ids[-1] >= size:
        raise IndexError("invalid family or sample index")
    first = ids >= 0
    first[1:] &= ids[1:] != ids[:-1]
    flat[order] = np.where(ids < 0, -1, first.cumsum() + start - 1)
    indices[:] = flat.reshape(indices.shape)
    return ids[first]


def _index(h):
    """Both parental orders have the same child emission."""
    index = np.empty((h, h), np.int64)
    i, j = np.triu_indices(h)
    index[i, j] = index[j, i] = np.arange(len(i))
    return index


def _composition(laws, members, offsets, slots, query, unit, table, linked):
    """A block's ancestry is one more contraction with type-valued states.

    Marginalize likelihoods over uncertain transmitted types. A shared
    parent has a single type across both families, even if sampled.
    """
    held = _sums(np.ascontiguousarray(laws.composition[members, unit]), offsets)
    n = held.shape[-1]
    i, j = np.triu_indices(n)
    packed = np.ascontiguousarray(held[:, i, j])[:, None]
    with np.errstate(divide="ignore"):
        weights = np.concatenate((np.log(laws.latent_type), laws.log_sampled_type[slots]))
    table += _contract(packed, weights[:, None], _index(n), query, len(laws.latent), linked)


# Split transient member and slot tables into site tiles. This target affects
# residency and dispatch only. Widening a tile leaves the class prior intact.
_TILE_BYTES = 32 << 20
# A worker can retain its last transient allocation between offers.
# Split contractions at the same byte grain as the class tables.
_CLASS_BYTES = 2 << 20
# Use a tile's worth of double contributions as the scheduling grain.
# On the dense control, finer jobs spent much of the fit admitting
# and reducing small slabs. The byte cap above still limits each slab.
_CONTRACTION_WORK = _TILE_BYTES // 8


def site_bytes(members, rows, slots, states, classes):
    """Bound one contraction column, including both signs for removals.

    Child and sampled-slot gathers are released before pair factors
    are made. Their log sums and normalized laws remain live.
    """
    packed = states*(states+1)//2
    gather = members*packed + slots*states
    factors = (2*rows+1)*(packed+1) + (classes+slots)*states
    factors += rows*(classes*states + 2)  # Private messages and change identifiers.
    return 8*(rows*packed + (classes+slots)*states + max(gather, factors))


class FamilyModel:
    """Batched family evidence for one mutable partition and fixed input.

    Rows [0,n) are immutable single samples and n+f denotes family f.
    set_family takes unshifted f. Score candidates together to
    expand each touched family just once per tile, including rejected moves.
    Each batch costs O((touched members + candidates) * selected sites)
    for fixed source and class counts. No sample-pair site table persists.

    ranges contains half-open site ranges for support units 1..U. Unit 0
    uses the entire fitted axis. map_jobs supplies ordered results from
    budgeted workers with a scratch reservation in bytes per worker.
    cache_bytes retains a prefix of the immutable child and slot terms,
    saving repeated expansion in later batches. Mutable family sums are
    always local to one tile of the current partition.
    """

    def __init__(self, laws: FamilyLaws, ranges=(), *, map_jobs=None, cache_bytes=0):
        self.laws = laws
        self.samples, self.sites = laws.child.shape[:2]
        self.ranges = ((0, self.sites), *ranges)
        self.map_jobs = map_jobs
        self._rows = [(s,) for s in range(self.samples)] + [dict() for _ in range(self.samples)]
        self._posterior = {}
        self._pair = _index(laws.latent.shape[2])
        self._available = {}
        states = len(self._pair)
        packed = states*(states+1)//2
        per_site = 8*self.samples*(packed+states)
        saved = min(self.sites, cache_bytes//per_site) if per_site else 0
        self._child = np.empty((self.samples, saved, packed))
        self._slot = np.empty((self.samples, saved, states))
        if saved:
            ids = np.arange(self.samples)
            width = min(saved, max(1, _TILE_BYTES//per_site))

            def fill(lo):
                hi = min(saved, lo+width)
                return laws.expand(laws.child, laws.sampled, laws.config, lo, hi, ids, ids)

            starts = range(0, saved, width)
            for lo, (child, post) in zip(starts, self._map(fill, starts, width*per_site + 8192), strict=True):
                hi = lo + child.shape[1]
                self._child[:, lo:hi] = child
                self._slot[:, lo:hi] = post
                del child, post

    def _map(self, fn, items, scratch):
        return map(fn, items) if self.map_jobs is None else self.map_jobs(fn, items, scratch=scratch)

    def _expand(self, lo, hi, members, slots):
        if hi <= self._child.shape[1]:
            return self._child[members, lo:hi], self._slot[slots, lo:hi]
        laws = self.laws
        return laws.expand(laws.child, laws.sampled, laws.config, lo, hi, members, slots)

    def _slot_ids(self, slots, unit=0):
        """A slot with no evidence in this span supplies exactly the latent law.

        A mixture over local states at every site independently would lose
        whole-span class dependence and manufacture a named-slot gain.
        """
        if unit not in self._available:
            lo, hi = self.ranges[unit]
            self._available[unit] = _observed(self.laws.child, lo, hi)
        ids = np.asarray(slots, dtype=np.int64)
        if np.any((ids < -1) | (ids >= self.samples)):
            raise IndexError("invalid sampled slot index")
        return self._available[unit][ids]

    def _invalidate(self, f):
        # At most the fitted slots and their both-latent comparison per row.
        for latent in (False, True):
            self._posterior.pop((self.samples + f, latent), None)

    def set_family(self, f, members):
        """Replace family f with the supplied sample IDs, or () to clear it."""
        self._rows[self.samples + f] = dict.fromkeys(members)
        self._invalidate(f)

    def _table(self, base, change, sign, slots, unit, linked=False):
        parents = self._slot_ids(slots, unit)
        arrays = np.broadcast_arrays(base, change, sign, parents[..., 0], parents[..., 1])
        shape = arrays[0].shape
        query = np.column_stack([v.ravel() for v in arrays]).astype(np.int64, copy=False)
        absent = query[:, 1] < 0
        query[absent, 1] = query[absent, 0]
        query[absent, 2] = 0
        if np.any(query[:, 0] < 0) or linked and np.any(absent):
            raise IndexError("a family comparison needs a row for each sibship")

        laws = self.laws
        classes, _, states = laws.latent.shape
        rows = _compact(query[:, :2], 2*self.samples)
        slots = _compact(query[:, 3:], self.samples, classes)
        groups = [self._rows[i] for i in rows]
        offsets = np.empty(len(rows)+1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(np.fromiter(map(len, groups), np.int64), out=offsets[1:])
        members = np.fromiter(chain.from_iterable(groups), np.int64, count=offsets[-1])

        # Equal class mass once per latent parent. A named slot has one law.
        table = np.zeros((len(query), classes, classes, classes if linked else 1))
        named = query[:, 3:] >= 0
        table[named[:, 0], 1:] = -np.inf
        table[named[:, 1], :, 1:] = -np.inf
        table -= (2 + int(linked) - named.sum(axis=1))[:, None, None, None]*math.log(classes)
        if laws.composition is not None:
            _composition(laws, members, offsets, slots, query, unit, table, linked)

        lo, hi = self.ranges[unit]
        if not len(query) or lo == hi:
            return table, shape
        per_site = site_bytes(len(members), len(rows), len(slots), states, classes)
        width = min(hi-lo, max(1, _CLASS_BYTES//per_site))
        if self.map_jobs is not None:
            # A full wave gives the complete team independent sums.
            # Avoid tiny jobs on short spans and thousands of submissions
            # for the same large query table. Tile bytes still bound RAM.
            lanes = getattr(self.map_jobs, "workers", hi-lo)
            grain = _CONTRACTION_WORK // (len(query)*states*states*classes)
            width = min(width, max(grain, (hi-lo+lanes-1)//lanes))
        scratch = per_site*width + table.nbytes + 8192

        def evaluate(first):
            stop = min(hi, first+width)
            child, post = self._expand(first, stop, members, slots)
            sums = _sums(child, offsets)
            local = np.concatenate((laws.latent[:, first:stop], post))
            del child, post
            return _contract(sums, local, self._pair, query, classes, linked)

        starts = range(lo, hi, width)
        # Merge in site order. No candidate, class or slot changes during a batch.
        for partial in self._map(evaluate, starts, scratch):
            table += partial
            del partial
        return table, shape

    def _score(self, *args, **kwargs):
        table, shape = self._table(*args, **kwargs)
        # Reduce only the class axis, including for an empty proposal batch.
        flat = table.reshape(len(table), math.prod(table.shape[1:]))
        result = _integrate_classes(flat).reshape(shape)
        return result if shape else float(result)

    def score(self, base, change=-1, sign=1, slots=(-1, -1), unit=0):
        """Log likelihood of one sibship, broadcasting rows and slot pairs.

        Optionally add or remove a sample or family row. The calling search
        supplies disjoint additions or contained removals. A sampled slot
        uses a sample ID and a latent slot uses -1.
        """
        return self._score(base, change, sign, slots, unit)

    def half(self, base, other, unit=0, *, shared=-1):
        """Log likelihood of two sibships sharing one parent. Others are latent."""
        parents = np.asarray(shared)
        slots = np.stack((parents, np.full_like(parents, -1)), axis=-1)
        return self._score(base, other, 0, slots, unit, linked=True)

    def class_probabilities(self, row, slots=(-1, -1)):
        """Ordered class probabilities. Observed sampled axes have length 1.

        When both slots are latent, the two off-diagonal orders describe
        the same unordered pair and their masses must be added for reporting.
        """
        return np.exp(self._class_logs(row, slots))

    def _class_logs(self, row, slots):
        pair = tuple(self._slot_ids(slots))
        key = (row, pair == (-1, -1))
        stored = self._posterior.get(key)
        if stored is None or stored[0] != pair:
            n = len(self.laws.latent)
            a, b = (n if slot < 0 else 1 for slot in pair)
            # A single possible class pair needs no chromosome pass.
            if a*b == 1:
                probability = np.zeros((1, 1))
            else:
                weights = self._table(row, -1, 0, pair, 0)[0][0, :a, :b, 0]
                probability = weights-logsumexp(weights)
            probability.flags.writeable = False
            self._posterior[key] = pair, probability
        return self._posterior[key][1]

    def transmission_classes(self, row, slots):
        """Choose one consistent order for each exchangeable parental pair.

        Order by expected source fraction, a global convention. Exchanging
        source labels reverses both axes together. Keep both orders for
        classes with no identifiable orientation. The rate model mixes
        distinct class hypotheses locally after this alignment.
        """
        logs = self._class_logs(row, slots)
        if min(logs.shape) == 1:
            return logs
        axis = self.laws.role_axis
        i, j = np.nonzero(axis[:, None] < axis)
        joint = logs.copy()
        joint[i, j] = np.logaddexp(logs[i, j], logs[j, i])
        joint[j, i] = -np.inf
        return joint

    def slot_law(self, row, slots, lo, hi):
        """Joint parental log dosage probabilities [hi-lo,3,3] for the rate fit.

        Use the fitted class distribution, never a product of its marginals.
        It includes the children's genome-wide composition and state evidence.
        This input precedes applying the other siblings' local emissions.
        """
        laws = self.laws
        slots = self._slot_ids(slots)
        named = np.array([s for s in slots if s >= 0], dtype=np.int64)
        _, posterior = self._expand(lo, hi, np.empty(0, np.int64), named)
        weights = self.transmission_classes(row, slots)
        sampled = iter(posterior)
        # Preserve unlikely parental dosages through the sibling update.
        # A deep dropout can put the correct dosage below exp(-745).
        def parent(slot):
            logs = laws.latent[:, lo:hi] if slot < 0 else next(sampled)[None]
            return np.stack([np.logaddexp.reduce(logs[..., laws.dosage == g], axis=-1)
                             for g in range(3)], axis=-1)

        left, right = map(parent, slots)
        joint = np.logaddexp.reduce(left[:, None] + weights[:, :, None, None], axis=0)
        return np.logaddexp.reduce(joint[..., None] + right[:, :, None, :], axis=0)
