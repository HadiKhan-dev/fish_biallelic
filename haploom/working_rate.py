"""Early fallback rate from conditional inheritance of full siblings.

This is a single scalar in cM/Mb. The final family map is a separate fit.
"""

import math
from dataclasses import dataclass, replace
from functools import cache, partial
from itertools import compress, groupby, product
from threading import Lock

import numpy as np
from numba import njit
from scipy.special import expit, gammainc, logsumexp, ndtri, roots_legendre, softmax
from scipy.stats import t

from ._arrays import integer_order, readonly
from .family_axis import support_units
from .family_model import _TILE_BYTES, segregation
from .genetic_map import GeneticMap
from .kinship import profile_key


@dataclass(frozen=True)
class FamilyRate:
    """One sibling group, including groups lacking usable linkage."""

    family: int
    members: int
    sampled_slots: int
    pairs: int
    sites_per_pair: float
    estimate_cm_per_mb: float | None
    inconsistency_nats: float | None
    weight: float
    status: str


@dataclass(frozen=True)
class WorkingRate:
    """Rates in cM/Mb. None means a diagnostic is unavailable.

    The approximate 95% interval envelopes the conditional common-rate
    profile on the tested range. The gate tests only that interval's
    width. Meioses counts twice the membership of groups labelled used,
    even when only one parental transmission carries detectable evidence.
    Only the working rate sets distances.
    """

    estimate_cm_per_mb: float | None
    interval_cm_per_mb: tuple[float | None, float | None]
    effective_families: float
    effective_units: float
    meioses: int
    determined_sites: float
    error_rate: float | None
    artefact_fraction: float | None
    artefact_persistence_bp: float
    families: tuple[FamilyRate, ...]
    contigs: tuple[str, ...]
    per_chromosome_cm_per_mb: tuple[float | None, ...]
    map_free_contigs: tuple[str, ...]
    gate_passed: bool
    gate_reason: str
    supplied_rate_cm_per_mb: float
    rate_estimate: str
    weight: float
    decision: str
    decision_reason: str
    working_rate_cm_per_mb: float
    warning: str

    @property
    def adopted_rate(self):
        """An unchanged map needs no reprojection. Zero is a valid new rate."""
        return None if self.decision == "kept" else self.working_rate_cm_per_mb

    def working_map(self, genetic_map: GeneticMap) -> GeneticMap:
        """Share the unchanged knots. Project uncovered bp at the chosen rate."""
        return replace(genetic_map, _fallback_cm_per_mb=self.working_rate_cm_per_mb)


@njit(cache=True, nogil=True)
def _contrasts(likelihood, members, offset, prior):
    """Store six unordered parental predictions and the ordered log prior.

    Subtracting two children's terms from each sum leaves the law from
    all remaining siblings, in constant work and without dividing odds.
    """
    terms = np.empty((len(members), len(prior), 6))
    # Columns 0:6 sum member log predictions, 6:15 and 15:21 are the
    # ordered and unordered log priors, respectively.
    post = np.zeros((len(prior), 21))
    for s in range(len(prior)):
        for g in range(9):
            post[s, 6+g] = prior[s, g//3, g%3]
        for j, g in enumerate((0, 1, 2, 4, 5, 8)):
            u, v = g//3, g%3
            post[s, 15+j] = prior[s,u,v] if u == v else np.logaddexp(prior[s,u,v], prior[s,v,u])
        for k, row in enumerate(members):
            x, y, z = likelihood[row, offset+s]
            a, b, h = segregation(x, y, z)
            for j, term in enumerate((x, a, y, h, b, z)):
                terms[k, s, j] = term
                post[s, j] += term
    return terms, post


@njit(inline="always")
def _sharing(left, right, site, unresolved, other):
    """Marginalize the two siblings' four sharing states in log space.

    One heterozygous parent transmits equal or opposite alleles. Two
    heterozygotes give equal dosages, adjacent dosages, or complementary
    dosages. Include both orders of the two parents. Subtracting signed
    moments here can round a very small, finite probability to zero
    before a fractional power brings it back near one.
    """
    if left[0] == left[2] == left[5] or right[0] == right[2] == right[5]:
        return 0., 0., 0.
    prior = site[6:15]
    peak = peak_prior = -np.inf
    for k in range(6):
        u = site[k] - (left[k]+right[k])
        other[k] = u
        peak = max(peak, u)
        peak_prior = max(peak_prior, u+site[15+k])
    # Compare the parental distribution from the remaining siblings
    # alone to the one using the fitted parent prior as well.
    children = informed = overlap = 0.
    for k in range(6):
        x = math.exp(other[k]-peak)
        y = math.exp(other[k]+site[15+k]-peak_prior)
        children += x
        informed += y
        if k == 1 or k == 3 or k == 4:
            overlap += x*y
    power = (1.-unresolved) + unresolved*overlap/(children*informed)

    x, y, z = left[0], left[2], left[5]
    i, j, k = right[0], right[2], right[5]
    log2 = math.log(2.)
    # All contributions are sums of positive probabilities. No parent
    # heterozygous, first only, second only, or both.
    fixed = np.logaddexp(np.logaddexp(other[0]+prior[0]+x+i, other[5]+prior[8]+z+k),
                         other[2]+site[17]+y+j)
    same0 = other[1]+np.logaddexp(x+i, y+j)-log2
    same2 = other[4]+np.logaddexp(y+j, z+k)-log2
    diff0 = other[1]+np.logaddexp(x+j, y+i)-log2
    diff2 = other[4]+np.logaddexp(z+j, y+k)-log2
    a0 = np.logaddexp(same0+prior[3], same2+prior[5])
    a1 = np.logaddexp(diff0+prior[3], diff2+prior[5])
    b0 = np.logaddexp(same0+prior[1], same2+prior[7])
    b1 = np.logaddexp(diff0+prior[1], diff2+prior[7])
    both = other[3]+prior[4]-2.*log2
    middle = y+j+log2
    equal = both + np.logaddexp(np.logaddexp(x+i, z+k), middle)
    single = both + np.logaddexp(np.logaddexp(x, z)+j, y+np.logaddexp(i, k))
    opposite = both + np.logaddexp(np.logaddexp(x+k, z+i), middle)

    p = np.logaddexp(np.logaddexp(fixed, equal), np.logaddexp(a0, b0))
    q = np.logaddexp(np.logaddexp(fixed, single), np.logaddexp(a0, b1))
    r = np.logaddexp(np.logaddexp(fixed, single), np.logaddexp(a1, b0))
    s = np.logaddexp(np.logaddexp(fixed, opposite), np.logaddexp(a1, b1))
    top = max(p, q, r, s)
    p, q = math.exp((p-top)*power), math.exp((q-top)*power)
    r, s = math.exp((r-top)*power), math.exp((s-top)*power)
    total = p+q+r+s
    return ((p+q)-(r+s))/total, ((p+r)-(q+s))/total, ((p+s)-(q+r))/total


@njit(inline="always")
def _transmit(a, b, c, d, same, one, both):
    """Transition for two independent signs with the same switch law."""
    bc = one*(b+c)
    ad = one*(a+d)
    return (same*a + both*d + bc, same*b + both*c + ad,
            same*c + both*b + ad, same*d + both*a + bc)


@njit(inline="always")
def _damage(clean, tract, enter, leave):
    return (1.-enter)*clean + leave*tract, enter*clean + (1.-leave)*tract


# Incomplete pair average. Earlier 32-partner trials lost power with
# latent parents. Keep a mean of 64 and spread the first additions
# around the full graph to bound the largest individual degree at 73.
_PARTNERS = 64


@njit(inline="always")
def _siblings(rank, size):
    """Every edge once. Adding a weaker child preserves all earlier pairs.

    Take the complete graph on the first 65, visiting its cyclic
    diagonals. At even sizes just half the antipodal diagonal is needed.
    Each later child takes 32 predecessors. If fewer than 32 children
    have joined since the complete graph, allocate the remaining edges
    round-robin over its vertices, continuing at the last unused slot.
    """
    half = _PARTNERS//2
    core = min(size, _PARTNERS+1)
    if rank < core*half:
        i = rank % core
        return i, (i + 1 + rank//core) % core
    j, offset = divmod(rank, half)
    i = j-1-offset
    if i < core:
        k = j-core
        # sum(half-t for t in range(k)) slots already used.
        i = (k*(core-k)//2 + offset-k) % core
    return i, j


def _pairs(n):
    return n * min(n-1, _PARTNERS) // 2


def _members(rows, raw, flip, axis=slice(None)):
    """Keep all siblings with dosage evidence on the fitted chromosomes.

    A neutral likelihood contributes no parent term and cannot occupy
    a sampled partner slot. Above the degree limit, put readable siblings
    near one another. Once the product of the common likelihood fractions
    is below machine precision the content shuffle alone orders the ties.
    """
    rows = np.asarray([i for i in rows if np.any(np.ptp(raw[i, axis], axis=1) > 0.)], np.int64)
    if len(rows)-1 <= _PARTNERS:
        return rows
    from hashlib import blake2b

    copies = {}
    orientation = None if flip is None else flip[axis]
    tags = np.empty((len(rows), 4), np.uint64)
    strength = np.empty(len(rows))
    limit = -math.log(np.finfo(float).eps)
    for j, row in enumerate(rows):
        amount, key, direct = profile_key(raw[row, axis], orientation)
        strength[j] = min(amount, limit)
        occurrence = copies.get((key, direct), 0)
        copies[key, direct] = occurrence+1
        if occurrence:
            key = blake2b(key + occurrence.to_bytes(8, "little"), digest_size=16).digest()
        tags[j] = np.frombuffer(key+direct, ">u8")
    # Nonnegative IEEE-754 values have the same unsigned bit ordering.
    return rows[integer_order(~strength.view(np.uint64), *tags.T)]


@njit(cache=True, nogil=True, fastmath={"contract"})
def _pair_scores(coeff, post, delta, units, rates, nuisance, first, stop, directions, unresolved):
    """Score whole-contig chains in parallel lanes over nuisance settings.

    Each homologue sign compares two independent gametes, hence persistence
    exp(-4d) for genetic distance d. Inheritance continues through tracts.
    Eight nonnegative masses preserve even very unlikely states. In the
    signed-moment basis, cancellation can lose a later plausible state.
    """
    m, width = len(post), len(nuisance)
    trust = 1.-nuisance[:, 0]
    occupancy = nuisance[:, 1].copy()
    table = np.zeros((units[-1]+1, width, len(rates)))
    contrast = np.empty((m, 3))
    distances = np.empty(m)
    positions = np.empty(m, np.int64)
    persistence = np.empty(m)
    flips = np.empty(m)
    good = np.empty((4, width))
    bad = np.empty_like(good)
    scale = np.empty_like(good)
    previous = np.empty(width)
    omitted = np.empty(6)
    support = slot_a = slot_b = joint = 0.
    for pair in range(first, stop):
        i, j = _siblings(pair, len(coeff))
        n = 0
        gap = 0.
        for s in range(m):
            left = coeff[i, s]
            right = coeff[j, s]
            gap += delta[s]
            a, b, h = _sharing(left, right, post[s], unresolved, omitted)
            # A neutral marker composes the two transition semigroups.
            if a == 0. and b == 0. and h == 0.:
                continue
            contrast[n, 0] = a
            contrast[n, 1] = b
            contrast[n, 2] = h
            positions[n] = units[s]
            distances[n] = gap
            persistence[n] = math.exp(-gap/_TRACT_BP)
            gap = 0.
            n += 1
            # Contrast variance relative to one perfectly resolved sign.
            support += a*a + b*b + h*h
            # Attribute only the excess strength at each marker to a
            # specific slot. Equal-strength and joint terms stay together.
            slot_a += max(a*a - b*b, 0.)
            slot_b += max(b*b - a*a, 0.)
            joint += 2.*min(a*a, b*b) + h*h
        if n < 2:
            continue
        distances[0] = 0.
        persistence[0] = 1.
        for r, rate in enumerate(rates):
            for s in range(n):
                flips[s] = -.5*math.expm1(-4.e-8*rate*distances[s])
            for direction in range(directions):
                for k in range(width):
                    previous[k] = 0.
                    for d in range(4):
                        good[d, k] = .25*(1.-occupancy[k])
                        bad[d, k] = .25*occupancy[k]
                        scale[d, k] = -math.log(4.)
                for step in range(n):
                    s = step if direction == 0 else n-1-step
                    boundary = step == n-1
                    next_gap = 0 if boundary else s+1-direction
                    f = flips[next_gap]
                    same, one, both = (1.-f)**2, f*(1.-f), f*f
                    refresh = 1.-persistence[next_gap]
                    a, b, h = contrast[s]
                    for k in range(width):
                        reliable = trust[k]
                        clean = _transmit(
                            good[0, k]*(1.+reliable*(a+b+h)), good[1, k]*(1.+reliable*(a-b-h)),
                            good[2, k]*(1.+reliable*(-a+b-h)), good[3, k]*(1.+reliable*(-a-b+h)),
                            same, one, both)
                        tract = _transmit(bad[0, k], bad[1, k], bad[2, k], bad[3, k], same, one, both)
                        enter = refresh*occupancy[k]
                        leave = refresh*(1.-occupancy[k])
                        # Fixed sign indices allow vectorization across nuisance settings.
                        good[0, k], bad[0, k] = _damage(clean[0], tract[0], enter, leave)
                        good[1, k], bad[1, k] = _damage(clean[1], tract[1], enter, leave)
                        good[2, k], bad[2, k] = _damage(clean[2], tract[2], enter, leave)
                        good[3, k], bad[3, k] = _damage(clean[3], tract[3], enter, leave)

                    # Each likelihood ratio lies in [1e-6, 4]. Over 32
                    # sites products stay in [1e-192, 2e19]. The transition
                    # preserves mass, even across a unit boundary.
                    if not boundary and positions[s] == positions[s+1-2*direction] and (step+1)%32:
                        continue
                    for k in range(width):
                        if rate == 0.:
                            # Disconnected signs need independent log scales.
                            # A temporarily negligible sign can win later.
                            for d in range(4):
                                mass = good[d, k]+bad[d, k]
                                scale[d, k] += math.log(4.*mass)
                                good[d, k] *= .25/mass
                                bad[d, k] *= .25/mass
                            total = np.logaddexp(np.logaddexp(scale[0, k], scale[1, k]),
                                                 np.logaddexp(scale[2, k], scale[3, k]))
                            increment = total-previous[k]
                            previous[k] = total
                        else:
                            mass = 0.
                            for d in range(4):
                                mass += good[d, k]+bad[d, k]
                            increment = math.log(mass)
                            inv = 1./mass
                            for d in range(4):
                                good[d, k] *= inv
                                bad[d, k] *= inv
                        table[positions[s], k, r] += increment
    return table / directions, np.array([support, slot_a, slot_b, joint])


# Biological scale and uncertainty in nuisance settings. A continuous
# Markov chain forgets its damage state over 200 kb. Isolated redraws
# range from near-clean to one site in five. The tract occupancy is
# integrated on (0,1) under Beta(.5,.5) via eight equal-mass midpoints.
# Restricting occupancy to 40% on 59% damaged pairs raised 5 to 40 cM/Mb.
# All eight and sixteen node forced-rate optima agreed (see REC17 study).
_TRACT_BP = 200_000.
_OCCUPANCY = np.sin((np.arange(8)+.5)*np.pi/16.)**2
# Prior probability .9 that calibrated observations need no appreciable
# extra redraw. A one-per-million residual makes the clean component
# well-defined even for contradictory nearly exact calls. Omitting it
# forces damage onto clean assays, lowering a true 5 to 4.68 at 6×.
_DAMAGE = [(e, p) for p in _OCCUPANCY for e in (.001, .05, .2)]
_NUISANCE = np.array([*_DAMAGE, (1.e-6, 0.)])
_LOG_PRIOR = np.log([.1/len(_DAMAGE)]*len(_DAMAGE) + [.9])

# Include zero separately. Cover a thousandfold positive range in third
# octaves, refining the optimum with a local quadratic in log rate.
_RATES = np.r_[0., 5.*np.exp2(np.arange(-18, 13)/3.)]
_LOG_GRID = np.full(len(_RATES), -math.log(len(_RATES)))
# Batch complete chains by marker × rate × nuisance evaluations.
# At six million terms a pair spans the entire rate grid for up to 7,500
# markers. This amortizes repeated pair contrasts and controller admission.
_GRAIN = 6_000_000


# Bound the transport and temporary results of a packet of short chains.
_PACK = 512 << 10


class _Projection:
    """An ordered family law, shared only by contiguous marker slices.

    The owner schedules slices. Their first worker constructs the parent
    law and sibling terms once, even when the pair or rate grid spans
    several jobs. Neither projection propagates an inheritance state.
    """
    def __init__(self, raw, rows, law, family, first, last):
        self.raw, self.rows, self.law = raw, rows, law
        self.family, self.first, self.last = family, first, last
        self.ready, self.data = Lock(), None

    def slice(self, start, length):
        with self.ready:
            if self.data is None:
                prior = self.law(self.family, self.first, self.last)
                self.data = _contrasts(self.raw, self.rows, self.first, np.ascontiguousarray(prior, dtype=float))
            coeff, post = self.data
        i = start-self.first
        return np.ascontiguousarray(coeff[:, i:i+length]), post[i:i+length]


def _chains(raw, groups, regions, slot_law, by_contig):
    """Batch only the parent projections. Reset both chains at every contig."""
    families = [(i, item) for i, item in enumerate(groups.items()) if len(item[1]) >= 2]
    # Per member, 48 bytes of sibling evidence and at most half a
    # 21-double family vector. Bound a shared slab and a worker's
    # in-progress parent projection, even with one small sibship.
    n = len(raw)
    width = min(_PACK//2048, _TILE_BYTES//(144*n))
    spans = []
    start = 0
    for i, (_, lo, hi, _) in enumerate(regions):
        if i == start or lo != regions[i-1][2] or hi-regions[start][1] > width:
            start = i
            spans.append([])
        spans[-1].append(regions[i])
    axes = [(c, lo, delta, part[0][1], part[-1][2])
            for part in spans for c, lo, _, delta in part]
    work = (((family, region) for region in axes for family in families)
            if by_contig else product(families, axes))
    active = {}
    for (index, (f, rows)), (c, lo, delta, first, last) in work:
        if lo == first:
            active[f] = _Projection(raw, rows, slot_law, f, first, last)
        yield index, c, lo, delta, _pairs(len(rows)), active[f]
        if lo + len(delta) == last:
            del active[f]


def _dispatch(items, evaluate, map_jobs, scratch):
    """Amortize admission and thread wakeups over short independent chains."""
    def packets():
        batch = []
        spent = work = 0
        for cost, size, key, projection, lo, args in items:
            delta = args[0]
            # Queue entries are charged by this chain's own projected
            # marker count. A partial slab at either end has shared space.
            size += 2048 + len(delta)*(256 + 48*len(projection.rows))
            if batch and (spent+size > _PACK or work+cost > _GRAIN):
                yield batch
                batch = []
                spent = work = 0
            batch.append((key, projection, lo, args))
            spent += size
            work += cost
        if batch:
            yield batch

    def apply(batch):
        return [evaluate(key, projection.slice(lo, len(args[0])), args)
                for key, projection, lo, args in batch]

    results = (map(apply, packets()) if map_jobs is None else
               map_jobs(apply, packets(), scratch=scratch))
    for result in results:
        yield from result


def _tiles(raw, groups, regions, rates, unit, slot_law, by_contig):
    for index, c, lo, delta, pairs, projection in _chains(raw, groups, regions, slot_law, by_contig):
        hi = lo+len(delta)
        start = unit[lo]
        local = unit[lo:hi] - start
        capacity = max(1, _GRAIN//len(delta))
        width = min(capacity, len(_NUISANCE))
        stride = min(len(rates), max(1, capacity//width))
        chunk = max(1, capacity//(width*stride))
        for k in range(0, len(_NUISANCE), width):
            nuisance = _NUISANCE[k:k+width]
            for r in range(0, len(rates), stride):
                grid = rates[r:r+stride]
                cells = len(grid)*len(nuisance)
                for i in range(0, pairs, chunk):
                    stop = min(i+chunk, pairs)
                    args = delta, local, grid, nuisance, i, stop
                    key = index, c, start, k, r
                    yield cells*(stop-i)*len(delta), 8*cells*(local[-1]+1), key, projection, lo, args


def _tile_cells(samples, markers):
    """Charge a complete chain to its own consecutive jobs.

    Small sibships fit in (degree+1) rows. Above that the mean
    cost is degree/2 distinct pairs per member. Even the lightest pass,
    exposure, assigns at most max(m, grain / nuisance) pair-sites
    per job. A whole chain therefore fits the sum of its job claims.
    """
    work = max(markers, _GRAIN // len(_NUISANCE))
    cells = max((_PARTNERS+1)*markers, (2*work + _PARTNERS-1)//_PARTNERS)
    return min(samples*markers, cells)


def rate_shared(samples, markers, total=None):
    """The two ends of the ordered window may contain partial chains.

    The contrast array stays shared until the last tile drains. Reserve
    the remaining bytes of at most two such arrays, independent of P.
    """
    # Each end may instead be a partial multi-chromosome slab.
    slab = _TILE_BYTES if total is None else min(_TILE_BYTES, 144*samples*total)
    if total == markers:
        slab = 0
    # Other chromosomes in a diagnostic batch share at most one tile.
    grid = _TILE_BYTES if total is None else min(_TILE_BYTES, _grid_bytes(samples)*(total-markers))
    # Peak bracket per sampled pair for one sibship, participation
    # weights, and a local and global two-row marker accumulator.
    opportunity = 8*(_pairs(samples) + 4*samples) + 32*(markers if total is None else total)
    return opportunity + grid + 2*max(slab, 80*(samples*markers - _tile_cells(samples, markers)))


def _grid_bytes(samples):
    # Every independent family consumes at least two samples.
    return (samples//2)*len(_NUISANCE)*len(_RATES)*8


def rate_scratch(samples, markers, unit_rates):
    """Per-slot contrasts, projection and two tables, beside rate_shared."""
    return int(80*_tile_cells(samples, markers) + 2048*markers +
               32*unit_rates*len(_NUISANCE) + 8192 + 2*_PACK)


def _tables(raw, groups, regions, rates, slot_law, map_jobs, unresolved, unit=None):
    """Profile grid, or symmetric increments on material units at a local stencil.

    A selected unit receives half of each directional log prediction. Sum
    in fixed pair order as each tile arrives. No table per pair is retained.
    """
    directions = 1 if unit is None else 2
    if unit is None:
        # One implicit unit. Materialize only each chromosome slice in _tiles.
        unit = np.broadcast_to(np.int64(0), raw.shape[1])
    if not groups or not regions:
        return
    m = max(len(delta) for _, _, _, delta in regions)
    n = max(map(len, groups.values()))
    max_units = max(unit[hi-1]-unit[lo]+1 for _, lo, hi, _ in regions)
    scratch = rate_scratch(n, m, max_units*len(rates))

    def evaluate(key, terms, args):
        result, sites = _pair_scores(*terms, *args, directions, unresolved)
        return key, result, sites

    jobs = _tiles(raw, groups, regions, rates, unit, slot_law, by_contig=directions == 1)
    results = _dispatch(jobs, evaluate, map_jobs, scratch)
    previous = total = support = None
    for (f, c, start, k, r), tile, sites in results:
        if previous != (f, c, start):
            if previous is not None:
                yield (*previous, total, support)
            total = np.zeros((len(tile), len(_NUISANCE), len(rates)))
            support = np.zeros(4)
            previous = f, c, start
        total[:, k:k+tile.shape[1], r:r+tile.shape[2]] += tile
        if k == 0 and r == 0:
            support += sites
    if previous is not None:
        yield (*previous, total, support)


@njit(cache=True, nogil=True)
def _integrate(values, log_weights):
    """Log-integrate the middle axis without two simultaneous grid copies."""
    n, width, rates = values.shape
    result = np.empty((n, rates))
    for f in range(n):
        for r in range(rates):
            peak = -math.inf
            for k in range(width):
                peak = max(peak, values[f, k, r] + log_weights[k])
            if peak == -math.inf:
                result[f, r] = peak
                continue
            mass = 0.
            for k in range(width):
                mass += math.exp(values[f, k, r] + log_weights[k] - peak)
            result[f, r] = peak + math.log(mass)
    return result


def _marginal(table):
    # One or many family profiles, including a one-point refinement.
    grid = np.ascontiguousarray(table).reshape((-1, len(_NUISANCE), table.shape[-1]))
    return _integrate(grid, _LOG_PRIOR).reshape(table.shape[:-2] + table.shape[-1:])


# Numerical support in log-likelihood ratios. In particular two sites
# informing disjoint parental signs have exactly zero linkage under every
# rate, yet filtering and marginalizing can leave either sign of roundoff.
# sqrt(eps) nats corresponds to only 1.5e-8 relative odds.
_RESOLUTION = math.sqrt(np.finfo(float).eps)


def _profile(table, alternative):
    """Mix family explanations independently conditional on a shared assay nuisance."""
    floor = np.logaddexp(0., alternative).sum(axis=0)
    together = np.logaddexp(table, alternative[:, :, None]).sum(axis=0)
    return _marginal(together)-logsumexp(_LOG_PRIOR+floor)


def _assay(value, alternative):
    return softmax(_LOG_PRIOR + np.logaddexp(value, alternative).sum(axis=0))


def _maximum(profile, *, table=None, alternative=None):
    """Maximum on the grid, refining a mixture before adding its disagreement floor.

    The fitted assay is common across families. The individual diagnostic
    profiles already have the nuisance integrated out.
    """
    k = int(np.argmax(profile))
    if profile[k] <= _RESOLUTION or np.ptp(profile) <= _RESOLUTION:
        return None, 0.
    rate, height = float(_RATES[k]), float(profile[k])
    if 1 < k < len(_RATES)-1:
        raw = profile if table is None else table
        left, mid, right = np.moveaxis(raw[..., k-1:k+2], -1, 0)
        slope = .5*(right-left)
        curve = 2.*mid-left-right
        shift = 0.
        # Iteratively maximize a lower bound tangent in the component
        # log likelihoods. An individual quadratic needs only one step.
        for _ in range(1 if table is None else 6):
            value = mid + shift*(slope-.5*shift*curve)
            weights = 1. if table is None else expit(value-alternative)*_assay(value, alternative)
            curvature = np.sum(weights*curve)
            if curvature <= 0.:
                break
            shift = min(1., max(-1., float(np.sum(weights*slope)/curvature)))
        rate *= math.exp(shift*math.log(2)/3)
        value = mid + shift*(slope-.5*shift*curve)
        height = float(value) if table is None else float(_profile(value[:, :, None], alternative)[0])
    return rate, height


def _interval(grid, profile, peak, critical):
    """Envelope of the supported set, interpolating root deviance on each side."""
    distance = np.sqrt(2.*np.maximum(0., peak-profile))
    keep = np.flatnonzero(distance <= critical)

    def edge(j, k):
        f = (critical-distance[j])/(distance[k]-distance[j])
        return float(grid[j]+f*(grid[k]-grid[j]))

    a, b = keep[0], keep[-1]
    return (edge(a, a-1) if a else 0., edge(b, b+1) if b+1 < len(grid) else float(grid[-1]))


def _information(score, curvature, probability):
    """Subtract uncertainty of the total assay score only after summing families."""
    s = score.sum(axis=0)
    return float(curvature.sum(axis=0)@probability - probability@((s-s@probability)**2))


def _cluster(scores, info):
    """Squared centered scores with leverage correction and Kish support."""
    if not info.sum() > 0:
        return 0., 0.
    fraction = info/info.sum()
    leverage = float(fraction @ fraction)
    if leverage >= 1:
        return 0., 1.
    residual = scores - fraction*scores.sum()
    return float((residual @ residual)/(1-leverage)), 1/leverage


def _uncertainty(estimate, alternative, coordinate, tables_at, nuisance, indices):
    """Two-way sandwich for the family mixture under one assay-wide error law.

    Accumulate derivatives within each nuisance component, reducing
    across that axis once all family totals are known. A small Gram
    matrix suffices for the overlapping family × material cells.
    """
    ranges, _ = support_units(np.cumsum(coordinate)*(estimate/1.e8))
    unit = np.repeat(np.arange(len(ranges)), ranges[:, 1]-ranges[:, 0])
    score = np.zeros_like(nuisance)
    curvature = np.zeros_like(nuisance)
    unit_score = np.zeros((len(ranges), len(_NUISANCE)))
    unit_info = np.zeros_like(unit_score)
    common = np.zeros((len(_NUISANCE), len(_NUISANCE)))
    step = .01  # 1% log step resolves the score without cancellation in curvature
    local = estimate*np.exp(np.array([-step, 0., step]))
    for i, records in groupby(tables_at(local, unit), key=lambda row: row[0]):
        f = indices[i]
        table = np.zeros((len(ranges), len(_NUISANCE), 3))
        for _, _, start, values, _ in records:
            table[start:start+len(values)] += values
        nuisance[f] = table[:, :, 1].sum(axis=0)
        w = expit(nuisance[f]-alternative[f])
        slope = (table[:, :, 2]-table[:, :, 0])/(2*step)
        info = (2*table[:, :, 1]-table[:, :, 0]-table[:, :, 2])/step**2
        full = slope.sum(axis=0)
        score[f] = w*full
        curvature[f] = w*(info.sum(axis=0) - (1.-w)*full**2)
        slope *= w
        unit_score += slope
        common += slope.T@slope
        np.maximum(info, 0., out=info)
        total = info.sum(axis=0)
        unit_info += info * (np.maximum(0., curvature[f])/np.where(total > 0., total, 1.))
    probability = _assay(nuisance, alternative)
    observed = _information(score, curvature, probability)
    family_info = np.maximum(0., curvature@probability)
    between, nf = _cluster(score@probability, family_info)
    across, nu = _cluster(unit_score@probability, unit_info@probability)
    degrees = [n-1 for n in (nf, nu) if n > 1]
    critical = float(t.ppf(.975, max(1., min(degrees)))) if degrees else float(ndtri(.975))
    if observed > 0:
        overlap = probability@common@probability if len(degrees) == 2 else 0.
        critical *= math.sqrt(max(1., (between+across-overlap)/observed))
    return nf, nu, critical, family_info


def _scope(rows, contrast, information):
    """Describe which transmissions support the fitted mode.

    Each family's site contrasts add across pairs and contigs before
    ordering the slots. Average the resulting shares by the same family
    information as determined_sites. This measures marker visibility,
    without claiming to measure independent recombination opportunities.
    """
    linked = sum(row.estimate_cm_per_mb is not None for row in rows)
    other = [row.estimate_cm_per_mb for row in rows if row.status == "inconsistent"]
    message = ("Without representative transmissions the population mean is unidentified. "
               f"{linked-len(other)} of {linked} linked families favor the common rate.")
    if other:
        message += (f" {len(other)} favor alternatives with local optima "
                    f"{min(other):.3g}–{max(other):.3g} cM/Mb.")
    if information.sum() > 0:
        active = information > 0
        shares = contrast[active, 1:]/contrast[active, :1]
        shares[:, :2].sort(axis=1)
        weak, strong, joint = np.average(shares, axis=0, weights=information[active])
        message += (f" Within-family site contrast is {strong:.1%} stronger slot, "
                    f"{weak:.1%} weaker slot and {joint:.1%} shared or unresolved.")
    return message


@cache
def _quadrature():
    """Gauss–Legendre on each half, clustering cubically at both knots."""
    # Forty nodes per half resolve even sharp profiles from thousands
    # of transmissions. t on (0,1) maps to u=t³/2 and its reflection.
    node, weight = roots_legendre(40)
    t = .5*(node+1.)
    u = .5*t**3
    return np.r_[u, 1.-u], np.tile(.75*weight*t*t, 2)


def _adjustment(grid, profile, baseline):
    """Average the log-rate correction over the whole conditional profile.

    Give equal prior mass to the supplied rate and a lognormal correction
    with one standard deviation of a factor of two. The geometric mean
    minimizes squared log-rate loss. The weight is the conditional mass
    of the continuous component, not the probability of a mapping error.

    Interpolate log evidence between tested rates including the refined
    mode. Above the last tested rate the evidence stays at its endpoint.
    Pair opposite log offsets so flat evidence gives exactly zero shift.
    """
    # A strong peak can outweigh a very small prior density. Bound the
    # omitted mass relative to the supplied term by exp(−81/2), using
    # the largest log evidence anywhere on the interpolated profile.
    atom = np.interp(baseline, grid, profile)
    stop = math.ceil(math.sqrt(81.+2.*(max(profile)-atom)))
    knots = np.abs(np.log2(grid[grid > 0.])-math.log2(baseline))
    edges = np.unique(np.r_[np.arange(stop+1.), knots[knots < stop]])
    u, w = _quadrature()
    width = np.diff(edges)[:, None]
    z = (edges[:-1,None]+width*u).ravel()
    weights = (width*w).ravel()
    offset = math.log(2.)*z
    log_rate = math.log(baseline) + np.stack((-offset, offset))
    values = np.exp(np.minimum(log_rate, math.log(grid[-1])))
    log_mass = np.interp(values, grid, profile) - .5*z*z
    scale = max(atom, log_mass.max())
    lower, upper = np.exp(log_mass-scale)
    smooth = weights@(lower+upper)
    fixed = math.sqrt(2.*math.pi)*math.exp(atom-scale)
    # Scale the baseline directly, without forming a potentially
    # unrepresentable ratio for a very small positive starting rate.
    fraction, whole = math.modf(weights@(z*(upper-lower))/(fixed+smooth))
    return float(smooth/(fixed+smooth)), math.ldexp(baseline, int(whole))*2.**fraction


def _decision(estimate, interval, baseline, mode, uncovered, grid, profile):
    """Keep the precision flag distinct from deciding the applied rate."""
    low, high = interval
    passed = False
    if estimate is None:
        diagnostic = "no supported linkage"
    elif estimate <= _RATES[1] or estimate >= _RATES[-1]:
        diagnostic = "rate at search boundary"
    else:
        passed = bool(low >= .5*estimate and high <= 2.*estimate and high < _RATES[-1])
        width = "within" if passed else "wider than"
        diagnostic = f"conditional profile interval {width} a factor of two around the fitted common rate"
    working = baseline
    weight = 0.
    if mode != "adopt":
        reason = "diagnostic only"
    elif not uncovered:
        reason = "all contigs have supplied maps"
    elif not baseline:
        reason = "configured zero fallback"
    elif estimate is None:
        reason = diagnostic
    else:
        weight, working = _adjustment(grid, profile, baseline)
        reason = "mean log rate over the supplied value and continuous correction"
    decision = "kept" if working == baseline else "adopted"
    warning = ""
    if uncovered and passed and not low <= baseline <= high:
        warning = "Configured fallback lies outside the conditional rate interval."
    if high is not None and high >= _RATES[-1]:
        warning = "The upper profile limit is unresolved at the search boundary."
    return interval, passed, diagnostic, baseline, mode, weight, decision, reason, working, warning


@njit(cache=True, nogil=True)
def _links(coeff, post, delta, first, stop):
    """Distance and marker support for the same sibling pair and sign.

    Each binary sign likelihood has a uniform component and a revealing
    component of mass |contrast|. Track the chance of at least one
    witness on each side before tempering. Keep the strongest matching
    direction at each gap because all three signs share the same reads.
    """
    m = len(delta)
    other = np.empty(6)
    weight = np.empty((m, 3))
    before = np.empty(m)
    exposure = np.zeros((2, m))
    pair = np.empty_like(exposure)
    peaks = np.zeros(stop-first)
    for rank in range(first, stop):
        i, j = _siblings(rank, len(coeff))
        for s in range(m):
            a, b, h = _sharing(coeff[i,s], coeff[j,s], post[s], 0., other)
            weight[s,0], weight[s,1], weight[s,2] = abs(a), abs(b), abs(h)
        pair[:] = 0.
        for k in range(3):
            left = 0.
            for s in range(m):
                before[s] = left
                left += (1.-left)*weight[s,k]
            right = 0.
            for s in range(m-1, -1, -1):
                left = before[s]
                prob = weight[s,k]
                # Count a marker only with another witness. Then include
                # it on the right of the preceding physical interval.
                pair[0,s] = max(pair[0,s], prob*(left+right-left*right))
                right += (1.-right)*prob
                bracket = left*right
                peaks[rank-first] = max(peaks[rank-first], bracket)
                pair[1,s] = max(pair[1,s], bracket*delta[s])
        exposure += pair
    return exposure, peaks


@njit(cache=True, nogil=True)
def _participation(brackets, n):
    """Mass of observable siblings and their mean sampled partner mass.

    A gap bracket p on edge ij is at most w_i w_j when each endpoint
    takes the square root of its strongest bracket. Do not multiply
    overlapping gaps as independent opportunities. Across the sampled
    graph 2 sum(p) <= sum(w) * degree. This preserves physical length
    even with uneven coverage and a cap on the number of partners.
    """
    weight = np.zeros(n)
    for rank, p in enumerate(brackets):
        i, j = _siblings(rank, n)
        weight[i] = max(weight[i], p)
        weight[j] = max(weight[j], p)
    mass = 0.
    for i in range(n):
        weight[i] = math.sqrt(weight[i])
        mass += weight[i]
    edges = 0.
    for rank in range(len(brackets)):
        i, j = _siblings(rank, n)
        edges += weight[i]*weight[j]
    # Never amplify a single observed pair above its own likelihood.
    return mass, max(1., 2.*edges/mass) if mass > 0. else 1.


def _exposure(raw, groups, regions, slot_law, map_jobs):
    """Measure linkage before fitting. The same pair divisor scales every grid."""
    degrees = np.ones(len(groups))
    total = np.zeros((2, raw.shape[1]))
    if not groups or not regions:
        return total[1], 0., degrees

    def work():
        for f, _, lo, delta, pairs, projection in _chains(raw, groups, regions, slot_law, False):
            chunk = min(_PACK//16, max(1, _GRAIN//(len(_NUISANCE)*len(delta))))
            for i in range(0, pairs, chunk):
                stop = min(i+chunk, pairs)
                cost = len(_NUISANCE)*len(delta)*(stop-i)
                size = 16*len(delta) + 8*(stop-i)
                yield cost, size, (f, lo, i), projection, lo, (delta, i, stop)

    def evaluate(key, terms, args):
        return key, _links(*terms, *args)

    scratch = rate_scratch(max(map(len, groups.values())), max(len(row[3]) for row in regions), 0)
    packets = _dispatch(work(), evaluate, map_jobs, scratch)
    sizes = list(map(len, groups.values()))
    local = np.empty_like(total)
    members = 0.
    for f, parts in groupby(packets, key=lambda x: x[0][0]):
        local.fill(0.)
        peaks = np.zeros(_pairs(sizes[f]))
        for (_, lo, i), (tile, peak) in parts:
            local[:, lo:lo+tile.shape[1]] += tile
            view = peaks[i:i+len(peak)]
            np.maximum(view, peak, out=view)
        amount, degrees[f] = _participation(peaks, sizes[f])
        members += amount
        local *= 2./degrees[f]
        total += local

    # An observable gap requires two siblings. A collection of very
    # weak pairs must not turn into a full chromosome of evidence.
    markers, steps = total
    steps /= max(2., members)
    material = 0.
    for _, lo, hi, _ in regions:
        mass = markers[lo:hi]
        # Cap the observed span at twice the weighted interquartile
        # distance so one distant marker cannot supply replication.
        at = mass > 0.
        if at.any():
            axis = np.cumsum(steps[lo:hi])
            ticks = np.cumsum(mass[at])-.5*mass[at]
            q = np.interp(np.array([.25, .75])*mass.sum(), ticks, axis[at])
            material += min(axis[-1], 2.*(q[1]-q[0]))
    return steps, material, degrees


def _common(full):
    """Fit the same shared assay and family mixture at either genomic scope."""
    profiles = _marginal(full)
    active = np.ptp(profiles, axis=1) > _RESOLUTION
    profiles[~active] = 0.
    # Conditional on disagreement give equal mass to an independent
    # grid rate and to no linkage. Only the assay nuisance is shared.
    full[~active] = 0.
    values = full.reshape((-1, len(_RATES), 1))
    own = _integrate(values, _LOG_GRID).reshape(full.shape[:2])
    alternative = np.logaddexp(own, 0.) - math.log(2.)
    profile = _profile(full, alternative)
    estimate, peak = _maximum(profile, table=full, alternative=alternative)
    return estimate, peak, profile, alternative, active, profiles


def estimate_rate(positions_bp, lengths, log_likelihood, families, parents, contigs, genetic_map,
                  *, rate_estimate="veto", slot_law, map_jobs=None, allele_flip=None) -> WorkingRate:
    """Fit one conditional rate on retained family markers.

    Contigs and site counts (lengths) follow input order. Supply increasing
    integer bp within each contig, finite unborrowed log likelihoods
    [sample, site, dosage] with all-zero missing cells, dense sample
    memberships and [family,2] slot IDs (-1 latent). slot_law(f, lo, hi)
    returns [site,3,3] log probabilities of the ordered parental genotypes,
    conditioned on sampled parent reads and fitted global class weights,
    before sibling segregation. These classes, membership and marker
    selection may depend on the same observations. The composite interval
    does not include uncertainty in these upstream decisions.

    If any contigs lack supplied knots, fit on those contigs alone. All
    others have no chromosome estimate. With full map coverage the estimate
    is diagnostic on all contigs. Only "adopt" can change the fallback.
    map_jobs maps bounded independent tiles in order with a per-job scratch
    reservation. The same nested graph serves exposure, likelihood
    and uncertainty. Work is O(markers × sum_f n_f min(n_f-1,64)).
    No matrix of pairs or grid per genomic unit is retained.
    """
    if rate_estimate not in ("adopt", "veto", "ignore"):
        raise ValueError("rate_estimate must be adopt, veto or ignore")
    raw = readonly(log_likelihood, float)
    contigs = tuple(contigs)
    free = tuple(c for c in contigs if c not in genetic_map._curves)
    mapped = genetic_map._curves
    bp = np.asarray(positions_bp)
    regions = []
    lo = 0
    for c, n in enumerate(lengths):
        hi = lo+int(n)
        if n >= 2 and (not free or contigs[c] not in mapped):
            delta = np.empty(n)
            delta[0] = 0.
            delta[1:] = np.diff(bp[lo:hi])
            regions.append((c, lo, hi, delta))
        lo = hi
    lists = [[] for _ in parents]
    for sample, f in enumerate(families):
        if f >= 0:
            lists[f].append(sample)
    flip = None if allele_flip is None else np.asarray(allele_flip, bool)
    if flip is not None and flip.shape != (raw.shape[1],):
        raise ValueError("expected one allele orientation per family site")
    axis = np.zeros(raw.shape[1], bool)
    for _, lo, hi, _ in regions:
        axis[lo:hi] = True
    axis = slice(None) if axis.all() else np.flatnonzero(axis)
    groups = {f: _members(rows, raw, flip, axis) for f, rows in enumerate(lists) if len(rows) >= 2}

    # Reference opportunity only, never the unknown or supplied rate.
    # Four gametes from one sibling pair must distinguish a trajectory
    # from a single confounded event. Use the positive grid median as
    # the typical clock and the probability of fewer than two events.
    coordinate, material, degrees = _exposure(raw, groups, regions, slot_law, map_jobs)
    degree = dict(zip(groups, degrees, strict=True))
    expected = 4.e-8 * float(np.median(_RATES[1:])) * material
    unresolved = float(1.-gammainc(2., expected))

    def tables_at(grid, unit=None, spans=regions, selected=groups):
        # Grid and interval derivatives use the same positive pair law.
        divisors = [degree[f] for f in selected]
        for i, c, start, values, sites in _tables(raw, selected, spans, grid, slot_law, map_jobs, unresolved, unit):
            values /= divisors[i]
            yield i, c, start, values, sites

    # A fully observed family still has composite weight n_f/2. Keep
    # inactive rows in the output without allocating their pair jobs.
    full = np.zeros((len(groups), len(_NUISANCE), len(_RATES)))
    per_contig = [None]*len(contigs)
    contrast = np.zeros((len(groups), 4))
    # Reduce the genome in input order. Fit independent chromosome
    # profiles together after the chain workers release their slots.
    # Reserve one family grid plus at most one extra tile per batch.
    batch = max(1, _TILE_BYTES//max(1, full.nbytes))

    def summarize(item):
        c, chromosome = item
        return c, _common(chromosome)[0]

    for lo in range(0, len(regions), batch):
        packets = []
        tables = tables_at(_RATES, spans=regions[lo:lo+batch])
        for c, records in groupby(tables, key=lambda row: row[1]):
            chromosome = np.zeros_like(full)
            for i, _, _, values, sites in records:
                chromosome[i] = values[0]
                contrast[i] += sites
            full += chromosome
            packets.append((c, chromosome))
            del chromosome
        results = (map(summarize, packets) if map_jobs is None else
                   map_jobs(summarize, packets, scratch=2*full.nbytes + (256 << 10)))
        for c, value in results:
            per_contig[c] = value
        del packets
    # Estimate the all-pair support mass for boundary diagnostics,
    # keeping the pair-average support and actual work distinct.
    counts = np.array([len(rows) for rows in groups.values()], np.int64)
    possible = np.maximum(1, counts-1)
    support = contrast[:, 0] * (possible / np.minimum(possible, _PARTNERS))
    estimate, peak, profile, alternative, active, profiles = _common(full)
    start = 0 if estimate is None else int(np.searchsorted(_RATES, estimate))
    nuisance = full[:, :, start].copy()
    del full
    nf = nu = 0.
    critical = float(ndtri(.975))
    interior = estimate is not None and _RATES[1] < estimate < _RATES[-1]
    if interior:
        # Flat profiles have zero derivatives. Keep the family IDs used
        # by slot_law and the original row indices of the assay mixture.
        selected = dict(compress(groups.items(), active))
        nf, nu, critical, information = _uncertainty(
            estimate, alternative, coordinate, partial(tables_at, selected=selected),
            nuisance, np.flatnonzero(active))
    assay = _assay(nuisance, alternative)
    weights = expit(nuisance-alternative)@assay
    weights[~active] = 0.
    if estimate is None:
        weights.fill(0.)
    if not interior:
        information = weights*support
    # Use the same refined evidence curve for support and adoption.
    grid, interval = _RATES, (None, None)
    if estimate is not None:
        grid = np.insert(grid, start, estimate)
        profile = np.insert(profile, start, peak)
        interval = _interval(grid, profile, peak, critical)
    rows = []
    for i, (f, members) in enumerate(groups.items()):
        pairs = _pairs(len(members))
        support[i] = contrast[i, 0] / max(1, pairs)
        local, height = _maximum(profiles[i])
        discrepancy = None
        if local is None:
            status = "no supported linkage"
        else:
            if estimate is not None:
                discrepancy = max(0., height-float(_marginal(nuisance[i, :, None])[0]))
            status = "inconsistent" if weights[i] < .5 else "used"
        sampled = int(np.count_nonzero(np.asarray(parents[f]) >= 0))
        rows.append(FamilyRate(f, len(lists[f]), sampled, pairs, float(support[i]), local,
                               discrepancy, float(weights[i]), status))

    meioses = sum(2*r.members for r in rows if r.status == "used")
    if information.sum() > 0:
        sites = float(np.average(support, weights=information))
        error, fraction = map(float, assay @ _NUISANCE)
    else:
        sites, error, fraction = 0., None, None
    decision = _decision(estimate, interval, genetic_map._fallback_cm_per_mb,
                         rate_estimate, bool(free), grid, profile)
    warning = decision[-1]
    if estimate is not None:
        warning = (_scope(rows, contrast, information) + " " + warning).rstrip()
    return WorkingRate(estimate, decision[0], nf, nu, meioses, sites, error, fraction, _TRACT_BP,
                       tuple(rows), contigs, tuple(per_contig), free, *decision[1:-1], warning)
