"""Working precision of libraries with overlapping measurements.

A joint assay can contain the same read data more than once. Full-profile
equivalence uses both signed AD entries, including the availability mask,
across every configured contig. It says nothing about biological identity.
For partial overlap compare sampling noise, never similarity of genotypes.
Estimate the precision once before constructing any discovery intervals.
"""

from dataclasses import dataclass
from math import expm1, log, log1p

import numpy as np
from numba import njit

from ._arrays import readonly
from .read_dependence import neighbor_weights

# At 1x, 2,048 dispersed markers supported half-shared read controls.
# 16 KiB of staged AD per library. No subsampling for exact equivalence.
_PROBES = 2048

# Upper target for the *mean* weight lost by an independent library in
# the fixed-depth, conditionally independent null model. It is neither
# a false-pair probability nor a bound for an individual realization.
_LOSS_BUDGET = .05


@dataclass(frozen=True)
class LibraryEvidence:
    """One position per input ID. Exact repeats point to their first occurrence.

    One occurrence carries the whole precision for a shared measurement.
    Component labels are for exclusion, never for pedigree inference.
    """
    source: np.ndarray
    component: np.ndarray
    weight: np.ndarray
    probes: int
    supported_pairs: int
    iterations: int
    residual: float
    identical: np.ndarray | None = None  # Signed AD matches, including unresolved coincidences.

    def subset(self, rows):
        """Reorder distinct, positively weighted rows for the copying fit."""
        weight = self.weight[rows]
        return LibraryEvidence(np.arange(len(weight)), self.component[rows], weight, self.probes,
                               self.supported_pairs, self.iterations, self.residual)

    @property
    def allocation(self):
        """Report the common weight symmetrically across indistinguishable IDs."""
        copies = np.bincount(self.source, minlength=len(self.source))
        return self.weight[self.source]/copies[self.source]


def fold_keys(keys, components):
    """Connect equal depth keys and shared samples before any validation."""
    parent = {}
    first = {}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for tag, row in zip(keys, components, strict=True):
        parent.setdefault(tag, tag)
        a, b = root(tag), root(first.setdefault(row, tag))
        parent[max(a, b)] = min(a, b)
    return [root(k) for k in keys]


def anchors(length):
    return np.rint(np.linspace(0, length-1, min(length, _PROBES))).astype(np.int64)


def representatives(n, tiles):
    """Find supported repeats over one complete public observation axis.

    Refine signed AD and depth classes exactly, stopping as soon as every
    AD row differs. No sample label, name order or genotype comparison.
    Condition independent Poisson draws on their pooled counts. For
    two identical counts x, -log P(X=x | 2x) is log(pi/B(x+.5,.5)).
    Factoring out the depth term leaves central hypergeometric evidence
    for matching REF and ALT *conditional* on the observed depths.

    A repeated depth design is evidence against the Poisson assumption.
    Cap depth evidence at the surprise of that entire depth pattern among
    other distinct AD profiles. Prescribed depth shared by all contributes
    nothing. This is a working model, not proof of library identity.
    """
    from scipy.special import betaln

    def refine(labels, values, indices):
        classes = {}
        for i in indices:
            labels[i] = classes.setdefault((labels[i], values[i].tobytes()), i)
        return len(classes)

    def cost(x):
        return np.log(np.pi) - betaln(x+.5, .5)

    def price(size):
        # Unordered pairs of distinct profiles including self matches.
        # Counting candidate measurements keeps the price unchanged
        # under further copies. Use the same working risk budget as
        # the continuous estimate, not a per-library false-match claim.
        return log1p(size*(size+1)/(2.*_LOSS_BUDGET))

    original = np.arange(n)
    source = np.zeros(n, np.int64)
    design = source.copy()
    counts = np.zeros(n)
    allele = np.zeros(n)
    limit = price(n)
    pending = original
    for ad in tiles:
        # A singleton can never rejoin any other class. A repeated
        # profile still has to agree at every subsequent observation.
        if refine(source, ad, pending) == len(pending):
            return np.stack((original, original))
        pending = np.flatnonzero(np.bincount(source, minlength=n)[source] > 1)
        use = pending[allele[pending] <= limit]
        if not len(use):
            # Allele support is monotone and already clears the largest
            # possible price. No future split can require depth again.
            continue
        # The depth ceiling for any undecided row uses *all* profiles,
        # including singletons. A missing component invalidates its sum.
        a, b = ad[..., 0], ad[..., 1]
        valid = (a >= 0) & (b >= 0)
        depth = np.add(a, b, dtype=np.int64)
        depth[~valid] = -1
        refine(design, depth, original)
        x = np.where(valid[use, :, None], ad[use], 0)
        d = cost(np.maximum(depth[use], 0))
        counts[use] += d.sum(1)
        allele[use] += np.maximum(0., cost(x).sum(2) - d).sum(1)

    profiles = np.unique(source)
    m = len(profiles)
    peers = np.bincount(design[profiles], minlength=n)[design]-1
    with np.errstate(divide="ignore"):
        ceiling = -np.log(peers/max(1, m-1))
    support = allele + np.minimum(ceiling, counts)
    # Keep exact equality separate from evidence of technical copying.
    # The family subsample cannot reconstruct the complete relation.
    return np.stack((np.where(support > price(m), source, original), source))


@njit
def _agreement(x, d, e, a, odds):
    """Log agreement given two depths and the pooled ALT count.

    For equal ALT probabilities H is central hypergeometric. For unequal
    probabilities it is exponentially tilted. Multiply H by a central
    weight and balance the first moments of the removed tails. The new
    distribution keeps the mean and its ratio to H is unimodal. Moving
    mass from both tails inward reduces every convex expectation, so
    the normalized ratio has mean at most one under every exponential
    tilt of H. On one or two attainable tables no such reduction exists.
    """
    if min(d, e, a, d+e-a) < 2:
        return 0.
    # Fold the two exact symmetries before evaluating the relative masses.
    if d > e:
        d, e, x = e, d, a-x
    t = d+e
    if a > t-a:
        a, x = t-a, d-x
    lower, upper = max(0, a-e), min(d, a)
    # Both factors fit unsigned 32 bits even at the signed AD limit.
    # Keep the center and signed distances exact before normalization.
    product = np.uint64(d)*np.uint64(a)
    left = np.int64(product//np.uint64(t))
    remainder = np.int64(product % np.uint64(t))
    center = left + int(2*remainder >= t)
    offset = (center-left) - remainder/t
    variance = float(d)*e*a*(t-a)/(t-1)/t/t
    rate = .5*odds/variance
    # g = 1/(1 + rate * distance²) averages an exponential penalty
    # over an exponential working precision. Compute removed and retained
    # probabilities directly to preserve small terms on both scales.
    total = retained = imbalance = 0.
    mass_lo = mass_hi = moment_lo = moment_hi = 0.
    for step in (-1, 1):
        k, term = center, 1.
        end = lower if step < 0 else upper
        while True:
            if step < 0 or k != center:
                distance = (k-center) + offset
                cost = rate*distance*distance
                keep = term/(1.+cost)
                removed = cost*keep
                # E_H[distance] = 0. Center the multiplier at one variance
                # to avoid subtracting two large nearly equal tail moments.
                imbalance += distance*keep*(cost-rate*variance)/(1.+rate*variance)
                total += term
                retained += keep
                if distance < 0.:
                    mass_lo += removed
                    moment_lo -= distance*removed
                else:
                    mass_hi += removed
                    moment_hi += distance*removed
            if k == end:
                break
            if step < 0:
                term *= float(k)*(e-a+k)/(d-k+1)/(a-k+1)
            else:
                term *= float(d-k)*(a-k)/(k+1)/(e-a+k+1)
            k += step
            # Remaining terms decrease. Bound both total and first
            # moment errors, even for very deep tables with wide tails.
            if abs(k-center) > 1 and term*float(upper-lower)**2 < 1.e-15*min(1., rate):
                break
    # Restore just enough removed mass on the side with larger moment.
    give_lo = give_hi = 0.
    if imbalance < 0. and moment_lo > 0.:
        give_lo = min(1., -imbalance/moment_lo)
    elif imbalance > 0. and moment_hi > 0.:
        give_hi = min(1., imbalance/moment_hi)
    normal = retained + give_lo*mass_lo + give_hi*mass_hi
    dx = (x-center) + offset
    cost = rate*dx*dx
    restore = give_lo if dx < 0. else give_hi
    return log(total/normal) + log1p(restore*cost) - log1p(cost)


@njit(cache=True, nogil=True)
def _partners(i, ad, depth, effective, price):
    """Stream the lower triangle. Store only supported depth comparisons.

    With n,m observations drawn from the same site distribution and c
    shared draws, E[sum xy - nm H] = c(1 - sum p²). H averages the two
    within-profile collision probabilities, excluding self comparisons.
    Unequal site distributions shift the null moment down. The centered
    quadratic has variance proportional to sum p² - 2 sum p³ + (sum p²)².
    """
    edges = np.empty((i, 4))
    potential = np.zeros(i)
    used = 0
    for j in range(i):
        n = m = xx = yy = xy = third = 0.
        common = 0
        for s in range(depth.shape[1]):
            x, y = depth[i, s], depth[j, s]
            if min(x, y) >= 0.:
                common += 1
                n += x
                m += y
                xx += x*(x-1.)
                yy += y*(y-1.)
                xy += x*y
                z = x+y
                third += z*(z-1.)*(z-2.)
        if min(n, m) < 2.:
            continue
        h = .5*(xx/(n*(n-1.)) + yy/(m*(m-1.)))
        if h >= 1. or xy <= n*m*h:
            continue
        u = n+m
        r = 2.*(xy-n*m*h)/u/(1.-h)
        s2 = (xx+yy+2.*xy)/(u*(u-1.))
        s3 = third/(u*(u-1.)*(u-2.))
        variance = ((2.*n*m/u/(1.-h))**2 * (s2-2.*s3+s2*s2)
                    * (1./(n*m) + .5/(n*(n-1.)) + .5/(m*(m-1.))))
        if variance <= 0.:
            continue
        # Working deviance for reduced sampling variance. Shared reads
        # across markers reduce the precision of both comparisons.
        scale = min(effective[i], effective[j])
        df = scale*min(float(common), 2./variance)
        q = max(np.finfo(np.float64).eps, 1.-r)
        gain = .5*df*(q-1.-log(q))
        if gain <= price:
            continue
        # Depth alone is insufficient. Independent aliquots can have
        # identical target depths. Test their alleles conditional on those
        # depths. Resolve odds only to the scale of a single pooled read.
        r = min(r, 2.*min(n,m)/u)
        confidence = -expm1(price-gain)
        potential[j] = .5*u*r*confidence
        odds = r/(1.-r+1./u)
        score = 0.
        shared = 0.
        for s in range(depth.shape[1]):
            d, e = int(depth[i,s]), int(depth[j,s])
            if min(d,e) <= 0:
                continue
            a, b = int(ad[i,s,1]), int(ad[j,s,1])
            shared += min(a,b) + min(d-a,e-b)
            score += _agreement(a, d, e, a+b, odds)
        if score > 0.:
            edges[used, 0], edges[used, 1] = i, j
            edges[used, 2] = min(shared, .5*u*r)*confidence
            edges[used, 3] = score*scale
            used += 1
    return potential, edges[:used].copy()


@njit
def _root(parent, i):
    while i != parent[i]:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True, nogil=True)
def _balance(depth, edges, potential):
    """Bounded estimating equations for a general nonnegative overlap graph.

    With unit independent increments, diag(C)=d and Cij shared counts,
    maximize 2 d'w - w'Cw on [0,1]. diag(C 1)-C is a graph Laplacian.
    One projected step from zero is exact in an exchangeable component.
    The residual measures stationarity, not global optimality for noisy
    pair estimates which need not form a positive semidefinite matrix.
    """
    n = len(depth)
    group = np.arange(n)
    scale = depth.copy()
    size = np.ones(n, np.int64)
    # Conditional on depths, the normalized allele likelihood ratio E
    # has null mean at most one for independent binomial observations,
    # including different allele fractions in the two libraries.
    # [1-K/E]+ <= E/(4K). Let A be the total candidate overlap per read
    # from depths alone. K >= A/(4*budget) then controls the expected
    # sum of false overlap fractions for each library separately. These
    # fractions bound 1-w at a stationary point. Estimated lag dependence
    # and unmodelled distortion make this a working risk calculation.
    burden = potential/(np.maximum(1., depth)*(4.*_LOSS_BUDGET))
    count = 0
    for row in edges:
        i, j = int(row[0]), int(row[1])
        cost = log(max(1., burden[i], burden[j]))
        if row[3] <= cost:
            continue
        c = row[2]*(-expm1(cost-row[3]))
        edges[count, 0], edges[count, 1], edges[count, 2] = i, j, c
        count += 1
        scale[i] += c
        scale[j] += c
        a, b = _root(group, i), _root(group, j)
        if a != b:
            if size[a] > size[b]:
                a, b = b, a
            group[a] = b
            size[b] += size[a]
    for i in range(n):
        group[i] = _root(group, i)
    if not count:
        return np.ones(n), group, 0, 0, 0.

    old = np.zeros(n)
    y = old
    error = 0.
    # Bound work even for nearly singular panels. The tolerance is
    # relative to the evidence in each connected group, not raw reads.
    for k in range(512):
        grad = depth*(1.-y)
        for row in edges[:count]:
            i, j, c = int(row[0]), int(row[1]), row[2]
            grad[i] -= c*y[j]
            grad[j] -= c*y[i]
        w = np.empty(n)
        for i in range(n):
            w[i] = min(1., max(0., y[i]+grad[i]/scale[i])) if scale[i] else 1.
        if k == 0 or k%4 == 3:
            grad = depth*(1.-w)
            for row in edges[:count]:
                i, j, c = int(row[0]), int(row[1]), row[2]
                grad[i] -= c*w[j]
                grad[j] -= c*w[i]
            gap = np.zeros(n)
            mass = np.zeros(n)
            error = 0.
            for i in range(n):
                gap[group[i]] += max((1.-w[i])*grad[i], -w[i]*grad[i])
                mass[group[i]] += w[i]*depth[i]
            for i in range(n):
                if mass[i] > 0.:
                    error = max(error, gap[i]/mass[i])
            if error <= 1.e-9:
                break
        y = w + (k/(k+3.))*(w-old)
        old = w
    return w, group, count, k+1, error


def measure(ad, bp, sharing=None, distribute=map, *, claim=None):
    """Fit once per chromosome. Allocate storage for surviving edges only.

    Count and fill use the same pair kernel. A second pass is needed only
    on rows which contribute edges. No retained row-by-row dense matrix.
    The caller keeps the raw probe live between the two reservations.
    """
    from contextlib import nullcontext

    n = len(ad)
    price = log1p(n*(n-1)//2)

    def acquire(edges):
        return nullcontext(distribute) if claim is None else claim(edges)

    def depths():
        valid = np.all(ad >= 0, axis=2)
        return valid, readonly(np.where(valid, ad.sum(axis=2, dtype=float), -1.), float)

    def score(i):
        return _partners(i, raw, depth, fractions, price)

    with acquire(0) as workers:
        observed, depth = depths()
        fractions = np.ones(n)
        if sharing is not None:
            # Quadratic residuals have squared correlation under the
            # working normal law. Use only occupied lag bins on this row.
            for i in np.flatnonzero(sharing.weights.any(1)):
                pos = bp[observed[i]]
                if len(pos):
                    fractions[i] = neighbor_weights(pos, sharing.upper_bp, sharing.weights[i]**2).mean()
        raw = readonly(ad, np.int32)
        total = np.maximum(depth, 0.).sum(axis=1)
        size = np.zeros(n, np.int64)
        offered = np.zeros(n)
        # At one marker the within-profile depth collision is certain.
        # Such a profile has no estimable depth covariance.
        if len(bp) > 1 and np.count_nonzero(total >= 2.) > 1:
            for potential, selected in workers(score, range(n-1, 0, -1)):
                i = len(potential)
                offered[i] += potential.sum()
                offered[:i] += potential
                size[i] = len(selected)
        ends = np.cumsum(size)
        active = np.flatnonzero(size)[::-1].tolist()
        del observed, depth, raw
        if not active:
            return LibraryEvidence(np.arange(n), np.arange(n), np.ones(n), len(bp), 0, 0, 0.)

    with acquire(int(ends[-1])) as workers:
        observed, depth = depths()
        raw = readonly(ad, np.int32)
        pairs = np.empty((ends[-1], 4))

        def fill(i):
            pairs[ends[i]-size[i]:ends[i]] = score(i)[1]

        for _ in workers(fill, active):
            pass
        weight, groups, count, steps, residual = _balance(total, pairs, offered)
        return LibraryEvidence(np.arange(n), groups, weight, len(bp), count, steps, residual)


def expand(evidence, source):
    """Keep each original ID and restore its own component after fitting."""
    chosen, inv = np.unique(source, return_inverse=True)
    inv = inv.ravel()
    weights = np.zeros(len(source))
    weights[chosen] = evidence.weight
    return LibraryEvidence(source, chosen[evidence.component[inv]], weights, evidence.probes,
                           evidence.supported_pairs, evidence.iterations, evidence.residual)
