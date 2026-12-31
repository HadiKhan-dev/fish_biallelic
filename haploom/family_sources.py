"""Source populations in a family fit, conditional on the selected sites.

Each of two inherited homologues can be pure A, a gamete of an F1, or pure
B. Its mean B fraction is 0, 1/2 or 1. The six unordered pairs distinguish
a hybrid from a later cross with the same mean ancestry. Infer the two
allele frequencies per site with a composite likelihood over unlinked
markers, integrating each sample's class across its entire record. Refit
each frequency conditional on ancestry evidence from the other sites.
Read local ancestry and block evidence at this fit with the same chain.

For fixed source frequencies the block model explains the part of a
child's evidence predictable from ancestry alone. At each marker compare
transmission from the actual parental alleles to transmission from fresh
draws of the very same sources. That ratio has expectation one over
random alleles given the parental sources. In particular, a fixed
difference supplies no further evidence for splitting or joining sibships.

This is a composite model. Nuisance frequencies are shared estimates.
The child ancestry message integrates other markers under a common
class mixture, independent of the proposed parents. Unsampled later
parents have one class, but their own mosaics aren't traced across sites.
Class support conditions on this model, not a calibrated parentage claim.
"""

import math
from dataclasses import dataclass
from functools import partial

import numpy as np
from numba import njit
from scipy.special import logsumexp, softmax

from ._arrays import readonly
from .family_model import FamilyLaws, FamilySteps, one_source


def _pairs(values):
    return np.asarray(values)[np.stack(np.triu_indices(len(values)), axis=1)]


def _counts(a, b):
    return np.stack(((1.-a)*(1.-b), a*(1.-b) + b*(1.-a), a*b), axis=-1)


_CLASSES = _pairs([0., .5, 1.])
_STATE = _counts(*_CLASSES.T)
_LOG_BASE = np.log(_STATE.mean(axis=0))
# Each parental homologue is 2 * source + allele. The gamete pair supplies
# one of nine (child ancestry, child dosage) combinations in four ways.
_COPIES = _pairs(np.arange(4))
_SOURCE = (_COPIES // 2).sum(axis=1)
_DOSAGE = (_COPIES % 2).sum(axis=1)
_LEFT, _RIGHT = _COPIES[np.triu_indices(10)[0]], _COPIES[np.triu_indices(10)[1]]
_GAMETES = np.repeat(_LEFT // 2 * 3 + _LEFT % 2, 2, axis=1) + np.tile(_RIGHT // 2 * 3 + _RIGHT % 2, (1, 2))
_PROFILES, _PROFILE = np.unique(np.sort(_GAMETES//3, axis=1), axis=0, return_inverse=True)
_PROFILE = _PROFILE.ravel()
_MULTIPLICITY = (_PROFILES[:, :, None] == np.arange(3)).sum(axis=1)
_NORMAL = np.finfo(float).tiny
# Resolution for normalized inner products and log ratios. Roundoff
# must not look like independent support against a deep observation.
_RESOLUTION = math.sqrt(np.finfo(float).eps)
# Half a count per allele keeps weakly represented sources in the interior.
# EM stops at sub-micro-nat relative changes. Expose any exhausted budget.
_PRIOR = .5
# Weaker shrinkage after local states have been resolved. Midpoint on
# the 1/32 to 1/2 log grid tested against held-out GLs and family errors.
_LOCAL_PRIOR = .125
_TOL = 1e-8
_STEPS = 160
_TILE = 128  # sites per cache tile, independent of likelihood or grant


@dataclass(frozen=True)
class SourceFit:
    """Canonical sample and site axes. Frequencies[site,population] refer to ALT.

    Classes[class,2] give the two B fractions. Shares[sample,state] are
    mean posterior occupancies across the selected sites. Stationary gives
    expected state fractions under the posterior distribution of classes.
    States are AA, AB, BB or AA alone. Local probabilities include the
    focal site. Estimated depth uses the fraction of uninformative cells.
    Start log likelihoods in nats include the symmetric frequency penalty.
    """

    laws: FamilyLaws | None
    frequencies: np.ndarray
    classes: np.ndarray
    shares: np.ndarray
    stationary: np.ndarray
    start_logliks: tuple[float, ...]
    iterations: int
    refinement_iterations: int
    depth: float | None
    differentiation: float
    excess_mismatch: float
    within_mismatch: float
    warnings: tuple[str, ...]

    @property
    def local(self) -> np.ndarray | None:
        """Return [sample,site,state] or None on reopening without the raw family laws."""
        if self.laws is None:
            return None
        if self.frequencies.shape[1] == 1:
            return np.ones((*self.laws.child.shape[:2], 1))
        return np.exp(self.laws.sampled)


def _map(map_jobs, fn, jobs, scratch):
    return map(fn, jobs) if map_jobs is None else map_jobs(fn, jobs, scratch=scratch)


def _contrast_bytes(samples):
    """Signed evidence and joint exposure tiles, or the sample start directions."""
    return samples*(_TILE*80 + 64)


def _linked_bytes(markers, units):
    """One sample's forward, reverse, emission and support-unit buffers."""
    return 88*markers + 208*(units+1) + 4096


def _contrast(tile):
    """Expected ALT dosage minus one under a symmetric two-copy prior."""
    if not np.isfinite(tile).all() or np.any(tile.max(axis=2) != 0.):
        raise ValueError("expected finite log likelihoods with maximum zero per cell")
    g = np.exp(tile)
    a, b, c = np.moveaxis(g, -1, 0)
    observed = (a != b) | (b != c)
    return (c - a) / (a + c + 2*b), observed


def _probe(raw, start):
    """Two sample directions from dosage variation, no sample or allele labels."""
    x, observed = _contrast(raw[:, start:start+_TILE])
    mean = x.sum(axis=0) / np.maximum(1, observed.sum(axis=0))
    x -= observed * mean
    power = np.einsum('ij,ij->j', x, x)
    # Tied polymorphisms occur frequently with one read. A rounding change
    # in their variance after a sample permutation cannot choose the start.
    peak = np.argmax(power >= power.max() - 32*np.finfo(float).eps*len(raw))
    return power[peak], x[:, peak].copy(), x @ mean, observed.sum(axis=1)


@njit(inline="always")
def _alleles(x, y, z, a, b):
    """Likelihood under two independent ALT draws at frequencies a and b."""
    return x*((1-a)*(1-b)) + z*(a*b) + y*(a*(1-b) + b*(1-a))


@njit(inline="always")
def _counts_given_reads(a, b, y, z, e0, e1, e2, w0, w1, w2):
    """ALT and total copies from each source. w_s e_s is state support."""
    h, k = (1-a)*y + a*z, (1-b)*y + b*z
    return (a * (2*w0*h + w1*k), 2*w0*e0 + w1*e1,
            b * (2*w2*k + w1*h), 2*w2*e2 + w1*e1)


@njit(cache=True, nogil=True)
def _update(raw, frequencies, posterior, lo):
    """EM tile. Average expected ALT and copy counts over class and local source."""
    n = len(raw)
    span = min(_TILE, raw.shape[1] - lo)
    counts = np.zeros((span, 4))
    e = np.empty(3)
    w = np.empty(3)
    for i in range(n):
        for j in range(span):
            g0, g1, g2 = raw[i, lo+j]
            if g0 == g1 == g2:
                continue
            a, b = frequencies[lo+j]
            x, y, z = math.exp(g0), math.exp(g1), math.exp(g2)
            e[0] = _alleles(x, y, z, a, a)
            e[1] = _alleles(x, y, z, a, b)
            e[2] = _alleles(x, y, z, b, b)
            w.fill(0.)
            for k in range(len(_STATE)):
                p = _STATE[k]
                weight = posterior[i, k] / (p[0]*e[0] + p[1]*e[1] + p[2]*e[2])
                for s in range(3):
                    w[s] += p[s] * weight
            terms = _counts_given_reads(a, b, y, z, e[0], e[1], e[2], w[0], w[1], w[2])
            for k in range(4):
                counts[j, k] += terms[k]
    result = (counts[:, ::2] + _PRIOR) / (counts[:, 1::2] + 2*_PRIOR)
    scores = np.zeros((n, len(_STATE)))
    for i in range(n):
        for j in range(span):
            g0, g1, g2 = raw[i, lo+j]
            if g0 == g1 == g2:
                continue
            a, b = result[j]
            x, y, z = math.exp(g0), math.exp(g1), math.exp(g2)
            u = _alleles(x, y, z, a, a)
            v = _alleles(x, y, z, a, b)
            t = _alleles(x, y, z, b, b)
            for k in range(len(_STATE)):
                p = _STATE[k]
                scores[i, k] += math.log(p[0]*u + p[1]*v + p[2]*t)
    return result, scores


def _estimate(raw, map_jobs):
    """Starts from the strongest polymorphism and correlation with pooled dosage."""
    n, m, _ = raw.shape
    if not m:
        # No parameters to estimate. The class prior below still integrates
        # an empty sequence to one for every hypothesized parent pair.
        return np.empty((0, 2)), (), 0, 0.
    tiles = range(0, m, _TILE)
    count, trend = np.zeros(n), np.zeros(n)
    peak = -1.
    for power, vector, contribution, observed in _map(
            map_jobs, partial(_probe, raw), tiles, _contrast_bytes(n)):
        # Absorb roundoff in a tied sum of squared contrasts.
        if power > peak + 32 * np.finfo(float).eps * n:
            peak, first = power, vector
        trend += contribution
        count += observed
    depth = float(np.median(-np.log(np.maximum(.5, m - count) / m)))
    likelihoods = []
    best = -np.inf
    for start in (first, trend):
        weights = np.zeros((n, 6))
        amplitude = np.max(np.abs(start))
        fraction = start / amplitude if amplitude > np.finfo(float).eps * m * 32 else np.zeros(n)
        weights[:, 0], weights[:, 5] = .5*(1-fraction), .5*(1+fraction)
        f = np.full((m, 2), .5)
        previous = -np.inf
        step = 0
        while step < _STEPS:
            step += 1
            scores = np.zeros_like(weights)
            updated = np.empty_like(f)
            for lo, (block, terms) in zip(tiles, _map(
                    map_jobs, partial(_update, raw, f, weights), tiles, 48*n + 64*_TILE), strict=True):
                scores += terms
                updated[lo:lo+len(block)] = block
            f = updated
            objective = float((logsumexp(scores, axis=1) - math.log(6.)).sum()
                              + _PRIOR * np.log(f*(1-f)).sum())
            if objective - previous <= _TOL * max(1., abs(objective)):
                break
            previous = objective
            weights = softmax(scores, axis=1)
        likelihoods.append(objective)
        if objective > best + 32*np.finfo(float).eps*abs(objective):
            best, retained, iterations = objective, f, step
    return retained, tuple(likelihoods), iterations, depth


@njit(inline="always")
def _redraw(p, gap, q):
    """Advance independent gametes in log space, including map plateaus."""
    stay, reset = gap
    for k in range(2):
        i = 2*k
        both = reset + np.logaddexp(p[i], p[i+1])
        p[i] = np.logaddexp(stay + p[i], both + q[1, 0])
        p[i+1] = np.logaddexp(stay + p[i+1], both + q[1, 1])
    for k in range(2):
        both = reset + np.logaddexp(p[k], p[k+2])
        p[k] = np.logaddexp(stay + p[k], both + q[0, 0])
        p[k+2] = np.logaddexp(stay + p[k+2], both + q[0, 1])


@njit(cache=True, nogil=True)
def _chain(emission, gaps, q, lo, hi, filtered, local, read_states):
    """One ordered pair of transmitted types. Each chain is reversible."""
    prior = np.empty(4)
    for s in range(4):
        prior[s] = q[0, s//2] + q[1, s%2]
    p = prior.copy()
    for j in range(lo, hi):
        if j > lo:
            _redraw(p, gaps[j], q)
        for s in range(4):
            p[s] += emission[j, s//2+s%2]
            if read_states:
                filtered[j, s] = p[s]
    total = np.logaddexp(np.logaddexp(p[0], p[3]), np.logaddexp(p[1], p[2]))
    if read_states:
        # Forward includes the focal observation, reverse excludes it.
        # Subtract one stationary prior to obtain the full joint evidence.
        p[:] = prior
        for j in range(hi-1, lo-1, -1):
            for s in range(4):
                state = s//2+s%2
                if math.isfinite(prior[s]):
                    joint = filtered[j, s] + (p[s] - prior[s])
                    local[j, state] = np.logaddexp(local[j, state], joint)
                p[s] += emission[j, state]
            if j > lo:
                _redraw(p, gaps[j], q)
    return total


@njit(cache=True, nogil=True)
def _linked(raw, f, gaps, grid, units, i):
    """Integrate one sample over all classes, including both AB orientations."""
    m = len(f)
    emission = np.empty((m, 3))
    for j in range(m):
        a, b = f[j]
        x, y, z = raw[i, j]
        if x == y == z:
            emission[j, :] = x
        else:
            x, y, z = math.exp(x), math.exp(y), math.exp(z)
            emission[j, 0] = math.log(_alleles(x, y, z, a, a))
            emission[j, 1] = math.log(_alleles(x, y, z, a, b))
            emission[j, 2] = math.log(_alleles(x, y, z, b, b))
    filtered = np.empty((m, 4))
    local = np.full((m, 3), -np.inf)
    evidence = np.empty((len(units)+1, len(grid), len(grid)))
    own = np.full(len(evidence), -np.inf)
    for a in range(len(grid)):
        for b in range(a, len(grid)):
            sample = bool(grid[a, 2]) and bool(grid[b, 2])
            q = np.empty((2, 2))
            q[0], q[1] = grid[a, :2], grid[b, :2]
            for u in range(len(evidence)):
                lo, hi = (0, m) if u == 0 else (units[u-1, 0], units[u-1, 1])
                ll = _chain(emission, gaps, q, lo, hi, filtered, local, sample and u == 0)
                evidence[u, a, b] = evidence[u, b, a] = ll
                if sample:
                    own[u] = np.logaddexp(own[u], ll)
    occupied = np.zeros(3)
    imbalance = np.zeros(m)
    for j in range(m):
        # Normalize each smoothed row so opposing scan orders on a long
        # chromosome cannot perturb a sampled slot's total probability.
        a, b, c = local[j]
        normal = np.logaddexp(np.logaddexp(a, c), b)
        for s in range(3):
            local[j, s] -= normal
            probability = math.exp(local[j, s])
            occupied[s] += probability
            imbalance[j] += (s-1)*probability
    for u in range(len(evidence)):
        evidence[u] -= own[u] - math.log(len(_CLASSES))
    return local, evidence, occupied, imbalance


def _messages(raw, f, intervals, units, map_jobs):
    n, m, _ = raw.shape
    # The preliminary fit only needs the six classes. For the family
    # fit include a transmitted mean of 1/4 or 3/4 from backcross parents.
    types = np.unique(_CLASSES)
    grid = types if units is None else np.unique(_CLASSES.mean(axis=1))
    if units is None:
        units = np.empty((0, 2), dtype=np.int64)
    with np.errstate(divide="ignore"):
        gaps = np.stack((-2*intervals, np.log(-np.expm1(-2*intervals))), axis=1)
        law = np.log(np.stack((1.-grid, grid), axis=1))
    worker = partial(_linked, raw, f, gaps, np.column_stack((law, np.isin(grid, types))), units)
    local = np.empty_like(raw)
    composition = np.empty((n, len(units)+1, len(grid), len(grid)))
    occupied = np.empty((n, 3))
    imbalance = np.zeros(m)
    results = _map(map_jobs, worker, range(n), _linked_bytes(m, len(units)))
    for i, (state, block, counts, contrast) in enumerate(results):
        imbalance += contrast
        local[i], composition[i], occupied[i] = state, block, counts
    classes = np.searchsorted(grid, _CLASSES)
    support = composition[:, 0, classes[:, 0], classes[:, 1]]
    support -= logsumexp(support, axis=1, keepdims=True)
    latent = (grid[None, :] == _CLASSES.mean(axis=1)[:, None]).astype(float)
    return local, composition, latent, support, occupied, imbalance


@njit(cache=True, nogil=True)
def _refine(raw, f, local, lo):
    """Frequency EM given a fixed leave-site-out state law for each sample.

    Removing the focal likelihood from the smoothed posterior yields the
    evidence from the rest of the chromosome. Its arbitrary normalization
    cancels from the expected allele counts. No extra ancestry iterations.
    """
    span = min(_TILE, len(f)-lo)
    refined = np.empty((span, 2))
    work = np.empty((len(raw), 6))
    longest = 0
    unfinished = 0
    for j in range(lo, lo+span):
        a, b = f[j]
        count = 0
        for i in range(len(raw)):
            g0, g1, g2 = raw[i, j]
            if g0 == g1 == g2:
                continue
            x, y, z = math.exp(g0), math.exp(g1), math.exp(g2)
            work[count, 0], work[count, 1], work[count, 2] = x, y, z
            work[count, 3] = math.exp(local[i,j,0]) / _alleles(x, y, z, a, a)
            work[count, 4] = math.exp(local[i,j,1]) / _alleles(x, y, z, a, b)
            work[count, 5] = math.exp(local[i,j,2]) / _alleles(x, y, z, b, b)
            count += 1
        step = 0
        while step < _STEPS:
            step += 1
            alt_a = alt_b = _LOCAL_PRIOR
            total_a = total_b = 2*_LOCAL_PRIOR
            for i in range(count):
                x, y, z, u, v, t = work[i]
                e0 = _alleles(x, y, z, a, a)
                e1 = _alleles(x, y, z, a, b)
                e2 = _alleles(x, y, z, b, b)
                inv = 1./(u*e0 + v*e1 + t*e2)
                x0, n0, x1, n1 = _counts_given_reads(a, b, y, z, e0, e1, e2, u*inv, v*inv, t*inv)
                alt_a += x0
                total_a += n0
                alt_b += x1
                total_b += n1
            first, second = alt_a/total_a, alt_b/total_b
            delta = max(abs(first-a), abs(second-b))
            a, b = first, second
            if delta < 1.e-7:  # absolute ALT probability, below sampling resolution
                break
        else:
            unfinished += 1
        longest = max(longest, step)
        refined[j-lo, 0], refined[j-lo, 1] = a, b
    return refined, longest, unfinished


def _condition(raw, f, intervals, map_jobs):
    local = _messages(raw, f, intervals, None, map_jobs)[0]
    worker = partial(_refine, raw, f, local)
    longest = unfinished = 0
    updated = np.empty_like(f)
    tiles = range(0, len(f), _TILE)
    for lo, (block, steps, pending) in zip(tiles, _map(
            map_jobs, worker, tiles, 48*len(raw) + 16*_TILE + 4096), strict=True):
        updated[lo:lo+len(block)] = block
        longest = max(longest, steps)
        unfinished += pending
    return updated, longest, unfinished


@njit(cache=True, nogil=True)
def _expand(raw, local, config, lo, hi, members, slots):
    """Tile the 55 symmetric parent pairs and sampled slot posteriors.

    Write the child's state posterior r as common * prior + extra with
    the largest common mass possible. For the common part the four
    gametes are equally likely. For the extra part use only transmissions
    producing that state, averaging over any unresolved orientation.
    If the state cannot be supplied, retain the fresh marginal. Never
    renormalize an incompatible pair onto its tiny supported remainder.

    A transmitted genotype g in state s contributes GL(g) / E(GL|s).
    The denominator removes the focal likelihood already included in
    the block evidence. Restore the pooled marginal for a common scale.
    """
    child = np.empty((len(members), hi-lo, len(_GAMETES)))
    sampled = np.empty((len(slots), hi-lo, len(_DOSAGE)))
    source = np.empty(3)
    # The 55 pairs share just six distributions over child ancestry.
    weights = np.empty((len(_PROFILES), 9))
    fresh = np.empty(len(_PROFILES))
    message = np.empty(3)
    extra = np.empty(3)
    excess = np.empty(3)
    for i in range(len(members) + len(slots)):
        named = i >= len(members)
        sample = slots[i-len(members)] if named else members[i]
        for offset in range(hi-lo):
            j = lo+offset
            a, b, p = config[j, 0], config[j, 1], config[j, 2]
            g = raw[sample, j]
            if not named and g[0] == g[1] == g[2]:
                child[i, offset] = g[0]
                continue
            x, y, z = math.exp(g[0]), math.exp(g[1]), math.exp(g[2])
            source[0] = _alleles(x, y, z, a, a)
            source[1] = _alleles(x, y, z, a, b)
            source[2] = _alleles(x, y, z, b, b)
            if named:
                for s in range(3):
                    message[s] = local[sample, j, s] - math.log(source[s])
                for h in range(len(_DOSAGE)):
                    sampled[i-len(members), offset, h] = (message[_SOURCE[h]] + g[_DOSAGE[h]]
                                                         + config[j, 3+h])
            else:
                background = g[0] if p == 0. else g[2] if p == 1. else math.log(_alleles(x, y, z, p, p))
                for s in range(3):
                    message[s] = local[sample, j, s] - _LOG_BASE[s]
                log_common = min(message[0], message[1], message[2])
                common = math.exp(log_common)
                for s in range(3):
                    gap = message[s] - log_common
                    excess[s] = -math.expm1(-gap) if gap > _RESOLUTION else 0.
                    extra[s] = math.exp(local[sample, j, s]) * excess[s]
                # Normalize once, including terms represented in log space.
                background -= math.log(common + extra[0] + extra[1] + extra[2])
                for profile in range(len(_PROFILES)):
                    fresh[profile] = 0.
                    for s in range(3):
                        count = _MULTIPLICITY[profile, s]
                        if not count:
                            fresh[profile] += extra[s]
                            continue
                        w = (.25*common + extra[s]/count) / source[s]
                        weights[profile, 3*s] = w*x
                        weights[profile, 3*s+1] = w*y
                        weights[profile, 3*s+2] = w*z
                for k in range(len(_GAMETES)):
                    profile = _PROFILE[k]
                    values = weights[profile]
                    h, t, u, v = _GAMETES[k]
                    total = fresh[profile] + values[h] + values[t] + values[u] + values[v]
                    if total >= _NORMAL:
                        log_ratio = math.log(total)
                    else:
                        # Recover the same mixture in logs when all
                        # allowed dosages are beyond exponential range.
                        log_ratio = -np.inf
                        for s in range(3):
                            log_extra = local[sample, j, s] + np.log(excess[s])
                            count = _MULTIPLICITY[profile, s]
                            if not count:
                                log_ratio = np.logaddexp(log_ratio, log_extra)
                                continue
                            w = np.logaddexp(log_common - math.log(4.), log_extra - math.log(count))
                            for r in _GAMETES[k]:
                                if r//3 == s:
                                    term = w + g[r%3] - math.log(source[s])
                                    log_ratio = np.logaddexp(log_ratio, term)
                    child[i, offset, k] = background + log_ratio
    return child, sampled


def _laws(raw, pooled, f, intervals, unit, map_jobs):
    local, blocks, types, support, occupied, imbalance = _messages(raw, f, intervals, unit, map_jobs)
    # With mixed ancestry the two alleles have distinct sources. Homozygous
    # ancestry and heterozygous dosage instead permit both orders.
    allele = f[:, _COPIES//2]
    probability = np.prod(np.where(_COPIES % 2, allele, 1.-allele), axis=2)
    probability[:, (_SOURCE != 1) & (_DOSAGE == 1)] *= 2.
    with np.errstate(divide="ignore"):
        config = np.column_stack((f, pooled, np.log(probability)))
        latent = np.log(_STATE[:, None, _SOURCE] * probability[None])
    # Distinct classes can transmit the same type. Add their weights
    # before any exponentiation. A candidate unlikely in isolation may
    # become likely once all siblings are considered.
    sampled = np.column_stack([logsumexp(support[:, column > 0], axis=1) for column in types.T])
    # Source exchange must reverse the order of the whole role axis.
    # Break ties of mean ancestry by the difference between homologues,
    # oriented by the strongest cohort imbalance in local ancestry.
    size = np.abs(imbalance).max(initial=0.)
    direction = 0.
    if size > _RESOLUTION*len(raw):
        direction = np.sign(imbalance[np.argmax(np.abs(imbalance) >= size-_RESOLUTION*len(raw))])
    spread = _CLASSES[:, 1] - _CLASSES[:, 0]
    role_axis = 2*types.argmax(axis=1) + direction*spread
    laws = FamilyLaws(raw, latent, local, blocks, types, sampled, _DOSAGE, config, _expand, role_axis)
    return laws, (np.exp(support), occupied)


def fit_sources(loglik, frequencies, intervals, unit, *, populations=1, map_jobs=None, progress=None) -> SourceFit:
    """Condition a family fit on one or two specified source populations.

    loglik[sample,site,ALT dosage] is finite with maximum zero, flat if
    missing. frequencies[site] is the pooled ALT frequency. intervals[site]
    in Morgans precede the marker, +inf at every chromosome start. unit
    contains disjoint half-open support ranges. The ordered map schedules
    independent site tiles and samples within the caller's worker grant.
    """
    if isinstance(populations, (bool, np.bool_)) or populations not in (1, 2):
        raise ValueError("specify one or two source populations")
    pooled = np.asarray(frequencies, dtype=float)
    if populations == 1:
        laws = one_source(loglik, pooled)
        shares = np.ones((len(laws.child), 1))
        return SourceFit(laws, pooled[:, None], np.zeros((1, 2)), shares, shares, (),
                         0, 0, None, 0., 0., 0., ())
    raw = readonly(loglik, float)
    if raw.ndim != 3 or raw.shape[2] != 3 or not raw.shape[0]:
        raise ValueError("expected log likelihoods [sample, site, 3] for at least one sample")
    m = raw.shape[1]
    if pooled.shape != (m,) or not np.all((0. <= pooled) & (pooled <= 1.)):
        raise ValueError("expected one pooled ALT frequency per site")
    intervals = np.asarray(intervals, dtype=float)
    if intervals.shape != (m,) or (m and intervals[0] != np.inf) or not np.all(intervals >= 0.):
        raise ValueError("expected a nonnegative Morgan gap before each site, +inf at contig starts")
    spans = np.asarray(unit)
    if not spans.size:
        spans = np.empty((0, 2), dtype=np.int64)
    if (spans.ndim != 2 or spans.shape[1] != 2 or spans.dtype.kind not in "iu"
            or np.any(spans[:, 0] > spans[:, 1]) or np.any(spans[:, 1] > m)
            or np.any(spans < 0) or np.any(spans[1:, 0] < spans[:-1, 1])):
        raise ValueError("expected ordered disjoint support ranges [lo, hi)")
    progress = progress or FamilySteps()
    f, likelihoods, steps, depth = progress.finish("frequencies", _estimate, raw, map_jobs)
    f, refinements, unfinished = progress.finish("conditional", _condition, raw, f, intervals, map_jobs)
    laws, (support, occupied) = _laws(raw, pooled, f, intervals,
                                     np.require(spans, np.int64, ('C', 'W')), map_jobs)
    stationary = support @ _STATE
    shares = occupied / m if m else stationary
    warnings = []
    # At a heterozygote under balanced Poisson sampling, both alleles
    # have at least one read with probability (1-exp(-depth/2))².
    if not m:
        warnings.append("No selected sites. All source states and parent types retain only prior support.")
    elif (-math.expm1(-depth/2))**2 < .5:
        warnings.append("Low depth. Even balanced sampling would miss an allele at most heterozygotes.")
    if min(support[:, 0].max(), support[:, -1].max()) <= .5:
        warnings.append("One or both pure sources lack a majority-supported representative. "
                        "Source frequencies and ancestry may be poorly identified.")
    if steps == _STEPS or unfinished:
        warnings.append(f"Source frequency fit reached its iteration limit. "
                        f"{unfinished} site refinements unresolved.")
    # Between-source mismatch minus mean within-source mismatch equals
    # (a-b)². Family structure alone can predict held-out markers better
    # than one source, even when this excess is small. Only warn.
    excess = float(np.mean((f[:, 0]-f[:, 1])**2)) if m else 0.
    within = float(np.mean(np.sum(f*(1-f), axis=1))) if m else 0.
    if m and excess <= within:
        warnings.append("Weak separation. Within-source diversity equals or exceeds excess "
                        "mismatch between sources. Apparent sources may reflect families.")
    difference = float(np.mean(np.abs(f[:, 0] - f[:, 1]))) if m else 0.
    return SourceFit(laws, f, _CLASSES, shares, stationary, likelihoods, steps, refinements,
                     depth, difference, excess, within, tuple(warnings))


def agreement_storage(n):
    """One contraction tile or all comparisons, whichever is smaller."""
    from .family_model import _TILE_BYTES
    return min(_TILE_BYTES, 8*(n*(n-1)//2))


def _middle(batches, room):
    """Exact median and mean with a bounded buffer and replayable tiles.

    Narrow an overflowing selection by one 16-bit digit per pass. If
    the two central ranks land in distinct buckets they are the nearest
    points on either side of the dividing value. Never round a cosine.
    """
    scratch = np.empty(room//8)
    lower, upper = -np.inf, np.inf
    sign = np.uint64(1 << 63)
    total = 0.
    ranks = None
    prefix = 0
    for shift in (48, 32, 16, 0):
        counts = np.zeros(65536, np.int64)
        used = 0
        for x in batches():
            if ranks is None:
                total += float(x.sum())
            else:
                x = x[(x >= lower) & (x < upper)]
            if used + len(x) <= len(scratch):
                scratch[used:used+len(x)] = x
            else:
                # IEEE binary64 orders positives by bits and negatives
                # in reverse. Put the entire negative half first.
                for values in ((scratch[:used], x) if used <= len(scratch) else (x,)):
                    for j in range(0, len(values), len(counts)):
                        # Canonicalize signed zero before selecting a digit.
                        z = (values[j:j+len(counts)] + 0.).view(np.uint64)
                        ordered = np.where(z < sign, z ^ sign, ~z)
                        np.add.at(counts, (ordered >> np.uint64(shift)).astype(np.uint16), 1)
            used += len(x)
        if ranks is None:
            if not used:
                return 0., 0.
            mean = total/used
            ranks = np.array([(used-1)//2, used//2])
        if used <= len(scratch):
            chosen = scratch[:used]
            chosen.partition(ranks)
            return float(chosen[ranks].mean()), mean

        def edge(value):
            code = np.uint64(value)
            return (code ^ sign if code >= sign else ~code).view(np.float64)

        cumulative = counts.cumsum()
        a, b = map(int, np.searchsorted(cumulative, ranks, side="right"))
        # The digits above this one are common to the active range.
        base = prefix
        prefix = base | (a << shift)
        lower = edge(prefix)
        if a != b:
            split = edge(base | (b << shift))
            left, right = -np.inf, np.inf
            for x in batches():
                left = max(left, x[x < split].max(initial=-np.inf))
                right = min(right, x[x >= split].min(initial=np.inf))
            return .5*(left+right), mean
        if not shift:
            return float(lower), mean
        upper = edge(prefix + (1 << shift))
        ranks -= cumulative[a] - counts[a]


def frequency_weight(raw, *, map_jobs=None):
    """Fraction of pooled frequency contrast used for a common founder population.

    The mean pairwise agreement includes relatives' excess covariance.
    Estimate the background by the median, assuming relatives are a
    minority of comparable pairs. Normalize both lengths on exactly the
    shared observations. Each pair has one vote, with no self-pairs.
    Nonpositive background or no comparable pairs cannot identify a
    positive fraction of common variation to remove.
    """
    n, m = raw.shape[:2]
    signal = np.empty((n, m))
    seen = np.empty_like(signal)
    scratch = _contrast_bytes(n)

    def project(lo):
        x, observed = _contrast(raw[:, lo:lo+_TILE])
        signal[:, lo:lo+_TILE] = x
        seen[:, lo:lo+_TILE] = observed

    for _ in _map(map_jobs, project, range(0, m, _TILE), scratch):
        pass
    square = signal * signal

    def agreements(lo):
        hi = min(n, lo + _TILE)
        dot = signal[lo:hi] @ signal[:hi].T
        norm = square[lo:hi] @ seen[:hi].T
        norm *= seen[lo:hi] @ square[:hi].T
        valid = (norm > 0.) & (np.arange(hi) < np.arange(lo, hi)[:, None])
        return dot[valid] / np.sqrt(norm[valid])

    def batches():
        return _map(map_jobs, agreements, range(1, n, _TILE), scratch)

    typical, mean = _middle(batches, agreement_storage(n))
    return typical / mean if _RESOLUTION < typical < mean else 1.
