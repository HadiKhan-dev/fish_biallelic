"""From raw dosage evidence to copy predictions and a conditional outlier pilot.

All likelihoods are natural logs on the supplied scale. A cell has three
entries in ALT dosage order. A cohort is a probability vector in the same
order, fitted without the recipient. The caller owns bounded sample or
block batches, the configured map and any independent prediction fits.
These calculations never inspect truth, GT, sample IDs or family labels.
"""

import hashlib
import heapq
import math
from dataclasses import dataclass
from math import asin, cos, exp, log, log1p, pi, sin, sqrt
from operator import index

import numpy as np
from numba import njit
from scipy.special import expit, logit

from ._arrays import real_array
from .dosages import exclusion_groups

UNCALLED = -1
UNEXPLAINED = -2


def _probabilities(values, name):
    p = real_array(values, name)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError(f"{name} must contain finite probabilities")
    return p


def _dosages(p):
    if p.shape[-1:] != (3,) or not np.allclose(p.sum(axis=-1), 1., rtol=0., atol=1e-10):
        raise ValueError("expected three jointly normalized dosage probabilities")
    return p


def _inputs(log_gl, cohort):
    gl = real_array(log_gl, "raw log likelihoods")
    if (gl.shape[-1:] != (3,) or not np.all(gl < math.inf)
            or not np.all(np.isfinite(gl).any(axis=-1))):
        raise ValueError("each log likelihood triple needs finite support or -inf for impossible dosages")
    q = _dosages(_probabilities(cohort, "cohort"))
    return gl, np.broadcast_to(q, gl.shape)


def _project(likelihood, probability):
    """Log marginal over dosages. Reduce the homozygotes first under either allele coding."""
    with np.errstate(divide="ignore"):
        a, b, c = np.moveaxis(likelihood + np.log(probability), -1, 0)
    answer = np.logaddexp(np.logaddexp(a, c), b)
    # Exact neutral evidence, including when the unit sum has rounded.
    flat = (likelihood[..., 0] == likelihood[..., 1]) & (likelihood[..., 0] == likelihood[..., 2])
    return np.where(flat, likelihood[..., 0], answer)


def _mix(first, second, rate):
    with np.errstate(divide="ignore"):
        answer = np.logaddexp(first + np.log1p(-rate), second + np.log(rate))
    return np.where(first == second, first, answer)


def _redraw(gl, background, rate, skew):
    """One whole-genotype redraw on raw or background-centered logs."""
    rate = np.broadcast_to(_probabilities(rate, "outlier"), gl.shape[:-1])
    mixed = _mix(gl, background, rate[..., None])
    if skew is not None:
        # Only a retained heterozygote has a copy preference. Its
        # posterior weight vanishes for an impossible heterozygote.
        het = mixed[..., 1]
        with np.errstate(divide="ignore", under="ignore"):
            retained = np.log1p(-rate) + gl[..., 1]
            skew = skew * np.exp(retained - np.where(np.isfinite(het), het, 0.))
    return mixed, skew


# Mixture fractions and neutral likelihood ratios are indistinguishable
# below the resolution used for carrier support and numerical ties.
_MIX_TOLERANCE = 1.e-10


def mixture_fraction(ratios, counts=1.):
    """Concave mixture MLE on log ratios, optionally grouped by multiplicity.

    Endpoint derivatives need only their signs. Evaluate the bounded
    contrast inside the interval so a saturated tail requires no pole.
    """
    with np.errstate(over="ignore"):
        if (counts*np.expm1(ratios)).sum() <= 0.:
            return 0.
        if (counts*np.expm1(-ratios)).sum() <= 0.:
            return 1.
    lo, hi = 0., 1.
    contrast = np.tanh(.5 * ratios)
    # A bisection interval narrower than the score round-off convention.
    while hi - lo > _MIX_TOLERANCE:
        mid = (lo + hi) / 2.
        if np.sum(counts*contrast / (1. + (2 * mid - 1.) * contrast)) > 0.:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.


# Under e=sin(angle)^2 the arcsine measure is uniform. Forty-eight
# Legendre points on the occupied interval agree with exact moments
# within 1e-9 even on the concentrated 10,000-library controls.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(48)
_NODES = .5*(_NODES + 1.)
_WEIGHTS = .5*_WEIGHTS


@njit
def _density(a, b, keep, redraw, weight):
    """Compensate for long products close to the mode."""
    value = error = 0.
    for i in range(len(a)):
        term = weight[i]*log(keep*a[i] + redraw*b[i]) - error
        updated = value + term
        error = (updated-value) - term
        value = updated
    return value


@njit
def _limits(a, b, weight, heaviest, samples):
    """Bracket all measurement-group deletions with one concave log likelihood.

    At distance at least d=1/(N+1) from both endpoints, eliminating
    a group of mass h increases the scaled product by at most d**(-h).
    On the omitted tail the remaining product is at most another
    factor exp(1) larger than at the cut, by concavity (or the
    corresponding endpoint product bound). The integral has at least
    order d times the peak mass. Cutting 32-(h+1) log d nats below a
    lower bound to the peak loses less than 2e-13 relatively.
    """
    left, right = 0., 1.
    # One binary64 mantissa suffices. A tangent supplies an upper
    # bound on the gain from continuing toward either endpoint.
    for _ in range(53):
        t = .5*(left+right)
        if t <= left or t >= right:
            t = left if right >= 1. else right
            break
        slope = 0.
        for i in range(len(a)):
            slope += weight[i]*(b[i]-a[i])/((1.-t)*a[i]+t*b[i])
        if slope > 0.:
            if (1.-t)*slope <= 1.:
                break
            left = t
        else:
            if -t*slope <= 1.:
                break
            right = t

    d = 1./(samples+1.)
    floor = _density(a, b, 1.-t, t, weight) - 32. + (heaviest+1.)*log(d)
    lower, upper = 0., 1.
    for side in range(2):
        outside, inside = float(side), t
        for _ in range(53):
            u = .5*(outside+inside)
            if not 0. < u < 1.:
                break
            if _density(a, b, 1.-u, u, weight) < floor:
                outside = u
            else:
                inside = u
            # A loose upper bracket suffices for quadrature.
            if abs(outside-t) <= 1.125*abs(inside-t):
                break
        if d <= outside <= 1.-d:
            if side:
                upper = outside
            else:
                lower = outside
    return asin(sqrt(lower)), asin(sqrt(upper))


@njit(cache=True, nogil=True)
def _integrate(values, factors, incidence, weight, order, cuts):
    """One shared arcsine nuisance fraction per marker when discordant.

    Each entry is log(clean/alternative). Raise the complete conditional
    library term to its precision, after mixing the two count laws.
    With a nonempty factors output
    integrate the per-marker likelihood against the clean atom. Otherwise
    overwrite each cell with the mean fraction outside its measurement group.

    Both passes stream the same scaled quadrature. Extra storage is
    linear in libraries per worker, with no node axis per library.
    """
    n = values.shape[1]
    a, b, prefix = np.empty(n), np.empty(n), np.empty(n)
    power, ends = np.empty(n), np.empty_like(cuts)
    keep, redraw, mass = np.empty_like(_NODES), np.empty_like(_NODES), np.empty_like(_NODES)
    prior = log(incidence)-log1p(-incidence) if 0. < incidence < 1. else 0.
    heaviest = 1.
    for k in range(len(cuts)-1):
        total = 0.
        for r in range(cuts[k], cuts[k+1]):
            total += weight[order[r]]
        heaviest = max(heaviest, total)
    exclusive, density = np.empty_like(mass), np.empty_like(mass)
    for s in range(len(values)):
        total = 0.
        # Missing and neutral factors are identically one for every
        # fraction. Keep the original sample count and group weights
        # in the brackets. Even an empty group gets a prediction.
        used = 0
        ends[0] = 0
        for k in range(len(cuts)-1):
            prefix[k] = total
            for row in range(cuts[k], cuts[k+1]):
                i = order[row]
                x = values[s, i]
                if not weight[i] or not x:
                    continue
                a[used], b[used] = exp(min(x, 0.)), exp(min(-x, 0.))
                power[used] = weight[i]
                total += weight[i]*min(x, 0.)
                used += 1
            ends[k+1] = used
        lo, hi = _limits(a[:used], b[:used], power[:used], heaviest, n)
        peak = -np.inf
        for j in range(len(mass)):
            theta = lo + _NODES[j]*(hi-lo)
            u, v = sin(theta)**2, cos(theta)**2
            if u < v:
                v = 1.-u
            else:
                u = 1.-v
            keep[j], redraw[j] = v, u
            mass[j] = _density(a[:used], b[:used], v, u, power[:used])
            peak = max(peak, mass[j])
        scale = moment = 0.
        for j in range(len(mass)):
            density[j] = mass[j]-peak
            mass[j] = _WEIGHTS[j]*exp(density[j])
            scale += mass[j]
            moment += redraw[j]*mass[j]
        offset = peak + log(2.*(hi-lo)/pi)
        if factors.size:
            factors[s] = log(scale) + offset - total
            continue

        # Interior nodes have positive denominators. The clean atom
        # uses exclusive sums, including when one term is -infinity.
        suffix = 0.
        for k in range(len(cuts)-2, -1, -1):
            start, stop = ends[k], ends[k+1]
            z = first = delta = 0.
            if start == stop:
                z, first = scale, moment
            elif stop-start == 1:
                # The single reciprocal always fits at an interior node.
                for j in range(len(mass)):
                    factor = keep[j]*a[start]+redraw[j]*b[start]
                    w = mass[j]/(factor if power[start] == 1. else factor**power[start])
                    z += w
                    first += redraw[j]*w
            else:
                # Remove the entire group from the same node products.
                # Several reciprocals can overflow, so recenter in logs.
                delta = -np.inf
                for j in range(len(mass)):
                    val = density[j]
                    for p in range(start, stop):
                        val -= power[p]*log(keep[j]*a[p]+redraw[j]*b[p])
                    exclusive[j] = val
                    delta = max(delta, val)
                for j in range(len(mass)):
                    w = _WEIGHTS[j]*exp(exclusive[j]-delta)
                    z += w
                    first += redraw[j]*w
            odds = log(z) + offset + delta - (prefix[k]+suffix)
            post = incidence
            if 0. < incidence < 1.:
                t = odds + prior
                u = exp(-abs(t))
                post = (1. if t >= 0. else u)/(1.+u)
            for row in range(cuts[k], cuts[k+1]):
                p = order[row]
                if weight[p]:
                    suffix += weight[p]*min(values[s, p], 0.)
                values[s, p] = post*(first/z)


def marker_incidence(factors):
    """Fit the chance of discordance from one log Bayes factor per marker.

    A Beta(1,2) prior adds one clean observation, keeping an unidentified
    mixture at zero. A neutral marker supplies no evidence either way.
    """
    return mixture_fraction(np.r_[factors[np.abs(factors) > _MIX_TOLERANCE], -np.inf])


def _weights(precision, n):
    if precision is None:
        return np.ones(n), None
    return np.require(precision.weight, requirements=("C", "W")), precision.component


def _rates(log_ratio, map_work=map, *, precision=None):
    """Consume a site × library working matrix. Return incidence and cell means."""
    rows, n = log_ratio.shape
    weight, components = _weights(precision, n)
    groups = exclusion_groups(n, components)
    # Work in marker tiles of roughly 8,192 cells. Keep all libraries
    # for a marker on one worker for both sides of the reduction.
    step = max(1, 8192//max(1, n))
    starts = range(0, rows, step)
    factors = np.empty(rows)
    empty = np.empty(0)

    def estimate(start):
        part = slice(start, start+step)
        _integrate(log_ratio[part], factors[part], 0., weight, *groups)

    def omit(start):
        _integrate(log_ratio[start:start+step], empty, incidence, weight, *groups)

    for _ in map_work(estimate, starts):
        pass
    incidence = marker_incidence(factors)
    if incidence > 0.:
        for _ in map_work(omit, starts):
            pass
    else:
        log_ratio.fill(0.)
    return incidence, log_ratio


@dataclass(frozen=True)
class ObservationLaw:
    """Mixed dosage logs [...,3] and log of the raw cohort projection [...] for centering."""

    log_likelihood: np.ndarray
    log_background: np.ndarray


def observation_law(log_gl, cohort, *, outlier=0., misread=0., loss=0.) -> ObservationLaw:
    """Return new arrays, preserving the scale of the input raw log GLs [...,3].

    Each retained homologue flips its apparent allele once per cell with
    scalar probability misread, independently of the other homologue. The
    outlier branch instead draws a genotype from cohort. Both then undergo
    signed heterozygote loss (+ALT, −REF) before base errors. Outlier and
    loss broadcast over cells. Use zero loss until a latent cohort law that
    has not already absorbed the loss is available. Local copying errors
    alter the prior over paths, never this per-cell channel.
    """
    raw, q = _inputs(log_gl, cohort)
    d = float(misread)
    rate = np.broadcast_to(_probabilities(outlier, "outlier"), raw.shape[:-1])
    m = np.broadcast_to(real_array(loss, "loss"), raw.shape[:-1])
    if not 0 <= d < .5 or not np.all(np.abs(m) <= 1.):
        raise ValueError("misread must be in [0, 0.5) and signed loss in [-1, 1]")
    apparent = raw.copy()
    survivor = np.where(m > 0, raw[..., 0], raw[..., 2])
    apparent[..., 1] = _mix(raw[..., 1], survivor, np.abs(m))
    background = _project(apparent, q)
    retain, one, both = (1 - d)**2, d * (1 - d), d**2
    channel = np.array([[retain, 2 * one, both], [one, retain + both, one], [both, 2 * one, retain]])
    retained = _project(apparent[..., None, :], channel)
    return ObservationLaw(_mix(retained, background[..., None], rate[..., None]), background)


def _independent(first, second):
    return np.stack(((1 - first) * (1 - second), first * (1 - second) + second * (1 - first),
                     first * second), axis=-1)


def independent_background(alt_frequency):
    """Dosage law on two independently drawn background tracks, given their ALT frequency."""
    f = _probabilities(alt_frequency, "ALT frequency")
    return _independent(f, f)


def _copy_background(background):
    """The joint dosage law and the ALT marginal of a single unknown copy."""
    q = _dosages(_probabilities(background, "copy background"))
    return q, q[..., 2] + .5*q[..., 1]


def copy_dosage(first, second, background, *, same_row=False):
    """Predict the true dosage for one pair of alleles at each site.

    Broadcast 0/1, UNCALLED (unresolved allele of a named row) or
    UNEXPLAINED (no row) against background [...,3]. An uncalled allele
    has a symmetric minimax prior, shared when both copies refer to the
    same row. The background gives the joint law for two absent copies,
    or the allele marginal for one. Supply the cohort law in discovery.
    Independent painting tracks instead imply independent_background(f).
    Do not multiply independent cell marginals to integrate a shared
    unknown allele over several carriers.
    """
    q, f = _copy_background(background)
    a, b, shared, f = np.broadcast_arrays(first, second, same_row, f)
    if (shared.dtype.kind != "b" or any(x.dtype.kind not in "iu" or np.any((x < -2) | (x > 1))
                                        for x in (a, b))
            or np.any(shared & ((a != b) | (a == UNEXPLAINED)))):
        raise ValueError("expected copy alleles and consistent named-row identity")

    def alt(x):
        return np.where(x == UNEXPLAINED, f, np.where(x == UNCALLED, .5, x))

    law = _independent(alt(a), alt(b))
    law = np.where((shared & (a == UNCALLED))[..., None], (.5, 0., .5), law)
    return np.where(((a == UNEXPLAINED) & (b == UNEXPLAINED))[..., None], q, law)


def starting_copy_mass(samples):
    """Prior mass for one unseen copy among 2N before any block supplies support."""
    n = float(samples)
    if not math.isfinite(n) or n <= 0:
        raise ValueError("need positive sample exposure to initialize a copy process")
    # A partially observed measurement group need not deliver one full
    # unit on this block. Keep at least the original single diploid prior.
    return .5 / max(1., n)


@dataclass(frozen=True)
class CopySupport:
    """Fractional unexplained count among exposed sample-block homologues."""

    unexplained: float
    copies: float

    @property
    def mass(self):
        """Jeffreys mean, used as a working share even for fractional counts."""
        return (self.unexplained + .5) / (self.copies + 1)

    @classmethod
    def pool(cls, blocks):
        """Pool before adding the half-count. No exposed copies gives the prior mean."""
        blocks = tuple(blocks)
        return cls(math.fsum(b.unexplained for b in blocks), sum(b.copies for b in blocks))


def copy_support(unexplained, observed, *, weights=None) -> CopySupport:
    """One block's unexplained counts [N,L] in [0,2] and boolean observation mask.

    Each sample with observations contributes two copies in total. Average
    its expected absent copies over observed sites, ignoring unobserved ones.
    """
    x = real_array(unexplained, "unexplained copies")
    seen = np.asarray(observed)
    if (x.ndim != 2 or seen.shape != x.shape or seen.dtype.kind != "b"
            or not np.all((0 <= x) & (x <= 2))):
        raise ValueError("expected [sample,site] absent copies in [0,2] and boolean mask")
    n = seen.sum(axis=1)
    active = n > 0
    count = x.sum(axis=1, where=seen)[active] / n[active]
    weight = np.ones(len(count)) if weights is None else weights[active]
    return CopySupport(math.fsum(weight*count), 2*math.fsum(weight))


def pilot_blocks(midpoints_bp_by_contig, *, budget, minimum=1):
    """Sample configured-map blocks independent of processing order.

    Supply increasing physical midpoints in bp per contig and an explicit
    run budget in blocks. Reserve up to minimum per contig, apportion the
    remaining budget by block count and largest remainders. If the minima
    are infeasible, apportion over the minima. Return ascending zero-based
    block indices. Positions keep unrelated local edits from rekeying all
    later blocks. O(blocks log(budget+2)) work. O(contigs + budget)
    retained state plus a temporary validation pass over one contig.
    """
    budget, minimum = index(budget), index(minimum)
    if min(budget, minimum) < 0:
        raise ValueError("pilot block counts must be nonnegative")
    sizes = {c: len(mids) for c, mids in midpoints_bp_by_contig.items()}
    counts = {c: min(n, minimum) for c, n in sizes.items()}
    if sum(counts.values()) > budget:
        sizes, counts = counts, dict.fromkeys(sizes, 0)
    remaining = sum(sizes.values()) - sum(counts.values())
    slots = min(remaining, budget - sum(counts.values()))
    if remaining:
        remainders = {}
        for c, n in sizes.items():
            add, remainders[c] = divmod((n - counts[c]) * slots, remaining)
            counts[c] += add
        extra = min(budget, sum(sizes.values())) - sum(counts.values())
        for c in heapq.nsmallest(extra, sizes, key=lambda c: (-remainders[c], c)):
            counts[c] += 1
    selected = {}
    for c, mids in midpoints_bp_by_contig.items():
        bp = np.asarray(mids)
        if bp.ndim != 1 or bp.size and (bp.dtype.kind not in "iu" or bp[0] < 1 or np.any(bp[1:] <= bp[:-1])):
            raise ValueError("expected increasing physical midpoints in bp")
        rank = ((hashlib.sha256(f"{c}/{pos}".encode()).digest(), i) for i, pos in enumerate(bp))
        selected[c] = tuple(sorted(i for _, i in heapq.nsmallest(counts[c], rank)))
    return selected


# Shared reporting range for comparison with the strict discovery pilot.
# Report censoring at the upper edge. The strict rate is for fitting
# the held-out predictions. With no information use the logit prior mode.
STRICT_RATE = 1e-6
_GRID = np.geomspace(1e-7, .3, 31)


@dataclass(frozen=True)
class PilotScores:
    """One or more complete sample-block units on a common pilot grid.

    The log profile and its slope have one entry per grid point. Only
    sample-blocks with at least two informative cells enter units [U,G].
    """

    profile: np.ndarray
    slope: np.ndarray
    observed: float
    informative: float
    known_mass: float
    units: np.ndarray
    unit_mass: float
    unit_cells: float
    weight: np.ndarray


def pilot_scores(log_gl, cohort, observed, known, unexplained, *, weights=None) -> PilotScores:
    """Score a block or sample slice using strict held-out predictions [N,L,3].

    known and unexplained are nonnegative *joint* masses by dosage,
    summing to one together. The latter includes all states with one or
    two absent rows. Neither may use the scored observations. An outlier
    replaces the whole genotype by a cohort draw, just as in observation_law.
    The endpoints are known + unexplained and cohort. Two absent copies
    already follow the cohort and contribute no information on their own.
    One named partner can still predict a different dosage. Allow the
    training dictionary to miss an entire validation sample's stretch.
    Use equal prior odds for representation versus the cohort alone.
    This competes once per sample-block, outside the product over
    observed cells. A single observation cannot identify both causes.
    Correlated cells give a composite score. No loss or misread is fitted.

    The boolean mask [N,L] marks observed cells. A rate-invariant cell
    contributes zero support. Working memory O(NL + NG), work O(NLG).
    """
    raw, q = _inputs(log_gl, cohort)
    seen = np.asarray(observed)
    if raw.ndim != 3 or seen.dtype.kind != "b" or seen.shape != raw.shape[:-1]:
        raise ValueError("expected [sample,site,3] GLs and [sample,site] observation mask")
    # These are two parts of one distribution. Summing normalized
    # paths or tied fits can overshoot one by rounding. Check the joint
    # sum before rescaling, preserving relative mass in all six cells.
    k = np.broadcast_to(real_array(known, "known mass"), raw.shape)
    u = np.broadcast_to(real_array(unexplained, "unexplained mass"), raw.shape)
    if np.any(k < 0.) or np.any(u < 0.):
        raise ValueError("expected nonnegative joint dosage masses")
    joint = _dosages(k + u)
    def total(p):
        # Combine homozygotes first under both allele encodings.
        return (p[..., 0] + p[..., 2]) + p[..., 1]

    norm = total(joint)
    mass = total(k) / norm
    left = _project(raw, joint / norm[..., None])
    right = _project(raw, q / total(q)[..., None])
    scale = np.maximum(left, right)
    if np.any(seen & ~np.isfinite(scale)):
        raise ValueError("observed cell impossible under all pilot rates")
    # Subtract the maximum here. Even if a remote endpoint underflows,
    # both mixture coefficients on the reporting grid are bounded away
    # from zero. A few ulps of projection noise cannot establish support.
    scale = np.where(seen, scale, 0.)
    a = np.exp(left - scale)
    difference = np.exp(right - scale) - a
    active = seen & (np.abs(difference) > 8 * np.finfo(float).eps)
    mass = np.where(active, mass, 0.).sum(axis=1)
    informative = active.sum(axis=1)
    a[~active], difference[~active] = 1., 0.
    background = np.where(active, right - scale, 0.).sum(axis=1)
    finite = np.isfinite(background)
    power = np.ones(len(raw)) if weights is None else np.asarray(weights, dtype=float)
    scores = np.empty((len(raw), len(_GRID)))
    slope = np.empty_like(_GRID)
    for i, rate in enumerate(_GRID):
        values = a + rate * difference
        panel = np.log(values).sum(axis=1)
        # Shift each finite-background unit by -background so tiny positive
        # signal log1p(exp(panel - background)) is not absorbed in float64.
        delta = np.where(finite, panel - background, 0.)
        scores[:, i] = np.where(informative > 0, np.where(finite, np.logaddexp(delta, 0.), panel), 0.)
        # The score derivative is weighted by the probability that
        # this stretch is represented at the proposed rate.
        slope[i] = (power*expit(panel - background)) @ (difference / values).sum(axis=1)
    # For one informative cell a two-rate mixture is exactly the
    # one-rate model at its mean, regardless of the two component rates.
    eligible = informative >= 2
    mass *= power
    return PilotScores((scores*power[:, None]).sum(0), slope, float(power @ seen.sum(1)), float(power @ informative),
                       math.fsum(mass), scores[eligible], math.fsum(mass[eligible]),
                       float(power[eligible] @ informative[eligible]), power[eligible])


@dataclass(frozen=True)
class TwoRates:
    """Diagnostic grid rates, high-rate unit share and gain over the best single grid rate."""

    low: float
    high: float
    high_share: float
    gain_nats: float
    units: int
    known_mass: float
    floor: float


@dataclass(frozen=True)
class OutlierEstimate:
    """One working rate and its support. A diagnostic never changes this rate."""

    rate: float
    estimated: bool
    observed: float
    informative: float
    known_mass: float
    grid: tuple[float, ...]
    relative_log_likelihood: tuple[float, ...]
    grid_maximum: float | None
    raw_rate: float | None
    floor: float | None
    at_lower_bound: bool
    censored: bool
    diagnostic: TwoRates | None


def _floor(cells):
    """Half a redraw in the contributing cells, capped at the pilot ceiling.

    Exposure is per genotype even with just one named partner. Keep the
    expected two-named mass as a separate diagnostic of dictionary support.
    """
    return min(.5 / cells, float(_GRID[-1]))


@njit(cache=True, nogil=True)
def _pair_scores(units, pairs, single, power):
    """Optimize grid-pair shares. Input [rate,unit], scratch linear in units."""
    start = units[single]
    out = np.empty((len(pairs), 2))
    x = np.empty(len(start))
    y = np.empty(len(start))
    for t in range(len(pairs)):
        low, high = pairs[t]
        a, b = units[low], units[high]
        shift, left, right = 0., 0., 0.
        for j in range(len(start)):
            # Normalize each unit by its larger likelihood. At least one
            # endpoint remains one even if the other underflows.
            delta = b[j] - a[j]
            w = math.exp(-abs(delta))
            x[j], y[j] = (w, 1.) if delta > 0. else (1., w)
            diff = y[j] - x[j]
            shift += power[j]*(max(a[j], b[j]) - start[j])
            left += power[j]*(diff if diff <= 0. else (diff / w if w else math.inf))
            right += power[j]*(diff if diff >= 0. else (diff / w if w else -math.inf))
        out[t, 0], out[t, 1] = 0., 0.
        if left <= 0. or right >= 0.:
            continue  # An endpoint cannot improve on the best single rate.
        lo, hi, share = 0., 1., .5
        # Safeguarded Newton. 44 halvings alone reach the requested
        # absolute precision in a share. Allow ample intervening steps.
        for _ in range(96):
            gradient, information = 0., 0.
            for j in range(len(start)):
                value = (y[j] - x[j]) / ((1 - share) * x[j] + share * y[j])
                gradient += power[j]*value
                information += power[j]*value*value
            step = gradient / information
            if abs(step) <= 1.e-13 or hi - lo <= 1.e-13:
                break
            if gradient > 0.:
                lo = share
            else:
                hi = share
            trial = share + step
            share = trial if lo < trial < hi else .5 * (lo + hi)
        else:
            raise ArithmeticError("two-rate share failed to converge")
        score = shift
        for j in range(len(start)):
            score += power[j]*math.log((1 - share) * x[j] + share * y[j])
        out[t, 0], out[t, 1] = score, share
    return out


def _mixture(parts, map_work):
    """Pack the retained profiles once for the shared grid-pair scan."""
    n = sum(len(p.units) for p in parts)
    if n == 0:
        return None
    units = np.empty((len(_GRID), n))
    np.concatenate([p.units.T for p in parts], axis=1, out=units)
    power = np.concatenate([p.weight for p in parts])
    single = len(_GRID) - 1 if not np.any(units) else int((units @ power).argmax())
    pairs = np.column_stack(np.triu_indices(len(_GRID), 1))
    scores = np.empty((len(pairs), 2))

    def price(i):
        scores[i:i+1] = _pair_scores(units, pairs[i:i+1], single, power)

    # The unit profiles are shared. A simultaneous pair owns two
    # scratch vectors and a private score, in canonical grid order.
    price.scratch = 16*n + 16
    for _ in map_work(price, range(len(pairs))):
        pass
    best = scores[:, 0].argmax()
    gain, share = scores[best]
    i, j = pairs[best] if gain > 0. else (single, single)
    mass = math.fsum(p.unit_mass for p in parts)
    return TwoRates(float(_GRID[i]), float(_GRID[j]), float(share), float(gain), n, mass,
                    _floor(sum(p.unit_cells for p in parts)))


def _profile_peak(x, values, slope):
    """Compare both bounds and every stationary point in logit coordinates."""
    from scipy.interpolate import CubicHermiteSpline

    curve = CubicHermiteSpline(x, values, slope)
    peaks = curve.derivative().roots(extrapolate=False)
    interior = peaks[(peaks > x[0]) & (peaks < x[-1])]
    knots = np.r_[x[0], interior, x[-1]]
    best = int(curve(knots).argmax())
    if best == 0:
        return float(_GRID[0]), True, False
    if best == len(knots)-1:
        return float(_GRID[-1]), False, True
    return float(expit(knots[best])), False, False


def estimate_outliers(parts, *, map_work=map) -> OutlierEstimate:
    """One logit-regularized pilot fit and its unpenalized diagnostics.

    Marginalizing over representation of a stretch can give several
    modes. The working prior matches the mean and variance of uniform
    log odds over the grid range. The grid maximum, raw peak, one-sided
    flags, half-cell scale and two-rate comparison describe data support.
    """
    parts = tuple(parts)
    observed = sum(p.observed for p in parts)
    informative = sum(p.informative for p in parts)
    grid = tuple(map(float, _GRID))
    x = logit(_GRID)
    centre = (x[0]+x[-1])/2
    if not informative:
        return OutlierEstimate(float(expit(centre)), False, observed, 0, 0., grid,
                               (0.,) * len(grid), None, None, None, False, False, None)
    mass = math.fsum(p.known_mass for p in parts)
    total = np.sum([p.profile for p in parts], axis=0)
    slope = np.sum([p.slope for p in parts], axis=0)
    derivative = _GRID * (1.-_GRID) * slope
    if not np.any(total) and not np.any(slope):
        # Complete exp() underflow on every active stretch means g_n(r) < -745,
        # where strict concavity forces the objective strictly up to grid[-1].
        raw, grid_max, lower, upper = grid[-1], grid[-1], False, True
    else:
        raw, lower, upper = _profile_peak(x, total, derivative)
        grid_max = grid[int(total.argmax())]

    relative = total - total.max()
    precision = 12./(x[-1]-x[0])**2
    delta = x-centre
    rate, _, _ = _profile_peak(x, relative - .5*precision*delta**2, derivative - precision*delta)
    return OutlierEstimate(rate, True, observed, informative, mass, grid,
                           tuple(map(float, relative)), grid_max, raw, _floor(informative),
                           lower, upper, _mixture(parts, map_work))
