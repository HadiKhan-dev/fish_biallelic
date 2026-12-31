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
from operator import index

import numpy as np
from numba import njit
from scipy.special import expit, logit

from ._arrays import real_array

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
    n = index(samples)
    if n <= 0:
        raise ValueError("need at least one sample to initialize a copy process")
    return .5 / n


@dataclass(frozen=True)
class CopySupport:
    """Fractional unexplained count among exposed sample-block homologues."""

    unexplained: float
    copies: int

    @property
    def mass(self):
        """Jeffreys mean, used as a working share even for fractional counts."""
        return (self.unexplained + .5) / (self.copies + 1)

    @classmethod
    def pool(cls, blocks):
        """Pool before adding the half-count. No exposed copies gives the prior mean."""
        blocks = tuple(blocks)
        return cls(math.fsum(b.unexplained for b in blocks), sum(b.copies for b in blocks))


def copy_support(unexplained, observed) -> CopySupport:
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
    return CopySupport(math.fsum(count), 2 * len(count))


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
    observed: int
    informative: int
    known_mass: float
    units: np.ndarray
    unit_mass: float
    unit_cells: int


def pilot_scores(log_gl, cohort, observed, known, unexplained) -> PilotScores:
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
        slope[i] = expit(panel - background) @ (difference / values).sum(axis=1)
    # For one informative cell a two-rate mixture is exactly the
    # one-rate model at its mean, regardless of the two component rates.
    eligible = informative >= 2
    return PilotScores(scores.sum(axis=0), slope, int(seen.sum()), int(informative.sum()),
                       math.fsum(mass), scores[eligible], math.fsum(mass[eligible]),
                       int(informative[eligible].sum()))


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
    observed: int
    informative: int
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
def _pair_scores(units, pairs, single):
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
            shift += max(a[j], b[j]) - start[j]
            left += diff if diff <= 0. else (diff / w if w else math.inf)
            right += diff if diff >= 0. else (diff / w if w else -math.inf)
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
                gradient += value
                information += value * value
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
            score += math.log((1 - share) * x[j] + share * y[j])
        out[t, 0], out[t, 1] = score, share
    return out


def _mixture(parts, map_work):
    """Pack the retained profiles once for the shared grid-pair scan."""
    n = sum(len(p.units) for p in parts)
    if n == 0:
        return None
    units = np.empty((len(_GRID), n))
    np.concatenate([p.units.T for p in parts], axis=1, out=units)
    single = len(_GRID) - 1 if not np.any(units) else int(units.sum(axis=1).argmax())
    pairs = np.column_stack(np.triu_indices(len(_GRID), 1))
    scores = np.empty((len(pairs), 2))

    def price(i):
        scores[i:i+1] = _pair_scores(units, pairs[i:i+1], single)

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
