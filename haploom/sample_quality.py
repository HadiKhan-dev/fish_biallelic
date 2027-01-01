"""Private minor-read evidence on a contig, before the carrier recount.

Each sample competes with its own error, heterozygote and local artefact law.
A preference for a diffuse intermediate amplitude can reflect genuine novel
sequence, alignment error or foreign DNA. The clean weight only controls how
much the library contributes to founder estimation. It is neither a posterior
probability nor a reason to drop a sample from any relationship calculation.
"""

from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import cache
from math import comb, exp, log, log1p

import numpy as np
from scipy.special import betainc, betaln, gammaln, ndtri, rel_entr, xlogy

from .emissions import _observed

# Working family-wise screening risk per site and per contig respectively.
# Linkage and fitted nuisance models preclude a calibrated error guarantee.
_SCREEN_RISK = .05
_REGIONS = 16  # a 1/16-contig local excess gets its own uniform component
_ODDS_BAND = 20  # taper founder influence over 20:1 evidence either side
_TRACT_GAP_BP = 1_000_000  # descriptive 1 Mb neighbourhood, no genetic claim
_MIN_EVENTS = 3  # two links between independent near-private events
_EM_LIMIT = 2048  # near-zero heterozygote shares can decay slowly


@dataclass(frozen=True)
class PrivateSites:
    """Compact summaries on the original marker axis. Never retain dense AD."""
    passing: np.ndarray
    minor: np.ndarray  # 0 REF, 1 ALT, −1 equal positive totals, −2 no measured reads
    n_carriers: np.ndarray
    first: np.ndarray  # first and second carrier IDs only used at <=2 carriers
    second: np.ndarray
    pair_counts: np.ndarray  # [site, first/second, minor/depth]
    observed_count: np.ndarray
    eligible_count: np.ndarray
    private_count: np.ndarray
    discordant: np.ndarray
    controls: np.ndarray
    population_share: float
    observed_samples: int
    region: np.ndarray
    control_floor: float


@dataclass(frozen=True)
class PrivateSegment:
    """Possible tract. Sample indices, inclusive bp, all pair cells in the span."""
    sample: int
    partner: int | None
    start_bp: int
    end_bp: int
    events: int
    cells: int
    minor_fraction: float
    partner_fraction: float | None


@dataclass(frozen=True)
class LibraryQuality:
    """One library, including unavailable scores. Fractions refer to minor reads.

    Amplitude and share describe a common count component and its prevalence
    among ordinary eligible cells. Limits are conditional 80% working power
    forecasts on the foreign-read scale, under the two stated source laws.
    """
    row: int
    observed: int
    eligible: int
    minor_cells: int
    near_private: int
    effective_cells: float
    population_share: float
    reason: str | None = None
    segments: tuple[PrivateSegment, ...] = ()
    score: float | None = None
    threshold: float | None = None
    amplitude: float | None = None
    share: float | None = None
    minimum: float | None = None
    ceiling: float | None = None
    error_fit: float | None = None
    heterozygote_share: float | None = None
    heterozygote_dispersion: float | None = None
    artefact_share: float | None = None
    artefact_peak: float | None = None
    iterations: int = 0
    converged: bool = False
    related_limit: float | None = None
    divergent_limit: float | None = None
    related_capped: bool = False
    divergent_capped: bool = False
    control_floor: float = 0.
    control_reads: int = 0


@dataclass(frozen=True)
class SampleQuality:
    """Ordered library diagnostics and working founder weights on the sample axis."""
    applied: bool
    reason: str | None
    error: float | None
    balance: tuple[float, float] | None
    libraries: tuple[LibraryQuality, ...]
    clean_weight: np.ndarray
    flagged: np.ndarray
    segments: tuple[PrivateSegment, ...]
    minor_sites: int | None
    minor_ties: int | None


def _summaries(passing, minor, number, first, second, pair, observed, eligible, private,
               discordant, controls):
    has = eligible > 0
    population = float(np.median(private[has]/eligible[has])) if has.any() else 0.
    rank = np.cumsum(passing)
    region = ((rank-1)*_REGIONS//max(1, int(np.sum(passing)))).astype(np.int8)
    # The central residual fraction is only a lower bound on the nuisance
    # scale. Selection can truncate errors. No control evidence gives zero
    # lower bound and leaves the supplied site estimate authoritative.
    informed = controls > 0
    floor = float(np.median(discordant[informed]/controls[informed])) if informed.any() else 0.
    return PrivateSites(passing, minor, number, first, second, pair, observed, eligible, private,
                        discordant, controls, population, int(np.count_nonzero(observed)), region, floor)


def _eligible(measured, minor, number, carries, error):
    """No other library carries the minor allele, including zero-hit cells."""
    return measured & (minor >= 0) & (number == carries) & (error is not None)


def private_sites(ad, passing, *, error):
    """Summarise one r1–r4 marker tile across all rows, including rejected sites.

    Only complete positive-depth measurements have a conditional binomial
    likelihood. Under a clean homozygote the chance of any spurious competing
    carrier is at most the sum of its peers' tail levels. Equal cohort read
    totals supply no oriented minority. Abstain there in both allele encodings.
    """
    n, length, _ = ad.shape
    depth = ad.sum(axis=-1, dtype=np.int64)
    measured = passing & _observed(ad)
    total = np.sum(ad, axis=0, where=measured[..., None], dtype=np.int64)
    minor = np.where(total[:, 1] == total[:, 0], -1, total[:, 1] < total[:, 0]).astype(np.int8)
    minor[(total[:, 0] == 0) & (total[:, 1] == 0)] = -2
    k = np.where(minor == 1, ad[..., 1], ad[..., 0])
    candidate = measured & (minor >= 0) & (error is not None)
    level = _SCREEN_RISK / max(1, n-1)
    carrier = candidate & (k > 0)
    if carrier.any():
        hits = k[carrier].astype(np.int64)
        tail = betainc(hits, depth[carrier]-hits+1, error)
        carrier[carrier] = tail <= level
    number = carrier.sum(axis=0)
    eligible = _eligible(measured, minor, number, carrier, error)
    first = np.full(length, -1, np.int64)
    second = first.copy()
    pair = np.zeros((length, 2, 2), np.int64)
    # Only two nonzero records per site can reach the diagnostic.
    site, row = np.nonzero(carrier.T & (number <= 2)[:, None])
    other = np.zeros(len(site), bool)
    other[1:] = site[1:] == site[:-1]
    first[site[~other]] = row[~other]
    second[site[other]] = row[other]
    pair[site, other.astype(np.int8), 0] = k[row, site]
    pair[site, other.astype(np.int8), 1] = depth[row, site]
    # Disjoint controls for this library: a different carrier, no own
    # carrier and too few minor reads for a balanced heterozygote. When
    # the site center is too low a whole cohort can otherwise be flagged.
    control = measured & (number > 0) & ~carrier & (k < depth)
    hits = k[control].astype(np.int64)
    control[control] = betainc(depth[control]-hits, hits+1, .5) <= level
    return _summaries(passing, minor, number, first, second, pair, measured.sum(axis=1),
                      eligible.sum(axis=1), (eligible & carrier).sum(axis=1),
                      k.sum(axis=1, where=control, dtype=np.int64), depth.sum(axis=1, where=control))


def merge_sites(parts, *, finalize=nullcontext):
    """Join ordered, disjoint tiles without storing N counters per tile."""
    columns = []
    totals = None
    for p in parts:
        columns.append((p.passing, p.minor, p.n_carriers, p.first, p.second, p.pair_counts))
        counts = p.observed_count, p.eligible_count, p.private_count, p.discordant, p.controls
        if totals is None:
            totals = [np.zeros_like(c) for c in counts]
        for total, count in zip(totals, counts, strict=True):
            total += count
    if totals is None:
        raise ValueError("at least one marker tile required")
    # Each part's grant covers the reduction. Acquire the finalization
    # slot only after the last input has released its worker.
    with finalize():
        return _summaries(*(np.concatenate(column) for column in zip(*columns, strict=True)), *totals)


def _tracts(row, sites, bp, reach, shape, ceiling):
    """Compare a private heterozygote with the best low amplitude.

    Group evidence by partner and physical position. Marker runs at separations
    within the estimated sharing range count once. Include weaker carrier cells
    between the accepted endpoints when describing that pair's read fractions.
    """
    near = np.flatnonzero((sites.first == row) | (sites.second == row))
    if not len(near):
        return 0, ()
    side = (sites.second[near] == row).astype(int)
    partner = np.where(side == 0, sites.second[near], sites.first[near])
    k, d = sites.pair_counts[near, side].T
    pk, pd = sites.pair_counts[near, 1-side].T
    # Before observing the counts, assign equal odds. The common binomial
    # coefficient cancels, including when carrier status is implied by k.
    log_het = betaln(k+shape, d-k+shape)-betaln(shape, shape)
    # Profile over the entire low family. At high depth a dispersed
    # heterozygote tail can beat a fixed ceiling even well below it.
    low = np.minimum(k/d, ceiling)
    log_low = xlogy(k, low) + (d-k)*np.log1p(-low)
    order = np.argsort(partner, kind="stable")
    hits = np.flatnonzero((log_het >= log_low)[order])
    selected = order[hits]
    if len(selected) < _MIN_EVENTS:
        return len(near), ()
    gap = np.diff(bp[near[selected]])
    split = np.diff(partner[selected]) != 0
    events = np.cumsum(np.r_[True, split | (gap > reach)])
    # A single linked event cannot support two separate tracts.
    start = np.flatnonzero(np.r_[True, split | ((gap >= _TRACT_GAP_BP) & (gap > reach))])
    last = np.r_[start[1:], len(hits)] - 1
    count = events[last] - events[start] + 1
    records = []
    for j in np.flatnonzero(count >= _MIN_EVENTS):
        members = order[hits[start[j]]:hits[last[j]]+1]
        other = int(partner[members[0]])
        partner_fraction = float(pk[members].sum()/pd[members].sum()) if other >= 0 else None
        records.append(PrivateSegment(
            row, other if other >= 0 else None,
            int(bp[near[members[0]]]), int(bp[near[members[-1]]]), int(count[j]), len(members),
            float(k[members].sum()/d[members].sum()), partner_fraction))
    return len(near), tuple(records)


def _histogram(depth, minor, region, weights):
    """Collapse only cells with identical likelihoods and artefact region."""
    order = np.lexsort((minor, depth, region))
    d, k, r = depth[order], minor[order], region[order]
    starts = np.flatnonzero(np.r_[True, (np.diff(d) != 0) | (np.diff(k) != 0) | (np.diff(r) != 0)])
    return d[starts], k[starts], r[starts], np.add.reduceat(weights[order], starts)


@dataclass(frozen=True)
class _Null:
    error: float
    heterozygote: float
    region: np.ndarray
    mass: np.ndarray
    iterations: int
    converged: bool


@cache
def _kernels():
    from numba import njit
    return (njit(nogil=True, cache=True)(_em),)


def _em(d, k, region, count, log_choose, het, error, maximum):
    """One histogram pass per EM update, with no Python lock between rows.

    The next error and heterozygote estimates depend on the preceding
    update. Each regional split has a half observation on both sides
    to keep nonzero mass for every count under the uniform component.
    """
    totals = np.zeros(_REGIONS)
    artefact = np.empty_like(totals)
    pi = np.full(_REGIONS, .01)
    mass = np.empty_like(count)
    uniform = 1. / (d+1)
    for j in range(len(d)):
        totals[region[j]] += count[j]
    eps, h, previous = error, .01, -np.inf
    for iteration in range(1, _EM_LIMIT + 1):
        ln_e = log(eps) if eps > 0 else -np.inf
        ln_correct = log1p(-eps)
        artefact.fill(.5)
        gain = homo = private = wrong_reads = reads = 0.
        for j in range(len(d)):
            r = region[j]
            hit = k[j]*ln_e if k[j] else 0.
            wrong = exp(log_choose[j] + hit + (d[j]-k[j])*ln_correct)
            p = (1-pi[r])*((1-h)*wrong + h*het[j]) + pi[r]*uniform[j]
            mass[j] = p
            gain += count[j]*log(p)
            scale = count[j]/p
            artefact[r] += scale*pi[r]*uniform[j]
            ordinary = scale*(1-pi[r])
            private += ordinary*h*het[j]
            weight = ordinary*(1-h)*wrong
            homo += weight
            reads += weight*d[j]
            wrong_reads += weight*k[j]
        prior = 0.
        for r in range(len(pi)):
            prior += log(pi[r]*(1-pi[r]))
        gain += .5*prior
        # Gain in weighted log likelihood, including the regional prior.
        converged = abs(gain-previous) <= 1e-7
        if converged or iteration == _EM_LIMIT:
            break
        previous = gain
        if private+homo > 0:
            h = private/(private+homo)
        if reads > 0:
            eps = min(wrong_reads/reads, maximum)
        for r in range(len(pi)):
            pi[r] = artefact[r]/(totals[r]+1)
    return eps, h, pi, mass, iteration, converged


def _fit_null(d, k, region, count, log_choose, shape, maximum):
    """Fit the library error and nuisance shares on its weighted histogram.

    A clean deep library can have almost zero probability at the cohort
    error. Starting there assigns its reads to the uniform component.
    Start at the weighted median of per-cell Jeffreys estimates. The half
    counts keep both endpoints open and the median resists private variants.
    This changes the starting point only. The cohort bounds still apply.
    """
    fraction = (k+.5)/(d+1.)
    order = np.argsort(fraction, kind="stable")
    cumulative = count[order].cumsum()
    middle = order[np.searchsorted(cumulative, .5*cumulative[-1])]
    initial = min(maximum, fraction[middle])
    het = np.exp(log_choose + betaln(k+shape, d-k+shape) - betaln(shape, shape))
    return _Null(*_kernels()[0](d, k, region, count, log_choose, het, initial, maximum))


def _profile(d, k, region, count, log_choose, null, rates):
    """Profile one common foreign share at each rate, holding nuisance fixed.

    q(c) = q(0) + c (q(1) − q(0)) is affine. The weighted score decreases
    with c, so bisection also handles either simplex boundary.
    """
    local = null.region[region]
    ordinary = null.mass - local/(d+1)
    gain = np.empty(len(rates))
    share = np.empty(len(rates))
    # Keep each rate-by-count table around 2 MiB or one rate. With no
    # measured error the number of trial amplitudes can grow as log L.
    stride = max(1, (1 << 18)//len(d))
    for start in range(0, len(rates), stride):
        part = slice(start, start+stride)
        a = rates[part, None]
        ratio = ((1-local)*np.exp(log_choose + k*np.log(a) +
                                  (d-k)*np.log1p(-a)) - ordinary)/null.mass
        left = np.zeros(len(a))
        right = np.ones(len(a))
        # 35 halvings give sub-1e-10 resolution on the fitted share.
        for _ in range(35):
            mid = (left+right)*.5
            increase = (ratio/(1+mid[:, None]*ratio)) @ count > 0
            left = np.where(increase, mid, left)
            right = np.where(increase, right, mid)
        gain[part] = np.log1p(left[:, None]*ratio) @ count
        share[part] = left
    i = int(np.argmax(gain))
    if gain[i] <= 0:
        return 0., None, 0.
    # A local parabola improves amplitude resolution only. The statistic
    # and multiplicity correction refer to the actual grid of tests.
    amplitude = rates[i]
    if 0 < i < len(gain)-1:
        y, z, t = gain[i-1:i+2]
        curvature = 2*z-y-t
        if curvature > 0:
            amplitude *= (rates[i+1]/rates[i])**(.5*(t-y)/curvature)
    return float(2*gain[i]), float(amplitude), float(share[i])


def _private_cdf(cut, depth, shape):
    """Beta-binomial P(k < cut) with integer Beta(shape, shape) law.

    k is the number of black balls before the shape-th red in a random
    permutation of depth black and 2*shape-1 red. At least shape reds in
    the first cut+shape-1 draws has the desired probability. Sum at most
    12 hypergeometric terms even at very high depth.
    """
    red = 2*shape-1
    total = depth + red
    draws = cut + shape-1
    # Place the red balls without replacement. Start with exactly shape
    # reds in the prefix, then multiply by adjacent probability ratios.
    term = np.full(cut.shape, comb(red, shape), dtype=float)
    for j in range(shape):
        term *= (draws-j)/(total-j)
    for j in range(red-shape):
        term *= (total-draws-j)/(total-shape-j)
    result = term.copy()
    for j in range(shape, red):
        term *= ((red-j)/(j+1)) * ((draws-j)/(total-draws-red+j+1))
        result += term
    return np.minimum(result, 1.)


def _limits(d, region, count, null, rates, shape, population, threshold):
    """First grid crossing of a nominal one-sided 80% power forecast.

    Count bins within four standard deviations, every half standard
    deviation about the trial mean, retain >99% median KL information in
    the controlled calibration. Coarsening lower-bounds full-count KL.
    This diagnostic holds the fitted nuisance law fixed. It does not
    account for selection or estimate an individual donor's genotype.
    """
    # Observations with a common depth and region have the same null law.
    first = np.flatnonzero(np.r_[True, (np.diff(d) != 0) | (np.diff(region) != 0)])
    weight = np.add.reduceat(count, first)
    local = null.region[region[first]]
    depth, index = np.unique(d[first], return_inverse=True)
    information = np.zeros((len(rates), 2))
    # Limit scratch to about 4,096 depth-amplitude pairs per worker.
    stride = max(1, 4096//len(rates))
    order = np.argsort(index, kind="stable")
    for lo in range(0, len(depth), stride):
        hi = min(len(depth), lo+stride)
        n = depth[None, lo:hi, None]
        a = rates[:, None, None]
        edges = n*a + np.sqrt(n*a*(1-a))*np.arange(-4., 4.1, .5)
        cut = np.clip(np.ceil(edges), 1, n).astype(np.int64)
        h = _private_cdf(cut, n, shape)
        e = betainc(n+1-cut, cut, 1-null.error)
        alt = betainc(n+1-cut, cut, 1-a)
        base = (1-null.heterozygote)*e + null.heterozygote*h
        ii = order[np.searchsorted(index, lo, sorter=order):np.searchsorted(index, hi, sorter=order)]
        # Many depth-region pairs reuse the same CDF. Bound the gathered
        # arrays too when a common depth occurs in every region.
        for start in range(0, len(ii), stride):
            subset = ii[start:start+stride]
            take = index[subset]-lo
            u = local[None, subset, None]
            support = np.broadcast_to(n[:, take]+1, (len(rates), len(take), 1))
            width = np.diff(cut[:, take], axis=2, prepend=0, append=support)
            uniform = u*width/support

            def probabilities(cdf, take=take, u=u, uniform=uniform):
                cells = np.diff(cdf[:, take], axis=2, prepend=0., append=1.)
                return (1-u)*np.maximum(cells, 0.) + uniform

            p = probabilities(base)
            q = probabilities(alt)
            for col, c in enumerate((population, 1.)):
                candidate = (1-c)*p+c*q
                information[:, col] += 2*(rel_entr(candidate, p).sum(axis=2) @ weight[subset])
    reached = information >= (np.sqrt(threshold)+ndtri(.8))**2
    rate = np.where(reached.any(axis=0), rates[reached.argmax(axis=0)], rates[-1])
    # A heterozygous same-population source supplies one foreign copy.
    return float(2*rate[0]), float(rate[1]), *map(bool, ~reached.any(axis=0))


def fit_library(ad_row, positions_bp, sites, *, row, error, balance, sharing=None):
    """Fit a single AD[site, REF/ALT] row against the shared marker summaries.

    Use the original sample index. Selection and sharing span the whole
    contig, regardless of first-pass tile cuts. There are no other row reads.
    """
    eligible = _eligible(_observed(ad_row), sites.minor, sites.n_carriers, sites.first == row, error)
    at = np.flatnonzero(eligible)
    d = ad_row[at].sum(axis=1, dtype=np.int64)
    k = ad_row[at, sites.minor[at]].astype(np.int64)
    if sharing is None:
        weights = np.ones(len(at))
        reach = 0
    else:
        from .read_dependence import neighbor_weights
        weights = neighbor_weights(positions_bp[at], sharing.upper_bp, sharing.weights[row])
        reach = int(sharing.range_bp[row])
    result = LibraryQuality(row, int(sites.observed_count[row]), len(at), int(np.count_nonzero(k)),
                            0, float(weights.sum()), sites.population_share,
                            control_floor=sites.control_floor, control_reads=int(sites.controls[row]))
    if error is None or balance is None:
        return replace(result, reason="unresolved site error or heterozygote balance")
    if sites.observed_samples < 2:
        return replace(result, reason="fewer than two observed libraries")
    # Fold orientation. A Beta(12,12) nuisance has fraction SD .10.
    # Broaden symmetrically if the clean balance interval is wider.
    lower = min(balance[0], 1-balance[1])
    ceiling = lower/2
    shape = max(1, round(.125/max(.10, .5-lower)**2-.5))
    near, tracts = _tracts(row, sites, positions_bp, reach, shape, ceiling)
    result = replace(result, near_private=near, segments=tracts)
    if not len(at):
        return replace(result, reason="no eligible observations")
    if d.max() < 2:
        return replace(result, reason="single reads cannot separate allelic fractions")
    # At least twice the fitted clean error, and one expected read over
    # all eligible evidence. The latter also covers exactly zero error.
    scale = max(error, sites.control_floor)
    minimum = max(2*scale, 1/(weights@d))
    if ceiling <= minimum:
        return replace(result, reason="no separated foreign amplitude")
    # At most a quarter octave between consecutive trial amplitudes.
    grid = max(1, int(np.ceil(4*np.log2(ceiling/minimum))))
    rates = np.geomspace(minimum, ceiling, grid+1)[1:]
    threshold = float(ndtri(_SCREEN_RISK/(len(sites.observed_count)*grid))**2)
    d, k, region, count = _histogram(d, k, sites.region[at], weights)
    log_choose = gammaln(d+1)-gammaln(k+1)-gammaln(d-k+1)
    null = _fit_null(d, k, region, count, log_choose, shape, minimum)
    result = replace(result, iterations=null.iterations, converged=null.converged,
                     minimum=float(minimum), ceiling=float(ceiling), threshold=threshold,
                     error_fit=null.error, heterozygote_share=null.heterozygote,
                     heterozygote_dispersion=1/(2*shape+1),
                     artefact_share=float(np.average(null.region[region], weights=count)),
                     artefact_peak=float(np.max(null.region[region])))
    if not null.converged:
        return replace(result, reason="nuisance fit did not converge")
    score, amplitude, share = _profile(d, k, region, count, log_choose, null, rates)
    related, divergent, r_cap, d_cap = _limits(d, region, count, null, rates, shape,
                                                sites.population_share, threshold)
    return replace(result, score=score, amplitude=amplitude, share=share,
                   related_limit=related, divergent_limit=divergent,
                   related_capped=r_cap, divergent_capped=d_cap)


def reported_segments(records, flagged):
    """Preserve candidate tracts on each library. Pool only those that passed."""
    return tuple(seg for s in records if not flagged[s.row] for seg in s.segments)


def summarize_samples(results, *, error, balance, sites=None):
    """Reduce ordered library records. A missing test has unit influence.

    The merged private-site scan supplies one orientation decision for
    each r1–r4 passing site with positive depth from complete AD pairs.
    Library records alone cannot recover how often that scan abstained.
    """
    records = tuple(results)
    score = np.array([s.score for s in records], float)
    threshold = np.array([s.threshold for s in records], float)
    valid = np.isfinite(score)
    flagged = valid & (score >= threshold)
    # The reporting boundary stays separate from the continuous weight.
    # At the threshold the two views receive equal mass.
    x = np.where(valid, np.clip(.5+(threshold-score)/(4*np.log(_ODDS_BAND)), 0., 1.), 1.)
    clean = x*x*(3-2*x)
    segments = reported_segments(records, flagged)
    reason = None if valid.any() else "no applicable sample tests"
    measured = tied = None
    if sites is not None:
        measured = int(np.count_nonzero(sites.minor >= -1))
        tied = int(np.count_nonzero(sites.minor == -1))
    return SampleQuality(bool(valid.any()), reason, error, balance, records, clean, flagged, segments,
                         measured, tied)


def sample_quality(ad, positions_bp, passing, *, error, balance, sharing=None):
    """Direct bounded contig check on signed AD[sample, site, REF/ALT].

    Supply the r1–r4 passing mask, their fitted wrong-read rate and folded
    balance interval. Missing nuisance fits are None. Use private_sites
    and fit_library directly to partition large inputs across workers.
    """
    # Budget about 2^18 cells for transient masks, hits and depths in
    # direct calls. Workers can partition the same first pass explicitly.
    width = max(1, (1 << 18)//max(1, len(ad)))
    sites = merge_sites(private_sites(ad[:, i:i+width], passing[i:i+width], error=error)
                        for i in range(0, max(1, len(passing)), width))
    rows = (fit_library(values, positions_bp, sites, row=i, error=error, balance=balance, sharing=sharing)
            for i, values in enumerate(ad))
    return summarize_samples(rows, error=error, balance=balance, sites=sites)
