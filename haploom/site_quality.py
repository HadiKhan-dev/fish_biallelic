"""Contig-level site QC on public, signed AD[sample, site, REF/ALT].

Pool exposure and read products across disjoint tiles. Use their common
error estimate to classify each tile. Fit the tails once on the whole axis.
Sample QC and read sharing consume passing (rules 1–4). Only rule 5 is
recounted after sample QC. No call uses GT, names, hidden genotypes or
pedigree information. Each scan receives one worker's bounded tile.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq
from scipy.special import betaln, comb, logsumexp, ndtr, ndtri, rel_entr

from .dosages import _TOL, cohort
from .emissions import _ERROR_PRIOR, _counts, _observed, cell_log_likelihood

# At 1,000 independent normal variates the relative sampling SD of the
# median absolute deviation is about 3.7%. Linkage can increase it. Avoid
# fitting an empirical core to a handful of sites on a short contig.
_CALIBRATION_SITES = 1000
# Working fraction of clean sites in each rejected tail. In matched
# controls 5% missed fewer artifacts but lost more usable markers.
# This is a working screen without a false-discovery guarantee.
_TAIL_FRACTION = .01
# Require repeated support for a non-major genotype, in sample units.
_MIN_CARRIERS = 2.
# At convergence each fitted frequency changes by at most _TOL relatively.
# A responsibility is proportional to q / (L.q), so numerator and denominator
# can each contribute that much. The inclusive band passes r5.
CARRIER_BAND = (_MIN_CARRIERS * (1 - 2 * _TOL), _MIN_CARRIERS * (1 + 2 * _TOL))
_QUALITY = 2 | 4 | 8 | 16
_CARRIERS = 32


@dataclass(frozen=True)
class TailFit:
    """Empirical null and upper tail on the rule's transformed scale.

    The artifact summary describes observed tail values beyond the cut,
    including an expected clean contribution. The reason records either
    insufficient evidence or absence of a separated tail.
    """

    observations: int
    center: float | None = None
    scale: float | None = None
    cut: float | None = None
    expected_clean: float | None = None
    tail_fraction: float | None = None
    tail_quartiles: tuple[float, ...] = ()
    reason: str | None = None
    classifier_error: float | None = None
    leakage_limit: float | None = None
    context_cut: float | None = None


@dataclass(frozen=True)
class SiteQuality:
    """Flags on the original axis. Bit i records rule i, with bit 0 unused.

    Flags can overlap. Applied rules alone remove sites. Carriers are
    weighted expected non-major genotype counts or NaN when the screen
    does not apply. The estimated background
    error and folded heterozygote balance interval serve sample QC only.
    Unsupported moments are None. The interval reflects sign ambiguity,
    not sampling uncertainty.
    """

    enabled: bool
    applied: bool
    reason: str | None
    fits: dict[str, TailFit]
    error: float | None
    balance: tuple[float, float] | None
    rule_bits: np.ndarray
    carriers: np.ndarray
    applied_rules: tuple[str, ...]
    extra_weight: np.ndarray | None = None  # Original sites. None means no supported excess.

    def weights(self, original):
        return None if self.extra_weight is None else self.extra_weight[original]

    @property
    def passing(self):
        return self.rule_bits & _QUALITY == 0

    @property
    def kept(self):
        return self.rule_bits == 0 if "r5" in self.applied_rules else self.passing

    @property
    def flagged(self):
        return {f"r{i}": int(np.count_nonzero(self.rule_bits & (1 << i))) for i in range(1, 6)}

    @property
    def carrier_ties(self):
        """Final r5 comparison on every original site, including overlapping flags."""
        if not self.applied:
            return None
        lo, hi = CARRIER_BAND
        return int(np.count_nonzero((self.carriers >= lo) & (self.carriers <= hi)))

    @property
    def removed_only_by(self):
        bits = self.rule_bits if "r5" in self.applied_rules else self.rule_bits & _QUALITY
        return {name: int(np.count_nonzero(bits == 1 << int(name[1]))) for name in self.applied_rules}

    @property
    def background_reason(self):
        if not self.applied:
            return self.reason
        if self.error is None:
            return "no stable separation of homozygote and heterozygote read moments"
        return None


def survey(ad):
    """Depth totals [sample,2] and read moments [site,9] for the first scan.

    Keep complete zeros in the exposure, and exclude both counts when
    either is missing. Accumulate depths in int64 before converting.
    """
    r, a = np.moveaxis(_counts(ad), 2, 0)
    complete = (r >= 0) & (a >= 0)
    d = np.zeros(complete.shape, dtype=np.int64)
    np.add(r, a, dtype=np.int64, where=complete, out=d)
    totals = np.column_stack((d.sum(axis=1), complete.sum(axis=1)))
    products = _products(d, np.subtract(a, r, dtype=np.float64))
    return totals, np.column_stack(products)


def classification_error(products):
    """Pooled error for soft QC decisions before fitting the read law.

    With balanced heterozygotes and error e the second and fourth
    factorial moments of the read sign are h*t and h*t². Here h is the
    homozygote fraction and t=(1-2e)². Their ratio cancels h, including
    when the allele spectrum varies across sites. For this working
    classifier the squared mean contrast times exposure approximates
    information in that ratio. It shrinks a weak or absent contrast to
    the read prior. Skew and dispersion can raise the apparent error.
    """
    count, second, fourth = products[:, :3].sum(axis=0)
    if second <= 0:
        return _ERROR_PRIOR[0] / sum(_ERROR_PRIOR)
    raw = .5*(1 - np.sqrt(np.clip(fourth/second, 0., 1.)))
    information = second*second/count
    return float((_ERROR_PRIOR[0] + information*raw) / (sum(_ERROR_PRIOR) + information))


def _classify(ad, error, clean=None):
    """Fit dosage and count weighted responsibilities, without prior mass."""
    p, seen = cell_log_likelihood(ad, error=error), _observed(ad)
    q, _ = cohort(p, seen, weights=clean)
    # The log likelihood has maximum zero. A positive half-count for
    # every class gives support even for a mutually exclusive observation.
    with np.errstate(under="ignore"):
        np.exp(p, out=p)
        p *= q
        p /= ((p[..., 0] + p[..., 2]) + p[..., 1])[..., None]
        p[~seen] = 0.
        if clean is not None:
            p *= np.asarray(clean)[:, None, None]
    # Sum the smaller two counts directly to retain tiny non-major mass.
    counts = np.sort(p.sum(axis=0), axis=1)
    return counts[:, 0] + counts[:, 1], p


def expected_carriers(ad, clean, error):
    """Re-estimate carriers [site] with case weights clean[sample] in [0,1]."""
    return _classify(ad, error, clean)[0]


def recount(quality, carriers):
    """Replace r5 on the full input axis. Keep the quality and exposure fits."""
    if not quality.applied:
        return quality
    carriers = np.asarray(carriers, dtype=np.float64)
    if carriers.shape != quality.rule_bits.shape:
        raise ValueError("recount needs one expected count per original site")
    bits = quality.rule_bits & _QUALITY
    bits[carriers < CARRIER_BAND[0]] |= _CARRIERS
    return replace(quality, carriers=carriers, rule_bits=bits)


def _dot(x, y):
    """Sum sample products at each site without materializing a second tile."""
    return np.einsum("ij,ij->j", x, y)


def _products(depth, signed):
    """Unbiased powers of the conditional mean of a ±1 read.

    m_k averages products over distinct reads. Multiplying each product
    by the sum of signs adds a new read or cancels one of k repeated
    signs. The recurrence needs no enumeration, even at high depth.
    """
    # Carry d*m_k. Each equation needs matching depth support.
    d = np.where(depth >= 3, depth, 0.)
    a = np.where(depth >= 3, signed, 0.)
    b = (a*a - d) / np.maximum(1, d-1)
    c = a*(b-2) / np.maximum(1, d-2)
    fourth = (a*c - 3*b) / np.maximum(1, d-3)
    eligible = d >= 4
    # Ordered pairs of triples. Across libraries multiply the two
    # means. On the diagonal, two triples require six distinct reads.
    # Keep the same depth-product weight in both contributions.
    sa, sb, sc, sd = (np.einsum("ij->j", x) for x in (a, b, c, d))
    fifth = (a*fourth - 4*c) / np.maximum(1, d-4)
    sixth = (a*fifth - 5*fourth) / np.maximum(1, d-5)
    diagonal = np.where(d >= 6, d, 0.)
    m4, m2 = _dot(diagonal, fourth), _dot(diagonal, b)
    return (_dot(d, eligible), _dot(b, eligible), _dot(fourth, eligible),
            sc*sc - _dot(c, c) + _dot(diagonal, sixth),
            sa*sc - _dot(a, c) + m4, sa*sa - _dot(a, a) + m2,
            sb*sb - _dot(b, b) + m4, sb*sd - _dot(b, d) + m2,
            sd*sd - _dot(d, d) + _dot(diagonal, d))


def _background(products):
    """Infer clean homozygote error and unordered heterozygote balance.

    Conditional on dosage, independent reads have mean sign y with
    y²=t=(1−2e)² for homozygotes or u=(1−2h)² for heterozygotes.
    Then E[m4−u m2]=t E[m2−u]. Set Z=m3−t m1 and S=m2−t.
    Both have expectation zero in homozygotes. Among heterozygotes
    E[Z]=y E[S]. If the direction of skew is common within a site,
    E[Zi Zj]=u E[Si Sj] for any two disjoint triples. This includes
    independent reads from one carrier, so a private heterozygote
    can inform the fit. Pool over sites for a typical QC background.
    Mixed library laws and correlated reads can violate these moment
    identities. No dosage prior enters this fit.
    """
    n, second, fourth, cc, ac, aa, bb, b, pairs = products.sum(axis=0)
    u = 0.
    # Alternate the two scalar equations. Abstain if the allele means
    # are inseparable or no physical, stable solution is supported.
    for _ in range(32):
        if second <= u*n:
            break
        t = (fourth - u*second) / (second - u*n)
        den = bb - 2*t*b + t*t*pairs
        if not u < t <= 1 or den <= 0:
            break
        new = max(0., (cc - 2*t*ac + t*t*aa) / den)
        # A tolerance on squared sign means, well below the sampling
        # resolution of either parameter. A negative excess means zero.
        if new < t and abs(new-u) <= 1e-12:
            h = float((1-np.sqrt(new))/2)
            return float((1-np.sqrt(t))/2), (h, 1-h)
        u = new
    return None, None


def _depth_signals(d, complete, sample_depths):
    """Poisson total and conditional multinomial dispersion of depth."""
    sums, cells = sample_depths.T
    rates = np.divide(sums, cells, out=np.zeros(len(sums)), where=cells > 0)
    expected = complete * rates[:, None]
    exposure = expected.sum(axis=0)
    total = d.sum(axis=0)
    depth = 2 * (np.sqrt(total) - np.sqrt(exposure))
    depth[exposure == 0] = np.nan
    # Condition on each total to separate unequal depth from excess
    # dispersion. A missing pair contributes neither exposure nor df.
    df = np.count_nonzero(expected, axis=0) - 1
    expected *= np.divide(total, exposure, out=np.zeros_like(total), where=exposure > 0)
    residual = (d - expected)**2
    np.divide(residual, expected, out=residual, where=expected > 0)
    # Cube-root variance stabilization of a chi-square statistic.
    k = np.maximum(1, df)
    spread = 3*np.sqrt(k/2) * (np.cbrt(residual.sum(axis=0)/k) - 1)
    spread[(total == 0) | (df <= 0)] = np.nan
    return depth, spread


def site_statistics(ad, sample_depths, error):
    """Return float64[sites,9] depth, allele and dosage contrasts.

    Supply pooled exposure and classification error over the full
    contig. Work and scratch are linear in cells of this tile. Carrier
    and wrong-read totals use soft genotypes. Partial pairs contribute
    to neither total depth nor genotype evidence.
    """
    carriers, posterior = _classify(ad, error)
    r, a = np.moveaxis(np.asarray(ad, dtype=np.float64), 2, 0)
    complete = (r >= 0) & (a >= 0)
    d = np.where(complete, r+a, 0.)
    signed = a-r
    # A free dosage mixture can absorb the first two moments of the
    # read law. Only cells with a third read contribute a further
    # contrast for an allelic departure. Keep shallower cells in the
    # mixture fit, the depth rules and the full carrier count.
    posterior[d < 3] = 0.
    p0, p1, p2 = np.moveaxis(posterior, 2, 0)
    depth, spread = _depth_signals(d, complete, sample_depths)
    return np.column_stack((depth, spread, _dot(p1, signed), _dot(p1, d), carriers,
                            _dot(p0, a), _dot(p2, r), _dot(p0, d), _dot(p2, d)))


def _peak(values):
    """Midpoint of the densest interval of one noise SD on either side."""
    x = np.sort(values)
    end = np.searchsorted(x, x+2., side="right")
    count = end - np.arange(len(x))
    first = np.flatnonzero(count == count.max())
    return np.median(.5*(x[first]+x[end[first]-1]))


def _depth_core(depth, spread):
    """Fit the central depth and dispersion population by density overlap.

    Locally maximize mean(f²) / integral(f³)^(2/3) for Gaussian f.
    Hölder's inequality puts the population optimum at the true Gaussian.
    Squaring the density limits the influence of a broad displaced
    population on scale. Start at the marginal peaks on the unit noise
    scale. The estimate assumes ordinary sites form that dense cluster.
    Both marginal widths come from this fit. A shift in total alone
    does not enter the dispersion score, though the two may correlate.
    The overlap weights also locate the ordinary wrong-read rate.
    """
    from scipy.optimize import minimize

    exposed = np.isfinite(depth)
    use = exposed & np.isfinite(spread)
    # A short contig can still identify a depth cluster. Use the joint
    # fit when all exposed markers support dispersion or its own sample
    # reaches the usual screening size.
    if np.count_nonzero(use) >= min(_CALIBRATION_SITES, np.count_nonzero(exposed)):
        pair = np.column_stack((depth[use], spread[use]))
    else:
        # No estimable dispersion (e.g. one library). Fit the observed
        # marginal with the same density and unit noise floor.
        use = exposed
        pair = depth[use, None]
    dim = pair.shape[1]
    origin = np.array([_peak(x) for x in pair.T])
    pair -= origin

    lower = np.tril_indices(dim, -1)

    def factor(x):
        matrix = np.diag(np.exp(x[dim:2*dim]))
        matrix[lower] = x[2*dim:]
        return matrix

    def terms(x):
        inverse = np.linalg.inv(factor(x))
        z = (pair - x[:dim]) @ inverse.T
        exponent = -np.einsum("ij,ij->i", z, z)
        peak = exponent.max()
        w = np.exp(exponent-peak)
        cost = (2/3)*x[dim:2*dim].sum() - peak - np.log(w.mean())
        w /= w.sum()
        shape = 2*inverse.T @ (np.eye(dim)/3 - (z.T*w) @ z)
        gradient = np.r_[-2*inverse.T @ (z.T @ w), shape.diagonal()*np.exp(x[dim:2*dim]), shape[lower]]
        return cost, gradient

    bounds = [(None, None)]*dim + [(0., None)]*dim + [(None, None)]*len(lower[0])
    fit = minimize(terms, np.zeros(len(bounds)), method="L-BFGS-B", jac=True, bounds=bounds,
                   options=dict(ftol=1.e-12, gtol=1.e-8))
    if not fit.success:
        return None
    matrix = factor(fit.x)
    z = (pair - fit.x[:dim]) @ np.linalg.inv(matrix).T
    log_weight = -.5*np.einsum("ij,ij->i", z, z)
    weights = np.zeros(len(depth))
    weights[use] = np.exp(log_weight-log_weight.max())
    centers = origin + fit.x[:dim]
    widths = np.linalg.norm(matrix, axis=1)
    return list(zip(centers.tolist(), widths.tolist(), strict=True)), weights


def _weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    half = .5*cumulative[-1]
    lo, hi = np.searchsorted(cumulative, half), np.searchsorted(cumulative, half, side="right")
    return float(.5*(values[order[lo]]+values[order[hi]]))


def _wrong_reads(wrong, hom, het, weights):
    """Conditional null for posterior wrong reads in either homozygote.

    A heterozygote can leak into a homozygote's soft count, especially
    with skew or extra dispersion. Estimate the typical error fraction
    as a function of the relative heterozygote exposure in that direction.
    One fit pools both directions symmetrically. On the square-root scale
    complete Poisson counts have asymptotic unit noise after doubling.
    Smooth absolute deviations bound each outlying residual's influence.
    """
    from scipy.optimize import minimize

    exposed = hom >= 1
    use = exposed.any(axis=1)
    errors = np.full(len(hom), np.nan)
    w = weights[use]
    # Apply the same site support rule to every tail. Depth weights
    # describe membership in the core. Counting them as a second size
    # cutoff can switch off the error test even on a clean chromosome.
    if len(w) < _CALIBRATION_SITES or not np.any(w):
        return np.zeros(len(hom), bool), TailFit(len(w), reason="too few eligible sites")
    depth = hom[use].sum(axis=1)
    rate = _weighted_median(wrong[use].sum(axis=1)/depth, w)
    # A median of near-zero fractions can hide the whole first count.
    # Its resolution is set by a typical site, even on a long contig.
    # Use the Jeffreys mean after zero errors at that exposure as a floor.
    floor = .5/(1 + _weighted_median(depth, w))
    fraction = het[:, None] / np.maximum(het[:, None] + hom, 1.)
    weight = np.broadcast_to(weights[:, None], hom.shape)[exposed]
    # Optimize a mean so the gradient tolerance has one interpretation
    # on a short arm and a long chromosome alike.
    weight /= weight.sum()
    x = fraction[exposed]
    design = np.column_stack((1.-x, x)) * (2*np.sqrt(hom[exposed]))[:, None]
    target = 2*np.sqrt(wrong[exposed])

    def objective(parameters):
        residual = design @ parameters - target
        scale = np.hypot(1., residual)
        return weight @ (residual**2/(scale+1.)), design.T @ (weight*residual/scale)

    bounds = [(np.sqrt(floor), np.sqrt(.5))]*2
    fit = minimize(objective, np.full(2, np.sqrt(max(floor, rate))), jac=True,
                   method="L-BFGS-B", bounds=bounds, options=dict(ftol=1.e-12))
    if not fit.success:
        return np.zeros(len(hom), bool), TailFit(int(use.sum()), reason="conditional error calibration did not converge")
    a, b = fit.x
    expected = hom*((1.-fraction)*a + fraction*b)**2
    dev = rel_entr(wrong, expected) + rel_entr(hom-wrong, hom-expected)
    root = np.sqrt(np.maximum(0., 2*dev))
    width = max(1., _weighted_median(root[exposed], weight) / ndtri(.75))
    root[(wrong <= expected) | ~exposed] = 0.
    squared = np.einsum("ij,ij->i", root, root) / width**2
    # With two independent normal scores the positive-part sum of
    # squares mixes chi-squares of 0, 1 and 2 df with weights 1:2:1.
    # A single exposed direction gives the usual one-sided tail.
    # Soft dosage assignment makes this a working null.
    with np.errstate(under="ignore"):
        tail = ndtr(-np.sqrt(squared)) + .25*exposed.all(axis=1)*np.exp(-.5*squared)
    errors[use] = -width*ndtri(np.maximum(tail[use], np.finfo(float).tiny))
    flags, rule = _tail(errors, two_sided=False, center=a*a, width=width)
    return flags, replace(rule, leakage_limit=b*b)


# Exposure is local on the input marker grid. On the matched coverage
# controls, 15 or 31 neighbours per flank spread the effect beyond
# the planted tract and discarded real rows. Keep the shorter support.
_DEPTH_FLANK = 7


def _copy_weights(signal, fit):
    """Evidence of at least one unusual high site among the other markers.

    The clean upper-tail probability is p. In a region with extra
    signal, each marker first has a chance u of a genuine excess, with
    u shared across the neighbourhood and a Jeffreys prior. Otherwise it
    still has the clean chance p. Integrate u. Relative to clean data
    the term for j real excesses among h observed highs in n trials is
    choose(h,j) B(j+1/2,n-j+1/2) / (B(1/2,1/2) p^j).

    Estimate p where no other neighbour is high. Independent isolated
    spikes then enter the background, while clusters do not set their
    own baseline. The fraction of elevated regions uses a composite
    likelihood. Overlapping windows cannot establish its precision.
    The weight of j>0 is a sensitivity to off-target reads, not a
    calibrated probability of a duplication. Never repeat edge sites.
    """
    if fit.context_cut is None:
        return None
    high = signal >= fit.context_cut
    if not high.any():
        return None
    axis = np.arange(len(signal))
    start = np.maximum(0, axis - _DEPTH_FLANK)
    end = np.minimum(len(axis), axis + _DEPTH_FLANK + 1)

    def neighbours(mask):
        sums = np.r_[0, mask.cumsum()]
        return sums[end] - sums[start] - mask

    available = np.isfinite(signal)
    nearby = neighbours(high)
    quiet = available & (nearby == 0)
    # Jeffreys predictive rate for a flag in a quiet neighbourhood.
    # The fitted ordinary-depth tail already accounts for some flags.
    isolated = (np.count_nonzero(quiet & high) + .5) / (np.count_nonzero(quiet) + 1.)
    p = max(float(ndtr(-fit.context_cut/fit.scale)), isolated)
    stride = 2*_DEPTH_FLANK + 1
    bins = stride*neighbours(available) + nearby
    histogram = np.bincount(bins)
    used = np.flatnonzero(histogram)
    n, h = np.divmod(used[:, None], stride)
    j = np.arange(stride)
    # Zero combinations for j > h contribute zero mass.
    with np.errstate(divide="ignore", under="ignore"):
        terms = (np.log(comb(h, j)) + betaln(j+.5, np.maximum(n-j, 0)+.5)
                 - betaln(.5, .5) - j*np.log(p))
        ratio = logsumexp(terms, axis=1)
        active = logsumexp(terms[:, 1:], axis=1)
    # Scale the score by the sum of the two likelihoods, so even an
    # overwhelming tail contributes a bounded contrast before division.
    contrast = np.tanh(.5*ratio)

    def score(fraction):
        with np.errstate(divide="ignore"):
            return (histogram[used]*contrast/(1. + (2*fraction-1.)*contrast)).sum()

    if score(0.) <= 0.:
        return None
    fraction = 1. if score(1.) >= 0. else brentq(score, 0., 1.)
    lookup = np.zeros(len(histogram))
    with np.errstate(divide="ignore", under="ignore"):
        denominator = np.logaddexp(np.log1p(-fraction), np.log(fraction)+ratio)
        lookup[used] = np.exp(np.log(fraction)+active-denominator)
    return np.minimum(lookup[bins], 1.)


def _tail(signal, *, two_sided, center, width=None, total_depth=False):
    """Compare expected clean counts to empirical tail counts, ties together.

    For clean mass at most one, n times the fitted normal tail is the
    model's upper estimate of clean sites beyond a given displacement.
    Keep the largest tail whose estimated clean share is affordable. A
    folded signal like imbalance does not identify an ALT direction.
    """
    values = signal[np.isfinite(signal)]
    n = len(values)
    flags = np.zeros(len(signal), bool)
    # The depth tail also supplies soft copy evidence on short axes.
    # Only the caller decides whether to remove markers.
    if not n or (not total_depth and n < _CALIBRATION_SITES):
        return flags, TailFit(n, reason="too few eligible sites")
    scale = width if width is not None else float(np.median(np.abs(signal[np.isfinite(signal)])) / ndtri(.75))
    if not scale:
        return flags, TailFit(n, center, reason="no measurable core width")
    # Each contrast has approximate unit width with observed genotypes
    # and Poisson/binomial noise. Conditioning on AD can shrink the
    # posterior-mean contrast almost to a point. Comparing informative
    # cells to that narrower core wrongly rejects clean sparse sites.
    scale = max(1., scale)
    distance = np.abs(signal) if two_sided else signal
    ordered = np.sort(distance[np.isfinite(distance)])[::-1]
    with np.errstate(under="ignore"):
        expected = (2 if two_sided else 1) * n * ndtr(-ordered / scale)
    ranks = np.arange(1, n+1)
    passed = np.flatnonzero(expected <= _TAIL_FRACTION * ranks)
    if not passed.size:
        return flags, TailFit(n, center, scale, reason="no separated tail")
    # Total depth can support a regional warning even when removing
    # every site in that tail would discard many ordinary markers.
    # Limit outright exclusions to one expected clean loss per contig,
    # retaining the same relative criterion for both tails.
    context_cut = None
    if total_depth:
        context_cut = float(ordered[passed[-1]])
        passed = passed[expected[passed] <= 1.]
        if not passed.size:
            return flags, TailFit(n, center, scale, reason="depth tail exceeds clean-loss budget",
                                  context_cut=context_cut)
    last = passed[-1]
    cut = float(ordered[last])
    flags = distance >= cut
    quartiles = tuple(map(float, np.quantile(ordered[:last+1], [.25, .5, .75])))
    return flags, TailFit(n, center, scale, cut, float(expected[last]),
                          float((last+1)/n), quartiles, context_cut=context_cut)


def inactive_screen(n_sites, *, enabled=True, exposed=None):
    """Return a no-fit decision when calibration is known to be unavailable.

    Before scanning, n_sites bounds the number with any depth exposure.
    After the scan use the actual number. A None result allows fitting.
    """
    available = n_sites if exposed is None else exposed
    if enabled and available >= _CALIBRATION_SITES:
        return None
    why = "site filter off" if not enabled else f"fewer than {_CALIBRATION_SITES} sites with depth exposure"
    return SiteQuality(enabled, False, why, {}, None, None, np.zeros(n_sites, np.uint8),
                       np.full(n_sites, np.nan), ())


def fit_sites(stats, *, enabled=True, drop_uninformative=True, classifier_error=None):
    """Fit tails on the nine site statistics and nine read products per marker.

    r1 screens both total-depth tails. r2 tests excess dispersion.
    For r3 the two endpoints predict the wrong-read fraction as the
    share of heterozygote exposure varies from zero to one.
    The two directional deviances give a single normal-equivalent tail. r4 tests
    the signed heterozygote read difference about zero in units of
    square root of exposure. Require one expected read per tested
    class among cells with at least three reads. Estimate excess spread
    beyond complete-data noise. The four rules can detect overlapping
    causes and need no independence assumption between them.

    A disabled or unsupported filter keeps all rows. Otherwise r5
    records low carrier support even when configured for reporting
    alone. Sorting the four tails costs O(L log L) work and O(L) space.
    """
    depth, dispersion, difference, het, carriers = stats[:, :5].T
    exposed = np.count_nonzero(np.isfinite(depth))
    inactive = inactive_screen(len(stats), enabled=enabled, exposed=exposed)
    if not enabled or not exposed:
        return inactive

    bits = np.zeros(len(stats), np.uint8)
    core = _depth_core(depth, dispersion)
    fits = {}
    extra = None
    if core is None:
        for key, signal in (("r1", depth), ("r2", dispersion), ("r3", None)):
            n = 0 if signal is None else int(np.isfinite(signal).sum())
            fits[key] = TailFit(n, reason="depth calibration did not converge")
    else:
        marginals, weights = core
        for i, signal in enumerate((depth, dispersion)):
            center, width = marginals[i] if i < len(marginals) else (0., None)
            flags, fits[f"r{i+1}"] = _tail(signal-center, two_sided=i == 0, center=center,
                                            width=width, total_depth=i == 0)
            bits[flags] |= 1 << (i+1)
        extra = _copy_weights(depth-fits["r1"].center, fits["r1"])
        if inactive is None:
            flags, fits["r3"] = _wrong_reads(stats[:, 5:7], stats[:, 7:9], het, weights)
            bits[flags] |= 8
    if inactive is not None:
        # Lack of support for hard exclusions does not imply a clean
        # diploid read distribution at every marker.
        return replace(inactive, extra_weight=extra)
    fits["r3"] = replace(fits["r3"], classifier_error=classifier_error)
    imbalance = np.divide(difference, np.sqrt(het), where=het >= 1, out=np.full(len(stats), np.nan))
    flags, fits["r4"] = _tail(imbalance, two_sided=True, center=0.)
    bits[flags] |= 16
    error, balance = _background(stats[bits == 0, 9:])
    rules = tuple(k for k, fit in fits.items() if fit.scale is not None)
    if drop_uninformative:
        rules += ("r5",)
    quality = SiteQuality(True, True, None, fits, error, balance, bits, carriers, rules, extra)
    return recount(quality, carriers.copy())
