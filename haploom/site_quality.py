"""Contig-level site QC on public, signed AD[sample, site, REF/ALT].

Sum sample_depth over disjoint tiles, then concatenate site_statistics in
genome order. Fit the empirical tails once on that whole marker axis.
Sample QC and read sharing consume passing (rules 1–4). Only rule 5 is
recounted after sample QC. No call uses GT, names, hidden genotypes or
pedigree information. Each scan receives one worker's bounded tile.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import ndtr, ndtri

from .dosages import _TOL, cohort
from .emissions import _counts, emissions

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


def sample_depth(ad):
    """Return int64[sample,2] of depth sums and complete pairs, including 0,0.

    Partial AD does not identify a total. Exclude the whole cell from
    both sums. Add across tiles before estimating a sample's exposure.
    """
    data = _counts(ad)
    complete = (data[..., 0] >= 0) & (data[..., 1] >= 0)
    d = np.zeros(complete.shape, dtype=np.int64)
    np.add(data[..., 0], data[..., 1], dtype=np.int64, where=complete, out=d)
    return np.column_stack((d.sum(axis=1), complete.sum(axis=1)))


def _classify(ad, clean=None):
    """Fit dosage and count weighted responsibilities, without prior mass."""
    p, seen = emissions(ad)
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


def expected_carriers(ad, clean):
    """Re-estimate carriers [site] with case weights clean[sample] in [0,1]."""
    return _classify(ad, clean)[0]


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
    # All ordered pairs of different samples via products of marginals
    # minus the diagonal. Reuse each site's four marginal sums.
    sa, sb, sc, sd = (np.einsum("ij->j", x) for x in (a, b, c, d))
    return (_dot(d, eligible), _dot(b, eligible), _dot(fourth, eligible),
            sc*sc - _dot(c, c), sa*sc - _dot(a, c), sa*sa - _dot(a, a),
            sb*sb - _dot(b, b), sb*sd - _dot(b, d), sd*sd - _dot(d, d))


def _background(products):
    """Infer clean homozygote error and unordered heterozygote balance.

    Conditional on dosage, independent reads have mean sign y with
    y²=t=(1−2e)² for homozygotes or u=(1−2h)² for heterozygotes.
    Then E[m4−u m2]=t E[m2−u]. Set Z=m3−t m1 and S=m2−t.
    Both have expectation zero in homozygotes. Among heterozygotes
    E[Z]=y E[S]. If the direction of skew is common within a site,
    E[Zi Zj]=u E[Si Sj] for different libraries. The two equations
    are pooled across sites, so this is a typical background for QC.
    Mixed library laws can violate it. No dosage prior enters this fit.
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


def site_statistics(ad, sample_depths):
    """Return float64[sites,16] sufficient summaries for the contig screen.

    Supply summed sample_depth from the same samples over the full
    contig. Work and scratch are linear in cells of this tile. Carrier
    and wrong-read totals use soft genotypes. Partial pairs contribute
    to neither total depth nor genotype evidence.
    """
    carriers, posterior = _classify(ad)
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
    wrong = _dot(p0, a) + _dot(p2, r)
    hom = _dot(p0+p2, d)
    contrast = _dot(p1, signed)
    het = _dot(p1, d)
    depth, spread = _depth_signals(d, complete, sample_depths)
    return np.column_stack((depth, spread, wrong, hom, contrast, het, carriers,
                            *_products(d, signed)))


def _tail(signal, *, two_sided, center=None):
    """Compare expected clean counts to empirical tail counts, ties together.

    For clean mass at most one, n times the fitted normal tail is the
    model's upper estimate of clean sites beyond a given displacement.
    Keep the largest tail whose estimated clean share is affordable. A
    folded signal like imbalance does not identify an ALT direction.
    """
    values = signal[np.isfinite(signal)]
    n = len(values)
    flags = np.zeros(len(signal), bool)
    if n < _CALIBRATION_SITES:
        return flags, TailFit(n, reason="too few eligible sites")
    if center is None:
        center = float(np.median(values))
        signal = signal - center
    scale = float(np.median(np.abs(signal[np.isfinite(signal)])) / ndtri(.75))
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
    last = passed[-1]
    cut = float(ordered[last])
    flags = distance >= cut
    quartiles = tuple(map(float, np.quantile(ordered[:last+1], [.25, .5, .75])))
    return flags, TailFit(n, center, scale, cut, float(expected[last]),
                          float((last+1)/n), quartiles)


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


def fit_sites(stats, *, enabled=True, drop_uninformative=True):
    """Fit empirical tails on the concatenated site_statistics of one contig.

    r1 screens both total-depth tails, r2 excess dispersion. For r3
    the center is the median wrong-read fraction and the displacement
    is a difference of twice square roots of wrong counts. r4 tests
    the signed heterozygote read difference about zero in units of
    square root of exposure. Require one expected read per tested
    class among cells with at least three reads. Estimate excess spread
    beyond complete-data noise. The four rules can detect overlapping
    causes and need no independence assumption between them.

    A disabled or unsupported filter keeps all rows. Otherwise r5
    records low carrier support even when configured for reporting
    alone. Sorting the four tails costs O(L log L) work and O(L) space.
    """
    depth, dispersion, wrong, hom, difference, het, carriers = stats[:, :7].T
    inactive = inactive_screen(len(stats), enabled=enabled, exposed=np.count_nonzero(np.isfinite(depth)))
    if inactive is not None:
        return inactive

    bits = np.zeros(len(stats), np.uint8)
    rate = None
    supported = hom >= 1
    errors = np.full(len(stats), np.nan)
    if supported.any():
        rate = float(np.median(wrong[supported] / hom[supported]))
        errors[supported] = 2*(np.sqrt(wrong[supported]) - np.sqrt(rate*hom[supported]))
    imbalance = np.divide(difference, np.sqrt(het), where=het >= 1, out=np.full(len(stats), np.nan))
    fits = {}
    for i, (signal, both, center) in enumerate(((depth, True, None), (dispersion, False, None),
                                                  (errors, False, rate), (imbalance, True, 0.)), 1):
        flags, fits[f"r{i}"] = _tail(signal, two_sided=both, center=center)
        bits[flags] |= 1 << i
    error, balance = _background(stats[bits == 0, 7:])
    rules = tuple(k for k, fit in fits.items() if fit.scale is not None)
    if drop_uninformative:
        rules += ("r5",)
    quality = SiteQuality(True, True, None, fits, error, balance, bits, carriers, rules)
    return recount(quality, carriers.copy())
