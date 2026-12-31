"""Physical read dependence from complete AD, before library or genotype inference.

For depths X and Y the Poisson model with H expected common contributions
gives E[(X-Y)²] = E[X+Y] - 2H + E[X-Y]². Estimate the last term by
(X-Y) times a prediction of the mean difference from *other* libraries.
Their spatial profile is shared, their molecule lengths need not be.
This targets twice the expected common count divided by the sum of
expected depths, equal to the overlap fraction for equal marginal rates.
When common and private counts are compressed by the same variance ratio,
the squared increment scales by that ratio. Fit the marginal dispersion of
each library before normalizing its increments. Only then can samples
share an overlap estimate. This identifies count dependence under
the model, not molecule identity conditional on the realized depths.

An individual-specific intensity contrast depresses this moment. Estimate
its unstructured part in a physical control band and expose the remaining
ambiguity. This assumes independent libraries, little sharing in the control
and regional intensity changing slowly across it. Long molecules in the
control suppress the offset. Regional breaks inside it can inflate it.
In particular there is no unique decomposition of arbitrary latent depth
variation into common molecules and intensity covariance from AD alone.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.special import ndtri, stdtrit

from ._arrays import readonly as _view

# A 250–500 kb control separates 120 kb spans from multi-Mb regional changes
# in the physical controls. It does not truncate the measured curve.
_CONTROL = 250_000
# Bounded conditional block deletion. Errors can be optimistic if the
# dependence spans several of these regions.
_REGIONS = 24
_ALPHA = .05


@dataclass(frozen=True)
class ReadDependence:
    """Inclusive upper lag edges in bp and sample × lag curves.

    Signed estimates, conditional standard errors and QC weights are distinct.
    Unavailable bins have zero weight and infinite error. The fitted range
    and QC reach are per sample. A working zero does not prove independence.
    Dispersion includes the finite sample correction for the row mean.
    Offset is the supported positive intensity adjustment per sample.
    Increment_scale is the fitted divisor for one library, common to
    all lags. Pooled and pooled_se summarize normalized overlaps by lag.
    Variance propagation includes common geographic deletions through
    both fits and conditions on the estimated reliabilities.
    The neighbour mass SE is the regional jackknife over contributing
    lags, holding their selection and confidence offsets fixed.
    """

    upper_bp: np.ndarray
    pairs: np.ndarray
    exposure: np.ndarray
    dispersion: np.ndarray
    dispersion_se: np.ndarray
    local_covariance: np.ndarray
    control: np.ndarray
    control_se: np.ndarray
    offset: np.ndarray
    unseparated: np.ndarray
    raw: np.ndarray
    pooled: np.ndarray
    pooled_se: np.ndarray
    reliability: np.ndarray
    increment_scale: np.ndarray
    excess: np.ndarray
    standard_error: np.ndarray
    clipped: np.ndarray
    range_bp: np.ndarray
    status: np.ndarray
    applied_tail: np.ndarray
    weights: np.ndarray
    reach_bp: np.ndarray
    omitted: np.ndarray
    omitted_upper: np.ndarray
    neighbour_mass: np.ndarray
    neighbour_mass_se: np.ndarray

    def intensity_bounds(self):
        """Population-moment sensitivity to unresolved individual variation.

        With stationary residual intensity variance V in Poisson units
        and nonnegative spatial correlation rho, raw = phi - V(1-rho).
        The two endpoints let rho run from 1 to 0 at each lag. They assume
        equal relative dispersion across the contributing markers, use
        fitted moments and exclude sampling uncertainty. For compressed
        counts vary the divisor from the row dispersion to one. Where
        even a deletion has no exposure return the full physical range.
        """
        valid = np.isfinite(self.standard_error)
        f = self.dispersion[:, None]
        lower = np.clip(1. - _ratio(1. - self.raw, np.minimum(f, 1.)), 0., 1.)
        upper = np.clip(self.raw + np.maximum(f - 1., 0.), 0., 1.)
        return np.where(valid, lower, 0.), np.where(valid, upper, 1.)


@dataclass(frozen=True)
class DependenceRows:
    """One batch of complete sample rows with the same raw marker axis."""

    upper_bp: np.ndarray
    sites: np.ndarray
    pairs: np.ndarray
    exposure: np.ndarray
    dispersion: np.ndarray
    dispersion_se: np.ndarray
    local_covariance: np.ndarray
    control: np.ndarray
    control_se: np.ndarray
    offset: np.ndarray
    raw: np.ndarray
    deleted: np.ndarray
    baseline_deleted: np.ndarray


def _edges(span):
    """25 bp through typical mate gaps, then quarter octaves. No read-length cap."""
    if not span:
        return np.empty(0, dtype=np.int64)
    edges = set(range(25, 501, 25))
    k = 1
    while (edge := round(500 * 2 ** (k / 4))) < span:
        edges.add(edge)
        k += 1
    edges.update((_CONTROL - 1, 2 * _CONTROL - 1))
    return np.array(sorted(x for x in edges if x < span) + [span], dtype=np.int64)


def _margins(ad, passing):
    n, length = ad.shape[:2]
    means = np.zeros(n)
    depth = np.zeros(length, np.int64)
    exposure = np.zeros(length)
    for i in range(n):
        count = 0
        for j in range(length):
            a, b = ad[i, j, 0], ad[i, j, 1]
            if passing[j] and a >= 0 and b >= 0:
                x = np.int64(a) + b
                means[i] += x
                depth[j] += x
                count += 1
        if count:
            means[i] /= count
            for j in range(length):
                if passing[j] and ad[i, j, 0] >= 0 and ad[i, j, 1] >= 0:
                    exposure[j] += means[i]
    return means, depth, exposure


def _sums(pos, ad, passing, means, depth, exposure, upper, region):
    """Count all unordered complete pairs and deletions touching either end.

    For x = depth minus library mean, r = depth minus site prediction,
    (x_s-x_t)(r_s-r_t) expands into four separable terms. Prefix sums of
    depth, r and xr suffice for any contiguous partner interval. The first
    sweep counts every pair and attributes it to its left region. The
    reverse contribution only needs partners in another region.
    """
    n, length = ad.shape[:2]
    moments = np.zeros((n, _REGIONS + 1, len(upper) + 1, 2))
    pairs = np.zeros((n, len(upper)), np.int64)
    sites = np.zeros(n, np.int64)
    local = np.zeros(n)
    bp = np.empty(length, np.int64)
    group = np.empty(length, np.int64)
    residual = np.empty(length)
    total = np.zeros(length + 1, np.int64)
    resid = np.zeros(length + 1)
    product = np.zeros(length + 1)
    for i in range(n):
        mu = means[i]
        size = 0
        for j in range(length):
            a, b = ad[i, j, 0], ad[i, j, 1]
            if not passing[j] or a < 0 or b < 0:
                continue
            observed = np.int64(a) + b
            other = exposure[j] - mu
            # No other exposed sample gives no site-specific contrast.
            expected = mu * (depth[j] - observed) / other if other > 0 else mu
            r = observed - expected
            bp[size], group[size], residual[size] = pos[j], region[j], r
            total[size + 1] = total[size] + observed
            resid[size + 1] = resid[size] + r
            product[size + 1] = product[size] + (observed - mu) * r
            own = region[j]
            moments[i, own, 0, 0] += observed
            moments[i, own, 0, 1] += (observed - mu) * r
            size += 1
        sites[i] = size
        moments[i, 0, 0, 0] = total[size]
        moments[i, 0, 0, 1] = product[size]
        # Estimate how much apparent overdispersion is spatial. Conditional
        # on independent Poisson counts at local intensity lambda, one
        # adjacent squared difference divided by two and a disjoint
        # flanking mean both have expectation lambda. Their covariance
        # estimates regional intensity variance. Leave an intervening
        # marker at each side. Molecules touching a flank and one endpoint
        # can also contribute, so removing this signal is conservative.
        if size > 5 and mu > 0:
            sum_q = sum_z = sum_qz = 0.
            for j in range(2, size - 3):
                delta = float(total[j + 1] - total[j]) - (total[j + 2] - total[j + 1])
                q = .5 * delta * delta
                z = .5 * ((total[j - 1] - total[j - 2]) + (total[j + 4] - total[j + 3]))
                sum_q += q
                sum_z += z
                sum_qz += q * z
            local[i] = (sum_qz - sum_q * sum_z / (size - 5)) / ((size - 5) * mu)

        # One monotonically moving cursor per upper edge. Each interval
        # starts at the previous edge, so no second boundary scan. Skip
        # empty initial bins, especially before the nearest other region.
        for reverse in range(2):
            pointers = np.zeros(len(upper), np.int64)
            start = 0
            for j in range(size):
                own = group[j]
                if reverse:
                    if j and own != group[j - 1]:
                        start = j
                    if not start:
                        continue
                    edge = start
                    nearest = bp[j] - bp[edge - 1]
                else:
                    if j + 1 == size:
                        break
                    edge = j + 1
                    nearest = bp[edge] - bp[j]
                x = total[j + 1] - total[j]
                for k in range(np.searchsorted(upper, nearest), len(upper)):
                    if reverse:
                        right = edge
                        left = pointers[k]
                        while left < right and bp[j] - bp[left] > upper[k]:
                            left += 1
                        edge = left
                    else:
                        left = edge
                        right = max(left, pointers[k])
                        while right < size and bp[right] - bp[j] <= upper[k]:
                            right += 1
                        edge = right
                    pointers[k] = edge
                    number = right - left
                    if number:
                        y = total[right] - total[left]
                        mass = number * x + y
                        contrast = ((x - mu) * (number * residual[j] - (resid[right] - resid[left]))
                                    + (product[right] - product[left]) - residual[j] * (y - number * mu))
                        moments[i, own, k + 1, 0] += mass
                        moments[i, own, k + 1, 1] += contrast
                        if not reverse:
                            moments[i, 0, k + 1, 0] += mass
                            moments[i, 0, k + 1, 1] += contrast
                            pairs[i, k] += number
                    if edge == 0 or edge == size:
                        break
    return sites, pairs, moments, local


def _neighbours(pos, upper, weights):
    mass = np.ones(len(pos))
    lo = 0
    for k in range(len(weights)):
        hi = upper[k]
        if weights[k] > 0:
            # Sorted markers, two intervals on either side of each anchor.
            a = b = c = d = 0
            for j in range(len(pos)):
                while a < j and pos[j] - pos[a] > hi:
                    a += 1
                b = max(a, b)
                while b < j and pos[j] - pos[b] > lo:
                    b += 1
                c = max(c, j + 1)
                while c < len(pos) and pos[c] - pos[j] <= lo:
                    c += 1
                d = max(c, d)
                while d < len(pos) and pos[d] - pos[j] <= hi:
                    d += 1
                mass[j] += weights[k] * (b - a + d - c)
        lo = hi
    return 1. / mass


@cache
def _kernels():
    from numba import njit
    return tuple(njit(cache=True, nogil=True)(f) for f in (_margins, _sums, _neighbours, _group_weights))


def lag_groups(bp, upper, weights):
    """Occupied neighbour intervals per anchor on a bounded discovery block.

    The same open-left, closed-right distance bins as neighbor_weights.
    A block has many different allele comparisons at fixed coordinates.
    Keep one index for all libraries and all comparisons. A bin occupies
    at most one slice on each side, even on a dense long-read block.
    """
    lags = np.flatnonzero(weights.any(axis=0))
    if not len(lags) or not len(bp):
        return _view(np.zeros(len(bp)+1), np.int64), _view(np.empty((0, 3)), np.int32)
    lo = np.r_[0, upper[:-1]][lags]
    hi = upper[lags]
    width = len(bp)

    def left(x):
        return np.searchsorted(x, x[:, None] - hi), np.searchsorted(x, x[:, None] - lo)

    a, b = left(bp)
    c, d = left(bp[-1] - bp[::-1])
    begin = np.column_stack((a, width - d[::-1]))
    end = np.column_stack((b, width - c[::-1]))
    sites, bins = np.nonzero(end > begin)
    offsets = np.r_[0, np.cumsum(np.bincount(sites, minlength=width))]
    # Discovery blocks contain at most 800 markers. Bin indices and
    # offsets here are local indices, never genomic coordinates.
    ranges = np.column_stack((begin[sites, bins], end[sites, bins], lags[bins % len(lags)]))
    return _view(offsets, np.int64), _view(ranges, np.int32)


def _group_weights(measured, offsets, ranges, weights):
    """The QC overlap sum on common coordinates, across many masks."""
    n, width = measured.shape
    weight = np.ones((n, width))
    count = np.zeros(width+1, np.int64)
    for i in range(n):
        for t in range(width):
            count[t+1] = count[t] + measured[i, t]
        for t in range(width):
            if measured[i, t]:
                size = 1.
                for p in range(offsets[t], offsets[t+1]):
                    other = count[ranges[p, 1]] - count[ranges[p, 0]]
                    size += weights[i, ranges[p, 2]] * other
                weight[i, t] = 1. / size
    return weight


def group_exposure(measured, bp, upper, weights):
    groups = lag_groups(np.asarray(bp, dtype=np.int64), np.asarray(upper, dtype=np.int64), weights)
    curve = _view(weights, np.float64)
    mass = _kernels()[3](_view(measured, bool), *groups, curve)
    return *groups, curve, mass


def neighbor_weights(positions_bp, upper_bp, weights):
    """QC weight 1/(1 + sum of working sharing) over sorted eligible sites."""
    if len(weights) != len(upper_bp):
        raise ValueError("one read sharing weight required per lag")
    return _kernels()[2](_view(positions_bp, np.int64), _view(upper_bp, np.int64),
                         _view(weights, np.float64))


def _inputs(ad, passing):
    if ad.ndim != 3 or ad.shape[1:] != (len(passing), 2) or ad.dtype != np.int32:
        raise ValueError("expected signed int32 AD [sample, site, allele] and one mask per site")
    return _view(ad, np.int32), _view(passing, bool)


def read_margins(ad, passing):
    """On row partitions concatenate means and sum the two site vectors."""
    return _kernels()[0](*_inputs(ad, passing))


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator > 0)


def _se(deleted):
    """Jackknife over physical regions, conditional on the fitted depth factors."""
    return np.sqrt(_REGIONS - 1) * deleted.std(axis=1)


def read_moments(positions_bp, ad, passing, sample_means, site_depth, site_exposure):
    """One batch of whole-contig rows, with global margins from read_margins.

    Inputs use the unfiltered marker axis. Positions are increasing int64 bp,
    passing marks r1–r4 survivors. Missing either AD component excludes the
    cell. Within a row the same cursors span every marker partition.
    """
    pos = _view(positions_bp, np.int64)
    ad, passing = _inputs(ad, passing)
    if (len(pos) != len(passing) or len(site_depth) != len(pos) or len(site_exposure) != len(pos)
            or len(sample_means) != len(ad) or np.any(pos[1:] <= pos[:-1])):
        raise ValueError("expected aligned depth margins and increasing positions_bp")
    valid = np.flatnonzero(passing)
    origin = int(pos[valid[0]]) if len(valid) else 0
    span = int(pos[valid[-1]]) - origin if len(valid) else 0
    upper = _edges(span)
    cuts = np.array([origin + k * (span + 1) // _REGIONS for k in range(1, _REGIONS)])
    region = np.searchsorted(cuts, pos, side="right") + 1
    sites, pairs, sums, local = _kernels()[1](
        pos, ad, passing, _view(sample_means, np.float64), _view(site_depth, np.int64),
        _view(site_exposure, np.float64), _view(upper, np.int64), _view(region, np.int64))

    # Convert endpoint contributions to delete-one-region moments.
    sums[:, 1:] = sums[:, :1] - sums[:, 1:]
    dispersion = _ratio(sums[:, :, 0, 1], sums[:, :, 0, 0])
    mass, contrast = sums[:, :, 1:, 0], sums[:, :, 1:, 1]
    near = (upper >= _CONTROL) & (upper < 2 * _CONTROL)
    scale = mass[:, :, near].sum(2)
    control = _ratio(contrast[:, :, near].sum(2) - scale, scale)
    control_se = np.where((scale > 0).all(1), _se(control[:, 1:]), np.inf)
    # Subtract only the supported unstructured contrast. The remaining
    # excess dispersion could be regional depth or unresolved variation.
    offset = np.maximum(0, np.minimum(dispersion - 1,
                                     control - ndtri(1 - _ALPHA) * control_se[:, None]))
    offset = np.maximum(0., offset - np.maximum(0., local[:, None]))
    dispersion_se = np.where((sums[:, :, 0, 0] > 0).all(1), _se(dispersion[:, 1:]), np.inf)
    raw = _ratio(mass - contrast, mass)
    deleted = raw[:, 1:] + offset[:, 1:, None]
    # A deletion without any pair exposure cannot estimate uncertainty.
    deleted[mass[:, 1:] <= 0] = np.nan
    # The geographic deletions are paired with those of each lag. Hold
    # the row mean and its original degrees of freedom fixed throughout.
    adjusted = _ratio(dispersion[:, 1:] * sites[:, None], sites[:, None] - 1)
    return DependenceRows(upper, sites, pairs, mass[:, 0].copy(), dispersion[:, 0].copy(),
                          dispersion_se, local, control[:, 0].copy(), control_se, offset[:, 0].copy(),
                          raw[:, 0].copy(), deleted, adjusted - offset[:, 1:])


def _pool(values, deleted, valid, variance):
    """One random-effects projection across libraries, in the input units.

    Deduct sampling noise from between-library variation. Each valid row
    gets its own value times reliability plus a share of the common mean.
    Apply this same projection to every paired geographic deletion in place.
    """
    count = valid.sum(0)
    mean = _ratio(np.where(valid, values, 0.).sum(0), count)
    centered = np.where(valid, values - mean, 0.)
    spread = _ratio((centered**2).sum(0), count - 1)
    error = np.where(count > 1, np.sqrt(_ratio(spread, count)), np.inf)
    signal = np.maximum(0., spread - _ratio(np.where(valid, variance, 0.).sum(0), count))
    weight = np.where(count > 1, _ratio(np.broadcast_to(signal, variance.shape), signal + variance), 1.) * valid
    common = (1. - weight) / np.maximum(1, count)
    estimate = np.where(valid, mean + weight * centered, values)
    totals = np.where(valid[:, None], deleted, 0.).sum(0)
    deleted *= weight[:, None]
    deleted += common[:, None] * totals
    return estimate, weight, common, signal, spread, mean, error


def _project_variance(variance, weight, common):
    """Independent error components. A row also contributes to its own mean."""
    return weight * (weight + 2 * common) * variance + common**2 * variance.sum(0)


def _scale(baseline, deleted, valid, floor):
    """Estimate the unit of depth variation once per library.

    Underdispersion in one sample must not disappear when unstructured
    or regional intensity raises another sample's dispersion. Estimate
    heterogeneity here, not from the subsequent evidence of overlap.
    """
    variance = np.maximum(_se(deleted)**2, (floor * np.minimum(1., baseline))**2)
    variance[~valid] = 0.
    fitted, weight, common, *_ = _pool(baseline, deleted, valid, variance)
    u = _project_variance(variance, weight, common)
    # Discount the part of the projected squared deficit explained by
    # sampling noise. For h=1-fitted > 0 remove max(0, h-u/h) from one.
    all_fits = np.column_stack((fitted, deleted))
    scale = np.minimum(1., all_fits + _ratio(np.broadcast_to(u[:, None], all_fits.shape), 1. - all_fits))
    scale[~valid] = 1.
    return scale[:, 0], scale[:, 1:]


def _overlap(values, deleted, valid, exposure, noise, scale, scale_deleted):
    """Normalize once, then pool in overlap units.

    With V the crossed squared increment (1-values), common and private
    innovations of variance-to-mean ratio b give V = b(1-phi). Each
    paired deletion carries both changes through the linearization
    d(phi) = (-dV + (1-phi) db) / b, including any shared baseline error.
    """
    overlap = np.where(exposure > 0, 1. - (1. - values) / scale[:, None], 0.)
    deleted += (1. - overlap[:, None]) * (scale_deleted - scale[:, None])[:, :, None]
    deleted += scale[:, None, None] - 1.
    deleted /= scale[:, None, None]
    deleted[:] = np.where(valid[:, None], deleted, 0.)
    resolution = 1 / (exposure + 1)
    block = _se(deleted)**2
    relative = np.where(np.isfinite(noise), noise, 0.)[:, None]
    variance = np.maximum.reduce((block, resolution**2, ((1. - overlap) * relative)**2))
    estimate, weight, common, signal, spread, mean, se = _pool(overlap, deleted, valid, variance)
    count = valid.sum(0)
    # The sampling SD of the variance under independent Gaussian rows
    # gives a conservative working scale when noise subtraction nearly
    # erases heterogeneity. This is approximate for these dependent rows.
    tau2_eff = np.maximum(signal, spread * np.sqrt(2. / np.maximum(1, count - 1)))
    extra = _project_variance(np.where(valid, variance - block, 0.), weight, common)
    conditional = _se(deleted)**2 + extra + (1. - weight)**2 * tau2_eff
    error = np.where(valid, np.maximum(np.sqrt(conditional), resolution), np.inf)
    return estimate, error, mean, se, weight, overlap


def _quantile(upper, active):
    """One-sided Student threshold conditional on the selected lag tests.

    A span S cannot hold more than S/d disjoint intervals of length d.
    Use this as a smooth cap on the nominal deletion degrees of freedom.
    This small-sample approximation limits spurious support from opposing
    chromosome ends. Evaluate once per distinct per-library test count.
    """
    df = np.minimum(_REGIONS - 1, upper.max(initial=0) / upper)
    count = np.maximum(1, active.sum(1))
    occupied = np.flatnonzero(np.bincount(count))
    critical = stdtrit(df, 1 - _ALPHA / occupied[:, None])
    return critical[occupied.searchsorted(count)]


def finish_dependence(packets):
    """Merge row batches in sample order. All belong to one marker axis."""
    rows = tuple(packets)
    upper = rows[0].upper_bp
    if any(not np.array_equal(p.upper_bp, upper) for p in rows[1:]):
        raise ValueError("read dependence batches have different lags")

    def join(name):
        return np.concatenate([getattr(p, name) for p in rows])

    sites, pairs, exposure = join("sites"), join("pairs"), join("exposure")
    raw, deleted = join("raw"), join("deleted")
    dispersion, offset = join("dispersion"), join("offset")
    # For Poisson X,Y with common expected count H, the covariance of
    # (X-m)^2-X and (Y-m)^2-Y is 2H^2. The ordered sum, diagonal included,
    # supplies a dispersion noise scale even if a molecule spans several
    # jackknife regions. Estimate correlation from the semivariogram.
    correlation = np.clip(1. - _ratio(1. - raw, dispersion[:, None]), 0., 1.)
    correlation[exposure <= 0] = 0.
    effective = sites + 2 * (pairs * correlation**2).sum(1)
    floor = _ratio(np.sqrt(2 * effective), sites)
    noise = np.maximum(join("dispersion_se"), floor)
    dispersion = _ratio(dispersion * sites, sites - 1)
    active = np.isfinite(noise) & (dispersion > offset)
    scale, scale_deleted = _scale(dispersion - offset, join("baseline_deleted"), active, floor)
    valid = np.isfinite(deleted).all(1) & active[:, None]
    values = np.where(exposure > 0, raw + offset[:, None], 0.)
    excess, se, pooled, pooled_se, reliability, own = _overlap(
        values, deleted, valid, exposure, noise, scale, scale_deleted)
    clipped = np.clip(excess, 0., 1.)
    # Scan every occupied bin, including isolated mate lobes. Control the
    # nominal one-sided burden per library. Require positive own overlap so a
    # pooled tail bin cannot leak false reach onto independent libraries.
    positive = own > 0.
    fitted = positive & (excess > _quantile(upper, valid) * se)
    extent = np.max(upper * fitted, axis=1, initial=0)
    horizon = np.max(upper * valid, axis=1, initial=0)
    status = np.where(extent == horizon, "unresolved",
                      np.where(extent > 0, "resolved_within", "none_detected"))

    # In the first omitted octave, allow an extra conservative QC weight.
    # This does not extend the fitted range for grouping molecular events.
    first = np.min(np.where(valid & (upper > extent[:, None]), upper, np.inf),
                   axis=1, initial=np.inf)
    limit = np.maximum(2. * extent, first)
    tail = (valid & (extent[:, None] > 0) & (upper > extent[:, None]) &
            (upper <= limit[:, None]))
    # Charge every tested lag even when the individual estimate
    # rules it out. Keep the same eligibility for both kinds of weight.
    added = np.where(tail & positive, np.clip(excess - _quantile(upper, tail) * se, 0., 1.), 0.)
    weights = np.where(fitted, clipped, added)
    applied = weights > 0.
    reach = np.max(upper * applied, axis=1, initial=0)

    # A bin contributes the mean number of its eligible neighbours times
    # the overlap. Sum delete-one curves before computing mass uncertainty.
    neighbours = _ratio(2. * pairs, sites[:, None])
    omitted = (neighbours * tail * excess).sum(1)
    omitted_se = _se(np.einsum("ik,ijk->ij", neighbours * tail, deleted))
    omitted_upper = np.maximum(0, omitted + ndtri(1 - _ALPHA) * omitted_se)
    mass = (neighbours * weights).sum(1)
    # Condition on selection and the fitted tail offsets. A positive
    # tail weight still varies with its own regional overlap estimate.
    mass_se = _se(np.einsum("ik,ijk->ij", neighbours * applied, deleted))
    return ReadDependence(
        upper, pairs, exposure, dispersion, noise, join("local_covariance"),
        join("control"), join("control_se"), offset,
        np.maximum(0, dispersion - 1 - offset), raw, pooled, pooled_se, reliability,
        np.broadcast_to(scale[:, None], raw.shape), excess,
        se, np.abs(excess - clipped), extent, status, added, weights, reach, omitted,
        omitted_upper, mass, np.where(horizon > 0, mass_se, np.inf))


def fit_read_dependence(positions_bp, ad, passing):
    """Fit one sample batch directly. Larger callers partition by sample."""
    return finish_dependence([read_moments(positions_bp, ad, passing, *read_margins(ad, passing))])
