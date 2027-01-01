"""Long-read source, shared quality and base calling for one library on a contig.

Each Poisson start has a single length, homologue, donor, error rate and
retention mark. Joined pieces share quality and donor. Accumulate hits as
they arrive, without storing molecules or read-by-marker incidences.
"""

import math
from functools import cache

import numpy as np

from .libraries import LONG_READ_MIN_BP, READ_QUALITY_MAX, READ_QUALITY_MIN, ReadModel


@cache
def normal_quantiles():
    """The reference depth and quality calibration uses 100,000 midpoint quantiles."""
    from scipy.special import ndtri

    n = 100_000
    z = ndtri((np.arange(n) + 0.5) / n)
    z.flags.writeable = False
    return z


@cache
def _geometry(mean, sigma):
    mu = math.log(mean) - sigma * sigma / 2
    # Integer support extends one base beyond the 4 log-SD upper bound.
    if not math.isfinite(mu) or mu + 4 * sigma >= math.log(np.iinfo(np.int64).max):
        raise ValueError("long-read geometry outside finite int64 bp range")
    high = math.exp(mu + 4 * sigma)
    minimum = LONG_READ_MIN_BP
    maximum = max(minimum + 1, math.ceil(high) + 1)
    if sigma:
        lengths = np.rint(np.exp(mu + sigma * normal_quantiles()))
        expected = np.clip(lengths, minimum, maximum).mean()
    else:
        expected = max(minimum, round(math.exp(mu)))
    return mu, sigma, minimum, maximum, float(expected)


def length(model: ReadModel):
    """Return log-mean, log-SD, minimum, maximum and calibrated coverage in bp."""
    return _geometry(float(model.long_read_mean_bp), float(model.long_read_length_sigma))


def draw_length(rng, geometry):
    """One integer length from the clipped lognormal law."""
    mu, sigma, minimum, maximum, _ = geometry
    value = math.exp(rng.normal(mu, sigma))
    return round(min(maximum, max(minimum, value)))


@cache
def register_length():
    """Share the same length draw with the extra-copy sampler."""
    from numba.extending import register_jitable

    register_jitable(draw_length)


@cache
def _mean_error(mean, sd):
    if not sd:
        return 10.0 ** (-mean / 10)
    q = np.clip(mean + sd * normal_quantiles(), READ_QUALITY_MIN, READ_QUALITY_MAX)
    return float(np.mean(10.0 ** (-q / 10)))


def mean_error(model: ReadModel):
    """Mean per-base error probability under the clipped normal Phred law."""
    return _mean_error(float(model.read_quality_mean), float(model.read_quality_sd))


def mean_other_allele_rate(model: ReadModel):
    """Unconditional substitution into the other allele at an ordinary site."""
    return mean_error(model) * model.substitution_share / 3


def bias_bounds(bp, radius):
    """Half-open marker indices [L,2] including both endpoints at the bp radius."""
    bounds = np.empty((len(bp), 2), np.int64)
    if len(bp):
        r = min(int(radius), int(bp[-1]) - int(bp[0]))
        bounds[:, 0] = np.searchsorted(bp, bp - r)
        right = np.minimum(bp, np.iinfo(np.int64).max - r) + r
        bounds[:, 1] = np.searchsorted(bp, right, side="right")
    return bounds


# A 64-site block stores two int64 totals, a quarter byte per diploid
# marker. Each foreign read looks up complete blocks and scans only fringes.
_BLOCK = 64


def bias_prefix(alleles, present):
    """One reusable prefix per contig for uniformly sampled donors.

    alleles and optional presence are [individual, site, copy]. Return
    int64 [individual, 1 + floor(sites/64), copy] cumulative present ALTs.
    """
    mask = np.empty((0, 0, 2), bool) if present is None else present
    return _prefix_kernel()(alleles, mask)


def _prefix(alleles, mask):
    samples, sites, _ = alleles.shape
    blocks = sites // _BLOCK
    prefix = np.zeros((samples, blocks + 1, 2), np.int64)
    # Scan both homologues together. No masked allele matrix or second
    # pass over block totals is needed. Fringes stay in _foreign_alt.
    for i in range(samples):
        for b in range(blocks):
            left = right = 0
            for j in range(b * _BLOCK, (b + 1) * _BLOCK):
                left += alleles[i, j, 0] * (not mask.size or mask[i, j, 0])
                right += alleles[i, j, 1] * (not mask.size or mask[i, j, 1])
            prefix[i, b + 1, 0] = left + prefix[i, b, 0]
            prefix[i, b + 1, 1] = right + prefix[i, b, 1]
    return prefix


@cache
def _prefix_kernel():
    from numba import njit

    return njit(cache=True, nogil=True)(_prefix)


def _foreign_alt(alleles, present, prefix, source, copy, first, end):
    left = (first + _BLOCK - 1) // _BLOCK
    right = end // _BLOCK
    k = 0
    if left < right:
        k = prefix[source, right, copy] - prefix[source, left, copy]
        for j in range(first, left * _BLOCK):
            if not len(present) or present[source, j, copy]:
                k += alleles[source, j, copy]
        first = right * _BLOCK
    for j in range(first, end):
        if not len(present) or present[source, j, copy]:
            k += alleles[source, j, copy]
    return k


def _alignment(bounds, bases, present, source, bias, power):
    """Precompute local retention for a frequent source in linear work."""
    prefix = np.zeros((len(bases) + 1, 2), np.int64)
    active = bases if present is None else bases * present[source]
    np.cumsum(active, axis=0, out=prefix[1:])
    k = prefix[bounds[:, 1]] - prefix[bounds[:, 0]]
    with np.errstate(over="ignore", under="ignore"):
        return np.exp(-bias * np.power(k, power, dtype=np.float64))


def _windows(bp, peak, width):
    """Sparse proposal windows without visiting empty chromosome stretches.

    Every start reaches only its own width-sized block and the next one.
    Merge the ordered pairs of blocks beside occupied markers, assigning
    their maximum retention multiplier as a bound on reachable targets.
    """
    block = (bp - bp[0]) // width
    first = np.r_[0, 1 + np.flatnonzero(block[1:] != block[:-1])]
    edge = np.repeat(bp[0] + width * block[first], 2)
    edge[::2] -= width
    multiplier = np.repeat(np.maximum.reduceat(peak, first), 2)
    starts = np.r_[0, 1 + np.flatnonzero(edge[1:] != edge[:-1])]
    envelope = np.maximum.reduceat(multiplier, starts)
    edges = edge[starts]
    widths = np.minimum(width, bp[-1] - edges + 1)
    active = envelope > 0
    return edges[active], widths[active], envelope[active]


def _proposals(rng, bp, envelope_target, geometry, depth, model):
    width, expected = geometry[3:]
    span = int(bp[-1]) + 1 - int(bp[0]) + width
    if int(bp[-1]) + width > np.iinfo(np.int64).max:
        raise ValueError("long-read endpoint outside int64 bp range")
    edges, widths, envelope = _windows(bp, envelope_target, width)
    weight = envelope * widths
    rate = (depth / expected) * weight
    starts = rng.poisson(rate)

    # With unmodulated starts, the partner of a chimera can fall in a
    # marker-free gap. Preserve that probability even though the gaps
    # are omitted. By Poisson splitting, the only other required class
    # is an inactive primary and an active partner. With modulated starts,
    # windows with no reachable site already have zero proposal density.
    active = 1.0
    if (model.chimera_share and not (model.count_dispersion or model.region_depth_cv or model.site_depth_cv
                                     or model.site_loss_fraction or model.site_loss_fine_fraction)
            and np.all(envelope_target == envelope_target[0])):
        active = widths.sum() / span
    extra = rng.poisson(rate * model.chimera_share * (1 - active)) if active < 1 else np.zeros_like(starts)
    return edges, widths, envelope, weight.cumsum(), starts, extra, active


def _joined(start, peak, a, partner, partner_peak, b, minimum, mismap):
    """Place both segments. Only the shorter segment can report misplaced bases."""
    if min(a, b) < minimum:
        if mismap and a + b >= minimum:
            if a <= b:
                return (partner + b, a, partner_peak, True), (partner, b, partner_peak, False)
            return (start, a, peak, False), (start + a, b, peak, True)
        if a < minimum:
            a = 0
        if b < minimum:
            b = 0
    return (start, a, peak, False), (partner, b, partner_peak, False)


def _emit(rng, bp, target, segment, copy, source, error, emitters, mapping, calling, counts):
    start, size, peak, moved = segment
    if not size or not peak:
        return
    row, donor, own, alleles, present, fractions, own_fraction = emitters
    bias, power, bounds, own_align, donor_align, prefix = mapping
    substitution, pull_scale, factor, convert, extending, strength = calling
    # Competing deletion and third-base errors are independent losses.
    indels = error * (1 - substitution)
    other = error * substitution / 3
    retained = (1 - indels / 2) * (1 - 2 * other)
    pull = min(1.0, error * pull_scale)
    mark = rng.random() * peak
    for j in range(np.searchsorted(bp, start), len(bp)):
        if bp[j] >= start + size:
            break
        if mark >= target[j] or len(present) and not present[source, j, copy]:
            continue
        # Mismapped sequence draws an unrelated base from this homologue.
        # Resample a deleted source site from the conditional law on
        # present bases. This avoids rejection loops on sparse copies.
        site = rng.integers(0, len(bp)) if moved else j
        if moved and len(present) and not present[source, site, copy]:
            p = own_fraction[copy] if source == row else fractions[source, copy]
            allele = int(rng.random() < p)
        else:
            allele = own[site, copy] if source == row else alleles[source, site, copy]
        keep = retained
        if bias:
            if source == row:
                keep *= own_align[j, copy]
            elif source == donor:
                keep *= donor_align[j, copy]
            else:
                k = _foreign_alt(alleles, present, prefix, source, copy, bounds[j, 0], bounds[j, 1])
                keep *= math.exp(-bias * float(k) ** power)
        # A context indel converts OR loses the base. Compute unconditional
        # survivor and unchanged masses, including the saturated case i=1.
        indel = min(1.0, indels * factor * strength[j]) if extending[j] == allele else 0.0
        unchanged = keep * (1 - indel) * (1 - other)
        if allele == 1:
            unchanged *= 1 - pull
        u = rng.random()
        if u < keep * ((1 - indel) + indel * convert):
            called = allele ^ int(u >= unchanged)
            if counts[j, called] == np.iinfo(np.int64).max:
                raise OverflowError("long-read count exceeds int64 range")
            counts[j, called] += 1


def _sample(rng, bp, target, windows, geometry, quality, chimera, mixture, emitters, mapping, calling, counts):
    # Each library consumes its private stream in start-window order.
    # Parallelism is across independent samples, contigs and replicates.
    edges, widths, envelope, weight, starts, extra, active = windows
    quality_mean, quality_sd = quality
    join, minimum, mismap = chimera
    n, bleed, share = mixture
    row, donor = emitters[:2]
    for w in range(len(edges)):
        for r in range(starts[w] + extra[w]):
            x = edges[w] + rng.integers(0, widths[w])
            a = draw_length(rng, geometry)
            copy = rng.integers(0, 2)
            phred = min(READ_QUALITY_MAX, max(READ_QUALITY_MIN, rng.normal(quality_mean, quality_sd)))
            error = 10.0 ** (-phred / 10)
            source = row
            if bleed and rng.random() < bleed:
                other = rng.integers(0, n - 1)
                source = other + int(other >= row)
            if share and rng.random() < share:
                source = donor  # Dedicated contamination overrides uniform bleed.
            peak = envelope[w]
            if r < starts[w] and (not join or rng.random() >= join):
                _emit(rng, bp, target, (x, a, peak, False), copy, source, error, emitters, mapping, calling, counts)
                continue
            if r >= starts[w]:
                y, partner_peak = x, peak
                x, peak = 0, 0.0
            elif active < 1 and rng.random() >= active:
                y, partner_peak = 0, 0.0
            else:
                q = np.searchsorted(weight, rng.random() * weight[-1], side="right")
                q = min(q, len(weight) - 1)
                y, partner_peak = edges[q] + rng.integers(0, widths[q]), envelope[q]
            cut = max(1, round(rng.random() * a))
            partner_copy = rng.integers(0, 2)
            left, right = _joined(x, peak, cut, y, partner_peak, a - cut, minimum, rng.random() < mismap)
            _emit(rng, bp, target, left, copy, source, error, emitters, mapping, calling, counts)
            _emit(rng, bp, target, right, partner_copy, source, error, emitters, mapping, calling, counts)


@cache
def _kernel():
    from numba import njit
    from numba.extending import register_jitable

    register_length()
    for function in (_foreign_alt, _joined, _emit):
        register_jitable(function)
    return njit(cache=True, nogil=True)(_sample)


def _mapping(bp, model, own, alleles, present, row, donor, bleed, prefix, bounds):
    bias, power = model.reference_bias, model.reference_bias_power
    own_align = donor_align = np.empty((0, 2))
    if not bias:
        bounds = np.empty((0, 2), np.int64)
    else:
        if bounds is None:
            bounds = bias_bounds(bp, model.reference_bias_window_bp)
        own_align = _alignment(bounds, own, present, row, bias, power)
        if donor >= 0:
            donor_align = _alignment(bounds, alleles[donor], present, donor, bias, power)
        if bleed and prefix is None:
            prefix = bias_prefix(alleles, present)
    if prefix is None:
        prefix = np.empty((0, 0, 2), np.int64)
    return bias, power, bounds, own_align, donor_align, prefix


def present_alt_fraction(bases, present):
    """Probability of ALT at a uniform present marker, per homologue.

    A wholly absent copy cannot emit at the target either.
    """
    count = present.sum(axis=-2)
    alt = np.sum(bases, where=present, axis=-2, dtype=np.int64)
    return alt / np.maximum(1, count)


def long_reads(bp, depth, target, model: ReadModel, rng, *, own, alleles, present, row, n, donor, share,
               context_allele, context_strength, bias_prefix=None, envelope_target=None, donor_fractions=None,
               bounds=None):
    """Return primary int64 REF and ALT counts [L,2] for recipient row.

    bp is sorted int64. target multiplies the sample depth at each site,
    including dropout. Supply the compensated pre-dropout envelope_target
    to preserve chimera partner placement. Context is a per-site allele
    (-1 off) and nonnegative strength. own [L,2] includes misread, while
    alleles and optional present [M,L,2] contain all potential donors.
    Uniform bleed uses other rows among the first n sequenced individuals.
    A positive share replaces those molecules or own reads with donor.
    For repeated calls with bleed and mapping bias, share bias_prefix
    across the contig. A shared bounds array belongs to this bp axis
    and radius. The caller owns the sample-specific NumPy Generator.
    """
    counts = np.zeros((len(bp), 2), np.int64)
    if not len(bp) or not depth:
        return counts
    if share and not 0 <= donor < len(alleles):
        raise ValueError("long-read contamination needs a known donor")
    if envelope_target is None:
        envelope_target = target
    geometry = length(model)
    windows = _proposals(rng, bp, envelope_target, geometry, depth, model)
    bleed = model.foreign_read_share if n > 1 else 0.0
    donor = int(donor) if share else -1
    mapping = _mapping(bp, model, own, alleles, present, row, donor, bleed, bias_prefix, bounds)
    if present is None:
        present = np.empty((0, 0, 2), bool)
    own_fraction = np.empty(0)
    if len(present) and model.chimera_share and model.chimera_mismap_share:
        if donor_fractions is None:
            donor_fractions = present_alt_fraction(alleles, present)
        own_fraction = present_alt_fraction(own, present[row])
    if donor_fractions is None:
        donor_fractions = np.empty((0, 2))
    emitters = int(row), donor, own, alleles, present, donor_fractions, own_fraction
    quality = model.read_quality_mean, model.read_quality_sd
    chimera = model.chimera_share, model.chimera_min_segment_bp, model.chimera_mismap_share
    mixture = int(n), bleed, float(share)
    pull = model.reference_pull / mean_error(model) if model.reference_pull else 0.0
    calling = (model.substitution_share, pull, model.context_factor, model.context_convert,
               context_allele, context_strength)
    _kernel()(rng, bp, target, windows, geometry, quality, chimera, mixture, emitters, mapping, calling, counts)
    return counts
