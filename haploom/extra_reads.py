"""Additional reads in a simulated library.

An ordinary duplication adds independent counts at the local cell depth.
A collapsed paralog adds clipped molecules with the local regional depth.
Other-species molecules map in conserved windows at a specified mean
share of mapped observations. The two clipped sources have no base errors.
"""

from functools import cache

import numpy as np

from . import long_reads, paired_reads
from .libraries import random_words, uniform


def _dosage(copies):
    """Allele-specific copy counts [sites, 2] for one diploid."""
    result = np.empty(copies.shape, np.int8)
    for base in (0, 1):
        result[:, base] = copies[:, 0] == base
        result[:, base] += copies[:, 1] == base
    return result


def bleed_totals(n, copies, collapsed_copies):
    """Compute once across all models. Only sequenced rows 0..n-1 can bleed."""
    dosage = count = None
    if copies is not None:
        dosage = np.zeros(copies.shape[1:], np.int64)
        # Reduce one source row at a time to bound scratch independently of n.
        for pair in copies[:n]:
            dosage += _dosage(pair)
    if collapsed_copies is not None:
        count = collapsed_copies[:n].sum(axis=0, dtype=np.int64)
    return dosage, count


def _mix(values, total, row, donor, share, bleed, n, *, by_allele=False):
    """Effective copy counts after donor substitution and uniform bleed."""
    own = _dosage(values[row]) if by_allele else values[row]
    result = ((1 - share) * (1 - bleed)) * own
    if bleed and share < 1:
        result += ((1 - share) * bleed / (n - 1)) * (total - own)
    if share:
        result += share * (_dosage(values[donor]) if by_allele else values[donor])
    return result


def _duplicates(ad, dosage, depth, target, error, repeat, rng):
    """Poisson superposition by reported allele, conditional on source dosage."""
    sites = np.flatnonzero((dosage[:, 0] + dosage[:, 1] > 0) & (target > 0))
    if sites.size:
        intensity = (0.5 * depth * target[sites, None]) * dosage[sites]
        # Independent Poisson thinning into correct and flipped reads.
        parents = rng.poisson((1 - error) * intensity + error * intensity[:, ::-1])
        ad[sites] += parents
        if repeat:
            # A PCR copy inherits its parent's reported allele, including
            # any error, before an additional independent base error.
            ad[sites] += rng.poisson(repeat * ((1 - error) * parents + error * parents[:, ::-1]))


def _external_hits(bp, offsets, windows, starts, lengths, mate, weight, difference):
    """Clipped intervals on each window's local bp axis, with overlapping mates counted once."""
    for i in range(len(windows)):
        w = windows[i]
        length = lengths[i]
        a, b, c, d = paired_reads.mate_bounds(
            bp, offsets[w], offsets[w + 1], starts[i], length, mate if mate else length
        )
        value = weight[i] if len(weight) else 1
        difference[a] += value
        difference[b] -= value
        c = max(c, b)
        difference[c] += value
        difference[d] -= value


def _poisson(rate, probabilities):
    """Invert a common Poisson CDF at physical-coordinate-indexed draws."""
    from scipy.stats import poisson

    counts = poisson.ppf(probabilities, rate)
    if not np.all(counts < 2**63):
        raise ValueError("exogenous count exceeds int64 range")
    return counts.astype(np.int64)


class _External:
    """One fixed external genome. A new occupied window cannot redraw its neighbours."""

    def __init__(self, bp, bases, model, geometry, axes):
        self.geometry = geometry
        self.mate = model.read_length_bp
        self.width = model.exogenous_window_bp
        self.retention = (1 - model.site_loss_fraction / 2) * (1 - model.site_loss_fine_fraction / 2)
        self.conserved = model.exogenous_window_fraction
        # Independent sites use absolute bp, fragments use within-window
        # offsets. All technologies of a given kind share these axes.
        key = ("external", geometry is None)
        if key not in axes:
            sites = np.flatnonzero(bases >= 0)
            pos = bp[sites]
            windows = offsets = None
            if geometry is not None:
                windows, first = np.unique(pos // self.width, return_index=True)
                offsets = np.append(first, len(pos))
                pos %= self.width
            axes[key] = sites, bases[sites], pos, windows, offsets
        self.sites, self.allele, self.bp, self.windows, self.offsets = axes[key]

    def add(self, ad, depth, share, repeat, rng):
        # Expected extra depth per conserved site, before uncalled-base loss.
        rate = depth * self.retention * (share / (1 - share)) / self.conserved
        if self.geometry is None:
            counts = _poisson(rate, uniform(self.bp, rng))
        else:
            counts = self._fragments(rate, repeat, rng)
        ad[self.sites, self.allele] += counts

    def _fragments(self, rate, repeat, rng):
        from scipy.special import ndtri

        mu, sigma, low, high, covered = self.geometry
        span = self.width + high
        if span > np.iinfo(np.int64).max:
            raise ValueError("exogenous read start span exceeds int64 bp")
        counts = _poisson(rate * (span / covered), uniform(self.windows, rng))
        stop = counts.cumsum()
        if np.any(stop < 0):
            raise ValueError("too many exogenous reads")
        # Key by physical window and within-window ordinal. Reset only this
        # private generator to reuse the same channel offsets in each tile.
        base = random_words(self.windows, rng)
        state = rng.bit_generator.state
        difference = np.zeros(len(self.bp) + 1, np.int64)
        # 64K fragments bound each eight-byte scratch vector to 512 KiB.
        tile = 1 << 16
        for first in range(0, int(stop[-1]), tile):
            numbers = np.arange(first, min(first + tile, stop[-1]))
            groups = stop.searchsorted(numbers, side="right")
            keys = base[groups] + (numbers - stop[groups] + counts[groups]).astype(np.uint64)
            rng.bit_generator.state = state
            starts = (uniform(keys, rng) * span).astype(np.int64) - high
            raw = mu + sigma * ndtri(uniform(keys, rng))
            if not self.mate:
                with np.errstate(over="ignore", under="ignore"):
                    raw = np.exp(raw)
            lengths = np.rint(np.clip(raw, low, high)).astype(np.int64)
            weight = 1 + _poisson(repeat, uniform(keys, rng)) if repeat else np.empty(0, np.int64)
            _kernels()[0](self.bp, self.offsets, groups, starts, lengths, self.mate, weight, difference)
        return difference[:-1].cumsum()


def _collapsed_hits(bp, lo, hi, copies, allele, prefix, loss, ad, depth, regional, geometry,
                    mate, bias, power, repeat, rng):
    """Poisson starts clipped to the emitting segment. No per-read buffers."""
    mu, sigma, low, high, covered = geometry
    for segment in range(len(copies)):
        first, stop = lo[segment], hi[segment]
        if first == stop or not copies[segment]:
            continue
        left = bp[first] - high + 1
        while first < stop:
            # Within each disjoint start window, the local maximum bounds
            # every reachable marker. Poisson thinning by a *single* mark
            # per molecule gives the same joint law as the segment maximum.
            right, end, following, peak = paired_reads.start_window(bp, regional, first, left, high, stop)
            width = right - left + 1
            rate = depth * copies[segment] * peak * (width / covered)
            if rate > paired_reads._MAX_MEAN:
                raise ValueError("collapsed read count exceeds int64 Poisson range")
            for _ in range(rng.poisson(rate)):
                start = left + rng.integers(0, width)
                if mate:
                    length = paired_reads.fragment_length(rng, mu, sigma, low, high)
                else:
                    length = long_reads.draw_length(rng, geometry)
                a, b, c, d = paired_reads.mate_bounds(bp, first, end, start, length, mate if mate else length)
                if mate and bias:
                    a, b, c, d = paired_reads.mapped_bounds(
                        a, b, c, d, prefix[b] - prefix[a], prefix[d] - prefix[c],
                        bias, power, rng.random(), rng.random(),
                    )
                else:
                    c = max(c, b)
                mark = rng.random() * peak
                weight = 1 + rng.poisson(repeat) if repeat else 1
                for side in range(2):
                    for j in range(a if not side else c, b if not side else d):
                        if mark < regional[j] and (not len(loss) or rng.random() >= loss[j]):
                            ad[j, allele[j]] += weight
            first = following
            if first < stop:
                left = max(right + 1, bp[first] - high + 1)


@cache
def _kernels():
    from numba import njit

    paired_reads.register_helpers()
    long_reads.register_length()
    return tuple(njit(cache=True, nogil=True)(f) for f in (_external_hits, _collapsed_hits))


class _Collapsed:
    def __init__(self, bp, segments, psv, ancestral, model, geometry, axes):
        self.bp = bp
        self.geometry = geometry
        self.mate = model.read_length_bp
        self.bias = model.reference_bias
        self.power = model.reference_bias_power
        self.radius = model.reference_bias_window_bp
        if "collapsed" not in axes:
            allele = np.array(ancestral, dtype=np.int8)
            if psv is not None:
                allele[psv] = 1
            ids = segments.index(bp)
            sites = np.flatnonzero(ids >= 0)
            axes["collapsed"] = (bp.searchsorted(segments.start), bp.searchsorted(segments.end),
                                 allele, sites, ids[sites], np.concatenate(([0], allele.cumsum(dtype=np.int64))))
        self.lo, self.hi, self.allele, self.sites, self.segment, self.prefix = axes["collapsed"]
        self.loss = None
        # One shared loss profile is useful for repeated libraries.
        # Other radii or strengths use transient row workspace.
        if not self.mate and self.bias:
            key = self.radius, self.bias, self.power
            if "loss" not in axes:
                axes["loss"] = key, self._loss()
            if axes["loss"][0] == key:
                self.loss = axes["loss"][1]

    def _loss(self):
        # Each segment is a separate emitting copy. Even if two segments
        # touch, no molecule can carry the neighbouring segment's ALT.
        bounds = long_reads.bias_bounds(self.bp, self.radius)[self.sites]
        left = np.maximum(bounds[:, 0], self.lo[self.segment])
        right = np.minimum(bounds[:, 1], self.hi[self.segment])
        k = self.prefix[right] - self.prefix[left]
        loss = np.zeros(len(self.bp))
        with np.errstate(over="ignore"):
            loss[self.sites] = -np.expm1(-self.bias * k.astype(float) ** self.power)
        return loss

    def add(self, ad, copies, haploid_depth, regional, repeat, rng):
        if self.geometry is None:
            sites = self.sites
            rates = haploid_depth * copies[self.segment] * regional[sites]
            ad[sites, self.allele[sites]] += rng.poisson(rates)
        else:
            loss = self.loss
            if loss is None:
                loss = self._loss() if not self.mate and self.bias else np.empty(0)
            _kernels()[1](self.bp, self.lo, self.hi, copies, self.allele, self.prefix, loss, ad,
                          haploid_depth, regional, self.geometry, self.mate, self.bias, self.power, repeat, rng)


def _geometry(model):
    if model.long_read_mean_bp:
        return long_reads.length(model)
    if model.read_length_bp:
        return model.fragment_mean_bp, model.fragment_sd_bp, *paired_reads.fragment_law(model)
    return None


class _Extras:
    def __init__(self, bp, model, n, copies, collapsed, collapsed_copies, psv, foreign_allele,
                 ancestral, totals, axes):
        self.n = n
        self.bleed = model.foreign_read_share if n > 1 else 0.
        self.copies = copies
        self.counts = collapsed_copies
        if self.bleed and totals is None:
            totals = bleed_totals(n, copies, collapsed_copies)
        self.total, self.collapsed_total = totals if totals is not None else (None, None)
        self.long_error = None
        if copies is not None and model.long_read_mean_bp:
            self.long_error = long_reads.mean_other_allele_rate(model)
        self.collapsed = self.external = None
        if collapsed is not None and len(collapsed.start):
            self.collapsed = _Collapsed(bp, collapsed, psv, ancestral, model, _geometry(model), axes)
        if foreign_allele is not None:
            if "mapped" not in axes:
                axes["mapped"] = np.any(foreign_allele >= 0)
            if axes["mapped"]:
                self.external = _External(bp, foreign_allele, model, _geometry(model), axes)

    def add(self, ad, *, row, depth, target, regional, donor, share, duplicate, error_rate, exogenous, rng):
        """Add to int64 AD[L,2] in place, before final uncalled-base loss.

        depth is the effective sample depth. regional[L] contains site and
        regional factors. target[L] also includes cell dispersion and dropout.
        The donor replaces share of the library, uniform bleed applies to
        the remainder. Supply a fresh Generator for this recipient.
        """
        if not depth or (self.copies is None and self.collapsed is None and not (self.external and exogenous)):
            return
        # Give the two clipped processes separate streams. A change to
        # primary copy dosage must not reshuffle the external observations.
        seeds = rng.integers(2**64, size=2, dtype=np.uint64)
        repeat = duplicate / (1 - duplicate)
        mixture = row, donor, float(share), self.bleed, self.n
        if self.copies is not None:
            dosage = _mix(self.copies, self.total, *mixture, by_allele=True)
            error = error_rate if self.long_error is None else self.long_error
            _duplicates(ad, dosage, depth, target, error, repeat, rng)
        if self.collapsed is not None:
            copies = _mix(self.counts, self.collapsed_total, *mixture)
            if np.any(copies):
                segment_rng = np.random.Generator(np.random.Philox(key=int(seeds[0])))
                self.collapsed.add(ad, copies, float(depth) / 2, regional, repeat, segment_rng)
        if self.external is not None and exogenous:
            external_rng = np.random.Generator(np.random.Philox(key=int(seeds[1])))
            self.external.add(ad, depth, exogenous, repeat, external_rng)


def prepare(bp, model, n, copies, collapsed, collapsed_copies, psv, foreign_allele, *, ancestral,
            totals=None, axes=None):
    """Prepare one read model on increasing int64 marker positions bp[L].

    The n sequenced rows precede any hidden donors. copies[M,L,2] gives
    ordinary extra alleles (-1 absent). collapsed_copies[M,P] gives copy
    number by segment. psv[L] overrides binary ancestral[L] at collapsed
    variants. foreign_allele[L] is -1 outside conserved windows. Supply
    None for absent processes and share bleed_totals across read models.
    A shared axes dictionary belongs to this chromosome's marker and
    window layout. Input tables are borrowed, read-only. Only add
    mutates a caller's AD.
    """
    return _Extras(bp, model, n, copies, collapsed, collapsed_copies, psv, foreign_allele, ancestral, totals,
                   {} if axes is None else axes)
