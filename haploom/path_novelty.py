"""Can a focal chromosome be one inherited mosaic of the other founders?

Condition on the fitted panel. Replacing a focal bit affects both copies
when it occurs twice and leaves non-carriers unchanged. Pool over samples
before profiling a shared loss or integrating a common donor allele.

Compare each proposed sequence with a mosaic drawn from a competing
set of fitted rows, using the map to locate shared junctions. Charge
the event once across all carriers. Compare complete panel scores
separately. Conditioning on estimated paths and multiplying dependent
per-site predictions give a composite measure of sequence support.
Posterior odds for a biological founder would require calibration.
"""

from dataclasses import dataclass
from math import exp, log, log1p

import numpy as np
from numba import literally, njit

from . import path_data
from .local_sweep import _LANES, _add, _log, _mix_orders, _mul, _outside
from .local_release import redraw_share
from .read_dependence import _view


@dataclass(frozen=True)
class Novelty:
    """Log contrasts [K] and allele leverage [N,K], both in nats.

    Support sums absolute per-sample contrasts of the two forced bits
    averaged over signs before profiling deletion. It measures influence.
    Concentration is the largest sample's fraction of the total support
    (zero if absent). Single marks a sample contributing more
    than all others together. Neither diagnostic gates a count decision.
    """

    contrast: np.ndarray
    support: np.ndarray
    concentration: np.ndarray
    single: np.ndarray


@njit(inline="always")
def _flank_terms(left, right, i, j, linear):
    """Both entry orders and both exits. A diagonal enters only once."""
    x = left[i, j]
    y = left[j, i] if i != j else (0. if linear else -np.inf)
    return (_mul(x, right[i, j], linear), _mul(x, right[j, i], linear),
            _mul(y, right[j, i], linear), _mul(y, right[i, j], linear))


@njit(inline="always")
def _ordered_terms(flank, transfer, width, a, c, linear):
    """Attach the two directed transfer rows, even for repeated labels."""
    f, r = a*width + c, c*width + a
    return (_mul(flank[0], transfer[f, 0], linear), _mul(flank[1], transfer[f, 1], linear),
            _mul(flank[2], transfer[r, 0], linear), _mul(flank[3], transfer[r, 1], linear))


@njit
def _pairs(left, right, transfer, labels, outside, starts, ends, pairs=None, linear=False, center=None):
    """Mass outside each row. Site cavities retain the log pair weights."""
    m = len(labels)
    width = labels[-1] + 1
    scaled = linear or center is not None
    zero = 0. if scaled else -np.inf
    ends.fill(zero)
    outside.fill(zero)
    peak = off = -np.inf
    for i in range(m):
        row = zero
        for j in range(m-1, i-1, -1):
            flank = _flank_terms(left, right, i, j, linear)
            x, y, u, v = _ordered_terms(flank, transfer, width, labels[i], labels[j], linear)
            if center is not None:
                x, y = exp(x-center), exp(y-center)
                u, v = exp(u-center), exp(v-center)
            weight = _add(_add(x, y, scaled), _add(u, v, scaled), scaled)
            if pairs is not None:
                value = log(weight)+center if center is not None else weight
                pairs[i, j] = value
                peak = max(peak, value)
                if i != j:
                    off = max(off, value)
            if i != j:
                # Strictly straddling pairs. _outside adds pairs wholly
                # before and after the excluded row without subtraction.
                outside[j] = _add(outside[j], row, scaled)
            ends[j] = _add(ends[j], weight, scaled)
            row = _add(row, weight, scaled)
        starts[i] = row
    _outside(ends, starts, outside, m, scaled)
    if center is not None:
        for i in range(m):
            outside[i] = log(outside[i]) + center
    return peak, off


@njit(inline="always")
def _partner_weights(mass, row, shared, x, y, linear):
    """Accumulate the partner's two alleles for both possible read origins."""
    # The conditional sign is common only within the focal group.
    ref, alt = (1.-row[0], row[0]) if shared else (row[2], row[3])
    if not linear:
        ref, alt = log(ref), log(alt)
    mass[0] = _add(mass[0], _mul(x, ref, linear), linear)
    mass[1] = _add(mass[1], _mul(x, alt, linear), linear)
    mass[2] = _add(mass[2], _mul(y, ref, linear), linear)
    mass[3] = _add(mass[3], _mul(y, alt, linear), linear)


@njit
def _trials(mass, outside, diagonal, x, y, cell, keep, pooled, scores, linear):
    """Two forced bits and a shared loss, after pooling distinct named partners.

    x and y are the cavity masses of the final, unexplained partner.
    The loss of a focal copy exposes its surviving partner twice. A
    diagonal contributes to each forced bit but cannot emit on loss.
    """
    linear = literally(linear)
    pair, repeated, unknown = cell
    ref = _mix_orders(x, y, unknown[0], unknown[2], linear)
    alt = _mix_orders(x, y, unknown[1], unknown[3], linear)
    ref = _add(_add(outside, ref, linear), _mul(diagonal, repeated[0], linear), linear)
    alt = _add(_add(outside, alt, linear), _mul(diagonal, repeated[1], linear), linear)
    loss = _add(outside, _mul(_add(x, y, linear), unknown[4], linear), linear)

    marginal, shared = mass[0], mass[1]
    signs = 1 + int(keep < 1.)
    support, peak = 0., -np.inf
    for s in range(signs):
        # Reverse only the partners in the focal orientation group.
        x0 = _add(marginal[0], shared[s], linear)
        x1 = _add(marginal[1], shared[1-s], linear)
        y0 = _add(marginal[2], shared[2+s], linear)
        y1 = _add(marginal[3], shared[3-s], linear)
        same0, same1 = _add(x0, y0, linear), _add(x1, y1, linear)
        f = _mix_orders(x1, y1, pair[1], pair[2], linear)
        r = _mix_orders(x0, y0, pair[2], pair[1], linear)
        f = _add(ref, _add(f, _mul(same0, pair[0], linear), linear), linear)
        r = _add(alt, _add(r, _mul(same1, pair[3], linear), linear), linear)
        lost = _add(loss, _mix_orders(same0, same1, repeated[0], repeated[1], linear), linear)
        scores[s, 0] = _log(f, linear)
        scores[s, 1] = _log(r, linear)
        scores[s, 2] = _log(lost, linear)
        peak = max(peak, scores[s, 0], scores[s, 1], scores[s, 2])
        support += (keep if not s else 1.-keep)*abs(scores[s, 0]-scores[s, 1])
    for s in range(signs):
        for bit in range(3):
            pooled[3*s+bit] += scores[s, bit] - peak
    return support


# Amortize normalization over a short power-of-two interval. Both sweeps
# charge the entire interval to the floating-point range check below.
_INTERVAL = 8


@njit
def _centers(head, tail, ratio, skew, rho, sites, prefix, peak, off):
    """Bound each role calculation independently of the length of the bin.

    After a nonzero exchange the role odds are at most 2^54. Until the
    next exchange each emission can increase them by at most (1+s)/(1-s).
    This holds for every positive mixture of the ordered emissions. Keep
    both products in range across one rescaling interval on each flank.

    All trials except loss include the peak pair. Even loss includes
    the largest off-diagonal pair. With log half-range a, replacing an
    emission costs at most 2a either way. Allow 4a for the relative
    range of any contribution against this witness and all m² pairs.
    """
    a = run = longest = 0.
    for t, site in enumerate(sites):
        x, y, z = ratio[site]
        s = abs(skew[site])
        plus, minus = log1p(s), log1p(-s)
        lo, hi = min(x, y+minus, z, 0.), max(x, y+plus, z, 0.)
        prefix[t, 0] = .5*(hi+lo)
        a = max(a, .5*(hi-lo))
        if rho[site] < 1.:
            run = 0.
        run += plus-minus
        longest = max(longest, run)
    odds = max(head.max()-head.min(), tail.max()-tail.min(), 54*log(2.)) + longest
    pairs = 2*log(len(head))
    linear = max(2*odds, peak-off) + (2*_INTERVAL+4)*a + pairs <= path_data._ROOM
    # A term below this log mass, even after the most favorable
    # substitution, contributes less than eps/m² relative to the
    # surviving off-diagonal witness. Keep the complete outside sum.
    return linear, off - 4*a - pairs + log(np.finfo(np.float64).eps)


@njit(inline="always")
def _initial(flank, i, j, linear):
    x, y = flank[i, j], flank[j, i]
    if not linear:
        return x, y
    peak = max(x, y)
    return exp(x-peak), exp(y-peak)


@njit(inline="always")
def _scale(x, y, pos, linear):
    if linear and (pos & (_INTERVAL-1)) == 0:
        scale = 1./(x+y)
        return x*scale, y*scale
    return x, y


@njit
def _sample(packet, linear):
    """One replacement calculation in ordinary or log coordinates."""
    linear = literally(linear)
    (ratio, background, skew, rho, sites, alleles, groups, failure, labels,
     head, tail, outside, pairs, pooled, support, prefix, work, peak, floor) = packet
    mass, diagonal, scores = work
    k = len(labels)-1
    targets = pooled.shape[1]
    unit = 1. if linear else 0.
    zero = 0. if linear else -np.inf
    cells = []
    for t, s in enumerate(sites):
        gl, q, mark = ratio[s], background[s], skew[s]
        # Skip an exact identity only. A neutral cell can still carry
        # an exchange of read origins between its flanking observations.
        flat = gl[0] == gl[1] == gl[2] and mark == 0.
        if rho[s] == 1. and flat and gl[0] == 0.:
            continue
        shift = prefix[t, 0] if linear else 0.
        obs = gl[0]-shift, gl[1]-shift, gl[2]-shift
        source = path_data.site_evidence(obs, q, redraw_share(failure[t], alleles.shape[1]), mark, linear)
        challenge = path_data.site_evidence(obs, q, redraw_share(failure[t], k), mark, linear)
        cells.append((t, source, challenge, path_data.exchange(rho[s], linear), flat))
        mass[t].fill(zero)

    # Only partners of the tested rows need conditional alleles.
    # The carrier posterior and the outside mass always use all pairs.
    for i in range(targets):
        # With no appreciable carrier mass all three challenges equal
        # the untouched outside likelihood to working precision.
        best = -np.inf
        for j in range(k+1):
            best = max(best, pairs[min(i, j), max(i, j)])
        if best < floor:
            continue
        a = labels[i]
        unaffected = exp(outside[i]-peak) if linear else outside[i]
        if pairs[i, i] < floor:
            diagonal.fill(zero)
        for j in range(i, k+1):
            # The unknown partner also closes the pool of named pairs.
            if j < k and pairs[i, j] < floor:
                continue
            c = -1 if j == k else labels[j]
            # The prefix excludes the focal emission and includes its
            # incoming edge. Even a repeated local alias can occupy
            # distinct chromosome slots. A true diagonal starts once.
            u, v = _initial(head, i, j, linear)
            if i == j:
                v = zero
            for idx in range(len(cells)):
                t, source, _, (stay, flip), _ = cells[idx]
                x, y = path_data.transfer_step(u, v, stay, flip, unit, unit, linear)
                f, r = path_data.pair_terms(source, alleles[t], groups[t], a, c, linear)
                prefix[t, 0], prefix[t, 1], prefix[t, 2], prefix[t, 3] = x, y, f, r
                u, v = _scale(_mul(x, f, linear), _mul(y, r, linear), idx, linear)
            u, v = _initial(tail, i, j, linear)
            weight = exp(pairs[i, j]-peak) if linear else 0.
            for idx in range(len(cells)-1, -1, -1):
                t, _, challenge, (stay, flip), flat = cells[idx]
                x, y, f, r = prefix[t, 0], prefix[t, 1], prefix[t, 2], prefix[t, 3]
                if not flat:
                    w, z = _mul(x, u, linear), _mul(y, v, linear)
                    if linear:
                        # Restoring the fitted emission gives the known
                        # whole-bin pair mass. Its ratio to this local sum
                        # removes every arbitrary scale on the two flanks.
                        scale = weight/(w*f + z*r)
                        w, z = w*scale, z*scale
                    if i == j:
                        diagonal[t] = _add(w, z, linear)
                    elif j < k:
                        # Distinct chromosome slots are challenged as free
                        # even when they shared one local allele in the fit.
                        shared = groups[t, a] == groups[t, c] and alleles[t, a, 1] < 1.
                        _partner_weights(mass[t, i, int(shared)], alleles[t, c], shared, w, z, linear)
                        if j < targets:
                            _partner_weights(mass[t, j, int(shared)], alleles[t, a], shared, z, w, linear)
                    else:
                        # All partners of i have now contributed, including
                        # earlier rows where i occupied the second slot.
                        support[i] += _trials(mass[t, i], unaffected, diagonal[t], w, z, challenge,
                                              alleles[t, a, 1], pooled[t, i], scores, linear)
                x, y = path_data.transfer_step(_mul(u, f, linear), _mul(v, r, linear),
                                                stay, flip, unit, unit, linear)
                u, v = _scale(x, y, idx, linear)


@njit(cache=True, nogil=True)
def _cells(ratio, background, skew, rho, sites, bins, alleles, groups, failure, transfer, offsets, aliases,
           left, right, first, stop, pooled, donors):
    """One sample batch over a whole bin. Keep the two sign totals separate."""
    b = bins[0]
    labels = aliases[b]
    width, k, m = len(sites), len(labels)-1, len(labels)
    outside, starts, ends = np.empty(m), np.empty(m), np.empty(m)
    pairs = np.empty((m, m))
    prefix = np.empty((width, 4))
    work = np.empty((width, pooled.shape[1], 2, 4)), np.empty(width), np.empty((2, 3))
    support = np.zeros((stop-first, pooled.shape[1]))
    if first == 0:
        # All sample batches share these donor descriptors. Write them once.
        for t in range(width):
            for i in range(k):
                a = labels[i]
                donors[t, i, 0] = alleles[t, a, 2]
                donors[t, i, 1] = alleles[t, a, 3]
                donors[t, i, 2] = alleles[t, a, 0]
    for n in range(first, stop):
        head, tail = left[n, b], right[n, b]
        terms = transfer[n, offsets[b]:offsets[b+1]]
        # Each unordered pair has at least one order and one exit.
        # Bound the spread using each row's stronger exit. The same
        # lower bound applies to every nonempty outside sum.
        high = low = max(terms[0, 0], terms[0, 1])
        for t in range(1, len(terms)):
            v = max(terms[t, 0], terms[t, 1])
            high, low = max(high, v), min(low, v)
        center = head.max() + tail.max() + high
        if center - (head.min() + tail.min() + low) <= path_data._ROOM:
            peak, off = _pairs(head, tail, terms, labels, outside, starts, ends, pairs, False, center)
        else:
            peak, off = _pairs(head, tail, terms, labels, outside, starts, ends, pairs)
        linear, floor = _centers(head, tail, ratio[n], skew[n], rho[n], sites, prefix, peak, off)
        packet = (ratio[n], background[n], skew[n], rho[n], sites, alleles, groups, failure, labels,
                  head, tail, outside, pairs, pooled, support[n-first], prefix, work, peak, floor)
        if linear:
            _sample(packet, True)
        else:
            _sample(packet, False)
    return support


# Unknown ancestral exposure. A unit exponential prior on the mean
# redraw count makes m geometric with P(m | m>0) = 2**(-m). Integrate
# one rate per mosaic, shared over every interval and every carrier.
# Sixteen Laguerre points reproduce the near-boundary contrasts from
# 32 and 64 points on the development replays. This is a finite
# approximation, particularly for histories requiring many redraws.
_RATES, _WEIGHTS = np.polynomial.laguerre.laggauss(16)
_LOG_MASS = np.log(_WEIGHTS) - _RATES
_POSITIVE = log(_WEIGHTS @ -np.expm1(-_RATES))


@njit(cache=True, nogil=True)
def _donor(pooled, alleles, groups, fractions, focal):
    """A single inherited mosaic with one rate shared by all carriers.

    Factor exp(-rate*gap) out of the joint sum at every boundary. A
    redraw adds expm1(rate*gap) times the previous total, divided equally
    among donors, including the previous one. _LOG_MASS restores the
    common exponential once. Keep the intact and crossed parts positive.
    """
    # Centering a plateau on its best donor gives at least one unit
    # emission. With normalized inputs the next sum is therefore at least
    # expm1(rate*gap)/(K-1). Keep half the exponent range as headroom
    # for the following update even for extremely uneven genetic maps.
    limit = np.sqrt(np.finfo(np.float64).tiny)*(alleles.shape[1]-1)/_RATES[0]
    for gap in fractions:
        if 0. < gap < limit:
            return _ancestral(pooled, alleles, groups, fractions, focal, False)
    return _ancestral(pooled, alleles, groups, fractions, focal, True)


@njit
def _ancestral(pooled, alleles, groups, fractions, focal, linear):
    """One donor recurrence with a common normalization for both histories."""
    linear = literally(linear)
    k = alleles.shape[1]
    zero = 0. if linear else -np.inf
    prior = 1./(k-1) if linear else -log(k-1)
    intact = np.full((len(_RATES), k), prior)
    crossed = np.full((len(_RATES), k), zero)
    scale = np.zeros(len(_RATES))
    emission = np.zeros(k)
    sequence = 0.
    start = 0
    for t in range(len(pooled)):
        x = pooled[t, focal]
        a = alleles[t, focal, 2]
        sequence += np.logaddexp(np.log1p(-a)+x[3], log(a)+x[4])
        peak = -np.inf
        for j in range(k):
            if j == focal:
                continue
            if groups[t, j] == groups[t, focal]:
                alt = alleles[t, j, 2]
                ref, source = 1.-alt, 3
            else:
                ref, alt, source = alleles[t, j, 0], alleles[t, j, 1], 0
            emission[j] += np.logaddexp(log(ref) + x[source], log(alt) + x[source+1])
            peak = max(peak, emission[j])

        # A plateau is one assignment. Only shift after accumulating
        # every marker, even when no single site resolves the donor.
        if t < len(fractions) and fractions[t] == 0.:
            continue
        if peak == -np.inf:
            return sequence - peak
        sequence -= peak
        for j in range(k):
            if j != focal:
                emission[j] = exp(emission[j]-peak) if linear else emission[j]-peak
        emission[focal] = zero
        for i, rate in enumerate(_RATES):
            fresh = zero
            if start:
                gap = fractions[start-1]
                increment = np.expm1(rate*gap)
                if not linear:
                    increment = log(increment) if increment else log(rate)+log(gap)
                fresh = _mul(prior, increment, linear)
            total = zero
            for j in range(k):
                intact[i, j] = _mul(intact[i, j], emission[j], linear)
                crossed[i, j] = _mul(_add(crossed[i, j], fresh, linear), emission[j], linear)
                total = _add(total, _add(intact[i, j], crossed[i, j], linear), linear)
            scale[i] += _log(total, linear)
            for j in range(k):
                intact[i, j] = intact[i, j]/total if linear else intact[i, j]-total
                crossed[i, j] = crossed[i, j]/total if linear else crossed[i, j]-total
        start = t+1
        emission.fill(0.)

    if not np.any(fractions):
        return sequence - scale[0]  # A flat component permits intact donors only.
    value = -np.inf
    for i in range(len(_RATES)):
        mass = zero
        for j in range(k):
            mass = _add(mass, crossed[i, j], linear)
        value = np.logaddexp(value, _LOG_MASS[i] + scale[i] + _log(mass, linear))
    return sequence - value + _POSITIVE


def _fractions(gaps):
    """Locate ancestral redraws by relative genetic length, preserving plateaus."""
    span = gaps.sum()
    return gaps/span if span else np.zeros_like(gaps)


def novelty(data, blocks, grid, panel, gaps, *, messages=None, targets=None):
    """Test leading named rows against a mosaic of all their other donors.

    Supply the same informative blocks and fitted panel as grid, the
    marker-to-marker gaps in Morgans in concatenated block order,
    and optionally grid.messages(panel, flanks=True). Inputs are borrowed.
    The caller's ordered map divides bins by sample and then by donor row.
    Work O(N L K²). Besides shared pair messages and local
    data, O(LK + NK) space and O(K² + NK + WK) per active worker for a
    W-marker bin. Each worker handles one bin at a time.
    """
    blocks = tuple(blocks)
    k = len(panel.frequency)
    sites = sum(len(block.indices) for block in blocks)
    if k < 2 or gaps.shape != (sites-1,) or not np.all(np.isfinite(gaps) & (gaps >= 0.)):
        raise ValueError("need at least two paths and finite nonnegative marker gaps")
    fractions = _view(_fractions(gaps), np.float64)
    if messages is None:
        messages = grid.messages(panel, flanks=True)
    ratio = _view(data.log_ratio, np.float64)
    background = _view(data.background, np.float64)
    skew = _view(data.heterozygote_skew, np.float64)
    rho = _view(data.persistence, np.float64)
    transfer = _view(grid.transfer, np.float64)
    offsets = _view(grid.offsets, np.int64)
    labels = _view(np.column_stack((panel.paths, grid.rows)), np.int64)
    left, right = _view(messages.left, np.float64), _view(messages.right, np.float64)
    targets = k if targets is None else targets
    pooled = np.zeros((sites, targets, 6))
    donors = np.empty((sites, k, 3))
    groups = np.empty((sites, k), np.int64)
    support = np.zeros((len(ratio), targets))
    bins = _view(np.repeat(np.arange(len(grid.starts)), np.diff(np.r_[grid.starts, sites])), np.int64)

    phase = []

    def tasks():
        for block, (a, z) in zip(blocks, grid.spans, strict=True):
            origin = grid.starts[a]
            alleles, group, failure = path_data.site_alleles(block.selected)
            indices = _view(block.indices, np.int64)
            for b in range(a, z):
                start = grid.starts[b] - origin
                stop = grid.starts[b+1] - origin if b+1 < z else len(indices)
                axis, local = slice(grid.starts[b], origin+stop), slice(start, stop)
                rows = labels[b, :-1]
                groups[axis] = group[local, rows]
                phase.append((axis, block.selected.row_orientation, rows[:targets], local))
                part = indices[local], bins[axis], alleles[local], group[local], failure[local]
                # Amortize dispatch over roughly a million marker-pair
                # terms while keeping each sample trajectory intact.
                step = max(1, min(_LANES, (1 << 20) // ((stop-start)*(k+1)*(targets+1))))
                for first in range(0, len(ratio), step):
                    yield part, axis, slice(first, min(first+step, len(ratio)))

    def pool(job):
        part, axis, samples = job
        partial = np.zeros((len(part[0]), targets, 6))
        influence = _cells(ratio, background, skew, rho, *part, transfer, offsets, labels, left, right,
                           samples.start, samples.stop, partial, donors[axis])
        return axis, samples, partial, influence

    for axis, samples, partial, influence in grid.map_work(pool, tasks()):
        pooled[axis] += partial
        support[samples] += influence
        del partial, influence  # Release both before the next job takes the slot.

    def combine(job):
        # One shared orientation and one shared loss across all carriers.
        # A donor in the same group reverses with the focal row, while
        # a donor in another group supplies an absolute bit.
        axis, orientation, rows, local = job
        keep = orientation[rows, local].T
        values = pooled[axis]
        with np.errstate(divide="ignore"):
            same = values[:, :, :3] + np.log(keep)[:, :, None]
            flip = values[:, :, 3:] + np.log1p(-keep)[:, :, None]
        np.logaddexp(same, flip, out=values[:, :, :3])
        np.logaddexp(same[:, :, :2], flip[:, :, 1::-1], out=values[:, :, 3:5])
        for offset in (0, 3):
            bits = values[:, :, offset:offset+2]
            np.maximum(bits, values[:, :, 2:3], out=bits)

    for _ in grid.map_work(combine, phase):
        pass
    evidence = _view(pooled, np.float64)
    groups = _view(groups, np.int64)
    donors = _view(donors, np.float64)
    def compare(i):
        return _donor(evidence, donors, groups, fractions, i)

    contrast = np.fromiter(grid.map_work(compare, range(targets)), float)
    total = support.sum(axis=0)
    fraction = np.divide(support.max(axis=0), total, out=np.zeros_like(total), where=total > 0.)
    return Novelty(contrast, support, fraction, fraction > .5)
