"""Conditional chromosome scores for two ordered copying paths.

A copy persists across edge b with probability 1-reset[b], otherwise
it draws from p, possibly drawing itself. Copies transition independently.
p is stationary and the chain is reversible. A representative read
selects one copy. Its role can switch throughout a bin and persist
across bin edges. Every bin appears once. These conditional
scores do not account for learning the local rows from the same data,
or for dependence among relatives.

State (i,j) puts the currently designated copy first. Exchanging the
two physical copies exchanges both labels and roles, so we can omit
a separate role axis without losing their dependence. Both directions
store log likelihoods relative to the stationary measure p⊗p. Only
the bin transfer has to be transposed on the reverse pass.
"""

from dataclasses import dataclass
from math import exp, expm1, log, log1p, sqrt

import numpy as np
from numba import literally, njit

from .local_sweep import _add, _log, _mul, _prob
from .path_data import _compose

_LOG_TWO = log(2.0)
_LOG_TINY = log(np.finfo(np.float64).tiny)


@dataclass(frozen=True)
class Messages:
    """Optional arrays are absent unless requested. M includes unexplained.

    log_likelihood[N] is in nats. draws[M] sums posterior initial draws
    and redraws over both copies, including same-label draws. A frequency
    fit sums over its observed libraries. Full posterior and cavity queries
    keep the entire sample axis, including each missing library’s prior.
    cavity[N,B,M,M] is the pair distribution at each bin after erasing
    every observation in its span and guards, with paths and p held fixed.
    Rebinding across an omitted interval removes role information.
    posterior has the same shape and uses all observations, with the
    incoming designated copy first. Average both margins for a random copy.
    left and right exclude just this bin and preserve the directed order.
    left is log predictive probability before the bin. right is log
    suffix likelihood after the bin, normalized to mean one under p⊗p.
    swaps[B-1,M-1,M-1] maximizes a whole-cohort log contrast at each
    junction over the normalized geometric and both endpoint weights.
    Unexplained mass is unchanged. These contrasts nominate complete
    paths for a stationary refit. No per-library choice of weights.
    """

    log_likelihood: np.ndarray
    draws: np.ndarray
    cavity: np.ndarray | None
    swaps: np.ndarray | None
    left: np.ndarray | None
    right: np.ndarray | None
    posterior: np.ndarray | None
    scales: np.ndarray | None  # [sample, bin, prefix through / suffix after]


@njit
def _sum_log(x):
    peak = x.max()
    if peak == -np.inf:
        return peak
    mass = 0.0
    for i in range(x.size):
        mass += exp(x[i] - peak)
    return peak + log(mass)


@njit
def _margins(x, p, row, col, linear, tally=None):
    """Both integrals of a directed pair, and pᵀ X p.

    On the backward pass also integrate each fresh slot against the other
    slot's predictive margin. Both sums use the same pair entries.
    """
    linear = literally(linear)
    zero = 0. if linear else -np.inf
    col.fill(zero)
    if tally is not None:
        margin, fresh = tally
        fresh.fill(zero)
    total = zero
    for i in range(len(p)):
        acc = direct = zero
        for j in range(len(p)):
            f = x[i, j]
            acc = _add(acc, _mul(f, p[j], linear), linear)
            col[j] = _add(col[j], _mul(f, p[i], linear), linear)
            if tally is not None:
                direct = _add(direct, _mul(f, margin[j, 1], linear), linear)
                fresh[j] = _add(fresh[j], _mul(f, margin[i, 0], linear), linear)
        if tally is not None:
            fresh[i] = _add(fresh[i], direct, linear)
        row[i] = acc
        total = _add(total, _mul(acc, p[i], linear), linear)
    return total


@njit(inline="always")
def _move(x, row, col, total, z, r, result, linear, predictive=None):
    """Propagate both labels through independent redraws, then divide by z.

    With s=1-r, the numerator is s² Xij + sr [(Xp)i + (pᵀX)j] + r² pᵀXp.
    Both passes use the forward normalizer, including on a plateau.
    """
    stay = 1.-r if linear else log1p(-r)
    draw = r if linear else log(r)
    # One common normalizer for the entire matrix. _log_floor
    # bounds the reciprocal before admitting scaled arithmetic.
    inverse = 1./z if linear else -z
    scaled = _mul(stay, inverse, linear)
    keep = _mul(stay, scaled, linear)
    both = _mul(_mul(draw, draw, linear), _mul(total, inverse, linear), linear)
    # The same scaled margins s Xp/z, s Xᵀp/z enter the next pair
    # prediction and the counts of fresh copies on the backward pass.
    for i in range(len(row)):
        u = _mul(scaled, row[i], linear)
        v = _mul(scaled, col[i], linear)
        if predictive is not None:
            p, margin, b = predictive
            margin[b, i, 0] = _mul(p[i], _add(draw, u, linear), linear)
            margin[b, i, 1] = _mul(p[i], _add(draw, v, linear), linear)
        row[i] = _mul(draw, u, linear)
        col[i] = _add(_mul(draw, v, linear), both, linear)
    for i in range(len(row)):
        for j in range(len(row)):
            result[i, j] = _add(_mul(keep, x[i, j], linear), _add(row[i], col[j], linear), linear)


@njit
def _advance(x, lp, r, y, row, col):
    """Propagate a log flank over a region with observations removed."""
    z = _margins(x, lp, row, col, False)
    _move(x, row, col, z, z, r, y, False)
    return z


@njit
def _normalize(x):
    """Normalize a log measure in place to ordinary probabilities."""
    peak = x.max()
    mass = 0.0
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            x[i, j] = exp(x[i, j] - peak)
            mass += x[i, j]
    x /= mass
    return peak + log(mass)


@njit
def _bridges(spans, guards, reset):
    """Compose redraws on both margins of monotone omission intervals.

    An interval has retention equal to the product of its edge retentions.
    Expanding or shrinking a product by division would lose full resets
    and tiny gaps. Keep suffix sums up to a split and one extending sum
    past it. Rebuild the suffixes only once the left end passes the split.
    Each edge is visited at most twice per side, even with long reads.
    """
    bridges = np.empty((len(spans), 2))
    suffix = np.empty(len(reset))
    for side in range(2):
        split = last = 0
        extension = 0.
        for h in range(len(spans)):
            if side == 0:
                a, b = guards[h, 0], spans[h, 0]
            else:
                a, b = spans[h, 1] - 1, guards[h, 1] - 1
            if a >= split:
                weight = 0.
                for edge in range(b - 1, a - 1, -1):
                    weight += log1p(-reset[edge])
                    suffix[edge] = weight
                split = b
                extension = 0.
            else:
                for edge in range(last, b):
                    extension += log1p(-reset[edge])
            last = b
            bridges[h, side] = -expm1(suffix[a] + extension) if a < b else 0.
    return bridges


@njit
def _omit_span(start, stop, head, tail, cavity, lp, reset, row, work):
    """Carry the two outside messages through the span without observations."""
    cavity[start] = head
    for b in range(start + 1, stop):
        _advance(cavity[b - 1], lp, reset[b - 1], cavity[b], row, work)
    suffix = tail.copy()
    for b in range(stop - 1, start - 1, -1):
        for i in range(lp.size):
            for j in range(lp.size):
                cavity[b, i, j] += lp[i] + lp[j] + suffix[i, j]
        _normalize(cavity[b])
        if b > start:
            _advance(suffix, lp, reset[b - 1], suffix, row, work)


@njit
def _leave_one_out(x, result, scaled=False):
    """All sums excluding one term. Default to log input and output."""
    prefix = 0. if scaled else -np.inf
    for i in range(x.size):
        result[i] = prefix
        prefix = _add(prefix, x[i], scaled)
    suffix = 0. if scaled else -np.inf
    for i in range(x.size - 1, -1, -1):
        result[i] = _add(result[i], suffix, scaled)
        suffix = _add(suffix, x[i], scaled)


@njit
def _unchanged(front, back, retained, scaled=False, named_only=False):
    """All contractions untouched by swapping rows a<b, in O(M²).

    Charge both directions of each unordered pair to its larger index j.
    For j<b we need only remove a. For j>b sum first by smaller index,
    omitting b, then remove a. The column j=b never contributes.
    """
    k = front.shape[0]-1
    m = k if named_only else k+1
    zero = 0. if scaled else -np.inf
    before = np.full(m, zero)
    after = np.full(m, zero)
    col = np.empty(m)
    other = np.empty(m)
    for b in range(k):
        for a in range(b):
            retained[a, b] = before[a]
        col.fill(zero)
        for i in range(b):
            col[i] = _add(_mul(front[i, b], back[i, b], scaled),
                          _mul(front[b, i], back[b, i], scaled), scaled)
        col[b] = _mul(front[b, b], back[b, b], scaled)
        _leave_one_out(col, other, scaled)
        for a in range(m):
            if a != b:
                before[a] = _add(before[a], other[a], scaled)
    for b in range(m - 1, -1, -1):
        if b < k:
            old = after[b]
            after[b] = zero
            _leave_one_out(after, other, scaled)
            after[b] = old
            for a in range(b):
                retained[a, b] = _add(retained[a, b], other[a], scaled)
        for i in range(b):
            term = _add(_mul(front[i, b], back[i, b], scaled),
                        _mul(front[b, i], back[b, i], scaled), scaled)
            after[i] = _add(after[i], term, scaled)
        after[b] = _add(after[b], _mul(front[b, b], back[b, b], scaled), scaled)


@njit
def _midpoint(density, p, reset, row, col, linear):
    """Apply half the ordinary redraw to each copy and split the prior.

    The input density is relative to p⊗p. Use the same half transition
    J on either flank, J² = R. Rationalize 1−sqrt(1−r) for tiny gaps.
    The two weighted densities then contract by ordinary multiplication.
    """
    linear = literally(linear)
    if reset > 0.:
        half = reset / (1. + sqrt(1.-reset))
        mass = _margins(density, p, row, col, linear)
        _move(density, row, col, mass, 1. if linear else 0., half, density, linear)
    for i in range(len(p)):
        row[i] = sqrt(p[i]) if linear else .5*p[i]
    for i in range(len(p)):
        for j in range(len(p)):
            density[i, j] = _mul(density[i, j], _mul(row[i], row[j], linear), linear)


@njit
def _junction(p):
    """Positive sums of named masses over [i,j). Exclude the unknown.

    Each exchange replaces only the moved terms by their geometric
    means. O(K²) per tile gives O(1) normalization per swap or triple,
    even when subtracting the moved masses would erase the remainder.
    """
    k = len(p)-1
    root = np.sqrt(p[:k])
    interval = np.zeros((k+1, k+1))
    for i in range(k):
        for j in range(i, k):
            interval[i, j+1] = interval[i, j] + p[j]
    safety = np.inf
    if k and p[:k].min() > 0.:
        safety = log(p[:k].max()) - log(p[:k].min())
    return root, interval, safety


@njit(inline="always")
def _junction_scale(front, back, amax, bmax, safety):
    """Retain logs if normalization could amplify underflow.

    Pairing a unit peak with the other flank's minimum bounds the
    rescaled total below. Each named weight correction is at most
    max(p)/min(p). Cover both copies and every contracted cell.
    """
    spread = min(amax-front.min(), bmax-back.min())
    return spread + 2.*safety <= -_LOG_TINY - 2.*log(len(front))


@njit(inline="always")
def _junction_shift(total, overlap):
    """Log correction per named copy. Disjoint supports cannot be normalized."""
    if total == 0.:
        return 0.
    return log(total) - log(overlap) if overlap > 0. else -np.inf


@njit(inline="always")
def _junction_score(named, one, unknown, shift, linear):
    """Sum positive contributions with two, one or zero named copies."""
    if shift == -np.inf:
        return -np.inf
    if linear:
        factor = exp(shift)
        return log((named*factor + one)*factor + unknown)
    return np.logaddexp(np.logaddexp(named+shift, one)+shift, unknown)


@njit(inline="always")
def _incident(x, y, i, j, t, linear):
    """Both orders when label i moves to j alongside an unchanged t."""
    return _add(_mul(x[i, t], y[j, t], linear), _mul(x[t, i], y[t, j], linear), linear)


@njit(inline="always")
def _ratios(root, i, j, linear):
    """Convert sqrt(p_i p_j) into p_i or p_j without forming p_i/p_j.

    A zero-to-positive edge has no density on the common support.
    Neither endpoint transport is available for that permutation.
    Zero-to-zero edges and unchanged labels need no adjustment.
    """
    if not (root[i] > 0. and root[j] > 0.):
        # Only two structurally absent labels share the same support.
        unit = 1. if linear else 0.
        return unit, unit, not (root[i] > 0. or root[j] > 0.)
    r = root[i]/root[j]
    if linear:
        return r, 1./r, True
    value = log(r)
    return value, -value, True


@njit(inline="always")
def _record_laws(out, named, one, unknown, shift, left, right, valid, base, linear):
    out[0] += _junction_score(named, one, unknown, shift, linear) - base
    if len(out) > 1:
        if valid:
            out[1] += _log(_add(left, unknown, linear), linear) - base
            out[2] += _log(_add(right, unknown, linear), linear) - base
        else:
            out[1] = out[2] = -np.inf


@njit(inline="always")
def _permutation(out, root, moves, still, arms, unknown, shift, base, linear):
    """Accumulate one library on the three common junction laws.

    The product of the ratios around a cycle is one. For a triple,
    the other two moved labels therefore carry the reciprocal ratio.
    For a swap their shared pair needs no correction and is in still.
    Only the normalized geometric law changes unmoved named masses.
    """
    named, one = still, arms
    left = right = _add(still, arms, linear)
    valid = True
    for i, j, single, diagonal, opposite, arm in moves:
        named = _add(named, _add(single, _add(diagonal, opposite, linear), linear), linear)
        one = _add(one, arm, linear)
        if len(out) > 1:
            r, s, ok = _ratios(root, i, j, linear)
            valid = valid and ok
            both = _add(single, arm, linear)
            a = _mul(r, _add(both, _mul(r, diagonal, linear), linear), linear)
            b = _mul(s, _add(both, _mul(s, diagonal, linear), linear), linear)
            left = _add(left, _add(a, _mul(s, opposite, linear), linear), linear)
            right = _add(right, _add(b, _mul(r, opposite, linear), linear), linear)
    _record_laws(out, named, one, unknown, shift, left, right, valid, base, linear)


@njit
def _swap_gain(front, back, retained, total, scaled, junction):
    """One strict triangle of cohort partials. O(M) per transposition."""
    k = len(front)-1
    root, interval, safety = junction
    if not scaled:
        amax, bmax = front.max(), back.max()
        scaled = _junction_scale(front, back, amax, bmax, safety)
        if scaled:
            front = np.exp(front - amax)
            back = np.exp(back - bmax)
    zero = 0. if scaled else -np.inf
    mass = zero
    for i in range(k+1):
        for j in range(k+1):
            mass = _add(mass, _mul(front[i, j], back[i, j], scaled), scaled)
    log_mass = _log(mass, scaled)
    unknown = _mul(front[k, k], back[k, k], scaled)
    _unchanged(front, back, retained, scaled, True)
    index = 0
    for a in range(k):
        for b in range(a+1, k):
            outside = interval[0, a] + interval[a+1, b] + interval[b+1, k]
            shift = _junction_shift(interval[0, k], outside + 2.*root[a]*root[b])
            still = _add(retained[a, b], _mul(front[a, b], back[b, a], scaled), scaled)
            still = _add(still, _mul(front[b, a], back[a, b], scaled), scaled)
            x = y = arms = zero
            for i in range(k):
                if i != a and i != b:
                    x = _add(x, _incident(front, back, a, b, i, scaled), scaled)
                    y = _add(y, _incident(front, back, b, a, i, scaled), scaled)
                    arms = _add(arms, _incident(front, back, i, i, k, scaled), scaled)
            u = _mul(front[a, a], back[b, b], scaled)
            v = _mul(front[b, b], back[a, a], scaled)
            moves = ((a, b, x, u, zero, _incident(front, back, a, b, k, scaled)),
                     (b, a, y, v, zero, _incident(front, back, b, a, k, scaled)))
            _permutation(total[index], root, moves, still, arms, unknown, shift, log_mass, scaled)
            index += 1


@njit
def _pair(x, offset, indices, width, message, result):
    for i in range(indices.size):
        base = offset + width * indices[i]
        for j in range(indices.size):
            result[i, j] = x[base + indices[j]] + message[i, j]


@dataclass
class _Packed:
    members: np.ndarray
    transfer: np.ndarray
    shifts: np.ndarray
    linear: bool | None = None
    log_floor: float | None = None
    groups: int = 0
    shared: bool = False


def _log_floor(pair, offsets, reset, map_work):
    """Minimum log prior for safe scaling of read roles on both passes.

    A positive reset r puts at least (r min p)² in every predicted pair.
    Across a zero edge, an observation can reduce this lower bound by
    at most the ratio of the largest to smallest transfer sum. Bound
    rows and columns together so that the adjoint has the same guarantee.

    For a run of bins linked by zero edges we need each incoming density.
    Forward propagation therefore uses all but the last bin's range,
    reverse all but the first. The larger cost covers both directions.
    """
    floor = _LOG_TINY/16 - log(reset[reset > 0.].min(initial=1.))
    if not len(pair) or not np.any(reset == 0.):
        return floor

    def spread(b):
        x = pair[:, offsets[b]:offsets[b+1]]
        a, c = x[..., 0], x[..., 1]
        return np.logaddexp(a.max(), c.max()) - np.logaddexp(a.min(), c.min())

    zero = np.r_[False, reset == 0., False]
    bins = np.flatnonzero(zero[1:] | zero[:-1])
    worst = 0.
    for b, cost in zip(bins, map_work(spread, bins), strict=True):
        if not zero[b]:
            first, middle = cost, 0.
        elif zero[b+1]:
            middle += cost
        else:
            worst = max(worst, middle + max(first, cost))
    # With L = (min p min positive r)² exp(−worst), incoming densities
    # lie between L and 1/L and each scaled normalizer is at least L.
    # Reserve room for products, normalization and tiny redraw weights.
    return floor + .5*worst


def centered(pair, offsets, map_work):
    """Common scale for a search over one immutable grid of log transfers.

    Every candidate includes the unexplained pair. Its larger channel
    bounds the active maximum from below even when the local maximum
    is absent. Keep the original logs wherever this bound falls below
    tiny**(1/8), reserving the remaining range for the recurrence.
    """
    values = np.empty_like(pair)
    shifts = np.empty((len(pair), len(offsets)-1))

    def encode(b):
        cells = slice(offsets[b], offsets[b+1])
        x, y = pair[:, cells], values[:, cells]
        peak = x.max(axis=(1, 2))
        shifts[:, b] = peak
        np.subtract(x, peak[:, None, None], out=y)
        np.exp(y, out=y)
        keep_logs = x[:, -1].max(axis=1) - peak < _LOG_TINY/8
        y[keep_logs] = x[keep_logs]
        shifts[keep_logs, b] = -np.inf

    for _ in map_work(encode, range(len(offsets)-1)):
        pass
    # Keep absolute offsets with the values. A regional search can
    # borrow the whole contiguous table and only its own bin metadata.
    return values, shifts, np.ascontiguousarray(offsets, np.int64)


def _tables(pair, offsets, basis, linear):
    """Address the original local logs or the shared centered table."""
    if linear and basis is not None:
        return basis
    return pair, np.empty((0, 0)), offsets


def fit_cache(samples, bins, founders, *, members=None):
    """One active frequency fit only. Any path or observation edit invalidates it."""
    m = founders + 1
    if members is None:
        members = np.arange(samples)
    return _Packed(members, np.empty((samples, bins, m, m, 2)), np.empty((samples, bins)))


@njit
def _pack(pair, offset, labels, width, out, linear):
    """Gather only the active paths. Unused labels cannot set the scale."""
    peak = -np.inf
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            x, y = pair[offset + a*width + b]
            out[i, j, 0] = x
            out[i, j, 1] = y
            peak = max(peak, x, y)
    return _scale(out, peak) if linear else 0.


@njit
def _scale(out, peak):
    for i in range(len(out)):
        for j in range(len(out)):
            out[i, j, 0] = exp(out[i, j, 0]-peak)
            out[i, j, 1] = exp(out[i, j, 1]-peak)
    return peak


@njit
def _transfer(x, pair, y, forward, linear):
    """Apply the two orientations Yij=Aij Xij+Bji Xji, or the reverse adjoint."""
    forward = literally(forward)
    linear = literally(linear)
    for i in range(len(x)):
        for j in range(len(x)):
            a = _mul(x[i, j], pair[i, j, 0], linear)
            b = pair[j, i, 1] if forward else pair[i, j, 1]
            y[i, j] = _add(a, _mul(x[j, i], b, linear), linear)


@njit
def _unbind(source, destination, linear):
    """Log message without a designated role across a gap in physical evidence."""
    for i in range(len(source)):
        for j in range(i+1):
            value = _log(_add(source[i, j], source[j, i], linear), linear) - _LOG_TWO
            destination[i, j] = destination[j, i] = value


@njit
def _apply_centered(x, pair, offset, labels, y, forward):
    """Apply both centered channels to the active names without expanding the table.

    For i,j the two ordered states use the same four scalar values
    from the two orientations. The reverse sweep applies their adjoint.
    """
    forward = literally(forward)
    width = labels[-1]+1
    for i in range(len(labels)):
        slot = offset + labels[i]*width
        a, b = pair[slot+labels[i]]
        y[i,i] = x[i,i]*a + x[i,i]*b
        for j in range(i):
            a, b = pair[slot+labels[j]]
            c, d = pair[offset+labels[j]*width+labels[i]]
            u, v = x[i,j], x[j,i]
            y[i,j] = u*a + v*(d if forward else b)
            y[j,i] = v*c + u*(b if forward else d)


@njit
def _pass(inputs, scratch, outputs, n, forward, linear):
    """One direction of a single sample's chromosome.

    X is the predictive density relative to p⊗p. After emission Y and
    scaling by z=pᵀYp, the first predicted margin at the next bin is
    pᵢ [r+(1-r)(Yp)ᵢ/z]. The second uses pᵀY. A fresh first slot is
    independent of its partner, so these two vectors suffice to count
    every redraw. Save X itself only for omitted spans and suffix swaps.
    """
    forward = literally(forward)
    linear = literally(linear)
    (pair, offsets, cuts, aliases, p, lp, reset, spans, guards, cache, shifts, ready,
     scales, fixed, centers, junction) = inputs
    state, y, temp, retained, work, row, col, fresh, history, margin, norms = scratch
    draws, changes, cavity, left, right, posterior = outputs
    # A terminal request has exactly one output flank. Normal one-bin
    # flanks still request both and have the usual bin axis.
    terminal = bool(left.size) != bool(right.size)
    bins, m = len(cuts)-1, aliases.shape[1]
    unit = 1. if linear else 0.
    state.fill(unit)
    density = unit
    value = 0.
    if fixed and cuts[0]:
        # Enter with the same ordered prediction relative to p⊗p.
        value = scales[n, cuts[0]-1, 0]
        for i in range(m):
            for j in range(m):
                prior = lp[i] + lp[j]
                x = left[n, cuts[0], i, j] - prior if np.isfinite(prior) else -np.inf
                state[i, j] = exp(x) if linear else x
    if forward:
        for i in range(m):
            margin[0, i, 0] = margin[0, i, 1] = p[i]
    span = len(spans)-1
    bounds = guards[n] if guards.size else spans
    bridges = _bridges(spans, bounds, reset) if not forward and guards.size else np.empty((0, 2))
    # Lay out just the cells needing active centering in visitation
    # order. The reverse scan traverses this same compact sequence.
    index = -1
    if not forward and cache.size and centers.size:
        index = 0
        for b in range(bins):
            if not np.isfinite(centers[n, cuts[b]]):
                index += 1
    for h in range(bins):
        b = h if forward else bins-1-h
        origin = cuts[b]
        centered = centers.size and np.isfinite(centers[n, origin])
        terms = work[0]
        if cache.size and not centered:
            index = index + (1 if forward else -1) if centers.size else b
            terms = cache[n, index]
        if centered:
            shift = centers[n, origin]
        elif ready or (cache.size and not forward):
            shift = shifts[n, index]
        else:
            # A zero genetic edge preserves both physical labels. Each
            # local dictionary still supplies its own read-role operator.
            # Compose in logs before centering, since conflicting bins
            # can make a previously negligible pair essential.
            start, stop = cuts[b], cuts[b+1]
            labels = aliases[start]
            shift = _pack(pair[n], offsets[start], labels, labels[-1]+1, terms,
                          linear and stop == start+1)
            for t in range(start+1, stop):
                labels = aliases[t]
                _pack(pair[n], offsets[t], labels, labels[-1]+1, work[1], False)
                _compose(terms, work[1], False, False)
            if linear and stop > start+1:
                shift = _scale(terms, terms.max())
            if cache.size:
                shifts[n, index] = shift

        if forward:
            if spans.size:
                history[b] = state
        else:
            # Erase all evidence and read identity within physical guards.
            while span >= 0 and b+1 == bounds[span, 1]:
                start, stop = spans[span]
                a = bounds[span, 0]
                _unbind(history[a], temp, linear)
                _unbind(state, y, linear)
                if a < start:
                    _advance(temp, lp, bridges[span, 0], temp, row, col)
                if b+1 > stop:
                    _advance(y, lp, bridges[span, 1], y, row, col)
                _omit_span(start, stop, temp, y, cavity[n], lp, reset, row, col)
                span -= 1
            if changes.size and b+1 < bins and reset[b] < 1.:
                prefix = history[b]
                if spans.size:
                    if centered:
                        _apply_centered(prefix, pair[n], offsets[origin], aliases[origin], temp, True)
                    else:
                        _transfer(prefix, terms, temp, True, linear)
                    prefix = temp
                # The two emissions meet before either crosses the edge.
                # These are the last uses of both unweighted densities.
                _midpoint(prefix, p, reset[b], row, col, linear)
                _midpoint(retained, p, reset[b], row, col, linear)
                _swap_gain(prefix, retained, y, changes[b], linear, junction)

        if centered:
            _apply_centered(state, pair[n], offsets[origin], aliases[origin], y, forward)
        else:
            _transfer(state, terms, y, forward, linear)
        if forward and changes.size and not spans.size:
            # Only a cavity needs the predictive state. For swaps retain
            # its emitted value instead of applying this bin again.
            history[b] = y
        if fixed and h+1 == bins and cuts[-1] < len(aliases):
            # The unchanged suffix is a directed likelihood, not a new draw.
            for i in range(m):
                for j in range(m):
                    x = right[n, cuts[-1]-1, i, j]
                    y[i, j] = _mul(y[i, j], exp(x) if linear else x, linear)
            value += scales[n, cuts[-1]-1, 1]
        mass = _margins(y, p, row, col, linear, None if forward else (margin[b], fresh))
        if forward:
            norms[b] = mass
            value += _log(mass, linear) + shift
        if scales.size and not fixed:
            if forward:
                scales[n, b, 0] = value
            else:
                # Restore the original forward normalizers and the
                # stationary mean divided out of the exported suffix.
                scales[n, b, 1] = scales[n, -1, 0] - scales[n, b, 0] + _log(density, linear)
        z = norms[b]
        flank = left.size if forward else right.size
        emit = not fixed and (posterior.size or (flank and (not terminal or h+1 == bins)))
        target = 0 if terminal else b
        for i in range(m if emit else 0):
            for j in range(m):
                if forward:
                    if left.size:
                        left[n, target, i, j] = lp[i]+lp[j]+_log(state[i, j], linear)
                    if posterior.size:
                        posterior[n, b, i, j] = _mul(_mul(p[i], p[j], linear), state[i, j], linear)
                else:
                    f = y[i, j]
                    if right.size:
                        right[n, target, i, j] = _log(state[i, j], linear) - _log(density, linear)
                    if posterior.size:
                        joint = _mul(posterior[n, b, i, j], f, linear)
                        posterior[n, b, i, j] = _prob(joint, z, linear)

        if not forward:
            r = 1. if b == 0 else reset[b-1]
            for i in range(m):
                d = _mul(p[i], fresh[i], linear)
                draws[i] += r*(d/z) if linear else exp(log(r)+d-z)
            # Only exported suffixes need unit integral under p⊗p.
            density = mass/z if linear else mass-z
        if h+1 == bins:
            break
        r = reset[b if forward else b-1]
        _move(y, row, col, mass, z, r, state, linear, (p, margin, b+1) if forward else None)
        if not forward and changes.size and r < 1.:
            # Carry one pre-redraw suffix to the next exchange. A full
            # reset disconnects the flanks and leaves zero contrast.
            retained[:] = y
    return value


@njit(cache=True, nogil=True)
def _sweep(members, pair, offsets, cuts, aliases, p, reset, spans, guards, details, swaps,
           likelihood, cavity, left, right, posterior, cache, shifts, ready, linear, scales, centers):
    """Each invocation owns a disjoint sample tile. Bins form a serial chain."""
    bins, m = len(cuts)-1, aliases.shape[1]
    draws = np.zeros(m)
    changes = np.zeros((bins-1 if swaps else 0, (m-1)*(m-2)//2, 3 if swaps else 1))
    history = np.empty((bins if swaps or cavity.size else 0, m, m))
    scratch = (np.empty((m, m)), np.empty((m, m)), np.empty((m, m)), np.empty((m, m)),
               np.empty((1 + int(bins < len(aliases)), m, m, 2)), np.empty(m), np.empty(m), np.empty(m), history,
               np.empty((bins, m, 2)), np.empty(bins))
    junction = _junction(p) if swaps else (np.empty(0), np.empty((0, 0)), 0.)
    lp = np.log(p)
    if not linear:
        p = lp
    inputs = (pair, offsets, cuts, aliases, p, lp, reset, spans, guards, cache, shifts, ready,
              scales, not details and scales.size != 0, centers, junction)
    outputs = draws, changes, cavity, left, right, posterior
    for n in members:
        if linear:
            likelihood[n] = _pass(inputs, scratch, outputs, n, True, True)
            if details:
                _pass(inputs, scratch, outputs, n, False, True)
        else:
            likelihood[n] = _pass(inputs, scratch, outputs, n, True, False)
            if details:
                _pass(inputs, scratch, outputs, n, False, False)
    return draws, changes


def terminal(pair, offsets, aliases, p, reset, likelihood, *, left, linear, centers):
    """One sample tile's facing log flank and ordinary chromosome likelihood.

    Offsets address the full borrowed grid. The single output is the
    forward prediction at the last bin or the suffix at the first.
    Reverse work also needs the forward normalizers.
    """
    n = len(pair)
    b, m = aliases.shape
    flank = np.empty((n, 1, m, m))
    empty = np.empty((0, 0, 0, 0))
    _sweep(np.arange(n), pair, offsets, np.arange(b+1), aliases, p, reset, np.empty((0, 2), np.int64),
           np.empty((0, 0, 2), np.int64), not left, False, likelihood, empty,
           flank if left else empty, empty if left else flank, empty, np.empty((0, 0, 0, 0, 0)),
           np.empty((0, 0)), False, linear, np.empty((0, 0, 0)), centers)
    return flank[:, 0]


def scratch_bytes(bins, m, *, details=True, swaps=False):
    """Upper estimate of numeric scratch per in-flight tile, M includes unexplained.

    The forward history, working matrices and tile sums are reused over
    samples. Count the shared inputs and each explicitly requested output
    once separately.
    """
    # Three directions share a packed strict triangle per cut.
    changes = 3*(bins-1)*(m-1)*(m-2)//2 + m*m + m if swaps else 0
    history = bins*m*m if details else 0
    return 8 * (history + 9*m*m + 16*m + changes + bins*(2*m + 4))


def _run(pair, offsets, aliases, p, reset, spans, guards, details, swaps, flanks, posterior, map_work,
         packed=None, reference=None, full_floor=None, basis=None, save_scales=False, swap_members=None):
    # Callers can borrow read-only emissions and views of multi-bin paths.
    pair = np.asarray(pair)
    offsets = np.ascontiguousarray(offsets, np.int64)
    aliases = np.ascontiguousarray(aliases, np.int64)
    reset = np.ascontiguousarray(reset, np.float64)
    p = np.ascontiguousarray(p, np.float64)
    n = len(pair)
    bins, m = aliases.shape
    if (not bins or not m or pair.ndim != 3 or pair.shape[2] != 2 or offsets.shape != (bins + 1,)
            or offsets[0] != 0 or offsets[-1] != pair.shape[1]):
        raise ValueError("expected two log transfers per sample and pair, with bin offsets and final stop")
    widths = np.sqrt(np.diff(offsets)).astype(np.int64)
    if (np.any(widths**2 != np.diff(offsets)) or np.any(aliases < 0)
            or np.any(aliases >= widths[:, None]) or np.any(aliases[:, -1] != widths - 1)):
        raise ValueError("expected square bin emissions with unexplained last and valid local indices")
    if (reset.shape != (bins - 1,) or not np.all((reset >= 0) & (reset <= 1))
            or p.shape != (m,) or np.any(p < 0) or not np.isclose(p.sum(), 1, rtol=1e-9, atol=1e-10)):
        raise ValueError("expected normalized copy probabilities and a redraw probability for each edge")
    # Only a positive edge can generate a fresh draw. Marginal scores
    # and counts therefore need one operator per constant-position run.
    # Returning internal cuts or probabilities requires every original bin.
    cuts = np.arange(bins+1)
    if spans is None and not (swaps or flanks or posterior) and np.any(reset == 0.):
        moving = reset > 0.
        cuts = np.r_[0, 1 + np.flatnonzero(moving), bins]
        reset = reset[moving]
    if packed is not None and packed.groups != len(cuts)-1:
        packed.groups = len(cuts)-1
        packed.log_floor = packed.linear = None
    # A grid can supply the bound for its original, unmerged bins.
    # Packed frequency fits and compressed plateaus own their own bound.
    floor = packed.log_floor if packed is not None else (full_floor if len(cuts) == bins+1 else None)
    if floor is None:
        floor = _log_floor(pair, offsets, reset, map_work)
        if packed is not None:
            packed.log_floor = floor
    minimum = p.min()
    linear = bool(minimum > 0. and log(minimum) >= floor)
    # Merged zero-gap runs need the original log operators until composition.
    pair, centers, offsets = _tables(pair, offsets, basis, linear and len(cuts) == bins+1)
    if packed is None or (not centers.size and packed.transfer.shape[1] < len(cuts)-1):
        cache = np.empty((0, 0, 0, 0, 0))
        shifts = np.empty((0, 0))
        ready = False
    else:
        cache, shifts = packed.transfer, packed.shifts
        ready = packed.linear == linear and packed.shared == bool(centers.size)
    if spans is None:
        spans = np.empty((0, 2), dtype=np.int64)
    else:
        spans = np.ascontiguousarray(spans, np.int64)
        if (spans.ndim != 2 or spans.shape[1] != 2 or not len(spans)
                or spans[0, 0] != 0 or spans[-1, 1] != bins
                or np.any(spans[:, 0] >= spans[:, 1]) or np.any(spans[:-1, 1] != spans[1:, 0])):
            raise ValueError("spans must be an ordered partition of the bins")
    if guards is None:
        guards = np.empty((0, 0, 2), dtype=np.int64)
    else:
        guards = np.ascontiguousarray(guards, np.int64)
        if (not len(spans) or guards.shape != (n, len(spans), 2)
                or np.any(guards[:, 1:] < guards[:, :-1]) or np.any(guards[:, :, 0] > spans[:, 0])
                or np.any(guards[:, :, 1] < spans[:, 1]) or np.any(guards < 0) or np.any(guards > bins)):
            raise ValueError("expected ordered per-sample guards covering each span")

    def output(needed):
        return np.empty((n, bins, m, m) if needed else (0, 0, 0, 0))

    # Unseen libraries contribute log(1) and no latent draws to the
    # frequency bound. Leave their original slots in the returned vector.
    likelihood = np.zeros(n)
    members = packed.members if packed is not None else np.arange(n)
    cavity = output(len(spans))
    if reference is None:
        left, right = output(flanks), output(flanks)
        save_scales = flanks and (swaps or save_scales)
        scales = np.empty((n, bins, 2) if save_scales else (0, 0, 0))
    else:
        original, messages = reference
        changed = np.flatnonzero((aliases[:, :-1] != original).any(axis=1))
        if not len(changed):
            return messages.log_likelihood.copy()
        # Include whole zero-distance groups. A positive reset or a
        # chromosome endpoint bounds both exterior densities as before.
        first = np.searchsorted(cuts, changed[0], side="right") - 1
        stop = np.searchsorted(cuts, changed[-1], side="right")
        cuts, reset = cuts[first:stop+1], reset[first:stop-1]
        left, right, scales = messages.left, messages.right, messages.scales
    smooth = output(posterior)
    draws = np.zeros(m)
    changes = np.zeros((bins-1 if swaps else 0, (m-1)*(m-2)//2, 3 if swaps else 1))

    # A worker reuses the same scratch across its requested samples.
    # Group up to 16 samples per dispatch on short chromosomes. Long
    # chains get smaller tiles. Target 4 MiB of two-channel lookups
    # per task, measured in path pairs actually visited after aliasing.
    tile = min(16, max(1, (1 << 18) // (bins*m*m)))

    # Preserve the complete axis for posterior queries. A wholly
    # unobserved library has no junction evidence in any direction.
    teams = ((members, swaps),)
    if swaps and swap_members is not None and len(swap_members) < n:
        present = np.zeros(n, bool)
        present[swap_members] = True
        live = present[members]
        teams = ((members[live], True), (members[~live], False))

    def run_tile(task):
        selected, price = task
        return _sweep(selected, pair, offsets, cuts, aliases, p, reset, spans, guards, details, price,
                      likelihood, cavity, left, right, smooth, cache, shifts, ready, linear, scales, centers)

    jobs = ((group[lo:lo+tile], price) for group, price in teams for lo in range(0, len(group), tile))
    for counts, deltas in map_work(run_tile, jobs):
        draws += counts
        if deltas.size:
            changes += deltas
    gains = None
    if swaps:
        # Choose a law once per cut and unordered pair, only after
        # summing all samples across all tiles. Publish both triangles.
        gains = np.zeros((bins-1, m-1, m-1))
        i, j = np.triu_indices(m-1, 1)
        gains[:, i, j] = gains[:, j, i] = changes.max(axis=2)
    if packed is not None:
        packed.linear = linear
        packed.shared = bool(centers.size)
    if not details:
        return likelihood
    return Messages(likelihood, draws, cavity if len(spans) else None, gains,
                    left if flanks else None, right if flanks else None, smooth if posterior else None,
                    scales if save_scales else None)


def score(pair, offsets, aliases, p, reset, *, map_work=map, reference=None, basis=None):
    """Return the marginal log probability per sample in O(N B M²).

    pair[N,ΣR²,2] stores log transfers by bin and local row-major pair.
    Channel zero preserves the representative read role and channel one
    swaps it. offsets[B+1] counts pairs, starting at zero. aliases[B,M] maps
    path labels to zero-based local rows and can repeat or skip rows.
    The last path is the local unexplained row R−1. p[M] supplies the
    stationary probabilities, reset[B−1] the per-copy redraw probabilities.
    All scientific arrays use float64, indices int64. Inputs are borrowed
    read-only. map_work is the caller's ordered, bounded shared-memory map.
    basis can supply centered values for this same immutable grid.
    For fixed-p proposals only, reference supplies the previous named paths
    and their flanks and scales on these same transfers and frequencies.
    """
    return _run(pair, offsets, aliases, p, reset, None, None, False, False, False, False, map_work,
                reference=reference, basis=basis)


def analyze(pair, offsets, aliases, p, reset, *, spans=None, guards=None, swaps=False,
            flanks=False, scales=False, posterior=False, map_work=map, packed=None, full_floor=None, basis=None, swap_members=None):
    """Score and smooth with score() inputs. See Messages for outputs.

    spans[H,2] partitions bins into contiguous half-open intervals to
    withhold for cavities. Optional guards[N,H,2] widen each omission to
    sample-specific half-open bounds including the span. Withholding
    rebinds the read role across the gap. Use physical guards when reads
    could span the target, or this becomes an approximation. Both endpoints
    must be nondecreasing. The output still covers each bin exactly once.
    Optional swap_members indexes observed libraries for nomination only.
    The sweep is O(N B M²), plus O(N B M³) for all swaps. With flanks,
    request scales for interval rescoring. Swaps already include them.
    For repeated frequencies on the same fixed paths, packed can hold one
    fit_cache. It stores two channels per active pair and one shift per
    sample and bin. Never reuse it across path or observation edits.
    full_floor is the range bound and basis the centered transfer table
    for this same immutable grid.
    """
    return _run(pair, offsets, aliases, p, reset, spans, guards, True, swaps, flanks, posterior, map_work,
                packed, full_floor=full_floor, basis=basis, save_scales=scales, swap_members=swap_members)
