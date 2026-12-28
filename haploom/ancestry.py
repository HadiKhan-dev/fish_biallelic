"""Conditional diploid ancestry on a complete, supplied binary panel."""

import math
from dataclasses import dataclass
from functools import cache
from numbers import Real
from operator import index

import numpy as np

from ._arrays import check_entries, real_array


@dataclass(frozen=True)
class Ancestry:
    """Sample log evidence, dosage and redraw marginals, and requested ordered row pairs."""

    log_likelihood: np.ndarray
    genotype_probability: np.ndarray
    redraw_probability: np.ndarray
    pair_probability: np.ndarray


def _include(parts, n, x):
    """Accumulate a signed log term into nonoverlapping binary64 parts.

    A single residual loses a third scale of evidence, e.g. 2^108,
    2^53, 1. Keep the exact remainder of each addition instead. Each
    surviving part occupies a distinct exponent in the finite format.
    """
    kept = 0
    for i in range(n):
        y = parts[i]
        if abs(y) > abs(x):
            x, y = y, x
        high = x + y
        low = y - (high - x)
        if low != 0:
            parts[kept] = low
            kept += 1
        x = high
    parts[kept] = x
    return kept + 1


def _contrast(panel, data, first, stop, scores, parts):
    """Compare whole tracts before rounding their possibly huge absolute logs."""
    k = len(scores)
    best_i, best_j = -1, -1
    # First find a supported reference pair of maximum likelihood. Then
    # compute every log ratio directly against that same reference.
    for sweep in range(2):
        for i in range(k):
            for j in range(i, k):
                n = 0
                for t in range(first, stop):
                    value = data[t, panel[t, i] + panel[t, j]]
                    if value == -math.inf:
                        n = -1
                        break
                    if best_i >= 0:
                        other = data[t, panel[t, best_i] + panel[t, best_j]]
                        if value != other:
                            n = _include(parts, n, value)
                            n = _include(parts, n, -other)
                if n < 0:
                    scores[i, j] = -math.inf
                else:
                    delta = sum(parts[:n]) if n else 0.0
                    if not math.isfinite(delta):
                        return -1, -1
                    if sweep == 0 and (best_i < 0 or delta > 0):
                        best_i, best_j = i, j
                    scores[i, j] = delta
        if best_i < 0:
            break
    return best_i, best_j


def _mean(values, pi):
    """Log of a weighted mean. Both arguments are in log space."""
    peak = -math.inf
    for j in range(len(pi)):
        peak = max(peak, values[j] + pi[j])
    if peak == -math.inf:
        return peak
    total = 0.0
    for j in range(len(pi)):
        total += math.exp(values[j] + pi[j] - peak)
    return peak + math.log(total)


def _normal_range(data, bounds, room):
    """Check the remaining log range per tract, excluding true zeros."""
    modes = np.zeros(len(bounds) - 1, dtype=np.bool_)
    if room <= 0:
        return modes
    for b in range(len(modes)):
        spread = 0.0
        for t in range(bounds[b], bounds[b + 1]):
            bottom, top = math.inf, -math.inf
            for g in range(3):
                x = data[t, g]
                if x != -math.inf:
                    bottom, top = min(bottom, x), max(top, x)
            if top == -math.inf:
                spread = math.inf
                break
            spread += top - bottom
        modes[b] = spread < room
    return modes


def _multiply(state, pi, panel, data, first, stop, evidence, terms):
    """Ordinary-scale version of the same stationary-density update."""
    k = len(pi)
    for t in range(first, stop):
        peak = max(data[t, 0], data[t, 1], data[t, 2])
        if terms >= 0:
            terms = _include(evidence, terms, peak)
        e = (math.exp(data[t, 0] - peak), math.exp(data[t, 1] - peak), math.exp(data[t, 2] - peak))
        for i in range(k):
            for j in range(i, k):
                state[i, j] *= e[panel[t, i] + panel[t, j]]
    scale = 0.0
    for i in range(k):
        marginal = 0.0
        for j in range(k):
            marginal += pi[j] * state[min(i, j), max(i, j)]
        state[k, i] = marginal
        scale += pi[i] * marginal
    if not scale > 0:
        return -1
    inverse = 1.0 / scale
    for i in range(k):
        state[k, i] *= inverse
        for j in range(i, k):
            state[i, j] *= inverse
    if terms >= 0:
        terms = _include(evidence, terms, math.log(scale))
    return terms


def _condition(state, pi, panel, data, first, stop, scores, parts, evidence, terms, scaled):
    """Include all evidence sharing one pair of rows, then normalize once."""
    k = len(pi)
    if scaled:
        return _multiply(state, pi, panel, data, first, stop, evidence, terms)
    bi, bj = _contrast(panel, data, first, stop, scores, parts)
    if bi < 0:
        return -1
    for i in range(k):
        for j in range(i, k):
            value = state[i, j] + scores[i, j]
            state[i, j] = state[j, i] = value

    # state[:k] is a log density relative to the stationary pair law π×π.
    # Its last row holds the per-copy log marginal density relative to π.
    for i in range(k):
        state[k, i] = _mean(state[i], pi)
    scale = _mean(state[k], pi)
    for i in range(k + 1):
        for j in range(k):
            state[i, j] -= scale
    if terms >= 0:
        # Record the removed offset only during the first forward sweep.
        for t in range(first, stop):
            terms = _include(evidence, terms, data[t, panel[t, bi] + panel[t, bj]])
        terms = _include(evidence, terms, scale)
    return terms


def _move(state, edge, out, c, scaled):
    """The reversible copying transition acts identically in either direction."""
    a, q = edge
    k = len(c)
    # In linear units: out_ij = a² state_ij + c_i + c_j,
    # c_i = aq marginal_i + q²/2. The input has unit stationary mean.
    if scaled:
        for i in range(k):
            c[i] = a * q * state[k, i] + 0.5 * q * q
        for i in range(k):
            for j in range(i, k):
                out[i, j] = a * a * state[i, j] + (c[i] + c[j])
        return
    for i in range(k):
        c[i] = np.logaddexp(a + q + state[k, i], 2 * q - math.log(2.0))
    for i in range(k):
        for j in range(i, k):
            x = 2 * a + state[i, j]
            y, z = max(c[i], c[j]), min(c[i], c[j])
            if y > x:
                x, y = y, x
            value = x + math.log1p(math.exp(y - x) + math.exp(z - x))
            out[i, j] = out[j, i] = value


def _overlap(left, right, pi, mass, boost, scaled):
    """Pointwise product integrated against π×π, with off-diagonals counted twice."""
    k = len(pi)
    if scaled:
        total = 0.0
        for i in range(k):
            for j in range(i, k):
                x = left[i, j] * right[i, j] * (pi[i] * pi[j])
                mass[i, j] = x
                total += x if i == j else x + x
        return 0.0, total
    peak = -math.inf
    for i in range(k):
        for j in range(i, k):
            v = (left[i, j] + right[i, j]) + (pi[i] + pi[j])
            mass[i, j] = v
            peak = max(peak, v)
    if peak == -math.inf:
        return peak, 0.0
    total = 0.0
    for i in range(k):
        for j in range(i, k):
            x = math.exp((mass[i, j] - peak) + boost)
            mass[i, j] = x
            total += x if i == j else 2 * x
    return peak, total


def _redraw(left, right, pi, edge, work, vector, scaled):
    """Integrate across an edge without building a four-index joint posterior."""
    k = len(pi)
    a, q = edge
    peak, total = _overlap(left, right, pi, work, 0.0, scaled)
    if scaled:
        marginal = 0.0
        for i in range(k):
            marginal += pi[i] * (left[k, i] * right[k, i])
        single = a * q * marginal
        changed = single + q * q
        return changed / (changed + (a * a * total + single))
    for i in range(k):
        vector[i] = left[k, i] + right[k, i]
    # Neither redraws, only one specified copy redraws, or both redraw.
    # Either single-copy event has the same mass by exchangeability.
    none = 2 * a + peak + math.log(total) if total else -math.inf
    one = a + q + _mean(vector, pi)
    both = 2 * q
    # Two channels below half a unit can have a representable sum.
    top = max(none, one, both) - 53 * math.log(2.0)
    single = math.exp(one - top)
    changed = single + math.exp(both - top)
    retained = single + math.exp(none - top)
    return changed / (changed + retained)


def _report(left, right, pi, panel, first, stop, query, dosage, pairs, mass, scaled):
    """One posterior row pair throughout this tract, with a dosage at each site."""
    k = len(pi)
    # A dosage may have representable mass even though each of its
    # K² ordered probabilities rounds to zero. Reserve K² times one
    # significand of headroom, sum by dosage and only then divide.
    boost = 2 * math.log(k) + 53 * math.log(2.0)
    _, total = _overlap(left, right, pi, mass, boost, scaled)
    for t in range(first, stop):
        for i in range(k):
            for j in range(i, k):
                weight = mass[i, j] if i == j else 2 * mass[i, j]
                dosage[t, panel[t, i] + panel[t, j]] += weight
        for g in range(3):
            dosage[t, g] /= total
        if query[t] >= 0:
            for i in range(k):
                for j in range(i, k):
                    p = mass[i, j] / total
                    pairs[query[t], i, j] = pairs[query[t], j, i] = p


def _cross(state, transitions, b, source, target, out, vector):
    """Only predictions cross representations. Positive gaps restore full support."""
    edge = transitions[1][b] if source else transitions[0][b]
    _move(state, edge, out, vector, source)
    if source != target:
        k = len(vector)
        for i in range(k):
            for j in range(i, k):
                # The next conditioning operation rebuilds the marginals.
                out[i, j] = math.exp(out[i, j]) if target else math.log(out[i, j])


def _bridge(left, right, priors, transitions, b, modes, high, vector, converted):
    """Use logs on either side of a tract outside ordinary product range."""
    if modes[b] and modes[b + 1]:
        return _redraw(left, right, priors[1], transitions[1][b], high, vector, True)
    if modes[b] != modes[b + 1]:
        # Both overlaps are symmetric in the two messages. Convert only
        # the ordinary one, preserving the original for posterior dosage.
        source = left if modes[b] else right
        right = right if modes[b] else left
        k = len(vector)
        for i in range(k + 1):
            for j in range(i if i < k else 0, k):
                x = source[i, j]
                converted[i, j] = math.log(x) if x else -math.inf
        left = converted
    return _redraw(left, right, priors[0], transitions[0][b], high, vector, False)


def _sample(panel, data, priors, bounds, transitions, query, dosage, redraw, pairs):
    modes = _normal_range(data, bounds, priors[2])
    k, count = len(priors[0]), len(bounds) - 1
    width = max(1, int(math.sqrt(count)))
    chunks = (count + width - 1) // width
    checkpoints = np.empty((chunks, k + 1, k))
    window = np.empty((width, k + 1, k))
    state = np.full((k + 1, k), 1.0 if modes[0] else 0.0)
    converted = np.empty_like(state)
    high, vector = np.empty((k, k)), np.empty(k)
    # Each contrast contributes at most two terms per marker, and
    # evidence at most one per marker plus one per tract.
    parts, evidence = np.empty(2 * len(panel)), np.empty(2 * len(panel))
    terms = 0
    for b in range(count):
        scaled = modes[b]
        pi = priors[1] if scaled else priors[0]
        if b:
            _cross(state, transitions, b - 1, modes[b - 1], scaled, state, vector)
        terms = _condition(state, pi, panel, data, bounds[b], bounds[b + 1], high, parts, evidence, terms, scaled)
        if terms < 0:
            return math.nan
        if b % width == 0:
            checkpoints[b // width] = state

    # Replay at most once from each stored forward message. The backward
    # message persists across windows, including the last short window.
    state.fill(1.0 if modes[-1] else 0.0)
    for chunk in range(chunks - 1, -1, -1):
        start = chunk * width
        size = min(width, count - start)
        window[0] = checkpoints[chunk]
        for j in range(1, size):
            b = start + j
            scaled = modes[b]
            pi = priors[1] if scaled else priors[0]
            _cross(window[j - 1], transitions, b - 1, modes[b - 1], scaled, window[j], vector)
            _condition(window[j], pi, panel, data, bounds[b], bounds[b + 1], high, parts, evidence, -1, scaled)
        for j in range(size - 1, -1, -1):
            b = start + j
            scaled = modes[b]
            pi = priors[1] if scaled else priors[0]
            first, stop = bounds[b], bounds[b + 1]
            if b + 1 < count:
                redraw[stop - 1] = _bridge(window[j], state, priors, transitions, b, modes, high, vector, converted)
                _cross(state, transitions, b, modes[b + 1], scaled, state, vector)
            _report(window[j], state, pi, panel, first, stop, query, dosage, pairs, high, scaled)
            if b:
                _condition(state, pi, panel, data, first, stop, high, parts, evidence, -1, scaled)
    return sum(evidence[:terms])


def _serial(panel, data, pi, bounds, edges, query, scores, dosage, redraw, pairs):
    for i in range(len(data)):
        scores[i] = _sample(panel, data[i], pi, bounds, edges, query, dosage[i], redraw[i], pairs[i])


@cache
def _kernels():
    from numba import njit
    from numba.extending import register_jitable

    for function in (_include, _contrast, _mean, _normal_range, _multiply, _condition, _move, _overlap,
                     _redraw, _report, _cross, _bridge, _sample):
        register_jitable(function)

    @njit(cache=True, nogil=True)
    def threaded(panel, data, pi, bounds, edges, query, scores, dosage, redraw, pairs):
        for i in range(len(data)):
            scores[i] = _sample(panel, data[i], pi, bounds, edges, query, dosage[i], redraw[i], pairs[i])

    return njit(cache=True, nogil=True)(_serial), threaded


def _edges(gaps, rate):
    # All positive opportunities separate constant-state tracts, even
    # when the product of rate and distance would round to zero.
    ends = np.flatnonzero(gaps) if rate else np.empty(0, dtype=np.intp)
    bounds = np.r_[0, ends + 1, len(gaps) + 1]
    d = gaps[ends]
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        span = rate * d
        redraw = np.log(-np.expm1(-span))
        # exp(-span) may be tiny but consequential even when the
        # probability of a redraw rounds to one. Retain its log directly.
        tiny = span < np.finfo(np.float64).tiny
        if tiny.any():
            redraw[tiny] = math.log(rate) + np.log(d[tiny])
    return bounds, np.column_stack((-span, redraw))


def _inputs(panel, intervals_morgans, log_likelihoods, weights, rate_per_morgan, sites=()):
    intervals, rate = intervals_morgans, rate_per_morgan
    check_entries(panel, allow_flags=True)
    rows = np.asarray(panel)
    if (rows.ndim != 2 or not rows.size or rows.dtype.kind not in "iub"
            or np.any(rows < 0) or np.any(rows > 1)):
        raise ValueError("panel must contain binary integer rows")
    k, length = rows.shape
    check_entries((intervals, weights, log_likelihoods, sites))
    gaps = real_array(intervals, "intervals_morgans")
    w = real_array(weights, "weights")
    data = real_array(log_likelihoods, "genotype log likelihoods")
    selected = np.asarray(sites)
    if gaps.shape != (length - 1,) or np.any(gaps < 0) or not np.isfinite(gaps).all():
        raise ValueError("expected finite nonnegative adjacent intervals in Morgans")
    if w.shape != (k,) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("supply a positive finite weight for each row")
    if (data.ndim != 3 or not len(data) or data.shape[1:] != (length, 3)
            or not np.all(data < math.inf)):
        raise ValueError("expected finite or -inf genotype log likelihoods [sample, site, 3]")
    if (selected.ndim != 1 or selected.size and (
            selected.dtype.kind not in "iu" or np.any(selected >= length) or np.any(selected < 0)
            or np.any(selected[1:] <= selected[:-1]))):
        raise ValueError("sites must be strictly increasing zero-based marker indices")
    if (not isinstance(rate, Real) or isinstance(rate, bool) or not 0 <= rate < math.inf
            or not math.isfinite(float(rate)) or rate and not float(rate)):
        raise ValueError("expected a finite nonnegative rate per Morgan")

    query = np.full(length, -1, dtype=np.intp)
    query[selected.astype(np.intp)] = np.arange(len(selected))
    bounds, edges = _edges(gaps, float(rate))
    with np.errstate(under="ignore"):
        pi = np.log(w)
        pi -= pi.max()
        pi -= math.log(math.fsum(np.exp(pi)))
    # A normalized density is at most π_min^-2 and its next prediction
    # at least q_min². With tract spread D, every surviving density is
    # at least q_min² exp(-D). A conservative bound on the negative log
    # of a nonzero product or reported ratio is 2A+5Q+7P+2D, where
    # A,Q,P are the largest negative logs of retention, redraw, prior.
    # Leave a factor of two for rounding. See the derivation in the guide.
    room = -math.log(2 * np.finfo(np.float64).tiny) + 7 * float(pi.min())
    if len(edges):
        room += 2 * float(edges[:, 0].min()) + 5 * float(edges[:, 1].min())
    with np.errstate(under="ignore"):
        priors = pi, np.exp(pi), room / 2
        transitions = edges, np.exp(edges)
    # One native array layout covers read-only, sliced and nested inputs.
    return (np.require(rows.T, np.int8, ["C", "A", "W"]),
            np.require(data, np.float64, ["C", "A", "W"]), priors, bounds, transitions, query, len(selected))


def paint(panel, intervals_morgans, log_likelihoods, weights, rate_per_morgan, *, sites=(), threads=1) -> Ancestry:
    """Smooth a pair of exchangeable copying paths given an explicit panel.

    Binary rows [K,L], adjacent Morgans [L-1], log evidence [N,L,3] for
    ALT dosage 0,1,2 and K positive weights. At a redraw either track can
    draw the same row again. See docs/haploom.md for the conditional law.

    Return log evidence [N], genotype probabilities [N,L,3], single-track
    redraw probabilities [N,L-1] and ordered pair probabilities [N,Q,K,K]
    at the Q requested zero-based sites. Inputs are read only. Raise
    ValueError for invalid data or evidence impossible under the panel.
    """
    try:
        threads = index(threads)
        inputs = _inputs(
            panel, intervals_morgans, log_likelihoods, weights, rate_per_morgan, sites)
    except (TypeError, OverflowError) as exc:
        raise ValueError("expected panel, real arrays and integer thread count") from exc
    if threads < 1:
        raise ValueError("threads must be positive")
    return _solve(inputs, 0, len(inputs[1]), threads)


def _workspace(inputs, size):
    """Live numeric array bytes for one serial batch, including its result."""
    rows, _, _, bounds, _, _, count = inputs
    length, k = rows.shape
    tracts = len(bounds) - 1
    width = max(1, int(math.sqrt(tracts)))
    chunks = (tracts + width - 1) // width
    # _sample holds two states, high and vector, replay rows, two
    # length-2L accumulators and one boolean per tract. Checking the
    # scores uses size booleans after the sample scratch has gone.
    scratch = tracts + 8 * ((chunks + width + 3) * k * (k + 1) + 4 * length)
    return 8 * size * (4 * length + count * k * k) + max(scratch, size)


def _native(inputs):
    # Pick the same implementation for every batch, even a short tail.
    rows, data = inputs[:2]
    return len(data) * len(rows) * rows.shape[1] ** 2 > 24


def _solve(inputs, first, stop, threads=1):
    rows, data, pi, bounds, edges, query, count = inputs
    data = data[first:stop]
    n, length, k = len(data), len(rows), len(pi[0])
    result = Ancestry(np.empty(n), np.zeros((n, length, 3)), np.zeros((n, length - 1)),
                      np.empty((n, count, k, k)))
    args = (rows, data, pi, bounds, edges, query, result.log_likelihood, result.genotype_probability,
            result.redraw_probability, result.pair_probability)
    team = min(n, threads)
    if not _native(inputs):
        # Same recursion for the small hand example without compiler startup.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            _serial(*args)
    elif team == 1:
        _kernels()[0](*args)
    else:
        from concurrent.futures import ThreadPoolExecutor

        scan = _kernels()[0]

        def chunk(block):
            a, b = block * n // team, (block + 1) * n // team
            scan(rows, data[a:b], pi, bounds, edges, query,
                 result.log_likelihood[a:b], result.genotype_probability[a:b],
                 result.redraw_probability[a:b], result.pair_probability[a:b])

        if not scan.signatures:
            chunk(0)
            with ThreadPoolExecutor(max_workers=team - 1) as pool:
                futures = [pool.submit(chunk, block) for block in range(1, team)]
                for future in futures:
                    future.result()
        else:
            with ThreadPoolExecutor(max_workers=team - 1) as pool:
                futures = [pool.submit(chunk, block) for block in range(1, team)]
                chunk(0)
                for future in futures:
                    future.result()
    if not np.isfinite(result.log_likelihood).all():
        raise ValueError("impossible evidence or log likelihood outside binary64 range")
    return result
