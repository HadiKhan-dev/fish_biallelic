"""Physical marker ascertainment by independent exponential clocks on integer bp."""

import heapq
import math
from fractions import Fraction
from functools import cache
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from ._arrays import check_entries, marker_positions

# Mean-one multiplicative lognormal factors, aligned to bp 1. These are the
# simulation design's five spatial scales and default log-intensity SDs.
_SCALES_BP = (10, 100, 1_000, 10_000, 100_000)
_SIGMAS = (0.9, 0.6, 0.7, 0.6, 0.45)


def _boundaries(axis, intervals):
    """First bp with (map(bp), bp) >= each (m, physical) left boundary."""
    m, physical, weight = (np.asarray(x, dtype=np.float64) for x in intervals)
    if (m.ndim != 1 or not m.size or m.shape != physical.shape or m.shape != weight.shape
            or not np.isfinite(m).all() or m[0] != 0 or m[-1] > axis.length
            or np.any(m[1:] < m[:-1]) or np.any((m[1:] == m[:-1]) & (physical[1:] <= physical[:-1]))
            or np.any(~np.isfinite(physical) & ~np.isneginf(physical)) or physical[0] > axis.first
            or np.any(physical > axis.last) or not np.isfinite(weight).all() or np.any(weight < 0)):
        raise ValueError("expected ordered separating intervals from the first bp and nonnegative finite lengths")
    starts = axis.first_at(m)
    # A genetic event has physical = -inf. A finite source change at m can
    # move right, but never past the first bp whose map value *exceeds* m.
    delayed = physical > starts
    if delayed.any():
        x = m[delayed]
        upper = np.full(len(x), axis.last + 1, dtype=np.int64)
        interior = x < axis.length
        with np.errstate(under="ignore"):
            upper[interior] = axis.first_at(np.nextafter(x[interior], np.inf))
        starts[delayed] = np.minimum(upper, np.ceil(physical[delayed]).astype(np.int64))
    return starts, weight


def _mask_edges(first, stop, fraction, mean, rng):
    """Stationary Poisson union of half-open exponential stretches, on integer bp.

    The left endpoint is covered by Poisson(h) live stretches. At the first
    bp beyond their longest lifetime, only new starts can still be live.
    After a jump d, their count is Poisson(h * (1 - exp(-d / mean))).
    With mean count a, the longest residual T has CDF exp(-a exp(-t / mean))
    for t >= 0, including an atom at zero. This skips all interior starts.
    """
    h = -math.log1p(-fraction)
    step = h * -math.expm1(-1 / mean)
    hit = -math.expm1(-step)
    x, active = first, h
    edges = []
    # Each jump determines which starts are still unexamined. Adjacent
    # masked stretches form one run even when their physical edges differ.
    while x < stop:
        draw = rng.standard_exponential()
        if draw >= active:
            if len(edges) % 2:
                edges.append(x)
            # Once empty, each bp stays empty with probability exp(-step).
            if step == 0:
                break
            waiting = rng.standard_exponential() / step
            if waiting >= stop - x - 1:
                break
            x += 1 + int(waiting)
            active = step
            draw = -math.log1p(-hit * rng.random())  # Exp(1) conditional on draw < step
        if len(edges) % 2 == 0:
            edges.append(x)
        duration = mean * (math.log(active) - np.log(draw))
        if duration >= stop - x:
            break
        jump = max(1, math.ceil(duration))
        x += jump
        active = h * -math.expm1(-jump / mean)
    if len(edges) % 2:
        edges.append(stop)
    return np.asarray(edges, dtype=np.int64)


def _overlay(grid, profile, points, shift):
    """Add two sorted step functions with the same left endpoint.

    At coincident cuts the final value on each input applies. This
    includes collapsed ancestral intervals and a mask at the first bp.
    """
    starts = np.empty(len(grid)+len(points), np.int64)
    rates = np.empty(len(starts))
    i = j = used = 0
    while i < len(grid) or j < len(points):
        at = grid[i] if j == len(points) or i < len(grid) and grid[i] < points[j] else points[j]
        while i < len(grid) and grid[i] == at:
            i += 1
        while j < len(points) and points[j] == at:
            j += 1
        starts[used] = at
        rates[used] = profile[i-1] + shift[j-1]
        used += 1
    return starts[:used], rates[:used]


def _profile(axis, kind, sigmas, fraction, mean, rng):
    """Left boundaries and relative log rates, with -inf for masked runs."""
    first, last = axis.first, axis.last
    log_rate = np.zeros(1)
    starts = np.array([first], dtype=np.int64)
    if kind == "none":
        return starts, log_rate

    # Each scale is a multiple of the finest active one. The -sigma²/2
    # offsets sum to one common log multiplier, which cancels in both races
    # and in the calibration of the density threshold.
    finest = None
    for scale, sigma in zip(_SCALES_BP, sigmas, strict=True):
        if not sigma:
            continue
        begin = (first - 1) // scale
        n = (last - 1) // scale - begin + 1
        values = rng.standard_normal(n)
        values *= sigma
        if finest is None:
            finest = scale
            origin = begin
            starts = np.arange(n, dtype=np.int64) * scale + (1 + origin * scale)
            starts[0] = first
            log_rate = values
        else:
            stride = scale // finest
            offset = origin % stride
            log_rate += np.repeat(values, stride)[offset:offset + len(log_rate)]
    if not np.isfinite(log_rate).all():
        raise ValueError("cascade log intensity outside binary64 range")

    if fraction:
        edges = _kernels()[0](first, last + 1, fraction, mean, rng)
        if edges.size:
            points = np.r_[first, edges[edges <= last]]
            shift = np.zeros(len(points))
            shift[1::2] = -np.inf
            starts, log_rate = _kernels()[3](starts, log_rate, points, shift)
    return starts, log_rate


def _race(widths, log_rate, count, rng):
    """A run can win only if its first clock is among the earliest count.

    All later events in a run follow its first clock. Keep ties at
    the boundary for the same ordered comparison as the heap.
    """
    with np.errstate(divide="ignore"):
        first = np.log(rng.standard_exponential(len(widths))) - log_rate - np.log(widths)
    n = min(count, len(first))
    if not n:
        return np.zeros_like(widths)
    bound = np.partition(first, n-1)[n-1]
    return _kernels()[1](widths, log_rate, first, np.flatnonzero(first <= bound), count, rng)


def _arrivals(widths, log_rate, first, chosen, count, rng):
    queue = [(first[i], i) for i in chosen]
    heapq.heapify(queue)
    hits = np.zeros_like(widths)
    for event in range(count):
        time, i = queue[0]
        hits[i] += 1
        if event + 1 == count:
            break
        remaining = widths[i] - hits[i]
        if remaining:
            # The winning run loses one clock. By memorylessness its next
            # gap is Exp(remaining * rate). All other clocks remain valid.
            gap = np.log(rng.standard_exponential()) - log_rate[i] - math.log(remaining)
            heapq.heapreplace(queue, (np.logaddexp(time, gap), i))
        else:
            heapq.heappop(queue)
    return hits


def _locations(starts, widths, hits, rng):
    """Given run totals, exchangeability gives independent uniform subsets."""
    result = np.empty(hits.sum(), dtype=np.int64)
    cursor = 0
    for i in range(len(hits)):
        n = hits[i]
        if n == 0:
            continue
        if n == widths[i]:
            for j in range(n):
                result[cursor + j] = starts[i] + j
        elif n == 1:
            result[cursor] = starts[i] + rng.integers(0, widths[i])
        else:
            # Floyd's algorithm. The next draw extends the uniform subset
            # by one. A collision selects the newly available endpoint.
            seen = set()
            for j in range(n):
                end = widths[i] - n + j
                pick = rng.integers(0, end + 1)
                if pick in seen:
                    pick = end
                seen.add(pick)
                result[cursor + j] = starts[i] + pick
        cursor += n
    return result


@cache
def _kernels():
    from numba import njit

    return tuple(njit(cache=True, nogil=True)(f) for f in (_mask_edges, _arrivals, _locations, _overlay))


def _probabilities(widths, log_rate, target):
    """Solve sum n_i (1 - exp(-t w_i)) = target in log time."""
    capacity = int(widths.sum())
    if not 0 < target < capacity:
        raise ValueError(f"per_mb target {target} must lie strictly between zero and capacity {capacity}")
    share = target / capacity
    if len(widths) == 1 or np.all(log_rate == log_rate[0]):
        return np.full(len(widths), share)

    from scipy.optimize import brentq

    missing = capacity - target
    complement = target > missing

    def residual(log_time):
        with np.errstate(over="ignore", under="ignore"):
            exposure = np.exp(log_time + log_rate)
            if complement:
                return missing - (widths * np.exp(-exposure)).sum()
            return -(widths * np.expm1(-exposure)).sum() - target

    # Giving every bp the largest or smallest rate brackets the unique
    # solution. At high density use the small survival probability directly.
    hazard = -math.log(missing / capacity) if complement else -math.log1p(-share)
    center = math.log(hazard) if hazard else math.log(target) - math.log(capacity)
    low, high = center - log_rate.max(), center - log_rate.min()
    if residual(low) >= 0:
        time = low
    elif residual(high) <= 0:
        time = high
    else:
        time = brentq(residual, low, high)
    with np.errstate(over="ignore", under="ignore"):
        return -np.expm1(-np.exp(time + log_rate))


def _sample(starts, log_rate, stop, rng, *, count=None, target=None, exclude=None):
    """Sample runs. Delete excluded bp from the coordinate system, then undo."""
    if exclude is not None:
        starts = starts - np.searchsorted(exclude, starts)
        stop -= len(exclude)
    widths = np.diff(starts, append=stop)
    keep = (widths > 0) & np.isfinite(log_rate)
    starts, widths, log_rate = starts[keep], widths[keep], log_rate[keep]
    if count is None:
        hits = rng.binomial(widths, _probabilities(widths, log_rate, target))
    else:
        capacity = int(widths.sum())
        if count > capacity:
            raise ValueError(f"count {count} exceeds eligible-position capacity {capacity}")
        if count == capacity:
            hits = widths
        elif len(widths) == 1:
            hits = np.array([count], dtype=np.int64)
        else:
            hits = _race(widths, log_rate, count, rng)
    bp = _kernels()[2](starts, widths, hits, rng)
    bp.sort(kind="stable")
    if exclude is not None:
        bp += np.searchsorted(exclude - np.arange(len(exclude)), bp, side="right")
    return bp


def _position_chunks(path):
    """Split on whitespace without retaining a whole long input line."""
    tail = ""
    with Path(path).open() as stream:
        while text := stream.read(16384):
            text = tail + text
            fields = text.split()
            tail = "" if text[-1].isspace() else fields.pop()
            yield fields
    if tail:
        yield [tail]


def listed_count(path):
    return sum(map(len, _position_chunks(path)))


def listed_positions(path):
    try:
        return np.fromiter((int(x) for part in _position_chunks(path) for x in part), np.int64)
    except (OSError, ValueError, OverflowError) as exc:
        raise ValueError(f"cannot read integer site positions ({exc})") from exc


def _listed(positions, axis):
    if isinstance(positions, (str, Path)):
        positions = listed_positions(positions)
    if (isinstance(positions, (list, tuple)) and not positions
            or isinstance(positions, np.ndarray) and positions.shape == (0,)):
        return np.empty(0, dtype=np.int64)
    bp = marker_positions(positions)
    if bp[0] < axis.first or bp[-1] > axis.last:
        raise ValueError("listed positions must be within the chromosome")
    return bp


def _number(options, key, default):
    value = options.get(key, default)
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return float(value)


def _extra_sites(real, fraction):
    share = Fraction(str(fraction))
    return int(real * share / (1 - share) + Fraction(1, 2))


def site_design(axis, options, *, distinct=False):
    """Check deterministic inputs before creating a recoverable run."""
    count, density, positions = (options.get(k) for k in ("count", "per_mb", "positions"))
    if sum(value is not None for value in (count, density, positions)) != 1:
        raise ValueError("supply exactly one of count, per_mb or positions")
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError("count must be a positive integer")
        count = int(count)
        if count > axis.last - axis.first + 1:
            raise ValueError("count exceeds chromosome capacity")
    if density is not None:
        density = _number(options, "per_mb", None)
        if not 0 < density < 1e6:
            raise ValueError("per_mb must be positive and below chromosome capacity")
    kind = options.get("profile", "none")
    if kind not in ("none", "cascade") or positions is not None and kind != "none":
        raise ValueError("profile must be none or cascade, with none required for listed positions")
    if options.get("variant_against", "cohort") not in ("cohort", "reference"):
        raise ValueError("variant_against must be cohort or reference")
    sigmas = options.get("sigmas", _SIGMAS)
    check_entries(sigmas)
    sigmas = np.asarray(sigmas)
    if (sigmas.shape != (5,) or sigmas.dtype.kind not in "iuf"
            or not np.isfinite(sigmas).all() or np.any(sigmas < 0)):
        raise ValueError("supply five finite nonnegative log-intensity sigmas")
    masked = _number(options, "masked_fraction", 0.10)
    mean = _number(options, "masked_mean_bp", 6_000)
    _number(options, "spurious_fraction", 0)
    fraction = options.get("spurious_fraction", 0)
    if not 0 <= masked < 1 or mean < 1 or not 0 <= fraction < 1:
        raise ValueError("masked and spurious fractions must be in [0, 1) and masked_mean_bp at least 1")
    if positions is not None:
        positions = _listed(positions, axis)
        # All listed sites survive if a distinct leaf is guaranteed.
        # Otherwise wait for the realized separating lengths.
        if distinct or options.get("variant_against") == "reference":
            extra = _extra_sites(len(positions), fraction)
            if len(positions) + extra > axis.last - axis.first + 1:
                raise ValueError("too few unlisted positions for the requested spurious sites")
    return count, density, positions, kind, sigmas, masked, mean, fraction


def draw_sites(axis, intervals, options, profile_rng, rng):
    """Draw increasing int64 bp, aligned bool spurious flags and dropped int64 bp.

    Intervals are parallel arrays of relative Morgans, physical tie breakers
    and separating lengths in generations. The caller includes the reference
    in the separating set only for variant_against='reference'. Both generators
    are consumed independently. Inputs are unchanged. Invalid designs raise
    ValueError. For R combined physical runs and L sampled sites, storage is
    O(R + L) and work at most O((R + L) log(R + L)) including run merges.
    """
    count, density, positions, kind, sigmas, masked, mean, fraction = site_design(axis, options)
    if profile_rng is rng:
        raise ValueError("supply independent profile and site generators")

    tree, weights = _boundaries(axis, intervals)
    grid, profile = _profile(axis, kind, sigmas, masked, mean, profile_rng)
    stop = axis.last + 1
    dropped = np.empty(0, dtype=np.int64)
    # Round an exact half upwards, even for decimal inputs such as 0.6
    # where the binary64 ratio 0.6 / 0.4 can land just below 1.5.
    share = Fraction(str(fraction))
    half = Fraction(1, 2)
    if positions is not None:
        listed = positions
        keep = weights[np.searchsorted(tree, listed, side="right") - 1] > 0
        sites, dropped = listed[keep], listed[~keep]
    else:
        with np.errstate(divide="ignore"):
            starts, rates = _kernels()[3](grid, profile, tree, np.log(weights))
        if count is not None:
            extra = int(count * share + half)
            sites = _sample(starts, rates, stop, rng, count=count - extra)
        else:
            target = density * (stop - axis.first) / 1e6
            sites = _sample(starts, rates, stop, rng, target=target)
        listed = sites
    if count is None:
        extra = _extra_sites(len(sites), fraction)
    if not extra:
        return sites, np.zeros(len(sites), dtype=bool), dropped
    # Spurious sites require no separating branch. Reserve the *entire*
    # supplied list, including positions dropped for zero separating length.
    nulls = _sample(grid, profile, stop, rng, count=extra, exclude=listed)
    bp = np.concatenate((sites, nulls))
    bp.sort(kind="stable")
    marked = np.zeros(len(bp), dtype=bool)
    marked[np.searchsorted(bp, nulls)] = True
    return bp, marked, dropped
