"""Poisson paired fragments. The generating library owns both ends of a molecule."""

import math
from functools import cache

import numpy as np

_MAX = np.iinfo(np.int64).max
# Keep Poisson means ten standard deviations below the count limit, as in NumPy.
_MAX_MEAN = _MAX - 10 * math.sqrt(_MAX)


@cache
def _coverage(read_bp, mean, sd):
    # Physical design bounds for the rounded normal insert distribution.
    minimum = 50
    upper = mean + 6 * sd
    if upper >= _MAX or not 0 < read_bp <= _MAX:
        raise ValueError("paired fragment dimensions exceed int64 bp")
    maximum = max(minimum, math.ceil(upper) + 1)
    if not sd:
        covered = min(max(minimum, round(mean)), 2 * read_bp)
    else:
        from .long_reads import normal_quantiles

        # Use the same deterministic midpoint quadrature as long libraries.
        lengths = np.clip(np.rint(mean + sd * normal_quantiles()), minimum, maximum)
        covered = np.minimum(lengths, 2 * read_bp).mean()
    return minimum, maximum, float(covered)


def fragment_law(model):
    """Minimum insert bp, maximum insert bp and expected unique bp sequenced."""
    return _coverage(int(model.read_length_bp), float(model.fragment_mean_bp), float(model.fragment_sd_bp))


def fragment_length(rng, mean, sd, minimum, maximum):
    """Round a normal insert to the nearest bp, ties to even, and clip."""
    value = rng.normal(mean, sd) if sd else mean
    if value >= maximum:
        return maximum
    return minimum if value <= minimum else round(value)


def _edge(bp, low, high, start, offset):
    # Comparing bp - offset to start also works when the mate extends
    # beyond the largest int64 coordinate. All marker bp are positive.
    while low < high:
        mid = (low + high) // 2
        if bp[mid] - offset < start:
            low = mid + 1
        else:
            high = mid
    return low


def mate_bounds(bp, first, end, start, length, read_bp):
    """Full overlapping mate intervals [i,j) and [k,l), clipped to marker rows [first,end)."""
    i = _edge(bp, first, end, start, 0)
    last = _edge(bp, i, end, start, length)
    if read_bp >= length:
        return i, last, i, last
    j = _edge(bp, i, last, start, read_bp)
    k = _edge(bp, i, last, start, length - read_bp)
    return i, j, k, last


def mapped_bounds(i, j, k, last, k1, k2, bias, power, u1, u2):
    """Retained disjoint mate spans, testing both *full* pre-loss ALT counts."""
    if k1 and u1 < -math.expm1(-bias * float(k1) ** power):
        j = i
    # A surviving second mate rescues the overlap if the first was lost.
    k = max(k, j)
    if k2 and u2 < -math.expm1(-bias * float(k2) ** power):
        last = k
    return i, j, k, last


def start_window(bp, target, first, left, maximum, stop):
    """Bound starts in [left,right] against markers [first,stop).

    Return the last possible start in this window, exclusive end of
    reachable markers, first marker in the next window and maximum target.
    A fragment can only hit bp in [left, right + maximum).
    """
    right = bp[stop - 1] if bp[stop - 1] - maximum < left else left + (maximum - 1)
    end, following, peak = first, first, 0.0
    while end < stop and bp[end] - maximum < right:
        value = target[end]
        if not 0 <= value < math.inf:
            raise ValueError("paired reads need finite nonnegative depth multipliers")
        peak = max(peak, value)
        if bp[end] <= right:
            following = end + 1
        end += 1
    return right, end, following, peak


@cache
def register_helpers():
    """Register the geometry shared by primary and additional copy reads."""
    from numba.extending import register_jitable

    for helper in (fragment_length, _edge, mate_bounds, mapped_bounds, start_window):
        register_jitable(helper)


def _alt(pair, present, source, side, first, end):
    total = 0
    for p in range(first, end):
        if not len(present) or present[source, p, side]:
            total += pair[p, side]
    return total


def _index(rng, high):
    """Uniform integer in [0, high), including the generator's buffered words."""
    return rng.integers(0, high)


def _fragments(bp, depth, target, rng, own, alleles, present, row, n, donor, share, foreign,
               duplicate_mean, error, read_bp, mean, sd, minimum, maximum, covered, bias, power):
    counts = np.zeros((len(bp), 2), dtype=np.int64)
    if not len(bp) or not depth:
        return counts

    # Each window has up to maximum possible starts, and each marker enters
    # at most two such envelopes. Skip gaps with no possible hit entirely.
    first = 0
    left = bp[0] - maximum + 1
    while first < len(bp):
        right, end, following, peak = start_window(bp, target, first, left, maximum, len(bp))
        width = right - left + 1
        intensity = (depth * peak) * (width / covered)
        if intensity > _MAX_MEAN:
            raise ValueError("paired fragment count exceeds int64 Poisson range")
        if peak and not intensity:
            raise ValueError("positive paired fragment intensity below binary64 range")

        # A private stream per recipient. Advancing it once per candidate
        # avoids a buffer growing with depth, even for dense, overlapping mates.
        for _ in range(rng.poisson(intensity)):
            start = left + _index(rng, width)
            length = fragment_length(rng, mean, sd, minimum, maximum)
            i, j, k, last = mate_bounds(bp, first, end, start, length, read_bp)
            if i == j and k == last:
                continue
            side = _index(rng, 2)
            source = row
            if foreign and rng.random() < foreign:
                source = _index(rng, n - 1)
                source += int(source >= row)
            if share and rng.random() < share:
                source = donor
            pair = own if source == row else alleles[source]

            # Preserve the original union for all error draws. Changing an
            # allele must never move the random stream for an unrelated hit.
            second = max(j, k)
            left_end, right_start, right_end = j, second, last
            if bias:
                k1 = _alt(pair, present, source, side, i, j)
                k2 = _alt(pair, present, source, side, k, last)
                _, left_end, right_start, right_end = mapped_bounds(
                    i, j, k, last, k1, k2, bias, power, rng.random(), rng.random()
                )
            # Thinning is nested across sites and both mates. A pair of
            # covered sites shares intensity proportional to min(T_i, T_j).
            mark = rng.random() * peak
            copies = rng.poisson(duplicate_mean) if duplicate_mean else 0
            for mate in range(2):
                low, high = (i, j) if mate == 0 else (second, last)
                for p in range(low, high):
                    if mark >= target[p]:
                        continue
                    flip = error > 0 and rng.random() < error
                    changes = rng.binomial(copies, error) if copies and error else 0
                    if not (p < left_end or right_start <= p < right_end):
                        continue
                    if len(present) and not present[source, p, side]:
                        continue
                    # A hemizygous emitter takes the homozygous error law.
                    allele = int(pair[p, side])
                    if pair[p, 0] == pair[p, 1] or (len(present) and not present[source, p, 1 - side]):
                        if flip:
                            allele = 1 - allele
                    else:
                        changes = 0
                    if counts[p, 0] + counts[p, 1] > _MAX - 1 - copies:
                        raise ValueError("paired site depth exceeds int64 range")
                    # PCR copies inherit the parent's realized allele. Their
                    # independent extra flips are binomial conditional on it.
                    counts[p, allele] += 1 + copies - changes
                    counts[p, 1 - allele] += changes

        first = following
        if first == len(bp):
            break
        left = max(right + 1, bp[first] - maximum + 1)
    return counts


@cache
def _kernel():
    from numba import njit
    from numba.extending import overload, register_jitable
    from numba.np.random.random_methods import buffered_bounded_lemire_uint32

    # Generator.integers allocates a one-element result in Numba. Its own
    # scalar primitive took 11 ms versus 108 ms per two million draws.
    # Pass the inclusive maximum. Keep the generator's special paths for
    # singletons (no draw), the full uint32 range and wider windows.
    @overload(_index)
    def lower_index(rng, high):
        def draw(rng, high):
            if 1 < high < 2**32:
                return np.int64(buffered_bounded_lemire_uint32(rng.bit_generator, high - 1))
            return rng.integers(0, high)

        return draw

    register_helpers()
    register_jitable(_alt)
    return njit(cache=True, nogil=True)(_fragments)


def paired_reads(bp, depth, target, model, rng, *, own, alleles, present, row, n, donor, share,
                 duplicate, error_rate):
    """Return primary REF/ALT counts int64[L,2] for one paired library.

    Sorted int64 bp and float64 target multipliers share the site axis L.
    Depth includes the library factor. Own int8[L,2] includes any allele
    misreads. Donors use alleles[M,L,2], where rows 0..n-1 are sequenced.
    The optional bool presence array has that same shape. A positive share
    replaces whole fragments by the indicated donor's. Duplicate is the
    fraction of final reads from PCR copies. The caller applies any final
    uncalled-base loss. Inputs are unchanged except the private generator.
    Time O(L + A log L + H) for A candidates and H mate-marker hits.
    Auxiliary space is constant beyond the output and shared quadrature.
    """
    if (target.shape != bp.shape or own.shape != (len(bp), 2) or alleles.shape[1:] != own.shape
            or not 0 <= row < n <= len(alleles) or present is not None and present.shape != alleles.shape):
        raise ValueError("paired read sample, site or copy axes do not match")
    if not 0 <= depth < math.inf or not 0 <= duplicate < 1 or not 0 <= error_rate <= 1:
        raise ValueError("invalid depth, PCR duplicate fraction or error rate")
    if not 0 <= share <= 1 or (share and (not 0 <= donor < len(alleles) or donor == row)):
        raise ValueError("a positive contamination share requires a different donor")
    if present is None:
        present = np.empty((0, 0, 0), dtype=bool)
    minimum, maximum, covered = fragment_law(model)
    return _kernel()(
        bp, float(depth), target, rng, own, alleles, present, int(row), int(n), int(donor), float(share),
        float(model.foreign_read_share) if n > 1 else 0.0, float(duplicate / (1 - duplicate)),
        float(error_rate), int(model.read_length_bp), float(model.fragment_mean_bp), float(model.fragment_sd_bp),
        minimum, maximum, covered, float(model.reference_bias), float(model.reference_bias_power),
    )
