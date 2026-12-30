"""Molecular continuity on the physical axis, independent of genetic redraws."""

import numpy as np
from numba import njit
from numba.extending import register_jitable

from .read_dependence import _view


def cell_depth(ad):
    """A partial AD pair provides no total, even when its signed sum is zero."""
    d = ad.sum(axis=-1, dtype=np.int64)
    d[(ad[..., 0] < 0) | (ad[..., 1] < 0)] = -1
    return d


@register_jitable
def overlap(bp, upper, survival, left, right):
    k = np.searchsorted(upper, abs(bp[right]-bp[left]))
    return survival[k] if k < len(survival) else 0.


@register_jitable
def through(ab, bc, ac, estimate, a, b, c):
    """Expected three-site count constrained by the three pair margins.

    The empirical survival curve can be inconsistent with a joint law.
    A negative result denotes an impossible set of margins.
    """
    low = max(0., ab+ac-a, bc+ac-c, ab+bc-b)
    high = min(ab, bc, ac)
    return min(high, max(low, estimate)) if low <= high else -1.


@njit(cache=True, nogil=True)
def _roles(seen, depth, bp, upper, weights):
    """One representative tag at either observation under Poisson thinning.

    Under equal exposure the shared and private rates are s and 1−s.
    Conditioning on one tag at each end gives weights s and (1−s)².
    Intervening absence cannot distinguish a gap between mates, base
    loss or a change in molecule. Use the measured pair overlap alone.
    Scale by the fraction of the deeper pool that can be paired. This
    approximates unequal exposures without identifying individual tags.
    """
    n, length = seen.shape
    result = np.ones((n, length))
    result[:, :1] = 0.
    for i in range(n):
        previous = -1
        for end in range(length):
            if not seen[i, end]:
                continue
            start = previous
            previous = end
            result[i, end] = 0.
            if start < 0:
                continue
            w = weights[i]
            s = overlap(bp, upper, w, start, end)
            if s <= 0.:
                continue
            left, right = depth[i, start], depth[i, end]
            result[i, end] = s/(s+(1.-s)**2) * (min(left, right)/max(left, right))
    return result


def roles(seen, depth, bp, curve):
    upper, weights = curve
    if seen.shape != depth.shape or weights.shape != (len(seen), len(upper)) or len(bp) != seen.shape[1]:
        raise ValueError("read roles require aligned samples and physical marker axes")
    if np.any(seen & (depth <= 0)):
        raise ValueError("observed read roles require positive depth")
    return _roles(_view(seen, np.bool_), _view(depth, np.int64), _view(bp, np.int64),
                  _view(upper, np.int64), _view(weights, np.float64))
