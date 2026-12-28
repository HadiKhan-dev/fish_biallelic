"""Stationary Poisson libraries, integrated exactly over whole-molecule footprints."""

import math
from functools import cache
from numbers import Integral, Real

import numpy as np


def _depth(value):
    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError("mean depths must be finite and nonnegative")
    if float(value) >= 2**63:
        raise ValueError("mean depth exceeds int64 read count range")
    if value and not float(value):
        raise ValueError("nonzero mean depth below binary64 range")
    return float(value)


def _profile(value):
    """Scalar independent depth, or summed depth per distinct sequenced footprint."""
    if not isinstance(value, (tuple, list)):
        return _depth(value)
    if not value:
        raise ValueError("supply at least one library")
    groups = {}
    for entry in value:
        if not isinstance(entry, dict) or set(entry) not in (
            {"depth", "read_bp"}, {"depth", "read_bp", "fragment_bp"}
        ):
            raise ValueError("a library needs depth, read_bp and optionally fragment_bp")
        read = entry["read_bp"]
        span = entry.get("fragment_bp", read)
        for length in (read, span):
            if not isinstance(length, Integral) or isinstance(length, bool) or not 1 <= int(length) < 2**63:
                raise ValueError("library lengths must be positive int64 bp")
        # Overlapping mates contribute each covered position once.
        shape = int(span), int(read) if 2 * int(read) < int(span) else 0
        groups.setdefault(shape, []).append(_depth(entry["depth"]))
    profile = tuple((shape, math.fsum(parts)) for shape, parts in sorted(groups.items()))
    _depth(math.fsum(depth for _, depth in profile))
    return profile


def _footprints(bp, span, mate):
    """Map integer start intervals to marker ranges without visiting unobserved bp."""
    # Offsets [a,b) cover x for integer starts in (x-b,x-a].
    # Sort openings and closings together, retaining the inverse indices.
    offsets = (span, span - mate, mate, 0) if mate else (span, 0)
    cuts = np.concatenate([bp - offset for offset in offsets])
    order = np.argsort(cuts, kind="stable")
    active = np.cumsum(1 - 2 * ((order // len(bp)) % 2))
    ordered = cuts[order]
    widths = np.zeros_like(ordered)
    # Empty physical gaps produce no observed hits. Exclude them before
    # computing Poisson means, regardless of how far apart markers lie.
    np.subtract(ordered[1:], ordered[:-1], out=widths[1:], where=active[:-1] > 0)
    positive = widths > 0
    index = np.empty_like(order)
    index[order] = np.cumsum(positive)
    covered = 2 * mate if mate else span
    return widths[positive] / (2.0 * covered), index.reshape(len(offsets), len(bp))


def _starts(rng, depth, fractions):
    """One Poisson count per distinct start slice and homologue."""
    means = depth * fractions
    if np.any(means == 0):
        raise ValueError("positive molecule intensity below binary64 range")
    return rng.poisson(means[:, None], size=(len(means), 2))


_MAXIMUM = np.iinfo(np.int64).max


def _sweep(target, draws, index):
    """Slide a start window along each mate. Only local totals need to fit."""
    for segment in range(0, len(index), 2):
        for copy in range(2):
            first = end = hits = 0
            for j in range(len(target)):
                left, right = index[segment, j], index[segment + 1, j]
                # A disjoint window has no surviving starts.
                if left >= end:
                    hits = 0
                    end = left
                else:
                    for k in range(first, left):
                        hits -= draws[k, copy]
                for k in range(end, right):
                    count = draws[k, copy]
                    if count > _MAXIMUM - hits:
                        raise ValueError("per-copy depth exceeds int64 range")
                    hits += count
                if hits > _MAXIMUM - target[j, copy]:
                    raise ValueError("per-copy depth exceeds int64 range")
                target[j, copy] += hits
                first, end = left, right


def _channels(counts, pair, flips):
    """Turn the per-copy depths into REF and ALT, reusing the output buffer."""
    for j in range(len(pair)):
        a, b = counts[j, 0], counts[j, 1]
        if b > _MAXIMUM - a:
            raise ValueError("total marker depth exceeds int64 range")
        x, y = flips[j, 0], flips[j, 1]
        alt = (a - x if pair[j, 0] else x) + (b - y if pair[j, 1] else y)
        counts[j, 0] = a + b - alt
        counts[j, 1] = alt


@cache
def _kernels():
    from numba import njit

    return njit(cache=True, nogil=True)(_sweep), njit(cache=True, nogil=True)(_channels)
