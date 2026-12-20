"""Map bins, interval-censored event mass and the aggregated recombination map of one chromosome.

Rates are expected crossovers per observable meiosis-bp, given the switch probabilities of the meioses' marker
intervals (the parity of consecutive released chain bins); bins without exposure have NaN rates, not
zero recombination. No event or exposure crosses an assembly break (map bins are split at component edges).
"""

from __future__ import annotations

import math

import numpy as np

from ...contracts.recombination import RecombinationMap
from ...core.kernels import kernel, overload_table
from ...core.positions import coordinate_order, insertion_indices

_OVERLOADS = overload_table(
    {
        "_add_point": "f64[1]:?, f64[1], f64*2",
        "add_genetic_interval": (
            "f64[1]:?, f64[1], f64*3, f64[1], f64[1]",
            "f64[1]:?, f64[1], f64*3, f64[1]:ro, f64[1]:ro",
            "f64[1], f64[1], f64*3, f64[1]:ro, f64[1]",
        ),
        "add_interval": "f64[1]:?, f64[1], f64*3",
        "_posterior_intervals": "f64[1]:ro, b[1]:ro, f64[1]:ro*2, f64, b, f64[1]:ro*3",
        "_aggregate_crossovers": "f64[1]:ro, f64[2]:ro, i64[1]:ro, f64[1]:ro*3",
        "_aggregate_spans": "f64[1]:ro, f64[2]:ro, i64[1]:ro",
    }
)


def _ro(array, dtype):
    """Return a zero-copy C-contiguous read-only view for single-overload internal kernels."""
    view = np.ascontiguousarray(array, dtype=dtype).view()
    view.flags.writeable = False
    return view


_EMPTY_F1 = _ro(np.zeros(0, dtype=np.float64), np.float64)

# Small physical-bp background recombination density floor (Morgans / bp; ~1e-7 of 1 cM/Mb)
# regularizing map-based interval allocation continuously as genetic length lam -> 0 (D10-32).
_MAP_DENSITY_FLOOR_PER_BP = 1e-15


def _unique_coordinates(values):
    ordered = values[coordinate_order(values)]
    return ordered[np.r_[True, ordered[1:] != ordered[:-1]]]


def _project(axis, queries, values=None):
    """Upper insertion ranks, or piecewise-linear coordinates with the same clamped tails as interp."""
    q = np.asarray(queries, dtype=np.float64)
    ranks = insertion_indices(axis, q, right=True)
    if values is None:
        return ranks
    left = np.maximum(0, ranks - 1)
    right = np.minimum(ranks, len(axis) - 1)
    delta = axis[right] - axis[left]
    slope = np.divide(values[right] - values[left], delta, out=np.zeros_like(q), where=delta > 0)
    return values[left] + slope * (q - axis[left])


def map_bins(positions, components, bin_bp):
    """Map bin edges (bp, float64): coordinate-anchored fixed-width grid on [lo, hi], split at component edges.

    Interior bin boundaries lie at integer multiples of ``bin_bp`` strictly inside ``(lo, hi)``,
    so perturbing a terminal site never shifts interior bin edges across the chromosome (D10-31).
    """
    if len(positions) == 0:
        return np.zeros(1, dtype=np.float64)
    lo, hi = float(positions[0]), float(positions[-1])
    if hi <= lo:
        return np.array([lo], dtype=np.float64)
    step = float(bin_bp)
    first_k = math.floor(lo / step) + 1
    last_k = math.ceil(hi / step) - 1
    if last_k >= first_k:
        interior = np.arange(first_k, last_k + 1, dtype=np.float64) * step
        interior = interior[(interior > lo) & (interior < hi)]
        bins = np.r_[lo, interior, hi]
    else:
        bins = np.array([lo, hi], dtype=np.float64)
    changes = np.flatnonzero(components[1:] != components[:-1])
    return _unique_coordinates(np.r_[bins, positions[changes], positions[changes + 1]])


def genetic_knots(positions, chromosome_map):
    """(interpolation knots bp, knot Morgans) with a supplied map; (None, None) without.

    The knots keep every map knot between the first and last site (hotspots between SNPs included),
    without allocating a per-site genetic-coordinate array.
    """
    if not chromosome_map.has_map or len(positions) == 0:
        return None, None
    knots = _unique_coordinates(np.r_[positions[0], chromosome_map.positions_bp, positions[-1]])
    return knots, chromosome_map.cumulative_morgans(knots)


def genetic_coordinates(positions, chromosome_map):
    """(site Morgans, interpolation knots bp, knot Morgans) with a supplied map; (None, None, None) without.

    The knots keep every map knot between the first and last site (hotspots between SNPs included).
    """
    knots, knot_genetic = genetic_knots(positions, chromosome_map)
    if knots is None:
        return None, None, None
    return chromosome_map.cumulative_morgans(positions), knots, knot_genetic


@kernel(overloads=_OVERLOADS["_add_point"], cache=True, inline="always", nogil=True)
def _add_point(bins, totals, pos, mass):
    """Deposit point mass of a zero-width interval into its enclosing bin (split evenly at interior edges)."""
    n_bins = len(totals)
    if n_bins == 0 or mass == 0.0 or pos < bins[0] or pos > bins[n_bins]:
        return
    index = np.searchsorted(bins, pos, side="right") - 1
    if index >= n_bins:
        totals[n_bins - 1] += mass
    elif index > 0 and bins[index] == pos:
        totals[index - 1] += 0.5 * mass
        totals[index] += 0.5 * mass
    else:
        totals[max(0, index)] += mass


@kernel(overloads=_OVERLOADS["add_interval"], cache=True, nogil=True)
def add_interval(bins, totals, left, right, density):
    """Add density x overlap (bp) of [left, right] to every bin it overlaps."""
    if right <= left or len(totals) == 0:
        return
    index = max(0, np.searchsorted(bins, left, side="right") - 1)
    while index < len(totals) and bins[index] < right:
        width = max(0.0, min(right, bins[index + 1]) - max(left, bins[index]))
        totals[index] += density * width
        index += 1


@kernel(overloads=_OVERLOADS["add_genetic_interval"], cache=True, nogil=True)
def add_genetic_interval(bins, totals, left, right, density, map_positions_bp, map_genetic_morgans):
    """Add density x integrated genetic length (Morgans) of [left, right] inside every bin it overlaps."""
    if right <= left or len(totals) == 0:
        return
    index = max(0, np.searchsorted(bins, left, side="right") - 1)
    while index < len(totals) and bins[index] < right:
        a, b = max(left, bins[index]), min(right, bins[index + 1])
        if b > a:
            mass = np.interp(b, map_positions_bp, map_genetic_morgans) - np.interp(
                a, map_positions_bp, map_genetic_morgans
            )
            totals[index] += density * mass
        index += 1


@kernel(overloads=_OVERLOADS["_posterior_intervals"], cache=True, nogil=True)
def _posterior_intervals(
    positions, resets, switch, bins, rate, has_map, genetic, map_positions_bp, map_genetic_morgans
):
    counts = np.zeros(max(0, len(bins) - 1), dtype=np.float64)
    exposure = np.zeros_like(counts)
    for i in range(1, len(positions)):
        if resets[i]:
            continue
        left, right = float(positions[i - 1]), float(positions[i])
        distance = right - left
        if distance <= 0.0:
            _add_point(bins, counts, left, float(switch[i]))
            continue
        lam = genetic[i] - genetic[i - 1] if has_map else rate * distance
        tangent = math.tanh(lam)
        positive = lam > 0.0
        odd_mean = lam / tangent if positive else 1.0
        expected = lam * tangent + switch[i] * (odd_mean - lam * tangent)
        if not has_map:
            add_interval(bins, counts, left, right, expected / distance)
        else:
            eff_lam = lam + _MAP_DENSITY_FLOOR_PER_BP * distance
            if lam > 0.0:
                add_genetic_interval(
                    bins, counts, left, right, expected / eff_lam, map_positions_bp, map_genetic_morgans
                )
            add_interval(bins, counts, left, right, expected * _MAP_DENSITY_FLOOR_PER_BP / eff_lam)
        add_interval(bins, exposure, left, right, 1.0)
    return counts, exposure


def posterior_intervals(
    positions, resets, switch, bins, rate, genetic=None, map_positions_bp=None, map_genetic_morgans=None
):
    """Per bin expected crossovers and exposure between consecutive released markers of one meiosis.

    Between consecutive informative markers with genetic length lambda, Poisson/Haldane endpoint parity gives
    E[N | even] = lambda tanh(lambda) and E[N | odd] = lambda / tanh(lambda) (-> 1 as lambda -> 0); the interval's
    switch probability mixes them. Event mass is uniform in genetic distance; it is uniform in bp without a map and
    where the map gives the interval no genetic length (there an odd parity still counts its lambda -> 0 limit, one
    crossover: the data override the map's zero prior).
    """
    has_map = genetic is not None
    return _posterior_intervals(
        _ro(positions, np.float64),
        _ro(resets, np.bool_),
        _ro(switch, np.float64),
        _ro(bins, np.float64),
        float(rate),
        has_map,
        _ro(genetic, np.float64) if has_map else _EMPTY_F1,
        _ro(map_positions_bp, np.float64) if has_map else _EMPTY_F1,
        _ro(map_genetic_morgans, np.float64) if has_map else _EMPTY_F1,
    )


@kernel(overloads=_OVERLOADS["_aggregate_crossovers"], cache=True, nogil=True)
def _aggregate_crossovers(bins, crossovers, ranks, map_bins_m, map_left_m, map_right_m):
    """The aggregate input order is retained. Each endpoint and map edge was projected just once."""
    n = len(bins) - 1
    counts = np.zeros(n, dtype=np.float64)
    has_map = len(map_bins_m) > 0
    for row in range(crossovers.shape[0]):
        left = crossovers[row, 0]
        right = crossovers[row, 1]
        idx = max(0, ranks[row] - 1)
        if right <= left:
            if n and bins[0] <= left <= bins[n]:
                if idx >= n:
                    counts[n - 1] += 1.0
                elif idx > 0 and bins[idx] == left:
                    counts[idx - 1] += 0.5
                    counts[idx] += 0.5
                else:
                    counts[idx] += 1.0
            continue
        dist = right - left
        length = map_right_m[row] - map_left_m[row] if has_map else 0.0
        eff_length = (length + _MAP_DENSITY_FLOOR_PER_BP * dist) if has_map else dist
        while idx < n and bins[idx] < right:
            a = max(left, bins[idx])
            b = min(right, bins[idx + 1])
            if b > a:
                if has_map:
                    ml = map_left_m[row] if a == left else map_bins_m[idx]
                    mr = map_right_m[row] if b == right else map_bins_m[idx + 1]
                    counts[idx] += ((mr - ml) + _MAP_DENSITY_FLOOR_PER_BP * (b - a)) / eff_length
                else:
                    counts[idx] += (b - a) / dist
            idx += 1
    return counts


@kernel(overloads=_OVERLOADS["_aggregate_spans"], cache=True, nogil=True)
def _aggregate_spans(bins, spans, ranks):
    """Exposure and union coverage in one sweep of spans ordered by start coordinate."""
    totals = np.zeros(len(bins) - 1, dtype=np.float64)
    covered = np.zeros_like(totals)
    reached = -np.inf
    for row in range(spans.shape[0]):
        left, right = spans[row, 0], spans[row, 1]
        idx = max(0, ranks[row] - 1)
        while idx < len(totals) and bins[idx] < right:
            a = max(left, bins[idx])
            b = min(right, bins[idx + 1])
            if b > a:
                totals[idx] += b - a
                covered[idx] += max(0.0, b - max(a, reached))
            idx += 1
        reached = max(reached, right)
    return totals, covered


def aggregate_map(bins, crossovers, callable_spans, expected, exposure, knots, knot_genetic):
    """RecombinationMap from the decoded meioses.

    ``crossovers`` (n, 5) and ``callable_spans`` (m, 3) of all edges (called events are spread over their flanking
    interval by genetic mass for binning only, uniformly in bp where it has none);
    ``expected``/``exposure`` float64 [E, B] per edge and map
    bin; the union of ``callable_spans`` is the covered sequence.
    """
    bins_arr = np.ascontiguousarray(bins, dtype=np.float64)
    bins_ro = _ro(bins_arr, np.float64)
    co_arr = np.ascontiguousarray(crossovers, dtype=np.float64)
    if co_arr.ndim == 1:
        co_arr = co_arr.reshape(0, 5)
    sp_arr = np.ascontiguousarray(callable_spans, dtype=np.float64)
    if sp_arr.ndim == 1:
        sp_arr = sp_arr.reshape(0, 3)
    ranks = _ro(_project(bins_arr, co_arr[:, 0]), np.int64)
    m_bins = m_left = m_right = _EMPTY_F1
    if knots is not None:
        knots = np.asarray(knots, dtype=np.float64)
        knot_genetic = np.asarray(knot_genetic, dtype=np.float64)
        m_bins = _ro(_project(knots, bins_arr, knot_genetic), np.float64)
        m_left = _ro(_project(knots, co_arr[:, 0], knot_genetic), np.float64)
        m_right = _ro(_project(knots, co_arr[:, 1], knot_genetic), np.float64)
    counts = _aggregate_crossovers(bins_ro, _ro(co_arr, np.float64), ranks, m_bins, m_left, m_right)
    sorted_spans = _ro(sp_arr[coordinate_order(sp_arr[:, 0])], np.float64)
    ranks = _ro(_project(bins_arr, sorted_spans[:, 0]), np.int64)
    called_exposure, covered = _aggregate_spans(bins_ro, sorted_spans, ranks)
    expected_total = expected.sum(axis=0)
    exposure_total = exposure.sum(axis=0)
    rate = np.divide(expected_total * 1e8, exposure_total, out=np.full_like(counts, np.nan), where=exposure_total > 0)
    distance = rate * covered / 1e6
    return RecombinationMap(
        bins_arr,
        counts,
        exposure_total,
        expected_total,
        called_exposure,
        np.divide(counts * 1e8, called_exposure, out=np.full_like(counts, np.nan), where=called_exposure > 0),
        covered,
        np.divide(exposure_total, covered, out=np.zeros_like(exposure_total), where=covered > 0),
        rate,
        distance,
        np.r_[0.0, np.cumsum(np.nan_to_num(distance, nan=0.0))],
    )
