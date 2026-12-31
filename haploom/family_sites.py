"""One common family-evidence axis per assessed chromosome.

Limit repeated use of the same molecules before limiting marker density
on the map. Neither operation establishes independent transmissions.
"""

from dataclasses import dataclass

import numpy as np

from .evidence import Assessment
from .family_axis import center_cells
from .genetic_map import fallback_rate

# Require a common variant with at least one observed sample pair.
# The founder discovery screen has its own depth criterion.
_MINOR = .05
# One 0.008 M cell holds at most 16 observations, including on a plateau.
# The 10 kb floor on uncovered material protects the later rate estimate
# against a low configured fallback. The densities coincide at 5 cM/Mb.
_PER_MORGAN = 2_000
_PER_BP = 1 / 10_000
_CELL = 16
# An odd number of whole cells keeps the centre fixed at the upper bound.
_LIMIT = 10_000
# Each boundary can cost one observation. Localize reselection to
# 16 spacings and the adjacent boundary.
_SECTOR = 16


@dataclass(frozen=True)
class FamilySites:
    """Increasing indices on Assessment.kept and their physical positions.

    Frequency is the ALT probability on a random cohort copy. Gaps between
    selected markers carry working Morgans and uncovered bp separately.
    """
    indices: np.ndarray
    positions_bp: np.ndarray
    frequency: np.ndarray
    intervals_morgans: np.ndarray
    fallback_bp: np.ndarray
    report: dict


def _flank(distance, gap):
    """Pack from the outer edge inwards, simultaneously in every sector."""
    if not distance.size:
        return distance
    sector = distance // gap // _SECTOR
    first = np.r_[0, 1 + np.flatnonzero(np.diff(sector))]
    stop = np.r_[first[1:], len(distance)]
    take = np.zeros(len(distance), bool)
    # Move the search axis down instead of adding to a large coordinate.
    threshold = distance - gap
    # Each choice determines the next feasible observation. At most
    # _SECTOR vector steps, with no iteration across unoccupied space.
    while first.size:
        take[first] = True
        first = np.searchsorted(threshold, distance[first])
        active = first < stop
        first, stop = first[active], stop[active]
    chosen = np.flatnonzero(take)
    # A boundary conflict can only involve two facing points. Retain
    # the inner sector's point. No point can conflict at both boundaries.
    clash = np.flatnonzero(np.diff(distance[chosen]) < gap)
    take[chosen[clash]] = False
    return np.flatnonzero(take)


def _space(sites, bp, gap):
    """Reflect both flanks about the midpoint of the full retained span."""
    if not gap or len(sites) < 2:
        return sites
    positions = bp[sites]
    # Markers strictly left or right of the midpoint satisfy 2x < s
    # or 2x > s. Search for both cuts before allocating flank distances.
    s = int(bp[0]) + int(bp[-1])
    first, after = np.searchsorted(positions, [(s + 1) // 2, s // 2 + 1])
    a = _flank(positions[:first] - bp[0], gap)
    b = len(sites) - 1 - _flank(bp[-1] - positions[after:][::-1], gap)
    middle = np.arange(first, after)
    if a.size and b.size and positions[b[-1]] - positions[a[-1]] < gap:
        # All points inside the last gap fit between the preceding choices.
        # Keep the nearest to the axis centre. A tied pair cannot be kept
        # together, and choosing a representative would depend on orientation.
        lo, hi = a[-1], b[-1] + 1
        x = positions[lo:hi]
        offset = np.abs((x - bp[0]) - (bp[-1] - x))
        middle = lo + np.flatnonzero(offset == offset.min())
        a, b = a[:-1], b[:-1]
    if (middle.size != 1
            or a.size and positions[middle[0]] - positions[a[-1]] < gap
            or b.size and positions[b[-1]] - positions[middle[0]] < gap):
        middle = middle[:0]
    return sites[np.concatenate((a, middle, b[::-1]))]


def _target(intervals, uncovered, rate):
    """Marker mass on the selection map, for scalars or individual gaps."""
    return _PER_MORGAN * intervals + max(0., _PER_BP - _PER_MORGAN * rate / 1e8) * uncovered


def site_bound(retained, span, uncovered, rate):
    """An occupied cell has at most _CELL markers. Only the two endpoint
    cells can extend beyond the map. Round outwards before admission.
    """
    mass = _target(span, uncovered, rate)
    return min(retained, _LIMIT, int(np.ceil(mass)) + 2*_CELL)


def _budget(sites, intervals, uncovered, rate):
    """Measure target counts, keeping the scientific map unchanged."""
    if len(sites) < 2:
        return sites
    target = _target(intervals, uncovered, rate)
    # Accumulate from both ends for reflection symmetry. Only the spaced
    # sites and the two original endpoints need centred grid coordinates.
    work = np.empty(len(target) + 1)
    work[0] = 0.
    np.cumsum(target, out=work[1:])
    axis = np.empty(len(sites) + 2)
    axis[1:-1] = work[sites]
    axis[-1] = work[-1]
    work[-1] = 0.
    np.cumsum(target[::-1], out=work[:-1][::-1])
    axis[1:-1] -= work[sites]
    axis[0] = -work[0]
    del work, target
    axis *= .5
    span = axis[-1] - axis[0]
    pitch = _CELL * max(1., span / _LIMIT)
    cells = center_cells(axis, pitch)
    edge = cells[-1]
    fraction = .5 * span / pitch - edge + .5
    outside = max(1, round(_CELL * fraction))
    occupied = cells[1:-1]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(occupied))]
    count = np.diff(np.r_[starts, len(sites)])
    partial = (edge > 0) & (np.abs(occupied[starts]) == edge)
    quota = np.minimum(count, np.where(partial, outside, _CELL))

    # Round equally spaced ranks, resolving half ranks in opposite senses
    # on opposite flanks. A single outside slot keeps its outermost point.
    group = np.repeat(np.arange(len(starts)), quota)
    step = np.arange(len(group)) - np.repeat(quota.cumsum() - quota, quota)
    last = quota[group] - 1
    reverse = occupied[starts[group]] > 0
    step = np.where(reverse, last - step, step)
    offset = (step * (count[group] - 1) + last // 2) // np.maximum(1, last)
    offset = np.where(reverse, count[group] - 1 - offset, offset)
    return sites[starts[group] + offset]


def _gaps(values, sites):
    """Disjoint original intervals. Preserve tiny rises after long gaps."""
    if len(sites) < 2:
        return values[:0].copy()
    return np.add.reduceat(values[:sites[-1]], sites[:-1])


def space_libraries(raw, panel, sharing):
    """Leave neutral likelihoods for repeated observations in each library.

    Choose representatives on one common coordinate grid, independently
    of the alleles or coverage of individual markers. Keep the actual
    positions and genetic distances. Equal lag estimates share one mask.
    """
    if sharing is None or raw.shape[1] < 2:
        return
    groups = {}
    gap = panel.report["minimum_gap_bp"]
    for row, limit in enumerate(sharing.range_bp):
        if limit >= gap:
            groups.setdefault(int(limit), []).append(row)
    axis = np.arange(raw.shape[1])
    for lag, rows in groups.items():
        keep = _space(axis, panel.positions_bp, lag+1)
        discard = np.ones(len(axis), bool)
        discard[keep] = False
        raw[np.ix_(rows, discard)] = 0.


def select_sites(assessment: Assessment, *, fallback_cm_per_mb: float) -> FamilySites:
    """Use all samples, including those flagged for the founder view.

    The common axis obeys the exclusion shared by every library.
    Longer fitted ranges are applied to their own rows at the likelihood
    boundary. Extra QC tail weights beyond the observed range stay diagnostic.
    """
    rate = fallback_rate(fallback_cm_per_mb)
    n = len(assessment.samples)
    sharing = assessment.sharing
    status = dict(unavailable=n)
    extent = reach = shared = 0
    if sharing is not None:
        status = {key: int(np.count_nonzero(sharing.status == key))
                  for key in ("none_detected", "resolved_within", "unresolved")}
        extent = int(sharing.range_bp.max(initial=0))
        shared = int(sharing.range_bp.min(initial=extent))
        reach = int(sharing.reach_bp.max(initial=0))
    gap = shared + 1 if shared else 0
    bp = assessment.positions_bp[assessment.kept]
    ref, het, alt = assessment.frequencies.T
    observed = assessment.observed_samples >= 2
    common = np.minimum(ref, alt) + .5 * het >= _MINOR
    eligible = np.flatnonzero(observed & common)
    spaced = _space(eligible, bp, gap)
    distance, uncovered = assessment.intervals_morgans, assessment.fallback_bp
    selected = _budget(spaced, distance, uncovered, rate)
    chosen = bp[selected]
    report = dict(retained=len(bp), observed=int(observed.sum()), common=int(common.sum()),
                  eligible=len(eligible), spaced=len(spaced), selected=len(selected),
                  sharing_status=status, range_bp=extent, reach_bp=reach, spacing_bp=gap,
                  minimum_gap_bp=int(np.diff(chosen).min()) if len(chosen) > 1 else None)
    return FamilySites(selected, chosen, alt[selected] + .5 * het[selected],
                       _gaps(distance, selected), _gaps(uncovered, selected), report)
