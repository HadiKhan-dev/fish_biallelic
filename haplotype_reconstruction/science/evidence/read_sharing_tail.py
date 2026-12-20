"""Conservative added sample-QC weights in the fitted read-sharing range's first omitted octave."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
from numba import get_num_threads, prange
from scipy.special import ndtri

from ...core.kernels import bounded_team, kernel, sample_team
from ..shared.symmetry import ceil_snap, split_symmetric_distances, symmetric_stride
from .parameters import (
    READ_SHARING_TAIL_ALPHA as _ALPHA,
    READ_SHARING_TAIL_ANCHOR_TARGET as _ANCHOR_TARGET,
    READ_SHARING_TAIL_BLOCK_BP as _BLOCK_BP,
    UPPER_Z as _UPPER_Z,
)
from .read_sharing import ReadSharing, _band


def _partner_intervals(positions, anchors, edges, selected):
    """Two directional slabs per anchor and bin, excluding pairs at distance zero."""
    at = positions[anchors]
    intervals = np.empty((len(selected), 2 * len(at), 2), dtype=np.int64)
    for i, b in enumerate(selected):
        low, high = max(1, int(edges[b])), int(edges[b + 1])
        intervals[i, :len(at), 0] = positions.searchsorted(at - high, side="right")
        intervals[i, :len(at), 1] = positions.searchsorted(at - low, side="right")
        intervals[i, len(at):, 0] = positions.searchsorted(at + low)
        intervals[i, len(at):, 1] = positions.searchsorted(at + high)
    return intervals


# Coarse prefix-sum stride (64x smaller than float64[L+1] per lane) and total cross-lane budget (AUDIT-05:158).
_PREFIX_TILE = 64
_PREFIX_BUDGET_BYTES = 128 << 20


@kernel(overloads="i64, i64, f64, f64[1], f64[1]", cache=True, inline="always")
def _slab_moments(start, stop, a, prefix, prefix2):
    n = stop - start
    p = prefix[stop] - prefix[start]
    q = prefix2[stop] - prefix2[start]
    return n * a * a + q - 2 * a * p, n * a + p


@kernel(overloads="i64[2]|i32[2], i64*3, f64[1]*2", cache=True, inline="always")
def _tiled_range_sum(depth, r, start, stop, tpref, tpref2):
    """Exact (sum d, sum d^2) over ``depth[r, start:stop]`` using coarse tile prefix sums (stride ``_PREFIX_TILE``)."""
    t0 = (start + _PREFIX_TILE - 1) // _PREFIX_TILE
    t1 = stop // _PREFIX_TILE
    p = 0.0
    q2 = 0.0
    if t0 >= t1:
        for j in range(start, stop):
            d = float(depth[r, j])
            p += d
            q2 += d * d
        return p, q2
    left_end = t0 * _PREFIX_TILE
    for j in range(start, left_end):
        d = float(depth[r, j])
        p += d
        q2 += d * d
    p += tpref[t1] - tpref[t0]
    q2 += tpref2[t1] - tpref2[t0]
    for j in range(t1 * _PREFIX_TILE, stop):
        d = float(depth[r, j])
        p += d
        q2 += d * d
    return p, q2


@kernel(
    overloads="i64[2]|i32[2], i64[1], i64[3], i64[1], i64[1], i64, f64[3], f64[4], f64[1]",
    cache=True, parallel=True, nogil=True,
)
def _paired_moments(depth, anchors, intervals, blocks, cuts, pair_count, rows, omitted, bounds):
    """Full directed moments by sample and deleted moments by lane and physical block.

    A block deletion removes each pair with either endpoint in the block once. For a slab of partners, the
    two partial blocks use tiled prefixes, while complete intervening blocks use range additions of (1, a, a²).
    The anchor's block cannot be an intervening block in a strictly one-sided slab.
    """
    lanes = omitted.shape[0]
    n_rows, n_sites = depth.shape
    n_blocks = len(cuts) - 1
    n_anchors = len(anchors)
    n_tiles = (n_sites + _PREFIX_TILE - 1) // _PREFIX_TILE
    for lane in prange(lanes):
        first = lane * n_rows // lanes
        last = (lane + 1) * n_rows // lanes
        tpref = np.zeros(n_tiles + 1)
        tpref2 = np.zeros(n_tiles + 1)
        change = np.empty((n_blocks + 1, 3))
        for r in range(first, last):
            highest = 1.0
            acc = 0.0
            acc2 = 0.0
            for t in range(n_tiles):
                j0 = t * _PREFIX_TILE
                j1 = j0 + _PREFIX_TILE
                if j1 > n_sites:
                    j1 = n_sites
                for j in range(j0, j1):
                    d = float(depth[r, j])
                    acc += d
                    acc2 += d * d
                    highest = max(highest, d)
                tpref[t + 1] = acc
                tpref2[t + 1] = acc2
            # Bound integer magnitudes in float64, including the expansion of (a - d)**2 before cancellation.
            bounds[r] = max(n_sites, 4.0 * pair_count) * highest * highest
            for b in range(intervals.shape[0]):
                change.fill(0.0)
                for q in range(2 * n_anchors):
                    start, stop = intervals[b, q]
                    if stop <= start:
                        continue
                    anchor = anchors[q % n_anchors]
                    a = float(depth[r, anchor])
                    own, left, right = blocks[anchor], blocks[start], blocks[stop - 1]
                    n = stop - start
                    p, q2 = _tiled_range_sum(depth, r, start, stop, tpref, tpref2)
                    square, exposure = n * a * a + q2 - 2 * a * p, n * a + p
                    rows[r, b, 0] += square
                    rows[r, b, 1] += exposure
                    omitted[lane, b, own, 0] += square
                    omitted[lane, b, own, 1] += exposure
                    if left != own:
                        end_l = min(stop, cuts[left + 1])
                        nl = end_l - start
                        pl, ql = _tiled_range_sum(depth, r, start, end_l, tpref, tpref2)
                        omitted[lane, b, left, 0] += nl * a * a + ql - 2 * a * pl
                        omitted[lane, b, left, 1] += nl * a + pl
                    if right != left and right != own:
                        beg_r = cuts[right]
                        nr = stop - beg_r
                        pr, qr = _tiled_range_sum(depth, r, beg_r, stop, tpref, tpref2)
                        omitted[lane, b, right, 0] += nr * a * a + qr - 2 * a * pr
                        omitted[lane, b, right, 1] += nr * a + pr
                    if left + 1 < right:
                        change[left + 1, 0] += 1
                        change[right, 0] -= 1
                        change[left + 1, 1] += a
                        change[right, 1] -= a
                        change[left + 1, 2] += a * a
                        change[right, 2] -= a * a
                number, total, squared = 0.0, 0.0, 0.0
                for j in range(n_blocks):
                    number += change[j, 0]
                    total += change[j, 1]
                    squared += change[j, 2]
                    if number > 0:
                        start, stop = cuts[j], cuts[j + 1]
                        sites = stop - start
                        p, q2 = _tiled_range_sum(depth, r, start, stop, tpref, tpref2)
                        omitted[lane, b, j, 0] += sites * squared + number * q2 - 2 * total * p
                        omitted[lane, b, j, 1] += sites * total + number * p


def _statistics(depth, anchors, intervals, blocks, cuts):
    n_rows, n_sites = depth.shape
    n_bins = len(intervals)
    pair_count = int((intervals[:, :, 1] - intervals[:, :, 0]).sum())
    lanes = sample_team(n_rows, get_num_threads(), n_sites)
    n_tiles = (n_sites + _PREFIX_TILE - 1) // _PREFIX_TILE
    lanes = min(lanes, max(1, _PREFIX_BUDGET_BYTES // max(1, 16 * (n_tiles + 1))))
    rows = np.zeros((n_rows, n_bins, 2))
    omitted = np.zeros((lanes, n_bins, len(cuts) - 1, 2))
    bounds = np.empty(n_rows)
    with bounded_team(lanes):
        _paired_moments(depth, anchors, intervals, blocks, cuts, pair_count, rows, omitted, bounds)
    if bounds.sum() >= 2**53:
        # Depths outside exact-integer support of the prefix expansion leave the fitted working curve in force.
        return None
    return rows, omitted.sum(axis=0).transpose(1, 0, 2)


def _values(moments):
    square, exposure = moments[..., 0], moments[..., 1]
    return np.divide(exposure - square, exposure, out=np.full_like(exposure, np.nan), where=exposure > 0)


# Smooth dispersion ramp width below F = 1.0 (dimensionless dispersion units): full weight at F >= 1.0,
# C^1 smoothstep attenuation to 0 at F <= 1.0 - _SUB_POISSON_RAMP with exact (1 - F) bias subtraction.
_SUB_POISSON_RAMP = 0.05


def _lower_weight(total, rows, blocks, z, sub_bias=0.0):
    if np.count_nonzero(rows[:, 1]) < 2 or np.count_nonzero(blocks[:, 1]) < 2:
        return 0.0
    deleted_rows, deleted_blocks = _values(total - rows), _values(total - blocks)
    point = _values(total)
    if not (np.isfinite(point) and np.isfinite(deleted_rows).all() and np.isfinite(deleted_blocks).all()):
        return 0.0
    sample_se = np.sqrt(len(rows) - 1) * np.std(deleted_rows)
    block_se = np.sqrt(len(blocks) - 1) * np.std(deleted_blocks)
    return max(0.0, float(point - sub_bias - z * (sample_se + block_se)))


def apply_tail(sharing: ReadSharing, depth: np.ndarray, positions: np.ndarray) -> ReadSharing:
    """Add working weights on the final evidence axis, preserving the fitted range and signed estimates."""
    if sharing.status != "resolved_within" or sharing.range_bp <= 0:
        return sharing
    # The moment identity 1 - E[(a - d)^2] / E[a + d] = (1 - F) + phi is a conservative lower bound on phi under
    # assumption (F): F >= 1 (Poisson or overdispersed). Below F = 1, subtract the sub-Poisson bias (1 - F) and
    # smoothly C^1-ramp the tail weight to 0 across [1 - _SUB_POISSON_RAMP, 1] rather than toggling discontinuously
    # at F == 1.0.
    bias_pooled = max(0.0, 1.0 - float(sharing.dispersion))
    if math.isfinite(sharing.poisson_dispersion_se):
        upper_pois = float(sharing.poisson_dispersion) + _UPPER_Z * float(sharing.poisson_dispersion_se)
        bias_pois = max(0.0, 1.0 - upper_pois)
    else:
        bias_pois = 0.0
    sub_bias = max(bias_pooled, bias_pois)
    if sub_bias >= _SUB_POISSON_RAMP:
        return sharing
    s_disp = 1.0 - sub_bias / _SUB_POISSON_RAMP
    disp_weight = s_disp * s_disp * (3.0 - 2.0 * s_disp)
    edges = sharing.edges
    stop = int(edges.searchsorted(sharing.range_bp))
    if stop >= len(edges) - 1:
        return sharing
    selected = np.flatnonzero(_band(stop, edges[:-1], edges[1:], sharing.pairs > 0))
    if not len(selected) or len(positions) < 2:
        return sharing
    span = float(positions[-1] - positions[0])
    if span < float(_BLOCK_BP):
        return sharing
    n_int = max(2, ceil_snap(span / float(_BLOCK_BP)))
    d_left = (positions - positions[0]).astype(np.float64)
    d_right = (positions[-1] - positions).astype(np.float64)
    spans = split_symmetric_distances(0, len(positions), d_left, d_right, span, n_int, max(1.0, span))
    if len(spans) < 2:
        return sharing
    cuts = np.empty(len(spans) + 1, dtype=np.int64)
    blocks = np.empty(len(positions), dtype=np.int64)
    for idx, (s, e) in enumerate(spans):
        cuts[idx] = s
        blocks[s:e] = idx
    cuts[-1] = len(positions)
    anchors = symmetric_stride(np.arange(len(positions), dtype=np.int64), _ANCHOR_TARGET)
    intervals = _partner_intervals(positions, anchors, edges, selected)
    stats = _statistics(depth, anchors, intervals, blocks, cuts)
    if stats is None:
        return sharing
    rows, blocks = stats
    total = rows.sum(axis=0)
    z = ndtri(1.0 - _ALPHA / len(selected))
    applied = np.zeros(len(edges) - 1)
    for i, b in enumerate(selected):
        applied[b] = disp_weight * _lower_weight(total[i], rows[:, i], blocks[:, i], z, sub_bias=sub_bias)
    if not applied.any():
        return sharing
    added_mass = float((sharing.pairs @ applied) * (2.0 / sharing.sites))
    return replace(sharing, applied_tail=applied, neighbour_weight=sharing.neighbour_weight + added_mass)
