"""Genetic-map and observable-information discovery block partitioning (H2) and Option 4B HMM bin/chunk layouts (H3).

Owns:
- ``site_information``: exact bitwise 0/1-swap-invariant empirical genotype mutual information
  per active sample (nats) computed strictly from founder-view genotype likelihoods and cohort
  genotype frequencies (zero sample metadata, exact 0 on monomorphs, fixed-het paralogs and
  unobserved/uniform-GL sites).
- ``partition_blocks``: deterministic two-tier desert-guarded, gap-aware, tail-balanced Morgan
  and information partitioning of contig sites into complete non-overlapping ``[start, stop)``
  spans covering ``[0, L)``, by mirror-symmetric additive dynamic programming.
- ``hmm_bin_layout``, ``chunk_layout``, ``edge_penalties``: decoupled Option 4B Morgan HMM bins
  (``Delta M <= max_bin_morgans``) with exact per-edge copying-process switch penalties and
  execution-only ``<= 8``-site ``uint8`` chunks.

Must not: read storage, schedule tasks, consult environment variables or clocks, or log.
"""

from __future__ import annotations

import numpy as np

from ...core.kernels import kernel
from ..shared.copying import reset_probability, switch_cost
from ..shared.information import _INFO_ZERO_SNAP, site_information
from ..shared.parameters import COPYING_RATE, PATH_DIVISOR
from ..shared.symmetry import symmetric_morgan_bins
from .parameters import BlockPartitionParameters

# Sub-1e-12 ULP snap prevents 1-ULP boundary flips under 0/1 swap or symmetric coordinates.
_BOUNDARY_ULP_SNAP = 1e-12
# Coordinate ULP snap matching science.shared.symmetry for reversed Morgan coordinate differences.
_COORD_ULP_SNAP = 1e-11

# For pitch u in target units the per-length cost 1/u + 4u/(1+u)
# is minimized at 1. A half inter-site gap on each side counts toward
# pitch so the optimum does not depend on a particular marker density.
_DP_MORGAN_ALPHA = 4.0
_DP_SOFT_DESERT_WEIGHT = 16.0
_DP_HARD_DESERT_WEIGHT = 40.0
_DP_MIN_SITES_WEIGHT = 1.0e6
_DP_BALANCE_WEIGHT = 0.01

__all__ = [
    "site_information",
    "partition_blocks",
    "hmm_bin_layout",
    "chunk_layout",
    "edge_penalties",
]


@kernel(
    overloads="i64*2, i64, f64[1]*6, i64[1], i64*3, f64*3",
    cache=True,
    inline="always",
    nogil=True,
)
def _dp_block_cost(
    a,
    b,
    n_seg,
    m,
    m_rev,
    pref_info,
    pref_info_rev,
    pref_gap,
    pref_gap_rev,
    disc_idx,
    m_min,
    m_max,
    max_total_span,
    l_target,
    i_min,
    w_min,
):
    """Exact mirror-symmetric smooth block cost C(a, b) for discovery span [a, b) (D04-01/08/09/35)."""
    cnt = b - a
    if cnt <= 1:
        gap_b = 0.0
        idx_span = 0
    else:
        gap_b = 0.5 * ((pref_gap[b - 1] - pref_gap[a]) + (pref_gap_rev[n_seg - 1 - a] - pref_gap_rev[n_seg - b]))
        if gap_b < 0.0:
            gap_b = 0.0
        idx_span = int(disc_idx[b - 1] - disc_idx[a])
    info_b = 0.5 * ((pref_info[b] - pref_info[a]) + (pref_info_rev[n_seg - a] - pref_info_rev[n_seg - b]))
    if info_b < 0.0:
        info_b = 0.0

    span_m = 0.5 * ((m[b] - m[a]) + (m_rev[n_seg - a] - m_rev[n_seg - b]))
    cost = 1.0 + gap_b
    if l_target > 0.0 and span_m > 0.0:
        u_m = span_m / l_target
        cost += _DP_MORGAN_ALPHA * (u_m * u_m) / (1.0 + u_m)
    if i_min > 0.0 and info_b < i_min:
        # Each missing nat costs one unit plus a surcharge proportional
        # to the fraction missing. A sufficiently large desert can still
        # justify a below-target block. The information target is soft.
        deficit = i_min - info_b
        cost += deficit * (1.0 + deficit / i_min)
    if cnt < m_min:
        cost += w_min * float(m_min - cnt)
    r_cnt = float(cnt) / float(m_max)
    r_idx = float(idx_span) / float(max_total_span) if max_total_span > 0 else 0.0
    cost += _DP_BALANCE_WEIGHT * (r_cnt * r_cnt + r_idx * r_idx)
    return cost


@kernel(overloads="f64[1]*6, i64[1], i64*3, f64*3, b", cache=True, nogil=True)
def _optimal_cuts(
    m, m_rev, pref_info, pref_info_rev, pref_gap, pref_gap_rev, disc_idx,
    m_min, m_max, max_total_span, l_target, i_min, w_min, symmetric,
):
    """Trace one coherent optimum in the canonical orientation.

    Each prefix has a single predecessor. A symmetric input admits no
    preferred orientation. In that case optimize a prefix, its reflection
    and an optional central block jointly. This handles even and odd cores
    without replacing an optimum by an unrelated three-way split.
    """
    n = len(disc_idx)
    end = n // 2 if symmetric else n
    best = np.full(end + 1, np.inf)
    previous = np.zeros(end + 1, np.int64)
    best[0] = 0.0
    slope = _DP_MORGAN_ALPHA / l_target if l_target > 0.0 else 0.0
    relax = _DP_MORGAN_ALPHA if l_target > 0.0 else 0.0
    eps = 1e-9 * (1.0 + pref_gap[n - 1] + slope * m[n])
    bound = np.empty(end + 1)
    bound[0] = 0.0
    # One prefix depends on the preceding prefixes. At most m_max
    # candidates per site, with the same recurrence in both directions.
    for j in range(1, end + 1):
        rhs = 1.0 + pref_gap[j - 1] + slope * m[j] - relax
        for i in range(j - 1, max(0, j - m_max) - 1, -1):
            if disc_idx[j - 1] - disc_idx[i] > max_total_span:
                break
            # u²/(1+u) >= u-1. The prefix minimum bounds all earlier cuts.
            if rhs + bound[i] > best[j] + eps:
                break
            value = best[i] + _dp_block_cost(
                i, j, n, m, m_rev, pref_info, pref_info_rev, pref_gap, pref_gap_rev, disc_idx,
                m_min, m_max, max_total_span, l_target, i_min, w_min,
            )
            # Equivalent pitches can differ by a handful of map-subtraction
            # ulps. Keep the first predecessor on such local ties.
            if value < best[j] - _BOUNDARY_ULP_SNAP:
                best[j] = value
                previous[j] = i
        if j < end:
            bound[j] = min(bound[j - 1], best[j] - pref_gap[j] - slope * m[j])

    cut = end
    if symmetric:
        optimum = np.inf
        for i in range(end, max(-1, (n - m_max - 1) // 2), -1):
            j = n - i
            if j > i and disc_idx[j - 1] - disc_idx[i] > max_total_span:
                break
            value = 2.0 * best[i]
            if j > i:
                value += _dp_block_cost(
                    i, j, n, m, m_rev, pref_info, pref_info_rev, pref_gap, pref_gap_rev, disc_idx,
                    m_min, m_max, max_total_span, l_target, i_min, w_min,
                )
            if value < optimum - _BOUNDARY_ULP_SNAP:
                optimum, cut = value, i

    # Backtrack tight edges only, including the single central cut once.
    cuts = np.empty(n, np.int64)
    size = 0
    if not symmetric:
        cut = previous[cut]
    while cut > 0:
        cuts[size] = cut
        cut = previous[cut]
        size += 1
    if symmetric:
        mid = size
        for i in range(mid):
            if cuts[i] * 2 != n:
                cuts[size] = n - cuts[i]
                size += 1
        cuts[:mid] = cuts[:mid][::-1].copy()
    else:
        cuts[:size] = cuts[:size][::-1].copy()
    return cuts[:size]


def _orientation(indices, positions, gaps, information):
    """Compare forward and reflected inputs using gap sequences, never chromosome labels."""
    for values in (np.diff(indices), np.diff(positions), gaps, information):
        if len(values) < 2:
            continue
        if values.dtype.kind == "f":
            scale = float(np.sum(np.abs(values)))
            different = np.flatnonzero(np.abs(values - values[::-1]) > 64.0 * np.finfo(float).eps * scale)
        else:
            different = np.flatnonzero(values != values[::-1])
        if len(different):
            i = int(different[0])
            return 1 if values[i] < values[-1 - i] else -1
    return 0


def partition_blocks(
    positions: np.ndarray,
    genetic_map,
    site_info: np.ndarray,
    discovery_mask: np.ndarray,
    params: BlockPartitionParameters | None = None,
) -> np.ndarray:
    """int64[B, 2]: complete non-overlapping ``[start, stop)`` discovery-block spans covering ``[0, L)``.

    Minimize a continuous cost for the midpoint-to-midpoint genetic span, information
    deficit and internal gaps. The span and information targets can compete. Use a
    dominating penalty for undersized blocks whenever structural caps allow it.
    A segment indistinguishable from its reflection gets the best symmetric partition.
    With M = max_sites the time bound is O(L M) and the storage bound is O(L).
    """
    cfg = BlockPartitionParameters() if params is None else params
    pos = np.asarray(positions, dtype=np.int64)
    l_all = int(len(pos))
    if l_all == 0:
        return np.empty((0, 2), dtype=np.int64)

    disc = np.asarray(discovery_mask, dtype=np.bool_)
    disc_idx = np.flatnonzero(disc)
    n_disc = int(len(disc_idx))
    m_min = max(1, int(cfg.min_sites))
    m_max = max(m_min, int(cfg.max_sites))
    total_factor = int(cfg.max_total_site_factor)
    max_total_span = total_factor * m_max if total_factor > 0 else l_all
    if n_disc <= 1 or (n_disc <= m_min and (int(disc_idx[-1]) - int(disc_idx[0])) <= max_total_span):
        return np.array([[0, l_all]], dtype=np.int64)

    if hasattr(genetic_map, "cumulative_morgans"):
        m_all = np.asarray(genetic_map.cumulative_morgans(pos), dtype=np.float64)
    else:
        m_all = np.asarray(genetic_map, dtype=np.float64)
    info_all = np.asarray(site_info, dtype=np.float64)

    m = np.ascontiguousarray(m_all[disc_idx] - m_all[disc_idx[0]], dtype=np.float64)
    m_rev = np.ascontiguousarray(m[-1] - m[::-1], dtype=np.float64)
    # Project both readings onto the same representable grid. A mirrored
    # input has already undergone the subtraction from the far endpoint.
    m = m[-1] - m_rev[::-1]
    info = np.where(info_all[disc_idx] < _INFO_ZERO_SNAP, 0.0, info_all[disc_idx]).astype(np.float64, copy=False)
    pref_info = np.empty(n_disc + 1, dtype=np.float64)
    pref_info[0] = 0.0
    np.cumsum(info, out=pref_info[1:])

    pref_info_rev = np.empty(n_disc + 1, dtype=np.float64)
    pref_info_rev[0] = 0.0
    np.cumsum(info[::-1], out=pref_info_rev[1:])

    l_target = float(cfg.target_morgans)
    i_min = float(cfg.min_information_nats)
    d_hard = float(cfg.hard_desert_morgans)
    d_soft = float(cfg.soft_desert_morgans)

    span_scale = max(1.0, float(m[-1] - m[0]))
    eps_m = _COORD_ULP_SNAP * span_scale
    info_scale = max(1.0, 0.5 * (float(pref_info[n_disc]) + float(pref_info_rev[n_disc])))
    eps_i = _BOUNDARY_ULP_SNAP * info_scale

    def _seg_info(lo: int, hi: int) -> float:
        return 0.5 * (
            float(pref_info[hi] - pref_info[lo]) + float(pref_info_rev[n_disc - lo] - pref_info_rev[n_disc - hi])
        )

    def _seg_span(lo: int, hi: int) -> float:
        if hi - lo <= 1:
            return 0.0
        return 0.5 * (float(m[hi - 1] - m[lo]) + float(m_rev[n_disc - 1 - lo] - m_rev[n_disc - hi]))

    # Smooth C^1 per-gap internal desert penalty array (exact mirror-symmetric gap values).
    gaps_fwd = np.maximum(0.0, np.diff(m))
    gaps_rev = np.maximum(0.0, np.diff(m_rev))
    gaps_sym = 0.5 * (gaps_fwd + gaps_rev[::-1])
    gap_pen = np.zeros(max(0, n_disc - 1), dtype=np.float64)
    if d_soft > 0.0 and len(gaps_sym) > 0:
        u_s = np.maximum(0.0, gaps_sym / d_soft - 0.5)
        gap_pen += _DP_SOFT_DESERT_WEIGHT * (u_s * u_s)
    if d_hard > 0.0 and len(gaps_sym) > 0:
        u_h = np.maximum(0.0, gaps_sym / d_hard - 0.5)
        gap_pen += _DP_HARD_DESERT_WEIGHT * (u_h * u_h)

    # Step 0: Feasibility decomposition across non-discovery deserts > max_total_span.
    nd_cuts = [int(c) for c in (np.flatnonzero(np.diff(disc_idx) > max_total_span) + 1)]
    super_bounds = [0] + nd_cuts + [n_disc]

    all_blocks: list[tuple[int, int]] = []
    for s_idx in range(len(super_bounds) - 1):
        sup_lo = super_bounds[s_idx]
        sup_hi = super_bounds[s_idx + 1]
        n_seg = sup_hi - sup_lo
        if n_seg <= 1:
            all_blocks.append((sup_lo, sup_hi))
            continue
        idx_seg = np.ascontiguousarray(disc_idx[sup_lo:sup_hi], dtype=np.int64)
        info_seg = info[sup_lo:sup_hi]
        gaps = gaps_sym[sup_lo : sup_hi - 1]
        gp_seg = gap_pen[sup_lo : sup_hi - 1]
        direction = _orientation(idx_seg, pos[idx_seg], gaps, info_seg)
        if direction < 0:
            idx_seg = idx_seg[-1] - idx_seg[::-1]
            info_seg = info_seg[::-1]
            gaps = gaps[::-1]
            gp_seg = gp_seg[::-1]
        # Internal boundaries lie halfway between adjacent discovery sites.
        m_seg = np.empty(n_seg + 1, dtype=np.float64)
        m_seg[0] = 0.0
        np.cumsum(gaps, out=m_seg[1:n_seg])
        m_seg[-1] = m_seg[n_seg - 1]
        m_seg[1:n_seg] -= 0.5 * gaps
        m_seg_rev = m_seg[-1] - m_seg[::-1]
        pi_seg = np.empty(n_seg + 1, dtype=np.float64)
        pi_seg[0] = 0.0
        np.cumsum(info_seg, out=pi_seg[1:])
        pi_seg_rev = np.empty(n_seg + 1, dtype=np.float64)
        pi_seg_rev[0] = 0.0
        np.cumsum(info_seg[::-1], out=pi_seg_rev[1:])

        pg_seg = np.empty(n_seg, dtype=np.float64)
        pg_seg[0] = 0.0
        np.cumsum(gp_seg, out=pg_seg[1:])
        pg_seg_rev = np.empty(n_seg, dtype=np.float64)
        pg_seg_rev[0] = 0.0
        np.cumsum(gp_seg[::-1], out=pg_seg_rev[1:])

        # Mirror-symmetric barrier guaranteeing cnt >= m_min whenever any >= m_min partition exists.
        gap_tot = 0.5 * (float(pg_seg[n_seg - 1]) + float(pg_seg_rev[n_seg - 1]))
        m_tot = (
            _DP_MORGAN_ALPHA * 0.5 * (float(m_seg[n_seg]) + float(m_seg_rev[n_seg])) / l_target
            if l_target > 0.0
            else 0.0
        )
        w_min = max(_DP_MIN_SITES_WEIGHT, 10.0 * (gap_tot + m_tot + (2.0 + 2.0 * max(0.0, i_min)) * float(n_seg)))

        cuts_seg = _optimal_cuts(
            m_seg, m_seg_rev, pi_seg, pi_seg_rev, pg_seg, pg_seg_rev,
            idx_seg, m_min, m_max, max_total_span, l_target, i_min, w_min, direction == 0,
        )
        if direction < 0:
            cuts_seg = n_seg - cuts_seg[::-1]
        prev = sup_lo
        for cut in cuts_seg.tolist():
            all_blocks.append((prev, sup_lo + cut))
            prev = sup_lo + cut
        all_blocks.append((prev, sup_hi))

    # Step 4: O(B log N) mapping of discovery boundaries back to complete [0, l_all) spans via
    # mirror-symmetric midpoint.
    n_b = len(all_blocks)
    spans = np.empty((n_b, 2), dtype=np.int64)
    spans[0, 0] = 0
    spans[n_b - 1, 1] = l_all
    info_all_clean = np.where(info_all < _INFO_ZERO_SNAP, 0.0, info_all).astype(np.float64, copy=False)
    for idx in range(n_b - 1):
        left_lo, left_hi = all_blocks[idx]
        right_lo, right_hi = all_blocks[idx + 1]
        j_l = int(disc_idx[left_hi - 1])
        j_r = int(disc_idx[right_lo])
        if j_r == j_l + 1:
            cut = j_r
        else:
            if float(m_all[j_r] - m_all[j_l]) <= eps_m:
                two_p_mid = int(pos[j_l]) + int(pos[j_r])
                p_sub = pos[j_l + 1 : j_r]
                first_ge = j_l + 1 + int(p_sub.searchsorted((two_p_mid + 1) // 2, side="left"))
                first_gt = j_l + 1 + int(p_sub.searchsorted((two_p_mid // 2) + 1, side="left"))
            else:
                m_mid = 0.5 * (float(m_all[j_l]) + float(m_all[j_r]))
                m_sub = m_all[j_l + 1 : j_r]
                first_ge = j_l + 1 + int(m_sub.searchsorted(m_mid - eps_m, side="left"))
                first_gt = j_l + 1 + int(m_sub.searchsorted(m_mid + eps_m, side="right"))
            mid_sum = first_ge + first_gt
            if mid_sum % 2 == 0:
                cut = mid_sum // 2
            else:
                k_mid = mid_sum // 2
                assign_left: bool | None = None
                left_cnt = left_hi - left_lo
                right_cnt = right_hi - right_lo
                if left_cnt != right_cnt:
                    assign_left = left_cnt < right_cnt
                else:
                    left_info = _seg_info(left_lo, left_hi)
                    right_info = _seg_info(right_lo, right_hi)
                    if left_info < right_info - eps_i:
                        assign_left = True
                    elif right_info < left_info - eps_i:
                        assign_left = False
                if assign_left is None:
                    d_l = int(pos[k_mid]) - int(pos[j_l])
                    d_r = int(pos[j_r]) - int(pos[k_mid])
                    if d_l != d_r:
                        assign_left = d_l < d_r
                if assign_left is None:
                    l_mspan = _seg_span(left_lo, left_hi)
                    r_mspan = _seg_span(right_lo, right_hi)
                    if l_mspan < r_mspan - eps_m:
                        assign_left = True
                    elif r_mspan < l_mspan - eps_m:
                        assign_left = False
                if assign_left is None:
                    l_pspan = int(pos[disc_idx[left_hi - 1]]) - int(pos[disc_idx[left_lo]])
                    r_pspan = int(pos[disc_idx[right_hi - 1]]) - int(pos[disc_idx[right_lo]])
                    if l_pspan != r_pspan:
                        assign_left = l_pspan < r_pspan
                if assign_left is None:
                    l_rem = k_mid
                    r_rem = (l_all - 1) - k_mid
                    if l_rem != r_rem:
                        assign_left = l_rem < r_rem
                    else:
                        for t in range(1, l_rem + 1):
                            li = k_mid - t
                            ri = k_mid + t
                            dp_l = int(pos[k_mid]) - int(pos[li])
                            dp_r = int(pos[ri]) - int(pos[k_mid])
                            if dp_l != dp_r:
                                assign_left = dp_l < dp_r
                                break
                            dm_l = float(m_all[k_mid] - m_all[li])
                            dm_r = float(m_all[ri] - m_all[k_mid])
                            if dm_l < dm_r - eps_m:
                                assign_left = True
                                break
                            if dm_r < dm_l - eps_m:
                                assign_left = False
                                break
                            if bool(disc[li]) != bool(disc[ri]):
                                assign_left = bool(disc[li]) < bool(disc[ri])
                                break
                            il = float(info_all_clean[li])
                            ir = float(info_all_clean[ri])
                            if il < ir - eps_i:
                                assign_left = True
                                break
                            if ir < il - eps_i:
                                assign_left = False
                                break
                cut = (mid_sum + 1) // 2 if assign_left else mid_sum // 2
        spans[idx, 1] = cut
        spans[idx + 1, 0] = cut
    return spans


def hmm_bin_layout(morgans: np.ndarray, max_bin_morgans: float = 0.00025) -> tuple[np.ndarray, np.ndarray]:
    """Option 4B scientific HMM bin layout: chromosome-mirror-symmetric Morgan bins with ``Delta M <= max_bin_morgans``.

    Empty bins are omitted; every site belongs to exactly one contiguous bin ``[bin_starts[b], bin_stops[b])``.
    Returns read-only ``(bin_starts int64[B], bin_stops int64[B])``.
    """
    out_s, out_e = symmetric_morgan_bins(np.asarray(morgans, dtype=np.float64), float(max_bin_morgans))
    out_s = np.ascontiguousarray(out_s, dtype=np.int64)
    out_e = np.ascontiguousarray(out_e, dtype=np.int64)
    out_s.setflags(write=False)
    out_e.setflags(write=False)
    return out_s, out_e


def chunk_layout(
    bin_starts: np.ndarray,
    bin_stops: np.ndarray,
    max_chunk_sites: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Option 4B execution-only byte-chunk layout inside each HMM bin (width ``1 <= w_c <= max_chunk_sites <= 8``).

    Returns read-only ``(chunk_starts int64[C], chunk_stops int64[C], bin_chunk_starts int64[B],
    bin_chunk_stops int64[B])``.
    """
    width = min(8, max(1, int(max_chunk_sites)))
    n_bins = int(len(bin_starts))
    c_starts: list[int] = []
    c_stops: list[int] = []
    b_cstart = np.empty(n_bins, dtype=np.int64)
    b_cstop = np.empty(n_bins, dtype=np.int64)
    for b in range(n_bins):
        s, e = int(bin_starts[b]), int(bin_stops[b])
        b_cstart[b] = len(c_starts)
        pos = s
        while pos < e:
            nxt = min(e, pos + width)
            c_starts.append(pos)
            c_stops.append(nxt)
            pos = nxt
        b_cstop[b] = len(c_starts)
    out_cs = np.ascontiguousarray(c_starts, dtype=np.int64)
    out_ce = np.ascontiguousarray(c_stops, dtype=np.int64)
    for arr in (out_cs, out_ce, b_cstart, b_cstop):
        arr.setflags(write=False)
    return out_cs, out_ce, b_cstart, b_cstop


def edge_penalties(
    morgans: np.ndarray,
    bin_starts: np.ndarray,
    bin_stops: np.ndarray,
    k: int,
) -> np.ndarray:
    """float64[max(0, B - 1)]: exact per-edge 1-homologue switch penalty ``PATH_DIVISOR * switch_cost(rho_e, K + 1)``."""
    n_bins = int(len(bin_starts))
    if n_bins <= 1:
        out = np.zeros(0, dtype=np.float64)
        out.setflags(write=False)
        return out
    m = np.asarray(morgans, dtype=np.float64)
    centres = 0.5 * (m[bin_starts] + m[bin_stops - 1])
    gaps = np.maximum(np.diff(centres), 0.0)
    pen = np.empty(n_bins - 1, dtype=np.float64)
    states = int(k) + 1
    for e in range(n_bins - 1):
        rho = reset_probability(float(gaps[e]), COPYING_RATE)
        pen[e] = PATH_DIVISOR * switch_cost(rho, states)
    pen.setflags(write=False)
    return pen
