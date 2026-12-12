"""Genetic-map and observable-information discovery block partitioning (H2) and Option 4B HMM bin/chunk layouts (H3).

Owns:
- ``site_information``: exact bitwise 0/1-swap-invariant empirical genotype mutual information
  per active sample (nats) computed strictly from founder-view genotype likelihoods and cohort
  genotype frequencies (zero sample metadata, exact 0 on monomorphs, fixed-het paralogs and
  unobserved/uniform-GL sites).
- ``partition_blocks``: deterministic two-tier desert-guarded, gap-aware, tail-balanced Morgan
  and information partitioning of contig sites into complete non-overlapping ``[start, stop)``
  spans covering ``[0, L)``.
- ``hmm_bin_layout``, ``chunk_layout``, ``edge_penalties``: decoupled Option 4B Morgan HMM bins
  (``Delta M <= max_bin_morgans``) with exact per-edge copying-process switch penalties and
  execution-only ``<= 8``-site ``uint8`` chunks.

Must not: read storage, schedule tasks, consult environment variables or clocks, or log.
"""

from __future__ import annotations

import numpy as np

from ..shared.copying import reset_probability, switch_cost
from ..shared.information import _INFO_ZERO_SNAP, site_information
from ..shared.parameters import COPYING_RATE, PATH_DIVISOR
from .parameters import BlockPartitionParameters

# Sub-1e-12 ULP snap prevents 1-ULP boundary flips under 0/1 swap or symmetric coordinates.
_BOUNDARY_ULP_SNAP = 1e-12

__all__ = [
    "site_information",
    "partition_blocks",
    "hmm_bin_layout",
    "chunk_layout",
    "edge_penalties",
]


def partition_blocks(
    positions: np.ndarray,
    genetic_map,
    site_info: np.ndarray,
    discovery_mask: np.ndarray,
    params: BlockPartitionParameters | None = None,
) -> np.ndarray:
    """int64[B, 2]: complete non-overlapping ``[start, stop)`` discovery-block spans covering ``[0, L)``.

    Implements the Wave 0A verified two-tier desert-guarded, gap-aware Morgan and information
    partitioner:
    1. Pre-splits at hard deserts (``> hard_desert_morgans`` = 5.0 cM), absorbing any
       ``< min_sites`` orphan run into whichever adjacent segment has the narrower bounding gap.
    2. Inside each hard-desert-free segment, accumulates sites greedily with:
       - structural floor ``min_sites`` (4) and execution coldspot cap ``max_sites`` (800),
       - non-discovery desert safeguard (``max_total_site_factor * max_sites`` once ``I >= I_min``),
       - soft desert break (``> soft_desert_morgans`` = 2.0 cM) gated by
         ``cum_info >= soft_desert_info_fraction * min_information_nats``,
       - gap-aware closure (close before crossing ``target_morgans`` once ``cum_info >= I_min``),
       - under-powered tail balancing (merge or equal-information rebalance split, never crossing
         a soft desert).
    3. Maps discovery boundaries back to ``[0, L)`` assigning intervening non-discovery sites by
       genetic midpoint with sub-``1e-12`` ULP snapping.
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
    if n_disc == 0 or n_disc <= m_min:
        return np.array([[0, l_all]], dtype=np.int64)

    if hasattr(genetic_map, "cumulative_morgans"):
        m_all = np.asarray(genetic_map.cumulative_morgans(pos), dtype=np.float64)
    else:
        m_all = np.asarray(genetic_map, dtype=np.float64)
    info_all = np.asarray(site_info, dtype=np.float64)

    m = np.ascontiguousarray(m_all[disc_idx], dtype=np.float64)
    info = np.where(info_all[disc_idx] < _INFO_ZERO_SNAP, 0.0, info_all[disc_idx]).astype(np.float64, copy=False)

    l_target = float(cfg.target_morgans)
    i_min = float(cfg.min_information_nats)
    d_hard = float(cfg.hard_desert_morgans)
    d_soft = float(cfg.soft_desert_morgans)
    soft_info_gate = float(cfg.soft_desert_info_fraction) * i_min
    tail_factor = float(cfg.tail_merge_span_factor)
    max_total_span = int(cfg.max_total_site_factor) * m_max

    span_scale = max(1.0, float(m[-1] - m[0]))
    eps_m = _BOUNDARY_ULP_SNAP * span_scale
    eps_i = _BOUNDARY_ULP_SNAP

    # Step 1: Pre-split at hard deserts (> hard_desert_morgans) and absorb < min_sites orphans
    # into whichever adjacent segment has the narrower bounding gap.
    if d_hard > 0.0 and n_disc > 1:
        gaps = np.diff(m)
        hard_cuts = list(np.flatnonzero(gaps > d_hard + eps_m) + 1)
    else:
        hard_cuts = []
    seg_bounds = [0] + hard_cuts + [n_disc]
    segs: list[tuple[int, int]] = [(int(seg_bounds[i]), int(seg_bounds[i + 1])) for i in range(len(seg_bounds) - 1)]

    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, (s0, s1) in enumerate(segs):
            if (s1 - s0) < m_min:
                left_gap = float(m[s0] - m[segs[i - 1][1] - 1]) if i > 0 else float("inf")
                right_gap = float(m[segs[i + 1][0]] - m[s1 - 1]) if i + 1 < len(segs) else float("inf")
                if i > 0 and (i + 1 >= len(segs) or left_gap <= right_gap + eps_m):
                    segs[i - 1] = (segs[i - 1][0], s1)
                    segs.pop(i)
                else:
                    segs[i + 1] = (s0, segs[i + 1][1])
                    segs.pop(i)
                changed = True
                break

    # Step 2: Inside each hard-desert-free segment, greedy gap-aware accumulation + tail balancing.
    all_blocks: list[list[int]] = []
    for seg_lo, seg_hi in segs:
        seg_blocks: list[list[int]] = []
        a = seg_lo
        while a < seg_hi:
            rem = seg_hi - a
            if rem <= m_min:
                seg_blocks.append([a, seg_hi])
                break
            j = a + m_min - 1
            cum_info = float(np.sum(info[a : j + 1]))
            while j + 1 < seg_hi:
                count = (j - a) + 1
                if count >= m_max:
                    break
                orphan_tail = (seg_hi - (j + 1)) < m_min
                if cum_info >= i_min - eps_i and (int(disc_idx[j + 1]) - int(disc_idx[a])) > max_total_span:
                    break
                next_gap = float(m[j + 1] - m[j])
                if d_soft > 0.0 and next_gap > d_soft + eps_m:
                    if cum_info >= soft_info_gate - eps_i and not orphan_tail:
                        break
                next_span = float(m[j + 1] - m[a])
                cur_span = float(m[j] - m[a])
                if cum_info >= i_min - eps_i and (next_span > l_target + eps_m or cur_span >= l_target - eps_m):
                    if not (orphan_tail and d_soft > 0.0 and next_gap > d_soft + eps_m):
                        break
                j += 1
                cum_info += float(info[j])
            seg_blocks.append([a, j + 1])
            a = j + 1

        # Tail balancing within this segment (never merging a >= m_min tail across a soft desert;
        # a < m_min structural orphan absorbed in Step 1 always merges into its adjacent block).
        if len(seg_blocks) >= 2:
            prev_a, prev_b = seg_blocks[-2]
            last_a, last_b = seg_blocks[-1]
            last_count = last_b - last_a
            last_info = float(np.sum(info[last_a:last_b]))
            last_span = float(m[last_b - 1] - m[last_a])
            gap_between = float(m[last_a] - m[prev_b - 1])
            soft_desert_between = d_soft > 0.0 and gap_between > d_soft + eps_m
            underpowered = (
                last_info < i_min - eps_i
                or last_count < m_min
                or (l_target > 0.0 and last_span < 0.5 * l_target - eps_m)
            )
            if (last_count < m_min) or (underpowered and not soft_desert_between):
                comb_count = last_b - prev_a
                comb_span = float(m[last_b - 1] - m[prev_a])
                comb_info = float(np.sum(info[prev_a:last_b]))
                if comb_count <= m_max and (
                    last_count < m_min
                    or comb_span <= tail_factor * l_target + eps_m
                    or comb_info <= tail_factor * i_min + eps_i
                ):
                    seg_blocks[-2] = [prev_a, last_b]
                    seg_blocks.pop()
                else:
                    lo = max(prev_a + m_min, last_b - m_max)
                    hi = min(last_b - m_min, prev_a + m_max)
                    if lo <= hi:
                        prefix = np.cumsum(info[prev_a:last_b])
                        half = 0.5 * comb_info
                        center = 0.5 * (prev_a + last_b)
                        best_mid = lo
                        best_err = float("inf")
                        best_dist = float("inf")
                        for mid in range(lo, hi + 1):
                            left_info = float(prefix[mid - prev_a - 1])
                            err = abs(left_info - half)
                            dist = abs(mid - center)
                            if err < best_err - eps_i or (abs(err - best_err) <= eps_i and dist < best_dist - eps_i):
                                best_err = err
                                best_dist = dist
                                best_mid = mid
                        seg_blocks[-2] = [prev_a, best_mid]
                        seg_blocks[-1] = [best_mid, last_b]

        all_blocks.extend(seg_blocks)

    # Step 3: Map discovery boundaries back to complete [0, l_all) spans via genetic midpoint.
    n_b = len(all_blocks)
    spans = np.empty((n_b, 2), dtype=np.int64)
    spans[0, 0] = 0
    spans[n_b - 1, 1] = l_all
    for idx in range(n_b - 1):
        j_l = int(disc_idx[all_blocks[idx][1] - 1])
        j_r = int(disc_idx[all_blocks[idx + 1][0]])
        if j_r == j_l + 1:
            cut = j_r
        else:
            m_mid = 0.5 * (float(m_all[j_l]) + float(m_all[j_r]))
            cut = j_r
            for k in range(j_l + 1, j_r):
                if float(m_all[k]) > m_mid + eps_m:
                    cut = k
                    break
        spans[idx, 1] = cut
        spans[idx + 1, 0] = cut
    return spans


def hmm_bin_layout(morgans: np.ndarray, max_bin_morgans: float = 0.00025) -> tuple[np.ndarray, np.ndarray]:
    """Option 4B scientific HMM bin layout: greedy sequential Morgan bins with ``Delta M <= max_bin_morgans``.

    Empty bins are omitted; every site belongs to exactly one contiguous bin ``[bin_starts[b], bin_stops[b])``.
    Returns read-only ``(bin_starts int64[B], bin_stops int64[B])``.
    """
    m = np.asarray(morgans, dtype=np.float64)
    n = int(len(m))
    if n == 0:
        empty = np.zeros(0, dtype=np.int64)
        empty.setflags(write=False)
        return empty, empty
    limit = max(0.0, float(max_bin_morgans))
    eps = 1e-11 * max(1.0, float(m[-1] - m[0]), abs(float(m[0])), abs(float(m[-1])))
    starts: list[int] = []
    stops: list[int] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and (float(m[j + 1]) - float(m[i])) <= limit + eps:
            j += 1
        starts.append(i)
        stops.append(j + 1)
        i = j + 1
    out_s = np.ascontiguousarray(starts, dtype=np.int64)
    out_e = np.ascontiguousarray(stops, dtype=np.int64)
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
