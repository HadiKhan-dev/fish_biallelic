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

import math

import numpy as np

from ..shared.copying import reset_probability, switch_cost
from ..shared.information import _INFO_ZERO_SNAP, site_information
from ..shared.parameters import COPYING_RATE, PATH_DIVISOR
from ..shared.symmetry import symmetric_morgan_bins
from .parameters import BlockPartitionParameters

# Sub-1e-12 ULP snap prevents 1-ULP boundary flips under 0/1 swap or symmetric coordinates.
_BOUNDARY_ULP_SNAP = 1e-12
# Coordinate ULP snap matching science.shared.symmetry for reversed Morgan coordinate differences.
_COORD_ULP_SNAP = 1e-11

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

    Chromosome-mirror-symmetric two-tier desert-guarded, gap-aware Morgan and information
    partitioner that strictly enforces ``max_total_span = max_total_site_factor * max_sites``:
    1. Splits first at non-discovery deserts ``> max_total_span`` (forbidding any merge across them),
       then pre-splits at hard deserts (``> hard_desert_morgans``) with round-based symmetric
       ``< min_sites`` orphan absorption (minimum bounding gap across orphans; tie-breaking by
       smaller discovery count, then smaller information, merging both sides on an exact mirror tie).
    2. Splits symmetrically at soft deserts (``> soft_desert_morgans``) in descending gap order
       whenever every resulting sub-segment satisfies ``count >= min_sites`` and
       ``info >= soft_desert_info_fraction * min_information_nats``.
    3. Inside each remaining segment, computes a mirror-invariant target block count ``B`` honoring
       ``min_sites``, ``max_sites``, ``min_information_nats``, ``target_morgans``, and
       ``max_total_span``, places ``B - 1`` cuts symmetrically from both ends (bumping even ties to
       odd symmetric splits), and recursively bisects symmetrically if any block still exceeds
       ``max_sites`` or ``max_total_span``.
    4. Maps discovery boundaries back to ``[0, L)`` via symmetric genetic-midpoint run splitting
       (falling back to exact integer physical midpoint on flat 0-cM intervals, and breaking odd
       midpoint runs mirror-antisymmetrically toward the smaller adjacent block).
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

    m = np.ascontiguousarray(m_all[disc_idx], dtype=np.float64)
    info = np.where(info_all[disc_idx] < _INFO_ZERO_SNAP, 0.0, info_all[disc_idx]).astype(np.float64, copy=False)

    l_target = float(cfg.target_morgans)
    i_min = float(cfg.min_information_nats)
    d_hard = float(cfg.hard_desert_morgans)
    d_soft = float(cfg.soft_desert_morgans)
    soft_info_gate = float(cfg.soft_desert_info_fraction) * i_min
    tail_factor = float(cfg.tail_merge_span_factor)

    span_scale = max(1.0, float(m[-1] - m[0]))
    eps_m = _COORD_ULP_SNAP * span_scale
    info_scale = max(1.0, float(math.fsum(info.tolist())))
    eps_i = _BOUNDARY_ULP_SNAP * info_scale

    def _seg_info(lo: int, hi: int) -> float:
        return float(math.fsum(info[lo:hi].tolist()))

    # Step 0: Never allow any merge or block to span across a single non-discovery desert > max_total_span.
    nd_cuts = [int(c) for c in (np.flatnonzero(np.diff(disc_idx) > max_total_span) + 1)]
    super_bounds = [0] + nd_cuts + [n_disc]
    super_segs = [(super_bounds[i], super_bounds[i + 1]) for i in range(len(super_bounds) - 1)]

    # Step 1: Hard-desert pre-split + round-based symmetric orphan absorption inside each super-segment.
    hard_segs: list[tuple[int, int]] = []
    for sup_lo, sup_hi in super_segs:
        if d_hard > 0.0 and (sup_hi - sup_lo) > 1:
            gaps = np.diff(m[sup_lo:sup_hi])
            hard_cuts = [sup_lo + int(c) for c in (np.flatnonzero(gaps > d_hard + eps_m) + 1)]
        else:
            hard_cuts = []
        bounds = [sup_lo] + hard_cuts + [sup_hi]
        segs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

        while len(segs) > 1:
            orphans = [i for i, (s0, s1) in enumerate(segs) if (s1 - s0) < m_min]
            if not orphans:
                break
            orphan_gaps: list[tuple[int, float, float, float]] = []
            global_min_gap = math.inf
            for i in orphans:
                s0, s1 = segs[i]
                left_gap = float(m[s0] - m[segs[i - 1][1] - 1]) if i > 0 else math.inf
                right_gap = float(m[segs[i + 1][0]] - m[s1 - 1]) if i + 1 < len(segs) else math.inf
                min_gap = min(left_gap, right_gap)
                if min_gap < global_min_gap:
                    global_min_gap = min_gap
                orphan_gaps.append((i, left_gap, right_gap, min_gap))
            merge_bounds: set[int] = set()
            for i, left_gap, right_gap, min_gap in orphan_gaps:
                if min_gap > global_min_gap + eps_m:
                    continue
                can_left = (i > 0) and (left_gap <= min_gap + eps_m)
                can_right = (i + 1 < len(segs)) and (right_gap <= min_gap + eps_m)
                if can_left and not can_right:
                    merge_bounds.add(i - 1)
                elif can_right and not can_left:
                    merge_bounds.add(i)
                elif can_left and can_right:
                    cnt_l = segs[i - 1][1] - segs[i - 1][0]
                    cnt_r = segs[i + 1][1] - segs[i + 1][0]
                    if cnt_l < cnt_r:
                        merge_bounds.add(i - 1)
                    elif cnt_r < cnt_l:
                        merge_bounds.add(i)
                    else:
                        info_l = _seg_info(segs[i - 1][0], segs[i - 1][1])
                        info_r = _seg_info(segs[i + 1][0], segs[i + 1][1])
                        if info_l < info_r - eps_i:
                            merge_bounds.add(i - 1)
                        elif info_r < info_l - eps_i:
                            merge_bounds.add(i)
                        else:
                            merge_bounds.add(i - 1)
                            merge_bounds.add(i)
            if not merge_bounds:
                break
            new_segs: list[tuple[int, int]] = []
            cur_lo, cur_hi = segs[0]
            for idx in range(len(segs) - 1):
                if idx in merge_bounds:
                    cur_hi = segs[idx + 1][1]
                else:
                    new_segs.append((cur_lo, cur_hi))
                    cur_lo, cur_hi = segs[idx + 1]
            new_segs.append((cur_lo, cur_hi))
            segs = new_segs
        hard_segs.extend(segs)

    # Step 2: Symmetric soft-desert splitting (descending gap order).
    def _split_soft_deserts(lo: int, hi: int) -> list[tuple[int, int]]:
        if d_soft <= 0.0 or (hi - lo) < 2 * m_min:
            return [(lo, hi)]
        gaps = np.diff(m[lo:hi])
        raw_cuts = [lo + int(j) + 1 for j in np.flatnonzero(gaps > d_soft + eps_m)]
        if not raw_cuts:
            return [(lo, hi)]
        candidates: list[tuple[float, int]] = []
        for c in raw_cuts:
            if (c - lo) >= m_min and (hi - c) >= m_min:
                if _seg_info(lo, c) >= soft_info_gate - eps_i and _seg_info(c, hi) >= soft_info_gate - eps_i:
                    candidates.append((float(m[c] - m[c - 1]), c))
        if not candidates:
            return [(lo, hi)]
        candidates.sort(key=lambda item: (-item[0], item[1]))

        def _valid_cuts(cuts: list[int]) -> bool:
            prev = lo
            for cut in cuts:
                if (cut - prev) < m_min or _seg_info(prev, cut) < soft_info_gate - eps_i:
                    return False
                prev = cut
            return (hi - prev) >= m_min and _seg_info(prev, hi) >= soft_info_gate - eps_i

        pos_idx = 0
        while pos_idx < len(candidates):
            tier_gap = candidates[pos_idx][0]
            end_idx = pos_idx + 1
            while end_idx < len(candidates) and (tier_gap - candidates[end_idx][0]) <= eps_m:
                end_idx += 1
            tier = sorted(c for _, c in candidates[pos_idx:end_idx])
            chosen: list[int] | None = None
            if _valid_cuts(tier):
                chosen = tier
            else:
                r = len(tier)
                for p in range(r // 2):
                    pair = [tier[p], tier[r - 1 - p]]
                    if _valid_cuts(pair):
                        chosen = pair
                        break
                if chosen is None and (r % 2 == 1) and _valid_cuts([tier[r // 2]]):
                    chosen = [tier[r // 2]]
            if chosen is not None:
                out: list[tuple[int, int]] = []
                prev = lo
                for cut in chosen:
                    out.extend(_split_soft_deserts(prev, cut))
                    prev = cut
                out.extend(_split_soft_deserts(prev, hi))
                return out
            pos_idx = end_idx
        return [(lo, hi)]

    soft_segs: list[tuple[int, int]] = []
    for s_lo, s_hi in hard_segs:
        soft_segs.extend(_split_soft_deserts(s_lo, s_hi))

    # Step 3: Within-segment mirror-symmetric partitioning + strict m_max / max_total_span cap enforcement.
    def _greedy_count(lo: int, hi: int, *, reverse: bool) -> int:
        n_loc = hi - lo
        if n_loc <= 1:
            return 1
        if reverse:
            m_loc = m[hi - 1] - m[lo:hi][::-1]
            info_loc = info[lo:hi][::-1]
            idx_loc = disc_idx[hi - 1] - disc_idx[lo:hi][::-1]
        else:
            m_loc = m[lo:hi] - m[lo]
            info_loc = info[lo:hi]
            idx_loc = disc_idx[lo:hi] - disc_idx[lo]
        blocks_loc: list[list[int]] = []
        a = 0
        while a < n_loc:
            if n_loc - a <= 1:
                blocks_loc.append([a, n_loc])
                break
            j = a
            cum_info = float(info_loc[a])
            while j + 1 < n_loc and (j - a + 1) < m_min:
                if int(idx_loc[j + 1] - idx_loc[a]) > max_total_span:
                    break
                j += 1
                cum_info += float(info_loc[j])
            while j + 1 < n_loc:
                count = (j - a) + 1
                if count >= m_max:
                    break
                if int(idx_loc[j + 1] - idx_loc[a]) > max_total_span:
                    break
                next_span = float(m_loc[j + 1] - m_loc[a])
                cur_span = float(m_loc[j] - m_loc[a])
                if cum_info >= i_min - eps_i and (next_span > l_target + eps_m or cur_span >= l_target - eps_m):
                    break
                j += 1
                cum_info += float(info_loc[j])
            blocks_loc.append([a, j + 1])
            a = j + 1
        if len(blocks_loc) >= 2:
            prev_a, _ = blocks_loc[-2]
            last_a, last_b = blocks_loc[-1]
            last_count = last_b - last_a
            last_info = float(math.fsum(info_loc[last_a:last_b].tolist()))
            last_span = float(m_loc[last_b - 1] - m_loc[last_a])
            underpowered = (
                last_info < i_min - eps_i
                or last_count < m_min
                or (l_target > 0.0 and last_span < 0.5 * l_target - eps_m)
            )
            if underpowered:
                comb_count = last_b - prev_a
                comb_all_span = int(idx_loc[last_b - 1] - idx_loc[prev_a])
                comb_span = float(m_loc[last_b - 1] - m_loc[prev_a])
                comb_info = float(math.fsum(info_loc[prev_a:last_b].tolist()))
                if (
                    comb_count <= m_max
                    and comb_all_span <= max_total_span
                    and (
                        last_count < m_min
                        or comb_span <= tail_factor * l_target + eps_m
                        or comb_info <= tail_factor * i_min + eps_i
                    )
                ):
                    blocks_loc[-2] = [prev_a, last_b]
                    blocks_loc.pop()
        return len(blocks_loc)

    def _peel_length(m_loc: np.ndarray, info_loc: np.ndarray, idx_loc: np.ndarray, rem: int) -> int:
        n_loc = len(m_loc)
        min_unit = m_min if n_loc >= rem * m_min else 1
        max_k_sym = max(1, (n_loc - (rem - 2) * min_unit) // 2)
        max_k_all = max(1, int(np.searchsorted(idx_loc, max_total_span, side="right")))
        max_k = max(1, min(m_max, max_k_sym, max_k_all))
        min_k = min(min_unit, max_k)
        tot_span = float(m_loc[-1])
        tot_info = float(math.fsum(info_loc.tolist()))
        tot_all = int(idx_loc[-1])

        if tot_span > l_target + eps_m and tot_all <= max_total_span:
            j = min_k - 1
            cum_info = float(math.fsum(info_loc[: j + 1].tolist()))
            closed_by_morgan = False
            while j + 1 < max_k:
                next_span = float(m_loc[j + 1])
                cur_span = float(m_loc[j])
                if cum_info >= i_min - eps_i and (next_span > l_target + eps_m or cur_span >= l_target - eps_m):
                    closed_by_morgan = True
                    break
                j += 1
                cum_info += float(info_loc[j])
            if closed_by_morgan:
                return j + 1

        # Equal-share peel for coldspots, non-discovery span caps, or non-Morgan-bounded segments.
        target_cnt = n_loc / float(rem)
        if tot_all > max_total_span and n_loc <= m_max:
            target_all = tot_all / float(rem)
            best_k = min_k
            best_err = math.inf
            best_cnt_err = math.inf
            for k_cand in range(min_k, max_k + 1):
                err = abs(float(idx_loc[k_cand - 1]) - target_all)
                cnt_err = abs(float(k_cand) - target_cnt)
                if err < best_err - 1e-12 or (abs(err - best_err) <= 1e-12 and cnt_err < best_cnt_err - 1e-12):
                    best_err = err
                    best_cnt_err = cnt_err
                    best_k = k_cand
            return best_k

        if tot_info > eps_i:
            target_info = tot_info / float(rem)
            prefix = np.cumsum(info_loc)
            best_k = min_k
            best_err = math.inf
            best_cnt_err = math.inf
            for k_cand in range(min_k, max_k + 1):
                err = abs(float(prefix[k_cand - 1]) - target_info)
                cnt_err = abs(float(k_cand) - target_cnt)
                if err < best_err - eps_i or (abs(err - best_err) <= eps_i and cnt_err < best_cnt_err - 1e-12):
                    best_err = err
                    best_cnt_err = cnt_err
                    best_k = k_cand
            return best_k

        k_eq = int(math.floor(target_cnt + 0.5))
        return max(min_k, min(max_k, k_eq))

    def _peel_pair(lo: int, hi: int, rem: int) -> tuple[int, int]:
        m_fwd = m[lo:hi] - m[lo]
        info_fwd = info[lo:hi]
        idx_fwd = disc_idx[lo:hi] - disc_idx[lo]
        m_rev = m[hi - 1] - m[lo:hi][::-1]
        info_rev = info[lo:hi][::-1]
        idx_rev = disc_idx[hi - 1] - disc_idx[lo:hi][::-1]
        k_l = _peel_length(m_fwd, info_fwd, idx_fwd, rem)
        k_r = _peel_length(m_rev, info_rev, idx_rev, rem)
        return lo + k_l, hi - k_r

    def _symmetric_bisect(lo: int, hi: int, *, cap_priority: bool) -> list[int]:
        n_loc = hi - lo
        if n_loc <= 1:
            return []
        if n_loc == 2:
            return [lo + 1]

        # Symmetric prefix (from lo) and suffix (from hi) info arrays avoid summation-order asymmetry.
        prefix_info = np.empty(n_loc + 1, dtype=np.float64)
        suffix_info = np.empty(n_loc + 1, dtype=np.float64)
        prefix_info[0] = 0.0
        suffix_info[n_loc] = 0.0
        acc = 0.0
        for idx in range(n_loc):
            acc += float(info[lo + idx])
            prefix_info[idx + 1] = acc
        acc = 0.0
        for idx in range(n_loc - 1, -1, -1):
            acc += float(info[lo + idx])
            suffix_info[idx] = acc

        cuts = list(range(lo + 1, hi))
        if not cap_priority:
            valid_caps = [
                c
                for c in cuts
                if (c - lo) <= m_max
                and (hi - c) <= m_max
                and (int(disc_idx[c - 1]) - int(disc_idx[lo])) <= max_total_span
                and (int(disc_idx[hi - 1]) - int(disc_idx[c])) <= max_total_span
            ]
            if valid_caps:
                cuts = valid_caps
            valid_min = [c for c in cuts if (c - lo) >= m_min and (hi - c) >= m_min]
            if valid_min:
                cuts = valid_min
        else:
            all_over = (int(disc_idx[hi - 1]) - int(disc_idx[lo])) > max_total_span
            cnt_over = n_loc > m_max
            if all_over:
                min_max_all = min(
                    max(int(disc_idx[c - 1]) - int(disc_idx[lo]), int(disc_idx[hi - 1]) - int(disc_idx[c]))
                    for c in cuts
                )
                cuts = [
                    c
                    for c in cuts
                    if max(int(disc_idx[c - 1]) - int(disc_idx[lo]), int(disc_idx[hi - 1]) - int(disc_idx[c]))
                    == min_max_all
                ]
            if cnt_over and len(cuts) > 1:
                min_max_cnt = min(max(c - lo, hi - c) for c in cuts)
                cuts = [c for c in cuts if max(c - lo, hi - c) == min_max_cnt]

        # Criterion 1: minimize shortfall below i_min on the weaker half.
        if len(cuts) > 1:
            deficits = [max(0.0, i_min - min(float(prefix_info[c - lo]), float(suffix_info[c - lo]))) for c in cuts]
            best_def = min(deficits)
            cuts = [c for c, d in zip(cuts, deficits, strict=True) if d <= best_def + eps_i]

        # Criterion 2: minimize max(span_l, span_r).
        if len(cuts) > 1:
            max_spans = [max(float(m[c - 1] - m[lo]), float(m[hi - 1] - m[c])) for c in cuts]
            best_ms = min(max_spans)
            cuts = [c for c, ms in zip(cuts, max_spans, strict=True) if ms <= best_ms + eps_m]

        # Criterion 3: minimize |span_l - span_r|.
        if len(cuts) > 1:
            diff_spans = [abs(float(m[c - 1] - m[lo]) - float(m[hi - 1] - m[c])) for c in cuts]
            best_ds = min(diff_spans)
            cuts = [c for c, ds in zip(cuts, diff_spans, strict=True) if ds <= best_ds + eps_m]

        # Criterion 4: minimize |info_l - info_r|.
        if len(cuts) > 1:
            diff_infos = [abs(float(prefix_info[c - lo]) - float(suffix_info[c - lo])) for c in cuts]
            best_di = min(diff_infos)
            cuts = [c for c, di in zip(cuts, diff_infos, strict=True) if di <= best_di + eps_i]

        # Criterion 5: minimize |cnt_l - cnt_r| (exact integer).
        if len(cuts) > 1:
            diff_cnts = [abs((c - lo) - (hi - c)) for c in cuts]
            best_dc = min(diff_cnts)
            cuts = [c for c, dc in zip(cuts, diff_cnts, strict=True) if dc == best_dc]

        if len(cuts) == 1:
            return cuts
        # Exact mirror-symmetric tie on an even split: bump symmetrically to 3 balanced pieces.
        c_l, c_r = _peel_pair(lo, hi, 3)
        if lo < c_l < c_r < hi:
            return [c_l, c_r]
        return [min(cuts), max(cuts)]

    def _enforce_caps(lo: int, hi: int) -> list[tuple[int, int]]:
        if (hi - lo) <= 1:
            return [(lo, hi)]
        if (hi - lo) <= m_max and (int(disc_idx[hi - 1]) - int(disc_idx[lo])) <= max_total_span:
            return [(lo, hi)]
        split_cuts = _symmetric_bisect(lo, hi, cap_priority=True)
        out: list[tuple[int, int]] = []
        prev = lo
        for cut in split_cuts:
            out.extend(_enforce_caps(prev, cut))
            prev = cut
        out.extend(_enforce_caps(prev, hi))
        return out

    all_blocks: list[tuple[int, int]] = []
    for seg_lo, seg_hi in soft_segs:
        b_fwd = _greedy_count(seg_lo, seg_hi, reverse=False)
        b_rev = _greedy_count(seg_lo, seg_hi, reverse=True)
        b_target = max(1, min(b_fwd, b_rev))
        if b_target <= 1:
            raw_blocks = [(seg_lo, seg_hi)]
        else:
            cur_lo, cur_hi, rem = seg_lo, seg_hi, b_target
            left_cuts: list[int] = []
            right_cuts: list[int] = []
            while rem >= 3 and (cur_hi - cur_lo) >= 3:
                c_l, c_r = _peel_pair(cur_lo, cur_hi, rem)
                if not (cur_lo < c_l < c_r < cur_hi):
                    break
                left_cuts.append(c_l)
                right_cuts.append(c_r)
                cur_lo, cur_hi = c_l, c_r
                rem -= 2
            mid_cuts: list[int] = []
            if rem == 2 and (cur_hi - cur_lo) >= 2:
                mid_cuts = _symmetric_bisect(cur_lo, cur_hi, cap_priority=False)
            cuts_all = left_cuts + mid_cuts + right_cuts[::-1]
            raw_blocks = []
            prev = seg_lo
            for cut in cuts_all:
                raw_blocks.append((prev, cut))
                prev = cut
            raw_blocks.append((prev, seg_hi))
        for b_lo, b_hi in raw_blocks:
            all_blocks.extend(_enforce_caps(b_lo, b_hi))

    # Step 4: Map discovery boundaries back to complete [0, l_all) spans via mirror-symmetric midpoint
    # (genetic midpoint when genetic span > eps_m, exact physical midpoint on flat 0-cM intervals, and
    # mirror-antisymmetric assignment of an exact odd middle site).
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
                first_ge = j_r
                first_gt = j_r
                for k in range(j_l + 1, j_r):
                    two_p = 2 * int(pos[k])
                    if first_ge == j_r and two_p >= two_p_mid:
                        first_ge = k
                    if two_p > two_p_mid:
                        first_gt = k
                        break
            else:
                m_mid = 0.5 * (float(m_all[j_l]) + float(m_all[j_r]))
                first_ge = j_r
                first_gt = j_r
                for k in range(j_l + 1, j_r):
                    val = float(m_all[k])
                    if first_ge == j_r and val >= m_mid - eps_m:
                        first_ge = k
                    if val > m_mid + eps_m:
                        first_gt = k
                        break
            mid_sum = first_ge + first_gt
            if mid_sum % 2 == 0:
                cut = mid_sum // 2
            else:
                k_mid = mid_sum // 2
                assign_left: bool | None = None
                # 1. Assign to the smaller adjacent block by (discovery count, information).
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
                # 2. Physical distance from k_mid to j_l vs j_r.
                if assign_left is None:
                    d_l = int(pos[k_mid]) - int(pos[j_l])
                    d_r = int(pos[j_r]) - int(pos[k_mid])
                    if d_l != d_r:
                        assign_left = d_l < d_r
                # 3. Adjacent block genetic and physical spans.
                if assign_left is None:
                    l_mspan = float(m[left_hi - 1] - m[left_lo])
                    r_mspan = float(m[right_hi - 1] - m[right_lo])
                    if l_mspan < r_mspan - eps_m:
                        assign_left = True
                    elif r_mspan < l_mspan - eps_m:
                        assign_left = False
                if assign_left is None:
                    l_pspan = int(pos[disc_idx[left_hi - 1]]) - int(pos[disc_idx[left_lo]])
                    r_pspan = int(pos[disc_idx[right_hi - 1]]) - int(pos[disc_idx[right_lo]])
                    if l_pspan != r_pspan:
                        assign_left = l_pspan < r_pspan
                # 4. Contig position balance and outward scan (resolves every non-palindrome mirror-symmetrically).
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
