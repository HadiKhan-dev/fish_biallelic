"""Genetic-map and observable-information discovery block partitioning (H2) and Option 4B HMM bin/chunk layouts (H3).

Owns:
- ``site_information``: exact bitwise 0/1-swap-invariant empirical genotype mutual information
  per active sample (nats) computed strictly from founder-view genotype likelihoods and cohort
  genotype frequencies (zero sample metadata, exact 0 on monomorphs, fixed-het paralogs and
  unobserved/uniform-GL sites).
- ``partition_blocks``: deterministic two-tier desert-guarded, gap-aware, tail-balanced Morgan
  and information partitioning of contig sites into complete non-overlapping ``[start, stop)``
  spans covering ``[0, L)``, by O(N) chromosome-mirror-symmetric two-ended local peeling.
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

    O(N) chromosome-mirror-symmetric two-tier desert-guarded, gap-aware Morgan and information
    partitioner that strictly enforces ``max_total_span = max_total_site_factor * max_sites``:
    1. Splits first at non-discovery deserts ``> max_total_span`` (forbidding any merge across them),
       then pre-splits at hard deserts (``> hard_desert_morgans``) with round-based symmetric
       ``< min_sites`` orphan absorption (minimum bounding gap across orphans; tie-breaking by
       smaller discovery count, then smaller information, merging both sides on an exact mirror tie).
    2. Splits symmetrically at soft deserts (``> soft_desert_morgans``) in descending gap order
       whenever every resulting sub-segment satisfies ``count >= min_sites`` and
       ``info >= soft_desert_info_fraction * min_information_nats``.
    3. Inside each remaining segment, peels blocks symmetrically from both ends in O(log N) per cut
       using precomputed forward/reverse cumulative information and Morgan arrays with ``searchsorted``:
       each end closes independently by its local stopping rule (``min_sites``, ``min_information_nats``,
       ``target_morgans``, ``max_sites``, ``max_total_span``) — never gated by the remaining segment's
       total site span and never starving hotspots via a global coldspot/hotspot block budget.
       Pure coldspot cores (where no Morgan closure can fire) split into balanced cap-respecting blocks;
       when the two peels meet or leave an underpowered middle crumb, the core is balanced symmetrically
       into 1, 2, or 3 blocks (bumping even palindrome ties to odd symmetric splits), and any remaining
       cap-exceeding block is recursively bisected symmetrically.
    4. Maps discovery boundaries back to ``[0, L)`` in O(B log N) via symmetric genetic-midpoint
       run splitting (falling back to exact integer physical midpoint on flat 0-cM intervals, and
       breaking odd midpoint runs mirror-antisymmetrically toward the smaller adjacent block).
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
    idx_fwd = np.ascontiguousarray(disc_idx - disc_idx[0], dtype=np.int64)
    idx_rev = np.ascontiguousarray(disc_idx[-1] - disc_idx[::-1], dtype=np.int64)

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
    soft_info_gate = float(cfg.soft_desert_info_fraction) * i_min
    tail_factor = float(cfg.tail_merge_span_factor)

    span_scale = max(1.0, float(m[-1] - m[0]))
    eps_m = _COORD_ULP_SNAP * span_scale
    info_scale = max(1.0, 0.5 * (float(pref_info[n_disc]) + float(pref_info_rev[n_disc])))
    eps_i = _BOUNDARY_ULP_SNAP * info_scale

    def _seg_info(lo: int, hi: int) -> float:
        # Exact mirror-symmetric O(1) info query (a + b == b + a in IEEE-754).
        return 0.5 * (
            float(pref_info[hi] - pref_info[lo]) + float(pref_info_rev[n_disc - lo] - pref_info_rev[n_disc - hi])
        )

    def _seg_span(lo: int, hi: int) -> float:
        # Exact mirror-symmetric O(1) Morgan span query.
        if hi - lo <= 1:
            return 0.0
        return 0.5 * (float(m[hi - 1] - m[lo]) + float(m_rev[n_disc - 1 - lo] - m_rev[n_disc - hi]))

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
                # Every c in tier already passes [lo, c] and [c, hi]; any inner pair [tier[p], tier[r-1-p]]
                # for p >= 1 is strictly nested in [tier[0], tier[-1]], so only the outermost pair can pass.
                if r >= 2 and _valid_cuts([tier[0], tier[-1]]):
                    chosen = [tier[0], tier[-1]]
                elif (r % 2 == 1) and _valid_cuts([tier[r // 2]]):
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

    # Step 3: O(N) mirror-symmetric local Morgan peeling + balanced coldspot/core splitting.
    def _local_peel_one(
        m_arr: np.ndarray,
        pref_arr: np.ndarray,
        idx_arr: np.ndarray,
        lo: int,
        hi: int,
    ) -> tuple[int, bool]:
        """O(log N) exact local peel from ``lo`` inside ``[lo, hi)``. Returns ``(k, closed_by_morgan)``."""
        n_loc = hi - lo
        if n_loc <= 1:
            return n_loc, False
        idx_win = idx_arr[lo:hi]
        max_k_all = int(idx_win.searchsorted(idx_arr[lo] + max_total_span, side="right"))
        max_k = max(1, min(m_max, n_loc, max_k_all))
        min_k = min(m_min, max_k)
        if min_k >= max_k:
            return max_k, False

        if i_min <= eps_i:
            k_info = 1
        else:
            p_win = pref_arr[lo + 1 : lo + max_k + 1]
            idx_i = int(p_win.searchsorted(float(pref_arr[lo]) + i_min - eps_i, side="left"))
            k_info = idx_i + 1 if idx_i < max_k else max_k + 1

        if k_info < max_k:
            m_win = m_arr[lo : lo + max_k]
            m0 = float(m_arr[lo])
            k_next = int(m_win.searchsorted(m0 + l_target + eps_m, side="right"))
            idx_cur = int(m_win.searchsorted(m0 + l_target - eps_m, side="left"))
            k_cur = idx_cur + 1 if idx_cur < max_k else max_k + 1
            k_m = k_next if k_next < k_cur else k_cur
            k_stop = max(min_k, k_info, k_m)
            if k_stop < max_k:
                return k_stop, True

        return max_k, False

    def _equal_peel_one(
        m_arr: np.ndarray,
        pref_arr: np.ndarray,
        idx_arr: np.ndarray,
        lo: int,
        hi: int,
        rem: int,
        *,
        use_morgan: bool = False,
    ) -> int:
        """O(log N) balanced equal-share peel of ``1 / rem`` of ``[lo, hi)`` from ``lo``."""
        n_loc = hi - lo
        min_unit = m_min if n_loc >= rem * m_min else 1
        max_k_sym = max(1, (n_loc - (rem - 2) * min_unit) // 2)
        max_k_all = max(1, int(idx_arr[lo:hi].searchsorted(idx_arr[lo] + max_total_span, side="right")))
        max_k = max(1, min(m_max, max_k_sym, max_k_all))
        min_k = min(min_unit, max_k)
        if min_k >= max_k:
            return max_k

        target_cnt = n_loc / float(rem)
        tot_all = int(idx_arr[hi - 1] - idx_arr[lo])
        tot_span = float(m_arr[hi - 1] - m_arr[lo])
        tot_info = float(pref_arr[hi] - pref_arr[lo])

        def _pick_closest_arr(arr_win: np.ndarray, target_val: float, tol: float) -> int:
            pos_r = int(arr_win.searchsorted(target_val, side="left"))
            best_err = math.inf
            if pos_r < len(arr_win):
                best_err = abs(float(arr_win[pos_r]) - target_val)
            if pos_r > 0:
                err_l = abs(float(arr_win[pos_r - 1]) - target_val)
                if err_l < best_err:
                    best_err = err_l
            lo_t = max(0, int(arr_win.searchsorted(target_val - best_err - tol, side="left")))
            hi_t = min(len(arr_win) - 1, int(arr_win.searchsorted(target_val + best_err + tol, side="right")) - 1)
            t_ideal = target_cnt - min_k
            t_pick = int(math.floor(t_ideal + 0.5))
            if abs((t_pick - 1) - t_ideal) <= abs(t_pick - t_ideal) + 1e-12:
                t_pick -= 1
            t_pick = max(lo_t, min(hi_t, t_pick))
            return min_k + t_pick

        if use_morgan and tot_span > eps_m:
            target_m = float(m_arr[lo]) + tot_span / float(rem)
            return _pick_closest_arr(m_arr[lo + min_k - 1 : lo + max_k], target_m, eps_m)

        if tot_all > max_total_span and n_loc <= m_max:
            target_all = float(idx_arr[lo]) + tot_all / float(rem)
            return _pick_closest_arr(idx_arr[lo + min_k - 1 : lo + max_k], target_all, 1e-12)

        if tot_info > eps_i:
            target_info = float(pref_arr[lo]) + tot_info / float(rem)
            return _pick_closest_arr(pref_arr[lo + min_k : lo + max_k + 1], target_info, eps_i)

        k_eq = int(math.floor(target_cnt + 0.5))
        return max(min_k, min(max_k, k_eq))

    def _equal_peel_pair(lo: int, hi: int, rem: int, *, use_morgan: bool = False) -> tuple[int, int]:
        k_l = _equal_peel_one(m, pref_info, idx_fwd, lo, hi, rem, use_morgan=use_morgan)
        k_r = _equal_peel_one(m_rev, pref_info_rev, idx_rev, n_disc - hi, n_disc - lo, rem, use_morgan=use_morgan)
        return lo + k_l, hi - k_r

    def _cap_block_count(lo: int, hi: int) -> int:
        """Mirror-invariant O(B log N) cap-only block count for a coldspot/cap-limited segment."""

        def _one_dir(idx_arr: np.ndarray, a0: int, b0: int) -> int:
            cnt = 0
            a = a0
            while a < b0:
                max_k_all = int(idx_arr[a:b0].searchsorted(idx_arr[a] + max_total_span, side="right"))
                step = max(1, min(m_max, b0 - a, max_k_all))
                a += step
                cnt += 1
            return max(1, cnt)

        bf = _one_dir(idx_fwd, lo, hi)
        br = _one_dir(idx_rev, n_disc - hi, n_disc - lo)
        return max(1, min(bf, br))

    def _symmetric_bisect(lo: int, hi: int, *, cap_priority: bool) -> list[int]:
        n_loc = hi - lo
        if n_loc <= 1:
            return []
        if n_loc == 2:
            return [lo + 1]

        c_arr = np.arange(lo + 1, hi, dtype=np.int64)
        cnt_l = c_arr - lo
        cnt_r = hi - c_arr
        info_l = pref_info[c_arr] - pref_info[lo]
        info_r = pref_info_rev[n_disc - c_arr] - pref_info_rev[n_disc - hi]
        span_l = m[c_arr - 1] - m[lo]
        span_r = m_rev[n_disc - 1 - c_arr] - m_rev[n_disc - hi]
        all_l = disc_idx[c_arr - 1] - disc_idx[lo]
        all_r = disc_idx[hi - 1] - disc_idx[c_arr]

        mask = np.ones(len(c_arr), dtype=np.bool_)
        if not cap_priority:
            vc = (cnt_l <= m_max) & (cnt_r <= m_max) & (all_l <= max_total_span) & (all_r <= max_total_span)
            if vc.any():
                mask &= vc
            vm = mask & (cnt_l >= m_min) & (cnt_r >= m_min)
            if vm.any():
                mask = vm
        else:
            all_over = (int(disc_idx[hi - 1]) - int(disc_idx[lo])) > max_total_span
            cnt_over = n_loc > m_max
            if all_over:
                max_all = np.maximum(all_l, all_r)
                mask &= max_all == max_all[mask].min()
            if cnt_over and int(mask.sum()) > 1:
                max_cnt = np.maximum(cnt_l, cnt_r)
                mask &= max_cnt == max_cnt[mask].min()

        if int(mask.sum()) > 1:
            deficits = np.maximum(0.0, i_min - np.minimum(info_l, info_r))
            best_def = float(deficits[mask].min())
            mask &= deficits <= best_def + eps_i

        if int(mask.sum()) > 1:
            max_spans = np.maximum(span_l, span_r)
            best_ms = float(max_spans[mask].min())
            mask &= max_spans <= best_ms + eps_m

        if int(mask.sum()) > 1:
            diff_spans = np.abs(span_l - span_r)
            best_ds = float(diff_spans[mask].min())
            mask &= diff_spans <= best_ds + eps_m

        if int(mask.sum()) > 1:
            diff_infos = np.abs(info_l - info_r)
            best_di = float(diff_infos[mask].min())
            mask &= diff_infos <= best_di + eps_i

        if int(mask.sum()) > 1:
            diff_cnts = np.abs(cnt_l - cnt_r)
            best_dc = int(diff_cnts[mask].min())
            mask &= diff_cnts == best_dc

        chosen_cuts = c_arr[mask]
        if len(chosen_cuts) == 1:
            return [int(chosen_cuts[0])]
        # Exact mirror-symmetric tie on an even split: bump symmetrically to 3 balanced pieces.
        use_m = _seg_span(lo, hi) > l_target + eps_m
        c_l, c_r = _equal_peel_pair(lo, hi, 3, use_morgan=use_m)
        if lo < c_l < c_r < hi:
            return [c_l, c_r]
        return [int(chosen_cuts[0]), int(chosen_cuts[-1])]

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

    def _can_bisect_within_caps(lo: int, hi: int) -> bool:
        n_loc = hi - lo
        if n_loc < 2 * m_min or n_loc > 2 * m_max:
            return False
        c_lo = max(lo + m_min, hi - m_max)
        c_hi = min(hi - m_min, lo + m_max)
        if c_lo > c_hi:
            return False
        max_k_all_l = int(idx_fwd[lo:hi].searchsorted(idx_fwd[lo] + max_total_span, side="right"))
        max_k_all_r = int(
            idx_rev[n_disc - hi : n_disc - lo].searchsorted(idx_rev[n_disc - hi] + max_total_span, side="right")
        )
        c_hi = min(c_hi, lo + max_k_all_l)
        c_lo = max(c_lo, hi - max_k_all_r)
        return c_lo <= c_hi

    def _split_coldspot(lo: int, hi: int) -> list[int]:
        """Split a non-Morgan-bounded segment ``[lo, hi)`` symmetrically into balanced cap-respecting blocks."""
        n_loc = hi - lo
        if n_loc <= m_max and (int(disc_idx[hi - 1]) - int(disc_idx[lo])) <= max_total_span:
            return []
        b_target = _cap_block_count(lo, hi)
        if b_target <= 1:
            return []
        cur_lo, cur_hi, rem = lo, hi, b_target
        l_cuts: list[int] = []
        r_cuts: list[int] = []
        while rem >= 3 and (cur_hi - cur_lo) >= 3:
            c_l, c_r = _equal_peel_pair(cur_lo, cur_hi, rem, use_morgan=False)
            if not (cur_lo < c_l < c_r < cur_hi):
                break
            l_cuts.append(c_l)
            r_cuts.append(c_r)
            cur_lo, cur_hi = c_l, c_r
            rem -= 2
        m_cuts: list[int] = []
        if rem == 2 and (cur_hi - cur_lo) >= 2:
            m_cuts = _symmetric_bisect(cur_lo, cur_hi, cap_priority=False)
        return l_cuts + m_cuts + r_cuts[::-1]

    def _tail_merges(t_lo: int, t_hi: int, seg_span: float, seg_info: float) -> bool:
        """Whether an underpowered tail ``[t_lo, t_hi)`` merges into its enclosing segment."""
        t_cnt = t_hi - t_lo
        if t_cnt < m_min:
            return True
        t_info = _seg_info(t_lo, t_hi)
        t_span = _seg_span(t_lo, t_hi)
        underpowered = t_info < i_min - eps_i or (l_target > 0.0 and t_span < 0.5 * l_target - eps_m)
        if not underpowered:
            return False
        return (l_target > 0.0 and seg_span <= tail_factor * l_target + eps_m) or (
            seg_info <= tail_factor * i_min + eps_i
        )

    all_blocks: list[tuple[int, int]] = []
    for seg_lo, seg_hi in soft_segs:
        cur_lo, cur_hi = seg_lo, seg_hi
        left_cuts: list[int] = []
        right_cuts: list[int] = []
        mid_cuts: list[int] = []

        while cur_hi - cur_lo >= 2:
            n_loc = cur_hi - cur_lo
            seg_span = _seg_span(cur_lo, cur_hi)
            seg_info = _seg_info(cur_lo, cur_hi)

            # Pure coldspot or below-i_min core: no Morgan closure can occur; split symmetrically by caps/info.
            if not ((seg_span >= l_target - eps_m) and (seg_info >= i_min - eps_i)):
                mid_cuts = _split_coldspot(cur_lo, cur_hi)
                break

            k_l, closed_l = _local_peel_one(m, pref_info, idx_fwd, cur_lo, cur_hi)
            k_r, closed_r = _local_peel_one(m_rev, pref_info_rev, idx_rev, n_disc - cur_hi, n_disc - cur_lo)

            # Case 1: Both ends span the entire remaining segment -> 1 block.
            if k_l >= n_loc and k_r >= n_loc:
                break

            # Case 2: Peels touch or overlap -> 1 block (when tail-merge/min_sites holds) or 2 balanced blocks.
            if cur_lo + k_l >= cur_hi - k_r:
                fits_caps = (n_loc <= m_max) and ((int(disc_idx[cur_hi - 1]) - int(disc_idx[cur_lo])) <= max_total_span)

                if fits_caps and (
                    n_loc < 2 * m_min
                    or _tail_merges(cur_lo + k_l, cur_hi, seg_span, seg_info)
                    or _tail_merges(cur_lo, cur_hi - k_r, seg_span, seg_info)
                ):
                    break
                mid_cuts = _symmetric_bisect(cur_lo, cur_hi, cap_priority=False)
                break

            # Case 3: Non-empty middle [m_lo, m_hi) remains; avoid leaving an underpowered middle crumb.
            m_lo = cur_lo + k_l
            m_hi = cur_hi - k_r
            m_cnt = m_hi - m_lo
            m_span = _seg_span(m_lo, m_hi)
            m_info = _seg_info(m_lo, m_hi)
            mid_underpowered = m_cnt < m_min or (
                m_info < i_min - eps_i and (l_target <= 0.0 or m_span < 0.5 * l_target - eps_m)
            )
            if mid_underpowered:
                if _can_bisect_within_caps(cur_lo, cur_hi) and (
                    (l_target > 0.0 and seg_span <= 2.0 * tail_factor * l_target + eps_m)
                    or (seg_info <= 2.0 * tail_factor * i_min + eps_i)
                ):
                    mid_cuts = _symmetric_bisect(cur_lo, cur_hi, cap_priority=False)
                else:
                    use_m = (closed_l or closed_r) and (seg_span > l_target + eps_m)
                    c_l, c_r = _equal_peel_pair(cur_lo, cur_hi, 3, use_morgan=use_m)
                    if cur_lo < c_l < c_r < cur_hi:
                        mid_cuts = [c_l, c_r]
                    else:
                        mid_cuts = _symmetric_bisect(cur_lo, cur_hi, cap_priority=False)
                break

            left_cuts.append(m_lo)
            right_cuts.append(m_hi)
            cur_lo, cur_hi = m_lo, m_hi

        cuts_all = left_cuts + mid_cuts + right_cuts[::-1]
        prev = seg_lo
        raw_blocks: list[tuple[int, int]] = []
        for cut in cuts_all:
            raw_blocks.append((prev, cut))
            prev = cut
        raw_blocks.append((prev, seg_hi))
        for b_lo, b_hi in raw_blocks:
            all_blocks.extend(_enforce_caps(b_lo, b_hi))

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
