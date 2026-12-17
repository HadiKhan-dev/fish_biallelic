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

from bisect import bisect_left, bisect_right
import heapq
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
    partitioner. ``max_total_span = max_total_site_factor * max_sites`` bounds the index
    difference between outermost discovery sites. The final flanks can extend farther.
    1. Splits first at non-discovery deserts ``> max_total_span`` (forbidding any merge across them),
       then pre-splits at hard deserts (``> hard_desert_morgans``) with round-based symmetric
       ``< min_sites`` orphan absorption (minimum bounding gap across orphans; tie-breaking by
       smaller discovery count, then smaller information, merging both sides on an exact mirror tie).
    2. Splits symmetrically at soft deserts (``> soft_desert_morgans``) in descending gap order
       whenever every resulting sub-segment satisfies ``count >= min_sites`` and
       ``info >= soft_desert_info_fraction * min_information_nats``.
    3. Inside each remaining segment, peels blocks symmetrically from both ends in O(log max_sites) per cut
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
            del gaps
        else:
            hard_cuts = []
        bounds = [sup_lo] + hard_cuts + [sup_hi]
        n_hard = len(bounds) - 1
        if n_hard <= 1:
            hard_segs.append((sup_lo, sup_hi))
            continue

        seg_lo = bounds[:-1]
        seg_hi = bounds[1:]
        prev_seg = list(range(-1, n_hard - 1))
        next_seg = list(range(1, n_hard)) + [-1]
        alive = [True] * n_hard
        ver = [0] * n_hard
        n_alive = n_hard

        def _orphan_min_gap(u: int) -> float:
            pl = prev_seg[u]
            nr = next_seg[u]
            lg = float(m[seg_lo[u]] - m[seg_hi[pl] - 1]) if pl != -1 else math.inf
            rg = float(m[seg_lo[nr]] - m[seg_hi[u] - 1]) if nr != -1 else math.inf
            return lg if lg <= rg else rg

        heap: list[tuple[float, int, int]] = [
            (_orphan_min_gap(u), u, 0) for u in range(n_hard) if (seg_hi[u] - seg_lo[u]) < m_min
        ]
        heapq.heapify(heap)

        while n_alive > 1:
            while heap and (not alive[heap[0][1]] or ver[heap[0][1]] != heap[0][2]):
                heapq.heappop(heap)
            if not heap:
                break
            global_min_gap = heap[0][0]
            round_orphans: list[int] = []
            while heap and heap[0][0] <= global_min_gap + eps_m:
                _, u, v = heapq.heappop(heap)
                if alive[u] and ver[u] == v:
                    round_orphans.append(u)
            merge_lefts: set[int] = set()
            for u in round_orphans:
                pl = prev_seg[u]
                nr = next_seg[u]
                left_gap = float(m[seg_lo[u]] - m[seg_hi[pl] - 1]) if pl != -1 else math.inf
                right_gap = float(m[seg_lo[nr]] - m[seg_hi[u] - 1]) if nr != -1 else math.inf
                min_gap = left_gap if left_gap <= right_gap else right_gap
                can_left = (pl != -1) and (left_gap <= min_gap + eps_m)
                can_right = (nr != -1) and (right_gap <= min_gap + eps_m)
                if can_left and not can_right:
                    merge_lefts.add(pl)
                elif can_right and not can_left:
                    merge_lefts.add(u)
                elif can_left and can_right:
                    cnt_l = seg_hi[pl] - seg_lo[pl]
                    cnt_r = seg_hi[nr] - seg_lo[nr]
                    if cnt_l < cnt_r:
                        merge_lefts.add(pl)
                    elif cnt_r < cnt_l:
                        merge_lefts.add(u)
                    else:
                        info_l = _seg_info(seg_lo[pl], seg_hi[pl])
                        info_r = _seg_info(seg_lo[nr], seg_hi[nr])
                        if info_l < info_r - eps_i:
                            merge_lefts.add(pl)
                        elif info_r < info_l - eps_i:
                            merge_lefts.add(u)
                        else:
                            merge_lefts.add(pl)
                            merge_lefts.add(u)
            if not merge_lefts:
                break
            starts = [a for a in merge_lefts if prev_seg[a] not in merge_lefts]
            for rep in starts:
                cur = rep
                while cur in merge_lefts:
                    nxt = next_seg[cur]
                    alive[nxt] = False
                    n_alive -= 1
                    cur = nxt
                seg_hi[rep] = seg_hi[cur]
                after = next_seg[cur]
                next_seg[rep] = after
                if after != -1:
                    prev_seg[after] = rep
                ver[rep] += 1
            if n_alive > 1:
                for rep in starts:
                    if (seg_hi[rep] - seg_lo[rep]) < m_min:
                        heapq.heappush(heap, (_orphan_min_gap(rep), rep, ver[rep]))

        cur = 0
        while cur != -1:
            hard_segs.append((seg_lo[cur], seg_hi[cur]))
            cur = next_seg[cur]

    # Step 2: Symmetric soft-desert splitting (descending gap order, iterative with precomputed max-gap segment tree).
    info_thresh = soft_info_gate - eps_i

    def _valid_soft_cuts(lo: int, hi: int, cuts: list[int]) -> bool:
        prev = lo
        for cut in cuts:
            if (cut - prev) < m_min or _seg_info(prev, cut) < info_thresh:
                return False
            prev = cut
        return (hi - prev) >= m_min and _seg_info(prev, hi) >= info_thresh

    def _split_soft_deserts(s_lo: int, s_hi: int) -> list[tuple[int, int]]:
        if d_soft <= 0.0 or (s_hi - s_lo) < 2 * m_min:
            return [(s_lo, s_hi)]
        gaps = np.diff(m[s_lo:s_hi])
        hit = np.flatnonzero(gaps > d_soft + eps_m)
        del gaps
        if len(hit) == 0:
            return [(s_lo, s_hi)]
        cut_pos = s_lo + hit + 1
        raw_cuts: list[int] = cut_pos.tolist()
        cut_gaps: list[float] = (m[cut_pos] - m[cut_pos - 1]).tolist()
        del hit, cut_pos

        n_cuts = len(raw_cuts)
        size = 1 << (n_cuts - 1).bit_length()
        tree = [-math.inf] * (2 * size)
        tree[size : size + n_cuts] = cut_gaps
        for node in range(size - 1, 0, -1):
            left_v = tree[node * 2]
            right_v = tree[node * 2 + 1]
            tree[node] = left_v if left_v >= right_v else right_v

        def _tree_set(idx: int, val: float) -> None:
            pos = size + idx
            tree[pos] = val
            pos >>= 1
            while pos:
                left_v = tree[pos * 2]
                right_v = tree[pos * 2 + 1]
                tree[pos] = left_v if left_v >= right_v else right_v
                pos >>= 1

        def _tree_max(ql: int, qr: int) -> float:
            l_idx = ql + size
            r_idx = qr + size
            best = -math.inf
            while l_idx < r_idx:
                if l_idx & 1:
                    if tree[l_idx] > best:
                        best = tree[l_idx]
                    l_idx += 1
                if r_idx & 1:
                    r_idx -= 1
                    if tree[r_idx] > best:
                        best = tree[r_idx]
                l_idx >>= 1
                r_idx >>= 1
            return best

        def _collect_tier(ql: int, qr: int, tier_gap: float) -> list[int]:
            idxs: list[int] = []
            qstack = [(1, 0, size)]
            while qstack:
                node, nl, nr = qstack.pop()
                node_val = tree[node]
                if nr <= ql or nl >= qr or node_val == -math.inf or (node_val != tier_gap and (tier_gap - node_val) > eps_m):
                    continue
                if node >= size:
                    idxs.append(node - size)
                else:
                    mid = (nl + nr) >> 1
                    qstack.append((node * 2 + 1, mid, nr))
                    qstack.append((node * 2, nl, mid))
            return idxs

        def _seg_set_max(seg: list[int], idx: int, val: int) -> None:
            pos = size + idx
            seg[pos] = val
            pos >>= 1
            while pos:
                lv = seg[pos * 2]
                rv = seg[pos * 2 + 1]
                seg[pos] = lv if lv >= rv else rv
                pos >>= 1

        def _seg_find_ge(seg: list[int], ql: int, qr: int, thresh: int) -> int:
            if ql >= qr:
                return -1
            qstack = [(1, 0, size)]
            while qstack:
                node, nl, nr = qstack.pop()
                if nr <= ql or nl >= qr or seg[node] < thresh:
                    continue
                if node >= size:
                    return node - size
                mid = (nl + nr) >> 1
                qstack.append((node * 2 + 1, mid, nr))
                qstack.append((node * 2, nl, mid))
            return -1

        def _seg_set_min(seg: list[int], idx: int, val: int) -> None:
            pos = size + idx
            seg[pos] = val
            pos >>= 1
            while pos:
                lv = seg[pos * 2]
                rv = seg[pos * 2 + 1]
                seg[pos] = lv if lv <= rv else rv
                pos >>= 1

        def _seg_find_lt(seg: list[int], ql: int, qr: int, limit: int) -> int:
            if ql >= qr:
                return -1
            qstack = [(1, 0, size)]
            while qstack:
                node, nl, nr = qstack.pop()
                if nr <= ql or nl >= qr or seg[node] >= limit:
                    continue
                if node >= size:
                    return node - size
                mid = (nl + nr) >> 1
                qstack.append((node * 2 + 1, mid, nr))
                qstack.append((node * 2, nl, mid))
            return -1

        # Lazily initialized when a tier first fails: keep failed tiers masked across intact child intervals,
        # restore only tiers straddling a child's [v_lo, v_hi), and unmask eps_m-adjacent masked tiers inside
        # [v_lo, v_hi) lazily only when a straddling tier strictly lost its top gap (so right siblings stay masked).
        n_masked = 0
        seg_a: list[int] | None = None
        seg_b: list[int] = []
        seg_gap: list[int] = []
        sorted_gaps: list[float] = []
        gap_rank: list[int] = []
        tier_at_a: list[tuple[int, int, int, list[int]] | None] = []
        tier_at_b: list[tuple[int, int, int, list[int]] | None] = []
        tier_at_gap: list[tuple[int, int, int, list[int]] | None] = []

        def _mask_failed_tier(idxs: list[int]) -> None:
            nonlocal n_masked, seg_a, seg_b, seg_gap, sorted_gaps, gap_rank, tier_at_a, tier_at_b, tier_at_gap
            if seg_a is None:
                seg_a = [-1] * (2 * size)
                seg_b = [-n_cuts] * (2 * size)
                seg_gap = [n_cuts] * (2 * size)
                gap_order = sorted(range(n_cuts), key=cut_gaps.__getitem__)
                sorted_gaps = [cut_gaps[i] for i in gap_order]
                gap_rank = [0] * n_cuts
                for rk, i in enumerate(gap_order):
                    gap_rank[i] = rk
                tier_at_a = [None] * n_cuts
                tier_at_b = [None] * n_cuts
                tier_at_gap = [None] * n_cuts
            a_t, b_t = idxs[0], idxs[-1]
            r_top = gap_rank[max(idxs, key=cut_gaps.__getitem__)]
            info_t = (a_t, b_t, r_top, idxs)
            tier_at_a[a_t] = info_t
            tier_at_b[b_t] = info_t
            tier_at_gap[r_top] = info_t
            _seg_set_max(seg_a, a_t, b_t)
            _seg_set_max(seg_b, b_t, -a_t)
            _seg_set_min(seg_gap, r_top, a_t)
            n_masked += 1
            for idx in idxs:
                _tree_set(idx, -math.inf)

        def _pop_masked_tier(info_t: tuple[int, int, int, list[int]]) -> tuple[int, list[int]]:
            nonlocal n_masked
            assert seg_a is not None
            a_t, b_t, r_top, idxs_t = info_t
            tier_at_a[a_t] = None
            tier_at_b[b_t] = None
            tier_at_gap[r_top] = None
            _seg_set_max(seg_a, a_t, -1)
            _seg_set_max(seg_b, b_t, -n_cuts)
            _seg_set_min(seg_gap, r_top, n_cuts)
            n_masked -= 1
            return r_top, idxs_t

        out: list[tuple[int, int]] = []
        stack: list[tuple[int, int, int, int, bool]] = [(s_lo, s_hi, 0, n_cuts, False)]
        while stack:
            lo, hi, c_lo, c_hi, gap_dirty = stack.pop()
            if (hi - lo) < 2 * m_min or c_lo >= c_hi:
                out.append((lo, hi))
                continue
            c_lo = bisect_left(raw_cuts, lo + m_min, c_lo, c_hi)
            c_hi = bisect_right(raw_cuts, hi - m_min, c_lo, c_hi)
            if c_lo >= c_hi:
                out.append((lo, hi))
                continue
            if info_thresh > 0.0:
                a, b = c_lo, c_hi
                while a < b:
                    mid = (a + b) >> 1
                    if _seg_info(lo, raw_cuts[mid]) >= info_thresh:
                        b = mid
                    else:
                        a = mid + 1
                v_lo = a
                a, b = v_lo, c_hi
                while a < b:
                    mid = (a + b) >> 1
                    if _seg_info(raw_cuts[mid], hi) < info_thresh:
                        b = mid
                    else:
                        a = mid + 1
                v_hi = a
            else:
                v_lo, v_hi = c_lo, c_hi
            if v_lo >= v_hi:
                out.append((lo, hi))
                continue

            check_gap = gap_dirty
            dropped_upper = -math.inf
            if n_masked > 0 and seg_a is not None:
                # Left-to-right DFS never revisits cuts < v_lo; discard finished masked tiers permanently so
                # seg_gap min-a_t queries stay strictly 1-sided (a_t < v_hi) without touching right siblings.
                while True:
                    hit_dead = _seg_find_ge(seg_b, 0, v_lo, 1 - n_cuts)
                    if hit_dead < 0:
                        break
                    info_dead = tier_at_b[hit_dead]
                    assert info_dead is not None
                    _pop_masked_tier(info_dead)
                pending_restore: list[tuple[int, list[int]]] = []
                while True:
                    hit_a = _seg_find_ge(seg_a, 0, v_lo, v_lo)
                    if hit_a < 0:
                        break
                    info_a = tier_at_a[hit_a]
                    assert info_a is not None
                    pending_restore.append(_pop_masked_tier(info_a))
                while True:
                    hit_b = _seg_find_ge(seg_b, v_hi, n_cuts, 1 - v_hi)
                    if hit_b < 0:
                        break
                    info_b = tier_at_b[hit_b]
                    assert info_b is not None
                    pending_restore.append(_pop_masked_tier(info_b))
                for r_top, idxs_t in pending_restore:
                    old_top = sorted_gaps[r_top]
                    g_hi_t = -math.inf
                    for idx in idxs_t:
                        if idx >= v_lo:
                            gv = cut_gaps[idx]
                            _tree_set(idx, gv)
                            if idx < v_hi and gv > g_hi_t:
                                g_hi_t = gv
                    if g_hi_t > -math.inf and g_hi_t < old_top:
                        check_gap = True
                        if old_top > dropped_upper:
                            dropped_upper = old_top

            chosen_idxs: list[int] | None = None
            while True:
                tier_gap = _tree_max(v_lo, v_hi)
                if tier_gap == -math.inf:
                    break
                if check_gap and n_masked > 0 and seg_a is not None and eps_m > 0.0 and seg_gap[1] < v_hi:
                    ref_scale = max(abs(tier_gap), eps_m, 1.0)
                    if not gap_dirty and math.isfinite(dropped_upper) and abs(dropped_upper) > ref_scale:
                        ref_scale = abs(dropped_upper)
                    pad = 2.0 * math.ulp(ref_scale) if (math.isfinite(tier_gap) and math.isfinite(eps_m)) else 0.0
                    ql_g = bisect_left(sorted_gaps, tier_gap - eps_m - pad)
                    upper = tier_gap if gap_dirty else min(tier_gap, dropped_upper - eps_m + pad)
                    qr_g = bisect_right(sorted_gaps, upper)
                    while ql_g < qr_g:
                        hit_g = _seg_find_lt(seg_gap, ql_g, qr_g, v_hi)
                        if hit_g < 0:
                            break
                        top_g = sorted_gaps[hit_g]
                        if top_g != tier_gap and (tier_gap - top_g) > eps_m:
                            ql_g = bisect_right(sorted_gaps, top_g)
                            continue
                        info_g = tier_at_gap[hit_g]
                        assert info_g is not None
                        _, idxs_g = _pop_masked_tier(info_g)
                        for idx in idxs_g:
                            _tree_set(idx, cut_gaps[idx])
                tier_idxs = _collect_tier(v_lo, v_hi, tier_gap)
                tier = [raw_cuts[i] for i in tier_idxs]
                if _valid_soft_cuts(lo, hi, tier):
                    chosen_idxs = tier_idxs
                    break
                r = len(tier)
                # Every c in tier already passes [lo, c] and [c, hi]; any inner pair [tier[p], tier[r-1-p]]
                # for p >= 1 is strictly nested in [tier[0], tier[-1]], so only the outermost pair can pass.
                if r >= 2 and _valid_soft_cuts(lo, hi, [tier[0], tier[-1]]):
                    chosen_idxs = [tier_idxs[0], tier_idxs[-1]]
                    break
                if (r % 2 == 1) and _valid_soft_cuts(lo, hi, [tier[r // 2]]):
                    chosen_idxs = [tier_idxs[r // 2]]
                    break
                _mask_failed_tier(tier_idxs)

            if chosen_idxs is None:
                out.append((lo, hi))
                continue
            child_dirty = check_gap
            last_idx = chosen_idxs[-1]
            stack.append((raw_cuts[last_idx], hi, last_idx + 1, v_hi, child_dirty))
            for t in range(len(chosen_idxs) - 1, 0, -1):
                i_prev = chosen_idxs[t - 1]
                i_cur = chosen_idxs[t]
                stack.append((raw_cuts[i_prev], raw_cuts[i_cur], i_prev + 1, i_cur, child_dirty))
            first_idx = chosen_idxs[0]
            stack.append((lo, raw_cuts[first_idx], v_lo, first_idx, child_dirty))
        return out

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
        """Exact local peel from ``lo`` inside ``[lo, hi)``. Returns ``(k, closed_by_morgan)``."""
        n_loc = hi - lo
        if n_loc <= 1:
            return n_loc, False
        idx_win = idx_arr[lo:min(hi, lo + m_max)]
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
        """Balanced equal-share peel of ``1 / rem`` of ``[lo, hi)`` from ``lo``."""
        n_loc = hi - lo
        min_unit = m_min if n_loc >= rem * m_min else 1
        max_k_sym = max(1, (n_loc - (rem - 2) * min_unit) // 2)
        idx_win = idx_arr[lo:min(hi, lo + m_max, lo + max_k_sym)]
        max_k_all = max(1, int(idx_win.searchsorted(idx_arr[lo] + max_total_span, side="right")))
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
        """Mirror-invariant O(B log max_sites) cap-only block count for a coldspot/cap-limited segment."""

        def _one_dir(idx_arr: np.ndarray, a0: int, b0: int) -> int:
            cnt = 0
            a = a0
            while a < b0:
                max_k_all = int(idx_arr[a:min(b0, a + m_max)].searchsorted(idx_arr[a] + max_total_span, side="right"))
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
