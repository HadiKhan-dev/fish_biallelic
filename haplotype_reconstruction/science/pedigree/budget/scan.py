"""Best two donors (exact for N - 1 <= TRIO_SCAN_CANDIDATE_CAP; top-M pruned above), dyad scan, transmission dynamics, and coherent-graph pair score.

The decision stage uses an empirical error model for exact pairs, counts and single
identities. Withholding is not negative evidence for parent count. The caller supplies
unphased, bin-local classes and the corresponding component trajectories in the same
track order. Unknown = -1.
"""

import math
from dataclasses import dataclass

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    D_DONOR_CHANGES,
    D_DONOR_HOMO,
    D_EXPOSED,
    D_FORCED_EXCHANGES,
    D_IDENTICAL,
    D_INCOMPATIBLE,
    D_KNOWN,
    D_LONGEST_TRACT,
    FLAT_REFERENCE_SAMPLES,
    FLAT_REUSE_WEIGHT,
    REUSE_SCALE,
    TRIO_SCAN_CANDIDATE_CAP,
    X_COPARENT_CONFLICT,
    X_COPARENT_VOTE,
    X_OPPORTUNITY,
    X_PAIR_COVERAGE,
    X_PAIR_ERROR,
    X_PAIR_EXCHANGE_DIFF,
    X_PAIR_FAMILY_VOTES,
    X_PAIR_GAP,
    X_PAIR_LONGEST_TRACT,
    X_PAIR_MIN_NOVELTY,
    X_PAIR_NOVELTY,
    X_PAIR_REPEAT,
    X_PAIR_REVERSE,
    X_PANEL_ERROR,
    X_PANEL_HET,
    X_PANEL_MASS,
    X_PANEL_MEAN_NOVELTY,
    X_PANEL_UNEXPLAINED,
    X_SINGLE_CHANGE_DIFF,
    X_SINGLE_CHANGE_RATIO,
    X_SINGLE_CHANGES,
    X_SINGLE_COVERAGE,
    X_SINGLE_DONOR,
    X_SINGLE_ERROR,
    X_SINGLE_EXCHANGE_DIFF,
    X_SINGLE_EXCHANGES,
    X_SINGLE_EXPOSED,
    X_SINGLE_FAMILY_VOTES,
    X_SINGLE_IDENTICAL,
    X_SINGLE_IN_BEST_PAIR,
    X_SINGLE_REV_EXCHANGES,
    X_SINGLE_REVERSE_SCORE,
    X_SINGLE_RUNNER,
    X_SINGLE_SCORE,
    X_SINGLE_TRACT,
    X_WIDTH,
)


@dataclass(frozen=True)
class Claims:
    kind: np.ndarray
    edges: np.ndarray
    scores: np.ndarray
    risks: np.ndarray
    indicators: np.ndarray
    second_set: np.ndarray
    set_risk: np.ndarray
    bins: int | None = None
    # Per child: candidate panel size, actually scored pairs and whether observed candidates were capped.
    search_counts: np.ndarray | None = None


TYPES = ("pair", "zero", "single", "partial", "unresolved")
# Base claims only. A released second_set updates the partial count to (2, 2).
BOUNDS = ((2, 2), (0, 0), (1, 1), (1, 2), (0, 2))

EXTRA = (
    "support raw_error shared parent_het focal_het usable inherited free inherited_reverse "
    "free_reverse donor_change child_change both_adjust simultaneous parent_only residual bothforced "
    "forced_chrom clear_chrom inherited_chrom coverage_chrom residual_chrom orphan overlap_sibling "
    "incoming outgoing repeated partners "
).split()


@kernel(overloads=OVERLOADS["scan.popcount"], cache=True, nogil=True)
def popcount(v):
    v -= (v >> np.uint64(1)) & np.uint64(0x5555555555555555)
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (v * np.uint64(0x0101010101010101)) >> np.uint64(56)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _set_bit_range(arr, s, e):
    """Set bits [s, e) in a uint64 bitset word array (s < e)."""
    ws = s >> 6
    we = (e - 1) >> 6
    bs = np.uint64(s & 63)
    be = np.uint64((e - 1) & 63)
    all1 = np.uint64(0xFFFFFFFFFFFFFFFF)
    lo_mask = all1 << bs
    hi_mask = all1 >> (np.uint64(63) - be)
    if ws == we:
        arr[ws] |= lo_mask & hi_mask
    else:
        arr[ws] |= lo_mask
        for w in range(ws + 1, we):
            arr[w] = all1
        arr[we] |= hi_mask


_ANCHOR_TILE = 64


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def proposal_weight(pair, w, i, j):
    return w[i] if (pair[i, 0] == j or pair[i, 1] == j) else 0.0


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _oriented_compat(d, c, j, v, b_safe):
    """Unweighted oriented single-donor compatibility (shared by scan and observed)."""
    use = v / b_safe
    u = (d[j, c, D_DONOR_CHANGES] - d[c, j, D_DONOR_CHANGES]) / 2.0
    w = d[c, j, D_FORCED_EXCHANGES] - d[j, c, D_FORCED_EXCHANGES]
    orientation = 1.0 / (1.0 + math.exp(min(700.0, -0.5 * u - 0.5 * w)))
    rate = (d[c, j, D_INCOMPATIBLE] + 0.5) / (v + 1.0)
    return math.exp(-32 * rate - 32 * d[c, j, D_LONGEST_TRACT] / v) * orientation * use


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _oriented_log_compat(d, c, j, v, b_safe):
    """Overflow/underflow-safe log of ``_oriented_compat`` plus ``-log(orientation)``."""
    u = (d[j, c, D_DONOR_CHANGES] - d[c, j, D_DONOR_CHANGES]) / 2.0
    w = d[c, j, D_FORCED_EXCHANGES] - d[j, c, D_FORCED_EXCHANGES]
    z = -0.5 * u - 0.5 * w
    neg_log_orient = (z + math.log1p(math.exp(-z))) if z > 0.0 else math.log1p(math.exp(z))
    rate = (d[c, j, D_INCOMPATIBLE] + 0.5) / (v + 1.0)
    return -32.0 * rate - 32.0 * (d[c, j, D_LONGEST_TRACT] / v) - neg_log_orient + math.log(v / b_safe), neg_log_orient


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _worse_oriented(sa, ja, sb, jb):
    return sa < sb or (sa == sb and ja > jb)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _worse_unoriented(ra, ta, oa, va, ja, rb, tb, ob, vb, jb):
    if ra != rb:
        return ra > rb
    if ta != tb:
        return ta > tb
    if oa != ob:
        return oa > ob
    if va != vb:
        return va < vb
    return ja > jb


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _heapsort_i32(arr, m):
    """In-place ascending heapsort on ``arr[:m]`` in ``O(m log m)`` time."""
    for start in range((m >> 1) - 1, -1, -1):
        root = start
        val = arr[root]
        while True:
            child = (root << 1) + 1
            if child >= m:
                break
            if child + 1 < m and arr[child] < arr[child + 1]:
                child += 1
            if val < arr[child]:
                arr[root] = arr[child]
                root = child
            else:
                break
        arr[root] = val
    for end in range(m - 1, 0, -1):
        val = arr[end]
        arr[end] = arr[0]
        root = 0
        while True:
            child = (root << 1) + 1
            if child >= end:
                break
            if child + 1 < end and arr[child] < arr[child + 1]:
                child += 1
            if val < arr[child]:
                arr[root] = arr[child]
                root = child
            else:
                break
        arr[root] = val


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _select_candidates(dyad, c, n, b_safe, cap):
    """Select up to ``cap`` observed candidate parents for ``c`` in ``O(N log cap)``, sorted ascending.

    Takes the top ``cap // 2`` by oriented compatibility (protecting true parents of prolific
    individuals from being crowded out by zero-error offspring) and fills remaining slots up to
    ``cap`` by lowest unoriented single-parent rate (protecting unoriented/reverse-looking/low-coverage
    parents). Never split a tied boundary group by name. Return the optimistic lower bound on the
    error of an unscored pair involving a member of a split final group (2 if none).
    """
    if cap <= 0:
        return np.empty(0, np.int32), 0, 2.0
    k1 = cap >> 1
    h1_s = np.empty(k1, np.float64)
    h1_j = np.empty(k1, np.int32)
    sz1 = 0
    if k1 > 0:
        for j in range(n):
            if j == c:
                continue
            v = dyad[c, j, D_KNOWN]
            if v == 0:
                continue
            sc, _ = _oriented_log_compat(dyad, c, j, v, b_safe)
            if sz1 < k1:
                pos = sz1
                sz1 += 1
                while pos > 0:
                    par = (pos - 1) >> 1
                    if _worse_oriented(sc, j, h1_s[par], h1_j[par]):
                        h1_s[pos] = h1_s[par]
                        h1_j[pos] = h1_j[par]
                        pos = par
                    else:
                        break
                h1_s[pos] = sc
                h1_j[pos] = np.int32(j)
            elif _worse_oriented(h1_s[0], h1_j[0], sc, j):
                pos = 0
                while True:
                    left = (pos << 1) + 1
                    if left >= sz1:
                        break
                    right = left + 1
                    worst = right if (right < sz1 and _worse_oriented(h1_s[right], h1_j[right], h1_s[left], h1_j[left])) else left
                    if _worse_oriented(h1_s[worst], h1_j[worst], sc, j):
                        h1_s[pos] = h1_s[worst]
                        h1_j[pos] = h1_j[worst]
                        pos = worst
                    else:
                        break
                h1_s[pos] = sc
                h1_j[pos] = np.int32(j)
        if sz1 < k1:
            cand = np.empty(sz1, np.int32)
            for i in range(sz1):
                cand[i] = h1_j[i]
            _heapsort_i32(cand, sz1)
            return cand, sz1, 2.0
        # If the oriented cutoff straddles a tie, let the second screen rank *all* its members.
        # Count in and out of the heap without relying on which sample indices won a tie.
        threshold = h1_s[0]
        n_equal = 0
        for j in range(n):
            v = dyad[c, j, D_KNOWN]
            if j != c and v > 0:
                sc, _ = _oriented_log_compat(dyad, c, j, v, b_safe)
                if sc == threshold:
                    n_equal += 1
        if n_equal > np.sum(h1_s == threshold):
            keep = 0
            for i in range(sz1):
                if h1_s[i] > threshold:
                    h1_j[keep] = h1_j[i]
                    keep += 1
            sz1 = keep
    k2 = cap - sz1
    h2_r = np.empty(k2, np.float64)
    h2_t = np.empty(k2, np.float64)
    h2_o = np.empty(k2, np.float64)
    h2_v = np.empty(k2, np.int32)
    h2_j = np.empty(k2, np.int32)
    sz2 = 0
    if k2 > 0:
        in_cand = np.zeros(n, np.uint8)
        for i in range(sz1):
            in_cand[h1_j[i]] = np.uint8(1)
        for j in range(n):
            if j == c or in_cand[j] != 0:
                continue
            v = dyad[c, j, D_KNOWN]
            if v == 0:
                continue
            rate = (dyad[c, j, D_INCOMPATIBLE] + 0.5) / (v + 1.0)
            tract = dyad[c, j, D_LONGEST_TRACT] / v
            _, neg_lo = _oriented_log_compat(dyad, c, j, v, b_safe)
            if sz2 < k2:
                pos = sz2
                sz2 += 1
                while pos > 0:
                    par = (pos - 1) >> 1
                    if _worse_unoriented(
                        rate, tract, neg_lo, v, j, h2_r[par], h2_t[par], h2_o[par], h2_v[par], h2_j[par]
                    ):
                        h2_r[pos] = h2_r[par]
                        h2_t[pos] = h2_t[par]
                        h2_o[pos] = h2_o[par]
                        h2_v[pos] = h2_v[par]
                        h2_j[pos] = h2_j[par]
                        pos = par
                    else:
                        break
                h2_r[pos] = rate
                h2_t[pos] = tract
                h2_o[pos] = neg_lo
                h2_v[pos] = v
                h2_j[pos] = np.int32(j)
            elif _worse_unoriented(h2_r[0], h2_t[0], h2_o[0], h2_v[0], h2_j[0], rate, tract, neg_lo, v, j):
                pos = 0
                while True:
                    left = (pos << 1) + 1
                    if left >= sz2:
                        break
                    right = left + 1
                    worst = left
                    if right < sz2 and _worse_unoriented(
                        h2_r[right], h2_t[right], h2_o[right], h2_v[right], h2_j[right],
                        h2_r[left], h2_t[left], h2_o[left], h2_v[left], h2_j[left],
                    ):
                        worst = right
                    if _worse_unoriented(
                        h2_r[worst], h2_t[worst], h2_o[worst], h2_v[worst], h2_j[worst],
                        rate, tract, neg_lo, v, j,
                    ):
                        h2_r[pos] = h2_r[worst]
                        h2_t[pos] = h2_t[worst]
                        h2_o[pos] = h2_o[worst]
                        h2_v[pos] = h2_v[worst]
                        h2_j[pos] = h2_j[worst]
                        pos = worst
                    else:
                        break
                h2_r[pos] = rate
                h2_t[pos] = tract
                h2_o[pos] = neg_lo
                h2_v[pos] = v
                h2_j[pos] = np.int32(j)
    bound = 2.0
    if sz2 == k2:
        # A final tie is indivisible. For any omitted member, at most v - incompatible bins
        # can agree with *any* other donor. Even if every other bin is missing, its smoothed
        # pair error is at least 0.5 / (1 + compatible). A competitive bound can cost recall
        # but must not turn a possibly tied winner into an apparently unique parent pair.
        r0, t0, o0, v0 = h2_r[0], h2_t[0], h2_o[0], h2_v[0]
        for i in range(sz2):
            in_cand[h2_j[i]] = np.uint8(1)
        for j in range(n):
            if j == c or in_cand[j] != 0 or dyad[c, j, D_KNOWN] != v0:
                continue
            incompatible = dyad[c, j, D_INCOMPATIBLE]
            if (incompatible + 0.5) / (v0 + 1.0) != r0 or dyad[c, j, D_LONGEST_TRACT] / v0 != t0:
                continue
            _, neg_lo = _oriented_log_compat(dyad, c, j, v0, b_safe)
            if neg_lo == o0:
                bound = 0.5 / (1.0 + v0 - incompatible)
                break
        if bound < 2.0:
            keep = 0
            for i in range(sz2):
                if h2_r[i] == r0 and h2_t[i] == t0 and h2_o[i] == o0 and h2_v[i] == v0:
                    continue
                h2_j[keep] = h2_j[i]
                keep += 1
            sz2 = keep
    m_c = sz1 + sz2
    cand = np.empty(m_c, np.int32)
    for i in range(sz1):
        cand[i] = h1_j[i]
    for i in range(sz2):
        cand[sz1 + i] = h2_j[i]
    _heapsort_i32(cand, m_c)
    return cand, m_c, bound


@kernel(overloads="i16[3]*2, i64[1]", cache=True, nogil=True)
def _build_rle(local, raw, ends):
    """Per-sample RLE within component boundaries for ``scan`` (preserves single-track hemi cells as (obs, -1), D09-21)."""
    n = local.shape[0]
    run_off = np.zeros(n + 1, np.int64)
    for i in range(n):
        cnt = np.int64(0)
        lo = 0
        for hi in ends:
            if hi <= lo:
                lo = hi
                continue
            pl0 = pl1 = pr0 = pr1 = np.int16(-2)
            for k in range(lo, hi):
                l0 = local[i, k, 0]
                l1 = local[i, k, 1]
                r0 = raw[i, k, 0]
                r1 = raw[i, k, 1]
                ok0 = (l0 >= 0) and (r0 >= 0)
                ok1 = (l1 >= 0) and (r1 >= 0)
                if ok0 and ok1:
                    cl0, cl1, cr0, cr1 = l0, l1, r0, r1
                elif ok0:
                    cl0, cl1, cr0, cr1 = l0, np.int16(-1), r0, np.int16(-1)
                elif ok1:
                    cl0, cl1, cr0, cr1 = l1, np.int16(-1), r1, np.int16(-1)
                else:
                    cl0 = cl1 = cr0 = cr1 = np.int16(-1)
                if k == lo or cl0 != pl0 or cl1 != pl1 or cr0 != pr0 or cr1 != pr1:
                    cnt += 1
                    pl0, pl1, pr0, pr1 = cl0, cl1, cr0, cr1
            lo = hi
        run_off[i + 1] = run_off[i] + cnt
    tot = run_off[n]
    r_end = np.empty(tot, np.int32)
    r_comp = np.empty(tot, np.int32)
    r_l0 = np.empty(tot, np.int16)
    r_l1 = np.empty(tot, np.int16)
    r_r0 = np.empty(tot, np.int16)
    r_r1 = np.empty(tot, np.int16)
    obs_cnt = np.zeros(n, np.int32)
    for i in range(n):
        pos = run_off[i] - 1
        cnt_obs = 0
        lo = 0
        for cid in range(len(ends)):
            hi = ends[cid]
            if hi <= lo:
                lo = hi
                continue
            pl0 = pl1 = pr0 = pr1 = np.int16(-2)
            for k in range(lo, hi):
                l0 = local[i, k, 0]
                l1 = local[i, k, 1]
                r0 = raw[i, k, 0]
                r1 = raw[i, k, 1]
                ok0 = (l0 >= 0) and (r0 >= 0)
                ok1 = (l1 >= 0) and (r1 >= 0)
                if ok0 and ok1:
                    cl0, cl1, cr0, cr1 = l0, l1, r0, r1
                elif ok0:
                    cl0, cl1, cr0, cr1 = l0, np.int16(-1), r0, np.int16(-1)
                elif ok1:
                    cl0, cl1, cr0, cr1 = l1, np.int16(-1), r1, np.int16(-1)
                else:
                    cl0 = cl1 = cr0 = cr1 = np.int16(-1)
                if cl0 >= 0:
                    cnt_obs += 1
                if k == lo or cl0 != pl0 or cl1 != pl1 or cr0 != pr0 or cr1 != pr1:
                    pos += 1
                    r_comp[pos] = cid
                    r_l0[pos] = cl0
                    r_l1[pos] = cl1
                    r_r0[pos] = cr0
                    r_r1[pos] = cr1
                    pl0, pl1, pr0, pr1 = cl0, cl1, cr0, cr1
                r_end[pos] = k + 1
            lo = hi
        obs_cnt[i] = cnt_obs
    return run_off, r_end, r_comp, r_l0, r_l1, r_r0, r_r1, obs_cnt


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _accumulate_dyad(r_end, r_comp, r_l0, r_l1, r_r0, r_r1, c_lo, c_hi, p_lo, p_hi, dyad, c, p, m0p, m1p, m2p, write_masks):
    """Merge-walk RLE streams of ``(c, p)``, storing ``dyad[c, p]`` and optionally filling bitmasks."""
    ic = c_lo
    ip = p_lo
    s = 0
    cur_comp = -1
    old = -1
    pa = -1
    pb = -1
    run = 0
    trio_known = 0
    d_known = 0
    d_incomp = 0
    d_ident = 0
    d_homo = 0
    d_exp = 0
    d_dchg = 0
    d_fex = 0
    d_long = 0
    while ic < c_hi and ip < p_hi:
        ec = r_end[ic]
        ep = r_end[ip]
        e = ec if ec < ep else ep
        cid = r_comp[ic]
        if cid != cur_comp:
            cur_comp = cid
            old = -1
            pa = -1
            pb = -1
            run = 0
        x = r_l0[ic]
        a = r_l0[ip]
        d0 = r_l1[ip]
        if x >= 0 and a >= 0 and d0 >= 0:
            y = r_l1[ic]
            seg_len = e - s
            trio_known += seg_len
            if y >= 0:
                l = x == a or x == d0
                r = y == a or y == d0
                if write_masks:
                    _set_bit_range(m0p, s, e)
                    if l:
                        _set_bit_range(m1p, s, e)
                    if r:
                        _set_bit_range(m2p, s, e)
                d_known += seg_len
                if (x == a and y == d0) or (y == a and x == d0):
                    d_ident += seg_len
                if a == d0:
                    d_homo += seg_len
                if l != r:
                    d_exp += seg_len
                if l or r:
                    # Mirror-symmetric RLE-invariant Kadane / Smith-Waterman gapped tract (D09-15):
                    # max_{i<=j} (#incomp[i..j] - 4 * #compat[i..j]) within each component is exact L
                    # on contiguous tracts, avoids the L -> L/2 single-bin cliff, keeps dispersed
                    # single-bin errors at 1, and is strictly invariant under chromosome reversal.
                    if run > 0:
                        dec = 4 * seg_len
                        run = run - dec if run > dec else 0
                else:
                    run += seg_len
                    d_incomp += seg_len
                    if run > d_long:
                        d_long = run
                u = r_r0[ip]
                v = r_r1[ip]
                sa = u if u <= v else v
                sb = v if u <= v else u
                if sa != pa or sb != pb:
                    if pa >= 0:
                        d_dchg += 1
                    old = -1
                    pa = sa
                    pb = sb
                if a != d0 and l != r:
                    h0 = x if l else y
                    hit = u if h0 == a else v
                    if old >= 0 and hit != old:
                        d_fex += 1
                    old = hit
            elif write_masks:
                # Single-track hemizygous child cell (x, -1) vs diploid parent (a, d0) (D09-21):
                # trio (p, q) matches iff at least one diploid parent carries x -> (m1p & m2q) | (m2p & m1q) == m1p | m1q.
                _set_bit_range(m0p, s, e)
                if x == a or x == d0:
                    _set_bit_range(m1p, s, e)
                _set_bit_range(m2p, s, e)
        s = e
        if ec == e:
            ic += 1
        if ep == e:
            ip += 1
    if d_long > d_incomp:
        d_long = d_incomp
    dyad[c, p, D_KNOWN] = d_known
    dyad[c, p, D_INCOMPATIBLE] = d_incomp
    dyad[c, p, D_IDENTICAL] = d_ident
    dyad[c, p, D_DONOR_HOMO] = d_homo
    dyad[c, p, D_EXPOSED] = d_exp
    dyad[c, p, D_DONOR_CHANGES] = d_dchg
    dyad[c, p, D_FORCED_EXCHANGES] = d_fex
    dyad[c, p, D_LONGEST_TRACT] = d_long
    return trio_known


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _hemi_overlap_count(r_end, r_l0, r_l1, c_lo, c_hi, p_lo, p_hi):
    """Count hemizygous child bins ``(x, -1)`` where candidate parent ``p`` is diploid-observed."""
    ic = c_lo
    ip = p_lo
    s = 0
    h_cnt = 0
    while ic < c_hi and ip < p_hi:
        ec = r_end[ic]
        ep = r_end[ip]
        e = ec if ec < ep else ep
        if r_l0[ic] >= 0 and r_l1[ic] < 0 and r_l0[ip] >= 0 and r_l1[ip] >= 0:
            h_cnt += e - s
        s = e
        if ec == e:
            ic += 1
        if ep == e:
            ip += 1
    return h_cnt


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _fill_pair_masks(r_end, r_l0, r_l1, c_lo, c_hi, p_lo, p_hi, m0, m1, m2):
    """Populate pre-zeroed ``(joint_obs, left_hit, right_hit)`` bitmasks for ``(c, p)`` (supports hemi child cells, D09-21)."""
    ic = c_lo
    ip = p_lo
    s = 0
    while ic < c_hi and ip < p_hi:
        ec = r_end[ic]
        ep = r_end[ip]
        e = ec if ec < ep else ep
        x = r_l0[ic]
        a = r_l0[ip]
        d0 = r_l1[ip]
        if x >= 0 and a >= 0 and d0 >= 0:
            y = r_l1[ic]
            _set_bit_range(m0, s, e)
            if x == a or x == d0:
                _set_bit_range(m1, s, e)
            if y >= 0:
                if y == a or y == d0:
                    _set_bit_range(m2, s, e)
            else:
                _set_bit_range(m2, s, e)
        s = e
        if ec == e:
            ic += 1
        if ep == e:
            ip += 1


@kernel(
    overloads="i64*4, i32[1], i64[1], i32[1]*2, i16[1]*4, i32[3], i32[2], f64[1]*2, f64[2], f64[1]*2, i32[2]*2",
    cache=True,
    nogil=True,
)
def _scan_exact_row(
    c,
    n,
    bins,
    n_words,
    obs_cnt,
    run_off,
    r_end,
    r_comp,
    r_l0,
    r_l1,
    r_r0,
    r_r1,
    dyad,
    pair,
    best,
    second,
    containing,
    overlap,
    mismatch,
    residual,
    callable_bins,
):
    """Exact single-pass fused dyad + pair scan for focal sample ``c``."""
    c_obs = obs_cnt[c]
    c_lo = run_off[c]
    c_hi = run_off[c + 1]
    masks0 = np.zeros((n, n_words), np.uint64)
    masks1 = np.zeros((n, n_words), np.uint64)
    masks2 = np.zeros((n, n_words), np.uint64)
    full_obs = np.zeros(n, np.bool_)
    for p in range(n):
        if c == p:
            continue
        dk = _accumulate_dyad(
            r_end, r_comp, r_l0, r_l1, r_r0, r_r1, c_lo, c_hi, run_off[p], run_off[p + 1],
            dyad, c, p, masks0[p], masks1[p], masks2[p], True,
        )
        full_obs[p] = dk == c_obs
    # The identity of the best two rows and the best row containing
    # each possible donor suffice for all reverse and competitor terms.
    # Accepted best must be unique. No donor may be its own target.
    seen = np.zeros(n, np.bool_)
    scored = 0
    for p in range(n):
        if p == c:
            continue
        fp = full_obs[p]
        lp_tr = dyad[c, p, D_LONGEST_TRACT]
        m0p = masks0[p]
        m1p = masks1[p]
        m2p = masks2[p]
        for q in range(p):
            if q == c:
                continue
            m1q = masks1[q]
            m2q = masks2[q]
            correct = np.int64(0)
            if fp and full_obs[q]:
                known = np.int64(c_obs)
                for w in range(n_words):
                    correct += np.int64(popcount((m1p[w] & m2q[w]) | (m2p[w] & m1q[w])))
            else:
                m0q = masks0[q]
                known = np.int64(0)
                for w in range(n_words):
                    known += np.int64(popcount(m0p[w] & m0q[w]))
                    correct += np.int64(popcount((m1p[w] & m2q[w]) | (m2p[w] & m1q[w])))
            if known == 0:
                # Skip 0-overlap comparators rather than zeroing callable_bins/residual (A26-04):
                # KIND_PARTIAL asserts (1, 2) parents without universal exclusion of silent samples;
                # zeroing here trips graph_release's CO_CALLABLE <= 0 gate and wipes out true
                # KIND_PARTIAL calls cohort-wide whenever any 0-bin sample sits in the VCF.
                # Universal-exclusion claims (KIND_ZERO, KIND_SINGLE) enforce silence separately.
                continue
            scored += 1
            seen[p] = True
            seen[q] = True
            mis = max(0, known - correct - lp_tr - dyad[c, q, D_LONGEST_TRACT])
            residual[c, p] = min(residual[c, p], mis)
            residual[c, q] = min(residual[c, q], mis)
            callable_bins[c, p] = min(callable_bins[c, p], known)
            callable_bins[c, q] = min(callable_bins[c, q], known)
            rate = (known - correct + 0.5) / (known + 1.0)
            if rate < best[c]:
                second[c] = best[c]
                best[c] = rate
                overlap[c] = known / bins
                mismatch[c] = (known - correct) / known
                pair[c, 0], pair[c, 1] = p, q
            elif rate < second[c]:
                second[c] = rate
            containing[c, p] = min(containing[c, p], rate)
            containing[c, q] = min(containing[c, q], rate)
    for p in range(n):
        if not seen[p]:
            residual[c, p] = 0
            callable_bins[c, p] = 0
    if second[c] >= 2 or best[c] == second[c]:
        pair[c, 0] = pair[c, 1] = -1
        overlap[c] = 0.0
        mismatch[c] = 0.0
    return scored


@kernel(overloads="i64*2, i64[1], i32[1]*2, i16[1]*4, i32[3]", cache=True, nogil=True)
def _scan_phase1_row(c, n, run_off, r_end, r_comp, r_l0, r_l1, r_r0, r_r1, dyad):
    """Phase-1 ordered dyad accumulation for focal sample ``c``."""
    c_lo = run_off[c]
    c_hi = run_off[c + 1]
    empty_m = np.empty(0, np.uint64)
    for p in range(n):
        if c == p:
            continue
        _accumulate_dyad(
            r_end, r_comp, r_l0, r_l1, r_r0, r_r1, c_lo, c_hi, run_off[p], run_off[p + 1],
            dyad, c, p, empty_m, empty_m, empty_m, False,
        )


@kernel(
    overloads="i64*6, i32[1], i64[1], i32[1], i16[1]*2, i32[3], i32[2], f64[1]*2, f64[2], f64[1]*2, i32[2]*2",
    cache=True,
    nogil=True,
)
def _scan_phase2_row(
    c,
    n,
    bins,
    n_words,
    b_safe,
    cap,
    obs_cnt,
    run_off,
    r_end,
    r_l0,
    r_l1,
    dyad,
    pair,
    best,
    second,
    containing,
    overlap,
    mismatch,
    residual,
    callable_bins,
):
    """Phase-2 top-M candidate selection and pair scoring for focal sample ``c``."""
    c_obs = obs_cnt[c]
    if c_obs == 0:
        return 0, 0
    cand, m_c, bound = _select_candidates(dyad, c, n, b_safe, cap)
    if cap <= 0:
        return 0, 0
    c_lo = run_off[c]
    c_hi = run_off[c + 1]
    c_dip = 0
    s_d = 0
    for ri in range(c_lo, c_hi):
        e_d = r_end[ri]
        if r_l0[ri] >= 0 and r_l1[ri] >= 0:
            c_dip += e_d - s_d
        s_d = e_d
    c_hemi = c_obs - c_dip
    if m_c < 2 and (bound >= 2.0 or cap <= 2) and (c_hemi == 0 or cap < 3):
        best[c] = bound  # observed() can still test a singleton's exact containing score
        return m_c, 0
    scored = 0
    masks0 = np.zeros((m_c, n_words), np.uint64)
    masks1 = np.zeros((m_c, n_words), np.uint64)
    masks2 = np.zeros((m_c, n_words), np.uint64)
    full_i = np.zeros(m_c, np.bool_)
    tr_i = np.empty(m_c, np.int32)
    dk_i = np.empty(m_c, np.int32)
    inc_i = np.empty(m_c, np.int32)
    for ii in range(m_c):
        p = cand[ii]
        dk_p = dyad[c, p, D_KNOWN]
        dk_i[ii] = dk_p
        inc_i[ii] = dyad[c, p, D_INCOMPATIBLE]
        full_i[ii] = (c_hemi == 0) and (dk_p == c_obs)
        tr_i[ii] = dyad[c, p, D_LONGEST_TRACT]
        _fill_pair_masks(r_end, r_l0, r_l1, c_lo, c_hi, run_off[p], run_off[p + 1], masks0[ii], masks1[ii], masks2[ii])
    seen_i = np.zeros(m_c, np.bool_)
    res_i = np.full(m_c, bins, np.int32)
    cal_i = np.full(m_c, bins, np.int32)
    con_i = np.full(m_c, 2.0, np.float64)
    for ii in range(m_c):
        p = cand[ii]
        fp = full_i[ii]
        lp_tr = tr_i[ii]
        m0p = masks0[ii]
        m1p = masks1[ii]
        m2p = masks2[ii]
        for jj in range(ii):
            q = cand[jj]
            m1q = masks1[jj]
            m2q = masks2[jj]
            correct = np.int64(0)
            if fp and full_i[jj]:
                known = np.int64(c_obs)
                for w in range(n_words):
                    correct += np.int64(popcount((m1p[w] & m2q[w]) | (m2p[w] & m1q[w])))
            else:
                m0q = masks0[jj]
                known = np.int64(0)
                for w in range(n_words):
                    known += np.int64(popcount(m0p[w] & m0q[w]))
                    correct += np.int64(popcount((m1p[w] & m2q[w]) | (m2p[w] & m1q[w])))
            if known == 0:
                continue
            scored += 1
            seen_i[ii] = True
            seen_i[jj] = True
            mis = max(0, known - correct - lp_tr - tr_i[jj])
            if mis < res_i[ii]:
                res_i[ii] = mis
            if mis < res_i[jj]:
                res_i[jj] = mis
            if known < cal_i[ii]:
                cal_i[ii] = known
            if known < cal_i[jj]:
                cal_i[jj] = known
            rate = (known - correct + 0.5) / (known + 1.0)
            if rate < best[c]:
                second[c] = best[c]
                best[c] = rate
                overlap[c] = known / bins
                mismatch[c] = (known - correct) / known
                pair[c, 0] = p if p > q else q
                pair[c, 1] = q if p > q else p
            elif rate < second[c]:
                second[c] = rate
            if rate < con_i[ii]:
                con_i[ii] = rate
            if rate < con_i[jj]:
                con_i[jj] = rate
    # Exact branch-and-bound + boundary-tie expansion (D09-02 + D09-21):
    # Never wipe a uniquely optimal pair via an overly pessimistic rank-cap tie bound,
    # prune continuously via lb_j < second[c] (no 0.25 cliff), keep worst-case O(N log extra_cap)
    # selection via bounded max-heap, and preserve sound hemi-adjusted bounds when c_hemi > 0.
    rem_bound = 2.0
    n_ext_scored = 0
    if cap >= 3:
        in_cand = np.zeros(n, np.uint8)
        for ii in range(m_c):
            in_cand[cand[ii]] = np.uint8(1)
        hemi_k = np.zeros(n if c_hemi > 0 else 1, np.int32)
        max_dk = 0
        min_dk_eff = c_dip
        n_excl_obs = 0
        for j in range(n):
            if j == c:
                continue
            dk_j = dyad[c, j, D_KNOWN]
            if dk_j > 0:
                if dk_j > max_dk:
                    max_dk = dk_j
                k_max_j = dk_j + c_hemi
                if k_max_j > c_obs:
                    k_max_j = c_obs
                if 0.5 / (k_max_j + 1.0) < second[c] and dk_j < min_dk_eff:
                    min_dk_eff = dk_j
                if in_cand[j] == 0:
                    n_excl_obs += 1
            elif c_hemi > 0:
                hj = _hemi_overlap_count(r_end, r_l0, r_l1, c_lo, c_hi, run_off[j], run_off[j + 1])
                if hj > 0:
                    hemi_k[j] = hj
                    n_excl_obs += 1
                    if 0.5 / (hj + 1.0) < second[c]:
                        min_dk_eff = 0
        if n_excl_obs > 0:
            extra_cap = cap if cap > 256 else 256
            h_cap = n_excl_obs if n_excl_obs < extra_cap else extra_cap
            h_e = np.empty(h_cap, np.int32)
            h_lb = np.empty(h_cap, np.float64)
            n_use = 0
            n_ext = 0
            min_evicted_lb = 2.0
            for j in range(n):
                if j == c or in_cand[j] != 0:
                    continue
                dk_j = dyad[c, j, D_KNOWN]
                if dk_j > 0:
                    inc_j = dyad[c, j, D_INCOMPATIBLE]
                    x_star = c_dip - inc_j
                    if x_star < min_dk_eff:
                        x_star = min_dk_eff
                    if x_star > c_dip:
                        x_star = c_dip
                    m_lb = inc_j - (c_dip - x_star)
                    if m_lb < 0:
                        m_lb = 0
                    k_ub = (dk_j if dk_j < x_star else x_star) + c_hemi
                    if k_ub > c_obs:
                        k_ub = c_obs
                    lb_j = (m_lb + 0.5) / (k_ub + 1.0)
                elif c_hemi > 0 and hemi_k[j] > 0:
                    lb_j = 0.5 / (hemi_k[j] + 1.0)
                else:
                    continue
                if lb_j < second[c]:
                    n_ext += 1
                    if n_use < h_cap:
                        pos = n_use
                        n_use += 1
                        while pos > 0:
                            par = (pos - 1) >> 1
                            if lb_j > h_lb[par] or (lb_j == h_lb[par] and j > h_e[par]):
                                h_lb[pos] = h_lb[par]
                                h_e[pos] = h_e[par]
                                pos = par
                            else:
                                break
                        h_lb[pos] = lb_j
                        h_e[pos] = np.int32(j)
                    elif lb_j < h_lb[0]:
                        if h_lb[0] < min_evicted_lb:
                            min_evicted_lb = h_lb[0]
                        pos = 0
                        while True:
                            left = (pos << 1) + 1
                            if left >= n_use:
                                break
                            right = left + 1
                            worst = left
                            if right < n_use and (
                                h_lb[right] > h_lb[left]
                                or (h_lb[right] == h_lb[left] and h_e[right] > h_e[left])
                            ):
                                worst = right
                            if h_lb[worst] > lb_j or (h_lb[worst] == lb_j and h_e[worst] > j):
                                h_lb[pos] = h_lb[worst]
                                h_e[pos] = h_e[worst]
                                pos = worst
                            else:
                                break
                        h_lb[pos] = lb_j
                        h_e[pos] = np.int32(j)
                    else:
                        if lb_j < min_evicted_lb:
                            min_evicted_lb = lb_j
            if n_use > 0:
                # Extract retained candidates in ascending lower-bound order in O(n_use log n_use).
                for end_h in range(n_use - 1, 0, -1):
                    v_lb = h_lb[end_h]
                    v_e = h_e[end_h]
                    h_lb[end_h] = h_lb[0]
                    h_e[end_h] = h_e[0]
                    pos = 0
                    while True:
                        left = (pos << 1) + 1
                        if left >= end_h:
                            break
                        right = left + 1
                        worst = left
                        if right < end_h and (
                            h_lb[right] > h_lb[left]
                            or (h_lb[right] == h_lb[left] and h_e[right] > h_e[left])
                        ):
                            worst = right
                        if h_lb[worst] > v_lb or (h_lb[worst] == v_lb and h_e[worst] > v_e):
                            h_lb[pos] = h_lb[worst]
                            h_e[pos] = h_e[worst]
                            pos = worst
                        else:
                            break
                    h_lb[pos] = v_lb
                    h_e[pos] = v_e
                extra = h_e
                extra_lb = h_lb
                em0 = np.zeros((n_use, n_words), np.uint64)
                em1 = np.zeros((n_use, n_words), np.uint64)
                em2 = np.zeros((n_use, n_words), np.uint64)
                efull = np.zeros(n_use, np.bool_)
                eactive = np.zeros(n_use, np.bool_)
                etr = np.empty(n_use, np.int32)
                edk = np.zeros(n_use, np.int32)
                einc = np.zeros(n_use, np.int32)
                eseen = np.zeros(n_use, np.bool_)
                eres = np.full(n_use, bins, np.int32)
                ecal = np.full(n_use, bins, np.int32)
                econ = np.full(n_use, 2.0, np.float64)
                max_trio_k = max_dk + c_hemi
                if max_trio_k > c_obs:
                    max_trio_k = c_obs
                floor_rate = 0.5 / (max_trio_k + 1.0) if max_trio_k > 0 else 2.0
                hit_floor_tie = False
                for ei in range(n_use):
                    if extra_lb[ei] >= second[c]:
                        break
                    q = extra[ei]
                    dk_q = dyad[c, q, D_KNOWN]
                    inc_q = dyad[c, q, D_INCOMPATIBLE]
                    miss_dip_q = c_dip - dk_q
                    edk[ei] = dk_q
                    einc[ei] = inc_q
                    efull[ei] = (c_hemi == 0) and (dk_q == c_obs)
                    etr[ei] = dyad[c, q, D_LONGEST_TRACT]
                    _fill_pair_masks(
                        r_end, r_l0, r_l1, c_lo, c_hi, run_off[q], run_off[q + 1], em0[ei], em1[ei], em2[ei]
                    )
                    eactive[ei] = True
                    n_ext_scored += 1
                    fq = efull[ei]
                    lq_tr = etr[ei]
                    m0q = em0[ei]
                    m1q = em1[ei]
                    m2q = em2[ei]
                    for ii in range(m_c):
                        dk_p = dk_i[ii]
                        ub_k = (dk_p if dk_p < dk_q else dk_q) + c_hemi
                        if ub_k > c_obs:
                            ub_k = c_obs
                        lb_m1 = inc_i[ii] - miss_dip_q
                        lb_m2 = inc_q - (c_dip - dk_p)
                        lb_m = lb_m1 if lb_m1 > lb_m2 else lb_m2
                        if lb_m < 0:
                            lb_m = 0
                        if (lb_m + 0.5) / (ub_k + 1.0) >= second[c]:
                            continue
                        p = cand[ii]
                        m1p = masks1[ii]
                        m2p = masks2[ii]
                        correct = np.int64(0)
                        if full_i[ii] and fq:
                            known = np.int64(c_obs)
                            for w in range(n_words):
                                correct += np.int64(popcount((m1p[w] & m2q[w]) | (m2p[w] & m1q[w])))
                        else:
                            m0p = masks0[ii]
                            known = np.int64(0)
                            for w in range(n_words):
                                known += np.int64(popcount(m0p[w] & m0q[w]))
                                correct += np.int64(popcount((m1p[w] & m2q[w]) | (m2p[w] & m1q[w])))
                        if known == 0:
                            continue
                        scored += 1
                        seen_i[ii] = True
                        eseen[ei] = True
                        mis = max(0, known - correct - tr_i[ii] - lq_tr)
                        if mis < res_i[ii]:
                            res_i[ii] = mis
                        if mis < eres[ei]:
                            eres[ei] = mis
                        if known < cal_i[ii]:
                            cal_i[ii] = known
                        if known < ecal[ei]:
                            ecal[ei] = known
                        rate = (known - correct + 0.5) / (known + 1.0)
                        if rate < best[c]:
                            second[c] = best[c]
                            best[c] = rate
                            overlap[c] = known / bins
                            mismatch[c] = (known - correct) / known
                            pair[c, 0] = p if p > q else q
                            pair[c, 1] = q if p > q else p
                        elif rate < second[c]:
                            second[c] = rate
                        if rate < con_i[ii]:
                            con_i[ii] = rate
                        if rate < econ[ei]:
                            econ[ei] = rate
                    for ej in range(ei):
                        if not eactive[ej]:
                            continue
                        dk_p = edk[ej]
                        ub_k = (dk_p if dk_p < dk_q else dk_q) + c_hemi
                        if ub_k > c_obs:
                            ub_k = c_obs
                        lb_m1 = einc[ej] - miss_dip_q
                        lb_m2 = inc_q - (c_dip - dk_p)
                        lb_m = lb_m1 if lb_m1 > lb_m2 else lb_m2
                        if lb_m < 0:
                            lb_m = 0
                        if (lb_m + 0.5) / (ub_k + 1.0) >= second[c]:
                            continue
                        p = extra[ej]
                        m1p = em1[ej]
                        m2p = em2[ej]
                        correct = np.int64(0)
                        if efull[ej] and fq:
                            known = np.int64(c_obs)
                            for w in range(n_words):
                                correct += np.int64(popcount((m1p[w] & m2q[w]) | (m2p[w] & m1q[w])))
                        else:
                            m0p = em0[ej]
                            known = np.int64(0)
                            for w in range(n_words):
                                known += np.int64(popcount(m0p[w] & m0q[w]))
                                correct += np.int64(popcount((m1p[w] & m2q[w]) | (m2p[w] & m1q[w])))
                        if known == 0:
                            continue
                        scored += 1
                        eseen[ej] = True
                        eseen[ei] = True
                        mis = max(0, known - correct - etr[ej] - lq_tr)
                        if mis < eres[ej]:
                            eres[ej] = mis
                        if mis < eres[ei]:
                            eres[ei] = mis
                        if known < ecal[ej]:
                            ecal[ej] = known
                        if known < ecal[ei]:
                            ecal[ei] = known
                        rate = (known - correct + 0.5) / (known + 1.0)
                        if rate < best[c]:
                            second[c] = best[c]
                            best[c] = rate
                            overlap[c] = known / bins
                            mismatch[c] = (known - correct) / known
                            pair[c, 0] = p if p > q else q
                            pair[c, 1] = q if p > q else p
                        elif rate < second[c]:
                            second[c] = rate
                        if rate < econ[ej]:
                            econ[ej] = rate
                        if rate < econ[ei]:
                            econ[ei] = rate
                    if best[c] == second[c] and best[c] <= floor_rate + 1.0e-15:
                        hit_floor_tie = True
                        break
                for ei in range(n_use):
                    if eseen[ei]:
                        q = extra[ei]
                        containing[c, q] = econ[ei]
                        residual[c, q] = eres[ei]
                        callable_bins[c, q] = ecal[ei]
                if n_ext > n_use and not hit_floor_tie:
                    if min_evicted_lb < rem_bound:
                        rem_bound = min_evicted_lb
    elif bound < 2.0:
        rem_bound = bound
    for ii in range(m_c):
        if seen_i[ii]:
            p = cand[ii]
            containing[c, p] = con_i[ii]
            residual[c, p] = res_i[ii]
            callable_bins[c, p] = cal_i[ii]
    if second[c] >= 2.0 or best[c] == second[c] or best[c] >= rem_bound:
        pair[c, 0] = pair[c, 1] = -1
        best[c] = min(best[c], rem_bound)
        overlap[c] = 0.0
        mismatch[c] = 0.0
    elif rem_bound < second[c]:
        second[c] = rem_bound
    return m_c + n_ext_scored, scored


@kernel(
    overloads="i64*4, i32[1]*5, i64[1], i32[1], i16[1]*2, i32[3], u64[2], f64[2], i32[2]*2",
    cache=True,
    nogil=True,
)
def _scan_anchor_tile(
    ti,
    n,
    bins,
    n_words,
    tile_f,
    tile_lo,
    tile_hi,
    anc_idx,
    obs_cnt,
    run_off,
    r_end,
    r_l0,
    r_l1,
    dyad,
    obs_mask,
    containing,
    residual,
    callable_bins,
):
    """Phase-3 exact anchor refinement for one focal-sample anchor tile ``ti``."""
    f = tile_f[ti]
    t_lo = tile_lo[ti]
    t_len = tile_hi[ti] - t_lo
    f_obs = obs_cnt[f]
    f_lo = run_off[f]
    f_hi = run_off[f + 1]
    f_dip = 0
    s_fd = 0
    for ri in range(f_lo, f_hi):
        e_fd = r_end[ri]
        if r_l0[ri] >= 0 and r_l1[ri] >= 0:
            f_dip += e_fd - s_fd
        s_fd = e_fd
    f_hemi = f_obs - f_dip
    am0 = np.zeros((t_len, n_words), np.uint64)
    am1 = np.zeros((t_len, n_words), np.uint64)
    am2 = np.zeros((t_len, n_words), np.uint64)
    a_ids = np.empty(t_len, np.int32)
    a_has = np.zeros(t_len, np.bool_)
    a_full = np.zeros(t_len, np.bool_)
    a_dk = np.zeros(t_len, np.int32)
    a_inc = np.zeros(t_len, np.int32)
    a_tr = np.zeros(t_len, np.int32)
    a_seen = np.zeros(t_len, np.bool_)
    a_rate = np.full(t_len, 2.0, np.float64)
    a_mis = np.full(t_len, bins, np.int32)
    a_known = np.full(t_len, bins, np.int32)
    need_masks = np.zeros(t_len, np.bool_)
    need_known = np.zeros(t_len, np.bool_)
    any_has = False
    for t in range(t_len):
        a = anc_idx[t_lo + t]
        a_ids[t] = a
        dk_a = dyad[f, a, D_KNOWN]
        has_a = dk_a > 0 or (
            f_hemi > 0 and _hemi_overlap_count(r_end, r_l0, r_l1, f_lo, f_hi, run_off[a], run_off[a + 1]) > 0
        )
        if has_a:
            a_has[t] = True
            any_has = True
            a_dk[t] = dk_a
            a_inc[t] = dyad[f, a, D_INCOMPATIBLE]
            a_full[t] = (f_hemi == 0) and (dk_a == f_obs)
            a_tr[t] = dyad[f, a, D_LONGEST_TRACT]
            # Seed with phase-2 best (exact iff containing[f, a] < 2.0 since rate < 1.0 when seen).
            if containing[f, a] < 2.0:
                a_seen[t] = True
                a_rate[t] = containing[f, a]
                a_mis[t] = residual[f, a]
                a_known[t] = callable_bins[f, a]
            _fill_pair_masks(r_end, r_l0, r_l1, f_lo, f_hi, run_off[a], run_off[a + 1], am0[t], am1[t], am2[t])
    if any_has and f_obs > 0:
        qm0 = np.empty(n_words, np.uint64)
        qm1 = np.empty(n_words, np.uint64)
        qm2 = np.empty(n_words, np.uint64)
        for q in range(n):
            if q == f:
                continue
            dk_q = dyad[f, q, D_KNOWN]
            if dk_q == 0:
                if f_hemi == 0 or _hemi_overlap_count(r_end, r_l0, r_l1, f_lo, f_hi, run_off[q], run_off[q + 1]) == 0:
                    continue
            inc_q = dyad[f, q, D_INCOMPATIBLE]
            lq_tr = dyad[f, q, D_LONGEST_TRACT]
            miss_dip_q = f_dip - dk_q
            any_full = False
            any_kn = False
            for t in range(t_len):
                a = a_ids[t]
                if q == a or not a_has[t]:
                    need_masks[t] = False
                    need_known[t] = False
                    continue
                if not a_seen[t]:
                    need_masks[t] = True
                    need_known[t] = True
                    any_full = True
                    continue
                dk_a = a_dk[t]
                ub_k = (dk_a if dk_a < dk_q else dk_q) + f_hemi
                if ub_k > f_obs:
                    ub_k = f_obs
                lb_k = dk_a - miss_dip_q
                if lb_k < 0:
                    lb_k = 0
                lb_m1 = a_inc[t] - miss_dip_q
                lb_m2 = inc_q - (f_dip - dk_a)
                lb_m = lb_m1 if lb_m1 > lb_m2 else lb_m2
                if lb_m < 0:
                    lb_m = 0
                can_rate = (lb_m + 0.5) / (ub_k + 1.0) < a_rate[t]
                lb_res = np.int64(lb_m) - np.int64(a_tr[t]) - np.int64(lq_tr)
                if lb_res < 0:
                    lb_res = np.int64(0)
                can_mis = lb_res < a_mis[t]
                can_kn = a_known[t] > 1 and lb_k < a_known[t]
                nf = can_rate or can_mis
                need_masks[t] = nf
                need_known[t] = can_kn
                if nf:
                    any_full = True
                elif can_kn:
                    any_kn = True
            if not any_full and not any_kn:
                continue
            if not any_full:
                omq = obs_mask[q]
                for t in range(t_len):
                    if not need_known[t]:
                        continue
                    m0a = am0[t]
                    known = np.int64(0)
                    for w in range(n_words):
                        known += np.int64(popcount(m0a[w] & omq[w]))
                    if known > 0 and known < a_known[t]:
                        a_known[t] = known
                continue
            qm0.fill(np.uint64(0))
            qm1.fill(np.uint64(0))
            qm2.fill(np.uint64(0))
            _fill_pair_masks(r_end, r_l0, r_l1, f_lo, f_hi, run_off[q], run_off[q + 1], qm0, qm1, qm2)
            fq = (f_hemi == 0) and (dk_q == f_obs)
            for t in range(t_len):
                if not need_masks[t]:
                    if need_known[t]:
                        m0a = am0[t]
                        known = np.int64(0)
                        for w in range(n_words):
                            known += np.int64(popcount(m0a[w] & qm0[w]))
                        if known > 0 and known < a_known[t]:
                            a_known[t] = known
                    continue
                m1a = am1[t]
                m2a = am2[t]
                correct = np.int64(0)
                if a_full[t] and fq:
                    known = np.int64(f_obs)
                    for w in range(n_words):
                        correct += np.int64(popcount((m1a[w] & qm2[w]) | (m2a[w] & qm1[w])))
                else:
                    m0a = am0[t]
                    known = np.int64(0)
                    for w in range(n_words):
                        known += np.int64(popcount(m0a[w] & qm0[w]))
                        correct += np.int64(popcount((m1a[w] & qm2[w]) | (m2a[w] & qm1[w])))
                if known == 0:
                    continue
                a_seen[t] = True
                mis = max(0, known - correct - a_tr[t] - lq_tr)
                if mis < a_mis[t]:
                    a_mis[t] = mis
                if known < a_known[t]:
                    a_known[t] = known
                rate = (known - correct + 0.5) / (known + 1.0)
                if rate < a_rate[t]:
                    a_rate[t] = rate
    for t in range(t_len):
        a = a_ids[t]
        containing[f, a] = a_rate[t]
        if a_seen[t]:
            residual[f, a] = a_mis[t]
            callable_bins[f, a] = a_known[t]
        else:
            residual[f, a] = 0
            callable_bins[f, a] = 0


@kernel(overloads=OVERLOADS["scan.scan"], cache=True, nogil=True, parallel=True)
def scan(local, raw, ends, candidate_cap=TRIO_SCAN_CANDIDATE_CAP, search_counts=None):
    """Scan ordered dyads and best donor pairs (exact when ``N - 1 <= candidate_cap``).

    When ``N - 1 > candidate_cap``, restricts phase-2 pair scoring per focal sample ``c`` to at most
    ``M = max(0, candidate_cap)`` candidate parents selected in ``O(N log M)`` from ``dyad`` (top
    half by oriented compatibility, remaining slots by unoriented single-parent rate), bounding time
    to ``O(N M^2 ceil(B / 64) + N^2 (R_mean + ceil(B / 64)))`` and per-thread mask RAM to
    ``O(M ceil(B / 64))``. A tiled ``O(N^2 (R_mean + ceil(B / 64)))`` anchor pass then fills exact
    ``containing``, ``residual``, and ``callable_bins`` for all ``<= 2 N`` reverse-pair entries
    ``(p, c), (q, c)`` and all ``<= N`` unique single-donor entries ``(c, donor[c])``.
    """
    n, bins, _ = local.shape
    cap = candidate_cap if candidate_cap > 0 else 0
    pair = np.full((n, 2), -1, np.int32)
    best = np.full(n, 2.0)
    second = np.full(n, 2.0)
    containing = np.full((n, n), 2.0)
    overlap = np.zeros(n)
    mismatch = np.zeros(n)
    # Counts per ordered dyad. Known, incompatible, identical, donor
    # homozygous, one child label shared, donor changes, forced exchanges,
    # longest incompatible tract among jointly observed bins.
    dyad = np.zeros((n, n, 8), np.int32)
    n_words = (bins + 63) // 64
    run_off, r_end, r_comp, r_l0, r_l1, r_r0, r_r1, obs_cnt = _build_rle(local, raw, ends)
    if n - 1 <= cap:
        # Exact single-pass fused dyad + pair scan (bit-identical whenever N - 1 <= candidate_cap).
        residual = np.full((n, n), bins, np.int32)
        callable_bins = np.full((n, n), bins, np.int32)
        for c in prange(n):
            scored = _scan_exact_row(
                np.int64(c), np.int64(n), np.int64(bins), np.int64(n_words),
                obs_cnt, run_off, r_end, r_comp, r_l0, r_l1, r_r0, r_r1,
                dyad, pair, best, second, containing, overlap, mismatch, residual, callable_bins,
            )
            if search_counts is not None:
                search_counts[c, 0] = np.sum(dyad[c, :, D_KNOWN] > 0)
                search_counts[c, 1] = scored
                search_counts[c, 2] = 0
        return pair, dyad, best, second, containing, mismatch, overlap, residual, callable_bins

    # Phase 1: full O(N^2 R_mean) ordered dyad table so phase 2 can read oriented dyad[j, c].
    residual = np.zeros((n, n), np.int32)
    callable_bins = np.zeros((n, n), np.int32)
    for c in prange(n):
        _scan_phase1_row(np.int64(c), np.int64(n), run_off, r_end, r_comp, r_l0, r_l1, r_r0, r_r1, dyad)

    # Phase 2: per-child top-M candidate selection and O(N M^2 ceil(B / 64)) pair scoring.
    b_safe = max(1, bins)
    for c in prange(n):
        size, scored = _scan_phase2_row(
            np.int64(c), np.int64(n), np.int64(bins), np.int64(n_words), np.int64(b_safe), np.int64(cap),
            obs_cnt, run_off, r_end, r_l0, r_l1,
            dyad, pair, best, second, containing, overlap, mismatch, residual, callable_bins,
        )
        if search_counts is not None:
            search_counts[c, 0] = size
            search_counts[c, 1] = scored
            search_counts[c, 2] = int(np.sum(dyad[c, :, D_KNOWN] > 0) > cap)

    # Phase 3: exact tiled O(N^2 (R_mean + ceil(B / 64))) anchor refinement for the <= 2 N reverse
    # pairs (p, c), (q, c) and <= N unique single-donor pairs (c, donor[c]) read by observed/predict.
    vote = np.zeros(n, np.float64)
    for c in range(n):
        if pair[c, 0] >= 0:
            vote[c] = math.exp(-25 * mismatch[c]) * (-math.expm1(-40 * (second[c] - best[c])))
    donor = np.full(n, -1, np.int32)
    for c in prange(n):
        best_j = -1
        best_sg = 0.0
        runner = 0.0
        for j in range(n):
            v = dyad[c, j, D_KNOWN]
            if v == 0:
                continue
            sc = _oriented_compat(dyad, c, j, v, b_safe) * (1.0 - proposal_weight(pair, vote, j, c))
            if sc <= 0.0:
                continue
            if best_j < 0 or sc > best_sg:
                if best_j >= 0:
                    runner = best_sg
                best_j = j
                best_sg = sc
            elif sc > runner:
                runner = sc
        if best_j >= 0 and best_sg > runner:
            donor[c] = np.int32(best_j)
    anc_off = np.zeros(n + 1, np.int32)
    for c in range(n):
        p = pair[c, 0]
        if p >= 0:
            anc_off[p + 1] += 1
            anc_off[pair[c, 1] + 1] += 1
        d_c = donor[c]
        if d_c >= 0 and pair[d_c, 0] != c and pair[d_c, 1] != c:
            anc_off[c + 1] += 1
    n_tiles = 0
    for f in range(n):
        deg = anc_off[f + 1]
        if deg > 0:
            n_tiles += (deg + _ANCHOR_TILE - 1) // _ANCHOR_TILE
        anc_off[f + 1] = anc_off[f] + deg
    if n_tiles > 0:
        anc_idx = np.empty(anc_off[n], np.int32)
        cursor = anc_off[:-1].copy()
        for c in range(n):
            p = pair[c, 0]
            if p >= 0:
                anc_idx[cursor[p]] = np.int32(c)
                cursor[p] += 1
                q = pair[c, 1]
                anc_idx[cursor[q]] = np.int32(c)
                cursor[q] += 1
            d_c = donor[c]
            if d_c >= 0 and pair[d_c, 0] != c and pair[d_c, 1] != c:
                anc_idx[cursor[c]] = d_c
                cursor[c] += 1
        tile_f = np.empty(n_tiles, np.int32)
        tile_lo = np.empty(n_tiles, np.int32)
        tile_hi = np.empty(n_tiles, np.int32)
        t_pos = 0
        for f in range(n):
            lo = anc_off[f]
            hi = anc_off[f + 1]
            while lo < hi:
                nxt = lo + _ANCHOR_TILE
                if nxt > hi:
                    nxt = hi
                tile_f[t_pos] = np.int32(f)
                tile_lo[t_pos] = lo
                tile_hi[t_pos] = nxt
                t_pos += 1
                lo = nxt
        obs_mask = np.zeros((n, n_words), np.uint64)
        for i in prange(n):
            om = obs_mask[i]
            s_i = 0
            for ri in range(run_off[i], run_off[i + 1]):
                e_i = r_end[ri]
                if r_l0[ri] >= 0 and r_l1[ri] >= 0:
                    _set_bit_range(om, s_i, e_i)
                s_i = e_i
        for ti in prange(n_tiles):
            _scan_anchor_tile(
                np.int64(ti), np.int64(n), np.int64(bins), np.int64(n_words),
                tile_f, tile_lo, tile_hi, anc_idx, obs_cnt, run_off, r_end, r_l0, r_l1,
                dyad, obs_mask, containing, residual, callable_bins,
            )
    return pair, dyad, best, second, containing, mismatch, overlap, residual, callable_bins


@kernel(overloads=OVERLOADS["scan.observed"], cache=True, nogil=True, parallel=True)
def observed(pair, d, best, second, containing, err, coverage, b, h, own_coverage=None):
    """Reconstruct only the dense-reference features needed by the fitted law."""
    n = len(pair)
    mass = np.zeros(n)
    vote = np.zeros(n)
    nov = np.zeros(n)
    sums = np.zeros((n, 8))
    x = np.zeros((n, X_WIDTH))
    x[:, X_SINGLE_DONOR] = -1.0
    # Per-child summary includes evidence from each competing reverse assignment.
    for c in prange(n):
        nov[c] = np.max(d[:, c, D_DONOR_CHANGES])
        p = pair[c, 0]
        q = pair[c, 1]
        if p < 0:
            continue
        gap = second[c] - best[c]
        gap_w = -math.expm1(-400.0 * max(0.0, gap))
        mass[c] = math.exp(-40 * err[c]) * (-math.expm1(-30 * gap))
        vote[c] = math.exp(-25 * err[c]) * (-math.expm1(-40 * gap))
        x[c, X_PAIR_ERROR] = gap_w * err[c]
        x[c, X_PAIR_GAP] = gap
        x[c, X_PAIR_REVERSE] = gap_w * min(containing[p, c], containing[q, c])
        x[c, X_PAIR_LONGEST_TRACT] = gap_w * max(
            d[c, p, D_LONGEST_TRACT] / max(1, d[c, p, D_KNOWN]),
            d[c, q, D_LONGEST_TRACT] / max(1, d[c, q, D_KNOWN]),
        )
        x[c, X_PAIR_COVERAGE] = gap_w * coverage[c]
        pair_nov = (
            d[p, c, D_DONOR_CHANGES]
            + d[q, c, D_DONOR_CHANGES]
            - d[c, p, D_DONOR_CHANGES]
            - d[c, q, D_DONOR_CHANGES]
        ) * 0.25
        pair_exd = (
            d[c, p, D_FORCED_EXCHANGES]
            + d[c, q, D_FORCED_EXCHANGES]
            - d[p, c, D_FORCED_EXCHANGES]
            - d[q, c, D_FORCED_EXCHANGES]
        ) * 0.5
        x[c, X_PAIR_NOVELTY] = gap_w * pair_nov
        x[c, X_PAIR_EXCHANGE_DIFF] = gap_w * pair_exd
        x[c, X_COPARENT_CONFLICT] = gap_w * (d[p, q, D_INCOMPATIBLE] / max(1, d[p, q, D_KNOWN]))
        hetero = 1.0 - max(
            d[c, p, D_DONOR_HOMO] / max(1, d[c, p, D_KNOWN]),
            d[c, q, D_DONOR_HOMO] / max(1, d[c, q, D_KNOWN]),
        )
        sums[c, 0] = mass[c]
        sums[c, 1] = mass[c] * pair_nov
        sums[c, 2] = mass[c] * pair_exd
        sums[c, 3] = mass[c] * hetero
        sums[c, 4] = mass[c] * err[c]
    kids = np.zeros(n)
    for c in range(n):
        p = pair[c, 0]
        q = pair[c, 1]
        if p >= 0 and d[c, p, D_KNOWN]:
            kids[p] += vote[c]
        if q >= 0 and q != p and d[c, q, D_KNOWN]:
            kids[q] += vote[c]
    sg = np.zeros((n, n))
    b_safe = max(1, b)
    for c in prange(n):
        s5 = 0.0
        s6 = 0.0
        for j in range(n):
            v = d[c, j, D_KNOWN]
            if not v:
                continue
            use = v / b_safe
            left = proposal_weight(pair, mass, c, j)
            right = proposal_weight(pair, mass, j, c)
            share = math.exp(-40 * d[c, j, D_INCOMPATIBLE] / v) * use
            s5 += share
            s6 += share * (1.0 - left) * (1.0 - right)
            sg[c, j] = _oriented_compat(d, c, j, v, b_safe) * (1.0 - proposal_weight(pair, vote, j, c))
        sums[c, 5] = s5
        sums[c, 6] = s6
    pair_key = np.empty(n, np.int64)
    pair_idx = np.empty(n, np.int64)
    n_valid_pairs = 0
    for i in range(n):
        pi = pair[i, 0]
        if pi >= 0:
            pair_key[n_valid_pairs] = (np.int64(pi) << np.int64(32)) | (np.int64(pair[i, 1]) & np.int64(0xFFFFFFFF))
            pair_idx[n_valid_pairs] = i
            n_valid_pairs += 1
    if n_valid_pairs > 1:
        order = np.argsort(pair_key[:n_valid_pairs], kind="mergesort")
        s_idx = 0
        while s_idx < n_valid_pairs:
            k_cur = pair_key[order[s_idx]]
            e_idx = s_idx + 1
            while e_idx < n_valid_pairs and pair_key[order[e_idx]] == k_cur:
                e_idx += 1
            if e_idx - s_idx > 1:
                total_m2 = 0.0
                for t_idx in range(s_idx, e_idx):
                    mi = mass[pair_idx[order[t_idx]]]
                    total_m2 += mi * mi
                for t_idx in range(s_idx, e_idx):
                    ci = pair_idx[order[t_idx]]
                    mi = mass[ci]
                    x[ci, X_PAIR_REPEAT] = total_m2 - mi * mi
            s_idx = e_idx
    totals = sums.sum(axis=0)
    nov_mean = np.mean(nov) if n > 0 else 0.0
    denom_n = max(1, n - 1)
    for c in prange(n):
        p = pair[c, 0]
        q = pair[c, 1]
        t0 = totals[0] - sums[c, 0]
        t1 = totals[1] - sums[c, 1]
        t2 = totals[2] - sums[c, 2]
        t3 = totals[3] - sums[c, 3]
        t4 = totals[4] - sums[c, 4]
        t5 = totals[5] - sums[c, 5]
        t6 = totals[6] - sums[c, 6]
        m = t0 + 1.0e-6
        x[c, X_PANEL_MASS] = max(0.0, t0 / denom_n)
        x[c, X_PANEL_HET] = t3 / m
        x[c, X_PANEL_UNEXPLAINED] = t6 / (t5 + 1.0)
        x[c, X_PANEL_ERROR] = t4 / m
        if own_coverage is not None:
            base_cov = own_coverage[c]
        else:
            base_cov = float(np.max(d[c, :, D_KNOWN])) / b_safe
        if p >= 0:
            gap_w = -math.expm1(-400.0 * max(0.0, second[c] - best[c]))
            cov_c = gap_w * coverage[c] + (1.0 - gap_w) * base_cov
        else:
            gap_w = 0.0
            cov_c = base_cov
        x[c, X_OPPORTUNITY] = cov_c * (0.5 * (max(0.0, t1 / m) + max(0.0, t2 / m)) + h * math.log(2.0))
        x[c, X_PANEL_MEAN_NOVELTY] = nov_mean
        if p < 0:
            continue
        x[c, X_COPARENT_VOTE] = gap_w * max(proposal_weight(pair, vote, p, q), proposal_weight(pair, vote, q, p))
        x[c, X_PAIR_FAMILY_VOTES] = gap_w * (min(kids[p], kids[q]) - vote[c])
        x[c, X_PAIR_MIN_NOVELTY] = gap_w * min(nov[p], nov[q])
    for c in prange(n):
        j = -1
        runner = 0.0
        for i in range(n):
            if sg[c, i] <= 0:
                continue
            if j < 0 or sg[c, i] > sg[c, j]:
                if j >= 0:
                    runner = sg[c, j]
                j = i
            else:
                runner = max(runner, sg[c, i])
        if j < 0 or sg[c, j] <= runner:
            continue
        x[c, X_SINGLE_DONOR] = j
        x[c, X_SINGLE_IN_BEST_PAIR] = (
            math.exp(-100.0 * max(0.0, containing[c, j] - best[c])) if containing[c, j] < 2.0 else 0.0
        )
        v = d[c, j, D_KNOWN]
        x[c, X_SINGLE_ERROR] = d[c, j, D_INCOMPATIBLE] / v
        x[c, X_SINGLE_TRACT] = d[c, j, D_LONGEST_TRACT] / v
        x[c, X_SINGLE_COVERAGE] = v / b_safe
        x[c, X_SINGLE_IDENTICAL] = d[c, j, D_IDENTICAL] / v
        x[c, X_SINGLE_EXPOSED] = d[c, j, D_EXPOSED] / v
        x[c, X_SINGLE_EXCHANGES] = d[c, j, D_FORCED_EXCHANGES]
        x[c, X_SINGLE_REV_EXCHANGES] = d[j, c, D_FORCED_EXCHANGES]
        x[c, X_SINGLE_CHANGE_DIFF] = (d[j, c, D_DONOR_CHANGES] - d[c, j, D_DONOR_CHANGES]) / 2.0
        x[c, X_SINGLE_CHANGES] = d[c, j, D_DONOR_CHANGES]
        x[c, X_SINGLE_CHANGE_RATIO] = (1.0 + d[j, c, D_DONOR_CHANGES]) / (1.0 + d[c, j, D_DONOR_CHANGES])
        x[c, X_SINGLE_FAMILY_VOTES] = kids[j] - proposal_weight(pair, vote, c, j)
        x[c, X_SINGLE_SCORE] = sg[c, j]
        x[c, X_SINGLE_RUNNER] = runner
        x[c, X_SINGLE_REVERSE_SCORE] = sg[j, c]
        x[c, X_SINGLE_EXCHANGE_DIFF] = d[c, j, D_FORCED_EXCHANGES] - d[j, c, D_FORCED_EXCHANGES]
    return x


@kernel(overloads=OVERLOADS["scan.metrics"], cache=True, nogil=True)
def metrics(x, d, raw, ends, c, a):
    """Independent component dynamic observations on unphased raw trajectory labels."""
    v = np.zeros(28)
    b = len(raw[c])
    if a < 0 or b == 0:
        return v
    lo = 0
    for hi in ends:
        u = z = iw = 0
        agree = 0
        olda = oldb = oldx = oldy = prev = res = -1
        for j in range(lo, hi):
            m, n = raw[a, j]
            p, q = raw[c, j]
            if min(m, n, p, q) < 0:
                continue
            left = np.int64(min(m, n))
            right = np.int64(max(m, n))
            x0 = np.int64(min(p, q))
            x1 = np.int64(max(p, q))
            ax = x0 == left or x0 == right
            ay = x1 == left or x1 == right
            v[0] += 1
            v[1] += int(not (ax or ay))
            v[2] += int(left == x0 and right == x1)
            v[3] += int(left != right)
            v[4] += int(x0 != x1)
            if olda >= 0:
                pchange = olda != left or oldb != right
                cchange = oldx != x0 or oldy != x1
                v[10] += int(pchange)
                v[11] += int(cchange)
                if pchange and cchange:
                    # Same change if subtracting the old unordered labels from the
                    # new ones gives the same difference in both individuals.
                    exact = True
                    for key in (olda, oldb, left, right, oldx, oldy, x0, x1):
                        if int(left == key) + int(right == key) - int(olda == key) - int(oldb == key) != int(
                            x0 == key
                        ) + int(x1 == key) - int(oldx == key) - int(oldy == key):
                            exact = False
                            break
                    v[6] += int(exact)
                    v[12] += int(not exact)
                    agree += int(exact)
                elif pchange:
                    v[8] += 1
                elif cchange:
                    v[7] += 1
            if ax or ay:
                if ax != ay or x0 == x1:
                    given = x0 if ax else x1
                    other = x1 if ax else x0
                    u += 1
                    v[5] += 1
                    if prev >= 0:
                        if given != prev and other != res:
                            v[13] += 1
                            if given == res or other == prev:
                                v[16] += 1
                        elif given != prev:
                            v[14] += 1
                            z += 1
                        elif other != res:
                            v[15] += 1
                            iw += 1
                    prev = given
                    res = other
            olda, oldb, oldx, oldy = left, right, x0, x1
        v[17] += int(z > 0)
        v[18] += int(u > 0)
        v[19] += int(agree > 0)
        v[20] += u / max(hi - lo, 1)
        v[21] += int(iw > 0)
        lo = hi
    obs = v[0]
    v[0] = obs / max(1, b)
    obs_denom = max(1.0, obs)
    for k in range(1, 6):
        v[k] /= obs_denom
    peer_denom = max(1, len(x) - 2)
    for j in range(len(x)):
        if j == c or j == a:
            continue
        val = np.exp(-45 * d[c, j, D_INCOMPATIBLE] / max(1, d[c, j, D_KNOWN])) * d[c, j, D_KNOWN] / max(1, b)
        va = np.exp(-45 * d[a, j, D_INCOMPATIBLE] / max(1, d[a, j, D_KNOWN])) * d[a, j, D_KNOWN] / max(1, b)
        v[22] += val * (1.0 - va)
        v[23] += val * va
        if x[j, X_SINGLE_DONOR] == c:
            v[25] += x[j, X_SINGLE_SCORE] - x[j, X_SINGLE_RUNNER]
        if x[j, X_SINGLE_DONOR] == a:
            v[26] += x[j, X_SINGLE_SCORE] - x[j, X_SINGLE_RUNNER]
        if d[a, j, D_KNOWN] > 0:
            v[27] += va
    v[22] /= peer_denom
    v[23] /= peer_denom
    v[24] = x[a, X_SINGLE_SCORE] - x[a, X_SINGLE_RUNNER]
    v[25] /= peer_denom
    v[26] /= peer_denom
    v[27] /= peer_denom
    return v


@kernel(overloads=OVERLOADS["scan.whole_score"], cache=True, nogil=True)
def whole_score(x, p, f, amb, features, path_stats):
    """A direct pair that is independently plausible in a densely sampled generational graph."""
    w, single, depth, _, _ = path_stats
    incomplete = np.mean((1.0 - w) * single) if len(w) > 0 else 0.0
    flat_eff = FLAT_REFERENCE_SAMPLES * np.mean(f) if len(f) > 0 else 0.0
    no_source = math.exp(-2.4 * flat_eff)
    common = 1.0 / (1.0 + (incomplete / 0.125) ** 4)
    out = np.zeros(len(p))
    for c in range(len(p)):
        i, j = p[c]
        if i < 0:
            continue
        # Compare the scales on the original pair rank.
        g, learned, flat, reuse, _ = features[c]
        exposure = (reuse / REUSE_SCALE) ** 4
        base = max(g * (1.0 + exposure * (1.0 + FLAT_REUSE_WEIGHT * flat)), math.sqrt(learned / 500.0)) / (
            1.0 + FLAT_REUSE_WEIGHT * exposure * flat
        )
        equivalent = -math.expm1(-1.5 * base)
        gap = min(x[c, X_PAIR_GAP], x[c, X_PAIR_REVERSE])
        confidence = -math.expm1(-65.0 * gap)
        support = min(1.0, (x[c, X_PANEL_MASS] / 0.65) ** 2)
        availability = 1.0 / (1.0 + (3.8 / max(0.01, x[c, X_OPPORTUNITY])) ** 5)
        lower = min(depth[i], depth[j])
        mismatch = (depth[i] - depth[j]) ** 2
        loss = (
            4.0 * amb[c, 1] ** 2 * math.exp(-4.0 * lower)
            + (0.25 + 3.0 / (1.0 + 6.0 * lower)) * mismatch
            + 80.0 * x[c, X_PANEL_ERROR]
            + 34.0 * x[c, X_PAIR_ERROR]
            + 2.0 * x[c, X_PAIR_ERROR] / (0.02 + gap)
            + 2.0 * amb[c, 6]
        )
        # A conflicting inference for the generations from single as
        # well as double links is independent reason to be cautious.
        equal = 1.0 / (1.0 + ((depth[i] - depth[j]) / 0.5) ** 2)
        out[c] = (
            24.0
            * common
            * no_source
            * math.exp(-loss)
            * confidence
            * support
            * availability
            * math.sqrt(equal * equivalent)
        )
    return out
