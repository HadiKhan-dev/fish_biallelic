"""Exact best two donors, dyad scan, transmission dynamics, and coherent-graph pair score.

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


@kernel(overloads=OVERLOADS["scan.scan"], cache=True, nogil=True, parallel=True)
def scan(local, raw, ends):
    n, bins, _ = local.shape
    pair = np.full((n, 2), -1, np.int32)
    best = np.full(n, 2.0)
    second = np.full(n, 2.0)
    containing = np.full((n, n), 2.0)
    # Minimum joint residual and minimum overlap given each proposed
    # first donor. Accumulate both while enumerating all complements.
    residual = np.full((n, n), bins, np.int32)
    callable_bins = np.full((n, n), bins, np.int32)
    overlap = np.zeros(n)
    mismatch = np.zeros(n)
    # Counts per ordered dyad. Known, incompatible, identical, donor
    # homozygous, one child label shared, donor changes, forced exchanges,
    # longest incompatible tract among jointly observed bins.
    dyad = np.zeros((n, n, 8), np.int32)
    n_words = (bins + 63) // 64
    # Per-sample RLE within component boundaries: adjacent bins merge iff they
    # lie in the same component and share identical (local, raw) ordered pairs
    # (or are both missing on either track).
    run_off = np.zeros(n + 1, np.int32)
    for i in range(n):
        cnt = 0
        lo = 0
        for hi in ends:
            if hi <= lo:
                lo = hi
                continue
            prev_miss = True
            pl0 = pl1 = pr0 = pr1 = np.int16(-1)
            for k in range(lo, hi):
                l0 = local[i, k, 0]
                l1 = local[i, k, 1]
                r0 = raw[i, k, 0]
                r1 = raw[i, k, 1]
                miss = (l0 < 0) or (l1 < 0) or (r0 < 0) or (r1 < 0)
                if k == lo or miss != prev_miss:
                    cnt += 1
                    prev_miss = miss
                    if not miss:
                        pl0, pl1, pr0, pr1 = l0, l1, r0, r1
                elif not miss and (l0 != pl0 or l1 != pl1 or r0 != pr0 or r1 != pr1):
                    cnt += 1
                    pl0, pl1, pr0, pr1 = l0, l1, r0, r1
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
            prev_miss = True
            pl0 = pl1 = pr0 = pr1 = np.int16(-1)
            for k in range(lo, hi):
                l0 = local[i, k, 0]
                l1 = local[i, k, 1]
                r0 = raw[i, k, 0]
                r1 = raw[i, k, 1]
                miss = (l0 < 0) or (l1 < 0) or (r0 < 0) or (r1 < 0)
                if not miss:
                    cnt_obs += 1
                new_run = False
                if k == lo or miss != prev_miss:
                    new_run = True
                elif not miss and (l0 != pl0 or l1 != pl1 or r0 != pr0 or r1 != pr1):
                    new_run = True
                if new_run:
                    pos += 1
                    r_comp[pos] = cid
                    prev_miss = miss
                    if miss:
                        r_l0[pos] = -1
                        r_l1[pos] = -1
                        r_r0[pos] = -1
                        r_r1[pos] = -1
                    else:
                        r_l0[pos] = l0
                        r_l1[pos] = l1
                        r_r0[pos] = r0
                        r_r1[pos] = r1
                        pl0, pl1, pr0, pr1 = l0, l1, r0, r1
                r_end[pos] = k + 1
            lo = hi
        obs_cnt[i] = cnt_obs
    for c in prange(n):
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
            ic = c_lo
            ip = run_off[p]
            p_hi = run_off[p + 1]
            s = 0
            cur_comp = -1
            old = -1
            pa = -1
            pb = -1
            run = 0
            d_known = 0
            d_incomp = 0
            d_ident = 0
            d_homo = 0
            d_exp = 0
            d_dchg = 0
            d_fex = 0
            d_long = 0
            m0p = masks0[p]
            m1p = masks1[p]
            m2p = masks2[p]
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
                if x >= 0 and a >= 0:
                    y = r_l1[ic]
                    d0 = r_l1[ip]
                    seg_len = e - s
                    l = x == a or x == d0
                    r = y == a or y == d0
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
                        run = 0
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
                s = e
                if ec == e:
                    ic += 1
                if ep == e:
                    ip += 1
            dyad[c, p, D_KNOWN] = d_known
            dyad[c, p, D_INCOMPATIBLE] = d_incomp
            dyad[c, p, D_IDENTICAL] = d_ident
            dyad[c, p, D_DONOR_HOMO] = d_homo
            dyad[c, p, D_EXPOSED] = d_exp
            dyad[c, p, D_DONOR_CHANGES] = d_dchg
            dyad[c, p, D_FORCED_EXCHANGES] = d_fex
            dyad[c, p, D_LONGEST_TRACT] = d_long
            full_obs[p] = d_known == c_obs
        # The identity of the best two rows and the best row containing
        # each possible donor suffice for all reverse and competitor terms.
        # Accepted best must be unique. No donor may be its own target.
        seen = np.zeros(n, np.bool_)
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
    return pair, dyad, best, second, containing, mismatch, overlap, residual, callable_bins


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def proposal_weight(pair, w, i, j):
    return w[i] if (pair[i, 0] == j or pair[i, 1] == j) else 0.0


@kernel(overloads=OVERLOADS["scan.observed"], cache=True, nogil=True)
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
    for c in range(n):
        nov[c] = np.max(d[:, c, D_DONOR_CHANGES])
        p, q = pair[c]
        if p < 0:
            continue
        gap = second[c] - best[c]
        mass[c] = math.exp(-40 * err[c]) * (-math.expm1(-30 * gap))
        vote[c] = math.exp(-25 * err[c]) * (-math.expm1(-40 * gap))
        x[c, X_PAIR_ERROR] = err[c]
        x[c, X_PAIR_GAP] = gap
        x[c, X_PAIR_REVERSE] = min(containing[p, c], containing[q, c])
        x[c, X_PAIR_LONGEST_TRACT] = max(
            d[c, p, D_LONGEST_TRACT] / max(1, d[c, p, D_KNOWN]),
            d[c, q, D_LONGEST_TRACT] / max(1, d[c, q, D_KNOWN]),
        )
        x[c, X_PAIR_COVERAGE] = coverage[c]
        x[c, X_PAIR_NOVELTY] = (
            d[p, c, D_DONOR_CHANGES]
            + d[q, c, D_DONOR_CHANGES]
            - d[c, p, D_DONOR_CHANGES]
            - d[c, q, D_DONOR_CHANGES]
        ) * 0.25
        x[c, X_PAIR_EXCHANGE_DIFF] = (
            d[c, p, D_FORCED_EXCHANGES]
            + d[c, q, D_FORCED_EXCHANGES]
            - d[p, c, D_FORCED_EXCHANGES]
            - d[q, c, D_FORCED_EXCHANGES]
        ) * 0.5
        x[c, X_COPARENT_CONFLICT] = d[p, q, D_INCOMPATIBLE] / max(1, d[p, q, D_KNOWN])
        hetero = 1.0 - max(
            d[c, p, D_DONOR_HOMO] / max(1, d[c, p, D_KNOWN]),
            d[c, q, D_DONOR_HOMO] / max(1, d[c, q, D_KNOWN]),
        )
        sums[c, 0] = mass[c]
        sums[c, 1] = mass[c] * x[c, X_PAIR_NOVELTY]
        sums[c, 2] = mass[c] * x[c, X_PAIR_EXCHANGE_DIFF]
        sums[c, 3] = mass[c] * hetero
        sums[c, 4] = mass[c] * err[c]
    kids = np.zeros(n)
    sg = np.zeros((n, n))
    b_safe = max(1, b)
    for c in range(n):
        for j in range(n):
            v = d[c, j, D_KNOWN]
            if not v:
                continue
            use = v / b_safe
            left = proposal_weight(pair, mass, c, j)
            right = proposal_weight(pair, mass, j, c)
            share = math.exp(-40 * d[c, j, D_INCOMPATIBLE] / v) * use
            sums[c, 5] += share
            sums[c, 6] += share * (1.0 - left) * (1.0 - right)
            kids[j] += proposal_weight(pair, vote, c, j)
            u = (d[j, c, D_DONOR_CHANGES] - d[c, j, D_DONOR_CHANGES]) / 2.0
            w = d[c, j, D_FORCED_EXCHANGES] - d[j, c, D_FORCED_EXCHANGES]
            orientation = 1.0 / (1.0 + math.exp(min(700.0, -0.5 * u - 0.5 * w)))
            rate = (d[c, j, D_INCOMPATIBLE] + 0.5) / (v + 1.0)
            sg[c, j] = (
                math.exp(-32 * rate - 32 * d[c, j, D_LONGEST_TRACT] / v)
                * orientation
                * use
                * (1.0 - proposal_weight(pair, vote, j, c))
            )
    totals = sums.sum(axis=0)
    nov_mean = np.mean(nov) if n > 0 else 0.0
    denom_n = max(1, n - 1)
    for c in range(n):
        p, q = pair[c]
        t = totals - sums[c]
        m = t[0] + 1.0e-6
        x[c, X_PANEL_MASS] = max(0.0, t[0] / denom_n)
        x[c, X_PANEL_HET] = t[3] / m
        x[c, X_PANEL_UNEXPLAINED] = t[6] / (t[5] + 1.0)
        x[c, X_PANEL_ERROR] = t[4] / m
        if p >= 0:
            cov_c = coverage[c]
        elif own_coverage is not None:
            cov_c = own_coverage[c]
        else:
            cov_c = float(np.max(d[c, :, D_KNOWN])) / b_safe
        x[c, X_OPPORTUNITY] = cov_c * (0.5 * (max(0.0, t[1] / m) + max(0.0, t[2] / m)) + h * math.log(2.0))
        x[c, X_PANEL_MEAN_NOVELTY] = nov_mean
        if p < 0:
            continue
        x[c, X_COPARENT_VOTE] = max(proposal_weight(pair, vote, p, q), proposal_weight(pair, vote, q, p))
        x[c, X_PAIR_FAMILY_VOTES] = min(kids[p], kids[q]) - vote[c]
        x[c, X_PAIR_MIN_NOVELTY] = min(nov[p], nov[q])
        for i in range(n):
            if i != c and pair[i, 0] == p and pair[i, 1] == q:
                x[c, X_PAIR_REPEAT] += mass[i] * mass[i]
    for c in range(n):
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
        x[c, X_SINGLE_IN_BEST_PAIR] = 1.0 if (best[c] < 2.0 and containing[c, j] == best[c]) else 0.0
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
