"""Each potential dyad scored in the direction child i -> candidate parent j."""

import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import EVIDENCE, OVERLOADS
from .parameters import (
    B_SCALE,
    D_DONOR_HET,
    D_INCOMPATIBLE,
    D_KNOWN,
    ER_ABA,
    ER_CHANGES,
    ER_COVERAGE,
    ER_PRIVATE,
    ER_VOLATILITY,
    H_SCALE,
    VOLATILITY_RUN_SCALE,
)
from .preprocessing import _gbdt_eval, _tree_prediction
from .similarity import match
from .transmission import genotype_change, genotype_match, trajectory

# Below this length, stable insertion sort avoids 8-pass 256-bucket LSD radix counting overhead (still O(1)).
_RADIX_ARGSORT_THRESHOLD = 32


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _radix_argsort_f64(keys):
    """Exact stable ascending argsort of 1D C-contiguous float64 ``keys`` in strict ``O(n)`` worst-case time.

    Matches ``np.argsort(keys, kind="mergesort")`` bit-for-bit across all IEEE-754 float64 values (negatives,
    subnormals, ``-0.0`` == ``+0.0``, ``+/-inf``, and all NaN payloads ordered stably at the end).
    """
    n = keys.shape[0]
    src_i = np.empty(n, np.int64)
    if n == 0:
        return src_i
    if n == 1:
        src_i[0] = 0
        return src_i
    raw = keys.view(np.uint64)
    src_k = np.empty(n, np.uint64)
    sign_bit = np.uint64(0x8000000000000000)
    abs_mask = np.uint64(0x7FFFFFFFFFFFFFFF)
    inf_bits = np.uint64(0x7FF0000000000000)
    all_ones = np.uint64(0xFFFFFFFFFFFFFFFF)
    zero_u = np.uint64(0)
    for i in range(n):
        b = raw[i]
        if (b & abs_mask) > inf_bits:
            u = all_ones
        elif b == sign_bit:
            u = sign_bit
        elif (b & sign_bit) != zero_u:
            u = b ^ all_ones
        else:
            u = b ^ sign_bit
        src_k[i] = u
        src_i[i] = i
    if n <= _RADIX_ARGSORT_THRESHOLD:
        for i in range(1, n):
            ck = src_k[i]
            ci = src_i[i]
            j = i - 1
            while j >= 0 and src_k[j] > ck:
                src_k[j + 1] = src_k[j]
                src_i[j + 1] = src_i[j]
                j -= 1
            src_k[j + 1] = ck
            src_i[j + 1] = ci
        return src_i
    dst_k = np.empty(n, np.uint64)
    dst_i = np.empty(n, np.int64)
    counts = np.empty(256, np.int64)
    mask_u = np.uint64(0xFF)
    for p in range(8):
        shift = np.uint64(p * 8)
        for b_idx in range(256):
            counts[b_idx] = 0
        for i in range(n):
            counts[np.int64((src_k[i] >> shift) & mask_u)] += 1
        if counts[np.int64((src_k[0] >> shift) & mask_u)] == n:
            continue
        acc = np.int64(0)
        for b_idx in range(256):
            c = counts[b_idx]
            counts[b_idx] = acc
            acc += c
        for i in range(n):
            v = src_k[i]
            d_idx = np.int64((v >> shift) & mask_u)
            pos = counts[d_idx]
            dst_k[pos] = v
            dst_i[pos] = src_i[i]
            counts[d_idx] = pos + 1
        src_k, dst_k = dst_k, src_k
        src_i, dst_i = dst_i, src_i
    return src_i


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _bfprt_select_inplace(arr, lo, hi, k):
    """Iterative deterministic median-of-medians (BFPRT) 3-way selection on NaN-free ``arr[lo:hi]`` in ``O(n)``."""
    # Only the ceil(n/5) median-of-medians subproblem pushes a frame (tail call overwrites top), so depth <= 28.
    st_lo = np.empty(64, np.int64)
    st_hi = np.empty(64, np.int64)
    st_k = np.empty(64, np.int64)
    st_ph = np.empty(64, np.int8)
    sp = np.int64(0)
    st_lo[0] = lo
    st_hi[0] = hi
    st_k[0] = k
    st_ph[0] = 0
    while sp >= 0:
        a_lo = st_lo[sp]
        a_hi = st_hi[sp]
        a_k = st_k[sp]
        n_sub = a_hi - a_lo
        if n_sub <= 16:
            for ii in range(a_lo + 1, a_hi):
                key = arr[ii]
                jj = ii - 1
                while jj >= a_lo and arr[jj] > key:
                    arr[jj + 1] = arr[jj]
                    jj -= 1
                arr[jj + 1] = key
            sp -= 1
            continue
        ng = (n_sub + 4) // 5
        if st_ph[sp] == 0:
            for g in range(ng):
                g_lo = a_lo + 5 * g
                g_hi = g_lo + 5
                if g_hi > a_hi:
                    g_hi = a_hi
                for ii in range(g_lo + 1, g_hi):
                    key = arr[ii]
                    jj = ii - 1
                    while jj >= g_lo and arr[jj] > key:
                        arr[jj + 1] = arr[jj]
                        jj -= 1
                    arr[jj + 1] = key
                med_i = g_lo + (g_hi - g_lo - 1) // 2
                tmp = arr[a_lo + g]
                arr[a_lo + g] = arr[med_i]
                arr[med_i] = tmp
            st_ph[sp] = 1
            sp += 1
            st_lo[sp] = a_lo
            st_hi[sp] = a_lo + ng
            st_k[sp] = a_lo + (ng >> 1)
            st_ph[sp] = 0
            continue
        pivot = arr[a_lo + (ng >> 1)]
        lt = a_lo
        cur = a_lo
        gt = a_hi - 1
        while cur <= gt:
            v = arr[cur]
            if v < pivot:
                arr[cur] = arr[lt]
                arr[lt] = v
                lt += 1
                cur += 1
            elif v > pivot:
                arr[cur] = arr[gt]
                arr[gt] = v
                gt -= 1
            else:
                cur += 1
        if a_k < lt:
            st_hi[sp] = lt
            st_ph[sp] = 0
        elif a_k > gt:
            st_lo[sp] = gt + 1
            st_ph[sp] = 0
        else:
            sp -= 1


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _median_introselect_inplace(arr):
    """Exact in-place float64 median matching ``np.median`` in strict ``O(n)`` worst-case time (introselect)."""
    m = arr.shape[0]
    if m == 0:
        return np.nan
    for i in range(m):
        if math.isnan(arr[i]):
            return np.nan
    if m == 1:
        return arr[0]
    k_hi = m >> 1
    lo = np.int64(0)
    hi = np.int64(m)
    bits = np.int64(0)
    tmp_m = np.int64(m)
    while tmp_m > 0:
        bits += 1
        tmp_m >>= 1
    depth = 2 * bits
    # Linear partition-work budget ensures worst-case O(m) even before depth == 0 on median-of-3 killers.
    budget = np.int64(6) * np.int64(m)
    used_bfprt = False
    while hi - lo > 16:
        n_sub = hi - lo
        if depth <= 0 or budget < n_sub:
            _bfprt_select_inplace(arr, lo, hi, k_hi)
            used_bfprt = True
            break
        depth -= 1
        budget -= n_sub
        mid = lo + (n_sub >> 1)
        a0 = arr[lo]
        a1 = arr[mid]
        a2 = arr[hi - 1]
        if a0 <= a1:
            if a1 <= a2:
                pivot = a1
            elif a0 <= a2:
                pivot = a2
            else:
                pivot = a0
        else:
            if a0 <= a2:
                pivot = a0
            elif a1 <= a2:
                pivot = a2
            else:
                pivot = a1
        lt = lo
        cur = lo
        gt = hi - 1
        while cur <= gt:
            v = arr[cur]
            if v < pivot:
                arr[cur] = arr[lt]
                arr[lt] = v
                lt += 1
                cur += 1
            elif v > pivot:
                arr[cur] = arr[gt]
                arr[gt] = v
                gt -= 1
            else:
                cur += 1
        if k_hi < lt:
            hi = lt
        elif k_hi > gt:
            lo = gt + 1
        else:
            used_bfprt = True
            break
    if not used_bfprt:
        for ii in range(lo + 1, hi):
            key = arr[ii]
            jj = ii - 1
            while jj >= lo and arr[jj] > key:
                arr[jj + 1] = arr[jj]
                jj -= 1
            arr[jj + 1] = key
    hi_mid = arr[k_hi]
    if (m & 1) == 1:
        return hi_mid
    lo_mid = arr[0]
    for i in range(1, k_hi):
        if arr[i] > lo_mid:
            lo_mid = arr[i]
    return (lo_mid + hi_mid) * 0.5

NAMES = (
    "obs local raw_dispersed components long local_het same exposure exposure_reverse "
    "donor_switch offspring_switch shared loss donor_forced recipient_forced overlap outside rare "
    "rare_excess switch_per_component share_fraction unexplained noncoin rare_homo "
).split()
NAMES += (
    "ABA unique changes volatility strength global_ABA global_unique global_changes global_volatility "
    "global_strength other_ABA other_unique other_changes other_volatility other_strength "
).split()
NAMES += "median_conf median_opposite min_candidate min_other ncomp bins".split()
assert len(NAMES) == 45


@kernel(overloads=OVERLOADS["directional.observations"], cache=True, nogil=True)
def observations(r):
    """Multiplicity by raw lookup key before graded external-copy comparisons."""
    n, b, _ = r.shape
    if b == 0 or n == 0:
        return np.zeros((b, 1), np.int32)
    counts = np.zeros((b, max(1, 1 + int(r.max()))), np.int32)
    for i in range(n):
        for j in range(b):
            a = r[i, j, 0]
            c = r[i, j, 1]
            if a >= 0 and c >= 0:
                counts[j, a] += 1
                counts[j, c] += 1
    return counts


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _external(evidence, counts, k, x, y):
    """Smallest two conflict thresholds to copies outside this sample.

    Under the shared threshold these are the respective masses for no or
    at most one permissive external copy. Exclude both focal tracks.
    """
    offsets, widths, u, q = evidence
    base = offsets[k] + x * widths[k]
    first = second = q[base + x] - u[base + x]
    for key in range(counts.shape[1]):
        remaining = counts[k, key] - int(key == x) - int(key == y)
        if remaining <= 0:
            continue
        cost = u[base + key]
        if cost < second:
            if cost < first:
                second = first
                first = cost
            else:
                second = cost
            if remaining > 1:
                second = cost
    return first, second


@kernel(overloads=OVERLOADS["directional.error_rates"], cache=True, nogil=True, parallel=True)
def error_rates(r, ends, evidence):
    """Integrate changes, recurrences and run penalties over one threshold per path."""
    n, b, _ = r.shape
    stats = np.zeros((n, 5))
    if b == 0 or n == 0:
        return stats
    counts = observations(r)
    for i in prange(n):
        # Disjoint threshold intervals, ordered from highest to lowest.
        # A transition at cost c replaces all previous run starts below c.
        # Each stack entry is pushed and popped at most once.
        level = np.empty(b)
        when = np.empty(b, np.int64)
        before = np.empty(b, np.int64)
        lo = 0
        for hi in ends:
            prev = -1
            size = length = 0
            for k in range(lo, hi):
                x, y = r[i, k, 0], r[i, k, 1]
                if min(x, y) < 0:
                    continue
                seen = min(match(evidence, k, x, x), match(evidence, k, y, y))
                if seen <= 0.0:
                    continue
                stats[i, ER_COVERAGE] += seen
                stats[i, ER_PRIVATE] += _external(evidence, counts, k, x, y)[0]
                stats[i, ER_PRIVATE] += _external(evidence, counts, k, y, x)[0]
                if prev >= 0:
                    change = genotype_change(evidence, prev, k, r[i, prev, 0], r[i, prev, 1], x, y)
                    stats[i, ER_CHANGES] += change
                    if change > 0.0:
                        lower = 0.0
                        while size > 0 and lower < change:
                            j = size - 1
                            upper = min(change, level[j])
                            v = before[j]
                            back = genotype_match(
                                evidence, v, k, np.int64(r[i, v, 0]), np.int64(r[i, v, 1]),
                                np.int64(x), np.int64(y),
                            )
                            stats[i, ER_ABA] += max(0.0, upper - max(lower, 1.0 - back))
                            decay = math.exp(-(length - when[j]) / VOLATILITY_RUN_SCALE)
                            stats[i, ER_VOLATILITY] += (upper - lower) * decay
                            lower = upper
                            if level[j] <= change:
                                size -= 1
                        if change > lower:
                            stats[i, ER_VOLATILITY] += 0.5 * (change - lower) * math.exp(-length / VOLATILITY_RUN_SCALE)
                        level[size] = change
                        when[size] = length
                        before[size] = prev
                        size += 1
                prev = k
                length += 1
            lower = 0.0
            for j in range(size - 1, -1, -1):
                decay = math.exp(-(length - when[j]) / VOLATILITY_RUN_SCALE)
                stats[i, ER_VOLATILITY] += 0.5 * (level[j] - lower) * decay
                lower = level[j]
            lo = hi
        for col in range(5):
            stats[i, col] /= b
    return stats


@kernel(overloads=f"i16[3], {EVIDENCE}, i32[2], i64, f64[2]", cache=True, nogil=True)
def _rarity_row(r, evidence, counts, i, rarity):
    for k in range(r.shape[1]):
        x, y = r[i, k, 0], r[i, k, 1]
        if min(x, y) >= 0:
            l1, l2 = _external(evidence, counts, k, x, y)
            r1, r2 = _external(evidence, counts, k, y, x)
            rarity[k, 0] = max(l1, r1)
            rarity[k, 1] = max(l2, r2)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _tract_space(ends):
    """Reusable tract and hit rows sized to the longest component."""
    start = largest = 0
    for end in ends:
        largest = max(largest, end - start)
        start = end
    # Each forced bin can add two unique-order endpoints and one for
    # possible homozygosity. No history is carried between components.
    return np.empty((largest, 3)), np.empty((3 * largest + 1, 3))


@kernel(overloads=f"f64[3], i16[3], i64[1], {EVIDENCE}, f64[2]*5, f64[1], i64*2, f64[1]", cache=True, nogil=True)
def _features(dyads, r, ends, evidence, s, rare_c, rare_j, runs, hits, stats, c, j, out):
    b = r.shape[1]
    v = trajectory(r, ends, evidence, c, j, rare_c, rare_j, runs, hits)
    obs = dyads[c, j, D_KNOWN]
    w = max(1.0, obs)
    b_safe = max(1, b)
    n_comp = len(ends)
    out[0] = obs / b_safe
    out[1] = dyads[c, j, D_INCOMPATIBLE] / b_safe
    out[2] = (v[1] - v[28]) / b_safe
    out[3] = v[29] / max(1, n_comp)
    out[4] = v[30] / b_safe
    out[5] = dyads[c, j, D_DONOR_HET] / w
    out[6] = v[2] / w
    out[7] = v[31] / w
    out[8] = v[32] / w
    out[9] = v[10] / w
    out[10] = v[11] / w
    out[11] = v[6] / w
    out[12] = v[13] / w
    out[13] = v[14] / w
    out[14] = v[15] / w
    out[15] = v[16] / w
    out[16] = v[33] / b_safe
    out[17] = v[34] / b_safe
    out[18] = (v[1] - v[35]) / b_safe
    out[19] = v[10] / max(1, n_comp)
    out[20] = v[6] / (1.0 + v[10])
    out[21] = (v[10] + 1.0) / (v[11] + 1.0)
    out[22] = (v[1] - v[30]) / b_safe
    out[23] = v[36] / b_safe
    for l in range(5):
        out[24 + l] = s[c, l]
        out[29 + l] = stats[l]
        out[34 + l] = s[j, l]
    for k in range(39, 43):
        out[k] = 0.0
    out[43] = n_comp / (n_comp + H_SCALE)
    out[44] = b / (b + B_SCALE)


@kernel(overloads=OVERLOADS["directional._observe_into"], cache=True, nogil=True)
def _observe_into(dyads, r, ends, evidence, s, counts, stats, c, j, out):
    # A direct training call needs only its two rows. The full graph below
    # amortizes all rows over many dyads, using the same feature function.
    rarity = np.empty((2, r.shape[1], 2))
    _rarity_row(r, evidence, counts, c, rarity[0])
    _rarity_row(r, evidence, counts, j, rarity[1])
    runs, hits = _tract_space(ends)
    _features(dyads, r, ends, evidence, s, rarity[0], rarity[1], runs, hits, stats, c, j, out)


@kernel(overloads=OVERLOADS["directional.observe"], cache=True, nogil=True)
def observe(dyads, r, ends, evidence, s, counts, stats, c, j):
    out = np.zeros(45)
    _observe_into(dyads, r, ends, evidence, s, counts, stats, c, j, out)
    return out


@kernel(overloads=OVERLOADS["directional.predict_one"], cache=True, nogil=True)
def predict_one(a, base, trees):
    return _gbdt_eval(a, base, trees)


@kernel(overloads="i64*3, f64[3], f64[1]*3", cache=True, nogil=True)
def _absence_median_row(i, n, b, d, med, best, second):
    """Per-sample median, best, and second-best smoothed incompatibility rate for ``_absence_core``."""
    b_val = 2.0
    s_val = 2.0
    row = np.empty(n - 1)
    pos = 0
    for j in range(n):
        if i == j:
            continue
        rate = (d[i, j, D_INCOMPATIBLE] / b + 1.0 / b) / (d[i, j, D_KNOWN] / b + 1.0 / b)
        row[pos] = rate
        pos += 1
        if rate < b_val:
            s_val = b_val
            b_val = rate
        elif rate < s_val:
            s_val = rate
    med[i] = _median_introselect_inplace(row)
    best[i] = b_val
    second[i] = s_val


@kernel(
    overloads=(
        f"i64, f64[3], i32[2], f64[2], i16[3], i64[1], {EVIDENCE}, "
        "f64[3], f64[2], f64[1]*4, f64, f64[3], f64[1], f64*2, f64[1]"
    ),
    cache=True,
    nogil=True,
)
def _absence_target_row(
    ci, d, edges, p_edge, r, ends, evidence, rarity, s, stats, med, best, second,
    base, trees, suffix_max, uncertainty, credibility, scores,
):
    """Score one active target sample against its ordered candidate rivals."""
    n, b, _ = r.shape
    n_trees = trees.shape[0]
    use_soft = p_edge.shape[0] > 0
    # Score lowest-conflict rivals first so exact GBDT suffix bounds prune later rivals.
    cand = np.empty(n, np.int32)
    cand_key = np.empty(n, np.float64)
    cand_logw = np.empty(n, np.float64)
    nc = 0
    for j in range(n):
        if j == ci:
            continue
        if use_soft:
            p_jc = p_edge[j, ci]
        else:
            p_jc = 1.0 if (edges[j, 0] == ci or edges[j, 1] == ci) else 0.0
        if p_jc >= 1.0 - 1.0e-12:
            continue
        cand[nc] = j
        cand_key[nc] = (d[ci, j, D_INCOMPATIBLE] + 1.0) / (d[ci, j, D_KNOWN] + 1.0) + p_jc
        cand_logw[nc] = math.log(max(1.0e-12, 1.0 - p_jc)) if p_jc > 0.0 else 0.0
        nc += 1
    order = _radix_argsort_f64(cand_key[:nc])
    worst = -100.0
    feat64 = np.empty(45, np.float64)
    stack = np.empty(trees.shape[1], np.int32)
    mass = np.empty(trees.shape[1], np.float64)
    runs, hits = _tract_space(ends)
    for oi in range(nc):
        orig_pos = order[oi]
        j = np.int64(cand[orig_pos])
        log_w_j = cand_logw[orig_pos]
        _features(d, r, ends, evidence, s, rarity[ci], rarity[j], runs, hits, stats, ci, j, feat64)
        rate_cj = (d[ci, j, D_INCOMPATIBLE] / b + 1.0 / b) / (d[ci, j, D_KNOWN] / b + 1.0 / b)
        rate_jc = (d[j, ci, D_INCOMPATIBLE] / b + 1.0 / b) / (d[j, ci, D_KNOWN] / b + 1.0 / b)
        feat64[39] = med[ci]
        feat64[40] = med[j]
        feat64[41] = second[ci] if best[ci] == rate_cj else best[ci]
        feat64[42] = second[j] if best[j] == rate_jc else best[j]
        val_p = base + log_w_j
        pruned = False
        for ti in range(n_trees):
            if val_p + suffix_max[ti] + 1.0e-12 <= worst:
                pruned = True
                break
            val_p += _tree_prediction(feat64, trees, ti, stack, mass)
        if not pruned and val_p > worst:
            worst = val_p
    scores[ci] = max(-100.0, -worst - uncertainty + math.log(credibility))


@kernel(overloads=OVERLOADS["directional._absence_core"], cache=True, nogil=True, parallel=True)
def _absence_core(d, r, ends, evidence, edges, base, trees, s, p_edge=None, targets=None):
    """Restrict output rows on a withdrawal while keeping all rivals and panel summaries."""
    n, b, _ = r.shape
    scores = np.full(n, -100.0)
    if b == 0 or n < 4:
        return scores
    p_mat = np.empty((0, 0), np.float64) if p_edge is None else p_edge
    use_soft = p_mat.shape[0] > 0
    stats = s.sum(axis=0) / n
    # Sample-mean raw unordered trajectory changes in the reduced panel.
    # A nearly static panel provides little evidence to distinguish a
    # corrupted direct transmission from a genuinely unsampled donor.
    uncertainty = (
        100.0 * stats[ER_PRIVATE]
        + 40.0 * stats[ER_VOLATILITY]
        + 3.0 * math.exp(-stats[ER_CHANGES] * b / 8.0)
    )
    # Pre-filter active targets before building the graded rarity summaries so inactive
    # cohorts return immediately and prange(n_active) load-balances evenly.
    cred = np.zeros(n)
    for c in prange(n):
        ci = np.int64(c)
        if edges[ci, 0] >= 0 or (targets is not None and not targets[ci]):
            continue
        visible = 1.0
        conflict = 1.0
        options = 0
        for j in range(n):
            if j == ci:
                continue
            if use_soft:
                p_jc = p_mat[j, ci]
            else:
                p_jc = 1.0 if (edges[j, 0] == ci or edges[j, 1] == ci) else 0.0
            if p_jc >= 1.0 - 1.0e-12:
                continue
            options += 1
            w_r = 1.0 - p_jc
            eff_vis = w_r * (d[ci, j, D_KNOWN] / b) + p_jc * 1.0
            eff_conf = w_r * (d[ci, j, D_INCOMPATIBLE] / b) + p_jc * 1.0
            visible = min(visible, eff_vis)
            conflict = min(conflict, eff_conf)
        if not options or min(visible, conflict) <= 0.0:
            continue
        val = -math.expm1(-conflict / 0.035) * s[ci, ER_COVERAGE] * visible
        if val > 0.0:
            cred[ci] = val
    active = np.empty(n, np.int64)
    n_active = 0
    for c in range(n):
        if cred[c] > 0.0:
            active[n_active] = c
            n_active += 1
    if n_active == 0:
        return scores
    med = np.empty(n)
    best = np.full(n, 2.0)
    second = np.full(n, 2.0)
    for i in prange(n):
        _absence_median_row(np.int64(i), n, b, d, med, best, second)
    counts = observations(r)
    rarity = np.zeros(r.shape)
    for i in prange(n):
        _rarity_row(r, evidence, counts, np.int64(i), rarity[i])
    n_trees = trees.shape[0]
    n_nodes = trees.shape[1]
    suffix_max = np.zeros(n_trees + 1, np.float64)
    for ti in range(n_trees - 1, -1, -1):
        tmax = -1.0e300
        for ni in range(n_nodes):
            if trees[ti, ni, 0] < 0.0:
                tmax = max(tmax, trees[ti, ni, 1])
        suffix_max[ti] = suffix_max[ti + 1] + tmax
    for idx in prange(n_active):
        ci = active[idx]
        _absence_target_row(
            ci, d, edges, p_mat, r, ends, evidence, rarity, s, stats, med, best, second,
            base, trees, suffix_max, uncertainty, cred[ci], scores,
        )
    return scores
